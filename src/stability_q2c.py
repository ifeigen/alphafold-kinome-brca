"""
Slice 4 — Q2c Decoupled Stratified Patient Bootstrap & Parsimonious Confounder Sensitivity.

Strictly enforces Gate V1 Blocker 8 (`plan.md` §3.2 Q2c):
  1. **Decoupled Patient Bootstrap (`B = 1,000`, `SEED = 20261213`):**
     Resamples patients with replacement strictly inside each stratum (`target` and `rest`
     separately), recomputes fast vectorized Smyth (2004) moderated `t_boot`, and projects
     vectorized analytical `Z_boot = W_norm @ t_boot_std` (**ZERO nested permutations inside
     bootstrap replicates** -> runs in seconds!). Reports:
       - Per-kinase bootstrap Z-score 95% CIs (`ci95_low`, `ci95_high`)
       - Per-kinase selection frequency (`< 70%` explicitly flagged unstable / demoted from Tier-1)
       - Cohort Top-10 & Top-20 Jaccard similarity and Spearman rank stability vs observed ranking.
  2. **Small-Sample Covariate Discipline:**
     Never fits saturated `TMT_PLEX` + `TMT_CHANNEL` + purity + ischemia dummies inside `n = 14`
     `Her2`. Runs strictly parsimonious single-confounder sensitivity models:
       - `baseline_unadjusted`
       - `plus_estimate_tumor_purity`
       - `plus_ischemia_time`
       - `single_plex_n115_only` (excluding the `7` multi-plex replicates)
       - `wu2011_protein_residuals`.
"""

from __future__ import annotations

from typing import Any, Sequence

import numpy as np
import pandas as pd
import polars as pl
from scipy import stats

from src import SEED
from src.dark_kinome_q2b import build_thresholded_ksea_weight_matrix, compute_weighted_ksea_z
from src.dark_sites_q2a import smyth2004_moderated_t


def _jaccard_topk(z_ref: np.ndarray, z_boot: np.ndarray, k: int) -> float:
    valid = np.isfinite(z_ref) & np.isfinite(z_boot)
    idx = np.where(valid)[0]
    if len(idx) < k:
        k = len(idx)
    if k == 0:
        return np.nan
    top_ref = set(idx[np.argsort(-np.abs(z_ref[idx]))[:k]].tolist())
    top_b = set(idx[np.argsort(-np.abs(z_boot[idx]))[:k]].tolist())
    union = len(top_ref | top_b)
    return float(len(top_ref & top_b) / union) if union > 0 else np.nan


def run_decoupled_patient_bootstrap_q2c(
    y_mat: np.ndarray,
    group_mask: np.ndarray,
    posterior_probs: np.ndarray,
    kinase_accessions: Sequence[str],
    tau: float = 0.25,
    min_support: int = 5,
    site_trust_mask: np.ndarray | None = None,
    kinase_expressed_mask: np.ndarray | None = None,
    n_boot: int = 1_000,
    z_sig_threshold: float = 1.96,
    tier1_freq_threshold: float = 0.70,
    min_total_frac: float = 0.50,
    min_group_n: int = 5,
    seed: int = SEED,
) -> dict[str, Any]:
    """
    Blocker 8 decoupled stratified patient bootstrap (`B = 1,000`, ZERO nested permutations):
      - Resamples `target` and `rest` tumors independently with replacement.
      - Computes vectorized Smyth (2004) moderated `t_boot` and analytical `W_norm @ t_boot_std`.
      - Returns per-kinase stability DataFrame (`tier1_stable = freq >= 0.70`) and cohort
        Top-10 / Top-20 Jaccard & Spearman rank stability summaries.
    """
    Y = np.asarray(y_mat, dtype=np.float64)
    gmask = np.asarray(group_mask, dtype=bool)
    n_sites, n_samples = Y.shape
    n_k = len(kinase_accessions)

    # Observed cohort Smyth moderated-t + KSEA Z
    obs_t = smyth2004_moderated_t(
        Y,
        gmask,
        covariates=None,
        min_total_frac=min_total_frac,
        min_group_n=min_group_n,
        min_rest_n=min_group_n,
        compute_rank_checks=False,
    )
    obs_ksea = compute_weighted_ksea_z(
        t_stats=obs_t["t_mod"],
        posterior_probs=posterior_probs,
        tau=tau,
        min_support=min_support,
        site_trust_mask=site_trust_mask,
        kinase_expressed_mask=kinase_expressed_mask,
    )
    z_obs = obs_ksea["z_scores"]
    eligible = obs_ksea["eligible_mask"]
    support = obs_ksea["support_counts"]

    # Precompute normalized weights over ALL sites so each bootstrap simply subsets finite sites
    W_full, _, _ = build_thresholded_ksea_weight_matrix(
        posterior_probs,
        tau=tau,
        min_support=min_support,
        site_trust_mask=site_trust_mask,
        kinase_expressed_mask=kinase_expressed_mask,
    )
    # Keep raw thresholded weights on trusted sites so exact denominator adjusts if any site drops out
    P_thr = np.where(np.asarray(posterior_probs, dtype=np.float64) >= tau, posterior_probs, 0.0)
    if site_trust_mask is not None:
        P_thr = np.where(np.asarray(site_trust_mask, dtype=bool)[:, None], P_thr, 0.0)
    if kinase_expressed_mask is not None:
        P_thr = np.where(np.asarray(kinase_expressed_mask, dtype=bool)[None, :], P_thr, 0.0)
    P_thr_T = P_thr.T  # (K, N_sites)

    grp_idx = np.where(gmask)[0]
    rst_idx = np.where(~gmask)[0]
    ng_tot = len(grp_idx)
    nr_tot = len(rst_idx)
    boot_gmask = np.concatenate([np.ones(ng_tot, dtype=bool), np.zeros(nr_tot, dtype=bool)])

    rng = np.random.default_rng(seed)
    z_boot_mat = np.full((n_boot, n_k), np.nan, dtype=np.float64)
    jacc10 = np.full(n_boot, np.nan, dtype=np.float64)
    jacc20 = np.full(n_boot, np.nan, dtype=np.float64)
    spear_r = np.full(n_boot, np.nan, dtype=np.float64)

    elig_idx = np.where(eligible)[0]
    for b in range(n_boot):
        draw_g = grp_idx[rng.integers(0, ng_tot, size=ng_tot)]
        draw_r = rst_idx[rng.integers(0, nr_tot, size=nr_tot)]
        Y_b = Y[:, np.concatenate([draw_g, draw_r])]

        res_b = smyth2004_moderated_t(
            Y_b,
            boot_gmask,
            covariates=None,
            min_total_frac=min_total_frac,
            min_group_n=min_group_n,
            min_rest_n=min_group_n,
            compute_rank_checks=False,
        )
        t_b = res_b["t_mod"]
        fin_b = np.isfinite(t_b)
        if site_trust_mask is not None:
            fin_b = fin_b & np.asarray(site_trust_mask, dtype=bool)
        if int(np.sum(fin_b)) < 3:
            continue

        t_f = t_b[fin_b]
        sd_f = float(np.std(t_f, ddof=1))
        if sd_f < 1e-12:
            continue
        t_std_b = (t_f - float(np.mean(t_f))) / sd_f

        W_sub = P_thr_T[elig_idx][:, fin_b]  # (K_elig, N_fin)
        norms_b = np.sqrt(np.sum(W_sub ** 2, axis=1))
        supp_b = np.sum(W_sub > 0.0, axis=1)
        ok_b = (supp_b >= min_support) & (norms_b > 1e-12)
        if np.any(ok_b):
            z_b_elig = (W_sub[ok_b] @ t_std_b) / norms_b[ok_b]
            z_boot_mat[b, elig_idx[ok_b]] = z_b_elig

        jacc10[b] = _jaccard_topk(z_obs, z_boot_mat[b], 10)
        jacc20[b] = _jaccard_topk(z_obs, z_boot_mat[b], 20)
        both_fin = np.isfinite(z_obs) & np.isfinite(z_boot_mat[b])
        if int(np.sum(both_fin)) >= 3:
            r_val, _ = stats.spearmanr(z_obs[both_fin], z_boot_mat[b, both_fin])
            spear_r[b] = float(r_val) if np.isfinite(r_val) else np.nan

    # Per-kinase stability summary
    ci_lo = np.full(n_k, np.nan, dtype=np.float64)
    ci_hi = np.full(n_k, np.nan, dtype=np.float64)
    freq_sig = np.zeros(n_k, dtype=np.float64)
    freq_sign_consistent = np.zeros(n_k, dtype=np.float64)
    freq_top10 = np.zeros(n_k, dtype=np.float64)

    # Precompute Top-10 membership across bootstraps
    for b in range(n_boot):
        zb = z_boot_mat[b]
        fin_k = np.where(np.isfinite(zb))[0]
        if len(fin_k) > 0:
            k_eff = min(10, len(fin_k))
            t10 = fin_k[np.argsort(-np.abs(zb[fin_k]))[:k_eff]]
            freq_top10[t10] += 1.0 / float(n_boot)

    for j in elig_idx:
        col = z_boot_mat[:, j]
        fin_c = col[np.isfinite(col)]
        if len(fin_c) > 0:
            lo, hi = np.percentile(fin_c, [2.5, 97.5])
            ci_lo[j] = float(lo)
            ci_hi[j] = float(hi)
            # Gate V2 W-11: divide selection frequency strictly by n_boot (dropped draws count as unselected)
            freq_sig[j] = float(np.sum(np.abs(fin_c) >= z_sig_threshold) / float(n_boot))
            obs_sign = 1.0 if z_obs[j] >= 0.0 else -1.0
            freq_sign_consistent[j] = float(
                np.sum((np.abs(fin_c) >= z_sig_threshold) & (np.sign(fin_c) == obs_sign)) / float(n_boot)
            )

    tier1_stable = eligible & (freq_sign_consistent >= tier1_freq_threshold)

    per_kinase_df = pl.DataFrame(
        {
            "kinase_accession": list(kinase_accessions),
            "support_m_k": support,
            "is_eligible": eligible,
            "ksea_z_obs": z_obs,
            "boot_z_ci95_low": ci_lo,
            "boot_z_ci95_high": ci_hi,
            "boot_freq_abs_z_ge_thr": freq_sig,
            "boot_freq_sign_consistent_sig": freq_sign_consistent,
            "boot_freq_top10": freq_top10,
            "tier1_stable_ge_70pct": tier1_stable,
            "demoted_unstable_lt_70pct": eligible & (np.abs(z_obs) >= z_sig_threshold) & (~tier1_stable),
        }
    )

    def _dist_summary(arr: np.ndarray) -> dict[str, float]:
        fin_a = arr[np.isfinite(arr)]
        if len(fin_a) == 0:
            return {"mean": np.nan, "median": np.nan, "ci95_low": np.nan, "ci95_high": np.nan}
        lo, hi = np.percentile(fin_a, [2.5, 97.5])
        return {
            "mean": float(np.mean(fin_a)),
            "median": float(np.median(fin_a)),
            "ci95_low": float(lo),
            "ci95_high": float(hi),
        }

    return {
        "n_boot": int(n_boot),
        "tau": float(tau),
        "tier1_freq_threshold": float(tier1_freq_threshold),
        "per_kinase_stability": per_kinase_df,
        "top10_jaccard": _dist_summary(jacc10),
        "top20_jaccard": _dist_summary(jacc20),
        "spearman_rank_stability": _dist_summary(spear_r),
    }


def run_parsimonious_confounder_sensitivity_q2c(
    phospho_raw_df: pd.DataFrame,
    phospho_wu_resid_df: pd.DataFrame,
    clinical_df: pl.DataFrame,
    group_mask_by_sample: dict[str, bool],
    posterior_probs: np.ndarray,
    kinase_accessions: Sequence[str],
    site_ids_order: Sequence[str],
    tau: float = 0.25,
    min_support: int = 5,
    site_trust_mask: np.ndarray | None = None,
    kinase_expressed_mask: np.ndarray | None = None,
    min_total_frac: float = 0.50,
    min_group_n: int = 5,
) -> dict[str, Any]:
    """
    Q2c Small-Sample Covariate Discipline:
    Never fit saturated plex/channel/purity/ischemia dummies inside small subtypes (`n = 14` Her2).
    Instead evaluate 5 parsimonious single-confounder sensitivity arms:
      1. `baseline_unadjusted`
      2. `plus_estimate_tumor_purity` (`+ ESTIMATE_TUMORPURITY`)
      3. `plus_ischemia_time` (`+ ISCHEMIA_TIME_IN_MINUTES`)
      4. `single_plex_n115_only` (strictly excluding the `7` multi-plex replicates)
      5. `wu2011_protein_residuals`.
    """
    clin = clinical_df.to_pandas().set_index("SAMPLE_ID")
    sample_cols = [c for c in phospho_raw_df.columns if c in clin.index and c in group_mask_by_sample]
    gmask = np.array([bool(group_mask_by_sample[c]) for c in sample_cols], dtype=bool)
    Y_raw = phospho_raw_df.loc[list(site_ids_order), sample_cols].to_numpy(dtype=np.float64)

    purity = pd.to_numeric(clin.loc[sample_cols, "ESTIMATE_TUMORPURITY"], errors="coerce").to_numpy(dtype=np.float64)
    ischemia = pd.to_numeric(clin.loc[sample_cols, "ISCHEMIA_TIME_IN_MINUTES"], errors="coerce").to_numpy(dtype=np.float64)
    mplex_col = "is_multiplex_replicate" if "is_multiplex_replicate" in clin.columns else "IS_MULTIPLEX_REPLICATE"
    is_mplex = clin.loc[sample_cols, mplex_col].astype(bool).to_numpy()
    single_plex_mask = ~is_mplex

    arm_z: dict[str, np.ndarray] = {}
    arm_meta: list[dict[str, Any]] = []

    def _run_arm(name: str, Y_in: np.ndarray, gm_in: np.ndarray, cov_in: np.ndarray | None, p_probs: np.ndarray, s_trust: np.ndarray | None) -> None:
        res_t = smyth2004_moderated_t(
            Y_in,
            gm_in,
            covariates=cov_in,
            min_total_frac=min_total_frac,
            min_group_n=min_group_n,
            min_rest_n=min_group_n,
            compute_rank_checks=False,
        )
        res_k = compute_weighted_ksea_z(
            t_stats=res_t["t_mod"],
            posterior_probs=p_probs,
            tau=tau,
            min_support=min_support,
            site_trust_mask=s_trust,
            kinase_expressed_mask=kinase_expressed_mask,
        )
        arm_z[name] = res_k["z_scores"]
        arm_meta.append(
            {
                "sensitivity_arm": name,
                "n_samples": int(Y_in.shape[1]),
                "n_group": int(np.sum(gm_in)),
                "n_sites_evaluated": int(res_t["n_evaluated"]),
                "n_kinases_eligible": int(np.sum(res_k["eligible_mask"])),
            }
        )

    # 1. Baseline unadjusted
    _run_arm("baseline_unadjusted", Y_raw, gmask, None, posterior_probs, site_trust_mask)
    # 2. + ESTIMATE_TUMORPURITY (single continuous covariate)
    _run_arm("plus_estimate_tumor_purity", Y_raw, gmask, purity, posterior_probs, site_trust_mask)
    # 3. + ISCHEMIA_TIME_IN_MINUTES (single continuous covariate)
    _run_arm("plus_ischemia_time", Y_raw, gmask, ischemia, posterior_probs, site_trust_mask)
    # 4. Single-plex only (n = 115, excluding 7 multi-plex replicates)
    if int(np.sum(gmask[single_plex_mask])) >= min_group_n:
        _run_arm(
            "single_plex_n115_only",
            Y_raw[:, single_plex_mask],
            gmask[single_plex_mask],
            None,
            posterior_probs,
            site_trust_mask,
        )
    # 5. Wu 2011 protein-abundance phospho-residuals
    wu_keep_idx = [i for i, sid in enumerate(site_ids_order) if sid in phospho_wu_resid_df.index]
    wu_samples = [c for c in sample_cols if c in phospho_wu_resid_df.columns]
    if wu_keep_idx and len(wu_samples) >= min_group_n * 2:
        wu_sids = [site_ids_order[i] for i in wu_keep_idx]
        Y_wu = phospho_wu_resid_df.loc[wu_sids, wu_samples].to_numpy(dtype=np.float64)
        gm_wu = np.array([bool(group_mask_by_sample[c]) for c in wu_samples], dtype=bool)
        st_wu = None if site_trust_mask is None else np.asarray(site_trust_mask, dtype=bool)[wu_keep_idx]
        _run_arm("wu2011_protein_residuals", Y_wu, gm_wu, None, posterior_probs[wu_keep_idx], st_wu)

    # Compare every sensitivity arm back to baseline_unadjusted
    z_base = arm_z["baseline_unadjusted"]
    concordance_rows: list[dict[str, Any]] = []
    for rec in arm_meta:
        aname = rec["sensitivity_arm"]
        za = arm_z[aname]
        both = np.isfinite(z_base) & np.isfinite(za)
        rho = float(stats.spearmanr(z_base[both], za[both])[0]) if int(np.sum(both)) >= 3 else np.nan
        j10 = _jaccard_topk(z_base, za, 10)
        concordance_rows.append(
            {
                **rec,
                "spearman_vs_baseline": rho,
                "top10_jaccard_vs_baseline": j10,
            }
        )

    z_table_dict: dict[str, Any] = {"kinase_accession": list(kinase_accessions)}
    for aname, zv in arm_z.items():
        z_table_dict[f"z_{aname}"] = zv

    return {
        "concordance_summary": pl.DataFrame(concordance_rows),
        "kinase_z_by_arm": pl.DataFrame(z_table_dict),
    }
