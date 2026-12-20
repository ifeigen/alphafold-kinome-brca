"""
Slice 2 — Q1b PU-Aware Trust-Tier Calibration & Mechanistic Failure-Mode Audit.

Strictly enforces Gate V1 contracts (`plan.md` §3.1 Q1b):
  1. Decoupled PU/MNAR calibration (Blocker 5):
       (i)   PU-invariant relative calibration: tier monotonicity (Spearman rho),
             empirical Top-1/5/10 hit rates, precision@k, lift over random, and
             logistic reliability slope; plus `ETD@10 >= 1.25` vs singleton-rescue
             `ETD@10 >= 1.25 OR P >= 0.25`.
       (ii)  SCAR multiplicative scaling (`c = pi_obs / pi_AFK`) vs Bayes prior-odds
             recalibration stratified by kinase study-frequency bins (top-10 hubs vs
             mid-tier vs understudied/dark).
       (iii) Raw unadjusted ECE & Brier explicitly flagged `is_unadjusted_pu_artifact=True`.
  2. Ghost-Kinase failure mode in linear FPKM space (`FPKM = 2^x`, `NA -> 0.0`,
     4 HGNC aliases fixed; `3 x 2` linear-FPKM sensitivity grid, overall & per PAM50).
  3. AFDB `pLDDT` disk-cached fetcher (`AF-<ACC>-F1-confidence_v6.json`), `768`-aa crop
     ceiling, `Stratum 2` multi-subunit scaffolding audit (`MTOR`, `CDK1/2/4/6`,
     `CSNK2A1/2`, `PRKAA1/2`), directional catalytic phospho-priming (`GSK3A/B` strict `+4`,
     `CSNK1A1/D/E` strict `-3`, excluding `PLK1`, including `2_2` cis peptides), and
     `pY` / `S/T` catalog coverage boundary.
"""

from __future__ import annotations

import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import pandas as pd
import polars as pl
import requests
from scipy import stats
from sklearn.linear_model import LogisticRegression

from src import CACHE_DIR, SEED
from src.benchmark_q1a import compute_retrieval_metrics
from src.io_harmonize import AFK_TO_CPTAC_ALIASES

TIER_ORDER: tuple[str, ...] = ("very low", "low", "medium", "high", "very high")

# Obligate trans-subunit / scaffolding S/T kinases (Blocker/Warning 1)
MULTISUBUNIT_SCAFFOLD_KINASES: frozenset[str] = frozenset(
    {
        "P42345",  # MTOR (mTORC1 Raptor / mTORC2 Rictor-SIN1)
        "P11802",  # CDK4 (Cyclin D)
        "Q00534",  # CDK6 (Cyclin D)
        "P06493",  # CDK1 (Cyclin B)
        "P24941",  # CDK2 (Cyclin E/A)
        "P68400",  # CSNK2A1 (CK2beta)
        "P19784",  # CSNK2A2 (CK2beta)
        "Q13131",  # PRKAA1 (AMPK beta/gamma)
        "P54646",  # PRKAA2 (AMPK beta/gamma)
    }
)

# Strictly directional catalytic phospho-priming kinases (Warning 1 — PLK1 explicitly excluded)
GSK3_KINASES: frozenset[str] = frozenset({"P49840", "P49841"})               # strict +4 priming
CSNK1_KINASES: frozenset[str] = frozenset({"P48729", "P48730", "P49674"})    # strict -3 priming


def _expected_calibration_error(probs: np.ndarray, labels: np.ndarray, n_bins: int = 10) -> float:
    if len(probs) == 0:
        return np.nan
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = float(len(probs))
    for i in range(n_bins):
        lo, hi = edges[i], edges[i + 1]
        mask = (probs >= lo) & (probs <= hi if i == n_bins - 1 else probs < hi)
        if np.any(mask):
            ece += (np.sum(mask) / n) * abs(float(np.mean(labels[mask])) - float(np.mean(probs[mask])))
    return float(ece)


def assign_kinase_study_frequency_bins(
    omnipath_manual_st: pl.DataFrame,
    kinase_accessions: Sequence[str],
) -> dict[str, str]:
    """
    Partition the 372 AFK kinases into study-frequency bins for Blocker 5 MNAR audit:
      - `top10_hub`: top-10 most-annotated kinases in manually curated OmniPath (~36.6% of pairs)
      - `mid_tier`: >= 20 curated S/T substrates (outside top-10)
      - `understudied_dark`: < 20 curated S/T substrates
    """
    counts = (
        omnipath_manual_st.group_by("enzyme")
        .len()
        .sort("len", descending=True)
    )
    cnt_map = dict(zip(counts["enzyme"].to_list(), counts["len"].to_list()))
    ranked = sorted(kinase_accessions, key=lambda k: cnt_map.get(k, 0), reverse=True)
    top10 = set(ranked[:10])
    bins: dict[str, str] = {}
    for k in kinase_accessions:
        if k in top10:
            bins[k] = "top10_hub"
        elif cnt_map.get(k, 0) >= 20:
            bins[k] = "mid_tier"
        else:
            bins[k] = "understudied_dark"
    return bins


def audit_pu_aware_calibration(
    afk_scores: np.ndarray,
    etd10: np.ndarray,
    tiers: Sequence[str],
    true_mask: np.ndarray,
    kinase_accessions: Sequence[str],
    kinase_study_bins: dict[str, str],
) -> dict[str, Any]:
    """
    Blocker 5 contract — Decoupled PU/MNAR trust-tier calibration & singleton rescue audit.
    """
    scores = np.asarray(afk_scores, dtype=np.float64)
    truth = np.asarray(true_mask, dtype=bool)
    etd = np.asarray(etd10, dtype=np.float64)
    tier_arr = np.asarray([str(t).strip().lower() for t in tiers])

    valid = truth.sum(axis=1) > 0
    scores = scores[valid]
    truth = truth[valid]
    etd = etd[valid]
    tier_arr = tier_arr[valid]
    n_sites, n_k = scores.shape
    base_rate = float(truth.mean()) if truth.size else np.nan

    # (i) PU-invariant relative tier calibration
    tier_rows: list[dict[str, Any]] = []
    for t_idx, tier_name in enumerate(TIER_ORDER):
        tmask = tier_arr == tier_name
        ns = int(np.sum(tmask))
        if ns == 0:
            tier_rows.append(
                {
                    "tier": tier_name,
                    "tier_rank": t_idx,
                    "n_sites": 0,
                    "top1_hit_rate": np.nan,
                    "top5_hit_rate": np.nan,
                    "top10_hit_rate": np.nan,
                    "top1_lift_over_random": np.nan,
                    "mean_top1_prob": np.nan,
                }
            )
            continue
        m = compute_retrieval_metrics(scores[tmask], truth[tmask])
        mean_pos_per_site = float(truth[tmask].sum(axis=1).mean())
        random_top1 = mean_pos_per_site / float(n_k)
        tier_rows.append(
            {
                "tier": tier_name,
                "tier_rank": t_idx,
                "n_sites": ns,
                "top1_hit_rate": m["top1_recall"],
                "top5_hit_rate": m["top5_recall"],
                "top10_hit_rate": m["top10_recall"],
                "top1_lift_over_random": float(m["top1_recall"] / max(random_top1, 1e-12)),
                "mean_top1_prob": float(np.mean(np.max(scores[tmask], axis=1))),
            }
        )

    valid_tiers = [r for r in tier_rows if r["n_sites"] > 0]
    tier_top1_vals = [float(r["top1_hit_rate"]) for r in valid_tiers]
    if len(valid_tiers) >= 3 and len(set(tier_top1_vals)) >= 2:
        rho_mono, p_mono = stats.spearmanr(
            [r["tier_rank"] for r in valid_tiers],
            tier_top1_vals,
        )
    else:
        rho_mono, p_mono = np.nan, np.nan

    # Logistic reliability slope (logit(P_AFK) -> observed positive; PU-invariant monotonicity check)
    p_flat = np.clip(scores.ravel(), 1e-6, 1.0 - 1e-6)
    y_flat = truth.ravel().astype(np.int32)
    logit_p = np.log(p_flat / (1.0 - p_flat)).reshape(-1, 1)
    if len(np.unique(y_flat)) == 2:
        lr = LogisticRegression(alpha=1e-6, solver="lbfgs", max_iter=500)
        lr.fit(logit_p, y_flat)
        rel_slope = float(lr.coef_[0, 0])
        rel_intercept = float(lr.intercept_[0])
    else:
        rel_slope, rel_intercept = np.nan, np.nan

    # Singleton rescue filter comparison: ETD@10 >= 1.25 vs (ETD@10 >= 1.25 OR max_P >= 0.25)
    max_p = np.max(scores, axis=1)
    etd_pass = etd >= 1.25
    union_pass = etd_pass | (max_p >= 0.25)
    rescued_only = (~etd_pass) & (max_p >= 0.25)

    def _rule_stats(mask: np.ndarray) -> dict[str, Any]:
        if not np.any(mask):
            return {"n_sites": 0, "frac_retained": 0.0, "top1_hit_rate": np.nan, "top5_hit_rate": np.nan}
        m = compute_retrieval_metrics(scores[mask], truth[mask])
        return {
            "n_sites": int(np.sum(mask)),
            "frac_retained": float(np.mean(mask)),
            "top1_hit_rate": m["top1_recall"],
            "top5_hit_rate": m["top5_recall"],
        }

    # (ii) SCAR vs Bayes prior-odds sensitivity stratified by kinase study-frequency bins
    bin_rows: list[dict[str, Any]] = []
    k_bins_arr = np.asarray([kinase_study_bins.get(k, "understudied_dark") for k in kinase_accessions])
    for bname in ("all_kinases", "top10_hub", "mid_tier", "understudied_dark"):
        col_mask = np.ones(n_k, dtype=bool) if bname == "all_kinases" else (k_bins_arr == bname)
        if not np.any(col_mask):
            continue
        pb = np.clip(scores[:, col_mask].ravel(), 1e-6, 1.0 - 1e-6)
        yb = truth[:, col_mask].ravel().astype(np.float64)
        pi_obs = float(np.mean(yb))
        pi_afk = float(np.mean(pb))
        c_scar = pi_obs / max(pi_afk, 1e-12)
        p_scar = np.clip(pb * c_scar, 0.0, 1.0)

        # Bayes prior-odds shift from pi_afk -> pi_obs
        if 0.0 < pi_obs < 1.0 and 0.0 < pi_afk < 1.0:
            odds_ratio = (pi_obs / (1.0 - pi_obs)) / (pi_afk / (1.0 - pi_afk))
            p_odds = (pb / (1.0 - pb)) * odds_ratio
            p_bayes = p_odds / (1.0 + p_odds)
        else:
            p_bayes = p_scar

        bin_rows.append(
            {
                "study_bin": bname,
                "n_kinases": int(np.sum(col_mask)),
                "pi_obs": pi_obs,
                "pi_afk": pi_afk,
                "scar_c_factor": float(c_scar),
                "ece_scar_adjusted": _expected_calibration_error(p_scar, yb),
                "ece_bayes_prior_adjusted": _expected_calibration_error(p_bayes, yb),
                "ece_raw_unadjusted_pu_artifact": _expected_calibration_error(pb, yb),
                "brier_raw_unadjusted_pu_artifact": float(np.mean((pb - yb) ** 2)),
                "is_unadjusted_pu_artifact": True,
            }
        )

    return {
        "n_sites_evaluated": n_sites,
        "base_positive_rate": base_rate,
        "tier_table": tier_rows,
        "tier_monotonicity_spearman_rho": float(rho_mono) if np.isfinite(rho_mono) else np.nan,
        "tier_monotonicity_p": float(p_mono) if np.isfinite(p_mono) else np.nan,
        "logistic_reliability_slope": rel_slope,
        "logistic_reliability_intercept": rel_intercept,
        "filter_etd_ge_1_25": _rule_stats(etd_pass),
        "filter_union_etd_or_p025": _rule_stats(union_pass),
        "singleton_rescued_only": _rule_stats(rescued_only),
        "pu_mnar_study_bin_calibration": bin_rows,
    }


def audit_ghost_kinases_linear_fpkm(
    afk_scores: np.ndarray,
    kinase_accessions: Sequence[str],
    afk_meta_df: pl.DataFrame,
    fpkm_linear_df: pd.DataFrame,
    protein_df: pd.DataFrame,
    clinical_df: pl.DataFrame,
    fpkm_thresholds: tuple[float, ...] = (0.1, 1.0, 5.0),
    prevalence_thresholds: tuple[float, ...] = (0.10, 0.25),
) -> tuple[pl.DataFrame, pl.DataFrame]:
    """
    Blocker 1 + Q1b(2): Quantify Top-1, Top-3, and Top-5 Ghost-Kinase rates in
    **linear FPKM space** (`FPKM = 2^x`, `NA -> 0.0`, 4 HGNC aliases harmonized)
    across the `3 x 2` sensitivity grid, overall and per PAM50 subtype.
    """
    acc_to_name = dict(zip(afk_meta_df["kinase_accession"].to_list(), afk_meta_df["kinase_name"].to_list()))
    clin_pd = clinical_df.to_pandas().set_index("SAMPLE_ID")
    common_mrna = [c for c in fpkm_linear_df.columns if c in clin_pd.index]
    common_prot = [c for c in protein_df.columns if c in clin_pd.index]
    clin_mrna = clin_pd.loc[common_mrna]

    # Map each AFK kinase accession -> linear FPKM vector & protein detection vector
    avail_mrna = set(fpkm_linear_df.index)
    avail_prot = set(protein_df.index)
    n_k = len(kinase_accessions)

    k_fpkm = np.zeros((n_k, len(common_mrna)), dtype=np.float64)
    k_prot_det = np.zeros((n_k, len(common_prot)), dtype=bool)
    k_has_mrna_row = np.zeros(n_k, dtype=bool)

    for j, acc in enumerate(kinase_accessions):
        name = acc_to_name[acc]
        sym_m = name if name in avail_mrna else AFK_TO_CPTAC_ALIASES.get(name, "")
        if sym_m in avail_mrna:
            k_fpkm[j] = fpkm_linear_df.loc[sym_m, common_mrna].to_numpy(dtype=np.float64)
            k_has_mrna_row[j] = True
        sym_p = name if name in avail_prot else AFK_TO_CPTAC_ALIASES.get(name, "")
        if sym_p in avail_prot:
            k_prot_det[j] = np.isfinite(protein_df.loc[sym_p, common_prot].to_numpy(dtype=np.float64))

    # Precompute top-1, top-3, top-5 kinase indices for every site
    scores = np.asarray(afk_scores, dtype=np.float64)
    top5_idx = np.argsort(-scores, axis=1)[:, :5]

    cohorts: list[tuple[str, np.ndarray]] = [("ALL_TUMORS", np.ones(len(common_mrna), dtype=bool))]
    pam_arr = clin_mrna["PAM50"].astype(str).to_numpy()
    for sub in ("Her2", "Basal", "LumA", "LumB"):
        m = pam_arr == sub
        if np.any(m):
            cohorts.append((sub, m))

    prot_idx_map = {s: i for i, s in enumerate(common_prot)}
    grid_rows: list[dict[str, Any]] = []
    primary_ghost_rows: list[dict[str, Any]] = []

    for cohort_name, smask in cohorts:
        prot_cols_c = [prot_idx_map[s] for s, keep in zip(common_mrna, smask) if keep and s in prot_idx_map]
        prot_detected_any = (
            np.any(k_prot_det[:, prot_cols_c], axis=1) if prot_cols_c else np.zeros(n_k, dtype=bool)
        )
        for fpkm_thr in fpkm_thresholds:
            frac_expr = np.mean(k_fpkm[:, smask] >= fpkm_thr, axis=1)
            for prev_thr in prevalence_thresholds:
                # Ghost kinase: below linear-FPKM prevalence AND undetected in global proteome
                is_ghost = (frac_expr < prev_thr) & (~prot_detected_any)
                top1_ghost = float(np.mean(is_ghost[top5_idx[:, 0]]))
                top3_any_ghost = float(np.mean(np.any(is_ghost[top5_idx[:, :3]], axis=1)))
                top5_any_ghost = float(np.mean(np.any(is_ghost[top5_idx[:, :5]], axis=1)))

                grid_rows.append(
                    {
                        "cohort": cohort_name,
                        "n_tumors": int(np.sum(smask)),
                        "fpkm_linear_threshold": float(fpkm_thr),
                        "prevalence_threshold": float(prev_thr),
                        "n_ghost_kinases_of_372": int(np.sum(is_ghost)),
                        "top1_ghost_rate": top1_ghost,
                        "top3_any_ghost_rate": top3_any_ghost,
                        "top5_any_ghost_rate": top5_any_ghost,
                    }
                )
                if cohort_name == "ALL_TUMORS" and np.isclose(fpkm_thr, 1.0) and np.isclose(prev_thr, 0.10):
                    for j, acc in enumerate(kinase_accessions):
                        primary_ghost_rows.append(
                            {
                                "kinase_accession": acc,
                                "kinase_name": acc_to_name[acc],
                                "has_cptac_mrna_row": bool(k_has_mrna_row[j]),
                                "frac_tumors_fpkm_ge_1_0": float(frac_expr[j]),
                                "detected_in_proteome": bool(prot_detected_any[j]),
                                "is_ghost_primary": bool(is_ghost[j]),
                            }
                        )

    return pl.DataFrame(grid_rows), pl.DataFrame(primary_ghost_rows)


def fetch_afdb_plddt_cached(
    accessions: Sequence[str],
    cache_dir: Path = CACHE_DIR / "afdb_plddt",
    allow_network: bool = False,
    max_workers: int = 8,
) -> dict[str, np.ndarray]:
    """
    Bounded-concurrency, disk-cached fetcher for AFDB residue-level pLDDT JSON
    (`https://alphafold.ebi.ac.uk/files/AF-<ACC>-F1-confidence_v6.json`).
    Note: strictly matches exact canonical UniProt accessions (no blind `-N` stripping!).
    """
    cache_dir.mkdir(parents=True, exist_ok=True)
    uniq = sorted({a.strip() for a in accessions if a and "-" not in a})
    out: dict[str, np.ndarray] = {}

    def _load_one(acc: str) -> tuple[str, np.ndarray | None]:
        fpath = cache_dir / f"AF-{acc}-F1-confidence_v6.json"
        if fpath.exists():
            data = json.loads(fpath.read_text(encoding="utf-8"))
            if isinstance(data, dict) and "confidenceScore" in data:
                return acc, np.asarray(data["confidenceScore"], dtype=np.float32)
            return acc, None
        if not allow_network:
            return acc, None
        url = f"https://alphafold.ebi.ac.uk/files/AF-{acc}-F1-confidence_v6.json"
        try:
            resp = requests.get(url, timeout=15)
            if resp.status_code == 200:
                fpath.write_text(resp.text, encoding="utf-8")
                data = resp.json()
                if isinstance(data, dict) and "confidenceScore" in data:
                    return acc, np.asarray(data["confidenceScore"], dtype=np.float32)
            elif resp.status_code == 404:
                fpath.write_text("{}", encoding="utf-8")
        except requests.RequestException:
            pass
        return acc, None

    with ThreadPoolExecutor(max_workers=max_workers) as ex:
        for acc, arr in ex.map(_load_one, uniq):
            if arr is not None:
                out[acc] = arr
    return out


def detect_directional_primed_sites(
    site_meta_df: pl.DataFrame,
) -> dict[str, set[tuple[str, int, str]]]:
    """
    Warning 1 contract — Strictly directional catalytic phospho-priming detector
    incorporating BOTH localized `1_1` sites AND localized `2_2` cis-double peptides
    (explicitly EXCLUDING `PLK1`):
      - `gsk3_plus4_primed`: site `(acc, pos, aa)` has a co-observed CPTAC phosphosite
        on the SAME `uniprot_accession` at **exact `pos + 4`** (S/T).
      - `csnk1_minus3_primed`: site `(acc, pos, aa)` has a co-observed CPTAC phosphosite
        on the SAME `uniprot_accession` at **exact `pos - 3`** (S/T).
    """
    # Collect all observed S/T coordinates per exact uniprot_accession (from 1_1 and 2_2 cis pairs)
    acc_to_positions: dict[str, set[int]] = {}
    for r in site_meta_df.iter_rows(named=True):
        acc = r["uniprot_accession"]
        if acc is None:
            continue
        if r["is_localized_single"] and r["is_st"]:
            acc_to_positions.setdefault(acc, set()).add(int(r["residue_number"]))
        elif r["is_cis_double_site"]:
            if r["residue_type"] in ("S", "T"):
                acc_to_positions.setdefault(acc, set()).add(int(r["residue_number"]))
            if r["second_residue_type"] in ("S", "T"):
                acc_to_positions.setdefault(acc, set()).add(int(r["second_residue_number"]))

    gsk3_primed: set[tuple[str, int, str]] = set()
    csnk1_primed: set[tuple[str, int, str]] = set()

    for r in site_meta_df.iter_rows(named=True):
        acc = r["uniprot_accession"]
        if acc is None or not (r["is_localized_single"] and r["is_st"]):
            continue
        pos = int(r["residue_number"])
        aa = str(r["residue_type"]).upper()
        obs_pos = acc_to_positions.get(acc, set())
        if (pos + 4) in obs_pos:
            gsk3_primed.add((acc, pos, aa))
        if (pos - 3) in obs_pos:
            csnk1_primed.add((acc, pos, aa))

    return {
        "gsk3_plus4_primed": gsk3_primed,
        "csnk1_minus3_primed": csnk1_primed,
    }


def audit_mechanistic_failure_modes(
    afk_scores: np.ndarray,
    true_mask: np.ndarray,
    site_records: pl.DataFrame,
    kinase_accessions: Sequence[str],
    protein_lengths: dict[str, int],
    plddt_map: dict[str, np.ndarray] | None = None,
    primed_sets: dict[str, set[tuple[str, int, str]]] | None = None,
    stratum_label: str = "stratum2a",
) -> pl.DataFrame:
    """
    Q1b(3) mechanistic failure-mode stratification:
      - AFDB residue pLDDT bins (`<50`, `50-70`, `70-90`, `>=90`),
      - 768-aa crop ceiling (`<= 768` vs `> 768`),
      - Obligate multi-subunit/scaffolding kinases vs monomeric S/T kinases
        (intended to be called on BOTH `Stratum 2` and `Stratum 1` per Warning 1!),
      - Directional catalytic priming (`GSK3 +4`, `CSNK1 -3`; `PLK1` excluded).
    """
    scores = np.asarray(afk_scores, dtype=np.float64)
    truth = np.asarray(true_mask, dtype=bool)
    k_arr = np.asarray(list(kinase_accessions))
    ms_cols = np.array([k in MULTISUBUNIT_SCAFFOLD_KINASES for k in k_arr], dtype=bool)
    gsk3_cols = np.array([k in GSK3_KINASES for k in k_arr], dtype=bool)
    csnk1_cols = np.array([k in CSNK1_KINASES for k in k_arr], dtype=bool)

    accs = site_records["substrate_accession"].to_list()
    poss = site_records["residue_number"].to_list()
    aas = site_records["residue_type"].to_list()

    rows: list[dict[str, Any]] = []

    def _record_stratum(axis: str, group: str, smask: np.ndarray, tmask_override: np.ndarray | None = None) -> None:
        tr = truth if tmask_override is None else tmask_override
        valid = smask & (tr.sum(axis=1) > 0)
        if not np.any(valid):
            return
        m = compute_retrieval_metrics(scores[valid], tr[valid])
        rows.append(
            {
                "stratum_source": stratum_label,
                "failure_axis": axis,
                "subgroup": group,
                "n_sites": m["n_sites"],
                "mtkr": m["mtkr"],
                "top1_recall": m["top1_recall"],
                "top5_recall": m["top5_recall"],
                "top10_recall": m["top10_recall"],
                "mean_site_auprc": m["mean_site_auprc"],
            }
        )

    # 1. 768-aa crop ceiling
    lengths = np.array([protein_lengths.get(a, -1) for a in accs], dtype=np.int32)
    _record_stratum("crop_768aa", "len_le_768", (lengths > 0) & (lengths <= 768))
    _record_stratum("crop_768aa", "len_gt_768", lengths > 768)

    # 2. Multi-subunit vs monomeric ground-truth sites
    has_ms_true = np.any(truth[:, ms_cols], axis=1)
    has_mono_only = (truth.sum(axis=1) > 0) & (~has_ms_true)
    _record_stratum("multisubunit_complex", "multisubunit_target_sites", has_ms_true, truth & ms_cols[None, :])
    _record_stratum("multisubunit_complex", "monomeric_only_sites", has_mono_only, truth)

    # 3. AFDB pLDDT stratification
    if plddt_map:
        plddts = np.full(len(accs), np.nan, dtype=np.float64)
        for i, (a, p) in enumerate(zip(accs, poss)):
            arr = plddt_map.get(a)
            if arr is not None and 1 <= p <= len(arr):
                plddts[i] = float(arr[p - 1])
        _record_stratum("afdb_plddt", "very_low_disordered_lt50", plddts < 50.0)
        _record_stratum("afdb_plddt", "low_50_to_70", (plddts >= 50.0) & (plddts < 70.0))
        _record_stratum("afdb_plddt", "confident_70_to_90", (plddts >= 70.0) & (plddts < 90.0))
        _record_stratum("afdb_plddt", "very_high_core_ge90", plddts >= 90.0)

    # 4. Directional catalytic priming (GSK3 strict +4, CSNK1 strict -3; PLK1 excluded)
    if primed_sets:
        keys = list(zip(accs, poss, aas))
        gsk_p = np.array([k in primed_sets.get("gsk3_plus4_primed", set()) for k in keys], dtype=bool)
        ck1_p = np.array([k in primed_sets.get("csnk1_minus3_primed", set()) for k in keys], dtype=bool)
        gsk_truth = truth & gsk3_cols[None, :]
        ck1_truth = truth & csnk1_cols[None, :]
        _record_stratum("directional_priming_gsk3_plus4", "primed_plus4", gsk_p, gsk_truth)
        _record_stratum("directional_priming_gsk3_plus4", "unprimed", ~gsk_p, gsk_truth)
        _record_stratum("directional_priming_csnk1_minus3", "primed_minus3", ck1_p, ck1_truth)
        _record_stratum("directional_priming_csnk1_minus3", "unprimed", ~ck1_p, ck1_truth)

    return pl.DataFrame(
        rows,
        schema={
            "stratum_source": pl.Utf8,
            "failure_axis": pl.Utf8,
            "subgroup": pl.Utf8,
            "n_sites": pl.Int32,
            "mtkr": pl.Float64,
            "top1_recall": pl.Float64,
            "top5_recall": pl.Float64,
            "top10_recall": pl.Float64,
            "mean_site_auprc": pl.Float64,
        },
    )


def audit_py_and_catalog_coverage_gap(
    site_meta_df: pl.DataFrame,
    afk_catalog_sites: set[tuple[str, int, str]],
) -> dict[str, Any]:
    """
    Q1b(4): Quantify exact CPTAC-BRCA coverage lost to (i) pY exclusion (`0` TK in AFK)
    and (ii) localized `1_1` S/T sites absent from AFK's 211,888-site human catalog.
    """
    st_11 = site_meta_df.filter(pl.col("is_localized_single") & pl.col("is_st"))
    py_11 = site_meta_df.filter(pl.col("is_localized_single") & pl.col("is_py"))
    st_mapped = st_11.filter(pl.col("uniprot_accession").is_not_null())

    n_in_afk = sum(
        1
        for r in st_mapped.iter_rows(named=True)
        if (str(r["uniprot_accession"]), int(r["residue_number"]), str(r["residue_type"]).upper()) in afk_catalog_sites
    )
    return {
        "cptac_localized_1_1_total": int(st_11.height + py_11.height),
        "cptac_localized_1_1_st": int(st_11.height),
        "cptac_localized_1_1_py_excluded_by_afk": int(py_11.height),
        "py_fraction_of_localized_1_1": float(py_11.height / max(st_11.height + py_11.height, 1)),
        "cptac_st_uniprot_mapped": int(st_mapped.height),
        "cptac_st_unmapped_dropped": int(st_11.height - st_mapped.height),
        "cptac_st_present_in_afk_catalog": int(n_in_afk),
        "cptac_st_absent_from_afk_catalog": int(st_mapped.height - n_in_afk),
        "afk_catalog_coverage_of_mapped_st": float(n_in_afk / max(st_mapped.height, 1)),
    }
