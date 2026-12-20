"""
Slice 4 — Q2a Exact Python Smyth (2004) Moderated-t & Dual Dark-Site Contrasts.

Strictly enforces Gate V1 Blocker 8 (`plan.md` §3.2 Q2a):
  1. Strict dark-site filter: localized `1_1` S/T sites mapped cleanly to `AFK`
     (`>= 50%` non-missing across cohort, `>= 5` non-missing inside target subtype)
     with ZERO curated upstream kinases in `OmniPath` (manual curated) ∪ `SIGNOR 4.0`
     ∪ expanded `GPS 6.0` (human + mouse->human orthologs), strictly preserving `-N`
     isoform accessions.
  2. Exact Python **Smyth (2004)** empirical-Bayes moderated-t (`fit_f_dist_smyth2004` +
     `smyth2004_moderated_t`) for unequal site-specific degrees of freedom `d_g`:
       - `e_g = log(s_g^2) - digamma(d_g/2) + log(d_g/2)`
       - Invert trigamma `polygamma(1, d_0/2) = max(var(e) - mean(polygamma(1, d_g/2)), 0)`
         via `scipy.optimize.brentq`, handling excess variance <= 0 -> `d_0 = inf` cleanly.
       - `s_0^2 = exp(mean(e) + digamma(d_0/2) - log(d_0/2))` (or `exp(mean(e))` if `d_0 = inf`).
       - Posterior variance `s_tilde_g^2 = (d_0 * s_0^2 + d_g * s_g^2) / (d_0 + d_g)`.
       - Moderated t `t_tilde_g = beta_g / (s_tilde_g * sqrt(v_g))` on `d_0 + d_g` df.
  3. Dual contrasts on (a) raw batch-audited phosphosite abundance and (b) Wu et al. (2011)
     substrate protein-abundance phospho-residuals across primary `PAM50` (`Her2`, `Basal`,
     `LumA`, `LumB`) + mandatory `HER2` sensitivity definitions
     `ERBB2_PROTEOGENOMIC_STATUS_NORM == positive` (`n = 15`) and `NMF_CLUSTER == HER2-I` (`n = 23`),
     paired with Welch t-test and Mann-Whitney U rank checks.
"""

from __future__ import annotations

from typing import Any, Sequence

import numpy as np
import pandas as pd
import polars as pl
from scipy import optimize, special, stats
from statsmodels.stats.multitest import multipletests


def fit_f_dist_smyth2004(
    s2: np.ndarray,
    df: np.ndarray,
) -> tuple[float, float]:
    """
    Exact Python implementation of Smyth (2004) / R `limma::fitFDist` for unequal
    feature-specific degrees of freedom `df_g`.

    Returns `(d0, s0_sq)`:
      - When empirical excess variance `var(e) - mean(trigamma(df/2)) <= 0`,
        returns `(np.inf, exp(mean(e)))` cleanly matching `limma::fitFDist`.
    """
    s2_arr = np.asarray(s2, dtype=np.float64)
    df_arr = np.asarray(df, dtype=np.float64)
    valid = np.isfinite(s2_arr) & (s2_arr > 0.0) & np.isfinite(df_arr) & (df_arr > 0.0)
    if int(np.sum(valid)) < 2:
        return np.inf, float(np.nanmedian(s2_arr[valid])) if np.any(valid) else np.nan

    s2_v = s2_arr[valid]
    df_v = df_arr[valid]
    half_df = 0.5 * df_v

    z = np.log(s2_v)
    e = z - special.digamma(half_df) + np.log(half_df)
    e_mean = float(np.mean(e))
    e_var = float(np.var(e, ddof=1))
    mean_trigamma = float(np.mean(special.polygamma(1, half_df)))
    ev = e_var - mean_trigamma

    if ev <= 0.0:
        # limma::fitFDist exact limit as d0 -> inf: digamma(d0/2) - log(d0/2) -> 0
        return float(np.inf), float(np.exp(e_mean))

    # Invert polygamma(1, x) = ev for x = d0 / 2 > 0 via brentq
    # trigamma(x) is strictly decreasing: ~1/x^2 near 0+, ~1/x for large x
    lo = 1e-8
    while float(special.polygamma(1, lo)) <= ev:
        lo *= 0.1
    hi = max(2.0 / ev, 1.0)
    while float(special.polygamma(1, hi)) >= ev:
        hi *= 2.0

    x_sol = float(
        optimize.brentq(
            lambda x: float(special.polygamma(1, x)) - ev,
            lo,
            hi,
            xtol=1e-14,
            rtol=1e-14,
            maxiter=200,
        )
    )
    d0 = 2.0 * x_sol
    s0_sq = float(np.exp(e_mean + float(special.digamma(x_sol)) - np.log(x_sol)))
    return d0, s0_sq


def smyth2004_moderated_t(
    y_mat: np.ndarray,
    group_mask: np.ndarray,
    covariates: np.ndarray | None = None,
    min_total_frac: float = 0.50,
    min_group_n: int = 5,
    min_rest_n: int = 5,
    compute_rank_checks: bool = True,
) -> dict[str, Any]:
    """
    Compute exact Smyth (2004) empirical-Bayes moderated-t statistics for contrast
    `target (group_mask == True) vs rest (group_mask == False)` across all `G` rows
    of `y_mat` `(G, N_samples)`, optionally adjusting for continuous/encoded `covariates`
    `(N_samples, K_cov)`.

    Uses a fast vectorized NumPy path when `covariates is None` (`< 5 ms` for `20k` sites,
    enabling `< 1 min` `B = 1,000` decoupled bootstraps in `Q2c`) and exact per-site QR OLS
    when `covariates is not None`.
    """
    Y = np.asarray(y_mat, dtype=np.float64)
    gmask = np.asarray(group_mask, dtype=bool)
    n_sites, n_samples = Y.shape
    if len(gmask) != n_samples:
        raise ValueError("group_mask length mismatch with y_mat columns")

    beta = np.full(n_sites, np.nan, dtype=np.float64)
    s2 = np.full(n_sites, np.nan, dtype=np.float64)
    df_resid = np.full(n_sites, np.nan, dtype=np.float64)
    v_unscaled = np.full(n_sites, np.nan, dtype=np.float64)
    n_grp = np.zeros(n_sites, dtype=np.int32)
    n_rst = np.zeros(n_sites, dtype=np.int32)

    min_total_n = int(np.ceil(min_total_frac * n_samples))

    if covariates is None:
        # Ultra-fast exact vectorized two-group OLS
        fin = np.isfinite(Y)
        fin_g = fin[:, gmask]
        fin_r = fin[:, ~gmask]
        ng = fin_g.sum(axis=1)
        nr = fin_r.sum(axis=1)
        n_grp = ng.astype(np.int32)
        n_rst = nr.astype(np.int32)
        ok = (ng >= min_group_n) & (nr >= min_rest_n) & ((ng + nr) >= min_total_n)

        if np.any(ok):
            Yg = np.where(fin_g[ok], Y[ok][:, gmask], 0.0)
            Yr = np.where(fin_r[ok], Y[ok][:, ~gmask], 0.0)
            ng_ok = ng[ok].astype(np.float64)
            nr_ok = nr[ok].astype(np.float64)
            mean_g = Yg.sum(axis=1) / ng_ok
            mean_r = Yr.sum(axis=1) / nr_ok

            diff_g = np.where(fin_g[ok], Y[ok][:, gmask] - mean_g[:, None], 0.0)
            diff_r = np.where(fin_r[ok], Y[ok][:, ~gmask] - mean_r[:, None], 0.0)
            rss = (diff_g ** 2).sum(axis=1) + (diff_r ** 2).sum(axis=1)
            df_ok = (ng_ok + nr_ok) - 2.0

            beta[ok] = mean_g - mean_r
            df_resid[ok] = df_ok
            s2[ok] = rss / df_ok
            v_unscaled[ok] = (1.0 / ng_ok) + (1.0 / nr_ok)
    else:
        cov = np.asarray(covariates, dtype=np.float64)
        if cov.ndim == 1:
            cov = cov[:, None]
        if cov.shape[0] != n_samples:
            raise ValueError("covariates row count mismatch with y_mat columns")
        X_full = np.column_stack([np.ones(n_samples, dtype=np.float64), gmask.astype(np.float64), cov])
        p = X_full.shape[1]
        cov_fin = np.all(np.isfinite(X_full), axis=1)
        # Gate V2 W-7: standardize min_total_n strictly against full cohort size n_samples
        min_tot_cov = min_total_n

        for i in range(n_sites):
            fin_i = np.isfinite(Y[i]) & cov_fin
            ng_i = int(np.sum(fin_i & gmask))
            nr_i = int(np.sum(fin_i & (~gmask)))
            n_grp[i] = ng_i
            n_rst[i] = nr_i
            nt = ng_i + nr_i
            if ng_i < min_group_n or nr_i < min_rest_n or nt < min_tot_cov or nt <= p:
                continue
            Xi = X_full[fin_i]
            yi = Y[i, fin_i]
            # Exact QR decomposition for numerically stable OLS & (X^T X)^{-1}_{1,1}
            Q, R = np.linalg.qr(Xi, mode="reduced")
            if R.shape[0] < p or np.min(np.abs(np.diag(R))) < 1e-10:
                continue
            theta = np.linalg.solve(R, Q.T @ yi)
            resid = yi - Xi @ theta
            df_i = float(nt - p)
            rss_i = float(np.dot(resid, resid))
            # Contrast c = [0, 1, 0, ...] -> v = ||R^{-T} c||_2^2
            c_vec = np.zeros(p, dtype=np.float64)
            c_vec[1] = 1.0
            r_inv_t_c = np.linalg.solve(R.T, c_vec)
            beta[i] = float(theta[1])
            df_resid[i] = df_i
            s2[i] = rss_i / df_i
            v_unscaled[i] = float(np.dot(r_inv_t_c, r_inv_t_c))

    # Empirical-Bayes Smyth (2004) variance moderation across all eligible sites
    d0, s0_sq = fit_f_dist_smyth2004(s2, df_resid)

    s2_post = np.full(n_sites, np.nan, dtype=np.float64)
    t_mod = np.full(n_sites, np.nan, dtype=np.float64)
    df_total = np.full(n_sites, np.nan, dtype=np.float64)
    p_mod = np.full(n_sites, np.nan, dtype=np.float64)
    fdr_mod = np.full(n_sites, np.nan, dtype=np.float64)

    eval_mask = np.isfinite(beta) & np.isfinite(s2) & (s2 >= 0.0) & np.isfinite(v_unscaled) & (v_unscaled > 0.0)
    if np.any(eval_mask) and np.isfinite(s0_sq) and s0_sq > 0.0:
        if np.isinf(d0):
            s2_post[eval_mask] = s0_sq
            df_total[eval_mask] = np.inf
            t_mod[eval_mask] = beta[eval_mask] / np.sqrt(s2_post[eval_mask] * v_unscaled[eval_mask])
            p_mod[eval_mask] = 2.0 * stats.norm.sf(np.abs(t_mod[eval_mask]))
        else:
            df_e = df_resid[eval_mask]
            s2_e = s2[eval_mask]
            s2_post[eval_mask] = (d0 * s0_sq + df_e * s2_e) / (d0 + df_e)
            df_total[eval_mask] = d0 + df_e
            t_mod[eval_mask] = beta[eval_mask] / np.sqrt(s2_post[eval_mask] * v_unscaled[eval_mask])
            p_mod[eval_mask] = 2.0 * stats.t.sf(np.abs(t_mod[eval_mask]), df=df_total[eval_mask])

        _, adj, _, _ = multipletests(p_mod[eval_mask], method="fdr_bh")
        fdr_mod[eval_mask] = adj

    # Optional Welch t-test & Mann-Whitney U rank robustness checks
    p_welch = np.full(n_sites, np.nan, dtype=np.float64)
    p_mwu = np.full(n_sites, np.nan, dtype=np.float64)
    if compute_rank_checks and np.any(eval_mask):
        for i in np.where(eval_mask)[0]:
            yg = Y[i, gmask]
            yr = Y[i, ~gmask]
            yg = yg[np.isfinite(yg)]
            yr = yr[np.isfinite(yr)]
            if len(yg) >= 2 and len(yr) >= 2 and (np.std(yg) > 0.0 or np.std(yr) > 0.0):
                _, pw = stats.ttest_ind(yg, yr, equal_var=False)
                p_welch[i] = float(pw)
                _, pm = stats.mannwhitneyu(yg, yr, alternative="two-sided")
                p_mwu[i] = float(pm)

    return {
        "d0": float(d0),
        "s0_sq": float(s0_sq),
        "n_evaluated": int(np.sum(eval_mask)),
        "n_group": n_grp,
        "n_rest": n_rst,
        "beta": beta,
        "s2": s2,
        "df_resid": df_resid,
        "v_unscaled": v_unscaled,
        "s2_post": s2_post,
        "df_total": df_total,
        "t_mod": t_mod,
        "p_mod": p_mod,
        "fdr_mod": fdr_mod,
        "p_welch": p_welch,
        "p_mwu": p_mwu,
    }


def identify_dark_sites(
    site_meta_df: pl.DataFrame,
    omnipath_df: pl.DataFrame,
    signor4_df: pl.DataFrame,
    gps6_df: pl.DataFrame,
    gps6_mouse_human_df: pl.DataFrame,
    afk_catalog_sites: set[tuple[str, int, str]] | None = None,
) -> tuple[pl.DataFrame, dict[str, int]]:
    """
    Strict Q2a dark-site definition:
      Localized `1_1` S/T sites mapped cleanly to UniProt (and present in `afk_catalog_sites`
      when provided) with ZERO curated upstream kinases in:
        `OmniPath (manually curated)` ∪ `SIGNOR 4.0` ∪ expanded `GPS 6.0` (human + mouse->human).
      Strictly preserves exact `-N` isoform accessions (Watchdog Fix (b)).
    """
    known_sites: set[tuple[str, int, str]] = set()

    # 1. OmniPath manually curated S/T sites
    op_man = omnipath_df.filter(pl.col("is_st") & pl.col("is_manual_curated"))
    for r in op_man.iter_rows(named=True):
        known_sites.add((str(r["substrate"]), int(r["residue_number"]), str(r["residue_type"]).upper()))

    # 2. SIGNOR 4.0 human S/T sites
    for r in signor4_df.iter_rows(named=True):
        if r.get("substrate_accession") is not None and r.get("residue_number") is not None:
            aa = str(r["residue_type"]).upper()
            if aa in ("S", "T"):
                known_sites.add((str(r["substrate_accession"]), int(r["residue_number"]), aa))

    # 3. GPS 6.0 human + mouse->human ortholog S/T sites
    for r in gps6_df.filter(~pl.col("is_mouse_ortholog_entry")).iter_rows(named=True):
        known_sites.add((str(r["substrate_accession"]), int(r["residue_number"]), str(r["residue_type"]).upper()))
    for r in gps6_mouse_human_df.iter_rows(named=True):
        known_sites.add(
            (str(r["human_substrate_accession"]), int(r["human_residue_number"]), str(r["residue_type"]).upper())
        )

    st_mapped = site_meta_df.filter(
        pl.col("is_localized_single") & pl.col("is_st") & pl.col("uniprot_accession").is_not_null()
    )

    is_known_flags: list[bool] = []
    in_afk_flags: list[bool] = []
    for r in st_mapped.iter_rows(named=True):
        key = (str(r["uniprot_accession"]), int(r["residue_number"]), str(r["residue_type"]).upper())
        is_known_flags.append(key in known_sites)
        in_afk_flags.append(True if afk_catalog_sites is None else (key in afk_catalog_sites))

    annotated = st_mapped.with_columns(
        pl.Series("has_curated_upstream_kinase", is_known_flags),
        pl.Series("in_afk_catalog", in_afk_flags),
    )
    dark_df = annotated.filter((~pl.col("has_curated_upstream_kinase")) & pl.col("in_afk_catalog"))
    summary = {
        "cptac_1_1_st_mapped": int(st_mapped.height),
        "known_curated_sites_excluded": int(sum(is_known_flags)),
        "absent_from_afk_excluded": int(sum(not x for x in in_afk_flags)),
        "strict_dark_sites_retained": int(dark_df.height),
    }
    return dark_df, summary


def build_subtype_contrast_masks(
    clinical_df: pl.DataFrame,
    sample_order: Sequence[str],
) -> dict[str, np.ndarray]:
    """
    Build all 6 mandatory Q2a/Q2b subtype contrast masks aligned strictly to `sample_order`:
      - Primary PAM50: `PAM50_Her2` (`n=14`), `PAM50_Basal` (`n=29`),
        `PAM50_LumA` (`n=57`), `PAM50_LumB` (`n=17`)
      - Mandatory HER2 sensitivity strata:
        `ERBB2_PROTEOGENOMIC_POSITIVE` (`n=15`, case-normalized) & `NMF_HER2_I` (`n=23`).
    """
    clin = clinical_df.to_pandas().set_index("SAMPLE_ID").reindex(list(sample_order))
    pam = clin["PAM50"].astype(str).str.strip().to_numpy()
    erbb2_col = (
        "ERBB2_PROTEOGENOMIC_STATUS_NORM"
        if "ERBB2_PROTEOGENOMIC_STATUS_NORM" in clin.columns
        else "ERBB2_PROTEOGENOMIC_STATUS"
    )
    erbb2 = clin[erbb2_col].astype(str).str.strip().str.lower().to_numpy()
    nmf = clin["NMF_CLUSTER"].astype(str).str.strip().to_numpy()

    return {
        "PAM50_Her2": pam == "Her2",
        "PAM50_Basal": pam == "Basal",
        "PAM50_LumA": pam == "LumA",
        "PAM50_LumB": pam == "LumB",
        "ERBB2_PROTEOGENOMIC_POSITIVE": erbb2 == "positive",
        "NMF_HER2_I": nmf == "HER2-I",
    }


def run_q2a_dual_contrasts(
    phospho_raw_df: pd.DataFrame,
    phospho_wu_resid_df: pd.DataFrame,
    dark_site_meta_df: pl.DataFrame,
    clinical_df: pl.DataFrame,
    fdr_thr: float = 0.05,
    abs_lfc_thr: float = 0.50,
    min_total_frac: float = 0.50,
    min_group_n: int = 5,
) -> dict[str, dict[str, pl.DataFrame]]:
    """
    Run Smyth (2004) moderated-t across all 6 subtype contrasts on BOTH:
      1. `raw`: batch-audited phosphosite abundance
      2. `wu2011_protein_residuals`: substrate protein-abundance phospho-residuals.
    """
    id_col = "entity_stable_id" if "entity_stable_id" in dark_site_meta_df.columns else "site_id"
    dark_ids = dark_site_meta_df[id_col].to_list()
    gene_map = dict(zip(dark_ids, dark_site_meta_df["gene_symbol"].to_list()))
    acc_map = dict(zip(dark_ids, dark_site_meta_df["uniprot_accession"].to_list()))
    pos_map = dict(zip(dark_ids, dark_site_meta_df["residue_number"].to_list()))
    aa_map = dict(zip(dark_ids, dark_site_meta_df["residue_type"].to_list()))

    results: dict[str, dict[str, pl.DataFrame]] = {"raw": {}, "wu2011_protein_residuals": {}}

    for layer_name, df_mat in [("raw", phospho_raw_df), ("wu2011_protein_residuals", phospho_wu_resid_df)]:
        avail_ids = [sid for sid in dark_ids if sid in df_mat.index]
        sample_cols = [c for c in df_mat.columns if c in set(clinical_df["SAMPLE_ID"].to_list())]
        masks = build_subtype_contrast_masks(clinical_df, sample_cols)
        Y = df_mat.loc[avail_ids, sample_cols].to_numpy(dtype=np.float64)

        for cname, gmask in masks.items():
            if int(np.sum(gmask)) < min_group_n or int(np.sum(~gmask)) < min_group_n:
                continue
            res = smyth2004_moderated_t(
                Y,
                gmask,
                covariates=None,
                min_total_frac=min_total_frac,
                min_group_n=min_group_n,
                min_rest_n=min_group_n,
                compute_rank_checks=True,
            )
            tbl = pl.DataFrame(
                {
                    "entity_stable_id": avail_ids,
                    "gene_symbol": [gene_map[s] for s in avail_ids],
                    "uniprot_accession": [acc_map[s] for s in avail_ids],
                    "residue_type": [aa_map[s] for s in avail_ids],
                    "residue_number": [int(pos_map[s]) for s in avail_ids],
                    "n_group": res["n_group"],
                    "n_rest": res["n_rest"],
                    "delta_log2": res["beta"],
                    "t_mod": res["t_mod"],
                    "p_mod": res["p_mod"],
                    "fdr_mod": res["fdr_mod"],
                    "p_welch": res["p_welch"],
                    "p_mwu": res["p_mwu"],
                    "d0_prior": np.full(len(avail_ids), res["d0"], dtype=np.float64),
                    "s0_sq_prior": np.full(len(avail_ids), res["s0_sq"], dtype=np.float64),
                    "is_sig_dark_site": (res["fdr_mod"] < fdr_thr) & (np.abs(res["beta"]) >= abs_lfc_thr),
                }
            )
            results[layer_name][cname] = tbl
    return results
