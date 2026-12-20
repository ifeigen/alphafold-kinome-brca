"""
Slice 1 — Leek et al. (2010) Batch, Purity & Ischemia Audit, Unsupervised ComBat,
Within-Subtype Residualization (Blocker 2), and Wu et al. (2011) Protein Residuals.

Strictly enforces Gate V1 contracts (`plan.md` §§3.1-3.2):
  1. Leek et al. (2010) PCA (PC1-PC10), Ward dendrograms (ARI/NMI), feature-level
     BH-FDR < 0.05 susceptibility (`TMT_PLEX`, `TMT_CHANNEL`, `ESTIMATE_TUMORPURITY`,
     `ISCHEMIA_TIME_IN_MINUTES`, `PAM50`), and 10,000-permutation chi-square +
     Cramer's V confounding audit.
  2. Pure NumPy/SciPy empirical-Bayes **unsupervised ComBat (`mod = None`)** fitted
     strictly on the 115 single-plex tumors across 15 single plexes (zero PAM50
     leakage), supporting both `n = 115` single-plex exclusion sensitivity and
     constituent-plex parameter averaging for the 7 pipe-delimited multi-plex replicates.
  3. Leakage-safe per-site OLS within-subtype residualizer (explicit `fit_mask`) so
     Q1c co-regulation features are strictly orthogonal (`< 1e-10`) to Q2a subtype
     contrasts (Blocker 2).
  4. Wu et al. (2011) substrate protein-abundance phospho-residualizer isolating
     phosphorylation stoichiometry from substrate expression shifts.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
import polars as pl
from scipy import stats
from scipy.cluster.hierarchy import fcluster, linkage
from sklearn.decomposition import PCA
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score
from sklearn.preprocessing import StandardScaler
from statsmodels.stats.multitest import multipletests

from src import SEED


def _bh_fdr(pvals: np.ndarray) -> np.ndarray:
    """Apply Benjamini-Hochberg FDR cleanly while preserving NaNs."""
    out = np.full(len(pvals), np.nan, dtype=np.float64)
    valid = np.isfinite(pvals)
    if np.any(valid):
        _, q, _, _ = multipletests(pvals[valid], method="fdr_bh")
        out[valid] = q
    return out


def _anova_1d_r2_p(values: np.ndarray, groups: np.ndarray) -> tuple[float, float]:
    """Compute one-way ANOVA R^2 and p-value for a 1D vector against categorical labels."""
    valid = np.isfinite(values) & pd.notna(groups)
    y = values[valid].astype(np.float64)
    g = groups[valid]
    if len(y) < 3:
        return np.nan, np.nan
    uniq, inv = np.unique(g, return_inverse=True)
    # Require >= 2 groups with at least 2 observations overall above k
    counts = np.bincount(inv)
    keep_groups = np.where(counts >= 2)[0]
    if len(keep_groups) < 2:
        return np.nan, np.nan
    mask_keep = np.isin(inv, keep_groups)
    y = y[mask_keep]
    inv = inv[mask_keep]
    _, inv = np.unique(inv, return_inverse=True)
    k = int(inv.max()) + 1
    n = len(y)
    if n <= k:
        return np.nan, np.nan
    grand = y.mean()
    ss_tot = float(np.sum((y - grand) ** 2))
    if ss_tot <= 0.0:
        return 0.0, 1.0
    grp_sums = np.bincount(inv, weights=y)
    grp_cnts = np.bincount(inv)
    grp_means = grp_sums / grp_cnts
    ss_between = float(np.sum(grp_cnts * (grp_means - grand) ** 2))
    ss_within = max(ss_tot - ss_between, 0.0)
    r2 = ss_between / ss_tot
    if ss_within <= 0.0:
        return r2, 0.0
    f_stat = (ss_between / (k - 1)) / (ss_within / (n - k))
    pval = float(stats.f.sf(f_stat, k - 1, n - k))
    return float(r2), pval


def _continuous_r2_p(values: np.ndarray, covariate: np.ndarray) -> tuple[float, float, float]:
    """Compute Pearson R^2, OLS p-value, and Spearman rho for continuous covariate."""
    valid = np.isfinite(values) & np.isfinite(covariate)
    y = values[valid].astype(np.float64)
    x = covariate[valid].astype(np.float64)
    if len(y) < 5 or np.std(y) == 0.0 or np.std(x) == 0.0:
        return np.nan, np.nan, np.nan
    r, p = stats.pearsonr(x, y)
    rho, _ = stats.spearmanr(x, y)
    return float(r * r), float(p), float(rho)


def permutation_chi2_cramers_v(
    x_labels: np.ndarray,
    y_labels: np.ndarray,
    n_permutations: int = 10_000,
    seed: int = SEED,
) -> dict[str, Any]:
    """
    Compute contingency chi-square statistic, Cramer's V, and exact Monte Carlo
    permutation p-value (`n_permutations = 10,000` by default) between two categorical
    metadata columns (e.g., `TMT_PLEX` vs `PAM50`).
    """
    valid = pd.notna(x_labels) & pd.notna(y_labels)
    x = np.asarray(x_labels[valid], dtype=str)
    y = np.asarray(y_labels[valid], dtype=str)
    n = len(x)
    ux, xi = np.unique(x, return_inverse=True)
    uy, yi = np.unique(y, return_inverse=True)
    r, c = len(ux), len(uy)
    if r < 2 or c < 2 or n == 0:
        return {"n": n, "chi2": np.nan, "cramers_v": np.nan, "perm_p": np.nan, "n_perm": 0}

    obs = np.zeros((r, c), dtype=np.float64)
    np.add.at(obs, (xi, yi), 1.0)
    row_sums = obs.sum(axis=1, keepdims=True)
    col_sums = obs.sum(axis=0, keepdims=True)
    expected = (row_sums @ col_sums) / float(n)
    nz = expected > 0.0
    obs_chi2 = float(np.sum(((obs[nz] - expected[nz]) ** 2) / expected[nz]))
    cramers_v = float(np.sqrt(obs_chi2 / (n * min(r - 1, c - 1))))

    rng = np.random.default_rng(seed)
    ge_count = 0
    inv_exp = np.where(nz, 1.0 / np.where(nz, expected, 1.0), 0.0)
    for _ in range(n_permutations):
        yi_perm = rng.permutation(yi)
        tab = np.zeros((r, c), dtype=np.float64)
        np.add.at(tab, (xi, yi_perm), 1.0)
        chi2_p = float(np.sum(((tab - expected) ** 2) * inv_exp))
        if chi2_p >= obs_chi2 - 1e-12:
            ge_count += 1
    perm_p = (ge_count + 1.0) / (n_permutations + 1.0)
    return {
        "n": int(n),
        "n_rows": int(r),
        "n_cols": int(c),
        "chi2": obs_chi2,
        "cramers_v": cramers_v,
        "perm_p": float(perm_p),
        "n_perm": int(n_permutations),
    }


def leek_batch_audit(
    quant_df: pd.DataFrame,
    clinical_df: pl.DataFrame | pd.DataFrame,
    min_non_missing_frac: float = 0.50,
    n_pcs: int = 10,
    n_permutations: int = 10_000,
    seed: int = SEED,
) -> dict[str, Any]:
    """
    Execute the mandatory Leek et al. (2010) batch, purity & ischemia audit:
      - PCA (PC1-PC10) variance explained & per-PC R^2/p vs technical + biological covariates,
      - Ward hierarchical clustering dendrograms (Euclidean & correlation distance) with ARI/NMI,
      - Feature-level BH-FDR < 0.05 susceptibility (Leek Table 1 parity),
      - 10,000-permutation chi-square + Cramer's V confounding check (`TMT_PLEX` vs `PAM50`).
    """
    clin_pd = clinical_df.to_pandas() if isinstance(clinical_df, pl.DataFrame) else clinical_df.copy()
    id_col = "SAMPLE_ID" if "SAMPLE_ID" in clin_pd.columns else "PATIENT_ID"
    clin_pd = clin_pd.set_index(id_col)

    common_samples = [c for c in quant_df.columns if c in clin_pd.index]
    if len(common_samples) < 10:
        raise ValueError(f"Too few overlapping samples for Leek audit: {len(common_samples)}")
    clin = clin_pd.loc[common_samples]
    mat = quant_df[common_samples].to_numpy(dtype=np.float64)

    # Filter features with >= min_non_missing_frac coverage & non-zero variance
    obs_frac = np.mean(np.isfinite(mat), axis=1)
    stds = np.nanstd(mat, axis=1)
    keep = (obs_frac >= min_non_missing_frac) & np.isfinite(stds) & (stds > 1e-12)
    mat_filt = mat[keep]
    n_feat, n_samp = mat_filt.shape

    # Median-impute strictly for PCA & Ward dendrogram (never mutating raw mat_filt for feature ANOVA)
    row_medians = np.nanmedian(mat_filt, axis=1, keepdims=True)
    mat_imp = np.where(np.isfinite(mat_filt), mat_filt, row_medians)
    x_samples = StandardScaler().fit_transform(mat_imp.T)  # (n_samp, n_feat)

    k_pcs = min(n_pcs, n_samp - 1, n_feat)
    pca = PCA(n_components=k_pcs, random_state=seed)
    pcs = pca.fit_transform(x_samples)

    # Technical & biological covariate vectors aligned to common_samples
    is_mp = (
        clin["is_multiplex_replicate"].to_numpy(dtype=bool)
        if "is_multiplex_replicate" in clin.columns
        else clin["TMT_PLEX"].astype(str).str.contains(r"\|", regex=True).to_numpy()
    )
    tmt_plex_raw = clin["TMT_PLEX_STR"].to_numpy() if "TMT_PLEX_STR" in clin.columns else clin["TMT_PLEX"].astype(str).to_numpy()
    tmt_plex_single = np.where(is_mp, None, tmt_plex_raw)
    tmt_chan_raw = clin["TMT_CHANNEL_STR"].to_numpy() if "TMT_CHANNEL_STR" in clin.columns else clin["TMT_CHANNEL"].astype(str).to_numpy()
    tmt_chan_single = np.where(is_mp, None, tmt_chan_raw)
    pam50 = clin["PAM50"].astype(str).to_numpy()
    purity = pd.to_numeric(clin["ESTIMATE_TUMORPURITY"], errors="coerce").to_numpy(dtype=np.float64)
    ischemia = pd.to_numeric(clin["ISCHEMIA_TIME_IN_MINUTES"], errors="coerce").to_numpy(dtype=np.float64)

    cat_covs: dict[str, np.ndarray] = {
        "TMT_PLEX_single115": tmt_plex_single,
        "TMT_CHANNEL_single115": tmt_chan_single,
        "PAM50": pam50,
    }
    cont_covs: dict[str, np.ndarray] = {
        "ESTIMATE_TUMORPURITY": purity,
        "ISCHEMIA_TIME_IN_MINUTES": ischemia,
    }

    # 1. Per-PC R^2 & p-value table
    pc_records: list[dict[str, Any]] = []
    for j in range(k_pcs):
        rec: dict[str, Any] = {
            "pc": f"PC{j + 1}",
            "explained_variance_ratio": float(pca.explained_variance_ratio_[j]),
        }
        for cname, cvec in cat_covs.items():
            r2, pv = _anova_1d_r2_p(pcs[:, j], cvec)
            rec[f"{cname}_r2"] = r2
            rec[f"{cname}_p"] = pv
        for cname, cvec in cont_covs.items():
            r2, pv, rho = _continuous_r2_p(pcs[:, j], cvec)
            rec[f"{cname}_r2"] = r2
            rec[f"{cname}_p"] = pv
            rec[f"{cname}_spearman_rho"] = rho
        pc_records.append(rec)

    # 2. Ward hierarchical clustering dendrograms (Euclidean + correlation distance) -> ARI & NMI
    z_ward = linkage(x_samples, method="ward", metric="euclidean")
    # Row-centered unit-L2 scaling makes Euclidean distance strictly sqrt(2 * (1 - r)) (correlation Ward)
    x_cent = x_samples - x_samples.mean(axis=1, keepdims=True)
    x_norms = np.linalg.norm(x_cent, axis=1, keepdims=True)
    x_corr = np.where(x_norms > 1e-12, x_cent / np.where(x_norms > 1e-12, x_norms, 1.0), 0.0)
    z_ward_corr = linkage(x_corr, method="ward", metric="euclidean")
    n_pam = int(len(np.unique(pam50)))
    single_mask = ~is_mp
    n_plex_single = int(len(np.unique(tmt_plex_raw[single_mask])))
    cl_pam = fcluster(z_ward, t=n_pam, criterion="maxclust")
    cl_plex = fcluster(z_ward, t=max(2, n_plex_single), criterion="maxclust")
    cl_pam_corr = fcluster(z_ward_corr, t=n_pam, criterion="maxclust")
    cl_plex_corr = fcluster(z_ward_corr, t=max(2, n_plex_single), criterion="maxclust")
    dendro_summary = {
        "ward_euclidean_k_pam50_ari": float(adjusted_rand_score(pam50, cl_pam)),
        "ward_euclidean_k_pam50_nmi": float(normalized_mutual_info_score(pam50, cl_pam)),
        "ward_euclidean_k_plex_single115_ari": float(
            adjusted_rand_score(tmt_plex_raw[single_mask], cl_plex[single_mask])
        ),
        "ward_euclidean_k_plex_single115_nmi": float(
            normalized_mutual_info_score(tmt_plex_raw[single_mask], cl_plex[single_mask])
        ),
        "ward_correlation_k_pam50_ari": float(adjusted_rand_score(pam50, cl_pam_corr)),
        "ward_correlation_k_pam50_nmi": float(normalized_mutual_info_score(pam50, cl_pam_corr)),
        "ward_correlation_k_plex_single115_ari": float(
            adjusted_rand_score(tmt_plex_raw[single_mask], cl_plex_corr[single_mask])
        ),
        "ward_correlation_k_plex_single115_nmi": float(
            normalized_mutual_info_score(tmt_plex_raw[single_mask], cl_plex_corr[single_mask])
        ),
    }

    # 3. Feature-level BH-FDR < 0.05 susceptibility (Leek Table 1 parity)
    feature_susceptibility: dict[str, dict[str, float]] = {}
    for cname, cvec in cat_covs.items():
        r2s = np.empty(n_feat, dtype=np.float64)
        pvs = np.empty(n_feat, dtype=np.float64)
        for i in range(n_feat):
            r2s[i], pvs[i] = _anova_1d_r2_p(mat_filt[i], cvec)
        qvs = _bh_fdr(pvs)
        valid_q = np.isfinite(qvs)
        feature_susceptibility[cname] = {
            "n_tested": int(np.sum(valid_q)),
            "frac_fdr_lt_0_05": float(np.mean(qvs[valid_q] < 0.05)) if np.any(valid_q) else np.nan,
            "median_r2": float(np.nanmedian(r2s)),
        }
    for cname, cvec in cont_covs.items():
        r2s = np.empty(n_feat, dtype=np.float64)
        pvs = np.empty(n_feat, dtype=np.float64)
        for i in range(n_feat):
            r2s[i], pvs[i], _ = _continuous_r2_p(mat_filt[i], cvec)
        qvs = _bh_fdr(pvs)
        valid_q = np.isfinite(qvs)
        feature_susceptibility[cname] = {
            "n_tested": int(np.sum(valid_q)),
            "frac_fdr_lt_0_05": float(np.mean(qvs[valid_q] < 0.05)) if np.any(valid_q) else np.nan,
            "median_r2": float(np.nanmedian(r2s)),
        }

    # 4. Batch x Outcome confounding (10,000-perm chi^2 + Cramer's V + Kruskal-Wallis)
    confounding = {
        "tmt_plex_single115_vs_pam50": permutation_chi2_cramers_v(
            tmt_plex_raw[single_mask], pam50[single_mask], n_permutations=n_permutations, seed=seed
        ),
        "tmt_channel_single115_vs_pam50": permutation_chi2_cramers_v(
            tmt_chan_raw[single_mask], pam50[single_mask], n_permutations=n_permutations, seed=seed + 1
        ),
    }
    for cname, cvec in cont_covs.items():
        groups_data = [cvec[(pam50 == p) & np.isfinite(cvec)] for p in np.unique(pam50)]
        groups_data = [g for g in groups_data if len(g) >= 2]
        if len(groups_data) >= 2:
            kw_stat, kw_p = stats.kruskal(*groups_data)
            confounding[f"{cname}_vs_pam50_kruskal"] = {"H": float(kw_stat), "p": float(kw_p)}

    return {
        "n_samples": int(n_samp),
        "n_single_plex_samples": int(np.sum(single_mask)),
        "n_multiplex_samples": int(np.sum(is_mp)),
        "n_features_audited": int(n_feat),
        "min_non_missing_frac": float(min_non_missing_frac),
        "pc_audit": pc_records,
        "dendrogram": dendro_summary,
        "feature_susceptibility": feature_susceptibility,
        "confounding": confounding,
    }


def _it_sol_combat(
    sdat: np.ndarray,
    g_hat: np.ndarray,
    d_hat: np.ndarray,
    g_bar: float,
    t2: float,
    a: float,
    b: float,
    conv: float = 1e-4,
    max_iter: int = 200,
) -> tuple[np.ndarray, np.ndarray]:
    """Parametric empirical Bayes fixed-point solver (Johnson, Li & Rabinovic 2007)."""
    n_obs = np.sum(np.isfinite(sdat), axis=1).astype(np.float64)
    g_old = g_hat.copy()
    d_old = np.where(np.isfinite(d_hat) & (d_hat > 1e-8), d_hat, 1.0)

    for _ in range(max_iter):
        g_new = (t2 * n_obs * g_hat + d_old * g_bar) / (t2 * n_obs + d_old)
        diff2 = (sdat - g_new[:, None]) ** 2
        sum2 = np.nansum(diff2, axis=1)
        d_new = (0.5 * sum2 + b) / (0.5 * n_obs + a - 1.0)
        d_new = np.maximum(d_new, 1e-8)

        change = max(
            float(np.nanmax(np.abs(g_new - g_old) / np.maximum(np.abs(g_old), 1e-8))),
            float(np.nanmax(np.abs(d_new - d_old) / np.maximum(np.abs(d_old), 1e-8))),
        )
        g_old, d_old = g_new, d_new
        if change < conv:
            break
    return g_old, d_old


def combat_unsupervised(
    quant_df: pd.DataFrame,
    tmt_plex: pd.Series | np.ndarray,
    multiplex_mode: str = "average_constituent_plexes",
    feature_mask: np.ndarray | None = None,
    min_batch_obs_per_feature: int = 2,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """
    Pure NumPy/SciPy empirical-Bayes **unsupervised ComBat (`mod = None`)** with
    ZERO biological outcome leakage:
      - Fits grand mean, pooled variance, and empirical-Bayes batch location/scale
        priors strictly on single-plex tumors (entries without `|`, i.e., `n = 115`
        across `15` single plexes in CPTAC-BRCA).
      - Preserves exact `NaN` missingness patterns without fabricating values.
      - Handles the 7 pipe-delimited multi-plex replicates either by:
          * `"exclude"`: dropping them (`n = 115` single-plex sensitivity cohort), or
          * `"average_constituent_plexes"`: applying the mean shrunk `(gamma*, delta2*)`
            across each sample's constituent single plexes (zero singleton pseudo-batches).
      - Optional `feature_mask` enables strict train-fold substrate-partition ComBat
        fitting inside Q1c CV (Blocker 6).
    """
    if multiplex_mode not in ("average_constituent_plexes", "exclude"):
        raise ValueError(f"Unsupported multiplex_mode: {multiplex_mode!r}")

    plex_arr = np.asarray(tmt_plex, dtype=str)
    if len(plex_arr) != quant_df.shape[1]:
        raise ValueError("Length of tmt_plex must match quant_df.shape[1]")

    is_mp = np.array(["|" in p for p in plex_arr], dtype=bool)
    single_idx = np.where(~is_mp)[0]
    mp_idx = np.where(is_mp)[0]

    mat_all = quant_df.to_numpy(dtype=np.float64, copy=True)
    n_feat, _ = mat_all.shape

    fit_rows = np.ones(n_feat, dtype=bool) if feature_mask is None else np.asarray(feature_mask, dtype=bool)
    if len(fit_rows) != n_feat:
        raise ValueError("feature_mask length must match number of rows in quant_df")

    # Fit strictly on single-plex samples
    y_single = mat_all[:, single_idx]
    plex_single = plex_arr[single_idx]
    uniq_batches = sorted(set(plex_single.tolist()))

    # Determine eligible features across ALL rows using POOLED WITHIN-BATCH residual variance
    # (Johnson, Li & Rabinovic 2007 / sva::ComBat exact contract — never total marginal variance!)
    row_means = np.full(n_feat, np.nan, dtype=np.float64)
    row_vars = np.full(n_feat, np.nan, dtype=np.float64)
    eligible = np.zeros(n_feat, dtype=bool)

    batch_indices: dict[str, np.ndarray] = {b: np.where(plex_single == b)[0] for b in uniq_batches}
    for i in range(n_feat):
        vals = y_single[i]
        fin = vals[np.isfinite(vals)]
        if len(fin) < 6:
            continue
        rss_within = 0.0
        n_obs_total = 0
        n_obs_batches = 0
        n_valid_batches = 0
        for b in uniq_batches:
            bvals = vals[batch_indices[b]]
            bfin = bvals[np.isfinite(bvals)]
            nb = len(bfin)
            if nb >= 1:
                n_obs_batches += 1
                n_obs_total += nb
                if nb >= 2:
                    bm = float(np.mean(bfin))
                    rss_within += float(np.sum((bfin - bm) ** 2))
            if nb >= min_batch_obs_per_feature:
                n_valid_batches += 1
        if n_valid_batches < 2:
            continue
        df_within = n_obs_total - n_obs_batches
        if df_within <= 0:
            continue
        v_within = rss_within / float(df_within)
        if not np.isfinite(v_within) or v_within <= 1e-12:
            continue
        eligible[i] = True
        row_means[i] = float(np.mean(fin))
        row_vars[i] = v_within

    el_idx = np.where(eligible)[0]
    if len(el_idx) == 0:
        out_cols = quant_df.columns[single_idx] if multiplex_mode == "exclude" else quant_df.columns
        out_df = quant_df[out_cols].copy()
        return out_df, {"n_features_adjusted": 0, "n_single_plex_batches": len(uniq_batches)}

    # Empirical-Bayes priors are fitted STRICTLY on `fit_rows` (train features), then applied to ALL
    # eligible features (both train and held-out validation rows) so zero leakage AND zero mismatch occur!
    prior_fit_el = fit_rows[el_idx]
    if not np.any(prior_fit_el):
        prior_fit_el = np.ones(len(el_idx), dtype=bool)

    # Standardize eligible features strictly across single-plex samples (`mod = None`)
    alpha_hat = row_means[el_idx]
    sd_pooled = np.sqrt(row_vars[el_idx])
    z_single = (y_single[el_idx] - alpha_hat[:, None]) / sd_pooled[:, None]

    # Batch-wise location/scale & empirical Bayes shrinkage across eligible features
    gamma_star: dict[str, np.ndarray] = {}
    delta2_star: dict[str, np.ndarray] = {}
    for b in uniq_batches:
        bcols = batch_indices[b]
        sdat = z_single[:, bcols]
        n_b = np.sum(np.isfinite(sdat), axis=1)
        g_hat = np.where(n_b >= 1, np.nanmean(np.where(n_b[:, None] >= 1, sdat, 0.0), axis=1), 0.0)
        d_hat = np.ones(len(el_idx), dtype=np.float64)
        valid_d = n_b >= min_batch_obs_per_feature
        if np.any(valid_d):
            d_hat[valid_d] = np.nanvar(sdat[valid_d], axis=1, ddof=1)
            d_hat[valid_d] = np.where(
                np.isfinite(d_hat[valid_d]) & (d_hat[valid_d] > 1e-8), d_hat[valid_d], 1.0
            )

        # Fit hyperpriors STRICTLY on train-fold (`prior_fit_el`) features!
        g_prior_mask = prior_fit_el & (n_b >= 1)
        d_prior_mask = prior_fit_el & valid_d
        g_bar = float(np.nanmean(g_hat[g_prior_mask])) if np.any(g_prior_mask) else 0.0
        t2 = float(np.nanvar(g_hat[g_prior_mask], ddof=1)) if np.sum(g_prior_mask) > 1 else 1.0
        t2 = max(t2, 1e-6)

        d_valid_vals = d_hat[d_prior_mask]
        m = float(np.mean(d_valid_vals)) if len(d_valid_vals) > 0 else 1.0
        s2 = float(np.var(d_valid_vals, ddof=1)) if len(d_valid_vals) > 1 else 1.0
        s2 = max(s2, 1e-6)
        # Inverse-gamma method-of-moments hyperparameters (Johnson et al. 2007)
        a_prior = (2.0 * s2 + m * m) / s2
        b_prior = (m * s2 + m ** 3) / s2

        gs, ds = _it_sol_combat(sdat, g_hat, d_hat, g_bar, t2, a_prior, b_prior)
        # Do not shift features absent from batch b
        gs = np.where(n_b >= 1, gs, 0.0)
        ds = np.where(n_b >= min_batch_obs_per_feature, ds, 1.0)
        gamma_star[b] = gs
        delta2_star[b] = ds

    # Apply empirical-Bayes adjustment to single-plex samples
    adj_all = mat_all.copy()
    for b in uniq_batches:
        global_cols = single_idx[batch_indices[b]]
        z_b = (mat_all[np.ix_(el_idx, global_cols)] - alpha_hat[:, None]) / sd_pooled[:, None]
        adj_b = (sd_pooled[:, None] / np.sqrt(delta2_star[b])[:, None]) * (
            z_b - gamma_star[b][:, None]
        ) + alpha_hat[:, None]
        adj_all[np.ix_(el_idx, global_cols)] = adj_b

    # Handle multi-plex technical replicates cleanly
    if multiplex_mode == "exclude":
        out_df = pd.DataFrame(
            adj_all[:, single_idx],
            index=quant_df.index,
            columns=quant_df.columns[single_idx],
            dtype=np.float32,
        )
    else:
        for col_i in mp_idx:
            parts = [p.strip() for p in plex_arr[col_i].split("|") if p.strip() in gamma_star]
            if not parts:
                continue
            g_avg = np.mean([gamma_star[p] for p in parts], axis=0)
            d_avg = np.mean([delta2_star[p] for p in parts], axis=0)
            z_c = (mat_all[el_idx, col_i] - alpha_hat) / sd_pooled
            adj_all[el_idx, col_i] = (sd_pooled / np.sqrt(d_avg)) * (z_c - g_avg) + alpha_hat
        out_df = pd.DataFrame(adj_all, index=quant_df.index, columns=quant_df.columns, dtype=np.float32)

    meta = {
        "mod": None,
        "multiplex_mode": multiplex_mode,
        "n_single_plex_samples": int(len(single_idx)),
        "n_multiplex_samples": int(len(mp_idx)),
        "n_single_plex_batches": int(len(uniq_batches)),
        "n_features_total": int(n_feat),
        "n_features_adjusted": int(len(el_idx)),
    }
    return out_df, meta


def residualize_within_subtype(
    quant_df: pd.DataFrame,
    subtype_labels: pd.Series | np.ndarray,
    fit_mask: np.ndarray | None = None,
    extra_covariates: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """
    Blocker 2 contract — Leakage-safe per-site OLS within-subtype residualizer:
      - Fits subtype indicator means (and optional continuous covariates) strictly on
        samples where `fit_mask == True` (default: all samples outside CV; inside CV
        strictly training samples), then subtracts predicted subtype effects from all
        samples while preserving exact NaN positions.
      - Guarantees within-subtype residual means are strictly `< 1e-10` on `fit_mask`
        (orthogonal to `Q2a`'s between-subtype contrasts).
    """
    n_feat, n_samp = quant_df.shape
    subs = np.asarray(subtype_labels, dtype=str)
    if len(subs) != n_samp:
        raise ValueError("subtype_labels length must match quant_df.shape[1]")
    mask_fit = np.ones(n_samp, dtype=bool) if fit_mask is None else np.asarray(fit_mask, dtype=bool)
    if len(mask_fit) != n_samp:
        raise ValueError("fit_mask length must match quant_df.shape[1]")

    # Build one-hot subtype design matrix (no separate intercept -> exact per-subtype mean)
    uniq_subs = sorted(set(subs[mask_fit].tolist()))
    x_cols = [(subs == s).astype(np.float64) for s in uniq_subs]
    if extra_covariates is not None and not extra_covariates.empty:
        for col in extra_covariates.columns:
            cvals = pd.to_numeric(extra_covariates[col], errors="coerce").to_numpy(dtype=np.float64)
            # Impute missing continuous covariate using fit_mask median only
            med = float(np.nanmedian(cvals[mask_fit]))
            cvals = np.where(np.isfinite(cvals), cvals, med)
            cvals = cvals - float(np.mean(cvals[mask_fit]))
            x_cols.append(cvals)
    X_full = np.column_stack(x_cols)  # (n_samp, p)

    Y = quant_df.to_numpy(dtype=np.float64)
    resid = np.full_like(Y, np.nan, dtype=np.float64)

    for i in range(n_feat):
        y = Y[i]
        fit_obs = mask_fit & np.isfinite(y)
        if np.sum(fit_obs) <= X_full.shape[1]:
            continue
        X_tr = X_full[fit_obs]
        y_tr = y[fit_obs]
        beta, _, _, _ = np.linalg.lstsq(X_tr, y_tr, rcond=None)
        pred = X_full @ beta
        obs = np.isfinite(y)
        resid[i, obs] = y[obs] - pred[obs]

    return pd.DataFrame(resid, index=quant_df.index, columns=quant_df.columns, dtype=np.float64)


def compute_wu2011_protein_residuals(
    phospho_quant_df: pd.DataFrame,
    site_to_gene: dict[str, str],
    protein_quant_df: pd.DataFrame,
    min_joint_samples: int = 20,
    fit_mask: np.ndarray | None = None,
) -> tuple[pd.DataFrame, pl.DataFrame]:
    """
    Wu et al. (2011) substrate protein-abundance phospho-residualizer:
      For each phosphosite `s` whose `gene_symbol` is present in `protein_quant_df`,
      fits per-site OLS `p_{s,i} = b0 + b1 * prot_{gene(s),i} + e_{s,i}` strictly on
      jointly non-missing samples (within `fit_mask` if provided), returning the
      stoichiometry residual matrix and per-site R^2 / slope diagnostics.
    """
    common_cols = [c for c in phospho_quant_df.columns if c in protein_quant_df.columns]
    if len(common_cols) < min_joint_samples:
        raise ValueError("Insufficient overlapping samples between phosphoproteome and proteome")
    n_samp = len(common_cols)
    mask_fit = np.ones(n_samp, dtype=bool) if fit_mask is None else np.asarray(fit_mask, dtype=bool)

    P = phospho_quant_df[common_cols].to_numpy(dtype=np.float64)
    G_df = protein_quant_df[common_cols]
    g_lookup = {gene: G_df.loc[gene].to_numpy(dtype=np.float64) for gene in G_df.index}

    resid_rows: list[np.ndarray] = []
    resid_ids: list[str] = []
    diag_rows: list[dict[str, Any]] = []

    for idx, site_id in enumerate(phospho_quant_df.index):
        gene = site_to_gene.get(site_id, "")
        prot_vec = g_lookup.get(gene)
        if prot_vec is None:
            diag_rows.append(
                {
                    "entity_stable_id": site_id,
                    "gene_symbol": gene,
                    "has_matched_protein": False,
                    "n_joint": 0,
                    "slope": np.nan,
                    "r2": np.nan,
                }
            )
            continue

        p_vec = P[idx]
        joint_fit = mask_fit & np.isfinite(p_vec) & np.isfinite(prot_vec)
        n_joint = int(np.sum(joint_fit))
        if n_joint < min_joint_samples or np.std(prot_vec[joint_fit]) <= 1e-12:
            diag_rows.append(
                {
                    "entity_stable_id": site_id,
                    "gene_symbol": gene,
                    "has_matched_protein": True,
                    "n_joint": n_joint,
                    "slope": np.nan,
                    "r2": np.nan,
                }
            )
            continue

        x_tr = prot_vec[joint_fit]
        y_tr = p_vec[joint_fit]
        X_tr = np.column_stack([np.ones(n_joint), x_tr])
        beta, _, _, _ = np.linalg.lstsq(X_tr, y_tr, rcond=None)
        yhat_tr = X_tr @ beta
        ss_tot = float(np.sum((y_tr - y_tr.mean()) ** 2))
        ss_res = float(np.sum((y_tr - yhat_tr) ** 2))
        r2 = float(1.0 - ss_res / ss_tot) if ss_tot > 0.0 else 0.0

        out_row = np.full(n_samp, np.nan, dtype=np.float64)
        joint_all = np.isfinite(p_vec) & np.isfinite(prot_vec)
        out_row[joint_all] = p_vec[joint_all] - (beta[0] + beta[1] * prot_vec[joint_all])
        resid_rows.append(out_row)
        resid_ids.append(site_id)
        diag_rows.append(
            {
                "entity_stable_id": site_id,
                "gene_symbol": gene,
                "has_matched_protein": True,
                "n_joint": n_joint,
                "slope": float(beta[1]),
                "r2": r2,
            }
        )

    resid_df = (
        pd.DataFrame(np.vstack(resid_rows), index=resid_ids, columns=common_cols, dtype=np.float32)
        if resid_rows
        else pd.DataFrame(columns=common_cols, dtype=np.float32)
    )
    diag_df = pl.DataFrame(
        diag_rows,
        schema={
            "entity_stable_id": pl.Utf8,
            "gene_symbol": pl.Utf8,
            "has_matched_protein": pl.Boolean,
            "n_joint": pl.Int32,
            "slope": pl.Float64,
            "r2": pl.Float64,
        },
    )
    return resid_df, diag_df
