"""Unit & real-data tests for Stage 5 Slice 1 (`src/batch_audit.py`)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import polars as pl
import pytest

from src import RAW_DIR, SEED
from src.batch_audit import (
    combat_unsupervised,
    compute_wu2011_protein_residuals,
    leek_batch_audit,
    permutation_chi2_cramers_v,
    residualize_within_subtype,
)
from src.io_harmonize import (
    harmonize_cptac_phosphosites,
    load_cptac_clinical,
    load_cptac_protein_abundance,
    load_uniprot_fasta,
)
from src.stream_afk import parse_afk_kinase_metadata


def test_synthetic_combat_recovers_injected_batch_shift() -> None:
    rng = np.random.default_rng(SEED)
    n_feat, n_samp = 200, 60
    # 5 single-plex batches of 11 samples each + 5 multi-plex replicates
    batches = [f"P{b}" for b in range(1, 6) for _ in range(11)] + [
        "P1|P2",
        "P2|P3",
        "P3|P4",
        "P4|P5",
        "P1|P5",
    ]
    sample_ids = [f"S{i:03d}" for i in range(n_samp)]

    # True biology + Gaussian noise
    true_bio = rng.normal(0.0, 1.0, size=(n_feat, n_samp))
    batch_offsets = {f"P{b}": rng.normal(loc=(b - 3) * 1.5, scale=0.4, size=n_feat) for b in range(1, 6)}
    batch_scales = {f"P{b}": rng.uniform(0.7, 1.4, size=n_feat) for b in range(1, 6)}

    observed = true_bio.copy()
    for j, b in enumerate(batches):
        if "|" not in b:
            observed[:, j] = observed[:, j] * batch_scales[b] + batch_offsets[b]
        else:
            p1, p2 = b.split("|")
            observed[:, j] = (
                observed[:, j] * 0.5 * (batch_scales[p1] + batch_scales[p2])
                + 0.5 * (batch_offsets[p1] + batch_offsets[p2])
            )
    # Inject 5% NaNs to verify exact missingness preservation
    nan_mask = rng.random(observed.shape) < 0.05
    observed[nan_mask] = np.nan

    df_obs = pd.DataFrame(observed, index=[f"F{i}" for i in range(n_feat)], columns=sample_ids)
    adj_full, meta_full = combat_unsupervised(df_obs, batches, multiplex_mode="average_constituent_plexes")
    adj_single, meta_single = combat_unsupervised(df_obs, batches, multiplex_mode="exclude")

    assert meta_full["mod"] is None
    assert meta_full["n_single_plex_samples"] == 55
    assert meta_full["n_multiplex_samples"] == 5
    assert meta_single["n_single_plex_samples"] == 55
    assert adj_single.shape == (n_feat, 55)
    assert adj_full.shape == (n_feat, 60)

    # Exact NaN preservation
    assert np.array_equal(np.isnan(adj_full.to_numpy()), nan_mask)

    # Verify batch variance collapsed dramatically on single-plex samples
    def mean_batch_var(mat_df: pd.DataFrame) -> float:
        sub = mat_df.iloc[:, :55].to_numpy(dtype=np.float64)
        bmeans = np.column_stack([np.nanmean(sub[:, k * 11 : (k + 1) * 11], axis=1) for k in range(5)])
        return float(np.mean(np.var(bmeans, axis=1)))

    var_before = mean_batch_var(df_obs)
    var_after = mean_batch_var(adj_full)
    assert var_before > 1.5
    assert var_after < 0.15 * var_before


def test_combat_preserves_within_batch_variance_and_adjusts_val_feature_mask() -> None:
    """Gate V2 HB-1 regression: pure +3/0/-3 shift preserves within-batch variance AND adjusts val rows."""
    rng = np.random.default_rng(SEED)
    n_feat, n_per_batch = 150, 30
    batches = ["B1"] * n_per_batch + ["B2"] * n_per_batch + ["B3"] * n_per_batch
    sample_ids = [f"S{i:03d}" for i in range(len(batches))]

    # Pure unit-variance Gaussian + large additive batch shift (+3 / 0 / -3)
    raw = rng.normal(0.0, 1.0, size=(n_feat, len(batches)))
    pre_within_var = float(np.mean([np.var(raw[:, k * n_per_batch : (k + 1) * n_per_batch], axis=1, ddof=1) for k in range(3)]))
    obs = raw.copy()
    obs[:, :n_per_batch] += 3.0
    obs[:, 2 * n_per_batch :] -= 3.0

    df_obs = pd.DataFrame(obs, index=[f"F{i}" for i in range(n_feat)], columns=sample_ids)
    adj_all, _ = combat_unsupervised(df_obs, batches, multiplex_mode="exclude")
    post_var = float(np.mean(np.var(adj_all.to_numpy(dtype=np.float64), axis=1, ddof=1)))
    ratio = post_var / pre_within_var
    assert 0.85 <= ratio <= 1.15, f"ComBat inflated/shrunk variance: ratio={ratio:.4f}"

    # Verify feature_mask adjusts validation rows (feature_mask==False) using train-fitted priors ONLY!
    train_mask = np.arange(n_feat) < 100
    adj_split, _ = combat_unsupervised(df_obs, batches, multiplex_mode="exclude", feature_mask=train_mask)
    val_mat = adj_split.iloc[100:].to_numpy(dtype=np.float64)
    val_b1_mean = float(np.mean(val_mat[:, :n_per_batch]))
    val_b3_mean = float(np.mean(val_mat[:, 2 * n_per_batch :]))
    assert abs(val_b1_mean - val_b3_mean) < 0.35, "Validation rows were left raw instead of adjusted!"
    # Mutating a validation row must NOT change train-row output by a single bit (zero cross-fold leakage)
    df_mut = df_obs.copy()
    df_mut.iloc[120, :] += 50.0
    adj_mut, _ = combat_unsupervised(df_mut, batches, multiplex_mode="exclude", feature_mask=train_mask)
    np.testing.assert_allclose(
        adj_split.iloc[:100].to_numpy(), adj_mut.iloc[:100].to_numpy(), rtol=0.0, atol=1e-6
    )


def test_within_subtype_residualizer_orthogonality_and_fit_mask() -> None:
    rng = np.random.default_rng(SEED)
    n_feat, n_samp = 40, 60
    subs = np.array(["Basal"] * 20 + ["Her2"] * 15 + ["LumA"] * 25)
    y = rng.normal(0.0, 1.0, size=(n_feat, n_samp))
    # Inject strong subtype shifts
    y[:, subs == "Her2"] += 4.0
    y[:, subs == "Basal"] -= 2.5
    df = pd.DataFrame(y, index=[f"F{i}" for i in range(n_feat)], columns=[f"S{j}" for j in range(n_samp)])

    # 1. Full fit: exact within-subtype orthogonality (< 1e-10)
    res_full = residualize_within_subtype(df, subs)
    res_np = res_full.to_numpy(dtype=np.float64)
    for s in ["Basal", "Her2", "LumA"]:
        assert float(np.max(np.abs(np.nanmean(res_np[:, subs == s], axis=1)))) < 1e-10

    # 2. Strict fit_mask leakage test: mutating held-out sample values must NOT change train residuals
    fit_mask = np.arange(n_samp) % 5 != 0
    res_a = residualize_within_subtype(df, subs, fit_mask=fit_mask)
    df_mut = df.copy()
    df_mut.iloc[:, ~fit_mask] += 999.0
    res_b = residualize_within_subtype(df_mut, subs, fit_mask=fit_mask)
    np.testing.assert_allclose(res_a.iloc[:, fit_mask].to_numpy(), res_b.iloc[:, fit_mask].to_numpy(), atol=1e-12)


def test_permutation_chi2_cramers_v_behavior() -> None:
    # Perfectly confounded tables yield high Cramer's V and p < 0.001
    x = np.array(["A"] * 15 + ["B"] * 15 + ["C"] * 15)
    y = np.array(["X"] * 15 + ["Y"] * 15 + ["Z"] * 15)
    res = permutation_chi2_cramers_v(x, y, n_permutations=1000, seed=SEED)
    assert np.isclose(res["cramers_v"], 1.0, atol=1e-9)
    assert res["perm_p"] < 0.005


def test_real_cptac_leek_audit_combat_and_wu2011_residuals() -> None:
    tar_path = RAW_DIR / "cptac_brca/brca_cptac_2020.tar.gz"
    pdc_tsv = RAW_DIR / "cptac_brca/CPTAC2_Breast_Prospective_Collection_BI_Phosphoproteome.phosphosite.tmt10.tsv"

    clin = load_cptac_clinical(tar_path)
    _, afk_df = parse_afk_kinase_metadata(RAW_DIR / "afk/afk_predicted_kinase_metadata.csv")
    prot_df, g2r, _ = load_cptac_protein_abundance(tar_path, afk_df)
    uidx = load_uniprot_fasta(RAW_DIR / "uniprot/uniprot_human_reviewed_isoforms.fasta.gz")
    site_meta, phos_quant, _ = harmonize_cptac_phosphosites(tar_path, pdc_tsv, uidx, g2r)

    # Restrict to localized 1_1 S/T sites (primary universe) for realistic speed & rigor
    st_meta = site_meta.filter(pl.col("is_localized_single") & pl.col("is_st"))
    st_ids = st_meta["entity_stable_id"].to_list()
    st_quant = phos_quant.loc[st_ids]

    # Use a deterministic 2,000-site slice with >=50% coverage for fast real-data Leek + ComBat audit
    obs_frac = st_quant.notna().mean(axis=1)
    eligible_ids = obs_frac[obs_frac >= 0.50].index[:2000]
    sub_quant = st_quant.loc[eligible_ids]

    clin_pd = clin.to_pandas().set_index("SAMPLE_ID").loc[sub_quant.columns]
    pre_audit = leek_batch_audit(sub_quant, clin, min_non_missing_frac=0.50, n_permutations=1000, seed=SEED)
    assert pre_audit["n_samples"] == 122
    assert pre_audit["n_single_plex_samples"] == 115
    assert pre_audit["n_multiplex_samples"] == 7
    assert len(pre_audit["pc_audit"]) == 10
    assert "TMT_PLEX_single115" in pre_audit["feature_susceptibility"]
    assert "ESTIMATE_TUMORPURITY" in pre_audit["feature_susceptibility"]
    assert "ISCHEMIA_TIME_IN_MINUTES" in pre_audit["feature_susceptibility"]

    # Unsupervised ComBat (mod=None) on real CPTAC-BRCA reduces TMT_PLEX susceptibility
    adj_quant, cb_meta = combat_unsupervised(sub_quant, clin_pd["TMT_PLEX_STR"].to_numpy())
    assert cb_meta["mod"] is None
    assert cb_meta["n_single_plex_batches"] == 15
    assert adj_quant.shape == sub_quant.shape
    post_audit = leek_batch_audit(adj_quant, clin, min_non_missing_frac=0.50, n_permutations=500, seed=SEED)
    pre_plex_r2 = pre_audit["feature_susceptibility"]["TMT_PLEX_single115"]["median_r2"]
    post_plex_r2 = post_audit["feature_susceptibility"]["TMT_PLEX_single115"]["median_r2"]
    assert post_plex_r2 <= pre_plex_r2

    # Also verify exact within-subtype orthogonality (< 1e-10) on real CPTAC-BRCA
    res_sub = residualize_within_subtype(adj_quant.iloc[:200], clin_pd["PAM50"].to_numpy())
    pam_arr = clin_pd["PAM50"].to_numpy()
    for p in ["Basal", "Her2", "LumA", "LumB"]:
        sub_means = np.nanmean(res_sub.loc[:, pam_arr == p].to_numpy(dtype=np.float64), axis=1)
        assert float(np.nanmax(np.abs(sub_means))) < 1e-10

    # Verify Wu et al. (2011) protein-abundance phospho-residuals coverage (>85% of localized 1_1 S/T sites)
    site_to_gene = dict(zip(st_meta["entity_stable_id"].to_list(), st_meta["gene_symbol"].to_list()))
    wu_resid, wu_diag = compute_wu2011_protein_residuals(sub_quant, site_to_gene, prot_df, min_joint_samples=20)
    matched_frac = wu_diag.filter(pl.col("has_matched_protein")).height / wu_diag.height
    assert matched_frac > 0.85
    assert wu_resid.shape[0] > 1500
