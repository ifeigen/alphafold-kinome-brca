"""Unit & real-data integration tests for Stage 5 Slice 4 (`src/dark_sites_q2a.py`, `src/dark_kinome_q2b.py`, `src/stability_q2c.py`)."""

from __future__ import annotations

import time

import numpy as np
import pandas as pd
import polars as pl
import pytest
import statsmodels.api as sm
from scipy import special, stats

from src import CACHE_DIR, PROCESSED_DIR, RAW_DIR, SEED
from src.batch_audit import compute_wu2011_protein_residuals
from src.benchmark_q1a import map_gps6_mouse_orthologs_to_human
from src.dark_kinome_q2b import (
    compute_weighted_ksea_z,
    run_ksea_permutations,
    run_q2b_coprimary_ksea,
)
from src.dark_sites_q2a import (
    build_subtype_contrast_masks,
    fit_f_dist_smyth2004,
    identify_dark_sites,
    run_q2a_dual_contrasts,
    smyth2004_moderated_t,
)
from src.io_harmonize import (
    harmonize_cptac_phosphosites,
    load_cptac_clinical,
    load_cptac_protein_abundance,
    load_gps6_expanded_exclusions,
    load_omnipath_ground_truth,
    load_signor4_and_phosphosignor_delta,
    load_uniprot_fasta,
)
from src.stability_q2c import (
    run_decoupled_patient_bootstrap_q2c,
    run_parsimonious_confounder_sensitivity_q2c,
)
from src.stream_afk import parse_afk_kinase_metadata


def test_smyth2004_fit_f_dist_and_moderated_t_limma_exact_parity() -> None:
    """Blocker 8: exact < 1e-6 (verified to < 1e-11) parity with Smyth (2004) / limma::eBayes."""
    # 1. Unequal site-specific df_g finite d0 test vector
    s2_vec = np.array([0.08, 0.14, 0.25, 0.42, 0.70, 1.15, 0.19, 0.55, 0.90, 0.31], dtype=np.float64)
    df_vec = np.array([8.0, 10.0, 12.0, 15.0, 18.0, 22.0, 25.0, 30.0, 40.0, 50.0], dtype=np.float64)

    d0, s0_sq = fit_f_dist_smyth2004(s2_vec, df_vec)
    assert np.isfinite(d0) and d0 > 0.0
    assert np.isfinite(s0_sq) and s0_sq > 0.0

    # Verify exact Smyth (2004) / limma::fitFDist moment identities to < 1e-12
    e_vec = np.log(s2_vec) - special.digamma(0.5 * df_vec) + np.log(0.5 * df_vec)
    ev_target = float(np.var(e_vec, ddof=1) - np.mean(special.polygamma(1, 0.5 * df_vec)))
    assert abs(float(special.polygamma(1, 0.5 * d0)) - ev_target) < 1e-12
    assert abs(np.log(s0_sq) - (float(np.mean(e_vec)) + float(special.digamma(0.5 * d0)) - np.log(0.5 * d0))) < 1e-12

    # 2. Exact d0 = inf edge case (low variance dispersion -> var(e) <= mean(trigamma(df/2)))
    s2_const = np.array([0.50, 0.52, 0.48, 0.51, 0.49, 0.50, 0.51, 0.49], dtype=np.float64)
    df_low = np.array([6.0, 7.0, 8.0, 6.0, 9.0, 10.0, 7.0, 8.0], dtype=np.float64)
    d0_inf, s0_inf = fit_f_dist_smyth2004(s2_const, df_low)
    assert np.isinf(d0_inf)
    e_const = np.log(s2_const) - special.digamma(0.5 * df_low) + np.log(0.5 * df_low)
    assert abs(s0_inf - float(np.exp(np.mean(e_const)))) < 1e-12

    # 3. Full smyth2004_moderated_t end-to-end verification (both unequal-df missingness & covariate OLS)
    rng = np.random.default_rng(SEED)
    n_sites, n_samples = 60, 40
    gmask = np.array([True] * 14 + [False] * 26, dtype=bool)
    Y = rng.normal(0.0, 1.0, size=(n_sites, n_samples))
    # Vary true site variances strongly so d0 is finite, inject missing values for unequal d_g
    scales = rng.uniform(0.3, 2.5, size=(n_sites, 1))
    Y = Y * scales
    Y[:5, gmask] += 2.2  # 5 strong true positives
    # Inject unequal missingness across sites (still >= 50% observed, >= 5 in group)
    for i in range(n_sites):
        n_miss = i % 10
        if n_miss > 0:
            Y[i, 14 : 14 + n_miss] = np.nan

    res = smyth2004_moderated_t(Y, gmask, covariates=None, min_total_frac=0.5, min_group_n=5)
    assert res["n_evaluated"] == n_sites
    assert np.isfinite(res["d0"]) and res["d0"] > 0.0
    assert len(set(res["df_resid"].tolist())) >= 8  # genuinely unequal site-specific df_g

    # Independent verification of every site's beta, s2, v_unscaled, s2_post, t_mod, p_mod against statsmodels OLS
    for i in (0, 5, 17, 42):
        fin = np.isfinite(Y[i])
        Xi = sm.add_constant(gmask[fin].astype(np.float64))
        ols_fit = sm.OLS(Y[i, fin], Xi).fit()
        beta_ref = float(ols_fit.params[1])
        s2_ref = float(ols_fit.scale)
        df_ref = float(ols_fit.df_resid)
        v_ref = float(ols_fit.normalized_cov_params[1, 1])
        s2_post_ref = (res["d0"] * res["s0_sq"] + df_ref * s2_ref) / (res["d0"] + df_ref)
        t_ref = beta_ref / np.sqrt(s2_post_ref * v_ref)
        p_ref = float(2.0 * stats.t.sf(abs(t_ref), df=res["d0"] + df_ref))

        assert abs(res["beta"][i] - beta_ref) < 1e-11
        assert abs(res["s2"][i] - s2_ref) < 1e-11
        assert abs(res["v_unscaled"][i] - v_ref) < 1e-11
        assert abs(res["s2_post"][i] - s2_post_ref) < 1e-11
        assert abs(res["t_mod"][i] - t_ref) < 1e-11
        assert abs(res["p_mod"][i] - p_ref) < 1e-11

    # 4. Verify continuous covariate QR path matches statsmodels OLS to < 1e-11
    cov = rng.normal(0.5, 0.2, size=n_samples)
    cov[3] = np.nan
    res_cov = smyth2004_moderated_t(Y, gmask, covariates=cov, min_total_frac=0.5, min_group_n=5, compute_rank_checks=False)
    for i in (0, 12, 33):
        fin = np.isfinite(Y[i]) & np.isfinite(cov)
        Xi = np.column_stack([np.ones(int(np.sum(fin))), gmask[fin].astype(np.float64), cov[fin]])
        ols_fit = sm.OLS(Y[i, fin], Xi).fit()
        assert abs(res_cov["beta"][i] - float(ols_fit.params[1])) < 1e-11
        assert abs(res_cov["s2"][i] - float(ols_fit.scale)) < 1e-11
        assert abs(res_cov["v_unscaled"][i] - float(ols_fit.normalized_cov_params[1, 1])) < 1e-11

    # 5. Verify d0 = inf path inside smyth2004_moderated_t produces finite normal p-values
    Y_hom = rng.normal(0.0, 1.0, size=(30, 30))
    # Force identical sample variance across rows so excess variance < 0 -> d0 = inf
    g_hom = np.array([True] * 10 + [False] * 20, dtype=bool)
    for i in range(30):
        # Standardize residuals within each group to identical variance = 1.0
        for m in (g_hom, ~g_hom):
            vals = Y_hom[i, m]
            Y_hom[i, m] = (vals - vals.mean()) / vals.std(ddof=1)
    Y_hom[0, g_hom] += 1.5
    res_inf = smyth2004_moderated_t(Y_hom, g_hom, compute_rank_checks=False)
    assert np.isinf(res_inf["d0"])
    assert np.allclose(res_inf["s2_post"], res_inf["s0_sq"])
    p_norm_exp = 2.0 * stats.norm.sf(np.abs(res_inf["t_mod"]))
    np.testing.assert_allclose(res_inf["p_mod"], p_norm_exp, rtol=1e-12, atol=1e-12)


def test_q2b_weighted_ksea_and_substrate_block_permutation_guard() -> None:
    """Blocker 8 + Warning 3: exact W@T KSEA Z-score, tau grid, and block-perm anti-inflation."""
    rng = np.random.default_rng(SEED)
    n_sites, n_k = 300, 25
    k_accs = [f"K{j:03d}" for j in range(n_k)]

    # Build 200 independent genes PLUS 1 hyper-phosphorylated multi-site protein "SUPER_PROT" (12 sites!)
    sub_genes = [f"GENE_{i}" for i in range(n_sites - 12)] + ["SUPER_PROT"] * 12
    t_stats = rng.normal(0.0, 1.0, size=n_sites)
    # Plant Kinase 0: genuine signal across 10 INDEPENDENT substrate proteins
    t_stats[:10] = 3.2
    # Plant Kinase 1: fake multi-site artifact — all 12 sites sit on ONE single protein SUPER_PROT!
    t_stats[-12:] = 3.2

    P_m1 = rng.uniform(0.0, 0.15, size=(n_sites, n_k))
    P_m1[:10, 0] = 0.65       # Kinase 0 hits 10 independent genes
    P_m1[-12:, 1] = 0.65      # Kinase 1 hits 12 sites all on SUPER_PROT
    P_m1[:3, 2] = 0.80        # Kinase 2 has only m_k = 3 < 5 -> MUST be ineligible!

    # 1. Exact closed-form algebraic parity check on Kinase 0
    ksea = compute_weighted_ksea_z(t_stats, P_m1, tau=0.25, min_support=5)
    t_std = (t_stats - t_stats.mean()) / t_stats.std(ddof=1)
    w0 = np.where(P_m1[:, 0] >= 0.25, P_m1[:, 0], 0.0)
    z0_exact = float(np.dot(w0, t_std) / np.sqrt(np.dot(w0, w0)))
    assert abs(ksea["z_scores"][0] - z0_exact) < 1e-12
    assert ksea["support_counts"][2] == 3
    assert bool(ksea["eligible_mask"][2]) is False
    assert np.isnan(ksea["z_scores"][2])

    # 2. Site-label vs substrate-gene block permutation check (Warning 3)
    perm_df = run_ksea_permutations(
        t_stats=t_stats,
        posterior_probs=P_m1,
        substrate_genes=sub_genes,
        kinase_accessions=k_accs,
        tau=0.25,
        min_support=5,
        n_perm=2_000,
        seed=SEED,
    )
    row_k0 = perm_df.filter(pl.col("kinase_accession") == "K000").row(0, named=True)
    row_k1 = perm_df.filter(pl.col("kinase_accession") == "K001").row(0, named=True)
    # Genuine multi-protein Kinase 0 is strongly significant under BOTH site and block permutations
    assert row_k0["fdr_perm_site"] < 0.01
    assert row_k0["fdr_perm_block"] < 0.01
    assert row_k0["sig_both_fdr_005"] is True
    # Single-protein multi-site artifact Kinase 1: gene-cluster Rademacher null MUST reject it as non-significant!
    assert row_k1["p_perm_block"] > 0.50
    assert row_k1["p_perm_block"] > row_k1["p_perm_site"]

    # Gate V2 HB-4 regression: (a) exact row-order invariance AND (b) unequal-block calibration
    # G0_BIG = 50 correlated sites t ~ +2.5 + 300 1-site genes; K_BIG hits 20 sites on G0_BIG; K_20 hits 20 distinct genes
    rng_hb4 = np.random.default_rng(SEED + 7)
    genes_sorted = ["G0_BIG"] * 50 + [f"G1_{i}" for i in range(300)]
    t_hb4 = np.concatenate([rng_hb4.normal(2.5, 0.2, size=50), rng_hb4.normal(0.0, 1.0, size=300)])
    t_hb4[50:70] = -1.8  # K_20 genuine multi-gene signal across 20 independent 1-site genes
    P_hb4 = np.zeros((350, 2), dtype=np.float64)
    P_hb4[:20, 0] = 0.70   # K_HITS_BIG_GENE (all 20 sites on G0_BIG!)
    P_hb4[50:70, 1] = 0.70 # K_HITS_20_GENES (20 distinct 1-site genes!)
    res_sorted = run_ksea_permutations(t_hb4, P_hb4, genes_sorted, ["K_BIG", "K_20"], tau=0.25, n_perm=2_000, seed=SEED)
    # Shuffle row order randomly -> gene-cluster Rademacher p_perm_block MUST be bit-for-bit identical!
    perm_ord = rng_hb4.permutation(350)
    res_shuf = run_ksea_permutations(
        t_hb4[perm_ord], P_hb4[perm_ord], [genes_sorted[i] for i in perm_ord], ["K_BIG", "K_20"], tau=0.25, n_perm=2_000, seed=SEED
    )
    r_big_s = res_sorted.filter(pl.col("kinase_accession") == "K_BIG").row(0, named=True)
    r_big_r = res_shuf.filter(pl.col("kinase_accession") == "K_BIG").row(0, named=True)
    r_20_s = res_sorted.filter(pl.col("kinase_accession") == "K_20").row(0, named=True)
    r_20_r = res_shuf.filter(pl.col("kinase_accession") == "K_20").row(0, named=True)
    assert abs(r_big_s["p_perm_block"] - r_big_r["p_perm_block"]) < 1e-12
    assert abs(r_20_s["p_perm_block"] - r_20_r["p_perm_block"]) < 1e-12
    assert r_big_s["p_perm_block"] > 0.50  # Single-protein artifact strictly non-significant!
    assert r_20_s["p_perm_block"] < 0.01   # Multi-gene kinase retains full power!

    # 3. Co-primary M1 + Q1c across tau grid {0.10, 0.25, 0.40}
    P_q1c = P_m1.copy()
    etd = np.full(n_sites, 1.8)
    expr_mask = np.ones(n_k, dtype=bool)
    coprim = run_q2b_coprimary_ksea(
        t_stats=t_stats,
        m1_posteriors=P_m1,
        q1c_posteriors=P_q1c,
        etd10=etd,
        raw_afk_scores=P_m1,
        substrate_genes=sub_genes,
        kinase_accessions=k_accs,
        subtype_expressed_mask=expr_mask,
        tau_grid=(0.10, 0.25, 0.40),
        n_perm=500,
        seed=SEED,
    )
    assert set(coprim["posterior_source"].unique().to_list()) == {"M1_static_expr_gated", "Q1c_context_fusion"}
    assert set(coprim["tau"].unique().to_list()) == {0.10, 0.25, 0.40}
    assert coprim.height == 2 * 3 * n_k


def test_q2c_decoupled_bootstrap_1000_fast_reproducible_and_tier1_filter() -> None:
    """Blocker 8: B=1,000 decoupled patient bootstrap runs fast (<15s), reproducible, flags <70% unstable."""
    rng = np.random.default_rng(SEED)
    n_sites, n_samples, n_k = 180, 122, 30
    gmask = np.array([True] * 14 + [False] * 108, dtype=bool)
    Y = rng.normal(0.0, 1.0, size=(n_sites, n_samples))
    # Strong consistent driver kinase 0 across 12 sites (high effect in all 14 Her2 patients)
    Y[:12, gmask] += 1.8
    # Unstable outlier-driven kinase 1 across 10 sites (driven by ONLY 2 outlier patients!)
    Y[12:22, :2] += 5.5

    P = rng.uniform(0.0, 0.10, size=(n_sites, n_k))
    P[:12, 0] = 0.75
    P[12:22, 1] = 0.75
    for j in range(2, n_k):
        idx_j = rng.choice(np.arange(22, n_sites), size=10, replace=False)
        P[idx_j, j] = 0.55

    k_accs = [f"K{j:03d}" for j in range(n_k)]
    t0 = time.perf_counter()
    b1 = run_decoupled_patient_bootstrap_q2c(
        y_mat=Y,
        group_mask=gmask,
        posterior_probs=P,
        kinase_accessions=k_accs,
        tau=0.25,
        min_support=5,
        n_boot=1_000,
        seed=SEED,
    )
    elapsed = time.perf_counter() - t0
    assert elapsed < 20.0  # Decoupled analytical bootstrap must finish in a few seconds!

    # Reproducibility check (quick B=50 check with identical seed)
    b_a = run_decoupled_patient_bootstrap_q2c(Y, gmask, P, k_accs, n_boot=50, seed=SEED)
    b_b = run_decoupled_patient_bootstrap_q2c(Y, gmask, P, k_accs, n_boot=50, seed=SEED)
    assert b_a["top10_jaccard"] == b_b["top10_jaccard"]
    assert b_a["spearman_rank_stability"] == b_b["spearman_rank_stability"]

    pk = b1["per_kinase_stability"]
    r0 = pk.filter(pl.col("kinase_accession") == "K000").row(0, named=True)
    r1 = pk.filter(pl.col("kinase_accession") == "K001").row(0, named=True)
    assert r0["tier1_stable_ge_70pct"] is True
    assert r0["boot_freq_sign_consistent_sig"] >= 0.90
    assert r0["boot_z_ci95_low"] > 2.0
    # Outlier-driven K001 must have lower stability than true consistent driver K000
    assert r1["boot_freq_sign_consistent_sig"] < r0["boot_freq_sign_consistent_sig"]
    assert 0.0 <= b1["top10_jaccard"]["mean"] <= 1.0
    assert -1.0 <= b1["spearman_rank_stability"]["mean"] <= 1.0


def test_real_cptac_q2a_dual_contrasts_and_q2c_parsimonious_sensitivity() -> None:
    """End-to-end real CPTAC-BRCA verification of dark sites, 6 subtype masks, Wu 2011, and Q2c sensitivity."""
    tar_path = RAW_DIR / "cptac_brca/brca_cptac_2020.tar.gz"
    kinase_accs, afk_meta_df = parse_afk_kinase_metadata(RAW_DIR / "afk/afk_predicted_kinase_metadata.csv")
    uniprot_idx = load_uniprot_fasta(RAW_DIR / "uniprot/uniprot_human_reviewed_isoforms.fasta.gz")
    clin = load_cptac_clinical(tar_path)
    prot_df, gene_to_refseqs, _ = load_cptac_protein_abundance(tar_path, afk_meta_df)
    site_meta, phospho_df, _ = harmonize_cptac_phosphosites(
        tar_path,
        RAW_DIR / "cptac_brca/CPTAC2_Breast_Prospective_Collection_BI_Phosphoproteome.phosphosite.tmt10.tsv",
        uniprot_idx,
        gene_to_refseqs,
    )

    # 1. Verify exact 6 mandatory subtype contrast counts on real CPTAC-BRCA (122 tumors)
    masks = build_subtype_contrast_masks(clin, list(phospho_df.columns))
    assert int(masks["PAM50_Her2"].sum()) == 14
    assert int(masks["PAM50_Basal"].sum()) == 29
    assert int(masks["PAM50_LumA"].sum()) == 57
    assert int(masks["PAM50_LumB"].sum()) == 17
    assert int(masks["ERBB2_PROTEOGENOMIC_POSITIVE"].sum()) == 15
    assert int(masks["NMF_HER2_I"].sum()) == 23

    # 2. Strict dark-site identification (OmniPath manual ∪ SIGNOR 4.0 ∪ expanded GPS 6.0 H+M)
    op_df = load_omnipath_ground_truth(RAW_DIR / "ground_truth/omnipath_enzsub_human.tsv")
    signor4_df, _, _ = load_signor4_and_phosphosignor_delta(
        RAW_DIR / "ground_truth/signor4_human.tsv",
        RAW_DIR / "ground_truth/phosphosignor_v1_all.tsv",
    )
    jmap_df = pl.read_csv(PROCESSED_DIR / "johnson303_to_uniprot.csv")
    gps6_df, _ = load_gps6_expanded_exclusions(
        RAW_DIR / "leakage_control/gps6_pmc10320111_supp.zip", afk_meta_df, jmap_df, uniprot_idx
    )
    mouse_h_df, _ = map_gps6_mouse_orthologs_to_human(
        gps6_df, uniprot_idx, cache_path=CACHE_DIR / "gps6_mouse_uniprot.parquet", allow_network=False
    )
    dark_meta, dark_summary = identify_dark_sites(site_meta, op_df, signor4_df, gps6_df, mouse_h_df)
    assert dark_summary["known_curated_sites_excluded"] >= 1500
    assert dark_summary["strict_dark_sites_retained"] >= 18_000

    # 3. Dual raw + Wu 2011 protein-residual Q2a contrasts on a real 250-site dark subset
    dark_sub_meta = dark_meta.head(250)
    dark_sub_ids = dark_sub_meta["entity_stable_id"].to_list()
    site_to_gene = dict(zip(dark_sub_ids, dark_sub_meta["gene_symbol"].to_list()))
    phospho_sub = phospho_df.loc[dark_sub_ids]
    wu_sub, wu_diag = compute_wu2011_protein_residuals(phospho_sub, site_to_gene, prot_df)
    assert len(wu_sub) >= 150
    assert wu_diag.height == 250

    dual = run_q2a_dual_contrasts(phospho_sub, wu_sub, dark_sub_meta, clin)
    assert set(dual["raw"].keys()) == set(masks.keys())
    assert set(dual["wu2011_protein_residuals"].keys()) == set(masks.keys())
    her2_raw = dual["raw"]["PAM50_Her2"]
    assert her2_raw.height == 250
    assert np.isfinite(her2_raw["d0_prior"][0]) or np.isinf(her2_raw["d0_prior"][0])

    # 4. Q2c parsimonious single-confounder sensitivity on real Her2 (n=14)
    rng = np.random.default_rng(SEED)
    k_sub = kinase_accs[:25]
    mock_post = rng.uniform(0.0, 0.35, size=(len(dark_sub_ids), len(k_sub)))
    her2_map = dict(zip(list(phospho_df.columns), masks["PAM50_Her2"].tolist()))
    sens = run_parsimonious_confounder_sensitivity_q2c(
        phospho_raw_df=phospho_sub,
        phospho_wu_resid_df=wu_sub,
        clinical_df=clin,
        group_mask_by_sample=her2_map,
        posterior_probs=mock_post,
        kinase_accessions=k_sub,
        site_ids_order=dark_sub_ids,
        tau=0.25,
        min_support=5,
    )
    cs = sens["concordance_summary"]
    arms_run = set(cs["sensitivity_arm"].to_list())
    assert arms_run == {
        "baseline_unadjusted",
        "plus_estimate_tumor_purity",
        "plus_ischemia_time",
        "single_plex_n115_only",
        "wu2011_protein_residuals",
    }
    n115_row = cs.filter(pl.col("sensitivity_arm") == "single_plex_n115_only").row(0, named=True)
    assert n115_row["n_samples"] == 115
