"""Unit & real-data integration tests for Stage 5 Slice 3 (`src/context_fusion_q1c.py`)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import polars as pl
import pytest

from src import RAW_DIR, SEED
from src.context_fusion_q1c import (
    CURATED_ACTIVATION_LOOP_SITES,
    Q1cFeatureTensor,
    build_q1c_feature_tensor,
    compute_within_subtype_coregulation_features,
    evaluate_m4_adoption_gate,
    evaluate_model_ladder_cv,
    fit_final_q1c_posteriors,
    generate_bipartite_cv_splits,
    generate_substrate_group_cv_splits,
    load_q1c_train_state,
    run_hub_fingerprinting_negative_control,
    save_q1c_train_state,
)
from src.io_harmonize import (
    harmonize_cptac_phosphosites,
    load_cptac_clinical,
    load_cptac_mrna_linear_fpkm,
    load_cptac_protein_abundance,
    load_uniprot_fasta,
)
from src.stream_afk import parse_afk_kinase_metadata


def test_within_subtype_coregulation_blocks_subtype_confounding_and_self_leakage() -> None:
    """Blocker 2 + Blocker 6: between-subtype shift must vanish; self-site excluded from kinase phospho proxy."""
    rng = np.random.default_rng(SEED)
    n_samples = 80
    sample_ids = [f"S{i:03d}" for i in range(n_samples)]
    pam50 = ["Her2"] * 20 + ["Basal"] * 20 + ["LumA"] * 20 + ["LumB"] * 20
    her2_mask = np.array([p == "Her2" for p in pam50], dtype=bool)
    clin = pl.DataFrame({"SAMPLE_ID": sample_ids, "PAM50": pam50})

    # Site 0 (on AKT1 T308 itself!) and Site 1 (on unrelated substrate SUB1) have a huge +6.0 Her2 shift
    # Kinase P31749 (AKT1) protein ALSO has a huge +6.0 Her2 shift, but INDEPENDENT within-subtype noise!
    # Kinase P06493 (CDK1) protein has genuine within-subtype correlation with Site 2!
    z_shared = rng.normal(0.0, 1.0, size=n_samples)
    s0 = rng.normal(0.0, 0.5, size=n_samples) + 6.0 * her2_mask
    s1 = rng.normal(0.0, 0.5, size=n_samples) + 6.0 * her2_mask
    s2 = 0.9 * z_shared + 0.2 * rng.normal(0.0, 1.0, size=n_samples)

    k_akt1_prot = rng.normal(0.0, 0.5, size=n_samples) + 6.0 * her2_mask  # pure subtype confounder!
    k_cdk1_prot = 0.9 * z_shared + 0.2 * rng.normal(0.0, 1.0, size=n_samples)  # genuine within-subtype signal!

    site_ids = ["AKT1:T308", "SUB1:S10", "SUB2:S20"]
    phospho_df = pd.DataFrame(np.vstack([s0, s1, s2]), index=site_ids, columns=sample_ids)
    prot_df = pd.DataFrame(np.vstack([k_akt1_prot, k_cdk1_prot]), index=["AKT1", "CDK1"], columns=sample_ids)

    site_meta = pl.DataFrame(
        {
            "site_id": site_ids,
            "uniprot_accession": ["P31749", "Q11111", "Q22222"],
            "residue_number": [308, 10, 20],
            "residue_type": ["T", "S", "S"],
            "is_localized_single": [True, True, True],
            "is_st": [True, True, True],
        }
    )
    afk_meta_df = pl.DataFrame(
        {
            "kinase_accession": ["P31749", "P06493"],
            "kinase_name": ["AKT1", "CDK1"],
            "kinase_family": ["AKT", "CDK"],
        }
    )

    out = compute_within_subtype_coregulation_features(
        site_phospho_df=phospho_df,
        site_meta_df=site_meta,
        protein_df=prot_df,
        all_phospho_df=phospho_df,
        all_phospho_meta_df=site_meta,
        clinical_df=clin,
        kinase_accessions=["P31749", "P06493"],
        afk_meta_df=afk_meta_df,
    )

    # 1. Orthogonality: within-subtype residuals have zero subtype means (< 1e-10)
    for sub in ("Her2", "Basal", "LumA", "LumB"):
        m = np.array([p == sub for p in pam50])
        assert np.max(np.abs(out["substrate_residuals"][:, m].mean(axis=1))) < 1e-10
        assert np.max(np.abs(out["kinase_protein_residuals"][:, m].mean(axis=1))) < 1e-10

    # 2. Pure subtype-confounded pair (SUB1:S10 vs AKT1) must NOT show spurious high correlation
    assert abs(float(out["rho_within_prot"][1, 0])) < 0.25
    # 3. Genuine within-subtype correlated pair (SUB2:S20 vs CDK1) MUST show strong correlation
    assert float(out["rho_within_prot"][2, 1]) > 0.80
    # 4. Self-site autophosphorylation guard: AKT1:T308 vs AKT1's own phosphosites must be NaN (not 1.0!)
    assert np.isnan(out["k_phospho_med_rho"][0, 0])
    assert np.isnan(out["k_actloop_rho"][0, 0])
    # Meanwhile SUB1:S10 vs AKT1 activation-loop T308 is evaluated (not self!) and finite
    assert np.isfinite(out["k_actloop_rho"][1, 0])
    assert 308 in CURATED_ACTIVATION_LOOP_SITES["P31749"]


def test_bipartite_cv_zero_overlap_and_complete_coverage() -> None:
    """Co-Primary Gate A: zero overlap in BOTH substrate_gene AND kinase_family, 100% OOF coverage."""
    n_sites, n_k = 50, 30
    sub_genes = [f"SUB{i // 2}" for i in range(n_sites)]
    k_fams = [f"FAM{j // 3}" for j in range(n_k)]
    rng = np.random.default_rng(SEED)
    truth = rng.random((n_sites, n_k)) < 0.08

    splits = generate_bipartite_cv_splits(sub_genes, k_fams, truth, n_sub_folds=5, n_fam_folds=5)
    assert len(splits) == 25

    covered = np.zeros((n_sites, n_k), dtype=np.int32)
    sub_arr = np.asarray(sub_genes)
    fam_arr = np.asarray(k_fams)
    for tr_s, tr_k, va_s, va_k in splits:
        assert set(sub_arr[tr_s]).isdisjoint(set(sub_arr[va_s]))
        assert set(fam_arr[tr_k]).isdisjoint(set(fam_arr[va_k]))
        covered[np.ix_(va_s, va_k)] += 1

    # Every single (site, kinase) pair evaluated out-of-fold exactly once
    assert np.all(covered == 1)

    # Gate B substrate group CV also has zero substrate-gene overlap & exact 1x coverage
    g_splits = generate_substrate_group_cv_splits(sub_genes, truth, n_folds=5)
    g_cov = np.zeros((n_sites, n_k), dtype=np.int32)
    for tr_s, tr_k, va_s, va_k in g_splits:
        assert set(sub_arr[tr_s]).isdisjoint(set(sub_arr[va_s]))
        assert np.all(tr_k) and np.all(va_k)
        g_cov[np.ix_(va_s, va_k)] += 1
    assert np.all(g_cov == 1)


def _make_synthetic_tensor(
    n_sites: int,
    n_k: int,
    n_pos_target: int,
    genuine_context_signal: bool,
    seed: int = SEED,
) -> tuple[Q1cFeatureTensor, np.ndarray]:
    rng = np.random.default_rng(seed)
    sub_genes = [f"GENE_{i // 2}" for i in range(n_sites)]
    k_accs = [f"K{j:04d}" for j in range(n_k)]
    k_fams = [f"FAM_{j % 10}" for j in range(n_k)]

    truth = np.zeros((n_sites, n_k), dtype=bool)
    # Distribute positives across sites
    for p in range(n_pos_target):
        si = p % n_sites
        kj = (p * 7 + (p // n_sites)) % n_k
        truth[si, kj] = True

    afk = rng.uniform(0.01, 0.12, size=(n_sites, n_k)).astype(np.float32)
    afk[truth] = rng.uniform(0.20, 0.70, size=int(truth.sum())).astype(np.float32)

    # Build 16 base features matching BASE_FEATURE_NAMES
    p_clip = np.clip(afk.astype(np.float64), 1e-6, 1.0 - 1e-6)
    logit_p = np.log(p_clip / (1.0 - p_clip))
    etd = np.full((n_sites, n_k), 1.8)
    neg_log_rank = -np.log(np.argsort(np.argsort(-afk, axis=1), axis=1) + 1.0)
    ge_025 = (afk >= 0.25).astype(np.float64)
    plddt = rng.uniform(40.0, 95.0, size=(n_sites, n_k))

    # Tumor context features (cols 5..15)
    k_mrna = np.broadcast_to(rng.uniform(0.5, 5.0, size=(1, n_k)), (n_sites, n_k)).copy()
    k_det = np.broadcast_to(rng.uniform(0.2, 1.0, size=(1, n_k)), (n_sites, n_k)).copy()
    k_pdet = np.ones((n_sites, n_k))
    k_pmed = np.broadcast_to(rng.normal(0.0, 1.0, size=(1, n_k)), (n_sites, n_k)).copy()
    k_expr = np.ones((n_sites, n_k))
    rho_prot = rng.normal(0.0, 0.15, size=(n_sites, n_k))
    rho_kp = rng.normal(0.0, 0.15, size=(n_sites, n_k))
    rho_act = rng.normal(0.0, 0.15, size=(n_sites, n_k))
    if genuine_context_signal:
        # Pair-specific co-regulation boosts true (s, k) pairs genuinely
        rho_prot[truth] += 0.65
        rho_kp[truth] += 0.55

    feats = np.stack(
        [
            logit_p,
            etd,
            neg_log_rank,
            ge_025,
            plddt,
            k_mrna,
            k_det,
            k_pdet,
            k_pmed,
            k_expr,
            rho_prot,
            np.zeros_like(rho_prot),
            rho_kp,
            np.zeros_like(rho_kp),
            rho_act,
            np.zeros_like(rho_act),
        ],
        axis=-1,
    ).astype(np.float32)

    tensor = Q1cFeatureTensor(
        features=feats,
        feature_names=[f"f{i}" for i in range(16)],
        afk_scores=afk,
        m1_expressed_mask=np.ones(n_k, dtype=bool),
        substrate_genes=sub_genes,
        kinase_accessions=k_accs,
        kinase_families=k_fams,
        tumor_context_col_indices=list(range(5, 16)),
    )
    return tensor, truth


def test_low_count_fallback_full_ladder_and_zero_cross_fold_leakage() -> None:
    """Blocker 6: n_pos < 300 skips M3/M4; n_pos >= 300 runs M0..M3; zero cross-fold leakage."""
    # 1. Low-count fallback (n_pos = 60 < 300)
    t_small, y_small = _make_synthetic_tensor(n_sites=40, n_k=20, n_pos_target=60, genuine_context_signal=True)
    res_small = evaluate_model_ladder_cv(
        t_small, y_small, cv_mode="bipartite", n_sub_folds=3, n_fam_folds=3, run_m4=True
    )
    assert res_small["low_count_fallback_active"] is True
    assert res_small["n_pos"] == 60
    assert set(res_small["metrics"].keys()) == {"M0_static_afk", "M1_expr_gated_afk", "M2_l2_logit"}
    assert res_small["skipped_models"]["M3_monotonic_hgb"] == "skipped_low_count_n_pos_lt_300"
    assert res_small["skipped_models"]["M4_compact_mlp"] == "skipped_low_count_n_pos_lt_300"

    gate_low = evaluate_m4_adoption_gate(res_small, y_small, t_small.substrate_genes)
    assert gate_low["adopt_m4"] is False

    # 2. Full ladder (n_pos = 340 >= 300) runs M0..M3 cleanly under BOTH Gate A & Gate B
    t_full, y_full = _make_synthetic_tensor(n_sites=170, n_k=20, n_pos_target=340, genuine_context_signal=True)
    res_bip = evaluate_model_ladder_cv(
        t_full, y_full, cv_mode="bipartite", n_sub_folds=3, n_fam_folds=3, run_m4=False
    )
    assert res_bip["low_count_fallback_active"] is False
    assert set(res_bip["metrics"].keys()) == {
        "M0_static_afk",
        "M1_expr_gated_afk",
        "M2_l2_logit",
        "M3_monotonic_hgb",
    }
    assert res_bip["metrics"]["M2_l2_logit"]["micro_auprc"] > res_bip["metrics"]["M0_static_afk"]["micro_auprc"]
    assert res_bip["metrics"]["M3_monotonic_hgb"]["micro_auprc"] > res_bip["metrics"]["M0_static_afk"]["micro_auprc"]

    # 3. Zero cross-fold leakage check: corrupting features in validation block (0, 0) ONLY
    # must leave OOF predictions in validation block (0, 0) fitted strictly from train (non-0, non-0),
    # AND must NOT change a single bit of OOF predictions in any block whose train excludes (0, 0)
    # Wait: even cleaner — perturb ONLY a single validation pair's feature in block (0, 0):
    # since block (0, 0) is NOT in its own training set, all OTHER pairs in block (0, 0) must get
    # bit-for-bit IDENTICAL predictions!
    splits = generate_bipartite_cv_splits(t_small.substrate_genes, t_small.kinase_families, y_small, 3, 3)
    _, _, va_s0, va_k0 = splits[0]
    va_si = np.where(va_s0)[0]
    va_kj = np.where(va_k0)[0]
    t_pert = Q1cFeatureTensor(
        features=t_small.features.copy(),
        feature_names=t_small.feature_names,
        afk_scores=t_small.afk_scores,
        m1_expressed_mask=t_small.m1_expressed_mask,
        substrate_genes=t_small.substrate_genes,
        kinase_accessions=t_small.kinase_accessions,
        kinase_families=t_small.kinase_families,
        tumor_context_col_indices=t_small.tumor_context_col_indices,
    )
    # Corrupt ONLY site va_si[0], kinase va_kj[0] in validation block 0
    t_pert.features[va_si[0], va_kj[0], 4] = 999999.0
    res_pert = evaluate_model_ladder_cv(
        t_pert, y_small, cv_mode="bipartite", n_sub_folds=3, n_fam_folds=3
    )
    # Every OTHER pair in validation block 0 must be bit-for-bit unchanged (zero test-set scaler/imputer leakage!)
    p_orig = res_small["oof_predictions"]["M2_l2_logit"][np.ix_(va_s0, va_k0)]
    p_new = res_pert["oof_predictions"]["M2_l2_logit"][np.ix_(va_s0, va_k0)]
    np.testing.assert_allclose(p_orig[1:, :], p_new[1:, :], rtol=0.0, atol=0.0)


def test_hub_fingerprinting_negative_control_distinguishes_genuine_vs_hub_noise() -> None:
    """Blocker 6: hub-shuffle control passes genuine co-regulation and catches uninformative/hub noise."""
    # 1. Genuine co-regulation signal -> real beats shuffled null cleanly (p < 0.05, hub_fingerprinting_detected=False)
    t_gen, y_gen = _make_synthetic_tensor(n_sites=50, n_k=20, n_pos_target=75, genuine_context_signal=True)
    ctrl_gen = run_hub_fingerprinting_negative_control(
        t_gen, y_gen, model_name="M2_l2_logit", cv_mode="bipartite", n_shuffles=25, n_sub_folds=3, n_fam_folds=3
    )
    assert ctrl_gen["p_real_beats_shuffled"] < 0.05
    assert ctrl_gen["hub_fingerprinting_detected"] is False

    # 2. Pure uninformative / random kinase-context noise -> flagged as hub_fingerprinting_detected=True
    t_null, y_null = _make_synthetic_tensor(n_sites=50, n_k=20, n_pos_target=75, genuine_context_signal=False)
    ctrl_null = run_hub_fingerprinting_negative_control(
        t_null, y_null, model_name="M2_l2_logit", cv_mode="bipartite", n_shuffles=25, n_sub_folds=3, n_fam_folds=3
    )
    assert ctrl_null["hub_fingerprinting_detected"] is True


def test_real_cptac_feature_tensor_slice() -> None:
    """Smoke integration test on a real 20-site slice of CPTAC-BRCA + 372 AFK kinases."""
    tar_path = RAW_DIR / "cptac_brca/brca_cptac_2020.tar.gz"
    kinase_accs, afk_meta_df = parse_afk_kinase_metadata(RAW_DIR / "afk/afk_predicted_kinase_metadata.csv")
    uniprot_idx = load_uniprot_fasta(RAW_DIR / "uniprot/uniprot_human_reviewed_isoforms.fasta.gz")
    clin = load_cptac_clinical(tar_path)
    fpkm_lin, _, _ = load_cptac_mrna_linear_fpkm(tar_path, afk_meta_df)
    prot_df, gene_to_refseqs, _ = load_cptac_protein_abundance(tar_path, afk_meta_df)
    site_meta, phospho_df, _ = harmonize_cptac_phosphosites(
        tar_path,
        RAW_DIR / "cptac_brca/CPTAC2_Breast_Prospective_Collection_BI_Phosphoproteome.phosphosite.tmt10.tsv",
        uniprot_idx,
        gene_to_refseqs,
    )
    # Pick 20 well-observed localized 1_1 S/T sites
    st_meta = site_meta.filter(
        pl.col("is_localized_single") & pl.col("is_st") & pl.col("uniprot_accession").is_not_null()
    ).head(20)
    sub_ids = st_meta["entity_stable_id"].to_list()
    sub_phospho = phospho_df.loc[sub_ids]

    coreg = compute_within_subtype_coregulation_features(
        site_phospho_df=sub_phospho,
        site_meta_df=st_meta,
        protein_df=prot_df,
        all_phospho_df=phospho_df,
        all_phospho_meta_df=site_meta,
        clinical_df=clin,
        kinase_accessions=kinase_accs,
        afk_meta_df=afk_meta_df,
    )
    assert coreg["rho_within_prot"].shape == (20, 372)
    assert coreg["k_phospho_med_rho"].shape == (20, 372)
    assert coreg["k_actloop_rho"].shape == (20, 372)
    assert np.isfinite(coreg["rho_within_prot"]).sum() > 1000

    rng = np.random.default_rng(SEED)
    mock_afk = rng.uniform(0.0, 0.3, size=(20, 372)).astype(np.float32)
    tensor = build_q1c_feature_tensor(
        afk_scores=mock_afk,
        etd10=np.full(20, 1.5),
        site_plddt=np.full(20, 75.0),
        substrate_genes=st_meta["gene_symbol"].to_list(),
        kinase_accessions=kinase_accs,
        afk_meta_df=afk_meta_df,
        fpkm_linear_df=fpkm_lin,
        protein_df=prot_df,
        coreg_features=coreg,
    )
    assert tensor.features.shape == (20, 372, 16)
    assert int(tensor.m1_expressed_mask.sum()) > 250


def test_hb5f_exclude_pair_mask_wnew4_chunking_and_hb5b_state_persistence(tmp_path: Path) -> None:
    """
    Gate V2 HB-5F, W-NEW-4, & HB-5B regression test:
      1. `exclude_pair_mask` prevents known GPS 6.0 / Sugiyama high-P_AFK training positives
         from being labeled `y = 0` negatives and collapsing M2 calibrated posteriors!
      2. Chunked `fit_final_q1c_posteriors(chunk_sites=7)` matches unchunked (`chunk_sites=1000`)
         to `< 1e-12` (W-NEW-4).
      3. `save_q1c_train_state` / `load_q1c_train_state` round-trip preserves arrays & metadata
         identically without pickle (HB-5B).
    """
    n_sites, n_k = 60, 24
    tensor, truth_2a = _make_synthetic_tensor(
        n_sites=n_sites, n_k=n_k, n_pos_target=90, genuine_context_signal=True, seed=SEED
    )
    # Inject 120 known GPS 6.0 training positives (NOT in truth_2a!) drawn from the EXACT same
    # positive feature distribution as truth_2a (just like real GPS 6.0 vs Stratum 2a pairs!)
    rng_inj = np.random.default_rng(SEED + 7)
    excl_mask = np.zeros((n_sites, n_k), dtype=bool)
    injected = 0
    for i in range(n_sites):
        for j in range(n_k):
            if not truth_2a[i, j] and injected < 120 and (i + j) % 5 == 0:
                excl_mask[i, j] = True
                p_c = float(rng_inj.uniform(0.20, 0.70))
                tensor.afk_scores[i, j] = np.float32(p_c)
                tensor.features[i, j, 0] = np.float32(np.log(p_c / (1.0 - p_c)))
                tensor.features[i, j, 3] = np.float32(1.0 if p_c >= 0.25 else 0.0)
                tensor.features[i, j, 10] += np.float32(0.65)
                tensor.features[i, j, 12] += np.float32(0.55)
                injected += 1
    # Recompute exact per-site AFK ranks (`neg_log_rank_afk`, col 2) so injected GPS 6.0 positives
    # carry genuine top-rank AFK features just like real GPS 6.0 training positives!
    tensor.features[:, :, 2] = (
        -np.log(np.argsort(np.argsort(-tensor.afk_scores, axis=1), axis=1) + 1.0)
    ).astype(np.float32)

    # 1. Compare M2 posterior on held-out high-P_AFK sites WITH vs WITHOUT exclude_pair_mask
    eval_tensor, _ = _make_synthetic_tensor(
        n_sites=20, n_k=n_k, n_pos_target=30, genuine_context_signal=True, seed=SEED + 99
    )
    high_p_eval = eval_tensor.afk_scores >= 0.40
    post_unmasked, _ = fit_final_q1c_posteriors(
        tensor, truth_2a, eval_tensor, model_name="M2_l2_logit", seed=SEED, exclude_pair_mask=None
    )
    post_masked, meta_masked = fit_final_q1c_posteriors(
        tensor, truth_2a, eval_tensor, model_name="M2_l2_logit", seed=SEED, exclude_pair_mask=excl_mask, chunk_sites=7
    )
    assert meta_masked["n_pairs_masked_train"] == int(excl_mask.sum())
    assert float(post_masked[high_p_eval].mean()) > float(post_unmasked[high_p_eval].mean()) + 0.15

    # 2. Chunked vs unchunked parity (< 1e-12, W-NEW-4)
    post_unchunked, _ = fit_final_q1c_posteriors(
        tensor, truth_2a, eval_tensor, model_name="M2_l2_logit", seed=SEED, exclude_pair_mask=excl_mask, chunk_sites=1000
    )
    np.testing.assert_allclose(post_masked, post_unchunked, rtol=0.0, atol=1e-12)

    # 3. CV + hub-shuffle accept exclude_pair_mask cleanly & report n_pairs_masked
    cv_masked = evaluate_model_ladder_cv(
        tensor, truth_2a, cv_mode="bipartite", n_sub_folds=3, n_fam_folds=3, exclude_pair_mask=excl_mask
    )
    assert cv_masked["n_pairs_masked"] == int(excl_mask.sum())
    assert cv_masked["metrics"]["M2_l2_logit"]["n_pairs_masked"] == int(excl_mask.sum())
    hub_masked = run_hub_fingerprinting_negative_control(
        tensor, truth_2a, model_name="M2_l2_logit", cv_mode="bipartite", n_shuffles=10, n_sub_folds=3, n_fam_folds=3, exclude_pair_mask=excl_mask
    )
    assert np.isfinite(hub_masked["real_micro_auprc"])

    # 4. Save/load Stage 3 train state round-trip (HB-5B)
    npz_path = tmp_path / "stage3_train_state.npz"
    save_q1c_train_state(npz_path, tensor, truth_2a, excl_mask)
    t_rt, y_rt, e_rt = load_q1c_train_state(npz_path)
    np.testing.assert_array_equal(t_rt.features, tensor.features)
    np.testing.assert_array_equal(t_rt.afk_scores, tensor.afk_scores)
    np.testing.assert_array_equal(t_rt.m1_expressed_mask, tensor.m1_expressed_mask)
    np.testing.assert_array_equal(y_rt, truth_2a)
    assert e_rt is not None
    np.testing.assert_array_equal(e_rt, excl_mask)
    assert t_rt.substrate_genes == tensor.substrate_genes
    assert t_rt.kinase_accessions == tensor.kinase_accessions
    assert t_rt.kinase_families == tensor.kinase_families
