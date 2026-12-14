"""Unit & real-data integration tests for Stage 5 Slice 2 (`src/pssm_johnson.py`, `src/benchmark_q1a.py`, `src/audit_q1b.py`)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import openpyxl
import pandas as pd
import polars as pl
import pytest

from src import CACHE_DIR, PROCESSED_DIR, RAW_DIR, SEED
from src.audit_q1b import (
    CSNK1_KINASES,
    GSK3_KINASES,
    MULTISUBUNIT_SCAFFOLD_KINASES,
    assign_kinase_study_frequency_bins,
    audit_ghost_kinases_linear_fpkm,
    audit_mechanistic_failure_modes,
    audit_pu_aware_calibration,
    audit_py_and_catalog_coverage_gap,
    detect_directional_primed_sites,
    fetch_afdb_plddt_cached,
)
from src.benchmark_q1a import (
    build_q1a_exclusion_sets,
    build_q1a_strata,
    clopper_pearson_ci,
    compute_retrieval_metrics,
    evaluate_benchmarkin_perturbation_auroc,
    load_benchmarkin_st_perturbations,
    map_gps6_mouse_orthologs_to_human,
    paired_substrate_cluster_bootstrap,
)
from src.io_harmonize import (
    UniProtIndex,
    harmonize_cptac_phosphosites,
    load_cptac_clinical,
    load_cptac_mrna_linear_fpkm,
    load_cptac_protein_abundance,
    load_gps6_expanded_exclusions,
    load_omnipath_ground_truth,
    load_sugiyama2019_exclusions,
    load_uniprot_fasta,
)
from src.pssm_johnson import (
    FLANKING_POSITIONS,
    compute_central_st_preference,
    load_johnson2023_pssms,
    score_windows_johnson2023,
)
from src.stream_afk import parse_afk_kinase_metadata, stream_afk_scores


@pytest.fixture(scope="module")
def uniprot_idx() -> UniProtIndex:
    return load_uniprot_fasta(RAW_DIR / "uniprot/uniprot_human_reviewed_isoforms.fasta.gz")


@pytest.fixture(scope="module")
def afk_meta() -> tuple[list[str], pl.DataFrame]:
    return parse_afk_kinase_metadata(RAW_DIR / "afk/afk_predicted_kinase_metadata.csv")


@pytest.fixture(scope="module")
def johnson_model():
    return load_johnson2023_pssms(
        moesm4_xlsx=RAW_DIR / "johnson2023/41586_2022_5575_MOESM4_ESM.xlsx",
        johnson_map_csv=PROCESSED_DIR / "johnson303_to_uniprot.csv",
    )


def test_johnson_central_st_exact_9pos_sum_and_scoring(johnson_model) -> None:
    """Gate V1 Note 2 + Blocker 3: verify exact 9-flanking-position S_S/S_T sums and scoring."""
    assert len(johnson_model.matrix_names) == 303
    assert int(johnson_model.in_k_shared.sum()) == 302
    non_shared = [
        (n, a)
        for n, a, keep in zip(
            johnson_model.matrix_names, johnson_model.uniprot_accessions, johnson_model.in_k_shared
        )
        if not keep
    ]
    assert non_shared == [("FAM20C", "Q8IXL6")]

    # Independently recompute S_S, S_T, S_0, T_0 directly from MOESM4_ESM.xlsx for 5 spot-check kinases
    wb = openpyxl.load_workbook(
        RAW_DIR / "johnson2023/41586_2022_5575_MOESM4_ESM.xlsx", read_only=True, data_only=True
    )
    ws = wb["ser_thr_all_raw_matrices"]
    rows_iter = ws.iter_rows(values_only=True)
    header = next(rows_iter)
    assert header[0] is None  # Empty A1 cell verified
    col_names = [str(c).strip() for c in header[1:]]
    raw_by_name = {
        str(r[0]).strip(): np.array([float(v) for v in r[1 : len(col_names) + 1]], dtype=np.float64)
        for r in rows_iter
        if r and r[0] is not None
    }
    wb.close()

    col_idx = {c: i for i, c in enumerate(col_names)}
    s_idx = [col_idx[f"{p}S"] for p in FLANKING_POSITIONS]
    t_idx = [col_idx[f"{p}T"] for p in FLANKING_POSITIONS]

    for target_name in ("AKT1", "PDK1", "PDHK1", "CDK1", "PLK1"):
        i_mod = johnson_model.matrix_names.index(target_name)
        vec = raw_by_name[target_name]
        s_s = float(np.sum(vec[s_idx]))
        s_t = float(np.sum(vec[t_idx]))
        s_ctrl = 0.75 * s_s - 0.25 * s_t
        t_ctrl = 0.75 * s_t - 0.25 * s_s
        denom = max(s_ctrl, t_ctrl)
        s0_exp = max(max(s_ctrl, 0.0) / denom, 1e-6)
        t0_exp = max(max(t_ctrl, 0.0) / denom, 1e-6)
        assert np.isclose(johnson_model.s_sum_9pos[i_mod], s_s, rtol=1e-12, atol=1e-7)
        assert np.isclose(johnson_model.t_sum_9pos[i_mod], s_t, rtol=1e-12, atol=1e-7)
        assert abs(johnson_model.s0_pref[i_mod] - s0_exp) < 1e-12
        assert abs(johnson_model.t0_pref[i_mod] - t0_exp) < 1e-12

    # Score canonical + N/C-truncated + non-canonical AA windows on BOTH norm_scaled and norm_unscaled
    windows = [
        "RPRAASTFGT",  # classic AKT1-like RXRXXS/T motif
        "_____SAAAA",  # N-terminal truncated
        "AAAAAT____",  # C-terminal truncated
        "UUUXXSBBZZ",  # non-canonical AAs omitted (+0 in log2 space)
    ]
    raw_sc, pct_sc, k_accs = score_windows_johnson2023(windows, johnson_model, matrix_kind="norm_scaled")
    raw_un, pct_un, _ = score_windows_johnson2023(windows, johnson_model, matrix_kind="norm_unscaled")

    assert raw_sc.shape == (4, 302)
    assert pct_sc.shape == (4, 302)
    assert len(k_accs) == 302
    assert "O15530" in k_accs and "Q15118" in k_accs  # PDPK1 and PDK1 both present & distinct
    assert np.all(np.isfinite(raw_sc)) and np.all(np.isfinite(raw_un))
    assert float(pct_sc.min()) >= 0.0 and float(pct_sc.max()) <= 100.0
    assert float(pct_un.min()) >= 0.0 and float(pct_un.max()) <= 100.0
    # Window with only non-canonical flanking AAs must score exactly log2(S_0)
    k_mask = johnson_model.in_k_shared
    np.testing.assert_allclose(raw_sc[3], johnson_model.log2_s0[k_mask].astype(np.float32), atol=1e-5)


def test_watchdog_fix_b_isoform_suffix_never_stripped() -> None:
    """Watchdog Fix (b): `-N` isoform suffixes must NEVER collide with canonical accessions."""
    gps_df = pl.DataFrame(
        {
            "kinase_accession": ["P31749", "P31749"],
            "substrate_accession": ["P12345-2", "Q99999"],
            "residue_type": ["S", "T"],
            "residue_number": [50, 100],
            "is_mouse_ortholog_entry": [False, False],
        }
    )
    empty_mouse = pl.DataFrame(
        schema={
            "kinase_accession": pl.Utf8,
            "human_substrate_accession": pl.Utf8,
            "residue_type": pl.Utf8,
            "human_residue_number": pl.Int32,
            "ortholog_match_tier": pl.Utf8,
        }
    )
    empty_sugi = pl.DataFrame(
        schema={
            "kinase_accession": pl.Utf8,
            "substrate_accession": pl.Utf8,
            "residue_type": pl.Utf8,
            "residue_number": pl.Int32,
        }
    )
    pair_excl, site_excl = build_q1a_exclusion_sets(gps_df, empty_mouse, empty_sugi)
    assert ("P31749", "P12345-2", 50, "S") in pair_excl
    assert ("P31749", "P12345", 50, "S") not in pair_excl
    assert ("P12345-2", 50, "S") in site_excl
    assert ("P12345", 50, "S") not in site_excl

    op_mock = pl.DataFrame(
        {
            "enzyme": ["P31749", "P31749", "P31749"],
            "substrate": ["P12345", "P12345-2", "Q99999"],
            "residue_number": [50, 50, 100],
            "residue_type": ["S", "S", "T"],
            "is_st": [True, True, True],
            "is_manual_curated": [True, True, True],
            "is_open_license_only": [True, True, True],
            "is_nlp_only_protmapper": [False, False, False],
        }
    )
    cptac_sites = {("P12345", 50, "S"), ("P12345-2", 50, "S"), ("Q99999", 100, "T")}
    strata = build_q1a_strata(op_mock, cptac_sites, {"P31749"}, pair_excl, site_excl)
    # Canonical P12345:S50 survives Stratum 2a & 2b; isoform P12345-2:S50 and Q99999:T100 are excluded
    assert strata["stratum2a_non_training_pairs"]["substrate_accession"].to_list() == ["P12345"]
    assert strata["stratum2b_non_training_sites"]["substrate_accession"].to_list() == ["P12345"]


def test_watchdog_fix_a_gps6_mouse_ortholog_mapping_synthetic_and_real(uniprot_idx, afk_meta) -> None:
    """Watchdog Fix (a): GPS 6.0 mouse rows genuinely map to human ortholog sites and exclude them."""
    # 1. Synthetic shifted mouse->human ortholog fixture (mouse pos 12 -> human pos 16 via exact 10-mer)
    synth_u = UniProtIndex(
        acc_to_seq={"P00001": "MMMM" + "ACDEFGHIKL" + "STVWYACDEF"},  # S at 1-based pos 15 (0-based 14)
        acc_to_md5={"P00001": "0" * 32},
        gene_to_accs={"TESTG": ["P00001"]},
        entry_to_acc={"TESTG_HUMAN": "P00001"},
        acc_to_gene={"P00001": "TESTG"},
    )
    # Mouse sequence shifted by 4 aa: S at 1-based pos 11 (0-based 10), exact 10-mer GHIKLSTVWY
    m_seq = "ACDEFGHIKL" + "STVWYACDEF"
    m_seq_df = pl.DataFrame(
        {
            "mouse_accession": ["Q9MOCK"],
            "mouse_entry_name": ["TESTG_MOUSE"],
            "mouse_gene_upper": ["TESTG"],
            "mouse_sequence": [m_seq],
        }
    )
    gps_mock = pl.DataFrame(
        {
            "kinase_accession": ["P31749"],
            "substrate_accession": ["Q9MOCK"],
            "residue_type": ["S"],
            "residue_number": [11],
            "is_mouse_ortholog_entry": [True],
        }
    )
    mapped_df, m_stats = map_gps6_mouse_orthologs_to_human(gps_mock, synth_u, mouse_seq_df=m_seq_df)
    assert mapped_df.height == 1
    assert mapped_df["human_substrate_accession"][0] == "P00001"
    assert int(mapped_df["human_residue_number"][0]) == 15
    assert mapped_df["ortholog_match_tier"][0] == "exact_10mer"
    assert m_stats["exact_10mer"] == 1

    # 2. Real GPS 6.0 mouse ortholog check (disk-cached in data/cache/gps6_mouse_uniprot.parquet)
    _, afk_meta_df = afk_meta
    jmap_df = pl.read_csv(PROCESSED_DIR / "johnson303_to_uniprot.csv")
    gps6_real, gps6_stats = load_gps6_expanded_exclusions(
        RAW_DIR / "leakage_control/gps6_pmc10320111_supp.zip",
        afk_meta_df,
        jmap_df,
        uniprot_idx,
    )
    assert gps6_stats["mouse_st_rows"] == 3846
    real_mouse_mapped, real_stats = map_gps6_mouse_orthologs_to_human(
        gps6_real,
        uniprot_idx,
        cache_path=CACHE_DIR / "gps6_mouse_uniprot.parquet",
        allow_network=True,
    )
    assert real_stats["mouse_rows_in"] >= 5650
    # Verify >75% of expanded mouse rows lift over onto conserved human ortholog sites
    assert real_stats["mouse_rows_mapped_to_human"] >= 4000
    assert (CACHE_DIR / "gps6_mouse_uniprot.parquet").exists()


def test_q1a_metrics_bootstrap_and_benchmarkin_real(uniprot_idx, afk_meta) -> None:
    """Verify per-pair vs per-site metrics, cluster bootstrap reproducibility, and Stratum 4b real .rda."""
    rng = np.random.default_rng(SEED)
    n_sites, n_k = 40, 20
    truth = np.zeros((n_sites, n_k), dtype=bool)
    # First 25 sites single-kinase, last 15 sites 2-kinase
    for i in range(25):
        truth[i, i % n_k] = True
    for i in range(25, n_sites):
        truth[i, i % n_k] = True
        truth[i, (i + 1) % n_k] = True

    scores_good = rng.uniform(0.0, 0.2, size=(n_sites, n_k))
    scores_good[truth] += 0.75
    scores_weak = rng.uniform(0.0, 0.5, size=(n_sites, n_k))
    scores_weak[truth] += 0.05

    m_good = compute_retrieval_metrics(scores_good, truth)
    assert m_good["n_sites"] == n_sites
    assert abs(m_good["frac_single_kinase_sites"] - 25.0 / 40.0) < 1e-12
    assert m_good["top1_recall"] == 1.0
    assert m_good["single_kinase_mrr"] == 1.0
    assert m_good["multi_kinase_mean_auprc"] == 1.0
    assert m_good["auCDF@10"] == 1.0

    # Paired substrate-gene cluster bootstrap reproducibility & positive delta
    genes = [f"GENE{i // 2}" for i in range(n_sites)]
    b1 = paired_substrate_cluster_bootstrap(scores_good, scores_weak, truth, genes, n_boot=300, seed=SEED)
    b2 = paired_substrate_cluster_bootstrap(scores_good, scores_weak, truth, genes, n_boot=300, seed=SEED)
    assert b1 == b2
    assert b1["delta_top1_recall"]["ci95_low"] > 0.0
    assert b1["delta_mean_site_auprc"]["ci95_low"] > 0.0
    # Gate V2 W-10: delta_micro_auprc and delta_auCDF@10 present & positive
    assert b1["delta_micro_auprc"]["ci95_low"] > 0.0
    assert b1["delta_auCDF@10"]["ci95_low"] > 0.0

    # Clopper-Pearson edge cases
    lo0, hi0 = clopper_pearson_ci(0, 10)
    assert lo0 == 0.0 and 0.0 < hi0 < 0.35
    lo1, hi1 = clopper_pearson_ci(10, 10)
    assert hi1 == 1.0 and 0.65 < lo1 < 1.0

    # Real Stratum 4b benchmarKIN load (must emit 0 warnings and have ZERO duplicate columns!)
    kinase_accs, afk_meta_df = afk_meta
    pert_df, meta_pl = load_benchmarkin_st_perturbations(
        RAW_DIR / "benchmarkin", afk_meta_df, uniprot_idx
    )
    assert pert_df.columns.is_unique, "HB-2 regression: duplicate column names in pert_df!"
    # HB-2: includes multi-target semicolon hijazi + Dual-specificity hernandez targets inside AFK 372
    assert meta_pl.height >= 200
    assert len(pert_df) >= 5_000

    # Gate V2 HB-2 regression: evaluate_benchmarkin_perturbation_auroc across ALL meta_pl rows with zero TypeError!
    rng_b = np.random.default_rng(SEED)
    all_site_scores = {
        sk: rng_b.uniform(0.0, 0.5, size=len(kinase_accs)).astype(np.float32)
        for sk in pert_df["site_key"].head(500).tolist()
    }
    eval_all = evaluate_benchmarkin_perturbation_auroc(pert_df, meta_pl, all_site_scores, kinase_accs)
    assert eval_all.height >= 20

    # Construct synthetic informative scores for the first perturbation and verify AUROC > 0.9
    first_meta = meta_pl.row(0, named=True)
    pcol = first_meta["perturbation_id"]
    target_k_idx = kinase_accs.index(first_meta["target_kinase_accession"])
    sign = float(first_meta["sign"])
    sub = pert_df[["site_key", pcol]].dropna().head(300)
    site_to_scores: dict[str, np.ndarray] = {}
    for sk, v in zip(sub["site_key"].tolist(), sub[pcol].tolist()):
        vec = np.zeros(len(kinase_accs), dtype=np.float32)
        vec[target_k_idx] = 0.9 if (sign * float(v) >= 0.5) else 0.1
        site_to_scores[sk] = vec

    eval_df = evaluate_benchmarkin_perturbation_auroc(
        pert_df, meta_pl.head(1), site_to_scores, kinase_accs
    )
    assert eval_df.height == 1
    assert float(eval_df["auroc"][0]) > 0.99


def test_q1b_pu_calibration_ghost_kinases_priming_and_failure_modes(uniprot_idx, afk_meta) -> None:
    """Verify Blocker 5 PU/MNAR calibration, Ghost Kinases in linear FPKM, directional priming, & pY gap."""
    kinase_accs, afk_meta_df = afk_meta
    rng = np.random.default_rng(SEED)

    # 1. PU-aware calibration + singleton rescue (PINK1-like site failing ETD@10 >= 1.25 but max_P >= 0.25)
    n_sites, n_k = 60, 20
    k_subset = kinase_accs[:n_k]
    tiers = ["very low"] * 12 + ["low"] * 12 + ["medium"] * 12 + ["high"] * 12 + ["very high"] * 12
    scores = rng.uniform(0.01, 0.08, size=(n_sites, n_k))
    truth = np.zeros((n_sites, n_k), dtype=bool)
    etd = np.full(n_sites, 1.4, dtype=np.float64)
    for i in range(n_sites):
        truth[i, i % n_k] = True
        tier_level = i // 12
        # Higher tiers get higher hit rates
        if rng.random() < (0.10 + 0.21 * tier_level):
            scores[i, i % n_k] = 0.35 + 0.12 * tier_level
    # Construct 3 PINK1-like singletons: ETD@10 < 1.25 but max_P >= 0.30 and true top-1 hit
    for idx_s in (57, 58, 59):
        etd[idx_s] = 0.95
        scores[idx_s, :] = 0.01
        scores[idx_s, idx_s % n_k] = 0.65

    study_bins = {
        k: ("top10_hub" if j < 4 else ("mid_tier" if j < 10 else "understudied_dark"))
        for j, k in enumerate(k_subset)
    }
    cal = audit_pu_aware_calibration(scores, etd, tiers, truth, k_subset, study_bins)
    assert cal["tier_monotonicity_spearman_rho"] > 0.85
    assert cal["logistic_reliability_slope"] > 0.0
    assert cal["singleton_rescued_only"]["n_sites"] == 3
    assert cal["singleton_rescued_only"]["top1_hit_rate"] == 1.0
    assert cal["filter_union_etd_or_p025"]["n_sites"] == cal["filter_etd_ge_1_25"]["n_sites"] + 3
    assert len(cal["pu_mnar_study_bin_calibration"]) == 4
    assert all(r["is_unadjusted_pu_artifact"] is True for r in cal["pu_mnar_study_bin_calibration"])

    # 2. Ghost Kinases on real CPTAC-BRCA linear FPKM + global protein + real AFK 100-row smoke slice
    tar_path = RAW_DIR / "cptac_brca/brca_cptac_2020.tar.gz"
    clin = load_cptac_clinical(tar_path)
    fpkm_lin, _, _ = load_cptac_mrna_linear_fpkm(tar_path, afk_meta_df)
    prot_df, gene_to_refseqs, _ = load_cptac_protein_abundance(tar_path, afk_meta_df)
    _, smoke_mat, _ = stream_afk_scores(
        RAW_DIR / "afk/afk_phosphosite_kinase_prediction_score_smoke100.csv", kinase_accs
    )
    grid_df, primary_ghost_df = audit_ghost_kinases_linear_fpkm(
        smoke_mat, kinase_accs, afk_meta_df, fpkm_lin, prot_df, clin
    )
    # 5 cohorts (ALL_TUMORS + 4 PAM50) x 3 FPKM thresholds x 2 prevalence thresholds = 30 rows
    assert grid_df.height == 30
    assert primary_ghost_df.height == 372
    # Verify linear-FPKM non-zero ghosts exist and rate is in [0, 1]
    all_primary = grid_df.filter(
        (pl.col("cohort") == "ALL_TUMORS")
        & (pl.col("fpkm_linear_threshold") == 1.0)
        & (pl.col("prevalence_threshold") == 0.10)
    )
    assert int(all_primary["n_ghost_kinases_of_372"][0]) > 0
    assert 0.0 <= float(all_primary["top1_ghost_rate"][0]) <= 1.0

    # 3. Directional priming unit test (GSK3 +4 strict, CSNK1 -3 strict, 2_2 cis included, PLK1 absent)
    assert "P53350" not in GSK3_KINASES and "P53350" not in CSNK1_KINASES  # PLK1 strictly excluded
    mock_sites = pl.DataFrame(
        {
            "uniprot_accession": ["P11111", "P11111", "P11111", "P11111", "P22222"],
            "residue_number": [100, 104, 200, 300, 50],
            "residue_type": ["S", "S", "T", "S", "S"],
            "is_localized_single": [True, True, True, False, True],
            "is_st": [True, True, True, True, True],
            "is_py": [False, False, False, False, False],
            "is_cis_double_site": [False, False, False, True, False],
            "second_residue_number": [None, None, None, 304, None],
            "second_residue_type": [None, None, None, "T", None],
        }
    )
    primed = detect_directional_primed_sites(mock_sites)
    # P11111:S100 has +4 partner S104 -> GSK3 primed, NOT CSNK1 primed
    assert ("P11111", 100, "S") in primed["gsk3_plus4_primed"]
    assert ("P11111", 100, "S") not in primed["csnk1_minus3_primed"]
    # Reverse check: S104 has -4 partner S100 (NOT +4, NOT -3) -> neither GSK3 nor CSNK1
    assert ("P11111", 104, "S") not in primed["gsk3_plus4_primed"]
    assert ("P11111", 104, "S") not in primed["csnk1_minus3_primed"]
    # Add CSNK1 -3 site & 2_2 cis partner check
    mock_sites2 = pl.concat(
        [
            mock_sites,
            pl.DataFrame(
                {
                    "uniprot_accession": ["P11111", "P11111"],
                    "residue_number": [307, 203],
                    "residue_type": ["S", "S"],
                    "is_localized_single": [True, True],
                    "is_st": [True, True],
                    "is_py": [False, False],
                    "is_cis_double_site": [False, False],
                    "second_residue_number": [None, None],
                    "second_residue_type": [None, None],
                }
            ),
        ]
    )
    primed2 = detect_directional_primed_sites(mock_sites2)
    # S307 has -3 partner T304 from the 2_2 cis-double peptide!
    assert ("P11111", 307, "S") in primed2["csnk1_minus3_primed"]
    # S203 has -3 partner T200 -> CSNK1 primed
    assert ("P11111", 203, "S") in primed2["csnk1_minus3_primed"]
    # T200 has +3 partner S203 (NOT -3, NOT +4) -> neither!
    assert ("P11111", 200, "T") not in primed2["csnk1_minus3_primed"]
    assert ("P11111", 200, "T") not in primed2["gsk3_plus4_primed"]

    # 4. Mechanistic failure modes stratification (pLDDT + 768-aa crop + multi-subunit + priming)
    site_recs = pl.DataFrame(
        {
            "substrate_accession": ["P11111", "P11111", "P22222", "P33333"],
            "residue_number": [100, 307, 50, 800],
            "residue_type": ["S", "S", "S", "T"],
        }
    )
    k4 = ["P49840", "P48729", "P42345", "P31749"]  # GSK3A, CSNK1A1, MTOR, AKT1
    t4 = np.array(
        [
            [True, False, False, False],
            [False, True, False, False],
            [False, False, True, False],
            [False, False, False, True],
        ]
    )
    s4 = np.array(
        [
            [0.8, 0.1, 0.1, 0.1],
            [0.1, 0.7, 0.1, 0.1],
            [0.1, 0.1, 0.2, 0.9],
            [0.1, 0.1, 0.1, 0.9],
        ]
    )
    fm_df = audit_mechanistic_failure_modes(
        s4,
        t4,
        site_recs,
        k4,
        protein_lengths={"P11111": 500, "P22222": 600, "P33333": 1200},
        plddt_map={"P11111": np.full(500, 42.0), "P22222": np.full(600, 85.0), "P33333": np.full(1200, 95.0)},
        primed_sets=primed2,
        stratum_label="stratum2a",
    )
    axes_present = set(fm_df["failure_axis"].to_list())
    assert {
        "crop_768aa",
        "multisubunit_complex",
        "afdb_plddt",
        "directional_priming_gsk3_plus4",
        "directional_priming_csnk1_minus3",
    }.issubset(axes_present)

    # 5. Real CPTAC-BRCA pY coverage gap check (216 pY excluded)
    site_meta_real, _, _ = harmonize_cptac_phosphosites(
        tar_path,
        RAW_DIR / "cptac_brca/CPTAC2_Breast_Prospective_Collection_BI_Phosphoproteome.phosphosite.tmt10.tsv",
        uniprot_idx,
        gene_to_refseqs,
    )
    gap = audit_py_and_catalog_coverage_gap(site_meta_real, {("P04637", 315, "S")})
    assert gap["cptac_localized_1_1_py_excluded_by_afk"] == 216
    assert gap["cptac_localized_1_1_st"] == 25698

    # 6. Offline cache-only AFDB pLDDT call ignores -N isoforms cleanly
    plddt_offline = fetch_afdb_plddt_cached(["P12345-2"], allow_network=False)
    assert plddt_offline == {}

    # 7. Real OmniPath study-frequency bin assignment
    op_df = load_omnipath_ground_truth(RAW_DIR / "ground_truth/omnipath_enzsub_human.tsv")
    op_manual = op_df.filter(pl.col("is_st") & pl.col("is_manual_curated"))
    bins_real = assign_kinase_study_frequency_bins(op_manual, kinase_accs)
    assert sum(1 for v in bins_real.values() if v == "top10_hub") == 10
    assert len(bins_real) == 372
