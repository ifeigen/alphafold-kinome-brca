"""Unit & real-data integration tests for Stage 5 Slice 0 (`src/io_harmonize.py`, `src/stream_afk.py`)."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import polars as pl
import pytest

from src import PROCESSED_DIR, RAW_DIR, SEED
from src.io_harmonize import (
    AFK_TO_CPTAC_ALIASES,
    REQUIRED_JOHNSON_UNIPROT_ASSERTIONS,
    build_johnson303_uniprot_map,
    deduplicate_cptac_uniprot_sites,
    harmonize_cptac_phosphosites,
    load_cptac_clinical,
    load_cptac_mrna_linear_fpkm,
    load_cptac_protein_abundance,
    load_gps6_expanded_exclusions,
    load_omnipath_ground_truth,
    load_signor4_and_phosphosignor_delta,
    load_sugiyama2019_exclusions,
    load_uniprot_fasta,
)
from src.stream_afk import (
    _verify_one_based_index,
    parse_afk_kinase_metadata,
    stream_afk_scores,
    stream_depmap_breast_matrix,
)


@pytest.fixture(scope="module")
def afk_meta() -> tuple[list[str], pl.DataFrame]:
    return parse_afk_kinase_metadata(RAW_DIR / "afk/afk_predicted_kinase_metadata.csv")


@pytest.fixture(scope="module")
def uniprot_idx():
    return load_uniprot_fasta(RAW_DIR / "uniprot/uniprot_human_reviewed_isoforms.fasta.gz")


@pytest.fixture(scope="module")
def johnson_map() -> pl.DataFrame:
    return build_johnson303_uniprot_map(
        moesm3_xlsx=RAW_DIR / "johnson2023/41586_2022_5575_MOESM3_ESM.xlsx",
        moesm4_xlsx=RAW_DIR / "johnson2023/41586_2022_5575_MOESM4_ESM.xlsx",
        afk_meta_csv=RAW_DIR / "afk/afk_predicted_kinase_metadata.csv",
        out_csv=PROCESSED_DIR / "johnson303_to_uniprot.csv",
    )


def test_seed_pinned() -> None:
    assert SEED == 20261213


def test_afk_metadata_and_smoke_streaming(afk_meta, tmp_path: Path) -> None:
    kinase_accs, meta_df = afk_meta
    assert len(kinase_accs) == 372
    assert meta_df.height == 372
    assert meta_df.filter(pl.col("kinase_group") == "TK").height == 0

    # Verify 0-based vs 1-based guard raises on mismatch
    _verify_one_based_index("A0A024RBG1_human_148", 149)
    with pytest.raises(AssertionError):
        _verify_one_based_index("A0A024RBG1_human_149", 149)

    smoke_csv = RAW_DIR / "afk/afk_phosphosite_kinase_prediction_score_smoke100.csv"
    out_pq = tmp_path / "afk_smoke_summary.parquet"
    out_npz = tmp_path / "afk_smoke_scores.npz"
    summary_df, mat, sel_df = stream_afk_scores(
        smoke_csv,
        kinase_accs,
        target_sites=None,
        out_summary_parquet=out_pq,
        out_matrix_npz=out_npz,
    )
    assert summary_df.height == 100
    assert sel_df.height == 100
    assert mat.shape == (100, 372)
    assert mat.dtype == np.float32
    assert float(mat.min()) >= 0.0 and float(mat.max()) <= 1.0
    assert out_pq.exists() and out_npz.exists()

    # Check union trust filter formula: ETD@10 >= 1.25 OR top1_score >= 0.25
    recomputed = (summary_df["etd_ge_125"] | summary_df["max_score_ge_025"]).to_list()
    assert summary_df["union_trust_pass"].to_list() == recomputed


def test_depmap_breast_streaming_fixture(tmp_path: Path) -> None:
    mock_csv = tmp_path / "mock_depmap.csv"
    mock_csv.write_text(
        ",AKT1 (207),ERBB2 (2064),CDK4 (1019)\n"
        "ACH-000001,-0.10,0.05,-0.80\n"
        "ACH-000017,-0.45,-1.92,NA\n"
        "ACH-000019,-0.30,0.02,\n",
        encoding="utf-8",
    )
    out_pq = tmp_path / "breast_only.parquet"
    df = stream_depmap_breast_matrix(mock_csv, ["ACH-000017", "ACH-000019"], out_parquet_path=out_pq)
    assert df.height == 2
    assert df["ModelID"].to_list() == ["ACH-000017", "ACH-000019"]
    assert df.schema["AKT1 (207)"] == pl.Float32
    assert df.schema["ERBB2 (2064)"] == pl.Float32
    assert df["CDK4 (1019)"].null_count() == 2
    assert np.isclose(df["ERBB2 (2064)"][0], -1.92, atol=1e-5)
    assert out_pq.exists()


def test_cptac_clinical_purity_and_multiplex_flags() -> None:
    clin = load_cptac_clinical(RAW_DIR / "cptac_brca/brca_cptac_2020.tar.gz")
    assert clin.height == 122
    assert clin["ESTIMATE_TUMORPURITY"].null_count() == 0
    med_purity = float(clin["ESTIMATE_TUMORPURITY"].median())
    assert 0.66 < med_purity < 0.67
    # Normalized ERBB2 status strictly lowercase negative/positive
    erbb2_vals = set(clin["ERBB2_PROTEOGENOMIC_STATUS_NORM"].to_list())
    assert erbb2_vals == {"negative", "positive"}
    assert clin.filter(pl.col("ERBB2_PROTEOGENOMIC_STATUS_NORM") == "positive").height == 15
    # Exact 7 multi-plex & 7 multi-channel technical replicates
    assert clin.filter(pl.col("is_multiplex_replicate")).height == 7
    assert clin.filter(pl.col("is_multichannel_replicate")).height == 7


def test_cptac_linear_fpkm_inversion_and_4_hgnc_aliases(afk_meta) -> None:
    _, meta_df = afk_meta
    tar_path = RAW_DIR / "cptac_brca/brca_cptac_2020.tar.gz"
    fpkm_lin, log2_p1, mrna_audit = load_cptac_mrna_linear_fpkm(tar_path, meta_df)
    prot_df, gene_to_refseqs, prot_audit = load_cptac_protein_abundance(tar_path, meta_df)

    # Strict Blocker 1 linear FPKM checks: zero NaNs, zero negative values
    assert not fpkm_lin.isna().any().any()
    assert float(fpkm_lin.to_numpy().min()) == 0.0
    assert float(log2_p1.to_numpy().min()) == 0.0

    # Verify exact 370/372 AFK kinases in mRNA (only MAP3K15 & TSSK2 absent) and 258/372 in protein
    present_mrna = mrna_audit.filter(pl.col("present_in_mrna")).height
    missing_mrna = sorted(mrna_audit.filter(~pl.col("present_in_mrna"))["afk_kinase_name"].to_list())
    assert present_mrna == 370
    assert missing_mrna == ["MAP3K15", "TSSK2"]
    assert prot_audit.filter(pl.col("present_in_protein")).height == 258
    assert len(gene_to_refseqs) > 5000 and prot_df.shape[1] == 122

    # Explicitly assert all 4 Blocker 1 HGNC aliases resolved cleanly
    mrna_by_k = {r["afk_kinase_name"]: r for r in mrna_audit.iter_rows(named=True)}
    for afk_sym, cptac_sym in AFK_TO_CPTAC_ALIASES.items():
        assert mrna_by_k[afk_sym]["cptac_mrna_symbol"] == cptac_sym
        assert mrna_by_k[afk_sym]["mapped_via_alias"] is True


def test_cptac_pdc000121_phosphosite_harmonization(afk_meta, uniprot_idx) -> None:
    kinase_accs, meta_df = afk_meta
    tar_path = RAW_DIR / "cptac_brca/brca_cptac_2020.tar.gz"
    pdc_tsv = RAW_DIR / "cptac_brca/CPTAC2_Breast_Prospective_Collection_BI_Phosphoproteome.phosphosite.tmt10.tsv"
    _, gene_to_refseqs, _ = load_cptac_protein_abundance(tar_path, meta_df)

    # Pull checksums from smoke slice to exercise MD5 verification path
    smoke_df, _, _ = stream_afk_scores(
        RAW_DIR / "afk/afk_phosphosite_kinase_prediction_score_smoke100.csv",
        kinase_accs,
        target_sites=set(),
    )
    afk_checksums = dict(
        zip(
            smoke_df["substrate_accession"].to_list(),
            smoke_df["substrate_sequence_checksum"].to_list(),
        )
    )

    site_meta, quant_df, attrition = harmonize_cptac_phosphosites(
        tar_path=tar_path,
        pdc_phospho_tsv=pdc_tsv,
        uniprot_index=uniprot_idx,
        gene_to_refseqs=gene_to_refseqs,
        afk_checksums=afk_checksums,
        allow_unisave_network=False,
    )
    assert attrition["total_cptac_phospho_rows"] == 38751
    assert attrition["localized_1_1_st"] == 25698
    assert attrition["localized_1_1_py"] == 216
    assert attrition["cis_double_2_2_total"] == 3150
    assert quant_df.shape == (38751, 122)

    # High UniProt AA-verified mapping rate (>94% of localized 1_1 S/T sites)
    mapped_1_1_st = site_meta.filter(
        pl.col("is_localized_single") & pl.col("is_st") & pl.col("uniprot_accession").is_not_null()
    ).height
    assert mapped_1_1_st / 25698 > 0.94

    # Verify PDC000121 RefSeq cross-verification & isoform rescue populated
    pdc_verified = site_meta.filter(pl.col("mapping_tier") == "exact_pdc_refseq_aa_verified").height
    iso_rescued = site_meta.filter(pl.col("mapping_tier") == "isoform_rescued").height
    assert pdc_verified == 7254
    assert iso_rescued > 2500


def test_johnson303_uniprot_map_collisions_and_gate_v1_notes(johnson_map: pl.DataFrame) -> None:
    assert johnson_map.height == 303
    assert johnson_map["uniprot_accession"].n_unique() == 303
    assert (PROCESSED_DIR / "johnson303_to_uniprot.csv").exists()

    by_name = {r["johnson_matrix_name"]: r for r in johnson_map.iter_rows(named=True)}
    for jname, (exp_unp, exp_afk_name, exp_in_afk) in REQUIRED_JOHNSON_UNIPROT_ASSERTIONS.items():
        assert by_name[jname]["uniprot_accession"] == exp_unp
        assert by_name[jname]["afk_kinase_name"] == exp_afk_name
        assert by_name[jname]["in_afk_372"] is exp_in_afk

    # Verify K_shared size (302 of 303, excluding FAM20C)
    assert johnson_map.filter(pl.col("in_k_shared")).height == 302


def test_omnipath_signor4_phosphosignor_and_leakage_tables(afk_meta, johnson_map, uniprot_idx) -> None:
    _, meta_df = afk_meta

    # 1. OmniPath
    op = load_omnipath_ground_truth(RAW_DIR / "ground_truth/omnipath_enzsub_human.tsv")
    op_st = op.filter(pl.col("is_st"))
    assert op_st.height == 33263
    nlp_only_n = op_st.filter(pl.col("is_nlp_only_protmapper")).height
    assert nlp_only_n > 4000  # ~4,574 NLP-only ProtMapper rows stripped in primary
    assert op_st.filter(pl.col("is_manual_curated")).height > 20000
    # Strict manually curated open-license subset (SIGNOR/HPRD/phosphoELM/DEPOD/KEA; excludes NLP/MIMP)
    assert op_st.filter(pl.col("is_open_license_only")).height == 13343

    # 2. SIGNOR 4.0 & PhosphoSIGNOR v1 delta
    s4_df, ps_df, delta = load_signor4_and_phosphosignor_delta(
        RAW_DIR / "ground_truth/signor4_human.tsv",
        RAW_DIR / "ground_truth/phosphosignor_v1_all.tsv",
    )
    assert delta["signor4_unique_st_tuples"] > 5000
    assert delta["phosphosignor_unique_st_tuples"] > 5000
    assert s4_df.height > 0 and ps_df.height > 0

    # 3. GPS 6.0 expanded aliases, `-family`, and mouse-ortholog entries
    gps6_df, gps_stats = load_gps6_expanded_exclusions(
        RAW_DIR / "leakage_control/gps6_pmc10320111_supp.zip",
        afk_meta_df=meta_df,
        johnson_map_df=johnson_map,
        uniprot_index=uniprot_idx,
    )
    assert gps_stats["raw_hm_st_rows"] == 22223
    assert gps_stats["mouse_st_rows"] == 3846
    assert gps_stats["family_rows_expanded"] > 500
    assert gps_stats["expanded_exclusion_rows"] > gps_stats["raw_hm_st_rows"]
    # Verify PKA-family expanded to PRKACA (P17612), PRKACB (P22694), PRKACG (P22612)
    pka_accs = set(
        gps6_df.filter(pl.col("gps6_kinase_raw") == "PKA-family")["kinase_accession"].drop_nulls().to_list()
    )
    assert {"P17612", "P22694", "P22612"}.issubset(pka_accs)
    # Verify legacy alias ATPK1 mapped to RPS6KB1 (P23443)
    atpk1_accs = set(
        gps6_df.filter(pl.col("gps6_kinase_raw") == "ATPK1")["kinase_accession"].drop_nulls().to_list()
    )
    assert "P23443" in atpk1_accs

    # 4. Sugiyama 2019 entry-name -> UniProt mapping (exact 91,925 S/T rows in TableS2)
    sug_df, sug_stats = load_sugiyama2019_exclusions(
        RAW_DIR / "leakage_control/sugiyama2019_MOESM3_ESM.xlsx",
        uniprot_index=uniprot_idx,
        afk_meta_df=meta_df,
        johnson_map_df=johnson_map,
    )
    assert sug_stats["raw_st_rows"] == 91925
    assert sug_stats["substrate_mapped_rows"] / sug_stats["raw_st_rows"] > 0.945
    assert sug_stats["kinase_mapped_rows"] / sug_stats["raw_st_rows"] > 0.95
    assert sug_df.height >= sug_stats["raw_st_rows"]
    # Gate V2 HB-3 regression: ZERO unmapped STK / STK-mutant rows in Sugiyama 2019 & <30 unmapped GPS 6.0
    unmapped_stk = sug_df.filter(
        pl.col("kinase_type").is_in(["STK", "STK mutant"]) & pl.col("kinase_accession").is_null()
    ).height
    assert unmapped_stk == 0, f"Expected 0 unmapped Sugiyama STK rows, got {unmapped_stk}"
    assert gps_stats["unmapped_kinase_rows"] < 30
    # Verify CK2 expanded to BOTH CSNK2A1 (P68400) and CSNK2A2 (P19784)
    ck2_accs = set(gps6_df.filter(pl.col("gps6_kinase_raw") == "CK2")["kinase_accession"].drop_nulls().to_list())
    assert {"P68400", "P19784"}.issubset(ck2_accs)


def test_hb7_uppercase_gene_normalization_and_w2_deduplication(afk_meta, uniprot_idx) -> None:
    """Gate V2 HB-7 & W-2: mRNA/protein gene symbols uppercased; duplicate UniProt coords collapsed."""
    _, meta_df = afk_meta
    tar_path = RAW_DIR / "cptac_brca/brca_cptac_2020.tar.gz"
    fpkm_lin, _, _ = load_cptac_mrna_linear_fpkm(tar_path, meta_df)
    prot_df, gene_to_refseqs, _ = load_cptac_protein_abundance(tar_path, meta_df)
    assert all(str(g) == str(g).upper() for g in fpkm_lin.index)
    assert all(str(g) == str(g).upper() for g in prot_df.index)
    assert all(str(g) == str(g).upper() for g in gene_to_refseqs.keys())

    site_meta, quant_df, _ = harmonize_cptac_phosphosites(
        tar_path,
        RAW_DIR / "cptac_brca/CPTAC2_Breast_Prospective_Collection_BI_Phosphoproteome.phosphosite.tmt10.tsv",
        uniprot_idx,
        gene_to_refseqs,
    )
    dedup_meta, dedup_quant, n_dropped = deduplicate_cptac_uniprot_sites(site_meta, quant_df)
    assert n_dropped >= 50
    st_dedup = dedup_meta.filter(
        pl.col("is_localized_single") & pl.col("is_st") & pl.col("uniprot_accession").is_not_null()
    )
    coords = list(zip(st_dedup["uniprot_accession"].to_list(), st_dedup["residue_number"].to_list(), st_dedup["residue_type"].to_list()))
    assert len(coords) == len(set(coords))
    assert dedup_quant.shape[0] == dedup_meta.height
