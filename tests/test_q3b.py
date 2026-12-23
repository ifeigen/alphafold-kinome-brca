"""Unit & real-data integration tests for Stage 5 Slice 6 (`src/druggability_q3b.py`, `src/run_pipeline.py`)."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import polars as pl
import pytest

from src import PROCESSED_DIR, RAW_DIR
from src.druggability_q3b import (
    CLINICAL_POSITIVE_CONTROLS,
    assemble_q3b_druggability_tables,
    build_reference_controls_csv,
    compute_chembl_10x_kinome_selectivity,
    fetch_chembl_human_kinome_target_ids,
    fetch_chembl_molecule_kinome_offtargets,
    filter_potent_chembl_activities,
    load_broad_hub_secondary_metadata,
    prefilter_clean_molecule_ids,
    screen_compound_rdkit_and_route,
)
from src.run_pipeline import atomic_write_csv, atomic_write_json


def test_blocker9_left_censored_bioactivity_filter() -> None:
    """Blocker 9: keep exact '=' <= 1000 nM AND left-censored '<'/'<=' <= 1000 nM with pchembl=None."""
    raw = [
        # Exact potent '=' -> KEEP (is_left_censored=False)
        {"molecule_chembl_id": "CHEMBL1", "target_chembl_id": "CHEMBL4282", "standard_type": "IC50", "standard_units": "nM", "standard_value": "50", "standard_relation": "=", "pchembl_value": "7.30"},
        # Left-censored '<' with pchembl=None -> MUST KEEP & tag is_left_censored=True!
        {"molecule_chembl_id": "CHEMBL2", "target_chembl_id": "CHEMBL4282", "standard_type": "Ki", "standard_units": "nM", "standard_value": "100", "standard_relation": "<", "pchembl_value": None},
        # Left-censored '<=' at exact boundary 1000 nM -> KEEP & tag is_left_censored=True
        {"molecule_chembl_id": "CHEMBL3", "target_chembl_id": "CHEMBL4282", "standard_type": "Kd", "standard_units": "nM", "standard_value": "1000", "standard_relation": "<=", "pchembl_value": None},
        # Right-censored '>' -> DROP
        {"molecule_chembl_id": "CHEMBL4", "target_chembl_id": "CHEMBL4282", "standard_type": "IC50", "standard_units": "nM", "standard_value": "500", "standard_relation": ">", "pchembl_value": None},
        # Too weak > 1000 nM -> DROP
        {"molecule_chembl_id": "CHEMBL5", "target_chembl_id": "CHEMBL4282", "standard_type": "IC50", "standard_units": "nM", "standard_value": "1500", "standard_relation": "=", "pchembl_value": "5.82"},
        # Wrong units -> DROP
        {"molecule_chembl_id": "CHEMBL6", "target_chembl_id": "CHEMBL4282", "standard_type": "IC50", "standard_units": "uM", "standard_value": "0.5", "standard_relation": "=", "pchembl_value": "6.30"},
        # Wrong assay type EC50 -> DROP
        {"molecule_chembl_id": "CHEMBL7", "target_chembl_id": "CHEMBL4282", "standard_type": "EC50", "standard_units": "nM", "standard_value": "20", "standard_relation": "=", "pchembl_value": "7.70"},
    ]
    kept = filter_potent_chembl_activities(raw, max_nm=1000.0)
    by_id = {r["molecule_chembl_id"]: r for r in kept}
    assert set(by_id.keys()) == {"CHEMBL1", "CHEMBL2", "CHEMBL3"}
    assert by_id["CHEMBL1"]["is_left_censored"] is False
    assert abs(by_id["CHEMBL1"]["effective_pchembl"] - 7.30) < 1e-6
    assert by_id["CHEMBL2"]["is_left_censored"] is True
    assert abs(by_id["CHEMBL2"]["effective_pchembl"] - 7.0) < 1e-6
    assert by_id["CHEMBL3"]["is_left_censored"] is True
    assert abs(by_id["CHEMBL3"]["effective_pchembl"] - 6.0) < 1e-6

    # Gate V2 HB-5 #7: max_nm=10000 MUST retain exact '=' 2500 nM (pChEMBL=5.60) off-target records!
    off_raw = [
        {"molecule_chembl_id": "CHEMBL_OFF", "target_chembl_id": "CHEMBL999", "standard_type": "IC50", "standard_units": "nM", "standard_value": "2500", "standard_relation": "=", "pchembl_value": "5.60"},
    ]
    kept_10k = filter_potent_chembl_activities(off_raw, max_nm=10000.0)
    assert len(kept_10k) == 1 and kept_10k[0]["standard_value_nm"] == 2500.0


def test_rdkit_pains_nonorganic_topical_vet_exclusion_logging() -> None:
    """Blocker 9 deterministic pre-cleaning: PAINS, non-organic elements, topical-only, vet, invalid SMILES."""
    # 1. Clean oral kinase inhibitor (capivasertib HCl salt) -> PASS
    ok_capi, r_capi, d_capi = screen_compound_rdkit_and_route(
        {
            "pref_name": "CAPIVASERTIB",
            "canonical_smiles": "NC1(C(=O)N[C@@H](CCO)c2ccc(Cl)cc2)CCN(c2ncnc3[nH]ccc23)CC1.Cl",
            "oral": True,
            "topical": False,
            "parenteral": False,
            "inorganic_flag": 0,
        }
    )
    assert ok_capi is True and r_capi == []
    assert 400.0 < d_capi["mw"] < 460.0

    # 2. RDKit PAINS rhodanine -> EXCLUDED
    ok_pains, r_pains, _ = screen_compound_rdkit_and_route(
        {"pref_name": "RHODANINE_HIT", "canonical_smiles": "O=C1NC(=S)SC1=Cc1ccccc1"}
    )
    assert ok_pains is False and any(x.startswith("rdkit_pains_alert:") for x in r_pains)

    # 3. Heavy-metal / non-organic element (boronic acid & cisplatin) -> EXCLUDED
    ok_b, r_b, _ = screen_compound_rdkit_and_route(
        {"pref_name": "BORON_CMPD", "canonical_smiles": "OB(O)c1ccccc1"}
    )
    assert ok_b is False and any("non_organic_elements:B" in x for x in r_b)
    ok_pt, r_pt, _ = screen_compound_rdkit_and_route(
        {"pref_name": "CISPLATIN", "canonical_smiles": "N.N.Cl[Pt]Cl"}
    )
    assert ok_pt is False and any("non_organic_elements:" in x for x in r_pt)

    # 4. Non-systemic topical-only -> EXCLUDED
    ok_top, r_top, _ = screen_compound_rdkit_and_route(
        {"pref_name": "TOPICAL_ONLY", "canonical_smiles": "CC(=O)Oc1ccccc1C(=O)O", "topical": True, "oral": False, "parenteral": False}
    )
    assert ok_top is False and "non_systemic_topical_only" in r_top

    # 5. Veterinary / pesticide -> EXCLUDED
    ok_vet, r_vet, _ = screen_compound_rdkit_and_route(
        {"pref_name": "VET_DRUG", "canonical_smiles": "CC(=O)Oc1ccccc1C(=O)O", "broad_indication": "veterinary antiparasitic"}
    )
    assert ok_vet is False and "veterinary_or_agricultural" in r_vet

    # 6. Invalid SMILES -> EXCLUDED cleanly with zero stderr/warnings
    ok_inv, r_inv, _ = screen_compound_rdkit_and_route(
        {"pref_name": "BAD_SMILES", "canonical_smiles": "C1(invalid)"}
    )
    assert ok_inv is False and "invalid_smiles" in r_inv


def test_chembl_primary_assembly_10x_selectivity_and_control_quarantine() -> None:
    """Verify ChEMBL-primary max_phase, Broad left-join, 10x kinome selectivity, & control quarantine."""
    capi_smi = "NC1(C(=O)N[C@@H](CCO)c2ccc(Cl)cc2)CCN(c2ncnc3[nH]ccc23)CC1"
    clean_smi = "COc1ccc2ncnc(Nc3ccc(F)c(Cl)c3)c2c1"
    pains_smi = "O=C1NC(=S)SC1=Cc1ccccc1"

    acts = [
        # Capivasertib (clinical positive control) on AKT1 at 3 nM
        {"molecule_chembl_id": "CHEMBL2325741", "target_chembl_id": "CHEMBL4282", "standard_type": "IC50", "standard_relation": "=", "standard_value_nm": 3.0, "effective_pchembl": 8.52, "is_left_censored": False},
        # Selective candidate on AKT1 at 20 nM (off-target at 500 nM > 10x -> 0 off-targets within 10x!)
        {"molecule_chembl_id": "CHEMBL_SEL", "target_chembl_id": "CHEMBL4282", "standard_type": "Ki", "standard_relation": "<", "standard_value_nm": 20.0, "effective_pchembl": 7.70, "is_left_censored": True},
        # Promiscuous candidate on AKT1 at 50 nM + 3 off-targets <= 500 nM -> selectivity = 1/4 = 0.25
        {"molecule_chembl_id": "CHEMBL_PROM", "target_chembl_id": "CHEMBL4282", "standard_type": "IC50", "standard_relation": "=", "standard_value_nm": 50.0, "effective_pchembl": 7.30, "is_left_censored": False},
        # PAINS hit -> excluded & logged
        {"molecule_chembl_id": "CHEMBL_PAINS", "target_chembl_id": "CHEMBL4282", "standard_type": "IC50", "standard_relation": "=", "standard_value_nm": 100.0, "effective_pchembl": 7.0, "is_left_censored": False},
    ]
    kinome_pool = list(acts) + [
        {"molecule_chembl_id": "CHEMBL_SEL", "target_chembl_id": "CHEMBL_OFF1", "standard_value_nm": 500.0},  # > 10x (200 nM)
        {"molecule_chembl_id": "CHEMBL_PROM", "target_chembl_id": "CHEMBL_OFF1", "standard_value_nm": 100.0},
        {"molecule_chembl_id": "CHEMBL_PROM", "target_chembl_id": "CHEMBL_OFF2", "standard_value_nm": 250.0},
        {"molecule_chembl_id": "CHEMBL_PROM", "target_chembl_id": "CHEMBL_OFF3", "standard_value_nm": 500.0},
    ]
    mols = {
        "CHEMBL2325741": {"molecule_chembl_id": "CHEMBL2325741", "pref_name": "CAPIVASERTIB", "max_phase": 4.0, "first_approval": 2023, "oral": True, "topical": False, "parenteral": False, "inorganic_flag": 0, "canonical_smiles": capi_smi, "standard_inchi_key": "JDUBGYFRJFOXQC-KRWDZBQOSA-N"},
        "CHEMBL_SEL": {"molecule_chembl_id": "CHEMBL_SEL", "pref_name": "SELECTIVE_LEAD", "max_phase": 2.0, "first_approval": None, "oral": True, "topical": False, "parenteral": False, "inorganic_flag": 0, "canonical_smiles": clean_smi, "standard_inchi_key": "AAAAAAAAAAAAAA-BBBBBBBBBB-N"},
        "CHEMBL_PROM": {"molecule_chembl_id": "CHEMBL_PROM", "pref_name": "PROMISCUOUS_HIT", "max_phase": 1.0, "first_approval": None, "oral": True, "topical": False, "parenteral": False, "inorganic_flag": 0, "canonical_smiles": clean_smi, "standard_inchi_key": "CCCCCCCCCCCCCC-DDDDDDDDDD-N"},
        "CHEMBL_PAINS": {"molecule_chembl_id": "CHEMBL_PAINS", "pref_name": "PAINS_CMPD", "max_phase": 0.0, "first_approval": None, "oral": False, "topical": False, "parenteral": False, "inorganic_flag": 0, "canonical_smiles": pains_smi, "standard_inchi_key": "EEEEEEEEEEEEEE-FFFFFFFFFF-N"},
    }
    broad_lookups = load_broad_hub_secondary_metadata(
        RAW_DIR / "broad_hub/repurposing_drugs_20200324.txt",
        RAW_DIR / "broad_hub/repurposing_samples_20200324.txt",
    )
    out = assemble_q3b_druggability_tables(
        activities=acts,
        molecules_by_id=mols,
        broad_lookups=broad_lookups,
        target_to_kinase_name={"CHEMBL4282": "AKT1"},
        all_kinome_activities=kinome_pool,
    )
    # Capivasertib quarantined strictly into reference_controls with ChEMBL max_phase=4.0 & first_approval=2023!
    assert out["reference_controls"]["pref_name"].to_list() == ["CAPIVASERTIB"]
    assert float(out["reference_controls"]["chembl_max_phase"][0]) == 4.0
    assert int(out["reference_controls"]["chembl_first_approval"][0]) == 2023

    # Candidate table has SELECTIVE_LEAD (left-censored, ratio=1.0) & PROMISCUOUS_HIT (ratio=0.25)
    cands = {r["molecule_chembl_id"]: r for r in out["candidate_compounds"].iter_rows(named=True)}
    assert set(cands.keys()) == {"CHEMBL_SEL", "CHEMBL_PROM"}
    assert cands["CHEMBL_SEL"]["is_left_censored"] is True
    assert cands["CHEMBL_SEL"]["n_offtarget_kinases_within_10x"] == 0
    assert cands["CHEMBL_SEL"]["selectivity_ratio_10x"] == 1.0
    assert cands["CHEMBL_PROM"]["n_offtarget_kinases_within_10x"] == 3
    assert abs(cands["CHEMBL_PROM"]["selectivity_ratio_10x"] - 0.25) < 1e-12

    # PAINS compound logged in excluded_compounds_log
    assert out["excluded_compounds_log"]["molecule_chembl_id"].to_list() == ["CHEMBL_PAINS"]


def test_live_reference_controls_csv_and_atomic_writers(tmp_path: Path) -> None:
    """Verify all 6 breast cancer clinical positive controls pinned via ChEMBL-primary + Broad left-join."""
    ref_df = build_reference_controls_csv(
        RAW_DIR / "broad_hub/repurposing_drugs_20200324.txt",
        RAW_DIR / "broad_hub/repurposing_samples_20200324.txt",
        out_csv=PROCESSED_DIR / "reference_controls.csv",
        allow_network=True,
    )
    assert ref_df.height == len(CLINICAL_POSITIVE_CONTROLS)
    assert (PROCESSED_DIR / "reference_controls.csv").exists()
    by_ctrl = {r["control_name"]: r for r in ref_df.iter_rows(named=True)}
    # Post-2020 drugs capivasertib & tucatinib MUST have ChEMBL max_phase == 4.0 (never dropped by Broad 2020!)
    for approved_drug in ("lapatinib", "tucatinib", "capivasertib", "palbociclib", "alpelisib", "inavolisib"):
        assert by_ctrl[approved_drug]["molecule_chembl_id"] is not None
        assert float(by_ctrl[approved_drug]["chembl_max_phase"]) == 4.0
        # Gate V2 W-9: NO literal "NaN" strings in Broad Hub metadata columns!
        assert by_ctrl[approved_drug]["broad_indication"] != "NaN"
        assert "withdrawn_flag" in by_ctrl[approved_drug]

    # Atomic fsync writers leave zero .tmp files
    jpath = tmp_path / "test_repro.json"
    cpath = tmp_path / "test_out.csv"
    atomic_write_json(jpath, {"seed": 20261213, "ok": True})
    atomic_write_csv(cpath, pl.DataFrame({"a": [1, 2], "b": ["x", "y"]}))
    assert jpath.exists() and not jpath.with_suffix(".json.tmp").exists()
    assert cpath.exists() and not cpath.with_suffix(".csv.tmp").exists()
    assert json.loads(jpath.read_text(encoding="utf-8"))["seed"] == 20261213


def test_hb5a_wnew1_unaudited_not_stamped_selective_and_staurosporine_promiscuous() -> None:
    """
    Gate V2 HB-5A & W-NEW-1 regression test:
      1. Unqueried molecules MUST be stamped `selectivity_audited=False`, `n_offtarget=None`,
         `selectivity_ratio_10x=None`, `selectivity_tier='not_audited'`, and sorted strictly
         BELOW audited molecules (never falsely ranked #1 as `selective_0_offtargets`!).
      2. Exact cached human `SINGLE PROTEIN` kinome target IDs include RTKs (`EGFR`, `KDR`,
         `MET`, `KIT`, `ERBB2`, `AKT1`) and exclude lipid kinase `PIK3CA` (`CHEMBL4005`).
      3. Pan-kinase inhibitor `STAUROSPORINE` (`CHEMBL388978`) audited against exact human
         single-protein kinome targets is classified `'promiscuous_gt_5_offtargets'` with >100 off-targets!
    """
    clean_smi = "COc1ccc2ncnc(Nc3ccc(F)c(Cl)c3)c2c1"
    acts = [
        {"molecule_chembl_id": "CHEMBL_AUD", "target_chembl_id": "CHEMBL4282", "standard_type": "IC50", "standard_relation": "=", "standard_value_nm": 20.0, "effective_pchembl": 7.70, "is_left_censored": False},
        {"molecule_chembl_id": "CHEMBL_UNAUD", "target_chembl_id": "CHEMBL4282", "standard_type": "IC50", "standard_relation": "=", "standard_value_nm": 5.0, "effective_pchembl": 8.30, "is_left_censored": False},
    ]
    mols = {
        "CHEMBL_AUD": {"molecule_chembl_id": "CHEMBL_AUD", "pref_name": "AUDITED_PHASE1", "max_phase": 1.0, "first_approval": None, "oral": True, "topical": False, "parenteral": False, "inorganic_flag": 0, "canonical_smiles": clean_smi, "standard_inchi_key": "AAAAAAAAAAAAAA-BBBBBBBBBB-N"},
        "CHEMBL_UNAUD": {"molecule_chembl_id": "CHEMBL_UNAUD", "pref_name": "UNAUDITED_PHASE3", "max_phase": 3.0, "first_approval": None, "oral": True, "topical": False, "parenteral": False, "inorganic_flag": 0, "canonical_smiles": clean_smi, "standard_inchi_key": "CCCCCCCCCCCCCC-DDDDDDDDDD-N"},
    }
    kinome_pool = list(acts) + [
        {"molecule_chembl_id": "CHEMBL_AUD", "target_chembl_id": "CHEMBL_OFF1", "standard_value_nm": 50.0},
    ]
    out = assemble_q3b_druggability_tables(
        activities=acts,
        molecules_by_id=mols,
        broad_lookups=({}, {}, {}),
        target_to_kinase_name={"CHEMBL4282": "AKT1"},
        all_kinome_activities=kinome_pool,
        audited_molecule_ids={"CHEMBL_AUD"},
    )
    cand = out["candidate_compounds"]
    # Audited molecule MUST rank strictly ABOVE unaudited molecule despite lower max_phase!
    assert cand["molecule_chembl_id"].to_list() == ["CHEMBL_AUD", "CHEMBL_UNAUD"]
    rows = cand.to_dicts()
    assert rows[0]["selectivity_audited"] is True
    assert rows[0]["n_offtarget_kinases_within_10x"] == 1
    assert rows[0]["selectivity_tier"] == "moderate_1_to_5_offtargets"
    assert rows[1]["selectivity_audited"] is False
    assert rows[1]["n_offtarget_kinases_within_10x"] is None
    assert rows[1]["selectivity_ratio_10x"] is None
    assert rows[1]["selectivity_tier"] == "not_audited"

    # Prefilter helper orders clean molecules by ascending nM potency
    clean_ord, _ = prefilter_clean_molecule_ids(acts, mols, ({}, {}, {}))
    assert clean_ord == ["CHEMBL_UNAUD", "CHEMBL_AUD"]

    # W-NEW-1 exact human SINGLE PROTEIN kinome target cache + STAUROSPORINE verification
    ktids = fetch_chembl_human_kinome_target_ids(allow_network=False)
    assert len(ktids) >= 400
    for expected_tid in ("CHEMBL203", "CHEMBL279", "CHEMBL3717", "CHEMBL1936", "CHEMBL1824", "CHEMBL4282"):
        assert expected_tid in ktids
    assert "CHEMBL4005" not in ktids  # PIK3CA lipid kinase excluded

    stauro_acts = fetch_chembl_molecule_kinome_offtargets(
        ["CHEMBL388978"], max_nm=10000.0, kinome_target_ids=ktids, allow_network=False
    )
    sel_stauro = compute_chembl_10x_kinome_selectivity("CHEMBL388978", "CHEMBL4282", 5.0, stauro_acts)
    assert sel_stauro["n_offtarget_kinases_within_10x"] > 100
    assert sel_stauro["selectivity_tier"] == "promiscuous_gt_5_offtargets"


def test_hb_v3_1_brenk_curcumin_and_clinical_caveat_demotion() -> None:
    """
    Gate V3 HB-V3-1 regression test:
      1. RDKit `FilterCatalog.BRENK` catches CURCUMIN (`beta-keto/anhydride` + `Michael_acceptor_1`).
      2. Provenance fields (`assay_type`, `assay_chembl_id`, `document_chembl_id`, `n_distinct_docs`,
         `is_unknown_origin_assay`, `brenk_alerts`, `clinical_caveat_flag`) are persisted.
      3. Direct binding (`assay_type == 'B'`) is preferred over functional (`'F'`) for the same pair.
      4. Single-doc / unknown-origin / functional-only / BRENK-reactive / non-kinase-MOA outliers
         (`OLAPARIB`, `EBASTINE`, `DEXAMETHASONE`, `CURCUMIN`) are flagged and demoted strictly
         BELOW verified direct kinase inhibitors (`TRILACICLIB`, `DALPICICLIB`).
    """
    # 1. BRENK catches CURCUMIN (diketo ChEMBL canonical SMILES -> beta-keto/anhydride + Michael_acceptor_1)
    curc_diketo = "COc1cc(/C=C/C(=O)CC(=O)/C=C/c2ccc(O)c(OC)c2)ccc1O"
    ok_c, reasons_c, desc_c = screen_compound_rdkit_and_route(
        {"pref_name": "CURCUMIN", "canonical_smiles": curc_diketo}
    )
    assert ok_c is True and reasons_c == []  # Passes PAINS, caught by BRENK!
    assert desc_c["brenk_alerts"] is not None
    assert "beta-keto/anhydride" in desc_c["brenk_alerts"]
    assert "Michael_acceptor_1" in desc_c["brenk_alerts"]

    clean_smi = "COc1ccc2ncnc(Nc3ccc(F)c(Cl)c3)c2c1"
    raw_acts = [
        # Outlier 1: OLAPARIB -> CDK6 (single-doc, PARP inhibitor non-kinase MOA, 2.3 nM)
        {"molecule_chembl_id": "CHEMBL521686", "target_chembl_id": "CHEMBL2508", "standard_type": "IC50", "standard_units": "nM", "standard_value": "2.3", "standard_relation": "=", "pchembl_value": "8.64", "assay_type": "B", "assay_chembl_id": "CHEMBL_A1", "document_chembl_id": "CHEMBL_DOC1", "assay_description": "Inhibition of CDK6"},
        # Outlier 2: EBASTINE -> PRKAA2 (single-doc, 'unknown origin', histamine antagonist, 26 nM)
        {"molecule_chembl_id": "CHEMBL305660", "target_chembl_id": "CHEMBL2116", "standard_type": "Ki", "standard_units": "nM", "standard_value": "26.0", "standard_relation": "=", "pchembl_value": "7.59", "assay_type": "B", "assay_chembl_id": "CHEMBL_A2", "document_chembl_id": "CHEMBL_DOC2", "assay_description": "Binding affinity to AMPK (unknown origin) assessed as Ki"},
        # Outlier 3: DEXAMETHASONE -> IKBKB (functional 'F' assay only, glucocorticoid agonist, 0.5 nM)
        {"molecule_chembl_id": "CHEMBL384467", "target_chembl_id": "CHEMBL1991", "standard_type": "IC50", "standard_units": "nM", "standard_value": "0.5", "standard_relation": "=", "pchembl_value": "9.30", "assay_type": "F", "assay_chembl_id": "CHEMBL_A3", "document_chembl_id": "CHEMBL_DOC3", "assay_description": "Inhibition of IKKbeta signaling in cells"},
        # Outlier 4: CURCUMIN -> DYRK2 (BRENK reactive + non-kinase MOA, 2.5 nM)
        {"molecule_chembl_id": "CHEMBL140", "target_chembl_id": "CHEMBL4523", "standard_type": "IC50", "standard_units": "nM", "standard_value": "2.5", "standard_relation": "=", "pchembl_value": "8.60", "assay_type": "B", "assay_chembl_id": "CHEMBL_A4", "document_chembl_id": "CHEMBL_DOC4", "assay_description": "Inhibition of DYRK2"},
        # Verified 1: TRILACICLIB -> CDK6 (2 binding docs + 1 lower-nM 'F' assay -> MUST pick 'B' 5.0 nM!)
        {"molecule_chembl_id": "CHEMBL3894860", "target_chembl_id": "CHEMBL2508", "standard_type": "IC50", "standard_units": "nM", "standard_value": "1.0", "standard_relation": "=", "pchembl_value": "9.00", "assay_type": "F", "assay_chembl_id": "CHEMBL_A5F", "document_chembl_id": "CHEMBL_DOC5", "assay_description": "Cellular CDK6 functional assay"},
        {"molecule_chembl_id": "CHEMBL3894860", "target_chembl_id": "CHEMBL2508", "standard_type": "IC50", "standard_units": "nM", "standard_value": "5.0", "standard_relation": "=", "pchembl_value": "8.30", "assay_type": "B", "assay_chembl_id": "CHEMBL_A5B1", "document_chembl_id": "CHEMBL_DOC6", "assay_description": "Biochemical CDK6 inhibition"},
        {"molecule_chembl_id": "CHEMBL3894860", "target_chembl_id": "CHEMBL2508", "standard_type": "Ki", "standard_units": "nM", "standard_value": "8.0", "standard_relation": "=", "pchembl_value": "8.10", "assay_type": "B", "assay_chembl_id": "CHEMBL_A5B2", "document_chembl_id": "CHEMBL_DOC7", "assay_description": "Biochemical CDK6 Ki"},
        # Verified 2: DALPICICLIB -> CDK6 (Phase 3, Broad unannotated but -ciclib INN stem, 'B' binding assay)
        {"molecule_chembl_id": "CHEMBL4594292", "target_chembl_id": "CHEMBL2508", "standard_type": "IC50", "standard_units": "nM", "standard_value": "10.0", "standard_relation": "=", "pchembl_value": "8.00", "assay_type": "B", "assay_chembl_id": "CHEMBL_A6", "document_chembl_id": "CHEMBL_DOC8", "assay_description": "Inhibition of human CDK6"},
    ]
    cleaned = filter_potent_chembl_activities(raw_acts, max_nm=1000.0)
    mols = {
        "CHEMBL521686": {"molecule_chembl_id": "CHEMBL521686", "pref_name": "OLAPARIB", "max_phase": 4.0, "first_approval": 2014, "oral": True, "canonical_smiles": clean_smi, "standard_inchi_key": "FDLYAMZZIXQJXN-UHFFFAOYSA-N"},
        "CHEMBL305660": {"molecule_chembl_id": "CHEMBL305660", "pref_name": "EBASTINE", "max_phase": 4.0, "first_approval": 1990, "oral": True, "canonical_smiles": clean_smi, "standard_inchi_key": "MJJALKDDGIKVBE-UHFFFAOYSA-N"},
        "CHEMBL384467": {"molecule_chembl_id": "CHEMBL384467", "pref_name": "DEXAMETHASONE", "max_phase": 4.0, "first_approval": 1958, "oral": True, "canonical_smiles": clean_smi, "standard_inchi_key": "UREBDLICKHMUKA-CXSFZGCWSA-N"},
        "CHEMBL140": {"molecule_chembl_id": "CHEMBL140", "pref_name": "CURCUMIN", "max_phase": 3.0, "first_approval": None, "oral": True, "canonical_smiles": curc_diketo, "standard_inchi_key": "VFLDPWHFBUODDF-FCXRPNKRSA-N"},
        "CHEMBL3894860": {"molecule_chembl_id": "CHEMBL3894860", "pref_name": "TRILACICLIB", "max_phase": 4.0, "first_approval": 2021, "parenteral": True, "canonical_smiles": clean_smi, "standard_inchi_key": "PDGKZUKYLYXQOK-UHFFFAOYSA-N"},
        "CHEMBL4594292": {"molecule_chembl_id": "CHEMBL4594292", "pref_name": "DALPICICLIB", "max_phase": 3.0, "first_approval": None, "oral": True, "canonical_smiles": clean_smi, "standard_inchi_key": "ZZZZZZZZZZZZZZ-YYYYYYYYYY-N"},
    }
    broad_by_name = {
        "olaparib": {"broad_pert_iname": "olaparib", "broad_moa": "PARP inhibitor"},
        "ebastine": {"broad_pert_iname": "ebastine", "broad_moa": "histamine receptor antagonist"},
        "dexamethasone": {"broad_pert_iname": "dexamethasone", "broad_moa": "glucocorticoid receptor agonist"},
        "curcumin": {"broad_pert_iname": "curcumin", "broad_moa": "cyclooxygenase inhibitor|NFkB pathway inhibitor"},
        "trilaciclib": {"broad_pert_iname": "trilaciclib", "broad_moa": "CDK inhibitor"},
    }
    out = assemble_q3b_druggability_tables(
        activities=cleaned,
        molecules_by_id=mols,
        broad_lookups=({}, {}, broad_by_name),
        target_to_kinase_name={"CHEMBL2508": "CDK6", "CHEMBL2116": "PRKAA2", "CHEMBL1991": "IKBKB", "CHEMBL4523": "DYRK2"},
        all_kinome_activities=cleaned,
        audited_molecule_ids=set(mols.keys()),
    )
    cand = out["candidate_compounds"]
    names_ordered = cand["pref_name"].to_list()
    # Verified direct kinase inhibitors MUST occupy Ranks #1 and #2 strictly ABOVE all 4 outliers!
    assert names_ordered[:2] == ["TRILACICLIB", "DALPICICLIB"]
    assert set(names_ordered[2:]) == {"OLAPARIB", "EBASTINE", "DEXAMETHASONE", "CURCUMIN"}

    by_name = {r["pref_name"]: r for r in cand.iter_rows(named=True)}
    # TRILACICLIB prefers direct 'B' binding assay (5.0 nM, CHEMBL_A5B1) over 1.0 nM functional 'F' assay!
    assert by_name["TRILACICLIB"]["assay_type"] == "B"
    assert by_name["TRILACICLIB"]["best_potency_nm"] == 5.0
    assert by_name["TRILACICLIB"]["n_distinct_docs"] == 3
    assert by_name["TRILACICLIB"]["n_distinct_binding_docs"] == 2
    assert by_name["TRILACICLIB"]["is_demoted_caveat"] is False
    assert by_name["DALPICICLIB"]["moa_class"] == "kinase_inn_stem"
    assert by_name["DALPICICLIB"]["is_demoted_caveat"] is False

    # Outliers carry exact provenance flags and is_demoted_caveat=True
    assert by_name["OLAPARIB"]["is_demoted_caveat"] is True
    assert "non_kinase_broad_moa" in by_name["OLAPARIB"]["clinical_caveat_flag"]
    assert "single_doc_evidence" in by_name["OLAPARIB"]["clinical_caveat_flag"]
    assert by_name["EBASTINE"]["is_unknown_origin_assay"] is True
    assert "unknown_origin_assay" in by_name["EBASTINE"]["clinical_caveat_flag"]
    assert by_name["DEXAMETHASONE"]["assay_type"] == "F"
    assert "non_binding_assay_only" in by_name["DEXAMETHASONE"]["clinical_caveat_flag"]
    assert "beta-keto/anhydride" in by_name["CURCUMIN"]["brenk_alerts"]
    assert "brenk_alert" in by_name["CURCUMIN"]["clinical_caveat_flag"]
    assert by_name["CURCUMIN"]["is_demoted_caveat"] is True


def test_v101_bao_format_intact_cell_pd_demotion() -> None:
    """
    v1.0.1 regression test (post-release clinical review):
      1. Intact-cell indirect PD assays coded `assay_type == 'B'` + `bao_format == 'BAO_0000219'`
         (e.g., LUNRESERTIB pCDK1 In-cell Western in HCC1569) MUST be flagged `intact_cell_pd_assay`
         and demoted (`is_demoted_caveat=True`) even with a `-sertib` INN stem.
      2. When a pair has BOTH a cell-free `BAO_0000357` binding assay (`unknown origin`) and a
         `BAO_0000219` intact-cell Western blot (e.g., SIMUROSERTIB on CDC7), the cell-free
         binding assay (`0.424 nM`) MUST win over the cellular PD blot (`17.0 nM`).
      3. Recombinant expression-host `BAO_0000219` assays (`Sf9` / baculovirus) and live-cell
         direct NanoBRET target-engagement assays MUST remain verified.
    """
    clean_smi = "COc1ccc2ncnc(Nc3ccc(F)c(Cl)c3)c2c1"
    meta = {
        "A_LUN": {"bao_format": "BAO_0000219", "assay_cell_type": "HCC1569", "description": "Inhibition of CDK1 phosphorylation in human HCC1569 cells incubated for 6 hrs by In-cell Western assay"},
        "A_SIM_CELL": {"bao_format": "BAO_0000219", "assay_cell_type": "HeLa", "description": "Inhibition of CDC7 in human HeLa cells assessed as inhibition of MCM2 phosphorylation at Ser40 residue in human HeLa cells after 7 hrs by Western blot analysis"},
        "A_SIM_FREE": {"bao_format": "BAO_0000357", "assay_cell_type": None, "description": "Binding affinity to CDC7 (unknown origin) assessed as equilibrium dissociation constant"},
        "A_DIN_SF9": {"bao_format": "BAO_0000219", "assay_cell_type": "Sf9", "description": "Inhibition of CDK1 (unknown origin) expressed in Sf9 insect cells using biotinylated peptide"},
        "A_NBRET": {"bao_format": "BAO_0000219", "assay_cell_type": "HEK293", "description": "Inhibition of human CK1delta transfected in HEK293 cells using NanoBRET NanoGlo substrate"},
    }
    raw_acts = [
        {"molecule_chembl_id": "M_LUN", "target_chembl_id": "T_CDK1", "standard_type": "IC50", "standard_units": "nM", "standard_value": "23.0", "standard_relation": "=", "pchembl_value": "7.64", "assay_type": "B", "assay_chembl_id": "A_LUN", "document_chembl_id": "D1", "assay_description": meta["A_LUN"]["description"]},
        {"molecule_chembl_id": "M_SIM", "target_chembl_id": "T_CDC7", "standard_type": "IC50", "standard_units": "nM", "standard_value": "17.0", "standard_relation": "=", "pchembl_value": "7.77", "assay_type": "B", "assay_chembl_id": "A_SIM_CELL", "document_chembl_id": "D2", "assay_description": meta["A_SIM_CELL"]["description"]},
        {"molecule_chembl_id": "M_SIM", "target_chembl_id": "T_CDC7", "standard_type": "Kd", "standard_units": "nM", "standard_value": "0.424", "standard_relation": "=", "pchembl_value": "9.37", "assay_type": "B", "assay_chembl_id": "A_SIM_FREE", "document_chembl_id": "D2", "assay_description": meta["A_SIM_FREE"]["description"]},
        {"molecule_chembl_id": "M_DIN", "target_chembl_id": "T_CDK1", "standard_type": "IC50", "standard_units": "nM", "standard_value": "1.0", "standard_relation": "=", "pchembl_value": "9.00", "assay_type": "B", "assay_chembl_id": "A_DIN_SF9", "document_chembl_id": "D3", "assay_description": meta["A_DIN_SF9"]["description"]},
        {"molecule_chembl_id": "M_DIN", "target_chembl_id": "T_CDK1", "standard_type": "IC50", "standard_units": "nM", "standard_value": "2.0", "standard_relation": "=", "pchembl_value": "8.70", "assay_type": "B", "assay_chembl_id": "A_DIN_SF9", "document_chembl_id": "D4", "assay_description": meta["A_DIN_SF9"]["description"]},
        {"molecule_chembl_id": "M_NB", "target_chembl_id": "T_CSNK1D", "standard_type": "IC50", "standard_units": "nM", "standard_value": "66.0", "standard_relation": "=", "pchembl_value": "7.18", "assay_type": "B", "assay_chembl_id": "A_NBRET", "document_chembl_id": "D5", "assay_description": meta["A_NBRET"]["description"]},
        {"molecule_chembl_id": "M_NB", "target_chembl_id": "T_CSNK1D", "standard_type": "IC50", "standard_units": "nM", "standard_value": "70.0", "standard_relation": "=", "pchembl_value": "7.15", "assay_type": "B", "assay_chembl_id": "A_NBRET", "document_chembl_id": "D6", "assay_description": meta["A_NBRET"]["description"]},
    ]
    cleaned = filter_potent_chembl_activities(raw_acts, max_nm=1000.0, assay_meta_by_id=meta)
    mols = {
        "M_LUN": {"molecule_chembl_id": "M_LUN", "pref_name": "LUNRESERTIB", "max_phase": 2.0, "oral": True, "canonical_smiles": clean_smi, "standard_inchi_key": "AAA11111111111-BBBBBBBBBB-N"},
        "M_SIM": {"molecule_chembl_id": "M_SIM", "pref_name": "SIMUROSERTIB", "max_phase": 2.0, "oral": True, "canonical_smiles": clean_smi, "standard_inchi_key": "CCC11111111111-DDDDDDDDDD-N"},
        "M_DIN": {"molecule_chembl_id": "M_DIN", "pref_name": "DINACICLIB", "max_phase": 3.0, "parenteral": True, "canonical_smiles": clean_smi, "standard_inchi_key": "EEE11111111111-FFFFFFFFFF-N"},
        "M_NB": {"molecule_chembl_id": "M_NB", "pref_name": "NBRET_PROBE", "max_phase": 0.0, "oral": True, "canonical_smiles": clean_smi, "standard_inchi_key": "GGG11111111111-HHHHHHHHHH-N"},
    }
    broad_by_name = {
        "simurosertib": {"broad_pert_iname": "simurosertib", "broad_moa": "kinase inhibitor"},
        "dinaciclib": {"broad_pert_iname": "dinaciclib", "broad_moa": "CDK inhibitor"},
        "nbret_probe": {"broad_pert_iname": "nbret_probe", "broad_moa": "kinase inhibitor"},
    }
    out = assemble_q3b_druggability_tables(
        activities=cleaned,
        molecules_by_id=mols,
        broad_lookups=({}, {}, broad_by_name),
        target_to_kinase_name={"T_CDK1": "CDK1", "T_CDC7": "CDC7", "T_CSNK1D": "CSNK1D"},
        all_kinome_activities=cleaned,
        audited_molecule_ids=set(mols.keys()),
        assay_meta_by_id=meta,
    )
    by_name = {r["pref_name"]: r for r in out["candidate_compounds"].iter_rows(named=True)}
    assert by_name["LUNRESERTIB"]["is_intact_cell_pd_assay"] is True
    assert by_name["LUNRESERTIB"]["is_demoted_caveat"] is True
    assert "intact_cell_pd_assay" in by_name["LUNRESERTIB"]["clinical_caveat_flag"]
    assert by_name["SIMUROSERTIB"]["assay_chembl_id"] == "A_SIM_FREE"
    assert by_name["SIMUROSERTIB"]["best_potency_nm"] == 0.424
    assert by_name["SIMUROSERTIB"]["bao_format"] == "BAO_0000357"
    assert by_name["SIMUROSERTIB"]["is_demoted_caveat"] is False
    assert by_name["DINACICLIB"]["is_demoted_caveat"] is False
    assert by_name["NBRET_PROBE"]["is_demoted_caveat"] is False
