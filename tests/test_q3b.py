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
