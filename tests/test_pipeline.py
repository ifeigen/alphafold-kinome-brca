"""Gate V2 HB-5B/5C/5E/5G & W-NEW-2/3/5/6 end-to-end orchestrator regression tests."""

from __future__ import annotations

import json
from pathlib import Path

import polars as pl

from src import RAW_DIR
from src.io_harmonize import GPS6_LEGACY_KINASE_ALIASES
from src.run_pipeline import run_pipeline, select_surviving_q3b_kinases
from src.stream_afk import parse_afk_kinase_metadata


def test_wnew6_gps6_hh498_maps_to_tnni3k() -> None:
    """Gate V2 W-NEW-6: legacy alias HH498 maps cleanly to TNNI3K (Q59H18)."""
    assert GPS6_LEGACY_KINASE_ALIASES["HH498"] == ("Q59H18",)


def test_hb5g_select_surviving_q3b_kinases_grk2_alias_and_model0_exclusion() -> None:
    """
    Gate V2 HB-5G regression test:
      - Reverse-maps `AFK_TO_DEPMAP_ALIASES` (`GRK2 -> ADRBK1 -> P25098`, `RPS6KL1 -> RSKR -> Q9Y6S9`).
      - Strictly EXCLUDES `Model0_unadjusted`-only false positives (`CDK1`).
      - Prioritizes `Q2b` FDR hits, then `Q3a` adjusted `fdr_perm_fl < 0.05`, then nominal `p_perm_fl < 0.05`.
    """
    _, afk_meta_df = parse_afk_kinase_metadata(RAW_DIR / "afk/afk_predicted_kinase_metadata.csv")
    ksea_empty = pl.DataFrame(
        schema={
            "kinase_accession": pl.Utf8,
            "tau": pl.Float64,
            "is_eligible": pl.Boolean,
            "ksea_z": pl.Float64,
            "sig_both_fdr_005": pl.Boolean,
        }
    )
    q3a_synth = pl.DataFrame(
        {
            "gene_symbol": ["CDK1", "GRK2", "RPS6KL1", "AKT1", "ERBB2"],
            "model_arm": [
                "Model0_unadjusted",           # Confounded-only -> MUST BE EXCLUDED!
                "Model1a_growth_avana",        # Adjusted nominal hit on DepMap alias GRK2 -> MUST BE INCLUDED!
                "Model4_combined_growth_media",  # Adjusted FDR hit on DepMap alias RPS6KL1 -> MUST RANK FIRST!
                "Model2_basal_media",          # Adjusted nominal hit on AKT1 -> INCLUDED
                "Model1a_growth_avana",        # Positive control -> EXCLUDED
            ],
            "beta": [-0.50, -0.30, -0.40, -0.25, -0.90],
            "p_perm_fl": [0.001, 0.020, 0.002, 0.035, 0.0001],
            "fdr_perm_fl": [0.005, 0.12, 0.02, 0.15, 0.001],
            "is_positive_control": [False, False, False, False, True],
        }
    )
    selected = select_surviving_q3b_kinases(ksea_empty, q3a_synth, afk_meta_df, max_kinases=25)
    sel_names = [kname for _, kname in selected]
    sel_accs = [acc for acc, _ in selected]
    assert "CDK1" not in sel_names
    assert "ERBB2" not in sel_names
    # RPS6KL1 (RSKR, FDR<0.05) ranks ahead of nominal GRK2 (ADRBK1) and AKT1!
    assert sel_names == ["RSKR", "ADRBK1", "AKT1"]
    assert "P25098" in sel_accs  # ADRBK1 / GRK2


def test_hb5b_wnew2_stage3_to_stage4_partial_resume_preserves_q1c_and_timings(tmp_path: Path) -> None:
    """
    Gate V2 HB-5B, HB-5C, HB-5E, W-NEW-2, W-NEW-3, & W-NEW-5 regression test:
      1. Runs fresh offline smoke pipeline (`force=True`) into `tmp_path` verifying ALL new artifacts:
         `q1a_stratum3b_groups_and_bins.csv`, `q1b_trust_tier_calibration.csv`, `q1b_pu_calibration_summary.json`,
         `Stratum 4a` `n_post_may2023_pairs_in_cohort == 4`, `stage3_train_state.npz`, `q1c_passed_gate`,
         `Johnson2023_pct_Kshared302` KSEA arm, `q2c_bootstrap_summary.json`, `q2c_confounder_kinase_z_by_arm.csv`.
      2. Deletes ONLY Stage 4 checkpoint & `q2*` outputs and re-runs with `force=False`:
         - Stage 3 resumes cleanly (`"stage3_q1c" in repro2["resumed_stages"]`) with original elapsed_sec > 0 (`W-NEW-2`).
         - Stage 4 re-runs fresh (`"stage4_q2" not in repro2["resumed_stages"]`) AND reloads persisted Stage 3
           training state so `Q1c_context_fusion` is STILL present in `q2b_dark_kinome_ksea.csv` and
           `q2b_m1_vs_q1c_concordance.csv` has > 0 rows (`HB-5B`).
    """
    repro1 = run_pipeline(mode="smoke", out_dir=tmp_path, allow_network=False, force=True)
    assert repro1["resumed_stages"] == []
    assert (tmp_path / "stage_cache/stage3_train_state.npz").exists()

    # HB-5C: Stratum 4a captures ALL 4 post-May-2023 SIGNOR 4.0 CPTAC pairs
    s4a = json.loads((tmp_path / "q1a_stratum4a_signor_micro.json").read_text(encoding="utf-8"))
    assert s4a["n_post_may2023_pairs_in_cohort"] == 4

    # HB-5E: Trust-tier calibration table & summary JSON persisted for BOTH Stratum 1 & Stratum 2a
    tier_df = pl.read_csv(tmp_path / "q1b_trust_tier_calibration.csv")
    assert set(tier_df["stratum"].unique().to_list()) == {
        "stratum1_manual_curated",
        "stratum2a_non_training_pairs",
    }
    cal_sum = json.loads((tmp_path / "q1b_pu_calibration_summary.json").read_text(encoding="utf-8"))
    assert "tier_monotonicity_spearman_rho" in cal_sum["stratum1_manual_curated"]
    assert "logistic_reliability_slope" in cal_sum["stratum1_manual_curated"]
    assert "filter_etd_ge_1_25" in cal_sum["stratum2a_non_training_pairs"]
    assert "filter_union_etd_or_p025" in cal_sum["stratum2a_non_training_pairs"]
    assert "singleton_rescued_only" in cal_sum["stratum2a_non_training_pairs"]

    # HB-5A & W-NEW-1: STAUROSPORINE is audited as promiscuous_gt_5_offtargets, and all not_audited rows sort strictly below audited rows!
    sel_df = pl.read_csv(tmp_path / "q3b_selectivity_audit.csv")
    stauro_rows = sel_df.filter(pl.col("molecule_chembl_id") == "CHEMBL388978").to_dicts()
    assert len(stauro_rows) == 1
    assert stauro_rows[0]["selectivity_audited"] is True
    assert stauro_rows[0]["selectivity_tier"] == "promiscuous_gt_5_offtargets"
    assert int(stauro_rows[0]["n_offtarget_kinases_within_10x"]) > 100
    # Monotone is_demoted_caveat (False before True) and within each partition audited strictly above not_audited!
    dem_flags = sel_df["is_demoted_caveat"].to_list()
    assert dem_flags == sorted(dem_flags)
    for dem_val in (False, True):
        sub_aud = sel_df.filter(pl.col("is_demoted_caveat") == dem_val)["selectivity_audited"].to_list()
        assert sub_aud == sorted(sub_aud, reverse=True)
    not_aud = sel_df.filter(~pl.col("selectivity_audited"))
    assert not_aud.height > 0
    assert set(not_aud["selectivity_tier"].unique().to_list()) == {"not_audited"}

    # W-NEW-5: Stratum 3b, Johnson 2023 KSEA arm, Q2c bootstrap summary & kinase_z_by_arm
    assert (tmp_path / "q1a_stratum3b_groups_and_bins.csv").exists()
    assert (tmp_path / "q2c_bootstrap_summary.json").exists()
    assert (tmp_path / "q2c_confounder_kinase_z_by_arm.csv").exists()

    # W-NEW-3: Hub-shuffle control explicitly records q1c_passed_gate & deployment recommendation
    hub_j = json.loads((tmp_path / "q1c_hub_shuffle_control.json").read_text(encoding="utf-8"))
    assert "q1c_passed_gate" in hub_j and "q1c_deployment_recommendation" in hub_j

    # Delete ONLY Stage 4 checkpoint + Stage 4 outputs -> trigger Stage 3 -> Stage 4 partial resume!
    (tmp_path / "checkpoints/stage4_q2.done.json").unlink()
    for p in tmp_path.glob("q2*"):
        p.unlink()

    repro2 = run_pipeline(mode="smoke", out_dir=tmp_path, allow_network=False, force=False)
    assert "stage3_q1c" in repro2["resumed_stages"]
    assert "stage4_q2" not in repro2["resumed_stages"]
    # W-NEW-2: Resumed Stage 3 timing preserved (> 0.0, NOT 0.0!)
    assert repro2["stage_timings_sec"]["stage3_q1c"] > 0.0

    # HB-5B: Co-primary Q1c_context_fusion AND Johnson2023_pct_Kshared302 MUST survive partial resume!
    ksea2 = pl.read_csv(tmp_path / "q2b_dark_kinome_ksea.csv")
    sources = set(ksea2["posterior_source"].unique().to_list())
    assert {"M1_static_expr_gated", "Q1c_context_fusion", "Johnson2023_pct_Kshared302"}.issubset(sources)
    conc2 = pl.read_csv(tmp_path / "q2b_m1_vs_q1c_concordance.csv")
    assert conc2.height == 12
