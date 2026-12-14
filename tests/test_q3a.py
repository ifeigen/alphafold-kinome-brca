"""Unit & real-data integration tests for Stage 5 Slice 5 (`src/depmap_q3a.py`)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import polars as pl
import pytest
import statsmodels.api as sm

from src import PROCESSED_DIR, RAW_DIR, SEED
from src.depmap_q3a import (
    POSITIVE_CONTROLS_Q3A,
    build_depmap_breast_metadata,
    build_prefit_intersection_table,
    canonicalize_basal_media,
    check_df_and_vif_guardrails,
    classify_breast_subtypes,
    fit_hc3_ols_with_freedman_lane_perm,
    join_model_conditions_1to1,
    normalize_depmap_gene_columns,
    run_q3a_hlth20177_ladder,
)


@pytest.fixture(scope="module")
def depmap_breast_bundle() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    c_df = pl.read_parquet(PROCESSED_DIR / "depmap24q4_breast_chronos.parquet").to_pandas().set_index("ModelID")
    e_df = pl.read_parquet(PROCESSED_DIR / "depmap24q4_breast_expression_tpm_logp1.parquet").to_pandas().set_index("ModelID")
    meta = build_depmap_breast_metadata(
        model_csv=RAW_DIR / "depmap_24q4/Model.csv",
        model_condition_csv=RAW_DIR / "depmap_24q4/ModelCondition.csv",
        growth_rate_csv=RAW_DIR / "depmap_24q4/CRISPRInferredModelGrowthRate.csv",
        screen_map_csv=RAW_DIR / "depmap_24q4/CRISPRScreenMap.csv",
        chronos_df=c_df,
        expr_df=e_df,
    )
    return c_df, e_df, meta


def test_real_depmap_subtypes_1to1_modelcondition_and_intersection_table(depmap_breast_bundle) -> None:
    """Blocker 9: deterministic subtypes, 1-to-1 ModelCondition tie-break, & pre-fit intersection table."""
    _, _, meta = depmap_breast_bundle
    assert len(meta) == 96
    assert meta["ModelID"].is_unique

    # Exact deterministic tie-break on ACH-000818 (BT-483): BROAD wins over SANGER
    bt483 = meta.loc[meta["ModelID"] == "ACH-000818"].iloc[0]
    assert bt483["DataSource"] == "BROAD"
    assert bt483["ModelConditionID"] == "MC-000818-TCKc"

    # Canonical basal media checks (DMEM:F12 checked before DMEM)
    assert canonicalize_basal_media("DMEM:F12 + 5% FBS") == "DMEM/F12"
    assert canonicalize_basal_media("DMEM + 10% FBS") == "DMEM"
    assert canonicalize_basal_media("RPMI + 10% FBS") == "RPMI"
    assert canonicalize_basal_media("L15 + 15% FBS") == "L-15"
    assert canonicalize_basal_media(np.nan) == "Missing"

    # Mandatory pre-fit intersection table checks
    tbl = build_prefit_intersection_table(meta)
    by_stratum = {r["subtype_stratum"]: r for r in tbl.iter_rows(named=True)}
    assert by_stratum["ALL_CANCER_BREAST"]["n_models_total"] == 92
    assert by_stratum["Non-Cancerous_excluded"]["n_models_total"] == 4
    assert by_stratum["HER2+_primary_inclusive"]["n_chronos"] == 19
    assert by_stratum["HER2+_primary_inclusive"]["n_chronos_avana_and_media"] == 17
    assert by_stratum["HER2+_primary_inclusive"]["passes_n15_multicov_rule"] is True
    assert by_stratum["HER2+_pure_sensitivity"]["n_chronos_avana_and_media"] == 13
    assert by_stratum["HER2+_pure_sensitivity"]["passes_n15_multicov_rule"] is False
    assert by_stratum["HR+_HER2+_double_pos"]["n_models_total"] == 10
    assert by_stratum["TNBC_luminal_LAR"]["n_models_total"] == 3
    assert by_stratum["TNBC_primary_inclusive"]["n_chronos_avana_and_media"] == 23
    assert by_stratum["Luminal_primary"]["passes_n15_multicov_rule"] is False
    # ProlifIndex must be populated after stripping " (EntrezID)" suffixes!
    assert by_stratum["ALL_CANCER_BREAST"]["n_chronos_and_prolif_index"] >= 45


def test_df_vif_guardrails_and_freedman_lane_hc3_confounder_removal() -> None:
    """Verify df/VIF stopping rules AND Freedman-Lane permutation removing pure growth-rate confounding."""
    rng = np.random.default_rng(SEED)
    n = 40
    x1 = rng.normal(size=n)
    x_collinear = x1 + rng.normal(0.0, 0.01, size=n)
    X_bad_vif = pd.DataFrame({"const": np.ones(n), "x1": x1, "x2": x_collinear})
    ok_vif, _, max_vif, _ = check_df_and_vif_guardrails(X_bad_vif)
    assert ok_vif is False and max_vif > 10.0

    # Small-n df failure (n=12, p=4 -> res_df = 8 < 10)
    X_small_df = pd.DataFrame({"const": np.ones(12), "a": rng.normal(size=12), "b": rng.normal(size=12), "c": rng.normal(size=12)})
    ok_df, res_df, _, _ = check_df_and_vif_guardrails(X_small_df)
    assert ok_df is False and res_df == 8

    # Synthetic HLTH-20177 confounder test:
    # Subtype has faster growth rate, and Chronos depends ONLY on growth rate (zero true subtype effect!)
    sub = np.array([1.0] * 18 + [0.0] * 32)
    growth = 0.8 * sub + rng.normal(0.0, 0.4, size=50)
    y_confounded = -1.2 * growth + rng.normal(0.0, 0.25, size=50)
    y_true_driver = -0.9 * sub - 0.5 * growth + rng.normal(0.0, 0.25, size=50)

    X_unadj = np.column_stack([np.ones(50), sub])
    X_adj = np.column_stack([np.ones(50), sub, growth])

    # Unadjusted falsely calls the confounded gene significant; growth-rate adjustment removes it!
    r_unadj = fit_hc3_ols_with_freedman_lane_perm(y_confounded, X_unadj, n_perm=2_000, seed=SEED)
    r_adj = fit_hc3_ols_with_freedman_lane_perm(y_confounded, X_adj, n_perm=2_000, seed=SEED)
    assert r_unadj["p_perm_fl"] < 0.005
    assert r_adj["p_perm_fl"] > 0.10

    # True driver survives growth-rate adjustment cleanly and matches statsmodels HC3 to < 1e-12
    r_drv = fit_hc3_ols_with_freedman_lane_perm(y_true_driver, X_adj, n_perm=2_000, seed=SEED)
    sm_ref = sm.OLS(y_true_driver, X_adj).fit(cov_type="HC3")
    assert abs(r_drv["beta"] - float(sm_ref.params[1])) < 1e-12
    assert abs(r_drv["se_hc3"] - float(sm_ref.bse[1])) < 1e-12
    assert abs(r_drv["p_hc3"] - float(sm_ref.pvalues[1])) < 1e-12
    assert r_drv["beta"] < -0.6 and r_drv["p_perm_fl"] < 0.001


def test_real_depmap_hlth20177_ladder_her2_positive_control_and_n15_gate(depmap_breast_bundle) -> None:
    """Real DepMap 24Q4 test: ERBB2 positive control quarantined & strongly essential; n<15 prohibits Model4."""
    c_df, _, meta = depmap_breast_bundle
    # Include ERBB2 inside candidate_genes to verify automatic quarantine out of discovery BH-FDR!
    candidates = ["AKT1", "MTOR", "CDK1", "PLK1", "GSK3B", "ERBB2"]

    res_inc = run_q3a_hlth20177_ladder(
        chronos_df=c_df,
        meta_df=meta,
        candidate_genes=candidates,
        target_subtype="HER2+",
        sensitivity_mode="primary_inclusive",
        n_perm=2_000,
        seed=SEED,
    )
    # 1. All 7 arms pass guardrails in HER2+ primary inclusive (n_target = 17 >= 15)
    diag_inc = {r["model_arm"]: r for r in res_inc["arm_diagnostics"].iter_rows(named=True)}
    assert diag_inc["Model4_combined_growth_media"]["guardrail_status"] == "passed"
    assert diag_inc["Model4b_orthogonal_full_chronos_prolif"]["guardrail_status"] == "passed"
    assert diag_inc["Model4b_orthogonal_full_chronos_prolif"]["n_total"] >= 45

    # 2. Positive controls strictly quarantined out of discovery_results!
    disc = res_inc["discovery_results"]
    ctrl = res_inc["quarantined_controls"]
    assert set(disc["gene_symbol"].unique().to_list()).isdisjoint(set(POSITIVE_CONTROLS_Q3A))
    assert set(ctrl["gene_symbol"].unique().to_list()) == set(POSITIVE_CONTROLS_Q3A)

    # 3. ERBB2 positive control MUST show strong HER2+ selective essentiality across ALL 7 model arms!
    erbb2_rows = ctrl.filter(pl.col("gene_symbol") == "ERBB2")
    assert erbb2_rows.height == 7
    for r in erbb2_rows.iter_rows(named=True):
        assert r["beta"] < -0.5, f"Expected strong negative ERBB2 beta in {r['model_arm']}, got {r['beta']}"
        assert r["p_perm_fl"] < 0.005

    # 4. In HER2+_pure sensitivity (n_target = 13 < 15), Model4_combined_growth_media MUST be prohibited!
    res_pure = run_q3a_hlth20177_ladder(
        chronos_df=c_df,
        meta_df=meta,
        candidate_genes=["AKT1", "MTOR"],
        target_subtype="HER2+",
        sensitivity_mode="her2_pure",
        n_perm=1_000,
        seed=SEED,
    )
    diag_pure = {r["model_arm"]: r for r in res_pure["arm_diagnostics"].iter_rows(named=True)}
    assert diag_pure["Model4_combined_growth_media"]["guardrail_status"] == "prohibited_small_n_or_vif"
    assert diag_pure["Model1a_growth_avana"]["guardrail_status"] == "passed"
    assert diag_pure["Model4b_orthogonal_full_chronos_prolif"]["guardrail_status"] == "passed"


def test_hb8_nan_bearing_kinases_zero_singular_warnings_and_9_depmap_aliases(depmap_breast_bundle) -> None:
    """Gate V2 HB-8 + HB-5 #6: NaN-bearing kinases emit 0 SingularMatrixWarnings & obey n_tgt>=15; 9 aliases map."""
    import warnings
    from src.depmap_q3a import AFK_TO_DEPMAP_ALIASES

    c_df, _, meta = depmap_breast_bundle
    nan_genes = ["CSNK2A3", "ALPK3", "SMG1", "ULK3"]
    aliased_afk_names = list(AFK_TO_DEPMAP_ALIASES.keys())  # 9 AFK names mapped to updated DepMap HGNC symbols

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        res = run_q3a_hlth20177_ladder(
            chronos_df=c_df,
            meta_df=meta,
            candidate_genes=nan_genes + aliased_afk_names,
            target_subtype="HER2+",
            sensitivity_mode="primary_inclusive",
            n_perm=200,
            seed=SEED,
        )
    # Zero SingularMatrixWarning or any other warnings!
    assert len(caught) == 0, f"Unexpected warnings on NaN-bearing genes: {[str(w.message) for w in caught]}"

    disc = res["discovery_results"]
    # All 9 aliased AFK kinases MUST appear in Model0 discovery_results under their resolved DepMap symbols
    m0_genes = set(disc.filter(pl.col("model_arm") == "Model0_unadjusted")["gene_symbol"].to_list())
    assert set(AFK_TO_DEPMAP_ALIASES.values()).issubset(m0_genes)

    # CSNK2A3 / ALPK3 / SMG1 (27/53 NAs -> n_tgt < 15!) MUST NOT fit Model4_combined_growth_media!
    m4_genes = set(disc.filter(pl.col("model_arm") == "Model4_combined_growth_media")["gene_symbol"].to_list())
    assert {"CSNK2A3", "ALPK3", "SMG1"}.isdisjoint(m4_genes)
