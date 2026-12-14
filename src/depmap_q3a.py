"""
Slice 5 — Q3a DepMap 24Q4 Adjusted Essentiality (`HLTH-20177` 5-Model Ladder).

Strictly enforces Gate V1 Blocker 9 (`plan.md` §3.3 Q3a):
  1. Deterministic breast subtype classification (`ModelSubtypeFeatures`), resolving:
       - `HER2+` primary (inclusive of `HR+/HER2+`) + explicit `is_hr_her2_double_pos`
         & `is_her2_pure` flags (never double-counted across Luminal and HER2+ in the same model!)
       - `TNBC` primary + explicit `is_luminal_tnbc` (`LAR`) & `is_tnbc_basal_only` flags
       - `Luminal` (`ER+/PR+ HER2-`), `Unannotated`, and `Non-Cancerous` flags.
  2. Deterministic 1-to-1 `Model.csv[OnboardedMedia] == ModelCondition.csv[GrowthMedia]`
     join breaking residual duplicates deterministically (`DataSource == "BROAD"`, empty
     `PrescreenTreatmentDrug`, sorted `ModelConditionID`) + canonical `BasalMediaFamily`
     collapsing (`RPMI`, `DMEM`, `DMEM/F12`, `L-15`, `Other`, enforcing `min_n >= 5`).
  3. Multi-library growth-rate handling: primary `Achilles-Avana-2D` + within-library
     z-standardized `GrowthRate_MultiLib_Z` across Avana/KY/Humagne + categorical
     `ScreenLibraryClass` (`Avana_only`, `KY_only`, `Humagne_only`, `Multi_library`).
  4. Mandatory pre-fit intersection table (`subtype ∩ Chronos ∩ GrowthRate ∩ Media ∩ ScreenLibrary`)
     and explicit residual df (`res_df >= max(10, n/2)`), `VIF < 5`, and `n_subtype >= 15`
     stopping guardrails for multi-covariate fits.
  5. 5-model `HLTH-20177` ladder (`Model 0`–`Model 4`) + orthogonal full-`Chronos`
     `ProlifIndex = z-mean(MKI67, CCNB1, TOP2A, PCNA)` sensitivity (HC3 robust SE +
     exact `10,000` Freedman–Lane permutations, BH-FDR), with positive controls
     (`ERBB2`, `PIK3CA`, `CDK4`, `ESR1`) quarantined separately.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Sequence

import numpy as np
import pandas as pd
import polars as pl
import statsmodels.api as sm
from statsmodels.stats.multitest import multipletests
from statsmodels.stats.outliers_influence import variance_inflation_factor

from src import SEED

POSITIVE_CONTROLS_Q3A: tuple[str, ...] = ("ERBB2", "PIK3CA", "CDK4", "ESR1")
PROLIF_MARKER_GENES: tuple[str, ...] = ("MKI67", "CCNB1", "TOP2A", "PCNA")

# Gate V2 HB-5 #6: Harmonize all 9 AFK kinase names that use updated HGNC symbols in DepMap 24Q4 Chronos
AFK_TO_DEPMAP_ALIASES: dict[str, str] = {
    "ADRBK1": "GRK2",
    "ADRBK2": "GRK3",
    "ADCK3": "COQ8A",
    "ADCK4": "COQ8B",
    "GSG2": "HASPIN",
    "PAK7": "PAK5",
    "ICK": "CILK1",
    "PRPF4B": "PRP4K",
    "RSKR": "RPS6KL1",
}

# Explicit deterministic lookup of observed DepMap 24Q4 Breast ModelSubtypeFeatures
_HR_HER2_DOUBLE_POS: frozenset[str] = frozenset(
    {
        "luminal ER+, PR+, HER2+",
        "ER+, PR+, HER2+",
        "luminal ER+, HER2+",
        "ER+, HER2+",
    }
)
_HER2_PURE: frozenset[str] = frozenset(
    {
        "HER2+",
        "basal_A HER2+",
        "luminal HER2+",
        "HER2 Amp",
        "basal HER2+",
    }
)
_TNBC_BASAL_CORE: frozenset[str] = frozenset(
    {
        "basal_A TNBC",
        "basal_B TNBC",
        "TNBC",
        "basal TNBC",
    }
)
_TNBC_LUMINAL_LAR: frozenset[str] = frozenset({"luminal TNBC"})
_LUMINAL_HR_HER2_NEG: frozenset[str] = frozenset(
    {
        "luminal ER, PR+",
        "ER+",
        "luminal ER+",
        "PR+",
        "ER, PR+",
    }
)


def classify_breast_subtypes(model_df: pd.DataFrame) -> pd.DataFrame:
    """
    Deterministic breast subtype classifier on `DepMap Model.csv` (`OncotreeLineage == 'Breast'`).
    Returns a clean DataFrame with non-overlapping `subtype_primary` plus explicit sensitivity
    flags (`is_hr_her2_double_pos`, `is_her2_pure`, `is_luminal_tnbc`, `is_tnbc_basal_only`,
    `is_non_cancerous`) so `HR+/HER2+` is NEVER double-counted across Luminal and HER2+.
    """
    breast = model_df[model_df["OncotreeLineage"] == "Breast"].copy()
    sub_primary: list[str] = []
    hr_her2: list[bool] = []
    her2_pure: list[bool] = []
    lum_tnbc: list[bool] = []
    tnbc_basal: list[bool] = []
    non_cancer: list[bool] = []

    for _, row in breast.iterrows():
        disease = str(row.get("OncotreePrimaryDisease", "") or "").strip()
        is_nc = disease == "Non-Cancerous"
        non_cancer.append(is_nc)

        raw_feat = row.get("ModelSubtypeFeatures")
        feat = "" if pd.isna(raw_feat) else str(raw_feat).strip()

        if is_nc:
            sub_primary.append("Non-Cancerous")
            hr_her2.append(False)
            her2_pure.append(False)
            lum_tnbc.append(False)
            tnbc_basal.append(False)
        elif feat in _HR_HER2_DOUBLE_POS:
            sub_primary.append("HER2+")
            hr_her2.append(True)
            her2_pure.append(False)
            lum_tnbc.append(False)
            tnbc_basal.append(False)
        elif feat in _HER2_PURE:
            sub_primary.append("HER2+")
            hr_her2.append(False)
            her2_pure.append(True)
            lum_tnbc.append(False)
            tnbc_basal.append(False)
        elif feat in _TNBC_BASAL_CORE:
            sub_primary.append("TNBC")
            hr_her2.append(False)
            her2_pure.append(False)
            lum_tnbc.append(False)
            tnbc_basal.append(True)
        elif feat in _TNBC_LUMINAL_LAR:
            sub_primary.append("TNBC")
            hr_her2.append(False)
            her2_pure.append(False)
            lum_tnbc.append(True)
            tnbc_basal.append(False)
        elif feat in _LUMINAL_HR_HER2_NEG:
            sub_primary.append("Luminal")
            hr_her2.append(False)
            her2_pure.append(False)
            lum_tnbc.append(False)
            tnbc_basal.append(False)
        else:
            # Includes NaN (15 lines) and ambiguous 'ER-, PR-' (1 line) -> Unannotated
            sub_primary.append("Unannotated")
            hr_her2.append(False)
            her2_pure.append(False)
            lum_tnbc.append(False)
            tnbc_basal.append(False)

    out = pd.DataFrame(
        {
            "ModelID": breast["ModelID"].astype(str).to_numpy(),
            "CellLineName": breast["CellLineName"].astype(str).to_numpy(),
            "OncotreePrimaryDisease": breast["OncotreePrimaryDisease"].astype(str).to_numpy(),
            "ModelSubtypeFeatures": breast["ModelSubtypeFeatures"].to_numpy(),
            "OnboardedMedia": breast["OnboardedMedia"].to_numpy(),
            "FormulationID_model": breast["FormulationID"].to_numpy(),
            "subtype_primary": sub_primary,
            "is_hr_her2_double_pos": hr_her2,
            "is_her2_pure": her2_pure,
            "is_luminal_tnbc": lum_tnbc,
            "is_tnbc_basal_only": tnbc_basal,
            "is_non_cancerous": non_cancer,
        }
    )
    return out


def canonicalize_basal_media(formulation: Any) -> str:
    """Map raw DepMap `FormulationID` string to canonical basal media family."""
    if pd.isna(formulation) or not str(formulation).strip():
        return "Missing"
    s = str(formulation).strip().upper()
    if s.startswith("RPMI"):
        return "RPMI"
    if "DMEM:F12" in s or "DMEM/F12" in s:
        return "DMEM/F12"
    if s.startswith("DMEM"):
        return "DMEM"
    if s.startswith("L-15") or s.startswith("L15"):
        return "L-15"
    return "Other"


def join_model_conditions_1to1(
    breast_subtypes_df: pd.DataFrame,
    model_condition_df: pd.DataFrame,
) -> pd.DataFrame:
    """
    Blocker 9 deterministic 1-to-1 join on `Model.OnboardedMedia == ModelCondition.GrowthMedia`,
    breaking residual duplicates deterministically on:
      1. Exact non-null `OnboardedMedia == GrowthMedia` match,
      2. `DataSource == 'BROAD'`,
      3. Empty/null `PrescreenTreatmentDrug`,
      4. Lexicographically smallest `ModelConditionID`.
    Asserts strict 1-to-1 uniqueness per `ModelID`!
    """
    mc = model_condition_df.copy()
    mc["ModelID"] = mc["ModelID"].astype(str)
    mc["_pref_broad"] = (mc["DataSource"].astype(str).str.upper() != "BROAD").astype(int)
    mc["_pref_no_drug"] = mc["PrescreenTreatmentDrug"].notna().astype(int)
    mc["_gm_key"] = mc["GrowthMedia"].fillna("__NULL_MEDIA__").astype(str)

    left = breast_subtypes_df.copy()
    left["_om_key"] = left["OnboardedMedia"].fillna("__NULL_MEDIA__").astype(str)

    # Deduplicate ModelCondition on (ModelID, _gm_key) deterministically BEFORE merging
    mc_dedup = (
        mc.sort_values(["ModelID", "_gm_key", "_pref_broad", "_pref_no_drug", "ModelConditionID"])
        .drop_duplicates(subset=["ModelID", "_gm_key"], keep="first")
    )

    merged = left.merge(
        mc_dedup[["ModelID", "_gm_key", "ModelConditionID", "DataSource", "GrowthMedia", "FormulationID", "PrescreenTreatmentDrug"]],
        left_on=["ModelID", "_om_key"],
        right_on=["ModelID", "_gm_key"],
        how="left",
    ).drop(columns=["_om_key", "_gm_key"])

    if len(merged) != len(breast_subtypes_df) or not merged["ModelID"].is_unique:
        raise AssertionError("ModelCondition join violated 1-to-1 uniqueness per ModelID")

    merged = merged.rename(columns={"FormulationID": "FormulationID_mc"})
    merged["FormulationID_effective"] = merged["FormulationID_mc"].combine_first(merged["FormulationID_model"])
    merged["BasalMediaFamily"] = [canonicalize_basal_media(v) for v in merged["FormulationID_effective"]]
    return merged


def _classify_screen_libraries(screen_map_df: pd.DataFrame) -> pd.DataFrame:
    """Map `CRISPRScreenMap.csv` (`SC-xxxxxx.AV01/.KY01/.CD01`) to per-ModelID library class."""
    sm = screen_map_df.copy()
    sm["ModelID"] = sm["ModelID"].astype(str)
    suffix = sm["ScreenID"].astype(str).str.split(".").str[-1].str[:2].str.upper()
    lib_map = {"AV": "Avana", "KY": "KY", "CD": "Humagne"}
    sm["lib"] = suffix.map(lib_map).fillna("Other")

    rows: list[dict[str, Any]] = []
    for mid, grp in sm.groupby("ModelID", sort=True):
        libs = sorted(set(grp["lib"].tolist()))
        if len(libs) > 1:
            cls = "Multi_library"
        elif libs == ["Avana"]:
            cls = "Avana_only"
        elif libs == ["KY"]:
            cls = "KY_only"
        elif libs == ["Humagne"]:
            cls = "Humagne_only"
        else:
            cls = "Other"
        rows.append(
            {
                "ModelID": mid,
                "ScreenLibraryClass": cls,
                "n_screen_libraries": len(libs),
                "has_avana_screen": "Avana" in libs,
                "has_ky_screen": "KY" in libs,
                "has_humagne_screen": "Humagne" in libs,
            }
        )
    return pd.DataFrame(rows)


def normalize_depmap_gene_columns(df: pd.DataFrame) -> pd.DataFrame:
    """
    Strip DepMap `'GENE (ENTREZ_ID)'` column suffixes cleanly to bare HGNC symbols
    (e.g., `'ERBB2 (2064)' -> 'ERBB2'`, `'MKI67 (4288)' -> 'MKI67'`), preserving
    already-normalized columns and keeping the first occurrence if any duplicate symbol exists.
    """
    clean_cols = [str(c).split(" (", 1)[0].strip() for c in df.columns]
    out = df.copy()
    out.columns = clean_cols
    if out.columns.duplicated().any():
        out = out.loc[:, ~out.columns.duplicated(keep="first")]
    return out


def compute_proliferation_index(expr_df: pd.DataFrame) -> pd.Series:
    """
    Orthogonal proliferation covariate (`ProlifIndex = z-mean(MKI67, CCNB1, TOP2A, PCNA)`)
    computed across breast lines from streamed `OmicsExpressionProteinCodingGenesTPMLogp1`.
    """
    norm_df = normalize_depmap_gene_columns(expr_df)
    avail = [g for g in PROLIF_MARKER_GENES if g in norm_df.columns]
    if len(avail) < 2:
        return pd.Series(np.nan, index=norm_df.index, name="ProlifIndex", dtype=np.float64)
    sub = norm_df[avail].astype(np.float64)
    z = (sub - sub.mean(axis=0)) / sub.std(axis=0, ddof=1).replace(0.0, np.nan)
    prolif = z.mean(axis=1)
    prolif.name = "ProlifIndex"
    return prolif


def build_depmap_breast_metadata(
    model_csv: Path,
    model_condition_csv: Path,
    growth_rate_csv: Path,
    screen_map_csv: Path,
    chronos_df: pd.DataFrame | None = None,
    expr_df: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """
    Assemble the complete 1-to-1 breast cancer cell-line metadata table integrating:
      - Deterministic subtypes (`HR+/HER2+` & `luminal TNBC` tagged cleanly),
      - 1-to-1 `ModelCondition` + canonical `BasalMediaFamily`,
      - `GrowthRate_Avana` (primary single-library) + within-library z-standardized
        `GrowthRate_MultiLib_Z` (sensitivity across Avana/KY/Humagne),
      - `ScreenLibraryClass` (`Avana_only`, `KY_only`, `Humagne_only`, `Multi_library`),
      - `has_chronos` and optional orthogonal `ProlifIndex` (`MKI67/CCNB1/TOP2A/PCNA`).
    """
    model_df = pd.read_csv(model_csv)
    mc_df = pd.read_csv(model_condition_csv)
    gr_df = pd.read_csv(growth_rate_csv)
    sm_df = pd.read_csv(screen_map_csv)

    breast = classify_breast_subtypes(model_df)
    breast = join_model_conditions_1to1(breast, mc_df)

    # Growth rates: compute within-library z-scores across ALL models in each library for scale consistency
    gr = gr_df.copy()
    gr["ModelID"] = gr["ModelID"].astype(str)
    lib_cols = [c for c in ("Achilles-Avana-2D", "Achilles-KY-2D", "Achilles-Humagne-CD-2D") if c in gr.columns]
    z_cols: list[str] = []
    for col in lib_cols:
        vals = pd.to_numeric(gr[col], errors="coerce")
        z_col = f"_z_{col}"
        sd = float(vals.std(ddof=1))
        gr[z_col] = (vals - float(vals.mean())) / sd if sd > 1e-12 else np.nan
        z_cols.append(z_col)
    gr["GrowthRate_Avana"] = pd.to_numeric(gr.get("Achilles-Avana-2D"), errors="coerce")
    gr["GrowthRate_MultiLib_Z"] = gr[z_cols].mean(axis=1) if z_cols else np.nan

    breast = breast.merge(
        gr[["ModelID", "GrowthRate_Avana", "GrowthRate_MultiLib_Z"]],
        on="ModelID",
        how="left",
    )

    # Screen library classes
    lib_df = _classify_screen_libraries(sm_df)
    breast = breast.merge(lib_df, on="ModelID", how="left")
    breast["ScreenLibraryClass"] = breast["ScreenLibraryClass"].fillna("None")

    # Chronos & orthogonal proliferation index presence
    if chronos_df is not None:
        c_ids = set(chronos_df.index.astype(str))
        breast["has_chronos"] = breast["ModelID"].isin(c_ids)
    else:
        breast["has_chronos"] = False

    if expr_df is not None:
        prolif = compute_proliferation_index(expr_df)
        breast["ProlifIndex"] = breast["ModelID"].map(prolif.to_dict())
    else:
        breast["ProlifIndex"] = np.nan

    if not breast["ModelID"].is_unique:
        raise AssertionError("Final DepMap breast metadata is not unique per ModelID")
    return breast


def build_prefit_intersection_table(meta_df: pd.DataFrame) -> pl.DataFrame:
    """
    Mandatory Blocker 9 pre-fit intersection audit (`results/q3a_cellline_intersection_counts.csv`):
    Tabulates exact breast cell-line counts across `subtype ∩ Chronos ∩ GrowthRate ∩ Media ∩ ScreenLibrary ∩ ProlifIndex`
    for ALL primary & sensitivity subtype definitions BEFORE fitting any regression.
    """
    cancer = meta_df[~meta_df["is_non_cancerous"]].copy()
    strata: list[tuple[str, pd.DataFrame]] = [
        ("ALL_CANCER_BREAST", cancer),
        ("HER2+_primary_inclusive", cancer[cancer["subtype_primary"] == "HER2+"]),
        ("HER2+_pure_sensitivity", cancer[cancer["is_her2_pure"]]),
        ("HR+_HER2+_double_pos", cancer[cancer["is_hr_her2_double_pos"]]),
        ("TNBC_primary_inclusive", cancer[cancer["subtype_primary"] == "TNBC"]),
        ("TNBC_basal_only_sensitivity", cancer[cancer["is_tnbc_basal_only"]]),
        ("TNBC_luminal_LAR", cancer[cancer["is_luminal_tnbc"]]),
        ("Luminal_primary", cancer[cancer["subtype_primary"] == "Luminal"]),
        ("Unannotated_breast_cancer", cancer[cancer["subtype_primary"] == "Unannotated"]),
        ("Non-Cancerous_excluded", meta_df[meta_df["is_non_cancerous"]]),
    ]

    rows: list[dict[str, Any]] = []
    for label, sub in strata:
        has_c = sub["has_chronos"].astype(bool)
        has_gr_av = sub["GrowthRate_Avana"].notna()
        has_gr_any = sub["GrowthRate_MultiLib_Z"].notna()
        has_media = sub["BasalMediaFamily"] != "Missing"
        has_lib = sub["ScreenLibraryClass"] != "None"
        has_prolif = sub["ProlifIndex"].notna()
        rows.append(
            {
                "subtype_stratum": label,
                "n_models_total": int(len(sub)),
                "n_chronos": int(has_c.sum()),
                "n_chronos_and_avana_growth": int((has_c & has_gr_av).sum()),
                "n_chronos_and_multilib_growth": int((has_c & has_gr_any).sum()),
                "n_chronos_and_media": int((has_c & has_media).sum()),
                "n_chronos_and_screen_lib": int((has_c & has_lib).sum()),
                "n_chronos_avana_and_media": int((has_c & has_gr_av & has_media).sum()),
                "n_chronos_and_prolif_index": int((has_c & has_prolif).sum()),
                "passes_n15_multicov_rule": bool(int((has_c & has_gr_av & has_media).sum()) >= 15),
            }
        )
    return pl.DataFrame(rows)


def collapse_rare_categories(series: pd.Series, min_count: int = 5, other_label: str = "Other") -> pd.Series:
    """Collapse categories with `< min_count` observations into `other_label` to prevent VIF blow-up."""
    s = series.astype(str)
    counts = s.value_counts()
    rare = set(counts[counts < min_count].index.tolist())
    if not rare:
        return s
    return s.where(~s.isin(rare), other_label)


def check_df_and_vif_guardrails(
    X_df: pd.DataFrame,
    min_res_df_floor: int = 10,
    vif_max: float = 5.0,
) -> tuple[bool, int, float, dict[str, float]]:
    """
    Blocker 9 df & collinearity stopping rule:
      - Residual degrees of freedom: `res_df = n - p >= max(min_res_df_floor, n / 2)`
      - Collinearity: every non-intercept predictor has `VIF < vif_max` (`5.0`).
    """
    n, p = X_df.shape
    res_df = int(n - p)
    df_ok = res_df >= max(min_res_df_floor, int(np.ceil(0.5 * n)))

    X_vals = X_df.to_numpy(dtype=np.float64)
    # Check full column rank before VIF
    if np.linalg.matrix_rank(X_vals) < p:
        return False, res_df, float(np.inf), {c: float(np.inf) for c in X_df.columns if c != "const"}

    vif_dict: dict[str, float] = {}
    for j, col in enumerate(X_df.columns):
        if col == "const":
            continue
        if p <= 2:
            vif_dict[col] = 1.0
        else:
            vif_dict[col] = float(variance_inflation_factor(X_vals, j))

    max_vif = max(vif_dict.values()) if vif_dict else 1.0
    passed = bool(df_ok and np.isfinite(max_vif) and max_vif < vif_max)
    return passed, res_df, max_vif, vif_dict


def fit_hc3_ols_with_freedman_lane_perm(
    y: np.ndarray,
    X: np.ndarray,
    target_col_idx: int = 1,
    n_perm: int = 10_000,
    seed: int = SEED,
) -> dict[str, float]:
    """
    Fit OLS with heteroskedasticity-robust HC3 standard errors AND exact vectorized
    Freedman–Lane permutation test (`n_perm = 10,000`, `SEED = 20261213`).
    """
    y_vec = np.asarray(y, dtype=np.float64)
    X_mat = np.asarray(X, dtype=np.float64)
    n, p = X_mat.shape

    fit = sm.OLS(y_vec, X_mat).fit(cov_type="HC3")
    beta = float(fit.params[target_col_idx])
    se_hc3 = float(fit.bse[target_col_idx])
    t_hc3 = float(fit.tvalues[target_col_idx])
    p_hc3 = float(fit.pvalues[target_col_idx])

    # Exact Freedman-Lane permutation test for target_col_idx adjusting for nuisance columns Z
    z_cols = [j for j in range(p) if j != target_col_idx]
    Z = X_mat[:, z_cols]
    xt = X_mat[:, target_col_idx]

    # Gate V2 HB-8: Rank-revealing SVD basis (never QR on potentially rank-deficient Z!)
    U_z, s_z, _ = np.linalg.svd(Z, full_matrices=False)
    rank_tol = 1e-10 * float(s_z[0]) if len(s_z) > 0 and s_z[0] > 0.0 else 0.0
    Qz = U_z[:, s_z > rank_tol]
    y_perp = y_vec - Qz @ (Qz.T @ y_vec)
    x_perp = xt - Qz @ (Qz.T @ xt)
    xx = float(np.dot(x_perp, x_perp))
    yy = float(np.dot(y_perp, y_perp))

    if xx < 1e-12 or yy < 1e-12 or n_perm <= 0:
        return {
            "beta": beta,
            "se_hc3": se_hc3,
            "t_hc3": t_hc3,
            "p_hc3": p_hc3,
            "p_perm_fl": np.nan,
        }

    obs_xy = float(np.dot(x_perp, y_perp))
    obs_rss = max(yy - (obs_xy * obs_xy) / xx, 1e-15)
    obs_t_sq = (obs_xy * obs_xy) / (xx * obs_rss)

    rng = np.random.default_rng(seed)
    exceed = 0
    chunk = 1_000
    done = 0
    while done < n_perm:
        b = min(chunk, n_perm - done)
        Y_perm = np.empty((n, b), dtype=np.float64)
        for c in range(b):
            Y_perm[:, c] = y_perp[rng.permutation(n)]
        # Since Qz^T x_perp == 0, x_perp^T (I - Qz Qz^T) Y_perm == x_perp^T Y_perm identically!
        xy_p = x_perp @ Y_perm
        # Residual norm after projecting out Z: ||(I - Qz Qz^T) Y_perm||^2 = yy - ||Qz^T Y_perm||^2
        proj_z = Qz.T @ Y_perm
        yy_p = yy - np.sum(proj_z ** 2, axis=0)
        rss_p = np.maximum(yy_p - (xy_p ** 2) / xx, 1e-15)
        t_sq_p = (xy_p ** 2) / (xx * rss_p)
        exceed += int(np.sum(t_sq_p >= obs_t_sq - 1e-12))
        done += b

    p_perm = float((1 + exceed) / (1 + n_perm))
    return {
        "beta": beta,
        "se_hc3": se_hc3,
        "t_hc3": t_hc3,
        "p_hc3": p_hc3,
        "p_perm_fl": p_perm,
    }


def _build_design_matrix_for_arm(
    sub_meta: pd.DataFrame,
    target_mask: np.ndarray,
    arm_name: str,
) -> tuple[pd.DataFrame | None, np.ndarray, str]:
    """Construct clean OLS design matrix for one arm of the HLTH-20177 5-model ladder."""
    n = len(sub_meta)
    df_x = pd.DataFrame({"const": np.ones(n, dtype=np.float64), "target_subtype": target_mask.astype(np.float64)})
    valid = np.ones(n, dtype=bool)

    if arm_name == "Model0_unadjusted":
        pass
    elif arm_name == "Model1a_growth_avana":
        gr = pd.to_numeric(sub_meta["GrowthRate_Avana"], errors="coerce").to_numpy(dtype=np.float64)
        valid &= np.isfinite(gr)
        df_x["GrowthRate_Avana"] = gr
    elif arm_name == "Model1b_growth_multilib_z":
        grz = pd.to_numeric(sub_meta["GrowthRate_MultiLib_Z"], errors="coerce").to_numpy(dtype=np.float64)
        valid &= np.isfinite(grz)
        df_x["GrowthRate_MultiLib_Z"] = grz
    elif arm_name == "Model2_basal_media":
        med = sub_meta["BasalMediaFamily"].astype(str)
        valid &= (med != "Missing").to_numpy()
        df_x = df_x.loc[valid].reset_index(drop=True)
        med_v = collapse_rare_categories(med.loc[valid], min_count=5, other_label="Other")
        if med_v.nunique() >= 2:
            dummies = pd.get_dummies(med_v, prefix="media", drop_first=True, dtype=np.float64).reset_index(drop=True)
            df_x = pd.concat([df_x, dummies], axis=1)
        return df_x, valid, "ok"
    elif arm_name == "Model3_screen_library":
        lib = sub_meta["ScreenLibraryClass"].astype(str)
        valid &= (lib != "None").to_numpy()
        df_x = df_x.loc[valid].reset_index(drop=True)
        lib_v = collapse_rare_categories(lib.loc[valid], min_count=3, other_label="Other_lib")
        if lib_v.nunique() >= 2:
            dummies = pd.get_dummies(lib_v, prefix="lib", drop_first=True, dtype=np.float64).reset_index(drop=True)
            df_x = pd.concat([df_x, dummies], axis=1)
        return df_x, valid, "ok"
    elif arm_name == "Model4_combined_growth_media":
        gr = pd.to_numeric(sub_meta["GrowthRate_Avana"], errors="coerce").to_numpy(dtype=np.float64)
        med = sub_meta["BasalMediaFamily"].astype(str)
        valid &= np.isfinite(gr) & (med != "Missing").to_numpy()
        df_x = df_x.loc[valid].reset_index(drop=True)
        df_x["GrowthRate_Avana"] = gr[valid]
        med_v = collapse_rare_categories(med.loc[valid], min_count=5, other_label="Other")
        if med_v.nunique() >= 2:
            dummies = pd.get_dummies(med_v, prefix="media", drop_first=True, dtype=np.float64).reset_index(drop=True)
            df_x = pd.concat([df_x, dummies], axis=1)
        return df_x, valid, "ok"
    elif arm_name == "Model4b_orthogonal_full_chronos_prolif":
        pr = pd.to_numeric(sub_meta["ProlifIndex"], errors="coerce").to_numpy(dtype=np.float64)
        valid &= np.isfinite(pr)
        df_x["ProlifIndex"] = pr
    else:
        raise ValueError(f"Unsupported HLTH-20177 model arm: {arm_name!r}")

    return df_x.loc[valid].reset_index(drop=True), valid, "ok"


def run_q3a_hlth20177_ladder(
    chronos_df: pd.DataFrame,
    meta_df: pd.DataFrame,
    candidate_genes: Sequence[str],
    target_subtype: str = "HER2+",
    sensitivity_mode: str = "primary_inclusive",
    positive_controls: Sequence[str] = POSITIVE_CONTROLS_Q3A,
    n_perm: int = 10_000,
    seed: int = SEED,
) -> dict[str, Any]:
    """
    Execute the complete `Q3a` 5-model `HLTH-20177` essentiality ladder + orthogonal
    full-`Chronos` proliferation sensitivity for `target_subtype` vs. remaining annotated
    breast cancer lines, quarantining `positive_controls` (`ERBB2`, `PIK3CA`, `CDK4`, `ESR1`)
    strictly outside discovery BH-FDR.
    """
    chronos_norm = normalize_depmap_gene_columns(chronos_df)
    # Filter to cancer lines with Chronos data and known primary subtype
    c_ids = set(chronos_norm.index.astype(str))
    pool = meta_df[
        (~meta_df["is_non_cancerous"])
        & (meta_df["ModelID"].isin(c_ids))
        & (meta_df["subtype_primary"].isin(["HER2+", "TNBC", "Luminal"]))
    ].copy().reset_index(drop=True)

    if sensitivity_mode == "her2_pure":
        # Exclude HR+/HER2+ double-positive lines so HER2+ is strictly HR- pure
        pool = pool[~pool["is_hr_her2_double_pos"]].reset_index(drop=True)
    elif sensitivity_mode == "tnbc_basal_only":
        pool = pool[~pool["is_luminal_tnbc"]].reset_index(drop=True)

    target_mask = (pool["subtype_primary"] == target_subtype).to_numpy(dtype=bool)
    pool_mids = pool["ModelID"].tolist()

    ctrl_set = set(positive_controls)
    avail_cols = set(chronos_norm.columns)
    resolved_disc: list[str] = []
    for raw_g in candidate_genes:
        g_up = str(raw_g).strip()
        sym = g_up if g_up in avail_cols else AFK_TO_DEPMAP_ALIASES.get(g_up, g_up)
        if sym in avail_cols and sym not in ctrl_set and sym not in resolved_disc:
            resolved_disc.append(sym)
    disc_genes = resolved_disc
    ctrl_genes = [g for g in positive_controls if g in avail_cols]

    arms = (
        "Model0_unadjusted",
        "Model1a_growth_avana",
        "Model1b_growth_multilib_z",
        "Model2_basal_media",
        "Model3_screen_library",
        "Model4_combined_growth_media",
        "Model4b_orthogonal_full_chronos_prolif",
    )

    arm_diag_rows: list[dict[str, Any]] = []
    disc_rows: list[dict[str, Any]] = []
    ctrl_rows: list[dict[str, Any]] = []

    for arm_idx, arm_name in enumerate(arms):
        X_df, valid_mask, _ = _build_design_matrix_for_arm(pool, target_mask, arm_name)
        mids_arm = [m for m, keep in zip(pool_mids, valid_mask) if keep]
        n_arm = len(mids_arm)
        n_tgt = int(X_df["target_subtype"].sum()) if X_df is not None and n_arm > 0 else 0
        n_ref = n_arm - n_tgt

        if X_df is None or n_tgt < 3 or n_ref < 3:
            arm_diag_rows.append(
                {
                    "model_arm": arm_name,
                    "n_total": n_arm,
                    "n_target_subtype": n_tgt,
                    "n_reference": n_ref,
                    "res_df": 0,
                    "max_vif": np.nan,
                    "guardrail_status": "skipped_insufficient_subtype_n",
                }
            )
            continue

        passed, res_df, max_vif, _ = check_df_and_vif_guardrails(X_df)
        is_multicov = arm_name == "Model4_combined_growth_media"
        # Plan §3.3 Blocker 9 stopping rule: prohibit multi-covariate Model 4 if n_target < 15 or df/VIF fails
        if is_multicov and (n_tgt < 15 or not passed):
            arm_diag_rows.append(
                {
                    "model_arm": arm_name,
                    "n_total": n_arm,
                    "n_target_subtype": n_tgt,
                    "n_reference": n_ref,
                    "res_df": res_df,
                    "max_vif": max_vif,
                    "guardrail_status": "prohibited_small_n_or_vif",
                }
            )
            continue
        if not passed:
            arm_diag_rows.append(
                {
                    "model_arm": arm_name,
                    "n_total": n_arm,
                    "n_target_subtype": n_tgt,
                    "n_reference": n_ref,
                    "res_df": res_df,
                    "max_vif": max_vif,
                    "guardrail_status": "failed_df_or_vif_guardrail",
                }
            )
            continue

        arm_diag_rows.append(
            {
                "model_arm": arm_name,
                "n_total": n_arm,
                "n_target_subtype": n_tgt,
                "n_reference": n_ref,
                "res_df": res_df,
                "max_vif": max_vif,
                "guardrail_status": "passed",
            }
        )

        X_arr_full = X_df.to_numpy(dtype=np.float64)

        def _prepare_gene_design(fin_mask: np.ndarray) -> tuple[np.ndarray | None, int, int]:
            """Gate V2 HB-8: re-prune constant dummies & re-verify n_tgt>=15/df/VIF on per-gene finite subset."""
            if np.all(fin_mask):
                return X_arr_full, n_tgt, n_ref
            Xg = X_df.loc[fin_mask].reset_index(drop=True)
            n_t_g = int(Xg["target_subtype"].sum())
            n_r_g = int(len(Xg) - n_t_g)
            if n_t_g < 3 or n_r_g < 3:
                return None, n_t_g, n_r_g
            # Drop any constant/zero-variance nuisance column caused by missingness
            keep_cols = ["const", "target_subtype"] + [
                c for c in Xg.columns if c not in ("const", "target_subtype") and float(Xg[c].std(ddof=0)) > 1e-12
            ]
            Xg = Xg[keep_cols]
            ok_g, _, _, _ = check_df_and_vif_guardrails(Xg)
            if (is_multicov and n_t_g < 15) or (not ok_g):
                return None, n_t_g, n_r_g
            return Xg.to_numpy(dtype=np.float64), n_t_g, n_r_g

        # Fit discovery genes + BH-FDR strictly within discovery genes
        arm_disc_tmp: list[dict[str, Any]] = []
        for g_idx, gene in enumerate(disc_genes):
            y_all = pd.to_numeric(chronos_norm.loc[mids_arm, gene], errors="coerce").to_numpy(dtype=np.float64)
            fin = np.isfinite(y_all)
            Xg_arr, n_t_g, n_r_g = _prepare_gene_design(fin)
            if Xg_arr is None:
                continue
            stats_g = fit_hc3_ols_with_freedman_lane_perm(
                y_all[fin], Xg_arr, target_col_idx=1, n_perm=n_perm, seed=seed + arm_idx * 10_000 + g_idx
            )
            arm_disc_tmp.append(
                {
                    "model_arm": arm_name,
                    "target_subtype": target_subtype,
                    "sensitivity_mode": sensitivity_mode,
                    "gene_symbol": gene,
                    "is_positive_control": False,
                    "n_eval": int(np.sum(fin)),
                    "mean_chronos_target": float(np.mean(y_all[fin & (X_arr_full[:, 1] > 0.5)])),
                    "mean_chronos_rest": float(np.mean(y_all[fin & (X_arr_full[:, 1] < 0.5)])),
                    **stats_g,
                }
            )
        if arm_disc_tmp:
            p_hc3_arr = np.array([r["p_hc3"] for r in arm_disc_tmp], dtype=np.float64)
            p_perm_arr = np.array([r["p_perm_fl"] for r in arm_disc_tmp], dtype=np.float64)
            _, fdr_hc3, _, _ = multipletests(p_hc3_arr, method="fdr_bh")
            _, fdr_perm, _, _ = multipletests(p_perm_arr, method="fdr_bh")
            for r, fh, fp in zip(arm_disc_tmp, fdr_hc3, fdr_perm):
                r["fdr_hc3"] = float(fh)
                r["fdr_perm_fl"] = float(fp)
            disc_rows.extend(arm_disc_tmp)

        # Fit quarantined positive controls separately (never affecting discovery BH-FDR!)
        for g_idx, gene in enumerate(ctrl_genes):
            y_all = pd.to_numeric(chronos_norm.loc[mids_arm, gene], errors="coerce").to_numpy(dtype=np.float64)
            fin = np.isfinite(y_all)
            Xg_arr, _, _ = _prepare_gene_design(fin)
            if Xg_arr is None:
                continue
            stats_g = fit_hc3_ols_with_freedman_lane_perm(
                y_all[fin], Xg_arr, target_col_idx=1, n_perm=n_perm, seed=seed + 500_000 + arm_idx * 10_000 + g_idx
            )
            ctrl_rows.append(
                {
                    "model_arm": arm_name,
                    "target_subtype": target_subtype,
                    "sensitivity_mode": sensitivity_mode,
                    "gene_symbol": gene,
                    "is_positive_control": True,
                    "n_eval": int(np.sum(fin)),
                    "mean_chronos_target": float(np.mean(y_all[fin & (X_arr_full[:, 1] > 0.5)])),
                    "mean_chronos_rest": float(np.mean(y_all[fin & (X_arr_full[:, 1] < 0.5)])),
                    **stats_g,
                    "fdr_hc3": np.nan,
                    "fdr_perm_fl": np.nan,
                }
            )

    res_schema = {
        "model_arm": pl.Utf8,
        "target_subtype": pl.Utf8,
        "sensitivity_mode": pl.Utf8,
        "gene_symbol": pl.Utf8,
        "is_positive_control": pl.Boolean,
        "n_eval": pl.Int32,
        "mean_chronos_target": pl.Float64,
        "mean_chronos_rest": pl.Float64,
        "beta": pl.Float64,
        "se_hc3": pl.Float64,
        "t_hc3": pl.Float64,
        "p_hc3": pl.Float64,
        "p_perm_fl": pl.Float64,
        "fdr_hc3": pl.Float64,
        "fdr_perm_fl": pl.Float64,
    }
    return {
        "prefit_intersection_table": build_prefit_intersection_table(meta_df),
        "arm_diagnostics": pl.DataFrame(arm_diag_rows),
        "discovery_results": pl.DataFrame(disc_rows, schema=res_schema),
        "quarantined_controls": pl.DataFrame(ctrl_rows, schema=res_schema),
    }
