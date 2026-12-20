"""
Slice 6 — End-to-End Orchestrator (`src/run_pipeline.py`) with Atomic `fsync` Checkpoints,
Real Checkpoint Resume, Full Stage 0-6 Wiring (Gate V2 HB-5), & `repro.json`.

Supports:
  - `--mode smoke`: Fast local end-to-end dry-run exercising ALL 7 slices (Slices 0-6) on
    real Stage 4/5 artifacts + the 100-row AFK smoke slice into `results/smoke/`.
  - `--mode full`: Full Stage 6 execution (targeted for Qualia Max with the full `1.5 GB`
    AFK FTP CSV) into `results/`, with per-stage atomic `tmp -> fsync -> os.replace`
    checkpoints, automatic resume on pod restart (`--force` to override), peak RSS tracking,
    and `repro.json` generation.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import platform
import resource
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import pandas as pd
import polars as pl
from scipy import stats

from src import CACHE_DIR, PROCESSED_DIR, RAW_DIR, SEED
from src.audit_q1b import (
    assign_kinase_study_frequency_bins,
    audit_ghost_kinases_linear_fpkm,
    audit_mechanistic_failure_modes,
    audit_pu_aware_calibration,
    audit_py_and_catalog_coverage_gap,
    detect_directional_primed_sites,
    fetch_afdb_plddt_cached,
)
from src.batch_audit import (
    combat_unsupervised,
    compute_wu2011_protein_residuals,
    leek_batch_audit,
)
from src.benchmark_q1a import (
    build_q1a_exclusion_sets,
    build_q1a_strata,
    compute_retrieval_metrics,
    evaluate_benchmarkin_perturbation_auroc,
    evaluate_signor4_post_may2023_stratum4a,
    load_benchmarkin_st_perturbations,
    map_gps6_mouse_orthologs_to_human,
    paired_substrate_cluster_bootstrap,
)
from src.context_fusion_q1c import (
    build_q1c_feature_tensor,
    compute_within_subtype_coregulation_features,
    evaluate_model_ladder_cv,
    fit_final_q1c_posteriors,
    load_q1c_train_state,
    run_hub_fingerprinting_negative_control,
    save_q1c_train_state,
)
from src.dark_kinome_q2b import run_ksea_permutations, run_q2b_coprimary_ksea
from src.dark_sites_q2a import build_subtype_contrast_masks, identify_dark_sites, run_q2a_dual_contrasts
from src.depmap_q3a import AFK_TO_DEPMAP_ALIASES, build_depmap_breast_metadata, run_q3a_hlth20177_ladder
from src.druggability_q3b import (
    assemble_q3b_druggability_tables,
    build_reference_controls_csv,
    fetch_chembl_activities_for_target,
    fetch_chembl_human_kinome_target_ids,
    fetch_chembl_molecule_kinome_offtargets,
    fetch_chembl_molecules_batch,
    fetch_chembl_target_for_uniprot,
    load_broad_hub_secondary_metadata,
    prefilter_clean_molecule_ids,
)
from src.io_harmonize import (
    AFK_TO_CPTAC_ALIASES,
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
from src.pssm_johnson import load_johnson2023_pssms, score_windows_johnson2023
from src.stability_q2c import (
    run_decoupled_patient_bootstrap_q2c,
    run_parsimonious_confounder_sensitivity_q2c,
)
from src.stream_afk import parse_afk_kinase_metadata, stream_afk_scores

REPO_ROOT = Path(__file__).resolve().parent.parent


def atomic_write_json(path: Path, payload: Any) -> None:
    """Write JSON atomically via temp file + flush + `os.fsync` + `os.replace`."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    text = json.dumps(payload, indent=2, default=str) + "\n"
    with tmp.open("w", encoding="utf-8") as fh:
        fh.write(text)
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp, path)


def atomic_write_csv(path: Path, df: pl.DataFrame) -> None:
    """Write Polars DataFrame to CSV atomically with `fsync`."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    csv_bytes = df.write_csv().encode("utf-8")
    with tmp.open("wb") as fh:
        fh.write(csv_bytes)
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp, path)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _git_head_sha() -> str:
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=str(REPO_ROOT), stderr=subprocess.DEVNULL, text=True
        ).strip()
        return out
    except Exception:
        return "unknown"


def _peak_rss_mb() -> float:
    return float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss) / 1024.0


def _installed_pkg_versions() -> dict[str, str]:
    import importlib.metadata as im

    pkgs = [
        "numpy",
        "pandas",
        "polars",
        "pyarrow",
        "scipy",
        "statsmodels",
        "scikit-learn",
        "openpyxl",
        "rdata",
        "rdkit",
        "pytest",
        "requests",
    ]
    out: dict[str, str] = {}
    for p in pkgs:
        try:
            out[p] = im.version(p)
        except Exception:
            out[p] = "not_installed"
    return out


def _extract_afk_checksums_streaming(afk_csv: Path) -> dict[str, str]:
    """Low-RAM single-pass scan extracting `{substrate_accession: substrate_sequence_checksum}`."""
    checksums: dict[str, str] = {}
    with afk_csv.open("r", encoding="utf-8", newline="") as fh:
        reader = csv.reader(fh)
        header = next(reader)
        idx_acc = header.index("substrate_accession")
        idx_md5 = header.index("substrate_sequence_checksum")
        for row in reader:
            if not row:
                continue
            acc = row[idx_acc].strip()
            if acc and acc not in checksums:
                checksums[acc] = row[idx_md5].strip()
    return checksums


def _extract_10mer_window(seq: str, pos_1based: int, aa_expected: str) -> str | None:
    """Extract exact Johnson 2023 10-mer (`-5..+4`) padded with `_` at protein termini."""
    if not seq or pos_1based < 1 or pos_1based > len(seq):
        return None
    idx0 = pos_1based - 1
    if seq[idx0].upper() != aa_expected.upper():
        return None
    chars: list[str] = []
    for offset in range(-5, 5):
        j = idx0 + offset
        chars.append(seq[j].upper() if 0 <= j < len(seq) else "_")
    return "".join(chars)


def _compute_subtype_kinase_expression_masks(
    kinase_accessions: Sequence[str],
    afk_meta_df: pl.DataFrame,
    fpkm_lin_df: pd.DataFrame,
    prot_df: pd.DataFrame,
    clinical_df: pl.DataFrame,
    contrast_masks_by_sample: dict[str, np.ndarray],
    sample_cols: Sequence[str],
    fpkm_thr: float = 1.0,
    prev_thr: float = 0.10,
) -> dict[str, np.ndarray]:
    """
    Gate V2 HB-5 #5: Compute subtype-specific linear-FPKM (`>= 1.0` in `>= 10%` of subtype
    tumors OR detected in subtype global proteome) expression masks for every Q2 subtype contrast.
    """
    acc_to_name = dict(zip(afk_meta_df["kinase_accession"].to_list(), afk_meta_df["kinase_name"].to_list()))
    avail_m = set(fpkm_lin_df.index)
    avail_p = set(prot_df.index)
    n_k = len(kinase_accessions)

    out_masks: dict[str, np.ndarray] = {}
    for cname, smask in contrast_masks_by_sample.items():
        sub_samples = [s for s, keep in zip(sample_cols, smask) if keep]
        m_cols = [s for s in sub_samples if s in fpkm_lin_df.columns]
        p_cols = [s for s in sub_samples if s in prot_df.columns]
        expr_k = np.zeros(n_k, dtype=bool)
        for j, acc in enumerate(kinase_accessions):
            name = acc_to_name[acc]
            sym_m = name if name in avail_m else AFK_TO_CPTAC_ALIASES.get(name, "")
            sym_p = name if name in avail_p else AFK_TO_CPTAC_ALIASES.get(name, "")
            mrna_ok = False
            if sym_m in avail_m and m_cols:
                vals = fpkm_lin_df.loc[sym_m, m_cols].to_numpy(dtype=np.float64)
                mrna_ok = bool(np.mean(vals >= fpkm_thr) >= prev_thr)
            prot_ok = False
            if sym_p in avail_p and p_cols:
                pvals = prot_df.loc[sym_p, p_cols].to_numpy(dtype=np.float64)
                prot_ok = bool(np.any(np.isfinite(pvals)))
            expr_k[j] = mrna_ok or prot_ok
        out_masks[cname] = expr_k
    return out_masks


ADJUSTED_Q3A_MODEL_ARMS: frozenset[str] = frozenset(
    {
        "Model1a_growth_avana",
        "Model1b_growth_multilib_z",
        "Model2_basal_media",
        "Model4_combined_growth_media",
        "Model4b_orthogonal_full_chronos_prolif",
    }
)


def select_surviving_q3b_kinases(
    ksea_all_df: pl.DataFrame,
    q3a_all_df: pl.DataFrame,
    afk_meta_df: pl.DataFrame,
    max_kinases: int = 25,
) -> list[tuple[str, str]]:
    """
    Gate V2 HB-5G: Deterministically select surviving kinases from Stage 4 Q2b + Stage 5 Q3a:
      1. Reverse-maps all 9 `AFK_TO_DEPMAP_ALIASES` (`GRK2 -> ADRBK1 -> P25098`, etc.) so
         adjusted DepMap hits on aliased kinases are NEVER silently dropped.
      2. Filters `q3a_all_df` strictly to HLTH-20177-adjusted model arms (`ADJUSTED_Q3A_MODEL_ARMS`),
         strictly EXCLUDING `Model0_unadjusted`-only false positives!
      3. Prioritizes: (a) Q2b `sig_both_fdr_005` (`tau == 0.25`, by `|ksea_z|` desc),
         (b) Q3a adjusted `fdr_perm_fl < 0.05` (`beta < 0`), then (c) Q3a adjusted nominal
         `p_perm_fl < 0.05` (`beta < 0`). Falls back to top-10 eligible Q2b `|ksea_z|` only if empty.
    """
    acc_to_name = dict(zip(afk_meta_df["kinase_accession"].to_list(), afk_meta_df["kinase_name"].to_list()))
    name_to_acc = {v: k for k, v in acc_to_name.items()}
    for afk_sym, depmap_sym in AFK_TO_DEPMAP_ALIASES.items():
        if afk_sym in name_to_acc:
            name_to_acc[depmap_sym] = name_to_acc[afk_sym]

    surv_accs: list[str] = []
    if ksea_all_df.height > 0:
        q2b_hits = ksea_all_df.filter(
            (pl.col("tau") == 0.25) & pl.col("sig_both_fdr_005")
        ).sort(pl.col("ksea_z").abs(), descending=True)
        for acc in q2b_hits["kinase_accession"].to_list():
            if acc in acc_to_name and acc not in surv_accs:
                surv_accs.append(acc)

    if q3a_all_df.height > 0:
        adj_base = q3a_all_df.filter(
            (~pl.col("is_positive_control"))
            & pl.col("model_arm").is_in(list(ADJUSTED_Q3A_MODEL_ARMS))
            & (pl.col("beta") < 0.0)
        )
        # Tier 1: FDR < 0.05 on adjusted arms
        q3a_fdr = adj_base.filter(pl.col("fdr_perm_fl") < 0.05).sort("fdr_perm_fl")
        for gsym in q3a_fdr["gene_symbol"].to_list():
            acc = name_to_acc.get(str(gsym))
            if acc and acc not in surv_accs:
                surv_accs.append(acc)
        # Tier 2: Nominal p < 0.05 on adjusted arms
        q3a_nom = adj_base.filter(pl.col("p_perm_fl") < 0.05).sort("p_perm_fl")
        for gsym in q3a_nom["gene_symbol"].to_list():
            acc = name_to_acc.get(str(gsym))
            if acc and acc not in surv_accs:
                surv_accs.append(acc)

    if not surv_accs and ksea_all_df.height > 0:
        top_z = ksea_all_df.filter((pl.col("tau") == 0.25) & pl.col("is_eligible")).sort(
            pl.col("ksea_z").abs(), descending=True
        )
        surv_accs = [a for a in dict.fromkeys(top_z["kinase_accession"].to_list()) if a in acc_to_name][:10]

    return [(acc, acc_to_name[acc]) for acc in surv_accs[:max_kinases]]


def _execute_stage6_q3b(
    res_dir: Path,
    mode: str,
    ksea_all_df: pl.DataFrame,
    q3a_all_df: pl.DataFrame,
    afk_meta_df: pl.DataFrame,
    kinase_accs: Sequence[str],
    allow_network: bool = True,
) -> tuple[dict[str, Any], list[Path], float]:
    """
    Shared Stage 6 (Q3b) executor used by both full `run_pipeline` and surgical `run_stage6_only`.
    Writes ONLY `q3b_inhibitor_shortlist.csv`, `q3b_selectivity_audit.csv`, and
    `q3b_excluded_compounds_log.csv` (plus `data/processed/reference_controls.csv`).
    """
    t6 = time.perf_counter()
    p_q3b_short = res_dir / "q3b_inhibitor_shortlist.csv"
    p_q3b_sel = res_dir / "q3b_selectivity_audit.csv"
    p_q3b_excl = res_dir / "q3b_excluded_compounds_log.csv"

    broad_drugs = RAW_DIR / "broad_hub/repurposing_drugs_20200324.txt"
    broad_samples = RAW_DIR / "broad_hub/repurposing_samples_20200324.txt"
    ref_ctrl_df = build_reference_controls_csv(
        broad_drugs,
        broad_samples,
        out_csv=PROCESSED_DIR / "reference_controls.csv",
        allow_network=allow_network,
    )
    broad_lookups = load_broad_hub_secondary_metadata(broad_drugs, broad_samples)

    if mode == "smoke":
        query_kinases = [("P31749", "AKT1")]
    else:
        # Gate V2 HB-5G: Adjusted-only arms + reverse-mapped DepMap aliases (`GRK2 -> ADRBK1`, etc.)!
        query_kinases = select_surviving_q3b_kinases(ksea_all_df, q3a_all_df, afk_meta_df, max_kinases=25)

    all_acts: list[dict[str, Any]] = []
    tid_to_name: dict[str, str] = {}
    for acc, kname in query_kinases:
        tid = fetch_chembl_target_for_uniprot(acc, allow_network=allow_network)
        if tid:
            tid_to_name[tid] = kname
            acts = fetch_chembl_activities_for_target(
                tid,
                max_nm=1000.0,
                max_pages=1 if mode == "smoke" else None,
                allow_network=allow_network,
            )
            all_acts.extend(acts[:80] if mode == "smoke" else acts)

    mol_ids = sorted({a["molecule_chembl_id"] for a in all_acts})
    mols_map = fetch_chembl_molecules_batch(mol_ids, allow_network=allow_network)

    # Gate V2 HB-5A & W-NEW-1: Pre-filter RDKit/route/PAINS clean candidates BEFORE choosing sel_mol_ids,
    # resolve exact human SINGLE PROTEIN kinome_target_ids, and stamp unqueried molecules as `not_audited`!
    clean_mol_ids_by_potency, _ = prefilter_clean_molecule_ids(all_acts, mols_map, broad_lookups)
    if mode == "smoke":
        # Audit top-8 MOST POTENT clean molecules (guarantees STAUROSPORINE is audited cleanly!)
        sel_mol_ids = clean_mol_ids_by_potency[:8]
    else:
        clinical_mids = [
            m for m in clean_mol_ids_by_potency if float((mols_map.get(m) or {}).get("max_phase") or 0.0) >= 1.0
        ]
        top_potent = clean_mol_ids_by_potency[:150]
        sel_mol_ids = sorted(set(clinical_mids) | set(top_potent))

    kinome_target_ids = fetch_chembl_human_kinome_target_ids(
        afk_accessions=kinase_accs, allow_network=allow_network
    )
    offtarget_pool = fetch_chembl_molecule_kinome_offtargets(
        sel_mol_ids,
        max_nm=10000.0,
        kinome_target_ids=kinome_target_ids if kinome_target_ids else None,
        allow_network=allow_network,
    )
    kinome_activity_pool = list(all_acts) + list(offtarget_pool)

    q3b_tables = assemble_q3b_druggability_tables(
        activities=all_acts,
        molecules_by_id=mols_map,
        broad_lookups=broad_lookups,
        target_to_kinase_name=tid_to_name,
        all_kinome_activities=kinome_activity_pool,
        audited_molecule_ids=set(sel_mol_ids),
    )
    cand_df = q3b_tables["candidate_compounds"]
    sel_audit_df = cand_df.select(
        [
            "kinase_name",
            "target_chembl_id",
            "molecule_chembl_id",
            "pref_name",
            "chembl_max_phase",
            "withdrawn_flag",
            "best_potency_nm",
            "is_left_censored",
            "assay_type",
            "n_distinct_docs",
            "is_unknown_origin_assay",
            "brenk_alerts",
            "moa_class",
            "clinical_caveat_flag",
            "is_demoted_caveat",
            "selectivity_audited",
            "n_offtarget_kinases_within_10x",
            "selectivity_ratio_10x",
            "selectivity_tier",
        ]
    )
    atomic_write_csv(p_q3b_short, cand_df)
    atomic_write_csv(p_q3b_sel, sel_audit_df)
    atomic_write_csv(p_q3b_excl, q3b_tables["excluded_compounds_log"])

    clin_df = cand_df.filter(pl.col("chembl_max_phase") >= 1.0)
    summary = {
        "n_reference_controls_pinned": int(ref_ctrl_df.height),
        "n_kinases_queried": len(query_kinases),
        "n_kinome_single_protein_targets_cached": len(kinome_target_ids),
        "n_potent_activities": len(all_acts),
        "n_molecules_selectivity_audited": len(sel_mol_ids),
        "n_offtarget_kinome_records_fetched": len(offtarget_pool),
        "n_clean_candidates": int(cand_df.height),
        "n_clinical_candidates": int(clin_df.height),
        "n_clinical_verified_no_demote": int(clin_df.filter(~pl.col("is_demoted_caveat")).height),
        "n_clinical_demoted_caveat": int(clin_df.filter(pl.col("is_demoted_caveat")).height),
        "n_excluded_logged": int(q3b_tables["excluded_compounds_log"].height),
    }
    return summary, [p_q3b_short, p_q3b_sel, p_q3b_excl], time.perf_counter() - t6


def run_stage6_only(
    mode: str = "full",
    out_dir: Path | None = None,
    allow_network: bool = True,
) -> dict[str, Any]:
    """
    Gate V3 HB-V3-1 surgical Stage 6-only re-run:
    Recomputes ONLY Stage 6 (`Q3b`) locally from existing `q2b_dark_kinome_ksea.csv`,
    `q3a_essentiality_ladder.csv`, `afk_predicted_kinase_metadata.csv`, and `broad_hub/`
    (never requiring the 1.5 GB AFK CSV and never altering Stages 0–5 outputs).
    Preserves all untouched Stage 0–5 SHA-256 hashes in `repro.json` verbatim while
    updating ONLY Stage 6 outputs, `stage6_q3b.done.json`, and `dataset_manifest_sha256`.
    """
    res_dir = out_dir if out_dir is not None else (REPO_ROOT / ("results/smoke" if mode == "smoke" else "results"))
    ckpt_path = res_dir / "checkpoints/stage6_q3b.done.json"
    repro_path = res_dir / "repro.json"

    ksea_all_df = pl.read_csv(res_dir / "q2b_dark_kinome_ksea.csv")
    q3a_all_df = pl.read_csv(res_dir / "q3a_essentiality_ladder.csv")
    kinase_accs, afk_meta_df = parse_afk_kinase_metadata(RAW_DIR / "afk/afk_predicted_kinase_metadata.csv")

    s6_summary, s6_paths, dt6 = _execute_stage6_q3b(
        res_dir=res_dir,
        mode=mode,
        ksea_all_df=ksea_all_df,
        q3a_all_df=q3a_all_df,
        afk_meta_df=afk_meta_df,
        kinase_accs=kinase_accs,
        allow_network=allow_network,
    )
    atomic_write_json(
        ckpt_path,
        {
            "stage": "stage6_q3b",
            "mode": mode,
            "seed": SEED,
            "elapsed_sec": round(dt6, 3),
            "peak_rss_mb": round(_peak_rss_mb(), 2),
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "summary": s6_summary,
        },
    )

    # Preserve existing repro.json verbatim for Stages 0-5; update ONLY Stage 6 & dataset_manifest_sha256
    repro = json.loads(repro_path.read_text(encoding="utf-8")) if repro_path.exists() else {
        "project": "alphafold-kinome-brca",
        "mode": mode,
        "seed": SEED,
        "outputs": {},
        "stage_timings_sec": {},
    }
    repro["stage6_refresh_git_head_sha"] = _git_head_sha()
    repro["stage6_refresh_timestamp_utc"] = datetime.now(timezone.utc).isoformat()
    repro["dataset_manifest_sha256"] = sha256_file(REPO_ROOT / "data/dataset_manifest.json")
    repro.setdefault("stage_timings_sec", {})["stage6_q3b"] = round(dt6, 3)
    outputs_map = repro.setdefault("outputs", {})
    for p in list(s6_paths) + [ckpt_path]:
        rel = str(p.relative_to(REPO_ROOT) if p.is_relative_to(REPO_ROOT) else p)
        outputs_map[rel] = {
            "bytes": p.stat().st_size,
            "sha256": sha256_file(p),
        }
    atomic_write_json(repro_path, repro)
    return repro


def _build_truth_matrix_for_stratum(
    stratum_df: pl.DataFrame,
    site_keys: Sequence[tuple[str, int, str]],
    kinase_accessions: Sequence[str],
) -> np.ndarray:
    s_to_i = {k: i for i, k in enumerate(site_keys)}
    k_to_j = {k: j for j, k in enumerate(kinase_accessions)}
    mat = np.zeros((len(site_keys), len(kinase_accessions)), dtype=bool)
    for r in stratum_df.iter_rows(named=True):
        ri = s_to_i.get((str(r["substrate_accession"]), int(r["residue_number"]), str(r["residue_type"]).upper()))
        cj = k_to_j.get(str(r["kinase_accession"]))
        if ri is not None and cj is not None:
            mat[ri, cj] = True
    return mat


def run_pipeline(
    mode: str = "smoke",
    out_dir: Path | None = None,
    allow_network: bool = True,
    force: bool = False,
) -> dict[str, Any]:
    """
    Execute the complete 7-slice computational oncology pipeline (`smoke` or `full`),
    writing atomic per-stage `fsync` checkpoints, supporting real checkpoint resume
    (`force=False` skips completed stages & reloads persisted caches), and writing `repro.json`.
    """
    if mode not in ("smoke", "full"):
        raise ValueError(f"Unsupported mode: {mode!r}")

    t_start = time.perf_counter()
    res_dir = out_dir if out_dir is not None else (REPO_ROOT / ("results/smoke" if mode == "smoke" else "results"))
    res_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir = res_dir / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    cache_dir = res_dir / "stage_cache"
    cache_dir.mkdir(parents=True, exist_ok=True)

    stage_timings: dict[str, float] = {}
    resumed_stages: list[str] = []
    outputs_written: list[Path] = []

    def _ckpt_path(stage_name: str) -> Path:
        return ckpt_dir / f"{stage_name}.done.json"

    def _is_done(stage_name: str, required_files: Sequence[Path]) -> bool:
        if force:
            return False
        return _ckpt_path(stage_name).exists() and all(p.exists() for p in required_files)

    def _load_ckpt_elapsed(stage_name: str) -> float:
        """Gate V2 W-NEW-2: Preserve original stage elapsed_sec from `.done.json` on resume."""
        try:
            data = json.loads(_ckpt_path(stage_name).read_text(encoding="utf-8"))
            return float(data.get("elapsed_sec", 0.0))
        except Exception:
            return 0.0

    def _record_ckpt(stage_name: str, summary: dict[str, Any], dt: float) -> None:
        stage_timings[stage_name] = round(dt, 3)
        p = _ckpt_path(stage_name)
        atomic_write_json(
            p,
            {
                "stage": stage_name,
                "mode": mode,
                "seed": SEED,
                "elapsed_sec": round(dt, 3),
                "peak_rss_mb": round(_peak_rss_mb(), 2),
                "timestamp_utc": datetime.now(timezone.utc).isoformat(),
                "summary": summary,
            },
        )
        outputs_written.append(p)

    # Always load fast reference tables needed across multiple stages
    tar_path = RAW_DIR / "cptac_brca/brca_cptac_2020.tar.gz"
    pdc_tsv = RAW_DIR / "cptac_brca/CPTAC2_Breast_Prospective_Collection_BI_Phosphoproteome.phosphosite.tmt10.tsv"
    kinase_accs, afk_meta_df = parse_afk_kinase_metadata(RAW_DIR / "afk/afk_predicted_kinase_metadata.csv")
    uniprot_idx = load_uniprot_fasta(RAW_DIR / "uniprot/uniprot_human_reviewed_isoforms.fasta.gz")
    clin_df = load_cptac_clinical(tar_path)
    fpkm_lin_df, _, _ = load_cptac_mrna_linear_fpkm(tar_path, afk_meta_df)
    prot_df, gene_to_refseqs, _ = load_cptac_protein_abundance(tar_path, afk_meta_df)
    jmap_df = build_johnson303_uniprot_map(
        moesm3_xlsx=RAW_DIR / "johnson2023/41586_2022_5575_MOESM3_ESM.xlsx",
        moesm4_xlsx=RAW_DIR / "johnson2023/41586_2022_5575_MOESM4_ESM.xlsx",
        afk_meta_csv=RAW_DIR / "afk/afk_predicted_kinase_metadata.csv",
        out_csv=PROCESSED_DIR / "johnson303_to_uniprot.csv",
    )
    op_df = load_omnipath_ground_truth(RAW_DIR / "ground_truth/omnipath_enzsub_human.tsv")
    signor4_df, _, signor_delta = load_signor4_and_phosphosignor_delta(
        RAW_DIR / "ground_truth/signor4_human.tsv",
        RAW_DIR / "ground_truth/phosphosignor_v1_all.tsv",
    )
    gps6_df, gps6_stats = load_gps6_expanded_exclusions(
        RAW_DIR / "leakage_control/gps6_pmc10320111_supp.zip", afk_meta_df, jmap_df, uniprot_idx
    )
    sugi_df, sugi_stats = load_sugiyama2019_exclusions(
        xlsx_path=RAW_DIR / "leakage_control/sugiyama2019_MOESM3_ESM.xlsx",
        uniprot_index=uniprot_idx,
        afk_meta_df=afk_meta_df,
        johnson_map_df=jmap_df,
    )

    afk_csv = (
        RAW_DIR / "afk/afk_phosphosite_kinase_prediction_score_smoke100.csv"
        if mode == "smoke"
        else RAW_DIR / "afk/afk_phosphosite_kinase_prediction_score.csv"
    )
    if not afk_csv.exists():
        raise FileNotFoundError(f"Required AFK CSV missing for mode={mode}: {afk_csv}")

    # =========================================================================
    # STAGE 0: Harmonization (with AFK MD5 Check + W-2 Dedup) & AFK Streaming
    # =========================================================================
    s0_meta_pq = cache_dir / "stage0_site_meta.parquet"
    s0_quant_pq = cache_dir / "stage0_phospho_quant.parquet"
    s0_afk_sum_pq = cache_dir / "stage0_afk_summary.parquet"
    s0_afk_sel_pq = cache_dir / "stage0_afk_sel.parquet"
    s0_afk_mat_npz = cache_dir / "stage0_afk_mat.npz"

    if _is_done("stage0_harmonize", [s0_meta_pq, s0_quant_pq, s0_afk_sum_pq, s0_afk_sel_pq, s0_afk_mat_npz]):
        resumed_stages.append("stage0_harmonize")
        stage_timings["stage0_harmonize"] = _load_ckpt_elapsed("stage0_harmonize")
        outputs_written.append(_ckpt_path("stage0_harmonize"))
        site_meta_df = pl.read_parquet(s0_meta_pq)
        phospho_df = pd.read_parquet(s0_quant_pq)
        afk_summary_df = pl.read_parquet(s0_afk_sum_pq)
        afk_sel_df = pl.read_parquet(s0_afk_sel_pq)
        afk_mat = np.load(s0_afk_mat_npz)["scores"]
    else:
        t0 = time.perf_counter()
        # Gate V2 HB-5 #1: Extract AFK checksums FIRST so harmonize_cptac_phosphosites runs MD5 + UniSave!
        afk_checksums = _extract_afk_checksums_streaming(afk_csv)
        raw_site_meta, raw_phospho_df, site_attrition = harmonize_cptac_phosphosites(
            tar_path=tar_path,
            pdc_phospho_tsv=pdc_tsv,
            uniprot_index=uniprot_idx,
            gene_to_refseqs=gene_to_refseqs,
            afk_checksums=afk_checksums,
            allow_unisave_network=allow_network,
        )
        # Gate V2 W-2: Deterministic duplicate UniProt coordinate collapsing
        site_meta_df, phospho_df, n_dup_collapsed = deduplicate_cptac_uniprot_sites(raw_site_meta, raw_phospho_df)

        target_sites = None
        n_benchmarkin_union_sites = 0
        if mode == "full":
            st_mapped = site_meta_df.filter(
                pl.col("is_localized_single") & pl.col("is_st") & pl.col("uniprot_accession").is_not_null()
            )
            cptac_target_set = set(
                zip(
                    st_mapped["uniprot_accession"].to_list(),
                    st_mapped["residue_number"].to_list(),
                    st_mapped["residue_type"].to_list(),
                )
            )
            # Gate V2 HB-5D: Union ALL benchmarKIN S/T sites into target_sites so AFK_372 & Johnson 2023
            # are evaluated symmetrically on the exact matched benchmarKIN ∩ AFK intersection!
            pert_df_s0, _ = load_benchmarkin_st_perturbations(RAW_DIR / "benchmarkin", afk_meta_df, uniprot_idx)
            bench_target_set = set(
                zip(
                    pert_df_s0["substrate_accession"].astype(str).tolist(),
                    pert_df_s0["residue_number"].astype(int).tolist(),
                    pert_df_s0["residue_type"].astype(str).str.upper().tolist(),
                )
            )
            target_sites = cptac_target_set | bench_target_set
            n_benchmarkin_union_sites = len(bench_target_set - cptac_target_set)
        afk_summary_df, afk_mat, afk_sel_df = stream_afk_scores(
            afk_csv, kinase_accs, target_sites=target_sites
        )
        site_meta_df.write_parquet(s0_meta_pq)
        phospho_df.to_parquet(s0_quant_pq)
        afk_summary_df.write_parquet(s0_afk_sum_pq)
        afk_sel_df.write_parquet(s0_afk_sel_pq)
        np.savez_compressed(s0_afk_mat_npz, scores=afk_mat)

        _record_ckpt(
            "stage0_harmonize",
            {
                "n_cptac_tumors": int(clin_df.height),
                "site_attrition": site_attrition,
                "duplicate_uniprot_sites_collapsed": int(n_dup_collapsed),
                "afk_checksums_loaded": len(afk_checksums),
                "benchmarkin_extra_sites_unioned": int(n_benchmarkin_union_sites),
                "afk_rows_streamed": int(afk_summary_df.height),
                "afk_matrix_shape": list(afk_mat.shape),
                "gps6_stats": gps6_stats,
                "sugi_stats": sugi_stats,
                "signor_delta": signor_delta,
            },
            time.perf_counter() - t0,
        )

    st_meta = site_meta_df.filter(
        pl.col("is_localized_single") & pl.col("is_st") & pl.col("uniprot_accession").is_not_null()
    )
    eval_meta_s1 = (
        st_meta.unique(subset=["gene_symbol"], maintain_order=True).head(300)
        if mode == "smoke"
        else st_meta
    )
    eval_ids_s1 = eval_meta_s1["entity_stable_id"].to_list()

    # =========================================================================
    # STAGE 1: Pre- & Post-ComBat Leek Audit, Unsupervised ComBat (All122 & N115) & Wu 2011
    # =========================================================================
    p_leek = res_dir / "q2a_leek_batch_audit.json"
    s1_combat_pq = cache_dir / "stage1_combat_all122.parquet"
    s1_wu_pq = cache_dir / "stage1_wu_resid.parquet"

    if _is_done("stage1_batch_audit", [p_leek, s1_combat_pq, s1_wu_pq]):
        resumed_stages.append("stage1_batch_audit")
        stage_timings["stage1_batch_audit"] = _load_ckpt_elapsed("stage1_batch_audit")
        outputs_written.extend([p_leek, _ckpt_path("stage1_batch_audit")])
        combat_df = pd.read_parquet(s1_combat_pq)
        wu_resid_df = pd.read_parquet(s1_wu_pq)
    else:
        t1 = time.perf_counter()
        phospho_s1 = phospho_df.loc[eval_ids_s1]
        n_perm_leek = 500 if mode == "smoke" else 10_000
        leek_pre = leek_batch_audit(phospho_s1, clin_df, n_permutations=n_perm_leek, seed=SEED)

        clin_pd_s1 = clin_df.to_pandas().set_index("SAMPLE_ID")
        tmt_plex_series = clin_pd_s1.reindex(list(phospho_s1.columns))["TMT_PLEX_STR"]
        combat_df, combat_diag_all = combat_unsupervised(
            phospho_s1, tmt_plex_series, multiplex_mode="average_constituent_plexes"
        )
        combat_n115_df, combat_diag_n115 = combat_unsupervised(
            phospho_s1, tmt_plex_series, multiplex_mode="exclude"
        )
        # Gate V2 HB-5 #2: Post-ComBat Leek audit on BOTH all-122 and single-plex n=115!
        leek_post_all = leek_batch_audit(combat_df, clin_df, n_permutations=n_perm_leek, seed=SEED + 1)
        leek_post_n115 = leek_batch_audit(combat_n115_df, clin_df, n_permutations=n_perm_leek, seed=SEED + 2)

        site_to_gene_s1 = dict(zip(eval_ids_s1, eval_meta_s1["gene_symbol"].to_list()))
        wu_resid_df, _ = compute_wu2011_protein_residuals(combat_df, site_to_gene_s1, prot_df)

        atomic_write_json(
            p_leek,
            {
                "pre_combat": leek_pre,
                "post_combat_all122": leek_post_all,
                "post_combat_single_plex_n115": leek_post_n115,
                "combat_diag_all122": combat_diag_all,
                "combat_diag_single_plex_n115": combat_diag_n115,
            },
        )
        combat_df.to_parquet(s1_combat_pq)
        wu_resid_df.to_parquet(s1_wu_pq)
        outputs_written.append(p_leek)
        _record_ckpt(
            "stage1_batch_audit",
            {
                "n_sites_audited": int(len(phospho_s1)),
                "combat_diag_all122": combat_diag_all,
                "combat_diag_single_plex_n115": combat_diag_n115,
                "n_wu2011_residualized": int(len(wu_resid_df)),
            },
            time.perf_counter() - t1,
        )

    # Shared mouse-ortholog + strata objects needed by Stage 2, 3, 4
    mouse_h_df, mouse_stats = map_gps6_mouse_orthologs_to_human(
        gps6_df,
        uniprot_idx,
        cache_path=CACHE_DIR / "gps6_mouse_uniprot.parquet",
        allow_network=allow_network,
    )
    pair_excl, site_excl = build_q1a_exclusion_sets(gps6_df, mouse_h_df, sugi_df)
    cptac_st_set = set(
        zip(
            st_meta["uniprot_accession"].to_list(),
            st_meta["residue_number"].to_list(),
            st_meta["residue_type"].to_list(),
        )
    )
    strata = build_q1a_strata(op_df, cptac_st_set, set(kinase_accs), pair_excl, site_excl)
    afk_catalog_set = set(
        zip(
            afk_summary_df["substrate_accession"].to_list(),
            afk_summary_df["unp_residue_number"].to_list(),
            afk_summary_df["unp_residue_name"].to_list(),
        )
    )
    j_model = load_johnson2023_pssms(
        RAW_DIR / "johnson2023/41586_2022_5575_MOESM4_ESM.xlsx",
        PROCESSED_DIR / "johnson303_to_uniprot.csv",
    )

    # =========================================================================
    # STAGE 2: Johnson 2023 PSSM, Q1a 4-Stratum Benchmark, Stratum 3b/4a/4b & Q1b Audits
    # =========================================================================
    p_q1a_metrics = res_dir / "q1a_stratum_metrics.csv"
    p_q1a_s3b = res_dir / "q1a_stratum3b_groups_and_bins.csv"
    p_q1a_boot = res_dir / "q1a_bootstrap_ci.json"
    p_q1a_s4a = res_dir / "q1a_stratum4a_signor_micro.json"
    p_q1a_bench = res_dir / "q1a_benchmarkin_sensitivity.csv"
    p_q1b_tier = res_dir / "q1b_trust_tier_calibration.csv"
    p_q1b_cal_sum = res_dir / "q1b_pu_calibration_summary.json"
    p_q1b_cal = res_dir / "q1b_calibration_pu_audit.csv"
    p_q1b_ghost = res_dir / "q1b_ghost_kinase_grid.csv"
    p_q1b_fail = res_dir / "q1b_failure_strata.csv"
    p_q1b_py = res_dir / "q1b_py_coverage_gap.json"
    s2_ghost_prim_pq = cache_dir / "stage2_ghost_primary.parquet"

    s2_req = [
        p_q1a_metrics,
        p_q1a_s3b,
        p_q1a_boot,
        p_q1a_s4a,
        p_q1a_bench,
        p_q1b_tier,
        p_q1b_cal_sum,
        p_q1b_cal,
        p_q1b_ghost,
        p_q1b_fail,
        p_q1b_py,
        s2_ghost_prim_pq,
    ]
    if _is_done("stage2_q1a_q1b", s2_req):
        resumed_stages.append("stage2_q1a_q1b")
        stage_timings["stage2_q1a_q1b"] = _load_ckpt_elapsed("stage2_q1a_q1b")
        outputs_written.extend(s2_req[:-1] + [_ckpt_path("stage2_q1a_q1b")])
        ghost_primary = pl.read_parquet(s2_ghost_prim_pq)
    else:
        t2 = time.perf_counter()
        ghost_grid, ghost_primary = audit_ghost_kinases_linear_fpkm(
            afk_mat, kinase_accs, afk_meta_df, fpkm_lin_df, prot_df, clin_df
        )
        primed_sets = detect_directional_primed_sites(site_meta_df)
        py_gap = audit_py_and_catalog_coverage_gap(site_meta_df, afk_catalog_set)

        # Build benchmark site matrix aligned between AFK and Johnson 2023 (K_shared = 302)
        afk_key_to_row = {
            (str(r["substrate_accession"]), int(r["unp_residue_number"]), str(r["unp_residue_name"]).upper()): idx
            for idx, r in enumerate(afk_sel_df.iter_rows(named=True))
        }
        k_shared_accs = [a for a, keep in zip(j_model.uniprot_accessions, j_model.in_k_shared) if keep]
        afk_k_idx_map = {k: j for j, k in enumerate(kinase_accs)}
        afk_shared_cols = [afk_k_idx_map[k] for k in k_shared_accs]

        # Gate V2 HB-5C: Build bench_keys from the sorted UNION of CPTAC sites across ALL evaluated Q1a strata
        # (stratum1_manual_curated | stratum3a_open_license | stratum3a_nlp_only | post-May-2023 SIGNOR 4.0)
        def _df_site_keys(df_in: pl.DataFrame) -> set[tuple[str, int, str]]:
            if df_in.height == 0:
                return set()
            return set(
                zip(
                    df_in["substrate_accession"].to_list(),
                    df_in["residue_number"].to_list(),
                    [str(a).upper() for a in df_in["residue_type"].to_list()],
                )
            )

        s1_site_set = _df_site_keys(strata["stratum1_manual_curated"])
        s3a_open_set = _df_site_keys(strata["stratum3a_open_license"])
        s3a_nlp_set = _df_site_keys(strata["stratum3a_nlp_only"])
        k_acc_set_s2 = set(kinase_accs)
        s4a_cptac_set: set[tuple[str, int, str]] = set()
        for r in signor4_df.iter_rows(named=True):
            try:
                if int(str(r.get("pmid") or "").strip()) < 37200000:
                    continue
            except ValueError:
                continue
            sa = r.get("substrate_accession")
            ka = r.get("kinase_accession")
            rn = r.get("residue_number")
            rt = str(r.get("residue_type") or "").upper()
            if sa is not None and ka in k_acc_set_s2 and rn is not None and rt in ("S", "T"):
                skey = (str(sa), int(rn), rt)
                if skey in cptac_st_set:
                    s4a_cptac_set.add(skey)
        all_q1a_site_keys = sorted(s1_site_set | s3a_open_set | s3a_nlp_set | s4a_cptac_set)

        if mode == "full":
            bench_keys = [k for k in all_q1a_site_keys if k in afk_key_to_row]
        else:
            # Smoke: include Stratum 1 sites + NLP-only sites + ALL post-May-2023 SIGNOR 4.0 CPTAC sites!
            nlp_only_extra = sorted(s3a_nlp_set - s1_site_set)[:10]
            bench_keys = sorted(set(sorted(s1_site_set)[:50]) | set(nlp_only_extra) | s4a_cptac_set)

        valid_bench_keys: list[tuple[str, int, str]] = []
        valid_windows: list[str] = []
        bench_genes: list[str] = []
        for acc, pos, aa in bench_keys:
            w = _extract_10mer_window(uniprot_idx.acc_to_seq.get(acc, ""), pos, aa)
            if w is not None:
                valid_bench_keys.append((acc, pos, aa))
                valid_windows.append(w)
                bench_genes.append(uniprot_idx.acc_to_gene.get(acc, acc))

        j_raw_sc, j_pct_sc, _ = score_windows_johnson2023(valid_windows, j_model, matrix_kind="norm_scaled")
        j_raw_un, _, _ = score_windows_johnson2023(valid_windows, j_model, matrix_kind="norm_unscaled")

        if mode == "full":
            b_idx = [afk_key_to_row[k] for k in valid_bench_keys]
            afk_bench_372 = afk_mat[b_idx].astype(np.float64)
            afk_bench_etd = afk_sel_df["site_prediction_confidence"].to_numpy()[b_idx]
            afk_bench_tiers = afk_sel_df["confidence_classification"].to_list()
            afk_bench_tiers = [afk_bench_tiers[i] for i in b_idx]
        else:
            n_b = len(valid_bench_keys)
            afk_bench_372 = np.resize(afk_mat, (n_b, len(kinase_accs))).astype(np.float64)
            afk_bench_etd = np.resize(afk_sel_df["site_prediction_confidence"].to_numpy(), n_b)
            tier_src = afk_sel_df["confidence_classification"].to_list()
            afk_bench_tiers = [tier_src[i % len(tier_src)] for i in range(n_b)]
        afk_bench_302 = afk_bench_372[:, afk_shared_cols]

        # Evaluate ALL Q1a strata for AFK (372 & 302) vs Johnson 2023 (norm_scaled raw/pct & unscaled)
        metric_rows: list[dict[str, Any]] = []
        boot_ci_out: dict[str, Any] = {}
        n_boot_q1a = 100 if mode == "smoke" else 2_000

        for sname in (
            "stratum1_manual_curated",
            "stratum2a_non_training_pairs",
            "stratum2b_non_training_sites",
            "stratum3a_open_license",
            "stratum3a_nlp_only",
        ):
            sdf = strata[sname]
            t372 = _build_truth_matrix_for_stratum(sdf, valid_bench_keys, kinase_accs)
            t302 = _build_truth_matrix_for_stratum(sdf, valid_bench_keys, k_shared_accs)

            for m_label, sc, tr in [
                ("AFK_372", afk_bench_372, t372),
                ("AFK_Kshared302", afk_bench_302, t302),
                ("Johnson2023_norm_scaled_raw", j_raw_sc, t302),
                ("Johnson2023_norm_scaled_pct", j_pct_sc, t302),
                ("Johnson2023_norm_unscaled_raw", j_raw_un, t302),
            ]:
                met = compute_retrieval_metrics(sc, tr)
                metric_rows.append({"stratum": sname, "model": m_label, **met})

            if int((t302.sum(axis=1) > 0).sum()) >= 5:
                boot_ci_out[f"{sname}__AFK_vs_Johnson_raw"] = paired_substrate_cluster_bootstrap(
                    afk_bench_302, j_raw_sc, t302, bench_genes, n_boot=n_boot_q1a, seed=SEED
                )
                boot_ci_out[f"{sname}__AFK_vs_Johnson_pct"] = paired_substrate_cluster_bootstrap(
                    afk_bench_302, j_pct_sc, t302, bench_genes, n_boot=n_boot_q1a, seed=SEED + 1
                )

        # Gate V2 W-NEW-5: Stratum 3b (metrics stratified by study-frequency bins & 8 kinase groups)
        op_manual_st = op_df.filter(pl.col("is_st") & pl.col("is_manual_curated"))
        study_bins = assign_kinase_study_frequency_bins(op_manual_st, kinase_accs)
        acc_to_group = dict(zip(afk_meta_df["kinase_accession"].to_list(), afk_meta_df["kinase_group"].to_list()))
        t372_s1 = _build_truth_matrix_for_stratum(strata["stratum1_manual_curated"], valid_bench_keys, kinase_accs)
        t372_s2a = _build_truth_matrix_for_stratum(strata["stratum2a_non_training_pairs"], valid_bench_keys, kinase_accs)
        s3b_rows: list[dict[str, Any]] = []
        for sname_3b, tmat_3b in (("stratum1_manual_curated", t372_s1), ("stratum2a_non_training_pairs", t372_s2a)):
            # (a) Study-frequency bins
            for bname in ("top10_hub", "mid_tier", "understudied_dark"):
                cmask = np.array([study_bins.get(k, "understudied_dark") == bname for k in kinase_accs], dtype=bool)
                if int(np.sum(cmask)) >= 2 and int(tmat_3b[:, cmask].sum()) > 0:
                    m_sub = compute_retrieval_metrics(afk_bench_372[:, cmask], tmat_3b[:, cmask])
                    s3b_rows.append(
                        {"stratum": sname_3b, "axis": "study_frequency_bin", "bucket": bname, "model": "AFK_372", **m_sub}
                    )
            # (b) 8 kinase groups
            for gname in sorted({str(g) for g in acc_to_group.values() if g}):
                cmask = np.array([str(acc_to_group.get(k, "")) == gname for k in kinase_accs], dtype=bool)
                if int(np.sum(cmask)) >= 2 and int(tmat_3b[:, cmask].sum()) > 0:
                    m_sub = compute_retrieval_metrics(afk_bench_372[:, cmask], tmat_3b[:, cmask])
                    s3b_rows.append(
                        {"stratum": sname_3b, "axis": "kinase_group", "bucket": gname, "model": "AFK_372", **m_sub}
                    )
        s3b_df = pl.DataFrame(s3b_rows) if s3b_rows else pl.DataFrame(schema={"stratum": pl.Utf8, "axis": pl.Utf8, "bucket": pl.Utf8, "model": pl.Utf8})

        # Stratum 4a: SIGNOR 4.0 post-May 2023 temporal micro-check with Clopper-Pearson CIs
        s4a_res = evaluate_signor4_post_may2023_stratum4a(signor4_df, afk_bench_372, valid_bench_keys, kinase_accs)

        # Stratum 4b: saezlab/benchmarKIN causal perturbation benchmark (HB-5D: exact symmetric benchmarKIN ∩ AFK!)
        pert_df, pert_meta = load_benchmarkin_st_perturbations(RAW_DIR / "benchmarkin", afk_meta_df, uniprot_idx)
        pert_eval_df = pert_df.head(600) if mode == "smoke" else pert_df
        p_keys: list[str] = []
        p_wins: list[str] = []
        for _, pr in pert_eval_df[["site_key", "substrate_accession", "residue_number", "residue_type"]].iterrows():
            w = _extract_10mer_window(
                uniprot_idx.acc_to_seq.get(str(pr["substrate_accession"]), ""),
                int(pr["residue_number"]),
                str(pr["residue_type"]),
            )
            if w is not None:
                p_keys.append(str(pr["site_key"]))
                p_wins.append(w)
        j_pert_raw, j_pert_pct, _ = score_windows_johnson2023(p_wins, j_model, matrix_kind="norm_scaled")
        j_site_scores = {sk: j_pert_pct[i] for i, sk in enumerate(p_keys)}

        if mode == "full":
            afk_p_scores_372: dict[str, np.ndarray] = {}
            afk_p_scores_302: dict[str, np.ndarray] = {}
            for sk, acc, pos, aa in zip(
                pert_eval_df["site_key"].tolist(),
                pert_eval_df["substrate_accession"].tolist(),
                pert_eval_df["residue_number"].tolist(),
                pert_eval_df["residue_type"].tolist(),
            ):
                ri = afk_key_to_row.get((str(acc), int(pos), str(aa).upper()))
                if ri is not None:
                    row_vec = afk_mat[ri]
                    afk_p_scores_372[str(sk)] = row_vec
                    afk_p_scores_302[str(sk)] = row_vec[afk_shared_cols]
            # Restrict ALL predictors to exact matched `benchmarKIN ∩ AFK ∩ valid_10mer` site intersection!
            matched_sks = set(j_site_scores.keys()) & set(afk_p_scores_372.keys())
            pert_matched_df = pert_eval_df[pert_eval_df["site_key"].isin(matched_sks)].copy()
            j_matched = {sk: j_site_scores[sk] for sk in matched_sks}
            afk372_matched = {sk: afk_p_scores_372[sk] for sk in matched_sks}
            afk302_matched = {sk: afk_p_scores_302[sk] for sk in matched_sks}
            bench_tables = [
                evaluate_benchmarkin_perturbation_auroc(
                    pert_matched_df, pert_meta, afk372_matched, kinase_accs
                ).with_columns(pl.lit("AFK_372").alias("predictor")),
                evaluate_benchmarkin_perturbation_auroc(
                    pert_matched_df, pert_meta, afk302_matched, k_shared_accs
                ).with_columns(pl.lit("AFK_Kshared302").alias("predictor")),
                evaluate_benchmarkin_perturbation_auroc(
                    pert_matched_df, pert_meta, j_matched, k_shared_accs
                ).with_columns(pl.lit("Johnson2023_pct").alias("predictor")),
            ]
        else:
            bench_tables = [
                evaluate_benchmarkin_perturbation_auroc(
                    pert_eval_df, pert_meta, j_site_scores, k_shared_accs
                ).with_columns(pl.lit("Johnson2023_pct").alias("predictor"))
            ]
        bench_all_df = pl.concat(bench_tables)

        # Gate V2 HB-5E: Q1b PU-aware calibration on BOTH Stratum 1 AND Stratum 2a (persist ALL 3 artifacts!)
        pu_cal_s1 = audit_pu_aware_calibration(
            afk_bench_372, afk_bench_etd, afk_bench_tiers, t372_s1, kinase_accs, study_bins
        )
        pu_cal_s2a = audit_pu_aware_calibration(
            afk_bench_372, afk_bench_etd, afk_bench_tiers, t372_s2a, kinase_accs, study_bins
        )
        tier_rows_all = [
            {"stratum": "stratum1_manual_curated", **r} for r in pu_cal_s1["tier_table"]
        ] + [
            {"stratum": "stratum2a_non_training_pairs", **r} for r in pu_cal_s2a["tier_table"]
        ]
        pu_tier_df = pl.DataFrame(tier_rows_all)
        pu_bin_df = pl.concat(
            [
                pl.DataFrame(pu_cal_s1["pu_mnar_study_bin_calibration"]).with_columns(
                    pl.lit("stratum1_manual_curated").alias("stratum")
                ),
                pl.DataFrame(pu_cal_s2a["pu_mnar_study_bin_calibration"]).with_columns(
                    pl.lit("stratum2a_non_training_pairs").alias("stratum")
                ),
            ]
        )
        pu_cal_summary_json = {
            "stratum1_manual_curated": {
                k: v for k, v in pu_cal_s1.items() if k not in ("tier_table", "pu_mnar_study_bin_calibration")
            },
            "stratum2a_non_training_pairs": {
                k: v for k, v in pu_cal_s2a.items() if k not in ("tier_table", "pu_mnar_study_bin_calibration")
            },
        }

        bench_site_recs = pl.DataFrame(
            {
                "substrate_accession": [k[0] for k in valid_bench_keys],
                "residue_number": [k[1] for k in valid_bench_keys],
                "residue_type": [k[2] for k in valid_bench_keys],
            }
        )
        prot_lengths = {a: len(seq) for a, seq in uniprot_idx.acc_to_seq.items()}
        plddt_map_s2 = fetch_afdb_plddt_cached(
            list({k[0] for k in valid_bench_keys}),
            allow_network=(allow_network and mode == "full"),
        )
        fm_s2a = audit_mechanistic_failure_modes(
            afk_bench_372, t372_s2a, bench_site_recs, kinase_accs, prot_lengths, plddt_map_s2, primed_sets, "stratum2a"
        )
        fm_s1 = audit_mechanistic_failure_modes(
            afk_bench_372, t372_s1, bench_site_recs, kinase_accs, prot_lengths, plddt_map_s2, primed_sets, "stratum1"
        )
        fm_all = pl.concat([fm_s2a, fm_s1])

        atomic_write_csv(p_q1a_metrics, pl.DataFrame(metric_rows))
        atomic_write_csv(p_q1a_s3b, s3b_df)
        atomic_write_json(p_q1a_boot, boot_ci_out)
        atomic_write_json(p_q1a_s4a, s4a_res)
        atomic_write_csv(p_q1a_bench, bench_all_df)
        atomic_write_csv(p_q1b_tier, pu_tier_df)
        atomic_write_json(p_q1b_cal_sum, pu_cal_summary_json)
        atomic_write_csv(p_q1b_cal, pu_bin_df)
        atomic_write_csv(p_q1b_ghost, ghost_grid)
        atomic_write_csv(p_q1b_fail, fm_all)
        atomic_write_json(p_q1b_py, py_gap)
        ghost_primary.write_parquet(s2_ghost_prim_pq)
        outputs_written.extend(s2_req[:-1])

        _record_ckpt(
            "stage2_q1a_q1b",
            {
                "mouse_ortholog_stats": mouse_stats,
                "strata_counts": {k: int(v.height) for k, v in strata.items()},
                "n_bench_sites_evaluated": len(valid_bench_keys),
                "stratum3b_rows": int(s3b_df.height),
                "stratum4a_pairs": s4a_res["n_post_may2023_pairs_in_cohort"],
                "benchmarkin_eval_rows": int(bench_all_df.height),
                "py_coverage_gap": py_gap,
                "pu_tier_summary_rows": int(pu_tier_df.height),
            },
            time.perf_counter() - t2,
        )

    # =========================================================================
    # STAGE 3: Q1c Context Fusion (HB-5B Persistence, HB-5F Exclude Mask, W-NEW-3 Hub Gate)
    # =========================================================================
    p_q1c_csv = res_dir / "q1c_cv_summary.csv"
    p_q1c_ablation = res_dir / "q1c_ablation_delta.json"
    p_q1c_hub = res_dir / "q1c_hub_shuffle_control.json"
    p_q1c_preds = res_dir / "q1c_cv_predictions.parquet"
    s3_train_npz = cache_dir / "stage3_train_state.npz"
    s3_meta_json = cache_dir / "stage3_meta.json"

    s3_req = [p_q1c_csv, p_q1c_ablation, p_q1c_hub, p_q1c_preds, s3_train_npz, s3_meta_json]
    if _is_done("stage3_q1c", s3_req):
        resumed_stages.append("stage3_q1c")
        stage_timings["stage3_q1c"] = _load_ckpt_elapsed("stage3_q1c")
        outputs_written.extend(s3_req[:-2] + [_ckpt_path("stage3_q1c")])
        s3_meta_info = json.loads(s3_meta_json.read_text(encoding="utf-8"))
        # Gate V2 HB-5B: Reload exact persisted training tensor + truth + exclude_pair_mask on resume!
        q1c_train_tensor_cache = load_q1c_train_state(s3_train_npz)
    else:
        t3 = time.perf_counter()
        afk_key_to_row = {
            (str(r["substrate_accession"]), int(r["unp_residue_number"]), str(r["unp_residue_name"]).upper()): idx
            for idx, r in enumerate(afk_sel_df.iter_rows(named=True))
        }
        k_shared_accs = [a for a, keep in zip(j_model.uniprot_accessions, j_model.in_k_shared) if keep]
        k_shared_set = set(k_shared_accs)
        j_col_map = {a: idx for idx, a in enumerate(k_shared_accs)}
        k_acc_to_j = {k: j for j, k in enumerate(kinase_accs)}

        if mode == "smoke":
            s3_meta_s1 = eval_meta_s1.head(30)
            s3_ids_s1 = s3_meta_s1["entity_stable_id"].to_list()
            s3_afk_s1 = afk_mat[:30].astype(np.float64)
            s3_etd_s1 = afk_sel_df["site_prediction_confidence"].to_numpy()[:30]
            s3_plddt_s1 = np.full(30, 70.0)
            truth_2a_all = np.zeros((30, len(kinase_accs)), dtype=bool)
            exclude_2a_all = np.zeros((30, len(kinase_accs)), dtype=bool)
            for i in range(30):
                tk = int(np.argmax(s3_afk_s1[i]))
                truth_2a_all[i, tk] = True
                truth_2a_all[i, (tk + 1) % len(kinase_accs)] = True
                # Simulate 1 GPS 6.0 / Sugiyama excluded training positive per smoke site (HB-5F exercise)
                exclude_2a_all[i, (tk + 2) % len(kinase_accs)] = True
            truth_s1 = truth_2a_all | exclude_2a_all
            n_sub_f, n_fam_f, n_hub_shuf = 3, 3, 10
        else:
            s1_sites = set(
                zip(
                    strata["stratum1_manual_curated"]["substrate_accession"].to_list(),
                    strata["stratum1_manual_curated"]["residue_number"].to_list(),
                    strata["stratum1_manual_curated"]["residue_type"].to_list(),
                )
            )
            s3_rows = [
                r
                for r in st_meta.iter_rows(named=True)
                if (str(r["uniprot_accession"]), int(r["residue_number"]), str(r["residue_type"]).upper()) in s1_sites
                and (str(r["uniprot_accession"]), int(r["residue_number"]), str(r["residue_type"]).upper()) in afk_key_to_row
            ]
            s3_meta_s1 = pl.DataFrame(s3_rows)
            s3_ids_s1 = s3_meta_s1["entity_stable_id"].to_list()
            s3_keys_s1 = [
                (str(r["uniprot_accession"]), int(r["residue_number"]), str(r["residue_type"]).upper())
                for r in s3_meta_s1.iter_rows(named=True)
            ]
            s3_afk_idx = [afk_key_to_row[k] for k in s3_keys_s1]
            s3_afk_s1 = afk_mat[s3_afk_idx].astype(np.float64)
            s3_etd_s1 = afk_sel_df["site_prediction_confidence"].to_numpy()[s3_afk_idx]
            plddt_s3 = fetch_afdb_plddt_cached(
                s3_meta_s1["uniprot_accession"].unique().to_list(), allow_network=allow_network
            )
            s3_plddt_s1 = np.array(
                [
                    float(plddt_s3[a][p - 1]) if a in plddt_s3 and 1 <= p <= len(plddt_s3[a]) else np.nan
                    for a, p in zip(s3_meta_s1["uniprot_accession"].to_list(), s3_meta_s1["residue_number"].to_list())
                ],
                dtype=np.float64,
            )
            truth_2a_all = _build_truth_matrix_for_stratum(strata["stratum2a_non_training_pairs"], s3_keys_s1, kinase_accs)
            truth_s1 = _build_truth_matrix_for_stratum(strata["stratum1_manual_curated"], s3_keys_s1, kinase_accs)
            # Gate V2 HB-5F: Build exact exclude_pair_mask masking out ALL pair_excl AND Stratum1 \ Stratum2a pairs!
            exclude_2a_all = truth_s1 & (~truth_2a_all)
            s3_key_to_i = {k: i for i, k in enumerate(s3_keys_s1)}
            for k_acc, s_acc, pos, aa in pair_excl:
                ri = s3_key_to_i.get((s_acc, pos, aa))
                cj = k_acc_to_j.get(k_acc)
                if ri is not None and cj is not None and not truth_2a_all[ri, cj]:
                    exclude_2a_all[ri, cj] = True
            n_sub_f, n_fam_f, n_hub_shuf = 5, 5, 100

        # Gate V2 HB-5 #4: Use RAW matched phospho_df & RAW prot_df strictly (per-site OLS within-subtype
        # residualization -> ZERO cross-fold ComBat leakage & ZERO ComBat/raw scale mismatch!)
        coreg_s1 = compute_within_subtype_coregulation_features(
            site_phospho_df=phospho_df.loc[s3_ids_s1],
            site_meta_df=s3_meta_s1,
            protein_df=prot_df,
            all_phospho_df=phospho_df,
            all_phospho_meta_df=site_meta_df,
            clinical_df=clin_df,
            kinase_accessions=kinase_accs,
            afk_meta_df=afk_meta_df,
        )
        tensor_s1 = build_q1c_feature_tensor(
            afk_scores=s3_afk_s1,
            etd10=s3_etd_s1,
            site_plddt=s3_plddt_s1,
            substrate_genes=s3_meta_s1["gene_symbol"].to_list(),
            kinase_accessions=kinase_accs,
            afk_meta_df=afk_meta_df,
            fpkm_linear_df=fpkm_lin_df,
            protein_df=prot_df,
            coreg_features=coreg_s1,
        )

        # Gate V2 HB-5F: Restrict primary Stratum 2a training rows strictly to sites with >=1 Stratum 2a positive!
        has_2a = truth_2a_all.sum(axis=1) > 0
        idx_2a = np.where(has_2a)[0]
        s3_meta_2a = s3_meta_s1[idx_2a.tolist()]
        s3_ids_2a = s3_meta_2a["entity_stable_id"].to_list()
        truth_2a = truth_2a_all[has_2a]
        exclude_pair_mask_2a = exclude_2a_all[has_2a]
        coreg_2a = {
            k: (v[has_2a] if isinstance(v, np.ndarray) and v.ndim >= 1 and v.shape[0] == len(has_2a) else v)
            for k, v in coreg_s1.items()
        }
        tensor_2a = build_q1c_feature_tensor(
            afk_scores=s3_afk_s1[has_2a],
            etd10=s3_etd_s1[has_2a],
            site_plddt=s3_plddt_s1[has_2a],
            substrate_genes=s3_meta_2a["gene_symbol"].to_list(),
            kinase_accessions=kinase_accs,
            afk_meta_df=afk_meta_df,
            fpkm_linear_df=fpkm_lin_df,
            protein_df=prot_df,
            coreg_features=coreg_2a,
        )

        # Build Johnson 2023 ablation arm tensor strictly on Stratum 2a rows
        n_s3_2a = s3_meta_2a.height
        j_raw_372 = np.full((n_s3_2a, len(kinase_accs)), np.nan, dtype=np.float32)
        j_pct_372 = np.full((n_s3_2a, len(kinase_accs)), np.nan, dtype=np.float32)
        in_shared_372 = np.array([k in k_shared_set for k in kinase_accs], dtype=bool)
        w_s3_idx: list[int] = []
        w_s3_list: list[str] = []
        for idx_i, r in enumerate(s3_meta_2a.iter_rows(named=True)):
            w = _extract_10mer_window(
                uniprot_idx.acc_to_seq.get(str(r["uniprot_accession"]), ""),
                int(r["residue_number"]),
                str(r["residue_type"]),
            )
            if w is not None:
                w_s3_idx.append(idx_i)
                w_s3_list.append(w)
        if w_s3_list:
            jr_sub, jp_sub, _ = score_windows_johnson2023(w_s3_list, j_model, matrix_kind="norm_scaled")
            for k_j, k_acc in enumerate(kinase_accs):
                if k_acc in j_col_map:
                    jc = j_col_map[k_acc]
                    j_raw_372[w_s3_idx, k_j] = jr_sub[:, jc]
                    j_pct_372[w_s3_idx, k_j] = jp_sub[:, jc]

        tensor_plus_j = build_q1c_feature_tensor(
            afk_scores=s3_afk_s1[has_2a],
            etd10=s3_etd_s1[has_2a],
            site_plddt=s3_plddt_s1[has_2a],
            substrate_genes=s3_meta_2a["gene_symbol"].to_list(),
            kinase_accessions=kinase_accs,
            afk_meta_df=afk_meta_df,
            fpkm_linear_df=fpkm_lin_df,
            protein_df=prot_df,
            coreg_features=coreg_2a,
            johnson_raw_log2=j_raw_372,
            johnson_pct=j_pct_372,
            johnson_in_shared=in_shared_372,
        )

        # Primary Stratum 2a (with HB-5F exclude_pair_mask!) + Stratum 1 sensitivity + Johnson ablation
        cv_2a_bip = evaluate_model_ladder_cv(
            tensor_2a,
            truth_2a,
            cv_mode="bipartite",
            n_sub_folds=n_sub_f,
            n_fam_folds=n_fam_f,
            stratum_name="stratum2a",
            exclude_pair_mask=exclude_pair_mask_2a,
        )
        cv_2a_sub = evaluate_model_ladder_cv(
            tensor_2a,
            truth_2a,
            cv_mode="substrate_group",
            n_sub_folds=n_sub_f,
            stratum_name="stratum2a",
            exclude_pair_mask=exclude_pair_mask_2a,
        )
        cv_s1_bip = evaluate_model_ladder_cv(
            tensor_s1,
            truth_s1,
            cv_mode="bipartite",
            n_sub_folds=n_sub_f,
            n_fam_folds=n_fam_f,
            stratum_name="stratum1",
        )
        cv_2a_plus_j = evaluate_model_ladder_cv(
            tensor_plus_j,
            truth_2a,
            cv_mode="bipartite",
            n_sub_folds=n_sub_f,
            n_fam_folds=n_fam_f,
            stratum_name="stratum2a_plus_johnson",
            exclude_pair_mask=exclude_pair_mask_2a,
        )
        hub_ctrl = run_hub_fingerprinting_negative_control(
            tensor_2a,
            truth_2a,
            model_name="M2_l2_logit",
            cv_mode="bipartite",
            n_shuffles=n_hub_shuf,
            n_sub_folds=n_sub_f,
            n_fam_folds=n_fam_f,
            seed=SEED,
            exclude_pair_mask=exclude_pair_mask_2a,
        )

        summary_rows: list[dict[str, Any]] = []
        for cv_obj in (cv_2a_bip, cv_2a_sub, cv_s1_bip, cv_2a_plus_j):
            for mname, mdict in cv_obj["metrics"].items():
                summary_rows.append(
                    {
                        "stratum": cv_obj["stratum"],
                        "cv_mode": cv_obj["cv_mode"],
                        "model": mname,
                        "n_pos": cv_obj["n_pos"],
                        "n_pairs_masked_cv": cv_obj.get("n_pairs_masked", 0),
                        "low_count_fallback": cv_obj["low_count_fallback_active"],
                        **mdict,
                    }
                )
        ablation_delta = {
            "stratum2a_bipartite_M2_base_micro_auprc": cv_2a_bip["metrics"]["M2_l2_logit"]["micro_auprc"],
            "stratum2a_bipartite_M2_plus_johnson_micro_auprc": cv_2a_plus_j["metrics"]["M2_l2_logit"]["micro_auprc"],
            "delta_micro_auprc_adding_johnson": float(
                cv_2a_plus_j["metrics"]["M2_l2_logit"]["micro_auprc"]
                - cv_2a_bip["metrics"]["M2_l2_logit"]["micro_auprc"]
            ),
        }

        # Persist OOF predictions Parquet (M0, M1, M2 on Stratum 2a bipartite)
        m2_oof = cv_2a_bip["oof_predictions"]["M2_l2_logit"]
        pred_rows = []
        for i in range(n_s3_2a):
            top_js = np.argsort(-m2_oof[i])[:10]
            for j in top_js:
                pred_rows.append(
                    {
                        "entity_stable_id": s3_ids_2a[i],
                        "kinase_accession": kinase_accs[int(j)],
                        "p_m0_static_afk": float(cv_2a_bip["oof_predictions"]["M0_static_afk"][i, int(j)]),
                        "p_m1_expr_gated": float(cv_2a_bip["oof_predictions"]["M1_expr_gated_afk"][i, int(j)]),
                        "p_m2_l2_logit_oof": float(m2_oof[i, int(j)]),
                        "is_true_stratum2a": bool(truth_2a[i, int(j)]),
                        "is_masked_training_pair": bool(exclude_pair_mask_2a[i, int(j)]),
                    }
                )
        pl.DataFrame(pred_rows).write_parquet(p_q1c_preds)
        atomic_write_csv(p_q1c_csv, pl.DataFrame(summary_rows))
        atomic_write_json(p_q1c_ablation, ablation_delta)

        # Gate V2 W-NEW-3: Explicitly evaluate hub-fingerprinting + M1 superiority gate!
        best_learned_model = "M2_l2_logit"
        if (
            not cv_2a_bip["low_count_fallback_active"]
            and "M3_monotonic_hgb" in cv_2a_bip["metrics"]
            and cv_2a_bip["metrics"]["M3_monotonic_hgb"]["micro_auprc"]
            > cv_2a_bip["metrics"]["M2_l2_logit"]["micro_auprc"]
        ):
            best_learned_model = "M3_monotonic_hgb"

        m1_bip_auprc = float(cv_2a_bip["metrics"]["M1_expr_gated_afk"]["micro_auprc"])
        best_learned_auprc = float(cv_2a_bip["metrics"][best_learned_model]["micro_auprc"])
        q1c_passed_gate = bool((not hub_ctrl["hub_fingerprinting_detected"]) and (best_learned_auprc > m1_bip_auprc))
        deployment_rec = best_learned_model if q1c_passed_gate else "M1_expr_gated_afk"

        hub_ctrl_enriched = {
            **hub_ctrl,
            "best_learned_model_candidate": best_learned_model,
            "m1_bipartite_micro_auprc": m1_bip_auprc,
            "best_learned_bipartite_micro_auprc": best_learned_auprc,
            "q1c_passed_gate": q1c_passed_gate,
            "q1c_deployment_recommendation": deployment_rec,
        }
        atomic_write_json(p_q1c_hub, hub_ctrl_enriched)

        s3_meta_info = {
            "selected_q1c_model": best_learned_model,
            "q1c_deployment_recommendation": deployment_rec,
            "q1c_passed_gate": q1c_passed_gate,
            "low_count_fallback_active": cv_2a_bip["low_count_fallback_active"],
            "hub_fingerprinting_detected": hub_ctrl["hub_fingerprinting_detected"],
            "n_sites_stratum2a": int(n_s3_2a),
            "n_pos_stratum2a": cv_2a_bip["n_pos"],
            "n_pairs_masked_stratum2a": int(exclude_pair_mask_2a.sum()),
        }
        # Gate V2 HB-5B: Persist exact training state so Stage 3 -> Stage 4 partial resumes never lose Q1c!
        save_q1c_train_state(s3_train_npz, tensor_2a, truth_2a, exclude_pair_mask_2a)
        atomic_write_json(s3_meta_json, s3_meta_info)
        q1c_train_tensor_cache = (tensor_2a, truth_2a, exclude_pair_mask_2a)
        outputs_written.extend([p_q1c_csv, p_q1c_ablation, p_q1c_hub, p_q1c_preds])
        _record_ckpt("stage3_q1c", s3_meta_info, time.perf_counter() - t3)

    # =========================================================================
    # STAGE 4: Q2a Dual Contrasts (All 6 Subtypes), Co-Primary M1+Q1c+Johnson Q2b, & Parity Q2c
    # =========================================================================
    p_q2a_all = res_dir / "q2a_dark_sites_all_contrasts.csv"
    p_q2b_ksea = res_dir / "q2b_dark_kinome_ksea.csv"
    p_q2b_conc = res_dir / "q2b_m1_vs_q1c_concordance.csv"
    p_q2c_stab = res_dir / "q2c_bootstrap_stability.csv"
    p_q2c_boot_sum = res_dir / "q2c_bootstrap_summary.json"
    p_q2c_sens = res_dir / "q2c_confounder_sensitivity.csv"
    p_q2c_z_arm = res_dir / "q2c_confounder_kinase_z_by_arm.csv"
    s4_req = [p_q2a_all, p_q2b_ksea, p_q2b_conc, p_q2c_stab, p_q2c_boot_sum, p_q2c_sens, p_q2c_z_arm]

    if _is_done("stage4_q2", s4_req):
        resumed_stages.append("stage4_q2")
        stage_timings["stage4_q2"] = _load_ckpt_elapsed("stage4_q2")
        outputs_written.extend(s4_req + [_ckpt_path("stage4_q2")])
        ksea_all_df = pl.read_csv(p_q2b_ksea)
    else:
        t4 = time.perf_counter()
        dark_meta, dark_summary = identify_dark_sites(
            site_meta_df,
            op_df,
            signor4_df,
            gps6_df,
            mouse_h_df,
            afk_catalog_sites=afk_catalog_set if mode == "full" else None,
        )
        q2_meta = (
            dark_meta.filter(pl.col("entity_stable_id").is_in(list(combat_df.index))).head(100)
            if mode == "smoke"
            else dark_meta.filter(pl.col("entity_stable_id").is_in(list(combat_df.index)))
        )
        q2_ids = q2_meta["entity_stable_id"].to_list()
        dual_q2a = run_q2a_dual_contrasts(combat_df.loc[q2_ids], wu_resid_df, q2_meta, clin_df)

        # Save ALL 6 subtypes across BOTH raw ComBat and Wu 2011 protein-residual layers!
        q2a_tables: list[pl.DataFrame] = []
        for layer_name, cdict in dual_q2a.items():
            for cname, df_c in cdict.items():
                q2a_tables.append(
                    df_c.with_columns(
                        pl.lit(layer_name).alias("expression_layer"),
                        pl.lit(cname).alias("contrast_name"),
                    )
                )
        q2a_all_df = pl.concat(q2a_tables)
        atomic_write_csv(p_q2a_all, q2a_all_df)

        # Align AFK scores, ETD@10, real AFDB pLDDT, Johnson 2023 percentiles, and Q1c posteriors to `q2_ids`
        afk_key_to_row = {
            (str(r["substrate_accession"]), int(r["unp_residue_number"]), str(r["unp_residue_name"]).upper()): idx
            for idx, r in enumerate(afk_sel_df.iter_rows(named=True))
        }
        k_shared_accs = [a for a, keep in zip(j_model.uniprot_accessions, j_model.in_k_shared) if keep]
        afk_k_idx_map = {k: j for j, k in enumerate(kinase_accs)}
        afk_shared_cols = [afk_k_idx_map[k] for k in k_shared_accs]

        n_q2 = len(q2_ids)
        if mode == "smoke":
            q2_afk = np.resize(afk_mat, (n_q2, len(kinase_accs))).astype(np.float64)
            q2_etd = np.resize(afk_sel_df["site_prediction_confidence"].to_numpy(), n_q2)
            q2_plddt = np.full(n_q2, 70.0, dtype=np.float64)
            n_perm_q2, n_boot_q2 = 200, 50
            q2c_contrasts = ("PAM50_Her2", "PAM50_Basal")
        else:
            q2_afk_idx = [
                afk_key_to_row[(str(r["uniprot_accession"]), int(r["residue_number"]), str(r["residue_type"]).upper())]
                for r in q2_meta.iter_rows(named=True)
            ]
            q2_afk = afk_mat[q2_afk_idx].astype(np.float64)
            q2_etd = afk_sel_df["site_prediction_confidence"].to_numpy()[q2_afk_idx]
            # Gate V2 HB-5B: Pass real cached AFDB pLDDT into Stage 4 Q1c eval tensor (matches Stage 3!)
            plddt_q2_map = fetch_afdb_plddt_cached(
                q2_meta["uniprot_accession"].unique().to_list(), allow_network=allow_network
            )
            q2_plddt = np.array(
                [
                    float(plddt_q2_map[a][p - 1]) if a in plddt_q2_map and 1 <= p <= len(plddt_q2_map[a]) else np.nan
                    for a, p in zip(q2_meta["uniprot_accession"].to_list(), q2_meta["residue_number"].to_list())
                ],
                dtype=np.float64,
            )
            n_perm_q2, n_boot_q2 = 10_000, 1_000
            q2c_contrasts = tuple(dual_q2a["raw"].keys())

        # Gate V2 W-NEW-5: Compute Johnson 2023 percentile matrix `(n_q2, 302)` in [0, 1] for Q2b comparator arm
        q2_j_pct01 = np.zeros((n_q2, len(k_shared_accs)), dtype=np.float64)
        q2_w_idx: list[int] = []
        q2_w_list: list[str] = []
        for idx_i, r in enumerate(q2_meta.iter_rows(named=True)):
            w = _extract_10mer_window(
                uniprot_idx.acc_to_seq.get(str(r["uniprot_accession"]), ""),
                int(r["residue_number"]),
                str(r["residue_type"]),
            )
            if w is not None:
                q2_w_idx.append(idx_i)
                q2_w_list.append(w)
        if q2_w_list:
            _, q2_jp, _ = score_windows_johnson2023(q2_w_list, j_model, matrix_kind="norm_scaled")
            q2_j_pct01[q2_w_idx] = np.clip(q2_jp / 100.0, 0.0, 1.0)

        # Fit genuine Q1c posteriors for dark sites (HB-5B: ALWAYS populated, including on Stage 3 resume!)
        q2_q1c_post: np.ndarray | None = None
        if q1c_train_tensor_cache is not None:
            tr_tensor, tr_truth, tr_excl = q1c_train_tensor_cache
            coreg_q2 = compute_within_subtype_coregulation_features(
                site_phospho_df=phospho_df.loc[q2_ids],
                site_meta_df=q2_meta,
                protein_df=prot_df,
                all_phospho_df=phospho_df,
                all_phospho_meta_df=site_meta_df,
                clinical_df=clin_df,
                kinase_accessions=kinase_accs,
                afk_meta_df=afk_meta_df,
            )
            q2_eval_tensor = build_q1c_feature_tensor(
                afk_scores=q2_afk,
                etd10=q2_etd,
                site_plddt=q2_plddt,
                substrate_genes=q2_meta["gene_symbol"].to_list(),
                kinase_accessions=kinase_accs,
                afk_meta_df=afk_meta_df,
                fpkm_linear_df=fpkm_lin_df,
                protein_df=prot_df,
                coreg_features=coreg_q2,
            )
            q2_q1c_post, _ = fit_final_q1c_posteriors(
                tr_tensor,
                tr_truth,
                q2_eval_tensor,
                model_name=s3_meta_info["selected_q1c_model"],
                seed=SEED,
                exclude_pair_mask=tr_excl,
                chunk_sites=500,
            )

        # Build subtype-specific expression masks (Gate V2 HB-5 #5!)
        sample_cols_q2 = [c for c in combat_df.columns if c in set(clin_df["SAMPLE_ID"].to_list())]
        masks_q2 = build_subtype_contrast_masks(clin_df, sample_cols_q2)
        sub_expr_masks = _compute_subtype_kinase_expression_masks(
            kinase_accs, afk_meta_df, fpkm_lin_df, prot_df, clin_df, masks_q2, sample_cols_q2
        )
        # Shared site trust mask used identically in BOTH Q2b AND Q2c!
        q2_trust_mask = (q2_etd >= 1.25) | (np.max(q2_afk, axis=1) >= 0.25)

        # Run co-primary M1 + Q1c + Johnson 2023 sensitivity KSEA across ALL 6 subtypes & BOTH expression layers!
        ksea_tables: list[pl.DataFrame] = []
        conc_rows: list[dict[str, Any]] = []
        q2c_boot_tables: list[pl.DataFrame] = []
        q2c_boot_summaries: dict[str, Any] = {}
        q2c_sens_tables: list[pl.DataFrame] = []
        q2c_z_arm_tables: list[pl.DataFrame] = []
        id_to_q2_pos = {sid: idx for idx, sid in enumerate(q2_ids)}

        for layer_name in ("raw", "wu2011_protein_residuals"):
            for cname, df_c in dual_q2a[layer_name].items():
                c_sids = df_c["entity_stable_id"].to_list()
                row_idx = [id_to_q2_pos[s] for s in c_sids]
                c_afk = q2_afk[row_idx]
                c_etd = q2_etd[row_idx]
                c_q1c = q2_q1c_post[row_idx] if q2_q1c_post is not None else None
                c_expr = sub_expr_masks[cname]
                c_t_mod = df_c["t_mod"].to_numpy()
                c_genes = df_c["gene_symbol"].to_list()

                k_df = run_q2b_coprimary_ksea(
                    t_stats=c_t_mod,
                    m1_posteriors=c_afk * c_expr[None, :],
                    q1c_posteriors=(c_q1c * c_expr[None, :]) if c_q1c is not None else None,
                    etd10=c_etd,
                    raw_afk_scores=c_afk,
                    substrate_genes=c_genes,
                    kinase_accessions=kinase_accs,
                    subtype_expressed_mask=c_expr,
                    n_perm=n_perm_q2,
                    seed=SEED,
                ).with_columns(
                    pl.lit(layer_name).alias("expression_layer"),
                    pl.lit(cname).alias("contrast_name"),
                )
                ksea_tables.append(k_df)

                # Gate V2 W-NEW-5: Johnson 2023 PSSM KSEA sensitivity comparator (top-10% motif percentile, tau=0.90)
                c_j_expr = c_expr[afk_shared_cols]
                c_j_post = q2_j_pct01[row_idx] * c_j_expr[None, :]
                j_ksea_df = run_ksea_permutations(
                    t_stats=c_t_mod,
                    posterior_probs=c_j_post,
                    substrate_genes=c_genes,
                    kinase_accessions=k_shared_accs,
                    tau=0.90,
                    min_support=5,
                    site_trust_mask=None,
                    kinase_expressed_mask=c_j_expr,
                    n_perm=n_perm_q2,
                    seed=SEED + 5_000,
                ).with_columns(
                    pl.lit("Johnson2023_pct_Kshared302").alias("posterior_source"),
                    pl.lit(layer_name).alias("expression_layer"),
                    pl.lit(cname).alias("contrast_name"),
                )
                ksea_tables.append(j_ksea_df)

                # M1 vs Q1c concordance at primary tau = 0.25
                if c_q1c is not None:
                    m1_25 = k_df.filter(
                        (pl.col("posterior_source") == "M1_static_expr_gated") & (pl.col("tau") == 0.25)
                    )
                    q1_25 = k_df.filter(
                        (pl.col("posterior_source") == "Q1c_context_fusion") & (pl.col("tau") == 0.25)
                    )
                    z1 = m1_25["ksea_z"].to_numpy()
                    z2 = q1_25["ksea_z"].to_numpy()
                    both = np.isfinite(z1) & np.isfinite(z2)
                    if int(np.sum(both)) >= 3 and float(np.std(z1[both])) > 0.0 and float(np.std(z2[both])) > 0.0:
                        rho_c = float(stats.spearmanr(z1[both], z2[both])[0])
                    else:
                        rho_c = np.nan
                    conc_rows.append(
                        {
                            "expression_layer": layer_name,
                            "contrast_name": cname,
                            "n_both_eligible": int(np.sum(both)),
                            "spearman_m1_vs_q1c_tau025": rho_c,
                        }
                    )

                # Q2c decoupled bootstrap + parsimonious confounder sensitivity (exact trust & expr parity!)
                if layer_name == "raw" and cname in q2c_contrasts:
                    c_trust = q2_trust_mask[row_idx]
                    boot_c = run_decoupled_patient_bootstrap_q2c(
                        y_mat=combat_df.loc[c_sids, sample_cols_q2].to_numpy(dtype=np.float64),
                        group_mask=masks_q2[cname],
                        posterior_probs=c_afk * c_expr[None, :],
                        kinase_accessions=kinase_accs,
                        site_trust_mask=c_trust,
                        kinase_expressed_mask=c_expr,
                        n_boot=n_boot_q2,
                        seed=SEED,
                    )
                    q2c_boot_tables.append(
                        boot_c["per_kinase_stability"].with_columns(pl.lit(cname).alias("contrast_name"))
                    )
                    q2c_boot_summaries[cname] = {
                        k: v for k, v in boot_c.items() if k != "per_kinase_stability"
                    }
                    gmap_c = dict(zip(sample_cols_q2, masks_q2[cname].tolist()))
                    sens_c = run_parsimonious_confounder_sensitivity_q2c(
                        phospho_raw_df=combat_df.loc[c_sids, sample_cols_q2],
                        phospho_wu_resid_df=wu_resid_df,
                        clinical_df=clin_df,
                        group_mask_by_sample=gmap_c,
                        posterior_probs=c_afk * c_expr[None, :],
                        kinase_accessions=kinase_accs,
                        site_ids_order=c_sids,
                        site_trust_mask=c_trust,
                        kinase_expressed_mask=c_expr,
                    )
                    q2c_sens_tables.append(
                        sens_c["concordance_summary"].with_columns(pl.lit(cname).alias("contrast_name"))
                    )
                    q2c_z_arm_tables.append(
                        sens_c["kinase_z_by_arm"].with_columns(pl.lit(cname).alias("contrast_name"))
                    )

        ksea_all_df = pl.concat(ksea_tables)
        conc_df = (
            pl.DataFrame(conc_rows)
            if conc_rows
            else pl.DataFrame(
                schema={
                    "expression_layer": pl.Utf8,
                    "contrast_name": pl.Utf8,
                    "n_both_eligible": pl.Int32,
                    "spearman_m1_vs_q1c_tau025": pl.Float64,
                }
            )
        )
        atomic_write_csv(p_q2b_ksea, ksea_all_df)
        atomic_write_csv(p_q2b_conc, conc_df)
        atomic_write_csv(p_q2c_stab, pl.concat(q2c_boot_tables))
        atomic_write_json(p_q2c_boot_sum, q2c_boot_summaries)
        atomic_write_csv(p_q2c_sens, pl.concat(q2c_sens_tables))
        atomic_write_csv(p_q2c_z_arm, pl.concat(q2c_z_arm_tables))
        outputs_written.extend(s4_req)
        _record_ckpt(
            "stage4_q2",
            {
                "dark_site_summary": dark_summary,
                "q1c_passed_gate": bool(s3_meta_info.get("q1c_passed_gate", False)),
                "q1c_deployment_recommendation": s3_meta_info.get("q1c_deployment_recommendation"),
                "q2a_total_rows": int(q2a_all_df.height),
                "q2b_total_rows": int(ksea_all_df.height),
                "q2c_contrasts_evaluated": list(q2c_contrasts),
            },
            time.perf_counter() - t4,
        )

    # =========================================================================
    # STAGE 5: Q3a DepMap 24Q4 All Breast Subtypes + 9-Alias Harmonization + Attrition
    # =========================================================================
    p_inter = res_dir / "q3a_cellline_intersection_counts.csv"
    p_q3a_ladder = res_dir / "q3a_essentiality_ladder.csv"
    p_q3a_attr = res_dir / "q3a_confounding_attrition.json"
    s5_req = [p_inter, p_q3a_ladder, p_q3a_attr]

    if _is_done("stage5_q3a", s5_req):
        resumed_stages.append("stage5_q3a")
        stage_timings["stage5_q3a"] = _load_ckpt_elapsed("stage5_q3a")
        outputs_written.extend(s5_req + [_ckpt_path("stage5_q3a")])
        q3a_all_df = pl.read_csv(p_q3a_ladder)
    else:
        t5 = time.perf_counter()
        chronos_pd = pl.read_parquet(PROCESSED_DIR / "depmap24q4_breast_chronos.parquet").to_pandas().set_index("ModelID")
        expr_pd = pl.read_parquet(PROCESSED_DIR / "depmap24q4_breast_expression_tpm_logp1.parquet").to_pandas().set_index("ModelID")
        depmap_meta = build_depmap_breast_metadata(
            RAW_DIR / "depmap_24q4/Model.csv",
            RAW_DIR / "depmap_24q4/ModelCondition.csv",
            RAW_DIR / "depmap_24q4/CRISPRInferredModelGrowthRate.csv",
            RAW_DIR / "depmap_24q4/CRISPRScreenMap.csv",
            chronos_df=chronos_pd,
            expr_df=expr_pd,
        )
        # Gate V2 HB-5 #6: All 5 mandatory breast subtype arms & all 372 AFK kinases (9 aliases resolved in depmap_q3a!)
        q3a_cands = (
            ["AKT1", "MTOR", "CDK1", "PLK1", "GSK3B", "ADRBK1", "RSKR"]
            if mode == "smoke"
            else afk_meta_df["kinase_name"].to_list()
        )
        subtype_arms = (
            ("HER2+", "primary_inclusive"),
            ("HER2+", "her2_pure"),
            ("TNBC", "primary_inclusive"),
            ("TNBC", "tnbc_basal_only"),
            ("Luminal", "primary_inclusive"),
        )
        n_perm_q3a = 200 if mode == "smoke" else 10_000

        ladder_tables: list[pl.DataFrame] = []
        attrition_summary: dict[str, Any] = {}
        prefit_tbl: pl.DataFrame | None = None

        for t_sub, s_mode in subtype_arms:
            res_arm = run_q3a_hlth20177_ladder(
                chronos_df=chronos_pd,
                meta_df=depmap_meta,
                candidate_genes=q3a_cands,
                target_subtype=t_sub,
                sensitivity_mode=s_mode,
                n_perm=n_perm_q3a,
                seed=SEED,
            )
            if prefit_tbl is None:
                prefit_tbl = res_arm["prefit_intersection_table"]
            comb = pl.concat([res_arm["discovery_results"], res_arm["quarantined_controls"]])
            ladder_tables.append(comb)

            # Confounding attrition audit: Model 0 unadjusted vs adjusted arms
            d_only = res_arm["discovery_results"]
            m0_hits = set(
                d_only.filter(
                    (pl.col("model_arm") == "Model0_unadjusted") & (pl.col("beta") < 0.0) & (pl.col("p_perm_fl") < 0.05)
                )["gene_symbol"].to_list()
            )
            m1_hits = set(
                d_only.filter(
                    (pl.col("model_arm") == "Model1a_growth_avana") & (pl.col("beta") < 0.0) & (pl.col("p_perm_fl") < 0.05)
                )["gene_symbol"].to_list()
            )
            m4b_hits = set(
                d_only.filter(
                    (pl.col("model_arm") == "Model4b_orthogonal_full_chronos_prolif")
                    & (pl.col("beta") < 0.0)
                    & (pl.col("p_perm_fl") < 0.05)
                )["gene_symbol"].to_list()
            )
            attrition_summary[f"{t_sub}__{s_mode}"] = {
                "n_model0_raw_hits_p005": len(m0_hits),
                "n_surviving_growth_avana_p005": len(m0_hits & m1_hits),
                "n_surviving_orthogonal_prolif_p005": len(m0_hits & m4b_hits),
                "arm_diagnostics": res_arm["arm_diagnostics"].to_dicts(),
            }

        q3a_all_df = pl.concat(ladder_tables)
        atomic_write_csv(p_inter, prefit_tbl)
        atomic_write_csv(p_q3a_ladder, q3a_all_df)
        atomic_write_json(p_q3a_attr, attrition_summary)
        outputs_written.extend(s5_req)
        _record_ckpt(
            "stage5_q3a",
            {
                "n_candidates_requested": len(q3a_cands),
                "n_subtype_arms": len(subtype_arms),
                "n_total_ladder_rows": int(q3a_all_df.height),
            },
            time.perf_counter() - t5,
        )

    # =========================================================================
    # STAGE 6: Q3b Adjusted Surviving Kinases + Exact Human Kinome 10x Selectivity
    # =========================================================================
    p_q3b_short = res_dir / "q3b_inhibitor_shortlist.csv"
    p_q3b_sel = res_dir / "q3b_selectivity_audit.csv"
    p_q3b_excl = res_dir / "q3b_excluded_compounds_log.csv"
    s6_req = [p_q3b_short, p_q3b_sel, p_q3b_excl]

    if _is_done("stage6_q3b", s6_req):
        resumed_stages.append("stage6_q3b")
        stage_timings["stage6_q3b"] = _load_ckpt_elapsed("stage6_q3b")
        outputs_written.extend(s6_req + [_ckpt_path("stage6_q3b")])
    else:
        s6_summary, s6_paths, dt6 = _execute_stage6_q3b(
            res_dir=res_dir,
            mode=mode,
            ksea_all_df=ksea_all_df,
            q3a_all_df=q3a_all_df,
            afk_meta_df=afk_meta_df,
            kinase_accs=kinase_accs,
            allow_network=allow_network,
        )
        outputs_written.extend(s6_paths)
        _record_ckpt("stage6_q3b", s6_summary, dt6)

    # =========================================================================
    # FINAL REPRODUCIBILITY MANIFEST (`repro.json`)
    # =========================================================================
    total_sec = time.perf_counter() - t_start
    repro = {
        "project": "alphafold-kinome-brca",
        "mode": mode,
        "seed": SEED,
        "pythonhashseed_env": os.environ.get("PYTHONHASHSEED"),
        "git_head_sha": _git_head_sha(),
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "python_version": sys.version,
        "platform": platform.platform(),
        "package_versions": _installed_pkg_versions(),
        "resumed_stages": resumed_stages,
        "stage_timings_sec": stage_timings,
        "total_elapsed_sec": round(total_sec, 3),
        "peak_rss_mb": round(_peak_rss_mb(), 2),
        "dataset_manifest_sha256": sha256_file(REPO_ROOT / "data/dataset_manifest.json"),
        "outputs": {
            str(p.relative_to(REPO_ROOT) if p.is_relative_to(REPO_ROOT) else p): {
                "bytes": p.stat().st_size,
                "sha256": sha256_file(p),
            }
            for p in outputs_written
            if p.exists()
        },
    }
    repro_path = res_dir / "repro.json"
    atomic_write_json(repro_path, repro)
    return repro


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="AlphaFold Kinome x CPTAC-BRCA Pipeline Orchestrator")
    parser.add_argument("--mode", choices=("smoke", "full"), default="smoke")
    parser.add_argument("--out-dir", type=Path, default=None)
    parser.add_argument("--offline", action="store_true", help="Disable network calls (cache-only)")
    parser.add_argument("--force", action="store_true", help="Ignore existing checkpoints and recompute all stages")
    parser.add_argument(
        "--stage6-only",
        action="store_true",
        help="Surgically recompute ONLY Stage 6 (Q3b) from existing Stage 4/5 outputs without touching Stages 0-5",
    )
    args = parser.parse_args(argv)

    if args.stage6_only:
        repro = run_stage6_only(mode=args.mode, out_dir=args.out_dir, allow_network=not args.offline)
        print(
            f"[run_pipeline] --stage6-only mode={repro['mode']} COMPLETE in "
            f"{repro['stage_timings_sec']['stage6_q3b']:.1f}s | outputs={len(repro['outputs'])}"
        )
        return 0

    repro = run_pipeline(mode=args.mode, out_dir=args.out_dir, allow_network=not args.offline, force=args.force)
    print(
        f"[run_pipeline] mode={repro['mode']} COMPLETE in {repro['total_elapsed_sec']:.1f}s "
        f"| resumed={len(repro['resumed_stages'])} | peak_rss={repro['peak_rss_mb']:.1f} MB "
        f"| outputs={len(repro['outputs'])}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
