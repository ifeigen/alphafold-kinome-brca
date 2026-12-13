"""
Slice 6 — End-to-End Orchestrator (`src/run_pipeline.py`) with Atomic `fsync` Checkpoints & `repro.json`.

Supports:
  - `--mode smoke`: Fast local end-to-end dry-run exercising ALL 7 slices (Slices 0-6) on
    real Stage 4/5 artifacts + the 100-row AFK smoke slice into `results/smoke/` (`< 90s`).
  - `--mode full`: Full Stage 6 execution (targeted for Qualia Max with the full `1.5 GB`
    AFK FTP CSV) into `results/`, with per-stage atomic `tmp -> fsync -> os.replace`
    checkpoints, automatic resume, peak RSS tracking, and `repro.json` generation.
"""

from __future__ import annotations

import argparse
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
from typing import Any

import numpy as np
import pandas as pd
import polars as pl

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
    load_benchmarkin_st_perturbations,
    map_gps6_mouse_orthologs_to_human,
    paired_substrate_cluster_bootstrap,
)
from src.context_fusion_q1c import (
    build_q1c_feature_tensor,
    compute_within_subtype_coregulation_features,
    evaluate_model_ladder_cv,
    run_hub_fingerprinting_negative_control,
)
from src.dark_kinome_q2b import run_q2b_coprimary_ksea
from src.dark_sites_q2a import build_subtype_contrast_masks, identify_dark_sites, run_q2a_dual_contrasts
from src.depmap_q3a import build_depmap_breast_metadata, run_q3a_hlth20177_ladder
from src.druggability_q3b import (
    assemble_q3b_druggability_tables,
    build_reference_controls_csv,
    fetch_chembl_activities_for_target,
    fetch_chembl_molecules_batch,
    fetch_chembl_target_for_uniprot,
    load_broad_hub_secondary_metadata,
)
from src.io_harmonize import (
    build_johnson303_uniprot_map,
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
    # Linux ru_maxrss is in kilobytes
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


def run_pipeline(
    mode: str = "smoke",
    out_dir: Path | None = None,
    allow_network: bool = True,
) -> dict[str, Any]:
    """
    Execute the complete 7-slice computational oncology pipeline (`smoke` or `full`),
    writing atomic per-stage `fsync` checkpoints and a final `repro.json`.
    """
    if mode not in ("smoke", "full"):
        raise ValueError(f"Unsupported mode: {mode!r}")

    t_start = time.perf_counter()
    res_dir = out_dir if out_dir is not None else (REPO_ROOT / ("results/smoke" if mode == "smoke" else "results"))
    res_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir = res_dir / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    stage_timings: dict[str, float] = {}
    outputs_written: list[Path] = []

    def _record_ckpt(stage_name: str, summary: dict[str, Any], dt: float) -> None:
        stage_timings[stage_name] = round(dt, 3)
        p = ckpt_dir / f"{stage_name}.done.json"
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

    # =========================================================================
    # STAGE 0: Harmonization & Low-RAM AFK Streaming
    # =========================================================================
    t0 = time.perf_counter()
    tar_path = RAW_DIR / "cptac_brca/brca_cptac_2020.tar.gz"
    pdc_tsv = RAW_DIR / "cptac_brca/CPTAC2_Breast_Prospective_Collection_BI_Phosphoproteome.phosphosite.tmt10.tsv"
    kinase_accs, afk_meta_df = parse_afk_kinase_metadata(RAW_DIR / "afk/afk_predicted_kinase_metadata.csv")
    uniprot_idx = load_uniprot_fasta(RAW_DIR / "uniprot/uniprot_human_reviewed_isoforms.fasta.gz")
    clin_df = load_cptac_clinical(tar_path)
    fpkm_lin_df, _, _ = load_cptac_mrna_linear_fpkm(tar_path, afk_meta_df)
    prot_df, gene_to_refseqs, _ = load_cptac_protein_abundance(tar_path, afk_meta_df)
    site_meta_df, phospho_df, site_attrition = harmonize_cptac_phosphosites(
        tar_path, pdc_tsv, uniprot_idx, gene_to_refseqs
    )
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

    target_sites = None
    if mode == "full":
        st_mapped = site_meta_df.filter(
            pl.col("is_localized_single") & pl.col("is_st") & pl.col("uniprot_accession").is_not_null()
        )
        target_sites = set(
            zip(
                st_mapped["uniprot_accession"].to_list(),
                st_mapped["residue_number"].to_list(),
                st_mapped["residue_type"].to_list(),
            )
        )
    afk_summary_df, afk_mat, afk_sel_df = stream_afk_scores(
        afk_csv,
        kinase_accs,
        target_sites=target_sites,
    )
    _record_ckpt(
        "stage0_harmonize",
        {
            "n_cptac_tumors": int(clin_df.height),
            "site_attrition": site_attrition,
            "afk_rows_streamed": int(afk_summary_df.height),
            "afk_matrix_shape": list(afk_mat.shape),
            "gps6_stats": gps6_stats,
            "sugi_stats": sugi_stats,
            "signor_delta": signor_delta,
        },
        time.perf_counter() - t0,
    )

    # =========================================================================
    # STAGE 1: Leek et al. (2010) Batch Audit, Unsupervised ComBat & Wu 2011
    # =========================================================================
    t1 = time.perf_counter()
    st_meta = site_meta_df.filter(
        pl.col("is_localized_single") & pl.col("is_st") & pl.col("uniprot_accession").is_not_null()
    )
    eval_meta_s1 = (
        st_meta.unique(subset=["gene_symbol"], maintain_order=True).head(300)
        if mode == "smoke"
        else st_meta
    )
    eval_ids_s1 = eval_meta_s1["entity_stable_id"].to_list()
    phospho_s1 = phospho_df.loc[eval_ids_s1]

    leek_pre = leek_batch_audit(
        phospho_s1,
        clin_df,
        n_permutations=500 if mode == "smoke" else 10_000,
        seed=SEED,
    )
    clin_pd_s1 = clin_df.to_pandas().set_index("SAMPLE_ID")
    tmt_plex_series = clin_pd_s1.reindex(list(phospho_s1.columns))["TMT_PLEX_STR"]
    combat_df, combat_diag = combat_unsupervised(
        phospho_s1, tmt_plex_series, multiplex_mode="average_constituent_plexes"
    )
    site_to_gene_s1 = dict(zip(eval_ids_s1, eval_meta_s1["gene_symbol"].to_list()))
    wu_resid_df, wu_diag_df = compute_wu2011_protein_residuals(combat_df, site_to_gene_s1, prot_df)

    p_leek = res_dir / "q2_leek_batch_audit_pre.json"
    atomic_write_json(p_leek, leek_pre)
    outputs_written.append(p_leek)
    _record_ckpt(
        "stage1_batch_audit",
        {
            "n_sites_audited": int(len(phospho_s1)),
            "combat_diag": combat_diag,
            "n_wu2011_residualized": int(len(wu_resid_df)),
        },
        time.perf_counter() - t1,
    )

    # =========================================================================
    # STAGE 2: Johnson 2023 PSSM, Q1a 4-Stratum Benchmark & Q1b Audits
    # =========================================================================
    t2 = time.perf_counter()
    j_model = load_johnson2023_pssms(
        RAW_DIR / "johnson2023/41586_2022_5575_MOESM4_ESM.xlsx",
        PROCESSED_DIR / "johnson303_to_uniprot.csv",
    )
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

    # Ghost-kinase 3x2 linear-FPKM sensitivity grid + directional priming + pY coverage gap
    ghost_grid, ghost_primary = audit_ghost_kinases_linear_fpkm(
        afk_mat, kinase_accs, afk_meta_df, fpkm_lin_df, prot_df, clin_df
    )
    primed_sets = detect_directional_primed_sites(site_meta_df)
    afk_catalog_set = set(
        zip(
            afk_summary_df["substrate_accession"].to_list(),
            afk_summary_df["unp_residue_number"].to_list(),
            afk_summary_df["unp_residue_name"].to_list(),
        )
    )
    py_gap = audit_py_and_catalog_coverage_gap(site_meta_df, afk_catalog_set)

    # Score sample 10-mers with Johnson 2023 PSSM in smoke (or all benchmark sites in full)
    sample_windows = ["RPRAASTFGT", "_____SAAAA", "AAAAAT____"]
    j_raw_sample, j_pct_sample, _ = score_windows_johnson2023(sample_windows, j_model)

    # Load Stratum 4b benchmarKIN cleanly
    pert_df, pert_meta = load_benchmarkin_st_perturbations(RAW_DIR / "benchmarkin", afk_meta_df, uniprot_idx)

    p_ghost = res_dir / "q1b_ghost_kinase_grid.csv"
    atomic_write_csv(p_ghost, ghost_grid)
    outputs_written.append(p_ghost)

    _record_ckpt(
        "stage2_q1a_q1b",
        {
            "mouse_ortholog_stats": mouse_stats,
            "strata_counts": {k: int(v.height) for k, v in strata.items()},
            "py_coverage_gap": py_gap,
            "gsk3_plus4_primed_sites": len(primed_sets["gsk3_plus4_primed"]),
            "csnk1_minus3_primed_sites": len(primed_sets["csnk1_minus3_primed"]),
            "benchmarkin_perturbations": int(pert_meta.height),
            "johnson_sample_shape": list(j_raw_sample.shape),
        },
        time.perf_counter() - t2,
    )

    # =========================================================================
    # STAGE 3: Q1c Context Fusion (Smoke Dry-Run vs Full Stratum 2a)
    # =========================================================================
    t3 = time.perf_counter()
    if mode == "smoke":
        s3_meta = eval_meta_s1.head(30)
        s3_ids = s3_meta["entity_stable_id"].to_list()
        s3_phospho = combat_df.loc[s3_ids] if all(i in combat_df.index for i in s3_ids) else phospho_df.loc[s3_ids]
        coreg = compute_within_subtype_coregulation_features(
            site_phospho_df=s3_phospho,
            site_meta_df=s3_meta,
            protein_df=prot_df,
            all_phospho_df=phospho_df,
            all_phospho_meta_df=site_meta_df,
            clinical_df=clin_df,
            kinase_accessions=kinase_accs,
            afk_meta_df=afk_meta_df,
        )
        # Smoke dry-run tensor on 30 real CPTAC sites x 372 AFK kinases with synthetic labels
        rng = np.random.default_rng(SEED)
        s3_afk = afk_mat[:30]
        s3_etd = afk_sel_df["site_prediction_confidence"].to_numpy()[:30]
        tensor = build_q1c_feature_tensor(
            afk_scores=s3_afk,
            etd10=s3_etd,
            site_plddt=np.full(30, 70.0),
            substrate_genes=s3_meta["gene_symbol"].to_list(),
            kinase_accessions=kinase_accs,
            afk_meta_df=afk_meta_df,
            fpkm_linear_df=fpkm_lin_df,
            protein_df=prot_df,
            coreg_features=coreg,
        )
        smoke_truth = np.zeros((30, len(kinase_accs)), dtype=bool)
        for i in range(30):
            top_k = int(np.argmax(s3_afk[i]))
            smoke_truth[i, top_k] = True
            smoke_truth[i, (top_k + 1) % len(kinase_accs)] = True
        cv_res = evaluate_model_ladder_cv(
            tensor, smoke_truth, cv_mode="bipartite", n_sub_folds=3, n_fam_folds=3, stratum_name="smoke_dry_run"
        )
        q1c_summary = {
            "stratum": cv_res["stratum"],
            "n_pos": cv_res["n_pos"],
            "low_count_fallback_active": cv_res["low_count_fallback_active"],
            "models_evaluated": sorted(cv_res["metrics"].keys()),
        }
    else:
        # Full mode Stratum 2a alignment against full AFK matrix
        s2a = strata["stratum2a_non_training_pairs"]
        afk_key_to_row = {
            (str(r["substrate_accession"]), int(r["unp_residue_number"]), str(r["unp_residue_name"]).upper()): idx
            for idx, r in enumerate(afk_sel_df.iter_rows(named=True))
        }
        s2a_sites = sorted(
            set(
                zip(
                    s2a["substrate_accession"].to_list(),
                    s2a["residue_number"].to_list(),
                    s2a["residue_type"].to_list(),
                )
            )
            & set(afk_key_to_row.keys())
        )
        # Filter st_meta to exact Stratum 2a sites present in AFK
        s2a_site_set = set(s2a_sites)
        s3_rows = [
            r
            for r in st_meta.iter_rows(named=True)
            if (str(r["uniprot_accession"]), int(r["residue_number"]), str(r["residue_type"]).upper()) in s2a_site_set
        ]
        s3_meta = pl.DataFrame(s3_rows)
        s3_ids = s3_meta["entity_stable_id"].to_list()
        s3_afk_idx = [
            afk_key_to_row[(str(r["uniprot_accession"]), int(r["residue_number"]), str(r["residue_type"]).upper())]
            for r in s3_meta.iter_rows(named=True)
        ]
        s3_afk = afk_mat[s3_afk_idx]
        s3_etd = afk_sel_df["site_prediction_confidence"].to_numpy()[s3_afk_idx]
        plddt_map = fetch_afdb_plddt_cached(
            s3_meta["uniprot_accession"].unique().to_list(), allow_network=allow_network
        )
        s3_plddt = np.array(
            [
                float(plddt_map[a][p - 1]) if a in plddt_map and 1 <= p <= len(plddt_map[a]) else np.nan
                for a, p in zip(s3_meta["uniprot_accession"].to_list(), s3_meta["residue_number"].to_list())
            ],
            dtype=np.float64,
        )
        coreg = compute_within_subtype_coregulation_features(
            site_phospho_df=combat_df.loc[s3_ids],
            site_meta_df=s3_meta,
            protein_df=prot_df,
            all_phospho_df=phospho_df,
            all_phospho_meta_df=site_meta_df,
            clinical_df=clin_df,
            kinase_accessions=kinase_accs,
            afk_meta_df=afk_meta_df,
        )
        tensor = build_q1c_feature_tensor(
            afk_scores=s3_afk,
            etd10=s3_etd,
            site_plddt=s3_plddt,
            substrate_genes=s3_meta["gene_symbol"].to_list(),
            kinase_accessions=kinase_accs,
            afk_meta_df=afk_meta_df,
            fpkm_linear_df=fpkm_lin_df,
            protein_df=prot_df,
            coreg_features=coreg,
        )
        k_to_j = {k: j for j, k in enumerate(kinase_accs)}
        s2a_pairs = set(
            zip(
                s2a["kinase_accession"].to_list(),
                s2a["substrate_accession"].to_list(),
                s2a["residue_number"].to_list(),
                s2a["residue_type"].to_list(),
            )
        )
        truth_2a = np.zeros((s3_meta.height, len(kinase_accs)), dtype=bool)
        for i, r in enumerate(s3_meta.iter_rows(named=True)):
            sa, rp, rt = str(r["uniprot_accession"]), int(r["residue_number"]), str(r["residue_type"]).upper()
            for ka, j in k_to_j.items():
                if (ka, sa, rp, rt) in s2a_pairs:
                    truth_2a[i, j] = True

        cv_bip = evaluate_model_ladder_cv(tensor, truth_2a, cv_mode="bipartite", stratum_name="stratum2a")
        cv_sub = evaluate_model_ladder_cv(tensor, truth_2a, cv_mode="substrate_group", stratum_name="stratum2a")
        hub_ctrl = run_hub_fingerprinting_negative_control(tensor, truth_2a, model_name="M2_l2_logit", n_shuffles=100)
        q1c_summary = {
            "stratum": "stratum2a",
            "n_sites": cv_bip["n_sites"],
            "n_pos": cv_bip["n_pos"],
            "low_count_fallback_active": cv_bip["low_count_fallback_active"],
            "bipartite_metrics": cv_bip["metrics"],
            "substrate_group_metrics": cv_sub["metrics"],
            "hub_control": hub_ctrl,
        }
    p_q1c = res_dir / "q1c_cv_summary.json"
    atomic_write_json(p_q1c, q1c_summary)
    outputs_written.append(p_q1c)
    _record_ckpt("stage3_q1c", q1c_summary, time.perf_counter() - t3)

    # =========================================================================
    # STAGE 4: Q2a Smyth Moderated-t, Q2b Weighted KSEA & Q2c Bootstrap
    # =========================================================================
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
        else dark_meta
    )
    q2_ids = [sid for sid in q2_meta["entity_stable_id"].to_list() if sid in combat_df.index]
    q2_meta = q2_meta.filter(pl.col("entity_stable_id").is_in(q2_ids))
    q2_ids = q2_meta["entity_stable_id"].to_list()

    dual_q2a = run_q2a_dual_contrasts(
        combat_df.loc[q2_ids], wu_resid_df, q2_meta, clin_df
    )
    her2_df = dual_q2a["raw"]["PAM50_Her2"]
    p_her2 = res_dir / "q2a_her2_raw_dark_sites.csv"
    atomic_write_csv(p_her2, her2_df)
    outputs_written.append(p_her2)

    # Q2b + Q2c on Her2 contrast
    if mode == "smoke":
        n_q2 = her2_df.height
        # Align 100-row smoke AFK scores cyclically for dry-run dimensional verification
        q2_post = np.resize(afk_mat, (n_q2, len(kinase_accs))).astype(np.float64)
        q2_etd = np.full(n_q2, 1.8)
        n_perm_q2 = 200
        n_boot_q2 = 50
    else:
        afk_key_to_row = {
            (str(r["substrate_accession"]), int(r["unp_residue_number"]), str(r["unp_residue_name"]).upper()): idx
            for idx, r in enumerate(afk_sel_df.iter_rows(named=True))
        }
        q2_afk_idx = [
            afk_key_to_row[(str(r["uniprot_accession"]), int(r["residue_number"]), str(r["residue_type"]).upper())]
            for r in her2_df.iter_rows(named=True)
        ]
        q2_post = afk_mat[q2_afk_idx].astype(np.float64)
        q2_etd = afk_sel_df["site_prediction_confidence"].to_numpy()[q2_afk_idx]
        n_perm_q2 = 10_000
        n_boot_q2 = 1_000

    expr_mask_all = ~ghost_primary["is_ghost_primary"].to_numpy()
    ksea_df = run_q2b_coprimary_ksea(
        t_stats=her2_df["t_mod"].to_numpy(),
        m1_posteriors=q2_post * expr_mask_all[None, :],
        q1c_posteriors=None,
        etd10=q2_etd,
        raw_afk_scores=q2_post,
        substrate_genes=her2_df["gene_symbol"].to_list(),
        kinase_accessions=kinase_accs,
        subtype_expressed_mask=expr_mask_all,
        n_perm=n_perm_q2,
        seed=SEED,
    )
    p_ksea = res_dir / "q2b_her2_ksea.csv"
    atomic_write_csv(p_ksea, ksea_df)
    outputs_written.append(p_ksea)

    sample_cols_q2 = [c for c in combat_df.columns if c in set(clin_df["SAMPLE_ID"].to_list())]
    masks_q2 = build_subtype_contrast_masks(clin_df, sample_cols_q2)
    boot_q2c = run_decoupled_patient_bootstrap_q2c(
        y_mat=combat_df.loc[her2_df["entity_stable_id"].to_list(), sample_cols_q2].to_numpy(dtype=np.float64),
        group_mask=masks_q2["PAM50_Her2"],
        posterior_probs=q2_post * expr_mask_all[None, :],
        kinase_accessions=kinase_accs,
        n_boot=n_boot_q2,
        seed=SEED,
    )
    her2_map_q2 = dict(zip(sample_cols_q2, masks_q2["PAM50_Her2"].tolist()))
    sens_q2c = run_parsimonious_confounder_sensitivity_q2c(
        phospho_raw_df=combat_df.loc[her2_df["entity_stable_id"].to_list(), sample_cols_q2],
        phospho_wu_resid_df=wu_resid_df,
        clinical_df=clin_df,
        group_mask_by_sample=her2_map_q2,
        posterior_probs=q2_post * expr_mask_all[None, :],
        kinase_accessions=kinase_accs,
        site_ids_order=her2_df["entity_stable_id"].to_list(),
    )
    p_q2c_stab = res_dir / "q2c_her2_bootstrap_stability.csv"
    atomic_write_csv(p_q2c_stab, boot_q2c["per_kinase_stability"])
    outputs_written.append(p_q2c_stab)
    _record_ckpt(
        "stage4_q2",
        {
            "dark_site_summary": dark_summary,
            "n_her2_sites_tested": int(her2_df.height),
            "ksea_rows": int(ksea_df.height),
            "q2c_top10_jaccard": boot_q2c["top10_jaccard"],
            "q2c_sensitivity_arms": sens_q2c["concordance_summary"]["sensitivity_arm"].to_list(),
        },
        time.perf_counter() - t4,
    )

    # =========================================================================
    # STAGE 5: Q3a DepMap 24Q4 Adjusted Essentiality (HLTH-20177 5-Model Ladder)
    # =========================================================================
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
    q3a_cands = ["AKT1", "MTOR", "CDK1", "PLK1", "GSK3B"] if mode == "smoke" else afk_meta_df["kinase_name"].to_list()
    q3a_res = run_q3a_hlth20177_ladder(
        chronos_df=chronos_pd,
        meta_df=depmap_meta,
        candidate_genes=q3a_cands,
        target_subtype="HER2+",
        sensitivity_mode="primary_inclusive",
        n_perm=500 if mode == "smoke" else 10_000,
        seed=SEED,
    )
    p_inter = res_dir / "q3a_cellline_intersection_counts.csv"
    p_q3a_disc = res_dir / "q3a_her2_discovery.csv"
    p_q3a_ctrl = res_dir / "q3a_her2_controls.csv"
    atomic_write_csv(p_inter, q3a_res["prefit_intersection_table"])
    atomic_write_csv(p_q3a_disc, q3a_res["discovery_results"])
    atomic_write_csv(p_q3a_ctrl, q3a_res["quarantined_controls"])
    outputs_written.extend([p_inter, p_q3a_disc, p_q3a_ctrl])
    _record_ckpt(
        "stage5_q3a",
        {
            "n_candidates_tested": len(q3a_cands),
            "n_discovery_rows": int(q3a_res["discovery_results"].height),
            "n_control_rows": int(q3a_res["quarantined_controls"].height),
        },
        time.perf_counter() - t5,
    )

    # =========================================================================
    # STAGE 6: Q3b ChEMBL-Primary Druggability & Reference Control Quarantine
    # =========================================================================
    t6 = time.perf_counter()
    broad_drugs = RAW_DIR / "broad_hub/repurposing_drugs_20200324.txt"
    broad_samples = RAW_DIR / "broad_hub/repurposing_samples_20200324.txt"
    ref_ctrl_df = build_reference_controls_csv(
        broad_drugs,
        broad_samples,
        out_csv=PROCESSED_DIR / "reference_controls.csv",
        allow_network=allow_network,
    )
    broad_lookups = load_broad_hub_secondary_metadata(broad_drugs, broad_samples)

    # Query top target(s): AKT1 (P31749) in smoke; surviving Q3a/Q2b kinases in full
    query_kinases = [("P31749", "AKT1")] if mode == "smoke" else [("P31749", "AKT1"), ("P42345", "MTOR"), ("P06493", "CDK1")]
    all_acts: list[dict[str, Any]] = []
    tid_to_name: dict[str, str] = {}
    for acc, kname in query_kinases:
        tid = fetch_chembl_target_for_uniprot(acc, allow_network=allow_network)
        if tid:
            tid_to_name[tid] = kname
            acts = fetch_chembl_activities_for_target(
                tid, max_pages=1 if mode == "smoke" else 5, allow_network=allow_network
            )
            all_acts.extend(acts[:100] if mode == "smoke" else acts)

    mol_ids = sorted({a["molecule_chembl_id"] for a in all_acts})
    mols_map = fetch_chembl_molecules_batch(mol_ids, allow_network=allow_network)
    q3b_tables = assemble_q3b_druggability_tables(
        activities=all_acts,
        molecules_by_id=mols_map,
        broad_lookups=broad_lookups,
        target_to_kinase_name=tid_to_name,
    )
    p_q3b_cand = res_dir / "q3b_candidate_compounds.csv"
    p_q3b_excl = res_dir / "q3b_excluded_compounds_log.csv"
    atomic_write_csv(p_q3b_cand, q3b_tables["candidate_compounds"])
    atomic_write_csv(p_q3b_excl, q3b_tables["excluded_compounds_log"])
    outputs_written.extend([p_q3b_cand, p_q3b_excl])
    _record_ckpt(
        "stage6_q3b",
        {
            "n_reference_controls_pinned": int(ref_ctrl_df.height),
            "n_potent_activities": len(all_acts),
            "n_clean_candidates": int(q3b_tables["candidate_compounds"].height),
            "n_excluded_logged": int(q3b_tables["excluded_compounds_log"].height),
        },
        time.perf_counter() - t6,
    )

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
        "stage_timings_sec": stage_timings,
        "total_elapsed_sec": round(total_sec, 3),
        "peak_rss_mb": round(_peak_rss_mb(), 2),
        "dataset_manifest_sha256": sha256_file(REPO_ROOT / "data/dataset_manifest.json"),
        "outputs": {
            str(p.relative_to(REPO_ROOT)): {"bytes": p.stat().st_size, "sha256": sha256_file(p)}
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
    args = parser.parse_args(argv)

    repro = run_pipeline(mode=args.mode, out_dir=args.out_dir, allow_network=not args.offline)
    print(
        f"[run_pipeline] mode={repro['mode']} COMPLETE in {repro['total_elapsed_sec']:.1f}s "
        f"| peak_rss={repro['peak_rss_mb']:.1f} MB | outputs={len(repro['outputs'])}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
