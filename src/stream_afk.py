"""
Slice 0 — Low-RAM (< 250 MB) Streaming Ingestion for AlphaFold Kinome & DepMap 24Q4.

Strictly enforces:
  1. 1-based `unp_residue_number` from AlphaFold Kinome (`AFK`) CSV — mechanically
     asserts that the 0-based trailing index in `substrate_id` equals
     `unp_residue_number - 1` and is NEVER used as a residue coordinate.
  2. Line-by-line streaming of `afk_phosphosite_kinase_prediction_score.csv` (1.5 GB)
     into compact `float32` NPZ tensors + Polars Parquet site summaries (< 250 MB RAM).
  3. Row-by-row streaming of DepMap 24Q4 `CRISPRGeneEffect.csv` (428.7 MB) and
     `OmicsExpressionProteinCodingGenesTPMLogp1.csv` (506.6 MB) filtered to breast
     models (`OncotreeLineage == "Breast"`) as `float32` Parquet (< 50 MB RAM).
"""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Iterable

import numpy as np
import polars as pl


def parse_afk_kinase_metadata(meta_csv: Path) -> tuple[list[str], pl.DataFrame]:
    """Load `afk_predicted_kinase_metadata.csv` (372 human S/T kinases; 0 TK)."""
    df = pl.read_csv(meta_csv)
    required = {
        "resource_id",
        "kinase_accession",
        "kinase_taxid",
        "kinase_name",
        "kinase_group",
        "kinase_family",
        "kinase_sequence_checksum",
    }
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"AFK kinase metadata missing columns: {sorted(missing)}")

    # Mechanical contract: AFK v1 human panel has 0 Tyrosine Kinases (TK)
    tk_count = df.filter(pl.col("kinase_group").str.to_uppercase() == "TK").height
    if tk_count != 0:
        raise AssertionError(f"Expected 0 TK entries in AFK v1 human metadata, found {tk_count}")

    df = df.sort("kinase_accession")
    kinase_accessions = df["kinase_accession"].to_list()
    if len(kinase_accessions) != len(set(kinase_accessions)):
        raise AssertionError("Duplicate kinase_accession detected in AFK metadata")
    return kinase_accessions, df


def _verify_one_based_index(substrate_id: str, unp_residue_number: int) -> None:
    """Assert AFK contract: substrate_id trailing index is 0-based (unp_residue_number - 1)."""
    parts = substrate_id.rsplit("_", 1)
    if len(parts) != 2 or not parts[1].isdigit():
        raise ValueError(f"Malformed AFK substrate_id: {substrate_id!r}")
    zero_based = int(parts[1])
    if zero_based != unp_residue_number - 1:
        raise AssertionError(
            f"AFK coordinate contract violated for {substrate_id}: "
            f"trailing 0-based index {zero_based} != unp_residue_number - 1 ({unp_residue_number - 1})"
        )


def stream_afk_scores(
    afk_csv_path: Path,
    kinase_accessions: list[str],
    target_sites: set[tuple[str, int, str]] | None = None,
    out_summary_parquet: Path | None = None,
    out_matrix_npz: Path | None = None,
    max_rows: int | None = None,
) -> tuple[pl.DataFrame, np.ndarray, pl.DataFrame]:
    """
    Stream `afk_phosphosite_kinase_prediction_score.csv` line-by-line (< 250 MB RAM).

    Parameters
    ----------
    afk_csv_path : Path
        Path to full AFK human CSV (1.5 GB) or pinned smoke slice.
    kinase_accessions : list[str]
        Ordered list of 372 AFK kinase UniProt accessions (defines column order).
    target_sites : set[tuple[str, int, str]] | None
        Optional set of `(substrate_accession, unp_residue_number_1based, residue_name)`
        to retain in the dense `float32` score matrix. If `None`, retains all streamed rows
        (intended for smoke slices / small subsets).
    out_summary_parquet : Path | None
        Optional path to write compact site-level summary Parquet across all streamed rows.
    out_matrix_npz : Path | None
        Optional path to write compressed `.npz` containing `scores` (float32, N x 372),
        `kinase_accessions`, `substrate_accessions`, `residue_numbers`, `residue_names`.
    max_rows : int | None
        Optional cap on number of CSV rows read (useful for fast smoke checks).

    Returns
    -------
    summary_df : pl.DataFrame
        Site-level summary across all streamed rows.
    score_matrix : np.ndarray
        Float32 matrix of shape `(N_selected, len(kinase_accessions))`.
    selected_index_df : pl.DataFrame
        Row metadata aligning 1-to-1 with `score_matrix` rows.
    """
    k_to_idx = {acc: i for i, acc in enumerate(kinase_accessions)}
    n_kinases = len(kinase_accessions)

    summary_rows: list[dict[str, object]] = []
    selected_meta: list[dict[str, object]] = []
    matrix_rows: list[np.ndarray] = []

    # Raise CSV field limit safely for ~8 KB JSON kinase_scores payloads
    csv.field_size_limit(max(csv.field_size_limit(), 1 << 20))

    with afk_csv_path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        for row_idx, row in enumerate(reader):
            if max_rows is not None and row_idx >= max_rows:
                break

            substrate_id = row["substrate_id"].strip()
            acc = row["substrate_accession"].strip()
            pos = int(row["unp_residue_number"])
            res = row["unp_residue_name"].strip().upper()
            checksum = row["substrate_sequence_checksum"].strip()
            etd10 = float(row["site_prediction_confidence"])
            tier = row["confidence_classification"].strip().lower()

            if res not in ("S", "T"):
                raise AssertionError(f"Non-S/T residue in AFK v1 row {row_idx}: {res!r}")
            _verify_one_based_index(substrate_id, pos)

            scores_dict: dict[str, float] = json.loads(row["kinase_scores"])
            vec = np.zeros(n_kinases, dtype=np.float32)
            for k_acc, val in scores_dict.items():
                j = k_to_idx.get(k_acc)
                if j is not None:
                    vec[j] = float(val)

            top3_idx = np.argpartition(vec, -3)[-3:]
            top3_idx = top3_idx[np.argsort(vec[top3_idx])[::-1]]
            top1_idx = int(top3_idx[0])
            top1_score = float(vec[top1_idx])
            top1_kinase = kinase_accessions[top1_idx]
            top3_str = ";".join(kinase_accessions[int(i)] for i in top3_idx)

            etd_ge_125 = etd10 >= 1.25
            max_ge_025 = top1_score >= 0.25

            summary_rows.append(
                {
                    "substrate_accession": acc,
                    "unp_residue_number": pos,
                    "unp_residue_name": res,
                    "substrate_sequence_checksum": checksum,
                    "site_prediction_confidence": etd10,
                    "confidence_classification": tier,
                    "top1_kinase": top1_kinase,
                    "top1_score": top1_score,
                    "top3_kinases": top3_str,
                    "etd_ge_125": etd_ge_125,
                    "max_score_ge_025": max_ge_025,
                    "union_trust_pass": etd_ge_125 or max_ge_025,
                }
            )

            key = (acc, pos, res)
            if target_sites is None or key in target_sites:
                matrix_rows.append(vec)
                selected_meta.append(
                    {
                        "substrate_accession": acc,
                        "unp_residue_number": pos,
                        "unp_residue_name": res,
                        "substrate_sequence_checksum": checksum,
                        "site_prediction_confidence": etd10,
                        "confidence_classification": tier,
                    }
                )

    summary_df = pl.DataFrame(summary_rows) if summary_rows else pl.DataFrame()
    selected_index_df = pl.DataFrame(selected_meta) if selected_meta else pl.DataFrame()
    score_matrix = (
        np.vstack(matrix_rows).astype(np.float32, copy=False)
        if matrix_rows
        else np.empty((0, n_kinases), dtype=np.float32)
    )

    if out_summary_parquet is not None:
        out_summary_parquet.parent.mkdir(parents=True, exist_ok=True)
        summary_df.write_parquet(out_summary_parquet)

    if out_matrix_npz is not None:
        out_matrix_npz.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            out_matrix_npz,
            scores=score_matrix,
            kinase_accessions=np.asarray(kinase_accessions, dtype=object),
            substrate_accessions=np.asarray(
                selected_index_df["substrate_accession"].to_list() if selected_index_df.height else [],
                dtype=object,
            ),
            residue_numbers=np.asarray(
                selected_index_df["unp_residue_number"].to_list() if selected_index_df.height else [],
                dtype=np.int32,
            ),
            residue_names=np.asarray(
                selected_index_df["unp_residue_name"].to_list() if selected_index_df.height else [],
                dtype=object,
            ),
        )

    return summary_df, score_matrix, selected_index_df


def stream_depmap_breast_matrix(
    csv_path: Path,
    breast_model_ids: Iterable[str],
    out_parquet_path: Path | None = None,
) -> pl.DataFrame:
    """
    Stream DepMap 24Q4 large matrices (`CRISPRGeneEffect.csv` 428.7 MB or
    `OmicsExpressionProteinCodingGenesTPMLogp1.csv` 506.6 MB) row-by-row (< 50 MB RAM),
    retaining only rows whose `ModelID` is in `breast_model_ids` with `Float32` values.
    """
    wanted = {str(mid).strip() for mid in breast_model_ids}
    if not wanted:
        raise ValueError("breast_model_ids must be non-empty")

    matched_ids: list[str] = []
    matched_vals: list[list[float | None]] = []
    with csv_path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.reader(f)
        header = next(reader)
        feature_cols = header[1:]
        for row in reader:
            if not row:
                continue
            mid = row[0].strip()
            if mid in wanted:
                matched_ids.append(mid)
                parsed: list[float | None] = []
                for cell in row[1:]:
                    c = cell.strip()
                    if not c or c.upper() in ("NA", "NAN"):
                        parsed.append(None)
                    else:
                        parsed.append(float(c))
                matched_vals.append(parsed)

    data: dict[str, pl.Series] = {"ModelID": pl.Series("ModelID", matched_ids, dtype=pl.Utf8)}
    n_rows = len(matched_ids)
    for j, col in enumerate(feature_cols):
        col_vals = [matched_vals[i][j] for i in range(n_rows)]
        data[col] = pl.Series(col, col_vals, dtype=pl.Float32)

    df = pl.DataFrame(data)
    if out_parquet_path is not None:
        out_parquet_path.parent.mkdir(parents=True, exist_ok=True)
        df.write_parquet(out_parquet_path)
    return df
