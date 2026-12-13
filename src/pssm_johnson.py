"""
Slice 2 — Exact Johnson et al. (Nature 2023) Ser/Thr Kinome PSSM Scorer.

Strictly implements Supplementary Notes 1-2 (`MOESM1_ESM.pdf` p. 160) & Gate V1 Note 2:
  1. Central `S_0` / `T_0` phospho-acceptor preference derived strictly from
     `ser_thr_all_raw_matrices` by summing the 9 flanking positions
     (`-5, -4, -3, -2, -1, +1, +2, +3, +4`) for uppercase `'S'` and `'T'`:
         S_ctrl = 0.75 * S_S - 0.25 * S_T
         T_ctrl = 0.75 * S_T - 0.25 * S_S
         S_0 = max(S_ctrl, 0) / max(S_ctrl, T_ctrl)
         T_0 = max(T_ctrl, 0) / max(S_ctrl, T_ctrl)
  2. Flanking positions scored primarily from `ser_thr_all_norm_scaled_matrice`
     (with sensitivity support for `ser_thr_all_norm_matrices`), handling empty `A1`,
     N/C-terminal truncation (`_`), and non-canonical AAs (`U`/`X`/`B`/`Z`) cleanly.
  3. Produces BOTH raw product log2 scores (AFK Table 1 parity) AND official
     per-kinase background percentile ranks across the audited `johnson303_to_uniprot.csv`
     map (`K_shared = 302`, resolving `PDK1`/`PDPK1`, `SBK`/`SBK1`, `CHAK1`/`TRPM7`,
     `CHAK2`/`TRPM6`, and the 3 recombinant orthologs `CDKL5`/`KIS`/`PINK1`).
"""

from __future__ import annotations

import dataclasses
from pathlib import Path
from typing import Sequence

import numpy as np
import openpyxl
import polars as pl

FLANKING_POSITIONS: tuple[int, ...] = (-5, -4, -3, -2, -1, 1, 2, 3, 4)
STANDARD_AAS: str = "ACDEFGHIKLMNPQRSTVWY"
AA_TO_IDX: dict[str, int] = {aa: i for i, aa in enumerate(STANDARD_AAS)}
EPS_FLOOR: float = 1e-6


@dataclasses.dataclass
class JohnsonPSSMModel:
    """Loaded Johnson et al. (2023) 303-kinase PSSM tensors aligned to audited UniProt IDs."""

    matrix_names: list[str]
    uniprot_accessions: list[str]
    in_k_shared: np.ndarray            # bool (303,)
    s_sum_9pos: np.ndarray             # float64 (303,)
    t_sum_9pos: np.ndarray             # float64 (303,)
    s0_pref: np.ndarray                # float64 (303,)
    t0_pref: np.ndarray                # float64 (303,)
    log2_norm_scaled: np.ndarray       # float64 (303, 9, 20)
    log2_norm_unscaled: np.ndarray     # float64 (303, 9, 20)
    log2_s0: np.ndarray                # float64 (303,)
    log2_t0: np.ndarray                # float64 (303,)


def _parse_sheet_matrix(wb: openpyxl.Workbook, sheet_name: str) -> tuple[list[str], list[str], np.ndarray]:
    ws = wb[sheet_name]
    rows_iter = ws.iter_rows(values_only=True)
    header = next(rows_iter)
    # Handle empty A1 cell cleanly: header[0] is None
    col_names = [str(c).strip() for c in header[1:]]
    names: list[str] = []
    data: list[list[float]] = []
    for r in rows_iter:
        if not r or r[0] is None:
            continue
        names.append(str(r[0]).strip())
        data.append([float(v) if v is not None else np.nan for v in r[1 : len(col_names) + 1]])
    return names, col_names, np.asarray(data, dtype=np.float64)


def compute_central_st_preference(
    raw_matrix: np.ndarray,
    col_names: list[str],
    eps: float = EPS_FLOOR,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Gate V1 Note 2 exact formula (Johnson et al. 2023 Supplementary Note 1):
      - `S_S` = exact sum across the 9 flanking positions (`-5..-1, 1..4`) of uppercase `'S'`
      - `S_T` = exact sum across the 9 flanking positions (`-5..-1, 1..4`) of uppercase `'T'`
      - `S_ctrl = 0.75 * S_S - 0.25 * S_T`, `T_ctrl = 0.75 * S_T - 0.25 * S_S`
      - `S_0 = max(S_ctrl, 0) / max(S_ctrl, T_ctrl)` (floored at `eps` before log2)
      - `T_0 = max(T_ctrl, 0) / max(S_ctrl, T_ctrl)` (floored at `eps` before log2)
    """
    col_to_idx = {c: i for i, c in enumerate(col_names)}
    s_cols = [col_to_idx[f"{p}S"] for p in FLANKING_POSITIONS]
    t_cols = [col_to_idx[f"{p}T"] for p in FLANKING_POSITIONS]
    if len(s_cols) != 9 or len(t_cols) != 9:
        raise AssertionError("Expected exactly 9 flanking S and 9 flanking T columns")

    s_sum = np.sum(raw_matrix[:, s_cols], axis=1)
    t_sum = np.sum(raw_matrix[:, t_cols], axis=1)

    s_ctrl = 0.75 * s_sum - 0.25 * t_sum
    t_ctrl = 0.75 * t_sum - 0.25 * s_sum
    denom = np.maximum(s_ctrl, t_ctrl)
    safe_denom = np.where(denom > 0.0, denom, 1.0)
    s0 = np.where(denom > 0.0, np.maximum(s_ctrl, 0.0) / safe_denom, 1.0)
    t0 = np.where(denom > 0.0, np.maximum(t_ctrl, 0.0) / safe_denom, 1.0)
    return s_sum, t_sum, np.maximum(s0, eps), np.maximum(t0, eps)


def _extract_flanking_log2_tensor(
    mat: np.ndarray,
    col_names: list[str],
    eps: float = EPS_FLOOR,
) -> np.ndarray:
    """Build (K, 9, 20) float64 tensor of log2(max(M_{k,p,aa}, eps)) for flanking positions."""
    col_to_idx = {c: i for i, c in enumerate(col_names)}
    n_k = mat.shape[0]
    tensor = np.zeros((n_k, 9, 20), dtype=np.float64)
    for pi, pos in enumerate(FLANKING_POSITIONS):
        for ai, aa in enumerate(STANDARD_AAS):
            cname = f"{pos}{aa}"
            if cname not in col_to_idx:
                raise KeyError(f"Missing PSSM column {cname!r}")
            vals = mat[:, col_to_idx[cname]]
            tensor[:, pi, ai] = np.log2(np.maximum(vals, eps))
    return tensor


def load_johnson2023_pssms(
    moesm4_xlsx: Path,
    johnson_map_csv: Path,
    eps: float = EPS_FLOOR,
) -> JohnsonPSSMModel:
    """Load all 303 Johnson 2023 PSSM matrices aligned strictly to `johnson303_to_uniprot.csv`."""
    jmap = pl.read_csv(johnson_map_csv)
    if jmap.height != 303:
        raise AssertionError(f"Expected 303 rows in {johnson_map_csv}, got {jmap.height}")

    wb = openpyxl.load_workbook(moesm4_xlsx, read_only=True, data_only=True)
    raw_names, raw_cols, raw_mat = _parse_sheet_matrix(wb, "ser_thr_all_raw_matrices")
    norm_names, norm_cols, norm_mat = _parse_sheet_matrix(wb, "ser_thr_all_norm_matrices")
    sc_names, sc_cols, sc_mat = _parse_sheet_matrix(wb, "ser_thr_all_norm_scaled_matrice")
    wb.close()

    if not (len(raw_names) == len(norm_names) == len(sc_names) == 303):
        raise AssertionError(
            f"Expected 303 rows in all MOESM4 sheets, got {len(raw_names)}, {len(norm_names)}, {len(sc_names)}"
        )
    if not (set(raw_names) == set(norm_names) == set(sc_names)):
        raise AssertionError("Kinase name set mismatch across MOESM4 sheets")

    # Note: MOESM4 sheets have identical 303-kinase sets but DIFFERENT row orderings starting at row 41!
    # Always align EACH sheet independently by kinase name to `johnson303_to_uniprot.csv`.
    target_names = jmap["johnson_matrix_name"].to_list()
    raw_idx = {n: i for i, n in enumerate(raw_names)}
    norm_idx = {n: i for i, n in enumerate(norm_names)}
    sc_idx = {n: i for i, n in enumerate(sc_names)}

    raw_mat = raw_mat[[raw_idx[n] for n in target_names]]
    norm_mat = norm_mat[[norm_idx[n] for n in target_names]]
    sc_mat = sc_mat[[sc_idx[n] for n in target_names]]

    s_sum, t_sum, s0, t0 = compute_central_st_preference(raw_mat, raw_cols, eps=eps)
    log2_sc = _extract_flanking_log2_tensor(sc_mat, sc_cols, eps=eps)
    log2_unsc = _extract_flanking_log2_tensor(norm_mat, norm_cols, eps=eps)

    return JohnsonPSSMModel(
        matrix_names=jmap["johnson_matrix_name"].to_list(),
        uniprot_accessions=jmap["uniprot_accession"].to_list(),
        in_k_shared=jmap["in_k_shared"].to_numpy().astype(bool),
        s_sum_9pos=s_sum,
        t_sum_9pos=t_sum,
        s0_pref=s0,
        t0_pref=t0,
        log2_norm_scaled=log2_sc,
        log2_norm_unscaled=log2_unsc,
        log2_s0=np.log2(s0),
        log2_t0=np.log2(t0),
    )


def score_windows_johnson2023(
    windows_10mer: Sequence[str],
    model: JohnsonPSSMModel,
    matrix_kind: str = "norm_scaled",
    background_raw_scores: np.ndarray | None = None,
    k_shared_only: bool = True,
) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """
    Score 10-mer substrate windows `(a_{-5}..a_{-1}, a_0, a_{+1}..a_{+4})` across
    Johnson et al. (2023) kinases.

    - Handles N/C-terminal truncation (`_`) and non-canonical AAs (`U`/`X`/`B`/`Z`)
      by omitting those positions (`+0.0` in log2 space, multiplicative `1.0`).
    - Returns `(raw_log2_scores, percentile_scores, kinase_uniprot_accessions)`:
        * `raw_log2_scores`: float32 `(N_sites, K)` matching AFK Table 1 convention
        * `percentile_scores`: float32 `(N_sites, K)` in `[0, 100]` computed per kinase
          against `background_raw_scores` (or self-cohort if `None`).
    """
    if matrix_kind == "norm_scaled":
        tensor = model.log2_norm_scaled
    elif matrix_kind == "norm_unscaled":
        tensor = model.log2_norm_unscaled
    else:
        raise ValueError(f"Unsupported matrix_kind: {matrix_kind!r}")

    k_mask = model.in_k_shared if k_shared_only else np.ones(len(model.uniprot_accessions), dtype=bool)
    tensor_k = tensor[k_mask]            # (K, 9, 20)
    log2_s0_k = model.log2_s0[k_mask]    # (K,)
    log2_t0_k = model.log2_t0[k_mask]    # (K,)
    k_accs = [a for a, keep in zip(model.uniprot_accessions, k_mask) if keep]

    n_sites = len(windows_10mer)
    n_k = len(k_accs)
    raw_scores = np.zeros((n_sites, n_k), dtype=np.float64)

    # Window string indices: 0..4 -> flanking -5..-1; 5 -> central S/T; 6..9 -> flanking +1..+4
    flank_str_indices = (0, 1, 2, 3, 4, 6, 7, 8, 9)

    for i, w in enumerate(windows_10mer):
        if len(w) != 10:
            raise ValueError(f"Expected 10-mer window (-5..+4), got len={len(w)}: {w!r}")
        center = w[5].upper()
        if center == "S":
            acc = log2_s0_k.copy()
        elif center == "T":
            acc = log2_t0_k.copy()
        else:
            raise ValueError(f"Central phospho-acceptor must be S or T, got {center!r} in {w!r}")

        for pi, si in enumerate(flank_str_indices):
            aa = w[si].upper()
            ai = AA_TO_IDX.get(aa)
            if ai is not None:
                acc += tensor_k[:, pi, ai]
        raw_scores[i] = acc

    # Official per-kinase background percentile rank in [0, 100]
    bg = raw_scores if background_raw_scores is None else np.asarray(background_raw_scores, dtype=np.float64)
    if bg.shape[1] != n_k:
        raise ValueError(f"background_raw_scores has {bg.shape[1]} kinases, expected {n_k}")
    pct_scores = np.empty_like(raw_scores, dtype=np.float64)
    n_bg = float(bg.shape[0])
    for j in range(n_k):
        bg_sorted = np.sort(bg[:, j])
        # Mid-rank percentile for ties: 0.5 * (left + right) / n_bg * 100
        left = np.searchsorted(bg_sorted, raw_scores[:, j], side="left")
        right = np.searchsorted(bg_sorted, raw_scores[:, j], side="right")
        pct_scores[:, j] = (0.5 * (left + right) / max(n_bg, 1.0)) * 100.0

    return raw_scores.astype(np.float32), pct_scores.astype(np.float32), k_accs
