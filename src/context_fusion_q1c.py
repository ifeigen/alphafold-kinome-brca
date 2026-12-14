"""
Slice 3 — Q1c Leakage-Free, Anti-Double-Dipping Tumor Context Fusion.

Strictly enforces Gate V1 Blockers 2 & 6 (`plan.md` §3.1 Q1c):
  1. Locked pair universe: `annotated CPTAC 1_1 S/T sites x 372 AFK kinases`;
     primary training/CV on `Stratum 2a` (`Stratum 1` secondary sensitivity), with
     automatic **low-count fallback (`n_pos < 300`)** freezing learned fusion strictly
     to `M1` (zero-parameter linear-FPKM expression gate) and `M2` ($L_2$-regularized
     logistic regression) and skipping `M3`/`M4`.
  2. Co-primary CV gates:
       - Gate A: **Bi-partite held-out substrate AND held-out kinase-family CV**
         (`train_substrate_genes ∩ val_substrate_genes == ∅` AND
         `train_kinase_families ∩ val_kinase_families == ∅`).
       - Gate B: **5-fold `GroupKFold` grouped strictly by `substrate_gene`**.
  3. Mandatory **`100`-shuffle kinase-expression / co-regulation hub-fingerprinting
     negative control** (`SEED = 20261213`).
  4. Anti-double-dipping within-subtype-residualized co-regulation features:
       - `rho_within_prot`: Spearman rho between within-subtype-residualized substrate
         site `s` and kinase `k` global protein abundance (strictly orthogonal to
         between-subtype `Q2a` contrasts).
       - `k_phospho_med_rho` (multiplicity-invariant median across kinase `k`'s
         quantified CPTAC phosphosites, excluding self-site `s`) + missingness indicator.
       - `k_actloop_rho` (curated activation-loop phosphosite within-subtype Spearman
         rho where quantified) + missingness indicator.
       - All scalers and median imputers fitted strictly inside train folds.
  5. Model ladder: `M0` (static AFK), `M1` (expression-gated AFK), `M2` ($L_2$ logistic
     regression with inner nested-CV `alpha`), `M3` (monotonic `HistGradientBoosting`,
     `+1` on `logit(P_AFK)`), and optional gated `M4` candidate (`Delta AUPRC >= +0.01`,
     95% CI `> 0`, AND passes hub-shuffle negative control).
"""

from __future__ import annotations

import dataclasses
import json
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import pandas as pd
import polars as pl
from scipy import stats
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler

from src import SEED
from src.batch_audit import residualize_within_subtype
from src.benchmark_q1a import compute_retrieval_metrics, paired_substrate_cluster_bootstrap
from src.io_harmonize import AFK_TO_CPTAC_ALIASES

LOW_COUNT_FALLBACK_THRESHOLD: int = 300

# Curated canonical human S/T kinase activation-loop / T-loop phosphosite coordinates
# (UniProt canonical accession -> set of 1-based S/T activation-segment positions)
CURATED_ACTIVATION_LOOP_SITES: dict[str, set[int]] = {
    "P31749": {308},          # AKT1 T308
    "P31751": {309},          # AKT2 T309
    "Q9Y243": {305},          # AKT3 T305
    "P28482": {185},          # MAPK1 (ERK2) T185
    "P27361": {202},          # MAPK3 (ERK1) T202
    "P06493": {161},          # CDK1 T161
    "P24941": {160},          # CDK2 T160
    "P11802": {172},          # CDK4 T172
    "Q00534": {177},          # CDK6 T177
    "Q13131": {183},          # PRKAA1 (AMPKa1) T183
    "P54646": {172},          # PRKAA2 (AMPKa2) T172
    "P53350": {210},          # PLK1 T210
    "O14965": {288},          # AURKA T288
    "Q96GD4": {232},          # AURKB T232
    "P23443": {252},          # RPS6KB1 (p70S6K) T252
    "P17252": {497},          # PRKCA T497
    "Q02750": {218, 222},     # MAP2K1 (MEK1) S218/S222
    "P36507": {222, 226},     # MAP2K2 (MEK2) S222/S226
    "O14757": {317, 345},     # CHEK1 S317/S345
    "O96017": {383, 387},     # CHEK2 T383/T387
    "P42345": {2448, 2481},   # MTOR S2448/S2481
    "Q13153": {423},          # PAK1 T423
    "P51955": {175},          # NEK2 T175
    "P33981": {676},          # TTK (MPS1) T676
    "P17612": {198},          # PRKACA T198
    "O15530": {241},          # PDPK1 S241
    "O00141": {256},          # SGK1 T256
    "Q9UHD2": {172},          # TBK1 S172
    "O14920": {177, 181},     # IKBKB S177/S181
    "O15111": {176, 180},     # CHUK (IKKa) S176/S180
    "O43318": {184, 187},     # MAP3K7 (TAK1) T184/T187
    "Q9H4A3": {382},          # WNK1 S382
    "O95747": {185},          # OXSR1 T185
    "Q9UEW8": {231},          # STK39 (SPAK) T231
    "Q7KZI7": {208},          # MARK2 T208
    "Q14680": {167},          # MELK T167
    "O75385": {180},          # ULK1 T180
    "Q13315": {1981},         # ATM S1981
    "Q13535": {1989},         # ATR T1989
    "P45983": {183},          # MAPK8 (JNK1) T183
    "Q16539": {180},          # MAPK14 (p38a) T180
    "Q9UQM7": {286},          # CAMK2A T286
    "Q13554": {287},          # CAMK2B T287
    "Q13557": {287},          # CAMK2D T287
    "Q13555": {287},          # CAMK2G T287
}

BASE_FEATURE_NAMES: tuple[str, ...] = (
    # Static AFK / structural features (indices 0..4 — NOT permuted in hub-shuffle control)
    "logit_p_afk",
    "etd10",
    "neg_log_rank_afk",
    "afk_ge_025",
    "afdb_plddt",
    # Tumor kinase-context features (indices 5..15 — permuted across kinases in hub-shuffle control)
    "k_mrna_med_log2",
    "k_fpkm_det_rate",
    "k_prot_detected",
    "k_prot_med",
    "k_is_expressed_m1",
    "rho_within_prot",
    "rho_within_prot_missing",
    "k_phospho_med_rho",
    "k_phospho_missing",
    "k_actloop_rho",
    "k_actloop_missing",
)
TUMOR_CONTEXT_COL_INDICES: tuple[int, ...] = tuple(range(5, 16))
JOHNSON_FEATURE_NAMES: tuple[str, ...] = ("johnson_raw_log2", "johnson_pct", "in_k_shared")


@dataclasses.dataclass
class Q1cFeatureTensor:
    """Pairwise feature tensor `(N_sites, K_kinases, F)` on the locked `Q1c` pair universe."""

    features: np.ndarray               # float32 (N_sites, K, F)
    feature_names: list[str]
    afk_scores: np.ndarray             # float32 (N_sites, K)
    m1_expressed_mask: np.ndarray      # bool (K,)
    substrate_genes: list[str]         # len N_sites
    kinase_accessions: list[str]       # len K
    kinase_families: list[str]         # len K
    tumor_context_col_indices: list[int]


def _pairwise_spearman_rows_with_nans(
    a_mat: np.ndarray,
    b_mat: np.ndarray,
    min_shared: int = 15,
) -> np.ndarray:
    """
    Fast pairwise Spearman correlation between rows of `a_mat` `(N, M)` and rows of `b_mat` `(K, M)`,
    properly ignoring pairwise NaNs and requiring `>= min_shared` co-observed tumors.
    """
    a = np.asarray(a_mat, dtype=np.float64)
    b = np.asarray(b_mat, dtype=np.float64)
    n, m = a.shape
    k = b.shape[0]
    out = np.full((n, k), np.nan, dtype=np.float64)
    if n == 0 or k == 0 or m < min_shared:
        return out

    # Fast vectorized path when matrices have zero NaNs
    if not np.isnan(a).any() and not np.isnan(b).any():
        ra = np.apply_along_axis(stats.rankdata, 1, a)
        rb = np.apply_along_axis(stats.rankdata, 1, b)
        ra -= ra.mean(axis=1, keepdims=True)
        rb -= rb.mean(axis=1, keepdims=True)
        na = np.linalg.norm(ra, axis=1, keepdims=True)
        nb = np.linalg.norm(rb, axis=1, keepdims=True)
        denom = na @ nb.T
        valid = denom > 1e-12
        num = ra @ rb.T
        out[valid] = np.clip(num[valid] / denom[valid], -1.0, 1.0)
        return out

    # Pairwise finite handling (rank within shared finite mask or fast row-wise ranks when nearly complete)
    b_fin = np.isfinite(b)
    b_valid_rows = np.where(b_fin.sum(axis=1) >= min_shared)[0]
    for i in range(n):
        ai = a[i]
        a_fin = np.isfinite(ai)
        if int(a_fin.sum()) < min_shared:
            continue
        for j in b_valid_rows:
            shared = a_fin & b_fin[j]
            cnt = int(shared.sum())
            if cnt < min_shared:
                continue
            xa = ai[shared]
            xb = b[j, shared]
            if np.std(xa) < 1e-12 or np.std(xb) < 1e-12:
                continue
            r, _ = stats.spearmanr(xa, xb)
            if np.isfinite(r):
                out[i, j] = float(r)
    return out


def compute_within_subtype_coregulation_features(
    site_phospho_df: pd.DataFrame,
    site_meta_df: pl.DataFrame,
    protein_df: pd.DataFrame,
    all_phospho_df: pd.DataFrame,
    all_phospho_meta_df: pl.DataFrame,
    clinical_df: pl.DataFrame,
    kinase_accessions: Sequence[str],
    afk_meta_df: pl.DataFrame,
    sample_fit_mask: np.ndarray | None = None,
    min_shared_tumors: int = 15,
    activation_loop_sites: dict[str, set[int]] | None = None,
) -> dict[str, np.ndarray]:
    """
    Blockers 2 & 6 contract:
      1. Residualize substrate phosphosites, kinase global protein, and kinase phosphosites
         strictly within `PAM50` subtypes using `residualize_within_subtype` (so every
         co-regulation feature is mathematically orthogonal to `Q2a`'s between-subtype `t_s`).
      2. Compute:
           - `rho_within_prot`: `(N_sites, K)` Spearman rho(s_resid, k_prot_resid)
           - `k_phospho_med_rho`: `(N_sites, K)` **multiplicity-invariant median**
             Spearman rho across all quantified phosphosites on kinase `k` (excluding
             self-site `s` when `s` lies on kinase `k`!)
           - `k_actloop_rho`: `(N_sites, K)` median Spearman rho across curated
             activation-loop phosphosites on kinase `k` (excluding self-site `s`).
    """
    actloop_map = CURATED_ACTIVATION_LOOP_SITES if activation_loop_sites is None else activation_loop_sites
    acc_to_name = dict(zip(afk_meta_df["kinase_accession"].to_list(), afk_meta_df["kinase_name"].to_list()))

    clin_pd = clinical_df.to_pandas().set_index("SAMPLE_ID")
    common_samples = [
        c for c in site_phospho_df.columns
        if c in clin_pd.index and c in protein_df.columns and c in all_phospho_df.columns
    ]
    subtypes = clin_pd.loc[common_samples, "PAM50"].astype(str).to_numpy()
    fit_mask = np.ones(len(common_samples), dtype=bool) if sample_fit_mask is None else np.asarray(sample_fit_mask, dtype=bool)

    # 1. Within-subtype residualized substrate phosphosites (N_sites x M)
    s_sub_df = site_phospho_df[common_samples]
    s_resid = residualize_within_subtype(s_sub_df, subtypes, fit_mask=fit_mask).to_numpy(dtype=np.float64)

    # 2. Within-subtype residualized kinase global protein (K x M)
    n_sites = s_resid.shape[0]
    n_k = len(kinase_accessions)
    avail_prot = set(protein_df.index)
    k_prot_raw = np.full((n_k, len(common_samples)), np.nan, dtype=np.float64)
    for j, acc in enumerate(kinase_accessions):
        name = acc_to_name[acc]
        sym = name if name in avail_prot else AFK_TO_CPTAC_ALIASES.get(name, "")
        if sym in avail_prot:
            k_prot_raw[j] = protein_df.loc[sym, common_samples].to_numpy(dtype=np.float64)
    k_prot_df = pd.DataFrame(k_prot_raw, index=list(kinase_accessions), columns=common_samples)
    k_prot_resid = residualize_within_subtype(k_prot_df, subtypes, fit_mask=fit_mask).to_numpy(dtype=np.float64)
    rho_within_prot = _pairwise_spearman_rows_with_nans(s_resid, k_prot_resid, min_shared=min_shared_tumors)

    # 3. Within-subtype residualized kinase phosphosites -> multiplicity-invariant median + act-loop
    k_set = set(kinase_accessions)
    k_to_idx = {acc: j for j, acc in enumerate(kinase_accessions)}
    id_col = "entity_stable_id" if "entity_stable_id" in all_phospho_meta_df.columns else "site_id"
    eval_id_col = "entity_stable_id" if "entity_stable_id" in site_meta_df.columns else "site_id"
    kp_meta = all_phospho_meta_df.filter(
        pl.col("uniprot_accession").is_in(list(k_set))
        & pl.col("is_localized_single")
        & pl.col("is_st")
    )
    kp_ids = [sid for sid in kp_meta[id_col].to_list() if sid in all_phospho_df.index]
    k_phospho_med_rho = np.full((n_sites, n_k), np.nan, dtype=np.float64)
    k_actloop_rho = np.full((n_sites, n_k), np.nan, dtype=np.float64)

    if kp_ids:
        kp_meta_sub = kp_meta.filter(pl.col(id_col).is_in(kp_ids))
        ordered_kp_ids = kp_meta_sub[id_col].to_list()
        kp_sub_df = all_phospho_df.loc[ordered_kp_ids, common_samples]
        kp_resid = residualize_within_subtype(kp_sub_df, subtypes, fit_mask=fit_mask).to_numpy(dtype=np.float64)
        rho_all_kp = _pairwise_spearman_rows_with_nans(s_resid, kp_resid, min_shared=min_shared_tumors)

        site_ids_eval = (
            site_meta_df[eval_id_col].to_list()
            if eval_id_col in site_meta_df.columns
            else list(site_phospho_df.index)
        )
        kp_id_to_col = {sid: idx for idx, sid in enumerate(ordered_kp_ids)}

        # Group kinase phosphosite columns by kinase accession & activation-loop membership
        k_to_all_cols: dict[int, list[int]] = {}
        k_to_act_cols: dict[int, list[int]] = {}
        for col_i, rec in enumerate(kp_meta_sub.iter_rows(named=True)):
            acc = str(rec["uniprot_accession"])
            pos = int(rec["residue_number"])
            j = k_to_idx[acc]
            k_to_all_cols.setdefault(j, []).append(col_i)
            if pos in actloop_map.get(acc, set()):
                k_to_act_cols.setdefault(j, []).append(col_i)

        for j, cols in k_to_all_cols.items():
            sub_mat = rho_all_kp[:, cols].copy()
            # Guard against autophosphorylation self-correlation (rho = 1.0 when substrate site IS that kinase site)
            for i, eval_sid in enumerate(site_ids_eval):
                c_self = kp_id_to_col.get(eval_sid)
                if c_self is not None and c_self in cols:
                    sub_mat[i, cols.index(c_self)] = np.nan
            has_any = np.any(np.isfinite(sub_mat), axis=1)
            if np.any(has_any):
                k_phospho_med_rho[has_any, j] = np.nanmedian(sub_mat[has_any], axis=1)

        for j, cols in k_to_act_cols.items():
            sub_mat = rho_all_kp[:, cols].copy()
            for i, eval_sid in enumerate(site_ids_eval):
                c_self = kp_id_to_col.get(eval_sid)
                if c_self is not None and c_self in cols:
                    sub_mat[i, cols.index(c_self)] = np.nan
            has_any = np.any(np.isfinite(sub_mat), axis=1)
            if np.any(has_any):
                k_actloop_rho[has_any, j] = np.nanmedian(sub_mat[has_any], axis=1)

    return {
        "rho_within_prot": rho_within_prot.astype(np.float32),
        "k_phospho_med_rho": k_phospho_med_rho.astype(np.float32),
        "k_actloop_rho": k_actloop_rho.astype(np.float32),
        "substrate_residuals": s_resid,
        "kinase_protein_residuals": k_prot_resid,
    }


def build_q1c_feature_tensor(
    afk_scores: np.ndarray,
    etd10: np.ndarray,
    site_plddt: np.ndarray,
    substrate_genes: Sequence[str],
    kinase_accessions: Sequence[str],
    afk_meta_df: pl.DataFrame,
    fpkm_linear_df: pd.DataFrame,
    protein_df: pd.DataFrame,
    coreg_features: dict[str, np.ndarray],
    johnson_raw_log2: np.ndarray | None = None,
    johnson_pct: np.ndarray | None = None,
    johnson_in_shared: np.ndarray | None = None,
    fpkm_thr: float = 1.0,
    prev_thr: float = 0.10,
) -> Q1cFeatureTensor:
    """
    Assemble the locked `(N_sites, K_kinases, F)` pair feature tensor with explicit
    missingness indicators and linear-FPKM expression features (`Blocker 1`).
    """
    scores = np.asarray(afk_scores, dtype=np.float64)
    n_sites, n_k = scores.shape
    etd = np.asarray(etd10, dtype=np.float64)
    plddt = np.asarray(site_plddt, dtype=np.float64)

    acc_to_name = dict(zip(afk_meta_df["kinase_accession"].to_list(), afk_meta_df["kinase_name"].to_list()))
    fam_col = "kinase_family" if "kinase_family" in afk_meta_df.columns else "kinase_group"
    acc_to_fam = dict(zip(afk_meta_df["kinase_accession"].to_list(), afk_meta_df[fam_col].to_list()))
    k_fams = [str(acc_to_fam.get(a, "Unknown")) for a in kinase_accessions]

    # Static AFK features
    p_clip = np.clip(scores, 1e-6, 1.0 - 1e-6)
    logit_p = np.log(p_clip / (1.0 - p_clip))
    ranks = np.vstack([stats.rankdata(-scores[i], method="average") for i in range(n_sites)])
    neg_log_rank = -np.log(np.maximum(ranks, 1.0))
    afk_ge_025 = (scores >= 0.25).astype(np.float64)
    etd_mat = np.broadcast_to(etd[:, None], (n_sites, n_k))
    plddt_mat = np.broadcast_to(plddt[:, None], (n_sites, n_k))

    # Linear-FPKM & global protein kinase features (Blocker 1 harmonized)
    avail_mrna = set(fpkm_linear_df.index)
    avail_prot = set(protein_df.index)
    k_mrna_med_log2 = np.zeros(n_k, dtype=np.float64)
    k_fpkm_det_rate = np.zeros(n_k, dtype=np.float64)
    k_prot_det = np.zeros(n_k, dtype=np.float64)
    k_prot_med = np.full(n_k, np.nan, dtype=np.float64)

    for j, acc in enumerate(kinase_accessions):
        name = acc_to_name[acc]
        sym_m = name if name in avail_mrna else AFK_TO_CPTAC_ALIASES.get(name, "")
        if sym_m in avail_mrna:
            vals = fpkm_linear_df.loc[sym_m].to_numpy(dtype=np.float64)
            k_mrna_med_log2[j] = float(np.nanmedian(np.log2(np.maximum(vals, 0.0) + 1.0)))
            k_fpkm_det_rate[j] = float(np.mean(vals >= fpkm_thr))
        sym_p = name if name in avail_prot else AFK_TO_CPTAC_ALIASES.get(name, "")
        if sym_p in avail_prot:
            pvals = protein_df.loc[sym_p].to_numpy(dtype=np.float64)
            if np.any(np.isfinite(pvals)):
                k_prot_det[j] = 1.0
                k_prot_med[j] = float(np.nanmedian(pvals))

    m1_expressed = (k_fpkm_det_rate >= prev_thr) | (k_prot_det > 0.5)

    rho_prot = np.asarray(coreg_features["rho_within_prot"], dtype=np.float64)
    rho_kp = np.asarray(coreg_features["k_phospho_med_rho"], dtype=np.float64)
    rho_act = np.asarray(coreg_features["k_actloop_rho"], dtype=np.float64)

    channels = [
        logit_p,
        etd_mat,
        neg_log_rank,
        afk_ge_025,
        plddt_mat,
        np.broadcast_to(k_mrna_med_log2[None, :], (n_sites, n_k)),
        np.broadcast_to(k_fpkm_det_rate[None, :], (n_sites, n_k)),
        np.broadcast_to(k_prot_det[None, :], (n_sites, n_k)),
        np.broadcast_to(k_prot_med[None, :], (n_sites, n_k)),
        np.broadcast_to(m1_expressed.astype(np.float64)[None, :], (n_sites, n_k)),
        rho_prot,
        np.isnan(rho_prot).astype(np.float64),
        rho_kp,
        np.isnan(rho_kp).astype(np.float64),
        rho_act,
        np.isnan(rho_act).astype(np.float64),
    ]
    fnames = list(BASE_FEATURE_NAMES)
    if johnson_raw_log2 is not None and johnson_pct is not None and johnson_in_shared is not None:
        channels.extend(
            [
                np.asarray(johnson_raw_log2, dtype=np.float64),
                np.asarray(johnson_pct, dtype=np.float64),
                np.broadcast_to(np.asarray(johnson_in_shared, dtype=np.float64)[None, :], (n_sites, n_k)),
            ]
        )
        fnames.extend(JOHNSON_FEATURE_NAMES)

    feat_tensor = np.stack(channels, axis=-1).astype(np.float32)
    return Q1cFeatureTensor(
        features=feat_tensor,
        feature_names=fnames,
        afk_scores=scores.astype(np.float32),
        m1_expressed_mask=m1_expressed,
        substrate_genes=list(substrate_genes),
        kinase_accessions=list(kinase_accessions),
        kinase_families=k_fams,
        tumor_context_col_indices=list(TUMOR_CONTEXT_COL_INDICES),
    )


def _balanced_group_folds(
    groups: Sequence[str],
    pos_weights: np.ndarray,
    n_folds: int,
) -> np.ndarray:
    """
    Deterministic greedy load-balanced group partitioning assigning every unique group
    to one of `0..n_folds-1` folds while balancing positive counts across folds.
    """
    uniq = sorted(set(groups))
    g_pos: dict[str, float] = {g: 0.0 for g in uniq}
    g_cnt: dict[str, int] = {g: 0 for g in uniq}
    for g, w in zip(groups, pos_weights):
        g_pos[g] += float(w)
        g_cnt[g] += 1

    # Sort descending by (pos_count, item_count, name) for deterministic greedy assignment
    ordered = sorted(uniq, key=lambda g: (-g_pos[g], -g_cnt[g], g))
    fold_pos = np.zeros(n_folds, dtype=np.float64)
    fold_cnt = np.zeros(n_folds, dtype=np.int64)
    g_to_fold: dict[str, int] = {}
    for g in ordered:
        best_f = int(min(range(n_folds), key=lambda f: (fold_pos[f], fold_cnt[f], f)))
        g_to_fold[g] = best_f
        fold_pos[best_f] += g_pos[g]
        fold_cnt[best_f] += g_cnt[g]

    return np.array([g_to_fold[g] for g in groups], dtype=np.int32)


def generate_bipartite_cv_splits(
    substrate_genes: Sequence[str],
    kinase_families: Sequence[str],
    true_mask: np.ndarray,
    n_sub_folds: int = 5,
    n_fam_folds: int = 5,
) -> list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]]:
    """
    Co-Primary Gate A: Bi-partite held-out substrate AND held-out kinase-family CV.
    Returns `(train_site_mask, train_kinase_mask, val_site_mask, val_kinase_mask)` for
    all `n_sub_folds x n_fam_folds` disjoint validation blocks whose union covers 100%
    of the `(N_sites, K)` grid, while guaranteeing ZERO overlap in BOTH `substrate_gene`
    AND `kinase_family` between train and validation in every single block!
    """
    truth = np.asarray(true_mask, dtype=bool)
    n_s_eff = min(n_sub_folds, len(set(substrate_genes)))
    n_f_eff = min(n_fam_folds, len(set(kinase_families)))
    if n_s_eff < 2 or n_f_eff < 2:
        raise ValueError("Bi-partite CV requires at least 2 unique substrate genes and 2 kinase families")

    sub_folds = _balanced_group_folds(substrate_genes, truth.sum(axis=1), n_s_eff)
    fam_folds = _balanced_group_folds(kinase_families, truth.sum(axis=0), n_f_eff)

    splits: list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = []
    for sf in range(n_s_eff):
        val_s = sub_folds == sf
        tr_s = ~val_s
        for ff in range(n_f_eff):
            val_k = fam_folds == ff
            tr_k = ~val_k
            splits.append((tr_s, tr_k, val_s, val_k))
    return splits


def generate_substrate_group_cv_splits(
    substrate_genes: Sequence[str],
    true_mask: np.ndarray,
    n_folds: int = 5,
) -> list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]]:
    """
    Co-Primary Gate B: 5-fold `GroupKFold` grouped strictly by `substrate_gene`
    (all `K` kinases visible, zero substrate-gene overlap between train & val).
    """
    truth = np.asarray(true_mask, dtype=bool)
    n_k = truth.shape[1]
    n_eff = min(n_folds, len(set(substrate_genes)))
    if n_eff < 2:
        raise ValueError("Substrate GroupKFold requires at least 2 unique substrate genes")
    sub_folds = _balanced_group_folds(substrate_genes, truth.sum(axis=1), n_eff)
    all_k = np.ones(n_k, dtype=bool)
    return [(sub_folds != f, all_k, sub_folds == f, all_k) for f in range(n_eff)]


def _fit_fold_model(
    model_name: str,
    x_tr: np.ndarray,
    y_tr: np.ndarray,
    tr_sub_groups: np.ndarray | None = None,
    seed: int = SEED,
) -> dict[str, Any]:
    """
    Fit imputer + scaler + model STRICTLY on `x_tr` inside a single CV fold (zero cross-fold leakage!).
    Returns a fitted state dict that can predict in arbitrarily small memory-bounded chunks (W-NEW-4).
    """
    if len(np.unique(y_tr)) < 2:
        return {"is_constant": True, "const_val": float(np.mean(y_tr))}

    imputer = SimpleImputer(strategy="median", keep_empty_features=True)
    x_tr_imp = imputer.fit_transform(x_tr)

    if model_name == "M2_l2_logit":
        scaler = StandardScaler()
        x_tr_s = scaler.fit_transform(x_tr_imp)

        # Inner nested-CV alpha selection (using sklearn 1.10 `alpha`, zero warnings!)
        alpha_grid = (0.1, 1.0, 10.0, 100.0)
        best_alpha = 1.0
        if tr_sub_groups is not None and len(np.unique(tr_sub_groups)) >= 3 and int(y_tr.sum()) >= 6:
            inner_folds = _balanced_group_folds(tr_sub_groups.tolist(), y_tr, 3)
            best_score = -1.0
            for a_cand in alpha_grid:
                oof_in = np.zeros(len(y_tr), dtype=np.float64)
                valid_all = True
                for inf in range(3):
                    in_va = inner_folds == inf
                    in_tr = ~in_va
                    if len(np.unique(y_tr[in_tr])) < 2:
                        valid_all = False
                        break
                    clf_in = LogisticRegression(alpha=a_cand, solver="lbfgs", max_iter=400)
                    clf_in.fit(x_tr_s[in_tr], y_tr[in_tr])
                    oof_in[in_va] = clf_in.predict_proba(x_tr_s[in_va])[:, 1]
                if valid_all:
                    ap = float(average_precision_score(y_tr, oof_in))
                    if ap > best_score:
                        best_score = ap
                        best_alpha = a_cand

        clf = LogisticRegression(alpha=best_alpha, solver="lbfgs", max_iter=500)
        clf.fit(x_tr_s, y_tr)
        return {"is_constant": False, "imputer": imputer, "scaler": scaler, "clf": clf}

    if model_name == "M3_monotonic_hgb":
        # Monotonic constraint: +1 on index 0 (`logit_p_afk`), 0 (unconstrained) on rest
        mono = [1] + [0] * (x_tr_imp.shape[1] - 1)
        min_leaf = min(50, max(5, int(x_tr_imp.shape[0] // 20)))
        clf = HistGradientBoostingClassifier(
            max_depth=3,
            min_samples_leaf=min_leaf,
            max_iter=100,
            learning_rate=0.05,
            l2_regularization=1.0,
            monotonic_cst=mono,
            random_state=seed,
        )
        clf.fit(x_tr_imp, y_tr)
        return {"is_constant": False, "imputer": imputer, "scaler": None, "clf": clf}

    if model_name == "M4_compact_mlp":
        scaler = StandardScaler()
        x_tr_s = scaler.fit_transform(x_tr_imp)
        clf = MLPClassifier(
            hidden_layer_sizes=(32, 32),
            alpha=1e-2,
            max_iter=150,
            early_stopping=True,
            validation_fraction=0.15,
            n_iter_no_change=10,
            random_state=seed,
        )
        clf.fit(x_tr_s, y_tr)
        return {"is_constant": False, "imputer": imputer, "scaler": scaler, "clf": clf}

    raise ValueError(f"Unsupported model_name: {model_name!r}")


def _predict_fitted_model(fitted: dict[str, Any], x_va: np.ndarray) -> np.ndarray:
    if fitted["is_constant"]:
        return np.full(x_va.shape[0], fitted["const_val"], dtype=np.float64)
    x_imp = fitted["imputer"].transform(x_va)
    if fitted["scaler"] is not None:
        x_imp = fitted["scaler"].transform(x_imp)
    return fitted["clf"].predict_proba(x_imp)[:, 1]


def _fit_predict_fold_model(
    model_name: str,
    x_tr: np.ndarray,
    y_tr: np.ndarray,
    x_va: np.ndarray,
    tr_sub_groups: np.ndarray | None = None,
    seed: int = SEED,
) -> np.ndarray:
    """Fit imputer + scaler + model STRICTLY on `x_tr` inside a single CV fold and predict `x_va`."""
    fitted = _fit_fold_model(model_name, x_tr, y_tr, tr_sub_groups=tr_sub_groups, seed=seed)
    return _predict_fitted_model(fitted, x_va)


def save_q1c_train_state(
    path: Path,
    tensor: Q1cFeatureTensor,
    truth: np.ndarray,
    exclude_pair_mask: np.ndarray | None = None,
) -> None:
    """
    Gate V2 HB-5B: Persist Stage 3's exact training `Q1cFeatureTensor`, `truth`, and
    `exclude_pair_mask` atomically to `.npz` (pickle-free!) so Stage 3 -> Stage 4 partial
    resumes ALWAYS reproduce identical co-primary `Q1c_context_fusion` posteriors.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    meta = {
        "feature_names": list(tensor.feature_names),
        "substrate_genes": list(tensor.substrate_genes),
        "kinase_accessions": list(tensor.kinase_accessions),
        "kinase_families": list(tensor.kinase_families),
        "tumor_context_col_indices": [int(i) for i in tensor.tumor_context_col_indices],
        "has_exclude_pair_mask": exclude_pair_mask is not None,
    }
    excl_arr = (
        np.asarray(exclude_pair_mask, dtype=bool)
        if exclude_pair_mask is not None
        else np.zeros_like(truth, dtype=bool)
    )
    np.savez_compressed(
        path,
        features=np.asarray(tensor.features, dtype=np.float32),
        afk_scores=np.asarray(tensor.afk_scores, dtype=np.float32),
        m1_expressed_mask=np.asarray(tensor.m1_expressed_mask, dtype=bool),
        truth=np.asarray(truth, dtype=bool),
        exclude_pair_mask=excl_arr,
        meta_json=np.array(json.dumps(meta), dtype=np.str_),
    )


def load_q1c_train_state(
    path: Path,
) -> tuple[Q1cFeatureTensor, np.ndarray, np.ndarray | None]:
    """Reload Stage 3 training tensor, truth mask, and optional `exclude_pair_mask` without pickle."""
    with np.load(path, allow_pickle=False) as z:
        meta = json.loads(str(z["meta_json"].item()))
        tensor = Q1cFeatureTensor(
            features=z["features"].astype(np.float32),
            feature_names=list(meta["feature_names"]),
            afk_scores=z["afk_scores"].astype(np.float32),
            m1_expressed_mask=z["m1_expressed_mask"].astype(bool),
            substrate_genes=list(meta["substrate_genes"]),
            kinase_accessions=list(meta["kinase_accessions"]),
            kinase_families=list(meta["kinase_families"]),
            tumor_context_col_indices=[int(i) for i in meta["tumor_context_col_indices"]],
        )
        truth = z["truth"].astype(bool)
        excl = z["exclude_pair_mask"].astype(bool) if meta.get("has_exclude_pair_mask", False) else None
    return tensor, truth, excl


def evaluate_model_ladder_cv(
    tensor: Q1cFeatureTensor,
    true_mask: np.ndarray,
    cv_mode: str = "bipartite",
    n_sub_folds: int = 5,
    n_fam_folds: int = 5,
    stratum_name: str = "stratum2a",
    run_m4: bool = False,
    seed: int = SEED,
    exclude_pair_mask: np.ndarray | None = None,
) -> dict[str, Any]:
    """
    Evaluate the Q1c model ladder (`M0`, `M1`, `M2`, `M3`, optional gated `M4`) under
    either co-primary Gate A (`cv_mode='bipartite'`) or Gate B (`cv_mode='substrate_group'`).

    Enforces Blocker 6 low-count fallback (`n_pos < 300` -> skips `M3` and `M4` cleanly)
    AND Gate V2 HB-5F (`exclude_pair_mask` omits known `GPS 6.0` / `Sugiyama 2019` training
    positives from both train-fold `y=0` negatives and validation denominators!).
    """
    truth = np.asarray(true_mask, dtype=bool)
    excl = (
        (np.asarray(exclude_pair_mask, dtype=bool) & (~truth))
        if exclude_pair_mask is not None
        else np.zeros_like(truth, dtype=bool)
    )
    n_sites, n_k, n_feat = tensor.features.shape
    n_pos = int(truth.sum())
    n_masked = int(excl.sum())
    n_pairs = int(n_sites * n_k) - n_masked
    low_count_fallback = n_pos < LOW_COUNT_FALLBACK_THRESHOLD

    if cv_mode == "bipartite":
        splits = generate_bipartite_cv_splits(
            tensor.substrate_genes, tensor.kinase_families, truth, n_sub_folds=n_sub_folds, n_fam_folds=n_fam_folds
        )
    elif cv_mode == "substrate_group":
        splits = generate_substrate_group_cv_splits(tensor.substrate_genes, truth, n_folds=n_sub_folds)
    else:
        raise ValueError(f"Unsupported cv_mode: {cv_mode!r}")

    oof_preds: dict[str, np.ndarray] = {}
    metrics_out: dict[str, dict[str, Any]] = {}

    # M0: Static AFK
    m0 = tensor.afk_scores.astype(np.float64)
    oof_preds["M0_static_afk"] = m0
    metrics_out["M0_static_afk"] = compute_retrieval_metrics(m0, truth, exclude_pair_mask=excl)

    # M1: Zero-parameter linear-FPKM expression-gated AFK
    m1 = m0 * tensor.m1_expressed_mask[None, :].astype(np.float64)
    oof_preds["M1_expr_gated_afk"] = m1
    metrics_out["M1_expr_gated_afk"] = compute_retrieval_metrics(m1, truth, exclude_pair_mask=excl)

    # Learned models: M2 always runs; M3/M4 skip cleanly if n_pos < 300
    learned_models = ["M2_l2_logit"]
    skipped_models: dict[str, str] = {}
    if low_count_fallback:
        skipped_models["M3_monotonic_hgb"] = "skipped_low_count_n_pos_lt_300"
        if run_m4:
            skipped_models["M4_compact_mlp"] = "skipped_low_count_n_pos_lt_300"
    else:
        learned_models.append("M3_monotonic_hgb")
        if run_m4:
            learned_models.append("M4_compact_mlp")

    sub_genes_arr = np.asarray(tensor.substrate_genes)
    for mname in learned_models:
        oof = np.full((n_sites, n_k), np.nan, dtype=np.float64)
        for fold_i, (tr_s, tr_k, va_s, va_k) in enumerate(splits):
            tr_keep = (~excl[np.ix_(tr_s, tr_k)]).ravel()
            x_tr = tensor.features[np.ix_(tr_s, tr_k)].reshape(-1, n_feat)[tr_keep]
            y_tr = truth[np.ix_(tr_s, tr_k)].ravel().astype(np.int32)[tr_keep]
            x_va = tensor.features[np.ix_(va_s, va_k)].reshape(-1, n_feat)
            tr_groups = np.repeat(sub_genes_arr[tr_s], int(np.sum(tr_k)))[tr_keep]
            preds = _fit_predict_fold_model(
                mname, x_tr, y_tr, x_va, tr_sub_groups=tr_groups, seed=seed + fold_i
            )
            oof[np.ix_(va_s, va_k)] = preds.reshape(int(np.sum(va_s)), int(np.sum(va_k)))
        if np.isnan(oof).any():
            raise AssertionError(f"Unfilled OOF cells detected in {mname} ({cv_mode})")
        oof_preds[mname] = oof
        metrics_out[mname] = compute_retrieval_metrics(oof, truth, exclude_pair_mask=excl)

    return {
        "stratum": stratum_name,
        "cv_mode": cv_mode,
        "n_sites": n_sites,
        "n_kinases": n_k,
        "n_pairs": n_pairs,
        "n_pairs_masked": n_masked,
        "n_pos": n_pos,
        "n_neg": n_pairs - n_pos,
        "low_count_fallback_active": low_count_fallback,
        "skipped_models": skipped_models,
        "metrics": metrics_out,
        "oof_predictions": oof_preds,
    }


def run_hub_fingerprinting_negative_control(
    tensor: Q1cFeatureTensor,
    true_mask: np.ndarray,
    model_name: str = "M2_l2_logit",
    cv_mode: str = "bipartite",
    n_shuffles: int = 100,
    n_sub_folds: int = 5,
    n_fam_folds: int = 5,
    seed: int = SEED,
    exclude_pair_mask: np.ndarray | None = None,
) -> dict[str, Any]:
    """
    Blocker 6 mandatory negative control:
    Permute kinase-context feature columns (`tumor_context_col_indices`) across kinases
    `n_shuffles` times (`100` in full run, `SEED = 20261213`) while keeping static AFK
    features intact. If the model's CV gain over `M0` survives shuffled kinase profiles
    (or fails to beat the shuffled null at `p < 0.05`), flag `hub_fingerprinting_detected=True`!
    """
    truth = np.asarray(true_mask, dtype=bool)
    excl = (
        (np.asarray(exclude_pair_mask, dtype=bool) & (~truth))
        if exclude_pair_mask is not None
        else np.zeros_like(truth, dtype=bool)
    )
    n_sites, n_k, n_feat = tensor.features.shape

    if cv_mode == "bipartite":
        splits = generate_bipartite_cv_splits(
            tensor.substrate_genes, tensor.kinase_families, truth, n_sub_folds=n_sub_folds, n_fam_folds=n_fam_folds
        )
    else:
        splits = generate_substrate_group_cv_splits(tensor.substrate_genes, truth, n_folds=n_sub_folds)

    valid_rows = truth.sum(axis=1) > 0
    keep_eval_flat = (~excl[valid_rows]).ravel()
    y_eval_flat = truth[valid_rows].ravel().astype(np.int32)[keep_eval_flat]
    m0_metrics = compute_retrieval_metrics(tensor.afk_scores, truth, exclude_pair_mask=excl)
    m0_auprc = float(m0_metrics["micro_auprc"])

    def _eval_with_features(feat_arr: np.ndarray, run_seed: int) -> float:
        oof = np.full((n_sites, n_k), np.nan, dtype=np.float64)
        for fold_i, (tr_s, tr_k, va_s, va_k) in enumerate(splits):
            tr_keep = (~excl[np.ix_(tr_s, tr_k)]).ravel()
            x_tr = feat_arr[np.ix_(tr_s, tr_k)].reshape(-1, n_feat)[tr_keep]
            y_tr = truth[np.ix_(tr_s, tr_k)].ravel().astype(np.int32)[tr_keep]
            x_va = feat_arr[np.ix_(va_s, va_k)].reshape(-1, n_feat)
            # Fast fixed-alpha L2 logistic or HGB inside shuffle null for tractable 100-perm runtime
            preds = _fit_predict_fold_model(model_name, x_tr, y_tr, x_va, tr_sub_groups=None, seed=run_seed + fold_i)
            oof[np.ix_(va_s, va_k)] = preds.reshape(int(np.sum(va_s)), int(np.sum(va_k)))
        # Gate V2 W-4 & HB-5F: align row & exclude_pair masks strictly with compute_retrieval_metrics
        return float(average_precision_score(y_eval_flat, oof[valid_rows].ravel()[keep_eval_flat]))

    real_auprc = _eval_with_features(tensor.features, seed)
    real_delta = real_auprc - m0_auprc

    rng = np.random.default_rng(seed)
    ctx_cols = tensor.tumor_context_col_indices
    shuf_auprcs = np.empty(n_shuffles, dtype=np.float64)
    for b in range(n_shuffles):
        perm_k = rng.permutation(n_k)
        f_shuf = tensor.features.copy()
        f_shuf[:, :, ctx_cols] = f_shuf[:, perm_k, :][:, :, ctx_cols]
        shuf_auprcs[b] = _eval_with_features(f_shuf, seed + 10_000 + b)

    shuf_deltas = shuf_auprcs - m0_auprc
    # One-sided permutation p-value: does REAL tumor context beat SHUFFLED kinase context?
    p_real_vs_shuffled = float((1 + np.sum(shuf_auprcs >= real_auprc)) / (1 + n_shuffles))
    mean_shuf_delta = float(np.mean(shuf_deltas))

    # Hub fingerprinting detected if real context fails to beat shuffled null (p >= 0.05)
    # OR if shuffled context itself retains >= 50% of the apparent gain over M0 when real_delta > 0.005
    retains_gain_when_shuffled = bool(real_delta > 0.005 and mean_shuf_delta >= 0.5 * real_delta)
    hub_flagged = bool((p_real_vs_shuffled >= 0.05) or retains_gain_when_shuffled)

    return {
        "model_name": model_name,
        "cv_mode": cv_mode,
        "n_shuffles": int(n_shuffles),
        "m0_micro_auprc": m0_auprc,
        "real_micro_auprc": real_auprc,
        "real_delta_over_m0": float(real_delta),
        "shuffled_mean_micro_auprc": float(np.mean(shuf_auprcs)),
        "shuffled_sd_micro_auprc": float(np.std(shuf_auprcs)),
        "shuffled_mean_delta_over_m0": mean_shuf_delta,
        "p_real_beats_shuffled": p_real_vs_shuffled,
        "hub_fingerprinting_detected": hub_flagged,
    }


def evaluate_m4_adoption_gate(
    bipartite_result: dict[str, Any],
    true_mask: np.ndarray,
    substrate_genes: Sequence[str],
    m4_hub_control: dict[str, Any] | None = None,
    n_boot: int = 2_000,
    seed: int = SEED,
    exclude_pair_mask: np.ndarray | None = None,
) -> dict[str, Any]:
    """
    plan.md §3.1 Q1c M4 adoption gate:
      Adopt `M4_compact_mlp` ONLY if:
        1. `n_pos >= 300` (not in low-count fallback)
        2. Bi-partite CV `Delta mean_site_auprc >= +0.01` AND `Delta micro_auprc >= +0.01`
           with paired substrate-gene cluster bootstrap 95% CI strictly `> 0` over the
           best of `M1`, `M2`, `M3`
        3. Passes the hub-fingerprinting negative control (`hub_fingerprinting_detected == False`).
    """
    if bipartite_result.get("low_count_fallback_active", True) or "M4_compact_mlp" not in bipartite_result["oof_predictions"]:
        return {"adopt_m4": False, "reason": "skipped_or_low_count_fallback"}

    candidates = [k for k in ("M1_expr_gated_afk", "M2_l2_logit", "M3_monotonic_hgb") if k in bipartite_result["metrics"]]
    best_base = max(candidates, key=lambda m: bipartite_result["metrics"][m]["micro_auprc"])
    m4_oof = bipartite_result["oof_predictions"]["M4_compact_mlp"]
    base_oof = bipartite_result["oof_predictions"][best_base]

    boot = paired_substrate_cluster_bootstrap(
        m4_oof,
        base_oof,
        true_mask,
        substrate_genes,
        n_boot=n_boot,
        seed=seed,
        exclude_pair_mask=exclude_pair_mask,
    )
    delta_micro = float(
        bipartite_result["metrics"]["M4_compact_mlp"]["micro_auprc"]
        - bipartite_result["metrics"][best_base]["micro_auprc"]
    )
    delta_site = float(boot["delta_mean_site_auprc"]["point"])
    ci_lo = float(boot["delta_mean_site_auprc"]["ci95_low"])
    hub_ok = bool(m4_hub_control is not None and not m4_hub_control["hub_fingerprinting_detected"])

    adopt = bool((delta_micro >= 0.01) and (delta_site >= 0.01) and (ci_lo > 0.0) and hub_ok)
    return {
        "adopt_m4": adopt,
        "best_baseline": best_base,
        "delta_micro_auprc": delta_micro,
        "delta_mean_site_auprc": delta_site,
        "delta_mean_site_auprc_ci95_low": ci_lo,
        "hub_control_passed": hub_ok,
    }


def fit_final_q1c_posteriors(
    train_tensor: Q1cFeatureTensor,
    train_truth: np.ndarray,
    eval_tensor: Q1cFeatureTensor,
    model_name: str = "M2_l2_logit",
    seed: int = SEED,
    exclude_pair_mask: np.ndarray | None = None,
    chunk_sites: int = 500,
) -> tuple[np.ndarray, dict[str, Any]]:
    """
    Fit final leakage-free Q1c fusion model strictly on `train_tensor` (`Stratum 2a`)
    and predict calibrated posteriors `(N_eval, K)` on `eval_tensor` (e.g., dark sites
    for Stage 4 Q2b/Q2c) in memory-bounded site chunks (`chunk_sites=500`, W-NEW-4) to stay
    well below the `< 1.0 GiB` RSS budget even on `~21k` dark sites.
    Strictly omits `exclude_pair_mask` pairs (`HB-5F`) and respects low-count fallback.
    """
    truth = np.asarray(train_truth, dtype=bool)
    excl = (
        (np.asarray(exclude_pair_mask, dtype=bool) & (~truth))
        if exclude_pair_mask is not None
        else np.zeros_like(truth, dtype=bool)
    )
    n_pos = int(truth.sum())
    eff_model = "M2_l2_logit" if (n_pos < LOW_COUNT_FALLBACK_THRESHOLD and model_name != "M1_expr_gated_afk") else model_name

    if eff_model == "M1_expr_gated_afk" or n_pos < 5:
        post = eval_tensor.afk_scores.astype(np.float64) * eval_tensor.m1_expressed_mask[None, :].astype(np.float64)
        return post, {
            "model_used": "M1_expr_gated_afk",
            "n_pos_train": n_pos,
            "n_pairs_masked_train": int(excl.sum()),
            "fallback_to_m1": n_pos < 5,
        }

    n_tr_s, n_tr_k, n_feat = train_tensor.features.shape
    n_ev_s, n_ev_k, _ = eval_tensor.features.shape
    tr_keep = (~excl).ravel()
    x_tr = train_tensor.features.reshape(-1, n_feat)[tr_keep]
    y_tr = truth.ravel().astype(np.int32)[tr_keep]
    tr_groups = np.repeat(np.asarray(train_tensor.substrate_genes), n_tr_k)[tr_keep]

    fitted = _fit_fold_model(eff_model, x_tr, y_tr, tr_sub_groups=tr_groups, seed=seed)

    # Gate V2 W-NEW-4: Predict in bounded chunks of `chunk_sites` sites to prevent float64 RAM spikes
    out_post = np.empty((n_ev_s, n_ev_k), dtype=np.float64)
    step = max(1, int(chunk_sites))
    for start in range(0, n_ev_s, step):
        stop = min(n_ev_s, start + step)
        x_chunk = eval_tensor.features[start:stop].reshape(-1, n_feat)
        p_chunk = _predict_fitted_model(fitted, x_chunk)
        out_post[start:stop] = p_chunk.reshape(stop - start, n_ev_k)

    return out_post, {
        "model_used": eff_model,
        "n_pos_train": n_pos,
        "n_pairs_masked_train": int(excl.sum()),
        "chunk_sites": step,
        "fallback_to_m1": False,
    }
