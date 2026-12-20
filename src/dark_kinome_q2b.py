"""
Slice 4 — Q2b Co-Primary `M1` & `Q1c` Thresholded Weighted KSEA + Block Permutations.

Strictly enforces Gate V1 Blocker 8 & Warning 3 (`plan.md` §3.2 Q2b):
  1. Co-primary dark-kinase inference using BOTH:
       - `M1`: zero-parameter expression-gated static `AFK` (zero `Q1c` coupling)
       - `Q1c`: within-subtype-residualized context fusion posteriors
     gated by AFK's union trust filter (`ETD@10 >= 1.25 OR max_P_AFK >= 0.25`) and
     subtype-expressed linear-FPKM filter.
  2. Thresholded weights `w_{k,s} = P_post(k,s) * I[P_post(k,s) >= tau]` across
     `tau in {0.10, 0.25, 0.40}` (primary `tau = 0.25`), requiring effective substrate
     support `m_k = |{s : w_{k,s} > 0}| >= 5`, and closed-form vectorized weighted Z-score:
         Z_k = sum_s w_{k,s} * (t_s - mean(t)) / (sd(t) * sqrt(sum_s w_{k,s}^2)).
  3. Dual `10,000`-permutation significance testing (BH-FDR `< 0.05`):
       - **Site-label permutations** (`10,000` chunked vectorized BLAS `W_norm @ T_perm`)
       - **Substrate-gene block permutations** (`10,000`, permuting sites grouped by
         `substrate_gene` atomically so multi-site protein correlation never inflates p-values!).
"""

from __future__ import annotations

from typing import Any, Sequence

import numpy as np
import polars as pl
from statsmodels.stats.multitest import multipletests

from src import SEED

DEFAULT_TAU_GRID: tuple[float, ...] = (0.10, 0.25, 0.40)


def build_thresholded_ksea_weight_matrix(
    posterior_probs: np.ndarray,
    tau: float = 0.25,
    min_support: int = 5,
    site_trust_mask: np.ndarray | None = None,
    kinase_expressed_mask: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Construct normalized thresholded weight matrix `W_norm` `(K, N_sites)` where row `k` is
    `w_{k,s} / sqrt(sum_s w_{k,s}^2)` for eligible kinases (`m_k >= min_support` and expressed),
    enabling exact O(K * N_sites) vectorized BLAS Z-score computation `W_norm @ t_std`.

    Returns `(W_norm, support_counts, eligible_kinase_mask)`.
    """
    P = np.asarray(posterior_probs, dtype=np.float64)
    n_sites, n_k = P.shape
    W = np.where(P >= tau, P, 0.0)
    if site_trust_mask is not None:
        sm = np.asarray(site_trust_mask, dtype=bool)
        W = np.where(sm[:, None], W, 0.0)
    if kinase_expressed_mask is not None:
        km = np.asarray(kinase_expressed_mask, dtype=bool)
        W = np.where(km[None, :], W, 0.0)

    support = np.sum(W > 0.0, axis=0).astype(np.int32)
    l2_norms = np.sqrt(np.sum(W ** 2, axis=0))
    eligible = (support >= min_support) & (l2_norms > 1e-12)
    if kinase_expressed_mask is not None:
        eligible = eligible & np.asarray(kinase_expressed_mask, dtype=bool)

    W_norm = np.zeros((n_k, n_sites), dtype=np.float64)
    if np.any(eligible):
        W_norm[eligible] = (W[:, eligible] / l2_norms[None, eligible]).T
    return W_norm, support, eligible


def compute_weighted_ksea_z(
    t_stats: np.ndarray,
    posterior_probs: np.ndarray,
    tau: float = 0.25,
    min_support: int = 5,
    site_trust_mask: np.ndarray | None = None,
    kinase_expressed_mask: np.ndarray | None = None,
) -> dict[str, Any]:
    """
    Exact closed-form vectorized weighted KSEA Z-score:
      `Z_k = sum_s w_{k,s} * (t_s - mean(t)) / (sd(t) * sqrt(sum_s w_{k,s}^2))`
    computed strictly over finite `t_stats` sites (passing optional `site_trust_mask`).
    """
    t_arr = np.asarray(t_stats, dtype=np.float64)
    fin = np.isfinite(t_arr)
    if site_trust_mask is not None:
        fin = fin & np.asarray(site_trust_mask, dtype=bool)

    n_k = posterior_probs.shape[1]
    if int(np.sum(fin)) < 3:
        return {
            "z_scores": np.full(n_k, np.nan, dtype=np.float64),
            "support_counts": np.zeros(n_k, dtype=np.int32),
            "eligible_mask": np.zeros(n_k, dtype=bool),
            "w_norm": np.zeros((n_k, 0), dtype=np.float64),
            "t_std": np.zeros(0, dtype=np.float64),
            "fin_mask": fin,
        }

    t_fin = t_arr[fin]
    t_sd = float(np.std(t_fin, ddof=1))
    if t_sd < 1e-12:
        t_std = np.zeros_like(t_fin)
    else:
        t_std = (t_fin - float(np.mean(t_fin))) / t_sd

    W_norm, support, eligible = build_thresholded_ksea_weight_matrix(
        posterior_probs[fin],
        tau=tau,
        min_support=min_support,
        site_trust_mask=None,
        kinase_expressed_mask=kinase_expressed_mask,
    )
    z = np.full(n_k, np.nan, dtype=np.float64)
    if np.any(eligible) and t_sd >= 1e-12:
        z[eligible] = W_norm[eligible] @ t_std

    return {
        "z_scores": z,
        "support_counts": support,
        "eligible_mask": eligible,
        "w_norm": W_norm,
        "t_std": t_std,
        "fin_mask": fin,
    }


def _aggregate_gene_cluster_matrix(
    w_norm_elig: np.ndarray,
    t_std: np.ndarray,
    genes_fin: np.ndarray,
) -> np.ndarray:
    """
    Gate V2 HB-4 exact gene-cluster aggregation:
      Compute `U_{k, g} = sum_{s in gene g} (W_norm)_{k, s} * t_std_s` of shape `(K_elig, N_genes)`.
      100% row-order invariant and handles arbitrary unequal gene site counts (`AHNAK=217` vs `1`).
      Under the i.i.d. gene-cluster Rademacher sign-flip null `eps_g in {-1, +1}`,
      `Z_k^* = sum_g eps_g U_{k,g}` has exact variance `sum_g U_{k,g}^2` and preserves exact
      within-protein site correlation structure!
    """
    uniq_genes = sorted(set(genes_fin.tolist()))
    g_to_col = {g: idx for idx, g in enumerate(uniq_genes)}
    site_to_g = np.array([g_to_col[g] for g in genes_fin], dtype=np.int64)
    n_k_elig = w_norm_elig.shape[0]
    n_genes = len(uniq_genes)

    wt = w_norm_elig * t_std[None, :]  # (K_elig, N_eval_sites)
    U = np.zeros((n_k_elig, n_genes), dtype=np.float64)
    # Vectorized scatter-add along axis=1 (exact & row-order invariant!)
    np.add.at(U, (slice(None), site_to_g), wt)
    return U


def run_ksea_permutations(
    t_stats: np.ndarray,
    posterior_probs: np.ndarray,
    substrate_genes: Sequence[str],
    kinase_accessions: Sequence[str],
    tau: float = 0.25,
    min_support: int = 5,
    site_trust_mask: np.ndarray | None = None,
    kinase_expressed_mask: np.ndarray | None = None,
    n_perm: int = 10_000,
    chunk_size: int = 500,
    seed: int = SEED,
) -> pl.DataFrame:
    """
    Evaluate weighted KSEA significance with BOTH:
      1. `n_perm` site-label permutations (chunked BLAS `W_norm @ T_perm_std`)
      2. `n_perm` substrate-gene block permutations (Warning 3).
    Returns tidy Polars DataFrame with Z-scores, support `m_k`, empirical p-values,
    and BH-FDR (`< 0.05`) under both nulls.
    """
    obs = compute_weighted_ksea_z(
        t_stats=t_stats,
        posterior_probs=posterior_probs,
        tau=tau,
        min_support=min_support,
        site_trust_mask=site_trust_mask,
        kinase_expressed_mask=kinase_expressed_mask,
    )
    z_obs = obs["z_scores"]
    support = obs["support_counts"]
    eligible = obs["eligible_mask"]
    W_norm = obs["w_norm"]
    t_std = obs["t_std"]
    fin = obs["fin_mask"]

    n_k = len(kinase_accessions)
    n_eval_sites = len(t_std)
    p_site = np.full(n_k, np.nan, dtype=np.float64)
    fdr_site = np.full(n_k, np.nan, dtype=np.float64)
    p_block = np.full(n_k, np.nan, dtype=np.float64)
    fdr_block = np.full(n_k, np.nan, dtype=np.float64)

    elig_idx = np.where(eligible)[0]
    if len(elig_idx) > 0 and n_eval_sites >= 3 and n_perm > 0:
        W_e = W_norm[elig_idx]  # (K_elig, N_eval_sites)
        abs_z_obs = np.abs(z_obs[elig_idx])

        # 1. Site-label permutations (chunked vectorized BLAS — stays well under 150 MB RAM)
        rng_site = np.random.default_rng(seed)
        exceed_site = np.zeros(len(elig_idx), dtype=np.int64)
        done = 0
        while done < n_perm:
            b = min(chunk_size, n_perm - done)
            T_perm = np.empty((n_eval_sites, b), dtype=np.float64)
            for c in range(b):
                T_perm[:, c] = t_std[rng_site.permutation(n_eval_sites)]
            Z_perm = np.abs(W_e @ T_perm)
            exceed_site += np.sum(Z_perm >= abs_z_obs[:, None] - 1e-12, axis=1)
            done += b

        p_s = (1.0 + exceed_site) / float(1 + n_perm)
        p_site[elig_idx] = p_s
        _, fdr_s, _, _ = multipletests(p_s, method="fdr_bh")
        fdr_site[elig_idx] = fdr_s

        # 2. Gene-cluster Rademacher sign-flip null (Gate V2 HB-4: row-order invariant & valid for unequal blocks!)
        genes_fin = np.asarray(list(substrate_genes), dtype=str)[fin]
        U_gene = _aggregate_gene_cluster_matrix(W_e, t_std, genes_fin)  # (K_elig, N_genes)
        n_genes = U_gene.shape[1]

        rng_blk = np.random.default_rng(seed + 100_003)
        exceed_blk = np.zeros(len(elig_idx), dtype=np.int64)
        done = 0
        while done < n_perm:
            b = min(chunk_size, n_perm - done)
            # i.i.d. Rademacher signs {-1.0, +1.0} per gene g -> (N_genes, b)
            E_rad = (2.0 * rng_blk.integers(0, 2, size=(n_genes, b)) - 1.0).astype(np.float64)
            Z_perm = np.abs(U_gene @ E_rad)
            exceed_blk += np.sum(Z_perm >= abs_z_obs[:, None] - 1e-12, axis=1)
            done += b

        p_b = (1.0 + exceed_blk) / float(1 + n_perm)
        p_block[elig_idx] = p_b
        _, fdr_b, _, _ = multipletests(p_b, method="fdr_bh")
        fdr_block[elig_idx] = fdr_b

    return pl.DataFrame(
        {
            "kinase_accession": list(kinase_accessions),
            "tau": np.full(n_k, float(tau), dtype=np.float64),
            "support_m_k": support,
            "is_eligible": eligible,
            "ksea_z": z_obs,
            "p_perm_site": p_site,
            "fdr_perm_site": fdr_site,
            "p_perm_block": p_block,
            "fdr_perm_block": fdr_block,
            "sig_both_fdr_005": (fdr_site < 0.05) & (fdr_block < 0.05),
        }
    )


def run_q2b_coprimary_ksea(
    t_stats: np.ndarray,
    m1_posteriors: np.ndarray,
    q1c_posteriors: np.ndarray | None,
    etd10: np.ndarray,
    raw_afk_scores: np.ndarray,
    substrate_genes: Sequence[str],
    kinase_accessions: Sequence[str],
    subtype_expressed_mask: np.ndarray,
    tau_grid: tuple[float, ...] = DEFAULT_TAU_GRID,
    min_support: int = 5,
    n_perm: int = 10_000,
    seed: int = SEED,
) -> pl.DataFrame:
    """
    Run co-primary `M1` (zero-parameter expression-gated static `AFK`) AND `Q1c`
    (within-subtype-residualized context fusion) dark-kinase KSEA across `tau_grid`,
    gated by `ETD@10 >= 1.25 OR max_P_AFK >= 0.25` and `subtype_expressed_mask`.
    """
    max_p = np.max(np.asarray(raw_afk_scores, dtype=np.float64), axis=1)
    trust_mask = (np.asarray(etd10, dtype=np.float64) >= 1.25) | (max_p >= 0.25)

    arms: list[tuple[str, np.ndarray]] = [("M1_static_expr_gated", m1_posteriors)]
    if q1c_posteriors is not None:
        arms.append(("Q1c_context_fusion", q1c_posteriors))

    tables: list[pl.DataFrame] = []
    for arm_idx, (arm_name, post_mat) in enumerate(arms):
        for tau_idx, tau in enumerate(tau_grid):
            df_res = run_ksea_permutations(
                t_stats=t_stats,
                posterior_probs=post_mat,
                substrate_genes=substrate_genes,
                kinase_accessions=kinase_accessions,
                tau=tau,
                min_support=min_support,
                site_trust_mask=trust_mask,
                kinase_expressed_mask=subtype_expressed_mask,
                n_perm=n_perm,
                seed=seed + arm_idx * 1_000 + tau_idx * 100,
            ).with_columns(pl.lit(arm_name).alias("posterior_source"))
            tables.append(df_res)

    return pl.concat(tables)
