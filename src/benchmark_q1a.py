"""
Slice 2 — Q1a 4-Stratum Circularity-Controlled Benchmark & Perturbation Sensitivity.

Strictly enforces Gate V1 contracts & Watchdog Fixes:
  1. Watchdog Fix (a): Maps `GPS 6.0`'s 3,846 mouse S/T rows (`is_mouse_ortholog_entry=True`)
     to human ortholog `(human_acc, human_pos, aa)` via disk-cached UniProt mouse sequence
     retrieval + exact 10-mer / conserved 7-mer window alignment so mouse-trained pairs
     genuinely exclude matched human CPTAC sites in `Stratum 2a` and `Stratum 2b`.
  2. Watchdog Fix (b): Preserves exact `-N` UniProt isoform accessions across every
     coordinate join (NEVER blindly stripping `-N` onto canonical AFK coordinates).
  3. 4 Anti-Circularity Strata:
       - Stratum 1: Full manually curated OmniPath (NLP-only ProtMapper stripped)
       - Stratum 2a: Expanded pair exclusion (`GPS 6.0` aliases/`-family`/mouse orthologs + `Sugiyama 2019`)
       - Stratum 2b (Co-primary gate): Strict site-level exclusion (any site in expanded `GPS 6.0` or `Sugiyama 2019`)
       - Stratum 3a/3b: Open-license-only vs NLP-only ProtMapper; study-frequency bins (top-10 hubs / mid / dark) & 8 groups
       - Stratum 4a: `SIGNOR 4.0` strictly post-May 2023 micro-check with Clopper-Pearson CIs
       - Stratum 4b (Co-primary gate): `saezlab/benchmarKIN` (`hernandezData`/`hijaziData`) causal perturbations via `rdata`
  4. Explicit per-pair pooled metrics vs per-site min-rank metrics (`MTKR`, `Top-k`,
     `auCDF@10/@25`, single-kinase MRR vs multi-kinase AUPRC) + paired substrate-gene
     cluster bootstrap (`B = 2,000`, `SEED = 20261213`).
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import pandas as pd
import polars as pl
import rdata
import requests
from scipy import stats
from sklearn.metrics import average_precision_score, roc_auc_score

from src import CACHE_DIR, SEED
from src.io_harmonize import UniProtIndex

# Clean rdata class map suppressing tbl_df / tbl UserWarnings (zero-warning pytest!)
_RDATA_CLASS_MAP = {
    **rdata.conversion.DEFAULT_CLASS_MAP,
    "tbl_df": rdata.conversion.DEFAULT_CLASS_MAP["data.frame"],
    "tbl": rdata.conversion.DEFAULT_CLASS_MAP["data.frame"],
}


def fetch_mouse_uniprot_sequences_cached(
    mouse_accessions: list[str],
    cache_path: Path = CACHE_DIR / "gps6_mouse_uniprot.parquet",
    allow_network: bool = True,
) -> pl.DataFrame:
    """
    Disk-cached batch retrieval of mouse UniProt sequences + primary gene symbols
    for GPS 6.0's `Mus musculus` substrate accessions (`~1,200` unique IDs).
    """
    uniq = sorted({a.strip() for a in mouse_accessions if a and str(a).strip()})
    existing: dict[str, dict[str, str]] = {}
    if cache_path.exists():
        df_old = pl.read_parquet(cache_path)
        for r in df_old.iter_rows(named=True):
            existing[r["mouse_accession"]] = r

    missing = [a for a in uniq if a not in existing]
    if missing and allow_network:
        # Query UniProt REST in clean 100-accession chunks
        for start in range(0, len(missing), 100):
            batch = missing[start : start + 100]
            url = (
                "https://rest.uniprot.org/uniprotkb/accessions"
                f"?accessions={','.join(batch)}&fields=accession,id,gene_primary,sequence&format=tsv"
            )
            try:
                resp = requests.get(url, timeout=30)
                if resp.status_code == 200:
                    lines = resp.text.splitlines()
                    for line in lines[1:]:
                        parts = line.split("\t")
                        if len(parts) >= 4:
                            acc, entry_id, gene_p, seq = (
                                parts[0].strip(),
                                parts[1].strip().upper(),
                                parts[2].strip().upper(),
                                parts[3].strip().upper(),
                            )
                            existing[acc] = {
                                "mouse_accession": acc,
                                "mouse_entry_name": entry_id,
                                "mouse_gene_upper": gene_p,
                                "mouse_sequence": seq,
                            }
            except requests.RequestException:
                break

        if existing:
            cache_path.parent.mkdir(parents=True, exist_ok=True)
            pl.DataFrame(
                list(existing.values()),
                schema={
                    "mouse_accession": pl.Utf8,
                    "mouse_entry_name": pl.Utf8,
                    "mouse_gene_upper": pl.Utf8,
                    "mouse_sequence": pl.Utf8,
                },
            ).write_parquet(cache_path)

    rows = [existing[a] for a in uniq if a in existing]
    return pl.DataFrame(
        rows,
        schema={
            "mouse_accession": pl.Utf8,
            "mouse_entry_name": pl.Utf8,
            "mouse_gene_upper": pl.Utf8,
            "mouse_sequence": pl.Utf8,
        },
    )


def map_gps6_mouse_orthologs_to_human(
    gps6_df: pl.DataFrame,
    uniprot_index: UniProtIndex,
    mouse_seq_df: pl.DataFrame | None = None,
    cache_path: Path = CACHE_DIR / "gps6_mouse_uniprot.parquet",
    allow_network: bool = True,
) -> tuple[pl.DataFrame, dict[str, int]]:
    """
    Watchdog Fix (a): Map GPS 6.0's `Mus musculus` S/T entries (`3,846` raw rows)
    onto conserved human ortholog `(human_accession, human_pos_1based, aa)` coordinates
    via exact 10-mer window match, conserved 7-mer (`-3..+3`) match within ±40 aa, or
    exact conserved residue coordinate match on the orthologous human canonical sequence.
    """
    mouse_rows = gps6_df.filter(pl.col("is_mouse_ortholog_entry"))
    if mouse_rows.height == 0:
        empty = pl.DataFrame(
            schema={
                "kinase_accession": pl.Utf8,
                "human_substrate_accession": pl.Utf8,
                "residue_type": pl.Utf8,
                "human_residue_number": pl.Int32,
                "ortholog_match_tier": pl.Utf8,
            }
        )
        return empty, {"mouse_rows_in": 0, "mouse_rows_mapped_to_human": 0}

    if mouse_seq_df is None:
        m_accs = mouse_rows["substrate_accession"].unique().to_list()
        mouse_seq_df = fetch_mouse_uniprot_sequences_cached(
            m_accs, cache_path=cache_path, allow_network=allow_network
        )

    m_lookup = {r["mouse_accession"]: r for r in mouse_seq_df.iter_rows(named=True)}
    mapped_rows: list[dict[str, Any]] = []
    tier_counts = {"exact_10mer": 0, "conserved_7mer": 0, "exact_pos_aa": 0, "unmapped": 0}

    # Cache (mouse_acc, pos, aa) -> (human_acc, human_pos, tier) to avoid redundant scans
    site_cache: dict[tuple[str, int, str], tuple[str, int, str] | None] = {}

    for rec in mouse_rows.iter_rows(named=True):
        m_acc = rec["substrate_accession"]
        m_pos = int(rec["residue_number"])
        aa = str(rec["residue_type"]).upper()
        key = (m_acc, m_pos, aa)

        if key not in site_cache:
            res_map: tuple[str, int, str] | None = None
            minfo = m_lookup.get(m_acc)
            if minfo is not None:
                m_seq = minfo["mouse_sequence"]
                m_gene = minfo["mouse_gene_upper"]
                m_entry = minfo["mouse_entry_name"]
                # Resolve human ortholog canonical accession (entry *_MOUSE -> *_HUMAN first, then gene)
                h_acc: str | None = None
                if m_entry.endswith("_MOUSE"):
                    h_acc = uniprot_index.entry_to_acc.get(m_entry[:-6] + "_HUMAN")
                if h_acc is None and m_gene and m_gene in uniprot_index.gene_to_accs:
                    h_acc = uniprot_index.gene_to_accs[m_gene][0]

                if h_acc is not None and 1 <= m_pos <= len(m_seq):
                    h_seq = uniprot_index.acc_to_seq.get(h_acc, "")
                    idx0 = m_pos - 1
                    # 1. Exact 10-mer (-5..+4) window match on human ortholog
                    if idx0 >= 5 and idx0 + 5 <= len(m_seq):
                        w10 = m_seq[idx0 - 5 : idx0 + 5]
                        hit10 = h_seq.find(w10)
                        if hit10 != -1 and h_seq[hit10 + 5] == aa:
                            res_map = (h_acc, hit10 + 6, "exact_10mer")
                    # 2. Conserved 7-mer (-3..+3) within ±40 aa
                    if res_map is None and idx0 >= 3 and idx0 + 4 <= len(m_seq):
                        w7 = m_seq[idx0 - 3 : idx0 + 4]
                        lo = max(0, idx0 - 43)
                        hi = min(len(h_seq), idx0 + 47)
                        sub_hit = h_seq.find(w7, lo, hi)
                        if sub_hit != -1 and h_seq[sub_hit + 3] == aa:
                            res_map = (h_acc, sub_hit + 4, "conserved_7mer")
                    # 3. Exact same 1-based coordinate + residue match on orthologous human protein
                    if res_map is None and uniprot_index.verify_residue(h_acc, m_pos, aa):
                        res_map = (h_acc, m_pos, "exact_pos_aa")
            site_cache[key] = res_map

        hit = site_cache[key]
        if hit is None:
            tier_counts["unmapped"] += 1
            continue
        h_acc, h_pos, tier = hit
        tier_counts[tier] += 1
        mapped_rows.append(
            {
                "kinase_accession": rec["kinase_accession"],
                "human_substrate_accession": h_acc,
                "residue_type": aa,
                "human_residue_number": h_pos,
                "ortholog_match_tier": tier,
            }
        )

    out_df = pl.DataFrame(
        mapped_rows,
        schema={
            "kinase_accession": pl.Utf8,
            "human_substrate_accession": pl.Utf8,
            "residue_type": pl.Utf8,
            "human_residue_number": pl.Int32,
            "ortholog_match_tier": pl.Utf8,
        },
    )
    stats_out = {
        "mouse_rows_in": mouse_rows.height,
        "mouse_rows_mapped_to_human": out_df.height,
        **tier_counts,
    }
    return out_df, stats_out


def build_q1a_exclusion_sets(
    gps6_df: pl.DataFrame,
    gps6_mouse_human_df: pl.DataFrame,
    sugiyama_df: pl.DataFrame,
) -> tuple[set[tuple[str, str, int, str]], set[tuple[str, int, str]]]:
    """
    Build exact `(kinase_acc, substrate_acc, pos_1based, aa)` pair exclusions (`Stratum 2a`)
    and `(substrate_acc, pos_1based, aa)` site exclusions (`Stratum 2b`), strictly preserving
    exact `-N` isoform accessions (Watchdog Fix (b) — NEVER stripping `-N`).
    """
    pair_excl: set[tuple[str, str, int, str]] = set()
    site_excl: set[tuple[str, int, str]] = set()

    # Human GPS 6.0 entries
    gps_human = gps6_df.filter(~pl.col("is_mouse_ortholog_entry"))
    for r in gps_human.iter_rows(named=True):
        s_acc = str(r["substrate_accession"])
        pos = int(r["residue_number"])
        aa = str(r["residue_type"]).upper()
        site_excl.add((s_acc, pos, aa))
        if r["kinase_accession"] is not None:
            pair_excl.add((str(r["kinase_accession"]), s_acc, pos, aa))

    # Mouse -> Human ortholog GPS 6.0 entries (Watchdog Fix (a))
    for r in gps6_mouse_human_df.iter_rows(named=True):
        s_acc = str(r["human_substrate_accession"])
        pos = int(r["human_residue_number"])
        aa = str(r["residue_type"]).upper()
        site_excl.add((s_acc, pos, aa))
        if r["kinase_accession"] is not None:
            pair_excl.add((str(r["kinase_accession"]), s_acc, pos, aa))

    # Sugiyama 2019 entries
    for r in sugiyama_df.iter_rows(named=True):
        if r["substrate_accession"] is None:
            continue
        s_acc = str(r["substrate_accession"])
        pos = int(r["residue_number"])
        aa = str(r["residue_type"]).upper()
        site_excl.add((s_acc, pos, aa))
        if r["kinase_accession"] is not None:
            pair_excl.add((str(r["kinase_accession"]), s_acc, pos, aa))

    return pair_excl, site_excl


def build_q1a_strata(
    omnipath_df: pl.DataFrame,
    cptac_sites_set: set[tuple[str, int, str]],
    kinase_universe: set[str],
    pair_exclusions: set[tuple[str, str, int, str]],
    site_exclusions: set[tuple[str, int, str]],
    signor4_post_may2023_df: pl.DataFrame | None = None,
) -> dict[str, pl.DataFrame]:
    """
    Construct the 4 anti-circularity benchmark strata strictly keyed on exact
    `(substrate_accession, residue_number, residue_type)` (no `-N` stripping!).
    """
    op_st = omnipath_df.filter(pl.col("is_st") & pl.col("enzyme").is_in(list(kinase_universe)))
    # Filter to exact CPTAC-BRCA site coordinates
    rows_all: list[dict[str, Any]] = []
    for r in op_st.iter_rows(named=True):
        s_acc = str(r["substrate"])
        pos = int(r["residue_number"])
        aa = str(r["residue_type"]).upper()
        if (s_acc, pos, aa) not in cptac_sites_set:
            continue
        k_acc = str(r["enzyme"])
        rows_all.append(
            {
                "kinase_accession": k_acc,
                "substrate_accession": s_acc,
                "residue_number": pos,
                "residue_type": aa,
                "is_manual_curated": bool(r["is_manual_curated"]),
                "is_open_license_only": bool(r["is_open_license_only"]),
                "is_nlp_only_protmapper": bool(r["is_nlp_only_protmapper"]),
                "in_gps6_or_sugiyama_pair": (k_acc, s_acc, pos, aa) in pair_exclusions,
                "in_gps6_or_sugiyama_site": (s_acc, pos, aa) in site_exclusions,
            }
        )

    schema = {
        "kinase_accession": pl.Utf8,
        "substrate_accession": pl.Utf8,
        "residue_number": pl.Int32,
        "residue_type": pl.Utf8,
        "is_manual_curated": pl.Boolean,
        "is_open_license_only": pl.Boolean,
        "is_nlp_only_protmapper": pl.Boolean,
        "in_gps6_or_sugiyama_pair": pl.Boolean,
        "in_gps6_or_sugiyama_site": pl.Boolean,
    }
    base = pl.DataFrame(rows_all, schema=schema).unique(
        subset=["kinase_accession", "substrate_accession", "residue_number", "residue_type"]
    )

    stratum1 = base.filter(pl.col("is_manual_curated"))
    stratum2a = stratum1.filter(~pl.col("in_gps6_or_sugiyama_pair"))
    stratum2b = stratum1.filter(~pl.col("in_gps6_or_sugiyama_site"))
    stratum3a_open = base.filter(pl.col("is_open_license_only"))
    stratum3a_nlp = base.filter(pl.col("is_nlp_only_protmapper"))

    out = {
        "stratum1_manual_curated": stratum1,
        "stratum2a_non_training_pairs": stratum2a,
        "stratum2b_non_training_sites": stratum2b,
        "stratum3a_open_license": stratum3a_open,
        "stratum3a_nlp_only": stratum3a_nlp,
    }
    if signor4_post_may2023_df is not None:
        out["stratum4a_signor_post_may2023"] = signor4_post_may2023_df
    return out


def clopper_pearson_ci(k: int, n: int, alpha: float = 0.05) -> tuple[float, float]:
    """Exact Clopper-Pearson binomial confidence interval for small-n strata (Stratum 4a)."""
    if n <= 0:
        return np.nan, np.nan
    lo = 0.0 if k == 0 else float(stats.beta.ppf(alpha / 2.0, k, n - k + 1))
    hi = 1.0 if k == n else float(stats.beta.ppf(1.0 - alpha / 2.0, k + 1, n - k))
    return lo, hi


def compute_retrieval_metrics(
    scores: np.ndarray,
    true_mask: np.ndarray,
    exclude_pair_mask: np.ndarray | None = None,
) -> dict[str, Any]:
    """
    Compute BOTH per-pair pooled metrics AND per-site min-rank metrics (Warning 2):
      - Per-pair pooled: `micro_auroc`, `micro_auprc`
      - Per-site min-rank: `mtkr`, `atkr`, `top1`, `top3`, `top5`, `top10`,
        `auCDF@10`, `auCDF@25`, `mean_site_auroc`, `mean_site_auprc`,
        explicitly separating `single_kinase_mrr` (`61.4%` sites where AUPRC = 1/rank)
        from `multi_kinase_mean_auprc`.
      - Gate V2 HB-5F: When `exclude_pair_mask` is supplied (e.g., `GPS 6.0` / `Sugiyama 2019`
        known training positives excluded from `Stratum 2a`), masked non-target pairs are omitted
        from BOTH pooled micro-AUPRC/AUROC denominators and per-site rankings so known training
        positives are NEVER scored as false negatives (`y = 0`).
    """
    scores = np.asarray(scores, dtype=np.float64)
    truth = np.asarray(true_mask, dtype=bool)
    n_sites, n_k = scores.shape
    if n_sites == 0 or not np.any(truth):
        return {"n_sites": int(n_sites), "n_pairs_pos": 0}

    excl = (
        (np.asarray(exclude_pair_mask, dtype=bool) & (~truth))
        if exclude_pair_mask is not None
        else np.zeros_like(truth, dtype=bool)
    )

    # Only evaluate sites with at least 1 positive kinase in this universe
    pos_counts = truth.sum(axis=1)
    valid = pos_counts > 0
    scores_v = scores[valid]
    truth_v = truth[valid]
    excl_v = excl[valid]
    pos_v = pos_counts[valid]
    nv = int(scores_v.shape[0])

    # 1. Per-pair pooled micro metrics (omitting masked pairs)
    keep_flat = (~excl_v).ravel()
    y_flat = truth_v.ravel().astype(np.int32)[keep_flat]
    s_flat = scores_v.ravel()[keep_flat]
    micro_auroc = float(roc_auc_score(y_flat, s_flat)) if len(np.unique(y_flat)) == 2 else np.nan
    micro_auprc = float(average_precision_score(y_flat, s_flat)) if len(np.unique(y_flat)) == 2 else np.nan

    # 2. Per-site min-rank & rank-CDF metrics (higher score = rank 1; average tie breaking)
    min_ranks = np.empty(nv, dtype=np.float64)
    site_aurocs: list[float] = []
    site_auprcs: list[float] = []
    single_mrrs: list[float] = []
    multi_auprcs: list[float] = []

    for i in range(nv):
        keep_i = ~excl_v[i]
        si = scores_v[i, keep_i]
        ti = truth_v[i, keep_i]
        # Ranks 1..K_eff (1 = highest score)
        ranks = stats.rankdata(-si, method="average")
        true_ranks = ranks[ti]
        mr = float(np.min(true_ranks))
        min_ranks[i] = mr

        yi = ti.astype(np.int32)
        if 0 < yi.sum() < len(yi):
            site_aurocs.append(float(roc_auc_score(yi, si)))
            ap = float(average_precision_score(yi, si))
            site_auprcs.append(ap)
            if pos_v[i] == 1:
                single_mrrs.append(1.0 / mr)
            else:
                multi_auprcs.append(ap)

    # auCDF@K: mean over r=1..K of P(min_rank <= r) (exact AFK Table 1 definition)
    def aucdf(k_max: int) -> float:
        ks = np.arange(1, k_max + 1, dtype=np.float64)
        return float(np.mean(min_ranks[:, None] <= ks[None, :]))

    return {
        "n_sites": nv,
        "n_kinases": int(n_k),
        "n_pairs_pos": int(truth_v.sum()),
        "n_pairs_masked": int(excl_v.sum()),
        "frac_single_kinase_sites": float(np.mean(pos_v == 1)),
        "micro_auroc": micro_auroc,
        "micro_auprc": micro_auprc,
        "mtkr": float(np.median(min_ranks)),
        "atkr": float(np.mean(min_ranks)),
        "top1_recall": float(np.mean(min_ranks <= 1.0)),
        "top3_recall": float(np.mean(min_ranks <= 3.0)),
        "top5_recall": float(np.mean(min_ranks <= 5.0)),
        "top10_recall": float(np.mean(min_ranks <= 10.0)),
        "auCDF@10": aucdf(10),
        "auCDF@25": aucdf(25),
        "mean_site_auroc": float(np.mean(site_aurocs)) if site_aurocs else np.nan,
        "mean_site_auprc": float(np.mean(site_auprcs)) if site_auprcs else np.nan,
        "single_kinase_mrr": float(np.mean(single_mrrs)) if single_mrrs else np.nan,
        "multi_kinase_mean_auprc": float(np.mean(multi_auprcs)) if multi_auprcs else np.nan,
    }


def paired_substrate_cluster_bootstrap(
    scores_a: np.ndarray,
    scores_b: np.ndarray,
    true_mask: np.ndarray,
    substrate_genes: Sequence[str],
    n_boot: int = 2_000,
    seed: int = SEED,
    exclude_pair_mask: np.ndarray | None = None,
) -> dict[str, dict[str, float]]:
    """
    Paired substrate-gene cluster bootstrap (`B = 2,000`, `SEED = 20261213`) for
    head-to-head deltas `Delta = metric(A) - metric(B)` so multi-site proteins stay
    independent across resamples.
    """
    truth = np.asarray(true_mask, dtype=bool)
    excl = (
        (np.asarray(exclude_pair_mask, dtype=bool) & (~truth))
        if exclude_pair_mask is not None
        else np.zeros_like(truth, dtype=bool)
    )
    valid = truth.sum(axis=1) > 0
    sa = np.asarray(scores_a, dtype=np.float64)[valid]
    sb = np.asarray(scores_b, dtype=np.float64)[valid]
    tr = truth[valid]
    ex = excl[valid]
    genes = np.asarray(list(substrate_genes), dtype=str)[valid]
    nv, n_k = sa.shape

    # Precompute fast per-site stats once for O(B * N) vectorized bootstrap
    mr_a = np.empty(nv, dtype=np.float64)
    mr_b = np.empty(nv, dtype=np.float64)
    ap_a = np.empty(nv, dtype=np.float64)
    ap_b = np.empty(nv, dtype=np.float64)
    ks10 = np.arange(1, 11, dtype=np.float64)
    for i in range(nv):
        ki = ~ex[i]
        ra = stats.rankdata(-sa[i, ki], method="average")
        rb = stats.rankdata(-sb[i, ki], method="average")
        mr_a[i] = float(np.min(ra[tr[i, ki]]))
        mr_b[i] = float(np.min(rb[tr[i, ki]]))
        yi = tr[i, ki].astype(np.int32)
        ap_a[i] = float(average_precision_score(yi, sa[i, ki]))
        ap_b[i] = float(average_precision_score(yi, sb[i, ki]))

    top5_a = (mr_a <= 5.0).astype(np.float64)
    top5_b = (mr_b <= 5.0).astype(np.float64)
    top1_a = (mr_a <= 1.0).astype(np.float64)
    top1_b = (mr_b <= 1.0).astype(np.float64)
    aucdf10_a = np.mean(mr_a[:, None] <= ks10[None, :], axis=1)
    aucdf10_b = np.mean(mr_b[:, None] <= ks10[None, :], axis=1)

    # Group site indices by substrate_gene
    uniq_genes = sorted(set(genes.tolist()))
    gene_to_idx = [np.where(genes == g)[0] for g in uniq_genes]
    n_genes = len(uniq_genes)
    rng = np.random.default_rng(seed)

    deltas: dict[str, np.ndarray] = {
        "delta_top1_recall": np.empty(n_boot, dtype=np.float64),
        "delta_top5_recall": np.empty(n_boot, dtype=np.float64),
        "delta_auCDF@10": np.empty(n_boot, dtype=np.float64),
        "delta_mean_site_auprc": np.empty(n_boot, dtype=np.float64),
        "delta_micro_auprc": np.empty(n_boot, dtype=np.float64),
        "delta_mtkr": np.empty(n_boot, dtype=np.float64),
    }

    for b in range(n_boot):
        draw = rng.integers(0, n_genes, size=n_genes)
        idx = np.concatenate([gene_to_idx[g] for g in draw])
        deltas["delta_top1_recall"][b] = float(np.mean(top1_a[idx] - top1_b[idx]))
        deltas["delta_top5_recall"][b] = float(np.mean(top5_a[idx] - top5_b[idx]))
        deltas["delta_auCDF@10"][b] = float(np.mean(aucdf10_a[idx] - aucdf10_b[idx]))
        deltas["delta_mean_site_auprc"][b] = float(np.mean(ap_a[idx] - ap_b[idx]))
        kb = (~ex[idx]).ravel()
        y_b = tr[idx].ravel().astype(np.int32)[kb]
        deltas["delta_micro_auprc"][b] = float(
            average_precision_score(y_b, sa[idx].ravel()[kb]) - average_precision_score(y_b, sb[idx].ravel()[kb])
        )
        deltas["delta_mtkr"][b] = float(np.median(mr_a[idx]) - np.median(mr_b[idx]))

    k_all = (~ex).ravel()
    y_all = tr.ravel().astype(np.int32)[k_all]
    point = {
        "delta_top1_recall": float(np.mean(top1_a - top1_b)),
        "delta_top5_recall": float(np.mean(top5_a - top5_b)),
        "delta_auCDF@10": float(np.mean(aucdf10_a - aucdf10_b)),
        "delta_mean_site_auprc": float(np.mean(ap_a - ap_b)),
        "delta_micro_auprc": float(
            average_precision_score(y_all, sa.ravel()[k_all]) - average_precision_score(y_all, sb.ravel()[k_all])
        ),
        "delta_mtkr": float(np.median(mr_a) - np.median(mr_b)),
    }
    summary: dict[str, dict[str, float]] = {}
    for k, arr in deltas.items():
        lo, hi = np.percentile(arr, [2.5, 97.5])
        summary[k] = {
            "point": point[k],
            "ci95_low": float(lo),
            "ci95_high": float(hi),
            "n_boot": int(n_boot),
            "n_substrate_clusters": int(n_genes),
        }
    return summary


def load_benchmarkin_st_perturbations(
    benchmarkin_dir: Path,
    afk_meta_df: pl.DataFrame,
    uniprot_index: UniProtIndex,
) -> tuple[pd.DataFrame, pl.DataFrame]:
    """
    Co-primary Stratum 4b: Load `saezlab/benchmarKIN` (`hernandezData/Meta.rda` and
    `hijaziData/Meta.rda`) via `rdata` with zero warnings, filtering strictly to
    Serine/Threonine kinase perturbations whose target maps cleanly to `AFK 372`.
    """
    afk_name_to_acc = {r["kinase_name"].upper(): r["kinase_accession"] for r in afk_meta_df.iter_rows(named=True)}

    def _read_rda(path: Path) -> pd.DataFrame:
        parsed = rdata.parser.parse_file(path)
        conv = rdata.conversion.convert(parsed, constructor_dict=_RDATA_CLASS_MAP)
        return list(conv.values())[0]

    h_data = _read_rda(benchmarkin_dir / "hernandezData.rda")
    h_meta = _read_rda(benchmarkin_dir / "hernandezMeta.rda")
    j_data = _read_rda(benchmarkin_dir / "hijaziData.rda")
    j_meta = _read_rda(benchmarkin_dir / "hijaziMeta.rda")

    meta_rows: list[dict[str, Any]] = []
    seen_meta_pairs: set[tuple[str, str]] = set()
    for ds_name, mdf, ddf in [("hernandez", h_meta, h_data), ("hijazi", j_meta, j_data)]:
        avail_cols = set(ddf.columns)
        for _, r in mdf.iterrows():
            cid = str(r["id"]).strip()
            if cid not in avail_cols:
                continue
            cls = str(r.get("class", "")).strip()
            # HB-2: Retain both Serine/Threonine AND Dual-specificity targets inside AFK 372
            if ("Serine/Threonine" not in cls) and ("Dual-specificity" not in cls):
                continue
            raw_target = str(r.get("target", "")).strip()
            # HB-2: Split semicolon-delimited multi-target perturbations (e.g., AKT1;AKT3 in hijaziMeta)
            for tok in raw_target.split(";"):
                target = tok.strip().upper()
                k_acc = afk_name_to_acc.get(target)
                if k_acc is None:
                    continue
                pid = f"{ds_name}::{cid}"
                if (pid, k_acc) in seen_meta_pairs:
                    continue
                seen_meta_pairs.add((pid, k_acc))
                meta_rows.append(
                    {
                        "dataset": ds_name,
                        "perturbation_id": pid,
                        "raw_col": cid,
                        "target_kinase_name": target,
                        "target_kinase_accession": k_acc,
                        "sign": float(r.get("sign", -1.0)),
                    }
                )

    meta_pl = pl.DataFrame(meta_rows)

    # Parse site IDs `GENE_S103|GENE|S103` -> AA-verified UniProt coordinates (canonical exact match)
    site_re = re.compile(r"^([ST])(\d+)$")
    dfs_out: list[pd.DataFrame] = []
    for ds_name, ddf in [("hernandez", h_data), ("hijazi", j_data)]:
        # HB-2: Deduplicate raw_col so multi-target perturbations NEVER create duplicate columns in pert_df!
        ds_cols = list(dict.fromkeys(r["raw_col"] for r in meta_rows if r["dataset"] == ds_name))
        if not ds_cols:
            continue
        ids = ddf["ID"].astype(str).tolist()
        keep_idx: list[int] = []
        s_keys: list[str] = []
        s_accs: list[str] = []
        s_aas: list[str] = []
        s_poss: list[int] = []
        for idx_i, raw_id in enumerate(ids):
            parts = raw_id.split("|")
            if len(parts) < 3:
                continue
            gene = parts[1].strip().upper()
            m = site_re.match(parts[2].strip().upper())
            if not m:
                continue
            aa, pos = m.group(1), int(m.group(2))
            accs = uniprot_index.gene_to_accs.get(gene, [])
            if not accs or not uniprot_index.verify_residue(accs[0], pos, aa):
                continue
            keep_idx.append(idx_i)
            s_keys.append(f"{accs[0]}:{aa}{pos}")
            s_accs.append(accs[0])
            s_aas.append(aa)
            s_poss.append(pos)
        if not keep_idx:
            continue
        val_sub = ddf.iloc[keep_idx][ds_cols].copy()
        val_sub.columns = [f"{ds_name}::{c}" for c in ds_cols]
        meta_sub = pd.DataFrame(
            {
                "site_key": s_keys,
                "substrate_accession": s_accs,
                "residue_type": s_aas,
                "residue_number": s_poss,
            },
            index=val_sub.index,
        )
        ds_df = pd.concat([meta_sub, val_sub], axis=1).groupby(
            ["site_key", "substrate_accession", "residue_type", "residue_number"], as_index=False
        ).first()
        dfs_out.append(ds_df)

    if not dfs_out:
        pert_df = pd.DataFrame(columns=["site_key", "substrate_accession", "residue_type", "residue_number"])
    elif len(dfs_out) == 1:
        pert_df = dfs_out[0]
    else:
        pert_df = dfs_out[0]
        for nxt in dfs_out[1:]:
            pert_df = pert_df.merge(
                nxt,
                on=["site_key", "substrate_accession", "residue_type", "residue_number"],
                how="outer",
            )
    return pert_df, meta_pl


def evaluate_benchmarkin_perturbation_auroc(
    pert_df: pd.DataFrame,
    meta_pl: pl.DataFrame,
    site_to_scores: dict[str, np.ndarray],
    kinase_accessions: list[str],
    fc_threshold: float = 0.5,
    min_regulated_sites: int = 5,
) -> pl.DataFrame:
    """
    Evaluate whether a predictor (`AFK` or `Johnson 2023`) assigns higher scores to
    the pharmacologically perturbed kinase on experimentally regulated sites
    (`sign * log2FC >= fc_threshold`) vs unregulated background sites in each perturbation.
    """
    k_to_idx = {k: i for i, k in enumerate(kinase_accessions)}
    rows: list[dict[str, Any]] = []
    valid_site_keys = set(site_to_scores.keys())
    sub_df = pert_df[pert_df["site_key"].isin(valid_site_keys)]

    for rec in meta_pl.iter_rows(named=True):
        pcol = rec["perturbation_id"]
        k_acc = rec["target_kinase_accession"]
        sign = float(rec["sign"])
        if pcol not in sub_df.columns or k_acc not in k_to_idx:
            continue
        k_idx = k_to_idx[k_acc]
        vals = pd.to_numeric(sub_df[pcol], errors="coerce").to_numpy(dtype=np.float64)
        skeys = sub_df["site_key"].to_numpy()
        fin = np.isfinite(vals)
        if np.sum(fin) < min_regulated_sites * 2:
            continue
        signed_fc = sign * vals[fin]
        y_reg = (signed_fc >= fc_threshold).astype(np.int32)
        if int(y_reg.sum()) < min_regulated_sites or int((1 - y_reg).sum()) < min_regulated_sites:
            continue
        k_scores = np.array([site_to_scores[sk][k_idx] for sk in skeys[fin]], dtype=np.float64)
        rows.append(
            {
                "perturbation_id": pcol,
                "dataset": rec["dataset"],
                "target_kinase_name": rec["target_kinase_name"],
                "target_kinase_accession": k_acc,
                "n_sites_eval": int(len(y_reg)),
                "n_regulated": int(y_reg.sum()),
                "auroc": float(roc_auc_score(y_reg, k_scores)),
                "auprc": float(average_precision_score(y_reg, k_scores)),
            }
        )
    return pl.DataFrame(
        rows,
        schema={
            "perturbation_id": pl.Utf8,
            "dataset": pl.Utf8,
            "target_kinase_name": pl.Utf8,
            "target_kinase_accession": pl.Utf8,
            "n_sites_eval": pl.Int32,
            "n_regulated": pl.Int32,
            "auroc": pl.Float64,
            "auprc": pl.Float64,
        },
    )


def evaluate_signor4_post_may2023_stratum4a(
    signor4_df: pl.DataFrame,
    scores: np.ndarray,
    site_keys: Sequence[tuple[str, int, str]],
    kinase_accessions: Sequence[str],
    cutoff_ym: str = "2023-05",
) -> dict[str, Any]:
    """
    Stratum 4a temporal micro-check: filter `SIGNOR 4.0` human S/T pairs strictly after
    `cutoff_ym` (post-May 2023, AFK training cutoff), evaluate Top-1 / Top-5 / Top-10 hit
    rates with exact Clopper-Pearson 95% CIs (flagged as low-power temporal micro-audit).
    """
    date_col = None
    for cand in ("publication_date", "curated_date", "date", "pmid_date"):
        if cand in signor4_df.columns:
            date_col = cand
            break

    s_to_row = {k: i for i, k in enumerate(site_keys)}
    k_to_col = {k: j for j, k in enumerate(kinase_accessions)}

    matched_rows: list[tuple[int, int]] = []
    for r in signor4_df.iter_rows(named=True):
        if date_col is not None:
            dval = str(r.get(date_col) or "").strip()
            if not dval or dval[:7] <= cutoff_ym:
                continue
        else:
            # Fallback: if SIGNOR TSV carries PMIDs only, filter high PMIDs (>= 37200000 ~ post-May 2023)
            pmid_raw = str(r.get("pmid") or "").strip()
            try:
                if int(pmid_raw) < 37200000:
                    continue
            except ValueError:
                continue
        sa = r.get("substrate_accession")
        ka = r.get("kinase_accession")
        rn = r.get("residue_number")
        rt = str(r.get("residue_type") or "").upper()
        if sa is None or ka is None or rn is None or rt not in ("S", "T"):
            continue
        ri = s_to_row.get((str(sa), int(rn), rt))
        cj = k_to_col.get(str(ka))
        if ri is not None and cj is not None:
            matched_rows.append((ri, cj))

    matched_rows = sorted(set(matched_rows))
    n_pairs = len(matched_rows)
    if n_pairs == 0:
        return {
            "n_post_may2023_pairs_in_cohort": 0,
            "top1_hits": 0,
            "top5_hits": 0,
            "top10_hits": 0,
            "top1_ci95": [np.nan, np.nan],
            "top5_ci95": [np.nan, np.nan],
            "top10_ci95": [np.nan, np.nan],
            "is_low_power_micro_audit": True,
        }

    t1 = t5 = t10 = 0
    for ri, cj in matched_rows:
        ranks = stats.rankdata(-scores[ri], method="average")
        rk = float(ranks[cj])
        if rk <= 1.0:
            t1 += 1
        if rk <= 5.0:
            t5 += 1
        if rk <= 10.0:
            t10 += 1

    return {
        "n_post_may2023_pairs_in_cohort": n_pairs,
        "top1_hits": t1,
        "top1_rate": float(t1 / n_pairs),
        "top1_ci95": list(clopper_pearson_ci(t1, n_pairs)),
        "top5_hits": t5,
        "top5_rate": float(t5 / n_pairs),
        "top5_ci95": list(clopper_pearson_ci(t5, n_pairs)),
        "top10_hits": t10,
        "top10_rate": float(t10 / n_pairs),
        "top10_ci95": list(clopper_pearson_ci(t10, n_pairs)),
        "is_low_power_micro_audit": True,
    }
