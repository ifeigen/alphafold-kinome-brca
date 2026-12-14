#!/usr/bin/env python3
"""
Portable, deterministic Stage 4 data curator & SHA-256 manifest builder
for `alphafold-kinome-brca`.

Supports:
  - `--profile local` (default): fetches all lightweight/medium open sources
    plus a 100-row AFK smoke slice; defers full 1.5 GB AFK FTP to Qualia Max.
  - `--full-afk`: also fetches the full 1.5 GB `afk_phosphosite_kinase_prediction_score.csv`.
  - `--depmap`: fetches the 6 DOI-pinned DepMap 24Q4 Public Figshare+ CSVs
    (verifying upstream MD5 + SHA-256; never bypasses WAF/JS challenges).
  - `--stream-depmap-breast`: streams `CRISPRGeneEffect.csv` (428.7 MB) and
    `OmicsExpressionProteinCodingGenesTPMLogp1.csv` (506.6 MB) row-by-row
    (< 50 MB RAM) into compact breast-only Parquet files in
    `data/processed/depmap_24q4_breast/` for headless Qualia Max portability.
  - `--verify-only`: verifies SHA-256 hashes against `data/dataset_manifest.json`.
"""

from __future__ import annotations

import argparse
import csv
import datetime as dt
import hashlib
import json
import os
import subprocess
import sys
import urllib.parse
from pathlib import Path
from typing import Any

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = REPO_ROOT / "data" / "raw"
PROCESSED_DIR = REPO_ROOT / "data" / "processed"
MANIFEST_PATH = REPO_ROOT / "data" / "dataset_manifest.json"

DEPMAP_24Q4_DOI = "10.25452/figshare.plus.27993248"
DEPMAP_24Q4_FILES: list[dict[str, Any]] = [
    {
        "id": "depmap_24q4_model",
        "filename": "Model.csv",
        "url": "https://ndownloader.figshare.com/files/51065297",
        "expected_bytes": 645696,
        "expected_md5": "675210d17675f3517b0ce39a3c274f16",
    },
    {
        "id": "depmap_24q4_model_condition",
        "filename": "ModelCondition.csv",
        "url": "https://ndownloader.figshare.com/files/51065300",
        "expected_bytes": 219100,
        "expected_md5": "1f6033eb5b7a843b20cebe5ab63d3feb",
    },
    {
        "id": "depmap_24q4_inferred_growth_rate",
        "filename": "CRISPRInferredModelGrowthRate.csv",
        "url": "https://ndownloader.figshare.com/files/51065027",
        "expected_bytes": 41408,
        "expected_md5": "0a3ff506d991f3f5f9a308b18c39bf5c",
    },
    {
        "id": "depmap_24q4_screen_map",
        "filename": "CRISPRScreenMap.csv",
        "url": "https://ndownloader.figshare.com/files/51065159",
        "expected_bytes": 36443,
        "expected_md5": "dda4409d030d486e8a66915990731a62",
    },
    {
        "id": "depmap_24q4_crispr_gene_effect",
        "filename": "CRISPRGeneEffect.csv",
        "url": "https://ndownloader.figshare.com/files/51064667",
        "expected_bytes": 428678699,
        "expected_md5": "6edf7ade09b9b34199210b559d4745d3",
    },
    {
        "id": "depmap_24q4_omics_expression",
        "filename": "OmicsExpressionProteinCodingGenesTPMLogp1.csv",
        "url": "https://ndownloader.figshare.com/files/51065489",
        "expected_bytes": 506628654,
        "expected_md5": "71794802b750ce77c422dad0720a40af",
    },
]

STATIC_SOURCES: list[dict[str, Any]] = [
    {
        "id": "afk_readme",
        "category": "alphafold_kinome",
        "url": "https://ftp.ebi.ac.uk/pub/databases/alphafold/annotations/AlphaFold_Kinome/README.md",
        "rel_path": "afk/README.md",
        "release_tag": "AFK_v1_2026-12-10",
        "license": "CC BY-NC 4.0",
        "expect_non_html": True,
    },
    {
        "id": "afk_license",
        "category": "alphafold_kinome",
        "url": "https://ftp.ebi.ac.uk/pub/databases/alphafold/annotations/AlphaFold_Kinome/LICENSE.md",
        "rel_path": "afk/LICENSE.md",
        "release_tag": "AFK_v1_2026-12-10",
        "license": "CC BY-NC 4.0",
        "expect_non_html": True,
    },
    {
        "id": "afk_human_kinase_metadata",
        "category": "alphafold_kinome",
        "url": "https://ftp.ebi.ac.uk/pub/databases/alphafold/annotations/AlphaFold_Kinome/human/afk_predicted_kinase_metadata.csv",
        "rel_path": "afk/afk_predicted_kinase_metadata.csv",
        "release_tag": "AFK_v1_2026-12-10",
        "license": "CC BY-NC 4.0",
        "expect_non_html": True,
    },
    {
        "id": "cptac_brca_cbioportal_tarball",
        "category": "cptac_brca",
        "url": "https://datahub.assets.cbioportal.org/brca_cptac_2020.tar.gz",
        "rel_path": "cptac_brca/brca_cptac_2020.tar.gz",
        "release_tag": "Krug_Cell_2020_cBioPortal",
        "license": "CPTAC Public / Open Academic",
        "expect_non_html": True,
    },
    {
        "id": "omnipath_enzsub_human",
        "category": "ground_truth",
        "url": "https://omnipathdb.org/enzsub?organisms=9606&fields=sources,references,curation_effort",
        "rel_path": "ground_truth/omnipath_enzsub_human.tsv",
        "release_tag": "OmniPath_live_2026-12-13",
        "license": "Mixed (per-source; PSP non-redistribution respected)",
        "expect_non_html": True,
    },
    {
        "id": "signor4_human_tsv",
        "category": "ground_truth",
        "url": "https://signor.uniroma2.it/download_entity.php?organism=9606&format=tsv",
        "rel_path": "ground_truth/signor4_human.tsv",
        "release_tag": "SIGNOR_4.0",
        "license": "CC BY-SA 4.0",
        "expect_non_html": True,
    },
    {
        "id": "phosphosignor_v1_all_tsv",
        "category": "ground_truth",
        "url": "https://signor.uniroma2.it/PhosphoSIGNOR/apis/v1/index.php?role=all&format=tsv&header=yes",
        "rel_path": "ground_truth/phosphosignor_v1_all.tsv",
        "release_tag": "PhosphoSIGNOR_v1_live_2026-12-13",
        "license": "CC BY-SA 4.0",
        "expect_non_html": True,
    },
    {
        "id": "gps6_pmc10320111_supp_zip",
        "category": "leakage_control",
        "url": "https://www.ebi.ac.uk/europepmc/webservices/rest/PMC10320111/supplementaryFiles",
        "rel_path": "leakage_control/gps6_pmc10320111_supp.zip",
        "release_tag": "GPS_6.0_NAR_2023_PMC10320111",
        "license": "Open Journal Supplementary Data",
        "expect_non_html": True,
    },
    {
        "id": "sugiyama2019_moesm3_xlsx",
        "category": "leakage_control",
        "url": "https://static-content.springer.com/esm/art%3A10.1038%2Fs41598-019-46385-4/MediaObjects/41598_2019_46385_MOESM3_ESM.xlsx",
        "rel_path": "leakage_control/sugiyama2019_MOESM3_ESM.xlsx",
        "release_tag": "Sugiyama_SciRep_2019",
        "license": "CC BY 4.0",
        "expect_non_html": True,
    },
    {
        "id": "benchmarkin_hernandez_rda",
        "category": "perturbation_benchmark",
        "url": "https://raw.githubusercontent.com/saezlab/benchmarKIN/main/data/hernandezData.rda",
        "rel_path": "benchmarkin/hernandezData.rda",
        "release_tag": "benchmarKIN_NatCommun_2025",
        "license": "Open GitHub (saezlab/benchmarKIN)",
        "expect_non_html": True,
    },
    {
        "id": "benchmarkin_hernandez_meta_rda",
        "category": "perturbation_benchmark",
        "url": "https://raw.githubusercontent.com/saezlab/benchmarKIN/main/data/hernandezMeta.rda",
        "rel_path": "benchmarkin/hernandezMeta.rda",
        "release_tag": "benchmarKIN_NatCommun_2025",
        "license": "Open GitHub (saezlab/benchmarKIN)",
        "expect_non_html": True,
    },
    {
        "id": "benchmarkin_hijazi_rda",
        "category": "perturbation_benchmark",
        "url": "https://raw.githubusercontent.com/saezlab/benchmarKIN/main/data/hijaziData.rda",
        "rel_path": "benchmarkin/hijaziData.rda",
        "release_tag": "benchmarKIN_NatCommun_2025",
        "license": "Open GitHub (saezlab/benchmarKIN)",
        "expect_non_html": True,
    },
    {
        "id": "benchmarkin_hijazi_meta_rda",
        "category": "perturbation_benchmark",
        "url": "https://raw.githubusercontent.com/saezlab/benchmarKIN/main/data/hijaziMeta.rda",
        "rel_path": "benchmarkin/hijaziMeta.rda",
        "release_tag": "benchmarKIN_NatCommun_2025",
        "license": "Open GitHub (saezlab/benchmarKIN)",
        "expect_non_html": True,
    },
    {
        "id": "benchmarkin_cptac_rda",
        "category": "perturbation_benchmark",
        "url": "https://raw.githubusercontent.com/saezlab/benchmarKIN/main/data/cptacData.rda",
        "rel_path": "benchmarkin/cptacData.rda",
        "release_tag": "benchmarKIN_NatCommun_2025",
        "license": "Open GitHub (saezlab/benchmarKIN)",
        "expect_non_html": True,
    },
    {
        "id": "johnson2023_moesm3_table_s1_xlsx",
        "category": "motif_baseline",
        "url": "https://static-content.springer.com/esm/art%3A10.1038%2Fs41586-022-05575-3/MediaObjects/41586_2022_5575_MOESM3_ESM.xlsx",
        "rel_path": "johnson2023/41586_2022_5575_MOESM3_ESM.xlsx",
        "release_tag": "Johnson_Nature_2023",
        "license": "Open Journal Supplementary Data",
        "expect_non_html": True,
    },
    {
        "id": "johnson2023_moesm4_pssm_xlsx",
        "category": "motif_baseline",
        "url": "https://static-content.springer.com/esm/art%3A10.1038%2Fs41586-022-05575-3/MediaObjects/41586_2022_5575_MOESM4_ESM.xlsx",
        "rel_path": "johnson2023/41586_2022_5575_MOESM4_ESM.xlsx",
        "release_tag": "Johnson_Nature_2023",
        "license": "Open Journal Supplementary Data",
        "expect_non_html": True,
    },
    {
        "id": "uniprot_human_reviewed_isoforms_fasta_gz",
        "category": "sequences",
        "url": "https://rest.uniprot.org/uniprotkb/stream?query=organism_id:9606+AND+reviewed:true&format=fasta&includeIsoform=true&compressed=true",
        "rel_path": "uniprot/uniprot_human_reviewed_isoforms.fasta.gz",
        "release_tag": "UniProtKB_SwissProt_human_isoforms",
        "license": "CC BY 4.0",
        "expect_non_html": True,
    },
    {
        "id": "broad_repurposing_drugs_20200324",
        "category": "druggability",
        "url": "https://s3.amazonaws.com/data.clue.io/repurposing/downloads/repurposing_drugs_20200324.txt",
        "rel_path": "broad_hub/repurposing_drugs_20200324.txt",
        "release_tag": "Broad_Repurposing_Hub_20200324",
        "license": "Broad Open Academic",
        "expect_non_html": True,
    },
    {
        "id": "broad_repurposing_samples_20200324",
        "category": "druggability",
        "url": "https://s3.amazonaws.com/data.clue.io/repurposing/downloads/repurposing_samples_20200324.txt",
        "rel_path": "broad_hub/repurposing_samples_20200324.txt",
        "release_tag": "Broad_Repurposing_Hub_20200324",
        "license": "Broad Open Academic",
        "expect_non_html": True,
    },
]

AFK_FULL_URL = (
    "https://ftp.ebi.ac.uk/pub/databases/alphafold/annotations/"
    "AlphaFold_Kinome/human/afk_phosphosite_kinase_prediction_score.csv"
)


def sha256_and_md5(path: Path) -> tuple[str, str]:
    h256 = hashlib.sha256()
    hmd5 = hashlib.md5()
    with path.open("rb") as f:
        while chunk := f.read(1 << 20):
            h256.update(chunk)
            hmd5.update(chunk)
    return h256.hexdigest(), hmd5.hexdigest()


def is_html_stub(path: Path) -> bool:
    with path.open("rb") as f:
        head = f.read(512).lstrip().lower()
    return head.startswith(b"<!doctype html") or head.startswith(b"<html")


def curl_download(url: str, dest: Path, max_time: int = 600, byte_range: str | None = None) -> tuple[bool, str]:
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    cmd = [
        "curl",
        "-4",
        "-sSL",
        "--retry",
        "3",
        "--retry-delay",
        "2",
        "--max-time",
        str(max_time),
        "-w",
        "%{http_code}",
        "-o",
        str(tmp),
    ]
    if byte_range:
        cmd += ["-r", byte_range]
    cmd.append(url)
    proc = subprocess.run(cmd, capture_output=True, text=True)
    http_code = proc.stdout.strip()
    if proc.returncode != 0 or http_code not in ("200", "206"):
        if tmp.exists():
            tmp.unlink()
        return False, f"HTTP {http_code} (rc={proc.returncode}, err={proc.stderr.strip()[:200]})"
    if tmp.stat().st_size == 0:
        tmp.unlink()
        return False, "Empty 0-byte response"
    if is_html_stub(tmp):
        tmp.unlink()
        return False, f"HTML/WAF/Sign-in challenge stub detected (HTTP {http_code})"
    os.replace(tmp, dest)
    return True, f"HTTP {http_code}"


def fetch_pdc000121_files() -> list[dict[str, Any]]:
    """Query NCI PDC GraphQL for PDC000121 signed URLs and fetch phosphosite + sample tables."""
    query = json.dumps(
        {
            "query": (
                '{ filesPerStudy(pdc_study_id: "PDC000121", data_category: "Protein Assembly", acceptDUA: true) '
                "{ file_id file_name file_size file_format signedUrl { url } } }"
            )
        }
    )
    proc = subprocess.run(
        [
            "curl",
            "-4",
            "-sSL",
            "--max-time",
            "30",
            "-X",
            "POST",
            "-H",
            "Content-Type: application/json",
            "-d",
            query,
            "https://pdc.cancer.gov/graphql",
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    files = json.loads(proc.stdout).get("data", {}).get("filesPerStudy", [])
    want = {
        "CPTAC2_Breast_Prospective_Collection_BI_Phosphoproteome.phosphosite.tmt10.tsv": "pdc000121_phosphosite_tmt10_tsv",
        "CPTAC2_Breast_Prospective_Collection_BI_Phosphoproteome.sample.txt": "pdc000121_sample_txt",
    }
    records: list[dict[str, Any]] = []
    for f in files:
        fname = f.get("file_name")
        if fname not in want:
            continue
        dest = RAW_DIR / "cptac_brca" / fname
        signed_url = (f.get("signedUrl") or {}).get("url")
        if not dest.exists():
            ok, msg = curl_download(signed_url, dest, max_time=300)
            if not ok:
                raise RuntimeError(f"Failed PDC000121 {fname}: {msg}")
        s256, smd5 = sha256_and_md5(dest)
        records.append(
            {
                "id": want[fname],
                "category": "cptac_brca",
                "source_url": f"https://pdc.cancer.gov/graphql (PDC000121 file_id={f['file_id']})",
                "local_path": str(dest.relative_to(REPO_ROOT)),
                "release_tag": "PDC000121_Krug_2020",
                "license": "NCI PDC Open Access (DUA accepted)",
                "fetched_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
                "size_bytes": dest.stat().st_size,
                "sha256": s256,
                "md5": smd5,
                "status": "verified",
            }
        )
    return records


def fetch_afk_smoke_slice(n_rows: int = 100) -> dict[str, Any]:
    """Stream the header + first `n_rows` complete rows of AFK human CSV (~900 KB) for local smoke tests."""
    dest = RAW_DIR / "afk" / f"afk_phosphosite_kinase_prediction_score_smoke{n_rows}.csv"
    dest.parent.mkdir(parents=True, exist_ok=True)
    if not dest.exists():
        # Each AFK row is ~7.5 KB; 1.2 MB range guarantees >120 complete rows
        tmp = dest.with_suffix(".csv.part")
        ok, msg = curl_download(AFK_FULL_URL, tmp, max_time=120, byte_range="0-1200000")
        if not ok:
            raise RuntimeError(f"Failed AFK smoke range download: {msg}")
        lines = tmp.read_text(encoding="utf-8", errors="replace").splitlines()
        # Keep header + exact n_rows complete lines (excluding last potentially truncated line)
        complete = lines[:-1]
        if len(complete) < n_rows + 1:
            raise RuntimeError(f"AFK smoke slice yielded only {len(complete)-1} complete rows")
        dest.write_text("\n".join(complete[: n_rows + 1]) + "\n", encoding="utf-8")
        tmp.unlink()
    s256, smd5 = sha256_and_md5(dest)
    return {
        "id": f"afk_human_scores_smoke{n_rows}",
        "category": "alphafold_kinome",
        "source_url": AFK_FULL_URL,
        "local_path": str(dest.relative_to(REPO_ROOT)),
        "release_tag": "AFK_v1_2026-12-10_smoke_slice",
        "license": "CC BY-NC 4.0",
        "fetched_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "size_bytes": dest.stat().st_size,
        "sha256": s256,
        "md5": smd5,
        "row_count": n_rows,
        "status": "verified",
    }


def fetch_depmap_24q4(include_large: bool = True) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Attempt clean non-bypass download of the 6 DOI-pinned DepMap 24Q4 CSVs."""
    records: list[dict[str, Any]] = []
    blocked: list[dict[str, Any]] = []
    out_dir = RAW_DIR / "depmap_24q4"
    out_dir.mkdir(parents=True, exist_ok=True)
    for item in DEPMAP_24Q4_FILES:
        dest = out_dir / item["filename"]
        is_large = item["expected_bytes"] > 50_000_000
        if not dest.exists():
            if is_large and not include_large:
                records.append(
                    {
                        "id": item["id"],
                        "category": "depmap_24q4",
                        "source_url": item["url"],
                        "doi": DEPMAP_24Q4_DOI,
                        "local_path": str(dest.relative_to(REPO_ROOT)),
                        "expected_bytes": item["expected_bytes"],
                        "expected_md5": item["expected_md5"],
                        "license": "CC BY 4.0",
                        "status": "pending_large_download",
                        "note": "Download via browser or `scripts/fetch_data.py --depmap --stream-depmap-breast` (max_time=3600s).",
                    }
                )
                continue
            ok, msg = curl_download(item["url"], dest, max_time=3600 if is_large else 600)
            if not ok:
                blocked.append({**item, "target_path": str(dest), "error": msg})
                records.append(
                    {
                        "id": item["id"],
                        "category": "depmap_24q4",
                        "source_url": item["url"],
                        "doi": DEPMAP_24Q4_DOI,
                        "local_path": str(dest.relative_to(REPO_ROOT)),
                        "expected_bytes": item["expected_bytes"],
                        "expected_md5": item["expected_md5"],
                        "license": "CC BY 4.0",
                        "status": "manual_browser_required",
                        "note": msg,
                    }
                )
                continue
        s256, smd5 = sha256_and_md5(dest)
        md5_ok = smd5 == item["expected_md5"]
        if not md5_ok:
            raise RuntimeError(
                f"MD5 mismatch for {dest}: got {smd5}, expected {item['expected_md5']}"
            )
        records.append(
            {
                "id": item["id"],
                "category": "depmap_24q4",
                "source_url": item["url"],
                "doi": DEPMAP_24Q4_DOI,
                "local_path": str(dest.relative_to(REPO_ROOT)),
                "release_tag": "DepMap_24Q4_Public",
                "license": "CC BY 4.0",
                "fetched_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
                "size_bytes": dest.stat().st_size,
                "sha256": s256,
                "md5": smd5,
                "expected_md5": item["expected_md5"],
                "md5_verified": md5_ok,
                "status": "verified",
            }
        )
    return records, blocked


def stream_depmap_breast_subset() -> list[dict[str, Any]]:
    """
    Stream-filter DepMap 24Q4 large matrices row-by-row (< 50 MB RAM) to breast models only,
    writing directly to the canonical paths consumed by `src/run_pipeline.py` and `tests/test_q3a.py`
    (Gate V2 HB-6 path unification).
    """
    raw_dir = RAW_DIR / "depmap_24q4"
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    model_path = raw_dir / "Model.csv"
    if not model_path.exists():
        raise FileNotFoundError(f"Missing {model_path}; download DepMap 24Q4 first.")

    model_df = pd.read_csv(model_path, low_memory=False)
    brca_df = model_df[model_df["OncotreeLineage"] == "Breast"].copy()
    brca_ids = set(brca_df["ModelID"].astype(str))
    records: list[dict[str, Any]] = []

    def save_parquet(df: pd.DataFrame, dst_path: Path, rec_id: str) -> None:
        dst_path.parent.mkdir(parents=True, exist_ok=True)
        df.to_parquet(dst_path, index=False, compression="zstd")
        s256, smd5 = sha256_and_md5(dst_path)
        records.append(
            {
                "id": rec_id,
                "category": "depmap_24q4_breast_processed",
                "source_url": f"Derived from DepMap 24Q4 ({DEPMAP_24Q4_DOI})",
                "local_path": str(dst_path.relative_to(REPO_ROOT)),
                "release_tag": "DepMap_24Q4_Public_Breast_Only",
                "license": "CC BY 4.0",
                "fetched_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
                "size_bytes": dst_path.stat().st_size,
                "sha256": s256,
                "md5": smd5,
                "row_count": len(df),
                "col_count": len(df.columns),
                "status": "verified",
            }
        )

    # Row-by-row stream filter for the 2 large matrices (>400 MB each) into unified canonical paths
    for src_name, dst_name, rec_id in [
        ("CRISPRGeneEffect.csv", "depmap24q4_breast_chronos.parquet", "depmap_breast_crispr_gene_effect"),
        (
            "OmicsExpressionProteinCodingGenesTPMLogp1.csv",
            "depmap24q4_breast_expression_tpm_logp1.parquet",
            "depmap_breast_omics_expression",
        ),
    ]:
        src = raw_dir / src_name
        if not src.exists():
            continue
        matched_rows: list[list[str]] = []
        with src.open("r", encoding="utf-8", newline="") as f:
            reader = csv.reader(f)
            header = next(reader)
            header[0] = "ModelID"
            for row in reader:
                if row and row[0] in brca_ids:
                    matched_rows.append(row)
        df = pd.DataFrame(matched_rows, columns=header)
        for col in header[1:]:
            df[col] = pd.to_numeric(df[col], errors="coerce").astype("float32")
        save_parquet(df, PROCESSED_DIR / dst_name, rec_id)

    return records


def verify_manifest() -> int:
    if not MANIFEST_PATH.exists():
        print(f"Manifest not found: {MANIFEST_PATH}", file=sys.stderr)
        return 1
    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    failures = 0
    for rec in manifest.get("artifacts", []):
        if rec.get("status") not in ("verified", "verified_local"):
            print(f"[SKIP:{rec.get('status')}] {rec['id']}")
            continue
        p = REPO_ROOT / rec["local_path"]
        if not p.exists():
            print(f"[MISSING] {rec['id']}: {p}")
            failures += 1
            continue
        s256, _ = sha256_and_md5(p)
        if s256 != rec["sha256"]:
            print(f"[SHA256 MISMATCH] {rec['id']}: got {s256}, expected {rec['sha256']}")
            failures += 1
        else:
            print(f"[OK] {rec['id']} ({p.stat().st_size:,} B)")
    return 1 if failures else 0


def main() -> int:
    parser = argparse.ArgumentParser(description="Stage 4 primary data curator & SHA-256 manifest builder")
    parser.add_argument("--profile", choices=["local", "qualia"], default="local")
    parser.add_argument("--full-afk", action="store_true", help="Fetch full 1.5 GB AFK human CSV")
    parser.add_argument("--depmap", action="store_true", help="Fetch all 6 DOI-pinned DepMap 24Q4 CSVs (incl. 2 large matrices)")
    parser.add_argument("--depmap-meta", action="store_true", help="Fetch/pin the 4 small DepMap 24Q4 metadata CSVs and verify any already-downloaded large CSVs")
    parser.add_argument("--stream-depmap-breast", action="store_true", help="Stream-filter DepMap breast Parquet subset")
    parser.add_argument("--verify-only", action="store_true", help="Verify SHA-256 hashes in dataset_manifest.json")
    args = parser.parse_args()

    if args.verify_only:
        return verify_manifest()

    RAW_DIR.mkdir(parents=True, exist_ok=True)
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    artifacts: list[dict[str, Any]] = []

    # 1. Static open primary sources
    for src in STATIC_SOURCES:
        dest = RAW_DIR / src["rel_path"]
        print(f"Fetching {src['id']} -> {dest.relative_to(REPO_ROOT)} ...", flush=True)
        if not dest.exists():
            ok, msg = curl_download(src["url"], dest, max_time=600)
            if not ok:
                raise RuntimeError(f"Failed {src['id']}: {msg}")
        s256, smd5 = sha256_and_md5(dest)
        artifacts.append(
            {
                "id": src["id"],
                "category": src["category"],
                "source_url": src["url"],
                "local_path": str(dest.relative_to(REPO_ROOT)),
                "release_tag": src["release_tag"],
                "license": src["license"],
                "fetched_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
                "size_bytes": dest.stat().st_size,
                "sha256": s256,
                "md5": smd5,
                "status": "verified",
            }
        )

    # 2. NCI PDC PDC000121 phosphosite + sample tables
    print("Fetching NCI PDC PDC000121 phosphosite + sample tables ...", flush=True)
    artifacts.extend(fetch_pdc000121_files())

    # 3. AFK smoke slice + optional full 1.5 GB CSV
    print("Fetching AFK 100-row smoke slice ...", flush=True)
    artifacts.append(fetch_afk_smoke_slice(100))
    if args.full_afk or args.profile == "qualia":
        dest = RAW_DIR / "afk" / "afk_phosphosite_kinase_prediction_score.csv"
        print(f"Fetching FULL 1.5 GB AFK human CSV -> {dest.relative_to(REPO_ROOT)} ...", flush=True)
        if not dest.exists():
            ok, msg = curl_download(AFK_FULL_URL, dest, max_time=3600)
            if not ok:
                raise RuntimeError(f"Failed full AFK CSV: {msg}")
        s256, smd5 = sha256_and_md5(dest)
        artifacts.append(
            {
                "id": "afk_human_scores_full",
                "category": "alphafold_kinome",
                "source_url": AFK_FULL_URL,
                "local_path": str(dest.relative_to(REPO_ROOT)),
                "release_tag": "AFK_v1_2026-12-10",
                "license": "CC BY-NC 4.0",
                "fetched_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
                "size_bytes": dest.stat().st_size,
                "sha256": s256,
                "md5": smd5,
                "status": "verified",
            }
        )
    else:
        artifacts.append(
            {
                "id": "afk_human_scores_full",
                "category": "alphafold_kinome",
                "source_url": AFK_FULL_URL,
                "local_path": "data/raw/afk/afk_phosphosite_kinase_prediction_score.csv",
                "release_tag": "AFK_v1_2026-12-10",
                "license": "CC BY-NC 4.0",
                "expected_bytes": 1610612736,
                "status": "deferred_qualia_max",
                "note": "Run `scripts/fetch_data.py --profile qualia --full-afk` on Qualia Max datacenter pod.",
            }
        )

    # 4. DepMap 24Q4
    blocked_depmap: list[dict[str, Any]] = []
    if args.depmap or args.depmap_meta:
        print("Verifying/fetching DOI-pinned DepMap 24Q4 CSVs ...", flush=True)
        dm_recs, blocked_depmap = fetch_depmap_24q4(include_large=args.depmap)
        artifacts.extend(dm_recs)

    if args.stream_depmap_breast and not blocked_depmap:
        print("Stream-filtering DepMap 24Q4 breast subset into compact Parquet ...", flush=True)
        artifacts.extend(stream_depmap_breast_subset())

    # Merge into existing manifest by `id` (Gate V2 HB-6: never clobber DepMap entries on `--profile qualia --full-afk`!)
    merged_by_id: dict[str, dict[str, Any]] = {}
    if MANIFEST_PATH.exists():
        old_m = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
        for old_rec in old_m.get("artifacts", []):
            if old_rec.get("id"):
                merged_by_id[old_rec["id"]] = old_rec
    for new_rec in artifacts:
        merged_by_id[new_rec["id"]] = new_rec
    merged_artifacts = list(merged_by_id.values())

    manifest = {
        "project": "alphafold-kinome-brca",
        "generated_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "profile": args.profile,
        "global_seed": 20261213,
        "artifacts": merged_artifacts,
    }
    MANIFEST_PATH.parent.mkdir(parents=True, exist_ok=True)
    MANIFEST_PATH.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {MANIFEST_PATH} with {len(merged_artifacts)} entries.")

    if blocked_depmap:
        print("\n=== MANUAL BROWSER DOWNLOAD REQUIRED (WAF/Challenge — Not Bypassed) ===")
        for b in blocked_depmap:
            print(f"  {b['filename']} ({b['expected_bytes']:,} B, md5={b['expected_md5']})")
            print(f"    URL:    {b['url']}")
            print(f"    Target: {b['target_path']}")
            print(f"    Reason: {b['error']}")
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
