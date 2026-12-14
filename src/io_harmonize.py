"""
Slice 0 — Coordinate, Expression, Motif-Map, Ground-Truth & Leakage Harmonization.

Implements every Gate V1 contract in `plan.md` §§2-4:
  1. UniProt FASTA + MD5 index (`uniprot_human_reviewed_isoforms.fasta.gz`) with
     disk-cached `UniSave`/`UniParc` delta fallback for post-2025_03 sequence drift.
  2. CPTAC-BRCA (`brca_cptac_2020.tar.gz`) + NCI PDC `PDC000121` coordinate
     harmonization: normalizes `ERBB2_PROTEOGENOMIC_STATUS` casing, flags the 7
     multi-plex/multi-channel replicates, isolates `1_1` (`S/T` vs `Y`) sites,
     retains `2_2` double-site peptides for `Q1b(3)` directional priming checks,
     and verifies RefSeq->UniProt canonical/isoform residue parity + AFK MD5.
  3. Linear `FPKM = 2^x` inversion & `NA -> 0.0` restoration (Blocker 1): restores
     zero-FPKM sequenced genes in linear space (`log2(2^x + 1)` with `NA -> 0.0`)
     and harmonizes all 372 AFK kinases via 4 verified HGNC aliases across mRNA
     and global protein tables.
  4. Audited 1-to-1 `data/processed/johnson303_to_uniprot.csv` built from official
     *Johnson et al. (2023)* `Table S1 Data` (`MOESM3_ESM.xlsx`) cross-checked
     against `MOESM4_ESM.xlsx` and `AFK` metadata (Blocker 3 + Gate V1 Note 1).
  5. Curated ground truth (`OmniPath`, `SIGNOR 4.0`, `PhosphoSIGNOR v1` delta) and
     leakage exclusion tables (`GPS 6.0` legacy-alias + `-family` + mouse-ortholog
     expansion; `Sugiyama 2019` 2-row header entry-name -> UniProt mapping).
"""

from __future__ import annotations

import dataclasses
import gzip
import hashlib
import io
import json
import re
import tarfile
import zipfile
from pathlib import Path
from typing import Any

import numpy as np
import openpyxl
import pandas as pd
import polars as pl
import requests

from src import CACHE_DIR, PROCESSED_DIR, RAW_DIR, SEED

# Blocker 1: Exact 4 HGNC previous-symbol aliases verified between AFK (372) & CPTAC-BRCA
AFK_TO_CPTAC_ALIASES: dict[str, str] = {
    "MAP3K20": "ZAK",
    "MAP3K21": "KIAA1804",
    "PRPF4B": "PRP4K",
    "STK26": "MST4",
}

# Blocker 3 + Gate V1 Note 1: Mandatory audited collision & synonym assertions
REQUIRED_JOHNSON_UNIPROT_ASSERTIONS: dict[str, tuple[str, str | None, bool]] = {
    # johnson_matrix_name -> (expected_human_uniprot, expected_afk_name_or_None, expected_in_afk)
    "PDK1": ("O15530", "PDPK1", True),
    "PDHK1": ("Q15118", "PDK1", True),
    "PDHK4": ("Q16654", "PDK4", True),
    "DNAPK": ("P78527", "PRKDC", True),
    "SBK": ("Q52WX2", "SBK1", True),
    "CHAK1": ("Q96QT4", "TRPM7", True),
    "CHAK2": ("Q9BX84", "TRPM6", True),
    "CDKL5": ("O76039", "CDKL5", True),   # Table S1 purified mouse ortholog Q3UTQ8
    "KIS": ("Q8TAS1", "UHMK1", True),     # Table S1 purified rat ortholog Q63285
    "PINK1": ("Q9BXM7", "PINK1", True),   # Table S1 purified P. humanus ortholog E0W1I1
    "FAM20C": ("Q8IXL6", None, False),
}

# Verified recombinant non-human orthologs purified in Johnson et al. (2023) Table S1
# representing human kinome enzymes (mapped to human UniProt 9606 accessions in AFK 372)
JOHNSON_ORTHOLOG_TO_HUMAN_UNIPROT: dict[str, tuple[str, str]] = {
    "Q3UTQ8": ("O76039", "CDKL5_Mus_musculus_ortholog"),
    "Q63285": ("Q8TAS1", "UHMK1_Rattus_norvegicus_ortholog"),
    "E0W1I1": ("Q9BXM7", "PINK1_Pediculus_humanus_ortholog"),
}

# Blocker 4: Explicit GPS 6.0 legacy kinase aliases (human/mouse Table S5) -> UniProt
GPS6_LEGACY_KINASE_ALIASES: dict[str, tuple[str, ...]] = {
    "CDC2": ("P06493",),      # CDK1
    "CDK1": ("P06493",),
    "PKACA": ("P17612",),     # PRKACA
    "PKACB": ("P22694",),     # PRKACB
    "PKACG": ("P22612",),     # PRKACG
    "YPKA": ("P17612",),      # PRKACA
    "ERK1": ("P27361",),      # MAPK3
    "ERK2": ("P28482",),      # MAPK1
    "ERK3": ("Q16659",),      # MAPK6
    "ERK4": ("P31152",),      # MAPK4
    "CK2": ("P68400", "P19784"),  # CSNK2A1, CSNK2A2
    "CK2A1": ("P68400",),     # CSNK2A1
    "CK2A2": ("P19784",),     # CSNK2A2
    "CK1A": ("P48729",),      # CSNK1A1
    "CK1D": ("P48730",),      # CSNK1D
    "CK1E": ("P49674",),      # CSNK1E
    "ATPK1": ("P23443",),     # RPS6KB1 (p70S6K1)
    "P70S6K": ("P23443",),
    "P70S6KB": ("Q9UBS0",),   # RPS6KB2
    "RSK1": ("Q15418",),      # RPS6KA1
    "P38A": ("Q16539",),      # MAPK14
    "P38B": ("Q15759",),      # MAPK11
    "P38D": ("O15264",),      # MAPK13
    "P38G": ("P53778",),      # MAPK12
    "JNK1": ("P45983",),      # MAPK8
    "JNK2": ("P45984",),      # MAPK9
    "JNK3": ("P53779",),      # MAPK10
    "DNAPK": ("P78527",),     # PRKDC
    "DNA-PK": ("P78527",),
    "PDK1": ("O15530",),      # PDPK1 in GPS/PSP convention
    "PDHK1": ("Q15118",),     # PDK1
    "PDHK2": ("Q15119",),     # PDK2
    "PDHK3": ("Q15120",),     # PDK3
    "IKKA": ("O15111",),      # CHUK
    "IKKB": ("O14920",),      # IKBKB
    "IKKE": ("Q14164",),      # IKBKE
    "AMPKA1": ("Q13131",),    # PRKAA1
    "AMPKA2": ("P54646",),    # PRKAA2
    "PKCA": ("P17252",),      # PRKCA
    "PKCB": ("P05771",),      # PRKCB
    "PKCB1": ("P05771",),     # PRKCB isoform I
    "PKCB2": ("P05771",),     # PRKCB isoform II
    "PRKCB ISOFORM BETA-I": ("P05771",),
    "PRKCB ISOFORM BETA-II": ("P05771",),
    "PKCD": ("Q05655",),      # PRKCD
    "PKCE": ("Q02156",),      # PRKCE
    "PKCG": ("P05129",),      # PRKCG
    "PKCH": ("P24723",),      # PRKCH
    "PKCI": ("P41743",),      # PRKCI
    "PKCT": ("Q04759",),      # PRKCQ
    "PKCZ": ("Q05513",),      # PRKCZ
    "PKD3": ("O94806",),      # PRKD3
    "PKG1": ("Q13976",),      # PRKG1
    "PKG1A": ("Q13976",),     # PRKG1 isoform alpha
    "PKG1B": ("Q13976",),     # PRKG1 isoform beta
    "PKG2": ("Q13237",),      # PRKG2
    "CGK2": ("Q13237",),      # PRKG2
    "AURA": ("O14965",),      # AURKA
    "AURB": ("Q96GD4",),      # AURKB
    "AURC": ("Q9UQB9",),      # AURKC
    "CHK1": ("O14757",),      # CHEK1
    "CHK2": ("O96017",),      # CHEK2
    "MEK1": ("Q02750",),      # MAP2K1
    "MEK2": ("P36507",),      # MAP2K2
    "LKB1": ("Q15831",),      # STK11
    "TAK1": ("O43318",),      # MAP3K7
    "ASK1": ("Q99683",),      # MAP3K5
    "LZK": ("O43283",),       # MAP3K13
    "MST1": ("Q13043",),      # STK4
    "MST2": ("Q13188",),      # STK3
    "MST3": ("Q9Y6E0",),      # STK24
    "MST4": ("Q9P289",),      # STK26
    "ZAK": ("Q9NYL2",),       # MAP3K20
    "PRP4": ("Q13523",),      # PRPF4B
    "PRP4K": ("Q13523",),
    "CAMK2A": ("Q9UQM7",),
    "CAMK2B": ("Q13554",),
    "CAMK2D": ("Q13557",),
    "CAMK2G": ("Q13555",),
    "GSK3A": ("P49840",),
    "GSK3B": ("P49841",),
    "MTOR": ("P42345",),
    "FRAP": ("P42345",),
    "FRAP1": ("P42345",),
    "CRAF": ("P04049",),      # RAF1
    "BARK1": ("P25098",),     # GRK2 / ADRBK1
    "BARK2": ("P35626",),     # GRK3 / ADRBK2
    "GPRK4": ("P32298",),     # GRK4
    "GPRK5": ("P34947",),     # GRK5
    "GPRK6": ("P43250",),     # GRK6
    "GPRK7": ("Q8WTQ7",),     # GRK7
    "RHOK": ("Q15835",),      # GRK1
    "BUBR1": ("O60566",),     # BUB1B
    "MPS1": ("P33981",),      # TTK
    "SGK496": ("Q86YV6",),    # MYLK4
    "PEK": ("Q9NZJ5",),       # EIF2AK3
    "MSSK1": ("Q9UPE1",),     # SRPK3
    "ALK1": ("P37023",),      # ACVRL1
    "ACTR2B": ("Q13705",),    # ACVR2B
    "CRK7": ("Q9NYV4",),      # CDK12
    "CHED": ("Q14004",),      # CDK13
    "PFTAIRE1": ("O94921",),  # CDK14
    "PFTAIRE2": ("Q96Q40",),  # CDK15
    "PCTAIRE1": ("Q00536",),  # CDK16
    "PCTAIRE3": ("Q07002",),  # CDK18
    "CCRK": ("Q8IZL9",),      # CDK20
    "CDK11": ("Q9BWU1", "P21127", "Q9UQ88"),  # CDK19 (CycC partner) + CDK11B/A
    "DRAK2": ("O94768",),     # STK17B
    "ALPHAK1": ("Q96QP1",),   # ALPK1
    "LMR2": ("Q8IWU2",),      # LMTK2
    "G11": ("P49842",),       # STK19
    "HH498": ("Q59H18",),     # TNNI3K (W-NEW-6)
}

# W-8: Renamed historical UniProt entry names in Sugiyama 2019 TableS2 -> current canonical UniProt accession
SUGIYAMA_LEGACY_ENTRY_TO_ACC: dict[str, str] = {
    "GRP75_HUMAN": "P38646",  # HSPA9
    "TBB2C_HUMAN": "P68371",  # TUBB4B
    "SPTA2_HUMAN": "Q13813",  # SPTAN1
    "DHSA_HUMAN": "P31040",   # SDHA
    "SUGT1_HUMAN": "Q9Y2Z0",  # SUGT1
    "UAP56_HUMAN": "Q13838",  # DDX39B
    "TBB4_HUMAN": "P04350",   # TUBB4A
    "MST4_HUMAN": "Q9P289",   # STK26
    "PRP4B_HUMAN": "Q13523",  # PRPF4B
    "ICK_HUMAN": "Q9UPZ9",    # CILK1
    "STK6_HUMAN": "O14965",   # AURKA
    "DHSB_HUMAN": "P21912",   # SDHB
    "PAK7_HUMAN": "Q9P286",   # PAK5
    "CALM_HUMAN": "P0DP23",   # CALM1
    "HBXIP_HUMAN": "O43504",  # LAMTOR5
    "LAP2_HUMAN": "P42166",   # TMPO
    "MLL1_HUMAN": "Q03164",   # KMT2A
}

# Blocker 4: Explicit GPS 6.0 `-family` / `-subfamily` -> AFK kinase_family or gene-prefix rules
GPS6_FAMILY_PREFIX_RULES: dict[str, tuple[str, ...]] = {
    "AKT-FAMILY": ("AKT1", "AKT2", "AKT3"),
    "AMPK-FAMILY": ("PRKAA1", "PRKAA2"),
    "CAMK-FAMILY": ("CAMK1", "CAMK1D", "CAMK1G", "CAMK2A", "CAMK2B", "CAMK2D", "CAMK2G", "CAMK4"),
    "CAMK1-FAMILY": ("CAMK1", "CAMK1D", "CAMK1G", "PNCK"),
    "CAMK2-FAMILY": ("CAMK2A", "CAMK2B", "CAMK2D", "CAMK2G"),
    "CAMKK-FAMILY": ("CAMKK1", "CAMKK2"),
    "CDK-FAMILY": ("CDK1", "CDK2", "CDK3", "CDK4", "CDK5", "CDK6", "CDK7", "CDK8", "CDK9", "CDK10", "CDK11A", "CDK11B", "CDK12", "CDK13", "CDK14", "CDK15", "CDK16", "CDK17", "CDK18", "CDK19", "CDK20"),
    "CK1-FAMILY": ("CSNK1A1", "CSNK1A1L", "CSNK1D", "CSNK1E", "CSNK1G1", "CSNK1G2", "CSNK1G3"),
    "CK2-FAMILY": ("CSNK2A1", "CSNK2A2", "CSNK2A3"),
    "DAPK-FAMILY": ("DAPK1", "DAPK2", "DAPK3", "STK17A", "STK17B"),
    "DYRK-FAMILY": ("DYRK1A", "DYRK1B", "DYRK2", "DYRK3", "DYRK4"),
    "ERK-SUBFAMILY": ("MAPK1", "MAPK3"),
    "GRK-SUBFAMILY": ("GRK1", "GRK2", "GRK3", "GRK4", "GRK5", "GRK6", "GRK7"),
    "GSK-FAMILY": ("GSK3A", "GSK3B"),
    "IKK-FAMILY": ("CHUK", "IKBKB", "IKBKE", "TBK1"),
    "JNK-SUBFAMILY": ("MAPK8", "MAPK9", "MAPK10"),
    "MAP2K-FAMILY": ("MAP2K1", "MAP2K2", "MAP2K3", "MAP2K4", "MAP2K5", "MAP2K6", "MAP2K7"),
    "MAP3K-FAMILY": ("MAP3K1", "MAP3K2", "MAP3K3", "MAP3K4", "MAP3K5", "MAP3K6", "MAP3K7", "MAP3K8", "MAP3K9", "MAP3K10", "MAP3K11", "MAP3K12", "MAP3K13", "MAP3K14", "MAP3K15", "MAP3K19", "MAP3K20", "MAP3K21"),
    "MAPK-FAMILY": ("MAPK1", "MAPK3", "MAPK4", "MAPK6", "MAPK7", "MAPK8", "MAPK9", "MAPK10", "MAPK11", "MAPK12", "MAPK13", "MAPK14", "MAPK15"),
    "MARK-SUBFAMILY": ("MARK1", "MARK2", "MARK3", "MARK4"),
    "MNK-SUBFAMILY": ("MKNK1", "MKNK2"),
    "MRCK-SUBFAMILY": ("CDC42BPA", "CDC42BPB", "CDC42BPG"),
    "P38-SUBFAMILY": ("MAPK11", "MAPK12", "MAPK13", "MAPK14"),
    "P70-SUBFAMILY": ("RPS6KB1", "RPS6KB2"),
    "PAK-SUBFAMILY": ("PAK1", "PAK2", "PAK3", "PAK4", "PAK5", "PAK6"),
    "PHK-FAMILY": ("PHKG1", "PHKG2"),
    "PKA-FAMILY": ("PRKACA", "PRKACB", "PRKACG"),
    "PKC-FAMILY": ("PRKCA", "PRKCB", "PRKCD", "PRKCE", "PRKCG", "PRKCH", "PRKCI", "PRKCQ", "PRKCZ"),
    "PKD-FAMILY": ("PRKD1", "PRKD2", "PRKD3"),
    "PKG-FAMILY": ("PRKG1", "PRKG2"),
    "PKN-FAMILY": ("PKN1", "PKN2", "PKN3"),
    "PLK-FAMILY": ("PLK1", "PLK2", "PLK3", "PLK4"),
    "RAF-FAMILY": ("ARAF", "BRAF", "RAF1"),
    "ROCK-SUBFAMILY": ("ROCK1", "ROCK2"),
    "RSK-SUBFAMILY": ("RPS6KA1", "RPS6KA2", "RPS6KA3", "RPS6KA6"),
    "SGK-FAMILY": ("SGK1", "SGK2", "SGK3"),
}

_THREE_TO_ONE_AA: dict[str, str] = {"SER": "S", "THR": "T", "TYR": "Y"}


@dataclasses.dataclass
class UniProtIndex:
    """In-memory index of reviewed human UniProt canonical + isoform sequences."""

    acc_to_seq: dict[str, str]
    acc_to_md5: dict[str, str]
    entry_to_acc: dict[str, str]
    gene_to_accs: dict[str, list[str]]
    acc_to_gene: dict[str, str]

    def verify_residue(self, accession: str, pos_1based: int, expected_aa: str) -> bool:
        seq = self.acc_to_seq.get(accession)
        if seq is None or pos_1based < 1 or pos_1based > len(seq):
            return False
        return seq[pos_1based - 1] == expected_aa.upper()

    def extract_window_10mer(self, accession: str, pos_1based: int) -> str | None:
        """Extract `-5..-1, 0, +1..+4` 10-mer window (padding OOB termini with `_`)."""
        seq = self.acc_to_seq.get(accession)
        if seq is None or pos_1based < 1 or pos_1based > len(seq):
            return None
        idx0 = pos_1based - 1
        chars: list[str] = []
        for offset in range(-5, 5):
            j = idx0 + offset
            chars.append(seq[j] if 0 <= j < len(seq) else "_")
        return "".join(chars)


def load_uniprot_fasta(fasta_gz_path: Path) -> UniProtIndex:
    """Parse `uniprot_human_reviewed_isoforms.fasta.gz` into a fast sequence & MD5 index."""
    acc_to_seq: dict[str, str] = {}
    acc_to_md5: dict[str, str] = {}
    entry_to_acc: dict[str, str] = {}
    gene_to_accs: dict[str, list[str]] = {}
    acc_to_gene: dict[str, str] = {}

    cur_acc: str | None = None
    chunks: list[str] = []

    def _flush() -> None:
        if cur_acc is None:
            return
        seq = "".join(chunks)
        acc_to_seq[cur_acc] = seq
        acc_to_md5[cur_acc] = hashlib.md5(seq.encode("ascii")).hexdigest()

    gn_re = re.compile(r"\bGN=([^\s]+)")
    opener = gzip.open if fasta_gz_path.suffix == ".gz" else Path.open
    with opener(fasta_gz_path, "rt", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            if line.startswith(">"):
                _flush()
                chunks = []
                parts = line[1:].split("|")
                cur_acc = parts[1].strip() if len(parts) >= 3 else line[1:].split()[0]
                entry_name = parts[2].split()[0].strip() if len(parts) >= 3 else ""
                if entry_name and "-" not in cur_acc:
                    entry_to_acc[entry_name.upper()] = cur_acc
                m = gn_re.search(line)
                if m:
                    gene = m.group(1).strip().upper()
                    acc_to_gene[cur_acc] = gene
                    gene_to_accs.setdefault(gene, []).append(cur_acc)
            else:
                chunks.append(line)
        _flush()

    # Keep canonical (no `-N`) first for every gene
    for gene, accs in gene_to_accs.items():
        accs.sort(key=lambda a: (1 if "-" in a else 0, a))

    return UniProtIndex(
        acc_to_seq=acc_to_seq,
        acc_to_md5=acc_to_md5,
        entry_to_acc=entry_to_acc,
        gene_to_accs=gene_to_accs,
        acc_to_gene=acc_to_gene,
    )


def fetch_unisave_md5_fallback(
    accession: str,
    expected_md5: str,
    cache_path: Path = CACHE_DIR / "uniprot_md5_fallback.json",
    allow_network: bool = False,
) -> str | None:
    """
    Disk-cached UniParc/UniSave fallback strictly for post-2025_03 drifted accessions
    whose current FASTA sequence MD5 disagrees with AFK `substrate_sequence_checksum`.
    """
    cache: dict[str, str | None] = {}
    if cache_path.exists():
        cache = json.loads(cache_path.read_text(encoding="utf-8"))
    cache_key = f"{accession}:{expected_md5}"
    if cache_key in cache:
        return cache[cache_key]
    if not allow_network:
        return None

    # Query UniParc by exact checksum (fast, exact MD5 lookup)
    seq_found: str | None = None
    url = f"https://rest.uniprot.org/uniparc/search?query=checksum:{expected_md5}&format=json&size=1"
    try:
        resp = requests.get(url, timeout=20)
        if resp.status_code == 200:
            results = resp.json().get("results", [])
            if results:
                cand = results[0].get("sequence", {}).get("value")
                if cand and hashlib.md5(cand.encode("ascii")).hexdigest() == expected_md5:
                    seq_found = cand
    except requests.RequestException:
        seq_found = None

    cache[cache_key] = seq_found
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    cache_path.write_text(json.dumps(cache, indent=2) + "\n", encoding="utf-8")
    return seq_found


def _read_tar_tsv(tar_path: Path, member_suffix: str, skip_hash_comments: bool = False) -> pd.DataFrame:
    with tarfile.open(tar_path, "r:gz") as tf:
        matches = [m for m in tf.getmembers() if m.name.endswith(member_suffix)]
        if not matches:
            raise FileNotFoundError(f"Member ending with {member_suffix!r} not found in {tar_path}")
        raw_bytes = tf.extractfile(matches[0]).read()
    text = raw_bytes.decode("utf-8", errors="replace")
    if skip_hash_comments:
        lines = [l for l in text.splitlines() if not l.startswith("#")]
        text = "\n".join(lines) + "\n"
    return pd.read_csv(io.StringIO(text), sep="\t", na_values=["NA", "NaN", ""], keep_default_na=True, low_memory=False)


def load_cptac_clinical(tar_path: Path) -> pl.DataFrame:
    """
    Load & harmonize CPTAC-BRCA patient + sample clinical metadata (`n = 122`).

    Enforces:
      - `ESTIMATE_TUMORPURITY` verified non-null (`122/122`).
      - Case-normalized `ERBB2_PROTEOGENOMIC_STATUS` (`negative` / `positive`).
      - Explicit boolean flags for the 7 pipe-delimited multi-plex & multi-channel
        technical replicates (`is_multiplex_replicate`, `is_multichannel_replicate`).
    """
    pat = _read_tar_tsv(tar_path, "data_clinical_patient.txt", skip_hash_comments=True)
    samp = _read_tar_tsv(tar_path, "data_clinical_sample.txt", skip_hash_comments=True)
    merged = samp.merge(pat, on="PATIENT_ID", how="inner", suffixes=("", "_patient"))
    if len(merged) != 122:
        raise AssertionError(f"Expected 122 CPTAC-BRCA tumors, got {len(merged)}")

    merged["ERBB2_PROTEOGENOMIC_STATUS_NORM"] = (
        merged["ERBB2_PROTEOGENOMIC_STATUS"].astype(str).str.strip().str.lower()
    )
    merged["TMT_PLEX_STR"] = merged["TMT_PLEX"].astype(str).str.strip()
    merged["TMT_CHANNEL_STR"] = merged["TMT_CHANNEL"].astype(str).str.strip()
    merged["is_multiplex_replicate"] = merged["TMT_PLEX_STR"].str.contains(r"\|", regex=True)
    merged["is_multichannel_replicate"] = merged["TMT_CHANNEL_STR"].str.contains(r"\|", regex=True)
    merged["ESTIMATE_TUMORPURITY"] = pd.to_numeric(merged["ESTIMATE_TUMORPURITY"], errors="raise")
    merged["ISCHEMIA_TIME_IN_MINUTES"] = pd.to_numeric(merged["ISCHEMIA_TIME_IN_MINUTES"], errors="coerce")

    if merged["ESTIMATE_TUMORPURITY"].isna().any():
        raise AssertionError("Unexpected NA values in ESTIMATE_TUMORPURITY")

    return pl.from_pandas(merged)


def load_cptac_mrna_linear_fpkm(
    tar_path: Path,
    afk_kinases_df: pl.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame, pl.DataFrame]:
    """
    Blocker 1 contract:
      1. `data_mrna_seq_fpkm.txt` stores `log2(FPKM)` with `FPKM = 0` replaced by `NA`.
      2. Invert non-NA values via `FPKM = 2^x`, restore `NA` on sequenced genes to
         `FPKM = 0.0` in linear space, and compute stabilized `log2(FPKM + 1)`.
      3. Harmonize all 372 AFK kinases using the 4 verified HGNC aliases
         (`MAP3K20->ZAK`, `MAP3K21->KIAA1804`, `PRPF4B->PRP4K`, `STK26->MST4`).

    Returns
    -------
    fpkm_linear_df : pd.DataFrame
        Indexed by harmonized gene symbol (`Hugo_Symbol`), columns = 122 sample IDs,
        values in linear FPKM (`>= 0.0`, zero NAs on sequenced genes).
    log2_fpkm_plus1_df : pd.DataFrame
        Same shape, stabilized `log2(FPKM + 1.0)` (`>= 0.0`, `NA -> 0.0`).
    kinase_mapping_audit : pl.DataFrame
        Audit table of all 372 AFK kinases showing exact mRNA column match & expression stats.
    """
    raw = _read_tar_tsv(tar_path, "data_mrna_seq_fpkm.txt")
    # HB-7: Uppercase gene symbols consistently across mRNA, global protein, and phosphosite tables
    raw["Hugo_Symbol"] = raw["Hugo_Symbol"].astype(str).str.strip().str.upper()
    sample_cols = [c for c in raw.columns if c != "Hugo_Symbol"]

    # Collapse any rare duplicate symbols deterministically by median in log2 space before inversion
    log2_df = raw.groupby("Hugo_Symbol", sort=True)[sample_cols].median()
    vals = log2_df.to_numpy(dtype=np.float64)
    linear = np.where(np.isnan(vals), 0.0, np.power(2.0, vals))
    log2_p1 = np.log2(linear + 1.0)

    fpkm_linear_df = pd.DataFrame(linear, index=log2_df.index, columns=sample_cols)
    log2_fpkm_plus1_df = pd.DataFrame(log2_p1, index=log2_df.index, columns=sample_cols)

    # Audit all 372 AFK kinases with 4 explicit HGNC aliases
    audit_rows: list[dict[str, Any]] = []
    avail = set(fpkm_linear_df.index)
    for rec in afk_kinases_df.iter_rows(named=True):
        k_acc = rec["kinase_accession"]
        k_name = rec["kinase_name"]
        mapped_sym: str | None = None
        via_alias = False
        if k_name in avail:
            mapped_sym = k_name
        elif k_name in AFK_TO_CPTAC_ALIASES and AFK_TO_CPTAC_ALIASES[k_name] in avail:
            mapped_sym = AFK_TO_CPTAC_ALIASES[k_name]
            via_alias = True

        if mapped_sym is not None:
            row_lin = fpkm_linear_df.loc[mapped_sym].to_numpy(dtype=np.float64)
            med_fpkm = float(np.median(row_lin))
            med_log2p1 = float(np.median(np.log2(row_lin + 1.0)))
            frac_ge_01 = float(np.mean(row_lin >= 0.1))
            frac_ge_1 = float(np.mean(row_lin >= 1.0))
            frac_ge_5 = float(np.mean(row_lin >= 5.0))
        else:
            med_fpkm = np.nan
            med_log2p1 = np.nan
            frac_ge_01 = 0.0
            frac_ge_1 = 0.0
            frac_ge_5 = 0.0

        audit_rows.append(
            {
                "kinase_accession": k_acc,
                "afk_kinase_name": k_name,
                "cptac_mrna_symbol": mapped_sym,
                "mapped_via_alias": via_alias,
                "present_in_mrna": mapped_sym is not None,
                "median_fpkm_linear": med_fpkm,
                "median_log2_fpkm_plus1": med_log2p1,
                "frac_tumors_fpkm_ge_0_1": frac_ge_01,
                "frac_tumors_fpkm_ge_1_0": frac_ge_1,
                "frac_tumors_fpkm_ge_5_0": frac_ge_5,
            }
        )

    return fpkm_linear_df, log2_fpkm_plus1_df, pl.DataFrame(audit_rows)


def load_cptac_protein_abundance(
    tar_path: Path,
    afk_kinases_df: pl.DataFrame,
) -> tuple[pd.DataFrame, dict[str, list[str]], pl.DataFrame]:
    """
    Load CPTAC-BRCA global protein quantification (`GENE_SYMBOL|NP_...`), preserve the
    `gene -> [RefSeq IDs]` index, and harmonize all 372 AFK kinases via the 4 HGNC aliases.
    """
    raw = _read_tar_tsv(tar_path, "data_protein_quantification.txt")
    ref_parts = raw["Composite.Element.REF"].astype(str).str.split("|", n=1, expand=True)
    # HB-7: Uppercase gene symbols consistently so mixed-case genes (e.g., C10orf88, FAM... ) join cleanly
    gene_series = ref_parts[0].str.strip().str.upper()
    refseq_series = ref_parts[1].str.strip() if ref_parts.shape[1] > 1 else pd.Series("", index=raw.index)
    sample_cols = [c for c in raw.columns if c != "Composite.Element.REF"]

    gene_to_refseqs: dict[str, list[str]] = {}
    for g, r in zip(gene_series, refseq_series):
        if r:
            gene_to_refseqs.setdefault(g, [])
            if r not in gene_to_refseqs[g]:
                gene_to_refseqs[g].append(r)

    prot_df = raw[sample_cols].groupby(gene_series, sort=True).median()
    avail = set(prot_df.index)

    audit_rows: list[dict[str, Any]] = []
    for rec in afk_kinases_df.iter_rows(named=True):
        k_acc = rec["kinase_accession"]
        k_name = rec["kinase_name"]
        mapped_sym: str | None = None
        via_alias = False
        if k_name in avail:
            mapped_sym = k_name
        elif k_name in AFK_TO_CPTAC_ALIASES and AFK_TO_CPTAC_ALIASES[k_name] in avail:
            mapped_sym = AFK_TO_CPTAC_ALIASES[k_name]
            via_alias = True

        if mapped_sym is not None:
            vals = prot_df.loc[mapped_sym].to_numpy(dtype=np.float64)
            det_rate = float(np.mean(~np.isnan(vals)))
            med_val = float(np.nanmedian(vals)) if np.any(~np.isnan(vals)) else np.nan
        else:
            det_rate = 0.0
            med_val = np.nan

        audit_rows.append(
            {
                "kinase_accession": k_acc,
                "afk_kinase_name": k_name,
                "cptac_protein_symbol": mapped_sym,
                "mapped_via_alias": via_alias,
                "present_in_protein": mapped_sym is not None,
                "protein_detection_rate": det_rate,
                "protein_median_log2_ratio": med_val,
            }
        )

    return prot_df, gene_to_refseqs, pl.DataFrame(audit_rows)


def parse_pdc000121_refseq_sites(pdc_phospho_tsv: Path) -> set[tuple[str, str, int]]:
    """
    Parse NCI PDC `PDC000121` `phosphosite.tmt10.tsv` first column (`NP_000005.2:s710`)
    into a set of `(refseq_id, residue_upper, pos_1based)` coordinates.
    """
    sites: set[tuple[str, str, int]] = set()
    site_re = re.compile(r"^(NP_\d+\.\d+):([stySTY])(\d+)$")
    with pdc_phospho_tsv.open("r", encoding="utf-8") as f:
        _header = f.readline()
        for line in f:
            first_col = line.split("\t", 1)[0].strip()
            m = site_re.match(first_col)
            if m:
                sites.add((m.group(1), m.group(2).upper(), int(m.group(3))))
    return sites


def harmonize_cptac_phosphosites(
    tar_path: Path,
    pdc_phospho_tsv: Path,
    uniprot_index: UniProtIndex,
    gene_to_refseqs: dict[str, list[str]],
    afk_checksums: dict[str, str] | None = None,
    allow_unisave_network: bool = False,
) -> tuple[pl.DataFrame, pd.DataFrame, dict[str, Any]]:
    """
    Harmonize CPTAC-BRCA phosphoproteome (`38,751` rows) against `PDC000121` RefSeq
    coordinates and MD5-verified UniProt `2025_03` canonical/isoform sequences.

    Explicitly separates:
      - `1_1` localized single sites (`S/T` primary vs `Y` pY boundary audit),
      - `2_2` localized cis-double-site peptides (retained for `Q1b(3)` directional priming),
      - `1_0` unlocalized & higher-order peptides (logged and excluded from primary single-site tests).
    """
    raw = _read_tar_tsv(tar_path, "data_phosphoprotein_quantification.txt")
    meta_cols = ["ENTITY_STABLE_ID", "NAME", "DESCRIPTION", "GENE_SYMBOL", "PHOSPHOSITES"]
    sample_cols = [c for c in raw.columns if c not in meta_cols]

    pdc_sites = parse_pdc000121_refseq_sites(pdc_phospho_tsv)
    # Build (refseq_id, res, pos) lookup and fast per-gene RefSeq matching
    desc_re = re.compile(r"^(\d+)_(\d+)_(\d+)_(\d+)$")
    site_token_re = re.compile(r"([STY])(\d+)[sty]")

    records: list[dict[str, Any]] = []
    tier_counts: dict[str, int] = {}
    md5_stats = {"checked": 0, "matched": 0, "drifted": 0, "unisave_rescued": 0}

    for idx, row in raw[meta_cols].iterrows():
        eid = str(row["ENTITY_STABLE_ID"]).strip()
        gene = str(row["GENE_SYMBOL"]).strip().upper()
        desc = str(row["DESCRIPTION"]).strip()
        ps_str = str(row["PHOSPHOSITES"]).strip()

        m_desc = desc_re.match(desc)
        n_sites = int(m_desc.group(1)) if m_desc else -1
        n_loc = int(m_desc.group(2)) if m_desc else -1
        tokens = site_token_re.findall(ps_str)

        is_1_1 = (n_sites == 1 and n_loc == 1 and len(tokens) == 1)
        is_2_2 = (n_sites == 2 and n_loc == 2 and len(tokens) == 2)
        is_1_0 = (n_sites == 1 and n_loc == 0)

        primary_res = tokens[0][0] if tokens else ""
        primary_pos = int(tokens[0][1]) if tokens else -1
        second_res = tokens[1][0] if len(tokens) >= 2 else ""
        second_pos = int(tokens[1][1]) if len(tokens) >= 2 else -1

        # Cross-check PDC000121 RefSeq coordinate + UniProt canonical/isoform residue verification
        refseqs = gene_to_refseqs.get(gene, [])
        pdc_matched_refseq: str | None = None
        if is_1_1:
            for rs in refseqs:
                if (rs, primary_res, primary_pos) in pdc_sites:
                    pdc_matched_refseq = rs
                    break

        mapped_acc: str | None = None
        mapping_tier = "unmapped_dropped"
        candidate_accs = uniprot_index.gene_to_accs.get(gene, [])

        if is_1_1 and candidate_accs:
            canonical = candidate_accs[0]
            if uniprot_index.verify_residue(canonical, primary_pos, primary_res):
                mapped_acc = canonical
                mapping_tier = (
                    "exact_pdc_refseq_aa_verified"
                    if pdc_matched_refseq is not None
                    else "canonical_gene_aa_verified"
                )
            else:
                for iso_acc in candidate_accs[1:]:
                    if uniprot_index.verify_residue(iso_acc, primary_pos, primary_res):
                        mapped_acc = iso_acc
                        mapping_tier = "isoform_rescued"
                        break
        elif is_2_2 and candidate_accs:
            # Verify BOTH cis sites on canonical or isoform for Q1b(3) directional priming
            for cand in candidate_accs:
                if uniprot_index.verify_residue(cand, primary_pos, primary_res) and uniprot_index.verify_residue(
                    cand, second_pos, second_res
                ):
                    mapped_acc = cand
                    mapping_tier = "cis_double_aa_verified"
                    break
        elif not is_1_1 and not is_2_2:
            mapping_tier = "non_1_1_or_unlocalized"

        md5_match: bool | None = None
        if mapped_acc is not None and afk_checksums is not None and mapped_acc in afk_checksums:
            md5_stats["checked"] += 1
            expected_md5 = afk_checksums[mapped_acc]
            if uniprot_index.acc_to_md5.get(mapped_acc) == expected_md5:
                md5_match = True
                md5_stats["matched"] += 1
            else:
                md5_match = False
                md5_stats["drifted"] += 1
                rescued_seq = fetch_unisave_md5_fallback(
                    mapped_acc, expected_md5, allow_network=allow_unisave_network
                )
                if rescued_seq is not None:
                    uniprot_index.acc_to_seq[mapped_acc] = rescued_seq
                    uniprot_index.acc_to_md5[mapped_acc] = expected_md5
                    md5_match = True
                    md5_stats["unisave_rescued"] += 1

        tier_counts[mapping_tier] = tier_counts.get(mapping_tier, 0) + 1
        records.append(
            {
                "entity_stable_id": eid,
                "gene_symbol": gene,
                "phosphosites_raw": ps_str,
                "n_sites": n_sites,
                "n_localized": n_loc,
                "is_localized_single": is_1_1,
                "is_unlocalized_single": is_1_0,
                "is_cis_double_site": is_2_2,
                "residue_type": primary_res,
                "residue_number": primary_pos,
                "second_residue_type": second_res,
                "second_residue_number": second_pos,
                "is_st": primary_res in ("S", "T"),
                "is_py": primary_res == "Y",
                "pdc_refseq_id": pdc_matched_refseq,
                "uniprot_accession": mapped_acc,
                "mapping_tier": mapping_tier,
                "afk_md5_match": md5_match,
            }
        )

    site_meta_schema = {
        "entity_stable_id": pl.Utf8,
        "gene_symbol": pl.Utf8,
        "phosphosites_raw": pl.Utf8,
        "n_sites": pl.Int32,
        "n_localized": pl.Int32,
        "is_localized_single": pl.Boolean,
        "is_unlocalized_single": pl.Boolean,
        "is_cis_double_site": pl.Boolean,
        "residue_type": pl.Utf8,
        "residue_number": pl.Int32,
        "second_residue_type": pl.Utf8,
        "second_residue_number": pl.Int32,
        "is_st": pl.Boolean,
        "is_py": pl.Boolean,
        "pdc_refseq_id": pl.Utf8,
        "uniprot_accession": pl.Utf8,
        "mapping_tier": pl.Utf8,
        "afk_md5_match": pl.Boolean,
    }
    site_meta_df = pl.DataFrame(records, schema=site_meta_schema)
    quant_df = raw.set_index("ENTITY_STABLE_ID")[sample_cols].astype(np.float32)

    if afk_checksums:
        unreviewed_in_afk = sum(1 for a in afk_checksums if a not in uniprot_index.acc_to_md5)
        md5_stats["afk_checksums_unreviewed_absent_from_swissprot"] = int(unreviewed_in_afk)

    attrition = {
        "total_cptac_phospho_rows": int(len(raw)),
        "pdc000121_refseq_sites_loaded": len(pdc_sites),
        "localized_1_1_total": int(site_meta_df.filter(pl.col("is_localized_single")).height),
        "localized_1_1_st": int(site_meta_df.filter(pl.col("is_localized_single") & pl.col("is_st")).height),
        "localized_1_1_py": int(site_meta_df.filter(pl.col("is_localized_single") & pl.col("is_py")).height),
        "unlocalized_1_0_total": int(site_meta_df.filter(pl.col("is_unlocalized_single")).height),
        "cis_double_2_2_total": int(site_meta_df.filter(pl.col("is_cis_double_site")).height),
        "mapping_tier_counts": tier_counts,
        "md5_verification": md5_stats,
    }
    return site_meta_df, quant_df, attrition


def deduplicate_cptac_uniprot_sites(
    site_meta_df: pl.DataFrame,
    quant_df: pd.DataFrame,
) -> tuple[pl.DataFrame, pd.DataFrame, int]:
    """
    Gate V2 W-2 deterministic collapsing of duplicate `(uniprot_accession, residue_number,
    residue_type)` coordinates across localized `1_1` S/T rows (`55` duplicates in CPTAC-BRCA).
    Keeps the peptide with the highest non-missing tumor count (deterministic tie-break on
    lexicographically smallest `entity_stable_id`). Non-`1_1` / unmapped rows are untouched.
    """
    st_11 = site_meta_df.filter(
        pl.col("is_localized_single") & pl.col("is_st") & pl.col("uniprot_accession").is_not_null()
    )
    if st_11.height == 0:
        return site_meta_df, quant_df, 0

    non_na_counts = quant_df.notna().sum(axis=1).to_dict()
    best_by_coord: dict[tuple[str, int, str], tuple[int, str]] = {}
    for r in st_11.iter_rows(named=True):
        eid = str(r["entity_stable_id"])
        coord = (str(r["uniprot_accession"]), int(r["residue_number"]), str(r["residue_type"]).upper())
        cnt = int(non_na_counts.get(eid, 0))
        cur = best_by_coord.get(coord)
        # Higher non-missing count wins; deterministic tie-break on smaller entity_stable_id
        if cur is None or cnt > cur[0] or (cnt == cur[0] and eid < cur[1]):
            best_by_coord[coord] = (cnt, eid)

    winners = {v[1] for v in best_by_coord.values()}
    all_st_ids = set(st_11["entity_stable_id"].to_list())
    dropped_ids = all_st_ids - winners
    if not dropped_ids:
        return site_meta_df, quant_df, 0

    dedup_meta = site_meta_df.filter(~pl.col("entity_stable_id").is_in(list(dropped_ids)))
    dedup_quant = quant_df.loc[~quant_df.index.isin(dropped_ids)]
    return dedup_meta, dedup_quant, len(dropped_ids)


def build_johnson303_uniprot_map(
    moesm3_xlsx: Path,
    moesm4_xlsx: Path,
    afk_meta_csv: Path,
    out_csv: Path | None = PROCESSED_DIR / "johnson303_to_uniprot.csv",
) -> pl.DataFrame:
    """
    Build & assert the audited 1-to-1 UniProt mapping across all 303 *Johnson 2023*
    Ser/Thr kinases directly from official `Table S1 Data` (`MOESM3_ESM.xlsx`)
    verified against `MOESM4_ESM.xlsx` (`ser_thr_all_norm_scaled_matrice`) and `AFK`.
    """
    # 1. Read official Table S1 Data (Uniprot id, Matrix_name, Gene, Family)
    wb3 = openpyxl.load_workbook(moesm3_xlsx, read_only=True, data_only=True)
    ws3 = wb3["Table S1 Data"]
    s1_rows = list(ws3.iter_rows(min_row=2, values_only=True))
    wb3.close()

    # 2. Read exact 303 matrix row names from MOESM4_ESM.xlsx (handle empty A1 cell)
    wb4 = openpyxl.load_workbook(moesm4_xlsx, read_only=True, data_only=True)
    ws4 = wb4["ser_thr_all_norm_scaled_matrice"]
    moesm4_names = [str(r[0]).strip() for i, r in enumerate(ws4.iter_rows(values_only=True)) if i > 0 and r[0]]
    wb4.close()
    if len(moesm4_names) != 303:
        raise AssertionError(f"Expected 303 Johnson matrices in MOESM4, got {len(moesm4_names)}")

    afk_df = pl.read_csv(afk_meta_csv)
    afk_acc_to_info = {
        r["kinase_accession"]: (r["kinase_name"], r["kinase_group"], r["kinase_family"])
        for r in afk_df.iter_rows(named=True)
    }

    s1_by_matrix: dict[str, tuple[str, str, str]] = {}
    for r in s1_rows:
        if not r or r[1] is None:
            continue
        unp = str(r[0]).strip().split("-")[0]
        mname = str(r[1]).strip()
        gene = str(r[2]).strip() if r[2] is not None else ""
        fam = str(r[3]).strip() if r[3] is not None else ""
        s1_by_matrix[mname] = (unp, gene, fam)

    missing_in_s1 = [n for n in moesm4_names if n not in s1_by_matrix]
    if missing_in_s1:
        raise AssertionError(f"Johnson MOESM4 matrices missing from Table S1: {missing_in_s1}")

    out_rows: list[dict[str, Any]] = []
    for mname in moesm4_names:
        raw_unp, gene, fam = s1_by_matrix[mname]
        ortholog_note: str | None = None
        if raw_unp in JOHNSON_ORTHOLOG_TO_HUMAN_UNIPROT:
            unp, ortholog_note = JOHNSON_ORTHOLOG_TO_HUMAN_UNIPROT[raw_unp]
        else:
            unp = raw_unp
        in_afk = unp in afk_acc_to_info
        afk_name, afk_group, afk_fam = afk_acc_to_info.get(unp, (None, None, None))
        out_rows.append(
            {
                "johnson_matrix_name": mname,
                "uniprot_accession": unp,
                "johnson_table_s1_uniprot": raw_unp,
                "ortholog_mapping_note": ortholog_note,
                "johnson_gene_symbol": gene,
                "johnson_family": fam,
                "in_afk_372": in_afk,
                "afk_kinase_name": afk_name,
                "afk_kinase_group": afk_group,
                "afk_kinase_family": afk_fam,
                "in_k_shared": in_afk,
            }
        )

    df = pl.DataFrame(out_rows, infer_schema_length=None)

    # Strict 1-to-1 assertions + Gate V1 collision checks
    if df.height != 303:
        raise AssertionError(f"Expected 303 rows, got {df.height}")
    if df["johnson_matrix_name"].n_unique() != 303:
        raise AssertionError("Duplicate johnson_matrix_name in map")
    if df["uniprot_accession"].n_unique() != 303:
        raise AssertionError("Non-1-to-1 UniProt accession collision in Johnson 303 map")

    by_name = {r["johnson_matrix_name"]: r for r in df.iter_rows(named=True)}
    for jname, (exp_unp, exp_afk_name, exp_in_afk) in REQUIRED_JOHNSON_UNIPROT_ASSERTIONS.items():
        rec = by_name[jname]
        if rec["uniprot_accession"] != exp_unp or rec["in_afk_372"] != exp_in_afk or rec["afk_kinase_name"] != exp_afk_name:
            raise AssertionError(
                f"Johnson collision assertion failed for {jname}: got {rec}, "
                f"expected ({exp_unp}, {exp_afk_name}, {exp_in_afk})"
            )

    if out_csv is not None:
        out_csv.parent.mkdir(parents=True, exist_ok=True)
        df.write_csv(out_csv)
    return df


def load_omnipath_ground_truth(tsv_path: Path) -> pl.DataFrame:
    """
    Parse `omnipath_enzsub_human.tsv` via Polars, tagging:
      - `is_st` (`S`/`T` phosphorylation only),
      - `is_nlp_only_protmapper` (exact 4,574 NLP-only ProtMapper rows stripped in primary),
      - `is_manual_curated` (non-NLP-only curated human S/T phosphorylation),
      - `is_open_license_only` (`SIGNOR`/`HPRD`/`phosphoELM` without PSP-only dependence).
    """
    df = pl.read_csv(tsv_path, separator="\t", infer_schema_length=10000)
    df = df.filter(pl.col("modification") == "phosphorylation")

    open_sources_re = r"(?:^|;)(?:SIGNOR|HPRD|phosphoELM|DEPOD|KEA)(?:;|$)"
    nlp_only_re = r"^(?:ProtMapper|PhosphoSite_ProtMapper)(?:;(?:ProtMapper|PhosphoSite_ProtMapper))*$"
    # Exact check: every source token is ProtMapper-family (no manual database source)
    manual_sources_re = r"(?:^|;)(?:PhosphoSite|SIGNOR|HPRD|phosphoELM|KEA|DEPOD|MIMP|PhosphoNetworks|PhosphoSite_MIMP|phosphoELM_MIMP|HPRD_MIMP)(?:;|$)"

    df = df.with_columns(
        pl.col("residue_type").is_in(["S", "T"]).alias("is_st"),
        (
            pl.col("sources").str.contains("ProtMapper")
            & ~pl.col("sources").str.contains(manual_sources_re)
        ).alias("is_nlp_only_protmapper"),
        pl.col("sources").str.contains(manual_sources_re).alias("is_manual_curated"),
        pl.col("sources").str.contains(open_sources_re).alias("is_open_license_only"),
        pl.col("sources").str.contains(r"(?:^|;)PhosphoSite(?:;|$)").alias("has_psp_source"),
        pl.col("residue_offset").cast(pl.Int32).alias("residue_number"),
    )
    # Silence unused variable lint
    _ = nlp_only_re
    return df


def load_signor4_and_phosphosignor_delta(
    signor4_tsv: Path,
    phosphosignor_tsv: Path,
) -> tuple[pl.DataFrame, pl.DataFrame, dict[str, int]]:
    """
    Parse `SIGNOR 4.0` (`signor4_human.tsv`) and `PhosphoSIGNOR v1` (`phosphosignor_v1_all.tsv`),
    normalizing residue sites (`Thr548` / `Ser15` -> `('T', 548)`) and quantifying the exact
    unique human S/T `(kinase_acc, substrate_acc, residue_type, residue_number)` delta.
    """
    # 1. SIGNOR 4.0 main human TSV
    s4_pd = pd.read_csv(signor4_tsv, sep="\t", low_memory=False)
    s4_phos = s4_pd[s4_pd["MECHANISM"].astype(str).str.lower() == "phosphorylation"].copy()
    res_re = re.compile(r"(Ser|Thr|Tyr)(\d+)", re.I)

    s4_rows: list[dict[str, Any]] = []
    for _, r in s4_phos.iterrows():
        ida = str(r.get("IDA", "")).strip()
        idb = str(r.get("IDB", "")).strip()
        res_str = str(r.get("RESIDUE", "")).strip()
        pmid = str(r.get("PMID", "")).strip()
        for m in res_re.finditer(res_str):
            aa = _THREE_TO_ONE_AA[m.group(1).upper()]
            pos = int(m.group(2))
            if aa in ("S", "T") and ida and idb:
                s4_rows.append(
                    {
                        "kinase_accession": ida,
                        "substrate_accession": idb,
                        "residue_type": aa,
                        "residue_number": pos,
                        "pmid": pmid,
                        "source": "SIGNOR_4.0",
                    }
                )
    s4_df = pl.DataFrame(s4_rows) if s4_rows else pl.DataFrame()

    # 2. PhosphoSIGNOR v1 TSV
    ps_pd = pd.read_csv(phosphosignor_tsv, sep="\t", low_memory=False)
    ps_re = re.compile(r"^([A-Z0-9-]+)_ph(Ser|Thr|Tyr)(\d+)$", re.I)
    ps_rows: list[dict[str, Any]] = []
    for _, r in ps_pd.iterrows():
        if str(r.get("mechanism", "")).strip().lower() != "phosphorylation":
            continue
        ida = str(r.get("entityA", "")).strip()
        idb_raw = str(r.get("entityB", "")).strip()
        pmid = str(r.get("pmid", "")).strip()
        m = ps_re.match(idb_raw)
        if not m:
            continue
        sub_acc = m.group(1)
        aa = _THREE_TO_ONE_AA[m.group(2).upper()]
        pos = int(m.group(3))
        if aa in ("S", "T") and ida:
            ps_rows.append(
                {
                    "kinase_accession": ida,
                    "substrate_accession": sub_acc,
                    "residue_type": aa,
                    "residue_number": pos,
                    "pmid": pmid,
                    "source": "PhosphoSIGNOR_v1",
                }
            )
    ps_df = pl.DataFrame(ps_rows) if ps_rows else pl.DataFrame()

    s4_tuples = set(
        zip(
            s4_df["kinase_accession"].to_list(),
            s4_df["substrate_accession"].to_list(),
            s4_df["residue_type"].to_list(),
            s4_df["residue_number"].to_list(),
        )
    )
    ps_tuples = set(
        zip(
            ps_df["kinase_accession"].to_list(),
            ps_df["substrate_accession"].to_list(),
            ps_df["residue_type"].to_list(),
            ps_df["residue_number"].to_list(),
        )
    )
    delta_only_ps = ps_tuples - s4_tuples
    delta_summary = {
        "signor4_unique_st_tuples": len(s4_tuples),
        "phosphosignor_unique_st_tuples": len(ps_tuples),
        "overlap_tuples": len(s4_tuples & ps_tuples),
        "phosphosignor_only_delta_tuples": len(delta_only_ps),
    }
    return s4_df, ps_df, delta_summary


def _expand_gps6_kinase_label(
    label: str,
    afk_name_to_acc: dict[str, str],
    johnson_name_to_acc: dict[str, str],
    uniprot_index: UniProtIndex,
) -> list[str]:
    """
    Deterministically expand a GPS 6.0 / Sugiyama 2019 kinase alias, complex (`/subunit`),
    mutant (`[V600E]`), isoform, or `-family`/`-subfamily` label to canonical UniProt IDs.
    """
    raw_key = label.strip().upper()
    if not raw_key:
        return []

    # Build candidate normalized keys: exact -> strip /subunit -> strip [mutant] -> strip ISOFORM ...
    cand_keys: list[str] = [raw_key]
    no_sub = raw_key.split("/", 1)[0].strip()
    if no_sub and no_sub not in cand_keys:
        cand_keys.append(no_sub)
    no_mut = re.sub(r"\[[^\]]*\]", "", no_sub).strip()
    if no_mut and no_mut not in cand_keys:
        cand_keys.append(no_mut)
    no_iso = re.sub(r"\s+ISOFORM\b.*$", "", no_mut).strip()
    if no_iso and no_iso not in cand_keys:
        cand_keys.append(no_iso)

    for key in cand_keys:
        # 1. Explicit family/subfamily expansion (Blocker 4)
        if key in GPS6_FAMILY_PREFIX_RULES:
            accs = [afk_name_to_acc[g] for g in GPS6_FAMILY_PREFIX_RULES[key] if g in afk_name_to_acc]
            if accs:
                return sorted(set(accs))
        # 2. Explicit legacy alias map (returns 1+ canonical UniProt accessions, e.g. CK2 -> CSNK2A1/2)
        if key in GPS6_LEGACY_KINASE_ALIASES:
            return list(GPS6_LEGACY_KINASE_ALIASES[key])
        # 3. Direct AFK kinase_name match
        if key in afk_name_to_acc:
            return [afk_name_to_acc[key]]
        # 4. Johnson 303 author-verified synonym map
        if key in johnson_name_to_acc:
            return [johnson_name_to_acc[key]]
        # 5. UniProt canonical gene symbol fallback
        if key in uniprot_index.gene_to_accs:
            return [uniprot_index.gene_to_accs[key][0]]
    return []


def load_gps6_expanded_exclusions(
    gps6_zip_path: Path,
    afk_meta_df: pl.DataFrame,
    johnson_map_df: pl.DataFrame,
    uniprot_index: UniProtIndex,
) -> tuple[pl.DataFrame, dict[str, int]]:
    """
    Blocker 4 contract: Parse nested `GPS 6.0` `Table S5.xlsx` (`Homo sapiens` +
    `Mus musculus` S/T rows), deterministically expand legacy aliases and `-family` /
    `-subfamily` labels to UniProt accessions, and flag mouse substrate entries so
    Stratum 2a/2b catch both human pairs and mouse-to-human ortholog sites.
    """
    afk_name_to_acc = {
        r["kinase_name"].upper(): r["kinase_accession"] for r in afk_meta_df.iter_rows(named=True)
    }
    johnson_name_to_acc = {
        r["johnson_matrix_name"].upper(): r["uniprot_accession"]
        for r in johnson_map_df.iter_rows(named=True)
    }

    with zipfile.ZipFile(gps6_zip_path) as outer_zf:
        inner_bytes = outer_zf.read("gkad383_supplemental_files.zip")
    with zipfile.ZipFile(io.BytesIO(inner_bytes)) as inner_zf:
        wb = openpyxl.load_workbook(io.BytesIO(inner_zf.read("Table S5.xlsx")), read_only=True, data_only=True)
        rows = list(wb["Table S5"].iter_rows(min_row=4, values_only=True))
        wb.close()

    expanded_rows: list[dict[str, Any]] = []
    n_hm_st = 0
    n_unmapped_kinases = 0
    n_family_expanded = 0
    n_mouse_rows = 0

    for r in rows:
        if not r or len(r) < 5:
            continue
        sub_acc = str(r[0]).strip() if r[0] is not None else ""
        pos_raw = r[1]
        aa = str(r[2]).strip().upper() if r[2] is not None else ""
        k_label = str(r[3]).strip() if r[3] is not None else ""
        species = str(r[4]).strip() if r[4] is not None else ""

        if species not in ("Homo sapiens", "Mus musculus") or aa not in ("S", "T"):
            continue
        if pos_raw is None or not str(pos_raw).strip().isdigit():
            continue
        pos = int(str(pos_raw).strip())
        n_hm_st += 1
        is_mouse = species == "Mus musculus"
        if is_mouse:
            n_mouse_rows += 1

        k_accs = _expand_gps6_kinase_label(k_label, afk_name_to_acc, johnson_name_to_acc, uniprot_index)
        is_family = k_label.upper() in GPS6_FAMILY_PREFIX_RULES
        if is_family:
            n_family_expanded += 1
        if not k_accs:
            n_unmapped_kinases += 1
            # Still retain substrate site with kinase_accession=None for Stratum 2b site-level exclusion!
            expanded_rows.append(
                {
                    "kinase_accession": None,
                    "gps6_kinase_raw": k_label,
                    "substrate_accession": sub_acc,
                    "residue_type": aa,
                    "residue_number": pos,
                    "species": species,
                    "is_mouse_ortholog_entry": is_mouse,
                    "expanded_from_family": is_family,
                }
            )
        else:
            for ka in k_accs:
                expanded_rows.append(
                    {
                        "kinase_accession": ka,
                        "gps6_kinase_raw": k_label,
                        "substrate_accession": sub_acc,
                        "residue_type": aa,
                        "residue_number": pos,
                        "species": species,
                        "is_mouse_ortholog_entry": is_mouse,
                        "expanded_from_family": is_family,
                    }
                )

    df = pl.DataFrame(
        expanded_rows,
        schema={
            "kinase_accession": pl.Utf8,
            "gps6_kinase_raw": pl.Utf8,
            "substrate_accession": pl.Utf8,
            "residue_type": pl.Utf8,
            "residue_number": pl.Int32,
            "species": pl.Utf8,
            "is_mouse_ortholog_entry": pl.Boolean,
            "expanded_from_family": pl.Boolean,
        },
    )
    stats = {
        "raw_hm_st_rows": n_hm_st,
        "mouse_st_rows": n_mouse_rows,
        "family_rows_expanded": n_family_expanded,
        "unmapped_kinase_rows": n_unmapped_kinases,
        "expanded_exclusion_rows": df.height,
    }
    return df, stats


def load_sugiyama2019_exclusions(
    xlsx_path: Path,
    uniprot_index: UniProtIndex,
    afk_meta_df: pl.DataFrame,
    johnson_map_df: pl.DataFrame,
) -> tuple[pl.DataFrame, dict[str, int]]:
    """
    Parse *Sugiyama et al. (2019)* `MOESM3_ESM.xlsx` (`TableS2`, 2-row header),
    mapping UniProt entry names (`1433B_HUMAN` -> `P31946`) and kinase names to
    UniProt accessions for S/T sites.
    """
    afk_name_to_acc = {
        r["kinase_name"].upper(): r["kinase_accession"] for r in afk_meta_df.iter_rows(named=True)
    }
    johnson_name_to_acc = {
        r["johnson_matrix_name"].upper(): r["uniprot_accession"]
        for r in johnson_map_df.iter_rows(named=True)
    }

    wb = openpyxl.load_workbook(xlsx_path, read_only=True, data_only=True)
    ws = wb["TableS2"]
    pos_re = re.compile(r"^([STY])(\d+)$")

    out_rows: list[dict[str, Any]] = []
    n_st_raw = 0
    n_sub_mapped = 0
    n_kin_mapped = 0

    for i, r in enumerate(ws.iter_rows(values_only=True)):
        if i < 2 or not r or len(r) < 5:
            continue
        k_type = str(r[0]).strip() if r[0] is not None else ""
        k_raw = str(r[1]).strip() if r[1] is not None else ""
        sub_entry = str(r[2]).strip().upper() if r[2] is not None else ""
        pos_str = str(r[4]).strip().upper() if r[4] is not None else ""

        m = pos_re.match(pos_str)
        if not m or m.group(1) not in ("S", "T"):
            continue
        aa = m.group(1)
        pos = int(m.group(2))
        n_st_raw += 1

        sub_acc = uniprot_index.entry_to_acc.get(sub_entry)
        # W-8 fallback for renamed UniProt entry names (verified against residue at pos)
        if sub_acc is None and sub_entry in SUGIYAMA_LEGACY_ENTRY_TO_ACC:
            cand_acc = SUGIYAMA_LEGACY_ENTRY_TO_ACC[sub_entry]
            if uniprot_index.verify_residue(cand_acc, pos, aa):
                sub_acc = cand_acc
        if sub_acc is None and sub_entry.endswith("_HUMAN"):
            prefix = sub_entry[:-6]
            for cand_acc in uniprot_index.gene_to_accs.get(prefix, []):
                if uniprot_index.verify_residue(cand_acc, pos, aa):
                    sub_acc = cand_acc
                    break
        if sub_acc is not None:
            n_sub_mapped += 1

        k_accs = _expand_gps6_kinase_label(k_raw, afk_name_to_acc, johnson_name_to_acc, uniprot_index)
        if k_accs:
            n_kin_mapped += 1
            for k_acc in k_accs:
                out_rows.append(
                    {
                        "kinase_type": k_type,
                        "kinase_raw": k_raw,
                        "kinase_accession": k_acc,
                        "substrate_entry_name": sub_entry,
                        "substrate_accession": sub_acc,
                        "residue_type": aa,
                        "residue_number": pos,
                    }
                )
        else:
            out_rows.append(
                {
                    "kinase_type": k_type,
                    "kinase_raw": k_raw,
                    "kinase_accession": None,
                    "substrate_entry_name": sub_entry,
                    "substrate_accession": sub_acc,
                    "residue_type": aa,
                    "residue_number": pos,
                }
            )
    wb.close()

    df = pl.DataFrame(
        out_rows,
        schema={
            "kinase_type": pl.Utf8,
            "kinase_raw": pl.Utf8,
            "kinase_accession": pl.Utf8,
            "substrate_entry_name": pl.Utf8,
            "substrate_accession": pl.Utf8,
            "residue_type": pl.Utf8,
            "residue_number": pl.Int32,
        },
    )
    stats = {
        "raw_st_rows": n_st_raw,
        "substrate_mapped_rows": n_sub_mapped,
        "kinase_mapped_rows": n_kin_mapped,
    }
    return df, stats


def run_slice0_build(
    raw_dir: Path = RAW_DIR,
    processed_dir: Path = PROCESSED_DIR,
) -> dict[str, Any]:
    """Generate deterministic Slice 0 processed reference artifacts (`johnson303_to_uniprot.csv`, audit JSON)."""
    _ = np.random.default_rng(SEED)
    johnson_df = build_johnson303_uniprot_map(
        moesm3_xlsx=raw_dir / "johnson2023/41586_2022_5575_MOESM3_ESM.xlsx",
        moesm4_xlsx=raw_dir / "johnson2023/41586_2022_5575_MOESM4_ESM.xlsx",
        afk_meta_csv=raw_dir / "afk/afk_predicted_kinase_metadata.csv",
        out_csv=processed_dir / "johnson303_to_uniprot.csv",
    )
    return {
        "seed": SEED,
        "johnson303_rows": johnson_df.height,
        "johnson_in_afk_k_shared": int(johnson_df.filter(pl.col("in_k_shared")).height),
    }


if __name__ == "__main__":
    summary = run_slice0_build()
    print(json.dumps(summary, indent=2))
