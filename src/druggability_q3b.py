"""
Slice 6 — Q3b ChEMBL-Primary Druggability, Left-Censored Bioactivity, RDKit Pre-Cleaning & 10x Selectivity.

Strictly enforces Gate V1 Blocker 9 (`plan.md` §3.3 Q3b):
  1. Queries **ChEMBL REST API** (disk-cached JSON under `data/cache/chembl/`) for
     human `SINGLE PROTEIN` kinase targets (`standard_type in {'Ki', 'IC50', 'Kd'}`,
     `standard_units == 'nM'`, `standard_value <= 1000`, `standard_relation in {'=', '<', '<='}`),
     explicitly retaining **left-censored `'<'`/`'<='` potent hits** tagged
     `is_left_censored = True` rather than dropping `pchembl_value is None` rows.
  2. Uses **ChEMBL (`max_phase`, `first_approval`, standardized `InChIKey`, `molecule_chembl_id`)**
     as the **PRIMARY** source of clinical phase & approval status (guaranteeing accurate
     capture of post-2020 breast cancer drugs `capivasertib`, `inavolisib`, `tucatinib`),
     left-joining **Broad Drug Repurposing Hub (`20200324`)** strictly as secondary
     MOA / indication metadata.
  3. Deterministic pre-cleaning via `rdkit`: strips invalid SMILES, non-systemic/topical-only,
     veterinary/agricultural, inorganic/non-organic elements outside
     `{C, H, N, O, S, P, F, Cl, Br, I}` (after desalting to largest organic fragment),
     and `RDKit` PAINS structural alerts — logging EVERY exclusion cleanly.
  4. Quarantines the 6 clinical positive controls (`lapatinib`, `tucatinib`, `capivasertib`,
     `inavolisib`, `palbociclib`, `alpelisib`) into `data/processed/reference_controls.csv`.
  5. Computes **ChEMBL 10x kinome selectivity ratio** (`n_offtarget_kinases_within_10x` and
     `selectivity_ratio_10x = 1 / (1 + n_offtarget)`).
"""

from __future__ import annotations

import json
import math
import re
import time
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import pandas as pd
import polars as pl
import requests
from rdkit import Chem, RDLogger
from rdkit.Chem import Descriptors, FilterCatalog
from rdkit.Chem.MolStandardize import rdMolStandardize

from src import CACHE_DIR, PROCESSED_DIR

CHEMBL_API_BASE = "https://www.ebi.ac.uk/chembl/api/data"
_HTTP_SESSION = requests.Session()
ALLOWED_ORGANIC_ELEMENTS: frozenset[str] = frozenset({"C", "H", "N", "O", "S", "P", "F", "Cl", "Br", "I"})
VALID_BIOACTIVITY_TYPES: frozenset[str] = frozenset({"Ki", "IC50", "Kd"})
VALID_POTENT_RELATIONS: frozenset[str] = frozenset({"=", "<", "<="})

# Deterministic kinase-inhibitor MOA tokens (Broad Hub) & WHO INN kinase-inhibitor stems (HB-V3-1)
_KINASE_MOA_TOKENS: tuple[str, ...] = (
    "kinase",
    "cdk",
    "akt",
    "mtor",
    "pi3k",
    "raf",
    "mek",
    "erk",
    "mapk",
    "jak",
    "flt3",
    "egfr",
    "her2",
    "erbb",
    "vegfr",
    "fgfr",
    "pdgfr",
    "alk",
    "src",
    "abl",
    "btk",
    "syk",
    "chk",
    "chek",
    "plk",
    "aurora",
    "pkc",
    "pka",
    "pkg",
    "rock",
    "rho associated",
    "ikb",
    "ikk",
    "tbk",
    "dyrk",
    "clk",
    "nek",
    "pim",
    "wee1",
    "atr",
    "atm",
    "dna-pk",
    "csnk",
    "ck1",
    "ck2",
    "gsk",
    "ampk",
    "ulk",
    "lrrk",
    "ret ",
    "kit ",
    "met ",
    "ros1",
    "trk",
    "tyk",
    "fak",
    "bcr-abl",
    "ephrin",
)
_KINASE_INN_STEMS: tuple[str, ...] = (
    "tinib",
    "ciclib",
    "sertib",
    "rafenib",
    "mapimod",
    "sudil",
    "lisib",
)
# Pan-assay reactive BRENK motifs (always demoted regardless of MOA; catches curcumin beta-diketone/polyene)
_PAN_ASSAY_BRENK_MOTIFS: frozenset[str] = frozenset(
    {
        "beta-keto/anhydride",
        "polyene",
        "acyclic_C=C-O",
        "catechol",
        "quinone",
        "rhodanine",
    }
)

# v1.0.1: Deterministic BAO_0000219 intact-cell indirect PD classifier.
# ChEMBL sometimes tags indirect cell-based phosphorylation/degradation Western blots
# (e.g., LUNRESERTIB pCDK1 in HCC1569, MONZOSERTIB pMCM2 in SW-620, IMD-0354 IkBalpha in Jurkat)
# as assay_type == 'B' while also tagging recombinant Sf9/Sf21/baculovirus/oocyte biochemical
# assays and live-cell NanoBRET target-engagement assays as BAO_0000219.
_RECOMB_HOST_ASSAY_RE = re.compile(
    r"\b(recombinant|sf9|sf21|baculovir|insect cell|escherichia coli|e\.\s*coli|bl21|hms174|"
    r"his6|his-tagged|6xhis|gst-tagged|gst tagged|purified|low atp kinase assay|"
    r"kinase assay:.*investigated for their)\b",
    re.I,
)
_OOCYTE_ENZYME_ASSAY_RE = re.compile(r"\boocytes?\b", re.I)
_DIRECT_ENGAGEMENT_ASSAY_RE = re.compile(
    r"\b(nanobret|nanoluc|displacement of fluorescent tracer|kinomescan|kinobeads)\b",
    re.I,
)
_EXPLICIT_CELL_WB_RE = re.compile(r"\b(in[- ]cell western|western blot|immunoblot)\b", re.I)
_ASSAY_BAO_CACHE_STATE: dict[str, Any] = {"key": None, "data": {}}


def load_chembl_assay_bao_cache(cache_dir: Path = CACHE_DIR / "chembl") -> dict[str, dict[str, Any]]:
    """Load disk-cached ChEMBL assay BAO metadata (`assay_bao_cache.json`) keyed by `assay_chembl_id`."""
    cf = cache_dir / "assay_bao_cache.json"
    if not cf.exists():
        return {}
    st = cf.stat()
    key = (str(cf.resolve()), st.st_mtime_ns, st.st_size)
    if _ASSAY_BAO_CACHE_STATE["key"] != key:
        _ASSAY_BAO_CACHE_STATE["data"] = json.loads(cf.read_text(encoding="utf-8"))
        _ASSAY_BAO_CACHE_STATE["key"] = key
    return _ASSAY_BAO_CACHE_STATE["data"]


def is_intact_cell_indirect_pd_assay(
    bao_format: str | None,
    assay_description: str | None,
    assay_cell_type: str | None = None,
) -> bool:
    """
    Return True when a ChEMBL `assay_type == 'B'` record represents an intact-cell indirect
    pharmacodynamic readout (e.g., Western blot / In-cell Western downstream phosphorylation
    or degradation) rather than cell-free binding, recombinant-host biochemical enzyme assay,
    purified oocyte enzyme, or direct NanoBRET target engagement.
    """
    bf = (bao_format or "").strip()
    desc = (assay_description or "").strip()
    cell = (assay_cell_type or "").strip().lower()

    if bf and bf != "BAO_0000219":
        return False
    if _DIRECT_ENGAGEMENT_ASSAY_RE.search(desc):
        return False
    if cell in {"sf9", "sf21", "insect cell", "oocyte"}:
        return False
    if _RECOMB_HOST_ASSAY_RE.search(desc) or _OOCYTE_ENZYME_ASSAY_RE.search(desc):
        return False
    if bf == "BAO_0000219":
        return True
    return bool(_EXPLICIT_CELL_WB_RE.search(desc))

CLINICAL_POSITIVE_CONTROLS: tuple[str, ...] = (
    "lapatinib",
    "tucatinib",
    "capivasertib",
    "inavolisib",
    "palbociclib",
    "alpelisib",
)

_VET_AG_KEYWORDS: tuple[str, ...] = (
    "veterinary",
    "pesticide",
    "herbicide",
    "fungicide",
    "insecticide",
    "acaricide",
    "rodenticide",
    "anthelmintic",
    "agrochemical",
)
_TOPICAL_ONLY_KEYWORDS: tuple[str, ...] = (
    "ophthalmic only",
    "topical only",
    "dermatological only",
    "sunscreen",
    "antiseptic",
    "disinfectant",
)


def _build_pains_catalog() -> FilterCatalog.FilterCatalog:
    params = FilterCatalog.FilterCatalogParams()
    params.AddCatalog(FilterCatalog.FilterCatalogParams.FilterCatalogs.PAINS)
    return FilterCatalog.FilterCatalog(params)


def _build_brenk_catalog() -> FilterCatalog.FilterCatalog:
    params = FilterCatalog.FilterCatalogParams()
    params.AddCatalog(FilterCatalog.FilterCatalogParams.FilterCatalogs.BRENK)
    return FilterCatalog.FilterCatalog(params)


_PAINS_CATALOG = _build_pains_catalog()
_BRENK_CATALOG = _build_brenk_catalog()
_LARGEST_FRAG = rdMolStandardize.LargestFragmentChooser()


def _http_get_json_with_retry(
    url: str,
    params: dict[str, Any],
    timeout: int = 60,
    max_retries: int = 4,
) -> dict[str, Any]:
    """Resilient HTTP GET with exponential backoff for EBI ChEMBL / UniProt endpoints."""
    last_err: Exception | None = None
    for attempt in range(max_retries):
        try:
            resp = _HTTP_SESSION.get(url, params=params, timeout=timeout)
            if resp.status_code in (429, 500, 502, 503, 504):
                raise requests.HTTPError(f"HTTP {resp.status_code}", response=resp)
            resp.raise_for_status()
            return resp.json()
        except (requests.Timeout, requests.ConnectionError, requests.HTTPError) as exc:
            last_err = exc
            if attempt + 1 < max_retries:
                time.sleep(min(2.0 ** attempt, 10.0))
                continue
            raise
    raise RuntimeError(f"HTTP GET failed after {max_retries} retries: {url}") from last_err


def _chembl_get_json_cached(
    endpoint: str,
    params: dict[str, Any],
    cache_file: Path,
    allow_network: bool = True,
    timeout: int = 60,
) -> dict[str, Any]:
    """Disk-cached GET helper for the public ChEMBL REST API."""
    if cache_file.exists():
        return json.loads(cache_file.read_text(encoding="utf-8"))
    if not allow_network:
        return {}
    url = f"{CHEMBL_API_BASE}/{endpoint}"
    payload = _http_get_json_with_retry(url, params=params, timeout=timeout)
    cache_file.parent.mkdir(parents=True, exist_ok=True)
    cache_file.write_text(json.dumps(payload), encoding="utf-8")
    return payload


def fetch_chembl_target_for_uniprot(
    uniprot_acc: str,
    cache_dir: Path = CACHE_DIR / "chembl",
    allow_network: bool = True,
) -> str | None:
    """Resolve human `SINGLE PROTEIN` ChEMBL target ID for a canonical UniProt accession."""
    acc = uniprot_acc.split("-")[0].strip()
    cache_file = cache_dir / f"target_{acc}.json"
    data = _chembl_get_json_cached(
        "target.json",
        params={
            "target_components__accession": acc,
            "target_type": "SINGLE PROTEIN",
            "organism": "Homo sapiens",
            "limit": 10,
        },
        cache_file=cache_file,
        allow_network=allow_network,
    )
    targets = data.get("targets", [])
    if not targets:
        return None
    # Deterministic selection by sorted target_chembl_id
    ids = sorted(t["target_chembl_id"] for t in targets if t.get("target_chembl_id"))
    return ids[0] if ids else None


def _clean_opt_str(val: Any) -> str | None:
    """Gate V2 W-9: convert pandas NaN / empty strings cleanly to None (never literal 'NaN'!)."""
    if val is None or pd.isna(val):
        return None
    s = str(val).strip()
    return s if s and s.lower() != "nan" else None


def fetch_chembl_activities_for_target(
    target_chembl_id: str,
    max_nm: float = 1000.0,
    max_pages: int | None = None,
    cache_dir: Path = CACHE_DIR / "chembl",
    allow_network: bool = True,
) -> list[dict[str, Any]]:
    """
    Blocker 9 bioactivity fetch:
    Retrieves human single-protein `Ki`/`IC50`/`Kd` records with `standard_units == 'nM'`,
    `standard_value <= max_nm`, and `standard_relation in {'=', '<', '<='}`, preserving
    left-censored potent hits (`pchembl_value is None`) explicitly tagged `is_left_censored=True`.
    Paginates to completion when `max_pages is None` (zero silent pagination truncation!).
    """
    page_tag = "all" if max_pages is None else f"p{int(max_pages)}"
    cache_file = cache_dir / f"activities_{target_chembl_id}_lte{int(max_nm)}_{page_tag}.json"
    if cache_file.exists():
        raw_acts = json.loads(cache_file.read_text(encoding="utf-8"))
    elif not allow_network:
        raw_acts = []
    else:
        raw_acts = []
        offset = 0
        limit = 1000
        page_i = 0
        while max_pages is None or page_i < max_pages:
            payload = _http_get_json_with_retry(
                f"{CHEMBL_API_BASE}/activity.json",
                params={
                    "target_chembl_id": target_chembl_id,
                    "standard_type__in": "Ki,IC50,Kd",
                    "standard_units": "nM",
                    "standard_value__lte": max_nm,
                    "limit": limit,
                    "offset": offset,
                },
                timeout=60,
            )
            batch = payload.get("activities", [])
            raw_acts.extend(batch)
            page_i += 1
            if not payload.get("page_meta", {}).get("next") or len(batch) < limit:
                break
            offset += limit
        cache_file.parent.mkdir(parents=True, exist_ok=True)
        cache_file.write_text(json.dumps(raw_acts), encoding="utf-8")

    return filter_potent_chembl_activities(raw_acts, max_nm=max_nm)


def fetch_chembl_human_kinome_target_ids(
    afk_accessions: Sequence[str] | None = None,
    cache_dir: Path = CACHE_DIR / "chembl",
    allow_network: bool = True,
    timeout: int = 30,
) -> set[str]:
    """
    Gate V2 W-NEW-1: Resolve & disk-cache the exact set of ChEMBL `SINGLE PROTEIN`
    `Homo sapiens` protein-kinase `target_chembl_id`s (including RTKs such as `EGFR`,
    `KDR`, `MET`, `KIT`, `ERBB2` whose `target_pref_name` omits the word `'kinase'`,
    while strictly excluding lipid/metabolic kinases and multi-subunit complexes).
    """
    cache_file = cache_dir / "human_protein_kinome_targets.json"
    if cache_file.exists():
        data = json.loads(cache_file.read_text(encoding="utf-8"))
        return set(data.keys())
    if not allow_network:
        return set()

    afk_set = {str(a).split("-")[0].strip() for a in (afk_accessions or []) if a}
    q = (
        'reviewed:true AND organism_id:9606 AND '
        '(keyword:KW-0723 OR keyword:KW-0829 OR ec:2.7.10.* OR ec:2.7.11.* OR ec:2.7.12.* '
        'OR family:"protein kinase superfamily")'
    )
    resp = requests.get(
        "https://rest.uniprot.org/uniprotkb/stream",
        params={"query": q, "format": "tsv", "fields": "accession,gene_primary,ec,protein_families"},
        timeout=timeout,
    )
    resp.raise_for_status()
    protein_kin_accs: set[str] = set(afk_set)
    for ln in resp.text.splitlines()[1:]:
        parts = ln.split("\t")
        if not parts:
            continue
        acc = parts[0].strip()
        ec = parts[2].strip() if len(parts) > 2 else ""
        fam = parts[3].strip() if len(parts) > 3 else ""
        # Exclude pure lipid / metabolic kinases (PI3K/PI4K, PKM, CHKA) outside AFK-372
        if ("PI3/PI4-kinase" in fam or "2.7.1." in ec) and acc not in afk_set and "protein kinase superfamily" not in fam.lower():
            continue
        if acc:
            protein_kin_accs.add(acc)

    sorted_accs = sorted(protein_kin_accs)
    kinome_map: dict[str, dict[str, Any]] = {}
    for start in range(0, len(sorted_accs), 50):
        chunk = sorted_accs[start : start + 50]
        r2 = requests.get(
            f"{CHEMBL_API_BASE}/target.json",
            params={
                "target_type": "SINGLE PROTEIN",
                "organism": "Homo sapiens",
                "target_components__accession__in": ",".join(chunk),
                "limit": 200,
            },
            timeout=timeout,
        )
        r2.raise_for_status()
        for t in r2.json().get("targets", []):
            tid = str(t.get("target_chembl_id") or "").strip()
            if not tid:
                continue
            comps = [c.get("accession") for c in t.get("target_components", []) if c.get("accession")]
            kinome_map[tid] = {
                "pref_name": t.get("pref_name"),
                "accessions": comps,
            }

    cache_file.parent.mkdir(parents=True, exist_ok=True)
    cache_file.write_text(json.dumps(kinome_map, indent=2, sort_keys=True), encoding="utf-8")
    return set(kinome_map.keys())


def fetch_chembl_molecule_kinome_offtargets(
    molecule_chembl_ids: Sequence[str],
    max_nm: float = 10000.0,
    kinome_target_ids: set[str] | None = None,
    cache_dir: Path = CACHE_DIR / "chembl",
    allow_network: bool = True,
) -> list[dict[str, Any]]:
    """
    Gate V2 HB-5 #7 & W-NEW-1: Query real ChEMBL human off-target kinase bioactivities (`<= max_nm` nM)
    per candidate `molecule_chembl_id` (disk-cached per molecule) so `10x` kinome selectivity
    is genuinely computed against exact human `SINGLE PROTEIN` protein-kinase targets
    (`kinome_target_ids`) rather than vacuous `0` off-targets or substring `'kinase'` heuristics!
    """
    uniq = sorted({str(m).strip() for m in molecule_chembl_ids if m and str(m).strip()})
    out_dir = cache_dir / "mol_offtargets"
    out_dir.mkdir(parents=True, exist_ok=True)
    all_cleaned: list[dict[str, Any]] = []

    for mid in uniq:
        cf = out_dir / f"{mid}_lte{int(max_nm)}.json"
        if cf.exists():
            raw_acts = json.loads(cf.read_text(encoding="utf-8"))
        elif not allow_network:
            raw_acts = []
        else:
            raw_acts = []
            offset = 0
            limit = 1000
            while True:
                payload = _http_get_json_with_retry(
                    f"{CHEMBL_API_BASE}/activity.json",
                    params={
                        "molecule_chembl_id": mid,
                        "target_organism": "Homo sapiens",
                        "standard_type__in": "Ki,IC50,Kd",
                        "standard_units": "nM",
                        "standard_value__lte": max_nm,
                        "limit": limit,
                        "offset": offset,
                    },
                    timeout=60,
                )
                batch = payload.get("activities", [])
                raw_acts.extend(batch)
                if not payload.get("page_meta", {}).get("next") or len(batch) < limit:
                    break
                offset += limit
            cf.write_text(json.dumps(raw_acts), encoding="utf-8")

        # Gate V2 W-NEW-1: Strictly filter on exact human SINGLE PROTEIN kinome_target_ids when provided!
        filtered_raw: list[dict[str, Any]] = []
        for a in raw_acts:
            tid = str(a.get("target_chembl_id") or "").strip()
            tname = str(a.get("target_pref_name") or "").lower()
            if kinome_target_ids is not None:
                if tid in kinome_target_ids:
                    filtered_raw.append(a)
            elif "kinase" in tname:
                filtered_raw.append(a)
        all_cleaned.extend(filter_potent_chembl_activities(filtered_raw, max_nm=max_nm))
    return all_cleaned


def prefilter_clean_molecule_ids(
    activities: Sequence[dict[str, Any]],
    molecules_by_id: dict[str, dict[str, Any]],
    broad_lookups: tuple[dict[str, dict[str, Any]], dict[str, dict[str, Any]], dict[str, dict[str, Any]]],
    reference_controls: Sequence[str] = CLINICAL_POSITIVE_CONTROLS,
) -> tuple[list[str], dict[str, float]]:
    """
    Gate V2 HB-5A: Run deterministic RDKit/route/PAINS pre-cleaning BEFORE selecting
    molecules for off-target selectivity auditing, returning clean non-control molecule IDs
    ordered by best potency (ascending nM) and `{mol_id: best_potency_nm}`.
    """
    by_ik, by_ik14, by_name = broad_lookups
    ctrl_names = {c.strip().lower() for c in reference_controls}
    best_nm_by_mol: dict[str, float] = {}
    for a in activities:
        mid = str(a["molecule_chembl_id"])
        val = float(a["standard_value_nm"])
        if mid not in best_nm_by_mol or val < best_nm_by_mol[mid]:
            best_nm_by_mol[mid] = val

    clean_best_nm: dict[str, float] = {}
    for mid, best_nm in best_nm_by_mol.items():
        mol = molecules_by_id.get(mid)
        if mol is None:
            continue
        ik = str(mol.get("standard_inchi_key") or "").strip().upper()
        pname = str(mol.get("pref_name") or "").strip()
        pname_l = pname.lower()
        broad = by_ik.get(ik) or (by_ik14.get(ik[:14]) if len(ik) >= 14 else None) or by_name.get(pname_l) or {}
        if pname_l in ctrl_names or str(broad.get("broad_pert_iname") or "").strip().lower() in ctrl_names:
            continue
        passed, _, _ = screen_compound_rdkit_and_route({**mol, **broad})
        if passed:
            clean_best_nm[mid] = best_nm

    ordered = [m for m, _ in sorted(clean_best_nm.items(), key=lambda kv: (kv[1], kv[0]))]
    return ordered, clean_best_nm


def filter_potent_chembl_activities(
    raw_activities: Sequence[dict[str, Any]],
    max_nm: float = 1000.0,
    assay_meta_by_id: dict[str, dict[str, Any]] | None = None,
) -> list[dict[str, Any]]:
    """
    Pure deterministic Blocker 9 bioactivity filter:
      - Keeps `standard_type in {'Ki', 'IC50', 'Kd'}`, `standard_units == 'nM'`,
        `0 < standard_value <= max_nm`, `standard_relation in {'=', '<', '<='}`.
      - NEVER drops left-censored potent hits (`'<'` / `'<='`) just because `pchembl_value` is None!
      - Tags `is_left_censored = (standard_relation in {'<', '<='})` and computes
        `effective_pchembl = pchembl_value` (if present) else `9.0 - log10(standard_value)`.
    """
    cleaned: list[dict[str, Any]] = []
    for a in raw_activities:
        stype = str(a.get("standard_type") or "").strip()
        sunits = str(a.get("standard_units") or "").strip()
        srel = str(a.get("standard_relation") or "").strip()
        if stype not in VALID_BIOACTIVITY_TYPES or sunits != "nM" or srel not in VALID_POTENT_RELATIONS:
            continue
        try:
            sval = float(a.get("standard_value"))
        except (TypeError, ValueError):
            continue
        if not np.isfinite(sval) or sval <= 0.0 or sval > max_nm:
            continue

        is_left = srel in ("<", "<=")
        raw_pchembl = a.get("pchembl_value")
        try:
            pchembl_val = float(raw_pchembl) if raw_pchembl is not None else np.nan
        except (TypeError, ValueError):
            pchembl_val = np.nan

        # Gate V2 HB-5 #7: derive min pChEMBL dynamically from max_nm (e.g., 1000 nM -> 6.0; 10000 nM -> 5.0)
        min_pchembl = 9.0 - math.log10(max(float(max_nm), 1e-6)) - 1e-6
        eff_pchembl = pchembl_val if np.isfinite(pchembl_val) else (9.0 - math.log10(sval))
        if (not is_left) and eff_pchembl < min_pchembl:
            continue

        mol_id = str(a.get("molecule_chembl_id") or "").strip()
        tgt_id = str(a.get("target_chembl_id") or "").strip()
        if not mol_id:
            continue

        assay_type = _clean_opt_str(a.get("assay_type"))
        assay_type_u = assay_type.upper() if assay_type else None
        assay_id = _clean_opt_str(a.get("assay_chembl_id"))
        doc_id = _clean_opt_str(a.get("document_chembl_id"))
        assay_desc = _clean_opt_str(a.get("assay_description"))
        is_unk_origin = bool(assay_desc and "unknown origin" in assay_desc.lower())
        meta_map = load_chembl_assay_bao_cache() if assay_meta_by_id is None else assay_meta_by_id
        ameta = meta_map.get(assay_id, {}) if assay_id else {}
        bao_fmt = _clean_opt_str(a.get("bao_format")) or _clean_opt_str(ameta.get("bao_format"))
        assay_cell = _clean_opt_str(a.get("assay_cell_type")) or _clean_opt_str(ameta.get("assay_cell_type"))
        meta_desc = _clean_opt_str(ameta.get("description"))
        full_desc = meta_desc if (meta_desc and (not assay_desc or len(meta_desc) >= len(assay_desc))) else assay_desc
        is_cell_pd = (
            is_intact_cell_indirect_pd_assay(bao_fmt, full_desc, assay_cell)
            if (assay_type_u == "B" or assay_type_u is None)
            else False
        )

        cleaned.append(
            {
                "molecule_chembl_id": mol_id,
                "target_chembl_id": tgt_id,
                "standard_type": stype,
                "standard_relation": srel,
                "standard_value_nm": sval,
                "pchembl_value": pchembl_val,
                "effective_pchembl": float(eff_pchembl),
                "is_left_censored": bool(is_left),
                "assay_type": assay_type_u,
                "assay_chembl_id": assay_id,
                "document_chembl_id": doc_id,
                "assay_description": assay_desc,
                "is_unknown_origin_assay": is_unk_origin,
                "bao_format": bao_fmt,
                "assay_cell_type": assay_cell,
                "is_intact_cell_pd_assay": bool(is_cell_pd),
            }
        )
    return cleaned


def fetch_chembl_molecules_batch(
    molecule_chembl_ids: Sequence[str],
    cache_dir: Path = CACHE_DIR / "chembl",
    allow_network: bool = True,
) -> dict[str, dict[str, Any]]:
    """
    Fetch ChEMBL-primary clinical phase (`max_phase`, `first_approval`), route flags
    (`oral`, `parenteral`, `topical`, `inorganic_flag`), SMILES, and standardized `InChIKey`
    for a batch of `molecule_chembl_id`s (disk-cached per molecule).
    """
    uniq = sorted({str(m).strip() for m in molecule_chembl_ids if m and str(m).strip()})
    mol_dir = cache_dir / "molecules"
    mol_dir.mkdir(parents=True, exist_ok=True)

    out: dict[str, dict[str, Any]] = {}
    missing: list[str] = []
    for mid in uniq:
        p = mol_dir / f"{mid}.json"
        if p.exists():
            out[mid] = json.loads(p.read_text(encoding="utf-8"))
        else:
            missing.append(mid)

    if missing and allow_network:
        for start in range(0, len(missing), 40):
            chunk = missing[start : start + 40]
            payload = _http_get_json_with_retry(
                f"{CHEMBL_API_BASE}/molecule.json",
                params={"molecule_chembl_id__in": ",".join(chunk), "limit": 100},
                timeout=60,
            )
            for m in payload.get("molecules", []):
                mid = str(m.get("molecule_chembl_id") or "").strip()
                if not mid:
                    continue
                structs = m.get("molecule_structures") or {}
                rec = {
                    "molecule_chembl_id": mid,
                    "pref_name": m.get("pref_name"),
                    "max_phase": float(m["max_phase"]) if m.get("max_phase") is not None else 0.0,
                    "first_approval": int(m["first_approval"]) if m.get("first_approval") is not None else None,
                    "molecule_type": m.get("molecule_type"),
                    "oral": bool(m.get("oral")),
                    "parenteral": bool(m.get("parenteral")),
                    "topical": bool(m.get("topical")),
                    "withdrawn_flag": bool(m.get("withdrawn_flag")),
                    "inorganic_flag": int(m.get("inorganic_flag") or 0),
                    "canonical_smiles": structs.get("canonical_smiles"),
                    "standard_inchi_key": structs.get("standard_inchi_key"),
                }
                (mol_dir / f"{mid}.json").write_text(json.dumps(rec), encoding="utf-8")
                out[mid] = rec
    return out


def load_broad_hub_secondary_metadata(
    drugs_tsv: Path,
    samples_tsv: Path,
) -> tuple[dict[str, dict[str, Any]], dict[str, dict[str, Any]], dict[str, dict[str, Any]]]:
    """
    Load Broad Repurposing Hub (`20200324`) strictly as secondary metadata indexed by:
      1. Exact 27-char `InChIKey`
      2. 14-char `InChIKey` connectivity block (stereo/salt-invariant fallback)
      3. Lowercased `pert_iname`.
    """
    drugs = pd.read_csv(drugs_tsv, sep="\t", comment="!", low_memory=False)
    samples = pd.read_csv(samples_tsv, sep="\t", comment="!", low_memory=False)

    merged = samples[["pert_iname", "InChIKey", "smiles", "pubchem_cid"]].drop_duplicates(
        subset=["pert_iname", "InChIKey"]
    ).merge(drugs, on="pert_iname", how="left")

    by_ik: dict[str, dict[str, Any]] = {}
    by_ik14: dict[str, dict[str, Any]] = {}
    by_name: dict[str, dict[str, Any]] = {}

    for _, r in drugs.iterrows():
        pname_clean = _clean_opt_str(r.get("pert_iname"))
        if pname_clean:
            by_name[pname_clean.lower()] = {
                "broad_pert_iname": pname_clean,
                "broad_clinical_phase_2020": _clean_opt_str(r.get("clinical_phase")),
                "broad_moa": _clean_opt_str(r.get("moa")),
                "broad_target": _clean_opt_str(r.get("target")),
                "broad_disease_area": _clean_opt_str(r.get("disease_area")),
                "broad_indication": _clean_opt_str(r.get("indication")),
            }

    for _, r in merged.iterrows():
        ik_raw = _clean_opt_str(r.get("InChIKey"))
        ik = ik_raw.upper() if ik_raw else ""
        info = {
            "broad_pert_iname": _clean_opt_str(r.get("pert_iname")),
            "broad_clinical_phase_2020": _clean_opt_str(r.get("clinical_phase")),
            "broad_moa": _clean_opt_str(r.get("moa")),
            "broad_target": _clean_opt_str(r.get("target")),
            "broad_disease_area": _clean_opt_str(r.get("disease_area")),
            "broad_indication": _clean_opt_str(r.get("indication")),
        }
        if len(ik) >= 14:
            by_ik.setdefault(ik, info)
            by_ik14.setdefault(ik[:14], info)
    return by_ik, by_ik14, by_name


def screen_compound_rdkit_and_route(
    compound: dict[str, Any],
) -> tuple[bool, list[str], dict[str, Any]]:
    """
    Deterministic Blocker 9 pre-cleaning check on a single compound record.
    Returns `(passed, exclusion_reasons, descriptors)`:
      1. Invalid/missing SMILES
      2. Non-systemic / topical-only route
      3. Veterinary / agricultural / pesticide screen
      4. Inorganic / non-organic elements outside `{C, H, N, O, S, P, F, Cl, Br, I}`
         (evaluated on the desalted largest organic fragment; requires `>= 1` Carbon atom!)
      5. RDKit PAINS structural alert (`FilterCatalog.PAINS`).
    """
    reasons: list[str] = []
    desc: dict[str, Any] = {
        "mw": np.nan,
        "alogp": np.nan,
        "tpsa": np.nan,
        "hbd": np.nan,
        "hba": np.nan,
        "lipinski_violations": np.nan,
        "pains_alert_name": None,
        "brenk_alerts": None,
    }

    # Route / topical-only screen
    topical = bool(compound.get("topical", False))
    oral = bool(compound.get("oral", False))
    parenteral = bool(compound.get("parenteral", False))
    text_blob = " ".join(
        str(compound.get(k) or "")
        for k in ("pref_name", "broad_indication", "broad_moa", "broad_disease_area")
    ).lower()

    if (topical and not oral and not parenteral) or any(kw in text_blob for kw in _TOPICAL_ONLY_KEYWORDS):
        reasons.append("non_systemic_topical_only")

    if any(kw in text_blob for kw in _VET_AG_KEYWORDS):
        reasons.append("veterinary_or_agricultural")

    if int(compound.get("inorganic_flag") or 0) == 1:
        reasons.append("chembl_inorganic_flag")

    smiles = compound.get("canonical_smiles")
    if not smiles or not isinstance(smiles, str) or not smiles.strip():
        reasons.append("missing_smiles")
        return False, reasons, desc

    # Suppress noisy RDKit C++ stderr info messages while strictly checking None
    RDLogger.DisableLog("rdApp.*")
    try:
        mol = Chem.MolFromSmiles(smiles.strip())
        if mol is None:
            reasons.append("invalid_smiles")
            return False, reasons, desc
        # Desalt to largest fragment so simple HCl/Na+ counterions do not trigger false exclusions,
        # while checking ALL atoms of the parent molecule strictly against ALLOWED_ORGANIC_ELEMENTS
        parent = _LARGEST_FRAG.choose(mol)
    finally:
        RDLogger.EnableLog("rdApp.*")
    atoms = [a.GetSymbol() for a in parent.GetAtoms()]
    disallowed = sorted({sym for sym in atoms if sym not in ALLOWED_ORGANIC_ELEMENTS})
    if "C" not in atoms or disallowed:
        reasons.append(f"non_organic_elements:{','.join(disallowed) if disallowed else 'no_carbon'}")

    # RDKit PAINS structural alert check (hard exclusion)
    pains_entry = _PAINS_CATALOG.GetFirstMatch(parent)
    if pains_entry is not None:
        pname = pains_entry.GetDescription()
        desc["pains_alert_name"] = pname
        reasons.append(f"rdkit_pains_alert:{pname}")

    # Gate V3 HB-V3-1: RDKit BRENK structural alert audit (persisted & used in clinical_caveat_flag)
    brenk_matches = sorted({entry.GetDescription() for entry in _BRENK_CATALOG.GetMatches(parent)})
    if brenk_matches:
        desc["brenk_alerts"] = ";".join(brenk_matches)

    # Physicochemical descriptors on parent fragment
    mw = float(Descriptors.MolWt(parent))
    logp = float(Descriptors.MolLogP(parent))
    tpsa = float(Descriptors.TPSA(parent))
    hbd = int(Descriptors.NumHDonors(parent))
    hba = int(Descriptors.NumHAcceptors(parent))
    lip_viol = int(mw > 500.0) + int(logp > 5.0) + int(hbd > 5) + int(hba > 10)
    desc.update(
        {
            "mw": mw,
            "alogp": logp,
            "tpsa": tpsa,
            "hbd": hbd,
            "hba": hba,
            "lipinski_violations": lip_viol,
        }
    )
    return len(reasons) == 0, reasons, desc


def compute_chembl_10x_kinome_selectivity(
    compound_id: str,
    primary_target_chembl_id: str,
    primary_potency_nm: float,
    kinase_activity_table: Sequence[dict[str, Any]],
) -> dict[str, Any]:
    """
    Compute ChEMBL 10x kinome selectivity ratio for a compound:
      - `n_offtarget_kinases_within_10x`: count of distinct off-target human kinases
        (`target_chembl_id != primary_target_chembl_id`) with potent bioactivity
        `<= 10.0 * primary_potency_nm` (including left-censored potent hits!).
      - `selectivity_ratio_10x = 1.0 / (1.0 + n_offtarget_kinases_within_10x)`.
    """
    cutoff = 10.0 * float(primary_potency_nm)
    off_targets: set[str] = set()
    all_targets_tested: set[str] = set()

    for rec in kinase_activity_table:
        if rec.get("molecule_chembl_id") != compound_id:
            continue
        tid = str(rec.get("target_chembl_id") or "")
        if not tid:
            continue
        all_targets_tested.add(tid)
        if tid == primary_target_chembl_id:
            continue
        if float(rec["standard_value_nm"]) <= cutoff:
            off_targets.add(tid)

    n_off = len(off_targets)
    ratio = 1.0 / float(1 + n_off)
    tier = (
        "selective_0_offtargets"
        if n_off == 0
        else ("moderate_1_to_5_offtargets" if n_off <= 5 else "promiscuous_gt_5_offtargets")
    )
    return {
        "n_kinome_targets_potent_in_chembl": len(all_targets_tested),
        "n_offtarget_kinases_within_10x": n_off,
        "selectivity_ratio_10x": ratio,
        "selectivity_tier": tier,
    }


def classify_moa_and_clinical_caveats(
    pref_name: str | None,
    broad_moa: str | None,
    assay_type: str | None,
    n_distinct_docs: int,
    is_unknown_origin_assay: bool,
    brenk_alerts: str | None,
    is_intact_cell_pd_assay: bool = False,
) -> tuple[str, str | None, bool]:
    """
    Gate V3 HB-V3-1: Deterministic clinical provenance & chemical-caveat classifier separating
    verified direct kinase inhibitors from single-doc / unknown-origin / functional-only /
    BRENK-reactive / non-kinase-MOA ChEMBL outliers (`OLAPARIB`->CDK6, `EBASTINE`->PRKAA2,
    `DEXAMETHASONE`->IKBKB/CHUK, `CURCUMIN`->DYRK2).

    Returns `(moa_class, clinical_caveat_flag, is_demoted_caveat)`.
    """
    moa_l = (broad_moa or "").strip().lower()
    pname_l = (pref_name or "").strip().lower()

    if moa_l:
        if any(tok in moa_l for tok in _KINASE_MOA_TOKENS):
            moa_class = "kinase_moa"
        else:
            moa_class = "non_kinase_moa"
    elif pname_l and any(pname_l.endswith(stem) for stem in _KINASE_INN_STEMS):
        moa_class = "kinase_inn_stem"
    else:
        moa_class = "unannotated"

    caveats: list[str] = []
    demote = False

    if assay_type is not None and assay_type.upper() != "B":
        caveats.append("non_binding_assay_only")
        demote = True

    if is_intact_cell_pd_assay:
        caveats.append("intact_cell_pd_assay")
        demote = True

    if is_unknown_origin_assay:
        caveats.append("unknown_origin_assay")
        # ChEMBL boilerplate appends "(unknown origin)" when recombinant enzyme host is omitted
        # even for verified direct kinase inhibitors (e.g., TRILACICLIB/DALPICICLIB/DINACICLIB);
        # demote unknown-origin assays whenever the compound lacks verified kinase MOA/INN identity.
        if moa_class not in ("kinase_moa", "kinase_inn_stem"):
            demote = True

    if moa_class == "non_kinase_moa":
        caveats.append("non_kinase_broad_moa")
        demote = True

    if brenk_alerts:
        caveats.append("brenk_alert")
        alert_set = {x.strip() for x in brenk_alerts.split(";") if x.strip()}
        # Pan-assay reactive motifs (e.g., curcumin beta-keto/anhydride, polyene, acyclic_C=C-O)
        # OR any BRENK alert on a non-kinase/unannotated compound trigger demotion;
        # curated kinase inhibitors (e.g., DINACICLIB N-oxide, covalent EGFR inhibitors) stay tagged but verified.
        if (alert_set & _PAN_ASSAY_BRENK_MOTIFS) or moa_class not in ("kinase_moa", "kinase_inn_stem"):
            demote = True

    if n_distinct_docs == 1:
        caveats.append("single_doc_evidence")
        if moa_class not in ("kinase_moa", "kinase_inn_stem"):
            demote = True

    flag_str = ";".join(caveats) if caveats else None
    return moa_class, flag_str, bool(demote)


def assemble_q3b_druggability_tables(
    activities: Sequence[dict[str, Any]],
    molecules_by_id: dict[str, dict[str, Any]],
    broad_lookups: tuple[dict[str, dict[str, Any]], dict[str, dict[str, Any]], dict[str, dict[str, Any]]],
    target_to_kinase_name: dict[str, str],
    all_kinome_activities: Sequence[dict[str, Any]] | None = None,
    audited_molecule_ids: set[str] | None = None,
    reference_controls: Sequence[str] = CLINICAL_POSITIVE_CONTROLS,
    out_reference_controls_csv: Path | None = None,
    assay_meta_by_id: dict[str, dict[str, Any]] | None = None,
) -> dict[str, pl.DataFrame]:
    """
    Build clean Q3b druggability tables enforcing ALL Blocker 9, Gate V2 HB-5A, and Gate V3 HB-V3-1 contracts:
      - ChEMBL (`max_phase`, `first_approval`, `InChIKey`) is PRIMARY; Broad `20200324`
        is strictly left-joined as secondary MOA/indication metadata.
      - Aggregates per `(molecule_chembl_id, target_chembl_id)` preferring direct binding
        (`assay_type == 'B'`) over functional (`'F'`) assays, counting `n_distinct_docs`
        & `n_distinct_binding_docs`, and persisting `assay_type`, `assay_chembl_id`,
        `document_chembl_id`, `is_unknown_origin_assay`, and RDKit `brenk_alerts`.
      - Computes deterministic `moa_class`, `clinical_caveat_flag`, and `is_demoted_caveat`
        so single-doc / unknown-origin / functional-only / BRENK-reactive / non-kinase-MOA
        outliers CANNOT outrank verified direct kinase inhibitors.
      - Runs deterministic RDKit + route/vet/inorganic/PAINS screening, logging every
        exclusion into `excluded_compounds_log`.
      - When `audited_molecule_ids` is provided, stamps unqueried molecules
        `selectivity_audited=False`, `n_offtarget_kinases_within_10x=None`,
        `selectivity_ratio_10x=None`, `selectivity_tier='not_audited'`, and sorts them
        strictly BELOW audited molecules (`nulls_last=True`).
      - Quarantines clinical positive controls (`lapatinib`, `tucatinib`, `capivasertib`,
        `inavolisib`, `palbociclib`, `alpelisib`) separately into `reference_controls`
        (optionally saving `data/processed/reference_controls.csv`).
    """
    by_ik, by_ik14, by_name = broad_lookups
    ctrl_names = {c.strip().lower() for c in reference_controls}
    kinome_pool = activities if all_kinome_activities is None else all_kinome_activities

    # Group all potent activities per (molecule_chembl_id, target_chembl_id) to track provenance & prefer assay_type == 'B'
    acts_by_pair: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for a in activities:
        key = (a["molecule_chembl_id"], a["target_chembl_id"])
        acts_by_pair.setdefault(key, []).append(a)

    best_by_pair: dict[tuple[str, str], tuple[dict[str, Any], int, int, bool]] = {}
    for key, pair_acts in acts_by_pair.items():
        all_docs = {str(x["document_chembl_id"]) for x in pair_acts if x.get("document_chembl_id")}
        b_acts = [x for x in pair_acts if str(x.get("assay_type") or "").upper() == "B"]
        b_docs = {str(x["document_chembl_id"]) for x in b_acts if x.get("document_chembl_id")}

        # Prefer direct biochemical/binding (`assay_type == 'B'`) pool whenever present;
        # within pool prefer NON-intact-cell-PD assays FIRST (so cell-free BAO_0000357
        # assays always outrank intact-cell Western blots even when ChEMBL writes
        # "(unknown origin)"), then non-unknown-origin assays, then lowest potency nM!
        meta_map = load_chembl_assay_bao_cache() if assay_meta_by_id is None else assay_meta_by_id
        for _x in pair_acts:
            if "is_intact_cell_pd_assay" not in _x:
                _aid = _clean_opt_str(_x.get("assay_chembl_id"))
                _am = meta_map.get(_aid, {}) if _aid else {}
                _bf = _clean_opt_str(_x.get("bao_format")) or _clean_opt_str(_am.get("bao_format"))
                _ct = _clean_opt_str(_x.get("assay_cell_type")) or _clean_opt_str(_am.get("assay_cell_type"))
                _md = _clean_opt_str(_am.get("description"))
                _ad = _clean_opt_str(_x.get("assay_description"))
                _fd = _md if (_md and (not _ad or len(_md) >= len(_ad))) else _ad
                _x["bao_format"] = _bf
                _x["is_intact_cell_pd_assay"] = (
                    is_intact_cell_indirect_pd_assay(_bf, _fd, _ct)
                    if str(_x.get("assay_type") or "B").upper() == "B"
                    else False
                )

        pool = b_acts if b_acts else pair_acts
        biochem_only = [x for x in pool if not bool(x.get("is_intact_cell_pd_assay", False))]
        biochem_pool = biochem_only if biochem_only else pool
        known_origin_pool = [x for x in biochem_pool if not bool(x.get("is_unknown_origin_assay", False))]
        rep_pool = known_origin_pool if known_origin_pool else biochem_pool
        best_act = min(rep_pool, key=lambda x: (float(x["standard_value_nm"]), str(x.get("assay_chembl_id") or "")))
        is_unk = bool(best_act.get("is_unknown_origin_assay", False)) or (
            all(bool(x.get("is_unknown_origin_assay", False)) for x in biochem_pool)
        )
        best_by_pair[key] = (best_act, len(all_docs), len(b_docs), is_unk)

    clean_rows: list[dict[str, Any]] = []
    ctrl_rows: list[dict[str, Any]] = []
    excl_rows: list[dict[str, Any]] = []

    for (mid, tid), (act, n_docs, n_b_docs, is_unk_origin) in sorted(best_by_pair.items()):
        mol = molecules_by_id.get(mid)
        if mol is None:
            excl_rows.append(
                {
                    "molecule_chembl_id": mid,
                    "pref_name": None,
                    "target_chembl_id": tid,
                    "exclusion_reasons": "missing_chembl_molecule_record",
                }
            )
            continue

        ik = str(mol.get("standard_inchi_key") or "").strip().upper()
        pname = str(mol.get("pref_name") or "").strip()
        pname_l = pname.lower()

        # Left-join Broad 20200324 secondary metadata (exact IK -> 14-char IK -> name)
        broad = by_ik.get(ik) or (by_ik14.get(ik[:14]) if len(ik) >= 14 else None) or by_name.get(pname_l) or {}

        merged_mol = {**mol, **broad}
        passed, reasons, desc = screen_compound_rdkit_and_route(merged_mol)
        if not passed:
            excl_rows.append(
                {
                    "molecule_chembl_id": mid,
                    "pref_name": pname or None,
                    "target_chembl_id": tid,
                    "exclusion_reasons": ";".join(reasons),
                }
            )
            continue

        # Gate V2 HB-5A: NEVER stamp unqueried molecules as `selective_0_offtargets` (1.0)!
        is_audited = audited_molecule_ids is None or (mid in audited_molecule_ids)
        if is_audited:
            sel = compute_chembl_10x_kinome_selectivity(
                compound_id=mid,
                primary_target_chembl_id=tid,
                primary_potency_nm=act["standard_value_nm"],
                kinase_activity_table=kinome_pool,
            )
            n_off_val: int | None = int(sel["n_offtarget_kinases_within_10x"])
            ratio_val: float | None = float(sel["selectivity_ratio_10x"])
            tier_val: str = str(sel["selectivity_tier"])
        else:
            n_off_val = None
            ratio_val = None
            tier_val = "not_audited"

        assay_type_val = _clean_opt_str(act.get("assay_type"))
        assay_type_u = assay_type_val.upper() if assay_type_val else None
        is_cell_pd_val = bool(act.get("is_intact_cell_pd_assay", False))
        bao_fmt_val = _clean_opt_str(act.get("bao_format"))
        moa_class, caveat_flag, is_demoted = classify_moa_and_clinical_caveats(
            pref_name=pname or None,
            broad_moa=broad.get("broad_moa"),
            assay_type=assay_type_u,
            n_distinct_docs=n_docs,
            is_unknown_origin_assay=is_unk_origin,
            brenk_alerts=desc.get("brenk_alerts"),
            is_intact_cell_pd_assay=is_cell_pd_val,
        )

        is_ctrl = pname_l in ctrl_names or str(broad.get("broad_pert_iname") or "").strip().lower() in ctrl_names
        rec = {
            "kinase_name": target_to_kinase_name.get(tid, tid),
            "target_chembl_id": tid,
            "molecule_chembl_id": mid,
            "pref_name": pname or None,
            "standard_inchi_key": ik or None,
            "chembl_max_phase": float(mol.get("max_phase") or 0.0),
            "chembl_first_approval": mol.get("first_approval"),
            "withdrawn_flag": bool(mol.get("withdrawn_flag", False)),
            "standard_type": act["standard_type"],
            "standard_relation": act["standard_relation"],
            "best_potency_nm": float(act["standard_value_nm"]),
            "effective_pchembl": float(act["effective_pchembl"]),
            "is_left_censored": bool(act["is_left_censored"]),
            "assay_type": assay_type_u,
            "bao_format": bao_fmt_val,
            "is_intact_cell_pd_assay": is_cell_pd_val,
            "assay_chembl_id": _clean_opt_str(act.get("assay_chembl_id")),
            "document_chembl_id": _clean_opt_str(act.get("document_chembl_id")),
            "n_distinct_docs": int(n_docs),
            "n_distinct_binding_docs": int(n_b_docs),
            "is_unknown_origin_assay": bool(is_unk_origin),
            "brenk_alerts": desc.get("brenk_alerts"),
            "moa_class": moa_class,
            "clinical_caveat_flag": caveat_flag,
            "is_demoted_caveat": bool(is_demoted),
            "selectivity_audited": bool(is_audited),
            "n_offtarget_kinases_within_10x": n_off_val,
            "selectivity_ratio_10x": ratio_val,
            "selectivity_tier": tier_val,
            "mw": float(desc["mw"]),
            "alogp": float(desc["alogp"]),
            "tpsa": float(desc["tpsa"]),
            "lipinski_violations": int(desc["lipinski_violations"]),
            "broad_clinical_phase_2020": broad.get("broad_clinical_phase_2020"),
            "broad_moa": broad.get("broad_moa"),
            "broad_indication": broad.get("broad_indication"),
            "is_clinical_positive_control": bool(is_ctrl),
        }
        if is_ctrl:
            ctrl_rows.append(rec)
        else:
            clean_rows.append(rec)

    main_schema = {
        "kinase_name": pl.Utf8,
        "target_chembl_id": pl.Utf8,
        "molecule_chembl_id": pl.Utf8,
        "pref_name": pl.Utf8,
        "standard_inchi_key": pl.Utf8,
        "chembl_max_phase": pl.Float64,
        "chembl_first_approval": pl.Int32,
        "withdrawn_flag": pl.Boolean,
        "standard_type": pl.Utf8,
        "standard_relation": pl.Utf8,
        "best_potency_nm": pl.Float64,
        "effective_pchembl": pl.Float64,
        "is_left_censored": pl.Boolean,
        "assay_type": pl.Utf8,
        "bao_format": pl.Utf8,
        "is_intact_cell_pd_assay": pl.Boolean,
        "assay_chembl_id": pl.Utf8,
        "document_chembl_id": pl.Utf8,
        "n_distinct_docs": pl.Int32,
        "n_distinct_binding_docs": pl.Int32,
        "is_unknown_origin_assay": pl.Boolean,
        "brenk_alerts": pl.Utf8,
        "moa_class": pl.Utf8,
        "clinical_caveat_flag": pl.Utf8,
        "is_demoted_caveat": pl.Boolean,
        "selectivity_audited": pl.Boolean,
        "n_offtarget_kinases_within_10x": pl.Int32,
        "selectivity_ratio_10x": pl.Float64,
        "selectivity_tier": pl.Utf8,
        "mw": pl.Float64,
        "alogp": pl.Float64,
        "tpsa": pl.Float64,
        "lipinski_violations": pl.Int32,
        "broad_clinical_phase_2020": pl.Utf8,
        "broad_moa": pl.Utf8,
        "broad_indication": pl.Utf8,
        "is_clinical_positive_control": pl.Boolean,
    }
    excl_schema = {
        "molecule_chembl_id": pl.Utf8,
        "pref_name": pl.Utf8,
        "target_chembl_id": pl.Utf8,
        "exclusion_reasons": pl.Utf8,
    }

    cand_df = pl.DataFrame(clean_rows, schema=main_schema).sort(
        ["is_demoted_caveat", "selectivity_audited", "chembl_max_phase", "selectivity_ratio_10x", "best_potency_nm"],
        descending=[False, True, True, True, False],
        nulls_last=True,
    )
    ctrl_df = pl.DataFrame(ctrl_rows, schema=main_schema).sort("pref_name")
    excl_df = pl.DataFrame(excl_rows, schema=excl_schema)

    if out_reference_controls_csv is not None and ctrl_df.height > 0:
        out_reference_controls_csv.parent.mkdir(parents=True, exist_ok=True)
        ctrl_df.write_csv(out_reference_controls_csv)

    return {
        "candidate_compounds": cand_df,
        "reference_controls": ctrl_df,
        "excluded_compounds_log": excl_df,
    }


def build_reference_controls_csv(
    broad_drugs_tsv: Path,
    broad_samples_tsv: Path,
    out_csv: Path = PROCESSED_DIR / "reference_controls.csv",
    cache_dir: Path = CACHE_DIR / "chembl",
    allow_network: bool = True,
) -> pl.DataFrame:
    """
    Build and pin `data/processed/reference_controls.csv` for all 6 breast cancer clinical
    positive controls (`lapatinib`, `tucatinib`, `capivasertib`, `inavolisib`, `palbociclib`,
    `alpelisib`) using ChEMBL as primary clinical phase source + Broad `20200324` left-join.
    """
    by_ik, by_ik14, by_name = load_broad_hub_secondary_metadata(broad_drugs_tsv, broad_samples_tsv)
    rows: list[dict[str, Any]] = []
    for name in CLINICAL_POSITIVE_CONTROLS:
        cf = cache_dir / f"control_{name}.json"
        payload = _chembl_get_json_cached(
            "molecule.json",
            params={"pref_name__iexact": name.upper(), "limit": 5},
            cache_file=cf,
            allow_network=allow_network,
        )
        mols = payload.get("molecules", [])
        m0 = mols[0] if mols else {}
        structs = m0.get("molecule_structures") or {}
        ik = str(structs.get("standard_inchi_key") or "").strip().upper()
        broad = by_ik.get(ik) or (by_ik14.get(ik[:14]) if len(ik) >= 14 else None) or by_name.get(name) or {}
        rows.append(
            {
                "control_name": name,
                "molecule_chembl_id": m0.get("molecule_chembl_id"),
                "pref_name": m0.get("pref_name") or name.upper(),
                "standard_inchi_key": ik or None,
                "canonical_smiles": structs.get("canonical_smiles"),
                "chembl_max_phase": float(m0["max_phase"]) if m0.get("max_phase") is not None else np.nan,
                "chembl_first_approval": int(m0["first_approval"]) if m0.get("first_approval") is not None else None,
                "withdrawn_flag": bool(m0.get("withdrawn_flag", False)),
                "oral": bool(m0.get("oral", False)),
                "broad_clinical_phase_2020": _clean_opt_str(broad.get("broad_clinical_phase_2020")),
                "broad_moa": _clean_opt_str(broad.get("broad_moa")),
                "broad_indication": _clean_opt_str(broad.get("broad_indication")),
            }
        )
    df = pl.DataFrame(
        rows,
        schema={
            "control_name": pl.Utf8,
            "molecule_chembl_id": pl.Utf8,
            "pref_name": pl.Utf8,
            "standard_inchi_key": pl.Utf8,
            "canonical_smiles": pl.Utf8,
            "chembl_max_phase": pl.Float64,
            "chembl_first_approval": pl.Int32,
            "withdrawn_flag": pl.Boolean,
            "oral": pl.Boolean,
            "broad_clinical_phase_2020": pl.Utf8,
            "broad_moa": pl.Utf8,
            "broad_indication": pl.Utf8,
        },
    )
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    df.write_csv(out_csv)
    return df
