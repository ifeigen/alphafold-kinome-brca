# Project Updates & Live Roadmap — `alphafold-kinome-brca`

## Live Plain-English Roadmap Table

| Stage / Step | Maps To | What It Does (Plain English) | Key Output | Status |
|---|---|---|---|---|
| **Stage 1: Triage & Problem Statement** | `Q1–Q3` | Verify all 5 primary sources live, test ID overlap/plex metadata, and lock testable `Q1–Q3`, leakage controls & covariate discipline. | `problem-statement.md` | **DONE ✅** |
| **Stage 2: Literature Review & Repo Init** | `Q1–Q3` | Deep open-API literature review (`AFK` preprint DOI `10.64898/2026.12.10.772706`, `CPTAC-BRCA`, `Johnson 2023`, `DepMap` confounding, competing benchmarks) + `git init` (`1675064`). | `deep-research-result.md` | **DONE ✅** |
| **Stage 3: Pipeline Plan → Gate `V1`** | `Q1–Q3` | Hardened `plan.md` resolving all 9 Gate `V1` blockers & 6 warnings; **Gate `V1` `GO` at `5cdfed9`** merged into `main`. | `plan.md` | **DONE ✅** *(Gate `V1` `GO` `5cdfed9`)* |
| **Stage 4: Data Curation** | `Q1–Q3` | Built `Python 3.13.5` `.venv` (all binary wheels verified), portable `scripts/fetch_data.py`, and pinned **24/27** primary artifacts via SHA-256 (added `Johnson 2023` `Table S1 Data`; `AFK` 1.5 GB deferred to Qualia Max; 2 large DepMap CSVs ready for browser drop before `Slice 5`). | `data/dataset_manifest.json`, `scripts/fetch_data.py` | **DONE ✅** |
| **Stage 5: Code (Active Learning) → Gate `V2`** | `Q1–Q3` | **Slices 0–1 DONE ✅** (`src/io_harmonize.py`, `src/stream_afk.py`, `src/batch_audit.py`, `12/12` pytest green); Slices 2–6 pending before Gate `V2`. | `src/`, `tests/` | **IN PROGRESS 🔄** *(2/7 slices done; Next: Slice 2)* |
| **Stage 6: Execution (Qualia Max) → Gate `V3`** | `Q1–Q3` | Push private repo → pull `AFK 1.5 GB` via `fetch_data.py --profile qualia --full-afk` → run `make run-all` with `fsync` checkpoints → push `results/` + `repro.json` → shut down pod; halt for Gate `V3`. | `results/` | **PENDING ⏳** |
| **Stage 7: Interpretation & Visuals (`Data`)** | `Q1–Q3` | Post-run cleanup, statistical diagnostics, honest `Q1–Q3` answers, and 300 DPI `matplotlib` figures via read-only `Data` instance. | `~/lab/alphafold-kinome-brca-viz/` | **PENDING ⏳** |
| **Stage 8: Writing → Gate `V4`** | `Q1–Q3` | AMS LaTeX manuscript (0 warnings, `latex_guideline.md`), `repro.json`, live citation checks; halt for Gate `V4`. | `paper/`, `repro.json` | **PENDING ⏳** |
| **Stage 9: Publication & Dissemination** | `Q1–Q3` | Private GitHub backup → Zenodo DOI (`ORCID 0009-0007-9210-6599`) → public release & peer-level writeup. | `v1.0.0` + DOI | **PENDING ⏳** |

**Final Deliverable:** A reproducible, zero-hype audit of `AlphaFold Kinome` in human breast cancer delivering *(1)* leakage-controlled clinical deployment & Ghost-Kinase filtering rules (`Q1`), *(2)* a batch-, ischemia-, and purity-audited dark-kinome signaling map across `HER2+`, `TNBC`, and `Luminal` tumors (`Q2`), and *(3)* a growth-rate/media/library-adjusted `DepMap` essentiality & druggable kinase shortlist (`Q3`).
**Where We Are & Exact Next Step:** Stage 5 **Slices 0–1** (`12/12` pytest green, `0` warnings) are committed on `main`; moving directly into **Slice 2** (`src/pssm_johnson.py`, `src/benchmark_q1a.py`, `src/audit_q1b.py`).

---

## Milestone & Gate Log

- **`2026-12-13` — Stage 1 & Stage 2 Committed (`1675064`):**
  - 🟢 GREEN feasibility verdict verified live; locked `problem-statement.md` and live-verified `deep-research-result.md` (AFK DOI `10.64898/2026.12.10.772706`). `BTW` instantiated and monitoring.
- **`2026-12-13` — Stage 3 Completed (`2e6ec23`) → Gate `V1` `NO-GO` → Fixed & Re-Audited (`5cdfed9`) → Gate `V1` `GO` ✅:**
  - Resolved all 9 Hard Blockers and 6 Warnings on `fix/gate-v1-plan-audit` (`5cdfed9`); `Verifier` returned **`GO`** with 2 implementation notes pinned into `plan.md` (`SBK->Q52WX2`, `CHAK1->Q96QT4`, `CHAK2->Q9BX84`; `S_S`/`S_T` exact 9-flanking-position sums in `ser_thr_all_raw_matrices`).
  - Merged `fix/gate-v1-plan-audit` cleanly into `main` (`5cdfed9`) and logged **Qualia Max** as the Stage 6 full-execution target in `plan.md` §5.
- **`2026-12-13` — Stage 4 Data Curation Committed:**
  - Verified clean binary wheel install on **`Python 3.13.5`** inside repo-local `.venv` (`numpy 2.5.5`, `pandas 3.1.2`, `polars 2.2.0`, `pyarrow 26.0.1`, `scipy 1.18.1`, `statsmodels 0.15.0`, `scikit-learn 1.10.0`, `openpyxl 3.1.5`, `rdata 1.1.0`, `rdkit 2026.9.3`, `pytest 9.2.0`, `requests 2.34.2`).
  - Built portable `scripts/fetch_data.py` and verified SHA-256 hashes for **23 primary artifacts** in `data/dataset_manifest.json` (`AFK` metadata/README/LICENSE/100-row smoke slice, `brca_cptac_2020.tar.gz`, `PDC000121` phosphosite `34.10 MB` TSV [exact `NP_...` RefSeq coords verified] + sample.txt, `OmniPath`, `SIGNOR 4.0`, `PhosphoSIGNOR v1` [`26,834` rows], `GPS 6.0` `PMC10320111`, `Sugiyama 2019` `MOESM3_ESM.xlsx`, `saezlab/benchmarKIN` `hernandezData`/`hijaziData`/`cptacData`, `Johnson 2023` `MOESM4_ESM.xlsx`, `UniProt` human reviewed+isoform FASTA, `Broad Hub` drugs/samples, and `4` `DepMap 24Q4` metadata CSVs confirming `96` breast models, `53` growth-rate models [`Avana: 48`, `KY: 25`, `Humagne: 2`], and `1` duplicate `ModelCondition` row requiring deterministic tie-break).
  - Deferred full `AFK 1.5 GB` FTP CSV to Qualia Max (`--profile qualia --full-afk`); flagged the `2` large `DepMap 24Q4` matrices (`CRISPRGeneEffect.csv` `428.7 MB`, `OmicsExpressionProteinCodingGenesTPMLogp1.csv` `506.6 MB`) + optional Cloudflare/PMC-gated `Krug Table S1` for fast local browser download before streaming the compact breast Parquet subset.
- **`2026-12-13` — Stage 5 Slice 0 Committed (`8/8` pytest green, `0` warnings):**
  - Pinned `johnson2023_moesm3_table_s1_xlsx` (`Table S1 Data`) in `scripts/fetch_data.py` & `data/dataset_manifest.json` (`27` manifest entries, `24` verified locally).
  - Implemented `src/__init__.py` (`SEED = 20261213`), `src/stream_afk.py` (1-based `unp_residue_number` enforcement + `<250 MB` RAM line-by-line AFK & DepMap breast streaming), and `src/io_harmonize.py` (`CPTAC-BRCA` + `PDC000121` coordinate harmonization [`95.3%` AA-verified across `25,914` `1_1` sites; `7,221` exact PDC RefSeq; `2,755` isoform-rescued; `2,987/3,150` `2_2` cis-double sites], linear `FPKM = 2^x` & `NA -> 0.0` restoration + `4` HGNC kinase aliases [`370/372` mRNA, `258/372` protein], audited 1-to-1 `data/processed/johnson303_to_uniprot.csv` catching **3 recombinant ortholog IDs** [`CDKL5 Q3UTQ8->O76039`, `KIS Q63285->Q8TAS1`, `PINK1 E0W1I1->Q9BXM7`] → exact `K_shared = 302/303` excluding only `FAM20C`, `OmniPath` `13,343` strict open-license / NLP-stripped ground truth, `SIGNOR 4.0` + `PhosphoSIGNOR v1` delta, `GPS 6.0` `22,223` H+M S/T rows with legacy-alias + `-family` + mouse flagging, and `Sugiyama 2019` `91,925` S/T rows).
  - Verified `tests/test_io_harmonize.py`: **`8 passed in 49.03s` (`0` warnings)** against real Stage 4 files on disk.
- **`2026-12-14` — Stage 5 Slice 1 Committed (`12/12` pytest green, `0` warnings):**
  - Implemented `src/batch_audit.py` (`leek_batch_audit` PCA PC1–PC10 + Ward ARI/NMI + feature BH-FDR + `10,000`-perm $\chi^2$/Cramér's $V$, pure NumPy/SciPy unsupervised empirical-Bayes `combat_unsupervised` [`mod = None`, fitted strictly on `115` single-plex tumors across `15` single plexes with `exclude` / `average_constituent_plexes` handling of `7` multi-plex replicates], `residualize_within_subtype` with explicit `fit_mask` and `< 1e-10` float64 orthogonality, and `compute_wu2011_protein_residuals`).
  - Verified `tests/test_io_harmonize.py` + `tests/test_batch_audit.py`: **`12 passed in 61.82s` (`0` warnings)**.
