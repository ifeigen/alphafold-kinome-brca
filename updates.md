# Project Updates & Live Roadmap — `alphafold-kinome-brca`

## Live Plain-English Roadmap Table

| Stage / Step | Maps To | What It Does (Plain English) | Key Output | Status |
|---|---|---|---|---|
| **Stage 1: Triage & Problem Statement** | `Q1–Q3` | Verify all 5 primary sources live, test ID overlap/plex metadata, and lock testable `Q1–Q3`, leakage controls & covariate discipline. | `problem-statement.md` | **DONE ✅** |
| **Stage 2: Literature Review & Repo Init** | `Q1–Q3` | Deep open-API literature review (`AFK` preprint DOI `10.64898/2026.12.10.772706`, `CPTAC-BRCA`, `Johnson 2023`, `DepMap` confounding, competing benchmarks) + `git init` (`1675064`). | `deep-research-result.md` | **DONE ✅** |
| **Stage 3: Pipeline Plan → Gate `V1`** | `Q1–Q3` | Design exact circularity-controlled `Q1a–Q1c`, `Leek et al.` `Q2a–Q2c`, and `HLTH-20177` `Q3a–Q3b` pipeline + Active Learning slices & `3.8 GiB` streaming RAM budget (hardened on `fix/gate-v1-plan-audit`). | `plan.md` | **RE-AUDIT 🔄** *(Gate `V1` `NO-GO` Fixes Ready)* |
| **Stage 4: Data Curation** | `Q1–Q3` | Pull pinned primary sources (`AFK`, `CPTAC-BRCA` + `PDC000121` `34.1 MB`, `OmniPath`/`SIGNOR 4.0`, `GPS 6.0` `PMC10320111`/`Sugiyama 2019`/`benchmarKIN`, `Johnson 2023`, `DepMap 24Q4` 6 CSVs, `ChEMBL` primary + Broad Hub) with SHA-256 manifest. | `data/dataset_manifest.json` | **PENDING ⏳** *(Blocked on Gate `V1` `GO`)* |
| **Stage 5: Code (Active Learning) → Gate `V2`** | `Q1–Q3` | Build 7 modular `src/` slices with upfront design briefs, `file:line` pointers, `Teacher` walkthroughs, `pytest` suite & `smoke` dry-run; halt for Gate `V2`. | `src/`, `tests/` | **PENDING ⏳** |
| **Stage 6: Execution → Gate `V3`** | `Q1–Q3` | Run full benchmark, `Leek et al.` batch audit, context-fusion CV, dark-kinome bootstrap, and adjusted `DepMap`/drug audit with `fsync` checkpoints; halt for Gate `V3`. | `results/` | **PENDING ⏳** |
| **Stage 7: Interpretation & Visuals (`Data`)** | `Q1–Q3` | Post-run cleanup, statistical diagnostics, honest `Q1–Q3` answers, and 300 DPI `matplotlib` figures via read-only `Data` instance. | `~/lab/alphafold-kinome-brca-viz/` | **PENDING ⏳** |
| **Stage 8: Writing → Gate `V4`** | `Q1–Q3` | AMS LaTeX manuscript (0 warnings, `latex_guideline.md`), `repro.json`, live citation checks; halt for Gate `V4`. | `paper/`, `repro.json` | **PENDING ⏳** |
| **Stage 9: Publication & Dissemination** | `Q1–Q3` | Private GitHub backup → Zenodo DOI (`ORCID 0009-0007-9210-6599`) → public release & peer-level writeup. | `v1.0.0` + DOI | **PENDING ⏳** |

**Final Deliverable:** A reproducible, zero-hype audit of `AlphaFold Kinome` in human breast cancer delivering *(1)* leakage-controlled clinical deployment & Ghost-Kinase filtering rules (`Q1`), *(2)* a batch-, ischemia-, and purity-audited dark-kinome signaling map across `HER2+`, `TNBC`, and `Luminal` tumors (`Q2`), and *(3)* a growth-rate/media/library-adjusted `DepMap` essentiality & druggable kinase shortlist (`Q3`).
**Where We Are & Exact Next Step:** All 9 Hard Blockers and 6 Warnings from Gate `V1` (`NO-GO` at `2e6ec23`) have been resolved on branch `fix/gate-v1-plan-audit`; halting now to send `git diff 2e6ec23..<NEW_SHA>` back to the **same `Verifier`** for re-audit until **`GO`** before merging to `main` and starting Stage 4.

---

## Milestone & Gate Log

- **`2026-12-13` — Stage 1 & Stage 2 Committed (`1675064`):**
  - 🟢 GREEN feasibility verdict verified live across all 5 primary sources.
  - Locked `problem-statement.md` (with `Q1a` AFK circularity check, `ESTIMATE_TUMORPURITY` verified in `data_clinical_patient.txt`, and small-sample covariate discipline for `Q2` & `Q3a`) and verified `deep-research-result.md` (AFK DOI `10.64898/2026.12.10.772706`, `OmniPath` `0` post-May 2023 PMIDs catch, `SIGNOR 4.0` `33` pairs catch, `brca_cptac_2020` stripped `RefseqProteinID` + `FPKM=0 → NA` traps).
  - `BTW` instantiated and monitoring.
- **`2026-12-13` — Stage 3 Completed (`2e6ec23`) → Gate `V1` `NO-GO` (9 Hard Blockers + 6 Warnings):**
  - Independent `Verifier` flagged 9 mechanically verified blockers (linear `FPKM=2^x` & 4 HGNC aliases, `Q1c→Q2b` within-subtype residualization + co-primary `M1`, exact *Johnson 2023* `MOESM1` `S_0`/`T_0` + `PDK1`/`PDPK1` collision + AFK-only kinases, `GPS 6.0` alias/`-family`/ortholog expansion + co-primary `Stratum 2b`/`4b`, PU/MNAR calibration decoupling, `Q1c` `Stratum 2a` primary + bi-partite CV + hub-shuffle control + `k_phospho_med_rho`, verified Stage 4 paths & 6-CSV DepMap streaming budget, Python Smyth 2004 moderated-$t$ + decoupled `W @ T_boot`, ChEMBL left-censored `<`/`<=` + `max_phase` primary + DepMap multi-library/1-to-1 `ModelCondition`/subtype rules) plus 6 warnings.
- **`2026-12-13` — Gate `V1` Fixes Committed on `fix/gate-v1-plan-audit`:**
  - Resolved all 9 Hard Blockers and 6 Warnings across `plan.md`, `problem-statement.md`, `deep-research-result.md`, and `updates.md`; awaiting re-audit from the same `Verifier` before merging to `main` and beginning Stage 4.
