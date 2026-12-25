# What AlphaFold-Kinome Sees and Leaves Unseen in Human Breast Cancer

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25524665.svg)](https://doi.org/10.5281/zenodo.25524665)

**Author:** Immanuel A. Garibaldi ([ORCID: 0009-0007-9210-6599](https://orcid.org/0009-0007-9210-6599))  
**Release:** `v1.0.2` · **Zenodo DOI:** [10.5281/zenodo.25524665](https://doi.org/10.5281/zenodo.25524665)  
**Manuscript:** [paper/main.pdf](paper/main.pdf) (`33` pages, AMS LaTeX, compiled cleanly with `0` warnings)  
**Global Random Seed:** `PYTHONHASHSEED=20261213` (`SEED = 20261213`)  
**Full-Run Provenance:** [results/repro.json](results/repro.json) (`36/36` output SHA-256 digests) · [data/dataset_manifest.json](data/dataset_manifest.json) (`31/31` dataset artifacts)

---

## Overview

More than 95% of phosphorylation sites quantified in primary human breast tumors lack an experimentally assigned upstream kinase. This repository provides a deterministic, leakage-controlled audit of **AlphaFold Kinome (`AFK`)** across five independent benchmarks: **CPTAC-BRCA** primary breast tumor proteogenomics ($n = 122$), **Johnson et al. (2023)** serine/threonine peptide-motif specificity matrices ($K_{\mathrm{shared}} = 302$ kinases), **benchmarKIN** live-cell chemical/genetic perturbations ($n = 283$), **DepMap 24Q4** CRISPR-Cas9 dependency screens ($n = 53$ breast cancer cell lines), and provenance-filtered **ChEMBL** / **Broad Drug Repurposing Hub** small-molecule bioactivities ($16{,}577$ clean entries across $25$ queried kinases).

### Headline Findings Across Three Pre-Registered Questions

1. **Q1 — Leakage-Controlled Benchmarking, Calibration Boundaries & Context Fusion**
   - **Direct substrate retrieval (`Q1a`):** Under strict site-level exclusion of GPS 6.0 and Sugiyama et al. (2019) training overlap (**`Stratum 2b`**, $672$ sites, $1{,}339$ pairs across $408$ substrate-gene clusters), `AFK` outperforms raw Johnson et al. (2023) motifs by **3.0×** in micro-AUPRC ($0.1004$ vs. $0.0336$, $\Delta = +0.0669$, 95% CI $[+0.0529, +0.0843]$) and $+24.26$ percentage points in Top-5 recall ($47.77\%$ vs. $23.51\%$; $\mathrm{MTKR} = 6.0$ vs. $19.0$), even though removing training overlap cuts `AFK`'s unstratified micro-AUPRC by $46.8\%$ ($0.1889 \to 0.1004$).
   - **Live-cell perturbations (`Stratum 4b`):** Across $283$ matched `benchmarKIN` perturbations (`hernandez` $n = 141$, `hijazi` $n = 142$) evaluated symmetrically on the $53{,}674$-site `benchmarKIN ∩ AFK` intersection, `AFK` and `Johnson_pct` reach statistical parity near chance (median AUROC $0.5198$ vs. $0.5159$, paired Wilcoxon $p = 0.371$; Pearson $r = 0.7394$, $p = 3.44 \times 10^{-50}$).
   - **Calibration, ghosts & blind spots (`Q1b`):** Out-of-training `AFK` degrades sharply across $205$ understudied dark kinases ($\mathrm{AUROC} = 0.5691$, $\mathrm{MTKR} = 85.5$), the `TKL` clade ($\mathrm{AUROC} = 0.5224$), obligate trans-docking complexes (`MTOR` $0/373$ top-10 precision; `CDK6` $1/44$; `PRKAA1` $6/145$), $-3$-primed `CSNK1` sites ($0/7$ top-10 recall), $4{,}405/24{,}424$ ($18.04\%$) uncatalogued `S/T` sites, and $216$ excluded localized `pY` sites (including `ERBB2_Y1248` and `CDK1_Y15/Y19`). Linear-FPKM expression auditing flags $26/372$ cohort ghost kinases and isolates neuronal `CAMK2A` as a $7.1\times$ `LumB` ghost cliff ($0.31\% \to 2.24\%$ Top-1). Union trust gating ($\mathrm{ETD@10} \ge 1.25 \lor P_{\mathrm{AFK}} \ge 0.25$) recovers high-precision singletons ($22.22\%$ Top-1 on rescued `Stratum 2a*` sites), while SCAR/Bayes adjustment reduces global ECE $12\text{--}22\times$ ($0.0110 \to 0.00050 / 0.00094$).
   - **Context-fusion falsification (`Q1c`):** On masked `Stratum 2a` ($1{,}292$ sites $\times$ $372$ kinases, $3{,}718$ training pairs masked), monotonic gradient boosting (`M3`) collapses **3.0×** from substrate-only CV ($0.1429$) to bi-partite substrate + kinase-family CV ($0.0478$), and $L_2$-logistic fusion (`M2`, $0.0723$) fails a $100$-shuffle kinase-context control ($p = 0.317$), establishing zero-parameter expression gating (**`M1`**, micro-AUPRC $0.0802$, micro-AUROC $0.8839$) as the optimal clinical filter.

2. **Q2 — Batch-Audited Dark-Kinome Subtype Atlas & Stability**
   - **Unsupervised batch correction (`Q2a`):** Empirical-Bayes ComBat (`mod = None`, zero subtype leakage) reduces `TMT_PLEX`-associated phosphosites **402×** ($21.13\% \to 0.053\%$ at BH-FDR $< 0.05$) while increasing biological `PAM50` signal ($42.14\% \to 48.64\%$; PC1 $R^2$ $0.495 \to 0.673$).
   - **Dark-kinome atlas & protein residualization (`Q2b`):** Across $17{,}463$ strictly dark `S/T` sites, `M1` weighted KSEA ($\tau = 0.25$, dual site-label + gene-cluster Rademacher block permutations) resolves **$106$ dual-robust kinases** across six contrasts—including a **$60$-kinase `PAM50` residual-antagonism core** spanning luminal (`CSNK1D`, `CSNK2A1/2/3`, `CDC7`, `CDK6/9`), `HER2+` (`MAPK13`, `TBK1`, `IKBKB/E`, `CHUK`), and `Basal` (`CDK1/2/5/6`) axes, $10$ understudied dark kinases ($\mathrm{omni}_n < 10$, $24$ dual-robust hits) plus residual-emergent `SRPK3`, catalytic sign reversals after Wu et al. (2011) protein residualization (`CSNK2A1/2/3`, `CDC7`, `MAPK3`), and $3\text{--}4\times$ higher specificity than Johnson et al. (2023) ($14.7\%\text{--}42.0\%$ vs. $63.3\%\text{--}83.8\%$ kinome call rates; $66$ missed + $19$ sign-inverted = $85$ total `AFK`-unique discoveries).
   - **Stability & confounders (`Q2c`):** Across $B = 1{,}000$ patient bootstraps per contrast, Top-10 Jaccard stability is high in `LumB` ($0.787$), `LumA` ($0.754$), `Basal` ($0.737$), and `NMF_HER2_I` ($0.706$), drops in small-$n$ `PAM50_Her2` ($n = 14$, Jaccard $0.455$, $40$ Tier-1 vs. $30$ demoted) and `ERBB2+` ($n = 15$, Jaccard $0.305$, $21$ Tier-1 vs. $47$ demoted), and tumor-purity adjustment inside `ERBB2+` unmasks epithelial `CDK1/2/5` and `CSNK2A1/2/3` ($\Delta Z = +3.13$ to $+5.13$).

3. **Q3 — Confounding-Adjusted Essentiality & Provenance-Filtered Druggability**
   - **DepMap 24Q4 essentiality ladder (`Q3a`):** Adjusting naive CRISPR hits for cell-line growth rate, basal culture media, screen library, and orthogonal proliferation eliminates **$25.0\%\text{--}55.6\%$** of apparent dependencies across all five subtype arms (leaving **$0/360$** discovery kinases at $\beta < 0$, $\mathrm{FDR}_{\mathrm{FL}} < 0.05$, while all four quarantined controls `ERBB2`, `ESR1`, `CDK4`, `PIK3CA` replicate strongly). **`CSNK1D`** (`P48730`) emerges as the sole strict cross-cohort nominal-$p$ convergent lead: hyper-activated in `LumA`/`LumB` tumors ($Z_{\mathrm{res}} = +6.00 / +2.83$) and suppressed in `Basal` ($-7.81$), mirrored by nominal selective essentiality in `Luminal` lines ($n = 6\text{--}7$, `Model4b` $\beta = -0.3147$, $p = 0.0009$, $\mathrm{FDR} = 0.3240$) and resistance in `TNBC` (`Model1b` $\beta = +0.2029$, $p = 0.0006$).
   - **Provenance-filtered druggability (`Q3b`):** Binding-primary (`assay_type == 'B'`), biochemical `BAO_0000219` intact-cell pharmacodynamic (PD) filtering (`124` intact-cell PD rows / `3` clinical demoted), RDKit `PAINS`/`BRENK`, and mechanism-of-action partitioning separates **$1{,}398$ verified biochemical binding rows** ($306$ clinical Phases 1–4, $63$ Phase 4; `STAUROSPORINE` pan-kinase control verified at $114\text{--}377$ off-targets across $22$ queried kinases, median $294$) from **$15{,}179$ demoted caveats** ($68$ clinical, $6$ Phase 4) including ChEMBL curation traps (`OLAPARIB`, `EBASTINE`, `DEXAMETHASONE`, `BELUMOSUDIL`, `ENTRECTINIB`, `CURCUMIN`, and `PKMYT1` inhibitor `LUNRESERTIB` auto-demoted on `CDK1` via `BAO_0000219` intact-cell `pCDK1` Western blot). Across all $25$ queried kinases, **Tier A** ($8$ kinases: `CDK6`, `CDK2`, `CHEK1` restricted strictly to `LumA`/`HER2-I`, `CDC7` with cell-free `BAO_0000357` `SIMUROSERTIB` $0.424$ nM $K_d$, `CDK9`, `MAPKAPK2` in `HER2-I` only, and `CDK1/5` with `DINACICLIB` / `CYC-065` replacing demoted `LUNRESERTIB`) matches verified selective clinical inhibitors (noting `TRILACICLIB`'s intravenous myeloprotection route and single-document ChEMBL provenance, and an upstream ChEMBL assay-description caveat on `TEGTOCICLIB`/`CDK9` `CHEMBL5736840`), **Tier B** ($14$ kinases including `CSNK1D`, `TBK1`, `IKBKB/CHUK/IKBKE`, `CSNK2A1/2/3`, `DYRK2`, `NEK2`, `PRKAA1/2`, `PRKCI/Z`) defines preclinical drug-discovery white space with zero selective approved drugs, and $3$ queried kinases (`PRKACA/B`, `PRKG1`) are suppressed in `ERBB2+`.

### Methodological Disclosures
- **AFDB `pLDDT` coverage:** Unretried EBI HTTP dropouts during full cloud execution left `afdb_plddt` populated on $6.7\%\text{--}6.9\%$ of audited sites; ordered-versus-disordered `pLDDT` claims are omitted from the manuscript and tables.
- **`Stratum 2a` masking parity:** `Q1a`/`Q1b` `Stratum 2a*` has `n_pairs_masked = 0`; site-excluded `Stratum 2b` ($n = 686$ / $672$) and masked `Q1c` `Stratum 2a` (`n_pairs_masked = 3,718`) serve as exact non-training benchmarks.
- **Peak memory:** Full cloud execution peaked at $3{,}929.25\text{ MB}$ RSS (`520.64 MB` on local Stage 6 refresh).

---

## Repository Structure

```text
alphafold-kinome-brca/
├── Makefile                    # Deterministic make targets: test, smoke, run-all
├── requirements.txt            # Pinned Python 3.12/3.13 dependencies
├── pyproject.toml              # Pytest configuration
├── scripts/
│   └── fetch_data.py           # Portable SHA-256 data curation & verification CLI
├── src/
│   ├── __init__.py             # Global SEED = 20261213
│   ├── io_harmonize.py         # CPTAC-BRCA, PDC000121, UniProt 2025_03, FPKM, ground truth
│   ├── stream_afk.py           # Line-by-line streaming for AFK 1.5 GB CSV & DepMap 24Q4
│   ├── batch_audit.py          # Leek et al. (2010) audit, unsupervised ComBat, Wu 2011 residuals
│   ├── pssm_johnson.py         # Exact Johnson et al. (2023) PSSM scorer (K_shared = 302)
│   ├── benchmark_q1a.py        # 4-stratum Q1a benchmark & benchmarKIN perturbation AUROC
│   ├── audit_q1b.py            # PU/SCAR calibration, ghost-kinase grid, failure strata, pY gap
│   ├── context_fusion_q1c.py   # Bi-partite CV, M0-M3 ladder & 100-shuffle hub control
│   ├── dark_sites_q2a.py       # Smyth (2004) moderated-t dark-site differential testing
│   ├── dark_kinome_q2b.py      # Thresholded weighted KSEA + site & Rademacher gene-block perms
│   ├── stability_q2c.py        # Decoupled patient bootstrap (B = 1,000) & confounder arms
│   ├── depmap_q3a.py           # 7-arm DepMap 24Q4 ladder (HC3 + Freedman-Lane permutations)
│   ├── druggability_q3b.py     # ChEMBL + Broad Hub + RDKit PAINS/BRENK + 471-kinase selectivity
│   └── run_pipeline.py         # End-to-end atomic-checkpoint orchestrator (--mode smoke|full)
├── tests/                      # 43 deterministic unit & integration tests (0 warnings)
├── data/
│   ├── dataset_manifest.json   # SHA-256 / MD5 manifest for all 31 raw & derived datasets
│   └── processed/              # Tracked audited maps, reference controls & breast Parquets
├── results/
│   ├── repro.json              # Full execution digests (36/36 SHA-256 verified outputs)
│   └── *.csv / *.json / *.parquet
└── paper/
    ├── main.tex                # Manuscript source
    ├── main.pdf                # Compiled 33-page manuscript (0 LaTeX/BibTeX warnings)
    ├── references.bib          # 43 live-verified citations
    └── figures/                # 6 vector TrueType PDF figures (fig1_light.pdf-fig6_light.pdf)
```

---

## Reproduction

### 1. Environment Setup (Python 3.12 / 3.13)

```bash
python3 -m venv .venv
.venv/bin/pip install --upgrade pip
.venv/bin/pip install -r requirements.txt
```

### 2. Verify Pinned Datasets (`data/dataset_manifest.json`, 31 Artifacts)

Raw archives larger than 10 MB are excluded from git tracking via `.gitignore` and fetched/verified via `scripts/fetch_data.py`:

```bash
# Fetch open programmatic sources and full 1.5 GB AlphaFold Kinome CSV
.venv/bin/python scripts/fetch_data.py --profile qualia --full-afk

# Verify SHA-256 checksums against data/dataset_manifest.json
.venv/bin/python scripts/fetch_data.py --verify-only
```

Compact pre-streamed DepMap 24Q4 breast cancer matrices (`data/processed/depmap24q4_breast_chronos.parquet`, `data/processed/depmap24q4_breast_expression_tpm_logp1.parquet`), the audited 303-kinase map (`data/processed/johnson303_to_uniprot.csv`), and quarantined clinical positive controls (`data/processed/reference_controls.csv`) are tracked directly in the repository.

### 3. Run Unit & Integration Tests (`43/43` Passing, `0` Warnings)

```bash
make test
# Equivalent to:
# PYTHONHASHSEED=20261213 .venv/bin/pytest -v tests/
```

### 4. Run Pipeline (`smoke`, Full Execution, or Stage 6 Refresh)

```bash
# Fast end-to-end smoke dry run (uses pinned 100-row AFK smoke slice)
make smoke

# Full end-to-end execution across all 7 stages (writes results/ + results/repro.json)
make run-all
# Equivalent to:
# PYTHONHASHSEED=20261213 .venv/bin/python -m src.run_pipeline --mode full

# Surgical local Stage 6 (Q3b ChEMBL druggability) refresh without re-running Stages 0-5
PYTHONHASHSEED=20261213 .venv/bin/python -m src.run_pipeline --mode full --stage6-only
```

### 5. Verify `results/repro.json` (`36/36` Output SHA-256 Digests)

```bash
python3 - <<'PY'
import hashlib, json, pathlib
repro = json.loads(pathlib.Path("results/repro.json").read_text())
manifest_sha = hashlib.sha256(pathlib.Path("data/dataset_manifest.json").read_bytes()).hexdigest()
assert manifest_sha == repro["dataset_manifest_sha256"], "Manifest SHA-256 mismatch"
outputs = repro["outputs"]
for rel, meta in outputs.items():
    p = pathlib.Path(rel)
    digest = hashlib.sha256(p.read_bytes()).hexdigest()
    assert digest == meta["sha256"] and p.stat().st_size == meta["bytes"], f"Mismatch: {rel}"
print(f"VERIFIED: {len(outputs)}/{len(outputs)} output SHA-256 digests + dataset_manifest.json")
PY
```

### 6. Recompile the Manuscript (`paper/main.pdf`)

```bash
cd paper
pdflatex -interaction=nonstopmode main.tex
bibtex main
pdflatex -interaction=nonstopmode main.tex
pdflatex -interaction=nonstopmode main.tex
```

---

## Licensing & Data Attribution

- **Original Code (`src/`, `scripts/`, `tests/`):** Released under the **MIT License**.
- **AlphaFold Kinome (`AFK`):** Predictions by Basu et al. (2026, bioRxiv DOI `10.64898/2026.12.10.772706`, EMBL-EBI AlphaFold DB) are licensed under **CC BY-NC 4.0** (non-commercial). Downstream tables and analyses derived from `AFK` predictions remain subject to **CC BY-NC 4.0** terms.
- **DepMap 24Q4 Public:** Broad Institute (2024, Figshare+ DOI `10.25452/figshare.plus.27993248`), licensed under **CC BY 4.0**.
- **ChEMBL:** EMBL-EBI (Zdrazil et al., *Nucleic Acids Research* 2024), licensed under **CC BY-SA 3.0**.
- **Additional Open Resources:** CPTAC-BRCA (`PDC000121` / Krug et al., *Cell* 2020), Johnson et al. (*Nature* 2023), OmniPath (Türei et al., *Nature Methods* 2016; *Mol. Syst. Biol.* 2021), SIGNOR 4.0 (*Nucleic Acids Research* 2026), `benchmarKIN` (Müller-Dott et al., *Nature Communications* 2025), GPS 6.0 (*Nucleic Acids Research* 2023), Sugiyama et al. (*Scientific Reports* 2019), and the Broad Drug Repurposing Hub (Corsello et al., *Nature Medicine* 2017) remain governed by their respective open academic licenses.

---

## Acknowledgments

We thank **Yannick Buccella, MD** (GI & Molecular Oncology, Stadtspital Zürich) for an independent clinical oncology review of `v1.0.0` that surfaced the `LUNRESERTIB`/`BAO_0000219` intact-cell pharmacodynamic mis-coding and motivated the `CHEK1` subtype-directional gating refinements in `v1.0.1`–`v1.0.2`. Dr. Buccella reviewed `v1.0.0` in an independent advisory capacity and is not a co-author.

---

## Citation

If you use this audit, code, or benchmark tables in your research, please cite:

```bibtex
@misc{garibaldi2026alphafoldkinomebrca,
  author       = {Garibaldi, Immanuel A.},
  title        = {What {AlphaFold-Kinome} Sees and Leaves Unseen in Human Breast Cancer},
  year         = {2026},
  version      = {v1.0.2},
  publisher    = {Zenodo},
  doi          = {10.5281/zenodo.25524665},
  url          = {https://doi.org/10.5281/zenodo.25524665},
  note         = {GitHub: https://github.com/ifeigen/alphafold-kinome-brca; ORCID: 0009-0007-9210-6599}
}
```
