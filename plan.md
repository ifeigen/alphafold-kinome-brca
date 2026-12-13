# Stage 3 Research & Engineering Plan — `alphafold-kinome-brca`

- **Project Slug:** `alphafold-kinome-brca`
- **Project Root:** `~/lab/alphafold-kinome-brca/` *(strict folder isolation; all scripts, data manifests, results, and paper artifacts live exclusively inside this directory; `Data` visuals live outside in `~/lab/alphafold-kinome-brca-viz/`)*
- **Pipeline Standard:** `~/lab/research-pipeline.md` (Five-Instance, 9-Stage Operating Manual)
- **Grounded In:** `problem-statement.md` + `deep-research-result.md` (commit `1675064`)
- **Target Gate:** **Gate `V1` (`Plan Audit`)** — Hard stop immediately after committing `plan.md` + `updates.md`

---

## 1. End-to-End Architecture & Question-to-Pipeline Traceability

```mermaid
flowchart TD
    D["Stage 4: Pinned Primary Data (data/raw/ + data/dataset_manifest.json)\nAFK 1.5GB FTP · CPTAC-BRCA + Table S2/PDC000121 · OmniPath + SIGNOR 4.0\nGPS 6.0 + Sugiyama 2019 + decryptM/benchmarKIN · Johnson 2023 · DepMap 24Q4 · ChEMBL/Broad"]

    S0["Slice 0: Coordinate Harmonization & Streaming Ingestion\nRefSeq->UniProt 2025_03 + AFK MD5 check + FPKM=0->NA restore\nStream AFK 1.5GB -> float32 NPZ/Parquet (<250MB RAM)"]

    S1["Slice 1: Leek et al. (2010) Batch, Purity & Ischemia Audit\nPCA + Dendrograms + Feature-level R^2/ANOVA (TMT_PLEX, TMT_CHANNEL, Purity, Ischemia)"]

    S2["Slice 2: Q1a 4-Stratum Benchmark & Q1b Failure-Mode Audit\nAFK (1sigma LCB) vs Johnson 2023 (log2 + pct) across 4 leakage strata\nETD@10 vs singleton rescue · Ghost Kinases · pLDDT/multi-subunit/priming · pY gap"]

    S3["Slice 3: Q1c Leakage-Free Substrate-Grouped CV Context Fusion\n5-fold GroupKFold (substrate_gene) · Inside-fold fitting\nStatic -> Zero-param expression gate -> Regularized sklearn -> Optional CPU PyTorch"]

    S4["Slice 4: Q2a-Q2c Dark Phosphoproteome & Bootstrap Robustness\nDual raw + protein-residual dark sites · PAM50 + ERBB2-proteogenomic + NMF HER2-I\nContext-filtered dark-kinase enrichment · B=1000 patient bootstrap & confounder checks"]

    S5["Slice 5: Q3a DepMap 24Q4 Essentiality (HLTH-20177 Guardrail)\nExact subtype x Chronos x GrowthRate x Media x Library table FIRST\n5-model parsimonious ladder + MKI67/CCNB1 full-Chronos sensitivity"]

    S6["Slice 6: Q3b Clinical Druggability, Selectivity & Pre-Cleaning\nChEMBL single-protein Ki/IC50/Kd + Broad Repurposing Hub\nKinome selectivity ratio · PAINS/non-systemic stripping · Separated controls"]

    D --> S0 --> S1
    S0 --> S2 --> S3
    S1 --> S3
    S1 --> S4
    S3 --> S4 --> S5 --> S6
```

### Question-to-Module Traceability Matrix

| Sub-Question | Module Slice(s) | Primary Baselines / Comparators | Core Statistical Tests & Controls | Primary Output Artifacts (`results/`) | Falsification / Stopping Criterion |
|---|---|---|---|---|---|
| **`Q1a`** (Benchmark + Circularity) | `Slice 0`, `Slice 2` (`src/benchmark_q1a.py`) | `AFK` (`1σ LCB P(k,s)`) vs. *Johnson 2023* PSSM (**raw product log2** & **per-kinase percentile**) across `K_shared` + full `372` AFK universe | 4-stratum circularity design (`GPS 6.0`+`Sugiyama 2019` exclusion, provenance/study-bias, `SIGNOR 4.0` post-May 2023 micro-check, `decryptM`/`benchmarKIN`); paired substrate-cluster bootstrap ($B=2{,}000$) | `q1a_stratum_metrics.csv`, `q1a_bootstrap_ci.json`, `q1a_decryptm_sensitivity.csv` | Paired bootstrap 95% CI of $\Delta\text{AUPRC}$ or $\Delta\text{Top-5 recall}$ crosses `0` (overall or in non-training Stratum 2 / `decryptM`) → report null out-of-training structural gain. |
| **`Q1b`** (Calibration & Failure Modes) | `Slice 2` (`src/audit_q1b.py`) | `ETD@10 >= 1.25` vs. `ETD@10 >= 1.25 OR P >= 0.25`; expressed vs. unexpressed kinases; ordered vs. disordered (`pLDDT`); monomeric vs. multi-subunit; unprimed vs. primed; `S/T` vs. `pY` | 10-bin & tier-level ECE, Brier score, empirical Top-$k$ hit rates; Ghost-Kinase rates across `FPKM` threshold grid (`FPKM=0→NA` restored!); Mann–Whitney / Fisher exact across failure strata | `q1b_calibration_tiers.csv`, `q1b_ghost_kinases.csv`, `q1b_failure_strata.csv`, `q1b_py_coverage_gap.json` | Severe miscalibration or Ghost-Kinase rate `>25%` at Top-1 → publish as headline deployment warning & mandatory filtering rule. |
| **`Q1c`** (Context Fusion Gain) | `Slice 3` (`src/context_fusion_q1c.py`) | Static `AFK` alone; static `Johnson 2023` alone; static `AFK + Johnson`; zero-param expression-gated `AFK`; regularized `sklearn` (`LogisticRegression` $L_2$, `HistGradientBoosting`); optional compact CPU PyTorch MLP | Strict **5-fold `GroupKFold` by `substrate_gene`** (+ secondary family/substrate split); all scalers/imputers/batch residuals fitted **strictly inside train folds**; paired substrate-cluster bootstrap ($B=2{,}000$) | `q1c_cv_predictions.parquet`, `q1c_cv_summary.csv`, `q1c_ablation_delta.json` | Out-of-fold $\Delta\text{AUPRC}$ 95% CI vs. static `AFK` crosses `0` → report null fusion gain honestly; drop PyTorch unless $\Delta\text{AUPRC} \ge +0.01$ over best `sklearn` model. |
| **`Q2a`** (Batch-Audited Dark Switches) | `Slice 1`, `Slice 4` (`src/batch_audit.py`, `src/dark_sites_q2a.py`) | Raw phosphosite abundance vs. substrate protein-abundance-adjusted phospho-residuals (*Wu et al. 2011*); `PAM50` (`Her2` $n=14$) vs. `ERBB2_PROTEOGENOMIC_STATUS` ($n=15$) & `NMF_CLUSTER` (`HER2-I`, $n=23$) | `Leek et al. (2010)` PCA/dendrogram/feature-$R^2$ audit (`TMT_PLEX`, `TMT_CHANNEL`, `ESTIMATE_TUMORPURITY`, `ISCHEMIA_TIME_IN_MINUTES`); moderated linear models (`limma`-style EB + Welch/Wilcoxon check), BH-FDR `< 0.05`, $|\Delta \log_2| \ge 0.5$ | `q2a_leek_batch_audit.json`, `q2a_dark_sites_subtype.csv`, `q2a_her2_sensitivity.csv` | Signals collapse after full-cohort batch/purity/protein-residual adjustment → report lack of robust subtype dark switches honestly. |
| **`Q2b`** (Dark-Kinase Inference) | `Slice 4` (`src/dark_kinome_q2b.py`) | `Q1c` context-fusion posterior vs. expression-gated static `AFK` vs. `Johnson 2023` PSSM enrichment | Weighted site-to-kinase enrichment (`KSEA`/`PhosX`-style, `10,000` site permutations, BH-FDR `< 0.05`, min $m \ge 5$ dark sites per kinase, strict expressed-kinase gating) | `q2b_dark_kinome_map.parquet`, `q2b_subtype_kinase_enrichment.csv` | No expressed kinase survives BH-FDR `< 0.05` with $m \ge 5$ dark sites → report null subtype enrichment. |
| **`Q2c`** (Bootstrap & Confounder Robustness) | `Slice 4` (`src/stability_q2c.py`) | Primary subtype rankings vs. parsimonious single-confounder adjustments (`purity`, `ischemia`, `TMT_PLEX` EB / excluding 7 multi-plex replicates, `protein residuals`) | Stratified patient bootstrap ($B=1{,}000$): Top-10/20 Jaccard, Spearman rank stability, per-kinase selection frequency; small-sample covariate discipline (no saturated dummies inside $n=14$ `HER2+`) | `q2c_bootstrap_stability.csv`, `q2c_confounder_sensitivity.csv` | `HER2+` or subtype kinase bootstrap selection frequency `< 70%` or flip under purity/ischemia/TMT sensitivity → flag explicitly as unstable and exclude from Tier-1 shortlist. |
| **`Q3a`** (Adjusted `DepMap` Essentiality) | `Slice 5` (`src/depmap_q3a.py`) | Unadjusted `Chronos` vs. 5-model sensitivity ladder (`growth rate`, collapsed `basal media`, `screen library`, combined, full-`Chronos` `MKI67`/`CCNB1` proliferation proxy) + separated positive controls (`ERBB2`, `PIK3CA`, `CDK4`) | Mandatory **pre-fit intersection table** (`subtype ∩ Chronos ∩ InferredGrowthRate ∩ ModelCondition ∩ ScreenLibrary`); df/VIF guardrails (`VIF < 5`, `res_df >= max(10, n/2)`); OLS/HC3 robust SE + permutation $p$, BH-FDR | `q3a_cellline_intersection_counts.csv`, `q3a_essentiality_ladder.csv`, `q3a_confounding_attrition.json` | Naive `DepMap` hits lose significance or reverse after growth-rate/media/library adjustment (`HLTH-20177`) → publish exact confounding attrition as a headline negative result. |
| **`Q3b`** (Druggability & Selectivity) | `Slice 6` (`src/druggability_q3b.py`) | Surviving `Q2+Q3a` kinases vs. separated clinical positive controls (`lapatinib`, `tucatinib`, `palbociclib`, `alpelisib`) | `ChEMBL` single-protein human bioactivity ($K_i/\text{IC}_{50}/K_d \le 1\,\mu\text{M}$) + `Broad Repurposing Hub` join; kinome 10× selectivity ratio (+ *Klaeger 2017* kinobead cross-check); deterministic pre-cleaning (PAINS/non-systemic/vet/heavy-metal strip) | `q3b_inhibitor_shortlist.csv`, `q3b_selectivity_audit.csv`, `q3b_excluded_compounds_log.csv` | Surviving kinases lack selective systemic clinical/preclinical probes → report target-space druggability gap honestly with chemical-probe criteria (*Serafim 2022*). |

---

## 2. Stage 4 Data Curation Specification (`data/dataset_manifest.json`)

All primary datasets are stored inside `~/lab/alphafold-kinome-brca/data/raw/` (gitignored if `> 10 MB`; tracked via SHA-256 in `data/dataset_manifest.json`) and processed into compact, deterministic `Parquet`/`NPZ` tables in `data/processed/`.

| Source | Exact URL / DOI / Acquisition Path | Expected Size | Stage 4 Pre-Cleaning & Schema Verification Rules |
|---|---|---|---|
| **1. AlphaFold Kinome (`AFK`)** | `https://ftp.ebi.ac.uk/pub/databases/alphafold/annotations/AlphaFold_Kinome/human/` (`curl -4`): `afk_phosphosite_kinase_prediction_score.csv`, `afk_predicted_kinase_metadata.csv`, `README.md`, `LICENSE.md` | `1.5 GB` + `24 KB` | Pin exact SHA-256 + `CC BY-NC 4.0` notice. Parse strictly with `unp_residue_number` (1-based; **never** 0-based `substrate_id` suffix). Preserve `-N` UniProt isoform accessions and `substrate_sequence_checksum` (MD5). Stream line-by-line into `float32` tensors (`< 250 MB` RAM). |
| **2. CPTAC-BRCA (Krug 2020)** | `https://datahub.assets.cbioportal.org/brca_cptac_2020.tar.gz` + Krug et al. (*Cell* 2020, `PMC8077737`) **Table S1 & Table S2** / **NCI PDC `PDC000121`** site matrix (to recover stripped `RefseqProteinID` + peptide windows) | `47 MB` + `~25 MB` | Verify `ESTIMATE_TUMORPURITY` parity between `data_clinical_patient.txt` (`122/122`, median `0.6637`) and Krug Table S1; check for Tissue Source Site metadata. Normalize `ERBB2_PROTEOGENOMIC_STATUS` casing (`Negative`/`negative` → `negative`). Flag the `7` pipe-delimited multi-plex/multi-channel technical replicates. Restore **`FPKM = 0`** for `NA` entries on sequenced genes in `data_mrna_seq_fpkm.txt` (per archive `README.md`). Isolate localized `1_1` sites (`25,698` S/T, `216` Y) as primary; log unlocalized `1_0` (`6,926`) and multi-site `2_2` (`3,150`) separately. |
| **3. UniProt `2025_03` Human Sequences + AFDB pLDDT** | UniProtKB human reviewed canonical + isoform FASTA matching `AFK` `substrate_sequence_checksum` (MD5 verified) + AFDB summary/pLDDT API for CPTAC-mapped substrates | `~45 MB` | Assert 100% MD5 parity between extracted sequences and `AFK` `substrate_sequence_checksum` (flag any post-`2025_03` sequence drift explicitly and fall back to UniParc/UniSave exact MD5 sequence!). Extract exact `−5..+4` 10-mer windows for *Johnson 2023*. |
| **4. Curated Ground Truth & Leakage Exclusion Lists** | **OmniPath** (`omnipathdb.org/enzsub?organisms=9606&fields=sources,references,curation_effort`); **SIGNOR 4.0** (`download_entity.php?organism=9606&format=tsv` + check `PhosphoSIGNOR` API parity); **GPS 6.0** curated KSR list (`PMID 37158278`); **Sugiyama et al. (2019)** Supp. Table (`PMID 31324866`); **decryptM** (`PMID 36926954`) / **benchmarKIN** (`PMID 40404650`) curated perturbation sets | `~40 MB` total | Tag `OmniPath` edges by exact provenance (`manual_curated`, `open_license_only` [`SIGNOR`/`HPRD`/`phosphoELM`], `nlp_only_protmapper` [`4,574` rows excluded from primary]). Tag every curated pair with boolean flags `in_gps6`, `in_sugiyama2019`, `in_gps6_or_sugiyama_site`, and `signor4_post_may2023`. |
| **5. Johnson et al. (*Nature* 2023)** | `https://static-content.springer.com/esm/art%3A10.1038%2Fs41586-022-05575-3/MediaObjects/41586_2022_5575_MOESM4_ESM.xlsx` (`ser_thr_all_norm_matrices` & `ser_thr_all_norm_scaled_matrice`) | `1.6 MB` | Map all `303` kinase matrix names deterministically to `AFK` `kinase_accession` (UniProt) via official HGNC/UniProt mapping (audit every synonym; drop `FAM20C` if excluded from `K_shared`). |
| **6. DepMap `24Q4 Public`** | Figshare+ DOI `10.25452/figshare.plus.27993248`: `CRISPRGeneEffect.csv` (`428.7 MB`), `Model.csv` (`0.65 MB`), `ModelCondition.csv` (`0.22 MB`), `CRISPRInferredModelGrowthRate.csv` (`0.04 MB`), `CRISPRScreenMap.csv` (`0.04 MB`), plus `OmicsExpressionProteinCodingGenesTPMLogp1.csv` (for `MKI67`/`CCNB1` full-`Chronos` sensitivity) | `~850 MB` raw (`~15 MB` breast subset) | **WAF Handling:** Because `ndownloader.figshare.com` currently enforces AWS WAF `HTTP 202` on headless clients, Stage 4 will acquire the DOI-pinned files via browser download into `data/raw/depmap_24q4/`, immediately verify SHA-256 hashes, stream-filter `CRISPRGeneEffect.csv` to breast models (`OncotreeLineage == "Breast"`), fix the verified `ModelCondition.csv` `GrowthMedia`/`FormulationID` column swap via assertions, and tabulate exact per-subtype intersections before `Q3a`. |
| **7. ChEMBL + Broad Repurposing Hub** | ChEMBL REST API (`ebi.ac.uk/chembl/api/data/`) for surviving kinases + `repurposing_drugs_20200324.txt` & `repurposing_samples_20200324.txt` (Broad S3) | `~15 MB` | Pre-clean deterministically: single-protein human targets only, `Ki`/`IC50`/`Kd <= 1 uM`, strip non-systemic/topical/veterinary/heavy-metal/PAINS entries (`rdkit`/`medchem`), and quarantine reference positive controls in `data/processed/reference_controls.csv`. |

---

## 3. Detailed Methodology Mapped to `Q1`, `Q2`, and `Q3`

### 3.1 `Q1` — Independent Calibration, Leakage-Controlled Benchmark & Context Fusion

#### `Q1a`: 4-Stratum Circularity-Controlled Benchmark (`AFK` vs. *Johnson 2023*)
- **Exact Kinase Universes:** Evaluate every metric on **(a) the matched shared kinase universe `K_shared = AFK (372) ∩ Johnson 2023 (303)`** (fair head-to-head ranking denominator) AND **(b) full `AFK (372)`** (reporting `AFK`'s extra coverage of `~70+` kinases absent from Johnson 2023, e.g., `Atypical` PIKKs `ATM`/`ATR`/`PRKDC`/`MTOR`).
- **Exact Score Definitions:**
  - **`AFK` Score:** Publicly released `1σ LCB` calibrated probability $P_{\text{AFK}}(k, s) \in [0, 1]$ from `afk_phosphosite_kinase_prediction_score.csv` (explicitly noting that Table 1 used withheld `LogSumExp (T = 1.5)` logits).
  - ***Johnson 2023* Dual Scoring:** For substrate 10-mer window $w(s) = (a_{-5}, \dots, a_{-1}, a_0, a_{+1}, \dots, a_{+4})$ from MD5-verified UniProt `2025_03` sequences:
    1. **Raw product $\log_2$ score (AFK Table 1 parity):** $S^{\text{raw}}_J(k, s) = \sum_{p \in \{-5..+4\}\setminus\{0\}} \log_2 \big(\max(M_{k,p,a_p}, \epsilon)\big) + \log_2 \big(\max(M_{k,0,a_0}, \epsilon)\big)$ using `ser_thr_all_norm_matrices` ($\epsilon = 10^{-6}$ floor; sensitivity check on `ser_thr_all_norm_scaled_matrice`).
    2. **Official per-kinase background percentile rank:** $S^{\text{pct}}_J(k, s) = \text{PercentileRank}_{s' \in \mathcal{B}}\big(S^{\text{raw}}_J(k, s) \mid k\big)$ computed against the background distribution $\mathcal{B}$ of all localized `CPTAC-BRCA` S/T sites (with sensitivity against all `211,888` human AFK sites).
- **4 Anti-Circularity Evaluation Strata:**
  1. **Stratum 1 (Full Manually Curated `CPTAC-BRCA` Intersection — Upper Bound):** Manually curated `OmniPath` (`PhosphoSite`, `SIGNOR`, `HPRD`, `phosphoELM`, `KEA`, `DEPOD`; `4,574` NLP-only `ProtMapper` edges stripped) $\cap$ localized `1_1` `CPTAC-BRCA` S/T sites.
  2. **Stratum 2 (Conservative Non-Training Holdout — Core Leakage Test):**
     - *Stratum 2a (Pair-level exclusion):* Stratum 1 minus all `(k, s)` pairs appearing in `GPS 6.0` or `Sugiyama et al. (2019)`.
     - *Stratum 2b (Strict site-level exclusion):* Stratum 1 minus any site $s$ appearing anywhere in `GPS 6.0` or `Sugiyama et al. (2019)` (prevents within-site correlation leakage; transparently acknowledges removal of AFK's genuine pre-2023 `n = 617` held-out sites).
  3. **Stratum 3 (Provenance, Open-License & Study-Bias Stratification):**
     - *Stratum 3a:* Open-license-only curated (`SIGNOR 4.0` + `HPRD` + `phosphoELM`, zero PSP-exclusive edges) + separate audit of stripped `ProtMapper` NLP edges.
     - *Stratum 3b:* Kinase study-frequency bins (AFK training-confined hubs `CDK1`/`AKT1` & top-decile kinases vs. mid-tier vs. IDG/Dark Kinases) and the 8 kinase groups (`AGC`, `CAMK`, `CK1`, `CMGC`, `STE`, `TKL`, `Other`, `Atypical`).
  4. **Stratum 4 (Temporal Micro-Check & Causal Drug-Perturbation Sensitivity):**
     - *Stratum 4a:* `SIGNOR 4.0` strictly post-May 2023 human S/T pairs (`n <= 33` proteome-wide; report exact overlap with `CPTAC-BRCA` + Clopper–Pearson exact binomial CIs, explicitly flagging low power).
     - *Stratum 4b (Causal Perturbation Benchmark):* `decryptM` (*Zecha et al., Science 2023*) and `benchmarKIN` (*Müller-Dott et al., Nat Commun 2025*) inhibitor-downregulated S/T phosphosites — evaluating whether `AFK` vs. *Johnson 2023* ranks the pharmacologically inhibited kinase higher on experimentally downregulated substrates (immune to literature curation circularity).
- **Metrics & Uncertainty:** Top-$k$ recall ($k \in \{1, 3, 5, 10\}$), **MTKR** (median true-kinase rank), **auCDF@10** & **auCDF@25** (direct parity with AFK Table 1), mean per-site **AUROC** & **AUPRC**, and pooled pair-level **AUROC** & **AUPRC**. All deltas ($\Delta_{\text{AFK} - \text{Johnson}}$) carry **paired substrate-protein cluster bootstrap 95% CIs** ($B = 2{,}000$, resampling `substrate_gene` with replacement).

#### `Q1b`: Trust-Tier Calibration & Mechanistic Failure-Mode Audit
1. **Trust-Tier Calibration & Singleton Rescue:** Compute empirical pair precision, Top-1/Top-5/Top-10 site hit rates, **ECE** (10 equal-width bins + 10 quantile bins), and **Brier score** across all 5 `ETD@10` tiers (`very low < 1.25`, `low [1.25, 1.75)`, `medium [1.75, 2.25)`, `high [2.25, 2.75)`, `very high >= 2.75`), strictly comparing **`ETD@10 >= 1.25`** alone vs. AFK p. 4's recommended union rule **`ETD@10 >= 1.25 OR P(k,s) >= 0.25`** (measuring singleton rescue gain vs. false-positive cost).
2. **Ghost Kinase Audit (`FPKM = 0 → NA` Restored):** Restore `NA` values on sequenced kinase genes in `data_mrna_seq_fpkm.txt` to `0.0` (verified from `brca_cptac_2020/README.md`). Flag kinase $k$ as a **"Ghost Kinase"** in cohort/subtype $c$ if detected in `< 10%` of tumors at `FPKM >= 1.0` **AND** absent from `data_protein_quantification.txt` (running a 3×2 sensitivity grid: `FPKM in {0.1, 1.0, 5.0}` × `prevalence in {10%, 25%}`). Report exact fraction of `CPTAC-BRCA` sites whose Top-1 / Top-3 / Top-5 static `AFK` kinase is a Ghost Kinase overall and per subtype (`HER2+`, `Basal`, `LumA`, `LumB`).
3. **Structural Disorder, Multi-Subunit Complexes, Phospho-Priming & Crop-Length Bias:**
   - *Disorder:* Stratify `AFK` retrieval & calibration by AFDB residue `pLDDT` (`<50`, `50–70`, `70–90`, `>=90`).
   - *Multi-subunit / scaffolding kinases:* Compare `AFK` recall/MTKR on obligate trans-subunit kinases (`MTOR`, `CDK4`, `CDK6`, `CDK1`, `CDK2`, `CSNK2A1`, `CSNK2A2`, `PRKAA1`, `PRKAA2`) vs. monomeric S/T kinases (Mann–Whitney $U$ + bootstrap CI).
   - *Phospho-priming:* Compare `AFK` recall on `GSK3A/B`, `CSNK1A1/D/E`, and `PLK1` substrates with vs. without a co-observed adjacent `CPTAC-BRCA` phosphosite at `±3/±4` (priming proxy).
   - *768-token crop ceiling:* Compare substrate proteins `<= 768` aa vs. `> 768` aa.
4. **`S/T` vs. `pY` & Catalog Coverage Boundary:** Quantify exact counts and percentages of **(i)** localized `1_1` `pY` sites (`216` total) and differentially phosphorylated `pY` sites in `HER2+` / `ERBB2+` tumors missed due to `AFK`'s `0` `TK` scope, and **(ii)** localized `1_1` `S/T` sites in `CPTAC-BRCA` absent from `AFK`'s `211,888`-site catalog (separating unmapped RefSeq/isoforms from genuine catalog omissions).

#### `Q1c`: Leakage-Free Substrate-Grouped CV Context Fusion
- **Strict Grouping:** **5-fold `GroupKFold` grouped by `substrate_gene`** (primary) + secondary robustness check on a **bi-partite held-out substrate & held-out kinase-family split** so zero substrate proteins or sibling phosphosites leak across train/validation folds.
- **Zero-Leakage Feature Engineering (All Computed Inside Train Folds):**
  - Static structural features: $\text{logit}(P_{\text{AFK}}(k,s))$, $\text{ETD@10}(s)$, $\log(\text{rank}_{\text{AFK}}(k,s))$, $\mathbb{I}[P_{\text{AFK}} \ge 0.25]$, AFDB site `pLDDT`.
  - Sequence-motif features (optional ablation arm): $S^{\text{raw}}_J(k,s)$, $S^{\text{pct}}_J(k,s)$, $\mathbb{I}[\text{in Johnson 303}]$.
  - Live `CPTAC-BRCA` tumor context features:
    - Kinase expression: cohort median `log2(FPKM + 1)` (with restored zeros), fraction of tumors `FPKM >= 1.0`, global protein detection rate & median abundance.
    - Patient-level co-regulation: Spearman correlation $\rho(s, k_{\text{prot}})$ between substrate phosphosite $s$ and kinase $k$ global protein abundance across tumors, PLUS max Spearman correlation $\rho(s, k_{\text{act\_loop}})$ between substrate site $s$ and kinase $k$'s own phosphosites (on kinases quantified in the phosphoproteome), computed on batch/purity-adjusted residuals and imputed with fold-train medians + missingness indicators (zero target-label leakage!).
- **Model Ladder & Selection Rule:**
  1. `M0`: Static `AFK` `P(k,s)` alone.
  2. `M1`: Zero-parameter **Expression-Gated `AFK`** ($P_{\text{AFK}}(k,s) \cdot \mathbb{I}[\text{kinase } k \text{ expressed in CPTAC-BRCA}]$ — tests how much gain comes purely from killing Ghost Kinases with 0 learned parameters!).
  3. `M2`: Regularized $L_2$ Logistic Regression (`sklearn` + Platt/isotonic calibration nested inside CV folds; transparent linear coefficients & odds ratios).
  4. `M3`: Regularized `HistGradientBoostingClassifier` (shallow `max_depth=3`, `min_samples_leaf=50`, monotonic constraint `+1` on `logit(P_AFK)`).
  5. `M4` *(Optional)*: Compact CPU PyTorch residual MLP (`2` hidden layers, `32` units, dropout `0.3`, weight decay `1e-2`, early stopping on nested inner fold) — **deployed to `Q2b` ONLY if out-of-fold $\Delta\text{AUPRC} \ge +0.01$ with 95% bootstrap CI strictly above `0` over the best interpretable `sklearn` model (`M1`/`M2`/`M3`)**. Otherwise retain the simplest winning model (`M1`/`M2`/`M3`).

---

### 3.2 `Q2` — Batch-Audited Breast Cancer Dark Phosphoproteome

#### Prerequisite: Exact RefSeq → UniProt `2025_03` Cross-Mapping & `Leek et al. (2010)` Batch Audit (`Slice 0` & `Slice 1`)
- **RefSeq → UniProt `2025_03` Mapping:** Parse Krug et al. Table S2 / NCI PDC `PDC000121` to recover original `RefseqProteinID` (`NP_...`) and peptide windows stripped by cBioPortal. Match to UniProt `2025_03` canonical/isoform accessions (`AFK` `substrate_sequence_checksum` MD5 verified). Assign deterministic confidence tags (`exact_refseq_peptide`, `canonical_aa_verified`, `isoform_rescued`, `unmapped_excluded`) and report full attrition counts.
- **`Leek et al. (2010)` Batch, Purity & Ischemia Audit (`Slice 1` — Executed BEFORE Any Differential Test):**
  1. **PCA (PC1–PC10):** Run on phosphoproteome (`>=50%` non-missing localized `1_1` sites), global proteome, and RNA-seq; compute exact $R^2$ and $p$-values of PC1–PC10 against `TMT_PLEX` (15 single plexes + 7 multi-plex indicator), `TMT_CHANNEL`, `ESTIMATE_TUMORPURITY`, `ISCHEMIA_TIME_IN_MINUTES`, and `PAM50`.
  2. **Hierarchical Clustering Dendrograms:** Ward linkage (Euclidean & `1 - Pearson r`) with metadata tracks for `TMT_PLEX`, `PAM50`, `ESTIMATE_TUMORPURITY`, and `ISCHEMIA_TIME_IN_MINUTES`.
  3. **Feature-Level Batch Susceptibility (Leek Table 1 parity):** Compute exact `%` of individual phosphosites significantly associated (BH-FDR `< 0.05`) with `TMT_PLEX`, `TMT_CHANNEL`, `ESTIMATE_TUMORPURITY`, and `ISCHEMIA_TIME_IN_MINUTES`.
  4. **Batch × Outcome Confounding Check:** Test independence of `TMT_PLEX` (and `ISCHEMIA_TIME_IN_MINUTES` / `ESTIMATE_TUMORPURITY`) against `PAM50` via permutation $\chi^2$ / Kruskal–Wallis + Cramér's $V$. If `TMT_PLEX` explains significant variance without severe subtype confounding, apply empirical-Bayes batch adjustment (`ComBat` fitted across the full $n = 122$ cohort **without** `PAM50` outcome leakage inside CV folds; and run unadjusted vs. ComBat vs. excluding-7-multiplex-replicates sensitivity checks!).

#### `Q2a`–`Q2c`: Subtype Dark Switches, Context-Filtered Kinase Inference & Stability
- **Strict Dark-Site Definition (`Q2a`):** Localized `1_1` S/T sites mapped cleanly to `AFK` (`>=50%` non-missing across cohort, `>=5` non-missing inside target subtype) with **zero** curated upstream kinases across `OmniPath` (manually curated) $\cup$ `SIGNOR 4.0` $\cup$ `GPS 6.0`.
- **Dual Differential Testing (`Q2a`):** For each primary `PAM50` subtype (`Her2` $n=14$, `Basal/TNBC` $n=29$, `LumA` $n=57$, `LumB` $n=17$; one-vs-rest excluding `Normal-like` $n=5$ in primary contrasts, plus `Normal-like` checked separately), fit empirical-Bayes moderated linear models (with Welch $t$ / Mann–Whitney rank robustness check, BH-FDR `< 0.05`, $|\Delta \log_2| \ge 0.5$) on:
  1. **Raw phosphosite abundance** (batch-audited), AND
  2. **Protein-abundance-adjusted phospho-residuals** (OLS residual of phosphosite abundance on matched substrate global protein abundance across the `91.5%` matched sites, per *Wu et al. 2011*).
  - **Mandatory `HER2` Sensitivity Definitions:** Re-run `Q2a`–`Q2c` under **`ERBB2_PROTEOGENOMIC_STATUS == positive`** ($n = 15$, case-normalized) and **`NMF_CLUSTER == HER2-I`** ($n = 23$) alongside `PAM50 Her2` ($n = 14$).
- **Context-Filtered Upstream Kinase Inference (`Q2b`):** Apply the Gate-verified `Q1c` context-fusion model (gated by `ETD@10 >= 1.25 OR P_AFK >= 0.25` and subtype-expressed kinase filter — zero Ghost Kinases!) to assign posterior kinase probabilities to every dark site. Compute subtype dark-kinase enrichment scores via weighted rank-sum / `KSEA`-style Z-scores over the subtype dark-site differential $t$-statistics (`10,000` site-label permutations, BH-FDR `< 0.05`, **minimum $m \ge 5$ dark substrates per kinase**).
- **Small-Sample Covariate Discipline & Patient Bootstrap (`Q2c`):**
  - **No Over-Parameterized Subtype Fits:** Never fit saturated unregularized `TMT_PLEX` (22 strings) + `TMT_CHANNEL` + purity + ischemia dummies inside $n = 14$ `HER2+`. Instead, perform full-cohort ($n=122$) batch shrinkage and evaluate **parsimonious single-confounder sensitivity models** (`+ ESTIMATE_TUMORPURITY`, `+ ISCHEMIA_TIME_IN_MINUTES`, `excluding 7 multi-plex replicates`, and `protein-abundance residuals`).
  - **Stratified Patient Bootstrap ($B = 1{,}000$):** Resample patients with replacement within subtypes, rerun `Q2a`+`Q2b`, and compute Top-10/Top-20 Jaccard stability, Spearman rank correlation, and per-kinase selection frequency. Kinases with bootstrap selection frequency `< 70%` or failing purity/ischemia/protein-residual sensitivity are explicitly demoted from Tier-1 candidates.

---

### 3.3 `Q3` — `DepMap 24Q4` Adjusted Essentiality & Clinical Druggability

#### `Q3a`: Pre-Fit Intersection Audit & 5-Model `HLTH-20177` Adjustment Ladder
1. **Mandatory Pre-Fit Cell-Line Intersection Table:** Before running a single regression, output `results/q3a_cellline_intersection_counts.csv` tabulating exact breast cell-line counts across:
   - `Subtype` (`HER2+`, `TNBC` [pooling `basal_A TNBC` + `basal_B TNBC` + `TNBC`, with basal-A/B sensitivity], `Luminal ER+/PR+`) parsed cleanly from `ModelSubtypeFeatures` (cross-checked against `ERBB2`/`ESR1`/`PGR` mRNA/CN expression for the `15/96` unannotated breast lines),
   - `∩ Chronos` (`CRISPRGeneEffect.csv`),
   - `∩ InferredGrowthRate` (`CRISPRInferredModelGrowthRate.csv` — noting only `53/96` breast lines carry it),
   - `∩ ModelCondition` (after fixing the verified `GrowthMedia`/`FormulationID` column swap and collapsing rare formulations into canonical basal media families: `RPMI`, `DMEM`, `DMEM/F12`, `L-15`, `Other`, each with $n \ge 5$),
   - `∩ ScreenLibrary` (`CRISPRScreenMap.csv`: `Avana` vs. `KY` vs. `Humagne`, per *Metz et al. 2026*).
2. **Degrees-of-Freedom & VIF Stopping Rule:** Require residual $\text{df} \ge \max(10, n/2)$ and $\text{VIF} < 5$ for every fitted covariate model. If any subtype intersection drops below $n = 15$, disallow saturated multi-covariate fits and rely on parsimonious single-covariate OLS (HC3 robust SE) + exact permutation tests (`10,000` permutations).
3. **5-Model Sensitivity Ladder (per `Q2`-nominated kinase; positive reference controls `ERBB2`, `PIK3CA`, `CDK4`, `ESR1` tracked separately):**
   - **Model 0 (Unadjusted):** `Chronos ~ I(subtype)` (breast-within-subtype selectivity + pan-cancer lineage comparison).
   - **Model 1 (Growth-Rate Adjusted):** `Chronos ~ I(subtype) + InferredGrowthRate`.
   - **Model 2 (Basal-Media Adjusted):** `Chronos ~ I(subtype) + C(BasalMediaFamily)`.
   - **Model 3 (Screen-Library Check):** `Chronos ~ I(subtype) + C(ScreenLibrary)` (whenever $>1$ library is represented).
   - **Model 4 (Parsimonious Combined + Full-`Chronos` Proliferation Sensitivity):** `Chronos ~ I(subtype) + InferredGrowthRate + C(BasalMediaFamily)` (if df/VIF pass) **PLUS** a full-`Chronos` sensitivity model substituting an expression-derived proliferation index (`z-mean(MKI67, CCNB1, TOP2A, PCNA)`) across **all** breast lines with `Chronos` to audit selection bias from the missing growth-rate subset.
   - Report BH-FDR across the tested candidate shortlist, Cohen's $d$ / partial $\eta^2$, exact confounding attrition counts, and 2D-vs-3D organoid caveats (*Neiswender et al., Nature Sep 2026*).

#### `Q3b`: Clinical Druggability, Kinome Selectivity & Pre-Cleaning
- Pull human single-protein kinase bioactivities from **ChEMBL REST API** (`target_type == SINGLE PROTEIN`, `standard_type in {Ki, IC50, Kd}`, `standard_relation in {'=', '<', '<='}`, `pchembl_value >= 6.0`) and join with **Broad Drug Repurposing Hub** (`repurposing_drugs_20200324.txt` + `repurposing_samples_20200324.txt`).
- **Deterministic Pre-Cleaning Rules (logged in `results/q3b_excluded_compounds_log.csv`):** Strip non-systemic/topical, veterinary/agricultural, inorganic/heavy-metal, non-organic salts/mixtures, and RDKit/PAINS structural-alert artifacts (`labclaw-pharma` `medchem`/`rdkit`); keep canonical clinical positive controls (`lapatinib`, `tucatinib`, `neratinib`, `palbociclib`, `ribociclib`, `abemaciclib`, `alpelisib`, `capivasertib`) quarantined in `reference_controls`.
- **Selectivity & Translational Dossier:** For every surviving kinase–inhibitor pair, compute **(i)** primary median potency (nM) and **ChEMBL kinome selectivity ratio** (count of off-target human kinases hit within `10×` of primary $K_i/\text{IC}_{50}$, cross-referenced against *Klaeger et al. 2017* kinobeads where covered), **(ii)** clinical development phase & systemic route feasibility, **(iii)** unbound exposure / toxicity caveats, and **(iv)** concrete wet-lab validation assays (e.g., selective inhibitor dose-response + phosphosite rescue in subtype-matched 2D/3D breast models).

---

## 4. Stage 5 Active Learning Slice Plan (`src/` + `Teacher` Pairing)

Per `~/lab/research-pipeline.md` (Stage 5 Active Learning Rule), `Main` will **never** auto-generate `src/` in one opaque blast. Every slice follows the strict rhythm: **(1) Concise Design Brief** (inputs, outputs, equations, filter rules) for user approval → **(2) Clean Modular Code + `pytest` Unit Tests** → **(3) `file:line` Walkthrough Pointers + `Teacher` Prompt** before moving to the next slice.

| Slice | Module(s) & Tests | Plain-English Role | Auto-Loaded LabClaw Skills | Recommended `Teacher` Checkpoint |
|---|---|---|---|---|
| **Slice 0** | `src/io_harmonize.py`, `src/stream_afk.py`, `tests/test_io_harmonize.py` | Stream `AFK` `1.5 GB` CSV into `<250 MB` RAM `float32` tensors; map Krug Table S2/`PDC000121` RefSeq → UniProt `2025_03` with MD5 check; restore `FPKM=0 → NA`; build 4-stratum curated/leakage tables. | `polars`, `uniprot-database` | Understand 1-based vs. 0-based indexing, MD5 sequence pinning, and why `FPKM=0 → NA` corrupts Ghost-Kinase detection. |
| **Slice 1** | `src/batch_audit.py`, `tests/test_batch_audit.py` | Execute `Leek et al. (2010)` PCA, Ward dendrograms, feature-level $R^2$/ANOVA, and `TMT_PLEX × PAM50` confounding checks + inside-fold `ComBat` wrapper. | `statsmodels`, `scikit-learn` | Walk through PCA variance decomposition, `ComBat` empirical Bayes shrinkage, and leakage-free fold fitting. |
| **Slice 2** | `src/pssm_johnson.py`, `src/benchmark_q1a.py`, `src/audit_q1b.py`, `tests/test_q1.py` | Score *Johnson 2023* dual PSSMs (raw log2 + percentile), run 4-stratum `Q1a` benchmark + substrate-cluster bootstrap, and run `Q1b` calibration/Ghost-Kinase/disorder/multi-subunit/priming/`pY` audits. | `statistical-analysis`, `statistics` | Walk through `ETD@10` vs. `P >= 0.25` singleton rescue, ECE/Brier calibration, and substrate-cluster bootstrap math. |
| **Slice 3** | `src/context_fusion_q1c.py`, `tests/test_q1c.py` | Implement strict `substrate_gene` 5-fold `GroupKFold` pipeline (`M0`–`M3`, optional CPU `M4` PyTorch only if CV-justified) with zero target leakage and feature ablations. | `scikit-learn`, `statsmodels`, `shap` | Inspect inside-fold pipeline steps (`file:line`), Ghost-Kinase gating vs. learned weights, and leakage traps. |
| **Slice 4** | `src/dark_sites_q2a.py`, `src/dark_kinome_q2b.py`, `src/stability_q2c.py`, `tests/test_q2.py` | Run dual raw + protein-residual dark-site tests (`PAM50`, `ERBB2+`, `HER2-I`), weighted permutation kinase enrichment (`Q2b`), and $B=1{,}000$ patient bootstrap + confounder sensitivity (`Q2c`). | `statsmodels`, `statistical-analysis` | Understand protein-residual phosphorylation stoichiometry (*Wu 2011*), permutation enrichment, and bootstrap Jaccard stability. |
| **Slice 5** | `src/depmap_q3a.py`, `tests/test_q3a.py` | Tabulate exact breast cell-line intersections first, fix `ModelCondition` swap, collapse canonical media families, enforce df/VIF guardrails, and run 5-model `HLTH-20177` adjustment ladder. | `statsmodels`, `statistical-analysis` | Walk through `Chronos` growth-rate confounding, VIF/df guardrails, and HC3 robust regression. |
| **Slice 6** | `src/druggability_q3b.py`, `src/run_pipeline.py`, `tests/test_q3b.py` | Query `ChEMBL` + `Broad Repurposing Hub`, run deterministic pre-cleaning (`medchem`/`rdkit`), compute kinome selectivity ratios, and assemble `Makefile` + end-to-end `smoke` dry-run. | `chembl-database`, `medchem`, `rdkit` | Review kinome selectivity ratios (*Klaeger 2017*), PAINS/systemic filters, and end-to-end checkpointing. |

---

## 5. Compute, Memory & Disk Budget (Verified Against Local WSL Hardware)

- **Verified WSL Environment (`2026-12-13`):** **`3.8 GiB` RAM** (`3.3 GiB` available + `1.0 GiB` swap), **`8` logical CPU cores**, **`936 GiB` free disk** on `/`, **zero GPU (`$0` cloud GPU cost)**.
- **Strict Memory Ceiling (`< 1.0 GiB` peak RSS):**
  - `afk_phosphosite_kinase_prediction_score.csv` (`1.5 GB`) is **NEVER** loaded into `pandas.read_csv`; `src/stream_afk.py` streams it line-by-line (`< 250 MB` peak RAM) into compact `float32` binary arrays for `CPTAC-BRCA`/benchmark sites (`~37 MB`) plus a `211,888`-row site-summary Parquet (`~25 MB`).
  - `CRISPRGeneEffect.csv` (`428.7 MB`) is streamed row-by-row filtering to `OncotreeLineage == "Breast"` (`~96 × 18,000 float32 ≈ 7 MB`).
- **Disk Footprint:** Raw downloads `~2.5 GB` + processed Parquet/NPZ `~200 MB` + raw gzipped checkpoints/results `~150 MB` = **`~2.9 GB` total** (`0.3%` of `936 GiB` free disk).
- **Runtime & Crash-Proof Checkpointing (Stage 6):**
  - Dedicated repo-local Python `.venv` pinned via `requirements.txt` (`numpy`, `pandas`, `polars`, `pyarrow`, `scipy`, `statsmodels`, `scikit-learn`, `openpyxl`, `rdkit`, `pytest`, `requests`; optional CPU `torch` only if `M4` triggered).
  - Estimated total Stage 6 CPU runtime across 8 cores: **`~20–35 minutes`** (AFK stream `~2–3 min`; `Q1a`+`Q1b` $B=2{,}000$ bootstrap `~3 min`; `Q1c` 5-fold nested CV `~4 min`; `Q2a`–`Q2c` $B=1{,}000$ patient bootstrap + `10,000` enrichment permutations `~10–15 min`; `Q3a`–`Q3b` `~2 min`).
  - Every Stage 6 step writes atomic `fsync` checkpoints + full raw gzipped outputs (`results/*.jsonl.gz`, `*.parquet`, `*.csv`) so post-hoc reviewer controls cost `0` recompute.

---

## 6. Verification Plan & Mandatory Verifier Gates (`V1`–`V4`)

- **Gate `V1` (`Plan Audit` — RIGHT NOW):** Cold-start `Verifier` audits `problem-statement.md`, `deep-research-result.md`, and `plan.md` for leakage flaws, circularity holes, small-sample covariate over-parameterization, RAM/disk feasibility, and missing controls before Stage 4 begins.
- **Gate `V2` (`Pre-Compute Audit` — End of Stage 5):** Must pass `pytest` (100% green unit + edge-case tests covering 0-based/1-based indexing, `FPKM=0→NA` restoration, RefSeq→UniProt MD5 verification, `ModelCondition` swap, inside-fold CV isolation, and pre-cleaning filters) + `make smoke` end-to-end dry-run + `data/dataset_manifest.json` SHA-256 verification before running full Stage 6 compute.
- **Gate `V3` (`Post-Compute Audit` — End of Stage 6):** Audits raw output completeness (`dry_run=0`), `Leek et al.` batch diagnostics, `Q1a` 4-stratum circularity results, `Q2c` bootstrap stability, `Q3a` confounding attrition (`HLTH-20177`), and negative-result honesty before Stage 7 (`Data` visuals) and Stage 8 (paper).
- **Gate `V4` (`Pre-Submission Audit` — End of Stage 8):** Audits 100% numeric parity against raw disk files, `\\wsl.localhost\Debian\home\ifeigen\lab\latex_guideline.md` compliance (0 `pdflatex` warnings), live PMID/DOI verification, `CC BY-NC 4.0` attribution, and `repro.json` SHA-256 hashes prior to GitHub/Zenodo release.
