# A model developed in ductal breast cancer underestimated 5-year recurrence risk in invasive lobular carcinoma

Reproducible Python (3.10) and R (4.5.3) analysis pipelines, left-truncated competing-risk survival routines, extended sensitivity reconciliation scripts, vector figure-generation code, and aggregate summary outputs comparing prognostic calibration, abdominopelvic metastatic organotropism, and targetable somatic co-alterations between pure invasive lobular carcinoma (ILC), mixed IDC-ILC, and pure invasive ductal carcinoma (IDC).

## Harmonized Public Cohorts (16,376 Cohort Participants Across 8 Independent Releases + 1 Pathology Overlay)

1. **SCAN-B v4 (Sweden; n = 6,660 non-overlapping Follow-up cohort)** — Primary early-stage ER+/HER2− PAM50-ROR (ROR-T0 and size-integrated ROR-T1) and clinical-pathologic calibration transfer, calendar-complete 2010–2015 and temporal validation, chemotherapy-untreated/endocrine-monotherapy sensitivities, unpenalized 1-df recalibration, entropy balancing, and fixed-midpoint spline hazards (Mendeley Data `10.17632/yzxtxn4nmd.4`).
2. **METABRIC (UK/Canada; n = 2,509; 1,980 survival)** — Long-horizon 15-year clinical-pathologic and 21-gene proxy calibration, competing non-cancer mortality negative control, cross-era SCAN-B → METABRIC 10-year OS drift control, and 173-gene targeted somatic sequencing (cBioPortal `brca_metabric`).
3. **MSK-CHORD 2024 (US; n = 5,368; sole MSK cohort)** — Post-sequencing landmark and diagnosis-anchored counting-process left-truncated Fine–Gray (sHR) and cause-specific (CS-HR) 9-organ metastatic organotropism, biopsy-confirmed anatomy, pre-sequencing and time-varying endocrine-backbone interaction, and MSK-IMPACT *CDH1* co-occurrence & primary-versus-metastatic targetable genomics (cBioPortal `msk_chord_2024`).
4. **TCGA-BRCA PanCanAtlas 2018 (US/global; n = 1,084) + TCGA Cell 2015 Pathology Overlay (n = 817; 812 overlapping, not double-counted)** — Centralized pathology concordance (κ = 0.990), quantitative RPPA E-cadherin proteomics across 876 RPPA-profiled TCGA tumors (791 pure-histology comparison: 153 pure ILC vs 638 pure IDC; 85 mixed/other; ROC AUC = 0.892), 21-gene proxy compression, and non-MSK WES/GISTIC meta-analysis (cBioPortal `brca_tcga_pan_can_atlas_2018` & `brca_tcga_pub2015`).
5. **Broad MBCProject 2022 (US; n = 301)** — Non-MSK ever-recorded anatomical metastatic organotropism directional corroboration (15 pure ILC vs 109 pure IDC ER+/HER2− with 5-year age bands) and metastatic WES meta-analysis (cBioPortal `brca_mbcproject_2022`).
6. **AURORA US 2023 (US; n = 51 after programmatically excluding 4 MSK-site patients)** — Non-MSK descriptive paired primary–metastatic biopsy support (cBioPortal `brca_aurora_2023`).
7. **Gustave Roussy IGR 2015 (France; n = 216; 143 HR+/HER2−)** — Non-MSK metastatic molecular *CDH1*-mutated versus *CDH1*-wildtype co-alteration corroboration (histology unannotated; cBioPortal `brca_igr_2015`).
8. **SMC Korea 2018 (South Korea; n = 187; 6 ILC vs 89 IDC verified sequenced ER+)** — Non-MSK East Asian WES evaluated via double-zero-excluded sparse-data sensitivities (Sweeting 2004 inverse-arm-size TACC and exact Mantel–Haenszel pooling; cBioPortal `brca_smc_2018`).

## Repository Contents

### `code/`
- `code/01_download_full_data.py` — Deterministic acquisition and SHA-256 verification of all open-access public cohorts.
- `code/02_analyze_ilc_cohorts.py` — Primary multi-cohort harmonization, unpenalized 1-df recalibration (2,000-iteration bootstrap), strict complete-case pathologic strata, primary *n*<sub>ILC</sub> ≥ 10 genomics meta-analysis (excluding double-zero cohorts) with Sweeting TACC & exact Mantel–Haenszel sensitivities, and comparative VanderWeele–Ding E-values.
- `code/02b_r_survival_competing_risk.R` — Independent R 4.5.3 execution for piecewise Cox, fixed-midpoint (0.25-year) natural cubic spline Cox, patient-clustered Fine–Gray sHR & cause-specific CS-HR left-truncated 9-organ organotropism, and time-varying counting-process endocrine-backbone models.
- `code/03_sensitivity_and_reconciliation.py` — Extended sensitivity & reconciliation suite: SCAN-B 2016–2018 outcome-dependent ascertainment audit & 2010–2015 → 2016–2018 temporal validation, strict complete-case 2,000-bootstrap stratum CIs, chemotherapy-untreated & endocrine-monotherapy calibration, Staaf size-integrated ROR-T1 calibration, unpenalized NRI/IPCW-NRI & within-fold C-index audit, competing-risk Aalen–Johansen CIF calibration, MSK-CHORD histology × biopsy-setting interaction, within-ILC vs histology-adjusted *CDH1* models, curated OncoKB/ESCAT canonical actionable 5-gene sensitivity, and harmonized 4-gene / receptor-discordance meta-analyses.
- `code/04_make_figures.py` — Publication vector PDF and 300-DPI PNG generator for Main Figures 1–3 and Supplementary Figures 1–4.
- `code/tnr_nogrid_mpl.py` — Shared Times New Roman TrueType (Type 3 = 0) zero-gridline Matplotlib styling module.

### `results/`
- `results/master_results.json` — Complete primary calibration, survival, organotropism, genomics meta-analysis, and comparative E-value outputs.
- `results/sensitivity_reconciliation.json` — Complete extended sensitivity, temporal validation, no-chemo/endocrine-only, ROR-T1, canonical 5-gene, and NRI reconciliation outputs.
- `results/table_genomics_meta_analysis.csv` — Multi-cohort genomics meta-analysis summary (primary *n*<sub>ILC</sub> ≥ 10, Sweeting TACC, and exact Mantel–Haenszel).
- `results/table_organotropism_msk_lt.csv` & `results/r_msk_organotropism_lt.csv` — Full 9-organ MSK-CHORD Landmark and Left-Truncated Fine–Gray sHR & cause-specific CS-HR models.
- `results/r_*.csv` — All R 4.5.3 survival, spline, competing-risk CIF, and time-varying endocrine-backbone outputs.

### `environment/`
- `environment/python_environment.txt` — Frozen Python 3.10 package versions.
- `environment/r_session_info.txt` — Frozen R 4.5.3 session & package versions.
- `environment/manifest_sha256.json` — Exact byte sizes and SHA-256 checksums for every file in `code/` and `results/`.

## Reproduction

1. Install Python 3.10 and R 4.5.3 dependencies listed in `environment/python_environment.txt` and `environment/r_session_info.txt`.
2. Run `python code/01_download_full_data.py` to download and checksum all eight public source releases into `raw_data/`.
3. Run `python code/02_analyze_ilc_cohorts.py` (which invokes `code/02b_r_survival_competing_risk.R`) to regenerate `results/master_results.json` and all `results/r_*.csv` / `results/table_*.csv` outputs.
4. Run `python code/03_sensitivity_and_reconciliation.py` to regenerate `results/sensitivity_reconciliation.json`.
5. Run `python code/04_make_figures.py` to regenerate all vector PDFs and PNGs into `figures/`, and verify file integrity against `environment/manifest_sha256.json`.
