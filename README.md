# Myeloid Neoplasm Progression Model

A machine learning pipeline that predicts **disease progression risk** and **WHO/ICC classification** for patients across the myeloid neoplasm spectrum (CHIP → CCUS → MDS → AML). It combines blood counts, bone marrow differentials, NGS mutation profiles, cytogenetics/FISH, and pathology report text. It also compares its predictions against established clinical scoring systems (IPSS-R, IPSS-M, CHRS, ELN 2022).

The project includes a Flask web app for single-patient entry, CSV batch prediction, survival estimates, and PDF/FHIR export.

> ⚠️ **Research use only.** This is not a medical device and must not be used for clinical decisions. The repository contains **no patient data**.

---

## Features

- **Progression risk model:** Random Forest, XGBoost (default and tuned), Gradient Boosting and Logistic Regression are compared. The pipeline uses SMOTE on the training split, a decision threshold tuned for the best result, and gives a LOW / MEDIUM / HIGH risk with a percentage.
- **WHO/ICC classifier:** a Random Forest that sorts cases into simplified disease groups (AML, CCUS, CHIP, CMML, MDS-low/high grade, MDS/MPN, MPN, not classifiable, other).
- **Feature engineering (~190 features):**
  - 19 CBC values and 14 bone marrow differential values
  - Mutation status and VAF for 50 myeloid genes
  - Cytogenetic and FISH abnormalities parsed from free-text results
  - Cytopenia severity flags and counts of high-risk and favorable mutations
  - NLP features from pathology reports (cellularity, fibrosis grade, ring sideroblasts, blast %, therapy mentions)
- **Clinical score calculators:**
  - IPSS-R (Greenberg 2012)
  - IPSS-M research approximation (Bernard 2022)
  - CHRS (Weeks 2023)
  - CCUS scoring
  - ELN 2022 (Döhner 2022)
- **Survival analysis:** a Cox proportional hazards model (lifelines) with Kaplan–Meier curves by risk group.
- **Advanced analysis:**
  - Gene co-occurrence network
  - Bootstrap confidence intervals on predictions
  - Similar-patient lookup
  - Drug–gene interaction flags
  - HL7 FHIR bundle export
- **Explainability:** SHAP summary plots and feature-importance charts.
- **Web interface:** manual entry, CSV upload, treatment-guideline suggestions, and PDF reports.

## Repository structure

```
├── cancer_model_ml.py       # Main pipeline: load data, build labels and features, train, evaluate, save models
├── merge.py                 # Merges the multi-case biopsy sheet with the HIE patient-level sheet
├── nlp_features.py          # Keyword/regex features from pathology report text
├── clinical_scores.py       # CHRS, CCUS score, ELN 2022, disease-specific score routing
├── ipssm_calculator.py      # IPSS-R and IPSS-M calculators + comparison
├── survival_model.py        # Time-to-event estimation and Cox PH survival model
├── advanced_features.py     # Gene interactions, CIs, similar patients, drug–gene checks, FHIR export
├── model_validation.py      # Held-out validation vs. clinical scoring systems + plots
├── web_app.py               # Flask web app (http://localhost:5000)
└── templates/               # index, upload and about HTML pages
```

## Installation

Developed with **Python 3.13**.

```bash
git clone https://github.com/AtharvKapoor16/MyeloidNeoplasmProgressionModel.git
cd MyeloidNeoplasmProgressionModel

python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate

pip install pandas numpy scikit-learn xgboost imbalanced-learn lifelines shap \
            matplotlib seaborn scipy joblib flask reportlab openpyxl
```

XGBoost and imbalanced-learn are optional. Without them, the pipeline falls back to Gradient Boosting and skips SMOTE.

## Usage

Trained models, figures and results are not included. Train the models on your own data first (below); then the web app can run.

### Train on your own data

1. **(Optional) Merge source sheets.** Edit the three file paths at the bottom of `merge.py`, then run:
   ```bash
   python merge.py
   ```
2. **Set the input file.** Change `DATA_FILE` at the top of `cancer_model_ml.py`. It accepts `.csv` or `.xlsx`. Set `RUN_HYPERPARAMETER_TUNING = False` for faster runs.
3. **Train:**
   ```bash
   python cancer_model_ml.py
   ```
   The script saves models to `saved_models/` and figures to `Poster/` (both created when you run it). It then asks whether to run the extended research analysis and the interactive prediction mode. After that it trains the survival model and writes validation results to `validation_results/`.

### Expected input columns

| Group | Columns |
|---|---|
| Identifiers | `Anonymous_ID`, `Encounter_Number` (use de-identified IDs only) |
| Diagnosis | `WHO_Snapshot`, `ICC_Snapshot` |
| CBC | `wbc`, `hgb`, `hct`, `rbc`, `mcv`, `rdw`, `plt`, `neutro_perc`/`_count`, `lymph_*`, `mono_*`, `eos_*`, `baso_*`, `blast`, `pb_blast_pct` |
| Bone marrow | `BM_cell_count`, `BM_blast_pct`, `BM_promyelocyte_pct`, … `BM_plasma_cell_pct` |
| Mutations | One column per gene (e.g. `TP53`) plus optional VAF column (`TP53_freq`) |
| Cytogenetics | `cytogenetics_results`, `fish_results` (free text) |
| Other | `NGS Done?`, `Full Text` or `Final diagnosis and diagnostic note` (pathology report text) |

Missing columns are skipped, and missing numeric values are filled with the column median.

## Methods summary

1. **Severity scale.** Each WHO/ICC diagnosis is mapped to an ordinal severity score from 0 to 9. For example, CHIP = 1, CCUS = 2, low-grade MDS = 3, MDS-IB2 = 6, AML = 8 and AML-MR = 9.
2. **Progression labels.**
   - For patients with several encounters, an encounter is labeled *progressed* if a later encounter has a higher severity score.
   - Single-encounter patients at severity ≥ 7 are labeled *progressed*, and those at severity ≤ 4 are labeled *stable*. Intermediate cases are excluded.
3. **Preprocessing.**
   - Outlier clipping and correlation filtering
   - Feature selection by importance
   - Standard scaling
   - 70/30 stratified train/test split, with SMOTE applied to the training split only
4. **Model selection.** Models are compared using a 70/30 stratified split plus 5-fold stratified cross-validation, with RandomizedSearchCV tuning for XGBoost.
5. **Clinical comparison.** On a held-out validation set, the ML predictions are compared with the scoring system that fits each disease: CHRS for CHIP/CCUS, IPSS-R/M for MDS and ELN 2022 for AML.

## Project status

This is ongoing research. Results are being finalized and are not published in this repository. Work in progress includes:

- Patient-level train/test splitting (`GroupKFold` on `Anonymous_ID`) so no patient appears in both sets
- Refining progression labels and removing features that overlap with the label definition
- A validation set held out before any training or tuning
- External validation on an independent cohort

## Data & privacy

The model was developed with patient data from a hematopathology study at **Northwell Health**. All patient data was accessed and processed only on Northwell systems. **This repository contains no patient records or identifiers.** It contains only source code; no trained models, results or figures derived from the data are included.

## Acknowledgments

Thank you to **Dr. Hatice Deniz Gur** (Hematopathology, Northwell Health) for her mentorship and for leading the study this work builds on.

## References

- Greenberg PL et al. Revised International Prognostic Scoring System for MDS (IPSS-R). *Blood*. 2012.
- Bernard E et al. Molecular International Prognostic Scoring System for MDS (IPSS-M). *NEJM Evidence*. 2022.
- Weeks LD et al. Prediction of risk for myeloid malignancy in clonal hematopoiesis (CHRS). *NEJM Evidence*. 2023.
- Döhner H et al. Diagnosis and management of AML in adults: 2022 ELN recommendations. *Blood*. 2022.
- Khoury JD et al. 5th edition WHO Classification of Haematolymphoid Tumours: Myeloid and Histiocytic/Dendritic Neoplasms. *Leukemia*. 2022.
- Arber DA et al. International Consensus Classification of Myeloid Neoplasms and Acute Leukemias. *Blood*. 2022.

## Author

**Atharv Kapoor**, Jesuit High School, Portland, OR
