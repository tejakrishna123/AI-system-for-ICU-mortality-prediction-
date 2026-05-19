# Model Card: ICU Mortality Prediction

## 1) Model Details
- **Model name:** ICU Mortality Text Classifier
- **Version:** Refer to `part1_model_development/models/model_metadata.json`
- **Type:** Binary text classification pipeline (`TF-IDF + classifier`)
- **Candidate algorithms trained:** Logistic Regression, Calibrated Linear SVC, Complement Naive Bayes
- **Training framework:** scikit-learn
- **Training date:** Stored in `trained_at_utc` in metadata
- **License:** Intended for assessment/demo use only (inherits constraints from eICU demo data usage)
- **Contact:** Candidate submission owner

## 2) Intended Use
- **Primary use:** Supportive risk stratification for ICU mortality (Alive vs Expired) from text-derived signals.
- **Primary users:** Data scientists, clinical analytics teams, research stakeholders.
- **Out-of-scope uses:**
  - Real-time autonomous clinical decision making
  - Replacement for clinician judgement
  - Use outside ICU populations represented by eICU

## 3) Training Data
- **Source:** eICU Collaborative Research Database Demo ([PhysioNet](https://physionet.org/content/eicu-crd-demo/2.0.1/))
- **Label table:** `patient.csv.gz` using `hospitaldischargestatus` (`Alive`/`Expired`)
- **Feature tables (text-focused):**
  - `diagnosis.csv.gz`
  - `admissionDx.csv.gz`
  - `note.csv.gz`
  - `pastHistory.csv.gz`
- **Preprocessing summary:**
  - Aggregate text by `patientunitstayid`
  - Merge with patient labels and available demographics (`gender`, `age`, `unittype`)
  - Normalize age into bucket tokens
  - Build single feature text string for TF-IDF
  - Drop rows with missing labels or empty combined text
- **Split methodology:** Stratified train/test split with 5-fold stratified cross-validation on training split

## 4) Evaluation Data
- **Evaluation set:** Holdout portion from the same eICU demo cohort via stratified split
- **Motivation:** Maintains outcome prevalence and enables stable comparison across candidate models

## 5) Metrics
- **Cross-validation metrics:** ROC-AUC, F1, Average Precision (PR-AUC proxy)
- **Holdout metrics:** ROC-AUC, Average Precision, F1 at threshold 0.5
- **Threshold:** Default classification threshold = 0.5 (Expired if `P(expired) >= 0.5`)
- **Confidence intervals:** Not included in baseline script (recommended for production studies via bootstrapping)

> Fill final numeric values from:
> - `part1_model_development/models/model_comparison.csv`
> - `part1_model_development/models/model_metadata.json`

## 6) Ethical Considerations
- **Potential bias:** Dataset reflects specific hospitals/timeframes and documentation practices; performance may vary by subgroup.
- **Fairness concerns:** Language patterns and charting quality may differ by demographic or institution and can influence risk scores.
- **Privacy:** Demo data is deidentified; deployment should still enforce secure transport, access control, and logging minimization.

## 7) Caveats and Recommendations
- **Known limitations:**
  - Trained on demo data (smaller than full eICU corpus)
  - Text-only representation may omit structured physiologic signals
  - Model can learn documentation artifacts rather than physiology
- **Groups with potentially different performance:** Underrepresented age/sex/unit subgroups or hospitals with different charting standards.
- **Recommendations:**
  - Validate externally on independent ICU cohorts
  - Add subgroup performance and calibration analysis
  - Monitor drift and recalibrate thresholds over time
