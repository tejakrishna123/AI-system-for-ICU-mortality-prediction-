import argparse
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional

import joblib
import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, classification_report, f1_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_validate, train_test_split
from sklearn.naive_bayes import ComplementNB
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC


TARGET_COL = "hospitaldischargestatus"
PATIENT_ID_COL = "patientunitstayid"
TEXT_TABLES = ["diagnosis.csv.gz", "admissionDx.csv.gz", "note.csv.gz", "pastHistory.csv.gz"]
TEXT_COLUMN_HINTS = {
    "diagnosis.csv.gz": ["diagnosisstring", "diagnosistext", "diagnosis"],
    "admissionDx.csv.gz": ["admitdxpath", "admitdxname", "admitdxenteredpath", "admitdxtext"],
    "note.csv.gz": ["notetext", "notevalue", "notetype"],
    "pastHistory.csv.gz": ["pasthistorypath", "pasthistoryvalue", "pasthistorynotetype", "pasthistorytext"],
}
DEMOGRAPHIC_COLS = ["gender", "age", "unittype"]


def _pick_existing_columns(df: pd.DataFrame, hints: List[str]) -> List[str]:
    cols = []
    for h in hints:
        if h in df.columns:
            cols.append(h)
    if cols:
        return cols
    fallback = [
        c
        for c in df.columns
        if df[c].dtype == "object" and "id" not in c.lower() and "offset" not in c.lower()
    ]
    return fallback[:3]


def _safe_read_csv(path: Path, usecols: Optional[List[str]] = None, nrows: Optional[int] = None) -> pd.DataFrame:
    return pd.read_csv(path, compression="gzip", usecols=usecols, nrows=nrows, low_memory=False)


def _aggregate_text_table(data_dir: Path, file_name: str) -> Optional[pd.DataFrame]:
    table_path = data_dir / file_name
    if not table_path.exists():
        return None

    preview = _safe_read_csv(table_path, usecols=None, nrows=1000)
    if PATIENT_ID_COL not in preview.columns:
        return None

    text_cols = _pick_existing_columns(preview, TEXT_COLUMN_HINTS.get(file_name, []))
    usecols = [PATIENT_ID_COL] + [c for c in text_cols if c != PATIENT_ID_COL]
    df = _safe_read_csv(table_path, usecols=usecols)

    for c in text_cols:
        df[c] = df[c].fillna("").astype(str)

    grouped = (
        df.groupby(PATIENT_ID_COL, as_index=False)[text_cols]
        .agg(lambda s: " ".join([v for v in s if v.strip()]))
        .rename(columns={c: f"{file_name.replace('.csv.gz', '')}_{c}" for c in text_cols})
    )
    return grouped


def _normalize_age(age_value: str) -> str:
    if pd.isna(age_value):
        return "unknown"
    s = str(age_value).strip()
    if not s:
        return "unknown"
    if s.startswith(">"):
        return "90_plus"
    if s.isdigit():
        age = int(s)
        bucket = (age // 10) * 10
        return f"{bucket}s"
    return s.lower().replace(" ", "_")


def _build_feature_text(df: pd.DataFrame) -> pd.Series:
    text_cols = [c for c in df.columns if c.startswith(("diagnosis_", "admissionDx_", "note_", "pastHistory_"))]
    parts = []
    for c in text_cols:
        parts.append(df[c].fillna("").astype(str))

    demo_tokens = []
    if "gender" in df.columns:
        demo_tokens.append("gender_" + df["gender"].fillna("unknown").astype(str).str.lower())
    if "age" in df.columns:
        demo_tokens.append("age_" + df["age"].apply(_normalize_age))
    if "unittype" in df.columns:
        demo_tokens.append("unit_" + df["unittype"].fillna("unknown").astype(str).str.lower().str.replace(" ", "_"))

    all_parts = parts + demo_tokens
    if not all_parts:
        return pd.Series([""] * len(df))

    combined = all_parts[0]
    for s in all_parts[1:]:
        combined = combined + " " + s
    return combined.str.strip()


def _load_training_frame(data_dir: Path) -> pd.DataFrame:
    patient_path = data_dir / "patient.csv.gz"
    if not patient_path.exists():
        raise FileNotFoundError(f"Missing required label table: {patient_path}")

    patient = _safe_read_csv(patient_path)
    required = [PATIENT_ID_COL, TARGET_COL]
    for col in required:
        if col not in patient.columns:
            raise KeyError(f"Column '{col}' not found in patient.csv.gz")

    keep_cols = [c for c in [PATIENT_ID_COL, TARGET_COL] + DEMOGRAPHIC_COLS if c in patient.columns]
    df = patient[keep_cols].copy()

    for table in TEXT_TABLES:
        agg = _aggregate_text_table(data_dir, table)
        if agg is not None:
            df = df.merge(agg, on=PATIENT_ID_COL, how="left")

    df = df[df[TARGET_COL].isin(["Alive", "Expired"])].copy()
    df["target"] = (df[TARGET_COL] == "Expired").astype(int)
    df["feature_text"] = _build_feature_text(df)
    df["feature_text"] = df["feature_text"].fillna("").astype(str)

    # Remove rows with no usable signal text.
    df = df[df["feature_text"].str.len() > 0].copy()
    return df


def build_models(random_state: int) -> Dict[str, Pipeline]:
    tfidf = TfidfVectorizer(max_features=50000, ngram_range=(1, 2), min_df=2)
    models = {
        "logistic_regression": LogisticRegression(max_iter=300, class_weight="balanced", random_state=random_state),
        "linear_svc_calibrated": CalibratedClassifierCV(
            estimator=LinearSVC(class_weight="balanced", random_state=random_state),
            method="sigmoid",
            cv=3,
        ),
        "complement_nb": ComplementNB(),
    }
    return {
        name: Pipeline([("tfidf", tfidf), ("clf", clf)])
        for name, clf in models.items()
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Train ICU mortality prediction models.")
    parser.add_argument("--data-dir", type=str, required=True, help="Directory containing eICU *.csv.gz files")
    parser.add_argument(
        "--output-dir",
        type=str,
        default="part1_model_development/models",
        help="Output directory for trained artifacts",
    )
    parser.add_argument("--test-size", type=float, default=0.2, help="Test split ratio")
    parser.add_argument("--random-state", type=int, default=42, help="Random seed")
    args = parser.parse_args()

    data_dir = Path(args.data_dir)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    df = _load_training_frame(data_dir)
    print(f"Final training frame size: {df.shape}")
    print("Class distribution:")
    print(df["target"].value_counts(normalize=True).rename({0: "Alive", 1: "Expired"}))

    X_train, X_test, y_train, y_test = train_test_split(
        df["feature_text"],
        df["target"],
        test_size=args.test_size,
        random_state=args.random_state,
        stratify=df["target"],
    )

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=args.random_state)
    scoring = {"roc_auc": "roc_auc", "f1": "f1", "avg_precision": "average_precision"}

    pipelines = build_models(args.random_state)
    results = []

    for name, pipe in pipelines.items():
        print(f"\nTraining and cross-validating: {name}")
        cv_scores = cross_validate(pipe, X_train, y_train, cv=cv, scoring=scoring, n_jobs=-1)
        metrics = {
            "model_name": name,
            "cv_roc_auc_mean": float(np.mean(cv_scores["test_roc_auc"])),
            "cv_roc_auc_std": float(np.std(cv_scores["test_roc_auc"])),
            "cv_f1_mean": float(np.mean(cv_scores["test_f1"])),
            "cv_avg_precision_mean": float(np.mean(cv_scores["test_avg_precision"])),
        }
        results.append(metrics)
        print(metrics)

    leaderboard = pd.DataFrame(results).sort_values(by="cv_roc_auc_mean", ascending=False)
    best_name = leaderboard.iloc[0]["model_name"]
    best_pipeline = pipelines[best_name]
    print("\nModel leaderboard:")
    print(leaderboard)
    print(f"\nBest model selected: {best_name}")

    best_pipeline.fit(X_train, y_train)
    y_prob = best_pipeline.predict_proba(X_test)[:, 1]
    y_pred = (y_prob >= 0.5).astype(int)

    test_metrics = {
        "test_roc_auc": float(roc_auc_score(y_test, y_prob)),
        "test_avg_precision": float(average_precision_score(y_test, y_prob)),
        "test_f1": float(f1_score(y_test, y_pred)),
    }
    print("\nHoldout metrics:")
    print(test_metrics)
    print("\nClassification report (holdout):")
    print(classification_report(y_test, y_pred, target_names=["Alive", "Expired"]))

    joblib.dump(best_pipeline, output_dir / "trained_model.pkl")
    joblib.dump(best_pipeline.named_steps["tfidf"], output_dir / "tfidf_vectorizer.pkl")
    leaderboard.to_csv(output_dir / "model_comparison.csv", index=False)

    metadata = {
        "model_version": datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ"),
        "trained_at_utc": datetime.now(timezone.utc).isoformat(),
        "best_model_name": best_name,
        "target_mapping": {"Alive": 0, "Expired": 1},
        "test_metrics": test_metrics,
    }
    with open(output_dir / "model_metadata.json", "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)

    print(f"\nArtifacts written to: {output_dir.resolve()}")


if __name__ == "__main__":
    main()
