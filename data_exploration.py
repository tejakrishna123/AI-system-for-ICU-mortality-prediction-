import argparse
from pathlib import Path

import pandas as pd


def summarize_table(path: Path, sample_rows: int = 2000) -> dict:
    df = pd.read_csv(path, compression="gzip", nrows=sample_rows, low_memory=False)
    text_like_cols = [c for c in df.columns if df[c].dtype == "object"]
    return {
        "table": path.name,
        "rows_sampled": len(df),
        "columns": len(df.columns),
        "text_like_columns": text_like_cols,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Explore eICU demo tables.")
    parser.add_argument(
        "--data-dir",
        type=str,
        required=True,
        help="Directory containing eICU *.csv.gz files.",
    )
    args = parser.parse_args()

    data_dir = Path(args.data_dir)
    if not data_dir.exists():
        raise FileNotFoundError(f"Data directory does not exist: {data_dir}")

    candidates = [
        "patient.csv.gz",
        "diagnosis.csv.gz",
        "admissionDx.csv.gz",
        "note.csv.gz",
        "pastHistory.csv.gz",
    ]
    available = [data_dir / f for f in candidates if (data_dir / f).exists()]

    if not available:
        raise FileNotFoundError(
            "None of the expected eICU files were found. "
            "Expected at least one of: " + ", ".join(candidates)
        )

    print("=== eICU Table Exploration (sample-based) ===")
    for file_path in available:
        summary = summarize_table(file_path)
        print(f"\nTable: {summary['table']}")
        print(f"Rows sampled: {summary['rows_sampled']}")
        print(f"Column count: {summary['columns']}")
        print("Text-like columns:")
        for col in summary["text_like_columns"][:30]:
            print(f"  - {col}")
        if len(summary["text_like_columns"]) > 30:
            print("  - ... (truncated)")


if __name__ == "__main__":
    main()
