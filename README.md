# ICU Mortality Prediction Challenge Submission

This repository contains an end-to-end implementation for ICU mortality prediction from clinical text using the eICU demo dataset.

## Repository Structure

```text
submission/
├── README.md
├── requirements.txt
├── part1_model_development/
│   ├── model_development.py
│   ├── data_exploration.py
│   └── models/
├── part2_deployment/
│   ├── app.py
│   ├── Dockerfile
│   ├── docker-compose.yml
│   └── README.md
└── part3_documentation/
    └── MODEL_CARD.md
```

## Setup

```bash
cd submission
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Part 1 - Train the Model

1. Download and extract the eICU demo tables from PhysioNet.
2. Point scripts to the folder containing `.csv.gz` files.

Optional data exploration:

```bash
python part1_model_development/data_exploration.py --data-dir /path/to/eicu-csv-folder
```

Train and save model artifacts:

```bash
python part1_model_development/model_development.py \
  --data-dir /path/to/eicu-csv-folder \
  --output-dir part1_model_development/models
```

Generated artifacts:
- `part1_model_development/models/trained_model.pkl`
- `part1_model_development/models/tfidf_vectorizer.pkl`
- `part1_model_development/models/model_comparison.csv`
- `part1_model_development/models/model_metadata.json`

## Part 2 - Run the API

See `part2_deployment/README.md`.

Quick start:

```bash
cd part2_deployment
docker compose up --build
```

## Part 3 - Model Card

The model card is available at:
- `part3_documentation/MODEL_CARD.md`

## AI Tool Usage Note

Example wording you can keep/update:

> AI tools were used to accelerate boilerplate generation (project scaffolding, API skeleton, and documentation drafting). All modeling choices, feature engineering logic, and evaluation setup were reviewed and adjusted manually.
