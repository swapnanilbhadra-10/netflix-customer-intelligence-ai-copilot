"""Reproducible ETL and model training entry point."""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from src.data_processing import clean_tables, load_raw_tables, write_clean_tables
from src.features import build_customer_features, latest_data_date
from src.models import predict_customers, train_models
from src.database import build_database

PROJECT = Path(__file__).resolve().parents[1]
PROCESSED = PROJECT / "data" / "processed"
MODELS = PROJECT / "work" / "models"


def run_pipeline() -> dict[str, object]:
    raw = load_raw_tables()
    tables, audit = clean_tables(raw)
    write_clean_tables(tables, audit, PROCESSED)
    build_database(tables, PROJECT / "work" / "analytics.db")
    end_date = latest_data_date(tables)
    anchor = end_date - pd.Timedelta(days=180)
    training = build_customer_features(tables, as_of=anchor, with_targets=True)
    training.to_csv(PROCESSED / "customer_training_features.csv", index=False)
    metrics = train_models(training, MODELS)
    current = build_customer_features(tables, as_of=end_date, with_targets=False)
    current.to_csv(PROCESSED / "customer_current_features.csv", index=False)
    predictions = predict_customers(current, MODELS)
    predictions.to_csv(PROCESSED / "customer_churn_scores.csv", index=False)
    report = {"source_rows": {k: int(len(v)) for k, v in raw.items()},
        "cleaned_rows": {k: int(len(v)) for k, v in tables.items()}, "snapshot_date": str(anchor.date()),
        "current_date": str(end_date.date()), "audit_rows": audit.to_dict("records"), "model_metrics": metrics}
    (PROCESSED / "pipeline_run.json").write_text(json.dumps(report, indent=2, default=str), encoding="utf-8")
    return report


if __name__ == "__main__":
    import pprint
    pprint.pp(run_pipeline())
