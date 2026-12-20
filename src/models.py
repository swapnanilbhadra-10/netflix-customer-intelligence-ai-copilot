"""Train and evaluate churn, customer segmentation and CLV models."""
from __future__ import annotations

from pathlib import Path
import json

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.cluster import KMeans
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression, LinearRegression
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score, mean_absolute_error,
    mean_squared_error, precision_score, r2_score, recall_score, roc_auc_score,
    silhouette_score)
from sklearn.model_selection import train_test_split
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor

TARGETS = {"churn_next_90d", "clv_next_180d", "churned", "churn_date", "churn_reason",
           "feature_snapshot_date", "customer_id", "registration_date"}


def _preprocessor(frame: pd.DataFrame, scale_numeric: bool = False) -> tuple[ColumnTransformer, list[str], list[str]]:
    excluded = TARGETS
    features = [c for c in frame.columns if c not in excluded]
    numeric = frame[features].select_dtypes(include=[np.number, "bool"]).columns.tolist()
    categorical = [c for c in features if c not in numeric]
    num_steps = [("impute", SimpleImputer(strategy="median"))]
    if scale_numeric:
        num_steps.append(("scale", StandardScaler()))
    transformer = ColumnTransformer([
        ("numeric", Pipeline(num_steps), numeric),
        ("categorical", Pipeline([("impute", SimpleImputer(strategy="most_frequent")),
            ("encode", OneHotEncoder(handle_unknown="ignore"))]), categorical),
    ], remainder="drop")
    return transformer, numeric, categorical


def train_models(features: pd.DataFrame, out_dir: Path) -> dict[str, object]:
    """Fit models with a held-out stratified churn evaluation and persist them."""
    out_dir.mkdir(parents=True, exist_ok=True)
    data = features.copy()
    if "churn_next_90d" not in data or data.churn_next_90d.nunique() < 2:
        raise ValueError("The point-in-time snapshot does not contain both churn classes; adjust the data cutoff.")
    y = data.churn_next_90d.astype(int)
    x = data.drop(columns=["churn_next_90d", "clv_next_180d"], errors="ignore")
    prep, numeric, categorical = _preprocessor(x, scale_numeric=True)
    x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=.25, random_state=42, stratify=y)
    candidates = {
        "Logistic Regression": Pipeline([("prep", prep), ("model", LogisticRegression(max_iter=1500, class_weight="balanced", C=.5))]),
        "Random Forest": Pipeline([("prep", prep), ("model", RandomForestClassifier(n_estimators=260, min_samples_leaf=5,
            class_weight="balanced_subsample", max_features="sqrt", random_state=42, n_jobs=-1))]),
    }
    scores: list[dict[str, object]] = []
    fitted = {}
    for name, model in candidates.items():
        folds = min(3, int(y_train.value_counts().min()))
        cv_auc = cross_val_score(model, x_train, y_train,
            cv=StratifiedKFold(n_splits=folds, shuffle=True, random_state=42) if folds >= 2 else 2,
            scoring="roc_auc", n_jobs=1) if folds >= 2 else np.array([])
        model.fit(x_train, y_train)
        probability = model.predict_proba(x_test)[:, 1]
        prediction = (probability >= .35).astype(int)
        auc = float(roc_auc_score(y_test, probability))
        scores.append({"model": name, "roc_auc": auc, "accuracy": float(accuracy_score(y_test, prediction)),
            "precision_at_0_35": float(precision_score(y_test, prediction, zero_division=0)),
            "recall_at_0_35": float(recall_score(y_test, prediction, zero_division=0)),
            "f1_at_0_35": float(f1_score(y_test, prediction, zero_division=0)), "threshold": .35,
            "cross_validated_roc_auc_mean": float(cv_auc.mean()) if len(cv_auc) else None,
            "cross_validated_roc_auc_std": float(cv_auc.std()) if len(cv_auc) else None,
            "confusion_matrix_tn_fp_fn_tp": confusion_matrix(y_test, prediction, labels=[0,1]).ravel().tolist()})
        fitted[name] = model
    winner = max(scores, key=lambda row: float(row["roc_auc"]))["model"]
    selected = fitted[str(winner)]
    selected.fit(x, y)
    churn_path = out_dir / "churn_model.joblib"
    joblib.dump({"pipeline": selected, "features": x.columns.tolist(), "as_of": str(data.feature_snapshot_date.iloc[0])}, churn_path)

    reg_result: dict[str, object] = {"available": False}
    if "clv_next_180d" in data and data.clv_next_180d.nunique() > 1:
        reg_data = data[data.clv_next_180d.notna()].copy()
        y_clv = pd.to_numeric(reg_data.pop("clv_next_180d"), errors="coerce").fillna(0)
        x_clv = reg_data.drop(columns=["churn_next_90d"], errors="ignore")
        xp_train, xp_test, yp_train, yp_test = train_test_split(x_clv, y_clv, test_size=.25, random_state=42)
        reg_prep, _, _ = _preprocessor(x_clv, scale_numeric=True)
        reg_candidates = {
            "Linear Regression": Pipeline([("prep", reg_prep), ("model", LinearRegression())]),
            "Random Forest": Pipeline([("prep", reg_prep), ("model", RandomForestRegressor(n_estimators=220, min_samples_leaf=5, random_state=42, n_jobs=-1))]),
        }
        reg_scores = []
        regs = {}
        for name, model in reg_candidates.items():
            model.fit(xp_train, yp_train)
            estimate = model.predict(xp_test)
            reg_scores.append({"model": name, "mae": float(mean_absolute_error(yp_test, estimate)),
                "rmse": float(np.sqrt(mean_squared_error(yp_test, estimate))), "r2": float(r2_score(yp_test, estimate))})
            regs[name] = model
        reg_winner = min(reg_scores, key=lambda r: r["mae"])["model"]
        reg_model = regs[str(reg_winner)]
        reg_model.fit(x_clv, y_clv)
        joblib.dump({"pipeline": reg_model, "features": x_clv.columns.tolist(), "as_of": str(data.feature_snapshot_date.iloc[0])}, out_dir / "clv_model.joblib")
        reg_result = {"available": True, "winner": reg_winner, "scores": reg_scores}

    cluster_fields = [c for c in ["watch_hours_per_week", "login_frequency", "customer_tenure_days", "customer_lifetime_value",
        "avg_customer_satisfaction", "failed_payment_rate", "days_since_last_activity", "engagement_score"] if c in data]
    cluster_medians = data[cluster_fields].median().fillna(0)
    cluster_data = data[cluster_fields].replace([np.inf, -np.inf], np.nan).fillna(cluster_medians).fillna(0)
    scaler = StandardScaler()
    z = scaler.fit_transform(cluster_data)
    k_scores = []
    for k in range(2, min(7, len(data) - 1)):
        km = KMeans(n_clusters=k, n_init=10, random_state=42)
        lab = km.fit_predict(z)
        k_scores.append({"k": k, "silhouette": float(silhouette_score(z, lab,
            sample_size=min(2000, len(z)), random_state=42))})
    best_k = max(k_scores, key=lambda r: r["silhouette"])["k"] if k_scores else 2
    kmeans = KMeans(n_clusters=int(best_k), n_init=10, random_state=42).fit(z)
    clustered = data[["customer_id", "churn_next_90d"] + cluster_fields].copy()
    clustered["cluster_id"] = kmeans.labels_
    cluster_profile = clustered.groupby("cluster_id").agg(customers=("customer_id", "nunique"),
        churn_rate=("churn_next_90d", "mean"), engagement=("engagement_score", "mean"),
        watch_hours=("watch_hours_per_week", "mean"), tenure_days=("customer_tenure_days", "mean"),
        lifetime_value=("customer_lifetime_value", "mean")).reset_index()
    labels = {}
    risk_cut = cluster_profile.churn_rate.median()
    value_cut = cluster_profile.lifetime_value.median()
    engagement_cut = cluster_profile.engagement.median()
    for row in cluster_profile.itertuples():
        if row.churn_rate >= risk_cut and row.engagement < engagement_cut:
            label = "At-Risk, Low Engagement"
        elif row.lifetime_value >= value_cut and row.churn_rate < risk_cut:
            label = "High-Value Loyal"
        elif row.tenure_days < cluster_profile.tenure_days.median() and row.lifetime_value < value_cut:
            label = "New, Value Building"
        else:
            label = "Steady Subscribers"
        labels[int(row.cluster_id)] = label
    cluster_profile["segment_name"] = cluster_profile.cluster_id.map(labels)
    joblib.dump({"model": kmeans, "scaler": scaler, "features": cluster_fields, "medians": cluster_medians.to_dict(), "names": labels}, out_dir / "segments.joblib")
    cluster_profile.to_csv(out_dir / "segment_profiles.csv", index=False)

    result = {"churn_winner": winner, "churn_scores": scores, "clv": reg_result,
        "cluster_k": int(best_k), "silhouette_scores": k_scores, "cluster_profiles": cluster_profile.to_dict("records"),
        "churn_model": str(churn_path), "training_rows": int(len(data)), "positive_rate": float(y.mean()),
        "interpretation": "Random stratified holdout; 0.35 threshold favors recall for retention triage. This is a retrospective synthetic-data benchmark, not a production validation."}
    (out_dir / "model_metrics.json").write_text(json.dumps(result, indent=2, default=str), encoding="utf-8")
    return result


def predict_customers(features: pd.DataFrame, out_dir: Path) -> pd.DataFrame:
    bundle = joblib.load(out_dir / "churn_model.joblib")
    x = features.reindex(columns=bundle["features"], fill_value=np.nan)
    scores = bundle["pipeline"].predict_proba(x)[:, 1]
    result = features[["customer_id"]].copy()
    result["churn_risk_90d"] = scores
    result["risk_tier"] = pd.cut(scores, [-.001, .25, .55, 1], labels=["Low", "Medium", "High"]).astype(str)
    return result


def assign_segments(features: pd.DataFrame, out_dir: Path) -> pd.DataFrame:
    bundle = joblib.load(out_dir / "segments.joblib")
    x = features.reindex(columns=bundle["features"], fill_value=np.nan).replace([np.inf, -np.inf], np.nan)
    x = x.fillna(pd.Series(bundle["medians"])).fillna(0)
    labels = bundle["model"].predict(bundle["scaler"].transform(x))
    result = features.copy()
    result["segment_id"] = labels
    result["segment_name"] = result.segment_id.map(bundle["names"])
    return result
