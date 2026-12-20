"""Raw-file loading and documented data quality remediation."""
from __future__ import annotations

from pathlib import Path
import re

import numpy as np
import pandas as pd

RAW_DIR = Path(__file__).resolve().parents[1] / "work" / "source_data"
FILES = {
    "customers": "customers",
    "subscription_plans": "subscription_plans",
    "subscriptions": "subscriptions",
    "content": "content",
    "viewing_activity": "viewing_activity",
    "payments": "payments",
    "support_tickets": "support_tickets",
    "customer_feedback": "customer_feedback",
    "churn_labels": "churn_labels",
}
DATE_COLUMNS = {
    "customers": ["registration_date"],
    "subscriptions": ["subscription_start_date", "subscription_end_date", "cancellation_date"],
    "viewing_activity": ["viewing_date"],
    "payments": ["payment_date"],
    "support_tickets": ["ticket_date"],
    "customer_feedback": ["feedback_date"],
    "churn_labels": ["churn_date"],
}


def _locate(stem: str) -> Path:
    matches = sorted(RAW_DIR.glob(f"{stem}*.csv"))
    if not matches:
        raise FileNotFoundError(f"Expected {stem}*.csv in {RAW_DIR}")
    return matches[0]


def _canonical_country(value: object) -> object:
    if pd.isna(value) or not str(value).strip():
        return pd.NA
    raw = re.sub(r"[^a-z]", "", str(value).lower())
    aliases = {
        "in": "India", "bharat": "India", "india": "India",
        "uk": "United Kingdom", "gb": "United Kingdom", "britain": "United Kingdom",
        "unitedkingdom": "United Kingdom", "greatbritain": "United Kingdom",
        "us": "United States", "usa": "United States", "unitedstates": "United States",
        "uae": "United Arab Emirates", "southkorea": "South Korea", "korea": "South Korea",
    }
    if raw in aliases:
        return aliases[raw]
    return " ".join(word.capitalize() for word in str(value).strip().replace(".", "").split())


def _canonical_device(value: object) -> object:
    if pd.isna(value) or not str(value).strip():
        return "Unknown"
    key = re.sub(r"[^a-z]", "", str(value).lower())
    aliases = {
        "phone": "Mobile", "mobilephone": "Mobile", "mobile": "Mobile",
        "smarttv": "Smart TV", "tv": "Smart TV", "television": "Smart TV",
        "pc": "Laptop", "computer": "Laptop", "laptop": "Laptop",
        "tablet": "Tablet", "gamingconsole": "Gaming Console", "console": "Gaming Console",
    }
    return aliases.get(key, str(value).strip().title())


def load_raw_tables(raw_dir: Path | None = None) -> dict[str, pd.DataFrame]:
    """Read the nine supplied CSVs by their stable filename prefixes."""
    global RAW_DIR
    if raw_dir is not None:
        RAW_DIR = Path(raw_dir)
    tables = {name: pd.read_csv(_locate(stem), low_memory=False) for name, stem in FILES.items()}
    return tables


def clean_tables(raw: dict[str, pd.DataFrame]) -> tuple[dict[str, pd.DataFrame], pd.DataFrame]:
    """Clean types, categories and outliers; return cleaned tables and audit log."""
    tables = {name: frame.copy() for name, frame in raw.items()}
    audit: list[dict[str, object]] = []

    for name, columns in DATE_COLUMNS.items():
        for col in columns:
            if col in tables[name]:
                original = tables[name][col]
                parsed = pd.to_datetime(original, errors="coerce")
                invalid = original.notna() & parsed.isna() & original.astype(str).ne("")
                if invalid.any():
                    audit.append({"table": name, "issue": f"invalid_{col}", "rows": int(invalid.sum()), "action": "coerced to null; excluded from date-window aggregations"})
                tables[name][col] = parsed

    customers = tables["customers"]
    exact_dupes = int(customers.duplicated().sum())
    customers = customers.drop_duplicates()
    key_dupes = int(customers.duplicated("customer_id", keep="last").sum())
    customers = customers.sort_values("registration_date").drop_duplicates("customer_id", keep="last")
    audit.append({"table": "customers", "issue": "duplicate_customer_rows", "rows": exact_dupes + key_dupes, "action": "exact rows removed; remaining duplicate IDs reduced to most recent registration row"})
    if "age" in customers:
        age = pd.to_numeric(customers.age, errors="coerce")
        invalid = age.notna() & ~age.between(13, 100)
        audit.append({"table": "customers", "issue": "implausible_age", "rows": int(invalid.sum()), "action": "values outside 13–100 set to null"})
        customers["age"] = age.mask(invalid)
    for col in ["country", "login_location"]:
        if col in customers:
            customers[col] = customers[col].map(_canonical_country).astype("string")
    tables["customers"] = customers.reset_index(drop=True)

    viewing = tables["viewing_activity"]
    for col in ["watch_duration_minutes", "session_duration_minutes"]:
        vals = pd.to_numeric(viewing[col], errors="coerce")
        cap = float(vals.quantile(.99))
        n = int((vals > cap).sum())
        viewing[col] = vals.clip(lower=0, upper=cap)
        audit.append({"table": "viewing_activity", "issue": f"{col}_outliers", "rows": n, "action": f"winsorized to p99 ({cap:.1f}) and floored at zero"})
    viewing["completion_percentage"] = pd.to_numeric(viewing["completion_percentage"], errors="coerce").clip(0, 100)
    viewing["device_type"] = viewing["device_type"].map(_canonical_device)
    viewing["login_location"] = viewing["login_location"].map(_canonical_country).astype("string")
    tables["viewing_activity"] = viewing

    payments = tables["payments"]
    amount = pd.to_numeric(payments["amount"], errors="coerce")
    cap = float(amount[amount >= 0].quantile(.99))
    outlier_n = int((amount > cap).sum())
    payments["amount"] = amount.clip(lower=0, upper=cap)
    audit.append({"table": "payments", "issue": "payment_amount_outliers", "rows": outlier_n, "action": f"negative/anomalous values floored or winsorized to p99 ({cap:.2f}) for analytics; raw retained in source"})
    tables["payments"] = payments

    tickets = tables["support_tickets"]
    tickets["customer_satisfaction_score"] = pd.to_numeric(tickets["customer_satisfaction_score"], errors="coerce").clip(1, 5)
    tables["support_tickets"] = tickets
    feedback = tables["customer_feedback"]
    feedback["rating"] = pd.to_numeric(feedback["rating"], errors="coerce").clip(1, 5)
    tables["customer_feedback"] = feedback

    plans = tables["subscriptions"].sort_values(["customer_id", "subscription_start_date"])
    pay = tables["payments"].sort_values("payment_date")
    plan_ref = plans[["customer_id", "subscription_id", "subscription_start_date", "subscription_end_date"]].dropna(subset=["subscription_start_date"])
    if pay["subscription_id"].isna().all():
        linked = pd.merge_asof(pay, plan_ref.sort_values("subscription_start_date"), by="customer_id", left_on="payment_date", right_on="subscription_start_date", direction="backward", allow_exact_matches=True, suffixes=("", "_matched"))
        matched_id = "subscription_id_matched" if "subscription_id_matched" in linked else "subscription_id"
        in_window = linked[matched_id].notna() & (linked["subscription_end_date"].isna() | (linked["payment_date"] <= linked["subscription_end_date"]))
        linked["subscription_id"] = linked[matched_id].where(in_window, pd.NA)
        linked["subscription_link_status"] = np.where(in_window, "matched_by_customer_date_window", "unmatched")
        tables["payments"] = linked.sort_index().drop(columns=["subscription_id_matched", "subscription_start_date", "subscription_end_date"], errors="ignore")
        audit.append({"table": "payments", "issue": "blank_subscription_id", "rows": int(in_window.sum()), "action": "resolved using customer_id and most recent subscription window containing payment_date"})

    return tables, pd.DataFrame(audit)


def write_clean_tables(tables: dict[str, pd.DataFrame], audit: pd.DataFrame, out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    for name, frame in tables.items():
        frame.to_csv(out_dir / f"{name}.csv", index=False)
    audit.to_csv(out_dir / "data_quality_audit.csv", index=False)
