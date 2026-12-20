"""Point-in-time customer feature construction and churn labels."""
from __future__ import annotations

import numpy as np
import pandas as pd


def latest_data_date(tables: dict[str, pd.DataFrame]) -> pd.Timestamp:
    cols = [("customers", "registration_date"), ("subscriptions", "subscription_start_date"),
            ("viewing_activity", "viewing_date"), ("payments", "payment_date"),
            ("support_tickets", "ticket_date"), ("customer_feedback", "feedback_date"),
            ("churn_labels", "churn_date")]
    dates = [tables[t][c].max() for t, c in cols if c in tables[t] and tables[t][c].notna().any()]
    return max(dates).normalize()


def _slope(group: pd.DataFrame) -> float:
    points = group.sort_values("month_index")
    if points.month_index.nunique() < 2:
        return 0.0
    return float(np.polyfit(points.month_index.to_numpy(dtype=float), points.watch_minutes.to_numpy(dtype=float), 1)[0])


def build_customer_features(tables: dict[str, pd.DataFrame], as_of: pd.Timestamp | None = None,
                            lookback_days: int = 180, churn_horizon_days: int = 90,
                            clv_horizon_days: int = 180, with_targets: bool = True) -> pd.DataFrame:
    """Build one row per customer using only events on or before `as_of`.

    Training labels describe churn in the next 90 days and successful payment
    revenue in the next 180 days. Customers already churned at the snapshot are
    excluded from the at-risk training cohort.
    """
    anchor = pd.Timestamp(as_of or (latest_data_date(tables) - pd.Timedelta(days=clv_horizon_days))).normalize()
    start = anchor - pd.Timedelta(days=lookback_days)
    customers = tables["customers"].copy()
    customers["registration_date"] = pd.to_datetime(customers.registration_date, errors="coerce")
    base = customers.set_index("customer_id")[["age", "gender", "country", "acquisition_channel", "customer_segment", "preferred_language", "registration_date"]].copy()
    base["customer_tenure_days"] = (anchor - base.registration_date).dt.days.clip(lower=0)

    subs = tables["subscriptions"].copy()
    subs["subscription_start_date"] = pd.to_datetime(subs.subscription_start_date, errors="coerce")
    subs["subscription_end_date"] = pd.to_datetime(subs.subscription_end_date, errors="coerce")
    prior_subs = subs[subs.subscription_start_date.le(anchor)].sort_values(["customer_id", "subscription_start_date"])
    current = prior_subs[(prior_subs.subscription_end_date.isna()) | prior_subs.subscription_end_date.ge(anchor)]
    current = current.drop_duplicates("customer_id", keep="last").set_index("customer_id")
    # The prediction cohort is customers with a subscription in force at the snapshot.
    base = base.loc[base.index.intersection(current.index)].copy()
    plan_names = tables["subscription_plans"].set_index("plan_id").plan_name
    base["current_plan"] = current.plan_id.map(plan_names).reindex(base.index).fillna("Unknown")
    base["monthly_price"] = pd.to_numeric(current.monthly_price, errors="coerce").reindex(base.index).fillna(0)
    base["auto_renew"] = current.auto_renew.reindex(base.index).map({True: 1, False: 0, "True": 1, "False": 0}).fillna(0)
    changes = prior_subs.groupby("customer_id").agg(plan_changes=("plan_id", "nunique"), subscription_count=("subscription_id", "nunique"))
    base["plan_changes"] = changes.plan_changes.reindex(base.index).fillna(0).sub(1).clip(lower=0)

    view = tables["viewing_activity"].copy()
    view["viewing_date"] = pd.to_datetime(view.viewing_date, errors="coerce")
    view = view[view.viewing_date.between(start, anchor)]
    view["watch_duration_minutes"] = pd.to_numeric(view.watch_duration_minutes, errors="coerce").fillna(0)
    view["month_index"] = ((view.viewing_date.dt.year - start.year) * 12 + view.viewing_date.dt.month - start.month).astype(int)
    va = view.groupby("customer_id").agg(avg_watch_time_per_session=("watch_duration_minutes", "mean"),
        watch_minutes_lookback=("watch_duration_minutes", "sum"), sessions_lookback=("viewing_id", "count"),
        last_viewing=("viewing_date", "max"), active_months=("month_index", "nunique"),
        avg_completion=("completion_percentage", "mean"))
    monthly = view.groupby(["customer_id", "month_index"], as_index=False).agg(watch_minutes=("watch_duration_minutes", "sum"))
    trends = monthly.groupby("customer_id").apply(_slope, include_groups=False)
    va["monthly_watch_time_trend"] = trends
    for col in va:
        base[col] = va[col].reindex(base.index)
    base["days_since_last_activity"] = (anchor - pd.to_datetime(base.pop("last_viewing"), errors="coerce")).dt.days
    base["days_since_last_activity"] = base.days_since_last_activity.fillna(lookback_days + 1).clip(lower=0)
    base["monthly_watch_time_trend"] = base.monthly_watch_time_trend.fillna(0)
    base["login_frequency"] = base.sessions_lookback.fillna(0) / max(lookback_days / 30, 1)
    base["watch_hours_per_week"] = base.watch_minutes_lookback.fillna(0) / (lookback_days / 7 * 60)

    payments = tables["payments"].copy()
    payments["payment_date"] = pd.to_datetime(payments.payment_date, errors="coerce")
    paid = payments[payments.payment_date.le(anchor)]
    recent_pay = paid[paid.payment_date.ge(start)]
    success = paid[pd.to_numeric(paid.amount, errors="coerce").notna() & paid.payment_status.astype(str).str.lower().eq("success")]
    pfeat = recent_pay.assign(_failed=recent_pay.payment_status.astype(str).str.lower().eq("failed").astype(int)).groupby("customer_id").agg(
        failed_payment_count=("_failed", "sum"), payment_count_lookback=("payment_id", "count"))
    base["failed_payment_count"] = pfeat.failed_payment_count.reindex(base.index).fillna(0)
    base["payment_count_lookback"] = pfeat.payment_count_lookback.reindex(base.index).fillna(0)
    base["failed_payment_rate"] = (base.failed_payment_count / base.payment_count_lookback.replace(0, np.nan)).fillna(0)
    base["customer_lifetime_value"] = success.assign(amount=pd.to_numeric(success.amount, errors="coerce").fillna(0)).groupby("customer_id").amount.sum().reindex(base.index).fillna(0)

    tickets = tables["support_tickets"].copy()
    tickets["ticket_date"] = pd.to_datetime(tickets.ticket_date, errors="coerce")
    ticket_window = tickets[tickets.ticket_date.between(start, anchor)]
    tf = ticket_window.groupby("customer_id").agg(support_ticket_count=("ticket_id", "count"),
        avg_resolution_hours=("resolution_time_hours", "mean"), avg_customer_satisfaction=("customer_satisfaction_score", "mean"))
    for c in tf:
        base[c] = tf[c].reindex(base.index)
    base[["support_ticket_count", "avg_resolution_hours"]] = base[["support_ticket_count", "avg_resolution_hours"]].fillna(0)
    base["avg_customer_satisfaction"] = base.avg_customer_satisfaction.fillna(tickets.customer_satisfaction_score.mean())

    feedback = tables["customer_feedback"].copy()
    feedback["feedback_date"] = pd.to_datetime(feedback.feedback_date, errors="coerce")
    fb = feedback[feedback.feedback_date.between(start, anchor)].groupby("customer_id").agg(avg_feedback_rating=("rating", "mean"))
    base["avg_feedback_rating"] = fb.avg_feedback_rating.reindex(base.index).fillna(feedback.rating.mean())
    watch_scale = base.watch_hours_per_week.quantile(.95)
    login_scale = base.login_frequency.quantile(.95)
    watch_scale = float(watch_scale) if pd.notna(watch_scale) and watch_scale > 0 else 1.0
    login_scale = float(login_scale) if pd.notna(login_scale) and login_scale > 0 else 1.0
    base["engagement_score"] = (0.45 * (1 - base.days_since_last_activity / (lookback_days + 1)).clip(0, 1)
        + 0.30 * (base.watch_hours_per_week / watch_scale).clip(0, 1)
        + 0.25 * (base.login_frequency / login_scale).clip(0, 1)) * 100

    labels = tables["churn_labels"].copy()
    labels["churn_date"] = pd.to_datetime(labels.churn_date, errors="coerce")
    labeled = base.join(labels.set_index("customer_id")[["churned", "churn_date", "churn_reason"]], how="left")
    past_churn = labeled.churn_date.notna() & labeled.churn_date.le(anchor)
    labeled = labeled.loc[~past_churn].copy()
    if with_targets:
        upper = anchor + pd.Timedelta(days=churn_horizon_days)
        labeled["churn_next_90d"] = (labeled.churn_date.notna() & labeled.churn_date.gt(anchor) & labeled.churn_date.le(upper)).astype(int)
        future_paid = payments[(payments.payment_date.gt(anchor)) & (payments.payment_date.le(anchor + pd.Timedelta(days=clv_horizon_days))) & payments.payment_status.astype(str).str.lower().eq("success")]
        future_value = future_paid.assign(amount=pd.to_numeric(future_paid.amount, errors="coerce").fillna(0)).groupby("customer_id").amount.sum()
        labeled["clv_next_180d"] = future_value.reindex(labeled.index).fillna(0)
    labeled["feature_snapshot_date"] = anchor
    return labeled.reset_index(names="customer_id")
