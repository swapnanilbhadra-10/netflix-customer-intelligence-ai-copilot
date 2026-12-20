"""Required exploratory visualization set for the portfolio dataset."""
from __future__ import annotations

import pandas as pd
import plotly.express as px

RED = "#E50914"
PALETTE = [RED, "#6e6e6e", "#f5a623", "#3d7eff", "#27ae60", "#aa63ce"]


def build_eda_figures(t: dict[str, pd.DataFrame], f: pd.DataFrame) -> list[tuple[str, object]]:
    customers, subs, plans, view = t["customers"], t["subscriptions"], t["subscription_plans"], t["viewing_activity"]
    tickets, payments, feedback = t["support_tickets"], t["payments"], t["customer_feedback"]
    churn = t["churn_labels"].copy()
    churn["churn_flag"] = churn.churned.astype(str).str.lower().isin(["true", "1"]).astype(int)
    base = customers.merge(churn[["customer_id", "churn_flag"]], on="customer_id", how="left")
    figures: list[tuple[str, object]] = []

    def add(title, fig):
        fig.update_layout(template="plotly_dark", paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)", margin=dict(l=15,r=15,t=50,b=15), title=title)
        figures.append((title, fig))

    add("Customer distribution by country", px.bar(customers.country.value_counts().head(15).sort_values().reset_index(), x="count", y="country", orientation="h", color_discrete_sequence=[RED]))
    add("Customer age distribution", px.histogram(customers, x="age", nbins=25, color_discrete_sequence=[RED]))
    add("Acquisition channel mix", px.bar(customers.acquisition_channel.value_counts().reset_index(), x="acquisition_channel", y="count", color_discrete_sequence=[RED]))
    plan_counts = subs.merge(plans, on="plan_id").groupby("plan_name", as_index=False).size()
    add("Subscription plan distribution", px.pie(plan_counts, names="plan_name", values="size", hole=.55, color_discrete_sequence=PALETTE))
    plan_revenue = subs.merge(plans, on="plan_id").groupby("plan_name", as_index=False).monthly_price.sum()
    add("Revenue mix by plan", px.bar(plan_revenue, x="plan_name", y="monthly_price", color="plan_name", color_discrete_sequence=PALETTE))
    churn_rows = subs[subs.cancellation_date.notna()].assign(month=lambda d: pd.to_datetime(d.cancellation_date, errors="coerce").dt.strftime("%Y-%m")).groupby("month", as_index=False).size()
    add("Cancellations by month", px.line(churn_rows, x="month", y="size", markers=True, color_discrete_sequence=[RED]))
    cancel_plan = subs[subs.cancellation_date.notna()].merge(plans, on="plan_id").groupby("plan_name", as_index=False).size()
    add("Cancellations by plan", px.bar(cancel_plan, x="plan_name", y="size", color="plan_name", color_discrete_sequence=PALETTE))
    add("Watch duration distribution", px.histogram(view, x="watch_duration_minutes", nbins=40, color_discrete_sequence=[RED]))
    add("Session completion distribution", px.histogram(view, x="completion_percentage", nbins=30, color_discrete_sequence=[RED]))
    device = view.groupby("device_type", as_index=False).watch_duration_minutes.sum().sort_values("watch_duration_minutes", ascending=False)
    add("Viewing minutes by device", px.bar(device, x="device_type", y="watch_duration_minutes", color="device_type", color_discrete_sequence=PALETTE))
    country_churn = base.groupby("country", as_index=False).churn_flag.mean().sort_values("churn_flag", ascending=False).head(15)
    add("Churn rate by country", px.bar(country_churn, x="country", y="churn_flag", color="churn_flag", color_continuous_scale=["#666", RED]))
    plan_churn = subs.merge(churn[["customer_id", "churn_flag"]], on="customer_id").merge(plans, on="plan_id").groupby("plan_name", as_index=False).churn_flag.mean()
    add("Churn rate by plan", px.bar(plan_churn, x="plan_name", y="churn_flag", color="churn_flag", color_continuous_scale=["#666", RED]))
    tenure_churn = f.copy()
    tenure_churn["tenure_bucket"] = pd.cut(tenure_churn.customer_tenure_days, [-1,90,365,730,1460,100000], labels=["0–3 mo","3–12 mo","1–2 yr","2–4 yr","4+ yr"])
    add("90-day churn by tenure", px.bar(tenure_churn.groupby("tenure_bucket", observed=False, as_index=False).churn_next_90d.mean(), x="tenure_bucket", y="churn_next_90d", color_discrete_sequence=[RED]))
    engagement = f.assign(engagement_tier=pd.qcut(f.engagement_score.rank(method="first"), 4, labels=["Low","Mid-low","Mid-high","High"]))
    add("90-day churn by engagement tier", px.bar(engagement.groupby("engagement_tier", observed=False, as_index=False).churn_next_90d.mean(), x="engagement_tier", y="churn_next_90d", color_discrete_sequence=[RED]))
    payment = f.assign(has_failed_payment=f.failed_payment_count.gt(0).map({True:"Failed payment",False:"No failed payment"})).groupby("has_failed_payment",as_index=False).churn_next_90d.mean()
    add("Churn by recent payment failure", px.bar(payment, x="has_failed_payment", y="churn_next_90d", color="has_failed_payment", color_discrete_sequence=PALETTE))
    ticket = f.assign(ticket_band=pd.cut(f.support_ticket_count, [-1,0,1,3,1000], labels=["0","1","2–3","4+"])).groupby("ticket_band",observed=False,as_index=False).churn_next_90d.mean()
    add("Churn by support ticket volume", px.bar(ticket, x="ticket_band", y="churn_next_90d", color_discrete_sequence=[RED]))
    tickets["ticket_month"] = pd.to_datetime(tickets.ticket_date, errors="coerce").dt.to_period("M").astype(str)
    ticket_month = tickets.groupby("ticket_month", as_index=False).size()
    add("Support ticket volume trend", px.line(ticket_month, x="ticket_month", y="size", markers=True, color_discrete_sequence=[RED]))
    resolution = tickets.groupby("issue_category", as_index=False).resolution_time_hours.mean().sort_values("resolution_time_hours", ascending=False)
    add("Resolution time by issue category", px.bar(resolution, x="issue_category", y="resolution_time_hours", color_discrete_sequence=[RED]))
    csat = tickets.dropna(subset=["customer_satisfaction_score"]).groupby("issue_category",as_index=False).customer_satisfaction_score.mean().sort_values("customer_satisfaction_score")
    add("Average CSAT by complaint category", px.bar(csat, x="issue_category", y="customer_satisfaction_score", color="customer_satisfaction_score", color_continuous_scale=[RED,"#27ae60"]))
    sentiment = feedback.groupby("sentiment_label", as_index=False).rating.mean()
    add("Feedback rating by supplied sentiment", px.bar(sentiment, x="sentiment_label", y="rating", color="sentiment_label", color_discrete_sequence=PALETTE))
    signup = customers.assign(signup_month=pd.to_datetime(customers.registration_date, errors="coerce").dt.to_period("M").astype(str)).groupby("signup_month", as_index=False).size()
    add("New customer registrations", px.line(signup, x="signup_month", y="size", markers=True, color_discrete_sequence=[RED]))
    genre = view.merge(t["content"][["content_id","genre"]], on="content_id").groupby("genre",as_index=False).watch_duration_minutes.sum().sort_values("watch_duration_minutes",ascending=False).head(15)
    add("Watch time by content genre", px.bar(genre, x="genre", y="watch_duration_minutes", color="genre", color_discrete_sequence=PALETTE))
    status = payments.payment_status.value_counts().rename_axis("payment_status").reset_index(name="count")
    add("Payment status mix", px.pie(status, names="payment_status", values="count", hole=.55, color_discrete_sequence=[RED,"#777"]))
    return figures
