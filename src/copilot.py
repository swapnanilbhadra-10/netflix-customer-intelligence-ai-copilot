"""SQL copilot, support retrieval, reports and retention decision support."""
from __future__ import annotations

import json
import os
import re
from pathlib import Path

import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from src.database import guarded_query

SCHEMA = """customers(customer_id, age, gender, country, registration_date, acquisition_channel, customer_segment, preferred_language),
subscription_plans(plan_id, plan_name, monthly_price, video_quality, max_devices, advertisements),
subscriptions(subscription_id, customer_id, plan_id, subscription_start_date, subscription_end_date, subscription_status, auto_renew, cancellation_date, cancellation_reason, monthly_price),
content(content_id, title, content_type, genre, release_year, duration_minutes, content_language, production_country, maturity_rating),
viewing_activity(viewing_id, customer_id, content_id, viewing_date, watch_duration_minutes, completion_percentage, device_type, login_location, session_duration_minutes),
payments(payment_id, customer_id, subscription_id, payment_date, amount, payment_method, payment_status, failed_payment_reason),
support_tickets(ticket_id, customer_id, ticket_date, issue_category, issue_subcategory, priority, ticket_status, resolution_time_hours, customer_satisfaction_score, ticket_description),
customer_feedback(feedback_id, customer_id, feedback_date, rating, feedback_text, sentiment_label),
churn_labels(customer_id, churned, churn_date, churn_reason)."""


def hosted_llm_enabled() -> bool:
    """Require an explicit opt-in as well as a key before using paid endpoints."""
    return os.getenv("ENABLE_HOSTED_LLM", "false").lower() in {"1", "true", "yes"} and bool(os.getenv("OPENAI_API_KEY"))


def generate_sql(question: str) -> str:
    """Generate a query by local intent routing; optional LLM generation is added below."""
    q = question.lower()
    if hosted_llm_enabled():
        try:
            from openai import OpenAI
            client = OpenAI(api_key=os.environ["OPENAI_API_KEY"])
            response = client.chat.completions.create(model=os.getenv("OPENAI_MODEL", "gpt-4o-mini"), temperature=0,
                messages=[{"role":"system", "content":f"Return one SQLite SELECT only, with actual tables/columns from this schema. No markdown. Never guess columns. Schema: {SCHEMA}"},
                    {"role":"user", "content":question}], max_tokens=500)
            return response.choices[0].message.content.strip().removeprefix("```sql").removesuffix("```").strip()
        except Exception:
            pass
    if "plan" in q and "churn" in q:
        return "SELECT p.plan_name, COUNT(*) AS customers, AVG(CASE WHEN c.churned = 1 THEN 1.0 ELSE 0 END) AS churn_rate FROM subscriptions s JOIN subscription_plans p ON p.plan_id=s.plan_id JOIN churn_labels c ON c.customer_id=s.customer_id GROUP BY p.plan_name ORDER BY churn_rate DESC"
    if "country" in q and "churn" in q:
        return "SELECT u.country, COUNT(*) AS customers, AVG(CASE WHEN c.churned = 1 THEN 1.0 ELSE 0 END) AS churn_rate FROM customers u JOIN churn_labels c ON c.customer_id=u.customer_id GROUP BY u.country ORDER BY churn_rate DESC"
    if "failed payment" in q or "payment failure" in q:
        return "SELECT payment_status, COUNT(*) AS payments, ROUND(AVG(amount), 2) AS average_amount FROM payments GROUP BY payment_status ORDER BY payments DESC"
    if "revenue" in q or "monthly price" in q:
        return "SELECT p.plan_name, COUNT(*) AS subscription_rows, ROUND(SUM(s.monthly_price),2) AS monthly_revenue FROM subscriptions s JOIN subscription_plans p ON p.plan_id=s.plan_id WHERE s.subscription_status='Active' GROUP BY p.plan_name ORDER BY monthly_revenue DESC"
    if "ticket" in q or "complaint" in q or "support" in q:
        return "SELECT issue_category, COUNT(*) AS tickets, ROUND(AVG(customer_satisfaction_score),2) AS average_satisfaction FROM support_tickets GROUP BY issue_category ORDER BY tickets DESC"
    if "watch" in q or "view" in q or "engagement" in q:
        return "SELECT device_type, COUNT(*) AS sessions, ROUND(SUM(watch_duration_minutes),0) AS watch_minutes FROM viewing_activity GROUP BY device_type ORDER BY watch_minutes DESC"
    if "churn" in q or "risk" in q:
        return "SELECT COUNT(*) AS customers, SUM(CASE WHEN churned=1 THEN 1 ELSE 0 END) AS churned_customers, AVG(CASE WHEN churned=1 THEN 1.0 ELSE 0 END) AS churn_rate FROM churn_labels"
    return "SELECT 'Try asking about churn, revenue, plans, countries, payments, support tickets, or viewing activity.' AS suggestion"


def run_sql_question(question: str, db_path: Path, log_path: Path) -> tuple[str, pd.DataFrame]:
    sql = generate_sql(question)
    try:
        result = guarded_query(db_path, sql)
        log_path.parent.mkdir(parents=True, exist_ok=True)
        from src.database import log_query
        log_query(log_path, question, sql, "success", f"{len(result)} rows returned")
        return sql, result
    except Exception as exc:
        from src.database import log_query
        log_query(log_path, question, sql, "blocked_or_error", str(exc))
        raise


class SupportRetriever:
    def __init__(self, tickets: pd.DataFrame, feedback: pd.DataFrame):
        parts = []
        for frame, id_col, date_col, text_col, kind in [
            (tickets, "ticket_id", "ticket_date", "ticket_description", "Support ticket"),
            (feedback, "feedback_id", "feedback_date", "feedback_text", "Customer feedback"),
        ]:
            temp = frame[[id_col, date_col, text_col] + (["customer_id"] if "customer_id" in frame else [])].copy()
            temp.columns = ["record_id", "record_date", "text"] + (["customer_id"] if "customer_id" in frame else [])
            temp["source"] = kind
            parts.append(temp)
        self.docs = pd.concat(parts, ignore_index=True).dropna(subset=["text"])
        self.vectorizer = TfidfVectorizer(stop_words="english", max_features=12000, ngram_range=(1, 2), min_df=1)
        self.matrix = self.vectorizer.fit_transform(self.docs.text.astype(str).tolist())

    def search(self, question: str, k: int = 6) -> pd.DataFrame:
        query = self.vectorizer.transform([question])
        scores = cosine_similarity(query, self.matrix).ravel()
        idx = scores.argsort()[-k:][::-1]
        result = self.docs.iloc[idx].copy()
        result["relevance"] = scores[idx]
        return result[result.relevance > 0].reset_index(drop=True)


def summarize_support(question: str, matches: pd.DataFrame) -> str:
    if matches.empty:
        return "No matching text records were found for that wording."
    if hosted_llm_enabled():
        try:
            from openai import OpenAI
            items = [{"id": row.record_id, "source": row.source, "text": str(row.text)[:600]} for row in matches.itertuples()]
            response = OpenAI(api_key=os.environ["OPENAI_API_KEY"]).chat.completions.create(
                model=os.getenv("OPENAI_MODEL", "gpt-4o-mini"), temperature=0,
                messages=[{"role":"system", "content":"Summarize only the supplied customer records. Separate patterns from facts. Cite record IDs and never infer a population rate from a retrieval sample."},
                    {"role":"user", "content":json.dumps({"question":question,"records":items})}], max_tokens=350)
            return response.choices[0].message.content
        except Exception:
            pass
    themes = matches.text.astype(str).str.lower().str.extractall(r"\b(payment|billing|login|buffer|quality|cancel|refund|device|price|renew|support|content|app)\b")[0].value_counts()
    top = ", ".join(f"{term} ({count})" for term, count in themes.head(4).items()) or "a range of account and viewing issues"
    return f"Retrieved **{len(matches)}** relevant customer records. Recurring terms in this sample include {top}. This is a retrieval summary, not a population-wide prevalence estimate."


def explain_prediction(row: pd.Series, score: float) -> str:
    factors = []
    if row.get("days_since_last_activity", 0) > 45: factors.append(f"no viewing for {int(row.days_since_last_activity)} days")
    if row.get("monthly_watch_time_trend", 0) < -30: factors.append("recent viewing is declining")
    if row.get("failed_payment_count", 0) >= 1: factors.append(f"{int(row.failed_payment_count)} recent failed payment(s)")
    if row.get("avg_customer_satisfaction", 5) <= 2.5: factors.append("low recent support satisfaction")
    if row.get("support_ticket_count", 0) >= 2: factors.append(f"{int(row.support_ticket_count)} recent support tickets")
    evidence = "; ".join(factors) if factors else "no single recent warning signal dominates the available features"
    facts = f"The model estimates a **{score:.0%} chance of churn within 90 days**. Available signals: {evidence}. This is triage support based on the supplied synthetic portfolio data."
    if hosted_llm_enabled():
        try:
            from openai import OpenAI
            context = {key: row.get(key) for key in ["days_since_last_activity", "monthly_watch_time_trend",
                "failed_payment_count", "failed_payment_rate", "avg_customer_satisfaction", "support_ticket_count",
                "current_plan", "customer_lifetime_value", "segment_name"] if key in row.index}
            response = OpenAI(api_key=os.environ["OPENAI_API_KEY"]).chat.completions.create(
                model=os.getenv("OPENAI_MODEL", "gpt-4o-mini"), temperature=0,
                messages=[{"role":"system", "content":"Explain this model prediction using only the provided probability and feature values. Clearly distinguish the calculated probability from interpretation. Do not claim causation or invent thresholds."},
                    {"role":"user", "content":json.dumps({"calculated_probability":score,"signals":context,"rule_summary":facts},default=str)}], max_tokens=260)
            return f"{facts}\n\n**AI interpretation**\n\n{response.choices[0].message.content}"
        except Exception:
            pass
    return facts


def retention_action(row: pd.Series, risk: float) -> str:
    value = float(row.get("customer_lifetime_value", 0) or 0)
    if risk >= .55 and value >= 250:
        action = "High priority: personal support outreach, resolve the specific billing or service issue, then offer a tailored plan review."
    elif risk >= .55:
        action = "High risk: send a low-cost in-app re-engagement message and offer help with the recent friction point."
    elif risk >= .25:
        action = "Watch list: monitor engagement and payment status; test a content-led reminder before discounting."
    else:
        action = "Maintain: continue regular recommendations and avoid an unnecessary retention discount."
    if hosted_llm_enabled():
        try:
            from openai import OpenAI
            context = {key: row.get(key) for key in ["current_plan", "segment_name", "customer_lifetime_value",
                "failed_payment_count", "support_ticket_count", "avg_customer_satisfaction",
                "days_since_last_activity", "monthly_watch_time_trend"] if key in row.index}
            response = OpenAI(api_key=os.environ["OPENAI_API_KEY"]).chat.completions.create(
                model=os.getenv("OPENAI_MODEL", "gpt-4o-mini"), temperature=.2,
                messages=[{"role":"system", "content":"Personalize a concise retention recommendation using only the supplied signals and base action. Do not invent customer details, discounts, or contact history. Keep the recommendation respectful and low-friction."},
                    {"role":"user", "content":json.dumps({"risk_probability":risk,"signals":context,"base_action":action},default=str)}], max_tokens=220)
            return response.choices[0].message.content
        except Exception:
            pass
    return action


def business_report(metrics: dict[str, object], period: str) -> str:
    facts = (f"Period: {period}. Customer base at period start: {metrics.get('customers', 0):,}. Observed churn: {metrics.get('churn_rate', 0):.1%}. "
        f"Successful-payment revenue in period: ${metrics.get('monthly_revenue', 0):,.0f}. High risk at current snapshot: {metrics.get('high_risk', 0):,}. "
        f"Average support satisfaction: {metrics.get('avg_satisfaction', 0):.2f}/5.")
    if hosted_llm_enabled():
        try:
            from openai import OpenAI
            response = OpenAI(api_key=os.environ["OPENAI_API_KEY"]).chat.completions.create(
                model=os.getenv("OPENAI_MODEL", "gpt-4o-mini"), temperature=.2,
                messages=[{"role":"system", "content":"Draft a concise executive brief. Label the supplied figures as calculated facts and label any interpretation or suggestion as interpretation. Do not invent metrics."},
                          {"role":"user", "content":facts}], max_tokens=450)
            return f"**Calculated facts**\n\n{facts}\n\n**AI interpretation and actions**\n\n{response.choices[0].message.content}"
        except Exception:
            pass
    return f"**Calculated facts**\n\n{facts}\n\n**Interpretation**\n\nPrioritize high-risk customers with recent viewing decline or billing friction. Validate the period definition and compare with the prior equivalent period before deciding on a retention campaign."


def root_cause_summary(region: str, customers: pd.DataFrame, scores: pd.DataFrame,
                       tables: dict[str, pd.DataFrame], period_start: pd.Timestamp | None = None,
                       period_end: pd.Timestamp | None = None) -> str:
    cohort = customers[customers.country.eq(region)]
    if cohort.empty:
        return "No customer records are available for that region."
    ids = set(cohort.customer_id)
    end = pd.Timestamp(period_end or max(tables["payments"].payment_date.max(), tables["viewing_activity"].viewing_date.max())).normalize()
    start = pd.Timestamp(period_start or end - pd.Timedelta(days=30)).normalize()
    span = max(1, (end - start).days)
    prior_start = start - pd.Timedelta(days=span)
    churn = tables["churn_labels"].copy()
    churn["churn_date"] = pd.to_datetime(churn.churn_date, errors="coerce")
    registration = cohort.set_index("customer_id").registration_date
    labels = churn.set_index("customer_id")

    def churn_rate(lo, hi):
        eligible = registration[registration.le(lo)].index
        past = set(labels.loc[labels.churn_date.lt(lo)].index)
        at_risk = set(eligible) - past
        exits = set(labels.loc[labels.churn_date.between(lo, hi)].index) & at_risk
        return len(exits) / max(1, len(at_risk)), len(at_risk), len(exits)

    rate, at_risk, exits = churn_rate(start, end)
    prior_rate, _, prior_exits = churn_rate(prior_start, start)
    pay = tables["payments"][tables["payments"].customer_id.isin(ids)].copy()
    pay["payment_date"] = pd.to_datetime(pay.payment_date, errors="coerce")
    def failure_rate(lo, hi):
        rows = pay[pay.payment_date.between(lo, hi)]
        return float(rows.payment_status.astype(str).str.lower().eq("failed").mean()) if len(rows) else 0.0, len(rows)
    failed, payments_n = failure_rate(start, end)
    prior_failed, _ = failure_rate(prior_start, start)
    view = tables["viewing_activity"][tables["viewing_activity"].customer_id.isin(ids)].copy()
    view["viewing_date"] = pd.to_datetime(view.viewing_date, errors="coerce")
    def watch_mean(lo, hi):
        rows = view[view.viewing_date.between(lo, hi)]
        return float(pd.to_numeric(rows.watch_duration_minutes, errors="coerce").sum() / max(1, len(ids)))
    watch, prior_watch = watch_mean(start, end), watch_mean(prior_start, start)
    tickets = tables["support_tickets"][tables["support_tickets"].customer_id.isin(ids)].copy()
    tickets["ticket_date"] = pd.to_datetime(tickets.ticket_date, errors="coerce")
    def satisfaction(lo, hi):
        values = pd.to_numeric(tickets.loc[tickets.ticket_date.between(lo, hi), "customer_satisfaction_score"], errors="coerce").dropna()
        return float(values.mean()) if len(values) else float("nan"), len(values)
    csat, csat_n = satisfaction(start, end)
    prior_csat, _ = satisfaction(prior_start, start)
    facts = (f"**Calculated regional facts ({start.date()} to {end.date()}):** {at_risk:,} customers at risk at period start; "
        f"{exits:,} exits ({rate:.1%}, versus {prior_rate:.1%} and {prior_exits:,} exits in the prior equal-length period); "
        f"payment failure rate {failed:.1%} across {payments_n:,} payments (prior {prior_failed:.1%}); "
        f"watch minutes/customer {watch:,.0f} (prior {prior_watch:,.0f}); ticket CSAT {csat:.2f}/5 across {csat_n:,} ratings (prior {prior_csat:.2f}). "
        "**Interpretation:** these are correlated operating signals. They can prioritize investigation, but this comparison does not establish causation.")
    if hosted_llm_enabled():
        try:
            from openai import OpenAI
            response = OpenAI(api_key=os.environ["OPENAI_API_KEY"]).chat.completions.create(
                model=os.getenv("OPENAI_MODEL", "gpt-4o-mini"), temperature=0,
                messages=[{"role":"system", "content":"Explain the provided regional metrics. Do not add metrics, assert causality, or introduce facts outside the supplied values. State when evidence is inconclusive."},
                    {"role":"user", "content":facts}], max_tokens=260)
            return f"{facts}\n\n**AI interpretation**\n\n{response.choices[0].message.content}"
        except Exception:
            pass
    return facts
