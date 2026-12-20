"""Netflix Customer Intelligence & AI Analytics Copilot."""
from __future__ import annotations

import json
import os
from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st
from dotenv import load_dotenv

from src.data_processing import clean_tables, load_raw_tables, write_clean_tables
from src.database import build_database
from src.eda import build_eda_figures
from src.features import build_customer_features, latest_data_date
from src.models import assign_segments, predict_customers, train_models
from src.copilot import (SupportRetriever, business_report, explain_prediction,
    hosted_llm_enabled, retention_action, root_cause_summary, run_sql_question, summarize_support)

PROJECT = Path(__file__).resolve().parent
ARTIFACTS = PROJECT / "work" / "models"
DB_PATH = PROJECT / "work" / "analytics.db"
AUDIT_PATH = PROJECT / "work" / "query_audit.csv"
RED = "#E50914"
load_dotenv(PROJECT / ".env")

st.set_page_config(page_title="Netflix Customer Intelligence", page_icon="▶", layout="wide")
st.markdown("""<style>
  .stApp {background: radial-gradient(ellipse at 88% 0%, #231016 0%, #111111 44%, #0c0c0c 100%);}
  [data-testid="stSidebar"] {background:#101010;border-right:1px solid #2b2022;}
  h1,h2,h3 {letter-spacing:-.025em;} .eyebrow {color:#e50914;font-size:.76rem;font-weight:800;letter-spacing:.18em;text-transform:uppercase;}
  [data-testid="stMetric"] {background:linear-gradient(145deg,#1c1c1c,#131313);padding:18px 20px;border:1px solid #303030;border-radius:14px;}
  div[data-testid="stAlert"] {border-radius:12px;} .stButton button {border-radius:9px;}
</style>""", unsafe_allow_html=True)


@st.cache_resource(show_spinner="Cleaning the source tables and preparing customer models…")
def load_workspace():
    raw = load_raw_tables()
    tables, audit = clean_tables(raw)
    processed = PROJECT / "data" / "processed"
    write_clean_tables(tables, audit, processed)
    source_files = list((PROJECT / "work" / "source_data").glob("*.csv"))
    newest_source = max((path.stat().st_mtime for path in source_files), default=0)
    if not DB_PATH.exists() or DB_PATH.stat().st_mtime < newest_source:
        build_database(tables, DB_PATH)
    latest = latest_data_date(tables)
    training_anchor = latest - pd.Timedelta(days=180)
    train_features = build_customer_features(tables, as_of=training_anchor, with_targets=True)
    metrics_path = ARTIFACTS / "model_metrics.json"
    metrics_stale = not (ARTIFACTS / "model_metrics.json").exists() or (ARTIFACTS / "model_metrics.json").stat().st_mtime < newest_source
    if metrics_stale or not (ARTIFACTS / "churn_model.joblib").exists() or not (ARTIFACTS / "segments.joblib").exists():
        metrics = train_models(train_features, ARTIFACTS)
    else:
        metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
    current = build_customer_features(tables, as_of=latest, with_targets=False)
    train_features.to_csv(processed / "customer_training_features.csv", index=False)
    current.to_csv(processed / "customer_current_features.csv", index=False)
    scores = predict_customers(current, ARTIFACTS)
    scores.to_csv(processed / "customer_churn_scores.csv", index=False)
    current = current.merge(scores, on="customer_id", how="left")
    current = assign_segments(current, ARTIFACTS)
    return raw, tables, audit, train_features, current, metrics, latest


@st.cache_resource(show_spinner=False)
def load_support_retriever(tickets, feedback):
    return SupportRetriever(tickets, feedback)


try:
    raw_tables, tables, audit, training_features, current, model_metrics, data_end = load_workspace()
except Exception as exc:
    st.error(f"The data pipeline could not start: {exc}")
    st.markdown("Confirm Python 3.10+ and install dependencies with `pip install -r requirements.txt`. Source CSVs must remain in `work/source_data/`.")
    st.stop()

churn_labels = tables["churn_labels"].copy()
churn_labels["churned_flag"] = churn_labels.churned.astype(str).str.lower().isin(["true", "1"]).astype(int)
observed_churn = float(churn_labels.churned_flag.mean())
scores = current[["customer_id", "churn_risk_90d", "risk_tier", "segment_id", "segment_name"]]
customer_view = tables["customers"].merge(churn_labels[["customer_id", "churned_flag"]], on="customer_id", how="left").merge(scores, on="customer_id", how="left")
if "country" not in customer_view:
    customer_view["country"] = "Unknown"

with st.sidebar:
    st.markdown(f"<div style='font-size:36px;font-weight:900;color:{RED};line-height:1'>N</div><div class='eyebrow'>CUSTOMER INTELLIGENCE</div>", unsafe_allow_html=True)
    st.markdown("## Netflix Analytics")
    page = st.radio("Workspace", ["Executive overview", "Customer analytics", "Churn & retention", "Segments", "Analytics copilot", "Support intelligence", "Business reports", "Data quality & EDA"], label_visibility="collapsed")
    st.divider()
    st.caption(f"9 source tables · {sum(len(v) for v in raw_tables.values()):,} raw rows")
    st.caption(f"Data through {data_end.date()}")
    st.caption("Portfolio dataset modeled on a streaming subscription business")


def figure_style(fig):
    fig.update_layout(template="plotly_dark", paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)", margin=dict(l=12,r=12,t=48,b=12), font_color="#d8d8d8")
    return fig


def kpis():
    m1,m2,m3,m4,m5=st.columns(5)
    m1.metric("Customers", f"{len(tables['customers']):,}")
    m2.metric("Observed churn", f"{observed_churn:.1%}")
    m3.metric("Active subscribers", f"{int(current.customer_id.nunique()):,}")
    m4.metric("Revenue at risk", f"${(current.monthly_price*current.churn_risk_90d).sum():,.0f}/mo")
    m5.metric("Avg. support CSAT", f"{tables['support_tickets'].customer_satisfaction_score.mean():.2f}/5")


if page == "Executive overview":
    st.markdown("<div class='eyebrow'>RETENTION AND REVENUE CONTROL ROOM</div>", unsafe_allow_html=True)
    st.title("Know who’s at risk. Decide what to do next.")
    st.caption(f"Customer behavior, billing health, and support signals joined across the supplied data · latest source activity {data_end.date()}")
    kpis()
    left,right=st.columns([1.2,1])
    with left:
        st.subheader("Churn by subscription plan")
        plan_labels=tables["subscriptions"].merge(tables["subscription_plans"],on="plan_id").merge(churn_labels[["customer_id","churned_flag"]],on="customer_id")
        plan_churn=plan_labels.groupby("plan_name",as_index=False).agg(churn_rate=("churned_flag","mean"),customers=("customer_id","nunique"))
        st.plotly_chart(figure_style(px.bar(plan_churn,x="plan_name",y="churn_rate",color="churn_rate",text_auto=".0%",color_continuous_scale=["#6b6b6b",RED])),use_container_width=True)
    with right:
        st.subheader("Model risk mix")
        risk_mix=current.risk_tier.value_counts().reindex(["High","Medium","Low"]).fillna(0).rename_axis("Risk tier").reset_index(name="Customers")
        st.plotly_chart(figure_style(px.pie(risk_mix,names="Risk tier",values="Customers",hole=.65,color="Risk tier",color_discrete_map={"High":RED,"Medium":"#f5a623","Low":"#555"})),use_container_width=True)
    st.subheader("Signals to review this week")
    high=current[current.risk_tier.eq("High")]
    a,b,c=st.columns(3)
    a.warning(f"**{len(high):,}** active subscribers are in the model’s high-risk tier.")
    b.info(f"**{int(current.failed_payment_count.gt(0).sum()):,}** active subscribers had a recent failed payment.")
    c.info(f"**{int(current.days_since_last_activity.gt(45).sum()):,}** active subscribers have had no viewing in 45+ days.")
    st.caption("Churn labels are retrospective. Model scores estimate churn in the next 90 days from a point-in-time training snapshot; see the Model evaluation notes under Churn & retention.")

elif page == "Customer analytics":
    st.markdown("<div class='eyebrow'>CUSTOMER 360</div>",unsafe_allow_html=True); st.title("Customer analytics")
    c1,c2=st.columns(2)
    with c1:
        country_options=sorted(x for x in customer_view.country.dropna().unique())
        chosen=st.multiselect("Country",country_options,default=country_options[:5])
    with c2:
        plan_options=sorted(current.current_plan.astype(str).unique())
        plans=st.multiselect("Current plan",plan_options,default=plan_options)
    view=current.copy()
    view=view[view.country.isin(chosen)&view.current_plan.astype(str).isin(plans)]
    a,b=st.columns(2)
    a.plotly_chart(figure_style(px.scatter(view,x="customer_tenure_days",y="watch_hours_per_week",color="risk_tier",size="monthly_price",hover_data=["customer_id","current_plan","churn_risk_90d"],color_discrete_map={"High":RED,"Medium":"#f5a623","Low":"#32a875"})),use_container_width=True)
    b.plotly_chart(figure_style(px.box(view,x="current_plan",y="customer_lifetime_value",color="current_plan",points=False)),use_container_width=True)
    st.subheader("Customer-level feature table")
    columns=["customer_id","country","acquisition_channel","customer_segment","current_plan","customer_tenure_days","watch_hours_per_week","days_since_last_activity","failed_payment_rate","avg_customer_satisfaction","customer_lifetime_value"]
    st.dataframe(view[columns].sort_values("customer_lifetime_value",ascending=False),use_container_width=True,hide_index=True)

elif page == "Churn & retention":
    st.markdown("<div class='eyebrow'>PREDICTION AND INTERVENTION</div>",unsafe_allow_html=True); st.title("Churn risk and retention actions")
    st.info("Model setup: point-in-time features at the training snapshot; target is churn within the next 90 days. A stratified holdout compares logistic regression and random forest. The selected threshold is 0.35 to favor retention recall.")
    score_rows=scores.merge(current.drop(columns=["churn_risk_90d","risk_tier","segment_id","segment_name"],errors="ignore"),on="customer_id",how="left")
    selected=st.selectbox("Choose an active customer",score_rows.customer_id.astype(str).tolist())
    row=score_rows[score_rows.customer_id.astype(str).eq(selected)].iloc[0]
    p1,p2,p3=st.columns(3); p1.metric("90-day churn probability",f"{row.churn_risk_90d:.1%}"); p2.metric("Risk tier",row.risk_tier); p3.metric("Historical successful spend",f"${row.customer_lifetime_value:,.0f}")
    st.markdown("### Prediction explanation")
    st.write(explain_prediction(row,row.churn_risk_90d))
    st.markdown("### Recommended next action")
    st.success(retention_action(row,row.churn_risk_90d))
    st.subheader("Model evaluation")
    st.dataframe(pd.DataFrame(model_metrics["churn_scores"]),use_container_width=True,hide_index=True)
    st.caption(model_metrics["interpretation"])
    if model_metrics.get("clv",{}).get("available"):
        st.subheader("Six-month customer value model")
        st.dataframe(pd.DataFrame(model_metrics["clv"]["scores"]),use_container_width=True,hide_index=True)
    st.subheader("Highest expected monthly revenue at risk")
    top=current.assign(at_risk_revenue=current.monthly_price*current.churn_risk_90d).nlargest(25,"at_risk_revenue")
    st.dataframe(top[["customer_id","current_plan","churn_risk_90d","risk_tier","monthly_price","at_risk_revenue","days_since_last_activity","failed_payment_count","customer_lifetime_value"]],use_container_width=True,hide_index=True)

elif page == "Segments":
    st.markdown("<div class='eyebrow'>BEHAVIOR-BASED GROUPS</div>",unsafe_allow_html=True); st.title("Customer segments")
    profile=pd.DataFrame(model_metrics.get("cluster_profiles",[]))
    if not profile.empty:
        st.caption(f"K-Means selected K={model_metrics['cluster_k']} using silhouette scores on standardized engagement, value, tenure, payment and support features.")
        x,y=st.columns([1,1])
        x.plotly_chart(figure_style(px.scatter(current,x="watch_hours_per_week",y="customer_lifetime_value",color="segment_name",size="churn_risk_90d",hover_data=["customer_id","current_plan"],color_discrete_sequence=[RED,"#f5a623","#32a875","#6c7ce8"])),use_container_width=True)
        y.plotly_chart(figure_style(px.bar(profile,x="segment_name",y="customers",color="churn_rate",text_auto=True,color_continuous_scale=["#666",RED])),use_container_width=True)
        st.dataframe(profile,use_container_width=True,hide_index=True)
    st.subheader("Segment action guide")
    st.markdown("- **At-Risk, Low Engagement:** contact with content discovery or help with the last service issue.\n- **High-Value Loyal:** protect the relationship and avoid blanket discounting.\n- **New, Value Building:** guide onboarding and surface plan benefits.\n- **Steady Subscribers:** keep relevant recommendations and monitor lifecycle changes.")

elif page == "Analytics copilot":
    st.markdown("<div class='eyebrow'>ASK THE DATA</div>",unsafe_allow_html=True); st.title("Analytics copilot")
    st.caption("Natural-language questions are routed to a generated or curated SELECT statement. The query runs against a read-only local database, is audited, capped at 1,000 rows, and has a short execution timeout.")
    question=st.chat_input("Ask about churn, revenue, plans, countries, payments, support or viewing")
    if question:
        st.chat_message("user").write(question)
        try:
            sql,result=run_sql_question(question,DB_PATH,AUDIT_PATH)
            with st.chat_message("assistant"):
                st.markdown("**Query used**")
                st.code(sql,language="sql")
                st.dataframe(result,use_container_width=True,hide_index=True)
                if result.empty: st.write("The query ran successfully and returned no matching rows.")
                elif result.shape[1]==2 and result.shape[0]<=30: st.bar_chart(result.set_index(result.columns[0]))
                if hosted_llm_enabled():
                    try:
                        from openai import OpenAI
                        response=OpenAI(api_key=os.environ["OPENAI_API_KEY"]).chat.completions.create(model=os.getenv("OPENAI_MODEL","gpt-4o-mini"),temperature=0,
                            messages=[{"role":"system","content":"Explain only values in the supplied query result. Never invent counts or rates."},{"role":"user","content":json.dumps({"question":question,"result":result.head(50).to_dict("records")},default=str)}],max_tokens=250)
                        st.write(response.choices[0].message.content)
                    except Exception: st.caption("LLM explanation was unavailable; query result is shown above.")
                else: st.caption("Set ENABLE_HOSTED_LLM=true and add OPENAI_API_KEY to .env to enable generated SQL and a grounded language summary. Local intent templates remain available without it.")
        except Exception as exc:
            st.error(f"Query blocked or failed: {exc}")
    st.markdown("**Try:** Which plan has the highest churn? · Which country has the most churn? · What is monthly revenue by plan? · Which support issue has the lowest satisfaction?")

elif page == "Support intelligence":
    st.markdown("<div class='eyebrow'>VOICE OF CUSTOMER</div>",unsafe_allow_html=True); st.title("Support and feedback intelligence")
    tickets=tables["support_tickets"]; feedback=tables["customer_feedback"]
    a,b,c=st.columns(3); a.metric("Support tickets",f"{len(tickets):,}"); b.metric("Average resolution",f"{tickets.resolution_time_hours.mean():.1f} h"); c.metric("Negative-labeled feedback",f"{feedback.sentiment_label.astype(str).str.lower().eq('negative').mean():.1%}")
    issue=tickets.issue_category.value_counts().rename_axis("Issue category").reset_index(name="Tickets")
    rating=tickets.groupby("issue_category",as_index=False).customer_satisfaction_score.mean()
    left,right=st.columns(2); left.plotly_chart(figure_style(px.bar(issue,x="Tickets",y="Issue category",orientation="h",color_discrete_sequence=[RED])),use_container_width=True); right.plotly_chart(figure_style(px.bar(rating,x="issue_category",y="customer_satisfaction_score",color="customer_satisfaction_score",color_continuous_scale=[RED,"#32a875"])),use_container_width=True)
    prompt=st.text_input("Search customer comments",placeholder="payment failures, login problems, buffering…")
    if prompt:
        retriever=load_support_retriever(tickets,feedback)
        matches=retriever.search(prompt,k=8)
        st.markdown("### Grounded summary")
        st.write(summarize_support(prompt,matches))
        if not matches.empty:
            st.markdown("### Retrieved records")
            st.dataframe(matches[["record_id","source","record_date","relevance","text"]],use_container_width=True,hide_index=True)
            st.caption("Summaries are grounded in the cited records shown above; retrieved examples do not estimate population prevalence.")

elif page == "Business reports":
    st.markdown("<div class='eyebrow'>EXECUTIVE BRIEFING</div>",unsafe_allow_html=True); st.title("Business report generator")
    period=st.selectbox("Reporting period",["Weekly","Monthly","Quarterly"])
    if period == "Weekly":
        start=data_end-pd.Timedelta(days=data_end.weekday())
    elif period == "Monthly":
        start=pd.Timestamp(year=data_end.year,month=data_end.month,day=1)
    else:
        quarter_month=((data_end.month-1)//3)*3+1
        start=pd.Timestamp(year=data_end.year,month=quarter_month,day=1)
    revenue=tables["payments"].copy(); revenue["payment_date"]=pd.to_datetime(revenue.payment_date,errors="coerce")
    revenue=revenue[(revenue.payment_date>start)&(revenue.payment_date<=data_end)&revenue.payment_status.astype(str).str.lower().eq("success")]
    churn_dates=pd.to_datetime(churn_labels.churn_date,errors="coerce")
    registrations=pd.to_datetime(tables["customers"].registration_date,errors="coerce")
    matured=tables["customers"].loc[registrations.le(start),"customer_id"]
    historical_churn=set(churn_labels.loc[churn_dates.lt(start),"customer_id"])
    at_risk=set(matured)-historical_churn
    churn_period=set(churn_labels.loc[churn_dates.between(start,data_end),"customer_id"]) & at_risk
    tickets=tables["support_tickets"].copy(); tickets["ticket_date"]=pd.to_datetime(tickets.ticket_date,errors="coerce")
    tickets=tickets[tickets.ticket_date.between(start,data_end)]
    metrics={"customers":len(at_risk),"churn_rate":len(churn_period)/max(len(at_risk),1),"monthly_revenue":float(pd.to_numeric(revenue.amount,errors="coerce").sum()),"high_risk":int(current.risk_tier.eq("High").sum()),"avg_satisfaction":float(tickets.customer_satisfaction_score.mean() if len(tickets) else 0)}
    report=business_report(metrics,f"{period} ({start.date()} to {data_end.date()})")
    st.markdown(report)
    st.download_button("Download report draft",report.encode("utf-8"),file_name=f"retention_report_{period.lower()}.md",mime="text/markdown")
    st.markdown("### Regional root-cause review")
    region=st.selectbox("Region",sorted(tables["customers"].country.dropna().unique()))
    st.write(root_cause_summary(region,tables["customers"],scores,tables,start,data_end))

else:
    st.markdown("<div class='eyebrow'>TRANSPARENCY AND DISCOVERY</div>",unsafe_allow_html=True); st.title("Data quality and exploratory analysis")
    st.subheader("Cleaning audit")
    st.dataframe(audit,use_container_width=True,hide_index=True)
    st.caption("Country/device categories are standardized; duplicate customer IDs resolved; malformed support dates coerced to null; age and satisfaction values range-checked; viewing and payment extremes winsorized for analytics. Raw CSVs remain unchanged.")
    st.subheader("Exploratory visualizations")
    figures=build_eda_figures(tables,training_features)
    st.caption(f"{len(figures)} visualizations across customer mix, plans, billing, viewing, churn, support and feedback.")
    for ix in range(0,len(figures),2):
        left,right=st.columns(2)
        with left: st.plotly_chart(figure_style(figures[ix][1]),use_container_width=True)
        if ix+1<len(figures):
            with right: st.plotly_chart(figure_style(figures[ix+1][1]),use_container_width=True)

