# Netflix Customer Intelligence & AI Analytics Copilot

An end-to-end portfolio project modeled on a streaming subscription business. It uses the nine CSV tables supplied with the brief to build a cleaned customer view, a local SQLite analytics database, point-in-time churn and CLV models, customer segments, a support-text retriever, and a Streamlit application.

## Start the application

Use Python 3.10 or later from a terminal in this folder:

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
streamlit run app.py
```

The first launch loads the raw tables, applies the documented cleaning rules, builds the analytics database, trains and evaluates the models, and prepares current customer scores. This initial build can take a few minutes. The inputs are in `work/source_data/`; generated tables and metrics are written under `data/processed/` and `work/`.

To run the pipeline without opening Streamlit:

```powershell
python -m src.pipeline
```

## Optional hosted LLM features

The application works locally without an API key. By default, Text-to-SQL uses curated query intents, support retrieval uses local TF-IDF ranking, and explanations/reports use fact-bound templates. To enable hosted generation, copy `.env.example` to `.env`, add an OpenAI API key, and explicitly set `ENABLE_HOSTED_LLM=true`. No hosted call is made by default. LLM output remains subject to the SQL read-only guard and is grounded in query results or retrieved customer records.

Never commit `.env` or a real API key.

## What is included

- **Data foundation:** nine source tables, CSV loading, category and date cleanup, duplicate-ID handling, age and satisfaction validation, p99 winsorization, and payment-to-subscription matching by customer/date window.
- **Database and SQL:** normalized PostgreSQL reference schema, indexed local SQLite analytics database, read-only query boundary, audit log, and all 37 supplied SQL business questions.
- **Customer features:** point-in-time engagement trend, recency, frequency, payment reliability, support and satisfaction, tenure, plan, and historical successful spend.
- **Models:** logistic regression vs. random forest churn comparison, a six-month customer-value regression comparison, and K-Means segments selected with silhouette score. Model metrics and serialized artifacts are stored locally.
- **Copilot:** Text-to-SQL, ticket/feedback retrieval, prediction explanations, report drafts, regional signal review, and rules-based retention actions.
- **Streamlit:** executive overview, customer analytics, churn and retention, segments, analytics copilot, support intelligence, report generation, and a data-quality/EDA workspace with 22 charts.

## Model definitions and limits

Training features are built at a historical snapshot 180 days before the latest date in the supplied data. The churn label is cancellation within the following 90 days; the CLV target is successful payment amount within the following 180 days. Customers whose recorded churn predates the snapshot are excluded from the at-risk cohort. Models use a random stratified holdout because the supplied labels are one synthetic snapshot rather than a production event stream. The 0.35 classification threshold favors recall for retention triage. Treat results as portfolio analysis, not a validated production forecast.

Current customer scores use the trained model on a later point-in-time feature view. Inspect `data/processed/data_quality_audit.csv` and `work/models/model_metrics.json` before interpreting results.

## Folder map

```text
app.py                         Streamlit app
src/data_processing.py        CSV cleaning and reconciliation
src/features.py               Point-in-time feature generation
src/models.py                 Churn, CLV and segmentation models
src/database.py               SQLite loading and read-only SQL guard
src/copilot.py                SQL, retrieval, explanations and reports
src/eda.py                    22 exploratory visualizations
src/pipeline.py               Reproducible ETL and training entry point
sql/schema.sql                PostgreSQL reference schema
sql/sql_business_questions.sql 37 business queries
work/source_data/             Supplied raw CSVs and reference documents
data/processed/               Clean tables, features, scores and audit
work/models/                  Serialized models and evaluation metrics
```

## Data-quality decisions

The provided raw files are left intact. Cleaning is applied in memory and exported to processed CSVs. Exact customer duplicates are removed, remaining duplicate IDs keep the latest registration row, malformed support dates become null, implausible ages are set null, categories are normalized, session/payment extremes are winsorized at the 99th percentile, and blank payment subscription IDs are resolved with the latest subscription window containing the payment date. Unmatched payment IDs remain null and are counted in the audit output. Sentiment labels are not used as a prediction target because the supplied dictionary notes intentional label noise.

## Security notes

The SQL interface only runs one `SELECT`/`WITH` statement, blocks write and schema-changing keywords, relies on a SQLite authorizer for table/column access, caps results at 1,000 rows, and interrupts statements that exceed the execution window. Generated SQL and run status are recorded in `work/query_audit.csv`. The support retriever returns source record IDs so a user can inspect the evidence behind a summary.
