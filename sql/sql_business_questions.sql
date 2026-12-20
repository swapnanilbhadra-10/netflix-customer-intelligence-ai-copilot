-- 37 portfolio questions, SQLite-compatible against src/pipeline.py's analytics.db.
-- Dates in the source span multiple years; queries that need a relative window use
-- the dataset's own maximum date where practical.

-- A01. Active customers by country (current status is the latest subscription row).
WITH ranked AS (
  SELECT s.*, ROW_NUMBER() OVER (PARTITION BY customer_id ORDER BY subscription_start_date DESC) rn
  FROM subscriptions s
)
SELECT c.country, COUNT(DISTINCT c.customer_id) AS active_customers
FROM customers c JOIN ranked s USING(customer_id)
WHERE s.rn=1 AND lower(s.subscription_status)='active'
GROUP BY c.country ORDER BY active_customers DESC;

-- A02. Total and average monthly revenue by plan, using currently active subscriptions.
SELECT p.plan_name, COUNT(*) AS active_subscriptions,
       ROUND(SUM(s.monthly_price),2) AS total_monthly_revenue,
       ROUND(AVG(s.monthly_price),2) AS average_monthly_revenue
FROM subscriptions s JOIN subscription_plans p USING(plan_id)
WHERE lower(s.subscription_status)='active'
GROUP BY p.plan_name ORDER BY total_monthly_revenue DESC;

-- A03. Overall customer churn rate.
SELECT COUNT(*) AS customers, SUM(CASE WHEN lower(CAST(churned AS TEXT)) IN ('true','1') THEN 1 ELSE 0 END) AS churned,
       ROUND(100.0*SUM(CASE WHEN lower(CAST(churned AS TEXT)) IN ('true','1') THEN 1 ELSE 0 END)/COUNT(*),2) AS churn_rate_pct
FROM churn_labels;

-- A04. Acquisition volume and churn by channel.
SELECT c.acquisition_channel, COUNT(*) AS customers,
       AVG(CASE WHEN lower(CAST(l.churned AS TEXT)) IN ('true','1') THEN 1.0 ELSE 0.0 END) AS churn_rate
FROM customers c JOIN churn_labels l USING(customer_id)
GROUP BY c.acquisition_channel ORDER BY customers DESC;

-- A05. Average age by current plan.
WITH ranked AS (SELECT s.*, ROW_NUMBER() OVER(PARTITION BY customer_id ORDER BY subscription_start_date DESC) rn FROM subscriptions s)
SELECT p.plan_name, ROUND(AVG(c.age),1) AS average_age, COUNT(DISTINCT c.customer_id) AS customers
FROM ranked s JOIN customers c USING(customer_id) JOIN subscription_plans p USING(plan_id)
WHERE s.rn=1 AND lower(s.subscription_status)='active' GROUP BY p.plan_name;

-- A06. Ten most-watched catalog titles.
SELECT c.title, c.content_type, SUM(v.watch_duration_minutes) AS total_watch_minutes, COUNT(*) AS sessions
FROM viewing_activity v JOIN content c USING(content_id)
GROUP BY c.content_id, c.title, c.content_type ORDER BY total_watch_minutes DESC LIMIT 10;

-- A07. Completion by content type and genre.
SELECT c.content_type, c.genre, ROUND(AVG(v.completion_percentage),1) AS average_completion_pct, COUNT(*) AS sessions
FROM viewing_activity v JOIN content c USING(content_id)
GROUP BY c.content_type, c.genre ORDER BY c.content_type, average_completion_pct DESC;

-- A08. Failed payment counts in the 12 months before the latest payment date in the data.
WITH latest AS (SELECT MAX(date(payment_date)) AS d FROM payments)
SELECT strftime('%Y-%m',p.payment_date) AS payment_month, COUNT(*) AS failed_payments
FROM payments p CROSS JOIN latest
WHERE lower(p.payment_status)='failed' AND date(p.payment_date)>=date(latest.d,'-12 months')
GROUP BY payment_month ORDER BY payment_month;

-- A09. Average ticket resolution time by issue category.
SELECT issue_category, ROUND(AVG(resolution_time_hours),1) AS average_resolution_hours, COUNT(resolution_time_hours) AS resolved_tickets
FROM support_tickets GROUP BY issue_category ORDER BY average_resolution_hours;

-- A10. Satisfaction distribution across resolved or closed tickets.
SELECT customer_satisfaction_score, COUNT(*) AS ticket_count
FROM support_tickets WHERE lower(ticket_status) IN ('resolved','closed') AND customer_satisfaction_score IS NOT NULL
GROUP BY customer_satisfaction_score ORDER BY customer_satisfaction_score;

-- A11. Device type with the most total viewing minutes.
SELECT device_type, SUM(watch_duration_minutes) AS total_watch_minutes, COUNT(*) AS sessions
FROM viewing_activity GROUP BY device_type ORDER BY total_watch_minutes DESC;

-- A12. Average feedback rating by supplied sentiment label (label quality is imperfect).
SELECT sentiment_label, ROUND(AVG(rating),2) AS average_rating, COUNT(*) AS feedback_count
FROM customer_feedback GROUP BY sentiment_label ORDER BY average_rating DESC;

-- A13. New signups by acquisition channel and calendar year.
SELECT strftime('%Y',registration_date) AS signup_year, acquisition_channel, COUNT(*) AS customers
FROM customers GROUP BY signup_year, acquisition_channel ORDER BY signup_year, customers DESC;

-- A14. Share of latest subscriptions with auto-renew disabled.
WITH ranked AS (SELECT s.*, ROW_NUMBER() OVER(PARTITION BY customer_id ORDER BY subscription_start_date DESC) rn FROM subscriptions s)
SELECT COUNT(*) AS customers, SUM(CASE WHEN lower(CAST(auto_renew AS TEXT)) IN ('false','0') THEN 1 ELSE 0 END) AS auto_renew_off,
       ROUND(100.0*SUM(CASE WHEN lower(CAST(auto_renew AS TEXT)) IN ('false','0') THEN 1 ELSE 0 END)/COUNT(*),2) AS pct_auto_renew_off
FROM ranked WHERE rn=1;

-- A15. Customers with more than three support tickets.
SELECT c.customer_id, c.country, COUNT(t.ticket_id) AS ticket_count
FROM customers c JOIN support_tickets t USING(customer_id)
GROUP BY c.customer_id, c.country HAVING COUNT(t.ticket_id)>3 ORDER BY ticket_count DESC;

-- B16. Rank subscription plans by current monthly recurring revenue.
WITH revenue AS (SELECT p.plan_name, SUM(s.monthly_price) AS monthly_revenue
  FROM subscriptions s JOIN subscription_plans p USING(plan_id)
  WHERE lower(s.subscription_status)='active' GROUP BY p.plan_name)
SELECT plan_name, monthly_revenue, RANK() OVER(ORDER BY monthly_revenue DESC) AS revenue_rank FROM revenue;

-- B17. Most recent support ticket for every customer.
WITH r AS (SELECT t.*, ROW_NUMBER() OVER(PARTITION BY customer_id ORDER BY date(ticket_date) DESC, ticket_id DESC) rn FROM support_tickets t)
SELECT customer_id, ticket_id, ticket_date, issue_category, issue_subcategory, ticket_status, customer_satisfaction_score
FROM r WHERE rn=1;

-- B18. Three-month moving average of new registrations.
WITH monthly AS (SELECT strftime('%Y-%m-01',registration_date) AS month, COUNT(*) AS new_customers
  FROM customers GROUP BY month)
SELECT month, new_customers, AVG(new_customers) OVER(ORDER BY month ROWS BETWEEN 2 PRECEDING AND CURRENT ROW) AS moving_average_3_month
FROM monthly ORDER BY month;

-- B19. Latest monthly watch total versus the immediately preceding active month.
WITH monthly AS (SELECT customer_id, strftime('%Y-%m',viewing_date) AS month, SUM(watch_duration_minutes) AS watch_minutes
  FROM viewing_activity GROUP BY customer_id, month), lagged AS (
  SELECT *, LAG(watch_minutes) OVER(PARTITION BY customer_id ORDER BY month) AS prior_month_minutes,
    ROW_NUMBER() OVER(PARTITION BY customer_id ORDER BY month DESC) AS rn FROM monthly)
SELECT customer_id, month, watch_minutes, prior_month_minutes, watch_minutes<prior_month_minutes AS declined
FROM lagged WHERE rn=1 AND prior_month_minutes IS NOT NULL AND watch_minutes<prior_month_minutes;

-- B20. Signup cohort retention at 1, 3 and 6 months after registration.
WITH latest AS (SELECT MAX(date(registration_date)) AS d FROM customers), cohort AS (
  SELECT c.customer_id, strftime('%Y-%m',c.registration_date) AS cohort_month,
    julianday(latest.d)-julianday(c.registration_date) AS age_days,
    CASE WHEN lower(s.subscription_status)='active' AND (s.subscription_end_date IS NULL OR date(s.subscription_end_date)>=latest.d) THEN 1 ELSE 0 END AS active
  FROM customers c CROSS JOIN latest LEFT JOIN subscriptions s ON s.customer_id=c.customer_id
  AND date(s.subscription_start_date)<=latest.d
), dedup AS (SELECT *, ROW_NUMBER() OVER(PARTITION BY customer_id ORDER BY active DESC) rn FROM cohort)
SELECT cohort_month,
  100.0*SUM(CASE WHEN age_days>=30 AND active=1 THEN 1 ELSE 0 END)/SUM(CASE WHEN age_days>=30 THEN 1 ELSE 0 END) AS retained_1m_pct,
  100.0*SUM(CASE WHEN age_days>=90 AND active=1 THEN 1 ELSE 0 END)/SUM(CASE WHEN age_days>=90 THEN 1 ELSE 0 END) AS retained_3m_pct,
  100.0*SUM(CASE WHEN age_days>=180 AND active=1 THEN 1 ELSE 0 END)/SUM(CASE WHEN age_days>=180 THEN 1 ELSE 0 END) AS retained_6m_pct
FROM dedup WHERE rn=1 GROUP BY cohort_month ORDER BY cohort_month;

-- B21. Top five countries by churn rate using DENSE_RANK.
WITH rates AS (SELECT c.country, AVG(CASE WHEN lower(CAST(l.churned AS TEXT)) IN ('true','1') THEN 1.0 ELSE 0 END) AS churn_rate
  FROM customers c JOIN churn_labels l USING(customer_id) GROUP BY c.country), ranked AS (
  SELECT *, DENSE_RANK() OVER(ORDER BY churn_rate DESC) AS rnk FROM rates)
SELECT country, churn_rate, rnk FROM ranked WHERE rnk<=5 ORDER BY rnk, country;

-- B22. Running total of successful payment amounts per customer.
SELECT customer_id, payment_date, payment_id, amount,
  SUM(CASE WHEN lower(payment_status)='success' THEN amount ELSE 0 END)
    OVER(PARTITION BY customer_id ORDER BY date(payment_date),payment_id ROWS UNBOUNDED PRECEDING) AS running_successful_spend
FROM payments ORDER BY customer_id, date(payment_date), payment_id;

-- B23. Customers whose monthly viewing fell in each of their three latest observed months.
WITH monthly AS (SELECT customer_id,strftime('%Y-%m',viewing_date) AS month,SUM(watch_duration_minutes) AS minutes
  FROM viewing_activity GROUP BY customer_id,month), l AS (
  SELECT *, LAG(minutes,1) OVER(PARTITION BY customer_id ORDER BY month) AS m1,
    LAG(minutes,2) OVER(PARTITION BY customer_id ORDER BY month) AS m2,
    ROW_NUMBER() OVER(PARTITION BY customer_id ORDER BY month DESC) AS rn FROM monthly)
SELECT customer_id, month, m2 AS month_n_2, m1 AS month_n_1, minutes AS month_n
FROM l WHERE rn=1 AND m2>m1 AND m1>minutes;

-- B24. Monthly churn / start-of-month at-risk customers for the last 12 observed months.
WITH bounds AS (SELECT date(MAX(churn_date),'start of month') AS end_month FROM churn_labels),
months(month_start,n) AS (SELECT date(end_month,'-11 months'),0 FROM bounds UNION ALL
  SELECT date(month_start,'+1 month'),n+1 FROM months WHERE n<11),
denom AS (SELECT m.month_start, COUNT(*) AS active_at_start FROM months m JOIN customers c ON date(c.registration_date)<m.month_start
  WHERE NOT EXISTS(SELECT 1 FROM churn_labels l WHERE l.customer_id=c.customer_id AND lower(CAST(l.churned AS TEXT)) IN ('true','1') AND date(l.churn_date)<m.month_start)
  GROUP BY m.month_start), numer AS (SELECT date(churn_date,'start of month') AS month_start, COUNT(*) AS churned
  FROM churn_labels WHERE lower(CAST(churned AS TEXT)) IN ('true','1') GROUP BY month_start)
SELECT d.month_start, COALESCE(n.churned,0) AS churned, d.active_at_start,
  1.0*COALESCE(n.churned,0)/NULLIF(d.active_at_start,0) AS monthly_churn_rate
FROM denom d LEFT JOIN numer n USING(month_start) ORDER BY d.month_start;

-- B25. Retention rate by acquisition channel (not marked churned in the labels table).
SELECT c.acquisition_channel, COUNT(*) AS acquired_customers,
  AVG(CASE WHEN lower(CAST(l.churned AS TEXT)) NOT IN ('true','1') THEN 1.0 ELSE 0 END) AS retained_share
FROM customers c JOIN churn_labels l USING(customer_id) GROUP BY c.acquisition_channel ORDER BY retained_share DESC;

-- B26. Lifetime successful spend quartiles using NTILE(4).
WITH spend AS (SELECT c.customer_id, COALESCE(SUM(CASE WHEN lower(p.payment_status)='success' THEN p.amount ELSE 0 END),0) AS lifetime_spend
  FROM customers c LEFT JOIN payments p USING(customer_id) GROUP BY c.customer_id)
SELECT customer_id,lifetime_spend,NTILE(4) OVER(ORDER BY lifetime_spend DESC) AS value_quartile FROM spend;

-- B27. Three most common issue subcategories per country.
WITH volume AS (SELECT c.country,t.issue_subcategory,COUNT(*) AS tickets FROM support_tickets t JOIN customers c USING(customer_id)
  GROUP BY c.country,t.issue_subcategory), ranked AS (SELECT *,ROW_NUMBER() OVER(PARTITION BY country ORDER BY tickets DESC,issue_subcategory) rn FROM volume)
SELECT country,issue_subcategory,tickets,rn FROM ranked WHERE rn<=3 ORDER BY country,rn;

-- C28. Two or more failed payments in the latest 90 observed days plus churn label as a high-risk proxy.
WITH latest AS (SELECT MAX(date(payment_date)) d FROM payments), fails AS (
 SELECT customer_id,COUNT(*) AS failed_payment_count FROM payments,latest
 WHERE lower(payment_status)='failed' AND date(payment_date)>=date(latest.d,'-90 days') GROUP BY customer_id HAVING COUNT(*)>=2),
 current_sub AS (SELECT *,ROW_NUMBER() OVER(PARTITION BY customer_id ORDER BY subscription_start_date DESC) rn FROM subscriptions)
SELECT f.customer_id,f.failed_payment_count,p.plan_name FROM fails f JOIN churn_labels l USING(customer_id)
JOIN current_sub s ON s.customer_id=f.customer_id AND s.rn=1 JOIN subscription_plans p USING(plan_id)
WHERE lower(CAST(l.churned AS TEXT)) IN ('true','1');

-- C29. Watch engagement 30 days before/after a subscription price change (plan-row transition proxy).
WITH changes AS (SELECT customer_id,subscription_start_date AS change_date,monthly_price,
  LAG(monthly_price) OVER(PARTITION BY customer_id ORDER BY subscription_start_date) AS prior_price
  FROM subscriptions), relevant AS (SELECT * FROM changes WHERE prior_price IS NOT NULL AND monthly_price<>prior_price),
periods AS (SELECT r.customer_id,r.change_date,r.prior_price,r.monthly_price,
  AVG(CASE WHEN date(v.viewing_date)>=date(r.change_date,'-30 days') AND date(v.viewing_date)<date(r.change_date) THEN v.watch_duration_minutes END) AS before_avg,
  AVG(CASE WHEN date(v.viewing_date)>=date(r.change_date) AND date(v.viewing_date)<date(r.change_date,'+30 days') THEN v.watch_duration_minutes END) AS after_avg
  FROM relevant r LEFT JOIN viewing_activity v ON v.customer_id=r.customer_id
   AND date(v.viewing_date)>=date(r.change_date,'-30 days') AND date(v.viewing_date)<date(r.change_date,'+30 days')
  GROUP BY r.customer_id,r.change_date,r.prior_price,r.monthly_price)
SELECT *,100.0*(after_avg-before_avg)/NULLIF(before_avg,0) AS watch_change_pct FROM periods WHERE before_avg IS NOT NULL AND after_avg IS NOT NULL;

-- C30. Country churn, customer counts, payment-based lifetime value per churned customer and leading churn reason.
WITH spend AS (SELECT customer_id,SUM(CASE WHEN lower(payment_status)='success' THEN amount ELSE 0 END) AS clv FROM payments GROUP BY customer_id),
reason AS (SELECT country,churn_reason,COUNT(*) n,ROW_NUMBER() OVER(PARTITION BY country ORDER BY COUNT(*) DESC) rn
  FROM customers c JOIN churn_labels l USING(customer_id) WHERE lower(CAST(l.churned AS TEXT)) IN ('true','1') GROUP BY country,churn_reason)
SELECT c.country,COUNT(*) AS total_customers,
 SUM(CASE WHEN lower(CAST(l.churned AS TEXT)) IN ('true','1') THEN 1 ELSE 0 END) AS churned_customers,
 AVG(CASE WHEN lower(CAST(l.churned AS TEXT)) IN ('true','1') THEN 1.0 ELSE 0 END) AS churn_rate,
 AVG(CASE WHEN lower(CAST(l.churned AS TEXT)) IN ('true','1') THEN COALESCE(s.clv,0) END) AS avg_clv_churned,
 MAX(r.churn_reason) AS top_churn_reason
FROM customers c JOIN churn_labels l USING(customer_id) LEFT JOIN spend s USING(customer_id)
LEFT JOIN reason r ON r.country=c.country AND r.rn=1 GROUP BY c.country ORDER BY churn_rate DESC;

-- C31. SQL at-risk revenue proxy for currently active subscriptions; ranks recency, failures and ticket volume.
WITH latest AS (SELECT MAX(date(viewing_date)) d FROM viewing_activity), recency AS (
 SELECT c.customer_id,MAX(julianday(latest.d)-julianday(v.viewing_date)) AS days_since_last_activity
 FROM customers c CROSS JOIN latest LEFT JOIN viewing_activity v USING(customer_id) GROUP BY c.customer_id),
pay AS (SELECT customer_id,AVG(CASE WHEN lower(payment_status)='failed' THEN 1.0 ELSE 0 END) AS failed_rate FROM payments GROUP BY customer_id),
ticket AS (SELECT customer_id,COUNT(*) AS tickets FROM support_tickets GROUP BY customer_id),
current_sub AS (SELECT *,ROW_NUMBER() OVER(PARTITION BY customer_id ORDER BY subscription_start_date DESC) rn FROM subscriptions),
scores AS (SELECT s.customer_id,s.monthly_price,COALESCE(r.days_since_last_activity,180) recency,
 COALESCE(p.failed_rate,0) failed_rate,COALESCE(t.tickets,0) tickets,
 100*(.4*MIN(1,COALESCE(r.days_since_last_activity,180)/90.0)+.35*COALESCE(p.failed_rate,0)+.25*MIN(1,COALESCE(t.tickets,0)/5.0)) AS risk_score
 FROM current_sub s JOIN recency r USING(customer_id) LEFT JOIN pay p USING(customer_id) LEFT JOIN ticket t USING(customer_id)
 WHERE s.rn=1 AND lower(s.subscription_status)='active')
SELECT customer_id,risk_score,monthly_price,risk_score/100.0*monthly_price AS at_risk_monthly_revenue
FROM scores ORDER BY at_risk_monthly_revenue DESC LIMIT 50;

-- C32. Top five complaint subcategories in the most recent completed calendar quarter in the data.
WITH maxd AS (SELECT MAX(date(ticket_date)) d FROM support_tickets), q AS (
 SELECT date(strftime('%Y-%m-01',d,'start of month','-'||((cast(strftime('%m',d) AS integer)-1)%3)||' months','-3 months')) AS q_start FROM maxd),
agg AS (SELECT c.country,t.issue_subcategory,COUNT(*) AS tickets,AVG(t.resolution_time_hours) AS avg_resolution_hours,
 AVG(t.customer_satisfaction_score) AS avg_satisfaction FROM support_tickets t JOIN customers c USING(customer_id),q
 WHERE date(t.ticket_date)>=q.q_start AND date(t.ticket_date)<date(q.q_start,'+3 months')
 GROUP BY c.country,t.issue_subcategory), ranked AS (SELECT *,ROW_NUMBER() OVER(PARTITION BY country ORDER BY tickets DESC) rn FROM agg)
SELECT country,issue_subcategory,tickets,avg_resolution_hours,avg_satisfaction FROM ranked WHERE rn<=5 ORDER BY country,rn;

-- C33. High-value win-back candidates: top CLV quartile among customers who churned.
WITH spend AS (SELECT c.customer_id,l.churn_reason,l.churn_date,
 SUM(CASE WHEN lower(p.payment_status)='success' AND date(p.payment_date)<=date(l.churn_date) THEN p.amount ELSE 0 END) AS clv
 FROM churn_labels l JOIN customers c USING(customer_id) LEFT JOIN payments p USING(customer_id)
WHERE lower(CAST(l.churned AS TEXT)) IN ('true','1') GROUP BY c.customer_id,l.churn_reason,l.churn_date), ranked AS (
 SELECT *,NTILE(4) OVER(ORDER BY clv DESC) quartile FROM spend), last_view AS (
 SELECT v.customer_id,MAX(date(v.viewing_date)) last_viewing FROM viewing_activity v JOIN churn_labels l USING(customer_id)
 WHERE lower(CAST(l.churned AS TEXT)) IN ('true','1') AND date(v.viewing_date)<=date(l.churn_date) GROUP BY v.customer_id)
SELECT r.customer_id,r.churn_reason,r.churn_date,r.clv,v.last_viewing,
 CASE WHEN v.last_viewing IS NULL THEN 'No recorded viewing' WHEN julianday(r.churn_date)-julianday(v.last_viewing)>30 THEN 'Low recent engagement' ELSE 'Recently engaged before churn' END AS last_known_engagement
FROM ranked r LEFT JOIN last_view v USING(customer_id) WHERE quartile=1 ORDER BY clv DESC;

-- C34. Plan migration path frequency and churn comparison for customers with multiple plans.
WITH seq AS (SELECT s.customer_id,s.plan_id,s.subscription_start_date,s.monthly_price,
 LEAD(s.plan_id) OVER(PARTITION BY s.customer_id ORDER BY s.subscription_start_date) AS next_plan_id,
 LEAD(s.monthly_price) OVER(PARTITION BY s.customer_id ORDER BY s.subscription_start_date) AS next_price
 FROM subscriptions s), migration AS (SELECT customer_id,plan_id,next_plan_id,
 CASE WHEN next_price>monthly_price THEN 'Upgrader' WHEN next_price<monthly_price THEN 'Downgrader' ELSE 'Same price' END AS direction
 FROM seq WHERE next_plan_id IS NOT NULL)
SELECT p1.plan_name||' → '||p2.plan_name AS migration_path,m.direction,COUNT(*) AS customers,
 AVG(CASE WHEN lower(CAST(l.churned AS TEXT)) IN ('true','1') THEN 1.0 ELSE 0 END) AS churn_rate
FROM migration m JOIN subscription_plans p1 ON p1.plan_id=m.plan_id JOIN subscription_plans p2 ON p2.plan_id=m.next_plan_id
JOIN churn_labels l USING(customer_id) GROUP BY migration_path,m.direction ORDER BY customers DESC;

-- C35. Weekly active users, monthly active users and average WAU/MAU stickiness by month (six latest months).
WITH latest AS (SELECT MAX(date(viewing_date)) d FROM viewing_activity), recent AS (
 SELECT customer_id,date(viewing_date) d,strftime('%Y-%m',viewing_date) month,strftime('%Y-%W',viewing_date) week
 FROM viewing_activity,latest WHERE date(viewing_date)>=date(latest.d,'-6 months')),
wau AS (SELECT month,week,COUNT(DISTINCT customer_id) wau FROM recent GROUP BY month,week),
mau AS (SELECT month,COUNT(DISTINCT customer_id) mau FROM recent GROUP BY month)
SELECT m.month,MAX(m.mau) mau,ROUND(AVG(w.wau),1) average_wau,
 ROUND(AVG(1.0*w.wau/NULLIF(m.mau,0)),3) average_wau_mau_stickiness
FROM mau m JOIN wau w USING(month) GROUP BY m.month ORDER BY m.month;

-- C36. Negative feedback within 14 days of a failed payment OR a low-satisfaction ticket.
WITH negative AS (SELECT feedback_id,customer_id,feedback_date,rating,feedback_text FROM customer_feedback
 WHERE rating<=2 OR lower(sentiment_label)='negative'), triggers AS (
 SELECT customer_id,date(payment_date) event_date,'Failed payment' trigger FROM payments WHERE lower(payment_status)='failed'
 UNION ALL SELECT customer_id,date(ticket_date),'Low-CSAT support ticket' FROM support_tickets WHERE customer_satisfaction_score<=2)
SELECT DISTINCT n.customer_id,n.feedback_id,n.feedback_date,n.rating,t.trigger,t.event_date,n.feedback_text
FROM negative n JOIN triggers t ON t.customer_id=n.customer_id
 AND date(n.feedback_date)>=t.event_date AND date(n.feedback_date)<=date(t.event_date,'+14 days')
ORDER BY n.feedback_date DESC;

-- C37. Composite customer health score normalized to 0–100 (higher = greater risk).
WITH latest AS (SELECT MAX(date(viewing_date)) d FROM viewing_activity), recency AS (
 SELECT c.customer_id,COALESCE(MAX(julianday(latest.d)-julianday(v.viewing_date)),180) AS days_since_last_activity
 FROM customers c CROSS JOIN latest LEFT JOIN viewing_activity v USING(customer_id) GROUP BY c.customer_id),
pay AS (SELECT customer_id,AVG(CASE WHEN lower(payment_status)='failed' THEN 1.0 ELSE 0 END) AS failed_payment_rate FROM payments GROUP BY customer_id),
ticket AS (SELECT customer_id,AVG(customer_satisfaction_score) AS avg_support_satisfaction,COUNT(*) AS support_ticket_count FROM support_tickets GROUP BY customer_id),
current_sub AS (SELECT *,ROW_NUMBER() OVER(PARTITION BY customer_id ORDER BY subscription_start_date DESC) rn FROM subscriptions),
raw AS (SELECT c.customer_id,r.days_since_last_activity,COALESCE(p.failed_payment_rate,0) failed_payment_rate,
 COALESCE(t.avg_support_satisfaction,3) avg_support_satisfaction,
 CAST(julianday((SELECT d FROM latest))-julianday(c.registration_date) AS integer) tenure_days,
 pl.plan_name,COALESCE(t.support_ticket_count,0) support_ticket_count
 FROM customers c JOIN recency r USING(customer_id) LEFT JOIN pay p USING(customer_id) LEFT JOIN ticket t USING(customer_id)
 LEFT JOIN current_sub s ON s.customer_id=c.customer_id AND s.rn=1 LEFT JOIN subscription_plans pl USING(plan_id)),
norm AS (SELECT *,MIN(1,days_since_last_activity/90.0) recency_n,
 MIN(1,failed_payment_rate) failure_n,1-(avg_support_satisfaction-1)/4.0 satisfaction_risk_n,
 MIN(1,tenure_days/730.0) tenure_n,MIN(1,support_ticket_count/5.0) ticket_n FROM raw),
scored AS (SELECT *,100*(.30*recency_n+.25*failure_n+.20*satisfaction_risk_n+.10*(1-tenure_n)+.15*ticket_n) health_risk_score FROM norm)
SELECT customer_id,days_since_last_activity,failed_payment_rate,avg_support_satisfaction,tenure_days,plan_name,
 ROUND(health_risk_score,1) AS health_risk_score,RANK() OVER(ORDER BY health_risk_score DESC) AS risk_rank
FROM scored ORDER BY risk_rank;
