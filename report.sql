CREATE TABLE outcomes(status TEXT PRIMARY KEY, resolved INTEGER, charged INTEGER);
INSERT INTO outcomes VALUES
 ('Fully Paid',1,0), ('Charged Off',1,1), ('Current',0,0),
 ('Late (31-120 days)',0,0), ('Late (16-30 days)',0,0),
 ('In Grace Period',0,0), ('Default',0,0),
 ('Does not meet the credit policy. Status:Fully Paid',0,0),
 ('Does not meet the credit policy. Status:Charged Off',0,0);

CREATE VIEW summary AS
SELECT CAST(substr(month,1,4) AS INTEGER) AS vintage, grade, term,
       SUM(loans) AS loans, SUM(loans * resolved) AS resolved,
       SUM(loans * charged) AS charged, SUM(funded) AS funded,
       SUM(funded * resolved) AS resolved_funded,
       SUM(funded * charged) AS charged_funded
FROM portfolio JOIN outcomes USING(status)
GROUP BY vintage, grade, term;

CREATE VIEW above_average AS
WITH grades AS (
    SELECT grade, SUM(charged) AS cases, SUM(charged_funded) AS principal,
           1.0 * SUM(charged) / NULLIF(SUM(resolved),0) AS rate
    FROM summary GROUP BY grade
), ranked AS (
    SELECT *, DENSE_RANK() OVER (ORDER BY principal DESC) AS amount_rank,
           1.0 * principal / NULLIF(SUM(principal) OVER (),0) AS amount_share
    FROM grades
)
SELECT * FROM ranked
WHERE rate > (SELECT 1.0 * SUM(charged) / NULLIF(SUM(resolved),0) FROM summary);

CREATE VIEW segments AS
SELECT p.month, p.grade, p.term, p.purpose, p.dti_band, SUM(p.loans) AS loans,
       SUM(p.funded) AS funded, SUM(p.loans*o.resolved) AS resolved,
       SUM(p.loans*o.charged) AS charged, SUM(p.funded*o.charged) AS charged_funded,
       SUM(CASE WHEN status IN ('Current','Late (31-120 days)','Late (16-30 days)',
           'In Grace Period') THEN loans ELSE 0 END) AS active,
       SUM(CASE WHEN status IN ('Late (31-120 days)','Late (16-30 days)')
           THEN loans ELSE 0 END) AS late,
       SUM(CASE WHEN status='Late (31-120 days)' THEN loans ELSE 0 END) AS late31
FROM portfolio p JOIN outcomes o USING(status)
GROUP BY p.month,p.grade,p.term,p.purpose,p.dti_band;

CREATE VIEW cohort_mi AS
WITH cohorts AS (
    SELECT month,SUM(loans) AS loans,SUM(funded) AS funded,SUM(resolved) AS resolved,
           SUM(charged) AS charged,SUM(active) AS active,SUM(late) AS late
    FROM segments GROUP BY month
)
SELECT *, 1.0*late/NULLIF(active,0) AS late_rate,
          1.0*charged/NULLIF(resolved,0) AS co_rate,
          funded-LAG(funded) OVER (ORDER BY month) AS funding_change,
          AVG(loans) OVER (ORDER BY month ROWS BETWEEN 2 PRECEDING AND CURRENT ROW) AS rolling_volume
FROM cohorts ORDER BY month;