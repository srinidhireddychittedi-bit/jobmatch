-- Salary distribution (25th / 50th / 75th percentile of the range midpoint)
-- for active jobs in one currency, by seniority level.
SELECT
    j.seniority,
    COUNT(*) AS jobs,
    ROUND(CAST(percentile_cont(0.25) WITHIN GROUP (ORDER BY (j.salary_min + j.salary_max) / 2.0) AS numeric)) AS p25,
    ROUND(CAST(percentile_cont(0.50) WITHIN GROUP (ORDER BY (j.salary_min + j.salary_max) / 2.0) AS numeric)) AS p50,
    ROUND(CAST(percentile_cont(0.75) WITHIN GROUP (ORDER BY (j.salary_min + j.salary_max) / 2.0) AS numeric)) AS p75
FROM jobs AS j
WHERE j.status = 'active'
  AND j.currency = :currency
  AND j.seniority IS NOT NULL
  AND j.salary_min IS NOT NULL
  AND j.salary_max IS NOT NULL
GROUP BY j.seniority
-- Career order, not alphabetical.
ORDER BY array_position(ARRAY['intern', 'junior', 'mid', 'senior', 'lead', 'principal'], j.seniority);
