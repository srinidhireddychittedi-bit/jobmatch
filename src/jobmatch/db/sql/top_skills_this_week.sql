-- Which skills are most in demand among active jobs posted in the last 7 days?
SELECT
    s.name                               AS skill,
    COUNT(*)                             AS jobs,
    COUNT(*) FILTER (WHERE js.required)  AS required_in
FROM job_skills AS js
JOIN jobs   AS j ON j.id = js.job_id
JOIN skills AS s ON s.id = js.skill_id
WHERE j.status = 'active'
  AND j.posted_at >= :now - INTERVAL '7 days'
GROUP BY s.name
ORDER BY jobs DESC, s.name
LIMIT :limit;
