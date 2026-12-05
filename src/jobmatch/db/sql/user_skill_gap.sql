-- For one user: which required skills come up most in the jobs they saved or
-- applied to, that are missing from their profile?
WITH liked_jobs AS (
    SELECT DISTINCT job_id
    FROM interactions
    WHERE user_id = :user_id
      AND type IN ('save', 'apply')
)
SELECT
    s.name   AS skill,
    COUNT(*) AS jobs_requiring
FROM liked_jobs AS lj
JOIN job_skills AS js ON js.job_id = lj.job_id AND js.required
JOIN skills     AS s  ON s.id = js.skill_id
WHERE NOT EXISTS (
    SELECT 1
    FROM user_skills AS us
    WHERE us.user_id = :user_id
      AND us.skill_id = js.skill_id
)
GROUP BY s.name
ORDER BY jobs_requiring DESC, s.name
LIMIT :limit;
