-- For one user: of the distinct jobs they viewed, what share did they apply to,
-- split by remote type?
SELECT
    COALESCE(j.remote_type, 'unknown')                         AS remote_type,
    COUNT(DISTINCT i.job_id) FILTER (WHERE i.type = 'view')    AS viewed,
    COUNT(DISTINCT i.job_id) FILTER (WHERE i.type = 'apply')   AS applied,
    ROUND(
        CAST(COUNT(DISTINCT i.job_id) FILTER (WHERE i.type = 'apply') AS numeric)
        / NULLIF(COUNT(DISTINCT i.job_id) FILTER (WHERE i.type = 'view'), 0),
        2
    )                                                          AS apply_rate
FROM interactions AS i
JOIN jobs AS j ON j.id = i.job_id
WHERE i.user_id = :user_id
GROUP BY COALESCE(j.remote_type, 'unknown')
ORDER BY viewed DESC, remote_type;
