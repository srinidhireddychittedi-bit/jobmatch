-- Active jobs that look like the same posting on two different sources:
-- same company, same title and same location (case-insensitive).
-- Phase 2 adds an embedding-similarity check on top of this exact match.
SELECT
    a.id       AS job_id,
    b.id       AS duplicate_id,
    c.name     AS company,
    a.title,
    a.location
FROM jobs AS a
JOIN jobs AS b
  ON  b.company_id = a.company_id
  AND lower(b.title) = lower(a.title)
  AND COALESCE(lower(b.location), '') = COALESCE(lower(a.location), '')
  AND b.source_id <> a.source_id
  AND b.id > a.id          -- report each pair once, not twice
JOIN companies AS c ON c.id = a.company_id
WHERE a.status = 'active'
  AND b.status = 'active'
ORDER BY a.id, b.id;
