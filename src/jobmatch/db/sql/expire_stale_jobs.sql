-- Mark active jobs as expired when their expiry date has passed, or, if they
-- have no expiry date, when they were posted more than :max_age_days ago.
-- Safe to run any number of times: already-expired rows are not touched.
UPDATE jobs
SET status = 'expired',
    updated_at = :now
WHERE status = 'active'
  AND (
        expires_at < :now
     OR (expires_at IS NULL AND posted_at < :now - make_interval(days => :max_age_days))
  )
RETURNING id;
