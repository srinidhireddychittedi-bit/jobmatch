import type { Explanation, Job } from "@/lib/types";

/** Only http(s) links are rendered: posting URLs come from third-party sources. */
function safeUrl(url: string): string | null {
  try {
    const parsed = new URL(url);
    return parsed.protocol === "https:" || parsed.protocol === "http:" ? parsed.href : null;
  } catch {
    return null;
  }
}

function salary(job: Job): string | null {
  if (job.salary_min == null && job.salary_max == null) return null;
  const low = job.salary_min ?? job.salary_max!;
  const high = job.salary_max ?? job.salary_min!;
  const range = low === high ? low.toLocaleString() : `${low.toLocaleString()}–${high.toLocaleString()}`;
  return `${range} ${job.currency ?? ""}`.trim();
}

export default function JobCard({
  job,
  explanation,
  score,
  actions,
}: {
  job: Job;
  explanation?: Explanation;
  score?: number;
  actions?: React.ReactNode;
}) {
  const href = safeUrl(job.url);
  const facts = [job.location, job.remote_type, job.seniority, salary(job)].filter(Boolean);
  return (
    <article className="rounded-lg border border-neutral-200 p-4 dark:border-neutral-800">
      <div className="flex items-start justify-between gap-3">
        <div>
          <h3 className="font-medium">{job.title}</h3>
          <p className="text-sm text-neutral-600 dark:text-neutral-400">
            {job.company ?? "Unknown company"}
            {facts.length > 0 && ` · ${facts.join(" · ")}`}
          </p>
        </div>
        {score !== undefined && (
          <span className="shrink-0 rounded bg-neutral-100 px-2 py-0.5 text-xs dark:bg-neutral-800" title="Match score, 0 to 1">
            {score.toFixed(2)}
          </span>
        )}
      </div>
      {job.status === "expired" && <p className="mt-1 text-xs text-amber-700">This posting has expired.</p>}
      {explanation && (
        <div className="mt-2 space-y-1 text-sm">
          {explanation.reasons.length > 0 && <p>✓ {explanation.reasons.join(" · ")}</p>}
          {explanation.concerns.length > 0 && (
            <p className="text-neutral-600 dark:text-neutral-400">△ {explanation.concerns.join(" · ")}</p>
          )}
          {explanation.matched_skills.length > 0 && (
            <p className="text-green-800 dark:text-green-300">You have: {explanation.matched_skills.join(", ")}</p>
          )}
          {explanation.missing_skills.length > 0 && (
            <p className="text-amber-800 dark:text-amber-300">Gap: {explanation.missing_skills.join(", ")}</p>
          )}
          {explanation.required_skill_count === 0 && (
            <p className="text-xs text-neutral-500">Skills for this job haven&apos;t been extracted yet.</p>
          )}
        </div>
      )}
      <div className="mt-3 flex flex-wrap items-center gap-3 text-sm">
        {href && (
          <a href={href} target="_blank" rel="noopener noreferrer" className="underline">
            View posting
          </a>
        )}
        {actions}
        {job.attribution && <span className="ml-auto text-xs text-neutral-500">{job.attribution}</span>}
      </div>
    </article>
  );
}
