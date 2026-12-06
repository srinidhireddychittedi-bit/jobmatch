"use client";

import Link from "next/link";
import { useEffect, useState } from "react";
import JobCard from "@/components/JobCard";
import Shell, { ErrorNote } from "@/components/Shell";
import { ApiError, api } from "@/lib/api";
import type { Recommendations } from "@/lib/types";

const MODE_NOTE = {
  cold_start: "Ranked from your profile only. Save or dismiss jobs and the ranking learns from you.",
  baseline: "Ranked from your profile. A few more saves or dismisses will personalise it.",
  personalised: "Personalised from your saves and dismisses.",
};

export default function ForYouPage() {
  const [data, setData] = useState<Recommendations | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [needsProfile, setNeedsProfile] = useState(false);
  const [done, setDone] = useState<Set<number>>(new Set());

  useEffect(() => {
    api<Recommendations>("/me/recommendations?limit=15")
      .then(setData)
      .catch((e) => {
        if (e instanceof ApiError && e.status === 409) setNeedsProfile(true);
        else setError(e.message);
      });
  }, []);

  async function act(jobId: number, type: "save" | "dismiss") {
    try {
      await api("/me/interactions", { method: "POST", json: { job_id: jobId, type } });
      setDone((prev) => new Set(prev).add(jobId));
    } catch (e) {
      setError(e instanceof Error ? e.message : "Could not save that.");
    }
  }

  return (
    <Shell title="Jobs for you">
      <ErrorNote message={error} />
      {needsProfile && (
        <p>
          Upload your resume on the <Link href="/profile" className="underline">profile page</Link> first, so there is
          something to match against.
        </p>
      )}
      {!data && !error && !needsProfile && <p className="text-neutral-500">Loading…</p>}
      {data && (
        <>
          <p className="mb-4 text-sm text-neutral-600 dark:text-neutral-400">{MODE_NOTE[data.mode]}</p>
          <div className="space-y-3">
            {data.results.map((job) => (
              <JobCard
                key={job.id}
                job={job}
                score={job.score}
                explanation={job.explanation}
                actions={
                  done.has(job.id) ? (
                    <span className="text-neutral-500">Done. It will leave your list on refresh.</span>
                  ) : (
                    <>
                      <button className="underline" onClick={() => act(job.id, "save")}>Save</button>
                      <button className="underline" onClick={() => act(job.id, "dismiss")}>Not interested</button>
                    </>
                  )
                }
              />
            ))}
            {data.results.length === 0 && <p>No matches right now.</p>}
          </div>
        </>
      )}
    </Shell>
  );
}
