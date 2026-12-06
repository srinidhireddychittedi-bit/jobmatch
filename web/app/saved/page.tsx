"use client";

import { useEffect, useState } from "react";
import JobCard from "@/components/JobCard";
import Shell, { ErrorNote } from "@/components/Shell";
import { api } from "@/lib/api";
import type { Job } from "@/lib/types";

export default function SavedPage() {
  const [jobs, setJobs] = useState<Job[] | null>(null);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    api<Job[]>("/me/saved").then(setJobs).catch((e) => setError(e.message));
  }, []);

  async function remove(jobId: number) {
    try {
      // "Remove" is a dismiss: it also tells the ranking you don't want similar jobs.
      await api("/me/interactions", { method: "POST", json: { job_id: jobId, type: "dismiss" } });
      setJobs((current) => current?.filter((job) => job.id !== jobId) ?? null);
    } catch (e) {
      setError(e instanceof Error ? e.message : "Could not remove that.");
    }
  }

  return (
    <Shell title="Saved jobs">
      <ErrorNote message={error} />
      {jobs === null && !error && <p className="text-neutral-500">Loading…</p>}
      {jobs?.length === 0 && <p>Nothing saved yet. Save jobs from your matches or from search.</p>}
      <div className="space-y-3">
        {jobs?.map((job) => (
          <JobCard
            key={job.id}
            job={job}
            actions={<button className="underline" onClick={() => remove(job.id)}>Remove (not interested)</button>}
          />
        ))}
      </div>
    </Shell>
  );
}
