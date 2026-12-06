"use client";

import { useState } from "react";
import JobCard from "@/components/JobCard";
import Shell, { ErrorNote } from "@/components/Shell";
import { api } from "@/lib/api";
import type { SearchResponse } from "@/lib/types";

export default function SearchPage() {
  const [query, setQuery] = useState("");
  const [data, setData] = useState<SearchResponse | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);
  const [saved, setSaved] = useState<Set<number>>(new Set());

  async function submit(event: React.FormEvent) {
    event.preventDefault();
    setBusy(true);
    setError(null);
    try {
      setData(await api<SearchResponse>("/search", { method: "POST", json: { query, limit: 20 } }));
    } catch (e) {
      setError(e instanceof Error ? e.message : "Search failed.");
    } finally {
      setBusy(false);
    }
  }

  async function save(jobId: number) {
    try {
      await api("/me/interactions", { method: "POST", json: { job_id: jobId, type: "save" } });
      setSaved((prev) => new Set(prev).add(jobId));
    } catch (e) {
      setError(e instanceof Error ? e.message : "Could not save that.");
    }
  }

  return (
    <Shell title="Search jobs">
      <form onSubmit={submit} className="flex gap-2">
        <input
          value={query}
          onChange={(e) => setQuery(e.target.value)}
          maxLength={500}
          placeholder="e.g. remote python backend jobs in Europe paying over 60k"
          className="flex-1 rounded border border-neutral-300 bg-transparent px-3 py-2 dark:border-neutral-700"
        />
        <button disabled={busy} className="rounded bg-neutral-900 px-4 text-white disabled:opacity-50 dark:bg-white dark:text-neutral-900">
          {busy ? "…" : "Search"}
        </button>
      </form>
      <ErrorNote message={error} />
      {data && (
        <>
          <p className="my-3 text-xs text-neutral-500">
            {data.results.length} results · mode {data.mode} · filters read by {data.parsed_by}
          </p>
          <div className="space-y-3">
            {data.results.map((job) => (
              <JobCard
                key={job.id}
                job={job}
                actions={
                  saved.has(job.id) ? (
                    <span className="text-neutral-500">Saved</span>
                  ) : (
                    <button className="underline" onClick={() => save(job.id)}>Save</button>
                  )
                }
              />
            ))}
          </div>
        </>
      )}
    </Shell>
  );
}
