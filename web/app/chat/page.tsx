"use client";

import { useEffect, useRef, useState } from "react";
import JobCard from "@/components/JobCard";
import Shell, { ErrorNote } from "@/components/Shell";
import { api, streamPost } from "@/lib/api";
import type { AgentReply, Job, TraceStep } from "@/lib/types";

type Turn = {
  user: string;
  steps: TraceStep[]; // tool calls, appended live as they finish
  reply?: AgentReply;
  jobs?: Job[];
  failed?: string;
};

const STATUS_STYLE: Record<TraceStep["status"], string> = {
  ok: "text-green-700 dark:text-green-400",
  error: "text-red-700 dark:text-red-400",
  invalid: "text-amber-700 dark:text-amber-400",
  blocked: "text-red-700 dark:text-red-400",
  over_budget: "text-amber-700 dark:text-amber-400",
};

function Trace({ steps }: { steps: TraceStep[] }) {
  if (steps.length === 0) return null;
  return (
    <details className="mt-2 text-xs" open={false}>
      <summary className="cursor-pointer text-neutral-500">
        {steps.length} tool call{steps.length === 1 ? "" : "s"}
      </summary>
      <ol className="mt-1 space-y-1">
        {steps.map((step, i) => (
          <li key={i} className="rounded bg-neutral-50 p-2 dark:bg-neutral-900">
            <span className="font-mono">{step.tool}</span>{" "}
            <span className={STATUS_STYLE[step.status]}>{step.status}</span>
            <span className="text-neutral-500"> · {step.latency_ms} ms</span>
            <pre className="mt-1 max-h-40 overflow-auto whitespace-pre-wrap break-words text-neutral-600 dark:text-neutral-400">
              {JSON.stringify(step.arguments)}
              {"\n→ "}
              {JSON.stringify(step.result)?.slice(0, 600)}
            </pre>
          </li>
        ))}
      </ol>
    </details>
  );
}

export default function ChatPage() {
  const [sessionId, setSessionId] = useState<number | null>(null);
  const [turns, setTurns] = useState<Turn[]>([]);
  const [text, setText] = useState("");
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const endRef = useRef<HTMLDivElement>(null);

  useEffect(() => {
    endRef.current?.scrollIntoView({ behavior: "smooth" });
  }, [turns]);

  const patchLast = (change: (turn: Turn) => Turn) =>
    setTurns((all) => all.map((t, i) => (i === all.length - 1 ? change(t) : t)));

  async function send(event: React.FormEvent) {
    event.preventDefault();
    const message = text.trim();
    if (!message || busy) return;
    setText("");
    setBusy(true);
    setError(null);
    setTurns((all) => [...all, { user: message, steps: [] }]);
    try {
      let id = sessionId;
      if (id === null) {
        id = (await api<{ id: number }>("/me/agent/sessions", { method: "POST" })).id;
        setSessionId(id);
      }
      await streamPost(`/me/agent/sessions/${id}/stream`, { message }, (name, data) => {
        if (name === "tool") patchLast((t) => ({ ...t, steps: [...t.steps, data as TraceStep] }));
        else if (name === "reply") {
          const reply = data as AgentReply;
          patchLast((t) => ({ ...t, reply }));
          // The reply cites job ids; fetch their cards.
          if (reply.job_ids.length > 0) {
            const query = reply.job_ids.map((j) => `ids=${j}`).join("&");
            api<Job[]>(`/jobs?${query}`).then((jobs) => patchLast((t) => ({ ...t, jobs })));
          }
        } else if (name === "error") patchLast((t) => ({ ...t, failed: (data as { detail: string }).detail }));
      });
    } catch (e) {
      setError(e instanceof Error ? e.message : "Could not reach the assistant.");
    } finally {
      setBusy(false);
    }
  }

  return (
    <Shell title="Assistant">
      <p className="mb-4 text-sm text-neutral-600 dark:text-neutral-400">
        Ask it to search, compare a job with your profile, save or hide jobs, draft a cover letter, or remember a
        preference (for example “never show me fintech”). Open “tool calls” under a reply to see exactly what it did.
      </p>
      <div className="space-y-5">
        {turns.map((turn, i) => (
          <div key={i} className="space-y-2">
            <p className="ml-auto w-fit max-w-[85%] rounded-lg bg-neutral-900 px-3 py-2 text-sm text-white dark:bg-white dark:text-neutral-900">
              {turn.user}
            </p>
            {turn.reply ? (
              <div className="max-w-[90%]">
                <p className="whitespace-pre-wrap text-sm">{turn.reply.message}</p>
                {turn.jobs && (
                  <div className="mt-2 space-y-2">
                    {turn.jobs.map((job) => <JobCard key={job.id} job={job} />)}
                  </div>
                )}
              </div>
            ) : turn.failed ? (
              <p className="text-sm text-red-700">{turn.failed}</p>
            ) : (
              <p className="text-sm text-neutral-500">
                {turn.steps.length > 0 ? `Working… (${turn.steps[turn.steps.length - 1].tool})` : "Thinking…"}
              </p>
            )}
            <Trace steps={turn.reply?.trace ?? turn.steps} />
          </div>
        ))}
        <div ref={endRef} />
      </div>
      <ErrorNote message={error} />
      <form onSubmit={send} className="sticky bottom-0 mt-6 flex gap-2 bg-[var(--background)] py-3">
        <input
          value={text}
          onChange={(e) => setText(e.target.value)}
          maxLength={2000}
          placeholder="Find remote backend jobs…"
          className="flex-1 rounded border border-neutral-300 bg-transparent px-3 py-2 dark:border-neutral-700"
        />
        <button disabled={busy} className="rounded bg-neutral-900 px-4 text-white disabled:opacity-50 dark:bg-white dark:text-neutral-900">
          Send
        </button>
      </form>
    </Shell>
  );
}
