"use client";

import { useEffect, useState } from "react";
import Shell, { ErrorNote } from "@/components/Shell";
import { api } from "@/lib/api";
import type { Memory } from "@/lib/types";

export default function MemoriesPage() {
  const [memories, setMemories] = useState<Memory[] | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [editing, setEditing] = useState<number | null>(null);
  const [draft, setDraft] = useState("");

  useEffect(() => {
    api<Memory[]>("/me/memories").then(setMemories).catch((e) => setError(e.message));
  }, []);

  async function save(memory: Memory) {
    try {
      const updated = await api<Memory>(`/me/memories/${memory.id}`, {
        method: "PUT",
        json: { content: draft, kind: memory.kind },
      });
      setMemories((all) => all?.map((m) => (m.id === memory.id ? updated : m)) ?? null);
      setEditing(null);
    } catch (e) {
      setError(e instanceof Error ? e.message : "Could not save.");
    }
  }

  async function remove(id: number) {
    try {
      await api(`/me/memories/${id}`, { method: "DELETE" });
      setMemories((all) => all?.filter((m) => m.id !== id) ?? null);
    } catch (e) {
      setError(e instanceof Error ? e.message : "Could not delete.");
    }
  }

  return (
    <Shell title="What the assistant remembers">
      <p className="mb-4 text-sm text-neutral-600 dark:text-neutral-400">
        Things you told the assistant. The relevant ones are used in every chat. Edit or delete anything here.
      </p>
      <ErrorNote message={error} />
      {memories?.length === 0 && <p>Nothing yet. Tell the assistant a preference, like “no fintech”.</p>}
      <ul className="space-y-2">
        {memories?.map((memory) => (
          <li key={memory.id} className="rounded-lg border border-neutral-200 p-3 dark:border-neutral-800">
            <span className="mr-2 rounded bg-neutral-100 px-1.5 py-0.5 text-xs dark:bg-neutral-800">{memory.kind}</span>
            {editing === memory.id ? (
              <span className="inline-flex w-full gap-2 align-middle">
                <input
                  value={draft}
                  onChange={(e) => setDraft(e.target.value)}
                  minLength={3}
                  maxLength={300}
                  className="flex-1 rounded border border-neutral-300 bg-transparent px-2 py-1 dark:border-neutral-700"
                />
                <button className="underline" onClick={() => save(memory)}>Save</button>
                <button className="underline" onClick={() => setEditing(null)}>Cancel</button>
              </span>
            ) : (
              <>
                {memory.content}
                <span className="ml-3 space-x-3 text-sm">
                  <button className="underline" onClick={() => { setEditing(memory.id); setDraft(memory.content); }}>Edit</button>
                  <button className="underline" onClick={() => remove(memory.id)}>Delete</button>
                </span>
              </>
            )}
          </li>
        ))}
      </ul>
    </Shell>
  );
}
