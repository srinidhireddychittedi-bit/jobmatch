"use client";

import { useEffect, useState } from "react";
import Shell, { ErrorNote } from "@/components/Shell";
import { ApiError, api } from "@/lib/api";
import type { Profile, SkillEntry } from "@/lib/types";

type Draft = { profile: Profile; parsed_by: "llm" | "rules"; note: string };
type Saved = { profile: Profile; matched_skills: string[]; unmatched_skills: string[] };

const SENIORITIES = ["", "intern", "junior", "mid", "senior", "lead", "principal"];
const REMOTE = ["", "remote", "hybrid", "onsite"];

const list = (text: string) => text.split(",").map((s) => s.trim()).filter(Boolean);

export default function ProfilePage() {
  const [profile, setProfile] = useState<Profile | null>(null);
  const [note, setNote] = useState<string | null>(null);
  const [isDraft, setIsDraft] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);
  const [unmatched, setUnmatched] = useState<string[]>([]);

  // Show the saved profile if there is one (404 = no profile yet).
  useEffect(() => {
    api<Profile>("/me/profile")
      .then(setProfile)
      .catch((e) => {
        if (!(e instanceof ApiError && e.status === 404)) setError(e.message);
      });
  }, []);

  async function upload(file: File) {
    setBusy(true);
    setError(null);
    try {
      const form = new FormData();
      form.append("file", file);
      const draft = await api<Draft>("/me/resume", { method: "POST", form });
      setProfile(draft.profile);
      setNote(draft.note);
      setIsDraft(true);
    } catch (e) {
      setError(e instanceof Error ? e.message : "Upload failed.");
    } finally {
      setBusy(false);
    }
  }

  async function save() {
    if (!profile) return;
    setBusy(true);
    setError(null);
    try {
      const saved = await api<Saved>("/me/profile", { method: "PUT", json: profile });
      setProfile(saved.profile);
      setUnmatched(saved.unmatched_skills);
      setIsDraft(false);
      setNote("Saved. Your matches now use this profile.");
    } catch (e) {
      setError(e instanceof Error ? e.message : "Could not save.");
    } finally {
      setBusy(false);
    }
  }

  const set = <K extends keyof Profile>(key: K, value: Profile[K]) =>
    setProfile((p) => (p ? { ...p, [key]: value } : p));

  // Editing skills as text keeps each skill's level/years when its name is unchanged.
  const setSkills = (text: string) =>
    setProfile((p) => {
      if (!p) return p;
      const known = new Map(p.skills.map((s) => [s.name.toLowerCase(), s]));
      const skills: SkillEntry[] = list(text).map(
        (name) => known.get(name.toLowerCase()) ?? { name, level: null, years: null },
      );
      return { ...p, skills };
    });

  const input = "mt-1 w-full rounded border border-neutral-300 bg-transparent px-3 py-2 dark:border-neutral-700";

  return (
    <Shell title="Your profile">
      <p className="mb-3 text-sm text-neutral-600 dark:text-neutral-400">
        Upload a PDF or DOCX resume. You review what was read from it before anything is saved. The file itself is not
        stored.
      </p>
      <input
        type="file"
        accept=".pdf,.docx"
        disabled={busy}
        onChange={(e) => e.target.files?.[0] && upload(e.target.files[0])}
        className="text-sm"
      />
      <ErrorNote message={error} />
      {note && (
        <p className={`my-3 rounded p-3 text-sm ${isDraft ? "bg-amber-50 text-amber-900 dark:bg-amber-950 dark:text-amber-100" : "bg-green-50 text-green-900 dark:bg-green-950 dark:text-green-100"}`}>
          {note}
        </p>
      )}
      {unmatched.length > 0 && (
        <p className="mb-3 text-sm text-neutral-600">Not in our skill list (kept, but not used for matching): {unmatched.join(", ")}</p>
      )}
      {profile && (
        <form
          className="mt-4 grid gap-3 sm:grid-cols-2"
          onSubmit={(e) => {
            e.preventDefault();
            save();
          }}
        >
          <label className="text-sm sm:col-span-2">
            Headline
            <input className={input} value={profile.headline} onChange={(e) => set("headline", e.target.value)} />
          </label>
          <label className="text-sm">
            Roles you want (comma separated)
            <input className={input} value={profile.target_titles.join(", ")} onChange={(e) => set("target_titles", list(e.target.value))} />
          </label>
          <label className="text-sm">
            Current title
            <input className={input} value={profile.current_title ?? ""} onChange={(e) => set("current_title", e.target.value || null)} />
          </label>
          <label className="text-sm">
            Seniority
            <select className={input} value={profile.seniority ?? ""} onChange={(e) => set("seniority", e.target.value || null)}>
              {SENIORITIES.map((s) => <option key={s} value={s}>{s || "not set"}</option>)}
            </select>
          </label>
          <label className="text-sm">
            Years of experience
            <input type="number" min={0} max={60} step={0.5} className={input} value={profile.years_experience ?? ""} onChange={(e) => set("years_experience", e.target.value === "" ? null : Number(e.target.value))} />
          </label>
          <label className="text-sm sm:col-span-2">
            Skills (comma separated)
            <input className={input} value={profile.skills.map((s) => s.name).join(", ")} onChange={(e) => setSkills(e.target.value)} />
          </label>
          <label className="text-sm">
            Locations (comma separated)
            <input className={input} value={profile.locations.join(", ")} onChange={(e) => set("locations", list(e.target.value))} />
          </label>
          <label className="text-sm">
            Remote preference
            <select className={input} value={profile.remote_preference ?? ""} onChange={(e) => set("remote_preference", e.target.value || null)}>
              {REMOTE.map((s) => <option key={s} value={s}>{s || "no preference"}</option>)}
            </select>
          </label>
          <label className="text-sm">
            Minimum salary (per year)
            <input type="number" min={0} className={input} value={profile.salary_floor ?? ""} onChange={(e) => set("salary_floor", e.target.value === "" ? null : Number(e.target.value))} />
          </label>
          <label className="text-sm">
            Currency (e.g. EUR)
            <input className={input} maxLength={3} value={profile.salary_currency ?? ""} onChange={(e) => set("salary_currency", e.target.value.toUpperCase() || null)} />
          </label>
          <div className="sm:col-span-2">
            <button disabled={busy} className="rounded bg-neutral-900 px-4 py-2 text-white disabled:opacity-50 dark:bg-white dark:text-neutral-900">
              {isDraft ? "Looks right: save profile" : "Save changes"}
            </button>
          </div>
        </form>
      )}
    </Shell>
  );
}
