"use client";

import { useRouter } from "next/navigation";
import { useState } from "react";
import { ErrorNote } from "@/components/Shell";
import { api, setToken } from "@/lib/api";

export default function LoginPage() {
  const router = useRouter();
  const [mode, setMode] = useState<"login" | "signup">("login");
  const [email, setEmail] = useState("");
  const [password, setPassword] = useState("");
  const [error, setError] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);

  async function submit(event: React.FormEvent) {
    event.preventDefault();
    setBusy(true);
    setError(null);
    try {
      // Sign-up takes JSON; login is the OAuth2 password form (username = email).
      const { access_token } =
        mode === "signup"
          ? await api<{ access_token: string }>("/auth/signup", { method: "POST", json: { email, password } })
          : await api<{ access_token: string }>("/auth/login", {
              method: "POST",
              form: new URLSearchParams({ username: email, password }),
            });
      setToken(access_token);
      // New accounts have no profile yet: send them to upload a resume first.
      router.replace(mode === "signup" ? "/profile" : "/");
    } catch (e) {
      setError(e instanceof Error ? e.message : "Something went wrong.");
    } finally {
      setBusy(false);
    }
  }

  return (
    <main className="mx-auto mt-24 w-full max-w-sm px-4">
      <h1 className="text-2xl font-semibold">jobmatch</h1>
      <p className="mt-1 text-sm text-neutral-600 dark:text-neutral-400">
        {mode === "login" ? "Sign in to see your matches." : "Create an account."}
      </p>
      <form onSubmit={submit} className="mt-6 space-y-3">
        <label className="block text-sm">
          Email
          <input
            type="email"
            required
            autoComplete="email"
            value={email}
            onChange={(e) => setEmail(e.target.value)}
            className="mt-1 w-full rounded border border-neutral-300 bg-transparent px-3 py-2 dark:border-neutral-700"
          />
        </label>
        <label className="block text-sm">
          Password {mode === "signup" && <span className="text-neutral-500">(8 or more characters)</span>}
          <input
            type="password"
            required
            minLength={mode === "signup" ? 8 : undefined}
            maxLength={128}
            autoComplete={mode === "signup" ? "new-password" : "current-password"}
            value={password}
            onChange={(e) => setPassword(e.target.value)}
            className="mt-1 w-full rounded border border-neutral-300 bg-transparent px-3 py-2 dark:border-neutral-700"
          />
        </label>
        <ErrorNote message={error} />
        <button
          disabled={busy}
          className="w-full rounded bg-neutral-900 py-2 text-white disabled:opacity-50 dark:bg-white dark:text-neutral-900"
        >
          {busy ? "Please wait…" : mode === "login" ? "Sign in" : "Create account"}
        </button>
      </form>
      <button
        className="mt-4 text-sm underline"
        onClick={() => {
          setMode(mode === "login" ? "signup" : "login");
          setError(null);
        }}
      >
        {mode === "login" ? "No account? Sign up" : "Have an account? Sign in"}
      </button>
    </main>
  );
}
