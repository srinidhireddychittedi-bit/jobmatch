"use client";

import Link from "next/link";
import { usePathname, useRouter } from "next/navigation";
import { useEffect, useSyncExternalStore } from "react";
import { clearToken, getToken } from "@/lib/api";

const LINKS = [
  { href: "/", label: "For you" },
  { href: "/search", label: "Search" },
  { href: "/saved", label: "Saved" },
  { href: "/chat", label: "Assistant" },
  { href: "/memories", label: "Memories" },
  { href: "/profile", label: "Profile" },
];

/** Page frame for signed-in pages: redirects to /login without a token. */
export default function Shell({ title, children }: { title: string; children: React.ReactNode }) {
  const router = useRouter();
  const pathname = usePathname();
  // sessionStorage is outside React, so it is read with useSyncExternalStore:
  // "no token" on the server render, the real answer once in the browser.
  const signedIn = useSyncExternalStore(
    () => () => {},
    () => getToken() !== null,
    () => false,
  );

  // Reads storage directly (not `signedIn`): on the hydration render `signedIn`
  // is still the server's `false`, which must not bounce a signed-in user.
  useEffect(() => {
    if (!getToken()) router.replace("/login");
  }, [router]);

  if (!signedIn) return null;
  return (
    <div className="mx-auto w-full max-w-4xl px-4 pb-16">
      <nav className="flex flex-wrap items-center gap-1 border-b border-neutral-200 py-3 dark:border-neutral-800">
        <span className="mr-3 font-semibold">jobmatch</span>
        {LINKS.map((link) => (
          <Link
            key={link.href}
            href={link.href}
            className={`rounded px-2 py-1 text-sm ${
              pathname === link.href
                ? "bg-neutral-900 text-white dark:bg-white dark:text-neutral-900"
                : "text-neutral-600 hover:bg-neutral-100 dark:text-neutral-300 dark:hover:bg-neutral-800"
            }`}
          >
            {link.label}
          </Link>
        ))}
        <button
          className="ml-auto text-sm text-neutral-500 hover:underline"
          onClick={() => {
            clearToken();
            router.replace("/login");
          }}
        >
          Sign out
        </button>
      </nav>
      <h1 className="mt-6 mb-4 text-2xl font-semibold">{title}</h1>
      {children}
    </div>
  );
}

export function ErrorNote({ message }: { message: string | null }) {
  return message ? (
    <p role="alert" className="my-3 rounded bg-red-50 p-3 text-sm text-red-800 dark:bg-red-950 dark:text-red-200">
      {message}
    </p>
  ) : null;
}
