"use client";

import { useEffect } from "react";
import { AlertTriangle } from "lucide-react";

/**
 * Error boundary for the authenticated screens (spec §18: clear error states).
 *
 * Deliberately does not print `error.message`: these pages render one user's
 * purchase data, and a database or query error can carry row contents in its
 * text. The digest is enough to find the matching server log, which is where
 * the detail belongs (spec §17).
 */
export default function AppError({
  error,
  reset,
}: {
  error: Error & { digest?: string };
  reset: () => void;
}) {
  useEffect(() => {
    // Server errors are already logged server-side with their digest; this
    // covers the ones thrown while rendering in the browser.
    console.error("Screen failed to render", error.digest ?? error.name);
  }, [error]);

  return (
    <div className="border-danger/40 bg-danger/5 rounded-lg border px-6 py-12 text-center">
      <AlertTriangle aria-hidden className="text-danger mx-auto size-6" />
      <h1 className="mt-3 text-base font-medium">This screen didn&apos;t load</h1>
      <p className="text-muted-foreground mx-auto mt-1.5 max-w-prose text-sm">
        Something went wrong while reading your data. Nothing was changed. Try again, and if it
        keeps happening the server log for{" "}
        <code className="font-mono text-xs">{error.digest ?? "this request"}</code> has the detail.
      </p>
      <button
        type="button"
        onClick={reset}
        className="bg-accent text-accent-foreground mt-5 rounded-md px-3.5 py-2 text-sm font-medium hover:opacity-90"
      >
        Try again
      </button>
    </div>
  );
}
