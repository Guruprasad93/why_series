import Link from "next/link";
import { FileQuestion } from "lucide-react";

/**
 * Shown when a receipt, transaction, product or vendor id does not resolve.
 *
 * Another user's id and a nonexistent id land here identically — the data
 * layer returns null for both, so this page cannot be used to probe whether
 * some id exists (spec §17, acceptance scenario 9).
 */
export default function AppNotFound() {
  return (
    <div className="border-border bg-surface rounded-lg border border-dashed px-6 py-16 text-center">
      <FileQuestion aria-hidden className="text-muted-foreground mx-auto size-6" />
      <h1 className="mt-3 text-base font-medium">Not found</h1>
      <p className="text-muted-foreground mx-auto mt-1.5 max-w-prose text-sm">
        This page doesn&apos;t exist, or it isn&apos;t yours.
      </p>
      <Link
        href="/dashboard"
        className="bg-accent text-accent-foreground mt-5 inline-block rounded-md px-3.5 py-2 text-sm font-medium hover:opacity-90"
      >
        Back to dashboard
      </Link>
    </div>
  );
}
