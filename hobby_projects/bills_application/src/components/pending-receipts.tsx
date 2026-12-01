import Link from "next/link";

import { formatDate } from "@/lib/format";

/**
 * Receipts that still need something from the user.
 *
 * Shown above the purchase history rather than inside it: these have no
 * approved figures, and listing them in the same table as reviewed
 * transactions would put unchecked numbers beside checked ones.
 */

const STATUS_LABELS: Record<string, string> = {
  UPLOADED: "Uploaded",
  PROCESSING: "Extracting",
  AWAITING_REVIEW: "Awaiting review",
  FAILED: "Extraction failed",
};

const STATUS_STYLES: Record<string, string> = {
  AWAITING_REVIEW: "bg-warning/15 text-warning",
  FAILED: "bg-danger/15 text-danger",
  PROCESSING: "bg-accent/15 text-accent",
};

/** Past this many minutes, a PROCESSING receipt is almost certainly abandoned. */
const STALE_PROCESSING_MINUTES = 15;

export type PendingReceipt = {
  id: string;
  status: string;
  uploadedAt: Date;
  failureReason: string | null;
  files: Array<{ originalFilename: string | null; pageIndex: number }>;
  /** Minutes the extraction has been running, or null when it is not. */
  processingMinutes: number | null;
};

export function PendingReceipts({ receipts }: { receipts: PendingReceipt[] }) {
  return (
    <section className="border-border bg-surface mb-5 rounded-lg border">
      <div className="border-border flex items-baseline justify-between gap-2 border-b px-4 py-2.5">
        <h2 className="text-sm font-medium">
          {receipts.length} receipt{receipts.length === 1 ? "" : "s"} needing attention
        </h2>
        <Link href="/upload" className="text-accent text-xs underline">
          Upload another
        </Link>
      </div>
      <ul className="divide-border divide-y">
        {receipts.map((receipt) => {
          const stale =
            receipt.processingMinutes !== null &&
            receipt.processingMinutes > STALE_PROCESSING_MINUTES;
          const filename =
            receipt.files[0]?.originalFilename ??
            `${receipt.files.length} page${receipt.files.length === 1 ? "" : "s"}`;

          return (
            <li key={receipt.id} className="flex flex-wrap items-center gap-x-3 gap-y-1 px-4 py-2.5">
              <span
                className={`rounded px-2 py-0.5 text-xs font-medium ${
                  STATUS_STYLES[receipt.status] ?? "bg-surface-muted text-muted-foreground"
                }`}
              >
                {STATUS_LABELS[receipt.status] ?? receipt.status}
              </span>
              <span className="min-w-0 flex-1 truncate text-sm" title={filename}>
                {filename}
              </span>
              <span className="text-muted-foreground text-xs">
                uploaded {formatDate(receipt.uploadedAt)}
              </span>
              <Link href={`/review/${receipt.id}`} className="text-accent text-sm underline">
                {receipt.status === "FAILED" ? "Enter by hand" : "Review"}
              </Link>
              {receipt.failureReason ? (
                <p className="text-muted-foreground w-full text-xs">{receipt.failureReason}</p>
              ) : null}
              {stale ? (
                <p className="text-warning w-full text-xs">
                  Extraction started {receipt.processingMinutes} minutes ago and never finished —
                  the run was almost certainly killed. Retry is blocked while the receipt is held as
                  processing; delete and re-upload it for now.
                </p>
              ) : null}
            </li>
          );
        })}
      </ul>
    </section>
  );
}
