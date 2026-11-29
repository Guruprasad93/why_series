import Link from "next/link";
import { ReceiptText } from "lucide-react";

import { EmptyState, PageHeader } from "@/components/empty-state";
import { listReceipts } from "@/data/receipts";
import { requireUser } from "@/lib/session";

/** Per-user private data: never prerender. */
export const dynamic = "force-dynamic";

const STATUS_LABELS: Record<string, string> = {
  UPLOADED: "Uploaded",
  PROCESSING: "Processing",
  AWAITING_REVIEW: "Awaiting review",
  APPROVED: "Approved",
  FAILED: "Failed",
};

const STATUS_STYLES: Record<string, string> = {
  AWAITING_REVIEW: "bg-warning/15 text-warning",
  APPROVED: "bg-success/15 text-success",
  FAILED: "bg-danger/15 text-danger",
};

export default async function HistoryPage() {
  const user = await requireUser();
  const receipts = await listReceipts(user.id, { take: 100 });

  if (receipts.length === 0) {
    return (
      <>
        <PageHeader
          title="Purchase History"
          description="Every receipt, transaction and line item."
        />
        <EmptyState
          icon={<ReceiptText aria-hidden className="size-6" />}
          title="No purchase history yet"
          description="Approved receipts show up here with their vendor, date, totals and line items, and can be searched and filtered."
          action={{ href: "/upload", label: "Upload a receipt" }}
        />
      </>
    );
  }

  const formatDate = (date: Date | null) =>
    date
      ? date.toLocaleDateString("en-US", { year: "numeric", month: "short", day: "numeric" })
      : "—";

  return (
    <>
      <PageHeader title="Purchase History" description="Every receipt, transaction and line item." />
      <div className="border-border bg-surface overflow-x-auto rounded-lg border">
        <table className="w-full text-sm">
          <thead className="text-muted-foreground border-border border-b text-left text-xs">
            <tr>
              <th className="px-4 py-2 font-medium">Purchase date</th>
              <th className="px-4 py-2 font-medium">Vendor</th>
              <th className="px-4 py-2 font-medium">Type</th>
              <th className="px-4 py-2 text-right font-medium">Total</th>
              <th className="px-4 py-2 font-medium">Pages</th>
              <th className="px-4 py-2 font-medium">Status</th>
              <th className="px-4 py-2 font-medium" />
            </tr>
          </thead>
          <tbody>
            {receipts.map((receipt) => {
              const transaction = receipt.transaction;
              return (
                <tr key={receipt.id} className="border-border border-b last:border-0">
                  <td className="px-4 py-2.5 tabular-nums">
                    {transaction?.purchaseDate
                      ? formatDate(transaction.purchaseDate)
                      : `uploaded ${formatDate(receipt.uploadedAt)}`}
                  </td>
                  <td className="px-4 py-2.5">{transaction?.vendorNameRaw ?? "—"}</td>
                  <td className="px-4 py-2.5">
                    {transaction
                      ? transaction.kind === "GROCERY"
                        ? "Grocery"
                        : "Restaurant"
                      : "—"}
                  </td>
                  <td className="px-4 py-2.5 text-right tabular-nums">
                    {transaction?.totalAmount
                      ? `${transaction.direction === "REFUND" ? "−" : ""}${new Intl.NumberFormat(
                          "en-US",
                          { style: "currency", currency: transaction.currency || "USD" },
                        ).format(Number(transaction.totalAmount))}`
                      : "—"}
                  </td>
                  <td className="px-4 py-2.5 tabular-nums">{receipt.files.length}</td>
                  <td className="px-4 py-2.5">
                    <span
                      className={`rounded px-2 py-0.5 text-xs font-medium ${
                        STATUS_STYLES[receipt.status] ?? "bg-surface-muted text-muted-foreground"
                      }`}
                    >
                      {STATUS_LABELS[receipt.status] ?? receipt.status}
                    </span>
                  </td>
                  <td className="px-4 py-2.5 text-right">
                    <Link href={`/review/${receipt.id}`} className="text-accent text-sm underline">
                      {receipt.status === "APPROVED" ? "Edit" : "Review"}
                    </Link>
                  </td>
                </tr>
              );
            })}
          </tbody>
        </table>
      </div>
      <p className="text-muted-foreground mt-4 text-sm">
        Search, filters and item-level price history come next. Only approved receipts count toward
        spending figures.
      </p>
    </>
  );
}
