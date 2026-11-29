import { ReceiptText } from "lucide-react";

import { EmptyState, PageHeader } from "@/components/empty-state";
import { listReceipts } from "@/data/receipts";
import { requireUser } from "@/lib/session";

const STATUS_LABELS: Record<string, string> = {
  UPLOADED: "Uploaded",
  PROCESSING: "Processing",
  AWAITING_REVIEW: "Awaiting review",
  APPROVED: "Approved",
  FAILED: "Failed",
};

export default async function HistoryPage() {
  const user = await requireUser();
  const receipts = await listReceipts(user.id, { take: 50 });

  if (receipts.length === 0) {
    return (
      <>
        <PageHeader title="Purchase History" description="Every receipt, transaction and line item." />
        <EmptyState
          icon={<ReceiptText aria-hidden className="size-6" />}
          title="No purchase history yet"
          description="Approved receipts show up here with their vendor, date, totals and line items, and can be searched and filtered."
          action={{ href: "/upload", label: "Upload a receipt" }}
        />
      </>
    );
  }

  return (
    <>
      <PageHeader title="Purchase History" description="Every receipt, transaction and line item." />
      <div className="border-border bg-surface overflow-x-auto rounded-lg border">
        <table className="w-full text-sm">
          <thead className="text-muted-foreground border-border border-b text-left text-xs">
            <tr>
              <th className="px-4 py-2 font-medium">Uploaded</th>
              <th className="px-4 py-2 font-medium">Pages</th>
              <th className="px-4 py-2 font-medium">Status</th>
            </tr>
          </thead>
          <tbody>
            {receipts.map((receipt) => (
              <tr key={receipt.id} className="border-border border-b last:border-0">
                <td className="px-4 py-2.5 tabular-nums">
                  {receipt.uploadedAt.toLocaleDateString("en-US", {
                    year: "numeric",
                    month: "short",
                    day: "numeric",
                  })}
                </td>
                <td className="px-4 py-2.5 tabular-nums">{receipt.files.length}</td>
                <td className="px-4 py-2.5">{STATUS_LABELS[receipt.status] ?? receipt.status}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </>
  );
}
