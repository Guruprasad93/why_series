import { LayoutDashboard } from "lucide-react";

import { EmptyState, PageHeader } from "@/components/empty-state";
import { countReceiptsByStatus } from "@/data/receipts";
import { requireUser } from "@/lib/session";

export default async function DashboardPage() {
  const user = await requireUser();
  const counts = await countReceiptsByStatus(user.id);

  const total = Object.values(counts).reduce((sum, n) => sum + n, 0);
  const tiles = [
    { label: "Receipts uploaded", value: total },
    { label: "Awaiting review", value: counts.AWAITING_REVIEW ?? 0 },
    { label: "Approved", value: counts.APPROVED ?? 0 },
    { label: "Failed", value: counts.FAILED ?? 0 },
  ];

  return (
    <>
      <PageHeader
        title="Dashboard"
        description="Spending, items and nutrition across your approved receipts."
      />

      {total === 0 ? (
        <EmptyState
          icon={<LayoutDashboard aria-hidden className="size-6" />}
          title="No receipts yet"
          description="Upload a grocery or restaurant receipt and it will be extracted, shown to you for review, then added to your purchase history."
          action={{ href: "/upload", label: "Upload a receipt" }}
        />
      ) : (
        <>
          <dl className="grid grid-cols-2 gap-3 lg:grid-cols-4">
            {tiles.map((tile) => (
              <div
                key={tile.label}
                className="border-border bg-surface rounded-lg border px-4 py-3"
              >
                <dt className="text-muted-foreground text-xs">{tile.label}</dt>
                <dd className="mt-1 text-2xl font-semibold tabular-nums">{tile.value}</dd>
              </div>
            ))}
          </dl>
          <p className="text-muted-foreground mt-6 text-sm">
            Spending, item and nutrition analytics appear here once receipts are approved.
          </p>
        </>
      )}
    </>
  );
}
