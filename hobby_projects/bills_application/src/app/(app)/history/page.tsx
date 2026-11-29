import Link from "next/link";
import { ReceiptText } from "lucide-react";

import { EmptyState, PageHeader } from "@/components/empty-state";
import { DateRangeFilter } from "@/components/filters/date-range-filter";
import { HistoryFilters } from "@/components/filters/history-filters";
import { Pagination } from "@/components/pagination";
import { PendingReceipts } from "@/components/pending-receipts";
import { formatIsoDate, parseDateRange, parseTransactionFilter } from "@/lib/analytics/params";
import {
  categoryOptions,
  searchTransactions,
  vendorOptions,
} from "@/lib/analytics/transactions";
import { listPendingReceipts } from "@/data/receipts";
import { formatCount, formatDate, formatMoney } from "@/lib/format";
import { requireUser } from "@/lib/session";

/** Per-user private data: never prerender. */
export const dynamic = "force-dynamic";

/**
 * Purchase history (spec §13).
 *
 * The table is approved transactions only — the analytical dataset. Receipts
 * still waiting on the user sit above it, separately, so unreviewed figures are
 * never listed alongside reviewed ones.
 */
export default async function HistoryPage({ searchParams }: PageProps<"/history">) {
  const user = await requireUser();
  const params = await searchParams;
  const range = parseDateRange(params);
  const filter = parseTransactionFilter(params);

  const [results, vendors, categories, pending] = await Promise.all([
    searchTransactions(user.id, range, filter),
    vendorOptions(user.id),
    categoryOptions(user.id),
    listPendingReceipts(user.id),
  ]);

  const currency = results.rows[0]?.currency ?? "USD";
  const hasFilters = Boolean(
    filter.search ||
      filter.kind ||
      filter.direction ||
      filter.vendorId ||
      filter.categoryId ||
      filter.minAmount !== undefined ||
      filter.maxAmount !== undefined,
  );

  return (
    <>
      <PageHeader
        title="Purchase History"
        description="Every approved receipt, searchable by vendor or item."
      />

      {pending.length > 0 ? <PendingReceipts receipts={pending} /> : null}

      <div className="mb-4 flex flex-col gap-3">
        <DateRangeFilter
          preset={range.preset}
          from={range.from ? formatIsoDate(range.from) : null}
          to={range.to ? formatIsoDate(range.to) : null}
          resolvedLabel={range.label}
        />
        <HistoryFilters
          search={filter.search ?? ""}
          kind={filter.kind ?? ""}
          direction={filter.direction ?? ""}
          vendorId={filter.vendorId ?? ""}
          categoryId={filter.categoryId ?? ""}
          minAmount={filter.minAmount !== undefined ? String(filter.minAmount) : ""}
          maxAmount={filter.maxAmount !== undefined ? String(filter.maxAmount) : ""}
          sort={filter.sort}
          vendors={vendors}
          categories={categories}
        />
      </div>

      {results.total === 0 ? (
        <EmptyState
          icon={<ReceiptText aria-hidden className="size-6" />}
          title={hasFilters ? "No purchases match these filters" : "No approved purchases yet"}
          description={
            hasFilters
              ? "Try a wider date range, a different search term, or clear the filters."
              : "Approved receipts appear here with their vendor, date, totals and line items. Review a receipt to add it."
          }
          action={
            hasFilters ? undefined : { href: "/upload", label: "Upload a receipt" }
          }
        />
      ) : (
        <>
          <p className="text-muted-foreground mb-2.5 text-sm">
            {formatCount(results.total)} receipt{results.total === 1 ? "" : "s"} ·{" "}
            <span className="text-foreground font-medium tabular-nums">
              {formatMoney(results.matchedTotal, currency)}
            </span>{" "}
            total
          </p>

          <div className="border-border bg-surface overflow-x-auto rounded-lg border">
            <table className="w-full text-sm">
              <thead className="text-muted-foreground border-border border-b text-left text-xs">
                <tr>
                  <th scope="col" className="px-4 py-2 font-medium">
                    Date
                  </th>
                  <th scope="col" className="px-4 py-2 font-medium">
                    Vendor
                  </th>
                  <th scope="col" className="px-4 py-2 font-medium">
                    Type
                  </th>
                  <th scope="col" className="px-4 py-2 text-right font-medium">
                    Items
                  </th>
                  <th scope="col" className="px-4 py-2 text-right font-medium">
                    Total
                  </th>
                  <th scope="col" className="px-4 py-2 font-medium">
                    <span className="sr-only">Actions</span>
                  </th>
                </tr>
              </thead>
              <tbody>
                {results.rows.map((row) => (
                  <tr key={row.id} className="border-border border-b last:border-0">
                    <td className="px-4 py-2.5 whitespace-nowrap tabular-nums">
                      {formatDate(row.purchaseDate)}
                    </td>
                    <td className="max-w-64 px-4 py-2.5">
                      <Link
                        href={`/transactions/${row.id}`}
                        className="hover:text-accent block truncate hover:underline"
                        title={row.vendorName}
                      >
                        {row.vendorName}
                      </Link>
                      {row.vendorNameRaw && row.vendorNameRaw !== row.vendorName ? (
                        <span
                          className="text-muted-foreground block truncate text-xs"
                          title={row.vendorNameRaw}
                        >
                          printed as {row.vendorNameRaw}
                        </span>
                      ) : null}
                      {row.matchedItems.length > 0 ? (
                        <span className="text-muted-foreground block truncate text-xs">
                          matched {row.matchedItems.join(", ")}
                        </span>
                      ) : null}
                    </td>
                    <td className="px-4 py-2.5 whitespace-nowrap">
                      {row.kind === "GROCERY" ? "Grocery" : "Restaurant"}
                      {row.direction === "REFUND" ? (
                        <span className="bg-warning/15 text-warning ml-1.5 rounded px-1.5 py-0.5 text-xs font-medium">
                          Refund
                        </span>
                      ) : null}
                    </td>
                    <td className="px-4 py-2.5 text-right tabular-nums">{row.itemCount}</td>
                    <td className="px-4 py-2.5 text-right whitespace-nowrap tabular-nums">
                      {row.direction === "REFUND" ? "−" : ""}
                      {formatMoney(row.totalAmount, row.currency)}
                    </td>
                    <td className="px-4 py-2.5 text-right whitespace-nowrap">
                      <Link
                        href={`/transactions/${row.id}`}
                        className="text-accent text-sm underline"
                      >
                        View
                      </Link>
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>

          <Pagination page={results.page} pageCount={results.pageCount} total={results.total} />
        </>
      )}
    </>
  );
}
