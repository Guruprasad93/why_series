import Link from "next/link";
import { AlertTriangle, LayoutDashboard, TrendingDown, TrendingUp } from "lucide-react";

import { ColumnChart } from "@/components/charts/column-chart";
import { RankedBars } from "@/components/charts/ranked-bars";
import { SegmentedBar } from "@/components/charts/segmented-bar";
import { HeroFigure, StatTile } from "@/components/charts/stat-tile";
import { EmptyState, PageHeader } from "@/components/empty-state";
import { DateRangeFilter } from "@/components/filters/date-range-filter";
import { formatIsoDate, granularityFor, parseDateRange } from "@/lib/analytics/params";
import {
  spendingByCategory,
  spendingByVendor,
  spendingSummary,
  spendingTrend,
} from "@/lib/analytics/spending";
import { listItems, significantPriceChanges, UNIT_LABEL } from "@/lib/analytics/items";
import { countReceiptsByStatus } from "@/data/receipts";
import {
  formatCount,
  formatMoney,
  formatPercent,
  formatUnitPriceValue,
} from "@/lib/format";
import { requireUser } from "@/lib/session";

/** Per-user private data: never prerender. */
export const dynamic = "force-dynamic";

/**
 * The dashboard (spec §14).
 *
 * Every figure on this page comes from `lib/analytics`, which reads only
 * approved transactions — so nothing here has reached the screen without a
 * person having checked it. The resolved date range is printed next to the
 * filter, because a total without its period is not a number anyone can use.
 */
export default async function DashboardPage({ searchParams }: PageProps<"/dashboard">) {
  const user = await requireUser();
  const params = await searchParams;
  const range = parseDateRange(params);
  const granularity = granularityFor(range);

  const [
    summary,
    trend,
    categories,
    vendorsBySpend,
    vendorsByVisits,
    frequentItems,
    priceChanges,
    receiptCounts,
  ] = await Promise.all([
    spendingSummary(user.id, range),
    spendingTrend(user.id, range, granularity),
    spendingByCategory(user.id, range),
    spendingByVendor(user.id, range, 8),
    spendingByVendor(user.id, range, 5, "visits"),
    listItems(user.id, range, { sort: "frequency", limit: 5 }),
    significantPriceChanges(user.id, range, 5),
    countReceiptsByStatus(user.id),
  ]);

  const awaitingReview = receiptCounts.AWAITING_REVIEW ?? 0;
  const totalReceipts = Object.values(receiptCounts).reduce((sum, count) => sum + count, 0);
  const currency = summary.currencies[0] ?? "USD";
  const periodWord = granularity === "month" ? "month" : granularity === "week" ? "week" : "day";

  if (totalReceipts === 0) {
    return (
      <>
        <PageHeader
          title="Dashboard"
          description="Spending, items and nutrition across your approved receipts."
        />
        <EmptyState
          icon={<LayoutDashboard aria-hidden className="size-6" />}
          title="No receipts yet"
          description="Upload a grocery or restaurant receipt and it will be extracted, shown to you for review, then added to your purchase history."
          action={{ href: "/upload", label: "Upload a receipt" }}
        />
      </>
    );
  }

  return (
    <>
      <PageHeader
        title="Dashboard"
        description="Spending across your approved receipts."
      />

      <div className="mb-5">
        <DateRangeFilter
          preset={range.preset}
          from={range.from ? formatIsoDate(range.from) : null}
          to={range.to ? formatIsoDate(range.to) : null}
          resolvedLabel={range.label}
        />
      </div>

      {awaitingReview > 0 ? (
        <p className="border-border bg-surface-muted mb-5 rounded-md border px-3.5 py-2.5 text-sm">
          {awaitingReview} receipt{awaitingReview === 1 ? "" : "s"} awaiting review —{" "}
          <Link href="/history" className="text-accent underline">
            review {awaitingReview === 1 ? "it" : "them"}
          </Link>{" "}
          to include {awaitingReview === 1 ? "it" : "them"} in these figures.
        </p>
      ) : null}

      {summary.transactionCount === 0 ? (
        <EmptyState
          icon={<LayoutDashboard aria-hidden className="size-6" />}
          title={`Nothing approved in ${range.label.toLowerCase()}`}
          description="Approved receipts are the only thing these figures count. Widen the date range, or review a receipt to add it."
          action={{ href: "/history", label: "Go to purchase history" }}
        />
      ) : (
        <>
          {summary.currencies.length > 1 ? (
            <p className="border-warning/40 bg-warning/10 text-warning mb-5 flex items-start gap-2 rounded-md border px-3.5 py-2.5 text-sm">
              <AlertTriangle aria-hidden className="mt-0.5 size-4 shrink-0" />
              <span>
                These receipts span {summary.currencies.join(", ")}. Amounts are added up as
                printed and are <strong>not</strong> converted, so the totals below mix currencies.
              </span>
            </p>
          ) : null}

          <div className="grid gap-3 lg:grid-cols-[minmax(0,1.1fr)_minmax(0,2fr)]">
            <HeroFigure
              label={`Total spend · ${range.label.toLowerCase()}`}
              value={formatMoney(summary.totalSpend, currency)}
              hint={
                <>
                  {formatCount(summary.transactionCount)} receipt
                  {summary.transactionCount === 1 ? "" : "s"} ·{" "}
                  {formatCount(summary.itemCount)} item
                  {summary.itemCount === 1 ? "" : "s"}
                  {summary.refundTotal > 0 ? (
                    <>
                      {" "}
                      · net of {formatMoney(summary.refundTotal, currency)} refunded
                    </>
                  ) : null}
                </>
              }
            />
            <dl className="grid grid-cols-2 gap-3 lg:grid-cols-2">
              <StatTile
                label="Average receipt"
                value={formatMoney(summary.averageTransaction, currency)}
              />
              <StatTile label="Vendors" value={formatCount(summary.vendorCount)} />
              <StatTile
                label="Unique items"
                value={formatCount(summary.uniqueItemCount)}
                hint={`${formatCount(summary.itemCount)} lines in total`}
              />
              <StatTile label="Receipts" value={formatCount(receiptCounts.APPROVED ?? 0)} hint="approved" />
            </dl>
          </div>

          <section className="border-border bg-surface mt-5 rounded-lg border p-4">
            <h2 className="mb-3 text-sm font-medium">Grocery versus restaurant</h2>
            <SegmentedBar
              segments={[
                { key: "grocery", label: "Grocery", value: summary.grocerySpend, color: "var(--viz-1)" },
                {
                  key: "restaurant",
                  label: "Restaurant",
                  value: summary.restaurantSpend,
                  color: "var(--viz-2)",
                },
              ]}
              currency={currency}
              emptyMessage="No spending in this period to split."
            />
          </section>

          <section className="border-border bg-surface mt-5 rounded-lg border p-4">
            <div className="mb-1 flex flex-wrap items-baseline justify-between gap-2">
              <h2 className="text-sm font-medium">Spend per {periodWord}</h2>
              <p className="text-muted-foreground text-xs">{range.label}</p>
            </div>
            <ColumnChart
              columns={trend.points.map((point) => ({
                label: point.label,
                value: point.total,
                detail: `${formatCount(point.transactionCount)} receipt${
                  point.transactionCount === 1 ? "" : "s"
                }`,
              }))}
              currency={currency}
              ariaLabel={`Spend per ${periodWord} over ${range.label.toLowerCase()}`}
            />
          </section>

          <div className="mt-5 grid gap-5 lg:grid-cols-2">
            <section className="border-border bg-surface rounded-lg border p-4">
              <h2 className="mb-3 text-sm font-medium">Spend by category</h2>
              <RankedBars
                rows={categories.map((slice) => ({
                  key: slice.categoryId ?? "uncategorized",
                  label: slice.name,
                  value: slice.total,
                  meta: `${formatCount(slice.itemCount)} item${
                    slice.itemCount === 1 ? "" : "s"
                  }${slice.parentName ? ` · ${slice.parentName}` : ""}`,
                  href: slice.categoryId ? `/history?category=${slice.categoryId}` : undefined,
                }))}
                currency={currency}
                maxRows={8}
                emptyMessage="No line items in this period."
              />
              {categories.some((slice) => slice.categoryId === null) ? (
                <p className="text-muted-foreground mt-3 text-xs">
                  Uncategorized is shown rather than hidden: categorization arrives in Phase 5, so
                  most lines land there for now and dropping the slice would make this breakdown
                  look like it accounts for the whole total.
                </p>
              ) : null}
            </section>

            <section className="border-border bg-surface rounded-lg border p-4">
              <div className="mb-3 flex items-baseline justify-between gap-2">
                <h2 className="text-sm font-medium">Spend by vendor</h2>
                <Link href="/vendors" className="text-accent text-xs underline">
                  All vendors
                </Link>
              </div>
              <RankedBars
                rows={vendorsBySpend.map((slice) => ({
                  key: slice.vendorId ?? slice.name,
                  label: slice.name,
                  value: slice.total,
                  meta: `${formatCount(slice.transactionCount)} visit${
                    slice.transactionCount === 1 ? "" : "s"
                  } · ${formatMoney(slice.averageTransaction, currency)} average`,
                  href: slice.vendorId ? `/vendors/${slice.vendorId}` : undefined,
                }))}
                currency={currency}
                emptyMessage="No vendors in this period."
              />
            </section>
          </div>

          <div className="mt-5 grid gap-5 lg:grid-cols-2">
            <section className="border-border bg-surface rounded-lg border p-4">
              <div className="mb-3 flex items-baseline justify-between gap-2">
                <h2 className="text-sm font-medium">Most often bought</h2>
                <Link href="/items?sort=frequency" className="text-accent text-xs underline">
                  All items
                </Link>
              </div>
              {frequentItems.length === 0 ? (
                <p className="text-muted-foreground text-sm">
                  Nothing yet. A line item is counted here once it is mapped to a product during
                  review — until then it counts toward spending but has no identity to count by.
                </p>
              ) : (
                <ol className="flex flex-col gap-2">
                  {frequentItems.map((item) => (
                    <li
                      key={item.canonicalItemId}
                      className="flex items-baseline justify-between gap-3 text-sm"
                    >
                      <Link
                        href={`/items/${item.canonicalItemId}`}
                        className="hover:text-accent min-w-0 truncate hover:underline"
                      >
                        {item.canonicalName}
                      </Link>
                      <span className="text-muted-foreground shrink-0 tabular-nums">
                        {formatCount(item.purchaseCount)}× ·{" "}
                        {formatMoney(item.totalSpend, currency)}
                      </span>
                    </li>
                  ))}
                </ol>
              )}
            </section>

            <section className="border-border bg-surface rounded-lg border p-4">
              <div className="mb-3 flex items-baseline justify-between gap-2">
                <h2 className="text-sm font-medium">Most often visited</h2>
                <Link href="/vendors?sort=visits" className="text-accent text-xs underline">
                  All vendors
                </Link>
              </div>
              <ol className="flex flex-col gap-2">
                {vendorsByVisits.map((vendor) => (
                  <li
                    key={vendor.vendorId ?? vendor.name}
                    className="flex items-baseline justify-between gap-3 text-sm"
                  >
                    {vendor.vendorId ? (
                      <Link
                        href={`/vendors/${vendor.vendorId}`}
                        className="hover:text-accent min-w-0 truncate hover:underline"
                      >
                        {vendor.name}
                      </Link>
                    ) : (
                      <span className="min-w-0 truncate">{vendor.name}</span>
                    )}
                    <span className="text-muted-foreground shrink-0 tabular-nums">
                      {formatCount(vendor.transactionCount)} visit
                      {vendor.transactionCount === 1 ? "" : "s"} ·{" "}
                      {formatMoney(vendor.total, currency)}
                    </span>
                  </li>
                ))}
              </ol>
            </section>
          </div>

          {priceChanges.length > 0 ? (
            <section className="border-border bg-surface mt-5 rounded-lg border p-4">
              <h2 className="text-sm font-medium">Notable price changes</h2>
              <p className="text-muted-foreground mt-1 mb-3 text-xs">
                Per-unit price, first to latest purchase in this period. Only products with at
                least two purchases on different dates, in one unit, and a move of 10% or more.
              </p>
              <ul className="flex flex-col gap-2">
                {priceChanges.map((change) => {
                  const up = change.changePercent > 0;
                  return (
                    <li
                      key={change.canonicalItemId}
                      className="flex flex-wrap items-baseline justify-between gap-x-3 gap-y-0.5 text-sm"
                    >
                      <Link
                        href={`/items/${change.canonicalItemId}`}
                        className="hover:text-accent min-w-0 truncate hover:underline"
                      >
                        {change.canonicalName}
                      </Link>
                      <span className="flex shrink-0 items-center gap-1.5">
                        <span className={up ? "text-danger" : "text-success"}>
                          {up ? (
                            <TrendingUp aria-hidden className="size-3.5" />
                          ) : (
                            <TrendingDown aria-hidden className="size-3.5" />
                          )}
                        </span>
                        <span
                          className={`font-medium tabular-nums ${up ? "text-danger" : "text-success"}`}
                        >
                          {up ? "+" : ""}
                          {formatPercent(change.changePercent, 0)}
                        </span>
                        <span className="text-muted-foreground tabular-nums">
                          {formatUnitPriceValue(change.firstUnitPrice, UNIT_LABEL[change.unit])} →{" "}
                          {formatUnitPriceValue(change.latestUnitPrice, UNIT_LABEL[change.unit])}
                        </span>
                      </span>
                    </li>
                  );
                })}
              </ul>
            </section>
          ) : null}
        </>
      )}
    </>
  );
}
