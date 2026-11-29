import Link from "next/link";
import { notFound } from "next/navigation";

import { ColumnChart } from "@/components/charts/column-chart";
import { RankedBars } from "@/components/charts/ranked-bars";
import { StatTile } from "@/components/charts/stat-tile";
import { PageHeader } from "@/components/empty-state";
import { DateRangeFilter } from "@/components/filters/date-range-filter";
import { formatIsoDate, granularityFor, parseDateRange } from "@/lib/analytics/params";
import { spendingTrend } from "@/lib/analytics/spending";
import { searchTransactions } from "@/lib/analytics/transactions";
import { getVendor, vendorSummary, vendorTopItems, vendorTrend } from "@/lib/analytics/vendors";
import { transactionFilterSchema } from "@/lib/analytics/params";
import { formatCount, formatDate, formatMoney } from "@/lib/format";
import { requireUser } from "@/lib/session";

/** Per-user private data: never prerender. */
export const dynamic = "force-dynamic";

/** One vendor: spend over time, what you buy there, and every visit (spec §15). */
export default async function VendorPage({ params, searchParams }: PageProps<"/vendors/[id]">) {
  const user = await requireUser();
  const { id } = await params;
  const range = parseDateRange(await searchParams);
  const granularity = granularityFor(range);

  const vendor = await getVendor(user.id, id);
  if (!vendor) notFound();

  const [summary, topItems, visits, trend, visitsByPeriod] = await Promise.all([
    vendorSummary(user.id, id, range),
    vendorTopItems(user.id, id, range),
    searchTransactions(
      user.id,
      range,
      transactionFilterSchema.parse({ vendorId: id, perPage: 50 }),
    ),
    // Only for the period axis — the bars come from this vendor's own trend, so
    // empty periods still line up with the dashboard's.
    spendingTrend(user.id, range, granularity),
    vendorTrend(user.id, id, range, granularity),
  ]);

  const currency = visits.rows[0]?.currency ?? "USD";
  const periodWord = granularity === "month" ? "month" : granularity === "week" ? "week" : "day";

  return (
    <>
      <PageHeader
        title={vendor.canonicalName}
        description={
          vendor.aliases.length > 1
            ? `Printed as ${vendor.aliases.map((alias) => alias.originalName).join(", ")}`
            : undefined
        }
      >
        <div className="flex items-center gap-3">
          <Link href={`/history?vendor=${vendor.id}`} className="text-accent text-sm underline">
            Filter history
          </Link>
          <Link href="/vendors" className="text-muted-foreground text-sm underline">
            All vendors
          </Link>
        </div>
      </PageHeader>

      <div className="mb-5">
        <DateRangeFilter
          preset={range.preset}
          from={range.from ? formatIsoDate(range.from) : null}
          to={range.to ? formatIsoDate(range.to) : null}
          resolvedLabel={range.label}
        />
      </div>

      {summary.transactionCount === 0 ? (
        <p className="border-border bg-surface rounded-lg border px-4 py-8 text-center text-sm">
          No visits to {vendor.canonicalName} in {range.label.toLowerCase()}.
        </p>
      ) : (
        <>
          <dl className="grid grid-cols-2 gap-3 lg:grid-cols-4">
            <StatTile label="Total spend" value={formatMoney(summary.totalSpend, currency)} />
            <StatTile label="Visits" value={formatCount(summary.transactionCount)} />
            <StatTile
              label="Average receipt"
              value={formatMoney(summary.averageTransaction, currency)}
            />
            <StatTile
              label="Items bought"
              value={formatCount(summary.itemCount)}
              hint={
                summary.firstPurchase
                  ? `since ${formatDate(summary.firstPurchase)}`
                  : undefined
              }
            />
          </dl>

          <section className="border-border bg-surface mt-5 rounded-lg border p-4">
            <h2 className="mb-1 text-sm font-medium">Spend per {periodWord} here</h2>
            <ColumnChart
              columns={trend.points.map((point) => ({
                label: point.label,
                value: visitsByPeriod.get(point.period) ?? 0,
              }))}
              currency={currency}
              ariaLabel={`Spend per ${periodWord} at ${vendor.canonicalName}`}
            />
          </section>

          <div className="mt-5 grid gap-5 lg:grid-cols-2">
            <section className="border-border bg-surface rounded-lg border p-4">
              <h2 className="mb-3 text-sm font-medium">What you buy here</h2>
              <RankedBars
                rows={topItems.map((item) => ({
                  key: item.canonicalItemId ?? item.label,
                  label: item.label,
                  value: item.totalSpend,
                  meta: `${formatCount(item.purchaseCount)}×${
                    item.canonicalItemId ? "" : " · not mapped to a product"
                  }`,
                  href: item.canonicalItemId ? `/items/${item.canonicalItemId}` : undefined,
                }))}
                currency={currency}
                maxRows={10}
                emptyMessage="No line items recorded for this vendor."
              />
            </section>

            <section className="border-border bg-surface overflow-hidden rounded-lg border">
              <h2 className="border-border border-b px-4 py-2.5 text-sm font-medium">
                Visits
              </h2>
              <div className="max-h-96 overflow-y-auto">
                <table className="w-full text-sm">
                  <thead className="bg-surface text-muted-foreground border-border sticky top-0 border-b text-left text-xs">
                    <tr>
                      <th scope="col" className="px-4 py-2 font-medium">
                        Date
                      </th>
                      <th scope="col" className="px-4 py-2 text-right font-medium">
                        Items
                      </th>
                      <th scope="col" className="px-4 py-2 text-right font-medium">
                        Total
                      </th>
                    </tr>
                  </thead>
                  <tbody>
                    {visits.rows.map((visit) => (
                      <tr key={visit.id} className="border-border border-b last:border-0">
                        <td className="px-4 py-2.5 whitespace-nowrap tabular-nums">
                          <Link
                            href={`/transactions/${visit.id}`}
                            className="hover:text-accent hover:underline"
                          >
                            {formatDate(visit.purchaseDate)}
                          </Link>
                        </td>
                        <td className="px-4 py-2.5 text-right tabular-nums">{visit.itemCount}</td>
                        <td className="px-4 py-2.5 text-right whitespace-nowrap tabular-nums">
                          {visit.direction === "REFUND" ? "−" : ""}
                          {formatMoney(visit.totalAmount, visit.currency)}
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </section>
          </div>

          {vendor.locations.length > 0 ? (
            <section className="border-border bg-surface mt-5 rounded-lg border p-4">
              <h2 className="text-sm font-medium">Locations</h2>
              <ul className="text-muted-foreground mt-2 flex flex-col gap-1 text-sm">
                {vendor.locations.map((location) => (
                  <li key={location.id}>
                    {[location.storeName, location.address].filter(Boolean).join(" · ")}
                  </li>
                ))}
              </ul>
            </section>
          ) : null}
        </>
      )}
    </>
  );
}
