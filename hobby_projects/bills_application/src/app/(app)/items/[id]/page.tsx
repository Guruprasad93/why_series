import Link from "next/link";
import { notFound } from "next/navigation";
import { Info, TrendingDown } from "lucide-react";

import { PriceLineChart } from "@/components/charts/price-line-chart";
import { StatTile } from "@/components/charts/stat-tile";
import { PageHeader } from "@/components/empty-state";
import { DateRangeFilter } from "@/components/filters/date-range-filter";
import { formatIsoDate, parseDateRange } from "@/lib/analytics/params";
import {
  getCanonicalItem,
  itemPriceHistory,
  itemPurchases,
  itemVendorComparison,
  MIN_OBSERVATIONS_FOR_COMPARISON,
  UNIT_LABEL,
} from "@/lib/analytics/items";
import {
  formatCount,
  formatDate,
  formatMoney,
  formatPercent,
  formatQuantity,
  formatUnitPriceFixed,
  formatUnitPriceValue,
  unitPriceDecimals,
} from "@/lib/format";
import { requireUser } from "@/lib/session";

/** Per-user private data: never prerender. */
export const dynamic = "force-dynamic";

/**
 * One product: its price over time, and what it costs at each vendor
 * (spec §13, §14, acceptance scenario 6).
 *
 * The comparison is on `normalizedUnitPrice` — per gram, per millilitre or per
 * item — because that is the only figure that means the same thing at two
 * different shops. Where it cannot be computed, this page says so rather than
 * comparing totals that describe different quantities.
 */
export default async function ItemPage({ params, searchParams }: PageProps<"/items/[id]">) {
  const user = await requireUser();
  const { id } = await params;
  const range = parseDateRange(await searchParams);

  const item = await getCanonicalItem(user.id, id);
  if (!item) notFound();

  const [purchases, history, comparison] = await Promise.all([
    itemPurchases(user.id, id, range),
    itemPriceHistory(user.id, id, range),
    itemVendorComparison(user.id, id, range),
  ]);

  const currency = purchases[0]?.currency ?? "USD";
  const totalSpend = purchases.reduce(
    (sum, purchase) =>
      sum + (purchase.direction === "REFUND" ? -purchase.totalPrice : purchase.totalPrice),
    0,
  );
  const unitLabel = history.unit ? UNIT_LABEL[history.unit] : null;

  return (
    <>
      <PageHeader
        title={item.canonicalName}
        description={[item.brand, item.category?.name].filter(Boolean).join(" · ") || undefined}
      >
        <Link href="/items" className="text-muted-foreground text-sm underline">
          Back to items
        </Link>
      </PageHeader>

      <div className="mb-5">
        <DateRangeFilter
          preset={range.preset}
          from={range.from ? formatIsoDate(range.from) : null}
          to={range.to ? formatIsoDate(range.to) : null}
          resolvedLabel={range.label}
        />
      </div>

      {purchases.length === 0 ? (
        <p className="border-border bg-surface rounded-lg border px-4 py-8 text-center text-sm">
          No purchases of this product in {range.label.toLowerCase()}.
        </p>
      ) : (
        <>
          <dl className="grid grid-cols-2 gap-3 lg:grid-cols-4">
            <StatTile label="Times bought" value={formatCount(purchases.length)} />
            <StatTile label="Total spend" value={formatMoney(totalSpend, currency)} />
            <StatTile
              label="Vendors"
              value={formatCount(new Set(purchases.map((p) => p.vendorName)).size)}
            />
            <StatTile
              label="Latest unit price"
              value={
                history.series.length > 0 && unitLabel
                  ? formatUnitPriceValue(
                      history.series
                        .flatMap((series) => series.points)
                        .sort((a, b) => b.date.localeCompare(a.date))[0].unitPrice,
                      unitLabel,
                    )
                  : "—"
              }
              tone={history.series.length > 0 ? "default" : "muted"}
            />
          </dl>

          {comparison.comparable ? (
            <section className="border-border bg-surface mt-5 rounded-lg border p-4">
              <div className="mb-3 flex flex-wrap items-baseline justify-between gap-2">
                <h2 className="text-sm font-medium">Price by vendor</h2>
                <p className="text-muted-foreground text-xs">
                  per {UNIT_LABEL[comparison.unit]} · average over {range.label.toLowerCase()}
                </p>
              </div>

              {comparison.vendors.length > 1 && comparison.spreadPercent > 0 ? (
                <p className="border-success/40 bg-success/10 text-success mb-3 flex items-start gap-2 rounded-md border px-3 py-2 text-sm">
                  <TrendingDown aria-hidden className="mt-0.5 size-4 shrink-0" />
                  <span>
                    <strong>{comparison.cheapest.vendorName}</strong> is{" "}
                    {formatPercent(comparison.spreadPercent, 0)} cheaper per{" "}
                    {UNIT_LABEL[comparison.unit]} than {comparison.dearest.vendorName}.
                  </span>
                </p>
              ) : null}

              {comparison.thin ? (
                <p className="text-muted-foreground mb-3 flex items-start gap-2 text-xs">
                  <Info aria-hidden className="mt-0.5 size-3.5 shrink-0" />
                  <span>
                    At least one vendor has fewer than {MIN_OBSERVATIONS_FOR_COMPARISON}{" "}
                    observations, so this is a single reading rather than a reliable average.
                  </span>
                </p>
              ) : null}

              <div className="overflow-x-auto">
                <table className="w-full text-sm">
                  <thead className="text-muted-foreground border-border border-b text-left text-xs">
                    <tr>
                      <th scope="col" className="py-2 pr-4 font-medium">
                        Vendor
                      </th>
                      <th scope="col" className="px-4 py-2 text-right font-medium">
                        Average
                      </th>
                      <th scope="col" className="px-4 py-2 text-right font-medium">
                        Range
                      </th>
                      <th scope="col" className="px-4 py-2 text-right font-medium">
                        Latest
                      </th>
                      <th scope="col" className="px-4 py-2 text-right font-medium">
                        Observations
                      </th>
                    </tr>
                  </thead>
                  <tbody>
                    {comparison.vendors.map((vendor) => (
                      <tr
                        key={vendor.vendorId ?? vendor.vendorName}
                        className="border-border border-b last:border-0"
                      >
                        <td className="py-2.5 pr-4">
                          {vendor.vendorId ? (
                            <Link
                              href={`/vendors/${vendor.vendorId}`}
                              className="hover:text-accent hover:underline"
                            >
                              {vendor.vendorName}
                            </Link>
                          ) : (
                            vendor.vendorName
                          )}
                          {vendor === comparison.cheapest && comparison.vendors.length > 1 ? (
                            <span className="bg-success/15 text-success ml-1.5 rounded px-1.5 py-0.5 text-xs font-medium">
                              Cheapest
                            </span>
                          ) : null}
                        </td>
                        <td className="px-4 py-2.5 text-right whitespace-nowrap tabular-nums">
                          {formatUnitPriceValue(
                            vendor.averageUnitPrice,
                            UNIT_LABEL[comparison.unit],
                          )}
                        </td>
                        <td className="text-muted-foreground px-4 py-2.5 text-right whitespace-nowrap text-xs tabular-nums">
                          {vendor.minUnitPrice === vendor.maxUnitPrice
                            ? "—"
                            : `${formatUnitPriceFixed(
                                vendor.minUnitPrice,
                                unitPriceDecimals(vendor.maxUnitPrice),
                              )} – ${formatUnitPriceFixed(
                                vendor.maxUnitPrice,
                                unitPriceDecimals(vendor.maxUnitPrice),
                              )}`}
                        </td>
                        <td className="px-4 py-2.5 text-right whitespace-nowrap tabular-nums">
                          {formatUnitPriceValue(
                            vendor.latestUnitPrice,
                            UNIT_LABEL[comparison.unit],
                          )}
                          <span className="text-muted-foreground block text-xs">
                            {vendor.latestDate}
                          </span>
                        </td>
                        <td className="px-4 py-2.5 text-right tabular-nums">
                          {vendor.observations}
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </section>
          ) : (
            <section className="border-border bg-surface mt-5 rounded-lg border p-4">
              <h2 className="text-sm font-medium">Price by vendor</h2>
              <p className="text-muted-foreground mt-1.5 flex items-start gap-2 text-sm">
                <Info aria-hidden className="mt-0.5 size-4 shrink-0" />
                <span>{comparison.detail}</span>
              </p>
            </section>
          )}

          {history.series.length > 0 && unitLabel ? (
            <section className="border-border bg-surface mt-5 rounded-lg border p-4">
              <div className="mb-1 flex flex-wrap items-baseline justify-between gap-2">
                <h2 className="text-sm font-medium">Price per {unitLabel} over time</h2>
                {history.excludedCount > 0 ? (
                  <p className="text-muted-foreground text-xs">
                    {history.excludedCount} purchase
                    {history.excludedCount === 1 ? "" : "s"} not plotted — no comparable unit price
                  </p>
                ) : null}
              </div>
              <PriceLineChart
                unitLabel={unitLabel}
                series={history.series.map((series) => ({
                  key: series.vendorId ?? series.vendorName,
                  name: series.vendorName,
                  points: series.points,
                }))}
              />
            </section>
          ) : null}

          <section className="border-border bg-surface mt-5 overflow-hidden rounded-lg border">
            <h2 className="border-border border-b px-4 py-2.5 text-sm font-medium">
              Every purchase
            </h2>
            <div className="overflow-x-auto">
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
                      As printed
                    </th>
                    <th scope="col" className="px-4 py-2 text-right font-medium">
                      Quantity
                    </th>
                    <th scope="col" className="px-4 py-2 text-right font-medium">
                      Per unit
                    </th>
                    <th scope="col" className="px-4 py-2 text-right font-medium">
                      Paid
                    </th>
                  </tr>
                </thead>
                <tbody>
                  {purchases.map((purchase) => (
                    <tr key={purchase.lineItemId} className="border-border border-b last:border-0">
                      <td className="px-4 py-2.5 whitespace-nowrap tabular-nums">
                        <Link
                          href={`/transactions/${purchase.transactionId}`}
                          className="hover:text-accent hover:underline"
                        >
                          {formatDate(purchase.purchaseDate)}
                        </Link>
                        {purchase.direction === "REFUND" ? (
                          <span className="bg-warning/15 text-warning ml-1.5 rounded px-1.5 py-0.5 text-xs font-medium">
                            Refund
                          </span>
                        ) : null}
                      </td>
                      <td className="max-w-40 truncate px-4 py-2.5" title={purchase.vendorName}>
                        {purchase.vendorName}
                      </td>
                      <td className="max-w-48 truncate px-4 py-2.5 font-mono text-xs" title={purchase.originalDescription}>
                        {purchase.originalDescription}
                      </td>
                      <td className="px-4 py-2.5 text-right whitespace-nowrap tabular-nums">
                        {formatQuantity(purchase.quantity, purchase.unit)}
                      </td>
                      <td className="px-4 py-2.5 text-right whitespace-nowrap tabular-nums">
                        {purchase.normalizedUnitPrice !== null && purchase.normalizedUnit ? (
                          formatUnitPriceValue(
                            purchase.normalizedUnitPrice,
                            UNIT_LABEL[purchase.normalizedUnit],
                          )
                        ) : (
                          <span
                            className="text-muted-foreground"
                            title="No quantity and recognised unit on this line, so no per-unit price"
                          >
                            —
                          </span>
                        )}
                      </td>
                      <td className="px-4 py-2.5 text-right whitespace-nowrap tabular-nums">
                        {formatMoney(purchase.totalPrice, purchase.currency)}
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </section>
        </>
      )}

      {item.aliases.length > 0 ? (
        <section className="border-border bg-surface mt-5 rounded-lg border p-4">
          <h2 className="text-sm font-medium">Printed as</h2>
          <p className="text-muted-foreground mt-1 text-xs">
            Every wording that maps to this product. A new receipt using any of these maps itself.
          </p>
          <ul className="mt-2.5 flex flex-wrap gap-1.5">
            {item.aliases.map((alias) => (
              <li
                key={alias.originalDescription}
                className="border-border rounded-md border px-2 py-1 font-mono text-xs"
                title={`mapped by ${alias.source === "USER" ? "you" : alias.source.toLowerCase()}`}
              >
                {alias.originalDescription}
              </li>
            ))}
          </ul>
        </section>
      ) : null}
    </>
  );
}
