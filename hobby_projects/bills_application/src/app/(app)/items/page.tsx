import Link from "next/link";
import { Boxes } from "lucide-react";

import { EmptyState, PageHeader } from "@/components/empty-state";
import { DateRangeFilter } from "@/components/filters/date-range-filter";
import { ItemSearch } from "@/components/filters/item-search";
import { SortSelect } from "@/components/filters/sort-select";
import { formatIsoDate, parseDateRange } from "@/lib/analytics/params";
import {
  type ItemSort,
  listItems,
  UNIT_LABEL,
  unmappedItemsSummary,
} from "@/lib/analytics/items";
import {
  formatCount,
  formatDate,
  formatMoney,
  formatQuantity,
  formatUnitPriceValue,
} from "@/lib/format";
import { requireUser } from "@/lib/session";

/** Per-user private data: never prerender. */
export const dynamic = "force-dynamic";

/**
 * Items you buy (spec §15).
 *
 * A row here is a *canonical product* — the thing price history attaches to —
 * not a printed line. Lines that were never mapped to a product cannot appear,
 * so the count of them is stated plainly at the top: an item list that silently
 * covered a fraction of the receipts would be worse than one that says so.
 */
export default async function ItemsPage({ searchParams }: PageProps<"/items">) {
  const user = await requireUser();
  const params = await searchParams;
  const range = parseDateRange(params);
  const one = (key: string): string | undefined => {
    const value = params[key];
    const text = Array.isArray(value) ? value[0] : value;
    return text?.trim() || undefined;
  };
  const search = one("q");
  const SORTS: ItemSort[] = ["spend", "frequency", "recent", "name"];
  const rawSort = one("sort");
  const sort = SORTS.includes(rawSort as ItemSort) ? (rawSort as ItemSort) : "spend";

  const [items, unmapped] = await Promise.all([
    listItems(user.id, range, { search, sort }),
    unmappedItemsSummary(user.id, range),
  ]);

  const currency = "USD";
  const nothingMapped = unmapped.mappedLines === 0;

  return (
    <>
      <PageHeader
        title="Items"
        description="What you buy, what it costs, and where it costs least."
      />

      <div className="mb-4 flex flex-col gap-3">
        <DateRangeFilter
          preset={range.preset}
          from={range.from ? formatIsoDate(range.from) : null}
          to={range.to ? formatIsoDate(range.to) : null}
          resolvedLabel={range.label}
        />
        <div className="flex flex-wrap items-center gap-3">
          <ItemSearch search={search ?? ""} />
          <SortSelect
            label="Sort by"
            value={sort}
            options={[
              { value: "spend", label: "Total spend" },
              { value: "frequency", label: "Bought most often" },
              { value: "recent", label: "Most recent" },
              { value: "name", label: "Name" },
            ]}
          />
        </div>
      </div>

      {unmapped.unmappedLines > 0 ? (
        <section className="border-border bg-surface-muted mb-5 rounded-lg border px-4 py-3">
          <h2 className="text-sm font-medium">
            {formatCount(unmapped.unmappedLines)} line
            {unmapped.unmappedLines === 1 ? "" : "s"} not yet mapped to a product
          </h2>
          <p className="text-muted-foreground mt-1 text-sm">
            They count toward spending ({formatMoney(unmapped.unmappedSpend, currency)}) but have no
            price history, because the same thing bought twice is only recognised as the same thing
            once it points at a product. Map a line to a product — or create one from it — on the
            review screen, and every later receipt with that wording maps itself.
          </p>
          {unmapped.topDescriptions.length > 0 ? (
            <ul className="mt-2.5 flex flex-wrap gap-1.5">
              {unmapped.topDescriptions.map((entry) => (
                <li key={entry.description}>
                  <Link
                    href={`/review/${entry.receiptId}`}
                    className="border-border bg-surface hover:border-accent block rounded-md border px-2 py-1 font-mono text-xs"
                    title={`${entry.count} line${entry.count === 1 ? "" : "s"} · ${formatMoney(
                      entry.total,
                      currency,
                    )}`}
                  >
                    {entry.description}
                    {entry.count > 1 ? (
                      <span className="text-muted-foreground"> ×{entry.count}</span>
                    ) : null}
                  </Link>
                </li>
              ))}
            </ul>
          ) : null}
        </section>
      ) : null}

      {items.length === 0 ? (
        <EmptyState
          icon={<Boxes aria-hidden className="size-6" />}
          title={
            search
              ? "No products match that search"
              : nothingMapped
                ? "No products yet"
                : "No products in this period"
          }
          description={
            search
              ? "Try a shorter term — product names and the printed descriptions behind them are both searched."
              : nothingMapped
                ? "Products are created when you map a line item to one during review. Once two receipts point at the same product, its price history and cross-vendor comparison appear here."
                : "Widen the date range to see products bought outside it."
          }
          action={nothingMapped ? { href: "/history", label: "Review a receipt" } : undefined}
        />
      ) : (
        <div className="border-border bg-surface overflow-x-auto rounded-lg border">
          <table className="w-full text-sm">
            <thead className="text-muted-foreground border-border border-b text-left text-xs">
              <tr>
                <th scope="col" className="px-4 py-2 font-medium">
                  Product
                </th>
                <th scope="col" className="px-4 py-2 text-right font-medium">
                  Bought
                </th>
                <th scope="col" className="px-4 py-2 text-right font-medium">
                  Quantity
                </th>
                <th scope="col" className="px-4 py-2 text-right font-medium">
                  Vendors
                </th>
                <th scope="col" className="px-4 py-2 text-right font-medium">
                  Latest unit price
                </th>
                <th scope="col" className="px-4 py-2 text-right font-medium">
                  Total spend
                </th>
                <th scope="col" className="px-4 py-2 font-medium">
                  Last bought
                </th>
              </tr>
            </thead>
            <tbody>
              {items.map((item) => (
                <tr key={item.canonicalItemId} className="border-border border-b last:border-0">
                  <td className="max-w-72 px-4 py-2.5">
                    <Link
                      href={`/items/${item.canonicalItemId}`}
                      className="hover:text-accent block truncate hover:underline"
                      title={item.canonicalName}
                    >
                      {item.canonicalName}
                    </Link>
                    <span className="text-muted-foreground block truncate text-xs">
                      {[item.brand, item.categoryName].filter(Boolean).join(" · ") || "—"}
                    </span>
                  </td>
                  <td className="px-4 py-2.5 text-right align-top tabular-nums">
                    {item.purchaseCount}
                    {item.purchaseCount > 1 ? (
                      <span className="text-muted-foreground block text-xs">
                        {item.purchasesPerMonth >= 1
                          ? `${item.purchasesPerMonth.toFixed(1)}/month`
                          : `${(item.purchasesPerMonth * 12).toFixed(1)}/year`}
                      </span>
                    ) : null}
                  </td>
                  <td className="px-4 py-2.5 text-right align-top whitespace-nowrap tabular-nums">
                    {item.totalQuantity !== null && item.normalizedUnit ? (
                      formatQuantity(item.totalQuantity, UNIT_LABEL[item.normalizedUnit])
                    ) : (
                      <span
                        className="text-muted-foreground"
                        title={
                          item.mixedUnits
                            ? "Recorded in more than one unit, so a total would be meaningless"
                            : "No convertible quantity recorded"
                        }
                      >
                        —
                      </span>
                    )}
                  </td>
                  <td className="px-4 py-2.5 text-right align-top tabular-nums">
                    {item.vendorCount}
                  </td>
                  <td className="px-4 py-2.5 text-right whitespace-nowrap tabular-nums">
                    {item.latestUnitPrice !== null && item.normalizedUnit ? (
                      formatUnitPriceValue(item.latestUnitPrice, UNIT_LABEL[item.normalizedUnit])
                    ) : (
                      <span className="text-muted-foreground" title="No quantity and unit recorded">
                        —
                      </span>
                    )}
                    {item.mixedUnits ? (
                      <span
                        className="text-warning block text-xs"
                        title="Recorded in more than one unit, so prices are not comparable"
                      >
                        mixed units
                      </span>
                    ) : null}
                  </td>
                  <td className="px-4 py-2.5 text-right whitespace-nowrap tabular-nums">
                    {formatMoney(item.totalSpend, currency)}
                  </td>
                  <td className="px-4 py-2.5 whitespace-nowrap tabular-nums">
                    {formatDate(item.lastPurchase)}
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}
    </>
  );
}
