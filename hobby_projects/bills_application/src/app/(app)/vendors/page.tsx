import Link from "next/link";
import { Store } from "lucide-react";

import { RankedBars } from "@/components/charts/ranked-bars";
import { EmptyState, PageHeader } from "@/components/empty-state";
import { DateRangeFilter } from "@/components/filters/date-range-filter";
import { SortSelect } from "@/components/filters/sort-select";
import { formatIsoDate, parseDateRange } from "@/lib/analytics/params";
import { spendingByVendor, type VendorSort } from "@/lib/analytics/spending";
import { formatCount, formatDate, formatMoney } from "@/lib/format";
import { requireUser } from "@/lib/session";

/** Per-user private data: never prerender. */
export const dynamic = "force-dynamic";

/**
 * Where the money goes (spec §15).
 *
 * Vendors with no canonical mapping still appear, grouped by their printed
 * name, so a receipt whose vendor was never confirmed is visible here instead
 * of silently absent. Those rows have no detail page — there is no vendor
 * record to open — which is itself the prompt to map them.
 */
export default async function VendorsPage({ searchParams }: PageProps<"/vendors">) {
  const user = await requireUser();
  const params = await searchParams;
  const range = parseDateRange(params);
  const rawSort = Array.isArray(params.sort) ? params.sort[0] : params.sort;
  const SORTS: VendorSort[] = ["spend", "visits", "recent"];
  const sort = SORTS.includes(rawSort as VendorSort) ? (rawSort as VendorSort) : "spend";
  const vendors = await spendingByVendor(user.id, range, 100, sort);

  const currency = "USD";
  const totalSpend = vendors.reduce((sum, vendor) => sum + vendor.total, 0);

  return (
    <>
      <PageHeader title="Vendors" description="Where your money goes, and how often." />

      <div className="mb-5 flex flex-col gap-3">
        <DateRangeFilter
          preset={range.preset}
          from={range.from ? formatIsoDate(range.from) : null}
          to={range.to ? formatIsoDate(range.to) : null}
          resolvedLabel={range.label}
        />
        <SortSelect
          label="Sort by"
          value={sort}
          options={[
            { value: "spend", label: "Total spend" },
            { value: "visits", label: "Visited most often" },
            { value: "recent", label: "Most recent visit" },
          ]}
        />
      </div>

      {vendors.length === 0 ? (
        <EmptyState
          icon={<Store aria-hidden className="size-6" />}
          title="No vendors yet"
          description="A vendor appears once a receipt from it has been approved. Vendor names are matched across spellings and store numbers, so one shop stays one vendor."
          action={{ href: "/history", label: "Go to purchase history" }}
        />
      ) : (
        <div className="grid gap-5 lg:grid-cols-[minmax(0,1fr)_minmax(0,1.3fr)] lg:items-start">
          <section className="border-border bg-surface rounded-lg border p-4">
            <div className="mb-3 flex items-baseline justify-between gap-2">
              <h2 className="text-sm font-medium">Share of spend</h2>
              <p className="text-muted-foreground text-xs">
                {formatMoney(totalSpend, currency)} total
              </p>
            </div>
            <RankedBars
              rows={vendors.map((vendor) => ({
                key: vendor.vendorId ?? vendor.name,
                label: vendor.name,
                value: vendor.total,
                meta: `${formatCount(vendor.transactionCount)} visit${
                  vendor.transactionCount === 1 ? "" : "s"
                }`,
                href: vendor.vendorId ? `/vendors/${vendor.vendorId}` : undefined,
              }))}
              currency={currency}
              maxRows={12}
            />
          </section>

          <div className="border-border bg-surface overflow-x-auto rounded-lg border">
            <table className="w-full text-sm">
              <thead className="text-muted-foreground border-border border-b text-left text-xs">
                <tr>
                  <th scope="col" className="px-4 py-2 font-medium">
                    Vendor
                  </th>
                  <th scope="col" className="px-4 py-2 text-right font-medium">
                    Visits
                  </th>
                  <th scope="col" className="px-4 py-2 text-right font-medium">
                    Average
                  </th>
                  <th scope="col" className="px-4 py-2 text-right font-medium">
                    Total
                  </th>
                  <th scope="col" className="px-4 py-2 font-medium">
                    Last visit
                  </th>
                </tr>
              </thead>
              <tbody>
                {vendors.map((vendor) => (
                  <tr
                    key={vendor.vendorId ?? vendor.name}
                    className="border-border border-b last:border-0"
                  >
                    <td className="max-w-56 px-4 py-2.5">
                      {vendor.vendorId ? (
                        <Link
                          href={`/vendors/${vendor.vendorId}`}
                          className="hover:text-accent block truncate hover:underline"
                          title={vendor.name}
                        >
                          {vendor.name}
                        </Link>
                      ) : (
                        <>
                          <span className="block truncate" title={vendor.name}>
                            {vendor.name}
                          </span>
                          <span className="text-muted-foreground text-xs">not mapped</span>
                        </>
                      )}
                    </td>
                    <td className="px-4 py-2.5 text-right tabular-nums">
                      {vendor.transactionCount}
                    </td>
                    <td className="px-4 py-2.5 text-right whitespace-nowrap tabular-nums">
                      {formatMoney(vendor.averageTransaction, currency)}
                    </td>
                    <td className="px-4 py-2.5 text-right whitespace-nowrap tabular-nums">
                      {formatMoney(vendor.total, currency)}
                    </td>
                    <td className="px-4 py-2.5 whitespace-nowrap tabular-nums">
                      {formatDate(vendor.lastPurchase)}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>
      )}
    </>
  );
}
