import Link from "next/link";
import { notFound } from "next/navigation";

import { PageHeader } from "@/components/empty-state";
import { getTransactionDetail } from "@/lib/analytics/transactions";
import { UNIT_LABEL } from "@/lib/analytics/items";
import {
  formatDate,
  formatMoney,
  formatQuantity,
  formatUnitPriceValue,
} from "@/lib/format";
import { requireUser } from "@/lib/session";

/** Per-user private data: never prerender. */
export const dynamic = "force-dynamic";

/**
 * One approved receipt in full (spec §13).
 *
 * Both the printed description and the product it was mapped to are shown on
 * every line — the mapping is a pointer, not a replacement, and seeing them
 * side by side is how a wrong mapping gets noticed.
 */
export default async function TransactionPage({ params }: PageProps<"/transactions/[id]">) {
  const user = await requireUser();
  const { id } = await params;

  const transaction = await getTransactionDetail(user.id, id);
  if (!transaction) notFound();

  const currency = transaction.currency || "USD";
  const money = (value: unknown) =>
    value === null || value === undefined ? null : formatMoney(Number(value), currency);
  const sign = transaction.direction === "REFUND" ? "−" : "";

  const vendorName =
    transaction.vendor?.canonicalName ?? transaction.vendorNameRaw ?? "Unknown vendor";
  const itemsSum = transaction.lineItems.reduce((sum, line) => sum + Number(line.totalPrice), 0);

  const totals: Array<{ label: string; value: string | null; strong?: boolean }> = [
    { label: "Line items", value: formatMoney(itemsSum, currency) },
    { label: "Subtotal", value: money(transaction.subtotal) },
    { label: "Discount", value: money(transaction.discount) },
    { label: "Tax", value: money(transaction.tax) },
    { label: "Tip", value: money(transaction.tip) },
    {
      label: transaction.direction === "REFUND" ? "Total refunded" : "Total paid",
      value: transaction.totalAmount !== null ? `${sign}${money(transaction.totalAmount)}` : null,
      strong: true,
    },
  ];

  return (
    <>
      <PageHeader
        title={vendorName}
        description={`${formatDate(transaction.purchaseDate)}${
          transaction.purchaseTime ? ` at ${transaction.purchaseTime}` : ""
        } · ${transaction.kind === "GROCERY" ? "Grocery" : "Restaurant"}${
          transaction.direction === "REFUND" ? " · Refund" : ""
        }`}
      >
        <div className="flex items-center gap-3">
          <Link href={`/review/${transaction.receiptId}`} className="text-accent text-sm underline">
            Edit receipt
          </Link>
          <Link href="/history" className="text-muted-foreground text-sm underline">
            Back to history
          </Link>
        </div>
      </PageHeader>

      <div className="grid gap-5 lg:grid-cols-[minmax(0,2fr)_minmax(0,1fr)] lg:items-start">
        <section className="border-border bg-surface overflow-hidden rounded-lg border">
          <h2 className="border-border border-b px-4 py-2.5 text-sm font-medium">
            {transaction.lineItems.length} line item
            {transaction.lineItems.length === 1 ? "" : "s"}
          </h2>
          <div className="overflow-x-auto">
            <table className="w-full text-sm">
              <thead className="text-muted-foreground border-border border-b text-left text-xs">
                <tr>
                  <th scope="col" className="px-4 py-2 font-medium">
                    As printed
                  </th>
                  <th scope="col" className="px-4 py-2 font-medium">
                    Product
                  </th>
                  <th scope="col" className="px-4 py-2 text-right font-medium">
                    Quantity
                  </th>
                  <th scope="col" className="px-4 py-2 text-right font-medium">
                    Per unit
                  </th>
                  <th scope="col" className="px-4 py-2 text-right font-medium">
                    Total
                  </th>
                </tr>
              </thead>
              <tbody>
                {transaction.lineItems.map((line) => {
                  const unitPrice =
                    line.normalizedUnitPrice !== null && line.normalizedUnit
                      ? formatUnitPriceValue(
                          Number(line.normalizedUnitPrice),
                          UNIT_LABEL[line.normalizedUnit],
                        )
                      : null;
                  return (
                    <tr key={line.id} className="border-border border-b last:border-0">
                      <td className="px-4 py-2.5 align-top">
                        <span className="font-mono text-xs">{line.originalDescription}</span>
                        {line.category ? (
                          <span className="text-muted-foreground block text-xs">
                            {line.category.name}
                          </span>
                        ) : null}
                      </td>
                      <td className="px-4 py-2.5 align-top">
                        {line.canonicalItem ? (
                          <Link
                            href={`/items/${line.canonicalItem.id}`}
                            className="text-accent underline"
                          >
                            {line.canonicalItem.canonicalName}
                            {line.canonicalItem.brand ? ` · ${line.canonicalItem.brand}` : ""}
                          </Link>
                        ) : (
                          <span className="text-muted-foreground text-xs">
                            not mapped
                          </span>
                        )}
                      </td>
                      <td className="px-4 py-2.5 text-right align-top whitespace-nowrap tabular-nums">
                        {formatQuantity(
                          line.originalQuantity === null ? null : Number(line.originalQuantity),
                          line.originalUnit,
                        )}
                        {line.normalizedQuantity !== null && line.normalizedUnit ? (
                          <span className="text-muted-foreground block text-xs">
                            {Number(line.normalizedQuantity).toLocaleString("en-US", {
                              maximumFractionDigits: 2,
                            })}{" "}
                            {UNIT_LABEL[line.normalizedUnit]}
                          </span>
                        ) : null}
                      </td>
                      <td className="px-4 py-2.5 text-right align-top whitespace-nowrap tabular-nums">
                        {unitPrice ?? <span className="text-muted-foreground">—</span>}
                      </td>
                      <td className="px-4 py-2.5 text-right align-top whitespace-nowrap tabular-nums">
                        {formatMoney(Number(line.totalPrice), currency)}
                      </td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>
          {transaction.lineItems.some((line) => line.canonicalItemId === null) ? (
            <p className="text-muted-foreground border-border border-t px-4 py-2.5 text-xs">
              Unmapped lines count toward spending but do not yet join a product&apos;s price
              history. Map them on the{" "}
              <Link href={`/review/${transaction.receiptId}`} className="underline">
                review screen
              </Link>
              .
            </p>
          ) : null}
        </section>

        <div className="flex flex-col gap-5">
          <section className="border-border bg-surface rounded-lg border p-4">
            <h2 className="mb-3 text-sm font-medium">Totals</h2>
            <dl className="flex flex-col gap-1.5 text-sm">
              {totals
                .filter((row) => row.value !== null)
                .map((row) => (
                  <div key={row.label} className="flex justify-between gap-3">
                    <dt className={row.strong ? "font-medium" : "text-muted-foreground"}>
                      {row.label}
                    </dt>
                    <dd className={`tabular-nums ${row.strong ? "font-medium" : ""}`}>
                      {row.value}
                    </dd>
                  </div>
                ))}
            </dl>
            {transaction.currency && transaction.currency !== "USD" ? (
              <p className="text-muted-foreground mt-2.5 text-xs">
                Amounts in {transaction.currency}, as printed. Nothing is converted.
              </p>
            ) : null}
          </section>

          <section className="border-border bg-surface rounded-lg border p-4">
            <h2 className="mb-3 text-sm font-medium">Receipt</h2>
            <dl className="flex flex-col gap-1.5 text-sm">
              <div className="flex justify-between gap-3">
                <dt className="text-muted-foreground">Vendor as printed</dt>
                <dd className="max-w-40 truncate text-right" title={transaction.vendorNameRaw ?? ""}>
                  {transaction.vendorNameRaw ?? "—"}
                </dd>
              </div>
              {transaction.vendor ? (
                <div className="flex justify-between gap-3">
                  <dt className="text-muted-foreground">Canonical vendor</dt>
                  <dd className="text-right">
                    <Link href={`/vendors/${transaction.vendor.id}`} className="text-accent underline">
                      {transaction.vendor.canonicalName}
                    </Link>
                  </dd>
                </div>
              ) : null}
              {transaction.vendorLocation?.storeName || transaction.vendorLocation?.address ? (
                <div className="flex justify-between gap-3">
                  <dt className="text-muted-foreground">Location</dt>
                  <dd className="max-w-40 text-right text-xs">
                    {transaction.vendorLocation.storeName ?? transaction.vendorLocation.address}
                  </dd>
                </div>
              ) : null}
              <div className="flex justify-between gap-3">
                <dt className="text-muted-foreground">Approved</dt>
                <dd className="text-right tabular-nums">
                  {formatDate(transaction.receipt.approvedAt)}
                </dd>
              </div>
              <div className="flex justify-between gap-3">
                <dt className="text-muted-foreground">Pages</dt>
                <dd className="text-right tabular-nums">{transaction.receipt.files.length}</dd>
              </div>
            </dl>
            <Link
              href={`/review/${transaction.receiptId}`}
              className="border-border hover:bg-surface-muted mt-3 block rounded-md border px-3 py-1.5 text-center text-sm"
            >
              View original receipt
            </Link>
          </section>
        </div>
      </div>
    </>
  );
}
