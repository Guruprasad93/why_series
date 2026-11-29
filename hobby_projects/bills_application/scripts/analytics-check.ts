import "dotenv/config";

import { db } from "../src/lib/prisma";
import {
  granularityFor,
  resolveDateRange,
  transactionFilterSchema,
} from "../src/lib/analytics/params";
import {
  spendingByCategory,
  spendingByVendor,
  spendingSummary,
  spendingTrend,
} from "../src/lib/analytics/spending";
import {
  categoryOptions,
  getTransactionDetail,
  searchTransactions,
  vendorOptions,
} from "../src/lib/analytics/transactions";
import {
  itemPriceHistory,
  itemPurchases,
  itemVendorComparison,
  listItems,
  significantPriceChanges,
  unmappedItemsSummary,
} from "../src/lib/analytics/items";
import { getVendor, vendorSummary, vendorTopItems, vendorTrend } from "../src/lib/analytics/vendors";

/**
 * Read-only exercise of every analytics query against the live database.
 *
 * These functions are mostly raw SQL, which `tsc` cannot check: a wrong column
 * name or a bad GROUP BY only shows up when Postgres runs it. This script runs
 * each one, prints what came back, and checks the ownership boundary.
 *
 * Run with: npm run analytics:check
 */
async function main() {
  const prisma = db();
  const user = await prisma.user.findFirst({ select: { id: true } });
  if (!user) {
    console.log("No users yet — sign in once, then re-run.");
    return;
  }
  console.log(`user ${user.id}\n`);

  console.log("--- spendingSummary, every preset ---");
  for (const preset of ["last7", "last30", "last3m", "last12m", "ytd", "all"] as const) {
    const range = resolveDateRange({ preset });
    const s = await spendingSummary(user.id, range);
    console.log(
      `${preset.padEnd(8)} ${range.label.padEnd(15)} spend=$${s.totalSpend.toFixed(2)} ` +
        `txns=${s.transactionCount} items=${s.itemCount} uniq=${s.uniqueItemCount} ` +
        `vendors=${s.vendorCount} ` +
        `avg=$${s.averageTransaction.toFixed(2)} grocery=$${s.grocerySpend.toFixed(2)} ` +
        `restaurant=$${s.restaurantSpend.toFixed(2)} tax=$${s.taxTotal.toFixed(2)} ` +
        `cur=${JSON.stringify(s.currencies)}`,
    );
  }

  const range = resolveDateRange({ preset: "last12m" });
  const granularity = granularityFor(range);

  console.log(`\n--- spendingTrend (${granularity}) ---`);
  const trend = await spendingTrend(user.id, range);
  const nonzero = trend.points.filter((point) => point.total !== 0);
  console.log(`${trend.points.length} buckets, ${nonzero.length} non-empty`);
  for (const point of nonzero) {
    console.log(`  ${point.period} ${point.label}: $${point.total.toFixed(2)} (${point.transactionCount} receipts)`);
  }

  console.log("\n--- spendingByCategory ---");
  for (const slice of await spendingByCategory(user.id, range)) {
    console.log(`  ${slice.name}: $${slice.total.toFixed(2)} (${slice.itemCount} items)`);
  }

  console.log("\n--- spendingByVendor ---");
  for (const slice of await spendingByVendor(user.id, range)) {
    console.log(
      `  ${slice.name}: $${slice.total.toFixed(2)} · ${slice.transactionCount} visits · ` +
        `avg $${slice.averageTransaction.toFixed(2)} · last ${slice.lastPurchase?.toISOString().slice(0, 10)}`,
    );
  }

  console.log("\n--- custom and empty ranges ---");
  for (const [from, to] of [
    ["2026-11-01", "2026-11-30"],
    ["2026-01-01", "2026-01-31"],
    ["2026-11-30", "2026-11-01"], // deliberately backwards
  ] as const) {
    const custom = resolveDateRange({ from, to });
    const s = await spendingSummary(user.id, custom);
    console.log(`  ${from}..${to} -> "${custom.label}" $${s.totalSpend.toFixed(2)} (${s.transactionCount} txns)`);
  }

  console.log("\n--- searchTransactions ---");
  const filters = [
    {},
    { search: "trader" },
    { search: "joe's" },
    { search: "BANANAS" },
    { search: "nothing matches this" },
    // Bare LIKE wildcards. Unescaped, each would match every row; escaped,
    // they match only a literal % or _, of which there are none.
    { search: "%" },
    { search: "_" },
    { search: "50%" },
    { kind: "GROCERY" as const },
    { kind: "RESTAURANT" as const },
    { direction: "REFUND" as const },
    { minAmount: 40 },
    { maxAmount: 40 },
    { sort: "amount_asc" as const },
    { perPage: 1, page: 2 },
  ];
  for (const filter of filters) {
    const result = await searchTransactions(user.id, range, transactionFilterSchema.parse(filter));
    const first = result.rows[0];
    console.log(
      `  ${JSON.stringify(filter).padEnd(34)} -> ${result.total} rows $${result.matchedTotal.toFixed(2)} ` +
        `pages=${result.pageCount}` +
        (first
          ? ` first="${first.vendorName}" items=${first.itemCount} matched=${JSON.stringify(first.matchedItems)}`
          : ""),
    );
  }

  console.log(`\nvendorOptions = ${JSON.stringify(await vendorOptions(user.id))}`);
  console.log(`categoryOptions = ${JSON.stringify(await categoryOptions(user.id))}`);

  const firstTxn = (
    await searchTransactions(user.id, range, transactionFilterSchema.parse({}))
  ).rows[0];
  if (firstTxn) {
    console.log("\n--- getTransactionDetail ---");
    const detail = await getTransactionDetail(user.id, firstTxn.id);
    console.log(
      `  ${firstTxn.id}: ${detail?.lineItems.length} lines, vendor=${detail?.vendor?.canonicalName}, total=${detail?.totalAmount}`,
    );
    const leak = await getTransactionDetail("not-this-user", firstTxn.id);
    console.log(`  as another user: ${leak === null ? "null — correct" : "LEAKED"}`);
  }

  console.log("\n--- listItems, every sort ---");
  for (const sort of ["spend", "frequency", "recent", "name"] as const) {
    const rows = await listItems(user.id, range, { sort, limit: 3 });
    console.log(
      `  ${sort.padEnd(10)} -> ${rows.map((row) => row.canonicalName).join(", ") || "(none)"}`,
    );
  }

  console.log("\n--- spendingByVendor, every sort ---");
  for (const sort of ["spend", "visits", "recent"] as const) {
    const rows = await spendingByVendor(user.id, range, 3, sort);
    console.log(
      `  ${sort.padEnd(8)} -> ` +
        (rows
          .map((row) => `${row.name} ($${row.total.toFixed(2)}, ${row.transactionCount}v)`)
          .join(", ") || "(none)"),
    );
  }

  console.log("\n--- significantPriceChanges ---");
  const changes = await significantPriceChanges(user.id, range);
  if (changes.length === 0) {
    console.log("  (none: needs 2+ purchases of one product, on different dates, in one unit)");
  }
  for (const change of changes) {
    console.log(
      `  ${change.canonicalName}: ${change.changePercent > 0 ? "+" : ""}` +
        `${change.changePercent.toFixed(1)}% ` +
        `(${change.firstUnitPrice} to ${change.latestUnitPrice} per ${change.unit}, ` +
        `${change.observations} observations)`,
    );
  }

  console.log("\n--- listItems ---");
  const items = await listItems(user.id, range);
  if (items.length === 0) console.log("  (no mapped products)");
  for (const item of items) {
    console.log(
      `  ${item.canonicalName}: ${item.purchaseCount}× $${item.totalSpend.toFixed(2)} ` +
        `vendors=${item.vendorCount} unit=${item.normalizedUnit ?? "—"} ` +
        `qty=${item.totalQuantity ?? "—"} per-month=${item.purchasesPerMonth.toFixed(2)} ` +
        `latest=${item.latestUnitPrice ?? "—"} mixed=${item.mixedUnits}`,
    );
  }

  const unmapped = await unmappedItemsSummary(user.id, range);
  console.log(
    `\nunmapped: ${unmapped.unmappedLines} lines ($${unmapped.unmappedSpend.toFixed(2)}), ` +
      `${unmapped.mappedLines} mapped`,
  );
  for (const entry of unmapped.topDescriptions) {
    console.log(`  "${entry.description}" ×${entry.count} $${entry.total.toFixed(2)}`);
  }

  for (const item of items.slice(0, 3)) {
    console.log(`\n--- item ${item.canonicalName} ---`);
    const purchases = await itemPurchases(user.id, item.canonicalItemId, range);
    console.log(`  ${purchases.length} purchases`);
    const history = await itemPriceHistory(user.id, item.canonicalItemId, range);
    console.log(
      `  priceHistory: unit=${history.unit ?? "—"} series=${history.series.length} ` +
        `excluded=${history.excludedCount} incomparable=${JSON.stringify(history.incomparableUnits)}`,
    );
    const comparison = await itemVendorComparison(user.id, item.canonicalItemId, range);
    console.log(
      `  comparison: ${comparison.comparable ? `${comparison.vendors.length} vendors, cheapest ${comparison.cheapest.vendorName}, spread ${comparison.spreadPercent.toFixed(1)}%, thin=${comparison.thin}` : `refused (${comparison.reason})`}`,
    );
  }

  console.log("\n--- vendors ---");
  const vendor = await prisma.vendor.findFirst({ where: { userId: user.id } });
  if (vendor) {
    const summary = await vendorSummary(user.id, vendor.id, range);
    console.log(
      `  ${vendor.canonicalName}: $${summary.totalSpend.toFixed(2)} · ${summary.transactionCount} visits · ` +
        `${summary.itemCount} items · avg $${summary.averageTransaction.toFixed(2)} · ` +
        `largest $${summary.largestTransaction.toFixed(2)}`,
    );
    const top = await vendorTopItems(user.id, vendor.id, range);
    console.log(`  top items: ${top.map((i) => `${i.label} $${i.totalSpend.toFixed(2)}`).join(", ")}`);
    const vTrend = await vendorTrend(user.id, vendor.id, range, granularity);
    console.log(`  trend: ${JSON.stringify([...vTrend])}`);
    const leak = await getVendor("not-this-user", vendor.id);
    console.log(`  as another user: ${leak === null ? "null — correct" : "LEAKED"}`);
  } else {
    console.log("  (no vendors)");
  }

  await prisma.$disconnect();
}

main().catch((error) => {
  console.error(error);
  process.exit(1);
});
