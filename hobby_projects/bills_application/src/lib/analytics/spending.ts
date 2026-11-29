import { Prisma } from "@/generated/prisma/client";

import {
  formatIsoDate,
  granularityFor,
  type Granularity,
  type ResolvedRange,
} from "@/lib/analytics/params";
import {
  int,
  num,
  SIGNED_LINE_TOTAL,
  SIGNED_TOTAL,
  transactionScope,
  truncUnit,
} from "@/lib/analytics/sql";
import { readOnlyDb } from "@/lib/prisma";

/**
 * Spending analytics (spec §14).
 *
 * Only approved receipts are in here, because `Transaction` rows are created
 * solely by the approval transaction — nothing reaches these figures without a
 * human having looked at it.
 */

export type SpendingSummary = {
  totalSpend: number;
  transactionCount: number;
  itemCount: number;
  averageTransaction: number;
  grocerySpend: number;
  restaurantSpend: number;
  refundTotal: number;
  taxTotal: number;
  tipTotal: number;
  /** Distinct vendors transacted with in the range. */
  vendorCount: number;
  /**
   * Distinct things bought (spec §4.1).
   *
   * Counted on the canonical product where a line has one and on the folded
   * printed description where it does not — otherwise, with most lines still
   * unmapped, this would read as a handful of items for a year of shopping.
   */
  uniqueItemCount: number;
  firstPurchase: Date | null;
  lastPurchase: Date | null;
  /** Currencies present. More than one means the totals are not comparable. */
  currencies: string[];
};

export async function spendingSummary(
  userId: string,
  range: ResolvedRange,
): Promise<SpendingSummary> {
  const scope = transactionScope(userId, range);

  const [totals] = await readOnlyDb().$queryRaw<
    Array<Record<string, unknown>>
  >(Prisma.sql`
    SELECT
      COALESCE(SUM(${SIGNED_TOTAL}), 0)                                         AS total_spend,
      COUNT(*)                                                                  AS transaction_count,
      COALESCE(SUM(CASE WHEN t."kind" = 'GROCERY'    THEN ${SIGNED_TOTAL} END), 0) AS grocery_spend,
      COALESCE(SUM(CASE WHEN t."kind" = 'RESTAURANT' THEN ${SIGNED_TOTAL} END), 0) AS restaurant_spend,
      COALESCE(SUM(CASE WHEN t."direction" = 'REFUND' THEN COALESCE(t."totalAmount", 0) END), 0) AS refund_total,
      COALESCE(SUM(COALESCE(t."tax", 0)), 0)                                    AS tax_total,
      COALESCE(SUM(COALESCE(t."tip", 0)), 0)                                    AS tip_total,
      COUNT(DISTINCT COALESCE(t."vendorId", t."vendorNameRaw"))                 AS vendor_count,
      MIN(t."purchaseDate")                                                     AS first_purchase,
      MAX(t."purchaseDate")                                                     AS last_purchase,
      ARRAY_AGG(DISTINCT t."currency")                                          AS currencies
    FROM "Transaction" t
    WHERE ${scope}`);

  const [items] = await readOnlyDb().$queryRaw<Array<Record<string, unknown>>>(Prisma.sql`
    SELECT
      COUNT(*) AS item_count,
      COUNT(DISTINCT COALESCE(
        l."canonicalItemId",
        lower(btrim(l."originalDescription"))
      )) AS unique_item_count
    FROM "LineItem" l
    JOIN "Transaction" t ON t."id" = l."transactionId"
    WHERE ${scope}`);

  const transactionCount = int(totals?.transaction_count);
  const totalSpend = num(totals?.total_spend);

  return {
    totalSpend,
    transactionCount,
    itemCount: int(items?.item_count),
    uniqueItemCount: int(items?.unique_item_count),
    averageTransaction: transactionCount > 0 ? totalSpend / transactionCount : 0,
    grocerySpend: num(totals?.grocery_spend),
    restaurantSpend: num(totals?.restaurant_spend),
    refundTotal: num(totals?.refund_total),
    taxTotal: num(totals?.tax_total),
    tipTotal: num(totals?.tip_total),
    vendorCount: int(totals?.vendor_count),
    firstPurchase: (totals?.first_purchase as Date | null) ?? null,
    lastPurchase: (totals?.last_purchase as Date | null) ?? null,
    currencies: ((totals?.currencies as string[] | null) ?? [])
      .filter(Boolean)
      .map((code) => code.trim())
      .sort(),
  };
}

export type TrendPoint = {
  /** Bucket start, UTC. */
  period: string;
  label: string;
  total: number;
  grocery: number;
  restaurant: number;
  transactionCount: number;
};

/**
 * Spend per period, with empty periods present and zeroed.
 *
 * The gaps matter: a month with no receipts is a real zero, and dropping it
 * would compress the axis and make the trend lie about its own shape.
 */
export async function spendingTrend(
  userId: string,
  range: ResolvedRange,
  granularity: Granularity = granularityFor(range),
): Promise<{ granularity: Granularity; points: TrendPoint[] }> {
  const scope = transactionScope(userId, range);
  const unit = truncUnit(granularity);

  const rows = await readOnlyDb().$queryRaw<Array<Record<string, unknown>>>(Prisma.sql`
    SELECT
      date_trunc(${unit}, t."purchaseDate")::date                                AS period,
      COALESCE(SUM(${SIGNED_TOTAL}), 0)                                         AS total,
      COALESCE(SUM(CASE WHEN t."kind" = 'GROCERY'    THEN ${SIGNED_TOTAL} END), 0) AS grocery,
      COALESCE(SUM(CASE WHEN t."kind" = 'RESTAURANT' THEN ${SIGNED_TOTAL} END), 0) AS restaurant,
      COUNT(*)                                                                  AS transaction_count
    FROM "Transaction" t
    WHERE ${scope} AND t."purchaseDate" IS NOT NULL
    GROUP BY 1
    ORDER BY 1`);

  const byPeriod = new Map<string, Record<string, unknown>>();
  for (const row of rows) {
    byPeriod.set(formatIsoDate(row.period as Date), row);
  }

  // Bound the axis by the requested range when it has edges, and by the data
  // when the user asked for all time.
  const first = range.from ?? (rows.length > 0 ? (rows[0].period as Date) : null);
  const last = range.to ?? (rows.length > 0 ? (rows[rows.length - 1].period as Date) : null);
  if (!first || !last) return { granularity, points: [] };

  const points: TrendPoint[] = [];
  for (const bucket of bucketStarts(first, last, granularity)) {
    const key = formatIsoDate(bucket);
    const row = byPeriod.get(key);
    points.push({
      period: key,
      label: bucketLabel(bucket, granularity),
      total: num(row?.total),
      grocery: num(row?.grocery),
      restaurant: num(row?.restaurant),
      transactionCount: int(row?.transaction_count),
    });
  }
  return { granularity, points };
}

/** Every bucket start between two dates, matching Postgres `date_trunc`. */
function bucketStarts(from: Date, to: Date, granularity: Granularity): Date[] {
  const starts: Date[] = [];
  let cursor = truncate(from, granularity);
  const end = truncate(to, granularity);
  // A guard, not a limit: 600 daily buckets is already an unreadable chart, and
  // this keeps a bad date range from building an unbounded array.
  for (let guard = 0; cursor <= end && guard < 600; guard += 1) {
    starts.push(cursor);
    cursor = advance(cursor, granularity);
  }
  return starts;
}

function truncate(date: Date, granularity: Granularity): Date {
  const year = date.getUTCFullYear();
  const month = date.getUTCMonth();
  if (granularity === "month") return new Date(Date.UTC(year, month, 1));
  if (granularity === "day") return new Date(Date.UTC(year, month, date.getUTCDate()));
  // Postgres weeks are ISO: Monday-start.
  const day = new Date(Date.UTC(year, month, date.getUTCDate()));
  const weekday = (day.getUTCDay() + 6) % 7;
  return new Date(day.getTime() - weekday * 86_400_000);
}

function advance(date: Date, granularity: Granularity): Date {
  if (granularity === "month") {
    return new Date(Date.UTC(date.getUTCFullYear(), date.getUTCMonth() + 1, 1));
  }
  return new Date(date.getTime() + (granularity === "week" ? 7 : 1) * 86_400_000);
}

function bucketLabel(date: Date, granularity: Granularity): string {
  if (granularity === "month") {
    return date.toLocaleDateString("en-US", { timeZone: "UTC", month: "short", year: "2-digit" });
  }
  return date.toLocaleDateString("en-US", { timeZone: "UTC", month: "short", day: "numeric" });
}

export type CategorySlice = {
  categoryId: string | null;
  name: string;
  parentName: string | null;
  total: number;
  itemCount: number;
};

/**
 * Spend by category, from line items rather than transaction totals.
 *
 * Uncategorized lines are reported as their own slice rather than dropped —
 * with categorization still unimplemented that slice is most of the data, and
 * hiding it would make the breakdown appear to account for a total it does not.
 */
export async function spendingByCategory(
  userId: string,
  range: ResolvedRange,
): Promise<CategorySlice[]> {
  const scope = transactionScope(userId, range);

  const rows = await readOnlyDb().$queryRaw<Array<Record<string, unknown>>>(Prisma.sql`
    SELECT
      c."id"                                     AS category_id,
      c."name"                                   AS name,
      p."name"                                   AS parent_name,
      COALESCE(SUM(${SIGNED_LINE_TOTAL}), 0)     AS total,
      COUNT(*)                                   AS item_count
    FROM "LineItem" l
    JOIN "Transaction" t ON t."id" = l."transactionId"
    LEFT JOIN "Category" c ON c."id" = l."categoryId"
    LEFT JOIN "Category" p ON p."id" = c."parentCategoryId"
    WHERE ${scope}
    GROUP BY c."id", c."name", p."name"
    ORDER BY total DESC`);

  return rows.map((row) => ({
    categoryId: (row.category_id as string | null) ?? null,
    name: (row.name as string | null) ?? "Uncategorized",
    parentName: (row.parent_name as string | null) ?? null,
    total: num(row.total),
    itemCount: int(row.item_count),
  }));
}

export type VendorSlice = {
  vendorId: string | null;
  name: string;
  total: number;
  transactionCount: number;
  averageTransaction: number;
  lastPurchase: Date | null;
};

/**
 * Spend by vendor, highest first.
 *
 * Grouped on the canonical vendor where one exists and on the printed name
 * where it does not, so a transaction whose vendor was never mapped still
 * appears instead of collapsing into a single nameless row.
 */
export type VendorSort = "spend" | "visits" | "recent";

export async function spendingByVendor(
  userId: string,
  range: ResolvedRange,
  limit = 50,
  sort: VendorSort = "spend",
): Promise<VendorSlice[]> {
  const scope = transactionScope(userId, range);
  // Chosen from a closed set, never interpolated from a query string.
  const order =
    sort === "visits"
      ? Prisma.sql`transaction_count DESC, total DESC`
      : sort === "recent"
        ? Prisma.sql`last_purchase DESC NULLS LAST, total DESC`
        : Prisma.sql`total DESC`;

  const rows = await readOnlyDb().$queryRaw<Array<Record<string, unknown>>>(Prisma.sql`
    SELECT
      v."id"                                              AS vendor_id,
      COALESCE(v."canonicalName", t."vendorNameRaw", 'Unknown vendor') AS name,
      COALESCE(SUM(${SIGNED_TOTAL}), 0)                   AS total,
      COUNT(*)                                            AS transaction_count,
      MAX(t."purchaseDate")                               AS last_purchase
    FROM "Transaction" t
    LEFT JOIN "Vendor" v ON v."id" = t."vendorId"
    WHERE ${scope}
    GROUP BY v."id", COALESCE(v."canonicalName", t."vendorNameRaw", 'Unknown vendor')
    ORDER BY ${order}
    LIMIT ${limit}`);

  return rows.map((row) => {
    const total = num(row.total);
    const count = int(row.transaction_count);
    return {
      vendorId: (row.vendor_id as string | null) ?? null,
      name: row.name as string,
      total,
      transactionCount: count,
      averageTransaction: count > 0 ? total / count : 0,
      lastPurchase: (row.last_purchase as Date | null) ?? null,
    };
  });
}
