import { Prisma } from "@/generated/prisma/client";

import { formatIsoDate, type Granularity, type ResolvedRange } from "@/lib/analytics/params";
import {
  int,
  num,
  SIGNED_LINE_TOTAL,
  SIGNED_TOTAL,
  transactionScope,
  truncUnit,
} from "@/lib/analytics/sql";
import { readOnlyDb } from "@/lib/prisma";

/** Vendor-level analytics (spec §15): where the money goes, and on what. */

export async function getVendor(userId: string, vendorId: string) {
  return readOnlyDb().vendor.findFirst({
    where: { id: vendorId, userId },
    include: {
      aliases: {
        select: { originalName: true, source: true },
        orderBy: { createdAt: "asc" },
      },
      locations: {
        select: { id: true, storeName: true, address: true },
        orderBy: { createdAt: "asc" },
      },
    },
  });
}

export type VendorSummary = {
  totalSpend: number;
  transactionCount: number;
  itemCount: number;
  averageTransaction: number;
  largestTransaction: number;
  firstPurchase: Date | null;
  lastPurchase: Date | null;
};

export async function vendorSummary(
  userId: string,
  vendorId: string,
  range: ResolvedRange,
): Promise<VendorSummary> {
  const scope = transactionScope(userId, range);

  const [row] = await readOnlyDb().$queryRaw<Array<Record<string, unknown>>>(Prisma.sql`
    SELECT
      COALESCE(SUM(${SIGNED_TOTAL}), 0)          AS total_spend,
      COUNT(*)                                   AS transaction_count,
      COALESCE(MAX(COALESCE(t."totalAmount", 0)), 0) AS largest_transaction,
      MIN(t."purchaseDate")                      AS first_purchase,
      MAX(t."purchaseDate")                      AS last_purchase
    FROM "Transaction" t
    WHERE ${scope} AND t."vendorId" = ${vendorId}`);

  const [items] = await readOnlyDb().$queryRaw<Array<Record<string, unknown>>>(Prisma.sql`
    SELECT COUNT(*) AS item_count
    FROM "LineItem" l
    JOIN "Transaction" t ON t."id" = l."transactionId"
    WHERE ${scope} AND t."vendorId" = ${vendorId}`);

  const count = int(row?.transaction_count);
  const total = num(row?.total_spend);
  return {
    totalSpend: total,
    transactionCount: count,
    itemCount: int(items?.item_count),
    averageTransaction: count > 0 ? total / count : 0,
    largestTransaction: num(row?.largest_transaction),
    firstPurchase: (row?.first_purchase as Date | null) ?? null,
    lastPurchase: (row?.last_purchase as Date | null) ?? null,
  };
}

export type VendorItemRow = {
  canonicalItemId: string | null;
  label: string;
  purchaseCount: number;
  totalSpend: number;
  lastPurchase: Date | null;
};

/**
 * What this vendor sells you, by spend.
 *
 * Grouped on the canonical product where one exists and on the printed
 * description where it does not, so unmapped lines are still visible here —
 * at one vendor the printed wording is consistent enough to be useful, even
 * though it cannot be compared across vendors.
 */
export async function vendorTopItems(
  userId: string,
  vendorId: string,
  range: ResolvedRange,
  limit = 20,
): Promise<VendorItemRow[]> {
  const scope = transactionScope(userId, range);

  const rows = await readOnlyDb().$queryRaw<Array<Record<string, unknown>>>(Prisma.sql`
    SELECT
      l."canonicalItemId"                                   AS canonical_item_id,
      COALESCE(ci."canonicalName", l."originalDescription")  AS label,
      COUNT(*)                                              AS purchase_count,
      COALESCE(SUM(${SIGNED_LINE_TOTAL}), 0)                AS total_spend,
      MAX(t."purchaseDate")                                 AS last_purchase
    FROM "LineItem" l
    JOIN "Transaction" t ON t."id" = l."transactionId"
    LEFT JOIN "CanonicalItem" ci ON ci."id" = l."canonicalItemId"
    WHERE ${scope} AND t."vendorId" = ${vendorId}
    GROUP BY l."canonicalItemId", COALESCE(ci."canonicalName", l."originalDescription")
    ORDER BY total_spend DESC
    LIMIT ${limit}`);

  return rows.map((row) => ({
    canonicalItemId: (row.canonical_item_id as string | null) ?? null,
    label: row.label as string,
    purchaseCount: int(row.purchase_count),
    totalSpend: num(row.total_spend),
    lastPurchase: (row.last_purchase as Date | null) ?? null,
  }));
}

/**
 * Spend per period at one vendor, with empty periods zeroed.
 *
 * Its own query rather than a roll-up of the visit list: the visit list is
 * paginated, so deriving the trend from it would silently stop at the page
 * boundary and draw a chart that disagrees with the totals above it.
 */
export async function vendorTrend(
  userId: string,
  vendorId: string,
  range: ResolvedRange,
  granularity: Granularity,
): Promise<Map<string, number>> {
  const scope = transactionScope(userId, range);

  const rows = await readOnlyDb().$queryRaw<Array<Record<string, unknown>>>(Prisma.sql`
    SELECT
      date_trunc(${truncUnit(granularity)}, t."purchaseDate")::date AS period,
      COALESCE(SUM(${SIGNED_TOTAL}), 0)                             AS total
    FROM "Transaction" t
    WHERE ${scope} AND t."vendorId" = ${vendorId} AND t."purchaseDate" IS NOT NULL
    GROUP BY 1
    ORDER BY 1`);

  return new Map(
    rows.map((row) => [formatIsoDate(row.period as Date), num(row.total)] as const),
  );
}
