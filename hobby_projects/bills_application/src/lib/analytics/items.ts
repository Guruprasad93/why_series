import { Prisma } from "@/generated/prisma/client";
import type { CanonicalUnit } from "@/generated/prisma/enums";

import type { ResolvedRange } from "@/lib/analytics/params";
import { int, num, numOrNull, SIGNED_LINE_TOTAL, transactionScope } from "@/lib/analytics/sql";
import { readOnlyDb } from "@/lib/prisma";

/**
 * Item-level analytics: what you buy, and what it costs you where (spec §15).
 *
 * The honest constraint running through this file: **only `normalizedUnitPrice`
 * is comparable across vendors.** A line that printed no quantity or an unknown
 * unit has a total but no per-unit price, so it counts toward spending and
 * appears in the purchase list, but it is left out of price trends and vendor
 * comparisons rather than compared on a figure that does not mean the same
 * thing twice. Each query reports how many rows it excluded for that reason, so
 * the UI can say so instead of quietly showing less.
 */

/** Below this, a vendor's price is one data point, not a trend. */
export const MIN_OBSERVATIONS_FOR_COMPARISON = 2;

export const UNIT_LABEL: Record<CanonicalUnit, string> = {
  G: "g",
  ML: "ml",
  EACH: "each",
};

export type ItemListRow = {
  canonicalItemId: string;
  canonicalName: string;
  brand: string | null;
  categoryName: string | null;
  purchaseCount: number;
  totalSpend: number;
  vendorCount: number;
  lastPurchase: Date | null;
  /** Most recent per-unit price, where one is computable. */
  latestUnitPrice: number | null;
  normalizedUnit: CanonicalUnit | null;
  /** True when this item's lines use more than one normalized unit. */
  mixedUnits: boolean;
};

export async function listItems(
  userId: string,
  range: ResolvedRange,
  options: { search?: string; limit?: number } = {},
): Promise<ItemListRow[]> {
  const scope = transactionScope(userId, range);
  const { search, limit = 200 } = options;
  const searchClause = search
    ? Prisma.sql`AND (ci."canonicalName" ILIKE ${`%${search.replace(/[\\%_]/g, (c) => `\\${c}`)}%`}
        OR l."originalDescription" ILIKE ${`%${search.replace(/[\\%_]/g, (c) => `\\${c}`)}%`})`
    : Prisma.empty;

  const rows = await readOnlyDb().$queryRaw<Array<Record<string, unknown>>>(Prisma.sql`
    SELECT
      ci."id"            AS canonical_item_id,
      ci."canonicalName" AS canonical_name,
      ci."brand"         AS brand,
      c."name"           AS category_name,
      COUNT(*)                                       AS purchase_count,
      COALESCE(SUM(${SIGNED_LINE_TOTAL}), 0)         AS total_spend,
      COUNT(DISTINCT COALESCE(t."vendorId", t."vendorNameRaw")) AS vendor_count,
      MAX(t."purchaseDate")                          AS last_purchase,
      COUNT(DISTINCT l."normalizedUnit")             AS unit_variants,
      (ARRAY_AGG(l."normalizedUnit"::text ORDER BY t."purchaseDate" DESC NULLS LAST)
        FILTER (WHERE l."normalizedUnit" IS NOT NULL))[1] AS normalized_unit,
      (ARRAY_AGG(l."normalizedUnitPrice" ORDER BY t."purchaseDate" DESC NULLS LAST)
        FILTER (WHERE l."normalizedUnitPrice" IS NOT NULL))[1] AS latest_unit_price
    FROM "LineItem" l
    JOIN "Transaction" t ON t."id" = l."transactionId"
    JOIN "CanonicalItem" ci ON ci."id" = l."canonicalItemId"
    LEFT JOIN "Category" c ON c."id" = COALESCE(l."categoryId", ci."categoryId")
    WHERE ${scope} ${searchClause}
    GROUP BY ci."id", ci."canonicalName", ci."brand", c."name"
    ORDER BY total_spend DESC
    LIMIT ${limit}`);

  return rows.map((row) => ({
    canonicalItemId: row.canonical_item_id as string,
    canonicalName: row.canonical_name as string,
    brand: (row.brand as string | null) ?? null,
    categoryName: (row.category_name as string | null) ?? null,
    purchaseCount: int(row.purchase_count),
    totalSpend: num(row.total_spend),
    vendorCount: int(row.vendor_count),
    lastPurchase: (row.last_purchase as Date | null) ?? null,
    latestUnitPrice: numOrNull(row.latest_unit_price),
    normalizedUnit: (row.normalized_unit as CanonicalUnit | null) ?? null,
    mixedUnits: int(row.unit_variants) > 1,
  }));
}

export async function getCanonicalItem(userId: string, canonicalItemId: string) {
  return readOnlyDb().canonicalItem.findFirst({
    where: { id: canonicalItemId, userId },
    include: {
      category: { select: { id: true, name: true } },
      aliases: {
        select: { originalDescription: true, source: true, confidence: true },
        orderBy: { createdAt: "asc" },
      },
    },
  });
}

export type ItemPurchase = {
  lineItemId: string;
  transactionId: string;
  receiptId: string;
  purchaseDate: Date | null;
  vendorId: string | null;
  vendorName: string;
  originalDescription: string;
  quantity: number | null;
  unit: string | null;
  totalPrice: number;
  normalizedQuantity: number | null;
  normalizedUnit: CanonicalUnit | null;
  normalizedUnitPrice: number | null;
  currency: string;
  direction: "PURCHASE" | "REFUND";
};

/** Every time this item was bought, newest first. */
export async function itemPurchases(
  userId: string,
  canonicalItemId: string,
  range: ResolvedRange,
): Promise<ItemPurchase[]> {
  const scope = transactionScope(userId, range);

  const rows = await readOnlyDb().$queryRaw<Array<Record<string, unknown>>>(Prisma.sql`
    SELECT
      l."id"                  AS line_item_id,
      t."id"                  AS transaction_id,
      t."receiptId"           AS receipt_id,
      t."purchaseDate"        AS purchase_date,
      t."vendorId"            AS vendor_id,
      COALESCE(v."canonicalName", t."vendorNameRaw", 'Unknown vendor') AS vendor_name,
      l."originalDescription" AS original_description,
      l."originalQuantity"    AS quantity,
      l."originalUnit"        AS unit,
      l."totalPrice"          AS total_price,
      l."normalizedQuantity"  AS normalized_quantity,
      l."normalizedUnit"::text AS normalized_unit,
      l."normalizedUnitPrice" AS normalized_unit_price,
      t."currency"            AS currency,
      t."direction"::text     AS direction
    FROM "LineItem" l
    JOIN "Transaction" t ON t."id" = l."transactionId"
    LEFT JOIN "Vendor" v ON v."id" = t."vendorId"
    WHERE ${scope} AND l."canonicalItemId" = ${canonicalItemId}
    ORDER BY t."purchaseDate" DESC NULLS LAST, l."lineIndex" ASC`);

  return rows.map((row) => ({
    lineItemId: row.line_item_id as string,
    transactionId: row.transaction_id as string,
    receiptId: row.receipt_id as string,
    purchaseDate: (row.purchase_date as Date | null) ?? null,
    vendorId: (row.vendor_id as string | null) ?? null,
    vendorName: row.vendor_name as string,
    originalDescription: row.original_description as string,
    quantity: numOrNull(row.quantity),
    unit: (row.unit as string | null) ?? null,
    totalPrice: num(row.total_price),
    normalizedQuantity: numOrNull(row.normalized_quantity),
    normalizedUnit: (row.normalized_unit as CanonicalUnit | null) ?? null,
    normalizedUnitPrice: numOrNull(row.normalized_unit_price),
    currency: (row.currency as string) ?? "USD",
    direction: row.direction as "PURCHASE" | "REFUND",
  }));
}

export type PriceSeries = {
  vendorId: string | null;
  vendorName: string;
  points: Array<{ date: string; unitPrice: number }>;
};

export type ItemPriceHistory = {
  unit: CanonicalUnit | null;
  series: PriceSeries[];
  /** Purchases with no comparable per-unit price, and so not plotted. */
  excludedCount: number;
  /** Set when the item's lines disagree about the unit; no chart is drawn. */
  incomparableUnits: CanonicalUnit[];
};

/**
 * Per-unit price over time, one series per vendor.
 *
 * Refunds are excluded outright rather than sign-flipped: a negative price per
 * gram is not a price, and plotting one would corrupt the axis.
 */
export async function itemPriceHistory(
  userId: string,
  canonicalItemId: string,
  range: ResolvedRange,
): Promise<ItemPriceHistory> {
  const purchases = await itemPurchases(userId, canonicalItemId, range);
  const comparable = purchases.filter(
    (purchase) =>
      purchase.direction === "PURCHASE" &&
      purchase.normalizedUnitPrice !== null &&
      purchase.normalizedUnit !== null &&
      purchase.purchaseDate !== null,
  );

  const units = [...new Set(comparable.map((purchase) => purchase.normalizedUnit!))];
  if (units.length > 1) {
    // Comparing $/g against $/each is meaningless. Say so; draw nothing.
    return {
      unit: null,
      series: [],
      excludedCount: purchases.length - comparable.length,
      incomparableUnits: units,
    };
  }

  const byVendor = new Map<string, PriceSeries>();
  for (const purchase of comparable) {
    const key = purchase.vendorId ?? `raw:${purchase.vendorName}`;
    const series =
      byVendor.get(key) ??
      { vendorId: purchase.vendorId, vendorName: purchase.vendorName, points: [] };
    series.points.push({
      date: purchase.purchaseDate!.toISOString().slice(0, 10),
      unitPrice: purchase.normalizedUnitPrice!,
    });
    byVendor.set(key, series);
  }

  const series = [...byVendor.values()]
    .map((entry) => ({
      ...entry,
      points: entry.points.slice().sort((a, b) => a.date.localeCompare(b.date)),
    }))
    .sort((a, b) => b.points.length - a.points.length || a.vendorName.localeCompare(b.vendorName));

  return {
    unit: units[0] ?? null,
    series,
    excludedCount: purchases.length - comparable.length,
    incomparableUnits: [],
  };
}

export type VendorPrice = {
  vendorId: string | null;
  vendorName: string;
  observations: number;
  averageUnitPrice: number;
  minUnitPrice: number;
  maxUnitPrice: number;
  latestUnitPrice: number;
  latestDate: string;
};

export type ItemVendorComparison =
  | { comparable: true; unit: CanonicalUnit; vendors: VendorPrice[]; cheapest: VendorPrice; dearest: VendorPrice; spreadPercent: number; thin: boolean }
  | { comparable: false; reason: "one-vendor" | "no-unit-price" | "mixed-units"; detail: string };

/**
 * Cross-vendor price comparison for one item (acceptance scenario 7).
 *
 * Refuses rather than guesses. One vendor is not a comparison; a mix of units
 * is not a comparison; and with a single observation per vendor the result is
 * flagged `thin` so the UI can present it as an observation rather than a
 * finding.
 */
export async function itemVendorComparison(
  userId: string,
  canonicalItemId: string,
  range: ResolvedRange,
): Promise<ItemVendorComparison> {
  const history = await itemPriceHistory(userId, canonicalItemId, range);

  if (history.incomparableUnits.length > 1) {
    return {
      comparable: false,
      reason: "mixed-units",
      detail: `This item has been recorded in ${history.incomparableUnits
        .map((unit) => UNIT_LABEL[unit])
        .join(" and ")}, which cannot be compared. Correct the quantity or unit on the receipts to compare them.`,
    };
  }
  if (!history.unit || history.series.length === 0) {
    return {
      comparable: false,
      reason: "no-unit-price",
      detail:
        "No purchase of this item has both a quantity and a recognised unit, so there is no per-unit price to compare. Add the quantity and unit on the review screen.",
    };
  }
  if (history.series.length < 2) {
    return {
      comparable: false,
      reason: "one-vendor",
      detail: `Only bought at ${history.series[0].vendorName}. A comparison needs the same item from at least two vendors.`,
    };
  }

  const vendors: VendorPrice[] = history.series.map((series) => {
    const prices = series.points.map((point) => point.unitPrice);
    const latest = series.points[series.points.length - 1];
    return {
      vendorId: series.vendorId,
      vendorName: series.vendorName,
      observations: prices.length,
      averageUnitPrice: prices.reduce((sum, price) => sum + price, 0) / prices.length,
      minUnitPrice: Math.min(...prices),
      maxUnitPrice: Math.max(...prices),
      latestUnitPrice: latest.unitPrice,
      latestDate: latest.date,
    };
  });

  const ranked = vendors.slice().sort((a, b) => a.averageUnitPrice - b.averageUnitPrice);
  const cheapest = ranked[0];
  const dearest = ranked[ranked.length - 1];

  return {
    comparable: true,
    unit: history.unit,
    vendors: ranked,
    cheapest,
    dearest,
    spreadPercent:
      cheapest.averageUnitPrice > 0
        ? ((dearest.averageUnitPrice - cheapest.averageUnitPrice) / cheapest.averageUnitPrice) * 100
        : 0,
    thin: vendors.some((vendor) => vendor.observations < MIN_OBSERVATIONS_FOR_COMPARISON),
  };
}

/**
 * How much of the dataset is not yet mapped to a product.
 *
 * Item analytics are only as complete as the mappings behind them, so the
 * item screens show this rather than presenting a partial list as the whole
 * picture. The descriptions come back so the UI can show what is waiting.
 */
export async function unmappedItemsSummary(
  userId: string,
  range: ResolvedRange,
): Promise<{
  unmappedLines: number;
  mappedLines: number;
  unmappedSpend: number;
  topDescriptions: Array<{ description: string; count: number; total: number; receiptId: string }>;
}> {
  const scope = transactionScope(userId, range);

  const [counts] = await readOnlyDb().$queryRaw<Array<Record<string, unknown>>>(Prisma.sql`
    SELECT
      COUNT(*) FILTER (WHERE l."canonicalItemId" IS NULL)     AS unmapped_lines,
      COUNT(*) FILTER (WHERE l."canonicalItemId" IS NOT NULL) AS mapped_lines,
      COALESCE(SUM(${SIGNED_LINE_TOTAL}) FILTER (WHERE l."canonicalItemId" IS NULL), 0) AS unmapped_spend
    FROM "LineItem" l
    JOIN "Transaction" t ON t."id" = l."transactionId"
    WHERE ${scope}`);

  const rows = await readOnlyDb().$queryRaw<Array<Record<string, unknown>>>(Prisma.sql`
    SELECT
      l."originalDescription" AS description,
      COUNT(*)                AS count,
      COALESCE(SUM(${SIGNED_LINE_TOTAL}), 0) AS total,
      (ARRAY_AGG(t."receiptId" ORDER BY t."purchaseDate" DESC NULLS LAST))[1] AS receipt_id
    FROM "LineItem" l
    JOIN "Transaction" t ON t."id" = l."transactionId"
    WHERE ${scope} AND l."canonicalItemId" IS NULL
    GROUP BY l."originalDescription"
    ORDER BY count DESC, total DESC
    LIMIT 10`);

  return {
    unmappedLines: int(counts?.unmapped_lines),
    mappedLines: int(counts?.mapped_lines),
    unmappedSpend: num(counts?.unmapped_spend),
    topDescriptions: rows.map((row) => ({
      description: row.description as string,
      count: int(row.count),
      total: num(row.total),
      receiptId: row.receipt_id as string,
    })),
  };
}
