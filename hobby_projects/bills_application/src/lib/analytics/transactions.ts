import { Prisma } from "@/generated/prisma/client";

import type { ResolvedRange } from "@/lib/analytics/params";
import type { TransactionFilter } from "@/lib/analytics/params";
import { int, num, transactionScope } from "@/lib/analytics/sql";
import { readOnlyDb } from "@/lib/prisma";

/**
 * Purchase-history search (spec §13).
 *
 * Filters compose: all of them narrow, none of them widen. The search term
 * matches the printed vendor name, the canonical vendor name, or any line-item
 * description on the receipt — so looking for "avocado" finds the shop you
 * bought it at, which is usually what someone means.
 */

export type TransactionRow = {
  id: string;
  receiptId: string;
  vendorId: string | null;
  vendorName: string;
  vendorNameRaw: string | null;
  kind: "GROCERY" | "RESTAURANT";
  direction: "PURCHASE" | "REFUND";
  purchaseDate: Date | null;
  currency: string;
  totalAmount: number;
  itemCount: number;
  /** Matching line descriptions, when the search term hit the items. */
  matchedItems: string[];
};

export type TransactionSearchResult = {
  rows: TransactionRow[];
  total: number;
  page: number;
  perPage: number;
  pageCount: number;
  /** Sum of the matching rows, not just the current page. */
  matchedTotal: number;
};

function filterClauses(filter: TransactionFilter): Prisma.Sql[] {
  const clauses: Prisma.Sql[] = [];
  if (filter.kind) clauses.push(Prisma.sql`t."kind"::text = ${filter.kind}`);
  if (filter.direction) clauses.push(Prisma.sql`t."direction"::text = ${filter.direction}`);
  if (filter.vendorId) clauses.push(Prisma.sql`t."vendorId" = ${filter.vendorId}`);
  if (filter.minAmount !== undefined) {
    clauses.push(Prisma.sql`COALESCE(t."totalAmount", 0) >= ${filter.minAmount}`);
  }
  if (filter.maxAmount !== undefined) {
    clauses.push(Prisma.sql`COALESCE(t."totalAmount", 0) <= ${filter.maxAmount}`);
  }
  if (filter.categoryId) {
    clauses.push(Prisma.sql`EXISTS (
      SELECT 1 FROM "LineItem" li
      WHERE li."transactionId" = t."id" AND li."categoryId" = ${filter.categoryId})`);
  }
  if (filter.search) {
    // ILIKE with a bound parameter: the wildcards are ours, the term is data.
    const term = `%${escapeLike(filter.search)}%`;
    clauses.push(Prisma.sql`(
      t."vendorNameRaw" ILIKE ${term}
      OR v."canonicalName" ILIKE ${term}
      OR EXISTS (
        SELECT 1 FROM "LineItem" li
        WHERE li."transactionId" = t."id" AND li."originalDescription" ILIKE ${term}))`);
  }
  return clauses;
}

/** `%`, `_` and `\` are wildcards in LIKE; a user searching for them means them literally. */
function escapeLike(term: string): string {
  return term.replace(/[\\%_]/g, (char) => `\\${char}`);
}

function orderBy(sort: TransactionFilter["sort"]): Prisma.Sql {
  switch (sort) {
    case "date_asc":
      return Prisma.sql`t."purchaseDate" ASC NULLS LAST, t."createdAt" ASC`;
    case "amount_desc":
      return Prisma.sql`COALESCE(t."totalAmount", 0) DESC, t."purchaseDate" DESC`;
    case "amount_asc":
      return Prisma.sql`COALESCE(t."totalAmount", 0) ASC, t."purchaseDate" DESC`;
    case "date_desc":
    default:
      return Prisma.sql`t."purchaseDate" DESC NULLS LAST, t."createdAt" DESC`;
  }
}

export async function searchTransactions(
  userId: string,
  range: ResolvedRange,
  filter: TransactionFilter,
): Promise<TransactionSearchResult> {
  const where = Prisma.join(
    [transactionScope(userId, range), ...filterClauses(filter)],
    " AND ",
  );
  const offset = (filter.page - 1) * filter.perPage;
  const term = filter.search ? `%${escapeLike(filter.search)}%` : null;

  const [counts] = await readOnlyDb().$queryRaw<Array<Record<string, unknown>>>(Prisma.sql`
    SELECT
      COUNT(*) AS total,
      COALESCE(SUM(
        (CASE WHEN t."direction" = 'REFUND' THEN -1 ELSE 1 END) * COALESCE(t."totalAmount", 0)
      ), 0) AS matched_total
    FROM "Transaction" t
    LEFT JOIN "Vendor" v ON v."id" = t."vendorId"
    WHERE ${where}`);

  const rows = await readOnlyDb().$queryRaw<Array<Record<string, unknown>>>(Prisma.sql`
    SELECT
      t."id"            AS id,
      t."receiptId"     AS receipt_id,
      t."vendorId"      AS vendor_id,
      COALESCE(v."canonicalName", t."vendorNameRaw", 'Unknown vendor') AS vendor_name,
      t."vendorNameRaw" AS vendor_name_raw,
      t."kind"::text    AS kind,
      t."direction"::text AS direction,
      t."purchaseDate"  AS purchase_date,
      t."currency"      AS currency,
      COALESCE(t."totalAmount", 0) AS total_amount,
      (SELECT COUNT(*) FROM "LineItem" li WHERE li."transactionId" = t."id") AS item_count,
      CASE WHEN ${term}::text IS NULL THEN ARRAY[]::text[] ELSE (
        SELECT COALESCE(ARRAY_AGG(li."originalDescription" ORDER BY li."lineIndex"), ARRAY[]::text[])
        FROM "LineItem" li
        WHERE li."transactionId" = t."id" AND li."originalDescription" ILIKE ${term}
      ) END AS matched_items
    FROM "Transaction" t
    LEFT JOIN "Vendor" v ON v."id" = t."vendorId"
    WHERE ${where}
    ORDER BY ${orderBy(filter.sort)}
    LIMIT ${filter.perPage} OFFSET ${offset}`);

  const total = int(counts?.total);
  return {
    rows: rows.map((row) => ({
      id: row.id as string,
      receiptId: row.receipt_id as string,
      vendorId: (row.vendor_id as string | null) ?? null,
      vendorName: row.vendor_name as string,
      vendorNameRaw: (row.vendor_name_raw as string | null) ?? null,
      kind: row.kind as "GROCERY" | "RESTAURANT",
      direction: row.direction as "PURCHASE" | "REFUND",
      purchaseDate: (row.purchase_date as Date | null) ?? null,
      currency: (row.currency as string) ?? "USD",
      totalAmount: num(row.total_amount),
      itemCount: int(row.item_count),
      matchedItems: ((row.matched_items as string[] | null) ?? []).slice(0, 3),
    })),
    total,
    page: filter.page,
    perPage: filter.perPage,
    pageCount: Math.max(1, Math.ceil(total / filter.perPage)),
    matchedTotal: num(counts?.matched_total),
  };
}

/**
 * One transaction with everything needed to show it, ownership-checked.
 *
 * Returns null rather than throwing for another user's id, so the caller can
 * render a 404 that is indistinguishable from a nonexistent id (spec §17).
 */
export async function getTransactionDetail(userId: string, transactionId: string) {
  return readOnlyDb().transaction.findFirst({
    where: { id: transactionId, userId },
    include: {
      vendor: { select: { id: true, canonicalName: true } },
      vendorLocation: { select: { storeName: true, address: true } },
      receipt: {
        select: {
          id: true,
          status: true,
          approvedAt: true,
          files: { select: { pageIndex: true, mimeType: true }, orderBy: { pageIndex: "asc" } },
        },
      },
      lineItems: {
        orderBy: { lineIndex: "asc" },
        include: {
          canonicalItem: { select: { id: true, canonicalName: true, brand: true } },
          category: { select: { id: true, name: true } },
        },
      },
    },
  });
}

/** The user's vendors, for the history filter's dropdown. */
export async function vendorOptions(
  userId: string,
): Promise<Array<{ id: string; name: string }>> {
  const vendors = await readOnlyDb().vendor.findMany({
    where: { userId },
    select: { id: true, canonicalName: true },
    orderBy: { canonicalName: "asc" },
  });
  return vendors.map((vendor) => ({ id: vendor.id, name: vendor.canonicalName }));
}

/** Categories that actually appear on this user's line items. */
export async function categoryOptions(
  userId: string,
): Promise<Array<{ id: string; name: string }>> {
  const rows = await readOnlyDb().$queryRaw<Array<{ id: string; name: string }>>(Prisma.sql`
    SELECT DISTINCT c."id" AS id, c."name" AS name
    FROM "LineItem" l
    JOIN "Transaction" t ON t."id" = l."transactionId"
    JOIN "Category" c ON c."id" = l."categoryId"
    WHERE t."userId" = ${userId}
    ORDER BY c."name" ASC`);
  return rows;
}

/**
 * Earlier approved purchases a refund can be attached to (spec §12).
 *
 * Scoped to this user, purchases only, and excluding the receipt being
 * reviewed. Not filtered by vendor: a refund is often rung up at a different
 * branch, and over-filtering would hide the very purchase the user is looking
 * for. Linking stays optional either way — a refund already subtracts from net
 * spending without one.
 */
export async function refundCandidates(
  userId: string,
  excludeReceiptId: string,
  limit = 50,
): Promise<Array<{ id: string; label: string }>> {
  const rows = await readOnlyDb().transaction.findMany({
    where: { userId, direction: "PURCHASE", receiptId: { not: excludeReceiptId } },
    orderBy: [{ purchaseDate: "desc" }, { createdAt: "desc" }],
    take: limit,
    select: {
      id: true,
      purchaseDate: true,
      totalAmount: true,
      currency: true,
      vendorNameRaw: true,
      vendor: { select: { canonicalName: true } },
    },
  });

  return rows.map((row) => {
    const date = row.purchaseDate ? row.purchaseDate.toISOString().slice(0, 10) : "undated";
    const vendor = row.vendor?.canonicalName ?? row.vendorNameRaw ?? "Unknown vendor";
    const total =
      row.totalAmount === null
        ? "—"
        : new Intl.NumberFormat("en-US", {
            style: "currency",
            currency: row.currency || "USD",
          }).format(Number(row.totalAmount));
    return { id: row.id, label: `${date} · ${vendor} · ${total}` };
  });
}
