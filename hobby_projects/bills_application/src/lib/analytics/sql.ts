import { Prisma } from "@/generated/prisma/client";

import type { Granularity, ResolvedRange } from "@/lib/analytics/params";

/**
 * Shared SQL fragments for the analytics layer.
 *
 * Every fragment here is a `Prisma.sql` template, so values are bound as query
 * parameters and never interpolated into the statement text. Identifiers and
 * keywords (the granularity, the sort direction) are chosen from closed sets in
 * TypeScript, never taken from a string the caller supplied.
 */

/**
 * Spend is signed: a refund is money coming back, so it subtracts.
 *
 * Applied to both transaction totals and line-item prices, so a refunded
 * receipt cancels out of every figure instead of double-counting as spending.
 */
export const SIGNED_TOTAL = Prisma.sql`
  (CASE WHEN t."direction" = 'REFUND' THEN -1 ELSE 1 END) * COALESCE(t."totalAmount", 0)`;

export const SIGNED_LINE_TOTAL = Prisma.sql`
  (CASE WHEN t."direction" = 'REFUND' THEN -1 ELSE 1 END) * l."totalPrice"`;

/**
 * Ownership plus the date window, for any query with `Transaction t` in scope.
 *
 * `userId` is not optional and not defaulted: a caller that forgets it gets a
 * type error, not another user's data (spec §17).
 */
export function transactionScope(userId: string, range: ResolvedRange): Prisma.Sql {
  const clauses: Prisma.Sql[] = [Prisma.sql`t."userId" = ${userId}`];
  if (range.from) clauses.push(Prisma.sql`t."purchaseDate" >= ${range.from}::date`);
  if (range.to) clauses.push(Prisma.sql`t."purchaseDate" <= ${range.to}::date`);
  return Prisma.join(clauses, " AND ");
}

/** `date_trunc` unit for a granularity — mapped, never concatenated. */
export function truncUnit(granularity: Granularity): Prisma.Sql {
  switch (granularity) {
    case "day":
      return Prisma.sql`'day'`;
    case "week":
      return Prisma.sql`'week'`;
    case "month":
      return Prisma.sql`'month'`;
  }
}

/** Decimal columns come back as strings or Decimals; this is the one coercion. */
export function num(value: unknown): number {
  if (value === null || value === undefined) return 0;
  if (typeof value === "number") return value;
  const parsed = Number(value);
  return Number.isFinite(parsed) ? parsed : 0;
}

/** Same, but preserving "there was no value" as null rather than flattening to 0. */
export function numOrNull(value: unknown): number | null {
  if (value === null || value === undefined) return null;
  if (typeof value === "number") return Number.isFinite(value) ? value : null;
  const parsed = Number(value);
  return Number.isFinite(parsed) ? parsed : null;
}

export function int(value: unknown): number {
  if (typeof value === "bigint") return Number(value);
  return Math.round(num(value));
}
