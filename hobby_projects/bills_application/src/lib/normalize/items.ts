import { db } from "@/lib/prisma";
import { canAutoMap, itemKey, similarity } from "@/lib/normalize/keys";
import type { Prisma } from "@/generated/prisma/client";
import type { CanonicalUnit } from "@/generated/prisma/enums";

/**
 * Item normalization (spec §8.2).
 *
 * Same shape as vendor matching: alias reuse first, then an exact key match,
 * then a suggestion the user confirms. The difference is the guard — two item
 * descriptions that differ only in a size or percentage ("MILK 2%" vs
 * "MILK 1%") are never mapped together automatically, however similar the
 * strings look, because that silently merges two different products and ruins
 * price comparison.
 *
 * `LineItem.originalDescription` is always kept; mapping only adds a pointer.
 */

export type ItemMatch =
  | { kind: "alias"; canonicalItemId: string; canonicalName: string }
  | { kind: "exact"; canonicalItemId: string; canonicalName: string }
  | {
      kind: "suggestion";
      canonicalItemId: string;
      canonicalName: string;
      confidence: number;
    }
  | { kind: "none" };

/** Suggestions below this are not worth showing the user. */
const SUGGESTION_FLOOR = 0.6;

export async function matchItem(userId: string, description: string): Promise<ItemMatch> {
  const key = itemKey(description);
  if (!key) return { kind: "none" };

  const alias = await db().itemAlias.findUnique({
    where: { userId_normalizedKey: { userId, normalizedKey: key } },
    include: { canonicalItem: { select: { id: true, canonicalName: true } } },
  });
  if (alias) {
    return {
      kind: "alias",
      canonicalItemId: alias.canonicalItem.id,
      canonicalName: alias.canonicalItem.canonicalName,
    };
  }

  const items = await db().canonicalItem.findMany({
    where: { userId },
    select: { id: true, canonicalName: true },
  });

  for (const item of items) {
    if (itemKey(item.canonicalName) === key) {
      return { kind: "exact", canonicalItemId: item.id, canonicalName: item.canonicalName };
    }
  }

  let best: { canonicalItemId: string; canonicalName: string; confidence: number } | null = null;
  for (const item of items) {
    const confidence = similarity(description, item.canonicalName);
    if (confidence >= SUGGESTION_FLOOR && (!best || confidence > best.confidence)) {
      best = { canonicalItemId: item.id, canonicalName: item.canonicalName, confidence };
    }
  }
  return best ? { kind: "suggestion", ...best } : { kind: "none" };
}

/** Suggestions for one description, best first — used by the review screen. */
export async function suggestItems(
  userId: string,
  description: string,
  limit = 5,
): Promise<Array<{ canonicalItemId: string; canonicalName: string; confidence: number }>> {
  const items = await db().canonicalItem.findMany({
    where: { userId },
    select: { id: true, canonicalName: true },
  });
  return items
    .map((item) => ({
      canonicalItemId: item.id,
      canonicalName: item.canonicalName,
      confidence: similarity(description, item.canonicalName),
    }))
    .filter((candidate) => candidate.confidence >= SUGGESTION_FLOOR)
    .sort((a, b) => b.confidence - a.confidence)
    .slice(0, limit);
}

export type ItemResolution = {
  canonicalItemId: string | null;
  mappingSource: "AI" | "USER" | "ALIAS_REUSE" | null;
  mappingConfidence: number | null;
  createdItem: boolean;
};

/**
 * Resolves the canonical item for one approved line.
 *
 * - `canonicalItemId` given → the user chose it; recorded as a USER alias.
 * - `createCanonicalName` given → the user is creating a new product.
 * - otherwise an existing alias is reused, and failing that `canAutoMap`
 *   decides whether an existing product may be reused without asking. If not,
 *   the line is left unmapped rather than mapped wrongly: an unmapped line
 *   still appears in spending totals, it just does not join a product's price
 *   history yet.
 */
export async function resolveItemForApproval(
  tx: Prisma.TransactionClient,
  params: {
    userId: string;
    description: string;
    canonicalItemId?: string | null;
    createCanonicalName?: string | null;
    categoryId?: string | null;
    brand?: string | null;
    defaultUnit?: CanonicalUnit | null;
  },
): Promise<ItemResolution> {
  const { userId, description } = params;
  const key = itemKey(description);

  if (params.canonicalItemId) {
    const existing = await tx.canonicalItem.findFirst({
      where: { id: params.canonicalItemId, userId },
      select: { id: true },
    });
    if (existing) {
      await upsertItemAlias(tx, userId, existing.id, description, "USER", 1);
      return {
        canonicalItemId: existing.id,
        mappingSource: "USER",
        mappingConfidence: 1,
        createdItem: false,
      };
    }
  }

  if (params.createCanonicalName?.trim()) {
    const canonicalName = params.createCanonicalName.trim();
    const brand = params.brand?.trim() || null;
    // findFirst + create rather than upsert on the compound unique: Postgres
    // does not treat NULL brands as equal, so the unique index does not apply
    // to unbranded items and an upsert there would not dedupe them.
    const created =
      (await tx.canonicalItem.findFirst({
        where: { userId, canonicalName, brand },
        select: { id: true },
      })) ??
      (await tx.canonicalItem.create({
        data: {
          userId,
          canonicalName,
          brand,
          categoryId: params.categoryId ?? null,
          defaultUnit: params.defaultUnit ?? null,
        },
        select: { id: true },
      }));
    await upsertItemAlias(tx, userId, created.id, description, "USER", 1);
    return {
      canonicalItemId: created.id,
      mappingSource: "USER",
      mappingConfidence: 1,
      createdItem: true,
    };
  }

  if (key) {
    const alias = await tx.itemAlias.findUnique({
      where: { userId_normalizedKey: { userId, normalizedKey: key } },
      select: { canonicalItemId: true, confidence: true },
    });
    if (alias) {
      return {
        canonicalItemId: alias.canonicalItemId,
        mappingSource: "ALIAS_REUSE",
        mappingConfidence: alias.confidence ? Number(alias.confidence) : null,
        createdItem: false,
      };
    }
  }

  const candidates = await tx.canonicalItem.findMany({
    where: { userId },
    select: { id: true, canonicalName: true },
  });
  for (const candidate of candidates) {
    if (canAutoMap(description, candidate.canonicalName)) {
      const confidence = similarity(description, candidate.canonicalName);
      await upsertItemAlias(tx, userId, candidate.id, description, "AI", confidence);
      return {
        canonicalItemId: candidate.id,
        mappingSource: "AI",
        mappingConfidence: confidence,
        createdItem: false,
      };
    }
  }

  // Deliberately unmapped: an unconfirmed guess would be worse than none.
  return {
    canonicalItemId: null,
    mappingSource: null,
    mappingConfidence: null,
    createdItem: false,
  };
}

async function upsertItemAlias(
  tx: Prisma.TransactionClient,
  userId: string,
  canonicalItemId: string,
  originalDescription: string,
  source: "AI" | "USER" | "ALIAS_REUSE",
  confidence: number,
): Promise<void> {
  const normalizedKey = itemKey(originalDescription);
  if (!normalizedKey) return;
  await tx.itemAlias.upsert({
    where: { userId_normalizedKey: { userId, normalizedKey } },
    // A user's mapping wins; an automatic one never overwrites it.
    update: source === "USER" ? { canonicalItemId, originalDescription, source, confidence } : {},
    create: { userId, canonicalItemId, originalDescription, normalizedKey, source, confidence },
  });
}
