import { db } from "@/lib/prisma";
import { AUTO_MAP_SIMILARITY_THRESHOLD, similarity, vendorKey } from "@/lib/normalize/keys";
import type { Prisma } from "@/generated/prisma/client";

/**
 * Vendor normalization (spec §8.1).
 *
 * Resolution order, strictest first:
 *   1. An existing alias with the same match key — a decision already made,
 *      reused silently. This is what makes the second receipt from a shop
 *      map itself.
 *   2. A canonical vendor whose name has the same match key.
 *   3. A close-but-not-identical canonical vendor → returned as a *suggestion*
 *      for the user to confirm. Never merged automatically, because merging two
 *      shops that merely look alike corrupts every per-vendor figure after it.
 *
 * Nothing here deletes or rewrites the raw printed name: it is stored on the
 * transaction and as the alias.
 */

export type VendorMatch =
  | { kind: "alias"; vendorId: string; canonicalName: string }
  | { kind: "exact"; vendorId: string; canonicalName: string }
  | { kind: "suggestion"; vendorId: string; canonicalName: string; confidence: number }
  | { kind: "none" };

export async function matchVendor(userId: string, rawName: string): Promise<VendorMatch> {
  const key = vendorKey(rawName);
  if (!key) return { kind: "none" };

  const alias = await db().vendorAlias.findUnique({
    where: { userId_normalizedKey: { userId, normalizedKey: key } },
    include: { vendor: { select: { id: true, canonicalName: true } } },
  });
  if (alias) {
    return { kind: "alias", vendorId: alias.vendor.id, canonicalName: alias.vendor.canonicalName };
  }

  const vendors = await db().vendor.findMany({
    where: { userId },
    select: { id: true, canonicalName: true },
  });

  for (const vendor of vendors) {
    if (vendorKey(vendor.canonicalName) === key) {
      return { kind: "exact", vendorId: vendor.id, canonicalName: vendor.canonicalName };
    }
  }

  let best: { vendorId: string; canonicalName: string; confidence: number } | null = null;
  for (const vendor of vendors) {
    const confidence = similarity(key, vendorKey(vendor.canonicalName));
    if (confidence >= 0.8 && (!best || confidence > best.confidence)) {
      best = { vendorId: vendor.id, canonicalName: vendor.canonicalName, confidence };
    }
  }

  return best ? { kind: "suggestion", ...best } : { kind: "none" };
}

/**
 * Resolves the vendor to store on a transaction, creating it if needed, and
 * recording the printed name as an alias so later receipts reuse the decision.
 *
 * `vendorId` is what the user confirmed on the review screen; when it is
 * absent a canonical vendor is created from the printed name. An automatic
 * match is only taken when the keys agree exactly or similarity clears the
 * auto-map threshold — otherwise a new vendor is created rather than guessing.
 */
export async function resolveVendorForApproval(
  tx: Prisma.TransactionClient,
  params: {
    userId: string;
    rawName: string | null;
    /** Chosen by the user during review, if any. */
    vendorId?: string | null;
    /** Name the user typed, if they renamed the canonical vendor. */
    canonicalName?: string | null;
  },
): Promise<{ vendorId: string | null; createdVendor: boolean }> {
  const { userId, rawName } = params;

  if (params.vendorId) {
    const existing = await tx.vendor.findFirst({
      where: { id: params.vendorId, userId },
      select: { id: true },
    });
    if (existing) {
      if (rawName) await upsertVendorAlias(tx, userId, existing.id, rawName, "USER");
      return { vendorId: existing.id, createdVendor: false };
    }
  }

  const name = (params.canonicalName ?? rawName)?.trim();
  if (!name) return { vendorId: null, createdVendor: false };

  const key = vendorKey(rawName ?? name);

  // Reuse an alias decided earlier.
  if (key) {
    const alias = await tx.vendorAlias.findUnique({
      where: { userId_normalizedKey: { userId, normalizedKey: key } },
      select: { vendorId: true },
    });
    if (alias) return { vendorId: alias.vendorId, createdVendor: false };
  }

  // Reuse a canonical vendor whose own name keys identically, or is close
  // enough to be the same shop beyond reasonable doubt.
  const candidates = await tx.vendor.findMany({
    where: { userId },
    select: { id: true, canonicalName: true },
  });
  for (const candidate of candidates) {
    const candidateKey = vendorKey(candidate.canonicalName);
    if (
      candidateKey === key ||
      (key && similarity(key, candidateKey) >= AUTO_MAP_SIMILARITY_THRESHOLD)
    ) {
      if (rawName) await upsertVendorAlias(tx, userId, candidate.id, rawName, "ALIAS_REUSE");
      return { vendorId: candidate.id, createdVendor: false };
    }
  }

  const created = await tx.vendor.create({
    data: { userId, canonicalName: name },
    select: { id: true },
  });
  if (rawName) await upsertVendorAlias(tx, userId, created.id, rawName, "AI");
  return { vendorId: created.id, createdVendor: true };
}

async function upsertVendorAlias(
  tx: Prisma.TransactionClient,
  userId: string,
  vendorId: string,
  originalName: string,
  source: "AI" | "USER" | "ALIAS_REUSE",
): Promise<void> {
  const normalizedKey = vendorKey(originalName);
  if (!normalizedKey) return;
  await tx.vendorAlias.upsert({
    where: { userId_normalizedKey: { userId, normalizedKey } },
    // A correction by the user takes precedence over an earlier automatic
    // mapping; an automatic mapping never overwrites a user's decision.
    update: source === "USER" ? { vendorId, originalName, source } : {},
    create: { userId, vendorId, originalName, normalizedKey, source },
  });
}

/** Resolves or creates a store location for a vendor. */
export async function resolveVendorLocation(
  tx: Prisma.TransactionClient,
  params: { vendorId: string; storeLocation: string | null },
): Promise<string | null> {
  const address = params.storeLocation?.trim();
  if (!address) return null;

  const existing = await tx.vendorLocation.findFirst({
    where: { vendorId: params.vendorId, address },
    select: { id: true },
  });
  if (existing) return existing.id;

  const created = await tx.vendorLocation.create({
    data: { vendorId: params.vendorId, address },
    select: { id: true },
  });
  return created.id;
}
