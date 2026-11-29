import { z } from "zod";

import type { Prisma } from "@/generated/prisma/client";
import { fingerprint } from "@/lib/hash";
import { transactionFingerprintInput, vendorKey } from "@/lib/normalize/keys";
import { resolveItemForApproval } from "@/lib/normalize/items";
import { normalizeQuantity, normalizedUnitPrice } from "@/lib/normalize/units";
import { resolveVendorForApproval, resolveVendorLocation } from "@/lib/normalize/vendors";
import { db } from "@/lib/prisma";

/**
 * Approval: the only path by which data enters the analytical dataset.
 *
 * Everything happens in one database transaction (spec §10) — vendor and item
 * normalization, the transaction, its line items, and the correction audit —
 * so a receipt is never half-approved.
 *
 * Re-approving an existing transaction replaces its line items but keeps the
 * transaction row, its id and its history, so approved receipts can be
 * corrected later without orphaning anything that referenced them.
 */

export const lineItemInputSchema = z.object({
  lineIndex: z.number().int().min(0),
  originalDescription: z.string().min(1),
  quantity: z.number().nullable().optional(),
  unit: z.string().nullable().optional(),
  unitPrice: z.number().nullable().optional(),
  totalPrice: z.number(),
  discount: z.number().nullable().optional(),
  categoryId: z.string().nullable().optional(),
  brand: z.string().nullable().optional(),
  variant: z.string().nullable().optional(),
  /** Set when the user picked an existing canonical product. */
  canonicalItemId: z.string().nullable().optional(),
  /** Set when the user is creating a new canonical product from this line. */
  createCanonicalName: z.string().nullable().optional(),
});

export const approvalInputSchema = z.object({
  vendorNameRaw: z.string().nullable().optional(),
  vendorId: z.string().nullable().optional(),
  vendorCanonicalName: z.string().nullable().optional(),
  storeLocation: z.string().nullable().optional(),
  kind: z.enum(["GROCERY", "RESTAURANT"]),
  direction: z.enum(["PURCHASE", "REFUND"]).default("PURCHASE"),
  refundOfTransactionId: z.string().nullable().optional(),
  purchaseDate: z.string().regex(/^\d{4}-\d{2}-\d{2}$/, "must be YYYY-MM-DD"),
  purchaseTime: z.string().nullable().optional(),
  currency: z.string().length(3),
  subtotal: z.number().nullable().optional(),
  tax: z.number().nullable().optional(),
  discount: z.number().nullable().optional(),
  tip: z.number().nullable().optional(),
  totalAmount: z.number(),
  lineItems: z.array(lineItemInputSchema),
  /** The extraction run this was reviewed from, for the audit trail. */
  extractionRunId: z.string().nullable().optional(),
});

export type ApprovalInput = z.infer<typeof approvalInputSchema>;
export type LineItemInput = z.infer<typeof lineItemInputSchema>;

export type ApprovalResult = {
  transactionId: string;
  createdVendor: boolean;
  createdItems: number;
  mappedItems: number;
  unmappedItems: number;
};

export async function approveReceipt(
  userId: string,
  receiptId: string,
  input: ApprovalInput,
  corrections: CorrectionRecord[],
): Promise<ApprovalResult> {
  return db().$transaction(async (tx) => {
    const receipt = await tx.receipt.findFirst({
      where: { id: receiptId, userId },
      select: { id: true },
    });
    if (!receipt) throw new Error("Receipt not found");

    const { vendorId, createdVendor } = await resolveVendorForApproval(tx, {
      userId,
      rawName: input.vendorNameRaw ?? null,
      vendorId: input.vendorId ?? null,
      canonicalName: input.vendorCanonicalName ?? null,
    });

    const vendorLocationId = vendorId
      ? await resolveVendorLocation(tx, {
          vendorId,
          storeLocation: input.storeLocation ?? null,
        })
      : null;

    // A refund may only point at one of this user's own purchases. The schema's
    // foreign key would happily accept another user's transaction id, and the
    // id arrives from the client, so ownership is checked here (spec §17).
    let refundOfTransactionId: string | null = null;
    if (input.direction === "REFUND" && input.refundOfTransactionId) {
      const target = await tx.transaction.findFirst({
        where: { id: input.refundOfTransactionId, userId, direction: "PURCHASE" },
        select: { id: true },
      });
      if (!target) throw new Error("Refunded purchase not found");
      refundOfTransactionId = target.id;
    }

    const transactionFingerprint = fingerprint(
      transactionFingerprintInput({
        vendorKey: input.vendorNameRaw ? vendorKey(input.vendorNameRaw) : null,
        purchaseDate: input.purchaseDate,
        totalAmount: input.totalAmount.toFixed(2),
      }),
    );

    const data = {
      userId,
      receiptId,
      vendorId,
      vendorNameRaw: input.vendorNameRaw ?? null,
      vendorLocationId,
      kind: input.kind,
      direction: input.direction,
      refundOfTransactionId,
      purchaseDate: new Date(`${input.purchaseDate}T00:00:00.000Z`),
      purchaseTime: input.purchaseTime ?? null,
      currency: input.currency.toUpperCase(),
      subtotal: input.subtotal ?? null,
      tax: input.tax ?? null,
      discount: input.discount ?? null,
      tip: input.tip ?? null,
      totalAmount: input.totalAmount,
      fingerprint: transactionFingerprint,
    };

    const transaction = await tx.transaction.upsert({
      where: { receiptId },
      update: data,
      create: data,
      select: { id: true },
    });

    // Re-approval: replace the lines, keep the transaction. The previous
    // values are preserved in the correction records, not in dead rows.
    await tx.lineItem.deleteMany({ where: { transactionId: transaction.id } });

    let createdItems = 0;
    let mappedItems = 0;
    let unmappedItems = 0;

    for (const line of input.lineItems) {
      const resolution = await resolveItemForApproval(tx, {
        userId,
        description: line.originalDescription,
        canonicalItemId: line.canonicalItemId ?? null,
        createCanonicalName: line.createCanonicalName ?? null,
        categoryId: line.categoryId ?? null,
        brand: line.brand ?? null,
      });
      if (resolution.createdItem) createdItems += 1;
      if (resolution.canonicalItemId) mappedItems += 1;
      else unmappedItems += 1;

      const normalized = normalizeQuantity(line.quantity ?? null, line.unit ?? null);
      const perUnit = normalizedUnitPrice(line.totalPrice, normalized);

      await tx.lineItem.create({
        data: {
          transactionId: transaction.id,
          lineIndex: line.lineIndex,
          originalDescription: line.originalDescription,
          canonicalItemId: resolution.canonicalItemId,
          mappingSource: resolution.mappingSource,
          mappingConfidence: resolution.mappingConfidence,
          brand: line.brand ?? null,
          variant: line.variant ?? null,
          originalQuantity: line.quantity ?? null,
          originalUnit: line.unit ?? null,
          normalizedQuantity: normalized?.quantity ?? null,
          normalizedUnit: normalized?.unit ?? null,
          unitPrice: line.unitPrice ?? null,
          totalPrice: line.totalPrice,
          discount: line.discount ?? null,
          normalizedUnitPrice: perUnit,
          categoryId: line.categoryId ?? null,
        },
      });
    }

    if (corrections.length > 0) {
      await tx.userCorrection.createMany({
        data: corrections.map((correction) => ({
          userId,
          receiptId,
          extractionRunId: input.extractionRunId ?? null,
          entityType: correction.entityType,
          entityId: correction.entityId ?? null,
          kind: correction.kind,
          fieldName: correction.fieldName ?? null,
          originalValue: correction.originalValue,
          correctedValue: correction.correctedValue,
        })),
      });
    }

    await tx.receipt.update({
      where: { id: receiptId },
      data: { status: "APPROVED", approvedAt: new Date(), failureReason: null },
    });

    return {
      transactionId: transaction.id,
      createdVendor,
      createdItems,
      mappedItems,
      unmappedItems,
    };
  });
}

export type CorrectionRecord = {
  entityType: "TRANSACTION" | "LINE_ITEM";
  entityId?: string | null;
  kind: "FIELD_EDIT" | "ITEM_ADDED" | "ITEM_DELETED";
  fieldName?: string | null;
  originalValue: string | null;
  correctedValue: string | null;
};

/** Duplicate check run just before approval (spec §12). Warns, never blocks. */
export async function findDuplicateTransactions(
  userId: string,
  params: { receiptId: string; purchaseDate: string; totalAmount: number; vendorNameRaw: string | null },
): Promise<Array<{ transactionId: string; receiptId: string; purchaseDate: Date | null; totalAmount: string }>> {
  const print = fingerprint(
    transactionFingerprintInput({
      vendorKey: params.vendorNameRaw ? vendorKey(params.vendorNameRaw) : null,
      purchaseDate: params.purchaseDate,
      totalAmount: params.totalAmount.toFixed(2),
    }),
  );

  const matches = await db().transaction.findMany({
    where: { userId, fingerprint: print, receiptId: { not: params.receiptId } },
    select: { id: true, receiptId: true, purchaseDate: true, totalAmount: true },
    take: 5,
  });

  return matches.map((match) => ({
    transactionId: match.id,
    receiptId: match.receiptId,
    purchaseDate: match.purchaseDate,
    totalAmount: match.totalAmount?.toString() ?? "0",
  }));
}

/** Saves review edits without approving them (spec §7: save as draft). */
export async function saveDraft(
  userId: string,
  receiptId: string,
  draft: unknown,
): Promise<boolean> {
  const result = await db().receipt.updateMany({
    where: { id: receiptId, userId },
    data: { reviewDraft: draft as Prisma.InputJsonValue, status: "AWAITING_REVIEW" },
  });
  return result.count === 1;
}
