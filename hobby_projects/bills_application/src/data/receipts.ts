import { db } from "@/lib/prisma";
import type { ProcessingStatus } from "@/generated/prisma/enums";

/**
 * Receipt repository.
 *
 * Every function in this layer takes the authenticated userId and puts it in
 * the WHERE clause. Route handlers, Server Actions and components never call
 * Prisma directly, so there is exactly one place where ownership can be
 * forgotten — and it is covered by tests (spec §17, acceptance scenario 9).
 */

export type NewReceiptFile = {
  pageIndex: number;
  storageKey: string;
  mimeType: string;
  byteSize: number;
  sha256: string;
  originalFilename?: string | null;
};

export async function createReceipt(userId: string, files: NewReceiptFile[] = []) {
  return db().receipt.create({
    data: {
      userId,
      status: "UPLOADED",
      files: files.length > 0 ? { create: files } : undefined,
    },
    include: { files: { orderBy: { pageIndex: "asc" } } },
  });
}

/** Returns the receipt only if it belongs to this user, else null. */
export async function getReceipt(userId: string, receiptId: string) {
  return db().receipt.findFirst({
    where: { id: receiptId, userId },
    include: {
      files: { orderBy: { pageIndex: "asc" } },
      extractionRuns: { orderBy: { startedAt: "desc" } },
      transaction: { include: { lineItems: { orderBy: { lineIndex: "asc" } } } },
    },
  });
}

export async function listReceipts(
  userId: string,
  options: { status?: ProcessingStatus; take?: number; skip?: number } = {},
) {
  const { status, take = 50, skip = 0 } = options;
  return db().receipt.findMany({
    where: { userId, ...(status ? { status } : {}) },
    orderBy: { uploadedAt: "desc" },
    include: { files: { orderBy: { pageIndex: "asc" } }, transaction: true },
    take,
    skip,
  });
}

export async function countReceiptsByStatus(userId: string): Promise<Record<string, number>> {
  const rows = await db().receipt.groupBy({
    by: ["status"],
    where: { userId },
    _count: { _all: true },
  });
  return Object.fromEntries(rows.map((row) => [row.status, row._count._all]));
}

/**
 * Status transition. Scoped by userId so a guessed receipt id from another
 * account cannot be moved along the pipeline.
 */
export async function setReceiptStatus(
  userId: string,
  receiptId: string,
  status: ProcessingStatus,
  failureReason: string | null = null,
): Promise<boolean> {
  const result = await db().receipt.updateMany({
    where: { id: receiptId, userId },
    data: {
      status,
      failureReason,
      ...(status === "APPROVED" ? { approvedAt: new Date() } : {}),
    },
  });
  return result.count === 1;
}

export async function addReceiptFiles(
  userId: string,
  receiptId: string,
  files: NewReceiptFile[],
): Promise<boolean> {
  const owned = await db().receipt.findFirst({
    where: { id: receiptId, userId },
    select: { id: true },
  });
  if (!owned) return false;
  await db().receiptFile.createMany({
    data: files.map((file) => ({ ...file, receiptId })),
  });
  return true;
}

/** Signed-URL helper input: resolves a page's storage key, ownership-checked. */
export async function getReceiptFileKey(
  userId: string,
  receiptId: string,
  pageIndex: number,
): Promise<string | null> {
  const file = await db().receiptFile.findFirst({
    where: { receiptId, pageIndex, receipt: { userId } },
    select: { storageKey: true },
  });
  return file?.storageKey ?? null;
}
