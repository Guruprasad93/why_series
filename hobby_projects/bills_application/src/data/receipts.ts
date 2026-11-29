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

/**
 * Receipts whose pages include any of these byte hashes — the duplicate-upload
 * check (spec §12). Returns candidates to warn about, never blocks.
 */
export async function findReceiptsByFileHashes(userId: string, hashes: string[]) {
  if (hashes.length === 0) return [];
  return db().receipt.findMany({
    where: { userId, files: { some: { sha256: { in: hashes } } } },
    select: { id: true, uploadedAt: true, status: true },
    orderBy: { uploadedAt: "desc" },
    take: 5,
  });
}

/**
 * Corrects a page's media type to what its bytes actually are.
 *
 * The browser's declared type is a claim; this records the sniffed truth once
 * the object has been read back from storage.
 */
export async function setReceiptFileMimeType(
  userId: string,
  receiptId: string,
  pageIndex: number,
  mimeType: string,
): Promise<void> {
  await db().receiptFile.updateMany({
    where: { receiptId, pageIndex, receipt: { userId } },
    data: { mimeType },
  });
}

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

/**
 * Receipts that still need something from the user — anything not yet approved.
 *
 * Kept separate from the purchase-history query on purpose: those are the
 * approved transactions that count toward every figure, while these are work in
 * progress. Mixing them would put unreviewed numbers next to reviewed ones.
 */
export async function listPendingReceipts(userId: string, take = 20) {
  const receipts = await db().receipt.findMany({
    where: { userId, status: { not: "APPROVED" } },
    orderBy: { uploadedAt: "desc" },
    select: {
      id: true,
      status: true,
      uploadedAt: true,
      failureReason: true,
      files: { select: { originalFilename: true, pageIndex: true }, orderBy: { pageIndex: "asc" } },
      extractionRuns: {
        select: { status: true, startedAt: true },
        orderBy: { startedAt: "desc" },
        take: 1,
      },
    },
    take,
  });

  // How long a PROCESSING receipt has been held, computed here rather than in
  // the component: reading the clock during render makes a component's output
  // depend on when React happened to call it.
  const now = Date.now();
  return receipts.map((receipt) => {
    const startedAt = receipt.extractionRuns[0]?.startedAt;
    return {
      ...receipt,
      processingMinutes:
        receipt.status === "PROCESSING" && startedAt
          ? Math.round((now - startedAt.getTime()) / 60_000)
          : null,
    };
  });
}
