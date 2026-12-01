import { Prisma } from "@/generated/prisma/client";
import { db } from "@/lib/prisma";
import type { ProcessingStatus } from "@/generated/prisma/enums";

/**
 * Extraction-run repository.
 *
 * A run row is created when an attempt starts and written once when it
 * finishes. After that it is never modified and never deleted: reprocessing a
 * receipt adds a new row rather than replacing the old one, which is what makes
 * the table usable as an evaluation set later (spec §11).
 */

export async function createExtractionRun(params: {
  receiptId: string;
  providerName: string;
  modelName: string;
  promptVersion: string;
}) {
  return db().extractionRun.create({
    data: { ...params, status: "RUNNING" },
    select: { id: true },
  });
}

export async function completeExtractionRun(
  runId: string,
  result: {
    rawOutput: unknown;
    parsedOutput: unknown;
    inputTokens: number | null;
    outputTokens: number | null;
    latencyMs: number;
  },
): Promise<void> {
  await db().extractionRun.update({
    where: { id: runId },
    data: {
      status: "SUCCEEDED",
      rawOutput: toJson(result.rawOutput),
      parsedOutput: toJson(result.parsedOutput),
      inputTokens: result.inputTokens,
      outputTokens: result.outputTokens,
      latencyMs: result.latencyMs,
      finishedAt: new Date(),
    },
  });
}

export async function failExtractionRun(
  runId: string,
  result: { rawOutput: unknown; errorDetails: string; latencyMs: number },
): Promise<void> {
  await db().extractionRun.update({
    where: { id: runId },
    data: {
      status: "FAILED",
      rawOutput: toJson(result.rawOutput),
      errorDetails: result.errorDetails,
      latencyMs: result.latencyMs,
      finishedAt: new Date(),
    },
  });
}

/**
 * Claims a receipt for processing.
 *
 * The status change is the lock: it only succeeds from a state that is not
 * already processing, so two concurrent requests cannot both start extracting
 * the same receipt.
 */
export async function claimReceiptForProcessing(
  userId: string,
  receiptId: string,
): Promise<boolean> {
  const claimable: ProcessingStatus[] = ["UPLOADED", "FAILED", "AWAITING_REVIEW", "APPROVED"];
  const result = await db().receipt.updateMany({
    where: { id: receiptId, userId, status: { in: claimable } },
    data: { status: "PROCESSING", failureReason: null },
  });
  return result.count === 1;
}

export async function latestExtractionRun(userId: string, receiptId: string) {
  return db().extractionRun.findFirst({
    where: { receiptId, receipt: { userId } },
    orderBy: { startedAt: "desc" },
  });
}

export async function listExtractionRuns(userId: string, receiptId: string) {
  return db().extractionRun.findMany({
    where: { receiptId, receipt: { userId } },
    orderBy: { startedAt: "desc" },
    select: {
      id: true,
      providerName: true,
      modelName: true,
      promptVersion: true,
      status: true,
      errorDetails: true,
      inputTokens: true,
      outputTokens: true,
      latencyMs: true,
      startedAt: true,
      finishedAt: true,
    },
  });
}

/**
 * Prepares a value for a nullable Json column.
 *
 * Prisma distinguishes a JSON `null` from a SQL NULL, so absence has to be
 * expressed as `Prisma.DbNull` rather than `null`.
 */
function toJson(value: unknown) {
  if (value === undefined || value === null) return Prisma.DbNull;
  // Drops anything non-serialisable (functions, cycles) rather than throwing
  // mid-transaction and losing the run record entirely.
  try {
    const serialized = JSON.parse(JSON.stringify(value)) as Prisma.InputJsonValue | null;
    return serialized === null ? Prisma.DbNull : serialized;
  } catch {
    return { unserializable: String(value) } satisfies Prisma.InputJsonValue;
  }
}
