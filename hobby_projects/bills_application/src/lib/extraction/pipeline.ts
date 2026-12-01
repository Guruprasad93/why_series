import {
  claimReceiptForProcessing,
  completeExtractionRun,
  createExtractionRun,
  failExtractionRun,
} from "@/data/extraction";
import { getReceipt, setReceiptFileMimeType, setReceiptStatus } from "@/data/receipts";
import { sniffMimeType } from "@/lib/files";
import { sha256 } from "@/lib/hash";
import { downloadObject } from "@/lib/storage";

import { runExtraction } from "./extract";
import { PROMPT_VERSION } from "./prompt";
import { getExtractionTarget } from "./registry";
import type { ExtractionPage } from "./types";

/**
 * Processes one receipt: claim it, record the attempt, fetch its pages, extract,
 * then persist the outcome.
 *
 * Nothing destructive happens on failure. The uploaded files stay exactly where
 * they are, the failed run keeps the error and whatever the provider returned,
 * and the receipt is parked in FAILED where the user can retry (spec §6.4, §16).
 */

export type ProcessResult =
  | { ok: true; runId: string; status: "AWAITING_REVIEW" }
  | { ok: false; runId: string | null; status: "FAILED" | "PROCESSING"; error: string; retryable: boolean };

export async function processReceipt(userId: string, receiptId: string): Promise<ProcessResult> {
  const receipt = await getReceipt(userId, receiptId);
  if (!receipt) {
    return {
      ok: false,
      runId: null,
      status: "FAILED",
      error: "Receipt not found",
      retryable: false,
    };
  }

  // Resolving the provider before claiming means a missing API key does not
  // leave the receipt stuck in PROCESSING.
  let target;
  try {
    target = getExtractionTarget();
  } catch (error) {
    return {
      ok: false,
      runId: null,
      status: "FAILED",
      error: error instanceof Error ? error.message : String(error),
      retryable: false,
    };
  }

  const claimed = await claimReceiptForProcessing(userId, receiptId);
  if (!claimed) {
    return {
      ok: false,
      runId: null,
      status: "PROCESSING",
      error: "This receipt is already being processed",
      retryable: false,
    };
  }

  const run = await createExtractionRun({
    receiptId,
    providerName: target.provider.name,
    modelName: target.model,
    promptVersion: PROMPT_VERSION,
  });

  try {
    let pages: ExtractionPage[];
    try {
      pages = await Promise.all(
        receipt.files.map(async (file) => {
          const bytes = await downloadObject(file.storageKey);

          // The browser uploaded these bytes directly, so this is the first
          // point at which we can check what they actually are. The declared
          // media type and hash from the upload request are claims until now.
          const actualType = sniffMimeType(bytes);
          if (!actualType) {
            throw new Error(
              `page ${file.pageIndex + 1} (${file.originalFilename ?? "unnamed"}) is not a JPEG, PNG, WebP, HEIC or PDF`,
            );
          }
          if (actualType !== file.mimeType) {
            await setReceiptFileMimeType(userId, receiptId, file.pageIndex, actualType);
          }
          if (sha256(bytes) !== file.sha256) {
            throw new Error(
              `page ${file.pageIndex + 1} does not match the checksum given when it was uploaded`,
            );
          }

          return { pageIndex: file.pageIndex, mimeType: actualType, bytes };
        }),
      );
    } catch (error) {
      const message = `Could not use the uploaded pages: ${
        error instanceof Error ? error.message : String(error)
      }`;
      await failExtractionRun(run.id, { rawOutput: null, errorDetails: message, latencyMs: 0 });
      await setReceiptStatus(userId, receiptId, "FAILED", message);
      return { ok: false, runId: run.id, status: "FAILED", error: message, retryable: false };
    }

    const outcome = await runExtraction(pages, target.provider, target.model);

    if (outcome.status === "succeeded") {
      await completeExtractionRun(run.id, {
        rawOutput: outcome.rawResponse,
        parsedOutput: outcome.extraction,
        inputTokens: outcome.inputTokens,
        outputTokens: outcome.outputTokens,
        latencyMs: outcome.latencyMs,
      });
      await setReceiptStatus(userId, receiptId, "AWAITING_REVIEW", null);
      return { ok: true, runId: run.id, status: "AWAITING_REVIEW" };
    }

    await failExtractionRun(run.id, {
      rawOutput: outcome.rawResponse,
      errorDetails: outcome.error,
      latencyMs: outcome.latencyMs,
    });
    await setReceiptStatus(userId, receiptId, "FAILED", outcome.error);
    return {
      ok: false,
      runId: run.id,
      status: "FAILED",
      error: outcome.error,
      retryable: outcome.retryable,
    };
  } catch (error) {
    // Anything unexpected still has to leave the receipt in a retryable state
    // rather than stuck in PROCESSING for ever.
    const message = error instanceof Error ? error.message : String(error);
    await failExtractionRun(run.id, {
      rawOutput: null,
      errorDetails: `Unexpected failure: ${message}`,
      latencyMs: 0,
    }).catch(() => undefined);
    await setReceiptStatus(userId, receiptId, "FAILED", `Unexpected failure: ${message}`).catch(
      () => undefined,
    );
    return { ok: false, runId: run.id, status: "FAILED", error: message, retryable: true };
  }
}
