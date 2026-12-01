import "dotenv/config";

import { afterAll, beforeAll, describe, expect, it } from "vitest";

/**
 * Acceptance scenario 10: error recovery.
 *
 * "A receipt fails AI extraction. The original upload remains available, the
 * failure is recorded, and the user can retry processing."
 *
 * Tested against the data layer rather than by calling a model: the three
 * things the scenario asserts — files kept, failure recorded, retry possible —
 * are all decisions the data layer makes, and driving a real provider failure
 * would spend money for a weaker test.
 *
 * The last test here documents the known gap in TODO.md item 3 rather than
 * pretending it is fixed.
 *
 * Skipped, visibly, without DATABASE_URL.
 */
const hasDatabase = Boolean(process.env.DATABASE_URL);

describe.skipIf(!hasDatabase)("error recovery (acceptance scenario 10)", () => {
  let prisma: ReturnType<Awaited<typeof import("@/lib/prisma")>["db"]> | null = null;
  let receipts: typeof import("@/data/receipts");
  let extraction: typeof import("@/data/extraction");
  let userId: string;

  /**
   * `ReceiptFile.storageKey` is globally unique — two receipts must never point
   * at the same stored object — so each test gets its own keys.
   */
  let keySeq = 0;
  function pages(count: number) {
    const batch = keySeq++;
    return Array.from({ length: count }, (_, pageIndex) => ({
      pageIndex,
      storageKey: `test/error-recovery/${userId}/${batch}-${pageIndex}.jpg`,
      mimeType: "image/jpeg",
      byteSize: 1234 + pageIndex,
      sha256: `${batch}`.padStart(2, "0").repeat(32).slice(0, 64),
      originalFilename: pageIndex === 0 ? "receipt-front.jpg" : "receipt-back.jpg",
    }));
  }

  beforeAll(async () => {
    const { db } = await import("@/lib/prisma");
    prisma = db();
    receipts = await import("@/data/receipts");
    extraction = await import("@/data/extraction");
    const suffix = `${Date.now()}-${Math.random().toString(36).slice(2, 8)}`;
    const user = await prisma.user.create({
      data: { email: `recover-${suffix}@test.local`, name: "R" },
    });
    userId = user.id;
  });

  afterAll(async () => {
    if (!prisma) return;
    if (userId) await prisma.user.deleteMany({ where: { id: userId } });
    await prisma.$disconnect();
  });

  it("keeps both uploaded pages, records the failure, and allows a retry", async () => {
    const uploaded = pages(2);
    const receipt = await receipts.createReceipt(userId, uploaded);
    expect(receipt.files).toHaveLength(2);

    // --- the attempt that fails -------------------------------------------
    expect(await extraction.claimReceiptForProcessing(userId, receipt.id)).toBe(true);
    const firstRun = await extraction.createExtractionRun({
      receiptId: receipt.id,
      providerName: "gemini",
      modelName: "gemini-3.8-flash",
      promptVersion: "test-1",
    });
    await extraction.failExtractionRun(firstRun.id, {
      rawOutput: { error: "simulated provider timeout" },
      errorDetails: "Gemini request failed: 504 upstream timeout",
      latencyMs: 30_000,
    });
    await receipts.setReceiptStatus(userId, receipt.id, "FAILED", "Extraction timed out");

    // The original upload remains available.
    const afterFailure = await receipts.getReceipt(userId, receipt.id);
    expect(afterFailure?.status).toBe("FAILED");
    expect(afterFailure?.files).toHaveLength(2);
    expect(afterFailure?.files.map((file) => file.storageKey)).toEqual(
      uploaded.map((file) => file.storageKey),
    );
    expect(afterFailure?.failureReason).toBe("Extraction timed out");

    // The failure is recorded, with what the provider actually returned.
    const failed = await extraction.latestExtractionRun(userId, receipt.id);
    expect(failed?.status).toBe("FAILED");
    expect(failed?.errorDetails).toContain("504");
    expect(failed?.rawOutput).toMatchObject({ error: "simulated provider timeout" });
    expect(failed?.finishedAt).not.toBeNull();

    // --- the retry ---------------------------------------------------------
    expect(await extraction.claimReceiptForProcessing(userId, receipt.id)).toBe(true);
    const secondRun = await extraction.createExtractionRun({
      receiptId: receipt.id,
      providerName: "anthropic",
      modelName: "claude-opus-5-5",
      promptVersion: "test-2",
    });
    await extraction.completeExtractionRun(secondRun.id, {
      rawOutput: { text: "{}" },
      parsedOutput: { vendorName: "SHOP", lineItems: [] },
      inputTokens: 100,
      outputTokens: 20,
      latencyMs: 4_000,
    });
    await receipts.setReceiptStatus(userId, receipt.id, "AWAITING_REVIEW");

    const afterRetry = await receipts.getReceipt(userId, receipt.id);
    expect(afterRetry?.status).toBe("AWAITING_REVIEW");
    // Files are still untouched after a second pass.
    expect(afterRetry?.files).toHaveLength(2);

    // Extraction history is append-only: the failed run survives the retry,
    // which is what makes it an evaluation dataset (spec §11).
    const runs = await extraction.listExtractionRuns(userId, receipt.id);
    expect(runs).toHaveLength(2);
    expect(runs.map((run) => run.status).sort()).toEqual(["FAILED", "SUCCEEDED"]);
    // Each run remembers which provider, model and prompt produced it.
    expect(runs.map((run) => run.modelName).sort()).toEqual([
      "claude-opus-5-5",
      "gemini-3.8-flash",
    ]);
    expect(runs.map((run) => run.promptVersion).sort()).toEqual(["test-1", "test-2"]);
  });

  it("refuses a second concurrent claim, so two requests cannot both extract", async () => {
    const receipt = await receipts.createReceipt(userId, pages(1));
    expect(await extraction.claimReceiptForProcessing(userId, receipt.id)).toBe(true);
    // Already PROCESSING: the status change is the lock.
    expect(await extraction.claimReceiptForProcessing(userId, receipt.id)).toBe(false);
  });

  it("cannot be retried by another user", async () => {
    const receipt = await receipts.createReceipt(userId, pages(1));
    expect(await extraction.claimReceiptForProcessing("not-this-user", receipt.id)).toBe(false);
    expect(await receipts.setReceiptStatus("not-this-user", receipt.id, "FAILED")).toBe(false);
  });

  it("documents the known gap: an abandoned run leaves the receipt unretryable", async () => {
    const receipt = await receipts.createReceipt(userId, pages(1));
    await extraction.claimReceiptForProcessing(userId, receipt.id);
    await extraction.createExtractionRun({
      receiptId: receipt.id,
      providerName: "gemini",
      modelName: "gemini-3.8-flash",
      promptVersion: "test-1",
    });

    // The process dies here — nothing writes the failure row. The claim is
    // never released, so retry is refused indefinitely. Scenario 10 holds for
    // a failure the pipeline *observes*; it does not hold for one that kills
    // the process. The fix is to treat the claim as a lease (TODO.md item 3).
    expect(await extraction.claimReceiptForProcessing(userId, receipt.id)).toBe(false);
    const stuck = await receipts.getReceipt(userId, receipt.id);
    expect(stuck?.status).toBe("PROCESSING");
    expect(stuck?.files).toHaveLength(1); // the upload is still safe, at least
  });
});
