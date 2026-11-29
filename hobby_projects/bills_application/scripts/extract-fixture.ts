import "dotenv/config";

import { readFile, readdir } from "node:fs/promises";
import { basename, extname, join, resolve } from "node:path";

import { addReceiptFiles, createReceipt, getReceipt } from "../src/data/receipts";
import { listExtractionRuns } from "../src/data/extraction";
import { sniffMimeType } from "../src/lib/files";
import { sha256 } from "../src/lib/hash";
import { processReceipt } from "../src/lib/extraction/pipeline";
import { db } from "../src/lib/prisma";
import { buildStorageKey, uploadObject } from "../src/lib/storage";

/**
 * Extraction harness for real receipts.
 *
 * Runs the production pipeline — storage, provider, schema validation,
 * persistence — against files on disk, so extraction quality can be measured
 * without clicking through the UI.
 *
 *   npm run extract -- test-fixtures/receipts/trader-joes.jpg
 *   npm run extract -- test-fixtures/receipts            # every file in the folder
 *   npm run extract -- page1.jpg page2.jpg --one-receipt # pages of ONE receipt
 *
 * This calls the real model and costs real money. It is never part of
 * `npm test`.
 *
 * If a fixture has a sibling `<name>.expected.json`, the fields in it are
 * compared against what was extracted and the differences are reported.
 */

const SUPPORTED = new Set([".jpg", ".jpeg", ".png", ".webp", ".heic", ".heif", ".pdf"]);

type Expected = {
  vendorName?: string | null;
  purchaseDate?: string | null;
  totalAmount?: number | null;
  currency?: string | null;
  lineItemCount?: number;
};

async function collectFiles(inputs: string[]): Promise<string[]> {
  const files: string[] = [];
  for (const input of inputs) {
    const path = resolve(input);
    try {
      const entries = await readdir(path);
      for (const entry of entries.sort()) {
        if (SUPPORTED.has(extname(entry).toLowerCase())) files.push(join(path, entry));
      }
    } catch {
      files.push(path); // not a directory: treat as a single file
    }
  }
  return files;
}

async function loadExpected(filePath: string): Promise<Expected | null> {
  const candidate = filePath.replace(/\.[^.]+$/, "") + ".expected.json";
  try {
    return JSON.parse(await readFile(candidate, "utf8")) as Expected;
  } catch {
    return null;
  }
}

async function extractOne(userId: string, filePaths: string[]): Promise<void> {
  const label = filePaths.map((path) => basename(path)).join(" + ");
  console.log(`\n${"─".repeat(72)}\n${label}`);

  const receipt = await createReceipt(userId);
  const pages = [];

  for (const [index, filePath] of filePaths.entries()) {
    const bytes = new Uint8Array(await readFile(filePath));
    const mimeType = sniffMimeType(bytes);
    if (!mimeType) {
      console.log(`  ✗ ${basename(filePath)} is not a JPEG, PNG, WebP, HEIC or PDF — skipped`);
      return;
    }
    const digest = sha256(bytes);
    const storageKey = buildStorageKey({
      userId,
      receiptId: receipt.id,
      pageIndex: index,
      sha256: digest,
      extension: extname(filePath).slice(1),
    });
    await uploadObject({ key: storageKey, body: bytes, contentType: mimeType, upsert: true });
    pages.push({
      pageIndex: index,
      storageKey,
      mimeType,
      byteSize: bytes.byteLength,
      sha256: digest,
      originalFilename: basename(filePath),
    });
  }

  await addReceiptFiles(userId, receipt.id, pages);
  console.log(`  uploaded ${pages.length} page(s), receipt ${receipt.id}`);

  const started = Date.now();
  const result = await processReceipt(userId, receipt.id);
  const elapsed = ((Date.now() - started) / 1000).toFixed(1);

  const runs = await listExtractionRuns(userId, receipt.id);
  const run = runs[0];

  if (!result.ok) {
    console.log(`  ✗ FAILED after ${elapsed}s: ${result.error}`);
    console.log(`    retryable: ${result.retryable}`);
    if (run) console.log(`    run ${run.id} (${run.providerName}/${run.modelName})`);
    return;
  }

  const stored = await getReceipt(userId, receipt.id);
  const extraction = (runs[0]?.id ? await loadParsed(receipt.id) : null) as
    | (Record<string, unknown> & {
        vendorName: string | null;
        purchaseDate: string | null;
        currency: string | null;
        totalAmount: number | null;
        warnings: string[];
        lineItems: Array<{
          originalDescription: string;
          quantity: number | null;
          unit: string | null;
          unitPrice: number | null;
          totalPrice: number | null;
        }>;
      })
    | null;

  console.log(
    `  ✓ ${stored?.status} in ${elapsed}s  (${run?.providerName}/${run?.modelName}, ` +
      `${run?.inputTokens ?? "?"} in / ${run?.outputTokens ?? "?"} out tokens)`,
  );

  if (!extraction) {
    console.log("    (no parsed output stored)");
    return;
  }

  console.log(`    vendor:   ${extraction.vendorName ?? "—"}`);
  console.log(`    date:     ${extraction.purchaseDate ?? "—"}`);
  console.log(
    `    total:    ${extraction.totalAmount ?? "—"} ${extraction.currency ?? ""}`.trimEnd(),
  );
  console.log(`    items:    ${extraction.lineItems.length}`);

  for (const item of extraction.lineItems.slice(0, 40)) {
    const quantity =
      item.quantity === null ? "" : ` [${item.quantity}${item.unit ? ` ${item.unit}` : ""}]`;
    const unitPrice = item.unitPrice === null ? "" : ` @ ${item.unitPrice}`;
    console.log(
      `      ${(item.totalPrice ?? 0).toFixed(2).padStart(8)}  ${item.originalDescription}${quantity}${unitPrice}`,
    );
  }
  if (extraction.lineItems.length > 40) {
    console.log(`      … ${extraction.lineItems.length - 40} more`);
  }

  for (const warning of extraction.warnings) {
    console.log(`    ⚠ ${warning}`);
  }

  const expected = await loadExpected(filePaths[0]);
  if (expected) {
    console.log("    expected-vs-extracted:");
    const compare = (field: string, want: unknown, got: unknown) => {
      if (want === undefined) return;
      const match = String(want) === String(got);
      console.log(`      ${match ? "✓" : "✗"} ${field}: want ${want}, got ${got}`);
    };
    compare("vendorName", expected.vendorName, extraction.vendorName);
    compare("purchaseDate", expected.purchaseDate, extraction.purchaseDate);
    compare("totalAmount", expected.totalAmount, extraction.totalAmount);
    compare("currency", expected.currency, extraction.currency);
    compare("lineItemCount", expected.lineItemCount, extraction.lineItems.length);
  }
}

async function loadParsed(receiptId: string): Promise<unknown> {
  const run = await db().extractionRun.findFirst({
    where: { receiptId, status: "SUCCEEDED" },
    orderBy: { startedAt: "desc" },
    select: { parsedOutput: true },
  });
  return run?.parsedOutput ?? null;
}

async function main() {
  const args = process.argv.slice(2);
  const oneReceipt = args.includes("--one-receipt");
  const emailFlag = args.indexOf("--user");
  const email = emailFlag >= 0 ? args[emailFlag + 1] : undefined;
  // Guard the `emailFlag < 0` case: `emailFlag + 1` would otherwise be 0 and
  // silently swallow the first positional argument.
  const emailValueIndex = emailFlag >= 0 ? emailFlag + 1 : -1;
  const inputs = args.filter(
    (arg, index) => !arg.startsWith("--") && index !== emailValueIndex,
  );

  if (inputs.length === 0) {
    console.log("usage: npm run extract -- <file|directory> [more files] [--one-receipt] [--user <email>]");
    process.exit(1);
  }

  const user = email
    ? await db().user.findUnique({ where: { email }, select: { id: true, email: true } })
    : await db().user.findFirst({ orderBy: { createdAt: "asc" }, select: { id: true, email: true } });

  if (!user) {
    console.error("No user found. Sign in through the app once first.");
    process.exit(1);
  }
  console.log(`Running as ${user.email}`);

  const files = await collectFiles(inputs);
  if (files.length === 0) {
    console.error("No supported files found (.jpg .jpeg .png .webp .heic .heif .pdf)");
    process.exit(1);
  }

  if (oneReceipt) {
    await extractOne(user.id, files);
  } else {
    for (const file of files) {
      await extractOne(user.id, [file]);
    }
  }

  await db().$disconnect();
}

main().catch(async (error) => {
  console.error(error);
  await db().$disconnect().catch(() => undefined);
  process.exit(1);
});
