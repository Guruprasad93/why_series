import "dotenv/config";

import { db } from "../src/lib/prisma";
import { removeObject } from "../src/lib/storage";

/**
 * Deletes receipts and their stored files.
 *
 *   npm run receipt:delete -- <receiptId> [...]
 *   npm run receipt:delete -- --failed        # every receipt stuck in FAILED
 *
 * For clearing out development and test receipts. It prints what it is about
 * to remove and removes the storage objects as well as the rows, so nothing is
 * orphaned in the bucket.
 */
async function main() {
  const args = process.argv.slice(2);
  if (args.length === 0) {
    console.log("usage: npm run receipt:delete -- <receiptId> [...] | --failed");
    process.exit(1);
  }

  const prisma = db();
  const where = args.includes("--failed")
    ? { status: "FAILED" as const }
    : { id: { in: args.filter((arg) => !arg.startsWith("--")) } };

  const receipts = await prisma.receipt.findMany({
    where,
    include: { files: true, _count: { select: { extractionRuns: true } } },
  });

  if (receipts.length === 0) {
    console.log("Nothing matched.");
    await prisma.$disconnect();
    return;
  }

  for (const receipt of receipts) {
    console.log(
      `${receipt.id}  ${receipt.status}  ${receipt.files.length} file(s), ${receipt._count.extractionRuns} run(s)  uploaded ${receipt.uploadedAt.toISOString()}`,
    );
  }

  for (const receipt of receipts) {
    for (const file of receipt.files) {
      try {
        await removeObject(file.storageKey);
      } catch (error) {
        console.warn(
          `  could not remove ${file.storageKey}: ${error instanceof Error ? error.message : error}`,
        );
      }
    }
  }

  // Cascades to files and extraction runs.
  const deleted = await prisma.receipt.deleteMany({
    where: { id: { in: receipts.map((receipt) => receipt.id) } },
  });
  console.log(`Deleted ${deleted.count} receipt(s) and their stored files.`);
  await prisma.$disconnect();
}

main().catch(async (error) => {
  console.error(error);
  await db().$disconnect().catch(() => undefined);
  process.exit(1);
});
