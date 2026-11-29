import "dotenv/config";

import { afterAll, beforeAll, describe, expect, it } from "vitest";

/**
 * Data isolation (spec §17, acceptance scenario 9).
 *
 * Asserts that the repository layer never returns or mutates another user's
 * rows. Needs a real database: skipped (not silently passed) when DATABASE_URL
 * is unset, and the skip is visible in the test output.
 */
const hasDatabase = Boolean(process.env.DATABASE_URL);

describe.skipIf(!hasDatabase)("repository user isolation", () => {
  let prisma: ReturnType<Awaited<typeof import("@/lib/prisma")>["db"]> | null = null;
  let repo: typeof import("@/data/receipts");
  let userA: string;
  let userB: string;
  let receiptA: string;

  beforeAll(async () => {
    const { db } = await import("@/lib/prisma");
    prisma = db();
    repo = await import("@/data/receipts");

    const suffix = `${Date.now()}-${Math.random().toString(36).slice(2, 8)}`;
    const a = await prisma.user.create({
      data: { email: `isolation-a-${suffix}@test.local`, name: "User A" },
    });
    const b = await prisma.user.create({
      data: { email: `isolation-b-${suffix}@test.local`, name: "User B" },
    });
    userA = a.id;
    userB = b.id;

    const receipt = await repo.createReceipt(userA, [
      {
        pageIndex: 0,
        storageKey: `${userA}/seed-${suffix}/0-abc.jpg`,
        mimeType: "image/jpeg",
        byteSize: 1024,
        sha256: `sha-${suffix}`,
        originalFilename: "receipt.jpg",
      },
    ]);
    receiptA = receipt.id;
  });

  afterAll(async () => {
    if (!prisma) return;
    // beforeAll may have failed part-way (e.g. the database was unreachable),
    // so clean up only what actually got created.
    const ids = [userA, userB].filter((id): id is string => Boolean(id));
    if (ids.length > 0) {
      await prisma.user.deleteMany({ where: { id: { in: ids } } });
    }
    await prisma.$disconnect();
  });

  it("returns the receipt to its owner", async () => {
    const found = await repo.getReceipt(userA, receiptA);
    expect(found?.id).toBe(receiptA);
    expect(found?.files).toHaveLength(1);
  });

  it("hides it from another user, even with the exact id", async () => {
    expect(await repo.getReceipt(userB, receiptA)).toBeNull();
  });

  it("does not list it for another user", async () => {
    expect(await repo.listReceipts(userB)).toHaveLength(0);
    expect(await repo.listReceipts(userA)).toHaveLength(1);
  });

  it("does not count it for another user", async () => {
    expect(await repo.countReceiptsByStatus(userB)).toEqual({});
    expect(await repo.countReceiptsByStatus(userA)).toEqual({ UPLOADED: 1 });
  });

  it("refuses a status transition requested by another user", async () => {
    expect(await repo.setReceiptStatus(userB, receiptA, "APPROVED")).toBe(false);
    const untouched = await repo.getReceipt(userA, receiptA);
    expect(untouched?.status).toBe("UPLOADED");
    expect(untouched?.approvedAt).toBeNull();
  });

  it("refuses to add pages to another user's receipt", async () => {
    const added = await repo.addReceiptFiles(userB, receiptA, [
      {
        pageIndex: 1,
        storageKey: `${userB}/stolen/1-def.jpg`,
        mimeType: "image/jpeg",
        byteSize: 10,
        sha256: "sha-stolen",
      },
    ]);
    expect(added).toBe(false);
    const after = await repo.getReceipt(userA, receiptA);
    expect(after?.files).toHaveLength(1);
  });

  it("does not resolve another user's storage keys", async () => {
    expect(await repo.getReceiptFileKey(userB, receiptA, 0)).toBeNull();
    expect(await repo.getReceiptFileKey(userA, receiptA, 0)).toContain(userA);
  });
});

describe.skipIf(hasDatabase)("repository user isolation (skipped)", () => {
  it("needs DATABASE_URL to run", () => {
    expect(hasDatabase).toBe(false);
  });
});
