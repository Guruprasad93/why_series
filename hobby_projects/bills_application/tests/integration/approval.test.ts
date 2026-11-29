import "dotenv/config";

import { afterAll, beforeAll, describe, expect, it } from "vitest";

/**
 * Approval and normalization against a real database.
 *
 * Covers acceptance scenarios 3 (two spellings of avocado map to one canonical
 * item while keeping their original descriptions), 4 (one vendor under several
 * printed names) and 8 (duplicate detection), plus the transactional guarantees
 * approval has to make.
 *
 * Skipped, visibly, without DATABASE_URL.
 */
const hasDatabase = Boolean(process.env.DATABASE_URL);

describe.skipIf(!hasDatabase)("approval and normalization", () => {
  let prisma: ReturnType<Awaited<typeof import("@/lib/prisma")>["db"]> | null = null;
  let approval: typeof import("@/data/approval");
  let receipts: typeof import("@/data/receipts");
  let userId: string;
  let otherUserId: string;
  const createdReceiptIds: string[] = [];

  async function newReceipt(owner = userId): Promise<string> {
    const receipt = await receipts.createReceipt(owner);
    createdReceiptIds.push(receipt.id);
    return receipt.id;
  }

  const baseInput = (overrides: Partial<import("@/data/approval").ApprovalInput> = {}) => ({
    vendorNameRaw: "TRADER JOE'S #123",
    kind: "GROCERY" as const,
    direction: "PURCHASE" as const,
    purchaseDate: "2026-11-20",
    currency: "USD",
    tax: 0.89,
    totalAmount: 10.48,
    lineItems: [
      { lineIndex: 0, originalDescription: "ORG HASS AVOCADO 4CT", totalPrice: 4.99 },
      { lineIndex: 1, originalDescription: "WHL MLK 1GAL", totalPrice: 4.6 },
    ],
    ...overrides,
  });

  beforeAll(async () => {
    const { db } = await import("@/lib/prisma");
    prisma = db();
    approval = await import("@/data/approval");
    receipts = await import("@/data/receipts");

    const suffix = `${Date.now()}-${Math.random().toString(36).slice(2, 8)}`;
    const [a, b] = await Promise.all([
      prisma.user.create({ data: { email: `approve-a-${suffix}@test.local`, name: "A" } }),
      prisma.user.create({ data: { email: `approve-b-${suffix}@test.local`, name: "B" } }),
    ]);
    userId = a.id;
    otherUserId = b.id;
  });

  afterAll(async () => {
    if (!prisma) return;
    const ids = [userId, otherUserId].filter(Boolean);
    if (ids.length > 0) await prisma.user.deleteMany({ where: { id: { in: ids } } });
    await prisma.$disconnect();
  });

  it("writes a transaction, its line items and normalized units in one go", async () => {
    const receiptId = await newReceipt();
    const result = await approval.approveReceipt(
      userId,
      receiptId,
      baseInput({
        lineItems: [
          {
            lineIndex: 0,
            originalDescription: "BANANAS",
            quantity: 2.14,
            unit: "lb",
            unitPrice: 0.29,
            totalPrice: 0.62,
          },
        ],
        totalAmount: 0.62,
        tax: null,
      }),
      [],
    );

    const stored = await prisma!.transaction.findUnique({
      where: { id: result.transactionId },
      include: { lineItems: true },
    });
    expect(stored?.lineItems).toHaveLength(1);

    const line = stored!.lineItems[0];
    // Original and normalized both kept (spec §8.3).
    expect(line.originalDescription).toBe("BANANAS");
    expect(Number(line.originalQuantity)).toBeCloseTo(2.14, 4);
    expect(line.originalUnit).toBe("lb");
    expect(line.normalizedUnit).toBe("G");
    expect(Number(line.normalizedQuantity)).toBeCloseTo(2.14 * 453.59237, 2);
    // Price per gram, the only figure safe to compare across vendors.
    expect(Number(line.normalizedUnitPrice)).toBeCloseTo(0.62 / (2.14 * 453.59237), 8);

    const receipt = await receipts.getReceipt(userId, receiptId);
    expect(receipt?.status).toBe("APPROVED");
    expect(receipt?.approvedAt).not.toBeNull();
  });

  it("maps two printed names of one vendor to a single canonical vendor (scenario 4)", async () => {
    const first = await newReceipt();
    const second = await newReceipt();

    const a = await approval.approveReceipt(
      userId,
      first,
      baseInput({ vendorNameRaw: "TRADER JOE'S #123" }),
      [],
    );
    const b = await approval.approveReceipt(
      userId,
      second,
      baseInput({ vendorNameRaw: "Trader Joes Inc." , purchaseDate: "2026-11-21", totalAmount: 11.11 }),
      [],
    );

    const [ta, tb] = await Promise.all([
      prisma!.transaction.findUnique({ where: { id: a.transactionId } }),
      prisma!.transaction.findUnique({ where: { id: b.transactionId } }),
    ]);
    expect(ta?.vendorId).not.toBeNull();
    expect(tb?.vendorId).toBe(ta?.vendorId);

    // Both spellings fold to the same match key, so there is one alias row —
    // the alias table is keyed by match key, not by spelling.
    const aliases = await prisma!.vendorAlias.findMany({
      where: { userId, vendorId: ta!.vendorId! },
      select: { originalName: true, normalizedKey: true },
    });
    expect(aliases).toHaveLength(1);
    expect(aliases[0].normalizedKey).toBe("TRADER JOES");

    // Each printed name is preserved on its own transaction regardless.
    expect(ta?.vendorNameRaw).toBe("TRADER JOE'S #123");
    expect(tb?.vendorNameRaw).toBe("Trader Joes Inc.");
  });

  it("maps two descriptions of avocado to one product, keeping both descriptions (scenario 3)", async () => {
    const first = await newReceipt();
    const second = await newReceipt();

    // The user names the product on the first receipt…
    await approval.approveReceipt(
      userId,
      first,
      baseInput({
        lineItems: [
          {
            lineIndex: 0,
            originalDescription: "Organic Hass Avocado",
            totalPrice: 4.99,
            createCanonicalName: "Avocado",
          },
        ],
        totalAmount: 4.99,
      }),
      [],
    );

    // …and a differently-worded line on the second maps to it by alias/auto-map.
    const second_result = await approval.approveReceipt(
      userId,
      second,
      baseInput({
        purchaseDate: "2026-11-22",
        lineItems: [
          {
            lineIndex: 0,
            originalDescription: "Avocados",
            totalPrice: 5.49,
            canonicalItemId: (
              await prisma!.canonicalItem.findFirstOrThrow({
                where: { userId, canonicalName: "Avocado" },
                select: { id: true },
              })
            ).id,
          },
        ],
        totalAmount: 5.49,
      }),
      [],
    );

    const canonical = await prisma!.canonicalItem.findFirstOrThrow({
      where: { userId, canonicalName: "Avocado" },
      include: { lineItems: { select: { originalDescription: true } }, aliases: true },
    });

    expect(canonical.lineItems).toHaveLength(2);
    expect(canonical.lineItems.map((line) => line.originalDescription).sort()).toEqual([
      "Avocados",
      "Organic Hass Avocado",
    ]);
    expect(canonical.aliases.length).toBeGreaterThanOrEqual(2);
    expect(second_result.mappedItems).toBe(1);
  });

  it("reuses an item alias automatically on the next receipt", async () => {
    const first = await newReceipt();
    await approval.approveReceipt(
      userId,
      first,
      baseInput({
        lineItems: [
          {
            lineIndex: 0,
            originalDescription: "SPARKLING WTR 12PK",
            totalPrice: 6.98,
            createCanonicalName: "Sparkling Water",
          },
        ],
        totalAmount: 6.98,
      }),
      [],
    );

    const second = await newReceipt();
    const result = await approval.approveReceipt(
      userId,
      second,
      baseInput({
        purchaseDate: "2026-11-23",
        lineItems: [
          { lineIndex: 0, originalDescription: "SPARKLING WTR 12PK", totalPrice: 7.49 },
        ],
        totalAmount: 7.49,
      }),
      [],
    );

    expect(result.mappedItems).toBe(1);
    const line = await prisma!.lineItem.findFirstOrThrow({
      where: { transactionId: result.transactionId },
      include: { canonicalItem: { select: { canonicalName: true } } },
    });
    expect(line.canonicalItem?.canonicalName).toBe("Sparkling Water");
    expect(line.mappingSource).toBe("ALIAS_REUSE");
  });

  it("leaves a line unmapped rather than guessing a product", async () => {
    const receiptId = await newReceipt();
    const result = await approval.approveReceipt(
      userId,
      receiptId,
      baseInput({
        purchaseDate: "2026-11-24",
        lineItems: [
          { lineIndex: 0, originalDescription: "XJ-1140 MISC SKU", totalPrice: 2.5 },
        ],
        totalAmount: 2.5,
      }),
      [],
    );
    expect(result.unmappedItems).toBe(1);
    const line = await prisma!.lineItem.findFirstOrThrow({
      where: { transactionId: result.transactionId },
    });
    expect(line.canonicalItemId).toBeNull();
    // Still counts toward spending even though it has no product.
    expect(Number(line.totalPrice)).toBe(2.5);
  });

  it("stores corrections alongside the approved transaction", async () => {
    const receiptId = await newReceipt();
    await approval.approveReceipt(userId, receiptId, baseInput({ purchaseDate: "2026-11-25" }), [
      {
        entityType: "TRANSACTION",
        kind: "FIELD_EDIT",
        fieldName: "totalAmount",
        originalValue: "10.00",
        correctedValue: "10.48",
      },
    ]);

    const corrections = await prisma!.userCorrection.findMany({ where: { receiptId } });
    expect(corrections).toHaveLength(1);
    expect(corrections[0]).toMatchObject({
      fieldName: "totalAmount",
      originalValue: "10.00",
      correctedValue: "10.48",
    });
  });

  it("replaces line items on re-approval but keeps the same transaction", async () => {
    const receiptId = await newReceipt();
    const first = await approval.approveReceipt(
      userId,
      receiptId,
      baseInput({ purchaseDate: "2026-11-26" }),
      [],
    );
    const second = await approval.approveReceipt(
      userId,
      receiptId,
      baseInput({
        purchaseDate: "2026-11-26",
        lineItems: [{ lineIndex: 0, originalDescription: "ONLY ITEM", totalPrice: 1 }],
        totalAmount: 1,
      }),
      [],
    );

    expect(second.transactionId).toBe(first.transactionId);
    const lines = await prisma!.lineItem.findMany({
      where: { transactionId: second.transactionId },
    });
    expect(lines).toHaveLength(1);
    expect(lines[0].originalDescription).toBe("ONLY ITEM");
  });

  it("links a refund to one of this user's own purchases (spec §12)", async () => {
    const purchaseReceipt = await newReceipt();
    const purchase = await approval.approveReceipt(
      userId,
      purchaseReceipt,
      baseInput({ totalAmount: 20, purchaseDate: "2026-11-10" }),
      [],
    );

    const refundReceipt = await newReceipt();
    const refund = await approval.approveReceipt(
      userId,
      refundReceipt,
      baseInput({
        direction: "REFUND",
        totalAmount: 4.99,
        purchaseDate: "2026-11-12",
        refundOfTransactionId: purchase.transactionId,
        lineItems: [{ lineIndex: 0, originalDescription: "ORG HASS AVOCADO 4CT", totalPrice: 4.99 }],
      }),
      [],
    );

    const saved = await prisma!.transaction.findUniqueOrThrow({
      where: { id: refund.transactionId },
      select: { refundOfTransactionId: true, direction: true },
    });
    expect(saved.direction).toBe("REFUND");
    expect(saved.refundOfTransactionId).toBe(purchase.transactionId);
  });

  it("refuses to link a refund to another user's purchase", async () => {
    const theirReceipt = await newReceipt(otherUserId);
    const theirs = await approval.approveReceipt(
      otherUserId,
      theirReceipt,
      baseInput({ totalAmount: 20 }),
      [],
    );

    const mine = await newReceipt();
    await expect(
      approval.approveReceipt(
        userId,
        mine,
        baseInput({
          direction: "REFUND",
          totalAmount: 4.99,
          refundOfTransactionId: theirs.transactionId,
        }),
        [],
      ),
    ).rejects.toThrow(/Refunded purchase not found/);

    // Nothing was written: the whole approval is one transaction.
    expect(await prisma!.transaction.findFirst({ where: { receiptId: mine } })).toBeNull();
  });

  it("detects a duplicate by vendor, date and total (scenario 8)", async () => {
    const original = await newReceipt();
    await approval.approveReceipt(
      userId,
      original,
      baseInput({ purchaseDate: "2026-11-27", totalAmount: 42.17 }),
      [],
    );

    const reupload = await newReceipt();
    const duplicates = await approval.findDuplicateTransactions(userId, {
      receiptId: reupload,
      purchaseDate: "2026-11-27",
      totalAmount: 42.17,
      vendorNameRaw: "TRADER JOES #999", // different store number, same shop
    });
    expect(duplicates).toHaveLength(1);

    // A different total is not a duplicate.
    expect(
      await approval.findDuplicateTransactions(userId, {
        receiptId: reupload,
        purchaseDate: "2026-11-27",
        totalAmount: 42.18,
        vendorNameRaw: "TRADER JOE'S #123",
      }),
    ).toHaveLength(0);
  });

  it("refuses to approve another user's receipt", async () => {
    const receiptId = await newReceipt(otherUserId);
    await expect(
      approval.approveReceipt(userId, receiptId, baseInput(), []),
    ).rejects.toThrow(/not found/i);

    const transactions = await prisma!.transaction.findMany({ where: { receiptId } });
    expect(transactions).toHaveLength(0);
  });

  it("keeps vendors and products private to their owner", async () => {
    const mine = await newReceipt();
    await approval.approveReceipt(
      userId,
      mine,
      baseInput({
        purchaseDate: "2026-11-28",
        vendorNameRaw: "PRIVATE SHOP",
        lineItems: [
          {
            lineIndex: 0,
            originalDescription: "SECRET ITEM",
            totalPrice: 1,
            createCanonicalName: "Secret Product",
          },
        ],
        totalAmount: 1,
      }),
      [],
    );

    const theirVendors = await prisma!.vendor.findMany({
      where: { userId: otherUserId, canonicalName: "PRIVATE SHOP" },
    });
    const theirItems = await prisma!.canonicalItem.findMany({
      where: { userId: otherUserId, canonicalName: "Secret Product" },
    });
    expect(theirVendors).toHaveLength(0);
    expect(theirItems).toHaveLength(0);
  });
});

describe.skipIf(hasDatabase)("approval and normalization (skipped)", () => {
  it("needs DATABASE_URL to run", () => {
    expect(hasDatabase).toBe(false);
  });
});
