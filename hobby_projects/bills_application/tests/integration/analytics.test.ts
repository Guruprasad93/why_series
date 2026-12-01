import "dotenv/config";

import { afterAll, beforeAll, describe, expect, it } from "vitest";

import { resolveDateRange, transactionFilterSchema } from "@/lib/analytics/params";

/**
 * Analytics against a real database.
 *
 * Covers acceptance scenarios 5 (historical querying — the database-derived
 * figures behind it; the asking itself is the Phase 5 query interface) and 6
 * (the same item compared across vendors on normalized unit prices, with the
 * historical data supporting it), plus the refusals that keep 6 honest: a mix
 * of units, or a single vendor, is not a comparison.
 *
 * The data here is what the one real approved receipt cannot give us: two
 * vendors, several months, a refund, and the same product at different
 * per-gram prices. Built through `approveReceipt`, not raw inserts, so the
 * normalization under test is the production path.
 *
 * Skipped, visibly, without DATABASE_URL.
 */
const hasDatabase = Boolean(process.env.DATABASE_URL);

describe.skipIf(!hasDatabase)("analytics", () => {
  let prisma: ReturnType<Awaited<typeof import("@/lib/prisma")>["db"]> | null = null;
  let approval: typeof import("@/data/approval");
  let receipts: typeof import("@/data/receipts");
  let spending: typeof import("@/lib/analytics/spending");
  let items: typeof import("@/lib/analytics/items");
  let vendors: typeof import("@/lib/analytics/vendors");
  let transactions: typeof import("@/lib/analytics/transactions");

  let userId: string;
  let otherUserId: string;
  /** Canonical item id for the avocados, created by the first approval. */
  let avocadoId: string;
  let trexVendorId: string;

  const all = resolveDateRange({ preset: "all" });

  async function approve(
    input: Partial<import("@/data/approval").ApprovalInput> & {
      purchaseDate: string;
      totalAmount: number;
    },
    owner = userId,
  ) {
    const receipt = await receipts.createReceipt(owner);
    return approval.approveReceipt(
      owner,
      receipt.id,
      {
        kind: "GROCERY",
        direction: "PURCHASE",
        currency: "USD",
        lineItems: [],
        ...input,
      } as import("@/data/approval").ApprovalInput,
      // No extraction behind these, so nothing counts as a correction. The
      // audit trail itself is covered by approval.test.ts.
      [],
    );
  }

  beforeAll(async () => {
    const { db } = await import("@/lib/prisma");
    prisma = db();
    approval = await import("@/data/approval");
    receipts = await import("@/data/receipts");
    spending = await import("@/lib/analytics/spending");
    items = await import("@/lib/analytics/items");
    vendors = await import("@/lib/analytics/vendors");
    transactions = await import("@/lib/analytics/transactions");

    const suffix = `${Date.now()}-${Math.random().toString(36).slice(2, 8)}`;
    const [a, b] = await Promise.all([
      prisma.user.create({ data: { email: `an-a-${suffix}@test.local`, name: "A" } }),
      prisma.user.create({ data: { email: `an-b-${suffix}@test.local`, name: "B" } }),
    ]);
    userId = a.id;
    otherUserId = b.id;

    // --- Vendor 1: avocados at $0.01/g, twice, in two different months -----
    await approve({
      vendorNameRaw: "TRADER JOE'S #123",
      purchaseDate: "2026-09-10",
      totalAmount: 10,
      subtotal: 10,
      lineItems: [
        {
          lineIndex: 0,
          originalDescription: "ORG HASS AVO 4CT",
          quantity: 500,
          unit: "g",
          totalPrice: 5,
          createCanonicalName: "Organic Hass Avocado",
        },
        { lineIndex: 1, originalDescription: "SOURDOUGH LOAF", totalPrice: 5 },
      ],
    });

    await approve({
      vendorNameRaw: "Trader Joes",
      purchaseDate: "2026-10-12",
      totalAmount: 6,
      lineItems: [
        {
          lineIndex: 0,
          originalDescription: "ORG HASS AVO 4CT",
          quantity: 500,
          unit: "g",
          totalPrice: 6,
        },
      ],
    });

    // --- Vendor 2: the same avocados, dearer per gram ----------------------
    await approve({
      vendorNameRaw: "WHOLE FOODS MKT 456",
      purchaseDate: "2026-10-20",
      totalAmount: 11,
      kind: "GROCERY",
      lineItems: [
        {
          lineIndex: 0,
          originalDescription: "ORGANIC HASS AVOCADOS",
          quantity: 1,
          unit: "lb",
          totalPrice: 11,
        },
      ],
    });

    // --- A restaurant receipt, a refund, and one outside the window --------
    await approve({
      vendorNameRaw: "SOME CAFE",
      purchaseDate: "2026-10-25",
      totalAmount: 24,
      kind: "RESTAURANT",
      tip: 4,
      lineItems: [{ lineIndex: 0, originalDescription: "LUNCH SPECIAL", totalPrice: 20 }],
    });

    await approve({
      vendorNameRaw: "TRADER JOE'S #123",
      purchaseDate: "2026-11-02",
      totalAmount: 6,
      direction: "REFUND",
      lineItems: [{ lineIndex: 0, originalDescription: "ORG HASS AVO 4CT", totalPrice: 6 }],
    });

    // Another user's receipt, to prove it never shows up below.
    await approve(
      {
        vendorNameRaw: "NOT YOUR SHOP",
        purchaseDate: "2026-10-15",
        totalAmount: 999,
        lineItems: [{ lineIndex: 0, originalDescription: "NOT YOURS", totalPrice: 999 }],
      },
      otherUserId,
    );

    const avocado = await prisma.canonicalItem.findFirstOrThrow({
      where: { userId, canonicalName: "Organic Hass Avocado" },
    });
    avocadoId = avocado.id;
    const trex = await prisma.vendor.findFirstOrThrow({
      where: { userId, aliases: { some: { normalizedKey: "TRADER JOES" } } },
    });
    trexVendorId = trex.id;
  });

  afterAll(async () => {
    if (!prisma) return;
    const ids = [userId, otherUserId].filter(Boolean);
    if (ids.length > 0) await prisma.user.deleteMany({ where: { id: { in: ids } } });
    await prisma.$disconnect();
  });

  describe("spending (acceptance scenario 5)", () => {
    it("totals spend net of refunds, split by kind", async () => {
      const summary = await spending.spendingSummary(userId, all);
      // 10 + 6 + 11 + 24 purchases − 6 refunded = 45
      expect(summary.totalSpend).toBeCloseTo(45, 2);
      expect(summary.grocerySpend).toBeCloseTo(21, 2);
      expect(summary.restaurantSpend).toBeCloseTo(24, 2);
      expect(summary.refundTotal).toBeCloseTo(6, 2);
      expect(summary.transactionCount).toBe(5);
      expect(summary.tipTotal).toBeCloseTo(4, 2);
      expect(summary.vendorCount).toBe(3);
    });

    it("never counts another user's receipt", async () => {
      const summary = await spending.spendingSummary(userId, all);
      expect(summary.totalSpend).toBeLessThan(999);
      const theirs = await spending.spendingSummary(otherUserId, all);
      expect(theirs.totalSpend).toBeCloseTo(999, 2);
    });

    it("restricts to the requested period", async () => {
      const october = resolveDateRange({ from: "2026-10-01", to: "2026-10-31" });
      const summary = await spending.spendingSummary(userId, october);
      expect(summary.totalSpend).toBeCloseTo(41, 2);
      expect(summary.transactionCount).toBe(3);
    });

    it("buckets a trend by month and keeps empty months as real zeros", async () => {
      const range = resolveDateRange({ from: "2026-08-01", to: "2026-11-30" });
      const trend = await spending.spendingTrend(userId, range, "month");
      expect(trend.points.map((point) => point.period)).toEqual([
        "2026-08-01",
        "2026-09-01",
        "2026-10-01",
        "2026-11-01",
      ]);
      expect(trend.points[0].total).toBe(0);
      expect(trend.points[1].total).toBeCloseTo(10, 2);
      expect(trend.points[2].total).toBeCloseTo(41, 2);
      // November is the refund month, so the bucket is negative.
      expect(trend.points[3].total).toBeCloseTo(-6, 2);
    });

    it("ranks vendors by spend, grouping printed-name variants into one", async () => {
      const byVendor = await spending.spendingByVendor(userId, all);
      const trex = byVendor.find((row) => row.name.includes("TRADER"));
      // $10 + $6 − $6 refunded, across three differently-printed names.
      expect(trex?.total).toBeCloseTo(10, 2);
      expect(trex?.transactionCount).toBe(3);
      expect(byVendor).toHaveLength(3);
    });
  });

  describe("search", () => {
    it("finds a receipt by a line-item description, not just the vendor", async () => {
      const result = await transactions.searchTransactions(
        userId,
        all,
        transactionFilterSchema.parse({ search: "SOURDOUGH" }),
      );
      expect(result.total).toBe(1);
      expect(result.rows[0].matchedItems).toContain("SOURDOUGH LOAF");
    });

    it("reports the total of everything matched, not just the page shown", async () => {
      const result = await transactions.searchTransactions(
        userId,
        all,
        transactionFilterSchema.parse({ perPage: 2 }),
      );
      expect(result.rows).toHaveLength(2);
      expect(result.total).toBe(5);
      expect(result.pageCount).toBe(3);
      expect(result.matchedTotal).toBeCloseTo(45, 2);
    });

    it("filters by kind and by amount together", async () => {
      const result = await transactions.searchTransactions(
        userId,
        all,
        transactionFilterSchema.parse({ kind: "GROCERY", minAmount: 10 }),
      );
      expect(result.total).toBe(2);
    });

    it("returns another user's transaction as not found", async () => {
      const mine = await transactions.searchTransactions(
        userId,
        all,
        transactionFilterSchema.parse({}),
      );
      const detail = await transactions.getTransactionDetail(otherUserId, mine.rows[0].id);
      expect(detail).toBeNull();
    });
  });

  describe("item history (spec §13, §14 — the data scenario 6 presents)", () => {
    it("lists a product with its purchase count and spend across vendors", async () => {
      const list = await items.listItems(userId, all);
      const avocado = list.find((row) => row.canonicalItemId === avocadoId);
      // Four lines, not three: the refund was printed with the same wording as
      // the first purchase, so alias reuse mapped it to this product without
      // being asked — which is the whole point of the alias table.
      expect(avocado?.purchaseCount).toBe(4);
      expect(avocado?.vendorCount).toBe(2);
      // $5 + $6 at Trader Joe's and $11 at Whole Foods, less the $6 refunded.
      // The refund subtracts because its line is mapped to this product too.
      expect(avocado?.totalSpend).toBeCloseTo(16, 2);
    });

    it("keeps every printed description that maps to the product", async () => {
      const item = await items.getCanonicalItem(userId, avocadoId);
      const printed = item?.aliases.map((alias) => alias.originalDescription) ?? [];
      expect(printed).toContain("ORG HASS AVO 4CT");
      expect(printed).toContain("ORGANIC HASS AVOCADOS");
    });

    it("lists every purchase with its own per-unit price", async () => {
      const purchases = await items.itemPurchases(userId, avocadoId, all);
      // Three purchases plus the refund.
      expect(purchases).toHaveLength(4);
      // 1 lb = 453.59237 g, so $11/lb is about $0.0243/g.
      const wholeFoods = purchases.find((p) => p.vendorName.includes("WHOLE"));
      expect(wholeFoods?.normalizedUnit).toBe("G");
      expect(wholeFoods?.normalizedUnitPrice).toBeCloseTo(11 / 453.59237, 6);
    });

    it("leaves a refund out of the price series rather than plotting a negative price", async () => {
      const history = await items.itemPriceHistory(userId, avocadoId, all);
      const plotted = history.series.flatMap((series) => series.points);
      expect(plotted).toHaveLength(3);
      expect(plotted.every((point) => point.unitPrice > 0)).toBe(true);
      // The refund line printed no quantity, so it has no per-unit price
      // either way — it is counted as excluded, not silently dropped.
      expect(history.excludedCount).toBe(1);
    });

    it("counts the lines that are not yet mapped to any product", async () => {
      const unmapped = await items.unmappedItemsSummary(userId, all);
      // SOURDOUGH LOAF and LUNCH SPECIAL. The refund line is mapped, by alias
      // reuse from the matching purchase description.
      expect(unmapped.unmappedLines).toBe(2);
      expect(unmapped.mappedLines).toBe(4);
      expect(unmapped.topDescriptions.map((entry) => entry.description)).toContain(
        "SOURDOUGH LOAF",
      );
    });
  });

  describe("price comparison (acceptance scenario 6)", () => {
    it("compares the same product across vendors on a per-unit basis", async () => {
      const comparison = await items.itemVendorComparison(userId, avocadoId, all);
      if (!comparison.comparable) throw new Error(`expected comparable: ${comparison.reason}`);

      expect(comparison.unit).toBe("G");
      expect(comparison.vendors).toHaveLength(2);
      // Trader Joe's averages $0.011/g; Whole Foods is $0.0243/g.
      expect(comparison.cheapest.vendorName).toContain("TRADER");
      expect(comparison.dearest.vendorName).toContain("WHOLE");
      expect(comparison.cheapest.averageUnitPrice).toBeCloseTo(0.011, 4);
      expect(comparison.spreadPercent).toBeGreaterThan(100);
    });

    it("flags a comparison resting on a single observation as thin", async () => {
      const comparison = await items.itemVendorComparison(userId, avocadoId, all);
      if (!comparison.comparable) throw new Error("expected comparable");
      // Whole Foods has one observation.
      expect(comparison.thin).toBe(true);
    });

    it("plots one series per vendor, oldest point first", async () => {
      const history = await items.itemPriceHistory(userId, avocadoId, all);
      expect(history.unit).toBe("G");
      expect(history.series).toHaveLength(2);
      const trex = history.series.find((series) => series.vendorName.includes("TRADER"));
      expect(trex?.points.map((point) => point.date)).toEqual(["2026-09-10", "2026-10-12"]);
      expect(trex?.points[0].unitPrice).toBeLessThan(trex!.points[1].unitPrice);
    });

    it("refuses to compare an item bought at only one vendor", async () => {
      const result = await approve({
        vendorNameRaw: "SOLO SHOP",
        purchaseDate: "2026-10-05",
        totalAmount: 3,
        lineItems: [
          {
            lineIndex: 0,
            originalDescription: "ONE PLACE ONLY",
            quantity: 100,
            unit: "g",
            totalPrice: 3,
            createCanonicalName: "Single Vendor Item",
          },
        ],
      });
      expect(result.transactionId).toBeTruthy();
      const item = await prisma!.canonicalItem.findFirstOrThrow({
        where: { userId, canonicalName: "Single Vendor Item" },
      });
      const comparison = await items.itemVendorComparison(userId, item.id, all);
      expect(comparison).toMatchObject({ comparable: false, reason: "one-vendor" });
    });

    it("refuses to compare a product with no quantity or unit recorded", async () => {
      await approve({
        vendorNameRaw: "SHOP A",
        purchaseDate: "2026-10-06",
        totalAmount: 4,
        lineItems: [
          {
            lineIndex: 0,
            originalDescription: "NO QUANTITY PRINTED",
            totalPrice: 4,
            createCanonicalName: "Unquantified Item",
          },
        ],
      });
      const item = await prisma!.canonicalItem.findFirstOrThrow({
        where: { userId, canonicalName: "Unquantified Item" },
      });
      const comparison = await items.itemVendorComparison(userId, item.id, all);
      expect(comparison).toMatchObject({ comparable: false, reason: "no-unit-price" });
    });

    it("refuses to compare grams against units, and says which", async () => {
      await approve({
        vendorNameRaw: "SHOP B",
        purchaseDate: "2026-10-07",
        totalAmount: 5,
        lineItems: [
          {
            lineIndex: 0,
            originalDescription: "MIXED UNIT ITEM",
            quantity: 200,
            unit: "g",
            totalPrice: 5,
            createCanonicalName: "Mixed Unit Item",
          },
        ],
      });
      const item = await prisma!.canonicalItem.findFirstOrThrow({
        where: { userId, canonicalName: "Mixed Unit Item" },
      });
      await approve({
        vendorNameRaw: "SHOP C",
        purchaseDate: "2026-10-08",
        totalAmount: 7,
        lineItems: [
          {
            lineIndex: 0,
            originalDescription: "MIXED UNIT ITEM 2PK",
            quantity: 2,
            totalPrice: 7,
            canonicalItemId: item.id,
          },
        ],
      });

      const history = await items.itemPriceHistory(userId, item.id, all);
      expect(history.unit).toBeNull();
      expect(history.series).toHaveLength(0);
      expect(history.incomparableUnits.sort()).toEqual(["EACH", "G"]);

      const comparison = await items.itemVendorComparison(userId, item.id, all);
      expect(comparison).toMatchObject({ comparable: false, reason: "mixed-units" });
      if (!comparison.comparable) {
        expect(comparison.detail).toContain("g");
        expect(comparison.detail).toContain("each");
      }
    });
  });

  describe("price changes (spec §14: products with significant price changes)", () => {
    it("reports a product whose per-unit price moved, first to latest", async () => {
      const changes = await items.significantPriceChanges(userId, all);
      const avocado = changes.find((change) => change.canonicalItemId === avocadoId);
      // $0.01/g on 10 Sep (Trader Joe's) to $0.0243/g on 20 Oct (Whole Foods).
      expect(avocado).toBeDefined();
      expect(avocado?.unit).toBe("G");
      expect(avocado?.firstUnitPrice).toBeCloseTo(0.01, 5);
      expect(avocado?.latestUnitPrice).toBeCloseTo(11 / 453.59237, 5);
      expect(avocado?.changePercent).toBeGreaterThan(100);
      expect(avocado?.firstDate).toBe("2026-09-10");
      expect(avocado?.latestDate).toBe("2026-10-20");
      expect(avocado?.observations).toBe(3);
    });

    it("ignores a product with only one observation", async () => {
      const item = await prisma!.canonicalItem.findFirstOrThrow({
        where: { userId, canonicalName: "Single Vendor Item" },
      });
      const changes = await items.significantPriceChanges(userId, all);
      expect(changes.map((change) => change.canonicalItemId)).not.toContain(item.id);
    });

    it("ignores a product recorded in more than one unit", async () => {
      const item = await prisma!.canonicalItem.findFirstOrThrow({
        where: { userId, canonicalName: "Mixed Unit Item" },
      });
      const changes = await items.significantPriceChanges(userId, all);
      // $0.025/g then $3.50/each is a 14,000% "change" — and meaningless.
      expect(changes.map((change) => change.canonicalItemId)).not.toContain(item.id);
    });

    it("ignores a move smaller than the threshold, and two prices on one day", async () => {
      // Two purchases 5% apart: under the 10% bar.
      for (const [date, price] of [
        ["2026-09-01", 2],
        ["2026-09-15", 2.1],
      ] as const) {
        await approve({
          vendorNameRaw: "STEADY SHOP",
          purchaseDate: date,
          totalAmount: price,
          lineItems: [
            {
              lineIndex: 0,
              originalDescription: "STEADY PRICE ITEM",
              quantity: 100,
              unit: "g",
              totalPrice: price,
              createCanonicalName: "Steady Price Item",
            },
          ],
        });
      }
      const steady = await prisma!.canonicalItem.findFirstOrThrow({
        where: { userId, canonicalName: "Steady Price Item" },
      });
      const changes = await items.significantPriceChanges(userId, all);
      expect(changes.map((change) => change.canonicalItemId)).not.toContain(steady.id);
    });
  });

  describe("dashboard metrics (spec §4.1)", () => {
    it("counts unique items, folding unmapped lines by their printed wording", async () => {
      const summary = await spending.spendingSummary(userId, all);
      // More lines than distinct things bought, because the avocados recur.
      expect(summary.uniqueItemCount).toBeGreaterThan(0);
      expect(summary.uniqueItemCount).toBeLessThan(summary.itemCount);
    });

    it("ranks items by how often they are bought, not by spend", async () => {
      const byFrequency = await items.listItems(userId, all, { sort: "frequency" });
      const bySpend = await items.listItems(userId, all, { sort: "spend" });
      expect(byFrequency[0].canonicalItemId).toBe(avocadoId);
      expect(byFrequency[0].purchaseCount).toBeGreaterThanOrEqual(bySpend[0].purchaseCount);
      expect(byFrequency[0].purchasesPerMonth).toBeGreaterThan(0);
    });

    it("ranks vendors by visits as well as by spend", async () => {
      const byVisits = await spending.spendingByVendor(userId, all, 10, "visits");
      expect(byVisits[0].transactionCount).toBeGreaterThanOrEqual(
        byVisits[byVisits.length - 1].transactionCount,
      );
      const bySpend = await spending.spendingByVendor(userId, all, 10, "spend");
      expect(bySpend[0].total).toBeGreaterThanOrEqual(bySpend[bySpend.length - 1].total);
    });

    it("totals a product's quantity, and withholds it when the units disagree", async () => {
      const list = await items.listItems(userId, all);
      const avocado = list.find((row) => row.canonicalItemId === avocadoId);
      // 500g + 500g + 1lb (453.59g); the refund line printed no quantity.
      expect(avocado?.totalQuantity).toBeCloseTo(500 + 500 + 453.59237, 2);

      const mixed = await prisma!.canonicalItem.findFirstOrThrow({
        where: { userId, canonicalName: "Mixed Unit Item" },
      });
      const mixedRow = list.find((row) => row.canonicalItemId === mixed.id);
      expect(mixedRow?.mixedUnits).toBe(true);
      expect(mixedRow?.totalQuantity).toBeNull();
    });
  });

  describe("vendors", () => {
    it("summarises one vendor across its printed-name variants", async () => {
      const summary = await vendors.vendorSummary(userId, trexVendorId, all);
      expect(summary.transactionCount).toBe(3);
      expect(summary.totalSpend).toBeCloseTo(10, 2);
      expect(summary.itemCount).toBe(4);
    });

    it("lists what is bought there, mapped products and unmapped lines alike", async () => {
      const top = await vendors.vendorTopItems(userId, trexVendorId, all);
      const labels = top.map((row) => row.label);
      expect(labels).toContain("Organic Hass Avocado");
      expect(labels).toContain("SOURDOUGH LOAF");
    });

    it("builds its trend from its own query, not a page of visits", async () => {
      const trend = await vendors.vendorTrend(userId, trexVendorId, all, "month");
      expect(trend.get("2026-09-01")).toBeCloseTo(10, 2);
      expect(trend.get("2026-10-01")).toBeCloseTo(6, 2);
      expect(trend.get("2026-11-01")).toBeCloseTo(-6, 2);
    });

    it("hides another user's vendor", async () => {
      expect(await vendors.getVendor(otherUserId, trexVendorId)).toBeNull();
      const summary = await vendors.vendorSummary(otherUserId, trexVendorId, all);
      expect(summary.transactionCount).toBe(0);
    });
  });
});
