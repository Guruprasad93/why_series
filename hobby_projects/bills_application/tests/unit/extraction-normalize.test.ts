import { describe, expect, it } from "vitest";

import {
  normalizeExtraction,
  parsePurchaseDate,
  toNumber,
} from "@/lib/extraction/normalize";

describe("toNumber", () => {
  it("reads the ways receipts print money", () => {
    expect(toNumber(3.49)).toBe(3.49);
    expect(toNumber("3.49")).toBe(3.49);
    expect(toNumber("$3.49")).toBe(3.49);
    expect(toNumber(" 1,234.56 ")).toBe(1234.56);
    expect(toNumber("USD 12.00")).toBe(12);
  });

  it("reads credits printed as negatives in three different styles", () => {
    expect(toNumber("-3.49")).toBe(-3.49);
    expect(toNumber("(3.49)")).toBe(-3.49);
    expect(toNumber("3.49-")).toBe(-3.49);
  });

  it("reads European decimal commas", () => {
    expect(toNumber("1.234,56")).toBe(1234.56);
    expect(toNumber("12,50")).toBe(12.5);
  });

  it("returns null rather than zero for anything unreadable", () => {
    // A wrong zero would silently corrupt every total downstream.
    expect(toNumber("")).toBeNull();
    expect(toNumber("  ")).toBeNull();
    expect(toNumber("n/a")).toBeNull();
    expect(toNumber("--")).toBeNull();
    expect(toNumber(null)).toBeNull();
    expect(toNumber(undefined)).toBeNull();
    expect(toNumber(Number.NaN)).toBeNull();
    expect(toNumber("1.2.3")).toBeNull();
  });
});

describe("parsePurchaseDate", () => {
  it("accepts ISO dates", () => {
    expect(parsePurchaseDate("2026-11-20")).toEqual({ date: "2026-11-20", warning: null });
    expect(parsePurchaseDate("2026-1-2")).toEqual({ date: "2026-01-02", warning: null });
  });

  it("reads an unambiguous slash date by which component exceeds 12", () => {
    expect(parsePurchaseDate("25/11/2026").date).toBe("2026-11-25");
    expect(parsePurchaseDate("11/25/2026").date).toBe("2026-11-25");
  });

  it("warns when a slash date is genuinely ambiguous instead of trusting itself", () => {
    const result = parsePurchaseDate("01/02/2026");
    expect(result.date).toBe("2026-01-02");
    expect(result.warning).toMatch(/ambiguous/i);
  });

  it("expands two-digit years", () => {
    expect(parsePurchaseDate("11/20/26").date).toBe("2026-11-20");
    expect(parsePurchaseDate("11/20/99").date).toBe("1999-11-20");
  });

  it("refuses impossible dates", () => {
    expect(parsePurchaseDate("2026-02-30").date).toBeNull();
    expect(parsePurchaseDate("13/13/2026").date).toBeNull();
    expect(parsePurchaseDate("not a date").date).toBeNull();
  });

  it("returns null for an absent date without complaining", () => {
    expect(parsePurchaseDate(null)).toEqual({ date: null, warning: null });
  });
});

describe("normalizeExtraction", () => {
  const base = {
    vendorName: "TRADER JOE'S #123",
    purchaseDate: "2026-11-20",
    currency: "usd",
    totalAmount: "10.48",
    lineItems: [
      { originalItemName: "ORG HASS AVO", totalPrice: "4.99", quantity: "2" },
      { originalItemName: "WHL MLK 1GAL", totalPrice: "5.49" },
    ],
  };

  it("keeps the printed description untouched and uppercases the currency", () => {
    const result = normalizeExtraction(base);
    expect(result.lineItems[0].originalDescription).toBe("ORG HASS AVO");
    expect(result.currency).toBe("USD");
    expect(result.vendorName).toBe("TRADER JOE'S #123");
  });

  it("defaults the direction to a purchase but keeps a refund when stated", () => {
    expect(normalizeExtraction(base).direction).toBe("PURCHASE");
    expect(normalizeExtraction({ ...base, direction: "REFUND" }).direction).toBe("REFUND");
  });

  it("warns when the line items do not add up to the stated total", () => {
    const result = normalizeExtraction({ ...base, totalAmount: "99.00" });
    expect(result.warnings.some((w) => /do not reconcile/.test(w))).toBe(true);
  });

  it("does not warn when the arithmetic checks out, including tax and tip", () => {
    const result = normalizeExtraction({
      ...base,
      tax: "1.00",
      tip: "2.00",
      totalAmount: "13.48",
    });
    expect(result.warnings.filter((w) => /do not reconcile/.test(w))).toHaveLength(0);
  });

  it("accepts a receipt whose subtotal is already net of a coupon line", () => {
    // Real case from the first live extraction: the coupon is a line item AND
    // the subtotal is net of it. Nothing is wrong, so nothing should warn.
    const result = normalizeExtraction({
      vendorName: "TRADER JOE'S",
      purchaseDate: "2026-11-20",
      currency: "USD",
      subtotal: "30.35",
      tax: "0.89",
      totalAmount: "31.24",
      lineItems: [
        { originalItemName: "ORG HASS AVO 4CT", totalPrice: "4.99" },
        { originalItemName: "BANANAS", totalPrice: "0.62" },
        { originalItemName: "WHL MLK 1GAL", totalPrice: "4.49" },
        { originalItemName: "SPARKLING WTR 12PK", totalPrice: "6.98" },
        { originalItemName: "CHKN BRST BNLS", totalPrice: "10.28" },
        { originalItemName: "SOURDOUGH LOAF", totalPrice: "3.99" },
        { originalItemName: "COUPON - MILK", totalPrice: "-1.00" },
      ],
    });
    expect(result.warnings.filter((w) => /do not reconcile|printed subtotal/.test(w))).toEqual([]);
  });

  it("accepts a receipt whose subtotal is gross and the discount separate", () => {
    const result = normalizeExtraction({
      vendorName: "SAFEWAY",
      purchaseDate: "2026-11-20",
      currency: "USD",
      subtotal: "20.00",
      discount: "5.00",
      tax: "1.00",
      totalAmount: "16.00",
      lineItems: [
        { originalItemName: "A", totalPrice: "12.00" },
        { originalItemName: "B", totalPrice: "8.00" },
      ],
    });
    expect(result.warnings.filter((w) => /do not reconcile|printed subtotal/.test(w))).toEqual([]);
  });

  it("still catches a genuinely double-counted discount", () => {
    // Coupon deducted in the line items AND again as a transaction discount,
    // with a gross subtotal: no reading of the receipt reconciles.
    const result = normalizeExtraction({
      vendorName: "SAFEWAY",
      purchaseDate: "2026-11-20",
      currency: "USD",
      tax: "0",
      discount: "1.00",
      totalAmount: "31.24",
      lineItems: [
        { originalItemName: "A", totalPrice: "30.35" },
        { originalItemName: "COUPON", totalPrice: "-1.00" },
      ],
    });
    expect(result.warnings.some((w) => /do not reconcile/.test(w))).toBe(true);
  });

  it("warns when the printed subtotal disagrees with the line items", () => {
    const result = normalizeExtraction({
      ...base,
      subtotal: "25.00",
      tax: "0.89",
      totalAmount: "25.89",
    });
    expect(result.warnings.some((w) => /printed subtotal is 25.00/.test(w))).toBe(true);
  });

  it("flags a missing date and a missing total as blockers for approval", () => {
    const result = normalizeExtraction({ lineItems: [{ originalItemName: "X" }] });
    expect(result.purchaseDate).toBeNull();
    expect(result.totalAmount).toBeNull();
    expect(result.warnings.some((w) => /no purchase date/i.test(w))).toBe(true);
    expect(result.warnings.some((w) => /no total amount/i.test(w))).toBe(true);
  });

  it("keeps the unparseable raw date instead of discarding it", () => {
    const result = normalizeExtraction({ ...base, purchaseDate: "Nov 20th, last Tuesday" });
    expect(result.purchaseDate).toBeNull();
    expect(result.purchaseDateRaw).toBe("Nov 20th, last Tuesday");
  });

  it("reports unreadable numbers instead of turning them into zero", () => {
    const result = normalizeExtraction({
      ...base,
      lineItems: [{ originalItemName: "MYSTERY", totalPrice: "illegible" }],
    });
    expect(result.lineItems[0].totalPrice).toBeNull();
    expect(result.warnings.some((w) => /could not read price on line 1/i.test(w))).toBe(true);
  });

  it("flags line items with no price for review", () => {
    const result = normalizeExtraction({
      ...base,
      lineItems: [{ originalItemName: "A" }, { originalItemName: "B", totalPrice: 1 }],
    });
    expect(result.warnings.some((w) => /1 line item have no price|1 line item/.test(w))).toBe(true);
  });

  it("normalises times, including 12-hour clocks", () => {
    expect(normalizeExtraction({ ...base, purchaseTime: "7:05 PM" }).purchaseTime).toBe("19:05");
    expect(normalizeExtraction({ ...base, purchaseTime: "19:05:22" }).purchaseTime).toBe("19:05");
    expect(normalizeExtraction({ ...base, purchaseTime: "12:30 am" }).purchaseTime).toBe("00:30");
    expect(normalizeExtraction({ ...base, purchaseTime: "nope" }).purchaseTime).toBeNull();
  });

  it("clamps a model's confidence into range", () => {
    const result = normalizeExtraction({
      ...base,
      lineItems: [{ originalItemName: "A", confidence: 1.4 }],
    });
    expect(result.lineItems[0].confidence).toBe(1);
  });

  it("warns when a receipt produced no line items", () => {
    const result = normalizeExtraction({ ...base, lineItems: [] });
    expect(result.warnings.some((w) => /no line items/i.test(w))).toBe(true);
  });
});
