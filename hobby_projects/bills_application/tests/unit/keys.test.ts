import { describe, expect, it } from "vitest";

import { canAutoMap, itemKey, similarity, vendorKey } from "@/lib/normalize/keys";

describe("vendorKey", () => {
  it("folds the variants of one vendor onto a single key (spec §8.1)", () => {
    const keys = ["TRADER JOE'S", "Trader Joe's Inc.", "TRADER JOES #123", "  trader joes  "].map(
      vendorKey,
    );
    expect(new Set(keys).size).toBe(1);
    expect(keys[0]).toBe("TRADER JOES");
  });

  it("strips store and branch numbers", () => {
    expect(vendorKey("APNI MANDI #7")).toBe("APNI MANDI");
    expect(vendorKey("Apni Mandi Store 7")).toBe("APNI MANDI");
    expect(vendorKey("SAFEWAY NO. 1234")).toBe("SAFEWAY");
    expect(vendorKey("Costco Wholesale 442")).toBe("COSTCO WHOLESALE");
  });

  it("keeps distinct vendors distinct", () => {
    expect(vendorKey("Whole Foods Market")).not.toBe(vendorKey("Whole Earth Foods"));
    expect(vendorKey("Target")).not.toBe(vendorKey("Trader Joes"));
  });

  it("handles accents and ampersands", () => {
    expect(vendorKey("Café Münch & Co.")).toBe("CAFE MUNCH AND");
  });
});

describe("itemKey", () => {
  it("folds formatting noise only", () => {
    expect(itemKey("  organic   hass avocado  ")).toBe("ORGANIC HASS AVOCADO");
    expect(itemKey("Organic Hass Avocado")).toBe(itemKey("ORGANIC HASS AVOCADO"));
  });

  it("does NOT fold away meaning — different products keep different keys", () => {
    expect(itemKey("MILK 2%")).not.toBe(itemKey("MILK WHOLE"));
    expect(itemKey("Avocado 4ct")).not.toBe(itemKey("Avocado"));
  });

  it("preserves percentages and decimals that carry meaning", () => {
    expect(itemKey("Milk 2% 1 Gal")).toContain("2%");
    expect(itemKey("Cheddar 1.5 LB")).toContain("1.5");
  });
});

describe("similarity", () => {
  it("scores obvious variants of the same product highly", () => {
    expect(similarity("Organic Hass Avocado", "Organic Avocado")).toBeGreaterThan(0.6);
    expect(similarity("Hass Avocado", "HASS AVOCADO")).toBe(1);
  });

  it("scores unrelated products low", () => {
    expect(similarity("Avocado", "Laundry Detergent")).toBeLessThan(0.2);
  });

  it("is symmetric and bounded", () => {
    const a = similarity("Bananas Organic", "Organic Bananas");
    const b = similarity("Organic Bananas", "Bananas Organic");
    expect(a).toBeCloseTo(b, 10);
    expect(a).toBeGreaterThanOrEqual(0);
    expect(a).toBeLessThanOrEqual(1);
  });
});

describe("canAutoMap", () => {
  it("maps plain wording variants of the same product (spec §8.2 example)", () => {
    expect(canAutoMap("Avocados", "Avocado")).toBe(true);
    expect(canAutoMap("Hass Avocado", "HASS AVOCADO")).toBe(true);
  });

  it("never auto-maps across a size or variant difference, however similar", () => {
    expect(canAutoMap("Milk 2%", "Milk 1%")).toBe(false);
    expect(canAutoMap("Cheddar 1 LB", "Cheddar 2 LB")).toBe(false);
    expect(canAutoMap("Avocado 4ct", "Avocado 6ct")).toBe(false);
    expect(canAutoMap("Avocado 4ct", "Avocado")).toBe(false);
  });

  it("does not auto-map merely-related products", () => {
    expect(canAutoMap("Organic Hass Avocado", "Organic Avocado Oil")).toBe(false);
    expect(canAutoMap("Avocado", "Laundry Detergent")).toBe(false);
  });
});
