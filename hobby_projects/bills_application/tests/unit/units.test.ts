import { describe, expect, it } from "vitest";

import {
  areComparable,
  convert,
  formatUnitPrice,
  normalizeQuantity,
  normalizedUnitPrice,
  parseUnit,
} from "@/lib/normalize/units";

describe("parseUnit", () => {
  it("accepts the spellings receipts actually print", () => {
    expect(parseUnit("LB")?.canonical).toBe("G");
    expect(parseUnit("lbs.")?.canonical).toBe("G");
    expect(parseUnit("fl. oz.")?.canonical).toBe("ML");
    expect(parseUnit(" Gallon ")?.canonical).toBe("ML");
    expect(parseUnit("ct")?.canonical).toBe("EACH");
    expect(parseUnit("#")?.canonical).toBe("G"); // US weighed-item marker
  });

  it("returns null for units it does not know, rather than guessing", () => {
    expect(parseUnit("bushel")).toBeNull();
    expect(parseUnit("sq ft")).toBeNull();
    expect(parseUnit("")).toBeNull();
    expect(parseUnit(null)).toBeNull();
  });
});

describe("normalizeQuantity", () => {
  it("converts mass to grams", () => {
    const result = normalizeQuantity(2, "lb");
    expect(result).not.toBeNull();
    expect(result!.unit).toBe("G");
    expect(result!.quantity).toBeCloseTo(907.18474, 5);
    expect(result!.assumed).toBe(false);
  });

  it("converts volume to millilitres", () => {
    expect(normalizeQuantity(1, "gal")!.quantity).toBeCloseTo(3785.411784, 6);
    expect(normalizeQuantity(16, "fl oz")!.quantity).toBeCloseTo(473.176473, 6);
    expect(normalizeQuantity(1.5, "L")!.quantity).toBeCloseTo(1500, 6);
  });

  it("converts counts to items", () => {
    expect(normalizeQuantity(1, "dozen")).toMatchObject({ quantity: 12, unit: "EACH" });
    expect(normalizeQuantity(4, "ct")).toMatchObject({ quantity: 4, unit: "EACH" });
  });

  it("assumes a count when no unit is printed, and flags the assumption", () => {
    expect(normalizeQuantity(3, null)).toEqual({ quantity: 3, unit: "EACH", assumed: true });
    expect(normalizeQuantity(3, "  ")).toEqual({ quantity: 3, unit: "EACH", assumed: true });
  });

  it("refuses to normalize an unrecognised unit", () => {
    expect(normalizeQuantity(2, "bushel")).toBeNull();
  });

  it("refuses unusable quantities", () => {
    expect(normalizeQuantity(0, "lb")).toBeNull();
    expect(normalizeQuantity(-1, "lb")).toBeNull();
    expect(normalizeQuantity(Number.NaN, "lb")).toBeNull();
    expect(normalizeQuantity(null, "lb")).toBeNull();
  });
});

describe("convert", () => {
  it("round-trips within a dimension", () => {
    expect(convert(1, "kg", "lb")).toBeCloseTo(2.20462262, 6);
    expect(convert(1, "gal", "qt")).toBeCloseTo(4, 10);
  });

  it("never crosses dimensions", () => {
    expect(convert(1, "lb", "gal")).toBeNull();
    expect(convert(1, "each", "g")).toBeNull();
  });
});

describe("normalizedUnitPrice", () => {
  it("prices per canonical unit", () => {
    const perGram = normalizedUnitPrice(7.98, normalizeQuantity(2, "lb"));
    expect(perGram).toBeCloseTo(7.98 / 907.18474, 10);
  });

  it("is null when the quantity could not be normalized", () => {
    expect(normalizedUnitPrice(7.98, normalizeQuantity(2, "bushel"))).toBeNull();
    expect(normalizedUnitPrice(null, normalizeQuantity(2, "lb"))).toBeNull();
  });
});

describe("areComparable", () => {
  it("only compares like with like", () => {
    expect(areComparable("G", "G")).toBe(true);
    expect(areComparable("G", "ML")).toBe(false);
    expect(areComparable("EACH", "G")).toBe(false);
    expect(areComparable(null, "G")).toBe(false);
  });
});

describe("formatUnitPrice", () => {
  it("scales to a unit a person reads", () => {
    expect(formatUnitPrice(7.98 / 907.18474, "G")).toBe("$8.80/kg"); // $7.98 for 2 lb
    expect(formatUnitPrice(0.0012, "ML")).toBe("$1.20/L");
    expect(formatUnitPrice(1.25, "EACH")).toBe("$1.25/item");
  });
});
