import { describe, expect, it } from "vitest";

import { makeYScale, niceStep, niceTicks } from "@/components/charts/scale";
import { formatMoneyCompact, formatUnitPriceValue } from "@/lib/format";

describe("niceStep", () => {
  it("snaps to 1, 2 or 5 times a power of ten", () => {
    expect(niceStep(0.7)).toBe(1);
    expect(niceStep(1.3)).toBe(2);
    expect(niceStep(3)).toBe(5);
    expect(niceStep(7)).toBe(10);
    expect(niceStep(23)).toBe(50);
    expect(niceStep(180)).toBe(200);
  });

  it("does not divide by zero on an empty chart", () => {
    expect(niceStep(0)).toBe(1);
    expect(niceStep(-5)).toBe(1);
    expect(niceStep(Number.NaN)).toBe(1);
  });
});

describe("niceTicks", () => {
  it("covers the data and ends on a round number", () => {
    const ticks = niceTicks(317);
    expect(ticks.min).toBe(0);
    expect(ticks.max).toBeGreaterThanOrEqual(317);
    expect(ticks.values[0]).toBe(0);
    expect(ticks.values.at(-1)).toBe(ticks.max);
  });

  it("extends below zero when refunds push a period negative", () => {
    const ticks = niceTicks(40, -25);
    expect(ticks.min).toBeLessThanOrEqual(-25);
    expect(ticks.values).toContain(0);
  });

  it("produces exact tick values, not floating-point dust", () => {
    for (const tick of niceTicks(1).values) {
      expect(String(tick)).not.toMatch(/0000000|9999999/);
    }
  });

  it("gives an empty dataset a usable axis instead of a flat line", () => {
    expect(niceTicks(0)).toEqual({ max: 1, min: 0, values: [0, 1] });
  });
});

describe("makeYScale", () => {
  it("maps the axis top to the plot top and the bottom to the bottom", () => {
    const ticks = niceTicks(100);
    const y = makeYScale(ticks, 10, 210);
    expect(y(ticks.max)).toBe(10);
    expect(y(ticks.min)).toBe(210);
    expect(y(ticks.max / 2)).toBe(110);
  });
});

describe("formatMoneyCompact", () => {
  it("stays exact at small amounts and compacts large ones", () => {
    expect(formatMoneyCompact(0)).toBe("$0");
    expect(formatMoneyCompact(31.24)).toBe("$31.24");
    expect(formatMoneyCompact(1284)).toBe("$1,284");
    expect(formatMoneyCompact(12_900)).toBe("$12.9K");
  });
});

describe("formatUnitPriceValue", () => {
  it("keeps enough decimals that a per-gram price is not all zeros", () => {
    // The bananas from the first real receipt: $0.00064/g. Two decimals would
    // render this, and every other grocery item, as "$0.00/g".
    // Three significant figures is the bar — enough that two vendors' prices
    // for the same thing stay distinguishable.
    expect(formatUnitPriceValue(0.0006387224, "g")).toBe("$0.000639/g");
    expect(formatUnitPriceValue(0.0154173609, "g")).toBe("$0.0154/g");
    expect(formatUnitPriceValue(3.49, "each")).toBe("$3.49/each");
  });
});
