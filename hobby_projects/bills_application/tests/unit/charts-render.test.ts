import { createElement } from "react";
import { renderToStaticMarkup } from "react-dom/server";
import { describe, expect, it } from "vitest";

import { ColumnChart } from "@/components/charts/column-chart";
import { PriceLineChart } from "@/components/charts/price-line-chart";
import { RankedBars } from "@/components/charts/ranked-bars";
import { SegmentedBar } from "@/components/charts/segmented-bar";

/**
 * The charts are hand-written SVG, so their geometry is arithmetic that `tsc`
 * cannot check. A divide-by-zero on a single data point or an empty series
 * produces `NaN` in a path or a coordinate, which browsers silently refuse to
 * draw — an invisible chart with no error anywhere.
 *
 * These render each chart through the same server pass Next.js uses and assert
 * that no coordinate came out `NaN` or `Infinity`.
 */

/** Every number that reached the markup must be a real one. */
function expectNoBrokenGeometry(markup: string) {
  expect(markup).not.toMatch(/NaN/);
  expect(markup).not.toMatch(/Infinity/);
  // An empty `d` or one that starts with a separator means the path builder
  // produced nothing usable.
  expect(markup).not.toMatch(/d="\s*"/);
  expect(markup).not.toMatch(/d="[^"]*(undefined|null)/);
}

describe("ColumnChart", () => {
  it("renders a normal series", () => {
    const columns = Array.from({ length: 12 }, (_, index) => ({
      label: `M${index}`,
      value: index * 37.5,
      detail: `${index} receipts`,
    }));
    const markup = renderToStaticMarkup(
      createElement(ColumnChart, { columns, ariaLabel: "test" }),
    );
    expectNoBrokenGeometry(markup);
    expect(markup).toContain("<svg");
    expect(markup).toContain('aria-label="test"');
  });

  it("formats every y tick to the same precision", () => {
    const markup = renderToStaticMarkup(
      createElement(ColumnChart, {
        // Max 31.24 gives ticks 0/10/20/30/40 — a step of 10, so whole dollars.
        columns: [
          { label: "Oct", value: 12.5 },
          { label: "Nov", value: 31.24 },
        ],
        ariaLabel: "test",
      }),
    );
    // Axis ticks only — they are the right-anchored, middle-baseline labels.
    // The peak's direct label is deliberately more precise than the axis.
    const ticks = [
      ...markup.matchAll(/text-anchor="end" dominant-baseline="middle"[^>]*>(\$[\d.,]+)</g),
    ].map((match) => match[1]);
    expect(ticks.length).toBeGreaterThan(2);
    expect(new Set(ticks.map((tick) => (tick.split(".")[1] ?? "").length)).size).toBe(1);
    expect(ticks).toContain("$0");
    expect(ticks).toContain("$10");
    // The peak keeps its cents.
    expect(markup).toContain("$31.24");
  });

  it("says so rather than drawing an empty frame", () => {
    const markup = renderToStaticMarkup(
      createElement(ColumnChart, { columns: [], ariaLabel: "test" }),
    );
    expect(markup).not.toContain("<svg");
    expect(markup).toContain("Nothing in this period");
  });

  it("survives a single column", () => {
    expectNoBrokenGeometry(
      renderToStaticMarkup(
        createElement(ColumnChart, {
          columns: [{ label: "Nov", value: 31.24 }],
          ariaLabel: "test",
        }),
      ),
    );
  });

  it("survives a series that is entirely zero", () => {
    const markup = renderToStaticMarkup(
      createElement(ColumnChart, {
        columns: [
          { label: "Sep", value: 0 },
          { label: "Oct", value: 0 },
        ],
        ariaLabel: "test",
      }),
    );
    expectNoBrokenGeometry(markup);
    expect(markup).toContain("<svg");
  });

  it("draws a refund-dominated period below the baseline", () => {
    const markup = renderToStaticMarkup(
      createElement(ColumnChart, {
        columns: [
          { label: "Sep", value: 120 },
          { label: "Oct", value: -40 },
        ],
        ariaLabel: "test",
      }),
    );
    expectNoBrokenGeometry(markup);
  });

  it("thins the axis labels instead of overlapping them", () => {
    const columns = Array.from({ length: 90 }, (_, index) => ({
      label: `D${index}`,
      value: index,
    }));
    const markup = renderToStaticMarkup(
      createElement(ColumnChart, { columns, ariaLabel: "test" }),
    );
    expectNoBrokenGeometry(markup);
    const labelCount = (markup.match(/D\d+/g) ?? []).length;
    // Far fewer labels than columns, and some are also in aria-labels, so this
    // only asserts the thinning happened at all.
    expect(labelCount).toBeLessThan(90 * 2);
  });
});

describe("RankedBars", () => {
  it("renders ranked rows with their values printed", () => {
    const markup = renderToStaticMarkup(
      createElement(RankedBars, {
        rows: [
          { key: "a", label: "Trader Joe's", value: 310.5, meta: "6 visits" },
          { key: "b", label: "Whole Foods", value: 88, href: "/vendors/b" },
        ],
      }),
    );
    expectNoBrokenGeometry(markup);
    expect(markup).toContain("$310.50");
    expect(markup).toContain("$88.00");
  });

  it("still draws a bar when every value is zero", () => {
    const markup = renderToStaticMarkup(
      createElement(RankedBars, { rows: [{ key: "a", label: "Nothing", value: 0 }] }),
    );
    expectNoBrokenGeometry(markup);
    expect(markup).toContain("width:1%");
  });

  it("marks a negative row without inverting the bar", () => {
    const markup = renderToStaticMarkup(
      createElement(RankedBars, {
        rows: [
          { key: "a", label: "Spend", value: 50 },
          { key: "b", label: "Refunded", value: -20 },
        ],
      }),
    );
    expectNoBrokenGeometry(markup);
    expect(markup).toContain("var(--danger)");
    expect(markup).not.toContain("width:-");
  });

  it("reports how many rows it hid", () => {
    const rows = Array.from({ length: 10 }, (_, index) => ({
      key: `k${index}`,
      label: `Row ${index}`,
      value: 10 - index,
    }));
    const markup = renderToStaticMarkup(
      createElement(RankedBars, { rows, maxRows: 3 }),
    );
    expect(markup).toContain("and 7 more");
  });
});

describe("SegmentedBar", () => {
  const split = (grocery: number, restaurant: number) => [
    { key: "g", label: "Grocery", value: grocery, color: "var(--viz-1)" },
    { key: "r", label: "Restaurant", value: restaurant, color: "var(--viz-2)" },
  ];

  it("sizes each block by its share and names both in the legend", () => {
    const markup = renderToStaticMarkup(
      createElement(SegmentedBar, { segments: split(75, 25) }),
    );
    expectNoBrokenGeometry(markup);
    expect(markup).toContain("width:75%");
    expect(markup).toContain("width:25%");
    expect(markup).toContain("Grocery");
    expect(markup).toContain("Restaurant");
    expect(markup).toContain("$75.00");
  });

  it("omits the inline share on a block too narrow to hold it", () => {
    const markup = renderToStaticMarkup(
      createElement(SegmentedBar, { segments: split(99, 1) }),
    );
    expectNoBrokenGeometry(markup);
    expect(markup).toContain("99%");
    // 1% has no room for a label; the figure is still in the legend.
    expect(markup).not.toContain(">1%<");
    expect(markup).toContain("$1.00");
  });

  it("draws nothing for a part at zero but still lists it", () => {
    const markup = renderToStaticMarkup(
      createElement(SegmentedBar, { segments: split(40, 0) }),
    );
    expectNoBrokenGeometry(markup);
    expect(markup).toContain("width:100%");
    expect(markup).toContain("$0.00");
  });

  it("says so rather than dividing by zero when the whole is zero", () => {
    const markup = renderToStaticMarkup(
      createElement(SegmentedBar, {
        segments: split(0, 0),
        emptyMessage: "No spending to split.",
      }),
    );
    expect(markup).toContain("No spending to split.");
    expect(markup).not.toContain("width:");
  });

  it("leaves a negative part out of the bar instead of inverting it", () => {
    const markup = renderToStaticMarkup(
      createElement(SegmentedBar, { segments: split(50, -10) }),
    );
    expectNoBrokenGeometry(markup);
    expect(markup).not.toContain("width:-");
    expect(markup).toContain("width:100%");
  });
});

describe("PriceLineChart", () => {
  const series = [
    {
      key: "tj",
      name: "Trader Joe's",
      points: [
        { date: "2026-09-10", unitPrice: 0.01 },
        { date: "2026-10-12", unitPrice: 0.012 },
      ],
    },
    {
      key: "wf",
      name: "Whole Foods",
      points: [{ date: "2026-10-20", unitPrice: 0.0243 }],
    },
  ];

  it("renders one line per vendor with a legend", () => {
    const markup = renderToStaticMarkup(
      createElement(PriceLineChart, { series, unitLabel: "g" }),
    );
    expectNoBrokenGeometry(markup);
    // React escapes the apostrophe in the markup.
    expect(markup).toContain("Trader Joe&#x27;s");
    expect(markup).toContain("Whole Foods");
    // Two or more series always carry a legend; identity is never colour alone.
    expect(markup).toContain("var(--viz-1)");
    expect(markup).toContain("var(--viz-2)");
  });

  it("formats every y tick to the same precision", () => {
    const markup = renderToStaticMarkup(
      createElement(PriceLineChart, { series, unitLabel: "g" }),
    );
    const ticks = [...markup.matchAll(/tabular-nums">(\$[\d.,]+)</g)].map((match) => match[1]);
    expect(ticks.length).toBeGreaterThan(2);
    const decimalCounts = new Set(ticks.map((tick) => (tick.split(".")[1] ?? "").length));
    expect(decimalCounts.size).toBe(1);
  });

  it("does not divide by zero when every purchase is on one date", () => {
    const markup = renderToStaticMarkup(
      createElement(PriceLineChart, {
        unitLabel: "g",
        series: [
          { key: "a", name: "A", points: [{ date: "2026-10-01", unitPrice: 0.02 }] },
          { key: "b", name: "B", points: [{ date: "2026-10-01", unitPrice: 0.03 }] },
        ],
      }),
    );
    expectNoBrokenGeometry(markup);
  });

  it("handles a single observation on a single series", () => {
    expectNoBrokenGeometry(
      renderToStaticMarkup(
        createElement(PriceLineChart, {
          unitLabel: "each",
          series: [{ key: "a", name: "A", points: [{ date: "2026-10-01", unitPrice: 3.49 }] }],
        }),
      ),
    );
  });

  it("says so rather than drawing an empty frame", () => {
    const markup = renderToStaticMarkup(
      createElement(PriceLineChart, { series: [], unitLabel: "g" }),
    );
    expect(markup).not.toContain("<svg");
    expect(markup).toContain("No prices to plot");
  });

  it("caps the plotted series and says the rest are in the table", () => {
    const many = Array.from({ length: 8 }, (_, index) => ({
      key: `v${index}`,
      name: `Vendor ${index}`,
      points: [{ date: "2026-10-01", unitPrice: 0.01 * (index + 1) }],
    }));
    const markup = renderToStaticMarkup(
      createElement(PriceLineChart, { series: many, unitLabel: "g" }),
    );
    expectNoBrokenGeometry(markup);
    // Five slots, assigned in order and never cycled — no generated sixth hue.
    expect(markup).not.toContain("var(--viz-6)");
    expect(markup).toContain("3 further vendors not plotted");
  });
});
