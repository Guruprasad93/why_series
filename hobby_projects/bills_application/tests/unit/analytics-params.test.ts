import { describe, expect, it } from "vitest";

import {
  formatIsoDate,
  granularityFor,
  parseDateRange,
  parseTransactionFilter,
  resolveDateRange,
} from "@/lib/analytics/params";

/**
 * Date resolution is where an analytics bug hides best: wrong by one day, every
 * figure is wrong and nothing looks broken. `now` is injected so these assert
 * real dates rather than whatever today happens to be.
 */

// A Sunday, deliberately: week bucketing is ISO (Monday-start), so a Sunday
// "today" is the case where a naive implementation lands in the wrong week.
const NOW = new Date("2026-11-29T18:30:00.000Z");

describe("resolveDateRange", () => {
  it("resolves last 30 days inclusively — 30 days, not 31", () => {
    const range = resolveDateRange({ preset: "last30" }, NOW);
    expect(formatIsoDate(range.from!)).toBe("2026-10-31");
    expect(formatIsoDate(range.to!)).toBe("2026-11-29");
    const days = (range.to!.getTime() - range.from!.getTime()) / 86_400_000 + 1;
    expect(days).toBe(30);
  });

  it("resolves last 7 days inclusively", () => {
    const range = resolveDateRange({ preset: "last7" }, NOW);
    expect(formatIsoDate(range.from!)).toBe("2026-11-23");
    expect(formatIsoDate(range.to!)).toBe("2026-11-29");
  });

  it("resolves last 3 months by calendar month, not 90 days", () => {
    const range = resolveDateRange({ preset: "last3m" }, NOW);
    expect(formatIsoDate(range.from!)).toBe("2026-08-30");
    expect(formatIsoDate(range.to!)).toBe("2026-11-29");
  });

  it("resolves this year from January 1st", () => {
    const range = resolveDateRange({ preset: "ytd" }, NOW);
    expect(formatIsoDate(range.from!)).toBe("2026-01-01");
    expect(formatIsoDate(range.to!)).toBe("2026-11-29");
  });

  it("resolves last 12 months to the day after the same date last year", () => {
    const range = resolveDateRange({ preset: "last12m" }, NOW);
    expect(formatIsoDate(range.from!)).toBe("2025-11-30");
    expect(formatIsoDate(range.to!)).toBe("2026-11-29");
  });

  it("leaves all time unbounded rather than picking an arbitrary start", () => {
    const range = resolveDateRange({ preset: "all" }, NOW);
    expect(range.from).toBeNull();
    expect(range.to).toBeNull();
    expect(range.label).toBe("All time");
  });

  it("treats explicit dates with no preset as a custom range", () => {
    const range = resolveDateRange({ from: "2026-03-01", to: "2026-03-31" }, NOW);
    expect(range.preset).toBe("custom");
    expect(formatIsoDate(range.from!)).toBe("2026-03-01");
    expect(formatIsoDate(range.to!)).toBe("2026-03-31");
  });

  it("swaps a backwards custom range instead of returning nothing", () => {
    const range = resolveDateRange({ preset: "custom", from: "2026-03-31", to: "2026-03-01" }, NOW);
    expect(formatIsoDate(range.from!)).toBe("2026-03-01");
    expect(formatIsoDate(range.to!)).toBe("2026-03-31");
  });

  it("accepts a one-sided custom range", () => {
    const range = resolveDateRange({ preset: "custom", from: "2026-06-01" }, NOW);
    expect(formatIsoDate(range.from!)).toBe("2026-06-01");
    expect(range.to).toBeNull();
    expect(range.label).toContain("since");
  });

  it("is timezone-proof: a late-evening UTC instant does not roll the day", () => {
    const lateEvening = new Date("2026-11-29T23:59:59.000Z");
    expect(formatIsoDate(resolveDateRange({ preset: "last30" }, lateEvening).to!)).toBe(
      "2026-11-29",
    );
  });
});

describe("granularityFor", () => {
  it("buckets a week and a month by day, a quarter by week and a year by month", () => {
    expect(granularityFor(resolveDateRange({ preset: "last7" }, NOW))).toBe("day");
    expect(granularityFor(resolveDateRange({ preset: "last30" }, NOW))).toBe("day");
    expect(granularityFor(resolveDateRange({ preset: "last3m" }, NOW))).toBe("week");
    expect(granularityFor(resolveDateRange({ preset: "last12m" }, NOW))).toBe("month");
  });

  it("buckets an unbounded range by month rather than by day", () => {
    expect(granularityFor(resolveDateRange({ preset: "all" }, NOW))).toBe("month");
  });
});

describe("parseDateRange", () => {
  it("falls back to the default range for an unparseable query string", () => {
    const range = parseDateRange({ range: "nonsense", from: "not-a-date" }, NOW);
    expect(range.preset).toBe("last12m");
  });

  it("reads a custom range out of the URL", () => {
    const range = parseDateRange({ range: "custom", from: "2026-02-01", to: "2026-02-28" }, NOW);
    expect(range.preset).toBe("custom");
    expect(formatIsoDate(range.to!)).toBe("2026-02-28");
  });
});

describe("parseTransactionFilter", () => {
  it("reads the filters it knows and defaults the rest", () => {
    const filter = parseTransactionFilter({
      q: " avocado ",
      kind: "GROCERY",
      vendor: "vendor-1",
      min: "5",
      max: "50",
      sort: "amount_desc",
      page: "3",
    });
    expect(filter).toMatchObject({
      search: "avocado",
      kind: "GROCERY",
      vendorId: "vendor-1",
      minAmount: 5,
      maxAmount: 50,
      sort: "amount_desc",
      page: 3,
    });
  });

  it("drops only the invalid keys, keeping the valid ones", () => {
    const filter = parseTransactionFilter({ q: "milk", kind: "SOMETHING_ELSE", sort: "sideways" });
    expect(filter.search).toBe("milk");
    expect(filter.kind).toBeUndefined();
    expect(filter.sort).toBe("date_desc");
  });

  it("ignores a negative page and a negative amount rather than querying with them", () => {
    const filter = parseTransactionFilter({ page: "-2", min: "-10" });
    expect(filter.page).toBe(1);
    expect(filter.minAmount).toBeUndefined();
  });

  it("treats an empty search box as no search at all", () => {
    expect(parseTransactionFilter({ q: "   " }).search).toBeUndefined();
  });

  it("caps the page size so a hand-edited URL cannot ask for everything", () => {
    expect(parseTransactionFilter({ perPage: "100000" }).perPage).toBe(25);
  });
});
