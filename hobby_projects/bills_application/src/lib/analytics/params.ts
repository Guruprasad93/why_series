import { z } from "zod";

/**
 * Shared, validated parameters for every analytics query (spec §13, §14).
 *
 * Two rules this module exists to enforce:
 *
 * 1. **Relative dates are resolved server-side.** "Last 30 days" becomes two
 *    concrete dates here, never in SQL and never in the browser, so the same
 *    question asked twice in one request gets one answer, and so the resolved
 *    range can be shown to the user next to the number it produced.
 * 2. **Everything is UTC.** `Transaction.purchaseDate` is a SQL `DATE` with no
 *    timezone — the day printed on the receipt. Doing the arithmetic in local
 *    time would shift a purchase into the previous day for anyone west of
 *    Greenwich, so dates are built and formatted in UTC throughout.
 */

/** The filters spec §4.1 asks for, plus "this year" and "all time". */
export const DATE_PRESETS = {
  last7: "Last 7 days",
  last30: "Last 30 days",
  last3m: "Last 3 months",
  last12m: "Last 12 months",
  ytd: "This year",
  all: "All time",
} as const;

export type DatePreset = keyof typeof DATE_PRESETS;

const isoDate = z
  .string()
  .regex(/^\d{4}-\d{2}-\d{2}$/, "must be YYYY-MM-DD")
  .refine((value) => !Number.isNaN(Date.parse(`${value}T00:00:00Z`)), "not a real date");

export const dateRangeSchema = z.object({
  preset: z
    .enum(["last7", "last30", "last3m", "last12m", "ytd", "all", "custom"])
    .default("last12m"),
  from: isoDate.optional(),
  to: isoDate.optional(),
});

export type DateRangeInput = z.input<typeof dateRangeSchema>;

export type ResolvedRange = {
  /** Inclusive. Null means unbounded — the user asked for all time. */
  from: Date | null;
  /** Inclusive. */
  to: Date | null;
  preset: DatePreset | "custom";
  /** What to print beside the figures, so a number is never shown bare. */
  label: string;
};

/** Midnight UTC on the given day. */
export function utcDay(year: number, month: number, day: number): Date {
  return new Date(Date.UTC(year, month, day));
}

/** `YYYY-MM-DD` for a Date, read in UTC. */
export function formatIsoDate(date: Date): string {
  return date.toISOString().slice(0, 10);
}

function parseIsoDate(value: string): Date {
  return new Date(`${value}T00:00:00.000Z`);
}

function todayUtc(now: Date): Date {
  return utcDay(now.getUTCFullYear(), now.getUTCMonth(), now.getUTCDate());
}

function prettyDate(date: Date): string {
  return date.toLocaleDateString("en-US", {
    timeZone: "UTC",
    year: "numeric",
    month: "short",
    day: "numeric",
  });
}

/**
 * Turns a preset or an explicit pair into two concrete inclusive dates.
 *
 * `now` is injectable so the resolution is testable without freezing clocks.
 */
export function resolveDateRange(input: DateRangeInput = {}, now = new Date()): ResolvedRange {
  const parsed = dateRangeSchema.parse(input);
  const today = todayUtc(now);

  // Explicit dates with no named preset mean a custom range — otherwise the
  // schema's default preset would silently discard the dates the user typed.
  const explicitlyCustom =
    parsed.preset === "custom" || (input.preset === undefined && (parsed.from || parsed.to));

  if (explicitlyCustom) {
    const from = parsed.from ? parseIsoDate(parsed.from) : null;
    const to = parsed.to ? parseIsoDate(parsed.to) : null;
    // A backwards range is a user slip, not an error worth a 500: swap it.
    const [lo, hi] = from && to && from > to ? [to, from] : [from, to];
    return {
      from: lo,
      to: hi,
      preset: "custom",
      label:
        lo && hi
          ? `${prettyDate(lo)} – ${prettyDate(hi)}`
          : lo
            ? `since ${prettyDate(lo)}`
            : hi
              ? `up to ${prettyDate(hi)}`
              : "All time",
    };
  }

  switch (parsed.preset) {
    case "last7":
      return {
        from: new Date(today.getTime() - 6 * 86_400_000),
        to: today,
        preset: "last7",
        label: DATE_PRESETS.last7,
      };
    case "last30":
      return {
        from: new Date(today.getTime() - 29 * 86_400_000),
        to: today,
        preset: "last30",
        label: DATE_PRESETS.last30,
      };
    case "last3m":
      return {
        // Three calendar months back, not 90 days: "last 3 months" on the
        // 31st of a month should not land mid-month.
        from: utcDay(today.getUTCFullYear(), today.getUTCMonth() - 3, today.getUTCDate() + 1),
        to: today,
        preset: "last3m",
        label: DATE_PRESETS.last3m,
      };
    case "last12m":
      return {
        from: utcDay(today.getUTCFullYear() - 1, today.getUTCMonth(), today.getUTCDate() + 1),
        to: today,
        preset: "last12m",
        label: DATE_PRESETS.last12m,
      };
    case "ytd":
      return {
        from: utcDay(today.getUTCFullYear(), 0, 1),
        to: today,
        preset: "ytd",
        label: DATE_PRESETS.ytd,
      };
    case "all":
    default:
      return { from: null, to: null, preset: "all", label: DATE_PRESETS.all };
  }
}

/**
 * The period a trend is bucketed into.
 *
 * Chosen from the range's own length rather than asked of the user: a 30-day
 * range as 12 monthly bars is one bar, and three years by day is 1,000 of them.
 */
export type Granularity = "day" | "week" | "month";

export function granularityFor(range: ResolvedRange, fallbackDays = 365): Granularity {
  // Thresholds, not preferences: 30 daily bars read fine, 365 do not, and a
  // 7-day range bucketed by week is one bar.
  const days =
    range.from && range.to
      ? Math.round((range.to.getTime() - range.from.getTime()) / 86_400_000) + 1
      : fallbackDays;
  if (days <= 45) return "day";
  if (days <= 180) return "week";
  return "month";
}

/** Filters for the purchase-history search (spec §13). */
export const transactionFilterSchema = z.object({
  /** Matches the printed vendor name or any line-item description. */
  search: z.string().trim().max(200).optional(),
  kind: z.enum(["GROCERY", "RESTAURANT"]).optional(),
  direction: z.enum(["PURCHASE", "REFUND"]).optional(),
  vendorId: z.string().min(1).optional(),
  categoryId: z.string().min(1).optional(),
  minAmount: z.number().nonnegative().optional(),
  maxAmount: z.number().nonnegative().optional(),
  sort: z.enum(["date_desc", "date_asc", "amount_desc", "amount_asc"]).default("date_desc"),
  page: z.number().int().min(1).default(1),
  perPage: z.number().int().min(1).max(100).default(25),
});

export type TransactionFilter = z.infer<typeof transactionFilterSchema>;
export type TransactionFilterInput = z.input<typeof transactionFilterSchema>;

/**
 * Reads filters out of a URL's query string.
 *
 * Anything unparseable falls back to the default rather than erroring — a
 * hand-edited or stale URL should show the default view, not a crash.
 */
export function parseTransactionFilter(
  searchParams: Record<string, string | string[] | undefined>,
): TransactionFilter {
  const one = (key: string): string | undefined => {
    const value = searchParams[key];
    const text = Array.isArray(value) ? value[0] : value;
    return text?.trim() ? text.trim() : undefined;
  };
  const num = (key: string): number | undefined => {
    const text = one(key);
    if (text === undefined) return undefined;
    const value = Number(text);
    return Number.isFinite(value) && value >= 0 ? value : undefined;
  };

  const candidate = {
    search: one("q"),
    kind: one("kind"),
    direction: one("direction"),
    vendorId: one("vendor"),
    categoryId: one("category"),
    minAmount: num("min"),
    maxAmount: num("max"),
    sort: one("sort"),
    page: num("page") ?? 1,
    perPage: num("perPage"),
  };

  const parsed = transactionFilterSchema.safeParse(candidate);
  if (parsed.success) return parsed.data;
  // Drop only the offending keys, keep the rest.
  const bad = new Set(parsed.error.issues.map((issue) => String(issue.path[0])));
  const cleaned = Object.fromEntries(
    Object.entries(candidate).filter(([key]) => !bad.has(key)),
  );
  return transactionFilterSchema.parse(cleaned);
}

export function parseDateRange(
  searchParams: Record<string, string | string[] | undefined>,
  now = new Date(),
): ResolvedRange {
  const one = (key: string): string | undefined => {
    const value = searchParams[key];
    const text = Array.isArray(value) ? value[0] : value;
    return text?.trim() ? text.trim() : undefined;
  };
  const candidate = { preset: one("range"), from: one("from"), to: one("to") };
  const parsed = dateRangeSchema.safeParse(candidate);
  if (!parsed.success) return resolveDateRange({}, now);
  return resolveDateRange(parsed.data, now);
}
