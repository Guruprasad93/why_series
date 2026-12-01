import type { RawReceiptExtraction } from "./schema";

/**
 * Turns a validated-but-loose model response into the canonical shape the rest
 * of the app uses, and reports what it could not read.
 *
 * Nothing here invents a value. When a number or date cannot be read, the
 * field becomes null and a warning says so, which surfaces on the review
 * screen instead of being silently rounded to zero or to today.
 */

export type NormalizedLineItem = {
  originalDescription: string;
  quantity: number | null;
  unit: string | null;
  unitPrice: number | null;
  totalPrice: number | null;
  discount: number | null;
  category: string | null;
  brand: string | null;
  confidence: number | null;
};

export type NormalizedExtraction = {
  vendorName: string | null;
  storeLocation: string | null;
  /** ISO YYYY-MM-DD, or null if the receipt showed no readable date. */
  purchaseDate: string | null;
  /** Exactly what the model returned, kept when it could not be parsed. */
  purchaseDateRaw: string | null;
  purchaseTime: string | null;
  currency: string | null;
  subtotal: number | null;
  tax: number | null;
  discount: number | null;
  tip: number | null;
  totalAmount: number | null;
  kind: "GROCERY" | "RESTAURANT" | null;
  direction: "PURCHASE" | "REFUND";
  lineItems: NormalizedLineItem[];
  lowConfidenceFields: string[];
  notes: string | null;
  /** Problems worth a human's attention. Never fatal. */
  warnings: string[];
};

/**
 * Reads a money/quantity value the way receipts print them.
 *
 * Handles "$1,234.56", "(3.49)" and "3.49-" (both credits), and stray spaces.
 * Returns null — never 0 — for anything it cannot read, because a wrong zero
 * silently corrupts every total downstream.
 */
export function toNumber(value: unknown): number | null {
  if (typeof value === "number") return Number.isFinite(value) ? value : null;
  if (typeof value !== "string") return null;

  let text = value.trim();
  if (text === "") return null;

  let negative = false;
  if (/^\(.*\)$/.test(text)) {
    negative = true;
    text = text.slice(1, -1);
  }
  if (text.endsWith("-")) {
    negative = true;
    text = text.slice(0, -1);
  }
  if (text.startsWith("-")) {
    negative = true;
    text = text.slice(1);
  }

  // Strip currency symbols, codes, thousands separators and spaces.
  text = text.replace(/[^\d.,]/g, "");
  // "1.234,56" (European) vs "1,234.56": whichever separator is last is decimal.
  const lastComma = text.lastIndexOf(",");
  const lastDot = text.lastIndexOf(".");
  if (lastComma > lastDot) {
    text = text.replace(/\./g, "").replace(",", ".");
  } else {
    text = text.replace(/,/g, "");
  }

  if (!/^\d*\.?\d+$/.test(text)) return null;
  const parsed = Number.parseFloat(text);
  if (!Number.isFinite(parsed)) return null;
  return negative ? -parsed : parsed;
}

function toText(value: unknown): string | null {
  if (typeof value !== "string") return null;
  const trimmed = value.trim();
  return trimmed === "" ? null : trimmed;
}

function isRealDate(year: number, month: number, day: number): boolean {
  if (month < 1 || month > 12 || day < 1 || day > 31) return false;
  const date = new Date(Date.UTC(year, month - 1, day));
  return (
    date.getUTCFullYear() === year &&
    date.getUTCMonth() === month - 1 &&
    date.getUTCDate() === day
  );
}

const iso = (y: number, m: number, d: number) =>
  `${y.toString().padStart(4, "0")}-${m.toString().padStart(2, "0")}-${d.toString().padStart(2, "0")}`;

/**
 * Parses a printed date to ISO.
 *
 * `01/02/2026` is genuinely ambiguous. Where the components cannot settle it,
 * month-first is assumed (these are US receipts) **and a warning is raised**,
 * so the reviewer is told rather than quietly trusting a coin flip.
 */
export function parsePurchaseDate(
  value: string | null,
): { date: string | null; warning: string | null } {
  if (!value) return { date: null, warning: null };
  const text = value.trim();

  const isoMatch = /^(\d{4})-(\d{1,2})-(\d{1,2})$/.exec(text);
  if (isoMatch) {
    const [, y, m, d] = isoMatch.map(Number) as unknown as [string, number, number, number];
    return isRealDate(y, m, d)
      ? { date: iso(y, m, d), warning: null }
      : { date: null, warning: `Purchase date "${text}" is not a real date` };
  }

  const slash = /^(\d{1,2})[/.-](\d{1,2})[/.-](\d{2}|\d{4})$/.exec(text);
  if (slash) {
    const first = Number(slash[1]);
    const second = Number(slash[2]);
    let year = Number(slash[3]);
    if (year < 100) year += year < 70 ? 2000 : 1900;

    let month = first;
    let day = second;
    let warning: string | null = null;

    if (first > 12 && second <= 12) {
      month = second;
      day = first;
    } else if (first <= 12 && second <= 12 && first !== second) {
      warning = `Purchase date "${text}" is ambiguous; read as month/day (${iso(year, first, second)}). Please confirm.`;
    }

    if (!isRealDate(year, month, day)) {
      return { date: null, warning: `Purchase date "${text}" is not a real date` };
    }
    return { date: iso(year, month, day), warning };
  }

  return { date: null, warning: `Purchase date "${text}" could not be understood` };
}

function parseTime(value: string | null): string | null {
  if (!value) return null;
  const match = /^(\d{1,2}):(\d{2})(?::\d{2})?\s*([ap]\.?m\.?)?$/i.exec(value.trim());
  if (!match) return null;
  let hour = Number(match[1]);
  const minute = Number(match[2]);
  const meridiem = match[3]?.toLowerCase().replace(/\./g, "");
  if (meridiem === "pm" && hour < 12) hour += 12;
  if (meridiem === "am" && hour === 12) hour = 0;
  if (hour > 23 || minute > 59) return null;
  return `${hour.toString().padStart(2, "0")}:${minute.toString().padStart(2, "0")}`;
}

/** Tolerance for the totals cross-check, in currency units. */
const TOTALS_TOLERANCE = 0.02;

export function normalizeExtraction(raw: RawReceiptExtraction): NormalizedExtraction {
  const warnings: string[] = [];

  const numberField = (value: unknown, label: string): number | null => {
    const parsed = toNumber(value);
    if (parsed === null && typeof value === "string" && value.trim() !== "") {
      warnings.push(`Could not read ${label} ("${value.trim()}")`);
    }
    return parsed;
  };

  const purchaseDateRaw = toText(raw.purchaseDate);
  const { date: purchaseDate, warning: dateWarning } = parsePurchaseDate(purchaseDateRaw);
  if (dateWarning) warnings.push(dateWarning);
  if (!purchaseDate) {
    warnings.push("No purchase date was extracted — it must be set before approval");
  }

  const lineItems: NormalizedLineItem[] = raw.lineItems.map((item, index) => {
    const confidence = toNumber(item.confidence);
    return {
      originalDescription: item.originalItemName.trim(),
      quantity: numberField(item.quantity, `quantity on line ${index + 1}`),
      unit: toText(item.unit),
      unitPrice: numberField(item.unitPrice, `unit price on line ${index + 1}`),
      totalPrice: numberField(item.totalPrice, `price on line ${index + 1}`),
      discount: numberField(item.discount, `discount on line ${index + 1}`),
      category: toText(item.category),
      brand: toText(item.brand),
      confidence: confidence === null ? null : Math.min(1, Math.max(0, confidence)),
    };
  });

  if (lineItems.length === 0) {
    warnings.push("No line items were extracted from this receipt");
  }
  const missingPrices = lineItems.filter((item) => item.totalPrice === null).length;
  if (missingPrices > 0) {
    warnings.push(
      `${missingPrices} line item${missingPrices === 1 ? "" : "s"} have no price and need review`,
    );
  }

  const subtotal = numberField(raw.subtotal, "subtotal");
  const tax = numberField(raw.tax, "tax");
  const discount = numberField(raw.discount, "discount");
  const tip = numberField(raw.tip, "tip");
  const totalAmount = numberField(raw.totalAmount, "total amount");

  if (totalAmount === null) {
    warnings.push("No total amount was extracted — it must be set before approval");
  }

  // Arithmetic cross-check: catches a misread digit, a missed line or a
  // double-counted discount — errors a model's own confidence score misses.
  //
  // Receipts disagree about whether the printed subtotal is already net of
  // discounts, and about whether a coupon appears as a line, as a transaction
  // total, or both. So every reasonable reading is tried and a warning is
  // raised only when none of them reconciles; otherwise the check would cry
  // wolf on perfectly good extractions.
  if (totalAmount !== null && lineItems.every((item) => item.totalPrice !== null)) {
    const itemsSum = lineItems.reduce((sum, item) => sum + (item.totalPrice ?? 0), 0);
    const bases = subtotal === null ? [itemsSum] : [subtotal, itemsSum];
    const candidates: number[] = [];
    for (const base of bases) {
      candidates.push(base + (tax ?? 0) + (tip ?? 0));
      if (discount !== null) candidates.push(base + (tax ?? 0) + (tip ?? 0) - discount);
    }

    const closest = candidates.reduce((best, candidate) =>
      Math.abs(candidate - totalAmount) < Math.abs(best - totalAmount) ? candidate : best,
    );
    if (Math.abs(closest - totalAmount) > TOTALS_TOLERANCE) {
      warnings.push(
        `The figures do not reconcile: line items${
          subtotal === null ? "" : "/subtotal"
        } plus tax and tip come to about ${closest.toFixed(2)}, but the total reads ${totalAmount.toFixed(2)} — check for a missed line, a double-counted discount or a misread figure`,
      );
    }

    // A printed subtotal that does not match the line items is its own signal.
    if (subtotal !== null) {
      const matchesSubtotal =
        Math.abs(itemsSum - subtotal) <= TOTALS_TOLERANCE ||
        (discount !== null && Math.abs(itemsSum - discount - subtotal) <= TOTALS_TOLERANCE);
      if (!matchesSubtotal) {
        warnings.push(
          `Line items come to ${itemsSum.toFixed(2)} but the printed subtotal is ${subtotal.toFixed(2)} — a line may be missing or misread`,
        );
      }
    }
  }

  const currency = toText(raw.currency);
  if (currency && !/^[A-Za-z]{3}$/.test(currency)) {
    warnings.push(`Currency "${currency}" is not a 3-letter code`);
  }

  return {
    vendorName: toText(raw.vendorName),
    storeLocation: toText(raw.storeLocation),
    purchaseDate,
    purchaseDateRaw,
    purchaseTime: parseTime(toText(raw.purchaseTime)),
    currency: currency ? currency.toUpperCase() : null,
    subtotal,
    tax,
    discount,
    tip,
    totalAmount,
    kind: raw.transactionType ?? null,
    direction: raw.direction ?? "PURCHASE",
    lineItems,
    lowConfidenceFields: raw.lowConfidenceFields ?? [],
    notes: toText(raw.notes),
    warnings,
  };
}
