/**
 * Unit normalization (spec §8.3).
 *
 * Receipts print quantities in whatever unit the store uses. To compare prices
 * across vendors we convert to one of three canonical units — grams,
 * millilitres, or a count of items — and keep the original alongside.
 *
 * Two hard rules:
 *   * An unrecognised unit yields null. We never guess a conversion, because a
 *     wrong conversion produces a confidently wrong price comparison.
 *   * Mass, volume and count never convert into each other.
 */

export type CanonicalUnitValue = "G" | "ML" | "EACH";

export type NormalizedQuantity = {
  quantity: number;
  unit: CanonicalUnitValue;
  /** True when no unit was printed and a count of items was assumed. */
  assumed: boolean;
};

type UnitDefinition = { canonical: CanonicalUnitValue; factor: number };

/** Factor converts one of the named unit into the canonical unit. */
const UNITS: Record<string, UnitDefinition> = {
  // Mass -> grams
  g: { canonical: "G", factor: 1 },
  gram: { canonical: "G", factor: 1 },
  grams: { canonical: "G", factor: 1 },
  gm: { canonical: "G", factor: 1 },
  gms: { canonical: "G", factor: 1 },
  mg: { canonical: "G", factor: 0.001 },
  kg: { canonical: "G", factor: 1000 },
  kgs: { canonical: "G", factor: 1000 },
  kilo: { canonical: "G", factor: 1000 },
  kilos: { canonical: "G", factor: 1000 },
  kilogram: { canonical: "G", factor: 1000 },
  kilograms: { canonical: "G", factor: 1000 },
  oz: { canonical: "G", factor: 28.349523125 },
  ounce: { canonical: "G", factor: 28.349523125 },
  ounces: { canonical: "G", factor: 28.349523125 },
  lb: { canonical: "G", factor: 453.59237 },
  lbs: { canonical: "G", factor: 453.59237 },
  pound: { canonical: "G", factor: 453.59237 },
  pounds: { canonical: "G", factor: 453.59237 },

  // Volume -> millilitres
  ml: { canonical: "ML", factor: 1 },
  milliliter: { canonical: "ML", factor: 1 },
  millilitre: { canonical: "ML", factor: 1 },
  cl: { canonical: "ML", factor: 10 },
  dl: { canonical: "ML", factor: 100 },
  l: { canonical: "ML", factor: 1000 },
  lt: { canonical: "ML", factor: 1000 },
  ltr: { canonical: "ML", factor: 1000 },
  liter: { canonical: "ML", factor: 1000 },
  liters: { canonical: "ML", factor: 1000 },
  litre: { canonical: "ML", factor: 1000 },
  litres: { canonical: "ML", factor: 1000 },
  floz: { canonical: "ML", factor: 29.5735295625 },
  gal: { canonical: "ML", factor: 3785.411784 },
  gallon: { canonical: "ML", factor: 3785.411784 },
  gallons: { canonical: "ML", factor: 3785.411784 },
  qt: { canonical: "ML", factor: 946.352946 },
  quart: { canonical: "ML", factor: 946.352946 },
  quarts: { canonical: "ML", factor: 946.352946 },
  pt: { canonical: "ML", factor: 473.176473 },
  pint: { canonical: "ML", factor: 473.176473 },
  pints: { canonical: "ML", factor: 473.176473 },
  cup: { canonical: "ML", factor: 236.5882365 },
  cups: { canonical: "ML", factor: 236.5882365 },
  tbsp: { canonical: "ML", factor: 14.78676478125 },
  tsp: { canonical: "ML", factor: 4.92892159375 },

  // Count -> items
  ea: { canonical: "EACH", factor: 1 },
  each: { canonical: "EACH", factor: 1 },
  ct: { canonical: "EACH", factor: 1 },
  count: { canonical: "EACH", factor: 1 },
  pc: { canonical: "EACH", factor: 1 },
  pcs: { canonical: "EACH", factor: 1 },
  piece: { canonical: "EACH", factor: 1 },
  pieces: { canonical: "EACH", factor: 1 },
  unit: { canonical: "EACH", factor: 1 },
  units: { canonical: "EACH", factor: 1 },
  item: { canonical: "EACH", factor: 1 },
  items: { canonical: "EACH", factor: 1 },
  pack: { canonical: "EACH", factor: 1 },
  pkg: { canonical: "EACH", factor: 1 },
  package: { canonical: "EACH", factor: 1 },
  bunch: { canonical: "EACH", factor: 1 },
  bag: { canonical: "EACH", factor: 1 },
  box: { canonical: "EACH", factor: 1 },
  bottle: { canonical: "EACH", factor: 1 },
  can: { canonical: "EACH", factor: 1 },
  jar: { canonical: "EACH", factor: 1 },
  dozen: { canonical: "EACH", factor: 12 },
  doz: { canonical: "EACH", factor: 12 },
  dz: { canonical: "EACH", factor: 12 },
  pair: { canonical: "EACH", factor: 2 },
};

/** Maps a printed unit string onto a known unit, or null if unrecognised. */
export function parseUnit(raw: string | null | undefined): UnitDefinition | null {
  if (!raw) return null;
  const cleaned = raw
    .toLowerCase()
    .normalize("NFKD")
    .replace(/[^a-z]/g, ""); // "fl. oz." -> "floz", "#" -> ""
  if (!cleaned) {
    // Bare "#" and "lb." style markers lose everything above; handle the
    // pound sign explicitly since US receipts use it for weighed items.
    return raw.trim() === "#" ? UNITS.lb : null;
  }
  return UNITS[cleaned] ?? null;
}

/**
 * Converts a printed quantity to canonical units.
 *
 * Returns null when the unit is unrecognised or the quantity is unusable, so
 * callers can store the original and leave the normalized columns empty.
 */
export function normalizeQuantity(
  quantity: number | null | undefined,
  unit: string | null | undefined,
): NormalizedQuantity | null {
  if (quantity === null || quantity === undefined) return null;
  if (!Number.isFinite(quantity) || quantity <= 0) return null;

  const parsed = parseUnit(unit);
  if (!parsed) {
    // No unit printed: a bare quantity on a receipt line is a count of items.
    // Flagged as assumed so the UI can show it as an assumption.
    const noUnitPrinted = unit === null || unit === undefined || unit.trim() === "";
    if (noUnitPrinted) return { quantity, unit: "EACH", assumed: true };
    return null;
  }

  return {
    quantity: quantity * parsed.factor,
    unit: parsed.canonical,
    assumed: false,
  };
}

/** Converts between two unit strings of the same dimension, else null. */
export function convert(
  quantity: number,
  fromUnit: string,
  toUnit: string,
): number | null {
  const from = parseUnit(fromUnit);
  const to = parseUnit(toUnit);
  if (!from || !to || from.canonical !== to.canonical) return null;
  return (quantity * from.factor) / to.factor;
}

/**
 * Price per single canonical unit (per gram, per millilitre, per item).
 *
 * This is the only figure safe to compare across vendors, and only within the
 * same canonical unit.
 */
export function normalizedUnitPrice(
  totalPrice: number | null | undefined,
  normalized: NormalizedQuantity | null,
): number | null {
  if (totalPrice === null || totalPrice === undefined) return null;
  if (!Number.isFinite(totalPrice) || totalPrice < 0) return null;
  if (!normalized || normalized.quantity <= 0) return null;
  return totalPrice / normalized.quantity;
}

/** Whether two canonical units may be compared at all. */
export function areComparable(
  a: CanonicalUnitValue | null | undefined,
  b: CanonicalUnitValue | null | undefined,
): boolean {
  return Boolean(a) && Boolean(b) && a === b;
}

/** Display helper: "$0.0042/g" is unreadable, "$4.20/kg" is not. */
export function formatUnitPrice(
  pricePerCanonicalUnit: number,
  unit: CanonicalUnitValue,
  currency = "USD",
): string {
  const scale: Record<CanonicalUnitValue, { factor: number; label: string }> = {
    G: { factor: 1000, label: "kg" },
    ML: { factor: 1000, label: "L" },
    EACH: { factor: 1, label: "item" },
  };
  const { factor, label } = scale[unit];
  const value = pricePerCanonicalUnit * factor;
  const formatted = new Intl.NumberFormat("en-US", {
    style: "currency",
    currency,
    maximumFractionDigits: 2,
  }).format(value);
  return `${formatted}/${label}`;
}
