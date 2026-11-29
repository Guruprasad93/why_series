/**
 * Display formatting.
 *
 * Centralized so a figure is never formatted two ways on two screens, and so
 * the small decisions that make money readable — where to compact, how many
 * decimals a per-gram price needs — are made once.
 */

export function formatMoney(amount: number, currency = "USD"): string {
  return new Intl.NumberFormat("en-US", {
    style: "currency",
    currency: currency.trim() || "USD",
  }).format(amount);
}

/** Compact form for stat tiles and axis ticks: $1,284 · $12.9K · $4.2M. */
export function formatMoneyCompact(amount: number, currency = "USD"): string {
  const magnitude = Math.abs(amount);
  // Zero is the axis origin: "$0.00" there is noise, and the tick labels on one
  // axis should read as one style.
  if (magnitude === 0) {
    return new Intl.NumberFormat("en-US", {
      style: "currency",
      currency: currency.trim() || "USD",
      maximumFractionDigits: 0,
    }).format(0);
  }
  if (magnitude >= 10_000) {
    return new Intl.NumberFormat("en-US", {
      style: "currency",
      currency: currency.trim() || "USD",
      notation: "compact",
      maximumFractionDigits: 1,
    }).format(amount);
  }
  return new Intl.NumberFormat("en-US", {
    style: "currency",
    currency: currency.trim() || "USD",
    maximumFractionDigits: magnitude >= 100 ? 0 : 2,
  }).format(amount);
}

/**
 * A per-unit price, with enough decimals to actually differ.
 *
 * A per-gram price is a small number — bananas are about $0.00064/g — so a
 * fixed two decimal places would render every grocery item as "$0.00". The
 * decimals follow the magnitude, keeping roughly three significant figures:
 * chicken breast at $0.0154/g against $0.0151/g is a 2% price difference, and
 * rounding both to $0.015 would hide exactly the comparison this figure exists
 * to make. (This is the display-side counterpart of the DECIMAL(18,10) column.)
 */
/**
 * A money axis tick, at one precision for the whole axis.
 *
 * The precision comes from the tick *step*, not from each value: ticks are
 * round numbers by construction, so a step of 10 wants whole dollars on every
 * tick — formatting each by its own magnitude put "$0" next to "$10.00".
 * Compacts above 10,000 so a long axis does not push the plot across.
 */
export function formatMoneyAxis(value: number, step: number, currency = "USD"): string {
  const code = currency.trim() || "USD";
  if (Math.abs(value) >= 10_000) {
    return new Intl.NumberFormat("en-US", {
      style: "currency",
      currency: code,
      notation: "compact",
      maximumFractionDigits: 1,
    }).format(value);
  }
  const decimals = step >= 1 ? 0 : step >= 0.1 ? 1 : 2;
  return new Intl.NumberFormat("en-US", {
    style: "currency",
    currency: code,
    minimumFractionDigits: decimals,
    maximumFractionDigits: decimals,
  }).format(value);
}

export function unitPriceDecimals(magnitude: number): number {
  const size = Math.abs(magnitude);
  if (size >= 1) return 2;
  if (size >= 0.1) return 3;
  if (size >= 0.01) return 4;
  if (size >= 0.001) return 5;
  return 6;
}

export function formatUnitPriceValue(price: number, unit: string): string {
  return `${formatUnitPriceFixed(price, unitPriceDecimals(price))}/${unit}`;
}

/**
 * A per-unit price at a chosen precision, without the unit suffix.
 *
 * Axis ticks need this: the decimals must come from the axis maximum and be the
 * same for every tick on it. Formatting each tick by its own magnitude put
 * "$0.000000" next to "$0.0100" on one axis, which reads as two different
 * scales.
 */
export function formatUnitPriceFixed(price: number, decimals: number): string {
  return new Intl.NumberFormat("en-US", {
    style: "currency",
    currency: "USD",
    minimumFractionDigits: decimals,
    maximumFractionDigits: decimals,
  }).format(price);
}

export function formatDate(date: Date | null | undefined): string {
  if (!date) return "—";
  return date.toLocaleDateString("en-US", {
    timeZone: "UTC",
    year: "numeric",
    month: "short",
    day: "numeric",
  });
}

export function formatDateShort(date: Date | null | undefined): string {
  if (!date) return "—";
  return date.toLocaleDateString("en-US", { timeZone: "UTC", month: "short", day: "numeric" });
}

export function formatIsoAsShort(iso: string): string {
  return formatDateShort(new Date(`${iso}T00:00:00Z`));
}

export function formatCount(value: number): string {
  return new Intl.NumberFormat("en-US").format(value);
}

export function formatPercent(value: number, decimals = 0): string {
  return `${value >= 0 ? "" : "−"}${Math.abs(value).toFixed(decimals)}%`;
}

/** A quantity as printed, with its unit if there was one. */
export function formatQuantity(quantity: number | null, unit: string | null): string {
  if (quantity === null) return unit ? `— ${unit}` : "—";
  const trimmed = Number.isInteger(quantity) ? String(quantity) : String(Number(quantity.toFixed(4)));
  return unit ? `${trimmed} ${unit}` : trimmed;
}
