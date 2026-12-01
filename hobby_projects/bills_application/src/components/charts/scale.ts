/**
 * Axis maths shared by the charts.
 *
 * Kept out of the components so the tick choice is testable: an axis that
 * invents its own numbers ("0, 7.33, 14.67") is harder to read than one that
 * rounds to a clean step, and that choice is arithmetic, not taste.
 */

/** The next 1 / 2 / 5 × 10ⁿ step at or above `rough`. */
export function niceStep(rough: number): number {
  if (!Number.isFinite(rough) || rough <= 0) return 1;
  const magnitude = 10 ** Math.floor(Math.log10(rough));
  const normalized = rough / magnitude;
  const step = normalized <= 1 ? 1 : normalized <= 2 ? 2 : normalized <= 5 ? 5 : 10;
  return step * magnitude;
}

export type Ticks = { max: number; min: number; values: number[] };

/**
 * Tick values covering [0, max] (or [min, max] when values go negative, as a
 * refund-heavy period can).
 */
export function niceTicks(max: number, min = 0, target = 4): Ticks {
  const safeMax = Number.isFinite(max) ? max : 0;
  const safeMin = Number.isFinite(min) ? Math.min(min, 0) : 0;
  if (safeMax <= 0 && safeMin >= 0) return { max: 1, min: 0, values: [0, 1] };

  const step = niceStep((safeMax - safeMin) / Math.max(1, target));
  const top = Math.ceil(safeMax / step) * step;
  const bottom = Math.floor(safeMin / step) * step;

  const values: number[] = [];
  // Float steps accumulate error; derive each tick from an index instead.
  const count = Math.round((top - bottom) / step);
  for (let index = 0; index <= count && index <= 20; index += 1) {
    values.push(Number((bottom + index * step).toPrecision(12)));
  }
  return { max: top, min: bottom, values };
}

/** Linear mapping from a value to a y coordinate, y growing downward. */
export function makeYScale(ticks: Ticks, top: number, bottom: number) {
  const span = ticks.max - ticks.min || 1;
  return (value: number) => bottom - ((value - ticks.min) / span) * (bottom - top);
}
