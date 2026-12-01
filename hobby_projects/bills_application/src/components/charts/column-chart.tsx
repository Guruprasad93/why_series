"use client";

import { useId, useState } from "react";

import { makeYScale, niceTicks } from "@/components/charts/scale";
import { formatMoney, formatMoneyAxis, formatMoneyCompact } from "@/lib/format";

/**
 * Spend per period — one series, so one hue and no legend: the heading already
 * says what is plotted.
 *
 * Empty periods are drawn as real zeros rather than skipped. A month with no
 * receipts is information, and closing the gap would misstate the trend's shape.
 */

export type Column = {
  label: string;
  value: number;
  /** Shown in the tooltip under the value. */
  detail?: string;
};

const WIDTH = 760;
const HEIGHT = 240;
const PAD = { top: 18, right: 12, bottom: 28, left: 52 };
const MAX_BAR = 24;
const GAP = 2;

export function ColumnChart({
  columns,
  currency = "USD",
  ariaLabel,
}: {
  columns: Column[];
  currency?: string;
  ariaLabel: string;
}) {
  const [active, setActive] = useState<number | null>(null);
  const clipId = useId();

  if (columns.length === 0) {
    return (
      <p className="text-muted-foreground px-1 py-8 text-center text-sm">
        Nothing in this period.
      </p>
    );
  }

  const plotLeft = PAD.left;
  const plotRight = WIDTH - PAD.right;
  const plotTop = PAD.top;
  const plotBottom = HEIGHT - PAD.bottom;

  const values = columns.map((column) => column.value);
  const ticks = niceTicks(Math.max(...values), Math.min(...values));
  // One precision for the whole axis, from the step between ticks.
  const tickStep = ticks.values.length > 1 ? ticks.values[1] - ticks.values[0] : 1;
  const y = makeYScale(ticks, plotTop, plotBottom);
  const zeroY = y(0);

  const band = (plotRight - plotLeft) / columns.length;
  const barWidth = Math.max(2, Math.min(MAX_BAR, band - GAP));
  const peak = values.indexOf(Math.max(...values));

  // Label every nth tick label on a crowded axis rather than overlapping them.
  const labelStride = Math.ceil((columns.length * 46) / (plotRight - plotLeft));

  return (
    <div className="relative">
      <svg
        viewBox={`0 0 ${WIDTH} ${HEIGHT}`}
        className="h-auto w-full"
        role="img"
        aria-label={ariaLabel}
        onMouseLeave={() => setActive(null)}
      >
        <defs>
          <clipPath id={clipId}>
            <rect x={plotLeft} y={plotTop - 8} width={plotRight - plotLeft} height={plotBottom - plotTop + 8} />
          </clipPath>
        </defs>

        {/* Gridlines and y ticks: hairline, solid, recessive. */}
        {ticks.values.map((tick) => (
          <g key={tick}>
            <line
              x1={plotLeft}
              x2={plotRight}
              y1={y(tick)}
              y2={y(tick)}
              stroke="var(--viz-grid)"
              strokeWidth={1}
            />
            <text
              x={plotLeft - 8}
              y={y(tick)}
              textAnchor="end"
              dominantBaseline="middle"
              className="fill-[var(--muted-foreground)] text-[10px] tabular-nums"
            >
              {formatMoneyAxis(tick, tickStep, currency)}
            </text>
          </g>
        ))}

        <g clipPath={`url(#${clipId})`}>
          {columns.map((column, index) => {
            const center = plotLeft + band * index + band / 2;
            const x = center - barWidth / 2;
            const top = Math.min(y(column.value), zeroY);
            const height = Math.abs(zeroY - y(column.value));
            const isActive = active === index;
            return (
              <g key={`${column.label}-${index}`}>
                {/* Hit target spans the whole band, not just the bar: a 3px
                    column is impossible to hover accurately. */}
                <rect
                  x={plotLeft + band * index}
                  y={plotTop - 8}
                  width={band}
                  height={plotBottom - plotTop + 8}
                  fill="transparent"
                  onMouseEnter={() => setActive(index)}
                  onFocus={() => setActive(index)}
                  onBlur={() => setActive(null)}
                  tabIndex={0}
                  role="graphics-symbol"
                  aria-label={`${column.label}: ${formatMoney(column.value, currency)}`}
                  className="cursor-default focus:outline-none"
                />
                {height > 0 ? (
                  <rect
                    x={x}
                    y={top}
                    width={barWidth}
                    height={Math.max(height, 1)}
                    rx={Math.min(4, barWidth / 2)}
                    fill="var(--viz-1)"
                    opacity={active === null || isActive ? 1 : 0.45}
                    className="pointer-events-none transition-opacity"
                  />
                ) : null}
                {/* Square the baseline end: the rounded rect rounds both. */}
                {height > 4 ? (
                  <rect
                    x={x}
                    y={column.value >= 0 ? zeroY - 4 : zeroY}
                    width={barWidth}
                    height={4}
                    fill="var(--viz-1)"
                    opacity={active === null || isActive ? 1 : 0.45}
                    className="pointer-events-none transition-opacity"
                  />
                ) : null}
              </g>
            );
          })}
        </g>

        {/* Baseline sits above the bars so it reads as the axis. */}
        <line
          x1={plotLeft}
          x2={plotRight}
          y1={zeroY}
          y2={zeroY}
          stroke="var(--viz-grid)"
          strokeWidth={1}
        />

        {/* One direct label — the peak. A number on every column goes unread. */}
        {values[peak] > 0 ? (
          <text
            x={plotLeft + band * peak + band / 2}
            y={y(values[peak]) - 6}
            textAnchor="middle"
            className="fill-[var(--foreground)] text-[10px] font-medium tabular-nums"
          >
            {formatMoneyCompact(values[peak], currency)}
          </text>
        ) : null}

        {columns.map((column, index) =>
          index % labelStride === 0 ? (
            <text
              key={`tick-${column.label}-${index}`}
              x={plotLeft + band * index + band / 2}
              y={plotBottom + 16}
              textAnchor="middle"
              className="fill-[var(--muted-foreground)] text-[10px]"
            >
              {column.label}
            </text>
          ) : null,
        )}
      </svg>

      {active !== null ? (
        <div
          className="border-border bg-surface pointer-events-none absolute top-0 z-10 -translate-x-1/2 rounded-md border px-2.5 py-1.5 text-xs shadow-sm"
          style={{
            left: `${((PAD.left + band * active + band / 2) / WIDTH) * 100}%`,
          }}
        >
          <p className="text-muted-foreground">{columns[active].label}</p>
          <p className="font-medium tabular-nums">
            {formatMoney(columns[active].value, currency)}
          </p>
          {columns[active].detail ? (
            <p className="text-muted-foreground">{columns[active].detail}</p>
          ) : null}
        </div>
      ) : null}
    </div>
  );
}
