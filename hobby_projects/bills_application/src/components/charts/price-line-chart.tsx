"use client";

import { useState } from "react";

import { makeYScale, niceTicks } from "@/components/charts/scale";
import {
  formatIsoAsShort,
  formatUnitPriceFixed,
  formatUnitPriceValue,
  unitPriceDecimals,
} from "@/lib/format";

/**
 * Per-unit price over time, one line per vendor (spec §15).
 *
 * Hover is per marker rather than a crosshair: purchases are sparse and land on
 * different dates for different vendors, so a shared vertical readout would
 * invent values for the series that have no observation that day.
 *
 * Identity never rests on colour alone — a legend is always present, series are
 * direct-labelled where they separate at the right edge, and the table view
 * below carries every value. That is also what discharges the light-mode
 * contrast relief on slots 2–5.
 */

export type LineSeries = {
  key: string;
  name: string;
  points: Array<{ date: string; unitPrice: number }>;
};

const WIDTH = 760;
const HEIGHT = 260;
const PAD = { top: 20, right: 96, bottom: 30, left: 62 };
/** Assigned in fixed order, never cycled. A sixth series folds into the table. */
const SERIES_COLORS = [
  "var(--viz-1)",
  "var(--viz-2)",
  "var(--viz-3)",
  "var(--viz-4)",
  "var(--viz-5)",
] as const;
export const MAX_PLOTTED_SERIES = SERIES_COLORS.length;

export function PriceLineChart({
  series,
  unitLabel,
}: {
  series: LineSeries[];
  unitLabel: string;
}) {
  const [active, setActive] = useState<{ seriesIndex: number; pointIndex: number } | null>(null);

  const plotted = series.slice(0, MAX_PLOTTED_SERIES);
  const overflow = series.length - plotted.length;
  const allPoints = plotted.flatMap((entry) => entry.points);

  if (allPoints.length === 0) {
    return <p className="text-muted-foreground py-8 text-center text-sm">No prices to plot.</p>;
  }

  const plotLeft = PAD.left;
  const plotRight = WIDTH - PAD.right;
  const plotTop = PAD.top;
  const plotBottom = HEIGHT - PAD.bottom;

  const times = allPoints.map((point) => Date.parse(`${point.date}T00:00:00Z`));
  const minTime = Math.min(...times);
  const maxTime = Math.max(...times);
  const prices = allPoints.map((point) => point.unitPrice);
  const ticks = niceTicks(Math.max(...prices), 0, 4);
  // One precision for the whole axis, taken from its maximum — not from each
  // tick's own magnitude, which would mix "$0.000000" with "$0.0100".
  const tickDecimals = unitPriceDecimals(ticks.max);
  const y = makeYScale(ticks, plotTop, plotBottom);
  // A single date has no span: centre it rather than dividing by zero.
  const x = (time: number) =>
    maxTime === minTime
      ? (plotLeft + plotRight) / 2
      : plotLeft + ((time - minTime) / (maxTime - minTime)) * (plotRight - plotLeft);

  const endPoints = plotted.map((entry, index) => {
    const last = entry.points[entry.points.length - 1];
    return { index, y: last ? y(last.unitPrice) : null, x: last ? x(Date.parse(`${last.date}T00:00:00Z`)) : null };
  });
  // Stacking converging end-labels detaches them from their lines; fall back to
  // the legend when they would collide.
  const ys = endPoints.map((entry) => entry.y).filter((value): value is number => value !== null);
  const labelsCollide =
    plotted.length > 4 ||
    ys.some((a, i) => ys.some((b, j) => i !== j && Math.abs(a - b) < 13));

  const activePoint =
    active && plotted[active.seriesIndex]?.points[active.pointIndex]
      ? {
          series: plotted[active.seriesIndex],
          point: plotted[active.seriesIndex].points[active.pointIndex],
          color: SERIES_COLORS[active.seriesIndex],
        }
      : null;

  return (
    <div>
      <div className="relative">
        <svg
          viewBox={`0 0 ${WIDTH} ${HEIGHT}`}
          className="h-auto w-full"
          role="img"
          aria-label={`Price per ${unitLabel} over time, ${plotted.length} vendor${
            plotted.length === 1 ? "" : "s"
          }`}
          onMouseLeave={() => setActive(null)}
        >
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
                {formatUnitPriceFixed(tick, tickDecimals)}
              </text>
            </g>
          ))}

          <text
            x={plotLeft - 8}
            y={plotTop - 10}
            textAnchor="end"
            className="fill-[var(--muted-foreground)] text-[10px]"
          >
            per {unitLabel}
          </text>

          {plotted.map((entry, seriesIndex) => {
            const color = SERIES_COLORS[seriesIndex];
            const path = entry.points
              .map(
                (point, pointIndex) =>
                  `${pointIndex === 0 ? "M" : "L"} ${x(
                    Date.parse(`${point.date}T00:00:00Z`),
                  ).toFixed(2)} ${y(point.unitPrice).toFixed(2)}`,
              )
              .join(" ");
            const dimmed = active !== null && active.seriesIndex !== seriesIndex;
            return (
              <g key={entry.key} opacity={dimmed ? 0.3 : 1} className="transition-opacity">
                {entry.points.length > 1 ? (
                  <path
                    d={path}
                    fill="none"
                    stroke={color}
                    strokeWidth={2}
                    strokeLinecap="round"
                    strokeLinejoin="round"
                  />
                ) : null}
                {entry.points.map((point, pointIndex) => {
                  const cx = x(Date.parse(`${point.date}T00:00:00Z`));
                  const cy = y(point.unitPrice);
                  const isActive =
                    active?.seriesIndex === seriesIndex && active?.pointIndex === pointIndex;
                  return (
                    <g key={`${point.date}-${pointIndex}`}>
                      {/* The 2px surface ring keeps overlapping markers legible
                          and is part of the hit target. */}
                      <circle cx={cx} cy={cy} r={isActive ? 6 : 4} fill={color} stroke="var(--surface)" strokeWidth={2} />
                      <circle
                        cx={cx}
                        cy={cy}
                        r={12}
                        fill="transparent"
                        tabIndex={0}
                        role="graphics-symbol"
                        aria-label={`${entry.name}, ${formatIsoAsShort(point.date)}: ${formatUnitPriceValue(point.unitPrice, unitLabel)}`}
                        onMouseEnter={() => setActive({ seriesIndex, pointIndex })}
                        onFocus={() => setActive({ seriesIndex, pointIndex })}
                        onBlur={() => setActive(null)}
                        className="cursor-default focus:outline-none"
                      />
                    </g>
                  );
                })}
                {!labelsCollide && endPoints[seriesIndex].x !== null ? (
                  <text
                    x={endPoints[seriesIndex].x! + 10}
                    y={endPoints[seriesIndex].y!}
                    dominantBaseline="middle"
                    className="fill-[var(--foreground)] text-[10px]"
                  >
                    {entry.name.length > 14 ? `${entry.name.slice(0, 13)}…` : entry.name}
                  </text>
                ) : null}
              </g>
            );
          })}

          <line
            x1={plotLeft}
            x2={plotRight}
            y1={plotBottom}
            y2={plotBottom}
            stroke="var(--viz-grid)"
            strokeWidth={1}
          />
          <text
            x={plotLeft}
            y={plotBottom + 16}
            className="fill-[var(--muted-foreground)] text-[10px]"
          >
            {formatIsoAsShort(new Date(minTime).toISOString().slice(0, 10))}
          </text>
          {maxTime !== minTime ? (
            <text
              x={plotRight}
              y={plotBottom + 16}
              textAnchor="end"
              className="fill-[var(--muted-foreground)] text-[10px]"
            >
              {formatIsoAsShort(new Date(maxTime).toISOString().slice(0, 10))}
            </text>
          ) : null}
        </svg>

        {activePoint ? (
          <div className="border-border bg-surface pointer-events-none absolute top-0 left-0 rounded-md border px-2.5 py-1.5 text-xs shadow-sm">
            <p className="flex items-center gap-1.5">
              <span
                aria-hidden
                className="inline-block size-2 rounded-full"
                style={{ backgroundColor: activePoint.color }}
              />
              <span className="font-medium">{activePoint.series.name}</span>
            </p>
            <p className="text-muted-foreground">{formatIsoAsShort(activePoint.point.date)}</p>
            <p className="font-medium tabular-nums">
              {formatUnitPriceValue(activePoint.point.unitPrice, unitLabel)}
            </p>
          </div>
        ) : null}
      </div>

      {/* Legend: always present for two or more series. */}
      {plotted.length > 1 ? (
        <ul className="mt-3 flex flex-wrap gap-x-4 gap-y-1.5">
          {plotted.map((entry, index) => (
            <li key={entry.key} className="flex items-center gap-1.5 text-xs">
              <span
                aria-hidden
                className="inline-block h-0.5 w-4 rounded-full"
                style={{ backgroundColor: SERIES_COLORS[index] }}
              />
              {entry.name}
              <span className="text-muted-foreground tabular-nums">
                ({entry.points.length})
              </span>
            </li>
          ))}
        </ul>
      ) : null}

      {overflow > 0 ? (
        <p className="text-muted-foreground mt-2 text-xs">
          {overflow} further vendor{overflow === 1 ? "" : "s"} not plotted — every observation is in
          the table below.
        </p>
      ) : null}
    </div>
  );
}
