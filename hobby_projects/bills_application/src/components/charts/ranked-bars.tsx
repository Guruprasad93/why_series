import Link from "next/link";

import { formatMoney } from "@/lib/format";

/**
 * Part-to-whole as ranked horizontal bars, largest first.
 *
 * Not a pie or a donut: bars share one baseline, so close values can actually
 * be told apart and ranked. One hue — the bars encode magnitude, not identity,
 * so colouring each row differently would imply a distinction that isn't there.
 *
 * Every value is printed beside its bar, which is also what discharges the
 * light-mode contrast relief: the figures do not depend on reading the colour.
 */

export type RankedRow = {
  key: string;
  label: string;
  value: number;
  /** Secondary text under the label. */
  meta?: string;
  href?: string;
};

export function RankedBars({
  rows,
  currency = "USD",
  emptyMessage = "Nothing to show yet.",
  maxRows,
}: {
  rows: RankedRow[];
  currency?: string;
  emptyMessage?: string;
  maxRows?: number;
}) {
  if (rows.length === 0) {
    return <p className="text-muted-foreground px-1 py-6 text-sm">{emptyMessage}</p>;
  }

  const shown = maxRows ? rows.slice(0, maxRows) : rows;
  const hidden = rows.length - shown.length;
  // Scale against the largest absolute value so a refund-dominated row still
  // draws something and the widest bar fills the track.
  const peak = Math.max(...rows.map((row) => Math.abs(row.value)), 0.01);

  return (
    <div>
      <ul className="flex flex-col gap-2.5">
        {shown.map((row) => {
          const width = Math.max(1, (Math.abs(row.value) / peak) * 100);
          return (
            <li key={row.key} className="grid grid-cols-[minmax(0,1fr)_auto] items-baseline gap-x-3">
              <div className="min-w-0">
                <p className="truncate text-sm" title={row.label}>
                  {row.href ? (
                    <Link href={row.href} className="hover:text-accent hover:underline">
                      {row.label}
                    </Link>
                  ) : (
                    row.label
                  )}
                </p>
                {row.meta ? (
                  <p className="text-muted-foreground truncate text-xs">{row.meta}</p>
                ) : null}
              </div>
              <p className="text-sm font-medium tabular-nums">
                {formatMoney(row.value, currency)}
              </p>
              <div
                className="bg-surface-muted col-span-2 h-2.5 overflow-hidden rounded-r-[4px]"
                aria-hidden
              >
                <div
                  className="h-full rounded-r-[4px]"
                  style={{
                    width: `${width}%`,
                    backgroundColor: row.value < 0 ? "var(--danger)" : "var(--viz-1)",
                  }}
                />
              </div>
            </li>
          );
        })}
      </ul>
      {hidden > 0 ? (
        <p className="text-muted-foreground mt-3 text-xs">
          and {hidden} more
        </p>
      ) : null}
    </div>
  );
}
