import { formatMoney } from "@/lib/format";

/**
 * One whole split into a few parts, read at a glance (spec §4.1: grocery
 * versus restaurant expenditure).
 *
 * A segmented bar, not a donut or a pie: it answers "how does this split" in
 * one mark, and the parts' own figures sit in the legend beside it rather than
 * being read off a circle.
 *
 * Specs this follows: 28px tall and no more, each part its own block with 4px
 * corners and a 2px surface gap between them (white doing the separating, never
 * a stroke), the share printed inside at the leading edge where it fits, and a
 * legend naming the parts in block order. On-fill text is near-black against
 * every palette slot — it clears 4.5:1 on all of them in both modes, where
 * white clears 3:1 on none.
 */

export type Segment = {
  key: string;
  label: string;
  value: number;
  color: string;
};

/** Print a share inside a block only when the block is wide enough for it. */
const MIN_PERCENT_FOR_INLINE_LABEL = 12;

export function SegmentedBar({
  segments,
  currency = "USD",
  emptyMessage = "Nothing to show yet.",
}: {
  segments: Segment[];
  currency?: string;
  emptyMessage?: string;
}) {
  // Negative parts have no meaning in a part-to-whole split; a refund-heavy
  // category is reported in the legend, not drawn as a block.
  const drawable = segments.filter((segment) => segment.value > 0);
  const whole = drawable.reduce((sum, segment) => sum + segment.value, 0);

  if (whole <= 0) {
    return <p className="text-muted-foreground px-1 py-4 text-sm">{emptyMessage}</p>;
  }

  return (
    <div>
      <div className="flex h-7 w-full gap-[2px]" role="img" aria-label={ariaLabel(segments, whole, currency)}>
        {drawable.map((segment) => {
          const share = (segment.value / whole) * 100;
          return (
            <div
              key={segment.key}
              className="flex min-w-0 items-center overflow-hidden rounded-[4px] px-1.5"
              style={{ width: `${share}%`, backgroundColor: segment.color }}
            >
              {share >= MIN_PERCENT_FOR_INLINE_LABEL ? (
                <span className="text-[11px] font-medium text-[#191919]">{Math.round(share)}%</span>
              ) : null}
            </div>
          );
        })}
      </div>

      <ul className="mt-2.5 flex flex-wrap gap-x-4 gap-y-1">
        {segments.map((segment) => (
          <li key={segment.key} className="flex items-center gap-1.5 text-sm">
            <span
              aria-hidden
              className="inline-block size-2.5 shrink-0 rounded-[2px]"
              style={{ backgroundColor: segment.color }}
            />
            <span>{segment.label}</span>
            <span className="font-medium tabular-nums">
              {formatMoney(segment.value, currency)}
            </span>
          </li>
        ))}
      </ul>
    </div>
  );
}

function ariaLabel(segments: Segment[], whole: number, currency: string): string {
  return segments
    .map(
      (segment) =>
        `${segment.label} ${formatMoney(segment.value, currency)}` +
        (segment.value > 0 ? `, ${Math.round((segment.value / whole) * 100)}%` : ""),
    )
    .join("; ");
}
