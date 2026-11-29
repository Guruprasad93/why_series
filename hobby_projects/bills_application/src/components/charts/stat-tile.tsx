import type { ReactNode } from "react";

/**
 * A headline number.
 *
 * Deliberately not a chart: a single value reads faster as a figure than as a
 * one-bar bar chart. Proportional figures, not `tabular-nums` — at this size
 * tabular digits make a number like "121" look loose. Tabular is for columns.
 */
export function StatTile({
  label,
  value,
  hint,
  tone = "default",
}: {
  label: string;
  value: string;
  hint?: ReactNode;
  tone?: "default" | "muted";
}) {
  return (
    <div className="border-border bg-surface rounded-lg border px-4 py-3">
      <dt className="text-muted-foreground text-xs">{label}</dt>
      <dd
        className={`mt-1 text-2xl font-semibold ${
          tone === "muted" ? "text-muted-foreground" : ""
        }`}
      >
        {value}
      </dd>
      {hint ? <p className="text-muted-foreground mt-1 text-xs">{hint}</p> : null}
    </div>
  );
}

/** The one number a screen leads with. Exactly one per view. */
export function HeroFigure({
  label,
  value,
  hint,
}: {
  label: string;
  value: string;
  hint?: ReactNode;
}) {
  return (
    <div className="border-border bg-surface rounded-lg border px-5 py-4">
      <p className="text-muted-foreground text-xs">{label}</p>
      <p className="mt-1 text-5xl leading-none font-semibold tracking-tight">{value}</p>
      {hint ? <p className="text-muted-foreground mt-2 text-xs">{hint}</p> : null}
    </div>
  );
}
