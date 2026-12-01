"use client";

import { usePathname, useRouter, useSearchParams } from "next/navigation";
import { useState, useTransition } from "react";

import { DATE_PRESETS, type DatePreset } from "@/lib/analytics/params";
import { cn } from "@/lib/cn";

/**
 * The date filter, in one row above the figures it governs.
 *
 * The range lives in the URL, not in component state, so a filtered view can be
 * bookmarked or shared and a back-button press restores it. The presets are
 * names, not dates — the server resolves them, so "last 30 days" cannot mean
 * one thing in the browser's timezone and another in the query.
 */

const PRESET_ORDER: DatePreset[] = ["last7", "last30", "last3m", "last12m", "ytd", "all"];

export function DateRangeFilter({
  preset,
  from,
  to,
  resolvedLabel,
}: {
  preset: DatePreset | "custom";
  from: string | null;
  to: string | null;
  resolvedLabel: string;
}) {
  const router = useRouter();
  const pathname = usePathname();
  const searchParams = useSearchParams();
  const [pending, startTransition] = useTransition();
  const [showCustom, setShowCustom] = useState(preset === "custom");
  const [customFrom, setCustomFrom] = useState(from ?? "");
  const [customTo, setCustomTo] = useState(to ?? "");

  const navigate = (mutate: (params: URLSearchParams) => void) => {
    const params = new URLSearchParams(searchParams.toString());
    mutate(params);
    // Any filter change invalidates the page cursor.
    params.delete("page");
    startTransition(() => {
      router.push(`${pathname}${params.size > 0 ? `?${params}` : ""}`);
    });
  };

  const choosePreset = (next: DatePreset) => {
    setShowCustom(false);
    navigate((params) => {
      params.delete("from");
      params.delete("to");
      if (next === "last12m") params.delete("range");
      else params.set("range", next);
    });
  };

  const applyCustom = () => {
    if (!customFrom && !customTo) return;
    navigate((params) => {
      params.set("range", "custom");
      if (customFrom) params.set("from", customFrom);
      else params.delete("from");
      if (customTo) params.set("to", customTo);
      else params.delete("to");
    });
  };

  return (
    <div className="flex flex-col gap-2">
      <div className="flex flex-wrap items-center gap-1.5">
        {PRESET_ORDER.map((option) => (
          <button
            key={option}
            type="button"
            onClick={() => choosePreset(option)}
            aria-pressed={preset === option}
            className={cn(
              "rounded-md border px-2.5 py-1 text-xs transition-colors",
              preset === option
                ? "border-accent bg-accent text-accent-foreground font-medium"
                : "border-border text-muted-foreground hover:bg-surface-muted hover:text-foreground",
            )}
          >
            {DATE_PRESETS[option]}
          </button>
        ))}
        <button
          type="button"
          onClick={() => setShowCustom((open) => !open)}
          aria-pressed={preset === "custom"}
          aria-expanded={showCustom}
          className={cn(
            "rounded-md border px-2.5 py-1 text-xs transition-colors",
            preset === "custom"
              ? "border-accent bg-accent text-accent-foreground font-medium"
              : "border-border text-muted-foreground hover:bg-surface-muted hover:text-foreground",
          )}
        >
          Custom
        </button>
        <span
          className={cn(
            "text-muted-foreground ml-1 text-xs",
            pending && "animate-pulse",
          )}
        >
          {resolvedLabel}
        </span>
      </div>

      {showCustom ? (
        <div className="border-border bg-surface flex flex-wrap items-end gap-2 rounded-md border p-2.5">
          <label className="flex flex-col gap-1 text-xs">
            <span className="text-muted-foreground">From</span>
            <input
              type="date"
              value={customFrom}
              max={customTo || undefined}
              onChange={(event) => setCustomFrom(event.target.value)}
              className="border-border bg-background rounded-md border px-2 py-1 text-sm"
            />
          </label>
          <label className="flex flex-col gap-1 text-xs">
            <span className="text-muted-foreground">To</span>
            <input
              type="date"
              value={customTo}
              min={customFrom || undefined}
              onChange={(event) => setCustomTo(event.target.value)}
              className="border-border bg-background rounded-md border px-2 py-1 text-sm"
            />
          </label>
          <button
            type="button"
            onClick={applyCustom}
            disabled={!customFrom && !customTo}
            className="bg-accent text-accent-foreground rounded-md px-3 py-1.5 text-xs font-medium hover:opacity-90 disabled:opacity-50"
          >
            Apply
          </button>
        </div>
      ) : null}
    </div>
  );
}
