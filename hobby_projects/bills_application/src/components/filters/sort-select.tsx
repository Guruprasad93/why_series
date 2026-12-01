"use client";

import { usePathname, useRouter, useSearchParams } from "next/navigation";
import { useTransition } from "react";

/**
 * Sort control for the item and vendor tables (spec §18: tables with sorting
 * and filtering).
 *
 * The chosen key goes in the URL and the *server* does the ordering, from a
 * closed set of SQL fragments. Sorting in the browser would only reorder the
 * rows already fetched, which silently lies as soon as a list is truncated.
 */
export function SortSelect({
  value,
  options,
  label,
  param = "sort",
}: {
  value: string;
  options: Array<{ value: string; label: string }>;
  label: string;
  param?: string;
}) {
  const router = useRouter();
  const pathname = usePathname();
  const searchParams = useSearchParams();
  const [pending, startTransition] = useTransition();

  return (
    <label className="text-muted-foreground flex items-center gap-1.5 text-xs">
      {label}
      <select
        value={value}
        disabled={pending}
        onChange={(event) => {
          const params = new URLSearchParams(searchParams.toString());
          if (event.target.value === options[0].value) params.delete(param);
          else params.set(param, event.target.value);
          params.delete("page");
          startTransition(() => {
            router.push(`${pathname}${params.size > 0 ? `?${params}` : ""}`);
          });
        }}
        className="border-border bg-background text-foreground rounded-md border px-2 py-1.5 text-sm"
      >
        {options.map((option) => (
          <option key={option.value} value={option.value}>
            {option.label}
          </option>
        ))}
      </select>
    </label>
  );
}
