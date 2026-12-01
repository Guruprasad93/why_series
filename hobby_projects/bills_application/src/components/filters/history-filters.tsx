"use client";

import { usePathname, useRouter, useSearchParams } from "next/navigation";
import { useEffect, useState, useTransition } from "react";
import { Search, X } from "lucide-react";

/**
 * Search and filters for the purchase history (spec §13).
 *
 * All state lives in the URL. The text box is debounced so typing doesn't fire
 * a query per keystroke, but it still submits on Enter for anyone who types
 * faster than the delay.
 */

const SORT_LABELS = {
  date_desc: "Newest first",
  date_asc: "Oldest first",
  amount_desc: "Largest first",
  amount_asc: "Smallest first",
} as const;

export function HistoryFilters({
  search,
  kind,
  direction,
  vendorId,
  categoryId,
  minAmount,
  maxAmount,
  sort,
  vendors,
  categories,
}: {
  search: string;
  kind: string;
  direction: string;
  vendorId: string;
  categoryId: string;
  minAmount: string;
  maxAmount: string;
  sort: keyof typeof SORT_LABELS;
  vendors: Array<{ id: string; name: string }>;
  categories: Array<{ id: string; name: string }>;
}) {
  const router = useRouter();
  const pathname = usePathname();
  const searchParams = useSearchParams();
  const [, startTransition] = useTransition();
  const [term, setTerm] = useState(search);

  // Keep the box in step when the URL changes from elsewhere (back button,
  // "clear all") without fighting the user mid-keystroke. Adjusted during
  // render rather than in an effect: an effect would render the stale value
  // first and then immediately re-render.
  const [committed, setCommitted] = useState(search);
  if (search !== committed) {
    setCommitted(search);
    setTerm(search);
  }

  const push = (mutate: (params: URLSearchParams) => void) => {
    const params = new URLSearchParams(searchParams.toString());
    mutate(params);
    params.delete("page");
    startTransition(() => {
      router.push(`${pathname}${params.size > 0 ? `?${params}` : ""}`);
    });
  };

  const setParam = (key: string, value: string) => {
    push((params) => {
      if (value) params.set(key, value);
      else params.delete(key);
    });
  };

  useEffect(() => {
    if (term === search) return;
    const timer = setTimeout(() => setParam("q", term), 350);
    return () => clearTimeout(timer);
    // setParam closes over router/searchParams, which change on every push;
    // the term and the committed search are what should retrigger this.
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [term, search]);

  const activeCount = [search, kind, direction, vendorId, categoryId, minAmount, maxAmount].filter(
    Boolean,
  ).length;

  const selectClass =
    "border-border bg-background rounded-md border px-2 py-1.5 text-sm text-foreground";

  return (
    <div className="flex flex-col gap-2.5">
      <div className="flex flex-wrap items-center gap-2">
        <div className="relative min-w-56 flex-1">
          <Search
            aria-hidden
            className="text-muted-foreground pointer-events-none absolute top-1/2 left-2.5 size-4 -translate-y-1/2"
          />
          <input
            type="search"
            value={term}
            onChange={(event) => setTerm(event.target.value)}
            onKeyDown={(event) => {
              if (event.key === "Enter") setParam("q", term);
            }}
            placeholder="Search vendors and items…"
            aria-label="Search vendors and items"
            className="border-border bg-background w-full rounded-md border py-1.5 pr-2.5 pl-8 text-sm"
          />
        </div>

        <select
          value={kind}
          onChange={(event) => setParam("kind", event.target.value)}
          aria-label="Receipt type"
          className={selectClass}
        >
          <option value="">All types</option>
          <option value="GROCERY">Grocery</option>
          <option value="RESTAURANT">Restaurant</option>
        </select>

        <select
          value={vendorId}
          onChange={(event) => setParam("vendor", event.target.value)}
          aria-label="Vendor"
          className={selectClass}
        >
          <option value="">All vendors</option>
          {vendors.map((vendor) => (
            <option key={vendor.id} value={vendor.id}>
              {vendor.name}
            </option>
          ))}
        </select>

        {categories.length > 0 ? (
          <select
            value={categoryId}
            onChange={(event) => setParam("category", event.target.value)}
            aria-label="Category"
            className={selectClass}
          >
            <option value="">All categories</option>
            {categories.map((category) => (
              <option key={category.id} value={category.id}>
                {category.name}
              </option>
            ))}
          </select>
        ) : null}

        <select
          value={sort}
          onChange={(event) => setParam("sort", event.target.value)}
          aria-label="Sort order"
          className={selectClass}
        >
          {Object.entries(SORT_LABELS).map(([value, label]) => (
            <option key={value} value={value}>
              {label}
            </option>
          ))}
        </select>
      </div>

      <div className="flex flex-wrap items-center gap-2">
        <select
          value={direction}
          onChange={(event) => setParam("direction", event.target.value)}
          aria-label="Purchases or refunds"
          className={selectClass}
        >
          <option value="">Purchases and refunds</option>
          <option value="PURCHASE">Purchases only</option>
          <option value="REFUND">Refunds only</option>
        </select>

        <label className="text-muted-foreground flex items-center gap-1.5 text-xs">
          Total
          <input
            type="number"
            min={0}
            step="0.01"
            inputMode="decimal"
            defaultValue={minAmount}
            onBlur={(event) => setParam("min", event.target.value)}
            placeholder="min"
            aria-label="Minimum total"
            className="border-border bg-background w-20 rounded-md border px-2 py-1 text-sm"
          />
          to
          <input
            type="number"
            min={0}
            step="0.01"
            inputMode="decimal"
            defaultValue={maxAmount}
            onBlur={(event) => setParam("max", event.target.value)}
            placeholder="max"
            aria-label="Maximum total"
            className="border-border bg-background w-20 rounded-md border px-2 py-1 text-sm"
          />
        </label>

        {activeCount > 0 ? (
          <button
            type="button"
            onClick={() =>
              push((params) => {
                for (const key of ["q", "kind", "direction", "vendor", "category", "min", "max"]) {
                  params.delete(key);
                }
              })
            }
            className="text-muted-foreground hover:text-foreground flex items-center gap-1 text-xs underline"
          >
            <X aria-hidden className="size-3" />
            Clear {activeCount} filter{activeCount === 1 ? "" : "s"}
          </button>
        ) : null}
      </div>
    </div>
  );
}
