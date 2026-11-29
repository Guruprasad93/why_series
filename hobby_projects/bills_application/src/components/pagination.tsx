"use client";

import { usePathname, useRouter, useSearchParams } from "next/navigation";
import { ChevronLeft, ChevronRight } from "lucide-react";

import { formatCount } from "@/lib/format";

/**
 * Page controls that preserve every other filter in the URL.
 *
 * Offset paging, not a cursor: the sort order is user-chosen and the result
 * sets here are small, so the simpler thing is also the correct one.
 */
export function Pagination({
  page,
  pageCount,
  total,
}: {
  page: number;
  pageCount: number;
  total: number;
}) {
  const router = useRouter();
  const pathname = usePathname();
  const searchParams = useSearchParams();

  if (pageCount <= 1) return null;

  const go = (next: number) => {
    const params = new URLSearchParams(searchParams.toString());
    if (next <= 1) params.delete("page");
    else params.set("page", String(next));
    router.push(`${pathname}${params.size > 0 ? `?${params}` : ""}`);
  };

  const button =
    "border-border text-muted-foreground hover:bg-surface-muted hover:text-foreground flex items-center gap-1 rounded-md border px-2.5 py-1.5 text-sm disabled:cursor-not-allowed disabled:opacity-40";

  return (
    <nav
      aria-label="Pagination"
      className="mt-3 flex flex-wrap items-center justify-between gap-2"
    >
      <p className="text-muted-foreground text-xs">
        Page {page} of {pageCount} · {formatCount(total)} total
      </p>
      <div className="flex items-center gap-2">
        <button type="button" onClick={() => go(page - 1)} disabled={page <= 1} className={button}>
          <ChevronLeft aria-hidden className="size-4" />
          Previous
        </button>
        <button
          type="button"
          onClick={() => go(page + 1)}
          disabled={page >= pageCount}
          className={button}
        >
          Next
          <ChevronRight aria-hidden className="size-4" />
        </button>
      </div>
    </nav>
  );
}
