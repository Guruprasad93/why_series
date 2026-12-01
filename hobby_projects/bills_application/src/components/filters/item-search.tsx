"use client";

import { usePathname, useRouter, useSearchParams } from "next/navigation";
import { useEffect, useState, useTransition } from "react";
import { Search } from "lucide-react";

/** Debounced product search, with the term kept in the URL. */
export function ItemSearch({
  search,
  placeholder = "Search products and printed descriptions…",
}: {
  search: string;
  placeholder?: string;
}) {
  const router = useRouter();
  const pathname = usePathname();
  const searchParams = useSearchParams();
  const [, startTransition] = useTransition();
  const [term, setTerm] = useState(search);

  // Adjusted during render rather than in an effect, which would render the
  // stale value first and then immediately re-render.
  const [committed, setCommitted] = useState(search);
  if (search !== committed) {
    setCommitted(search);
    setTerm(search);
  }

  useEffect(() => {
    if (term === search) return;
    const timer = setTimeout(() => {
      const params = new URLSearchParams(searchParams.toString());
      if (term) params.set("q", term);
      else params.delete("q");
      params.delete("page");
      startTransition(() => {
        router.push(`${pathname}${params.size > 0 ? `?${params}` : ""}`);
      });
    }, 350);
    return () => clearTimeout(timer);
    // `searchParams` and `router` change identity on every push; the term and
    // the committed search are the real inputs here.
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [term, search]);

  return (
    <div className="relative max-w-md">
      <Search
        aria-hidden
        className="text-muted-foreground pointer-events-none absolute top-1/2 left-2.5 size-4 -translate-y-1/2"
      />
      <input
        type="search"
        value={term}
        onChange={(event) => setTerm(event.target.value)}
        placeholder={placeholder}
        aria-label={placeholder}
        className="border-border bg-background w-full rounded-md border py-1.5 pr-2.5 pl-8 text-sm"
      />
    </div>
  );
}
