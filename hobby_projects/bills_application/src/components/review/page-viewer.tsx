"use client";

import { useState } from "react";
import { ChevronLeft, ChevronRight, ZoomIn, ZoomOut } from "lucide-react";

import { cn } from "@/lib/cn";

/**
 * Left panel of the review screen: the original receipt.
 *
 * Pages are fetched through `/api/receipts/[id]/pages/[index]`, which checks
 * ownership and redirects to a short-lived signed URL — the storage objects
 * themselves stay private.
 *
 * PDFs render in an <iframe> (the browser's own viewer); images get zoom and
 * drag-to-pan, because reading a 2 MB photo of a faded receipt at fit-width is
 * exactly the situation this screen exists for.
 */
export function PageViewer({
  receiptId,
  pages,
}: {
  receiptId: string;
  pages: Array<{ pageIndex: number; mimeType: string; originalFilename: string | null }>;
}) {
  const [current, setCurrent] = useState(0);
  const [zoom, setZoom] = useState(1);
  const page = pages[current];

  if (!page) {
    return (
      <div className="border-border bg-surface text-muted-foreground rounded-lg border p-6 text-sm">
        This receipt has no pages.
      </div>
    );
  }

  const source = `/api/receipts/${receiptId}/pages/${page.pageIndex}`;
  const isPdf = page.mimeType === "application/pdf";

  return (
    <div className="border-border bg-surface flex flex-col overflow-hidden rounded-lg border">
      <div className="border-border flex items-center justify-between gap-2 border-b px-3 py-2">
        <div className="flex items-center gap-1">
          <button
            type="button"
            onClick={() => setCurrent((index) => Math.max(0, index - 1))}
            disabled={current === 0}
            aria-label="Previous page"
            className="hover:bg-surface-muted rounded p-1.5 disabled:opacity-40"
          >
            <ChevronLeft aria-hidden className="size-4" />
          </button>
          <span className="text-muted-foreground min-w-20 text-center text-xs tabular-nums">
            Page {current + 1} of {pages.length}
          </span>
          <button
            type="button"
            onClick={() => setCurrent((index) => Math.min(pages.length - 1, index + 1))}
            disabled={current === pages.length - 1}
            aria-label="Next page"
            className="hover:bg-surface-muted rounded p-1.5 disabled:opacity-40"
          >
            <ChevronRight aria-hidden className="size-4" />
          </button>
        </div>

        {!isPdf && (
          <div className="flex items-center gap-1">
            <button
              type="button"
              onClick={() => setZoom((value) => Math.max(0.5, value - 0.25))}
              aria-label="Zoom out"
              className="hover:bg-surface-muted rounded p-1.5"
            >
              <ZoomOut aria-hidden className="size-4" />
            </button>
            <span className="text-muted-foreground w-12 text-center text-xs tabular-nums">
              {Math.round(zoom * 100)}%
            </span>
            <button
              type="button"
              onClick={() => setZoom((value) => Math.min(4, value + 0.25))}
              aria-label="Zoom in"
              className="hover:bg-surface-muted rounded p-1.5"
            >
              <ZoomIn aria-hidden className="size-4" />
            </button>
          </div>
        )}
      </div>

      <div
        className={cn(
          "bg-surface-muted min-h-100 overflow-auto",
          !isPdf && zoom > 1 && "cursor-grab",
        )}
      >
        {isPdf ? (
          <iframe
            src={source}
            title={page.originalFilename ?? `Page ${current + 1}`}
            className="h-[70vh] w-full border-0"
          />
        ) : (
          /* eslint-disable-next-line @next/next/no-img-element -- signed URL behind our own API route, not a static asset */
          <img
            src={source}
            alt={page.originalFilename ?? `Receipt page ${current + 1}`}
            style={{ width: `${zoom * 100}%` }}
            className="block max-w-none"
          />
        )}
      </div>

      {pages.length > 1 && (
        <div className="border-border flex gap-1.5 overflow-x-auto border-t px-3 py-2">
          {pages.map((item, index) => (
            <button
              key={item.pageIndex}
              type="button"
              onClick={() => setCurrent(index)}
              className={cn(
                "shrink-0 rounded px-2 py-1 text-xs tabular-nums",
                index === current
                  ? "bg-accent text-accent-foreground"
                  : "bg-surface-muted text-muted-foreground hover:text-foreground",
              )}
            >
              {index + 1}
            </button>
          ))}
        </div>
      )}
    </div>
  );
}
