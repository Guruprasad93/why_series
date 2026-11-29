"use client";

import Link from "next/link";
import { useCallback, useRef, useState } from "react";
import { FileText, Loader2, Trash2, Upload as UploadIcon } from "lucide-react";

import { cn } from "@/lib/cn";

/**
 * Receipt upload.
 *
 * Files go straight from the browser to storage using per-object signed URLs,
 * so a 15 MB phone photo never passes through a serverless function. Then
 * extraction is kicked off and the receipt's status is polled.
 *
 * All the files selected here belong to ONE receipt — that is the whole point
 * of the multi-page support, so the wording says so repeatedly.
 */

const ACCEPTED = ".jpg,.jpeg,.png,.webp,.heic,.heif,.pdf,image/*,application/pdf";
const MAX_FILE_BYTES = 20 * 1024 * 1024;
const MAX_PAGES = 20;

type Stage = "choosing" | "uploading" | "extracting" | "done" | "failed";

type Page = {
  id: string;
  file: File;
  previewUrl: string | null;
};

type StatusResponse = {
  status: string;
  failureReason: string | null;
  latestRun: {
    status: string;
    providerName: string;
    modelName: string;
    errorDetails: string | null;
    latencyMs: number | null;
    extraction: ExtractionSummary | null;
  } | null;
};

type ExtractionSummary = {
  vendorName: string | null;
  purchaseDate: string | null;
  currency: string | null;
  totalAmount: number | null;
  lineItems: Array<{ originalDescription: string; totalPrice: number | null }>;
  warnings: string[];
};

async function sha256Hex(file: File): Promise<string> {
  const digest = await crypto.subtle.digest("SHA-256", await file.arrayBuffer());
  return Array.from(new Uint8Array(digest))
    .map((byte) => byte.toString(16).padStart(2, "0"))
    .join("");
}

function isPreviewable(file: File): boolean {
  // Browsers cannot render HEIC or PDF in an <img>; those get an icon instead.
  return ["image/jpeg", "image/png", "image/webp"].includes(file.type);
}

export function UploadClient() {
  const [pages, setPages] = useState<Page[]>([]);
  const [stage, setStage] = useState<Stage>("choosing");
  const [message, setMessage] = useState<string | null>(null);
  const [duplicateWarning, setDuplicateWarning] = useState<string | null>(null);
  const [rejections, setRejections] = useState<string[]>([]);
  const [result, setResult] = useState<ExtractionSummary | null>(null);
  const [receiptId, setReceiptId] = useState<string | null>(null);
  const [dragging, setDragging] = useState(false);
  const inputRef = useRef<HTMLInputElement>(null);

  const addFiles = useCallback((incoming: FileList | File[]) => {
    const rejected: string[] = [];
    const accepted: Page[] = [];

    for (const file of Array.from(incoming)) {
      if (file.size === 0) {
        rejected.push(`${file.name}: the file is empty`);
        continue;
      }
      if (file.size > MAX_FILE_BYTES) {
        rejected.push(`${file.name}: ${(file.size / 1024 / 1024).toFixed(1)} MB exceeds the 20 MB limit`);
        continue;
      }
      accepted.push({
        id: `${file.name}-${file.size}-${file.lastModified}-${Math.random().toString(36).slice(2, 7)}`,
        file,
        previewUrl: isPreviewable(file) ? URL.createObjectURL(file) : null,
      });
    }

    setRejections(rejected);
    setPages((current) => {
      const combined = [...current, ...accepted];
      if (combined.length > MAX_PAGES) {
        setRejections((r) => [...r, `Only ${MAX_PAGES} pages can belong to one receipt`]);
        return combined.slice(0, MAX_PAGES);
      }
      return combined;
    });
  }, []);

  function removePage(id: string) {
    setPages((current) => {
      const page = current.find((item) => item.id === id);
      if (page?.previewUrl) URL.revokeObjectURL(page.previewUrl);
      return current.filter((item) => item.id !== id);
    });
  }

  function reset() {
    for (const page of pages) {
      if (page.previewUrl) URL.revokeObjectURL(page.previewUrl);
    }
    setPages([]);
    setStage("choosing");
    setMessage(null);
    setDuplicateWarning(null);
    setRejections([]);
    setResult(null);
    setReceiptId(null);
  }

  async function submit() {
    if (pages.length === 0) return;
    setStage("uploading");
    setMessage("Preparing upload…");
    setRejections([]);

    try {
      const described = await Promise.all(
        pages.map(async (page) => ({
          filename: page.file.name,
          byteSize: page.file.size,
          sha256: await sha256Hex(page.file),
          declaredType: page.file.type || "application/octet-stream",
        })),
      );

      const startResponse = await fetch("/api/receipts", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ files: described }),
      });

      if (!startResponse.ok) {
        const body = await startResponse.json().catch(() => ({}));
        throw new Error(body.error ?? `Could not start the upload (${startResponse.status})`);
      }

      const started = (await startResponse.json()) as {
        receiptId: string;
        uploads: Array<{ pageIndex: number; signedUrl: string }>;
        duplicateWarning: { message: string } | null;
      };
      setReceiptId(started.receiptId);
      if (started.duplicateWarning) setDuplicateWarning(started.duplicateWarning.message);

      // Upload each page directly to storage.
      let uploaded = 0;
      await Promise.all(
        started.uploads.map(async (upload) => {
          const page = pages[upload.pageIndex];
          const response = await fetch(upload.signedUrl, {
            method: "PUT",
            headers: { "Content-Type": page.file.type || "application/octet-stream" },
            body: page.file,
          });
          if (!response.ok) {
            throw new Error(`Uploading ${page.file.name} failed (${response.status})`);
          }
          uploaded += 1;
          setMessage(`Uploaded ${uploaded} of ${started.uploads.length} page(s)…`);
        }),
      );

      setStage("extracting");
      setMessage("Reading the receipt…");

      const processResponse = await fetch(`/api/receipts/${started.receiptId}/process`, {
        method: "POST",
      });
      const processBody = await processResponse.json().catch(() => ({}));

      if (!processResponse.ok) {
        setStage("failed");
        setMessage(processBody.error ?? `Extraction failed (${processResponse.status})`);
        return;
      }

      const status = (await fetch(`/api/receipts/${started.receiptId}`).then((r) =>
        r.json(),
      )) as StatusResponse;

      if (status.latestRun?.status === "SUCCEEDED" && status.latestRun.extraction) {
        setResult(status.latestRun.extraction);
        setStage("done");
        setMessage(
          `Extracted by ${status.latestRun.providerName}/${status.latestRun.modelName}` +
            (status.latestRun.latencyMs ? ` in ${(status.latestRun.latencyMs / 1000).toFixed(1)}s` : ""),
        );
      } else {
        setStage("failed");
        setMessage(status.failureReason ?? status.latestRun?.errorDetails ?? "Extraction failed");
      }
    } catch (error) {
      setStage("failed");
      setMessage(error instanceof Error ? error.message : String(error));
    }
  }

  async function retry() {
    if (!receiptId) return;
    setStage("extracting");
    setMessage("Retrying…");
    const response = await fetch(`/api/receipts/${receiptId}/process`, { method: "POST" });
    const body = await response.json().catch(() => ({}));
    if (!response.ok) {
      setStage("failed");
      setMessage(body.error ?? "Retry failed");
      return;
    }
    const status = (await fetch(`/api/receipts/${receiptId}`).then((r) => r.json())) as StatusResponse;
    if (status.latestRun?.status === "SUCCEEDED" && status.latestRun.extraction) {
      setResult(status.latestRun.extraction);
      setStage("done");
      setMessage("Extracted");
    } else {
      setStage("failed");
      setMessage(status.failureReason ?? "Extraction failed again");
    }
  }

  const busy = stage === "uploading" || stage === "extracting";

  return (
    <div className="space-y-5">
      {stage !== "done" && (
        <div
          onDragOver={(event) => {
            event.preventDefault();
            setDragging(true);
          }}
          onDragLeave={() => setDragging(false)}
          onDrop={(event) => {
            event.preventDefault();
            setDragging(false);
            if (!busy) addFiles(event.dataTransfer.files);
          }}
          className={cn(
            "rounded-lg border border-dashed px-6 py-10 text-center transition-colors",
            dragging ? "border-accent bg-surface-muted" : "border-border bg-surface",
            busy && "opacity-60",
          )}
        >
          <UploadIcon aria-hidden className="text-muted-foreground mx-auto size-6" />
          <p className="mt-3 text-sm font-medium">Drag receipt pages here</p>
          <p className="text-muted-foreground mx-auto mt-1 max-w-sm text-sm">
            JPEG, PNG, WebP, HEIC or PDF. Add every page or photo of{" "}
            <strong className="font-medium">the same receipt</strong> — they are kept together as one
            purchase.
          </p>
          <button
            type="button"
            disabled={busy}
            onClick={() => inputRef.current?.click()}
            className="border-border bg-background hover:bg-surface-muted mt-4 rounded-md border px-3.5 py-2 text-sm font-medium disabled:opacity-60"
          >
            Choose files
          </button>
          <input
            ref={inputRef}
            type="file"
            multiple
            accept={ACCEPTED}
            capture={undefined}
            className="hidden"
            onChange={(event) => {
              if (event.target.files) addFiles(event.target.files);
              event.target.value = "";
            }}
          />
        </div>
      )}

      {rejections.length > 0 && (
        <ul className="text-danger space-y-1 text-sm" role="alert">
          {rejections.map((rejection) => (
            <li key={rejection}>{rejection}</li>
          ))}
        </ul>
      )}

      {pages.length > 0 && stage !== "done" && (
        <section>
          <h2 className="text-sm font-medium">
            {pages.length} page{pages.length === 1 ? "" : "s"} of one receipt
          </h2>
          <ul className="mt-3 grid grid-cols-2 gap-3 sm:grid-cols-3 lg:grid-cols-4">
            {pages.map((page, index) => (
              <li
                key={page.id}
                className="border-border bg-surface relative overflow-hidden rounded-lg border"
              >
                <div className="bg-surface-muted flex h-32 items-center justify-center">
                  {page.previewUrl ? (
                    // eslint-disable-next-line @next/next/no-img-element -- blob: preview, not a remote asset
                    <img
                      src={page.previewUrl}
                      alt={`Page ${index + 1}: ${page.file.name}`}
                      className="h-full w-full object-cover"
                    />
                  ) : (
                    <FileText aria-hidden className="text-muted-foreground size-7" />
                  )}
                </div>
                <div className="flex items-start justify-between gap-2 px-2.5 py-2">
                  <div className="min-w-0">
                    <p className="truncate text-xs" title={page.file.name}>
                      {index + 1}. {page.file.name}
                    </p>
                    <p className="text-muted-foreground text-xs">
                      {(page.file.size / 1024).toFixed(0)} KB
                    </p>
                  </div>
                  {!busy && (
                    <button
                      type="button"
                      onClick={() => removePage(page.id)}
                      aria-label={`Remove ${page.file.name}`}
                      className="text-muted-foreground hover:text-danger shrink-0 p-1"
                    >
                      <Trash2 aria-hidden className="size-4" />
                    </button>
                  )}
                </div>
              </li>
            ))}
          </ul>

          <div className="mt-4 flex flex-wrap items-center gap-3">
            <button
              type="button"
              onClick={submit}
              disabled={busy}
              className="bg-accent text-accent-foreground inline-flex items-center gap-2 rounded-md px-4 py-2 text-sm font-medium hover:opacity-90 disabled:opacity-60"
            >
              {busy && <Loader2 aria-hidden className="size-4 animate-spin" />}
              {busy ? "Working…" : `Extract ${pages.length} page${pages.length === 1 ? "" : "s"}`}
            </button>
            {!busy && (
              <button type="button" onClick={reset} className="text-muted-foreground text-sm underline">
                Clear
              </button>
            )}
          </div>
        </section>
      )}

      {message && (
        <p
          className={cn("text-sm", stage === "failed" ? "text-danger" : "text-muted-foreground")}
          role={stage === "failed" ? "alert" : "status"}
        >
          {message}
        </p>
      )}

      {duplicateWarning && (
        <p className="text-warning text-sm" role="alert">
          {duplicateWarning} It has been uploaded anyway — check the history before approving.
        </p>
      )}

      {stage === "failed" && receiptId && (
        <div className="flex gap-3">
          <button
            type="button"
            onClick={retry}
            className="border-border bg-surface hover:bg-surface-muted rounded-md border px-3.5 py-2 text-sm font-medium"
          >
            Retry extraction
          </button>
          <Link
            href={`/review/${receiptId}`}
            className="border-border bg-surface hover:bg-surface-muted rounded-md border px-3.5 py-2 text-sm font-medium"
          >
            Enter it by hand
          </Link>
          <p className="text-muted-foreground self-center text-xs">
            The uploaded pages are kept — nothing has been lost.
          </p>
        </div>
      )}

      {stage === "done" && result && receiptId && (
        <ExtractionPreview result={result} receiptId={receiptId} onReset={reset} />
      )}
    </div>
  );
}

function ExtractionPreview({
  result,
  receiptId,
  onReset,
}: {
  result: ExtractionSummary;
  receiptId: string;
  onReset: () => void;
}) {
  const money = (value: number | null) =>
    value === null
      ? "—"
      : new Intl.NumberFormat("en-US", {
          style: "currency",
          currency: result.currency ?? "USD",
        }).format(value);

  return (
    <section className="border-border bg-surface rounded-lg border p-4">
      <h2 className="text-sm font-medium">Extracted</h2>
      <dl className="mt-3 grid gap-2 text-sm sm:grid-cols-3">
        <div>
          <dt className="text-muted-foreground text-xs">Vendor</dt>
          <dd>{result.vendorName ?? "—"}</dd>
        </div>
        <div>
          <dt className="text-muted-foreground text-xs">Purchase date</dt>
          <dd>{result.purchaseDate ?? "—"}</dd>
        </div>
        <div>
          <dt className="text-muted-foreground text-xs">Total</dt>
          <dd className="tabular-nums">{money(result.totalAmount)}</dd>
        </div>
      </dl>

      {result.warnings.length > 0 && (
        <ul className="text-warning mt-4 space-y-1 text-sm">
          {result.warnings.map((warning) => (
            <li key={warning}>• {warning}</li>
          ))}
        </ul>
      )}

      <h3 className="mt-5 text-sm font-medium">
        {result.lineItems.length} line item{result.lineItems.length === 1 ? "" : "s"}
      </h3>
      <ul className="mt-2 divide-border divide-y text-sm">
        {result.lineItems.map((item, index) => (
          <li key={`${item.originalDescription}-${index}`} className="flex justify-between gap-4 py-1.5">
            <span className="min-w-0 truncate">{item.originalDescription}</span>
            <span className="shrink-0 tabular-nums">{money(item.totalPrice)}</span>
          </li>
        ))}
      </ul>

      <p className="text-muted-foreground mt-5 text-sm">
        Nothing has entered your purchase history yet — check it against the receipt and approve it
        on the review screen.
      </p>
      <div className="mt-4 flex flex-wrap gap-3">
        <Link
          href={`/review/${receiptId}`}
          className="bg-accent text-accent-foreground rounded-md px-3.5 py-2 text-sm font-medium hover:opacity-90"
        >
          Review and approve
        </Link>
        <button
          type="button"
          onClick={onReset}
          className="border-border bg-background hover:bg-surface-muted rounded-md border px-3.5 py-2 text-sm font-medium"
        >
          Upload another receipt
        </button>
      </div>
    </section>
  );
}
