"use client";

import { useMemo, useState } from "react";
import { useRouter } from "next/navigation";
import { AlertTriangle, Plus, Trash2 } from "lucide-react";

import { cn } from "@/lib/cn";

/**
 * Right panel of the review screen: the editable extraction.
 *
 * Everything the model produced is editable, nothing is hidden, and the
 * extracted values are the starting point rather than the truth. Fields the
 * model flagged as low-confidence are marked, and the running arithmetic check
 * updates as you type — the point is to make a wrong figure visible before it
 * is approved, not after.
 */

export type ReviewLine = {
  key: string;
  originalDescription: string;
  quantity: string;
  unit: string;
  unitPrice: string;
  totalPrice: string;
  discount: string;
  categoryId: string;
  brand: string;
  canonicalItemId: string;
  createCanonicalName: string;
  confidence: number | null;
};

export type ReviewTransaction = {
  vendorNameRaw: string;
  vendorId: string;
  storeLocation: string;
  kind: "GROCERY" | "RESTAURANT";
  direction: "PURCHASE" | "REFUND";
  /** Set only on a refund: the purchase being refunded (spec §12). */
  refundOfTransactionId: string;
  purchaseDate: string;
  purchaseTime: string;
  currency: string;
  subtotal: string;
  tax: string;
  discount: string;
  tip: string;
  totalAmount: string;
};

type Category = { id: string; name: string; parentName: string | null };
/** An earlier approved purchase a refund can be attached to. */
export type RefundCandidate = { id: string; label: string };
type Vendor = { id: string; canonicalName: string };
type CanonicalItem = { id: string; canonicalName: string; brand: string | null };

const numberOrNull = (value: string): number | null => {
  const trimmed = value.trim();
  if (trimmed === "") return null;
  const parsed = Number(trimmed);
  return Number.isFinite(parsed) ? parsed : null;
};

export function ReviewForm({
  receiptId,
  initialTransaction,
  initialLines,
  warnings,
  lowConfidenceFields,
  categories,
  vendors,
  canonicalItems,
  refundCandidates,
  isApproved,
}: {
  receiptId: string;
  initialTransaction: ReviewTransaction;
  initialLines: ReviewLine[];
  warnings: string[];
  lowConfidenceFields: string[];
  categories: Category[];
  vendors: Vendor[];
  canonicalItems: CanonicalItem[];
  refundCandidates: RefundCandidate[];
  isApproved: boolean;
}) {
  const router = useRouter();
  const [transaction, setTransaction] = useState(initialTransaction);
  const [lines, setLines] = useState(initialLines);
  const [status, setStatus] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [duplicatePrompt, setDuplicatePrompt] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);

  const lowConfidence = useMemo(() => new Set(lowConfidenceFields), [lowConfidenceFields]);

  const itemsSum = lines.reduce((sum, line) => sum + (numberOrNull(line.totalPrice) ?? 0), 0);
  const total = numberOrNull(transaction.totalAmount);
  const tax = numberOrNull(transaction.tax) ?? 0;
  const tip = numberOrNull(transaction.tip) ?? 0;
  const discount = numberOrNull(transaction.discount) ?? 0;
  const subtotal = numberOrNull(transaction.subtotal);
  const reconciles =
    total === null ||
    [
      itemsSum + tax + tip,
      itemsSum + tax + tip - discount,
      ...(subtotal === null ? [] : [subtotal + tax + tip, subtotal + tax + tip - discount]),
    ].some((candidate) => Math.abs(candidate - total) <= 0.02);

  function updateLine(key: string, patch: Partial<ReviewLine>) {
    setLines((current) => current.map((line) => (line.key === key ? { ...line, ...patch } : line)));
  }

  function addLine() {
    setLines((current) => [
      ...current,
      {
        key: `new-${Date.now()}-${Math.random().toString(36).slice(2, 6)}`,
        originalDescription: "",
        quantity: "",
        unit: "",
        unitPrice: "",
        totalPrice: "",
        discount: "",
        categoryId: "",
        brand: "",
        canonicalItemId: "",
        createCanonicalName: "",
        confidence: null,
      },
    ]);
  }

  function buildPayload() {
    return {
      vendorNameRaw: transaction.vendorNameRaw.trim() || null,
      vendorId: transaction.vendorId || null,
      storeLocation: transaction.storeLocation.trim() || null,
      kind: transaction.kind,
      direction: transaction.direction,
      // Only meaningful on a refund; cleared otherwise so switching the type
      // back to a purchase cannot leave a stale link behind.
      refundOfTransactionId:
        transaction.direction === "REFUND" ? transaction.refundOfTransactionId || null : null,
      purchaseDate: transaction.purchaseDate,
      purchaseTime: transaction.purchaseTime.trim() || null,
      currency: transaction.currency.trim().toUpperCase(),
      subtotal: numberOrNull(transaction.subtotal),
      tax: numberOrNull(transaction.tax),
      discount: numberOrNull(transaction.discount),
      tip: numberOrNull(transaction.tip),
      totalAmount: numberOrNull(transaction.totalAmount) ?? 0,
      lineItems: lines
        .filter((line) => line.originalDescription.trim() !== "")
        .map((line, index) => ({
          lineIndex: index,
          originalDescription: line.originalDescription.trim(),
          quantity: numberOrNull(line.quantity),
          unit: line.unit.trim() || null,
          unitPrice: numberOrNull(line.unitPrice),
          totalPrice: numberOrNull(line.totalPrice) ?? 0,
          discount: numberOrNull(line.discount),
          categoryId: line.categoryId || null,
          brand: line.brand.trim() || null,
          canonicalItemId: line.canonicalItemId || null,
          createCanonicalName: line.createCanonicalName.trim() || null,
        })),
    };
  }

  async function submit(options: { draft?: boolean; force?: boolean } = {}) {
    setBusy(true);
    setError(null);
    setStatus(null);
    setDuplicatePrompt(null);

    const query = new URLSearchParams();
    if (options.draft) query.set("draft", "1");
    if (options.force) query.set("force", "1");

    try {
      const response = await fetch(
        `/api/receipts/${receiptId}/approve${query.size > 0 ? `?${query}` : ""}`,
        {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify(buildPayload()),
        },
      );
      const body = await response.json().catch(() => ({}));

      if (response.status === 409 && body.error === "possible_duplicate") {
        setDuplicatePrompt(body.message ?? "This looks like a duplicate.");
        return;
      }
      if (!response.ok) {
        setError(
          [body.error, ...(body.details ?? [])].filter(Boolean).join(" · ") ||
            `Request failed (${response.status})`,
        );
        return;
      }

      if (options.draft) {
        setStatus("Draft saved. Nothing has entered your purchase history yet.");
        return;
      }

      setStatus(
        `Approved. ${body.mappedItems} of ${body.mappedItems + body.unmappedItems} items mapped to products` +
          (body.corrections > 0 ? `, ${body.corrections} correction(s) recorded` : "") +
          ".",
      );
      router.refresh();
    } catch (requestError) {
      setError(requestError instanceof Error ? requestError.message : String(requestError));
    } finally {
      setBusy(false);
    }
  }

  const field =
    "border-border bg-background focus:border-accent w-full rounded-md border px-2 py-1.5 text-sm outline-none";

  return (
    <div className="space-y-5">
      {warnings.length > 0 && (
        <ul className="border-warning/40 bg-warning/5 space-y-1.5 rounded-lg border p-3 text-sm">
          {warnings.map((warning) => (
            <li key={warning} className="flex gap-2">
              <AlertTriangle aria-hidden className="text-warning mt-0.5 size-4 shrink-0" />
              <span>{warning}</span>
            </li>
          ))}
        </ul>
      )}

      <section className="border-border bg-surface rounded-lg border p-4">
        <h2 className="text-sm font-medium">Transaction</h2>
        <div className="mt-3 grid gap-3 sm:grid-cols-2">
          <label className="block">
            <span className="text-muted-foreground text-xs">
              Vendor as printed
              {lowConfidence.has("vendorName") && <LowConfidenceBadge />}
            </span>
            <input
              className={field}
              value={transaction.vendorNameRaw}
              onChange={(event) =>
                setTransaction({ ...transaction, vendorNameRaw: event.target.value })
              }
            />
          </label>

          <label className="block">
            <span className="text-muted-foreground text-xs">Canonical vendor</span>
            <select
              className={field}
              value={transaction.vendorId}
              onChange={(event) => setTransaction({ ...transaction, vendorId: event.target.value })}
            >
              <option value="">
                {transaction.vendorNameRaw.trim()
                  ? `Create "${transaction.vendorNameRaw.trim()}"`
                  : "— none —"}
              </option>
              {vendors.map((vendor) => (
                <option key={vendor.id} value={vendor.id}>
                  {vendor.canonicalName}
                </option>
              ))}
            </select>
          </label>

          <label className="block sm:col-span-2">
            <span className="text-muted-foreground text-xs">Store location</span>
            <input
              className={field}
              value={transaction.storeLocation}
              onChange={(event) =>
                setTransaction({ ...transaction, storeLocation: event.target.value })
              }
            />
          </label>

          <label className="block">
            <span className="text-muted-foreground text-xs">
              Purchase date
              {lowConfidence.has("purchaseDate") && <LowConfidenceBadge />}
            </span>
            <input
              type="date"
              className={field}
              value={transaction.purchaseDate}
              onChange={(event) =>
                setTransaction({ ...transaction, purchaseDate: event.target.value })
              }
            />
          </label>

          <label className="block">
            <span className="text-muted-foreground text-xs">Time (optional)</span>
            <input
              type="time"
              className={field}
              value={transaction.purchaseTime}
              onChange={(event) =>
                setTransaction({ ...transaction, purchaseTime: event.target.value })
              }
            />
          </label>

          <label className="block">
            <span className="text-muted-foreground text-xs">Type</span>
            <select
              className={field}
              value={transaction.kind}
              onChange={(event) =>
                setTransaction({
                  ...transaction,
                  kind: event.target.value as ReviewTransaction["kind"],
                })
              }
            >
              <option value="GROCERY">Grocery</option>
              <option value="RESTAURANT">Restaurant</option>
            </select>
          </label>

          <label className="block">
            <span className="text-muted-foreground text-xs">Purchase or refund</span>
            <select
              className={field}
              value={transaction.direction}
              onChange={(event) =>
                setTransaction({
                  ...transaction,
                  direction: event.target.value as ReviewTransaction["direction"],
                })
              }
            >
              <option value="PURCHASE">Purchase</option>
              <option value="REFUND">Refund</option>
            </select>
          </label>

          {transaction.direction === "REFUND" ? (
            <label className="block sm:col-span-2">
              <span className="text-muted-foreground text-xs">
                Refund of (optional)
              </span>
              <select
                className={field}
                value={transaction.refundOfTransactionId}
                onChange={(event) =>
                  setTransaction({ ...transaction, refundOfTransactionId: event.target.value })
                }
              >
                <option value="">Not linked to a purchase</option>
                {refundCandidates.map((candidate) => (
                  <option key={candidate.id} value={candidate.id}>
                    {candidate.label}
                  </option>
                ))}
              </select>
              <span className="text-muted-foreground mt-1 block text-xs">
                {refundCandidates.length === 0
                  ? "No earlier approved purchases to link to. A refund still counts against net spending without one."
                  : "Linking is optional — the refund already subtracts from net spending either way."}
              </span>
            </label>
          ) : null}

          {(
            [
              ["subtotal", "Subtotal"],
              ["tax", "Tax"],
              ["discount", "Discount"],
              ["tip", "Tip"],
              ["totalAmount", "Total paid"],
              ["currency", "Currency"],
            ] as const
          ).map(([key, label]) => (
            <label key={key} className="block">
              <span className="text-muted-foreground text-xs">
                {label}
                {lowConfidence.has(key) && <LowConfidenceBadge />}
              </span>
              <input
                className={cn(field, key === "totalAmount" && !reconciles && "border-warning")}
                inputMode={key === "currency" ? "text" : "decimal"}
                value={transaction[key]}
                onChange={(event) => setTransaction({ ...transaction, [key]: event.target.value })}
              />
            </label>
          ))}
        </div>

        <p className={cn("mt-3 text-xs", reconciles ? "text-muted-foreground" : "text-warning")}>
          Line items add up to {itemsSum.toFixed(2)}
          {total === null
            ? ""
            : reconciles
              ? ` — consistent with the total of ${total.toFixed(2)}.`
              : ` — with tax ${tax.toFixed(2)} and tip ${tip.toFixed(2)} that does not reach the total of ${total.toFixed(2)}.`}
        </p>
      </section>

      <section className="border-border bg-surface rounded-lg border p-4">
        <div className="flex items-center justify-between">
          <h2 className="text-sm font-medium">Line items ({lines.length})</h2>
          <button
            type="button"
            onClick={addLine}
            className="text-accent inline-flex items-center gap-1 text-sm"
          >
            <Plus aria-hidden className="size-4" /> Add a line
          </button>
        </div>

        <div className="mt-3 space-y-3">
          {lines.map((line, index) => (
            <div key={line.key} className="border-border rounded-md border p-3">
              <div className="flex items-start gap-2">
                <span className="text-muted-foreground mt-2 w-5 text-right text-xs tabular-nums">
                  {index + 1}
                </span>
                <div className="grid flex-1 gap-2 sm:grid-cols-12">
                  <label className="block sm:col-span-6">
                    <span className="text-muted-foreground text-xs">
                      Description as printed
                      {line.confidence !== null && line.confidence < 0.7 && (
                        <LowConfidenceBadge label={`${Math.round(line.confidence * 100)}%`} />
                      )}
                    </span>
                    <input
                      className={field}
                      value={line.originalDescription}
                      onChange={(event) =>
                        updateLine(line.key, { originalDescription: event.target.value })
                      }
                    />
                  </label>
                  <label className="block sm:col-span-2">
                    <span className="text-muted-foreground text-xs">Qty</span>
                    <input
                      className={field}
                      inputMode="decimal"
                      value={line.quantity}
                      onChange={(event) => updateLine(line.key, { quantity: event.target.value })}
                    />
                  </label>
                  <label className="block sm:col-span-2">
                    <span className="text-muted-foreground text-xs">Unit</span>
                    <input
                      className={field}
                      placeholder="lb, ea…"
                      value={line.unit}
                      onChange={(event) => updateLine(line.key, { unit: event.target.value })}
                    />
                  </label>
                  <label className="block sm:col-span-2">
                    <span className="text-muted-foreground text-xs">Total</span>
                    <input
                      className={field}
                      inputMode="decimal"
                      value={line.totalPrice}
                      onChange={(event) => updateLine(line.key, { totalPrice: event.target.value })}
                    />
                  </label>

                  <label className="block sm:col-span-4">
                    <span className="text-muted-foreground text-xs">Product</span>
                    <select
                      className={field}
                      value={line.canonicalItemId}
                      onChange={(event) =>
                        updateLine(line.key, { canonicalItemId: event.target.value })
                      }
                    >
                      <option value="">— decide automatically —</option>
                      {canonicalItems.map((item) => (
                        <option key={item.id} value={item.id}>
                          {item.canonicalName}
                          {item.brand ? ` (${item.brand})` : ""}
                        </option>
                      ))}
                    </select>
                  </label>
                  <label className="block sm:col-span-4">
                    <span className="text-muted-foreground text-xs">…or create product</span>
                    <input
                      className={field}
                      placeholder="e.g. Avocado"
                      value={line.createCanonicalName}
                      onChange={(event) =>
                        updateLine(line.key, { createCanonicalName: event.target.value })
                      }
                    />
                  </label>
                  <label className="block sm:col-span-4">
                    <span className="text-muted-foreground text-xs">Category</span>
                    <select
                      className={field}
                      value={line.categoryId}
                      onChange={(event) => updateLine(line.key, { categoryId: event.target.value })}
                    >
                      <option value="">— none —</option>
                      {categories.map((category) => (
                        <option key={category.id} value={category.id}>
                          {category.parentName ? `${category.parentName} › ` : ""}
                          {category.name}
                        </option>
                      ))}
                    </select>
                  </label>
                </div>
                <button
                  type="button"
                  onClick={() => setLines((current) => current.filter((l) => l.key !== line.key))}
                  aria-label={`Delete line ${index + 1}`}
                  className="text-muted-foreground hover:text-danger mt-5 p-1"
                >
                  <Trash2 aria-hidden className="size-4" />
                </button>
              </div>
            </div>
          ))}
        </div>
      </section>

      {duplicatePrompt && (
        <div className="border-warning/40 bg-warning/5 rounded-lg border p-3 text-sm" role="alert">
          <p>{duplicatePrompt}</p>
          <div className="mt-2 flex gap-3">
            <button
              type="button"
              onClick={() => submit({ force: true })}
              disabled={busy}
              className="bg-accent text-accent-foreground rounded-md px-3 py-1.5 text-sm font-medium"
            >
              Approve anyway
            </button>
            <button
              type="button"
              onClick={() => setDuplicatePrompt(null)}
              className="text-muted-foreground text-sm underline"
            >
              Cancel
            </button>
          </div>
        </div>
      )}

      {error && (
        <p className="text-danger text-sm" role="alert">
          {error}
        </p>
      )}
      {status && (
        <p className="text-success text-sm" role="status">
          {status}
        </p>
      )}

      <div className="flex flex-wrap items-center gap-3">
        <button
          type="button"
          onClick={() => submit()}
          disabled={busy}
          className="bg-accent text-accent-foreground rounded-md px-4 py-2 text-sm font-medium hover:opacity-90 disabled:opacity-60"
        >
          {isApproved ? "Save corrections" : "Approve and save"}
        </button>
        <button
          type="button"
          onClick={() => submit({ draft: true })}
          disabled={busy}
          className="border-border bg-surface hover:bg-surface-muted rounded-md border px-4 py-2 text-sm font-medium disabled:opacity-60"
        >
          Save as draft
        </button>
        {isApproved && (
          <span className="text-muted-foreground text-xs">
            This receipt is already approved; saving records your corrections.
          </span>
        )}
      </div>
    </div>
  );
}

function LowConfidenceBadge({ label = "low confidence" }: { label?: string }) {
  return (
    <span className="bg-warning/15 text-warning ml-1.5 rounded px-1.5 py-0.5 text-[10px] font-medium">
      {label}
    </span>
  );
}
