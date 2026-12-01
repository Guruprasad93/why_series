# TODO

Ordered by what blocks the most. Phase work is in `README.md` → Project status;
this file is for the things we deliberately deferred.

---

## 1. ⚠️ EXTRACTION ACCURACY — the big one

**Status: known poor on real receipts. Deferred on purpose so the end-to-end
pipeline could land first. This is the next substantial piece of work.**

The pipeline is correct — upload, extract, review, correct, approve and persist
all work. What comes *out* of the model on real photographed receipts is not yet
good enough to review efficiently, let alone trust.

### Evidence from the first two real receipts (2026-11-29)

Run these to reproduce: `npm run extract -- test-fixtures/receipts/<file>`.

**`receipt_1.jpeg`** (248 KB photo, Apni Mandi Farmers Market) — run
`cmx1uz40m0000xyabm4i2kzeg`:

| What happened | Why it matters |
|---|---|
| **One line item extracted** from a multi-item receipt, subtotal $2.99 | Catastrophic under-extraction, not a near miss. Most of the receipt is simply absent |
| Description came back as `"Coconut Ea\n  1 x $2.99 (MSRP $3.49)"` | The item's own continuation line (qty × price) was swallowed into `originalDescription` instead of being parsed into `quantity` / `unitPrice`, newline and all. Rule 4 of the prompt did not fire for this stacked two-line layout |
| `MSRP $3.49` vs paid `$2.99` not captured as a discount | A per-item markdown printed as a reference price — rule 7 has no case for it |
| `confidence: 0.98` on that line; `lowConfidenceFields: []` | **The confidence signal is worthless.** The model was near-certain while losing most of the receipt. The review screen's low-confidence highlighting therefore highlights nothing |
| `latencyMs: 295838` (**296 s**) | See item 2 — this is over the deployable ceiling |

**`receipt_2.jpeg`** (87 KB) — run `cmx1uzrdt0003xyabfwakfwye`: never returned.
Stuck in `RUNNING` / receipt stuck in `PROCESSING`. See item 3.

For contrast, the synthetic PDF extracts perfectly every time (7/7 line items,
totals reconcile). **That is exactly the trap called out in the spec: synthetic
receipts hide the real failure modes.** Do not tune against them.

### Where to start

1. **Build the eval harness before changing anything.** `npm run extract`
   already loads a sibling `<name>.expected.json` and compares five
   transaction-level fields (`vendorName`, `purchaseDate`, `totalAmount`,
   `currency`, `lineItemCount`) for one run at a time. What's missing is the
   part that would have caught this:
   - **Per-line-item matching, and a recall number.** `lineItemCount` says 1 vs
     9; it doesn't say *which* items were lost or whether their prices were
     right. Match extracted lines to expected lines (fuzzy on description,
     exact on money) and report recall/precision per receipt.
   - **An aggregate run over the whole fixture set**, printing one table rather
     than per-file output: line-item recall/precision, money-field exact match,
     date accuracy, totals-reconciliation rate, p50/p95 latency, tokens and
     cost per receipt.
   - **Group that table by `(provider, model, promptVersion)`.** The data model
     already supports this — every `ExtractionRun` records all three plus
     tokens and latency, so past runs are comparable for free and a prompt
     change can be scored against history without re-running the old version.
   - 10–20 real receipts with hand-written `.expected.json`, mixed grocery and
     restaurant, including a multi-page one, a crumpled photo, discounts and
     weighed items. Keep a holdout split and don't tune against it.
2. **Then attack recall**, in rough order of expected payoff:
   - **Image pre-processing.** A phone photo of a crumpled thermal receipt is
     the hard case. Try downscale-to-long-edge, contrast/threshold, deskew,
     perspective correction. Cheap, model-agnostic, and likely the single
     biggest win.
   - **Prompt rules for stacked layouts.** Rule 4 assumes `qty @ price … total`
     on one line. Real receipts put the item name on one line and
     `1 x $2.99 (MSRP $3.49)` on the next. Add explicit continuation-line
     handling and a reference-price/markdown case to rule 7.
   - **Ask for a verbatim transcription pass first**, then structure it — either
     two calls or one call with a `rawText` field the structured items must be
     derived from. Transcribe-then-parse usually beats
     photo-straight-to-schema on recall, and `rawText` becomes a debugging
     artifact worth storing on `ExtractionRun`.
   - **Tile tall receipts.** Send overlapping vertical crops as multiple pages
     of the same receipt — the pipeline already merges multi-page input into one
     result, so this needs no schema change.
   - **Try other models.** `EXTRACTION_PROVIDER` / `EXTRACTION_MODEL` are env
     vars and the Anthropic adapter is already written and contract-tested, so
     `claude-opus-5-5` is a one-line comparison. Run it through the harness
     rather than eyeballing it.
3. **Replace self-reported confidence with something real.** Options: two runs
   and diff them (disagreement = low confidence); flag any line whose
   `quantity`/`unitPrice`/`totalPrice` don't multiply out; flag receipts whose
   items don't sum to the subtotal. Derived signals beat asking the model how
   sure it is — the evidence above shows it does not know.

### Do not regress these while tuning

- `originalDescription` stays verbatim. Never "improve" a description to help matching.
- A missing field stays missing. No inferred or computed values from the model.
- Every run keeps writing an `ExtractionRun` row. It is the eval dataset.

---

## 2. Latency is over the deployable ceiling

`receipt_1.jpeg` took **296 s**; the synthetic PDF takes 111–153 s.
`src/app/api/receipts/[id]/process/route.ts` sets `maxDuration = 300`, which is
the Vercel Fluid Compute maximum. **A real receipt is already at the limit —
anything slower, or any multi-page receipt, will be killed in production.**

`thinking_level` made no measurable difference when tried. Worth investigating:
image payload size (downscaling helps here too, see item 1), whether the
Interactions API is slower than `generateContent` for this shape, streaming so
partial output survives a timeout.

**If it can't be brought under ~120 s, move extraction out of the request.**
`ExtractionRun` was deliberately designed as a job table, so this is a
localized change: enqueue on upload, poll the row, same status machine.

---

## 3. A killed process strands a receipt in `PROCESSING`

`receipt_2.jpeg` (`cmx1uzrdt0003xyabfwakfwye`) is stuck: run status `RUNNING`,
receipt status `PROCESSING`, no result, and the claim in
`claimReceiptForProcessing` means **retry refuses to pick it up**. The user
cannot recover it from the UI.

The pipeline handles *errors* correctly — it's an abrupt death (dev-server
restart, platform timeout, OOM) that leaves no one to write the failure row.

Fix: treat the claim as a lease. On retry, allow reclaiming a `PROCESSING`
receipt whose latest run started more than N minutes ago, and mark that run
`FAILED` with "abandoned" so the history stays honest. A reaper on read is
enough; no scheduler needed.

Workaround until then: `npm run receipt:delete -- <id>` and re-upload. The
purchase-history screen now detects this case and says so on the receipt itself
(a run holding the receipt for more than 15 minutes), so it is no longer silent
— but the lease fix is still outstanding.

---

## 4. Item mapping is the bottleneck for item analytics

Phase 4 built the item screens, price history and cross-vendor comparison, and
integration tests cover them against real Postgres — but **they have almost no
live data**, because a line only joins a product's price history once it points
at a `CanonicalItem`, and that only happens when someone picks or creates one
during review. The first approved receipt produced **0 products from 7 lines**.

Alias reuse means the cost is paid once per wording: map `ORG HASS AVO 4CT`
today and every later receipt printing that maps itself. But the first pass over
a receipt is entirely manual, and nobody will do it for 30 lines.

Worth considering — a product decision, not a bug:

- **Pre-fill the "create product" field on the review screen** with the line's
  own description when nothing matches, so approving creates products by default
  and the user clears the field to opt out. This never *merges* anything, only
  creates, so it does not breach the "ambiguity never silently merges" rule. The
  risk is product sprawl until duplicates are merged.
- **A merge tool**, which the above then makes necessary: two products that are
  really one need to be joinable, moving aliases and line items across.
- Both want Phase 5's categorization anyway, since a product created this way
  has no category.

---

## 5. Unexercised paths

- Multi-page receipts, HEIC input, and PDF upload via the browser have not been
  tried with real files.
- The Phase 4 screens are covered by integration tests, a live read-only query
  run (`npm run analytics:check`) and server-side render tests, but have not
  been looked at in a browser — the Chrome extension was not connected.

---

## 6. Smaller things

- Synthetic smoke receipts (2 `FAILED`, 2 `AWAITING_REVIEW`) are still in the
  database. `npm run receipt:delete -- --failed` clears the failed ones.
- Categories are seeded but nothing assigns them, so the dashboard's category
  breakdown is one "Uncategorized" bar. Phase 5.
- The category breakdown sums **line items**, while total spend is what was
  paid — they differ by tax and tip. Both are right; the panel could say so
  more loudly than it does.
- `purchaseDateRaw` is populated but never surfaced in the review UI. When a
  date is ambiguous (`03/04/2026`), showing what was printed next to the parsed
  date would make the warning actionable.
- The `notes` field the model returns (e.g. *"Date is printed as 10/10/2026"*)
  is stored but not displayed on the review screen.
