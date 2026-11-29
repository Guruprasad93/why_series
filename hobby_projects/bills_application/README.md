# Purchase Intelligence Platform

Upload grocery and restaurant receipts, extract them with a multimodal model,
correct what the model got wrong, and keep the result as structured, queryable
purchase data: spending, items, price comparisons across vendors, and
approximate nutrition purchased.

Built incrementally. **Phases 1–4 are complete** — the full loop from upload to
persisted, corrected purchase data works end to end, with search, item and
vendor views, price comparison and a spending dashboard on top of it; see
[Project status](#project-status).

> **Extraction accuracy on real receipts is known to be poor and is the next
> major piece of work.** It was deferred deliberately so the pipeline could land
> first. The failure modes, the evidence behind them and where to start are
> written up in **[TODO.md](TODO.md)** — read that before touching the prompt or
> the provider layer.

---

## Stack

| Concern | Choice |
|---|---|
| Framework | Next.js 16 (App Router), React 19, TypeScript strict |
| Styling | Tailwind CSS v4 |
| Database | PostgreSQL (Supabase), Prisma 7 with the `pg` driver adapter |
| Auth | Better Auth, Google SSO only |
| File storage | Supabase Storage, private bucket, short-lived signed URLs |
| Extraction | `gemini-3.8-flash` by default, behind a swappable provider interface |
| Nutrition | USDA FoodData Central (optional) |
| Tests | Vitest |

> **Pinned on purpose:** `prisma` and `@prisma/client` are both pinned to
> `7.10.1`. The `latest` tag on npm currently points at an `8.0.0-rc`, which
> would not match the generated client.

---

## Local development

### 1. Install

```bash
npm install
```

### 2. Create a Supabase project (database + file storage)

1. Create a free project at [supabase.com](https://supabase.com/dashboard).
2. **Project Settings → Database → Connection string**: copy both the
   *Transaction pooler* URL (port 6543) and the *Direct connection* URL
   (port 5432). They become `DATABASE_URL` and `DIRECT_URL`.
3. **Project Settings → API**: copy the project URL → `SUPABASE_URL`.
4. **Project Settings → API Keys**: copy the `sb_secret_…` key →
   `SUPABASE_SECRET_KEY`. It is server-only and must never reach the browser.
   The `sb_publishable_…` key is deliberately unused: this app has no
   browser-side Supabase client, so storage RLS is not what keeps receipts
   private — the server-side ownership check in `lib/storage.ts` is.

The storage bucket is created for you by `npm run storage:check`.

(A legacy `service_role` JWT in `SUPABASE_SERVICE_ROLE_KEY` is still accepted.)

### 3. Create a Google OAuth client (sign-in)

1. [Google Cloud Console](https://console.cloud.google.com/apis/credentials) →
   **Create credentials → OAuth client ID → Web application**.
2. Authorised redirect URIs:
   - `http://localhost:3000/api/auth/callback/google`
   - `https://<your-deployment>/api/auth/callback/google` (add later)
3. Copy the client ID and secret into `GOOGLE_CLIENT_ID` /
   `GOOGLE_CLIENT_SECRET`.

### 4. Get a model API key

A [Google AI Studio](https://aistudio.google.com/apikey) key for
`GEMINI_API_KEY`. To run extraction on Claude instead, set
`EXTRACTION_PROVIDER=anthropic` and `ANTHROPIC_API_KEY`.

### 5. Configure

```bash
cp .env.example .env
openssl rand -base64 32   # -> BETTER_AUTH_SECRET
```

Fill in `.env`. Until it is complete, the app serves a **Setup required**
screen listing exactly which variables are missing — it never fakes a session
or invents data.

### 6. Create the schema and seed the taxonomy

```bash
npm run db:migrate      # applies the committed initial migration
npm run db:seed         # seeds the global product category taxonomy
npm run storage:check   # creates the private bucket and proves it is private
```

The initial migration (`prisma/migrations/00000000000000_init/`) is committed:
17 tables, 25 foreign keys, 33 indexes. Review it rather than regenerate it.

> **If `migrate` reports `P1013: invalid port number`**, your database
> password contains characters that must be percent-encoded in a URL (`@` → `%40`,
> `?` → `%3F`, `#` → `%23`, `/` → `%2F`). Encode only the password portion of
> `DATABASE_URL` and `DIRECT_URL`.

### 7. Run

```bash
npm run dev     # http://localhost:3000
```

### Scripts

| Script | What it does |
|---|---|
| `npm run dev` | Dev server |
| `npm run build` | Production build (works without secrets) |
| `npm test` | Vitest; database-backed tests skip without `DATABASE_URL` |
| `npm run typecheck` | `tsc --noEmit` |
| `npm run lint` | ESLint |
| `npm run db:migrate` | Create/apply a migration in development |
| `npm run db:deploy` | Apply existing migrations (production) |
| `npm run db:seed` | Seed the category taxonomy (idempotent) |
| `npm run db:studio` | Prisma Studio |
| `npm run storage:check` | End-to-end storage round-trip + privacy check |
| `npm run db:check` | Read-only sanity check of the deployed schema |
| `npm run analytics:check` | Read-only run of every analytics query against the live database |
| `npm run extract -- <file\|dir>` | Run the real extraction pipeline against receipt files on disk (calls the model, costs money) |
| `npm run receipt:delete -- <id>` | Delete receipts and their stored files (`--failed` for all failed ones) |

---

## Architecture

```
src/
  app/
    (app)/                 authenticated shell: dashboard, upload, history, ask, settings
    sign-in/               Google sign-in (or the setup checklist)
    api/auth/[...all]/     Better Auth endpoints
  components/              UI
  data/                    repository layer — every function is userId-scoped
  lib/
    auth.ts  session.ts    auth instance and the requireUser/requireApiUser gates
    corrections.ts         diffs the extraction against what the user approved
    prisma.ts              lazily created clients (read/write + read-only)
    storage.ts             private bucket, signed URLs, ownership checks
    normalize/keys.ts      vendor/item match keys, similarity, auto-map guard
    normalize/units.ts     unit conversion to grams / millilitres / items
    normalize/vendors.ts   canonical vendors, aliases, store locations
    normalize/items.ts     canonical products, aliases, suggestions
  data/approval.ts         the one transactional path into the analytical dataset
  env.ts                   scoped, lazy environment validation
  proxy.ts                 optimistic auth redirect (Next 16 renamed middleware → proxy)
prisma/schema.prisma       the data model
test-fixtures/receipts/    your real receipts (gitignored)
```

### Analytics

`src/lib/analytics/` is the only place figures are computed. Pages call these
functions; no page queries Prisma for a number of its own.

| Module | What it answers |
|---|---|
| `params.ts` | Date presets and filters, validated with Zod. Relative ranges ("last 30 days") are resolved to two concrete dates **server-side**, in UTC, and the resolved range is handed back so the UI can print it beside the figures |
| `sql.ts` | Shared fragments: the signed-amount expression that makes a refund subtract, and the `userId` + date scope every query starts from |
| `spending.ts` | Totals, per-period trend, by category, by vendor |
| `transactions.ts` | History search (vendor name, canonical name, or any line description), filters, pagination, one transaction in full |
| `items.ts` | Product list (sortable by spend, frequency, recency or name), every purchase of one product, per-unit price history, cross-vendor comparison, significant price changes, and how much is not yet mapped |
| `vendors.ts` | One vendor's spend, trend and basket |

Three rules hold throughout:

- **Only approved receipts count.** `Transaction` rows are written solely by the
  approval transaction, so nothing reaches a figure unreviewed.
- **Refunds subtract.** A signed amount is applied to transaction totals and
  line prices alike, so a refunded receipt cancels out instead of inflating
  spend.
- **Only `normalizedUnitPrice` is compared across vendors.** A line with no
  quantity or an unrecognised unit still counts toward spending, but is left out
  of price trends and comparisons — and the count of what was left out is
  reported, so a screen never quietly shows less than it claims. A product
  recorded in two different units is refused outright, not averaged.

Empty periods in a trend are real zeros, kept rather than skipped: closing the
gap would misstate the shape of the trend.

### Charts

Hand-written inline SVG in `src/components/charts/`, no charting dependency —
server-rendered, themed from the same CSS custom properties as the rest of the
app. The five-slot categorical palette in `globals.css` was checked with a
contrast/colour-vision validator in both light and dark mode; slots are assigned
in fixed order and never cycled. Axis ticks use one precision per axis, derived
from the step, and `tests/unit/charts-render.test.ts` renders every chart
through React's server pass to catch `NaN` geometry, which browsers decline to
draw without erroring.

### Principles the code holds to

- **Original data is never destroyed.** Uploaded files are kept even when
  extraction fails; `ExtractionRun` rows are append-only, one per attempt, and
  record provider, model and prompt version; `LineItem.originalDescription` is
  never overwritten by normalization.
- **Authorization lives in the data layer.** `src/proxy.ts` only does an
  optimistic cookie check. Every page calls `requireUser()`, and every
  repository function takes a `userId` and puts it in the `WHERE` clause —
  covered by `tests/integration/isolation.test.ts`.
- **Normalization never merges on a guess.** Matching is exact-key first, then
  alias reuse, then similarity. A difference in size or variant tokens
  (`MILK 2%` vs `MILK 1%`) blocks automatic mapping outright; anything
  uncertain is confirmed by the user during review.
- **Numbers come from SQL, not from a model.** Analytics and "Ask Your Data"
  run vetted, parameterized queries scoped to the signed-in user. No
  text-to-SQL, no model-computed totals.
- **Unknown is not zero.** A missing nutrition value is recorded as
  `NOT_FOUND`, distinct from a real zero, and shown that way.

### Swapping the extraction model

Provider and model are configuration:

```env
EXTRACTION_PROVIDER=gemini          # gemini | anthropic
EXTRACTION_MODEL=gemini-3.8-flash
```

Each run stores the provider, model and prompt version that produced it, so
extraction accuracy can be compared across models later from the database
alone.

---

## Measuring extraction quality

```bash
npm run extract -- test-fixtures/receipts            # every file, one receipt each
npm run extract -- page1.jpg page2.jpg --one-receipt # several pages of ONE receipt
```

Runs the production pipeline (storage → provider → schema validation →
persistence) and prints the vendor, date, totals, every line item and any
warnings, plus which provider, model and prompt version produced it and what it
cost in tokens. Add a sibling `<name>.expected.json` with the fields you know
are right and the harness reports field-by-field matches.

Because every run is stored with its provider, model and prompt version, the
same fixtures can be re-run after a model or prompt change and the results
compared from the database.

What this harness does *not* yet do — per-line-item recall, and one aggregate
table over a whole fixture set — is the first task in
[TODO.md](TODO.md), because
`lineItemCount` alone did not make the under-extraction on real receipts
obvious enough.

## Testing

```bash
npm test
```

Unit tests (no services required) cover unit conversion, vendor/item match
keys, the auto-map guard, storage key ownership and hashing. The isolation
suite needs `DATABASE_URL` and is **skipped, visibly, without it** — it is
never reported as passing when it did not run.

Extraction is tested against **real receipts** you place in
`test-fixtures/receipts/` (gitignored). See the README in that directory for
what makes a useful set.

---

## Deployment (Vercel + Supabase)

1. Import the repository in Vercel, set the project root to
   `hobby_projects/bills_application`.
2. Add every variable from `.env.example` as a Vercel environment variable,
   with `BETTER_AUTH_URL` set to the deployment URL.
3. Add `https://<deployment>/api/auth/callback/google` to the Google OAuth
   client's authorised redirect URIs.
4. Run `npm run db:deploy` against the production database.

---

## Project status

| Phase | Scope | Status |
|---|---|---|
| 1 | Project setup, schema + migrations, Google SSO, route protection, storage, app shell, test harness | **Done** |
| 2 | Upload (multi-page, HEIC/PDF), extraction provider layer, status machine, retry | **Done** |
| 3 | Split-screen review, editing, vendor/item/unit normalization, approval, audit trail | **Done** |
| 4 | Purchase history, search/filters, item and vendor views, dashboard analytics, price comparison | **Done** |
| 5 | Categorization, USDA nutrition, nutrition analytics, Ask Your Data, deploy | Next |
| — | **Extraction accuracy, latency, stranded-`PROCESSING` recovery** | **Deferred — see [TODO.md](TODO.md)** |

Out of scope for V1: bank integrations, Gmail ingestion, accounting, meal
planning, barcode scanning, inventory, native apps, family sharing.

### Acceptance criteria (spec §21)

| # | Scenario | State |
|---|---|---|
| 1 | Upload and extraction | Works end to end. Accuracy on photographed receipts is poor — see [TODO.md](TODO.md) |
| 2 | Human correction, both values preserved | Covered by `tests/unit/corrections.test.ts` |
| 3 | Item normalization across two spellings | Covered by `tests/integration/approval.test.ts` |
| 4 | Vendor normalization across printed names | Covered by `tests/integration/approval.test.ts` |
| 5 | Historical querying | The figures and date ranges are built and covered by `tests/integration/analytics.test.ts`; *asking in words* is Phase 5 |
| 6 | Price comparison across vendors | Built on normalized unit prices, with the supporting history; covered by `tests/integration/analytics.test.ts`. *Asking in words* is Phase 5 |
| 7 | Nutrition | Phase 5. The schema and the `NOT_FOUND`-is-not-zero distinction are in place |
| 8 | Duplicate detection | Covered by `tests/integration/approval.test.ts`, by file hash at upload and by vendor/date/total before approval |
| 9 | Data isolation | Covered by `tests/integration/isolation.test.ts` and ownership assertions throughout |
| 10 | Error recovery | Covered by `tests/integration/error-recovery.test.ts`. One gap: a run killed mid-flight leaves the receipt unretryable — tested and documented in [TODO.md](TODO.md) |
