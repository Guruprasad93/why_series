import Link from "next/link";
import { notFound } from "next/navigation";

import { PageHeader } from "@/components/empty-state";
import { PageViewer } from "@/components/review/page-viewer";
import {
  ReviewForm,
  type ReviewLine,
  type ReviewTransaction,
} from "@/components/review/review-form";
import { refundCandidates } from "@/lib/analytics/transactions";
import { latestExtractionRun } from "@/data/extraction";
import { getReceipt } from "@/data/receipts";
import type { NormalizedExtraction } from "@/lib/extraction/normalize";
import { db } from "@/lib/prisma";
import { requireUser } from "@/lib/session";

/** Per-user private data: never prerender. */
export const dynamic = "force-dynamic";

/**
 * The review screen (spec §7).
 *
 * Original receipt on the left, editable extraction on the right. This is the
 * only way data reaches the analytical dataset, so the extracted values are
 * presented as a draft to correct — never as settled fact.
 */
export default async function ReviewPage({
  params,
}: PageProps<"/review/[id]">) {
  const user = await requireUser();
  const { id } = await params;

  const receipt = await getReceipt(user.id, id);
  if (!receipt) notFound();

  const run = await latestExtractionRun(user.id, id);
  const extraction =
    run?.status === "SUCCEEDED" ? (run.parsedOutput as unknown as NormalizedExtraction) : null;

  // A saved draft is what the user last typed, so it wins over the extraction.
  const draft = receipt.reviewDraft as Partial<{
    vendorNameRaw: string | null;
    vendorId: string | null;
    storeLocation: string | null;
    kind: "GROCERY" | "RESTAURANT";
    direction: "PURCHASE" | "REFUND";
    refundOfTransactionId: string | null;
    purchaseDate: string | null;
    purchaseTime: string | null;
    currency: string | null;
    subtotal: number | null;
    tax: number | null;
    discount: number | null;
    tip: number | null;
    totalAmount: number | null;
    lineItems: Array<Record<string, unknown>>;
  }> | null;

  const approved = receipt.transaction;

  const [categories, vendors, canonicalItems, refundOptions] = await Promise.all([
    db().category.findMany({
      orderBy: [{ name: "asc" }],
      select: { id: true, name: true, parent: { select: { name: true } } },
    }),
    db().vendor.findMany({
      where: { userId: user.id },
      orderBy: { canonicalName: "asc" },
      select: { id: true, canonicalName: true },
    }),
    db().canonicalItem.findMany({
      where: { userId: user.id },
      orderBy: { canonicalName: "asc" },
      select: { id: true, canonicalName: true, brand: true },
      take: 500,
    }),
    refundCandidates(user.id, receipt.id),
  ]);

  const text = (value: unknown): string =>
    value === null || value === undefined ? "" : String(value);

  const initialTransaction: ReviewTransaction = {
    vendorNameRaw: text(
      draft?.vendorNameRaw ?? approved?.vendorNameRaw ?? extraction?.vendorName,
    ),
    vendorId: text(draft?.vendorId ?? approved?.vendorId),
    storeLocation: text(draft?.storeLocation ?? extraction?.storeLocation),
    kind: draft?.kind ?? approved?.kind ?? extraction?.kind ?? "GROCERY",
    direction: draft?.direction ?? approved?.direction ?? extraction?.direction ?? "PURCHASE",
    refundOfTransactionId: text(
      draft?.refundOfTransactionId ?? approved?.refundOfTransactionId,
    ),
    purchaseDate: text(
      draft?.purchaseDate ??
        (approved?.purchaseDate
          ? approved.purchaseDate.toISOString().slice(0, 10)
          : extraction?.purchaseDate),
    ),
    purchaseTime: text(draft?.purchaseTime ?? approved?.purchaseTime ?? extraction?.purchaseTime),
    currency: text(draft?.currency ?? approved?.currency ?? extraction?.currency ?? "USD"),
    subtotal: text(draft?.subtotal ?? approved?.subtotal ?? extraction?.subtotal),
    tax: text(draft?.tax ?? approved?.tax ?? extraction?.tax),
    discount: text(draft?.discount ?? approved?.discount ?? extraction?.discount),
    tip: text(draft?.tip ?? approved?.tip ?? extraction?.tip),
    totalAmount: text(draft?.totalAmount ?? approved?.totalAmount ?? extraction?.totalAmount),
  };

  const sourceLines: ReviewLine[] = draft?.lineItems
    ? draft.lineItems.map((line, index) => ({
        key: `draft-${index}`,
        originalDescription: text(line.originalDescription),
        quantity: text(line.quantity),
        unit: text(line.unit),
        unitPrice: text(line.unitPrice),
        totalPrice: text(line.totalPrice),
        discount: text(line.discount),
        categoryId: text(line.categoryId),
        brand: text(line.brand),
        canonicalItemId: text(line.canonicalItemId),
        createCanonicalName: text(line.createCanonicalName),
        confidence: null,
      }))
    : approved
      ? approved.lineItems.map((line, index) => ({
          key: `saved-${line.id}-${index}`,
          originalDescription: line.originalDescription,
          quantity: text(line.originalQuantity),
          unit: text(line.originalUnit),
          unitPrice: text(line.unitPrice),
          totalPrice: text(line.totalPrice),
          discount: text(line.discount),
          categoryId: text(line.categoryId),
          brand: text(line.brand),
          canonicalItemId: text(line.canonicalItemId),
          createCanonicalName: "",
          confidence: line.mappingConfidence ? Number(line.mappingConfidence) : null,
        }))
      : (extraction?.lineItems ?? []).map((line, index) => ({
          key: `extracted-${index}`,
          originalDescription: line.originalDescription,
          quantity: text(line.quantity),
          unit: text(line.unit),
          unitPrice: text(line.unitPrice),
          totalPrice: text(line.totalPrice),
          discount: text(line.discount),
          categoryId: "",
          brand: text(line.brand),
          canonicalItemId: "",
          createCanonicalName: "",
          confidence: line.confidence,
        }));

  const warnings = [...(extraction?.warnings ?? [])];
  if (!extraction && !approved) {
    warnings.push(
      run?.status === "FAILED"
        ? `Extraction failed: ${run.errorDetails ?? "unknown error"}. You can retry it from the upload screen, or enter the receipt by hand below.`
        : "This receipt has not been extracted yet. You can enter it by hand below.",
    );
  }

  return (
    <>
      <PageHeader
        title={receipt.status === "APPROVED" ? "Edit approved receipt" : "Review receipt"}
        description={
          run
            ? `Extracted by ${run.providerName}/${run.modelName} · prompt ${run.promptVersion}`
            : "Not yet extracted"
        }
      >
        <Link href="/history" className="text-muted-foreground text-sm underline">
          Back to history
        </Link>
      </PageHeader>

      <div className="grid gap-5 lg:grid-cols-2 lg:items-start">
        <div className="lg:sticky lg:top-6">
          <PageViewer
            receiptId={receipt.id}
            pages={receipt.files.map((file) => ({
              pageIndex: file.pageIndex,
              mimeType: file.mimeType,
              originalFilename: file.originalFilename,
            }))}
          />
        </div>
        <ReviewForm
          receiptId={receipt.id}
          initialTransaction={initialTransaction}
          initialLines={sourceLines}
          warnings={warnings}
          lowConfidenceFields={extraction?.lowConfidenceFields ?? []}
          categories={categories.map((category) => ({
            id: category.id,
            name: category.name,
            parentName: category.parent?.name ?? null,
          }))}
          vendors={vendors}
          canonicalItems={canonicalItems}
          refundCandidates={refundOptions}
          isApproved={receipt.status === "APPROVED"}
        />
      </div>
    </>
  );
}
