import type { NormalizedExtraction } from "@/lib/extraction/normalize";
import type { ApprovalInput, CorrectionRecord } from "@/data/approval";

/**
 * Diffs what the model extracted against what the user approved (spec §11).
 *
 * Every difference becomes a UserCorrection row: the field, the original value,
 * the corrected value. That is what makes this an evaluation dataset for
 * extraction accuracy rather than just an audit log — and it is why the
 * original extraction is never overwritten.
 *
 * Line items are matched by position, which is how the review table presents
 * them. Added and deleted lines are recorded as such rather than as a long
 * chain of field edits.
 */

function asText(value: unknown): string | null {
  if (value === null || value === undefined) return null;
  if (typeof value === "number") return String(value);
  if (typeof value === "string") return value.trim() === "" ? null : value;
  return JSON.stringify(value);
}

/** Numbers compare by value, so 4.5 and "4.50" are not a correction. */
function changed(before: unknown, after: unknown): boolean {
  if (typeof before === "number" || typeof after === "number") {
    const a = before === null || before === undefined ? null : Number(before);
    const b = after === null || after === undefined ? null : Number(after);
    if (a === null || b === null) return a !== b;
    return Math.abs(a - b) > 1e-9;
  }
  return asText(before) !== asText(after);
}

const TRANSACTION_FIELDS: Array<{
  field: string;
  extracted: (extraction: NormalizedExtraction) => unknown;
  approved: (input: ApprovalInput) => unknown;
}> = [
  { field: "vendorName", extracted: (e) => e.vendorName, approved: (i) => i.vendorNameRaw },
  { field: "storeLocation", extracted: (e) => e.storeLocation, approved: (i) => i.storeLocation },
  { field: "purchaseDate", extracted: (e) => e.purchaseDate, approved: (i) => i.purchaseDate },
  { field: "purchaseTime", extracted: (e) => e.purchaseTime, approved: (i) => i.purchaseTime },
  { field: "currency", extracted: (e) => e.currency, approved: (i) => i.currency },
  { field: "transactionType", extracted: (e) => e.kind, approved: (i) => i.kind },
  { field: "direction", extracted: (e) => e.direction, approved: (i) => i.direction },
  { field: "subtotal", extracted: (e) => e.subtotal, approved: (i) => i.subtotal },
  { field: "tax", extracted: (e) => e.tax, approved: (i) => i.tax },
  { field: "discount", extracted: (e) => e.discount, approved: (i) => i.discount },
  { field: "tip", extracted: (e) => e.tip, approved: (i) => i.tip },
  { field: "totalAmount", extracted: (e) => e.totalAmount, approved: (i) => i.totalAmount },
];

const LINE_FIELDS: Array<{
  field: string;
  extracted: (line: NormalizedExtraction["lineItems"][number]) => unknown;
  approved: (line: ApprovalInput["lineItems"][number]) => unknown;
}> = [
  {
    field: "originalDescription",
    extracted: (l) => l.originalDescription,
    approved: (l) => l.originalDescription,
  },
  { field: "quantity", extracted: (l) => l.quantity, approved: (l) => l.quantity },
  { field: "unit", extracted: (l) => l.unit, approved: (l) => l.unit },
  { field: "unitPrice", extracted: (l) => l.unitPrice, approved: (l) => l.unitPrice },
  { field: "totalPrice", extracted: (l) => l.totalPrice, approved: (l) => l.totalPrice },
  { field: "discount", extracted: (l) => l.discount, approved: (l) => l.discount },
  { field: "brand", extracted: (l) => l.brand, approved: (l) => l.brand },
];

export function diffExtractionAgainstApproval(
  extraction: NormalizedExtraction | null,
  approved: ApprovalInput,
): CorrectionRecord[] {
  const corrections: CorrectionRecord[] = [];

  // Without an extraction to compare against (a hand-entered receipt), every
  // value is the user's own and nothing is a "correction".
  if (!extraction) return corrections;

  for (const spec of TRANSACTION_FIELDS) {
    const before = spec.extracted(extraction);
    const after = spec.approved(approved);
    if (changed(before, after)) {
      corrections.push({
        entityType: "TRANSACTION",
        kind: "FIELD_EDIT",
        fieldName: spec.field,
        originalValue: asText(before),
        correctedValue: asText(after),
      });
    }
  }

  const extractedLines = extraction.lineItems;
  const approvedLines = approved.lineItems;

  for (const [index, approvedLine] of approvedLines.entries()) {
    const extractedLine = extractedLines[index];
    if (!extractedLine) {
      corrections.push({
        entityType: "LINE_ITEM",
        kind: "ITEM_ADDED",
        fieldName: `lineItems.${index}`,
        originalValue: null,
        correctedValue: asText({
          description: approvedLine.originalDescription,
          totalPrice: approvedLine.totalPrice,
        }),
      });
      continue;
    }
    for (const spec of LINE_FIELDS) {
      const before = spec.extracted(extractedLine);
      const after = spec.approved(approvedLine);
      if (changed(before, after)) {
        corrections.push({
          entityType: "LINE_ITEM",
          kind: "FIELD_EDIT",
          fieldName: `lineItems.${index}.${spec.field}`,
          originalValue: asText(before),
          correctedValue: asText(after),
        });
      }
    }
  }

  for (let index = approvedLines.length; index < extractedLines.length; index += 1) {
    const removed = extractedLines[index];
    corrections.push({
      entityType: "LINE_ITEM",
      kind: "ITEM_DELETED",
      fieldName: `lineItems.${index}`,
      originalValue: asText({
        description: removed.originalDescription,
        totalPrice: removed.totalPrice,
      }),
      correctedValue: null,
    });
  }

  return corrections;
}
