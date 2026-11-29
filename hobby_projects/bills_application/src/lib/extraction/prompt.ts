/**
 * The extraction prompt.
 *
 * `PROMPT_VERSION` is stored on every ExtractionRun. Bump it whenever the text
 * below changes, so historical runs stay attributable to the prompt that
 * produced them and accuracy can be compared across versions (spec §11).
 */
export const PROMPT_VERSION = "2026-11-28.1";

export const SYSTEM_INSTRUCTION = `You transcribe purchase receipts into structured data. You are a careful transcriber, not an assistant that fills in gaps.`;

export function buildExtractionPrompt(pageCount: number): string {
  const pages =
    pageCount === 1
      ? `You are given 1 image or document.`
      : `You are given ${pageCount} images/documents, in order. They are pages or photographs of ONE single receipt — not ${pageCount} separate receipts. Merge them into one result: line items continue across pages, and totals usually appear only on the last page.`;

  return `${pages}

Transcribe the receipt into the required JSON structure.

RULES — these matter more than completeness:

1. Extract only what the receipt actually shows. If a value is not printed, omit the field. Never infer, estimate, calculate or guess a missing value.
2. Do not use today's date. The purchase date is the one printed on the receipt. If no date is printed, omit it.
3. Copy item descriptions exactly as printed, including abbreviations, misspellings and codes ("ORG HASS AVO", "WHL MLK 1GAL"). Do not expand, correct or tidy them.
4. Keep quantity, unit price and total price distinct:
   - "2 @ 1.75 ... 3.50" means quantity 2, unitPrice 1.75, totalPrice 3.50.
   - "1.47 lb @ 2.99/lb ... 4.39" means quantity 1.47, unit "lb", unitPrice 2.99, totalPrice 4.39.
   - A line with only one number has only a totalPrice. Do not derive a unit price from it.
5. Keep the subtotal and the final amount paid distinct. totalAmount is what was actually paid. If only one total is printed, it is totalAmount, and subtotal is omitted.
6. Record tax, discounts and tips separately, never folded into item prices or the subtotal. Express discounts as positive numbers even when printed as negatives.
7. One entry per printed line, in printed order. If one line covers several units of an item, keep it as one line with a quantity — do not split it into separate items. Never merge two printed lines into one.
8. Deposits, bag charges, service charges and similar fees are line items, transcribed as printed.
9. Use the currency printed on the receipt. Do not convert amounts.
10. If a value is partly illegible, omit the field and list its path in lowConfidenceFields rather than guessing. Use notes for anything else worth flagging, such as pages that appear to be missing.
11. Give each line item a confidence between 0 and 1 reflecting how clearly you could read it.

A missing field is a correct answer when the receipt does not show the value. An invented one is not.`;
}

/** Appended when a first attempt produced output that failed schema validation. */
export function buildRepairPrompt(validationError: string): string {
  return `Your previous response did not match the required structure:

${validationError}

Return the corrected JSON for the same receipt. Same rules: transcribe only what is printed, omit anything that is not, and do not invent values to satisfy the structure.`;
}
