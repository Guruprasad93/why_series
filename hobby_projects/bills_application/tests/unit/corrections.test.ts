import { describe, expect, it } from "vitest";

import { diffExtractionAgainstApproval } from "@/lib/corrections";
import type { NormalizedExtraction } from "@/lib/extraction/normalize";
import type { ApprovalInput } from "@/data/approval";

/**
 * The audit trail that makes acceptance scenario 2 true: the original
 * extraction and the user's correction must both survive.
 */

const extraction: NormalizedExtraction = {
  vendorName: "TRADR JOES",
  storeLocation: null,
  purchaseDate: "2026-11-20",
  purchaseDateRaw: "2026-11-20",
  purchaseTime: null,
  currency: "USD",
  subtotal: null,
  tax: 0.89,
  discount: null,
  tip: null,
  totalAmount: 31.24,
  kind: "GROCERY",
  direction: "PURCHASE",
  lineItems: [
    {
      originalDescription: "ORG HASS AVO",
      quantity: 1,
      unit: null,
      unitPrice: null,
      totalPrice: 4.99,
      discount: null,
      category: null,
      brand: null,
      confidence: 0.9,
    },
    {
      originalDescription: "WHL MLK 1GAL",
      quantity: null,
      unit: null,
      unitPrice: null,
      totalPrice: 4.49,
      discount: null,
      category: null,
      brand: null,
      confidence: 0.8,
    },
  ],
  lowConfidenceFields: [],
  notes: null,
  warnings: [],
};

const approvalFrom = (overrides: Partial<ApprovalInput> = {}): ApprovalInput => ({
  vendorNameRaw: "TRADR JOES",
  kind: "GROCERY",
  direction: "PURCHASE",
  purchaseDate: "2026-11-20",
  currency: "USD",
  tax: 0.89,
  totalAmount: 31.24,
  lineItems: [
    { lineIndex: 0, originalDescription: "ORG HASS AVO", quantity: 1, totalPrice: 4.99 },
    { lineIndex: 1, originalDescription: "WHL MLK 1GAL", totalPrice: 4.49 },
  ],
  ...overrides,
});

describe("diffExtractionAgainstApproval", () => {
  it("records nothing when the user approved the extraction unchanged", () => {
    expect(diffExtractionAgainstApproval(extraction, approvalFrom())).toEqual([]);
  });

  it("does not treat a numeric reformat as a correction", () => {
    const corrections = diffExtractionAgainstApproval(
      extraction,
      approvalFrom({ totalAmount: 31.24, tax: 0.89 }),
    );
    expect(corrections).toEqual([]);
  });

  it("records a corrected transaction field with both values", () => {
    const corrections = diffExtractionAgainstApproval(
      extraction,
      approvalFrom({ totalAmount: 31.42 }),
    );
    expect(corrections).toEqual([
      {
        entityType: "TRANSACTION",
        kind: "FIELD_EDIT",
        fieldName: "totalAmount",
        originalValue: "31.24",
        correctedValue: "31.42",
      },
    ]);
  });

  it("records a corrected line description and price (acceptance scenario 2)", () => {
    const corrections = diffExtractionAgainstApproval(
      extraction,
      approvalFrom({
        lineItems: [
          {
            lineIndex: 0,
            originalDescription: "Organic Hass Avocado",
            quantity: 1,
            totalPrice: 5.99,
          },
          { lineIndex: 1, originalDescription: "WHL MLK 1GAL", totalPrice: 4.49 },
        ],
      }),
    );
    expect(corrections).toEqual([
      {
        entityType: "LINE_ITEM",
        kind: "FIELD_EDIT",
        fieldName: "lineItems.0.originalDescription",
        originalValue: "ORG HASS AVO",
        correctedValue: "Organic Hass Avocado",
      },
      {
        entityType: "LINE_ITEM",
        kind: "FIELD_EDIT",
        fieldName: "lineItems.0.totalPrice",
        originalValue: "4.99",
        correctedValue: "5.99",
      },
    ]);
  });

  it("records an added line as an addition, not a pile of field edits", () => {
    const corrections = diffExtractionAgainstApproval(
      extraction,
      approvalFrom({
        lineItems: [
          { lineIndex: 0, originalDescription: "ORG HASS AVO", quantity: 1, totalPrice: 4.99 },
          { lineIndex: 1, originalDescription: "WHL MLK 1GAL", totalPrice: 4.49 },
          { lineIndex: 2, originalDescription: "BAG FEE", totalPrice: 0.1 },
        ],
      }),
    );
    expect(corrections).toHaveLength(1);
    expect(corrections[0]).toMatchObject({ kind: "ITEM_ADDED", fieldName: "lineItems.2" });
    expect(corrections[0].correctedValue).toContain("BAG FEE");
  });

  it("records a deleted line, keeping what was removed", () => {
    const corrections = diffExtractionAgainstApproval(
      extraction,
      approvalFrom({
        lineItems: [
          { lineIndex: 0, originalDescription: "ORG HASS AVO", quantity: 1, totalPrice: 4.99 },
        ],
      }),
    );
    expect(corrections).toHaveLength(1);
    expect(corrections[0]).toMatchObject({ kind: "ITEM_DELETED", fieldName: "lineItems.1" });
    expect(corrections[0].originalValue).toContain("WHL MLK 1GAL");
  });

  it("treats a hand-entered receipt as all the user's own work, not corrections", () => {
    expect(diffExtractionAgainstApproval(null, approvalFrom())).toEqual([]);
  });

  it("records a field the model left empty and the user filled in", () => {
    const corrections = diffExtractionAgainstApproval(
      extraction,
      approvalFrom({ subtotal: 30.35 }),
    );
    expect(corrections).toEqual([
      {
        entityType: "TRANSACTION",
        kind: "FIELD_EDIT",
        fieldName: "subtotal",
        originalValue: null,
        correctedValue: "30.35",
      },
    ]);
  });
});
