import { describe, expect, it } from "vitest";

import {
  ExtractedLineItemSchema,
  ReceiptExtractionSchema,
  receiptJsonSchema,
} from "@/lib/extraction/schema";

/**
 * The JSON Schema sent to providers is hand-written, so it could drift from the
 * Zod schema that validates the response. These tests make that impossible to
 * do silently: a field added to one and not the other fails here.
 */
describe("receiptJsonSchema", () => {
  const json = receiptJsonSchema() as {
    properties: Record<string, unknown>;
    required: string[];
  };

  it("declares exactly the transaction fields Zod validates", () => {
    const zodKeys = Object.keys(ReceiptExtractionSchema.shape).sort();
    const jsonKeys = Object.keys(json.properties).sort();
    expect(jsonKeys).toEqual(zodKeys);
  });

  it("declares exactly the line-item fields Zod validates", () => {
    const items = (json.properties.lineItems as { items: { properties: Record<string, unknown> } })
      .items;
    const zodKeys = Object.keys(ExtractedLineItemSchema.shape).sort();
    expect(Object.keys(items.properties).sort()).toEqual(zodKeys);
  });

  it("requires only what a receipt always has", () => {
    // Anything else can legitimately be absent from a receipt; demanding it
    // would push the model into inventing values.
    expect(json.required).toEqual(["lineItems"]);
    const items = (json.properties.lineItems as { items: { required: string[] } }).items;
    expect(items.required).toEqual(["originalItemName"]);
  });

  it("stays inside the JSON Schema subset providers accept", () => {
    // Walk the schema's own keys — searching the serialized string would match
    // ordinary English in the descriptions ("Omit if not printed").
    const forbiddenKeywords = new Set([
      "anyOf",
      "oneOf",
      "allOf",
      "not",
      "$ref",
      "minLength",
      "maxLength",
      "pattern",
      "uniqueItems",
      "additionalProperties",
    ]);
    const offences: string[] = [];

    const walk = (node: unknown, path: string) => {
      if (Array.isArray(node)) {
        node.forEach((child, index) => walk(child, `${path}[${index}]`));
        return;
      }
      if (typeof node !== "object" || node === null) return;
      for (const [key, value] of Object.entries(node)) {
        if (forbiddenKeywords.has(key)) offences.push(`${path}.${key}`);
        if (key === "type" && (value === "null" || Array.isArray(value))) {
          offences.push(`${path}.type = ${JSON.stringify(value)}`);
        }
        if (key !== "description" && key !== "enum") walk(value, `${path}.${key}`);
      }
    };

    walk(json, "$");
    expect(offences).toEqual([]);
  });
});

describe("ReceiptExtractionSchema", () => {
  it("accepts a minimal response with only line items", () => {
    const result = ReceiptExtractionSchema.safeParse({
      lineItems: [{ originalItemName: "BANANAS" }],
    });
    expect(result.success).toBe(true);
  });

  it("accepts numbers returned as strings, which models do routinely", () => {
    const result = ReceiptExtractionSchema.safeParse({
      totalAmount: "12.34",
      lineItems: [{ originalItemName: "MILK", totalPrice: "3.49", quantity: "2" }],
    });
    expect(result.success).toBe(true);
  });

  it("rejects a line item with no description", () => {
    const result = ReceiptExtractionSchema.safeParse({ lineItems: [{ totalPrice: 1 }] });
    expect(result.success).toBe(false);
  });

  it("rejects a response with no lineItems array at all", () => {
    expect(ReceiptExtractionSchema.safeParse({ vendorName: "X" }).success).toBe(false);
  });

  it("rejects an unknown transaction type rather than coercing it", () => {
    const result = ReceiptExtractionSchema.safeParse({
      transactionType: "PHARMACY",
      lineItems: [],
    });
    expect(result.success).toBe(false);
  });
});
