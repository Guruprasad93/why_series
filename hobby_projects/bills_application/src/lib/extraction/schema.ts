import { z } from "zod";

/**
 * The structure a receipt extraction must have (spec §6.1–§6.3).
 *
 * Two deliberate choices:
 *
 *  * **Everything except the item description is optional.** Receipts omit
 *    things constantly — no time, no subtotal, no unit prices. A schema that
 *    demanded them would push the model into inventing values, which is the one
 *    failure mode we care most about avoiding.
 *
 *  * **Numbers are accepted as numbers or strings.** Models return `"3.49"`
 *    about as often as `3.49`. Rejecting the string would throw away a correct
 *    extraction; coercing it blindly (`Number("")` is `0`) would invent a zero.
 *    `normalizeExtraction` converts carefully and records what it could not
 *    read.
 */

const looseNumber = z.union([z.number(), z.string()]).optional();
const looseString = z.string().optional();

export const ExtractedLineItemSchema = z.object({
  /** Exactly as printed on the receipt. The only required field. */
  originalItemName: z.string(),
  quantity: looseNumber,
  unit: looseString,
  unitPrice: looseNumber,
  totalPrice: looseNumber,
  discount: looseNumber,
  category: looseString,
  brand: looseString,
  /** Model's own confidence in this line, 0–1. A review hint, not a guarantee. */
  confidence: looseNumber,
});

export const ReceiptExtractionSchema = z.object({
  vendorName: looseString,
  storeLocation: looseString,
  /** As printed, normalised to YYYY-MM-DD by the model where possible. */
  purchaseDate: looseString,
  purchaseTime: looseString,
  /** ISO 4217, e.g. USD. */
  currency: looseString,
  subtotal: looseNumber,
  tax: looseNumber,
  discount: looseNumber,
  tip: looseNumber,
  totalAmount: looseNumber,
  transactionType: z.enum(["GROCERY", "RESTAURANT"]).optional(),
  direction: z.enum(["PURCHASE", "REFUND"]).optional(),
  lineItems: z.array(ExtractedLineItemSchema),
  /** Field paths the model was unsure about, e.g. ["totalAmount", "lineItems.3.quantity"]. */
  lowConfidenceFields: z.array(z.string()).optional(),
  /** Anything the model needs to say about the receipt (illegible areas etc.). */
  notes: looseString,
});

export type RawReceiptExtraction = z.infer<typeof ReceiptExtractionSchema>;

/**
 * JSON Schema handed to the provider.
 *
 * Written by hand rather than generated: it stays inside the subset every
 * provider accepts (`type`, `description`, `enum`, `items`, `properties`,
 * `required`) with no `anyOf`, `null` types or validation keywords that
 * providers silently ignore. `tests/unit/extraction-schema.test.ts` asserts it
 * cannot drift from the Zod schema above.
 */
export function receiptJsonSchema(): Record<string, unknown> {
  const number = (description: string) => ({ type: "number", description });
  const string = (description: string) => ({ type: "string", description });

  return {
    type: "object",
    description: "A single purchase receipt, which may span several pages or images.",
    properties: {
      vendorName: string("Vendor/store name exactly as printed. Omit if not printed."),
      storeLocation: string("Store address or branch as printed."),
      purchaseDate: string(
        "Date printed on the receipt as YYYY-MM-DD. Never use today's date. Omit if not printed.",
      ),
      purchaseTime: string("Time printed on the receipt as HH:MM (24-hour)."),
      currency: string("ISO 4217 currency code of the amounts printed, e.g. USD."),
      subtotal: number("Subtotal before tax and other charges, if printed separately."),
      tax: number("Total tax charged."),
      discount: number("Total discounts applied to the whole transaction, as a positive number."),
      tip: number("Tip or gratuity, if printed."),
      totalAmount: number("Final amount paid."),
      transactionType: {
        type: "string",
        enum: ["GROCERY", "RESTAURANT"],
        description:
          "GROCERY for a shop selling goods by item, RESTAURANT for prepared food and drink served.",
      },
      direction: {
        type: "string",
        enum: ["PURCHASE", "REFUND"],
        description: "REFUND only if the receipt is a return/refund/credit.",
      },
      lineItems: {
        type: "array",
        description:
          "One entry per line printed on the receipt, in printed order. Do not split a combined line into separate items, and do not merge separate lines.",
        items: {
          type: "object",
          properties: {
            originalItemName: string(
              "The item description exactly as printed, including abbreviations. Required.",
            ),
            quantity: number("Quantity or weight purchased, if printed."),
            unit: string("Unit as printed: lb, kg, oz, ea, ct, gal, etc."),
            unitPrice: number("Price per unit, only if printed or unambiguously printed as such."),
            totalPrice: number("Total charged for this line as printed."),
            discount: number("Discount applied to this line, as a positive number."),
            category: string(
              "Product category if identifiable: Fruits, Vegetables, Dairy, Meat, Seafood, Grains, Bakery, Snacks, Beverages, Frozen Foods, Pantry, Prepared Food, Household, Other.",
            ),
            brand: string("Brand name if printed."),
            confidence: number("Your confidence in this line, from 0 to 1."),
          },
          required: ["originalItemName"],
        },
      },
      lowConfidenceFields: {
        type: "array",
        description:
          "Paths of fields you are unsure about, e.g. 'totalAmount' or 'lineItems.3.quantity'.",
        items: { type: "string" },
      },
      notes: string("Anything notable: illegible regions, pages that seem to be missing, etc."),
    },
    required: ["lineItems"],
  };
}
