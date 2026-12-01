import { describe, expect, it, vi } from "vitest";

import { runExtraction } from "@/lib/extraction/extract";
import { ProviderError, type ExtractionProvider, type ProviderResult } from "@/lib/extraction/types";

/**
 * The orchestration every provider shares: validate, repair once, fail cleanly.
 *
 * Driven by fake providers, so these tests cost nothing and cover the paths a
 * live model only hits occasionally.
 */

const VALID_JSON = JSON.stringify({
  vendorName: "TRADER JOE'S",
  purchaseDate: "2026-11-20",
  currency: "USD",
  totalAmount: 4.99,
  lineItems: [{ originalItemName: "ORG HASS AVO", totalPrice: 4.99 }],
});

function fakeProvider(
  responses: Array<string | Error>,
  overrides: Partial<ExtractionProvider> = {},
): { provider: ExtractionProvider; calls: () => number } {
  let call = 0;
  const provider: ExtractionProvider = {
    name: "gemini",
    defaultModel: "fake-model",
    supportedMimeTypes: new Set(["image/jpeg", "application/pdf"]),
    maxInlineBytes: 1024 * 1024,
    enforcesSchema: true,
    async extract(): Promise<ProviderResult> {
      const response = responses[Math.min(call, responses.length - 1)];
      call += 1;
      if (response instanceof Error) throw response;
      return {
        modelName: "fake-model",
        rawResponse: { text: response },
        text: response,
        inputTokens: 100,
        outputTokens: 20,
      };
    },
    ...overrides,
  };
  return { provider, calls: () => call };
}

const page = { pageIndex: 0, mimeType: "image/jpeg", bytes: new Uint8Array([1, 2, 3]) };

describe("runExtraction", () => {
  it("returns a normalized extraction on a valid first response", async () => {
    const { provider, calls } = fakeProvider([VALID_JSON]);
    const outcome = await runExtraction([page], provider, "fake-model");

    expect(outcome.status).toBe("succeeded");
    if (outcome.status !== "succeeded") return;
    expect(outcome.extraction.vendorName).toBe("TRADER JOE'S");
    expect(outcome.extraction.lineItems).toHaveLength(1);
    expect(outcome.attempts).toBe(1);
    expect(calls()).toBe(1);
    expect(outcome.inputTokens).toBe(100);
  });

  it("accepts JSON wrapped in a markdown code fence", async () => {
    const { provider } = fakeProvider(["```json\n" + VALID_JSON + "\n```"]);
    const outcome = await runExtraction([page], provider, "fake-model");
    expect(outcome.status).toBe("succeeded");
  });

  it("retries once with the error fed back, then succeeds", async () => {
    const { provider, calls } = fakeProvider(["not json at all", VALID_JSON]);
    const outcome = await runExtraction([page], provider, "fake-model");

    expect(outcome.status).toBe("succeeded");
    expect(outcome.attempts).toBe(2);
    expect(calls()).toBe(2);
  });

  it("passes the previous output and the error into the repair attempt", async () => {
    const extract = vi
      .fn<ExtractionProvider["extract"]>()
      .mockResolvedValueOnce({
        modelName: "fake-model",
        rawResponse: {},
        text: "{}",
        inputTokens: null,
        outputTokens: null,
      })
      .mockResolvedValueOnce({
        modelName: "fake-model",
        rawResponse: {},
        text: VALID_JSON,
        inputTokens: null,
        outputTokens: null,
      });
    const { provider } = fakeProvider([], { extract });

    await runExtraction([page], provider, "fake-model");

    expect(extract).toHaveBeenCalledTimes(2);
    const repairRequest = extract.mock.calls[1][0];
    expect(repairRequest.repair?.previousText).toBe("{}");
    expect(repairRequest.repair?.validationError).toMatch(/did not match the required structure/);
  });

  it("gives up after exactly one repair attempt instead of looping", async () => {
    const { provider, calls } = fakeProvider(["garbage", "still garbage", VALID_JSON]);
    const outcome = await runExtraction([page], provider, "fake-model");

    expect(outcome.status).toBe("failed");
    if (outcome.status !== "failed") return;
    expect(calls()).toBe(2);
    expect(outcome.error).toMatch(/after a repair attempt/);
    expect(outcome.retryable).toBe(true);
  });

  it("keeps whatever the provider returned when validation fails", async () => {
    const { provider } = fakeProvider(["garbage", "garbage"]);
    const outcome = await runExtraction([page], provider, "fake-model");
    expect(outcome.status).toBe("failed");
    if (outcome.status !== "failed") return;
    expect(outcome.rawResponse).toEqual({ text: "garbage" });
  });

  it("does not retry a provider error, and preserves whether it is retryable", async () => {
    const { provider, calls } = fakeProvider([
      new ProviderError("rate limited", "gemini", true),
      VALID_JSON,
    ]);
    const outcome = await runExtraction([page], provider, "fake-model");

    expect(outcome.status).toBe("failed");
    if (outcome.status !== "failed") return;
    expect(outcome.error).toMatch(/rate limited/);
    expect(outcome.retryable).toBe(true);
    expect(calls()).toBe(1);
  });

  it("rejects a receipt whose pages exceed the provider's request limit", async () => {
    const { provider, calls } = fakeProvider([VALID_JSON], { maxInlineBytes: 10 });
    const big = { pageIndex: 0, mimeType: "image/jpeg", bytes: new Uint8Array(100) };
    const outcome = await runExtraction([big], provider, "fake-model");

    expect(outcome.status).toBe("failed");
    if (outcome.status !== "failed") return;
    expect(outcome.error).toMatch(/over the/);
    expect(outcome.retryable).toBe(false);
    expect(calls()).toBe(0); // never called the model, so never charged for it
  });

  it("fails cleanly when a page cannot be converted for the provider", async () => {
    const { provider, calls } = fakeProvider([VALID_JSON], {
      supportedMimeTypes: new Set(["application/pdf"]),
    });
    const tiff = { pageIndex: 0, mimeType: "image/tiff", bytes: new Uint8Array([1]) };
    const outcome = await runExtraction([tiff], provider, "fake-model");

    expect(outcome.status).toBe("failed");
    if (outcome.status !== "failed") return;
    expect(outcome.error).toMatch(/Could not prepare pages/);
    expect(calls()).toBe(0);
  });

  it("refuses a receipt with no pages", async () => {
    const { provider, calls } = fakeProvider([VALID_JSON]);
    const outcome = await runExtraction([], provider, "fake-model");
    expect(outcome.status).toBe("failed");
    expect(calls()).toBe(0);
  });

  it("records the prompt version so runs stay attributable", async () => {
    const { provider } = fakeProvider([VALID_JSON]);
    const outcome = await runExtraction([page], provider, "fake-model");
    expect(outcome.promptVersion).toMatch(/^\d{4}-\d{2}-\d{2}\.\d+$/);
  });

  it("sends every page in one request, with the instruction text last", async () => {
    const extract = vi.fn<ExtractionProvider["extract"]>().mockResolvedValue({
      modelName: "fake-model",
      rawResponse: {},
      text: VALID_JSON,
      inputTokens: null,
      outputTokens: null,
    });
    const { provider } = fakeProvider([], { extract });

    await runExtraction(
      [
        { pageIndex: 0, mimeType: "image/jpeg", bytes: new Uint8Array([1]) },
        { pageIndex: 1, mimeType: "image/jpeg", bytes: new Uint8Array([2]) },
        { pageIndex: 2, mimeType: "image/jpeg", bytes: new Uint8Array([3]) },
      ],
      provider,
      "fake-model",
    );

    expect(extract).toHaveBeenCalledTimes(1);
    const request = extract.mock.calls[0][0];
    expect(request.pages.map((p) => p.pageIndex)).toEqual([0, 1, 2]);
    expect(request.prompt).toContain("3 images/documents");
    expect(request.prompt).toContain("ONE single receipt");
  });
});
