import { convertPageForProvider } from "@/lib/files";

import { normalizeExtraction, type NormalizedExtraction } from "./normalize";
import {
  PROMPT_VERSION,
  SYSTEM_INSTRUCTION,
  buildExtractionPrompt,
  buildRepairPrompt,
} from "./prompt";
import { ReceiptExtractionSchema, receiptJsonSchema } from "./schema";
import {
  ExtractionValidationError,
  ProviderError,
  type ExtractionPage,
  type ExtractionProvider,
  type ProviderResult,
} from "./types";

/**
 * Runs one extraction attempt end to end: pages in, validated extraction out.
 *
 * Validation is ours, not the provider's. Providers that enforce a schema still
 * return the occasional unparseable or schema-violating response, and providers
 * that do not enforce one must behave identically here. On a validation
 * failure we retry exactly once with the error fed back, then give up —
 * a loop that keeps paying for the same broken answer helps nobody.
 */

export type ExtractionOutcome =
  | {
      status: "succeeded";
      extraction: NormalizedExtraction;
      providerName: string;
      modelName: string;
      promptVersion: string;
      rawResponse: unknown;
      inputTokens: number | null;
      outputTokens: number | null;
      attempts: number;
      latencyMs: number;
    }
  | {
      status: "failed";
      providerName: string;
      modelName: string;
      promptVersion: string;
      /** Whatever the provider did return, kept for debugging. */
      rawResponse: unknown;
      error: string;
      retryable: boolean;
      attempts: number;
      latencyMs: number;
    };

/** Strips code fences some models wrap JSON in, without altering the JSON. */
function unwrapJson(text: string): string {
  const trimmed = text.trim();
  const fenced = /^```(?:json)?\s*([\s\S]*?)\s*```$/.exec(trimmed);
  return (fenced ? fenced[1] : trimmed).trim();
}

function describeValidationError(error: unknown, text: string): string {
  if (error instanceof SyntaxError) {
    return `The response was not valid JSON: ${error.message}`;
  }
  if (typeof error === "object" && error !== null && "issues" in error) {
    const issues = (error as { issues: Array<{ path: unknown[]; message: string }> }).issues
      .slice(0, 10)
      .map((issue) => `  - ${issue.path.join(".") || "(root)"}: ${issue.message}`)
      .join("\n");
    return `The JSON did not match the required structure:\n${issues}`;
  }
  return `The response could not be read (${text.slice(0, 120)}…)`;
}

function parseAndValidate(text: string): NormalizedExtraction {
  const json = unwrapJson(text);
  let parsed: unknown;
  try {
    parsed = JSON.parse(json);
  } catch (error) {
    throw new ExtractionValidationError(describeValidationError(error, json), text);
  }
  const result = ReceiptExtractionSchema.safeParse(parsed);
  if (!result.success) {
    throw new ExtractionValidationError(describeValidationError(result.error, json), text);
  }
  return normalizeExtraction(result.data);
}

export async function runExtraction(
  pages: ExtractionPage[],
  provider: ExtractionProvider,
  model: string,
): Promise<ExtractionOutcome> {
  const startedAt = Date.now();
  const base = { providerName: provider.name, modelName: model, promptVersion: PROMPT_VERSION };

  if (pages.length === 0) {
    return {
      ...base,
      status: "failed",
      rawResponse: null,
      error: "This receipt has no pages to extract",
      retryable: false,
      attempts: 0,
      latencyMs: 0,
    };
  }

  let prepared: ExtractionPage[];
  try {
    prepared = await Promise.all(
      pages.map(async (page) => {
        const converted = await convertPageForProvider(page, provider.supportedMimeTypes);
        return { pageIndex: page.pageIndex, mimeType: converted.mimeType, bytes: converted.bytes };
      }),
    );
  } catch (error) {
    return {
      ...base,
      status: "failed",
      rawResponse: null,
      error: `Could not prepare pages for ${provider.name}: ${
        error instanceof Error ? error.message : String(error)
      }`,
      retryable: false,
      attempts: 0,
      latencyMs: Date.now() - startedAt,
    };
  }

  const totalBytes = prepared.reduce((sum, page) => sum + page.bytes.byteLength, 0);
  if (totalBytes > provider.maxInlineBytes) {
    return {
      ...base,
      status: "failed",
      rawResponse: null,
      error: `These pages total ${(totalBytes / 1024 / 1024).toFixed(1)} MB, over the ${(
        provider.maxInlineBytes /
        1024 /
        1024
      ).toFixed(0)} MB limit for one request. Split the receipt or upload smaller images.`,
      retryable: false,
      attempts: 0,
      latencyMs: Date.now() - startedAt,
    };
  }

  const request = {
    pages: prepared,
    jsonSchema: receiptJsonSchema(),
    systemInstruction: SYSTEM_INSTRUCTION,
    prompt: buildExtractionPrompt(prepared.length),
  };

  let attempts = 0;
  let lastResult: ProviderResult | null = null;
  // Function-scoped: two receipts extracting at once must not share this.
  let lastValidationError: string | null = null;

  for (let attempt = 0; attempt < 2; attempt += 1) {
    attempts += 1;
    try {
      const result = await provider.extract(
        attempt === 0
          ? request
          : {
              ...request,
              repair: {
                previousText: lastResult?.text ?? "",
                validationError: buildRepairPrompt(lastValidationError ?? "unknown error"),
              },
            },
        model,
      );
      lastResult = result;

      const extraction = parseAndValidate(result.text);
      return {
        ...base,
        status: "succeeded",
        modelName: result.modelName,
        extraction,
        rawResponse: result.rawResponse,
        inputTokens: result.inputTokens,
        outputTokens: result.outputTokens,
        attempts,
        latencyMs: Date.now() - startedAt,
      };
    } catch (error) {
      if (error instanceof ExtractionValidationError) {
        lastValidationError = error.message;
        if (attempt === 0) continue; // one repair attempt, then stop
        return {
          ...base,
          modelName: lastResult?.modelName ?? model,
          status: "failed",
          rawResponse: lastResult?.rawResponse ?? null,
          error: `The model's output could not be validated after a repair attempt. ${error.message}`,
          retryable: true,
          attempts,
          latencyMs: Date.now() - startedAt,
        };
      }

      const providerError =
        error instanceof ProviderError
          ? error
          : new ProviderError(
              error instanceof Error ? error.message : String(error),
              provider.name,
              false,
            );
      return {
        ...base,
        status: "failed",
        rawResponse: lastResult?.rawResponse ?? null,
        error: providerError.message,
        retryable: providerError.retryable,
        attempts,
        latencyMs: Date.now() - startedAt,
      };
    }
  }

  return {
    ...base,
    status: "failed",
    rawResponse: lastResult?.rawResponse ?? null,
    error: "Extraction did not complete",
    retryable: true,
    attempts,
    latencyMs: Date.now() - startedAt,
  };
}
