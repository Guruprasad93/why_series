/**
 * Provider-independent contract for receipt extraction.
 *
 * Adding a model means adding one adapter that satisfies `ExtractionProvider`.
 * The schema, prompt, validation, repair retry and persistence are shared, so
 * no provider can quietly behave differently in those respects.
 */

/** One page of a receipt, already loaded into memory. */
export type ExtractionPage = {
  pageIndex: number;
  mimeType: string;
  bytes: Uint8Array;
};

export type ExtractionRequest = {
  pages: ExtractionPage[];
  /** JSON Schema the provider should constrain its output to, when supported. */
  jsonSchema: Record<string, unknown>;
  systemInstruction: string;
  prompt: string;
  /** Set on a repair attempt: the previous raw text and why it was rejected. */
  repair?: { previousText: string; validationError: string };
};

export type ProviderResult = {
  /** Model identifier actually used. */
  modelName: string;
  /** The provider's response, stored verbatim and never overwritten (spec §11). */
  rawResponse: unknown;
  /** The JSON text to validate. */
  text: string;
  inputTokens: number | null;
  outputTokens: number | null;
};

export interface ExtractionProvider {
  readonly name: "gemini" | "anthropic";
  readonly defaultModel: string;
  /** Media types this provider accepts directly; anything else must be converted. */
  readonly supportedMimeTypes: ReadonlySet<string>;
  /** Maximum total bytes that may be sent inline in one request. */
  readonly maxInlineBytes: number;
  /** True when the provider enforces the JSON Schema itself. */
  readonly enforcesSchema: boolean;
  extract(request: ExtractionRequest, model: string): Promise<ProviderResult>;
}

/** Thrown for provider-side failures (auth, quota, timeouts, refusals). */
export class ProviderError extends Error {
  constructor(
    message: string,
    readonly provider: string,
    readonly retryable: boolean,
    options?: { cause?: unknown },
  ) {
    super(message, options);
    this.name = "ProviderError";
  }
}

/** Thrown when a provider's output could not be validated, even after repair. */
export class ExtractionValidationError extends Error {
  constructor(
    message: string,
    readonly rawText: string,
  ) {
    super(message);
    this.name = "ExtractionValidationError";
  }
}
