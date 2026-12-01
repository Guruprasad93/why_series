import Anthropic from "@anthropic-ai/sdk";

import {
  ProviderError,
  type ExtractionProvider,
  type ExtractionRequest,
  type ProviderResult,
} from "../types";

/**
 * Claude adapter — the second provider, so extraction accuracy can be compared
 * across models without touching anything but configuration.
 *
 * Images go in as `image` blocks and PDFs as `document` blocks. Claude does not
 * accept HEIC, so `convertPagesForProvider` transcodes those before they get
 * here (that is what `supportedMimeTypes` is for).
 */

const IMAGE_MIME_TYPES = ["image/png", "image/jpeg", "image/webp", "image/gif"] as const;
const DOCUMENT_MIME_TYPES = ["application/pdf"] as const;

export const ANTHROPIC_DEFAULT_MODEL = "claude-opus-5-5";

/** The Messages API caps a request at 32 MB. */
const MAX_INLINE_BYTES = 28 * 1024 * 1024;

type ImageMediaType = (typeof IMAGE_MIME_TYPES)[number];

export function createAnthropicProvider(apiKey: string): ExtractionProvider {
  const client = new Anthropic({ apiKey });

  return {
    name: "anthropic",
    defaultModel: ANTHROPIC_DEFAULT_MODEL,
    supportedMimeTypes: new Set<string>([...IMAGE_MIME_TYPES, ...DOCUMENT_MIME_TYPES]),
    maxInlineBytes: MAX_INLINE_BYTES,
    enforcesSchema: true,

    async extract(request: ExtractionRequest, model: string): Promise<ProviderResult> {
      const content: Anthropic.ContentBlockParam[] = [];

      for (const page of request.pages) {
        const data = Buffer.from(page.bytes).toString("base64");
        if (page.mimeType === "application/pdf") {
          content.push({
            type: "document",
            source: { type: "base64", media_type: "application/pdf", data },
          });
        } else {
          content.push({
            type: "image",
            source: { type: "base64", media_type: page.mimeType as ImageMediaType, data },
          });
        }
      }

      content.push({ type: "text", text: request.prompt });

      if (request.repair) {
        content.push({ type: "text", text: request.repair.previousText });
        content.push({ type: "text", text: request.repair.validationError });
      }

      try {
        // Streamed: a long multi-page receipt with a large max_tokens can
        // otherwise outlive the HTTP timeout.
        const stream = client.messages.stream({
          model,
          max_tokens: 32000,
          system: request.systemInstruction,
          messages: [{ role: "user", content }],
          output_config: {
            effort: "high",
            format: {
              type: "json_schema",
              schema: request.jsonSchema,
            },
          },
          betas: ["server-side-fallback-2026-07-01"],
          fallbacks: "default",
        } as never);

        const message = (await stream.finalMessage()) as Anthropic.Message;

        if (message.stop_reason === "refusal") {
          throw new ProviderError(
            `Claude declined to process this receipt (${message.stop_details?.category ?? "unspecified"})`,
            "anthropic",
            false,
          );
        }

        const text = message.content
          .filter((block): block is Anthropic.TextBlock => block.type === "text")
          .map((block) => block.text)
          .join("");

        if (text.trim().length === 0) {
          throw new ProviderError("Claude returned an empty response", "anthropic", true);
        }

        return {
          modelName: message.model ?? model,
          rawResponse: message as unknown,
          text,
          inputTokens: message.usage?.input_tokens ?? null,
          outputTokens: message.usage?.output_tokens ?? null,
        };
      } catch (error) {
        if (error instanceof ProviderError) throw error;
        throw new ProviderError(
          `Claude request failed: ${error instanceof Error ? error.message : String(error)}`,
          "anthropic",
          isRetryable(error),
          { cause: error },
        );
      }
    },
  };
}

function isRetryable(error: unknown): boolean {
  const status = (error as { status?: number })?.status;
  if (typeof status === "number") return status === 408 || status === 429 || status >= 500;
  const message = error instanceof Error ? error.message.toLowerCase() : "";
  return (
    message.includes("timeout") || message.includes("econnreset") || message.includes("fetch failed")
  );
}
