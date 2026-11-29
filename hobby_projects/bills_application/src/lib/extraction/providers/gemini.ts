import { GoogleGenAI } from "@google/genai";

import {
  ProviderError,
  type ExtractionProvider,
  type ExtractionRequest,
  type ProviderResult,
} from "../types";

/**
 * Gemini adapter (default provider).
 *
 * Uses the Interactions API: pages go in as `image`/`document` content parts
 * with the instruction text last, and `response_format` carries the JSON
 * Schema. HEIC and HEIF are accepted natively, so photos straight off an
 * iPhone need no conversion here.
 */

const IMAGE_MIME_TYPES = [
  "image/png",
  "image/jpeg",
  "image/webp",
  "image/heic",
  "image/heif",
  "image/gif",
] as const;

const DOCUMENT_MIME_TYPES = ["application/pdf"] as const;

export const GEMINI_DEFAULT_MODEL = "gemini-3.8-flash";

/**
 * How hard the model thinks before answering.
 *
 * Transcribing a receipt is a perception task, not a reasoning one, and deep
 * thinking mostly costs latency here — a single page took ~150s at the default
 * level. Override with GEMINI_THINKING_LEVEL when a receipt needs more.
 */
const THINKING_LEVELS = ["minimal", "low", "medium", "high", "xhigh"] as const;
const DEFAULT_THINKING_LEVEL = "low";

function thinkingLevel(): string {
  const configured = process.env.GEMINI_THINKING_LEVEL;
  return configured && (THINKING_LEVELS as readonly string[]).includes(configured)
    ? configured
    : DEFAULT_THINKING_LEVEL;
}

/** The Interactions API caps a single inline request at 20 MB in total. */
const MAX_INLINE_BYTES = 18 * 1024 * 1024;

function toBase64(bytes: Uint8Array): string {
  return Buffer.from(bytes).toString("base64");
}

export function createGeminiProvider(apiKey: string): ExtractionProvider {
  const client = new GoogleGenAI({ apiKey });

  return {
    name: "gemini",
    defaultModel: GEMINI_DEFAULT_MODEL,
    supportedMimeTypes: new Set<string>([...IMAGE_MIME_TYPES, ...DOCUMENT_MIME_TYPES]),
    maxInlineBytes: MAX_INLINE_BYTES,
    enforcesSchema: true,

    async extract(request: ExtractionRequest, model: string): Promise<ProviderResult> {
      // The Interactions API takes a list of *steps*, each wrapping content
      // parts — not a bare list of parts. One user_input step holds the whole
      // receipt so the model sees the pages as a single turn.
      const content: Array<Record<string, unknown>> = [];

      for (const page of request.pages) {
        const data = toBase64(page.bytes);
        if (page.mimeType === "application/pdf") {
          content.push({ type: "document", mime_type: page.mimeType, data });
        } else {
          content.push({ type: "image", mime_type: page.mimeType, data });
        }
      }

      // Instruction last, after the pages.
      content.push({ type: "text", text: request.prompt });

      if (request.repair) {
        content.push({ type: "text", text: request.repair.previousText });
        content.push({ type: "text", text: request.repair.validationError });
      }

      const input = [{ type: "user_input", content }];

      let interaction;
      try {
        interaction = await client.interactions.create({
          model,
          system_instruction: request.systemInstruction,
          input: input as never,
          generation_config: { thinking_level: thinkingLevel() },
          response_format: {
            type: "text",
            mime_type: "application/json",
            schema: request.jsonSchema,
          },
        });
      } catch (error) {
        throw new ProviderError(
          `Gemini request failed: ${error instanceof Error ? error.message : String(error)}`,
          "gemini",
          isRetryable(error),
          { cause: error },
        );
      }

      if (interaction.status !== "completed") {
        throw new ProviderError(
          `Gemini returned status "${interaction.status}"${
            interaction.errors?.length
              ? `: ${interaction.errors.map((e) => JSON.stringify(e)).join("; ")}`
              : ""
          }`,
          "gemini",
          interaction.status === "in_progress" || interaction.status === "queued",
        );
      }

      const text = interaction.output_text ?? "";
      if (text.trim().length === 0) {
        throw new ProviderError("Gemini returned an empty response", "gemini", true);
      }

      return {
        modelName: typeof interaction.model === "string" ? interaction.model : model,
        rawResponse: interaction as unknown,
        text,
        inputTokens: interaction.usage?.total_input_tokens ?? null,
        outputTokens: interaction.usage?.total_output_tokens ?? null,
      };
    },
  };
}

/** Rate limits, timeouts and 5xx are worth retrying; bad keys and bad requests are not. */
function isRetryable(error: unknown): boolean {
  const status = (error as { status?: number })?.status;
  if (typeof status === "number") return status === 429 || status >= 500;
  const message = error instanceof Error ? error.message.toLowerCase() : "";
  return (
    message.includes("timeout") ||
    message.includes("etimedout") ||
    message.includes("econnreset") ||
    message.includes("fetch failed")
  );
}
