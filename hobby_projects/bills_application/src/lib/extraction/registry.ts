import { modelEnv, providerApiKey, type ProviderName } from "@/env";

import { createAnthropicProvider } from "./providers/anthropic";
import { createGeminiProvider } from "./providers/gemini";
import { ProviderError, type ExtractionProvider } from "./types";

/**
 * Provider lookup.
 *
 * `EXTRACTION_PROVIDER` and `EXTRACTION_MODEL` decide which model runs; no code
 * path branches on the model. A missing API key fails here, with a message
 * naming the variable to set, rather than deep inside a request.
 */

const factories: Record<ProviderName, (apiKey: string) => ExtractionProvider> = {
  gemini: createGeminiProvider,
  anthropic: createAnthropicProvider,
};

const cache = new Map<string, ExtractionProvider>();

export function getProvider(name: ProviderName): ExtractionProvider {
  const cached = cache.get(name);
  if (cached) return cached;

  const apiKey = providerApiKey(name);
  if (!apiKey) {
    const variable = name === "gemini" ? "GEMINI_API_KEY" : "ANTHROPIC_API_KEY";
    throw new ProviderError(
      `${variable} is not set, so the "${name}" extraction provider cannot be used.`,
      name,
      false,
    );
  }

  const provider = factories[name](apiKey);
  cache.set(name, provider);
  return provider;
}

/** The provider and model configured for receipt extraction. */
export function getExtractionTarget(): { provider: ExtractionProvider; model: string } {
  const env = modelEnv();
  const provider = getProvider(env.EXTRACTION_PROVIDER);
  return { provider, model: env.EXTRACTION_MODEL ?? provider.defaultModel };
}

/** The provider and model configured for natural-language querying (phase 5). */
export function getQueryTarget(): { provider: ExtractionProvider; model: string } {
  const env = modelEnv();
  const provider = getProvider(env.QUERY_PROVIDER);
  return { provider, model: env.QUERY_MODEL ?? provider.defaultModel };
}

/** Clears the cache. Tests only. */
export function resetProviderCache(): void {
  cache.clear();
}
