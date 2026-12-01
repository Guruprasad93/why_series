import { z } from "zod";

/**
 * Server-side environment configuration.
 *
 * This module must never be imported from a Client Component — it reads secrets.
 *
 * Validation is scoped and lazy: each accessor validates only the variables its
 * own concern needs, on first use. That means a script or test that only talks
 * to the database does not need Google OAuth credentials to run, and a
 * misconfiguration names the variables that are actually missing.
 *
 * Set `SKIP_ENV_VALIDATION=1` to bypass validation entirely (CI builds).
 */

const skipValidation = () => process.env.SKIP_ENV_VALIDATION === "1";

function scoped<T extends z.ZodType>(name: string, schema: T) {
  let cached: z.infer<T> | null = null;
  return (): z.infer<T> => {
    if (cached) return cached;
    if (skipValidation()) {
      cached = process.env as unknown as z.infer<T>;
      return cached;
    }
    const parsed = schema.safeParse(process.env);
    if (!parsed.success) {
      const issues = parsed.error.issues
        .map((issue) => `  - ${issue.path.join(".") || "(root)"}: ${issue.message}`)
        .join("\n");
      throw new Error(
        `Missing or invalid ${name} environment variables:\n${issues}\n\nSee .env.example.`,
      );
    }
    cached = parsed.data;
    return cached;
  };
}

/** Database connections. DATABASE_URL is pooled; DIRECT_URL is for migrations. */
const databaseSchema = z.object({
  DATABASE_URL: z.string().min(1),
  DIRECT_URL: z.string().min(1).optional(),
  /** Read-only role used only by analytics / natural-language queries. */
  DATABASE_URL_READONLY: z.string().min(1).optional(),
});

export const databaseEnv = scoped("database", databaseSchema);

/** Google SSO and session signing. */
const authSchema = z.object({
  BETTER_AUTH_SECRET: z
    .string()
    .min(32, "must be at least 32 characters (generate with `openssl rand -base64 32`)"),
  BETTER_AUTH_URL: z.url(),
  GOOGLE_CLIENT_ID: z.string().min(1),
  GOOGLE_CLIENT_SECRET: z.string().min(1),
});

export const authEnv = scoped("authentication", authSchema);

/**
 * Private receipt storage.
 *
 * Uses Supabase's current `sb_secret_…` key (SUPABASE_SECRET_KEY). This app has
 * no browser-side Supabase client — every object is read and written by server
 * code and handed to the browser as a short-lived signed URL — so the
 * publishable key is not needed at all, and RLS on storage is not what keeps
 * receipts private: the ownership check in `lib/storage.ts` is.
 *
 * The legacy `service_role` JWT is still accepted so an older `.env` keeps
 * working.
 */
const storageSchema = z.preprocess(
  (raw) => {
    const env = raw as Record<string, string | undefined>;
    return {
      ...env,
      SUPABASE_SECRET_KEY: env.SUPABASE_SECRET_KEY ?? env.SUPABASE_SERVICE_ROLE_KEY,
    };
  },
  z.object({
    SUPABASE_URL: z.url(),
    SUPABASE_SECRET_KEY: z
      .string()
      .min(1, "set SUPABASE_SECRET_KEY (an sb_secret_… key from Supabase → API Keys)"),
    SUPABASE_STORAGE_BUCKET: z.string().min(1).default("receipts"),
  }),
);

export const storageEnv = scoped("storage", storageSchema);

export const PROVIDERS = ["gemini", "anthropic"] as const;
export type ProviderName = (typeof PROVIDERS)[number];

/**
 * Model configuration for receipt extraction and for the natural-language
 * query interface. Provider and model are config, never code paths.
 */
const modelSchema = z.object({
  EXTRACTION_PROVIDER: z.enum(PROVIDERS).default("gemini"),
  EXTRACTION_MODEL: z.string().min(1).optional(),
  QUERY_PROVIDER: z.enum(PROVIDERS).default("gemini"),
  QUERY_MODEL: z.string().min(1).optional(),
});

export const modelEnv = scoped("model", modelSchema);

/** Per-provider API keys, resolved by the provider registry. */
export function providerApiKey(provider: ProviderName): string | undefined {
  const key = provider === "gemini" ? process.env.GEMINI_API_KEY : process.env.ANTHROPIC_API_KEY;
  return key && key.length > 0 ? key : undefined;
}

/** USDA FoodData Central key. Absent => nutrition is recorded as unavailable. */
export function usdaApiKey(): string | undefined {
  const key = process.env.USDA_FDC_API_KEY;
  return key && key.length > 0 ? key : undefined;
}

/**
 * Which configuration groups are missing or invalid, without throwing.
 *
 * Used by the sign-in screen to show a setup checklist on first run instead of
 * a stack trace. Reports variable *names* only — never values.
 */
export function missingConfig(): Array<{ scope: string; keys: string[] }> {
  if (skipValidation()) return [];
  const groups: Array<{ scope: string; schema: z.ZodType }> = [
    { scope: "database", schema: databaseSchema },
    { scope: "authentication", schema: authSchema },
    { scope: "storage", schema: storageSchema },
  ];
  const result: Array<{ scope: string; keys: string[] }> = [];
  for (const { scope, schema } of groups) {
    const parsed = schema.safeParse(process.env);
    if (!parsed.success) {
      const keys = [
        ...new Set(parsed.error.issues.map((issue) => String(issue.path[0] ?? "(root)"))),
      ];
      result.push({ scope, keys });
    }
  }
  return result;
}
