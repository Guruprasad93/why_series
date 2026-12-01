import { betterAuth } from "better-auth";
import { prismaAdapter } from "better-auth/adapters/prisma";
import { nextCookies } from "better-auth/next-js";

import { authEnv } from "@/env";
import { db } from "@/lib/prisma";

/**
 * Better Auth server instance, created on first use.
 *
 * Google is the only sign-in method (spec §3): no password credentials, so no
 * password storage or reset flow to secure. Construction is lazy so that
 * importing this module does not require OAuth credentials to be present —
 * builds and type-checks run without secrets.
 */
function createAuth() {
  const env = authEnv();
  return betterAuth({
    appName: "Purchase Intelligence",
    baseURL: env.BETTER_AUTH_URL,
    secret: env.BETTER_AUTH_SECRET,
    database: prismaAdapter(db(), { provider: "postgresql" }),
    emailAndPassword: { enabled: false },
    socialProviders: {
      google: {
        clientId: env.GOOGLE_CLIENT_ID,
        clientSecret: env.GOOGLE_CLIENT_SECRET,
        prompt: "select_account",
      },
    },
    session: {
      expiresIn: 60 * 60 * 24 * 30, // 30 days
      updateAge: 60 * 60 * 24, // refresh the expiry at most once a day
    },
    // Keep last: makes cookies set inside Server Actions (e.g. signOut) stick.
    plugins: [nextCookies()],
  });
}

export type Auth = ReturnType<typeof createAuth>;
export type Session = Auth["$Infer"]["Session"];

let instance: Auth | null = null;

export function getAuth(): Auth {
  instance ??= createAuth();
  return instance;
}
