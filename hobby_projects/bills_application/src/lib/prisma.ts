import { PrismaPg } from "@prisma/adapter-pg";

import { databaseEnv } from "@/env";
import { PrismaClient } from "@/generated/prisma/client";

/**
 * Database clients, created on first use.
 *
 * Lazy on purpose: importing this module must not require a configured
 * environment, so `next build` and `tsc` work without secrets.
 *
 * Query logging is limited to warnings and errors — receipt rows contain
 * purchase details and query logs would leak them (spec §17).
 */

const globalForPrisma = globalThis as unknown as {
  prisma?: PrismaClient;
  prismaReadOnly?: PrismaClient;
};

/** The primary read/write client. */
export function db(): PrismaClient {
  globalForPrisma.prisma ??= new PrismaClient({
    adapter: new PrismaPg({ connectionString: databaseEnv().DATABASE_URL }),
    log: ["warn", "error"],
  });
  return globalForPrisma.prisma;
}

/**
 * Read-only client for analytics and natural-language queries.
 *
 * Falls back to the primary connection when DATABASE_URL_READONLY is unset, so
 * analytics work before the read-only role exists — that role is defence in
 * depth, not the only thing keeping those queries read-only.
 */
export function readOnlyDb(): PrismaClient {
  const url = databaseEnv().DATABASE_URL_READONLY;
  if (!url) return db();
  globalForPrisma.prismaReadOnly ??= new PrismaClient({
    adapter: new PrismaPg({ connectionString: url }),
    log: ["warn", "error"],
  });
  return globalForPrisma.prismaReadOnly;
}
