import "dotenv/config";

import { db } from "../src/lib/prisma";

/** Read-only sanity check of the deployed schema. */
async function main() {
  const prisma = db();
  const tables = await prisma.$queryRaw<Array<{ table_name: string }>>`
    SELECT table_name FROM information_schema.tables
    WHERE table_schema = 'public' AND table_type = 'BASE TABLE'
    ORDER BY table_name`;
  const indexes = await prisma.$queryRaw<Array<{ n: bigint }>>`
    SELECT count(*)::bigint AS n FROM pg_indexes WHERE schemaname = 'public'`;
  const fks = await prisma.$queryRaw<Array<{ n: bigint }>>`
    SELECT count(*)::bigint AS n FROM information_schema.table_constraints
    WHERE constraint_schema = 'public' AND constraint_type = 'FOREIGN KEY'`;

  console.log(`tables (${tables.length}): ${tables.map((t) => t.table_name).join(", ")}`);
  console.log(`indexes: ${indexes[0].n}, foreign keys: ${fks[0].n}`);
  console.log(`categories seeded: ${await prisma.category.count()}`);
  console.log(`users: ${await prisma.user.count()}, receipts: ${await prisma.receipt.count()}`);
  await prisma.$disconnect();
}

main().catch((error) => {
  console.error(error);
  process.exit(1);
});
