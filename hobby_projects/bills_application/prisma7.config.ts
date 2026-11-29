import "dotenv/config";
import { defineConfig } from "prisma/config";

export default defineConfig({
  schema: "prisma/schema.prisma",
  migrations: {
    path: "prisma/migrations",
    seed: "tsx prisma/seed.ts",
  },
  datasource: {
    // Migrations need a direct (unpooled) connection; the app uses the pooled
    // one. Supabase hands out both — see .env.example.
    url: process.env["DIRECT_URL"] ?? process.env["DATABASE_URL"],
  },
});
