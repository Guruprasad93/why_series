import "dotenv/config";

import { PrismaPg } from "@prisma/adapter-pg";

import { PrismaClient } from "../src/generated/prisma/client";

/**
 * Seeds the global product taxonomy (spec §9).
 *
 * Categories are shared across users and referenced by canonical items and
 * line items, so they must exist before any receipt is approved. Idempotent:
 * safe to re-run, and it never deletes a category a user may have assigned.
 */
const TAXONOMY: Array<{ name: string; slug: string; children?: Array<{ name: string; slug: string }> }> = [
  {
    name: "Fruits",
    slug: "fruits",
    children: [
      { name: "Fresh Fruit", slug: "fruits-fresh" },
      { name: "Dried Fruit", slug: "fruits-dried" },
    ],
  },
  {
    name: "Vegetables",
    slug: "vegetables",
    children: [
      { name: "Fresh Vegetables", slug: "vegetables-fresh" },
      { name: "Herbs", slug: "vegetables-herbs" },
    ],
  },
  {
    name: "Dairy",
    slug: "dairy",
    children: [
      { name: "Milk", slug: "dairy-milk" },
      { name: "Cheese", slug: "dairy-cheese" },
      { name: "Yogurt", slug: "dairy-yogurt" },
      { name: "Eggs", slug: "dairy-eggs" },
    ],
  },
  { name: "Meat", slug: "meat" },
  { name: "Seafood", slug: "seafood" },
  { name: "Grains", slug: "grains" },
  { name: "Bakery", slug: "bakery" },
  { name: "Snacks", slug: "snacks" },
  {
    name: "Beverages",
    slug: "beverages",
    children: [
      { name: "Coffee & Tea", slug: "beverages-coffee-tea" },
      { name: "Juice", slug: "beverages-juice" },
      { name: "Soft Drinks", slug: "beverages-soft-drinks" },
      { name: "Alcohol", slug: "beverages-alcohol" },
    ],
  },
  { name: "Frozen Foods", slug: "frozen" },
  {
    name: "Pantry",
    slug: "pantry",
    children: [
      { name: "Oils & Vinegars", slug: "pantry-oils" },
      { name: "Spices", slug: "pantry-spices" },
      { name: "Canned Goods", slug: "pantry-canned" },
      { name: "Condiments", slug: "pantry-condiments" },
    ],
  },
  { name: "Prepared Food", slug: "prepared" },
  { name: "Household", slug: "household" },
  { name: "Other", slug: "other" },
];

async function main() {
  const connectionString = process.env.DATABASE_URL;
  if (!connectionString) {
    throw new Error("DATABASE_URL is not set — see .env.example");
  }
  const prisma = new PrismaClient({ adapter: new PrismaPg({ connectionString }) });

  try {
    let created = 0;
    for (const category of TAXONOMY) {
      const parent = await prisma.category.upsert({
        where: { slug: category.slug },
        update: { name: category.name },
        create: { name: category.name, slug: category.slug },
      });
      created += 1;
      for (const child of category.children ?? []) {
        await prisma.category.upsert({
          where: { slug: child.slug },
          update: { name: child.name, parentCategoryId: parent.id },
          create: { name: child.name, slug: child.slug, parentCategoryId: parent.id },
        });
        created += 1;
      }
    }
    const total = await prisma.category.count();
    console.log(`Seeded ${created} categories (${total} total in database).`);
  } finally {
    await prisma.$disconnect();
  }
}

main().catch((error) => {
  console.error(error);
  process.exit(1);
});
