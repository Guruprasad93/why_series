-- Review edits saved without approving (spec §7).
-- Nullable, so existing receipts are unaffected and no backfill is needed.
ALTER TABLE "Receipt" ADD COLUMN "reviewDraft" JSONB;
