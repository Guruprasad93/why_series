-- A per-gram or per-millilitre price is a small number (~0.0006 for bananas),
-- so 6 decimal places left only three significant figures for comparing
-- vendors. Widening is lossless: existing values keep their value.
ALTER TABLE "LineItem" ALTER COLUMN "normalizedUnitPrice" TYPE DECIMAL(18,10);
