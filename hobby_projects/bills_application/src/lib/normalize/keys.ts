/**
 * Match keys for vendor and item normalization (spec §8.1, §8.2).
 *
 * A key is a deterministic, lossy fingerprint of a printed string. Two strings
 * with the same key are treated as the same thing without asking the user;
 * anything else needs either an existing alias or confirmation. Keys are
 * therefore deliberately conservative — they fold away formatting noise, not
 * meaning. "MILK 2%" and "MILK WHOLE" must never collide.
 */

/** Legal suffixes that carry no identity ("Trader Joe's Inc." == "Trader Joe's"). */
const COMPANY_SUFFIXES = new Set([
  "inc",
  "incorporated",
  "llc",
  "llp",
  "ltd",
  "limited",
  "co",
  "corp",
  "corporation",
  "company",
  "gmbh",
  "pvt",
  "plc",
]);

/** Apostrophes are deleted, not spaced: "JOE'S" must fold to "JOES", not "JOE S". */
const APOSTROPHES = /['’ʼ´`]/g;

function foldText(value: string): string {
  return value
    .normalize("NFKD")
    .replace(/[̀-ͯ]/g, "") // strip diacritics
    .toUpperCase()
    .replace(APOSTROPHES, "")
    .replace(/&/g, " AND ")
    .replace(/[^A-Z0-9%./ ]+/g, " ") // keep % and . and / — they carry meaning in item names
    .replace(/\s+/g, " ")
    .trim();
}

/**
 * Vendor key: folds case, punctuation, legal suffixes and store numbers.
 *
 * "TRADER JOE'S", "Trader Joe's Inc." and "TRADER JOES #123" all key to
 * "TRADER JOES".
 */
export function vendorKey(rawName: string): string {
  let text = rawName
    .normalize("NFKD")
    .replace(/[̀-ͯ]/g, "")
    .toUpperCase()
    .replace(APOSTROPHES, "")
    .replace(/&/g, " AND ")
    // Store/branch numbers: "#123", "STORE 123", "NO. 42"
    .replace(/#\s*\d+/g, " ")
    .replace(/\bSTORE\s*(?:NO\.?|#)?\s*\d+\b/g, " ")
    .replace(/\b(?:NO|NR)\.?\s*\d+\b/g, " ")
    .replace(/[^A-Z0-9 ]+/g, " ")
    .replace(/\s+/g, " ")
    .trim();

  const tokens = text
    .split(" ")
    .filter((token) => token.length > 0)
    .filter((token) => !COMPANY_SUFFIXES.has(token.toLowerCase()));

  // A trailing bare number is almost always a branch id ("APNI MANDI 7").
  while (tokens.length > 1 && /^\d+$/.test(tokens[tokens.length - 1])) {
    tokens.pop();
  }

  text = tokens.join(" ");
  return text;
}

/**
 * Item key: folds case, punctuation and whitespace only.
 *
 * Size and variant tokens are preserved on purpose — "AVOCADO 4CT" and
 * "AVOCADO" key differently, and mapping them to one canonical item is a
 * decision for the matcher (with user confirmation), not for the key.
 */
export function itemKey(rawDescription: string): string {
  return foldText(rawDescription)
    .replace(/\s*\.\s*/g, ".")
    .replace(/\.$/, "")
    .trim();
}

/** Bigram set of a folded string, used by `similarity`. */
function bigrams(value: string): Map<string, number> {
  const normalized = value.replace(/\s+/g, " ");
  const counts = new Map<string, number>();
  for (let i = 0; i < normalized.length - 1; i += 1) {
    const gram = normalized.slice(i, i + 2);
    counts.set(gram, (counts.get(gram) ?? 0) + 1);
  }
  return counts;
}

/**
 * Sørensen–Dice coefficient over character bigrams, in [0, 1].
 *
 * Used to *suggest* mappings during review. It never auto-merges on its own;
 * the caller applies a threshold and asks the user below it (spec §8.2).
 */
export function similarity(a: string, b: string): number {
  const left = foldText(a);
  const right = foldText(b);
  if (!left || !right) return 0;
  if (left === right) return 1;
  if (left.length < 2 || right.length < 2) return left === right ? 1 : 0;

  const leftGrams = bigrams(left);
  const rightGrams = bigrams(right);
  let intersection = 0;
  let leftTotal = 0;
  let rightTotal = 0;
  for (const count of leftGrams.values()) leftTotal += count;
  for (const [gram, count] of rightGrams) {
    rightTotal += count;
    const inLeft = leftGrams.get(gram);
    if (inLeft) intersection += Math.min(inLeft, count);
  }
  return (2 * intersection) / (leftTotal + rightTotal);
}

/**
 * Confidence threshold above which a suggested mapping may be applied without
 * asking. Below it, the review screen asks the user to confirm.
 */
export const AUTO_MAP_SIMILARITY_THRESHOLD = 0.95;

/** Numeric and percentage tokens — the ones that encode size and variant. */
function quantityTokens(value: string): string[] {
  return (foldText(value).match(/\d+(?:\.\d+)?%?/g) ?? []).sort();
}

/**
 * Drops a plural "s"/"es" so "AVOCADOS" and "AVOCADO" compare equal.
 *
 * Deliberately crude, and only used for auto-map decisions — never for keys.
 * Short tokens and "-ss" endings are left alone ("GLASS" stays "GLASS").
 */
function singularize(token: string): string {
  if (token.length > 4 && token.endsWith("ES") && !token.endsWith("SES")) {
    return token.slice(0, -2);
  }
  if (token.length > 3 && token.endsWith("S") && !token.endsWith("SS")) {
    return token.slice(0, -1);
  }
  return token;
}

/** Folded, singularized word sequence used to compare two descriptions. */
function wordFold(value: string): string {
  return foldText(value).split(" ").map(singularize).join(" ");
}

/**
 * Whether two descriptions may be mapped to the same canonical item without
 * asking the user.
 *
 * String similarity alone is not enough: "MILK 2%" and "MILK 1%" are 0.86
 * similar but are different products, and "CHEDDAR 1 LB" vs "CHEDDAR 2 LB"
 * scores even higher. So a mismatch in numeric or percentage tokens blocks
 * auto-mapping outright, however similar the strings look — size and variant
 * are exactly where a silent merge corrupts price comparisons (spec §8.2).
 */
export function canAutoMap(a: string, b: string): boolean {
  const left = quantityTokens(a);
  const right = quantityTokens(b);
  if (left.length !== right.length || left.some((token, i) => token !== right[i])) {
    return false;
  }
  // Plural/singular and formatting variants of the same wording.
  if (wordFold(a) === wordFold(b)) return true;
  return similarity(a, b) >= AUTO_MAP_SIMILARITY_THRESHOLD;
}

/** Stable fingerprint for duplicate-receipt detection (spec §12). */
export function transactionFingerprintInput(params: {
  vendorKey: string | null;
  purchaseDate: string | null;
  totalAmount: string | null;
}): string {
  return [params.vendorKey ?? "", params.purchaseDate ?? "", params.totalAmount ?? ""].join("|");
}
