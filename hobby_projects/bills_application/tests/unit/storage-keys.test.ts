import { describe, expect, it } from "vitest";

import { buildStorageKey, keyBelongsToUser } from "@/lib/storage";
import { fingerprint, sha256 } from "@/lib/hash";
import { transactionFingerprintInput } from "@/lib/normalize/keys";

describe("buildStorageKey", () => {
  it("namespaces every object under its owner", () => {
    const key = buildStorageKey({
      userId: "user_123",
      receiptId: "rec_456",
      pageIndex: 0,
      sha256: "a".repeat(64),
      extension: ".JPG",
    });
    expect(key).toBe(`user_123/rec_456/0-${"a".repeat(16)}.jpg`);
  });
});

describe("keyBelongsToUser", () => {
  it("accepts the owner and rejects everyone else", () => {
    const key = "user_123/rec_456/0-abc.jpg";
    expect(keyBelongsToUser(key, "user_123")).toBe(true);
    expect(keyBelongsToUser(key, "user_999")).toBe(false);
  });

  it("is not fooled by a prefix that merely starts the same", () => {
    expect(keyBelongsToUser("user_1234/rec/0-a.jpg", "user_123")).toBe(false);
  });
});

describe("hashing", () => {
  it("hashes identical bytes identically and different bytes differently", () => {
    const a = sha256(new Uint8Array([1, 2, 3]));
    const b = sha256(new Uint8Array([1, 2, 3]));
    const c = sha256(new Uint8Array([1, 2, 4]));
    expect(a).toBe(b);
    expect(a).not.toBe(c);
    expect(a).toHaveLength(64);
  });

  it("builds a duplicate fingerprint from vendor, date and total", () => {
    const same = transactionFingerprintInput({
      vendorKey: "TRADER JOES",
      purchaseDate: "2026-11-20",
      totalAmount: "42.17",
    });
    const differentTotal = transactionFingerprintInput({
      vendorKey: "TRADER JOES",
      purchaseDate: "2026-11-20",
      totalAmount: "42.18",
    });
    expect(fingerprint(same)).toBe(fingerprint(same));
    expect(fingerprint(same)).not.toBe(fingerprint(differentTotal));
    expect(fingerprint(same)).toHaveLength(32);
  });
});
