import { createHash } from "node:crypto";

/** SHA-256 of uploaded bytes, used for duplicate detection and storage keys. */
export function sha256(bytes: Uint8Array | ArrayBuffer | string): string {
  const input =
    typeof bytes === "string"
      ? Buffer.from(bytes, "utf8")
      : bytes instanceof ArrayBuffer
        ? Buffer.from(new Uint8Array(bytes))
        : Buffer.from(bytes);
  return createHash("sha256").update(input).digest("hex");
}

/** Short, stable hash for transaction fingerprints. */
export function fingerprint(input: string): string {
  return createHash("sha256").update(input, "utf8").digest("hex").slice(0, 32);
}
