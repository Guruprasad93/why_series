import "dotenv/config";

import { sha256 } from "../src/lib/hash";
import {
  buildStorageKey,
  createSignedUrl,
  downloadObject,
  ensureBucket,
  publicUrlForTesting,
  removeObject,
  uploadObject,
} from "../src/lib/storage";

/**
 * Proves the storage layer end-to-end against the real bucket:
 *   1. the private bucket exists (creates it if not),
 *   2. an object can be uploaded and read back,
 *   3. a signed URL serves it,
 *   4. the unsigned public URL does NOT serve it,
 *   5. signing another user's key is refused,
 *   6. the test object is cleaned up.
 *
 * Run with: npm run storage:check
 */
async function main() {
  const userId = "storage-check";
  const bytes = new TextEncoder().encode(`storage round-trip ${new Date().toISOString()}`);
  const key = buildStorageKey({
    userId,
    receiptId: `check-${Date.now()}`,
    pageIndex: 0,
    sha256: sha256(bytes),
    extension: "txt",
  });

  const bucket = await ensureBucket();
  console.log(
    bucket.created
      ? `✓ created private bucket "${bucket.name}"`
      : `✓ private bucket "${bucket.name}" already exists`,
  );

  await uploadObject({ key, body: bytes, contentType: "text/plain" });
  console.log(`✓ uploaded ${key}`);

  const roundTripped = await downloadObject(key);
  if (new TextDecoder().decode(roundTripped) !== new TextDecoder().decode(bytes)) {
    throw new Error("downloaded bytes did not match what was uploaded");
  }
  console.log("✓ downloaded the same bytes back");

  const signedUrl = await createSignedUrl(key, userId, 60);
  const signedResponse = await fetch(signedUrl);
  if (!signedResponse.ok) {
    throw new Error(`signed URL returned ${signedResponse.status}`);
  }
  console.log("✓ signed URL serves the object");

  const publicResponse = await fetch(publicUrlForTesting(key));
  if (publicResponse.ok) {
    throw new Error(
      `SECURITY: the bucket served ${key} without a signature (status ${publicResponse.status}). It must be private.`,
    );
  }
  console.log(`✓ unsigned public URL refused the object (${publicResponse.status})`);

  let refused = false;
  try {
    await createSignedUrl(key, "someone-else", 60);
  } catch {
    refused = true;
  }
  if (!refused) throw new Error("SECURITY: signed a URL for an object owned by another user");
  console.log("✓ refused to sign another user's object");

  await removeObject(key);
  console.log("✓ cleaned up the test object");
  console.log("\nStorage is configured correctly.");
}

main().catch((error) => {
  console.error(`\n✗ ${error instanceof Error ? error.message : String(error)}`);
  process.exit(1);
});
