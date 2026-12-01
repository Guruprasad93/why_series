import { z } from "zod";

import { addReceiptFiles, createReceipt, findReceiptsByFileHashes } from "@/data/receipts";
import { MAX_FILE_BYTES, MAX_PAGES_PER_RECEIPT, extensionFor } from "@/lib/files";
import { requireApiUser } from "@/lib/session";
import { buildStorageKey, createSignedUploadUrl } from "@/lib/storage";

/**
 * Starts an upload.
 *
 * Creates the receipt and its page rows, then hands back one signed upload URL
 * per page so the browser sends the bytes straight to storage. The declared
 * media type and hash are claims only: `/process` downloads each object and
 * checks them before anything is extracted.
 */

const requestSchema = z.object({
  files: z
    .array(
      z.object({
        filename: z.string().min(1).max(512),
        byteSize: z.number().int().positive().max(MAX_FILE_BYTES),
        /** SHA-256 computed in the browser; verified server-side before use. */
        sha256: z.string().regex(/^[0-9a-f]{64}$/, "must be a hex SHA-256 digest"),
        declaredType: z.string().min(1).max(128),
      }),
    )
    .min(1)
    .max(MAX_PAGES_PER_RECEIPT),
});

export async function POST(request: Request): Promise<Response> {
  const auth = await requireApiUser();
  if (!auth.ok) return auth.response;
  const { user } = auth;

  let body: unknown;
  try {
    body = await request.json();
  } catch {
    return Response.json({ error: "Expected a JSON body" }, { status: 400 });
  }

  const parsed = requestSchema.safeParse(body);
  if (!parsed.success) {
    return Response.json(
      {
        error: "Invalid upload request",
        details: parsed.error.issues.map((issue) => `${issue.path.join(".")}: ${issue.message}`),
      },
      { status: 400 },
    );
  }

  const { files } = parsed.data;

  // Flag receipts that already contain a page with identical bytes (spec §12).
  // A warning, never a block: re-photographing the same receipt is legitimate.
  const duplicates = await findReceiptsByFileHashes(
    user.id,
    files.map((file) => file.sha256),
  );

  const receipt = await createReceipt(user.id);

  // Storage keys embed the receipt id, so they exist only after creation.
  const pages = files.map((file, index) => ({
    pageIndex: index,
    storageKey: buildStorageKey({
      userId: user.id,
      receiptId: receipt.id,
      pageIndex: index,
      sha256: file.sha256,
      extension: extensionFor(file.declaredType),
    }),
    mimeType: file.declaredType,
    byteSize: file.byteSize,
    sha256: file.sha256,
    originalFilename: file.filename,
  }));

  const added = await addReceiptFiles(user.id, receipt.id, pages);
  if (!added) {
    return Response.json({ error: "Could not record the uploaded pages" }, { status: 500 });
  }

  const uploads = await Promise.all(
    pages.map(async (page) => ({
      pageIndex: page.pageIndex,
      filename: page.originalFilename,
      signedUrl: (await createSignedUploadUrl(page.storageKey, user.id)).signedUrl,
    })),
  );

  return Response.json(
    {
      receiptId: receipt.id,
      uploads,
      duplicateWarning:
        duplicates.length > 0
          ? {
              message: `You have already uploaded ${
                duplicates.length === 1 ? "a receipt" : "receipts"
              } containing an identical image.`,
              receiptIds: duplicates.map((duplicate) => duplicate.id),
            }
          : null,
    },
    { status: 201 },
  );
}
