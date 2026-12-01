import { getReceiptFileKey } from "@/data/receipts";
import { requireApiUser } from "@/lib/session";
import { createSignedUrl } from "@/lib/storage";

/**
 * Serves one page of a receipt by redirecting to a short-lived signed URL.
 *
 * The key is resolved from the database under the signed-in user's id, so a
 * page can only be fetched by its owner, and the storage object itself is never
 * public.
 */
export async function GET(
  _request: Request,
  context: RouteContext<"/api/receipts/[id]/pages/[index]">,
): Promise<Response> {
  const auth = await requireApiUser();
  if (!auth.ok) return auth.response;

  const { id, index } = await context.params;
  const pageIndex = Number(index);
  if (!Number.isInteger(pageIndex) || pageIndex < 0) {
    return Response.json({ error: "Invalid page index" }, { status: 400 });
  }

  const key = await getReceiptFileKey(auth.user.id, id, pageIndex);
  if (!key) return Response.json({ error: "Not found" }, { status: 404 });

  const signedUrl = await createSignedUrl(key, auth.user.id, 300);
  return Response.redirect(signedUrl, 307);
}
