import { processReceipt } from "@/lib/extraction/pipeline";
import { requireApiUser } from "@/lib/session";

/**
 * Runs extraction for one receipt.
 *
 * Synchronous on purpose: a multi-page receipt takes tens of seconds, which
 * fits inside the function's duration budget, and the receipt's own status is
 * the job record — so a retry is just another POST here. Fire-and-forget work
 * after a response is not reliable on serverless hosts, so we do not pretend
 * otherwise.
 */
export const maxDuration = 300;

export async function POST(
  _request: Request,
  context: RouteContext<"/api/receipts/[id]/process">,
): Promise<Response> {
  const auth = await requireApiUser();
  if (!auth.ok) return auth.response;

  const { id } = await context.params;
  const result = await processReceipt(auth.user.id, id);

  if (result.ok) {
    return Response.json({ status: result.status, runId: result.runId });
  }

  // "Already processing" is a conflict, not a failure of this request.
  const status = result.status === "PROCESSING" ? 409 : 422;
  return Response.json(
    { status: result.status, runId: result.runId, error: result.error, retryable: result.retryable },
    { status },
  );
}
