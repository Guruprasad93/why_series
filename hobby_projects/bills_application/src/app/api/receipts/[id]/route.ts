import { latestExtractionRun } from "@/data/extraction";
import { getReceipt } from "@/data/receipts";
import { requireApiUser } from "@/lib/session";

/**
 * Receipt status, for the upload screen to poll while extraction runs.
 *
 * Returns the status, the pages, and — once an attempt has finished — the
 * extracted result or the error. Scoped to the signed-in user: another user's
 * receipt id is a 404, not a 403, so ids cannot be probed.
 */
export async function GET(
  _request: Request,
  context: RouteContext<"/api/receipts/[id]">,
): Promise<Response> {
  const auth = await requireApiUser();
  if (!auth.ok) return auth.response;

  const { id } = await context.params;
  const receipt = await getReceipt(auth.user.id, id);
  if (!receipt) return Response.json({ error: "Not found" }, { status: 404 });

  const run = await latestExtractionRun(auth.user.id, id);

  return Response.json({
    id: receipt.id,
    status: receipt.status,
    failureReason: receipt.failureReason,
    uploadedAt: receipt.uploadedAt,
    approvedAt: receipt.approvedAt,
    pages: receipt.files.map((file) => ({
      pageIndex: file.pageIndex,
      mimeType: file.mimeType,
      byteSize: file.byteSize,
      originalFilename: file.originalFilename,
    })),
    latestRun: run
      ? {
          id: run.id,
          status: run.status,
          providerName: run.providerName,
          modelName: run.modelName,
          promptVersion: run.promptVersion,
          errorDetails: run.errorDetails,
          latencyMs: run.latencyMs,
          inputTokens: run.inputTokens,
          outputTokens: run.outputTokens,
          startedAt: run.startedAt,
          finishedAt: run.finishedAt,
          // The validated extraction. The verbatim provider response stays in
          // the database and is not served to the browser.
          extraction: run.status === "SUCCEEDED" ? run.parsedOutput : null,
        }
      : null,
  });
}
