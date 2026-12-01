import {
  approvalInputSchema,
  approveReceipt,
  findDuplicateTransactions,
  saveDraft,
} from "@/data/approval";
import { latestExtractionRun } from "@/data/extraction";
import { getReceipt } from "@/data/receipts";
import { diffExtractionAgainstApproval } from "@/lib/corrections";
import type { NormalizedExtraction } from "@/lib/extraction/normalize";
import { requireApiUser } from "@/lib/session";

/**
 * Approves a reviewed receipt, or saves it as a draft.
 *
 * `?draft=1` stores the edits without letting them into the analytical
 * dataset. Approval runs the duplicate check first and refuses once with a
 * warning the client can override with `?force=1` — a warning, not a block
 * (spec §12).
 */
export async function POST(
  request: Request,
  context: RouteContext<"/api/receipts/[id]/approve">,
): Promise<Response> {
  const auth = await requireApiUser();
  if (!auth.ok) return auth.response;
  const { user } = auth;

  const { id } = await context.params;
  const url = new URL(request.url);
  const isDraft = url.searchParams.get("draft") === "1";
  const force = url.searchParams.get("force") === "1";

  const receipt = await getReceipt(user.id, id);
  if (!receipt) return Response.json({ error: "Not found" }, { status: 404 });

  let body: unknown;
  try {
    body = await request.json();
  } catch {
    return Response.json({ error: "Expected a JSON body" }, { status: 400 });
  }

  if (isDraft) {
    // A draft is stored as given: half-finished edits should not have to pass
    // the validation that approval requires.
    const saved = await saveDraft(user.id, id, body);
    return saved
      ? Response.json({ status: "AWAITING_REVIEW", draftSaved: true })
      : Response.json({ error: "Could not save the draft" }, { status: 500 });
  }

  const parsed = approvalInputSchema.safeParse(body);
  if (!parsed.success) {
    return Response.json(
      {
        error: "This receipt is not ready to approve",
        details: parsed.error.issues.map((issue) => `${issue.path.join(".")}: ${issue.message}`),
      },
      { status: 422 },
    );
  }
  const input = parsed.data;

  if (!force) {
    const duplicates = await findDuplicateTransactions(user.id, {
      receiptId: id,
      purchaseDate: input.purchaseDate,
      totalAmount: input.totalAmount,
      vendorNameRaw: input.vendorNameRaw ?? null,
    });
    if (duplicates.length > 0) {
      return Response.json(
        {
          error: "possible_duplicate",
          message:
            "A transaction with the same vendor, date and total is already approved. Approve anyway?",
          duplicates,
        },
        { status: 409 },
      );
    }
  }

  const run = await latestExtractionRun(user.id, id);
  const extraction =
    run?.status === "SUCCEEDED" ? (run.parsedOutput as unknown as NormalizedExtraction) : null;

  const corrections = diffExtractionAgainstApproval(extraction, input);

  const result = await approveReceipt(
    user.id,
    id,
    { ...input, extractionRunId: run?.id ?? null },
    corrections,
  );

  return Response.json({
    status: "APPROVED",
    transactionId: result.transactionId,
    corrections: corrections.length,
    createdVendor: result.createdVendor,
    createdItems: result.createdItems,
    mappedItems: result.mappedItems,
    unmappedItems: result.unmappedItems,
  });
}
