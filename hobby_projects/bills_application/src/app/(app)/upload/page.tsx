import { Upload } from "lucide-react";

import { EmptyState, PageHeader } from "@/components/empty-state";
import { requireUser } from "@/lib/session";

export default async function UploadPage() {
  await requireUser();

  return (
    <>
      <PageHeader
        title="Upload Receipt"
        description="JPEG, PNG, HEIC or PDF. Several images or pages can belong to one receipt."
      />
      <EmptyState
        icon={<Upload aria-hidden className="size-6" />}
        title="Upload is not wired up yet"
        description="The upload and extraction pipeline lands in the next phase. Nothing here is simulated: when this screen accepts files they will be stored and extracted for real."
      />
    </>
  );
}
