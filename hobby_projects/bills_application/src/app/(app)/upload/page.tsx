import { PageHeader } from "@/components/empty-state";
import { UploadClient } from "@/components/upload/upload-client";
import { requireUser } from "@/lib/session";

export default async function UploadPage() {
  await requireUser();

  return (
    <>
      <PageHeader
        title="Upload Receipt"
        description="Every file you add here belongs to one receipt, so a long bill can be several photos or a multi-page PDF."
      />
      <UploadClient />
    </>
  );
}
