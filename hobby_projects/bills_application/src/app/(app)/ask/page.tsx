import { MessageSquareText } from "lucide-react";

import { EmptyState, PageHeader } from "@/components/empty-state";
import { requireUser } from "@/lib/session";

export default async function AskPage() {
  await requireUser();

  return (
    <>
      <PageHeader
        title="Ask Your Data"
        description="Questions about your own purchases, answered from the database."
      />
      <EmptyState
        icon={<MessageSquareText aria-hidden className="size-6" />}
        title="Nothing to ask about yet"
        description="Questions are answered by running vetted analytical queries against your approved receipts — never by letting a model invent numbers. Approve a receipt first."
        action={{ href: "/upload", label: "Upload a receipt" }}
      />
    </>
  );
}
