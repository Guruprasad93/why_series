import { redirect } from "next/navigation";

import { getCurrentUser } from "@/lib/session";

/** Per-user private data: never prerender. */
export const dynamic = "force-dynamic";

export default async function RootPage() {
  const user = await getCurrentUser();
  redirect(user ? "/dashboard" : "/sign-in");
}
