import { redirect } from "next/navigation";

import { GoogleSignInButton } from "@/components/google-sign-in-button";
import { SetupRequired } from "@/components/setup-required";
import { missingConfig } from "@/env";
import { getCurrentUser } from "@/lib/session";

/** Per-user private data: never prerender. */
export const dynamic = "force-dynamic";

export const metadata = { title: "Sign in · Purchase Intelligence" };

export default async function SignInPage() {
  // Before touching auth: if the app is not configured, say so plainly.
  const missing = missingConfig();
  if (missing.length > 0) return <SetupRequired missing={missing} />;

  const user = await getCurrentUser();
  if (user) redirect("/dashboard");

  return (
    <main className="flex flex-1 items-center justify-center px-4 py-16">
      <div className="w-full max-w-sm">
        <h1 className="text-xl font-semibold tracking-tight">Purchase Intelligence</h1>
        <p className="text-muted-foreground mt-2 text-sm">
          Turn grocery and restaurant receipts into structured purchase data you can query.
        </p>
        <div className="mt-8">
          <GoogleSignInButton />
        </div>
        <p className="text-muted-foreground mt-6 text-xs">
          Your receipts stay private to your account and are never used to train models.
        </p>
      </div>
    </main>
  );
}
