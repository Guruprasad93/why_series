import { PageHeader } from "@/components/empty-state";
import { SignOutButton } from "@/components/sign-out-button";
import { requireUser } from "@/lib/session";

export default async function SettingsPage() {
  const user = await requireUser();

  return (
    <>
      <PageHeader title="Settings" description="Your account and data." />

      <section className="border-border bg-surface rounded-lg border p-4">
        <h2 className="text-sm font-medium">Account</h2>
        <dl className="mt-3 grid gap-2 text-sm">
          <div className="flex gap-2">
            <dt className="text-muted-foreground w-24">Name</dt>
            <dd>{user.name}</dd>
          </div>
          <div className="flex gap-2">
            <dt className="text-muted-foreground w-24">Email</dt>
            <dd>{user.email}</dd>
          </div>
          <div className="flex gap-2">
            <dt className="text-muted-foreground w-24">Sign-in</dt>
            <dd>Google</dd>
          </div>
        </dl>
        <div className="border-border mt-4 border-t pt-3 md:hidden">
          <SignOutButton />
        </div>
      </section>

      <section className="border-border bg-surface mt-4 rounded-lg border p-4">
        <h2 className="text-sm font-medium">Your data</h2>
        <p className="text-muted-foreground mt-2 text-sm">
          Receipt images are stored in a private bucket and are only ever served to you through
          short-lived signed links. Receipts are not used to train any model.
        </p>
      </section>
    </>
  );
}
