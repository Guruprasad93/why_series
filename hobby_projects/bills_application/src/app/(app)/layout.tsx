import Link from "next/link";

import { NavSidebar } from "@/components/nav-sidebar";
import { SignOutButton } from "@/components/sign-out-button";
import { requireUser } from "@/lib/session";

/** Per-user private data: never prerender. */
export const dynamic = "force-dynamic";

/**
 * Shell for every authenticated route.
 *
 * `requireUser()` runs here, and again in each page's own data access — the
 * layout guard is convenience, the data-layer guard is the real boundary
 * (Next.js authorization guidance, spec §17).
 */
export default async function AppLayout({ children }: LayoutProps<"/">) {
  const user = await requireUser();

  return (
    <div className="mx-auto flex w-full max-w-7xl flex-1 flex-col gap-6 px-4 py-6 md:flex-row md:gap-8 md:px-6">
      <aside className="md:border-border flex flex-col gap-6 md:w-56 md:shrink-0 md:border-r md:pr-4">
        <Link href="/dashboard" className="px-3 text-sm font-semibold tracking-tight">
          Purchase Intelligence
        </Link>
        <NavSidebar />
        <div className="border-border mt-auto hidden border-t pt-4 md:block">
          <p className="text-muted-foreground truncate px-3 pb-2 text-xs" title={user.email}>
            {user.email}
          </p>
          <SignOutButton />
        </div>
      </aside>
      <main className="min-w-0 flex-1">{children}</main>
    </div>
  );
}
