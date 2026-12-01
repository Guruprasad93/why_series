import { headers } from "next/headers";
import { redirect } from "next/navigation";

import { getAuth } from "@/lib/auth";

export type AuthenticatedUser = {
  id: string;
  email: string;
  name: string;
  image?: string | null;
};

/** Returns the signed-in user, or null. Safe to call in any server context. */
export async function getCurrentUser(): Promise<AuthenticatedUser | null> {
  // `headers()` first: reading the request marks this render dynamic before
  // anything else can fail, so these pages are never prerendered.
  const requestHeaders = await headers();
  const session = await getAuth().api.getSession({ headers: requestHeaders });
  if (!session?.user) return null;
  const { id, email, name, image } = session.user;
  return { id, email, name, image };
}

/**
 * Authorization gate for pages and Server Actions.
 *
 * Every protected page calls this. The proxy only does an optimistic cookie
 * check (spec §17 / Next.js guidance): this is the real check, performed as
 * close to the data as possible.
 */
export async function requireUser(): Promise<AuthenticatedUser> {
  const user = await getCurrentUser();
  if (!user) redirect("/sign-in");
  return user;
}

/** Authorization gate for Route Handlers: returns 401 instead of redirecting. */
export async function requireApiUser(): Promise<
  { ok: true; user: AuthenticatedUser } | { ok: false; response: Response }
> {
  const user = await getCurrentUser();
  if (!user) {
    return {
      ok: false,
      response: Response.json({ error: "Unauthorized" }, { status: 401 }),
    };
  }
  return { ok: true, user };
}
