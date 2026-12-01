import { getSessionCookie } from "better-auth/cookies";
import { NextResponse, type NextRequest } from "next/server";

/**
 * Optimistic auth redirect (Next.js 16 renamed Middleware to Proxy).
 *
 * This only checks whether a session cookie is present — it does not validate
 * it, and it is NOT the authorization boundary. Every protected page calls
 * `requireUser()` and every repository function is scoped by userId; this just
 * saves an unauthenticated visitor a render.
 */
export function proxy(request: NextRequest) {
  const hasSessionCookie = getSessionCookie(request);
  if (!hasSessionCookie) {
    const signInUrl = new URL("/sign-in", request.url);
    const target = request.nextUrl.pathname + request.nextUrl.search;
    if (target && target !== "/") signInUrl.searchParams.set("next", target);
    return NextResponse.redirect(signInUrl);
  }
  return NextResponse.next();
}

/**
 * Everything except the public routes and static assets.
 *
 * Deliberately a negative match rather than a list of protected paths: an
 * explicit list silently fails to cover the next route added — which is what
 * happened to `/review`, `/items`, `/vendors` and `/transactions`. The real
 * boundary is `requireUser()` in each page and the userId-scoped repositories,
 * so nothing leaked, but those visitors were taking a render and a database
 * connection to reach a redirect.
 *
 * `/` is excluded because the root page routes signed-in and signed-out
 * visitors differently by itself.
 */
export const config = {
  matcher: [
    "/((?!api/|sign-in|_next/static|_next/image|favicon\\.ico|.*\\.(?:png|jpg|jpeg|svg|ico|webmanifest)$).+)",
  ],
};
