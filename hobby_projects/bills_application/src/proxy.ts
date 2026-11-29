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

export const config = {
  matcher: ["/dashboard/:path*", "/upload/:path*", "/history/:path*", "/ask/:path*", "/settings/:path*"],
};
