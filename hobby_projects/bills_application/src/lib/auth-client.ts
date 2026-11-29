"use client";

import { createAuthClient } from "better-auth/react";

/**
 * Browser-side auth client. Uses same-origin requests, so no secrets here.
 */
export const authClient = createAuthClient();

export const { signIn, signOut, useSession } = authClient;
