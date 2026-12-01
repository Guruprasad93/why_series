"use client";

import { useRouter } from "next/navigation";
import { useState } from "react";
import { LogOut } from "lucide-react";

import { authClient } from "@/lib/auth-client";

export function SignOutButton() {
  const router = useRouter();
  const [pending, setPending] = useState(false);

  return (
    <button
      type="button"
      disabled={pending}
      onClick={async () => {
        setPending(true);
        try {
          await authClient.signOut();
          router.replace("/sign-in");
          router.refresh();
        } finally {
          setPending(false);
        }
      }}
      className="text-muted-foreground hover:bg-surface-muted hover:text-foreground flex w-full items-center gap-2.5 rounded-md px-3 py-2 text-sm transition-colors disabled:opacity-60"
    >
      <LogOut aria-hidden className="size-4 shrink-0" />
      {pending ? "Signing out…" : "Sign out"}
    </button>
  );
}
