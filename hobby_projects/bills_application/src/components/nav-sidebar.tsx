"use client";

import Link from "next/link";
import { usePathname } from "next/navigation";
import {
  Boxes,
  LayoutDashboard,
  MessageSquareText,
  ReceiptText,
  Settings,
  Store,
  Upload,
} from "lucide-react";

import { cn } from "@/lib/cn";

const NAV_ITEMS = [
  { href: "/dashboard", label: "Dashboard", icon: LayoutDashboard },
  { href: "/upload", label: "Upload Receipt", icon: Upload },
  { href: "/history", label: "Purchase History", icon: ReceiptText },
  { href: "/items", label: "Items", icon: Boxes },
  { href: "/vendors", label: "Vendors", icon: Store },
  { href: "/ask", label: "Ask Your Data", icon: MessageSquareText },
  { href: "/settings", label: "Settings", icon: Settings },
] as const;

export function NavSidebar() {
  const pathname = usePathname();

  return (
    <nav aria-label="Main" className="flex gap-1 overflow-x-auto md:flex-col md:overflow-visible">
      {NAV_ITEMS.map(({ href, label, icon: Icon }) => {
        const active = pathname === href || pathname.startsWith(`${href}/`);
        return (
          <Link
            key={href}
            href={href}
            aria-current={active ? "page" : undefined}
            className={cn(
              "flex items-center gap-2.5 rounded-md px-3 py-2 text-sm whitespace-nowrap transition-colors",
              active
                ? "bg-surface-muted text-foreground font-medium"
                : "text-muted-foreground hover:bg-surface-muted hover:text-foreground",
            )}
          >
            <Icon aria-hidden className="size-4 shrink-0" />
            {label}
          </Link>
        );
      })}
    </nav>
  );
}
