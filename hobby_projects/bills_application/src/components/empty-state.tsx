import Link from "next/link";
import type { ReactNode } from "react";

/**
 * Empty states matter here: a new user has no receipts, and every screen is
 * empty until the first one is approved (spec §18). Each one says what is
 * missing and what to do next.
 */
export function EmptyState({
  icon,
  title,
  description,
  action,
}: {
  icon?: ReactNode;
  title: string;
  description: string;
  action?: { href: string; label: string };
}) {
  return (
    <div className="border-border bg-surface flex flex-col items-center justify-center rounded-lg border border-dashed px-6 py-16 text-center">
      {icon ? <div className="text-muted-foreground mb-3">{icon}</div> : null}
      <h2 className="text-base font-medium">{title}</h2>
      <p className="text-muted-foreground mt-1.5 max-w-prose text-sm">{description}</p>
      {action ? (
        <Link
          href={action.href}
          className="bg-accent text-accent-foreground mt-5 rounded-md px-3.5 py-2 text-sm font-medium hover:opacity-90"
        >
          {action.label}
        </Link>
      ) : null}
    </div>
  );
}

export function PageHeader({
  title,
  description,
  children,
}: {
  title: string;
  description?: string;
  children?: ReactNode;
}) {
  return (
    <header className="mb-6 flex flex-wrap items-end justify-between gap-3">
      <div>
        <h1 className="text-xl font-semibold tracking-tight">{title}</h1>
        {description ? (
          <p className="text-muted-foreground mt-1 text-sm">{description}</p>
        ) : null}
      </div>
      {children}
    </header>
  );
}
