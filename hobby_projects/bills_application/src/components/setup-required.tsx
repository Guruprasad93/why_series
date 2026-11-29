/**
 * Shown instead of the sign-in screen when the app has not been configured yet.
 *
 * Lists the names of the variables that are missing (never any values), so the
 * first `npm run dev` on a fresh clone is self-explanatory rather than a 500.
 */
export function SetupRequired({ missing }: { missing: Array<{ scope: string; keys: string[] }> }) {
  return (
    <main className="mx-auto w-full max-w-2xl px-6 py-16">
      <h1 className="text-xl font-semibold tracking-tight">Setup required</h1>
      <p className="text-muted-foreground mt-2 text-sm">
        This app needs a Supabase project, a Google OAuth client and a model API key before it can
        sign anyone in. Copy <code className="font-mono text-xs">.env.example</code> to{" "}
        <code className="font-mono text-xs">.env</code>, fill in the values below, then restart the
        dev server. The README has step-by-step instructions.
      </p>

      <ul className="mt-6 space-y-4">
        {missing.map((group) => (
          <li key={group.scope} className="border-border bg-surface rounded-lg border p-4">
            <h2 className="text-sm font-medium capitalize">{group.scope}</h2>
            <ul className="mt-2 space-y-1">
              {group.keys.map((key) => (
                <li key={key} className="font-mono text-xs">
                  {key}
                </li>
              ))}
            </ul>
          </li>
        ))}
      </ul>

      <p className="text-muted-foreground mt-6 text-xs">
        Nothing is simulated while configuration is missing: no fake data, no bypassed sign-in.
      </p>
    </main>
  );
}
