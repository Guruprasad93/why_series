/**
 * Route-level loading state for every authenticated screen (spec §18).
 *
 * These pages are all `force-dynamic` and several run a handful of analytical
 * queries, so there is a real wait on a cold request. A skeleton that matches
 * the usual shape — a header, a filter row, some tiles, a panel — keeps the
 * layout from jumping when the content lands.
 */
export default function AppLoading() {
  return (
    <div aria-busy="true" aria-live="polite">
      <span className="sr-only">Loading…</span>
      <div className="mb-6 animate-pulse">
        <div className="bg-surface-muted h-6 w-48 rounded" />
        <div className="bg-surface-muted mt-2 h-4 w-72 rounded" />
      </div>
      <div className="bg-surface-muted mb-5 h-7 w-80 animate-pulse rounded" />
      <div className="grid animate-pulse grid-cols-2 gap-3 lg:grid-cols-4">
        {[0, 1, 2, 3].map((index) => (
          <div key={index} className="border-border bg-surface rounded-lg border px-4 py-3">
            <div className="bg-surface-muted h-3 w-20 rounded" />
            <div className="bg-surface-muted mt-2 h-7 w-24 rounded" />
          </div>
        ))}
      </div>
      <div className="border-border bg-surface mt-5 animate-pulse rounded-lg border p-4">
        <div className="bg-surface-muted h-4 w-40 rounded" />
        <div className="bg-surface-muted mt-4 h-48 w-full rounded" />
      </div>
    </div>
  );
}
