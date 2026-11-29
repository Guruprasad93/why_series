import type { NextConfig } from "next";

const nextConfig: NextConfig = {
  // Cache Components is deliberately off. Every route in this app renders one
  // user's private purchase data, read from the session at request time, so
  // there is no static shell worth prerendering — and a per-user cache is a
  // data-isolation hazard (spec §17). Turning it on would make every session
  // read a build error unless wrapped in Suspense.
  cacheComponents: false,
  turbopack: {
    rules: {
      "*.css": {
        loaders: ["@tailwindcss/turbopack"],
        as: "*.css",
      },
    },
  },
};

export default nextConfig;
