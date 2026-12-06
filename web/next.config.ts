import type { NextConfig } from "next";

// This UI is a client-rendered app: the FastAPI backend owns authentication
// (bearer tokens), and every page fetches its own data from the API in the
// browser. So the scaffold's `cacheComponents` mode (built for server-side
// session reads and prerendered shells) is left off.
const nextConfig: NextConfig = {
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
