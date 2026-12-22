import type { NextConfig } from "next";

// The browser only talks to this server, which passes API calls on. That keeps the session
// cookie on one address and needs no cross-origin rules. Read when building.
const backend = process.env.BACKEND_URL ?? "http://127.0.0.1:8000";
const isDevelopment = process.env.NODE_ENV === "development";

const contentSecurityPolicy = [
  "default-src 'self'",
  // Next.js starts pages with inline scripts; its development mode also needs eval.
  `script-src 'self' 'unsafe-inline'${isDevelopment ? " 'unsafe-eval'" : ""}`,
  "style-src 'self' 'unsafe-inline'",
  "img-src 'self' data:",
  "object-src 'none'",
  "base-uri 'self'",
  "form-action 'self'",
  "frame-ancestors 'none'",
].join("; ");

const config: NextConfig = {
  output: "standalone",
  poweredByHeader: false,
  compress: false, // would hold back the progress events of an answer
  turbopack: { root: import.meta.dirname },
  experimental: {
    proxyTimeout: 600_000, // a local model can take minutes under load
    // The default cuts uploads off at 10 MB without an error. The API enforces the real limit
    // (MAX_UPLOAD_MB, at most 2000).
    proxyClientMaxBodySize: "2001mb",
  },
  rewrites: async () => [{ source: "/api/:path*", destination: `${backend}/api/:path*` }],
  headers: async () => [
    {
      source: "/:path*",
      headers: [
        { key: "Content-Security-Policy", value: contentSecurityPolicy },
        { key: "X-Content-Type-Options", value: "nosniff" },
        { key: "Referrer-Policy", value: "same-origin" },
      ],
    },
  ],
};

export default config;
