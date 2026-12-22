// Starts the built interface for this computer only. Next.js would read HOSTNAME, which some
// shells set to the computer's name, and otherwise listens on every network.
process.env.HOSTNAME = "127.0.0.1";
process.env.PORT ??= "3000";
process.env.NEXT_TELEMETRY_DISABLED ??= "1";
await import("../.next/standalone/server.js");
