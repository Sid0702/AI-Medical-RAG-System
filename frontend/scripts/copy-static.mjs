// The standalone server leaves out the static files, expecting a CDN to serve them.
import { cpSync } from "node:fs";

cpSync(".next/static", ".next/standalone/.next/static", { recursive: true });
