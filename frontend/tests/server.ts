import { vi } from "vitest";

import type { Citation, ConversationDetail, LibraryDocument, Message, User } from "@/lib/types";

export const user: User = {
  id: "u1",
  email: "ann@example.org",
  display_name: "Ann",
  role: "user",
  is_active: true,
  created_at: "2026-01-01T00:00:00Z",
  last_login_at: null,
};

export const citation: Citation = {
  chunk_id: "chunk",
  document_id: "book",
  title: "Pathology",
  page_start: 22,
  page_end: 23,
  page_label_start: "8",
  page_label_end: "9",
  passage: "Words from the book.",
};

export function message(change: Partial<Message> = {}): Message {
  return {
    id: "m2",
    role: "assistant",
    content: "",
    status: "answered",
    error_code: null,
    statements: [{ text: "A checked statement.", sources: [1] }],
    citations: [citation],
    created_at: "2026-01-01T00:00:00Z",
    ...change,
  };
}

export const asked = message({
  id: "m1",
  role: "user",
  content: "What is it?",
  status: null,
  statements: [],
  citations: [],
});

export function conversation(messages: Message[]): ConversationDetail {
  return { id: "c1", title: "t", created_at: "", updated_at: "", messages };
}

export function libraryDocument(change: Partial<LibraryDocument> = {}): LibraryDocument {
  return {
    id: "d1",
    title: "Notes",
    filename: "Notes.pdf",
    visibility: "private",
    status: "indexed",
    error_code: null,
    size_bytes: 2048,
    page_count: 3,
    unreadable_pages: 0,
    created_at: "2026-01-01T00:00:00Z",
    ...change,
  };
}

export function json(body: unknown, status = 200): Response {
  return new Response(JSON.stringify(body), { status });
}

export const failure = (status: number, code: string, text: string) =>
  json({ error: { code, message: text, request_id: "r" } }, status);

export function stream(...parts: string[]): Response {
  const encoder = new TextEncoder();
  return new Response(
    new ReadableStream<Uint8Array>({
      start(controller) {
        parts.forEach((part) => controller.enqueue(encoder.encode(part)));
        controller.close();
      },
    }),
  );
}

export const event = (name: string, data: unknown) =>
  `event: ${name}\ndata: ${JSON.stringify(data)}\n\n`;

type Reply = Response | ((init: RequestInit) => Response | Promise<Response>);

/** Replaces the network. Routes look like "GET /documents". */
export function serve(routes: Record<string, Reply>) {
  const all: Record<string, Reply> = {
    "GET /auth/me": () => json({ user, csrf_token: "csrf" }),
    "GET /conversations": () => json([]),
    ...routes,
  };
  return vi.spyOn(globalThis, "fetch").mockImplementation(async (input, init = {}) => {
    const route = `${init.method ?? "GET"} ${String(input).replace("/api/v1", "")}`;
    const reply = all[route];
    if (!reply) throw new Error(`No reply for ${route}`);
    return typeof reply === "function" ? reply(init) : reply.clone();
  });
}
