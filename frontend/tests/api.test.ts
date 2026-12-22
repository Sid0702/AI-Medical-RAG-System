import { afterEach, expect, test, vi } from "vitest";

import { api, ApiError, whenSignedOut } from "@/lib/api";
import { readEvents } from "@/lib/events";
import { fileSize, pageReference } from "@/lib/format";

import { citation, event, failure, json, message, serve, stream, user } from "./server";

afterEach(() => vi.restoreAllMocks());

test("events are read correctly however they are cut into pieces", async () => {
  const text = event("stage", { stage: "searching" }) + event("answer", { text: "β-blocker" });
  for (let size = 1; size < text.length; size += 7) {
    const parts = text.match(new RegExp(`[\\s\\S]{1,${size}}`, "g")) ?? [];
    const received = [];
    for await (const item of readEvents(stream(...parts).body!)) received.push(item);
    expect(received).toEqual([
      { name: "stage", data: { stage: "searching" } },
      { name: "answer", data: { text: "β-blocker" } },
    ]);
  }
});

test("changing requests carry the CSRF token, reading ones do not", async () => {
  const fetch = serve({ "POST /auth/logout": new Response(), "GET /documents": json([]) });
  await api.session();
  await api.signOut();
  await api.documents();
  const headers = fetch.mock.calls.map(([, init]) => new Headers(init?.headers));
  expect(headers.map((h) => h.get("X-CSRF-Token"))).toEqual([null, "csrf", null]);
});

test("an ended session is reported once per request", async () => {
  serve({ "GET /documents": failure(401, "not_signed_in", "Please sign in.") });
  const listener = vi.fn();
  const stop = whenSignedOut(listener);
  await expect(api.documents()).rejects.toMatchObject({ status: 401 });
  expect(listener).toHaveBeenCalledOnce();
  stop();
});

test("a wrong password is not taken for an ended session", async () => {
  serve({ "POST /auth/login": failure(401, "wrong_credentials", "Wrong.") });
  const listener = vi.fn();
  const stop = whenSignedOut(listener);
  await expect(api.signIn("a@b.c", "x")).rejects.toThrow("Wrong.");
  expect(listener).not.toHaveBeenCalled();
  stop();
});

test.each([
  ["no connection", () => Promise.reject(new TypeError("failed"))],
  ["an error page of the web server", () => new Response("Internal Server Error", { status: 500 })],
])("%s gives a helpful message", async (_name, reply) => {
  serve({ "GET /documents": reply });
  await expect(api.documents()).rejects.toMatchObject({ code: "unreachable" });
});

test("asking reports each stage and returns the answer", async () => {
  const result = { conversation_id: "c1", message: message() };
  serve({
    "POST /chat/stream": stream(
      event("stage", { stage: "searching" }),
      event("stage", { stage: "writing" }) + event("answer", result),
    ),
  });
  const stages: string[] = [];
  const answer = await api.ask("Why?", undefined, (s) => stages.push(s), new AbortController().signal);
  expect(stages).toEqual(["searching", "writing"]);
  expect(answer).toEqual(result);
});

test("a stream that ends early is an error, not an empty answer", async () => {
  serve({ "POST /chat/stream": stream(event("stage", { stage: "searching" })) });
  const asking = api.ask("Why?", undefined, () => {}, new AbortController().signal);
  await expect(asking).rejects.toBeInstanceOf(ApiError);
});

test("page references name the PDF page and the printed page", () => {
  expect(pageReference(citation)).toBe("PDF page 22–23 (printed 8–9)");
  expect(pageReference({ ...citation, page_end: 22, page_label_start: null })).toBe("PDF page 22");
  expect([fileSize(10), fileSize(5_300_000)]).toEqual(["1 KB", "5.1 MB"]);
  expect(user.role).toBe("user");
});
