import { cleanup, fireEvent, render, screen, waitFor, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import type { ReactNode } from "react";
import { afterEach, beforeEach, expect, test, vi } from "vitest";

import { Chat } from "@/components/chat";
import { Documents } from "@/components/documents";
import { People } from "@/components/people";
import { WorkspaceProvider } from "@/components/session";
import { Shell } from "@/components/shell";
import { SignInForm } from "@/components/sign-in-form";

import {
  asked,
  citation,
  conversation,
  event,
  failure,
  json,
  libraryDocument,
  message,
  serve,
  stream,
  user,
} from "./server";

const router = { replace: vi.fn(), push: vi.fn() };
vi.mock("next/navigation", () => ({ useRouter: () => router, usePathname: () => "/c/c1" }));

beforeEach(() => {
  Element.prototype.scrollIntoView = vi.fn();
  HTMLDialogElement.prototype.showModal = function () {
    this.open = true;
  };
});
afterEach(() => {
  cleanup();
  vi.clearAllMocks();
});

const show = (children: ReactNode) => render(<WorkspaceProvider>{children}</WorkspaceProvider>);
const button = (name: string | RegExp) => screen.findByRole("button", { name });

async function ask(question = "What is it?") {
  await userEvent.type(await screen.findByLabelText("Your question"), `${question}{Enter}`);
}

test("a citation opens the book's text beside the right page", async () => {
  serve({ "GET /conversations/c1": json(conversation([asked, message()])) });
  show(<Chat conversationId="c1" />);
  await userEvent.click(await button("Source 1"));

  const panel = within(screen.getByRole("region", { name: "Source" }));
  expect(panel.getByText("Words from the book.").tagName).toBe("BLOCKQUOTE");
  expect(panel.getByText("PDF page 22–23 (printed 8–9)")).toBeTruthy();
  const image = () => panel.getByRole("img").getAttribute("src");
  expect(image()).toBe("/api/v1/documents/book/pages/22");
  await userEvent.click(panel.getByRole("button", { name: "Next" }));
  expect(image()).toBe("/api/v1/documents/book/pages/23");
  expect(panel.getByRole<HTMLButtonElement>("button", { name: "Next" }).disabled).toBe(true);

  fireEvent.error(panel.getByRole("img"));
  expect(panel.getByText("This page cannot be shown.")).toBeTruthy();
  await userEvent.keyboard("{Escape}");
  expect(screen.queryByRole("region", { name: "Source" })).toBeNull();
});

test("a source of a deleted document says so and shows no page", async () => {
  const gone = message({ citations: [{ ...citation, passage: null }] });
  serve({ "GET /conversations/c1": json(conversation([asked, gone])) });
  show(<Chat conversationId="c1" />);
  await userEvent.click(await button("Source 1"));
  expect(screen.getByText(/no longer available/)).toBeTruthy();
  expect(screen.queryByRole("img")).toBeNull();
});

test("a first question leads to its new conversation", async () => {
  const result = { conversation_id: "new", message: message() };
  serve({ "POST /chat/stream": stream(event("stage", { stage: "writing" }), event("answer", result)) });
  show(<Chat />);
  await ask();
  await waitFor(() => expect(router.replace).toHaveBeenCalledWith("/c/new"));
});

test.each([
  ["insufficient_evidence", "The library does not mention: mpox."],
  ["personal_advice", "Please ask a doctor."],
] as const)("a %s reply is shown as a notice without sources", async (status, content) => {
  const reply = message({ status, content, statements: [], citations: [] });
  serve({ "GET /conversations/c1": json(conversation([asked, reply])) });
  show(<Chat conversationId="c1" />);
  expect(await screen.findByText(content)).toBeTruthy();
  expect(screen.queryByText("Sources")).toBeNull();
});

test("a failed answer explains the cause and can be asked again", async () => {
  const failed = message({ status: "failed", error_code: "model_unavailable", statements: [], citations: [] });
  const fetch = serve({
    "GET /conversations/c1": json(conversation([asked, failed])),
    "POST /chat/stream": stream(event("answer", { conversation_id: "c1", message: message({ id: "m3" }) })),
  });
  show(<Chat conversationId="c1" />);
  expect(await screen.findByText(/Start Ollama/)).toBeTruthy();
  await userEvent.click(await button("Ask again"));
  expect(await screen.findByText("A checked statement.")).toBeTruthy();
  const body = fetch.mock.calls.find(([url]) => String(url).endsWith("/stream"))?.[1]?.body;
  expect(JSON.parse(String(body))).toEqual({ question: "What is it?", conversation_id: "c1" });
});

test("waiting can be stopped, and only one question runs at a time", async () => {
  serve({
    "GET /conversations/c1": json(conversation([asked, message()])),
    "POST /chat/stream": (init) =>
      new Promise((_resolve, reject) => {
        init.signal?.addEventListener("abort", () => reject(new DOMException("", "AbortError")));
      }),
  });
  show(<Chat conversationId="c1" />);
  await ask("Another question");
  expect(screen.getByText("Searching the library")).toBeTruthy();
  expect(screen.queryByRole("button", { name: "Ask" })).toBeNull();
  await userEvent.click(await button("Stop waiting"));
  expect(screen.getByText(/still be saved/)).toBeTruthy();
  expect(await button("Ask")).toBeTruthy();
});

test("very short questions are not sent", async () => {
  const fetch = serve({});
  show(<Chat />);
  await ask("ab");
  expect(fetch.mock.calls.some(([url]) => String(url).endsWith("/stream"))).toBe(false);
});

test("a missing conversation gives an error instead of an empty chat", async () => {
  serve({ "GET /conversations/c1": failure(404, "not_found", "Conversation not found.") });
  show(<Chat conversationId="c1" />);
  expect(await screen.findByText("Conversation not found.")).toBeTruthy();
  expect(screen.queryByLabelText("Your question")).toBeNull();
});

test("documents show their state, and only own ones can be deleted", async () => {
  const documents = [
    libraryDocument({ id: "a", title: "Ready", unreadable_pages: 2 }),
    libraryDocument({ id: "b", title: "Locked", status: "failed", error_code: "encrypted_pdf" }),
    libraryDocument({ id: "c", title: "Running", status: "processing" }),
    libraryDocument({ id: "d", title: "Anatomy", visibility: "library", status: "processed" }),
  ];
  const fetch = serve({ "GET /documents": json(documents), "DELETE /documents/a": new Response() });
  show(<Documents />);
  expect(await screen.findByText(/protected by a password/)).toBeTruthy();
  expect(screen.getByText("2 pages could not be read and are not searched.")).toBeTruthy();
  expect(screen.getByText("Reading pages")).toBeTruthy();
  expect(screen.getByText("Not searchable yet")).toBeTruthy();
  expect(screen.queryByRole("button", { name: "Delete Anatomy" })).toBeNull();
  expect((await button("Delete Running") as HTMLButtonElement).disabled).toBe(true);

  await userEvent.click(await button("Delete Ready"));
  expect(fetch.mock.calls.some(([, init]) => init?.method === "DELETE")).toBe(false);
  await userEvent.click(await button("Delete document"));
  await waitFor(() => expect(screen.queryByText("Delete this document?")).toBeNull());
  expect(fetch.mock.calls.some(([, init]) => init?.method === "DELETE")).toBe(true);
});

test("each upload problem is listed by file", async () => {
  const fetch = serve({
    "GET /documents": json([]),
    "POST /documents": (init) =>
      new Headers(init.headers).get("X-Filename") === "gro%C3%9F.pdf"
        ? json(libraryDocument(), 202)
        : failure(415, "not_a_pdf", "Only PDF files can be uploaded."),
  });
  show(<Documents />);
  const files = [new File(["%PDF-"], "groß.pdf"), new File(["x"], "wrong.pdf")];
  await userEvent.upload(await screen.findByLabelText("PDF files"), files);
  expect(await screen.findByText("wrong.pdf: Only PDF files can be uploaded.")).toBeTruthy();
  expect(fetch.mock.calls.filter(([, init]) => init?.method === "POST")).toHaveLength(2);
});

test("visitors are sent to sign in and see nothing else", async () => {
  serve({ "GET /auth/me": failure(401, "not_signed_in", "Please sign in.") });
  show(<p>secret</p>);
  await waitFor(() => expect(router.replace).toHaveBeenCalledWith("/sign-in"));
  expect(screen.queryByText("secret")).toBeNull();
});

test("a session that ends later is explained on the sign-in page", async () => {
  serve({
    "GET /documents": failure(401, "not_signed_in", "Please sign in."),
  });
  show(<Shell><Documents /></Shell>);
  await waitFor(() => expect(router.replace).toHaveBeenCalledWith("/sign-in?expired=1"));
});

test("signing in opens the workspace, a wrong password explains itself", async () => {
  const reply = vi
    .fn()
    .mockResolvedValueOnce(failure(401, "wrong_credentials", "The e-mail or password is wrong."))
    .mockResolvedValueOnce(json({ user, csrf_token: "t" }));
  serve({ "POST /auth/login": reply });
  render(<SignInForm hasExpired />);
  expect(screen.getByText(/session has ended/)).toBeTruthy();
  await userEvent.type(screen.getByLabelText("E-mail"), "ann@example.org");
  await userEvent.type(screen.getByLabelText("Password"), "long password{Enter}");
  expect(await screen.findByText("The e-mail or password is wrong.")).toBeTruthy();
  await userEvent.click(await button("Sign in"));
  await waitFor(() => expect(router.replace).toHaveBeenCalledWith("/"));
});

test("the people page asks for nothing when the user is no administrator", async () => {
  const fetch = serve({});
  show(<People />);
  expect(await screen.findByText(/Only administrators/)).toBeTruthy();
  expect(fetch.mock.calls.some(([url]) => String(url).endsWith("/users"))).toBe(false);
});
