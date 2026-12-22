/** Typed client for the backend. The session cookie is HttpOnly, so scripts never see it. */

import { readEvents } from "./events";
import type {
  ChatResult,
  Conversation,
  ConversationDetail,
  LibraryDocument,
  Role,
  Session,
  Stage,
  User,
} from "./types";

const BASE = "/api/v1";
const UNREACHABLE = "The server cannot be reached. Check that the API is running, then try again.";

export class ApiError extends Error {
  constructor(
    readonly status: number,
    readonly code: string,
    message: string,
  ) {
    super(message);
  }
}

export function messageOf(error: unknown): string {
  return error instanceof ApiError ? error.message : "Something went wrong. Please try again.";
}

let csrfToken = "";
let onSignedOut: () => void = () => {};

/** Called when a request finds that the session has ended. */
export function whenSignedOut(listener: () => void): () => void {
  onSignedOut = listener;
  return () => {
    onSignedOut = () => {};
  };
}

async function send(path: string, init: RequestInit = {}): Promise<Response> {
  const headers = new Headers(init.headers);
  if (init.method && init.method !== "GET") headers.set("X-CSRF-Token", csrfToken);
  let response: Response;
  try {
    response = await fetch(BASE + path, { ...init, headers });
  } catch (error) {
    if (error instanceof DOMException && error.name === "AbortError") throw error;
    throw new ApiError(0, "unreachable", UNREACHABLE);
  }
  if (response.ok) return response;
  const error = await readError(response);
  if (error.code === "not_signed_in") onSignedOut();
  throw error;
}

async function readError(response: Response): Promise<ApiError> {
  try {
    const { error } = (await response.json()) as { error: { code: string; message: string } };
    return new ApiError(response.status, error.code, error.message);
  } catch {
    // Not from the API: the page server could not pass the request on.
    return new ApiError(response.status, "unreachable", UNREACHABLE);
  }
}

async function get<T>(path: string): Promise<T> {
  return (await send(path)).json() as Promise<T>;
}

function withJson(method: string, body: unknown): RequestInit {
  return { method, body: JSON.stringify(body), headers: { "Content-Type": "application/json" } };
}

function keepToken(session: Session): Session {
  csrfToken = session.csrf_token;
  return session;
}

export const api = {
  signIn: async (email: string, password: string): Promise<Session> =>
    keepToken(
      (await (await send("/auth/login", withJson("POST", { email, password }))).json()) as Session,
    ),
  session: async (): Promise<Session> => keepToken(await get<Session>("/auth/me")),
  signOut: () => send("/auth/logout", { method: "POST" }),
  changePassword: (current_password: string, new_password: string) =>
    send("/auth/password", withJson("POST", { current_password, new_password })),

  conversations: () => get<Conversation[]>("/conversations"),
  conversation: (id: string) => get<ConversationDetail>(`/conversations/${encodeURIComponent(id)}`),
  deleteConversation: (id: string) =>
    send(`/conversations/${encodeURIComponent(id)}`, { method: "DELETE" }),

  /** Ask a question. Aborting only stops waiting; the answer is still saved. */
  ask: async (
    question: string,
    conversationId: string | undefined,
    onStage: (stage: Stage) => void,
    signal: AbortSignal,
  ): Promise<ChatResult> => {
    const body = { question, conversation_id: conversationId ?? null };
    const response = await send("/chat/stream", { ...withJson("POST", body), signal });
    if (response.body) {
      for await (const event of readEvents(response.body)) {
        if (event.name === "stage") onStage((event.data as { stage: Stage }).stage);
        if (event.name === "answer") return event.data as ChatResult;
        if (event.name === "error") {
          const { error } = event.data as { error: { code: string; message: string } };
          throw new ApiError(500, error.code, error.message);
        }
      }
    }
    throw new ApiError(0, "interrupted", "The connection was lost before the answer arrived.");
  },

  documents: () => get<LibraryDocument[]>("/documents"),
  upload: async (file: File): Promise<LibraryDocument> => {
    const headers = {
      "Content-Type": "application/pdf",
      "X-Filename": encodeURIComponent(file.name),
    };
    return (await send("/documents", { method: "POST", body: file, headers })).json() as Promise<LibraryDocument>;
  },
  deleteDocument: (id: string) => send(`/documents/${encodeURIComponent(id)}`, { method: "DELETE" }),
  pageImage: (documentId: string, page: number) =>
    `${BASE}/documents/${encodeURIComponent(documentId)}/pages/${page}`,

  users: () => get<User[]>("/users"),
  createUser: (user: { email: string; display_name: string; password: string; role: Role }) =>
    send("/users", withJson("POST", user)),
  updateUser: (id: string, change: { is_active?: boolean; role?: Role; password?: string }) =>
    send(`/users/${encodeURIComponent(id)}`, withJson("PATCH", change)),
};
