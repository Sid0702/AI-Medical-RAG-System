/** What the API sends. Keep in step with backend/src/medical_rag/api/schemas.py. */

export type Role = "user" | "admin";

export interface User {
  id: string;
  email: string;
  display_name: string;
  role: Role;
  is_active: boolean;
  created_at: string;
  last_login_at: string | null;
}

export interface Session {
  user: User;
  csrf_token: string;
}

export type AnswerStatus = "answered" | "insufficient_evidence" | "personal_advice" | "failed";

export interface Citation {
  chunk_id: string;
  document_id: string;
  title: string;
  page_start: number;
  page_end: number;
  page_label_start: string | null;
  page_label_end: string | null;
  passage: string | null;
}

export interface Message {
  id: string;
  role: "user" | "assistant";
  content: string;
  status: AnswerStatus | null;
  error_code: string | null;
  statements: { text: string; sources: number[] }[];
  citations: Citation[];
  created_at: string;
}

export interface ChatResult {
  conversation_id: string;
  message: Message;
}

export interface Conversation {
  id: string;
  title: string;
  created_at: string;
  updated_at: string;
}

export interface ConversationDetail extends Conversation {
  messages: Message[];
}

export type DocumentStatus = "queued" | "processing" | "processed" | "indexed" | "failed";

export interface LibraryDocument {
  id: string;
  title: string;
  filename: string;
  visibility: "private" | "library";
  status: DocumentStatus;
  error_code: string | null;
  size_bytes: number;
  page_count: number;
  unreadable_pages: number;
  created_at: string;
}

export type Stage = "searching" | "writing" | "correcting";
