"use client";

import { useRouter } from "next/navigation";
import {
  createContext,
  type ReactNode,
  useCallback,
  useContext,
  useEffect,
  useRef,
  useState,
} from "react";

import { api, ApiError, messageOf, whenSignedOut } from "@/lib/api";
import type { Conversation, User } from "@/lib/types";

import { Button, Loading, Notice } from "./ui";

interface Workspace {
  user: User;
  conversations: Conversation[] | null;
  reloadConversations: () => Promise<void>;
  signOut: () => Promise<void>;
}

const WorkspaceContext = createContext<Workspace | null>(null);

export function useWorkspace(): Workspace {
  const workspace = useContext(WorkspaceContext);
  if (!workspace) throw new Error("useWorkspace needs a WorkspaceProvider");
  return workspace;
}

/** Loads the signed-in user and sends everyone else to the sign-in page. */
export function WorkspaceProvider({ children }: { children: ReactNode }) {
  const router = useRouter();
  const [user, setUser] = useState<User | null>(null);
  const wasSignedIn = useRef(false);
  const [error, setError] = useState("");
  const [conversations, setConversations] = useState<Conversation[] | null>(null);

  const reloadConversations = useCallback(async () => {
    setConversations(await api.conversations());
  }, []);

  const load = useCallback(async () => {
    setError("");
    try {
      const session = await api.session();
      wasSignedIn.current = true;
      setUser(session.user);
    } catch (reason) {
      if (!(reason instanceof ApiError && reason.status === 401)) setError(messageOf(reason));
      return;
    }
    // The list is a convenience; asking questions works without it.
    await reloadConversations().catch(() => setConversations([]));
  }, [reloadConversations]);

  useEffect(() => {
    const stop = whenSignedOut(() =>
      router.replace(wasSignedIn.current ? "/sign-in?expired=1" : "/sign-in"),
    );
    // Loading data for the first view is what this effect is for.
    // eslint-disable-next-line react-hooks/set-state-in-effect
    void load();
    return stop;
  }, [load, router]);

  async function signOut() {
    await api.signOut().catch(() => {}); // an ended session is signed out as well
    router.replace("/sign-in");
  }

  if (error) {
    return (
      <main className="mx-auto max-w-lg space-y-4 p-8">
        <Notice tone="bad">{error}</Notice>
        <Button onClick={() => void load()}>Try again</Button>
      </main>
    );
  }
  if (!user) return <Loading>Opening your workspace…</Loading>;
  return (
    <WorkspaceContext value={{ user, conversations, reloadConversations, signOut }}>
      {children}
    </WorkspaceContext>
  );
}
