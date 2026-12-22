"use client";

import Link from "next/link";
import { usePathname, useRouter } from "next/navigation";
import { type ReactNode, useState } from "react";

import { api } from "@/lib/api";
import type { Conversation } from "@/lib/types";

import { ConfirmDialog } from "./confirm";
import { useWorkspace } from "./session";
import { Button } from "./ui";

export function Shell({ children }: { children: ReactNode }) {
  const [isMenuOpen, setIsMenuOpen] = useState(false);
  return (
    <div className="flex h-dvh flex-col md:flex-row">
      <div className="flex items-center justify-between border-b border-line bg-surface px-4 py-2 md:hidden">
        <span className="font-semibold">Medical Library</span>
        <Button aria-expanded={isMenuOpen} aria-controls="menu" onClick={() => setIsMenuOpen(!isMenuOpen)}>
          {isMenuOpen ? "Close menu" : "Menu"}
        </Button>
      </div>
      <aside
        id="menu"
        className={`${isMenuOpen ? "flex" : "hidden"} min-h-0 flex-1 flex-col border-line bg-surface md:flex md:w-64 md:flex-none md:border-r`}
      >
        <Menu onNavigate={() => setIsMenuOpen(false)} />
      </aside>
      <main className={`${isMenuOpen ? "hidden md:block" : ""} min-h-0 min-w-0 flex-1`}>{children}</main>
    </div>
  );
}

function Menu({ onNavigate }: { onNavigate: () => void }) {
  const { user, conversations, reloadConversations, signOut } = useWorkspace();
  const pathname = usePathname();
  const router = useRouter();
  const [toDelete, setToDelete] = useState<Conversation | null>(null);

  function link(href: string, label: string) {
    const isCurrent = pathname === href;
    return (
      <Link
        href={href}
        onClick={onNavigate}
        aria-current={isCurrent ? "page" : undefined}
        className={`block rounded-md px-3 py-2 text-sm ${isCurrent ? "bg-accent-soft font-medium" : "hover:bg-page"}`}
      >
        {label}
      </Link>
    );
  }

  async function remove(conversation: Conversation) {
    await api.deleteConversation(conversation.id);
    if (pathname === `/c/${conversation.id}`) router.push("/");
    await reloadConversations();
  }

  return (
    <>
      <p className="hidden px-5 pt-5 font-semibold md:block">Medical Library</p>
      <nav aria-label="Main" className="space-y-1 p-3">
        {link("/", "New question")}
        {link("/documents", "Documents")}
      </nav>
      <nav aria-label="Conversations" className="min-h-0 flex-1 overflow-y-auto border-t border-line p-3">
        <h2 className="px-3 pb-1 text-sm font-medium text-muted">Conversations</h2>
        {conversations?.length === 0 && (
          <p className="px-3 py-1 text-sm text-muted">Your questions will be kept here.</p>
        )}
        <ul>
          {conversations?.map((conversation) => {
            const isCurrent = pathname === `/c/${conversation.id}`;
            return (
              <li key={conversation.id} className={`group flex items-center rounded-md ${isCurrent ? "bg-accent-soft" : "hover:bg-page"}`}>
                <Link
                  href={`/c/${conversation.id}`}
                  onClick={onNavigate}
                  aria-current={isCurrent ? "page" : undefined}
                  title={conversation.title}
                  className="min-w-0 flex-1 truncate px-3 py-2 text-sm"
                >
                  {conversation.title}
                </Link>
                <button
                  type="button"
                  aria-label={`Delete conversation: ${conversation.title}`}
                  onClick={() => setToDelete(conversation)}
                  className="mr-1 size-8 shrink-0 rounded text-lg leading-none text-muted hover:text-bad md:opacity-0 md:group-focus-within:opacity-100 md:group-hover:opacity-100"
                >
                  ×
                </button>
              </li>
            );
          })}
        </ul>
      </nav>
      <div className="border-t border-line p-3">
        {user.role === "admin" && link("/users", "People")}
        {link("/account", user.display_name)}
        <Button look="quiet" className="w-full justify-start" onClick={() => void signOut()}>
          Sign out
        </Button>
      </div>
      {toDelete && (
        <ConfirmDialog
          title="Delete this conversation?"
          text={`“${toDelete.title}” and its answers will be removed for good.`}
          action="Delete conversation"
          onConfirm={() => remove(toDelete)}
          onClose={() => setToDelete(null)}
        />
      )}
    </>
  );
}
