"use client";

import { useRouter } from "next/navigation";
import { useCallback, useEffect, useRef, useState } from "react";

import { api, messageOf } from "@/lib/api";
import type { Message, Stage } from "@/lib/types";

import { Answer, type SelectedSource } from "./answer";
import { Composer } from "./composer";
import { useWorkspace } from "./session";
import { SourcePanel } from "./source-panel";
import { Button, Loading, Notice, Spinner } from "./ui";

const STAGES: Record<Stage, string> = {
  searching: "Searching the library",
  writing: "Reading the passages and writing an answer",
  correcting: "Checking the answer against its sources again",
};

export function Chat({ conversationId }: { conversationId?: string }) {
  const router = useRouter();
  const { reloadConversations } = useWorkspace();
  const [messages, setMessages] = useState<Message[] | null>(conversationId ? null : []);
  const [pending, setPending] = useState<{ question: string; stage: Stage } | null>(null);
  const [problem, setProblem] = useState<{ text: string; question?: string } | null>(null);
  const [selected, setSelected] = useState<SelectedSource | null>(null);
  const waiting = useRef<AbortController | null>(null);
  const end = useRef<HTMLDivElement>(null);

  const load = useCallback(async () => {
    if (!conversationId) return;
    setProblem(null);
    try {
      setMessages((await api.conversation(conversationId)).messages);
    } catch (error) {
      setProblem({ text: messageOf(error) });
    }
  }, [conversationId]);

  useEffect(() => {
    // Loading the conversation is what this effect is for.
    // eslint-disable-next-line react-hooks/set-state-in-effect
    void load();
    return () => waiting.current?.abort();
  }, [load]);

  const count = messages?.length ?? 0;
  useEffect(() => {
    if (count || pending) end.current?.scrollIntoView({ block: "end" });
  }, [count, pending]);

  const closeSource = useCallback(() => setSelected(null), []);

  async function ask(question: string) {
    const controller = new AbortController();
    waiting.current = controller;
    setProblem(null);
    setPending({ question, stage: "searching" });
    try {
      const result = await api.ask(
        question,
        conversationId,
        (stage) => setPending({ question, stage }),
        controller.signal,
      );
      void reloadConversations().catch(() => {});
      if (!conversationId) {
        router.replace(`/c/${result.conversation_id}`);
        return; // the conversation page shows the exchange; keep the progress until then
      }
      const asked: Message = {
        ...result.message,
        id: `question-${result.message.id}`,
        role: "user",
        content: question,
      };
      setMessages((earlier) => [...(earlier ?? []), asked, result.message]);
      setPending(null);
    } catch (error) {
      if (controller.signal.aborted) return;
      setPending(null);
      setProblem({ text: messageOf(error), question });
      void reloadConversations().catch(() => {});
    }
  }

  function stop() {
    waiting.current?.abort();
    setPending(null);
    setProblem({
      text: "You stopped waiting. The answer will still be saved in this conversation when it is ready.",
    });
    void reloadConversations().catch(() => {});
  }

  if (messages === null) {
    return problem ? (
      <div className="mx-auto max-w-3xl space-y-4 p-6">
        <Notice tone="bad">{problem.text}</Notice>
        <Button onClick={() => void load()}>Try again</Button>
      </div>
    ) : (
      <Loading>Opening the conversation…</Loading>
    );
  }

  const isUnanswered = !pending && messages.at(-1)?.role === "user";
  const isEmpty = messages.length === 0 && !pending;

  return (
    <div className="flex h-full">
      <div className="flex min-w-0 flex-1 flex-col">
        <div className="min-h-0 flex-1 overflow-y-auto">
          <div className="mx-auto max-w-3xl space-y-6 px-4 py-8 md:px-6">
            <h1 className={isEmpty ? "text-2xl font-semibold" : "sr-only"}>
              {isEmpty ? "What would you like to look up?" : "Conversation"}
            </h1>
            {isEmpty && (
              <p className="max-w-xl text-muted">
                Answers come only from the books in your library. Every statement links to the page it
                was taken from, so you can check it. Each question is answered on its own, so name the
                drug or disease every time.
              </p>
            )}
            <ol className="space-y-6">
              {messages.map((message, index) => (
                <li key={message.id}>
                  {message.role === "user" ? (
                    <Question text={message.content} />
                  ) : (
                    <Answer
                      message={message}
                      selected={selected}
                      onSelect={setSelected}
                      onRetry={
                        index === messages.length - 1 && !pending
                          ? () => void ask(messages[index - 1]?.content ?? "")
                          : undefined
                      }
                    />
                  )}
                </li>
              ))}
            </ol>
            {pending && (
              <>
                <Question text={pending.question} />
                <Progress stage={pending.stage} />
              </>
            )}
            {isUnanswered && !problem && (
              <Notice>
                <p>This question has no answer yet. It may still be in progress.</p>
                <Button className="mt-3" onClick={() => void load()}>
                  Check again
                </Button>
              </Notice>
            )}
            {problem && (
              <Notice tone={problem.question ? "bad" : "neutral"}>
                <p>{problem.text}</p>
                {problem.question && (
                  <Button className="mt-3" onClick={() => void ask(problem.question ?? "")}>
                    Ask again
                  </Button>
                )}
              </Notice>
            )}
            <div ref={end} />
          </div>
        </div>
        <div className="mx-auto w-full max-w-3xl px-4 pb-4 md:px-6">
          <Composer isBusy={pending !== null} onAsk={(question) => void ask(question)} onStop={stop} />
          <p className="mt-2 text-center text-sm text-muted">
            For study and reference. Answers can be wrong and do not replace a clinician’s judgment.
          </p>
        </div>
      </div>
      {selected && (
        <SourcePanel
          key={`${selected.messageId}-${selected.number}`}
          citation={selected.citation}
          number={selected.number}
          onClose={closeSource}
        />
      )}
    </div>
  );
}

function Question({ text }: { text: string }) {
  return (
    <p className="border-l-2 border-line pl-4 text-lg font-medium break-words whitespace-pre-line">
      <span className="sr-only">You asked: </span>
      {text}
    </p>
  );
}

function Progress({ stage }: { stage: Stage }) {
  const [seconds, setSeconds] = useState(0);
  useEffect(() => {
    const timer = setInterval(() => setSeconds((value) => value + 1), 1000);
    return () => clearInterval(timer);
  }, []);
  return (
    <div className="flex items-center gap-3 text-sm text-muted">
      <Spinner />
      <p>
        <span role="status">{STAGES[stage]}</span>
        <span aria-hidden> · {seconds} s</span>
        <span className="block">This usually takes about 20 seconds.</span>
      </p>
    </div>
  );
}
