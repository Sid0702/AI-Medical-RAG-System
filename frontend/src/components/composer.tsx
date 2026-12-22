"use client";

import { type FormEvent, type KeyboardEvent, useState } from "react";

import { Button } from "./ui";

const LONGEST = 1000;
const SHORTEST = 3;

export function Composer({
  isBusy,
  onAsk,
  onStop,
}: {
  isBusy: boolean;
  onAsk: (question: string) => void;
  onStop: () => void;
}) {
  const [text, setText] = useState("");
  const question = text.trim();
  const canAsk = !isBusy && question.length >= SHORTEST;

  function submit(event?: FormEvent) {
    event?.preventDefault();
    if (!canAsk) return;
    setText("");
    onAsk(question);
  }

  function submitOnEnter(event: KeyboardEvent) {
    if (event.key === "Enter" && !event.shiftKey && !event.nativeEvent.isComposing) {
      event.preventDefault();
      submit();
    }
  }

  return (
    <form onSubmit={submit} className="rounded-lg border border-line bg-surface p-2 focus-within:border-accent">
      <label htmlFor="question" className="sr-only">
        Your question
      </label>
      <textarea
        id="question"
        rows={2}
        maxLength={LONGEST}
        value={text}
        onChange={(event) => setText(event.target.value)}
        onKeyDown={submitOnEnter}
        placeholder="For example: What is cradle cap?"
        className="block w-full resize-none bg-transparent px-3 py-2 outline-none placeholder:text-muted"
      />
      <div className="flex items-center justify-between gap-3 px-1">
        <p className="text-sm text-muted">
          {text.length > LONGEST * 0.8 ? `${LONGEST - text.length} characters left` : ""}
        </p>
        {isBusy ? (
          <Button onClick={onStop}>Stop waiting</Button>
        ) : (
          <Button look="primary" type="submit" disabled={!canAsk}>
            Ask
          </Button>
        )}
      </div>
    </form>
  );
}
