"use client";

import { pageReference } from "@/lib/format";
import type { Citation, Message } from "@/lib/types";

import { Button, Notice } from "./ui";

export interface SelectedSource {
  messageId: string;
  number: number;
  citation: Citation;
}

export function Answer({
  message,
  selected,
  onSelect,
  onRetry,
}: {
  message: Message;
  selected: SelectedSource | null;
  onSelect: (source: SelectedSource) => void;
  onRetry?: () => void;
}) {
  if (message.status === "personal_advice") return <Notice tone="warn">{message.content}</Notice>;
  if (message.status === "insufficient_evidence") {
    return (
      <Notice>
        <p className="font-medium">No answer from the library</p>
        <p className="mt-1 text-muted">{message.content}</p>
      </Notice>
    );
  }
  if (message.status !== "answered") {
    return (
      <Notice tone="bad">
        <p>
          {message.error_code === "model_unavailable"
            ? "The language model is not running. Start Ollama, then ask again."
            : message.content}
        </p>
        {onRetry && (
          <Button className="mt-3" onClick={onRetry}>
            Ask again
          </Button>
        )}
      </Notice>
    );
  }

  const isSelected = (number: number) =>
    selected?.messageId === message.id && selected.number === number;
  const select = (number: number) => {
    const citation = message.citations[number - 1];
    if (citation) onSelect({ messageId: message.id, number, citation });
  };

  return (
    <div className="rounded-lg border border-line bg-surface">
      <div className="space-y-3 px-5 py-4 leading-relaxed">
        {message.statements.map((statement, index) => (
          <p key={index}>
            {statement.text}
            {statement.sources.map((number) => (
              <button
                key={number}
                type="button"
                onClick={() => select(number)}
                aria-label={`Source ${number}`}
                aria-pressed={isSelected(number)}
                className={`ml-1 inline-flex min-w-6 items-center justify-center rounded px-1.5 text-sm font-medium ${
                  isSelected(number)
                    ? "bg-accent text-on-accent"
                    : "bg-accent-soft text-accent hover:underline"
                }`}
              >
                {number}
              </button>
            ))}
          </p>
        ))}
      </div>
      <div className="border-t border-line px-3 py-3">
        <h3 className="px-2 pb-1 text-sm font-medium text-muted">Sources</h3>
        <ol>
          {message.citations.map((citation, index) => (
            <li key={citation.chunk_id}>
              <button
                type="button"
                onClick={() => select(index + 1)}
                className={`flex w-full gap-3 rounded-md px-2 py-1.5 text-left text-sm ${
                  isSelected(index + 1) ? "bg-accent-soft" : "hover:bg-page"
                }`}
              >
                <span className="w-4 shrink-0 text-right font-medium text-accent">{index + 1}</span>
                <span>
                  {citation.title}
                  <span className="text-muted"> · {pageReference(citation)}</span>
                </span>
              </button>
            </li>
          ))}
        </ol>
      </div>
    </div>
  );
}
