"use client";

import { useEffect, useRef, useState } from "react";

import { api } from "@/lib/api";
import { pageReference } from "@/lib/format";
import type { Citation } from "@/lib/types";

import { Button, Notice, Spinner } from "./ui";

/** The evidence behind a citation: the book's own words beside the page they are on. */
export function SourcePanel({
  citation,
  number,
  onClose,
}: {
  citation: Citation;
  number: number;
  onClose: () => void;
}) {
  const heading = useRef<HTMLHeadingElement>(null);
  const [page, setPage] = useState(citation.page_start);

  useEffect(() => {
    heading.current?.focus();
    function closeOnEscape(event: KeyboardEvent) {
      if (event.key === "Escape") onClose();
    }
    window.addEventListener("keydown", closeOnEscape);
    return () => window.removeEventListener("keydown", closeOnEscape);
  }, [onClose]);

  return (
    <section
      aria-label="Source"
      className="fixed inset-0 z-10 flex flex-col overflow-y-auto border-line bg-surface lg:static lg:z-auto lg:w-[28rem] lg:shrink-0 lg:border-l xl:w-[34rem]"
    >
      <header className="sticky top-0 flex items-start justify-between gap-4 border-b border-line bg-surface px-5 py-4">
        <div>
          <h2 ref={heading} tabIndex={-1} className="font-semibold outline-none">
            [{number}] {citation.title}
          </h2>
          <p className="text-sm text-muted">{pageReference(citation)}</p>
        </div>
        <Button onClick={onClose}>Close</Button>
      </header>
      <div className="space-y-6 p-5">
        {citation.passage === null ? (
          <Notice>
            This source is no longer available. The document was deleted or processed again since
            this answer was written.
          </Notice>
        ) : (
          <>
            <div>
              <h3 className="mb-2 text-sm font-medium text-muted">Text from the book</h3>
              <blockquote className="border-l-2 border-accent pl-4 font-book text-[0.95rem] leading-relaxed whitespace-pre-line">
                {citation.passage}
              </blockquote>
            </div>
            <div>
              <div className="mb-2 flex min-h-9 items-center justify-between gap-2">
                <h3 className="text-sm font-medium text-muted">The page itself</h3>
                {citation.page_end > citation.page_start && (
                  <div className="flex gap-2">
                    <Button disabled={page <= citation.page_start} onClick={() => setPage(page - 1)}>
                      Previous
                    </Button>
                    <Button disabled={page >= citation.page_end} onClick={() => setPage(page + 1)}>
                      Next
                    </Button>
                  </div>
                )}
              </div>
              <PageImage key={page} documentId={citation.document_id} title={citation.title} page={page} />
            </div>
          </>
        )}
      </div>
    </section>
  );
}

function PageImage({ documentId, title, page }: { documentId: string; title: string; page: number }) {
  const [state, setState] = useState<"loading" | "shown" | "failed">("loading");
  const address = api.pageImage(documentId, page);
  if (state === "failed") return <Notice tone="warn">This page cannot be shown.</Notice>;
  return (
    <figure>
      {state === "loading" && (
        <p role="status" className="flex items-center gap-3 py-6 text-sm text-muted">
          <Spinner /> Opening page {page}…
        </p>
      )}
      <a href={address} target="_blank" rel="noreferrer" title="Open the page in a new tab">
        {/* Drawn on demand for one user, so image optimisation would only copy it around. */}
        {/* eslint-disable-next-line @next/next/no-img-element */}
        <img
          src={address}
          alt={`Page ${page} of ${title}`}
          onLoad={() => setState("shown")}
          onError={() => setState("failed")}
          className={`w-full rounded border border-line bg-white ${state === "shown" ? "" : "sr-only"}`}
        />
      </a>
      {state === "shown" && (
        <figcaption className="mt-1 text-sm text-muted">
          PDF page {page}. Select it to open it larger.
        </figcaption>
      )}
    </figure>
  );
}
