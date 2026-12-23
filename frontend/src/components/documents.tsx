"use client";

import { type DragEvent, useCallback, useEffect, useRef, useState } from "react";

import { api, messageOf } from "@/lib/api";
import { fileSize, shortDate } from "@/lib/format";
import type { DocumentStatus, LibraryDocument } from "@/lib/types";

import { ConfirmDialog } from "./confirm";
import { Button, Loading, Notice, PageHeading, Spinner } from "./ui";

const CHECK_EVERY_MS = 2000;
const WORKING: DocumentStatus[] = ["queued", "processing"];

const PROBLEMS: Record<string, string> = {
  invalid_pdf: "This file is damaged or is not a PDF.",
  encrypted_pdf: "This PDF is protected by a password. Remove the password and upload it again.",
  no_text: "No readable text was found.",
  ocr_failed: "The scanned pages could not be read. Upload the file again to retry.",
};

const isWorking = (document: LibraryDocument) =>
  WORKING.includes(document.status) ||
  (document.status === "processed" && document.visibility === "private");

export function Documents() {
  const [documents, setDocuments] = useState<LibraryDocument[] | null>(null);
  const [error, setError] = useState("");
  const [toDelete, setToDelete] = useState<LibraryDocument | null>(null);

  const load = useCallback(async () => {
    try {
      setDocuments(await api.documents());
      setError("");
    } catch (reason) {
      setError(messageOf(reason));
    }
  }, []);

  useEffect(() => {
    // Loading the list is what this effect is for.
    // eslint-disable-next-line react-hooks/set-state-in-effect
    void load();
  }, [load]);

  const someWorking = documents?.some(isWorking) ?? false;
  useEffect(() => {
    if (!someWorking) return;
    const timer = setInterval(() => void load(), CHECK_EVERY_MS);
    return () => clearInterval(timer);
  }, [someWorking, load]);

  const mine = documents?.filter((document) => document.visibility === "private") ?? [];
  const shared = documents?.filter((document) => document.visibility === "library") ?? [];

  return (
    <div className="h-full overflow-y-auto">
      <div className="mx-auto max-w-4xl px-4 py-8 md:px-6">
        <PageHeading title="Documents">
          Only you can see and search the files you upload. The shared books are there for everyone.
        </PageHeading>
        <Upload onUploaded={load} />
        {error && (
          <div className="mt-4 space-y-3">
            <Notice tone="bad">{error}</Notice>
            <Button onClick={() => void load()}>Try again</Button>
          </div>
        )}
        {!documents && !error && <Loading>Loading documents…</Loading>}
        {documents && (
          <>
            <Section title="My documents" empty="You have not uploaded anything yet.">
              {mine.map((document) => (
                <Row key={document.id} document={document} onDelete={() => setToDelete(document)} />
              ))}
            </Section>
            <Section title="Shared books" empty="No shared books have been added.">
              {shared.map((document) => (
                <Row key={document.id} document={document} />
              ))}
            </Section>
          </>
        )}
      </div>
      {toDelete && (
        <ConfirmDialog
          title="Delete this document?"
          text={`“${toDelete.title}” will be removed for good, with its text and search entries. Earlier answers keep the page number but lose the quoted text.`}
          action="Delete document"
          onConfirm={async () => {
            await api.deleteDocument(toDelete.id);
            await load();
          }}
          onClose={() => setToDelete(null)}
        />
      )}
    </div>
  );
}

function Section({
  title,
  empty,
  children,
}: {
  title: string;
  empty: string;
  children: React.ReactNode[];
}) {
  return (
    <section className="mt-8">
      <h2 className="mb-2 font-medium">{title}</h2>
      {children.length ? (
        <ul className="divide-y divide-line rounded-lg border border-line bg-surface">{children}</ul>
      ) : (
        <p className="text-sm text-muted">{empty}</p>
      )}
    </section>
  );
}

function Row({ document, onDelete }: { document: LibraryDocument; onDelete?: () => void }) {
  const details = [
    document.page_count ? `${document.page_count} pages` : null,
    fileSize(document.size_bytes),
    onDelete ? `added ${shortDate(document.created_at)}` : null,
  ].filter(Boolean);
  return (
    <li className="flex flex-wrap items-center gap-x-4 gap-y-2 px-4 py-3">
      <div className="min-w-0 flex-1 basis-60">
        <p className="font-medium break-words">{document.title}</p>
        <p className="text-sm text-muted">{details.join(" · ")}</p>
        {document.status === "failed" && (
          <p className="mt-1 text-sm text-bad">
            {PROBLEMS[document.error_code ?? ""] ??
              "Processing stopped. Upload the file again to retry."}
          </p>
        )}
        {document.unreadable_pages > 0 && document.status !== "failed" && (
          <p className="mt-1 text-sm text-warn">
            {document.unreadable_pages === 1
              ? "1 page could not be read and is not searched."
              : `${document.unreadable_pages} pages could not be read and are not searched.`}
          </p>
        )}
      </div>
      <StatusLabel document={document} />
      {onDelete && (
        <Button
          look="quiet"
          disabled={isWorking(document)}
          aria-label={`Delete ${document.title}`}
          onClick={onDelete}
        >
          Delete
        </Button>
      )}
    </li>
  );
}

function StatusLabel({ document }: { document: LibraryDocument }) {
  if (isWorking(document)) {
    const text = { queued: "Waiting", processing: "Reading pages" }[document.status as string];
    return (
      <span className="flex items-center gap-2 text-sm text-muted">
        <Spinner /> {text ?? "Adding to search"}
      </span>
    );
  }
  if (document.status === "indexed") return <span className="text-sm text-accent">Searchable</span>;
  if (document.status === "failed") return <span className="text-sm text-bad">Failed</span>;
  return <span className="text-sm text-muted">Not searchable yet</span>;
}

function Upload({ onUploaded }: { onUploaded: () => Promise<void> }) {
  const input = useRef<HTMLInputElement>(null);
  const [isDragging, setIsDragging] = useState(false);
  const [current, setCurrent] = useState("");
  const [problems, setProblems] = useState<string[]>([]);
  const isBusy = current !== "";

  async function upload(files: File[]) {
    if (isBusy) return;
    const failed: string[] = [];
    setProblems([]);
    for (const file of files) {
      setCurrent(file.name);
      try {
        await api.upload(file);
        await onUploaded();
      } catch (error) {
        failed.push(`${file.name}: ${messageOf(error)}`);
      }
    }
    setProblems(failed);
    setCurrent("");
    if (input.current) input.current.value = "";
  }

  function drop(event: DragEvent) {
    event.preventDefault();
    setIsDragging(false);
    void upload([...event.dataTransfer.files]);
  }

  return (
    <div className="space-y-3">
      <div
        onDragOver={(event) => {
          event.preventDefault();
          setIsDragging(true);
        }}
        onDragLeave={() => setIsDragging(false)}
        onDrop={drop}
        className={`flex flex-wrap items-center gap-4 rounded-lg border border-dashed px-5 py-6 ${
          isDragging ? "border-accent bg-accent-soft" : "border-line bg-surface"
        }`}
      >
        <input
          ref={input}
          type="file"
          accept="application/pdf,.pdf"
          multiple
          className="hidden"
          aria-label="PDF files"
          onChange={(event) => void upload([...(event.target.files ?? [])])}
        />
        <Button look="primary" disabled={isBusy} onClick={() => input.current?.click()}>
          Upload PDF
        </Button>
        <p role="status" className="flex items-center gap-2 text-sm text-muted">
          {isBusy ? (
            <>
              <Spinner /> Uploading {current}…
            </>
          ) : (
            "Or drop files here. Do not upload anything with patient details."
          )}
        </p>
      </div>
      {problems.map((problem) => (
        <Notice key={problem} tone="bad">
          {problem}
        </Notice>
      ))}
    </div>
  );
}
