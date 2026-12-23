import type { Citation } from "./types";

function span(start: string | number, end: string | number): string {
  return start === end ? `${start}` : `${start}–${end}`;
}

/** For example: PDF page 450–451 (printed 434–435). */
export function pageReference(citation: Citation): string {
  const { page_start, page_end, page_label_start, page_label_end } = citation;
  const printed =
    page_label_start && page_label_end ? ` (printed ${span(page_label_start, page_label_end)})` : "";
  return `PDF page ${span(page_start, page_end)}${printed}`;
}

export function fileSize(bytes: number): string {
  return bytes < 1024 * 1024
    ? `${Math.max(1, Math.round(bytes / 1024))} KB`
    : `${(bytes / 1024 / 1024).toFixed(1)} MB`;
}

export function shortDate(iso: string): string {
  return new Date(iso).toLocaleDateString(undefined, { dateStyle: "medium" });
}
