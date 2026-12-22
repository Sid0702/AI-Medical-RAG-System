# Product and Interface Design

## Design goal

Create a calm, trustworthy medical knowledge research interface. It
should feel like a professional evidence workspace, not a consumer
chatbot or a clinical decision-support device.

The interface must make clear: 1. What the user asked. 2. What evidence
was retrieved. 3. Where the evidence came from.

## Technology

-   Next.js App Router, React, TypeScript, Tailwind CSS.
-   Small reusable component set; avoid a large UI framework unless
    justified.
-   Typed API client for FastAPI.

## Main areas

### Chat workspace

-   Conversation history navigation and new-conversation action.
-   Question composer with submit, loading, and cancel/stop behavior.
-   Readable answer sections.
-   Explicit retrieval, generation, error, and insufficient-evidence
    states.
-   Persistent informational disclaimer: not a substitute for
    professional clinical judgment.

### Document library

-   Upload supported PDF files.
-   Show status: queued, processing, indexed, or failed.
-   Display title, page count, upload date, and processing result when
    available.
-   Allow authorized deletion of a document and its derived index data.
-   Never expose documents belonging to another user.

### Sources and evidence

-   Display source title, page number, and relevant excerpt.
-   Make source references open the corresponding document/page when
    supported.
-   Distinguish quotations from generated summaries.
-   Clearly indicate conflicting or insufficient evidence.
-   Never show fabricated source labels or page numbers.

### Conversation history

-   Show only conversations the user is authorized to access.
-   Support opening and deleting conversations under the retention
    policy.
-   Do not imply that chat history is equivalent to medical-record
    memory.

## Visual direction

-   Professional, restrained, readable.
-   Neutral backgrounds with one primary accent.
-   High contrast, consistent spacing, typography, borders, and radii.
-   Avoid excessive gradients, decorative medical imagery, or alarm-like
    red styling.
-   Use status colors only for meaningful states.
-   Responsive desktop, tablet, and mobile layouts.

## Interaction and accessibility

Every data-driven screen handles empty, loading, success, partial,
validation error, network error, permission denied, insufficient
evidence, and ingestion failure states. Use semantic HTML, accessible
names, keyboard navigation, visible focus, sufficient contrast, and
reduced-motion support. Buttons show disabled/loading states and prevent
duplicate submissions.

## Medical trust

-   Do not present output as diagnosis or prescription.
-   Show citations close to the claims they support.
-   Label uncertainty and missing evidence.
-   Do not use fabricated doctor profiles, institutional seals, or
    clinical-validation claims.

## Authentication and account experience

- Provide sign-in and sign-out screens; registration is disabled by default unless explicitly enabled for the deployment.
- Show the signed-in account and a clear session-expired state. Protect dashboard routes and redirect unauthenticated users to sign-in.
- Do not store access tokens in localStorage. Prefer secure, HttpOnly, SameSite cookies with CSRF protection for cookie-authenticated mutations; keep token handling in the typed API client.
- Show permission-denied states without revealing whether another user's document or conversation exists.

## Document sharing and access experience

- Document library defaults to “My documents”. A separate “Shared with me” view shows documents with active ACL grants.
- Owners can share with a registered user and select Viewer or Editor; owners can revoke access. Do not expose public links in the MVP.
- Show role and owner information only when the viewer is authorized. Confirm destructive delete/revoke actions and explain that deleting a document removes its derived chunks/index entries according to retention policy.
- Source viewer must re-check authorization on every document/page request; citations must not bypass document permissions.

## Evaluation workspace (admin/developer only)

- Provide an evaluation-run summary for authorized admins/developers: dataset version, RAGAS version, evaluator model, run date, aggregate metrics, per-example failures, and downloadable report.
- Display Faithfulness, Answer Relevancy, Context Precision, Context Recall, Noise Sensitivity, citation validity, retrieval metrics, and abstention results separately. Show sample size and missing/failed evaluations.
- Label all scores as engineering quality indicators, not clinical validation. Do not expose evaluation examples containing sensitive data to ordinary users.

## Monitoring and operational UI

- User-facing UI shows safe request status and retry guidance, not stack traces or internal infrastructure details.
- Admin operational view may show service health, request/error/latency trends, ingestion queue outcomes, model availability, and citation/abstention rates. Do not display raw prompts, document text, or patient identifiers.
