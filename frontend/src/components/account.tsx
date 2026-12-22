"use client";

import { type FormEvent, useState } from "react";

import { api, messageOf } from "@/lib/api";

import { useWorkspace } from "./session";
import { Button, Field, Notice, PageHeading } from "./ui";

export const PASSWORD_HINT = "12 characters or more.";

export function Account() {
  const { user } = useWorkspace();
  const [isBusy, setIsBusy] = useState(false);
  const [result, setResult] = useState<{ tone: "neutral" | "bad"; text: string } | null>(null);

  async function submit(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    const form = event.currentTarget;
    const values = new FormData(form);
    if (values.get("new") !== values.get("repeat")) {
      setResult({ tone: "bad", text: "The new passwords are different." });
      return;
    }
    setIsBusy(true);
    setResult(null);
    try {
      await api.changePassword(String(values.get("current")), String(values.get("new")));
      form.reset();
      setResult({ tone: "neutral", text: "Password changed. Other devices have been signed out." });
    } catch (error) {
      setResult({ tone: "bad", text: messageOf(error) });
    }
    setIsBusy(false);
  }

  return (
    <div className="h-full overflow-y-auto">
      <div className="mx-auto max-w-md px-4 py-8 md:px-6">
        <PageHeading title={user.display_name}>
          {user.email}
          {user.role === "admin" && " · Administrator"}
        </PageHeading>
        <h2 className="mb-4 font-medium">Change password</h2>
        <form method="post" onSubmit={submit} className="space-y-4">
          <input type="hidden" name="username" autoComplete="username" value={user.email} readOnly />
          <Field label="Current password" name="current" type="password" autoComplete="current-password" required />
          <Field label="New password" hint={PASSWORD_HINT} name="new" type="password" autoComplete="new-password" minLength={12} maxLength={128} required />
          <Field label="Repeat new password" name="repeat" type="password" autoComplete="new-password" required />
          {result && <Notice tone={result.tone}>{result.text}</Notice>}
          <Button look="primary" type="submit" disabled={isBusy}>
            {isBusy ? "Changing…" : "Change password"}
          </Button>
        </form>
      </div>
    </div>
  );
}
