"use client";

import { useRouter } from "next/navigation";
import { type FormEvent, useState } from "react";

import { api, messageOf } from "@/lib/api";

import { Button, Field, Notice } from "./ui";

export function SignInForm({ hasExpired }: { hasExpired: boolean }) {
  const router = useRouter();
  const [isBusy, setIsBusy] = useState(false);
  const [error, setError] = useState("");

  async function submit(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    const form = new FormData(event.currentTarget);
    setIsBusy(true);
    setError("");
    try {
      await api.signIn(String(form.get("email")), String(form.get("password")));
      router.replace("/");
    } catch (reason) {
      setError(messageOf(reason));
      setIsBusy(false);
    }
  }

  return (
    <form method="post" onSubmit={submit} className="space-y-4">
      {hasExpired && !error && <Notice tone="warn">Your session has ended. Please sign in again.</Notice>}
      {error && <Notice tone="bad">{error}</Notice>}
      <Field label="E-mail" name="email" type="email" autoComplete="username" required />
      <Field label="Password" name="password" type="password" autoComplete="current-password" required />
      <Button look="primary" type="submit" className="w-full" disabled={isBusy}>
        {isBusy ? "Signing in…" : "Sign in"}
      </Button>
      <p className="text-sm text-muted">Accounts are created by an administrator.</p>
    </form>
  );
}
