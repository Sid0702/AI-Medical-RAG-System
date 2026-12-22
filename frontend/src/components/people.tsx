"use client";

import { type FormEvent, useCallback, useEffect, useState } from "react";

import { api, messageOf } from "@/lib/api";
import { shortDate } from "@/lib/format";
import type { Role, User } from "@/lib/types";

import { PASSWORD_HINT } from "./account";
import { useWorkspace } from "./session";
import { Button, Field, Loading, Notice, PageHeading } from "./ui";

/** Accounts, for administrators. The API enforces the role; this only hides the page. */
export function People() {
  const { user: me } = useWorkspace();
  const [users, setUsers] = useState<User[] | null>(null);
  const [error, setError] = useState("");
  const [busyId, setBusyId] = useState("");
  const isAdmin = me.role === "admin";

  const load = useCallback(async () => {
    try {
      setUsers(await api.users());
    } catch (reason) {
      setError(messageOf(reason));
    }
  }, []);

  useEffect(() => {
    // Loading the list is what this effect is for.
    // eslint-disable-next-line react-hooks/set-state-in-effect
    if (isAdmin) void load();
  }, [isAdmin, load]);

  async function setActive(user: User) {
    setBusyId(user.id);
    setError("");
    try {
      await api.updateUser(user.id, { is_active: !user.is_active });
      await load();
    } catch (reason) {
      setError(messageOf(reason));
    }
    setBusyId("");
  }

  return (
    <div className="h-full overflow-y-auto">
      <div className="mx-auto max-w-3xl px-4 py-8 md:px-6">
        <PageHeading title="People">
          Administrators manage accounts. They cannot see other people’s documents or conversations.
        </PageHeading>
        {!isAdmin && <Notice tone="warn">Only administrators can open this page.</Notice>}
        {error && <Notice tone="bad">{error}</Notice>}
        {isAdmin && !users && !error && <Loading>Loading accounts…</Loading>}
        {users && (
          <>
            <ul className="mt-4 divide-y divide-line rounded-lg border border-line bg-surface">
              {users.map((user) => (
                <li key={user.id} className="flex flex-wrap items-center gap-4 px-4 py-3">
                  <div className="min-w-0 flex-1 basis-60">
                    <p className="font-medium break-words">{user.display_name}</p>
                    <p className="text-sm break-words text-muted">
                      {user.email}
                      {user.role === "admin" && " · Administrator"}
                      {user.last_login_at
                        ? ` · last signed in ${shortDate(user.last_login_at)}`
                        : " · never signed in"}
                    </p>
                  </div>
                  {!user.is_active && <span className="text-sm text-bad">Disabled</span>}
                  {user.id !== me.id && (
                    <Button disabled={busyId === user.id} onClick={() => void setActive(user)}>
                      {user.is_active ? "Disable" : "Enable"}
                    </Button>
                  )}
                </li>
              ))}
            </ul>
            <NewPerson onCreated={load} />
          </>
        )}
      </div>
    </div>
  );
}

function NewPerson({ onCreated }: { onCreated: () => Promise<void> }) {
  const [isBusy, setIsBusy] = useState(false);
  const [error, setError] = useState("");

  async function submit(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    const form = event.currentTarget;
    const values = new FormData(form);
    setIsBusy(true);
    setError("");
    try {
      await api.createUser({
        email: String(values.get("email")),
        display_name: String(values.get("name")),
        password: String(values.get("password")),
        role: String(values.get("role")) as Role,
      });
      form.reset();
      await onCreated();
    } catch (reason) {
      setError(messageOf(reason));
    }
    setIsBusy(false);
  }

  return (
    <section className="mt-8 max-w-md">
      <h2 className="mb-4 font-medium">Add a person</h2>
      <form method="post" onSubmit={submit} className="space-y-4">
        <Field label="Name" name="name" maxLength={100} autoComplete="off" />
        <Field label="E-mail" name="email" type="email" autoComplete="off" required />
        <Field label="First password" hint={`${PASSWORD_HINT} They can change it after signing in.`} name="password" type="password" autoComplete="new-password" minLength={12} maxLength={128} required />
        <div>
          <label htmlFor="role" className="mb-1 block text-sm font-medium">
            Role
          </label>
          <select id="role" name="role" className="w-full rounded-md border border-line bg-surface px-3 py-2">
            <option value="user">User</option>
            <option value="admin">Administrator</option>
          </select>
        </div>
        {error && <Notice tone="bad">{error}</Notice>}
        <Button look="primary" type="submit" disabled={isBusy}>
          {isBusy ? "Adding…" : "Add person"}
        </Button>
      </form>
    </section>
  );
}
