import { SignInForm } from "@/components/sign-in-form";

export default async function SignInPage({
  searchParams,
}: {
  searchParams: Promise<{ expired?: string }>;
}) {
  const { expired } = await searchParams;
  return (
    <main className="mx-auto flex min-h-dvh max-w-sm flex-col justify-center p-6">
      <h1 className="text-2xl font-semibold">Medical Library</h1>
      <p className="mt-2 mb-8 text-sm text-muted">
        Answers from medical textbooks, with the page they come from.
      </p>
      <SignInForm hasExpired={expired !== undefined} />
    </main>
  );
}
