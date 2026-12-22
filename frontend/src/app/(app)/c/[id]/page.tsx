import { Chat } from "@/components/chat";

export default async function ConversationPage({ params }: { params: Promise<{ id: string }> }) {
  const { id } = await params;
  return <Chat key={id} conversationId={id} />;
}
