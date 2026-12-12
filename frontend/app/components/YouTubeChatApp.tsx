"use client";

import React, { FormEvent, KeyboardEvent, useEffect, useRef, useState } from "react";

interface LoadedVideo {
  video_id: string;
  url: string;
  chunk_count: number;
  transcript_length: number;
  cached: boolean;
}

interface ChatMessage {
  id: string;
  role: "user" | "assistant" | "error";
  content: string;
}

const SAMPLE_VIDEO_URL = "https://www.youtube.com/watch?v=wjZofJX0v4M";

const STARTER_PROMPTS = [
  "Can you summarize the video?",
  "What are the main topics discussed?",
  "Explain the key concepts mentioned in this transcript.",
];

let messageCounter = 0;
function nextMessageId(prefix: string): string {
  messageCounter += 1;
  return `${prefix}-${messageCounter}`;
}

async function extractErrorMessage(res: Response, fallback: string): Promise<string> {
  try {
    const data = (await res.json()) as { detail?: string; message?: string };
    return data.detail || data.message || fallback;
  } catch {
    return `${fallback} (HTTP ${res.status})`;
  }
}

export default function YouTubeChatApp() {
  const [urlInput, setUrlInput] = useState("");
  const [loadingVideo, setLoadingVideo] = useState(false);
  const [loadError, setLoadError] = useState<string | null>(null);
  const [activeVideo, setActiveVideo] = useState<LoadedVideo | null>(null);

  const [messages, setMessages] = useState<ChatMessage[]>([]);
  const [question, setQuestion] = useState("");
  const [sending, setSending] = useState(false);
  const [copiedId, setCopiedId] = useState<string | null>(null);

  const messagesEndRef = useRef<HTMLDivElement | null>(null);

  useEffect(() => {
    messagesEndRef.current?.scrollIntoView({ behavior: "smooth" });
  }, [messages, sending]);

  async function handleLoadVideo(targetUrl?: string) {
    const urlToLoad = (targetUrl ?? urlInput).trim();
    if (!urlToLoad || loadingVideo) return;

    if (targetUrl) {
      setUrlInput(targetUrl);
    }

    setLoadingVideo(true);
    setLoadError(null);

    try {
      const res = await fetch("/api/load", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ url: urlToLoad }),
      });

      if (!res.ok) {
        const msg = await extractErrorMessage(res, "Failed to load YouTube video.");
        setLoadError(msg);
        return;
      }

      const data = (await res.json()) as LoadedVideo;
      setActiveVideo(data);
      setMessages([]);
      setQuestion("");
    } catch {
      setLoadError(
        "Unable to reach the backend API. Make sure the FastAPI server is running on port 8000."
      );
    } finally {
      setLoadingVideo(false);
    }
  }

  function handleLoadSubmit(e: FormEvent) {
    e.preventDefault();
    void handleLoadVideo();
  }

  async function sendQuestion(textToAsk?: string) {
    const cleanQuestion = (textToAsk ?? question).trim();
    if (!activeVideo || !cleanQuestion || sending) return;

    const userMessage: ChatMessage = {
      id: nextMessageId("user"),
      role: "user",
      content: cleanQuestion,
    };

    setMessages((prev) => [...prev, userMessage]);
    if (!textToAsk) {
      setQuestion("");
    }
    setSending(true);

    try {
      const res = await fetch("/api/chat", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          video_id: activeVideo.video_id,
          question: cleanQuestion,
        }),
      });

      if (!res.ok) {
        const msg = await extractErrorMessage(res, "Failed to generate answer.");
        setMessages((prev) => [
          ...prev,
          {
            id: nextMessageId("err"),
            role: "error",
            content: msg,
          },
        ]);
        return;
      }

      const data = (await res.json()) as { answer: string };
      setMessages((prev) => [
        ...prev,
        {
          id: nextMessageId("assistant"),
          role: "assistant",
          content: data.answer,
        },
      ]);
    } catch {
      setMessages((prev) => [
        ...prev,
        {
          id: nextMessageId("err"),
          role: "error",
          content: "Network error while contacting /api/chat.",
        },
      ]);
    } finally {
      setSending(false);
    }
  }

  function handleChatSubmit(e: FormEvent) {
    e.preventDefault();
    void sendQuestion();
  }

  function handleKeyDown(e: KeyboardEvent<HTMLTextAreaElement>) {
    if (e.key === "Enter" && !e.shiftKey) {
      e.preventDefault();
      void sendQuestion();
    }
  }

  async function handleCopy(id: string, text: string) {
    try {
      await navigator.clipboard.writeText(text);
      setCopiedId(id);
      setTimeout(() => setCopiedId((curr) => (curr === id ? null : curr)), 1500);
    } catch {
      // Clipboard API may be unavailable in non-HTTPS contexts
    }
  }

  return (
    <div className="min-h-screen flex flex-col bg-zinc-950 text-zinc-100">
      {/* Header & URL Loader */}
      <header className="sticky top-0 z-20 border-b border-zinc-800/80 bg-zinc-950/90 backdrop-blur-md">
        <div className="mx-auto max-w-4xl px-4 py-4 sm:px-6">
          <div className="flex flex-col gap-3">
            <div className="flex items-center justify-between gap-3">
              <div className="flex items-center gap-2.5">
                <span className="flex h-8 w-8 items-center justify-center rounded-lg bg-red-600/90 text-white shadow-sm">
                  <svg
                    viewBox="0 0 24 24"
                    fill="currentColor"
                    className="h-4 w-4"
                    aria-hidden="true"
                  >
                    <path d="M8 5v14l11-7z" />
                  </svg>
                </span>
                <div>
                  <h1 className="text-base font-semibold tracking-tight text-zinc-50 sm:text-lg">
                    YouTube RAG Chatbot
                  </h1>
                  <p className="text-xs text-zinc-400">
                    Transcript-grounded Q&amp;A via LangChain, FAISS &amp; Gemini
                  </p>
                </div>
              </div>

              {activeVideo && (
                <button
                  type="button"
                  onClick={() => {
                    setActiveVideo(null);
                    setMessages([]);
                    setLoadError(null);
                  }}
                  className="rounded-lg border border-zinc-800 bg-zinc-900 px-3 py-1.5 text-xs font-medium text-zinc-300 transition hover:border-zinc-700 hover:bg-zinc-800 hover:text-white"
                >
                  New Video
                </button>
              )}
            </div>

            <form onSubmit={handleLoadSubmit} className="flex flex-col gap-2 sm:flex-row">
              <input
                type="text"
                value={urlInput}
                onChange={(e) => setUrlInput(e.target.value)}
                placeholder="Paste a YouTube URL (e.g. https://www.youtube.com/watch?v=wjZofJX0v4M)"
                aria-label="YouTube URL"
                className="flex-1 rounded-xl border border-zinc-800 bg-zinc-900/90 px-4 py-2.5 text-sm text-zinc-100 placeholder:text-zinc-500 focus:border-red-500/70 focus:outline-none focus:ring-2 focus:ring-red-500/20"
              />
              <button
                type="submit"
                disabled={loadingVideo || !urlInput.trim()}
                className="inline-flex items-center justify-center gap-2 rounded-xl bg-red-600 px-5 py-2.5 text-sm font-medium text-white shadow-sm transition hover:bg-red-500 disabled:cursor-not-allowed disabled:opacity-50"
              >
                {loadingVideo ? (
                  <>
                    <span className="h-4 w-4 animate-spin rounded-full border-2 border-white/30 border-t-white" />
                    <span>Indexing...</span>
                  </>
                ) : (
                  <span>Load Video</span>
                )}
              </button>
            </form>

            {loadError && (
              <div
                role="alert"
                className="rounded-xl border border-red-500/30 bg-red-950/40 px-4 py-2.5 text-sm text-red-200"
              >
                {loadError}
              </div>
            )}
          </div>
        </div>
      </header>

      {/* Main Content */}
      <main className="mx-auto flex w-full max-w-4xl flex-1 flex-col px-4 py-5 sm:px-6">
        {/* Loaded Video Banner */}
        {activeVideo && (
          <div className="mb-5 flex flex-col gap-3 rounded-2xl border border-zinc-800 bg-zinc-900/70 p-3.5 sm:flex-row sm:items-center sm:justify-between">
            <div className="flex items-center gap-3.5">
              <a
                href={activeVideo.url}
                target="_blank"
                rel="noopener noreferrer"
                className="shrink-0 overflow-hidden rounded-lg border border-zinc-800"
              >
                {/* eslint-disable-next-line @next/next/no-img-element */}
                <img
                  src={`https://i.ytimg.com/vi/${activeVideo.video_id}/hqdefault.jpg`}
                  alt={`Thumbnail for ${activeVideo.video_id}`}
                  className="h-14 w-24 object-cover"
                />
              </a>
              <div className="min-w-0">
                <div className="flex flex-wrap items-center gap-2">
                  <span className="inline-flex items-center gap-1.5 rounded-full bg-emerald-500/10 px-2.5 py-0.5 text-xs font-medium text-emerald-400 border border-emerald-500/20">
                    <span className="h-1.5 w-1.5 rounded-full bg-emerald-400" />
                    Ready
                  </span>
                  <code className="font-mono text-xs text-zinc-300">
                    {activeVideo.video_id}
                  </code>
                  {activeVideo.cached && (
                    <span className="rounded-full bg-zinc-800 px-2 py-0.5 text-[11px] text-zinc-400">
                      Cached
                    </span>
                  )}
                </div>
                <p className="mt-1 text-xs text-zinc-400">
                  {activeVideo.chunk_count} FAISS chunks &middot;{" "}
                  {activeVideo.transcript_length.toLocaleString()} transcript chars
                </p>
              </div>
            </div>
            <a
              href={activeVideo.url}
              target="_blank"
              rel="noopener noreferrer"
              className="self-start rounded-lg border border-zinc-800 bg-zinc-950 px-3 py-1.5 text-xs font-medium text-zinc-300 transition hover:border-zinc-700 hover:text-white sm:self-center"
            >
              Watch on YouTube &rarr;
            </a>
          </div>
        )}

        {/* Chat Area */}
        <div className="flex flex-1 flex-col">
          {!activeVideo ? (
            <div className="flex flex-1 flex-col items-center justify-center py-12 text-center">
              <div className="max-w-lg rounded-2xl border border-zinc-800/80 bg-zinc-900/40 p-6 sm:p-8">
                <h2 className="text-lg font-semibold text-zinc-100">
                  Chat with any YouTube transcript
                </h2>
                <p className="mt-2 text-sm leading-relaxed text-zinc-400">
                  Paste a YouTube link above to fetch captions, split and embed the
                  transcript into FAISS, and ask grounded questions answered strictly
                  from the video context.
                </p>
                <div className="mt-5 flex flex-col items-center gap-2">
                  <button
                    type="button"
                    disabled={loadingVideo}
                    onClick={() => void handleLoadVideo(SAMPLE_VIDEO_URL)}
                    className="rounded-xl border border-zinc-700 bg-zinc-800/80 px-4 py-2 text-xs font-medium text-zinc-200 transition hover:border-zinc-600 hover:bg-zinc-800 disabled:opacity-50"
                  >
                    Try example video (Transformers &amp; GPT: wjZofJX0v4M)
                  </button>
                </div>
              </div>
            </div>
          ) : messages.length === 0 ? (
            <div className="flex flex-1 flex-col items-center justify-center py-10 text-center">
              <p className="text-sm font-medium text-zinc-300">
                Transcript indexed. Ask anything about this video:
              </p>
              <div className="mt-4 flex flex-wrap justify-center gap-2">
                {STARTER_PROMPTS.map((promptText) => (
                  <button
                    key={promptText}
                    type="button"
                    disabled={sending}
                    onClick={() => void sendQuestion(promptText)}
                    className="rounded-xl border border-zinc-800 bg-zinc-900/80 px-3.5 py-2 text-xs text-zinc-300 transition hover:border-zinc-700 hover:bg-zinc-800 hover:text-white disabled:opacity-50"
                  >
                    {promptText}
                  </button>
                ))}
              </div>
            </div>
          ) : (
            <div className="flex flex-1 flex-col gap-4 pb-4">
              {messages.map((msg) => (
                <div
                  key={msg.id}
                  className={`flex ${
                    msg.role === "user" ? "justify-end" : "justify-start"
                  }`}
                >
                  {msg.role === "user" ? (
                    <div className="max-w-[85%] rounded-2xl rounded-br-sm bg-red-600 px-4 py-2.5 text-sm leading-relaxed text-white shadow-sm sm:max-w-[75%]">
                      <p className="whitespace-pre-wrap">{msg.content}</p>
                    </div>
                  ) : msg.role === "error" ? (
                    <div className="max-w-[85%] rounded-2xl border border-red-500/30 bg-red-950/40 px-4 py-2.5 text-sm text-red-200 sm:max-w-[80%]">
                      {msg.content}
                    </div>
                  ) : (
                    <div className="group relative max-w-[90%] rounded-2xl rounded-bl-sm border border-zinc-800 bg-zinc-900 px-4 py-3 text-sm leading-relaxed text-zinc-100 shadow-sm sm:max-w-[80%]">
                      <p className="whitespace-pre-wrap">{msg.content}</p>
                      <div className="mt-2 flex justify-end">
                        <button
                          type="button"
                          onClick={() => void handleCopy(msg.id, msg.content)}
                          className="rounded-md px-2 py-0.5 text-[11px] text-zinc-400 transition hover:bg-zinc-800 hover:text-zinc-200"
                        >
                          {copiedId === msg.id ? "Copied" : "Copy"}
                        </button>
                      </div>
                    </div>
                  )}
                </div>
              ))}

              {sending && (
                <div className="flex justify-start">
                  <div className="rounded-2xl rounded-bl-sm border border-zinc-800 bg-zinc-900 px-4 py-3 text-sm text-zinc-400">
                    <span className="inline-flex items-center gap-2">
                      <span className="h-2 w-2 animate-pulse rounded-full bg-red-500" />
                      Searching transcript &amp; generating answer...
                    </span>
                  </div>
                </div>
              )}

              <div ref={messagesEndRef} />
            </div>
          )}
        </div>
      </main>

      {/* Chat Composer */}
      <footer className="sticky bottom-0 border-t border-zinc-800/80 bg-zinc-950/90 backdrop-blur-md">
        <div className="mx-auto max-w-4xl px-4 py-3 sm:px-6">
          <form onSubmit={handleChatSubmit} className="flex items-end gap-2.5">
            <textarea
              rows={1}
              value={question}
              onChange={(e) => setQuestion(e.target.value)}
              onKeyDown={handleKeyDown}
              disabled={!activeVideo || sending}
              placeholder={
                activeVideo
                  ? "Ask a question about this video... (Enter to send, Shift+Enter for newline)"
                  : "Load a YouTube video above to start chatting"
              }
              aria-label="Ask a question"
              className="max-h-36 min-h-[44px] flex-1 resize-y rounded-xl border border-zinc-800 bg-zinc-900 px-4 py-2.5 text-sm text-zinc-100 placeholder:text-zinc-500 focus:border-red-500/70 focus:outline-none focus:ring-2 focus:ring-red-500/20 disabled:cursor-not-allowed disabled:opacity-50"
            />
            <button
              type="submit"
              disabled={!activeVideo || sending || !question.trim()}
              className="h-[44px] shrink-0 rounded-xl bg-zinc-100 px-5 text-sm font-medium text-zinc-950 transition hover:bg-white disabled:cursor-not-allowed disabled:opacity-40"
            >
              Send
            </button>
          </form>
        </div>
      </footer>
    </div>
  );
}
