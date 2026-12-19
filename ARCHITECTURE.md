# YouTube RAG Chatbot — Architecture & Technical Walkthrough

This document explains **what** the YouTube RAG Chatbot does, the **tech stack** behind it, **how** every stage of the pipeline works under the hood, and how the original prototype notebook ([`youtube_chatbot_using_RAG.ipynb`](youtube_chatbot_using_RAG.ipynb)) relates to the full-stack web application in `backend/` and `frontend/`.

> **Note on `youtube_chatbot_using_RAG.ipynb`:** This notebook is **not** required at runtime. Neither the backend nor the frontend imports, reads, or executes it—it is only referenced as documentation in [`backend/rag.py`](backend/rag.py) and [`README.md`](README.md).

---

## 1. What the Application Does

The YouTube RAG Chatbot lets a user paste any valid YouTube video URL (or raw 11-character video ID), automatically fetches the video's captions/transcript, indexes it for semantic search using vector embeddings and FAISS, and provides a web chat interface where questions are answered **strictly from the video's transcript** using Google Gemini.

If the transcript doesn't contain enough information to answer a question, the prompt instructs the model to reply `"I don't know!!"`.

---

## 2. Tech Stack

### Backend (`backend/`)
- **Runtime & Server**: Python 3.12+, **FastAPI** (`>=0.115.0`), **Uvicorn** (`uvicorn[standard]>=0.32.0`)
- **Validation & Config**: **Pydantic** (`>=2.9.0`), **python-dotenv** (`>=1.0.1`)
- **YouTube Transcript Ingestion**: **youtube-transcript-api** (`>=1.2.0`)
- **RAG & Orchestration**:
  - **langchain-core** (`>=1.0.0`) — `PromptTemplate`, `StrOutputParser`, `RunnableParallel`, `RunnableLambda`, `RunnablePassthrough`
  - **langchain-text-splitters** (`>=1.0.0`) — `RecursiveCharacterTextSplitter`
  - **langchain-community** (`>=0.4.0`) — FAISS vector store wrapper
  - **langchain-google-genai** (`>=4.0.0`) — Gemini embeddings & chat LLM integrations
- **AI Models**:
  - Embeddings: `models/gemini-embedding-001` (`GoogleGenerativeAIEmbeddings`)
  - Chat LLM: `gemini-3.5-flash-lite` (`ChatGoogleGenerativeAI`, `temperature=0.7`)
- **Vector Store**: **FAISS** CPU (`faiss-cpu>=1.9.0`, in-memory)
- **Concurrency & Testing**: Python `threading.Lock`, FastAPI `run_in_threadpool`, `fastapi.testclient.TestClient`, `unittest.mock.patch`

### Frontend (`frontend/`)
- **Framework**: **Next.js** `16.5.1` (App Router, Turbopack, `cacheComponents`, `partialPrefetching`, `/api/:path*` rewrite proxy)
- **UI Library**: **React** `19.3.1` & **React DOM** `19.3.1`
- **Language**: **TypeScript** `^5` (`strict: true`)
- **Styling & Fonts**: **Tailwind CSS** `4.3.3` with **@tailwindcss/turbopack** `4.3.3`, Google Fonts via `next/font/google` (`Geist` & `Geist_Mono`)
- **Browser APIs**: Native `fetch`, `navigator.clipboard`, inline SVG, YouTube thumbnail CDN (`i.ytimg.com`)
- **Linting & Types**: **ESLint** `^10`, **eslint-config-next** `16.5.1`, `@types/node` `^20`, `@types/react` `^19`, `@types/react-dom` `^19`

---

## 3. End-to-End Architecture

```mermaid
flowchart LR
    U["User (Browser)"] --> FE["Next.js Frontend\nYouTubeChatApp.tsx\n(localhost:3000)"]
    FE -->|"POST /api/load\nPOST /api/chat"| PX["Next.js Rewrite Proxy\nnext.config.ts"]
    PX -->|"http://127.0.0.1:8000/api/*"| BE["FastAPI Backend\nmain.py"]
    BE -->|"run_in_threadpool()"| SVC["YouTubeRAGService\nrag.py"]
    SVC -->|"1. Fetch captions"| YT["youtube-transcript-api"]
    SVC -->|"2. Split into chunks"| SP["RecursiveCharacterTextSplitter\n(1000 chars, 200 overlap)"]
    SVC -->|"3. Embed chunks"| EMB["Gemini Embeddings\nmodels/gemini-embedding-001"]
    EMB --> VS["FAISS In-Memory Vector Store"]
    VS -->|"4. Similarity search (k=3)"| RET["LangChain Retriever"]
    RET -->|"5. PromptTemplate"| LLM["ChatGoogleGenerativeAI\ngemini-3.5-flash-lite"]
    LLM -->|"6. StrOutputParser"| BE
```

---

## 4. How Each Phase Works (Step-by-Step)

### Phase A: Video Loading & URL Parsing (`POST /api/load`)

When the user pastes a URL or clicks **Try example video** (`wjZofJX0v4M`):

1. **Frontend request**: [`frontend/app/components/YouTubeChatApp.tsx`](frontend/app/components/YouTubeChatApp.tsx) sends `POST /api/load` with JSON body `{ "url": "<user-input>" }`.
2. **Next.js proxy**: [`frontend/next.config.ts`](frontend/next.config.ts) rewrites `/api/:path*` to `BACKEND_URL` (default `http://127.0.0.1:8000`), avoiding cross-origin friction in the browser.
3. **Async offloading**: [`backend/main.py`](backend/main.py) calls `rag_service.load_video` inside FastAPI's `run_in_threadpool(...)` because fetching transcripts, computing embeddings, and building a FAISS index are synchronous/blocking operations.
4. **URL validation (`extract_video_id`)**: [`backend/rag.py`](backend/rag.py) validates and extracts the 11-character YouTube video ID (`^[A-Za-z0-9_-]{11}$`). It accepts:
   - Raw 11-char ID (`wjZofJX0v4M`)
   - Standard watch URL (`youtube.com/watch?v=...`, with or without `https://`, `www.`, or `m.`)
   - Short URL (`youtu.be/<id>`)
   - Embedded, Shorts, Live, and `/v/` URLs (`youtube.com/embed/...`, `/shorts/...`, `/live/...`, `/v/...`)
   - `youtube-nocookie.com` domains
   - Invalid URLs raise `InvalidYouTubeURLError` → HTTP `400`.
5. **In-memory cache check**: `YouTubeRAGService` checks its dictionary `self._videos` under a `threading.Lock`. If the video ID is already indexed, it returns the cached `LoadedVideo` immediately with `cached: true` (skipping transcript fetching and re-embedding).

---

### Phase B: Indexing Pipeline (Executed on Cache Miss)

This mirrors the **Indexing** section of [`youtube_chatbot_using_RAG.ipynb`](youtube_chatbot_using_RAG.ipynb), wrapped in production error handling in [`backend/rag.py`](backend/rag.py):

1. **Document Ingestion (`fetch_transcript_text`)**:
   - Uses `YouTubeTranscriptApi().fetch(video_id, languages=["en", "en-IN", "hi"])` to download captions, preferring English, Indian English, or Hindi.
   - Flattens snippet objects into one space-separated string: `" ".join(chunk.text for chunk in fetched_transcript)`.
   - Handles specific failures and converts them to `TranscriptFetchError` → HTTP `422`:
     - `TranscriptsDisabled` (captions disabled)
     - `NoTranscriptFound` (no `en`, `en-IN`, or `hi` track)
     - `VideoUnavailable`
     - `CouldNotRetrieveTranscript`
     - Empty transcript string
2. **Text Splitting**:
   - Uses `RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)`.
   - Splits the flat transcript into LangChain `Document` chunks of up to 1,000 characters with a 200-character sliding overlap so sentences and concepts crossing chunk boundaries retain context.
3. **Embedding Generation**:
   - Verifies `GOOGLE_API_KEY` is present (checks environment variables, then falls back to `backend/.env` and root `.env`).
   - Uses `GoogleGenerativeAIEmbeddings(model="models/gemini-embedding-001")` to convert each text chunk into a dense numeric vector representing its semantic meaning.
4. **Vector Store Storage**:
   - Calls `FAISS.from_documents(chunks, embeddings)` to build an in-memory CPU FAISS similarity index mapping vectors back to their source chunks.
5. **Chain Assembly & Caching**:
   - Builds the LangChain LCEL query pipeline (see Phase C), wraps it in a frozen `LoadedVideo` dataclass (`video_id`, `url`, `chunk_count`, `transcript_length`, `chain`), and stores it in `self._videos[video_id]` under a thread lock.
   - Returns JSON `{ video_id, url, chunk_count, transcript_length, cached }` to the frontend.

---

### Phase C: Retrieval, Augmentation & Generation (`POST /api/chat`)

When the user submits a question (or clicks a starter prompt):

1. **Frontend request**: Sends `POST /api/chat` with `{ "video_id": "<id>", "question": "<text>" }`.
2. **Validation & lookup**: [`backend/main.py`](backend/main.py) extracts/validates `video_id`, checks that the question is non-empty, confirms `GOOGLE_API_KEY`, and looks up `self._videos[video_id]`. If missing, returns HTTP `404`.
3. **LangChain LCEL Pipeline** ([`backend/rag.py`](backend/rag.py)):

   ```python
   main_chain = parallel_chain | PROMPT | llm | parser
   ```

   Data flows through four stages:

   | Stage | Component | What It Does |
   | :--- | :--- | :--- |
   | **1. Parallel prep** | `RunnableParallel` | Runs two branches on the incoming question string simultaneously: `context` retrieves relevant chunks, and `question` passes the raw question through via `RunnablePassthrough()`. |
   | **2. Retrieval** | `vector_store.as_retriever(search_type="similarity", search_kwargs={"k": 3})` + `RunnableLambda(format_doc)` | Embeds the user's question, finds the top **3** most semantically similar transcript chunks in FAISS, and joins their `page_content` with `\n\n`. |
   | **3. Augmentation** | `PromptTemplate` | Injects `{context}` and `{question}` into a strict grounding prompt: *"You are a helpful assistant. Answer only from transcript context. if context is insufficient just say I don't know!!"* |
   | **4. Generation & Parsing** | `ChatGoogleGenerativeAI(model="gemini-3.5-flash-lite", temperature=0.7)` → `StrOutputParser()` | Sends the augmented prompt to Gemini, receives the response message, and extracts the plain text string. |

4. **Response**: Returns `{ "video_id": "...", "question": "...", "answer": "..." }`.

---

## 5. Backend API Reference ([`backend/main.py`](backend/main.py))

| Method & Path | Request Body | Success Response (`200`) | Key Error Codes |
| :--- | :--- | :--- | :--- |
| `GET /api/health` | — | `{ "status": "ok" }` | — |
| `POST /api/load` | `{ "url": string }` | `{ "video_id", "url", "chunk_count", "transcript_length", "cached" }` | `400` invalid URL, `422` transcript fetch error, `500` missing API key / internal error |
| `POST /api/chat` | `{ "video_id": string, "question": string }` | `{ "video_id", "question", "answer" }` | `400` invalid ID or empty question, `404` video not loaded, `500` missing API key / LLM error |

CORS is configured for `http://localhost:3000` and `http://127.0.0.1:3000` with credentials, all methods, and all headers allowed.

---

## 6. Frontend UI & State Flow

The UI is a single-page Next.js App Router client component ([`frontend/app/components/YouTubeChatApp.tsx`](frontend/app/components/YouTubeChatApp.tsx)):

- **Root Layout & Metadata** ([`frontend/app/layout.tsx`](frontend/app/layout.tsx)): Loads `Geist` and `Geist_Mono` fonts via `next/font/google`, applies dark-mode base styling (`bg-zinc-950 text-zinc-100`).
- **Entry Page** ([`frontend/app/page.tsx`](frontend/app/page.tsx)): Renders `<YouTubeChatApp />`.
- **Sticky Header & Loader**: Contains the app title, **New Video** reset button (when a video is active), URL input form, loading spinner (`Indexing...`), and inline error alerts.
- **Loaded Video Banner**: Displays the video thumbnail (fetched directly from `https://i.ytimg.com/vi/{video_id}/hqdefault.jpg`), `Ready` status badge, video ID, `Cached` badge (when served from memory), chunk count, character count, and a link to watch on YouTube.
- **Empty / Onboarding States**:
  - Before loading a video: Explains the app and offers a one-click button for the sample 3Blue1Brown video (`wjZofJX0v4M`).
  - After loading a video (before first message): Offers 3 clickable starter prompts (*summarize*, *main topics*, *key concepts*).
- **Chat Thread**: Renders right-aligned user bubbles, left-aligned assistant bubbles with a **Copy** button (`navigator.clipboard.writeText`), and inline error bubbles. Plain text formatting is preserved via `whitespace-pre-wrap`. Auto-scrolls to the newest message or loading indicator (`messagesEndRef`).
- **Sticky Composer**: Resizable textarea (`Enter` sends, `Shift+Enter` inserts a newline) disabled until a video is loaded or while a response is in flight.

---

## 7. Notebook vs. Web App Comparison

| Aspect | Notebook (`youtube_chatbot_using_RAG.ipynb`) | Web App (`backend/` + `frontend/`) |
| :--- | :--- | :--- |
| **Video input** | Hardcoded `video_id = "wjZofJX0v4M"` | Dynamic parsing of URLs & raw 11-char IDs |
| **Error handling** | Only catches `TranscriptsDisabled` | Handles `NoTranscriptFound`, `VideoUnavailable`, `CouldNotRetrieveTranscript`, empty transcript, missing API key, invalid URL, and unloaded video IDs |
| **Caching & concurrency** | Single Python variable in notebook kernel | Thread-safe in-memory dict (`threading.Lock`) + `run_in_threadpool` |
| **Chunking / Models / Prompt** | `1000/200`, `models/gemini-embedding-001`, `k=3`, `gemini-3.5-flash-lite` (`temp=0.7`), exact same prompt | **Identical** |
| **Testing** | Manual cell execution | Automated unit & endpoint tests with mocks in [`backend/test_api.py`](backend/test_api.py) |

---

## 8. Current Design Constraints & Characteristics

- **Volatile in-memory storage**: Indexed FAISS stores live only in backend RAM. Restarting `uvicorn` clears all loaded videos.
- **Stateless Q&A (no chat memory)**: Each `POST /api/chat` call retrieves chunks and answers only the current `question` without sending prior conversation turns to Gemini.
- **Language priority**: Transcript retrieval checks only `["en", "en-IN", "hi"]`. Videos with captions only in other languages return HTTP `422`.
- **Plain-text answers without citations**: Assistant responses are rendered with `whitespace-pre-wrap` (not Markdown), and retrieved transcript chunks/timestamps are not returned alongside the answer.
- **Environment key requirement**: Both indexing (embeddings) and chatting (LLM generation) require a valid `GOOGLE_API_KEY`.

