# YouTube RAG Chatbot

Full-stack web application built from `youtube_chatbot_using_RAG.ipynb` that lets you load a YouTube video's transcript into a FAISS vector store and ask transcript-grounded questions via LangChain and Google Gemini.

## Architecture

- **`/backend` (FastAPI + LangChain RAG)**
  - Reuses the exact RAG pipeline from `youtube_chatbot_using_RAG.ipynb`:
    - `YouTubeTranscriptApi().fetch(video_id, languages=["en", "en-IN", "hi"])`
    - `RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)`
    - `GoogleGenerativeAIEmbeddings(model="models/gemini-embedding-001")` + `FAISS`
    - `retriever` (`k=3`) + `PromptTemplate` + `ChatGoogleGenerativeAI(model="gemini-3.5-flash-lite", temperature=0.7)` + `StrOutputParser`
  - Endpoints:
    - `POST /api/load` — accepts `{ "url": "<youtube-url>" }`, extracts the `video_id`, indexes the transcript in memory, and returns `{ video_id, url, chunk_count, transcript_length, cached }`.
    - `POST /api/chat` — accepts `{ "video_id": "<id>", "question": "<question>" }` and returns `{ video_id, question, answer }`.
    - `GET /api/health` — returns `{ "status": "ok" }`.
- **`/frontend` (Next.js App Router, TypeScript, Tailwind CSS)**
  - Interactive chat UI for loading YouTube URLs and asking questions.
  - Proxies `/api/*` requests to the FastAPI backend via `rewrites()` in `frontend/next.config.ts` (defaults to `http://127.0.0.1:8000`, configurable via `BACKEND_URL` at build/dev startup).

## Prerequisites

- **Python** 3.12+
- **Node.js** 18+ and **npm**
- A **Google Gemini API key** (`GOOGLE_API_KEY`)

## 1. Configure Environment Variables

Create a `.env` file in `backend/` (or at the project root) containing your `GOOGLE_API_KEY`:

```bash
cp backend/.env.example backend/.env
```

Edit `backend/.env`:

```env
GOOGLE_API_KEY=your_actual_google_api_key
```

## 2. Run the Backend (FastAPI)

From `/home/abhishek/yt-chatbot/backend`:

```bash
cd backend
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
uvicorn main:app --reload --port 8000
```

> If you already created `.venv` during setup, simply run:
> ```bash
> cd backend
> .venv/bin/uvicorn main:app --reload --port 8000
> ```

The API will be available at `http://localhost:8000`.

## 3. Run the Frontend (Next.js)

In a second terminal, from `/home/abhishek/yt-chatbot/frontend`:

```bash
cd frontend
npm install
npm run dev
```

Open [http://localhost:3000](http://localhost:3000) in your browser.

If your backend runs on a different host/port, set `BACKEND_URL` when starting Next.js:

```bash
BACKEND_URL=http://127.0.0.1:8000 npm run dev
```

## Running Tests & Checks

Backend unit and API tests (uses mocked transcript/LLM calls):

```bash
cd backend
.venv/bin/python test_api.py
```

Frontend lint and production build:

```bash
cd frontend
npm run lint && npm run build
```

