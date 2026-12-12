from __future__ import annotations

from pathlib import Path

from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from fastapi.concurrency import run_in_threadpool
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from rag import (
    InvalidYouTubeURLError,
    MissingAPIKeyError,
    TranscriptFetchError,
    VideoNotLoadedError,
    YouTubeRAGService,
    extract_video_id,
)

# Load .env from backend/.env first, then workspace root .env as fallback.
BACKEND_DIR = Path(__file__).resolve().parent
ROOT_DIR = BACKEND_DIR.parent
load_dotenv(BACKEND_DIR / ".env")
load_dotenv(ROOT_DIR / ".env")

app = FastAPI(title="YouTube RAG Chatbot API", version="1.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:3000", "http://127.0.0.1:3000"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

rag_service = YouTubeRAGService()


class LoadVideoRequest(BaseModel):
    url: str = Field(..., min_length=1, description="YouTube video URL or 11-char video ID")


class LoadVideoResponse(BaseModel):
    video_id: str
    url: str
    chunk_count: int
    transcript_length: int
    cached: bool


class ChatRequest(BaseModel):
    video_id: str = Field(..., min_length=1, description="Loaded YouTube video ID")
    question: str = Field(..., min_length=1, description="User question about the video")


class ChatResponse(BaseModel):
    video_id: str
    question: str
    answer: str


@app.get("/api/health")
async def health() -> dict[str, str]:
    return {"status": "ok"}


@app.post("/api/load", response_model=LoadVideoResponse)
async def load_video(payload: LoadVideoRequest) -> LoadVideoResponse:
    try:
        loaded, cached = await run_in_threadpool(rag_service.load_video, payload.url)
    except InvalidYouTubeURLError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except TranscriptFetchError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except MissingAPIKeyError as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(
            status_code=500, detail=f"Failed to load video transcript: {exc}"
        ) from exc

    return LoadVideoResponse(
        video_id=loaded.video_id,
        url=loaded.url,
        chunk_count=loaded.chunk_count,
        transcript_length=loaded.transcript_length,
        cached=cached,
    )


@app.post("/api/chat", response_model=ChatResponse)
async def chat(payload: ChatRequest) -> ChatResponse:
    try:
        video_id = extract_video_id(payload.video_id)
        answer = await run_in_threadpool(
            rag_service.ask, video_id, payload.question
        )
    except InvalidYouTubeURLError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except VideoNotLoadedError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except MissingAPIKeyError as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(
            status_code=500, detail=f"Failed to generate answer: {exc}"
        ) from exc

    return ChatResponse(
        video_id=video_id,
        question=payload.question.strip(),
        answer=answer,
    )
