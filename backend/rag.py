from __future__ import annotations

import os
import re
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlparse

from dotenv import load_dotenv

from langchain_community.vectorstores import FAISS
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import PromptTemplate
from langchain_core.runnables import (
    Runnable,
    RunnableLambda,
    RunnableParallel,
    RunnablePassthrough,
)
from langchain_google_genai import ChatGoogleGenerativeAI, GoogleGenerativeAIEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from youtube_transcript_api import YouTubeTranscriptApi
from youtube_transcript_api._errors import (
    CouldNotRetrieveTranscript,
    NoTranscriptFound,
    TranscriptsDisabled,
    VideoUnavailable,
)

VIDEO_ID_PATTERN = re.compile(r"^[A-Za-z0-9_-]{11}$")

PROMPT = PromptTemplate(
    template="""
    You are a helpful assistant.
    Answer only from transcript context.
    if context is insufficient just say I don't know!!
    {context}
    Question: {question}  
""",
    input_variables=["context", "question"],
)


class InvalidYouTubeURLError(ValueError):
    """Raised when a YouTube URL or video ID cannot be parsed."""


class MissingAPIKeyError(RuntimeError):
    """Raised when GOOGLE_API_KEY is not configured."""


class TranscriptFetchError(RuntimeError):
    """Raised when a video transcript cannot be fetched."""


class VideoNotLoadedError(Exception):
    """Raised when chatting against a video that has not been loaded yet."""


@dataclass(frozen=True)
class LoadedVideo:
    video_id: str
    url: str
    chunk_count: int
    transcript_length: int
    chain: Runnable[str, str]


def extract_video_id(url_or_id: str) -> str:
    """Extract and validate an 11-character YouTube video ID from a URL or raw ID."""
    value = url_or_id.strip()
    if not value:
        raise InvalidYouTubeURLError("YouTube URL cannot be empty.")

    if VIDEO_ID_PATTERN.match(value):
        return value

    # Handle URLs without scheme (e.g. youtube.com/watch?v=...)
    candidate = value if "://" in value else f"https://{value}"
    parsed = urlparse(candidate)
    host = (parsed.hostname or "").lower()
    if host.startswith("www."):
        host = host[4:]
    if host.startswith("m."):
        host = host[2:]

    video_id: str | None = None

    if host == "youtu.be":
        path_parts = [part for part in parsed.path.split("/") if part]
        if path_parts:
            video_id = path_parts[0]
    elif host in {"youtube.com", "youtube-nocookie.com"}:
        if parsed.path == "/watch":
            video_id = parse_qs(parsed.query).get("v", [None])[0]
        else:
            path_parts = [part for part in parsed.path.split("/") if part]
            if len(path_parts) >= 2 and path_parts[0] in {"embed", "shorts", "live", "v"}:
                video_id = path_parts[1]

    if not video_id or not VIDEO_ID_PATTERN.match(video_id):
        raise InvalidYouTubeURLError(
            "Invalid YouTube URL. Please provide a valid youtube.com or youtu.be link."
        )

    return video_id


def format_doc(retrieved_doc: list[Any]) -> str:
    """Format retrieved document chunks into the prompt context string."""
    context_text = "\n\n".join(doc.page_content for doc in retrieved_doc)
    return context_text


BACKEND_DIR = Path(__file__).resolve().parent
ROOT_DIR = BACKEND_DIR.parent


def _require_google_api_key() -> str:
    api_key = os.getenv("GOOGLE_API_KEY", "").strip()
    if not api_key:
        load_dotenv(BACKEND_DIR / ".env", override=False)
        load_dotenv(ROOT_DIR / ".env", override=False)
        api_key = os.getenv("GOOGLE_API_KEY", "").strip()
    if not api_key:
        raise MissingAPIKeyError(
            "GOOGLE_API_KEY is not set. Add GOOGLE_API_KEY to your .env file."
        )
    return api_key


def build_rag_chain(transcript: str) -> tuple[Runnable[str, str], int]:
    """Build the exact LangChain RAG chain from youtube_chatbot_using_RAG.ipynb."""
    _require_google_api_key()

    # B) Text splitting
    splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
    chunks = splitter.create_documents([transcript])
    if not chunks:
        raise TranscriptFetchError("Transcript was empty after splitting.")

    # C & D) Embedding and store in vector store
    embeddings = GoogleGenerativeAIEmbeddings(model="models/gemini-embedding-001")
    vector_store = FAISS.from_documents(chunks, embeddings)

    # Retrieval
    retriever = vector_store.as_retriever(
        search_type="similarity", search_kwargs={"k": 3}
    )

    # Augmentation & Generation
    llm = ChatGoogleGenerativeAI(model="gemini-3.5-flash-lite", temperature=0.7)

    parallel_chain = RunnableParallel(
        {
            "context": retriever | RunnableLambda(format_doc),
            "question": RunnablePassthrough(),
        }
    )
    parser = StrOutputParser()
    main_chain = parallel_chain | PROMPT | llm | parser
    return main_chain, len(chunks)


def fetch_transcript_text(video_id: str) -> str:
    """Fetch and flatten the YouTube transcript using the notebook's ingestion logic."""
    try:
        ytt_api = YouTubeTranscriptApi()
        fetched_transcript = ytt_api.fetch(video_id, languages=["en", "en-IN", "hi"])
        transcript = " ".join(chunk.text for chunk in fetched_transcript)
    except TranscriptsDisabled as exc:
        raise TranscriptFetchError("No captions available for this video.") from exc
    except NoTranscriptFound as exc:
        raise TranscriptFetchError(
            "No transcript found in supported languages (en, en-IN, hi)."
        ) from exc
    except VideoUnavailable as exc:
        raise TranscriptFetchError("This YouTube video is unavailable.") from exc
    except CouldNotRetrieveTranscript as exc:
        raise TranscriptFetchError(f"Could not retrieve transcript: {exc}") from exc

    if not transcript.strip():
        raise TranscriptFetchError("The fetched transcript is empty.")

    return transcript


class YouTubeRAGService:
    """In-memory manager for loaded YouTube video RAG chains."""

    def __init__(self) -> None:
        self._videos: dict[str, LoadedVideo] = {}
        self._lock = threading.Lock()

    def load_video(self, url: str) -> tuple[LoadedVideo, bool]:
        video_id = extract_video_id(url)

        with self._lock:
            existing = self._videos.get(video_id)
            if existing is not None:
                return existing, True

        transcript = fetch_transcript_text(video_id)
        chain, chunk_count = build_rag_chain(transcript)
        loaded = LoadedVideo(
            video_id=video_id,
            url=f"https://www.youtube.com/watch?v={video_id}",
            chunk_count=chunk_count,
            transcript_length=len(transcript),
            chain=chain,
        )

        with self._lock:
            # Another concurrent request may have populated it first.
            existing = self._videos.get(video_id)
            if existing is not None:
                return existing, True
            self._videos[video_id] = loaded
            return loaded, False

    def ask(self, video_id: str, question: str) -> str:
        clean_video_id = extract_video_id(video_id)
        clean_question = question.strip()
        if not clean_question:
            raise ValueError("Question cannot be empty.")

        _require_google_api_key()

        with self._lock:
            loaded = self._videos.get(clean_video_id)

        if loaded is None:
            raise VideoNotLoadedError(
                f"Video '{clean_video_id}' is not loaded. Call POST /api/load first."
            )

        return loaded.chain.invoke(clean_question)

