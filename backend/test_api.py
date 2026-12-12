from __future__ import annotations

import os
from unittest.mock import patch

from fastapi.testclient import TestClient

from main import app
from rag import (
    InvalidYouTubeURLError,
    LoadedVideo,
    TranscriptFetchError,
    extract_video_id,
)

client = TestClient(app)


def test_extract_video_id_variants() -> None:
    expected = "wjZofJX0v4M"
    assert extract_video_id(expected) == expected
    assert extract_video_id(f"https://www.youtube.com/watch?v={expected}") == expected
    assert extract_video_id(f"https://youtube.com/watch?v={expected}&t=42s") == expected
    assert extract_video_id(f"https://youtu.be/{expected}?si=abc123") == expected
    assert extract_video_id(f"https://www.youtube.com/embed/{expected}") == expected
    assert extract_video_id(f"https://www.youtube.com/shorts/{expected}") == expected
    assert extract_video_id(f"https://www.youtube.com/live/{expected}") == expected
    assert extract_video_id(f"youtube.com/watch?v={expected}") == expected


def test_extract_video_id_invalid() -> None:
    for bad in ["", "   ", "https://example.com/video", "https://youtu.be/short"]:
        try:
            extract_video_id(bad)
            raise AssertionError(f"Expected InvalidYouTubeURLError for {bad!r}")
        except InvalidYouTubeURLError:
            pass


def test_health() -> None:
    resp = client.get("/api/health")
    assert resp.status_code == 200
    assert resp.json() == {"status": "ok"}


def test_load_and_chat_flow() -> None:
    class FakeChain:
        def invoke(self, question: str) -> str:
            return f"Answer for: {question}"

    fake_loaded = LoadedVideo(
        video_id="wjZofJX0v4M",
        url="https://www.youtube.com/watch?v=wjZofJX0v4M",
        chunk_count=12,
        transcript_length=9500,
        chain=FakeChain(),  # type: ignore[arg-type]
    )

    with patch.dict(os.environ, {"GOOGLE_API_KEY": "test-key"}), patch(
        "main.rag_service.load_video", return_value=(fake_loaded, False)
    ), patch("main.rag_service.ask", return_value="GPT stands for Generative Pretrained Transformer."):
        load_resp = client.post(
            "/api/load", json={"url": "https://www.youtube.com/watch?v=wjZofJX0v4M"}
        )
        assert load_resp.status_code == 200
        assert load_resp.json() == {
            "video_id": "wjZofJX0v4M",
            "url": "https://www.youtube.com/watch?v=wjZofJX0v4M",
            "chunk_count": 12,
            "transcript_length": 9500,
            "cached": False,
        }

        chat_resp = client.post(
            "/api/chat",
            json={"video_id": "wjZofJX0v4M", "question": "What does GPT stand for?"},
        )
        assert chat_resp.status_code == 200
        assert chat_resp.json() == {
            "video_id": "wjZofJX0v4M",
            "question": "What does GPT stand for?",
            "answer": "GPT stands for Generative Pretrained Transformer.",
        }


def test_load_error_statuses() -> None:
    bad_url_resp = client.post("/api/load", json={"url": "https://example.com/nope"})
    assert bad_url_resp.status_code == 400

    with patch(
        "main.rag_service.load_video",
        side_effect=TranscriptFetchError("No captions available for this video."),
    ):
        no_captions_resp = client.post(
            "/api/load", json={"url": "https://youtu.be/wjZofJX0v4M"}
        )
        assert no_captions_resp.status_code == 422
        assert "No captions" in no_captions_resp.json()["detail"]


def test_chat_not_loaded_returns_404() -> None:
    with patch.dict(os.environ, {"GOOGLE_API_KEY": "test-key"}):
        resp = client.post(
            "/api/chat",
            json={"video_id": "aaaaaaaaaaa", "question": "What is this about?"},
        )
        assert resp.status_code == 404


def run_all() -> None:
    test_extract_video_id_variants()
    test_extract_video_id_invalid()
    test_health()
    test_load_and_chat_flow()
    test_load_error_statuses()
    test_chat_not_loaded_returns_404()
    print("All backend tests passed!")


if __name__ == "__main__":
    run_all()

