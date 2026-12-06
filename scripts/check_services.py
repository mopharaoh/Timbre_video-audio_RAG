# /// script
# requires-python = ">=3.10"
# dependencies = [
#   "cohere>=5.13",
#   "google-genai>=1.0",
#   "python-dotenv>=1.0",
#   "qdrant-client>=1.12",
# ]
# ///
"""Verify the external services and local Qdrant storage used by Timbre.

Usage:
    uv run scripts/check_services.py

Never prints secrets: only a short fingerprint is shown.
"""

from __future__ import annotations

import os
import sys
import tempfile
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[1]
load_dotenv(ROOT / ".env")

COHERE_API_KEY = os.getenv("COHERE_API_KEY", "").strip()
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "").strip()
EMBED_MODEL = os.getenv("COHERE_EMBED_MODEL", "embed-v4.0").strip()
EMBED_FALLBACK = os.getenv("COHERE_EMBED_FALLBACK", "embed-multilingual-v3.0").strip()
EMBED_DIM = int(os.getenv("COHERE_EMBED_DIM", "1024"))
RERANK_MODEL = os.getenv("COHERE_RERANK_MODEL", "rerank-v3.5").strip()
GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-2.5-flash").strip()


def fingerprint(value: str) -> str:
    if not value:
        return "missing"
    if len(value) <= 8:
        return "set (short)"
    return f"set …{value[-4:]}"


def ok(label: str, detail: str = "") -> None:
    print(f"  [ok]   {label}{f' — {detail}' if detail else ''}")


def fail(label: str, exc: BaseException) -> None:
    print(f"  [fail] {label} — {type(exc).__name__}: {exc}")


def check_cohere() -> bool:
    print("\nCohere")
    print(f"  key: {fingerprint(COHERE_API_KEY)}")
    if not COHERE_API_KEY:
        print("  [fail] COHERE_API_KEY is missing from .env")
        return False

    import cohere

    client = cohere.ClientV2(api_key=COHERE_API_KEY, max_retries=2)
    passed = True

    vector = None
    for model in dict.fromkeys([EMBED_MODEL, EMBED_FALLBACK]):
        try:
            response = client.embed(
                model=model,
                input_type="search_document",
                texts=["Hello world", "مرحبا بالعالم، إزيك؟"],
                embedding_types=["float"],
                output_dimension=EMBED_DIM,
            )
            vector = response.embeddings.float[0]
            ok("embeddings", f"{model}, {len(vector)} dimensions")
            if model != EMBED_MODEL:
                print(f"         note: {EMBED_MODEL} failed, use {model} as fallback")
            break
        except Exception as exc:  # noqa: BLE001
            fail(f"embeddings ({model})", exc)
            passed = False
    if vector is None:
        return False

    try:
        response = client.rerank(
            model=RERANK_MODEL,
            query="What did they say about the budget?",
            documents=[
                "The budget was approved after a long discussion.",
                "The weather is nice today.",
                "We need to review the timeline next week.",
            ],
            top_n=2,
        )
        best = response.results[0]
        ok("rerank", f"{RERANK_MODEL}, top index {best.index}, score {best.relevance_score:.3f}")
    except Exception as exc:  # noqa: BLE001
        fail(f"rerank ({RERANK_MODEL})", exc)
        passed = False

    return passed


def check_gemini() -> bool:
    print("\nGemini")
    print(f"  key: {fingerprint(GEMINI_API_KEY)}")
    if not GEMINI_API_KEY:
        print("  [fail] GEMINI_API_KEY is missing from .env")
        return False

    from google import genai

    try:
        client = genai.Client(api_key=GEMINI_API_KEY)
        response = client.models.generate_content(
            model=GEMINI_MODEL,
            contents="Reply with exactly one word: ready",
        )
        text = (response.text or "").strip()
        ok("generation", f"{GEMINI_MODEL} → {text[:40]!r}")
        return True
    except Exception as exc:  # noqa: BLE001
        fail(f"generation ({GEMINI_MODEL})", exc)
        return False


def check_qdrant() -> bool:
    print("\nQdrant (embedded, on-disk)")
    try:
        from qdrant_client import QdrantClient, models

        with tempfile.TemporaryDirectory(prefix="timbre-qdrant-") as tmp:
            client = QdrantClient(path=tmp)
            client.create_collection(
                collection_name="smoke",
                vectors_config=models.VectorParams(size=4, distance=models.Distance.COSINE),
            )
            client.upsert(
                collection_name="smoke",
                points=[models.PointStruct(id=1, vector=[0.1, 0.2, 0.3, 0.4], payload={"text": "hi"})],
            )
            result = client.query_points(collection_name="smoke", query=[0.1, 0.2, 0.3, 0.4], limit=1)
            assert result.points and result.points[0].payload["text"] == "hi"
            client.close()
        ok("local storage", "create, upsert, query, persist")
        return True
    except Exception as exc:  # noqa: BLE001
        fail("local storage", exc)
        return False


def main() -> int:
    print("Timbre service check")
    results = {
        "cohere": check_cohere(),
        "gemini": check_gemini(),
        "qdrant": check_qdrant(),
    }
    print("\nSummary")
    for name, passed in results.items():
        print(f"  {'PASS' if passed else 'FAIL'}  {name}")
    return 0 if all(results.values()) else 1


if __name__ == "__main__":
    sys.exit(main())
