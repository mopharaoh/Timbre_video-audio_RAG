from __future__ import annotations

import re
import threading
import unicodedata
from typing import Any

from rank_bm25 import BM25Okapi

_ARABIC_DIACRITICS = re.compile(r"[\u0610-\u061a\u064b-\u065f\u0670\u06d6-\u06ed]")
_ARABIC_PUNCT = re.compile(r"[\u060c\u061b\u061f\u066a-\u066d\u06d4]")
_WORD = re.compile(r"[^\w\u0600-\u06ff]+", re.UNICODE)
_SPACE = re.compile(r"\s+")

ENGLISH_STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "been", "but", "by", "can",
    "could", "did", "do", "does", "for", "from", "had", "has", "have", "he",
    "her", "here", "him", "his", "how", "i", "if", "in", "into", "is", "it",
    "its", "just", "me", "my", "of", "on", "or", "our", "out", "she", "so",
    "that", "the", "their", "them", "then", "there", "these", "they", "this",
    "to", "was", "we", "were", "what", "when", "where", "which", "who", "why",
    "will", "with", "would", "you", "your",
}

ARABIC_STOPWORDS = {
    "في", "من", "على", "عن", "إلى", "الى", "مع", "هو", "هي", "هم", "هما",
    "انا", "أنا", "انت", "أنت", "احنا", "إحنا", "كان", "كانت", "يكون",
    "دي", "ده", "ديه", "ذلك", "هذا", "هذه", "اللي", "التي", "الذي",
    "و", "او", "أو", "ثم", "لكن", "بس", "كمان", "برضه", "يعني", "زي",
    "عشان", "علشان", "لما", "لو", "اي", "أي", "ايه", "إيه", "فيه", "فيها",
    "مش", "ما", "لا", "هو", "اه", "آه", "طيب", "خلاص", "بعد", "قبل",
}

STOPWORDS = ENGLISH_STOPWORDS | ARABIC_STOPWORDS


def normalize_arabic(text: str) -> str:
    text = unicodedata.normalize("NFKC", text)
    text = _ARABIC_DIACRITICS.sub("", text)
    text = text.replace("\u0640", "")  # tatweel
    text = (
        text.replace("أ", "ا")
        .replace("إ", "ا")
        .replace("آ", "ا")
        .replace("ٱ", "ا")
        .replace("ى", "ي")
        .replace("ؤ", "و")
        .replace("ئ", "ي")
        .replace("ة", "ه")
    )
    return text


def tokenize(text: str) -> list[str]:
    text = normalize_arabic(text).lower()
    text = _ARABIC_PUNCT.sub(" ", text)
    text = _WORD.sub(" ", text)
    tokens: list[str] = []
    for token in _SPACE.split(text):
        if not token or token in STOPWORDS:
            continue
        if len(token) == 1 and not token.isdigit():
            continue
        tokens.append(token)
    return tokens


class BM25Index:
    def __init__(self, chunks: list[dict[str, Any]]):
        self.chunks = chunks
        self.tokenized = [tokenize(chunk["text"]) or ["\u0000"] for chunk in chunks]
        self.model = BM25Okapi(self.tokenized, k1=1.5, b=0.75)

    def search(self, query: str, k: int) -> list[dict[str, Any]]:
        tokens = tokenize(query)
        if not tokens or not self.chunks:
            return []
        scores = self.model.get_scores(tokens)
        order = sorted(range(len(scores)), key=lambda index: float(scores[index]), reverse=True)
        results: list[dict[str, Any]] = []
        for index in order[: max(0, k)]:
            score = float(scores[index])
            if score <= 0 and results:
                break
            item = dict(self.chunks[index])
            item["bm25_score"] = score
            results.append(item)
        return results


class BM25Store:
    """In-memory keyword index per media item, rebuilt from SQLite on demand."""

    def __init__(self) -> None:
        self._indexes: dict[str, BM25Index] = {}
        self._lock = threading.RLock()

    def get_or_build(self, media_id: str, chunks: list[dict[str, Any]]) -> BM25Index:
        with self._lock:
            cached = self._indexes.get(media_id)
            if cached is not None and len(cached.chunks) == len(chunks):
                return cached
            index = BM25Index(chunks)
            self._indexes[media_id] = index
            return index

    def search(self, media_id: str, chunks: list[dict[str, Any]], query: str, k: int) -> list[dict[str, Any]]:
        index = self.get_or_build(media_id, chunks)
        return index.search(query, k)

    def invalidate(self, media_id: str) -> None:
        with self._lock:
            self._indexes.pop(media_id, None)
