"""Conversation memory: last N messages verbatim + RAG over LLM-condensed older turns."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Callable

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

Summarizer = Callable[[list[dict]], list[str]]


class ConversationMemory:
    """Keeps at most ``max_messages`` messages verbatim.

    When an 11th message arrives, the oldest user/assistant pair is removed from the
    list, condensed by the local LLM into a few key facts, and stored in a long-term
    store. ``recall`` retrieves the facts most relevant to the new question (RAG).
    """

    def __init__(self, path: Path, summarize: Summarizer, max_messages: int = 10, top_k: int = 4):
        self.path = path
        self.summarize = summarize
        self.max_messages = max_messages
        self.top_k = top_k
        self.messages: list[dict] = []
        self.long_term: list[dict] = []
        self._load()

    def _load(self) -> None:
        if self.path.is_file():
            state = json.loads(self.path.read_text(encoding="utf-8"))
            self.messages = state.get("messages", [])[-self.max_messages:]
            self.long_term = state.get("long_term", [])

    def save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        state = {"messages": self.messages, "long_term": self.long_term}
        self.path.write_text(json.dumps(state, indent=2, ensure_ascii=False), encoding="utf-8")

    def add(self, role: str, content: str) -> list[str]:
        """Add a message; returns any new long-term facts created by overflow."""
        self.messages.append({"role": role, "content": content, "ts": time.time()})
        created: list[str] = []
        while len(self.messages) > self.max_messages:
            evicted = self.messages[:2] if len(self.messages) >= 2 else self.messages[:1]
            del self.messages[: len(evicted)]
            facts = [f.strip() for f in self.summarize(evicted) if f.strip()]
            for fact in facts:
                self.long_term.append({"text": fact, "ts": evicted[0]["ts"]})
            created += facts
        self.save()
        return created

    def recall(self, query: str) -> list[str]:
        """Return the stored facts most relevant to ``query``."""
        if not self.long_term or not query.strip():
            return []
        texts = [m["text"] for m in self.long_term]
        vectorizer = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, stop_words="english")
        try:
            matrix = vectorizer.fit_transform(texts + [query])
        except ValueError:  # only stop words
            return []
        scores = (matrix[:-1] @ matrix[-1].T).toarray().ravel()
        # Slight recency boost so newer facts win ties.
        scores = scores + 0.02 * np.linspace(0, 1, len(scores))
        best = [i for i in np.argsort(-scores)[: self.top_k] if scores[i] > 0.05]
        return [texts[i] for i in sorted(best)]

    def clear(self, long_term: bool = False) -> None:
        self.messages = []
        if long_term:
            self.long_term = []
        self.save()
