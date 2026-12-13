"""Lightweight BM25 keyword index for hybrid retrieval."""

from __future__ import annotations

import functools
import heapq
import math
import re
from collections import Counter, defaultdict
from typing import Dict, Iterable, List, Set, Tuple

_TOKEN_RE = re.compile(r"[a-z0-9]+")

# Okapi BM25 parameters (standard defaults).
_K1 = 1.5
_B = 0.75

_DAY_MAP = {
    "mondays": "monday",
    "tuesdays": "tuesday",
    "wednesdays": "wednesday",
    "thursdays": "thursday",
    "fridays": "friday",
    "saturdays": "saturday",
    "sundays": "sunday",
}


@functools.lru_cache(maxsize=65536)
def _light_stem(token: str) -> str:
    """Aggressive-enough English stem for memory QA (days, plurals, verbs)."""
    t = _DAY_MAP.get(token, token)
    if len(t) <= 3:
        return t
    for suf, rep in (
        ("ational", "ate"),
        ("tional", "tion"),
        ("enci", "ence"),
        ("anci", "ance"),
        ("izer", "ize"),
        ("ation", "ate"),
        ("ator", "ate"),
        ("alling", "all"),
        ("ingly", ""),
        ("edly", ""),
        ("ies", "y"),
        ("ing", ""),
        ("ers", "er"),
        ("ied", "y"),
        ("ed", ""),
        ("ly", ""),
        ("es", ""),
        ("s", ""),
    ):
        if t.endswith(suf) and len(t) - len(suf) >= 3:
            stem = t[: -len(suf)] + rep
            return stem if stem else t
    return t


def tokenize(text: str) -> List[str]:
    return [_light_stem(t) for t in _TOKEN_RE.findall((text or "").lower())]


def atom_text(payload) -> str:
    if isinstance(payload, str):
        return payload
    if hasattr(payload, "description") and payload.description:
        return str(payload.description)
    return str(payload)


class KeywordIndex:
    """Inverted index with BM25 scoring over hot-tier atom text."""

    def __init__(self) -> None:
        self._doc_terms: Dict[str, Tuple[str, ...]] = {}
        self._doc_lengths: Dict[str, int] = {}
        self._postings: Dict[str, Dict[str, int]] = defaultdict(dict)
        self._total_doc_len: int = 0
        self._avgdl: float = 0.0

    def __len__(self) -> int:
        return len(self._doc_lengths)

    def index(self, atom_id: str, text: str) -> None:
        if atom_id in self._doc_lengths:
            self.remove(atom_id)
        tokens = tokenize(text)
        if not tokens:
            return
        tf_map = Counter(tokens)
        doc_len = len(tokens)
        self._doc_terms[atom_id] = tuple(tf_map.keys())
        self._doc_lengths[atom_id] = doc_len
        self._total_doc_len += doc_len
        self._avgdl = self._total_doc_len / len(self._doc_lengths)
        postings = self._postings
        for term, tf in tf_map.items():
            postings[term][atom_id] = tf

    def remove(self, atom_id: str) -> None:
        terms = self._doc_terms.pop(atom_id, None)
        doc_len = self._doc_lengths.pop(atom_id, None)
        if terms is None:
            return
        self._total_doc_len -= doc_len or 0
        n_docs = len(self._doc_lengths)
        self._avgdl = (self._total_doc_len / n_docs) if n_docs else 0.0
        postings = self._postings
        for term in terms:
            posting = postings.get(term)
            if posting is None:
                continue
            posting.pop(atom_id, None)
            if not posting:
                postings.pop(term, None)

    def clear(self) -> None:
        self._doc_terms.clear()
        self._doc_lengths.clear()
        self._postings.clear()
        self._total_doc_len = 0
        self._avgdl = 0.0

    def search(self, query: str, top_k: int = 50) -> List[Tuple[str, float]]:
        query_tokens = tokenize(query)
        n_docs = len(self._doc_lengths)
        if not query_tokens or not n_docs:
            return []

        scores: Dict[str, float] = defaultdict(float)
        postings = self._postings
        doc_lengths = self._doc_lengths
        avgdl = self._avgdl or 1.0
        k1_1 = _K1 + 1.0
        k1_base = _K1 * (1.0 - _B)
        k1_b_inv_avgdl = (_K1 * _B) / avgdl

        for term, qtf in Counter(query_tokens).items():
            posting = postings.get(term)
            if not posting:
                continue
            df = len(posting)
            idf_scaled = math.log(1.0 + (n_docs - df + 0.5) / (df + 0.5)) * k1_1 * qtf
            for atom_id, tf in posting.items():
                denom = tf + k1_base + k1_b_inv_avgdl * doc_lengths[atom_id]
                scores[atom_id] += (idf_scaled * tf) / denom

        if not scores:
            return []
        if len(scores) <= top_k:
            return sorted(scores.items(), key=lambda item: item[1], reverse=True)
        return heapq.nlargest(top_k, scores.items(), key=lambda item: item[1])


def score_text_overlap(query: str, document: str) -> float:
    """Fast lexical score for cold-tier row scans (no index required)."""
    q_tokens = tokenize(query)
    if not q_tokens:
        return 0.0
    d_tokens = tokenize(document)
    if not d_tokens:
        return 0.0

    q_set = set(q_tokens)
    matches = sum(1 for token in d_tokens if token in q_set)
    score = matches / len(q_set)

    q_lower = query.lower().strip()
    doc_lower = document.lower()
    if q_lower and q_lower in doc_lower:
        score += 1.0

    return score
