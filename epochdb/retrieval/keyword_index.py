"""Lightweight BM25 keyword index for hybrid retrieval."""

from __future__ import annotations

import functools
import heapq
import math
import re
import unicodedata
from collections import Counter, defaultdict
from typing import Dict, Iterable, List, Set, Tuple

_TOKEN_RE = re.compile(r"[^\W_]+", re.UNICODE)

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
def _fold_token(token: str) -> str:
    """Fold diacritics (e.g. 'relação' -> 'relacao', 'München' -> 'munchen') and lowercase."""
    lower = token.lower()
    if lower.isascii():
        return lower
    decomposed = unicodedata.normalize("NFKD", lower)
    folded = "".join(ch for ch in decomposed if unicodedata.category(ch) != "Mn")
    return folded or lower


@functools.lru_cache(maxsize=65536)
def _light_stem(token: str) -> str:
    """Aggressive-enough light stem (days, plurals, verbs) with accent folding."""
    t = _fold_token(token)
    t = _DAY_MAP.get(t, t)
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
    return [_light_stem(t) for t in _TOKEN_RE.findall(text or "")]


def tokenize_query_weighted(text: str) -> Tuple[Dict[str, float], Set[str]]:
    """
    Language-agnostic query tokenization with surface-form specificity weights.

    Avoids hardcoded English stopword lists so multilingual queries (EN, PT, DE,
    ES, FR, …) behave consistently:
    - Proper nouns (mid-sentence capitalized), uppercase acronyms, and numbers
      receive high weight (1.5) and are marked substantive.
    - Longer tokens (>= 4 chars) receive full weight (1.0) and are substantive.
    - Short 3-char lowercase tokens (often function words: 'how', 'the', 'que',
      'com', 'mit', 'ist', 'les') receive reduced weight (0.35).
    - Tiny 1–2 char lowercase tokens ('is', 'to', 'de', 'em', 'é', 'zu', 'la')
      receive minimal weight (0.05).

    If a query has no substantive tokens (e.g. a single short word like "cat"),
    all tokens are promoted to substantive so short queries still work.
    """
    raw_tokens = _TOKEN_RE.findall(text or "")
    if not raw_tokens:
        return {}, set()

    weights: Dict[str, float] = {}
    substantive: Set[str] = set()

    for idx, raw in enumerate(raw_tokens):
        stem = _light_stem(raw)
        if not stem:
            continue
        has_digit = any(ch.isdigit() for ch in raw)
        is_acronym = len(raw) >= 2 and raw.isupper() and raw.isalpha()
        is_mid_proper = idx > 0 and raw[0].isupper() and len(raw) >= 3
        if has_digit or is_acronym or is_mid_proper:
            w = 1.5
            substantive.add(stem)
        elif len(raw) >= 4:
            w = 1.0
            substantive.add(stem)
        elif len(raw) == 3:
            w = 0.35
        else:
            w = 0.05
        weights[stem] = weights.get(stem, 0.0) + w

    if not substantive:
        substantive = set(weights.keys())

    return weights, substantive


def tokenize_query(text: str) -> List[str]:
    """Return substantive query tokens (language-agnostic)."""
    weights, substantive = tokenize_query_weighted(text)
    return [t for t in weights if t in substantive]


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
        term_weights, substantive = tokenize_query_weighted(query)
        n_docs = len(self._doc_lengths)
        if not term_weights or not n_docs:
            return []

        scores: Dict[str, float] = defaultdict(float)
        matched_substantive: Set[str] = set()
        postings = self._postings
        doc_lengths = self._doc_lengths
        avgdl = self._avgdl or 1.0
        k1_1 = _K1 + 1.0
        k1_base = _K1 * (1.0 - _B)
        k1_b_inv_avgdl = (_K1 * _B) / avgdl

        for term, q_weight in term_weights.items():
            posting = postings.get(term)
            if not posting:
                continue
            df = len(posting)
            # Language-agnostic corpus-level stopword damping: terms appearing
            # in >70% of documents (in non-trivial corpora) carry near-zero signal.
            if n_docs >= 6 and (df / n_docs) > 0.70 and term not in substantive:
                continue
            idf_scaled = math.log(1.0 + (n_docs - df + 0.5) / (df + 0.5)) * k1_1 * q_weight
            is_sub = term in substantive
            for atom_id, tf in posting.items():
                denom = tf + k1_base + k1_b_inv_avgdl * doc_lengths[atom_id]
                scores[atom_id] += (idf_scaled * tf) / denom
                if is_sub:
                    matched_substantive.add(atom_id)

        if not scores:
            return []
        # Reject docs that only matched tiny/function tokens (e.g. 'is', 'de', 'zu')
        # when the query contains substantive terms.
        if matched_substantive:
            scores = {aid: sc for aid, sc in scores.items() if aid in matched_substantive}
        elif substantive and len(term_weights) > 1:
            return []

        if not scores:
            return []
        if len(scores) <= top_k:
            return sorted(scores.items(), key=lambda item: item[1], reverse=True)
        return heapq.nlargest(top_k, scores.items(), key=lambda item: item[1])


def score_text_overlap(query: str, document: str) -> float:
    """Fast lexical score for cold-tier row scans (no index required)."""
    q_tokens = tokenize_query(query)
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
