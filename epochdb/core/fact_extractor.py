"""
Fact / triple extraction backends for EpochDB.

Model IDs follow the same prefix style as embedding models:

- ``local``                         — fast heuristic co-occurrence (no ML)
- ``google:gemini-2.5-flash``        — Gemini structured extraction
- ``openai:gpt-4o-mini``             — OpenAI JSON extraction
- ``hf:Babelscape/rebel-large``      — Hugging Face seq2seq (REBEL / T5 / …)
- ``hf``                            — default lightweight HF model
- bare ``org/name`` paths           — treated as Hugging Face models

Environment overrides: ``EPOCHDB_EXTRACTION_MODEL``, ``GEMINI_MODEL``.
"""

from __future__ import annotations

import json
import ast
import logging
import os
import re
import threading
from typing import Any, Dict, List, Optional, Tuple

try:
    from pydantic import BaseModel, Field

    class RelationshipTriple(BaseModel):
        subject: str = Field(description="The subject entity of the relation (noun or concept)")
        predicate: str = Field(
            description="The relationship or action connecting subject and object (verb or prepositional phrase)"
        )
        object: str = Field(description="The object entity or property (noun, value, or concept)")

    class ExtractedFacts(BaseModel):
        triples: List[RelationshipTriple] = Field(
            description="List of relationship triples extracted from the text"
        )
except ImportError:
    from dataclasses import dataclass, field

    @dataclass
    class RelationshipTriple:  # type: ignore[no-redef]
        subject: str
        predicate: str
        object: str

    @dataclass
    class ExtractedFacts:  # type: ignore[no-redef]
        triples: List[RelationshipTriple] = field(default_factory=list)

logger = logging.getLogger(__name__)

# Small open IE model (~1.5GB); override with hf:<other> for lighter T5s etc.
DEFAULT_HF_EXTRACTION_MODEL = "Babelscape/rebel-large"
# Ultralight prompt-based fallback when users ask for "small" / "mini"
DEFAULT_HF_LIGHT_MODEL = "google/flan-t5-small"


def _normalize_triples(raw: Any) -> List[Tuple[str, str, str]]:
    out: List[Tuple[str, str, str]] = []
    seen = set()
    for t in raw or []:
        if isinstance(t, RelationshipTriple):
            s, p, o = t.subject, t.predicate, t.object
        elif isinstance(t, dict):
            s = t.get("subject") or t.get("head") or t.get("subj")
            p = t.get("predicate") or t.get("type") or t.get("relation") or t.get("pred")
            o = t.get("object") or t.get("tail") or t.get("obj")
        elif isinstance(t, (list, tuple)) and len(t) >= 3:
            s, p, o = t[0], t[1], t[2]
        else:
            continue
        s, p, o = str(s or "").strip(), str(p or "").strip(), str(o or "").strip()
        if not s or not p or not o:
            continue
        key = (s, p, o)
        if key in seen:
            continue
        seen.add(key)
        out.append(key)
    return out


def resolve_extraction_backend(model_id: Optional[str]) -> Tuple[str, Optional[str]]:
    """
    Returns ``(backend, resolved_model_id)`` where backend is one of
    ``local | google | openai | hf``.
    """
    raw = (model_id or "").strip()
    if not raw:
        # Prefer configured cloud keys when no explicit model was set.
        if os.getenv("GEMINI_API_KEY"):
            return "google", os.getenv("GEMINI_MODEL") or os.getenv("EPOCHDB_EXTRACTION_MODEL") or "gemini-2.5-flash"
        if os.getenv("OPENAI_API_KEY"):
            return "openai", os.getenv("OPENAI_MODEL") or "gpt-4o-mini"
        return "local", None

    lower = raw.lower()
    if lower in ("local", "heuristic", "none", "off"):
        return "local", None

    if lower in ("hf", "huggingface", "transformers"):
        return "hf", DEFAULT_HF_EXTRACTION_MODEL
    if lower in ("hf:small", "hf:light", "hf:mini", "huggingface:small"):
        return "hf", DEFAULT_HF_LIGHT_MODEL

    if lower.startswith("google:"):
        return "google", raw.split(":", 1)[1].strip() or "gemini-2.5-flash"
    if lower.startswith("openai:"):
        return "openai", raw.split(":", 1)[1].strip() or "gpt-4o-mini"
    if lower.startswith("hf:") or lower.startswith("huggingface:") or lower.startswith("transformers:"):
        name = raw.split(":", 1)[1].strip()
        if not name or name.lower() in ("default", "rebel"):
            return "hf", DEFAULT_HF_EXTRACTION_MODEL
        if name.lower() in ("small", "light", "mini"):
            return "hf", DEFAULT_HF_LIGHT_MODEL
        return "hf", name

    # Bare Gemini-style ids without prefix
    if lower.startswith("gemini"):
        return "google", raw

    # org/name → Hugging Face
    if "/" in raw:
        return "hf", raw

    # Unknown bare token → treat as local alias if "local", else HF hub id
    return "hf", raw


class GoogleFactExtractor:
    def __init__(self, model_id: Optional[str] = None):
        self.model_id = (
            model_id
            or os.getenv("GEMINI_MODEL")
            or os.getenv("EPOCHDB_EXTRACTION_MODEL")
            or "gemini-2.5-flash"
        )
        self._client = None

    def _get_client(self):
        if self._client is None:
            try:
                from google import genai
            except ImportError:
                raise ImportError(
                    "google-genai is required to use GoogleFactExtractor. "
                    "Install it with: pip install epochdb[google]"
                )
            api_key = os.getenv("GEMINI_API_KEY")
            if not api_key:
                raise ValueError("GEMINI_API_KEY not found in environment.")
            self._client = genai.Client(api_key=api_key, http_options={"api_version": "v1beta"})
        return self._client

    def extract(self, text: str) -> List[Tuple[str, str, str]]:
        try:
            client = self._get_client()
            prompt = (
                "Extract all significant semantic entity relationships and facts from the following text "
                "as a list of (subject, predicate, object) triples. "
                "Focus on key properties, user preferences, events, and relations.\n\n"
                f'Text: "{text}"'
            )
            response = client.models.generate_content(
                model=self.model_id,
                contents=prompt,
                config={
                    "response_mime_type": "application/json",
                    "response_schema": ExtractedFacts,
                },
            )
            data = json.loads(response.text)
            return _normalize_triples(data.get("triples", []))
        except Exception as e:
            logger.error(f"GoogleFactExtractor failed: {e}")
            raise


class OpenAIFactExtractor:
    def __init__(self, model_id: Optional[str] = None):
        self.model_id = model_id or os.getenv("OPENAI_MODEL") or "gpt-4o-mini"
        self._client = None

    def _get_client(self):
        if self._client is None:
            try:
                from openai import OpenAI
            except ImportError:
                raise ImportError(
                    "openai is required to use OpenAIFactExtractor. "
                    "Install it with: pip install openai"
                )
            api_key = os.getenv("OPENAI_API_KEY")
            if not api_key:
                raise ValueError("OPENAI_API_KEY not found in environment.")
            self._client = OpenAI(api_key=api_key)
        return self._client

    def extract(self, text: str) -> List[Tuple[str, str, str]]:
        try:
            client = self._get_client()
            prompt = (
                "Extract significant (subject, predicate, object) triples from the text. "
                'Return JSON: {"triples": [{"subject": "...", "predicate": "...", "object": "..."}]}.\n\n'
                f"Text: {text}"
            )
            response = client.chat.completions.create(
                model=self.model_id,
                messages=[{"role": "user", "content": prompt}],
                response_format={"type": "json_object"},
                temperature=0,
            )
            data = json.loads(response.choices[0].message.content or "{}")
            return _normalize_triples(data.get("triples", []))
        except Exception as e:
            logger.error(f"OpenAIFactExtractor failed: {e}")
            raise


class LocalFactExtractor:
    """Heuristic co-occurrence extractor — always available, no ML deps."""

    _STOP_ENTITIES = frozenset(
        {
            "the", "a", "an", "and", "or", "but", "user", "agent", "assistant",
            "i", "you", "he", "she", "they", "we", "it", "this", "that", "these", "those",
            "my", "your", "his", "her", "their", "our", "its", "me", "him", "them", "us",
            "what", "when", "where", "which", "who", "whom", "whose", "why", "how",
            "yes", "no", "not", "yeah", "yep", "nope", "sure", "well", "okay", "ok",
            "hey", "hi", "hello", "oh", "wow", "haha", "lol", "thanks", "thank", "please",
            "sorry", "great", "good", "nice", "cool", "awesome", "true", "right", "glad",
            "just", "really", "very", "also", "actually", "maybe", "probably", "definitely",
            "here", "there", "now", "then", "still", "always", "never", "sometimes", "often",
            "if", "in", "on", "at", "to", "for", "of", "by", "with", "from", "about", "into",
            "is", "are", "was", "were", "be", "been", "being", "am",
            "have", "has", "had", "do", "does", "did", "can", "could", "would", "should", "will",
            "let", "lets", "make", "like", "love", "think", "know", "want", "need", "feel",
            "sounds", "looks", "seems", "hope", "wish", "since", "while", "after", "before",
            "because", "although", "though", "however", "meanwhile", "anyway", "besides",
            "some", "any", "many", "most", "more", "all", "both", "each", "every", "other",
            "one", "two", "three", "first", "second", "last", "next", "new", "old",
        }
    )

    def __init__(self, engine=None):
        self.engine = engine

    def extract(self, text: str) -> List[Tuple[str, str, str]]:
        raw_entities: List[str] = []
        if self.engine is not None:
            try:
                raw_entities = [str(e) for e in self.engine.extract_entities(text) if str(e)]
            except Exception:
                pass

        # Always harvest surface forms so new entities enter the KG even when
        # extract_entities only returns already-indexed GEI matches.
        raw_words = [w for w in text.split() if w.strip()]
        nouns: List[str] = []
        # Extract contiguous capitalized proper noun phrases (e.g. "New York", "Dr. Chen")
        phrase: List[str] = []
        for raw_w in raw_words:
            clean_w = raw_w.strip(".,!?;:()\"'")
            if clean_w and clean_w[0].isupper() and len(clean_w) > 1 and clean_w.lower() not in self._STOP_ENTITIES:
                phrase.append(clean_w)
                # Flush on sentence-ending punctuation
                if raw_w[-1] in ".!?;:,)":
                    if len(phrase) >= 2:
                        nouns.append(" ".join(phrase))
                    nouns.extend(phrase)
                    phrase = []
            else:
                if phrase:
                    if len(phrase) >= 2:
                        nouns.append(" ".join(phrase))
                    nouns.extend(phrase)
                    phrase = []
        if phrase:
            if len(phrase) >= 2:
                nouns.append(" ".join(phrase))
            nouns.extend(phrase)

        # Speaker labels like "Caroline:" / "user:" in conversational corpora.
        for w in raw_words[:2]:
            if w.endswith(":") and len(w) > 2:
                speaker = w[:-1].strip(".,!?;:()\"'")
                if speaker and speaker.lower() not in self._STOP_ENTITIES:
                    nouns.append(speaker)

        if not nouns and not raw_entities:
            words = [w.strip(".,!?;:()\"'") for w in raw_words]
            nouns = [w for w in words if len(w) > 3 and w.lower() not in self._STOP_ENTITIES][:3]

        for n in nouns:
            if n and n not in raw_entities:
                raw_entities.append(str(n))

        seen = set()
        entities = []
        predicates = set()
        if self.engine is not None:
            predicates = {str(p) for p in getattr(self.engine, "predicates", set()) or set()}
        pred_lower = {p.lower() for p in predicates}
        for e in raw_entities:
            e_l = e.lower()
            if e in predicates or e_l.replace(" ", "_") in pred_lower:
                continue
            if e_l in self._STOP_ENTITIES:
                continue
            if e not in seen:
                seen.add(e)
                entities.append(e)

        # Cap entities per turn so a huge turn doesn't create a giant clique
        entities = entities[:12]

        res: List[Tuple[str, str, str]] = []
        if len(entities) >= 2:
            for i in range(len(entities) - 1):
                res.append((entities[i], "co_occurs_with", entities[i + 1]))
            if len(entities) > 2:
                res.append((entities[0], "co_occurs_with", entities[-1]))
        elif len(entities) == 1:
            res.append((entities[0], "mentions", entities[0]))

        return res


def _parse_rebel_output(decoded: str) -> List[Tuple[str, str, str]]:
    """Parse REBEL / mREBEL special-token generations into triples."""
    triplets: List[Tuple[str, str, str]] = []
    relation = subject = object_ = ""
    current = "x"
    cleaned = (
        decoded.replace("<s>", "")
        .replace("<pad>", "")
        .replace("</s>", "")
        .replace("<unk>", "")
        .strip()
    )
    for token in cleaned.split():
        if token in ("<triplet>", "<triple>"):
            current = "t"
            if subject and relation and object_:
                triplets.append((subject.strip(), relation.strip(), object_.strip()))
                relation = ""
            subject = ""
        elif token == "<subj>":
            current = "s"
            if subject and relation and object_:
                triplets.append((subject.strip(), relation.strip(), object_.strip()))
            object_ = ""
        elif token == "<obj>":
            current = "o"
            relation = ""
        else:
            if current == "t":
                subject = f"{subject} {token}".strip()
            elif current == "s":
                object_ = f"{object_} {token}".strip()
            elif current == "o":
                relation = f"{relation} {token}".strip()
    if subject and relation and object_:
        triplets.append((subject.strip(), relation.strip(), object_.strip()))
    return _normalize_triples(triplets)


def _parse_jsonish_triples(text: str) -> List[Tuple[str, str, str]]:
    """Best-effort parse of JSON or line-oriented triples from generative models."""
    text = (text or "").strip()
    if not text:
        return []

    # Fenced JSON
    fence = re.search(r"```(?:json)?\s*(\{.*?\}|\[.*?\])\s*```", text, re.DOTALL | re.IGNORECASE)
    candidate = fence.group(1) if fence else text

    try:
        data = json.loads(candidate)
        if isinstance(data, dict):
            return _normalize_triples(data.get("triples") or data.get("relations") or [])
        if isinstance(data, list):
            return _normalize_triples(data)
    except Exception:
        try:
            data = ast.literal_eval(candidate.strip())
            if isinstance(data, dict):
                return _normalize_triples(data.get("triples") or data.get("relations") or [])
            if isinstance(data, list):
                return _normalize_triples(data)
        except Exception:
            pass

    # Find embedded JSON object/array
    for match in re.finditer(r"(\{.*\}|\[.*\])", text, re.DOTALL):
        try:
            data = json.loads(match.group(1))
            if isinstance(data, dict):
                got = _normalize_triples(data.get("triples") or data.get("relations") or [])
            else:
                got = _normalize_triples(data)
            if got:
                return got
        except Exception:
            try:
                data = ast.literal_eval(match.group(1).strip())
                if isinstance(data, dict):
                    got = _normalize_triples(data.get("triples") or data.get("relations") or [])
                else:
                    got = _normalize_triples(data)
                if got:
                    return got
            except Exception:
                continue

    # Lines like: (Alice, works_at, Acme) or Alice | works_at | Acme
    out = []
    for line in text.splitlines():
        line = line.strip().strip("-•*").strip()
        m = re.match(r"^\(?\s*([^,|]+)\s*[,|]\s*([^,|]+)\s*[,|]\s*([^)|]+)\s*\)?$", line)
        if m:
            out.append((m.group(1).strip(), m.group(2).strip(), m.group(3).strip()))
    return _normalize_triples(out)


_SHARED_HF_MODELS: Dict[str, Tuple[Any, Any, bool, bool]] = {}
_SHARED_HF_LOCK = threading.Lock()


class HuggingFaceFactExtractor:
    """
    Local Hugging Face extractor supporting GLiNER span models (e.g.
    ``jersobh/epochdb-extractor``), seq2seq (REBEL / T5 / BART), and CausalLM.

    Lazy-loads weights on first ``extract`` call, with an in-process shared
    cache and optional on-disk cache under ``~/.cache/epochdb_models``.
    """

    def __init__(
        self,
        model_id: Optional[str] = None,
        model_cache_path: Optional[str] = None,
        max_length: int = 256,
        max_input_length: int = 256,
    ):
        self.model_id = model_id or DEFAULT_HF_EXTRACTION_MODEL
        self.model_cache_path = model_cache_path
        self.max_length = max_length
        self.max_input_length = max_input_length
        self._tokenizer = None
        self._model = None
        self._is_rebel = "rebel" in self.model_id.lower()
        self._is_gliner = False
        self._is_causal = False

    def _cache_dir(self) -> Optional[str]:
        safe = self.model_id.replace("/", "_")
        if self.model_cache_path:
            return os.path.join(self.model_cache_path, safe)
        return os.path.join(os.path.expanduser("~"), ".cache", "epochdb_models", safe)

    def _load(self):
        if self._model is not None:
            return

        cache_dir = self._cache_dir()
        load_id = cache_dir if cache_dir and os.path.isdir(cache_dir) and os.listdir(cache_dir) else self.model_id

        with _SHARED_HF_LOCK:
            cached = _SHARED_HF_MODELS.get(load_id)
            if cached is not None:
                self._model, self._tokenizer, self._is_gliner, self._is_causal = cached
                return

            logger.info(f"Loading HuggingFace extraction model: {load_id}")

            # 1. Detect GLiNER zero-shot entity span models (e.g. jersobh/epochdb-extractor)
            is_gliner = "gliner" in load_id.lower() or "epochdb-extractor" in load_id.lower()
            if not is_gliner:
                try:
                    from transformers import AutoConfig
                    cfg = AutoConfig.from_pretrained(load_id)
                    if getattr(cfg, "model_type", "") == "gliner_uni_encoder_span":
                        is_gliner = True
                except Exception as e:
                    if "gliner" in str(e).lower():
                        is_gliner = True

            if is_gliner:
                try:
                    from gliner import GLiNER
                except ImportError:
                    raise ImportError(
                        f"gliner is required for GLiNER extraction model '{self.model_id}'. "
                        "Install it with: pip install gliner"
                    )
                self._model = GLiNER.from_pretrained(load_id)
                self._tokenizer = None
                self._is_gliner = True
                self._is_causal = False
                if cache_dir and load_id == self.model_id:
                    try:
                        os.makedirs(cache_dir, exist_ok=True)
                        self._model.save_pretrained(cache_dir)
                    except Exception as e:
                        logger.warning(f"Could not cache GLiNER extraction model to {cache_dir}: {e}")
                _SHARED_HF_MODELS[load_id] = (self._model, None, True, False)
                return

            # 2. Otherwise load via Transformers (Seq2Seq or CausalLM)
            try:
                from transformers import AutoModelForSeq2SeqLM, AutoTokenizer
            except ImportError:
                raise ImportError(
                    "transformers is required for Hugging Face triple extraction. "
                    "Install it with: pip install epochdb[extraction]"
                )

            self._tokenizer = AutoTokenizer.from_pretrained(load_id)
            try:
                self._model = AutoModelForSeq2SeqLM.from_pretrained(load_id)
                self._is_causal = False
            except (ValueError, KeyError):
                import torch
                from transformers import AutoModelForCausalLM
                self._model = AutoModelForCausalLM.from_pretrained(
                    load_id,
                    dtype=torch.float16 if torch.cuda.is_available() else torch.float32,
                )
                self._is_causal = True
            self._model.eval()

            # Persist a local copy for faster subsequent startups (best-effort)
            if cache_dir and load_id == self.model_id:
                try:
                    os.makedirs(cache_dir, exist_ok=True)
                    self._tokenizer.save_pretrained(cache_dir)
                    self._model.save_pretrained(cache_dir)
                except Exception as e:
                    logger.warning(f"Could not cache HF extraction model to {cache_dir}: {e}")

            _SHARED_HF_MODELS[load_id] = (self._model, self._tokenizer, False, self._is_causal)

    def extract(self, text: str) -> List[Tuple[str, str, str]]:
        self._load()

        if self._is_gliner:
            raw_labels = os.getenv(
                "EPOCHDB_EXTRACTION_LABELS",
                "person, organization, company, location, product, concept, event, role, technology, topic",
            )
            labels = [lbl.strip() for lbl in raw_labels.split(",") if lbl.strip()]
            threshold = float(os.getenv("EPOCHDB_EXTRACTION_THRESHOLD", "0.4"))
            ents = self._model.predict_entities(text, labels=labels, threshold=threshold)
            triples: List[Tuple[str, str, str]] = []
            cleaned_entities: List[str] = []
            seen_entities = set()
            for e in ents:
                ent_text = (e.get("text") or "").strip()
                ent_label = (e.get("label") or "").strip()
                if not ent_text:
                    continue
                if ent_label:
                    triples.append((ent_text, "is_a", ent_label))
                key = ent_text.lower()
                if key not in seen_entities:
                    seen_entities.add(key)
                    cleaned_entities.append(ent_text)
            if len(cleaned_entities) >= 2:
                for i in range(len(cleaned_entities) - 1):
                    triples.append((cleaned_entities[i], "associated_with", cleaned_entities[i + 1]))
                if len(cleaned_entities) > 2:
                    triples.append((cleaned_entities[0], "associated_with", cleaned_entities[-1]))
            elif len(cleaned_entities) == 1 and not triples:
                triples.append((cleaned_entities[0], "mentions", cleaned_entities[0]))
            return _normalize_triples(triples)

        try:
            import torch
        except ImportError:
            raise ImportError(
                "torch is required for Hugging Face triple extraction. "
                "Install it with: pip install epochdb[extraction]"
            )

        assert self._tokenizer is not None and self._model is not None

        if self._is_rebel:
            inputs = self._tokenizer(
                text,
                max_length=self.max_input_length,
                padding=True,
                truncation=True,
                return_tensors="pt",
            )
        else:
            prompt = (
                "Extract relationship triples from the text as JSON with key "
                '"triples" as a list of {subject, predicate, object} objects.\n'
                f"Text: {text}\nJSON:"
            )
            inputs = self._tokenizer(
                prompt,
                max_length=self.max_input_length,
                padding=True,
                truncation=True,
                return_tensors="pt",
            )

        device = "cuda" if torch.cuda.is_available() else "cpu"
        self._model.to(device)
        inputs = {k: v.to(device) for k, v in inputs.items()}
        with torch.no_grad():
            if getattr(self, "_is_causal", False):
                generated = self._model.generate(
                    **inputs,
                    max_new_tokens=self.max_length,
                    do_sample=False,
                )
                decoded = self._tokenizer.batch_decode(
                    generated[:, inputs["input_ids"].shape[1]:],
                    skip_special_tokens=True,
                )[0]
            else:
                generated = self._model.generate(
                    **inputs,
                    max_length=self.max_length,
                    num_beams=3,
                    num_return_sequences=1,
                )
                decoded = self._tokenizer.batch_decode(generated, skip_special_tokens=not self._is_rebel)[0]

        if self._is_rebel:
            # Keep special tokens for REBEL parse
            decoded_special = self._tokenizer.batch_decode(generated, skip_special_tokens=False)[0]
            return _parse_rebel_output(decoded_special)

        triples = _parse_jsonish_triples(decoded)
        if triples:
            return triples
        # Last resort: local-style nothing — return empty rather than junk
        logger.warning(f"HF extractor produced no parseable triples for model={self.model_id}")
        return []


class FactExtractor:
    """Facade that routes to the configured extraction backend with local fallback."""

    def __init__(
        self,
        engine=None,
        model_id: Optional[str] = None,
        model_cache_path: Optional[str] = None,
    ):
        self.engine = engine
        self.model_id = model_id
        self.model_cache_path = model_cache_path or getattr(engine, "_model_cache_path", None)
        self._backend_name, self._resolved_id = resolve_extraction_backend(model_id)
        self._impl = None
        self._failed_once = False
        self._local_extractor = LocalFactExtractor(engine)

    @property
    def backend(self) -> str:
        return self._backend_name

    @property
    def resolved_model_id(self) -> Optional[str]:
        return self._resolved_id

    def _get_impl(self):
        if self._impl is not None:
            return self._impl
        if self._backend_name == "google":
            self._impl = GoogleFactExtractor(self._resolved_id)
        elif self._backend_name == "openai":
            self._impl = OpenAIFactExtractor(self._resolved_id)
        elif self._backend_name == "hf":
            self._impl = HuggingFaceFactExtractor(
                self._resolved_id,
                model_cache_path=self.model_cache_path,
            )
        else:
            self._impl = self._local_extractor
        return self._impl

    def extract(self, text: str) -> List[Tuple[str, str, str]]:
        if self._backend_name == "local" or self._failed_once:
            return self._local_extractor.extract(text)
        try:
            return self._get_impl().extract(text)
        except Exception as e:
            logger.warning(f"Falling back to LocalFactExtractor for this session ({self._backend_name}): {e}")
            self._failed_once = True
            self._impl = self._local_extractor
            return self._local_extractor.extract(text)

    def extract_local(self, text: str) -> List[Tuple[str, str, str]]:
        """Always-on heuristic seed triples (safe for sync ingest path)."""
        return self._local_extractor.extract(text)
