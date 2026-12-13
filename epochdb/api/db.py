import uuid
import time
import numpy as np
import logging
import datetime
from typing import List, Optional, Dict, Any, Tuple, Union

from epochdb.engine import EpochDB as EngineEpochDB
from epochdb.core.atom import UnifiedMemoryAtom, PayloadType, MemoryType

logger = logging.getLogger(__name__)


class Memory:
    """Rich Memory object representing a stored memory atom."""
    def __init__(self, atom: UnifiedMemoryAtom, score: float = 0.0):
        self.id = atom.id
        if isinstance(atom.payload, str):
            self.text = atom.payload
        elif hasattr(atom.payload, "description") and atom.payload.description:
            self.text = atom.payload.description
        else:
            self.text = str(atom.payload)

        self.metadata = atom.metadata or {}
        self.created_at = atom.created_at
        self.access_count = atom.access_count
        self.triples = atom.triples
        self.payload_type = atom.payload_type.value if atom.payload_type else "text"
        self.memory_type = atom.memory_type.value if atom.memory_type else "general"
        self.namespace = atom.namespace
        self.score = float(getattr(atom, "score", score))
        self._atom = atom

def _build_pairwise_triples(extracted: list) -> list:
    seen = set()
    entities = []
    for e in extracted or []:
        s = str(e)
        if s and s not in seen:
            seen.add(s)
            entities.append(s)
    if len(entities) >= 2:
        res = []
        for i in range(len(entities) - 1):
            res.append((entities[i], "co_occurs_with", entities[i + 1]))
        if len(entities) > 2:
            res.append((entities[0], "co_occurs_with", entities[-1]))
        return res
    elif len(entities) == 1:
        return [(entities[0], "mentions", entities[0])]
    return []


def _merge_triples(*groups) -> list:
    """Deduplicate (subject, predicate, object) triples across groups."""
    from epochdb.core.extraction_scheduler import merge_triples
    return merge_triples(*groups)


def _resolve_ingest_triples(
    engine,
    text: str,
    triples,
    metadata: dict,
    *,
    defer_model: bool = False,
) -> list:
    """
    Combine caller-provided triples with extracted entity links.

    When ``defer_model=True`` (async extraction), only the fast local/heuristic
    seed is computed so ``remember`` stays non-blocking; the configured model
    runs later in a background worker.
    """
    provided = triples
    if provided is None:
        provided = (metadata or {}).get("triples")
    provided = list(provided or [])

    discovered = []
    if getattr(engine, "auto_extract", False):
        extractor = engine._get_fact_extractor()
        if defer_model:
            discovered = extractor.extract_local(text) or []
        else:
            discovered = extractor.extract(text) or []
    elif not provided:
        discovered = _build_pairwise_triples(engine.extract_entities(text))

    return _merge_triples(provided, discovered)


class Entity(str):
    """Rich Entity object representing a Knowledge Graph entity."""
    def __new__(cls, val, db=None):
        obj = str.__new__(cls, val)
        obj.db = db
        return obj

    @property
    def id(self) -> str:
        return str(self)

    def timeline(self, start: Optional[Any] = None, end: Optional[Any] = None) -> List[Memory]:
        """Chronological evolution of this entity."""
        return self.db.get_timeline(entity_id=self.id, start=start, end=end)

    def related(self, depth: int = 1) -> List['Entity']:
        """Related entities in the Global Entity Index."""
        neighbors = self.db.kg_manager.get_neighbors(self.id)
        return [Entity(n, self.db) for n in neighbors]

    def current_state(self) -> Any:
        """The latest state/payload for this entity."""
        history = self.db.get_entity_history(self.id)
        if not history:
            return None
        return history[-1].payload

    def __repr__(self):
        return f"Entity(id={self.id!r})"


class Graph:
    """Represents a segment of the Global Entity Index graph."""
    def __init__(
        self,
        nodes: List[Any],
        edges: List[Dict[str, Any]],
        node_types: Optional[Dict[str, List[str]]] = None,
    ):
        # nodes may be bare strings (legacy) or {id, types} dicts when typed
        self.nodes = nodes
        self.edges = edges
        self.node_types = node_types or {}

    def __repr__(self):
        return f"Graph(nodes={len(self.nodes)}, edges={len(self.edges)})"


class EpochDB(EngineEpochDB):
    """
    Opinionated, Python-first facade for the EpochDB Agentic Memory Engine.
    """
    def __init__(
        self,
        storage_dir: str = "./memory",
        embedding_model: Optional[str] = None,
        auto_flush: bool = True,
        dim: int = 384,
        tenant: Optional[str] = None,
        namespace: Optional[str] = None,
        wal_sync_interval: float = 0.0,
        parquet_compression: str = "ZSTD",
        parquet_compression_level: int = 3,
        wal_use_uring: bool = True,
        auto_extract: bool = False,
        extraction_model: Optional[str] = None,
        async_extract: bool = True,
        extraction_workers: int = 1,
        validators: Optional[List[Any]] = None,
        **kwargs
    ):
        self.auto_flush = auto_flush
        self.extraction_model = extraction_model
        # Opt-in symbolic validators for two-phase propose(); empty = zero overhead.
        self.validators: List[Any] = list(validators) if validators else []
        if "model" in kwargs:
            val = kwargs.pop("model")
            if embedding_model is None:
                embedding_model = val
        super().__init__(
            storage_dir=storage_dir,
            dim=dim,
            model=embedding_model,
            tenant=tenant,
            namespace=namespace,
            wal_sync_interval=wal_sync_interval,
            parquet_compression=parquet_compression,
            parquet_compression_level=parquet_compression_level,
            wal_use_uring=wal_use_uring,
            auto_extract=auto_extract,
            extraction_model=extraction_model,
            async_extract=async_extract,
            extraction_workers=extraction_workers,
            **kwargs
        )

    def remember(
        self,
        text: str,
        triples: Optional[Any] = None,
        metadata: Optional[dict] = None,
        memory_type: Optional[str] = None,
        atom_id: Optional[str] = None,
    ) -> str:
        """Primary write method to store memories.

        With ``auto_extract=True`` and ``async_extract=True`` (default), returns
        immediately after a fast local seed; the configured extraction model
        enriches triples in the background.
        """
        if isinstance(triples, dict) and metadata is None:
            metadata = triples
            triples = None

        metadata = metadata or {}
        defer = bool(getattr(self, "auto_extract", False) and getattr(self, "async_extract", True))
        schedule_async = False
        with self._internal_lock:
            if self._model_name:
                embedder = self._get_embedder()
                emb = embedder.encode(text, is_query=False, normalize_embeddings=True)
                embedding = np.array(emb, dtype=np.float32)
            else:
                embedding = np.zeros(self.dim, dtype=np.float32)

            resolved = _resolve_ingest_triples(self, text, triples, metadata, defer_model=defer)
            metadata = dict(metadata)
            metadata["triples"] = resolved
            if defer:
                metadata["extraction_status"] = "pending"
                schedule_async = True
            elif getattr(self, "auto_extract", False):
                metadata["extraction_status"] = "done"

            atom_id = self.add_memory(
                payload=text,
                embedding=embedding,
                triples=resolved,
                atom_id=atom_id,
                metadata=metadata,
            )
            # Set memory_type on the atom if specified
            if memory_type:
                try:
                    mt = MemoryType(memory_type)
                    atom = self.hot_tier.atoms.get(atom_id)
                    if atom:
                        atom.memory_type = mt
                        # Persist memory_type into WAL so cold-tier reloads keep it
                        self.wal.append("ADD", atom.to_dict())
                except ValueError:
                    pass

        if schedule_async:
            self._schedule_extraction(atom_id, text, resolved, metadata)
        return atom_id

    def propose(
        self,
        text: str,
        metadata: Optional[dict] = None,
        triples: Optional[Any] = None,
    ) -> Dict[str, Any]:
        """
        Two-phase state commit: stage → symbolic validate → atomic commit.

        Unlike ``remember()``, writes are held in the Hot Tier staging area until
        all configured :class:`~epochdb.validation.SymbolicValidator` instances
        approve. With no validators configured, validation is skipped entirely
        (opt-in middleware; preserves sub-millisecond ingest latency).

        Returns
        -------
        dict
            ``{"status": "APPROVED", "memory_id": ...}`` on success, or
            ``{"status": "REJECTED", "error": ...}`` when a validator fails.
        """
        from epochdb.validation.symbolic import ValidationStatus

        if isinstance(triples, dict) and metadata is None:
            metadata = triples
            triples = None

        metadata = dict(metadata or {})

        with self._internal_lock:
            memory_id = str(uuid.uuid4())

            if self._model_name:
                embedder = self._get_embedder()
                emb = embedder.encode(text, is_query=False, normalize_embeddings=True)
                embedding = np.array(emb, dtype=np.float32)
            else:
                embedding = np.zeros(self.dim, dtype=np.float32)

            norm = np.linalg.norm(embedding)
            if norm > 1e-10:
                embedding = embedding / norm

            resolved = _resolve_ingest_triples(
                self, text, triples, metadata, defer_model=False
            )
            metadata["triples"] = resolved

            self.hot_tier.stage_memory(
                memory_id=memory_id,
                text=text,
                metadata=metadata,
                embedding=embedding,
                triples=resolved,
                epoch_id=self.current_epoch_id,
                namespace=self.namespace,
            )

            # Opt-in: skip the validation loop when no validators are configured.
            validators = self.validators
            if validators:
                kg_snapshot = self.get_kg_snapshot()
                for validator in validators:
                    result = validator.verify(text, metadata, kg_snapshot)
                    if result.status == ValidationStatus.REJECTED:
                        self.hot_tier.discard_staged_memory(memory_id)
                        return {
                            "status": "REJECTED",
                            "error": result.reason or "Validation failed",
                        }

            committed = self.commit_staged_memory(memory_id)
            if committed is None:
                self.hot_tier.discard_staged_memory(memory_id)
                return {
                    "status": "REJECTED",
                    "error": "Staged memory missing at commit time",
                }

            return {"status": "APPROVED", "memory_id": committed}

    def remember_batch(self, items: list) -> List[str]:
        """Store multiple memories at once."""
        defer = bool(getattr(self, "auto_extract", False) and getattr(self, "async_extract", True))
        scheduled: List[Tuple[str, str, list, dict]] = []
        with self._internal_lock:
            texts = []
            metadatas = []
            for item in items:
                if isinstance(item, str):
                     texts.append(item)
                     metadatas.append({})
                elif isinstance(item, dict):
                     texts.append(item.get("text", ""))
                     metadatas.append(item.get("metadata", {}))

            if not texts:
                return []

            if self._model_name:
                embedder = self._get_embedder()
                embs = embedder.encode_batch(texts)
            else:
                embs = [np.zeros(self.dim, dtype=np.float32) for _ in texts]

            batch_items = []
            resolved_list = []
            meta_list = []
            for i, (text, metadata) in enumerate(zip(texts, metadatas)):
                triples = _resolve_ingest_triples(self, text, None, metadata, defer_model=defer)
                metadata = dict(metadata or {})
                metadata["triples"] = triples
                if defer:
                    metadata["extraction_status"] = "pending"
                elif getattr(self, "auto_extract", False):
                    metadata["extraction_status"] = "done"

                item_dict = items[i] if isinstance(items[i], dict) else {}
                batch_items.append({
                    "payload": text,
                    "embedding": embs[i],
                    "triples": triples,
                    "metadata": metadata,
                    "atom_id": item_dict.get("id") or item_dict.get("atom_id"),
                })
                resolved_list.append(triples)
                meta_list.append(metadata)

            ids = self.add_memory_batch(batch_items)
            if defer:
                for i, aid in enumerate(ids):
                    scheduled.append((aid, texts[i], resolved_list[i], meta_list[i]))

        for aid, text, triples, meta in scheduled:
            self._schedule_extraction(aid, text, triples, meta)
        return ids

    def set_extraction_model(self, model_id: Optional[str]) -> None:
        """Configure the triple-extraction backend (``hf:…``, ``google:…``, ``openai:…``, ``local``)."""
        super().set_extraction_model(model_id)
        self.extraction_model = model_id

    def analyze(self, text: str) -> List[Tuple[str, str, str]]:
        """Extract triples from text without storing it (runs the configured model synchronously)."""
        return self._get_fact_extractor().extract(text)

    def get(self, memory_id: str) -> Optional[Memory]:
        """Retrieve a specific memory by its ID."""
        with self._internal_lock:
            if memory_id in self.deleted_atom_ids:
                return None

            atom = self.hot_tier.atoms.get(memory_id)
            if atom is not None:
                if atom.metadata.get("_deleted"):
                    return None
                return Memory(atom)

            # Cold tier may hold multiple versions of the same id across epochs
            # (e.g. original + soft-delete tombstone). Prefer the newest by
            # created_at so soft-deletes and updates are not masked by older
            # parquet rows when epoch iteration order is arbitrary.
            newest = self._latest_cold_atom(memory_id)
            if newest is None:
                return None
            if newest.metadata.get("_deleted"):
                return None
            return Memory(newest)

    def update(self, memory_id: str, text: Optional[str] = None, metadata: Optional[dict] = None):
        """Update a memory's text or metadata."""
        with self._internal_lock:
            atom = self.hot_tier.atoms.get(memory_id)
            if atom:
                if text is not None:
                    atom.payload = text
                    if self._model_name:
                        embedder = self._get_embedder()
                        emb = embedder.encode(text, normalize_embeddings=True)
                        atom.embedding = np.array(emb, dtype=np.float32)
                if metadata is not None:
                    atom.metadata.update(metadata)
                # Ensure cold-tier multi-version lookups see this as newest.
                ts = max(time.time(), self._last_timestamp + 0.000001)
                self._last_timestamp = ts
                atom.created_at = ts
                self.hot_tier.update_atom(atom)
                self.wal.append("ADD", atom.to_dict())
            else:
                old_atom = self._latest_cold_atom(memory_id)
                if old_atom:
                    new_text = text if text is not None else old_atom.payload
                    new_meta = old_atom.metadata.copy()
                    if metadata is not None:
                        new_meta.update(metadata)

                    if text is not None and self._model_name:
                        embedder = self._get_embedder()
                        emb = embedder.encode(text, normalize_embeddings=True)
                        embedding = np.array(emb, dtype=np.float32)
                    else:
                        embedding = old_atom.embedding

                    self.add_memory(
                        payload=new_text,
                        embedding=embedding,
                        triples=old_atom.triples,
                        atom_id=memory_id,
                    )
                    new_atom = self.hot_tier.atoms[memory_id]
                    new_atom.metadata = new_meta
                    self.wal.append("ADD", new_atom.to_dict())

    def delete(self, memory_id: str, hard: bool = False):
        """Delete a memory from the store."""
        with self._internal_lock:
            if hard:
                self.hot_tier.remove_atom(memory_id)
                self.wal.log_delete(memory_id)
                self.deleted_atom_ids.add(memory_id)
                self.kg_manager.remove_associations([memory_id])
            else:
                self.update(memory_id, metadata={"_deleted": True})

    def fork(self, parent_epoch_id: Optional[str] = None, new_epoch_id: Optional[str] = None) -> str:
        """Create a logical fork branch."""
        with self._internal_lock:
            if parent_epoch_id is None:
                parent_epoch_id = self.current_epoch_id
            if new_epoch_id is None:
                new_epoch_id = f"epoch_{uuid.uuid4().hex[:8]}"
            super().fork(parent_epoch_id, new_epoch_id)
            return new_epoch_id

    def query(self, text: str, k: int = 5, filters: Optional[dict] = None, min_score: float = 0.0, memory_type: Optional[str] = None, context_window: int = 0, expand_hops: int = 0, cold_search_mode: Optional[str] = None) -> List[Memory]:
        """Query memory using semantic search."""
        query_entities = [str(e) for e in self.extract_entities(text)]
        if self._model_name:
            embedder = self._get_embedder()
            emb = np.array(embedder.encode(text, is_query=True, normalize_embeddings=True), dtype=np.float32)
        else:
            emb = np.zeros(self.dim, dtype=np.float32)

        with self._internal_lock:
            atoms = self.retriever.search(
                query_emb=emb,
                top_k=k,
                expand_hops=max(0, int(expand_hops or 0)),
                query_entities=query_entities,
                filters=filters,
                context_window=context_window,
                cold_search_mode=cold_search_mode,
                query_text=text,
            )
            # Filter by memory_type if specified
            if memory_type:
                try:
                    mt = MemoryType(memory_type)
                    atoms = [a for a in atoms if a.memory_type == mt]
                except ValueError:
                    pass
            memories = []
            for atom in atoms:
                if atom.id in self.deleted_atom_ids:
                    continue
                score = 0.0
                if emb.any() and atom.embedding.any():
                    if len(atom.embedding) != len(emb):
                        min_len = min(len(atom.embedding), len(emb))
                        score = float(np.dot(atom.embedding[:min_len], emb[:min_len]) / (
                            np.linalg.norm(atom.embedding[:min_len]) * np.linalg.norm(emb[:min_len]) + 1e-10
                        ))
                    else:
                        score = float(np.dot(atom.embedding, emb) / (
                            np.linalg.norm(atom.embedding) * np.linalg.norm(emb) + 1e-10
                        ))
                elif hasattr(atom, "score"):
                    score = float(atom.score)
                if score >= min_score:
                    memories.append(Memory(atom, score=score))
            return memories

    def multi_hop(self, text: str, hops: int = 2, k: int = 5, filters: Optional[dict] = None, context_window: int = 0, cold_search_mode: Optional[str] = None) -> List[Memory]:
        """Multi-hop relational query."""
        query_entities = [str(e) for e in self.extract_entities(text)]
        if self._model_name:
            embedder = self._get_embedder()
            emb = np.array(embedder.encode(text, is_query=True, normalize_embeddings=True), dtype=np.float32)
        else:
            emb = np.zeros(self.dim, dtype=np.float32)

        with self._internal_lock:
            atoms = self.retriever.search(
                query_emb=emb,
                top_k=k,
                expand_hops=hops,
                query_entities=query_entities,
                filters=filters,
                context_window=context_window,
                cold_search_mode=cold_search_mode,
                query_text=text,
            )
            return [
                Memory(atom, score=float(getattr(atom, "score", 0.0)))
                for atom in atoms
                if atom.id not in self.deleted_atom_ids
            ]

    def adaptive_query(self, query: str, k: int = 5, context_window: int = 0) -> List[Memory]:
        """Intelligently route and execute the query using the AdaptiveRouter."""
        from epochdb.retrieval.router import AdaptiveRouter
        router = AdaptiveRouter(self, model_id=self.extraction_model)
        return router.route_and_query(query, k=k, context_window=context_window)

    def get_timeline(self, entity_id: Optional[str] = None, start: Optional[Any] = None, end: Optional[Any] = None) -> List[Memory]:
        """Get chronological history of memories."""
        start_ts = start.timestamp() if isinstance(start, datetime.datetime) else start
        end_ts = end.timestamp() if isinstance(end, datetime.datetime) else end

        with self._internal_lock:
            atoms = []
            if entity_id:
                atoms = self.get_entity_history(entity_id)
            else:
                atoms = list(self.hot_tier.atoms.values())
                for epoch_id in self.cold_tier.get_all_epochs():
                    atoms.extend(self.cold_tier.load_epoch(epoch_id))

            filtered = []
            for a in atoms:
                if a.id in self.deleted_atom_ids:
                    continue
                if a.metadata.get("_deleted"):
                    continue
                if start_ts and a.created_at < start_ts:
                    continue
                if end_ts and a.created_at > end_ts:
                    continue
                filtered.append(Memory(a))

            filtered.sort(key=lambda m: m.created_at)
            return filtered

    def extract_entities(self, text: str) -> List[Entity]:
        """Extract Entity objects from text."""
        entity_names = super().extract_entities(text)
        return [Entity(name, self) for name in entity_names]

    def get_entity(self, entity_id: str) -> Entity:
        """Retrieve a specific Entity by its identifier."""
        return Entity(entity_id, self)

    def entity_graph(self, entity_id: str, depth: int = 2) -> Graph:
        """Construct the relational graph around an entity (nodes include discovered types)."""
        type_preds = {
            "is_a", "type", "entity_type", "has_type", "category",
            "role", "holds_role", "classified_as", "subclass_of",
            "instance_of", "kind_of",
        }
        with self._internal_lock:
            nodes = set()
            edges = []
            visited = set()
            node_types: Dict[str, set] = {}
            queue = [(entity_id, 0)]

            while queue:
                curr_ent, curr_depth = queue.pop(0)
                if curr_ent in visited:
                    continue
                visited.add(curr_ent)
                nodes.add(curr_ent)

                atoms = self.recall_by_entity(curr_ent)
                for atom in atoms:
                    if atom.metadata.get("_deleted"):
                        continue
                    for s, p, o in atom.triples:
                        edge = {"source": s, "target": o, "predicate": p, "memory_id": atom.id}
                        if edge not in edges:
                            edges.append(edge)
                        nodes.add(s)
                        nodes.add(o)
                        pred_n = str(p).lower().replace(" ", "_")
                        if pred_n in type_preds and o:
                            node_types.setdefault(str(s), set()).add(str(o))

                if curr_depth < depth:
                    neighbors = self.kg_manager.get_neighbors(curr_ent)
                    for n in neighbors:
                        if n not in visited:
                            queue.append((n, curr_depth + 1))

            # Keep nodes as strings for API/hash-set compatibility; types ride alongside.
            return Graph(
                nodes=list(nodes),
                edges=edges,
                node_types={k: sorted(v) for k, v in node_types.items()},
            )

    def compact(self):
        """Trigger deduplication and compaction in the Cold Tier.

        Soft-deleted (`_deleted`) and hard-deleted (`deleted_atom_ids`) atoms
        are physically removed from Parquet archives, including prior
        `compacted_*` files. Hard delete remains a logical hide until this runs.
        """
        with self._internal_lock:
            self.flush()
            self.cold_tier.compact(
                self.current_epoch_id,
                self.kg_manager,
                deleted_atom_ids=self.deleted_atom_ids,
            )

    def stats(self) -> dict:
        """Retrieve system diagnostics stats."""
        with self._internal_lock:
            return {
                "memory_count": self.get_total_atoms(),
                "l1_size": len(self.hot_tier.atoms),
                "l2_size": self.cold_tier.get_total_atoms(),
                "entity_count": len(self.get_entities()),
            }

    # ── EpochDB Native User Profile & Skill Engine Extensions ────────────────

    def remember_user_profile(self, user_id: str, fact_text: str, metadata: Optional[dict] = None) -> str:
        """Stores a long-term dialectic user profile preference or identity fact into EpochDB."""
        meta = metadata.copy() if metadata else {}
        meta["user_id"] = user_id
        meta["is_profile_fact"] = True
        return self.remember(text=fact_text, metadata=meta, memory_type="profile")

    def get_user_profile(self, user_id: str) -> List[Memory]:
        """Retrieves all stored dialectic user profile facts for a given user from EpochDB."""
        return self.query(text=f"user profile {user_id}", k=20, filters={"user_id": user_id}, memory_type="profile")

    def remember_skill(
        self,
        skill_name: str,
        description: str,
        steps: List[dict],
        tool_schema: Optional[dict] = None,
        metadata: Optional[dict] = None,
        skill_id: Optional[str] = None,
        decision_rules: Optional[List[str]] = None,
        triples: Optional[Any] = None,
    ) -> str:
        """Stores a synthesized procedural skill into EpochDB (native memory storage, no .md files!)."""
        meta = metadata.copy() if metadata else {}
        meta["skill_name"] = skill_name
        meta["title"] = meta.get("title") or skill_name
        meta["description"] = description
        meta["steps"] = steps
        meta["decision_rules"] = list(decision_rules or meta.get("decision_rules") or [])
        meta["tool_schema"] = tool_schema or meta.get("tool_schema") or {}
        meta["type"] = "skill"
        if skill_id:
            meta["process_id"] = skill_id
            meta["skill_id"] = skill_id
        if "created_at" not in meta:
            meta["created_at"] = datetime.datetime.utcnow().timestamp()

        step_bits = []
        for i, s in enumerate(steps or []):
            num = s.get("step_num", i + 1)
            action = s.get("action", "")
            details = s.get("details", "")
            bit = f"Step {num}: {action}"
            if details:
                bit += f" — {details}"
            step_bits.append(bit)

        text_payload = f"SKILL [{skill_name}]: {description}\nSteps: " + "; ".join(step_bits)
        if meta["decision_rules"]:
            text_payload += "\nRules: " + "; ".join(meta["decision_rules"])

        skill_triples = triples
        if skill_triples is None:
            skill_triples = [(skill_name, "is_skill", skill_id or skill_name)]
            for i, s in enumerate(steps or []):
                num = s.get("step_num", i + 1)
                action = (s.get("action") or "").replace('"', "").replace("'", "")
                if action:
                    skill_triples.append((skill_id or skill_name, f"has_step_{num}", action))

        return self.remember(
            text=text_payload,
            triples=skill_triples,
            metadata=meta,
            memory_type="skill",
            atom_id=skill_id,
        )

    def get_skill(self, skill_name: str) -> Optional[Memory]:
        """Retrieves a specific procedural skill by name (or skill_id) from EpochDB."""
        needle = (skill_name or "").strip().lower()
        if not needle:
            return None
        with self._internal_lock:
            atom_id = self.hot_tier.skill_index.resolve(needle)
            if atom_id and atom_id not in self.deleted_atom_ids:
                mem = self.get(atom_id)
                if mem and not mem.metadata.get("_deleted"):
                    return mem

            cold_ref = self.cold_tier.resolve_skill_name(needle)
            if cold_ref:
                cold_id, _epoch_id = cold_ref
                if cold_id not in self.deleted_atom_ids:
                    mem = self.get(cold_id)
                    if mem and not mem.metadata.get("_deleted"):
                        return mem

        # Semantic fallback
        skills = self.query(text=skill_name, k=5, filters={"skill_name": skill_name}, memory_type="skill")
        return skills[0] if skills else None

    def list_skills(self) -> List[Memory]:
        """Lists all synthesized procedural skills stored in EpochDB."""
        with self._internal_lock:
            atom_ids = set(self.hot_tier.skill_index.list_skill_ids())
            for atom_id, _epoch_id in self.cold_tier.list_skill_atom_refs():
                if atom_id not in self.hot_tier.atoms:
                    atom_ids.add(atom_id)

            skills: List[Memory] = []
            seen: set = set()
            for atom_id in atom_ids:
                if atom_id in seen or atom_id in self.deleted_atom_ids:
                    continue
                mem = self.get(atom_id)
                if mem is None or mem.metadata.get("_deleted"):
                    continue
                seen.add(atom_id)
                skills.append(mem)

            skills.sort(key=lambda m: m.created_at or 0, reverse=True)
            return skills

    def get_hot_summary_snapshot(self, user_id: Optional[str] = None) -> str:
        """
        Generates a concise hot summary snapshot combining active user profile facts and top skills
        for instant zero-latency system prompt injection into LLMs.
        """
        lines = []
        if user_id:
            profiles = self.get_user_profile(user_id)
            if profiles:
                lines.append("## Dialectic User Profile (EpochDB)")
                for p in profiles[:5]:
                    lines.append(f"- {p.text}")
        
        skills = self.list_skills()
        if skills:
            lines.append("## Synthesized Agent Skills (EpochDB)")
            for s in skills[:5]:
                lines.append(f"- {s.metadata.get('skill_name', 'Skill')}: {s.text[:120]}")

        return "\n".join(lines) if lines else "EpochDB Memory Active."



class AsyncEpochDB:
    """Asynchronous wrapper for EpochDB public facade."""
    def __init__(self, **kwargs):
        self._kwargs = kwargs
        self._db = None

    async def _get_db(self):
        if self._db is None:
            import asyncio
            self._db = await asyncio.to_thread(EpochDB, **self._kwargs)
        return self._db

    def _get_db_sync(self):
        if self._db is None:
            self._db = EpochDB(**self._kwargs)
        return self._db

    @property
    def hot_tier(self):
        return self._get_db_sync().hot_tier

    @property
    def wal(self):
        return self._get_db_sync().wal

    @property
    def cold_tier(self):
        return self._get_db_sync().cold_tier

    @property
    def kg_manager(self):
        return self._get_db_sync().kg_manager

    @property
    def dim(self) -> int:
        return self._get_db_sync().dim

    @property
    def parquet_compression(self) -> str:
        return self._get_db_sync().parquet_compression

    @parquet_compression.setter
    def parquet_compression(self, value: str):
        self._get_db_sync().parquet_compression = value

    @property
    def parquet_compression_level(self) -> Optional[int]:
        return self._get_db_sync().parquet_compression_level

    @parquet_compression_level.setter
    def parquet_compression_level(self, value: Optional[int]):
        self._get_db_sync().parquet_compression_level = value

    @property
    def wal_use_uring(self) -> bool:
        return self._get_db_sync().wal_use_uring

    @property
    def _model_name(self) -> Optional[str]:
        return self._get_db_sync()._model_name

    def _get_embedder(self):
        return self._get_db_sync()._get_embedder()

    async def __aenter__(self):
        self._db = await self._get_db()
        return self

    async def query_sql(self, sql: str) -> List[Dict[str, Any]]:
        import asyncio
        db = await self._get_db()
        return await asyncio.to_thread(db.query_sql, sql)

    async def __aexit__(self, exc_type, exc_val, exc_tb):
        import asyncio
        if self._db:
            await asyncio.to_thread(self._db.close)
            self._db = None

    async def remember(
        self,
        text: str,
        triples: Optional[Any] = None,
        metadata: Optional[dict] = None,
        memory_type: Optional[str] = None,
        atom_id: Optional[str] = None,
    ) -> str:
        if isinstance(triples, dict) and metadata is None:
            metadata = triples
            triples = None
        import asyncio
        db = await self._get_db()
        return await asyncio.to_thread(db.remember, text, triples, metadata, memory_type, atom_id)

    async def propose(
        self,
        text: str,
        metadata: Optional[dict] = None,
        triples: Optional[Any] = None,
    ) -> Dict[str, Any]:
        if isinstance(triples, dict) and metadata is None:
            metadata = triples
            triples = None
        import asyncio
        db = await self._get_db()
        return await asyncio.to_thread(db.propose, text, metadata, triples)

    async def analyze(self, text: str) -> List[Tuple[str, str, str]]:
        import asyncio
        db = await self._get_db()
        return await asyncio.to_thread(db.analyze, text)

    async def set_extraction_model(self, model_id: Optional[str]) -> None:
        import asyncio
        db = await self._get_db()
        await asyncio.to_thread(db.set_extraction_model, model_id)

    async def wait_for_extractions(self, timeout: Optional[float] = None) -> None:
        import asyncio
        db = await self._get_db()
        await asyncio.to_thread(db.wait_for_extractions, timeout)

    async def pending_extractions(self) -> int:
        import asyncio
        db = await self._get_db()
        return await asyncio.to_thread(db.pending_extractions)

    async def remember_batch(self, items: list) -> List[str]:
        import asyncio
        db = await self._get_db()
        return await asyncio.to_thread(db.remember_batch, items)

    async def get(self, memory_id: str) -> Optional[Memory]:
        import asyncio
        db = await self._get_db()
        return await asyncio.to_thread(db.get, memory_id)

    async def update(self, memory_id: str, text: Optional[str] = None, metadata: Optional[dict] = None):
        import asyncio
        db = await self._get_db()
        await asyncio.to_thread(db.update, memory_id, text, metadata)

    async def delete(self, memory_id: str, hard: bool = False):
        import asyncio
        db = await self._get_db()
        await asyncio.to_thread(db.delete, memory_id, hard)

    async def fork(self, parent_epoch_id: Optional[str] = None) -> str:
        import asyncio
        db = await self._get_db()
        return await asyncio.to_thread(db.fork, parent_epoch_id)

    async def query(self, text: str, **kwargs) -> List[Memory]:
        import asyncio
        db = await self._get_db()
        return await asyncio.to_thread(db.query, text, **kwargs)

    async def multi_hop(self, text: str, **kwargs) -> List[Memory]:
        import asyncio
        db = await self._get_db()
        return await asyncio.to_thread(db.multi_hop, text, **kwargs)

    async def get_timeline(self, **kwargs) -> List[Memory]:
        import asyncio
        db = await self._get_db()
        return await asyncio.to_thread(db.get_timeline, **kwargs)

    async def extract_entities(self, text: str) -> List[Entity]:
        import asyncio
        db = await self._get_db()
        return await asyncio.to_thread(db.extract_entities, text)

    async def get_entity(self, entity_id: str) -> Entity:
        import asyncio
        db = await self._get_db()
        return await asyncio.to_thread(db.get_entity, entity_id)

    async def entity_graph(self, entity_id: str, depth: int = 2) -> Graph:
        import asyncio
        db = await self._get_db()
        return await asyncio.to_thread(db.entity_graph, entity_id, depth)

    async def compact(self):
        import asyncio
        db = await self._get_db()
        await asyncio.to_thread(db.compact)

    async def stats(self) -> dict:
        import asyncio
        db = await self._get_db()
        return await asyncio.to_thread(db.stats)

    async def remember_user_profile(self, user_id: str, fact_text: str, metadata: Optional[dict] = None) -> str:
        import asyncio
        db = await self._get_db()
        return await asyncio.to_thread(db.remember_user_profile, user_id, fact_text, metadata)

    async def get_user_profile(self, user_id: str) -> List[Memory]:
        import asyncio
        db = await self._get_db()
        return await asyncio.to_thread(db.get_user_profile, user_id)

    async def remember_skill(
        self,
        skill_name: str,
        description: str,
        steps: List[dict],
        tool_schema: Optional[dict] = None,
        metadata: Optional[dict] = None,
        skill_id: Optional[str] = None,
        decision_rules: Optional[List[str]] = None,
        triples: Optional[Any] = None,
    ) -> str:
        import asyncio
        db = await self._get_db()
        return await asyncio.to_thread(
            db.remember_skill,
            skill_name,
            description,
            steps,
            tool_schema,
            metadata,
            skill_id,
            decision_rules,
            triples,
        )

    async def get_skill(self, skill_name: str) -> Optional[Memory]:
        import asyncio
        db = await self._get_db()
        return await asyncio.to_thread(db.get_skill, skill_name)

    async def list_skills(self) -> List[Memory]:
        import asyncio
        db = await self._get_db()
        return await asyncio.to_thread(db.list_skills)

    async def get_hot_summary_snapshot(self, user_id: Optional[str] = None) -> str:
        import asyncio
        db = await self._get_db()
        return await asyncio.to_thread(db.get_hot_summary_snapshot, user_id)


    async def add_memory(self, payload: Any, embedding: np.ndarray, triples: Optional[List[tuple]] = None, atom_id: Optional[str] = None) -> str:
        import asyncio
        db = await self._get_db()
        return await asyncio.to_thread(db.add_memory, payload, embedding, triples, atom_id)

    async def replace_memory(
        self,
        atom_id: str,
        payload: Any,
        embedding: np.ndarray,
        triples: Optional[List[tuple]] = None,
        metadata: Optional[dict] = None,
    ) -> str:
        """Replace an existing atom in-place (durable update for reused atom ids)."""
        import asyncio
        db = await self._get_db()
        return await asyncio.to_thread(
            db.replace_memory, atom_id, payload, embedding, triples or [], metadata
        )

    async def recall(self, query_emb: np.ndarray, top_k: int = 5, expand_hops: int = 1, query_entities: Optional[List[str]] = None, cold_search_mode: Optional[str] = None) -> List[Any]:
        import asyncio
        db = await self._get_db()
        return await asyncio.to_thread(
            db.recall,
            query_emb,
            top_k=top_k,
            expand_hops=expand_hops,
            query_entities=query_entities,
            cold_search_mode=cold_search_mode,
        )

    async def force_checkpoint(self):
        import asyncio
        db = await self._get_db()
        await asyncio.to_thread(db.force_checkpoint)

    async def recall_text(self, query: str, top_k: int = 5, expand_hops: int = 1, query_entities: Optional[List[str]] = None) -> List[Any]:
        import asyncio
        db = await self._get_db()
        return await asyncio.to_thread(db.recall_text, query, top_k, expand_hops, query_entities)

    async def recall_by_entity(self, entity: str) -> List[Any]:
        import asyncio
        db = await self._get_db()
        return await asyncio.to_thread(db.recall_by_entity, entity)

    async def get_total_atoms(self) -> int:
        import asyncio
        db = await self._get_db()
        return await asyncio.to_thread(db.get_total_atoms)

    async def get_entities(self, prefix: Optional[str] = None) -> List[str]:
        import asyncio
        db = await self._get_db()
        return await asyncio.to_thread(db.get_entities, prefix)

    async def close(self):
        import asyncio
        if self._db:
            await asyncio.to_thread(self._db.close)
            self._db = None

    async def flush(self):
        import asyncio
        db = await self._get_db()
        await asyncio.to_thread(db.flush)

