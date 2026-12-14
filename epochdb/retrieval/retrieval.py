import concurrent.futures
import logging
import math
import re
import threading
from dataclasses import replace
from typing import List, Dict, Set, Optional, Any, Tuple, Callable

import numpy as np

from epochdb.core.atom import UnifiedMemoryAtom, PayloadType, SeriesPoint
from epochdb.core.units import UnitRegistry
from epochdb.retrieval.epoch_probe import (
    DEFAULT_CENTROID_PROBES,
    DEFAULT_COLD_SEARCH_MODE,
    DEFAULT_RECENCY_EPOCHS,
    DEFAULT_TOPIC_LOCK_FETCH_CAP,
    EpochProbePlan,
    plan_epoch_search,
)
from epochdb.retrieval.quantitative_index import ScalarIndex
from epochdb.retrieval.precision_rerank import (
    content_tokens,
    lexical_precision,
    rerank as precision_rerank,
)
from epochdb.retrieval.query_decompose import decompose_query, focus_query

logger = logging.getLogger(__name__)

_FILTER_OPS = frozenset({"$eq", "$ne", "$in", "$nin", "$gt", "$gte", "$lt", "$lte"})
_ORDERED_FILTER_OPS = frozenset({"$gt", "$gte", "$lt", "$lte"})
_COLLECTION_FILTER_OPS = frozenset({"$in", "$nin"})
# Ontology/typing edges annotate entity types ("BMW is_a company") rather than
# forming relational bridges between unrelated entities.
_TYPING_PREDICATES = frozenset({"is_a", "instance_of", "type_of", "has_type", "rdf:type"})
_GENERIC_TYPE_LABELS = frozenset(
    {
        "person", "organization", "company", "location", "product", "concept",
        "event", "role", "technology", "topic", "entity", "object", "thing",
    }
)


def _validate_filters(filters: Optional[Dict[str, Any]]) -> None:
    """Raise ValueError for unsupported filter operators or operand shapes."""
    if not filters:
        return
    for key, spec in filters.items():
        if not isinstance(spec, dict):
            continue
        for op, val in spec.items():
            if op not in _FILTER_OPS:
                raise ValueError(
                    f"Unsupported filter operator {op!r} for key {key!r}; "
                    f"expected one of {sorted(_FILTER_OPS)}"
                )
            if op in _COLLECTION_FILTER_OPS and not isinstance(val, (list, tuple, set)):
                raise ValueError(
                    f"Filter operator {op} for key {key!r} requires a list, tuple, or set"
                )


def _mmr_select(
    ranked: List[Tuple[Any, float]],
    top_k: int,
    relevance_lambda: float = 0.7,
) -> List[Tuple[Any, float]]:
    """
    Maximal Marginal Relevance over already-scored candidates.

    Relevance = precision score; diversity = Jaccard distance of content tokens.
    Keeps small top_k from being filled by near-duplicate turns.
    """
    if not ranked or top_k <= 0:
        return []
    if len(ranked) <= top_k:
        return list(ranked)

    token_cache: Dict[int, set] = {}

    def toks(atom) -> set:
        key = id(atom)
        if key not in token_cache:
            token_cache[key] = set(content_tokens(str(getattr(atom, "payload", atom))))
        return token_cache[key]

    def jaccard_sim(a, b) -> float:
        ta, tb = toks(a), toks(b)
        if not ta or not tb:
            return 0.0
        inter = len(ta & tb)
        return inter / len(ta | tb) if inter else 0.0

    selected: List[Tuple[Any, float]] = []
    remaining = list(ranked)
    while remaining and len(selected) < top_k:
        best_i = 0
        best_val = float("-inf")
        for i, (atom, rel) in enumerate(remaining):
            if not selected:
                val = rel
            else:
                max_sim = max(jaccard_sim(atom, s[0]) for s in selected)
                val = relevance_lambda * rel - (1.0 - relevance_lambda) * max_sim
            if val > best_val:
                best_val = val
                best_i = i
        selected.append(remaining.pop(best_i))
    return selected


class RetrievalManager:
    """Multi-stage retrieval with Global KG and persistent access-count tracking."""

    def __init__(
        self,
        hot_tier: "HotTier",
        cold_tier: "ColdTier",
        kg_manager: "KGManager",
    ):
        self.hot_tier = hot_tier
        self.cold_tier = cold_tier
        self.kg_manager = kg_manager
        self.unit_registry = UnitRegistry()

        self.cold_search_mode = DEFAULT_COLD_SEARCH_MODE
        self.recency_epochs = DEFAULT_RECENCY_EPOCHS
        self.centroid_probes = DEFAULT_CENTROID_PROBES
        self.topic_lock_fetch_cap = DEFAULT_TOPIC_LOCK_FETCH_CAP
        self.last_probe_plan: Optional[EpochProbePlan] = None
        self._search_pool: Optional[concurrent.futures.ThreadPoolExecutor] = None
        self._search_pool_lock = threading.Lock()

        # Track access-count increments for cold-tier atoms in memory.
        # These are applied on top of the stored access_count when an atom
        # is loaded from Parquet. Cleared on engine close (not persisted across
        # process restarts — acceptable since counts are a ranking signal only).
        self._access_deltas: Dict[str, int] = {}

    def close(self) -> None:
        pool = self._search_pool
        self._search_pool = None
        if pool is not None:
            pool.shutdown(wait=False)

    def _get_search_pool(self) -> concurrent.futures.ThreadPoolExecutor:
        with self._search_pool_lock:
            if self._search_pool is None:
                self._search_pool = concurrent.futures.ThreadPoolExecutor(
                    max_workers=8,
                    thread_name_prefix="epochdb-cold",
                )
            return self._search_pool

    def plan_cold_search(
        self,
        query_emb: np.ndarray,
        query_entities: Optional[Set[str]] = None,
        cold_search_mode: Optional[str] = None,
    ) -> EpochProbePlan:
        """Public probe planner (also used by tests / benchmarks)."""
        entity_epochs = []
        if query_entities:
            entity_epochs = self.kg_manager.get_epochs_for_entities(list(query_entities))
        return plan_epoch_search(
            self.cold_tier,
            query_emb,
            entity_epochs=entity_epochs,
            mode=cold_search_mode or self.cold_search_mode,
            recency_k=self.recency_epochs,
            centroid_k=self.centroid_probes,
        )

    def _seed_entity_candidates(
        self,
        query_entities: Set[str],
        query_emb: np.ndarray,
        add_candidate: Callable[..., None],
        candidates: Dict[str, tuple],
        q_norm: Optional[float] = None,
    ) -> None:
        if not query_entities:
            return
        fetch_cap = self.topic_lock_fetch_cap
        limit = fetch_cap if fetch_cap and fetch_cap > 0 else None
        if q_norm is None:
            q_norm = float(np.linalg.norm(query_emb))
        has_q = q_norm > 1e-10
        q_len = len(query_emb)

        # Batch fetch associations for all query entities in a single SQLite call
        assoc_map = self.kg_manager.get_associations_batch_limited(
            list(query_entities), limit_per_entity=limit
        )
        epoch_to_atom_ids: Dict[str, Set[str]] = {}
        hot_ids: Set[str] = set()
        for associations in assoc_map.values():
            for a_id, ep_id in associations:
                if a_id in candidates:
                    continue
                if a_id in self.hot_tier.atoms:
                    hot_ids.add(a_id)
                else:
                    epoch_to_atom_ids.setdefault(ep_id, set()).add(a_id)

        for a_id in hot_ids:
            a = self.hot_tier.atoms[a_id]
            sim = 0.0
            if has_q and len(a.embedding) == q_len:
                en = float(np.linalg.norm(a.embedding))
                if en > 1e-10:
                    sim = float(np.dot(a.embedding, query_emb)) / (en * q_norm)
            add_candidate(a, sim)

        if epoch_to_atom_ids:
            if len(epoch_to_atom_ids) == 1:
                ep_id, a_ids = next(iter(epoch_to_atom_ids.items()))
                cold_batches = [self.cold_tier.load_atom_metadata(ep_id, list(a_ids))]
            else:
                pool = self._get_search_pool()
                futs = [
                    pool.submit(self.cold_tier.load_atom_metadata, ep_id, list(a_ids))
                    for ep_id, a_ids in epoch_to_atom_ids.items()
                ]
                cold_batches = []
                for fut in concurrent.futures.as_completed(futs):
                    try:
                        cold_batches.append(fut.result())
                    except Exception as e:
                        logger.error(f"Entity seeding cold load failed: {e}")

            for atoms in cold_batches:
                for a in atoms:
                    sim = 0.0
                    if has_q and len(a.embedding) == q_len:
                        en = float(np.linalg.norm(a.embedding))
                        if en > 1e-10:
                            sim = float(np.dot(a.embedding, query_emb)) / (en * q_norm)
                    a.access_count += self._access_deltas.get(a.id, 0)
                    add_candidate(a, sim)

    def _bootstrap_entities_from_hits(
        self,
        hits: List[tuple],
        query_emb: np.ndarray,
        query_entities: Set[str],
        min_score: float = 0.5,
        max_hits: int = 2,
        max_hub_degree: int = 250,
    ) -> Set[str]:
        """Add subject/object entities from the strongest semantic hits (skipping mega-hubs)."""
        added: Set[str] = set()
        if query_entities:
            return added
        ranked = sorted(hits, key=lambda x: x[1], reverse=True)
        candidate_ents: List[str] = []
        seen_cands: Set[str] = set()
        for atom, score in ranked[:max_hits]:
            if score <= min_score:
                continue
            for s, p, o in atom.triples:
                p_l = str(p).lower()
                if s and s not in query_entities and s not in seen_cands and str(s).lower() not in _GENERIC_TYPE_LABELS:
                    seen_cands.add(s)
                    candidate_ents.append(s)
                if (
                    o
                    and p_l not in _TYPING_PREDICATES
                    and o not in query_entities
                    and o not in seen_cands
                    and str(o).lower() not in _GENERIC_TYPE_LABELS
                ):
                    seen_cands.add(o)
                    candidate_ents.append(o)
        if not candidate_ents:
            return added
        degrees = self.kg_manager.get_entity_degrees_batch(candidate_ents)
        for ent in candidate_ents:
            if degrees.get(ent, 0) <= max_hub_degree:
                query_entities.add(ent)
                added.add(ent)
        return added

    def _fetch_atom_by_id(self, atom_id: str, epoch_id: str) -> UnifiedMemoryAtom:
        # Check Hot Tier first.
        if atom_id in self.hot_tier.atoms:
            return self.hot_tier.atoms[atom_id]

        # Check Cold Tier using targeted metadata lookup
        atoms = self.cold_tier.load_atom_metadata(epoch_id, [atom_id])
        if atoms:
            a = atoms[0]
            # Apply any in-memory access delta accumulated since last checkpoint.
            a.access_count += self._access_deltas.get(atom_id, 0)
            return a
        return None

    def query_range(self, field: str, min_val: float, max_val: float, unit: Optional[str] = None, fork_id: Optional[str] = None) -> List[UnifiedMemoryAtom]:
        """Range query over scalars with interval arithmetic and unit normalization."""
        q_min, q_max = min_val, max_val
        if unit:
            # Normalize query bounds to base unit if necessary
            if field in self.hot_tier.quant_index.scalar_indices:
                base_unit = self.hot_tier.quant_index.scalar_indices[field].base_unit
                if not self.unit_registry.compatible(unit, base_unit):
                    raise ValueError(
                        f"Dimensional mismatch: query unit '{unit}' is incompatible "
                        f"with field '{field}' base unit '{base_unit}'"
                    )
                q_min = self.unit_registry.convert(min_val, unit, base_unit)
                q_max = self.unit_registry.convert(max_val, unit, base_unit)
        
        # 1. Hot Tier Query
        atom_ids = self.hot_tier.quant_index.scalar_indices.get(field, ScalarIndex("")).query_overlap(q_min, q_max)
        
        # 2. Fork Overlay (Shadow Values)
        if fork_id:
            fork_hits = self.hot_tier.quant_index.fork_manager.query_overlap(fork_id, field, q_min, q_max)
            atom_ids = list(set(atom_ids + fork_hits))

        results = []
        for aid in atom_ids:
            atom = self.hot_tier.atoms.get(aid)
            if not atom:
                # Fallback to cold tier search (simplified)
                pass
            
            if atom:
                if unit and atom.payload_type == PayloadType.SCALAR:
                    if not self.unit_registry.compatible(atom.payload.unit, unit):
                        continue
                results.append(atom)
        return results

    def query_temporal(self, atom_id: str, timestamp: float, fork_id: Optional[str] = None) -> Optional[Dict[str, float]]:
        """Interpolate series value and propagate uncertainty via RSS."""
        atom = self._fetch_atom_by_id(atom_id, "active")
        if not atom or atom.payload_type != PayloadType.SERIES:
            return None
        
        points = atom.payload.points
        if fork_id:
            points = self.hot_tier.quant_index.fork_manager.resolve_series_points(
                fork_id, atom.triples[0][0], atom.triples[0][1], points
            )
        
        points = sorted(points, key=lambda p: p.timestamp)
        if not points: return None

        if timestamp <= points[0].timestamp: 
            return {"value": points[0].value, "uncertainty": max(points[0].uncertainty_low, points[0].uncertainty_high)}
        if timestamp >= points[-1].timestamp: 
            return {"value": points[-1].value, "uncertainty": max(points[-1].uncertainty_low, points[-1].uncertainty_high)}

        for i in range(len(points) - 1):
            p1, p2 = points[i], points[i+1]
            if p1.timestamp <= timestamp <= p2.timestamp:
                t_total = p2.timestamp - p1.timestamp
                w2 = (timestamp - p1.timestamp) / t_total
                w1 = 1.0 - w2
                val = w1 * p1.value + w2 * p2.value
                u1 = max(p1.uncertainty_low, p1.uncertainty_high)
                u2 = max(p2.uncertainty_low, p2.uncertainty_high)
                uncertainty = np.sqrt((w1 * u1)**2 + (w2 * u2)**2)
                return {"value": float(val), "uncertainty": float(uncertainty)}
        return None

    def query_aggregate(self, atom_id: str, window: str, t_start: float, t_end: float) -> List[SeriesPoint]:
        """Hit pre-materialized aggregated views."""
        return self.hot_tier.quant_index.series_index.query_aggregate(atom_id, window, t_start, t_end)

    def check_feasibility(self, constraint_ids: List[str], state: Dict[str, float], fork_id: Optional[str] = None) -> bool:
        """Check if a set of constraints is feasible against a given state, including fork state."""
        constraints = []
        merged_state = state.copy()
        
        # Inject fork shadow values into state
        if fork_id and fork_id in self.hot_tier.quant_index.fork_manager.shadow_scalars:
            for field, shadow_atoms in self.hot_tier.quant_index.fork_manager.shadow_scalars[fork_id].items():
                if shadow_atoms:
                    # Take the latest shadow value by timestamp
                    latest = max(shadow_atoms.items(), key=lambda x: x[1][3])
                    merged_state[field] = latest[1][0]  # the value

        for cid in constraint_ids:
            atom = self._fetch_atom_by_id(cid, "active")
            if atom and atom.payload_type == PayloadType.CONSTRAINT:
                constraints.append(atom.payload)
        
        return self.hot_tier.quant_index.constraint_checker.check_feasibility(
            constraints, merged_state, index_manager=self.hot_tier.quant_index
        )

    def _is_search_eligible(
        self,
        atom: Optional[UnifiedMemoryAtom],
        filters: Optional[Dict[str, Any]],
    ) -> bool:
        """True when an atom should participate in filtered/soft-delete-aware search."""
        if atom is None:
            return False
        if atom.metadata.get("_deleted"):
            return False
        if filters and not self.match_filters(atom.metadata, filters):
            return False
        return True

    def search(
        self,
        query_emb: np.ndarray,
        top_k: int = 5,
        expand_hops: int = 1,
        query_entities: List[str] = None,
        payload_type: Optional[PayloadType] = None,
        fork_id: Optional[str] = None,
        filters: Optional[Dict[str, Any]] = None,
        context_window: int = 0,
        cold_search_mode: Optional[str] = None,
        query_text: Optional[str] = None,
    ) -> List[UnifiedMemoryAtom]:
        _validate_filters(filters)
        query_entities = set(query_entities) if query_entities else set()
        # Freeze the original query intent before graph expansion contaminates it.
        # get_topic_boost MUST score against this, not the expanded set.
        original_query_entities = frozenset(query_entities)
        # Candidates: {atom_id: (atom, dense_cosine_similarity)}
        candidates: Dict[str, tuple] = {}
        q_norm = float(np.linalg.norm(query_emb))
        has_q = q_norm > 1e-10
        q_len = len(query_emb)

        def _cos_sim(emb: Optional[np.ndarray]) -> float:
            if not has_q or emb is None or len(emb) != q_len:
                return 0.0
            en = float(np.linalg.norm(emb))
            return (float(np.dot(emb, query_emb)) / (en * q_norm)) if en > 1e-10 else 0.0

        def add_candidate(atom: UnifiedMemoryAtom, score: float, is_dense: bool = True):
            existing = candidates.get(atom.id)
            if existing is not None:
                existing_atom, existing_score = existing
                # Upgrade an embedding-less cold keyword hit when a full atom arrives
                if len(existing_atom.embedding) == 0 and len(atom.embedding) > 0:
                    candidates[atom.id] = (atom, score if is_dense else existing_score)
                    return
                if atom.created_at > existing_atom.created_at:
                    candidates[atom.id] = (atom, score if is_dense else existing_score)
                elif is_dense and score > existing_score:
                    candidates[atom.id] = (existing_atom, score)
                return
            candidates[atom.id] = (atom, score if is_dense else 0.0)

        # --- Quantitative Intent Extraction ---
        # "high power usage" -> (field="power_usage", op=">", threshold=learned/heuristic)
        quant_intent = self._extract_quant_intent(original_query_entities)

        # --- 1. Semantic Hook: Hot Tier ---
        # We fetch a larger pool to allow RRF and Topic Locking to function.
        cand_k = max(top_k * 10, 100)
        hot_scored = self.hot_tier.query_vector_with_scores(query_emb, top_k=cand_k)
        for atom, score in hot_scored:
            add_candidate(atom, float(score), is_dense=True)

        # --- Semantic Bootstrapping (hot, then later cold if still empty) ---
        self._bootstrap_entities_from_hits(hot_scored, query_emb, query_entities)

        # --- 1a. Entity Hook: Global KG Seeding ---
        if query_entities:
            self._seed_entity_candidates(
                query_entities, query_emb, add_candidate, candidates, q_norm=q_norm
            )

        # --- 1a2. Keyword Hook: Hot + probed cold tiers (BM25 / lexical overlap) ---
        # Multi-query BM25: decompose "Given X, what Y". Scores are *normalized
        # per subquery* before taking max — otherwise a long ask (BM25=12)
        # drowns a short preference clause (BM25=8) that holds the evidence.
        keyword_scores: Dict[str, float] = {}
        # One BM25 winner per subquery facet (multi-intent asks).
        facet_winners: List[str] = []
        full_query_hot_top2: Set[str] = set()
        keyword_queries: List[str] = []
        if query_text and query_text.strip():
            keyword_queries = decompose_query(query_text)
            for q_idx, q_part in enumerate(keyword_queries):
                hits = self.hot_tier.keyword_index.search(
                    q_part, top_k=max(cand_k, 64)
                )
                if q_idx == 0 and hits:
                    full_query_hot_top2 = {aid for aid, _ in hits[:2]}
                peak = hits[0][1] if hits else 0.0
                norm_denom = max(peak, 2.5)
                winner_picked = False
                for atom_id, score in hits:
                    atom = self.hot_tier.atoms.get(atom_id)
                    if atom is None:
                        continue
                    if (
                        not winner_picked
                        and peak >= 1.0
                        and atom_id not in facet_winners
                        and self._is_search_eligible(atom, filters)
                    ):
                        facet_winners.append(atom_id)
                        winner_picked = True
                    norm = float(score) / norm_denom if norm_denom > 1e-9 else 0.0
                    if norm > keyword_scores.get(atom_id, 0.0):
                        keyword_scores[atom_id] = norm
                    if atom_id not in candidates:
                        add_candidate(atom, _cos_sim(atom.embedding), is_dense=True)

        # --- 1b. Semantic Hook: Cold Tier (probed epochs, not a full broadcast) ---
        plan = self.plan_cold_search(
            query_emb,
            query_entities=query_entities,
            cold_search_mode=cold_search_mode,
        )
        self.last_probe_plan = plan
        epochs = plan.epochs

        if epochs:
            pool = self._get_search_pool()
            future_to_epoch = {
                pool.submit(self.cold_tier.search_epoch, epoch, query_emb, cand_k): epoch
                for epoch in epochs
            }
            for future in concurrent.futures.as_completed(future_to_epoch):
                try:
                    cold_hits = future.result()
                    for atom in cold_hits:
                        if len(atom.embedding) != q_len:
                            continue
                        sim = _cos_sim(atom.embedding)
                        atom.access_count += self._access_deltas.get(atom.id, 0)
                        add_candidate(atom, sim, is_dense=True)
                except Exception as e:
                    logger.error(f"Search failed for epoch {future_to_epoch[future]}: {e}")

        if keyword_queries:
            kw_epochs = epochs if epochs else self.cold_tier.get_all_epochs()
            for q_part in keyword_queries:
                hits = self.cold_tier.search_keyword(
                    q_part, epochs=kw_epochs, top_k=max(cand_k, 64)
                )
                peak = hits[0][1] if hits else 0.0
                norm_denom = max(peak, 2.5)
                winner_picked = False
                for atom, score in hits:
                    if (
                        not winner_picked
                        and peak >= 1.0
                        and atom.id not in facet_winners
                        and self._is_search_eligible(atom, filters)
                    ):
                        facet_winners.append(atom.id)
                        winner_picked = True
                    norm = float(score) / norm_denom if norm_denom > 1e-9 else 0.0
                    if norm > keyword_scores.get(atom.id, 0.0):
                        keyword_scores[atom.id] = norm
                    if atom.id not in candidates:
                        atom.access_count += self._access_deltas.get(atom.id, 0)
                        add_candidate(atom, 0.0, is_dense=False)

        # After a flush the hot tier is empty; bootstrap from probed cold hits
        # and seed any newly discovered entities without re-scanning every epoch.
        if not original_query_entities:
            added = self._bootstrap_entities_from_hits(
                list(candidates.values()), query_emb, query_entities
            )
            if added:
                self._seed_entity_candidates(
                    added, query_emb, add_candidate, candidates, q_norm=q_norm
                )

        # --- 2. Scalable Relational Expansion via Global KG (Hub-Aware Beam Search) ---
        hop_scores: Dict[str, float] = {}
        if expand_hops > 0 and candidates:
            beam_width = min(max(top_k * 2, 16), 36)
            max_hub_degree = 250
            max_hop_neighbors = max(top_k * 12, 160)

            def _seed_priority(item: Tuple[str, tuple]) -> float:
                aid, (atom, sim) = item
                kw = keyword_scores.get(aid, 0.0)
                ent_bonus = 0.0
                if original_query_entities and atom.triples:
                    for s, _, o in atom.triples:
                        if s in original_query_entities or o in original_query_entities:
                            ent_bonus = 0.35
                            break
                return max(float(sim), kw) + ent_bonus

            sorted_candidates = sorted(
                candidates.items(), key=_seed_priority, reverse=True
            )
            expansion_set: Set[str] = set()
            for aid, (atom, sim) in sorted_candidates[:beam_width]:
                expansion_set.add(aid)
                hop_scores[aid] = max(float(sim), keyword_scores.get(aid, 0.0), 0.25)

            visited_atoms: Set[str] = set()
            visited_entities: Set[str] = set()

            for hop_idx in range(1, expand_hops + 1):
                if not expansion_set:
                    break
                decay = 0.78 ** hop_idx
                per_entity_cap = 36 if hop_idx == 1 else 24

                # Gather unvisited entities from the current frontier
                entities_to_expand: Set[str] = set()
                atom_entities_map: Dict[str, Set[str]] = {}
                for a_id in expansion_set:
                    if a_id in visited_atoms:
                        continue
                    visited_atoms.add(a_id)
                    atom_data = candidates.get(a_id)
                    if not atom_data:
                        continue
                    atom = atom_data[0]
                    ents: Set[str] = set()
                    for subj, pred, obj in atom.triples:
                        p_l = str(pred).lower()
                        if (
                            subj
                            and subj not in visited_entities
                            and (str(subj).lower() not in _GENERIC_TYPE_LABELS or subj in original_query_entities)
                        ):
                            ents.add(subj)
                        if (
                            obj
                            and p_l not in _TYPING_PREDICATES
                            and obj not in visited_entities
                            and (str(obj).lower() not in _GENERIC_TYPE_LABELS or obj in original_query_entities)
                        ):
                            ents.add(obj)
                    if ents:
                        atom_entities_map[a_id] = ents
                        entities_to_expand.update(ents)

                if not entities_to_expand:
                    break

                # Hub-aware degree filtering (1 batch SQL query)
                ent_list = list(entities_to_expand)
                degrees = self.kg_manager.get_entity_degrees_batch(ent_list)
                filtered_entities = [
                    e for e in ent_list
                    if 0 < degrees.get(e, 0) <= max_hub_degree or e in original_query_entities
                ]
                visited_entities.update(entities_to_expand)
                if not filtered_entities:
                    break

                # Bounded batch association fetch (prevents hub explosion)
                associations_batch = self.kg_manager.get_associations_batch_limited(
                    filtered_entities, limit_per_entity=per_entity_cap
                )

                # Coalesce all missing cold-tier loads across the ENTIRE hop
                missing_by_epoch: Dict[str, Set[str]] = {}
                # neighbor_id -> (best_parent_path_score, bridge_entity)
                discovered_edges: Dict[str, Tuple[float, str]] = {}

                for a_id, ents in atom_entities_map.items():
                    parent_score = hop_scores.get(a_id, 0.3)
                    for ent in ents:
                        associations = associations_batch.get(ent)
                        if not associations:
                            continue
                        deg = degrees.get(ent, 1)
                        idf = 1.0 / math.log2(2.0 + deg)
                        edge_score = parent_score * decay * idf
                        for neighbor_atom_id, epoch_id in associations:
                            if neighbor_atom_id == a_id:
                                continue
                            if neighbor_atom_id in candidates:
                                query_entities.add(ent)
                                if edge_score > hop_scores.get(neighbor_atom_id, 0.0):
                                    hop_scores[neighbor_atom_id] = edge_score
                                continue
                            prev = discovered_edges.get(neighbor_atom_id)
                            if prev is None or edge_score > prev[0]:
                                discovered_edges[neighbor_atom_id] = (edge_score, ent)
                            if neighbor_atom_id not in self.hot_tier.atoms:
                                missing_by_epoch.setdefault(epoch_id, set()).add(neighbor_atom_id)

                if not discovered_edges:
                    break

                # Cap newly materialized neighbors per hop by edge specificity
                if len(discovered_edges) > max_hop_neighbors:
                    top_edges = sorted(
                        discovered_edges.items(), key=lambda x: x[1][0], reverse=True
                    )[:max_hop_neighbors]
                    allowed_ids = {aid for aid, _ in top_edges}
                    discovered_edges = dict(top_edges)
                    missing_by_epoch = {
                        ep: (aids & allowed_ids)
                        for ep, aids in missing_by_epoch.items()
                        if (aids & allowed_ids)
                    }

                loaded_atoms: List[UnifiedMemoryAtom] = []
                for aid in discovered_edges:
                    hot_a = self.hot_tier.atoms.get(aid)
                    if hot_a is not None:
                        loaded_atoms.append(hot_a)

                if missing_by_epoch:
                    if len(missing_by_epoch) == 1:
                        ep_id, aids = next(iter(missing_by_epoch.items()))
                        loaded_atoms.extend(
                            self.cold_tier.load_atom_metadata(ep_id, list(aids))
                        )
                    else:
                        pool = self._get_search_pool()
                        futs = [
                            pool.submit(self.cold_tier.load_atom_metadata, ep_id, list(aids))
                            for ep_id, aids in missing_by_epoch.items()
                        ]
                        for fut in concurrent.futures.as_completed(futs):
                            try:
                                loaded_atoms.extend(fut.result())
                            except Exception as e:
                                logger.error(f"Multi-hop cold batch load failed: {e}")

                new_neighbors: Set[str] = set()
                for n_atom in loaded_atoms:
                    edge_info = discovered_edges.get(n_atom.id)
                    if edge_info is None:
                        continue
                    edge_score, ent = edge_info
                    sim = _cos_sim(n_atom.embedding)
                    if n_atom.id not in self.hot_tier.atoms:
                        n_atom.access_count += self._access_deltas.get(n_atom.id, 0)
                    query_entities.add(ent)
                    new_neighbors.add(n_atom.id)
                    combined_hop = edge_score + 0.45 * max(0.0, sim)
                    if combined_hop > hop_scores.get(n_atom.id, 0.0):
                        hop_scores[n_atom.id] = combined_hop
                    add_candidate(n_atom, sim, is_dense=True)

                # Beam selection for next hop: rank by path score (keeps low-cosine bridges alive!)
                if len(new_neighbors) > beam_width:
                    sorted_neighbors = sorted(
                        new_neighbors,
                        key=lambda aid: hop_scores.get(aid, 0.0),
                        reverse=True,
                    )
                    expansion_set = set(sorted_neighbors[:beam_width])
                else:
                    expansion_set = new_neighbors

        # --- 3. Payload Deduplication ---
        all_candidates = list(candidates.values())
        unique_results = []
        seen_payloads: Set[str] = set()

        for atom, sim in all_candidates:
            if not self._is_search_eligible(atom, filters):
                continue
            payload_key = str(atom.payload)
            if payload_key not in seen_payloads:
                unique_results.append((atom, sim))
                seen_payloads.add(payload_key)

        if not unique_results:
            return []

        # --- 4. 4-Way Fusion with Topic Locking & Supersession ---
        K = 60  # Industry standard for RRF stability

        # 1. Supersession Detection (State-Aware & Typed)
        superseded_ids: Set[str] = set()
        # Sort by (created_at, id) for deterministic recency resolution
        recency_sorted = sorted(unique_results, key=lambda x: (x[0].created_at, x[0].id), reverse=True)
        
        # Track active states per (subject, predicate)
        active_states: Dict[Tuple[str, str], UnifiedMemoryAtom] = {}

        # Associative / typing / biographical edges must never hide distinct episodic memories.
        from epochdb.core.predicates import NON_SUPERSEDING_PREDICATES

        for atom, _ in recency_sorted:
            for s, p, o in atom.triples:
                p_l = str(p).lower()
                if p_l in NON_SUPERSEDING_PREDICATES:
                    continue
                state_key = (str(s).lower(), p_l)

                if state_key in active_states:
                    active_atom = active_states[state_key]

                    # RULE: Scalars supersede if values differ or if newer
                    if atom.payload_type == PayloadType.SCALAR and active_atom.payload_type == PayloadType.SCALAR:
                        if atom.payload.value != active_atom.payload.value:
                            superseded_ids.add(atom.id)
                        else:
                            # Same value, newer one wins
                            pass  # active_atom is already newer due to sort order

                    # RULE: Series APPEND (No supersession here, they merge during materialization)
                    elif atom.payload_type == PayloadType.SERIES and active_atom.payload_type == PayloadType.SERIES:
                        pass

                    # RULE: Constraints evaluate subsumption
                    elif atom.payload_type == PayloadType.CONSTRAINT and active_atom.payload_type == PayloadType.CONSTRAINT:
                        if atom.payload.expression == active_atom.payload.expression:
                            superseded_ids.add(atom.id)

                    # TEXT / mixed: do NOT hard-supersede. Extractors attach many shared
                    # (subject, predicate) edges across unrelated memories; dropping the
                    # older atom nukes recall (e.g. N board cases → << N query hits).
                    # Compaction may still prune intentional text updates by predicate.
                    else:
                        pass
                else:
                    active_states[state_key] = atom

        # 2. Base RRF Ranks (tie-aware: zero-signal atoms share bottom rank instead of arbitrary order)
        n_unique = len(unique_results)
        unique_results.sort(key=lambda x: x[1], reverse=True)
        semantic_ranks = {
            x[0].id: (i if x[1] > 1e-6 else n_unique)
            for i, x in enumerate(unique_results)
        }

        unique_results.sort(key=lambda x: (x[0].created_at, x[0].id), reverse=True)
        recency_ranks = {x[0].id: i for i, x in enumerate(unique_results)}

        def get_overlap(atom: UnifiedMemoryAtom) -> int:
            atom_entities = set()
            for s, _, o in atom.triples:
                atom_entities.add(s)
                atom_entities.add(o)
            return len(query_entities.intersection(atom_entities))

        # If no query entities were found/passed, neutralization is required to prevent 
        # recency-based tie-breaking in RRF.
        if not query_entities:
            entity_ranks = {x[0].id: 0 for x in unique_results}
        else:
            overlaps = {x[0].id: get_overlap(x[0]) for x in unique_results}
            unique_results.sort(key=lambda x: overlaps[x[0].id], reverse=True)
            entity_ranks = {
                x[0].id: (i if overlaps[x[0].id] > 0 else n_unique)
                for i, x in enumerate(unique_results)
            }
        # 3. Quantitative Relevance Rank (The 5th Signal)
        def get_quant_score(atom: UnifiedMemoryAtom) -> float:
            if not quant_intent or atom.payload_type not in [PayloadType.SCALAR, PayloadType.SERIES]:
                return 0.0
            
            field, op, val = quant_intent
            # Check if atom has this field in triples
            has_field = any(p.lower() == field.lower() for _, p, _ in atom.triples)
            if not has_field: return 0.0
            
            atom_val = 0.0
            if atom.payload_type == PayloadType.SCALAR:
                atom_val = atom.payload.value
            elif atom.payload_type == PayloadType.SERIES:
                # Use last value for series relevance
                if atom.payload.points: atom_val = atom.payload.points[-1].value
            
            if op == ">" and atom_val > val: return 1.0
            if op == "<" and atom_val < val: return 1.0
            return 0.0

        unique_results.sort(key=lambda x: get_quant_score(x[0]), reverse=True)
        quant_ranks = {x[0].id: i for i, x in enumerate(unique_results)}

        if keyword_scores:
            unique_results.sort(
                key=lambda x: keyword_scores.get(x[0].id, 0.0), reverse=True
            )
            keyword_ranks = {
                x[0].id: (i if keyword_scores.get(x[0].id, 0.0) > 0.0 else n_unique)
                for i, x in enumerate(unique_results)
            }
        else:
            keyword_ranks = {x[0].id: 0 for x in unique_results}

        # 3. Discrete Topic Lock (Consolidated Saliency)
        # Pre-fetch all original query entity degrees in ONE batch SQL query.
        degree_cache: Dict[str, int] = (
            self.kg_manager.get_entity_degrees_batch(list(original_query_entities))
            if original_query_entities
            else {}
        )
        orig_qe_meta = [
            (qe.lower(), qe.lower()[:4], degree_cache.get(qe, 0) > 10)
            for qe in original_query_entities
        ]

        def get_topic_boost(atom: UnifiedMemoryAtom) -> float:
            if not orig_qe_meta or not atom.triples:
                return 0.0
            boost = 0.0
            # Use original_query_entities — NOT the expansion-contaminated query_entities
            for qe_l, qe_root, is_broad in orig_qe_meta:
                for s, p, o in atom.triples:
                    p_l = p.lower()
                    # 1. Exact Predicate Match (Intent Alignment) - High Signal
                    if qe_l == p_l:
                        boost += 15.0
                        break
                    # 2. Narrow Entity Match (Subject/Object)
                    if not is_broad and (qe_l == str(s).lower() or qe_l == str(o).lower()):
                        boost += 10.0
                        break
                    # 3. Fuzzy/Partial Match - Low Signal
                    if len(qe_root) >= 4 and qe_root in p_l:
                        boost += 5.0
                        break
            return boost

        has_query_text = bool(query_text and query_text.strip())
        kw_w = 3.0 if has_query_text else 1.5
        raw_q_tokens = (
            [t for t in query_text.lower().replace("?", " ").split() if len(t) > 3]
            if has_query_text
            else []
        )
        n_raw_q_tokens = len(raw_q_tokens)

        def multi_rrf_score(atom_id: str, atom: UnifiedMemoryAtom) -> float:
            # 5-Way RRF Fusion + Graph Path Signal
            s_rank = semantic_ranks.get(atom_id, 1000)
            r_rank = recency_ranks.get(atom_id, 1000)
            e_rank = entity_ranks.get(atom_id, 1000)
            k_rank = keyword_ranks.get(atom_id, 1000)

            score = (
                3.0 / (K + s_rank)    # Semantic (3x weight)
                + 1.0 / (K + r_rank)  # Recency
                + 1.0 / (K + e_rank)  # Multi-hop Context
                + 2.0 / (K + quant_ranks.get(atom_id, 1000)) # Quantitative (2x weight)
                + kw_w / (K + k_rank)  # Keyword / BM25
            )

            # Multi-hop relational bridge signal (helps low-cosine chain targets survive)
            h_sc = hop_scores.get(atom_id, 0.0)
            if h_sc > 0.0:
                score += 0.06 * min(h_sc, 1.5)

            # Topic Lock (Precision Booster)
            boost = get_topic_boost(atom)
            score += boost

            # Lexical overlap with the raw query (helps after cold flush when
            # dense neighbors crowd out the exact evidence turn).
            if n_raw_q_tokens:
                payload_l = str(atom.payload).lower()
                hit = sum(1 for t in raw_q_tokens if t in payload_l)
                if hit:
                    score += 0.35 * (hit / n_raw_q_tokens)

            # Supersession (Conflict resolution)
            if atom_id in superseded_ids:
                score *= 0.0001

            return score

        # Pre-calculate RRF priors (candidate generation score).
        scored_results = []
        for atom, sim in unique_results:
            score = multi_rrf_score(atom.id, atom)
            scored_results.append((atom, sim, score))

        # Topic-lock SNR demotion is for entity-centric graph queries.
        # For textual QA it crushes BM25/lexical evidence — skip it then.
        if scored_results and not has_query_text:
            max_score = max(s[2] for s in scored_results)
            threshold = max(15.0, max_score * 0.8)
            has_strong_signal = max_score >= threshold
            if has_strong_signal:
                scored_results = [
                    (a, sim, sc * 0.1 if sc < threshold else sc)
                    for a, sim, sc in scored_results
                ]

        scored_results.sort(key=lambda x: x[2], reverse=True)

        # --- 4b. Precision rerank (wide pool → small top_k) ---
        # Internal pool size is *independent* of returned top_k so asking for
        # 5–10 results gets the same ranking quality as a large-k sweep.
        pool_n = max(128, top_k * 8)
        pool = scored_results[:pool_n]
        if has_query_text and pool:
            focused = focus_query(query_text)
            # Force-include per-subquery BM25 elites into the rerank pool.
            pool_ids = {a.id for a, _, _ in pool}
            pool_list = list(pool)
            rrf_by_id = {a.id: rrf for a, _, rrf in pool}
            for eid in facet_winners:
                if eid in pool_ids or eid in superseded_ids:
                    continue
                cand_entry = candidates.get(eid)
                atom = cand_entry[0] if cand_entry is not None else self.hot_tier.atoms.get(eid)
                if not self._is_search_eligible(atom, filters):
                    continue
                cand_sim = float(cand_entry[1]) if cand_entry is not None else 0.0
                pool_list.append(
                    (
                        atom,
                        cand_sim,
                        float(rrf_by_id.get(eid, 0.0)),
                    )
                )
                pool_ids.add(eid)

            winner_set = set(facet_winners)
            lex_cache: Dict[str, float] = {}
            rerank_in = []
            for atom, dense_sim, rrf_prior in pool_list:
                if atom.id in superseded_ids:
                    continue
                ent_ov = get_overlap(atom)
                bm25 = float(keyword_scores.get(atom.id, 0.0))
                if atom.id in winner_set:
                    bm25 = max(bm25, 1.0)
                rerank_in.append(
                    (atom, float(dense_sim), bm25, ent_ov, float(rrf_prior))
                )
            pre = precision_rerank(
                focused, rerank_in, top_k=max(top_k * 3, 15), lexical_cache=lex_cache
            )
            # Prefer focused-facet winners (skip noisy full-question tops).
            pin_ids = list(facet_winners)
            if len(keyword_queries) > 1 and full_query_hot_top2:
                pin_focused = [x for x in pin_ids if x not in full_query_hot_top2]
                pin_ids = pin_focused or pin_ids

            atom_by_id = {a.id: a for a, *_ in rerank_in}
            score_by_id = {a.id: s for a, s in pre}
            dense_by_id = {a.id: d for a, d, *_ in rerank_in}
            dens_vals = [d for d in dense_by_id.values() if d > 0]
            dens_floor = (
                sorted(dens_vals)[len(dens_vals) // 2] * 0.90
                if dens_vals
                else 0.0
            )

            pinned = []
            seen = set()
            selected_payloads: List[Tuple[str, Set[str]]] = []
            deferred: List[Tuple[UnifiedMemoryAtom, float]] = []

            def _is_near_duplicate(atom: UnifiedMemoryAtom) -> Tuple[bool, str, Set[str]]:
                text_l = str(atom.payload).strip().lower()
                toks = set(content_tokens(text_l))
                for prev_l, prev_toks in selected_payloads:
                    # Substring check catches dual-ingest (turn vs prev+turn window)
                    if len(text_l) >= 24 and len(prev_l) >= 24:
                        if text_l in prev_l or prev_l in text_l:
                            return True, text_l, toks
                    if toks and prev_toks:
                        inter = len(toks & prev_toks)
                        if inter:
                            jac = inter / len(toks | prev_toks)
                            if jac >= 0.65:
                                return True, text_l, toks
                return False, text_l, toks

            # Fixed pin budgets (not scaled by top_k) so small-k recall is stable.
            pin_budget = 2
            for eid in pin_ids:
                atom = atom_by_id.get(eid) or self.hot_tier.atoms.get(eid)
                if (
                    not self._is_search_eligible(atom, filters)
                    or eid in seen
                    or eid in superseded_ids
                ):
                    continue
                dens = float(dense_by_id.get(eid, 0.0))
                lex = lex_cache.get(eid)
                if lex is None:
                    lex = lexical_precision(focused, str(atom.payload))
                if lex < 0.18 and dens < max(dens_floor * 0.85, 0.45):
                    continue
                is_dup, txt_l, toks = _is_near_duplicate(atom)
                # Scale pin bonus by lexical relevance so weak/stopword-only hits
                # on one shard cannot outscore real evidence on another shard.
                pin_bonus = 0.75 if lex >= 0.25 else (0.35 if lex >= 0.12 else 0.10)
                sc = float(score_by_id.get(eid, 1.0)) + pin_bonus
                seen.add(eid)
                if is_dup:
                    deferred.append((atom, sc))
                    continue
                pinned.append((atom, sc))
                selected_payloads.append((txt_l, toks))
                if len(pinned) >= pin_budget:
                    break

            # Dense elites: evidence often sits at dense rank 3–4 behind chitchat.
            # Keep at least 1 slot for precision-reranked rest when top_k >= 3.
            dense_cap = min(3, max(0, top_k - len(pinned) - (1 if top_k >= 3 else 0)))
            dense_ranked = sorted(
                ((a, d) for a, d, *_ in rerank_in if a.id not in seen),
                key=lambda x: x[1],
                reverse=True,
            )
            dense_added = 0
            for atom, dens in dense_ranked:
                if dense_added >= dense_cap:
                    break
                is_dup, txt_l, toks = _is_near_duplicate(atom)
                sc = float(score_by_id.get(atom.id, dens)) + 0.5
                seen.add(atom.id)
                if is_dup:
                    deferred.append((atom, sc))
                    continue
                pinned.append((atom, sc))
                selected_payloads.append((txt_l, toks))
                dense_added += 1

            rest = []
            for atom, sc in pre:
                if atom.id in seen:
                    continue
                is_dup, txt_l, toks = _is_near_duplicate(atom)
                seen.add(atom.id)
                if is_dup:
                    deferred.append((atom, sc))
                    continue
                rest.append((atom, sc))
                selected_payloads.append((txt_l, toks))
                if len(pinned) + len(rest) >= top_k:
                    break

            unique_results = (pinned + rest + deferred)[:top_k]
        else:
            unique_results = [
                (a, sc)
                for a, _, sc in pool
                if a.id not in superseded_ids
            ][:top_k]

        # --- 5. Materialise Results & Update Access Counts ---
        final_atoms = []
        # Merge series points if multiple series atoms for the same entity are present
        merged_series: Dict[Tuple[str, str], UnifiedMemoryAtom] = {}

        for atom, score in unique_results:
            if atom.id in superseded_ids:
                continue
            if not self._is_search_eligible(atom, filters):
                continue
            if len(final_atoms) >= top_k:
                break

            if atom.payload_type == PayloadType.SERIES:
                for s, p, o in atom.triples:
                    key = (str(s).lower(), str(p).lower())
                    if key in merged_series:
                        # Merge points into the existing 'master' atom for this recall result
                        existing = merged_series[key]
                        # Create a new payload with combined points
                        all_points = existing.payload.points + atom.payload.points
                        # Deduplicate by timestamp
                        unique_points = {p.timestamp: p for p in all_points}.values()
                        existing.payload.points = sorted(list(unique_points), key=lambda x: x.timestamp)
                        # We don't add this atom to final_atoms again
                        continue
                    else:
                        merged_series[key] = atom
            
            atom.score = float(score)
            atom.access_count += 1
            # Track delta for cold-tier atoms so subsequent loads reflect it.
            if atom.id not in self.hot_tier.atoms:
                self._access_deltas[atom.id] = (
                    self._access_deltas.get(atom.id, 0) + 1
                )
            final_atoms.append(atom)

        # --- 6. Context Window (Temporal Context Expansion) ---
        if context_window > 0 and final_atoms:
            chrono_cache = {}
            result_atoms = []
            for atom in final_atoms:
                # Attach neighbors on a per-query copy so stored hot-tier metadata
                # is never mutated (and later update()/WAL cannot persist them).
                result_atom = replace(atom, metadata=dict(atom.metadata))
                result_atom.score = getattr(atom, "score", 0.0)
                ns = result_atom.namespace
                if ns not in chrono_cache:
                    all_atoms = list(self.hot_tier.atoms.values())
                    for epoch_id in self.cold_tier.get_all_epochs():
                        try:
                            all_atoms.extend(self.cold_tier.load_epoch(epoch_id))
                        except Exception as e:
                            logger.error(f"Failed to load epoch {epoch_id} for context expansion: {e}")
                    
                    filtered = []
                    seen_ids = set()
                    for a in all_atoms:
                        if a.id in seen_ids:
                            continue
                        if a.metadata.get("_deleted"):
                            continue
                        if filters and not self.match_filters(a.metadata, filters):
                            continue
                        if a.namespace == ns:
                            filtered.append(a)
                            seen_ids.add(a.id)
                    filtered.sort(key=lambda x: x.created_at)
                    chrono_cache[ns] = filtered
                
                ns_atoms = chrono_cache[ns]
                try:
                    idx = next(i for i, a in enumerate(ns_atoms) if a.id == result_atom.id)
                    start_idx = max(0, idx - context_window)
                    end_idx = min(len(ns_atoms), idx + context_window + 1)
                    neighbors = ns_atoms[start_idx:end_idx]
                    
                    neighbor_dicts = []
                    for neighbor in neighbors:
                        payload_str = neighbor.payload if isinstance(neighbor.payload, str) else str(neighbor.payload)
                        meta = {k: v for k, v in neighbor.metadata.items() if k != "context_neighbors"}
                        neighbor_dicts.append({
                            "id": neighbor.id,
                            "payload": payload_str,
                            "created_at": neighbor.created_at,
                            "memory_type": neighbor.memory_type.value if neighbor.memory_type else "general",
                            "metadata": meta
                        })
                    result_atom.metadata["context_neighbors"] = neighbor_dicts
                except StopIteration:
                    pass
                result_atoms.append(result_atom)
            final_atoms = result_atoms

        return final_atoms

    def match_filters(self, metadata: Dict[str, Any], filters: Dict[str, Any]) -> bool:
        if not filters:
            return True
        if not metadata:
            return False
        for k, v in filters.items():
            if k not in metadata:
                return False
            meta_val = metadata[k]
            if isinstance(v, dict):
                for op, val in v.items():
                    if op == "$eq":
                        if meta_val != val: return False
                    elif op == "$ne":
                        if meta_val == val: return False
                    elif op == "$in":
                        if meta_val not in val: return False
                    elif op == "$nin":
                        if meta_val in val: return False
                    elif op in _ORDERED_FILTER_OPS:
                        try:
                            if op == "$gt" and not (meta_val > val):
                                return False
                            if op == "$gte" and not (meta_val >= val):
                                return False
                            if op == "$lt" and not (meta_val < val):
                                return False
                            if op == "$lte" and not (meta_val <= val):
                                return False
                        except TypeError:
                            return False
                    else:
                        raise ValueError(
                            f"Unsupported filter operator {op!r} for key {k!r}"
                        )
            else:
                if meta_val != v:
                    return False
        return True

    def _extract_quant_intent(self, entities: Set[str]) -> Optional[Tuple[str, str, float]]:
        """Heuristic to detect quantitative intent from query entities."""
        # Example: if "temperature" and "high" are in entities
        # This is a placeholder for a more sophisticated LLM-based extraction.
        ent_l = {e.lower() for e in entities}
        if "temperature" in ent_l or "temp" in ent_l:
            field = "temperature"
            if "high" in ent_l: return (field, ">", 25.0)
            if "low" in ent_l: return (field, "<", 15.0)
        
        if "power" in ent_l or "usage" in ent_l:
            field = "power_usage"
            if "high" in ent_l: return (field, ">", 200.0)
        
        return None
