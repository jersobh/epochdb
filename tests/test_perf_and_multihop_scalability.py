"""Tests for search latency optimizations, ColdTier caching, and scalable multi-hop."""

from __future__ import annotations

import numpy as np
import pytest

from epochdb import EpochDB
from epochdb.retrieval.keyword_index import KeywordIndex


def test_keyword_index_o1_avgdl_and_removal():
    idx = KeywordIndex()
    idx.index("a1", "alpha beta beta gamma")
    idx.index("a2", "alpha delta")
    assert len(idx) == 2
    assert pytest.approx(idx._avgdl) == 3.0

    hits = idx.search("beta", top_k=5)
    assert hits and hits[0][0] == "a1"

    idx.remove("a1")
    assert len(idx) == 1
    assert pytest.approx(idx._avgdl) == 2.0
    assert idx.search("beta", top_k=5) == []

    idx.index("a2", "epsilon zeta theta iota")
    assert len(idx) == 1
    assert pytest.approx(idx._avgdl) == 4.0
    assert idx.search("epsilon", top_k=5)[0][0] == "a2"


def test_multihop_hub_resilience_and_deep_chain(tmp_path):
    """A high-degree hub entity must not prevent a 3-hop narrow chain from being found."""
    db = EpochDB(storage_dir=str(tmp_path / "hub_db"), dim=4, embedding_model=None)
    try:
        # 3-hop narrow chain with orthogonal embeddings
        e0 = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)
        e1 = np.array([0.0, 1.0, 0.0, 0.0], dtype=np.float32)
        e2 = np.array([0.0, 0.0, 1.0, 0.0], dtype=np.float32)
        e3 = np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float32)

        db.add_memory(
            "Alice leads Team Aurora in GeneralHub",
            e0,
            triples=[("Alice", "leads", "Team Aurora"), ("Alice", "in", "GeneralHub")],
        )
        db.add_memory(
            "Team Aurora develops Project Helios",
            e1,
            triples=[("Team Aurora", "develops", "Project Helios")],
        )
        db.add_memory(
            "Project Helios relies on Quantum Core",
            e2,
            triples=[("Project Helios", "uses", "Quantum Core")],
        )
        db.add_memory(
            "Quantum Core was built by Dr. Chen",
            e3,
            triples=[("Quantum Core", "built_by", "Dr. Chen")],
        )

        # Flood GeneralHub with 300 distractor atoms (exceeds max_hub_degree=250)
        noise_emb = np.array([0.0, 0.1, 0.1, 0.1], dtype=np.float32)
        noise_emb /= np.linalg.norm(noise_emb)
        batch = [
            {
                "payload": f"GeneralHub routine log entry #{i}",
                "embedding": noise_emb,
                "triples": [("GeneralHub", "logs", f"entry_{i}")],
            }
            for i in range(300)
        ]
        db.add_memory_batch(batch)

        results = db.recall(e0, top_k=10, expand_hops=3, query_entities=["Alice"])
        payloads = [r.payload for r in results]
        assert any("Alice" in p for p in payloads)
        assert any("Dr. Chen" in p for p in payloads), f"Expected Dr. Chen in {payloads}"
    finally:
        db.close()


def test_kg_manager_bounded_batch_and_entity_cache(tmp_path):
    db = EpochDB(storage_dir=str(tmp_path / "kg_db"), dim=4, embedding_model=None)
    try:
        emb = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)
        for i in range(20):
            db.add_memory(
                f"Helios update {i}",
                emb,
                triples=[("Project Helios", "update", f"v{i}")],
            )

        degs = db.kg_manager.get_entity_degrees_batch(["Project Helios", "NonExistent"])
        assert degs["Project Helios"] == 20
        assert degs["NonExistent"] == 0

        limited = db.kg_manager.get_associations_batch_limited(
            ["Project Helios"], limit_per_entity=5
        )
        assert len(limited["Project Helios"]) == 5

        cands = db.kg_manager.get_candidate_entities(["helios"])
        assert "Project Helios" in cands

        db.kg_manager.clear()
        assert db.kg_manager.get_candidate_entities(["helios"]) == []
    finally:
        db.close()


def test_cold_tier_cached_keyword_search_across_epochs(tmp_path):
    db = EpochDB(storage_dir=str(tmp_path / "cold_kw_db"), dim=4, embedding_model=None)
    try:
        emb = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)
        db.add_memory("The secret launch code is Zephyr-99.", emb, triples=[("launch", "code", "Zephyr-99")])
        db.force_checkpoint()
        db.add_memory("Regular status update about coffee.", emb)
        db.force_checkpoint()

        # First call populates cache; second call hits cache
        hits1 = db.cold_tier.search_keyword("Zephyr-99", top_k=5)
        hits2 = db.cold_tier.search_keyword("Zephyr-99", top_k=5)
        assert len(hits1) == 1 and len(hits2) == 1
        assert hits1[0][0].id == hits2[0][0].id
        assert len(hits2[0][0].embedding) == 0
        assert pytest.approx(hits1[0][1]) == hits2[0][1]
    finally:
        db.close()
