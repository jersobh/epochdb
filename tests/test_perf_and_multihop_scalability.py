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


def test_stopword_bm25_and_isa_type_label_no_false_positive(tmp_path):
    """
    Querying 'how is Jeff Andrade related to BMW?' must NOT hop through generic
    'is_a company' ontology edges or promote an unrelated skill via stopword 'is'.
    """
    db = EpochDB(storage_dir=str(tmp_path / "fp_db"), dim=4, embedding_model=None)
    try:
        e_jeff = np.array([0.9, 0.4, 0.0, 0.0], dtype=np.float32)
        e_jeff /= np.linalg.norm(e_jeff)
        e_rpc = np.array([0.5, 0.85, 0.0, 0.0], dtype=np.float32)
        e_rpc /= np.linalg.norm(e_rpc)
        e_skill = np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float32)

        db.add_memory(
            "Jeff Andrade works at The Retail Performance Company GmbH.",
            e_jeff,
            triples=[
                ("Jeff Andrade", "works_at", "The Retail Performance Company GmbH"),
                ("The Retail Performance Company GmbH", "is_a", "company"),
            ],
        )
        db.add_memory(
            "rpc member of BMW Group.",
            e_rpc,
            triples=[
                ("rpc", "member_of", "BMW Group"),
                ("BMW Group", "is_a", "company"),
            ],
        )
        db.add_memory(
            "git_feature_branch_workflow is skill shard2-skill-abc.",
            e_skill,
            triples=[
                ("git_feature_branch_workflow", "is_skill", "shard2-skill-abc"),
                ("git_feature_branch_workflow", "is_a", "company"),
            ],
        )

        # Query embedding aligned with Jeff/BMW, orthogonal to git skill
        q_emb = np.array([0.8, 0.6, 0.0, 0.0], dtype=np.float32)
        q_emb /= np.linalg.norm(q_emb)
        results = db.recall(
            q_emb,
            top_k=3,
            expand_hops=2,
            query_entities=["Jeff Andrade", "BMW"],
            query_text="how is Jeff Andrade related to BMW?",
        )
        payloads = [r.payload for r in results]
        scores = {r.payload: r.score for r in results}
        assert "Jeff Andrade works at The Retail Performance Company GmbH." in payloads
        assert "rpc member of BMW Group." in payloads
        if "git_feature_branch_workflow is skill shard2-skill-abc." in scores:
            assert (
                scores["rpc member of BMW Group."]
                > scores["git_feature_branch_workflow is skill shard2-skill-abc."]
            )
    finally:
        db.close()


def test_cross_shard_merge_unrelated_shard_never_outranks_relevant_shard(tmp_path):
    """
    Simulates a 2-shard coordinator merge:
    - shard0 holds the real facts about Jeff Andrade / RPC / BMW.
    - shard1 holds only unrelated skills/notes sharing stopwords ('is', 'how', 'to').
    When merged by score, shard0's evidence must strictly outrank shard1's noise.
    """
    shard0 = EpochDB(storage_dir=str(tmp_path / "shard0"), dim=4, embedding_model=None)
    shard1 = EpochDB(storage_dir=str(tmp_path / "shard1"), dim=4, embedding_model=None)
    try:
        e_jeff = np.array([0.92, 0.39, 0.0, 0.0], dtype=np.float32)
        e_rpc = np.array([0.65, 0.76, 0.0, 0.0], dtype=np.float32)
        e_noise1 = np.array([0.0, 0.0, 1.0, 0.0], dtype=np.float32)
        e_noise2 = np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float32)

        shard0.add_memory(
            "Jeff Andrade works at The Retail Performance Company GmbH.",
            e_jeff,
            triples=[("Jeff Andrade", "works_at", "The Retail Performance Company GmbH")],
        )
        shard0.add_memory(
            "rpc member of BMW Group.",
            e_rpc,
            triples=[("rpc", "member_of", "BMW Group")],
        )

        # Unrelated shard with stopword-heavy text ('is', 'how', 'to')
        shard1.add_memory(
            "git_feature_branch_workflow is skill shard2-skill-a62ca3d1.",
            e_noise1,
            triples=[("git_feature_branch_workflow", "is_skill", "shard2-skill-a62ca3d1")],
        )
        shard1.add_memory(
            "how to rebase a feature branch and push to origin main.",
            e_noise2,
            triples=[("git_feature_branch_workflow", "has_step", "rebase")],
        )

        q_emb = np.array([0.8, 0.6, 0.0, 0.0], dtype=np.float32)
        q_emb /= np.linalg.norm(q_emb)
        q_text = "how is Jeff Andrade related to BMW?"

        r0 = shard0.recall(q_emb, top_k=5, expand_hops=2, query_entities=["Jeff Andrade", "BMW"], query_text=q_text)
        r1 = shard1.recall(q_emb, top_k=5, expand_hops=2, query_entities=["Jeff Andrade", "BMW"], query_text=q_text)

        merged = sorted(r0 + r1, key=lambda a: getattr(a, "score", 0.0), reverse=True)
        top2 = [a.payload for a in merged[:2]]
        assert "Jeff Andrade works at The Retail Performance Company GmbH." in top2
        assert "rpc member of BMW Group." in top2
        if r1:
            max_unrelated = max(getattr(a, "score", 0.0) for a in r1)
            min_relevant = min(getattr(a, "score", 0.0) for a in r0)
            assert min_relevant > max_unrelated, (
                f"Relevant shard min score ({min_relevant:.3f}) should beat "
                f"unrelated shard max score ({max_unrelated:.3f})"
            )
    finally:
        shard0.close()
        shard1.close()


def test_ontology_typing_predicates_do_not_bridge_unrelated_entities(tmp_path):
    """
    Typing edges (is_a, instance_of, type_of, has_type, rdf:type) must NOT
    bridge Alice -> person -> Bob or Acme -> organization -> Globex during multi-hop.
    """
    db = EpochDB(storage_dir=str(tmp_path / "onto_db"), dim=4, embedding_model=None)
    try:
        e_alice = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)
        e_acme = np.array([0.0, 1.0, 0.0, 0.0], dtype=np.float32)
        e_unrel = np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float32)

        db.add_memory(
            "Alice leads Acme Labs.",
            e_alice,
            triples=[
                ("Alice", "leads", "Acme Labs"),
                ("Alice", "is_a", "person"),
                ("Acme Labs", "instance_of", "organization"),
            ],
        )
        db.add_memory(
            "Acme Labs develops Hyperion Engine.",
            e_acme,
            triples=[
                ("Acme Labs", "develops", "Hyperion Engine"),
                ("Hyperion Engine", "type_of", "technology"),
            ],
        )
        # Unrelated entities that ONLY share generic type labels
        db.add_memory(
            "Bob enjoys hiking in Patagonia.",
            e_unrel,
            triples=[("Bob", "is_a", "person"), ("Patagonia", "has_type", "location")],
        )
        db.add_memory(
            "Globex manufactures umbrellas.",
            e_unrel,
            triples=[("Globex", "rdf:type", "organization")],
        )
        db.add_memory(
            "Rust is a systems programming language.",
            e_unrel,
            triples=[("Rust", "type_of", "technology")],
        )

        results = db.recall(
            e_alice,
            top_k=2,
            expand_hops=2,
            query_entities=["Alice"],
            query_text="What is Alice's lab developing?",
        )
        payloads = [r.payload for r in results]
        assert "Alice leads Acme Labs." in payloads
        assert "Acme Labs develops Hyperion Engine." in payloads
        assert not any("Bob" in p or "Globex" in p or "Rust" in p for p in payloads)
    finally:
        db.close()


def test_cold_tier_keyword_search_ignores_stopword_only_matches(tmp_path):
    """Cold-tier BM25 must not return unrelated archived docs that only match 'how'/'is'/'to'."""
    db = EpochDB(storage_dir=str(tmp_path / "cold_sw_db"), dim=4, embedding_model=None)
    try:
        emb = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)
        db.add_memory("git_feature_branch_workflow is skill shard2-skill-xyz.", emb)
        db.add_memory("how to configure the CI pipeline for staging.", emb)
        db.force_checkpoint()

        hits = db.cold_tier.search_keyword("how is Jeff Andrade related to BMW?", top_k=5)
        assert hits == [], f"Expected no stopword-only cold hits, got {hits}"
    finally:
        db.close()


def test_registered_skills_do_not_hijack_unrelated_factual_queries(tmp_path):
    """Procedural skills must not outrank factual evidence on unrelated entity queries."""
    db = EpochDB(storage_dir=str(tmp_path / "skill_fp_db"), dim=4, embedding_model=None)
    try:
        e_fact = np.array([0.9, 0.4, 0.0, 0.0], dtype=np.float32)
        e_fact /= np.linalg.norm(e_fact)

        db.add_memory(
            "Dr. Chen engineered the Quantum Core module for Project Helios.",
            e_fact,
            triples=[("Dr. Chen", "engineered", "Quantum Core"), ("Project Helios", "uses", "Quantum Core")],
        )
        db.remember_skill(
            skill_name="git_feature_branch_workflow",
            description="Standard workflow to create a branch, rebase, and open a PR.",
            steps=[
                {"step": 1, "action": "Checkout new branch"},
                {"step": 2, "action": "Commit atomic changes"},
                {"step": 3, "action": "Rebase against origin main"},
            ],
        )

        results = db.recall(
            e_fact,
            top_k=2,
            expand_hops=1,
            query_entities=["Dr. Chen", "Project Helios"],
            query_text="how is Dr. Chen related to Project Helios?",
        )
        assert results
        assert "Dr. Chen" in str(results[0].payload)
        assert "git_feature_branch_workflow" not in str(results[0].payload)
    finally:
        db.close()


def test_local_fact_extractor_filters_conversational_sentence_starters(tmp_path):
    """LocalFactExtractor must not create hub entities from 'Yeah', 'Well', 'Sure', 'Thanks'."""
    from epochdb.core.fact_extractor import LocalFactExtractor

    ext = LocalFactExtractor()
    triples = ext.extract("Yeah, Well actually Alice leads Project Helios in New York. Thanks!")
    entities = {s for s, _, _ in triples} | {o for _, _, o in triples}
    for junk in ("Yeah", "Well", "Thanks"):
        assert junk not in entities, f"Stopword '{junk}' leaked into extracted triples: {triples}"
    assert "Alice" in entities
    assert "Project Helios" in entities or "Helios" in entities
    assert "New York" in entities or "York" in entities


def test_multilingual_keyword_index_no_stopword_false_positives_and_accent_folding():
    """Language-agnostic BM25 must reject function-word-only hits in PT/DE/ES/FR and fold accents."""
    idx = KeywordIndex()
    # Unrelated docs containing only short function words in PT, DE, ES, FR
    idx.index("pt_noise", "o sistema de log em tempo real é usado com docker")
    idx.index("de_noise", "das ist ein guter weg mit dem zug zu fahren")
    idx.index("es_noise", "el servidor en la nube de pruebas")
    # Relevant docs with and without diacritics
    idx.index("pt_match", "Jeff Andrade tem relacao comercial com o grupo BMW em Sao Paulo.")
    idx.index("de_match", "Jeff Andrade arbeitet in Munchen fur die BMW Group.")
    idx.index("es_match", "Maria trabaja en Paris como arquitecta.")
    idx.index("short_ai", "AI systems require careful evaluation.")
    idx.index("short_cat", "The cat slept on the warm keyboard.")

    pt_hits = [aid for aid, _ in idx.search("Como o Jeff Andrade está relacionado à BMW?", top_k=5)]
    assert "pt_match" in pt_hits
    assert "pt_noise" not in pt_hits
    assert "de_noise" not in pt_hits
    assert "es_noise" not in pt_hits

    # Accent folding: 'relação' matches 'relacao' and 'München' matches 'Munchen'
    accent_pt = [aid for aid, _ in idx.search("qual a relação de São Paulo?", top_k=5)]
    assert accent_pt and accent_pt[0] == "pt_match"

    de_hits = [aid for aid, _ in idx.search("Wie ist Jeff Andrade mit BMW in München verbunden?", top_k=5)]
    assert de_hits and de_hits[0] == "de_match"
    assert "de_noise" not in de_hits

    es_hits = [aid for aid, _ in idx.search("¿Dónde trabaja María en París?", top_k=5)]
    assert es_hits and es_hits[0] == "es_match"
    assert "es_noise" not in es_hits

    # Short single-word / acronym queries must still match
    assert [aid for aid, _ in idx.search("AI", top_k=5)] == ["short_ai"]
    assert [aid for aid, _ in idx.search("cat", top_k=5)] == ["short_cat"]


def test_multilingual_cold_tier_keyword_search(tmp_path):
    """Cold-tier BM25 must apply the same language-agnostic weighting & accent folding."""
    db = EpochDB(storage_dir=str(tmp_path / "cold_ml_db"), dim=4, embedding_model=None)
    try:
        emb = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)
        db.add_memory("das ist ein workflow mit git und ci.", emb)
        db.add_memory("o fluxo de deploy em staging é automatizado.", emb)
        db.add_memory("Jeff Andrade trabalha em Munchen com a BMW Group.", emb)
        db.force_checkpoint()

        # Unrelated German query where only 'ist'/'mit' appear in noise doc
        hits_de = db.cold_tier.search_keyword("Wie ist Lukas mit Siemens verbunden?", top_k=5)
        assert hits_de == [], f"Expected no DE stopword-only cold hits, got {hits_de}"

        # Unrelated Portuguese query where only 'o'/'de'/'em'/'é' appear in noise doc
        hits_pt = db.cold_tier.search_keyword("Qual é o endereço de Lucas em Curitiba?", top_k=5)
        assert hits_pt == [], f"Expected no PT stopword-only cold hits, got {hits_pt}"

        # Matching accented query finds unaccented cold doc
        hits_match = db.cold_tier.search_keyword("Como o Jeff Andrade está ligado à BMW em München?", top_k=5)
        assert len(hits_match) == 1
        assert "BMW Group" in str(hits_match[0][0].payload)
    finally:
        db.close()
