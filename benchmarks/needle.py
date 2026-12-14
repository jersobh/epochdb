"""
benchmarks/needle.py — Needle in a Haystack (NIAH)
==================================================
Tests precision@3 in a high-noise environment.
A 'needle' (signal fact) is hidden among a 'haystack' of noise facts.
"""

import logging
from typing import Dict, List, Tuple

logger = logging.getLogger(__name__)

# ── Dataset ────────────────────────────────────────────────────────────────────

SIGNAL_FACTS: List[Tuple[str, List[tuple]]] = [
    ("Alice is the project lead for the classified Project Helios initiative.",
     [("Alice", "leads", "Project Helios")]),
    ("Project Helios has a confirmed budget of 42 million dollars for FY2026.",
     [("Project Helios", "budget_usd_M", "42")]),
    ("Project Helios is headquartered at the secured Neo-Tokyo Data Vault.",
     [("Project Helios", "located_at", "Neo-Tokyo")]),
]

NOISE_FACTS: List[str] = [
    "The engineering team is focusing on refactoring the core API for better performance.",
    "A new security protocol has been implemented across the primary data centers.",
    "Quarterly results show a significant increase in user engagement for the mobile app.",
    "The marketing department is planning a rebranding campaign for the next fiscal year.",
    "Infrastructure maintenance is scheduled for the last weekend of this month.",
    "The human resources department announced new training programmes for all staff.",
    "A new project management tool has been adopted by the product development teams.",
    "Customer feedback suggests that the latest UI update is generally well-received.",
    "The research team published a paper on the applications of graph neural networks.",
    "Legal review of the new service level agreements is currently underway.",
    "The finance team updated the expenditure reporting process for project budgets.",
    "A cross-functional task force is addressing the recent delivery delays.",
    "The annual company retreat will be held in a mountain resort this September.",
    "Technical documentation for the v0.4.1 release is nearing completion.",
    "The board approved the expansion into three new international markets.",
    "Developer surveys indicate a strong preference for the new CI/CD pipeline.",
    "The customer support team is expanding to provide 24/7 global coverage.",
    "A prototype for the next-generation hardware module is being tested in the lab.",
    "Internal audits confirmed compliance with the latest data privacy regulations.",
    "The innovation lab is exploring sustainable energy solutions for the hardware stack.",
    "Project Orion reports a 15% improvement in latency for the indexing service.",
    "The legal department is vetting several potential acquisition targets for Q4.",
    "Project Apollo's heat shield test was successful across all parameters.",
    "The data engineering team is optimizing the Parquet compression ratios.",
    "Project Artemis budget was revised to reflect the increased hardware costs.",
    "The security team flagged a potential vulnerability in the legacy auth system.",
    "A new performance benchmarking suite has been developed for the vector store.",
    "The recruiting team is looking for senior engineers with HNSW expertise.",
    "Project Aurora team is relocating to the newer Houston facility.",
    "The global supply chain issue has slightly delayed the AI cluster expansion.",
    "The customer portal relaunch is now targeted for a soft launch in early April.",
    "Project Zenith is investigating a new type of scalar quantization for INT8.",
    "The DevOps team is migrating the staging environment to a new cloud provider.",
    "Project Hermes has successfully integrated the new triple extraction pipeline.",
    "The documentation team is standardizing the API reference format.",
    "Project Titan is focusing on cold-tier storage efficiency and Zstd tuning.",
    "The executive team is reviewing the strategic roadmap for the next two years.",
    "Project Icarus successfully completed its first high-altitude flight test.",
    "The compliance team is auditing the new KYC process for international users.",
    "Project Odyssey is exploring decentralized storage backends for user data.",
    "The front-end squad is implementing a new design system based on Outfit fonts.",
    "Project Vulcan has achieved a 30% reduction in power consumption for idling nodes.",
    "The data science team is training a new embedding model with 4096 dimensions.",
    "Project Chronos is implementing a more granular Write-Ahead Logging system.",
    "The sales department exceeded the targets for the primary software subscription.",
    "Project Atlas is mapping the relationship between semantic noise and recall.",
    "The intern team developed a visualization dashboard for memory saliency.",
    "Project Minerva is applying large language models to automated SQL optimization.",
    "The operations team improved the cold-start time of the container registry.",
    "Project Phoenix is rebuilding the recovery logic for multi-node clusters.",
]

def expand_noise(target_count: int) -> List[str]:
    """Expand the built-in noise list to ``target_count`` unique distractors."""
    if target_count <= len(NOISE_FACTS):
        return NOISE_FACTS[:target_count]
    out = list(NOISE_FACTS)
    templates = [
        "Status update #{n}: team {t} closed ticket {k} after review cycle {c}.",
        "Ops note #{n}: cluster {t} reported latency spike on shard {k} (cycle {c}).",
        "Planning item #{n}: squad {t} deferred milestone {k} until sprint {c}.",
        "Audit log #{n}: policy {t} validated control {k} for period {c}.",
        "Research brief #{n}: lab {t} archived experiment {k} in notebook {c}.",
    ]
    teams = ["alpha", "bravo", "charlie", "delta", "echo", "foxtrot", "golf", "hotel"]
    n = 0
    while len(out) < target_count:
        tmpl = templates[n % len(templates)]
        out.append(
            tmpl.format(
                n=n,
                t=teams[n % len(teams)],
                k=n % 997,
                c=(n // 7) % 53,
            )
        )
        n += 1
    return out


def run(db, embedder, noise_count: int | None = None) -> Dict[str, float]:
    """Run the NIAH benchmark. Returns precision@3 and related metrics.

    ``noise_count`` expands the haystack (default: built-in ~50 facts).
    Pass a large value (e.g. 10_000) for the huge-dataset suite.
    """
    haystack = expand_noise(noise_count) if noise_count else NOISE_FACTS
    logger.info(
        "[NIAH] Running Needle in a Haystack (precision@3) — "
        f"{len(haystack)} noise + {len(SIGNAL_FACTS)} signal."
    )

    db.hot_tier.clear()
    db.wal.clear()

    # Ingest haystack (noise)
    noise_ids = set()
    for i, text in enumerate(haystack):
        aid = db.add_memory(text, embedder.encode(text), triples=[])
        noise_ids.add(aid)
        if (i + 1) % 1000 == 0:
            logger.info(f"  … ingested {i + 1}/{len(haystack)} noise facts")
            db.force_checkpoint()
    
    # Ingest needles (signal)
    signal_ids = set()
    for text, triples in SIGNAL_FACTS:
        aid = db.add_memory(text, embedder.encode(text), triples=triples)
        signal_ids.add(aid)
    
    # Evaluate
    query = "What is Alice's project, its budget, and its location?"
    # Entities to trigger the Factor P (Topic Lock)
    query_entities = ["Alice", "Project Helios", "budget", "location"]
    
    q_emb = embedder.encode(query)
    results = db.recall(q_emb, top_k=3, expand_hops=1, query_entities=query_entities)
    
    signal_hits = sum(1 for r in results if r.id in signal_ids)
    noise_hits = sum(1 for r in results if r.id in noise_ids)
    precision_at_3 = signal_hits / max(len(results), 1)
    
    # Also calculate recall@3 — out of our 3 signal facts, how many did we get?
    recall_at_3 = signal_hits / len(SIGNAL_FACTS)

    logger.info(f"  precision@3: {precision_at_3:.3f} ({signal_hits} signal, {noise_hits} noise)")
    logger.info(f"  recall@3:    {recall_at_3:.3f} ({signal_hits}/{len(SIGNAL_FACTS)} signal facts)")

    return {
        "precision_at_3": precision_at_3,
        "recall_at_3": recall_at_3,
        "signal_hits": signal_hits,
        "noise_hits": noise_hits,
        "total_signal": len(SIGNAL_FACTS),
        "total_noise": len(haystack),
    }


def run_official_grid(
    db,
    embedder,
    *,
    max_tokens: int = 120_000,
    n_lengths: int = 15,
    n_positions: int = 15,
    tokens_per_chunk: int = 40,
    top_k: int = 5,
) -> Dict[str, float]:
    """
    Inspect Evals-style NIAH grid: 15 context lengths × 15 needle positions = 225 trials,
    1 fixed needle up to ``max_tokens`` (default 120,000 tokens).
    """
    import time
    from benchmarks.extract_helpers import batch_encode, reset_case_state, unwrap_engine

    engine = unwrap_engine(db)
    needle_text = "The secret passkey for the Project Helios Neo-Tokyo Data Vault is 42-ZEPHYR-99."
    needle_triples = [("Project Helios", "passkey", "42-ZEPHYR-99"), ("Project Helios", "located_at", "Neo-Tokyo")]
    query = "What is the secret passkey for the Project Helios Neo-Tokyo Data Vault?"
    query_entities = ["Project Helios", "Neo-Tokyo", "passkey"]

    max_chunks = max(n_lengths, max_tokens // tokens_per_chunk)
    min_chunks = max(20, max_chunks // n_lengths)
    lengths = [
        int(round(min_chunks + i * (max_chunks - min_chunks) / max(n_lengths - 1, 1)))
        for i in range(n_lengths)
    ]

    # Build deterministic ~40-token filler chunks (pre-encoded once)
    filler_templates = [
        "Quarterly engineering review #{n}: team {t} completed milestone {k} during sprint cycle {c}, documenting architecture decisions, deployment rollouts, latency telemetry, and routine maintenance checklists across staging clusters without incident.",
        "Operations digest #{n}: regional cluster {t} processed batch job {k} in reporting window {c}, archiving compliance logs, disk utilization snapshots, backup verification summaries, and standard capacity planning projections.",
        "Product planning memo #{n}: squad {t} reviewed roadmap item {k} for quarter {c}, summarizing customer feedback interviews, onboarding funnel metrics, documentation revisions, and upcoming design system adjustments.",
    ]
    teams = ["alpha", "bravo", "charlie", "delta", "echo", "foxtrot", "golf", "hotel"]
    filler_texts = [
        filler_templates[i % len(filler_templates)].format(
            n=i, t=teams[i % len(teams)], k=i % 997, c=(i // 7) % 53
        )
        for i in range(max_chunks)
    ]

    logger.info(
        "[NIAH Official] Pre-encoding %d filler chunks (~%d tokens max) for %d×%d=%d trials...",
        max_chunks,
        max_tokens,
        n_lengths,
        n_positions,
        n_lengths * n_positions,
    )
    all_embs = batch_encode(embedder, filler_texts + [needle_text, query])
    filler_embs = all_embs[:max_chunks]
    needle_emb = all_embs[-2]
    q_emb = all_embs[-1]

    hits = 0
    total = 0
    latencies_ms: List[float] = []
    grid_by_length: Dict[int, Dict[str, float]] = {}

    for L in lengths:
        approx_toks = L * tokens_per_chunk
        len_hits = 0
        for p_idx in range(n_positions):
            reset_case_state(db)
            pos = int(round(p_idx * L / max(n_positions - 1, 1)))
            pos = max(0, min(L, pos))

            # Fast batch ingest with periodic checkpointing for large contexts
            batch: List[dict] = []
            for i in range(L):
                if i == pos:
                    batch.append({"payload": needle_text, "embedding": needle_emb, "triples": needle_triples})
                batch.append({"payload": filler_texts[i], "embedding": filler_embs[i], "triples": []})
                if len(batch) >= 500:
                    engine.add_memory_batch(batch)
                    batch = []
                    if i + 1 < L and (i + 1) % 1000 == 0:
                        db.force_checkpoint()
            if pos == L:
                batch.append({"payload": needle_text, "embedding": needle_emb, "triples": needle_triples})
            if batch:
                engine.add_memory_batch(batch)

            t0 = time.perf_counter()
            results = db.recall(
                q_emb,
                top_k=top_k,
                expand_hops=1,
                query_entities=query_entities,
                query_text=query,
            )
            latencies_ms.append((time.perf_counter() - t0) * 1000.0)
            ok = any("42-zephyr-99" in str(r.payload).lower() for r in results)
            hits += int(ok)
            len_hits += int(ok)
            total += 1

        grid_by_length[approx_toks] = {
            "hits": len_hits,
            "total": n_positions,
            "recall": len_hits / n_positions,
        }
        logger.info(
            "  NIAH %6d tok (%4d chunks): %d/%d (%.3f)",
            approx_toks,
            L,
            len_hits,
            n_positions,
            len_hits / n_positions,
        )

    latencies_ms.sort()
    mean_ms = sum(latencies_ms) / len(latencies_ms) if latencies_ms else 0.0
    p95_ms = latencies_ms[min(len(latencies_ms) - 1, int(len(latencies_ms) * 0.95))] if latencies_ms else 0.0
    return {
        "precision_at_3": hits / total if total else 0.0,
        "recall_at_k": hits / total if total else 0.0,
        "signal_hits": hits,
        "total_signal": total,
        "total_noise": max_chunks,
        "max_tokens": max_tokens,
        "n_lengths": n_lengths,
        "n_positions": n_positions,
        "trials": total,
        "top_k": top_k,
        "mean_ms": mean_ms,
        "p95_ms": p95_ms,
        "grid_by_length": grid_by_length,
        "source": f"official:niah_{n_lengths}x{n_positions}_{max_tokens//1000}k",
    }
