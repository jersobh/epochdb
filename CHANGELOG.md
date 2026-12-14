<p align="center">
  <img src="logo-epoch.png" alt="EpochDB Logo" width="120" />
</p>

# Changelog

All notable changes to EpochDB will be documented in this file.

## [1.15.2] - 2026-12-14
### Changed
- **Language-agnostic BM25 query weighting & diacritic folding**: replaced hardcoded English stopword filtering in `KeywordIndex` and `ColdTier.search_keyword()` with Unicode NFKD accent folding, surface-form specificity weighting (proper nouns, acronyms, numbers, token length), corpus document-frequency damping (`df / n_docs > 0.70`), and a substantive-match gate so multilingual queries (EN, PT, DE, ES, FR, etc.) reject function-word-only matches.

### Fixed
- **Ontology hub & low-signal BM25 false positives**: blocked generic typing predicates (`is_a`, `instance_of`, `type_of`, `has_type`, `rdf:type`) and generic type labels (`company`, `person`, `organization`, etc.) from multi-hop expansion and bootstrapping; calibrated BM25 normalization floor (`max(peak, 2.5)`), `facet_winners` peak threshold (`>= 1.0`), and lexical-scaled pin bonus so unrelated skills/shards cannot outrank factual evidence.

## [1.15.1] - 2026-12-13
### Added
- **Native GLiNER extraction support**: `HuggingFaceFactExtractor` now natively detects and loads `gliner_uni_encoder_span` checkpoints (such as `jersobh/epochdb-extractor`) via `gliner.GLiNER`, with in-process shared model caching (`_SHARED_HF_MODELS`) and on-disk caching.
- Added `gliner>=0.2.0` to `[project.optional-dependencies] extraction`.

### Fixed
- **Extraction fallback**: `FactExtractor` caches backend load failures per session so failed remote/optional extractors fall back to `LocalFactExtractor` once instead of re-querying Hugging Face on every turn.

## [1.15.0] - 2026-12-13
### Added
- **Scalable hub-aware multi-hop beam search**: `RetrievalManager.search` tracks visited atoms/entities across hops, skips mega-hubs (`degree > 250` unless explicitly queried), bounds per-entity fetches via `KGManager.get_associations_batch_limited()`, coalesces cold-tier batch loads per hop, and propagates hop-decayed IDF path scores.
- **Cold-tier caching**: thread-safe LRU caches in `ColdTier` for HNSW indices (with `set_ef(256)`), epoch centroids, atom-ID-to-row-index maps (`dataset.take`), and per-epoch BM25 `KeywordIndex` instances (exact global BM25 without re-reading Parquet or loading embeddings).
- **Near-duplicate suppression & implicit preference reranking**: deduplicates overlapping dual-ingest windows in `top_k` selection and adds implicit advice/recommendation preference boosting in `precision_rerank`.
- **In-memory KG entity lookup**: `KGManager.get_candidate_entities()` uses a `PRAGMA data_version`-synced in-memory token index instead of SQLite `LIKE` full table scans, alongside `get_entity_degrees_batch()`.

### Changed
- **Fast `KeywordIndex`**: O(1) incremental `_avgdl`, term-frequency posting dicts (eliminating `list.count()`), `@lru_cache` stemming, and `heapq.nlargest` top-k.
- **`HotTier.query_vector_with_scores`**: sets `ef >= max(k, 64)` and returns HNSW cosine similarities directly.
- **`precision_rerank`**: precomputes query features once per `rerank()` call (`_PreparedQuery`) and shares `lexical_cache` with `RetrievalManager`.
- **`LocalFactExtractor`**: filters capitalized sentence-starter stopwords and preserves multi-word proper noun phrases.

### Fixed
- **BM25/dense score contamination**: keyword hits no longer overwrite `dense_sim` with raw BM25 scores; zero-signal atoms share bottom RRF rank instead of winning arbitrary tie-breaks.
- **`EpochDB.multi_hop()`**: preserves `atom.score` and excludes deleted atom IDs.
- **Optional dependencies**: `pydantic` is now optional for `fact_extractor` and `router` (with dataclass fallbacks), and `tests/test_mcp_server.py` skips cleanly when `mcp` is not installed.

## [1.14.2] - 2026-11-18
### Fixed
- **Hard delete physical erasure**: `compact()` now drops `deleted_atom_ids` from Parquet (including prior `compacted_*` archives); the SQL `cold_tier` view excludes hard-deleted IDs until purge completes.
- **Filter operators**: unknown operators raise `ValueError`; ordered compares with incompatible types are non-matches instead of aborting the query; `$in`/`$nin` require a list/tuple/set.
- **Cold-tier `update()`**: uses newest-by-`created_at` across epochs (same as `get()`), avoiding silent reverts from arbitrary epoch order.
- **`context_window` isolation**: neighbors attach to a per-query atom copy and honor query filters, so stored metadata / WAL are not polluted.
- **BM25 facet winners**: re-injection and pinning skip soft-deleted and filter-mismatched atoms.

## [1.14.1] - 2026-11-14
### Fixed
- **Query recall vs shared extractor triples**: typing predicates (`is_a`, `instance_of`, …) join the non-superseding set, and free-text memories are no longer hard-dropped during retrieval merely because they share a `(subject, predicate)` edge. GLiNER/`is_a` collisions across distinct episodic writes (e.g. N board cases) no longer collapse recall to the newest few hits. Compaction still collapses intentional text updates (e.g. `description`) while exempting the same typing/associative predicates.

## [1.14.0] - 2026-11-13
### Added
- **Precision-first retrieval**: two-stage recall — wide candidate generation, then a calibrated precision rerank that returns a *small* `top_k` (token-cheap for LLM context). Dense, BM25, lexical/phrase, entity, and autobiographical signals are fused with a **max-pool peak** term so one strong channel can promote evidence into small-k; BM25 and dense elite seats keep multi-intent evidence from being crowded out.
- **Query decomposition** (`epochdb.retrieval.query_decompose`): heuristic splits for “Given X, what Y?”, reminder wrappers, and content-keyword subqueries. Per-subquery BM25 scores are **normalized before max**, so a long ask cannot drown a short preference clause.
- **Light stemming in BM25** (`KeywordIndex.tokenize`): day-name and plural/verb stems so `Mondays`↔`Monday` and similar morphology align.
- **Cold-tier BM25**: ephemeral `KeywordIndex` over probed parquet epochs (replaces crude token-overlap), matching Hot Tier lexical quality after flush.
- **Official benchmark harness**: LoCoMo / ConvoMem / LongMemEval runners with seed shuffle, evidence-aware scoring, local/HF extraction hooks, and `cold_search_mode="exhaustive"` for fair archive recall.

### Changed
- **RRF keyword weight** rises when `query_text` is present; topic-lock SNR demotion is skipped for textual QA (it was crushing BM25 evidence).
- **Internal candidate pool** is decoupled from returned `top_k` (minimum ~100 vector / 128 rerank pool) so asking for 5–10 results keeps the same ranking quality as a large-k sweep.
- **README / docs benchmarks**: replaced synthetic “1.000 sweep” marketing with measured **official-dataset** scores (see README and `benchmark.md`).

### Fixed
- Facet-winner pinning no longer fills small `top_k` exclusively with full-question BM25 chatter; dense elites and gated preference facets share the returned set.

## [1.13.0] - 2026-11-07
### Added
- **Dynamic CausalLM & GLiNER Fact Extraction**:
  - Integrated zero-shot entity extraction with native support for GLiNER (`gliner_uni_encoder_span`) and HuggingFace CausalLM architectures.
  - Implemented resilient literal evaluation (`ast.literal_eval`), regex, and JSON parsing for robust triplet extraction across various LLM outputs.
  - Added dynamic model swapping at runtime via `set_extraction_model()` and lazy-loaded extractor caching.
- **Hierarchical Multi-Level Scoping**:
  - Normalized `tenant` and `namespace` resolution to strip leading and trailing slashes, preventing directory collision and path traversal issues in `os.path.join`.
  - Safely isolates arbitrary nested partition depths (e.g. `tenant/dealer-group/dealer/store`).
- **Non-Superseding Predicates Guard**:
  - Explicitly exempted associative, co-occurrence, and biographical/employment predicates (`works_at`, `mentions`, `co_occurs_with`, `part_of`, `member_of`, `founded`, `created`, `attended`, etc.) from being overwritten as single-state scalar facts during multi-hop retrieval and cold tier compaction.
- **Score Retention in Recalled Memories**:
  - Retained cosine and RRF retrieval scores directly on `UnifiedMemoryAtom.score` and mapped to `Memory.score` on retrieval and multi-hop queries.
  - Added dimension mismatch resilience for vector scoring when comparing vectors with differing dimensions.

### Fixed
- **SQLite Concurrency & Lock Resilience**:
  - Increased KG manager SQLite `busy_timeout` to 60,000ms (60s).
  - Enabled WAL autocheckpoints (`PRAGMA wal_autocheckpoint = 1000`) for high-write workloads.
  - Wrapped KG associations indexing (`add_association`, `add_associations_batch`, `remove_associations`) in a 5-attempt retry loop with exponential backoff on `database is locked`.
- **Vectorized Batch Atom ID Retention**:
  - Ensured `remember_batch()` properly preserves caller-supplied `id` and `atom_id` across vectorized embeddings instead of generating redundant random UUIDs.

## [1.12.0] - 2026-10-21
### Added
- **Open-vocab type discovery**: `get_discovered_types()` scans hot + cold triples for type-defining predicates (`is_a`, `type`, `holds_role`, `instance_of`, etc.) and returns sorted `types`, `predicates`, and per-entity `entity_types` — no fixed ontology registry.
- **Typed entity graphs**: `Graph` carries optional `node_types`; `entity_graph()` collects discovered types for nodes in the traversed neighbourhood.
### Fixed
- **Predicate vocabulary after restart**: `_rebuild_predicates()` restores `self.predicates` from durable hot and cold triples on startup (previously only accumulated during the process lifetime).

## [1.11.1] - 2026-10-06
### Fixed
- **Cold keyword search**: `_row_to_atom` no longer raises `KeyError: 'embedding'` when `search_keyword` omits the embedding column. Missing embedding / created_at / access_count / epoch_id fall back to safe defaults; keyword scans still skip loading vectors.

## [1.11.0] - 2026-10-05
### Added
- **Keyword / BM25 retrieval channel**: hot-tier inverted index (`KeywordIndex`) plus lexical cold-tier scans over probed epochs. Exact IDs, error codes, and names rank via a new RRF keyword signal (1.5× weight) fused with semantic, recency, entity, and quantitative ranks.
- **Skill index**: `SkillIndex` on the hot tier maps skill names / titles / ids → atom ids. `get_skill()` and `list_skills()` no longer walk the full timeline; cold skill refs are discovered from Parquet `memory_type` / metadata only.
- **MCP skill & profile tools**: `epochdb_remember_skill`, `epochdb_get_skill`, `epochdb_list_skills`, `epochdb_remember_user_profile`, `epochdb_get_user_profile`, and `epochdb_get_hot_summary_snapshot`.
- **LangChain skill & profile tools**: matching StructuredTools in `get_epochdb_tools()` (14 tools total). `memory_type` schemas now include `'skill'`.
- **Docs**: VitePress guide pages for [Skill Memory](docs/guide/skill-memory.md) and [comparison vs Mem0 / Letta / Graphiti](docs/guide/comparison.md).
### Changed
- **`query()` / `multi_hop()`**: pass the original query text into the retrieval pipeline so the keyword channel can score candidates.
- **RRF fusion**: expanded from 4-way to 5-way (adds keyword / BM25).

## [1.10.0] - 2026-09-18
### Added
- **Probed cold-tier retrieval**: queries no longer broadcast to every historical HNSW index. The engine opens a probe set of epochs from (1) recency, (2) Global Entity Index routing, and (3) cosine neighbours of per-epoch embedding centroids.
- **`cold_search_mode`**: `"probe"` (default) or `"exhaustive"` (pre-1.10 broadcast, kept for benchmarks and perfect-recall suites). Small archives fall back to exhaustive automatically when probing cannot save work.
- **Tunables**: `recency_epochs` (default 6), `centroid_probes` (default 12), `topic_lock_fetch_cap` (default 512, newest GEI associations first).
- **Cold bootstrap**: after a flush, vector-only queries can discover KG entities from probed cold hits, not only from the hot tier.
- **Comparison suite**: `tests/test_tiered_retrieval_probe.py` and `examples/benchmark_tiered_retrieval.py` measure before (exhaustive) vs after (probe) latency and needle recall.

## [1.9.0] - 2026-09-14
### Added
- **Neuro-Symbolic State Verification (LCAG)**: Opt-in two-phase write path via `db.propose(text, metadata)` — stage → symbolic validate → atomic commit (WAL + Hot Tier HNSW + Knowledge Graph), or reject and discard.
- **`epochdb.validation`**: `SymbolicValidator` base class, `ValidationStatus` (`PENDING` / `APPROVED` / `REJECTED`), and `ValidationResult` for deterministic rule feedback (extensible toward SMT/Z3 or Pydantic validators).
- **Hot Tier staging area**: `stage_memory`, `discard_staged_memory`, and `commit_staged_memory` hold PENDING intents without touching WAL, HNSW, or the active KG until approval.
- **`EpochDB(validators=[...])`**: Pass a list of `SymbolicValidator` instances to enable LCAG; omit validators for zero-overhead ingest. `remember()` remains unchanged and always bypasses the validation loop.
- **`get_kg_snapshot()`**: Lightweight read-oriented KG view (`entities`, `predicates`, `epoch_id`, `hot_atom_ids`, `pending_ids`) for validators.
- **Async support**: `AsyncEpochDB.propose(...)` mirrors the sync facade.
- Unit coverage in `tests/test_propose_validation.py` (approve/reject chains, KG integrity, staging isolation, async).
- **Example**: `examples/example_neuro_symbolic.py` walkthrough of LCAG propose / reject rules.
### Fixed
- **Soft-delete after checkpoint**: `get()` now selects the newest cold-tier version of an atom (by `created_at`) so soft-delete tombstones are not masked by older parquet rows when epoch order is arbitrary.
- **Versioned updates**: `update()` / `replace_memory()` bump `created_at` so multi-epoch cold lookups resolve to the latest write.
- **`epochdb_analyze` tool typing**: Import `Tuple` in `epochdb.core.tools` so LangChain tool registration no longer raises `NameError`.

## [1.8.6] - 2026-08-11
### Added
- **Configurable triple extraction models**: `extraction_model` / `set_extraction_model()` now route like embeddings — `local`, `google:…`, `openai:…`, or Hugging Face via `hf:…` / bare `org/name` (default `Babelscape/rebel-large`, lightweight `hf:small` → `google/flan-t5-small`).
- **`epochdb[extraction]` extra**: optional `transformers` + `torch` for local HF open IE.
- **Non-blocking async extraction**: with `auto_extract=True` (and `async_extract=True`, the default), `remember` / `remember_batch` return immediately after a fast local seed; model extraction merges triples into the atom + KG in a background worker. Use `wait_for_extractions()` / `pending_extractions()` to synchronize.
- **`async_extract` / `extraction_workers`**: control background extraction and worker pool size.

## [1.8.5] - 2026-08-11
### Added
- **`MemoryType.SKILL`**: procedural skill memories for agent tool / SOP storage.
- **Skill APIs**: `remember_skill`, `get_skill`, `list_skills`, plus profile helpers and `get_hot_summary_snapshot`.
- **Deterministic `atom_id` on `remember`**: stable IDs for skills, steps, and rules.
- **Durable `memory_type`**: re-WAL after type assignment; Parquet cold tier now persists / restores `memory_type`.

## [1.8.4] - 2026-07-26
### Fixed
- **Checkpoint durability**: WAL checkpoints now acknowledge only the atoms durably written for their epoch, preserving writes that arrive during an asynchronous flush.
- **Hard-delete recovery and vector maintenance**: Hard deletes persist across restart, remove knowledge-graph associations, and remove their HNSW labels; updates replace stale hot-tier vectors.
- **Conversational entity recall**: Three-character proper nouns such as `Max` now seed knowledge-graph retrieval, restoring ConvoMem correction recall to `1.000`.

## [1.8.3] - 2026-07-26
### Fixed
- **Checkpoint WAL data loss**: Checkpoints now append epoch-scoped durability markers instead of truncating the entire WAL, preserving writes that arrive while an asynchronous flush is running.
- **Hard-delete recovery and HNSW cleanup**: DELETE records are replayed as durable tombstones; hard deletes remove hot-tier mappings, mark HNSW labels deleted, and remove knowledge-graph associations.
- **Stale vector updates**: Updating an existing hot memory now replaces its HNSW vector, so semantic queries reflect the updated embedding.
### Added
- Regression coverage for checkpoint recovery, hard-delete recovery, and hot-tier vector replacement.

## [1.8.2] - 2026-07-26
### Fixed
- **Predicate pollution in LocalFactExtractor**: Entity co-occurrence triples no longer treat known predicates (e.g. `document_type`, `part_of`) as graph nodes when `extract_entities` Pass-2 matches them in text.

## [1.8.1] - 2026-07-26
### Fixed
- **FileLock Re-entrancy**: Fixed `FileLock.acquire()` to handle current-process re-entry when `existing_pid == os.getpid()`, preventing false-positive "Database is locked by another process" exceptions.
### Changed
- **Merge Auto-Extract With Provided Triples**: When `auto_extract=True`, `remember` / `remember_batch` now merge discovered entity co-occurrence triples with any caller-supplied structural triples instead of skipping extraction.

## [1.8.0] - 2026-07-25
### Changed
- **Pairwise Entity Relationship Triples**: Updated `LocalFactExtractor` and fallback memory entity extraction to generate pairwise co-occurrence relationship triples `(entity1, "co_occurs_with", entity2)` between distinct entities, eliminating isolated single-entity self-loops (`(entity, "mentions", entity)`).

## [1.7.0] - 2026-07-23
### Added
- **DuckDB Analytical Query Engine Integration**: Embedded DuckDB support into `ColdTierAnalytics` to execute high-performance vectorized SQL queries over Cold Tier Parquet archives (`*.parquet`).
- **`query_sql()` Methods**: Exposed `query_sql(sql)` on `EpochDB` and `AsyncEpochDB` allowing users to run SQL aggregations, filtering, and reporting directly over historical memory archives.

## [1.6.2] - 2026-07-19
### Fixed
- **Query candidate overwriting**: Added candidate age check based on `created_at` in retrieval search, preventing older stale versions of replaced/updated memories from overwriting newer versions.
- **Compaction deduplication**: Deduplicate consolidated historical memory atoms by `atom.id` in `ColdTier.compact` to prune obsolete copies of updated memories.

## [1.6.1] - 2026-07-08
### Fixed
- **get_all_epochs FileNotFoundError**: Added existence check on the storage directory in `get_all_epochs` to prevent crashes when a partition is deleted/reset concurrently with read queries.
- **remember/AsyncEpochDB memory_type parameter**: Added the `memory_type` keyword parameter to `AsyncEpochDB.remember` wrappers in the SDK to ensure compatibility with client and server components.
- **Remote client memory_type support**: Extended `RemoteEpochDB.remember` and `AsyncRemoteEpochDB.remember` client wrappers to accept and transmit the `memory_type` parameter to sharded nodes.

## [1.6.0] - 2026-07-08
### Added
- **Tunable Write/Read Consistency Levels**: Supported specifying consistency levels (`one`, `quorum`, `all`) on the client wrappers `RemoteEpochDB` and `AsyncRemoteEpochDB` to enable consistency checks and active read repairs inside sharded clusters.

## [1.5.0] - 2026-07-04
### Added
- **OpenAI Cloud Embedding Integration**: Implemented `OpenAIEmbedder` to support OpenAI and compatible API gateways (like Voyage, Cohere, local vLLM, etc.) using direct HTTP calls, avoiding hard third-party package dependencies.
- **Model Dimension Customization**: Supports custom embedding vector output dimensions for modern models that allow it (e.g. `text-embedding-3-*`).
- **Dynamic Config Parser**: Updated `_get_embedder` to parse `openai:` prefix config to initialize `OpenAIEmbedder` on-demand.

## [1.4.0] - 2026-07-04
### Added
- **Contextualized Retrieval (Temporal Context Expansion)**: Implemented temporal context expansion in search methods (`query()`, `multi_hop()`). When `context_window` is set greater than 0, retrieval returns the temporal dialogue context (adjacent turns) in the same namespace chronologically.
- **Adaptive Query Router**: Created `AdaptiveRouter` which dynamically routes incoming queries to optimal query engines (semantic, relational, temporal, or quantitative) using Gemini, OpenAI, or Anthropic (if configured) with local rule-based and keyword heuristics fallbacks.
- **Multi-LLM Provider Support**: Support for `google-genai`, `openai`, and `anthropic` clients dynamically and optionally without making them strict dependencies.
- Exposed `epochdb_adaptive_query` MCP tool and `context_window` parameters on FastMCP.

## [1.3.1] - 2026-06-28
### Fixed
- **get_entity_history Unpacking Error**: Fixed a critical ValueError where the 3-value lineage tuple `(atom_id, epoch_id, timestamp)` returned by the global KG manager was incorrectly unpacked into only 2 values, which caused timeline queries to crash.
- **remember/AsyncEpochDB metadata parameter**: Restored the `metadata` keyword argument in `AsyncEpochDB.remember` and `EpochDB.remember` wrappers in `epochdb/engine.py` to match the core api specification, ensuring unified memory metadata attributes can be saved seamlessly from async callers.

## [1.2.0] - 2026-06-25
### Added
- **SQLite WAL Mode & Concurrency Tuning**: Enabled `PRAGMA journal_mode = WAL`, `PRAGMA synchronous = NORMAL`, and `PRAGMA busy_timeout = 5000` on the Global KG SQLite database connection to eliminate write locks and support concurrent reads.
- **Engine-Level Transaction Batching**: Refactored bulk ingestion loops (`add_memory_batch` and `remember_batch`) to perform a single-commit operation, combining all Write-Ahead Log appends and SQLite Global KG index updates into a single transaction commit, resulting in up to **22x write speedups**.
- **Robust io_uring Queue Backpressure**: Added automatic queue backpressure handling to the `io_uring` system-level WAL writer, preventing submission queue overflow on slow drives.
- **Transactional Crash Recovery**: Implemented a strict transaction recovery parser that rolls back uncommitted writes at EOF while successfully replaying committed transaction blocks into the Hot Tier.
- **Parquet Compression Configuration**: Added `parquet_compression` and `parquet_compression_level` options to both sync (`EpochDB`) and async (`AsyncEpochDB`) database instances to dynamically control compression method (e.g. snappy, zstd, gzip) and level on serialization.

## [1.1.1] - 2026-06-23
### Added
- **LangChain & LangGraph Integrations**:
  - **Structured Agent Tools**: Added `get_epochdb_tools(db)` in `epochdb.tools` creating 7 custom `StructuredTool` objects for agents to read, write, update, delete, and inspect memory atoms and graphs.
  - **Native VectorStore (`EpochDBVectorStore`)**: Custom `VectorStore` wrapper in `epochdb.vectorstore` for standard LangChain similarity search with optional cosine score recalculation.
  - **Custom Multi-Hop Retriever (`EpochDBMultiHopRetriever`)**: Custom LangChain `BaseRetriever` exposing multi-hop relational search directly as a retrieval step.
  - Full compatibility with both sync (`EpochDB`) and async (`AsyncEpochDB`) interfaces with safety locks and background threading.
  - Added self-contained code examples under `examples/example_langchain.py`.

### Changed
- **CI/CD Pipeline**: Migrated the PyPI publishing workflow to Trusted Publishing (OIDC authentication via GitHub Actions), eliminating the need for PyPI API token secrets.


## [1.0.4] - 2026-06-22
### Added
- **Local Model Caching**: Added automatic caching of SentenceTransformers local embedding models to `~/.cache/epochdb_models/{safe_model_name}`. The engine will download the model only on the first run and load it locally thereafter, avoiding repeated downloads. Also added a `model_cache_path` configuration parameter to support custom model cache directories.
- **Model Name Normalization**: Automatically normalizes unicode non-breaking hyphens and dashes (such as `\u2011`) in model names to standard ASCII hyphens to prevent Hugging Face Hub validation failures.

### Changed
- **Optional Dependencies**: Made `google-genai` an optional dependency (moved to `[project.optional-dependencies]` under `google`). It is no longer installed by default with core dependencies.
- **Default Model**: Changed the default embedding model to the local lightweight model `"all-MiniLM-L6-v2"`.

## [1.0.3] - 2026-06-19
### Added
- **Client-Server Architecture**: Introduced `RemoteEpochDB` (in `epochdb/api/client.py`) and a multi-threaded HTTP server `ThreadingEpochDBServer` (in `epochdb/api/server.py`) to run and communicate with a remote instance of EpochDB using HTTP REST endpoints.
- **Multi-Tenant Partitioning**: Added a `tenant` parameter to physically partition database files under `tenants/<tenant_name>/`, ensuring strict data isolation.
- **Asynchronous WAL Syncing**: Added a `wal_sync_interval` configuration parameter to support asynchronous background thread `fsync` flushing on the WAL, optimizing throughput for write-heavy workloads.

### Changed
- **Entity Extraction Enhancements**:
  - Added acronym matching inside parentheses (e.g. mapping an entity `"(XYZ)"` to `"xyz"` in the query).
  - Added common Portuguese stopwords ("o", "a", "os", "as", "eu", "meu", "minha", etc.) to the entity extraction blacklist.

### Fixed
- **WAL Replay COMMIT Handling**: Fixed a database startup crash-recovery issue in `WriteAheadLog.replay()` where the pending operations list was not cleared when encountering a `COMMIT` record. This caused successfully committed historical atoms to be incorrectly replayed and restored to the hot tier at startup, leading to duplicated recovery effort and slower database load times.
- **Thread Safety Guarding**: Enforced concurrency thread locks (`with self._internal_lock`) across all key engine entry points, including `get_total_atoms()`, memory/batch writes, epoch checkpointing, and database lifecycle methods.

## [1.0.1] - 2026-06-18
### Added
- **Query Embedding Dimension Guard**: Added explicit validation checking to `query_vector` in `HotTier` to catch query embedding dimension mismatches and raise a clear ValueError.

### Changed
- **Adaptive Dimension Sync**: Automatically syncs engine dimension `self.dim` to match the stored data dimensionality in `metadata.json` if a mismatch is detected, rather than raising a hard ValueError.
- **Hot Tier Query Coverage**: Transitioned from using `len(self.atoms)` to `self.vector_index.get_current_count()` in `HotTier.query_vector` for accurate dimension queries and k-nearest capping.

### Fixed
- **Cold Tier Schema Safety**: Checks the parquet schema for `"embedding_max"` presence using `pq.read_schema` before reading it, preventing errors on legacy or differently structured parquet files.
- **Async Test Framework**: Migrated async checkpointer tests in `tests/test_checkpointer.py` to use `pytest.mark.anyio` to align with the installed async testing plugins and avoid execution failures.

## [1.0.0] - 2026-06-04
### Added
- **Public API Facade**: Introduced `EpochDB` and `AsyncEpochDB` facades returning rich `Memory`, `Entity`, and `Graph` domain objects.
- **Codebase Modularization**: Reorganized the codebase into structured sub-directories: `core/`, `storage/`, `entities/`, `retrieval/`, and `api/`.
- **Compaction & Soft-Delete**: Added support for historical Parquet archive compaction (`compact()`) and filter check for soft-deleted atoms (`_deleted: True`).
- **Metadata Filtering**: Integrated MongoDB-style comparison operators (`$eq`, `$ne`, `$in`, `$gt`, etc.) in the candidate deduplication phase of vector retrieval.

### Changed
- **Backward-Compatible Shims**: Retained root-level shim files (`atom.py`, `checkpointer.py`, etc.) for zero consumer import disruption.
- **Token Benchmark Optimizations**: Simulated realistic conversation lengths in mock benchmarks to demonstrate true $O(N^2)$ quadratic vs. $O(N)$ linear token growth in offline mock tests.

### Fixed
- **Payload Type Inference**: Fixed a bug where `payload_type` defaulted to text and was not automatically inferred from class type.
- **Constructor Parameter Collision**: Fixed a collision in `EpochDB.__init__` where older scripts passing the `model` keyword argument directly caused a duplicate value error.

## [0.7.2] - 2026-05-25
### Fixed
- **Rate Limit Handling**: Added exponential backoff retry logic for Gemini embedding calls to handle rate limiting gracefully.


## [0.7.1] - 2026-05-25
### Fixed
- **Rebranding Fixes**: Unified duplicate `recall_by_entity` implementations into a single thread-safe, batch-loading method.
- **Bulk retrieval**: Implemented missing `get_associations_batch` in `KGManager` for bulk entity association lookup.

## [0.7.0] - 2026-05-25
### Added
- **Topological Blackboard Serialization Filtering**: Implemented context-aware blackboard property filtering inside Juno, filtering out redundant text attributes for inactive/unmentioned neighbor concepts.
- **Unified Entity Extraction**: Standardized agent recall retrieval using the native `db.extract_entities` API instead of manual blacklist/whitelist heuristics.
- **Checkpointer Prompt Alignment**: Standardized sliding window history representations across Standard, EpochDB, and Juno graph configurations to ensure completely fair benchmarking.

## [0.6.1] - 2026-05-22
### Changed
- **Documentation Overhaul**: Audited and aligned all version references across README, how_it_works, benchmarks, examples, and lockfiles to target v0.6.1.
- **Version Bump**: Official transition to v0.6.1.

## [0.6.0] - 2026-05-16
### Added
- **Analytical Cold Tier**: Fully eliminated DuckDB dependency, replacing the cold tier analytical engine with a native PyArrow-based Scalar Handler for high-performance cross-epoch scanning and numeric aggregation.
- **Parallel Retrieval**: Implemented `ThreadPoolExecutor` in `RetrievalManager` for concurrent historical epoch scanning, significantly reducing latency for multi-epoch queries.
- **Dynamic Signal-to-Noise**: Replaced hardcoded RRF thresholds with a dynamic filtering mechanism and "soft demotion" (0.1x) to preserve context while prioritizing strong signals.
- **Improved Topic Boosting**: Transitioned to cumulative boosting for intent alignment (+15.0) and narrow entity matches (+10.0), improving retrieval precision for complex queries.
- **Quantitative Data Support**: Native support for Scalars, Time-Series, and Constraints.
- **Advanced Indexing**: Integrated B-trees for scalar range queries and R-trees for temporal series indexing.
- **SAT Solver Integration**: Integrated `z3-solver` for logical constraint feasibility checking.
- **Quantitative Intervals**: Replace R-tree with 1D IntervalTree for optimized $O(\log n + k)$ scalar range querying.
- **Dimensional Persistence**: Added `schema_registry.json` for mapping fields to base units, ensuring dimensional consistency across system restarts.
- **Reactive Cascade Graph**: `CascadeManager` dependency graph is now persisted to JSON for fast recovery of reactive constraint relationships.
- **Data Reflection**: Implemented Coefficient of Variation (CV) based statistical confidence score calculation for auto-inserting policy atoms.
- **Fork Resolvers**: Enhanced `check_feasibility` to inject fork shadow scalars before evaluating `z3` constraints.
- **Serialization Reliability**: Custom schema-based recursive serialization for `SeriesPayload` nested dataclasses, fixing `asdict()` failures.
- **Unit Mismatch Guard**: Strict dimensional rejection in `query_range` to prevent silent conversion failures.
- **Cascade Rules & Triggers**: Added a trigger mechanism in `QuantitativeIndexManager` for reactive memory updates.
- **Unit & Uncertainty Propagation**: Implemented `UnitRegistry` and uncertainty tracking for quantitative payloads.

### Changed
- **Unified Memory Atom**: Extended the atom structure to support discriminated union payloads.
- **Recall API**: Added `query_range`, `query_temporal`, and `check_feasibility` to `RetrievalManager`.
- **Retrieval Pipeline**: Updated 4-way fusion to handle typed supersession (e.g., numeric conflicts and series merging).
- **Documentation Overhaul**: Updated `README.md`, `how_it_works.md`, and examples to reflect v0.6.0 capabilities and the new Quantitative logical engine.
- **Version Bump**: Official transition to v0.6.0.

## [0.5.0] - 2026-05-02
### Added
- **Forking & Memory Branching**: Introduced `db.fork(parent_epoch_id, new_epoch_id)` to create logical forks in the memory tree. This enables memory lineage and multi-agent branching without duplicating vector storage.
- **Improved Retrieval Precision**: Further hardening of the Topic Lock mechanism for multi-hop retrieval.

### Changed
- **Documentation Overhaul**: Updated `README.md`, `how_it_works.md`, and examples to reflect v0.5.0 capabilities and the new Forking API.
- **Version Bump**: Official transition to v0.5.0.

## [0.4.6] - 2026-04-22
### Changed
- **Documentation Overhaul**: Rewrote `how_it_works.md` from scratch to accurately reflect the v0.4.5+ retrieval pipeline, architectural tiers, and Topic Lock mechanisms.
- **Improved Retrieval Clarity**: Clarified the interaction between Semantic Bootstrapping, KG Seeding, and the 4-way RRF fusion process.


## [0.4.5] - 2026-04-13
### Fixed
- **Query Entity Isolation**: The relational expansion stage was mutating `query_entities` in-place with every KG-neighbour it encountered. By the time the Topic Lock scored candidates, the original clean query intent (e.g. `{'born_in'}`) had been replaced with every entity from every atom in the candidate pool. Fixed by snapshotting `original_query_entities` as a `frozenset` before expansion begins, and using only that frozen set for Topic Lock scoring.
- **Entity Extraction Over-Matching**: `extract_entities` used a token-level fuzzy match (checking if all words of a multi-word entity appear anywhere in the query word-bag) which allowed unrelated entities like `dog`, `cat`, `Japan` to match virtually any query. Replaced with strict substring presence — entities must now literally appear in the cleaned query text.
- **Blacklist Expanded**: Added `they`, `their`, `who`, `what`, `where`, `when`, `how` to the entity blacklist, preventing common interrogative words from triggering Topic Lock boosts.
- **Benchmark Isolation**: `run_all.py` now re-initialises the `EpochDB` instance and clears the Global KG between individual benchmark runs, eliminating cross-benchmark entity count contamination.

### Changed
- **Cold Tier Precision**: Removed INT8 scalar quantization from the Cold Tier. Embeddings are now stored as full `float32` in Parquet, eliminating the 1–2% precision noise that could cause ranking flukes in high-noise scenarios.
- **Signal-to-Noise Filter**: After RRF fusion, if any atom achieves a Topic Lock score (≥ 20.0), all non-signal atoms are aggressively demoted by `1e-7`, ensuring intent-matched corrections can never be outranked by semantically adjacent noise.
- **Topic Lock Boost raised to +20.0**: Ensures a Topic-Locked atom is mathematically unreachable by pure recency or semantic rank alone.
- **Deterministic Supersession**: Supersession detection and recency ranking now use `(created_at, atom.id)` as a composite sort key, preventing non-deterministic tie-breaking when atoms have identical timestamps.

### Benchmark Results
```
  Benchmark      Metric             Score    Pass
  LoCoMo         multi-hop recall   1.000    ✓
  ConvoMem       recall@3           1.000    ✓
  LongMemEval    recall@3           1.000    ✓
  NIAH           precision@3        1.000    ✓
```

## [0.4.4] - 2026-04-13
### Added
- **Cold Tier Entity Hook**: Step 1a of the retrieval pipeline now also seeds candidates directly from the Cold Tier for matching `query_entities`, in addition to the Hot Tier. Previously, historical corrections that scored below the semantic top-K cutoff were silently excluded from the candidate pool.

## [0.4.3] - 2026-04-13
### Fixed
- **Predicate Indexing in Global KG**: Predicates are now indexed as first-class entries in `global_kg` alongside Subjects and Objects, enabling the Entity Hook to pull atoms by action/relation (e.g. `born_in`) rather than only by named entity.

## [0.4.2] - 2026-04-13

### Added
- **Async Support for LangGraph Checkpointer**: Native async methods (`aget_tuple`, `alist`, `aput`, `aput_writes`) using `asyncio.to_thread` for non-blocking I/O in agentic workflows.

## [0.4.1] - 2026-04-13
### Added
- **Entity Seeding (Topic Hook)**: Architectural upgrade to retrieval logic that seeds candidates from `query_entities` via the Global KG, ensuring relevant facts outrank semantic noise.
- **Needle in a Haystack (NIAH)**: Achieved a validated **1.000 precision@3** and **1.000 recall@3** across high-noise benchmarks.
- **Improved RRF Depth**: Increased internal candidate pool from `2x` to `10x` top_k for better rank fusion coverage.

## [0.4.0] - 2026-04-12
### Added
- **Nuclear Topic Lock**: Implemented a discrete `+5.0` additive bonus for atoms matching the query's predicate domain, ensuring factual precision in retrieval.
- **Persistent HNSW Indexing (Cold Tier)**: All historical epochs are now indexed with HNSW, transitioning retrieval from $O(N)$ linear scans to $O(\log N)$ ANN search.
- **State-Aware Supersession Filter**: Implemented logic to detect and penalize stale factual states (Subject/Predicate updates), allowing newer facts to reliably outrank old ones.
- **Persistent Saliency**: Implemented `access_deltas.json` to preserve atom access counts and importance across process restarts.
- **Strict Monotonicity**: Engine-level timestamping ensures no RRF ties and predictable recency ranking.

### Fixed
- **Self-Supersession Bug**: Fixed issue where atoms with multiple values for the same predicate (e.g., itinerary) would incorrectly penalize themselves.
- **Punctuation Extraction**: Heuristic extractor now robustly handles tokens attached to punctuation (e.g., "work?").
- **ConvoMem Recall**: Improved ConvoMem benchmark score from 0.400 to **1.000**.
- **Cold Tier Performance**: Achieved 30x performance gain in historical retrieval.

## [0.3.0] - 2026-04-10
### Added
- **INT8 Quantization**: Reduced embedding footprint by 4x.
- **LangGraph Checkpointer**: Native support for agentic workflow persistence.
- **LoCoMo Benchmark**: Initial multi-hop relational reasoning validation.

## [0.2.0] - 2026-04-09
### Added
- **Tiered Storage**: Introduction of Hot Tier (RAM) and Cold Tier (Parquet).
- **ACID WAL**: Write-Ahead Log for crash recovery.
- **Knowledge Graph Integration**: First-class support for relational triples.
