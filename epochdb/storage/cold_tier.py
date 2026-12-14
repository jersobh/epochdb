import os
import json
import heapq
import math
import threading
import uuid
import pyarrow as pa
import pyarrow.parquet as pq
import pyarrow.dataset as ds
import numpy as np
import hnswlib
from typing import List, Optional, Dict, Any, Tuple, Set, Iterable
from collections import Counter, OrderedDict, defaultdict
from epochdb.core.atom import UnifiedMemoryAtom, PayloadType, MemoryType, ScalarPayload, SeriesPayload, SeriesPoint, ConstraintPayload
from epochdb.core.units import UnitRegistry
from epochdb.retrieval.keyword_index import (
    KeywordIndex,
    atom_text,
    score_text_overlap,
    tokenize_query_weighted as _kw_tokenize_query_weighted,
    _K1 as _BM25_K1,
    _B as _BM25_B,
)
from epochdb.storage.skill_index import skill_lookup_keys
import logging
import time

logger = logging.getLogger(__name__)


class ColdTier:
    """
    L2 Historical Archive. Resides on Disk.
    Uses Parquet format with Zstd compression and INT8 quantization.
    """

    def __init__(
        self,
        storage_dir: str,
        index_cache_size: int = 32,
        compression: str = "ZSTD",
        compression_level: int = 3,
    ):
        self.storage_dir = storage_dir
        os.makedirs(self.storage_dir, exist_ok=True)
        self._cache_lock = threading.RLock()
        self._index_cache: OrderedDict[str, hnswlib.Index] = OrderedDict()
        self._centroid_cache: Dict[str, np.ndarray] = {}
        self._row_id_cache: OrderedDict[str, Tuple[float, Dict[str, int]]] = OrderedDict()
        self._kw_cache: OrderedDict[str, Tuple[float, KeywordIndex, Dict[str, dict]]] = OrderedDict()
        self.index_cache_size = index_cache_size
        self.compression = compression
        self.compression_level = compression_level

    def _invalidate_epoch_caches(self, epoch_id: str) -> None:
        with self._cache_lock:
            self._index_cache.pop(epoch_id, None)
            self._centroid_cache.pop(epoch_id, None)
            self._row_id_cache.pop(epoch_id, None)
            self._kw_cache.pop(epoch_id, None)

    def _get_index(self, epoch_id: str, dim: int, min_ef: int = 256) -> Optional[hnswlib.Index]:
        """Fetch index from cache or load from disk (thread-safe)."""
        with self._cache_lock:
            cached = self._index_cache.get(epoch_id)
            if cached is not None:
                self._index_cache.move_to_end(epoch_id)
                if min_ef > 256:
                    try:
                        cached.set_ef(min_ef)
                    except Exception:
                        pass
                return cached

        index_path = os.path.join(self.storage_dir, f"{epoch_id}.hnsw")
        if not os.path.exists(index_path):
            return None

        try:
            index = hnswlib.Index(space="cosine", dim=dim)
            index.load_index(index_path)
            index.set_ef(max(256, min_ef))

            with self._cache_lock:
                if epoch_id in self._index_cache:
                    self._index_cache.move_to_end(epoch_id)
                    return self._index_cache[epoch_id]
                if len(self._index_cache) >= self.index_cache_size:
                    self._index_cache.popitem(last=False)
                self._index_cache[epoch_id] = index
                return index
        except Exception as e:
            logger.error(f"Failed to load HNSW index for {epoch_id}: {e}")
            return None

    def serialize_epoch(self, epoch_id: str, atoms: List[UnifiedMemoryAtom]):
        """Flushes hot partition to Parquet blocks."""
        if not atoms:
            return

        file_path = os.path.join(self.storage_dir, f"{epoch_id}.parquet")

        ids = [a.id for a in atoms]

        # Payloads: stored as JSON strings for safe round-trip of dicts/lists/strings.
        payloads = []
        for a in atoms:
            try:
                payloads.append(json.dumps(a.payload))
            except (TypeError, ValueError):
                payloads.append(json.dumps(str(a.payload)))

        # Full F32 precision for embeddings to eliminate quantization noise
        embeddings = [a.embedding.tolist() for a in atoms]
        created_ats = [a.created_at for a in atoms]
        access_counts = [a.access_count for a in atoms]
 
        # Triples: stored as JSON arrays (list-of-lists) for safe round-trip.
        # This handles entity strings with quotes, backslashes, or unicode correctly.
        triples_json = []
        for a in atoms:
            try:
                triples_json.append(json.dumps([list(t) for t in a.triples]))
            except (TypeError, ValueError):
                triples_json.append("[]")
 
        # Metadata: stored as JSON strings
        metadatas_json = [json.dumps(a.metadata) for a in atoms]
        memory_types = [
            (a.memory_type.value if getattr(a, "memory_type", None) else "general")
            for a in atoms
        ]

        schema = pa.schema(
            [
                ("id", pa.string()),
                ("payload", pa.string()),
                ("embedding", pa.list_(pa.float32())),
                ("triples", pa.string()),
                ("created_at", pa.float64()),
                ("access_count", pa.int64()),
                ("epoch_id", pa.string()),
                ("payload_type", pa.string()),
                ("scalar_value", pa.float64()),
                ("scalar_unit", pa.string()),
                ("scalar_uncertainty_low", pa.float64()),
                ("scalar_uncertainty_high", pa.float64()),
                ("series_points", pa.list_(pa.struct([
                    ("timestamp", pa.float64()), 
                    ("value", pa.float64()), 
                    ("uncertainty_low", pa.float64()),
                    ("uncertainty_high", pa.float64())
                ]))),
                ("series_interpolation", pa.string()),
                ("series_aggregation", pa.string()),
                ("series_window", pa.string()),
                ("constraint_expr", pa.string()),
                ("metadata", pa.string()),
                ("memory_type", pa.string()),
            ]
        )

        table = pa.table(
            {
                "id": ids,
                "payload": payloads,
                "embedding": embeddings,
                "triples": triples_json,
                "created_at": created_ats,
                "access_count": access_counts,
                "epoch_id": [epoch_id] * len(atoms),
                "payload_type": [a.payload_type.value for a in atoms],
                "scalar_value": [a.payload.value if a.payload_type == PayloadType.SCALAR else None for a in atoms],
                "scalar_unit": [a.payload.unit if a.payload_type in (PayloadType.SCALAR, PayloadType.SERIES) else None for a in atoms],
                "scalar_uncertainty_low": [a.payload.uncertainty_low if a.payload_type == PayloadType.SCALAR else None for a in atoms],
                "scalar_uncertainty_high": [a.payload.uncertainty_high if a.payload_type == PayloadType.SCALAR else None for a in atoms],
                "series_points": [
                    [{"timestamp": p.timestamp, "value": p.value, "uncertainty_low": p.uncertainty_low, "uncertainty_high": p.uncertainty_high} for p in a.payload.points]
                    if a.payload_type == PayloadType.SERIES else None for a in atoms
                ],
                "series_interpolation": [a.payload.interpolation if a.payload_type == PayloadType.SERIES else None for a in atoms],
                "series_aggregation": [a.payload.aggregation if a.payload_type == PayloadType.SERIES else None for a in atoms],
                "series_window": [a.payload.window if a.payload_type == PayloadType.SERIES else None for a in atoms],
                "constraint_expr": [json.dumps(a.payload.expression) if a.payload_type == PayloadType.CONSTRAINT else None for a in atoms],
                "metadata": metadatas_json,
                "memory_type": memory_types,
            },
            schema=schema,
        )
 
        temp_file_path = file_path + ".tmp"
        try:
            write_kwargs = {"compression": self.compression}
            if self.compression_level is not None:
                write_kwargs["compression_level"] = self.compression_level
            pq.write_table(table, temp_file_path, **write_kwargs)
            os.replace(temp_file_path, file_path)
            logger.info(f"Serialized {len(atoms)} atoms to {file_path}")
        except Exception as e:
            if os.path.exists(temp_file_path):
                try:
                    os.remove(temp_file_path)
                except OSError:
                    pass
            logger.error(f"Failed to serialize epoch {epoch_id} to {file_path}: {e}")
            raise e
 
        # --- Persistent HNSW Index for this Epoch ---
        self._invalidate_epoch_caches(epoch_id)
        embeddings_f32 = np.array([a.embedding for a in atoms], dtype=np.float32)
        self._build_hnsw_index(epoch_id, embeddings_f32)
        self._write_centroid(epoch_id, embeddings_f32)

    def _build_hnsw_index(self, epoch_id: str, embeddings: np.ndarray):
        """Builds and saves an hnswlib index for an epoch's embeddings."""
        if embeddings.size == 0:
            return

        num_elements, dim = embeddings.shape
        index_path = os.path.join(self.storage_dir, f"{epoch_id}.hnsw")
        temp_index_path = index_path + ".tmp"

        try:
            # Use cosine space to match HotTier.
            index = hnswlib.Index(space="cosine", dim=dim)
            index.init_index(max_elements=num_elements, ef_construction=200, M=16)
            
            # Map labels to row indices (0 to N-1).
            labels = np.arange(num_elements)
            index.add_items(embeddings, labels)
            
            index.save_index(temp_index_path)
            os.replace(temp_index_path, index_path)
            logger.info(f"Saved HNSW index to {index_path}")
        except Exception as e:
            if os.path.exists(temp_index_path):
                try:
                    os.remove(temp_index_path)
                except OSError:
                    pass
            logger.error(f"Failed to build HNSW index for {epoch_id}: {e}")

    def _centroid_path(self, epoch_id: str) -> str:
        return os.path.join(self.storage_dir, f"{epoch_id}.centroid.npy")

    def _write_centroid(self, epoch_id: str, embeddings: np.ndarray) -> None:
        """Persist the L2-normalised mean embedding of an epoch for probe routing."""
        if embeddings is None or getattr(embeddings, "size", 0) == 0:
            return
        try:
            centroid = np.mean(np.asarray(embeddings, dtype=np.float32), axis=0)
            norm = float(np.linalg.norm(centroid))
            if norm > 1e-10:
                centroid = centroid / norm
            centroid_f32 = centroid.astype(np.float32)
            np.save(self._centroid_path(epoch_id), centroid_f32)
            with self._cache_lock:
                self._centroid_cache[epoch_id] = centroid_f32
        except Exception as e:
            logger.error(f"Failed to write centroid for {epoch_id}: {e}")

    def get_centroid(self, epoch_id: str) -> Optional[np.ndarray]:
        """Load or lazily backfill the epoch centroid used for cold-tier probing."""
        with self._cache_lock:
            cached = self._centroid_cache.get(epoch_id)
            if cached is not None:
                return cached
        path = self._centroid_path(epoch_id)
        if os.path.exists(path):
            try:
                centroid = np.load(path).astype(np.float32).reshape(-1)
                with self._cache_lock:
                    self._centroid_cache[epoch_id] = centroid
                return centroid
            except Exception as e:
                logger.error(f"Failed to load centroid for {epoch_id}: {e}")
        centroid = self._compute_centroid(epoch_id)
        if centroid is not None:
            with self._cache_lock:
                self._centroid_cache[epoch_id] = centroid
            try:
                np.save(path, centroid)
            except Exception as e:
                logger.error(f"Failed to backfill centroid for {epoch_id}: {e}")
        return centroid

    def _compute_centroid(self, epoch_id: str) -> Optional[np.ndarray]:
        file_path = os.path.join(self.storage_dir, f"{epoch_id}.parquet")
        if not os.path.exists(file_path):
            return None
        try:
            table = pq.read_table(file_path, columns=["embedding"])
            embeddings = np.array(table["embedding"].to_pylist(), dtype=np.float32)
            if embeddings.size == 0:
                return None
            centroid = np.mean(embeddings, axis=0)
            norm = float(np.linalg.norm(centroid))
            if norm > 1e-10:
                centroid = centroid / norm
            return centroid.astype(np.float32)
        except Exception as e:
            logger.error(f"Failed to compute centroid for {epoch_id}: {e}")
            return None

    def get_epochs_by_mtime(self, descending: bool = True) -> List[str]:
        """Epoch ids sorted by parquet modification time (newest first by default)."""
        scored = []
        for epoch_id in self.get_all_epochs():
            path = os.path.join(self.storage_dir, f"{epoch_id}.parquet")
            try:
                mtime = os.path.getmtime(path)
            except OSError:
                mtime = 0.0
            scored.append((mtime, epoch_id))
        scored.sort(key=lambda x: x[0], reverse=descending)
        return [epoch_id for _, epoch_id in scored]

    def load_epoch(self, epoch_id: str) -> List[UnifiedMemoryAtom]:
        file_path = os.path.join(self.storage_dir, f"{epoch_id}.parquet")
        if not os.path.exists(file_path):
            return []

        try:
            table = pq.read_table(file_path)
            rows = table.to_pylist()
            atoms = []
            for row in rows:
                atoms.append(self._row_to_atom(row))
            return atoms
        except Exception as e:
            logger.error(f"Failed to load epoch {epoch_id} from {file_path}: {e}")
            return []

    def search_epoch(
        self, epoch_id: str, query_emb: np.ndarray, top_k: int = 5
    ) -> List[UnifiedMemoryAtom]:
        """Queries an epoch using HNSW index; falls back to linear scan if unavailable."""
        file_path = os.path.join(self.storage_dir, f"{epoch_id}.parquet")
        index_path = os.path.join(self.storage_dir, f"{epoch_id}.hnsw")

        if not os.path.exists(file_path):
            return []

        # Case 1: HNSW Fast Path
        index = self._get_index(epoch_id, len(query_emb), min_ef=max(top_k, 64))
        if index:
            try:
                num_elements = index.element_count
                actual_k = min(top_k, num_elements)
                labels, distances = index.knn_query(query_emb, k=actual_k)

                # OPTIMIZATION: Use Parquet dataset to load only specific rows
                dataset = ds.dataset(file_path, format="parquet")
                indices = pa.array(labels[0].tolist(), type=pa.int64())
                rows_table = dataset.take(indices)
                rows = rows_table.to_pylist()

                return [self._row_to_atom(row) for row in rows]
            except Exception as e:
                logger.error(f"HNSW query failed for {epoch_id}, falling back to linear: {e}")

        # Case 2: Vectorized Linear Fallback (Fast Matrix Ops)
        try:
            schema = pq.read_schema(file_path)
            columns = ["embedding"]
            if "embedding_max" in schema.names:
                columns.append("embedding_max")
            table = pq.read_table(file_path, columns=columns)
            
            # Matrix-based similarity calculation
            # PyArrow fixed-size list to numpy is fast
            embeddings = np.array(table["embedding"].to_pylist(), dtype=np.float32)
            if "embedding_max" in table.column_names:
                max_vals = np.array(table["embedding_max"].to_pylist(), dtype=np.float32)[:, np.newaxis]
                embeddings = (embeddings / 127.0) * max_vals
            
            # Normalize vectors for cosine similarity
            norm_query = np.linalg.norm(query_emb) + 1e-9
            norm_embs = np.linalg.norm(embeddings, axis=1) + 1e-9
            
            similarities = np.dot(embeddings, query_emb) / (norm_embs * norm_query)
            
            # Get top K indices
            top_indices = np.argsort(similarities)[-top_k:][::-1]
            
            rows = table.take(top_indices).to_pylist()
            return [self._row_to_atom(row) for row in rows]
        except Exception as e:
            logger.error(f"Linear fallback search failed for {epoch_id} from {file_path}: {e}")
            return []

    def _get_row_id_map(self, epoch_id: str, file_path: str) -> Optional[Dict[str, int]]:
        """Cached atom_id -> parquet row_index map for O(1) targeted row loads."""
        try:
            mtime = os.path.getmtime(file_path)
        except OSError:
            return None
        with self._cache_lock:
            cached = self._row_id_cache.get(epoch_id)
            if cached is not None and cached[0] == mtime:
                self._row_id_cache.move_to_end(epoch_id)
                return cached[1]
        try:
            id_table = pq.read_table(file_path, columns=["id"])
            id_map = {aid: idx for idx, aid in enumerate(id_table["id"].to_pylist())}
        except Exception as e:
            logger.error(f"Failed to read ID column for {epoch_id} from {file_path}: {e}")
            return None
        with self._cache_lock:
            if len(self._row_id_cache) >= max(256, self.index_cache_size * 4):
                self._row_id_cache.popitem(last=False)
            self._row_id_cache[epoch_id] = (mtime, id_map)
        return id_map

    def load_atom_metadata(self, epoch_id: str, atom_ids: List[str]) -> List[UnifiedMemoryAtom]:
        """Efficiently loads specific atoms by ID from an epoch using row-index take."""
        if not atom_ids:
            return []
        file_path = os.path.join(self.storage_dir, f"{epoch_id}.parquet")
        if not os.path.exists(file_path):
            return []

        try:
            id_map = self._get_row_id_map(epoch_id, file_path)
            if id_map is None:
                return []
            indices = [id_map[aid] for aid in atom_ids if aid in id_map]
            if not indices:
                return []
            # Preserve unique row order for sequential disk reads
            unique_indices = sorted(set(indices))
            dataset = ds.dataset(file_path, format="parquet")
            rows_table = dataset.take(pa.array(unique_indices, type=pa.int64()))
            return [self._row_to_atom(row) for row in rows_table.to_pylist()]
        except Exception as e:
            logger.error(f"Failed to load atom metadata for {epoch_id} from {file_path}: {e}")
            return []

    def _row_to_atom(self, row: dict) -> UnifiedMemoryAtom:
        """Helper to convert a parquet row dict to UnifiedMemoryAtom.

        Embedding (and some scalar columns) may be omitted by column-pruned
        readers such as ``search_keyword`` — fill safe defaults so lexical
        hits still reconstruct as atoms.
        """
        # Dequantize INT8 embedding when present; keyword scans skip it.
        if "embedding" in row and row["embedding"] is not None:
            emb = np.array(row["embedding"], dtype=np.float32)
            if row.get("embedding_max") is not None:
                emb = (emb / 127.0) * row["embedding_max"]
        else:
            emb = np.array([], dtype=np.float32)

        ptype_str = row.get("payload_type", "text")
        ptype = PayloadType(ptype_str)
        payload = row.get("payload")
        created_at = float(row["created_at"]) if row.get("created_at") is not None else 0.0

        # Restore triples
        triples = []
        if "triples" in row and row["triples"] is not None:
            try:
                triples = json.loads(row["triples"])
            except json.JSONDecodeError:
                pass

        # Restore typed payload from quantitative columns if available
        if ptype == PayloadType.SCALAR:
            payload = ScalarPayload(
                value=row["scalar_value"],
                unit=row["scalar_unit"],
                uncertainty_low=row.get("scalar_uncertainty_low", 0.0),
                uncertainty_high=row.get("scalar_uncertainty_high", 0.0),
                timestamp=created_at,
            )
        elif ptype == PayloadType.SERIES:
            points = []
            for p in (row["series_points"] or []):
                points.append(SeriesPoint(
                    timestamp=p["timestamp"],
                    value=p["value"],
                    uncertainty_low=p.get("uncertainty_low", 0.0),
                    uncertainty_high=p.get("uncertainty_high", 0.0),
                ))
            payload = SeriesPayload(
                points=points,
                unit=row["scalar_unit"], # Shared column for unit
                interpolation=row.get("series_interpolation", "linear"),
                aggregation=row.get("series_aggregation", "mean"),
                window=row.get("series_window", "1h"),
            )
        elif ptype == PayloadType.CONSTRAINT:
            try:
                expr = json.loads(row["constraint_expr"])
            except Exception:
                expr = {}
            payload = ConstraintPayload(expression=expr)
        else:
            try:
                payload = json.loads(row["payload"])
            except (json.JSONDecodeError, TypeError):
                payload = row.get("payload")

        # Restore metadata
        metadata = {}
        if "metadata" in row and row["metadata"] is not None:
            try:
                metadata = json.loads(row["metadata"])
            except json.JSONDecodeError:
                pass

        # Restore memory_type (older parquet files omit the column)
        mt_str = row.get("memory_type") or metadata.get("type") or "general"
        # Skills stored as process_summary still count as skill
        if mt_str in ("process_summary", "skill"):
            mt_str = "skill"
        try:
            memory_type = MemoryType(mt_str)
        except ValueError:
            memory_type = MemoryType.GENERAL

        return UnifiedMemoryAtom(
            id=row["id"],
            payload=payload,
            payload_type=ptype,
            embedding=emb,
            triples=triples,
            created_at=created_at,
            access_count=int(row["access_count"] or 0) if row.get("access_count") is not None else 0,
            epoch_id=row.get("epoch_id") or "active",
            metadata=metadata,
            memory_type=memory_type,
        )

    def get_total_atoms(self) -> int:
        """Efficiently counts all atoms in the cold tier using Parquet metadata."""
        count = 0
        if not os.path.exists(self.storage_dir):
            return 0
        for f in os.listdir(self.storage_dir):
            if f.endswith(".parquet"):
                try:
                    # read_metadata only reads the footer, very fast.
                    metadata = pq.read_metadata(os.path.join(self.storage_dir, f))
                    count += metadata.num_rows
                except Exception:
                    continue
        return count

    def get_all_epochs(self) -> List[str]:
        epochs = []
        if not os.path.exists(self.storage_dir):
            return epochs
        for f in os.listdir(self.storage_dir):
            if f.endswith(".parquet"):
                epoch_id = f[: -len(".parquet")]
                epochs.append(epoch_id)
        return epochs

    def _get_epoch_keyword_index(
        self, epoch_id: str
    ) -> Optional[Tuple[KeywordIndex, Dict[str, dict]]]:
        """Load or return cached (KeywordIndex, rows_by_id) for an epoch (no embeddings)."""
        file_path = os.path.join(self.storage_dir, f"{epoch_id}.parquet")
        if not os.path.exists(file_path):
            return None
        try:
            mtime = os.path.getmtime(file_path)
        except OSError:
            return None

        with self._cache_lock:
            cached = self._kw_cache.get(epoch_id)
            if cached is not None and cached[0] == mtime:
                self._kw_cache.move_to_end(epoch_id)
                return cached[1], cached[2]

        try:
            schema = pq.read_schema(file_path)
            # Skip embedding on purpose — lexical scoring only needs text.
            columns = [
                "id",
                "payload",
                "payload_type",
                "metadata",
                "created_at",
                "access_count",
                "epoch_id",
            ]
            columns = [c for c in columns if c in schema.names]
            if "memory_type" in schema.names:
                columns.append("memory_type")
            if "triples" in schema.names:
                columns.append("triples")
            table = pq.read_table(file_path, columns=columns)
        except Exception as exc:
            logger.error("Keyword search failed for epoch %s: %s", epoch_id, exc)
            return None

        kw_idx = KeywordIndex()
        rows_by_id: Dict[str, dict] = {}
        for row in table.to_pylist():
            aid = row["id"]
            rows_by_id[aid] = row
            raw_payload = row.get("payload")
            if isinstance(raw_payload, str):
                try:
                    decoded = json.loads(raw_payload)
                    text = decoded if isinstance(decoded, str) else str(decoded)
                except (json.JSONDecodeError, TypeError):
                    text = raw_payload
            else:
                text = atom_text(raw_payload)
            kw_idx.index(aid, text)

        with self._cache_lock:
            if len(self._kw_cache) >= max(256, self.index_cache_size * 4):
                self._kw_cache.popitem(last=False)
            self._kw_cache[epoch_id] = (mtime, kw_idx, rows_by_id)
        return kw_idx, rows_by_id

    def search_keyword(
        self,
        query_text: str,
        epochs: Optional[List[str]] = None,
        top_k: int = 50,
    ) -> List[Tuple[UnifiedMemoryAtom, float]]:
        """Global BM25 lexical search over cached per-epoch cold indices (no embeddings loaded)."""
        if not query_text or not query_text.strip():
            return []

        term_weights, substantive = _kw_tokenize_query_weighted(query_text)
        target_epochs = epochs if epochs is not None else self.get_all_epochs()
        if not target_epochs:
            return []

        loaded: List[Tuple[str, KeywordIndex, Dict[str, dict]]] = []
        n_docs = 0
        total_doc_len = 0
        for epoch_id in target_epochs:
            entry = self._get_epoch_keyword_index(epoch_id)
            if entry is None:
                continue
            kw_idx, rows_by_id = entry
            n_docs += len(kw_idx)
            total_doc_len += kw_idx._total_doc_len
            loaded.append((epoch_id, kw_idx, rows_by_id))

        if not loaded or n_docs == 0:
            return []

        scores: Dict[Tuple[int, str], float] = defaultdict(float)
        matched_substantive: Set[Tuple[int, str]] = set()
        if term_weights:
            avgdl = (total_doc_len / n_docs) if n_docs else 1.0
            k1_1 = _BM25_K1 + 1.0
            k1_base = _BM25_K1 * (1.0 - _BM25_B)
            k1_b_inv_avgdl = (_BM25_K1 * _BM25_B) / (avgdl or 1.0)

            for term, q_weight in term_weights.items():
                df = 0
                matching_eps = []
                for ep_idx, (_, kw_idx, _) in enumerate(loaded):
                    posting = kw_idx._postings.get(term)
                    if posting:
                        df += len(posting)
                        matching_eps.append((ep_idx, kw_idx, posting))
                if not df:
                    continue
                if n_docs >= 6 and (df / n_docs) > 0.70 and term not in substantive:
                    continue
                idf_scaled = math.log(1.0 + (n_docs - df + 0.5) / (df + 0.5)) * k1_1 * q_weight
                is_sub = term in substantive
                for ep_idx, kw_idx, posting in matching_eps:
                    doc_lengths = kw_idx._doc_lengths
                    for aid, tf in posting.items():
                        denom = tf + k1_base + k1_b_inv_avgdl * doc_lengths[aid]
                        key = (ep_idx, aid)
                        scores[key] += (idf_scaled * tf) / denom
                        if is_sub:
                            matched_substantive.add(key)

        if matched_substantive:
            scores = {k: sc for k, sc in scores.items() if k in matched_substantive}
        elif substantive and len(term_weights) > 1:
            scores.clear()

        if scores:
            if len(scores) <= top_k:
                ranked = sorted(scores.items(), key=lambda item: item[1], reverse=True)
            else:
                ranked = heapq.nlargest(top_k, scores.items(), key=lambda item: item[1])
            results: List[Tuple[UnifiedMemoryAtom, float]] = []
            seen_ids: Set[str] = set()
            for (ep_idx, aid), score in ranked:
                if aid in seen_ids:
                    continue
                seen_ids.add(aid)
                epoch_id, _, rows_by_id = loaded[ep_idx]
                row = rows_by_id.get(aid)
                if row is not None:
                    atom = self._row_to_atom(row)
                    atom.epoch_id = epoch_id
                    results.append((atom, score))
            return results

        # Extremely small corpora: fall back to overlap so we never return empty
        # when a token match exists.
        hits: List[Tuple[UnifiedMemoryAtom, float]] = []
        for epoch_id, _, rows_by_id in loaded:
            for row in rows_by_id.values():
                atom = self._row_to_atom(row)
                atom.epoch_id = epoch_id
                score = score_text_overlap(query_text, atom_text(atom.payload))
                if score > 0:
                    hits.append((atom, score))
        hits.sort(key=lambda item: item[1], reverse=True)
        return hits[:top_k]

    def _row_is_skill(self, row: dict) -> bool:
        metadata: Dict[str, Any] = {}
        if row.get("metadata") is not None:
            try:
                metadata = json.loads(row["metadata"])
            except json.JSONDecodeError:
                metadata = {}

        mt_str = row.get("memory_type") or metadata.get("type") or "general"
        if mt_str in ("process_summary", "skill"):
            return True
        return metadata.get("type") in ("skill", "process_summary") or bool(metadata.get("skill_name"))

    def list_skill_atom_refs(self) -> List[Tuple[str, str]]:
        """Return (atom_id, epoch_id) pairs for skill memories in cold storage."""
        refs: List[Tuple[str, str]] = []
        for epoch_id in self.get_all_epochs():
            file_path = os.path.join(self.storage_dir, f"{epoch_id}.parquet")
            if not os.path.exists(file_path):
                continue
            try:
                schema = pq.read_schema(file_path)
                columns = ["id", "metadata"]
                if "memory_type" in schema.names:
                    columns.append("memory_type")
                table = pq.read_table(file_path, columns=columns)
            except Exception as exc:
                logger.error("Skill index scan failed for epoch %s: %s", epoch_id, exc)
                continue

            for row in table.to_pylist():
                if self._row_is_skill(row):
                    refs.append((row["id"], epoch_id))

        return refs

    def resolve_skill_name(self, needle: str) -> Optional[Tuple[str, str]]:
        """Resolve a skill name/id to (atom_id, epoch_id) in cold storage."""
        key = (needle or "").strip().lower()
        if not key:
            return None

        for atom_id, epoch_id in self.list_skill_atom_refs():
            atoms = self.load_atom_metadata(epoch_id, [atom_id])
            if not atoms:
                continue
            if key in skill_lookup_keys(atoms[0]):
                return atom_id, epoch_id
        return None

    def compact(
        self,
        active_epoch_id: str,
        kg_manager: Any,
        deleted_atom_ids: Optional[Set[str]] = None,
    ) -> Optional[str]:
        """
        Consolidates historical Parquet files, removes soft- and hard-deleted
        memories, resolves supersession, and rebuilds vector index.

        Prior compacted_* archives are included so hard-deleted rows already
        rewritten into a consolidated file can still be purged.
        """
        logger.info("Starting historical archive compaction...")
        hard_deleted = set(deleted_atom_ids or ())

        epochs = self.get_all_epochs()
        # Exclude only the active epoch; fold prior compacted archives in so
        # hard deletes and later soft-delete tombstones can rewrite them.
        epochs = [e for e in epochs if e != active_epoch_id]

        if not epochs:
            logger.info("No historical epochs found to compact.")
            return None

        all_atoms = []
        for epoch in epochs:
            try:
                all_atoms.extend(self.load_epoch(epoch))
            except Exception as e:
                logger.error(f"Failed to load epoch {epoch} during compaction: {e}")

        if not all_atoms:
            logger.info("No atoms found in historical epochs.")
            return None

        # Filter out hard-deleted, soft-deleted and superseded atoms.
        # Process in reverse order (newest first) to easily identify superseded ones.
        all_atoms.sort(key=lambda a: a.created_at, reverse=True)

        pruned_count = 0
        pruned_ids = []
        active_states = {}
        final_atoms = []
        seen_ids = set()

        for atom in all_atoms:
            if atom.id in hard_deleted:
                pruned_count += 1
                pruned_ids.append(atom.id)
                continue

            if atom.id in seen_ids:
                pruned_count += 1
                pruned_ids.append(atom.id)
                continue
            seen_ids.add(atom.id)

            if atom.metadata.get("_deleted"):
                pruned_count += 1
                pruned_ids.append(atom.id)
                continue

            from epochdb.core.predicates import NON_SUPERSEDING_PREDICATES

            is_superseded = False
            for s, p, o in atom.triples:
                p_l = str(p).lower()
                if p_l in NON_SUPERSEDING_PREDICATES:
                    continue
                state_key = (str(s).lower(), p_l)
                if state_key in active_states:
                    active_atom = active_states[state_key]
                    if atom.payload_type == PayloadType.SCALAR and active_atom.payload_type == PayloadType.SCALAR:
                        if atom.payload.value != active_atom.payload.value:
                            is_superseded = True
                    elif atom.payload_type == PayloadType.CONSTRAINT and active_atom.payload_type == PayloadType.CONSTRAINT:
                        if atom.payload.expression == active_atom.payload.expression:
                            is_superseded = True
                    elif (
                        atom.payload_type == PayloadType.TEXT
                        and active_atom.payload_type == PayloadType.TEXT
                    ):
                        # Intentional text updates of the same fact (e.g. description)
                        # still collapse on compact; typing/associative preds are exempt above.
                        is_superseded = True
                else:
                    active_states[state_key] = atom

            if is_superseded:
                pruned_count += 1
                pruned_ids.append(atom.id)
            else:
                final_atoms.append(atom)

        # Restore chronological order
        final_atoms.reverse()

        logger.info(
            f"Compaction: loaded {len(all_atoms)} atoms, pruned {pruned_count} "
            f"(hard-deleted/deleted/superseded), keeping {len(final_atoms)}."
        )

        # Update database associations
        if pruned_ids:
            kg_manager.remove_associations(pruned_ids)

        if not final_atoms:
            # Clean up all old files if nothing is left
            self._cleanup_epochs(epochs)
            return None

        # Write consolidated epoch (include hex suffix so same-second compacts
        # cannot collide with / delete the archive we just published).
        compacted_epoch_id = f"compacted_{int(time.time())}_{uuid.uuid4().hex[:8]}"
        self.serialize_epoch(compacted_epoch_id, final_atoms)

        # Update the epoch_id for the consolidated atoms in the global kg database
        kg_manager.update_epoch_ids(epochs, compacted_epoch_id)

        # Clean up old files (never the newly written archive)
        self._cleanup_epochs([e for e in epochs if e != compacted_epoch_id])

        # Clear local caches
        with self._cache_lock:
            self._index_cache.clear()
            self._centroid_cache.clear()
            self._row_id_cache.clear()
            self._kw_cache.clear()

        logger.info(f"Compaction completed. Consolidated into {compacted_epoch_id}.")
        return compacted_epoch_id
        
    def _cleanup_epochs(self, epochs: List[str]):
        """Delete Parquet and HNSW files for given epochs."""
        for epoch in epochs:
            self._invalidate_epoch_caches(epoch)
            for ext in (".parquet", ".hnsw", ".centroid.npy"):
                p = os.path.join(self.storage_dir, f"{epoch}{ext}")
                if os.path.exists(p):
                    try:
                        os.remove(p)
                    except OSError as e:
                        logger.error(f"Failed to delete {p} during compaction cleanup: {e}")

class ColdTierAnalytics:
    """Analytical engine over cold tier using PyArrow and UnitRegistry."""
    def __init__(self, storage_dir: str):
        self.storage_dir = storage_dir
        self.unit_registry = UnitRegistry()

    def _get_dataset_table(self, field: str, entity: str) -> Optional[pa.Table]:
        """Scans parquet files and filters by triples (LIKE-ish match)."""
        if not os.path.exists(self.storage_dir):
            return None
        
        try:
            # Important: Filter for .parquet files specifically, otherwise ds.dataset 
            # tries to read metadata.json and other control files.
            parquet_files = [
                os.path.join(self.storage_dir, f) 
                for f in os.listdir(self.storage_dir) 
                if f.endswith(".parquet")
            ]
            if not parquet_files:
                return None
                
            dataset = ds.dataset(parquet_files, format="parquet")
            # We filter for records that have a scalar value and match the entity/field in triples
            scanner = dataset.scanner(columns=[
                "id", "scalar_value", "scalar_unit", "triples", "created_at"
            ])
            table = scanner.to_table()
            
            import pyarrow.compute as pc
            # Basic substring filtering for triples JSON
            mask = pc.and_(
                pc.is_valid(table["scalar_value"]),
                pc.and_(
                    pc.match_substring(table["triples"], entity),
                    pc.match_substring(table["triples"], field)
                )
            )
            return table.filter(mask)
        except Exception as e:
            logger.error(f"Failed to scan cold tier for analytics: {e}")
            return None

    def query_trend(self, field: str, entity: str) -> Dict[str, Any]:
        """Detect trends (slope, min, max, std) for a scalar field with unit normalization."""
        table = self._get_dataset_table(field, entity)
        if table is None or len(table) == 0:
            return {}

        # 1. Normalize Units
        # We pick the first record's unit as the base for this trend, or use a schema if we had one.
        # For simplicity, we'll normalize everything to the unit of the first record found.
        base_unit = table["scalar_unit"][0].as_py()
        
        raw_vals = table["scalar_value"].to_numpy()
        raw_units = table["scalar_unit"].to_pylist()
        times = table["created_at"].to_numpy()
        
        normalized_vals = []
        for v, u in zip(raw_vals, raw_units):
            if u == base_unit:
                normalized_vals.append(v)
            else:
                normalized_vals.append(self.unit_registry.convert(v, u, base_unit))
        
        vals = np.array(normalized_vals)
        
        # 2. Compute Stats
        mean_val = np.mean(vals)
        min_val = np.min(vals)
        max_val = np.max(vals)
        std_val = np.std(vals)
        
        # regr_slope (y = vals, x = times)
        if len(vals) > 1:
            try:
                slope, _ = np.polyfit(times, vals, 1)
            except:
                slope = 0.0
        else:
            slope = 0.0
            
        return {
            "mean": float(mean_val),
            "min": float(min_val),
            "max": float(max_val),
            "slope": float(slope),
            "std": float(std_val),
            "unit": base_unit
        }

    def detect_anomalies(self, field: str, entity: str, sigma: float = 3.0) -> List[Dict[str, Any]]:
        """Detect anomalies in a scalar field using normalized standard deviation."""
        trend = self.query_trend(field, entity)
        if not trend: return []
        
        avg = trend["mean"]
        std = trend["std"]
        base_unit = trend["unit"]
        
        threshold_low = avg - sigma * std
        threshold_high = avg + sigma * std
        
        # Scan again to find specific anomalies (or we could have kept the table)
        table = self._get_dataset_table(field, entity)
        if not table: return []
        
        anomalies = []
        for row in table.to_pylist():
            val = row["scalar_value"]
            unit = row["scalar_unit"]
            if unit != base_unit:
                val = self.unit_registry.convert(val, unit, base_unit)
            
            if val < threshold_low or val > threshold_high:
                anomalies.append({
                    "id": row["id"],
                    "value": val,
                    "timestamp": row["created_at"],
                    "unit": base_unit
                })
        return anomalies

    def query_sql(
        self,
        sql: str,
        deleted_atom_ids: Optional[Iterable[str]] = None,
    ) -> List[Dict[str, Any]]:
        """Executes a SQL query over Cold Tier Parquet archives using DuckDB."""
        table = self.query_sql_table(sql, deleted_atom_ids=deleted_atom_ids)
        if table is None:
            return []
        return table.to_pylist()

    def query_sql_table(
        self,
        sql: str,
        deleted_atom_ids: Optional[Iterable[str]] = None,
    ) -> Optional[pa.Table]:
        """Executes a SQL query over Cold Tier Parquet archives using DuckDB, returning a PyArrow Table."""
        try:
            import duckdb
        except ImportError:
            raise ImportError(
                "duckdb package is required for SQL querying over Cold Tier archives. "
                "Install it via 'pip install duckdb' or 'poetry add duckdb'."
            )

        if not os.path.exists(self.storage_dir):
            return None

        parquet_files = [
            os.path.join(self.storage_dir, f)
            for f in os.listdir(self.storage_dir)
            if f.endswith(".parquet")
        ]
        if not parquet_files:
            return None

        con = duckdb.connect()
        try:
            # DuckDB rejects prepared params in CREATE VIEW; escape the path
            # (storage_dir is local) and bind hard-delete IDs via a relation.
            glob_path = os.path.join(self.storage_dir, "*.parquet").replace("'", "''")
            hard_deleted = list(deleted_atom_ids or ())
            if hard_deleted:
                tombstones = pa.table({"id": pa.array(hard_deleted, type=pa.string())})
                con.register("_epochdb_hard_deleted", tombstones)
                con.execute(
                    "CREATE VIEW cold_tier AS "
                    f"SELECT * FROM read_parquet('{glob_path}') "
                    "WHERE id NOT IN (SELECT id FROM _epochdb_hard_deleted)"
                )
            else:
                con.execute(
                    f"CREATE VIEW cold_tier AS SELECT * FROM read_parquet('{glob_path}')"
                )
            return con.sql(sql).to_arrow_table()
        except Exception as e:
            logger.error(f"DuckDB query execution error: {e}")
            raise
        finally:
            con.close()

    def query_sql_df(
        self,
        sql: str,
        deleted_atom_ids: Optional[Iterable[str]] = None,
    ):
        """Executes a SQL query over Cold Tier Parquet archives using DuckDB, returning a DataFrame if pandas is installed."""
        table = self.query_sql_table(sql, deleted_atom_ids=deleted_atom_ids)
        if table is None:
            return None
        try:
            return table.to_pandas()
        except Exception:
            return table

