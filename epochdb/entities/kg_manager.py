import sqlite3
import os
import re
import logging
import time
import threading
from collections import defaultdict
from typing import List, Tuple, Dict, Optional, Set

logger = logging.getLogger(__name__)
_ENT_TOKEN_RE = re.compile(r"[a-z0-9]+")

class KGManager:
    """
    Manages the Global Entity Index (Knowledge Graph) using SQLite.
    Provides 'Disk-Direct' relational lookups without loading the whole graph into RAM.
    """

    def __init__(self, db_path: str):
        self.db_path = db_path
        self._conn = sqlite3.connect(self.db_path, check_same_thread=False)
        self._lock = threading.Lock()
        # In-memory entity index for O(1) candidate lookup (avoids SQLite LIKE table scans)
        self._entity_cache_ready = False
        self._entity_cache_version: Optional[int] = None
        self._all_entities: Set[str] = set()
        self._entity_lower_map: Dict[str, str] = {}
        self._entity_token_index: Dict[str, Set[str]] = defaultdict(set)
        self._paren_entities: Set[str] = set()
        self._setup_db()

    def _index_entity_in_mem(self, entity: str) -> None:
        if not entity or entity.startswith("CLAIM:") or entity in self._all_entities:
            return
        self._all_entities.add(entity)
        ent_l = entity.lower()
        self._entity_lower_map[entity] = ent_l
        if "(" in ent_l and ")" in ent_l:
            self._paren_entities.add(entity)
        for tok in _ENT_TOKEN_RE.findall(ent_l):
            if len(tok) >= 2:
                self._entity_token_index[tok].add(entity)

    def _invalidate_entity_cache(self) -> None:
        self._entity_cache_ready = False
        self._entity_cache_version = None
        self._all_entities.clear()
        self._entity_lower_map.clear()
        self._entity_token_index.clear()
        self._paren_entities.clear()

    def _ensure_entity_cache_locked(self) -> None:
        cursor = self._conn.cursor()
        cursor.execute("PRAGMA data_version")
        row = cursor.fetchone()
        ver = int(row[0]) if row else None
        if self._entity_cache_ready and ver == self._entity_cache_version:
            return
        self._all_entities.clear()
        self._entity_lower_map.clear()
        self._entity_token_index.clear()
        self._paren_entities.clear()
        cursor.execute("SELECT DISTINCT entity FROM kg_index WHERE entity NOT LIKE 'CLAIM:%'")
        for (ent,) in cursor.fetchall():
            self._index_entity_in_mem(ent)
        self._entity_cache_ready = True
        self._entity_cache_version = ver

    def _setup_db(self):
        """Initialize schema and indices."""
        with self._lock:
            cursor = self._conn.cursor()
            cursor.execute("PRAGMA journal_mode = WAL")
            cursor.execute("PRAGMA synchronous = NORMAL")
            cursor.execute("PRAGMA busy_timeout = 60000")
            cursor.execute("PRAGMA wal_autocheckpoint = 1000")
            cursor.execute("""
                CREATE TABLE IF NOT EXISTS kg_index (
                    entity TEXT,
                    atom_id TEXT,
                    epoch_id TEXT,
                    UNIQUE(entity, atom_id, epoch_id)
                )
            """)
            # Index for fast entity lookups (Stage 1a and Stage 3)
            cursor.execute("CREATE INDEX IF NOT EXISTS idx_entity ON kg_index (entity)")
            cursor.execute("CREATE INDEX IF NOT EXISTS idx_entity_lower ON kg_index (LOWER(entity))")
            self._conn.commit()

    def add_association(self, entity: str, atom_id: str, epoch_id: str):
        """Add an entity -> [atom_id, epoch_id] association with retry resilience."""
        with self._lock:
            for attempt in range(5):
                try:
                    cursor = self._conn.cursor()
                    cursor.execute(
                        "INSERT OR IGNORE INTO kg_index (entity, atom_id, epoch_id) VALUES (?, ?, ?)",
                        (entity, atom_id, epoch_id)
                    )
                    self._conn.commit()
                    if self._entity_cache_ready:
                        self._index_entity_in_mem(entity)
                    return
                except sqlite3.OperationalError as e:
                    if "locked" in str(e).lower() and attempt < 4:
                        time.sleep(0.01 * (2 ** attempt))
                        continue
                    logger.error(f"Failed to add association to SQLite KG: {e}")
                    break
                except Exception as e:
                    logger.error(f"Failed to add association to SQLite KG: {e}")
                    break

    def add_associations_batch(self, associations: List[Tuple[str, str, str]]):
        """Bulk add associations with lock-retry resilience."""
        if not associations:
            return
        with self._lock:
            for attempt in range(5):
                try:
                    cursor = self._conn.cursor()
                    cursor.executemany(
                        "INSERT OR IGNORE INTO kg_index (entity, atom_id, epoch_id) VALUES (?, ?, ?)",
                        associations
                    )
                    self._conn.commit()
                    if self._entity_cache_ready:
                        for ent, _, _ in associations:
                            self._index_entity_in_mem(ent)
                    return
                except sqlite3.OperationalError as e:
                    if "locked" in str(e).lower() and attempt < 4:
                        time.sleep(0.02 * (2 ** attempt))
                        continue
                    logger.error(f"Failed to batch add associations to SQLite KG (attempt {attempt + 1}): {e}")
                    break
                except Exception as e:
                    logger.error(f"Failed to batch add associations to SQLite KG: {e}")
                    break

    def get_associations(self, entity: str, limit: Optional[int] = None) -> List[List[str]]:
        """Retrieve [atom_id, epoch_id] pairs for a given entity.

        When ``limit`` is set, returns the newest associations first (SQLite
        ``rowid DESC``) so topic-lock seeding prefers current facts.
        """
        with self._lock:
            try:
                cursor = self._conn.cursor()
                if limit is not None and int(limit) > 0:
                    cursor.execute(
                        "SELECT atom_id, epoch_id FROM kg_index "
                        "WHERE entity = ? ORDER BY rowid DESC LIMIT ?",
                        (entity, int(limit)),
                    )
                else:
                    cursor.execute(
                        "SELECT atom_id, epoch_id FROM kg_index WHERE entity = ?",
                        (entity,)
                    )
                return [list(row) for row in cursor.fetchall()]
            except Exception as e:
                logger.error(f"Failed to query SQLite KG for entity '{entity}': {e}")
                return []

    def get_entity_degree(self, entity: str) -> int:
        """Number of distinct atoms associated with ``entity``."""
        with self._lock:
            try:
                cursor = self._conn.cursor()
                cursor.execute(
                    "SELECT COUNT(DISTINCT atom_id) FROM kg_index WHERE entity = ?",
                    (entity,),
                )
                row = cursor.fetchone()
                return int(row[0] or 0) if row else 0
            except Exception as e:
                logger.error(f"Failed to count degree for entity '{entity}': {e}")
                return 0

    def get_epochs_for_entities(self, entities: List[str]) -> List[str]:
        """Distinct cold/hot epoch ids that mention any of ``entities``."""
        if not entities:
            return []
        with self._lock:
            try:
                cursor = self._conn.cursor()
                found = []
                seen = set()
                for i in range(0, len(entities), 500):
                    chunk = entities[i:i + 500]
                    placeholders = ",".join("?" for _ in chunk)
                    cursor.execute(
                        f"SELECT DISTINCT epoch_id FROM kg_index "
                        f"WHERE entity IN ({placeholders})",
                        chunk,
                    )
                    for (epoch_id,) in cursor.fetchall():
                        if epoch_id and epoch_id not in seen:
                            seen.add(epoch_id)
                            found.append(epoch_id)
                return found
            except Exception as e:
                logger.error(f"Failed to query epochs for entities: {e}")
                return []

    def get_associations_batch(self, entities: List[str]) -> Dict[str, List[List[str]]]:
        """Retrieve all [atom_id, epoch_id] pairs for a batch of entities."""
        if not entities:
            return {}
        with self._lock:
            try:
                cursor = self._conn.cursor()
                results = {}
                for i in range(0, len(entities), 500):
                    chunk = entities[i:i+500]
                    placeholders = ",".join("?" for _ in chunk)
                    cursor.execute(
                        f"SELECT entity, atom_id, epoch_id FROM kg_index WHERE entity IN ({placeholders})",
                        chunk
                    )
                    for ent, atom_id, epoch_id in cursor.fetchall():
                        if ent not in results:
                            results[ent] = []
                        results[ent].append([atom_id, epoch_id])
                for ent in entities:
                    if ent not in results:
                        results[ent] = []
                return results
            except Exception as e:
                logger.error(f"Failed to query SQLite KG for batch of entities: {e}")
                return {ent: [] for ent in entities}

    def get_entity_degrees_batch(self, entities: List[str]) -> Dict[str, int]:
        """Batch fetch distinct atom counts for a list of entities in a single query."""
        if not entities:
            return {}
        unique_ents = list(dict.fromkeys(entities))
        with self._lock:
            try:
                cursor = self._conn.cursor()
                degrees: Dict[str, int] = {e: 0 for e in unique_ents}
                for i in range(0, len(unique_ents), 500):
                    chunk = unique_ents[i:i + 500]
                    placeholders = ",".join("?" for _ in chunk)
                    cursor.execute(
                        f"SELECT entity, COUNT(DISTINCT atom_id) FROM kg_index "
                        f"WHERE entity IN ({placeholders}) GROUP BY entity",
                        chunk,
                    )
                    for ent, cnt in cursor.fetchall():
                        degrees[ent] = int(cnt or 0)
                return degrees
            except Exception as e:
                logger.error(f"Failed to batch count degrees: {e}")
                return {ent: 0 for ent in unique_ents}

    def get_associations_batch_limited(
        self, entities: List[str], limit_per_entity: Optional[int] = None
    ) -> Dict[str, List[List[str]]]:
        """Retrieve up to ``limit_per_entity`` newest [atom_id, epoch_id] pairs per entity."""
        if not entities:
            return {}
        if limit_per_entity is None or int(limit_per_entity) <= 0:
            return self.get_associations_batch(entities)
        lim = int(limit_per_entity)
        unique_ents = list(dict.fromkeys(entities))
        with self._lock:
            try:
                cursor = self._conn.cursor()
                results: Dict[str, List[List[str]]] = {e: [] for e in unique_ents}
                for i in range(0, len(unique_ents), 500):
                    chunk = unique_ents[i:i + 500]
                    placeholders = ",".join("?" for _ in chunk)
                    cursor.execute(
                        f"""
                        SELECT entity, atom_id, epoch_id FROM (
                            SELECT entity, atom_id, epoch_id,
                                   ROW_NUMBER() OVER (PARTITION BY entity ORDER BY rowid DESC) AS rn
                            FROM kg_index
                            WHERE entity IN ({placeholders})
                        ) WHERE rn <= ?
                        """,
                        chunk + [lim],
                    )
                    for ent, atom_id, epoch_id in cursor.fetchall():
                        results[ent].append([atom_id, epoch_id])
                return results
            except Exception as e:
                logger.error(f"Failed to query bounded SQLite KG batch: {e}")
                return self.get_associations_batch(unique_ents)

    def clear(self) -> None:
        """Remove all associations (used between isolated benchmark cases)."""
        with self._lock:
            try:
                cursor = self._conn.cursor()
                cursor.execute("DELETE FROM kg_index")
                self._conn.commit()
                self._invalidate_entity_cache()
            except Exception as e:
                logger.error(f"Failed to clear SQLite KG: {e}")

    def get_all_entities(self) -> List[str]:
        """Returns all distinct entities in the KG."""
        with self._lock:
            try:
                cursor = self._conn.cursor()
                cursor.execute(
                    "SELECT DISTINCT entity FROM kg_index WHERE entity NOT LIKE 'CLAIM:%'"
                )
                return [row[0] for row in cursor.fetchall()]
            except Exception as e:
                logger.error(f"Failed to fetch all entities: {e}")
                return []

    def get_entities_by_degree(self, limit: int = 50, min_degree: int = 1) -> List[str]:
        """Return entities ranked by how many atoms they appear in (hub nodes first)."""
        with self._lock:
            try:
                cursor = self._conn.cursor()
                cursor.execute(
                    """
                    SELECT entity, COUNT(DISTINCT atom_id) AS degree
                    FROM kg_index
                    WHERE entity NOT LIKE 'CLAIM:%'
                    GROUP BY entity
                    HAVING degree >= ?
                    ORDER BY degree DESC, entity ASC
                    LIMIT ?
                    """,
                    (min_degree, limit),
                )
                return [row[0] for row in cursor.fetchall()]
            except Exception as e:
                logger.error(f"Failed to fetch entities by degree: {e}")
                return []

    def get_entities_by_prefix(self, prefix: str) -> List[str]:
        """Returns all distinct entities starting with the given prefix."""
        with self._lock:
            try:
                cursor = self._conn.cursor()
                cursor.execute(
                    "SELECT DISTINCT entity FROM kg_index WHERE entity LIKE ?",
                    (f"{prefix}%",)
                )
                return [row[0] for row in cursor.fetchall()]
            except Exception as e:
                logger.error(f"Failed to fetch entities by prefix '{prefix}': {e}")
                return []

    def claim_entity(self, entity: str, claimer: str, expiry_secs: int = 30) -> bool:
        """
        Atomically attempt to claim an entity using a special CLAIM entity.
        Returns True if successful, False if already claimed and not expired.
        """
        claim_key = f"CLAIM:{entity}"
        now = time.time()
        with self._lock:
            try:
                cursor = self._conn.cursor()
                # 1. Check if a valid claim already exists
                cursor.execute(
                    "SELECT atom_id FROM kg_index WHERE entity = ?",
                    (claim_key,)
                )
                existing = cursor.fetchone()
                if existing:
                    try:
                        expiry = float(existing[0])
                        if now < expiry:
                            return False # Still claimed
                    except ValueError:
                        pass # Invalid expiry, allow overwrite

                # 2. Set new claim (atom_id used as expiry timestamp)
                expiry = now + expiry_secs
                cursor.execute(
                    "INSERT OR REPLACE INTO kg_index (entity, atom_id, epoch_id) VALUES (?, ?, ?)",
                    (claim_key, str(expiry), claimer)
                )
                self._conn.commit()
                return True
            except Exception as e:
                logger.error(f"Failed to claim entity '{entity}': {e}")
                return False

    def unclaim_entity(self, entity: str, claimer: str) -> bool:
        """Release a claim if held by the given claimer."""
        claim_key = f"CLAIM:{entity}"
        with self._lock:
            try:
                cursor = self._conn.cursor()
                cursor.execute(
                    "DELETE FROM kg_index WHERE entity = ? AND epoch_id = ?",
                    (claim_key, claimer)
                )
                self._conn.commit()
                return cursor.rowcount > 0
            except Exception as e:
                logger.error(f"Failed to unclaim entity '{entity}': {e}")
                return False

    def get_lineage(self, entity: str) -> List[Tuple[str, str]]:
        """
        Returns chronological lineage of atom associations for an entity.
        """
        with self._lock:
            try:
                cursor = self._conn.cursor()
                cursor.execute(
                    "SELECT atom_id, epoch_id FROM kg_index WHERE entity = ?",
                    (entity,)
                )
                return cursor.fetchall()
            except Exception as e:
                logger.error(f"Failed to fetch lineage for '{entity}': {e}")
                return []

    def get_candidate_entities(self, sig_words: List[str]) -> List[str]:
        """Fetch candidate entities that match any of the significant words or contain acronym parentheses."""
        if not sig_words:
            # If no sig words, we can't do LIKE match, return empty to be safe
            return []
        with self._lock:
            try:
                self._ensure_entity_cache_locked()
                if not self._all_entities:
                    return []
                matched: Set[str] = set(self._paren_entities)
                tok_index = self._entity_token_index
                lower_words = [w.lower() for w in sig_words if w]
                # Fast exact token lookup first
                unmatched_words = []
                for w in lower_words:
                    hits = tok_index.get(w)
                    if hits:
                        matched.update(hits)
                    else:
                        unmatched_words.append(w)
                # Substring fallback only for words that didn't hit exact token index
                if unmatched_words and len(self._all_entities) <= 50_000:
                    for ent, ent_l in self._entity_lower_map.items():
                        if ent in matched:
                            continue
                        for w in unmatched_words:
                            if w in ent_l:
                                matched.add(ent)
                                break
                return list(matched)
            except Exception as e:
                logger.error(f"Failed to fetch candidate entities for {sig_words}: {e}")
                return []

    def get_neighbors(self, entity: str) -> List[str]:
        """Retrieve all neighbor entities that share at least one atom_id with the given entity."""
        with self._lock:
            try:
                cursor = self._conn.cursor()
                cursor.execute(
                    """
                    SELECT DISTINCT entity FROM kg_index 
                    WHERE atom_id IN (SELECT atom_id FROM kg_index WHERE entity = ?)
                    AND entity != ?
                    """,
                    (entity, entity)
                )
                return [row[0] for row in cursor.fetchall()]
            except Exception as e:
                logger.error(f"Failed to query neighbors for '{entity}': {e}")
                return []

    def remove_associations(self, atom_ids: List[str]):
        """Remove associations for deleted/superseded atoms with lock retry."""
        if not atom_ids:
            return
        with self._lock:
            for attempt in range(5):
                try:
                    cursor = self._conn.cursor()
                    for i in range(0, len(atom_ids), 500):
                        chunk = atom_ids[i:i+500]
                        placeholders = ",".join("?" for _ in chunk)
                        cursor.execute(
                            f"DELETE FROM kg_index WHERE atom_id IN ({placeholders})",
                            chunk
                        )
                    self._conn.commit()
                    self._invalidate_entity_cache()
                    return
                except sqlite3.OperationalError as e:
                    if "locked" in str(e).lower() and attempt < 4:
                        time.sleep(0.02 * (2 ** attempt))
                        continue
                    logger.error(f"Failed to remove associations from SQLite KG: {e}")
                    break
                except Exception as e:
                    logger.error(f"Failed to remove associations from SQLite KG: {e}")
                    break

    def update_epoch_ids(self, old_epochs: List[str], new_epoch_id: str):
        """Update epoch_id for relocated atoms during compaction."""
        if not old_epochs:
            return
        with self._lock:
            try:
                cursor = self._conn.cursor()
                placeholders = ",".join("?" for _ in old_epochs)
                cursor.execute(
                    f"UPDATE kg_index SET epoch_id = ? WHERE epoch_id IN ({placeholders})",
                    [new_epoch_id] + old_epochs
                )
                self._conn.commit()
            except Exception as e:
                logger.error(f"Failed to update epoch IDs in SQLite KG: {e}")

    def commit(self):
        """Force a commit to disk."""
        with self._lock:
            self._conn.commit()

    def close(self):
        """Flush and close the database connection."""
        with self._lock:
            try:
                self._conn.commit()
                self._conn.close()
            except Exception:
                pass
