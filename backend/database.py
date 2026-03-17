"""
SQLite database layer — pure sqlite3, no ORMs.
Embeddings stored as raw float32 bytes, loaded with np.frombuffer.
"""

import sqlite3
import numpy as np
from datetime import datetime
from typing import Optional

from config import DB_PATH


# ---------------------------------------------------------------------------
# Schema
# ---------------------------------------------------------------------------
_SCHEMA = """
CREATE TABLE IF NOT EXISTS images (
    id         INTEGER PRIMARY KEY AUTOINCREMENT,
    path       TEXT UNIQUE NOT NULL,
    thumb_path TEXT,
    clip_emb   BLOB,
    dino_emb   BLOB,
    indexed_at TEXT DEFAULT (datetime('now')),
    tags       TEXT DEFAULT '[]'
);

CREATE TABLE IF NOT EXISTS ref_images (
    id         INTEGER PRIMARY KEY AUTOINCREMENT,
    path       TEXT UNIQUE NOT NULL,
    clip_emb   BLOB,
    dino_emb   BLOB
);

CREATE TABLE IF NOT EXISTS centroid_cache (
    id              INTEGER PRIMARY KEY CHECK (id=1),
    clip_centroid   BLOB,
    dino_centroid   BLOB,
    ref_count       INTEGER,
    computed_at     TEXT
);
"""


def _connect() -> sqlite3.Connection:
    conn = sqlite3.connect(str(DB_PATH))
    conn.row_factory = sqlite3.Row
    return conn


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def init_db() -> None:
    """Create tables if they don't exist."""
    with _connect() as conn:
        conn.executescript(_SCHEMA)


def upsert_image(
    path: str,
    thumb_path: Optional[str],
    clip_emb_bytes: bytes,
    dino_emb_bytes: bytes,
) -> int:
    """Insert or replace an image record. Returns the row id."""
    sql = """
        INSERT INTO images (path, thumb_path, clip_emb, dino_emb, indexed_at)
        VALUES (?, ?, ?, ?, ?)
        ON CONFLICT(path) DO UPDATE SET
            thumb_path = excluded.thumb_path,
            clip_emb   = excluded.clip_emb,
            dino_emb   = excluded.dino_emb,
            indexed_at = excluded.indexed_at
    """
    with _connect() as conn:
        cur = conn.execute(
            sql,
            (path, thumb_path, clip_emb_bytes, dino_emb_bytes, datetime.utcnow().isoformat()),
        )
        # fetch id
        row = conn.execute("SELECT id FROM images WHERE path=?", (path,)).fetchone()
        return row["id"]


def get_all_images() -> list[dict]:
    """Return all image rows with embeddings decoded as np.ndarray."""
    with _connect() as conn:
        rows = conn.execute(
            "SELECT id, path, thumb_path, clip_emb, dino_emb FROM images"
        ).fetchall()
    result = []
    for r in rows:
        result.append(
            {
                "id": r["id"],
                "path": r["path"],
                "thumb_path": r["thumb_path"],
                "clip_emb": np.frombuffer(r["clip_emb"], dtype=np.float32) if r["clip_emb"] else None,
                "dino_emb": np.frombuffer(r["dino_emb"], dtype=np.float32) if r["dino_emb"] else None,
            }
        )
    return result


def get_indexed_paths() -> set[str]:
    """Return set of already-indexed file paths."""
    with _connect() as conn:
        rows = conn.execute("SELECT path FROM images").fetchall()
    return {r["path"] for r in rows}


def upsert_ref(path: str, clip_emb_bytes: bytes, dino_emb_bytes: bytes) -> None:
    """Insert or replace a reference image."""
    sql = """
        INSERT INTO ref_images (path, clip_emb, dino_emb)
        VALUES (?, ?, ?)
        ON CONFLICT(path) DO UPDATE SET
            clip_emb = excluded.clip_emb,
            dino_emb = excluded.dino_emb
    """
    with _connect() as conn:
        conn.execute(sql, (path, clip_emb_bytes, dino_emb_bytes))


def get_all_refs() -> list[dict]:
    """Return all reference rows with decoded embeddings."""
    with _connect() as conn:
        rows = conn.execute("SELECT path, clip_emb, dino_emb FROM ref_images").fetchall()
    result = []
    for r in rows:
        result.append(
            {
                "path": r["path"],
                "clip_emb": np.frombuffer(r["clip_emb"], dtype=np.float32) if r["clip_emb"] else None,
                "dino_emb": np.frombuffer(r["dino_emb"], dtype=np.float32) if r["dino_emb"] else None,
            }
        )
    return result


def save_centroid(
    clip_centroid_bytes: bytes,
    dino_centroid_bytes: bytes,
    ref_count: int,
) -> None:
    """Upsert the single centroid cache row."""
    sql = """
        INSERT INTO centroid_cache (id, clip_centroid, dino_centroid, ref_count, computed_at)
        VALUES (1, ?, ?, ?, ?)
        ON CONFLICT(id) DO UPDATE SET
            clip_centroid = excluded.clip_centroid,
            dino_centroid = excluded.dino_centroid,
            ref_count     = excluded.ref_count,
            computed_at   = excluded.computed_at
    """
    with _connect() as conn:
        conn.execute(
            sql,
            (clip_centroid_bytes, dino_centroid_bytes, ref_count, datetime.utcnow().isoformat()),
        )


def load_centroid() -> Optional[dict]:
    """Return centroid dict with decoded np.ndarray values, or None."""
    with _connect() as conn:
        row = conn.execute(
            "SELECT clip_centroid, dino_centroid, ref_count FROM centroid_cache WHERE id=1"
        ).fetchone()
    if row is None:
        return None
    return {
        "clip_centroid": np.frombuffer(row["clip_centroid"], dtype=np.float32),
        "dino_centroid": np.frombuffer(row["dino_centroid"], dtype=np.float32),
        "ref_count": row["ref_count"],
    }


def get_stats() -> dict:
    """Return aggregated counts."""
    with _connect() as conn:
        images_count = conn.execute("SELECT COUNT(*) FROM images").fetchone()[0]
        refs_count   = conn.execute("SELECT COUNT(*) FROM ref_images").fetchone()[0]
        indexed_count = conn.execute(
            "SELECT COUNT(*) FROM images WHERE clip_emb IS NOT NULL AND dino_emb IS NOT NULL"
        ).fetchone()[0]
    return {
        "images_count": images_count,
        "refs_count": refs_count,
        "indexed_count": indexed_count,
    }
