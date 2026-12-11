"""Optional analysis history in SQLite. Stores filenames and scores only - never document text."""
from __future__ import annotations

import json
import sqlite3
from pathlib import Path

from .config import HISTORY_DB


def _connect(path: Path | str | None = None) -> sqlite3.Connection:
    p = Path(path or HISTORY_DB)
    p.parent.mkdir(parents=True, exist_ok=True)
    con = sqlite3.connect(p)
    con.execute(
        """CREATE TABLE IF NOT EXISTS analyses (
            id INTEGER PRIMARY KEY AUTOINCREMENT, ts TEXT, file_a TEXT, file_b TEXT,
            e REAL, c REAL, s REAL, p REAL, category TEXT, threshold REAL,
            weights TEXT, semantic_backend TEXT)"""
    )
    return con


def add_analysis(result, path=None) -> None:
    f = result.fusion
    comps = list(f.components.values())
    con = _connect(path)
    try:
        with con:
            con.execute(
                "INSERT INTO analyses (ts,file_a,file_b,e,c,s,p,category,threshold,weights,semantic_backend)"
                " VALUES (?,?,?,?,?,?,?,?,?,?,?)",
                (result.timestamp, result.doc_a.filename, result.doc_b.filename,
                 comps[0], comps[1], comps[2], f.score, f.category, f.threshold,
                 json.dumps([round(w, 4) for w in f.weights_used]), result.semantic_backend),
            )
    finally:
        con.close()


def recent(limit: int = 8, path=None) -> list[dict]:
    try:
        con = _connect(path)
    except sqlite3.Error:
        return []
    try:
        con.row_factory = sqlite3.Row
        rows = con.execute("SELECT * FROM analyses ORDER BY id DESC LIMIT ?", (limit,)).fetchall()
        return [dict(r) for r in rows]
    except sqlite3.Error:
        return []
    finally:
        con.close()


def clear(path=None) -> None:
    con = _connect(path)
    try:
        with con:
            con.execute("DELETE FROM analyses")
    finally:
        con.close()
