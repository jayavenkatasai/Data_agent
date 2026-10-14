"""Hybrid search: BM25 keyword scores fused with cosine similarity (both min-max normalised).
Keyword search catches exact codes and names; vectors catch meaning."""

from __future__ import annotations

import json
import logging
import math
from collections import Counter
from pathlib import Path

import numpy as np

from kp.common.observability import get_logger, log
from kp.common.text import split_identifier
from kp.search.base import Hit, SearchDoc

logger = get_logger(__name__)


class MemorySearch:
    def __init__(self, snapshot_dir: Path | None = None, vector_weight: float = 0.6) -> None:
        self.vector_weight = vector_weight
        self._docs: dict[str, SearchDoc] = {}
        self._vecs: dict[str, np.ndarray] = {}
        self._dir = snapshot_dir
        if snapshot_dir and (snapshot_dir / "search_docs.json").exists():
            self._load()

    def upsert(self, docs: list[SearchDoc], vectors: np.ndarray) -> None:
        vectors = np.asarray(vectors, dtype=np.float32)
        if len(docs) and self._vecs:
            # A rebuild with a different embedder: documents of the same workspace left over from the old one would
            # otherwise sit in the index with vectors of the wrong size and break every search.
            dim, spaces = vectors.shape[1], {d.workspace for d in docs}
            stale = [i for i, d in self._docs.items() if d.workspace in spaces and self._vecs[i].shape[0] != dim]
            for i in stale:
                del self._docs[i], self._vecs[i]
        for d, v in zip(docs, vectors, strict=True):
            self._docs[d.doc_id] = d
            self._vecs[d.doc_id] = np.asarray(v, dtype=np.float32)

    def search(self, workspace: str, text: str, vector: np.ndarray, k: int = 10,
               kinds: set[str] | None = None) -> list[Hit]:
        ids = [i for i, d in self._docs.items() if d.workspace == workspace and (not kinds or d.kind in kinds)]
        if not ids:
            return []
        mat, query = np.stack([self._vecs[i] for i in ids]), np.asarray(vector, dtype=np.float32)
        if mat.shape[1] != query.shape[0]:  # the embedder changed since the index was built
            raise ValueError(f"search index was built with {mat.shape[1]}-dimensional vectors but the embedder "
                             f"produces {query.shape[0]}; run `kp index {workspace}` to rebuild")
        cos = mat @ query
        bm = self._bm25(ids, split_identifier(text))
        # Cosines are centred on their median before scaling: dense embedders give every document a similar
        # baseline (~0.55), and a plain min-max would lift unrelated documents to the middle of the range. The
        # hashing embedder's median is ~0, so nothing changes for it.
        score = self.vector_weight * _centred_minmax(cos) + (1 - self.vector_weight) * _minmax(bm)
        order = np.argsort(-score)[:k]
        return [Hit(ids[j], self._docs[ids[j]].kind, float(score[j]), self._docs[ids[j]].metadata) for j in order]

    def _bm25(self, ids: list[str], q: list[str], k1: float = 1.4, b: float = 0.75) -> np.ndarray:
        toks = [split_identifier(self._docs[i].text) for i in ids]
        n = len(toks)
        avgdl = sum(map(len, toks)) / max(n, 1)
        df: Counter[str] = Counter()
        for t in toks:
            df.update(set(t))
        scores = np.zeros(n, dtype=np.float32)
        for j, t in enumerate(toks):
            tf = Counter(t)
            for term in set(q):
                if term not in tf:
                    continue
                idf = math.log(1 + (n - df[term] + 0.5) / (df[term] + 0.5))
                scores[j] += idf * tf[term] * (k1 + 1) / (tf[term] + k1 * (1 - b + b * len(t) / max(avgdl, 1e-9)))
        return scores

    def doc(self, doc_id: str) -> SearchDoc | None:
        return self._docs.get(doc_id)

    def save(self) -> None:
        if not self._dir:
            return
        self._dir.mkdir(parents=True, exist_ok=True)
        ids = list(self._docs)
        (self._dir / "search_docs.json").write_text(json.dumps(
            [[d.doc_id, d.workspace, d.kind, d.text, d.metadata] for d in self._docs.values()], default=str))
        if ids:
            np.save(self._dir / "search_vecs.npy", np.stack([self._vecs[i] for i in ids]))

    def _load(self) -> None:
        """A missing, truncated or mismatched snapshot (e.g. an interrupted save) starts an empty index instead of
        failing every later command; ``kp index <workspace>`` rebuilds it."""
        assert self._dir is not None
        vec_file = self._dir / "search_vecs.npy"
        try:
            rows = json.loads((self._dir / "search_docs.json").read_text())
            if not rows or not vec_file.exists():
                return
            vecs = np.load(vec_file)
            if vecs.ndim != 2 or len(vecs) != len(rows):
                raise ValueError(f"{len(rows)} documents but vectors of shape {vecs.shape}")
            for (doc_id, ws, kind, text, meta), v in zip(rows, vecs, strict=True):
                self._docs[doc_id] = SearchDoc(doc_id, ws, kind, text, meta)
                self._vecs[doc_id] = np.asarray(v, dtype=np.float32)
        except (OSError, ValueError, TypeError) as exc:  # np.load raises ValueError on a corrupt file
            self._docs.clear()
            self._vecs.clear()
            log(logger, logging.WARNING, "search snapshot unreadable, starting empty", dir=str(self._dir),
                error=f"{type(exc).__name__}: {exc}"[:200])


def _minmax(x: np.ndarray) -> np.ndarray:
    lo, hi = float(x.min()), float(x.max())
    return np.zeros_like(x) if hi - lo < 1e-9 else (x - lo) / (hi - lo)


def _centred_minmax(x: np.ndarray) -> np.ndarray:
    """Median -> 0, max -> 1, everything below the median clipped to 0."""
    med, hi = float(np.median(x)), float(x.max())
    if hi - med < 1e-9:
        return np.zeros_like(x)
    return np.clip((x - med) / (hi - med), 0.0, 1.0)
