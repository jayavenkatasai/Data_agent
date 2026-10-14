"""OpenSearch adapter: one index with a knn_vector field; hybrid = bool(should: match + knn)."""

from __future__ import annotations

import numpy as np

from kp.search.base import Hit, SearchDoc


class OpenSearchIndex:  # pragma: no cover - exercised against docker-compose, not in unit tests
    def __init__(self, url: str, dim: int, index: str = "kp_embeddings") -> None:
        from opensearchpy import OpenSearch, helpers

        self._helpers = helpers
        self.client, self.index = OpenSearch(url), index
        if not self.client.indices.exists(index):
            self.client.indices.create(index, body={
                "settings": {"index": {"knn": True}},
                "mappings": {"properties": {
                    "workspace": {"type": "keyword"}, "kind": {"type": "keyword"},
                    "text": {"type": "text"}, "metadata": {"type": "object", "enabled": False},
                    "vector": {"type": "knn_vector", "dimension": dim,
                               "method": {"name": "hnsw", "space_type": "cosinesimil", "engine": "lucene"}},
                }}})

    def upsert(self, docs: list[SearchDoc], vectors: np.ndarray) -> None:
        actions = [{"_index": self.index, "_id": d.doc_id, "_source": {
            "workspace": d.workspace, "kind": d.kind, "text": d.text, "metadata": d.metadata,
            "vector": v.tolist()}} for d, v in zip(docs, vectors, strict=True)]
        self._helpers.bulk(self.client, actions, refresh=True)

    def search(self, workspace: str, text: str, vector: np.ndarray, k: int = 10,
               kinds: set[str] | None = None) -> list[Hit]:
        filters: list[dict] = [{"term": {"workspace": workspace}}]
        if kinds:
            filters.append({"terms": {"kind": sorted(kinds)}})
        body = {"size": k, "query": {"bool": {"filter": filters, "should": [
            {"match": {"text": text}},
            {"knn": {"vector": {"vector": vector.tolist(), "k": k}}},
        ]}}}
        res = self.client.search(index=self.index, body=body)
        return [Hit(h["_id"], h["_source"]["kind"], float(h["_score"]), h["_source"]["metadata"])
                for h in res["hits"]["hits"]]

    def save(self) -> None:
        return None
