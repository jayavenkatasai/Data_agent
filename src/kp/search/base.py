from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Protocol

import numpy as np


@dataclass
class SearchDoc:
    doc_id: str  # the entity URN
    workspace: str
    kind: str  # asset | field | concept | chunk
    text: str
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class Hit:
    doc_id: str
    kind: str
    score: float
    metadata: dict[str, Any]


class SearchIndex(Protocol):
    def upsert(self, docs: list[SearchDoc], vectors: np.ndarray) -> None: ...
    def search(self, workspace: str, text: str, vector: np.ndarray, k: int = 10,
               kinds: set[str] | None = None) -> list[Hit]: ...
    def save(self) -> None: ...
