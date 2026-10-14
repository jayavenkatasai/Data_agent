"""Deterministic identifiers. The same real-world thing must always get the same URN,
which is what makes event replay and idempotent upserts possible."""

from __future__ import annotations

import re
from dataclasses import dataclass

_BAD = re.compile(r"[^a-z0-9_.\-]+")


def _norm(part: str) -> str:
    return _BAD.sub("_", part.strip().lower()).strip("_") or "_"


def make_urn(workspace: str, namespace: str, *path: str) -> str:
    """urn:kp:<workspace>:<namespace>[:<dotted.path>]"""
    parts = ["urn", "kp", _norm(workspace), _norm(namespace)]
    if path:
        parts.append(".".join(_norm(p) for p in path))
    return ":".join(parts)


@dataclass(frozen=True)
class URN:
    workspace: str
    namespace: str
    path: str

    @property
    def leaf(self) -> str:
        return self.path.rsplit(".", 1)[-1] if self.path else self.namespace


def parse_urn(urn: str) -> URN:
    parts = urn.split(":")
    if len(parts) < 4 or parts[0] != "urn" or parts[1] != "kp":
        raise ValueError(f"not a kp urn: {urn!r}")
    return URN(workspace=parts[2], namespace=parts[3], path=parts[4] if len(parts) > 4 else "")


def workspace_of(urn: str) -> str:
    return parse_urn(urn).workspace
