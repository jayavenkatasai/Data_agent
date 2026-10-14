"""Unstructured documents (Markdown, text, and PDF when pypdf is installed).
Each document becomes an Asset; each chunk becomes a Field carrying its text, so the same graph,
search and mapping machinery works on prose as on tables."""

from __future__ import annotations

import re
from collections.abc import Iterator
from pathlib import Path

from kp.common.events import Event
from kp.connectors.base import Connector, register


def _read_text(path: Path) -> str:
    if path.suffix.lower() == ".pdf":
        from pypdf import PdfReader  # optional: pip install mini-kp[docs]

        return "\n\n".join(p.extract_text() or "" for p in PdfReader(str(path)).pages)
    return path.read_text(encoding="utf-8", errors="replace")


def chunk(text: str, max_chars: int = 900) -> list[tuple[str, str]]:
    """Split on Markdown headings, then pack paragraphs up to max_chars. Returns (heading, text)."""
    sections: list[tuple[str, str]] = []
    heading, buf = "", []
    for line in text.splitlines():
        m = re.match(r"^#{1,6}\s+(.*)", line)
        if m:
            if "".join(buf).strip():
                sections.append((heading, "\n".join(buf).strip()))
            heading, buf = m.group(1).strip(), []
        else:
            buf.append(line)
    if "".join(buf).strip():
        sections.append((heading, "\n".join(buf).strip()))
    out: list[tuple[str, str]] = []
    for h, body in sections:
        cur = ""
        for para in re.split(r"\n\s*\n", body):
            if cur and len(cur) + len(para) > max_chars:
                out.append((h, cur.strip()))
                cur = ""
            cur += para + "\n\n"
        if cur.strip():
            out.append((h, cur.strip()))
    return out


@register
class DocumentConnector(Connector):
    type_name = "documents"
    tabular = False

    def __init__(self, ctx, config):  # type: ignore[no-untyped-def]
        super().__init__(ctx, config)
        self.root = Path(config["path"])

    def test_connection(self) -> None:
        if not self.root.is_dir():
            raise FileNotFoundError(f"document folder not found: {self.root}")

    def _files(self) -> list[Path]:
        pats = self.config.get("globs", ["*.md", "*.txt", "*.pdf"])
        return sorted({p for pat in pats for p in self.root.glob(pat)})

    def discover(self) -> Iterator[Event]:
        yield self.v(self.source_urn, "Source", name=self.ctx.source_name, source_type="documents",
                     path=str(self.root))
        for path in self._files():
            text = _read_text(path)
            title = next((ln.lstrip("# ").strip() for ln in text.splitlines() if ln.strip()), path.stem)
            a_urn = self.asset_urn(path.stem)
            yield self.v(a_urn, "Asset", name=path.stem, qualified_name=path.stem, asset_type="document",
                         title=title, file=path.name, source=self.ctx.source_name)
            yield self.e(self.source_urn, "HAS_ASSET", a_urn)
            for i, (heading, body) in enumerate(chunk(text, self.config.get("chunk_chars", 900))):
                f_urn = self.field_urn(path.stem, f"chunk_{i:03d}")
                yield self.v(f_urn, "Field", name=f"chunk_{i:03d}", heading=heading, text=body, ordinal=i,
                             kind="chunk")
                yield self.e(a_urn, "HAS_FIELD", f_urn)
