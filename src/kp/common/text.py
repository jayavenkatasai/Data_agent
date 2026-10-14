"""Identifier normalisation: turns `cust_mstr.fst_nm` into ['customer', 'master', 'first', 'name'].

Domain packs extend the abbreviation table, so a new industry brings its own vocabulary."""

from __future__ import annotations

import re
from collections.abc import Mapping

_CAMEL = re.compile(r"[A-Z]+(?=[A-Z][a-z])|[A-Z]?[a-z]+|[A-Z]+|\d+")

DEFAULT_ABBREVIATIONS: dict[str, str] = {
    "addr": "address", "amt": "amount", "acct": "account", "actv": "active", "avg": "average",
    "cat": "category", "cd": "code", "chnl": "channel", "cnt": "count", "cntry": "country",
    "crt": "created", "cust": "customer", "desc": "description", "disc": "discount", "dept": "department",
    "dlvry": "delivery", "dob": "birth date", "dt": "date", "emp": "employee", "flg": "flag",
    "fst": "first", "fct": "fact", "dim": "dimension", "hdr": "header", "hnd": "hand", "inv": "inventory",
    "ln": "line", "lst": "last", "mgr": "manager", "mstr": "master", "mthd": "method", "nm": "name",
    "no": "number", "num": "number", "ord": "order", "phn": "phone", "pmt": "payment", "prc": "price",
    "prod": "product", "qty": "quantity", "rfnd": "refund", "rpt": "report", "rsn": "reason",
    "rtn": "return", "seg": "segment", "shp": "ship", "shpmt": "shipment", "sls": "sales", "stk": "stock",
    "sts": "status", "supp": "supplier", "trk": "tracking", "ts": "timestamp", "tx": "transaction",
    "txn": "transaction", "uid": "id", "wh": "warehouse", "whse": "warehouse", "rev": "revenue",
    "qtr": "quarter", "yr": "year", "mo": "month", "pct": "percent", "ref": "id", "seq": "sequence",
}

STOPWORDS = {"the", "a", "an", "of", "and", "or", "to", "in", "for", "by", "on", "with", "is", "are"}


def split_identifier(identifier: str) -> list[str]:
    out: list[str] = []
    for chunk in re.split(r"[^A-Za-z0-9]+", identifier):
        out.extend(m.group(0).lower() for m in _CAMEL.finditer(chunk))
    return out


def singular(word: str) -> str:
    if len(word) <= 3 or word.endswith(("ss", "us", "is")):
        return word
    if word.endswith("ies"):
        return word[:-3] + "y"
    if word.endswith("s"):
        return word[:-1]
    return word


def tokens(text: str, abbreviations: Mapping[str, str] | None = None) -> list[str]:
    abbr = abbreviations if abbreviations is not None else DEFAULT_ABBREVIATIONS
    result: list[str] = []
    for tok in split_identifier(text):
        expanded = abbr.get(tok, abbr.get(singular(tok), tok))
        result.extend(singular(t) for t in expanded.split() if t not in STOPWORDS)
    return result


def humanize(identifier: str, abbreviations: Mapping[str, str] | None = None) -> str:
    return " ".join(tokens(identifier, abbreviations))


def jaccard(a: list[str] | set[str], b: list[str] | set[str]) -> float:
    sa, sb = set(a), set(b)
    if not sa or not sb:
        return 0.0
    return len(sa & sb) / len(sa | sb)
