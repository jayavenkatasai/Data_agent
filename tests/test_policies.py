"""Row-level filters and PII masking (kp.governance.policies), proven against a real SQLite database."""

from __future__ import annotations

import pytest
import yaml
from sqlalchemy import create_engine, text

from kp.governance.policies import (
    GuardResult,
    Policies,
    apply_row_filters,
    guard_with_policies,
    mask_plan,
    mask_rows,
    mask_value,
    parse_policies,
)
from kp.governance.rbac import ApiKeyAuth, Principal, hash_key, new_key_entry
from kp.governance.sql_guard import UnsafeSQL, guard

ALLOWED = {"cust_mstr", "sls_ord_hdr"}
RESTRICTED = {"cust_mstr": {"email_addr", "fst_nm"}}
FILTERS = {"sls_ord_hdr": "chnl_cd = 'WEB'", "cust_mstr": "seg_cd IN ('CNS','SMB')"}
MASK = Policies(pii="mask")
BLOCK = Policies()


@pytest.fixture(scope="module")
def engine(tmp_path_factory):
    eng = create_engine(f"sqlite:///{tmp_path_factory.mktemp('db') / 'shop.db'}")
    with eng.begin() as c:
        c.execute(text("CREATE TABLE cust_mstr (cust_id INTEGER, fst_nm TEXT, email_addr TEXT, seg_cd TEXT)"))
        c.execute(text("CREATE TABLE sls_ord_hdr (ord_id INTEGER, cust_id INTEGER, chnl_cd TEXT)"))
        c.execute(text("INSERT INTO cust_mstr VALUES (1,'Ann','ann@example.com','CNS'), (2,'Bob','bob@corp.io','SMB'),"
                       " (3,'Cid','cid@example.org','ENT')"))
        c.execute(text("INSERT INTO sls_ord_hdr VALUES (10,1,'WEB'), (11,1,'STORE'), (12,2,'WEB'), (13,3,'APP')"))
    return eng


def run(engine, sql: str) -> list[list]:
    with engine.connect() as c:
        return [list(r) for r in c.execute(text(sql))]


def filtered(engine, sql: str, filters=FILTERS, restricted=None, policies=BLOCK) -> list[list]:
    res = guard_with_policies(sql, "sqlite", ALLOWED, restricted, 500, Policies(row_filters=filters, pii=policies.pii))
    return run(engine, res.sql)


# -- row filters -------------------------------------------------------------------------------------------------


def test_row_filter_restricts_rows(engine):
    sql = "SELECT COUNT(*) FROM sls_ord_hdr"
    assert run(engine, guard(sql, "sqlite", ALLOWED))[0][0] == 4
    assert filtered(engine, sql)[0][0] == 2
    assert filtered(engine, "SELECT o.ord_id FROM sls_ord_hdr o ORDER BY o.ord_id") == [[10], [12]]
    assert filtered(engine, "SELECT sls_ord_hdr.ord_id FROM sls_ord_hdr ORDER BY 1") == [[10], [12]]
    assert filtered(engine, "SELECT cust_id FROM cust_mstr ORDER BY cust_id") == [[1], [2]]


def test_row_filter_with_join_and_aliases(engine):
    sql = ("SELECT o.ord_id, c.seg_cd FROM sls_ord_hdr AS o JOIN cust_mstr c ON c.cust_id = o.cust_id "
           "ORDER BY o.ord_id")
    assert len(run(engine, guard(sql, "sqlite", ALLOWED))) == 4
    assert filtered(engine, sql) == [[10, "CNS"], [12, "SMB"]]
    # only one side filtered: WEB orders of every customer
    assert filtered(engine, sql, {"sls_ord_hdr": "chnl_cd = 'WEB'"}) == [[10, "CNS"], [12, "SMB"]]
    assert filtered(engine, sql, {"cust_mstr": "seg_cd = 'ENT'"}) == [[13, "ENT"]]


def test_row_filter_when_table_appears_twice(engine):
    sql = "SELECT COUNT(*) FROM sls_ord_hdr a JOIN sls_ord_hdr b ON a.cust_id = b.cust_id"
    assert run(engine, guard(sql, "sqlite", ALLOWED))[0][0] == 6  # 2*2 + 1 + 1 pairs
    assert filtered(engine, sql)[0][0] == 2
    out = apply_row_filters(sql, "sqlite", FILTERS)
    assert out.count("WHERE chnl_cd = 'WEB'") == 2 and " AS a" in out and " AS b" in out


def test_row_filter_inside_cte_and_cte_names_untouched(engine):
    sql = "WITH w AS (SELECT * FROM sls_ord_hdr) SELECT COUNT(*) FROM w"
    assert filtered(engine, sql)[0][0] == 2
    out = apply_row_filters(sql, "sqlite", FILTERS)
    assert out.count("WHERE chnl_cd = 'WEB'") == 1 and "FROM w" in out
    # a CTE named like the filtered table does not shadow it: the physical read inside it is still filtered
    shadow = apply_row_filters("WITH sls_ord_hdr AS (SELECT * FROM sls_ord_hdr) SELECT ord_id FROM sls_ord_hdr",
                               "sqlite", FILTERS)
    assert "WHERE chnl_cd = 'WEB'" in shadow
    # recursive CTEs may reference themselves, which is not a table read
    rec = apply_row_filters("WITH RECURSIVE r AS (SELECT 1 AS n UNION ALL SELECT n + 1 FROM r WHERE n < 3) "
                            "SELECT n FROM r", "sqlite", FILTERS)
    assert "WHERE chnl_cd" not in rec


def test_row_filter_schema_qualified_keys_and_references(engine):
    out = apply_row_filters("SELECT main.sls_ord_hdr.ord_id FROM main.sls_ord_hdr", "sqlite",
                            {"main.sls_ord_hdr": "chnl_cd = 'WEB'"})
    assert run(engine, out) == [[10], [12]]
    assert "WHERE" not in apply_row_filters("SELECT ord_id FROM sls_ord_hdr", "sqlite", {"other.sls_ord_hdr": "1=0"})
    assert apply_row_filters("SELECT ord_id FROM sls_ord_hdr", "sqlite", {}) == "SELECT ord_id FROM sls_ord_hdr"


@pytest.mark.parametrize("predicate,why", [
    ("cust_id IN (SELECT cust_id FROM cust_mstr)", "may not contain"),
    ("EXISTS (SELECT 1 FROM cust_mstr)", "may not contain"),
    ("cust_mstr.seg_cd = 'CNS'", "own columns"),
    ("main.sls_ord_hdr.chnl_cd = 'WEB'", "own columns"),
    ("chnl_cd = ?", "may not contain"),
    ("chnl_cd = :chnl", "may not contain"),
    ("chnl_cd = 'WEB'; DROP TABLE sls_ord_hdr", "single expression"),
    ("chnl_cd = 'WEB') OR (1 = 1", "does not parse"),
])
def test_unsafe_filter_predicates_are_rejected(predicate, why):
    with pytest.raises(UnsafeSQL, match=why):
        apply_row_filters("SELECT ord_id FROM sls_ord_hdr", "sqlite", {"sls_ord_hdr": predicate})


def test_row_filter_refuses_table_modifiers():
    with pytest.raises(UnsafeSQL, match="cannot be used with"):
        apply_row_filters("SELECT ord_id FROM sls_ord_hdr TABLESAMPLE (1 ROWS)", "sqlite", FILTERS)


# -- masking -----------------------------------------------------------------------------------------------------


def test_masking_plain_projection(engine):
    res = guard_with_policies("SELECT cust_id, email_addr AS e FROM cust_mstr ORDER BY cust_id", "sqlite", ALLOWED,
                              RESTRICTED, 500, MASK)
    assert isinstance(res, GuardResult)
    assert res.masked == {1: ("cust_mstr", "email_addr")}
    assert "LIMIT 500" in res.sql
    rows = mask_rows(run(engine, res.sql), res.masked)
    assert rows == [[1, "a***@example.com"], [2, "b***@corp.io"], [3, "c***@example.org"]]
    # qualified through an alias, two restricted columns, one of them twice
    res = guard_with_policies("SELECT c.fst_nm, c.cust_id, c.email_addr, fst_nm FROM cust_mstr AS c", "sqlite",
                              ALLOWED, RESTRICTED, 500, MASK)
    assert res.masked == {0: ("cust_mstr", "fst_nm"), 2: ("cust_mstr", "email_addr"), 3: ("cust_mstr", "fst_nm")}
    assert mask_rows(run(engine, res.sql), res.masked)[0] == ["A***", 1, "a***@example.com", "A***"]


@pytest.mark.parametrize("sql,why", [
    ("SELECT UPPER(email_addr) FROM cust_mstr", "restricted"),
    ("SELECT email_addr || 'x' FROM cust_mstr", "restricted"),
    ("SELECT * FROM cust_mstr", "SELECT \\*"),
    ("SELECT c.* FROM cust_mstr c", "SELECT \\*"),
    ("SELECT o.*, c.email_addr FROM sls_ord_hdr o JOIN cust_mstr c ON c.cust_id = o.cust_id", "name the columns"),
    ("SELECT cust_id FROM cust_mstr WHERE email_addr LIKE 'a%'", "restricted"),
    ("SELECT cust_id, email_addr FROM cust_mstr WHERE email_addr LIKE 'a%'", "restricted"),
    ("SELECT seg_cd, COUNT(*) FROM cust_mstr GROUP BY email_addr", "restricted"),
    ("SELECT cust_id FROM cust_mstr ORDER BY email_addr", "restricted"),
    ("SELECT cust_id, email_addr AS e FROM cust_mstr ORDER BY e", "can only be projected"),
    ("SELECT cust_id, email_addr FROM cust_mstr ORDER BY 2", "can only be projected"),
    ("SELECT email_addr, COUNT(*) FROM cust_mstr GROUP BY 1", "can only be projected"),
    ("SELECT o.ord_id FROM sls_ord_hdr o JOIN cust_mstr c ON c.email_addr = o.chnl_cd", "restricted"),
    ("SELECT ord_id FROM sls_ord_hdr JOIN cust_mstr USING (email_addr)", "restricted"),
    ("SELECT COUNT(*) FROM cust_mstr HAVING MAX(email_addr) > 'a'", "restricted"),
    ("SELECT ROW_NUMBER() OVER (ORDER BY email_addr) FROM cust_mstr", "restricted"),
    ("SELECT cust_id FROM cust_mstr WHERE EXISTS (SELECT 1 FROM cust_mstr x WHERE x.email_addr = 'a')", "restricted"),
    ("SELECT d.m FROM (SELECT email_addr AS m FROM cust_mstr) d", "restricted"),
    ("SELECT m FROM (SELECT email_addr AS m FROM cust_mstr) d", "restricted"),
    ("WITH c AS (SELECT email_addr AS m FROM cust_mstr) SELECT COUNT(*) FROM c WHERE m LIKE 'a%'", "restricted"),
    ("WITH c AS (SELECT email_addr AS m FROM cust_mstr) SELECT UPPER(m) FROM c", "restricted"),
    ("WITH c AS (SELECT email_addr AS m FROM cust_mstr) SELECT * FROM c", "SELECT \\*"),
    ("WITH c AS (SELECT * FROM cust_mstr) SELECT cust_id FROM c", "SELECT \\*"),
    ("WITH c AS (SELECT email_addr AS m FROM cust_mstr) SELECT x FROM (SELECT m AS x FROM c) d", "restricted"),
])
def test_masking_still_blocks_non_plain_uses(sql, why):
    with pytest.raises(UnsafeSQL, match=why):
        guard_with_policies(sql, "sqlite", ALLOWED, RESTRICTED, 500, MASK)
    with pytest.raises(UnsafeSQL):
        guard_with_policies(sql, "sqlite", ALLOWED, RESTRICTED, 500, BLOCK)


def test_block_mode_rejects_plain_projection_like_before():
    with pytest.raises(UnsafeSQL, match="restricted"):
        guard_with_policies("SELECT cust_id, email_addr AS e FROM cust_mstr", "sqlite", ALLOWED, RESTRICTED, 500,
                            BLOCK)
    with pytest.raises(UnsafeSQL, match="restricted"):
        guard("SELECT cust_id, email_addr AS e FROM cust_mstr", "sqlite", ALLOWED, RESTRICTED)
    # a principal who may read PII has no restricted columns: nothing to mask, nothing blocked
    res = guard_with_policies("SELECT email_addr FROM cust_mstr", "sqlite", ALLOWED, {}, 500, MASK)
    assert res.masked == {} and "email_addr" in res.sql


def test_masking_follows_ctes_and_unions(engine):
    res = guard_with_policies("WITH c AS (SELECT cust_id, email_addr AS mail FROM cust_mstr) "
                              "SELECT mail, c.cust_id FROM c ORDER BY c.cust_id", "sqlite", ALLOWED, RESTRICTED, 500,
                              MASK)
    assert res.masked == {0: ("cust_mstr", "email_addr")}
    assert mask_rows(run(engine, res.sql), res.masked)[0] == ["a***@example.com", 1]
    chained = ("WITH c AS (SELECT cust_id, email_addr AS mail FROM cust_mstr), "
               "d AS (SELECT mail AS m2, cust_id FROM c) SELECT cust_id, x.m2 FROM d AS x")
    assert mask_plan(chained, "sqlite", RESTRICTED) == {1: ("cust_mstr", "email_addr")}
    declared = "WITH c(k, m) AS (SELECT cust_id, email_addr FROM cust_mstr) SELECT m FROM c"
    assert mask_plan(declared, "sqlite", RESTRICTED) == {0: ("cust_mstr", "email_addr")}
    # a CTE that keeps the restricted column but is only used for safe columns: fine, nothing leaves masked
    assert mask_plan("WITH c AS (SELECT cust_id, email_addr FROM cust_mstr) SELECT cust_id FROM c", "sqlite",
                     RESTRICTED) == {}
    union = "SELECT cust_id, email_addr FROM cust_mstr UNION ALL SELECT cust_id, fst_nm FROM cust_mstr"
    assert mask_plan(union, "sqlite", RESTRICTED) == {1: ("cust_mstr", "email_addr")}
    assert mask_plan("SELECT cust_id, seg_cd FROM cust_mstr", "sqlite", RESTRICTED) == {}


def test_masking_combined_with_row_filter(engine):
    res = guard_with_policies("SELECT c.cust_id, c.email_addr FROM cust_mstr c ORDER BY c.cust_id", "sqlite",
                              ALLOWED, RESTRICTED, 500, Policies(row_filters=FILTERS, pii="mask"))
    assert res.masked == {1: ("cust_mstr", "email_addr")}
    assert mask_rows(run(engine, res.sql), res.masked) == [[1, "a***@example.com"], [2, "b***@corp.io"]]


@pytest.mark.parametrize("column,value,expected", [
    ("email_addr", "ann@example.com", "a***@example.com"),
    ("email_addr", "Bob.Smith@mail.corp.io", "B***@mail.corp.io"),
    ("phone_no", "+1 555-123-4567", "***4567"),
    ("mobile", 5551234, "***1234"),
    ("x", "020 7946 0958", "***0958"),
    ("dob", "1987-03-14", "1987-**-**"),
    ("created_at", "1987-03-14T10:00:00", "1987-**-**"),
    ("fst_nm", "Ann", "A***"),
    ("fst_nm", "", "***"),
    ("cust_id", 42, "4***"),
    ("email_addr", None, None),
])
def test_mask_value(column, value, expected):
    assert mask_value(column, value) == expected


def test_mask_rows_copies_and_ignores_short_rows():
    rows = [[1, "ann@example.com"], [2]]
    out = mask_rows(rows, {1: ("cust_mstr", "email_addr")})
    assert out == [[1, "a***@example.com"], [2]] and rows[0][1] == "ann@example.com"
    assert mask_rows(rows, {}) is rows


# -- principals and key files ------------------------------------------------------------------------------------


def test_principal_defaults_and_parse_policies():
    p = Principal("x", "analyst")
    assert p.policies == Policies() and p.policies.pii == "block" and p.policies.row_filters == {}
    assert hash(p) == hash(Principal("x", "analyst"))
    pol = parse_policies({"row_filters": {"SLS_ORD_HDR": " chnl_cd = 'WEB' ", "cust_mstr": "seg_cd IN ('CNS','SMB')"},
                          "pii": "mask"})
    assert pol == Policies({"sls_ord_hdr": "chnl_cd = 'WEB'", "cust_mstr": "seg_cd IN ('CNS','SMB')"}, "mask")
    assert parse_policies(None) == parse_policies({}) == Policies()
    assert parse_policies({"pii": "MASK"}).pii == "mask"
    for bad in [{"pii": "hide"}, {"row_filters": "x = 1"}, {"row_filters": {"t": ""}}, {"row_filters": {"t": 3}},
                {"nope": 1}, "mask"]:
        with pytest.raises(ValueError):
            parse_policies(bad)


def test_api_key_auth_loads_policies(tmp_path):
    key, entry = new_key_entry("web-agent", "agent", ["demo"],
                               {"row_filters": {"sls_ord_hdr": "chnl_cd = 'WEB'"}, "pii": "mask"})
    plain_key, plain_entry = new_key_entry("plain", "viewer", ["*"])
    assert "policies" not in next(iter(plain_entry.values()))
    with pytest.raises(ValueError):
        new_key_entry("bad", "agent", ["*"], {"pii": "nope"})
    keys_file = tmp_path / "api_keys.yaml"
    keys_file.write_text(yaml.safe_dump({**entry, **plain_entry}))
    auth = ApiKeyAuth(keys_file)
    p = auth.authenticate(key)
    assert p == Principal("web-agent", "agent", frozenset({"demo"}),
                          Policies({"sls_ord_hdr": "chnl_cd = 'WEB'"}, "mask"))
    assert p.policies.pii == "mask" and p.can("sql:run", "demo")
    assert auth.authenticate(plain_key).policies == Policies()
    assert auth.authenticate("nope") is None
    assert hash_key(key) in entry
    # development keys carry no policies
    assert ApiKeyAuth(None).authenticate("kp-dev-analyst").policies == Policies()
