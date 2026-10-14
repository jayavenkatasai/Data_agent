"""Learning from query history: usage counts, co-usage and observed join keys."""

import shutil

from conftest import make_platform

from kp.governance.rbac import Principal
from kp.service.context import ContextService
from kp.usage.query_log import join_confidence, parse_usage

P = Principal("u", "analyst")

LOG = """
-- the monthly revenue report
SELECT c.cat_nm, SUM(f.net_amt) FROM dw_fct_sales f JOIN prod p ON p.prod_id = f.prod_id
JOIN prod_cat c ON c.cat_id = p.cat_id GROUP BY c.cat_nm;

SELECT w.wh_nm, SUM(i.qty_on_hnd) FROM inv_stk i JOIN whse w ON w.wh_id = i.wh_id GROUP BY w.wh_nm;
SELECT w.wh_nm, SUM(i.qty_on_hnd) FROM inv_stk i JOIN whse w ON w.wh_id = i.wh_id WHERE w.wh_nm LIKE 'C%';

WITH recent AS (SELECT * FROM sls_ord_hdr WHERE ord_dt >= '2025-01-01')
SELECT e.fst_nm, COUNT(*) FROM recent r JOIN emp e ON e.emp_id = r.emp_id GROUP BY e.fst_nm;

SELECT s.carrier_nm, COUNT(*) FROM shpmt s JOIN sls_ord_hdr h ON h.ord_id = s.ord_id GROUP BY s.carrier_nm;
SELECT h.chnl_cd, COUNT(*) FROM sls_ord_hdr h GROUP BY h.chnl_cd;
this is not sql at all;
"""


def test_parse_usage_counts_tables_pairs_and_joins():
    u = parse_usage([s for s in LOG.split(";") if s.strip()], "sqlite")
    assert u.statements == 7 and u.unparsed == 1
    assert u.tables["inv_stk"] == 2 and u.tables["whse"] == 2 and u.tables["sls_ord_hdr"] == 3
    assert u.pairs[("inv_stk", "whse")] == 2
    assert u.joins[(("inv_stk", "wh_id"), ("whse", "wh_id"))] == 2
    assert u.joins[(("prod", "prod_id"), ("dw_fct_sales", "prod_id"))] == 1 or \
        u.joins[(("dw_fct_sales", "prod_id"), ("prod", "prod_id"))] == 1
    assert "recent" not in u.tables  # CTE names are not tables
    assert u.co_used("whse") == [("inv_stk", 2)]
    assert join_confidence(1) == 0.66 and join_confidence(10) == 0.95


def test_query_log_feeds_usage_counts_joins_and_retrieval(data_dir, tmp_path):
    db = tmp_path / "acme.db"
    shutil.copy(data_dir / "acme.db", db)
    log = tmp_path / "query_log.sql"
    log.write_text(LOG + "\n" + "\n".join(
        f"SELECT COUNT(*) FROM shpmt s JOIN sls_ord_hdr h ON h.ord_id = s.ord_id WHERE h.chnl_cd = 'C{i}';"
        for i in range(5)), encoding="utf-8")
    p = make_platform(tmp_path / "state")
    p.create_workspace("w")
    p.install_pack("w", "commerce")
    p.add_source("w", "acme", "sql", {"url": f"sqlite:///{db}", "query_log": str(log)})
    report = p.run("w")
    stage = next(s for s in report.stages if s.stage == "acme:usage")
    assert stage.details["statements"] == 12 and stage.details["unparsed"] == 1
    assert stage.details["observed_joins"] >= 4
    hdr = p.graph.get("urn:kp:w:acme:sls_ord_hdr")
    assert hdr.get("query_count") == 8 and {c["table"] for c in hdr.get("co_used_with")} >= {"shpmt", "emp"}
    # declared keys are left alone; the join the queries wrote is already a declared FK, so no duplicate edge
    refs = p.graph.out_edges("urn:kp:w:acme:shpmt.ord_id", "REFERENCES")
    assert len(refs) == 1 and refs[0].props["origin"] == "declared"
    # retrieval: a question about shipments brings the order header along because people query them together
    ctx = ContextService(p)
    c = ctx.sql_context(P, "w", "shipments by carrier")
    assert {t["name"] for t in c["tables"]} >= {"shpmt", "sls_ord_hdr"}
