"""Generates the sample datasets used by the demo, the tests and the evals. Deterministic (seeded).

acme/acme_oltp.db   SQLite OLTP system: 15 tables with cryptic legacy names, declared FKs, and three
                    warehouse/report views on top (dw_fct_sales, dw_dim_cust, rpt_monthly_rev) -> lineage.
marketplace/*.csv   A marketplace export with NO declared keys -> relationships must be inferred.
docs/*.md           Policy and metric definition documents -> unstructured connector."""

from __future__ import annotations

import csv
import random
import sqlite3
from datetime import date, datetime, timedelta
from pathlib import Path

HERE = Path(__file__).parent
FIRST = ["Asha", "Ravi", "Maria", "John", "Wei", "Fatima", "Liam", "Sofia", "Arjun", "Emma", "Noah", "Priya",
         "Lucas", "Mei", "Omar", "Chloe", "Ivan", "Zara", "Kenji", "Ana"]
LAST = ["Sharma", "Reddy", "Garcia", "Smith", "Chen", "Khan", "Brown", "Rossi", "Patel", "Muller", "Silva",
        "Kim", "Nguyen", "Lopez", "Ali", "Dubois", "Novak", "Haddad", "Sato", "Costa"]
CITIES = [("Austin", "TX"), ("Seattle", "WA"), ("Denver", "CO"), ("Boston", "MA"), ("Miami", "FL"),
          ("Chicago", "IL"), ("Phoenix", "AZ"), ("Portland", "OR"), ("Atlanta", "GA"), ("Columbus", "OH")]
CATS = [("Electronics", None), ("Phones", 1), ("Laptops", 1), ("Audio", 1), ("Home", None), ("Kitchen", 5),
        ("Furniture", 5), ("Outdoor", None), ("Camping", 8), ("Cycling", 8), ("Apparel", None), ("Shoes", 11),
        ("Jackets", 11), ("Toys", None), ("Books", None)]
ADJ = ["Pro", "Lite", "Max", "Mini", "Classic", "Ultra", "Eco", "Smart", "Prime", "Flex"]


def _d(rng: random.Random, start: date, days: int) -> date:
    return start + timedelta(days=rng.randrange(days))


def build_acme(path: Path, rng: random.Random) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        path.unlink()
    db = sqlite3.connect(path)
    db.executescript("""
    PRAGMA foreign_keys = ON;
    CREATE TABLE cust_seg (seg_cd TEXT PRIMARY KEY, seg_nm TEXT NOT NULL);
    CREATE TABLE cust_mstr (
        cust_id INTEGER PRIMARY KEY, fst_nm TEXT, lst_nm TEXT, email_addr TEXT, phn_no TEXT, dob DATE,
        crt_dt DATE, seg_cd TEXT REFERENCES cust_seg(seg_cd));
    CREATE TABLE cust_addr (
        addr_id INTEGER PRIMARY KEY, cust_id INTEGER REFERENCES cust_mstr(cust_id), line1 TEXT,
        city_nm TEXT, state_cd TEXT, postal_cd TEXT, cntry_cd TEXT, is_prmy INTEGER);
    CREATE TABLE prod_cat (cat_id INTEGER PRIMARY KEY, cat_nm TEXT, parent_cat_id INTEGER REFERENCES prod_cat(cat_id));
    CREATE TABLE supp (supp_id INTEGER PRIMARY KEY, supp_nm TEXT, cntry_cd TEXT);
    CREATE TABLE prod (
        prod_id INTEGER PRIMARY KEY, prod_nm TEXT, sku_cd TEXT, cat_id INTEGER REFERENCES prod_cat(cat_id),
        supp_id INTEGER REFERENCES supp(supp_id), unit_prc REAL, unit_cost REAL, actv_flg INTEGER);
    CREATE TABLE emp (
        emp_id INTEGER PRIMARY KEY, fst_nm TEXT, lst_nm TEXT, email_addr TEXT, hire_dt DATE, dept_cd TEXT,
        mgr_emp_id INTEGER REFERENCES emp(emp_id));
    CREATE TABLE sls_ord_hdr (
        ord_id INTEGER PRIMARY KEY, cust_id INTEGER REFERENCES cust_mstr(cust_id), ord_dt DATE,
        ord_sts_cd TEXT, chnl_cd TEXT, ship_addr_id INTEGER REFERENCES cust_addr(addr_id),
        emp_id INTEGER REFERENCES emp(emp_id));
    CREATE TABLE sls_ord_ln (
        ord_ln_id INTEGER PRIMARY KEY, ord_id INTEGER REFERENCES sls_ord_hdr(ord_id), ln_no INTEGER,
        prod_id INTEGER REFERENCES prod(prod_id), qty INTEGER, unit_prc REAL, disc_amt REAL);
    CREATE TABLE pmt (
        pmt_id INTEGER PRIMARY KEY, ord_id INTEGER REFERENCES sls_ord_hdr(ord_id), pmt_dt DATE,
        pmt_amt REAL, pmt_mthd_cd TEXT);
    CREATE TABLE shpmt (
        shpmt_id INTEGER PRIMARY KEY, ord_id INTEGER REFERENCES sls_ord_hdr(ord_id), shp_dt DATE,
        dlvry_dt DATE, carrier_nm TEXT, trk_no TEXT);
    CREATE TABLE whse (wh_id INTEGER PRIMARY KEY, wh_nm TEXT, city_nm TEXT);
    CREATE TABLE inv_stk (
        wh_id INTEGER REFERENCES whse(wh_id), prod_id INTEGER REFERENCES prod(prod_id), qty_on_hnd INTEGER,
        last_cnt_dt DATE, PRIMARY KEY (wh_id, prod_id));
    CREATE TABLE rtn (
        rtn_id INTEGER PRIMARY KEY, ord_ln_id INTEGER REFERENCES sls_ord_ln(ord_ln_id), rtn_dt DATE,
        rsn_cd TEXT, rfnd_amt REAL);
    """)
    db.executemany("INSERT INTO cust_seg VALUES (?,?)",
                   [("CNS", "Consumer"), ("SMB", "Small business"), ("ENT", "Enterprise")])
    start = date(2023, 1, 1)
    custs, addrs = [], []
    for cid in range(1, 1501):
        fn, ln = rng.choice(FIRST), rng.choice(LAST)
        custs.append((cid, fn, ln, f"{fn.lower()}.{ln.lower()}{cid}@example.com",
                      f"+1-555-{rng.randrange(1000, 9999)}", _d(rng, date(1960, 1, 1), 15000).isoformat(),
                      _d(rng, date(2021, 1, 1), 900).isoformat(), rng.choices(["CNS", "SMB", "ENT"], [7, 2, 1])[0]))
    db.executemany("INSERT INTO cust_mstr VALUES (?,?,?,?,?,?,?,?)", custs)
    aid = 0
    for cid in range(1, 1501):
        for k in range(rng.choice([1, 1, 1, 2])):
            aid += 1
            city, st = rng.choice(CITIES)
            addrs.append((aid, cid, f"{rng.randrange(1, 999)} {rng.choice(['Oak', 'Main', 'Pine', 'Lake'])} St",
                          city, st, f"{rng.randrange(10000, 99999)}", "US", 1 if k == 0 else 0))
    db.executemany("INSERT INTO cust_addr VALUES (?,?,?,?,?,?,?,?)", addrs)
    db.executemany("INSERT INTO prod_cat VALUES (?,?,?)", [(i + 1, n, p) for i, (n, p) in enumerate(CATS)])
    db.executemany("INSERT INTO supp VALUES (?,?,?)",
                   [(i, f"Supplier {i:02d} Ltd", rng.choice(["US", "CN", "DE", "IN", "VN"])) for i in range(1, 21)])
    prods = []
    for pid in range(1, 151):
        cat = rng.randrange(1, len(CATS) + 1)
        price = round(rng.uniform(8, 1500), 2)
        prods.append((pid, f"{CATS[cat - 1][0]} {rng.choice(ADJ)} {pid}", f"SKU-{pid:05d}", cat,
                      rng.randrange(1, 21), price, round(price * rng.uniform(0.4, 0.8), 2),
                      1 if rng.random() > 0.1 else 0))
    db.executemany("INSERT INTO prod VALUES (?,?,?,?,?,?,?,?)", prods)
    emps = [(1, "Grace", "Hopper", "grace.hopper@acme.example", "2018-03-01", "SLS", None)]
    for eid in range(2, 41):
        fn, ln = rng.choice(FIRST), rng.choice(LAST)
        emps.append((eid, fn, ln, f"{fn.lower()}.{ln.lower()}@acme.example",
                     _d(rng, date(2018, 1, 1), 2000).isoformat(), rng.choice(["SLS", "SUP", "OPS"]),
                     1 if eid < 6 else rng.randrange(2, 6)))
    db.executemany("INSERT INTO emp VALUES (?,?,?,?,?,?,?)", emps)
    addr_by_cust: dict[int, list[int]] = {}
    for a in addrs:
        addr_by_cust.setdefault(a[1], []).append(a[0])
    hdrs, lines, pmts, ships, rtns = [], [], [], [], []
    lid = 0
    price = {p[0]: p[5] for p in prods}
    for oid in range(1, 6001):
        cid = rng.randrange(1, 1501)
        od = _d(rng, start, 900)
        sts = rng.choices(["DLV", "SHP", "PLC", "CXL"], [80, 8, 5, 7])[0]
        hdrs.append((oid, cid, od.isoformat(), sts, rng.choice(["WEB", "APP", "STR"]),
                     rng.choice(addr_by_cust[cid]), rng.randrange(1, 41)))
        total = 0.0
        for n in range(1, rng.choice([1, 1, 2, 2, 3, 4]) + 1):
            lid += 1
            pid = rng.randrange(1, 151)
            q = rng.choice([1, 1, 1, 2, 3])
            disc = round(price[pid] * q * rng.choice([0, 0, 0, 0.05, 0.1]), 2)
            lines.append((lid, oid, n, pid, q, price[pid], disc))
            total += price[pid] * q - disc
            if sts == "DLV" and rng.random() < 0.04:
                rtns.append((len(rtns) + 1, lid, (od + timedelta(days=rng.randrange(5, 30))).isoformat(),
                             rng.choice(["DMG", "SIZE", "NLW", "LATE"]), round(price[pid] * q - disc, 2)))
        if sts != "CXL":
            pmts.append((len(pmts) + 1, oid, od.isoformat(), round(total, 2), rng.choice(["CARD", "WLT", "COD"])))
        if sts in ("DLV", "SHP"):
            sd = od + timedelta(days=rng.randrange(0, 3))
            dd = (sd + timedelta(days=rng.randrange(1, 8))).isoformat() if sts == "DLV" else None
            ships.append((len(ships) + 1, oid, sd.isoformat(), dd, rng.choice(["UPS", "FedEx", "USPS"]),
                          f"1Z{rng.randrange(10**9, 10**10)}"))
    db.executemany("INSERT INTO sls_ord_hdr VALUES (?,?,?,?,?,?,?)", hdrs)
    db.executemany("INSERT INTO sls_ord_ln VALUES (?,?,?,?,?,?,?)", lines)
    db.executemany("INSERT INTO pmt VALUES (?,?,?,?,?)", pmts)
    db.executemany("INSERT INTO shpmt VALUES (?,?,?,?,?,?)", ships)
    db.executemany("INSERT INTO rtn VALUES (?,?,?,?,?)", rtns)
    db.executemany("INSERT INTO whse VALUES (?,?,?)",
                   [(1, "Central DC", "Columbus"), (2, "West DC", "Phoenix"), (3, "East DC", "Atlanta"),
                    (4, "North DC", "Chicago")])
    db.executemany("INSERT INTO inv_stk VALUES (?,?,?,?)",
                   [(w, p, rng.randrange(0, 400), _d(rng, date(2025, 1, 1), 200).isoformat())
                    for w in range(1, 5) for p in range(1, 151)])
    db.executescript("""
    CREATE VIEW dw_fct_sales AS
    SELECT l.ord_ln_id, h.ord_id, h.ord_dt, h.cust_id, l.prod_id, l.qty,
           l.qty * l.unit_prc AS gross_amt,
           l.qty * l.unit_prc - l.disc_amt AS net_amt,
           l.qty * (l.unit_prc - p.unit_cost) - l.disc_amt AS mrgn_amt
    FROM sls_ord_ln l
    JOIN sls_ord_hdr h ON h.ord_id = l.ord_id
    JOIN prod p ON p.prod_id = l.prod_id
    WHERE h.ord_sts_cd <> 'CXL';

    CREATE VIEW dw_dim_cust AS
    SELECT c.cust_id, c.fst_nm || ' ' || c.lst_nm AS full_nm, s.seg_nm, a.city_nm, a.state_cd
    FROM cust_mstr c
    JOIN cust_seg s ON s.seg_cd = c.seg_cd
    LEFT JOIN cust_addr a ON a.cust_id = c.cust_id AND a.is_prmy = 1;

    CREATE VIEW rpt_monthly_rev AS
    SELECT substr(ord_dt, 1, 7) AS rpt_mo, SUM(net_amt) AS tot_net_amt, COUNT(DISTINCT ord_id) AS ord_cnt
    FROM dw_fct_sales
    GROUP BY substr(ord_dt, 1, 7);
    """)
    db.commit()
    db.close()


def _hex(rng: random.Random, n: int = 12) -> str:
    return f"{rng.getrandbits(n * 4):0{n}x}"


def build_marketplace(root: Path, rng: random.Random) -> None:
    root.mkdir(parents=True, exist_ok=True)

    def write(name: str, header: list[str], rows: list[tuple]) -> None:
        with (root / f"{name}.csv").open("w", newline="") as f:
            w = csv.writer(f)
            w.writerow(header)
            w.writerows(rows)

    sellers = [(_hex(rng), *rng.choice(CITIES)) for _ in range(80)]
    write("sellers", ["seller_id", "seller_city", "seller_state"], sellers)
    buyers = [(_hex(rng), *rng.choice(CITIES), _d(rng, date(2022, 1, 1), 700).isoformat()) for _ in range(1200)]
    write("buyers", ["buyer_uid", "buyer_city", "buyer_state", "signup_date"], buyers)
    listings = []
    for _ in range(400):
        cat = rng.choice(CATS)[0]
        listings.append((_hex(rng), rng.choice(sellers)[0], f"{cat} {rng.choice(ADJ)} {rng.randrange(100, 999)}",
                         cat.lower(), round(rng.uniform(5, 900), 2)))
    write("listings", ["listing_id", "seller_id", "title", "category", "price"], listings)
    orders, items, reviews = [], [], []
    for _ in range(4000):
        ref = _hex(rng)
        ts = datetime(2024, 1, 1) + timedelta(minutes=rng.randrange(0, 60 * 24 * 600))
        orders.append((ref, rng.choice(buyers)[0], ts.isoformat(sep=" "),
                       rng.choices(["delivered", "shipped", "canceled"], [88, 6, 6])[0]))
        for seq in range(1, rng.choice([1, 1, 2, 3]) + 1):
            lst = rng.choice(listings)
            items.append((ref, seq, lst[0], lst[4], round(rng.uniform(4, 40), 2)))
        if rng.random() < 0.6:
            reviews.append((_hex(rng), ref, rng.choices([1, 2, 3, 4, 5], [5, 5, 10, 30, 50])[0],
                            (ts + timedelta(days=rng.randrange(3, 20))).isoformat(sep=" ")))
    write("orders", ["order_ref", "buyer_uid", "purchase_ts", "status"], orders)
    write("order_items", ["order_ref", "item_seq", "listing_id", "price", "freight_value"], items)
    write("reviews", ["review_id", "order_ref", "score", "comment_ts"], reviews)


DOCS = {
    "returns_policy.md": """# Returns and refunds policy

## Eligibility
Customers may return a product within 30 days of the delivery date. Items must be unused and in the
original packaging. Each return is recorded against the specific order line, not the whole order.

## Refunds
Refunds are issued to the original payment method within 5 business days after the warehouse receives
the item. The refund amount equals the net amount paid for the line, excluding freight.

## Reason codes
DMG means the item arrived damaged. SIZE means wrong size or fit. NLW means no longer wanted.
LATE means the shipment was delivered after the promised date.
""",
    "customer_segments.md": """# Customer segments

Every customer belongs to exactly one segment, set when the account is created.

## Consumer (CNS)
Individual shoppers buying for personal use. Most orders come through the web and app channels.

## Small business (SMB)
Businesses with fewer than 50 employees. They often place repeat orders and use card payments.

## Enterprise (ENT)
Large organisations with negotiated pricing. Orders are usually handled by a named sales employee.
""",
    "metric_definitions.md": """# Sales metric definitions

## Revenue
Revenue always means net sales: quantity times unit price, minus discounts. Cancelled orders are
excluded. Freight is not revenue.

## Average order value
Total revenue divided by the number of distinct orders in the same period.

## Gross margin
Net sales minus the unit cost of the products sold.

## Fulfilment time
The number of days between the ship date and the delivery date of a shipment.
""",
}


def build_docs(root: Path) -> None:
    root.mkdir(parents=True, exist_ok=True)
    for name, body in DOCS.items():
        (root / name).write_text(body)


def main() -> None:
    build_acme(HERE / "acme" / "acme_oltp.db", random.Random(7))
    build_marketplace(HERE / "marketplace", random.Random(11))
    build_docs(HERE / "docs")
    print("datasets ready:", HERE)


if __name__ == "__main__":
    main()
