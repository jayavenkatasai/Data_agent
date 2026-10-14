"""Generates the nutrition sample dataset: a personalised-supplements subscription business. Deterministic (seeded).

nutrition/persona_ops.db   SQLite OLTP system: 14 tables with semi-cryptic legacy names that only the nutrition pack's
                           abbreviation table can expand (mbr, sub_hdr, sku_ingr, assmt, ...), declared primary and
                           foreign keys, and three views (dw_active_subs, rpt_mrr_monthly, dw_sku_dose) -> lineage.
nutrition_docs/*.md        Dosing policy, subscription terms and goal definitions -> documents connector.

Run: python datasets/generate_nutrition.py"""

from __future__ import annotations

import random
import sqlite3
from datetime import date, timedelta
from pathlib import Path

HERE = Path(__file__).parent
TODAY = date(2025, 9, 30)  # the "current date" of the dataset: active subscriptions ship after it

FIRST = ["Asha", "Ravi", "Maria", "John", "Wei", "Fatima", "Liam", "Sofia", "Arjun", "Emma", "Noah", "Priya",
         "Lucas", "Mei", "Omar", "Chloe", "Ivan", "Zara", "Kenji", "Ana", "Hannah", "Diego", "Leila", "Tomas"]
LAST = ["Sharma", "Reddy", "Garcia", "Smith", "Chen", "Khan", "Brown", "Rossi", "Patel", "Muller", "Silva",
        "Kim", "Nguyen", "Lopez", "Ali", "Dubois", "Novak", "Haddad", "Sato", "Costa", "Okafor", "Larsen"]
STATES = ["CA", "TX", "NY", "FL", "WA", "CO", "IL", "MA", "GA", "OR", "AZ", "NC", "OH", "PA", "MN"]

PLANS = [  # pln_id, pln_nm, bill_cyc_cd, mo_prc (monthly equivalent), actv_flg, max_sku_cnt
    (1, "Essentials", "MONTHLY", 29.0, 1, 3), (2, "Complete", "MONTHLY", 49.0, 1, 6),
    (3, "Complete Quarterly", "QUARTERLY", 45.0, 1, 6), (4, "Starter (legacy)", "MONTHLY", 19.0, 0, 2)]

# name, type, unit, daily value, tolerable upper intake level (NIH ODS adult values; None where none is set),
# typical dose range per serving used when formulating products (a few products deliberately exceed the UL)
INGREDIENTS = [
    ("Vitamin A", "VIT", "mcg", 900, 3000, 300, 1500), ("Vitamin C", "VIT", "mg", 90, 2000, 60, 1000),
    ("Vitamin D3", "VIT", "mcg", 20, 100, 10, 125), ("Vitamin E", "VIT", "mg", 15, 1000, 10, 200),
    ("Vitamin K2", "VIT", "mcg", 120, None, 45, 180), ("Thiamin (B1)", "VIT", "mg", 1.2, None, 1, 50),
    ("Riboflavin (B2)", "VIT", "mg", 1.3, None, 1, 25), ("Niacin (B3)", "VIT", "mg", 16, 35, 8, 30),
    ("Vitamin B6", "VIT", "mg", 1.7, 100, 2, 50), ("Folate", "VIT", "mcg", 400, 1000, 200, 800),
    ("Vitamin B12", "VIT", "mcg", 2.4, None, 25, 1000), ("Biotin", "VIT", "mcg", 30, None, 300, 5000),
    ("Pantothenic acid (B5)", "VIT", "mg", 5, None, 5, 50),
    ("Calcium", "MIN", "mg", 1300, 2500, 200, 600), ("Iron", "MIN", "mg", 18, 45, 5, 27),
    ("Magnesium", "MIN", "mg", 420, 350, 100, 400), ("Zinc", "MIN", "mg", 11, 40, 5, 50),
    ("Selenium", "MIN", "mcg", 55, 400, 25, 200), ("Copper", "MIN", "mg", 0.9, 10, 0.5, 2),
    ("Iodine", "MIN", "mcg", 150, 1100, 75, 225), ("Potassium", "MIN", "mg", 4700, None, 50, 300),
    ("Chromium", "MIN", "mcg", 35, None, 50, 400), ("Omega-3 (EPA+DHA)", "FAT", "mg", None, None, 250, 1200),
    ("Ashwagandha", "BOT", "mg", None, None, 125, 600), ("Turmeric curcumin", "BOT", "mg", None, None, 250, 1000),
    ("Ginger", "BOT", "mg", None, None, 100, 500), ("St John's wort", "BOT", "mg", None, None, 300, 900),
    ("Rhodiola", "BOT", "mg", None, None, 100, 400), ("Elderberry", "BOT", "mg", None, None, 150, 600),
    ("Echinacea", "BOT", "mg", None, None, 200, 500), ("Green tea extract", "BOT", "mg", None, None, 100, 400),
    ("Valerian root", "BOT", "mg", None, None, 200, 600), ("Melatonin", "OTH", "mg", None, None, 0.5, 5),
    ("L-theanine", "AMN", "mg", None, None, 100, 200), ("Creatine", "AMN", "g", None, None, 3, 5),
    ("Collagen peptides", "AMN", "g", None, None, 5, 10), ("CoQ10", "OTH", "mg", None, None, 50, 200),
    ("Probiotic blend", "PRO", "CFU", None, None, 1_000_000_000, 50_000_000_000),
    ("Lutein", "OTH", "mg", None, None, 6, 20), ("Glucosamine", "OTH", "mg", None, None, 500, 1500),
]
ING_ID = {name: i + 1 for i, (name, *_) in enumerate(INGREDIENTS)}

# product theme, hero ingredient, supporting ingredients, the health goal it targets
THEMES = [
    ("Sleep Support", "Melatonin", ["Magnesium", "L-theanine", "Valerian root", "Vitamin B6"], "Sleep"),
    ("Calm & Stress", "Ashwagandha", ["Magnesium", "L-theanine", "Rhodiola", "Vitamin B6"], "Stress"),
    ("Energy Complex", "Vitamin B12", ["Iron", "Vitamin B6", "Rhodiola", "CoQ10", "Thiamin (B1)"], "Energy"),
    ("Immune Defense", "Vitamin C", ["Zinc", "Vitamin D3", "Elderberry", "Echinacea", "Selenium"], "Immunity"),
    ("Daily Multi", "Vitamin D3", ["Vitamin A", "Vitamin C", "Vitamin E", "Folate", "Vitamin B12", "Zinc", "Iodine",
                                   "Selenium", "Riboflavin (B2)", "Niacin (B3)", "Pantothenic acid (B5)"], "Energy"),
    ("Omega Balance", "Omega-3 (EPA+DHA)", ["Vitamin E", "Vitamin D3"], "Heart health"),
    ("Bone Strength", "Calcium", ["Vitamin D3", "Vitamin K2", "Magnesium"], "Bone health"),
    ("Gut Health", "Probiotic blend", ["Ginger", "Zinc", "Turmeric curcumin"], "Digestion"),
    ("Joint Mobility", "Glucosamine", ["Turmeric curcumin", "Collagen peptides", "Vitamin C"], "Joint health"),
    ("Focus & Memory", "L-theanine", ["Vitamin B12", "Rhodiola", "Omega-3 (EPA+DHA)"], "Focus"),
    ("Skin & Hair", "Biotin", ["Collagen peptides", "Vitamin C", "Zinc", "Vitamin E"], "Skin & hair"),
    ("Sport Recovery", "Creatine", ["Magnesium", "Potassium", "Vitamin D3", "Collagen peptides"], "Fitness"),
    ("Iron Boost", "Iron", ["Vitamin C", "Folate", "Vitamin B12"], "Energy"),
    ("Mood Lift", "St John's wort", ["Vitamin B6", "Folate", "Omega-3 (EPA+DHA)"], "Stress"),
    ("Heart Care", "CoQ10", ["Omega-3 (EPA+DHA)", "Magnesium", "Potassium"], "Heart health"),
    ("Eye Health", "Lutein", ["Vitamin A", "Zinc", "Vitamin E"], "Focus"),
    ("Prenatal", "Folate", ["Iron", "Vitamin D3", "Iodine", "Calcium"], "Prenatal"),
    ("Green Vitality", "Green tea extract", ["Vitamin C", "Chromium", "Selenium"], "Fitness"),
]
FORMS = [("CAP", "Capsules"), ("SFTG", "Softgels"), ("TAB", "Tablets"), ("GUM", "Gummies"), ("PWD", "Powder")]
VARIANTS = ["", "Plus", "Max", "Daily", "Pro", "Mini"]
GOALS = [  # goal_nm, goal_cat_cd, goal_desc
    ("Sleep", "REST", "Fall asleep faster and wake less often during the night."),
    ("Stress", "MIND", "Feel calmer and cope better with daily pressure."),
    ("Energy", "VITALITY", "Reduce tiredness and keep energy steady through the day."),
    ("Immunity", "DEFENSE", "Support the immune system, especially in winter and when travelling."),
    ("Digestion", "GUT", "Less bloating and more regular digestion."),
    ("Heart health", "BODY", "Support healthy cholesterol, blood pressure and circulation."),
    ("Joint health", "BODY", "Keep joints mobile and comfortable."),
    ("Skin & hair", "BEAUTY", "Stronger hair and nails and healthier-looking skin."),
    ("Focus", "MIND", "Sharper concentration and memory."),
    ("Fitness", "BODY", "Recover faster from training and build strength."),
    ("Bone health", "BODY", "Maintain bone density, especially after 50."),
    ("Prenatal", "WOMEN", "Nutrient needs before, during and after pregnancy."),
]
GOAL_ID = {g[0]: i + 1 for i, g in enumerate(GOALS)}
CANCEL_REASONS = ["COST", "NOEFF", "TOOMANY", "MOVED", "OTHER"]
REVIEW_TITLES = {1: ["Did nothing", "Upset my stomach"], 2: ["Not for me", "Hard to swallow"],
                 3: ["Okay", "Too early to tell"], 4: ["Sleeping better", "Good value", "Noticeable difference"],
                 5: ["Life changing", "Exactly what I needed", "Will reorder"]}
REVIEW_COMMENTS = ["Took it for a month as part of my daily pack.", "Easy to take with breakfast.",
                   "My practitioner recommended this after my assessment.", "Capsules are a bit large.",
                   "Noticed a difference after about three weeks.", "Shipping was quick."]


def _d(rng: random.Random, start: date, days: int) -> date:
    return start + timedelta(days=rng.randrange(days))


def _add_months(d: date, n: int) -> date:
    m = d.month - 1 + n
    return date(d.year + m // 12, m % 12 + 1, min(d.day, 28))


def build_persona(path: Path, rng: random.Random) -> None:
    """The OLTP database of the supplements business. 2,000 members, 150 SKUs, 40 ingredients, ~8,000 orders."""
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        path.unlink()
    db = sqlite3.connect(path)
    db.executescript("""
    PRAGMA foreign_keys = ON;
    CREATE TABLE pln (
        pln_id INTEGER PRIMARY KEY, pln_nm TEXT NOT NULL, bill_cyc_cd TEXT, mo_prc REAL, actv_flg INTEGER,
        max_sku_cnt INTEGER);
    CREATE TABLE pract (
        pract_id INTEGER PRIMARY KEY, fst_nm TEXT, lst_nm TEXT, email_addr TEXT, cred_cd TEXT, spec_cd TEXT,
        hire_dt DATE, actv_flg INTEGER);
    CREATE TABLE mbr (
        mbr_id INTEGER PRIMARY KEY, fst_nm TEXT, lst_nm TEXT, email_addr TEXT, dob DATE, sex_cd TEXT,
        signup_dt DATE, mbr_stat_cd TEXT, seg_cd TEXT, state_cd TEXT, pract_id INTEGER REFERENCES pract(pract_id));
    CREATE TABLE sub_hdr (
        sub_id INTEGER PRIMARY KEY, mbr_id INTEGER REFERENCES mbr(mbr_id), pln_id INTEGER REFERENCES pln(pln_id),
        strt_dt DATE, end_dt DATE, sub_stat_cd TEXT, mo_prc REAL, nxt_ship_dt DATE, cncl_rsn_cd TEXT, cncl_dt DATE);
    CREATE TABLE sku_mstr (
        sku_id INTEGER PRIMARY KEY, sku_nm TEXT, sku_cd TEXT, frm_cd TEXT, srv_size INTEGER, srv_per_pack INTEGER,
        list_prc REAL, unit_cost REAL, actv_flg INTEGER, brnd_nm TEXT);
    CREATE TABLE ingr (
        ingr_id INTEGER PRIMARY KEY, ingr_nm TEXT, ingr_typ_cd TEXT, unt_cd TEXT, dv_amt REAL, ul_amt REAL);
    CREATE TABLE sku_ingr (
        sku_id INTEGER REFERENCES sku_mstr(sku_id), ingr_id INTEGER REFERENCES ingr(ingr_id), dse_amt REAL,
        dse_unt TEXT, dv_pct REAL, hero_flg INTEGER, PRIMARY KEY (sku_id, ingr_id));
    CREATE TABLE hlth_goal (
        goal_id INTEGER PRIMARY KEY, goal_nm TEXT, goal_cat_cd TEXT, goal_desc TEXT, actv_flg INTEGER);
    CREATE TABLE mbr_goal (
        mbr_id INTEGER REFERENCES mbr(mbr_id), goal_id INTEGER REFERENCES hlth_goal(goal_id), prio_no INTEGER,
        sel_dt DATE, prim_flg INTEGER, src_cd TEXT, PRIMARY KEY (mbr_id, goal_id));
    CREATE TABLE assmt (
        assmt_id INTEGER PRIMARY KEY, mbr_id INTEGER REFERENCES mbr(mbr_id), cmpl_dt DATE, ht_cm INTEGER,
        wt_kg REAL, actvty_lvl_cd TEXT, diet_cd TEXT, slp_hrs REAL, strs_lvl INTEGER, preg_flg INTEGER,
        med_flgs TEXT);
    CREATE TABLE ord_hdr (
        ord_id INTEGER PRIMARY KEY, mbr_id INTEGER REFERENCES mbr(mbr_id), sub_id INTEGER REFERENCES sub_hdr(sub_id),
        ord_dt DATE, ord_stat_cd TEXT, ord_typ_cd TEXT, tot_amt REAL, disc_amt REAL, ship_fee REAL, cur_cd TEXT);
    CREATE TABLE ord_ln (
        ord_ln_id INTEGER PRIMARY KEY, ord_id INTEGER REFERENCES ord_hdr(ord_id), ln_no INTEGER,
        sku_id INTEGER REFERENCES sku_mstr(sku_id), qty INTEGER, unit_prc REAL, disc_amt REAL, net_amt REAL);
    CREATE TABLE shp (
        shp_id INTEGER PRIMARY KEY, ord_id INTEGER REFERENCES ord_hdr(ord_id), ship_dt DATE, dlv_dt DATE,
        carr_nm TEXT, trk_no TEXT, shp_stat_cd TEXT, pack_cnt INTEGER);
    CREATE TABLE rvw (
        rvw_id INTEGER PRIMARY KEY, mbr_id INTEGER REFERENCES mbr(mbr_id), sku_id INTEGER REFERENCES sku_mstr(sku_id),
        scr INTEGER, ttl TEXT, cmt_txt TEXT, rvw_dt DATE, recmd_flg INTEGER);
    """)
    db.executemany("INSERT INTO pln VALUES (?,?,?,?,?,?)", PLANS)
    db.executemany("INSERT INTO hlth_goal VALUES (?,?,?,?,?)",
                   [(i + 1, n, c, d, 1) for i, (n, c, d) in enumerate(GOALS)])
    db.executemany("INSERT INTO ingr VALUES (?,?,?,?,?,?)",
                   [(i + 1, n, t, u, dv, ul) for i, (n, t, u, dv, ul, _lo, _hi) in enumerate(INGREDIENTS)])

    practs = []
    for pid in range(1, 26):
        fn, ln = rng.choice(FIRST), rng.choice(LAST)
        practs.append((pid, fn, ln, f"{fn.lower()}.{ln.lower()}@persona.example",
                       rng.choice(["RD", "RDN", "CNS", "ND"]),
                       rng.choice(["SLEEP", "SPORT", "GUT", "WOMEN", "GEN", "HEART"]),
                       _d(rng, date(2019, 1, 1), 2200).isoformat(), 1 if pid <= 21 else 0))
    db.executemany("INSERT INTO pract VALUES (?,?,?,?,?,?,?,?)", practs)

    # -- products and their formulations --------------------------------------------------------
    skus, formulations = [], []
    by_ingr = {row[0]: row for row in INGREDIENTS}
    for sku_id in range(1, 151):
        theme, hero, support, _goal = THEMES[(sku_id - 1) % len(THEMES)]
        frm_cd, frm_nm = rng.choice(FORMS)
        srv_size = 1 if frm_cd == "PWD" else rng.choice([1, 1, 2, 2, 3])
        srv_per_pack = rng.choice([30, 30, 60, 90])
        price = round(rng.uniform(14, 48) * (1.5 if srv_per_pack == 90 else 1.0), 2)
        variant = rng.choice(VARIANTS)
        name = " ".join(x for x in [theme, variant, frm_nm, f"{srv_per_pack * srv_size}ct"] if x)
        skus.append((sku_id, name, f"PSN-{sku_id:04d}", frm_cd, srv_size, srv_per_pack, price,
                     round(price * rng.uniform(0.25, 0.5), 2), 1 if rng.random() > 0.08 else 0,
                     rng.choice(["Persona", "Persona", "Persona", "Persona Clinical", "Persona Sport"])))
        chosen = [hero, *rng.sample(support, min(len(support), rng.choice([1, 2, 3, 4])))]
        for ing_name in chosen:
            _n, _t, unit, dv, _ul, lo, hi = by_ingr[ing_name]
            if unit == "CFU":
                dose = float(rng.choice([1, 5, 10, 25, 50]) * 1_000_000_000)
            elif hi <= 10:
                dose = round(rng.uniform(lo, hi), 1)
            else:
                dose = float(rng.choice(range(int(lo), int(hi) + 1, max(1, int((hi - lo) / 8)))))
            pct = round(dose / dv * 100) if dv else None
            formulations.append((sku_id, ING_ID[ing_name], dose, unit, pct, 1 if ing_name == hero else 0))
    db.executemany("INSERT INTO sku_mstr VALUES (?,?,?,?,?,?,?,?,?,?)", skus)
    db.executemany("INSERT INTO sku_ingr VALUES (?,?,?,?,?,?)", formulations)
    theme_skus: dict[str, list[int]] = {}
    for sku_id in range(1, 151):
        theme_skus.setdefault(THEMES[(sku_id - 1) % len(THEMES)][3], []).append(sku_id)

    # -- members, subscriptions, assessments, goals --------------------------------------------
    members, subs, assmts, mgoals = [], [], [], []
    signup_start = date(2024, 1, 1)
    for mid in range(1, 2001):
        fn, ln = rng.choice(FIRST), rng.choice(LAST)
        sex = rng.choices(["F", "M", "X"], [55, 43, 2])[0]
        signup = _d(rng, signup_start, (TODAY - signup_start).days)
        seg = rng.choices(["WELL", "ATHL", "CLIN", "CORP"], [60, 20, 15, 5])[0]
        my_subs: list[tuple] = []
        if rng.random() < 0.5:
            start = signup + timedelta(days=rng.randrange(0, 21))
            for _attempt in range(2):
                plan = rng.choices(PLANS, [45, 30, 22, 3])[0]
                status = rng.choices(["ACTV", "CNCL", "PAUS"], [55, 35, 10])[0]
                end = cncl = reason = nxt = None
                if status == "CNCL":
                    end = start + timedelta(days=rng.randrange(30, 420))
                    if end >= TODAY:
                        status, end = "ACTV", None
                    else:
                        cncl, reason = end, rng.choice(CANCEL_REASONS)
                if status == "ACTV":
                    nxt = TODAY + timedelta(days=rng.randrange(1, 31))
                promo = rng.choice([1.0, 1.0, 1.0, 0.9, 0.8])
                my_subs.append((len(subs) + len(my_subs) + 1, mid, plan[0], start.isoformat(),
                                end.isoformat() if end else None, status, round(plan[3] * promo, 2),
                                nxt.isoformat() if nxt else None, reason, cncl.isoformat() if cncl else None))
                if status != "CNCL" or rng.random() > 0.25:
                    break
                assert end is not None
                start = end + timedelta(days=rng.randrange(30, 120))
                if start >= TODAY - timedelta(days=14):
                    break
            subs.extend(my_subs)
            a_date = signup + timedelta(days=rng.randrange(0, 8))
            for k in range(2 if rng.random() < 0.3 else 1):
                if k:
                    a_date = a_date + timedelta(days=rng.randrange(90, 400))
                    if a_date > TODAY:
                        break
                preg = 1 if sex == "F" and rng.random() < 0.06 else 0
                meds = "NONE" if rng.random() < 0.7 else ",".join(
                    sorted(rng.sample(["SSRI", "ANTICOAG", "STATIN", "THYROID", "METFORMIN"], rng.choice([1, 1, 2]))))
                assmts.append((len(assmts) + 1, mid, a_date.isoformat(), rng.randrange(150, 196),
                               round(rng.uniform(48, 120), 1), rng.choice(["SED", "LIGHT", "MOD", "HIGH", "ATHL"]),
                               rng.choices(["OMNI", "VEG", "VEGAN", "PESC", "KETO", "GF"], [55, 15, 10, 10, 5, 5])[0],
                               round(rng.uniform(4.5, 9.0), 1), rng.randrange(1, 6), preg, meds))
            goals = rng.sample(GOALS, rng.choice([1, 2, 2, 3]))
            for prio, goal in enumerate(goals, start=1):
                mgoals.append((mid, GOAL_ID[goal[0]], prio, a_date.isoformat(), 1 if prio == 1 else 0,
                               "ASSMT" if rng.random() < 0.85 else "APP"))
        statuses = {s[5] for s in my_subs}
        m_status = "ACTV" if "ACTV" in statuses else "PAUS" if "PAUS" in statuses else "LAPS" if my_subs else "PROS"
        members.append((mid, fn, ln, f"{fn.lower()}.{ln.lower()}{mid}@example.com",
                        _d(rng, date(1950, 1, 1), 20000).isoformat(), sex, signup.isoformat(), m_status, seg,
                        rng.choice(STATES), rng.randrange(1, 22) if rng.random() < 0.85 else None))
    db.executemany("INSERT INTO mbr VALUES (?,?,?,?,?,?,?,?,?,?,?)", members)
    db.executemany("INSERT INTO sub_hdr VALUES (?,?,?,?,?,?,?,?,?,?)", subs)
    db.executemany("INSERT INTO assmt VALUES (?,?,?,?,?,?,?,?,?,?,?)", assmts)
    db.executemany("INSERT INTO mbr_goal VALUES (?,?,?,?,?,?)", mgoals)

    # -- orders, lines, shipments, reviews -----------------------------------------------------
    goals_of: dict[int, list[str]] = {}
    for mid, gid, *_rest in mgoals:
        goals_of.setdefault(mid, []).append(GOALS[gid - 1][0])
    price = {s[0]: s[6] for s in skus}
    plan_by_id = {p[0]: p for p in PLANS}
    hdrs, lines, ships, reviews = [], [], [], []
    delivered_lines: list[tuple[int, int, date]] = []

    def add_order(mid: int, sub_id: int | None, od: date, n_lines: int, line_disc: float) -> None:
        oid = len(hdrs) + 1
        age = (TODAY - od).days
        sts = "PROC" if age < 4 else "SHP" if age < 12 else "CXL" if rng.random() < 0.05 else "DLV"
        pool = [s for g in goals_of.get(mid, []) for s in theme_skus.get(g, [])] or list(range(1, 151))
        total, qty_total = 0.0, 0
        for n in range(1, n_lines + 1):
            sid = rng.choice(pool)
            q = rng.choice([1, 1, 1, 2]) if sub_id is None else 1
            disc = round(price[sid] * q * line_disc, 2)
            net = round(price[sid] * q - disc, 2)
            lines.append((len(lines) + 1, oid, n, sid, q, price[sid], disc, net))
            total += net
            qty_total += q
            if sts == "DLV":
                delivered_lines.append((mid, sid, od))
        ord_disc = round(rng.choice([5.0, 10.0]), 2) if sub_id is None and rng.random() < 0.1 else 0.0
        fee = 0.0 if total >= 40 else 4.95
        hdrs.append((oid, mid, sub_id, od.isoformat(), sts, "SUB" if sub_id else "ONE",
                     round(total - ord_disc + fee, 2), ord_disc, fee, "USD"))
        if sts in ("SHP", "DLV"):
            sd = od + timedelta(days=rng.randrange(0, 3))
            dd = (sd + timedelta(days=rng.randrange(1, 8))).isoformat() if sts == "DLV" else None
            ship_sts = "DLV" if sts == "DLV" else "TRANSIT"
            if sts == "DLV" and rng.random() < 0.012:
                ship_sts = rng.choice(["RTN", "LOST"])
            ships.append((len(ships) + 1, oid, sd.isoformat(), dd, rng.choice(["USPS", "UPS", "FedEx", "DHL"]),
                          f"PSN{rng.randrange(10**10, 10**11)}", ship_sts, qty_total))

    for sub in subs:
        sub_id, mid, pln_id, strt, end, status = sub[0], sub[1], sub[2], date.fromisoformat(sub[3]), sub[4], sub[5]
        plan = plan_by_id[pln_id]
        stop = date.fromisoformat(end) if end else TODAY
        if status == "PAUS":
            stop = min(stop, strt + timedelta(days=rng.randrange(30, 300)))
        d = strt
        while d <= stop:
            add_order(mid, sub_id, d, rng.choice(range(1, min(plan[5], 3) + 1)), 0.15)
            d = _add_months(d, 1 if plan[2] == "MONTHLY" else 3)
    for _ in range(700):
        m = rng.choice(members)
        signup = date.fromisoformat(m[6])
        add_order(m[0], None, _d(rng, signup, max((TODAY - signup).days, 1)), rng.choice([1, 1, 2, 3]), 0.0)
    db.executemany("INSERT INTO ord_hdr VALUES (?,?,?,?,?,?,?,?,?,?)", hdrs)
    db.executemany("INSERT INTO ord_ln VALUES (?,?,?,?,?,?,?,?)", lines)
    db.executemany("INSERT INTO shp VALUES (?,?,?,?,?,?,?,?)", ships)

    seen: set[tuple[int, int]] = set()
    for mid, sid, od in rng.sample(delivered_lines, min(3200, len(delivered_lines))):
        if (mid, sid) in seen or od + timedelta(days=10) > TODAY:
            continue
        seen.add((mid, sid))
        score = rng.choices([1, 2, 3, 4, 5], [4, 5, 12, 34, 45])[0]
        rd = od + timedelta(days=rng.randrange(10, 46))
        reviews.append((len(reviews) + 1, mid, sid, score, rng.choice(REVIEW_TITLES[score]),
                        rng.choice(REVIEW_COMMENTS), min(rd, TODAY).isoformat(),
                        1 if (score >= 4) != (rng.random() < 0.05) else 0))
    db.executemany("INSERT INTO rvw VALUES (?,?,?,?,?,?,?,?)", reviews)

    db.executescript("""
    CREATE VIEW dw_active_subs AS
    SELECT s.sub_id, s.mbr_id, m.seg_cd, m.state_cd, p.pln_nm, p.bill_cyc_cd, s.mo_prc, s.strt_dt, s.nxt_ship_dt
    FROM sub_hdr s
    JOIN pln p ON p.pln_id = s.pln_id
    JOIN mbr m ON m.mbr_id = s.mbr_id
    WHERE s.sub_stat_cd = 'ACTV';

    CREATE VIEW rpt_mrr_monthly AS
    SELECT substr(ord_dt, 1, 7) AS rpt_mo, SUM(tot_amt - ship_fee) AS mrr_amt,
           COUNT(DISTINCT sub_id) AS actv_sub_cnt, COUNT(*) AS ord_cnt
    FROM ord_hdr
    WHERE ord_typ_cd = 'SUB' AND ord_stat_cd <> 'CXL'
    GROUP BY substr(ord_dt, 1, 7);

    CREATE VIEW dw_sku_dose AS
    SELECT si.sku_id, k.sku_nm, k.frm_cd, si.ingr_id, i.ingr_nm, i.ingr_typ_cd, si.dse_amt, si.dse_unt, si.dv_pct,
           i.ul_amt, si.hero_flg
    FROM sku_ingr si
    JOIN sku_mstr k ON k.sku_id = si.sku_id
    JOIN ingr i ON i.ingr_id = si.ingr_id;
    """)
    db.commit()
    db.close()


DOCS = {
    "dosing_policy.md": """# Dosing and safety policy

## Serving and dose
Every product label states a serving: the number of capsules, softgels, tablets, gummies or scoops taken at one
time. Each ingredient's dose is stated per serving, together with the percent daily value where one exists.
The daily value is the reference intake used on labels; the upper limit is the tolerable upper intake level for
adults published by the NIH Office of Dietary Supplements.

## Upper limits
A member's recommended daily pack must stay under the upper limit for every nutrient across all products
combined. The limits that matter most for our range: preformed vitamin A 3000 mcg, vitamin D 100 mcg (4000 IU),
iron 45 mg, zinc 40 mg, supplemental magnesium 350 mg, calcium 2500 mg (2000 mg from age 51), selenium 400 mcg
and vitamin B6 100 mg per day. Botanicals have no official upper limit; practitioners follow the dose on the
label.

## Interactions and contraindications
St John's wort is never recommended to a member whose assessment lists an SSRI antidepressant. Vitamin K products
are not recommended to members on blood thinners without the prescriber's agreement. Iron is only recommended
when a deficiency has been diagnosed. Members whose assessment flags pregnancy are not offered retinol above the
upper limit and are directed to the prenatal range. Calcium and iron should be taken at different times of day,
and sustained zinc doses above 25 mg are paired with copper.

## Practitioner review
A practitioner reviews every assessment before the first subscription shipment and whenever the member updates
their medications or pregnancy status.
""",
    "subscription_terms.md": """# Subscription terms

## Plans and billing cycle
Members choose a plan: Essentials (up to 3 products, billed monthly), Complete (up to 6 products, billed monthly)
or Complete Quarterly (billed every three months at the monthly equivalent price). The legacy Starter plan is no
longer sold but existing subscriptions on it continue. The monthly price on a subscription may be lower than the
plan price when a promotion was applied at signup.

## Active, paused and cancelled
A subscription is active while it bills and ships on its cycle. A member may pause for up to three months;
a paused subscription does not bill, does not ship and does not count as active. Cancelling ends the subscription
on the cancellation date; the reason is recorded as COST (too expensive), NOEFF (no effect felt),
TOOMANY (too many products), MOVED (moved away) or OTHER.

## Active members and recurring revenue
An active member is a member with at least one active subscription. Monthly recurring revenue is the sum of the
monthly price of all active subscriptions; the monthly report shows the realised figure, the subscription revenue
billed in each calendar month excluding shipping fees. Churn rate is the share of subscriptions active at the
start of a month that were cancelled during it.

## Orders and shipping
Each billing cycle creates a subscription order; members can also place one-off orders at any time. Shipping is
free on orders of 40 dollars or more, otherwise 4.95. Revenue means the net line amount after discounts;
cancelled orders are excluded and shipping fees are not revenue.
""",
    "goal_definitions.md": """# Health goal definitions

Members pick up to three health goals in the intake assessment and rank them; the first is the primary goal.
Goals can also be changed later in the app. The practitioner uses the goals, the assessment and the safety rules
to build the member's daily pack.

## Rest and mind
Sleep: fall asleep faster and wake less often. Stress: feel calmer under daily pressure. Focus: sharper
concentration and memory.

## Vitality and defence
Energy: steady energy through the day with less tiredness. Immunity: support the immune system in winter and
when travelling.

## Body
Digestion: less bloating and regular digestion. Heart health: healthy cholesterol, blood pressure and
circulation. Joint health: mobile, comfortable joints. Fitness: faster recovery and strength. Bone health: bone
density, especially after 50.

## Beauty and women's health
Skin and hair: stronger hair and nails and healthier skin. Prenatal: nutrient needs before, during and after
pregnancy; the prenatal range replaces any product containing retinol.
""",
}


def build_docs(root: Path) -> None:
    root.mkdir(parents=True, exist_ok=True)
    for name, body in DOCS.items():
        (root / name).write_text(body, encoding="utf-8")


def main() -> None:
    build_persona(HERE / "nutrition" / "persona_ops.db", random.Random(23))
    build_docs(HERE / "nutrition_docs")
    print("nutrition dataset ready:", HERE / "nutrition")


if __name__ == "__main__":
    main()
