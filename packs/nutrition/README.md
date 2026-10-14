# nutrition pack

Personalised nutrition and supplements (a Persona-style business): members, intake assessments and health goals,
subscription plans, supplement products with per-serving ingredient doses, orders, shipments, reviews and
practitioners. The pack is data only:

| File | What it holds |
|---|---|
| `ontology.yaml` | 16 entities, 116 attributes, 18 relations. `NutrientReference` is special: its attributes are the nutrients, botanicals and medication classes the safety rules talk about (concepts, not columns). |
| `glossary.csv` | 22 business terms (active member, churn, MRR, dose, upper limit, serving, reorder rate, ...). |
| `metrics.yaml` | 8 metrics as formulas over concepts: MRR, active members, churn rate, average order value, units shipped, reorder rate, average review score, revenue. |
| `rules.yaml` | 14 safety rules: 8 NIH tolerable upper intake levels (vitamin A, D, B6, iron, zinc, magnesium, calcium, selenium), 4 interactions (St John's wort + SSRIs, vitamin K + blood thinners, calcium + iron, zinc + copper), 2 contraindications (vitamin A in pregnancy, iron without diagnosed deficiency). Each cites its NIH ODS or NCCIH fact sheet. |
| `pack.yaml` | abbreviations for this industry's column names (`mbr`, `sub`, `ingr`, `dse`, `dv`, `ul`, `assmt`, ...) and the public sources the reference values come from (NIH ODS, USDA FoodData Central, EFSA DRVs). |
| `evals/` | held-out gold sets: 154 mapping labels and 18 questions with reference SQL over the sample database. |

## Sample dataset

```bash
python datasets/generate_nutrition.py      # writes datasets/nutrition/persona_ops.db and datasets/nutrition_docs/*.md
```

`persona_ops.db` is a SQLite OLTP system with 14 tables under semi-cryptic legacy names that only this pack's
abbreviation table can expand (`mbr`, `sub_hdr`, `pln`, `sku_mstr`, `ingr`, `sku_ingr`, `hlth_goal`, `mbr_goal`,
`assmt`, `ord_hdr`, `ord_ln`, `shp`, `rvw`, `pract`), declared primary and foreign keys, and three views
(`dw_active_subs`, `rpt_mrr_monthly`, `dw_sku_dose`) for lineage. Volumes: 2,000 members, 1,028 subscriptions,
150 SKUs, 40 ingredients with real NIH daily values and upper limits, 488 formulation lines (19 exceed an upper
limit per serving, on purpose), 7,990 orders, 7,489 shipments, 2,861 reviews. The three Markdown documents are the
dosing policy, the subscription terms and the goal definitions. Generation is seeded and takes under a second.

To use it in a workspace: install the pack, add the database as a `sql` source named `persona` and the documents
folder as a `documents` source, then `kp run`. `tests/test_nutrition_pack.py` does exactly that in a temporary
directory and is the reference for the numbers below.

## Measured offline baseline

Measured once, offline (hashing embedder, deterministic mapping fallback), the first time the pack met its data.
Nothing in the core heuristics or in this pack was tuned against these gold sets afterwards; the test thresholds
sit a small margin under the measured values so the numbers act as a regression baseline for this domain.

| Measure | Measured | Test threshold |
|---|---|---|
| Mapping: precision of auto-accepted mappings | 0.991 at 75.3% coverage (154 labels); 24.7% go to review | >= 0.97, coverage >= 0.72 |
| Mapping: accuracy of the candidate proposed to reviewers | 0.842 | not gated |
| Mapping: top-1 accuracy including review suggestions | 0.955 | >= 0.93 |
| TextToSQL retrieval: share of needed tables in the context | 0.972 over 18 questions; 94.4% of questions get every table | recall >= 0.94, full context >= 0.90 |
| TextToSQL retrieval: extra tables per question | 3.6 | not gated |
| Join keys inferred on the three views (no declared keys) | 4 found, 3 correct | not gated |

Every one of the 7 mapping errors has the same cause: the bridge table `sku_ingr` (composite primary key
`sku_id, ingr_id`) was proposed as `Ingredient` instead of `ProductIngredient`, so its dose columns followed
(`dse_amt` to `Ingredient.upper_limit`, `dse_unt` to `Ingredient.unit`, `dv_pct` to `Ingredient.daily_value`),
and the `dw_sku_dose` view inherited the same answers through lineage. Six of the seven stopped in the review
queue; one (`dw_sku_dose.dse_unt`) was auto-accepted, which is the only auto-precision miss. The other bridge
table, `mbr_goal`, was proposed correctly but with low confidence (0.67) for the same reason.

## Findings for the core (reported, not changed)

- **Composite primary keys reward the wrong entity.** In asset mapping, each column of a composite key that
  resolves to another entity's key attribute adds the key boost to *that* entity, so a bridge table with no
  identifier of its own (`ProductIngredient`, `MemberGoal`, `Inventory` in commerce) competes against the two
  entities it links. A column that is both a primary-key part and a declared foreign key is evidence for a bridge
  entity, not for the referenced one.
- **Field mapping should distrust the asset's proposal when the asset itself is in review.** `sku_ingr` was only
  proposed (confidence 0.63), yet its fields received the proposed entity's attribute boost at weight 0.63 and
  three dose columns were pulled towards `Ingredient`; the pure name evidence (`dose amount`, `dose unit`,
  `daily value percent`) pointed at the right concepts.
- **Relationship inference on views treats any primary-key part as a join target.** `dw_active_subs.mbr_id` was
  linked to `mbr_goal.mbr_id` (part of a composite key) instead of `mbr.mbr_id`; the view column's lineage leads
  to `sub_hdr.mbr_id`, which has a declared foreign key to `mbr`, and following it would have been exact.
- **Join-aware context selection over-collects in a hub schema.** Nearly every table joins to `mbr` within two
  hops, so weakly relevant but joinable tables pass the `0.2 x top` bar and the context averages 3.67 extra
  tables (1.4 on commerce). Conversely, when one table dominates (`rvw` for "average review score by dosage
  form"), a table whose only evidence is a glossary hit (`sku_mstr` via `Product.form`) falls under the
  `0.12 x top` cutoff and is dropped although it is one declared join away.
- **Metric and rule concepts share the concept search space.** They are indexed like entity concepts but have no
  `MAPPED_TO` edges, so a hit on them cannot expand into tables; a question that matches a metric name well
  spends top-k slots on it. Resolving metric references (`{Subscription.monthly_price}`) to mapped columns would
  turn that into a strength.
