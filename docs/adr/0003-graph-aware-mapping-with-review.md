# ADR 0003: Two-stage, graph-aware mapping with confidence routing

**Decision.** Stage 1 scores candidate concepts with similarity plus graph evidence (asset entity, referenced
key, lineage pass-through). Stage 2 lets an LLM choose with calibrated confidence. High confidence is
auto-accepted; medium goes to human review; low is left unmapped.

**Why.** Names alone are ambiguous (`fst_nm` on a customer vs an employee table). The graph resolves most
ambiguity cheaply; humans handle the rest. Human decisions are never overwritten by re-runs.

**Trade-off.** Threshold choice trades steward workload against precision; set it from measured auto precision.
