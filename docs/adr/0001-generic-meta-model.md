# ADR 0001: A generic meta-model; industries are data

**Decision.** The graph schema has only generic types (Source, Asset, Field, Concept, Term) and generic edges.
Industry concepts are loaded from domain packs at runtime as Concept vertices.

**Why.** Adding an industry must not require code or schema changes. One meta-model also lets tables, files,
and documents share the same search, mapping and review machinery.

**Trade-off.** Domain-specific validation (e.g. "an Order must have a Customer") lives in packs and evals, not the schema.
