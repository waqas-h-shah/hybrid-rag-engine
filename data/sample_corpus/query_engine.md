---
title: Query Engine
source: docs/query-engine
tags: [query, sql, vector]
timestamp: 2026-02-12T00:00:00Z
---

# Query Engine

## Consistency

Multi-region writes in AetherDB use serializable snapshot isolation. Each transaction receives a snapshot timestamp from the coordinator, and commits are rejected when a write-write conflict is detected.

## Optimizer

The cost-based optimizer chooses join order from collected statistics. Table statistics are refreshed every ten minutes. Predicates are pushed below aggregations when the predicate references only grouping inputs.

## Indexes

Row-organized tables use an LSM primary index. Vector columns use an HNSW index with a default ef_search of 128. The HNSW index is the access path for nearest-neighbor search.
