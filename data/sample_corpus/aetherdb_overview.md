---
title: AetherDB Overview
source: docs/overview
tags: [overview, product, sla]
timestamp: 2026-02-01T00:00:00Z
---

# AetherDB Overview

AetherDB is a distributed analytical database for mixed SQL and vector workloads. A cluster has a coordinator plane, a storage plane, and a query router. The query router sends SQL to the columnar engine and nearest-neighbor lookups to the vector engine.

## Service objectives

The published availability target for AetherDB production clusters is 99.95% measured monthly, excluding customer-scheduled maintenance. Support response for severity-1 incidents is fifteen minutes.

## Workloads

AetherDB serves interactive dashboards, feature retrieval for models, and batch exports. Dashboards are expected to stay under the interactive latency budget defined in the capacity guide.
