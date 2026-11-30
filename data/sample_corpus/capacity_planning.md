---
title: Capacity Planning
source: docs/capacity
tags: [capacity, planning]
timestamp: 2026-02-20T00:00:00Z
---

# Capacity Planning

## Shards

A production shard holds up to 2 TB of columnar data. Add a shard when disk use stays above 70% for three days.

## Replicas

Each shard keeps two synchronous replicas and one asynchronous replica. Replica lag alerts fire at 5 seconds. This lag alert is not the failover budget.

## Cache

The coordinator cache is sized at 8 GB by default. This coordinator cache is not the adaptive query cache described in the release notes.
