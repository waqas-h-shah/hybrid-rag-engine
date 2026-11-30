---
title: Security and Compliance
source: docs/security
tags: [security, compliance, kms]
timestamp: 2026-01-20T00:00:00Z
---

# Security and Compliance

## Encryption

AetherDB encrypts data at rest with AES-256-GCM. Data-encryption keys are rotated every 90 days through the managed KMS. Clients connect over TLS 1.3 only.

## Residency

European customer data resides in the eu-central residency region. AetherDB does not replicate those datasets outside that region unless the customer records an explicit transfer.

## Audits

AetherDB maintains a SOC 2 Type II report. Audit logs are retained for 400 days and are immutable after ingestion.
