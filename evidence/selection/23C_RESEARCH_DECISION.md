# Cell 23C — Replay Design Freeze

Created: 2026-12-09T20:25:39.311857+00:00

## Frozen source

- Frozen background pool SHA-256: `436d9919cde0d7dd73b3f059f05c79f8445b8cfbccc4aa93d8f2875c5fc80bbe`
- Eligible training backgrounds: 5166
- Removed backgrounds: 1292
- Mining model: E1
- Mining model SHA-256: `ec7cb3ee60c0d44b019dde8eadb7174d54a98c6742d43f458e5e3e0b022999df`

## E3

- Global hardness: max(smoke confidence, fire confidence).
- Selection budget: 1292.
- Tie-break: descending hardness, ascending image SHA-256.

## E4

- Class eligibility threshold: 0.05.
- Smoke quota: 646.
- Fire quota: 646.
- Smoke candidates at confidence >= 0.05: 486.
- Fire candidates at confidence >= 0.05: 74.
- Dual-class candidates: 22.
- Fallback counts: `{"primary_class_rank": 538, "fallback_other_class_rank": 0, "fallback_global_hardness": 754, "fallback_seeded_random": 0}`.

## Human audit limitation

Status: **WAIVED_BY_USER_NOT_PERFORMED**

Reviewer A: 0/246 completed.
Reviewer B: 0/246 completed.

No human-verified exclusions were applied. The absence of an
exclusion list must not be interpreted as confirmation that the
candidate pool is free of label noise.

## Safeguards

- Training performed: NO.
- New inference performed: NO.
- Test images accessed: NO.
- Historical artifacts modified: NO.

The E3/E4 selections are frozen under the documented rules.
