# CW-20 — LLM Memory Systems

## Learning objectives
Build scoped SQLite preference storage; test 30-day TTL, preference corrections, versioning, deletion and optional persistence and consent audits.

## Worked example
A preference is visible at day 15 and excluded at day 31 in the supplied demonstration.

Review the supplied expected output beside the executable source. Numeric rounding may differ across PyTorch versions.

## Source-order walkthrough
- `ScopedMemoryManager`: Manages Tier 6 durable user preferences and Tier 5 session records with strict scoping.

## Hands-on exercise
Implement `ScopedMemoryManager.get_active_preferences`: Query matching tenant and user, active and consented records, inclusive expiration boundary, then return a key-value dictionary.

Run the student checks. Predict the focused invariant before executing. Compare against the original reference only after attempting the exercise.

## Production boundary
Application-level memory toy; not production consent management, thread safety or proof of regulatory compliance.
