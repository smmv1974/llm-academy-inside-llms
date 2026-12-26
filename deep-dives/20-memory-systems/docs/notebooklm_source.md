# LLM ACADEMY — CW-20: Inside the Code: Engineering LLM Memory Systems in Python

Developer Companion 20 | SQLite, TTL, versioning and deletion

## Source and teaching scope
Adapted from Section 11 of `topic_20_llm_deep_dive_20_memory_systems.md`. The code below is the original implementation without edits. The teaching format is based on the supplied CW-13 video (approximately 4:54, 1280×720): light whiteboard annotations and dark editor views, progressive code scrolling and visible output. This companion targets 5–7 minutes, with at least 80% actual code visibility. It is a coding lab, not a duplicate of Deep Dive 20.

## Learning objectives
Understand SQLite initialization, scoped preference records, parameterized SQL, inclusive TTL filtering, active versions, the consent predicate, logical deletion and the three original assertions groups. Explain how application preference retrieval could supply an external context builder without changing checkpoint weights.

## Run locally
Python 3, standard library only. Run `python cw20_memory_systems.py` (do not use `-O`, which disables assertions). No package installation, GPU, model API, NumPy or PyTorch needed.

## Authoritative code (original, unchanged)
```python
"""
LLM ACADEMY - Inside LLMs: Deep Dive 20
The Six Kinds of LLM Memory: Scoped Memory Manager with TTL & Versioning in Python
"""
import sqlite3
import time
from typing import List, Dict, Optional, Any

class ScopedMemoryManager:
    """Manages Tier 6 durable user preferences and Tier 5 session records with strict scoping."""
    def __init__(self, db_path: str = ":memory:"):
        self.conn = sqlite3.connect(db_path)
        self.conn.row_factory = sqlite3.Row
        self._init_db()

    def _init_db(self):
        with self.conn:
            self.conn.execute("""
                CREATE TABLE IF NOT EXISTS durable_memory (
                    record_id INTEGER PRIMARY KEY AUTOINCREMENT,
                    tenant_id TEXT NOT NULL,
                    user_id TEXT NOT NULL,
                    pref_key TEXT NOT NULL,
                    pref_value TEXT NOT NULL,
                    version INTEGER NOT NULL DEFAULT 1,
                    is_active BOOLEAN NOT NULL DEFAULT 1,
                    created_at REAL NOT NULL,
                    expires_at REAL NOT NULL,
                    consent_granted BOOLEAN NOT NULL DEFAULT 1
                )
            """)

    def set_preference(self, tenant_id: str, user_id: str, key: str, value: str, ttl_seconds: float) -> int:
        now = time.time()
        expires_at = now + ttl_seconds
        with self.conn:
            cursor = self.conn.execute("""
                SELECT record_id, version FROM durable_memory 
                WHERE tenant_id = ? AND user_id = ? AND pref_key = ? AND is_active = 1
            """, (tenant_id, user_id, key))
            existing = cursor.fetchone()

            version = 1
            if existing:
                version = existing["version"] + 1
                self.conn.execute("""
                    UPDATE durable_memory SET is_active = 0 
                    WHERE record_id = ?
                """, (existing["record_id"],))

            cur = self.conn.execute("""
                INSERT INTO durable_memory 
                (tenant_id, user_id, pref_key, pref_value, version, is_active, created_at, expires_at, consent_granted)
                VALUES (?, ?, ?, ?, ?, 1, ?, ?, 1)
            """, (tenant_id, user_id, key, value, version, now, expires_at))
            return cur.lastrowid

    def get_active_preferences(self, tenant_id: str, user_id: str, current_time: Optional[float] = None) -> Dict[str, str]:
        now = current_time if current_time is not None else time.time()
        with self.conn:
            cursor = self.conn.execute("""
                SELECT pref_key, pref_value, version, expires_at 
                FROM durable_memory 
                WHERE tenant_id = ? AND user_id = ? AND is_active = 1 
                  AND consent_granted = 1 AND expires_at >= ?
            """, (tenant_id, user_id, now))
            rows = cursor.fetchall()
            return {row["pref_key"]: row["pref_value"] for row in rows}

    def delete_user_data(self, tenant_id: str, user_id: str) -> int:
        """Executes hard deletion compliant with privacy regulations."""
        with self.conn:
            cur = self.conn.execute("""
                DELETE FROM durable_memory 
                WHERE tenant_id = ? AND user_id = ?
            """, (tenant_id, user_id))
            return cur.rowcount

if __name__ == '__main__':
    manager = ScopedMemoryManager(":memory:")
    tenant = "corp_alpha"
    user_alice = "alice_42"

    day_in_seconds = 86400.0
    t_zero = 100000.0
    ttl_30_days = 30 * day_in_seconds

    rec_id = manager.set_preference(tenant, user_alice, "tone", "concise", ttl_seconds=ttl_30_days)
    with manager.conn:
        manager.conn.execute("UPDATE durable_memory SET created_at = ?, expires_at = ? WHERE record_id = ?",
                             (t_zero, t_zero + ttl_30_days, rec_id))

    t_day_15 = t_zero + (15 * day_in_seconds)
    prefs_day_15 = manager.get_active_preferences(tenant, user_alice, current_time=t_day_15)
    assert prefs_day_15.get("tone") == "concise"

    t_day_31 = t_zero + (31 * day_in_seconds)
    prefs_day_31 = manager.get_active_preferences(tenant, user_alice, current_time=t_day_31)
    assert "tone" not in prefs_day_31
    print("TTL Validation Passed: Record active at Day 15, excluded at Day 31.")

    manager.set_preference(tenant, user_alice, "tone", "detailed", ttl_seconds=ttl_30_days)
    prefs_updated = manager.get_active_preferences(tenant, user_alice)
    assert prefs_updated.get("tone") == "detailed"
    print("Versioning Invariant Passed: Version 1 superseded; Version 2 active.")

    deleted_rows = manager.delete_user_data(tenant, user_alice)
    assert deleted_rows == 2
    assert len(manager.get_active_preferences(tenant, user_alice)) == 0
    print("GDPR Deletion Passed: User records purged completely.")
```

## Verified original terminal output
The extracted file ran successfully; these are the actual printed lines, not fabricated results.
```text
TTL Validation Passed: Record active at Day 15, excluded at Day 31.
Versioning Invariant Passed: Version 1 superseded; Version 2 active.
GDPR Deletion Passed: User records purged completely.
```

## Exact intermediate trace (derived, not extra printed lines)
| Stage | Stored state | Retrieval |
|---|---|---|
| Initialize | Empty | `{}` |
| Save and apply fixture | Row 1, concise, v1, active=1, created=100000, expiry=2692000 | `{"tone": "concise"}` at Day 15 |
| Day 30 | Same row | Eligible at expiry (not an original separate test) |
| Day 31 | Same row; expired for query, active flag unchanged | `{}` |
| Correct | Row 1 inactive, row 2 detailed v2 active | `{"tone": "detailed"}` |
| Delete | Both matching rows removed | `{}`; deleted_rows=2 |

30 days = 2,592,000 seconds. Day 15 = 1,396,000; Day 30 = 2,692,000; Day 31 = 2,778,400, using artificial t_zero=100,000. The corrected row uses wall-clock time, not simulated Day 31.

## Architecture in context
Six memory tiers in the source: learned checkpoint weights, prompt context, attention KV cache, recurrent runtime state, session history database, durable external knowledge/preferences. This script demonstrates the preference-store tier and a retrieval dictionary that could feed prompt context. It does not implement the other five tiers. Conventional full-attention KV bytes = 2 × B × T × L × H_kv × D × bytes per element; with other dimensions fixed this scales with T. External record storage depends on record sizes/counts and retention policy. Some engines retain reusable prefix caches after a request. Ordinary inference does not update model weights.

## Accuracy overrides for the original specification
The original docstrings and final print message are preserved for source fidelity, but their claims are not all established by the implementation. The in-memory database does not survive a process restart. Thread safety, full consent management, session history, cryptographic deletion, production authorization, actual cache clearing, semantic retrieval and prompt assembly are not implemented. Tenant/user filtering is implemented but not independently exercised by the original three validations. The source's GDPR print label is not a compliance guarantee; SQLite row deletion is not proof of erasure from backups or other stores. Inactive and expired rows may remain stored. `List` and `Any` are unused imports. A separate optional extended validation file is provided for students; do not narrate its results as original walkthrough results.

# CW-20 — Production storyboard

Target 6:10, flexible 5–7 minutes. 16:9. At least 80% of total runtime displays code; target 85–90%. Timing is editorial guidance, not an observed video runtime. Follow CW-13's light whiteboard and dark code editor approach. Each right-hand visual must correspond to the active code on the left.

| Time | Left: original code | Right: synchronized visual | Narration focus |
|---|---|---|---|
| 0:00–0:25 | Imports | Three arrows to database, clock, typing | Standard library only |
| 0:25–0:50 | Constructor | SQLite connection, row factory, table | Connection-local in-memory database |
| 0:50–1:25 | CREATE TABLE | Columns appear in groups | Owner, value, lifecycle, consent |
| 1:25–2:10 | set_preference | Inputs, 30-day calculation, insert and correction preview | Versioning and parameterized queries |
| 2:10–2:55 | get_active_preferences | Predicate pipeline → dict | Match owner, active, consent, expiry |
| 2:55–3:20 | delete_user_data | Matching rows vanish (preview) | Expiry vs correction vs deletion |
| 3:20–4:25 | Main, timestamps and TTL assertions | Timeline and database inspector | Day 15 valid; Day 31 excluded |
| 4:25–5:10 | Correction call and assertion | V1 inactive; V2 active | New wall-clock timestamps |
| 5:10–5:50 | Delete call and assertions | Rowcount=2, empty dict, actual terminal | Logical deletion only |
| 5:50–6:10 | Final code + terminal | Tier 6 → potential Tier 2 | Separate memory lifecycles |

## Database inspector continuity
- Start empty, after previews reset to empty when __main__ starts.
- First insert: row 1, tone=concise, v1, is_active=1.
- Fixture: created_at=100000, expires_at=2692000.
- Day 15: now=1396000, return concise.
- Day 30: now=2692000, eligible (illustrative boundary).
- Day 31: now=2778400, return {}; row 1 remains, is_active=1.
- Correction: row 1 inactive; row 2 detailed, v2, active; new real-time expiry.
- Delete: both rows removed; rowcount=2, return {}.

Use the actual output in CW20_Expected_Output.txt. Any intermediate inspector value is a trace, not a printed line. The original third message overstates the deletion guarantee; clarify it in narration.
