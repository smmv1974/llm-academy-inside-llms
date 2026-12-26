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
