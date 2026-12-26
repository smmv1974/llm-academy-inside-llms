"""Optional CW-20 student exercise; not part of the original walkthrough."""
from tempfile import TemporaryDirectory
from pathlib import Path
from cw20_memory_systems import ScopedMemoryManager

DAY = 86400
TTL = 30 * DAY


def test_scope_and_correction():
    m = ScopedMemoryManager()
    try:
        m.set_preference('alpha', 'alice', 'tone', 'concise', TTL)
        m.set_preference('beta', 'alice', 'tone', 'formal', TTL)
        m.set_preference('alpha', 'bob', 'tone', 'friendly', TTL)
        assert m.get_active_preferences('alpha', 'alice') == {'tone': 'concise'}
        assert m.get_active_preferences('beta', 'alice') == {'tone': 'formal'}
        assert m.get_active_preferences('alpha', 'bob') == {'tone': 'friendly'}
        assert m.get_active_preferences('gamma', 'alice') == {}
        m.set_preference('alpha', 'alice', 'tone', 'detailed', TTL)
        rows = m.conn.execute('''SELECT version, is_active, pref_value
            FROM durable_memory WHERE tenant_id=? AND user_id=? ORDER BY version''',
            ('alpha', 'alice')).fetchall()
        assert [tuple(r) for r in rows] == [(1, 0, 'concise'), (2, 1, 'detailed')]
        assert m.get_active_preferences('alpha', 'alice') == {'tone': 'detailed'}
        assert m.delete_user_data('alpha', 'alice') == 2
        assert m.get_active_preferences('alpha', 'alice') == {}
        assert m.get_active_preferences('beta', 'alice') == {'tone': 'formal'}
        assert m.get_active_preferences('alpha', 'bob') == {'tone': 'friendly'}
        print('PASS: Tenant/user scoping, correction and scoped deletion.')
    finally:
        m.conn.close()


def test_ttl_and_consent():
    m = ScopedMemoryManager()
    try:
        rid = m.set_preference('alpha', 'alice', 'tone', 'concise', TTL)
        start = 100000
        expiry = start + TTL
        with m.conn:
            m.conn.execute('UPDATE durable_memory SET created_at=?, expires_at=? WHERE record_id=?',
                           (start, expiry, rid))
        assert m.get_active_preferences('alpha', 'alice', expiry) == {'tone': 'concise'}
        assert m.get_active_preferences('alpha', 'alice', expiry + 1) == {}
        assert m.conn.execute('SELECT COUNT(*) FROM durable_memory').fetchone()[0] == 1
        # Direct fixture mutation; not a supported consent-revocation API.
        with m.conn:
            m.conn.execute('UPDATE durable_memory SET consent_granted=0 WHERE record_id=?', (rid,))
        assert m.get_active_preferences('alpha', 'alice', start + DAY) == {}
        print('PASS: Inclusive TTL boundary, expired-row retention and consent predicate.')
    finally:
        m.conn.close()


def test_persistence_and_simulated_cache():
    with TemporaryDirectory() as tmp:
        path = str(Path(tmp) / 'memory.sqlite')
        m = ScopedMemoryManager(path)
        try:
            m.set_preference('alpha', 'alice', 'framework', 'PyTorch', TTL)
        finally:
            m.conn.close()
        m = ScopedMemoryManager(path)
        try:
            assert m.get_active_preferences('alpha', 'alice') == {'framework': 'PyTorch'}
            # Stand-in dictionary, not a real inference-engine KV cache.
            simulated_runtime_cache = {'request_1': ['fictional runtime state']}
            simulated_runtime_cache.clear()
            assert simulated_runtime_cache == {}
            assert m.get_active_preferences('alpha', 'alice') == {'framework': 'PyTorch'}
            m.set_preference('alpha', 'alice', 'framework', 'JAX', TTL)
            prefs = m.get_active_preferences('alpha', 'alice')
            assert prefs == {'framework': 'JAX'}
            assert 'PyTorch' not in prefs.values()
            print('PASS: File-backed reopen, simulated cache independence and framework correction.')
        finally:
            m.conn.close()


if __name__ == '__main__':
    test_scope_and_correction()
    test_ttl_and_consent()
    test_persistence_and_simulated_cache()
