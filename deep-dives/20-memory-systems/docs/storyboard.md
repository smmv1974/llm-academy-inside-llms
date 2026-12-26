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
