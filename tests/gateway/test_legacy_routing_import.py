"""Routes a cold load imports from the legacy sessions.json reach state.db in that same load."""

import json

import pytest

from gateway.config import GatewayConfig, Platform
from gateway.session import SessionSource, SessionStore


# The lock-held variant runs here without the lock: only this thread sees the store, and storage I/O under it is refused.
@pytest.mark.parametrize("load", (SessionStore._ensure_loaded, SessionStore._ensure_loaded_locked))
@pytest.mark.parametrize("known_routes", (0, 1), ids=("empty-table", "partial-table"))
def test_imported_routes_are_saved_by_the_load_that_imports_them(tmp_path, load, known_routes):
    """A turn saves only its own route, so an import left for the next full save was repeated at every start,
    and the routes were lost with the mirror. A route held for an unregistered platform counts too."""
    from persistence_assembly import open_persistence, profile_scope
    with open_persistence(profile_scope()) as db:
        seeded = SessionStore(tmp_path / "sessions", GatewayConfig())
        routes = {}
        for chat in ("t1", "t2", "t3"):
            entry = seeded.get_or_create_session(SessionSource(platform=Platform.TELEGRAM, chat_id=chat))
            routes[entry.session_key] = entry.to_dict()
        held_key = "agent:main:yuanbao:dm:U1"
        routes[held_key] = {**entry.to_dict(), "session_key": held_key, "platform": "yuanbao", "session_id": "sid-yb",
                            "origin": {"platform": "yuanbao", "chat_id": "U1", "chat_type": "dm"}}
        scope, mirror = seeded._routing_scope(), seeded.sessions_dir / "sessions.json"
        mirror.write_text(json.dumps(routes), encoding="utf-8")
        in_db = {key: json.dumps(routes[key]) for key in list(routes)[:known_routes]}
        db.routing.replace_routing_entries(in_db, routing_scope=scope)

        load(SessionStore(seeded.sessions_dir, GatewayConfig()))

        rows = db.routing.load_routing_entries(routing_scope=scope)
        assert {key: json.loads(row)["session_id"] for key, row in rows.items()} == {
            key: route["session_id"] for key, route in routes.items()}
        mirror.unlink()
        restarted = SessionStore(seeded.sessions_dir, GatewayConfig())
        assert {e.session_key for e in restarted.list_sessions()} == set(routes) - {held_key}
