"""The start holds READY for the adapters to settle only when it is about to message a chat, and only for what is
left of the second that began when the last one connected."""
import asyncio
import threading
from types import SimpleNamespace

import pytest

from gateway import run_restored_delivery, run_startup
from gateway.run_startup import GatewayStartupMixin


@pytest.mark.parametrize(("owed", "waits"), [
    ("nothing", []), ("reply", [0.75]), ("restart answer", [0.75]), ("planned restart", [0.75]),
    ("resume", [0.75]), ("queued message", [0.75]), ("database warning", [0.75]), ("no platform connected", []),
])
def test_only_a_start_that_owes_a_message_waits_for_the_adapters(monkeypatch, owed, waits):
    slept, claims, clock = [], [], [100.0]
    real_sleep = asyncio.sleep

    async def sleep(seconds, *args):
        if seconds >= 0.5:
            assert not claims, "a start stopped during the pause must not have spent a delivery attempt"
            slept.append(seconds)
        await real_sleep(0, *args)
    monkeypatch.setattr(run_startup.asyncio, "sleep", sleep)
    for module in (run_startup, run_restored_delivery):
        monkeypatch.setattr(module, "time", SimpleNamespace(monotonic=lambda: clock[0]))
    monkeypatch.setattr("gateway.run._restart_notification_pending", lambda: owed == "restart answer")
    monkeypatch.setattr("gateway.run._planned_restart_notification_pending", lambda: owed == "planned restart")
    monkeypatch.setattr("gateway.shutdown_flush.recover_gateway_pending", lambda runner: None)
    monkeypatch.setattr("hermes_cli.mem_trim.freeze_boot_heap", lambda **_: None)
    monkeypatch.setattr("gateway.cron_store_notices.install_cron_store_notices", lambda *_: None)

    async def nothing(*_args, **_kwargs):
        return None
    monkeypatch.setattr("gateway.run_runtime.recover_gateway_native_sessions", nothing)

    monkeypatch.setattr("gateway.delivery_ledger.ledger_enabled", lambda: True)
    monkeypatch.setattr("gateway.delivery_ledger.pending_resume_sessions", lambda: {"k"} if owed == "reply" else set())

    async def services(*_args):
        clock[0] += 0.25

    async def claim():
        claims.append(1)
        return [{"obligation_id": 1}] if owed == "reply" else []
    entry = SimpleNamespace(resume_pending=owed == "resume", suspended=False)

    class Runner(GatewayStartupMixin):
        session_store = SimpleNamespace(_ensure_loaded=lambda: None, _lock=threading.Lock(), _entries={"k": entry})
        _startup_restore_queue = ["m"] if owed == "queued message" else []
        _session_db_init_error = "locked" if owed == "database warning" else None
        _start_post_connect_services = staticmethod(services)
        _send_restart_notification = _finish_startup_restore = nothing
        _replay_pending_planned_restart_notification = _redeliver_claimed_obligations = nothing
        _send_session_db_warning_notifications = nothing

        def _claim_pending_obligations(self):
            return claim()

        def _schedule_resume_pending_sessions(self):
            return 0

    asyncio.run(Runner()._start_finish_wiring(0 if owed == "no platform connected" else 1))
    assert slept == waits and claims
