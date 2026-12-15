"""Tests for process wait timeout-result clarity (not-an-error semantics)."""

import threading

import pytest

from terminal_backends.process_registry import ProcessRegistry, ProcessSession
from tools import context

@pytest.fixture
def registry(tmp_path, monkeypatch):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path / ".hermes"))
    return ProcessRegistry()

def _spawn_sleeper(registry, notify=False):
    session = registry.spawn_local("sleep 30", cwd="/tmp", task_id="t-waitclar")
    session.notify_on_complete = notify
    return session.id

class TestWaitTimeoutClarity:
    def test_wait_timeout_marks_process_running(self, registry):
        sid = _spawn_sleeper(registry)
        try:
            r = registry.wait(sid, timeout=1)
            assert r["status"] == "timeout"
            assert r["process_running"] is True
        finally:
            registry.kill_process(sid)

    def test_clamped_wait_keeps_clamp_note_and_running_semantics(self, registry, monkeypatch):
        monkeypatch.setenv("TERMINAL_TIMEOUT", "1")
        sid = _spawn_sleeper(registry)
        try:
            r = registry.wait(sid, timeout=600)
            assert r["status"] == "timeout"
            assert r["process_running"] is True
        finally:
            registry.kill_process(sid)

    def test_exited_process_unaffected(self, registry):
        session = registry.spawn_local("true", cwd="/tmp", task_id="t-waitclar")
        r = registry.wait(session.id, timeout=10)
        assert r["status"] == "exited"
        assert "process_running" not in r

class TestWaitYieldRelease:
    """A mid-turn steer/redirect (request_yield on the tool-worker tid) releases a
    process wait instead of parking the user's message behind it (kimi-code#3697 class)."""

    @pytest.mark.parametrize("signal", ["yield", "interrupt"])
    def test_signal_between_check_and_sleep_releases_only_this_wait(self, registry, monkeypatch, signal):
        session = ProcessSession(id="proc_wait", command="build")
        registry._running[session.id] = session
        consume = context.consume_yield
        tid = threading.get_ident()
        sent = False

        def signal_after_check(thread_id):
            nonlocal sent
            if sent:
                return consume(thread_id)
            sent = True
            if signal == "yield":
                context.request_yield(tid)
            else:
                context.set_interrupt(True, tid)
            return False

        monkeypatch.setattr(context, "consume_yield", signal_after_check)
        try:
            result = registry.wait(session.id, timeout=1)
            assert result["status"] == "interrupted"
            assert not session._completion_event.is_set()
            assert not consume(tid)
        finally:
            context.set_interrupt(False, tid)

    @pytest.mark.parametrize("signal", ["yield", "interrupt"])
    def test_deadline_worker_honours_signal_to_owner(self, registry, monkeypatch, signal):
        session = ProcessSession(id="proc_owner", command="build")
        registry._running[session.id] = session
        owner = threading.get_ident()
        waiting = threading.Event()
        wait = session._completion_event.wait_for_tool
        result = {}

        def announce_wait(timeout):
            waiting.set()
            wait(timeout)

        def worker():
            context.acting_for_tid.set(owner)
            result.update(registry.wait(session.id, timeout=1))

        monkeypatch.setattr(session._completion_event, "wait_for_tool", announce_wait)
        thread = threading.Thread(target=worker)
        thread.start()
        try:
            assert waiting.wait(5)
            if signal == "yield":
                context.request_yield(owner)
            else:
                context.set_interrupt(True, owner)
            thread.join(5)
            assert result["status"] == "interrupted"
            assert not context.consume_yield(owner)
            assert not session._completion_event.is_set()
            assert registry.poll(session.id)["status"] == "running"
        finally:
            context.set_interrupt(False, owner)
            thread.join(5)

    def test_yield_releases_wait_and_keeps_process_running(self, registry):
        import time

        from tools.context import request_yield

        sid = _spawn_sleeper(registry)
        try:
            result = {}

            def waiter():
                result["r"] = registry.wait(sid, timeout=15)

            t = threading.Thread(target=waiter)
            t.start()
            time.sleep(0.3)
            request_yield(t.ident)
            t.join(5)
            assert not t.is_alive(), "wait did not release within 5s of the yield request"
            r = result["r"]
            assert r["status"] == "interrupted"
            assert r["process_running"] is True
            # The process was not killed and the yield bit was consumed.
            assert registry.poll(sid)["status"] == "running"
            from tools.context import consume_yield
            assert not consume_yield(t.ident)
        finally:
            registry.kill_process(sid)
