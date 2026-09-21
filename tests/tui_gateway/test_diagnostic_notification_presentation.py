"""Diagnostic wake execution and structured controls survive a presentation veto."""
import threading
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from agent.notification_presentation import notification_turn
from tui_gateway import server



def test_tui_notification_submit_stamps_trusted_machine_author(monkeypatch):
    import contextlib

    submitted = []
    monkeypatch.setattr(server, "_session_profile_runtime_scope", lambda _session: contextlib.nullcontext())
    monkeypatch.setattr(server, "_emit", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(
        "gateway.warning_notifications.render_notification",
        lambda emit, **_kwargs: emit(),
    )
    monkeypatch.setattr(
        server,
        "_run_prompt_submit",
        lambda *args, **kwargs: submitted.append((args, kwargs)),
    )

    server._notif_submit("rid", "sid", {}, "arbitrary machine text", "notification failed")

    assert submitted[0][1]["turn_author"] == {
        "id": "machine:tui-notification",
        "name": "tui-notification",
        "is_bot": False,
        "is_machine": True,
    }


def test_tui_heartbeat_and_loop_wakeups_stamp_machine_sources(monkeypatch):
    submitted = []
    monkeypatch.setattr(server, "_notif_claim_turn", lambda _session: True)
    monkeypatch.setattr(server, "_notif_release_turn", lambda _session: None)
    monkeypatch.setattr(server, "_notif_gateway_owns_heartbeat", lambda _session, _key: False)
    monkeypatch.setattr(server, "_loop_route_is_gateway_chat", lambda _state: False)
    monkeypatch.setattr(server, "_emit", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(
        server,
        "_run_prompt_submit",
        lambda *args, **kwargs: submitted.append((args, kwargs)) or True,
    )

    heartbeat_state = SimpleNamespace(is_due=lambda: True, fire_count=1)

    class HeartbeatManager:
        def __init__(self, session_id):
            self.state = heartbeat_state

        def is_active(self):
            return True

        def due_prompt(self):
            return "heartbeat prompt"

    loop_state = SimpleNamespace(ticks_fired=1, route={})

    class LoopManager:
        def __init__(self, session_id):
            self.state = loop_state

        def is_due(self):
            return True

        def fire_tick(self):
            return "loop prompt"

    monkeypatch.setattr("hermes_cli.heartbeat.HeartbeatManager", HeartbeatManager)
    monkeypatch.setattr("hermes_cli.loops.LoopManager", LoopManager)
    monkeypatch.setattr("hermes_cli.loops.goal_blocks_loop_tick", lambda _key: False)

    session = {"session_key": "session", "history_lock": threading.RLock()}
    server._maybe_fire_tui_heartbeat_tick("sid", session)
    server._maybe_fire_tui_loop_tick("sid", session)

    assert [call[1]["turn_author"]["id"] for call in submitted] == [
        "machine:heartbeat",
        "machine:loop",
    ]
    assert all(call[1]["turn_author"]["is_machine"] for call in submitted)

@pytest.mark.parametrize("muted", [False, True])
def test_real_tui_emitter_keeps_control_frames_and_restores_callbacks(monkeypatch, muted):
    frames = []
    monkeypatch.setattr(server, "write_json", lambda frame: frames.append(frame) or True)
    callback = Mock()
    agent = SimpleNamespace(status_callback=callback, clarify_callback=callback)
    with notification_turn(agent, muted=muted, session_id="session"):
        server._emit("message.delta", "session", {"text": "diagnostic echoed by model"})
        server._emit("message.complete", "session", {"text": "diagnostic echoed by model"})
        agent.clarify_callback("question", ["choice"])
        server._emit("notification.clear", "session", {"key": "cleared"})
    assert [frame["params"]["type"] for frame in frames] == (
        ["notification.clear"] if muted else ["message.delta", "message.complete", "notification.clear"])
    assert agent.status_callback is callback
    callback.assert_called_once_with("question", ["choice"])
    server._emit("message.delta", "session", {"text": "next human result"})
    assert frames[-1]["params"]["payload"]["text"] == "next human result"


@pytest.mark.parametrize("suppress", [False, True])
def test_tui_kanban_splits_diagnostics_from_results_before_wake(tmp_path, monkeypatch, suppress):
    from gateway.warning_notifications import DiagnosticText
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    (tmp_path / "config.yaml").write_text(f"display: {{suppress_warning_notifications: {str(not suppress).lower()}}}")
    owner = tmp_path / "owner"
    owner.mkdir()
    (owner / "config.yaml").write_text(f"display: {{suppress_warning_notifications: {str(suppress).lower()}}}")
    monkeypatch.setattr(server, "_collect_kanban_notifications", lambda session: [])
    emitted, submitted = [], []
    monkeypatch.setattr(server, "_emit", lambda *args: emitted.append(args))
    monkeypatch.setattr(server, "_notif_submit", lambda *args, **kwargs: submitted.append((args, kwargs)))
    session = {"profile_home": str(owner), "history_lock": threading.RLock(), "_kanban_pending": [DiagnosticText("worker crash"), "requested result"]}
    server._notif_poll_kanban("session", session)
    if not suppress:
        assert submitted[0][0][3] == "worker crash\nrequested result"
        assert submitted[0][1] == {}
        assert session["_kanban_pending"] == []
        return
    assert submitted[0][0][3] == "worker crash"
    assert submitted[0][1]["display_metadata"]["notification_category"] == "diagnostic"
    assert session["_kanban_pending"] == ["requested result"]
    session["running"] = False
    server._notif_poll_kanban("session", session)
    assert submitted[1][0][3] == "requested result"
    assert submitted[1][1] == {}
