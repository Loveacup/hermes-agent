"""Non-interactive CLI entry turns stay out of human Honcho memory."""

from __future__ import annotations

import json
import os
import sys
from contextlib import nullcontext
from types import SimpleNamespace

import pytest

import cli
from agent.turn_author import TURN_AUTHOR_ENV
from hermes_cli.cli_chat_turn_mixin import CLIChatTurnMixin
from plugins.memory.honcho import HonchoMemoryProvider


class _CompletedThread:
    def is_alive(self):
        return False

    def join(self, timeout=None):
        return None


def _honcho_recorder():
    writes = {"messages": [], "conclusions": []}
    provider = HonchoMemoryProvider()

    class Session:
        def add_message(self, role, content, **_kwargs):
            if role == "user":
                writes["messages"].append(content)

    class Manager:
        def resolve_author_peer_id(self, *_args, **_kwargs):
            return None

        def get_or_create(self, *_args, **_kwargs):
            return Session()

        def save(self, _session):
            return None

        def create_conclusion(self, _session_key, content):
            writes["conclusions"].append(content)

    provider._config = SimpleNamespace(message_max_chars=25000, a2a_sessions=True)
    provider._manager = Manager()
    provider._session_key = "test-session"
    provider._session_initialized = True
    provider._writes_enabled = lambda: True
    provider._ready_or_kick_init = lambda: True

    def run_write(fn, _name, _fail_msg):
        fn()
        return _CompletedThread()

    provider._spawn_write = run_write
    return provider, writes


def _record_turn(provider, seen):
    class Agent:
        session_id = "test-session"

        def run_conversation(self, user_message, **kwargs):
            author = kwargs.get("turn_author")
            seen.append(author)
            normalized = author if isinstance(author, dict) else {}
            provider.on_turn_start(
                1,
                str(user_message),
                author_id=normalized.get("id"),
                author_name=normalized.get("name"),
                author_is_bot=normalized.get("is_bot", False),
                author_is_machine=normalized.get("is_machine", False),
            )
            provider.sync_turn(
                str(user_message), "completed response", session_id=self.session_id,
                turn_author=normalized,
            )
            provider.on_memory_write("add", "user", "a fact from this turn")
            return {"final_response": "ok", "completed": True, "messages": []}

    return Agent()


class _CLI(CLIChatTurnMixin):
    def __init__(self, agent):
        self.agent = agent
        self.session_id = "test-session"
        self.conversation_history = []
        self._last_turn_result = None
        self._active_agent_route_signature = "route"
        self._machine_prompts = {}
        self._pending_moa_config = None
        self._pending_moa_disable_after_turn = False
        self._pending_moa_restore_model = None
        self._pending_one_turn_model_restore = None
        self._approval_callback = self._sudo_password_callback = None
        self._secret_capture_callback = None
        self._vault_unlock_callback = self._vault_save_login_callback = None
        self._vault_code_callback = None
        self.provider = self.model = ""
        self.console = SimpleNamespace(print=lambda *_args, **_kwargs: None)
        self._flush_credit_notices = lambda: None
    def chat(self, message, images=None, voice_input=False):
        self.conversation_history.append({"role": "user", "content": message})
        turn = SimpleNamespace(
            voice_prefix="", mute_notification_reply=False, stream_callback=None, result=None,
        )
        self._chat_run_agent(turn, message)
        self._last_turn_result = turn.result
        return turn.result["final_response"]

    def run(self):
        return self.chat("typed human turn")

    def _claim_active_session(self, *_args, **_kwargs):
        return True

    def _ensure_runtime_credentials(self):
        return True

    def _resolve_turn_agent_config(self, _query):
        return {"signature": "route", "model": None, "runtime": None, "request_overrides": None}

    def _init_agent(self, **_kwargs):
        return True

    def _show_security_advisories(self):
        return None

    def _print_exit_summary(self, **_kwargs):
        return None


def _patch_stream_tty(monkeypatch, *, is_tty):
    class Stream:
        def __init__(self, wrapped):
            self._wrapped = wrapped

        def isatty(self):
            return is_tty

        def __getattr__(self, name):
            return getattr(self._wrapped, name)

    monkeypatch.setattr(sys, "stdin", Stream(sys.stdin))
    monkeypatch.setattr(sys, "stdout", Stream(sys.stdout))


def _patch_single_query_helpers(monkeypatch):
    from hermes_cli import plugins, quiet_single_query

    monkeypatch.setattr(cli, "_collect_query_images", lambda query, _image: (query, []))
    monkeypatch.setattr(cli, "_collect_kanban_task_images", lambda _images: [])
    monkeypatch.setattr(cli, "_route_single_query_images", lambda _cli, _q, effective, *_a: effective)
    monkeypatch.setattr(cli, "_finalize_single_query", lambda _cli: None)
    monkeypatch.setattr(plugins, "get_plugin_manager", lambda: SimpleNamespace(_cli_ref=None))
    monkeypatch.setattr(quiet_single_query, "exit_single_query", lambda code: (_ for _ in ()).throw(SystemExit(code)))
    monkeypatch.setattr(quiet_single_query, "adopt_unanswered_turn", lambda *_args: None)
    monkeypatch.setattr(quiet_single_query, "continue_quiet_notify_completions", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(quiet_single_query, "quiet_notify_linger_seconds", lambda: 0.0)
    monkeypatch.setattr(quiet_single_query, "take_turn_report_path", lambda: None)
    monkeypatch.setattr(quiet_single_query, "write_turn_report", lambda *_args, **_kwargs: None)
    monkeypatch.setattr("agent.notification_presentation.notification_turn", lambda *_args, **_kwargs: nullcontext())
    monkeypatch.setattr("tools.tts_streaming.take_speech_interrupted", lambda: False)
    monkeypatch.setattr(cli, "set_sudo_password_callback", lambda *_args: None)
    monkeypatch.setattr(cli, "set_approval_callback", lambda *_args: None)
    monkeypatch.setattr(cli, "set_secret_capture_callback", lambda *_args: None)
    monkeypatch.setattr("agent.vault_backends.unlock.set_code_prompt_callback", lambda *_args: None)
    monkeypatch.setattr("agent.vault_backends.unlock.set_save_login_prompt_callback", lambda *_args: None)
    monkeypatch.setattr("agent.vault_backends.unlock.set_unlock_prompt_callback", lambda *_args: None)


def test_noninteractive_chat_query_and_kanban_worker_skip_honcho_user_writes(monkeypatch):
    """Both the non-TTY -q/-Q path and dispatcher-owned worker carry a machine author."""
    from agent.turn_author import machine_turn_author

    _patch_single_query_helpers(monkeypatch)
    _patch_stream_tty(monkeypatch, is_tty=False)
    monkeypatch.delenv(TURN_AUTHOR_ENV, raising=False)
    monkeypatch.delenv("HERMES_KANBAN_TASK", raising=False)
    monkeypatch.delenv("HERMES_KANBAN_GOAL_MODE", raising=False)

    cases = (
        (False, None, "cli-single-query"),
        (True, None, "cli-single-query"),
        (False, "task-42", "kanban-worker"),
    )
    for quiet, task_id, source in cases:
        if task_id:
            monkeypatch.setenv("HERMES_KANBAN_TASK", task_id)
        else:
            monkeypatch.delenv("HERMES_KANBAN_TASK", raising=False)
        provider, writes = _honcho_recorder()
        seen = []
        query_cli = _CLI(_record_turn(provider, seen))
        with pytest.raises(SystemExit) as exc:
            cli._run_single_query_mode(query_cli, "automation prompt", None, quiet, False)

        assert exc.value.code == 0
        assert seen == [machine_turn_author(source)]
        assert writes == {"messages": [], "conclusions": []}


def test_tty_seeded_cli_keeps_later_human_turn_as_human(monkeypatch):
    """A -q seed that enters a TTY session must not mark subsequent typed turns as machine."""
    from agent.turn_author import machine_turn_author

    _patch_single_query_helpers(monkeypatch)
    _patch_stream_tty(monkeypatch, is_tty=True)
    monkeypatch.setenv(TURN_AUTHOR_ENV, json.dumps(machine_turn_author("stale-machine")))
    monkeypatch.delenv("HERMES_KANBAN_TASK", raising=False)
    provider, writes = _honcho_recorder()
    seen = []
    interactive_cli = _CLI(_record_turn(provider, seen))

    result = cli._run_single_query_mode(interactive_cli, "seed this session", None, False, False)

    assert result == "ok"
    assert TURN_AUTHOR_ENV not in os.environ
    assert seen == [None]
    assert writes == {
        "messages": ["typed human turn"],
        "conclusions": ["a fact from this turn"],
    }


def test_noninteractive_explicit_human_author_keeps_user_writes(monkeypatch):
    author = {"id": "human:alex", "name": "Alex", "is_bot": False}
    _patch_single_query_helpers(monkeypatch)
    _patch_stream_tty(monkeypatch, is_tty=False)
    monkeypatch.setenv(TURN_AUTHOR_ENV, json.dumps(author))
    monkeypatch.delenv("HERMES_KANBAN_TASK", raising=False)
    provider, writes = _honcho_recorder()
    seen = []
    query_cli = _CLI(_record_turn(provider, seen))

    with pytest.raises(SystemExit) as exc:
        cli._run_single_query_mode(query_cli, "human-authored automation", None, True, False)

    assert exc.value.code == 0
    assert seen == [author]
    assert writes == {
        "messages": ["human-authored automation"],
        "conclusions": ["a fact from this turn"],
    }


@pytest.mark.parametrize("ledger", [False, True])
@pytest.mark.parametrize(
    "explicit_author",
    [None, {"id": "human:alex", "name": "Alex", "is_bot": False}],
)
def test_oneshot_entry_preserves_supplied_author_or_defaults_to_machine(monkeypatch, explicit_author, ledger):
    from agent.turn_author import machine_turn_author
    from hermes_cli import oneshot, runtime_provider

    provider, writes = _honcho_recorder()
    seen = []

    class Agent(_record_turn(provider, seen).__class__):
        def __init__(self, **_kwargs):
            self.session_id = "test-session"

        def shutdown_memory_provider(self, *_args):
            return None

        def close(self):
            return None

    choice = SimpleNamespace(
        model="test-model", provider="test-provider", base_url=None, api_key="fake-key", api_mode=None,
    )
    if explicit_author is None:
        monkeypatch.delenv(TURN_AUTHOR_ENV, raising=False)
    else:
        monkeypatch.setenv(TURN_AUTHOR_ENV, json.dumps(explicit_author))
    monkeypatch.setattr(oneshot, "_resolve_model_and_provider", lambda *_args: choice)
    monkeypatch.setattr(oneshot, "_create_session_db_for_oneshot", lambda: None)
    monkeypatch.setattr(oneshot, "_load_resume_target", lambda *_args: (None, [], None))
    monkeypatch.setattr(oneshot, "_apply_stored_session_runtime", lambda value, *_args, **_kwargs: value)
    monkeypatch.setattr(oneshot, "_normalize_toolsets", lambda _value: ["terminal"])
    monkeypatch.setattr(oneshot, "_build_preloaded_skills_prompt", lambda _skills: "")
    monkeypatch.setattr(oneshot, "get_fallback_chain", lambda _cfg: [])
    monkeypatch.setattr(oneshot, "_close_agent", lambda *_args: None)
    monkeypatch.setattr(runtime_provider, "resolve_runtime_with_fallback", lambda *_args, **_kwargs: (
        {"provider": "test-provider", "api_key": "fake-key", "base_url": "https://example.invalid"}, None))
    monkeypatch.setattr("hermes_cli.mcp_startup.ensure_mcp_discovery_before_agent_build", lambda **_kwargs: None)
    monkeypatch.setattr("hermes_constants.resolve_reasoning_config", lambda *_args: {})
    monkeypatch.setattr("run_agent.AIAgent", Agent)
    aux_before_sentinel = {"aux": "before-run"}
    attached = []
    monkeypatch.setattr(oneshot, "_auxiliary_usage", lambda *_args: aux_before_sentinel)
    monkeypatch.setattr(oneshot, "_attach_auxiliary_usage",
                        lambda _result, _db, aux_before, **_kwargs: attached.append(aux_before))

    response, _result = oneshot._run_agent(
        "automation prompt", toolsets=["terminal"], use_config_toolsets=False, ledger=ledger)

    assert attached == ([aux_before_sentinel] if ledger else [])

    assert response == "ok"
    expected_author = explicit_author or machine_turn_author("cli-oneshot")
    assert seen == [expected_author]
    expected_writes = (
        {"messages": ["automation prompt"], "conclusions": ["a fact from this turn"]}
        if explicit_author else {"messages": [], "conclusions": []}
    )
    assert writes == expected_writes
