"""End-to-end Gateway tests for scheduled heartbeat + human busy_steer handoff."""

from __future__ import annotations

import asyncio
import copy
import threading
from contextlib import suppress
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import MagicMock

import pytest

# Import gateway / agent modules before isolated fixture overrides HERMES_HOME.
import agent.model_metadata as agent_model_metadata
import agent.process_bootstrap as agent_process_bootstrap
import gateway.config as gateway_config
import gateway.platforms.base as gateway_platforms_base
import gateway.platforms.event as gateway_platforms_event
import gateway.response_filters as gateway_response_filters
import gateway.run as gateway_run
import gateway.run_turn as gateway_run_turn
import hermes_constants
import model_tools
from gateway.config import GatewayConfig, HomeChannel, Platform, PlatformConfig
from gateway.platforms.base import BasePlatformAdapter, SendResult
from gateway.platforms.event import MessageEvent, MessageType
from gateway.session import SessionEntry, SessionSource, build_session_key
from hermes_cli import goals
from run_agent import AIAgent
from tests.agent.test_run_agent import _mock_response
from tests.waiting import async_wait_until
from tools.registry import registry

_PROBE_CHAT_ID = "910001"
_PROBE_USER_ID = "910001"
_HB_GATEWAY_TOOL = "hb_gateway_steer_probe"


def _hb_gateway_tool(args, **_kwargs):
    return "probe result ok"


registry.register(
    name=_HB_GATEWAY_TOOL,
    toolset="utility",
    schema={
        "name": _HB_GATEWAY_TOOL,
        "description": "probe tool for gateway heartbeat steer handoff tests",
        "parameters": {"type": "object", "properties": {}, "required": []},
    },
    handler=_hb_gateway_tool,
    override=True,
)


class _ProbeGatewayAdapter(BasePlatformAdapter):
    """Real BasePlatformAdapter subclass capturing outbound sends."""

    def __init__(self, config: PlatformConfig) -> None:
        super().__init__(config, Platform.TELEGRAM)
        self.sent: list[str] = []
        self.sent_records: list[dict[str, Any]] = []

    async def start(self) -> None:
        self._running = True

    async def stop(self) -> None:
        self._running = False

    async def connect(self) -> bool:
        self._running = True
        return True

    async def disconnect(self) -> None:
        self._running = False

    async def send(
        self,
        chat_id: str,
        content: str,
        reply_to: str | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> SendResult:
        self.sent.append(content)
        self.sent_records.append(
            {
                "chat_id": chat_id,
                "content": content,
                "reply_to": reply_to,
                "metadata": metadata,
            }
        )
        return SendResult(success=True, message_id=f"probe-msg-{len(self.sent)}")

    async def get_chat_info(self, chat_id: str) -> dict[str, Any]:
        return {"name": "DM", "type": "dm", "chat_id": str(chat_id)}


@pytest.fixture
def isolated_hermes_home(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    home = tmp_path / "hermes-test-data"
    (home / "sessions").mkdir(parents=True, exist_ok=True)
    (home / "config.yaml").write_text(
        "\n".join([
            "model:",
            "  default: openai/gpt-4o-mini",
            "  provider: openrouter",
            "compression:",
            "  enabled: false",
            "agent:",
            "  max_turns: 8",
            "gateway:",
            "  platforms:",
            "    telegram:",
            "      skip_context_files: true",
            "",
        ]),
        encoding="utf-8",
    )
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.setenv("OPENROUTER_API_KEY", "sk-probe-local-test")
    monkeypatch.setenv("TELEGRAM_ALLOWED_USERS", _PROBE_USER_ID)
    monkeypatch.setattr(gateway_run.GatewayRunner, "_VOICE_MODE_PATH", home / "gateway_voice_mode.json")
    monkeypatch.setattr(
        gateway_run.GatewayRunner, "_stuck_loop_counts_path", lambda self: home / ".restart_failure_counts"
    )
    home_token = hermes_constants.set_hermes_home_override(str(home))

    tool_schema = {
        "type": "function",
        "function": {
            "name": _HB_GATEWAY_TOOL,
            "description": "probe tool for gateway heartbeat steer handoff tests",
            "parameters": {"type": "object", "properties": {}, "required": []},
        },
    }
    monkeypatch.setattr(model_tools, "get_tool_definitions", lambda *a, **kw: [tool_schema])
    monkeypatch.setattr(model_tools, "check_toolset_requirements", lambda *a, **kw: {})
    monkeypatch.setattr(agent_process_bootstrap, "OpenAI", MagicMock())
    monkeypatch.setattr(agent_model_metadata, "fetch_model_metadata", lambda *a, **kw: {})
    monkeypatch.setattr(agent_model_metadata, "get_model_context_length", lambda *a, **kw: 128_000)

    for cached_db in list(goals._DB_CACHE.values()):
        with suppress(Exception):
            cached_db.close()
    goals._DB_CACHE.clear()
    goals._get_session_db()

    tracked_runners: list[gateway_run.GatewayRunner] = []
    orig_init = gateway_run.GatewayRunner.__init__

    def _tracking_init(self, *args, **kwargs):
        orig_init(self, *args, **kwargs)
        tracked_runners.append(self)

    monkeypatch.setattr(gateway_run.GatewayRunner, "__init__", _tracking_init)

    yield home

    for runner in reversed(tracked_runners):
        with suppress(Exception):
            runner._shutdown_executor(drain_timeout=2.0)
        with suppress(Exception):
            runner.close_all_session_db_handles()
        store = getattr(runner, "session_store", None)
        if store is not None:
            with suppress(Exception):
                store.close_all_db_handles()

    for cached_db in list(goals._DB_CACHE.values()):
        with suppress(Exception):
            cached_db.close()
    goals._DB_CACHE.clear()
    hermes_constants.reset_hermes_home_override(home_token)


def _make_gateway_harness(
    home: Path,
) -> tuple[gateway_run.GatewayRunner, _ProbeGatewayAdapter, SessionSource, SessionEntry, str]:
    platform_cfg = PlatformConfig(
        enabled=True,
        token="probe-telegram-token",
        home_channel=HomeChannel(platform=Platform.TELEGRAM, chat_id=_PROBE_CHAT_ID, name="DM"),
        extra={"allow_from": [_PROBE_USER_ID], "skip_context_files": True},
    )
    gw_cfg = GatewayConfig(
        platforms={Platform.TELEGRAM: platform_cfg},
        sessions_dir=home / "sessions",
    )
    runner = gateway_run.GatewayRunner(gw_cfg)
    adapter = _ProbeGatewayAdapter(platform_cfg)
    adapter._running = True
    runner.adapters[Platform.TELEGRAM] = adapter
    adapter.gateway_runner = runner
    runner._wire_adapter_handlers(adapter)

    source = SessionSource(
        platform=Platform.TELEGRAM,
        chat_id=_PROBE_CHAT_ID,
        chat_type="dm",
        user_id=_PROBE_USER_ID,
        user_name="probe",
    )
    session_key = build_session_key(source)
    entry = runner.session_store.get_or_create_session(source)
    return runner, adapter, source, entry, session_key


def _seed_prior_tool_history(runner: gateway_run.GatewayRunner, session_id: str) -> None:
    prior = [
        {"role": "user", "content": "earlier user task", "timestamp": 1000.0},
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [
                {
                    "id": "call_prior_gw",
                    "type": "function",
                    "function": {"name": _HB_GATEWAY_TOOL, "arguments": "{}"},
                }
            ],
            "timestamp": 1001.0,
        },
        {
            "role": "tool",
            "content": "prior tool output",
            "tool_name": _HB_GATEWAY_TOOL,
            "tool_call_id": "call_prior_gw",
            "timestamp": 1002.0,
        },
        {"role": "assistant", "content": "earlier reply complete", "timestamp": 1003.0},
    ]
    for msg in prior:
        runner.session_store.append_to_transcript(session_id, msg)


def _make_heartbeat_event(
    runner: gateway_run.GatewayRunner, source: SessionSource, session_id: str, session_key: str, text: str
) -> MessageEvent:
    event = runner._synthetic_prompt_event(source, text)
    event.metadata["gateway_session_key"] = session_key
    event._heartbeat_execution_started = False
    event._heartbeat_session_id = session_id
    return event


def _make_human_event(source: SessionSource, text: str, msg_id: str = "human-msg-1") -> MessageEvent:
    return MessageEvent(
        text=text,
        message_type=MessageType.TEXT,
        user_id=_PROBE_USER_ID,
        user_name="probe",
        source=source,
        message_id=msg_id,
        internal=False,
        reply_expected=True,
    )


async def _drain_adapter_session(adapter: _ProbeGatewayAdapter, key: str) -> None:
    await async_wait_until(
        lambda: key not in adapter._active_sessions and key not in adapter._pending_messages,
        timeout=10.0,
        what=f"drain adapter session {key}",
    )


async def _wait_for_live_turn_agent(
    runner: gateway_run.GatewayRunner, session_key: str, entered: threading.Event
) -> AIAgent:
    assert await asyncio.to_thread(entered.wait, 5.0)
    await async_wait_until(
        lambda: (
            isinstance(runner._session_state(session_key).turn.agent, AIAgent)
            and runner._session_state(session_key).turn.ctx is not None
        ),
        timeout=5.0,
        what=f"turn agent and ctx adoption for {session_key}",
    )
    agent = runner._session_state(session_key).turn.agent
    assert isinstance(agent, AIAgent)
    return agent


def _assert_valid_alternation(rows: list[dict[str, Any]]) -> None:
    conv = [m for m in rows if m.get("role") not in {"session_meta", "system"}]
    for idx in range(len(conv) - 1):
        cur = conv[idx].get("role")
        nxt = conv[idx + 1].get("role")
        assert not (cur == "user" and nxt == "user"), f"consecutive user rows at {idx}: {conv}"
        assert not (cur == "assistant" and nxt == "assistant"), f"consecutive assistant rows at {idx}: {conv}"


@pytest.mark.asyncio
async def test_pure_heartbeat_with_prior_tool_history_remains_silent(
    isolated_hermes_home: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    runner, adapter, source, entry, session_key = _make_gateway_harness(isolated_hermes_home)
    _seed_prior_tool_history(runner, entry.session_id)

    def fake_api_call(self, api_kwargs):
        return _mock_response(content="[SILENT]", finish_reason="stop")

    monkeypatch.setattr(AIAgent, "_interruptible_api_call", fake_api_call)

    hb_event = _make_heartbeat_event(runner, source, entry.session_id, session_key, "Heartbeat check.")
    result = await runner._handle_message(hb_event)

    assert result == ""
    assert adapter.sent == []


@pytest.mark.asyncio
async def test_heartbeat_no_tools_human_busy_steer_runs_as_followup_without_spurious_silence_warning(
    isolated_hermes_home: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    runner, adapter, source, entry, session_key = _make_gateway_harness(isolated_hermes_home)
    _seed_prior_tool_history(runner, entry.session_id)

    hb_prompt = "Scheduled heartbeat status check."
    human_text = "请立刻停止发布并检查错误日志"
    payloads: list[list[dict[str, Any]]] = []
    first_call_entered = threading.Event()
    allow_first_call_return = threading.Event()
    first_delivery_sent: list[list[str]] = []

    orig_deliver_first = gateway_run.GatewayRunner._run_agent_deliver_first_response

    async def spy_deliver_first(self, *args, **kwargs):
        before = list(adapter.sent)
        await orig_deliver_first(self, *args, **kwargs)
        first_delivery_sent.append(adapter.sent[len(before):])

    monkeypatch.setattr(gateway_run.GatewayRunner, "_run_agent_deliver_first_response", spy_deliver_first)

    def fake_api_call(self, api_kwargs):
        msgs = [copy.deepcopy(m) for m in api_kwargs["messages"]]
        payloads.append(msgs)
        if len(payloads) == 1:
            first_call_entered.set()
            assert allow_first_call_return.wait(timeout=5.0)
        last_user = next((m for m in reversed(msgs) if m.get("role") == "user"), {})
        if human_text in str(last_user.get("content", "")):
            return _mock_response(content="已停止发布，日志正常", finish_reason="stop")
        return _mock_response(content="[SILENT]", finish_reason="stop")

    monkeypatch.setattr(AIAgent, "_interruptible_api_call", fake_api_call)

    hb_event = _make_heartbeat_event(runner, source, entry.session_id, session_key, hb_prompt)
    await adapter.handle_message(hb_event)

    running_agent = await _wait_for_live_turn_agent(runner, session_key, first_call_entered)
    runner._hm_busy_steer(_make_human_event(source, human_text), running_agent, session_key)
    allow_first_call_return.set()

    await _drain_adapter_session(adapter, session_key)

    assert len(payloads) == 2
    hb_non_sys = [m for m in payloads[0] if m.get("role") != "system"]
    assert all(human_text not in str(m.get("content", "")) for m in hb_non_sys)
    assert [m.get("role") for m in hb_non_sys] == ["user", "assistant", "tool", "assistant", "user"]
    assert hb_non_sys[0]["content"] == "earlier user task"
    assert hb_non_sys[2]["content"] == "prior tool output"
    assert hb_non_sys[3]["content"] == "earlier reply complete"

    assert first_delivery_sent == [[]]
    assert adapter.sent == ["已停止发布，日志正常"]

    transcript = runner.session_store.load_transcript(entry.session_id)
    _assert_valid_alternation(transcript)
    conv_tail = [m for m in transcript if m.get("role") not in {"session_meta", "system"}][-4:]
    assert [m.get("role") for m in conv_tail] == ["user", "assistant", "user", "assistant"]
    assert hb_prompt in str(conv_tail[0].get("content", ""))
    assert conv_tail[1].get("content") == "[SILENT]"
    assert human_text in str(conv_tail[2].get("content", ""))
    assert conv_tail[3].get("content") == "已停止发布，日志正常"


@pytest.mark.asyncio
async def test_heartbeat_with_tools_human_busy_steer_answered_in_turn_without_duplication(
    isolated_hermes_home: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    runner, adapter, source, entry, session_key = _make_gateway_harness(isolated_hermes_home)
    _seed_prior_tool_history(runner, entry.session_id)

    hb_prompt = "Heartbeat tool check."
    human_text = "顺便确认服务健康"
    payloads: list[list[dict[str, Any]]] = []
    first_call_entered = threading.Event()
    allow_first_call_return = threading.Event()

    def fake_api_call(self, api_kwargs):
        msgs = [copy.deepcopy(m) for m in api_kwargs["messages"]]
        payloads.append(msgs)
        if len(payloads) == 1:
            first_call_entered.set()
            assert allow_first_call_return.wait(timeout=5.0)
            tc = SimpleNamespace(
                id="call_hb_cur",
                type="function",
                function=SimpleNamespace(name=_HB_GATEWAY_TOOL, arguments="{}"),
            )
            return _mock_response(content=None, finish_reason="tool_calls", tool_calls=[tc])
        return _mock_response(content="已处理你的指令", finish_reason="stop")

    monkeypatch.setattr(AIAgent, "_interruptible_api_call", fake_api_call)

    hb_event = _make_heartbeat_event(runner, source, entry.session_id, session_key, hb_prompt)
    await adapter.handle_message(hb_event)

    running_agent = await _wait_for_live_turn_agent(runner, session_key, first_call_entered)
    runner._hm_busy_steer(_make_human_event(source, human_text), running_agent, session_key)
    allow_first_call_return.set()

    await _drain_adapter_session(adapter, session_key)

    assert len(payloads) == 2
    iter2_non_sys = [m for m in payloads[1] if m.get("role") != "system"]
    assert [m.get("role") for m in iter2_non_sys] == [
        "user", "assistant", "tool", "assistant",
        "user", "assistant", "tool", "user",
    ]
    assert iter2_non_sys[6]["tool_call_id"] == "call_hb_cur"
    assert human_text in str(iter2_non_sys[7].get("content", ""))
    assert adapter.sent == ["已处理你的指令"]


@pytest.mark.asyncio
async def test_heartbeat_with_tools_in_turn_steer_rejects_silence_marker(
    isolated_hermes_home: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    runner, adapter, source, entry, session_key = _make_gateway_harness(isolated_hermes_home)
    _seed_prior_tool_history(runner, entry.session_id)

    hb_prompt = "Heartbeat tool check."
    human_text = "汇报当前部署状态"
    payloads: list[list[dict[str, Any]]] = []
    first_call_entered = threading.Event()
    allow_first_call_return = threading.Event()

    def fake_api_call(self, api_kwargs):
        msgs = [copy.deepcopy(m) for m in api_kwargs["messages"]]
        payloads.append(msgs)
        if len(payloads) == 1:
            first_call_entered.set()
            assert allow_first_call_return.wait(timeout=5.0)
            tc = SimpleNamespace(
                id="call_hb_cur",
                type="function",
                function=SimpleNamespace(name=_HB_GATEWAY_TOOL, arguments="{}"),
            )
            return _mock_response(content=None, finish_reason="tool_calls", tool_calls=[tc])
        return _mock_response(content="[SILENT]", finish_reason="stop")

    monkeypatch.setattr(AIAgent, "_interruptible_api_call", fake_api_call)

    hb_event = _make_heartbeat_event(runner, source, entry.session_id, session_key, hb_prompt)
    await adapter.handle_message(hb_event)

    running_agent = await _wait_for_live_turn_agent(runner, session_key, first_call_entered)
    runner._hm_busy_steer(_make_human_event(source, human_text), running_agent, session_key)
    allow_first_call_return.set()

    await _drain_adapter_session(adapter, session_key)

    assert len(payloads) == 2
    assert adapter.sent == [gateway_run_turn._unexpected_silence_reply()]


@pytest.mark.asyncio
async def test_heartbeat_no_tools_multiple_human_steers_ordered_and_pure_heartbeat_silent(
    isolated_hermes_home: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    runner, adapter, source, entry, session_key = _make_gateway_harness(isolated_hermes_home)
    _seed_prior_tool_history(runner, entry.session_id)

    hb_prompt = "Heartbeat check."
    steer_1 = "第一步暂停发布"
    steer_2 = "第二步核查错误日志"
    payloads: list[list[dict[str, Any]]] = []
    first_call_entered = threading.Event()
    allow_first_call_return = threading.Event()
    first_delivery_sent: list[list[str]] = []

    orig_deliver_first = gateway_run.GatewayRunner._run_agent_deliver_first_response

    async def spy_deliver_first(self, *args, **kwargs):
        before = list(adapter.sent)
        await orig_deliver_first(self, *args, **kwargs)
        first_delivery_sent.append(adapter.sent[len(before):])

    monkeypatch.setattr(gateway_run.GatewayRunner, "_run_agent_deliver_first_response", spy_deliver_first)

    def fake_api_call(self, api_kwargs):
        msgs = [copy.deepcopy(m) for m in api_kwargs["messages"]]
        payloads.append(msgs)
        if len(payloads) == 1:
            first_call_entered.set()
            assert allow_first_call_return.wait(timeout=5.0)
            return _mock_response(content="[SILENT]", finish_reason="stop")
        return _mock_response(content="已按顺序完成两步处理", finish_reason="stop")

    monkeypatch.setattr(AIAgent, "_interruptible_api_call", fake_api_call)

    hb_event = _make_heartbeat_event(runner, source, entry.session_id, session_key, hb_prompt)
    await adapter.handle_message(hb_event)

    running_agent = await _wait_for_live_turn_agent(runner, session_key, first_call_entered)
    runner._hm_busy_steer(_make_human_event(source, steer_1, msg_id="h1"), running_agent, session_key)
    runner._hm_busy_steer(_make_human_event(source, steer_2, msg_id="h2"), running_agent, session_key)
    allow_first_call_return.set()

    await _drain_adapter_session(adapter, session_key)

    assert len(payloads) == 2
    assert first_delivery_sent == [[]]
    assert adapter.sent == ["已按顺序完成两步处理"]
    followup_user = [m for m in payloads[1] if m.get("role") == "user"][-1]["content"]
    assert steer_1 in followup_user and steer_2 in followup_user
    assert followup_user.index(steer_1) < followup_user.index(steer_2)


@pytest.mark.asyncio
async def test_muted_diagnostic_wake_no_tools_human_busy_steer_keeps_wake_muted_and_delivers_followup(
    isolated_hermes_home: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A muted diagnostic wake whose folded human steer defers to follow-up must keep its
    first response muted (even non-[SILENT] diagnostic prose) and deliver the follow-up reply."""
    cfg_path = isolated_hermes_home / "config.yaml"
    cfg_path.write_text(
        cfg_path.read_text(encoding="utf-8") + "display:\n  suppress_warning_notifications: true\n",
        encoding="utf-8",
    )
    runner, adapter, source, entry, session_key = _make_gateway_harness(isolated_hermes_home)
    _seed_prior_tool_history(runner, entry.session_id)

    diag_prompt = "Diagnostic health summary check."
    human_text = "请立刻确认当前状态"
    payloads: list[list[dict[str, Any]]] = []
    first_call_entered = threading.Event()
    allow_first_call_return = threading.Event()
    first_delivery_sent: list[list[str]] = []

    orig_deliver_first = gateway_run.GatewayRunner._run_agent_deliver_first_response

    async def spy_deliver_first(self, *args, **kwargs):
        before = list(adapter.sent)
        await orig_deliver_first(self, *args, **kwargs)
        first_delivery_sent.append(adapter.sent[len(before):])

    monkeypatch.setattr(gateway_run.GatewayRunner, "_run_agent_deliver_first_response", spy_deliver_first)

    def fake_api_call(self, api_kwargs):
        msgs = [copy.deepcopy(m) for m in api_kwargs["messages"]]
        payloads.append(msgs)
        if len(payloads) == 1:
            first_call_entered.set()
            assert allow_first_call_return.wait(timeout=5.0)
            return _mock_response(content="Diagnostic wake prose (should stay muted).", finish_reason="stop")
        return _mock_response(content="已确认当前状态正常", finish_reason="stop")

    monkeypatch.setattr(AIAgent, "_interruptible_api_call", fake_api_call)

    diag_event = runner._synthetic_prompt_event(source, diag_prompt, internal=True)
    diag_event.metadata["gateway_session_key"] = session_key
    diag_event.metadata["notification_category"] = "diagnostic"
    await adapter.handle_message(diag_event)

    running_agent = await _wait_for_live_turn_agent(runner, session_key, first_call_entered)
    try:
        turn_ctx = runner._session_state(session_key).turn.ctx
        assert turn_ctx is not None
        assert turn_ctx._initial_mute_notification_reply is True
        runner._hm_busy_steer(_make_human_event(source, human_text, msg_id="h-diag"), running_agent, session_key)
    finally:
        allow_first_call_return.set()

    await _drain_adapter_session(adapter, session_key)

    assert len(payloads) == 2
    assert first_delivery_sent == [[]]
    assert adapter.sent == ["已确认当前状态正常"]
