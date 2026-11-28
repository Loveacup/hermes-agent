"""Behavioral tests for pre-API and post-tool /steer current-turn boundaries."""

from __future__ import annotations

import copy
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest

from agent.prompt_builder import STEER_MARKER_CLOSE, STEER_MARKER_OPEN, steer_user_row
from agent.turn_context import _reset_per_turn_agent_state
from agent.turn_iteration_prep import _inject_steer_after_newest_tool_result, prepare_iteration
from run_agent import AIAgent
from tests.agent.test_run_agent import _mock_response
from tools.registry import registry

_STEER_BOUNDARY_TOOL = "steer_boundary_probe"
_TOOL_HOOKS: list = []


def _steer_boundary_tool(args, **_kwargs):
    for fn in _TOOL_HOOKS:
        fn()
    return "current tool output"


registry.register(
    name=_STEER_BOUNDARY_TOOL,
    toolset="utility",
    schema={
        "name": _STEER_BOUNDARY_TOOL,
        "description": "probe tool for current-turn steer boundary tests",
        "parameters": {"type": "object", "properties": {}, "required": []},
    },
    handler=_steer_boundary_tool,
    override=True,
)


@pytest.fixture(autouse=True)
def _clear_tool_hooks():
    _TOOL_HOOKS.clear()
    yield
    _TOOL_HOOKS.clear()


def _loop_agent() -> AIAgent:
    tool_schema = {
        "type": "function",
        "function": {
            "name": _STEER_BOUNDARY_TOOL,
            "description": "probe tool for current-turn steer boundary tests",
            "parameters": {"type": "object", "properties": {}, "required": []},
        },
    }
    with (
        patch("model_tools.get_tool_definitions", return_value=[tool_schema]),
        patch("model_tools.check_toolset_requirements", return_value={}),
        patch("agent.process_bootstrap.OpenAI"),
    ):
        agent = AIAgent(
            api_key="test-key-1234567890",
            base_url="https://openrouter.ai/api/v1",
            quiet_mode=True,
            skip_context_files=True,
            skip_memory=True,
        )
    agent.client = MagicMock()
    agent._disable_streaming = True
    agent._cached_system_prompt = "You are helpful."
    agent._use_prompt_caching = False
    agent.tool_delay = 0
    agent.compression_enabled = False
    agent.save_trajectories = False
    return agent


def _prior_tool_history() -> list[dict]:
    return [
        {"role": "user", "content": "prior task"},
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [
                {
                    "id": "call_prior",
                    "type": "function",
                    "function": {"name": _STEER_BOUNDARY_TOOL, "arguments": "{}"},
                }
            ],
        },
        {
            "role": "tool",
            "content": "prior tool output",
            "tool_call_id": "call_prior",
            "_db_persisted": True,
        },
        {"role": "assistant", "content": "prior task complete"},
    ]


def _run_without_disk_persistence(agent: AIAgent, user_message: str, **kwargs):
    with (
        patch.object(agent, "_flush_messages_to_session_db"),
        patch.object(agent, "_persist_session"),
        patch.object(agent, "_save_trajectory"),
        patch.object(agent, "_cleanup_task_resources"),
    ):
        return agent.run_conversation(user_message, **kwargs)


def _assert_valid_role_alternation(messages: list[dict]) -> None:
    non_system = [m for m in messages if m.get("role") != "system"]
    for idx in range(len(non_system) - 1):
        cur_role = non_system[idx].get("role")
        nxt_role = non_system[idx + 1].get("role")
        assert not (cur_role == "user" and nxt_role == "user"), f"consecutive user rows at {idx}: {non_system}"
        assert not (cur_role == "assistant" and nxt_role == "assistant"), f"consecutive assistant rows at {idx}: {non_system}"


def test_no_tool_turn_with_prior_tool_history_requeues_steer_to_pending_steer_and_preserves_cache():
    agent = _loop_agent()
    history = _prior_tool_history()
    prior_snapshot = copy.deepcopy(history)
    hb_prompt = "Check background system health."
    payloads: list[list[dict]] = []

    def model_call(api_kwargs):
        msgs = [copy.deepcopy(m) for m in api_kwargs["messages"]]
        payloads.append(msgs)
        if len(payloads) == 1:
            return _mock_response(content="[SILENT]", finish_reason="stop")
        return _mock_response(content="Deploy stopped.", finish_reason="stop")

    agent._interruptible_api_call = model_call
    assert agent.steer("STOP DEPLOY") is True

    result = _run_without_disk_persistence(agent, hb_prompt, conversation_history=history)

    assert history == prior_snapshot
    assert len(payloads) == 1
    non_sys_call1 = [m for m in payloads[0] if m.get("role") != "system"]
    assert [m.get("role") for m in non_sys_call1] == ["user", "assistant", "tool", "assistant", "user"]
    assert all("STOP DEPLOY" not in str(m.get("content", "")) for m in payloads[0])
    assert non_sys_call1[:4] == [
        {k: v for k, v in row.items() if not k.startswith("_")}
        for row in prior_snapshot
    ]
    assert result["pending_steer"] == "STOP DEPLOY"
    assert result["steer_delivered_in_turn"] is False

    next_result = _run_without_disk_persistence(
        agent,
        result["pending_steer"],
        conversation_history=result["messages"],
    )

    assert len(payloads) == 2
    non_sys_call2 = [m for m in payloads[1] if m.get("role") != "system"]
    assert non_sys_call2[-1] == {"role": "user", "content": "STOP DEPLOY"}
    _assert_valid_role_alternation(payloads[1])
    _assert_valid_role_alternation(next_result["messages"])
    assert next_result.get("pending_steer") is None


def test_tool_turn_with_prior_tool_history_delivers_pre_queued_steer_after_current_tool_once():
    agent = _loop_agent()
    history = _prior_tool_history()
    prior_snapshot = copy.deepcopy(history)
    hb_prompt = "Run health check."
    payloads: list[list[dict]] = []

    def model_call(api_kwargs):
        msgs = [copy.deepcopy(m) for m in api_kwargs["messages"]]
        payloads.append(msgs)
        if len(payloads) == 1:
            tc = SimpleNamespace(
                id="call_cur",
                type="function",
                function=SimpleNamespace(name=_STEER_BOUNDARY_TOOL, arguments="{}"),
            )
            return _mock_response(content=None, finish_reason="tool_calls", tool_calls=[tc])
        return _mock_response(content="Checked health and redis.", finish_reason="stop")

    agent._interruptible_api_call = model_call
    assert agent.steer("check redis too") is True

    result = _run_without_disk_persistence(agent, hb_prompt, conversation_history=history)

    assert history == prior_snapshot
    assert len(payloads) == 2
    non_sys_call1 = [m for m in payloads[0] if m.get("role") != "system"]
    assert all("check redis too" not in str(m.get("content", "")) for m in non_sys_call1)

    non_sys_call2 = [m for m in payloads[1] if m.get("role") != "system"]
    assert [m.get("role") for m in non_sys_call2] == [
        "user", "assistant", "tool", "assistant",
        "user", "assistant", "tool", "user",
    ]
    assert non_sys_call2[:4] == [
        {k: v for k, v in row.items() if not k.startswith("_")}
        for row in prior_snapshot
    ]
    assert non_sys_call2[6]["tool_call_id"] == "call_cur"
    assert STEER_MARKER_OPEN in non_sys_call2[7]["content"]
    assert "check redis too" in non_sys_call2[7]["content"]
    steer_mentions = sum("check redis too" in str(m.get("content", "")) for m in non_sys_call2)
    assert steer_mentions == 1
    assert result.get("pending_steer") is None
    assert result["steer_delivered_in_turn"] is True
    assert result["final_response"] == "Checked health and redis."


def test_pre_api_steer_after_current_tool_batch_lands_at_tail_not_prior_tool():
    agent = _loop_agent()
    history = _prior_tool_history()
    prior_snapshot = copy.deepcopy(history)
    payloads: list[list[dict]] = []

    def on_step(api_call_count, prev_tools):
        if api_call_count == 2:
            assert len(prev_tools) == 1
            assert agent.steer("inspect nginx config") is True

    agent.step_callback = on_step

    def model_call(api_kwargs):
        msgs = [copy.deepcopy(m) for m in api_kwargs["messages"]]
        payloads.append(msgs)
        if len(payloads) == 1:
            tc = SimpleNamespace(
                id="call_cur",
                type="function",
                function=SimpleNamespace(name=_STEER_BOUNDARY_TOOL, arguments="{}"),
            )
            return _mock_response(content=None, finish_reason="tool_calls", tool_calls=[tc])
        return _mock_response(content="Inspected nginx.", finish_reason="stop")

    agent._interruptible_api_call = model_call
    result = _run_without_disk_persistence(agent, "check system", conversation_history=history)

    assert history == prior_snapshot
    assert len(payloads) == 2
    non_sys_call2 = [m for m in payloads[1] if m.get("role") != "system"]
    assert [m.get("role") for m in non_sys_call2] == [
        "user", "assistant", "tool", "assistant",
        "user", "assistant", "tool", "user",
    ]
    assert non_sys_call2[:4] == [
        {k: v for k, v in row.items() if not k.startswith("_")}
        for row in prior_snapshot
    ]
    assert non_sys_call2[6]["tool_call_id"] == "call_cur"
    assert "inspect nginx config" in non_sys_call2[7]["content"]
    assert result.get("pending_steer") is None
    assert result["steer_delivered_in_turn"] is True


def test_multiple_steers_across_tool_batch_and_pre_api_preserve_order_and_single_user_row():
    agent = _loop_agent()
    history = _prior_tool_history()
    payloads: list[list[dict]] = []

    _TOOL_HOOKS.append(lambda: agent.steer("first steer during tool"))

    def on_step(api_call_count, prev_tools):
        if api_call_count == 2:
            assert len(prev_tools) == 1
            assert agent.steer("second steer pre-api") is True

    agent.step_callback = on_step

    def model_call(api_kwargs):
        msgs = [copy.deepcopy(m) for m in api_kwargs["messages"]]
        payloads.append(msgs)
        if len(payloads) == 1:
            tc = SimpleNamespace(
                id="call_cur",
                type="function",
                function=SimpleNamespace(name=_STEER_BOUNDARY_TOOL, arguments="{}"),
            )
            return _mock_response(content=None, finish_reason="tool_calls", tool_calls=[tc])
        return _mock_response(content="Handled both in order.", finish_reason="stop")

    agent._interruptible_api_call = model_call
    result = _run_without_disk_persistence(agent, "run probe", conversation_history=history)

    assert len(payloads) == 2
    non_sys_call2 = [m for m in payloads[1] if m.get("role") != "system"]
    _assert_valid_role_alternation(payloads[1])
    assert [m.get("role") for m in non_sys_call2[-3:]] == ["assistant", "tool", "user"]
    tail_content = non_sys_call2[-1]["content"]
    assert STEER_MARKER_OPEN in tail_content and tail_content.endswith(STEER_MARKER_CLOSE)
    assert "first steer during tool" in tail_content
    assert "second steer pre-api" in tail_content
    assert tail_content.index("first steer during tool") < tail_content.index("second steer pre-api")
    assert result.get("pending_steer") is None
    assert result["steer_delivered_in_turn"] is True


def test_multiple_steers_before_no_tool_turn_preserve_order_and_concurrent_requeue_fifo():
    agent = _loop_agent()
    history = _prior_tool_history()
    agent._interruptible_api_call = lambda _kwargs: _mock_response(content="[SILENT]", finish_reason="stop")

    assert agent.steer("first ask") is True
    assert agent.steer("second ask") is True

    result = _run_without_disk_persistence(agent, "check status", conversation_history=history)
    assert result["pending_steer"] == "first ask\nsecond ask"
    assert result["steer_delivered_in_turn"] is False

    # (b) Concurrent drain + new steer + failed pre-API injection requeue keeps FIFO order and tickets.
    agent2 = _loop_agent()
    assert agent2.steer("first", ticket="t1") is True
    drained = agent2._drain_pending_steer()
    assert drained == "first"
    assert agent2.steer("second", ticket="t2") is True

    prior_with_current = _prior_tool_history() + [{"role": "user", "content": "current hb"}]
    injected = _inject_steer_after_newest_tool_result(
        agent2,
        prior_with_current,
        drained,
        current_turn_user_idx=len(prior_with_current) - 1,
    )
    assert injected is False
    assert agent2._pending_steer == "first\nsecond"
    assert agent2.withdraw_steer("t1") is True
    assert agent2.withdraw_steer("t2") is True
    assert agent2._pending_steer is None


def test_ticketed_steer_not_marked_consumed_on_no_tool_turn_with_prior_tool_history():
    agent = _loop_agent()
    history = _prior_tool_history()
    prior_snapshot = copy.deepcopy(history)
    agent._interruptible_api_call = lambda _kwargs: _mock_response(content="[SILENT]", finish_reason="stop")

    assert agent.steer("queued prompt", ticket="adm-1") is True
    result = _run_without_disk_persistence(agent, "heartbeat", conversation_history=history)

    assert history == prior_snapshot
    assert result.get("pending_steer") is None
    assert result["steer_delivered_in_turn"] is False
    assert agent.withdraw_steer("adm-1") is True


def test_prepare_iteration_reanchors_stale_index_before_steer_drain_and_handles_repeated_heartbeat_text():
    agent = _loop_agent()
    _reset_per_turn_agent_state(agent)
    hb_text = "Check system health."
    messages = [
        {"role": "user", "content": hb_text},
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [
                {
                    "id": "c1",
                    "type": "function",
                    "function": {"name": _STEER_BOUNDARY_TOOL, "arguments": "{}"},
                }
            ],
        },
        {"role": "tool", "content": "ok", "tool_call_id": "c1", "_db_persisted": True},
        {"role": "assistant", "content": "[SILENT]"},
        {"role": "user", "content": hb_text},
    ]
    assert agent.steer("wait for next turn") is True

    prep = prepare_iteration(
        agent,
        messages=messages,
        api_call_count=1,
        user_message=hb_text,
        current_turn_user_idx=0,
    )

    assert prep.current_turn_user_idx == 4
    assert [m.get("role") for m in prep.messages] == ["user", "assistant", "tool", "assistant", "user"]
    assert all("wait for next turn" not in str(m.get("content", "")) for m in prep.messages)
    assert agent._pending_steer == "wait for next turn"


def test_persisted_tail_steer_row_is_never_mutated_in_place():
    agent = _loop_agent()
    steer_row = {**steer_user_row("first steer"), "_db_persisted": True}
    steer_snapshot = copy.deepcopy(steer_row)
    messages = [
        {"role": "user", "content": "hb"},
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [
                {
                    "id": "c1",
                    "type": "function",
                    "function": {"name": _STEER_BOUNDARY_TOOL, "arguments": "{}"},
                }
            ],
        },
        {"role": "tool", "content": "ok", "tool_call_id": "c1"},
        steer_row,
    ]
    assert agent.steer("second steer") is True
    drained = agent._drain_pending_steer()
    assert drained == "second steer"

    injected = _inject_steer_after_newest_tool_result(
        agent,
        messages,
        drained,
        current_turn_user_idx=0,
    )

    assert injected is False
    assert steer_row == steer_snapshot
    assert len(messages) == 4
    assert [m.get("role") for m in messages] == ["user", "assistant", "tool", "user"]
    assert agent._pending_steer == "second steer"
