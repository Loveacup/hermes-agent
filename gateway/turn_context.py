"""Per-turn context shared between ``GatewayRunner._run_agent_inner`` and ``TurnRunner``.

Each ex-closure local is a field, written once by ``_run_agent_inner`` while wiring the turn.
``message`` (ex-``nonlocal``) is the only rebindable field; other mutable state uses
single-element lists so mutation stays visible to the outer body.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, List, Optional

from agent.session_activity import AwakeIdleMeter


@dataclass
class TurnContext:
    # read-only turn identity / wiring
    source: Any = None
    reply_expected: Optional[bool] = None
    # Scheduled heartbeats are proactive work, not replies to the source message that
    # registered the watch.  Their routine delivery surfaces stay quiet.
    scheduled_heartbeat: bool = False
    _run_still_current: Callable[[], bool] = None  # type: ignore[assignment]
    _live_status_adapter: Any = None
    _live_status_mode: str = "off"
    _thinking_enabled: bool = False
    progress_mode: str = "off"
    progress_grouping: str = "grouped"
    tool_progress_enabled: bool = False
    progress_queue: Any = None
    log_queue: Any = None
    # mutable single-element containers (shared with the outer body)
    last_progress_msg: list = field(default_factory=lambda: [None])
    last_tool: list = field(default_factory=lambda: [None])
    last_was_terminal_block: list = field(default_factory=lambda: [False])
    repeat_count: list = field(default_factory=lambda: [0])
    long_tool_hint_fired: list = field(default_factory=lambda: [False])
    agent_holder: list = field(default_factory=lambda: [None])
    # Turn-scoped so the poll loop and stale-agent eviction both discount host sleep from idle.
    awake_idle: AwakeIdleMeter = field(default_factory=AwakeIdleMeter)
    _LONG_TOOL_THRESHOLD_S: float = 30.0
    _cleanup_progress: bool = False
    _cleanup_adapter: Any = None
    _cleanup_msg_ids: list[str] = field(default_factory=list)
    _progress_metadata: Optional[dict] = None
    _progress_reply_to: Optional[Any] = None
    message: Optional[str] = None  # the only rebindable field
    # turn parameters / config snapshots (read-only in run_sync)
    history: Any = None
    context_prompt: Optional[str] = None
    channel_prompt: Optional[str] = None
    session_id: Optional[str] = None
    session_key: Optional[str] = None
    run_generation: Optional[int] = None
    process_task_id: str = ""
    process_baseline: frozenset[str] = field(default_factory=frozenset)
    _interrupt_depth: int = 0
    event_message_id: Optional[str] = None
    # Raw inbound platform id (not the event_message_id reply anchor); stamped on the user turn.
    inbound_message_id: Optional[str] = None
    moa_config: Optional[dict] = None
    title_user_message: Optional[str] = None
    persist_user_message: Optional[Any] = None
    persist_user_timestamp: Optional[float] = None
    # display_kind of the persisted user row for a self-injected turn; DB-only, never sent.
    # "internal_notification" for async-delegation/background notifications (#82888).
    persist_user_display_kind: Optional[str] = None
    persist_user_display_metadata: Optional[dict] = None
    human_reply_expected: bool = False  # a human steer/redirect joined this running turn
    user_config: Any = None
    mute_notification_reply: bool = False
    _initial_reply_expected: Optional[bool] = field(default=None, init=False, repr=False)
    _initial_human_reply_expected: bool = field(default=False, init=False, repr=False)
    _initial_mute_notification_reply: bool = field(default=False, init=False, repr=False)
    _deferred_steer_reply_expected: bool = False
    voice_turn: bool = False  # a voice-note turn: runs on auxiliary.voice_chat
    enabled_toolsets: Any = None
    disabled_toolsets: Any = None
    log_mode_enabled: bool = False
    # The chat's resolved display.interim_assistant_messages. Turn-shaped gates (scheduled heartbeat, hold_stream,
    # finite viewer) apply in TurnRunner; a fresh agent's delegation.gateway_mode reads this session-shaped value.
    interim_assistant_messages_enabled: bool = False
    needs_progress_queue: bool = False
    AIAgent: Any = None
    resolve_display_setting: Any = None
    result_holder: list = field(default_factory=lambda: [None])
    tools_holder: list = field(default_factory=lambda: [None])
    stream_consumer_holder: list = field(default_factory=lambda: [None])
    streaming_tts_consumer_holder: list = field(default_factory=lambda: [None])
    # voice-ack wiring
    _voice_ack_fired: list = field(default_factory=lambda: [False])
    _voice_ack_guild: list = field(default_factory=lambda: [None])
    _voice_ack_loop: Any = None
    # hook / status bridge wiring
    _loop_for_step: Any = None
    _hooks_ref: Any = None
    # Read through the ``_status_adapter`` property: the pinned adapter answers only when the
    # resolver (the runner's delivery lookup for this turn's source) finds none registered.
    _status_adapter_pinned: Any = None
    _status_adapter_resolver: Optional[Callable[[], Any]] = None
    _status_chat_id: Any = None
    _status_thread_metadata: Optional[dict] = None
    # bound TurnRunner callbacks read via ctx
    progress_callback: Optional[Callable] = None
    voice_ack_callback: Optional[Callable] = None
    _step_callback_sync: Optional[Callable] = None
    _event_callback_sync: Optional[Callable] = None
    _status_callback_sync: Optional[Callable] = None
    # Slack-native task cards (opt-in); ID-bearing callbacks correlate start/complete by call ID
    # --- Slack-native task-card progress (opt-in; #29483) ------------------ True when the Slack adapter's
    # ``native_task_cards_enabled()`` opt-in is set for this turn's platform. The ID-bearing lifecycle
    # callbacks are published by TurnRunner (like voice_ack_callback above) so tool starts and completions
    # correlate by real tool-call ID instead of tool name.
    _native_slack_task_cards: bool = False
    native_tool_start_callback: Optional[Callable] = None
    native_tool_complete_callback: Optional[Callable] = None

    def __post_init__(self) -> None:
        self._initial_reply_expected = self.reply_expected
        self._initial_human_reply_expected = self.human_reply_expected
        self._initial_mute_notification_reply = self.mute_notification_reply

    @property
    def _status_adapter(self) -> Any:
        """The adapter that answers the turn NOW. A reconnect replaces the platform's adapter while a
        turn runs, and the retired instance has no bot, so an approval card, clarify question or status
        sent through the adapter pinned at turn start fails "Not connected" and the gated command waits
        out its full timeout (#138133). The pinned one answers while no adapter is registered (the
        reconnect gap), where its own send() still waits for the replacement."""
        live = self._status_adapter_resolver() if self._status_adapter_resolver is not None else None
        return live if live is not None else self._status_adapter_pinned

    @_status_adapter.setter
    def _status_adapter(self, adapter: Any) -> None:
        self._status_adapter_pinned = adapter

    def bind_status_adapter(self, resolve: Callable[[], Any]) -> None:
        """Pin the adapter that answers the turn now, and keep *resolve* to re-ask at every send."""
        self._status_adapter_pinned, self._status_adapter_resolver = resolve(), resolve

    def maybe_defer_folded_steer(self, result: Any, turn_state: Any = None) -> bool:
        """Restore opener silence/mute state when a folded human steer was not delivered in this
        turn and is deferred to a follow-up turn. Returns True when deferred."""
        if not (
            isinstance(result, dict)
            and (result.get("pending_steer") or "").strip()
            and result.get("steer_delivered_in_turn") is False
            and self.human_reply_expected
            and not self._initial_human_reply_expected
        ):
            return False
        self.reply_expected = self._initial_reply_expected
        self.human_reply_expected = self._initial_human_reply_expected
        self.mute_notification_reply = self._initial_mute_notification_reply
        self._deferred_steer_reply_expected = True
        event = getattr(turn_state, "event", None) if turn_state is not None else None
        if event is not None and not getattr(self, "_interrupt_depth", 0):
            event._human_reply_expected = False
            event.reply_expected = self._initial_reply_expected
        return True


def apply_deferred_steer_and_reply_flags(
    turn_ctx: Any, turn_state: Any, response: Any, result: Any,
) -> None:
    """Reconcile deferred folded-steer metadata and stamp ``_human_reply_expected`` /
    ``_notification_reply_muted`` onto ``response`` and ``result``."""
    defer = getattr(turn_ctx, "maybe_defer_folded_steer", None)
    if callable(defer):
        defer(result, turn_state)
    muted = getattr(turn_ctx, "mute_notification_reply", False)
    human_expected = getattr(turn_ctx, "human_reply_expected", False)
    if isinstance(response, dict):
        response["_notification_reply_muted"] = muted
        response["_human_reply_expected"] = human_expected
    if isinstance(result, dict):
        result["_human_reply_expected"] = human_expected
        result["_notification_reply_muted"] = muted


def followup_reply_expected(turn_ctx: Any, pending_event: Any) -> Optional[bool]:
    """``reply_expected`` for a queued or deferred-steer follow-up turn."""
    if pending_event is not None:
        return pending_event.reply_expected
    return True if getattr(turn_ctx, "_deferred_steer_reply_expected", False) is True else None
