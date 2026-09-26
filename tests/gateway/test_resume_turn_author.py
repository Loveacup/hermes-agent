"""Restart-generated gateway turns are machine-authored; inbound messages stay human."""

from __future__ import annotations

from contextlib import nullcontext
from types import SimpleNamespace

from agent.turn_author import machine_turn_author
from gateway.config import Platform
from gateway.session import SessionSource
from gateway.turn_context import TurnContext
from plugins.memory.honcho import HonchoMemoryProvider


def _provider_recorder():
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
    provider._session_key = "gateway-test"
    provider._session_initialized = True
    provider._writes_enabled = lambda: True
    provider._ready_or_kick_init = lambda: True
    provider._spawn_write = lambda fn, _name, _fail: (fn(), None)[1]
    return provider, writes


def _recording_agent(provider, observed, observed_messages):
    class Agent:
        def run_conversation(self, message, **kwargs):
            author = kwargs.get("turn_author")
            observed.append(author)
            observed_messages.append(message)
            author = author if isinstance(author, dict) else {}
            provider.on_turn_start(
                1, str(message), author_id=author.get("id"), author_name=author.get("name"),
                author_is_bot=author.get("is_bot", False),
                author_is_machine=author.get("is_machine", False),
            )
            stored_message = kwargs.get("persist_user_message") or str(message)
            provider.sync_turn(
                stored_message, "response", session_id="gateway-test", turn_author=author,
            )
            provider.on_memory_write("add", "user", "a fact from this turn")
            return {"final_response": "ok"}

    return Agent()


def _run_turn(monkeypatch, *, message, resume_pending, synthetic_resume=False, native_image=False):
    import gateway.run as gateway_run
    from gateway.run_turn_runner import TurnRunner

    provider, writes = _provider_recorder()
    observed = []
    observed_messages = []
    source = SessionSource(platform=Platform.TELEGRAM, chat_id="chat", user_id="human")
    entry = SimpleNamespace(
        resume_pending=resume_pending, resume_reason="restart_timeout", last_resume_marked_at="fresh",
    )
    runner = SimpleNamespace(
        session_store=SimpleNamespace(_entries={"gateway-test": entry} if resume_pending else {}),
        _pending_model_notes={}, _pending_skills_reload_notes={},
        _delivery_adapter_for=lambda _source: None,
        _consume_pending_native_image_paths=lambda _key: ["image.jpg"] if native_image else [],
    )
    ctx = TurnContext(
        source=source, message=message, history=[], session_id="gateway-test",
        session_key="gateway-test", synthetic_resume=synthetic_resume,
    )
    turn = TurnRunner(runner, ctx)
    agent = _recording_agent(provider, observed, observed_messages)
    monkeypatch.setattr(gateway_run, "_auto_continue_freshness_window", lambda: 60)
    monkeypatch.setattr(gateway_run, "_is_fresh_gateway_interruption", lambda *_a, **_k: True)
    monkeypatch.setattr(gateway_run, "_last_transcript_timestamp", lambda _history: "fresh")
    monkeypatch.setattr(
        gateway_run, "_prepare_resume_pending_message",
        lambda _reason, text, interactive: (
            "restart recovery instructions" if not text else f"restart recovery instructions\n\n{text}",
            text if isinstance(text, str) and text.strip() else "restart recovery instructions",
        ),
    )
    monkeypatch.setattr(
        gateway_run, "_wrap_current_message_with_observed_context", lambda text, _context: text,
    )
    if native_image:
        monkeypatch.setattr(
            "agent.image_routing.build_native_content_parts",
            lambda _text, _paths: ([{
                "type": "image_url", "image_url": {"url": "data:image/jpeg;base64,ZmFrZQ=="},
            }], []),
        )
    monkeypatch.setattr("tools.approval.register_gateway_notify", lambda *_a: None)
    monkeypatch.setattr("tools.approval.unregister_gateway_notify", lambda *_a: None)
    monkeypatch.setattr("agent.notification_presentation.notification_turn", lambda *_a, **_k: nullcontext())

    persist_message, persist_timestamp = turn._prepare_turn_message([])
    turn._run_conversation_with_approval(
        agent, [], None, persist_message, persist_timestamp,
    )
    return ctx, observed, writes, observed_messages


def test_gateway_resume_uses_explicit_synthetic_provenance_and_keeps_real_authors(monkeypatch):
    synthetic_ctx, synthetic_authors, synthetic_writes, _ = _run_turn(
        monkeypatch, message="", resume_pending=True, synthetic_resume=True,
    )
    assert synthetic_ctx.turn_author == machine_turn_author("gateway-resume")
    assert synthetic_authors == [machine_turn_author("gateway-resume")]
    assert synthetic_writes == {"messages": [], "conclusions": []}

    _image_ctx, image_authors, image_writes, image_messages = _run_turn(
        monkeypatch, message="", resume_pending=True, native_image=True,
    )
    assert image_authors == [{"id": "human", "name": None, "is_bot": False}]
    assert isinstance(image_messages[0], list)
    assert image_writes == {
        "messages": ["restart recovery instructions"],
        "conclusions": ["a fact from this turn"],
    }

    _text_ctx, text_authors, text_writes, _ = _run_turn(
        monkeypatch, message="a real user message", resume_pending=True,
    )
    assert text_authors == [{"id": "human", "name": None, "is_bot": False}]
    assert text_writes == {
        "messages": ["a real user message"],
        "conclusions": ["a fact from this turn"],
    }


