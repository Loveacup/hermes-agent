"""Completion wakes survive mutable labels without changing routing or ownership."""
import pytest

from gateway.config import Platform, PlatformConfig
from gateway.platforms.event import MessageEvent
from gateway.session_automation import committed_route_envelope
from gateway.session_identity import replace_source
from gateway.session_ingress_context import native_callback, register_transport_home
from gateway.wake import WakeNotAccepted
from hermes_state_runtime import list_session_admissions
from tests.gateway.test_automation_notification_category import _authority


async def _renamed_route(tmp_path, monkeypatch, platform):
    from plugins.platforms.discord.adapter import DiscordAdapter
    from plugins.platforms.telegram.adapter import TelegramAdapter
    runner, authority = await _authority(tmp_path, monkeypatch)
    adapter_type = TelegramAdapter if platform == Platform.TELEGRAM else DiscordAdapter
    adapter = adapter_type(PlatformConfig(enabled=True, token='fixture-token', typing_indicator=False))
    runner.adapters = {platform: adapter}
    runner._wire_adapter_handlers(adapter)
    register_transport_home(runner, None, tmp_path)
    monkeypatch.setenv('TELEGRAM_ALLOWED_USERS' if platform == Platform.TELEGRAM else 'DISCORD_ALLOWED_USERS', '42')
    source = adapter.build_source(chat_id='100', chat_type='group', user_id='42', user_name='original',
                                  chat_name='original title', chat_topic='original topic')
    for index, current in enumerate((source, replace_source(source, user_name='renamed',
                                                           chat_name='renamed title', chat_topic='new topic'))):
        human = MessageEvent(text='human', source=current, message_id=f'human-{index}')
        with native_callback(runner, human, tmp_path):
            await authority.admit_native(human)
    route = runner.session_store._generate_session_key(source)
    sid = runner.session_store.peek_session_id(route)
    assert sid is not None
    return runner, authority, adapter, route, sid


@pytest.mark.asyncio
@pytest.mark.parametrize('platform', [Platform.TELEGRAM, Platform.DISCORD])
@pytest.mark.parametrize('kind', ['completion', 'async_delegation'])
@pytest.mark.parametrize('creation_hints', [False, True])
async def test_completion_after_rename_is_admitted_once(tmp_path, monkeypatch, platform, kind, creation_hints):
    runner, authority, _adapter, route, sid = await _renamed_route(tmp_path, monkeypatch, platform)
    try:
        entry = runner.session_store._entries[route]
        if creation_hints:
            assert entry.origin is not None
            entry.origin = replace_source(entry.origin, auto_thread_created=True,
                                          auto_thread_initial_name='original title')
        committed = committed_route_envelope(authority, entry)
        assert committed is not None
        evt = dict(type=kind, session_key=route, parent_session_id=sid, session_id='fixture-process',
                   delegation_id='fixture-delegation', started_at=1.0, exit_code=0, output='done')
        assert await runner._inject_watch_notification('fixture-complete', evt, raise_not_accepted=True) is True
        assert await runner._inject_watch_notification('fixture-complete', evt, raise_not_accepted=True) is True
        rows = list_session_admissions(authority.db, session_id=authority.logical_owner(sid), pending_only=False)
        notices = [r['payload']['native_text_v1'] for r in rows
                   if r['payload'].get('native_text_v1', {}).get('automation')]
        assert len(notices) == 1
        assert notices[0]['source'] == {k: v for k, v in committed['source'].items() if k != 'message_id'}
        assert notices[0]['provenance'] == committed['provenance']
        assert notices[0]['route'] == route
        assert notices[0]['automation']['owner'] == authority.logical_owner(sid)
    finally:
        authority.db.close()


@pytest.mark.asyncio
@pytest.mark.parametrize('field', ['user_id', 'chat_id', 'thread_id', 'scope_id', 'parent_chat_id', 'profile'])
async def test_rename_does_not_admit_foreign_identity(tmp_path, monkeypatch, field):
    runner, authority, _adapter, route, sid = await _renamed_route(tmp_path, monkeypatch, Platform.DISCORD)
    try:
        entry = runner.session_store._entries[route]
        assert entry.origin is not None
        entry.origin = replace_source(entry.origin, **{field: 'other'})
        evt = dict(type='async_delegation', session_key=route, parent_session_id=sid,
                   delegation_id='fixture-delegation')
        with pytest.raises(WakeNotAccepted):
            await runner._inject_watch_notification('fixture-complete', evt, raise_not_accepted=True)
        rows = list_session_admissions(authority.db, session_id=authority.logical_owner(sid), pending_only=False)
        assert not any(r['payload'].get('native_text_v1', {}).get('automation') for r in rows)
    finally:
        authority.db.close()
