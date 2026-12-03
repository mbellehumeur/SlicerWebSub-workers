"""Unit tests for Hub WebSocket idle watchdog and heartbeat wiring."""

from __future__ import annotations

import asyncio
import time
from typing import Any, List, Optional
from unittest.mock import AsyncMock, MagicMock, patch

import aiohttp
import pytest

from hub_client.client import (
    HubClientOptions,
    HubConfig,
    SessionConfig,
    SlicerHubClient,
)


def _hub() -> HubConfig:
    return HubConfig(
        hub_endpoint="http://127.0.0.1:2018/api/hub",
        authorization_endpoint="http://127.0.0.1:2018/oauth/login",
        token_endpoint="http://127.0.0.1:2018/oauth/token",
        client_id="test-client",
        client_secret="test-secret",
    )


def _session() -> SessionConfig:
    return SessionConfig(
        topic="USER-1",
        subscriber_name="TEST-AAAAAA",
        product_name="TEST",
        product_version="1.0",
        actors=["ID"],
        events=["status-request"],
        user_name="tester",
    )


class _FakeWSMessage:
    def __init__(self, msg_type: aiohttp.WSMsgType, data: Any = None) -> None:
        self.type = msg_type
        self.data = data


class _FakeWebSocket:
    """Minimal async-iterable stand-in for aiohttp ClientWebSocketResponse."""

    def __init__(self, messages: Optional[List[_FakeWSMessage]] = None) -> None:
        self._messages = list(messages or [])
        self.closed = False
        self.close_code = None
        self.ping = AsyncMock()
        self.pong = AsyncMock()
        self.send_str = AsyncMock()
        self.close = AsyncMock(side_effect=self._close)
        self._block: Optional[asyncio.Event] = None

    def _close(self) -> None:
        self.closed = True
        if self._block is not None:
            self._block.set()

    def exception(self) -> None:
        return None

    def __aiter__(self) -> "_FakeWebSocket":
        return self

    async def __anext__(self) -> _FakeWSMessage:
        if self._messages:
            return self._messages.pop(0)
        # Block until closed/cancelled (idle path: no further frames).
        self._block = asyncio.Event()
        await self._block.wait()
        raise StopAsyncIteration


@pytest.mark.asyncio
async def test_ws_connect_uses_manual_autoping_when_idle_enabled() -> None:
    client = SlicerHubClient(
        _hub(),
        _session(),
        HubClientOptions(
            auto_reconnect=True,
            ws_idle_timeout_s=90.0,
            ws_heartbeat_s=20.0,
        ),
    )
    fake_ws = _FakeWebSocket()
    http = MagicMock()
    http.ws_connect = AsyncMock(return_value=fake_ws)

    with patch.object(client, "_get_http", AsyncMock(return_value=http)):
        with patch("hub_client.client._tune_websocket_socket"):
            await client._start_websocket("ws://127.0.0.1:2018/ws")

    kwargs = http.ws_connect.await_args.kwargs
    assert kwargs.get("autoping") is False
    assert "heartbeat" not in kwargs
    assert client._ws_watchdog_task is not None
    await client.close(hub_unsubscribe=False)


@pytest.mark.asyncio
async def test_ws_connect_forwards_aiohttp_heartbeat_when_idle_disabled() -> None:
    client = SlicerHubClient(
        _hub(),
        _session(),
        HubClientOptions(
            auto_reconnect=True,
            ws_idle_timeout_s=0.0,
            ws_heartbeat_s=20.0,
        ),
    )
    fake_ws = _FakeWebSocket()
    http = MagicMock()
    http.ws_connect = AsyncMock(return_value=fake_ws)

    with patch.object(client, "_get_http", AsyncMock(return_value=http)):
        with patch("hub_client.client._tune_websocket_socket"):
            await client._start_websocket("ws://127.0.0.1:2018/ws")

    kwargs = http.ws_connect.await_args.kwargs
    assert kwargs.get("autoping") is True
    assert kwargs.get("heartbeat") == 20.0
    assert client._ws_watchdog_task is None
    await client.close(hub_unsubscribe=False)


@pytest.mark.asyncio
async def test_idle_watchdog_requests_resubscribe() -> None:
    states: List[tuple] = []
    client = SlicerHubClient(
        _hub(),
        _session(),
        HubClientOptions(
            auto_reconnect=True,
            ws_idle_timeout_s=0.15,
            ws_heartbeat_s=0.0,
        ),
    )
    client.on_connection_state_change(lambda s, d: states.append((s, d)))

    fake_ws = _FakeWebSocket()
    http = MagicMock()
    http.ws_connect = AsyncMock(return_value=fake_ws)

    with patch.object(client, "_get_http", AsyncMock(return_value=http)):
        with patch("hub_client.client._tune_websocket_socket"):
            await client._start_websocket("ws://127.0.0.1:2018/ws")

    # Pretend we last heard from Hub a while ago (past idle limit).
    client._last_ws_recv_monotonic = time.monotonic() - 1.0

    deadline = time.monotonic() + 3.0
    while time.monotonic() < deadline:
        if client._resubscribe_requested and client._ws is None:
            break
        await asyncio.sleep(0.05)

    assert client._resubscribe_requested is True
    assert client._ws is None
    assert any(
        s == "disconnected" and (d or {}).get("reason") == "ws_idle_timeout"
        for s, d in states
    )
    await client.close(hub_unsubscribe=False)


@pytest.mark.asyncio
async def test_protocol_ping_updates_liveness_and_replies() -> None:
    client = SlicerHubClient(
        _hub(),
        _session(),
        HubClientOptions(
            auto_reconnect=True,
            ws_idle_timeout_s=90.0,
            ws_heartbeat_s=20.0,
        ),
    )
    fake_ws = _FakeWebSocket(
        [_FakeWSMessage(aiohttp.WSMsgType.PING, data=b"hub")]
    )
    http = MagicMock()
    http.ws_connect = AsyncMock(return_value=fake_ws)

    with patch.object(client, "_get_http", AsyncMock(return_value=http)):
        with patch("hub_client.client._tune_websocket_socket"):
            await client._start_websocket("ws://127.0.0.1:2018/ws")

    # Let the reader process the queued PING then block.
    await asyncio.sleep(0.05)
    fake_ws.pong.assert_awaited()
    assert client._last_ws_recv_monotonic > 0
    await client.close(hub_unsubscribe=False)


@pytest.mark.asyncio
async def test_send_failure_requests_resubscribe() -> None:
    client = SlicerHubClient(
        _hub(),
        _session(),
        HubClientOptions(auto_reconnect=True),
    )
    fake_ws = _FakeWebSocket()
    fake_ws.send_str = AsyncMock(side_effect=ConnectionError("boom"))
    client._ws = fake_ws
    client._async_loop = asyncio.get_running_loop()

    await client._safe_send_str('{"type":"pong"}', reason="pong")
    assert client._resubscribe_requested is True
