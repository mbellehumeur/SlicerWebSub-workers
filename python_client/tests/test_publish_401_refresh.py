"""Publish retries once after Hub HTTP 401 by refreshing the access token."""

from __future__ import annotations

from typing import Any, List, Optional
from unittest.mock import AsyncMock, MagicMock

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
        actors=["EC"],
        events=["status-request"],
        user_name="tester",
    )


class _FakeResponse:
    def __init__(self, status: int) -> None:
        self.status = status

    async def __aenter__(self) -> "_FakeResponse":
        return self

    async def __aexit__(self, *args: Any) -> None:
        return None


class _FakeHttp:
    def __init__(self, statuses: List[int]) -> None:
        self._statuses = list(statuses)
        self.posts: List[dict] = []

    def post(self, url: str, **kwargs: Any) -> _FakeResponse:
        # Snapshot headers so later Authorization updates do not rewrite history.
        recorded = {"url": url, **kwargs}
        headers = kwargs.get("headers")
        if isinstance(headers, dict):
            recorded["headers"] = dict(headers)
        self.posts.append(recorded)
        if not self._statuses:
            raise AssertionError("unexpected extra POST")
        return _FakeResponse(self._statuses.pop(0))


@pytest.mark.asyncio
async def test_publish_refreshes_token_on_401_and_retries() -> None:
    client = SlicerHubClient(
        _hub(),
        _session(),
        HubClientOptions(use_client_credentials=True),
    )
    client._token = "expired-token"
    http = _FakeHttp([401, 200])
    client._get_http = AsyncMock(return_value=http)  # type: ignore[method-assign]
    client._refresh_access_token_after_401 = AsyncMock(  # type: ignore[method-assign]
        side_effect=lambda: setattr(client, "_token", "fresh-token") or True
    )

    status = await client.publish(
        {
            "event": {
                "hub.topic": "USER-1",
                "hub.event": "status-update",
                "context": {"message": "hi", "level": "info"},
            }
        }
    )

    assert status == 200
    assert client._refresh_access_token_after_401.await_count == 1
    assert len(http.posts) == 2
    assert http.posts[0]["headers"]["Authorization"] == "Bearer expired-token"
    assert http.posts[1]["headers"]["Authorization"] == "Bearer fresh-token"


@pytest.mark.asyncio
async def test_publish_401_without_successful_refresh_returns_401() -> None:
    client = SlicerHubClient(
        _hub(),
        _session(),
        HubClientOptions(use_client_credentials=True),
    )
    client._token = "expired-token"
    http = _FakeHttp([401])
    client._get_http = AsyncMock(return_value=http)  # type: ignore[method-assign]
    client._refresh_access_token_after_401 = AsyncMock(return_value=False)  # type: ignore[method-assign]

    status = await client.publish(
        {
            "event": {
                "hub.topic": "USER-1",
                "hub.event": "status-update",
                "context": {"message": "hi", "level": "info"},
            }
        }
    )

    assert status == 401
    assert len(http.posts) == 1


@pytest.mark.asyncio
async def test_publish_binary_batch_refreshes_on_401() -> None:
    client = SlicerHubClient(
        _hub(),
        _session(),
        HubClientOptions(use_client_credentials=True),
    )
    client._token = "expired-token"
    http = _FakeHttp([401, 200])
    client._get_http = AsyncMock(return_value=http)  # type: ignore[method-assign]
    client._refresh_access_token_after_401 = AsyncMock(  # type: ignore[method-assign]
        side_effect=lambda: setattr(client, "_token", "fresh-token") or True
    )

    status = await client.publish_binary_batch(
        {
            "event": {
                "hub.topic": "USER-1",
                "hub.event": "dicom-send",
                "context": {
                    "files": [
                        {
                            "fileName": "seg.dcm",
                            "mimeType": "application/dicom",
                            "byteLength": 4,
                        }
                    ]
                },
            }
        },
        [b"DICM"],
    )

    assert status == 200
    assert client._refresh_access_token_after_401.await_count == 1
    assert len(http.posts) == 2
    assert http.posts[1]["headers"]["Authorization"] == "Bearer fresh-token"


@pytest.mark.asyncio
async def test_refresh_access_token_after_401_client_credentials() -> None:
    client = SlicerHubClient(
        _hub(),
        _session(),
        HubClientOptions(use_client_credentials=True),
    )
    client._token = "old"
    client._oidc_session = True
    client.authenticate = AsyncMock(  # type: ignore[method-assign]
        return_value={
            "tokens_ready": True,
            "code": "",
            "mode": "oidc",
            "user_name": "svc",
        }
    )

    # authenticate path for client_credentials sets token via side effect
    async def _auth() -> dict:
        client._token = "new-token"
        client._oidc_session = True
        return {
            "tokens_ready": True,
            "code": "",
            "mode": "oidc",
            "user_name": "svc",
        }

    client.authenticate = AsyncMock(side_effect=_auth)  # type: ignore[method-assign]

    ok = await client._refresh_access_token_after_401()
    assert ok is True
    assert client._token == "new-token"
    # Must clear oidc_session before authenticate so credentials are re-fetched.
    assert client.authenticate.await_count == 1
