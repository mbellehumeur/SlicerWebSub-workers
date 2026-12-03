"""Unit tests for multi-instance env / status helpers in worker.py."""

from __future__ import annotations

import os
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import worker  # noqa: E402


@pytest.fixture(autouse=True)
def _clear_instance_env(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in (
        "WEBSUB_SUBSCRIBER_NAME",
        "WEBSUB_INSTANCE_ID",
        "WEBSUB_INSTANCE_PRIORITY",
        "WEBSUB_INSTANCE_ROLE",
        "WEBSUB_INSTANCE_LABEL",
        "WEBSUB_INSTANCE_LOCATION",
        "WEBSUB_REQUIRE_INSTANCE_TARGET",
    ):
        monkeypatch.delenv(name, raising=False)


def test_resolve_subscriber_from_instance_id(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("WEBSUB_INSTANCE_ID", "basel")
    name, instance_id = worker.resolve_subscriber_name("TOTALSEG")
    assert name == "TOTALSEG-basel"
    assert instance_id == "basel"


def test_resolve_subscriber_full_name_wins(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("WEBSUB_SUBSCRIBER_NAME", "Custom-Name")
    monkeypatch.setenv("WEBSUB_INSTANCE_ID", "basel")
    name, instance_id = worker.resolve_subscriber_name("TOTALSEG")
    assert name == "Custom-Name"
    assert instance_id == "basel"


def test_apply_instance_env_priority_and_require(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("WEBSUB_INSTANCE_ID", "mtl")
    monkeypatch.setenv("WEBSUB_INSTANCE_PRIORITY", "0")
    monkeypatch.setenv("WEBSUB_INSTANCE_ROLE", "main")
    monkeypatch.setenv("WEBSUB_INSTANCE_LABEL", "Montreal")
    monkeypatch.setenv("WEBSUB_REQUIRE_INSTANCE_TARGET", "1")
    cfg = worker.apply_instance_env(
        worker.ServiceProviderConfig(product_name="TOTALSEG")
    )
    assert cfg.subscriber_name == "TOTALSEG-mtl"
    assert cfg.instance_priority == 0
    assert cfg.instance_role == "main"
    assert cfg.instance_label == "Montreal"
    assert cfg.require_instance_target is True


def test_enrich_status_merges_identity_keeps_product_keys() -> None:
    cfg = worker.ServiceProviderConfig(
        product_name="TOTALSEG",
        subscriber_name="TOTALSEG-basel",
        instance_id="basel",
        instance_priority=0,
        instance_role="main",
        instance_label="Basel",
        instance_location="Basel, Switzerland",
    )
    client = SimpleNamespace(subscriber_name="TOTALSEG-basel")
    ctx = SimpleNamespace(client=client, config=cfg)
    payload: Dict[str, Any] = {
        "source": "status",
        "product": "TOTALSEG",
        "items": [
            {"key": "availability", "value": "online"},
            {"key": "job", "value": "running"},
        ],
    }
    out = worker.enrich_status_with_instance(ctx, payload)  # type: ignore[arg-type]
    by_key = {i["key"]: i["value"] for i in out["items"]}
    assert by_key["subscriber_name"] == "TOTALSEG-basel"
    assert by_key["priority"] == "0"
    assert by_key["display_name"] == "Basel"
    assert by_key["role"] == "main"
    assert by_key["job"] == "running"
    assert by_key["availability"] == "online"


def test_message_targets_this_subscriber() -> None:
    assert worker._message_targets_this_subscriber({}, "A")
    assert worker._message_targets_this_subscriber(
        {"target.subscriber.name": "*"}, "A"
    )
    assert worker._message_targets_this_subscriber(
        {"target.subscriber.name": "a"}, "A"
    )
    assert not worker._message_targets_this_subscriber(
        {"target.subscriber.name": "B"}, "A"
    )
