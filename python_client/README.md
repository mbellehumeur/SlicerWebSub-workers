# python_client

Hub Python client (`HubClient`, `SlicerHubClient`, event-name helpers).

Vendored into **SlicerWebSub-workers** from
[SlicerWebSub `WebSubInterface/python_client`](https://github.com/mbellehumeur/SlicerWebSub/tree/main/WebSubInterface/python_client).

## Install

From the workers repo root:

```bash
pip install -e ./python_client
# or: pip install -r requirements.txt
```

## Live smokes

Shared hub / client / service-provider smokes live under [`../Testing`](../Testing/README.md):

```bash
# terminal A
cd hub && python hub.py --port 2018

# terminal B
cd WebSubInterface
python Testing/Python/run_live_smokes.py
```

## WebSocket liveness

The Hub already keepalives (protocol WS PING ~every 20s). This client detects
when those frames **stop arriving** on a blackholed TCP socket and forces
resubscribe when `auto_reconnect=True`:

| `HubClientOptions` | Default | Role |
|--------------------|---------|------|
| `ws_idle_timeout_s` | `90` | Resubscribe if no inbound WS frame for this long (`0` disables) |
| `ws_heartbeat_s` | `20` | Client probe: manual WS PING while idle watchdog is on; aiohttp `heartbeat=` when idle is off |
| `tcp_keepalive` | `True` | OS TCP keepalive on the WS socket |

Workers inherit these defaults via `HubClientOptions(auto_reconnect=True, ...)`.

## dataType tokens

Wire `hub.event` names are always lowercase (`status-request`). Prefer lowercase
`context.dataType` tokens too (`status`, `dicom`, `livescene`). Uppercase aliases
(`STATUS`) still work: `request_event_for` / `build_hub_request_event` /
`send_hub_request_response` normalize via `normalize_data_type`.

## Minimal example (local hub)

```python
import asyncio
from hub_client import (
    HubClientOptions,
    HubConfig,
    SessionConfig,
    SlicerHubClient,
    generate_subscriber_name,
    hub_event_name,
)

HUB = HubConfig(
    hub_endpoint="http://127.0.0.1:2018/api/hub",
    authorization_endpoint="http://127.0.0.1:2018/oauth/login",
    token_endpoint="http://127.0.0.1:2018/oauth/token",
    client_id="130c3d9c-4157-4dd1-aa1d-slicer",
    client_secret="client_secret_3d_Slicer",  # public mock-OAuth placeholder
)


async def main() -> None:
    session = SessionConfig(
        topic="USER-1",
        subscriber_name=generate_subscriber_name("DEMO"),
        product_name="DEMO",
        product_version="1.0",
        actors=["ID"],
        events=["imagingstudy-open", "imagingstudy-close"],
        user_name="demo-user",
    )
    client = SlicerHubClient(
        HUB,
        session,
        HubClientOptions(auto_reconnect=True),
    )
    await client.connect()
    print(f"listening as {client.subscriber_name} on {client.topic}")
    try:
        while True:
            msg = await client.message_queue.get()
            print("event:", hub_event_name(msg), "id:", msg.get("id"))
    finally:
        await client.close(hub_unsubscribe=True)


if __name__ == "__main__":
    asyncio.run(main())
```
