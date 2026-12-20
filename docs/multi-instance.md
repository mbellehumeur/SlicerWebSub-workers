# Multi-instance product workers

Same product (e.g. `TOTALSEG`) may run on **multiple servers** (main + backup).
The hub is the shared bus; Evidence Creator (client) discovers instances via
`status-request` and pins jobs with `target.subscriber.name`.

Workers do not elect a leader. Priority is a **hint for the client default**.

## Worker environment

| Variable | Purpose |
|----------|---------|
| `WEBSUB_SUBSCRIBER_NAME` | Full stable hub subscriber name (highest precedence). |
| `WEBSUB_INSTANCE_ID` | Short id; subscribe as `{PRODUCT}-{id}` if full name unset. |
| `WEBSUB_INSTANCE_PRIORITY` | Non-negative int; **lower = preferred**. Default `100`. Main: `0`. Backup: `100`. |
| `WEBSUB_INSTANCE_ROLE` | Optional UI label: `main` / `backup` / custom. |
| `WEBSUB_INSTANCE_LABEL` | Human label (e.g. `Basel`). Default: instance id or hostname. |
| `WEBSUB_INSTANCE_LOCATION` | Optional site string if distinct from label. |
| `WEBSUB_REQUIRE_INSTANCE_TARGET` | `1`/`true`: ignore `dicom-send` / `nifti-send` without `target.subscriber.name` matching this worker. Recommended for multi-server. |

Example **main** (server A):

```bash
export WEBSUB_INSTANCE_ID=basel
export WEBSUB_INSTANCE_PRIORITY=0
export WEBSUB_INSTANCE_ROLE=main
export WEBSUB_INSTANCE_LABEL=Basel
export WEBSUB_REQUIRE_INSTANCE_TARGET=1
```

Example **backup** (server B):

```bash
export WEBSUB_INSTANCE_ID=mtl
export WEBSUB_INSTANCE_PRIORITY=100
export WEBSUB_INSTANCE_ROLE=backup
export WEBSUB_INSTANCE_LABEL=Montreal
export WEBSUB_REQUIRE_INSTANCE_TARGET=1
```

Names must be unique hub-wide for that product. Leave env unset for a single
worker with a random `PRODUCT-XXXXXX` name (legacy).

## Status payload (discovery)

On `status-request`, every online instance replies. The framework merges these
`items` into the product status response (product keys such as `job` /
`orchid_*` are kept):

| key | meaning |
|-----|---------|
| `availability` | `online` / `degraded` (product may set); busy workers that unsubscribed for a job simply do not reply |
| `subscriber_name` | Hub subscription name to pin |
| `display_name` | Label for UI |
| `location` | Optional |
| `priority` | Integer string for sorting |
| `role` | Optional `main` / `backup` |
| `instance_id` | Optional short id |

Envelope `subscriber.name` matches `subscriber_name`.

## Evidence Creator dialog contract

Implemented in the **Evidence Creator / WebSubInterface client** (not this repo).
All EC clients that ship the dialog share the **same code path**; each session
discovers and chooses independently (no hub-side arbiter).

1. On open / Refresh: publish `status-request` with `target.product.name=<PRODUCT>`
   (no subscriber target). Collect **all** replies for ~1–2s (multi-server).
2. Show an **instance picker** (label, role/priority, site, availability).
3. **Default:** among `availability=online`, pick **lowest `priority`**.
   Tie-break: remembered last `subscriber.name` (if still online), then name.
   If main is missing/busy, fall through to the next online backup.
4. User may override before Send.
5. On Send: set **both** `target.product.name` and `target.subscriber.name`.
6. Remember last `subscriber.name` per product in local prefs; reuse only if
   still present and online on the next sweep.
7. **status-update** progress lines still target the requester’s
   `subscriber.name`. **SEG result `dicom-send`** is different: workers publish
   with `target.actor=ID` (no subscriber pin) so all Image Display actors on
   the topic receive the SEG (EC dialog is an ID client). Peer workers ignore
   inbound `dicom-send` from `subscriber.actor=EC`, so topic-wide SEG publish
   does not re-trigger GPU jobs.

Product-only **inbound** sends (no `target.subscriber.name`) still fan out to
every instance — unsafe with multi-server. EC must always pin once
multi-instance is live; enable `WEBSUB_REQUIRE_INSTANCE_TARGET` on workers as
a backstop.

## Control panel

Each host still runs **one process per product**. Cross-server presence is
discovered only via hub status in the EC dialog, not the local control panel.
