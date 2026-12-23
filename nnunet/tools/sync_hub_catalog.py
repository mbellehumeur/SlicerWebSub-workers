#!/usr/bin/env python3
"""Refresh ``nnunet/models.json`` from the official nnU-Net hub index.

Usage (from repo root)::

    python nnunet/tools/sync_hub_catalog.py
    python nnunet/tools/sync_hub_catalog.py --index /path/to/index.json

v1 keeps single-channel official models only. Multi-channel ids are listed
under ``deferredMultiChannel`` so the worker can reject them with a clear error.
"""

from __future__ import annotations

import argparse
import json
import sys
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Mapping, Sequence, Tuple

HUB_INDEX_URL = (
    "https://huggingface.co/datasets/MIC-DKFZ/nnUNet_hub/resolve/main/index.json"
)
NNUNET_VERSION = "2.9.0"
CATALOG_PATH = Path(__file__).resolve().parents[1] / "models.json"

MRI_PREFIXES = (
    "mr",
    "t1",
    "t2",
    "flair",
    "adc",
    "dwi",
    "pd",
    "swi",
    "cine",
    "dce",
    "dixon",
    "ssfp",
    "ir",
    "mra",
    "mre",
)


def _load_index(path: Path | None) -> dict:
    if path is not None:
        return json.loads(path.read_text(encoding="utf-8"))
    with urllib.request.urlopen(HUB_INDEX_URL, timeout=60) as resp:
        return json.loads(resp.read().decode("utf-8"))


def _channel_count(dataset: Mapping[str, Any]) -> int:
    return len(dataset.get("channel_names") or {})


def _modalities(dataset: Mapping[str, Any]) -> List[str]:
    recorded = dataset.get("imaging_modality") or {}
    names: List[str] = []
    if recorded:
        for value in recorded.values():
            if isinstance(value, list):
                names.extend(str(v) for v in value)
            else:
                names.append(str(value))
    else:
        names.extend(str(v) for v in (dataset.get("channel_names") or {}).values())
    out: List[str] = []
    for raw in names:
        token = raw.strip().lower().replace("reg_", "")
        if token.startswith("ce") and token != "ce":
            token = token[2:]
        mapped = ""
        if token.startswith("ct") or token == "cbct" or token == "nonct":
            mapped = "CT"
        elif token.startswith("pet") or token == "pt":
            mapped = "PT"
        elif token.startswith(MRI_PREFIXES) or token in {"mri", "mr"}:
            mapped = "MR"
        elif "ct" in token and "mr" in token:
            for item in ("CT", "MR"):
                if item not in out:
                    out.append(item)
            continue
        elif "/" in token:
            for part in token.split("/"):
                mapped_part = _modalities({"channel_names": {"0": part}})
                for item in mapped_part:
                    if item not in out:
                        out.append(item)
            continue
        if mapped and mapped not in out:
            out.append(mapped)
    return out or ["CT"]


def _label_index(value: Any) -> int:
    if isinstance(value, (list, tuple)):
        return int(value[0])
    return int(value)


def _segments(dataset: Mapping[str, Any]) -> Tuple[List[str], List[Dict[str, Any]]]:
    labels = dataset.get("labels") or {}
    values = dataset.get("label_values") or {}
    rows: List[Tuple[int, str, str]] = []
    for key, raw in values.items():
        index = _label_index(raw)
        if index <= 0:
            continue
        name = str(labels.get(key) or key)
        rows.append((index, name, str(key)))
    rows.sort(key=lambda item: item[0])
    segments = [name for _index, name, _key in rows]
    label_rows = [
        {"index": index, "name": name, "key": key} for index, name, key in rows
    ]
    return segments, label_rows


def _label_title(short_name: str) -> str:
    return short_name.replace("-", " ")


def _model_records(index: Mapping[str, Any]) -> Dict[str, dict]:
    models = index.get("models") or []
    out: Dict[str, dict] = {}
    if isinstance(models, dict):
        iterable = models.values()
    else:
        iterable = models
    for entry in iterable:
        if not isinstance(entry, dict):
            continue
        dataset = str(entry.get("dataset") or "").strip()
        if dataset:
            out[dataset] = entry
    return out


def build_catalog(index: Mapping[str, Any]) -> dict:
    datasets = index.get("datasets") or {}
    records = _model_records(index)
    catalog: List[dict] = []
    deferred: List[str] = []
    for short_name in sorted(datasets):
        dataset = datasets[short_name]
        if not isinstance(dataset, dict):
            continue
        record = records.get(short_name) or {}
        if _channel_count(dataset) != 1:
            deferred.append(short_name)
            continue
        if record.get("needs_external_trainer"):
            deferred.append(short_name)
            continue
        segments, label_rows = _segments(dataset)
        description = str(dataset.get("description") or "").strip()
        first = description.split(". ")[0].strip()
        if first and not first.endswith("."):
            first += "."
        catalog.append(
            {
                "id": short_name,
                "name": short_name,
                "label": _label_title(short_name),
                "description": first or description or short_name,
                "modalities": _modalities(dataset),
                "channel": str(
                    next(iter((dataset.get("channel_names") or {}).values()), "")
                ),
                "category": "Segmentation",
                "segments": segments,
                "labels": label_rows,
                "weightsLicense": str(
                    record.get("weights_license") or dataset.get("license") or ""
                ),
                "dataLicense": str(dataset.get("license") or ""),
                "repoId": str(
                    record.get("repo_id")
                    or ((dataset.get("models") or [""])[0])
                ),
                "revision": str(record.get("revision") or ""),
                "nnunetDataset": str(record.get("nnunet_dataset") or ""),
                "regionBased": bool(dataset.get("region_based")),
                "fileEnding": str(dataset.get("file_ending") or ".nii.gz"),
            }
        )
    return {
        "version": 1,
        "source": "https://github.com/MIC-DKFZ/nnUNet",
        "hubIndex": "MIC-DKFZ/nnUNet_hub",
        "hubIndexGenerated": str(index.get("generated") or ""),
        "nnunetv2": NNUNET_VERSION,
        "models": catalog,
        "deferredMultiChannel": deferred,
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--index", type=Path, help="Local hub index.json")
    parser.add_argument(
        "--out",
        type=Path,
        default=CATALOG_PATH,
        help=f"Output catalog (default {CATALOG_PATH})",
    )
    args = parser.parse_args(argv)
    catalog = build_catalog(_load_index(args.index))
    missing = [
        entry["id"]
        for entry in catalog["models"]
        if not entry.get("revision") or not entry.get("repoId")
    ]
    if missing:
        raise SystemExit(f"hub index missing revision/repo for: {', '.join(missing)}")
    args.out.write_text(json.dumps(catalog, indent=2) + "\n", encoding="utf-8")
    print(
        f"wrote {args.out} models={len(catalog['models'])} "
        f"deferred={len(catalog['deferredMultiChannel'])} "
        f"generated={catalog['hubIndexGenerated']}"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
