#!/usr/bin/env python3
"""Warm IMPACTSeg results cache from the Hub worklist SegRoulette catalog.

Downloads IDC CT/MR series listed in ``segroulette-worklist.json``, runs
``fine-3d`` with ``ensemble=5``, and stores DICOM SEG via ``store_complete``.

Already-complete ``fine-3d-e5`` cache hits are skipped (probe SeriesInstanceUID
from the first DICOM before downloading the full series).

Examples::

    python impactseg/tools/precompute_worklist.py --idc-category ABDOMEN:CT --dry-run
    python impactseg/tools/precompute_worklist.py --idc-category ABDOMEN:CT --limit 1
    python impactseg/tools/precompute_worklist.py --idc-category ABDOMEN:CT
    python impactseg/tools/precompute_worklist.py --crdc <uuid> --crdc <uuid>
    python impactseg/tools/precompute_worklist.py --all
"""

from __future__ import annotations

import argparse
import json
import logging
import shutil
import sys
import time
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence

_SCRIPT_DIR = Path(__file__).resolve().parent
_IMPACTSEG_DIR = _SCRIPT_DIR.parent
_WORKERS_ROOT = _IMPACTSEG_DIR.parent
for _extra in (
    _IMPACTSEG_DIR,
    _WORKERS_ROOT,
    _WORKERS_ROOT / "runtime",
    _WORKERS_ROOT / "python_client" / "src",
):
    _extra_str = str(_extra)
    if _extra.is_dir() and _extra_str not in sys.path:
        sys.path.insert(0, _extra_str)

from docker_runner import (  # noqa: E402
    ensure_image,
    ensure_weights,
    run_impactseg_docker_job,
)
from result_cache import (  # noqa: E402
    SeriesKey,
    job_scratch_dir,
    lookup_complete,
    models_dir,
    store_complete,
)
from tools_runner import (  # noqa: E402
    ensure_tools_image,
    run_dicom_to_nifti,
    run_nifti_to_dicom_seg,
)

import impactseg as ims  # noqa: E402

LOGGER = logging.getLogger("IMPACTSEG.precompute")

DEFAULT_MANIFEST_URL = (
    "https://raw.githubusercontent.com/mbellehumeur/SlicerWebSub-js/"
    "main/packages/worklist/segroulette-worklist.json"
)
APPLICABLE_MODALITIES = frozenset({"CT", "MR", "MRI"})
MODEL = "fine-3d"
ENSEMBLE = 5
def _inference_options_fixed() -> Dict[str, Any]:
    """Options identical to a live Hub job with fine-3d / ensemble=5."""
    message = {
        "event": {
            "context": {
                "model": MODEL,
                "ensemble": ENSEMBLE,
            }
        }
    }
    return ims._inference_options(message)


def _cache_model_id() -> str:
    return ims._cache_model_id(MODEL, ENSEMBLE)


def _load_manifest(path: Optional[Path], url: str) -> List[Dict[str, Any]]:
    if path is not None:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
    else:
        LOGGER.info("Downloading worklist manifest: %s", url)
        with urllib.request.urlopen(url, timeout=120) as resp:
            data = json.loads(resp.read().decode("utf-8"))
    if isinstance(data, dict):
        rows = data.get("rows")
        if not isinstance(rows, list):
            raise ValueError("manifest JSON missing rows[]")
        return [r for r in rows if isinstance(r, dict)]
    if isinstance(data, list):
        return [r for r in data if isinstance(r, dict)]
    raise ValueError("manifest JSON must be a list or {rows: [...]}")


def _normalize_modality(raw: Any) -> str:
    mod = str(raw or "").strip().upper()
    if mod == "MRI":
        return "MR"
    return mod


def _select_rows(
    rows: Sequence[Dict[str, Any]],
    *,
    categories: Sequence[str],
    all_applicable: bool,
    crdcs: Optional[Sequence[str]] = None,
) -> List[Dict[str, Any]]:
    selected: List[Dict[str, Any]] = []
    seen_crdc: set[str] = set()
    cat_set = {c.strip() for c in categories if c and c.strip()}
    crdc_filter = {c.strip() for c in (crdcs or []) if c and c.strip()}
    for row in rows:
        mod = _normalize_modality(row.get("m"))
        if mod not in APPLICABLE_MODALITIES:
            continue
        crdc = str(row.get("c") or "").strip()
        if not crdc or crdc in seen_crdc:
            continue
        if crdc_filter:
            if crdc not in crdc_filter:
                continue
        else:
            cat = str(row.get("idcCategory") or "").strip()
            if not all_applicable:
                if not cat_set or cat not in cat_set:
                    continue
        seen_crdc.add(crdc)
        selected.append(row)
    if crdc_filter:
        # Preserve caller order when an explicit CRDC list was given.
        order = {c: i for i, c in enumerate(crdc_filter)}
        # Re-order by first occurrence in crdcs sequence if provided as list.
        if crdcs:
            order = {
                c.strip(): i
                for i, c in enumerate(crdcs)
                if c and c.strip()
            }
        selected.sort(key=lambda r: order.get(str(r.get("c") or "").strip(), 10**9))
    return selected


def _xml_local(tag: str) -> str:
    if "}" in tag:
        return tag.rsplit("}", 1)[-1]
    return tag


def _s3_list_keys(bucket: str, prefix: str) -> List[str]:
    """List object keys under an IDC public bucket prefix (ListObjectsV2)."""
    bucket = bucket.replace("s3://", "").split("/")[0].strip() or "idc-open-data"
    prefix = prefix.strip().lstrip("/")
    if prefix and not prefix.endswith("/"):
        prefix = prefix + "/"
    keys: List[str] = []
    token: Optional[str] = None
    while True:
        query: Dict[str, str] = {
            "list-type": "2",
            "prefix": prefix,
        }
        if token:
            query["continuation-token"] = token
        url = f"https://{bucket}.s3.amazonaws.com/?{urllib.parse.urlencode(query)}"
        with urllib.request.urlopen(url, timeout=120) as resp:
            xml_text = resp.read()
        root = ET.fromstring(xml_text)
        page_keys: List[str] = []
        is_trunc = False
        next_token: Optional[str] = None
        for el in root.iter():
            name = _xml_local(el.tag)
            if name == "Key" and el.text:
                page_keys.append(el.text)
            elif name == "IsTruncated" and el.text:
                is_trunc = el.text.strip().lower() == "true"
            elif name == "NextContinuationToken" and el.text:
                next_token = el.text
        keys.extend(page_keys)
        if not is_trunc or not next_token:
            break
        token = next_token
    dcm_keys = [k for k in keys if k.lower().endswith(".dcm")]
    return dcm_keys or keys


def _download_file(url: str, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    with urllib.request.urlopen(url, timeout=300) as resp, dest.open("wb") as out:
        shutil.copyfileobj(resp, out)


def _download_series(
    bucket: str,
    crdc: str,
    dest_dir: Path,
    *,
    keys: Optional[Sequence[str]] = None,
    only_first: bool = False,
) -> List[Path]:
    bucket = (bucket or "idc-open-data").replace("s3://", "").split("/")[0]
    crdc = crdc.strip()
    if keys is None:
        keys = _s3_list_keys(bucket, crdc)
    if not keys:
        raise RuntimeError(f"No S3 objects under s3://{bucket}/{crdc}/")
    dest_dir.mkdir(parents=True, exist_ok=True)
    saved: List[Path] = []
    for key in keys:
        name = Path(key).name or f"object-{len(saved)}.dcm"
        if not name.lower().endswith(".dcm"):
            name = f"{name}.dcm"
        url = f"https://{bucket}.s3.amazonaws.com/{urllib.parse.quote(key)}"
        dest = dest_dir / name
        _download_file(url, dest)
        saved.append(dest)
        if only_first:
            break
    return saved


def _series_key_from_dicom_dir(input_dir: Path) -> SeriesKey:
    for path in sorted(input_dir.rglob("*")):
        if not path.is_file():
            continue
        if path.name.lower().endswith((".nii", ".nii.gz")):
            continue
        try:
            import pydicom
        except ImportError as exc:
            raise RuntimeError("pydicom is required to read SeriesInstanceUID") from exc
        try:
            ds = pydicom.dcmread(str(path), stop_before_pixels=True, force=True)
        except Exception:
            continue
        series_uid = getattr(ds, "SeriesInstanceUID", None)
        if not series_uid:
            continue
        study_uid = getattr(ds, "StudyInstanceUID", None)
        return SeriesKey(
            kind="series",
            value=str(series_uid),
            study_instance_uid=str(study_uid) if study_uid else None,
        )
    raise RuntimeError(f"No SeriesInstanceUID found under {input_dir}")


def _status_print(text: str) -> None:
    LOGGER.info("%s", text)


def _check_prereqs() -> None:
    ensure_tools_image(on_status=_status_print)
    ensure_image(on_status=_status_print)
    ensure_weights(models_dir() / "impactseg", on_status=_status_print)
    # Ensemble=5 needs five fine-3d folds in the HF snapshot when present as flat apps.
    snap_root = models_dir() / "impactseg" / "hub" / "models--HCedric--IMPACTSeg"
    if snap_root.is_dir():
        snaps = list((snap_root / "snapshots").glob("*"))
        if snaps:
            fine = snaps[0] / "fine-3d"
            folds = sorted(fine.glob("fold*.safetensors")) if fine.is_dir() else []
            if folds and len(folds) < 5:
                LOGGER.warning(
                    "Only %d fine-3d fold checkpoint(s) under %s; ensemble=5 may fail",
                    len(folds),
                    fine,
                )


def _process_row(
    row: Dict[str, Any],
    *,
    dry_run: bool,
    keep_jobs: bool,
) -> Dict[str, Any]:
    crdc = str(row.get("c") or "").strip()
    bucket = str(row.get("cb") or "idc-open-data").strip() or "idc-open-data"
    category = str(row.get("idcCategory") or "").strip()
    collection = str(row.get("col") or "").strip()
    study_uid_hint = str(row.get("st") or "").strip() or None
    options = _inference_options_fixed()
    cache_model = _cache_model_id()
    started = time.monotonic()
    record: Dict[str, Any] = {
        "crdc": crdc,
        "bucket": bucket,
        "category": category,
        "collection": collection,
        "study_instance_uid_hint": study_uid_hint,
        "cache_model": cache_model,
        "status": "error",
    }

    job_dir = job_scratch_dir(ims.PRODUCT_NAME, f"precompute-{crdc[:8]}")
    input_dir = job_dir / "input"
    try:
        keys = _s3_list_keys(bucket, crdc)
        if not keys:
            raise RuntimeError("empty S3 prefix")

        # Probe first object for SeriesInstanceUID → cache skip without full download.
        probe_dir = job_dir / "probe"
        if probe_dir.exists():
            shutil.rmtree(probe_dir)
        _download_series(bucket, crdc, probe_dir, keys=keys, only_first=True)
        series_key = _series_key_from_dicom_dir(probe_dir)
        record["series_instance_uid"] = series_key.value
        if series_key.study_instance_uid:
            record["study_instance_uid"] = series_key.study_instance_uid

        hit = lookup_complete(ims.PRODUCT_NAME, series_key, cache_model, options)
        if hit is not None:
            record["status"] = "skip"
            record["cache_root"] = str(hit.root)
            record["elapsed_s"] = round(time.monotonic() - started, 1)
            LOGGER.info(
                "SKIP cache hit series=%s category=%s root=%s",
                series_key.value,
                category,
                hit.root,
            )
            return record

        if dry_run:
            record["status"] = "would_run"
            record["elapsed_s"] = round(time.monotonic() - started, 1)
            LOGGER.info(
                "DRY-RUN would process series=%s category=%s objects=%d",
                series_key.value,
                category,
                len(keys),
            )
            return record

        if input_dir.exists():
            shutil.rmtree(input_dir)
        # Reuse probe file then download the rest.
        input_dir.mkdir(parents=True)
        for src in probe_dir.iterdir():
            if src.is_file():
                dest = input_dir / src.name
                try:
                    src.replace(dest)
                except OSError:
                    shutil.copy2(src, dest)
        if len(keys) > 1:
            _download_series(bucket, crdc, input_dir, keys=keys[1:], only_first=False)

        LOGGER.info(
            "RUN series=%s category=%s files=%d model=%s",
            series_key.value,
            category,
            sum(1 for p in input_dir.rglob("*") if p.is_file()),
            cache_model,
        )
        nifti_path = run_dicom_to_nifti(
            input_dir,
            job_dir,
            on_status=_status_print,
            log_path=job_dir / "docker_tools.log",
        )
        output_dir = job_dir / "output"
        output_dir.mkdir(parents=True, exist_ok=True)
        seg_nifti = run_impactseg_docker_job(
            nifti_path,
            output_dir,
            job_dir=job_dir,
            model=MODEL,
            ensemble=ENSEMBLE,
            on_status=_status_print,
            log_path=job_dir / "docker_impactseg.log",
        )
        structures_tsv = ims._structures_tsv_for_model(MODEL)
        seg_dcm = run_nifti_to_dicom_seg(
            seg_nifti,
            input_dir,
            job_dir,
            structures_tsv=structures_tsv if structures_tsv.is_file() else None,
            algorithm_name="IMPACTSeg",
            on_status=_status_print,
            log_path=job_dir / "docker_tools.log",
        )
        root = store_complete(
            ims.PRODUCT_NAME,
            series_key,
            cache_model,
            options,
            output_files=[seg_dcm],
            publish_as="dicom-send",
        )
        record["status"] = "ok"
        record["cache_root"] = str(root)
        record["seg"] = seg_dcm.name
        record["elapsed_s"] = round(time.monotonic() - started, 1)
        LOGGER.info(
            "OK series=%s elapsed=%.1fs cache=%s",
            series_key.value,
            record["elapsed_s"],
            root,
        )
        return record
    except Exception as exc:
        record["status"] = "error"
        record["error"] = str(exc)
        record["elapsed_s"] = round(time.monotonic() - started, 1)
        LOGGER.exception("ERROR crdc=%s category=%s: %s", crdc, category, exc)
        return record
    finally:
        if not keep_jobs and job_dir.exists():
            shutil.rmtree(job_dir, ignore_errors=True)


def _write_progress(path: Path, records: Iterable[Dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        for rec in records:
            fh.write(json.dumps(rec, separators=(",", ":")) + "\n")


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Precompute IMPACTSeg fine-3d ensemble=5 into the results cache"
    )
    parser.add_argument(
        "--manifest",
        type=Path,
        default=None,
        help="Local segroulette-worklist.json (default: download from GitHub)",
    )
    parser.add_argument(
        "--manifest-url",
        default=DEFAULT_MANIFEST_URL,
        help="URL used when --manifest is omitted",
    )
    parser.add_argument(
        "--idc-category",
        action="append",
        default=[],
        help="Exact idcCategory filter (repeatable), e.g. ABDOMEN:CT",
    )
    parser.add_argument(
        "--all",
        dest="all_applicable",
        action="store_true",
        help="All CT/MR rows in the catalog (ignores --idc-category)",
    )
    parser.add_argument(
        "--crdc",
        action="append",
        default=[],
        help="Exact worklist CRDC UUID filter (repeatable); ignores --idc-category/--all",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=0,
        help="Stop after N non-skip rows (ok/error/would_run); cache hits do not count",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Probe SeriesInstanceUID and report skip/would_run without inference",
    )
    parser.add_argument(
        "--keep-jobs",
        action="store_true",
        help="Keep job scratch dirs under /var/lib/websub-workers/jobs/",
    )
    parser.add_argument(
        "--progress",
        type=Path,
        default=None,
        help="JSONL progress path (default: jobs/IMPACTSEG/precompute-progress.jsonl)",
    )
    parser.add_argument(
        "--skip-prereq-check",
        action="store_true",
        help="Do not verify Docker images / weights up front",
    )
    args = parser.parse_args(argv)

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )

    if not args.crdc and not args.all_applicable and not args.idc_category:
        parser.error("Pass --crdc, --idc-category ABDOMEN:CT (and/or others), or --all")

    if not args.skip_prereq_check and not args.dry_run:
        _check_prereqs()

    rows = _load_manifest(args.manifest, args.manifest_url)
    selected = _select_rows(
        rows,
        categories=args.idc_category,
        all_applicable=bool(args.all_applicable),
        crdcs=args.crdc,
    )
    LOGGER.info(
        "Selected %d series (catalog=%d, model=%s ensemble=%d, dry_run=%s, limit=%s)",
        len(selected),
        len(rows),
        MODEL,
        ENSEMBLE,
        args.dry_run,
        args.limit or "none",
    )
    if not selected:
        LOGGER.warning("Nothing to do")
        return 0

    from result_cache import jobs_dir

    progress_path = args.progress or (
        jobs_dir() / ims.PRODUCT_NAME / "precompute-progress.jsonl"
    )

    records: List[Dict[str, Any]] = []
    counts = {"skip": 0, "ok": 0, "would_run": 0, "error": 0}
    non_skip = 0
    for idx, row in enumerate(selected, start=1):
        LOGGER.info(
            "=== %d/%d %s %s ===",
            idx,
            len(selected),
            row.get("idcCategory"),
            row.get("c"),
        )
        rec = _process_row(row, dry_run=args.dry_run, keep_jobs=args.keep_jobs)
        records.append(rec)
        status = rec.get("status", "error")
        counts[status] = counts.get(status, 0) + 1
        _write_progress(progress_path, records)
        # --limit counts inference attempts (ok/error/would_run), not cache skips,
        # so smoke --limit 1 still runs one series after existing e5 hits.
        if status != "skip":
            non_skip += 1
            if args.limit and args.limit > 0 and non_skip >= args.limit:
                LOGGER.info("Reached --limit %d (non-skip)", args.limit)
                break

    LOGGER.info("Done counts=%s progress=%s", counts, progress_path)
    return 1 if counts.get("error") else 0


if __name__ == "__main__":
    raise SystemExit(main())
