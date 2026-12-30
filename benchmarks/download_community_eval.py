"""Download and cache public community benchmark artifacts for ScrollFoliate v6.0 H2H evaluation.

ALL downloaded external datasets, reference scripts, and competitor outputs are stored
STRICTLY under ``/Users/yigitkucuk/Documents/marrow/.vesuvius-cache/community_eval/``
(never inside the repository or any tracked directory).

Compliance:
- Verifies non-reserved z-range via ``recto_snap._standalone_io.assert_crop_allowed``
  before downloading any eligible Grand Prize scroll ink dataset (``PHerc1447``
  ``w058``/``w060`` live in ``z=11000..14500 < 16198``).
- ZERO ink data from any reserved z-third is downloaded.
- ``broekzak/herculex_sheets`` is NOT bulk-downloaded (441 GB); only ``segment.json``
  and ``tifxyz/meta.json`` metadata (~50 KB total) plus range-request URLs are cached.
- Idempotent & resumable via atomic ``.part`` writes and SHA-256 verification.

Usage:
    /Users/yigitkucuk/Documents/marrow/.vesuvius-cache/venv/bin/python \
        benchmarks/download_community_eval.py [--skip-sheetwalk-paris4] [--skip-p1447-layers]
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import sys
import tarfile
import time
import urllib.parse
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import requests
from huggingface_hub import HfApi, hf_hub_download

TRACK_ROOT = Path(__file__).resolve().parents[1]
if str(TRACK_ROOT) not in sys.path:
    sys.path.insert(0, str(TRACK_ROOT))

from recto_snap._standalone_io import assert_crop_allowed  # noqa: E402

CACHE_ROOT = Path("/Users/yigitkucuk/Documents/marrow/.vesuvius-cache/community_eval")
S3_BUCKET = "https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com"
SHEETWALK_REL = "https://github.com/musicowololo-source/sheetwalk/releases/download/scrolls-1.1.0"
SPIRAFOLIA_RAW = "https://raw.githubusercontent.com/saksham-loonker/SpiraFolia/main"
KOLLEMA_REL = "https://github.com/AndreasHad04/kollema/releases/download/v1.2"
KOLLEMA_RAW = "https://raw.githubusercontent.com/AndreasHad04/kollema/main"
HF_SPIRAL_API = "https://huggingface.co/api/buckets/scrollprize/datasets/tree/spiral"
HF_SPIRAL_DL = "https://huggingface.co/buckets/scrollprize/datasets/resolve/spiral"

SPIRAL_P4_PREFIX = "PHercParis4/representations/spiral/20260411134726-spiral-dataset-20261019084150"
P4_INK3D_ZARR = "PHercParis4/representations/predictions/ink-3d/20260411134726-ink3d-20260428123845-v3-78k-fullsup.zarr/"
P4_HAND_SEGMENTS = [
    "20230702185753",
    "20230929220926",
    "20231005123336",
    "20231007101619",
    "20231012184424",
    "20231016151002",
    "20231022170901",
    "20231031143852",
    "20231106155351",
    "20231210121321",
    "20231221180251",
    "20260602204401-5753_-7",
    "20260602225659-5753_0",
    "20260602230115-20230702185753_v14",
    "20260603005223-5753_-1",
    "20260603024952-5753_-2",
    "20260603042357-5753_-3",
    "20260603145540-5753_-4",
    "20260603185441-5753_-6",
    "20260603190005-5753_-5",
    "20260603193311-5753_-1_copy",
    "20260603222816-20231005123336_v2_flatboi",
    "20260604223808-20231210121321_v8",
    "20260623141135-w046-052_jordi",
    "20260623141649-w053-058_jordi",
]

ARGUS_V3_SHA256 = "2d887d2bffaadcefae1507bea269e04e1e79c47a6320cce6071d701b4089bbe3"


def _session() -> requests.Session:
    s = requests.Session()
    s.headers["User-Agent"] = "ScrollFoliate-v6-CommunityEval/1.0"
    return s


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _download_url(
    url: str,
    dest: Path,
    *,
    session: requests.Session | None = None,
    expected_sha256: str | None = None,
    timeout: int = 120,
    min_bytes: int = 1,
) -> dict[str, Any]:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size >= min_bytes:
        if expected_sha256:
            got = _sha256_file(dest)
            if got == expected_sha256:
                return {"path": str(dest), "bytes": dest.stat().st_size, "status": "cached", "sha256_ok": True}
        else:
            return {"path": str(dest), "bytes": dest.stat().st_size, "status": "cached"}

    s = session or _session()
    tmp = dest.with_name(f".{dest.name}.{os.getpid()}.part")
    for attempt in range(3):
        try:
            with s.get(url, stream=True, timeout=timeout, allow_redirects=True) as r:
                if r.status_code != 200:
                    return {"path": str(dest), "url": url, "status": f"http_{r.status_code}", "bytes": 0}
                with tmp.open("wb") as f:
                    for chunk in r.iter_content(chunk_size=1 << 20):
                        if chunk:
                            f.write(chunk)
            tmp.replace(dest)
            size = dest.stat().st_size
            info: dict[str, Any] = {"path": str(dest), "bytes": size, "status": "downloaded"}
            if expected_sha256:
                got = _sha256_file(dest)
                info["sha256"] = got
                info["sha256_ok"] = got == expected_sha256
                if not info["sha256_ok"]:
                    info["expected_sha256"] = expected_sha256
            return info
        except Exception as exc:
            if tmp.exists():
                tmp.unlink(missing_ok=True)
            if attempt == 2:
                return {"path": str(dest), "url": url, "status": f"error:{exc}", "bytes": 0}
            time.sleep(1.5 * (attempt + 1))
    return {"path": str(dest), "url": url, "status": "error:exhausted", "bytes": 0}


def _s3_list(prefix: str, *, delimiter: str = "/", session: requests.Session | None = None) -> tuple[list[str], list[str]]:
    s = session or _session()
    keys: list[str] = []
    prefixes: list[str] = []
    token: str | None = None
    while True:
        params = f"list-type=2&prefix={urllib.parse.quote(prefix, safe='/')}"
        if delimiter:
            params += f"&delimiter={urllib.parse.quote(delimiter, safe='')}"
        if token:
            params += f"&continuation-token={urllib.parse.quote(token, safe='')}"
        r = s.get(f"{S3_BUCKET}/?{params}", timeout=30)
        r.raise_for_status()
        txt = r.text
        keys.extend(k for k in re.findall(r"<Key>([^<]+)</Key>", txt) if k != prefix)
        prefixes.extend(p for p in re.findall(r"<Prefix>([^<]+)</Prefix>", txt) if p != prefix)
        m = re.search(r"<NextContinuationToken>([^<]+)</NextContinuationToken>", txt)
        if m and "<IsTruncated>true</IsTruncated>" in txt:
            token = m.group(1)
        else:
            break
    return keys, prefixes


def _parse_sha256sums(path: Path) -> dict[str, str]:
    sums: dict[str, str] = {}
    if not path.exists():
        return sums
    for line in path.read_text().splitlines():
        parts = line.strip().split()
        if len(parts) >= 2:
            sums[parts[1].lstrip("*")] = parts[0]
    return sums


def _dir_size_bytes(path: Path) -> int:
    if not path.exists():
        return 0
    if path.is_file():
        return path.stat().st_size
    total = 0
    for root, _, files in os.walk(path):
        for fn in files:
            try:
                total += (Path(root) / fn).stat().st_size
            except OSError:
                pass
    return total


def _extract_zip(zip_path: Path, out_dir: Path) -> int:
    if out_dir.exists() and any(out_dir.iterdir()):
        return sum(1 for _ in out_dir.rglob("*") if _.is_file())
    out_dir.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zip_path, "r") as zf:
        zf.extractall(out_dir)
    return sum(1 for _ in out_dir.rglob("*") if _.is_file())


def _extract_tar_xz(tar_path: Path, marker_dir: Path, extract_root: Path) -> dict[str, Any]:
    if marker_dir.exists() and any(marker_dir.iterdir()):
        return {"status": "already_extracted", "dir": str(marker_dir)}
    extract_root.mkdir(parents=True, exist_ok=True)
    with tarfile.open(tar_path, "r:xz") as tf:
        tf.extractall(extract_root, filter="data")
    return {"status": "extracted", "dir": str(marker_dir)}


def fetch_refs(sess: requests.Session) -> dict[str, Any]:
    """Ensure exact community scoring scripts and docs are cached under refs/."""
    ref_files = {
        "spirafolia/bench/surfaces.py": f"{SPIRAFOLIA_RAW}/bench/surfaces.py",
        "spirafolia/bench/bench.py": f"{SPIRAFOLIA_RAW}/bench/bench.py",
        "spirafolia/bench/winding.py": f"{SPIRAFOLIA_RAW}/bench/winding.py",
        "spirafolia/bench/papyrus.py": f"{SPIRAFOLIA_RAW}/bench/papyrus.py",
        "spirafolia/bench/ink.py": f"{SPIRAFOLIA_RAW}/bench/ink.py",
        "spirafolia/bench/results.csv": f"{SPIRAFOLIA_RAW}/bench/results.csv",
        "spirafolia/bench/windows.json": f"{SPIRAFOLIA_RAW}/bench/windows.json",
        "spirafolia/bench/PHerc0139_axis_9um.json": f"{SPIRAFOLIA_RAW}/bench/PHerc0139_axis_9um.json",
        "spirafolia/bench/scores_0.5/surfaces_PHerc0139_foliation_0.5.0.json": f"{SPIRAFOLIA_RAW}/bench/scores_0.5/surfaces_PHerc0139_foliation_0.5.0.json",
        "spirafolia/bench/scores_0.5/surfaces_PHerc0139_published.json": f"{SPIRAFOLIA_RAW}/bench/scores_0.5/surfaces_PHerc0139_published.json",
        "spirafolia/bench/scores_0.5/surfaces_PHerc0139_sheetwalk.json": f"{SPIRAFOLIA_RAW}/bench/scores_0.5/surfaces_PHerc0139_sheetwalk.json",
        "spirafolia/bench/scores_0.5/surfaces_PHerc0139_turncount_run.json": f"{SPIRAFOLIA_RAW}/bench/scores_0.5/surfaces_PHerc0139_turncount_run.json",
        "spirafolia/bench/scores_0.5/surfaces_paris4_z13824_foliation.json": f"{SPIRAFOLIA_RAW}/bench/scores_0.5/surfaces_paris4_z13824_foliation.json",
        "spirafolia/bench/scores_0.5/surfaces_paris4_z13824_published.json": f"{SPIRAFOLIA_RAW}/bench/scores_0.5/surfaces_paris4_z13824_published.json",
        "spirafolia/bench/scores_0.5/surfaces_paris4_z15232_all.json": f"{SPIRAFOLIA_RAW}/bench/scores_0.5/surfaces_paris4_z15232_all.json",
        "sheetwalk/bench/surfaces.py": "https://raw.githubusercontent.com/musicowololo-source/sheetwalk/main/bench/surfaces.py",
        "sheetwalk/bench/certify.py": "https://raw.githubusercontent.com/musicowololo-source/sheetwalk/main/bench/certify.py",
        "sheetwalk/bench/traced.py": "https://raw.githubusercontent.com/musicowololo-source/sheetwalk/main/bench/traced.py",
        "sheetwalk/bench/rows.py": "https://raw.githubusercontent.com/musicowololo-source/sheetwalk/main/bench/rows.py",
        "sheetwalk/bench/atlas.py": "https://raw.githubusercontent.com/musicowololo-source/sheetwalk/main/bench/atlas.py",
        "sheetwalk/bench/segments.py": "https://raw.githubusercontent.com/musicowololo-source/sheetwalk/main/bench/segments.py",
        "sheetwalk/bench/herculex.py": "https://raw.githubusercontent.com/musicowololo-source/sheetwalk/main/bench/herculex.py",
        "sheetwalk/bench/counts.py": "https://raw.githubusercontent.com/musicowololo-source/sheetwalk/main/bench/counts.py",
        "sheetwalk/bench/ink_labels.py": "https://raw.githubusercontent.com/musicowololo-source/sheetwalk/main/bench/ink_labels.py",
        "sheetwalk/bench/ink_lines.py": "https://raw.githubusercontent.com/musicowololo-source/sheetwalk/main/bench/ink_lines.py",
        "sheetwalk/bench/ink_rows.py": "https://raw.githubusercontent.com/musicowololo-source/sheetwalk/main/bench/ink_rows.py",
        "sheetwalk/bench/confidence.py": "https://raw.githubusercontent.com/musicowololo-source/sheetwalk/main/bench/confidence.py",
        "sheetwalk/scrolls.json": "https://raw.githubusercontent.com/musicowololo-source/sheetwalk/main/sheetwalk/scrolls.json",
        "sheetwalk/docs/how_right.md": "https://raw.githubusercontent.com/musicowololo-source/sheetwalk/main/docs/how_right.md",
        "sheetwalk/docs/drift.md": "https://raw.githubusercontent.com/musicowololo-source/sheetwalk/main/docs/drift.md",
        "sheetwalk/docs/windings.csv": "https://raw.githubusercontent.com/musicowololo-source/sheetwalk/main/docs/windings.csv",
        "turncount/eval/score_surfaces.py": "https://raw.githubusercontent.com/YKZidan/turncount/main/eval/score_surfaces.py",
        "kollema/exam.py": f"{KOLLEMA_RAW}/exam.py",
        "kollema/exam_reference.json": f"{KOLLEMA_RAW}/exam_reference.json",
        "kollema/EXAM.md": f"{KOLLEMA_RAW}/EXAM.md",
        "kollema/counted.csv": f"{KOLLEMA_RAW}/counted.csv",
        "kollema/reserved.csv": f"{KOLLEMA_RAW}/reserved.csv",
        "kollema/volumes.csv": f"{KOLLEMA_RAW}/volumes.csv",
    }
    ok = 0
    for rel, url in ref_files.items():
        res = _download_url(url, CACHE_ROOT / "refs" / rel, session=sess, timeout=30)
        if res["status"] in ("cached", "downloaded"):
            ok += 1
    return {"fetched_or_cached": ok, "total": len(ref_files), "bytes": _dir_size_bytes(CACHE_ROOT / "refs")}


def fetch_spirafolia(sess: requests.Session) -> dict[str, Any]:
    """Download SpiraFolia 0.5.0 published surface archives for PHerc0139 & PHercParis4 unseen heights."""
    base = CACHE_ROOT / "spirafolia"
    items = [
        ("foliation-0.5.0-PHerc0139-z3072-7936", "PHerc0139-z3072-7936"),
        ("foliation-0.5.0-PHercParis4-z13824-14592", "PHercParis4-z13824-14592"),
        ("foliation-0.5.0-PHercParis4-z15232-16000", "PHercParis4-z15232-16000"),
    ]
    out: dict[str, Any] = {}
    for stem, sub in items:
        zres = _download_url(f"{SPIRAFOLIA_RAW}/outputs/{stem}.zip", base / f"{stem}.zip", session=sess, timeout=180)
        rres = _download_url(
            f"{SPIRAFOLIA_RAW}/outputs/{stem}.README.txt", base / f"{stem}.README.txt", session=sess, timeout=30
        )
        n_files = 0
        if zres["status"] in ("cached", "downloaded"):
            n_files = _extract_zip(base / f"{stem}.zip", base / sub)
        out[sub] = {"zip": zres, "readme": rres, "extracted_files": n_files}
    out["total_bytes"] = _dir_size_bytes(base)
    return out


def fetch_sheetwalk(sess: requests.Session, *, include_paris4: bool = True, extract: bool = True) -> dict[str, Any]:
    """Download sheetwalk 1.1.0 release archives (PHerc0139, PHercParis4, PHerc0332, PHerc1451)."""
    base = CACHE_ROOT / "sheetwalk"
    archives_dir = base / "archives"
    archives_dir.mkdir(parents=True, exist_ok=True)
    sums_res = _download_url(f"{SHEETWALK_REL}/SHA256SUMS", base / "SHA256SUMS", session=sess, timeout=30)
    sums = _parse_sha256sums(base / "SHA256SUMS")

    targets = [
        ("PHerc0139-windings.tar.xz", "PHerc0139/windings"),
        ("PHerc0139-count.tar.xz", "PHerc0139/umbilicus.json"),
        ("PHerc0332-windings.tar.xz", "PHerc0332/windings"),
        ("PHerc1451-windings.tar.xz", "PHerc1451/windings"),
    ]
    if include_paris4:
        targets.append(("PHercParis4-windings.tar.xz", "PHercParis4/windings"))

    out: dict[str, Any] = {"sha256sums": sums_res, "archives": {}}
    for fn, marker in targets:
        sha = sums.get(fn)
        res = _download_url(
            f"{SHEETWALK_REL}/{fn}",
            archives_dir / fn,
            session=sess,
            expected_sha256=sha,
            timeout=600,
        )
        if extract and res["status"] in ("cached", "downloaded"):
            scroll = fn.split("-", 1)[0]
            mk = base / marker
            if marker.endswith(".json"):
                if not mk.exists():
                    with tarfile.open(archives_dir / fn, "r:xz") as tf:
                        tf.extractall(base, filter="data")
                    res["extract"] = "extracted"
                else:
                    res["extract"] = "already_extracted"
            else:
                res["extract"] = _extract_tar_xz(archives_dir / fn, mk, base)["status"]
            res["scroll"] = scroll
        out["archives"][fn] = res
    out["total_bytes"] = _dir_size_bytes(base)
    return out


def fetch_pherc0139_traces(sess: requests.Session) -> dict[str, Any]:
    """Download PHerc0139 team traces w023..w059 (leaving out w041..w046 metadata noted per SpiraFolia)."""
    base = CACHE_ROOT / "traces" / "PHerc0139"
    base.mkdir(parents=True, exist_ok=True)
    _, seg_prefixes = _s3_list("PHerc0139/segments/", delimiter="/", session=sess)
    selected: list[tuple[str, str]] = []
    for sp in sorted(seg_prefixes):
        name = sp.rstrip("/").rsplit("/", 1)[-1]
        m = re.search(r"__w(\d+)_|-w(\d+)_", name)
        if not m:
            continue
        w = int(m.group(1) or m.group(2))
        if not (23 <= w <= 59):
            continue
        _, mesh_prefs = _s3_list(f"{sp}mesh/", delimiter="/", session=sess)
        match = [mp for mp in mesh_prefs if "20250728140407" in mp and mp.rstrip("/").endswith(".tifxyz")]
        if not match:
            continue
        selected.append((name, match[0]))

    def _get_one(item: tuple[str, str]) -> dict[str, Any]:
        name, mp = item
        s = _session()
        out_dir = base / name
        res_files = {}
        for fn in ("x.tif", "y.tif", "z.tif", "meta.json"):
            res_files[fn] = _download_url(f"{S3_BUCKET}/{mp}{fn}", out_dir / fn, session=s, timeout=90)["status"]
        return {"segment": name, "s3_prefix": mp, "files": res_files}

    with ThreadPoolExecutor(max_workers=6) as ex:
        records = list(ex.map(_get_one, selected))
    return {"segments": len(records), "records": records, "bytes": _dir_size_bytes(base)}


def fetch_phercparis4_gt(sess: requests.Session, *, fetch_segments: bool = True, max_patches: int = 250) -> dict[str, Any]:
    """Download PHercParis4 public ground truth JSONs, eval_fibers, verified_patches metadata/subset, and hand segments."""
    base = CACHE_ROOT / "paris4"
    base.mkdir(parents=True, exist_ok=True)
    jsons = {}
    for fn in ("relative_windings.json", "same_windings.json", "abs_winding.json", "umbilicus.json"):
        jsons[fn] = _download_url(f"{S3_BUCKET}/{SPIRAL_P4_PREFIX}/{fn}", base / fn, session=sess, timeout=60)

    # eval_fibers (all JSONs)
    fiber_keys, _ = _s3_list(f"{SPIRAL_P4_PREFIX}/eval_fibers/", delimiter="/", session=sess)
    fiber_keys = [k for k in fiber_keys if k.endswith(".json")]
    fibers_dir = base / "eval_fibers"
    fibers_dir.mkdir(parents=True, exist_ok=True)

    def _get_fiber(key: str) -> str:
        return _download_url(f"{S3_BUCKET}/{key}", fibers_dir / Path(key).name, session=_session(), timeout=45)["status"]

    with ThreadPoolExecutor(max_workers=12) as ex:
        fiber_statuses = list(ex.map(_get_fiber, fiber_keys))

    # verified_patches: save full prefix index + download meta.json + capped mesh subset (deterministic stride)
    _, patch_prefs = _s3_list(f"{SPIRAL_P4_PREFIX}/verified_patches/", delimiter="/", session=sess)
    patch_prefs = sorted(patch_prefs)
    (base / "verified_patches_index.json").write_text(json.dumps(patch_prefs, indent=1))
    stride = max(1, len(patch_prefs) // max(1, max_patches))
    sampled_prefs = patch_prefs[::stride][:max_patches]
    vp_dir = base / "verified_patches"
    vp_dir.mkdir(parents=True, exist_ok=True)

    def _get_patch(pref: str) -> str:
        name = pref.rstrip("/").rsplit("/", 1)[-1]
        s = _session()
        st = "ok"
        for fn in ("meta.json", "x.tif", "y.tif", "z.tif"):
            r = _download_url(f"{S3_BUCKET}/{pref}{fn}", vp_dir / name / fn, session=s, timeout=45)
            if r["status"] not in ("cached", "downloaded"):
                st = r["status"]
        return st

    with ThreadPoolExecutor(max_workers=12) as ex:
        vp_statuses = list(ex.map(_get_patch, sampled_prefs))

    # Hand-made segments for exact SpiraFolia Paris4 scoring
    seg_records: list[dict[str, Any]] = []
    if fetch_segments:
        seg_dir = base / "hand_segments"
        seg_dir.mkdir(parents=True, exist_ok=True)

        def _get_seg(h: str) -> dict[str, Any]:
            s = _session()
            p_base = f"PHercParis4/segments/{h}/mesh/{h[:14]}-on-20260411134726-2.4um.tifxyz"
            st = {}
            for fn in ("meta.json", "x.tif", "y.tif", "z.tif"):
                st[fn] = _download_url(f"{S3_BUCKET}/{p_base}/{fn}", seg_dir / h / fn, session=s, timeout=90)["status"]
            return {"segment": h, "files": st}

        with ThreadPoolExecutor(max_workers=6) as ex:
            seg_records = list(ex.map(_get_seg, P4_HAND_SEGMENTS))

    # Cache metadata of published 3D ink map (do NOT mirror multi-GB zarr)
    ink_meta = _download_url(f"{S3_BUCKET}/{P4_INK3D_ZARR}.zattrs", base / "ink3d_zattrs.json", session=sess, timeout=30)
    (base / "ink3d_ref.json").write_text(
        json.dumps({"s3_prefix": P4_INK3D_ZARR, "zattrs_cached": ink_meta["status"]}, indent=2)
    )

    return {
        "jsons": jsons,
        "eval_fibers_total": len(fiber_keys),
        "eval_fibers_ok": sum(1 for x in fiber_statuses if x in ("cached", "downloaded")),
        "verified_patches_total_indexed": len(patch_prefs),
        "verified_patches_sampled": len(sampled_prefs),
        "verified_patches_ok": sum(1 for x in vp_statuses if x == "ok"),
        "hand_segments_fetched": len(seg_records),
        "ink3d_zattrs": ink_meta,
        "bytes": _dir_size_bytes(base),
    }


def fetch_fibers_0332_1451(sess: requests.Session) -> dict[str, Any]:
    """Download hand-traced fibres for PHerc0332 & PHerc1451 from scrollprize/datasets HF bucket."""
    out: dict[str, Any] = {}
    for scroll in ("PHerc0332", "PHerc1451"):
        dest_dir = CACHE_ROOT / "fibers" / scroll
        dest_dir.mkdir(parents=True, exist_ok=True)
        r = sess.get(f"{HF_SPIRAL_API}/{scroll}/fibers", timeout=30)
        if r.status_code != 200:
            out[scroll] = {"status": f"http_{r.status_code}", "count": 0}
            continue
        entries = [e for e in r.json() if e.get("type") == "file" and e.get("path", "").endswith(".json")]

        def _get(entry: dict[str, Any]) -> str:
            rel = entry["path"].removeprefix("spiral/")
            url = f"{HF_SPIRAL_DL}/{urllib.parse.quote(rel, safe='/')}"
            return _download_url(url, dest_dir / Path(rel).name, session=_session(), timeout=60)["status"]

        with ThreadPoolExecutor(max_workers=8) as ex:
            statuses = list(ex.map(_get, entries))
        out[scroll] = {
            "total": len(entries),
            "ok": sum(1 for st in statuses if st in ("cached", "downloaded")),
            "bytes": _dir_size_bytes(dest_dir),
        }
    return out


def fetch_atlas_and_kollema(sess: requests.Session) -> dict[str, Any]:
    """Download sampled ATLAS-15k & ATLAS-30K parquet shards + inspect schemas + KOLLEMA v1.2 pairs."""
    import pyarrow.parquet as pq

    out: dict[str, Any] = {}
    # 1. ATLAS-15k shard 0 (475 MB of 8.6 GB)
    a15_dir = CACHE_ROOT / "atlas15k"
    a15_dir.mkdir(parents=True, exist_ok=True)
    for fn in ("README.md", "data/train-00000-of-00018.parquet"):
        hf_hub_download("Qualzz20/ATLAS-15k", filename=fn, repo_type="dataset", local_dir=str(a15_dir))
    pf15 = pq.ParquetFile(a15_dir / "data/train-00000-of-00018.parquet")
    t15_meta = pf15.read(columns=["scroll", "voxel_um", "3DINK_PRIZE_ALLOWED"]).to_pydict()
    scrolls15: dict[str, int] = {}
    for sc in t15_meta["scroll"]:
        scrolls15[sc] = scrolls15.get(sc, 0) + 1
    out["atlas15k"] = {
        "shard": "data/train-00000-of-00018.parquet",
        "rows": pf15.metadata.num_rows,
        "columns": [f.name for f in pf15.schema_arrow],
        "prize_allowed_true": sum(1 for v in t15_meta["3DINK_PRIZE_ALLOWED"] if v),
        "prize_allowed_false": sum(1 for v in t15_meta["3DINK_PRIZE_ALLOWED"] if not v),
        "top_scrolls": sorted(scrolls15.items(), key=lambda kv: -kv[1])[:12],
        "bytes": _dir_size_bytes(a15_dir),
    }

    # 2. ATLAS-30K pairs + surfaces shard 0 (251 MB of 15.0 GB)
    a30_dir = CACHE_ROOT / "atlas30k"
    a30_dir.mkdir(parents=True, exist_ok=True)
    for fn in ("README.md", "LICENSE", "pairs/train-00000-of-00001.parquet", "surfaces/train-00000-of-00059.parquet"):
        hf_hub_download("Qualzz20/ATLAS-30K", filename=fn, repo_type="dataset", local_dir=str(a30_dir))
    pf30s = pq.ParquetFile(a30_dir / "surfaces/train-00000-of-00059.parquet")
    pf30p = pq.ParquetFile(a30_dir / "pairs/train-00000-of-00001.parquet")
    t30_sc = pf30s.read(columns=["scroll"]).to_pydict()["scroll"]
    scrolls30: dict[str, int] = {}
    for sc in t30_sc:
        scrolls30[sc] = scrolls30.get(sc, 0) + 1
    out["atlas30k"] = {
        "surfaces_shard": "surfaces/train-00000-of-00059.parquet",
        "surfaces_rows": pf30s.metadata.num_rows,
        "surfaces_columns": [f.name for f in pf30s.schema_arrow],
        "pairs_rows": pf30p.metadata.num_rows,
        "pairs_columns": [f.name for f in pf30p.schema_arrow],
        "top_scrolls": sorted(scrolls30.items(), key=lambda kv: -kv[1])[:12],
        "bytes": _dir_size_bytes(a30_dir),
    }

    # 3. KOLLEMA v1.2 pairs + sample + crops metadata
    k_dir = CACHE_ROOT / "kollema"
    k_dir.mkdir(parents=True, exist_ok=True)
    kp = _download_url(f"{KOLLEMA_REL}/pairs.csv.gz", k_dir / "pairs.csv.gz", session=sess, timeout=180)
    ks = _download_url(f"{KOLLEMA_REL}/kollema_sample.zip", k_dir / "kollema_sample.zip", session=sess, timeout=120)
    kc = _download_url(f"{KOLLEMA_RAW}/crops.csv", k_dir / "crops.csv", session=sess, timeout=60)
    ksha = _download_url(f"{KOLLEMA_RAW}/SHA256SUMS", k_dir / "SHA256SUMS", session=sess, timeout=30)
    if ks["status"] in ("cached", "downloaded"):
        _extract_zip(k_dir / "kollema_sample.zip", k_dir / "sample")
    out["kollema"] = {
        "pairs_csv_gz": kp,
        "sample_zip": ks,
        "crops_csv": kc,
        "sha256sums": ksha,
        "bytes": _dir_size_bytes(k_dir),
    }
    return out


def fetch_pherc1447_and_argus(*, include_w058_layers: bool = True) -> dict[str, Any]:
    """Download non-reserved PHerc1447 w058/w060 hand ink labels & Argus V3 weights."""
    # Fail-closed reserved-region guard BEFORE downloading any PHerc1447 data
    guard_13000 = assert_crop_allowed("PHerc1447", "20250521151220", 13000, 14500, purpose="eval_public")
    guard_11000 = assert_crop_allowed("PHerc1447", "20250521151220", 11000, 14500, purpose="eval_public")
    if guard_13000.get("overlaps_reserved") or guard_11000.get("overlaps_reserved"):
        raise RuntimeError("PHerc1447 z-band overlaps reserved region — aborting download!")

    api = HfApi()
    p_dir = CACHE_ROOT / "pherc1447_ink"
    p_dir.mkdir(parents=True, exist_ok=True)
    info = api.dataset_info("YoussefMoNader/ink-8um-pherc1447-surfaces", files_metadata=True)
    wanted: list[str] = []
    for sib in info.siblings or []:
        fn = sib.rfilename
        if fn in ("README.md", "SHA256SUMS"):
            wanted.append(fn)
        elif fn.startswith(("w058/labels/", "w058/tifxyz/", "w058/predictions/", "w060/labels/", "w060/tifxyz/", "w060/predictions/")):
            wanted.append(fn)
        elif include_w058_layers and fn.startswith("w058/layers/"):
            wanted.append(fn)
    for fn in sorted(wanted):
        hf_hub_download("YoussefMoNader/ink-8um-pherc1447-surfaces", filename=fn, repo_type="dataset", local_dir=str(p_dir))

    # Argus V3 weights + checksum verification
    a_dir = CACHE_ROOT / "argus_v3"
    a_dir.mkdir(parents=True, exist_ok=True)
    for fn in ("README.md", "SHA256SUMS", "config.json", "argus-v3.pth"):
        hf_hub_download("ruiconte/argus-v3", filename=fn, repo_type="model", local_dir=str(a_dir))
    got_sha = _sha256_file(a_dir / "argus-v3.pth")

    return {
        "reserved_guard_13000_14500": guard_13000,
        "reserved_guard_11000_14500": guard_11000,
        "pherc1447_files_downloaded": len(wanted),
        "pherc1447_bytes": _dir_size_bytes(p_dir),
        "argus_v3_sha256": got_sha,
        "argus_v3_sha256_ok": got_sha == ARGUS_V3_SHA256,
        "argus_v3_bytes": _dir_size_bytes(a_dir),
    }


def fetch_herculex_metadata() -> dict[str, Any]:
    """Fetch metadata JSONs ONLY (NOT the 441 GB dataset) for broekzak/herculex_sheets."""
    api = HfApi()
    h_dir = CACHE_ROOT / "herculex_meta"
    h_dir.mkdir(parents=True, exist_ok=True)
    info = api.dataset_info("broekzak/herculex_sheets", files_metadata=True)
    by_scroll: dict[str, dict[str, Any]] = {}
    meta_files: list[str] = []
    for sib in info.siblings or []:
        fn = sib.rfilename
        parts = fn.split("/")
        if len(parts) < 2 or parts[0] == "old":
            continue
        scroll = parts[0]
        rec = by_scroll.setdefault(scroll, {"total_bytes": 0, "files": [], "segment_json": None, "meta_json": None})
        rec["total_bytes"] += sib.size or 0
        rec["files"].append({"path": fn, "size_bytes": sib.size or 0})
        if fn.endswith(("segment.json", "tifxyz/meta.json")):
            meta_files.append(fn)
            if fn.endswith("segment.json"):
                rec["segment_json"] = fn
            else:
                rec["meta_json"] = fn

    for fn in sorted(meta_files):
        hf_hub_download("broekzak/herculex_sheets", filename=fn, repo_type="dataset", local_dir=str(h_dir))

    manifest = {
        "repo": "broekzak/herculex_sheets",
        "note": "Metadata only; multi-GB .tif files intentionally NOT downloaded (use HTTP Range requests).",
        "resolve_base": "https://huggingface.co/datasets/broekzak/herculex_sheets/resolve/main",
        "n_active_scrolls": len(by_scroll),
        "active_total_bytes": sum(v["total_bytes"] for v in by_scroll.values()),
        "scrolls": {
            k: {
                "total_mb": round(v["total_bytes"] / 1e6, 1),
                "n_files": len(v["files"]),
                "segment_json": v["segment_json"],
                "meta_json": v["meta_json"],
                "tifxyz_dir": str(Path(v["meta_json"]).parent) if v["meta_json"] else None,
            }
            for k, v in sorted(by_scroll.items(), key=lambda kv: kv[1]["total_bytes"])
        },
    }
    (h_dir / "manifest.json").write_text(json.dumps(manifest, indent=2))
    return {
        "active_scrolls": len(by_scroll),
        "active_total_gb": round(manifest["active_total_bytes"] / 1e9, 2),
        "meta_files_cached": len(meta_files),
        "smallest_scroll": next(iter(manifest["scrolls"].items()), None),
        "bytes": _dir_size_bytes(h_dir),
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--skip-sheetwalk-paris4", action="store_true", help="Skip 530 MB PHercParis4 sheetwalk archive.")
    ap.add_argument("--skip-p1447-layers", action="store_true", help="Skip 536 MB PHerc1447 w058 layer stack.")
    ap.add_argument("--skip-p4-segments", action="store_true", help="Skip PHercParis4 25 hand-made segments.")
    ap.add_argument("--max-p4-patches", type=int, default=250, help="Max PHercParis4 verified_patches to cache locally.")
    args = ap.parse_args()

    t0 = time.time()
    CACHE_ROOT.mkdir(parents=True, exist_ok=True)
    sess = _session()
    inv: dict[str, Any] = {"cache_root": str(CACHE_ROOT), "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}

    steps = [
        ("refs", lambda: fetch_refs(sess)),
        ("spirafolia", lambda: fetch_spirafolia(sess)),
        ("sheetwalk", lambda: fetch_sheetwalk(sess, include_paris4=not args.skip_sheetwalk_paris4)),
        ("traces_pherc0139", lambda: fetch_pherc0139_traces(sess)),
        ("paris4_gt", lambda: fetch_phercparis4_gt(sess, fetch_segments=not args.skip_p4_segments, max_patches=args.max_p4_patches)),
        ("fibers_0332_1451", lambda: fetch_fibers_0332_1451(sess)),
        ("atlas_and_kollema", lambda: fetch_atlas_and_kollema(sess)),
        ("pherc1447_and_argus", lambda: fetch_pherc1447_and_argus(include_w058_layers=not args.skip_p1447_layers)),
        ("herculex_meta", fetch_herculex_metadata),
    ]
    for name, fn in steps:
        ts = time.time()
        print(f"[download] {name} ...", flush=True)
        try:
            inv[name] = fn()
            dt = time.time() - ts
            print(f"[done] {name} ({dt:.1f}s)", flush=True)
        except Exception as exc:
            inv[name] = {"error": str(exc)}
            print(f"[WARN] {name} failed: {exc}", flush=True)

    inv["elapsed_s"] = round(time.time() - t0, 1)
    inv["total_cache_bytes"] = _dir_size_bytes(CACHE_ROOT)
    inv["total_cache_gb"] = round(inv["total_cache_bytes"] / 1e9, 3)
    inv_path = CACHE_ROOT / "inventory.json"
    inv_path.write_text(json.dumps(inv, indent=2))
    print(f"[complete] Total cached: {inv['total_cache_gb']:.3f} GB in {inv['elapsed_s']:.1f}s -> {inv_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
