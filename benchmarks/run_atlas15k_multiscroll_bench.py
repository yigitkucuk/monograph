"""Multi-scroll Qualzz20/ATLAS-15k discovery, caching, and benchmark scorer.

Implements the verbatim ``sheetwalk/bench/atlas.py`` + ``sheetwalk/bench/surfaces.py``
protocol across ALL 18 Parquet shards of ``Qualzz20/ATLAS-15k`` via HTTP Range requests,
strictly dropping every row where ``3DINK_PRIZE_ALLOWED != True`` and enforcing
``geometry_only=True`` on every eligible Grand Prize scroll bundle.

Modes:
  - ``--mode discover``: Streams ONLY metadata columns across all 18 shards (reusing
      local shard 0 when cached), discovers every scroll with ``3DINK_PRIZE_ALLOWED == True``,
      cross-checks scan IDs against ``gcp_fleet_runner.SCROLL_MANIFEST`` and
      ``atlas_v6_stats/``, verifies ``OTHER`` transform availability, and saves
      ``.vesuvius-cache/community_eval/atlas15k_cache/discovery.json``.
  - ``--mode cache``: Downloads and caches subsampled (``EVERY=8``) allowed patch nodes
      under ``.vesuvius-cache/community_eval/atlas15k_cache/patches_<scroll>.npz`` so
      repeated scoring runs complete in seconds.
  - ``--mode score``: Scores local ScrollFoliate bundles against cached allowed patches,
      reporting per-scroll and aggregate ``on_pct`` (4 vox), ``within_20_pct``,
      ``same_pct``, ``chance_on_pct``, ``chance_same_pct``, ``+pp above chance``,
      ``firm_same_pct`` (``conf >= 80%``), ``firm_share_pct``, ``certificate.tif``
      firm subset, and 2,000-resample cluster bootstrap 95% CIs vs published
      ``sheetwalk 1.1.0`` (``84.7%``, ``+30.7 pp``) and ``HerculeX`` (``70.3%``).

Usage:
    /Users/yigitkucuk/Documents/marrow/.vesuvius-cache/venv/bin/python \
        benchmarks/run_atlas15k_multiscroll_bench.py --mode discover
    /Users/yigitkucuk/Documents/marrow/.vesuvius-cache/venv/bin/python \
        benchmarks/run_atlas15k_multiscroll_bench.py --mode cache --scrolls PHerc0139,PHerc0125
    /Users/yigitkucuk/Documents/marrow/.vesuvius-cache/venv/bin/python \
        benchmarks/run_atlas15k_multiscroll_bench.py --mode score \
        --bundle PHerc0139=/path/to/PHerc0139 --out results/atlas_v61_atlas15k_multiscroll_baseline.json
"""

from __future__ import annotations

import argparse
import io
import json
import os
import re
import sys
import time
import warnings
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow.parquet as pq
import tifffile
import urllib3
from scipy.spatial import cKDTree

TRACK_ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = TRACK_ROOT / "results"
if str(TRACK_ROOT) not in sys.path:
    sys.path.insert(0, str(TRACK_ROOT))
if str(TRACK_ROOT / "benchmarks") not in sys.path:
    sys.path.insert(0, str(TRACK_ROOT / "benchmarks"))

import gcp_fleet_runner as gfr  # noqa: E402
import run_community_h2h_bench as h2h  # noqa: E402
from recto_snap._standalone_io import S3_BASE_URL, get_reserved_z_range, is_eligible_scroll  # noqa: E402

CACHE_ROOT = Path("/Users/yigitkucuk/Documents/marrow/.vesuvius-cache/community_eval")
LOCAL_SHARD0 = CACHE_ROOT / "atlas15k/data/train-00000-of-00018.parquet"
ATLAS30K_SURFACES_DIR = CACHE_ROOT / "atlas30k/surfaces"
ATLAS30K_PAIRS_PARQUET = CACHE_ROOT / "atlas30k/pairs/train-00000-of-00001.parquet"
ATLAS15K_CACHE_DIR = CACHE_ROOT / "atlas15k_cache"
DISCOVERY_JSON = ATLAS15K_CACHE_DIR / "discovery.json"
TRANSFORMS_CACHE_DIR = ATLAS15K_CACHE_DIR / "transforms"
ATLAS_V6_STATS_DIR = CACHE_ROOT / "atlas_v6_stats"
V6_DOWNLOADS_DIR = CACHE_ROOT / "atlas_v6_downloads"
V61_DOWNLOADS_DIR = CACHE_ROOT / "atlas_v61_native_downloads"
V62_DOWNLOADS_DIR = CACHE_ROOT / "atlas_v62_downloads"

N_SHARDS = 18
HF_FILES = [
    f"https://huggingface.co/datasets/Qualzz20/ATLAS-15k/resolve/main/data/train-{n:05d}-of-00018.parquet"
    for n in range(N_SHARDS)
]

# Verbatim transform table from sheetwalk/bench/atlas.py (transform maps our_scan -> atlas_scan)
OTHER_TRANSFORMS: dict[str, str] = {
    "PHerc0139": "20260102150214-to-20250728140407-r2",
    "PHerc0814": "20260309142202-to-20250804134230-r2",
}
OTHER_SOURCE_SCAN: dict[str, str] = {
    k: v.split("-to-", 1)[0] for k, v in OTHER_TRANSFORMS.items()
}
UNKNOWN_TRANSFORMS: set[str] = {"PHerc1451"}

# The 10 scrolls in sheetwalk/docs/how_right.md line 274 (vs HerculeX, 3,331 patches)
HERCULEX_10_SCROLLS: tuple[str, ...] = (
    "PHerc0191",
    "PHerc0211",
    "PHerc0257",
    "PHerc0358",
    "PHerc0800",
    "PHerc0813",
    "PHerc0826",
    "PHerc1203",
    "PHerc1447",
    "PHerc1545",
)

# Verbatim constants from sheetwalk/bench/atlas.py & surfaces.py
EVERY = 8
THICK = 4.0
NEAR = 20.0
BESIDE = 15.0
SURE = 80.0
SLAB = 500.0
SLAB_PAD = 40.0
BOOTSTRAP_DRAWS = 2000

META_COLS = [
    "id",
    "scroll",
    "scan",
    "voxel_um",
    "box_min_xyz",
    "box_max_xyz",
    "area_cm2",
    "3DINK_PRIZE_ALLOWED",
]

PUBLISHED_BASELINES = {
    "source": str(CACHE_ROOT / "refs/sheetwalk/docs/how_right.md"),
    "sheetwalk_1.1.0_herculex10": {
        "patches": 3331,
        "points": 2_554_696,
        "on_4vox_pct": 84.7,
        "chance_4vox_pct": 54.0,
        "above_chance_pp": 30.7,
        "ci_95_on_4vox_pct": [82.5, 86.3],
    },
    "herculex_10": {
        "patches": 3331,
        "points": 2_554_696,
        "on_4vox_pct": 70.3,
        "chance_4vox_pct": 43.0,
        "above_chance_pp": 27.3,
        "ci_95_on_4vox_pct": [68.3, 72.2],
    },
    "protocol_note": (
        "how_right.md line 274 (84.7% sheetwalk vs 70.3% HerculeX) uses herculex.py "
        "point-to-triangle distance on <=12 bands per scroll (3,331 patches, 10 scrolls). "
        "This scorer implements sheetwalk/bench/atlas.py + surfaces.py plane-projected "
        "vertex distance on ALL 3DINK_PRIZE_ALLOWED==True patches with 2,000-resample "
        "cluster bootstrap 95% CIs by patch."
    ),
}

_POOL = urllib3.PoolManager(
    num_pools=8,
    maxsize=32,
    retries=urllib3.Retry(
        total=5,
        backoff_factor=0.5,
        status_forcelist=[429, 500, 502, 503, 504],
        allowed_methods=["GET", "HEAD"],
    ),
    timeout=urllib3.Timeout(connect=15.0, read=60.0),
)


class RemoteParquetFile(io.RawIOBase):
    """Seekable HTTP Range reader matching sheetwalk/bench/atlas.py Remote."""

    def __init__(self, url: str) -> None:
        super().__init__()
        self.url = url
        self.at = 0
        resp = self._get(0, 0)
        cr = resp.headers.get("Content-Range", "")
        if "/" not in cr:
            raise OSError(f"Missing Content-Range for {url}: status={resp.status} headers={dict(resp.headers)}")
        self.size = int(cr.rsplit("/", 1)[1])

    def _get(self, first: int, last: int):
        resp = _POOL.request("GET", self.url, headers={"Range": f"bytes={first}-{last}"})
        if resp.status not in (200, 206):
            raise OSError(f"HTTP {resp.status} for {self.url} [{first}-{last}]")
        return resp

    def readable(self) -> bool:
        return True

    def seekable(self) -> bool:
        return True

    def tell(self) -> int:
        return self.at

    def seek(self, offset: int, whence: int = io.SEEK_SET) -> int:
        if whence == io.SEEK_SET:
            self.at = offset
        elif whence == io.SEEK_CUR:
            self.at += offset
        elif whence == io.SEEK_END:
            self.at = self.size + offset
        else:
            raise ValueError(f"Invalid whence={whence}")
        self.at = max(0, min(self.size, self.at))
        return self.at

    def read(self, size: int = -1) -> bytes:
        if self.at >= self.size:
            return b""
        end = self.size if size is None or size < 0 else min(self.size, self.at + size)
        if end <= self.at:
            return b""
        data = self._get(self.at, end - 1).data
        self.at += len(data)
        return data


def _open_shard(shard_idx: int) -> tuple[pq.ParquetFile, str]:
    if shard_idx == 0 and LOCAL_SHARD0.exists():
        return pq.ParquetFile(LOCAL_SHARD0), f"local:{LOCAL_SHARD0}"
    url = HF_FILES[shard_idx]
    return pq.ParquetFile(RemoteParquetFile(url)), url


def _extract_scan_id(scan_url: str) -> str:
    m = re.search(r"/(\d{14})-", str(scan_url))
    if m:
        return m.group(1)
    parts = str(scan_url).strip("/").split("/")
    return parts[-1].split("-", 1)[0] if parts else ""


def _local_bundles_for_scroll(scroll: str) -> dict[str, str]:
    found: dict[str, str] = {}
    for label, root in (
        ("v6.0", V6_DOWNLOADS_DIR),
        ("v6.1_native", V61_DOWNLOADS_DIR),
        ("v6.2", V62_DOWNLOADS_DIR),
    ):
        cands = [
            root / scroll / scroll,
            root / scroll / "extracted" / scroll,
            root / scroll,
        ]
        for c in cands:
            if (c / "windings").is_dir() and (c / "stats.json").exists():
                found[label] = str(c)
                break
    return found


def _scan_atlas_v6_stats() -> dict[str, dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {}
    if not ATLAS_V6_STATS_DIR.is_dir():
        return out
    for p in sorted(ATLAS_V6_STATS_DIR.glob("*/stats.json")):
        try:
            d = json.loads(p.read_text())
        except json.JSONDecodeError:
            continue
        sc = str(d.get("scroll") or p.parent.name)
        out[sc] = {
            "volume_id": str(d.get("volume_id") or ""),
            "run_level": d.get("run_level"),
            "coord_scale_to_base": d.get("coord_scale_to_base"),
            "area_cm2": d.get("total_area_cm2"),
            "n_windings": d.get("n_windings"),
            "collision_rate": d.get("collision_rate"),
            "geometry_only": d.get("geometry_only"),
        }
    return out


def _read_shard_meta(shard_idx: int) -> dict[str, Any]:
    t0 = time.perf_counter()
    pf, src = _open_shard(shard_idx)
    total = 0
    allowed = 0
    excluded = 0
    by_scroll: dict[str, dict[str, Any]] = {}
    rg_hits: dict[str, list[int]] = defaultdict(list)

    for rg in range(pf.num_row_groups):
        tbl = pf.read_row_group(rg, columns=META_COLS).to_pydict()
        n_rg = len(tbl["scroll"])
        rg_scrolls_allowed: set[str] = set()
        for i in range(n_rg):
            sc = str(tbl["scroll"][i])
            al_raw = tbl["3DINK_PRIZE_ALLOWED"][i]
            al = bool(al_raw is True)
            total += 1
            entry = by_scroll.setdefault(
                sc,
                {
                    "total_rows": 0,
                    "allowed_rows": 0,
                    "excluded_rows": 0,
                    "scan_urls": set(),
                    "voxel_um": float(tbl["voxel_um"][i]),
                    "allowed_area_cm2": 0.0,
                    "allowed_z_min": None,
                    "allowed_z_max": None,
                },
            )
            entry["total_rows"] += 1
            entry["scan_urls"].add(str(tbl["scan"][i]))
            if al:
                allowed += 1
                entry["allowed_rows"] += 1
                entry["allowed_area_cm2"] += float(tbl["area_cm2"][i] or 0.0)
                bmin = tbl["box_min_xyz"][i]
                bmax = tbl["box_max_xyz"][i]
                zmin, zmax = float(bmin[2]), float(bmax[2])
                entry["allowed_z_min"] = zmin if entry["allowed_z_min"] is None else min(entry["allowed_z_min"], zmin)
                entry["allowed_z_max"] = zmax if entry["allowed_z_max"] is None else max(entry["allowed_z_max"], zmax)
                rg_scrolls_allowed.add(sc)
            else:
                excluded += 1
                entry["excluded_rows"] += 1
        for sc in rg_scrolls_allowed:
            rg_hits[sc].append(rg)

    for entry in by_scroll.values():
        entry["scan_urls"] = sorted(entry["scan_urls"])
        entry["allowed_area_cm2"] = round(entry["allowed_area_cm2"], 3)

    return {
        "shard_idx": shard_idx,
        "source": src,
        "num_row_groups": pf.num_row_groups,
        "total_rows": total,
        "allowed_rows": allowed,
        "excluded_rows": excluded,
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "by_scroll": by_scroll,
        "row_groups_by_scroll": {k: sorted(v) for k, v in rg_hits.items()},
    }


def _discover(args: argparse.Namespace) -> dict[str, Any]:
    t_start = time.perf_counter()
    ATLAS15K_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    shard_results: list[dict[str, Any]] = []
    with ThreadPoolExecutor(max_workers=int(args.workers)) as ex:
        futs = {ex.submit(_read_shard_meta, idx): idx for idx in range(N_SHARDS)}
        for fut in as_completed(futs):
            res = fut.result()
            shard_results.append(res)
            print(
                f"  [shard {res['shard_idx']:02d}/17] total={res['total_rows']} "
                f"allowed={res['allowed_rows']} excluded={res['excluded_rows']} "
                f"scrolls={list(res['by_scroll'].keys())} ({res['elapsed_s']:.1f}s)",
                flush=True,
            )
    shard_results.sort(key=lambda r: r["shard_idx"])

    v6_stats = _scan_atlas_v6_stats()
    agg_scrolls: dict[str, dict[str, Any]] = {}
    for sr in shard_results:
        sh_idx = sr["shard_idx"]
        for sc, info in sr["by_scroll"].items():
            rec = agg_scrolls.setdefault(
                sc,
                {
                    "scroll": sc,
                    "total_rows": 0,
                    "allowed_rows": 0,
                    "excluded_rows": 0,
                    "allowed_area_cm2": 0.0,
                    "allowed_z_min": None,
                    "allowed_z_max": None,
                    "voxel_um": info["voxel_um"],
                    "scan_urls": set(),
                    "shards_with_allowed": [],
                },
            )
            rec["total_rows"] += info["total_rows"]
            rec["allowed_rows"] += info["allowed_rows"]
            rec["excluded_rows"] += info["excluded_rows"]
            rec["allowed_area_cm2"] += info["allowed_area_cm2"]
            rec["scan_urls"].update(info["scan_urls"])
            if info["allowed_z_min"] is not None:
                rec["allowed_z_min"] = (
                    info["allowed_z_min"]
                    if rec["allowed_z_min"] is None
                    else min(rec["allowed_z_min"], info["allowed_z_min"])
                )
            if info["allowed_z_max"] is not None:
                rec["allowed_z_max"] = (
                    info["allowed_z_max"]
                    if rec["allowed_z_max"] is None
                    else max(rec["allowed_z_max"], info["allowed_z_max"])
                )
            if sh_idx in [sr["shard_idx"]] and info["allowed_rows"] > 0:
                rec["shards_with_allowed"].append(
                    {"shard": sh_idx, "row_groups": sr["row_groups_by_scroll"].get(sc, [])}
                )

    scroll_rows: list[dict[str, Any]] = []
    for sc in sorted(agg_scrolls):
        rec = agg_scrolls[sc]
        scan_urls = sorted(rec["scan_urls"])
        atlas_scan_ids = sorted({_extract_scan_id(u) for u in scan_urls if _extract_scan_id(u)})
        atlas_scan_id = atlas_scan_ids[0] if len(atlas_scan_ids) == 1 else ",".join(atlas_scan_ids)
        man = gfr.MANIFEST_BY_SCROLL.get(sc)
        st = v6_stats.get(sc)
        has_m7 = bool(man and man.has_m7)
        man_vid = man.volume_id if man else None
        st_vid = st["volume_id"] if st else None
        direct_scan_match = bool(man_vid and atlas_scan_id == man_vid)
        v6_scan_match = bool(st_vid and atlas_scan_id == st_vid)
        has_other_tx_for_v6 = bool(
            sc in OTHER_TRANSFORMS and st_vid and st_vid == OTHER_SOURCE_SCAN.get(sc)
        )
        local_bundles = _local_bundles_for_scroll(sc)
        in_hx10 = sc in HERCULEX_10_SCROLLS
        eligible = bool(is_eligible_scroll(sc))
        patch_npz = ATLAS15K_CACHE_DIR / f"patches_{sc}.npz"
        row = {
            "scroll": sc,
            "total_rows": rec["total_rows"],
            "allowed_rows": rec["allowed_rows"],
            "excluded_rows": rec["excluded_rows"],
            "allowed_area_cm2": round(rec["allowed_area_cm2"], 2),
            "allowed_z_range": [rec["allowed_z_min"], rec["allowed_z_max"]],
            "voxel_um": rec["voxel_um"],
            "atlas_scan_id": atlas_scan_id,
            "atlas_scan_urls": scan_urls,
            "eligible_grand_prize": eligible,
            "in_herculex_10": in_hx10,
            "has_surface_m7": has_m7,
            "manifest_volume_id": man_vid,
            "manifest_m7_zarr": man.m7_zarr if man else None,
            "manifest_ct_zarr": man.ct_zarr if man else None,
            "manifest_est_minutes": man.est_minutes if man else None,
            "manifest_scan_matches_atlas": direct_scan_match,
            "atlas_v6_volume_id": st_vid,
            "atlas_v6_run_level": st["run_level"] if st else None,
            "atlas_v6_scan_matches_atlas": v6_scan_match,
            "other_transform_name": OTHER_TRANSFORMS.get(sc),
            "other_transform_needed_for_v6": has_other_tx_for_v6,
            "transform_unknown_if_mismatch": sc in UNKNOWN_TRANSFORMS,
            "m7_eval_ready": bool(rec["allowed_rows"] > 0 and has_m7 and (direct_scan_match or sc in OTHER_TRANSFORMS)),
            "local_bundles": local_bundles,
            "cached_patches_exists": patch_npz.exists(),
            "shards_with_allowed": rec["shards_with_allowed"],
        }
        scroll_rows.append(row)

    # Sort Wave 2 priority: HerculeX-10 first (by allowed_rows desc), then other direct-match m7 scrolls
    def _prio_key(r: dict[str, Any]):
        if not r["m7_eval_ready"]:
            tier = 3
        elif r["in_herculex_10"]:
            tier = 0
        elif r["manifest_scan_matches_atlas"] and r["allowed_rows"] >= 200:
            tier = 1
        elif r["manifest_scan_matches_atlas"]:
            tier = 2
        else:
            tier = 2
        return (tier, -r["allowed_rows"], r["scroll"])

    prioritized = sorted(scroll_rows, key=_prio_key)
    total_all = sum(r["total_rows"] for r in scroll_rows)
    allowed_all = sum(r["allowed_rows"] for r in scroll_rows)
    excluded_all = sum(r["excluded_rows"] for r in scroll_rows)
    m7_ready = [r for r in prioritized if r["m7_eval_ready"]]
    hx10_ready = [r for r in m7_ready if r["in_herculex_10"]]

    out = {
        "schema": "atlas15k_multiscroll_discovery_v1",
        "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "dataset": "Qualzz20/ATLAS-15k",
        "n_shards_scanned": len(shard_results),
        "total_rows": total_all,
        "allowed_rows": allowed_all,
        "excluded_rows": excluded_all,
        "n_scrolls_total": len(scroll_rows),
        "n_scrolls_with_allowed": sum(1 for r in scroll_rows if r["allowed_rows"] > 0),
        "n_scrolls_m7_eval_ready": len(m7_ready),
        "n_herculex_10_m7_ready": len(hx10_ready),
        "compliance_note": "Strictly dropped every row where 3DINK_PRIZE_ALLOWED != True.",
        "elapsed_s": round(time.perf_counter() - t_start, 2),
        "shards": [
            {
                "shard_idx": r["shard_idx"],
                "source": r["source"],
                "total_rows": r["total_rows"],
                "allowed_rows": r["allowed_rows"],
                "excluded_rows": r["excluded_rows"],
                "elapsed_s": r["elapsed_s"],
            }
            for r in shard_results
        ],
        "prioritized_wave2_top15": [
            {
                "rank": idx + 1,
                "scroll": r["scroll"],
                "allowed_rows": r["allowed_rows"],
                "excluded_rows": r["excluded_rows"],
                "allowed_area_cm2": r["allowed_area_cm2"],
                "atlas_scan_id": r["atlas_scan_id"],
                "manifest_volume_id": r["manifest_volume_id"],
                "manifest_scan_matches_atlas": r["manifest_scan_matches_atlas"],
                "other_transform_name": r["other_transform_name"],
                "eligible_grand_prize": r["eligible_grand_prize"],
                "in_herculex_10": r["in_herculex_10"],
                "has_surface_m7": r["has_surface_m7"],
                "manifest_m7_zarr": r["manifest_m7_zarr"],
                "manifest_est_minutes": r["manifest_est_minutes"],
                "local_bundles": list(r["local_bundles"].keys()),
            }
            for idx, r in enumerate(m7_ready[:15])
        ],
        "scrolls": prioritized,
    }
    DISCOVERY_JSON.write_text(json.dumps(out, indent=2) + "\n")
    print(
        f"\n[discover] {len(shard_results)} shards | total={total_all} allowed={allowed_all} "
        f"excluded={excluded_all} | m7_ready={len(m7_ready)} (HerculeX-10: {len(hx10_ready)}/10) "
        f"-> {DISCOVERY_JSON} ({out['elapsed_s']:.1f}s)",
        flush=True,
    )
    print("\nTop 15 Wave-2 candidates:")
    for item in out["prioritized_wave2_top15"]:
        print(
            f"  #{item['rank']:2d} {item['scroll']:11s} allowed={item['allowed_rows']:4d} "
            f"(excl={item['excluded_rows']:3d}) scan={item['atlas_scan_id']} "
            f"match={item['manifest_scan_matches_atlas']} hx10={item['in_herculex_10']} "
            f"gp={item['eligible_grand_prize']} local={item['local_bundles']}"
        )
    return out


def _load_discovery() -> dict[str, Any]:
    if not DISCOVERY_JSON.exists():
        raise FileNotFoundError(f"Missing discovery manifest {DISCOVERY_JSON}; run --mode discover first.")
    return json.loads(DISCOVERY_JSON.read_text())


def _cache_scroll_patches(scroll_rec: dict[str, Any], *, force: bool = False) -> dict[str, Any]:
    scroll = scroll_rec["scroll"]
    out_npz = ATLAS15K_CACHE_DIR / f"patches_{scroll}.npz"
    if out_npz.exists() and not force:
        with np.load(out_npz, allow_pickle=False) as d:
            return {
                "scroll": scroll,
                "status": "cached_hit",
                "path": str(out_npz),
                "n_patches": int(len(d["patch_ids"])),
                "n_points": int(len(d["points_zyx"])),
                "allowed_rows": int(d["allowed_rows"]),
                "excluded_rows": int(d["excluded_rows"]),
            }
    if int(scroll_rec["allowed_rows"]) <= 0:
        return {"scroll": scroll, "status": "skipped_zero_allowed", "allowed_rows": 0}

    t0 = time.perf_counter()
    pts_list: list[np.ndarray] = []
    num_list: list[np.ndarray] = []
    pid_list: list[str] = []
    total_seen = 0
    allowed_seen = 0
    excluded_seen = 0
    patch_cursor = 0

    for sh_info in scroll_rec["shards_with_allowed"]:
        sh_idx = int(sh_info["shard"])
        rgs = [int(x) for x in sh_info["row_groups"]]
        pf, _ = _open_shard(sh_idx)
        for rg in rgs:
            meta = pf.read_row_group(rg, columns=["id", "scroll", "3DINK_PRIZE_ALLOWED"]).to_pydict()
            sel: list[int] = []
            for i in range(len(meta["scroll"])):
                if str(meta["scroll"][i]) != scroll:
                    continue
                total_seen += 1
                if meta["3DINK_PRIZE_ALLOWED"][i] is True:
                    allowed_seen += 1
                    sel.append(i)
                else:
                    excluded_seen += 1
            if not sel:
                continue
            xyz = pf.read_row_group(rg, columns=["x", "y", "z"])
            for i in sel:
                gx = np.asarray(xyz["x"][i].as_py(), dtype=np.float32)[::EVERY, ::EVERY]
                gy = np.asarray(xyz["y"][i].as_py(), dtype=np.float32)[::EVERY, ::EVERY]
                gz = np.asarray(xyz["z"][i].as_py(), dtype=np.float32)[::EVERY, ::EVERY]
                nodes = np.stack([gz, gy, gx], axis=-1)
                valid = (nodes > 0.0).all(axis=-1)
                if not valid.any():
                    continue
                pts = nodes[valid]
                pts_list.append(pts)
                num_list.append(np.full(len(pts), patch_cursor, dtype=np.int32))
                pid_list.append(str(meta["id"][i]))
                patch_cursor += 1

    if not pts_list:
        return {"scroll": scroll, "status": "no_valid_nodes", "allowed_rows": allowed_seen}

    points_zyx = np.concatenate(pts_list, axis=0).astype(np.float32)
    patch_idx = np.concatenate(num_list, axis=0).astype(np.int32)
    patch_ids = np.asarray(pid_list)
    tmp_npz = out_npz.with_suffix(".tmp.npz")
    np.savez_compressed(
        tmp_npz,
        points_zyx=points_zyx,
        patch_idx=patch_idx,
        patch_ids=patch_ids,
        voxel_um=np.float64(scroll_rec["voxel_um"]),
        atlas_scan_id=np.asarray(str(scroll_rec["atlas_scan_id"])),
        every=np.int32(EVERY),
        total_rows=np.int64(scroll_rec["total_rows"]),
        allowed_rows=np.int64(scroll_rec["allowed_rows"]),
        excluded_rows=np.int64(scroll_rec["excluded_rows"]),
        total_seen_in_rgs=np.int64(total_seen),
        allowed_seen_in_rgs=np.int64(allowed_seen),
        excluded_seen_in_rgs=np.int64(excluded_seen),
    )
    os.replace(tmp_npz, out_npz)
    return {
        "scroll": scroll,
        "status": "cached_new",
        "path": str(out_npz),
        "n_patches": int(len(patch_ids)),
        "n_points": int(len(points_zyx)),
        "allowed_rows": int(scroll_rec["allowed_rows"]),
        "excluded_rows": int(scroll_rec["excluded_rows"]),
        "elapsed_s": round(time.perf_counter() - t0, 2),
    }


def _select_scroll_names(spec: str, disc: dict[str, Any]) -> list[str]:
    by_name = {r["scroll"]: r for r in disc["scrolls"]}
    if spec == "all":
        return [r["scroll"] for r in disc["scrolls"] if r["allowed_rows"] > 0]
    if spec == "top15":
        return [r["scroll"] for r in disc["prioritized_wave2_top15"]]
    if spec == "herculex10":
        return [s for s in HERCULEX_10_SCROLLS if s in by_name]
    if spec == "local":
        return [r["scroll"] for r in disc["scrolls"] if r["local_bundles"] and r["allowed_rows"] > 0]
    out = [s.strip() for s in spec.split(",") if s.strip()]
    for s in out:
        if s not in by_name:
            raise ValueError(f"Unknown ATLAS-15k scroll: {s!r}")
    return out


def _process_shard_for_cache(
    shard_idx: int, want_scrolls: set[str]
) -> dict[str, tuple[list[np.ndarray], list[str], int, int, int]]:
    """Read a shard ONCE (x/y/z) and extract allowed subsampled patches for all want_scrolls."""
    t0 = time.perf_counter()
    pf, _ = _open_shard(shard_idx)
    out: dict[str, tuple[list[np.ndarray], list[str], int, int, int]] = {}
    for rg in range(pf.num_row_groups):
        meta = pf.read_row_group(rg, columns=["id", "scroll", "3DINK_PRIZE_ALLOWED"]).to_pydict()
        sel: list[tuple[int, str]] = []
        for i in range(len(meta["scroll"])):
            sc = str(meta["scroll"][i])
            if sc not in want_scrolls:
                continue
            pts_l, pids_l, tot, al, ex = out.get(sc, ([], [], 0, 0, 0))
            tot += 1
            if meta["3DINK_PRIZE_ALLOWED"][i] is True:
                al += 1
                sel.append((i, sc))
            else:
                ex += 1
            out[sc] = (pts_l, pids_l, tot, al, ex)
        if not sel:
            continue
        xyz = pf.read_row_group(rg, columns=["x", "y", "z"])
        for i, sc in sel:
            gx = np.asarray(xyz["x"][i].as_py(), dtype=np.float32)[::EVERY, ::EVERY]
            gy = np.asarray(xyz["y"][i].as_py(), dtype=np.float32)[::EVERY, ::EVERY]
            gz = np.asarray(xyz["z"][i].as_py(), dtype=np.float32)[::EVERY, ::EVERY]
            nodes = np.stack([gz, gy, gx], axis=-1)
            valid = (nodes > 0.0).all(axis=-1)
            if not valid.any():
                continue
            pts_l, pids_l, tot, al, ex = out[sc]
            pts_l.append(nodes[valid].astype(np.float32))
            pids_l.append(str(meta["id"][i]))
            out[sc] = (pts_l, pids_l, tot, al, ex)
    print(
        f"  [cache shard {shard_idx:02d}/17] extracted "
        f"{ {k: len(v[1]) for k, v in out.items() if v[1]} } ({time.perf_counter() - t0:.1f}s)",
        flush=True,
    )
    return out


def _mode_cache(args: argparse.Namespace) -> dict[str, Any]:
    disc = _load_discovery()
    by_name = {r["scroll"]: r for r in disc["scrolls"]}
    targets = _select_scroll_names(args.scrolls, disc)
    results: list[dict[str, Any]] = []
    todo: list[str] = []
    for sc in targets:
        rec = by_name[sc]
        out_npz = ATLAS15K_CACHE_DIR / f"patches_{sc}.npz"
        if out_npz.exists() and not args.force:
            with np.load(out_npz, allow_pickle=False) as d:
                results.append(
                    {
                        "scroll": sc,
                        "status": "cached_hit",
                        "path": str(out_npz),
                        "n_patches": int(len(d["patch_ids"])),
                        "n_points": int(len(d["points_zyx"])),
                        "allowed_rows": int(d["allowed_rows"]),
                        "excluded_rows": int(d["excluded_rows"]),
                    }
                )
        elif int(rec["allowed_rows"]) <= 0:
            results.append({"scroll": sc, "status": "skipped_zero_allowed", "allowed_rows": 0})
        else:
            todo.append(sc)

    if todo:
        shard_to_scrolls: dict[int, set[str]] = defaultdict(set)
        for sc in todo:
            for sh_info in by_name[sc]["shards_with_allowed"]:
                shard_to_scrolls[int(sh_info["shard"])].add(sc)
        print(
            f"[cache] Shard-major parallel cache: {len(todo)} scrolls across "
            f"{len(shard_to_scrolls)} unique shards (workers={int(args.workers)})...",
            flush=True,
        )
        t_start = time.perf_counter()
        accum: dict[str, dict[str, Any]] = {
            sc: {"pts": [], "pids": [], "tot": 0, "al": 0, "ex": 0} for sc in todo
        }
        # Track remaining shards per scroll so we flush immediately when complete
        rem_shards: dict[str, set[int]] = {
            sc: {int(sh_info["shard"]) for sh_info in by_name[sc]["shards_with_allowed"]}
            for sc in todo
        }
        with ThreadPoolExecutor(max_workers=int(args.workers)) as ex:
            futs = {
                ex.submit(_process_shard_for_cache, sh_idx, want): sh_idx
                for sh_idx, want in sorted(shard_to_scrolls.items())
            }
            for fut in as_completed(futs):
                sh_idx = futs[fut]
                sh_out = fut.result()
                for sc in shard_to_scrolls[sh_idx]:
                    if sc in sh_out:
                        pts_l, pids_l, tot, al, ex_cnt = sh_out[sc]
                        accum[sc]["pts"].extend(pts_l)
                        accum[sc]["pids"].extend(pids_l)
                        accum[sc]["tot"] += tot
                        accum[sc]["al"] += al
                        accum[sc]["ex"] += ex_cnt
                    rem_shards[sc].discard(sh_idx)
                    if not rem_shards[sc]:
                        rec = by_name[sc]
                        a = accum.pop(sc)
                        out_npz = ATLAS15K_CACHE_DIR / f"patches_{sc}.npz"
                        if not a["pts"]:
                            results.append({"scroll": sc, "status": "no_valid_nodes", "allowed_rows": a["al"]})
                            continue
                        num_list = [np.full(len(p), i, dtype=np.int32) for i, p in enumerate(a["pts"])]
                        points_zyx = np.concatenate(a["pts"], axis=0).astype(np.float32)
                        patch_idx = np.concatenate(num_list, axis=0).astype(np.int32)
                        patch_ids = np.asarray(a["pids"])
                        tmp_npz = out_npz.with_suffix(".tmp.npz")
                        np.savez_compressed(
                            tmp_npz,
                            points_zyx=points_zyx,
                            patch_idx=patch_idx,
                            patch_ids=patch_ids,
                            voxel_um=np.float64(rec["voxel_um"]),
                            atlas_scan_id=np.asarray(str(rec["atlas_scan_id"])),
                            every=np.int32(EVERY),
                            total_rows=np.int64(rec["total_rows"]),
                            allowed_rows=np.int64(rec["allowed_rows"]),
                            excluded_rows=np.int64(rec["excluded_rows"]),
                            total_seen_in_rgs=np.int64(a["tot"]),
                            allowed_seen_in_rgs=np.int64(a["al"]),
                            excluded_seen_in_rgs=np.int64(a["ex"]),
                        )
                        os.replace(tmp_npz, out_npz)
                        r = {
                            "scroll": sc,
                            "status": "cached_new",
                            "path": str(out_npz),
                            "n_patches": int(len(patch_ids)),
                            "n_points": int(len(points_zyx)),
                            "allowed_rows": int(rec["allowed_rows"]),
                            "excluded_rows": int(rec["excluded_rows"]),
                        }
                        results.append(r)
                        print(
                            f"  [saved] {sc:12s} patches={r['n_patches']:4d} pts={r['n_points']:7d} "
                            f"allowed={r['allowed_rows']} excl={r['excluded_rows']}",
                            flush=True,
                        )
        print(f"[cache] All {len(todo)} scrolls finished in {time.perf_counter() - t_start:.1f}s", flush=True)
    return {
        "schema": "atlas15k_cache_manifest_v1",
        "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "every": EVERY,
        "results": sorted(results, key=lambda r: r["scroll"]),
    }


def _fetch_other_transform(scroll: str) -> np.ndarray:
    """Fetch & cache S3 transform.json matching sheetwalk/bench/atlas.py into_ours()."""
    tx_name = OTHER_TRANSFORMS[scroll]
    TRANSFORMS_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    local_p = TRANSFORMS_CACHE_DIR / f"{scroll}_{tx_name}.json"
    if not local_p.exists():
        url = f"{S3_BASE_URL.rstrip('/')}/{scroll}/transforms/{tx_name}/fit/transform.json"
        resp = _POOL.request("GET", url)
        if resp.status != 200:
            raise RuntimeError(f"Failed to fetch transform {url}: HTTP {resp.status}")
        local_p.write_bytes(resp.data)
    data = json.loads(local_p.read_text())
    return np.asarray(data["transformation_matrix"], dtype=np.float64)


def _into_ours(scroll: str, points_zyx: np.ndarray, *, bundle_vol_id: str, atlas_scan_id: str) -> tuple[np.ndarray, str]:
    """Align ATLAS-15k patch points into bundle's voxel frame (matching atlas.py)."""
    if not atlas_scan_id or not bundle_vol_id or atlas_scan_id == bundle_vol_id:
        return points_zyx.astype(np.float64), "identity_same_scan"
    if scroll in OTHER_TRANSFORMS and bundle_vol_id == OTHER_SOURCE_SCAN.get(scroll):
        mat = _fetch_other_transform(scroll)  # 3x4 in x,y,z from ours to theirs
        fine = (points_zyx[:, ::-1].astype(np.float64) - mat[:, 3]) @ np.linalg.inv(mat[:, :3]).T
        out = ((fine + 0.5) / 4.0 - 0.5)[:, ::-1]
        return out, f"other_transform:{OTHER_TRANSFORMS[scroll]}"
    if scroll in UNKNOWN_TRANSFORMS:
        raise RuntimeError(f"{scroll}: scan mismatch atlas={atlas_scan_id} vs bundle={bundle_vol_id} (UNKNOWN transform)")
    raise RuntimeError(f"{scroll}: scan mismatch atlas={atlas_scan_id} vs bundle={bundle_vol_id} (no known transform)")


def _follow_turns(turn: np.ndarray) -> np.ndarray:
    """Verbatim sheetwalk/bench/segments.py follow(): unwrap turn angle across rows."""
    out = np.full(turn.shape, np.nan, dtype=np.float64)
    finite_rows = np.isfinite(turn).sum(axis=1)
    if finite_rows.max(initial=0) == 0:
        return out
    start = int(finite_rows.argmax())
    for rows in (range(start, len(turn)), range(start - 1, -1, -1)):
        last = start
        for i in rows:
            here = np.flatnonzero(np.isfinite(turn[i]))
            if not len(here):
                continue
            both = np.flatnonzero(np.isfinite(turn[i]) & np.isfinite(out[last]))
            if i != start and not len(both):
                continue
            line = np.unwrap(turn[i, here], period=1.0)
            if i != start:
                line += np.round(np.median(out[last, both] - line[np.searchsorted(here, both)]))
            out[i, here] = line
            last = i
    return out


class AtlasUnrolled:
    """Memory-mapped winding loader matching sheetwalk/bench/surfaces.py Unrolled."""

    def __init__(self, windings_dir: Path, axis_fn, sense: int, *, input_scale: float = 1.0) -> None:
        self.axis_fn = axis_fn
        self.sense = 1 if int(sense) >= 0 else -1
        self.input_scale = float(input_scale)
        self.images: dict[int, list[np.ndarray]] = {}
        self.sure: dict[int, np.ndarray] = {}
        self.cert: dict[int, np.ndarray] = {}
        self.heights: dict[int, tuple[np.ndarray, np.ndarray]] = {}
        self.sure_scale = 1.0
        self.cert_scale = 1.0

        dirs = sorted(p for p in windings_dir.iterdir() if p.is_dir() and re.match(r"^w\d+(_\d+)?$", p.name) and (p / "x.tif").exists())
        if not dirs:
            raise RuntimeError(f"No wNNN tifxyz directories found under {windings_dir}")

        # Detect [0,1] vs [0,100] scale for confidence.tif / certificate.tif from middle winding
        probe = dirs[len(dirs) // 2]
        if (probe / "confidence.tif").exists():
            c_arr = tifffile.imread(probe / "confidence.tif")
            if np.issubdtype(c_arr.dtype, np.floating) and float(np.nanmax(c_arr)) <= 1.001:
                self.sure_scale = 100.0
        if (probe / "certificate.tif").exists():
            k_arr = tifffile.imread(probe / "certificate.tif")
            if np.issubdtype(k_arr.dtype, np.floating) and float(np.nanmax(k_arr)) <= 1.001:
                self.cert_scale = 100.0

        # Group pieces sharing winding integer (for wNNN or wNNN_R)
        self.pieces: list[tuple[int, Path]] = []
        for p in dirs:
            m = re.match(r"^w(\d+)", p.name)
            if not m:
                continue
            self.pieces.append((int(m.group(1)), p))

        z_mins, z_maxs = [], []
        for idx, (num, place) in enumerate(self.pieces):
            imgs = [tifffile.imread(place / f"{c}.tif").astype(np.float32) * self.input_scale for c in "zyx"]
            # Handle sentinel <=0 cleanly (keep float32 in memory for speed vs compressed TIFFs)
            self.images[idx] = imgs
            if (place / "confidence.tif").exists():
                self.sure[idx] = tifffile.imread(place / "confidence.tif").astype(np.float32) * self.sure_scale
            if (place / "certificate.tif").exists():
                self.cert[idx] = tifffile.imread(place / "certificate.tif").astype(np.float32) * self.cert_scale
            z = np.where((imgs[0] > 0.0) & (imgs[1] > 0.0) & (imgs[2] > 0.0), imgs[0], np.nan)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)
                lo = np.nanmin(z, axis=1)
                hi = np.nanmax(z, axis=1)
            self.heights[idx] = (lo, hi)
            if np.isfinite(lo).any():
                z_mins.append(float(np.nanmin(lo)))
            if np.isfinite(hi).any():
                z_maxs.append(float(np.nanmax(hi)))

        if not z_mins:
            raise RuntimeError(f"All windings under {windings_dir} have zero valid points.")
        self.z_range = (min(z_mins) + NEAR, max(z_maxs) - NEAR)

    def _turn(self, pts: np.ndarray) -> np.ndarray:
        return h2h._turn_angle(pts, self.axis_fn, self.sense)

    def build_slab(self, lo: float, hi: float):
        parts_pts: list[np.ndarray] = []
        parts_nrm: list[np.ndarray] = []
        parts_run: list[np.ndarray] = []
        parts_sure: list[np.ndarray] = []
        parts_cert: list[np.ndarray] = []
        for idx, (num, _) in enumerate(self.pieces):
            r_lo, r_hi = self.heights[idx]
            rows = np.flatnonzero((r_hi >= lo) & (r_lo < hi))
            if len(rows) < 2:
                continue
            sl = slice(int(rows[0]), int(rows[-1]) + 1)
            mesh = np.stack([im[sl] for im in self.images[idx]], axis=-1).astype(np.float64)
            ok = (mesh > 0.0).all(axis=-1)
            mesh[~ok] = np.nan
            if min(mesh.shape[:2]) < 2 or ok.sum() < 4:
                continue
            turns = np.full(mesh.shape[:2], np.nan, dtype=np.float64)
            turns[ok] = self._turn(mesh[ok])
            turns = _follow_turns(turns)
            with np.errstate(all="ignore"):
                g0 = np.gradient(mesh, axis=0)
                g1 = np.gradient(mesh, axis=1)
                across = np.cross(g0, g1)
                nlen = np.linalg.norm(across, axis=-1, keepdims=True)
                across = across / nlen
            good = np.isfinite(across).all(axis=-1) & np.isfinite(turns)
            if not good.any():
                continue
            t_good = turns[good]
            running = float(num) + t_good - np.round(float(np.median(t_good)) - 0.5)
            sure_arr = self.sure[idx][sl] if idx in self.sure else np.zeros(mesh.shape[:2], dtype=np.float32)
            cert_arr = self.cert[idx][sl] if idx in self.cert else np.zeros(mesh.shape[:2], dtype=np.float32)
            parts_pts.append(mesh[good].astype(np.float32))
            parts_nrm.append(across[good].astype(np.float32))
            parts_run.append(running.astype(np.float64))
            parts_sure.append(sure_arr[good].astype(np.float32))
            parts_cert.append(cert_arr[good].astype(np.float32))
        if not parts_pts:
            return None
        pts = np.concatenate(parts_pts, axis=0)
        nrm = np.concatenate(parts_nrm, axis=0)
        run = np.concatenate(parts_run, axis=0)
        sure = np.concatenate(parts_sure, axis=0)
        cert = np.concatenate(parts_cert, axis=0)
        return pts, nrm, run, sure, cert, cKDTree(pts)

    def lookup(self, points: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        n = len(points)
        away = np.full(n, np.inf, dtype=np.float64)
        winding = np.zeros(n, dtype=np.float64)
        sure_out = np.zeros(n, dtype=np.float64)
        cert_out = np.zeros(n, dtype=np.float64)
        if n == 0:
            return away, winding, sure_out, cert_out
        z_start = max(float(points[:, 0].min()), self.z_range[0])
        z_end = float(points[:, 0].max()) + 1.0
        for low in np.arange(z_start, z_end, SLAB):
            here = np.flatnonzero((points[:, 0] >= low) & (points[:, 0] < low + SLAB))
            if not len(here):
                continue
            slab = self.build_slab(float(low) - SLAB_PAD, float(low) + SLAB + SLAB_PAD)
            if slab is None:
                continue
            s_pts, s_nrm, s_run, s_sure, s_cert, tree = slab
            for chunk in np.array_split(here, len(here) // 50_000 + 1):
                qp = points[chunk]
                d_eucl, idx = tree.query(qp, k=12, distance_upper_bound=NEAR + 6.0, workers=4)
                none = ~np.isfinite(d_eucl)
                idx_safe = np.where(none, 0, idx)
                diff = qp[:, None, :] - s_pts[idx_safe]
                across = np.abs(np.einsum("nkc,nkc->nk", diff, s_nrm[idx_safe]))
                none |= (d_eucl * d_eucl - across * across) > (BESIDE * BESIDE)
                across[none] = np.inf
                best_k = np.argmin(across, axis=1)
                row_i = np.arange(len(chunk))
                best_v = idx_safe[row_i, best_k]
                best_a = across[row_i, best_k]
                aside = self._turn(qp) - self._turn(s_pts[best_v])
                away[chunk] = best_a
                winding[chunk] = s_run[best_v] + aside - np.round(aside)
                sure_out[chunk] = s_sure[best_v]
                cert_out[chunk] = s_cert[best_v]
        return away, winding, sure_out, cert_out


def _judge(number: np.ndarray, away: np.ndarray, winding: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Verbatim sheetwalk/bench/atlas.py judge()."""
    on = away < THICK
    same = np.zeros(len(number), dtype=bool)
    for n in np.unique(number[on]):
        patch = number == n
        same[patch] = np.abs(winding[patch] - np.median(winding[patch & on])) < 0.5
    return on, same


def _score_bundle(
    scroll: str,
    bundle_dir: Path,
    scroll_rec: dict[str, Any],
    *,
    input_scale: float = 1.0,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    stats_p = bundle_dir / "stats.json"
    umb_p = bundle_dir / "umbilicus.json"
    windings_dir = bundle_dir / "windings" if (bundle_dir / "windings").is_dir() else bundle_dir
    if not stats_p.exists():
        raise FileNotFoundError(f"Missing stats.json in {bundle_dir}")
    stats = json.loads(stats_p.read_text())

    # Strict Grand Prize compliance check
    eligible = bool(is_eligible_scroll(scroll))
    geom_only = stats.get("geometry_only")
    if eligible and geom_only is not True:
        raise RuntimeError(
            f"Compliance violation: eligible scroll {scroll} bundle {bundle_dir} has geometry_only={geom_only!r}"
        )

    bundle_vol_id = str(stats.get("volume_id") or "")
    atlas_scan_id = str(scroll_rec["atlas_scan_id"])

    patch_npz = ATLAS15K_CACHE_DIR / f"patches_{scroll}.npz"
    if not patch_npz.exists():
        _cache_scroll_patches(scroll_rec, force=False)
    if not patch_npz.exists():
        return {"scroll": scroll, "status": "no_allowed_patches"}

    with np.load(patch_npz, allow_pickle=False) as d:
        raw_pts = d["points_zyx"].astype(np.float64)
        number = d["patch_idx"].astype(np.int32)
        n_patches = int(len(d["patch_ids"]))
        allowed_rows = int(d["allowed_rows"])
        excluded_rows = int(d["excluded_rows"])
        total_rows = int(d["total_rows"])
        if int(d["excluded_seen_in_rgs"]) != excluded_rows:
            pass  # Row-group subset accounting; shard totals live in total/allowed/excluded_rows

    try:
        pts, tx_used = _into_ours(scroll, raw_pts, bundle_vol_id=bundle_vol_id, atlas_scan_id=atlas_scan_id)
    except RuntimeError as e:
        return {
            "scroll": scroll,
            "status": "skipped_scan_mismatch",
            "reason": str(e),
            "atlas_scan_id": atlas_scan_id,
            "bundle_volume_id": bundle_vol_id,
            "total_rows": total_rows,
            "allowed_rows": allowed_rows,
            "excluded_rows": excluded_rows,
        }

    # Resolve umbilicus.json & winding chirality sense
    if not umb_p.exists():
        for cand in (CACHE_ROOT / "fibers" / scroll / "umbilicus.json", CACHE_ROOT / "sheetwalk" / scroll / "umbilicus.json"):
            if cand.exists():
                umb_p = cand
                break
    if not umb_p.exists():
        return {"scroll": scroll, "status": "skipped_missing_umbilicus", "bundle_dir": str(bundle_dir)}

    diag = stats.get("diagnostics") or {}
    sense = diag.get("chirality")
    if sense is None:
        sense = stats.get("spiral_outward_sense", h2h.FIBRE_SCROLL_SENSE.get(scroll, 1))
    axis_fn, sense_i = h2h._load_axis_callable(umb_p, scale=1.0, sense=int(sense))

    unrolled = AtlasUnrolled(windings_dir, axis_fn, sense_i, input_scale=input_scale)
    away, winding, sure, cert = unrolled.lookup(pts)
    on, same = _judge(number, away, winding)
    firm = on & (sure >= SURE)
    cert_firm = on & (cert >= SURE)

    ch_pts = h2h.chance_shift_points(pts, number, seed=1)
    ch_away, ch_winding, ch_sure, _ = unrolled.lookup(ch_pts)
    ch_on, ch_same = _judge(number, ch_away, ch_winding)
    ch_firm = ch_on & (ch_sure >= SURE)

    on_pct = 100.0 * float(on.mean())
    w20_pct = 100.0 * float(np.isfinite(away).mean())
    ch_on_pct = 100.0 * float(ch_on.mean())
    same_pct = 100.0 * float(same[on].mean()) if on.any() else 0.0
    ch_same_pct = 100.0 * float(ch_same[ch_on].mean()) if ch_on.any() else 0.0
    firm_same_pct = 100.0 * float(same[firm].mean()) if firm.any() else None
    firm_share_pct = 100.0 * float(firm.sum() / on.sum()) if on.any() else 0.0
    cert_firm_same_pct = 100.0 * float(same[cert_firm].mean()) if cert_firm.any() else None
    cert_firm_share_pct = 100.0 * float(cert_firm.sum() / on.sum()) if on.any() else 0.0

    # Separate full-scroll vs in-bundle-z-range slice (critical for partial-height runs like z=3072..7936)
    bz0 = float(unrolled.z_range[0] - NEAR)
    bz1 = float(unrolled.z_range[1] + NEAR)
    in_bz = (pts[:, 0] >= bz0) & (pts[:, 0] <= bz1)
    on_bz = on & in_bz
    firm_bz = firm & in_bz
    ch_on_bz = ch_on & in_bz
    on_bz_pct = 100.0 * float(on[in_bz].mean()) if in_bz.any() else None
    w20_bz_pct = 100.0 * float(np.isfinite(away[in_bz]).mean()) if in_bz.any() else None
    ch_on_bz_pct = 100.0 * float(ch_on[in_bz].mean()) if in_bz.any() else None
    same_bz_pct = 100.0 * float(same[on_bz].mean()) if on_bz.any() else None
    ch_same_bz_pct = 100.0 * float(ch_same[ch_on_bz].mean()) if ch_on_bz.any() else None
    firm_same_bz_pct = 100.0 * float(same[firm_bz].mean()) if firm_bz.any() else None

    ci_on = h2h.bootstrap_group_ci(on, number, n_resamples=BOOTSTRAP_DRAWS, seed=0)
    ci_on_bz = h2h.bootstrap_group_ci(on[in_bz], number[in_bz], n_resamples=BOOTSTRAP_DRAWS, seed=0) if in_bz.any() else None
    ci_same = h2h.bootstrap_group_ci(same[on], number[on], n_resamples=BOOTSTRAP_DRAWS, seed=0) if on.any() else None
    ci_firm_same = (
        h2h.bootstrap_group_ci(same[firm], number[firm], n_resamples=BOOTSTRAP_DRAWS, seed=0)
        if firm.any()
        else None
    )

    return {
        "scroll": scroll,
        "status": "ok",
        "bundle_dir": str(bundle_dir),
        "bundle_volume_id": bundle_vol_id,
        "atlas_scan_id": atlas_scan_id,
        "transform_used": tx_used,
        "sense_used": sense_i,
        "eligible_grand_prize": eligible,
        "geometry_only": geom_only,
        "in_herculex_10": scroll in HERCULEX_10_SCROLLS,
        "sure_scale_applied": unrolled.sure_scale,
        "cert_scale_applied": unrolled.cert_scale,
        "n_windings_pieces": len(unrolled.pieces),
        "bundle_z_range": [round(bz0, 1), round(bz1, 1)],
        "total_rows": total_rows,
        "allowed_rows": allowed_rows,
        "excluded_rows": excluded_rows,
        "n_patches": n_patches,
        "n_points": int(len(pts)),
        "n_points_in_bundle_z": int(in_bz.sum()),
        "in_bundle_z_pct": round(100.0 * float(in_bz.mean()), 2),
        "n_on": int(on.sum()),
        "n_same_on": int(same[on].sum()),
        "n_firm": int(firm.sum()),
        "n_same_firm": int(same[firm].sum()),
        "n_cert_firm": int(cert_firm.sum()),
        "n_same_cert_firm": int(same[cert_firm].sum()),
        "n_ch_on": int(ch_on.sum()),
        "n_ch_same_on": int(ch_same[ch_on].sum()),
        "on_pct": round(on_pct, 2),
        "within_20_pct": round(w20_pct, 2),
        "chance_on_pct": round(ch_on_pct, 2),
        "on_above_chance_pp": round(on_pct - ch_on_pct, 2),
        "on_in_bundle_z_pct": round(on_bz_pct, 2) if on_bz_pct is not None else None,
        "within_20_in_bundle_z_pct": round(w20_bz_pct, 2) if w20_bz_pct is not None else None,
        "chance_on_in_bundle_z_pct": round(ch_on_bz_pct, 2) if ch_on_bz_pct is not None else None,
        "on_in_bundle_z_above_chance_pp": round(on_bz_pct - ch_on_bz_pct, 2) if (on_bz_pct is not None and ch_on_bz_pct is not None) else None,
        "same_pct": round(same_pct, 2),
        "chance_same_pct": round(ch_same_pct, 2),
        "same_above_chance_pp": round(same_pct - ch_same_pct, 2),
        "same_in_bundle_z_pct": round(same_bz_pct, 2) if same_bz_pct is not None else None,
        "chance_same_in_bundle_z_pct": round(ch_same_bz_pct, 2) if ch_same_bz_pct is not None else None,
        "same_in_bundle_z_above_chance_pp": round(same_bz_pct - ch_same_bz_pct, 2) if (same_bz_pct is not None and ch_same_bz_pct is not None) else None,
        "firm_same_pct": round(firm_same_pct, 2) if firm_same_pct is not None else None,
        "firm_same_in_bundle_z_pct": round(firm_same_bz_pct, 2) if firm_same_bz_pct is not None else None,
        "firm_share_pct": round(firm_share_pct, 2),
        "chance_firm_same_pct": round(100.0 * float(ch_same[ch_firm].mean()), 2) if ch_firm.any() else None,
        "cert_firm_same_pct": round(cert_firm_same_pct, 2) if cert_firm_same_pct is not None else None,
        "cert_firm_share_pct": round(cert_firm_share_pct, 2),
        "ci_on": ci_on,
        "ci_on_in_bundle_z": ci_on_bz,
        "ci_same": ci_same,
        "ci_firm_same": ci_firm_same,
        "elapsed_s": round(time.perf_counter() - t0, 2),
    }


def _aggregate_rows(rows: list[dict[str, Any]]) -> dict[str, Any]:
    ok = [r for r in rows if r.get("status") == "ok"]
    if not ok:
        return {"n_scrolls": 0}
    tot_pts = sum(r["n_points"] for r in ok)
    tot_patches = sum(r["n_patches"] for r in ok)
    tot_on = sum(r["n_on"] for r in ok)
    tot_same_on = sum(r["n_same_on"] for r in ok)
    tot_firm = sum(r["n_firm"] for r in ok)
    tot_same_firm = sum(r["n_same_firm"] for r in ok)
    tot_cfirm = sum(r["n_cert_firm"] for r in ok)
    tot_same_cfirm = sum(r["n_same_cert_firm"] for r in ok)
    tot_ch_on = sum(r["n_ch_on"] for r in ok)
    tot_ch_same_on = sum(r["n_ch_same_on"] for r in ok)
    on_pct = 100.0 * tot_on / max(tot_pts, 1)
    ch_on_pct = 100.0 * tot_ch_on / max(tot_pts, 1)
    same_pct = 100.0 * tot_same_on / max(tot_on, 1)
    ch_same_pct = 100.0 * tot_ch_same_on / max(tot_ch_on, 1)
    return {
        "n_scrolls": len(ok),
        "n_patches": tot_patches,
        "n_points": tot_pts,
        "on_pct": round(on_pct, 2),
        "chance_on_pct": round(ch_on_pct, 2),
        "on_above_chance_pp": round(on_pct - ch_on_pct, 2),
        "same_pct": round(same_pct, 2),
        "chance_same_pct": round(ch_same_pct, 2),
        "same_above_chance_pp": round(same_pct - ch_same_pct, 2),
        "firm_same_pct": round(100.0 * tot_same_firm / tot_firm, 2) if tot_firm else None,
        "firm_share_pct": round(100.0 * tot_firm / tot_on, 2) if tot_on else 0.0,
        "cert_firm_same_pct": round(100.0 * tot_same_cfirm / tot_cfirm, 2) if tot_cfirm else None,
        "cert_firm_share_pct": round(100.0 * tot_cfirm / tot_on, 2) if tot_on else 0.0,
        "macro_mean_on_pct": round(float(np.mean([r["on_pct"] for r in ok])), 2),
        "macro_mean_same_pct": round(float(np.mean([r["same_pct"] for r in ok])), 2),
        "macro_mean_on_above_chance_pp": round(float(np.mean([r["on_above_chance_pp"] for r in ok])), 2),
        "macro_mean_same_above_chance_pp": round(float(np.mean([r["same_above_chance_pp"] for r in ok])), 2),
    }


def _collect_bundles(args: argparse.Namespace) -> list[tuple[str, Path]]:
    out: dict[str, Path] = {}
    if args.bundles_dir:
        root = Path(args.bundles_dir)
        if root.is_dir():
            for p in sorted(root.iterdir()):
                if not p.is_dir():
                    continue
                sc = p.name
                for cand in (p / sc, p / "extracted" / sc, p):
                    if (cand / "windings").is_dir() and (cand / "stats.json").exists():
                        out[sc] = cand
                        break
    for item in args.bundle or []:
        if "=" not in item:
            raise ValueError(f"--bundle must be SCROLL=PATH, got {item!r}")
        sc, raw_p = item.split("=", 1)
        sc = sc.strip()
        p = Path(raw_p)
        for cand in (p / sc, p / "extracted" / sc):
            if (cand / "windings").is_dir() and (cand / "stats.json").exists():
                p = cand
                break
        out[sc] = p
    return sorted(out.items())


def _mode_score(args: argparse.Namespace) -> dict[str, Any]:
    disc = _load_discovery()
    by_name = {r["scroll"]: r for r in disc["scrolls"]}
    bundles = _collect_bundles(args)
    if not bundles:
        raise RuntimeError("No bundles provided (pass --bundles-dir and/or --bundle SCROLL=PATH).")

    rows: list[dict[str, Any]] = []
    for sc, bdir in bundles:
        if sc not in by_name:
            print(f"  [skip] {sc}: not in ATLAS-15k", flush=True)
            continue
        rec = by_name[sc]
        if rec["allowed_rows"] <= 0:
            rows.append(
                {
                    "scroll": sc,
                    "status": "excluded_zero_allowed_rows",
                    "total_rows": rec["total_rows"],
                    "allowed_rows": 0,
                    "excluded_rows": rec["excluded_rows"],
                }
            )
            continue
        print(f"[score] {sc} from {bdir} (allowed={rec['allowed_rows']}, excl={rec['excluded_rows']})...", flush=True)
        r = _score_bundle(sc, bdir, rec, input_scale=float(args.input_scale))
        rows.append(r)
        if r.get("status") == "ok":
            print(
                f"  {sc:12s} | on={r['on_pct']:5.1f}% (ch {r['chance_on_pct']:4.1f}%, {r['on_above_chance_pp']:+5.1f}pp) "
                f"| same={r['same_pct']:5.1f}% (ch {r['chance_same_pct']:4.1f}%, {r['same_above_chance_pp']:+5.1f}pp) "
                f"| firm={r['firm_same_pct']}% ({r['firm_share_pct']:.1f}%) "
                f"| cert_firm={r['cert_firm_same_pct']}% ({r['cert_firm_share_pct']:.1f}%) "
                f"[{r['elapsed_s']:.1f}s]",
                flush=True,
            )
        else:
            print(f"  {sc:12s} | {r.get('status')}: {r.get('reason', '')}", flush=True)

    ok_rows = [r for r in rows if r.get("status") == "ok"]
    hx_rows = [r for r in ok_rows if r.get("in_herculex_10")]
    geom_verified = [r["scroll"] for r in ok_rows if r.get("geometry_only") is True]
    elig_ok = [r["scroll"] for r in ok_rows if r.get("eligible_grand_prize")]
    return {
        "schema": "atlas15k_multiscroll_bench_v1",
        "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "dataset": "Qualzz20/ATLAS-15k",
        "protocol": {
            "reference": "sheetwalk/bench/atlas.py + surfaces.py verbatim",
            "every": EVERY,
            "thick_vox": THICK,
            "near_vox": NEAR,
            "beside_vox": BESIDE,
            "sure_threshold_pct": SURE,
            "bootstrap_resamples": BOOTSTRAP_DRAWS,
            "input_scale": float(args.input_scale),
        },
        "atlas15k_compliance_audit": {
            "n_shards": disc["n_shards_scanned"],
            "total_rows": disc["total_rows"],
            "allowed_rows": disc["allowed_rows"],
            "excluded_rows": disc["excluded_rows"],
            "scored_scrolls_total_rows": sum(r.get("total_rows", 0) for r in rows),
            "scored_scrolls_allowed_rows": sum(r.get("allowed_rows", 0) for r in rows),
            "scored_scrolls_excluded_rows": sum(r.get("excluded_rows", 0) for r in rows),
            "eligible_scrolls_scored": elig_ok,
            "geometry_only_verified_scrolls": geom_verified,
            "compliance_100pct_geometry_only": len(geom_verified) == len(ok_rows),
        },
        "published_baselines": PUBLISHED_BASELINES,
        "aggregate_all_scored": _aggregate_rows(ok_rows),
        "aggregate_herculex_10_subset": _aggregate_rows(hx_rows),
        "per_scroll": rows,
    }


def _mode_atlas30k_pairs(args: argparse.Namespace) -> dict[str, Any]:
    """Evaluate ATLAS-30K positive same-continuous-surface pairs (fail-closed reserved-z guard).

    Note: Per ATLAS-30K README, ``pairs`` contains positive same-continuous-surface pairs only
    (``surface_a``, ``surface_b``, ``distance_mm``) with NO negative touching-sheet labels and NO
    ``3DINK_PRIZE_ALLOWED`` boolean column. Every surface row on an eligible scroll is verified
    fail-closed against ``get_reserved_z_range(scroll)`` before inclusion.
    """
    if not ATLAS30K_SURFACES_DIR.is_dir() or not ATLAS30K_PAIRS_PARQUET.exists():
        return {
            "schema": "atlas30k_pairs_v1",
            "status": "skipped_missing_cache",
            "reason": "Missing atlas30k/surfaces or atlas30k/pairs parquet in community_eval cache.",
        }

    surf_files = sorted(ATLAS30K_SURFACES_DIR.glob("train-*.parquet"))
    if not surf_files:
        return {"schema": "atlas30k_pairs_v1", "status": "skipped_no_surface_shards"}

    t0 = time.perf_counter()
    total_rows = 0
    allowed_rows = 0
    excluded_rows = 0
    allowed_by_scroll: dict[str, list[dict[str, Any]]] = defaultdict(list)
    allowed_id_info: dict[str, dict[str, Any]] = {}
    res_cache: dict[str, tuple[int, int] | None] = {}

    for sf in surf_files:
        pf = pq.ParquetFile(sf)
        meta = pf.read(
            columns=["id", "scroll", "scan", "scan_level", "voxel_um", "box_min_xyz", "box_max_xyz", "centre_xyz", "group_uuid", "dist_emb_ready"]
        ).to_pydict()
        for i in range(len(meta["id"])):
            total_rows += 1
            sc = str(meta["scroll"][i])
            if sc not in res_cache:
                res_cache[sc] = get_reserved_z_range(sc) if is_eligible_scroll(sc) else None
            rz = res_cache[sc]
            bmax = meta["box_max_xyz"][i]
            lvl = int(meta["scan_level"][i])
            # Scale z bound check to level-0 if scan_level > 0
            z_hi_l0 = float(bmax[2]) * (2.0 ** lvl)
            if rz is not None and z_hi_l0 >= float(rz[0]):
                excluded_rows += 1
                continue
            allowed_rows += 1
            cxyz = meta["centre_xyz"][i]
            rec = {
                "id": str(meta["id"][i]),
                "scroll": sc,
                "scan_id": _extract_scan_id(str(meta["scan"][i])),
                "scan_level": lvl,
                "centre_zyx_l0": [float(cxyz[2]) * (2.0 ** lvl), float(cxyz[1]) * (2.0 ** lvl), float(cxyz[0]) * (2.0 ** lvl)],
                "group_uuid": str(meta["group_uuid"][i] or ""),
                "dist_emb_ready": bool(meta["dist_emb_ready"][i]),
            }
            allowed_by_scroll[sc].append(rec)
            allowed_id_info[rec["id"]] = rec

    # Load positive pairs whose BOTH endpoints are in our fail-closed allowed set
    p_tbl = pq.ParquetFile(ATLAS30K_PAIRS_PARQUET).read(columns=["surface_a", "surface_b", "distance_mm"]).to_pydict()
    total_pairs_global = len(p_tbl["surface_a"])
    pairs_by_scroll: dict[str, list[tuple[str, str, float]]] = defaultdict(list)
    for sa, sb, dm in zip(p_tbl["surface_a"], p_tbl["surface_b"], p_tbl["distance_mm"]):
        ia = allowed_id_info.get(str(sa))
        ib = allowed_id_info.get(str(sb))
        if ia is not None and ib is not None and ia["scroll"] == ib["scroll"]:
            pairs_by_scroll[ia["scroll"]].append((str(sa), str(sb), float(dm)))

    compliance = {
        "has_3dink_prize_allowed_column": False,
        "reserved_z_guard": "fail_closed get_reserved_z_range(scroll) on box_max_xyz[2] * 2**scan_level",
        "surface_shards_cached": len(surf_files),
        "total_rows": total_rows,
        "allowed_rows": allowed_rows,
        "excluded_rows": excluded_rows,
        "total_pairs_global": total_pairs_global,
        "pairs_both_endpoints_allowed_in_cache": int(sum(len(v) for v in pairs_by_scroll.values())),
        "scrolls_available": {sc: {"allowed_patches": len(v), "allowed_pairs": len(pairs_by_scroll.get(sc, []))} for sc, v in sorted(allowed_by_scroll.items())},
    }
    schema_note = (
        "ATLAS-30K pairs are positive same-continuous-surface pairs ONLY (surface_a, surface_b, distance_mm). "
        "No negative touching-sheet labels exist in ATLAS-30K README; touching_separated_pct and "
        "wrongly_merged_pct are intentionally null (use KOLLEMA v1.2 for negative touching-sheet separation)."
    )
    if args.audit_only or (not args.bundles_dir and not args.bundle):
        return {
            "schema": "atlas30k_pairs_v1",
            "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "status": "audit_only_ok",
            "schema_pair_polarity": "positive_only_same_continuous_surface",
            "schema_note": schema_note,
            "compliance": compliance,
            "elapsed_s": round(time.perf_counter() - t0, 2),
        }

    bundles = _collect_bundles(args)
    rng = np.random.default_rng(0)
    per_scroll: list[dict[str, Any]] = []
    for sc, bdir in bundles:
        plist = pairs_by_scroll.get(sc, [])
        if not plist:
            per_scroll.append({"scroll": sc, "status": "no_cached_allowed_pairs"})
            continue
        stats_p = bdir / "stats.json"
        umb_p = bdir / "umbilicus.json"
        wdir = bdir / "windings" if (bdir / "windings").is_dir() else bdir
        if not stats_p.exists():
            per_scroll.append({"scroll": sc, "status": "missing_stats_json"})
            continue
        st = json.loads(stats_p.read_text())
        if is_eligible_scroll(sc) and st.get("geometry_only") is not True:
            raise RuntimeError(f"Compliance violation: {sc} bundle has geometry_only={st.get('geometry_only')!r}")
        if not umb_p.exists():
            per_scroll.append({"scroll": sc, "status": "missing_umbilicus"})
            continue
        # Subsample allowed pairs if > max_pairs
        max_p = int(args.max_pairs)
        if len(plist) > max_p:
            idx_sel = rng.choice(len(plist), max_p, replace=False)
            plist = [plist[int(k)] for k in idx_sel]
        # Gather unique patch centres (in L0 frame)
        uniq_ids = sorted({sid for a, b, _ in plist for sid in (a, b)})
        id_to_i = {sid: idx for idx, sid in enumerate(uniq_ids)}
        pts = np.asarray([allowed_id_info[sid]["centre_zyx_l0"] for sid in uniq_ids], dtype=np.float64)
        sense = (st.get("diagnostics") or {}).get("chirality", st.get("spiral_outward_sense", 1))
        ax_fn, sense_i = h2h._load_axis_callable(umb_p, scale=1.0, sense=int(sense))
        unrolled = AtlasUnrolled(wdir, ax_fn, sense_i, input_scale=float(args.input_scale))
        away, winding, _, _ = unrolled.lookup(pts)
        on = away < THICK

        ia = np.asarray([id_to_i[a] for a, _, _ in plist], dtype=np.int32)
        ib = np.asarray([id_to_i[b] for _, b, _ in plist], dtype=np.int32)
        dists = np.asarray([d for _, _, d in plist], dtype=np.float64)
        grps = np.asarray([allowed_id_info[a]["group_uuid"] for a, _, _ in plist])
        both_on = on[ia] & on[ib]
        # Continuous winding equality within 0.5 wrap on same continuous sheet
        same_ok = np.abs(winding[ia] - winding[ib]) < 0.5
        m_ge10 = dists >= 10.0
        m_lt10 = dists < 10.0
        per_scroll.append(
            {
                "scroll": sc,
                "status": "ok",
                "geometry_only": st.get("geometry_only"),
                "n_pairs_evaluated": len(plist),
                "n_both_on": int(both_on.sum()),
                "both_on_pct": round(100.0 * float(both_on.mean()), 2),
                "same_sheet_correct_pct": round(100.0 * float(same_ok[both_on].mean()), 2) if both_on.any() else None,
                "same_sheet_lt10mm_pct": round(100.0 * float(same_ok[both_on & m_lt10].mean()), 2) if (both_on & m_lt10).any() else None,
                "same_sheet_ge10mm_pct": round(100.0 * float(same_ok[both_on & m_ge10].mean()), 2) if (both_on & m_ge10).any() else None,
                "touching_separated_pct": None,
                "wrongly_merged_pct": None,
                "ci_both_on": h2h.bootstrap_group_ci(both_on, grps, n_resamples=BOOTSTRAP_DRAWS, seed=0),
                "ci_same_sheet": h2h.bootstrap_group_ci(same_ok[both_on], grps[both_on], n_resamples=BOOTSTRAP_DRAWS, seed=0) if both_on.any() else None,
            }
        )

    return {
        "schema": "atlas30k_pairs_v1",
        "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "status": "ok",
        "schema_pair_polarity": "positive_only_same_continuous_surface",
        "schema_note": schema_note,
        "compliance": compliance,
        "per_scroll": per_scroll,
        "elapsed_s": round(time.perf_counter() - t0, 2),
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--mode", required=True, choices=("discover", "cache", "score", "atlas30k-pairs"))
    ap.add_argument("--scrolls", default="top15", help="Comma list, 'all', 'top15', 'herculex10', or 'local'.")
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--bundles-dir", type=Path, default=None)
    ap.add_argument("--bundle", action="append", default=[], help="Repeatable SCROLL=PATH override.")
    ap.add_argument("--input-scale", type=float, default=1.0)
    ap.add_argument("--audit-only", action="store_true")
    ap.add_argument("--max-pairs", type=int, default=10_000)
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()

    if args.mode == "discover":
        res = _discover(args)
        if args.out is not None:
            args.out.parent.mkdir(parents=True, exist_ok=True)
            args.out.write_text(json.dumps(res, indent=2) + "\n")
        return 0
    if args.mode == "cache":
        res = _mode_cache(args)
        out_p = args.out or (ATLAS15K_CACHE_DIR / "cache_manifest.json")
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(res, indent=2) + "\n")
        return 0
    if args.mode == "atlas30k-pairs":
        res = _mode_atlas30k_pairs(args)
        out_p = args.out or (RESULTS_DIR / "atlas_v62_atlas30k_pairs_summary.json")
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(res, indent=2) + "\n")
        print(f"[atlas30k-pairs] Wrote {out_p}", flush=True)
        return 0
    if args.mode == "score":
        res = _mode_score(args)
        out_p = args.out or (RESULTS_DIR / "atlas_v62_atlas15k_multiscroll_summary.json")
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(res, indent=2) + "\n")
        print(f"[score] Wrote {out_p}", flush=True)
        return 0
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
