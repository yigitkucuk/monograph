"""Task #2b: ATLAS-15k allowed-only Head-to-Head benchmark vs sheetwalk/HerculeX baselines.

Strictly filters Qualzz20/ATLAS-15k shard 0 to ``3DINK_PRIZE_ALLOWED == True``
(417 PHerc0125 + 189 PHerc0009B = 606 allowed; 210 False rows excluded), and
asserts fail-closed non-reserved z bounds via ``assert_crop_allowed`` before reading
any eligible Grand Prize scroll voxels. Runs strictly ``geometry_only=True`` (ZERO ink!).

Implements the exact point-to-triangle distance & letter-pair retention protocol of
``sheetwalk/bench/herculex.py`` (``EVERY=8``, ``SIDES=2.0``, ``THICK=4.0``, ``FAR=8.0``,
``ONE=24.0``, ``LETTER=(2.0, 3.0) mm``, ``TENTH=0.10``, ``QUARTER=0.25``,
``MOVES=-4..+4``, 10-60 vox transverse chance shifts, 2,000-resample cluster bootstrap
95% CIs by patch). Also computes ``atlas.py``-style per-patch winding consistency and
shared-sheet collision rate (<4 vox).

Note on published baseline attribution (verbatim from sheetwalk/docs/how_right.md):
  - All 10 scrolls vs HerculeX (3,331 patches, 2,554,696 pts):
      sheetwalk 1.1.0: 84.7% within 4 vox (chance 54%, 95% CI 82.5-86.3)
      HerculeX:        70.3% within 4 vox (chance 43%, 95% CI 68.3-72.2)
  - PHerc0125 (1,038 patches, how_right.md line 384):
      sheetwalk 1.1.0: 86% within 4 vox (chance 58%)
      turncount:       57% within 4 vox (chance 36%)

Usage:
    /Users/yigitkucuk/Documents/marrow/.vesuvius-cache/venv/bin/python \
        benchmarks/run_atlas15k_and_cert_bench.py --dry-run
    /Users/yigitkucuk/Documents/marrow/.vesuvius-cache/venv/bin/python \
        benchmarks/run_atlas15k_and_cert_bench.py
"""
from __future__ import annotations

import argparse
import gc
import json
import re
import resource
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow.parquet as pq
import tifffile
from scipy.spatial import cKDTree

TRACK_ROOT = Path(__file__).resolve().parents[1]
if str(TRACK_ROOT) not in sys.path:
    sys.path.insert(0, str(TRACK_ROOT))
if str(TRACK_ROOT / "benchmarks") not in sys.path:
    sys.path.insert(0, str(TRACK_ROOT / "benchmarks"))

import run_community_h2h_bench as h2h  # noqa: E402
from recto_snap._standalone_io import S3ZarrClient, assert_crop_allowed  # noqa: E402
from recto_snap.whole_scroll import (  # noqa: E402
    WholeScrollConfig,
    export_whole_scroll_bundle,
    unwrap_whole_scroll,
)

CACHE_ROOT = Path("/Users/yigitkucuk/Documents/marrow/.vesuvius-cache/community_eval")
ATLAS_PARQUET = CACHE_ROOT / "atlas15k/data/train-00000-of-00018.parquet"
HOW_RIGHT_MD = CACHE_ROOT / "refs/sheetwalk/docs/how_right.md"
SCORER_CAL_JSON = CACHE_ROOT / "scorer_calibration.json"
EXPORT_DIR = CACHE_ROOT / "v6_exports/PHerc0125_atlas15k_z6992"
OUT_JSON = TRACK_ROOT / "results/atlas15k_h2h_summary.json"

P125_SCROLL = "PHerc0125"
P125_VOLUME_ID = "20250821151825"
P125_VOXEL_UM = 9.362
P125_CT_ZARR = "PHerc0125/volumes/20250821151825-9.362um-1.2m-113keV-masked.zarr/"
P125_M7_ZARR = "PHerc0125/representations/predictions/surfaces/20250821151825-surface-20260413222639-surface-m7-L0-th0.2.zarr/"
P125_RESERVED_START = 13893

# Verbatim constants from sheetwalk/bench/herculex.py & atlas.py
EVERY = 8
THICK = 4.0
FAR = 8.0
SIDES = 2.0
ONE = 24.0
PLACES = 4
DRAWN = 600
KEPT = 150
LETTER_MM = (2.0, 3.0)
TENTH = 0.10
QUARTER = 0.25
MOVES = np.arange(-4, 5)
BOOTSTRAP_DRAWS = 2000


def _rss_mb() -> float:
    return float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss) / (
        1e6 if sys.platform == "darwin" else 1e3
    )


def _point_to_tri_nearest(
    p: np.ndarray, a: np.ndarray, b: np.ndarray, c: np.ndarray
) -> tuple[float, float]:
    """Exact barycentric weights (v, w) of nearest point on triangle abc to p."""
    ab = b - a
    ac = c - a
    ap = p - a
    d1 = float(np.dot(ab, ap))
    d2 = float(np.dot(ac, ap))
    if d1 <= 0.0 and d2 <= 0.0:
        return 0.0, 0.0
    bp = p - b
    d3 = float(np.dot(ab, bp))
    d4 = float(np.dot(ac, bp))
    if d3 >= 0.0 and d4 <= d3:
        return 1.0, 0.0
    vc = d1 * d4 - d3 * d2
    if vc <= 0.0 and d1 >= 0.0 and d3 <= 0.0:
        return d1 / (d1 - d3), 0.0
    cp = p - c
    d5 = float(np.dot(ab, cp))
    d6 = float(np.dot(ac, cp))
    if d6 >= 0.0 and d5 <= d6:
        return 0.0, 1.0
    vb = d5 * d2 - d1 * d6
    if vb <= 0.0 and d2 >= 0.0 and d6 <= 0.0:
        return 0.0, d2 / (d2 - d6)
    va = d3 * d6 - d5 * d4
    if va <= 0.0 and (d4 - d3) >= 0.0 and (d5 - d6) >= 0.0:
        w = (d4 - d3) / ((d4 - d3) + (d5 - d6))
        return 1.0 - w, w
    whole = va + vb + vc
    if whole <= 0.0:
        return 0.0, 0.0
    return vb / whole, vc / whole


def _collect_allowed_patches(
    parquet_path: Path,
    scroll: str,
    box_zyx: tuple[int, int, int, int, int, int],
    *,
    reserved_z_start: int | None = None,
    margin_vox: int = 4,
) -> tuple[dict[str, Any], list[tuple[int, np.ndarray]]]:
    """Load ATLAS-15k parquet strictly filtering 3DINK_PRIZE_ALLOWED == True."""
    pf = pq.ParquetFile(parquet_path)
    meta_tbl = pf.read(
        columns=[
            "id",
            "scroll",
            "scan",
            "voxel_um",
            "box_min_xyz",
            "box_max_xyz",
            "3DINK_PRIZE_ALLOWED",
        ]
    ).to_pydict()
    n_total = len(meta_tbl["id"])
    counts = Counter((meta_tbl["scroll"][i], bool(meta_tbl["3DINK_PRIZE_ALLOWED"][i])) for i in range(n_total))
    z0, z1, y0, y1, x0, x1 = box_zyx

    sel_rows: list[int] = []
    excluded_reserved = 0
    for i in range(n_total):
        if meta_tbl["scroll"][i] != scroll:
            continue
        if not bool(meta_tbl["3DINK_PRIZE_ALLOWED"][i]):
            continue
        bmin = meta_tbl["box_min_xyz"][i]
        bmax = meta_tbl["box_max_xyz"][i]
        if reserved_z_start is not None and float(bmax[2]) >= float(reserved_z_start):
            excluded_reserved += 1
            continue
        if (
            float(bmax[2]) >= z0 + margin_vox
            and float(bmin[2]) < z1 - margin_vox
            and float(bmax[1]) >= y0 + margin_vox
            and float(bmin[1]) < y1 - margin_vox
            and float(bmax[0]) >= x0 + margin_vox
            and float(bmin[0]) < x1 - margin_vox
        ):
            sel_rows.append(i)

    audit = {
        "parquet_path": str(parquet_path),
        "shard_rows_total": int(n_total),
        "shard_allowed_true_total": int(sum(v for (_, al), v in counts.items() if al)),
        "shard_allowed_false_excluded": int(sum(v for (_, al), v in counts.items() if not al)),
        "by_scroll_and_allowed": {f"{s}__allowed_{al}": int(v) for (s, al), v in sorted(counts.items())},
        "target_scroll": scroll,
        "excluded_by_reserved_z_check": int(excluded_reserved),
        "n_patches_overlapping_box": int(len(sel_rows)),
        "box_zyx": [z0, z1, y0, y1, x0, x1],
        "margin_vox": int(margin_vox),
    }

    if not sel_rows:
        return audit, []

    xyz_tbl = pf.read(columns=["x", "y", "z"])
    patches: list[tuple[int, np.ndarray]] = []
    for row_i in sel_rows:
        gx = np.asarray(xyz_tbl["x"][row_i].as_py(), dtype=np.float64)[::EVERY, ::EVERY]
        gy = np.asarray(xyz_tbl["y"][row_i].as_py(), dtype=np.float64)[::EVERY, ::EVERY]
        gz = np.asarray(xyz_tbl["z"][row_i].as_py(), dtype=np.float64)[::EVERY, ::EVERY]
        nodes = np.stack([gz, gy, gx], axis=-1)
        ok = (nodes > 0.0).all(axis=-1)
        if reserved_z_start is not None:
            ok &= nodes[..., 0] < float(reserved_z_start)
        ok &= (
            (nodes[..., 0] >= z0 + margin_vox)
            & (nodes[..., 0] < z1 - margin_vox)
            & (nodes[..., 1] >= y0 + margin_vox)
            & (nodes[..., 1] < y1 - margin_vox)
            & (nodes[..., 2] >= x0 + margin_vox)
            & (nodes[..., 2] < x1 - margin_vox)
        )
        nodes[~ok] = np.nan
        if int(ok.sum()) >= 1:
            patches.append((int(row_i), nodes))
    audit["n_patches_with_nodes_in_box"] = int(len(patches))
    return audit, patches


def _letter_pairs(nodes: np.ndarray, voxel_um: float, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    """Sample patch node pairs 2-3 mm apart along the grid (verbatim herculex.py)."""
    there = np.isfinite(nodes).all(axis=-1)
    at = np.argwhere(there)
    if len(at) < 2:
        return np.zeros((0, 2), dtype=np.int32), np.zeros(0, dtype=np.float64)
    a = rng.integers(0, len(at), DRAWN)
    b = (a + rng.integers(1, len(at), DRAWN)) % len(at)
    steps = np.ceil(2.0 * np.hypot(*(at[b] - at[a]).T))
    max_s = int(steps.max())
    if max_s < 1:
        return np.zeros((0, 2), dtype=np.int32), np.zeros(0, dtype=np.float64)
    share = np.minimum(np.arange(max_s + 1) / steps[:, None], 1.0)
    place = at[a, None] + share[..., None] * (at[b] - at[a])[:, None]
    corner = np.minimum(np.floor(place).astype(np.int32), np.array(there.shape) - 2).clip(0)
    part = place - corner
    line = np.zeros(place.shape[:2] + (3,), dtype=np.float64)
    inside = np.ones(place.shape[:2], dtype=bool)
    safe = np.nan_to_num(nodes)
    for i in (0, 1):
        for j in (0, 1):
            r = np.minimum(corner[..., 0] + i, there.shape[0] - 1)
            c = np.minimum(corner[..., 1] + j, there.shape[1] - 1)
            weight = np.abs(1 - i - part[..., 0]) * np.abs(1 - j - part[..., 1])
            inside &= there[r, c] | (weight < 1e-9)
            line += weight[..., None] * safe[r, c]
    dist = np.linalg.norm(np.diff(line, axis=1), axis=-1).sum(axis=1)
    lo = LETTER_MM[0] * 1000.0 / voxel_um
    hi = LETTER_MM[1] * 1000.0 / voxel_um
    good = np.flatnonzero(inside.all(axis=1) & (dist >= lo) & (dist <= hi))[:KEPT]
    if not len(good):
        return np.zeros((0, 2), dtype=np.int32), np.zeros(0, dtype=np.float64)
    return np.column_stack([a[good], b[good]]).astype(np.int32), dist[good]


def _load_exported_windings(export_dir: Path) -> list[tuple[int, np.ndarray, np.ndarray, np.ndarray, np.ndarray]]:
    """Load exported wNNN/{z,y,x,confidence}.tif meshes."""
    windings: list[tuple[int, np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = []
    search_root = export_dir / "windings" if (export_dir / "windings").is_dir() else export_dir
    for d in sorted(search_root.iterdir()):
        if not d.is_dir() or not (d / "x.tif").exists():
            continue
        m = re.search(r"(\d+)$", d.name)
        num = int(m.group(1)) if m else len(windings)
        z = tifffile.imread(d / "z.tif").astype(np.float64)
        y = tifffile.imread(d / "y.tif").astype(np.float64)
        x = tifffile.imread(d / "x.tif").astype(np.float64)
        conf_p = d / "confidence.tif"
        sure = tifffile.imread(conf_p).astype(np.float64) if conf_p.exists() else np.zeros(z.shape, dtype=np.float64)
        windings.append((num, z, y, x, sure))
    return windings


def _eval_herculex_geometry(
    windings: list[tuple[int, np.ndarray, np.ndarray, np.ndarray, np.ndarray]],
    points_zyx: np.ndarray,
    *,
    sides: float = SIDES,
) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    """Exact point-to-triangle distance & flat-sheet place extraction matching herculex.py."""
    n_pts = len(points_zyx)
    away = np.full(n_pts, np.inf, dtype=np.float64)
    moved = np.full((n_pts, len(MOVES)), np.inf, dtype=np.float64)
    where = np.full((n_pts, PLACES, 2), np.nan, dtype=np.float64)
    sheet = np.full((n_pts, PLACES), -1, dtype=np.int64)
    sure_out = np.zeros(n_pts, dtype=np.float64)
    found = np.zeros(n_pts, dtype=np.int64)

    # Estimate global grid step from first valid winding (matching herculex.py ours())
    step = None
    for _, z, y, x, _ in windings:
        there = (z > 0) & (y > 0) & (x > 0)
        if there.shape[1] > 1 and (there[:, 1:] & there[:, :-1]).any():
            apart = np.linalg.norm(np.diff(np.stack([z, y, x], axis=-1), axis=1), axis=-1)
            step = float(np.round(np.median(apart[there[:, 1:] & there[:, :-1]])))
            if step > 0:
                break
    if step is None or step <= 0:
        raise RuntimeError("Could not determine mesh grid step from exported windings.")
    most = sides * step
    most_sq = most * most
    reach = FAR + most
    far_sq = FAR * FAR

    pt_tree = cKDTree(points_zyx)
    hits_who: list[np.ndarray] = []
    hits_what: list[np.ndarray] = []
    hits_more: list[np.ndarray] = []

    for w_num, z, y, x, sure in windings:
        if z.shape[0] < 2 or z.shape[1] < 2:
            continue
        z00, z10, z01, z11 = z[:-1, :-1], z[1:, :-1], z[:-1, 1:], z[1:, 1:]
        y00, y10, y01, y11 = y[:-1, :-1], y[1:, :-1], y[:-1, 1:], y[1:, 1:]
        x00, x10, x01, x11 = x[:-1, :-1], x[1:, :-1], x[:-1, 1:], x[1:, 1:]
        ok = (
            (z00 > 0) & (z10 > 0) & (z01 > 0) & (z11 > 0)
            & (y00 > 0) & (y10 > 0) & (y01 > 0) & (y11 > 0)
            & (x00 > 0) & (x10 > 0) & (x01 > 0) & (x11 > 0)
        )
        if not ok.any():
            continue
        e2 = (z10 - z00) ** 2 + (y10 - y00) ** 2 + (x10 - x00) ** 2
        f2 = (z01 - z00) ** 2 + (y01 - y00) ** 2 + (x01 - x00) ** 2
        g2 = (z11 - z10) ** 2 + (y11 - y10) ** 2 + (x11 - x10) ** 2
        h2 = (z11 - z01) ** 2 + (y11 - y01) ** 2 + (x11 - x01) ** 2
        ok &= (e2 <= most_sq) & (f2 <= most_sq) & (g2 <= most_sq) & (h2 <= most_sq)
        rr, cc = np.nonzero(ok)
        if not len(rr):
            continue
        mz = 0.25 * (z00[rr, cc] + z10[rr, cc] + z01[rr, cc] + z11[rr, cc])
        my = 0.25 * (y00[rr, cc] + y10[rr, cc] + y01[rr, cc] + y11[rr, cc])
        mx = 0.25 * (x00[rr, cc] + x10[rr, cc] + x01[rr, cc] + x11[rr, cc])
        mids = np.column_stack([mz, my, mx])
        nbrs = pt_tree.query_ball_point(mids, r=reach, workers=4)

        w_who, w_what, w_more = [], [], []
        for qi, idx_list in enumerate(nbrs):
            if not idx_list:
                continue
            r, c = int(rr[qi]), int(cc[qi])
            a_pt = np.array([z[r, c], y[r, c], x[r, c]])
            b_pt = np.array([z[r + 1, c], y[r + 1, c], x[r + 1, c]])
            c_pt = np.array([z[r, c + 1], y[r, c + 1], x[r, c + 1]])
            d_pt = np.array([z[r + 1, c + 1], y[r + 1, c + 1], x[r + 1, c + 1]])
            nrm = np.cross(b_pt - a_pt, c_pt - a_pt)
            nlen = float(np.linalg.norm(nrm))
            if nlen <= 0.0:
                continue
            nrm /= nlen
            for pi in idx_list:
                p = points_zyx[pi]
                v1, w1 = _point_to_tri_nearest(p, a_pt, b_pt, d_pt)
                q1 = a_pt + v1 * (b_pt - a_pt) + w1 * (d_pt - a_pt)
                o1 = p - q1
                d1_sq = float(np.dot(o1, o1))
                down, along, o_best, best_sq = r + v1 + w1, c + w1, o1, d1_sq
                v2, w2 = _point_to_tri_nearest(p, a_pt, d_pt, c_pt)
                q2 = a_pt + v2 * (d_pt - a_pt) + w2 * (c_pt - a_pt)
                o2 = p - q2
                d2_sq = float(np.dot(o2, o2))
                if d2_sq < best_sq:
                    down, along, o_best, best_sq = r + v2, c + v2 + w2, o2, d2_sq
                if best_sq >= far_sq:
                    continue
                across = float(np.dot(o_best, nrm))
                beside = float(np.sqrt(max(best_sq - across * across, 0.0)))
                sr = min(max(int(down + 0.5), 0), sure.shape[0] - 1)
                sc = min(max(int(along + 0.5), 0), sure.shape[1] - 1)
                w_who.append(pi)
                w_what.append((across, beside, down * step, along * step))
                w_more.append((w_num, float(sure[sr, sc])))
        if w_who:
            hits_who.append(np.asarray(w_who, dtype=np.int32))
            hits_what.append(np.asarray(w_what, dtype=np.float64))
            hits_more.append(np.asarray(w_more, dtype=np.float64))

    if hits_who:
        who = np.concatenate(hits_who)
        what = np.concatenate(hits_what)
        more = np.concatenate(hits_more)
        order = np.argsort(who, kind="mergesort")
        s = 0
        while s < len(order):
            p_i = int(who[order[s]])
            e = s
            while e < len(order) and who[order[e]] == p_i:
                e += 1
            h_idx = order[s:e]
            ac = what[h_idx, 0]
            be = what[h_idx, 1]
            far = np.hypot(ac, be)
            for mi, mv in enumerate(MOVES):
                moved[p_i, mi] = float(np.min(np.hypot(ac - float(mv), be)))
            nearest = np.argsort(far)
            away[p_i] = float(far[nearest[0]])
            if away[p_i] < THICK:
                sure_out[p_i] = float(more[h_idx[nearest[0]], 1])
            for k in nearest:
                if far[k] >= THICK:
                    break
                hk = h_idx[k]
                sh_id = int(more[hk, 0])
                u_val, v_val = float(what[hk, 2]), float(what[hk, 3])
                is_new = True
                for q in range(int(found[p_i])):
                    if sheet[p_i, q] == sh_id and abs(where[p_i, q, 0] - u_val) < ONE and abs(where[p_i, q, 1] - v_val) < ONE:
                        is_new = False
                        break
                if is_new and found[p_i] < PLACES:
                    q = int(found[p_i])
                    where[p_i, q, 0] = u_val
                    where[p_i, q, 1] = v_val
                    sheet[p_i, q] = sh_id
                    found[p_i] += 1
            s = e

    places = {"away": away, "moved": moved, "where": where, "sheet": sheet, "sure": sure_out, "found": found}
    return places, {"n_windings": len(windings), "grid_step_vox": step, "max_edge_vox": most}


def _pairs_kept(pairs: np.ndarray, lengths: np.ndarray, places: dict[str, np.ndarray], within: float) -> tuple[np.ndarray, np.ndarray]:
    if not len(pairs):
        return np.zeros(0, dtype=bool), np.zeros(0, dtype=bool)
    a, b = pairs.T
    apart = np.linalg.norm(places["where"][a][:, :, None] - places["where"][b][:, None], axis=-1)
    same = (places["sheet"][a][:, :, None] == places["sheet"][b][:, None]) & (places["sheet"][a][:, :, None] >= 0)
    apart = np.where(same, apart, np.nan).reshape(len(pairs), -1)
    off = np.abs(apart - lengths[:, None])
    best = apart[np.arange(len(pairs)), np.where(np.isnan(off), np.inf, off).argmin(axis=1)]
    with np.errstate(invalid="ignore"):
        return np.abs(best / lengths - 1.0) <= within, np.isfinite(best)


def _patch_majority_winding_consistency(
    places: dict[str, np.ndarray], patch_ids: np.ndarray, *, thick: float = THICK
) -> dict[str, Any]:
    """Compute atlas.py-style share of points on the majority winding of their patch."""
    on = places["away"] < thick
    same = np.zeros(len(patch_ids), dtype=bool)
    for pid in np.unique(patch_ids[on]):
        m = (patch_ids == pid) & on
        sh = places["sheet"][m, 0]
        sh = sh[sh >= 0]
        if len(sh):
            maj, _ = h2h._majority_int(sh)
            same[m] = places["sheet"][m, 0] == maj
    return {
        "n_patches_hit": int(len(np.unique(patch_ids[on]))),
        "on_4vox_pct": round(100.0 * float(on.mean()), 2),
        "same_winding_of_on_pct": round(100.0 * float(same[on].mean()), 2) if on.any() else 0.0,
        "ci_same_winding_of_on": h2h.bootstrap_group_ci(same[on], patch_ids[on], n_resamples=BOOTSTRAP_DRAWS) if on.any() else None,
    }


def _shared_sheet_collision(
    windings: list[tuple[int, np.ndarray, np.ndarray, np.ndarray, np.ndarray]],
    box_zyx: tuple[int, int, int, int, int, int],
    *,
    max_sample: int = 20_000,
    thick: float = THICK,
) -> float:
    """Measure % of surface vertices within 4 vox (across-normal) of a DIFFERENT winding."""
    z0, z1, y0, y1, x0, x1 = box_zyx
    pts_l, nrm_l, run_l = [], [], []
    for w_num, z, y, x, _ in windings:
        ok = (z > 0) & (y > 0) & (x > 0)
        if not ok.any():
            continue
        g = np.stack([z, y, x], axis=-1)
        p_nan = np.where(ok[..., None], g, np.nan)
        nrm = np.cross(np.gradient(p_nan, axis=0), np.gradient(p_nan, axis=1))
        nlen = np.linalg.norm(nrm, axis=-1, keepdims=True)
        nrm = np.where(nlen > 1e-6, nrm / np.maximum(nlen, 1e-6), np.nan)
        good = (
            ok
            & np.isfinite(nrm).all(axis=-1)
            & (z >= z0) & (z < z1)
            & (y >= y0) & (y < y1)
            & (x >= x0) & (x < x1)
        )
        if good.any():
            pts_l.append(g[good].astype(np.float32))
            nrm_l.append(nrm[good].astype(np.float32))
            run_l.append(np.full(int(good.sum()), w_num, dtype=np.int32))
    if not pts_l:
        return float("nan")
    pts = np.concatenate(pts_l)
    nrms = np.concatenate(nrm_l)
    runs = np.concatenate(run_l)
    sel = np.random.default_rng(0).choice(len(pts), min(len(pts), max_sample), replace=False)
    tree = cKDTree(pts)
    q = pts[sel]
    d, nn = tree.query(q, k=min(12, len(pts)), distance_upper_bound=26.0, workers=4)
    if d.ndim == 1:
        d, nn = d[:, None], nn[:, None]
    miss = ~np.isfinite(d)
    nn_c = np.where(miss, 0, nn)
    ac = np.abs(((q[:, None] - pts[nn_c]) * nrms[nn_c]).sum(axis=-1))
    miss |= (d * d - ac * ac) > (15.0 * 15.0)
    miss |= runs[nn_c] == runs[sel, None]
    ac = np.where(miss, np.inf, ac)
    return round(100.0 * float((ac.min(axis=1) < thick).mean()), 3)


def _parse_published_baselines() -> dict[str, Any]:
    """Parse exact published sheetwalk/HerculeX/turncount lines from how_right.md."""
    out: dict[str, Any] = {
        "source_md": str(HOW_RIGHT_MD),
        "attribution_note": (
            "In sheetwalk/docs/how_right.md line 274 ('all 10', 3,331 patches, 2,554,696 pts), "
            "84.7% within 4 vox is sheetwalk 1.1.0 (chance 54%, 95% CI 82.5-86.3) and "
            "70.3% within 4 vox is HerculeX (chance 43%, 95% CI 68.3-72.2)."
        ),
    }
    if HOW_RIGHT_MD.exists():
        text = HOW_RIGHT_MD.read_text()
        m_all10 = re.search(
            r"\|\s*all 10\s*\|\s*([\d,]+)\s*\|\s*([\d.]+)\s*%\s*\((\d+)\)\s*\|\s*([\d.]+)\s*%\s*\((\d+)\)\s*\|\s*([\d.]+)\s*%\s*\((\d+)\)\s*\|\s*([\d.]+)\s*%\s*\((\d+)\)",
            text,
        )
        if m_all10:
            out["all_10_scrolls_vs_herculex"] = {
                "patches": int(m_all10.group(1).replace(",", "")),
                "sheetwalk_on_it_4vox_pct": float(m_all10.group(2)),
                "sheetwalk_chance_pct": float(m_all10.group(3)),
                "herculex_on_it_4vox_pct": float(m_all10.group(4)),
                "herculex_chance_pct": float(m_all10.group(5)),
                "sheetwalk_kept_tenth_all_pct": float(m_all10.group(6)),
                "sheetwalk_kept_tenth_chance_pct": float(m_all10.group(7)),
                "herculex_kept_tenth_all_pct": float(m_all10.group(8)),
                "herculex_kept_tenth_chance_pct": float(m_all10.group(9)),
            }
        m_p125 = re.search(
            r"\*\*PHerc\.\s*0125\*\*[^.]*?\.\s*([\d,]+)\s+patches of ATLAS-15k lie on it:\s*([\d.]+)\s*%\s*\((\d+)\).*?([\d.]+)\s*%\s*\((\d+)\)",
            text,
            flags=re.DOTALL,
        )
        if m_p125:
            out["pherc0125_full_scroll_reported"] = {
                "patches": int(m_p125.group(1).replace(",", "")),
                "sheetwalk_on_it_4vox_pct": float(m_p125.group(2)),
                "sheetwalk_chance_pct": float(m_p125.group(3)),
                "turncount_on_it_4vox_pct": float(m_p125.group(4)),
                "turncount_chance_pct": float(m_p125.group(5)),
            }
    if SCORER_CAL_JSON.exists():
        cal = json.loads(SCORER_CAL_JSON.read_text())
        out["sheetwalk_cert_fp_calibrated_refs"] = {
            "PHerc0332": cal.get("sheetwalk_1.1.0_pherc0332_fibers"),
            "PHerc1451": cal.get("sheetwalk_1.1.0_pherc1451_fibers"),
            "note": "ScrollFoliate v6 whole-scroll PHerc0332/PHerc1451 cert-FP awaits GCS archives via run_atlas_v6_post_eval.py --mode cert-fp.",
        }
    return out


def _score_summary(
    places: dict[str, np.ndarray],
    chance_places: dict[str, np.ndarray],
    patch_ids: np.ndarray,
    pairs: np.ndarray,
    lengths: np.ndarray,
    pair_patch_ids: np.ndarray,
) -> dict[str, Any]:
    """Build herculex.py-matching metric dict with chance shifts & 2,000-resample CIs."""
    on4 = places["away"] < THICK
    on2 = places["away"] < 2.0
    on8 = places["away"] < 8.0
    twice = places["found"] > 1
    ch_on4 = chance_places["away"] < THICK
    ch_on2 = chance_places["away"] < 2.0
    ch_on8 = chance_places["away"] < 8.0
    ch_twice = chance_places["found"] > 1

    res: dict[str, Any] = {
        "n_points": int(len(patch_ids)),
        "n_patches": int(len(np.unique(patch_ids))),
        "within_4_vox_pct": round(100.0 * float(on4.mean()), 2),
        "within_4_vox_chance_pct": round(100.0 * float(ch_on4.mean()), 2),
        "within_4_vox_above_chance_pp": round(100.0 * float(on4.mean() - ch_on4.mean()), 2),
        "ci_within_4_vox": h2h.bootstrap_group_ci(on4, patch_ids, n_resamples=BOOTSTRAP_DRAWS),
        "within_2_vox_pct": round(100.0 * float(on2.mean()), 2),
        "within_2_vox_chance_pct": round(100.0 * float(ch_on2.mean()), 2),
        "within_8_vox_pct": round(100.0 * float(on8.mean()), 2),
        "within_8_vox_chance_pct": round(100.0 * float(ch_on8.mean()), 2),
        "twice_of_within_4_pct": round(100.0 * float(twice[on4].mean()), 2) if on4.any() else 0.0,
        "twice_chance_pct": round(100.0 * float(ch_twice[ch_on4].mean()), 2) if ch_on4.any() else 0.0,
        "median_dist_on4_vox": round(float(np.median(places["away"][on4])), 3) if on4.any() else None,
        "moved_across_4vox_pct": {
            f"{int(mv):+d}": round(100.0 * float((places["moved"][:, mi] < THICK).mean()), 2)
            for mi, mv in enumerate(MOVES)
        },
        "patch_consistency": _patch_majority_winding_consistency(places, patch_ids),
    }

    if len(pairs):
        a, b = pairs.T
        can = on4[a] & on4[b]
        ch_can = ch_on4[a] & ch_on4[b]
        k10, same10 = _pairs_kept(pairs, lengths, places, TENTH)
        k25, _ = _pairs_kept(pairs, lengths, places, QUARTER)
        ch_k10, ch_same10 = _pairs_kept(pairs, lengths, chance_places, TENTH)
        res["letter_pairs_2_to_3mm"] = {
            "n_pairs": int(len(pairs)),
            "both_on_4vox_pct": round(100.0 * float(can.mean()), 2),
            "both_on_4vox_chance_pct": round(100.0 * float(ch_can.mean()), 2),
            "kept_tenth_of_all_pct": round(100.0 * float(k10.mean()), 2),
            "kept_tenth_chance_pct": round(100.0 * float(ch_k10.mean()), 2),
            "ci_kept_tenth_of_all": h2h.bootstrap_group_ci(k10, pair_patch_ids, n_resamples=BOOTSTRAP_DRAWS),
            "kept_quarter_of_all_pct": round(100.0 * float(k25.mean()), 2),
            "kept_tenth_of_both_pct": round(100.0 * float(k10[can].mean()), 2) if can.any() else None,
            "two_sheets_of_both_pct": round(100.0 * float((~same10[can]).mean()), 2) if can.any() else None,
            "two_sheets_chance_pct": round(100.0 * float((~ch_same10[ch_can]).mean()), 2) if ch_can.any() else None,
        }
    else:
        res["letter_pairs_2_to_3mm"] = {"n_pairs": 0}
    return res


def _anisotropic_pair_diagnostic(
    windings: list[tuple[int, np.ndarray, np.ndarray, np.ndarray, np.ndarray]],
    places: dict[str, np.ndarray],
    step_iso: float,
    pairs: np.ndarray,
    lengths: np.ndarray,
) -> dict[str, Any]:
    """Check letter-pair retention rescaled by actual median (step_v, step_u) grid spacing."""
    if not len(pairs):
        return {"n_pairs": 0}
    dvs, dus = [], []
    for _, z, y, x, _ in windings:
        g = np.stack([z, y, x], axis=-1)
        ok = (g > 0).all(axis=-1)
        if ok.shape[0] > 1 and (ok[:-1] & ok[1:]).any():
            dvs.append(float(np.median(np.linalg.norm(np.diff(g, axis=0), axis=-1)[ok[:-1] & ok[1:]])))
        if ok.shape[1] > 1 and (ok[:, :-1] & ok[:, 1:]).any():
            dus.append(float(np.median(np.linalg.norm(np.diff(g, axis=1), axis=-1)[ok[:, :-1] & ok[:, 1:]])))
    dv_med = float(np.median(dvs)) if dvs else step_iso
    du_med = float(np.median(dus)) if dus else step_iso
    p_aniso = dict(places)
    p_aniso["where"] = places["where"].copy()
    p_aniso["where"][..., 0] *= dv_med / step_iso
    p_aniso["where"][..., 1] *= du_med / step_iso
    on4 = places["away"] < THICK
    a, b = pairs.T
    can = on4[a] & on4[b]
    k10, same = _pairs_kept(pairs, lengths, p_aniso, TENTH)
    k25, _ = _pairs_kept(pairs, lengths, p_aniso, QUARTER)
    return {
        "step_iso_vox": round(step_iso, 3),
        "dv_med_vox": round(dv_med, 3),
        "du_med_vox": round(du_med, 3),
        "n_pairs": int(len(pairs)),
        "both_on_4vox_pct": round(100.0 * float(can.mean()), 2),
        "kept_tenth_of_all_pct": round(100.0 * float(k10.mean()), 2),
        "kept_tenth_of_both_pct": round(100.0 * float(k10[can].mean()), 2) if can.any() else None,
        "kept_quarter_of_all_pct": round(100.0 * float(k25.mean()), 2),
        "kept_tenth_same_sheet_pct": round(100.0 * float(k10[can & same].mean()), 2) if (can & same).any() else None,
        "same_sheet_of_both_pct": round(100.0 * float(same[can].mean()), 2) if can.any() else None,
    }


def run_benchmark(
    box_zyx: tuple[int, int, int, int, int, int],
    *,
    export_dir: Path = EXPORT_DIR,
    dry_run: bool = False,
) -> dict[str, Any]:
    z0, z1, y0, y1, x0, x1 = box_zyx
    # Fail-closed reserved-region guard BEFORE reading any PHerc0125 voxels
    guard = assert_crop_allowed(P125_SCROLL, P125_VOLUME_ID, z0, z1, purpose="eval_public")
    if guard.get("overlaps_reserved") or not guard.get("allowed"):
        raise RuntimeError(f"Reserved region guard blocked PHerc0125 crop: {guard}")

    audit, patches = _collect_allowed_patches(
        ATLAS_PARQUET, P125_SCROLL, box_zyx, reserved_z_start=P125_RESERVED_START, margin_vox=4
    )
    pts_list, pid_list, pair_list, len_list, ppid_list = [], [], [], [], []
    offset = 0
    for patch_row, nodes in patches:
        ok = np.isfinite(nodes).all(axis=-1)
        pts = nodes[ok]
        if not len(pts):
            continue
        p_idx, p_len = _letter_pairs(nodes, P125_VOXEL_UM, np.random.default_rng([0, patch_row]))
        pts_list.append(pts)
        pid_list.append(np.full(len(pts), patch_row, dtype=np.int32))
        if len(p_idx):
            pair_list.append(p_idx + offset)
            len_list.append(p_len)
            ppid_list.append(np.full(len(p_idx), patch_row, dtype=np.int32))
        offset += len(pts)

    points = np.concatenate(pts_list) if pts_list else np.zeros((0, 3), dtype=np.float64)
    patch_ids = np.concatenate(pid_list) if pid_list else np.zeros(0, dtype=np.int32)
    pairs = np.concatenate(pair_list) if pair_list else np.zeros((0, 2), dtype=np.int32)
    lengths = np.concatenate(len_list) if len_list else np.zeros(0, dtype=np.float64)
    pair_patch_ids = np.concatenate(ppid_list) if ppid_list else np.zeros(0, dtype=np.int32)

    baselines = _parse_published_baselines()
    if dry_run:
        return {
            "dry_run": True,
            "reserved_guard": guard,
            "geometry_only": True,
            "atlas_filter_audit": audit,
            "n_sampled_points_every8": int(len(points)),
            "n_letter_pairs_2_to_3mm": int(len(pairs)),
            "published_baselines": baselines,
        }

    if len(points) == 0:
        raise RuntimeError(f"No allowed ATLAS-15k points found inside {box_zyx}")

    print(
        f"[atlas15k] PHerc0125 box z=[{z0},{z1}) y=[{y0},{y1}) x=[{x0},{x1}): "
        f"{audit['n_patches_with_nodes_in_box']} allowed patches, {len(points)} pts, {len(pairs)} letter pairs",
        flush=True,
    )
    t_rd0 = time.perf_counter()
    ct_c = S3ZarrClient(P125_CT_ZARR, max_memory_bytes=768 * 1024 * 1024)
    sp_c = S3ZarrClient(P125_M7_ZARR, max_memory_bytes=768 * 1024 * 1024)
    ct_vol = ct_c.read_3d_box(z0, z1, y0, y1, x0, x1, level=0)
    sp_vol = sp_c.read_3d_box(z0, z1, y0, y1, x0, x1, level=0)
    rd_s = time.perf_counter() - t_rd0
    print(f"[atlas15k] Read done in {rd_s:.1f}s; running unwrap_whole_scroll (geometry_only=True)...", flush=True)

    t0 = time.perf_counter()
    ws_res = unwrap_whole_scroll(
        ct_vol,
        sp_source=sp_vol,
        scroll=P125_SCROLL,
        volume_id=P125_VOLUME_ID,
        cfg=WholeScrollConfig(
            voxel_um=P125_VOXEL_UM,
            work_voxel_um=37.45,
            geometry_only=True,
            max_ram_gb=3.0,
            use_native=True,
        ),
        origin_xyz=[x0, y0, z0],
        level=0,
    )
    solve_s = time.perf_counter() - t0
    export_whole_scroll_bundle(ws_res, export_dir, overwrite=True)
    n_wind = len(ws_res.windings)
    area_cm2 = round(sum(float(w.area_cm2) for w in ws_res.windings), 2)
    diag = {k: v for k, v in ws_res.diagnostics.items() if isinstance(v, (int, float, str, bool))}
    del ct_vol, sp_vol, ct_c, sp_c, ws_res
    gc.collect()
    print(f"[atlas15k] Solved {n_wind} windings ({area_cm2} cm2) in {solve_s:.1f}s, RSS={_rss_mb():.1f} MB", flush=True)

    windings = _load_exported_windings(export_dir)
    chance_pts = h2h.chance_shift_points(points, patch_ids, seed=1)
    t_sc0 = time.perf_counter()
    places, geom_meta = _eval_herculex_geometry(windings, points, sides=SIDES)
    chance_places, _ = _eval_herculex_geometry(windings, chance_pts, sides=SIDES)
    metrics = _score_summary(places, chance_places, patch_ids, pairs, lengths, pair_patch_ids)
    metrics["letter_pairs_anisotropic_uv"] = _anisotropic_pair_diagnostic(
        windings, places, float(geom_meta["grid_step_vox"]), pairs, lengths
    )
    metrics["shared_sheet_collision_4vox_pct"] = _shared_sheet_collision(windings, box_zyx)
    score_s = time.perf_counter() - t_sc0

    summary: dict[str, Any] = {
        "schema": "scrollfoliate_v6_atlas15k_allowed_only_h2h",
        "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "recto_snap_version": "6.0.0",
        "branchcut_fix_applied": True,
        "scroll": P125_SCROLL,
        "volume_id": P125_VOLUME_ID,
        "voxel_um": P125_VOXEL_UM,
        "geometry_only": True,
        "zero_ink_detection": True,
        "reserved_guard": guard,
        "atlas_filter_audit": audit,
        "box_l0_zyx": [z0, z1, y0, y1, x0, x1],
        "export_dir": str(export_dir),
        "timing": {
            "read_s": round(rd_s, 2),
            "solve_s": round(solve_s, 2),
            "score_s": round(score_s, 2),
            "peak_rss_mb": round(_rss_mb(), 1),
        },
        "scrollfoliate_v6_bundle": {
            "n_windings": n_wind,
            "total_area_cm2": area_cm2,
            "diagnostics": diag,
            "mesh_geometry_eval": geom_meta,
        },
        "scrollfoliate_v6_atlas15k_metrics": metrics,
        "published_baselines": baselines,
        "scope_caveat": (
            "Evaluated on 1 non-reserved 256x1536x1536 PHerc0125 box from cached ATLAS-15k shard 0 "
            "(strictly 3DINK_PRIZE_ALLOWED == True, geometry_only=True). Full 10-scroll / 3,331-patch "
            "HerculeX H2H requires whole-scroll archives across those 10 scrolls."
        ),
    }
    return summary


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--box-zyx", nargs=6, type=int, default=[6992, 7248, 3313, 4849, 2892, 4428])
    ap.add_argument("--export-dir", type=Path, default=EXPORT_DIR)
    ap.add_argument("--out", type=Path, default=OUT_JSON)
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()
    res = run_benchmark(tuple(args.box_zyx), export_dir=args.export_dir, dry_run=args.dry_run)
    if args.dry_run:
        print(json.dumps(res, indent=2))
        return 0
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(res, indent=2) + "\n")
    m = res["scrollfoliate_v6_atlas15k_metrics"]
    print(
        f"[done] {args.out}: within_4={m['within_4_vox_pct']}% "
        f"(chance {m['within_4_vox_chance_pct']}%, "
        f"CI {m['ci_within_4_vox']['ci_lo']*100:.1f}-{m['ci_within_4_vox']['ci_hi']*100:.1f}%), "
        f"coll={m['shared_sheet_collision_4vox_pct']}%, "
        f"same_w={m['patch_consistency']['same_winding_of_on_pct']}%"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
