"""ScrollFoliate v6.0 Community Head-to-Head Benchmark Suite.

Implements the exact community evaluation protocols cached from:
  - ``saksham-loonker/SpiraFolia`` (``bench/surfaces.py``, ``bench/winding.py``)
  - ``musicowololo-source/sheetwalk`` (``bench/surfaces.py``, ``bench/rows.py``,
    ``bench/certify.py``, ``bench/herculex.py``)
  - ``AndreasHad04/kollema`` v1.2 (touching-sheet / same-sheet pair checks)
  - ``Qualzz20/ATLAS-15k`` (filtered strictly to ``3DINK_PRIZE_ALLOWED == True``)
    & ``Qualzz20/ATLAS-30K``
  - ``YoussefMoNader/ink-8um-pherc1447-surfaces`` + ``ruiconte/argus-v3``
    (STRICTLY non-reserved ``z=11000..14500 < 16198`` via fail-closed
    ``assert_crop_allowed``; ZERO ink detection on any reserved Grand Prize z-third!)

All external datasets & competitor outputs are read STRICTLY from
``/Users/yigitkucuk/Documents/marrow/.vesuvius-cache/community_eval/``.
Results are written to ``results/community_h2h_summary.json``.

Usage:
    /Users/yigitkucuk/Documents/marrow/.vesuvius-cache/venv/bin/python \
        benchmarks/run_community_h2h_bench.py --dry-run
    /Users/yigitkucuk/Documents/marrow/.vesuvius-cache/venv/bin/python \
        benchmarks/run_community_h2h_bench.py --suites baselines,pherc1447_argus_v3
    /Users/yigitkucuk/Documents/marrow/.vesuvius-cache/venv/bin/python \
        benchmarks/run_community_h2h_bench.py --suites all --sf-p139 /path/to/w0139
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import math
import re
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import tifffile
from scipy.ndimage import label as nd_label
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import breadth_first_order, connected_components
from scipy.spatial import cKDTree
from scipy.stats import rankdata

TRACK_ROOT = Path(__file__).resolve().parents[1]
if str(TRACK_ROOT) not in sys.path:
    sys.path.insert(0, str(TRACK_ROOT))

from recto_snap._standalone_io import assert_crop_allowed, read_tifxyz  # noqa: E402

CACHE_ROOT = Path("/Users/yigitkucuk/Documents/marrow/.vesuvius-cache/community_eval")
REFS_DIR = CACHE_ROOT / "refs"
RESULTS_PATH = TRACK_ROOT / "results" / "community_h2h_summary.json"

# Exact protocol constants from SpiraFolia/bench/surfaces.py & sheetwalk/bench/surfaces.py
SF_NEAR_VOX = 3.0
SW_NEAR_VOX = 20.0
SW_THICK_VOX = 4.0
SW_BESIDE_VOX = 15.0
SW_FEW_PTS = 10
CHANCE_SHIFT_MIN_VOX = 10.0
CHANCE_SHIFT_MAX_VOX = 60.0
BOOTSTRAP_RESAMPLES = 2000
CERT_THRESHOLD = 80
CERT_ALONG_VOX = 16.0
CERT_MOST_STEPS = 40
FIBRE_FINER = 4.0
FIBRE_STEP_TURN = 1.0 / 24.0
# Verbatim SpiraFolia/bench/surfaces.py & sheetwalk/bench/certify.py conventions
P139_ORIGIN_ZYX = np.array([3072.0, 2048.0, 1280.0], dtype=np.float64)
P139_SHAPE_ZYX = np.array([4864.0, 2816.0, 3712.0], dtype=np.float64)
P139_SLAB_Z = 256
# Outward winding sense for fibre umbilicus JSONs lacking an explicit sense field
# Verified empirically via mean(r_B - r_A) > 0: PHerc0332 (-1: 83.8%), PHerc1451 (+1: 74.4%)
FIBRE_SCROLL_SENSE = {"PHerc0332": -1, "PHerc1451": 1}
SF_CUT = {"foliation": -0.5, "turncount": 0.0, "sheetwalk": 0.0, "scrollfoliate": 0.0}
ARGUS_V3_SHA256 = "2d887d2bffaadcefae1507bea269e04e1e79c47a6320cce6071d701b4089bbe3"

ALL_SUITES = (
    "baselines",
    "pherc0139_winding",
    "phercparis4_unseen",
    "atlas_kollema",
    "fibers_certify",
    "pherc1447_argus_v3",
    "external_refiner_ab",
)


# ---------------------------------------------------------------------------
# Shared statistical & geometric helpers (verbatim community conventions)
# ---------------------------------------------------------------------------


def _wrap_half(a: np.ndarray) -> np.ndarray:
    return (a + 0.5) % 1.0 - 0.5


def _majority_int(values: np.ndarray) -> tuple[int, int]:
    """Return (mode_value, mode_count) for integer-like offsets."""
    if len(values) == 0:
        return 0, 0
    vals, cnts = np.unique(np.rint(values).astype(np.int64), return_counts=True)
    idx = int(np.argmax(cnts))
    return int(vals[idx]), int(cnts[idx])


def chance_shift_points(
    points_zyx: np.ndarray,
    group: np.ndarray | None = None,
    *,
    lo: float = CHANCE_SHIFT_MIN_VOX,
    hi: float = CHANCE_SHIFT_MAX_VOX,
    seed: int = 1,
) -> np.ndarray:
    """Apply sheetwalk's exact 10-60 voxel random transverse shift (0, r*sin, r*cos) per group."""
    pts = np.asarray(points_zyx, dtype=np.float64)
    if len(pts) == 0:
        return pts.copy()
    if group is None:
        idx = np.arange(len(pts), dtype=np.int64)
    else:
        _, idx = np.unique(np.asarray(group), return_inverse=True)
    rng = np.random.default_rng(seed)
    n_grp = int(idx.max()) + 1
    dist = rng.uniform(lo, hi, size=n_grp)
    angle = rng.uniform(0.0, 2.0 * np.pi, size=n_grp)
    delta = np.stack([np.zeros(n_grp), dist * np.sin(angle), dist * np.cos(angle)], axis=-1)
    return pts + delta[idx]


def bootstrap_group_ci(
    hits: np.ndarray,
    groups: np.ndarray,
    *,
    n_resamples: int = BOOTSTRAP_RESAMPLES,
    seed: int = 0,
    alpha: float = 0.05,
) -> dict[str, float]:
    """Cluster bootstrap 95% CI over groups/rows/fibres/bands (2,000 resamples)."""
    hits_f = np.asarray(hits, dtype=np.float64)
    grp = np.asarray(groups)
    if len(hits_f) == 0:
        return {"mean": float("nan"), "ci_lo": float("nan"), "ci_hi": float("nan"), "n_groups": 0, "n_items": 0}
    uniq, inv = np.unique(grp, return_inverse=True)
    n_g = len(uniq)
    g_sum = np.bincount(inv, weights=hits_f, minlength=n_g)
    g_cnt = np.bincount(inv, minlength=n_g).astype(np.float64)
    point = float(g_sum.sum() / max(g_cnt.sum(), 1.0))
    if n_g < 2:
        return {"mean": round(point, 6), "ci_lo": round(point, 6), "ci_hi": round(point, 6), "n_groups": n_g, "n_items": int(len(hits_f))}
    rng = np.random.default_rng(seed)
    draws = rng.integers(0, n_g, size=(n_resamples, n_g))
    num = g_sum[draws].sum(axis=1)
    den = np.maximum(g_cnt[draws].sum(axis=1), 1.0)
    dist = num / den
    lo, hi = np.quantile(dist, [alpha / 2.0, 1.0 - alpha / 2.0])
    return {
        "mean": round(point, 6),
        "ci_lo": round(float(lo), 6),
        "ci_hi": round(float(hi), 6),
        "n_groups": int(n_g),
        "n_items": int(len(hits_f)),
    }


def _average_precision(y_true: np.ndarray, y_score: np.ndarray) -> float:
    """Exact area under step PR curve without sklearn dependency."""
    y = np.asarray(y_true, dtype=np.bool_)
    s = np.asarray(y_score, dtype=np.float64)
    pos = int(y.sum())
    if pos == 0 or pos == len(y):
        return float("nan")
    order = np.argsort(-s, kind="mergesort")
    y_sorted = y[order]
    tp = np.cumsum(y_sorted, dtype=np.float64)
    rank = np.arange(1, len(y) + 1, dtype=np.float64)
    precision = tp / rank
    return float(precision[y_sorted].sum() / pos)


def _roc_auc(y_true: np.ndarray, y_score: np.ndarray) -> float:
    """Exact Mann-Whitney ROC-AUC using tied ranks."""
    y = np.asarray(y_true, dtype=np.bool_)
    s = np.asarray(y_score, dtype=np.float64)
    n_pos = int(y.sum())
    n_neg = int(len(y) - n_pos)
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    ranks = rankdata(s)
    return float((ranks[y].sum() - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))


def _binary_metrics_at_thresh(y_true: np.ndarray, y_score: np.ndarray, thresh: float = 0.5) -> dict[str, float]:
    y = np.asarray(y_true, dtype=np.bool_)
    p = np.asarray(y_score, dtype=np.float64) >= thresh
    tp = float((y & p).sum())
    tn = float((~y & ~p).sum())
    fp = float((~y & p).sum())
    fn = float((y & ~p).sum())
    tpr = tp / max(tp + fn, 1.0)
    tnr = tn / max(tn + fp, 1.0)
    dice = (2.0 * tp) / max(2.0 * tp + fp + fn, 1.0)
    # Background marked as ink at 80% recall threshold
    pos_scores = np.sort(np.asarray(y_score, dtype=np.float64)[y])
    t80 = float(pos_scores[int(max(0, math.floor(0.20 * (len(pos_scores) - 1))))]) if len(pos_scores) else 1.0
    bg_at_80 = float((np.asarray(y_score, dtype=np.float64)[~y] >= t80).mean()) if (~y).any() else float("nan")
    return {
        "bacc_0p5": round(0.5 * (tpr + tnr), 5),
        "dice_0p5": round(dice, 5),
        "bg_fpr_at_80pct_recall": round(bg_at_80, 5),
    }


def _load_axis_callable(umbilicus_path: Path, *, scale: float = 1.0, sense: int | None = None):
    """Load VC3D/sheetwalk/SpiraFolia umbilicus JSON and return (axis(z)->(y,x), sense)."""
    data = json.loads(umbilicus_path.read_text())
    if "umbilicus" in data:
        pts = np.asarray(data["umbilicus"], dtype=np.float64)
        if pts.ndim == 2 and pts.shape[1] == 3:
            z, y, x = pts[:, 2], pts[:, 1], pts[:, 0]
        else:
            raise ValueError(f"Unsupported umbilicus array shape {pts.shape} in {umbilicus_path}")
    elif "points" in data:
        raw = data["points"]
        pts = np.asarray([[p["x"], p["y"], p["z"]] if isinstance(p, dict) else p for p in raw], dtype=np.float64)
        x, y, z = pts[:, 0], pts[:, 1], pts[:, 2]
    elif "control_points" in data:
        pts = np.asarray([[p["x"], p["y"], p["z"]] if isinstance(p, dict) else p for p in data["control_points"]], dtype=np.float64)
        x, y, z = pts[:, 0], pts[:, 1], pts[:, 2]
    elif "center" in data:
        c = np.asarray(data["center"], dtype=np.float64) / float(scale)
        s_val = int(sense if sense is not None else data.get("sense", 1))
        return (lambda zv: np.broadcast_to(c[1:3], (len(np.atleast_1d(zv)), 2)).copy()), (1 if s_val >= 0 else -1)
    else:
        raise ValueError(f"Unrecognized umbilicus JSON keys in {umbilicus_path}: {list(data.keys())}")
    sc = float(scale)
    x, y, z = x / sc, y / sc, z / sc
    order = np.argsort(z)
    z, y, x = z[order], y[order], x[order]
    if sense is None:
        raw_s = data.get("spiral_outward_sense", data.get("sense", data.get("hand", 1)))
        if isinstance(raw_s, str):
            sense_i = -1 if raw_s.upper() == "CW" else 1
        else:
            sense_i = 1 if int(raw_s) >= 0 else -1
    else:
        sense_i = 1 if int(sense) >= 0 else -1

    def axis(z_vals: np.ndarray) -> np.ndarray:
        zv = np.asarray(z_vals, dtype=np.float64)
        return np.stack([np.interp(zv, z, y), np.interp(zv, z, x)], axis=-1)

    return axis, sense_i


def _turn_angle(points_zyx: np.ndarray, axis_fn, sense: int) -> np.ndarray:
    c = axis_fn(points_zyx[..., 0])
    dy = points_zyx[..., 1] - c[..., 0]
    dx = points_zyx[..., 2] - c[..., 1]
    return sense * np.arctan2(dy, dx) / (2.0 * np.pi)


def _walk_grid_turns(turns_1d: np.ndarray, ok_2d: np.ndarray) -> np.ndarray:
    """Exact SpiraFolia/bench/winding.py BFS unwrap over the largest connected component of ok_2d."""
    n = int(ok_2d.sum())
    if n == 0:
        return np.zeros(0, dtype=np.float64)
    idx_grid = np.full(ok_2d.shape, -1, dtype=np.int32)
    idx_grid[ok_2d] = np.arange(n, dtype=np.int32)
    u = ok_2d[:-1] & ok_2d[1:]
    r = ok_2d[:, :-1] & ok_2d[:, 1:]
    a = np.r_[idx_grid[:-1][u], idx_grid[:, :-1][r]]
    b = np.r_[idx_grid[1:][u], idx_grid[:, 1:][r]]
    if len(a) == 0:
        return np.full(n, np.nan, dtype=np.float64)
    graph = coo_matrix((np.ones(2 * len(a), np.int8), (np.r_[a, b], np.r_[b, a])), shape=(n, n)).tocsr()
    comp = connected_components(graph, directed=False)[1]
    root = int(np.nonzero(comp == np.bincount(comp).argmax())[0][0])
    order, parent = breadth_first_order(graph, root, directed=False)
    out = np.full(n, np.nan, dtype=np.float64)
    out[order[0]] = turns_1d[order[0]]
    deltas = _wrap_half(turns_1d[order[1:]] - turns_1d[parent[order[1:]]])
    for i_cur, i_par, d_val in zip(order[1:], parent[order[1:]], deltas):
        out[i_cur] = out[i_par] + d_val
    return out


def _follow_grid_turns(turns_2d: np.ndarray) -> np.ndarray:
    """Unwrap 2D winding turn grid smoothly across each connected valid component via BFS."""
    out = np.full(turns_2d.shape, np.nan, dtype=np.float64)
    ok = np.isfinite(turns_2d)
    if not ok.any():
        return out
    labels, n_comp = nd_label(ok)
    for cid in range(1, n_comp + 1):
        mask = labels == cid
        if int(mask.sum()) < 4:
            continue
        out[mask] = _walk_grid_turns(turns_2d[mask], mask)
    return out


def _contradicting_points(points_zyx: np.ndarray, values: np.ndarray, group: np.ndarray, slab: int = P139_SLAB_Z) -> np.ndarray:
    """Exact SpiraFolia/bench/winding.py contradicting(): drop points within 5 vox of another wrap in same group."""
    bad = np.zeros(len(points_zyx), dtype=np.bool_)
    at = (points_zyx[:, 0] // slab).astype(np.int64) * 2 + group.astype(np.int64)
    for key in np.unique(at):
        m = np.flatnonzero(at == key)
        if len(m) < 2:
            continue
        pairs = cKDTree(points_zyx[m]).query_pairs(5.0, output_type="ndarray")
        if len(pairs):
            diff = np.abs(values[m[pairs[:, 0]]] - values[m[pairs[:, 1]]]) > 0.5
            bad[m[pairs[diff].ravel()]] = True
    return bad


def _upsample_surface_grid(g: np.ndarray, factor: int) -> tuple[np.ndarray, np.ndarray]:
    """Bilinear quad upsampling matching SpiraFolia's foliation.render.upsample (z < 0 => missing)."""
    ok = (g[..., 0] >= 0.0) & (g[..., 1] > -9e3) & (g[..., 2] > -9e3)
    if factor <= 1:
        return g.astype(np.float32, copy=False), ok
    h, w = g.shape[:2]
    h2, w2 = (h - 1) * factor + 1, (w - 1) * factor + 1
    out = np.full((h2, w2, 3), -1.0, dtype=np.float32)
    there = np.zeros((h2, w2), dtype=np.bool_)
    quad = ok[:-1, :-1] & ok[1:, :-1] & ok[:-1, 1:] & ok[1:, 1:]
    rr, cc = np.nonzero(quad)
    if not len(rr):
        return out, there
    p00, p10, p01, p11 = g[rr, cc], g[rr + 1, cc], g[rr, cc + 1], g[rr + 1, cc + 1]
    for ia in range(factor):
        wa = ia / factor
        for ib in range(factor):
            wb = ib / factor
            out[rr * factor + ia, cc * factor + ib] = (
                p00 * ((1.0 - wa) * (1.0 - wb))
                + p10 * (wa * (1.0 - wb))
                + p01 * ((1.0 - wa) * wb)
                + p11 * (wa * wb)
            )
            there[rr * factor + ia, cc * factor + ib] = True
    return out, there


class WindingSurfaceIndex:
    """Index of numbered VC3D tifxyz windings supporting sheetwalk & SpiraFolia queries."""

    def __init__(self, folder: Path, axis_fn, sense: int, *, tool: str = "scrollfoliate") -> None:
        self.folder = Path(folder)
        self.axis_fn = axis_fn
        self.sense = sense
        self.tool = tool
        self._slab_cache: dict[tuple[float, int], tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, cKDTree | None]] = {}
        self.winding_dirs: list[tuple[int, Path]] = []
        for x_tif in sorted(self.folder.rglob("x.tif")):
            d = x_tif.parent
            meta_p = d / "meta.json"
            if not meta_p.exists():
                continue
            meta = json.loads(meta_p.read_text())
            if tool == "foliation" and "foliation" in meta and "turn" in meta["foliation"]:
                num = int(meta["foliation"]["turn"])
            elif tool == "turncount" and "turn" in meta:
                num = int(meta["turn"])
            else:
                m = re.search(r"w(\d+)", d.name)
                if not m:
                    continue
                num = int(m.group(1))
            self.winding_dirs.append((num, d))

    def load_points_in_z(self, z_lo: float, z_hi: float) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Return (points_zyx, unit_normals_zyx, running_turn, confidence) for vertices in [z_lo, z_hi]."""
        pts_list, nrm_list, run_list, conf_list = [], [], [], []
        cut = SF_CUT.get(self.tool, 0.0)
        for num, d in self.winding_dirs:
            z_img = tifffile.imread(d / "z.tif").astype(np.float32)
            rows = np.flatnonzero(((z_img >= z_lo) & (z_img <= z_hi)).any(axis=1))
            if len(rows) < 2:
                continue
            sl = slice(int(rows[0]), int(rows[-1]) + 1)
            y_img = tifffile.imread(d / "y.tif")[sl].astype(np.float32)
            x_img = tifffile.imread(d / "x.tif")[sl].astype(np.float32)
            z_sub = z_img[sl]
            p = np.stack([z_sub, y_img, x_img], axis=-1)
            valid = (p > 0.0).all(axis=-1) & np.isfinite(p).all(axis=-1)
            if valid.sum() < 4:
                continue
            p_nan = np.where(valid[..., None], p, np.nan)
            g0 = np.gradient(p_nan, axis=0)
            g1 = np.gradient(p_nan, axis=1)
            nrm = np.cross(g0, g1)
            nlen = np.linalg.norm(nrm, axis=-1, keepdims=True)
            nrm = np.where(nlen > 1e-6, nrm / np.maximum(nlen, 1e-6), np.nan)
            turns = np.full(valid.shape, np.nan, dtype=np.float64)
            turns[valid] = _turn_angle(p_nan[valid], self.axis_fn, self.sense)
            turns = _follow_grid_turns(turns)
            good = valid & np.isfinite(nrm).all(axis=-1) & np.isfinite(turns)
            if not good.any():
                continue
            target_n = num + cut + 0.5
            running = turns[good] + np.rint(np.median(target_n - turns[good]))
            conf_p = d / "confidence.tif"
            if conf_p.exists():
                conf = tifffile.imread(conf_p)
                c_vals = conf[sl][good].astype(np.float32) if conf.shape == z_img.shape else np.zeros(int(good.sum()), dtype=np.float32)
            else:
                c_vals = np.zeros(int(good.sum()), dtype=np.float32)
            pts_list.append(p_nan[good].astype(np.float32))
            nrm_list.append(nrm[good].astype(np.float32))
            run_list.append(running.astype(np.float64))
            conf_list.append(c_vals)
        if not pts_list:
            return (
                np.zeros((0, 3), np.float32),
                np.zeros((0, 3), np.float32),
                np.zeros(0, np.float64),
                np.zeros(0, np.float32),
            )
        return (
            np.concatenate(pts_list),
            np.concatenate(nrm_list),
            np.concatenate(run_list),
            np.concatenate(conf_list),
        )

    def query_sheetwalk(
        self,
        query_zyx: np.ndarray,
        *,
        slab_z: float = 600.0,
        skip_turn: np.ndarray | None = None,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Exact sheetwalk nearest-winding query returning (across_vox, running_turn, confidence)."""
        q = np.asarray(query_zyx, dtype=np.float64)
        across = np.full(len(q), np.inf, dtype=np.float64)
        running = np.zeros(len(q), dtype=np.float64)
        sure = np.zeros(len(q), dtype=np.float32)
        if len(q) == 0:
            return across, running, sure
        slabs = (q[:, 0] // slab_z).astype(np.int64)
        for s in np.unique(slabs):
            idx = np.flatnonzero(slabs == s)
            cache_key = (float(slab_z), int(s))
            cached = self._slab_cache.get(cache_key)
            if cached is None:
                z0 = float(s) * slab_z - SW_NEAR_VOX - 20.0
                z1 = float(s + 1) * slab_z + SW_NEAR_VOX + 20.0
                pts, nrm, run, conf = self.load_points_in_z(z0, z1)
                tree = cKDTree(pts) if len(pts) > 0 else None
                cached = (pts, nrm, run, conf, tree)
                self._slab_cache[cache_key] = cached
            pts, nrm, run, conf, tree = cached
            if tree is None or len(pts) == 0:
                continue
            d, nn = tree.query(q[idx], k=min(12, len(pts)), distance_upper_bound=SW_NEAR_VOX + 6.0, workers=4)
            if d.ndim == 1:
                d = d[:, None]
                nn = nn[:, None]
            miss = ~np.isfinite(d)
            nn_c = np.where(miss, 0, nn)
            diff = q[idx, None, :] - pts[nn_c]
            ac = np.abs((diff * nrm[nn_c]).sum(axis=-1))
            miss |= (d**2 - ac**2) > (SW_BESIDE_VOX**2)
            if skip_turn is not None:
                miss |= np.abs(run[nn_c] - skip_turn[idx, None]) < 0.5
            ac = np.where(miss, np.inf, ac)
            best = np.argmin(ac, axis=1)
            row_i = np.arange(len(idx))
            b_ac = ac[row_i, best]
            b_nn = nn_c[row_i, best]
            aside = _turn_angle(q[idx], self.axis_fn, self.sense) - _turn_angle(pts[b_nn], self.axis_fn, self.sense)
            across[idx] = b_ac
            running[idx] = run[b_nn] + aside - np.round(aside)
            sure[idx] = conf[b_nn]
        return across, running, sure


# ---------------------------------------------------------------------------
# Suite 0: Verbatim competitor baseline summary loaded from cached refs/
# ---------------------------------------------------------------------------


def load_verified_baselines() -> dict[str, Any]:
    """Read verbatim published competitor scores from cached SpiraFolia/sheetwalk JSONs and READMEs."""
    out: dict[str, Any] = {"sources": {}}
    scores_dir = REFS_DIR / "spirafolia/bench/scores_0.5"
    p139_files = {
        "spirafolia_0.5.0": "surfaces_PHerc0139_foliation_0.5.0.json",
        "sheetwalk_1.1.0": "surfaces_PHerc0139_sheetwalk.json",
        "turncount_run": "surfaces_PHerc0139_turncount_run.json",
        "turncount_published": "surfaces_PHerc0139_published.json",
    }
    p139: dict[str, Any] = {}
    for label, fn in p139_files.items():
        p = scores_dir / fn
        if p.exists():
            d = json.loads(p.read_text())
            key = "turncount" if label.startswith("turncount") else ("sheetwalk" if "sheetwalk" in label else "foliation")
            if key in d:
                rec = d[key]
                p139[label] = {
                    "points": rec.get("points"),
                    "covered_pct": round(100.0 * float(rec["covered"]), 2),
                    "right_of_covered_pct": round(100.0 * float(rec["exact"]), 2),
                    "within_one_pct": round(100.0 * float(rec["within_one"]), 2),
                    "right_of_all_pct": round(100.0 * float(rec["of_all"]), 2),
                    "source_file": str(p),
                }
    out["pherc0139_z3072_7936"] = p139

    # PHercParis4 unseen heights (from cached JSONs + SpiraFolia/sheetwalk READMEs)
    p4_unseen: dict[str, Any] = {}
    z15_p = scores_dir / "surfaces_paris4_z15232_all.json"
    if z15_p.exists():
        d = json.loads(z15_p.read_text())
        p4_unseen["z15232_16000"] = {
            k: {
                "covered_pct": round(100.0 * float(v["on_papyrus"]["scored"]), 2),
                "right_of_covered_pct": round(100.0 * float(v["on_papyrus"]["exact"]), 2),
                "within_one_pct": round(100.0 * float(v["on_papyrus"]["within_one"]), 2),
                "right_of_all_pct": round(100.0 * float(v["on_papyrus"]["of_all"]), 2),
            }
            for k, v in d.items()
            if isinstance(v, dict) and "on_papyrus" in v
        }
    z13_p = scores_dir / "surfaces_paris4_z13824_foliation.json"
    if z13_p.exists():
        d = json.loads(z13_p.read_text())
        if "foliation" in d:
            v = d["foliation"]["on_papyrus"]
            p4_unseen["z13824_14592_foliation_0.5.0"] = {
                "covered_pct": round(100.0 * float(v["scored"]), 2),
                "right_of_covered_pct": round(100.0 * float(v["exact"]), 2),
                "within_one_pct": round(100.0 * float(v["within_one"]), 2),
                "right_of_all_pct": round(100.0 * float(v["of_all"]), 2),
            }
    out["phercparis4_unseen"] = p4_unseen

    # Parse sheetwalk docs/how_right.md live (zero hardcoded floats)
    hr_path = REFS_DIR / "sheetwalk/docs/how_right.md"
    if hr_path.exists():
        txt = hr_path.read_text()
        sw_rep: dict[str, Any] = {"source": str(hr_path)}
        m_col = re.search(r"In exchange ([\d.]+)\s*% of our points share their sheet.*with the fit it is ([\d.]+)\s*%", txt, re.S)
        if m_col:
            sw_rep["phercparis4_shared_sheet_collision_pct"] = float(m_col.group(1))
            sw_rep["phercparis4_published_fit_collision_pct"] = float(m_col.group(2))
        ink_sec = txt.split("## Is the ink on the surface?", 1)[1] if "## Is the ink on the surface?" in txt else ""
        m_ink = re.search(
            r"\|\s*sheetwalk\s*\|\s*\*\*([\d.]+)\s*%\*\*\s*\((\d+)\)\s*\|\s*\*\*([\d.]+)\s*%\*\*\s*\((\d+)\)\s*\|\s*\*\*([\d.]+)\s*%\*\*\s*\((\d+)\)\s*\|",
            ink_sec,
        )
        if m_ink:
            sw_rep["phercparis4_ink3d_recall_4vox_pct"] = float(m_ink.group(1))
            sw_rep["phercparis4_ink3d_recall_6vox_pct"] = float(m_ink.group(3))
            sw_rep["phercparis4_ink3d_recall_10vox_pct"] = float(m_ink.group(5))
            sw_rep["phercparis4_ink3d_chance_4_6_10vox_pct"] = [
                float(m_ink.group(2)),
                float(m_ink.group(4)),
                float(m_ink.group(6)),
            ]
        m_fp = re.search(
            r"Of our wrong numbers (\d+)\s*% are certified all the same on the rows, and (\d+) to (\d+)\s*% on the fibres",
            txt,
        )
        if m_fp:
            sw_rep["certify_fp_wrong_certified_rows_pct"] = float(m_fp.group(1))
            sw_rep["certify_fp_wrong_certified_fibres_pct"] = [float(m_fp.group(2)), float(m_fp.group(3))]
        sw_rm = REFS_DIR / "readmes/sheetwalk_README.md"
        if sw_rm.exists():
            rm_txt = sw_rm.read_text()
            m_hx = re.search(
                r"([\d.]+)\s*% of the points of such patches lie within 4 voxels.*?([\d.]+)\s*% within 4 voxels of its strip",
                rm_txt,
                re.S,
            )
            if m_hx:
                sw_rep["herculex_atlas15k_within_4vox_pct"] = float(m_hx.group(1))
                sw_rep["herculex_atlas15k_strip_within_4vox_pct"] = float(m_hx.group(2))
        out["sheetwalk_1.1.0_reported"] = sw_rep
    return out


# ---------------------------------------------------------------------------
# Suite 1: PHerc0139 z=3072..7936 (SpiraFolia exact protocol)
# ---------------------------------------------------------------------------


def _unwrap_along_cols(turns: np.ndarray, cols: np.ndarray) -> np.ndarray:
    """Exact SpiraFolia/bench/winding.py column-wise circular unwrap."""
    n = int(cols.max()) + 1
    q = np.bincount(cols, np.cos(2.0 * np.pi * turns), minlength=n) + 1j * np.bincount(
        cols, np.sin(2.0 * np.pi * turns), minlength=n
    )
    cnt = np.bincount(cols, minlength=n)
    seen = cnt > 0
    ang = np.full(n, np.nan, dtype=np.float64)
    ang[seen] = np.unwrap(np.angle(q[seen])) / (2.0 * np.pi)
    ref = ang[cols]
    return ref + _wrap_half(turns - ref)


def eval_pherc0139_winding(
    surfaces_dir: Path,
    *,
    tool: str = "scrollfoliate",
    max_pts: int = 1_000_000,
    transform_3x4: np.ndarray | None = None,
    input_scale: float = 1.0,
    sense: int = -1,
    compute_chance: bool = True,
) -> dict[str, Any]:
    """Evaluate a PHerc0139 surface folder against team traces w023..w059 (excl. w041..w046).

    Matches ``SpiraFolia/bench/surfaces.py`` + ``winding.py`` verbatim:
    half-node trace sampling, column-wise circular unwrap, consecutive trace integer alignment,
    contradicting-point exclusion (5-vox radius), BFS ``walk()`` unwrap per connected surface
    component, slab-wise bilinear grid upsampling (``f = max(round(step / 2.5), 1)``),
    2 wrap groups (<=43 and >43), 1 global integer offset per group, and Euclidean ``near=3.0``.
    """
    axis_p = REFS_DIR / "spirafolia/bench/PHerc0139_axis_9um.json"
    traces_dir = CACHE_ROOT / "traces/PHerc0139"
    if not axis_p.exists() or not traces_dir.exists():
        return {"status": "skipped", "reason": "Missing PHerc0139 axis or traces in community_eval cache."}
    axis_fn, sense = _load_axis_callable(axis_p, scale=1.0, sense=sense)
    origin = P139_ORIGIN_ZYX
    shape = P139_SHAPE_ZYX

    by_trace: dict[int, tuple[np.ndarray, np.ndarray]] = {}
    for seg_d in sorted(traces_dir.iterdir()):
        if not seg_d.is_dir():
            continue
        m = re.search(r"__w(\d+)_|-w(\d+)_", seg_d.name)
        if not m:
            continue
        w = int(m.group(1) or m.group(2))
        if not (23 <= w <= 59) or (41 <= w <= 46) or not (seg_d / "x.tif").exists():
            continue
        arr = np.stack([tifffile.imread(seg_d / f"{c}.tif") for c in "zyx"], axis=-1).astype(np.float64)
        v = (arr > 0.0).all(axis=-1)
        quad = v[:-1, :-1] & v[1:, :-1] & v[:-1, 1:] & v[1:, 1:]
        p_parts, c_parts = [], []
        for fa in (0.0, 0.5):
            for fb in (0.0, 0.5):
                b_pts = (
                    arr[:-1, :-1] * ((1.0 - fa) * (1.0 - fb))
                    + arr[1:, :-1] * (fa * (1.0 - fb))
                    + arr[:-1, 1:] * ((1.0 - fa) * fb)
                    + arr[1:, 1:] * (fa * fb)
                    - origin
                )
                keep = quad & (b_pts[..., 0] >= 0.0) & (b_pts[..., 0] < shape[0])
                p_parts.append(b_pts[keep].astype(np.float32))
                c_parts.append(np.nonzero(keep)[1])
        p_cat = np.concatenate(p_parts)
        c_cat = np.concatenate(c_parts)
        if len(p_cat) == 0:
            continue
        t_unw = _unwrap_along_cols(_turn_angle(p_cat + origin, axis_fn, sense), c_cat)
        by_trace[w] = (p_cat, t_unw)
    if not by_trace:
        return {"status": "skipped", "reason": "No PHerc0139 trace meshes in z=[3072,7936)."}

    # Consecutive trace integer-turn alignment (verbatim winding.py)
    rng_al = np.random.default_rng(0)
    off: dict[int, int] = {}
    turn_scale = 2.0 * np.pi * 1200.0
    for w in sorted(by_trace):
        if (w - 1) not in by_trace:
            off[w] = 0
            continue
        p_cur, u_cur = by_trace[w]
        p_prv, u_prv = by_trace[w - 1]
        ia = rng_al.choice(len(p_cur), min(len(p_cur), 40_000), replace=False)
        ib = rng_al.choice(len(p_prv), min(len(p_prv), 150_000), replace=False)
        tree = cKDTree(np.c_[p_prv[ib, 0], u_prv[ib] * turn_scale])
        hits_k = {
            k: int(np.isfinite(tree.query(np.c_[p_cur[ia, 0], (u_cur[ia] + k) * turn_scale], distance_upper_bound=25.0, workers=4)[0]).sum())
            for k in range(-4, 5)
        }
        off[w] = off[w - 1] + max(hits_k, key=hits_k.get) + 1

    ls = sorted(by_trace)
    P = np.concatenate([by_trace[w][0] for w in ls])
    V = np.concatenate([by_trace[w][1] + off[w] for w in ls])
    L = np.concatenate([np.full(len(by_trace[w][0]), w, dtype=np.int32) for w in ls])
    in_box = (P[:, 1:] >= 0.0).all(axis=1) & (P[:, 1:] < shape[1:]).all(axis=1)
    P, V, L = P[in_box], V[in_box], L[in_box]
    groups = (L > 43).astype(np.int32)
    good = ~_contradicting_points(P, V, groups, P139_SLAB_Z)
    P, V, groups, L = P[good], V[good], groups[good], L[good]
    n_non_contradicting = int(len(P))
    if len(P) > max_pts:
        sel = np.random.default_rng(0).choice(len(P), max_pts, replace=False)
        P, V, groups, L = P[sel], V[sel], groups[sel], L[sel]
    slabs = (P[:, 0] // P139_SLAB_Z).astype(np.int32)

    # Build SpiraFolia/bench/surfaces.py grids (apply transform_3x4 to surface mesh, matching verbatim protocol)
    cut = SF_CUT.get(tool, 0.0)
    grids: list[tuple[np.ndarray, np.ndarray, float]] = []
    for x_tif in sorted(surfaces_dir.rglob("x.tif")):
        d = x_tif.parent
        meta_p = d / "meta.json"
        if not meta_p.exists():
            continue
        meta = json.loads(meta_p.read_text())
        if tool == "foliation":
            num = int(meta["foliation"]["turn"])
        elif tool == "turncount":
            num = int(meta["turn"])
        else:
            m_w = re.search(r"w(\d+)$", d.name) or re.search(r"w(\d+)", d.name)
            if not m_w:
                continue
            num = int(m_w.group(1))
        g = np.stack([tifffile.imread(d / f"{c}.tif") for c in "zyx"], axis=-1).astype(np.float64)
        ok = (g > 0.0).all(axis=-1)
        if transform_3x4 is not None:
            g = (g * float(input_scale)) @ transform_3x4[:, :3].T + transform_3x4[:, 3]
        elif input_scale != 1.0:
            g = g * float(input_scale)
        g = g - origin
        keep = ok & (g[..., 0] > -40.0) & (g[..., 0] < shape[0] + 40.0)
        if not keep.any():
            continue
        rr, cc = np.nonzero(keep.any(axis=1))[0], np.nonzero(keep.any(axis=0))[0]
        rs = slice(max(int(rr[0]) - 1, 0), int(rr[-1]) + 2)
        cs = slice(max(int(cc[0]) - 1, 0), int(cc[-1]) + 2)
        g, ok_s = g[rs, cs], keep[rs, cs]
        if min(ok_s.shape) < 2:
            continue
        v_grid = np.full(ok_s.shape, np.nan, dtype=np.float64)
        parts, n_parts = nd_label(ok_s)
        target_n = num + cut + 0.5
        for cid in range(1, n_parts + 1):
            q_mask = parts == cid
            if int(q_mask.sum()) < 4:
                continue
            t_local = _turn_angle(g[q_mask] + origin, axis_fn, sense)
            v_walk = _walk_grid_turns(t_local, q_mask)
            v_grid[q_mask] = v_walk + np.rint(np.median(target_n - v_walk))
        g[~ok_s] = -1e4
        step = 1.0 / float(meta["scale"][0])
        grids.append((g, v_grid, step))

    def _query_points(pts_q: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        w_out = np.zeros(len(pts_q), dtype=np.float64)
        ok_out = np.zeros(len(pts_q), dtype=np.bool_)
        t_q = _turn_angle(pts_q + origin, axis_fn, sense)
        at = (pts_q[:, 0] // P139_SLAB_Z).astype(np.int32)
        for k in np.unique(at):
            m = np.flatnonzero(at == k)
            rough = cKDTree(np.unique((pts_q[m] // 16.0).astype(np.int32), axis=0) * 16.0 + 8.0)
            q_list, v_list = [], []
            z_lo, z_hi = P139_SLAB_Z * k - 30.0, P139_SLAB_Z * (k + 1) + 30.0
            for g, v_g, step in grids:
                r_idx = np.flatnonzero(((g[..., 0] >= z_lo) & (g[..., 0] <= z_hi)).any(axis=1))
                if len(r_idx) < 2:
                    continue
                rs = slice(int(r_idx[0]), int(r_idx[-1]) + 1)
                a_sub, b_sub = g[rs], v_g[rs]
                close = np.isfinite(rough.query(a_sub.reshape(-1, 3), distance_upper_bound=2.0 * step + 16.0)[0]).reshape(b_sub.shape)
                if not close.any():
                    continue
                a_sub = np.where((close & np.isfinite(b_sub))[..., None], a_sub, -1e4)
                c_idx = np.flatnonzero(close.any(axis=0))
                cs = slice(int(c_idx[0]), int(c_idx[-1]) + 1)
                a_sub, b_sub = a_sub[:, cs], b_sub[:, cs]
                if min(b_sub.shape) < 2:
                    continue
                f = max(int(round(step / 2.5)), 1)
                a_tmp = a_sub.copy()
                a_tmp[..., 0] = np.where(a_tmp[..., 0] < -1e3, -1.0, a_tmp[..., 0] + 100.0)
                x_up, there = _upsample_surface_grid(a_tmp, f)
                ii, jj = np.nonzero(there)
                pts_up = x_up[there]
                pts_up[:, 0] -= 100.0
                v0 = b_sub[
                    np.minimum((ii + f // 2) // f, len(b_sub) - 1),
                    np.minimum((jj + f // 2) // f, b_sub.shape[1] - 1),
                ]
                fin = np.isfinite(v0)
                if fin.any():
                    q_list.append(pts_up[fin].astype(np.float32))
                    v_list.append(v0[fin])
            if not q_list:
                continue
            q_cat = np.concatenate(q_list)
            v_cat = np.concatenate(v_list)
            dist, nn = cKDTree(q_cat, balanced_tree=False, compact_nodes=False).query(
                pts_q[m], distance_upper_bound=SF_NEAR_VOX, workers=4
            )
            hit = np.isfinite(dist)
            ok_out[m] = hit
            nn_c = np.minimum(nn, len(q_cat) - 1)
            w_out[m] = v_cat[nn_c] + _wrap_half(t_q[m] - v_cat[nn_c])
        return w_out, ok_out

    W, covered = _query_points(P)
    exact_hits = np.zeros(len(P), dtype=np.bool_)
    w1_hits = np.zeros(len(P), dtype=np.bool_)
    group_shifts: dict[str, int] = {}
    for g_id in (0, 1):
        m = covered & (groups == g_id)
        if not m.any():
            continue
        diff = np.rint(W[m] - V[m]).astype(np.int64)
        shift, _ = _majority_int(diff)
        group_shifts[str(g_id)] = shift
        err = np.abs(diff - shift)
        exact_hits[m] = err == 0
        w1_hits[m] = err <= 1

    exact_by_slab = [
        round(float(exact_hits[covered & (slabs == k)].mean()), 3)
        for k in np.unique(slabs)
        if (covered & (slabs == k)).any()
    ]
    chance_cov_pct: float | None = None
    if compute_chance:
        p_ch = chance_shift_points(P, L, seed=1)
        _, cov_ch = _query_points(p_ch)
        chance_cov_pct = round(100.0 * float(cov_ch.mean()), 2)

    cov_rate = float(covered.mean())
    roc = float(exact_hits[covered].mean()) if covered.any() else 0.0
    w1 = float(w1_hits[covered].mean()) if covered.any() else 0.0
    return {
        "status": "ok",
        "tool": tool,
        "surfaces_dir": str(surfaces_dir),
        "input_scale": float(input_scale),
        "transform_applied": transform_3x4 is not None,
        "sense": int(sense),
        "n_non_contradicting": n_non_contradicting,
        "n_points": int(len(P)),
        "covered_pct": round(100.0 * cov_rate, 2),
        "right_of_covered_pct": round(100.0 * roc, 2),
        "within_one_pct": round(100.0 * w1, 2),
        "right_of_all_pct": round(100.0 * (roc * cov_rate), 2),
        "chance_covered_pct": chance_cov_pct,
        "group_shifts": group_shifts,
        "exact_by_slab": exact_by_slab,
        "ci_right_of_all": bootstrap_group_ci(exact_hits, slabs),
        "ci_covered": bootstrap_group_ci(covered, slabs),
    }


# ---------------------------------------------------------------------------
# Suite 2: PHercParis4 whole-scroll & unseen heights
# ---------------------------------------------------------------------------


def eval_phercparis4_unseen(
    surfaces_dir: Path,
    *,
    tool: str = "scrollfoliate",
    z_range: tuple[int, int] | None = None,
    sense: int = 1,
) -> dict[str, Any]:
    """Evaluate PHercParis4 counted rows, fibres, strips, patches, collision rate & rim drift.

    ``sense=+1`` matches PHercParis4's physical CCW-outward spiral direction (verified across
    sheetwalk, SpiraFolia, ScrollFoliate, and human-verified patches in #442/#444/#445).
    Pass ``sense=-1`` explicitly only to reproduce legacy pre-#446 diagnostics.
    """
    p4_dir = CACHE_ROOT / "paris4"
    umb_p = p4_dir / "umbilicus.json"
    if not umb_p.exists():
        return {"status": "skipped", "reason": "Missing PHercParis4 ground truth in community_eval cache."}
    axis_fn, sense = _load_axis_callable(umb_p, scale=1.0, sense=sense)
    idx = WindingSurfaceIndex(surfaces_dir, axis_fn, sense, tool=tool)
    z_lo, z_hi = z_range if z_range is not None else (0, 18946)

    res: dict[str, Any] = {"status": "ok", "tool": tool, "sense": int(sense), "z_range": [z_lo, z_hi], "surfaces_dir": str(surfaces_dir)}

    # 1. Strips (same_windings.json)
    sw_p = p4_dir / "same_windings.json"
    if sw_p.exists():
        data = json.loads(sw_p.read_text())
        s_pts, s_grp, s_trn = [], [], []
        for gi, col in enumerate(data.get("collections", {}).values()):
            arr = np.array([p["p"][::-1] for _, p in sorted(col["points"].items(), key=lambda kv: int(kv[0]))], float)
            if len(arr) > 1 and arr[:, 0].min() >= z_lo and arr[:, 0].max() < z_hi:
                t = np.unwrap(_turn_angle(arr, axis_fn, sense) * 2.0 * np.pi) / (2.0 * np.pi)
                s_pts.append(arr)
                s_grp.append(np.full(len(arr), gi))
                s_trn.append(t)
        if s_pts:
            P = np.concatenate(s_pts)
            G = np.concatenate(s_grp)
            T = np.concatenate(s_trn)
            ac, run, _ = idx.query_sheetwalk(P)
            on = ac < SW_THICK_VOX
            right = np.zeros(len(P), dtype=np.bool_)
            for gi in np.unique(G):
                m = (G == gi) & on
                if m.sum() >= 2:
                    off = np.rint(run[m] - T[m])
                    maj, _ = _majority_int(off)
                    right[m] = off == maj
            ac_ch, _, _ = idx.query_sheetwalk(chance_shift_points(P, G, seed=1))
            res["strips"] = {
                "n_strips": int(len(np.unique(G))),
                "n_points": int(len(P)),
                "on_it_pct": round(100.0 * float(on.mean()), 2),
                "right_pct": round(100.0 * float(right.mean()), 2),
                "chance_on_it_pct": round(100.0 * float((ac_ch < SW_THICK_VOX).mean()), 2),
                "ci_right": bootstrap_group_ci(right, G),
            }

    # 2. Counted rows (relative_windings.json) + rim drift by winding bin
    rw_p = p4_dir / "relative_windings.json"
    if rw_p.exists():
        data = json.loads(rw_p.read_text())
        pair_ok, pair_grp, pair_bin = [], [], []
        pair_ok_ch = []
        for gi, col in enumerate(data.get("collections", {}).values()):
            pts = [(*p["p"][::-1], p["wind_a"]) for p in col["points"].values() if p.get("wind_a") is not None]
            if len(pts) < 4:
                continue
            arr = np.array(sorted(pts, key=lambda x: x[3]), dtype=np.float64)
            if arr[:, 0].min() < z_lo or arr[:, 0].max() >= z_hi:
                continue
            P = arr[:, :3]
            W = arr[:, 3]
            ac, run, _ = idx.query_sheetwalk(P)
            valid = np.flatnonzero(ac < SW_THICK_VOX)
            if len(valid) >= 2:
                # Unwrap angular crossings
                t_seq = _turn_angle(P, axis_fn, sense)
                unw = run.copy()
                unw[1:] += np.cumsum(np.round(np.diff(t_seq)))
                for a_i in range(len(valid)):
                    for b_i in range(a_i + 1, len(valid)):
                        ia, ib = valid[a_i], valid[b_i]
                        ok = abs((unw[ib] - unw[ia]) - (W[ib] - W[ia])) < 0.5
                        pair_ok.append(1.0 if ok else 0.0)
                        pair_grp.append(gi)
                        pair_bin.append(int(W[ia]))
            # Chance baseline
            P_ch = chance_shift_points(P, np.zeros(len(P), dtype=int), seed=1 + gi)
            ac_ch, run_ch, _ = idx.query_sheetwalk(P_ch)
            vc = np.flatnonzero(ac_ch < SW_THICK_VOX)
            if len(vc) >= 2:
                ia, ib = vc[0], vc[-1]
                pair_ok_ch.append(1.0 if abs((run_ch[ib] - run_ch[ia]) - (W[ib] - W[ia])) < 0.5 else 0.0)
        if pair_ok:
            ok_arr = np.asarray(pair_ok)
            grp_arr = np.asarray(pair_grp)
            bin_arr = np.asarray(pair_bin)
            rim_bins: dict[str, float] = {}
            for lo_b, hi_b in ((0, 40), (40, 65), (65, 80), (80, 100), (100, 135)):
                bm = (bin_arr >= lo_b) & (bin_arr < hi_b)
                if bm.any():
                    rim_bins[f"w{lo_b}_{hi_b}"] = round(100.0 * float(ok_arr[bm].mean()), 2)
            res["counted_rows"] = {
                "n_pairs": int(len(ok_arr)),
                "pair_right_pct": round(100.0 * float(ok_arr.mean()), 2),
                "chance_pair_right_pct": round(100.0 * float(np.mean(pair_ok_ch)), 2) if pair_ok_ch else None,
                "ci_pair_right": bootstrap_group_ci(ok_arr, grp_arr),
                "by_winding_bin_pct": rim_bins,
            }

    # 3. Shared-sheet collision check on sample slice (target 0.0% vs sheetwalk 12.7%)
    mid_z = 0.5 * (z_lo + z_hi)
    pts, nrm, run, _ = idx.load_points_in_z(mid_z - 300.0, mid_z + 300.0)
    if len(pts) > 50:
        sample_n = min(len(pts), 50_000)
        sel = np.random.default_rng(0).choice(len(pts), sample_n, replace=False)
        ac_dup, _, _ = idx.query_sheetwalk(pts[sel], skip_turn=run[sel])
        res["shared_sheet_collision_pct"] = round(100.0 * float((ac_dup < SW_THICK_VOX).mean()), 3)

    # Verify verified_patches & eval_fibers counts and score sample when present
    vp_dir = p4_dir / "verified_patches"
    if vp_dir.exists():
        vp_pts, vp_grp, vp_trn = [], [], []
        for gi, pd in enumerate(sorted(vp_dir.iterdir())):
            if not (pd / "x.tif").exists():
                continue
            a = np.stack([tifffile.imread(pd / f"{c}.tif") for c in "zyx"], axis=-1).astype(np.float64)
            ok = (a > 0).all(axis=-1) & (a[..., 0] >= z_lo) & (a[..., 0] < z_hi)
            if ok.sum() < SW_FEW_PTS:
                continue
            p = a[ok]
            if len(p) > 4000:
                p = p[np.random.default_rng(gi).choice(len(p), 4000, replace=False)]
            t = _turn_angle(p, axis_fn, sense)
            vp_pts.append(p)
            vp_grp.append(np.full(len(p), gi))
            vp_trn.append(t)
        if vp_pts:
            P = np.concatenate(vp_pts)
            G = np.concatenate(vp_grp)
            T = np.concatenate(vp_trn)
            ac, run, _ = idx.query_sheetwalk(P)
            on = ac < SW_THICK_VOX
            right = np.zeros(len(P), dtype=np.bool_)
            for gi in np.unique(G):
                m = (G == gi) & on
                if m.sum() >= SW_FEW_PTS:
                    off = np.rint(run[m] - T[m])
                    maj, _ = _majority_int(off)
                    right[m] = off == maj
            ac_ch, _, _ = idx.query_sheetwalk(chance_shift_points(P, G, seed=1))
            res["verified_patches"] = {
                "n_patches": int(len(np.unique(G))),
                "n_points": int(len(P)),
                "on_it_pct": round(100.0 * float(on.mean()), 2),
                "right_pct": round(100.0 * float(right.mean()), 2),
                "chance_on_it_pct": round(100.0 * float((ac_ch < SW_THICK_VOX).mean()), 2),
                "ci_right": bootstrap_group_ci(right, G),
            }

    ef_dir = p4_dir / "eval_fibers"
    if ef_dir.exists():
        f_pts, f_grp, f_trn = [], [], []
        for gi, fp in enumerate(sorted(ef_dir.glob("*.json"))):
            try:
                d = json.loads(fp.read_text())
            except Exception:
                continue
            line = np.asarray(d.get("line_points") or [], dtype=np.float64).reshape(-1, 3)
            if len(line) < 5:
                continue
            line = line[:, ::-1] / FIBRE_FINER
            s_len = np.append(0.0, np.cumsum(np.linalg.norm(np.diff(line, axis=0), axis=1)))
            pts = np.stack([np.interp(np.arange(0.0, s_len[-1], 10.0), s_len, c) for c in line.T], axis=1)
            ok = (pts[:, 0] >= z_lo) & (pts[:, 0] < z_hi)
            if ok.sum() < 20:
                continue
            t = np.unwrap(_turn_angle(pts[ok], axis_fn, sense) * 2.0 * np.pi) / (2.0 * np.pi)
            f_pts.append(pts[ok])
            f_grp.append(np.full(int(ok.sum()), gi))
            f_trn.append(t)
        if f_pts:
            P = np.concatenate(f_pts)
            G = np.concatenate(f_grp)
            T = np.concatenate(f_trn)
            ac, run, _ = idx.query_sheetwalk(P)
            on = ac < SW_THICK_VOX
            right = np.zeros(len(P), dtype=np.bool_)
            for gi in np.unique(G):
                m = (G == gi) & on
                if m.sum() >= SW_FEW_PTS:
                    off = np.rint(run[m] - T[m])
                    maj, _ = _majority_int(off)
                    right[m] = off == maj
            ac_ch, _, _ = idx.query_sheetwalk(chance_shift_points(P, G, seed=1))
            res["eval_fibers"] = {
                "n_fibers": int(len(np.unique(G))),
                "n_points": int(len(P)),
                "on_it_pct": round(100.0 * float(on.mean()), 2),
                "right_pct": round(100.0 * float(right.mean()), 2),
                "chance_on_it_pct": round(100.0 * float((ac_ch < SW_THICK_VOX).mean()), 2),
                "ci_right": bootstrap_group_ci(right, G),
            }

    res["ink3d_recall_note"] = "Evaluate 4/6/10-vox recall against PHercParis4 public ink-3d zarr via S3ZarrClient when --with-ink3d is passed."
    return res


# ---------------------------------------------------------------------------
# Suite 3: ATLAS-15k / ATLAS-30K & KOLLEMA touching-sheet pairs
# ---------------------------------------------------------------------------


def eval_atlas_and_kollema(
    surfaces_dir: Path | None = None,
    *,
    scroll: str = "PHercParis4",
    max_kollema_pairs: int = 50_000,
) -> dict[str, Any]:
    """Inspect cached ATLAS-15k/30K & KOLLEMA datasets; score surfaces if supplied."""
    out: dict[str, Any] = {"status": "ok"}
    a15_p = CACHE_ROOT / "atlas15k/data/train-00000-of-00018.parquet"
    a30_s = CACHE_ROOT / "atlas30k/surfaces/train-00000-of-00059.parquet"
    a30_p = CACHE_ROOT / "atlas30k/pairs/train-00000-of-00001.parquet"
    kol_p = CACHE_ROOT / "kollema/pairs.csv.gz"

    if a15_p.exists():
        import pyarrow.parquet as pq

        pf = pq.ParquetFile(a15_p)
        tbl = pf.read(columns=["scroll", "3DINK_PRIZE_ALLOWED"]).to_pydict()
        allowed_n = sum(1 for v in tbl["3DINK_PRIZE_ALLOWED"] if v)
        out["atlas15k_shard0"] = {
            "rows": int(pf.metadata.num_rows),
            "prize_allowed_true": int(allowed_n),
            "prize_allowed_false_excluded": int(pf.metadata.num_rows - allowed_n),
        }
    if a30_s.exists() and a30_p.exists():
        import pyarrow.parquet as pq

        pfs = pq.ParquetFile(a30_s)
        pfp = pq.ParquetFile(a30_p)
        out["atlas30k_shard0"] = {
            "surfaces_rows": int(pfs.metadata.num_rows),
            "pairs_rows": int(pfp.metadata.num_rows),
        }
    if kol_p.exists():
        touch_cnt = 0
        same_cnt = 0
        scroll_counts: dict[str, int] = {}
        with gzip.open(kol_p, "rt") as f:
            header = f.readline().strip().split(",")
            i_sc = header.index("part") if "part" in header else (header.index("scroll") if "scroll" in header else 0)
            i_ap = header.index("apart") if "apart" in header else -1
            for n_line, line in enumerate(f):
                if n_line >= max_kollema_pairs:
                    break
                cols = line.rstrip("\n").split(",")
                sc = cols[i_sc]
                scroll_counts[sc] = scroll_counts.get(sc, 0) + 1
                if i_ap >= 0:
                    if cols[i_ap] == "1":
                        touch_cnt += 1
                    elif cols[i_ap] == "0":
                        same_cnt += 1
        out["kollema_pairs_sample"] = {
            "columns": header,
            "sampled_rows": touch_cnt + same_cnt if (touch_cnt + same_cnt) else min(max_kollema_pairs, sum(scroll_counts.values())),
            "same_sheet_pairs_apart0": same_cnt,
            "touching_sheet_pairs_apart1": touch_cnt,
            "top_parts": sorted(scroll_counts.items(), key=lambda kv: -kv[1])[:8],
        }
    if surfaces_dir is not None:
        out["note"] = f"Ready to score {surfaces_dir} on scroll={scroll} once matched umbilicus JSON is supplied."
    return out


# ---------------------------------------------------------------------------
# Suite 4: PHerc0332 & PHerc1451 hand-traced fibres + certification FP rate
# ---------------------------------------------------------------------------


def eval_fibers_certify(
    scroll: str,
    surfaces_dir: Path,
    umbilicus_path: Path,
    *,
    tool: str = "scrollfoliate",
    scale: float = FIBRE_FINER,
    sense: int | None = None,
) -> dict[str, Any]:
    """Evaluate next-turn fibre accuracy & certificate FP rate matching sheetwalk/bench/certify.py verbatim.

    Checks ``certificate.tif`` at 1:1 mesh resolution (0..100, >=80 certified) across every
    intermediate winding step along the straight segment between turn pairs (``ALONG=16``,
    ``MOST=40``). Falls back to ``confidence.tif`` only if ``certificate.tif`` is absent.
    """
    fib_dir = CACHE_ROOT / "fibers" / scroll
    if not fib_dir.exists() or not umbilicus_path.exists():
        return {"status": "skipped", "reason": f"Missing fibres or umbilicus for {scroll}."}
    resolved_sense = sense if sense is not None else FIBRE_SCROLL_SENSE.get(scroll)
    axis_fn, resolved_sense = _load_axis_callable(umbilicus_path, scale=scale, sense=resolved_sense)

    pa_list, pb_list, fg_list = [], [], []
    for fi, fp in enumerate(sorted(fib_dir.glob("*.json"))):
        try:
            d = json.loads(fp.read_text())
        except Exception:
            continue
        if (d.get("hv_classification") or {}).get("automatic_tag") != "H":
            continue
        line = np.asarray(d.get("line_points") or [], dtype=np.float64).reshape(-1, 3)
        if len(line) < 5:
            continue
        line = (line[:, ::-1] + 0.5) / FIBRE_FINER - 0.5
        s_len = np.append(0.0, np.cumsum(np.linalg.norm(np.diff(line, axis=0), axis=1)))
        pts = np.stack([np.interp(np.arange(0.0, s_len[-1], 2.0), s_len, c) for c in line.T], axis=1)
        trn = np.unwrap(_turn_angle(pts, axis_fn, resolved_sense) * 2.0 * np.pi) / (2.0 * np.pi)
        if len(pts) < 20 or np.ptp(trn) <= 1.0:
            continue
        order = np.argsort(trn)
        beg = np.arange(trn.min(), trn.max() - 1.0, FIBRE_STEP_TURN)
        ia = order[np.searchsorted(trn[order], beg).clip(max=len(trn) - 1)]
        ib = order[np.searchsorted(trn[order], beg + 1.0).clip(max=len(trn) - 1)]
        ok = (np.abs(trn[ia] - beg) < 0.02) & (np.abs(trn[ib] - beg - 1.0) < 0.02)
        if ok.any():
            pa_list.append(pts[ia[ok]])
            pb_list.append(pts[ib[ok]])
            fg_list.append(np.full(int(ok.sum()), fi, dtype=np.int32))
    if not pa_list:
        return {"status": "skipped", "reason": f"No multi-turn tag-H fibres for {scroll}."}

    PA, PB, FG = np.concatenate(pa_list), np.concatenate(pb_list), np.concatenate(fg_list)
    c_a = axis_fn(PA[:, 0])
    c_b = axis_fn(PB[:, 0])
    r_a = np.hypot(PA[:, 1] - c_a[:, 0], PA[:, 2] - c_a[:, 1])
    r_b = np.hypot(PB[:, 1] - c_b[:, 0], PB[:, 2] - c_b[:, 1])

    cut = SF_CUT.get(tool, 0.0)
    w_imgs: dict[int, list[np.ndarray]] = {}
    w_certs: dict[int, np.ndarray] = {}
    w_cert_is_unit: dict[int, bool] = {}
    w_heights: dict[int, tuple[np.ndarray, np.ndarray]] = {}
    w_cols: dict[int, int] = {}
    has_cert_tif = False
    has_conf_tif = False
    for x_tif in sorted(surfaces_dir.rglob("x.tif")):
        place = x_tif.parent
        m_w = re.search(r"w(\d+)$", place.name) or re.search(r"w(\d+)", place.name)
        if not m_w:
            continue
        num = int(m_w.group(1))
        imgs = []
        for c in "zyx":
            tp = place / f"{c}.tif"
            try:
                imgs.append(tifffile.memmap(tp, mode="r"))
            except ValueError:
                imgs.append(tifffile.imread(tp))
        z_arr = np.where(np.asarray(imgs[0]) > 0.0, np.asarray(imgs[0]), np.nan)
        if not np.isfinite(z_arr).any():
            continue
        w_imgs[num] = imgs
        w_cols[num] = int(imgs[0].shape[1])
        w_heights[num] = (np.nanmin(z_arr, axis=1), np.nanmax(z_arr, axis=1))
        cert_p = place / "certificate.tif"
        conf_p = place / "confidence.tif"
        if cert_p.exists():
            c_arr = tifffile.imread(cert_p)
            w_certs[num] = c_arr
            w_cert_is_unit[num] = bool(
                np.issubdtype(c_arr.dtype, np.floating)
                and np.isfinite(c_arr).any()
                and float(np.nanmax(c_arr)) <= 1.0 + 1e-6
            )
            has_cert_tif = True
        elif conf_p.exists():
            c_arr = tifffile.imread(conf_p)
            w_certs[num] = c_arr
            w_cert_is_unit[num] = bool(
                np.issubdtype(c_arr.dtype, np.floating)
                and np.isfinite(c_arr).any()
                and float(np.nanmax(c_arr)) <= 1.0 + 1e-6
            )
            has_conf_tif = True
    if not w_imgs:
        return {"status": "skipped", "reason": f"No valid winding meshes under {surfaces_dir}."}

    low_z = min(float(np.nanmin(lo)) for lo, _ in w_heights.values())
    high_z = max(float(np.nanmax(hi)) for _, hi in w_heights.values())
    inside = (np.minimum(PA[:, 0], PB[:, 0]) > low_z + 40.0) & (np.maximum(PA[:, 0], PB[:, 0]) < high_z - 40.0)
    PA, PB, FG = PA[inside], PB[inside], FG[inside]

    all_on, all_apart, all_cert = [], [], []
    for g_id in np.unique(FG):
        gm = FG == g_id
        fa, fb = PA[gm], PB[gm]
        both_p = np.concatenate([fa, fb])
        z0, z1 = float(both_p[:, 0].min()) - 40.0, float(both_p[:, 0].max()) + 40.0
        ymin, ymax = both_p[:, 1:].min(axis=0) - 60.0, both_p[:, 1:].max(axis=0) + 60.0
        found = []
        for n_id, imgs in w_imgs.items():
            lo_r, hi_r = w_heights[n_id]
            rows = np.flatnonzero((hi_r >= z0) & (lo_r < z1))
            if len(rows) < 2:
                continue
            sl = slice(int(rows[0]), int(rows[-1]) + 1)
            pts = np.stack([im[sl] for im in imgs], axis=-1).astype(np.float64)
            ok = (pts > 0.0).all(axis=-1)
            pts[~ok] = np.nan
            t_grid = np.full(ok.shape, np.nan, dtype=np.float64)
            t_grid[ok] = _turn_angle(pts[ok], axis_fn, resolved_sense)
            t_grid = _follow_grid_turns(t_grid)
            across = np.cross(np.gradient(pts, axis=0), np.gradient(pts, axis=1))
            nlen = np.linalg.norm(across, axis=-1, keepdims=True)
            across = np.where(nlen > 1e-6, across / np.maximum(nlen, 1e-6), np.nan)
            good = np.isfinite(across).all(axis=-1) & np.isfinite(t_grid)
            if not good.any():
                continue
            p_g, a_g, t_g = pts[good], across[good], t_grid[good]
            k_box = ((p_g[:, 1:] > ymin) & (p_g[:, 1:] < ymax)).all(axis=1)
            if not k_box.any():
                continue
            target_n = n_id + cut + 0.5
            run_g = t_g[k_box] + np.rint(np.median(target_n - t_g))
            rr, cc = np.nonzero(good)
            flat_idx = (rr[k_box] + int(rows[0])) * w_cols[n_id] + cc[k_box]
            found.append((p_g[k_box], a_g[k_box], run_g, np.full(int(k_box.sum()), n_id, dtype=np.int32), flat_idx))
        if not found:
            all_on.append(np.zeros(len(fa), dtype=np.bool_))
            all_apart.append(np.zeros(len(fa), dtype=np.float64))
            all_cert.append(np.zeros(len(fa), dtype=np.bool_))
            continue

        P_m, A_m, R_m, WN_m, PL_m = (np.concatenate(part) for part in zip(*found))
        tree = cKDTree(P_m)
        t_pm = _turn_angle(P_m, axis_fn, resolved_sense)

        def _nearest(q_pts: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
            away, nn = tree.query(q_pts, k=min(12, len(P_m)), distance_upper_bound=SW_NEAR_VOX + 6.0)
            if away.ndim == 1:
                away, nn = away[:, None], nn[:, None]
            miss = ~np.isfinite(away)
            nn_c = np.where(miss, 0, nn)
            ac = np.abs(((q_pts[:, None] - P_m[nn_c]) * A_m[nn_c]).sum(axis=-1))
            miss |= (away**2 - ac**2) > (SW_BESIDE_VOX**2)
            ac = np.where(miss, np.inf, ac)
            best = ac.argmin(axis=1)
            ri = np.arange(len(q_pts))
            bi = nn_c[ri, best]
            aside = _turn_angle(q_pts, axis_fn, resolved_sense) - t_pm[bi]
            return ac[ri, best], R_m[bi] + aside - np.round(aside)

        oa, ra = _nearest(fa)
        ob, rb = _nearest(fb)
        on = (oa < SW_THICK_VOX) & (ob < SW_THICK_VOX)
        aside_ab = _turn_angle(fb, axis_fn, resolved_sense) - _turn_angle(fa, axis_fn, resolved_sense)
        apart = np.rint(rb - ra - (aside_ab - np.round(aside_ab)))
        cert = np.zeros(len(fa), dtype=np.bool_)
        if w_certs:
            t_fa = _turn_angle(fa, axis_fn, resolved_sense)
            for q in np.flatnonzero(on & (apart >= 1) & (apart <= CERT_MOST_STEPS)):
                way = fb[q] - fa[q]
                length = float(np.linalg.norm(way))
                samples = fa[q] + np.linspace(0.0, 1.0, int(length / 6.0) + 2)[:, None] * way
                hits_list = tree.query_ball_point(samples, CERT_ALONG_VOX)
                vv = np.unique(np.concatenate(hits_list).astype(np.int64))
                if not len(vv):
                    continue
                share = np.clip((P_m[vv] - fa[q]) @ way / max(length**2, 1e-9), 0.0, 1.0)
                away_l = np.linalg.norm(P_m[vv] - fa[q] - share[:, None] * way, axis=1)
                as_l = t_fa[q] - t_pm[vv]
                step = np.rint(R_m[vv] + as_l - np.round(as_l) - ra[q]).astype(np.int64)
                order = np.lexsort((away_l, step))
                vv, step = vv[order], step[order]
                uniq = np.append(True, np.diff(step) > 0)
                vv, step = vv[uniq], step[uniq]
                km = (step >= 0) & (step < int(apart[q]))
                if int(km.sum()) == int(apart[q]):
                    ok_c = True
                    for wn_i, pl_i in zip(WN_m[vv[km]], PL_m[vv[km]]):
                        arr_c = w_certs.get(int(wn_i))
                        if arr_c is None:
                            ok_c = False
                            break
                        raw_v = float(arr_c.reshape(-1)[int(pl_i)])
                        if not np.isfinite(raw_v):
                            ok_c = False
                            break
                        val = int(round(raw_v * 100.0)) if w_cert_is_unit.get(int(wn_i), False) else int(raw_v)
                        if not (CERT_THRESHOLD <= val <= 100):
                            ok_c = False
                            break
                    cert[q] = ok_c
        all_on.append(on)
        all_apart.append(apart)
        all_cert.append(cert)

    on_all = np.concatenate(all_on)
    apart_all = np.concatenate(all_apart)
    cert_all = np.concatenate(all_cert)
    judged = on_all & (apart_all >= 1)
    right = judged & (apart_all == 1)
    kept = judged & cert_all
    wrong_j = judged & (apart_all != 1)
    not_kept = judged & (~cert_all)
    fp_cert = float((wrong_j & kept).sum() / wrong_j.sum()) if wrong_j.any() else 0.0
    cert_src = "certificate.tif" if has_cert_tif else ("confidence.tif_fallback" if has_conf_tif else "none")
    return {
        "status": "ok",
        "scroll": scroll,
        "tool": tool,
        "sense": int(resolved_sense),
        "umbilicus_scale": float(scale),
        "certificate_source": cert_src,
        "mean_dr_vox": round(float(np.mean(r_b - r_a)), 2),
        "frac_outward": round(float(np.mean(r_b > r_a)), 4),
        "total_pairs": int(len(on_all)),
        "on_both_pairs": int(on_all.sum()),
        "on_both_pct": round(100.0 * float(on_all.mean()), 2),
        "judged_pairs": int(judged.sum()),
        "right_pct": round(100.0 * float(right.sum() / judged.sum()), 2) if judged.any() else None,
        "certified_share_pct": round(100.0 * float(kept.sum() / judged.sum()), 2) if judged.any() else None,
        "right_when_certified_pct": round(100.0 * float((right & kept).sum() / kept.sum()), 2) if kept.any() else None,
        "right_when_not_certified_pct": round(100.0 * float((right & not_kept).sum() / not_kept.sum()), 2) if not_kept.any() else None,
        "fp_cert_rate_pct": round(100.0 * fp_cert, 2),
        "ci_right": bootstrap_group_ci(right[judged], FG[judged]) if judged.any() else None,
    }


# ---------------------------------------------------------------------------
# Suite 5: PHerc1447 non-reserved z=13000..14500 hand ink labels & Argus V3
# ---------------------------------------------------------------------------


def eval_pherc1447_argus_v3() -> dict[str, Any]:
    """Verify PHerc1447 w058/w060 non-reserved z-bounds, Argus V3 SHA256, and baseline AP/AUC."""
    # Mandatory fail-closed reserved-region guard BEFORE touching any PHerc1447 pixels
    guard = assert_crop_allowed("PHerc1447", "20250521151220", 13000, 14500, purpose="eval_public")
    if guard.get("overlaps_reserved") or not guard.get("allowed"):
        raise RuntimeError(f"Reserved region guard rejected PHerc1447 eval: {guard}")

    p_dir = CACHE_ROOT / "pherc1447_ink"
    a_dir = CACHE_ROOT / "argus_v3"
    out: dict[str, Any] = {"status": "ok", "reserved_guard": guard}

    # Check Argus V3 weights file integrity
    pth = a_dir / "argus-v3.pth"
    if pth.exists():
        h = hashlib.sha256()
        with pth.open("rb") as f:
            for chunk in iter(lambda: f.read(1 << 20), b""):
                h.update(chunk)
        digest = h.hexdigest()
        out["argus_v3_weights"] = {
            "path": str(pth),
            "bytes": int(pth.stat().st_size),
            "sha256": digest,
            "sha256_ok": digest == ARGUS_V3_SHA256,
        }
    else:
        out["argus_v3_weights"] = {"status": "missing"}

    # Evaluate published held-out predictions on non-reserved z=13000..14500 band of w058/w060
    from PIL import Image

    windings: dict[str, Any] = {}
    for w in ("w058", "w060"):
        wdir = p_dir / w
        meta_p = wdir / "tifxyz/meta.json"
        lbl_p = wdir / "labels/inklabels.png"
        msk_p = wdir / "labels/mask.png"
        if not (meta_p.exists() and lbl_p.exists() and msk_p.exists()):
            windings[w] = {"status": "missing"}
            continue
        meta = json.loads(meta_p.read_text())
        bbox = meta.get("bbox", [[0, 0, 0], [0, 0, 0]])
        bbox_z_max = int(math.ceil(bbox[1][2])) if len(bbox) == 2 and len(bbox[1]) >= 3 else -1
        if bbox_z_max >= guard["reserved_range"][0]:
            raise RuntimeError(f"PHerc1447 {w} bbox_z_max={bbox_z_max} enters reserved region!")

        # Restrict strictly to z in [13000, 14500) using tifxyz z.tif
        z_grid = tifffile.imread(wdir / "tifxyz/z.tif").astype(np.float32)
        in_band_grid = (z_grid >= 13000.0) & (z_grid < 14500.0)
        lbl = np.asarray(Image.open(lbl_p).convert("L"), dtype=np.uint8)
        msk = np.asarray(Image.open(msk_p).convert("L"), dtype=np.uint8)
        # Upsample grid band mask by scale factor (4x) to match render resolution
        sy = max(1, round(lbl.shape[0] / z_grid.shape[0]))
        sx = max(1, round(lbl.shape[1] / z_grid.shape[1]))
        band_px = np.repeat(np.repeat(in_band_grid, sy, axis=0), sx, axis=1)[: lbl.shape[0], : lbl.shape[1]]
        valid = (msk > 0) & band_px
        y_true = lbl[valid] > 127

        w_res: dict[str, Any] = {
            "bbox_z_max": bbox_z_max,
            "reserved_start": int(guard["reserved_range"][0]),
            "valid_px_z13000_14500": int(valid.sum()),
            "pos_rate_pct": round(100.0 * float(y_true.mean()), 2) if len(y_true) else 0.0,
            "predictions": {},
        }
        for pred_name in ("v8in.png", f"loo_{w}.png"):
            pp = wdir / "predictions" / pred_name
            if not pp.exists():
                continue
            pred = np.asarray(Image.open(pp).convert("L"), dtype=np.float32) / 255.0
            scores = pred[valid]
            if len(y_true) > 100 and y_true.any() and (~y_true).any():
                w_res["predictions"][pred_name] = {
                    "ap": round(_average_precision(y_true, scores), 5),
                    "roc_auc": round(_roc_auc(y_true, scores), 5),
                    **_binary_metrics_at_thresh(y_true, scores, 0.5),
                }
        windings[w] = w_res
    out["windings_z13000_14500"] = windings
    return out


# ---------------------------------------------------------------------------
# Suite 6: External plug-in refiner before/after A/B
# ---------------------------------------------------------------------------


def eval_external_refiner_ab(external_mesh_dirs: list[Path]) -> dict[str, Any]:
    """Run recto_snap.external_refiner.refine_external_tifxyz before/after deltas when available."""
    try:
        from recto_snap.external_refiner import refine_external_tifxyz  # type: ignore[import-not-found]
    except ImportError as exc:
        return {
            "status": "pending_module",
            "reason": f"recto_snap.external_refiner not yet installed ({exc}); ready to run once whole-scroll-v6 lands.",
            "targets": [str(p) for p in external_mesh_dirs],
        }
    results = []
    for p in external_mesh_dirs:
        if not p.exists():
            results.append({"path": str(p), "status": "missing"})
            continue
        mesh = read_tifxyz(p)
        out = refine_external_tifxyz(mesh)
        results.append({"path": str(p), "status": "ok", "summary": out.get("metrics") if isinstance(out, dict) else str(type(out))})
    return {"status": "ok", "results": results}


# ---------------------------------------------------------------------------
# Main entrypoint & CLI
# ---------------------------------------------------------------------------


def build_dry_run_plan() -> dict[str, Any]:
    """Inspect cached artifacts and emit complete dry-run benchmark manifest."""
    inv_p = CACHE_ROOT / "inventory.json"
    inv = json.loads(inv_p.read_text()) if inv_p.exists() else {"status": "inventory_missing"}
    guard_p1447 = assert_crop_allowed("PHerc1447", "20250521151220", 13000, 14500, purpose="eval_public")
    return {
        "mode": "dry_run",
        "cache_root": str(CACHE_ROOT),
        "cache_exists": CACHE_ROOT.exists(),
        "cached_gb": inv.get("total_cache_gb"),
        "suites": list(ALL_SUITES),
        "protocol_params": {
            "spirafolia_near_vox": SF_NEAR_VOX,
            "sheetwalk_near_vox": SW_NEAR_VOX,
            "sheetwalk_thick_vox": SW_THICK_VOX,
            "sheetwalk_beside_vox": SW_BESIDE_VOX,
            "chance_shift_range_vox": [CHANCE_SHIFT_MIN_VOX, CHANCE_SHIFT_MAX_VOX],
            "bootstrap_resamples": BOOTSTRAP_RESAMPLES,
            "cert_threshold": CERT_THRESHOLD,
        },
        "reserved_compliance": {
            "pherc1447_z13000_14500_guard": guard_p1447,
            "atlas15k_filter": "3DINK_PRIZE_ALLOWED == True",
            "eligible_scroll_ink_on_reserved": False,
        },
        "baselines_loaded": load_verified_baselines(),
        "output_path": str(RESULTS_PATH),
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dry-run", action="store_true", help="Print full H2H plan & baseline summary without running eval.")
    ap.add_argument(
        "--suites",
        default="baselines,pherc1447_argus_v3,atlas_kollema",
        help=f"Comma-separated suites or 'all'. Choices: {', '.join(ALL_SUITES)}",
    )
    ap.add_argument("--p139-dir", type=Path, default=None, help="PHerc0139 windings dir (scrollfoliate/sheetwalk/spirafolia).")
    ap.add_argument("--p139-tool", default="scrollfoliate", choices=("scrollfoliate", "sheetwalk", "foliation", "turncount"))
    ap.add_argument("--p139-input-scale", type=float, default=1.0, help="Pre-transform scale on PHerc0139 surface coords (4.0 for sheetwalk L2).")
    ap.add_argument("--p139-matrix-json", type=Path, default=None, help="Optional JSON file containing 3x4 zyx affine matrix.")
    ap.add_argument("--p139-max-pts", type=int, default=1_000_000, help="Max non-contradicting PHerc0139 trace points.")
    ap.add_argument("--p4-dir", type=Path, default=None, help="PHercParis4 windings dir.")
    ap.add_argument("--p4-tool", default="scrollfoliate", choices=("scrollfoliate", "sheetwalk", "foliation", "turncount"))
    ap.add_argument("--p4-z", nargs=2, type=int, default=None, metavar=("Z0", "Z1"))
    ap.add_argument("--cert-scroll", type=str, default=None, help="Scroll name for fibers_certify (e.g. PHerc0332, PHerc1451).")
    ap.add_argument("--cert-dir", type=Path, default=None, help="Windings dir for fibers_certify.")
    ap.add_argument("--cert-umb", type=Path, default=None, help="Umbilicus JSON path for fibers_certify.")
    ap.add_argument("--cert-tool", default="sheetwalk", choices=("scrollfoliate", "sheetwalk", "foliation", "turncount"))
    ap.add_argument("--cert-scale", type=float, default=FIBRE_FINER, help="Umbilicus coordinate scale for fibers_certify.")
    ap.add_argument("--cert-sense", type=int, default=None, choices=(-1, 1), help="Override outward winding sense.")
    ap.add_argument("--ext-mesh", action="append", type=Path, default=[], help="External .tifxyz dir for refiner A/B.")
    ap.add_argument("--out", type=Path, default=RESULTS_PATH, help="Output JSON path.")
    args = ap.parse_args()

    if args.dry_run:
        print(json.dumps(build_dry_run_plan(), indent=2))
        return 0

    selected = list(ALL_SUITES) if args.suites.strip() == "all" else [s.strip() for s in args.suites.split(",") if s.strip()]
    t0 = time.time()
    report: dict[str, Any] = {
        "schema": "scrollfoliate_v6_community_h2h",
        "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "cache_root": str(CACHE_ROOT),
        "suites_requested": selected,
    }
    if "baselines" in selected:
        report["baselines"] = load_verified_baselines()
    if "pherc0139_winding" in selected:
        if args.p139_dir is None:
            report["pherc0139_winding"] = {"status": "skipped", "reason": "Pass --p139-dir to score."}
        else:
            mat = np.asarray(json.loads(args.p139_matrix_json.read_text()), dtype=np.float64) if args.p139_matrix_json else None
            report["pherc0139_winding"] = eval_pherc0139_winding(
                args.p139_dir,
                tool=args.p139_tool,
                max_pts=args.p139_max_pts,
                transform_3x4=mat,
                input_scale=args.p139_input_scale,
            )
    if "phercparis4_unseen" in selected:
        if args.p4_dir is None:
            report["phercparis4_unseen"] = {"status": "skipped", "reason": "Pass --p4-dir to score."}
        else:
            zr = (int(args.p4_z[0]), int(args.p4_z[1])) if args.p4_z else None
            report["phercparis4_unseen"] = eval_phercparis4_unseen(args.p4_dir, tool=args.p4_tool, z_range=zr)
    if "atlas_kollema" in selected:
        report["atlas_kollema"] = eval_atlas_and_kollema()
    if "fibers_certify" in selected:
        if args.cert_scroll and args.cert_dir and args.cert_umb:
            report["fibers_certify"] = eval_fibers_certify(
                args.cert_scroll,
                args.cert_dir,
                args.cert_umb,
                tool=args.cert_tool,
                scale=args.cert_scale,
                sense=args.cert_sense,
            )
        else:
            report["fibers_certify"] = {
                "status": "skipped",
                "reason": "Pass --cert-scroll, --cert-dir, and --cert-umb (or call eval_fibers_certify()).",
            }
    if "pherc1447_argus_v3" in selected:
        report["pherc1447_argus_v3"] = eval_pherc1447_argus_v3()
    if "external_refiner_ab" in selected:
        report["external_refiner_ab"] = eval_external_refiner_ab(args.ext_mesh)

    report["elapsed_s"] = round(time.time() - t0, 2)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2))
    print(f"[done] Wrote H2H summary ({report['elapsed_s']:.2f}s) -> {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
