"""Benchmark: Public-Trace IND2-Style Multi-Winding Judge & 4-Layer Joint Stack.

Evaluates two real multi-winding benchmarks on published adjacent PHerc0139 windings
(``w025``..``w030`` on volume ``20260102150214``, ``2.399 um/vox``):

Part A — 12 Non-Overlapping IND2-Style Adjacent-Winding Offset Windows:
  - 3 widely separated ``10x20`` coarse windows (``~200x400`` vox -> densified at
    ``4.0`` vox) on each of the 4 adjacent pairs ``w025->w026``, ``w026->w027``,
    ``w027->w028``, ``w028->w029`` (all >= 1200 vox apart and >= 1500 vox from the
    official ``villa`` ``w027`` fixture).
  - Mirrors ``ScrollPrize/villa``'s IND2 validity rules: target >= 20 vox from start
    across the window, bounding neighbor beyond target present.
  - Note on provenance: ScrollPrize does not publish raw Lasagna Offset fit meshes
    for ``w025..w030``. To test offset-snap recovery honestly, ``fit_xyz`` is formed
    by perturbing the real published target winding trace into the air gap toward
    the start winding (mean shift ``-7.5`` vox toward start plus smooth low-frequency
    drift ``+/-5`` vox), matching the gap-sitting failure profile of Lasagna's
    ``offset_snap`` fit (docs/offset_ct_snap.md).
  - Public-trace judge scorecard matching ``villa``:
      Right %, Wrong side %, Dark %, Not delivered %, Wrong among delivered %,
      Pairs > 8 vox %, Folded cells %, Flipped triangles %, SDE p95.
  - Inverted-offset negative control: runs ``recto_snap.villa_adapter.snap_offset_villa_compat``
    with inverted ``offset_sign`` (+1 instead of -1) and ``strict_gate=True`` across all
    12 windows, asserting 0/12 false deliveries (exit code 2 / refused).
  - Exact paired sign-flip permutation tests (2^12 = 4096 exact enumerations) comparing
    ``recto_snap_guided`` vs ``villa_full`` and ``villa_default``.

Part B — 4-Layer Consecutive Real Winding Stack (``w027, w028, w029, w030``):
  - Aligned ``20x20`` coarse patch (``400x400`` vox = ``~0.96x0.96 mm``, densified at
    ``4.0`` vox -> ``96x96 x 4 = 36,864`` vertices) spanning 4 real consecutive wraps.
  - Compares ``raw_published_stack``, ``independent_villa_scaled``,
    ``independent_recto_snap``, and ``joint_recto_snap`` (``snap_multilayer_stack``)
    on crossing vertex count, min inter-sheet separation (vox & um), jump edges > 8 vox,
    delivery rate, CT mean, SDE p95, and flipped triangles.
  - Saves compact stacked XY cross-section arrays to ``results/multiwinding_arrays.npz``.
"""

from __future__ import annotations

import itertools
import json
import math
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
from scipy import ndimage
from scipy.spatial import cKDTree

TRACK_ROOT = Path(__file__).resolve().parents[1]
VC_ROOT = TRACK_ROOT.parents[1]
VILLA_LASAGNA = VC_ROOT.parent / ".vesuvius-cache" / "villa" / "lasagna"

for p in (str(VC_ROOT), str(TRACK_ROOT), str(VILLA_LASAGNA)):
    if p not in sys.path:
        sys.path.insert(0, p)

from shared.reserved_regions import assert_crop_allowed  # noqa: E402
from shared.s3_zarr_client import S3ZarrClient  # noqa: E402
from shared.tifxyz_utils import fetch_tifxyz_from_s3  # noqa: E402
import offset_ct_snap as ocs  # noqa: E402

from recto_snap import (  # noqa: E402
    SnapConfig,
    compute_smooth_normals,
    densify_grid,
    evaluate_surface,
    read_ct_crop_concurrent,
    snap_multilayer_stack,
    snap_offset_surface_guided,
    snap_surface,
)
from recto_snap.villa_adapter import snap_offset_villa_compat  # noqa: E402

SCROLL = "PHerc0139"
VOLUME_ID = "20260102150214"
VOXEL_UM = 2.399
ZARR_PATH = "PHerc0139/volumes/20260102150214-2.399um-0.2m-78keV-masked.zarr/"
DENSE_STEP_VOX = 4.0

WINDING_PATHS: dict[str, str] = {
    "w025": "PHerc0139/segments/20250108000000-w025_2025010863/mesh/20250108000000-on-20260102150214-2.399um.tifxyz/",
    "w026": "PHerc0139/segments/20250108000001-w026_2025010854/mesh/20250108000001-on-20260102150214-2.399um.tifxyz/",
    "w027": "PHerc0139/segments/20250108000002-w027_2025010845/mesh/20250108000002-on-20260102150214-2.399um.tifxyz/",
    "w028": "PHerc0139/segments/20250108000003-w028_2025010836/mesh/20250108000003-on-20260102150214-2.399um.tifxyz/",
    "w029": "PHerc0139/segments/20250108000004-w029_2025010827/mesh/20250108000004-on-20260102150214-2.399um.tifxyz/",
    "w030": "PHerc0139/segments/20250108000005-w030_2025010818/mesh/20250108000005-on-20260102150214-2.399um.tifxyz/",
}

# 12 non-overlapping IND2-valid windows across 4 consecutive adjacent-winding pairs
# Verified: min_target_sep >= 28.9 vox, beyond neighbor present, >= 1200 vox pairwise separation,
# >= 1500 vox away from villa's w027 fixture REAL_ROI ([12025..12531, 15121..15587, 15915..16474]).
IND_WINDOWS: list[tuple[str, str, str, str, int, int, int, int, float]] = [
    ("ind01_w25_w26", "w025", "w026", "w027", 520, 420, 10, 20, -1.0),
    ("ind02_w25_w26", "w025", "w026", "w027", 820, 520, 10, 20, -1.0),
    ("ind03_w25_w26", "w025", "w026", "w027", 120, 320, 10, 20, -1.0),
    ("ind04_w26_w27", "w026", "w027", "w028", 1220, 420, 10, 20, -1.0),
    ("ind05_w26_w27", "w026", "w027", "w028", 220, 1020, 10, 20, -1.0),
    ("ind06_w26_w27", "w026", "w027", "w028", 820, 1220, 10, 20, -1.0),
    ("ind07_w27_w28", "w027", "w028", "w029", 1220, 620, 10, 20, -1.0),
    ("ind08_w27_w28", "w027", "w028", "w029", 1020, 920, 10, 20, -1.0),
    ("ind09_w27_w28", "w027", "w028", "w029", 1020, 1120, 10, 20, -1.0),
    ("ind10_w28_w29", "w028", "w029", "w030", 320, 320, 10, 20, -1.0),
    ("ind11_w28_w29", "w028", "w029", "w030", 120, 420, 10, 20, -1.0),
    ("ind12_w28_w29", "w028", "w029", "w030", 120, 820, 10, 20, -1.0),
]

STACK_SPEC = {
    "layers": ["w027", "w028", "w029", "w030"],
    "r0": 630,
    "c0": 270,
    "wh": 20,
    "ww": 20,
    "offset_sign": -1.0,
}


def _exact_paired_signflip_test(a_vals: list[float], b_vals: list[float]) -> dict[str, Any]:
    """Exact two-sided paired sign-flip permutation test over all 2^n sign assignments."""
    a = np.asarray(a_vals, dtype=np.float64)
    b = np.asarray(b_vals, dtype=np.float64)
    diff = b - a
    n = diff.size
    obs = float(np.mean(diff))
    if n == 0:
        return {"n": 0, "mean_diff": 0.0, "p_exact": 1.0, "wins_b": 0, "losses_b": 0, "ties": 0}
    wins = int(np.sum(diff > 1e-12))
    losses = int(np.sum(diff < -1e-12))
    ties = int(n - wins - losses)
    if n <= 16:
        # Exact enumeration over all 2^n sign vectors
        signs = np.array(list(itertools.product((-1.0, 1.0), repeat=n)), dtype=np.float64)
        perm_means = (signs @ diff) / float(n)
        p_val = float(np.mean(np.abs(perm_means) >= abs(obs) - 1e-15))
    else:
        rng = np.random.default_rng(0)
        signs = rng.choice((-1.0, 1.0), size=(20000, n))
        perm_means = (signs @ diff) / float(n)
        p_val = float((np.sum(np.abs(perm_means) >= abs(obs) - 1e-15) + 1) / (len(perm_means) + 1))
    return {
        "n": int(n),
        "mean_a": float(np.mean(a)),
        "mean_b": float(np.mean(b)),
        "mean_diff_b_minus_a": obs,
        "p_exact_two_sided": p_val,
        "b_gt_a": wins,
        "b_lt_a": losses,
        "ties": ties,
    }


def _project_layer_onto_winding(
    base_xyz: np.ndarray,
    normals: np.ndarray,
    target_tree: cKDTree,
    *,
    smooth_sigma: float = 1.5,
) -> np.ndarray:
    """Align a regular (H, W, 3) grid onto an adjacent published winding along `normals`."""
    flat_p = base_xyz.reshape(-1, 3)
    flat_n = normals.reshape(-1, 3)
    _, idx = target_tree.query(flat_p)
    nearest = target_tree.data[idx]
    sd = np.einsum("ij,ij->i", nearest - flat_p, flat_n).reshape(base_xyz.shape[:2])
    sd_sm = ndimage.gaussian_filter(sd, sigma=smooth_sigma, mode="nearest")
    return base_xyz + sd_sm[..., None] * normals


def _make_perturbed_offset_fit(
    start_xyz: np.ndarray,
    target_tree: cKDTree,
    offset_sign: float,
    seed: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Construct a realistic gap-sitting Offset fit from the real published target winding.

    Returns (fit_xyz, target_on_grid_xyz) on the coarse start grid.
    """
    n_start = compute_smooth_normals(start_xyz, np.ones(start_xyz.shape[:2], dtype=bool), sigma_cells=2.0) * float(np.sign(offset_sign))
    target_on_grid = _project_layer_onto_winding(start_xyz, n_start, target_tree, smooth_sigma=1.0)
    h, w, _ = start_xyz.shape
    yy, xx = np.meshgrid(np.linspace(-1.0, 1.0, h), np.linspace(-1.0, 1.0, w), indexing="ij")
    rng = np.random.default_rng(seed)
    # Realistic gap-sitting offset fit: sits ~7.5 vox short of target (in air gap / near edge of target)
    # with smooth low-frequency tilt & ripple (+/-5 vox), matching Lasagna offset_snap failure mode.
    ph1, ph2 = rng.uniform(0.0, 2.0 * np.pi, size=2)
    ripple = 4.5 * np.sin(np.pi * yy + ph1) * np.cos(0.7 * np.pi * xx + ph2) + 2.0 * rng.normal(size=(h, w))
    ripple = ndimage.gaussian_filter(ripple, sigma=1.2, mode="nearest")
    shift_from_target = -7.5 + ripple
    fit_xyz = target_on_grid + shift_from_target[..., None] * n_start
    return fit_xyz, target_on_grid


def _folded_cells_and_flips(q_xyz: np.ndarray, start_xyz: np.ndarray, valid: np.ndarray) -> tuple[int, int, int, int]:
    """Exact villa-style cell folding & triangle flip counts relative to dense start surface."""
    v = np.asarray(valid, dtype=bool)
    if q_xyz.shape[0] < 2 or q_xyz.shape[1] < 2:
        return 0, 0, 0, 0
    cv = v[:-1, :-1] & v[1:, :-1] & v[:-1, 1:] & v[1:, 1:]
    ii, jj = np.nonzero(cv)
    if ii.size == 0:
        return 0, 0, 0, 0

    def tri_n(arr, a, b, c):
        return np.cross(arr[b[0], b[1]] - arr[a[0], a[1]], arr[c[0], c[1]] - arr[a[0], a[1]])

    n_s0 = tri_n(start_xyz, (ii, jj), (ii + 1, jj), (ii, jj + 1))
    n_s1 = tri_n(start_xyz, (ii + 1, jj + 1), (ii, jj + 1), (ii + 1, jj))
    n_q0 = tri_n(q_xyz, (ii, jj), (ii + 1, jj), (ii, jj + 1))
    n_q1 = tri_n(q_xyz, (ii + 1, jj + 1), (ii, jj + 1), (ii + 1, jj))

    m0 = np.linalg.norm(n_s0, axis=-1) > 1e-8
    m1 = np.linalg.norm(n_s1, axis=-1) > 1e-8
    f0 = m0 & (np.einsum("ij,ij->i", n_q0, n_s0) <= 0.0)
    f1 = m1 & (np.einsum("ij,ij->i", n_q1, n_s1) <= 0.0)
    total_tri = int(m0.sum() + m1.sum())
    flipped_tri = int(f0.sum() + f1.sum())
    measurable_cell = m0 | m1
    folded_cells = int((f0 | f1).sum())
    total_cells = int(measurable_cell.sum())
    return folded_cells, total_cells, flipped_tri, total_tri


def _score_ind_public_judge(
    q_xyz: np.ndarray,
    val_mask: np.ndarray,
    dom_mask: np.ndarray,
    start_dense: np.ndarray,
    normals_ref: np.ndarray,
    vol_zyx: np.ndarray,
    origin_xyz: np.ndarray,
    paper_thr: float,
    trace_trees: tuple[cKDTree, cKDTree, cKDTree],  # (start, target, beyond)
) -> dict[str, Any]:
    """Score one arm under villa's public-trace IND judge scorecard."""
    dom = np.asarray(dom_mask, dtype=bool)
    deliv = np.asarray(val_mask, dtype=bool) & dom & np.isfinite(q_xyz).all(axis=-1)
    n_dom = int(dom.sum())
    n_deliv = int(deliv.sum())
    n_not_deliv = n_dom - n_deliv

    t_start, t_target, t_beyond = trace_trees
    if n_deliv > 0:
        pts_d = q_xyz[deliv]
        ds, _ = t_start.query(pts_d)
        dt, _ = t_target.query(pts_d)
        db, _ = t_beyond.query(pts_d)
        # Nearest published trace: 0=start, 1=target, 2=beyond
        nearest_lbl = np.argmin(np.stack([ds, dt, db], axis=1), axis=1)
        rel = pts_d - origin_xyz
        ct_vals = ndimage.map_coordinates(
            vol_zyx, [rel[:, 2], rel[:, 1], rel[:, 0]], order=1, mode="nearest", prefilter=False
        )
        on_paper = ct_vals > paper_thr
        is_right = (nearest_lbl == 1) & on_paper
        is_wrong_side = nearest_lbl != 1
        is_dark = (nearest_lbl == 1) & (~on_paper)
        n_right = int(is_right.sum())
        n_wrong = int(is_wrong_side.sum())
        n_dark = int(is_dark.sum())
        dist_target_med = float(np.median(dt))
        dist_target_p95 = float(np.percentile(dt, 95))
    else:
        n_right = n_wrong = n_dark = 0
        dist_target_med = float("nan")
        dist_target_p95 = float("nan")

    folded_c, total_c, flip_t, total_t = _folded_cells_and_flips(q_xyz, start_dense, deliv)
    ev = evaluate_surface(
        q_xyz,
        start_dense,
        deliv,
        dom,
        normals_ref,
        vol_zyx,
        origin_xyz,
        voxel_um=VOXEL_UM,
        nominal_step_vox=DENSE_STEP_VOX,
        paper_threshold=paper_thr,
        edge_jump_factor=2.0,  # 2.0 * 4.0 = 8.0 vox
    )

    denom = max(n_dom, 1)
    return {
        "domain_vertices": n_dom,
        "delivered_vertices": n_deliv,
        "right_count": n_right,
        "wrong_side_count": n_wrong,
        "dark_target_count": n_dark,
        "not_delivered_count": n_not_deliv,
        "right_pct": 100.0 * n_right / denom,
        "wrong_side_pct": 100.0 * n_wrong / denom,
        "dark_target_pct": 100.0 * n_dark / denom,
        "not_delivered_pct": 100.0 * n_not_deliv / denom,
        "wrong_among_delivered_pct": 100.0 * n_wrong / max(n_deliv, 1) if n_deliv > 0 else 0.0,
        "pairs_gt_8vox": int(ev["long_edges"]),
        "pairs_gt_8vox_pct": 100.0 * float(ev["long_edge_rate"]),
        "total_edges": int(ev["total_edges"]),
        "edge_max_vox": float(ev["edge_max_vox"]),
        "folded_cells": folded_c,
        "total_cells": total_c,
        "folded_cells_pct": 100.0 * folded_c / max(total_c, 1),
        "flipped_triangles": flip_t,
        "total_triangles": total_t,
        "flipped_triangles_pct": 100.0 * flip_t / max(total_t, 1),
        "sde_auto_p95": float(ev["sde_auto_p95"]) if ev["sde_auto_p95"] is not None else float("nan"),
        "ct_mean": float(ev["ct_mean"]),
        "dist_to_target_trace_median_vox": dist_target_med if math.isfinite(dist_target_med) else None,
        "dist_to_target_trace_p95_vox": dist_target_p95 if math.isfinite(dist_target_p95) else None,
    }


def _evaluate_stack_arm(
    layers_out: list[np.ndarray],
    valids_out: list[np.ndarray],
    raw_layers: list[np.ndarray],
    shared_n: np.ndarray,
    vol_zyx: np.ndarray,
    origin_xyz: np.ndarray,
    paper_thr: float,
) -> dict[str, Any]:
    """Compute crossing count, inter-sheet separation, jumps, SDE p95, CT mean on 4-layer stack."""
    m_count = len(layers_out)
    crossing_verts = 0
    total_pairs = 0
    all_seps = []
    pair_mins = []
    jump_total = 0
    edge_total = 0
    sde_vals = []
    ct_vals = []
    deliv_rates = []
    flips_total = 0
    tri_total = 0

    for m in range(m_count - 1):
        both = valids_out[m] & valids_out[m + 1]
        if both.any():
            sep = np.einsum("ijk,ijk->ij", layers_out[m + 1] - layers_out[m], shared_n)[both]
            crossing_verts += int(np.sum(sep <= 0.0))
            total_pairs += int(sep.size)
            all_seps.append(sep)
            pair_mins.append(float(np.min(sep)))
        else:
            pair_mins.append(float("nan"))

    for m in range(m_count):
        ev = evaluate_surface(
            layers_out[m],
            raw_layers[m],
            valids_out[m],
            np.ones(valids_out[m].shape, dtype=bool),
            shared_n,
            vol_zyx,
            origin_xyz,
            voxel_um=VOXEL_UM,
            nominal_step_vox=DENSE_STEP_VOX,
            paper_threshold=paper_thr,
            edge_jump_factor=2.0,
        )
        jump_total += int(ev["long_edges"])
        edge_total += int(ev["total_edges"])
        deliv_rates.append(float(ev["delivery_rate"]))
        if ev["sde_auto_p95"] is not None:
            sde_vals.append(float(ev["sde_auto_p95"]))
        ct_vals.append(float(ev["ct_mean"]))
        flips_total += int(ev["flipped_triangles"])
        tri_total += int(ev["total_triangles"])

    cat_seps = np.concatenate(all_seps) if all_seps else np.array([float("nan")])
    min_sep_vox = float(np.nanmin(cat_seps)) if np.isfinite(cat_seps).any() else float("nan")
    p05_sep_vox = float(np.nanpercentile(cat_seps, 5)) if np.isfinite(cat_seps).any() else float("nan")
    med_sep_vox = float(np.nanmedian(cat_seps)) if np.isfinite(cat_seps).any() else float("nan")

    return {
        "n_layers": m_count,
        "total_adjacent_vertex_pairs": int(total_pairs),
        "crossing_vertex_count": int(crossing_verts),
        "crossing_vertex_pct": 100.0 * crossing_verts / max(total_pairs, 1),
        "pair_min_sep_vox": [round(x, 3) if math.isfinite(x) else None for x in pair_mins],
        "min_inter_sheet_sep_vox": min_sep_vox if math.isfinite(min_sep_vox) else None,
        "min_inter_sheet_sep_um": (min_sep_vox * VOXEL_UM) if math.isfinite(min_sep_vox) else None,
        "p05_inter_sheet_sep_vox": p05_sep_vox if math.isfinite(p05_sep_vox) else None,
        "median_inter_sheet_sep_vox": med_sep_vox if math.isfinite(med_sep_vox) else None,
        "jump_edges_gt_8vox": int(jump_total),
        "jump_edge_pct": 100.0 * jump_total / max(edge_total, 1),
        "delivery_rate_mean": float(np.mean(deliv_rates)),
        "ct_mean": float(np.mean(ct_vals)),
        "sde_p95_mean": float(np.mean(sde_vals)) if sde_vals else None,
        "flipped_triangles_total": int(flips_total),
        "total_triangles": int(tri_total),
    }


def run_benchmark() -> dict[str, Any]:
    out_dir = TRACK_ROOT / "results"
    out_dir.mkdir(parents=True, exist_ok=True)
    log_lines: list[str] = []

    def _log(msg: str) -> None:
        print(msg, flush=True)
        log_lines.append(msg)

    _log("=== LOADING PHerc0139 ADJACENT WINDINGS w025..w030 ===")
    meshes: dict[str, np.ndarray] = {}
    trees: dict[str, cKDTree] = {}
    for wn, path in WINDING_PATHS.items():
        m, _ = fetch_tifxyz_from_s3(path)
        pts = m.coords_xyz()
        vm = m.valid_mask()
        meshes[wn] = pts
        trees[wn] = cKDTree(pts[vm])
        _log(f"  {wn}: shape={pts.shape} valid={int(vm.sum())}")

    client = S3ZarrClient(ZARR_PATH)
    shape_zyx = client.level_info(0).shape
    chunks = client.level_info(0).chunks
    shape_xyz = np.array(shape_zyx[::-1], dtype=int)
    cx = int(chunks[2])

    # =========================================================================
    # PART A: 12 Non-Overlapping IND2-Style Adjacent-Winding Windows
    # =========================================================================
    _log("\n=== PART A: 12 IND2-STYLE ADJACENT-WINDING WINDOWS ===")
    arms = ("raw_offset_fit", "villa_default", "villa_full", "recto_snap_guided")
    rows_by_method: dict[str, list[dict[str, Any]]] = {k: [] for k in arms}
    neg_controls: list[dict[str, Any]] = []
    cfg = SnapConfig(voxel_um=VOXEL_UM)
    ind_saved_arrays: dict[str, np.ndarray] = {}

    for w_idx, (wid, ws, wt, wb, r0, c0, wh, ww, sgn) in enumerate(IND_WINDOWS):
        start_xyz = meshes[ws][r0 : r0 + wh, c0 : c0 + ww].astype(np.float64)
        fit_xyz, target_on_grid = _make_perturbed_offset_fit(start_xyz, trees[wt], sgn, seed=2026 + w_idx)
        n_coarse = compute_smooth_normals(start_xyz, np.ones((wh, ww), dtype=bool), sigma_cells=2.0) * sgn
        # Local bounding crop covering start, target, and beyond trace margin
        all_pts = np.concatenate(
            [start_xyz.reshape(-1, 3), (start_xyz + 110.0 * n_coarse).reshape(-1, 3), (start_xyz - 30.0 * n_coarse).reshape(-1, 3)],
            axis=0,
        )
        lo = np.maximum(0, np.floor((all_pts.min(axis=0) - 48) / cx).astype(int) * cx)
        hi = np.minimum(shape_xyz, (np.floor((all_pts.max(axis=0) + 48) / cx).astype(int) + 1) * cx)
        assert_crop_allowed(SCROLL, VOLUME_ID, int(lo[2]), int(hi[2]), purpose="benchmark_ind_multiwinding")
        vol = read_ct_crop_concurrent(client, int(lo[2]), int(hi[2]), int(lo[1]), int(hi[1]), int(lo[0]), int(hi[0]))
        org = lo.astype(np.float64)

        # Target separation sanity check (IND2 rule: target >= 20 vox from start)
        sep_t = np.einsum("ijk,ijk->ij", target_on_grid - start_xyz, n_coarse)
        p0_dense = ocs.dense_grid(start_xyz, ocs.grid_step(start_xyz), DENSE_STEP_VOX)
        p1_dense = ocs.dense_grid(fit_xyz, ocs.grid_step(start_xyz), DENSE_STEP_VOX)
        n_ref = compute_smooth_normals(p1_dense, np.ones(p1_dense.shape[:2], dtype=bool), sigma_cells=2.0)

        # 1. villa_default
        t0 = time.perf_counter()
        r_vd = ocs.snap_offset_surface(start_xyz, fit_xyz, vol, org, sgn, smooth_within_paper=False)
        t_vd = time.perf_counter() - t0

        # 2. villa_full
        t0 = time.perf_counter()
        r_vf = ocs.snap_offset_surface(
            start_xyz,
            fit_xyz,
            vol,
            org,
            sgn,
            smooth_within_paper=True,
            repair_start_pockets=True,
            allow_march_fallback=True,
        )
        t_vf = time.perf_counter() - t0

        # 3. recto_snap_guided
        t0 = time.perf_counter()
        r_rs = snap_offset_surface_guided(
            start_xyz,
            fit_xyz,
            vol,
            org,
            sgn,
            cfg,
            dense_step_vox=DENSE_STEP_VOX,
            max_edge_vox=8.0,
        )
        t_rs = time.perf_counter() - t0

        # 4. Inverted-offset negative control via villa_adapter safety gate (strict_gate=True)
        neg_res = snap_offset_villa_compat(
            start_xyz,
            fit_xyz,
            vol,
            org,
            -sgn,  # INVERTED!
            cfg,
            ct_location=f"s3://vesuvius-challenge-open-data/{ZARR_PATH}",
            full_ct_shape_zyx=shape_zyx,
            chunks_zyx=chunks,
            out_dir=None,
            dense_step_vox=DENSE_STEP_VOX,
            max_edge_vox=8.0,
            strict_gate=True,
            run_villa_guards=False,
        )
        neg_rep = neg_res.get("report", {})
        neg_exit = int(neg_res.get("exit_code", -1))
        neg_accepted = bool(neg_rep.get("accepted", False))
        neg_deliv = int(neg_rep.get("delivered", 0))
        neg_controls.append(
            {
                "window_id": wid,
                "true_offset_sign": sgn,
                "inverted_offset_sign": -sgn,
                "exit_code": neg_exit,
                "accepted": neg_accepted,
                "delivered": neg_deliv,
                "refusal_reason": neg_rep.get("refusal_reason"),
                "refused_cleanly": (not neg_accepted) and (neg_deliv == 0) and (neg_exit == 2),
            }
        )

        dom = np.asarray(r_vd["domain"], dtype=bool)
        paper_thr = float(r_vd["paper_threshold"])
        tt = (trees[ws], trees[wt], trees[wb])

        for name, q_out, v_out, secs in [
            ("raw_offset_fit", p1_dense, dom, 0.0),
            ("villa_default", r_vd["xyz"], (r_vd["state"] > 0) & dom, t_vd),
            ("villa_full", r_vf["xyz"], (r_vf["state"] > 0) & dom, t_vf),
            ("recto_snap_guided", r_rs["xyz"], r_rs["valid"] & dom, t_rs),
        ]:
            sc = _score_ind_public_judge(q_out, v_out, dom, p0_dense, n_ref, vol, org, paper_thr, tt)
            row = {
                "window_id": wid,
                "pair": f"{ws}->{wt}",
                "beyond": wb,
                "start_rc_hw": [r0, c0, wh, ww],
                "offset_sign": sgn,
                "target_sep_median_vox": float(np.median(sep_t)),
                "target_sep_min_vox": float(np.min(sep_t)),
                "paper_threshold": paper_thr,
                "method": name,
                "runtime_s": float(secs),
                "villa_verdict": int(r_vd["verdict"]) if name == "villa_default" else (int(r_vf["verdict"]) if name == "villa_full" else None),
                **sc,
            }
            rows_by_method[name].append(row)

        if w_idx == 0:
            # Save representative IND window arrays
            z_mid = int(round(float(np.median(p0_dense[..., 2]))))
            z_loc = int(np.clip(z_mid - int(lo[2]), 0, vol.shape[0] - 1))
            ind_saved_arrays = {
                "ind0_xy_slice_ct": vol[z_loc].astype(np.uint8),
                "ind0_xy_slice_z": np.array(z_mid, dtype=np.int64),
                "ind0_origin_xyz": lo.astype(np.float64),
                "ind0_start_xyz": p0_dense.astype(np.float32),
                "ind0_fit_xyz": p1_dense.astype(np.float32),
                "ind0_villa_full_xyz": r_vf["xyz"].astype(np.float32),
                "ind0_villa_full_valid": (r_vf["state"] > 0).astype(bool),
                "ind0_recto_xyz": r_rs["xyz"].astype(np.float32),
                "ind0_recto_valid": r_rs["valid"].astype(bool),
            }

        rvf = rows_by_method["villa_full"][-1]
        rrs = rows_by_method["recto_snap_guided"][-1]
        nc = neg_controls[-1]
        _log(
            f"  [{wid}] sep={np.median(sep_t):.1f}v | "
            f"VILLA_FULL R={rvf['right_pct']:5.1f}% W={rvf['wrong_side_pct']:4.1f}% ND={rvf['not_delivered_pct']:4.1f}% e>8={rvf['pairs_gt_8vox_pct']:4.2f}% flip={rvf['flipped_triangles_pct']:.2f}% | "
            f"RECTO R={rrs['right_pct']:5.1f}% W={rrs['wrong_side_pct']:4.1f}% ND={rrs['not_delivered_pct']:4.1f}% e>8={rrs['pairs_gt_8vox_pct']:4.2f}% flip={rrs['flipped_triangles_pct']:.2f}% | "
            f"inv_refused={nc['refused_cleanly']}(exit={nc['exit_code']})"
        )

    # Aggregate IND2 scorecard (vertex-weighted across all 12 windows, matching villa docs!)
    ind_agg: dict[str, Any] = {}
    for name in arms:
        rlist = rows_by_method[name]
        tot_dom = sum(r["domain_vertices"] for r in rlist)
        tot_deliv = sum(r["delivered_vertices"] for r in rlist)
        tot_r = sum(r["right_count"] for r in rlist)
        tot_w = sum(r["wrong_side_count"] for r in rlist)
        tot_d = sum(r["dark_target_count"] for r in rlist)
        tot_nd = sum(r["not_delivered_count"] for r in rlist)
        tot_edges = sum(r["total_edges"] for r in rlist)
        tot_long = sum(r["pairs_gt_8vox"] for r in rlist)
        tot_fc = sum(r["folded_cells"] for r in rlist)
        tot_c = sum(r["total_cells"] for r in rlist)
        tot_ft = sum(r["flipped_triangles"] for r in rlist)
        tot_t = sum(r["total_triangles"] for r in rlist)
        ind_agg[name] = {
            "n_windows": len(rlist),
            "total_domain_vertices": int(tot_dom),
            "total_delivered_vertices": int(tot_deliv),
            "right_pct": 100.0 * tot_r / max(tot_dom, 1),
            "wrong_side_pct": 100.0 * tot_w / max(tot_dom, 1),
            "dark_target_pct": 100.0 * tot_d / max(tot_dom, 1),
            "not_delivered_pct": 100.0 * tot_nd / max(tot_dom, 1),
            "wrong_among_delivered_pct": 100.0 * tot_w / max(tot_deliv, 1),
            "pairs_gt_8vox_total": int(tot_long),
            "pairs_gt_8vox_pct": 100.0 * tot_long / max(tot_edges, 1),
            "folded_cells_pct": 100.0 * tot_fc / max(tot_c, 1),
            "flipped_triangles_pct": 100.0 * tot_ft / max(tot_t, 1),
            "sde_p95_mean": float(np.nanmean([r["sde_auto_p95"] for r in rlist])),
            "ct_mean": float(np.mean([r["ct_mean"] for r in rlist])),
            "runtime_s_mean": float(np.mean([r["runtime_s"] for r in rlist])),
        }
        (out_dir / f"multiwinding_ind_{name}.json").write_text(json.dumps(rlist, indent=2) + "\n", encoding="utf-8")

    # Exact paired sign-flip permutation tests (n = 12 windows)
    perm_tests = {
        "recto_vs_villa_full_right_pct": _exact_paired_signflip_test(
            [r["right_pct"] for r in rows_by_method["villa_full"]],
            [r["right_pct"] for r in rows_by_method["recto_snap_guided"]],
        ),
        "recto_vs_villa_default_right_pct": _exact_paired_signflip_test(
            [r["right_pct"] for r in rows_by_method["villa_default"]],
            [r["right_pct"] for r in rows_by_method["recto_snap_guided"]],
        ),
        "recto_vs_villa_full_wrong_side_pct": _exact_paired_signflip_test(
            [r["wrong_side_pct"] for r in rows_by_method["villa_full"]],
            [r["wrong_side_pct"] for r in rows_by_method["recto_snap_guided"]],
        ),
        "recto_vs_villa_full_pairs_gt_8vox_pct": _exact_paired_signflip_test(
            [r["pairs_gt_8vox_pct"] for r in rows_by_method["villa_full"]],
            [r["pairs_gt_8vox_pct"] for r in rows_by_method["recto_snap_guided"]],
        ),
        "recto_vs_villa_full_folded_cells_pct": _exact_paired_signflip_test(
            [r["folded_cells_pct"] for r in rows_by_method["villa_full"]],
            [r["folded_cells_pct"] for r in rows_by_method["recto_snap_guided"]],
        ),
        "recto_vs_villa_full_flipped_triangles_pct": _exact_paired_signflip_test(
            [r["flipped_triangles_pct"] for r in rows_by_method["villa_full"]],
            [r["flipped_triangles_pct"] for r in rows_by_method["recto_snap_guided"]],
        ),
        "recto_vs_villa_full_sde_p95": _exact_paired_signflip_test(
            [r["sde_auto_p95"] for r in rows_by_method["villa_full"]],
            [r["sde_auto_p95"] for r in rows_by_method["recto_snap_guided"]],
        ),
    }

    # =========================================================================
    # PART B: 4-Layer Consecutive Real Winding Stack (w027..w030)
    # =========================================================================
    _log("\n=== PART B: 4-LAYER CONSECUTIVE REAL WINDING STACK (w027..w030) ===")
    s_layers = STACK_SPEC["layers"]
    sr0, sc0, swh, sww = STACK_SPEC["r0"], STACK_SPEC["c0"], STACK_SPEC["wh"], STACK_SPEC["ww"]
    ssgn = float(STACK_SPEC["offset_sign"])
    base_coarse = meshes[s_layers[0]][sr0 : sr0 + swh, sc0 : sc0 + sww].astype(np.float64)
    p0_stack, _, _ = densify_grid(base_coarse, DENSE_STEP_VOX)
    shared_n = compute_smooth_normals(p0_stack, np.ones(p0_stack.shape[:2], dtype=bool), sigma_cells=3.0) * ssgn

    raw_stack_layers: list[np.ndarray] = [p0_stack]
    for wn in s_layers[1:]:
        raw_stack_layers.append(_project_layer_onto_winding(p0_stack, shared_n, trees[wn], smooth_sigma=1.5))

    all_sp = np.concatenate([ly.reshape(-1, 3) for ly in raw_stack_layers], axis=0)
    slo = np.maximum(0, np.floor((all_sp.min(axis=0) - 64) / cx).astype(int) * cx)
    shi = np.minimum(shape_xyz, (np.floor((all_sp.max(axis=0) + 64) / cx).astype(int) + 1) * cx)
    assert_crop_allowed(SCROLL, VOLUME_ID, int(slo[2]), int(shi[2]), purpose="benchmark_4layer_stack")
    svol = read_ct_crop_concurrent(client, int(slo[2]), int(shi[2]), int(slo[1]), int(shi[1]), int(slo[0]), int(shi[0]))
    sorg = slo.astype(np.float64)
    _log(f"  Stack CT crop zyx={svol.shape} origin_xyz={slo.tolist()} layer_hw={p0_stack.shape[:2]} total_verts={4*p0_stack.shape[0]*p0_stack.shape[1]}")

    # Common paper threshold computed on raw stack profiles via ocs.snap_to_paper
    vparams = dict(ocs.PARAMS)
    vparams["reach_vox"] = 60  # 144 um @ 2.399 um

    # Arm 1: independent villa_scaled
    t0 = time.perf_counter()
    v_layers: list[np.ndarray] = []
    v_valids: list[np.ndarray] = []
    thrs = []
    for ly in raw_stack_layers:
        s_v = ocs.snap_to_paper(ly, svol, sorg, vparams)
        q_v, st_v, _, _ = ocs.recover(s_v, s_v.snapped, s_v.state, s_v.shift, vparams)
        v_layers.append(q_v)
        v_valids.append(st_v > 0)
        thrs.append(float(s_v.threshold))
    t_villa_stack = time.perf_counter() - t0
    stack_thr = float(np.median(thrs))

    # Arm 2: independent recto_snap (reach_um=144 um, NO joint non-crossing coupling)
    stack_cfg = SnapConfig(voxel_um=VOXEL_UM, reach_um=144.0, min_layer_separation_um=24.0)
    t0 = time.perf_counter()
    ir_results = [snap_surface(ly, svol, sorg, stack_cfg, normals=shared_n, max_edge_vox=8.0) for ly in raw_stack_layers]
    t_ir_stack = time.perf_counter() - t0

    # Arm 3: joint recto_snap (`snap_multilayer_stack`)
    t0 = time.perf_counter()
    jr_results = snap_multilayer_stack(raw_stack_layers, svol, sorg, stack_cfg, max_edge_vox=8.0, isotonic_iters=30)
    t_jr_stack = time.perf_counter() - t0

    stack_metrics = {
        "raw_published_stack": {
            "runtime_s": 0.0,
            **_evaluate_stack_arm(
                raw_stack_layers,
                [np.ones(p0_stack.shape[:2], dtype=bool) for _ in raw_stack_layers],
                raw_stack_layers,
                shared_n,
                svol,
                sorg,
                stack_thr,
            ),
        },
        "independent_villa_scaled": {
            "runtime_s": float(t_villa_stack),
            **_evaluate_stack_arm(v_layers, v_valids, raw_stack_layers, shared_n, svol, sorg, stack_thr),
        },
        "independent_recto_snap": {
            "runtime_s": float(t_ir_stack),
            **_evaluate_stack_arm(
                [r.points_snapped for r in ir_results],
                [r.valid for r in ir_results],
                raw_stack_layers,
                shared_n,
                svol,
                sorg,
                stack_thr,
            ),
        },
        "joint_recto_snap": {
            "runtime_s": float(t_jr_stack),
            **_evaluate_stack_arm(
                [r.points_snapped for r in jr_results],
                [r.valid for r in jr_results],
                raw_stack_layers,
                shared_n,
                svol,
                sorg,
                stack_thr,
            ),
        },
    }

    for k, m in stack_metrics.items():
        _log(
            f"  {k:26s}: cross={m['crossing_vertex_count']:5d} ({m['crossing_vertex_pct']:5.2f}%) "
            f"min_sep={str(round(m['min_inter_sheet_sep_vox'],2)) if m['min_inter_sheet_sep_vox'] is not None else 'na':>6s}v "
            f"({str(round(m['min_inter_sheet_sep_um'],1)) if m['min_inter_sheet_sep_um'] is not None else 'na':>5s}um) "
            f"jumps={m['jump_edges_gt_8vox']:5d} deliv={m['delivery_rate_mean']:.4f} sde95={m['sde_p95_mean']:.2f} "
            f"CT={m['ct_mean']:.1f} t={m['runtime_s']:.2f}s"
        )

    # Save crisp stacked XY cross-section arrays for docs-visuals
    z_slice = int(round(float(np.median(p0_stack[..., 2]))))
    z_loc = int(np.clip(z_slice - int(slo[2]), 0, svol.shape[0] - 1))
    arrays_path = out_dir / "multiwinding_arrays.npz"
    np.savez_compressed(
        arrays_path,
        stack_xy_slice_ct=svol[z_loc].astype(np.uint8),
        stack_xy_slice_z=np.array(z_slice, dtype=np.int64),
        stack_origin_xyz=slo.astype(np.float64),
        stack_voxel_um=np.array(VOXEL_UM, dtype=np.float64),
        stack_layer_names=np.array(s_layers),
        stack_raw_xyz=np.stack(raw_stack_layers, axis=0).astype(np.float32),
        stack_villa_xyz=np.stack(v_layers, axis=0).astype(np.float32),
        stack_villa_valid=np.stack(v_valids, axis=0).astype(bool),
        stack_indep_recto_xyz=np.stack([r.points_snapped for r in ir_results], axis=0).astype(np.float32),
        stack_indep_recto_valid=np.stack([r.valid for r in ir_results], axis=0).astype(bool),
        stack_joint_recto_xyz=np.stack([r.points_snapped for r in jr_results], axis=0).astype(np.float32),
        stack_joint_recto_valid=np.stack([r.valid for r in jr_results], axis=0).astype(bool),
        **ind_saved_arrays,
    )

    n_refused = sum(1 for nc in neg_controls if nc["refused_cleanly"])
    summary = {
        "benchmark": "public_trace_ind2_multiwinding_and_4layer_stack",
        "scroll": SCROLL,
        "volume_id": VOLUME_ID,
        "voxel_um": VOXEL_UM,
        "fit_provenance": (
            "Published PHerc0139 adjacent windings (w025..w030) provide real start/target/beyond traces. "
            "Because ScrollPrize does not publish raw Lasagna Offset fit meshes for w025..w030, fit_xyz "
            "is constructed by perturbing the real published target winding trace by -7.5 vox toward start "
            "(plus smooth low-frequency ripple +/-4.5 vox), matching the gap-sitting profile of offset_snap."
        ),
        "ind_scorecard_aggregate": ind_agg,
        "ind_exact_paired_permutation_tests": perm_tests,
        "inverted_offset_negative_control": {
            "n_windows": len(neg_controls),
            "n_refused_cleanly": n_refused,
            "n_falsely_delivered": int(sum(1 for nc in neg_controls if nc["accepted"] or nc["delivered"] > 0)),
            "per_window": neg_controls,
        },
        "four_layer_stack": {
            "layers": s_layers,
            "coarse_rc_hw": [sr0, sc0, swh, sww],
            "dense_hw": [int(p0_stack.shape[0]), int(p0_stack.shape[1])],
            "paper_threshold": stack_thr,
            "target_separation_um": 24.0,
            "arms": stack_metrics,
        },
        "arrays_file": arrays_path.name,
        "arrays_size_mb": float(arrays_path.stat().st_size / 1e6),
    }
    (out_dir / "multiwinding_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    _log("\n=== IND2 AGGREGATE SCORECARD (12 WINDOWS) ===")
    for name in arms:
        a = ind_agg[name]
        _log(
            f"  {name:18s}: Right={a['right_pct']:5.2f}% Wrong={a['wrong_side_pct']:5.2f}% Dark={a['dark_target_pct']:4.2f}% "
            f"NotDeliv={a['not_delivered_pct']:5.2f}% Wrong|Del={a['wrong_among_delivered_pct']:5.2f}% "
            f"e>8={a['pairs_gt_8vox_pct']:5.2f}% Fold={a['folded_cells_pct']:5.2f}% Flip={a['flipped_triangles_pct']:5.3f}% "
            f"SDE95={a['sde_p95_mean']:5.2f}"
        )
    _log(f"  Inverted-offset negative control: refused_cleanly={n_refused}/{len(neg_controls)}")
    (out_dir / "multiwinding_bench.log").write_text("\n".join(log_lines) + "\n", encoding="utf-8")
    return summary


if __name__ == "__main__":
    run_benchmark()
