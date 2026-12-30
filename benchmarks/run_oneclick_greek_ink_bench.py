"""Benchmark (v4.0): 1-Click Zero-Mesh Multi-Letter Greek Text Unwrapping (PHercParis4 L2 & L1).

Evaluates ALL 6 distinct already-public ``PHercParis4`` Greek text columns on volume
``20260411134726`` at level 2 (``9.60 um/vox``) and level 1 (``4.80 um/vox``, volumetric
``ink-3d.zarr`` ``20260428123845-v3-78k-fullsup``, human ``inklabels.zarr`` +
``supervision.zarr``) from ONE single 3D click each:
  1. ``KISPOT_20231012184424`` (``ΚΙCΠ / ΡΗΤΟ``, 18.4 x 10.8 mm, 2 lines)
  2. ``THHP_20231106155351``   (``ΘΗΠ``,         15.4 x  8.4 mm)
  3. ``NTOY_20231210121321``   (``ΝΤΟΥ``,        16.1 x  9.2 mm)
  4. ``PO_20230702185753``     (``Ρ Ο``,          6.18 x 6.11 mm)
  5. ``TH_20231016151002``     (``Θ Η``,          6.06 x 6.09 mm)
  6. ``AT_20231031143852``     (``Α Τ``,          6.09 x 6.15 mm)

STRICT ZERO-LEAKAGE PROTOCOL & SEPARATED SOLVER/EVAL RSS:
  - Phase 1 (SOLVER ONLY — ``ink_client`` and published meshes are NEVER instantiated):
    runs ``streamline_1click``, ``v1_cartesian_1click``, ``v2_wavefront_1click``,
    ``v2_wavefront_autofocus_1click``, and ``v4_l1_refined_1click`` from ONLY one 3D
    click ``(x, y, z)`` and fresh per-column raw CT ``S3ZarrClient`` instances, logging
    uncontaminated ``solver_peak_rss_mb`` (target ``<= 1.0 GB``).
  - Phase 2 (POST-HOC EVAL ONLY): evaluates all 5 grown arms + ``published_human_mesh``
    identically on L2 (exact ``s=0`` and ``+-18 um`` recto slab) and L1 (exact ``s=0``),
    logging ``eval_peak_rss_mb``.

ZERO ink detection or letter claims are ever made on any eligible Grand Prize scroll.
"""

from __future__ import annotations

import gc
import json
import math
import shutil
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
from scipy import ndimage, stats
from scipy.spatial import cKDTree

TRACK_ROOT = Path(__file__).resolve().parents[1]
if str(TRACK_ROOT) not in sys.path:
    sys.path.insert(0, str(TRACK_ROOT))

from recto_snap import (  # noqa: E402
    AutoFocusConfig,
    GrowConfig,
    MultiscaleRefineConfig,
    TensorFrameConfig,
    TensorFrameField,
    autofocus_recto_surface,
    compute_smooth_normals,
    densify_grid,
    grow_sheet_from_seed,
    grow_sheet_streamline_baseline,
    grow_sheet_wavefront,
    map_coords_coarse_to_fine,
    refine_surface_coarse_to_fine,
)
from recto_snap._standalone_io import (  # noqa: E402
    S3ZarrClient,
    TifxyzMesh,
    compute_isometric_metrics,
    fetch_tifxyz_from_s3,
    read_tifxyz,
    write_tifxyz,
)

RESULTS_DIR = TRACK_ROOT / "results"
OUTPUTS_DIR = TRACK_ROOT / "outputs"

LEVEL = 2
VOXEL_UM = 9.60
CT_ZARR = "PHercParis4/volumes/20260411134726-2.400um-0.2m-78keV-masked.zarr/"
INK_ZARR = "PHercParis4/representations/predictions/ink-3d/20260411134726-ink3d-20260428123845-v3-78k-fullsup.zarr/"

# Physically certified +-18 um recto slab in L2 voxels (9.60 um/vox)
RECTO_SLAB_OFFSETS_UM = np.array([-18.0, -9.0, 0.0, 9.0, 18.0], dtype=np.float64)
RECTO_SLAB_OFFSETS_VOX = RECTO_SLAB_OFFSETS_UM / VOXEL_UM

# Growth sizing so 100% of every column fits inside the wavefront radius regardless of seed tangent rotation.
REGIONS: list[dict[str, Any]] = [
    {
        "region_id": "KISPOT_20231012184424",
        "letters": "ΚΙCΠ / ΡΗΤΟ",
        "segment_id": "20231012184424",
        "tifxyz_path": "PHercParis4/segments/20231012184424/mesh/20231012184424-on-20260411134726-2.4um.tifxyz/",
        "inklabels_prefix": "PHercParis4/segments/20231012184424/ink-labels/2.4um-volume-20260411134726/20260918/",
        "coord_mode": "l4",
        "l4_r0": 1000,
        "l4_r1": 1280,
        "l4_c0": 820,
        "l4_c1": 1300,
        "mesh_stride": 2,
        "seed_l2_xyz": [4317.73, 5084.81, 14284.26],
        "generations": 70,
        "step_vox": 14.0,
    },
    {
        "region_id": "THHP_20231106155351",
        "letters": "ΘΗΠ",
        "segment_id": "20231106155351",
        "tifxyz_path": "PHercParis4/segments/20231106155351/mesh/20231106155351-on-20260411134726-2.4um.tifxyz/",
        "inklabels_prefix": "PHercParis4/segments/20231106155351/ink-labels/2.4um-volume-20260411134726/20260918/",
        "coord_mode": "l4",
        "l4_r0": 860,
        "l4_r1": 1080,
        "l4_c0": 1040,
        "l4_c1": 1440,
        "mesh_stride": 2,
        "seed_l2_xyz": [4128.10, 3792.00, 11371.74],
        "generations": 60,
        "step_vox": 14.0,
    },
    {
        "region_id": "NTOY_20231210121321",
        "letters": "ΝΤΟΥ",
        "segment_id": "20231210121321",
        "tifxyz_path": "PHercParis4/segments/20231210121321/mesh/20231210121321-on-20260411134726-2.4um.tifxyz/",
        "inklabels_prefix": "PHercParis4/segments/20231210121321/ink-labels/2.4um-volume-20260411134726/20260918/",
        "coord_mode": "l4",
        "l4_r0": 80,
        "l4_r1": 320,
        "l4_c0": 1320,
        "l4_c1": 1740,
        "mesh_stride": 2,
        "seed_l2_xyz": [3866.30, 6055.80, 17520.00],
        "generations": 64,
        "step_vox": 14.0,
    },
    {
        "region_id": "PO_20230702185753",
        "letters": "Ρ Ο",
        "segment_id": "20230702185753",
        "tifxyz_path": "PHercParis4/segments/20230702185753/mesh/20230702185753-on-20260411134726-2.4um.tifxyz/",
        "inklabels_prefix": "PHercParis4/segments/20230702185753/ink-labels/2.4um-volume-20260411134726/20260918/",
        "coord_mode": "l0",
        "l0_r0": 5632,
        "l0_r1": 8192,
        "l0_c0": 10752,
        "l0_c1": 13312,
        "mesh_stride": 1,
        "seed_l2_xyz": [4806.57, 5214.17, 17152.47],
        "generations": 32,
        "step_vox": 12.0,
    },
    {
        "region_id": "TH_20231016151002",
        "letters": "Θ Η",
        "segment_id": "20231016151002",
        "tifxyz_path": "PHercParis4/segments/20231016151002/mesh/20231016151002-on-20260411134726-2.4um.tifxyz/",
        "inklabels_prefix": "PHercParis4/segments/20231016151002/ink-labels/2.4um-volume-20260411134726/20260918/",
        "coord_mode": "l0",
        "l0_r0": 9728,
        "l0_r1": 12288,
        "l0_c0": 20992,
        "l0_c1": 23552,
        "mesh_stride": 1,
        "seed_l2_xyz": [4520.00, 5143.35, 16111.60],
        "generations": 32,
        "step_vox": 12.0,
    },
    {
        "region_id": "AT_20231031143852",
        "letters": "Α Τ",
        "segment_id": "20231031143852",
        "tifxyz_path": "PHercParis4/segments/20231031143852/mesh/20231031143852-on-20260411134726-2.4um.tifxyz/",
        "inklabels_prefix": "PHercParis4/segments/20231031143852/ink-labels/2.4um-volume-20260411134726/20260918/",
        "coord_mode": "l0",
        "l0_r0": 27136,
        "l0_r1": 29696,
        "l0_c0": 27136,
        "l0_c1": 29696,
        "mesh_stride": 1,
        "seed_l2_xyz": [4411.54, 2997.82, 8587.98],
        "generations": 32,
        "step_vox": 12.0,
    },
]

ARMS = (
    "streamline_1click",
    "v1_cartesian_1click",
    "v2_wavefront_1click",
    "v2_wavefront_autofocus_1click",
    "v4_l1_refined_1click",
    "published_human_mesh",
)

L1_LEVEL = 1
L1_VOXEL_UM = 4.80
L1_OUTPUTS_DIR = OUTPUTS_DIR / "l1_greek_slices"


def _sample_sparse_trilinear(
    client: S3ZarrClient,
    coords_xyz: np.ndarray,
    valid: np.ndarray | None = None,
    *,
    level: int = LEVEL,
    workers: int = 12,
) -> np.ndarray:
    info = client.level_info(level)
    cz, cy, cx = info.chunks
    sh_z, sh_y, sh_x = info.shape
    pts_full = np.asarray(coords_xyz, dtype=np.float64)
    out = np.full(pts_full.shape[:2], np.nan, dtype=np.float32)
    mask = np.isfinite(pts_full).all(axis=-1)
    if valid is not None:
        mask &= np.asarray(valid, dtype=bool)
    mask &= (pts_full[..., 0] >= 0.0) & (pts_full[..., 0] <= sh_x - 1.001)
    mask &= (pts_full[..., 1] >= 0.0) & (pts_full[..., 1] <= sh_y - 1.001)
    mask &= (pts_full[..., 2] >= 0.0) & (pts_full[..., 2] <= sh_z - 1.001)
    if not mask.any():
        return out
    p = pts_full[mask]
    z0 = np.floor(p[:, 2]).astype(int)
    y0 = np.floor(p[:, 1]).astype(int)
    x0 = np.floor(p[:, 0]).astype(int)
    fz = p[:, 2] - z0
    fy = p[:, 1] - y0
    fx = p[:, 0] - x0

    cset: set[tuple[int, int, int]] = set()
    for dz in (0, 1):
        for dy in (0, 1):
            for dx in (0, 1):
                for u in np.unique(np.stack([(z0 + dz) // cz, (y0 + dy) // cy, (x0 + dx) // cx], axis=1), axis=0):
                    cset.add((int(u[0]), int(u[1]), int(u[2])))

    def _fetch(u: tuple[int, int, int]) -> tuple[tuple[int, int, int], np.ndarray]:
        a0, b0, c0 = u[0] * cz, u[1] * cy, u[2] * cx
        arr = client.read_3d_box(a0, min(a0 + cz, sh_z), b0, min(b0 + cy, sh_y), c0, min(c0 + cx, sh_x), level=level)
        return u, arr

    cache: dict[tuple[int, int, int], np.ndarray] = {}
    with ThreadPoolExecutor(max_workers=workers) as ex:
        for u, arr in ex.map(_fetch, sorted(cset)):
            cache[u] = arr

    def _g(zi: np.ndarray, yi: np.ndarray, xi: np.ndarray) -> np.ndarray:
        vals = np.empty(len(zi), dtype=np.float64)
        ids = np.stack([zi // cz, yi // cy, xi // cx], axis=1)
        for u in np.unique(ids, axis=0):
            tu = (int(u[0]), int(u[1]), int(u[2]))
            sel = (ids == u).all(axis=1)
            arr = cache[tu]
            vals[sel] = arr[zi[sel] - tu[0] * cz, yi[sel] - tu[1] * cy, xi[sel] - tu[2] * cx]
        return vals

    interp = (
        _g(z0, y0, x0) * (1 - fz) * (1 - fy) * (1 - fx)
        + _g(z0, y0, x0 + 1) * (1 - fz) * (1 - fy) * fx
        + _g(z0, y0 + 1, x0) * (1 - fz) * fy * (1 - fx)
        + _g(z0, y0 + 1, x0 + 1) * (1 - fz) * fy * fx
        + _g(z0 + 1, y0, x0) * fz * (1 - fy) * (1 - fx)
        + _g(z0 + 1, y0, x0 + 1) * fz * (1 - fy) * fx
        + _g(z0 + 1, y0 + 1, x0) * fz * fy * (1 - fx)
        + _g(z0 + 1, y0 + 1, x0 + 1) * fz * fy * fx
    )
    out[mask] = interp.astype(np.float32)
    cache.clear()
    return out


def _sample_sparse_trilinear_banded(
    client: S3ZarrClient,
    coords_xyz: np.ndarray,
    valid: np.ndarray | None = None,
    *,
    level: int = LEVEL,
    workers: int = 8,
    band_rows: int = 64,
) -> np.ndarray:
    """Memory-bounded row-banded trilinear Zarr sampler (keeps L1 chunk cache tiny on 16 GB M4)."""
    pts = np.asarray(coords_xyz, dtype=np.float64)
    h = pts.shape[0]
    if level >= 2 or h <= band_rows:
        return _sample_sparse_trilinear(client, pts, valid, level=level, workers=workers)
    out = np.full(pts.shape[:2], np.nan, dtype=np.float32)
    for r0 in range(0, h, band_rows):
        r1 = min(h, r0 + band_rows)
        vb = None if valid is None else valid[r0:r1]
        out[r0:r1] = _sample_sparse_trilinear(client, pts[r0:r1], vb, level=level, workers=workers)
    return out


def _peak_rss_mb() -> float:
    import resource
    ru = float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    return ru / 1e6 if sys.platform == "darwin" else ru / 1e3


def _count_jacobian_flips(pts_xyz: np.ndarray, valid: np.ndarray, normals: np.ndarray) -> int:
    v = np.asarray(valid, dtype=bool) & np.isfinite(pts_xyz).all(axis=-1)
    if v.shape[0] < 2 or v.shape[1] < 2:
        return 0
    qv = v[:-1, :-1] & v[1:, :-1] & v[:-1, 1:] & v[1:, 1:]
    if not qv.any():
        return 0
    ii, jj = np.nonzero(qv)
    nq = normals[ii, jj]
    du = 0.5 * ((pts_xyz[ii, jj + 1] - pts_xyz[ii, jj]) + (pts_xyz[ii + 1, jj + 1] - pts_xyz[ii + 1, jj]))
    dv = 0.5 * ((pts_xyz[ii + 1, jj] - pts_xyz[ii, jj]) + (pts_xyz[ii + 1, jj + 1] - pts_xyz[ii, jj + 1]))
    det = np.einsum("ij,ij->i", np.cross(dv, du), nq)
    return int(np.sum(det <= 0.0))


def _sample_slab_mip(
    client: S3ZarrClient,
    pts_arr: np.ndarray,
    val_arr: np.ndarray,
    nrm_arr: np.ndarray,
    offsets_vox: np.ndarray,
    *,
    level: int = LEVEL,
) -> np.ndarray:
    acc = np.full(val_arr.shape, -1.0, dtype=np.float32)
    for off in offsets_vox:
        sl = _sample_sparse_trilinear(client, pts_arr + float(off) * nrm_arr, val_arr, level=level)
        acc = np.where(np.isfinite(sl), np.maximum(acc, sl), acc)
    return np.where(acc >= 0.0, acc, np.nan)


def _roc_auc(y_true: np.ndarray, y_score: np.ndarray) -> float:
    y = np.asarray(y_true, dtype=bool)
    s = np.asarray(y_score, dtype=np.float64)
    n1 = int(y.sum())
    n0 = len(y) - n1
    if n1 == 0 or n0 == 0:
        return float("nan")
    ranks = stats.rankdata(s)
    return float((ranks[y].sum() - n1 * (n1 + 1) / 2.0) / (n1 * n0))


def _pr_auc(y_true: np.ndarray, y_score: np.ndarray) -> float:
    y = np.asarray(y_true, dtype=np.float64)
    s = np.asarray(y_score, dtype=np.float64)
    n1 = float(y.sum())
    if n1 <= 0.0:
        return float("nan")
    order = np.argsort(-s, kind="mergesort")
    ys = y[order]
    ss = s[order]
    distinct = np.r_[np.where(np.diff(ss))[0], len(ss) - 1]
    tps = np.cumsum(ys)[distinct]
    fps = (1 + distinct) - tps
    prec = tps / (tps + fps)
    rec = tps / n1
    return float(np.sum((rec - np.r_[0.0, rec[:-1]]) * prec))


def _best_f05_thr(y_true: np.ndarray, y_score: np.ndarray) -> float:
    best_t = 0.25
    best_v = -1.0
    yt = np.asarray(y_true, dtype=bool)
    for thr in np.linspace(0.05, 0.70, 27):
        yp = y_score >= thr
        tp = float(np.sum(yt & yp))
        fp = float(np.sum(~yt & yp))
        fn = float(np.sum(yt & ~yp))
        denom = 1.25 * tp + 0.25 * fn + fp
        val = 1.25 * tp / denom if denom > 0 else 0.0
        if val > best_v:
            best_v = val
            best_t = float(thr)
    return best_t


def _project_grown_onto_eval_grid(
    grown_xyz: np.ndarray,
    grown_valid: np.ndarray,
    pub_xyz: np.ndarray,
    pub_normals: np.ndarray,
    *,
    max_lat_vox: float = 7.0,      # 67.2 um lateral tolerance on bilinearly densified 3.0-vox surface
    max_normal_vox: float = 18.75, # 180 um normal projection tolerance
    voxel_um: float = VOXEL_UM,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Post-hoc (eval-only!) projection of a densified grown surface onto the fixed published mesh grid."""
    gv = np.asarray(grown_valid, dtype=bool) & np.isfinite(grown_xyz).all(axis=-1)
    h, w, _ = pub_xyz.shape
    proj_xyz = np.full((h, w, 3), np.nan, dtype=np.float64)
    covered = np.zeros((h, w), dtype=bool)
    dist_3d_um = np.full((h, w), np.nan, dtype=np.float64)
    if not gv.any():
        return proj_xyz, covered, dist_3d_um

    tree = cKDTree(grown_xyz[gv])
    flat_p = pub_xyz.reshape(-1, 3)
    flat_n = pub_normals.reshape(-1, 3)
    dq, iq = tree.query(flat_p)
    nearest = tree.data[iq]
    delta = nearest - flat_p
    dn = np.einsum("ij,ij->i", delta, flat_n)
    lat = np.sqrt(np.maximum(0.0, dq * dq - dn * dn))
    ok = (lat <= max_lat_vox) & (np.abs(dn) <= max_normal_vox)
    proj_xyz.reshape(-1, 3)[ok] = nearest[ok]
    covered.reshape(-1)[ok] = True
    dist_3d_um.reshape(-1)[ok] = dq[ok] * voxel_um
    return proj_xyz, covered, dist_3d_um


def _score_ink(
    ink_0_255: np.ndarray,
    valid: np.ndarray,
    gt_ink: np.ndarray,
    gt_sup: np.ndarray,
    ref_thr_01: float,
) -> dict[str, Any]:
    sup = np.asarray(gt_sup, dtype=bool)
    yt = np.asarray(gt_ink, dtype=bool) & sup
    val = np.asarray(valid, dtype=bool) & np.isfinite(ink_0_255)
    s_full = np.where(val, np.nan_to_num(ink_0_255, nan=0.0) / 255.0, 0.0)
    ys = yt[sup].astype(int)
    sf = s_full[sup]
    pred = sf >= ref_thr_01
    tp = float(np.sum((ys == 1) & pred))
    fp = float(np.sum((ys == 0) & pred))
    fn = float(np.sum((ys == 1) & ~pred))
    dice = 2.0 * tp / (2.0 * tp + fp + fn) if (2.0 * tp + fp + fn) > 0 else 0.0
    iou = tp / (tp + fp + fn) if (tp + fp + fn) > 0 else 0.0
    return {
        "supervised_pixels": int(sup.sum()),
        "gt_stroke_pixels": int(yt.sum()),
        "coverage_on_supervised": float((sup & val).sum() / max(int(sup.sum()), 1)),
        "ink_pr_auc_full": _pr_auc(ys, sf),
        "ink_roc_auc_full": _roc_auc(ys, sf),
        "ink_dice_f1": float(dice),
        "ink_iou": float(iou),
        "ink_on_stroke": float(np.mean(s_full[yt]) * 255.0) if yt.any() else 0.0,
        "ink_on_bg": float(np.mean(s_full[sup & ~yt]) * 255.0) if (sup & ~yt).any() else 0.0,
    }


def _count_flipped_triangles(pts_xyz: np.ndarray, valid: np.ndarray, normals: np.ndarray) -> tuple[int, int]:
    """Count flipped triangles using mesh-oriented normals."""
    v = np.asarray(valid, dtype=bool) & np.isfinite(pts_xyz).all(axis=-1)
    h, w = v.shape
    if h < 2 or w < 2:
        return 0, 0
    qv = v[:-1, :-1] & v[1:, :-1] & v[:-1, 1:] & v[1:, 1:]
    if not qv.any():
        return 0, 0
    ii, jj = np.nonzero(qv)
    nq = normals[ii, jj]
    t0 = np.cross(pts_xyz[ii + 1, jj] - pts_xyz[ii, jj], pts_xyz[ii, jj + 1] - pts_xyz[ii, jj])
    t1 = np.cross(pts_xyz[ii, jj + 1] - pts_xyz[ii + 1, jj + 1], pts_xyz[ii + 1, jj] - pts_xyz[ii + 1, jj + 1])
    f0 = np.einsum("ij,ij->i", t0, nq) <= 0.0
    f1 = np.einsum("ij,ij->i", t1, nq) <= 0.0
    return int(f0.sum() + f1.sum()), int(2 * len(ii))


def _native_geometry_metrics(pts_xyz: np.ndarray, valid: np.ndarray, step_vox: float) -> dict[str, Any]:
    v = np.asarray(valid, dtype=bool) & np.isfinite(pts_xyz).all(axis=-1)
    e0 = np.linalg.norm(pts_xyz[1:] - pts_xyz[:-1], axis=-1)[v[1:] & v[:-1]]
    e1 = np.linalg.norm(pts_xyz[:, 1:] - pts_xyz[:, :-1], axis=-1)[v[:, 1:] & v[:, :-1]]
    edges = np.concatenate([e0, e1]) if (e0.size + e1.size) > 0 else np.array([], dtype=np.float64)
    long_edges = int(np.sum(edges > 2.0 * step_vox)) if edges.size else 0
    smooth_n = compute_smooth_normals(pts_xyz, v, sigma_cells=2.0)
    flips, total_tris = _count_flipped_triangles(pts_xyz, v, smooth_n)
    scale_val = 1.0 / max(step_vox, 1e-6)
    mesh = TifxyzMesh(
        x=np.where(v, pts_xyz[..., 0], -1.0).astype(np.float32),
        y=np.where(v, pts_xyz[..., 1], -1.0).astype(np.float32),
        z=np.where(v, pts_xyz[..., 2], -1.0).astype(np.float32),
        mask=np.where(v, 255, 0).astype(np.uint8),
        meta={"scale": [scale_val, scale_val], "format": "tifxyz", "type": "seg"},
    )
    iso = compute_isometric_metrics(mesh, voxel_um=VOXEL_UM, uv_step_voxels=step_vox, jump_factor=2.0)
    return {
        "native_valid_vertices": int(v.sum()),
        "native_total_edges": int(edges.size),
        "long_edges": long_edges,
        "long_edge_rate": float(long_edges / max(edges.size, 1)),
        "flipped_triangles": flips,
        "total_triangles": total_tris,
        "sde_auto_p95": float(iso["sde_auto_p95"]) if iso["sde_auto_p95"] is not None else None,
        "degenerate_quads": int(iso["degenerate_quads"]),
    }


def _pack_u8(arr: np.ndarray) -> np.ndarray:
    return np.where(np.isfinite(arr), np.clip(np.rint(arr), 0, 255), 0).astype(np.uint8)


def _crop_mesh_and_labels(reg: dict[str, Any]) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    m_pub, _ = fetch_tifxyz_from_s3(reg["tifxyz_path"])
    pts_all = m_pub.coords_xyz()
    vm_all = m_pub.valid_mask()
    stride = int(reg["mesh_stride"])
    if reg["coord_mode"] == "l4":
        r0, r1, c0, c1 = int(reg["l4_r0"]), int(reg["l4_r1"]), int(reg["l4_c0"]), int(reg["l4_c1"])
        mr0, mr1 = int(r0 * 16 / 20), min(pts_all.shape[0], int(r1 * 16 / 20))
        mc0, mc1 = int(c0 * 16 / 20), min(pts_all.shape[1], int(c1 * 16 / 20))
        l2_r0, l2_r1, l2_c0, l2_c1 = r0 * 4, r1 * 4, c0 * 4, c1 * 4
    else:
        r0, r1, c0, c1 = int(reg["l0_r0"]), int(reg["l0_r1"]), int(reg["l0_c0"]), int(reg["l0_c1"])
        mr0, mr1 = r0 // 20, min(pts_all.shape[0], r1 // 20)
        mc0, mc1 = c0 // 20, min(pts_all.shape[1], c1 // 20)
        l2_r0, l2_r1, l2_c0, l2_c1 = r0 // 4, r1 // 4, c0 // 4, c1 // 4

    pub_xyz = pts_all[mr0:mr1:stride, mc0:mc1:stride].astype(np.float64) / 4.0
    pub_val = vm_all[mr0:mr1:stride, mc0:mc1:stride].copy()
    pub_nrm = compute_smooth_normals(pub_xyz, pub_val, sigma_cells=2.0)

    ci = S3ZarrClient(reg["inklabels_prefix"] + "inklabels.zarr/")
    cs = S3ZarrClient(reg["inklabels_prefix"] + "supervision.zarr/")
    lbl2 = ci.read_crop((slice(l2_r0, l2_r1), slice(l2_c0, l2_c1)), level="2")
    sup2 = cs.read_crop((slice(l2_r0, l2_r1), slice(l2_c0, l2_c1)), level="2")
    yy, xx = np.meshgrid(
        np.linspace(0, lbl2.shape[0] - 1, pub_xyz.shape[0]),
        np.linspace(0, lbl2.shape[1] - 1, pub_xyz.shape[1]),
        indexing="ij",
    )
    gt_ink = (ndimage.map_coordinates(lbl2, [yy, xx], order=0) > 127) & pub_val
    gt_sup = (ndimage.map_coordinates(sup2, [yy, xx], order=0) > 0) & pub_val
    return pub_xyz, pub_val, pub_nrm, gt_ink, gt_sup


def run_benchmark() -> dict[str, Any]:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
    L1_OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
    log_lines: list[str] = []

    def _log(msg: str) -> None:
        print(msg, flush=True)
        log_lines.append(msg)

    rows_by_arm: dict[str, list[dict[str, Any]]] = {a: [] for a in ARMS}
    l1_rows_by_arm: dict[str, list[dict[str, Any]]] = {
        a: [] for a in ("streamline_1click", "v2_wavefront_autofocus_1click", "v4_l1_refined_1click", "published_human_mesh")
    }
    saved_npz: dict[str, np.ndarray] = {}
    tifxyz_check: dict[str, Any] = {}
    solved_cache: dict[str, dict[str, Any]] = {}

    # ------------------------------------------------------------------
    # PHASE 1: STRICTLY LEAK-FREE 1-CLICK SOLVER PHASE (RAW CT ONLY!)
    # ink_client and published human meshes are NOT instantiated yet so
    # solver_peak_rss_mb is an uncontaminated OS high-water mark.
    # ------------------------------------------------------------------
    _log("=== PHASE 1: SOLVER-ONLY (RAW CT, ZERO INK/MESH, FRESH S3ZarrClient PER COLUMN) ===")
    for reg_idx, reg in enumerate(REGIONS):
        rid = reg["region_id"]
        seed_l2 = np.asarray(reg["seed_l2_xyz"], dtype=np.float64)
        gcfg = GrowConfig(
            voxel_um=VOXEL_UM,
            generations=int(reg["generations"]),
            step_vox=float(reg["step_vox"]),
        )
        af_cfg = AutoFocusConfig(
            voxel_um=VOXEL_UM,
            delta_max_um=16.0,
            delta_step_um=2.0,
            min_sep_um=90.0,
            slab_half_um=18.0,
            slab_slices=5,
        )
        _log(
            f"\n--- [SOLVE {reg_idx + 1}/{len(REGIONS)}] {rid} ({reg['letters']}) "
            f"seed_L2={seed_l2.tolist()} gen={reg['generations']} step={reg['step_vox']} ---"
        )

        ct_client = S3ZarrClient(CT_ZARR)
        tf_cfg = TensorFrameConfig(
            voxel_um=VOXEL_UM,
            sigma_um=gcfg.tensor_sigma_um,
            rho_um=gcfg.tensor_rho_um,
            hessian_sigma_um=gcfg.hessian_sigma_um,
            max_cached_blocks=192,
            compact_cache=True,
            auto_nyquist_downsample=True,
        )
        shared_tf = TensorFrameField(ct_client, cfg=tf_cfg, level=LEVEL, max_workers=6)

        t0 = time.perf_counter()
        res_wf = grow_sheet_wavefront(seed_l2, ct_client, cfg=gcfg, level=LEVEL, max_workers=6, tensor_field=shared_tf)
        t_wf = time.perf_counter() - t0
        _log(
            f"  v2_wavefront_1click : valid={int(res_wf.valid.sum())}/{res_wf.valid.size} "
            f"cov={res_wf.diagnostics.get('paper_coverage', float('nan')):.3f} "
            f"j={res_wf.diagnostics.get('long_edges', -1)} f={res_wf.diagnostics.get('flipped_triangles', -1)} "
            f"t={t_wf:.1f}s (hits={res_wf.diagnostics.get('cache_hits')}/miss={res_wf.diagnostics.get('cache_misses')})"
        )

        t0 = time.perf_counter()
        af_res = autofocus_recto_surface(
            res_wf.points_xyz, res_wf.valid, res_wf.normals, ct_client,
            cfg=af_cfg, level=LEVEL, max_workers=6, tensor_field=shared_tf,
        )
        t_af = t_wf + (time.perf_counter() - t0)
        _log(
            f"  v2_autofocus        : ply_bias={af_res.diagnostics.get('ply_bias_um', 0.0):+.1f}um "
            f"fwhm={af_res.diagnostics.get('sheet_fwhm_um', 0.0):.1f}um "
            f"slab_um={af_res.slab_offsets_um.tolist()} t_total={t_af:.1f}s"
        )
        af_slab_vox = np.asarray(af_res.slab_offsets_um, dtype=np.float64) / VOXEL_UM

        t0 = time.perf_counter()
        res_base = grow_sheet_streamline_baseline(seed_l2, ct_client, cfg=gcfg, level=LEVEL, max_workers=6, tensor_field=shared_tf)
        t_base = time.perf_counter() - t0
        _log(f"  streamline_1click   : valid={int(res_base.valid.sum())}/{res_base.valid.size} t={t_base:.1f}s")

        t0 = time.perf_counter()
        res_v1 = grow_sheet_from_seed(seed_l2, ct_client, cfg=gcfg, level=LEVEL, max_workers=6, tensor_field=shared_tf)
        t_v1 = time.perf_counter() - t0
        _log(f"  v1_cartesian_1click : valid={int(res_v1.valid.sum())}/{res_v1.valid.size} t={t_v1:.1f}s")

        # Free CT TensorFrameField before running L1 sparse-ribbon refine (RAM safety <= 1.0 GB)
        del shared_tf
        gc.collect()

        # v4.0 L1 (4.80 um/vox) sparse-ribbon coarse-to-fine refinement + Nyquist auto-focus on raw CT ONLY!
        ref_cfg = MultiscaleRefineConfig(
            coarse_level=LEVEL,
            fine_level=L1_LEVEL,
            coarse_voxel_um=VOXEL_UM,
            fine_voxel_um=L1_VOXEL_UM,
            align_centers=True,
            upsample_factor=2,
            fiber_frame_mode="auto",
            max_cache_mb=768.0,
            enable_dp_snap=True,
            enable_autofocus=True,
        )
        t0 = time.perf_counter()
        ref_res = refine_surface_coarse_to_fine(
            af_res.points_recto_xyz,
            af_res.valid,
            ct_client,
            cfg=ref_cfg,
            max_workers=6,
        )
        t_ref = t_af + (time.perf_counter() - t0)
        ref_slab_vox = np.asarray(ref_res.slab_offsets_um, dtype=np.float64) / VOXEL_UM
        ref_step_l2 = gcfg.resolved_step_vox / 2.0
        ref_geom_l1 = _native_geometry_metrics(ref_res.points_refined_xyz, ref_res.valid, step_vox=gcfg.resolved_step_vox)
        ref_jac_flips = _count_jacobian_flips(ref_res.points_refined_xyz, ref_res.valid, ref_res.normals)
        _log(
            f"  v4_l1_refined_1click: valid={int(ref_res.valid.sum())}/{ref_res.valid.size} "
            f"sel={ref_res.diagnostics.get('fiber_frame_mode_selected')} "
            f"j={ref_geom_l1['long_edges']} f={ref_geom_l1['flipped_triangles']} jac={ref_jac_flips} "
            f"t_ref={t_ref - t_af:.1f}s t_tot={t_ref:.1f}s solver_rss={_peak_rss_mb():.1f}MB"
        )

        # Export flagship multi-line Greek column mesh (v4.0 L1-refined in L2 coords)
        if reg_idx == 0:
            out_dir = OUTPUTS_DIR / "phercparis4_oneclick_greek.tifxyz"
            if out_dir.exists():
                shutil.rmtree(out_dir)
            v = ref_res.valid & np.isfinite(ref_res.points_refined_coarse_xyz).all(axis=-1)
            sc = 1.0 / ref_step_l2
            mesh_out = TifxyzMesh(
                x=np.where(v, ref_res.points_refined_coarse_xyz[..., 0], -1.0).astype(np.float32),
                y=np.where(v, ref_res.points_refined_coarse_xyz[..., 1], -1.0).astype(np.float32),
                z=np.where(v, ref_res.points_refined_coarse_xyz[..., 2], -1.0).astype(np.float32),
                mask=np.where(v, 255, 0).astype(np.uint8),
                meta={
                    "format": "tifxyz",
                    "type": "seg",
                    "scale": [sc, sc],
                    "scroll": "PHercParis4",
                    "volume_id": "20260411134726",
                    "level": LEVEL,
                    "voxel_um": VOXEL_UM,
                    "seed_l2_xyz": reg["seed_l2_xyz"],
                    "region": rid,
                    "method": "v4_l1_refined_1click",
                    "recto_snap_version": "4.0.0",
                },
            )
            write_tifxyz(mesh_out, out_dir)
            rb = read_tifxyz(out_dir)
            max_err = float(np.max(np.abs(rb.coords_xyz()[v] - mesh_out.coords_xyz()[v]))) if v.any() else 0.0
            tifxyz_check["phercparis4_oneclick_greek"] = {
                "path": str(out_dir.relative_to(TRACK_ROOT)),
                "shape": [int(v.shape[0]), int(v.shape[1])],
                "valid_vertices": int(v.sum()),
                "roundtrip_mask_exact": bool(np.array_equal(rb.valid_mask(), v)),
                "roundtrip_max_abs_err_vox": max_err,
                "roundtrip_ok": bool(np.array_equal(rb.valid_mask(), v) and max_err <= 1e-5),
            }

        solved_cache[rid] = {
            "gcfg_step_vox": float(gcfg.resolved_step_vox),
            "ref_step_l2": float(ref_step_l2),
            "base": (res_base.points_xyz.astype(np.float32), res_base.valid.copy(), res_base.normals.astype(np.float32), t_base, dict(res_base.diagnostics)),
            "v1": (res_v1.points_xyz.astype(np.float32), res_v1.valid.copy(), res_v1.normals.astype(np.float32), t_v1, dict(res_v1.diagnostics)),
            "wf": (res_wf.points_xyz.astype(np.float32), res_wf.valid.copy(), res_wf.normals.astype(np.float32), t_wf, dict(res_wf.diagnostics)),
            "af": (af_res.points_recto_xyz.astype(np.float32), af_res.valid.copy(), af_res.normals.astype(np.float32), af_slab_vox, t_af, dict(af_res.diagnostics)),
            "v4": (
                ref_res.points_refined_coarse_xyz.astype(np.float32),
                ref_res.points_refined_xyz.astype(np.float32),
                ref_res.valid.copy(),
                ref_res.normals.astype(np.float32),
                ref_slab_vox,
                t_ref,
                dict(ref_res.diagnostics),
                int(ref_jac_flips),
            ),
            "solver_rss_after_col_mb": _peak_rss_mb(),
        }
        del res_base, res_v1, res_wf, af_res, ref_res, ct_client
        gc.collect()

    solver_peak_rss_mb = _peak_rss_mb()
    _log(f"\n=== PHASE 1 COMPLETE: solver_peak_rss_mb={solver_peak_rss_mb:.1f} MB ===")

    # ------------------------------------------------------------------
    # PHASE 2: POST-HOC EVALUATION ON PUBLISHED HUMAN MESH + INKLABELS (L2 & L1)
    # ------------------------------------------------------------------
    _log("\n=== PHASE 2: POST-HOC EVAL (L2 exact/slab & L1 exact) ===")
    for reg_idx, reg in enumerate(REGIONS):
        rid = reg["region_id"]
        seg = reg["segment_id"]
        sc_item = solved_cache.pop(rid)
        step_vox = sc_item["gcfg_step_vox"]
        ref_step_l2 = sc_item["ref_step_l2"]
        b_pts, b_val, b_nrm, t_base, b_diag = sc_item["base"]
        v1_pts, v1_val, v1_nrm, t_v1, v1_diag = sc_item["v1"]
        wf_pts, wf_val, wf_nrm, t_wf, wf_diag = sc_item["wf"]
        af_pts, af_val, af_nrm, af_slab_vox, t_af, af_diag = sc_item["af"]
        v4_c_pts, v4_l1_pts, v4_val, v4_nrm, ref_slab_vox, t_ref, ref_diag, ref_jac_flips = sc_item["v4"]

        b_pts64 = b_pts.astype(np.float64)
        v1_pts64 = v1_pts.astype(np.float64)
        wf_pts64 = wf_pts.astype(np.float64)
        af_pts64 = af_pts.astype(np.float64)
        v4_c64 = v4_c_pts.astype(np.float64)
        v4_l164 = v4_l1_pts.astype(np.float64)

        ct_client = S3ZarrClient(CT_ZARR)
        ink_client = S3ZarrClient(INK_ZARR)
        _log(f"\n--- [EVAL {reg_idx + 1}/{len(REGIONS)}] {rid} ({reg['letters']}) ---")

        grown_entries = [
            ("streamline_1click", b_pts64, b_val, b_nrm.astype(np.float64), RECTO_SLAB_OFFSETS_VOX, t_base, b_diag, step_vox),
            ("v1_cartesian_1click", v1_pts64, v1_val, v1_nrm.astype(np.float64), RECTO_SLAB_OFFSETS_VOX, t_v1, v1_diag, step_vox),
            ("v2_wavefront_1click", wf_pts64, wf_val, wf_nrm.astype(np.float64), RECTO_SLAB_OFFSETS_VOX, t_wf, wf_diag, step_vox),
            ("v2_wavefront_autofocus_1click", af_pts64, af_val, af_nrm.astype(np.float64), af_slab_vox, t_af, af_diag, step_vox),
            ("v4_l1_refined_1click", v4_c64, v4_val, v4_nrm.astype(np.float64), ref_slab_vox, t_ref, ref_diag, ref_step_l2),
        ]

        # Standalone native (u,v) densified CT + ink-3d + recto-slab renders (zero human mesh!)
        native_ct_means: dict[str, float] = {}
        densified_map: dict[str, tuple[np.ndarray, np.ndarray]] = {}
        for arm_name, pts_raw, val_raw, _nrm_raw, slab_vox, _secs, _diag, _step in grown_entries:
            d_pts, d_val, _ = densify_grid(pts_raw, target_step_vox=3.0, valid=val_raw)
            densified_map[arm_name] = (d_pts, d_val)
            d_nrm = compute_smooth_normals(d_pts, d_val, sigma_cells=2.0)
            ds = max(1, int(math.ceil(max(d_pts.shape[0], d_pts.shape[1]) / 240.0)))
            np_pts, np_val, np_nrm = d_pts[::ds, ::ds], d_val[::ds, ::ds], d_nrm[::ds, ::ds]
            nat_ct = _sample_sparse_trilinear(ct_client, np_pts, np_val, level=LEVEL)
            native_ct_means[arm_name] = float(np.nanmean(nat_ct)) if np.isfinite(nat_ct).any() else 0.0
            if arm_name in ("streamline_1click", "v2_wavefront_1click", "v2_wavefront_autofocus_1click", "v4_l1_refined_1click"):
                nat_ink = _sample_sparse_trilinear(ink_client, np_pts, np_val, level=LEVEL)
                nat_ink_slab = _sample_slab_mip(ink_client, np_pts, np_val, np_nrm, slab_vox, level=LEVEL)
                saved_npz[f"{rid}__{arm_name}__native_ct"] = _pack_u8(nat_ct)
                saved_npz[f"{rid}__{arm_name}__native_ink"] = _pack_u8(nat_ink)
                saved_npz[f"{rid}__{arm_name}__native_ink_slab"] = _pack_u8(nat_ink_slab)
                saved_npz[f"{rid}__{arm_name}__native_valid"] = np_val.astype(np.uint8)

        pub_xyz, pub_val, pub_nrm, gt_ink, gt_sup = _crop_mesh_and_labels(reg)
        ink_pub = _sample_sparse_trilinear(ink_client, pub_xyz, pub_val, level=LEVEL)
        ink_pub_slab = _sample_slab_mip(ink_client, pub_xyz, pub_val, pub_nrm, RECTO_SLAB_OFFSETS_VOX, level=LEVEL)
        ct_pub = _sample_sparse_trilinear(ct_client, pub_xyz, pub_val, level=LEVEL)
        native_ct_means["published_human_mesh"] = float(np.nanmean(ct_pub)) if np.isfinite(ct_pub).any() else 0.0

        ref_thr = _best_f05_thr(gt_ink[gt_sup].astype(int), np.nan_to_num(ink_pub, nan=0.0)[gt_sup] / 255.0)
        ref_thr_slab = _best_f05_thr(gt_ink[gt_sup].astype(int), np.nan_to_num(ink_pub_slab, nan=0.0)[gt_sup] / 255.0)

        saved_npz[f"{rid}__gt_ink"] = gt_ink.astype(np.uint8)
        saved_npz[f"{rid}__gt_sup"] = gt_sup.astype(np.uint8)
        saved_npz[f"{rid}__pub_ct"] = _pack_u8(ct_pub)
        saved_npz[f"{rid}__pub_ink"] = _pack_u8(ink_pub)
        saved_npz[f"{rid}__pub_ink_mip"] = _pack_u8(ink_pub_slab)
        saved_npz[f"{rid}__pub_valid"] = pub_val.astype(np.uint8)

        eval_items = [
            *grown_entries,
            ("published_human_mesh", pub_xyz, pub_val, pub_nrm, RECTO_SLAB_OFFSETS_VOX, 0.0, {}, 10.0 if reg["mesh_stride"] == 2 else 5.0),
        ]
        for arm, pts_raw, val_raw, _nrm_raw, slab_vox, secs, diag, nat_step in eval_items:
            if arm == "published_human_mesh":
                proj_xyz, cov, dist_um = pub_xyz, pub_val, np.zeros(pub_val.shape, dtype=np.float64)
                ink_proj, ink_proj_slab, ct_proj = ink_pub, ink_pub_slab, ct_pub
                geom = _native_geometry_metrics(pub_xyz, pub_val, step_vox=nat_step)
                mean_d = 0.0
                med_d = 0.0
            else:
                d_pts, d_val = densified_map[arm]
                proj_xyz, cov, dist_um = _project_grown_onto_eval_grid(
                    d_pts, d_val, pub_xyz, pub_nrm, max_lat_vox=7.0, max_normal_vox=18.75, voxel_um=VOXEL_UM,
                )
                ink_proj = _sample_sparse_trilinear(ink_client, proj_xyz, cov, level=LEVEL)
                ink_proj_slab = _sample_slab_mip(ink_client, proj_xyz, cov, pub_nrm, slab_vox, level=LEVEL)
                ct_proj = _sample_sparse_trilinear(ct_client, proj_xyz, cov, level=LEVEL)
                geom = _native_geometry_metrics(pts_raw, val_raw, step_vox=nat_step)
                mean_d = float(np.nanmean(dist_um[cov & gt_sup])) if (cov & gt_sup).any() else float("nan")
                med_d = float(np.nanmedian(dist_um[cov & gt_sup])) if (cov & gt_sup).any() else float("nan")

            im = _score_ink(ink_proj, cov, gt_ink, gt_sup, ref_thr)
            im_slab = _score_ink(ink_proj_slab, cov, gt_ink, gt_sup, ref_thr_slab)
            slab_fields = {f"slab_{k}": v for k, v in im_slab.items() if k.startswith("ink_")}
            mip_fields = {f"mip_{k}": v for k, v in im_slab.items() if k.startswith("ink_")}

            saved_npz[f"{rid}__{arm}__proj_ct"] = _pack_u8(ct_proj)
            saved_npz[f"{rid}__{arm}__proj_ink"] = _pack_u8(ink_proj)
            saved_npz[f"{rid}__{arm}__proj_ink_mip"] = _pack_u8(ink_proj_slab)
            saved_npz[f"{rid}__{arm}__proj_valid"] = cov.astype(np.uint8)

            row = {
                "window_id": rid,
                "region_id": rid,
                "letters": reg["letters"],
                "segment_id": seg,
                "voxel_um": VOXEL_UM,
                "level": LEVEL,
                "method": arm,
                "seed_l2_xyz": reg["seed_l2_xyz"],
                "zero_human_mesh_used": bool(arm != "published_human_mesh"),
                "eval_densify_step_vox": 3.0 if arm != "published_human_mesh" else None,
                "eval_max_lat_vox": 7.0,
                "eval_max_normal_vox": 18.75,
                "slab_offsets_um": [float(x) for x in (slab_vox * VOXEL_UM)],
                "mean_dist_to_pub_mesh_um": mean_d if math.isfinite(mean_d) else None,
                "median_dist_to_pub_mesh_um": med_d if math.isfinite(med_d) else None,
                "runtime_s": float(secs),
                "ref_f05_thr": ref_thr,
                "ref_f05_thr_slab": ref_thr_slab,
                "ct_mean_native": native_ct_means[arm],
                "autofocus_ply_bias_um": float(diag["ply_bias_um"]) if "ply_bias_um" in diag else None,
                "autofocus_fwhm_um": float(diag["sheet_fwhm_um"]) if "sheet_fwhm_um" in diag else None,
                "fiber_frame_mode_selected": diag.get("fiber_frame_mode_selected") if isinstance(diag, dict) else None,
                "l1_native_jacobian_flips": int(ref_jac_flips) if arm == "v4_l1_refined_1click" else None,
                **im,
                **slab_fields,
                **mip_fields,
                **geom,
            }
            rows_by_arm[arm].append(row)
            _log(
                f"  [L2] {arm:29s}: cov={im['coverage_on_supervised']:.3f} "
                f"PR={im['ink_pr_auc_full']:.3f} (slab {im_slab['ink_pr_auc_full']:.3f}) "
                f"Dice={im['ink_dice_f1']:.3f} (slab {im_slab['ink_dice_f1']:.3f}) "
                f"str={im['ink_on_stroke']:4.1f} (slab {im_slab['ink_on_stroke']:4.1f}) "
                f"d={mean_d if math.isfinite(mean_d) else -1:5.1f}um "
                f"j={geom['long_edges']:4d} f={geom['flipped_triangles']:3d} "
                f"sde95={geom['sde_auto_p95']:.2f} t={secs:.1f}s"
            )

        # L1 (4.80 um/vox) exact-slice evaluation & snapshot export
        pub_l1_xyz = map_coords_coarse_to_fine(pub_xyz, 2.0, align_centers=True)
        pub_l1_nrm = compute_smooth_normals(pub_l1_xyz, pub_val, sigma_cells=2.0)
        ink_pub_l1 = _sample_sparse_trilinear_banded(ink_client, pub_l1_xyz, pub_val, level=L1_LEVEL, workers=6, band_rows=48)
        ref_thr_l1 = _best_f05_thr(gt_ink[gt_sup].astype(int), np.nan_to_num(ink_pub_l1, nan=0.0)[gt_sup] / 255.0)
        l1_slice_pack: dict[str, np.ndarray] = {
            "gt_ink": gt_ink.astype(np.uint8),
            "gt_sup": gt_sup.astype(np.uint8),
            "pub_valid": pub_val.astype(np.uint8),
            "pub_ink_l1": _pack_u8(ink_pub_l1),
        }

        l1_arms = [
            ("streamline_1click", map_coords_coarse_to_fine(b_pts64, 2.0, align_centers=True), b_val, step_vox * 2.0, t_base, {}, None),
            ("v2_wavefront_autofocus_1click", map_coords_coarse_to_fine(af_pts64, 2.0, align_centers=True), af_val, step_vox * 2.0, t_af, af_diag, _count_jacobian_flips(af_pts64, af_val, af_nrm.astype(np.float64))),
            ("v4_l1_refined_1click", v4_l164, v4_val, step_vox, t_ref, ref_diag, ref_jac_flips),
            ("published_human_mesh", pub_l1_xyz, pub_val, 20.0 if reg["mesh_stride"] == 2 else 10.0, 0.0, {}, 0),
        ]
        for arm_l1, pts_l1, val_l1, step_l1, secs_l1, diag_l1, jac_l1 in l1_arms:
            if arm_l1 == "published_human_mesh":
                cov_l1 = pub_val
                ink_l1 = ink_pub_l1
                geom_l1 = _native_geometry_metrics(pub_l1_xyz, pub_val, step_vox=step_l1)
                mean_d_l1 = 0.0
                med_d_l1 = 0.0
            else:
                d_pts_l1, d_val_l1, _ = densify_grid(pts_l1, target_step_vox=6.0, valid=val_l1)
                proj_l1, cov_l1, dist_l1 = _project_grown_onto_eval_grid(
                    d_pts_l1, d_val_l1, pub_l1_xyz, pub_l1_nrm, max_lat_vox=14.0, max_normal_vox=37.5, voxel_um=L1_VOXEL_UM,
                )
                ink_l1 = _sample_sparse_trilinear_banded(ink_client, proj_l1, cov_l1, level=L1_LEVEL, workers=6, band_rows=48)
                geom_l1 = _native_geometry_metrics(pts_l1, val_l1, step_vox=step_l1)
                mean_d_l1 = float(np.nanmean(dist_l1[cov_l1 & gt_sup])) if (cov_l1 & gt_sup).any() else float("nan")
                med_d_l1 = float(np.nanmedian(dist_l1[cov_l1 & gt_sup])) if (cov_l1 & gt_sup).any() else float("nan")
                l1_slice_pack[f"{arm_l1}__ink_l1"] = _pack_u8(ink_l1)
                l1_slice_pack[f"{arm_l1}__valid"] = cov_l1.astype(np.uint8)
                del d_pts_l1, d_val_l1, proj_l1, dist_l1

            im_l1 = _score_ink(ink_l1, cov_l1, gt_ink, gt_sup, ref_thr_l1)
            row_l1 = {
                "window_id": rid,
                "region_id": rid,
                "letters": reg["letters"],
                "segment_id": seg,
                "voxel_um": L1_VOXEL_UM,
                "level": L1_LEVEL,
                "method": arm_l1,
                "zero_human_mesh_used": bool(arm_l1 != "published_human_mesh"),
                "ref_f05_thr_l1": ref_thr_l1,
                "mean_dist_to_pub_mesh_um": mean_d_l1 if math.isfinite(mean_d_l1) else None,
                "median_dist_to_pub_mesh_um": med_d_l1 if math.isfinite(med_d_l1) else None,
                "runtime_s": float(secs_l1),
                "jacobian_flips": int(jac_l1) if jac_l1 is not None else None,
                "fiber_frame_mode_selected": diag_l1.get("fiber_frame_mode_selected") if isinstance(diag_l1, dict) else None,
                "auto_probe_coherence": float(diag_l1["auto_probe_coherence"]) if isinstance(diag_l1, dict) and diag_l1.get("auto_probe_coherence") is not None else None,
                "auto_probe_tilt_deg": float(diag_l1["auto_probe_tilt_deg"]) if isinstance(diag_l1, dict) and diag_l1.get("auto_probe_tilt_deg") is not None else None,
                "solver_peak_rss_mb": solver_peak_rss_mb,
                "eval_peak_rss_mb": _peak_rss_mb(),
                "peak_rss_mb": _peak_rss_mb(),
                **im_l1,
                **geom_l1,
            }
            l1_rows_by_arm[arm_l1].append(row_l1)
            _log(
                f"  [L1] {arm_l1:29s}: cov={im_l1['coverage_on_supervised']:.3f} "
                f"PR={im_l1['ink_pr_auc_full']:.3f} Dice={im_l1['ink_dice_f1']:.3f} "
                f"IoU={im_l1['ink_iou']:.3f} str={im_l1['ink_on_stroke']:4.1f} "
                f"j={geom_l1['long_edges']} f={geom_l1['flipped_triangles']} jac={jac_l1}"
            )

        np.savez_compressed(L1_OUTPUTS_DIR / f"{rid}_l1_slices.npz", **l1_slice_pack)
        del densified_map, l1_slice_pack, ct_client, ink_client
        gc.collect()

    eval_peak_rss_mb = _peak_rss_mb()

    agg = {}
    for arm in ARMS:
        rlist = rows_by_arm[arm]
        (RESULTS_DIR / f"oneclick_greek_{arm}.json").write_text(json.dumps(rlist, indent=2) + "\n", encoding="utf-8")
        agg[arm] = {
            "n_regions": len(rlist),
            "coverage_on_supervised_mean": float(np.mean([r["coverage_on_supervised"] for r in rlist])),
            "ink_pr_auc_full_mean": float(np.mean([r["ink_pr_auc_full"] for r in rlist])),
            "ink_roc_auc_full_mean": float(np.mean([r["ink_roc_auc_full"] for r in rlist])),
            "ink_dice_f1_mean": float(np.mean([r["ink_dice_f1"] for r in rlist])),
            "ink_iou_mean": float(np.mean([r["ink_iou"] for r in rlist])),
            "ink_on_stroke_mean": float(np.mean([r["ink_on_stroke"] for r in rlist])),
            "slab_ink_pr_auc_full_mean": float(np.mean([r["slab_ink_pr_auc_full"] for r in rlist])),
            "slab_ink_roc_auc_full_mean": float(np.mean([r["slab_ink_roc_auc_full"] for r in rlist])),
            "slab_ink_dice_f1_mean": float(np.mean([r["slab_ink_dice_f1"] for r in rlist])),
            "slab_ink_iou_mean": float(np.mean([r["slab_ink_iou"] for r in rlist])),
            "slab_ink_on_stroke_mean": float(np.mean([r["slab_ink_on_stroke"] for r in rlist])),
            "mip_ink_pr_auc_full_mean": float(np.mean([r["mip_ink_pr_auc_full"] for r in rlist])),
            "mip_ink_dice_f1_mean": float(np.mean([r["mip_ink_dice_f1"] for r in rlist])),
            "ct_mean_native_mean": float(np.mean([r["ct_mean_native"] for r in rlist])),
            "mean_dist_to_pub_mesh_um_mean": float(np.nanmean([r["mean_dist_to_pub_mesh_um"] for r in rlist])),
            "long_edges_total": int(sum(r["long_edges"] for r in rlist)),
            "flipped_triangles_total": int(sum(r["flipped_triangles"] for r in rlist)),
            "sde_auto_p95_mean": float(np.nanmean([r["sde_auto_p95"] for r in rlist])),
            "runtime_s_mean": float(np.mean([r["runtime_s"] for r in rlist])),
            "runtime_s_total": float(sum(r["runtime_s"] for r in rlist)),
        }

    npz_path = RESULTS_DIR / "oneclick_greek_arrays.npz"
    np.savez_compressed(npz_path, **saved_npz)

    l1_agg: dict[str, Any] = {}
    for arm_l1, rlist in l1_rows_by_arm.items():
        (RESULTS_DIR / f"oneclick_greek_l1_{arm_l1}.json").write_text(json.dumps(rlist, indent=2) + "\n", encoding="utf-8")
        l1_agg[arm_l1] = {
            "n_regions": len(rlist),
            "coverage_on_supervised_mean": float(np.mean([r["coverage_on_supervised"] for r in rlist])),
            "ink_pr_auc_full_mean": float(np.mean([r["ink_pr_auc_full"] for r in rlist])),
            "ink_roc_auc_full_mean": float(np.mean([r["ink_roc_auc_full"] for r in rlist])),
            "ink_dice_f1_mean": float(np.mean([r["ink_dice_f1"] for r in rlist])),
            "ink_iou_mean": float(np.mean([r["ink_iou"] for r in rlist])),
            "ink_on_stroke_mean": float(np.mean([r["ink_on_stroke"] for r in rlist])),
            "mean_dist_to_pub_mesh_um_mean": float(np.nanmean([r["mean_dist_to_pub_mesh_um"] for r in rlist])),
            "long_edges_total": int(sum(r["long_edges"] for r in rlist)),
            "flipped_triangles_total": int(sum(r["flipped_triangles"] for r in rlist)),
            "jacobian_flips_total": int(sum(int(r["jacobian_flips"] or 0) for r in rlist)),
            "runtime_s_mean": float(np.mean([r["runtime_s"] for r in rlist])),
            "runtime_s_total": float(sum(r["runtime_s"] for r in rlist)),
        }

    l1_summary = {
        "benchmark": "oneclick_greek_v4_l1_refined_phercparis4",
        "recto_snap_version": "4.0.0",
        "scroll": "PHercParis4",
        "volume_id": "20260411134726",
        "level": L1_LEVEL,
        "voxel_um": L1_VOXEL_UM,
        "refine_config": {
            "fiber_frame_mode": "auto",
            "upsample_factor": 2,
            "max_cache_mb": 768.0,
            "align_centers": True,
            "enable_dp_snap": True,
            "enable_autofocus": True,
        },
        "eval_projection_l1": {"densify_step_vox": 6.0, "max_lat_vox": 14.0, "max_normal_vox": 37.5},
        "solver_peak_rss_mb": solver_peak_rss_mb,
        "eval_peak_rss_mb": eval_peak_rss_mb,
        "peak_rss_mb": eval_peak_rss_mb,
        "slices_dir": str(L1_OUTPUTS_DIR.relative_to(TRACK_ROOT)),
        "aggregate_l1_exact_slice": l1_agg,
        "aggregate_l2_paired": {k: agg[k] for k in ("streamline_1click", "v2_wavefront_autofocus_1click", "v4_l1_refined_1click", "published_human_mesh")},
        "per_region_l1": l1_rows_by_arm,
    }
    (RESULTS_DIR / "oneclick_greek_v4_l1_refined.json").write_text(json.dumps(l1_summary, indent=2) + "\n", encoding="utf-8")

    summary = {
        "benchmark": "oneclick_greek_ink_phercparis4_L2_v4",
        "recto_snap_version": "4.0.0",
        "scroll": "PHercParis4",
        "volume_id": "20260411134726",
        "level": LEVEL,
        "voxel_um": VOXEL_UM,
        "recto_slab_offsets_um": RECTO_SLAB_OFFSETS_UM.tolist(),
        "eval_projection": {"densify_step_vox": 3.0, "max_lat_vox": 7.0, "max_normal_vox": 18.75},
        "regions": REGIONS,
        "tifxyz_outputs": tifxyz_check,
        "aggregate": agg,
        "aggregate_l1_exact_slice": l1_agg,
        "l1_summary_file": "oneclick_greek_v4_l1_refined.json",
        "solver_peak_rss_mb": solver_peak_rss_mb,
        "eval_peak_rss_mb": eval_peak_rss_mb,
        "peak_rss_mb": eval_peak_rss_mb,
        "arrays_file": npz_path.name,
        "arrays_size_mb": float(npz_path.stat().st_size / 1e6),
        "leakage_guarantee": "streamline_1click, v1_cartesian_1click, v2_wavefront_1click, v2_wavefront_autofocus_1click, and v4_l1_refined_1click receive ONLY (seed_x, seed_y, seed_z) and raw CT Zarr; human mesh & ink-3d/inklabels are used strictly post-hoc for evaluation.",
    }
    (RESULTS_DIR / "oneclick_greek_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    (RESULTS_DIR / "oneclick_greek_bench.log").write_text("\n".join(log_lines) + "\n", encoding="utf-8")

    # Remove obsolete v3 L1 refined summary JSON once v4 replaces it
    obsolete_v3 = RESULTS_DIR / "oneclick_greek_v3_l1_refined.json"
    if obsolete_v3.exists():
        obsolete_v3.unlink()
        _log(f"Removed obsolete {obsolete_v3.name}")

    _log(
        f"\nSaved {npz_path.name} ({summary['arrays_size_mb']:.2f} MB), oneclick_greek_summary.json, "
        f"and oneclick_greek_v4_l1_refined.json (solver_rss={solver_peak_rss_mb:.1f} MB, eval_rss={eval_peak_rss_mb:.1f} MB)"
    )
    return summary


if __name__ == "__main__":
    run_benchmark()
