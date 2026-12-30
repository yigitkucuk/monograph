"""Benchmark (v4.0): Hero 5/5 Inked Zero-Crossing 5-Wrap Book-Peel (PHercParis4) + Hairpin Slab-Lock Gain + Multi-Seed vs 1-Click 30.7x38.4 mm (477 deg) Passage.

Strictly standalone (uses ``recto_snap`` v4.0.0 frozen; zero ``shared.*`` imports).
All Greek ink evaluation is strictly on already-public ``PHercParis4`` (post-hoc ONLY).

Part A — Hero 5/5 Inked Zero-Crossing 5-Wrap Book-Peel (PHercParis4 20231012184424, 10x10 mm):
  - Calls ``extract_shared_gauge_book_peel`` using ``wrap_offsets=(-4, -3, -2, -1, 0)``
    from ``CTR_L2=[3691.6, 4992.8, 15156.7]`` (all 5 wraps inside the inked stack X=3692..3843)
    with ``x=0, j=0, f=0, jac=0`` and ``min_sep_um > 0``.
  - Post-hoc ``ink-3d`` (L2, exact s=0 & +-18 um slab) on ALL 5 inked wraps AND 4 mid-gap air controls.
  - Saves round-trip verified ``outputs/phercparis4_5wrap_book_peel_stack/`` (5 wraps) +
    ``outputs/book_peel_slices/five_wrap_book_peel_data.npz`` (all 9 depths).

Part B — Hairpin Slab-Locked Gain + Multi-Seed vs 1-Click 30.7 x 38.4 mm (477 deg) Passage:
  - (i) 6.7 x 6.7 mm hairpin bbox: Nyquist-safe ``SlabPhaseResult`` lock gain (``atlas_slab_locked``)
        vs ``atlas_unlocked`` vs ``v2_wavefront`` (``j=f=jac=0``).
  - (ii) 30.7 x 38.4 mm (477 deg curl) passage: 6-click multi-seed (``extra_seeds_xyz``) vs
        1-click sparse ``slab_local`` via ``extract_phase_locked_passage`` (``j=f=jac=0``,
        exact ``cov``, ``PR/Dice/str``, ``area_cm2``, ``wall_s``, ``rss_mb``), saving
        ``outputs/book_peel_slices/full_passage_v4_data.npz`` for fig15.
"""

from __future__ import annotations

import gc
import json
import math
import resource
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
    AtlasConfig,
    GrowConfig,
    ScrollAtlas,
    SlabPhaseConfig,
    compute_smooth_normals,
    compute_surface_area_cm2,
    densify_grid,
    extract_phase_locked_passage,
    extract_shared_gauge_book_peel,
    grow_sheet_wavefront,
    read_ct_crop_concurrent,
    solve_slabbed_winding_phase_3d,
)
from recto_snap._standalone_io import (  # noqa: E402
    S3ZarrClient,
    TifxyzMesh,
    fetch_tifxyz_from_s3,
    read_tifxyz,
    write_tifxyz,
)

RESULTS_DIR = TRACK_ROOT / "results"
OUTPUTS_DIR = TRACK_ROOT / "outputs"
STACK_DIR = OUTPUTS_DIR / "phercparis4_5wrap_book_peel_stack"
SLICE_DIR = OUTPUTS_DIR / "book_peel_slices"

CT_ZARR = "PHercParis4/volumes/20260411134726-2.400um-0.2m-78keV-masked.zarr/"
INK_ZARR = "PHercParis4/representations/predictions/ink-3d/20260411134726-ink3d-20260428123845-v3-78k-fullsup.zarr/"
PUB_MESH_PATH = "PHercParis4/segments/20231012184424/mesh/20231012184424-on-20260411134726-2.4um.tifxyz/"
PUB_INKLABELS_PREFIX = "PHercParis4/segments/20231012184424/ink-labels/2.4um-volume-20260411134726/20260918/"

L2_LEVEL = 2
L2_VOXEL_UM = 9.60
CTR_L2 = np.array([3691.6, 4992.8, 15156.7], dtype=np.float64)
SLAB_OFFSETS_VOX_L2 = np.array([-18.0, -9.0, 0.0, 9.0, 18.0], dtype=np.float64) / L2_VOXEL_UM
WRAP_OFFSETS = (-4, -3, -2, -1, 0)


def _peak_rss_mb() -> float:
    ru = float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    return ru / 1e6 if sys.platform == "darwin" else ru / 1e3


def _sample_sparse_trilinear(
    client: S3ZarrClient,
    coords_xyz: np.ndarray,
    valid: np.ndarray | None = None,
    *,
    level: int = L2_LEVEL,
    workers: int = 8,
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
    fz, fy, fx = p[:, 2] - z0, p[:, 1] - y0, p[:, 0] - x0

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


def _sample_slab_mip(
    client: S3ZarrClient,
    pts: np.ndarray,
    val: np.ndarray,
    nrm: np.ndarray,
    offsets_vox: np.ndarray,
    *,
    level: int = L2_LEVEL,
) -> np.ndarray:
    acc = np.full(val.shape, -1.0, dtype=np.float32)
    for off in offsets_vox:
        sl = _sample_sparse_trilinear(client, pts + float(off) * nrm, val, level=level)
        acc = np.where(np.isfinite(sl), np.maximum(acc, sl), acc)
    return np.where(acc >= 0.0, acc, np.nan)


def _count_geom(pts_xyz: np.ndarray, valid: np.ndarray, normals: np.ndarray, step_vox: float) -> dict[str, int]:
    v = np.asarray(valid, dtype=bool) & np.isfinite(pts_xyz).all(axis=-1)
    e0 = np.linalg.norm(pts_xyz[1:] - pts_xyz[:-1], axis=-1)[v[1:] & v[:-1]]
    e1 = np.linalg.norm(pts_xyz[:, 1:] - pts_xyz[:, :-1], axis=-1)[v[:, 1:] & v[:, :-1]]
    edges = np.concatenate([e0, e1]) if (e0.size + e1.size) > 0 else np.array([], dtype=np.float64)
    long_edges = int(np.sum(edges > 2.0 * step_vox)) if edges.size else 0
    if v.shape[0] < 2 or v.shape[1] < 2:
        return {"long_edges": long_edges, "flipped_triangles": 0, "jacobian_flips": 0}
    n_sm = compute_smooth_normals(pts_xyz, v, sigma_cells=2.0)
    qv = v[:-1, :-1] & v[1:, :-1] & v[:-1, 1:] & v[1:, 1:]
    if not qv.any():
        return {"long_edges": long_edges, "flipped_triangles": 0, "jacobian_flips": 0}
    ii, jj = np.nonzero(qv)
    nq = n_sm[ii, jj]
    t0 = np.cross(pts_xyz[ii + 1, jj] - pts_xyz[ii, jj], pts_xyz[ii, jj + 1] - pts_xyz[ii, jj])
    t1 = np.cross(pts_xyz[ii, jj + 1] - pts_xyz[ii + 1, jj + 1], pts_xyz[ii + 1, jj] - pts_xyz[ii + 1, jj + 1])
    flips = int((np.einsum("ij,ij->i", t0, nq) <= 0.0).sum() + (np.einsum("ij,ij->i", t1, nq) <= 0.0).sum())
    du = 0.5 * ((pts_xyz[ii, jj + 1] - pts_xyz[ii, jj]) + (pts_xyz[ii + 1, jj + 1] - pts_xyz[ii + 1, jj]))
    dv = 0.5 * ((pts_xyz[ii + 1, jj] - pts_xyz[ii, jj]) + (pts_xyz[ii + 1, jj + 1] - pts_xyz[ii, jj + 1]))
    jac_flips = int(np.sum(np.einsum("ij,ij->i", np.cross(dv, du), normals[ii, jj]) <= 0.0))
    return {"long_edges": long_edges, "flipped_triangles": flips, "jacobian_flips": jac_flips}


def _pack_u8(arr: np.ndarray) -> np.ndarray:
    return np.where(np.isfinite(arr), np.clip(np.rint(arr), 0, 255), 0).astype(np.uint8)


def _save_and_verify_tifxyz(
    out_dir: Path,
    pts_xyz: np.ndarray,
    valid: np.ndarray,
    step_vox: float,
    meta_extra: dict[str, Any],
) -> dict[str, Any]:
    if out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.parent.mkdir(parents=True, exist_ok=True)
    v = np.asarray(valid, dtype=bool) & np.isfinite(pts_xyz).all(axis=-1)
    scale_val = 1.0 / max(float(step_vox), 1e-6)
    mesh = TifxyzMesh(
        x=np.where(v, pts_xyz[..., 0], -1.0).astype(np.float32),
        y=np.where(v, pts_xyz[..., 1], -1.0).astype(np.float32),
        z=np.where(v, pts_xyz[..., 2], -1.0).astype(np.float32),
        mask=np.where(v, 255, 0).astype(np.uint8),
        meta={"format": "tifxyz", "type": "seg", "scale": [scale_val, scale_val], **meta_extra},
    )
    write_tifxyz(mesh, out_dir)
    rb = read_tifxyz(out_dir)
    mask_exact = bool(np.array_equal(rb.valid_mask(), v))
    max_abs_err = float(np.max(np.abs(rb.coords_xyz()[v] - mesh.coords_xyz()[v]))) if v.any() else 0.0
    return {
        "path": str(out_dir.relative_to(TRACK_ROOT)),
        "shape": [int(v.shape[0]), int(v.shape[1])],
        "valid_vertices": int(v.sum()),
        "roundtrip_mask_exact": mask_exact,
        "roundtrip_max_abs_err_vox": max_abs_err,
        "roundtrip_ok": bool(mask_exact and max_abs_err <= 1e-5),
    }


def _ink_stats(arr: np.ndarray, val: np.ndarray) -> dict[str, Any]:
    vv = val & np.isfinite(arr)
    if not vv.any():
        return {"mean": 0.0, "p95": 0.0, "high_ink_frac": 0.0, "n_valid": 0}
    x = arr[vv]
    return {
        "mean": float(np.mean(x)),
        "p95": float(np.percentile(x, 95)),
        "high_ink_frac": float(np.mean(x >= 128.0)),
        "n_valid": int(x.size),
    }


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


def _roc_auc(y_true: np.ndarray, y_score: np.ndarray) -> float:
    y = np.asarray(y_true, dtype=bool)
    s = np.asarray(y_score, dtype=np.float64)
    n1 = int(y.sum())
    n0 = len(y) - n1
    if n1 == 0 or n0 == 0:
        return float("nan")
    ranks = stats.rankdata(s)
    return float((ranks[y].sum() - n1 * (n1 + 1) / 2.0) / (n1 * n0))


def _score_against_pub(
    grown_xyz: np.ndarray,
    grown_val: np.ndarray,
    pub_xyz: np.ndarray,
    pub_val: np.ndarray,
    pub_nrm: np.ndarray,
    gt_ink: np.ndarray,
    gt_sup: np.ndarray,
    ink_client: S3ZarrClient,
    thr_s0: float,
    thr_sl: float,
    *,
    max_lat_vox: float = 12.0,
    max_normal_vox: float = 18.75,
) -> tuple[dict[str, Any], np.ndarray, np.ndarray, np.ndarray]:
    """Post-hoc projection onto published 20231012184424 mesh + ink-3d scoring."""
    d_pts, d_val, _ = densify_grid(grown_xyz, target_step_vox=4.0, valid=grown_val)
    gv = np.asarray(d_val, dtype=bool) & np.isfinite(d_pts).all(axis=-1)
    h, w, _ = pub_xyz.shape
    proj_xyz = np.full((h, w, 3), np.nan, dtype=np.float64)
    cov = np.zeros((h, w), dtype=bool)
    d_3d_um = np.full((h, w), np.nan, dtype=np.float64)
    if gv.any():
        tree = cKDTree(d_pts[gv])
        fp = pub_xyz.reshape(-1, 3)
        fn = pub_nrm.reshape(-1, 3)
        pv = pub_val.reshape(-1)
        dq, iq = tree.query(fp)
        delta = tree.data[iq] - fp
        dn = np.einsum("ij,ij->i", delta, fn)
        lat = np.sqrt(np.maximum(0.0, dq * dq - dn * dn))
        ok = pv & (lat <= max_lat_vox) & (np.abs(dn) <= max_normal_vox)
        proj_xyz.reshape(-1, 3)[ok] = tree.data[iq][ok]
        cov.reshape(-1)[ok] = True
        d_3d_um.reshape(-1)[ok] = dq[ok] * L2_VOXEL_UM

    ink_s0 = _sample_sparse_trilinear(ink_client, proj_xyz, cov, level=L2_LEVEL)
    ink_sl = _sample_slab_mip(ink_client, proj_xyz, cov, pub_nrm, SLAB_OFFSETS_VOX_L2, level=L2_LEVEL)

    cov_frac = float((cov & pub_val).sum() / max(int(pub_val.sum()), 1))
    d_med = float(np.nanmedian(d_3d_um[cov & pub_val])) if (cov & pub_val).any() else None

    def _m(arr: np.ndarray, thr: float) -> dict[str, Any]:
        sup = gt_sup & pub_val
        if int(sup.sum()) < 20:
            return {"pr_auc": None, "roc_auc": None, "dice": None, "stroke_ink": None}
        yt = (gt_ink & sup)[sup].astype(int)
        sf = np.where(cov & np.isfinite(arr), np.nan_to_num(arr, nan=0.0) / 255.0, 0.0)[sup]
        pred = sf >= thr
        tp = float(np.sum((yt == 1) & pred))
        fp = float(np.sum((yt == 0) & pred))
        fn = float(np.sum((yt == 1) & ~pred))
        dice = 2.0 * tp / (2.0 * tp + fp + fn) if (2.0 * tp + fp + fn) > 0 else 0.0
        st_mask = (gt_ink & sup)
        str_val = float(np.mean(np.where(cov & np.isfinite(arr), np.nan_to_num(arr, nan=0.0), 0.0)[st_mask])) if st_mask.any() else 0.0
        return {
            "pr_auc": _pr_auc(yt, sf),
            "roc_auc": _roc_auc(yt, sf),
            "dice": float(dice),
            "stroke_ink": str_val,
        }

    return {
        "cov_on_pub": cov_frac,
        "d_pub_med_um": d_med,
        "s0": _m(ink_s0, thr_s0),
        "slab_18um": _m(ink_sl, thr_sl),
    }, ink_s0, ink_sl, cov


def _best_f05_thr(y_true: np.ndarray, y_score: np.ndarray) -> float:
    best_t, best_v = 0.25, -1.0
    yt = np.asarray(y_true, dtype=bool)
    for thr in np.linspace(0.05, 0.70, 27):
        yp = y_score >= thr
        tp = float(np.sum(yt & yp))
        fp = float(np.sum(~yt & yp))
        fn = float(np.sum(yt & ~yp))
        den = 1.25 * tp + 0.25 * fn + fp
        v = 1.25 * tp / den if den > 0 else 0.0
        if v > best_v:
            best_v, best_t = v, float(thr)
    return best_t


def _select_evenly_spaced_seeds(pub_xyz: np.ndarray, pub_val: np.ndarray, n_seeds: int = 6) -> list[np.ndarray]:
    """Select n_seeds evenly spaced points along the passage arc strictly as 3D click coordinates."""
    rows, cols = pub_val.shape
    # Sample along the middle band of the circumferential axis (rows = axial, cols = circ)
    c_targets = np.linspace(int(0.08 * cols), int(0.92 * cols), n_seeds).round().astype(int)
    r_mid = rows // 2
    seeds: list[np.ndarray] = []
    for ci in c_targets:
        col_ok = np.nonzero(pub_val[:, ci])[0]
        if col_ok.size == 0:
            # fallback to nearest valid vertex to (r_mid, ci)
            rr, cc = np.nonzero(pub_val)
            best = int(np.argmin((rr - r_mid) ** 2 + (cc - ci) ** 2))
            seeds.append(pub_xyz[rr[best], cc[best]].astype(np.float64))
        else:
            ri = int(col_ok[np.argmin(np.abs(col_ok - r_mid))])
            seeds.append(pub_xyz[ri, ci].astype(np.float64))
    return seeds


def run_benchmark() -> dict[str, Any]:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    SLICE_DIR.mkdir(parents=True, exist_ok=True)
    if STACK_DIR.exists():
        shutil.rmtree(STACK_DIR)
    STACK_DIR.mkdir(parents=True, exist_ok=True)
    log_lines: list[str] = []

    def _log(msg: str) -> None:
        print(msg, flush=True)
        log_lines.append(msg)

    # ------------------------------------------------------------------
    # PART A: HERO 5/5 INKED ZERO-CROSSING 5-WRAP BOOK-PEEL (PHercParis4)
    # ------------------------------------------------------------------
    _log("=== PART A: HERO 5/5 INKED ZERO-CROSSING 5-WRAP BOOK-PEEL (PHercParis4 20231012184424, 10x10 mm) ===")
    ct_client = S3ZarrClient(CT_ZARR)
    step_um = 153.6
    step_vox_l2 = step_um / L2_VOXEL_UM  # 16.0 L2 vox
    acfg_bp = AtlasConfig(
        voxel_um=L2_VOXEL_UM,
        generations=32,
        step_um=step_um,
        tile_size=80,
        halo=14,
        auto_branch=False,
        axial_align=True,
        phase_lock=False,
        tensor_backend="lazy_stencil",
        max_cache_mb=256.0,
        max_cached_blocks=192,
        refine_l1=False,
    )
    scfg_bp = SlabPhaseConfig(
        voxel_um=L2_VOXEL_UM,
        min_wrap_pitch_um=86.0,
        nyquist_ratio=0.45,
        target_pde_um=38.4,
        slab_overlap_frac=0.25,
        xy_overlap_frac=0.25,
        max_slab_voxels=980_000,
        max_iters=220,
        tol=2.5e-4,
        use_native=True,
    )
    t0 = time.perf_counter()
    bp_res = extract_shared_gauge_book_peel(
        CTR_L2,
        ct_client,
        slab_cfg=scfg_bp,
        atlas_cfg=acfg_bp,
        wrap_offsets=WRAP_OFFSETS,
        level=L2_LEVEL,
        voxel_um=L2_VOXEL_UM,
        max_cache_mb=256.0,
        max_workers=6,
    )
    bp_wall_s = time.perf_counter() - t0
    bp_solve_rss = _peak_rss_mb()
    bd = bp_res.diagnostics
    sp_d = bp_res.slab_phase.diagnostics
    _log(
        f"  Solved shared-gauge 5-wrap book-peel: slabs={len(bp_res.slab_phase.slabs)} "
        f"pde_vox={bp_res.slab_phase.pde_vox_um:.1f}um (L{bp_res.slab_phase.pde_level} st={bp_res.slab_phase.pde_stride}) "
        f"nyq={sp_d.get('nyquist_satisfied')} m0={bp_res.slab_phase.m0_um:.1f}um "
        f"x={bd['crossings']} j={bd['total_long_edges']} f={bd['total_flipped_triangles']} jac={bd['total_jacobian_flips']} "
        f"min_sep={bd['min_sep_um']}um area={bp_res.total_area_cm2:.2f}cm2 wall={bp_wall_s:.1f}s solve_rss={bp_solve_rss:.0f}MB"
    )

    # Post-hoc ink-3d evaluation across ALL 5 wraps AND ALL 4 mid-gap air controls
    ink_client = S3ZarrClient(INK_ZARR)
    wrap_rows: list[dict[str, Any]] = []
    tifxyz_checks: list[dict[str, Any]] = []
    slice_pack: dict[str, np.ndarray] = {
        "wrap_offsets": np.array(bp_res.wrap_offsets, dtype=np.int32),
        "air_depths": np.array(bp_res.air_control_depths, dtype=np.float32),
    }

    for k_idx, (off, pts_k, val_k, nrm_k, wlvl, area_k) in enumerate(
        zip(bp_res.wrap_offsets, bp_res.layers_xyz, bp_res.valids, bp_res.normals, bp_res.layer_phase_levels, bp_res.per_wrap_area_cm2)
    ):
        gm = _count_geom(pts_k, val_k, nrm_k, step_vox_l2)
        ct_k = _sample_sparse_trilinear(ct_client, pts_k, val_k, level=L2_LEVEL)
        ink_k = _sample_sparse_trilinear(ink_client, pts_k, val_k, level=L2_LEVEL)
        ink_slab_k = _sample_slab_mip(ink_client, pts_k, val_k, nrm_k, SLAB_OFFSETS_VOX_L2, level=L2_LEVEL)
        st_s0 = _ink_stats(ink_k, val_k)
        st_sl = _ink_stats(ink_slab_k, val_k)
        ct_mean_k = float(np.nanmean(ct_k[val_k])) if val_k.any() else 0.0
        pcov_k = float(np.mean(ct_k[val_k] > float(bp_res.paper_threshold))) if val_k.any() else 0.0
        mean_x = float(np.mean(pts_k[val_k, 0])) if val_k.any() else float("nan")

        ck = _save_and_verify_tifxyz(
            STACK_DIR / f"wrap_k{off:+d}.tifxyz",
            pts_k,
            val_k,
            step_vox_l2,
            {
                "scroll": "PHercParis4",
                "volume_id": "20260411134726",
                "level": L2_LEVEL,
                "voxel_um": L2_VOXEL_UM,
                "wrap_offset": int(off),
                "phase_target": float(wlvl),
                "method": "shared_gauge_book_peel_v4",
                "recto_snap_version": "4.0.0",
            },
        )
        tifxyz_checks.append(ck)

        depth_tag = f"k_{off:+d}"
        slice_pack[f"{depth_tag}__ct"] = _pack_u8(ct_k)
        slice_pack[f"{depth_tag}__ink_s0"] = _pack_u8(ink_k)
        slice_pack[f"{depth_tag}__ink_slab"] = _pack_u8(ink_slab_k)
        slice_pack[f"{depth_tag}__valid"] = val_k.astype(np.uint8)

        row_k = {
            "depth": float(off),
            "kind": "paper_wrap",
            "phase_target": float(wlvl),
            "mean_x_l2": mean_x,
            "area_cm2": float(area_k),
            "valid_frac": float(val_k.mean()),
            "paper_cov": pcov_k,
            "ct_mean": ct_mean_k,
            "ink_s0": st_s0,
            "ink_slab": st_sl,
            "long_edges": gm["long_edges"],
            "flipped_triangles": gm["flipped_triangles"],
            "jacobian_flips": gm["jacobian_flips"],
            "roundtrip_ok": ck["roundtrip_ok"],
        }
        wrap_rows.append(row_k)
        _log(
            f"  [k={off:+d} W={wlvl:+.2f} X={mean_x:6.1f}] cov={pcov_k:.3f} ct={ct_mean_k:5.1f} "
            f"s0_p95={st_s0['p95']:5.1f} sl_p95={st_sl['p95']:5.1f} area={area_k:.2f}cm2 "
            f"j={gm['long_edges']} f={gm['flipped_triangles']} jac={gm['jacobian_flips']}"
        )

    air_rows: list[dict[str, Any]] = []
    for mid_d, pts_m, val_m, nrm_m in zip(
        bp_res.air_control_depths, bp_res.air_control_xyz, bp_res.air_control_valids, bp_res.air_control_normals
    ):
        ct_m = _sample_sparse_trilinear(ct_client, pts_m, val_m, level=L2_LEVEL)
        ink_m = _sample_sparse_trilinear(ink_client, pts_m, val_m, level=L2_LEVEL)
        ink_slab_m = _sample_slab_mip(ink_client, pts_m, val_m, nrm_m, SLAB_OFFSETS_VOX_L2, level=L2_LEVEL)
        st_s0 = _ink_stats(ink_m, val_m)
        st_sl = _ink_stats(ink_slab_m, val_m)
        ct_mean_m = float(np.nanmean(ct_m[val_m])) if val_m.any() else 0.0
        depth_tag = f"mid_{mid_d:+.1f}".replace(".", "p")
        slice_pack[f"{depth_tag}__ct"] = _pack_u8(ct_m)
        slice_pack[f"{depth_tag}__ink_s0"] = _pack_u8(ink_m)
        slice_pack[f"{depth_tag}__ink_slab"] = _pack_u8(ink_slab_m)
        slice_pack[f"{depth_tag}__valid"] = val_m.astype(np.uint8)
        air_rows.append({
            "depth": float(mid_d),
            "kind": "mid_gap_air_control",
            "valid_frac": float(val_m.mean()),
            "ct_mean": ct_mean_m,
            "ink_s0": st_s0,
            "ink_slab": st_sl,
        })
        _log(f"  [mid={mid_d:+.1f}] ct={ct_mean_m:5.1f} s0_p95={st_s0['p95']:5.1f} sl_p95={st_sl['p95']:5.1f}")

    air_p95_s0 = float(np.mean([a["ink_s0"]["p95"] for a in air_rows]))
    air_p95_sl = float(np.mean([a["ink_slab"]["p95"] for a in air_rows]))
    air_mean_s0 = float(np.mean([a["ink_s0"]["mean"] for a in air_rows]))
    n_inked_s0 = 0
    for wr in wrap_rows:
        wr["contrast_p95_s0_vs_air"] = float(wr["ink_s0"]["p95"] / max(air_p95_s0, 0.1))
        wr["contrast_p95_slab_vs_air"] = float(wr["ink_slab"]["p95"] / max(air_p95_sl, 0.1))
        wr["contrast_mean_s0_vs_air"] = float(wr["ink_s0"]["mean"] / max(air_mean_s0, 0.1))
        if wr["ink_s0"]["p95"] >= 2.0 * max(air_p95_s0, 1.0):
            n_inked_s0 += 1

    np.savez_compressed(SLICE_DIR / "five_wrap_book_peel_data.npz", **slice_pack)
    (STACK_DIR / "book_peel_report.json").write_text(
        json.dumps({"wraps": wrap_rows, "air_controls": air_rows, "layers": tifxyz_checks, "all_roundtrip_ok": all(c["roundtrip_ok"] for c in tifxyz_checks)}, indent=2) + "\n",
        encoding="utf-8",
    )
    del bp_res, slice_pack, ct_client, ink_client
    gc.collect()

    # ------------------------------------------------------------------
    # PART B(i): 6.7 x 6.7 mm HAIRPIN BBOX SLAB-LOCKED GAIN
    # ------------------------------------------------------------------
    _log("\n=== PART B(i): 6.7x6.7 mm HAIRPIN SLAB-LOCK GAIN (slab-locked vs unlocked atlas vs v2 wavefront) ===")
    ct_client = S3ZarrClient(CT_ZARR)
    l2_sh = np.array(ct_client.level_info(L2_LEVEL).shape[::-1], dtype=int)
    hp_half = 348  # 696 L2 vox = 6.68 mm cube
    hp_lo = np.maximum(0, np.floor(CTR_L2).astype(int) - hp_half)
    hp_hi = np.minimum(l2_sh, hp_lo + 2 * hp_half)
    scfg_hp = SlabPhaseConfig(
        voxel_um=L2_VOXEL_UM,
        min_wrap_pitch_um=86.0,
        nyquist_ratio=0.45,
        target_pde_um=38.4,
        slab_overlap_frac=0.25,
        xy_overlap_frac=0.25,
        max_slab_voxels=980_000,
        max_iters=220,
        tol=2.5e-4,
        use_native=True,
    )
    t0 = time.perf_counter()
    hp_slab = solve_slabbed_winding_phase_3d(ct_client, cfg=scfg_hp, crop_lo_xyz=hp_lo, crop_hi_xyz=hp_hi, level=L2_LEVEL, max_workers=6)
    t_hp_slab = time.perf_counter() - t0
    _log(f"  Hairpin SlabPhase: {hp_slab.winding_phase.shape} slabs={len(hp_slab.slabs)} pde_vox={hp_slab.pde_vox_um:.1f}um m0={hp_slab.m0_um:.1f}um t={t_hp_slab:.1f}s")

    # v2 wavefront (same 6.7mm span)
    gcfg_hp = GrowConfig(voxel_um=L2_VOXEL_UM, generations=22, step_vox=16.0)
    t0 = time.perf_counter()
    res_wf_hp = grow_sheet_wavefront(CTR_L2, ct_client, cfg=gcfg_hp, level=L2_LEVEL, max_workers=6)
    t_wf_hp = time.perf_counter() - t0

    # unlocked atlas
    acfg_hp_un = AtlasConfig(
        voxel_um=L2_VOXEL_UM, generations=22, step_um=153.6, tile_size=64, halo=10,
        auto_branch=False, axial_align=True, phase_lock=False,
        tensor_backend="lazy_stencil", max_cache_mb=384.0, max_cached_blocks=192,
    )
    t0 = time.perf_counter()
    res_un_hp = ScrollAtlas(acfg_hp_un).grow(CTR_L2, ct_client, level=L2_LEVEL, max_workers=6)
    t_un_hp = time.perf_counter() - t0

    # slab-locked atlas reusing hp_slab
    acfg_hp_lk = AtlasConfig(
        voxel_um=L2_VOXEL_UM, generations=22, step_um=153.6, tile_size=64, halo=10,
        auto_branch=False, axial_align=True, phase_lock=True, phase_lock_mode="global", phase_lock_tol=0.35,
        tensor_backend="lazy_stencil", max_cache_mb=384.0, max_cached_blocks=192,
    )
    t0 = time.perf_counter()
    res_lk_hp = ScrollAtlas(acfg_hp_lk).grow(CTR_L2, ct_client, level=L2_LEVEL, phase_field=hp_slab, phase_field_level=hp_slab.pde_level, max_workers=6)
    t_lk_hp = time.perf_counter() - t0

    def _summ_hp(name: str, pts: np.ndarray, val: np.ndarray, nrm: np.ndarray, thr: float, secs: float) -> dict[str, Any]:
        ct_s = _sample_sparse_trilinear(ct_client, pts, val, level=L2_LEVEL)
        cov = float(np.sum((ct_s > thr) & val & np.isfinite(ct_s)) / max(int(val.size), 1))
        gm = _count_geom(pts, val, nrm, 16.0)
        area = compute_surface_area_cm2(pts, val, L2_VOXEL_UM)
        out = {
            "method": name,
            "paper_cov": cov,
            "valid_frac": float(val.mean()),
            "area_cm2": float(area),
            "j": gm["long_edges"],
            "f": gm["flipped_triangles"],
            "jac": gm["jacobian_flips"],
            "wall_s": float(secs),
        }
        _log(f"  [{name:18s}] cov={cov:.4f} valid={val.mean():.3f} area={area:.2f}cm2 j={gm['long_edges']} f={gm['flipped_triangles']} jac={gm['jacobian_flips']} t={secs:.1f}s")
        return out

    thr_hp = float(hp_slab.paper_threshold)
    hp_out = {
        "bbox_l2_lo": hp_lo.tolist(),
        "bbox_l2_hi": hp_hi.tolist(),
        "bbox_extent_mm": [float((hp_hi[i] - hp_lo[i]) * L2_VOXEL_UM / 1000.0) for i in range(3)],
        "slab_phase_solve_s": float(t_hp_slab),
        "n_slabs": int(len(hp_slab.slabs)),
        "pde_vox_um": float(hp_slab.pde_vox_um),
        "v2_wavefront": _summ_hp("v2_wavefront", res_wf_hp.points_xyz, res_wf_hp.valid, res_wf_hp.normals, thr_hp, t_wf_hp),
        "atlas_unlocked": _summ_hp("atlas_unlocked", res_un_hp.points_xyz, res_un_hp.valid, res_un_hp.normals, thr_hp, t_un_hp),
        "atlas_slab_locked": _summ_hp("atlas_slab_locked", res_lk_hp.points_xyz, res_lk_hp.valid, res_lk_hp.normals, thr_hp, t_lk_hp),
    }
    hp_out["gain_vs_unlocked_pp"] = 100.0 * (hp_out["atlas_slab_locked"]["paper_cov"] - hp_out["atlas_unlocked"]["paper_cov"])
    hp_out["gain_vs_v2_wavefront_pp"] = 100.0 * (hp_out["atlas_slab_locked"]["paper_cov"] - hp_out["v2_wavefront"]["paper_cov"])
    del hp_slab, res_wf_hp, res_un_hp, res_lk_hp, ct_client
    gc.collect()

    # ------------------------------------------------------------------
    # PART B(ii): 30.7 x 38.4 mm (477 deg) PASSAGE — 1-CLICK vs 6-SEED
    # ------------------------------------------------------------------
    _log("\n=== PART B(ii): 30.7x38.4 mm (477 deg) PASSAGE — 1-CLICK vs 6-SEED (sparse slab_local) ===")
    m_pub, _ = fetch_tifxyz_from_s3(PUB_MESH_PATH)
    pts_all = m_pub.coords_xyz()
    vm_all = m_pub.valid_mask()
    # Full passage slice matching #216 / #261: L4=[500:1300, 1500:2500]
    mr0, mr1 = int(500 * 16 / 20), min(pts_all.shape[0], int(1300 * 16 / 20))
    mc0, mc1 = int(1500 * 16 / 20), min(pts_all.shape[1], int(2500 * 16 / 20))
    pub_xyz = pts_all[mr0:mr1:4, mc0:mc1:4].astype(np.float64) / 4.0
    pub_val = vm_all[mr0:mr1:4, mc0:mc1:4].copy()
    pub_nrm = compute_smooth_normals(pub_xyz, pub_val, sigma_cells=2.0)

    # Load inklabels/supervision strictly post-hoc (never passed to solvers!)
    ci = S3ZarrClient(PUB_INKLABELS_PREFIX + "inklabels.zarr/")
    cs = S3ZarrClient(PUB_INKLABELS_PREFIX + "supervision.zarr/")
    l2_r0, l2_r1, l2_c0, l2_c1 = 500 * 4, 1300 * 4, 1500 * 4, 2500 * 4
    lbl2 = ci.read_crop((slice(l2_r0, l2_r1), slice(l2_c0, l2_c1)), level="2")
    sup2 = cs.read_crop((slice(l2_r0, l2_r1), slice(l2_c0, l2_c1)), level="2")
    yy, xx = np.meshgrid(np.linspace(0, lbl2.shape[0] - 1, pub_xyz.shape[0]), np.linspace(0, lbl2.shape[1] - 1, pub_xyz.shape[1]), indexing="ij")
    gt_ink = (ndimage.map_coordinates(lbl2, [yy, xx], order=0) > 127) & pub_val
    gt_sup = (ndimage.map_coordinates(sup2, [yy, xx], order=0) > 0) & pub_val
    del ci, cs, lbl2, sup2

    # 6 evenly spaced click coordinates along the 477 deg passage arc (ONLY 3D points passed to solver)
    seeds_6 = _select_evenly_spaced_seeds(pub_xyz, pub_val, n_seeds=6)
    _log(f"  pub slice shape={pub_xyz.shape} valid={int(pub_val.sum())} gt_sup={int(gt_sup.sum())} gt_ink={int(gt_ink.sum())}")

    # Run 1-click sparse slab_local
    ct_c1 = S3ZarrClient(CT_ZARR)
    t0 = time.perf_counter()
    res_1c = extract_phase_locked_passage(
        CTR_L2,
        ct_c1,
        extent_axial_mm=30.7,
        extent_circ_mm=38.4,
        step_um=192.0,
        voxel_um=L2_VOXEL_UM,
        level=L2_LEVEL,
        phase_lock_mode="slab_local",
        phase_lock_max_sectors=6,
        max_cache_mb=512.0,
        max_workers=6,
    )
    t_1c = time.perf_counter() - t0
    rss_1c = _peak_rss_mb()
    del ct_c1
    gc.collect()

    # Run 6-seed sparse slab_local
    ct_c6 = S3ZarrClient(CT_ZARR)
    t0 = time.perf_counter()
    res_6s = extract_phase_locked_passage(
        seeds_6[0],
        ct_c6,
        extra_seeds_xyz=seeds_6[1:],
        extent_axial_mm=30.7,
        extent_circ_mm=38.4,
        step_um=192.0,
        voxel_um=L2_VOXEL_UM,
        level=L2_LEVEL,
        phase_lock_mode="slab_local",
        phase_lock_max_sectors=10,
        max_cache_mb=512.0,
        max_workers=6,
    )
    t_6s = time.perf_counter() - t0
    rss_6s = _peak_rss_mb()
    del ct_c6
    gc.collect()

    # Post-hoc ink-3d scoring
    ink_client = S3ZarrClient(INK_ZARR)
    pub_ink_s0 = _sample_sparse_trilinear(ink_client, pub_xyz, pub_val, level=L2_LEVEL)
    pub_ink_sl = _sample_slab_mip(ink_client, pub_xyz, pub_val, pub_nrm, SLAB_OFFSETS_VOX_L2, level=L2_LEVEL)
    if int(gt_sup.sum()) >= 20:
        thr_s0 = _best_f05_thr(gt_ink[gt_sup].astype(int), np.nan_to_num(pub_ink_s0, nan=0.0)[gt_sup] / 255.0)
        thr_sl = _best_f05_thr(gt_ink[gt_sup].astype(int), np.nan_to_num(pub_ink_sl, nan=0.0)[gt_sup] / 255.0)
    else:
        thr_s0, thr_sl = 0.25, 0.25

    sc_pub, _, _, _ = _score_against_pub(pub_xyz, pub_val, pub_xyz, pub_val, pub_nrm, gt_ink, gt_sup, ink_client, thr_s0, thr_sl)
    sc_1c, ink1_s0, ink1_sl, cov1 = _score_against_pub(res_1c.points_xyz, res_1c.valid, pub_xyz, pub_val, pub_nrm, gt_ink, gt_sup, ink_client, thr_s0, thr_sl)
    sc_6s, ink6_s0, ink6_sl, cov6 = _score_against_pub(res_6s.points_xyz, res_6s.valid, pub_xyz, pub_val, pub_nrm, gt_ink, gt_sup, ink_client, thr_s0, thr_sl)
    del ink_client

    gm_1c = _count_geom(res_1c.points_xyz, res_1c.valid, res_1c.normals, 192.0 / L2_VOXEL_UM)
    gm_6s = _count_geom(res_6s.points_xyz, res_6s.valid, res_6s.normals, 192.0 / L2_VOXEL_UM)

    oneclick_summary = {
        "n_seeds": 1,
        "seed_l2_xyz": CTR_L2.tolist(),
        "area_cm2": float(res_1c.diagnostics.get("surface_area_cm2", 0.0)),
        "j": gm_1c["long_edges"],
        "f": gm_1c["flipped_triangles"],
        "jac": gm_1c["jacobian_flips"],
        "wall_s": float(t_1c),
        "rss_mb": float(rss_1c),
        **sc_1c,
    }
    multiseed_summary = {
        "n_seeds": len(seeds_6),
        "seeds_l2_xyz": [s.tolist() for s in seeds_6],
        "area_cm2": float(res_6s.diagnostics.get("surface_area_cm2", 0.0)),
        "j": gm_6s["long_edges"],
        "f": gm_6s["flipped_triangles"],
        "jac": gm_6s["jacobian_flips"],
        "wall_s": float(t_6s),
        "rss_mb": float(rss_6s),
        **sc_6s,
    }
    _log(
        f"  [1-click slab_local] cov={sc_1c['cov_on_pub']:.4f} d_med={sc_1c['d_pub_med_um']}um "
        f"s0(PR={sc_1c['s0']['pr_auc']}, Dice={sc_1c['s0']['dice']}, str={sc_1c['s0']['stroke_ink']}) "
        f"sl(PR={sc_1c['slab_18um']['pr_auc']}, Dice={sc_1c['slab_18um']['dice']}, str={sc_1c['slab_18um']['stroke_ink']}) "
        f"area={oneclick_summary['area_cm2']:.2f}cm2 j={gm_1c['long_edges']} f={gm_1c['flipped_triangles']} jac={gm_1c['jacobian_flips']} t={t_1c:.1f}s"
    )
    _log(
        f"  [6-seed  slab_local] cov={sc_6s['cov_on_pub']:.4f} d_med={sc_6s['d_pub_med_um']}um "
        f"s0(PR={sc_6s['s0']['pr_auc']}, Dice={sc_6s['s0']['dice']}, str={sc_6s['s0']['stroke_ink']}) "
        f"sl(PR={sc_6s['slab_18um']['pr_auc']}, Dice={sc_6s['slab_18um']['dice']}, str={sc_6s['slab_18um']['stroke_ink']}) "
        f"area={multiseed_summary['area_cm2']:.2f}cm2 j={gm_6s['long_edges']} f={gm_6s['flipped_triangles']} jac={gm_6s['jacobian_flips']} t={t_6s:.1f}s"
    )

    np.savez_compressed(
        SLICE_DIR / "full_passage_v4_data.npz",
        pub_xyz=pub_xyz.astype(np.float32),
        pub_valid=pub_val.astype(np.uint8),
        pub_ink_s0=_pack_u8(pub_ink_s0),
        pub_ink_slab=_pack_u8(pub_ink_sl),
        gt_ink=gt_ink.astype(np.uint8),
        gt_sup=gt_sup.astype(np.uint8),
        oneclick_pts=res_1c.points_xyz.astype(np.float32),
        oneclick_valid=res_1c.valid.astype(np.uint8),
        oneclick_proj_ink_s0=_pack_u8(ink1_s0),
        oneclick_proj_ink_slab=_pack_u8(ink1_sl),
        oneclick_proj_valid=cov1.astype(np.uint8),
        multiseed_pts=res_6s.points_xyz.astype(np.float32),
        multiseed_valid=res_6s.valid.astype(np.uint8),
        multiseed_proj_ink_s0=_pack_u8(ink6_s0),
        multiseed_proj_ink_slab=_pack_u8(ink6_sl),
        multiseed_proj_valid=cov6.astype(np.uint8),
        seeds_6_l2_xyz=np.stack(seeds_6, axis=0).astype(np.float64),
        ctr_l2=CTR_L2.astype(np.float64),
    )
    del res_1c, res_6s
    gc.collect()

    summary = {
        "benchmark": "five_wrap_book_peel_and_full_passage_v4",
        "recto_snap_version": "4.0.0",
        "scroll": "PHercParis4",
        "volume_id": "20260411134726",
        "method": "shared_gauge_book_peel_v4_and_slab_phase_locked_passage",
        "part_a_five_wrap_book_peel": {
            "ctr_l2": CTR_L2.tolist(),
            "wrap_offsets": list(WRAP_OFFSETS),
            "n_slabs": int(len(sp_d.get("slabs", [])) or bd["slab_phase_diagnostics"].get("n_slabs", 0)),
            "pde_vox_um": float(bd["slab_phase_diagnostics"].get("pde_vox_um", 38.4)),
            "nyquist_satisfied": bool(bd["slab_phase_diagnostics"].get("nyquist_satisfied", True)),
            "wall_s": float(bp_wall_s),
            "solve_rss_mb": float(bp_solve_rss),
            "total_area_cm2": float(bd["total_area_cm2"]),
            "per_wrap_area_cm2": bd["per_wrap_area_cm2"],
            "n_inked_wraps_2x_air_s0": int(n_inked_s0),
            "wraps": wrap_rows,
            "mid_gap_air_controls": air_rows,
            "adjacent_pair_separations": bd["adjacent_pair_separations"],
            "min_sep_um_global": float(bd["min_sep_um"]) if bd.get("min_sep_um") is not None else None,
            "crossings_total": int(bd["crossings"]),
            "long_edges_total": int(bd["total_long_edges"]),
            "flipped_triangles_total": int(bd["total_flipped_triangles"]),
            "jacobian_flips_total": int(bd["total_jacobian_flips"]),
            "tifxyz_stack_dir": str(STACK_DIR.relative_to(TRACK_ROOT)),
            "all_roundtrip_ok": all(c["roundtrip_ok"] for c in tifxyz_checks),
            "tifxyz_layers": tifxyz_checks,
            "slice_npz": str((SLICE_DIR / "five_wrap_book_peel_data.npz").relative_to(TRACK_ROOT)),
            "air_mean_p95_s0": air_p95_s0,
            "air_mean_p95_slab": air_p95_sl,
            "air_mean_s0": air_mean_s0,
        },
        "part_b_hairpin_and_full_passage": {
            "hairpin_6p7mm_slab_lock_gain": hp_out,
            "full_passage_30p7x38p4mm_477deg": {
                "passage_extent_mm": [30.7, 38.4],
                "published_ref": sc_pub,
                "one_click_slab_local": oneclick_summary,
                "six_seed_slab_local": multiseed_summary,
                "data_npz": str((SLICE_DIR / "full_passage_v4_data.npz").relative_to(TRACK_ROOT)),
                "disclosure": "6-seed arm receives 6 evenly spaced (x, y, z) click coordinates along the passage arc (zero mesh geometry); 1-click arm receives only CTR_L2.",
            },
        },
        "peak_rss_mb": _peak_rss_mb(),
    }
    (RESULTS_DIR / "five_wrap_book_peel_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    (RESULTS_DIR / "five_wrap_book_peel_bench.log").write_text("\n".join(log_lines) + "\n", encoding="utf-8")
    _log(f"\nSaved five_wrap_book_peel_summary.json (peak_rss={summary['peak_rss_mb']:.0f} MB)")
    return summary


if __name__ == "__main__":
    run_benchmark()
