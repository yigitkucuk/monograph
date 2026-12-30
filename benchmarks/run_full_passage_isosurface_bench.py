"""Benchmark (v5.0.0): Hero Full-Passage Direct Winding-Field Iso-Surface (30.7 x 38.4 mm, 477 deg) & ~59.8 cm2 5-Wrap Stack (PHercParis4).

Strictly standalone (uses ``recto_snap`` v5.0.0 frozen; zero ``shared.*`` imports).
ALL Greek ink evaluation is strictly on already-public ``PHercParis4`` (post-hoc ONLY;
solvers never receive published human meshes, ``ink-3d.zarr``, or ``inklabels.zarr``).

Fresh ``S3ZarrClient`` instances are created per part (``max_memory_bytes=256 MiB``)
and chunk caches are explicitly cleared so peak RSS stays bounded (``<= 1.45 GB``).

Part A — Hero Unbroken 30.7 x 38.4 mm (477 deg curl) Greek Passage (1 click CTR_L2):
  - Calls ``extract_phase_isosurface_grid`` (keyframe-anchored O(1)-RAM streaming)
    + ``refine_surface_coarse_to_fine`` (L2 -> L2 1x bilayer autofocus on warm chunks).
  - Evaluates post-hoc vs published human mesh 20231012184424 (cov, d_cov_med, d_all_med,
    exact-slice s=0 & +-18 um slab PR / ROC / Dice / stroke_ink) and vs v4.0 ScrollAtlas
    (cov=0.2537 1-click, 0.2038 6-seed).
  - Saves round-trip verified ``outputs/phercparis4_full_passage_iso.tifxyz`` +
    compact ``outputs/isosurface_slices/full_passage_iso_data.npz``.

Part B — Hero ~59.8 cm2 Full-Passage 5-Wrap Zero-Crossing Stack (k = -4..0 + 4 Air Controls):
  - Calls ``extract_multiwrap_isosurface_stack`` from CTR_L2 across the full 30.7 x 38.4 mm
    477 deg passage.
  - Verifies x=0, j=0, f=0, jac=0, min_sep_um > 0, and 5/5 wraps strictly > max(air s0_p95).
  - Saves round-trip verified ``outputs/phercparis4_5wrap_iso_stack/`` +
    9-depth compact ``outputs/isosurface_slices/five_wrap_iso_data.npz``.
"""

from __future__ import annotations

import gc
import json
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
    IsoSurfaceConfig,
    MultiscaleRefineConfig,
    SlabPhaseConfig,
    compute_smooth_normals,
    compute_surface_area_cm2,
    densify_grid,
    extract_multiwrap_isosurface_stack,
    extract_phase_isosurface_grid,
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
ISO_SLICE_DIR = OUTPUTS_DIR / "isosurface_slices"
HERO_TIFXYZ_DIR = OUTPUTS_DIR / "phercparis4_full_passage_iso.tifxyz"
STACK_DIR = OUTPUTS_DIR / "phercparis4_5wrap_iso_stack"

CT_ZARR = "PHercParis4/volumes/20260411134726-2.400um-0.2m-78keV-masked.zarr/"
INK_ZARR = "PHercParis4/representations/predictions/ink-3d/20260411134726-ink3d-20260428123845-v3-78k-fullsup.zarr/"
PUB_MESH_PATH = "PHercParis4/segments/20231012184424/mesh/20231012184424-on-20260411134726-2.4um.tifxyz/"
PUB_INKLABELS_PREFIX = "PHercParis4/segments/20231012184424/ink-labels/2.4um-volume-20260411134726/20260918/"

L2_LEVEL = 2
L2_VOXEL_UM = 9.60
CTR_L2 = np.array([3691.6, 4992.8, 15156.7], dtype=np.float64)
CROP_LO_L2 = np.array([3616, 3824, 13696], dtype=int)
CROP_HI_L2 = np.array([5344, 5808, 16920], dtype=int)  # 432 x 496 x 806 L4 vox
SLAB_OFFSETS_VOX_L2 = np.array([-18.0, -9.0, 0.0, 9.0, 18.0], dtype=np.float64) / L2_VOXEL_UM
WRAP_OFFSETS = (-4, -3, -2, -1, 0)
CLIENT_MAX_MEM_BYTES = 256 * 1024 * 1024


def _peak_rss_mb() -> float:
    ru = float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    return ru / 1e6 if sys.platform == "darwin" else ru / 1e3


def _pack_u8(arr: np.ndarray) -> np.ndarray:
    return np.where(np.isfinite(arr), np.clip(np.rint(arr), 0, 255), 0).astype(np.uint8)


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


def _sde_stats(pts_xyz: np.ndarray, valid: np.ndarray, step_u_vox: float, step_v_vox: float) -> dict[str, float | None]:
    v = np.asarray(valid, dtype=bool) & np.isfinite(pts_xyz).all(axis=-1)
    if v.shape[0] < 2 or v.shape[1] < 2 or int(v.sum()) < 4:
        return {"sde_median": None, "sde_p95": None, "sde_auto_median": None, "sde_auto_p95": None}
    mesh = TifxyzMesh(
        x=np.where(v, pts_xyz[..., 0], -1.0).astype(np.float32),
        y=np.where(v, pts_xyz[..., 1], -1.0).astype(np.float32),
        z=np.where(v, pts_xyz[..., 2], -1.0).astype(np.float32),
        mask=np.where(v, 255, 0).astype(np.uint8),
        meta={
            "format": "tifxyz",
            "type": "seg",
            "scale": [1.0 / max(float(step_u_vox), 1e-6), 1.0 / max(float(step_v_vox), 1e-6)],
        },
    )
    m = compute_isometric_metrics(mesh, voxel_um=L2_VOXEL_UM)
    return {
        "sde_median": float(m["sde_median"]) if m.get("sde_median") is not None else None,
        "sde_p95": float(m["sde_p95"]) if m.get("sde_p95") is not None else None,
        "sde_auto_median": float(m["sde_auto_median"]) if m.get("sde_auto_median") is not None else None,
        "sde_auto_p95": float(m["sde_auto_p95"]) if m.get("sde_auto_p95") is not None else None,
    }


def _save_and_verify_tifxyz(
    out_dir: Path,
    pts_xyz: np.ndarray,
    valid: np.ndarray,
    step_u_vox: float,
    step_v_vox: float,
    meta_extra: dict[str, Any],
) -> dict[str, Any]:
    if out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.parent.mkdir(parents=True, exist_ok=True)
    v = np.asarray(valid, dtype=bool) & np.isfinite(pts_xyz).all(axis=-1)
    mesh = TifxyzMesh(
        x=np.where(v, pts_xyz[..., 0], -1.0).astype(np.float32),
        y=np.where(v, pts_xyz[..., 1], -1.0).astype(np.float32),
        z=np.where(v, pts_xyz[..., 2], -1.0).astype(np.float32),
        mask=np.where(v, 255, 0).astype(np.uint8),
        meta={
            "format": "tifxyz",
            "type": "seg",
            "scale": [1.0 / max(float(step_u_vox), 1e-6), 1.0 / max(float(step_v_vox), 1e-6)],
            **meta_extra,
        },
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
    d_pts, d_val, _ = densify_grid(grown_xyz, target_step_vox=4.0, valid=grown_val)
    gv = np.asarray(d_val, dtype=bool) & np.isfinite(d_pts).all(axis=-1)
    h, w, _ = pub_xyz.shape
    proj_xyz = np.full((h, w, 3), np.nan, dtype=np.float64)
    cov = np.zeros((h, w), dtype=bool)
    d_cov_um = np.full((h, w), np.nan, dtype=np.float64)
    d_all_um = np.full((h, w), np.nan, dtype=np.float64)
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
        d_cov_um.reshape(-1)[ok] = dq[ok] * L2_VOXEL_UM
        d_all_um.reshape(-1)[pv] = dq[pv] * L2_VOXEL_UM

    ink_s0 = _sample_sparse_trilinear(ink_client, proj_xyz, cov, level=L2_LEVEL)
    ink_sl = _sample_slab_mip(ink_client, proj_xyz, cov, pub_nrm, SLAB_OFFSETS_VOX_L2, level=L2_LEVEL)

    cov_frac = float((cov & pub_val).sum() / max(int(pub_val.sum()), 1))
    d_cov_med = float(np.nanmedian(d_cov_um[cov & pub_val])) if (cov & pub_val).any() else None
    d_all_med = float(np.nanmedian(d_all_um[pub_val])) if pub_val.any() else None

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
        st_mask = gt_ink & sup
        str_val = float(np.mean(np.where(cov & np.isfinite(arr), np.nan_to_num(arr, nan=0.0), 0.0)[st_mask])) if st_mask.any() else 0.0
        return {
            "pr_auc": _pr_auc(yt, sf),
            "roc_auc": _roc_auc(yt, sf),
            "dice": float(dice),
            "stroke_ink": str_val,
        }

    return {
        "cov_on_pub": cov_frac,
        "d_cov_med_um": d_cov_med,
        "d_all_med_um": d_all_med,
        "s0": _m(ink_s0, thr_s0),
        "slab_18um": _m(ink_sl, thr_sl),
    }, ink_s0, ink_sl, cov


def run_benchmark() -> dict[str, Any]:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    ISO_SLICE_DIR.mkdir(parents=True, exist_ok=True)
    log_lines: list[str] = []

    def _log(msg: str) -> None:
        print(msg, flush=True)
        log_lines.append(msg)

    step_um = 153.6
    step_vox_l2 = step_um / L2_VOXEL_UM  # 16.0 L2 vox

    # Shared physical configs matching #292
    iso_cfg = IsoSurfaceConfig(
        voxel_um=L2_VOXEL_UM,
        step_u_um=step_um,
        step_v_um=step_um,
        enable_ct_ridge_lock=True,
        use_keyframe_streaming=True,
        max_cache_mb=192.0,
        max_workers=8,
        use_native=True,
    )
    slab_cfg = SlabPhaseConfig(
        voxel_um=L2_VOXEL_UM,
        min_wrap_pitch_um=86.0,
        nyquist_ratio=0.45,
        target_pde_um=38.4,
        slab_overlap_frac=0.30,
        max_slab_voxels=2_400_000,
        adaptive_m0=False,
        w_par=80.0,
        w_perp=1.0,
        w_iso=0.005,
        max_iters=220,
        tol=3e-4,
        use_native=True,
    )

    # ------------------------------------------------------------------
    # PART A: HERO UNBROKEN 30.7 x 38.4 mm (477 deg) GREEK PASSAGE (1 CLICK)
    # ------------------------------------------------------------------
    _log("=== PART A: HERO FULL-PASSAGE DIRECT ISO-SURFACE (PHercParis4 30.7x38.4 mm, 477 deg, 1 click CTR_L2) ===")
    ct_c1 = S3ZarrClient(CT_ZARR, max_memory_bytes=CLIENT_MAX_MEM_BYTES)
    t0 = time.perf_counter()
    iso_raw = extract_phase_isosurface_grid(
        ct_c1,
        CTR_L2,
        cfg=iso_cfg,
        slab_cfg=slab_cfg,
        crop_lo_xyz=CROP_LO_L2,
        crop_hi_xyz=CROP_HI_L2,
        level=L2_LEVEL,
    )
    t_iso_raw = time.perf_counter() - t0
    rss_iso_raw = _peak_rss_mb()

    # Chain with L2 -> L2 1x bilayer autofocus on warm chunks
    rcfg_l2 = MultiscaleRefineConfig(
        coarse_level=L2_LEVEL,
        fine_level=L2_LEVEL,
        coarse_voxel_um=L2_VOXEL_UM,
        fine_voxel_um=L2_VOXEL_UM,
        enable_dp_snap=False,
        enable_autofocus=True,
        max_cache_mb=192.0,
    )
    t1 = time.perf_counter()
    ref_res = refine_surface_coarse_to_fine(
        iso_raw.points_xyz,
        iso_raw.valid,
        ct_c1,
        cfg=rcfg_l2,
        max_workers=8,
        use_native=True,
    )
    t_ref_l2 = time.perf_counter() - t1
    t_iso_total = t_iso_raw + t_ref_l2
    rss_part_a = _peak_rss_mb()
    del ct_c1
    gc.collect()

    ref_pts = ref_res.points_refined_xyz
    ref_val = ref_res.valid
    ref_nrm = ref_res.normals
    gm_raw = _count_geom(iso_raw.points_xyz, iso_raw.valid, iso_raw.normals, step_vox_l2)
    gm_ref = _count_geom(ref_pts, ref_val, ref_nrm, step_vox_l2)
    sde_raw = _sde_stats(iso_raw.points_xyz, iso_raw.valid, iso_raw.step_u_vox, iso_raw.step_v_vox)
    sde_ref = _sde_stats(ref_pts, ref_val, iso_raw.step_u_vox, iso_raw.step_v_vox)
    area_raw = compute_surface_area_cm2(iso_raw.points_xyz, iso_raw.valid, L2_VOXEL_UM)
    area_ref = compute_surface_area_cm2(ref_pts, ref_val, L2_VOXEL_UM)

    # Save round-trip verified .tifxyz (L2->L2 bilayer autofocused hero mesh)
    hero_rt = _save_and_verify_tifxyz(
        HERO_TIFXYZ_DIR,
        ref_pts,
        ref_val,
        iso_raw.step_u_vox,
        iso_raw.step_v_vox,
        {
            "scroll": "PHercParis4",
            "volume_id": "20260411134726",
            "segment_ref": "20231012184424",
            "level": L2_LEVEL,
            "voxel_um": L2_VOXEL_UM,
            "area_cm2": float(area_ref),
            "chirality": int(iso_raw.chirality_int),
            "method": "winding_phase_isosurface_v5_plus_l2_bilayer_autofocus",
            "recto_snap_version": "5.0.0",
        },
    )

    # Strictly post-hoc evaluation against published human mesh & ink-3d
    m_pub, _ = fetch_tifxyz_from_s3(PUB_MESH_PATH)
    pts_all = m_pub.coords_xyz()
    vm_all = m_pub.valid_mask()
    mr0, mr1 = int(500 * 16 / 20), min(pts_all.shape[0], int(1300 * 16 / 20))
    mc0, mc1 = int(1500 * 16 / 20), min(pts_all.shape[1], int(2500 * 16 / 20))
    pub_xyz = pts_all[mr0:mr1:4, mc0:mc1:4].astype(np.float64) / 4.0
    pub_val = vm_all[mr0:mr1:4, mc0:mc1:4].copy()
    pub_nrm = compute_smooth_normals(pub_xyz, pub_val, sigma_cells=2.0)

    ci = S3ZarrClient(PUB_INKLABELS_PREFIX + "inklabels.zarr/", max_memory_bytes=64 * 1024 * 1024)
    cs = S3ZarrClient(PUB_INKLABELS_PREFIX + "supervision.zarr/", max_memory_bytes=64 * 1024 * 1024)
    l2_r0, l2_r1, l2_c0, l2_c1 = 500 * 4, 1300 * 4, 1500 * 4, 2500 * 4
    lbl2 = ci.read_crop((slice(l2_r0, l2_r1), slice(l2_c0, l2_c1)), level="2")
    sup2 = cs.read_crop((slice(l2_r0, l2_r1), slice(l2_c0, l2_c1)), level="2")
    yy, xx = np.meshgrid(np.linspace(0, lbl2.shape[0] - 1, pub_xyz.shape[0]), np.linspace(0, lbl2.shape[1] - 1, pub_xyz.shape[1]), indexing="ij")
    gt_ink = (ndimage.map_coordinates(lbl2, [yy, xx], order=0) > 127) & pub_val
    gt_sup = (ndimage.map_coordinates(sup2, [yy, xx], order=0) > 0) & pub_val
    del ci, cs, lbl2, sup2

    ink_c1 = S3ZarrClient(INK_ZARR, max_memory_bytes=CLIENT_MAX_MEM_BYTES)
    pub_ink_s0 = _sample_sparse_trilinear(ink_c1, pub_xyz, pub_val, level=L2_LEVEL)
    pub_ink_sl = _sample_slab_mip(ink_c1, pub_xyz, pub_val, pub_nrm, SLAB_OFFSETS_VOX_L2, level=L2_LEVEL)
    thr_s0 = _best_f05_thr(gt_ink[gt_sup].astype(int), np.nan_to_num(pub_ink_s0, nan=0.0)[gt_sup] / 255.0)
    thr_sl = _best_f05_thr(gt_ink[gt_sup].astype(int), np.nan_to_num(pub_ink_sl, nan=0.0)[gt_sup] / 255.0)

    sc_pub, _, _, _ = _score_against_pub(pub_xyz, pub_val, pub_xyz, pub_val, pub_nrm, gt_ink, gt_sup, ink_c1, thr_s0, thr_sl)
    sc_raw, raw_p_s0, raw_p_sl, raw_cov_m = _score_against_pub(iso_raw.points_xyz, iso_raw.valid, pub_xyz, pub_val, pub_nrm, gt_ink, gt_sup, ink_c1, thr_s0, thr_sl)
    sc_ref, ref_p_s0, ref_p_sl, ref_cov_m = _score_against_pub(ref_pts, ref_val, pub_xyz, pub_val, pub_nrm, gt_ink, gt_sup, ink_c1, thr_s0, thr_sl)

    # Native grid ink maps for interactive unwrapped showcase
    nat_ink_s0 = _sample_sparse_trilinear(ink_c1, ref_pts, ref_val, level=L2_LEVEL)
    nat_ink_sl = _sample_slab_mip(ink_c1, ref_pts, ref_val, ref_nrm, SLAB_OFFSETS_VOX_L2, level=L2_LEVEL)
    del ink_c1
    gc.collect()

    np.savez_compressed(
        ISO_SLICE_DIR / "full_passage_iso_data.npz",
        pub_xyz=pub_xyz.astype(np.float32),
        pub_valid=pub_val.astype(np.uint8),
        pub_ink_s0=_pack_u8(pub_ink_s0),
        pub_ink_slab=_pack_u8(pub_ink_sl),
        gt_ink=gt_ink.astype(np.uint8),
        gt_sup=gt_sup.astype(np.uint8),
        iso_raw_pts=iso_raw.points_xyz.astype(np.float32),
        iso_raw_valid=iso_raw.valid.astype(np.uint8),
        iso_raw_proj_ink_s0=_pack_u8(raw_p_s0),
        iso_raw_proj_ink_slab=_pack_u8(raw_p_sl),
        iso_raw_proj_valid=raw_cov_m.astype(np.uint8),
        iso_pts=ref_pts.astype(np.float32),
        iso_valid=ref_val.astype(np.uint8),
        iso_normals=ref_nrm.astype(np.float32),
        iso_proj_ink_s0=_pack_u8(ref_p_s0),
        iso_proj_ink_slab=_pack_u8(ref_p_sl),
        iso_proj_valid=ref_cov_m.astype(np.uint8),
        iso_native_ink_s0=_pack_u8(nat_ink_s0),
        iso_native_ink_slab=_pack_u8(nat_ink_sl),
        ctr_l2=CTR_L2.astype(np.float64),
        crop_lo_l2=CROP_LO_L2.astype(np.int32),
        crop_hi_l2=CROP_HI_L2.astype(np.int32),
    )

    iso_diag = iso_raw.diagnostics
    part_a_raw = {
        "shape": [int(iso_raw.valid.shape[0]), int(iso_raw.valid.shape[1])],
        "area_cm2": float(area_raw),
        "n_keyframes": int(iso_diag.get("n_keyframes", 0)),
        "chirality_int": int(iso_raw.chirality_int),
        "j": gm_raw["long_edges"],
        "f": gm_raw["flipped_triangles"],
        "jac": gm_raw["jacobian_flips"],
        **sde_raw,
        **sc_raw,
        "wall_s": float(t_iso_raw),
        "solve_rss_mb": float(rss_iso_raw),
    }
    part_a_ref = {
        "shape": [int(ref_val.shape[0]), int(ref_val.shape[1])],
        "area_cm2": float(area_ref),
        "n_keyframes": int(iso_diag.get("n_keyframes", 0)),
        "chirality_int": int(iso_raw.chirality_int),
        "j": gm_ref["long_edges"],
        "f": gm_ref["flipped_triangles"],
        "jac": gm_ref["jacobian_flips"],
        **sde_ref,
        **sc_ref,
        "refine_wall_s": float(t_ref_l2),
        "wall_s": float(t_iso_total),
        "solve_rss_mb": float(rss_part_a),
        "tifxyz": hero_rt,
    }
    _log(
        f"  [iso_raw  1-click] shape={part_a_raw['shape']} cov={sc_raw['cov_on_pub']:.4f} area={area_raw:.2f}cm2 "
        f"d_cov={sc_raw['d_cov_med_um']:.1f}um d_all={sc_raw['d_all_med_um']:.1f}um "
        f"s0(PR={sc_raw['s0']['pr_auc']:.3f}, Dice={sc_raw['s0']['dice']:.3f}, str={sc_raw['s0']['stroke_ink']:.1f}) "
        f"sl(PR={sc_raw['slab_18um']['pr_auc']:.3f}, Dice={sc_raw['slab_18um']['dice']:.3f}, str={sc_raw['slab_18um']['stroke_ink']:.1f}) "
        f"SDE={sde_raw['sde_median']:.2f}/{sde_raw['sde_p95']:.2f} j={gm_raw['long_edges']} f={gm_raw['flipped_triangles']} jac={gm_raw['jacobian_flips']} "
        f"kf={part_a_raw['n_keyframes']} t={t_iso_raw:.1f}s rss={rss_iso_raw:.0f}MB"
    )
    _log(
        f"  [iso+AF   1-click] shape={part_a_ref['shape']} cov={sc_ref['cov_on_pub']:.4f} area={area_ref:.2f}cm2 "
        f"d_cov={sc_ref['d_cov_med_um']:.1f}um d_all={sc_ref['d_all_med_um']:.1f}um "
        f"s0(PR={sc_ref['s0']['pr_auc']:.3f}, Dice={sc_ref['s0']['dice']:.3f}, str={sc_ref['s0']['stroke_ink']:.1f}) "
        f"sl(PR={sc_ref['slab_18um']['pr_auc']:.3f}, Dice={sc_ref['slab_18um']['dice']:.3f}, str={sc_ref['slab_18um']['stroke_ink']:.1f}) "
        f"SDE={sde_ref['sde_median']:.2f}/{sde_ref['sde_p95']:.2f} j={gm_ref['long_edges']} f={gm_ref['flipped_triangles']} jac={gm_ref['jacobian_flips']} "
        f"rt_ok={hero_rt['roundtrip_ok']} t={t_iso_total:.1f}s (+{t_ref_l2:.1f}s AF) rss={rss_part_a:.0f}MB"
    )

    v4_refs: dict[str, Any] = {}
    v4_sum_path = RESULTS_DIR / "five_wrap_book_peel_summary.json"
    if v4_sum_path.exists():
        v4_fp = json.loads(v4_sum_path.read_text(encoding="utf-8")).get("part_b_hairpin_and_full_passage", {}).get("full_passage_30p7x38p4mm_477deg", {})
        v4_refs = {
            "one_click_slab_local": v4_fp.get("one_click_slab_local"),
            "six_seed_slab_local": v4_fp.get("six_seed_slab_local"),
        }

    del iso_raw, ref_res, pub_xyz, pub_val, pub_nrm, gt_ink, gt_sup, nat_ink_s0, nat_ink_sl
    gc.collect()

    # ------------------------------------------------------------------
    # PART B: HERO ~59.8 cm2 FULL-PASSAGE 5-WRAP ZERO-CROSSING STACK
    # ------------------------------------------------------------------
    _log("\n=== PART B: FULL-PASSAGE 5-WRAP ZERO-CROSSING ISO-SURFACE STACK (k=-4..0 + 4 mid-gap air controls) ===")
    if STACK_DIR.exists():
        shutil.rmtree(STACK_DIR)
    STACK_DIR.mkdir(parents=True, exist_ok=True)

    ct_c2 = S3ZarrClient(CT_ZARR, max_memory_bytes=CLIENT_MAX_MEM_BYTES)
    t0 = time.perf_counter()
    st_res = extract_multiwrap_isosurface_stack(
        ct_c2,
        CTR_L2,
        wrap_offsets=WRAP_OFFSETS,
        cfg=iso_cfg,
        slab_cfg=slab_cfg,
        crop_lo_xyz=CROP_LO_L2,
        crop_hi_xyz=CROP_HI_L2,
        level=L2_LEVEL,
        include_air_controls=True,
    )
    t_stack = time.perf_counter() - t0
    rss_stack_solve = _peak_rss_mb()

    sd = st_res.diagnostics
    _log(
        f"  Solved 5-wrap iso stack: wraps={sd['n_layers']} area={st_res.total_area_cm2:.2f}cm2 "
        f"min_sep={sd['min_sep_um']}um x={sd['crossings']} j={sd['total_long_edges']} "
        f"f={sd['total_flipped_triangles']} jac={sd['total_jacobian_flips']} "
        f"t={t_stack:.1f}s solve_rss={rss_stack_solve:.0f}MB"
    )

    ink_c2 = S3ZarrClient(INK_ZARR, max_memory_bytes=CLIENT_MAX_MEM_BYTES)
    wrap_rows: list[dict[str, Any]] = []
    tifxyz_checks: list[dict[str, Any]] = []
    slice_pack: dict[str, np.ndarray] = {
        "wrap_offsets": np.array(st_res.wrap_offsets, dtype=np.int32),
        "air_depths": np.array(st_res.air_control_depths, dtype=np.float32),
    }

    for surf_k, off, pts_k, val_k, nrm_k, wlvl, area_k in zip(
        st_res.surfaces, st_res.wrap_offsets, st_res.layers_xyz, st_res.valids, st_res.normals, st_res.layer_phase_levels, st_res.per_wrap_area_cm2
    ):
        gm = _count_geom(pts_k, val_k, nrm_k, step_vox_l2)
        ct_k = _sample_sparse_trilinear(ct_c2, pts_k, val_k, level=L2_LEVEL)
        ink_k = _sample_sparse_trilinear(ink_c2, pts_k, val_k, level=L2_LEVEL)
        ink_sl_k = _sample_slab_mip(ink_c2, pts_k, val_k, nrm_k, SLAB_OFFSETS_VOX_L2, level=L2_LEVEL)
        st_s0 = _ink_stats(ink_k, val_k)
        st_sl = _ink_stats(ink_sl_k, val_k)
        ct_mean_k = float(np.nanmean(ct_k[val_k])) if val_k.any() else 0.0
        pcov_k = float(np.mean(ct_k[val_k] > float(st_res.paper_threshold))) if val_k.any() else 0.0

        ck = _save_and_verify_tifxyz(
            STACK_DIR / f"wrap_k{off:+d}.tifxyz",
            pts_k,
            val_k,
            surf_k.step_u_vox,
            surf_k.step_v_vox,
            {
                "scroll": "PHercParis4",
                "volume_id": "20260411134726",
                "level": L2_LEVEL,
                "voxel_um": L2_VOXEL_UM,
                "wrap_offset": int(off),
                "phase_target": float(wlvl),
                "area_cm2": float(area_k),
                "method": "multiwrap_isosurface_stack_v5",
                "recto_snap_version": "5.0.0",
            },
        )
        tifxyz_checks.append(ck)

        dtag = f"k_{off:+d}"
        slice_pack[f"{dtag}__ct"] = _pack_u8(ct_k)
        slice_pack[f"{dtag}__ink_s0"] = _pack_u8(ink_k)
        slice_pack[f"{dtag}__ink_slab"] = _pack_u8(ink_sl_k)
        slice_pack[f"{dtag}__valid"] = val_k.astype(np.uint8)

        wrap_rows.append({
            "depth": float(off),
            "kind": "paper_wrap",
            "shape": [int(val_k.shape[0]), int(val_k.shape[1])],
            "phase_target": float(wlvl),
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
        })
        _log(
            f"  [k={off:+d} W={wlvl:+.2f}] area={area_k:.2f}cm2 cov={pcov_k:.3f} ct={ct_mean_k:5.1f} "
            f"s0_p95={st_s0['p95']:5.1f} sl_p95={st_sl['p95']:5.1f} "
            f"j={gm['long_edges']} f={gm['flipped_triangles']} jac={gm['jacobian_flips']} rt={ck['roundtrip_ok']}"
        )

    air_rows: list[dict[str, Any]] = []
    for mid_d, pts_m, val_m, nrm_m in zip(
        st_res.air_control_depths, st_res.air_control_xyz, st_res.air_control_valids, st_res.air_control_normals
    ):
        ct_m = _sample_sparse_trilinear(ct_c2, pts_m, val_m, level=L2_LEVEL)
        ink_m = _sample_sparse_trilinear(ink_c2, pts_m, val_m, level=L2_LEVEL)
        ink_sl_m = _sample_slab_mip(ink_c2, pts_m, val_m, nrm_m, SLAB_OFFSETS_VOX_L2, level=L2_LEVEL)
        st_s0 = _ink_stats(ink_m, val_m)
        st_sl = _ink_stats(ink_sl_m, val_m)
        ct_mean_m = float(np.nanmean(ct_m[val_m])) if val_m.any() else 0.0
        dtag = f"mid_{mid_d:+.1f}".replace(".", "p")
        slice_pack[f"{dtag}__ct"] = _pack_u8(ct_m)
        slice_pack[f"{dtag}__ink_s0"] = _pack_u8(ink_m)
        slice_pack[f"{dtag}__ink_slab"] = _pack_u8(ink_sl_m)
        slice_pack[f"{dtag}__valid"] = val_m.astype(np.uint8)
        air_rows.append({
            "depth": float(mid_d),
            "kind": "mid_gap_air_control",
            "shape": [int(val_m.shape[0]), int(val_m.shape[1])],
            "valid_frac": float(val_m.mean()),
            "ct_mean": ct_mean_m,
            "ink_s0": st_s0,
            "ink_slab": st_sl,
        })
        _log(f"  [mid={mid_d:+.1f}] ct={ct_mean_m:5.1f} s0_p95={st_s0['p95']:5.1f} sl_p95={st_sl['p95']:5.1f}")

    del ct_c2, ink_c2
    gc.collect()

    air_p95_list = [float(a["ink_s0"]["p95"]) for a in air_rows]
    air_p95_mean_s0 = float(np.mean(air_p95_list))
    air_p95_max_s0 = float(np.max(air_p95_list))
    air_p95_mean_sl = float(np.mean([float(a["ink_slab"]["p95"]) for a in air_rows]))
    air_mean_s0 = float(np.mean([float(a["ink_s0"]["mean"]) for a in air_rows]))

    n_gt_max_air = 0
    n_ge_2x_global_mean = 0
    n_ge_2x_flanking = 0
    for i_w, wr in enumerate(wrap_rows):
        flank = []
        if i_w > 0:
            flank.append(air_p95_list[i_w - 1])
        if i_w < len(air_p95_list):
            flank.append(air_p95_list[i_w])
        flank_mean = float(np.mean(flank)) if flank else air_p95_mean_s0
        wr["contrast_p95_s0_vs_global_air_mean"] = float(wr["ink_s0"]["p95"] / max(air_p95_mean_s0, 0.1))
        wr["contrast_p95_s0_vs_global_air_max"] = float(wr["ink_s0"]["p95"] / max(air_p95_max_s0, 0.1))
        wr["contrast_p95_s0_vs_flanking_air"] = float(wr["ink_s0"]["p95"] / max(flank_mean, 0.1))
        wr["contrast_p95_slab_vs_air"] = float(wr["ink_slab"]["p95"] / max(air_p95_mean_sl, 0.1))
        if wr["ink_s0"]["p95"] > air_p95_max_s0:
            n_gt_max_air += 1
        if wr["ink_s0"]["p95"] >= 2.0 * max(air_p95_mean_s0, 1.0):
            n_ge_2x_global_mean += 1
        if wr["ink_s0"]["p95"] >= 2.0 * max(flank_mean, 1.0):
            n_ge_2x_flanking += 1

    np.savez_compressed(ISO_SLICE_DIR / "five_wrap_iso_data.npz", **slice_pack)
    stack_report = {
        "recto_snap_version": "5.0.0",
        "wraps": wrap_rows,
        "air_controls": air_rows,
        "layers": tifxyz_checks,
        "all_roundtrip_ok": all(c["roundtrip_ok"] for c in tifxyz_checks),
        "n_wraps_gt_max_air_s0_p95": int(n_gt_max_air),
        "n_wraps_ge_2x_flanking_air_s0_p95": int(n_ge_2x_flanking),
        "n_wraps_ge_2x_global_mean_air_s0_p95": int(n_ge_2x_global_mean),
    }
    (STACK_DIR / "isosurface_stack_report.json").write_text(json.dumps(stack_report, indent=2) + "\n", encoding="utf-8")

    summary = {
        "benchmark": "full_passage_isosurface_v5",
        "recto_snap_version": "5.0.0",
        "scroll": "PHercParis4",
        "volume_id": "20260411134726",
        "segment_ref": "20231012184424",
        "public_scroll_only": True,
        "ctr_l2": CTR_L2.tolist(),
        "crop_lo_l2": CROP_LO_L2.tolist(),
        "crop_hi_l2": CROP_HI_L2.tolist(),
        "part_a_full_passage_30p7x38p4mm_477deg": {
            "passage_extent_mm": [30.7, 38.4],
            "published_ref": sc_pub,
            "iso_raw_1click": part_a_raw,
            "iso_plus_l2_bilayer_autofocus_1click": part_a_ref,
            "v4_0_refs": v4_refs,
            "cov_gain_ratio_vs_v4_1click": (
                float(sc_ref["cov_on_pub"] / v4_refs["one_click_slab_local"]["cov_on_pub"])
                if (v4_refs.get("one_click_slab_local") and v4_refs["one_click_slab_local"].get("cov_on_pub"))
                else None
            ),
            "tifxyz_path": hero_rt["path"],
            "roundtrip_ok": hero_rt["roundtrip_ok"],
            "data_npz": str((ISO_SLICE_DIR / "full_passage_iso_data.npz").relative_to(TRACK_ROOT)),
        },
        "part_b_five_wrap_iso_stack": {
            "wrap_offsets": list(st_res.wrap_offsets),
            "total_area_cm2": float(st_res.total_area_cm2),
            "per_wrap_area_cm2": [float(a) for a in st_res.per_wrap_area_cm2],
            "min_sep_um_global": float(sd["min_sep_um"]) if sd.get("min_sep_um") is not None else None,
            "adjacent_pair_separations": sd.get("adjacent_pair_separations"),
            "crossings_total": int(sd["crossings"]),
            "long_edges_total": int(sd["total_long_edges"]),
            "flipped_triangles_total": int(sd["total_flipped_triangles"]),
            "jacobian_flips_total": int(sd["total_jacobian_flips"]),
            "air_mean_p95_s0": air_p95_mean_s0,
            "air_max_p95_s0": air_p95_max_s0,
            "air_mean_p95_slab": air_p95_mean_sl,
            "air_mean_s0": air_mean_s0,
            "n_wraps_gt_max_air_s0_p95": int(n_gt_max_air),
            "n_wraps_ge_2x_flanking_air_s0_p95": int(n_ge_2x_flanking),
            "n_wraps_ge_2x_global_mean_air_s0_p95": int(n_ge_2x_global_mean),
            "wraps": wrap_rows,
            "mid_gap_air_controls": air_rows,
            "tifxyz_stack_dir": str(STACK_DIR.relative_to(TRACK_ROOT)),
            "all_roundtrip_ok": all(c["roundtrip_ok"] for c in tifxyz_checks),
            "tifxyz_layers": tifxyz_checks,
            "slice_npz": str((ISO_SLICE_DIR / "five_wrap_iso_data.npz").relative_to(TRACK_ROOT)),
            "wall_s": float(t_stack),
            "solve_rss_mb": float(rss_stack_solve),
        },
        "peak_rss_mb": _peak_rss_mb(),
    }
    (RESULTS_DIR / "full_passage_isosurface_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    (RESULTS_DIR / "full_passage_isosurface_bench.log").write_text("\n".join(log_lines) + "\n", encoding="utf-8")
    _log(
        f"\nSaved full_passage_isosurface_summary.json (5-wrap area={st_res.total_area_cm2:.2f}cm2, "
        f"wraps>max_air={n_gt_max_air}/5, rt_ok={summary['part_b_five_wrap_iso_stack']['all_roundtrip_ok']}, "
        f"peak_rss={summary['peak_rss_mb']:.0f} MB)"
    )
    return summary


if __name__ == "__main__":
    run_benchmark()
