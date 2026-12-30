"""Capture genuine ScrollFoliate-Omega v6.0 visual NPZ arrays for Figure 16 (#423 Task #3a).

Runs Part A (PHercParis4 30.7x38.4 mm 477 deg 1-click iso + bilayer recto-snap + L2 AF)
and Part B (5-wrap zero-crossing iso stack + 4 mid-gap air controls) in isolated subprocesses
for exact RSS measurement.

Outputs:
  - results/full_passage_isosurface_v6_arrays.npz
  - results/five_wrap_iso_v6_slices.npz
  - results/full_passage_isosurface_v6_summary.json

Strictly public PHercParis4 (eligible_grand_prize == False). ZERO gcloud calls.
"""
from __future__ import annotations

import gc
import json
import resource
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
from scipy import ndimage
from scipy.spatial import cKDTree

TRACK_ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = TRACK_ROOT / "results"
if str(TRACK_ROOT) not in sys.path:
    sys.path.insert(0, str(TRACK_ROOT))

from recto_snap import (  # noqa: E402
    IsoSurfaceConfig,
    MultiscaleRefineConfig,
    SlabPhaseConfig,
    compute_smooth_normals,
    compute_surface_area_cm2,
    extract_multiwrap_isosurface_stack,
    extract_phase_isosurface_grid,
    refine_surface_coarse_to_fine,
)
from recto_snap._standalone_io import S3ZarrClient, fetch_tifxyz_from_s3  # noqa: E402
from recto_snap.isosurface import count_smooth_normal_flips  # noqa: E402
from recto_snap.normal_field import densify_grid  # noqa: E402

CT_ZARR = "PHercParis4/volumes/20260411134726-2.400um-0.2m-78keV-masked.zarr/"
INK_ZARR = "PHercParis4/representations/predictions/ink-3d/20260411134726-ink3d-20260428123845-v3-78k-fullsup.zarr/"
PUB_MESH_PATH = "PHercParis4/segments/20231012184424/mesh/20231012184424-on-20260411134726-2.4um.tifxyz/"
PUB_INKLABELS_PREFIX = "PHercParis4/segments/20231012184424/ink-labels/2.4um-volume-20260411134726/20260918/"
L2_LEVEL = 2
L2_VOXEL_UM = 9.60
CTR_L2 = np.array([3691.6, 4992.8, 15156.7], dtype=np.float64)
CROP_LO_L2 = np.array([3616, 3824, 13696], dtype=np.int32)
CROP_HI_L2 = np.array([5344, 5808, 16920], dtype=np.int32)
SLAB_OFFSETS_VOX_L2 = np.array([-18.0, -9.0, 0.0, 9.0, 18.0], dtype=np.float64) / L2_VOXEL_UM
WRAP_OFFSETS = (-4, -3, -2, -1, 0)

PART_A_NPZ = RESULTS_DIR / "full_passage_isosurface_v6_arrays.npz"
PART_B_NPZ = RESULTS_DIR / "five_wrap_iso_v6_slices.npz"
SUMMARY_JSON = RESULTS_DIR / "full_passage_isosurface_v6_summary.json"
CACHE_TMP = Path("/Users/yigitkucuk/Documents/marrow/.vesuvius-cache/community_eval/fig16_v6_tmp")


def _rss_mb() -> float:
    return float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss) / (1e6 if sys.platform == "darwin" else 1e3)


def _pack_u8(arr: np.ndarray) -> np.ndarray:
    return np.clip(np.rint(np.nan_to_num(arr, nan=0.0)), 0, 255).astype(np.uint8)


def _sample_trilinear(client: S3ZarrClient, coords_xyz: np.ndarray, valid: np.ndarray, level: int = 2) -> np.ndarray:
    info = client.level_info(level)
    cz, cy, cx = info.chunks
    sz, sy, sx = info.shape
    p_all = np.asarray(coords_xyz, dtype=np.float64)
    out = np.full(p_all.shape[:2], np.nan, dtype=np.float32)
    m = np.isfinite(p_all).all(axis=-1) & np.asarray(valid, dtype=np.bool_)
    m &= (
        (p_all[..., 0] >= 0.0) & (p_all[..., 0] <= sx - 1.001)
        & (p_all[..., 1] >= 0.0) & (p_all[..., 1] <= sy - 1.001)
        & (p_all[..., 2] >= 0.0) & (p_all[..., 2] <= sz - 1.001)
    )
    if not m.any():
        return out
    p = p_all[m]
    z0, y0, x0 = np.floor(p[:, 2]).astype(np.int32), np.floor(p[:, 1]).astype(np.int32), np.floor(p[:, 0]).astype(np.int32)
    fz, fy, fx = p[:, 2] - z0, p[:, 1] - y0, p[:, 0] - x0
    cset: set[tuple[int, int, int]] = set()
    for dz in (0, 1):
        for dy in (0, 1):
            for dx in (0, 1):
                for u in np.unique(np.stack([(z0 + dz) // cz, (y0 + dy) // cy, (x0 + dx) // cx], axis=1), axis=0):
                    cset.add((int(u[0]), int(u[1]), int(u[2])))

    def _fetch(u: tuple[int, int, int]):
        a0, b0, c0 = u[0] * cz, u[1] * cy, u[2] * cx
        return u, client.read_3d_box(a0, min(a0 + cz, sz), b0, min(b0 + cy, sy), c0, min(c0 + cx, sx), level=level)

    cache: dict[tuple[int, int, int], np.ndarray] = {}
    with ThreadPoolExecutor(8) as ex:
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

    out[m] = (
        _g(z0, y0, x0) * (1.0 - fz) * (1.0 - fy) * (1.0 - fx)
        + _g(z0, y0, x0 + 1) * (1.0 - fz) * (1.0 - fy) * fx
        + _g(z0, y0 + 1, x0) * (1.0 - fz) * fy * (1.0 - fx)
        + _g(z0, y0 + 1, x0 + 1) * (1.0 - fz) * fy * fx
        + _g(z0 + 1, y0, x0) * fz * (1.0 - fy) * (1.0 - fx)
        + _g(z0 + 1, y0, x0 + 1) * fz * (1.0 - fy) * fx
        + _g(z0 + 1, y0 + 1, x0) * fz * fy * (1.0 - fx)
        + _g(z0 + 1, y0 + 1, x0 + 1) * fz * fy * fx
    ).astype(np.float32)
    cache.clear()
    return out


def _sample_slab_mip(
    client: S3ZarrClient,
    coords_xyz: np.ndarray,
    valid: np.ndarray,
    normals_xyz: np.ndarray,
    offsets_vox: np.ndarray,
    level: int = 2,
) -> np.ndarray:
    acc = np.full(valid.shape, -1.0, dtype=np.float32)
    for off in offsets_vox:
        x = _sample_trilinear(client, coords_xyz + float(off) * normals_xyz, valid, level=level)
        acc = np.where(np.isfinite(x), np.maximum(acc, x), acc)
    return np.where(acc >= 0.0, acc, np.nan)


def _pr_auc(y: np.ndarray, s: np.ndarray) -> float:
    yf = np.asarray(y, dtype=np.float64)
    sf = np.asarray(s, dtype=np.float64)
    n1 = float(yf.sum())
    if n1 <= 0.0:
        return float("nan")
    order = np.argsort(-sf, kind="mergesort")
    ys, ss = yf[order], sf[order]
    distinct = np.r_[np.where(np.diff(ss))[0], len(ss) - 1]
    tps = np.cumsum(ys)[distinct]
    fps = (1 + distinct) - tps
    prec = tps / (tps + fps)
    rec = tps / n1
    return float(np.sum((rec - np.r_[0.0, rec[:-1]]) * prec))


def _shared_cfgs() -> tuple[IsoSurfaceConfig, SlabPhaseConfig]:
    iso_cfg = IsoSurfaceConfig(
        voxel_um=L2_VOXEL_UM,
        step_u_um=153.6,
        step_v_um=153.6,
        enable_ct_ridge_lock=True,
        enable_bilayer_recto_snap=True,
        enable_arap_regularization=True,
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
    return iso_cfg, slab_cfg


def _ink_stats(arr: np.ndarray, valid: np.ndarray) -> dict[str, float]:
    vals = arr[valid & np.isfinite(arr)]
    if not len(vals):
        return {"mean": 0.0, "p95": 0.0, "p99": 0.0}
    return {
        "mean": round(float(np.mean(vals)), 2),
        "p95": round(float(np.percentile(vals, 95)), 2),
        "p99": round(float(np.percentile(vals, 99)), 2),
    }


def run_part_a() -> dict[str, Any]:
    t0 = time.perf_counter()
    ct_c = S3ZarrClient(CT_ZARR, max_memory_bytes=256 * 1024 * 1024)
    iso_cfg, slab_cfg = _shared_cfgs()
    iso_cfg = replace(iso_cfg, enable_local_l1_ribbon_snap=False)
    iso = extract_phase_isosurface_grid(
        ct_c, CTR_L2, cfg=iso_cfg, slab_cfg=slab_cfg,
        crop_lo_xyz=CROP_LO_L2, crop_hi_xyz=CROP_HI_L2, level=L2_LEVEL,
    )
    t_iso = time.perf_counter() - t0
    f_raw, _, _ = count_smooth_normal_flips(iso.points_xyz, iso.valid, sigma_cells=2.0)
    ref = refine_surface_coarse_to_fine(
        iso.points_xyz, iso.valid, ct_c,
        cfg=MultiscaleRefineConfig(
            coarse_level=L2_LEVEL, fine_level=L2_LEVEL,
            coarse_voxel_um=L2_VOXEL_UM, fine_voxel_um=L2_VOXEL_UM,
            enable_dp_snap=False, enable_autofocus=True, max_cache_mb=192.0,
        ),
        max_workers=8, use_native=True,
    )
    t_tot = time.perf_counter() - t0
    f_ref, _, _ = count_smooth_normal_flips(ref.points_refined_xyz, ref.valid, sigma_cells=2.0)
    rss = _rss_mb()
    del ct_c
    gc.collect()

    m_pub, _ = fetch_tifxyz_from_s3(PUB_MESH_PATH)
    pts_all, vm_all = m_pub.coords_xyz(), m_pub.valid_mask()
    mr0, mr1 = int(500 * 16 / 20), min(pts_all.shape[0], int(1300 * 16 / 20))
    mc0, mc1 = int(1500 * 16 / 20), min(pts_all.shape[1], int(2500 * 16 / 20))
    pub_xyz = pts_all[mr0:mr1:4, mc0:mc1:4].astype(np.float64) / 4.0
    pub_val = vm_all[mr0:mr1:4, mc0:mc1:4].copy()
    pub_nrm = compute_smooth_normals(pub_xyz, pub_val, sigma_cells=2.0)

    ci = S3ZarrClient(PUB_INKLABELS_PREFIX + "inklabels.zarr/", max_memory_bytes=64 * 1024 * 1024)
    cs = S3ZarrClient(PUB_INKLABELS_PREFIX + "supervision.zarr/", max_memory_bytes=64 * 1024 * 1024)
    lbl2 = ci.read_crop((slice(2000, 5200), slice(6000, 10000)), level="2")
    sup2 = cs.read_crop((slice(2000, 5200), slice(6000, 10000)), level="2")
    yy, xx = np.meshgrid(
        np.linspace(0, lbl2.shape[0] - 1, pub_xyz.shape[0]),
        np.linspace(0, lbl2.shape[1] - 1, pub_xyz.shape[1]),
        indexing="ij",
    )
    gt_ink = (ndimage.map_coordinates(lbl2, [yy, xx], order=0) > 127) & pub_val
    gt_sup = (ndimage.map_coordinates(sup2, [yy, xx], order=0) > 0) & pub_val

    ink_c = S3ZarrClient(INK_ZARR, max_memory_bytes=192 * 1024 * 1024)
    pub_ink_s0 = _sample_trilinear(ink_c, pub_xyz, pub_val, level=L2_LEVEL)
    pub_ink_slab = _sample_slab_mip(ink_c, pub_xyz, pub_val, pub_nrm, SLAB_OFFSETS_VOX_L2, level=L2_LEVEL)

    ref_nrm = compute_smooth_normals(ref.points_refined_xyz, ref.valid, sigma_cells=2.0)
    iso_native_ink_s0 = _sample_trilinear(ink_c, ref.points_refined_xyz, ref.valid, level=L2_LEVEL)
    iso_native_ink_slab = _sample_slab_mip(ink_c, ref.points_refined_xyz, ref.valid, ref_nrm, SLAB_OFFSETS_VOX_L2, level=L2_LEVEL)

    def _project_and_score(pts: np.ndarray, val: np.ndarray) -> tuple[dict[str, Any], np.ndarray, np.ndarray, np.ndarray]:
        d_pts, d_val, _ = densify_grid(pts, target_step_vox=4.0, valid=val)
        gv = np.asarray(d_val, dtype=np.bool_) & np.isfinite(d_pts).all(axis=-1)
        tree = cKDTree(d_pts[gv])
        fp = pub_xyz.reshape(-1, 3)
        fn = pub_nrm.reshape(-1, 3)
        pv = pub_val.reshape(-1)
        dq, iq = tree.query(fp, workers=4)
        delta = tree.data[iq] - fp
        dn = np.einsum("ij,ij->i", delta, fn)
        lat = np.sqrt(np.maximum(0.0, dq * dq - dn * dn))
        ok = pv & (lat <= 12.0) & (np.abs(dn) <= 18.75)
        proj = np.full(pub_xyz.shape, np.nan, dtype=np.float64)
        proj.reshape(-1, 3)[ok] = tree.data[iq][ok]
        cov = ok.reshape(pub_val.shape)
        s0 = _sample_trilinear(ink_c, proj, cov, level=L2_LEVEL)
        sl = _sample_slab_mip(ink_c, proj, cov, pub_nrm, SLAB_OFFSETS_VOX_L2, level=L2_LEVEL)
        ms_cov = gt_sup & cov
        ms_all = gt_sup & pub_val
        s0_all = np.where(cov, np.nan_to_num(s0, nan=0.0) / 255.0, 0.0)
        sl_all = np.where(cov, np.nan_to_num(sl, nan=0.0) / 255.0, 0.0)
        metrics = {
            "cov_on_pub": round(float(cov.sum() / max(int(pub_val.sum()), 1)), 4),
            "d_cov_med_um": round(float(np.median(dq[ok]) * L2_VOXEL_UM), 2) if ok.any() else None,
            "d_all_med_um": round(float(np.median(dq[pv]) * L2_VOXEL_UM), 2) if pv.any() else None,
            "s0_pr_auc_all": round(_pr_auc(gt_ink[ms_all], s0_all[ms_all]), 4),
            "slab_18um_pr_auc_all": round(_pr_auc(gt_ink[ms_all], sl_all[ms_all]), 4),
            "s0_pr_auc_cov": round(_pr_auc(gt_ink[ms_cov], np.nan_to_num(s0[ms_cov], nan=0.0) / 255.0), 4),
            "slab_18um_pr_auc_cov": round(_pr_auc(gt_ink[ms_cov], np.nan_to_num(sl[ms_cov], nan=0.0) / 255.0), 4),
            "s0_str": round(float(np.nanmean(s0[gt_ink & cov])), 2) if (gt_ink & cov).any() else 0.0,
            "slab_str": round(float(np.nanmean(sl[gt_ink & cov])), 2) if (gt_ink & cov).any() else 0.0,
        }
        return metrics, s0, sl, cov

    raw_metrics, raw_proj_s0, raw_proj_slab, raw_proj_val = _project_and_score(iso.points_xyz, iso.valid)
    ref_metrics, ref_proj_s0, ref_proj_slab, ref_proj_val = _project_and_score(ref.points_refined_xyz, ref.valid)

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        PART_A_NPZ,
        pub_xyz=pub_xyz.astype(np.float32),
        pub_valid=pub_val.astype(np.uint8),
        pub_ink_s0=_pack_u8(pub_ink_s0),
        pub_ink_slab=_pack_u8(pub_ink_slab),
        gt_ink=gt_ink.astype(np.uint8),
        gt_sup=gt_sup.astype(np.uint8),
        iso_raw_pts=iso.points_xyz.astype(np.float32),
        iso_raw_valid=iso.valid.astype(np.uint8),
        iso_raw_proj_ink_s0=_pack_u8(raw_proj_s0),
        iso_raw_proj_ink_slab=_pack_u8(raw_proj_slab),
        iso_raw_proj_valid=raw_proj_val.astype(np.uint8),
        iso_pts=ref.points_refined_xyz.astype(np.float32),
        iso_valid=ref.valid.astype(np.uint8),
        iso_normals=ref_nrm.astype(np.float32),
        iso_proj_ink_s0=_pack_u8(ref_proj_s0),
        iso_proj_ink_slab=_pack_u8(ref_proj_slab),
        iso_proj_valid=ref_proj_val.astype(np.uint8),
        iso_native_ink_s0=_pack_u8(iso_native_ink_s0),
        iso_native_ink_slab=_pack_u8(iso_native_ink_slab),
        ctr_l2=CTR_L2.astype(np.float64),
        crop_lo_l2=CROP_LO_L2.astype(np.int32),
        crop_hi_l2=CROP_HI_L2.astype(np.int32),
    )
    return {
        "npz_path": str(PART_A_NPZ.relative_to(TRACK_ROOT)),
        "grid_shape": [int(ref.valid.shape[0]), int(ref.valid.shape[1])],
        "pub_shape": [int(pub_val.shape[0]), int(pub_val.shape[1])],
        "area_raw_cm2": round(float(compute_surface_area_cm2(iso.points_xyz, iso.valid, L2_VOXEL_UM)), 2),
        "area_ref_cm2": round(float(compute_surface_area_cm2(ref.points_refined_xyz, ref.valid, L2_VOXEL_UM)), 2),
        "f_smooth_raw": int(f_raw),
        "f_smooth_ref": int(f_ref),
        "raw": raw_metrics,
        "refined": ref_metrics,
        "wall_iso_s": round(t_iso, 1),
        "wall_total_s": round(t_tot, 1),
        "peak_rss_mb": round(rss, 1),
        "diagnostics": {k: v for k, v in iso.diagnostics.items() if isinstance(v, (int, float, str, bool))},
    }


def run_part_b() -> dict[str, Any]:
    t0 = time.perf_counter()
    ct_c = S3ZarrClient(CT_ZARR, max_memory_bytes=256 * 1024 * 1024)
    iso_cfg, slab_cfg = _shared_cfgs()
    stack = extract_multiwrap_isosurface_stack(
        ct_c, CTR_L2, wrap_offsets=WRAP_OFFSETS, cfg=iso_cfg,
        slab_cfg=slab_cfg,
        crop_lo_xyz=CROP_LO_L2, crop_hi_xyz=CROP_HI_L2, level=L2_LEVEL,
        include_air_controls=True,
    )
    rss = _rss_mb()
    ink_c = S3ZarrClient(INK_ZARR, max_memory_bytes=192 * 1024 * 1024)

    slice_pack: dict[str, np.ndarray] = {
        "wrap_offsets": np.asarray(stack.wrap_offsets, dtype=np.int32),
        "air_depths": np.asarray(stack.air_control_depths, dtype=np.float32),
    }
    wrap_rows: list[dict[str, Any]] = []
    f_sm: list[int] = []
    areas: list[float] = []
    for off, pts_k, val_k in zip(stack.wrap_offsets, stack.layers_xyz, stack.valids):
        fc, _, _ = count_smooth_normal_flips(pts_k, val_k, sigma_cells=2.0)
        area_k = round(float(compute_surface_area_cm2(pts_k, val_k, L2_VOXEL_UM)), 2)
        nrm_k = compute_smooth_normals(pts_k, val_k, sigma_cells=2.0)
        ct_k = _sample_trilinear(ct_c, pts_k, val_k, level=L2_LEVEL)
        ink_k = _sample_trilinear(ink_c, pts_k, val_k, level=L2_LEVEL)
        ink_sl_k = _sample_slab_mip(ink_c, pts_k, val_k, nrm_k, SLAB_OFFSETS_VOX_L2, level=L2_LEVEL)
        dtag = f"k_{int(off):+d}"
        slice_pack[f"{dtag}__ct"] = _pack_u8(ct_k)
        slice_pack[f"{dtag}__ink_s0"] = _pack_u8(ink_k)
        slice_pack[f"{dtag}__ink_slab"] = _pack_u8(ink_sl_k)
        slice_pack[f"{dtag}__valid"] = val_k.astype(np.uint8)
        f_sm.append(int(fc))
        areas.append(area_k)
        wrap_rows.append({
            "depth": float(off),
            "shape": [int(val_k.shape[0]), int(val_k.shape[1])],
            "area_cm2": area_k,
            "f_smooth": int(fc),
            "ct_mean": round(float(np.nanmean(ct_k[val_k])), 2) if val_k.any() else 0.0,
            "ink_s0": _ink_stats(ink_k, val_k),
            "ink_slab": _ink_stats(ink_sl_k, val_k),
        })

    air_rows: list[dict[str, Any]] = []
    for mid_d, pts_m, val_m, nrm_m in zip(
        stack.air_control_depths, stack.air_control_xyz, stack.air_control_valids, stack.air_control_normals
    ):
        ct_m = _sample_trilinear(ct_c, pts_m, val_m, level=L2_LEVEL)
        ink_m = _sample_trilinear(ink_c, pts_m, val_m, level=L2_LEVEL)
        ink_sl_m = _sample_slab_mip(ink_c, pts_m, val_m, nrm_m, SLAB_OFFSETS_VOX_L2, level=L2_LEVEL)
        dtag = f"mid_{float(mid_d):+.1f}".replace(".", "p")
        slice_pack[f"{dtag}__ct"] = _pack_u8(ct_m)
        slice_pack[f"{dtag}__ink_s0"] = _pack_u8(ink_m)
        slice_pack[f"{dtag}__ink_slab"] = _pack_u8(ink_sl_m)
        slice_pack[f"{dtag}__valid"] = val_m.astype(np.uint8)
        air_rows.append({
            "depth": float(mid_d),
            "shape": [int(val_m.shape[0]), int(val_m.shape[1])],
            "ct_mean": round(float(np.nanmean(ct_m[val_m])), 2) if val_m.any() else 0.0,
            "ink_s0": _ink_stats(ink_m, val_m),
            "ink_slab": _ink_stats(ink_sl_m, val_m),
        })

    del ct_c, ink_c
    gc.collect()
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(PART_B_NPZ, **slice_pack)
    diag = stack.diagnostics if isinstance(stack.diagnostics, dict) else {}
    return {
        "npz_path": str(PART_B_NPZ.relative_to(TRACK_ROOT)),
        "n_wraps": len(stack.layers_xyz),
        "total_area_cm2": round(float(stack.total_area_cm2), 2),
        "areas_cm2": areas,
        "f_smooth_sigma2_per_wrap": f_sm,
        "min_sep_um": diag.get("min_wrap_separation_um", diag.get("min_sep_um")),
        "n_crossings": diag.get("inter_wrap_crossings", diag.get("crossings")),
        "wraps": wrap_rows,
        "air_controls": air_rows,
        "wall_s": round(time.perf_counter() - t0, 1),
        "peak_rss_mb": round(rss, 1),
        "diagnostics": {k: v for k, v in diag.items() if isinstance(v, (int, float, str, bool))},
    }


def main() -> int:
    CACHE_TMP.mkdir(parents=True, exist_ok=True)
    mode = sys.argv[1] if len(sys.argv) > 1 else "all"
    if mode == "part_a":
        res = run_part_a()
        (CACHE_TMP / "part_a.json").write_text(json.dumps(res, indent=2))
        print(json.dumps({"part_a_area_ref_cm2": res["area_ref_cm2"], "f_smooth_ref": res["f_smooth_ref"], "refined": res["refined"], "rss_mb": res["peak_rss_mb"]}))
        return 0
    if mode == "part_b":
        res = run_part_b()
        (CACHE_TMP / "part_b.json").write_text(json.dumps(res, indent=2))
        print(json.dumps({"part_b_total_area_cm2": res["total_area_cm2"], "f_smooth": res["f_smooth_sigma2_per_wrap"], "crossings": res["n_crossings"], "rss_mb": res["peak_rss_mb"]}))
        return 0
    # Run both in isolated subprocesses for clean per-part RSS measurement
    for m in ("part_a", "part_b"):
        cp = subprocess.run([sys.executable, __file__, m], check=True)
        assert cp.returncode == 0
    pa = json.loads((CACHE_TMP / "part_a.json").read_text())
    pb = json.loads((CACHE_TMP / "part_b.json").read_text())
    summary = {
        "schema": "full_passage_isosurface_v6_capture",
        "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "recto_snap_version": "6.0.0",
        "scroll": "PHercParis4",
        "volume_id": "20260411134726",
        "segment_ref": "20231012184424",
        "public_scroll_only": True,
        "part_a_l2": pa,
        "part_b_5wrap": pb,
    }
    SUMMARY_JSON.write_text(json.dumps(summary, indent=2) + "\n")
    print(f"[done] Wrote {SUMMARY_JSON}, {PART_A_NPZ}, {PART_B_NPZ}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
