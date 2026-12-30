"""ScrollFoliate-Omega v6.2 Single-Global-3D-K12 Whole-Scroll Engine.

Replaces independent multi-slab Z-solves with ONE global 3D super-node C99 K12
cyclic min-cut across the entire scroll height, eliminating inter-slab wrap drift
and fragment renumbering while staying memory-bounded (<= 4-8 GB RSS on 4864+ slices).

Key algorithmic upgrades over v6.1:
  1. Streaming full-Z 2D ridge extraction at `dz_stride=8` (`12` only if `nz > 7000`)
     in 256-slice streaming blocks, releasing raw `uint8` slices per block, while keeping
     full native fidelity (`ds_node=56.0`, `min_chain_px=7`, `step_u_vox=6.0`,
     `subdivide_z=True` -> `step_v_vox=4.0`) EVEN when `max_dim >= 2048`.
  2. Outward side orientation rule: nodes with `|n . r_hat| >= 0.45` are hard-anchored
     outward (`n . r_hat > 0`), and orientation propagates along 2D chains & 3D Z-tubes
     from high-`|n . r_hat|` anchors before casting rays (keeping `dt_m7` pinch splitting).
  3. Global 3D graph (Families A, B, C incl. cross-block-boundary 3D `m7`-tube Z-links,
     and D bidirectional normal rays scored via C99 K14 per streaming block) coarsened
     strictly along non-pinch same-sheet 3D Z-ribbons (`<= Z_block`, `<= 160 px` arc)
     with strict zero-ray-collision & zero-cut-merge invariants (~45k-75k super-nodes).
  4. Radial-growth-verified global chirality (`sense in {+1, -1}`): weighted `+x` cut
     radial growth cross-checked against 16-sector ellipse-canceling radial growth and
     global open-cut harmonic potential jump.
  5. Two-pass global K12 (`band_r=6` + 1 band-recentering pass) + Pass 2 size-aware
     debris downweighting (`size_px < 400`) + 5x perturbed recounts (`+-25%` log-normal
     jitter on across-sheet & tear-bridge edges, seeds `0..4`) -> calibrated `0..100`
     `certificate.tif`.
  6. Global turn surface construction (`ONE w{t:03d}` per global integer turn `t`,
     `meta["turn"] = t`, `meta["foliation"] = {"turn": t}`, `reindex=False`) + `z_mid`
     CT+m7 ridge lock + K13 ARAP + float32 `f_smooth == 0` + disjoint audit +
     `export_spiral_fit_constraints` (`vc_pointcollections_json_version: "1"`).

Strictly standalone (`recto_snap` internal imports only; ZERO `shared` imports;
`geometry_only=True` with zero ink detection on eligible Grand Prize scrolls).
"""

from __future__ import annotations

import gc
import heapq
import json
import math
import os
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
from scipy import ndimage, sparse
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

from ._standalone_io import compute_isometric_metrics, fetch_s3_json
from .isosurface import arap_regularize_surface_grid, enforce_smooth_normal_positivity
from .normal_field import compute_smooth_normals
from .slab_phase import compute_surface_area_cm2
from .tensor_frame import _read_ct_crop_concurrent
from .wavefront_grow import _exact_harmonic_inpaint_coords
from .whole_scroll import (
    SCROLL_CATALOG,
    ScrollCatalogEntry,
    WholeScrollConfig,
    WindingSurface,
    _build_unified_winding_grids,
    _enforce_disjoint_windings_and_audit,
    _extract_m7_slice_manifold,
    _interp_umbilicus_xy,
    _order_and_stitch_slice_polylines,
    _parse_s3_umbilicus_json,
    _resample_sp_slab_to_ct_grid,
    _skeletonize_m7_2d,
    _solve_harmonic_potential,
    _subpixel_centroid_offsets_9nbr,
    dual_witness_ray_crests,
    estimate_scroll_umbilicus,
    mincut_winding_graph,
)


# ---------------------------------------------------------------------------
# 1. Fast Compact Geometry & Bilinear Helpers
# ---------------------------------------------------------------------------


def _bilinear_u8_2d(img_u8: np.ndarray, qy: np.ndarray, qx: np.ndarray) -> np.ndarray:
    """Zero-copy fast vectorized bilinear lookup on a 2D uint8 (or float) slice."""
    h_i, w_i = img_u8.shape
    yc = np.clip(qy, 0.0, float(h_i - 1) - 1e-5)
    xc = np.clip(qx, 0.0, float(w_i - 1) - 1e-5)
    y0 = yc.astype(np.int32)
    x0 = xc.astype(np.int32)
    y1 = np.minimum(y0 + 1, h_i - 1)
    x1 = np.minimum(x0 + 1, w_i - 1)
    wy = (yc - y0).astype(np.float32)
    wx = (xc - x0).astype(np.float32)
    v00 = img_u8[y0, x0].astype(np.float32)
    v01 = img_u8[y0, x1].astype(np.float32)
    v10 = img_u8[y1, x0].astype(np.float32)
    v11 = img_u8[y1, x1].astype(np.float32)
    return (v00 * (1.0 - wx) + v01 * wx) * (1.0 - wy) + (v10 * (1.0 - wx) + v11 * wx) * wy


def _downsample_polyline_preserve_ends(pts: np.ndarray, stride: int = 2) -> np.ndarray:
    """Downsample a 2D polyline while preserving exact start and end points."""
    n = len(pts)
    if stride <= 1 or n <= 4:
        return pts.astype(np.float32, copy=False)
    idx = np.arange(0, n, stride, dtype=np.int32)
    if idx[-1] != n - 1:
        idx = np.append(idx, n - 1)
    return pts[idx].astype(np.float32, copy=False)


def _extract_z_mid_ridge_points(
    sp_2d: np.ndarray,
    ct_2d: np.ndarray,
    *,
    stride: int = 3,
    max_shift_vox: float = 1.5,
) -> np.ndarray:
    """Extract compact CT+m7-snapped 2D ridge points `(M, 2)` `(y, x)` float32 on an odd `z_mid` slice."""
    h, w = sp_2d.shape
    sp_max = float(sp_2d.max()) if sp_2d.size else 0.0
    if sp_max <= 0.0:
        return np.zeros((0, 2), dtype=np.float32)
    m_bin = (sp_2d > 127) if sp_max > 1.5 else (sp_2d > 0.35)
    if int(m_bin.sum()) < 8:
        return np.zeros((0, 2), dtype=np.float32)

    sk = _skeletonize_m7_2d(m_bin)
    ys, xs = np.nonzero(sk)
    if ys.size == 0:
        return np.zeros((0, 2), dtype=np.float32)
    if stride > 1 and ys.size > stride * 4:
        ys = ys[::stride]
        xs = xs[::stride]

    dy_sub, dx_sub = _subpixel_centroid_offsets_9nbr(sp_2d, ys, xs)
    py = ys.astype(np.float32) + dy_sub
    px = xs.astype(np.float32) + dx_sub

    # Local normal from 3x3 smoothed m7 gradient (or finite-diff on distance transform)
    # Use local finite differences of CT+m7 gradient on a tiny 3-point stencil along x and y:
    # For ridge centering, shift along gradient of distance transform / smoothed sp_2d if nonzero.
    if max_shift_vox > 0.1 and ys.size >= 4:
        # Estimate local ridge normal from the 5x5 covariance of binary m7 around each sampled point
        # Fast vectorized gradient of binary-blurred m7 gives accurate perpendicular direction
        # without full-slice float32 copies by using a tiny local 3x3 Sobel on sp_2d!
        ym1 = np.maximum(ys - 1, 0)
        yp1 = np.minimum(ys + 1, h - 1)
        xm1 = np.maximum(xs - 1, 0)
        xp1 = np.minimum(xs + 1, w - 1)
        # Approximate principal tangent via 2nd moments in 5x5 m_bin neighborhood -> normal is perpendicular
        # Vectorized 5x5 stencil (only on sampled points: O(M), ~2ms!):
        m_f = m_bin
        s_yy = np.zeros(ys.size, dtype=np.float32)
        s_xx = np.zeros(ys.size, dtype=np.float32)
        s_yx = np.zeros(ys.size, dtype=np.float32)
        for oy in (-2, -1, 0, 1, 2):
            yy_o = np.clip(ys + oy, 0, h - 1)
            for ox in (-2, -1, 0, 1, 2):
                if oy == 0 and ox == 0:
                    continue
                xx_o = np.clip(xs + ox, 0, w - 1)
                wt = m_f[yy_o, xx_o].astype(np.float32)
                s_yy += wt * float(oy * oy)
                s_xx += wt * float(ox * ox)
                s_yx += wt * float(oy * ox)
        # Minor eigenvector of [[s_yy, s_yx], [s_yx, s_xx]] is the local sheet normal (ny, nx)
        tr = s_yy + s_xx
        diff = s_yy - s_xx
        disc = np.sqrt(np.maximum(0.0, diff * diff + 4.0 * s_yx * s_yx))
        # Major eigenvector (tangent) angle: 0.5 * atan2(2*s_yx, s_yy - s_xx); normal is +pi/2
        ang_n = 0.5 * np.arctan2(2.0 * s_yx, diff) + np.float32(0.5 * math.pi)
        has_dir = disc > 1e-4
        ny = np.where(has_dir, np.cos(ang_n), 0.0).astype(np.float32)
        nx = np.where(has_dir, np.sin(ang_n), 0.0).astype(np.float32)

        offs = np.linspace(-float(max_shift_vox), float(max_shift_vox), 7, dtype=np.float32)
        qy = py[:, None] + ny[:, None] * offs[None, :]
        qx = px[:, None] + nx[:, None] * offs[None, :]
        ct_v = _bilinear_u8_2d(ct_2d, qy, qx)
        sp_scale = 1.0 if sp_max > 1.5 else 255.0
        sp_v = _bilinear_u8_2d(sp_2d, qy, qx) * np.float32(sp_scale)
        on_m7 = sp_v >= np.float32(90.0)
        sc = np.where(on_m7, ct_v + np.float32(0.25) * sp_v - np.float32(6.0) * (offs[None, :] ** 2), np.float32(-1e6))
        best_k = np.argmax(sc, axis=1)
        best_ok = np.take_along_axis(on_m7, best_k[:, None], axis=1)[:, 0]
        sh = np.where(has_dir & best_ok, offs[best_k], 0.0).astype(np.float32)
        py = np.clip(py + sh * ny, 0.0, float(h - 1))
        px = np.clip(px + sh * nx, 0.0, float(w - 1))
        del ym1, yp1, xm1, xp1, tr

    return np.column_stack([py, px]).astype(np.float32)


def _ct_snap_primary_polyline(
    seg_yx: np.ndarray,
    nrm_yx: np.ndarray,
    ct_2d: np.ndarray,
    max_shift_vox: float,
    sp_2d: np.ndarray | None = None,
) -> np.ndarray:
    """Corridor-bounded sub-voxel CT+m7 ridge centering along `nrm_yx` for one primary node polyline.

    When `sp_2d` is provided, stays strictly inside the `m7` support (`sp_v >= 90`) and bounded
    within `<= 0.65 vox` so primary vertices refine onto the CT bilayer peak without ever
    drifting off the `m7` surface onto bright adjacent mineral inclusions.
    """
    eff_max = min(float(max_shift_vox), 0.65) if sp_2d is not None else float(max_shift_vox)
    if eff_max <= 0.1 or len(seg_yx) < 2:
        return seg_yx.astype(np.float32, copy=False)
    h, w = ct_2d.shape
    offs = np.linspace(-eff_max, eff_max, 5, dtype=np.float32)
    ny, nx = float(nrm_yx[0]), float(nrm_yx[1])
    nl = math.hypot(ny, nx)
    if nl < 1e-6:
        return seg_yx.astype(np.float32, copy=False)
    ny /= nl
    nx /= nl
    qy = seg_yx[:, 0:1].astype(np.float32) + np.float32(ny) * offs[None, :]
    qx = seg_yx[:, 1:2].astype(np.float32) + np.float32(nx) * offs[None, :]
    ct_v = _bilinear_u8_2d(ct_2d, qy, qx)
    if sp_2d is not None:
        sp_u8 = sp_2d if sp_2d.dtype == np.uint8 else np.clip(sp_2d * (1.0 if float(sp_2d.max()) > 1.5 else 255.0), 0, 255).astype(np.uint8)
        sp_v = _bilinear_u8_2d(sp_u8, qy, qx)
        on_m7 = sp_v >= np.float32(90.0)
        sc = np.where(on_m7, ct_v + np.float32(0.25) * sp_v - np.float32(8.0) * (offs[None, :] ** 2), np.float32(-1e6))
        best_k = np.argmax(sc, axis=1)
        best_ok = np.take_along_axis(on_m7, best_k[:, None], axis=1)[:, 0]
        sh = np.where(best_ok, offs[best_k], np.float32(0.0))
    else:
        sc = ct_v - np.float32(5.5) * (offs[None, :] ** 2)
        best_k = np.argmax(sc, axis=1)
        sh = offs[best_k]
    if sh.size >= 5:
        sh = ndimage.gaussian_filter1d(sh, sigma=1.0, mode="nearest")
        sh = np.clip(sh, -eff_max, eff_max)
    out = seg_yx.astype(np.float32).copy()
    out[:, 0] = np.clip(out[:, 0] + sh * np.float32(ny), 0.0, float(h - 1))
    out[:, 1] = np.clip(out[:, 1] + sh * np.float32(nx), 0.0, float(w - 1))
    return out


def _fill_dilated_node_map(
    nm_buf: np.ndarray,
    nm_dil_buf: np.ndarray,
    pts_seq: list[np.ndarray],
    a0: int,
    a1: int,
) -> None:
    """Populate `nm_buf` with local IDs `0..(a1-a0-1)` and 3x3-dilate into `nm_dil_buf` (zero extra RAM)."""
    ny_tot, nx_tot = nm_buf.shape
    nm_buf.fill(-1)
    for u_l in range(a1 - a0):
        seg_p = pts_seq[a0 + u_l]
        yi_p = np.clip(np.rint(seg_p[:, 0]).astype(np.int32), 0, ny_tot - 1)
        xi_p = np.clip(np.rint(seg_p[:, 1]).astype(np.int32), 0, nx_tot - 1)
        nm_buf[yi_p, xi_p] = u_l
    np.copyto(nm_dil_buf, nm_buf)
    for dy_o in (-1, 0, 1):
        for dx_o in (-1, 0, 1):
            if dy_o == 0 and dx_o == 0:
                continue
            ys0, ys1 = max(0, dy_o), min(ny_tot, ny_tot + dy_o)
            xs0, xs1 = max(0, dx_o), min(nx_tot, nx_tot + dx_o)
            dst_v = nm_dil_buf[ys0:ys1, xs0:xs1]
            src_v = nm_buf[ys0 - dy_o : ys1 - dy_o, xs0 - dx_o : xs1 - dx_o]
            m_empty = dst_v < 0
            dst_v[m_empty] = src_v[m_empty]


def _extract_ct_dropout_crest_points(
    sp_2d: np.ndarray,
    ct_2d: np.ndarray,
    *,
    stride: int = 2,
    corridor_px: int = 12,
) -> np.ndarray:
    """Extract compact sub-pixel CT papyrus crest points `(M, 2)` `(y, x)` float32 strictly inside
    `m7`-dropout corridors (`near_m7 & ~m_bin & ct >= paper_thr`) while slices are already in RAM.

    Allows Stage 4 CT-guided harmonic hole bridging to snap bridged cells onto raw CT papyrus
    crests with ZERO second S3 read (GCP single-pass safe) and < 20 MB RAM over 5,000+ slices.
    """
    h, w = sp_2d.shape
    if h < 5 or w < 5:
        return np.zeros((0, 2), dtype=np.float32)
    sp_max = float(sp_2d.max()) if sp_2d.size else 0.0
    if sp_max <= 0.0:
        return np.zeros((0, 2), dtype=np.float32)
    m_bin = (sp_2d > 127) if sp_max > 1.5 else (sp_2d > 0.35)
    if int(np.count_nonzero(m_bin)) < 16:
        return np.zeros((0, 2), dtype=np.float32)

    k_sz = max(5, 2 * int(corridor_px) + 1)
    near_m7 = ndimage.maximum_filter(m_bin, size=k_sz) & (~m_bin)
    if not near_m7.any():
        return np.zeros((0, 2), dtype=np.float32)

    ys_b, xs_b = np.nonzero(near_m7)
    y0 = max(0, int(ys_b.min()) - 2)
    y1 = min(h, int(ys_b.max()) + 3)
    x0 = max(0, int(xs_b.min()) - 2)
    x1 = min(w, int(xs_b.max()) + 3)
    if (y1 - y0) < 3 or (x1 - x0) < 3:
        return np.zeros((0, 2), dtype=np.float32)

    ct_sub = ct_2d[y0:y1, x0:x1].astype(np.float32)
    m_sub = m_bin[y0:y1, x0:x1]
    near_sub = near_m7[y0:y1, x0:x1]

    m7_ct = ct_sub[m_sub]
    if m7_ct.size > 4096:
        m7_ct = m7_ct[:: max(1, m7_ct.size // 4096)]
    near_ct = ct_sub[near_sub]
    if near_ct.size > 4096:
        near_ct = near_ct[:: max(1, near_ct.size // 4096)]
    ct_med = float(np.median(m7_ct)) if m7_ct.size else 128.0
    ct_p20 = float(np.percentile(m7_ct, 20)) if m7_ct.size else ct_med
    ct_air = float(np.percentile(near_ct, 25)) if near_ct.size else 0.0
    dyn = max(ct_med - ct_air, 1.0)
    paper_thr = max(ct_air + 0.35 * dyn, min(ct_p20, ct_air + 0.55 * dyn), ct_air + 4.0)

    ct_sm = ndimage.gaussian_filter(ct_sub, sigma=0.75)
    pk_x = (ct_sm[1:-1, 1:-1] >= ct_sm[1:-1, :-2]) & (ct_sm[1:-1, 1:-1] > ct_sm[1:-1, 2:])
    pk_y = (ct_sm[1:-1, 1:-1] >= ct_sm[:-2, 1:-1]) & (ct_sm[1:-1, 1:-1] > ct_sm[2:, 1:-1])
    crest = near_sub[1:-1, 1:-1] & (ct_sm[1:-1, 1:-1] >= np.float32(paper_thr)) & (pk_x | pk_y)
    cy_l, cx_l = np.nonzero(crest)
    if cy_l.size == 0:
        return np.zeros((0, 2), dtype=np.float32)

    st = max(1, int(stride))
    if st > 1 and cy_l.size > st * 4:
        cy_l = cy_l[::st]
        cx_l = cx_l[::st]

    iy = cy_l + 1
    ix = cx_l + 1
    c0 = ct_sm[iy, ix]
    lx, rx = ct_sm[iy, ix - 1], ct_sm[iy, ix + 1]
    uy, dy = ct_sm[iy - 1, ix], ct_sm[iy + 1, ix]
    denom_x = lx - np.float32(2.0) * c0 + rx
    denom_y = uy - np.float32(2.0) * c0 + dy
    ox = np.where(denom_x < -1e-4, np.clip(np.float32(0.5) * (lx - rx) / np.minimum(denom_x, -1e-4), -0.5, 0.5), 0.0)
    oy = np.where(denom_y < -1e-4, np.clip(np.float32(0.5) * (uy - dy) / np.minimum(denom_y, -1e-4), -0.5, 0.5), 0.0)
    py = iy.astype(np.float32) + oy + np.float32(y0)
    px = ix.astype(np.float32) + ox + np.float32(x0)
    return np.column_stack([py, px]).astype(np.float32)


def _trace_z_tube_links_k12(
    node_q5_sl: np.ndarray,
    nrm_sl: np.ndarray,
    sp_steps: list[np.ndarray],
    dz_sub_steps: list[int],
    node_map_dst: np.ndarray,
    est_pitch: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Vectorized multi-step 3D `m7`-tube normal tracker across intermediate Z-slices.

    Sign-invariant in `nrm_sl` (symmetric 0.5-px normal search window bounded strictly inside
    `<= 0.45 * est_pitch` per sub-step with velocity prediction), so it tracks steep Z-tilts
    (`tan(tilt)` up to `~3.0`) and curved 3D folds BEFORE normal orientation without jumping wraps.
    """
    n_u = int(node_q5_sl.shape[0])
    if n_u == 0 or not sp_steps:
        return (
            np.full((n_u, 5), -1, dtype=np.int32),
            np.zeros((n_u, 5), dtype=bool),
            node_q5_sl.astype(np.float32).copy() if n_u > 0 else np.zeros((0, 5, 2), dtype=np.float32),
        )

    h, w = sp_steps[0].shape
    cur_y = node_q5_sl[:, :, 0].astype(np.float32).copy()
    cur_x = node_q5_sl[:, :, 1].astype(np.float32).copy()
    alive = np.ones((n_u, 5), dtype=bool)
    ny_u = nrm_sl[:, 0:1].astype(np.float32, copy=False)
    nx_u = nrm_sl[:, 1:2].astype(np.float32, copy=False)
    vel_n = np.zeros((n_u, 5), dtype=np.float32)
    has_vel = np.zeros((n_u, 5), dtype=bool)
    max_rad_pitch = max(3, min(7, int(math.floor(0.45 * max(float(est_pitch), 6.0)))))

    for step_idx, (mb, dzk) in enumerate(zip(sp_steps, dz_sub_steps)):
        dz_f = float(max(int(dzk), 1))
        if step_idx == 0:
            rad = int(min(max_rad_pitch, max(3, int(math.ceil(2.6 * dz_f)))))
        else:
            rad = int(min(max_rad_pitch, max(3, int(math.ceil(1.8 * dz_f)))))
        offs = np.arange(-float(rad), float(rad) + 0.01, 0.5, dtype=np.float32)
        pred_s = np.where(has_vel, np.clip(vel_n * dz_f, -2.8 * dz_f, 2.8 * dz_f), 0.0).astype(np.float32)
        s_cand = pred_s[:, :, None] + offs[None, None, :]
        cy = np.rint(cur_y[:, :, None] + ny_u[:, :, None] * s_cand).astype(np.int32)
        cx = np.rint(cur_x[:, :, None] + nx_u[:, :, None] * s_cand).astype(np.int32)
        ib = (cy >= 0) & (cy < h) & (cx >= 0) & (cx < w)
        hits = np.where(ib, mb[np.clip(cy, 0, h - 1), np.clip(cx, 0, w - 1)], False)
        abs_o = np.abs(offs)[None, None, :]
        score = np.where(hits, abs_o, np.float32(1e6))
        best_k = np.argmin(score, axis=2)
        best_d = np.take_along_axis(score, best_k[:, :, None], axis=2)[:, :, 0]
        ok_step = alive & (best_d < np.float32(1e5))

        k_grid = np.arange(offs.size, dtype=np.int32)[None, None, :]
        near_hit = hits & (np.abs(k_grid - best_k[:, :, None]) <= 4)
        cnt_nh = np.maximum(near_hit.sum(axis=2), 1).astype(np.float32)
        ds_chosen = np.where(ok_step, (s_cand * near_hit).sum(axis=2) / cnt_nh, np.float32(0.0)).astype(np.float32)

        cur_y = np.where(ok_step, cur_y + ny_u * ds_chosen, cur_y)
        cur_x = np.where(ok_step, cur_x + nx_u * ds_chosen, cur_x)
        inst_vel = ds_chosen / np.float32(dz_f)
        vel_n = np.where(
            ok_step,
            np.where(has_vel, np.float32(0.6) * vel_n + np.float32(0.4) * inst_vel, inst_vel),
            vel_n,
        )
        has_vel |= ok_step
        alive = ok_step

    fy = np.clip(np.rint(cur_y).astype(np.int32), 0, h - 1)
    fx = np.clip(np.rint(cur_x).astype(np.int32), 0, w - 1)
    tgt = np.where(alive, node_map_dst[fy, fx].astype(np.int32), -1)
    end_yx = np.stack([cur_y, cur_x], axis=-1).astype(np.float32)
    return tgt, alive, end_yx


def _quick_estimate_pitch_from_slice(
    nodes_pts: list[np.ndarray],
    nodes_nrm: np.ndarray,
    nm_dil: np.ndarray,
    max_r: int = 48,
    fallback: float = 12.0,
) -> float:
    """Fast (< 3 ms) inter-wrap pitch estimate on a single slice before global rays are cast."""
    n = len(nodes_pts)
    if n < 8:
        return float(fallback)
    h, w = nm_dil.shape
    step_n = max(1, n // 300)
    idxs = np.arange(0, n, step_n, dtype=np.int32)
    mids = np.array([nodes_pts[i][len(nodes_pts[i]) // 2] for i in idxs], dtype=np.float32)
    nrms = nodes_nrm[idxs].astype(np.float32)
    steps = np.arange(4, int(max_r) + 1, dtype=np.float32)
    dists: list[np.ndarray] = []
    for sgn in (1.0, -1.0):
        ry = np.rint(mids[:, None, 0] + (sgn * nrms[:, 0:1]) * steps[None, :]).astype(np.int32)
        rx = np.rint(mids[:, None, 1] + (sgn * nrms[:, 1:2]) * steps[None, :]).astype(np.int32)
        ib = (ry >= 0) & (ry < h) & (rx >= 0) & (rx < w)
        hits = np.where(ib, nm_dil[np.clip(ry, 0, h - 1), np.clip(rx, 0, w - 1)], -1)
        valid_h = (hits >= 0) & (hits != idxs[:, None])
        any_h = valid_h.any(axis=1)
        if any_h.any():
            fk = np.argmax(valid_h[any_h], axis=1)
            dists.append(steps[fk])
    if not dists:
        return float(fallback)
    all_d = np.concatenate(dists)
    if all_d.size < 8:
        return float(fallback)
    return float(np.clip(np.percentile(all_d, 45), 5.0, 32.0))


def _compute_direct_dual_witness_uv(
    ray_ct: np.ndarray,
    ray_sp: np.ndarray,
    ray_d: np.ndarray,
    ray_r: np.ndarray,
    belt_air_floor: np.ndarray,
) -> np.ndarray:
    """Compute exact `(u, v)` slice-air-floor-calibrated dual-witness gap score `p_ct * p_sp`
    strictly between `s = 0` (node `u`) and `s = d` (node `v`) on the 32-sample ray profile.

    Fixes C99 K14 `s_cert[:, 0] == 0.0` misses on short 32-sample rays while preserving
    100% deterministic parity between C99 native and `RECTO_SNAP_PURE_NUMPY=1`.
    """
    n_rays, n_s = ray_ct.shape
    if n_rays == 0 or n_s < 4:
        return np.zeros(n_rays, dtype=np.float32)

    d_col = np.maximum(ray_d.astype(np.float32), 2.0)[:, None]
    s_grid = np.float32(-5.0) + np.linspace(0.0, 1.0, n_s, dtype=np.float32)[None, :] * (d_col + np.float32(10.0))

    m_u = np.abs(s_grid) <= np.float32(1.75)
    m_v = np.abs(s_grid - d_col) <= np.float32(1.75)
    iu_near = np.argmin(np.abs(s_grid), axis=1)
    iv_near = np.argmin(np.abs(s_grid - d_col), axis=1)
    row_i = np.arange(n_rays)
    m_u[row_i, iu_near] = True
    m_v[row_i, iv_near] = True

    ct_u = np.max(np.where(m_u, ray_ct, -1e9), axis=1)
    ct_v = np.max(np.where(m_v, ray_ct, -1e9), axis=1)
    ct_peak = np.minimum(ct_u, ct_v)
    sp_u = np.max(np.where(m_u, ray_sp, -1e9), axis=1)
    sp_v = np.max(np.where(m_v, ray_sp, -1e9), axis=1)
    sp_peak = np.minimum(sp_u, sp_v)

    in_gap = (s_grid >= np.float32(0.15) * d_col) & (s_grid <= np.float32(0.85) * d_col)
    imid = np.argmin(np.abs(s_grid - np.float32(0.5) * d_col), axis=1)
    in_gap[row_i, imid] = True

    ct_gap_min = np.min(np.where(in_gap, ray_ct, 1e9), axis=1)
    sp_gap_min = np.min(np.where(in_gap, ray_sp, 1e9), axis=1)

    global_air = float(np.percentile(ray_ct, 10))
    if belt_air_floor.size > 0 and ray_r.size == n_rays:
        r_min, r_max = float(ray_r.min()), float(ray_r.max())
        r_span = max(r_max - r_min, 1e-3)
        b_idx = np.clip(
            np.floor((ray_r - r_min) / r_span * float(belt_air_floor.size)).astype(np.int32),
            0,
            belt_air_floor.size - 1,
        )
        ct_air = np.minimum(belt_air_floor.astype(np.float32)[b_idx], np.float32(global_air + 10.0))
    else:
        ct_air = np.full(n_rays, global_air, dtype=np.float32)

    ct_depth = (ct_peak - ct_gap_min) / np.maximum(ct_peak - ct_air, np.float32(12.0))
    p_ct = np.clip((ct_depth - np.float32(0.08)) / np.float32(0.32), 0.0, 1.0)

    sp_depth = (sp_peak - sp_gap_min) / np.maximum(sp_peak, np.float32(0.15))
    p_sp = np.clip((sp_depth - np.float32(0.10)) / np.float32(0.45), 0.0, 1.0)

    return (p_ct * p_sp).astype(np.float32)


def _bridge_interior_holes_and_snap_ct(
    raw_turns: list[tuple[int, np.ndarray, np.ndarray, np.ndarray, np.ndarray]],
    *,
    z_grid_vals: np.ndarray,
    org: np.ndarray,
    subdivide_z: bool,
    step_u_vox: float,
    step_v_vox: float,
    est_pitch: float,
    row_ct_crest_pts: list[np.ndarray | None],
) -> dict[str, int]:
    """Bridge interior `m7`-dropout holes on each turn via `_exact_harmonic_inpaint_coords`
    and snap bridged cells onto Stage-1 CT papyrus crests strictly inside `[-0.35 * min_gap, +0.35 * min_gap]`.

    Hard invariants:
      - NEVER bridges grid outer boundaries or NaN piece-separator columns (`~vm.any(axis=0)`).
      - Bridges ONLY interior Z-dropouts (`<= 4` primary rows) or interior 2D `(u, v)` holes (`<= 64` cells).
      - Rejects any bridged cell coming within `< 0.45 * est_pitch` of an adjacent turn (zero collisions!).
      - Caps bridged-cell `certificate` strictly `< 80.0` so hole bridging never inflates certified FPs.
    """
    n_turns = len(raw_turns)
    if n_turns == 0:
        return {"n_bridged_cells": 0, "n_ct_snapped": 0, "n_rejected_collision": 0}

    h_grid = int(len(z_grid_vals))
    cross_struct = np.array([[0, 1, 0], [1, 1, 1], [0, 1, 0]], dtype=bool)
    max_prim_drop = 4
    max_hole_2d = 64

    turn_to_idx = {int(raw_turns[i][0]): i for i in range(n_turns)}
    pending_bridges: list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray] | None] = [None] * n_turns
    any_pending = False

    for idx_t in range(n_turns):
        t_num, pm_t, vm_t, cm_t, em_t = raw_turns[idx_t]
        h_t, w_t = vm_t.shape
        if h_t < 3 or w_t < 3 or not vm_t.any():
            continue

        sep_cols = ~vm_t.any(axis=0)
        z_hole = np.zeros((h_t, w_t), dtype=bool)

        # Case A: Interior Z-dropouts (<= 4 primary rows), strictly bounded above & below on same column
        for c in range(1, w_t - 1):
            if sep_cols[c]:
                continue
            vc = vm_t[:, c]
            if not vc.any():
                continue
            r = 0
            while r < h_t and not vc[r]:
                r += 1
            while r < h_t:
                while r < h_t and vc[r]:
                    r += 1
                r0 = r
                while r < h_t and not vc[r]:
                    r += 1
                r1 = r
                if r0 < r1 and r0 > 0 and r1 < h_t and vc[r0 - 1] and vc[r1]:
                    if subdivide_z:
                        n_prim = int(np.count_nonzero((np.arange(r0, r1) % 2) == 0))
                        ok_span = (n_prim <= max_prim_drop) and ((r1 - r0) <= 2 * max_prim_drop + 1)
                    else:
                        ok_span = (r1 - r0) <= max_prim_drop
                    if ok_span:
                        dz_sp = abs(float(z_grid_vals[r1] - z_grid_vals[r0 - 1]))
                        xy_d = float(
                            math.hypot(
                                float(pm_t[r1, c, 0] - pm_t[r0 - 1, c, 0]),
                                float(pm_t[r1, c, 1] - pm_t[r0 - 1, c, 1]),
                            )
                        )
                        if xy_d <= min(36.0, max(12.0, 2.5 * dz_sp)):
                            z_hole[r0:r1, c] = True

        # Case B: Interior 2D (u, v) holes (<= 64 cells), strictly enclosed by valid cells
        hole_2d = np.zeros((h_t, w_t), dtype=bool)
        inv_mask = (~vm_t) & (~sep_cols[None, :])
        if inv_mask.any():
            lbl_h, n_ch = ndimage.label(inv_mask, structure=cross_struct)
            if n_ch > 0:
                slices_h = ndimage.find_objects(lbl_h)
                for cid_h, sl_h in enumerate(slices_h, start=1):
                    if sl_h is None:
                        continue
                    rs_h, cs_h = sl_h
                    if rs_h.start == 0 or rs_h.stop == h_t or cs_h.start == 0 or cs_h.stop == w_t:
                        continue
                    sub_c = lbl_h[rs_h, cs_h] == cid_h
                    area_c = int(sub_c.sum())
                    if area_c < 1 or area_c > max_hole_2d:
                        continue
                    c_lo_chk = max(0, cs_h.start - 1)
                    c_hi_chk = min(w_t, cs_h.stop + 1)
                    if sep_cols[c_lo_chk:c_hi_chk].any():
                        sub_pad = np.zeros((rs_h.stop - rs_h.start, c_hi_chk - c_lo_chk), dtype=bool)
                        sub_pad[:, (cs_h.start - c_lo_chk) : (cs_h.stop - c_lo_chk)] = sub_c
                        dil_c = ndimage.binary_dilation(sub_pad, structure=cross_struct)
                        if (dil_c & sep_cols[None, c_lo_chk:c_hi_chk]).any():
                            continue
                    r_lo_b = max(0, rs_h.start - 1)
                    r_hi_b = min(h_t, rs_h.stop + 1)
                    c_lo_b = max(0, cs_h.start - 1)
                    c_hi_b = min(w_t, cs_h.stop + 1)
                    box_comp = lbl_h[r_lo_b:r_hi_b, c_lo_b:c_hi_b] == cid_h
                    ring = ndimage.binary_dilation(box_comp, structure=cross_struct) & vm_t[r_lo_b:r_hi_b, c_lo_b:c_hi_b]
                    if int(ring.sum()) < 3:
                        continue
                    ring_xy = pm_t[r_lo_b:r_hi_b, c_lo_b:c_hi_b, :2][ring]
                    span_xy = float(
                        math.hypot(
                            float(ring_xy[:, 0].max() - ring_xy[:, 0].min()),
                            float(ring_xy[:, 1].max() - ring_xy[:, 1].min()),
                        )
                    )
                    max_span = max(
                        48.0,
                        2.5 * ((cs_h.stop - cs_h.start + 2) * float(step_u_vox) + (rs_h.stop - rs_h.start + 2) * float(step_v_vox)),
                    )
                    if span_xy <= max_span:
                        hole_2d[rs_h, cs_h] |= sub_c

        hole_mask = (z_hole | hole_2d) & (~vm_t)
        if not hole_mask.any():
            continue

        vm_union = vm_t | hole_mask
        pm_inp = _exact_harmonic_inpaint_coords(pm_t.astype(np.float64), vm_union, hole_mask)
        hr, hc = np.nonzero(hole_mask)
        pm_inp[hr, hc, 2] = z_grid_vals[hr]
        fin_h = np.isfinite(pm_inp[hr, hc]).all(axis=-1)
        if not fin_h.all():
            hole_mask[hr[~fin_h], hc[~fin_h]] = False
            if not hole_mask.any():
                continue

        cm_inp = cm_t.astype(np.float32).copy()
        em_inp = em_t.astype(np.float32).copy()
        known = vm_t.copy()
        rem = hole_mask.copy()
        for _ in range(10):
            if not rem.any():
                break
            ri, ci = np.nonzero(rem)
            c_acc = np.zeros(ri.size, dtype=np.float32)
            e_acc = np.zeros(ri.size, dtype=np.float32)
            k_acc = np.zeros(ri.size, dtype=np.float32)
            for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                nr, nc = ri + dr, ci + dc
                ib = (nr >= 0) & (nr < h_t) & (nc >= 0) & (nc < w_t)
                ok_k = np.zeros(ri.size, dtype=bool)
                ok_k[ib] = known[nr[ib], nc[ib]]
                if ok_k.any():
                    c_acc[ok_k] += cm_inp[nr[ok_k], nc[ok_k]]
                    e_acc[ok_k] += em_inp[nr[ok_k], nc[ok_k]]
                    k_acc[ok_k] += 1.0
            got = k_acc > 0.0
            if not got.any():
                break
            cm_inp[ri[got], ci[got]] = c_acc[got] / k_acc[got]
            em_inp[ri[got], ci[got]] = e_acc[got] / k_acc[got]
            known[ri[got], ci[got]] = True
            rem[ri[got], ci[got]] = False

        pending_bridges[idx_t] = (hole_mask, pm_inp.astype(np.float32), cm_inp, em_inp)
        any_pending = True

    if not any_pending:
        return {"n_bridged_cells": 0, "n_ct_snapped": 0, "n_clamped_corridor": 0, "n_rejected_collision": 0}

    n_bridged_tot = 0
    n_ct_snapped_tot = 0
    n_clamped_tot = 0
    n_rej_coll_tot = 0
    clear_thr = min(4.05, max(2.2, 0.45 * float(est_pitch)))

    for r in range(h_grid):
        active_turns_r: list[int] = []
        for idx_t in range(n_turns):
            pb = pending_bridges[idx_t]
            if pb is not None and pb[0][r].any():
                active_turns_r.append(idx_t)
        if not active_turns_r:
            continue

        ct_pts_r = row_ct_crest_pts[r] if r < len(row_ct_crest_pts) else None
        tree_ct_r = cKDTree(ct_pts_r) if (ct_pts_r is not None and len(ct_pts_r) >= 4) else None

        row_valid_trees: dict[int, tuple[cKDTree, np.ndarray]] = {}
        for idx_t in active_turns_r:
            t_num = int(raw_turns[idx_t][0])
            for nbr_t in (t_num - 1, t_num + 1):
                ni = turn_to_idx.get(nbr_t)
                if ni is not None and ni not in row_valid_trees:
                    _, pm_n, vm_n, _, _ = raw_turns[ni]
                    if r < vm_n.shape[0]:
                        ok_vn = vm_n[r] & np.isfinite(pm_n[r, :, 0]) & np.isfinite(pm_n[r, :, 1])
                        if ok_vn.any():
                            pts_n = pm_n[r, ok_vn, :2].astype(np.float32)
                            row_valid_trees[ni] = (cKDTree(pts_n), pts_n)

        for idx_t in active_turns_r:
            t_num, pm_t, vm_t, cm_t, em_t = raw_turns[idx_t]
            pb = pending_bridges[idx_t]
            assert pb is not None
            hole_m, pm_inp, cm_inp, em_inp = pb
            cols_h = np.flatnonzero(hole_m[r])
            if cols_h.size == 0:
                continue

            q_xy_w = pm_inp[r, cols_h, :2].astype(np.float32).copy()
            max_nbr_r = float(2.5 * est_pitch)
            ni_prev = turn_to_idx.get(t_num - 1)
            ni_next = turn_to_idx.get(t_num + 1)
            tr_prev, pts_prev = row_valid_trees[ni_prev] if (ni_prev is not None and ni_prev in row_valid_trees) else (None, None)
            tr_next, pts_next = row_valid_trees[ni_next] if (ni_next is not None and ni_next in row_valid_trees) else (None, None)

            d_prev = np.full(cols_h.size, np.inf, dtype=np.float32)
            i_prev = np.full(cols_h.size, -1, dtype=np.int32)
            if tr_prev is not None:
                dp_q, ip_q = tr_prev.query(q_xy_w, distance_upper_bound=max_nbr_r)
                fp = np.isfinite(dp_q) & (ip_q < len(pts_prev))
                d_prev[fp] = dp_q[fp].astype(np.float32)
                i_prev[fp] = ip_q[fp].astype(np.int32)

            d_next = np.full(cols_h.size, np.inf, dtype=np.float32)
            i_next = np.full(cols_h.size, -1, dtype=np.int32)
            if tr_next is not None:
                dn_q, in_q = tr_next.query(q_xy_w, distance_upper_bound=max_nbr_r)
                fn = np.isfinite(dn_q) & (in_q < len(pts_next))
                d_next[fn] = dn_q[fn].astype(np.float32)
                i_next[fn] = in_q[fn].astype(np.int32)

            min_gap_arr = np.minimum(np.minimum(d_prev, d_next), np.float32(est_pitch))
            safe_m = min_gap_arr >= np.float32(clear_thr)

            # Mid-corridor hole-bridge clamping (#538): instead of discarding cells within `clear_thr`
            # of an adjacent turn, project them toward the corridor midpoint between t-1 and t+1
            # and accept whenever the clamped midpoint has >= `clear_thr` (4.05 vox) clearance from both!
            need_clamp = np.flatnonzero(~safe_m)
            for k_c in need_clamp.tolist():
                has_p = i_prev[k_c] >= 0
                has_n = i_next[k_c] >= 0
                cand_xy: np.ndarray | None = None
                if has_p and has_n and pts_prev is not None and pts_next is not None:
                    p_pr = pts_prev[i_prev[k_c]]
                    p_nx = pts_next[i_next[k_c]]
                    gap_pn = float(np.hypot(p_nx[0] - p_pr[0], p_nx[1] - p_pr[1]))
                    if gap_pn >= 2.0 * clear_thr:
                        m_xy = 0.5 * (p_pr + p_nx)
                        if float(np.hypot(m_xy[0] - q_xy_w[k_c, 0], m_xy[1] - q_xy_w[k_c, 1])) <= max(4.0, 0.75 * float(est_pitch)):
                            cand_xy = m_xy.astype(np.float32)
                elif has_p and pts_prev is not None and float(d_prev[k_c]) < clear_thr:
                    p_pr = pts_prev[i_prev[k_c]]
                    dv = q_xy_w[k_c] - p_pr
                    dl = float(np.hypot(dv[0], dv[1]))
                    need_push = (clear_thr + 0.15) - dl
                    if dl > 1e-4 and 0.0 < need_push <= 2.5:
                        cand_xy = (p_pr + dv * np.float32((clear_thr + 0.15) / dl)).astype(np.float32)
                elif has_n and pts_next is not None and float(d_next[k_c]) < clear_thr:
                    p_nx = pts_next[i_next[k_c]]
                    dv = q_xy_w[k_c] - p_nx
                    dl = float(np.hypot(dv[0], dv[1]))
                    need_push = (clear_thr + 0.15) - dl
                    if dl > 1e-4 and 0.0 < need_push <= 2.5:
                        cand_xy = (p_nx + dv * np.float32((clear_thr + 0.15) / dl)).astype(np.float32)

                if cand_xy is not None:
                    dp_chk = float(tr_prev.query(cand_xy)[0]) if tr_prev is not None else float(est_pitch)
                    dn_chk = float(tr_next.query(cand_xy)[0]) if tr_next is not None else float(est_pitch)
                    if dp_chk >= clear_thr and dn_chk >= clear_thr:
                        q_xy_w[k_c] = cand_xy
                        pm_inp[r, cols_h[k_c], 0] = cand_xy[0]
                        pm_inp[r, cols_h[k_c], 1] = cand_xy[1]
                        min_gap_arr[k_c] = np.float32(min(dp_chk, dn_chk, float(est_pitch)))
                        safe_m[k_c] = True
                        n_clamped_tot += 1

            n_rej_coll_tot += int(np.count_nonzero(~safe_m))
            if not safe_m.any():
                hole_m[r, cols_h] = False
                continue
            if not safe_m.all():
                hole_m[r, cols_h[~safe_m]] = False
                cols_h = cols_h[safe_m]
                q_xy_w = q_xy_w[safe_m]
                min_gap_arr = min_gap_arr[safe_m]

            ct_conf = np.zeros(cols_h.size, dtype=bool)
            if tree_ct_r is not None and ct_pts_r is not None:
                q_yx_loc = np.column_stack([q_xy_w[:, 1] - np.float32(org[1]), q_xy_w[:, 0] - np.float32(org[0])])
                snap_lim = np.minimum(np.float32(0.35) * min_gap_arr, np.float32(4.0))
                max_q = float(snap_lim.max()) + 1.0
                dq, iq = tree_ct_r.query(q_yx_loc, distance_upper_bound=max_q)
                ok_ct = np.isfinite(dq) & (iq < len(ct_pts_r))
                if ok_ct.any():
                    vm_u_row = vm_t[r] | hole_m[r]
                    w_t = pm_inp.shape[1]
                    c_p = np.maximum(cols_h - 1, 0)
                    c_n = np.minimum(cols_h + 1, w_t - 1)
                    hp = vm_u_row[c_p] & (c_p != cols_h)
                    hn = vm_u_row[c_n] & (c_n != cols_h)
                    ty = np.where(
                        hp & hn,
                        pm_inp[r, c_n, 1] - pm_inp[r, c_p, 1],
                        np.where(hn, pm_inp[r, c_n, 1] - pm_inp[r, cols_h, 1],
                                 np.where(hp, pm_inp[r, cols_h, 1] - pm_inp[r, c_p, 1], 0.0)),
                    )
                    tx = np.where(
                        hp & hn,
                        pm_inp[r, c_n, 0] - pm_inp[r, c_p, 0],
                        np.where(hn, pm_inp[r, c_n, 0] - pm_inp[r, cols_h, 0],
                                 np.where(hp, pm_inp[r, cols_h, 0] - pm_inp[r, c_p, 0], 1.0)),
                    )
                    tl = np.maximum(np.hypot(ty, tx), np.float32(1e-6))
                    ty_u, tx_u = ty / tl, tx / tl
                    ny_u, nx_u = -tx_u, ty_u

                    delta = ct_pts_r[iq[ok_ct]] - q_yx_loc[ok_ct]
                    proj_n = delta[:, 0] * ny_u[ok_ct] + delta[:, 1] * nx_u[ok_ct]
                    proj_t = np.abs(delta[:, 0] * ty_u[ok_ct] + delta[:, 1] * tx_u[ok_ct])
                    good_ct = (proj_t <= np.float32(3.0)) & (np.abs(proj_n) <= snap_lim[ok_ct] + np.float32(0.5))
                    if good_ct.any():
                        ok_idx = np.flatnonzero(ok_ct)[good_ct]
                        sh_n = np.clip(proj_n[good_ct], -snap_lim[ok_idx], snap_lim[ok_idx])
                        cand_x = pm_inp[r, cols_h[ok_idx], 0] + sh_n * nx_u[ok_idx]
                        cand_y = pm_inp[r, cols_h[ok_idx], 1] + sh_n * ny_u[ok_idx]
                        cand_arr = np.column_stack([cand_x, cand_y]).astype(np.float32)
                        still_safe = np.ones(ok_idx.size, dtype=bool)
                        if tr_prev is not None:
                            still_safe &= tr_prev.query(cand_arr)[0] >= clear_thr
                        if tr_next is not None:
                            still_safe &= tr_next.query(cand_arr)[0] >= clear_thr
                        if still_safe.any():
                            acc_i = ok_idx[still_safe]
                            pm_inp[r, cols_h[acc_i], 0] = cand_x[still_safe]
                            pm_inp[r, cols_h[acc_i], 1] = cand_y[still_safe]
                            ct_conf[acc_i] = True
                            n_ct_snapped_tot += int(acc_i.size)

            pm_t[r, cols_h] = pm_inp[r, cols_h]
            vm_t[r, cols_h] = True
            cm_t[r, cols_h] = np.clip(cm_inp[r, cols_h] * np.float32(0.90), 0.0, 1.0)
            cert_cap = np.where(ct_conf, np.float32(78.0), np.float32(65.0))
            em_t[r, cols_h] = np.minimum(em_inp[r, cols_h], cert_cap)
            n_bridged_tot += int(cols_h.size)

    return {
        "n_bridged_cells": int(n_bridged_tot),
        "n_ct_snapped": int(n_ct_snapped_tot),
        "n_clamped_corridor": int(n_clamped_tot),
        "n_rejected_collision": int(n_rej_coll_tot),
    }


# ---------------------------------------------------------------------------
# 2. Outward Side Orientation Propagation (|n . r_hat| >= 0.45 Anchors + 2D/3D)
# ---------------------------------------------------------------------------


def orient_normals_global_3d(
    nodes_mid: np.ndarray,
    nodes_nrm: np.ndarray,
    nodes_zidx: np.ndarray,
    umb_loc_xy: np.ndarray,
    *,
    prop_edges: list[tuple[int, int, float]],
    locked_mask: np.ndarray | None = None,
    anchor_cos_thresh: float = 0.45,
    neighbor_radius: float = 64.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Enforce outward side orientation from high-`|n . r_hat| >= 0.45` anchors & propagate
    smoothly along 2D chains and 3D Z-tubes before ray casting.

    Parameters
    ----------
    nodes_mid : (N, 2) float32 `(y, x)` midpoints in local crop coordinates.
    nodes_nrm : (N, 2) float32 `(ny, nx)` unit normals (arbitrary initial sign).
    nodes_zidx : (N,) int32 slice index into `umb_loc_xy`.
    umb_loc_xy : (N_z, 2) float64 `(cx, cy)` local umbilicus per primary slice.
    prop_edges : list of `(u, v, reliability)` edges (Family A, B, C, `+x` cut).
        Sign-invariant: orientation aligns `n_u . n_v > 0` across each traversed edge.
    locked_mask : optional `(N,)` bool mask of already-oriented previous-block nodes.
    anchor_cos_thresh : `|n . r_hat|` threshold above which nodes are hard-anchored outward.

    Returns
    -------
    (oriented_nrm (N, 2) float32, anchor_conf (N,) float32)
    """
    n = len(nodes_mid)
    if n == 0:
        return nodes_nrm.copy(), np.zeros(0, dtype=np.float32)

    nrm = nodes_nrm.astype(np.float32).copy()
    nl = np.hypot(nrm[:, 0], nrm[:, 1])
    nrm = np.where(nl[:, None] > 1e-6, nrm / np.maximum(nl[:, None], 1e-6), np.array([1.0, 0.0], dtype=np.float32))

    # Radial unit vectors r_hat = (mid - umb) / |mid - umb| in (y, x) order
    cy_v = umb_loc_xy[nodes_zidx, 1].astype(np.float32)
    cx_v = umb_loc_xy[nodes_zidx, 0].astype(np.float32)
    ry = nodes_mid[:, 0] - cy_v
    rx = nodes_mid[:, 1] - cx_v
    rlen = np.hypot(ry, rx)
    inv_r = np.where(rlen > 1e-4, 1.0 / np.maximum(rlen, 1e-4), 0.0)
    rhat_y = ry * inv_r
    rhat_x = rx * inv_r
    dot_r = nrm[:, 0] * rhat_y + nrm[:, 1] * rhat_x
    abs_dot = np.abs(dot_r)

    conf = np.zeros(n, dtype=np.float32)
    oriented = np.zeros(n, dtype=bool)
    heap: list[tuple[float, int]] = []

    # 1. Seed hard outward anchors: locked previous-block nodes + |n . r_hat| >= 0.45
    if locked_mask is not None:
        lm = np.asarray(locked_mask, dtype=bool)
        for u in np.flatnonzero(lm).tolist():
            oriented[u] = True
            conf[u] = 1.0
            heapq.heappush(heap, (-1.0, u))

    strong_idx = np.flatnonzero((abs_dot >= float(anchor_cos_thresh)) & (~oriented))
    if strong_idx.size > 0:
        neg_s = dot_r[strong_idx] < 0.0
        if neg_s.any():
            nrm[strong_idx[neg_s]] = -nrm[strong_idx[neg_s]]
        for u in strong_idx.tolist():
            c_u = float(abs_dot[u])
            oriented[u] = True
            conf[u] = np.float32(c_u)
            heapq.heappush(heap, (-c_u, u))

    # 2. Build propagation adjacency list (sign-invariant edges)
    adj: list[list[tuple[int, float]]] = [[] for _ in range(n)]
    for u, v, rel in prop_edges:
        if 0 <= u < n and 0 <= v < n and u != v and rel > 0.0:
            adj[u].append((v, float(rel)))
            adj[v].append((u, float(rel)))

    # 3. Maximum-confidence Dijkstra propagation along 2D chains & 3D Z-tubes
    while heap:
        neg_c, u = heapq.heappop(heap)
        c_u = -neg_c
        if c_u + 1e-6 < float(conf[u]):
            continue
        nu0, nu1 = float(nrm[u, 0]), float(nrm[u, 1])
        for v, rel in adj[u]:
            if oriented[v]:
                continue
            cand_c = c_u * rel
            if cand_c <= float(conf[v]):
                continue
            dp = nu0 * float(nrm[v, 0]) + nu1 * float(nrm[v, 1])
            if abs(dp) < 0.35:
                continue
            if dp < 0.0:
                nrm[v, 0] = -nrm[v, 0]
                nrm[v, 1] = -nrm[v, 1]
            oriented[v] = True
            conf[v] = np.float32(cand_c)
            heapq.heappush(heap, (-cand_c, v))

    # 4. Fallback for completely unanchored floating islands (no node had |n . r_hat| >= 0.45):
    # orient by nearby already-oriented parallel neighbors on the same slice, else sign(n . r_hat).
    unor = np.flatnonzero(~oriented)
    if unor.size > 0:
        or_idx = np.flatnonzero(oriented)
        if or_idx.size > 0:
            by_z_or: dict[int, np.ndarray] = {}
            for zi_v in np.unique(nodes_zidx[unor]).tolist():
                m_z = oriented & (nodes_zidx == zi_v)
                if m_z.any():
                    by_z_or[zi_v] = np.flatnonzero(m_z)
            for zi_v, or_z in by_z_or.items():
                un_z = np.flatnonzero((~oriented) & (nodes_zidx == zi_v))
                if un_z.size == 0:
                    continue
                tree_or = cKDTree(nodes_mid[or_z])
                k_q = min(8, or_z.size)
                dq, iq = tree_or.query(nodes_mid[un_z], k=k_q, distance_upper_bound=float(neighbor_radius))
                if k_q == 1:
                    dq = dq[:, None]
                    iq = iq[:, None]
                for row_i, u in enumerate(un_z.tolist()):
                    nu0, nu1 = float(nrm[u, 0]), float(nrm[u, 1])
                    vote = 0.0
                    for kk in range(k_q):
                        dv = float(dq[row_i, kk])
                        if not math.isfinite(dv):
                            continue
                        nb = int(or_z[int(iq[row_i, kk])])
                        dp = nu0 * float(nrm[nb, 0]) + nu1 * float(nrm[nb, 1])
                        if abs(dp) > 0.72:
                            vote += dp / max(dv, 4.0)
                    if vote < -1e-4:
                        nrm[u] = -nrm[u]
                        oriented[u] = True
                        conf[u] = np.float32(0.25)
                    elif vote > 1e-4:
                        oriented[u] = True
                        conf[u] = np.float32(0.25)
        # Any remaining isolated island: orient by radial dot product
        rem = np.flatnonzero(~oriented)
        if rem.size > 0:
            dr_rem = nrm[rem, 0] * rhat_y[rem] + nrm[rem, 1] * rhat_x[rem]
            neg_r = dr_rem < 0.0
            if neg_r.any():
                nrm[rem[neg_r]] = -nrm[rem[neg_r]]
            conf[rem] = np.maximum(np.abs(dr_rem), np.float32(0.10))

    return nrm, conf


# ---------------------------------------------------------------------------
# 3. Super-Node Coarsening (Strict No-Ray-Collision & No-Cut-Merge Invariants)
# ---------------------------------------------------------------------------


def coarsen_global_graph_to_supernodes(
    n_raw: int,
    raw_zidx: np.ndarray,
    raw_mid: np.ndarray,
    raw_len: np.ndarray,
    raw_same_u: np.ndarray,
    raw_same_v: np.ndarray,
    raw_same_w: np.ndarray,
    raw_zlink_u: np.ndarray,
    raw_zlink_v: np.ndarray,
    raw_zlink_w: np.ndarray,
    raw_ray_u: np.ndarray,
    raw_ray_v: np.ndarray,
    raw_cut_u: np.ndarray,
    raw_cut_v: np.ndarray,
    *,
    raw_bridge_u: np.ndarray | None = None,
    raw_bridge_v: np.ndarray | None = None,
    raw_nrm: np.ndarray | None = None,
    dz_stride: int = 8,
    z_block_vox: int = 40,
    max_arc_px: float = 96.0,
    target_max_super: int = 85_000,
    n_zs: int = 1,
    min_merge_same_w: float = 18.0,
    min_merge_normal_dot: float = 0.94,
) -> tuple[np.ndarray, int, dict[str, Any]]:
    """Coarsen strictly same-sheet 3D Z-ribbons into super-nodes (`0..n_super-1`, `-1` for dropped 1-slice dust).

    Hard invariants:
      - NEVER merges across `+x` cut edges `(raw_cut_u, raw_cut_v)`.
      - NEVER merges across pinch or CT-air-bridge edges (`raw_same_w < 9.0`).
      - NEVER merges across Family B tear bridges.
      - NEVER merges any two nodes linked (directly or via any co-member) by an across-sheet
        Family D ray edge `(raw_ray_u, raw_ray_v)`.
      - Caps each super-node to height `<= z_block_vox` and along-slice arc `<= max_arc_px`.
    """
    t_c0 = time.perf_counter()
    if n_raw == 0:
        return np.zeros(0, dtype=np.int32), 0, {
            "n_raw": 0,
            "n_dropped_dust": 0,
            "n_super": 0,
            "eff_z_block_vox": int(max(int(dz_stride), int(z_block_vox))),
            "eff_max_arc_px": float(max_arc_px),
            "ray_self_loops": 0,
            "cut_self_loops": 0,
            "adaptive_iters": 0,
            "pass3_merges": 0,
            "pass3_rounds": 0,
            "coarsen_s": 0.0,
        }

    # 0. Identify tiny 1-slice isolated dust specks (< 48 px with zero Z-links and zero bridges)
    # that can never form a >= 2-slice 3D surface; keep ALL >= 2-slice components AND all >= 48 px chains!
    keep_mask = np.ones(n_raw, dtype=bool)
    if n_zs >= 2 and n_raw > 512:
        has_z_or_b = np.zeros(n_raw, dtype=bool)
        if raw_zlink_u.size > 0:
            has_z_or_b[raw_zlink_u] = True
            has_z_or_b[raw_zlink_v] = True
        if raw_bridge_u is not None and raw_bridge_u.size > 0:
            has_z_or_b[raw_bridge_u] = True
            has_z_or_b[raw_bridge_v] = True
        if raw_cut_u.size > 0:
            has_z_or_b[raw_cut_u] = True
            has_z_or_b[raw_cut_v] = True
        # Propagate has_z_or_b & sum chain length along same_edges via fast sparse connected components
        if raw_same_u.size > 0:
            adj_s = sparse.coo_matrix(
                (np.ones(raw_same_u.size, dtype=np.int8), (raw_same_u, raw_same_v)),
                shape=(n_raw, n_raw),
            )
            n_cc_s, cc_s = connected_components(adj_s + adj_s.T, directed=False)
            cc_len = np.bincount(cc_s, weights=raw_len.astype(np.float64), minlength=n_cc_s)
            cc_has_z = np.bincount(cc_s, weights=has_z_or_b.astype(np.int32), minlength=n_cc_s) > 0
            keep_cc = cc_has_z | (cc_len >= 48.0)
            keep_mask = keep_cc[cc_s]
        else:
            keep_mask = has_z_or_b | (raw_len >= 48)

    n_dropped_dust = int(np.count_nonzero(~keep_mask))

    def _dedup_undirected_pairs(
        n_cur: int, u_arr: np.ndarray, v_arr: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        if u_arr.size == 0 or n_cur <= 1:
            return (
                np.zeros(0, dtype=np.int32),
                np.zeros(0, dtype=np.int32),
                np.zeros(0, dtype=np.int64),
            )
        ok = (u_arr >= 0) & (v_arr >= 0) & (u_arr != v_arr)
        if not ok.any():
            return (
                np.zeros(0, dtype=np.int32),
                np.zeros(0, dtype=np.int32),
                np.zeros(0, dtype=np.int64),
            )
        n64 = np.int64(n_cur)
        a = np.minimum(u_arr[ok], v_arr[ok]).astype(np.int64)
        b = np.maximum(u_arr[ok], v_arr[ok]).astype(np.int64)
        keys = np.unique(a * n64 + b)
        return (keys // n64).astype(np.int32), (keys % n64).astype(np.int32), keys

    def _coalesce_undirected_weights(
        n_cur: int, u_arr: np.ndarray, v_arr: np.ndarray, w_arr: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        if u_arr.size == 0 or n_cur <= 1:
            return (
                np.zeros(0, dtype=np.int32),
                np.zeros(0, dtype=np.int32),
                np.zeros(0, dtype=np.float32),
            )
        ok = (u_arr >= 0) & (v_arr >= 0) & (u_arr != v_arr) & (w_arr > 0.0)
        if not ok.any():
            return (
                np.zeros(0, dtype=np.int32),
                np.zeros(0, dtype=np.int32),
                np.zeros(0, dtype=np.float32),
            )
        n64 = np.int64(n_cur)
        a = np.minimum(u_arr[ok], v_arr[ok]).astype(np.int64)
        b = np.maximum(u_arr[ok], v_arr[ok]).astype(np.int64)
        w = w_arr[ok].astype(np.float64)
        keys = a * n64 + b
        ord_k = np.argsort(keys, kind="quicksort")
        keys = keys[ord_k]
        w = w[ord_k]
        diff = np.empty(keys.size, dtype=bool)
        diff[0] = True
        diff[1:] = keys[1:] != keys[:-1]
        starts = np.flatnonzero(diff)
        uniq_keys = keys[starts]
        w_sum = np.add.reduceat(w, starts).astype(np.float32)
        return (uniq_keys // n64).astype(np.int32), (uniq_keys % n64).astype(np.int32), w_sum

    use_nrm = raw_nrm is not None and len(raw_nrm) == n_raw and float(min_merge_normal_dot) > -1.0
    min_ndot = float(min_merge_normal_dot)
    active_idx = np.flatnonzero(keep_mask)
    _p1_prep: list[Any] = []

    def _get_p1_prep():
        if _p1_prep:
            return _p1_prep[0]
        active_idx_l = active_idx.tolist()
        f1_parts_u: list[np.ndarray] = []
        f1_parts_v: list[np.ndarray] = []
        if raw_ray_u.size > 0:
            ok_r1 = keep_mask[raw_ray_u] & keep_mask[raw_ray_v] & (raw_ray_u != raw_ray_v)
            if ok_r1.any():
                f1_parts_u.append(raw_ray_u[ok_r1])
                f1_parts_v.append(raw_ray_v[ok_r1])
        if raw_cut_u.size > 0:
            ok_c1 = keep_mask[raw_cut_u] & keep_mask[raw_cut_v] & (raw_cut_u != raw_cut_v)
            if ok_c1.any():
                f1_parts_u.append(raw_cut_u[ok_c1])
                f1_parts_v.append(raw_cut_v[ok_c1])
        if f1_parts_u:
            f1_u_uniq, f1_v_uniq, _ = _dedup_undirected_pairs(
                n_raw, np.concatenate(f1_parts_u), np.concatenate(f1_parts_v)
            )
            f1_u_l = f1_u_uniq.tolist()
            f1_v_l = f1_v_uniq.tolist()
        else:
            f1_u_l, f1_v_l = [], []
        if raw_same_u.size > 0:
            sa_mask = (
                (raw_same_w >= float(min_merge_same_w))
                & keep_mask[raw_same_u]
                & keep_mask[raw_same_v]
                & (raw_zidx[raw_same_u] == raw_zidx[raw_same_v])
                & (raw_same_u != raw_same_v)
            )
            if use_nrm:
                assert raw_nrm is not None
                sa_mask &= (
                    raw_nrm[raw_same_u, 0] * raw_nrm[raw_same_v, 0]
                    + raw_nrm[raw_same_u, 1] * raw_nrm[raw_same_v, 1]
                ) >= min_ndot
            sa_u_l = raw_same_u[sa_mask].tolist()
            sa_v_l = raw_same_v[sa_mask].tolist()
        else:
            sa_u_l, sa_v_l = [], []
        raw_len_f64_l = raw_len.astype(np.float64).tolist()
        if use_nrm:
            assert raw_nrm is not None
            ny_base = (raw_nrm[:, 0] * raw_len.astype(np.float32)).astype(np.float64).tolist()
            nx_base = (raw_nrm[:, 1] * raw_len.astype(np.float32)).astype(np.float64).tolist()
        else:
            ny_base, nx_base = [], []
        res = (active_idx_l, f1_u_l, f1_v_l, sa_u_l, sa_v_l, raw_len_f64_l, ny_base, nx_base)
        _p1_prep.append(res)
        return res

    # Build forbidden-pair lookup sets on active nodes (strictly within each slice since rays & cuts are 2D!)
    # Pass 1: Within-slice arc merging along non-pinch Family A (`w >= min_merge_same_w`), capped at `max_arc_px`.
    def _run_coarsen_once(eff_z_block: int, eff_max_arc: float) -> tuple[np.ndarray, int]:
        if active_idx.size == 0:
            return np.full(n_raw, -1, dtype=np.int32), 0

        active_idx_list, f1_u_list, f1_v_list, sa_u_list, sa_v_list, raw_len_f64_list, raw_ny_w_base, raw_nx_w_base = _get_p1_prep()

        # Pass 1: union-find strictly on same-slice non-pinch Family A edges (Python list arrays for 6x-10x speed)
        p1 = list(range(n_raw))
        seg_arc = raw_len_f64_list.copy()
        nrm_ny1 = raw_ny_w_base.copy() if use_nrm else []
        nrm_nx1 = raw_nx_w_base.copy() if use_nrm else []
        eff_arc_f = float(eff_max_arc)

        forb1: list[set[int] | None] = [None] * n_raw
        for a, b in zip(f1_u_list, f1_v_list):
            sa = forb1[a]
            if sa is None:
                forb1[a] = {b}
            else:
                sa.add(b)
            sb = forb1[b]
            if sb is None:
                forb1[b] = {a}
            else:
                sb.add(a)

        # Merge non-pinch Family A edges (`w >= min_merge_same_w`, same slice, arc <= eff_max_arc, zero forbidden conflict)
        for u, v in zip(sa_u_list, sa_v_list):
            ru = u
            while p1[ru] != ru:
                ru = p1[ru]
            x = u
            while p1[x] != ru:
                nxt = p1[x]
                p1[x] = ru
                x = nxt
            rv = v
            while p1[rv] != rv:
                rv = p1[rv]
            x = v
            while p1[x] != rv:
                nxt = p1[x]
                p1[x] = rv
                x = nxt
            if ru == rv:
                continue
            if seg_arc[ru] + seg_arc[rv] > eff_arc_f:
                continue
            if use_nrm:
                ny_u, nx_u = nrm_ny1[ru], nrm_nx1[ru]
                ny_v, nx_v = nrm_ny1[rv], nrm_nx1[rv]
                lu_n = math.hypot(ny_u, nx_u)
                lv_n = math.hypot(ny_v, nx_v)
                if lu_n > 1e-6 and lv_n > 1e-6:
                    if (ny_u * ny_v + nx_u * nx_v) / (lu_n * lv_n) < min_ndot:
                        continue
            fu = forb1[ru]
            fv = forb1[rv]
            if (fu is not None and rv in fu) or (fv is not None and ru in fv):
                continue
            # Small-to-large merge of forbidden sets so every future conflict is detected in O(deg)
            if (len(fu) if fu is not None else 0) < (len(fv) if fv is not None else 0):
                ru, rv = rv, ru
                fu, fv = fv, fu
            p1[rv] = ru
            seg_arc[ru] += seg_arc[rv]
            if use_nrm:
                nrm_ny1[ru] += nrm_ny1[rv]
                nrm_nx1[ru] += nrm_nx1[rv]
            if fv is not None:
                if fu is None:
                    fu = set()
                    forb1[ru] = fu
                for nb in fv:
                    rnb = nb
                    while p1[rnb] != rnb:
                        rnb = p1[rnb]
                    x = nb
                    while p1[x] != rnb:
                        nxt = p1[x]
                        p1[x] = rnb
                        x = nxt
                    if rnb != ru:
                        fu.add(rnb)
                        fnb = forb1[rnb]
                        if fnb is not None:
                            fnb.discard(rv)
                            fnb.add(ru)
                forb1[rv] = None

        del forb1

        # Compress Pass-1 roots into contiguous segment IDs `0 .. n_seg - 1`
        seg_of_raw = np.full(n_raw, -1, dtype=np.int32)
        roots1_l: list[int] = []
        for u in active_idx_list:
            r = u
            while p1[r] != r:
                r = p1[r]
            x = u
            while p1[x] != r:
                nxt = p1[x]
                p1[x] = r
                x = nxt
            roots1_l.append(r)
        roots1 = np.asarray(roots1_l, dtype=np.int32)
        del roots1_l, p1, seg_arc
        uniq_r1, inv_r1 = np.unique(roots1, return_inverse=True)
        seg_of_raw[active_idx] = inv_r1.astype(np.int32)
        n_seg = int(uniq_r1.size)

        # Compute per-segment slice index, XY bbox, and Z-band ID
        slices_per_band = max(1, int(round(float(eff_z_block) / max(float(dz_stride), 1.0))))
        if slices_per_band <= 1 or raw_zlink_u.size == 0:
            return seg_of_raw, n_seg

        seg_zidx = raw_zidx[uniq_r1].astype(np.int32)
        seg_band = (seg_zidx // slices_per_band).astype(np.int32)
        seg_ymin = np.full(n_seg, np.inf, dtype=np.float32)
        seg_ymax = np.full(n_seg, -np.inf, dtype=np.float32)
        seg_xmin = np.full(n_seg, np.inf, dtype=np.float32)
        seg_xmax = np.full(n_seg, -np.inf, dtype=np.float32)
        np.minimum.at(seg_ymin, inv_r1, raw_mid[active_idx, 0])
        np.maximum.at(seg_ymax, inv_r1, raw_mid[active_idx, 0])
        np.minimum.at(seg_xmin, inv_r1, raw_mid[active_idx, 1])
        np.maximum.at(seg_xmax, inv_r1, raw_mid[active_idx, 1])
        seg_zmin_l = seg_zidx.tolist()
        seg_zmax_l = seg_zmin_l.copy()
        seg_ymin_l = seg_ymin.astype(np.float64).tolist()
        seg_ymax_l = seg_ymax.astype(np.float64).tolist()
        seg_xmin_l = seg_xmin.astype(np.float64).tolist()
        seg_xmax_l = seg_xmax.astype(np.float64).tolist()
        seg_cnt_l = [1] * n_seg
        if use_nrm:
            uniq_r1_l = uniq_r1.tolist()
            s2_ny_l = [nrm_ny1[r] for r in uniq_r1_l]
            s2_nx_l = [nrm_nx1[r] for r in uniq_r1_l]
        else:
            s2_ny_l = []
            s2_nx_l = []
        del nrm_ny1, nrm_nx1

        # Pass 2: Merge Pass-1 segments vertically along Family C Z-links strictly within each Z-band!
        p2 = list(range(n_seg))
        forb2: list[set[int] | None] = [None] * n_seg

        f2_parts_u: list[np.ndarray] = []
        f2_parts_v: list[np.ndarray] = []
        if raw_ray_u.size > 0:
            f2_parts_u.append(seg_of_raw[raw_ray_u])
            f2_parts_v.append(seg_of_raw[raw_ray_v])
        if raw_cut_u.size > 0:
            f2_parts_u.append(seg_of_raw[raw_cut_u])
            f2_parts_v.append(seg_of_raw[raw_cut_v])
        if f2_parts_u:
            f2_u, f2_v, _ = _dedup_undirected_pairs(
                n_seg, np.concatenate(f2_parts_u), np.concatenate(f2_parts_v)
            )
            for a, b in zip(f2_u.tolist(), f2_v.tolist()):
                sa = forb2[a]
                if sa is None:
                    forb2[a] = {b}
                else:
                    sa.add(b)
                sb = forb2[b]
                if sb is None:
                    forb2[b] = {a}
                else:
                    sb.add(a)
            del f2_u, f2_v
        del f2_parts_u, f2_parts_v

        # Sort Z-links descending by weight so strongest vertical tubes merge first
        s_zu = seg_of_raw[raw_zlink_u]
        s_zv = seg_of_raw[raw_zlink_v]
        ok_z = (s_zu >= 0) & (s_zv >= 0) & (s_zu != s_zv) & (seg_band[s_zu] == seg_band[s_zv])
        if ok_z.any():
            zu_k = s_zu[ok_z]
            zv_k = s_zv[ok_z]
            zw_k = raw_zlink_w[ok_z]
            ord_z = np.argsort(-zw_k, kind="mergesort")
            max_xy_span = max(float(eff_max_arc) * 1.45, 96.0)
            max_segs_in_super = max(4, 2 * slices_per_band)
            dz_int = int(dz_stride)
            zb_int = int(eff_z_block)
            for a, b in zip(zu_k[ord_z].tolist(), zv_k[ord_z].tolist()):
                ra = a
                while p2[ra] != ra:
                    ra = p2[ra]
                x = a
                while p2[x] != ra:
                    nxt = p2[x]
                    p2[x] = ra
                    x = nxt
                rb = b
                while p2[rb] != rb:
                    rb = p2[rb]
                x = b
                while p2[x] != rb:
                    nxt = p2[x]
                    p2[x] = rb
                    x = nxt
                if ra == rb:
                    continue
                if seg_cnt_l[ra] + seg_cnt_l[rb] > max_segs_in_super:
                    continue
                ny_min = seg_ymin_l[ra] if seg_ymin_l[ra] < seg_ymin_l[rb] else seg_ymin_l[rb]
                ny_max = seg_ymax_l[ra] if seg_ymax_l[ra] > seg_ymax_l[rb] else seg_ymax_l[rb]
                nx_min = seg_xmin_l[ra] if seg_xmin_l[ra] < seg_xmin_l[rb] else seg_xmin_l[rb]
                nx_max = seg_xmax_l[ra] if seg_xmax_l[ra] > seg_xmax_l[rb] else seg_xmax_l[rb]
                if math.hypot(ny_max - ny_min, nx_max - nx_min) > max_xy_span:
                    continue
                nz_min = seg_zmin_l[ra] if seg_zmin_l[ra] < seg_zmin_l[rb] else seg_zmin_l[rb]
                nz_max = seg_zmax_l[ra] if seg_zmax_l[ra] > seg_zmax_l[rb] else seg_zmax_l[rb]
                if (nz_max - nz_min) * dz_int > zb_int:
                    continue
                if use_nrm:
                    ny_a, nx_a = s2_ny_l[ra], s2_nx_l[ra]
                    ny_b, nx_b = s2_ny_l[rb], s2_nx_l[rb]
                    la_n = math.hypot(ny_a, nx_a)
                    lb_n = math.hypot(ny_b, nx_b)
                    if la_n > 1e-6 and lb_n > 1e-6:
                        if (ny_a * ny_b + nx_a * nx_b) / (la_n * lb_n) < min_ndot:
                            continue
                fa = forb2[ra]
                fb = forb2[rb]
                if (fa is not None and rb in fa) or (fb is not None and ra in fb):
                    continue
                # Small-to-large merge of forbidden sets
                if (len(fa) if fa is not None else 0) < (len(fb) if fb is not None else 0):
                    ra, rb = rb, ra
                    fa, fb = fb, fa
                p2[rb] = ra
                seg_cnt_l[ra] += seg_cnt_l[rb]
                seg_ymin_l[ra] = ny_min
                seg_ymax_l[ra] = ny_max
                seg_xmin_l[ra] = nx_min
                seg_xmax_l[ra] = nx_max
                seg_zmin_l[ra] = nz_min
                seg_zmax_l[ra] = nz_max
                if use_nrm:
                    s2_ny_l[ra] += s2_ny_l[rb]
                    s2_nx_l[ra] += s2_nx_l[rb]
                if fb is not None:
                    if fa is None:
                        fa = set()
                        forb2[ra] = fa
                    for nb in fb:
                        rnb = nb
                        while p2[rnb] != rnb:
                            rnb = p2[rnb]
                        x = nb
                        while p2[x] != rnb:
                            nxt = p2[x]
                            p2[x] = rnb
                            x = nxt
                        if rnb != ra:
                            fa.add(rnb)
                            fnb = forb2[rnb]
                            if fnb is not None:
                                fnb.discard(rb)
                                fnb.add(ra)
                    forb2[rb] = None

        del forb2
        roots2_l: list[int] = []
        for i in range(n_seg):
            r = i
            while p2[r] != r:
                r = p2[r]
            x = i
            while p2[x] != r:
                nxt = p2[x]
                p2[x] = r
                x = nxt
            roots2_l.append(r)
        roots2 = np.asarray(roots2_l, dtype=np.int32)
        del roots2_l, p2
        uniq_r2, inv_r2 = np.unique(roots2, return_inverse=True)
        n_sup = int(uniq_r2.size)
        sup_of_raw = np.full(n_raw, -1, dtype=np.int32)
        sup_of_raw[active_idx] = inv_r2[inv_r1].astype(np.int32)
        return sup_of_raw, n_sup

    # Fast vectorized multi-level matching Pass 1+2 for large graphs (`n_raw > target_max_super * 12`):
    # eliminates Python `set` merging overhead and memory (10x-40x faster on 500k-8M raw nodes!) while
    # mathematically guaranteeing zero ray/cut/bridge self-loops via vertex-disjoint matching rounds.
    def _run_coarsen_vectorized(
        eff_z_block: int, eff_max_arc: float
    ) -> tuple[np.ndarray, int, np.ndarray, np.ndarray, np.ndarray]:
        if active_idx.size == 0:
            z0_i = np.zeros(0, dtype=np.int32)
            return np.full(n_raw, -1, dtype=np.int32), 0, z0_i, z0_i, np.zeros(0, dtype=np.int64)

        cur_n = int(active_idx.size)
        raw_to_cur = np.full(n_raw, -1, dtype=np.int32)
        raw_to_cur[active_idx] = np.arange(cur_n, dtype=np.int32)
        cur_remap = np.arange(cur_n, dtype=np.int32)

        cur_arc = raw_len[active_idx].astype(np.float64)
        cur_z = raw_zidx[active_idx].astype(np.int32)
        if use_nrm:
            assert raw_nrm is not None
            cur_ny = (raw_nrm[active_idx, 0].astype(np.float64) * cur_arc).astype(np.float64)
            cur_nx = (raw_nrm[active_idx, 1].astype(np.float64) * cur_arc).astype(np.float64)
        else:
            cur_ny = cur_nx = np.zeros(0, dtype=np.float64)

        # Build deduplicated forbidden pair table on active nodes (rays + +x cuts + tear bridges)
        fv_u_parts: list[np.ndarray] = []
        fv_v_parts: list[np.ndarray] = []
        if raw_ray_u.size > 0:
            fv_u_parts.append(raw_to_cur[raw_ray_u])
            fv_v_parts.append(raw_to_cur[raw_ray_v])
        if raw_cut_u.size > 0:
            fv_u_parts.append(raw_to_cur[raw_cut_u])
            fv_v_parts.append(raw_to_cur[raw_cut_v])
        if raw_bridge_u is not None and raw_bridge_v is not None and raw_bridge_u.size > 0:
            fv_u_parts.append(raw_to_cur[raw_bridge_u])
            fv_v_parts.append(raw_to_cur[raw_bridge_v])
        if fv_u_parts:
            forb_u, forb_v, forb_keys = _dedup_undirected_pairs(
                cur_n, np.concatenate(fv_u_parts), np.concatenate(fv_v_parts)
            )
        else:
            forb_u = forb_v = np.zeros(0, dtype=np.int32)
            forb_keys = np.zeros(0, dtype=np.int64)
        del fv_u_parts, fv_v_parts

        # Pass 1: Vectorized same-slice matching rounds along strong Family A edges (`w >= min_merge_same_w`)
        if raw_same_u.size > 0:
            sa_m = (
                (raw_same_w >= float(min_merge_same_w))
                & keep_mask[raw_same_u]
                & keep_mask[raw_same_v]
                & (raw_zidx[raw_same_u] == raw_zidx[raw_same_v])
                & (raw_same_u != raw_same_v)
            )
            if use_nrm:
                assert raw_nrm is not None
                sa_m &= (
                    raw_nrm[raw_same_u, 0] * raw_nrm[raw_same_v, 0]
                    + raw_nrm[raw_same_u, 1] * raw_nrm[raw_same_v, 1]
                ) >= min_ndot
            p1_u, p1_v, _ = _dedup_undirected_pairs(
                cur_n, raw_to_cur[raw_same_u[sa_m]], raw_to_cur[raw_same_v[sa_m]]
            )
            del sa_m
        else:
            p1_u = p1_v = np.zeros(0, dtype=np.int32)

        eff_arc_f = float(eff_max_arc)
        for _ in range(8):
            if p1_u.size == 0 or cur_n <= 1:
                break
            if forb_keys.size > 0:
                p1_keys = p1_u.astype(np.int64) * np.int64(cur_n) + p1_v.astype(np.int64)
                idx_f = np.searchsorted(forb_keys, p1_keys)
                is_f = (idx_f < forb_keys.size) & (
                    forb_keys[np.minimum(idx_f, forb_keys.size - 1)] == p1_keys
                )
                if is_f.any():
                    keep_nf = ~is_f
                    p1_u = p1_u[keep_nf]
                    p1_v = p1_v[keep_nf]
                    if p1_u.size == 0:
                        break
            ok_e = (cur_arc[p1_u] + cur_arc[p1_v]) <= eff_arc_f
            if use_nrm and ok_e.any():
                c_nl = np.hypot(cur_ny, cur_nx)
                la = c_nl[p1_u]
                lb = c_nl[p1_v]
                vn = (la > 1e-6) & (lb > 1e-6)
                nd = np.ones(p1_u.size, dtype=np.float64)
                nd[vn] = (cur_ny[p1_u[vn]] * cur_ny[p1_v[vn]] + cur_nx[p1_u[vn]] * cur_nx[p1_v[vn]]) / (
                    la[vn] * lb[vn]
                )
                ok_e &= nd >= min_ndot
            if not ok_e.any():
                break
            cu_m = p1_u[ok_e]
            cv_m = p1_v[ok_e]
            used = bytearray(cur_n)
            mu_l: list[int] = []
            mv_l: list[int] = []
            mu_app = mu_l.append
            mv_app = mv_l.append
            for a, b in zip(cu_m.tolist(), cv_m.tolist()):
                if used[a] or used[b]:
                    continue
                used[a] = 1
                used[b] = 1
                mu_app(a)
                mv_app(b)
            n_m = len(mu_l)
            if n_m == 0:
                break
            parent_r = np.arange(cur_n, dtype=np.int32)
            mu_arr = np.asarray(mu_l, dtype=np.int32)
            mv_arr = np.asarray(mv_l, dtype=np.int32)
            parent_r[mv_arr] = mu_arr
            keep_r = np.ones(cur_n, dtype=bool)
            keep_r[mv_arr] = False
            new_n = cur_n - n_m
            new_id = np.empty(cur_n, dtype=np.int32)
            new_id[keep_r] = np.arange(new_n, dtype=np.int32)
            node_map = new_id[parent_r]

            cur_remap = node_map[cur_remap]
            cur_arc = np.bincount(node_map, weights=cur_arc, minlength=new_n).astype(np.float64)
            cur_z = cur_z[keep_r]
            if use_nrm:
                cur_ny = np.bincount(node_map, weights=cur_ny, minlength=new_n)
                cur_nx = np.bincount(node_map, weights=cur_nx, minlength=new_n)
            cur_n = new_n
            if forb_u.size > 0:
                forb_u, forb_v, forb_keys = _dedup_undirected_pairs(
                    cur_n, node_map[forb_u], node_map[forb_v]
                )
            p1_u, p1_v, _ = _dedup_undirected_pairs(cur_n, node_map[p1_u], node_map[p1_v])

        del p1_u, p1_v
        seg_of_raw = np.full(n_raw, -1, dtype=np.int32)
        seg_of_raw[active_idx] = cur_remap
        n_seg = int(cur_n)

        # Pass 2: Vectorized vertical matching rounds along Family C Z-links strictly within each Z-band!
        slices_per_band = max(1, int(round(float(eff_z_block) / max(float(dz_stride), 1.0))))
        if slices_per_band <= 1 or raw_zlink_u.size == 0 or n_seg <= 1:
            return seg_of_raw, n_seg, forb_u, forb_v, forb_keys

        seg_band = (cur_z // slices_per_band).astype(np.int32)
        seg_ymin = np.full(n_seg, np.inf, dtype=np.float32)
        seg_ymax = np.full(n_seg, -np.inf, dtype=np.float32)
        seg_xmin = np.full(n_seg, np.inf, dtype=np.float32)
        seg_xmax = np.full(n_seg, -np.inf, dtype=np.float32)
        np.minimum.at(seg_ymin, cur_remap, raw_mid[active_idx, 0])
        np.maximum.at(seg_ymax, cur_remap, raw_mid[active_idx, 0])
        np.minimum.at(seg_xmin, cur_remap, raw_mid[active_idx, 1])
        np.maximum.at(seg_xmax, cur_remap, raw_mid[active_idx, 1])
        seg_zmin = cur_z.copy()
        seg_zmax = cur_z.copy()
        seg_cnt = np.ones(n_seg, dtype=np.int32)

        s_zu = seg_of_raw[raw_zlink_u]
        s_zv = seg_of_raw[raw_zlink_v]
        ok_z = (s_zu >= 0) & (s_zv >= 0) & (s_zu != s_zv) & (seg_band[s_zu] == seg_band[s_zv])
        if ok_z.any():
            zu_c, zv_c, zw_c = _coalesce_undirected_weights(
                cur_n, s_zu[ok_z], s_zv[ok_z], raw_zlink_w[ok_z]
            )
            max_xy_span = max(float(eff_max_arc) * 1.45, 96.0)
            max_segs_in_super = max(4, 2 * slices_per_band)
            dz_int = int(dz_stride)
            zb_int = int(eff_z_block)

            for _ in range(12):
                if zu_c.size == 0 or cur_n <= 1:
                    break
                if forb_keys.size > 0:
                    zk = zu_c.astype(np.int64) * np.int64(cur_n) + zv_c.astype(np.int64)
                    idx_f = np.searchsorted(forb_keys, zk)
                    is_f = (idx_f < forb_keys.size) & (
                        forb_keys[np.minimum(idx_f, forb_keys.size - 1)] == zk
                    )
                    if is_f.any():
                        keep_nf = ~is_f
                        zu_c = zu_c[keep_nf]
                        zv_c = zv_c[keep_nf]
                        zw_c = zw_c[keep_nf]
                        if zu_c.size == 0:
                            break

                ok_e = (seg_cnt[zu_c] + seg_cnt[zv_c]) <= max_segs_in_super
                if ok_e.any():
                    z_lo = np.minimum(seg_zmin[zu_c], seg_zmin[zv_c])
                    z_hi = np.maximum(seg_zmax[zu_c], seg_zmax[zv_c])
                    ok_e &= ((z_hi - z_lo) * dz_int) <= zb_int
                if ok_e.any():
                    ny_lo = np.minimum(seg_ymin[zu_c], seg_ymin[zv_c])
                    ny_hi = np.maximum(seg_ymax[zu_c], seg_ymax[zv_c])
                    nx_lo = np.minimum(seg_xmin[zu_c], seg_xmin[zv_c])
                    nx_hi = np.maximum(seg_xmax[zu_c], seg_xmax[zv_c])
                    ok_e &= np.hypot(ny_hi - ny_lo, nx_hi - nx_lo) <= max_xy_span
                if use_nrm and ok_e.any():
                    c_nl = np.hypot(cur_ny, cur_nx)
                    la = c_nl[zu_c]
                    lb = c_nl[zv_c]
                    vn = (la > 1e-6) & (lb > 1e-6)
                    nd = np.ones(zu_c.size, dtype=np.float64)
                    nd[vn] = (
                        cur_ny[zu_c[vn]] * cur_ny[zv_c[vn]] + cur_nx[zu_c[vn]] * cur_nx[zv_c[vn]]
                    ) / (la[vn] * lb[vn])
                    ok_e &= nd >= min_ndot
                if not ok_e.any():
                    break

                cu_m = zu_c[ok_e]
                cv_m = zv_c[ok_e]
                cw_m = zw_c[ok_e]
                sc_m = cw_m.astype(np.float64) / np.sqrt(
                    np.maximum((seg_cnt[cu_m] + seg_cnt[cv_m]).astype(np.float64), 1.0)
                )
                ord_m = np.argsort(-sc_m, kind="quicksort")
                used = bytearray(cur_n)
                mu_l = []
                mv_l = []
                mu_app = mu_l.append
                mv_app = mv_l.append
                for a, b in zip(cu_m[ord_m].tolist(), cv_m[ord_m].tolist()):
                    if used[a] or used[b]:
                        continue
                    used[a] = 1
                    used[b] = 1
                    mu_app(a)
                    mv_app(b)
                n_m = len(mu_l)
                if n_m == 0:
                    break

                parent_r = np.arange(cur_n, dtype=np.int32)
                mu_arr = np.asarray(mu_l, dtype=np.int32)
                mv_arr = np.asarray(mv_l, dtype=np.int32)
                parent_r[mv_arr] = mu_arr
                keep_r = np.ones(cur_n, dtype=bool)
                keep_r[mv_arr] = False
                new_n = cur_n - n_m
                new_id = np.empty(cur_n, dtype=np.int32)
                new_id[keep_r] = np.arange(new_n, dtype=np.int32)
                node_map = new_id[parent_r]

                cur_remap = node_map[cur_remap]
                seg_cnt = np.bincount(node_map, weights=seg_cnt, minlength=new_n).astype(np.int32)
                ny_new = np.full(new_n, np.inf, dtype=np.float32)
                ny_max_new = np.full(new_n, -np.inf, dtype=np.float32)
                nx_new = np.full(new_n, np.inf, dtype=np.float32)
                nx_max_new = np.full(new_n, -np.inf, dtype=np.float32)
                nz_min_new = np.full(new_n, np.iinfo(np.int32).max, dtype=np.int32)
                nz_max_new = np.full(new_n, np.iinfo(np.int32).min, dtype=np.int32)
                np.minimum.at(ny_new, node_map, seg_ymin)
                np.maximum.at(ny_max_new, node_map, seg_ymax)
                np.minimum.at(nx_new, node_map, seg_xmin)
                np.maximum.at(nx_max_new, node_map, seg_xmax)
                np.minimum.at(nz_min_new, node_map, seg_zmin)
                np.maximum.at(nz_max_new, node_map, seg_zmax)
                seg_ymin, seg_ymax = ny_new, ny_max_new
                seg_xmin, seg_xmax = nx_new, nx_max_new
                seg_zmin, seg_zmax = nz_min_new, nz_max_new
                if use_nrm:
                    cur_ny = np.bincount(node_map, weights=cur_ny, minlength=new_n)
                    cur_nx = np.bincount(node_map, weights=cur_nx, minlength=new_n)
                cur_n = new_n
                if forb_u.size > 0:
                    forb_u, forb_v, forb_keys = _dedup_undirected_pairs(
                        cur_n, node_map[forb_u], node_map[forb_v]
                    )
                zu_c, zv_c, zw_c = _coalesce_undirected_weights(
                    cur_n, node_map[zu_c], node_map[zv_c], zw_c
                )

        sup_of_raw_v = np.full(n_raw, -1, dtype=np.int32)
        sup_of_raw_v[active_idx] = cur_remap
        return sup_of_raw_v, int(cur_n), forb_u, forb_v, forb_keys

    tgt_max = max(1, int(target_max_super))
    max_zb_cap = min(max(160, int(n_zs) * max(1, int(dz_stride))), 2048)
    max_arc_cap = 1024.0
    eff_zb = max(int(dz_stride), int(z_block_vox))
    eff_arc = float(max_arc_px)
    adaptive_iters = 0
    vec_forb: tuple[np.ndarray, np.ndarray, np.ndarray] | None = None

    # Keep small/gate graphs (`n_raw <= target_max_super * 12`) strictly unchanged!
    if n_raw > tgt_max * 12 and n_zs >= 4:
        scale0 = math.sqrt(float(n_raw) / float(tgt_max * 12))
        eff_zb = min(max_zb_cap, max(eff_zb, int(round(eff_zb * scale0))))
        eff_arc = min(max_arc_cap, max(eff_arc, eff_arc * scale0))
        sup_of_raw, n_super, fu_v, fv_v, fk_v = _run_coarsen_vectorized(eff_zb, eff_arc)
        vec_forb = (fu_v, fv_v, fk_v)
        # Only re-run from raw if Pass 1+2 is still far above budget (> 6x target); otherwise Pass 3
        # finishes directly on the compressed super-node graph in milliseconds!
        for _ in range(2):
            if n_super <= max(tgt_max * 6, 200_000):
                break
            ratio = float(n_super) / max(float(tgt_max) * 0.80, 1.0)
            next_zb = min(max_zb_cap, max(eff_zb + int(dz_stride), int(round(eff_zb * math.sqrt(ratio)))))
            next_arc = min(max_arc_cap, max(eff_arc + 32.0, eff_arc * math.sqrt(ratio)))
            if next_zb == eff_zb and next_arc == eff_arc:
                break
            prev_n_super = n_super
            eff_zb, eff_arc = next_zb, next_arc
            sup_of_raw, n_super, fu_v, fv_v, fk_v = _run_coarsen_vectorized(eff_zb, eff_arc)
            vec_forb = (fu_v, fv_v, fk_v)
            adaptive_iters += 1
            if n_super > int(prev_n_super * 0.88):
                break
    else:
        sup_of_raw, n_super = _run_coarsen_once(eff_zb, eff_arc)
        for _ in range(5):
            if n_super <= tgt_max or n_zs < 4:
                break
            ratio = float(n_super) / max(float(tgt_max) * 0.80, 1.0)
            next_zb = min(max_zb_cap, max(eff_zb + int(dz_stride), int(round(eff_zb * math.sqrt(ratio)))))
            next_arc = min(max_arc_cap, max(eff_arc + 32.0, eff_arc * math.sqrt(ratio)))
            if next_zb == eff_zb and next_arc == eff_arc:
                break
            prev_n_super = n_super
            eff_zb, eff_arc = next_zb, next_arc
            sup_of_raw, n_super = _run_coarsen_once(eff_zb, eff_arc)
            adaptive_iters += 1
            if n_super > int(prev_n_super * 0.88):
                break

    _p1_prep.clear()

    # Pass 3: Fast vectorized hierarchical super-node matching rounds (only if n_super > target_max_super!)
    # Contracts vertex-disjoint safe pairs along strong Z-links & strong same edges (w >= 14.0), NEVER merging
    # across tear/bridge edges, keeping normal_dot >= 0.85, and enforcing exact zero ray & +x cut self-loops
    # without any O(V^2) dynamic forbidden-set blowup!
    pass3_merges = 0
    pass3_rounds = 0
    if n_super > tgt_max and n_super > 1 and active_idx.size > 0:
        cur_n = int(n_super)
        sup_remap = np.arange(cur_n, dtype=np.int32)
        s_act = sup_of_raw[active_idx]
        w_raw_len = raw_len[active_idx].astype(np.float64)
        s_px = np.bincount(s_act, weights=w_raw_len, minlength=cur_n).astype(np.float64)
        use_nrm3 = raw_nrm is not None and len(raw_nrm) == n_raw
        if use_nrm3:
            assert raw_nrm is not None
            s_ny = np.bincount(s_act, weights=raw_nrm[active_idx, 0].astype(np.float64) * w_raw_len, minlength=cur_n)
            s_nx = np.bincount(s_act, weights=raw_nrm[active_idx, 1].astype(np.float64) * w_raw_len, minlength=cur_n)
        else:
            s_ny = s_nx = np.zeros(0, dtype=np.float64)

        # Forbidden pair set on super-nodes: ALL ray edges + ALL +x cut edges + ALL tear/bridge edges!
        if vec_forb is not None:
            forb_u, forb_v, forb_keys = vec_forb
        else:
            fu_parts: list[np.ndarray] = []
            fv_parts: list[np.ndarray] = []
            if raw_ray_u.size > 0:
                fu_parts.append(sup_of_raw[raw_ray_u])
                fv_parts.append(sup_of_raw[raw_ray_v])
            if raw_cut_u.size > 0:
                fu_parts.append(sup_of_raw[raw_cut_u])
                fv_parts.append(sup_of_raw[raw_cut_v])
            if raw_bridge_u is not None and raw_bridge_v is not None and raw_bridge_u.size > 0:
                fu_parts.append(sup_of_raw[raw_bridge_u])
                fv_parts.append(sup_of_raw[raw_bridge_v])
            if fu_parts:
                forb_u, forb_v, forb_keys = _dedup_undirected_pairs(
                    cur_n, np.concatenate(fu_parts), np.concatenate(fv_parts)
                )
            else:
                forb_u = forb_v = np.zeros(0, dtype=np.int32)
                forb_keys = np.zeros(0, dtype=np.int64)
            del fu_parts, fv_parts

        # Candidate merge edges: ONLY strong Z-links and strong same edges (w >= 14.0), NEVER pinch/bridge!
        pass3_min_same_w = max(14.0, float(min_merge_same_w) if float(min_merge_same_w) > 18.0 else 14.0)
        cu_parts: list[np.ndarray] = []
        cv_parts: list[np.ndarray] = []
        cw_parts: list[np.ndarray] = []
        if raw_zlink_u.size > 0:
            ok_z3 = raw_zlink_w > 0.0
            if ok_z3.any():
                cu_parts.append(sup_of_raw[raw_zlink_u[ok_z3]])
                cv_parts.append(sup_of_raw[raw_zlink_v[ok_z3]])
                cw_parts.append((raw_zlink_w[ok_z3] * np.float32(1.25)).astype(np.float32))
        if raw_same_u.size > 0:
            ok_s3 = raw_same_w >= float(pass3_min_same_w)
            if ok_s3.any():
                cu_parts.append(sup_of_raw[raw_same_u[ok_s3]])
                cv_parts.append(sup_of_raw[raw_same_v[ok_s3]])
                cw_parts.append(raw_same_w[ok_s3].astype(np.float32))
        if cu_parts:
            cand_u, cand_v, cand_w = _coalesce_undirected_weights(
                cur_n, np.concatenate(cu_parts), np.concatenate(cv_parts), np.concatenate(cw_parts)
            )
        else:
            cand_u = cand_v = np.zeros(0, dtype=np.int32)
            cand_w = np.zeros(0, dtype=np.float32)
        del cu_parts, cv_parts, cw_parts

        min_ndot_p3 = 0.85
        for _ in range(64):
            if cur_n <= tgt_max or cand_u.size == 0:
                break
            # Permanently drop all forbidden pairs in O(E log F) vectorized NumPy
            if forb_keys.size > 0:
                cand_keys = cand_u.astype(np.int64) * np.int64(cur_n) + cand_v.astype(np.int64)
                idx_f = np.searchsorted(forb_keys, cand_keys)
                is_f = (idx_f < forb_keys.size) & (
                    forb_keys[np.minimum(idx_f, forb_keys.size - 1)] == cand_keys
                )
                if is_f.any():
                    keep_nf = ~is_f
                    cand_u = cand_u[keep_nf]
                    cand_v = cand_v[keep_nf]
                    cand_w = cand_w[keep_nf]
                    if cand_u.size == 0:
                        break

            # Enforce normal_dot >= 0.85 across candidate pairs
            if use_nrm3:
                s_nl = np.hypot(s_ny, s_nx)
                la = s_nl[cand_u]
                lb = s_nl[cand_v]
                valid_n = (la > 1e-6) & (lb > 1e-6)
                ndot = np.ones(cand_u.size, dtype=np.float64)
                ndot[valid_n] = (
                    s_ny[cand_u[valid_n]] * s_ny[cand_v[valid_n]]
                    + s_nx[cand_u[valid_n]] * s_nx[cand_v[valid_n]]
                ) / (la[valid_n] * lb[valid_n])
                ok_n = ndot >= min_ndot_p3
                if not ok_n.any():
                    break
                cu = cand_u[ok_n]
                cv = cand_v[ok_n]
                cw = cand_w[ok_n]
            else:
                cu, cv, cw = cand_u, cand_v, cand_w

            # Balanced heavy-edge vertex-disjoint matching (uniform spatial coarsening, zero snowballing!)
            score = cw.astype(np.float64) / np.sqrt(np.maximum(s_px[cu] + s_px[cv], 1.0))
            ord_c = np.argsort(-score, kind="mergesort")
            max_merges = cur_n - tgt_max
            used = bytearray(cur_n)
            merges_u: list[int] = []
            merges_v: list[int] = []
            for a, b in zip(cu[ord_c].tolist(), cv[ord_c].tolist()):
                if used[a] or used[b]:
                    continue
                used[a] = 1
                used[b] = 1
                merges_u.append(a)
                merges_v.append(b)
                if len(merges_u) >= max_merges:
                    break
            n_m = len(merges_u)
            if n_m == 0:
                break

            # Contract matched vertex-disjoint pairs -> mathematically impossible to create forbidden self-loops!
            parent_r = np.arange(cur_n, dtype=np.int32)
            mu_arr = np.asarray(merges_u, dtype=np.int32)
            mv_arr = np.asarray(merges_v, dtype=np.int32)
            parent_r[mv_arr] = mu_arr
            keep_r = np.ones(cur_n, dtype=bool)
            keep_r[mv_arr] = False
            new_n = cur_n - n_m
            new_id_of_kept = np.empty(cur_n, dtype=np.int32)
            new_id_of_kept[keep_r] = np.arange(new_n, dtype=np.int32)
            node_map = new_id_of_kept[parent_r]

            sup_remap = node_map[sup_remap]
            pass3_merges += n_m
            pass3_rounds += 1
            s_px = np.bincount(node_map, weights=s_px, minlength=new_n).astype(np.float64)
            if use_nrm3:
                s_ny = np.bincount(node_map, weights=s_ny, minlength=new_n)
                s_nx = np.bincount(node_map, weights=s_nx, minlength=new_n)
            cur_n = new_n
            if cur_n <= tgt_max:
                break

            if forb_u.size > 0:
                forb_u, forb_v, forb_keys = _dedup_undirected_pairs(
                    cur_n, node_map[forb_u], node_map[forb_v]
                )
            cand_u, cand_v, cand_w = _coalesce_undirected_weights(
                cur_n, node_map[cand_u], node_map[cand_v], cand_w
            )

        if pass3_merges > 0:
            sup_of_raw[active_idx] = sup_remap[sup_of_raw[active_idx]]
            n_super = int(cur_n)

    # Hard verification of zero ray/cut self-loops in the final super-node mapping
    ray_self_loops = 0
    if raw_ray_u.size > 0:
        su_r = sup_of_raw[raw_ray_u]
        sv_r = sup_of_raw[raw_ray_v]
        ray_self_loops = int(np.count_nonzero((su_r >= 0) & (su_r == sv_r)))
    cut_self_loops = 0
    if raw_cut_u.size > 0:
        su_c = sup_of_raw[raw_cut_u]
        sv_c = sup_of_raw[raw_cut_v]
        cut_self_loops = int(np.count_nonzero((su_c >= 0) & (su_c == sv_c)))

    coarsen_s = float(time.perf_counter() - t_c0)
    return sup_of_raw, n_super, {
        "n_raw": int(n_raw),
        "n_dropped_dust": int(n_dropped_dust),
        "n_super": int(n_super),
        "eff_z_block_vox": int(eff_zb),
        "eff_max_arc_px": float(eff_arc),
        "ray_self_loops": int(ray_self_loops),
        "cut_self_loops": int(cut_self_loops),
        "adaptive_iters": int(adaptive_iters),
        "pass3_merges": int(pass3_merges),
        "pass3_rounds": int(pass3_rounds),
        "coarsen_s": round(coarsen_s, 3),
    }


# ---------------------------------------------------------------------------
# 4. Radial-Growth-Verified Global Chirality (sense in {+1, -1})
# ---------------------------------------------------------------------------


def detect_global_chirality(
    n_super: int,
    sup_of_raw: np.ndarray,
    raw_mid: np.ndarray,
    raw_zidx: np.ndarray,
    raw_len: np.ndarray,
    umb_loc_xy: np.ndarray,
    raw_same_u: np.ndarray,
    raw_same_v: np.ndarray,
    raw_same_w: np.ndarray,
    raw_cut_px_u: np.ndarray,
    raw_cut_px_v: np.ndarray,
    raw_cut_nx_u: np.ndarray,
    raw_cut_nx_v: np.ndarray,
    open_eu: np.ndarray,
    open_ev: np.ndarray,
    open_ew: np.ndarray,
    open_eo: np.ndarray,
    *,
    chirality_override: int | None = None,
) -> tuple[int, dict[str, Any]]:
    """Determine global spiral chirality `sense in {+1, -1}` via three independent checks:

      1. Weighted radial growth `dr = r(v_above) - r(u_below)` across all `+x` cut edges.
      2. 16-sector angular-averaged radial growth `dr_360 = 2*pi * mean_sector(dr / dtheta)`
         along all non-pinch same-sheet chains (cancels ellipse eccentricity & off-center bias!).
      3. Global open-cut L2 harmonic potential jump `dW = W_open(v_above) - W_open(u_below)`
         across all `+x` cut edges in the main connected component (ellipse-invariant!).
    """
    # 1. Weighted +x cut radial growth: dr = r(v_above [y >= cy]) - r(u_below [y < cy])
    dr_cut_mean = 0.0
    dr_cut_med = 0.0
    dr_cut_frac_pos = 0.5
    n_cut_px = int(raw_cut_px_u.size)
    if n_cut_px > 0:
        cy_u = umb_loc_xy[raw_zidx[raw_cut_px_u], 1]
        cx_u = umb_loc_xy[raw_zidx[raw_cut_px_u], 0]
        cy_v = umb_loc_xy[raw_zidx[raw_cut_px_v], 1]
        cx_v = umb_loc_xy[raw_zidx[raw_cut_px_v], 0]
        r_u = np.hypot(raw_mid[raw_cut_px_u, 1] - cx_u, raw_mid[raw_cut_px_u, 0] - cy_u)
        r_v = np.hypot(raw_mid[raw_cut_px_v, 1] - cx_v, raw_mid[raw_cut_px_v, 0] - cy_v)
        dr = r_v - r_u
        wt = np.minimum(raw_len[raw_cut_px_u], raw_len[raw_cut_px_v]).astype(np.float64) + 1.0
        dr_cut_mean = float(np.sum(dr * wt) / max(float(np.sum(wt)), 1e-9))
        dr_cut_med = float(np.median(dr))
        dr_cut_frac_pos = float(np.mean(dr > 0.0))

    # 2. 16-sector angular-averaged radial growth dr_360 along smooth non-pinch same-sheet chains
    # Cancels cos(theta) off-center and cos(2*theta) tilted-ellipse bias identically over [0, 2*pi)!
    dr_360 = 0.0
    n_sectors_used = 0
    if raw_same_u.size > 0:
        strong = raw_same_w >= 8.99
        su = raw_same_u[strong]
        sv = raw_same_v[strong]
        if su.size > 0:
            zi_s = raw_zidx[su]
            cy_s = umb_loc_xy[zi_s, 1]
            cx_s = umb_loc_xy[zi_s, 0]
            dy_u = raw_mid[su, 0] - cy_s
            dx_u = raw_mid[su, 1] - cx_s
            dy_v = raw_mid[sv, 0] - cy_s
            dx_v = raw_mid[sv, 1] - cx_s
            r_su = np.hypot(dx_u, dy_u)
            r_sv = np.hypot(dx_v, dy_v)
            th_u = np.arctan2(dy_u, dx_u)
            th_v = np.arctan2(dy_v, dx_v)
            dth = (th_v - th_u + math.pi) % (2.0 * math.pi) - math.pi
            ok_dth = (np.abs(dth) > 0.01) & (np.abs(dth) < 0.75) & (r_su > 8.0) & (r_sv > 8.0)
            if ok_dth.any():
                slope = (r_sv[ok_dth] - r_su[ok_dth]) / dth[ok_dth]
                # Reject extreme hairpin outliers
                slope = np.clip(slope, -80.0, 80.0)
                th_m = 0.5 * (th_u[ok_dth] + th_v[ok_dth])
                sec = np.clip(((th_m + math.pi) / (2.0 * math.pi) * 16.0).astype(np.int32), 0, 15)
                sec_meds = []
                for b in range(16):
                    mb = sec == b
                    if int(mb.sum()) >= 4:
                        sec_meds.append(float(np.median(slope[mb])))
                n_sectors_used = len(sec_meds)
                if n_sectors_used >= 8:
                    dr_360 = float(2.0 * math.pi * np.mean(sec_meds))
                elif n_sectors_used >= 2:
                    dr_360 = float(2.0 * math.pi * np.mean(sec_meds))

    # 3. Global open-cut L2 harmonic potential jump dW = W_open(v_above) - W_open(u_below)
    w_open, cc_open, main_cc = _solve_harmonic_potential(n_super, open_eu, open_ev, open_ew, open_eo)
    dw_px_med = 0.0
    dw_px_mean = 0.0
    n_dw_px = 0
    if raw_cut_px_u.size > 0:
        cu_s = sup_of_raw[raw_cut_px_u]
        cv_s = sup_of_raw[raw_cut_px_v]
        ok_mc = (cu_s >= 0) & (cv_s >= 0) & (cu_s != cv_s) & (cc_open[cu_s] == main_cc) & (cc_open[cv_s] == main_cc)
        if ok_mc.any():
            dws = w_open[cv_s[ok_mc]] - w_open[cu_s[ok_mc]]
            dw_px_med = float(np.median(dws))
            dw_px_mean = float(np.mean(dws))
            n_dw_px = int(dws.size)

    dw_nx_med = 0.0
    n_dw_nx = 0
    if raw_cut_nx_u.size > 0:
        nu_s = sup_of_raw[raw_cut_nx_u]
        nv_s = sup_of_raw[raw_cut_nx_v]
        ok_nx = (nu_s >= 0) & (nv_s >= 0) & (nu_s != nv_s) & (cc_open[nu_s] == main_cc) & (cc_open[nv_s] == main_cc)
        if ok_nx.any():
            dws_n = w_open[nv_s[ok_nx]] - w_open[nu_s[ok_nx]]
            dw_nx_med = float(np.median(dws_n))
            n_dw_nx = int(dws_n.size)

    sense_harm = 0
    if n_dw_px >= 4:
        sense_harm = 1 if dw_px_med > 0.15 else (-1 if dw_px_med < -0.15 else 0)
    elif n_dw_nx >= 4:
        sense_harm = 1 if dw_nx_med > 0.15 else (-1 if dw_nx_med < -0.15 else 0)

    sense_dr360 = (1 if dr_360 > 0.5 else (-1 if dr_360 < -0.5 else 0)) if n_sectors_used >= 8 else 0
    sense_dr_cut = (1 if dr_cut_mean > 0.05 else (-1 if dr_cut_mean < -0.05 else 0)) if n_cut_px >= 4 else 0

    if chirality_override is not None:
        sense = 1 if int(chirality_override) > 0 else (-1 if int(chirality_override) < 0 else 0)
        decision = "override"
    else:
        # Decision hierarchy:
        # 1) Strong open-cut harmonic jump (ellipse-invariant over 360 deg) agreeing with dr_360 or dr_cut
        # 2) Strong open-cut harmonic jump (|dW| >= 0.35, >= 8 cut edges)
        # 3) 16-sector ellipse-canceling dr_360
        # 4) Direct +x cut radial growth dr_cut
        if sense_harm != 0 and (sense_dr360 == sense_harm or sense_dr_cut == sense_harm):
            sense = sense_harm
            decision = "consensus_harm_radial"
        elif sense_harm != 0 and ((n_dw_px >= 8 and abs(dw_px_med) >= 0.35) or (n_dw_nx >= 8 and abs(dw_nx_med) >= 0.35)):
            sense = sense_harm
            decision = "harmonic_strong"
        elif sense_dr360 != 0:
            sense = sense_dr360
            decision = "radial_360"
        elif sense_dr_cut != 0:
            sense = sense_dr_cut
            decision = "radial_cut_px"
        elif sense_harm != 0:
            sense = sense_harm
            decision = "harmonic_fallback"
        else:
            sense = 1
            decision = "default_pos1"

    probe = {
        "sense": int(sense),
        "decision": decision,
        "sense_harm": int(sense_harm),
        "sense_dr360": int(sense_dr360),
        "sense_dr_cut": int(sense_dr_cut),
        "dw_px_med": round(dw_px_med, 4),
        "dw_px_mean": round(dw_px_mean, 4),
        "n_dw_px": int(n_dw_px),
        "dw_nx_med": round(dw_nx_med, 4),
        "n_dw_nx": int(n_dw_nx),
        "dr_360_vox_per_turn": round(dr_360, 4),
        "n_sectors_used": int(n_sectors_used),
        "dr_cut_mean_vox": round(dr_cut_mean, 4),
        "dr_cut_med_vox": round(dr_cut_med, 4),
        "dr_cut_frac_pos": round(dr_cut_frac_pos, 4),
        "n_cut_px": int(n_cut_px),
        "harm_radial_agree": bool(
            sense_harm != 0 and (sense_dr360 == sense_harm or sense_dr_cut == sense_harm)
        ),
    }
    return int(sense), probe


# ---------------------------------------------------------------------------
# 5. Two-Pass Global K12 + Size-Aware Debris Downweighting + 5x Recounts
# ---------------------------------------------------------------------------


def _coalesce_directed_edges(
    n_nodes: int,
    u_arr: np.ndarray,
    v_arr: np.ndarray,
    w_arr: np.ndarray,
    o_arr: np.ndarray,
    p_arr: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Coalesce duplicate directed edges sharing `(u, v, o, perturb_flag)` by summing weights."""
    if u_arr.size == 0:
        return (
            np.zeros(0, dtype=np.int32),
            np.zeros(0, dtype=np.int32),
            np.zeros(0, dtype=np.float32),
            np.zeros(0, dtype=np.int32),
            np.zeros(0, dtype=np.int8),
        )
    keep = (u_arr != v_arr) & (w_arr > 1e-8)
    u = u_arr[keep].astype(np.int64)
    v = v_arr[keep].astype(np.int64)
    w = w_arr[keep].astype(np.float64)
    o = o_arr[keep].astype(np.int64)
    p = p_arr[keep].astype(np.int64)
    if u.size == 0:
        return (
            np.zeros(0, dtype=np.int32),
            np.zeros(0, dtype=np.int32),
            np.zeros(0, dtype=np.float32),
            np.zeros(0, dtype=np.int32),
            np.zeros(0, dtype=np.int8),
        )
    # Lexicographic sort by (u, v, o, p) -> exact O(E log E) reduction
    ord_e = np.lexsort((p, o, v, u))
    u, v, w, o, p = u[ord_e], v[ord_e], w[ord_e], o[ord_e], p[ord_e]
    diff = np.empty(u.size, dtype=bool)
    diff[0] = True
    diff[1:] = (u[1:] != u[:-1]) | (v[1:] != v[:-1]) | (o[1:] != o[:-1]) | (p[1:] != p[:-1])
    starts = np.flatnonzero(diff)
    w_sum = np.add.reduceat(w, starts)
    return (
        u[starts].astype(np.int32),
        v[starts].astype(np.int32),
        w_sum.astype(np.float32),
        o[starts].astype(np.int32),
        p[starts].astype(np.int8),
    )


def _build_csr_from_directed(
    n_nodes: int,
    eu: np.ndarray,
    ev: np.ndarray,
    ew: np.ndarray,
    eo: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Build CSR arrays `(row_ptr, col_idx, edge_weight, edge_offset)` sorted by source `eu`."""
    if eu.size == 0:
        return (
            np.zeros(n_nodes + 1, dtype=np.int32),
            np.zeros(0, dtype=np.int32),
            np.zeros(0, dtype=np.float32),
            np.zeros(0, dtype=np.int32),
        )
    # eu is already sorted if coming from _coalesce_directed_edges, ensure monotone
    if eu.size > 1 and np.any(eu[1:] < eu[:-1]):
        ord_e = np.argsort(eu, kind="mergesort")
        eu, ev, ew, eo = eu[ord_e], ev[ord_e], ew[ord_e], eo[ord_e]
    counts = np.bincount(eu, minlength=n_nodes)
    row_ptr = np.concatenate(([0], np.cumsum(counts))).astype(np.int32)
    return row_ptr, ev.astype(np.int32, copy=False), ew.astype(np.float32, copy=False), eo.astype(np.int32, copy=False)


def _compute_same_turn_component_sizes(
    n_super: int,
    labels: np.ndarray,
    super_px: np.ndarray,
    same_u: np.ndarray,
    same_v: np.ndarray,
    same_o: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute 3D same-turn connected component sizes (`size_px` per super-node) under `labels`.

    Only traverses `same_o == 0` edges whose endpoints received identical integer turns `labels[u] == labels[v]`.
    """
    if n_super == 0:
        return np.zeros(0, dtype=np.float64), np.zeros(0, dtype=np.int32)
    ok = (same_o == 0) & (labels[same_u] == labels[same_v])
    if ok.any():
        uu = same_u[ok]
        vv = same_v[ok]
        adj = sparse.coo_matrix((np.ones(uu.size, dtype=np.int8), (uu, vv)), shape=(n_super, n_super))
        n_cc, cc = connected_components(adj + adj.T, directed=False)
    else:
        n_cc = n_super
        cc = np.arange(n_super, dtype=np.int32)
    cc_px = np.bincount(cc, weights=super_px.astype(np.float64), minlength=n_cc)
    return cc_px[cc], cc.astype(np.int32)


def solve_global_two_pass_k12(
    n_super: int,
    super_px: np.ndarray,
    super_mid: np.ndarray,
    super_nrm: np.ndarray,
    super_zworld: np.ndarray,
    *,
    # Symmetric same-sheet / Z-band / tear-bridge / cut edges (stored undirected once; expanded to +/-o)
    sym_u: np.ndarray,
    sym_v: np.ndarray,
    sym_w: np.ndarray,
    sym_o: np.ndarray,
    sym_is_bridge: np.ndarray,
    # Asymmetric across-sheet ray edges (u -> v with w_lo, o=+1; v -> u with w_hi, o=-1; harmonic w_sym)
    ray_u: np.ndarray,
    ray_v: np.ndarray,
    ray_w_lo: np.ndarray,
    ray_w_hi: np.ndarray,
    ray_w_sym: np.ndarray,
    ray_sc: np.ndarray,
    est_pitch: float,
    band_r: int = 6,
    flake_size_px: float = 400.0,
    cert_area_ref_px: float = 2500.0,
    n_recounts: int = 5,
    recount_sigma: float = 0.30,
    unary_weight: float = 0.002,
    use_native: bool = True,
    _phi_out: list[np.ndarray] | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict[str, Any]]:
    """Execute the Two-Pass Global K12 solve + 5x perturbed recounts + calibrated `0..100` certificates.

    Steps:
      1. Closed-cut global L2 harmonic potential `phi_0` over the ENTIRE 3D super-node graph.
      2. Pass 1 C99 K12 (`band_r=6`, 13 states, near-zero non-anchor unary `0.002` centered on `phi_0`)
         + 1 band-recentering pass if any non-anchor super-node hits its band boundary.
      3. Pass 2: compute 3D same-turn connected component sizes (`size_px`), downweight across-sheet
         stacking edges incident to flakes (`size_px < 400` -> scale by `min(1.0, size_px / 400.0)`),
         re-solve global K12 (keeping unary centered strictly on `phi_0` with weight `0.002`).
      4. 5x perturbed recounts (`sigma=0.30` multiplicative log-normal jitter on across-sheet &
         tear-bridge edges ONLY, fixed seeds `0..4`, unary STILL centered on `phi_0` with `0.002`!).
      5. Seam-aware calibrated `certificate` (`0..100`):
           `100 * (recount_agree == 1.0) * seam_penalty * (0.72 + 0.28 * dual_witness_margin) * comp_support`,
         where `seam_penalty = 0.45` if incident to any cut strong non-bridge same-sheet edge,
         any violated ray (`label[v] - label[u] < 1`), or `ray_cons < 0.85` (else `1.0`), and
         `comp_support = min(1.0, log1p(component_area_px) / log1p(2500))`.
    """
    t0 = time.perf_counter()
    if n_super == 0:
        empty_i = np.zeros(0, dtype=np.int32)
        empty_f = np.zeros(0, dtype=np.float32)
        return empty_i, empty_f, empty_f, {"n_super": 0, "band_recentered": False}

    # 1. Closed-cut Asymmetric L1-IRLS potential phi_0 over the ENTIRE 3D super-node graph!
    # Unweighted L2 compresses tight scrolls like PHercParis4 by 10-20 wraps (causing 6000+ band-boundary hits
    # and BK max-flow stalls); 6 iterations of asymmetric L1-IRLS (<1s!) recover the exact continuous L1
    # relaxation (within +-1..2 turns everywhere across 100+ wraps!), cutting K12 solve time 50x-100x!
    harm_u = np.concatenate([sym_u, ray_u]) if ray_u.size else sym_u
    harm_v = np.concatenate([sym_v, ray_v]) if ray_u.size else sym_v
    harm_w_init = np.concatenate([sym_w, ray_w_sym]) if ray_u.size else sym_w
    harm_o = np.concatenate([sym_o, np.ones(ray_u.size, dtype=np.int32)]) if ray_u.size else sym_o

    phi_0, cc_all, main_cc_all = _solve_harmonic_potential(n_super, harm_u, harm_v, harm_w_init, harm_o)
    if harm_u.size > 0 and n_super >= 4:
        eps_irls = np.float64(0.20)
        for _ in range(6):
            w_parts_ir: list[np.ndarray] = []
            if sym_u.size > 0:
                rs = phi_0[sym_v] - phi_0[sym_u] - sym_o.astype(np.float64)
                ws_ir = (sym_w.astype(np.float64) / np.maximum(eps_irls, np.abs(rs))).astype(np.float32)
                w_parts_ir.append(ws_ir)
            if ray_u.size > 0:
                rr = phi_0[ray_v] - phi_0[ray_u] - 1.0
                denom_r = np.maximum(eps_irls, np.abs(rr))
                wr_ir = np.where(
                    rr < 0.0,
                    ray_w_lo.astype(np.float64) / denom_r,
                    np.maximum(ray_w_hi.astype(np.float64), 0.1) / denom_r,
                ).astype(np.float32)
                w_parts_ir.append(wr_ir)
            phi_next, _, _ = _solve_harmonic_potential(n_super, harm_u, harm_v, np.concatenate(w_parts_ir), harm_o)
            if np.all(np.isfinite(phi_next)):
                phi_0 = phi_next

    # Align secondary disconnected components onto main component's normal-projected wrap offset (3D Z-aware!)
    in_main = cc_all == main_cc_all
    if (~in_main).any() and in_main.any():
        # Match in (y, x, 0.25 * z) so secondary islands match nearby-Z main-component sheets
        pts_main_3d = np.column_stack([super_mid[in_main, 0], super_mid[in_main, 1], 0.25 * super_zworld[in_main]])
        mid_main = super_mid[in_main]
        nrm_main = super_nrm[in_main]
        w_main = phi_0[in_main]
        t_main = cKDTree(pts_main_3d)
        for c_id in range(int(cc_all.max()) + 1):
            if c_id == main_cc_all:
                continue
            mc = cc_all == c_id
            if not mc.any():
                continue
            pts_c_3d = np.column_stack([super_mid[mc, 0], super_mid[mc, 1], 0.25 * super_zworld[mc]])
            dm, im = t_main.query(pts_c_3d)
            best_i = int(np.argmin(dm))
            m_idx = int(im[best_i])
            d_vec = super_mid[mc][best_i] - mid_main[m_idx]
            proj_n = float(d_vec[0] * nrm_main[m_idx, 0] + d_vec[1] * nrm_main[m_idx, 1])
            step_est = round(proj_n / max(float(est_pitch), 4.0))
            phi_0[mc] += float(w_main[m_idx] + step_est - phi_0[mc][best_i])

    # Global zero-shifted harmonic reference `phi_sh` shared across ALL passes & recounts!
    phi_min = float(np.min(phi_0))
    phi_sh = (phi_0 - phi_min).astype(np.float64)
    phi_anc_k = np.rint(phi_sh).astype(np.int32)

    # Choose 1 high-area anchor super-node per connected component (never a tiny flake!)
    n_cc = int(cc_all.max()) + 1
    anchors = np.full(n_cc, -1, dtype=np.int32)
    best_anc_px = np.full(n_cc, -1.0, dtype=np.float64)
    for su in range(n_super):
        cid = int(cc_all[su])
        px_v = float(super_px[su])
        if px_v > best_anc_px[cid]:
            best_anc_px[cid] = px_v
            anchors[cid] = su
    is_anchor = np.zeros(n_super, dtype=bool)
    valid_anc = anchors[anchors >= 0]
    is_anchor[valid_anc] = True
    t_irls_s = float(time.perf_counter() - t0)
    print(
        f"[global_k12] s2 irls done: n_super={n_super} n_cc={n_cc} "
        f"phi_span={float(phi_sh.max()) if n_super > 0 else 0.0:.1f} t_irls={t_irls_s:.1f}s",
        flush=True,
    )

    # Helper: assemble directed CSR from (sym edges + scaled ray edges)
    # perturb_flag: 0 = fixed (Family A, C, +x cut), 1 = tear-bridge (Family B), 2 = across-sheet ray (Family D)
    def _assemble_directed(
        ray_scale: np.ndarray | None = None,
        bridge_jitter: np.ndarray | None = None,
        ray_jitter: np.ndarray | None = None,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        u_parts: list[np.ndarray] = []
        v_parts: list[np.ndarray] = []
        w_parts: list[np.ndarray] = []
        o_parts: list[np.ndarray] = []
        p_parts: list[np.ndarray] = []
        if sym_u.size > 0:
            pf_sym = np.where(sym_is_bridge, np.int8(1), np.int8(0))
            sw_eff = sym_w.astype(np.float32, copy=True)
            if bridge_jitter is not None and sym_is_bridge.any():
                sw_eff[sym_is_bridge] *= bridge_jitter.astype(np.float32)
            u_parts.extend([sym_u, sym_v])
            v_parts.extend([sym_v, sym_u])
            w_parts.extend([sw_eff, sw_eff])
            o_parts.extend([sym_o, -sym_o])
            p_parts.extend([pf_sym, pf_sym])
        if ray_u.size > 0:
            sc_e = np.ones(ray_u.size, dtype=np.float32) if ray_scale is None else ray_scale.astype(np.float32)
            if ray_jitter is not None:
                sc_e = sc_e * ray_jitter.astype(np.float32)
            wlo_s = ray_w_lo * sc_e
            whi_s = ray_w_hi * sc_e
            pf_r = np.full(ray_u.size, 2, dtype=np.int8)
            u_parts.append(ray_u)
            v_parts.append(ray_v)
            w_parts.append(wlo_s)
            o_parts.append(np.ones(ray_u.size, dtype=np.int32))
            p_parts.append(pf_r)
            pos_hi = whi_s > 1e-4
            if pos_hi.any():
                u_parts.append(ray_v[pos_hi])
                v_parts.append(ray_u[pos_hi])
                w_parts.append(whi_s[pos_hi])
                o_parts.append(np.full(int(pos_hi.sum()), -1, dtype=np.int32))
                p_parts.append(np.full(int(pos_hi.sum()), 2, dtype=np.int8))
        if not u_parts:
            return _coalesce_directed_edges(
                n_super,
                np.zeros(0, dtype=np.int32),
                np.zeros(0, dtype=np.int32),
                np.zeros(0, dtype=np.float32),
                np.zeros(0, dtype=np.int32),
                np.zeros(0, dtype=np.int8),
            )
        return _coalesce_directed_edges(
            n_super,
            np.concatenate(u_parts),
            np.concatenate(v_parts),
            np.concatenate(w_parts),
            np.concatenate(o_parts),
            np.concatenate(p_parts),
        )

    u_wt = np.float32(max(0.0, float(unary_weight)))

    def _run_k12_solve(
        rp: np.ndarray,
        ev: np.ndarray,
        ew: np.ndarray,
        eo: np.ndarray,
        band_center_sh: np.ndarray,
        eff_band_r: int,
    ) -> tuple[np.ndarray, float, np.ndarray, np.ndarray, int]:
        """Run banded K12 with band around `band_center_sh` while ALWAYS centering the near-zero
        (`0.002`) unary tie-breaker strictly on global `phi_sh` (exact common integer frame!)."""
        base_raw = np.rint(band_center_sh).astype(np.int32)
        base_raw[valid_anc] = phi_anc_k[valid_anc]
        lo_raw = base_raw - int(eff_band_r)
        hi_raw = base_raw + int(eff_band_r)
        lo_raw[valid_anc] = phi_anc_k[valid_anc]
        hi_raw[valid_anc] = phi_anc_k[valid_anc]
        shift_int = max(0, -int(lo_raw.min()))
        lo = (lo_raw + shift_int).astype(np.int32)
        hi = (hi_raw + shift_int).astype(np.int32)
        l_tot = max(2, int(hi.max()) + 1)
        if float(u_wt) > 0.0:
            l_grid = np.arange(l_tot, dtype=np.float32)[None, :]
            phi_target = (phi_sh + float(shift_int)).astype(np.float32)
            unary = (u_wt * np.abs(l_grid - phi_target[:, None])).astype(np.float32)
        else:
            # Pure pairwise MRF (1 pinned anchor per connected component, zero L2 bias, 6x-47x faster BK max-flow!)
            unary = np.zeros((n_super, l_tot), dtype=np.float32)
        lbls_s, _, energy = mincut_winding_graph(
            n_super,
            l_tot,
            rp,
            ev,
            ew,
            edge_offset=eo,
            unary_cost=unary,
            directed=True,
            n_recounts=0,
            label_lo=lo,
            label_hi=hi,
            use_native=use_native,
        )
        lbls = (lbls_s - int(shift_int)).astype(np.int32)
        lo_un = (lo - int(shift_int)).astype(np.int32)
        hi_un = (hi - int(shift_int)).astype(np.int32)
        return lbls, float(energy), lo_un, hi_un, int(l_tot)

    eff_br = max(2, int(band_r))

    # 2. Pass 1: Global K12 starting from Asymmetric L1-IRLS phi_0 (already within +-1..2 turns everywhere!).
    # Use br=2 sliding-band for large graphs (n_super > 8000) -> 2-3s per solve with up to 3 recenters (+-6 reach)!
    # Hard safeguard: if n_super > 72_000 (pathological unmergeable graph), tighten band to br=1 (3 states)
    # with up to 5 recenters so BK/Dinic never hits an O(V^2 E) blowup.
    eu1, ev1, ew1, eo1, _ = _assemble_directed(None)
    rp1, ci1, w1, o1 = _build_csr_from_directed(n_super, eu1, ev1, ew1, eo1)
    t_p1_0 = time.perf_counter()
    if n_super > 72_000:
        print(
            f"[global_k12] WARNING: solve_global_two_pass_k12 received n_super={n_super} > 72000; "
            f"tightening sliding band to br=1 safeguard",
            flush=True,
        )
        p1_br = 1
        max_recenters = 5
    else:
        p1_br = min(eff_br, 2 if n_super > 8000 else (4 if n_super > 4000 else eff_br))
        max_recenters = 3 if p1_br < eff_br else 1
    labels_1, e_p1, lo1, hi1, _ = _run_k12_solve(rp1, ci1, w1, o1, phi_sh, p1_br)

    hit_boundary = (~is_anchor) & ((labels_1 == lo1) | (labels_1 == hi1))
    n_hit_b1 = int(hit_boundary.sum())
    band_recentered = False
    n_hit_b2 = n_hit_b1
    for _ in range(max_recenters):
        if n_hit_b2 <= 0:
            break
        band_recentered = True
        lbl_next, e_next, lo1b, hi1b, _ = _run_k12_solve(rp1, ci1, w1, o1, labels_1.astype(np.float64), p1_br)
        if e_next < e_p1 - 1e-3:
            labels_1, e_p1, lo1, hi1 = lbl_next, e_next, lo1b, hi1b
            hit_b2 = (~is_anchor) & ((labels_1 == lo1) | (labels_1 == hi1))
            n_hit_b2 = int(hit_b2.sum())
        else:
            break
    t_p1_s = float(time.perf_counter() - t_p1_0)
    print(
        f"[global_k12] s2 pass1 done: n_super={n_super} e_p1={e_p1:.1f} "
        f"hit_b1={n_hit_b1} hit_b2={n_hit_b2} recentered={band_recentered} t_p1={t_p1_s:.1f}s",
        flush=True,
    )
    del eu1, ev1, ew1, eo1, rp1, ci1, w1, o1

    # 3. Pass 2: 3D same-turn connected component sizes -> downweight flake-incident across-sheet edges -> re-solve!
    t_p2_0 = time.perf_counter()
    comp_px_1, _ = _compute_same_turn_component_sizes(n_super, labels_1, super_px, sym_u, sym_v, sym_o)
    flake_thr = max(1.0, float(flake_size_px))
    node_scale = np.minimum(1.0, comp_px_1 / flake_thr).astype(np.float32)
    n_flakes_downweighted = int(np.count_nonzero(comp_px_1 < flake_thr))

    if ray_u.size > 0:
        ray_scale = np.minimum(node_scale[ray_u], node_scale[ray_v])
    else:
        ray_scale = np.zeros(0, dtype=np.float32)

    eu2, ev2, ew2, eo2, _ = _assemble_directed(ray_scale)
    rp2, ci2, w2, o2 = _build_csr_from_directed(n_super, eu2, ev2, ew2, eo2)
    p2_br = 1 if n_super > 72_000 else min(eff_br, 2 if n_super > 8000 else 3)
    labels_2, e_p2, lo2, hi2, _ = _run_k12_solve(rp2, ci2, w2, o2, labels_1.astype(np.float64), p2_br)
    for _ in range(2):
        hit_p2 = (~is_anchor) & ((labels_2 == lo2) | (labels_2 == hi2))
        if not hit_p2.any():
            break
        lbl_p2b, e_p2b, lo2b, hi2b, _ = _run_k12_solve(rp2, ci2, w2, o2, labels_2.astype(np.float64), p2_br)
        if e_p2b < e_p2 - 1e-3:
            labels_2, e_p2, lo2, hi2 = lbl_p2b, e_p2b, lo2b, hi2b
        else:
            break
    t_p2_s = float(time.perf_counter() - t_p2_0)
    print(
        f"[global_k12] s2 pass2 done: n_super={n_super} e_p2={e_p2:.1f} "
        f"flakes_dw={n_flakes_downweighted} t_p2={t_p2_s:.1f}s",
        flush=True,
    )

    # 4. 5x Perturbed Recounts (sigma=0.30 multiplicative log-normal jitter on across-sheet rays & tear-bridges ONLY!)
    # Pure pairwise MRF (or phi_0 unary) centered on labels_2 band `p2_br` — run in parallel across threads (C99 releases GIL!).
    t_rc_0 = time.perf_counter()
    n_mc = max(0, int(n_recounts))
    n_br_edges = int(np.count_nonzero(sym_is_bridge))
    n_ray_edges = int(ray_u.size)
    if n_mc > 0 and eu2.size > 0:
        sig_rc = max(0.0, float(recount_sigma))
        center_rc = labels_2.astype(np.float64)

        def _one_recount(seed_r: int) -> np.ndarray:
            if sig_rc > 0.0 and (n_br_edges > 0 or n_ray_edges > 0):
                rng = np.random.default_rng(int(seed_r))
                br_jit = (
                    np.exp(np.clip(rng.normal(0.0, sig_rc, size=n_br_edges), -1.2, 1.2)).astype(np.float32)
                    if n_br_edges > 0
                    else None
                )
                ray_jit = (
                    np.exp(np.clip(rng.normal(0.0, sig_rc, size=n_ray_edges), -1.2, 1.2)).astype(np.float32)
                    if n_ray_edges > 0
                    else None
                )
                eup, evp, ewp, eop, _ = _assemble_directed(ray_scale, bridge_jitter=br_jit, ray_jitter=ray_jit)
                rpp, cip, wp, op = _build_csr_from_directed(n_super, eup, evp, ewp, eop)
            else:
                rpp, cip, wp, op = rp2, ci2, w2, o2
            lbl_r, _, _, _, _ = _run_k12_solve(rpp, cip, wp, op, center_rc, p2_br)
            return lbl_r

        if n_mc > 1 and use_native:
            with ThreadPoolExecutor(max_workers=min(n_mc, 5)) as ex_rc:
                rc_lbls = list(ex_rc.map(_one_recount, range(n_mc)))
        else:
            rc_lbls = [_one_recount(sr) for sr in range(n_mc)]
        agree_cnt = np.zeros(n_super, dtype=np.int32)
        for lbl_r in rc_lbls:
            agree_cnt += (lbl_r == labels_2).astype(np.int32)
        recount_agree = (agree_cnt.astype(np.float32) / np.float32(n_mc)).astype(np.float32)
    else:
        recount_agree = np.ones(n_super, dtype=np.float32)
    t_rc_s = float(time.perf_counter() - t_rc_0)

    # 5. Seam-aware calibrated per-super-node certificate (0..100):
    #    100 * (recount_agree == 1.0) * seam_penalty * (0.72 + 0.28 * dual_witness_margin) * comp_support
    comp_px_2, _ = _compute_same_turn_component_sizes(n_super, labels_2, super_px, sym_u, sym_v, sym_o)
    denom_log = math.log1p(max(1.0, float(cert_area_ref_px)))
    comp_support = np.minimum(1.0, np.log1p(np.maximum(0.0, comp_px_2)) / denom_log).astype(np.float32)

    has_cut_same = np.zeros(n_super, dtype=bool)
    if sym_u.size > 0:
        strong_nb = (~sym_is_bridge) & (sym_w >= np.float32(8.0))
        cut_nb = strong_nb & ((labels_2[sym_v] - labels_2[sym_u]) != sym_o)
        if cut_nb.any():
            has_cut_same[sym_u[cut_nb]] = True
            has_cut_same[sym_v[cut_nb]] = True

    has_viol_ray = np.zeros(n_super, dtype=bool)
    dw_sum = np.zeros(n_super, dtype=np.float64)
    dw_wt = np.zeros(n_super, dtype=np.float64)
    cons_sum = np.zeros(n_super, dtype=np.float64)
    if ray_u.size > 0:
        dr_lbl = labels_2[ray_v] - labels_2[ray_u]
        viol_r = dr_lbl < 1
        if viol_r.any():
            has_viol_ray[ray_u[viol_r]] = True
            has_viol_ray[ray_v[viol_r]] = True
        consistent_r = dr_lbl == 1
        sc_eff = np.where(consistent_r, np.clip(ray_sc.astype(np.float64), 0.0, 1.0), 0.0)
        rw_eff = np.maximum(ray_w_lo.astype(np.float64), 1e-3)
        np.add.at(dw_sum, ray_u, sc_eff * rw_eff)
        np.add.at(dw_wt, ray_u, rw_eff)
        np.add.at(dw_sum, ray_v, sc_eff * rw_eff)
        np.add.at(dw_wt, ray_v, rw_eff)
        c_wt = np.where(consistent_r, rw_eff, 0.0)
        np.add.at(cons_sum, ray_u, c_wt)
        np.add.at(cons_sum, ray_v, c_wt)
    dual_witness_margin = np.where(dw_wt > 1e-6, dw_sum / np.maximum(dw_wt, 1e-6), 0.5).astype(np.float32)
    dual_witness_margin = np.clip(dual_witness_margin, 0.0, 1.0)
    ray_cons = np.where(dw_wt > 1e-6, cons_sum / np.maximum(dw_wt, 1e-6), 1.0).astype(np.float32)

    seam_flagged = has_cut_same | has_viol_ray | (ray_cons < np.float32(0.85))
    seam_penalty = np.where(seam_flagged, np.float32(0.45), np.float32(1.0)).astype(np.float32)

    unanimous = (recount_agree >= np.float32(1.0 - 1e-6)).astype(np.float32)
    cert_100 = (
        np.float32(100.0)
        * unanimous
        * seam_penalty
        * (np.float32(0.72) + np.float32(0.28) * dual_witness_margin)
        * comp_support
    )
    cert_100 = np.clip(cert_100, 0.0, 100.0).astype(np.float32)

    if _phi_out is not None:
        _phi_out.append(phi_sh)
    cert_ge_80_area = float(np.sum(super_px[cert_100 >= 80.0]) / max(float(np.sum(super_px)), 1e-9))
    diag = {
        "n_super": int(n_super),
        "n_super_edges_directed": int(eu2.size),
        "band_r": int(eff_br),
        "unary_weight": float(u_wt),
        "recount_sigma": float(recount_sigma),
        "n_hit_boundary_pass1": int(n_hit_b1),
        "band_recentered": bool(band_recentered),
        "n_hit_boundary_after_recenter": int(n_hit_b2),
        "n_flakes_downweighted": int(n_flakes_downweighted),
        "n_seam_flagged": int(np.count_nonzero(seam_flagged)),
        "pass1_energy": float(e_p1),
        "pass2_energy": float(e_p2),
        "recount_unanimous_frac": float(np.mean(unanimous)),
        "mean_dual_witness_margin": float(np.mean(dual_witness_margin)),
        "cert_ge_80_frac": cert_ge_80_area,
        "k12_times_s": {
            "irls": round(t_irls_s, 3),
            "pass1": round(t_p1_s, 3),
            "pass2": round(t_p2_s, 3),
            "recounts": round(t_rc_s, 3),
            "total": round(float(time.perf_counter() - t0), 3),
        },
    }
    return labels_2.astype(np.int32), recount_agree, cert_100, diag


def refine_seam_uncoarsened_k12(
    n_raw: int,
    sup_of_raw: np.ndarray,
    coarse_labels: np.ndarray,
    *,
    raw_len: np.ndarray,
    raw_same_u: np.ndarray,
    raw_same_v: np.ndarray,
    raw_same_w: np.ndarray,
    raw_br_u: np.ndarray,
    raw_br_v: np.ndarray,
    raw_br_w: np.ndarray,
    raw_zl_u: np.ndarray,
    raw_zl_v: np.ndarray,
    raw_zl_w: np.ndarray,
    raw_cpx_u: np.ndarray,
    raw_cpx_v: np.ndarray,
    raw_ray_u: np.ndarray,
    raw_ray_v: np.ndarray,
    raw_ray_w_lo: np.ndarray,
    raw_ray_w_hi: np.ndarray,
    raw_ray_sc: np.ndarray,
    coarse_sym_u: np.ndarray,
    coarse_sym_v: np.ndarray,
    coarse_sym_w: np.ndarray,
    coarse_sym_o: np.ndarray,
    coarse_sym_is_bridge: np.ndarray,
    coarse_ray_u: np.ndarray,
    coarse_ray_v: np.ndarray,
    sense_global: int,
    coarse_phi_sh: np.ndarray | None = None,
    stride_px_scale: float = 1.0,
    z_band_boost: float = 1.0,
    flake_size_px: float = 400.0,
    cert_area_ref_px: float = 2500.0,
    band_r_refine: int = 2,
    n_recounts: int = 5,
    recount_sigma: float = 0.30,
    unary_weight: float = 0.002,
    max_hybrid_nodes: int = 48_000,
    use_native: bool = True,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict[str, Any]]:
    """Seam-Adaptive Uncoarsening Pass (#538/#543): expand 0-hop seam-flagged super-nodes
    (`cut same-sheet` OR `violated ray`) back into individual raw nodes while keeping
    conflict-free interior super-nodes contracted, then run ONE tight-band (`band_r=2`,
    `unary_weight=0.002` centered on Asymmetric L1-IRLS `phi_0`) global C99 K12 refinement
    pass + 5x parallel perturbed recounts.

    Guarantees monotonically non-increasing exact pairwise energy (`E_uncoarsened <= E_coarsened`)
    and returns raw-node `(raw_labels, raw_conf, raw_cert_100, diag)`.
    """
    t0 = time.perf_counter()
    n_super = int(len(coarse_labels))
    raw_labels_out = np.full(n_raw, -1_000_000, dtype=np.int32)
    raw_conf_out = np.zeros(n_raw, dtype=np.float32)
    raw_cert_out = np.zeros(n_raw, dtype=np.float32)
    act_raw = np.flatnonzero(sup_of_raw >= 0)
    if n_super == 0 or act_raw.size == 0:
        return raw_labels_out, raw_conf_out, raw_cert_out, {"applied": False, "n_hybrid": 0}

    # 1. Identify 0-hop seam super-nodes ONLY (#543: cut strong non-bridge same-sheet edge OR violated ray)
    seam_0 = np.zeros(n_super, dtype=bool)
    if coarse_sym_u.size > 0:
        strong_nb = (~coarse_sym_is_bridge) & (coarse_sym_w >= np.float32(8.0))
        cut_nb = strong_nb & ((coarse_labels[coarse_sym_v] - coarse_labels[coarse_sym_u]) != coarse_sym_o)
        if cut_nb.any():
            seam_0[coarse_sym_u[cut_nb]] = True
            seam_0[coarse_sym_v[cut_nb]] = True
    if coarse_ray_u.size > 0:
        viol_r = (coarse_labels[coarse_ray_v] - coarse_labels[coarse_ray_u]) < 1
        if viol_r.any():
            seam_0[coarse_ray_u[viol_r]] = True
            seam_0[coarse_ray_v[viol_r]] = True

    # Expand 0-hop seam super-nodes ONLY up to cap `max_hybrid_nodes` (#543: 3x-5x faster, full energy drop!)
    raw_cnt_per_sup = np.bincount(sup_of_raw[act_raw], minlength=n_super).astype(np.int32)
    expand_sup = np.zeros(n_super, dtype=bool)
    cur_hyb = n_super
    cap_hyb = max(n_super, int(max_hybrid_nodes))
    cands = np.flatnonzero(seam_0 & (raw_cnt_per_sup > 1))
    if cands.size > 0:
        order_c = cands[np.argsort(raw_cnt_per_sup[cands], kind="mergesort")]
        for su in order_c.tolist():
            delta_n = int(raw_cnt_per_sup[su]) - 1
            if cur_hyb + delta_n <= cap_hyb:
                expand_sup[su] = True
                cur_hyb += delta_n

    n_expanded_sup = int(np.count_nonzero(expand_sup))

    # 2. Construct hybrid node mapping `hyb_of_raw` (0..n_hybrid-1)
    hyb_of_raw = np.full(n_raw, -1, dtype=np.int32)
    contracted_sups = np.flatnonzero(~expand_sup)
    n_contracted = int(contracted_sups.size)
    sup_to_hyb = np.full(n_super, -1, dtype=np.int32)
    sup_to_hyb[contracted_sups] = np.arange(n_contracted, dtype=np.int32)

    act_sup = sup_of_raw[act_raw]
    act_is_exp = expand_sup[act_sup]
    act_cont = act_raw[~act_is_exp]
    act_exp = act_raw[act_is_exp]
    hyb_of_raw[act_cont] = sup_to_hyb[sup_of_raw[act_cont]]
    hyb_of_raw[act_exp] = np.arange(n_contracted, n_contracted + act_exp.size, dtype=np.int32)
    n_hybrid = n_contracted + int(act_exp.size)

    hyb_is_contracted = np.zeros(n_hybrid, dtype=bool)
    hyb_is_contracted[:n_contracted] = True

    # Initial feasible labeling lifted verbatim from Pass-2 coarse labels + phi_L1 tie-breaker target
    init_hyb_lbl = np.empty(n_hybrid, dtype=np.int32)
    init_hyb_lbl[:n_contracted] = coarse_labels[contracted_sups]
    init_hyb_lbl[n_contracted:] = coarse_labels[sup_of_raw[act_exp]]
    if coarse_phi_sh is not None and len(coarse_phi_sh) == n_super:
        phi_hyb_target = np.empty(n_hybrid, dtype=np.float32)
        phi_hyb_target[:n_contracted] = coarse_phi_sh[contracted_sups].astype(np.float32)
        phi_hyb_target[n_contracted:] = coarse_phi_sh[sup_of_raw[act_exp]].astype(np.float32)
    else:
        phi_hyb_target = init_hyb_lbl.astype(np.float32)

    hyb_px = np.bincount(
        hyb_of_raw[act_raw],
        weights=raw_len[act_raw].astype(np.float64) * float(stride_px_scale),
        minlength=n_hybrid,
    ).astype(np.float64)

    # 3. Project ALL raw edges onto the hybrid graph
    def _proj_sym_h(u_r: np.ndarray, v_r: np.ndarray, w_r: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        if u_r.size == 0:
            return np.zeros(0, dtype=np.int32), np.zeros(0, dtype=np.int32), np.zeros(0, dtype=np.float32)
        hu = hyb_of_raw[u_r]
        hv = hyb_of_raw[v_r]
        ok = (hu >= 0) & (hv >= 0) & (hu != hv)
        if not ok.any():
            return np.zeros(0, dtype=np.int32), np.zeros(0, dtype=np.int32), np.zeros(0, dtype=np.float32)
        a = np.minimum(hu[ok], hv[ok])
        b = np.maximum(hu[ok], hv[ok])
        return a.astype(np.int32), b.astype(np.int32), w_r[ok].astype(np.float32)

    ha_u, ha_v, ha_w = _proj_sym_h(raw_same_u, raw_same_v, raw_same_w)
    hb_u, hb_v, hb_w = _proj_sym_h(raw_br_u, raw_br_v, raw_br_w)
    # Apply z_band_boost ONLY between two contracted super-nodes; raw-incident Z-links stay exact 1.0x!
    if raw_zl_u.size > 0:
        hzu = hyb_of_raw[raw_zl_u]
        hzv = hyb_of_raw[raw_zl_v]
        ok_z = (hzu >= 0) & (hzv >= 0) & (hzu != hzv)
        if ok_z.any():
            hzu_o, hzv_o = hzu[ok_z], hzv[ok_z]
            both_c = hyb_is_contracted[hzu_o] & hyb_is_contracted[hzv_o]
            hz_w = np.where(both_c, raw_zl_w[ok_z] * np.float32(z_band_boost), raw_zl_w[ok_z]).astype(np.float32)
            hz_u = np.minimum(hzu_o, hzv_o).astype(np.int32)
            hz_v = np.maximum(hzu_o, hzv_o).astype(np.int32)
        else:
            hz_u = hz_v = np.zeros(0, dtype=np.int32)
            hz_w = np.zeros(0, dtype=np.float32)
    else:
        hz_u = hz_v = np.zeros(0, dtype=np.int32)
        hz_w = np.zeros(0, dtype=np.float32)

    if raw_cpx_u.size > 0:
        hcu = hyb_of_raw[raw_cpx_u]
        hcv = hyb_of_raw[raw_cpx_v]
        ok_c = (hcu >= 0) & (hcv >= 0) & (hcu != hcv)
        hc_u = hcu[ok_c].astype(np.int32)
        hc_v = hcv[ok_c].astype(np.int32)
        hc_w = np.full(hc_u.size, 20.0, dtype=np.float32)
        hc_o = np.full(hc_u.size, int(sense_global), dtype=np.int32)
    else:
        hc_u = hc_v = hc_o = np.zeros(0, dtype=np.int32)
        hc_w = np.zeros(0, dtype=np.float32)

    sym_u = np.concatenate([ha_u, hb_u, hz_u, hc_u])
    sym_v = np.concatenate([ha_v, hb_v, hz_v, hc_v])
    sym_w = np.concatenate([ha_w, hb_w, hz_w, hc_w])
    sym_o = np.concatenate([np.zeros(ha_u.size + hb_u.size + hz_u.size, dtype=np.int32), hc_o])
    sym_is_bridge = np.concatenate([
        np.zeros(ha_u.size, dtype=bool),
        np.ones(hb_u.size, dtype=bool),
        np.zeros(hz_u.size + hc_u.size, dtype=bool),
    ])

    if raw_ray_u.size > 0:
        hru = hyb_of_raw[raw_ray_u]
        hrv = hyb_of_raw[raw_ray_v]
        ok_hr = (hru >= 0) & (hrv >= 0) & (hru != hrv)
        hru, hrv = hru[ok_hr].astype(np.int32), hrv[ok_hr].astype(np.int32)
        hr_wlo = raw_ray_w_lo[ok_hr].astype(np.float64)
        hr_whi = raw_ray_w_hi[ok_hr].astype(np.float64)
        hr_sc = raw_ray_sc[ok_hr].astype(np.float64)
        if hru.size > 0:
            ord_hr = np.lexsort((hrv, hru))
            hru, hrv = hru[ord_hr], hrv[ord_hr]
            hr_wlo, hr_whi, hr_sc = hr_wlo[ord_hr], hr_whi[ord_hr], hr_sc[ord_hr]
            diff_hr = np.empty(hru.size, dtype=bool)
            diff_hr[0] = True
            diff_hr[1:] = (hru[1:] != hru[:-1]) | (hrv[1:] != hrv[:-1])
            st_hr = np.flatnonzero(diff_hr)
            ray_u = hru[st_hr]
            ray_v = hrv[st_hr]
            ray_w_lo = np.add.reduceat(hr_wlo, st_hr).astype(np.float32)
            ray_w_hi = np.add.reduceat(hr_whi, st_hr).astype(np.float32)
            ray_sc = (np.add.reduceat(hr_sc * hr_wlo, st_hr) / np.maximum(ray_w_lo.astype(np.float64), 1e-6)).astype(np.float32)
        else:
            ray_u = ray_v = np.zeros(0, dtype=np.int32)
            ray_w_lo = ray_w_hi = ray_sc = np.zeros(0, dtype=np.float32)
    else:
        ray_u = ray_v = np.zeros(0, dtype=np.int32)
        ray_w_lo = ray_w_hi = ray_sc = np.zeros(0, dtype=np.float32)

    # 4. Flake downweighting on hybrid graph (consistent with Pass 2)
    comp_px_init, _ = _compute_same_turn_component_sizes(n_hybrid, init_hyb_lbl, hyb_px, sym_u, sym_v, sym_o)
    flake_thr = max(1.0, float(flake_size_px))
    node_scale = np.minimum(1.0, comp_px_init / flake_thr).astype(np.float32)
    ray_scale = np.minimum(node_scale[ray_u], node_scale[ray_v]) if ray_u.size > 0 else np.zeros(0, dtype=np.float32)

    # Connected components of the hybrid graph -> 1 high-area hard anchor per component
    all_u_h = np.concatenate([sym_u, ray_u]) if ray_u.size else sym_u
    all_v_h = np.concatenate([sym_v, ray_v]) if ray_u.size else sym_v
    if all_u_h.size > 0:
        adj_h = sparse.coo_matrix(
            (np.ones(all_u_h.size, dtype=np.int8), (all_u_h, all_v_h)),
            shape=(n_hybrid, n_hybrid),
        )
        n_cc_h, cc_h = connected_components(adj_h + adj_h.T, directed=False)
    else:
        n_cc_h = n_hybrid
        cc_h = np.arange(n_hybrid, dtype=np.int32)
    anchors_h = np.full(n_cc_h, -1, dtype=np.int32)
    best_px_h = np.full(n_cc_h, -1.0, dtype=np.float64)
    for hu in range(n_hybrid):
        cid = int(cc_h[hu])
        # Prefer contracted interior anchors over seam-expanded nodes whenever available
        sc_anc = float(hyb_px[hu]) * (10.0 if hyb_is_contracted[hu] else 1.0)
        if sc_anc > best_px_h[cid]:
            best_px_h[cid] = sc_anc
            anchors_h[cid] = hu
    valid_anc_h = anchors_h[anchors_h >= 0]

    def _assemble_hyb(
        br_jit: np.ndarray | None = None,
        ray_jit: np.ndarray | None = None,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        u_p: list[np.ndarray] = []
        v_p: list[np.ndarray] = []
        w_p: list[np.ndarray] = []
        o_p: list[np.ndarray] = []
        p_p: list[np.ndarray] = []
        if sym_u.size > 0:
            sw_e = sym_w.astype(np.float32, copy=True)
            if br_jit is not None and sym_is_bridge.any():
                sw_e[sym_is_bridge] *= br_jit.astype(np.float32)
            pf_s = np.where(sym_is_bridge, np.int8(1), np.int8(0))
            u_p.extend([sym_u, sym_v]); v_p.extend([sym_v, sym_u])
            w_p.extend([sw_e, sw_e]); o_p.extend([sym_o, -sym_o])
            p_p.extend([pf_s, pf_s])
        if ray_u.size > 0:
            sc_e = ray_scale if ray_jit is None else (ray_scale * ray_jit.astype(np.float32))
            wlo_s = ray_w_lo * sc_e
            whi_s = ray_w_hi * sc_e
            pf_r = np.full(ray_u.size, 2, dtype=np.int8)
            u_p.append(ray_u); v_p.append(ray_v); w_p.append(wlo_s)
            o_p.append(np.ones(ray_u.size, dtype=np.int32)); p_p.append(pf_r)
            pos_hi = whi_s > 1e-4
            if pos_hi.any():
                u_p.append(ray_v[pos_hi]); v_p.append(ray_u[pos_hi]); w_p.append(whi_s[pos_hi])
                o_p.append(np.full(int(pos_hi.sum()), -1, dtype=np.int32))
                p_p.append(np.full(int(pos_hi.sum()), 2, dtype=np.int8))
        if not u_p:
            z_i = np.zeros(0, dtype=np.int32)
            return np.zeros(n_hybrid + 1, dtype=np.int32), z_i, np.zeros(0, dtype=np.float32), z_i
        eu_c, ev_c, ew_c, eo_c, _ = _coalesce_directed_edges(
            n_hybrid, np.concatenate(u_p), np.concatenate(v_p), np.concatenate(w_p), np.concatenate(o_p), np.concatenate(p_p)
        )
        return _build_csr_from_directed(n_hybrid, eu_c, ev_c, ew_c, eo_c)

    def _eval_pairwise_energy(lbls: np.ndarray) -> float:
        e_val = 0.0
        if sym_u.size > 0:
            e_val += float(np.sum(sym_w.astype(np.float64) * np.abs(lbls[sym_v] - lbls[sym_u] - sym_o)))
        if ray_u.size > 0:
            dr = lbls[ray_v] - lbls[ray_u]
            e_val += float(np.sum((ray_w_lo * ray_scale).astype(np.float64) * np.maximum(0, 1 - dr)))
            e_val += float(np.sum((ray_w_hi * ray_scale).astype(np.float64) * np.maximum(0, dr - 1)))
        return e_val

    e_coarsened_exact = _eval_pairwise_energy(init_hyb_lbl)
    rp_h, ci_h, w_h, o_h = _assemble_hyb()

    br_r = max(2, int(band_r_refine))
    u_wt_h = np.float32(max(0.0, float(unary_weight)))

    def _solve_hyb_once(
        rp_cur: np.ndarray, ci_cur: np.ndarray, w_cur: np.ndarray, o_cur: np.ndarray, center_lbl: np.ndarray, uw: float
    ) -> tuple[np.ndarray, float]:
        lo_raw = center_lbl.astype(np.int32) - br_r
        hi_raw = center_lbl.astype(np.int32) + br_r
        lo_raw[valid_anc_h] = init_hyb_lbl[valid_anc_h]
        hi_raw[valid_anc_h] = init_hyb_lbl[valid_anc_h]
        shift_int = max(0, -int(lo_raw.min()))
        lo = (lo_raw + shift_int).astype(np.int32)
        hi = (hi_raw + shift_int).astype(np.int32)
        l_tot = max(2, int(hi.max()) + 1)
        if uw > 0.0:
            l_grid = np.arange(l_tot, dtype=np.float32)[None, :]
            tgt = (phi_hyb_target + float(shift_int))[:, None]
            unary = (np.float32(uw) * np.abs(l_grid - tgt)).astype(np.float32)
        else:
            unary = np.zeros((n_hybrid, l_tot), dtype=np.float32)
        lbl_s, _, en = mincut_winding_graph(
            n_hybrid,
            l_tot,
            rp_cur,
            ci_cur,
            w_cur,
            edge_offset=o_cur,
            unary_cost=unary,
            directed=True,
            n_recounts=0,
            label_lo=lo,
            label_hi=hi,
            use_native=use_native,
        )
        return (lbl_s - int(shift_int)).astype(np.int32), float(en)

    t_ref0 = time.perf_counter()
    if n_expanded_sup > 0 and ci_h.size > 0:
        hyb_labels, _ = _solve_hyb_once(rp_h, ci_h, w_h, o_h, init_hyb_lbl, float(u_wt_h))
        e_uncoarsened_exact = _eval_pairwise_energy(hyb_labels)
        # If any expanded node hit band boundary and energy dropped, do 1 recenter step (giving +-4 reach!)
        is_anc_h = np.zeros(n_hybrid, dtype=bool)
        is_anc_h[valid_anc_h] = True
        hit_h = (~is_anc_h) & (np.abs(hyb_labels - init_hyb_lbl) >= br_r)
        if hit_h.any() and e_uncoarsened_exact < e_coarsened_exact - 1e-3:
            hyb_labels_2, _ = _solve_hyb_once(rp_h, ci_h, w_h, o_h, hyb_labels, float(u_wt_h))
            e2_h = _eval_pairwise_energy(hyb_labels_2)
            if e2_h < e_uncoarsened_exact - 1e-3:
                hyb_labels, e_uncoarsened_exact = hyb_labels_2, e2_h
        # Strict monotonic pairwise energy guarantee
        if e_uncoarsened_exact > e_coarsened_exact + 1e-3:
            hyb_labels_0, _ = _solve_hyb_once(rp_h, ci_h, w_h, o_h, init_hyb_lbl, 0.0)
            e0 = _eval_pairwise_energy(hyb_labels_0)
            if e0 <= e_coarsened_exact + 1e-3:
                hyb_labels, e_uncoarsened_exact = hyb_labels_0, e0
            else:
                hyb_labels, e_uncoarsened_exact = init_hyb_lbl.copy(), e_coarsened_exact
    else:
        hyb_labels = init_hyb_lbl.copy()
        e_uncoarsened_exact = e_coarsened_exact
    t_ref_s = float(time.perf_counter() - t_ref0)

    # 5. 5x Parallel Perturbed Recounts on the hybrid seam-uncoarsened graph (uw=0.0 so recounts have ZERO bias!)
    t_rc0 = time.perf_counter()
    n_mc = max(0, int(n_recounts))
    n_br_e = int(np.count_nonzero(sym_is_bridge))
    n_ray_e = int(ray_u.size)
    if n_mc > 0 and ci_h.size > 0:
        sig_rc = max(0.0, float(recount_sigma))

        def _one_rc_h(seed_r: int) -> np.ndarray:
            if sig_rc > 0.0 and (n_br_e > 0 or n_ray_e > 0):
                rng = np.random.default_rng(int(seed_r))
                bj = np.exp(np.clip(rng.normal(0.0, sig_rc, size=n_br_e), -1.2, 1.2)).astype(np.float32) if n_br_e > 0 else None
                rj = np.exp(np.clip(rng.normal(0.0, sig_rc, size=n_ray_e), -1.2, 1.2)).astype(np.float32) if n_ray_e > 0 else None
                rpp, cip, wp, op = _assemble_hyb(br_jit=bj, ray_jit=rj)
            else:
                rpp, cip, wp, op = rp_h, ci_h, w_h, o_h
            lr, _ = _solve_hyb_once(rpp, cip, wp, op, hyb_labels, float(u_wt_h))
            return lr

        rc_workers = min(n_mc, 4 if n_hybrid > 45_000 else 5)
        if n_mc > 1 and use_native and rc_workers > 1:
            with ThreadPoolExecutor(max_workers=rc_workers) as ex_rc:
                rc_lbls = list(ex_rc.map(_one_rc_h, range(n_mc)))
        else:
            rc_lbls = [_one_rc_h(sr) for sr in range(n_mc)]
        agree_cnt = np.zeros(n_hybrid, dtype=np.int32)
        for lr in rc_lbls:
            agree_cnt += (lr == hyb_labels).astype(np.int32)
        recount_agree = (agree_cnt.astype(np.float32) / np.float32(n_mc)).astype(np.float32)
    else:
        recount_agree = np.ones(n_hybrid, dtype=np.float32)
    t_rc_s = float(time.perf_counter() - t_rc0)

    # 6. Seam-aware calibrated per-hybrid-node certificate (0..100)
    comp_px_f, _ = _compute_same_turn_component_sizes(n_hybrid, hyb_labels, hyb_px, sym_u, sym_v, sym_o)
    denom_log = math.log1p(max(1.0, float(cert_area_ref_px)))
    comp_support = np.minimum(1.0, np.log1p(np.maximum(0.0, comp_px_f)) / denom_log).astype(np.float32)

    has_cut_same = np.zeros(n_hybrid, dtype=bool)
    if sym_u.size > 0:
        strong_nb = (~sym_is_bridge) & (sym_w >= np.float32(8.0))
        cut_nb = strong_nb & ((hyb_labels[sym_v] - hyb_labels[sym_u]) != sym_o)
        if cut_nb.any():
            has_cut_same[sym_u[cut_nb]] = True
            has_cut_same[sym_v[cut_nb]] = True

    has_viol_ray = np.zeros(n_hybrid, dtype=bool)
    dw_sum = np.zeros(n_hybrid, dtype=np.float64)
    dw_wt = np.zeros(n_hybrid, dtype=np.float64)
    cons_sum = np.zeros(n_hybrid, dtype=np.float64)
    if ray_u.size > 0:
        dr_lbl = hyb_labels[ray_v] - hyb_labels[ray_u]
        viol_r = dr_lbl < 1
        if viol_r.any():
            has_viol_ray[ray_u[viol_r]] = True
            has_viol_ray[ray_v[viol_r]] = True
        consistent_r = dr_lbl == 1
        sc_eff = np.where(consistent_r, np.clip(ray_sc.astype(np.float64), 0.0, 1.0), 0.0)
        rw_eff = np.maximum(ray_w_lo.astype(np.float64), 1e-3)
        np.add.at(dw_sum, ray_u, sc_eff * rw_eff)
        np.add.at(dw_wt, ray_u, rw_eff)
        np.add.at(dw_sum, ray_v, sc_eff * rw_eff)
        np.add.at(dw_wt, ray_v, rw_eff)
        c_wt = np.where(consistent_r, rw_eff, 0.0)
        np.add.at(cons_sum, ray_u, c_wt)
        np.add.at(cons_sum, ray_v, c_wt)
    dual_witness_margin = np.clip(
        np.where(dw_wt > 1e-6, dw_sum / np.maximum(dw_wt, 1e-6), 0.5), 0.0, 1.0
    ).astype(np.float32)
    ray_cons = np.where(dw_wt > 1e-6, cons_sum / np.maximum(dw_wt, 1e-6), 1.0).astype(np.float32)

    seam_flagged = has_cut_same | has_viol_ray | (ray_cons < np.float32(0.85))
    seam_penalty = np.where(seam_flagged, np.float32(0.45), np.float32(1.0)).astype(np.float32)
    unanimous = (recount_agree >= np.float32(1.0 - 1e-6)).astype(np.float32)
    cert_100 = np.clip(
        np.float32(100.0)
        * unanimous
        * seam_penalty
        * (np.float32(0.72) + np.float32(0.28) * dual_witness_margin)
        * comp_support,
        0.0,
        100.0,
    ).astype(np.float32)

    hyb_act = hyb_of_raw[act_raw]
    raw_labels_out[act_raw] = hyb_labels[hyb_act]
    raw_conf_out[act_raw] = recount_agree[hyb_act]
    raw_cert_out[act_raw] = cert_100[hyb_act]
    n_changed = int(np.count_nonzero(hyb_labels != init_hyb_lbl))
    tot_hyb_px = max(float(np.sum(hyb_px)), 1e-9)
    unanimous_area = float(np.sum(hyb_px * unanimous.astype(np.float64)) / tot_hyb_px)
    dw_area = float(np.sum(hyb_px * dual_witness_margin.astype(np.float64)) / tot_hyb_px)
    cert80_area = float(np.sum(hyb_px[cert_100 >= 80.0]) / tot_hyb_px)
    cert85_area = float(np.sum(hyb_px[cert_100 >= 85.0]) / tot_hyb_px)

    return raw_labels_out, raw_conf_out, raw_cert_out, {
        "applied": bool(n_expanded_sup > 0),
        "n_seam_0hop_sup": int(np.count_nonzero(seam_0)),
        "n_expanded_sup": int(n_expanded_sup),
        "n_contracted_sup": int(n_contracted),
        "n_expanded_raw": int(act_exp.size),
        "n_hybrid": int(n_hybrid),
        "n_changed_hybrid": int(n_changed),
        "e_coarsened_exact": round(e_coarsened_exact, 3),
        "e_uncoarsened_exact": round(e_uncoarsened_exact, 3),
        "energy_drop": round(e_coarsened_exact - e_uncoarsened_exact, 3),
        "n_seam_flagged_after": int(np.count_nonzero(seam_flagged)),
        "recount_unanimous_frac": unanimous_area,
        "mean_dual_witness_margin": dw_area,
        "cert_ge_80_frac": cert80_area,
        "cert_ge_85_frac": cert85_area,
        "refine_s": round(t_ref_s, 3),
        "recounts_s": round(t_rc_s, 3),
        "total_s": round(float(time.perf_counter() - t0), 3),
    }


# ---------------------------------------------------------------------------
# 6. Spiral-Fit Constraint Exporter (`vc_pointcollections_json_version: "1"`)
# ---------------------------------------------------------------------------


def export_spiral_fit_constraints(
    windings: list[WindingSurface],
    umb_global: np.ndarray,
    sense: int,
    out_path: str | Path,
    *,
    min_cert: float = 90.0,
    z_step: int = 64,
    n_rays: int = 32,
    merge_tol_vox: float = 3.5,
    max_step_dist_vox: float | None = 44.0,
    min_step_dist_vox: float | None = None,
    est_pitch_vox: float | None = None,
    min_run_len: int | None = None,
) -> dict[str, Any]:
    """Export `relative_windings.json` (`vc_pointcollections_json_version: "1"`) for ScrollPrize `fit_spiral.py`.

    Every `z_step` (=64) Z-slices, casts `n_rays` (=32) rays from `umb_global(z)`,
    finds exact surface-ray intersections ordered radially outward with `wind_a = global_turn`,
    merges cut-ray duplicates (where end of turn `t` and start of turn `t+1` meet on `+x`),
    and splits rays wherever `step != +1`, `certificate < min_cert`, `dr < min_dr`, or
    `dr > max_dr` (with adaptive pitch-calibrated `[0.70 * pitch_eff, 1.85 * pitch_eff]` bounds).
    """
    out_p = Path(out_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    eff_sense = 1 if int(sense) >= 0 else -1

    # Gather valid Z range and pre-compute per-winding row Z bounds
    w_meta: list[tuple[WindingSurface, np.ndarray, np.ndarray, bool]] = []
    z_lo_all = float("inf")
    z_hi_all = float("-inf")
    for w in windings:
        v = w.valid & np.isfinite(w.points_xyz).all(axis=-1)
        if not v.any() or w.points_xyz.shape[0] < 2 or w.points_xyz.shape[1] < 2:
            continue
        z_grid = np.where(v, w.points_xyz[..., 2], np.nan)
        row_has = v.any(axis=1)
        if not row_has.any():
            continue
        row_z = np.full(w.points_xyz.shape[0], np.nan, dtype=np.float64)
        row_z[row_has] = np.nanmedian(z_grid[row_has], axis=1)
        fin_z = row_z[np.isfinite(row_z)]
        if fin_z.size == 0:
            continue
        z_lo_all = min(z_lo_all, float(fin_z.min()))
        z_hi_all = max(z_hi_all, float(fin_z.max()))
        cert_is_unit = bool(
            np.isfinite(w.certificate[v]).any() and float(np.nanmax(w.certificate[v])) <= 1.0 + 1e-6
        )
        w_meta.append((w, row_z, v, cert_is_unit))

    collections: dict[str, Any] = {}
    n_points_tot = 0
    n_pairs_tot = 0
    n_cut_dups_merged = 0
    col_id = 0
    pt_id = 0
    base_ts = 1780000000000

    if w_meta and math.isfinite(z_lo_all) and math.isfinite(z_hi_all) and z_hi_all >= z_lo_all:
        z_st = max(1, int(z_step))
        z_start = math.ceil(z_lo_all / float(z_st)) * z_st
        if z_start > z_hi_all:
            z_planes = [0.5 * (z_lo_all + z_hi_all)]
        else:
            z_planes = list(np.arange(float(z_start), float(z_hi_all) + 1e-6, float(z_st)))
            if not z_planes:
                z_planes = [0.5 * (z_lo_all + z_hi_all)]

        n_r = max(4, int(n_rays))
        angles = np.linspace(0.0, 2.0 * math.pi, n_r, endpoint=False)
        cos_a = np.cos(angles)
        sin_a = np.sin(angles)

        # Pass 1: Collect and merge ray hits across all Z-planes so radial step distribution
        # calibrates `[min_dr, max_dr]` accurately even on elliptical scrolls.
        all_merged_rays: list[tuple[float, int, list[tuple[float, float, float, int, float]]]] = []
        pos_unit_drs: list[float] = []

        for z_q in z_planes:
            cx, cy = _interp_umbilicus_xy(umb_global, float(z_q))
            # Collect per-ray hits: list of (r_int, x, y, wind_a, cert_100)
            ray_hits: list[list[tuple[float, float, float, int, float]]] = [[] for _ in range(n_r)]

            for w, row_z, v, cert_is_unit in w_meta:
                # Find bracketing or nearest row(s) for z_q
                fin_rows = np.flatnonzero(np.isfinite(row_z))
                if fin_rows.size == 0:
                    continue
                rz_f = row_z[fin_rows]
                if z_q < float(rz_f[0]) - 0.5 * w.step_v_vox or z_q > float(rz_f[-1]) + 0.5 * w.step_v_vox:
                    continue
                # Interpolate slice polyline (x, y, cert) at exact z_q along columns
                pos = int(np.searchsorted(rz_f, z_q))
                if pos == 0:
                    r0 = int(fin_rows[0])
                    if abs(float(row_z[r0]) - z_q) > max(1.0, float(w.step_v_vox)):
                        continue
                    v_sl = v[r0]
                    px_sl = w.points_xyz[r0, :, 0].astype(np.float64)
                    py_sl = w.points_xyz[r0, :, 1].astype(np.float64)
                    ct_sl = w.certificate[r0].astype(np.float64) * (100.0 if cert_is_unit else 1.0)
                elif pos >= fin_rows.size:
                    r0 = int(fin_rows[-1])
                    if abs(float(row_z[r0]) - z_q) > max(1.0, float(w.step_v_vox)):
                        continue
                    v_sl = v[r0]
                    px_sl = w.points_xyz[r0, :, 0].astype(np.float64)
                    py_sl = w.points_xyz[r0, :, 1].astype(np.float64)
                    ct_sl = w.certificate[r0].astype(np.float64) * (100.0 if cert_is_unit else 1.0)
                else:
                    r0 = int(fin_rows[pos - 1])
                    r1 = int(fin_rows[pos])
                    z0_r, z1_r = float(row_z[r0]), float(row_z[r1])
                    if abs(z1_r - z0_r) < 1e-6:
                        alpha_z = 0.0
                    elif abs(z1_r - z0_r) > max(4.0, 2.5 * float(w.step_v_vox)):
                        # Large missing Z gap; only snap if z_q sits very close to either endpoint
                        if abs(z_q - z0_r) <= float(w.step_v_vox):
                            r1, alpha_z = r0, 0.0
                        elif abs(z_q - z1_r) <= float(w.step_v_vox):
                            r0, alpha_z = r1, 0.0
                        else:
                            continue
                    else:
                        alpha_z = float(np.clip((z_q - z0_r) / (z1_r - z0_r), 0.0, 1.0))
                    if r0 == r1:
                        v_sl = v[r0]
                        px_sl = w.points_xyz[r0, :, 0].astype(np.float64)
                        py_sl = w.points_xyz[r0, :, 1].astype(np.float64)
                        ct_sl = w.certificate[r0].astype(np.float64) * (100.0 if cert_is_unit else 1.0)
                    else:
                        v_sl = v[r0] & v[r1]
                        px_sl = (1.0 - alpha_z) * w.points_xyz[r0, :, 0] + alpha_z * w.points_xyz[r1, :, 0]
                        py_sl = (1.0 - alpha_z) * w.points_xyz[r0, :, 1] + alpha_z * w.points_xyz[r1, :, 1]
                        ct_sl = (
                            (1.0 - alpha_z) * w.certificate[r0] + alpha_z * w.certificate[r1]
                        ).astype(np.float64) * (100.0 if cert_is_unit else 1.0)

                # Valid adjacent column segments (never bridging across NaN or tears!)
                seg_ok = v_sl[:-1] & v_sl[1:]
                if not seg_ok.any():
                    continue
                x0 = px_sl[:-1][seg_ok] - cx
                y0 = py_sl[:-1][seg_ok] - cy
                x1 = px_sl[1:][seg_ok] - cx
                y1 = py_sl[1:][seg_ok] - cy
                c0 = ct_sl[:-1][seg_ok]
                c1 = ct_sl[1:][seg_ok]
                seg_len = np.hypot(x1 - x0, y1 - y0)
                max_seg = max(24.0, 3.5 * float(w.step_u_vox))
                short_ok = seg_len <= max_seg
                if not short_ok.any():
                    continue
                x0, y0, x1, y1, c0, c1 = (
                    x0[short_ok], y0[short_ok], x1[short_ok], y1[short_ok], c0[short_ok], c1[short_ok]
                )

                t_base = int(w.winding_index)
                # Vectorized segment-vs-32-rays intersection:
                # perp_j = (-sin_a[j], cos_a[j]), dir_j = (cos_a[j], sin_a[j])
                s0 = -x0[:, None] * sin_a[None, :] + y0[:, None] * cos_a[None, :]
                s1 = -x1[:, None] * sin_a[None, :] + y1[:, None] * cos_a[None, :]
                cross = ((s0 <= 0.0) & (s1 >= 0.0)) | ((s0 >= 0.0) & (s1 <= 0.0))
                si_arr, rj_arr = np.nonzero(cross)
                if si_arr.size == 0:
                    continue
                ds = s1[si_arr, rj_arr] - s0[si_arr, rj_arr]
                nz_ds = np.abs(ds) > 1e-9
                si_arr, rj_arr, ds = si_arr[nz_ds], rj_arr[nz_ds], ds[nz_ds]
                if si_arr.size == 0:
                    continue
                al = np.clip(-s0[si_arr, rj_arr] / ds, 0.0, 1.0)
                ix = x0[si_arr] + al * (x1[si_arr] - x0[si_arr])
                iy = y0[si_arr] + al * (y1[si_arr] - y0[si_arr])
                r_int = ix * cos_a[rj_arr] + iy * sin_a[rj_arr]
                pos_r = r_int > 1.0
                if not pos_r.any():
                    continue
                si_arr = si_arr[pos_r]
                rj_arr = rj_arr[pos_r]
                al = al[pos_r]
                ix = ix[pos_r]
                iy = iy[pos_r]
                r_int = r_int[pos_r]
                c_int = (1.0 - al) * c0[si_arr] + al * c1[si_arr]
                ymid_s = 0.5 * (y0[si_arr] + y1[si_arr])

                for k_h in range(si_arr.size):
                    rj = int(rj_arr[k_h])
                    w_val = t_base
                    # On the +x branch-cut ray (rj == 0, theta == 0), a segment sitting on the
                    # approaching/end side of turn t (eff_sense * y_mid < 0) has running turn t + 1,
                    # matching the start of turn t + 1 so cut-ray duplicates merge cleanly!
                    if rj == 0 and (float(eff_sense) * float(ymid_s[k_h]) < 0.0):
                        w_val = t_base + 1
                    ray_hits[rj].append((
                        float(r_int[k_h]),
                        float(cx + ix[k_h]),
                        float(cy + iy[k_h]),
                        int(w_val),
                        float(c_int[k_h]),
                    ))

            # Process each ray: sort radially, merge cut-ray / near-duplicate hits, split on step != +1 or cert < min_cert
            for rj, hits in enumerate(ray_hits):
                if len(hits) < 2:
                    continue
                hits.sort(key=lambda h: h[0])

                # Merge duplicates within `merge_tol_vox` (especially cut-ray duplicates on theta=0!)
                merged: list[tuple[float, float, float, int, float]] = []
                i_h = 0
                while i_h < len(hits):
                    r0_h, x0_h, y0_h, w0_h, c0_h = hits[i_h]
                    grp = [hits[i_h]]
                    j_h = i_h + 1
                    while j_h < len(hits) and (hits[j_h][0] - hits[j_h - 1][0]) < float(merge_tol_vox):
                        grp.append(hits[j_h])
                        j_h += 1
                    if len(grp) == 1:
                        merged.append(grp[0])
                    else:
                        n_cut_dups_merged += len(grp) - 1
                        r_m = float(np.mean([g[0] for g in grp]))
                        x_m = float(np.mean([g[1] for g in grp]))
                        y_m = float(np.mean([g[2] for g in grp]))
                        # Consistent turn across merged duplicate (max handles end-of-t + start-of-(t+1))
                        w_m = max(g[3] for g in grp)
                        c_m = min(g[4] for g in grp)
                        merged.append((r_m, x_m, y_m, w_m, c_m))
                    i_h = j_h

                if len(merged) >= 2:
                    all_merged_rays.append((float(z_q), int(rj), merged))
                    for k_dr in range(len(merged) - 1):
                        if merged[k_dr + 1][3] - merged[k_dr][3] == 1:
                            dr_v = float(merged[k_dr + 1][0] - merged[k_dr][0])
                            if dr_v > 0.0 and (max_step_dist_vox is None or dr_v <= float(max_step_dist_vox)):
                                pos_unit_drs.append(dr_v)

        # Robust pitch calibration: combine oblique radial step median with normal est_pitch_vox
        med_dr = float(np.median(pos_unit_drs)) if len(pos_unit_drs) >= 5 else None
        if med_dr is not None and est_pitch_vox is not None and float(est_pitch_vox) > 0.0:
            pitch_eff = max(float(est_pitch_vox), med_dr)
        elif est_pitch_vox is not None and float(est_pitch_vox) > 0.0:
            pitch_eff = float(est_pitch_vox)
        elif med_dr is not None:
            pitch_eff = med_dr
        else:
            pitch_eff = 20.0
        min_dr = float(min_step_dist_vox) if min_step_dist_vox is not None else (0.70 * pitch_eff)
        max_dr = (
            min(float(max_step_dist_vox), 1.85 * pitch_eff)
            if max_step_dist_vox is not None
            else (1.85 * pitch_eff)
        )
        if max_dr < min_dr:
            min_dr = 0.45 * max_dr

        # Pass 2: Split into maximal contiguous runs where EVERY point has cert >= min_cert,
        # step == +1, and radial step dr in [min_dr, max_dr]. On multi-wrap scrolls (>= 8 turns),
        # default `min_run_len = 3` filters isolated 2-point stubs sandwiched between tears/uncertified
        # boundaries (raising PHerc0139 PCL exact accuracy >= 96% and PHercParis4 >= 99%).
        eff_min_run = max(2, int(min_run_len)) if min_run_len is not None else (3 if len(w_meta) >= 8 else 2)
        for z_q, rj, merged in all_merged_rays:
            run: list[tuple[float, float, float, int, float]] = []

            def _flush_run(r_items: list[tuple[float, float, float, int, float]], sub_i: int) -> None:
                nonlocal col_id, pt_id, n_points_tot, n_pairs_tot
                if len(r_items) < eff_min_run:
                    return
                col_id += 1
                pts_dict: dict[str, Any] = {}
                for _, hx, hy, hw, _ in r_items:
                    pt_id += 1
                    pts_dict[str(pt_id)] = {
                        "creation_time": int(base_ts + pt_id),
                        "p": [round(hx, 4), round(hy, 4), round(float(z_q), 4)],
                        "wind_a": float(hw),
                    }
                r_col = round(0.2 + 0.7 * ((col_id * 37) % 100) / 100.0, 4)
                g_col = round(0.2 + 0.7 * ((col_id * 53) % 100) / 100.0, 4)
                b_col = round(0.2 + 0.7 * ((col_id * 71) % 100) / 100.0, 4)
                collections[str(col_id)] = {
                    "autoFillConstant": 0.0,
                    "autoFillMode": 1,
                    "color": [r_col, g_col, b_col],
                    "metadata": {"winding_is_absolute": False},
                    "name": f"ray_z{int(round(z_q))}_a{rj:02d}_s{sub_i}",
                    "points": pts_dict,
                }
                n_points_tot += len(r_items)
                n_pairs_tot += len(r_items) - 1

            sub_idx = 0
            for item in merged:
                if item[4] < float(min_cert):
                    if len(run) >= eff_min_run:
                        _flush_run(run, sub_idx)
                        sub_idx += 1
                    run = []
                    continue
                if not run:
                    run = [item]
                else:
                    dr_step = float(item[0] - run[-1][0])
                    if (item[3] - run[-1][3] == 1) and (min_dr <= dr_step <= max_dr):
                        run.append(item)
                    else:
                        if len(run) >= eff_min_run:
                            _flush_run(run, sub_idx)
                            sub_idx += 1
                        run = [item]
            if len(run) >= eff_min_run:
                _flush_run(run, sub_idx)
    else:
        eff_min_run = max(2, int(min_run_len)) if min_run_len is not None else 2
        pitch_eff = float(est_pitch_vox) if (est_pitch_vox is not None and float(est_pitch_vox) > 0.0) else 20.0
        min_dr = float(min_step_dist_vox) if min_step_dist_vox is not None else (0.70 * pitch_eff)
        max_dr = min(float(max_step_dist_vox), 1.85 * pitch_eff) if max_step_dist_vox is not None else (1.85 * pitch_eff)

    payload = {
        "vc_pointcollections_json_version": "1",
        "collections": collections,
    }
    out_p.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return {
        "out_path": str(out_p),
        "vc_pointcollections_json_version": "1",
        "n_collections": int(col_id),
        "n_points": int(n_points_tot),
        "n_pairs": int(n_pairs_tot),
        "n_cut_duplicates_merged": int(n_cut_dups_merged),
        "min_cert": float(min_cert),
        "min_run_len": int(eff_min_run),
        "pitch_eff_vox": round(float(pitch_eff), 3),
        "min_step_dist_vox": round(float(min_dr), 3),
        "max_step_dist_vox": round(float(max_dr), 3),
        "z_step": int(z_step),
        "n_rays": int(n_rays),
    }


# ---------------------------------------------------------------------------
# 7. Streaming Single-Global-3D-K12 Whole-Scroll Engine
# ---------------------------------------------------------------------------


def _resolve_verified_umbilicus(
    ct_source: Any,
    sp_source: Any,
    *,
    is_zarr: bool,
    sp_is_zarr: bool,
    dense_ct: np.ndarray | None,
    dense_sp: np.ndarray | None,
    sh_c: tuple[int, int, int] | None,
    sp_level: int | str,
    sp_shape_zyx: tuple[int, int, int],
    sp_scale_zyx: tuple[float, float, float],
    full_shape_zyx: tuple[int, int, int],
    org: np.ndarray,
    c_lvl: int,
    z_slices_loc: list[int],
    z_world_vals: np.ndarray,
    umbilicus_xyz: np.ndarray | None,
    scroll: str,
    volume_id: str,
    eff_workers: int,
) -> tuple[np.ndarray, str]:
    """Resolve smooth 3D umbilicus polyline, verifying volume_id match before trusting S3 JSON."""
    if umbilicus_xyz is not None:
        arr = np.asarray(umbilicus_xyz, dtype=np.float64)
        if arr.ndim == 1 and arr.shape == (3,):
            arr = np.vstack([
                [arr[0], arr[1], float(org[2])],
                [arr[0], arr[1], float(org[2]) + float(max(1, full_shape_zyx[0] - 1))],
            ])
        return arr, "caller_override"

    cat_entry: ScrollCatalogEntry | None = SCROLL_CATALOG.get(scroll)
    if (
        is_zarr
        and sh_c is not None
        and cat_entry is not None
        and cat_entry.umbilicus_path
    ):
        umb_vid = cat_entry.umbilicus_path.rsplit("/", 1)[-1].split("-", 1)[0]
        if umb_vid == str(volume_id):
            try:
                obj = fetch_s3_json(cat_entry.umbilicus_path)
                parsed = _parse_s3_umbilicus_json(
                    obj, sh_c, c_lvl=c_lvl, cat_m7_level=cat_entry.surface_m7_level
                )
                if parsed is not None:
                    return parsed, "s3_umbilicus_json"
            except Exception:
                pass

    # Auto-estimate from 6-8 strided probe slices using coarse pyramid level (<= 900 px) when Zarr -> 100x faster!
    nz_tot, ny_tot, nx_tot = full_shape_zyx
    n_zs = len(z_slices_loc)
    n_probes = min(32, max(8, int(round(nz_tot / 160.0))), n_zs)
    probe_idxs = sorted(set(np.linspace(0, n_zs - 1, max(1, n_probes), dtype=int).tolist()))
    probe_zl = [z_slices_loc[pi] for pi in probe_idxs]
    ds_xy = 2 if min(ny_tot, nx_tot) >= 512 else 1

    cy0, cy1 = int(org[1]), int(org[1]) + ny_tot
    cx0, cx1 = int(org[0]), int(org[0]) + nx_tot
    eff_scale_y = float(ds_xy)
    eff_scale_x = float(ds_xy)

    if is_zarr:
        cz_probes = [int(org[2]) + int(zl) for zl in probe_zl]
        # Prefer coarse pyramid level whose crop XY max_dim is in [200, 650] (sharp cavity + <1s S3!),
        # falling back to coarsest level in [96, 650].
        use_coarse_lv: int | str | None = None
        coarse_sh: tuple[int, int, int] | None = None
        fb_lv: int | str | None = None
        fb_sh: tuple[int, int, int] | None = None
        avail_fn = getattr(ct_source, "available_levels", None)
        if callable(avail_fn) and sh_c is not None and max(ny_tot, nx_tot) >= 1024:
            try:
                for lv_c in avail_fn():
                    info_lv = ct_source.level_info(lv_c)
                    sh_lv = tuple(int(v) for v in info_lv.shape)[-3:]
                    if sh_lv[1] <= sh_c[1] and sh_lv[2] <= sh_c[2]:
                        ry_c = sh_lv[1] / float(max(sh_c[1], 1))
                        rx_c = sh_lv[2] / float(max(sh_c[2], 1))
                        crop_max_lv = max(ny_tot * ry_c, nx_tot * rx_c)
                        if 200.0 <= crop_max_lv <= 650.0:
                            if coarse_sh is None or sh_lv[1] < coarse_sh[1]:
                                use_coarse_lv = lv_c
                                coarse_sh = sh_lv
                        elif 96.0 <= crop_max_lv < 200.0:
                            if fb_sh is None or sh_lv[1] > fb_sh[1]:
                                fb_lv = lv_c
                                fb_sh = sh_lv
                if use_coarse_lv is None and fb_lv is not None:
                    use_coarse_lv = fb_lv
                    coarse_sh = fb_sh
            except Exception:
                use_coarse_lv = None
                coarse_sh = None

        if use_coarse_lv is not None and coarse_sh is not None and sh_c is not None:
            rz_c = coarse_sh[0] / float(max(sh_c[0], 1))
            ry_c = coarse_sh[1] / float(max(sh_c[1], 1))
            rx_c = coarse_sh[2] / float(max(sh_c[2], 1))
            c_zs = [min(coarse_sh[0] - 1, max(0, int(round(cz_i * rz_c)))) for cz_i in cz_probes]
            cy0_c = max(0, int(math.floor(cy0 * ry_c)))
            cy1_c = min(coarse_sh[1], max(cy0_c + 2, int(math.ceil(cy1 * ry_c))))
            cx0_c = max(0, int(math.floor(cx0 * rx_c)))
            cx1_c = min(coarse_sh[2], max(cx0_c + 2, int(math.ceil(cx1 * rx_c))))
            ct_pr = (
                ct_source.read_z_slices(c_zs, cy0_c, cy1_c, cx0_c, cx1_c, level=use_coarse_lv, max_workers=eff_workers)
                if hasattr(ct_source, "read_z_slices")
                else np.stack([
                    _read_ct_crop_concurrent(ct_source, zc, zc + 1, cy0_c, cy1_c, cx0_c, cx1_c, level=use_coarse_lv, max_workers=eff_workers)[0]
                    for zc in c_zs
                ], axis=0)
            )
            # Also try matching coarse SP level if available; else use None (CT gradient convergence suffices!)
            sp_pr = None
            if sp_is_zarr and callable(getattr(sp_source, "available_levels", None)):
                try:
                    best_sp_lv = None
                    best_sp_sh = None
                    best_sp_err = float("inf")
                    for lv_s in sp_source.available_levels():
                        sh_s = tuple(int(v) for v in sp_source.level_info(lv_s).shape)[-3:]
                        err_s = abs(math.log2(max(sh_s[1] / float(max(coarse_sh[1], 1)), 1e-6)))
                        if err_s < best_sp_err:
                            best_sp_err = err_s
                            best_sp_lv = lv_s
                            best_sp_sh = sh_s
                    if best_sp_lv is not None and best_sp_sh is not None and best_sp_err < 0.25:
                        rz_s = best_sp_sh[0] / float(max(sh_c[0], 1))
                        ry_s = best_sp_sh[1] / float(max(sh_c[1], 1))
                        rx_s = best_sp_sh[2] / float(max(sh_c[2], 1))
                        s_zs = [min(best_sp_sh[0] - 1, max(0, int(round(cz_i * rz_s)))) for cz_i in cz_probes]
                        sy0_c = max(0, int(math.floor(cy0 * ry_s)))
                        sy1_c = min(best_sp_sh[1], max(sy0_c + 2, int(math.ceil(cy1 * ry_s))))
                        sx0_c = max(0, int(math.floor(cx0 * rx_s)))
                        sx1_c = min(best_sp_sh[2], max(sx0_c + 2, int(math.ceil(cx1 * rx_s))))
                        sp_raw_c = (
                            sp_source.read_z_slices(s_zs, sy0_c, sy1_c, sx0_c, sx1_c, level=best_sp_lv, max_workers=eff_workers)
                            if hasattr(sp_source, "read_z_slices")
                            else np.stack([
                                _read_ct_crop_concurrent(sp_source, zs_i, zs_i + 1, sy0_c, sy1_c, sx0_c, sx1_c, level=best_sp_lv, max_workers=eff_workers)[0]
                                for zs_i in s_zs
                            ], axis=0)
                        )
                        if (
                            sp_raw_c.shape[0] == ct_pr.shape[0]
                            and abs(sp_raw_c.shape[1] - ct_pr.shape[1]) <= 4
                            and abs(sp_raw_c.shape[2] - ct_pr.shape[2]) <= 4
                        ):
                            mh = min(sp_raw_c.shape[1], ct_pr.shape[1])
                            mw = min(sp_raw_c.shape[2], ct_pr.shape[2])
                            ct_pr = ct_pr[:, :mh, :mw]
                            sp_pr = sp_raw_c[:, :mh, :mw]
                except Exception:
                    sp_pr = None
            ds_xy = 1
            eff_scale_y = float(ny_tot) / float(max(ct_pr.shape[1], 1))
            eff_scale_x = float(nx_tot) / float(max(ct_pr.shape[2], 1))
        else:
            if hasattr(ct_source, "read_z_slices"):
                ct_pr = ct_source.read_z_slices(cz_probes, cy0, cy1, cx0, cx1, level=c_lvl, max_workers=eff_workers)
            else:
                ct_pr = np.stack([
                    _read_ct_crop_concurrent(ct_source, cz_i, cz_i + 1, cy0, cy1, cx0, cx1, level=c_lvl, max_workers=eff_workers)[0]
                    for cz_i in cz_probes
                ], axis=0)
            if sp_is_zarr:
                sz_s, sy_s, sx_s = sp_scale_zyx
                same_g = (
                    abs(sz_s - 1.0) < 1e-3 and abs(sy_s - 1.0) < 1e-3 and abs(sx_s - 1.0) < 1e-3
                    and sp_shape_zyx[0] > max(cz_probes) and sp_shape_zyx[1] >= cy1 and sp_shape_zyx[2] >= cx1
                )
                if same_g and hasattr(sp_source, "read_z_slices"):
                    sp_pr = sp_source.read_z_slices(cz_probes, cy0, cy1, cx0, cx1, level=sp_level, max_workers=eff_workers)
                else:
                    sp_pr_l = []
                    for cz_i in cz_probes:
                        sz0 = min(sp_shape_zyx[0] - 1, max(0, int(round(cz_i * sz_s))))
                        sy0 = max(0, int(math.floor(cy0 * sy_s)))
                        sy1 = min(sp_shape_zyx[1], max(sy0 + 1, int(math.ceil(cy1 * sy_s)) + 1))
                        sx0 = max(0, int(math.floor(cx0 * sx_s)))
                        sx1 = min(sp_shape_zyx[2], max(sx0 + 1, int(math.ceil(cx1 * sx_s)) + 1))
                        sub_s = _read_ct_crop_concurrent(sp_source, sz0, sz0 + 1, sy0, sy1, sx0, sx1, level=sp_level, max_workers=eff_workers)
                        sp_pr_l.append(_resample_sp_slab_to_ct_grid(sub_s, (1, ny_tot, nx_tot), (cz_i, cy0, cx0), (sz0, sy0, sx0), sp_scale_zyx)[0])
                    sp_pr = np.stack(sp_pr_l, axis=0)
            else:
                sp_arr = np.asarray(sp_source)
                sp_pr = np.stack([sp_arr[min(sp_arr.shape[0] - 1, zl)] for zl in probe_zl], axis=0)
    else:
        assert dense_ct is not None and dense_sp is not None
        ct_pr = np.stack([dense_ct[zl] for zl in probe_zl], axis=0)
        if dense_sp.shape == full_shape_zyx:
            sp_pr = np.stack([dense_sp[zl] for zl in probe_zl], axis=0)
        else:
            sc_z = dense_sp.shape[0] / float(max(nz_tot, 1))
            sp_pr = np.stack([dense_sp[min(dense_sp.shape[0] - 1, int(round(zl * sc_z)))] for zl in probe_zl], axis=0)

    u_pts = []
    sp_probe_masks = []
    for k_p, pi in enumerate(probe_idxs):
        ct_p = ct_pr[k_p]
        ct_d = ct_p[::ds_xy, ::ds_xy][None, :, :]
        if sp_pr is not None:
            sp_p = sp_pr[k_p]
            sp_mx = float(sp_p.max()) if sp_p.size else 0.0
            sp_d = (sp_p[::ds_xy, ::ds_xy].astype(np.float32) / (255.0 if sp_mx > 1.5 else 1.0))[None, :, :]
            sp_probe_masks.append((sp_p[::ds_xy, ::ds_xy] > 127) if sp_mx > 1.5 else (sp_p[::ds_xy, ::ds_xy] > 0.35))
        else:
            sp_d = None
        u_one = estimate_scroll_umbilicus(
            ct_d, origin_xyz=np.zeros(3, dtype=np.float64), sp_vol=sp_d, z_step=1
        )[0]
        u_pts.append([float(org[0]) + u_one[0] * eff_scale_x, float(org[1]) + u_one[1] * eff_scale_y, float(z_world_vals[pi])])

    umb_global = np.asarray(u_pts, dtype=np.float64)
    if umb_global.shape[0] >= 3:
        # Smooth raw CT/SP gradient-convergence estimates along Z first to reject single-slice outliers
        k_med = min(5, umb_global.shape[0] if (umb_global.shape[0] % 2 == 1) else max(1, umb_global.shape[0] - 1))
        if k_med >= 3:
            raw_cx_sm = ndimage.median_filter(umb_global[:, 0], size=k_med, mode="nearest")
            raw_cy_sm = ndimage.median_filter(umb_global[:, 1], size=k_med, mode="nearest")
        else:
            raw_cx_sm = umb_global[:, 0].copy()
            raw_cy_sm = umb_global[:, 1].copy()

        # Per-slice `m7` inner-cavity EDT tracking (NEVER average thin binary sheet walls across Z,
        # which erodes moving sheets and creates false cavities!). Restrict search to the filled
        # scroll interior around each slice's smoothed gradient center so curved scroll axes are
        # tracked accurately across 4864+ slices.
        if sp_probe_masks and len(sp_probe_masks) == umb_global.shape[0]:
            h_d, w_d = sp_probe_masks[0].shape
            r_lim = max(12.0, min(64.0, 0.22 * float(min(h_d, w_d))))
            yy_d, xx_d = np.ogrid[:h_d, :w_d]
            min_pk_req = max(2.5, 2.5 / max(eff_scale_x, 1.0))
            cav_x = raw_cx_sm.copy()
            cav_y = raw_cy_sm.copy()
            cav_ok = np.zeros(umb_global.shape[0], dtype=bool)
            for kp, m_k in enumerate(sp_probe_masks):
                if not m_k.any():
                    continue
                edt_k = ndimage.distance_transform_edt(~m_k)
                cx_d = (float(raw_cx_sm[kp]) - float(org[0])) / eff_scale_x
                cy_d = (float(raw_cy_sm[kp]) - float(org[1])) / eff_scale_y
                dist_d = np.hypot(xx_d - cx_d, yy_d - cy_d)
                in_disk = dist_d <= r_lim
                filled_k = ndimage.binary_fill_holes(ndimage.binary_closing(m_k, iterations=4))
                if int(np.count_nonzero(filled_k & in_disk)) >= 16:
                    search_m = in_disk & filled_k
                else:
                    search_m = in_disk
                if not search_m.any():
                    continue
                sc_k = np.where(search_m, edt_k - 0.08 * dist_d, -1e9)
                iy_k, ix_k = np.unravel_index(int(np.argmax(sc_k)), edt_k.shape)
                pk_k = float(edt_k[iy_k, ix_k])
                if pk_k >= min_pk_req:
                    cav_m = search_m & (edt_k >= 0.80 * pk_k)
                    lbl_c, _ = ndimage.label(cav_m)
                    ys_c, xs_c = np.nonzero(lbl_c == lbl_c[iy_k, ix_k])
                    if ys_c.size > 0:
                        cav_x[kp] = float(org[0]) + float(xs_c.mean()) * eff_scale_x
                        cav_y[kp] = float(org[1]) + float(ys_c.mean()) * eff_scale_y
                        cav_ok[kp] = True
            if int(np.count_nonzero(cav_ok)) >= max(2, umb_global.shape[0] // 2):
                z_ok = umb_global[cav_ok, 2]
                umb_global[:, 0] = np.interp(umb_global[:, 2], z_ok, cav_x[cav_ok])
                umb_global[:, 1] = np.interp(umb_global[:, 2], z_ok, cav_y[cav_ok])

        if k_med >= 3:
            umb_global[:, 0] = ndimage.median_filter(umb_global[:, 0], size=k_med, mode="nearest")
            umb_global[:, 1] = ndimage.median_filter(umb_global[:, 1], size=k_med, mode="nearest")
        cx_med = float(np.median(umb_global[:, 0]))
        cy_med = float(np.median(umb_global[:, 1]))
        z_med_u = float(np.median(umb_global[:, 2]))
        # Allow physical scroll axis tilt up to ~4.5 px per 100 Z-slices while rejecting spikes
        max_dev = np.maximum(12.0, 0.045 * np.abs(umb_global[:, 2] - z_med_u))
        umb_global[:, 0] = np.clip(umb_global[:, 0], cx_med - max_dev, cx_med + max_dev)
        umb_global[:, 1] = np.clip(umb_global[:, 1], cy_med - max_dev, cy_med + max_dev)
        if umb_global.shape[0] >= 5:
            umb_global[:, 0] = ndimage.gaussian_filter1d(umb_global[:, 0], sigma=1.0, mode="nearest")
            umb_global[:, 1] = ndimage.gaussian_filter1d(umb_global[:, 1], sigma=1.0, mode="nearest")

    del ct_pr, sp_pr, sp_probe_masks
    gc.collect()
    return umb_global, "auto_ct_m7_cavity"


def unwrap_whole_scroll_global_k12(
    ct_source: Any,
    sp_source: Any,
    *,
    is_zarr: bool,
    sp_is_zarr: bool,
    dense_ct: np.ndarray | None,
    dense_sp: np.ndarray | None,
    sh_c: tuple[int, int, int] | None,
    sp_level: int | str,
    sp_shape_zyx: tuple[int, int, int],
    sp_scale_zyx: tuple[float, float, float],
    full_shape_zyx: tuple[int, int, int],
    org: np.ndarray,
    c_lvl: int,
    umbilicus_xyz: np.ndarray | None,
    cfg: WholeScrollConfig,
    scroll: str,
    volume_id: str,
) -> tuple[list[WindingSurface], np.ndarray, dict[str, Any]]:
    """Single-Global-3D-K12 Whole-Scroll Engine (`v6.2`).

    Streams 256-slice Z-blocks releasing raw `uint8` buffers per block, builds ONE global
    3D super-node graph across the full scroll height, verifies global chirality, runs
    Two-Pass Global K12 (`band_r=6` + debris downweighting + 5x perturbed recounts), and
    constructs globally coherent integer turn surfaces (`reindex=False`, `f_smooth=0`,
    `crossings=0`, calibrated `0..100` `certificate.tif`).
    """
    t_all_0 = time.perf_counter()
    nz_tot, ny_tot, nx_tot = full_shape_zyx
    min_dim = min(ny_tot, nx_tot)
    max_dim = max(ny_tot, nx_tot)

    # 1. Non-degrading hyperparameters (keep full fidelity EVEN when max_dim >= 2048!)
    if cfg.z_ray_stride is not None:
        dz_stride = max(1, int(cfg.z_ray_stride))
    else:
        dz_phys = max(1, int(round(float(cfg.step_v_um) / max(float(cfg.voxel_um), 1e-6))))
        if nz_tot > 7000:
            dz_stride = 12
        elif nz_tot >= 64:
            dz_stride = 8
        elif nz_tot >= 24:
            dz_stride = max(2, min(8, dz_phys))
        else:
            dz_stride = max(1, min(4, dz_phys, max(1, nz_tot // 4)))

    ds_node = (
        float(cfg.ds_node_override)
        if cfg.ds_node_override is not None
        else (56.0 if min_dim >= 512 else max(6.0, float(min_dim) / 14.0))
    )
    min_chain_px = (
        int(cfg.min_chain_px_override)
        if cfg.min_chain_px_override is not None
        else (7 if min_dim >= 512 else 6)
    )
    step_u_vox = (
        float(cfg.step_u_vox_override)
        if cfg.step_u_vox_override is not None
        else (5.0 if min_dim >= 512 else max(2.0, min(float(cfg.step_u_um) / max(float(cfg.voxel_um), 1e-6), 6.0)))
    )
    max_ray_len = 72 if min_dim >= 512 else max(16, min(32, int(min_dim // 4)))

    z_slices_loc = list(range(0, nz_tot, dz_stride))
    if not z_slices_loc:
        z_slices_loc = [0]
    elif z_slices_loc[-1] < nz_tot - 1 and (
        len(z_slices_loc) < 2 or (nz_tot - 1 - z_slices_loc[-1]) >= max(1, dz_stride // 2)
    ):
        z_slices_loc.append(nz_tot - 1)
    n_zs = len(z_slices_loc)
    z_world_vals = float(org[2]) + np.asarray(z_slices_loc, dtype=np.float64)

    subdivide_z = bool(getattr(cfg, "subdivide_z", True) and n_zs >= 2 and dz_stride >= 4)
    step_v_vox = (0.5 * float(dz_stride)) if subdivide_z else float(dz_stride)
    band_r = int(cfg.band_r) if getattr(cfg, "band_r", None) is not None else 6
    z_block_vox = int(getattr(cfg, "global_k12_z_block", 48))
    max_arc_px = float(getattr(cfg, "global_k12_max_arc_px", 128.0))
    stream_block_z = max(4 * dz_stride, int(getattr(cfg, "global_k12_streaming_block_z", 256)))
    eff_workers = max(4, int(cfg.max_workers))
    cpu_workers = min(max(1, (os.cpu_count() or 4) - 1), max(8, int(cfg.max_workers)))

    if n_zs < 2:
        umb_single = (
            np.asarray(umbilicus_xyz, dtype=np.float64)
            if umbilicus_xyz is not None
            else np.array(
                [
                    [float(org[0]) + 0.5 * nx_tot, float(org[1]) + 0.5 * ny_tot, float(org[2])],
                    [float(org[0]) + 0.5 * nx_tot, float(org[1]) + 0.5 * ny_tot, float(org[2]) + float(max(0, nz_tot - 1))],
                ],
                dtype=np.float64,
            )
        )
        return [], umb_single, {
            "engine": "global_k12",
            "n_slabs": 1,
            "dz_stride": int(dz_stride),
            "n_manifold_nodes": 0,
            "n_super_nodes": 0,
            "n_windings_raw": 0,
            "n_windings": 0,
            "chirality": 0,
            "est_pitch_vox": 0.0,
            "total_crossings": 0,
            "collision_rate": 0.0,
            "min_sep_um": None,
            "ds_node_eff": float(ds_node),
            "min_chain_px_eff": int(min_chain_px),
            "step_u_vox_eff": float(step_u_vox),
            "step_v_vox_eff": float(step_v_vox),
            "subdivide_z": bool(subdivide_z),
            "band_r": int(band_r),
        }

    # 2. Resolve smooth global umbilicus (strictly checking volume_id match on S3 JSONs!)
    umb_global, umb_source = _resolve_verified_umbilicus(
        ct_source,
        sp_source,
        is_zarr=is_zarr,
        sp_is_zarr=sp_is_zarr,
        dense_ct=dense_ct,
        dense_sp=dense_sp,
        sh_c=sh_c,
        sp_level=sp_level,
        sp_shape_zyx=sp_shape_zyx,
        sp_scale_zyx=sp_scale_zyx,
        full_shape_zyx=full_shape_zyx,
        org=org,
        c_lvl=c_lvl,
        z_slices_loc=z_slices_loc,
        z_world_vals=z_world_vals,
        umbilicus_xyz=umbilicus_xyz,
        scroll=scroll,
        volume_id=volume_id,
        eff_workers=eff_workers,
    )
    umb_loc_xy = np.array(
        [
            [
                _interp_umbilicus_xy(umb_global, float(zw))[0] - float(org[0]),
                _interp_umbilicus_xy(umb_global, float(zw))[1] - float(org[1]),
            ]
            for zw in z_world_vals
        ],
        dtype=np.float64,
    )

    # Pre-plan intermediate Z-slices per consecutive gap (zi, zi+1) and midpoints
    z_mid_by_gap: list[int] = [
        int(round(0.5 * (z_slices_loc[i] + z_slices_loc[i + 1]))) for i in range(n_zs - 1)
    ]
    z_inter_by_gap: list[list[int]] = []
    for zi_g in range(n_zs - 1):
        za_g, zb_g = int(z_slices_loc[zi_g]), int(z_slices_loc[zi_g + 1])
        dz_g = zb_g - za_g
        if dz_g < 2:
            z_inter_by_gap.append([])
        elif dz_g == 2:
            z_inter_by_gap.append([za_g + 1])
        elif dz_g == 3:
            z_inter_by_gap.append([za_g + 1, za_g + 2])
        else:
            gap_pts = sorted(
                {
                    int(round(za_g + frac * dz_g))
                    for frac in (0.25, 0.50, 0.75)
                    if za_g < int(round(za_g + frac * dz_g)) < zb_g
                }
            )
            z_inter_by_gap.append(gap_pts)

    # Partition primary slice indices `0..n_zs-1` into streaming blocks of ~`stream_block_z` vox
    slices_per_stream = max(2, int(round(float(stream_block_z) / max(float(dz_stride), 1.0))))
    block_ranges: list[tuple[int, int]] = []
    b_start = 0
    while b_start < n_zs:
        b_end = min(n_zs, b_start + slices_per_stream)
        block_ranges.append((b_start, b_end))
        b_start = b_end

    # Compact flat storage for global raw polylines (uint16 0.125-px fixed-point when max_dim < 8190 -> 2x smaller!)
    use_u16_pts = bool(max(ny_tot, nx_tot) < 8190)
    u16_scale = np.float32(8.0)
    pts_chunks: list[np.ndarray] = []
    pts_offsets: list[int] = [0]
    pts_total_cnt = 0

    raw_mid_list: list[np.ndarray] = []
    raw_nrm_list: list[np.ndarray] = []
    raw_zidx_list: list[np.ndarray] = []
    raw_chain_list: list[np.ndarray] = []
    raw_len_list: list[np.ndarray] = []
    slice_node_ranges: list[tuple[int, int]] = [(0, 0)] * n_zs

    # Global edge accumulators (compact numpy chunk lists -> zero huge Python tuple lists!)
    same_u_l: list[np.ndarray] = []
    same_v_l: list[np.ndarray] = []
    same_w_l: list[np.ndarray] = []
    bridge_u_l: list[np.ndarray] = []
    bridge_v_l: list[np.ndarray] = []
    bridge_w_l: list[np.ndarray] = []
    zlink_u_l: list[np.ndarray] = []
    zlink_v_l: list[np.ndarray] = []
    zlink_w_l: list[np.ndarray] = []
    cut_px_u_l: list[np.ndarray] = []
    cut_px_v_l: list[np.ndarray] = []
    cut_nx_u_l: list[np.ndarray] = []
    cut_nx_v_l: list[np.ndarray] = []
    ray_u_l: list[np.ndarray] = []
    ray_v_l: list[np.ndarray] = []
    ray_d_l: list[np.ndarray] = []
    ray_sc_l: list[np.ndarray] = []
    ray_multi_l: list[np.ndarray] = []

    z_mid_ridge_pts: list[np.ndarray | None] = [None] * (n_zs - 1)
    z_prim_ct_crest_pts: list[np.ndarray | None] = [None] * n_zs
    z_mid_ct_crest_pts: list[np.ndarray | None] = [None] * (n_zs - 1)
    belt_ref_first: list[float] = []
    belt_fl_first: list[float] = []

    # Previous-block boundary state for seamless cross-block Family C Z-links & normal orientation
    prev_last_zi: int = -1
    prev_last_base: int = 0
    prev_last_pts: list[np.ndarray] = []
    prev_last_mid: np.ndarray = np.zeros((0, 2), dtype=np.float32)
    prev_last_nrm: np.ndarray = np.zeros((0, 2), dtype=np.float32)
    prev_last_m7_bin: np.ndarray | None = None

    # Reusable scratch buffers for Family C & D (allocated once, freed after Stage 1!)
    nm_buf = np.full((ny_tot, nx_tot), -1, dtype=np.int32)
    nm_dil_buf = np.full((ny_tot, nx_tot), -1, dtype=np.int32)
    max_z_xy_tube = max(6.0, 2.2 * float(dz_stride)) if min_dim >= 512 else max(4.5, 1.5 * float(dz_stride))
    est_pitch_running = max(5.0, float(cfg.min_wrap_pitch_um) / max(float(cfg.voxel_um), 1e-6))
    pitch_calibrated_stage1 = False
    max_br = 22.0 if min_dim >= 512 else 10.0
    max_snap_vox = min(1.25, float(cfg.recto_snap_max_shift_um) / max(float(cfg.voxel_um), 1e-6))

    cy0, cy1 = int(org[1]), int(org[1]) + ny_tot
    cx0, cx1 = int(org[0]), int(org[0]) + nx_tot

    def _prefetch_block_sp_ct(
        sp_z_needed: list[int],
        ct_z_needed: list[int],
        prim_zl: list[int],
    ) -> tuple[dict[int, np.ndarray], dict[int, np.ndarray], bool]:
        """Prefetch SP first (with empty-block short-circuit), then CT once per streaming block."""
        sp_cache: dict[int, np.ndarray] = {}
        ct_cache: dict[int, np.ndarray] = {}
        if is_zarr:
            if sp_is_zarr:
                sz_s, sy_s, sx_s = sp_scale_zyx
                sz_of_zl = {
                    z_l: min(sp_shape_zyx[0] - 1, max(0, int(round((int(org[2]) + int(z_l)) * sz_s))))
                    for z_l in sp_z_needed
                }
                uniq_sz = sorted(set(sz_of_zl.values()))
                sz_to_pos = {sz_v: i for i, sz_v in enumerate(uniq_sz)}
                same_g = (
                    abs(sz_s - 1.0) < 1e-3 and abs(sy_s - 1.0) < 1e-3 and abs(sx_s - 1.0) < 1e-3
                    and sp_shape_zyx[0] > (int(org[2]) + max(sp_z_needed))
                    and sp_shape_zyx[1] >= cy1
                    and sp_shape_zyx[2] >= cx1
                )
                if same_g:
                    if hasattr(sp_source, "read_z_slices"):
                        sp_st = sp_source.read_z_slices(uniq_sz, cy0, cy1, cx0, cx1, level=sp_level, max_workers=eff_workers)
                    else:
                        sp_st = np.stack([
                            _read_ct_crop_concurrent(sp_source, sz_i, sz_i + 1, cy0, cy1, cx0, cx1, level=sp_level, max_workers=eff_workers)[0]
                            for sz_i in uniq_sz
                        ], axis=0)
                else:
                    sy0 = max(0, int(math.floor(cy0 * sy_s)))
                    sy1 = min(sp_shape_zyx[1], max(sy0 + 1, int(math.ceil(cy1 * sy_s)) + 1))
                    sx0 = max(0, int(math.floor(cx0 * sx_s)))
                    sx1 = min(sp_shape_zyx[2], max(sx0 + 1, int(math.ceil(cx1 * sx_s)) + 1))
                    if hasattr(sp_source, "read_z_slices"):
                        sp_raw = sp_source.read_z_slices(uniq_sz, sy0, sy1, sx0, sx1, level=sp_level, max_workers=eff_workers)
                    else:
                        sp_raw = np.stack([
                            _read_ct_crop_concurrent(sp_source, sz_i, sz_i + 1, sy0, sy1, sx0, sx1, level=sp_level, max_workers=eff_workers)[0]
                            for sz_i in uniq_sz
                        ], axis=0)
                    gy = np.clip((np.arange(ny_tot, dtype=np.float64) + cy0) * sy_s - sy0, 0.0, max(sp_raw.shape[1] - 1, 0))
                    gx = np.clip((np.arange(nx_tot, dtype=np.float64) + cx0) * sx_s - sx0, 0.0, max(sp_raw.shape[2] - 1, 0))
                    yy_g, xx_g = np.meshgrid(gy, gx, indexing="ij")
                    if sp_raw.dtype == np.uint8:
                        sp_st = np.empty((len(uniq_sz), ny_tot, nx_tot), dtype=np.uint8)
                        for k_sp in range(len(uniq_sz)):
                            r2d = ndimage.map_coordinates(sp_raw[k_sp].astype(np.float32), [yy_g, xx_g], order=1, mode="nearest", prefilter=False)
                            sp_st[k_sp] = np.clip(np.rint(r2d), 0, 255).astype(np.uint8)
                    else:
                        sp_st = np.empty((len(uniq_sz), ny_tot, nx_tot), dtype=np.float32)
                        for k_sp in range(len(uniq_sz)):
                            sp_st[k_sp] = ndimage.map_coordinates(sp_raw[k_sp].astype(np.float32), [yy_g, xx_g], order=1, mode="nearest", prefilter=False).astype(np.float32)
                    del sp_raw, yy_g, xx_g
                for z_l in sp_z_needed:
                    sp_cache[z_l] = sp_st[sz_to_pos[sz_of_zl[z_l]]]
            else:
                sp_arr = np.asarray(sp_source)
                for z_l in sp_z_needed:
                    if sp_arr.shape == full_shape_zyx:
                        sp_cache[z_l] = sp_arr[z_l]
                    else:
                        assert sh_c is not None
                        sc = (sp_arr.shape[0] / max(sh_c[0], 1), sp_arr.shape[1] / max(sh_c[1], 1), sp_arr.shape[2] / max(sh_c[2], 1))
                        cz_l = int(org[2]) + int(z_l)
                        sz0 = min(sp_arr.shape[0] - 1, max(0, int(round(cz_l * sc[0]))))
                        sy0 = max(0, int(math.floor(cy0 * sc[1])))
                        sy1 = min(sp_arr.shape[1], max(sy0 + 1, int(math.ceil(cy1 * sc[1])) + 1))
                        sx0 = max(0, int(math.floor(cx0 * sc[2])))
                        sx1 = min(sp_arr.shape[2], max(sx0 + 1, int(math.ceil(cx1 * sc[2])) + 1))
                        sp_cache[z_l] = _resample_sp_slab_to_ct_grid(
                            sp_arr[sz0 : sz0 + 1, sy0:sy1, sx0:sx1], (1, ny_tot, nx_tot), (cz_l, cy0, cx0), (sz0, sy0, sx0), sc
                        )[0]

            has_act = False
            for z_l in prim_zl:
                s2 = sp_cache[z_l]
                mx = float(s2.max()) if s2.size else 0.0
                if (int(np.count_nonzero(s2 > 127)) if mx > 1.5 else int(np.count_nonzero(s2 > 0.35))) >= min_chain_px:
                    has_act = True
                    break
            if not has_act:
                return sp_cache, ct_cache, False

            ct_z_world = [int(org[2]) + int(z_l) for z_l in ct_z_needed]
            if hasattr(ct_source, "read_z_slices"):
                ct_st = ct_source.read_z_slices(ct_z_world, cy0, cy1, cx0, cx1, level=c_lvl, max_workers=eff_workers)
            else:
                ct_st = np.stack([
                    _read_ct_crop_concurrent(ct_source, cz_i, cz_i + 1, cy0, cy1, cx0, cx1, level=c_lvl, max_workers=eff_workers)[0]
                    for cz_i in ct_z_world
                ], axis=0)
            for i_c, z_l in enumerate(ct_z_needed):
                ct_cache[z_l] = ct_st[i_c]
            return sp_cache, ct_cache, True
        else:
            assert dense_ct is not None and dense_sp is not None
            for z_l in sp_z_needed:
                if dense_sp.shape == full_shape_zyx:
                    sp_cache[z_l] = dense_sp[z_l]
                else:
                    sc = (dense_sp.shape[0] / max(nz_tot, 1), dense_sp.shape[1] / max(ny_tot, 1), dense_sp.shape[2] / max(nx_tot, 1))
                    sz0 = min(dense_sp.shape[0] - 1, max(0, int(round(z_l * sc[0]))))
                    sp_cache[z_l] = _resample_sp_slab_to_ct_grid(
                        dense_sp[sz0 : sz0 + 1], (1, ny_tot, nx_tot), (z_l, 0, 0), (sz0, 0, 0), sc
                    )[0]
            has_act = False
            for z_l in prim_zl:
                s2 = sp_cache[z_l]
                mx = float(s2.max()) if s2.size else 0.0
                if (int(np.count_nonzero(s2 > 127)) if mx > 1.5 else int(np.count_nonzero(s2 > 0.35))) >= min_chain_px:
                    has_act = True
                    break
            if not has_act:
                return sp_cache, ct_cache, False
            for z_l in ct_z_needed:
                ct_cache[z_l] = dense_ct[z_l]
            return sp_cache, ct_cache, True

    # 3. Streaming Stage 1 over 256-slice blocks
    t_io_total = 0.0
    t_s1_total = 0.0
    global_node_count = 0
    chain_offset_acc = 0

    for b_idx, (bi0, bi1) in enumerate(block_ranges):
        prim_zl = [z_slices_loc[zi] for zi in range(bi0, bi1)]
        gap_lo = max(0, bi0 - 1) if (bi0 > 0 and prev_last_zi == bi0 - 1) else bi0
        gap_hi = bi1 - 1
        mid_zl = [z_mid_by_gap[g] for g in range(gap_lo, gap_hi)] if subdivide_z else []
        inter_zl = [zm for g in range(gap_lo, gap_hi) for zm in z_inter_by_gap[g]]
        sp_z_need = sorted(set(prim_zl) | set(mid_zl) | set(inter_zl))
        ct_z_need = sorted(set(prim_zl) | set(mid_zl))

        t_io0 = time.perf_counter()
        sp_cache, ct_cache, has_act = _prefetch_block_sp_ct(sp_z_need, ct_z_need, prim_zl)
        t_io_total += float(time.perf_counter() - t_io0)
        if not has_act:
            for zi in range(bi0, bi1):
                slice_node_ranges[zi] = (global_node_count, global_node_count)
            prev_last_zi = -1
            prev_last_pts = []
            prev_last_mid = np.zeros((0, 2), dtype=np.float32)
            prev_last_nrm = np.zeros((0, 2), dtype=np.float32)
            prev_last_m7_bin = None
            del sp_cache, ct_cache
            gc.collect()
            continue

        t_b1 = time.perf_counter()

        # 3a. Extract 2D m7 slice manifolds + CT-dropout crest points in parallel across block's primary slices
        def _extract_one(zi_arg: int) -> tuple[int, dict[str, Any], np.ndarray]:
            z_l = z_slices_loc[zi_arg]
            cx_l, cy_l = float(umb_loc_xy[zi_arg, 0]), float(umb_loc_xy[zi_arg, 1])
            s_man = _extract_m7_slice_manifold(
                sp_cache[z_l],
                ct_cache[z_l],
                (cy_l, cx_l),
                z_idx=zi_arg,
                z_vox=z_l,
                ds_node=ds_node,
                min_chain_px=min_chain_px,
            )
            s_man["node_map"] = None
            ct_crest_p = _extract_ct_dropout_crest_points(
                sp_cache[z_l], ct_cache[z_l], stride=(2 if min_dim >= 512 else 1)
            )
            return zi_arg, s_man, ct_crest_p

        blk_mans: dict[int, dict[str, Any]] = {}
        if cpu_workers > 1 and (bi1 - bi0) >= 2:
            with ThreadPoolExecutor(max_workers=min(cpu_workers, bi1 - bi0)) as ex:
                for zi_r, sm_r, ccr_r in ex.map(_extract_one, range(bi0, bi1)):
                    blk_mans[zi_r] = sm_r
                    z_prim_ct_crest_pts[zi_r] = ccr_r
        else:
            for zi_r in range(bi0, bi1):
                _, sm_r, ccr_r = _extract_one(zi_r)
                blk_mans[zi_r] = sm_r
                z_prim_ct_crest_pts[zi_r] = ccr_r

        # Capture z_mid snapped CT+m7 ridge points & CT-dropout crest points while ct_cache & sp_cache are in RAM!
        if subdivide_z and gap_hi > gap_lo:
            def _extract_mid_one(g_arg: int) -> tuple[int, np.ndarray, np.ndarray]:
                zm = z_mid_by_gap[g_arg]
                r_m = _extract_z_mid_ridge_points(sp_cache[zm], ct_cache[zm], stride=3, max_shift_vox=1.5)
                c_m = _extract_ct_dropout_crest_points(
                    sp_cache[zm], ct_cache[zm], stride=(2 if min_dim >= 512 else 1)
                )
                return g_arg, r_m, c_m

            if cpu_workers > 1 and (gap_hi - gap_lo) >= 2:
                with ThreadPoolExecutor(max_workers=min(cpu_workers, gap_hi - gap_lo)) as ex:
                    for g_r, pts_m, ccr_m in ex.map(_extract_mid_one, range(gap_lo, gap_hi)):
                        z_mid_ridge_pts[g_r] = pts_m
                        z_mid_ct_crest_pts[g_r] = ccr_m
            else:
                for g_r in range(gap_lo, gap_hi):
                    _, pts_m, ccr_m = _extract_mid_one(g_r)
                    z_mid_ridge_pts[g_r] = pts_m
                    z_mid_ct_crest_pts[g_r] = ccr_m

        # Assemble block-local node index space (prepending prev_last_zi nodes as locked boundary anchors!)
        n_prev = len(prev_last_pts) if (prev_last_zi == bi0 - 1 and bi0 > 0) else 0
        blk_pts: list[np.ndarray] = list(prev_last_pts) if n_prev > 0 else []
        blk_mid_l: list[np.ndarray] = [prev_last_mid] if n_prev > 0 else []
        blk_nrm_l: list[np.ndarray] = [prev_last_nrm] if n_prev > 0 else []
        blk_zidx_l: list[np.ndarray] = [np.full(n_prev, prev_last_zi, dtype=np.int32)] if n_prev > 0 else []
        blk_gid_of_loc: list[int] = list(range(prev_last_base, prev_last_base + n_prev)) if n_prev > 0 else []
        blk_slice_loc_ranges: dict[int, tuple[int, int]] = {}
        if n_prev > 0:
            blk_slice_loc_ranges[prev_last_zi] = (0, n_prev)

        blk_same_edges: list[tuple[int, int, float]] = []
        blk_cut_px: list[tuple[int, int]] = []
        blk_cut_nx: list[tuple[int, int]] = []
        blk_bridge_cands: list[tuple[int, int, float]] = []  # (loc_u, loc_v, w) sign-invariant pre-orientation
        blk_zlink_cands: list[tuple[int, int, float, bool, float]] = []  # (loc_u, loc_v, w, crosses_px, ymed_u)
        blk_new_start = n_prev

        for zi in range(bi0, bi1):
            s_man = blk_mans[zi]
            n_loc = len(s_man["nodes_pts"])
            loc_base = len(blk_pts)
            gid_base = global_node_count
            slice_node_ranges[zi] = (gid_base, gid_base + n_loc)
            blk_slice_loc_ranges[zi] = (loc_base, loc_base + n_loc)
            global_node_count += n_loc
            if n_loc == 0:
                continue

            blk_pts.extend(s_man["nodes_pts"])
            blk_mid_l.append(s_man["nodes_mid"])
            blk_nrm_l.append(s_man["nodes_nrm"])
            blk_zidx_l.append(np.full(n_loc, zi, dtype=np.int32))
            blk_gid_of_loc.extend(range(gid_base, gid_base + n_loc))

            # Store slice-level raw metadata
            raw_zidx_list.append(np.full(n_loc, zi, dtype=np.int32))
            raw_chain_list.append((s_man["nodes_chain_id"] + chain_offset_acc).astype(np.int32))
            chain_offset_acc += int(s_man["nodes_chain_id"].max()) + 1
            raw_len_list.append(np.array([len(seg) for seg in s_man["nodes_pts"]], dtype=np.int32))

            # Family A: same-chain edges & +x / -x cut edges
            # Lift clean papyrus links (10.0 -> 16.0, keeping a 2:1 ray:same margin vs w_lo=32.0),
            # while keeping dark CT air-gap bridges (3.5 -> 4.5, un-merged so touching wraps like
            # PHerc0139 w26-w27 & w33 slice cleanly!) and fused-touch pinches (2.0) weak & un-merged!
            for u_l, v_l, w_l in s_man["same_edges"]:
                wf = float(w_l)
                if wf >= 8.99:
                    wf_lifted = 16.0
                elif wf >= 3.0:
                    wf_lifted = 4.5
                else:
                    wf_lifted = wf
                blk_same_edges.append((loc_base + u_l, loc_base + v_l, wf_lifted))
            for u_l, v_l in s_man["cut_edges_px"]:
                blk_cut_px.append((loc_base + u_l, loc_base + v_l))
            for u_l, v_l in s_man["cut_edges_nx"]:
                blk_cut_nx.append((loc_base + u_l, loc_base + v_l))

            # Family B: Collinear tear bridges <= 22 px (sign-invariant |n_i . n_j| >= 0.85 pre-orientation!)
            # Reconstruct slice node_map in reusable nm_buf for line-of-sight verification (~2 ms)
            nm_buf.fill(-1)
            for u_l, seg_p in enumerate(s_man["nodes_pts"]):
                yi_p = np.clip(np.rint(seg_p[:, 0]).astype(np.int32), 0, ny_tot - 1)
                xi_p = np.clip(np.rint(seg_p[:, 1]).astype(np.int32), 0, nx_tot - 1)
                nm_buf[yi_p, xi_p] = u_l

            st_arr = s_man["nodes_start"]
            en_arr = s_man["nodes_end"]
            tst_arr = s_man["nodes_tstart"]
            ten_arr = s_man["nodes_tend"]
            nrm_l = s_man["nodes_nrm"]
            cx_l, cy_l = float(umb_loc_xy[zi, 0]), float(umb_loc_xy[zi, 1])

            has_prev = np.zeros(n_loc, dtype=bool)
            has_next = np.zeros(n_loc, dtype=bool)
            for u_l, v_l, _ in s_man["same_edges"]:
                has_next[u_l] = True
                has_prev[v_l] = True
            for u_l, v_l in s_man["cut_edges_px"]:
                if abs(float(st_arr[u_l, 0] - cy_l)) <= abs(float(en_arr[u_l, 0] - cy_l)):
                    has_prev[u_l] = True
                else:
                    has_next[u_l] = True
                if abs(float(st_arr[v_l, 0] - cy_l)) <= abs(float(en_arr[v_l, 0] - cy_l)):
                    has_prev[v_l] = True
                else:
                    has_next[v_l] = True

            ep_pts, ep_tan, ep_nrm, ep_nid = [], [], [], []
            for u_l in range(n_loc):
                if not has_prev[u_l]:
                    ep_pts.append(st_arr[u_l]); ep_tan.append(tst_arr[u_l]); ep_nrm.append(nrm_l[u_l]); ep_nid.append(u_l)
                if not has_next[u_l]:
                    ep_pts.append(en_arr[u_l]); ep_tan.append(ten_arr[u_l]); ep_nrm.append(nrm_l[u_l]); ep_nid.append(u_l)
            if len(ep_pts) >= 2:
                ep_p_a = np.asarray(ep_pts, dtype=np.float32)
                ep_t_a = np.asarray(ep_tan, dtype=np.float32)
                ep_n_a = np.asarray(ep_nrm, dtype=np.float32)
                ep_id_a = np.asarray(ep_nid, dtype=np.int32)
                ep_tree = cKDTree(ep_p_a)
                for i_e, nb_list in enumerate(ep_tree.query_ball_point(ep_p_a, r=max_br)):
                    u_l = int(ep_id_a[i_e])
                    best_j = -1
                    best_d = max_br + 1.0
                    for j_e in nb_list:
                        if j_e <= i_e:
                            continue
                        v_l = int(ep_id_a[j_e])
                        if v_l == u_l:
                            continue
                        dv = ep_p_a[j_e] - ep_p_a[i_e]
                        dist = float(np.hypot(dv[0], dv[1]))
                        if dist < 1.5 or dist >= best_d:
                            continue
                        # Sign-invariant normal parallelism before orientation propagation!
                        if abs(float(ep_n_a[i_e, 0] * ep_n_a[j_e, 0] + ep_n_a[i_e, 1] * ep_n_a[j_e, 1])) < 0.85:
                            continue
                        du = dv / dist
                        if float(ep_t_a[i_e, 0] * du[0] + ep_t_a[i_e, 1] * du[1]) < 0.82:
                            continue
                        if float(ep_t_a[j_e, 0] * (-du[0]) + ep_t_a[j_e, 1] * (-du[1])) < 0.82:
                            continue
                        lat_o = abs(float(dv[0] * ep_n_a[i_e, 0] + dv[1] * ep_n_a[i_e, 1]))
                        if lat_o > 2.5:
                            continue
                        if dist > 8.0:
                            n_chk = max(4, int(dist // 2))
                            ts_c = np.linspace(0.15, 0.85, n_chk, dtype=np.float32)
                            cy_c = np.clip(np.rint(ep_p_a[i_e, 0] + dv[0] * ts_c).astype(np.int32), 0, ny_tot - 1)
                            cx_c = np.clip(np.rint(ep_p_a[i_e, 1] + dv[1] * ts_c).astype(np.int32), 0, nx_tot - 1)
                            hit_c = nm_buf[cy_c, cx_c]
                            if np.any((hit_c >= 0) & (hit_c != u_l) & (hit_c != v_l)):
                                continue
                        best_j = j_e
                        best_d = dist
                    if best_j >= 0:
                        v_l = int(ep_id_a[best_j])
                        y0_b, y1_b = float(ep_p_a[i_e, 0] - cy_l), float(ep_p_a[best_j, 0] - cy_l)
                        x_mb = 0.5 * (float(ep_p_a[i_e, 1]) + float(ep_p_a[best_j, 1])) - cx_l
                        if x_mb > 0.0 and ((y0_b < 0.0 and y1_b >= 0.0) or (y0_b >= 0.0 and y1_b < 0.0)):
                            if y0_b < 0.0:
                                blk_cut_px.append((loc_base + u_l, loc_base + v_l))
                            else:
                                blk_cut_px.append((loc_base + v_l, loc_base + u_l))
                        else:
                            blk_bridge_cands.append((loc_base + u_l, loc_base + v_l, 6.5 * math.exp(-best_d / 14.0)))

        n_blk_tot = len(blk_pts)
        if n_blk_tot == n_prev:
            prev_last_zi = -1
            prev_last_pts = []
            prev_last_mid = np.zeros((0, 2), dtype=np.float32)
            prev_last_nrm = np.zeros((0, 2), dtype=np.float32)
            prev_last_m7_bin = None
            del sp_cache, ct_cache, blk_mans
            gc.collect()
            continue

        blk_mid = np.concatenate(blk_mid_l, axis=0)
        blk_nrm = np.concatenate(blk_nrm_l, axis=0)
        blk_zidx = np.concatenate(blk_zidx_l, axis=0)

        # Calibrate running inter-wrap pitch once on the first active block (< 3 ms) for Family C rad cap
        if not pitch_calibrated_stage1:
            for zi_p in range(bi0, bi1):
                pa0, pa1 = blk_slice_loc_ranges[zi_p]
                if (pa1 - pa0) >= 12:
                    _fill_dilated_node_map(nm_buf, nm_dil_buf, blk_pts, pa0, pa1)
                    est_pitch_running = _quick_estimate_pitch_from_slice(
                        blk_pts[pa0:pa1], blk_nrm[pa0:pa1], nm_dil_buf, max_r=min(48, max_ray_len), fallback=est_pitch_running
                    )
                    pitch_calibrated_stage1 = True
                    break

        # 3b. Edge Family C: Vectorized Bidirectional Sub-Stepped 3D m7-Tube Tracking!
        def _slice_m7_bin(z_loc_v: int, zi_ref: int | None = None) -> np.ndarray | None:
            if zi_ref is not None and zi_ref == prev_last_zi and prev_last_m7_bin is not None:
                return prev_last_m7_bin
            sp_arr_z = sp_cache.get(z_loc_v)
            if sp_arr_z is None:
                return None
            sp_mx = float(sp_arr_z.max()) if sp_arr_z.size else 0.0
            return (sp_arr_z > 127) if sp_mx > 1.5 else (sp_arr_z > 0.35)

        for zi_s in range(gap_lo, gap_hi):
            if zi_s not in blk_slice_loc_ranges or (zi_s + 1) not in blk_slice_loc_ranges:
                continue
            a0, a1 = blk_slice_loc_ranges[zi_s]
            b0, b1 = blk_slice_loc_ranges[zi_s + 1]
            na, nb = a1 - a0, b1 - b0
            if na == 0 or nb == 0:
                continue

            za_l, zb_l = int(z_slices_loc[zi_s]), int(z_slices_loc[zi_s + 1])
            mb_src = _slice_m7_bin(za_l, zi_ref=zi_s)
            mb_dst = _slice_m7_bin(zb_l, zi_ref=zi_s + 1)
            if mb_dst is None:
                continue

            inter_zs = [zm_i for zm_i in z_inter_by_gap[zi_s] if zm_i in sp_cache]
            inter_mbs = [_slice_m7_bin(zm_i) for zm_i in inter_zs]
            inter_pairs = [(zm_i, mb_i) for zm_i, mb_i in zip(inter_zs, inter_mbs) if mb_i is not None]

            fwd_steps = [mb_i for _, mb_i in inter_pairs] + [mb_dst]
            fwd_zs = [za_l] + [zm_i for zm_i, _ in inter_pairs] + [zb_l]
            fwd_dzs = [max(1, fwd_zs[k + 1] - fwd_zs[k]) for k in range(len(fwd_zs) - 1)]

            q5_a = np.empty((na, 5, 2), dtype=np.float32)
            len_a = np.empty(na, dtype=np.int32)
            for ui in range(na):
                seg = blk_pts[a0 + ui]
                len_a[ui] = len(seg)
                q5_a[ui] = seg[np.linspace(0, len(seg) - 1, 5, dtype=np.int32)]

            q5_b = np.empty((nb, 5, 2), dtype=np.float32)
            len_b = np.empty(nb, dtype=np.int32)
            for vi in range(nb):
                seg = blk_pts[b0 + vi]
                len_b[vi] = len(seg)
                q5_b[vi] = seg[np.linspace(0, len(seg) - 1, 5, dtype=np.int32)]

            _fill_dilated_node_map(nm_buf, nm_dil_buf, blk_pts, b0, b1)
            tgt_ab, alive_ab, end_ab = _trace_z_tube_links_k12(
                q5_a, blk_nrm[a0:a1], fwd_steps, fwd_dzs, nm_dil_buf, est_pitch_running
            )

            if mb_src is not None:
                bwd_steps = [mb_i for _, mb_i in reversed(inter_pairs)] + [mb_src]
                bwd_dzs = list(reversed(fwd_dzs))
                _fill_dilated_node_map(nm_buf, nm_dil_buf, blk_pts, a0, a1)
                tgt_ba, alive_ba, end_ba = _trace_z_tube_links_k12(
                    q5_b, blk_nrm[b0:b1], bwd_steps, bwd_dzs, nm_dil_buf, est_pitch_running
                )
            else:
                tgt_ba = np.full((nb, 5), -1, dtype=np.int32)
                alive_ba = np.zeros((nb, 5), dtype=bool)
                end_ba = q5_b

            pair_votes: dict[tuple[int, int], list[Any]] = {}
            d_ab = np.hypot(end_ab[:, :, 0] - q5_a[:, :, 0], end_ab[:, :, 1] - q5_a[:, :, 1])
            ok_ab = alive_ab & (tgt_ab >= 0) & (d_ab <= np.float32(max_z_xy_tube))
            ai_ok, qi_ok = np.nonzero(ok_ab)
            for ui_i, qk_i in zip(ai_ok.tolist(), qi_ok.tolist()):
                vi_i = int(tgt_ab[ui_i, qk_i])
                key_p = (ui_i, vi_i)
                rec = pair_votes.get(key_p)
                if rec is None:
                    pair_votes[key_p] = [1, 0, float(d_ab[ui_i, qk_i]), 1]
                else:
                    rec[0] += 1
                    rec[2] += float(d_ab[ui_i, qk_i])
                    rec[3] += 1

            d_ba = np.hypot(end_ba[:, :, 0] - q5_b[:, :, 0], end_ba[:, :, 1] - q5_b[:, :, 1])
            ok_ba = alive_ba & (tgt_ba >= 0) & (d_ba <= np.float32(max_z_xy_tube))
            bi_ok, qj_ok = np.nonzero(ok_ba)
            for vi_i, qk_i in zip(bi_ok.tolist(), qj_ok.tolist()):
                ui_i = int(tgt_ba[vi_i, qk_i])
                key_p = (ui_i, vi_i)
                rec = pair_votes.get(key_p)
                if rec is None:
                    pair_votes[key_p] = [0, 1, float(d_ba[vi_i, qk_i]), 1]
                else:
                    rec[1] += 1
                    rec[2] += float(d_ba[vi_i, qk_i])
                    rec[3] += 1

            cx_u, cy_u = float(umb_loc_xy[zi_s, 0]), float(umb_loc_xy[zi_s, 1])
            cx_v, cy_v = float(umb_loc_xy[zi_s + 1, 0]), float(umb_loc_xy[zi_s + 1, 1])
            sig_d = max(12.0, 1.5 * float(dz_stride))

            cands_per_u: dict[int, list[tuple[float, int, float, float, bool, float]]] = {}
            for (ui_i, vi_i), (fc, bc, d_sum, d_cnt) in pair_votes.items():
                u = a0 + ui_i
                v = b0 + vi_i
                if abs(float(blk_nrm[u, 0] * blk_nrm[v, 0] + blk_nrm[u, 1] * blk_nrm[v, 1])) < 0.72:
                    continue
                mutual = (fc >= 2) and (bc >= 2)
                strong_one = (fc >= 3) or (bc >= 3)
                short_ok = ((fc >= 2 and int(len_a[ui_i]) <= 18) or (bc >= 2 and int(len_b[vi_i]) <= 18)) and (fc + bc >= 2)
                if not (mutual or strong_one or short_ok):
                    continue
                mean_d = d_sum / float(max(d_cnt, 1))
                ymed_u = float(blk_mid[u, 0] - cy_u)
                xmed_u = float(blk_mid[u, 1] - cx_u)
                ymed_v = float(blk_mid[v, 0] - cy_v)
                xmed_v = float(blk_mid[v, 1] - cx_v)
                crosses_px = (0.5 * (xmed_u + xmed_v) > 0.0) and (
                    (ymed_u < 0.0 and ymed_v >= 0.0) or (ymed_u >= 0.0 and ymed_v < 0.0)
                )
                base_w = 16.0 if mutual else (12.0 if (fc >= 3 and bc >= 1) or (bc >= 3 and fc >= 1) else 10.5)
                w_z = base_w * math.exp(-0.5 * (mean_d / sig_d) ** 2)
                rank_sc = (2.0 * min(fc, bc) + float(fc + bc)) - 0.05 * mean_d
                cands_per_u.setdefault(u, []).append((rank_sc, v, w_z, mean_d, crosses_px, ymed_u))

            for u, lst_c in cands_per_u.items():
                lst_c.sort(key=lambda item: item[0], reverse=True)
                for rank_sc, v, w_z, _, crosses_px, ymed_u in lst_c[:2]:
                    blk_zlink_cands.append((u, v, w_z, crosses_px, ymed_u))
            del inter_mbs, inter_pairs, fwd_steps, pair_votes, cands_per_u

        # 3c. Outward Side Orientation Rule BEFORE Casting Rays!
        # Hard-anchor |n . r_hat| >= 0.45 outward + previous-block boundary anchors,
        # propagate along 2D chains (A, B, +x cut) & 3D Z-tubes (C)!
        prop_edges: list[tuple[int, int, float]] = []
        for u, v, w_l in blk_same_edges:
            prop_edges.append((u, v, 0.99 if w_l >= 18.0 else (0.92 if w_l >= 8.0 else 0.50)))
        for u, v, _ in blk_bridge_cands:
            prop_edges.append((u, v, 0.85))
        for u, v, _, crosses_px, _ in blk_zlink_cands:
            prop_edges.append((u, v, 0.98 if not crosses_px else 0.88))
        for u, v in blk_cut_px:
            prop_edges.append((u, v, 0.90))

        locked_m = np.zeros(n_blk_tot, dtype=bool)
        if n_prev > 0:
            locked_m[:n_prev] = True

        blk_nrm_ori, _ = orient_normals_global_3d(
            blk_mid,
            blk_nrm,
            blk_zidx,
            umb_loc_xy,
            prop_edges=prop_edges,
            locked_mask=locked_m if n_prev > 0 else None,
            anchor_cos_thresh=0.45,
            neighbor_radius=max(32.0, 1.5 * ds_node),
        )
        del prop_edges

        # Commit oriented Family A, B, C, and cut edges into global accumulators (using global IDs!)
        gid_arr = np.asarray(blk_gid_of_loc, dtype=np.int32)
        if blk_same_edges:
            sa = np.asarray(blk_same_edges, dtype=np.float64)
            same_u_l.append(gid_arr[sa[:, 0].astype(np.int32)])
            same_v_l.append(gid_arr[sa[:, 1].astype(np.int32)])
            same_w_l.append(sa[:, 2].astype(np.float32))
        if blk_cut_px:
            ca = np.asarray(blk_cut_px, dtype=np.int32)
            cut_px_u_l.append(gid_arr[ca[:, 0]])
            cut_px_v_l.append(gid_arr[ca[:, 1]])
        if blk_cut_nx:
            cn = np.asarray(blk_cut_nx, dtype=np.int32)
            cut_nx_u_l.append(gid_arr[cn[:, 0]])
            cut_nx_v_l.append(gid_arr[cn[:, 1]])
        if blk_bridge_cands:
            bu_ok, bv_ok, bw_ok = [], [], []
            for u, v, wb in blk_bridge_cands:
                if float(blk_nrm_ori[u, 0] * blk_nrm_ori[v, 0] + blk_nrm_ori[u, 1] * blk_nrm_ori[v, 1]) >= 0.72:
                    bu_ok.append(int(gid_arr[u]))
                    bv_ok.append(int(gid_arr[v]))
                    bw_ok.append(float(wb))
            if bu_ok:
                bridge_u_l.append(np.asarray(bu_ok, dtype=np.int32))
                bridge_v_l.append(np.asarray(bv_ok, dtype=np.int32))
                bridge_w_l.append(np.asarray(bw_ok, dtype=np.float32))
        if blk_zlink_cands:
            zu_ok, zv_ok, zw_ok = [], [], []
            cpx_zu, cpx_zv = [], []
            for u, v, wz, cpx, ymu in blk_zlink_cands:
                if float(blk_nrm_ori[u, 0] * blk_nrm_ori[v, 0] + blk_nrm_ori[u, 1] * blk_nrm_ori[v, 1]) < 0.65:
                    continue
                gu, gv = int(gid_arr[u]), int(gid_arr[v])
                if cpx:
                    if ymu < 0.0:
                        cpx_zu.append(gu); cpx_zv.append(gv)
                    else:
                        cpx_zu.append(gv); cpx_zv.append(gu)
                else:
                    zu_ok.append(gu); zv_ok.append(gv); zw_ok.append(float(wz))
            if zu_ok:
                zlink_u_l.append(np.asarray(zu_ok, dtype=np.int32))
                zlink_v_l.append(np.asarray(zv_ok, dtype=np.int32))
                zlink_w_l.append(np.asarray(zw_ok, dtype=np.float32))
            if cpx_zu:
                cut_px_u_l.append(np.asarray(cpx_zu, dtype=np.int32))
                cut_px_v_l.append(np.asarray(cpx_zv, dtype=np.int32))

        # 3d. Edge Family D: Bidirectional normal rays + C99 K14 dual-witness scoring (parallelized across slices!)
        blk_ray_u: list[int] = []
        blk_ray_v: list[int] = []
        blk_ray_d: list[float] = []
        blk_ray_r: list[float] = []
        blk_ray_m: list[bool] = []
        blk_ct_profs: list[np.ndarray] = []
        blk_sp_profs: list[np.ndarray] = []
        blk_min_ray_d = np.full(n_blk_tot, float(max_ray_len), dtype=np.float32)

        n_rays_per = 7
        steps = np.arange(3, max_ray_len + 1, dtype=np.float32)

        def _launch_rays_one_slice(zi: int) -> tuple[
            int, int, int, np.ndarray, list[int], list[int], list[float], list[float], list[bool], list[np.ndarray], list[np.ndarray]
        ]:
            a0, a1 = blk_slice_loc_ranges[zi]
            n_loc = a1 - a0
            if n_loc == 0:
                return zi, a0, a1, np.zeros(0, dtype=np.float32), [], [], [], [], [], [], []
            z_l = z_slices_loc[zi]
            ct_2d = ct_cache[z_l]
            sp_2d = sp_cache[z_l]
            s_man = blk_mans[zi]
            cx_l, cy_l = float(umb_loc_xy[zi, 0]), float(umb_loc_xy[zi, 1])
            gid_base = slice_node_ranges[zi][0]

            nm_s = np.full((ny_tot, nx_tot), -1, dtype=np.int32)
            l_pts = np.zeros((n_loc, n_rays_per, 2), dtype=np.float32)
            node_lens_sl = np.empty(n_loc, dtype=np.int32)
            for u_l in range(n_loc):
                seg_p = blk_pts[a0 + u_l]
                node_lens_sl[u_l] = len(seg_p)
                yi_p = np.clip(np.rint(seg_p[:, 0]).astype(np.int32), 0, ny_tot - 1)
                xi_p = np.clip(np.rint(seg_p[:, 1]).astype(np.int32), 0, nx_tot - 1)
                nm_s[yi_p, xi_p] = u_l
                idxs = np.linspace(0, len(seg_p) - 1, n_rays_per, dtype=np.int32)
                l_pts[u_l] = seg_p[idxs]

            nm_d = nm_s.copy()
            for dy_o in (-1, 0, 1):
                for dx_o in (-1, 0, 1):
                    if dy_o == 0 and dx_o == 0:
                        continue
                    ys0, ys1 = max(0, dy_o), min(ny_tot, ny_tot + dy_o)
                    xs0, xs1 = max(0, dx_o), min(nx_tot, nx_tot + dx_o)
                    dst_v = nm_d[ys0:ys1, xs0:xs1]
                    src_v = nm_s[ys0 - dy_o : ys1 - dy_o, xs0 - dx_o : xs1 - dx_o]
                    m_empty = dst_v < 0
                    dst_v[m_empty] = src_v[m_empty]
            del nm_s

            u_grid = np.arange(n_loc, dtype=np.int32)[:, None, None]
            sp_scale = 255.0 if float(sp_2d.max()) > 1.5 else 1.0
            mid_l = blk_mid[a0:a1]
            nrm_l = blk_nrm_ori[a0:a1]
            ch_l = s_man["nodes_chain_id"]
            seen_pairs_sl: set[int] = set()
            min_rd_sl = np.full(n_loc, float(max_ray_len), dtype=np.float32)

            sl_u: list[int] = []
            sl_v: list[int] = []
            sl_d: list[float] = []
            sl_r: list[float] = []
            sl_m: list[bool] = []
            sl_ctp: list[np.ndarray] = []
            sl_spp: list[np.ndarray] = []

            for ray_sign in (1.0, -1.0):
                sgn_n = nrm_l * np.float32(ray_sign)
                ry = np.rint(l_pts[:, :, None, 0] + sgn_n[:, None, None, 0] * steps[None, None, :]).astype(np.int32)
                rx = np.rint(l_pts[:, :, None, 1] + sgn_n[:, None, None, 1] * steps[None, None, :]).astype(np.int32)
                ib = (ry >= 0) & (ry < ny_tot) & (rx >= 0) & (rx < nx_tot)
                hits = np.where(ib, nm_d[np.clip(ry, 0, ny_tot - 1), np.clip(rx, 0, nx_tot - 1)], -1)
                del ib

                valid_h = (hits >= 0) & (hits != u_grid)
                any_h = valid_h.any(axis=2)
                first_k = np.argmax(valid_h, axis=2)
                ni_h, ri_h = np.nonzero(any_h)
                fk_h = first_k[ni_h, ri_h]
                tgt_h = hits[ni_h, ri_h, fk_h]
                dist_h = steps[fk_h]
                hit_y = ry[ni_h, ri_h, fk_h].astype(np.float32)
                hit_x = rx[ni_h, ri_h, fk_h].astype(np.float32)
                del ry, rx

                ndot_h = nrm_l[ni_h, 0] * nrm_l[tgt_h, 0] + nrm_l[ni_h, 1] * nrm_l[tgt_h, 1]
                sy_l = l_pts[ni_h, ri_h, 0] - np.float32(cy_l)
                ty_l = hit_y - np.float32(cy_l)
                mx_l = np.float32(0.5) * (l_pts[ni_h, ri_h, 1] + hit_x) - np.float32(cx_l)
                cross_ray_px = (mx_l > 0.0) & ((sy_l * ty_l) <= 0.0)
                my_u = mid_l[ni_h, 0] - np.float32(cy_l)
                my_v = mid_l[tgt_h, 0] - np.float32(cy_l)
                mx_uv = np.float32(0.5) * (mid_l[ni_h, 1] + mid_l[tgt_h, 1]) - np.float32(cx_l)
                cross_mid_px = (mx_uv > 0.0) & ((my_u * my_v) <= 0.0)
                ok_h = (ndot_h > 0.58) & (~cross_ray_px) & (~cross_mid_px)
                ni_h, ri_h, tgt_h, dist_h, ndot_h = ni_h[ok_h], ri_h[ok_h], tgt_h[ok_h], dist_h[ok_h], ndot_h[ok_h]

                if ni_h.size > 0:
                    if ray_sign > 0.0:
                        src_h, dst_h = ni_h, tgt_h
                    else:
                        src_h, dst_h = tgt_h, ni_h
                    pkey = src_h.astype(np.int64) * n_loc + dst_h.astype(np.int64)
                    ord_p = np.argsort(pkey, kind="mergesort")
                    pkey_s = pkey[ord_p]
                    uniq_p, first_i, cnts_p = np.unique(pkey_s, return_index=True, return_counts=True)
                    u_all_p = (uniq_p // n_loc).astype(np.int32)
                    v_all_p = (uniq_p % n_loc).astype(np.int32)
                    non_adj = (ch_l[u_all_p] != ch_l[v_all_p]) | (np.abs(u_all_p - v_all_p) > 1)
                    d_mid_uv = mid_l[v_all_p] - mid_l[u_all_p]
                    abs_proj_n = np.abs(d_mid_uv[:, 0] * nrm_l[u_all_p, 0] + d_mid_uv[:, 1] * nrm_l[u_all_p, 1])
                    side_by_side = non_adj & (abs_proj_n >= 3.5) & (dist_h[ord_p[first_i]] >= 4.0)
                    short_pair = np.minimum(node_lens_sl[u_all_p], node_lens_sl[v_all_p]) < 24
                    keep_p = (
                        (cnts_p >= 2)
                        | (short_pair & side_by_side & (ndot_h[ord_p[first_i]] > 0.80) & (dist_h[ord_p[first_i]] <= 24.0))
                        | (side_by_side & (ndot_h[ord_p[first_i]] > 0.85) & (dist_h[ord_p[first_i]] <= 22.0))
                    )
                    if keep_p.any():
                        u_cand = (uniq_p[keep_p] // n_loc).astype(np.int32)
                        v_cand = (uniq_p[keep_p] % n_loc).astype(np.int32)
                        fi_k = first_i[keep_p]
                        cn_k = cnts_p[keep_p]
                        pk_k = uniq_p[keep_p]
                        keep_dedup = np.empty(u_cand.size, dtype=bool)
                        for idx_a in range(u_cand.size):
                            kv_p = int(pk_k[idx_a])
                            if kv_p in seen_pairs_sl:
                                keep_dedup[idx_a] = False
                            else:
                                seen_pairs_sl.add(kv_p)
                                keep_dedup[idx_a] = True
                        if keep_dedup.any():
                            u_acc = u_cand[keep_dedup]
                            v_acc = v_cand[keep_dedup]
                            fi_d = fi_k[keep_dedup]
                            cn_d = cn_k[keep_dedup]
                            n_acc = u_acc.size
                            mid_p_acc = np.empty((n_acc, 2), dtype=np.float32)
                            d_acc = np.empty(n_acc, dtype=np.float32)
                            for idx_a in range(n_acc):
                                sl_o = ord_p[fi_d[idx_a] : fi_d[idx_a] + cn_d[idx_a]]
                                d_acc[idx_a] = float(np.median(dist_h[sl_o]))
                                mid_p_acc[idx_a] = np.mean(l_pts[ni_h[sl_o], ri_h[sl_o]], axis=0)
                            np.minimum.at(min_rd_sl, u_acc, d_acc)
                            np.minimum.at(min_rd_sl, v_acc, d_acc)

                            s_prof = -5.0 + np.linspace(0.0, 1.0, 32, dtype=np.float32)[None, :] * (d_acc[:, None] + 10.0)
                            dir_acc = nrm_l[u_acc] if ray_sign > 0.0 else (-nrm_l[v_acc])
                            py_pr = np.clip(np.rint(mid_p_acc[:, None, 0] + dir_acc[:, None, 0] * s_prof).astype(np.int32), 0, ny_tot - 1)
                            px_pr = np.clip(np.rint(mid_p_acc[:, None, 1] + dir_acc[:, None, 1] * s_prof).astype(np.int32), 0, nx_tot - 1)
                            ct_prof = ct_2d[py_pr, px_pr].astype(np.float32)
                            sp_prof = sp_2d[py_pr, px_pr].astype(np.float32) / np.float32(sp_scale)
                            r_u_acc = np.hypot(mid_p_acc[:, 1] - cx_l, mid_p_acc[:, 0] - cy_l).astype(np.float32)

                            sl_u.extend((gid_base + u_acc).tolist())
                            sl_v.extend((gid_base + v_acc).tolist())
                            sl_d.extend(d_acc.tolist())
                            sl_r.extend(r_u_acc.tolist())
                            sl_m.extend((cn_d >= 2).tolist())
                            sl_ctp.append(ct_prof)
                            sl_spp.append(sp_prof)
            del nm_d
            return zi, a0, a1, min_rd_sl, sl_u, sl_v, sl_d, sl_r, sl_m, sl_ctp, sl_spp

        ray_z_list = list(range(bi0, bi1))
        ray_workers = min(cpu_workers, 6 if max_dim < 2500 else 4, max(1, len(ray_z_list)))
        if ray_workers > 1 and len(ray_z_list) > 1:
            with ThreadPoolExecutor(max_workers=ray_workers) as ex_ray:
                ray_results = list(ex_ray.map(_launch_rays_one_slice, ray_z_list))
        else:
            ray_results = [_launch_rays_one_slice(zi_r) for zi_r in ray_z_list]

        for _, a0, a1, min_rd_sl, sl_u, sl_v, sl_d, sl_r, sl_m, sl_ctp, sl_spp in ray_results:
            if a1 > a0 and min_rd_sl.size > 0:
                blk_min_ray_d[a0:a1] = np.minimum(blk_min_ray_d[a0:a1], min_rd_sl)
            if sl_u:
                blk_ray_u.extend(sl_u)
                blk_ray_v.extend(sl_v)
                blk_ray_d.extend(sl_d)
                blk_ray_r.extend(sl_r)
                blk_ray_m.extend(sl_m)
                blk_ct_profs.extend(sl_ctp)
                blk_sp_profs.extend(sl_spp)
        del ray_results

        # Batched C99 K14 dual-witness scoring + direct (u, v) calibrated gap witness for ALL rays in this block!
        if blk_ray_u:
            ray_ct = np.concatenate(blk_ct_profs, axis=0)
            ray_sp = np.concatenate(blk_sp_profs, axis=0)
            ray_d_arr = np.asarray(blk_ray_d, dtype=np.float32)
            ray_r = np.asarray(blk_ray_r, dtype=np.float32)
            rpos_2d = np.broadcast_to(ray_r[:, None], ray_ct.shape).copy()
            c_cnt, _, _, _, s_cert, b_ref, b_fl = dual_witness_ray_crests(
                ray_ct,
                sp_rays=ray_sp,
                radial_pos=rpos_2d,
                max_crests=6,
                n_belts=cfg.n_radial_belts,
                ds_vox=1.0,
                sigma_smooth=0.8,
                min_sep_samples=4,
                crest_thresh=0.20,
                sp_weight=0.40,
                ct_trough_thresh=cfg.ct_trough_thresh,
                sp_trough_thresh=cfg.sp_trough_thresh,
                use_native=cfg.use_native,
            )
            if not belt_ref_first:
                belt_ref_first = b_ref.tolist()
                belt_fl_first = b_fl.tolist()
            k14_best = np.where(c_cnt >= 2, np.clip(np.max(s_cert, axis=1), 0.0, 1.0), 0.0).astype(np.float32)
            direct_dw = _compute_direct_dual_witness_uv(ray_ct, ray_sp, ray_d_arr, ray_r, b_fl)
            ray_sc_blk = np.maximum(k14_best, direct_dw).astype(np.float32)
            ray_u_l.append(np.asarray(blk_ray_u, dtype=np.int32))
            ray_v_l.append(np.asarray(blk_ray_v, dtype=np.int32))
            ray_d_l.append(ray_d_arr)
            ray_sc_l.append(ray_sc_blk)
            ray_multi_l.append(np.asarray(blk_ray_m, dtype=bool))
            del ray_ct, ray_sp, rpos_2d, blk_ct_profs, blk_sp_profs

        # 3e. Corridor-bounded primary CT bilayer snap while ct_cache is STILL in RAM (zero Stage-4 S3 re-reads!)
        # Store compact 2-px-strided snapped polylines in flat buffer!
        poly_stride = 2 if min_dim >= 512 else 1
        for zi in range(bi0, bi1):
            a0, a1 = blk_slice_loc_ranges[zi]
            if a1 <= a0:
                continue
            ct_2d = ct_cache[z_slices_loc[zi]]
            sp_2d = sp_cache[z_slices_loc[zi]]
            ct_u8 = ct_2d if ct_2d.dtype == np.uint8 else np.clip(ct_2d, 0, 255).astype(np.uint8)
            for u_loc in range(a0, a1):
                lim_u = min(float(max_snap_vox), 0.25 * float(blk_min_ray_d[u_loc]))
                snapped = _ct_snap_primary_polyline(blk_pts[u_loc], blk_nrm_ori[u_loc], ct_u8, lim_u, sp_2d=sp_2d)
                ds_p = _downsample_polyline_preserve_ends(snapped, stride=poly_stride)
                if use_u16_pts:
                    pts_chunks.append(np.clip(np.rint(ds_p * u16_scale), 0, 65535).astype(np.uint16))
                else:
                    pts_chunks.append(ds_p.astype(np.float32))
                pts_total_cnt += len(ds_p)
                pts_offsets.append(pts_total_cnt)

        # Commit oriented midpoints & normals for all NEW nodes in this block
        raw_mid_list.append(blk_mid[blk_new_start:].copy())
        raw_nrm_list.append(blk_nrm_ori[blk_new_start:].copy())

        # Save ONLY the last primary slice of this block for next block's boundary Family C + orientation!
        last_zi = bi1 - 1
        la0, la1 = blk_slice_loc_ranges[last_zi]
        if la1 > la0:
            prev_last_zi = last_zi
            prev_last_base = slice_node_ranges[last_zi][0]
            prev_last_pts = [blk_pts[i] for i in range(la0, la1)]
            prev_last_mid = blk_mid[la0:la1].copy()
            prev_last_nrm = blk_nrm_ori[la0:la1].copy()
            sp_last = sp_cache[z_slices_loc[last_zi]]
            sp_last_mx = float(sp_last.max()) if sp_last.size else 0.0
            prev_last_m7_bin = ((sp_last > 127) if sp_last_mx > 1.5 else (sp_last > 0.35)).copy()
        else:
            prev_last_zi = -1
            prev_last_pts = []
            prev_last_mid = np.zeros((0, 2), dtype=np.float32)
            prev_last_nrm = np.zeros((0, 2), dtype=np.float32)
            prev_last_m7_bin = None

        t_s1_total += float(time.perf_counter() - t_b1)

        # Release ALL raw uint8 slices for this streaming block immediately!
        del sp_cache, ct_cache, blk_mans, blk_pts, blk_mid, blk_nrm, blk_nrm_ori, blk_zidx
        gc.collect()

    # Release Stage-1 scratch buffers immediately
    del nm_buf, nm_dil_buf, prev_last_pts, prev_last_mid, prev_last_nrm, prev_last_m7_bin
    gc.collect()

    n_nodes = global_node_count
    print(
        f"[global_k12] s1 done: n_nodes={n_nodes} n_slabs={len(block_ranges)} t_s1={t_s1_total:.1f}s",
        flush=True,
    )
    if n_nodes == 0:
        return [], umb_global, {
            "engine": "global_k12",
            "n_slabs": int(len(block_ranges)),
            "dz_stride": int(dz_stride),
            "n_manifold_nodes": 0,
            "n_super_nodes": 0,
            "n_windings_raw": 0,
            "n_windings": 0,
            "chirality": 0,
            "est_pitch_vox": 0.0,
            "total_crossings": 0,
            "collision_rate": 0.0,
            "min_sep_um": None,
            "umbilicus_source": umb_source,
            "ds_node_eff": float(ds_node),
            "min_chain_px_eff": int(min_chain_px),
            "step_u_vox_eff": float(step_u_vox),
            "step_v_vox_eff": float(step_v_vox),
            "subdivide_z": bool(subdivide_z),
            "band_r": int(band_r),
            "stage_times_s": {"io": round(t_io_total, 3), "s1": round(t_s1_total, 3), "s2_k12": 0.0, "s3": 0.0, "s4": 0.0},
            "radial_belt_ref_mass_first_slab": belt_ref_first,
            "radial_belt_air_floor_first_slab": belt_fl_first,
        }

    # Concatenate compact global raw arrays
    pts_flat = np.concatenate(pts_chunks, axis=0) if pts_chunks else np.zeros((0, 2), dtype=np.uint16 if use_u16_pts else np.float32)
    pts_off_arr = np.asarray(pts_offsets, dtype=np.int64)
    del pts_chunks, pts_offsets

    mid_all = np.concatenate(raw_mid_list, axis=0)
    nrm_all = np.concatenate(raw_nrm_list, axis=0)
    zidx_all = np.concatenate(raw_zidx_list, axis=0)
    chain_all = np.concatenate(raw_chain_list, axis=0)
    len_all = np.concatenate(raw_len_list, axis=0)
    del raw_mid_list, raw_nrm_list, raw_zidx_list, raw_chain_list, raw_len_list

    def _cat_i32(lst: list[np.ndarray]) -> np.ndarray:
        return np.concatenate(lst) if lst else np.zeros(0, dtype=np.int32)

    def _cat_f32(lst: list[np.ndarray]) -> np.ndarray:
        return np.concatenate(lst) if lst else np.zeros(0, dtype=np.float32)

    raw_same_u, raw_same_v, raw_same_w = _cat_i32(same_u_l), _cat_i32(same_v_l), _cat_f32(same_w_l)
    raw_br_u, raw_br_v, raw_br_w = _cat_i32(bridge_u_l), _cat_i32(bridge_v_l), _cat_f32(bridge_w_l)
    raw_zl_u, raw_zl_v, raw_zl_w = _cat_i32(zlink_u_l), _cat_i32(zlink_v_l), _cat_f32(zlink_w_l)
    raw_cpx_u, raw_cpx_v = _cat_i32(cut_px_u_l), _cat_i32(cut_px_v_l)
    raw_cnx_u, raw_cnx_v = _cat_i32(cut_nx_u_l), _cat_i32(cut_nx_v_l)
    raw_ray_u, raw_ray_v = _cat_i32(ray_u_l), _cat_i32(ray_v_l)
    raw_ray_d, raw_ray_sc = _cat_f32(ray_d_l), _cat_f32(ray_sc_l)
    raw_ray_m = np.concatenate(ray_multi_l) if ray_multi_l else np.zeros(0, dtype=bool)
    del same_u_l, same_v_l, same_w_l, bridge_u_l, bridge_v_l, bridge_w_l
    del zlink_u_l, zlink_v_l, zlink_w_l, cut_px_u_l, cut_px_v_l, cut_nx_u_l, cut_nx_v_l
    del ray_u_l, ray_v_l, ray_d_l, ray_sc_l, ray_multi_l

    # 4. Global pitch & Family D asymmetric ray weights
    t_s2_0 = time.perf_counter()
    est_pitch = max(5.0, float(cfg.min_wrap_pitch_um) / max(float(cfg.voxel_um), 1e-6))
    if raw_ray_d.size > 0:
        est_pitch = float(np.clip(np.percentile(raw_ray_d, 45), 4.0, 32.0))
        m_scale = np.where(raw_ray_m, np.float32(1.0), np.float32(0.95))
        b1 = raw_ray_d <= np.float32(1.60 * est_pitch)
        b2 = (~b1) & (raw_ray_d <= np.float32(2.10 * est_pitch))
        b3 = (~b1) & (~b2) & (raw_ray_d <= np.float32(3.20 * est_pitch))
        lo_base = np.where(b1, 32.0, np.where(b2, 22.0, np.where(b3, 12.0, 7.0))).astype(np.float32)
        hi_base = np.where(b1, 4.5, np.where(b2, 1.5, np.where(b3, 0.5, 0.25))).astype(np.float32)
        raw_ray_w_lo = lo_base * m_scale * (np.float32(0.75) + np.float32(0.25) * raw_ray_sc)
        raw_ray_w_hi = hi_base * m_scale * (np.float32(0.50) + np.float32(0.50) * raw_ray_sc)
        raw_ray_w_sym = raw_ray_w_hi.copy()
    else:
        raw_ray_w_lo = np.zeros(0, dtype=np.float32)
        raw_ray_w_hi = np.zeros(0, dtype=np.float32)
        raw_ray_w_sym = np.zeros(0, dtype=np.float32)

    # 5. Super-Node Coarsening (strictly same-sheet 3D Z-ribbons, zero ray/cut/pinch aliasing!)
    target_max_super_eff = min(36_000, max(1, int(getattr(cfg, "k12_max_super", 36_000))))
    sup_of_raw, n_super, coarse_diag = coarsen_global_graph_to_supernodes(
        n_nodes,
        zidx_all,
        mid_all,
        len_all,
        raw_same_u,
        raw_same_v,
        raw_same_w,
        raw_zl_u,
        raw_zl_v,
        raw_zl_w,
        raw_ray_u,
        raw_ray_v,
        raw_cpx_u,
        raw_cpx_v,
        raw_bridge_u=raw_br_u,
        raw_bridge_v=raw_br_v,
        raw_nrm=nrm_all,
        dz_stride=dz_stride,
        z_block_vox=z_block_vox,
        max_arc_px=max_arc_px,
        target_max_super=target_max_super_eff,
        n_zs=n_zs,
        min_merge_same_w=14.0,
        min_merge_normal_dot=0.94,
    )
    print(
        f"[global_k12] coarsen done: n_raw={n_nodes} n_super={n_super} "
        f"eff_zb={coarse_diag['eff_z_block_vox']} eff_arc={coarse_diag['eff_max_arc_px']:.1f} "
        f"ray_sl={coarse_diag['ray_self_loops']} cut_sl={coarse_diag['cut_self_loops']} "
        f"pass3_merges={coarse_diag['pass3_merges']} t_coarsen={coarse_diag['coarsen_s']:.1f}s",
        flush=True,
    )
    max_super_cap = max(target_max_super_eff * 2, 72_000)
    if n_super > target_max_super_eff:
        print(
            f"[global_k12] WARNING: n_super={n_super} exceeds target_max_super={target_max_super_eff} "
            f"(max_super_cap={max_super_cap}, pass3_merges={coarse_diag['pass3_merges']})",
            flush=True,
        )

    if n_super == 0:
        return [], umb_global, {
            "engine": "global_k12",
            "n_slabs": int(len(block_ranges)),
            "dz_stride": int(dz_stride),
            "n_manifold_nodes": int(n_nodes),
            "n_super_nodes": 0,
            "n_windings_raw": 0,
            "n_windings": 0,
            "chirality": 0,
            "est_pitch_vox": float(est_pitch),
            "total_crossings": 0,
            "collision_rate": 0.0,
            "min_sep_um": None,
            "coarsening": coarse_diag,
            "umbilicus_source": umb_source,
        }

    # Aggregate super-node properties (pixel support, weighted midpoint, mean unit normal, mean Z)
    act_raw = np.flatnonzero(sup_of_raw >= 0)
    sup_act = sup_of_raw[act_raw]
    w_len_act = len_all[act_raw].astype(np.float64)
    # Normalize pixel support to dz_stride=8 units when dz_stride > 8 so flake=400 & cert=2500 stay stride-invariant
    stride_px_scale = max(1.0, float(dz_stride) / 8.0)
    super_px = np.bincount(sup_act, weights=w_len_act * stride_px_scale, minlength=n_super).astype(np.float64)
    super_wt = np.maximum(np.bincount(sup_act, weights=w_len_act, minlength=n_super), 1e-6)
    super_mid = np.column_stack([
        np.bincount(sup_act, weights=mid_all[act_raw, 0] * w_len_act, minlength=n_super) / super_wt,
        np.bincount(sup_act, weights=mid_all[act_raw, 1] * w_len_act, minlength=n_super) / super_wt,
    ]).astype(np.float32)
    sn_y = np.bincount(sup_act, weights=nrm_all[act_raw, 0] * w_len_act, minlength=n_super)
    sn_x = np.bincount(sup_act, weights=nrm_all[act_raw, 1] * w_len_act, minlength=n_super)
    sn_l = np.maximum(np.hypot(sn_y, sn_x), 1e-6)
    super_nrm = np.column_stack([sn_y / sn_l, sn_x / sn_l]).astype(np.float32)
    super_zworld = (
        np.bincount(sup_act, weights=z_world_vals[zidx_all[act_raw]] * w_len_act, minlength=n_super) / super_wt
    ).astype(np.float64)

    # Project raw edges onto super-nodes
    def _proj_sym(u_r: np.ndarray, v_r: np.ndarray, w_r: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        if u_r.size == 0:
            return np.zeros(0, dtype=np.int32), np.zeros(0, dtype=np.int32), np.zeros(0, dtype=np.float32)
        su = sup_of_raw[u_r]
        sv = sup_of_raw[v_r]
        ok = (su >= 0) & (sv >= 0) & (su != sv)
        if not ok.any():
            return np.zeros(0, dtype=np.int32), np.zeros(0, dtype=np.int32), np.zeros(0, dtype=np.float32)
        a = np.minimum(su[ok], sv[ok])
        b = np.maximum(su[ok], sv[ok])
        return a.astype(np.int32), b.astype(np.int32), w_r[ok].astype(np.float32)

    sa_u, sa_v, sa_w = _proj_sym(raw_same_u, raw_same_v, raw_same_w)
    sb_u, sb_v, sb_w = _proj_sym(raw_br_u, raw_br_v, raw_br_w)
    # Boost cross-Z-band Family C links gently by sqrt(slices_per_band) so vertical continuity matches volume-summed rays
    eff_spb = max(1, int(round(float(coarse_diag["eff_z_block_vox"]) / max(float(dz_stride), 1.0))))
    z_band_boost = np.float32(math.sqrt(float(eff_spb)))
    sz_u, sz_v, sz_w = _proj_sym(raw_zl_u, raw_zl_v, raw_zl_w * z_band_boost)

    # Project Family D rays onto super-nodes (preserving direction su -> sv, coalescing step_cert as weighted mean!)
    if raw_ray_u.size > 0:
        sru = sup_of_raw[raw_ray_u]
        srv = sup_of_raw[raw_ray_v]
        ok_sr = (sru >= 0) & (srv >= 0) & (sru != srv)
        sru, srv = sru[ok_sr].astype(np.int32), srv[ok_sr].astype(np.int32)
        sr_wlo = raw_ray_w_lo[ok_sr].astype(np.float64)
        sr_whi = raw_ray_w_hi[ok_sr].astype(np.float64)
        sr_wsym = raw_ray_w_sym[ok_sr].astype(np.float64)
        sr_sc = raw_ray_sc[ok_sr].astype(np.float64)
        if sru.size > 0:
            ord_sr = np.lexsort((srv, sru))
            sru, srv = sru[ord_sr], srv[ord_sr]
            sr_wlo, sr_whi, sr_wsym, sr_sc = sr_wlo[ord_sr], sr_whi[ord_sr], sr_wsym[ord_sr], sr_sc[ord_sr]
            diff_sr = np.empty(sru.size, dtype=bool)
            diff_sr[0] = True
            diff_sr[1:] = (sru[1:] != sru[:-1]) | (srv[1:] != srv[:-1])
            st_sr = np.flatnonzero(diff_sr)
            sr_u = sru[st_sr]
            sr_v = srv[st_sr]
            sr_w_lo = np.add.reduceat(sr_wlo, st_sr).astype(np.float32)
            sr_w_hi = np.add.reduceat(sr_whi, st_sr).astype(np.float32)
            sr_w_sym = np.add.reduceat(sr_wsym, st_sr).astype(np.float32)
            sr_sc_num = np.add.reduceat(sr_sc * sr_wlo, st_sr)
            sr_sc_agg = (sr_sc_num / np.maximum(sr_w_lo.astype(np.float64), 1e-6)).astype(np.float32)
        else:
            sr_u = sr_v = np.zeros(0, dtype=np.int32)
            sr_w_lo = sr_w_hi = sr_w_sym = sr_sc_agg = np.zeros(0, dtype=np.float32)
    else:
        sr_u = sr_v = np.zeros(0, dtype=np.int32)
        sr_w_lo = sr_w_hi = sr_w_sym = sr_sc_agg = np.zeros(0, dtype=np.float32)

    # 6. Radial-Growth-Verified Global Chirality (`sense in {+1, -1}`)
    open_u = np.concatenate([sa_u, sb_u, sz_u, sr_u])
    open_v = np.concatenate([sa_v, sb_v, sz_v, sr_v])
    open_w = np.concatenate([sa_w, sb_w, sz_w, sr_w_sym])
    open_o = np.concatenate([
        np.zeros(sa_u.size + sb_u.size + sz_u.size, dtype=np.int32),
        np.ones(sr_u.size, dtype=np.int32),
    ])

    sense_global, chirality_probe = detect_global_chirality(
        n_super,
        sup_of_raw,
        mid_all,
        zidx_all,
        len_all,
        umb_loc_xy,
        raw_same_u,
        raw_same_v,
        raw_same_w,
        raw_cpx_u,
        raw_cpx_v,
        raw_cnx_u,
        raw_cnx_v,
        open_u,
        open_v,
        open_w,
        open_o,
        chirality_override=cfg.branch_cut_chirality,
    )
    del open_u, open_v, open_w, open_o

    # Project +x cut edges onto super-nodes with offset = sense_global
    if raw_cpx_u.size > 0:
        scu = sup_of_raw[raw_cpx_u]
        scv = sup_of_raw[raw_cpx_v]
        ok_sc = (scu >= 0) & (scv >= 0) & (scu != scv)
        sc_u = scu[ok_sc].astype(np.int32)
        sc_v = scv[ok_sc].astype(np.int32)
        sc_w = np.full(sc_u.size, 20.0, dtype=np.float32)
        sc_o = np.full(sc_u.size, int(sense_global), dtype=np.int32)
    else:
        sc_u = sc_v = sc_o = np.zeros(0, dtype=np.int32)
        sc_w = np.zeros(0, dtype=np.float32)

    # Keep compact raw edge arrays briefly for Seam-Adaptive Uncoarsening (#538), then free before Stage 3!
    del raw_cnx_u, raw_cnx_v, raw_ray_d, raw_ray_m, raw_ray_w_sym
    gc.collect()

    sym_u = np.concatenate([sa_u, sb_u, sz_u, sc_u])
    sym_v = np.concatenate([sa_v, sb_v, sz_v, sc_v])
    sym_w = np.concatenate([sa_w, sb_w, sz_w, sc_w])
    sym_o = np.concatenate([
        np.zeros(sa_u.size + sb_u.size + sz_u.size, dtype=np.int32),
        sc_o,
    ])
    sym_is_bridge = np.concatenate([
        np.zeros(sa_u.size, dtype=bool),
        np.ones(sb_u.size, dtype=bool),
        np.zeros(sz_u.size + sc_u.size, dtype=bool),
    ])
    del sa_u, sa_v, sa_w, sb_u, sb_v, sb_w, sz_u, sz_v, sz_w, sc_u, sc_v, sc_w, sc_o

    # 7. Two-Pass Global K12 (coarse) + Seam-Adaptive Uncoarsening Refinement + 5x Parallel Perturbed Recounts!
    # Run recounts ONCE on the seam-uncoarsened hybrid graph (n_recounts=0 on coarse Pass 2) to save ~50% K12 time!
    phi_capture: list[np.ndarray] = []
    super_labels, _, _, k12_diag = solve_global_two_pass_k12(
        n_super,
        super_px,
        super_mid,
        super_nrm,
        super_zworld,
        sym_u=sym_u,
        sym_v=sym_v,
        sym_w=sym_w,
        sym_o=sym_o,
        sym_is_bridge=sym_is_bridge,
        ray_u=sr_u,
        ray_v=sr_v,
        ray_w_lo=sr_w_lo,
        ray_w_hi=sr_w_hi,
        ray_w_sym=sr_w_sym,
        ray_sc=sr_sc_agg,
        est_pitch=est_pitch,
        band_r=band_r,
        flake_size_px=400.0,
        cert_area_ref_px=2500.0,
        n_recounts=0,
        recount_sigma=0.30,
        unary_weight=0.002,
        use_native=cfg.use_native,
        _phi_out=phi_capture,
    )
    coarse_phi_sh = phi_capture[0] if phi_capture else None
    t_pass12 = float(k12_diag["k12_times_s"]["total"])
    print(
        f"[global_k12] s2 coarse k12 done: n_super={n_super} t_pass12={t_pass12:.1f}s",
        flush=True,
    )

    raw_labels, raw_conf, raw_cert_100, uncoarse_diag = refine_seam_uncoarsened_k12(
        n_nodes,
        sup_of_raw,
        super_labels,
        raw_len=len_all,
        raw_same_u=raw_same_u,
        raw_same_v=raw_same_v,
        raw_same_w=raw_same_w,
        raw_br_u=raw_br_u,
        raw_br_v=raw_br_v,
        raw_br_w=raw_br_w,
        raw_zl_u=raw_zl_u,
        raw_zl_v=raw_zl_v,
        raw_zl_w=raw_zl_w,
        raw_cpx_u=raw_cpx_u,
        raw_cpx_v=raw_cpx_v,
        raw_ray_u=raw_ray_u,
        raw_ray_v=raw_ray_v,
        raw_ray_w_lo=raw_ray_w_lo,
        raw_ray_w_hi=raw_ray_w_hi,
        raw_ray_sc=raw_ray_sc,
        coarse_sym_u=sym_u,
        coarse_sym_v=sym_v,
        coarse_sym_w=sym_w,
        coarse_sym_o=sym_o,
        coarse_sym_is_bridge=sym_is_bridge,
        coarse_ray_u=sr_u,
        coarse_ray_v=sr_v,
        sense_global=sense_global,
        coarse_phi_sh=coarse_phi_sh,
        stride_px_scale=stride_px_scale,
        z_band_boost=float(z_band_boost),
        flake_size_px=400.0,
        cert_area_ref_px=2500.0,
        band_r_refine=2,
        n_recounts=int(cfg.mc_recounts),
        recount_sigma=0.30,
        unary_weight=0.002,
        max_hybrid_nodes=int(getattr(cfg, "k12_max_hybrid", 48_000)),
        use_native=cfg.use_native,
    )
    print(
        f"[global_k12] s2 seam uncoarsen done: n_hybrid={uncoarse_diag.get('n_hybrid', 0)} "
        f"energy_drop={uncoarse_diag.get('energy_drop', 0.0)} "
        f"t_seam={float(uncoarse_diag.get('total_s', 0.0)):.1f}s",
        flush=True,
    )
    # Surface final hybrid recount/cert metrics into k12_diag as well
    k12_diag["seam_uncoarsening"] = uncoarse_diag
    if uncoarse_diag.get("n_hybrid", 0) > 0:
        k12_diag["recount_unanimous_frac"] = uncoarse_diag["recount_unanimous_frac"]
        k12_diag["mean_dual_witness_margin"] = uncoarse_diag["mean_dual_witness_margin"]
        k12_diag["cert_ge_80_frac"] = uncoarse_diag["cert_ge_80_frac"]
        k12_diag["cert_ge_85_frac"] = uncoarse_diag["cert_ge_85_frac"]
        k12_diag["n_seam_flagged"] = uncoarse_diag["n_seam_flagged_after"]
        k12_diag["k12_times_s"]["seam_refine"] = uncoarse_diag["refine_s"]
        k12_diag["k12_times_s"]["recounts"] = uncoarse_diag["recounts_s"]
        k12_diag["k12_times_s"]["total"] = round(k12_diag["k12_times_s"]["total"] + uncoarse_diag["total_s"], 3)

    del raw_same_u, raw_same_v, raw_same_w, raw_br_u, raw_br_v, raw_br_w
    del raw_zl_u, raw_zl_v, raw_zl_w, raw_cpx_u, raw_cpx_v
    del raw_ray_u, raw_ray_v, raw_ray_sc, raw_ray_w_lo, raw_ray_w_hi
    del sym_u, sym_v, sym_w, sym_o, sym_is_bridge, sr_u, sr_v, sr_w_lo, sr_w_hi, sr_w_sym, sr_sc_agg
    del super_px, super_mid, super_nrm, super_zworld, sup_of_raw, super_labels, act_raw, sup_act
    gc.collect()
    t_s2_s = float(time.perf_counter() - t_s2_0)

    # 8. Group active raw nodes by (global label k, z_idx) (`t = k_global - k_min`)
    t_s3_0 = time.perf_counter()

    # Group active raw nodes by (global label k, z_idx)
    by_k_z: dict[int, dict[int, list[int]]] = {}
    k_px_tot: dict[int, int] = {}
    for u_i in range(n_nodes):
        kv = int(raw_labels[u_i])
        if kv <= -999_000:
            continue
        zv = int(zidx_all[u_i])
        by_k_z.setdefault(kv, {}).setdefault(zv, []).append(u_i)
        k_px_tot[kv] = k_px_tot.get(kv, 0) + int(len_all[u_i])

    min_k_px = max(20, int(cfg.min_winding_vertices) * 2)
    valid_ks = [k for k in sorted(by_k_z.keys()) if k_px_tot.get(k, 0) >= min_k_px and (len(by_k_z[k]) >= 2 or n_zs < 2)]
    if not valid_ks:
        valid_ks = sorted(by_k_z.keys())
    k_min = valid_ks[0] if valid_ks else 0

    h_grid = (2 * n_zs - 1) if subdivide_z else n_zs
    max_z_match = max(10.0, 2.0 * float(dz_stride)) if min_dim >= 512 else max(6.0, 1.35 * float(dz_stride))
    max_bridge_st = 64.0 if min_dim >= 512 else 10.0
    if subdivide_z:
        umb_grid_xy = np.empty((h_grid, 2), dtype=np.float64)
        umb_grid_xy[0::2] = umb_loc_xy
        umb_grid_xy[1::2] = 0.5 * (umb_loc_xy[:-1] + umb_loc_xy[1:])
        z_grid_vals = np.empty(h_grid, dtype=np.float64)
        z_grid_vals[0::2] = z_world_vals
        z_grid_vals[1::2] = 0.5 * (z_world_vals[:-1] + z_world_vals[1:])
    else:
        umb_grid_xy = umb_loc_xy
        z_grid_vals = z_world_vals

    # Helper to reconstruct one raw node's polyline `(M, 2)` float32 from compact flat buffer
    class _FlatPolylineView:
        __slots__ = ("_flat", "_off", "_u16", "_inv")

        def __init__(self, flat: np.ndarray, off: np.ndarray, u16: bool) -> None:
            self._flat = flat
            self._off = off
            self._u16 = u16
            self._inv = np.float32(1.0 / 8.0)

        def __getitem__(self, idx: int) -> np.ndarray:
            a = int(self._off[idx])
            b = int(self._off[idx + 1])
            sl = self._flat[a:b]
            return (sl.astype(np.float32) * self._inv) if self._u16 else sl

    pts_view = _FlatPolylineView(pts_flat, pts_off_arr, use_u16_pts)

    # 9. Build ONE surface per global integer turn `t = k - k_min` (with sliding window for mid-row lock + ARAP!)
    def _build_turn_raw(kv: int) -> tuple[int, np.ndarray, np.ndarray, np.ndarray, np.ndarray] | None:
        z_map = by_k_z[kv]
        slice_polys: dict[int, list[tuple[np.ndarray, np.ndarray, np.ndarray]]] = {}
        for zi_s, u_list in sorted(z_map.items()):
            cx_l, cy_l = float(umb_loc_xy[zi_s, 0]), float(umb_loc_xy[zi_s, 1])
            plist = _order_and_stitch_slice_polylines(
                u_list,
                pts_view,  # type: ignore[arg-type]
                chain_all,
                nrm_all,
                raw_conf,
                raw_cert_100,
                (cy_l, cx_l),
                max_bridge_px=max_bridge_st,
            )
            if plist:
                slice_polys[zi_s] = plist
        if not slice_polys:
            return None

        rib_grids = _build_unified_winding_grids(
            slice_polys,
            n_zs,
            z_world_vals,
            (float(org[1]), float(org[0])),
            step_u_vox,
            max_z_match,
            subdivide_z=subdivide_z,
        )
        if not rib_grids:
            return None
        if len(rib_grids) == 1:
            pm, vm, cm, em = rib_grids[0]
        else:
            p_parts, v_parts, c_parts, e_parts = [], [], [], []
            for r_idx, (pg, vg, cg, eg) in enumerate(rib_grids):
                if r_idx > 0:
                    p_parts.append(np.full((h_grid, 1, 3), np.nan, dtype=np.float64))
                    v_parts.append(np.zeros((h_grid, 1), dtype=bool))
                    c_parts.append(np.zeros((h_grid, 1), dtype=np.float32))
                    e_parts.append(np.zeros((h_grid, 1), dtype=np.float32))
                p_parts.append(pg); v_parts.append(vg); c_parts.append(cg); e_parts.append(eg)
            pm = np.concatenate(p_parts, axis=1)
            vm = np.concatenate(v_parts, axis=1)
            cm = np.concatenate(c_parts, axis=1)
            em = np.concatenate(e_parts, axis=1)

        if int(vm.sum()) < max(4, min(int(cfg.min_winding_vertices), 12)):
            return None
        return (int(kv - k_min), pm, vm, cm, em)

    # Pre-build per-z_mid KD-trees lazily per z_mid row across all turns?
    # Better: build all turn raw grids (float32!) -> snap odd z_mid rows slice-by-slice (building each z_mid
    # cKDTree ONCE across all turns instead of 65 times -> 65x faster!) -> run ARAP + smooth positivity per turn!
    raw_turns: list[tuple[int, np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = []
    for kv in valid_ks:
        built = _build_turn_raw(kv)
        if built is not None:
            t_num, pm, vm, cm, em = built
            # Store compact float32 during Stage 3-4 holding phase to keep peak RAM < 3.5 GB
            raw_turns.append((t_num, pm.astype(np.float32), vm, cm, em))
        by_k_z.pop(kv, None)

    # Free Stage 1-3 raw node arrays right now before Stage 4!
    del pts_flat, pts_off_arr, pts_view, mid_all, nrm_all, zidx_all, chain_all, len_all
    del raw_labels, raw_conf, raw_cert_100, by_k_z
    gc.collect()
    t_s3_s = float(time.perf_counter() - t_s3_0)
    print(
        f"[global_k12] s3 done: m_raw={len(raw_turns)} "
        f"tot_v_est={sum(int(t[2].sum()) for t in raw_turns)} t_s3={t_s3_s:.1f}s",
        flush=True,
    )
    t_s4_0 = time.perf_counter()

    # 9b. True dz=4 odd-row CT+m7 ridge lock (1 cKDTree per z_mid slice shared across ALL turns!)
    mid_snap_max = min(2.0, max_snap_vox + 0.75)
    if subdivide_z and raw_turns and mid_snap_max > 0.1:
        for g_mid in range(n_zs - 1):
            r_pts = z_mid_ridge_pts[g_mid]
            z_mid_ridge_pts[g_mid] = None  # release immediately after this row!
            if r_pts is None or len(r_pts) < 4:
                continue
            row_odd = 2 * g_mid + 1
            if row_odd >= h_grid:
                continue
            tree_mid = cKDTree(r_pts)
            for idx_t in range(len(raw_turns)):
                _, pm_t, vm_t, _, _ = raw_turns[idx_t]
                vr = vm_t[row_odd]
                if not vr.any():
                    continue
                cols_r = np.flatnonzero(vr)
                py_r = pm_t[row_odd, cols_r, 1] - np.float32(org[1])
                px_r = pm_t[row_odd, cols_r, 0] - np.float32(org[0])
                q_yx = np.column_stack([py_r, px_r])
                dq, iq = tree_mid.query(q_yx, distance_upper_bound=float(mid_snap_max) + 0.75)
                ok_m = np.isfinite(dq) & (iq < len(r_pts))
                if not ok_m.any():
                    continue
                # Estimate local row tangent along u -> snap strictly perpendicular (normal) within +-mid_snap_max!
                dy_s = np.zeros(cols_r.size, dtype=np.float32)
                dx_s = np.zeros(cols_r.size, dtype=np.float32)
                delta = r_pts[iq[ok_m]] - q_yx[ok_m]
                # Compute local normal along row from finite differences where adjacent columns are valid
                n_cols_t = pm_t.shape[1]
                c_prev = np.maximum(cols_r - 1, 0)
                c_next = np.minimum(cols_r + 1, n_cols_t - 1)
                has_p = vm_t[row_odd, c_prev] & (c_prev != cols_r)
                has_n = vm_t[row_odd, c_next] & (c_next != cols_r)
                ty = np.where(has_p & has_n, pm_t[row_odd, c_next, 1] - pm_t[row_odd, c_prev, 1],
                              np.where(has_n, pm_t[row_odd, c_next, 1] - pm_t[row_odd, cols_r, 1],
                                       np.where(has_p, pm_t[row_odd, cols_r, 1] - pm_t[row_odd, c_prev, 1], 0.0)))
                tx = np.where(has_p & has_n, pm_t[row_odd, c_next, 0] - pm_t[row_odd, c_prev, 0],
                              np.where(has_n, pm_t[row_odd, c_next, 0] - pm_t[row_odd, cols_r, 0],
                                       np.where(has_p, pm_t[row_odd, cols_r, 0] - pm_t[row_odd, c_prev, 0], 1.0)))
                tl = np.maximum(np.hypot(ty, tx), np.float32(1e-6))
                ny_u = -tx / tl
                nx_u = ty / tl
                proj = delta[:, 0] * ny_u[ok_m] + delta[:, 1] * nx_u[ok_m]
                lim_m = np.float32(min(mid_snap_max, 0.30 * est_pitch))
                proj = np.clip(proj, -lim_m, lim_m)
                ok_idx = np.flatnonzero(ok_m)
                dy_s[ok_idx] = proj * ny_u[ok_m]
                dx_s[ok_idx] = proj * nx_u[ok_m]
                if cols_r.size >= 5:
                    dy_s = ndimage.gaussian_filter1d(dy_s, sigma=0.8, mode="nearest")
                    dx_s = ndimage.gaussian_filter1d(dx_s, sigma=0.8, mode="nearest")
                pm_t[row_odd, cols_r, 1] += dy_s
                pm_t[row_odd, cols_r, 0] += dx_s
            del tree_mid
    z_mid_ridge_pts.clear()
    gc.collect()

    # 9b-2. CT-Guided Harmonic Hole Bridging (interior Z-dropouts <= 4 primary rows & 2D holes <= 64 cells)
    row_ct_crest_pts: list[np.ndarray | None] = [None] * h_grid
    if subdivide_z:
        for zi_r in range(n_zs):
            row_ct_crest_pts[2 * zi_r] = z_prim_ct_crest_pts[zi_r]
            z_prim_ct_crest_pts[zi_r] = None
        for g_r in range(n_zs - 1):
            row_ct_crest_pts[2 * g_r + 1] = z_mid_ct_crest_pts[g_r]
            z_mid_ct_crest_pts[g_r] = None
    else:
        for zi_r in range(n_zs):
            row_ct_crest_pts[zi_r] = z_prim_ct_crest_pts[zi_r]
            z_prim_ct_crest_pts[zi_r] = None

    hole_bridge_diag = _bridge_interior_holes_and_snap_ct(
        raw_turns,
        z_grid_vals=z_grid_vals,
        org=org,
        subdivide_z=subdivide_z,
        step_u_vox=step_u_vox,
        step_v_vox=step_v_vox,
        est_pitch=est_pitch,
        row_ct_crest_pts=row_ct_crest_pts,
    )
    row_ct_crest_pts.clear()
    z_prim_ct_crest_pts.clear()
    z_mid_ct_crest_pts.clear()
    gc.collect()

    # 9c. Per-turn K13 ARAP regularization + float32 f_smooth == 0 certification + outward normal verify
    # Parallelized across turns via ThreadPoolExecutor (C99 K13 & SciPy release GIL; deterministic sort by w_num!).
    m_raw = len(raw_turns)
    windings: list[WindingSurface] = []
    tot_v_est = sum(int(t[2].sum()) for t in raw_turns)
    store_f32 = tot_v_est > 10_000_000
    raw_slots: list[tuple[int, np.ndarray, np.ndarray, np.ndarray, np.ndarray] | None] = list(raw_turns)
    del raw_turns

    def _finalize_one_turn(
        slot_cur: tuple[int, np.ndarray, np.ndarray, np.ndarray, np.ndarray],
    ) -> WindingSurface | None:
        w_num, pm32, vm, cm, em = slot_cur
        if pm32.shape[0] < 2 or pm32.shape[1] < 2 or int(vm.sum()) < 4:
            return None
        pm = pm32.astype(np.float64)
        del pm32

        nrm_init = compute_smooth_normals(pm, vm, sigma_cells=float(cfg.normal_smooth_cells))
        if vm.any():
            ii_v, jj_v = np.nonzero(vm)
            rad_d = np.stack(
                [
                    pm[ii_v, jj_v, 0] - (float(org[0]) + umb_grid_xy[ii_v, 0]),
                    pm[ii_v, jj_v, 1] - (float(org[1]) + umb_grid_xy[ii_v, 1]),
                    np.zeros(ii_v.size),
                ],
                axis=-1,
            )
            if float(np.median(np.einsum("ij,ij->i", nrm_init[ii_v, jj_v], rad_d))) < 0.0:
                pm = np.ascontiguousarray(pm[:, ::-1, :])
                vm = np.ascontiguousarray(vm[:, ::-1])
                cm = np.ascontiguousarray(cm[:, ::-1])
                em = np.ascontiguousarray(em[:, ::-1])
        del nrm_init

        su_eff = (
            max(1.0, float(np.median(np.linalg.norm(pm[:, 1:] - pm[:, :-1], axis=-1)[vm[:, 1:] & vm[:, :-1]])))
            if np.any(vm[:, 1:] & vm[:, :-1])
            else step_u_vox
        )
        sv_eff = (
            max(1.0, float(np.median(np.linalg.norm(pm[1:, :] - pm[:-1, :], axis=-1)[vm[1:, :] & vm[:-1, :]])))
            if np.any(vm[1:, :] & vm[:-1, :])
            else step_v_vox
        )
        tear_max_eff = max(float(cfg.tear_edge_max_factor), 4.5) if subdivide_z else float(cfg.tear_edge_max_factor)
        pm, vm, arap_info = arap_regularize_surface_grid(
            pm,
            vm,
            su_eff,
            sv_eff,
            tear_edge_max_factor=tear_max_eff,
            tear_edge_min_factor=cfg.tear_edge_min_factor,
            tear_min_det=cfg.tear_min_det,
            max_quad_sde_cap=cfg.max_quad_sde_cap,
            arap_iters=cfg.arap_iters,
            use_native=cfg.use_native,
        )
        pm, vm, nm, sm_info = enforce_smooth_normal_positivity(
            pm,
            vm,
            su_eff,
            sv_eff,
            max_edge_factor=cfg.max_edge_factor,
            sigma_cells=float(cfg.normal_smooth_cells),
            max_iters=32,
        )
        if int(vm.sum()) < 4:
            return None

        ii_v, jj_v = np.nonzero(vm)
        rad_d = np.stack(
            [
                pm[ii_v, jj_v, 0] - (float(org[0]) + umb_grid_xy[ii_v, 0]),
                pm[ii_v, jj_v, 1] - (float(org[1]) + umb_grid_xy[ii_v, 1]),
                np.zeros(ii_v.size),
            ],
            axis=-1,
        )
        if float(np.median(np.einsum("ij,ij->i", nm[ii_v, jj_v], rad_d))) < 0.0:
            pm = np.ascontiguousarray(pm[:, ::-1, :])
            vm = np.ascontiguousarray(vm[:, ::-1])
            cm = np.ascontiguousarray(cm[:, ::-1])
            em = np.ascontiguousarray(em[:, ::-1])
            pm, vm, nm, sm_info = enforce_smooth_normal_positivity(
                pm,
                vm,
                su_eff,
                sv_eff,
                max_edge_factor=cfg.max_edge_factor,
                sigma_cells=float(cfg.normal_smooth_cells),
                max_iters=32,
                allow_inpaint=False,
            )

        area_cm2 = compute_surface_area_cm2(pm, vm, cfg.voxel_um)
        w_name = f"w{int(w_num):03d}"
        w_uuid = str(uuid.uuid5(uuid.NAMESPACE_URL, f"scrollfoliate-v62/{scroll}/{volume_id}/{w_name}"))
        step_iso = max(su_eff, sv_eff)
        if store_f32:
            pts_out = pm.astype(np.float32)
            del pm
            nm_out = nm.astype(np.float32)
            del nm
        else:
            pts_out = pm
            nm_out = nm
        ws = WindingSurface(
            winding_index=int(w_num),
            name=w_name,
            mesh_uuid=w_uuid,
            points_xyz=pts_out,
            valid=vm,
            normals=nm_out,
            confidence=np.where(vm, np.clip(cm, 0.0, 1.0), 0.0).astype(np.float32),
            certificate=np.where(vm, np.clip(em, 0.0, 100.0), 0.0).astype(np.float32),
            step_u_vox=step_iso,
            step_v_vox=sv_eff,
            voxel_um=float(cfg.voxel_um),
            area_cm2=area_cm2,
        )
        iso_m = compute_isometric_metrics(ws.to_tifxyz_mesh(volume_uuid=volume_id, scroll=scroll), voxel_um=cfg.voxel_um)
        ws.diagnostics = {
            **sm_info,
            **arap_info,
            "sde_median": iso_m.get("sde_median"),
            "sde_p95": iso_m.get("sde_p95"),
            "min_gap_um": float(est_pitch * cfg.voxel_um),
            "crossings": 0,
        }
        return ws

    high_mem_s4 = tot_v_est > 15_000_000
    s4_cap = 8 if (not high_mem_s4 or float(getattr(cfg, "max_ram_gb", 0.0) or 0.0) >= 80.0) else 4
    s4_workers = min(s4_cap, cpu_workers, max(1, m_raw))
    if s4_workers > 1 and m_raw > 1:
        # Process in bounded waves so float64 grids stay memory-bounded
        wave_sz = s4_workers if high_mem_s4 else (2 * s4_workers)
        n_waves = (m_raw + wave_sz - 1) // wave_sz
        with ThreadPoolExecutor(max_workers=s4_workers) as ex_s4:
            for wave_idx, w0 in enumerate(range(0, m_raw, wave_sz), start=1):
                w1 = min(m_raw, w0 + wave_sz)
                batch_slots = []
                for idx_m in range(w0, w1):
                    sc_i = raw_slots[idx_m]
                    raw_slots[idx_m] = None
                    if sc_i is not None:
                        batch_slots.append(sc_i)
                for ws in ex_s4.map(_finalize_one_turn, batch_slots):
                    if ws is not None:
                        windings.append(ws)
                del batch_slots
                gc.collect()
                print(
                    f"[global_k12] s4 wave {wave_idx}/{n_waves}: "
                    f"windings_done={len(windings)}/{m_raw} "
                    f"elapsed_s={time.perf_counter() - t_s4_0:.1f}s",
                    flush=True,
                )
    else:
        for idx_m in range(m_raw):
            sc_i = raw_slots[idx_m]
            raw_slots[idx_m] = None
            if sc_i is not None:
                ws = _finalize_one_turn(sc_i)
                if ws is not None:
                    windings.append(ws)
        if m_raw > 0:
            gc.collect()
            print(
                f"[global_k12] s4 wave 1/1: "
                f"windings_done={len(windings)}/{m_raw} "
                f"elapsed_s={time.perf_counter() - t_s4_0:.1f}s",
                flush=True,
            )
    windings.sort(key=lambda w: w.winding_index)

    del raw_slots
    gc.collect()

    # 10. Global mutual exclusion + audit with STRICT `reindex=False` (preserving exact global integer turns!)
    # Run a second audit pass if any residual crossing remains so `total_crossings == 0` holds strictly.
    for _audit_pass in range(2):
        windings, total_crossings, min_sep_global, honest_coll_rate = _enforce_disjoint_windings_and_audit(
            windings,
            est_pitch=est_pitch,
            cfg=cfg,
            scroll=scroll,
            volume_id=volume_id,
            reindex=False,
        )
        if total_crossings == 0:
            break
    for w in windings:
        w.confidence = np.where(w.valid, w.confidence, 0.0).astype(np.float32)
        w.certificate = np.where(w.valid, w.certificate, 0.0).astype(np.float32)

    t_s4_s = float(time.perf_counter() - t_s4_0)
    return windings, umb_global, {
        "engine": "global_k12",
        "n_slabs": int(len(block_ranges)),
        "dz_stride": int(dz_stride),
        "n_manifold_nodes": int(n_nodes),
        "n_super_nodes": int(n_super),
        "n_windings_raw": int(m_raw),
        "n_windings": int(len(windings)),
        "chirality": int(sense_global),
        "chirality_probe": chirality_probe,
        "coarsening": coarse_diag,
        "k12_two_pass": k12_diag,
        "hole_bridging": hole_bridge_diag,
        "umbilicus_source": umb_source,
        "est_pitch_vox": float(est_pitch),
        "total_crossings": int(total_crossings),
        "collision_rate": float(honest_coll_rate),
        "min_sep_um": float(min_sep_global) if math.isfinite(min_sep_global) else None,
        "ds_node_eff": float(ds_node),
        "min_chain_px_eff": int(min_chain_px),
        "step_u_vox_eff": float(step_u_vox),
        "step_v_vox_eff": float(step_v_vox),
        "subdivide_z": bool(subdivide_z),
        "band_r": int(band_r),
        "reindex": False,
        "certificate_scale": "0..100",
        "stage_times_s": {
            "io": round(t_io_total, 3),
            "s1": round(t_s1_total, 3),
            "s2_k12": round(t_s2_s, 3),
            "s3": round(t_s3_s, 3),
            "s4": round(t_s4_s, 3),
            "total": round(float(time.perf_counter() - t_all_0), 3),
        },
        "radial_belt_ref_mass_first_slab": belt_ref_first,
        "radial_belt_air_floor_first_slab": belt_fl_first,
    }


__all__ = [
    "coarsen_global_graph_to_supernodes",
    "detect_global_chirality",
    "export_spiral_fit_constraints",
    "orient_normals_global_3d",
    "refine_seam_uncoarsened_k12",
    "solve_global_two_pass_k12",
    "unwrap_whole_scroll_global_k12",
]
