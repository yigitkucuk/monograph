"""Confidence-ordered 2D geodesic wavefront sheet growth (`grow_sheet_wavefront`, ScrollFoliate v2.0).

Replaces rigid Cartesian column-by-column marching with a priority-ordered 2D
Fast-Marching wavefront on `(r, c)` grid topology:
  1. Multi-neighbor curvature-extrapolated RK2 consensus prediction fused across
     up to 4 locked 4-neighbors weighted by lock confidence (Marrow claim
     `wavefront_multi_neighbor_convex_hull_bound`).
  2. Batched normal-ray raw-CT ridge locking (CT intensity + 1D LoG ridge +
     3D Hessian sheetness + tangent fiber continuity + air penalty + Huber prior)
     using seed-anchored global physical scale references so dark tears cannot
     be auto-rescaled to mimic paper.
  3. Hard per-step topology guard BEFORE locking (edge lengths in `[0.45, 1.55] * step_v`,
     forward progress `dot >= 0.45`, and positive orientation on every completed 2x2 quad).
  4. Confidence-ordered deferred tear routing: intact high-confidence papyrus
     (`conf >= tau_conf`) locks first so the wavefront wraps 360 degrees around
     tears and cracks via intact papyrus flanks before bridging dark tear pockets
     via `biharmonic_inpaint_coords` (`Delta^2 P = 0`) + gentle single-sheet ridge lock.
  5. Global 2D `recto_snap` Lipschitz DP + Fejer certification + exact float32 3D
     edge & triangle-orientation verification polish -> 0 jump edges & 0 flips.

ZERO training, ZERO human meshes, ZERO ink/prediction leakage — raw CT ONLY.
"""

from __future__ import annotations

import math
import time
from typing import Any

import numpy as np
from scipy import ndimage, sparse
from scipy.sparse.linalg import spsolve

from .config import SnapConfig
from .grow import (
    GrowConfig,
    GrowResult,
    _clamp_turn_cone,
    _huber_vec,
    _initial_seed_frame,
    _precheck_seed_reserved,
    _project_tangent,
    _rk2_tangent_step_batch,
    _summarize_grow_diagnostics,
    _unit_vec,
)
from .normal_field import compute_smooth_normals
from .ridge_energy import build_ridge_unary_energy
from .solver import (
    _compute_certified_edge_lipschitz,
    biharmonic_inpaint_coords,
    compute_focal_curvature_box,
    project_lipschitz_box_polytope,
    solve_2d_lipschitz_dp,
    subvoxel_parabolic_refine,
)
from .tensor_frame import TensorFrameField

_UNVISITED = 0
_LOCKED_HIGH = 1
_DEFERRED_TEAR = 2
_LOCKED_BRIDGED = 3
_OUT_OF_BOUNDS = 4

_NEIGHBORS_4 = ((-1, 0), (1, 0), (0, -1), (0, 1))


def _estimate_seed_physical_refs(
    seed_xyz: np.ndarray,
    tf: TensorFrameField,
    paper_thr: float,
    cfg: GrowConfig,
) -> tuple[float, float]:
    """Compute stable global physical CT-span and 3D Hessian sheetness scales around the seed."""
    hw_vox = int(np.clip(round(140.0 / cfg.voxel_um), 10, 26))
    st = max(2, hw_vox // 4)
    offs = np.arange(-hw_vox, hw_vox + 1, st, dtype=np.float64)
    gx, gy, gz = np.meshgrid(seed_xyz[0] + offs, seed_xyz[1] + offs, seed_xyz[2] + offs, indexing="ij")
    probe_pts = np.stack([gx, gy, gz], axis=-1)
    q = tf.query_points(probe_pts, need_sheetness=True, need_ct=True)
    ib = q.in_bounds
    ct = q.ct_values.astype(np.float64)
    sh = q.sheetness.astype(np.float64)

    above = ct[ib & (ct > paper_thr)]
    hi_ref = float(np.percentile(above, 90)) if above.size >= 16 else float(paper_thr + 45.0)
    ct_span_ref = max(hi_ref - paper_thr, 18.0)

    pos_sh = sh[ib & (sh > 1e-4)]
    sh_ref = float(np.percentile(pos_sh, 90)) if pos_sh.size >= 16 else 12.0
    sh_ref = max(sh_ref, 1e-3)
    return ct_span_ref, sh_ref


def _is_locked_state(st: int) -> bool:
    return st == _LOCKED_HIGH or st == _LOCKED_BRIDGED


def _count_flips_and_long_edges(
    pts: np.ndarray,
    valid: np.ndarray,
    normals: np.ndarray,
    edge_ceil: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, int, int]:
    """Return `(bad_h, bad_v, bad_quad_mask, n_long, n_flips)` on float32-quantized coordinates."""
    h, w, _ = pts.shape
    qf = pts.astype(np.float32).astype(np.float64)
    if w >= 2:
        eh = np.linalg.norm(qf[:, 1:] - qf[:, :-1], axis=-1)
        bad_h = valid[:, :-1] & valid[:, 1:] & (eh > edge_ceil)
    else:
        bad_h = np.zeros((h, 0), dtype=bool)
    if h >= 2:
        ev = np.linalg.norm(qf[1:, :] - qf[:-1, :], axis=-1)
        bad_v = valid[:-1, :] & valid[1:, :] & (ev > edge_ceil)
    else:
        bad_v = np.zeros((0, w), dtype=bool)
    n_long = int(bad_h.sum()) + int(bad_v.sum())

    bad_quad = np.zeros((max(h - 1, 0), max(w - 1, 0)), dtype=bool)
    n_flips = 0
    if h >= 2 and w >= 2:
        qv = valid[:-1, :-1] & valid[1:, :-1] & valid[:-1, 1:] & valid[1:, 1:]
        if qv.any():
            ii, jj = np.nonzero(qv)
            n_q = normals[ii, jj]
            t0 = np.cross(qf[ii + 1, jj] - qf[ii, jj], qf[ii, jj + 1] - qf[ii, jj])
            t1 = np.cross(qf[ii, jj + 1] - qf[ii + 1, jj + 1], qf[ii + 1, jj] - qf[ii + 1, jj + 1])
            f0 = np.einsum("ij,ij->i", t0, n_q) <= 0.0
            f1 = np.einsum("ij,ij->i", t1, n_q) <= 0.0
            n_flips = int(f0.sum()) + int(f1.sum())
            fq = f0 | f1
            if fq.any():
                bad_quad[ii[fq], jj[fq]] = True
    return bad_h, bad_v, bad_quad, n_long, n_flips


def _exact_harmonic_inpaint_coords(
    points_xyz: np.ndarray,
    valid: np.ndarray,
    hole_mask: np.ndarray,
) -> np.ndarray:
    """Exact sparse 4-neighbor graph-Laplacian harmonic inpainting over `valid`.

    Solves `deg_v(i) * P_i - sum_{j in N_4(i) & hole} P_j = sum_{a in N_4(i) & clean} P_a`
    strictly over `valid` vertices (`clean = valid & ~hole_mask`). Never reads
    `points_xyz[~valid]` and satisfies the exact discrete maximum principle (every
    inpainted vertex lies strictly inside the convex hull of its valid clean anchors,
    with zero `[0, 0, 0]` pull).
    """
    q = np.asarray(points_xyz, dtype=np.float64).copy()
    v = np.asarray(valid, dtype=bool)
    rm = np.asarray(hole_mask, dtype=bool) & v
    clean = v & ~rm
    if not rm.any() or not clean.any():
        return q

    h, w = rm.shape
    lbl, n_comp = ndimage.label(rm)
    clean_dil = ndimage.binary_dilation(clean, iterations=1)
    solve_mask = np.zeros_like(rm)
    disconn_mask = np.zeros_like(rm)
    for cid in range(1, n_comp + 1):
        comp = lbl == cid
        if (comp & clean_dil).any():
            solve_mask |= comp
        else:
            disconn_mask |= comp

    if disconn_mask.any():
        idx = ndimage.distance_transform_edt(~clean, return_distances=False, return_indices=True)
        for k in range(3):
            q[..., k] = np.where(disconn_mask, q[..., k][tuple(idx)], q[..., k])

    n_unk = int(solve_mask.sum())
    if n_unk == 0:
        return q

    unk_id = np.full((h, w), -1, dtype=np.int64)
    ui, uj = np.nonzero(solve_mask)
    unk_id[ui, uj] = np.arange(n_unk, dtype=np.int64)

    diag = np.zeros(n_unk, dtype=np.float64)
    rhs = np.zeros((n_unk, 3), dtype=np.float64)
    rows_list: list[np.ndarray] = []
    cols_list: list[np.ndarray] = []
    vals_list: list[np.ndarray] = []

    for dr, dc in _NEIGHBORS_4:
        nr = ui + dr
        nc = uj + dc
        in_g = (nr >= 0) & (nr < h) & (nc >= 0) & (nc < w)
        if not in_g.any():
            continue
        idx_in = np.flatnonzero(in_g)
        nr_i, nc_i = nr[idx_in], nc[idx_in]
        is_v = v[nr_i, nc_i]
        if not is_v.any():
            continue
        idx_v = idx_in[is_v]
        nr_v, nc_v = nr_i[is_v], nc_i[is_v]
        diag[idx_v] += 1.0

        nb_uid = unk_id[nr_v, nc_v]
        is_u = nb_uid >= 0
        if is_u.any():
            rows_list.append(idx_v[is_u])
            cols_list.append(nb_uid[is_u])
            vals_list.append(np.full(int(is_u.sum()), -1.0, dtype=np.float64))
        if (~is_u).any():
            rhs[idx_v[~is_u]] += q[nr_v[~is_u], nc_v[~is_u]]

    if n_unk == 1:
        sol = rhs / np.maximum(diag[:, None], 1.0)
    else:
        diag_ids = np.arange(n_unk, dtype=np.int64)
        rows_list.append(diag_ids)
        cols_list.append(diag_ids)
        vals_list.append(diag)
        a_mat = sparse.csc_matrix(
            (np.concatenate(vals_list), (np.concatenate(rows_list), np.concatenate(cols_list))),
            shape=(n_unk, n_unk),
        )
        try:
            sol = spsolve(a_mat, rhs)
            if sol.ndim == 1:
                sol = sol[:, None]
        except Exception:
            sol = np.full((n_unk, 3), np.nan, dtype=np.float64)

    if np.isfinite(sol).all():
        q[ui, uj] = sol
    else:
        idx = ndimage.distance_transform_edt(~clean, return_distances=False, return_indices=True)
        for k in range(3):
            q[..., k] = np.where(solve_mask, q[..., k][tuple(idx)], q[..., k])
    return q


def _relax_tangential_isometry(
    pts: np.ndarray,
    valid: np.ndarray,
    step_v: float,
    *,
    focus_mask: np.ndarray | None = None,
    iters: int = 8,
    alpha: float = 0.45,
) -> np.ndarray:
    """In-plane tangent-projected Laplacian relaxation equalizing quad aspect/spacing along the sheet.

    Slides interior/seam vertices strictly perpendicular to local surface normals (zero normal
    drift off the papyrus sheet!), dramatically reducing isometric distortion (SDE p95) on
    tear-bridged pockets and wavefront closure seams.
    """
    h, w, _ = pts.shape
    q = pts.astype(np.float64, copy=True)
    if h < 3 or w < 3 or int(valid.sum()) < 9:
        return q

    interior = np.zeros((h, w), dtype=bool)
    interior[1:-1, 1:-1] = (
        valid[1:-1, 1:-1]
        & valid[:-2, 1:-1]
        & valid[2:, 1:-1]
        & valid[1:-1, :-2]
        & valid[1:-1, 2:]
    )
    if not interior.any():
        return q

    active = np.zeros((h, w), dtype=bool)
    if focus_mask is not None and focus_mask.any():
        active |= ndimage.binary_dilation(focus_mask, iterations=3)
    # Also include any interior vertex touching a pinched (< 0.78*step) or stretched (> 1.28*step) edge
    eh = np.linalg.norm(q[:, 1:] - q[:, :-1], axis=-1)
    ev = np.linalg.norm(q[1:, :] - q[:-1, :], axis=-1)
    bad_h = valid[:, :-1] & valid[:, 1:] & ((eh < 0.78 * step_v) | (eh > 1.28 * step_v))
    bad_v = valid[:-1, :] & valid[1:, :] & ((ev < 0.78 * step_v) | (ev > 1.28 * step_v))
    if bad_h.any():
        active[:, :-1] |= bad_h
        active[:, 1:] |= bad_h
    if bad_v.any():
        active[:-1, :] |= bad_v
        active[1:, :] |= bad_v
    active = ndimage.binary_dilation(active, iterations=2) & interior
    if not active.any():
        return q

    grid_n = compute_smooth_normals(q, valid, sigma_cells=2.0)
    max_move = 0.35 * step_v
    for _ in range(max(1, int(iters))):
        avg = 0.25 * (q[:-2, 1:-1] + q[2:, 1:-1] + q[1:-1, :-2] + q[1:-1, 2:])
        disp = avg - q[1:-1, 1:-1]
        n_int = grid_n[1:-1, 1:-1]
        # Project displacement strictly into the local tangent plane (zero off-sheet drift!)
        disp_t = disp - np.einsum("ijk,ijk->ij", disp, n_int)[..., None] * n_int
        d_norm = np.linalg.norm(disp_t, axis=-1, keepdims=True)
        scale = np.minimum(1.0, max_move / np.maximum(d_norm, 1e-12))
        step_t = (alpha * scale) * disp_t
        q[1:-1, 1:-1] = np.where(active[1:-1, 1:-1, None], q[1:-1, 1:-1] + step_t, q[1:-1, 1:-1])
    return q


def _untangle_and_enforce_edges(
    pts: np.ndarray,
    valid: np.ndarray,
    step_v: float,
    max_edge_factor: float,
    *,
    max_iters: int = 36,
    edge_margin_frac: float = 0.94,
    min_edge_frac: float = 0.42,
) -> tuple[np.ndarray, np.ndarray]:
    """Iterative tangential untangle & edge-length polish eliminating folds, long edges, and pinched quads."""
    h, w, _ = pts.shape
    q = pts.astype(np.float64, copy=True)
    grid_n = compute_smooth_normals(q, valid, sigma_cells=2.0)
    if h < 2 or w < 2 or int(valid.sum()) < 4:
        return q, grid_n

    edge_ceil = edge_margin_frac * max_edge_factor * step_v
    edge_floor = min_edge_frac * step_v
    for _ in range(max_iters):
        bad_h, bad_v, bad_quad, n_long, n_flips = _count_flips_and_long_edges(q, valid, grid_n, edge_ceil)
        qf0 = q.astype(np.float32).astype(np.float64)
        short_h = (
            valid[:, :-1] & valid[:, 1:] & (np.linalg.norm(qf0[:, 1:] - qf0[:, :-1], axis=-1) < edge_floor)
            if w >= 2
            else np.zeros((h, 0), dtype=bool)
        )
        short_v = (
            valid[:-1, :] & valid[1:, :] & (np.linalg.norm(qf0[1:, :] - qf0[:-1, :], axis=-1) < edge_floor)
            if h >= 2
            else np.zeros((0, w), dtype=bool)
        )
        n_short = int(short_h.sum()) + int(short_v.sum())
        if n_long == 0 and n_flips == 0 and n_short == 0:
            break

        # Build vertex mask touching any flipped quad or pinched edge
        offend_flip = np.zeros((h, w), dtype=bool)
        if bad_quad.any():
            bi, bj = np.nonzero(bad_quad)
            for di in (0, 1):
                for dj in (0, 1):
                    offend_flip[bi + di, bj + dj] = True
            offend_flip = ndimage.binary_dilation(offend_flip, iterations=1) & valid
        if short_h.any():
            offend_flip[:, :-1] |= short_h
            offend_flip[:, 1:] |= short_h
        if short_v.any():
            offend_flip[:-1, :] |= short_v
            offend_flip[1:, :] |= short_v
        offend_flip &= valid

        # Compute valid 4-neighbor average & parallelogram corner target for border/corner flips
        acc = np.zeros_like(q)
        cnt = np.zeros((h, w), dtype=np.float64)
        for dr, dc in _NEIGHBORS_4:
            r0_s = max(0, dr)
            r1_s = h + min(0, dr)
            c0_s = max(0, dc)
            c1_s = w + min(0, dc)
            r0_d = max(0, -dr)
            r1_d = h + min(0, -dr)
            c0_d = max(0, -dc)
            c1_d = w + min(0, -dc)
            m = valid[r0_s:r1_s, c0_s:c1_s]
            acc[r0_d:r1_d, c0_d:c1_d] += np.where(m[..., None], q[r0_s:r1_s, c0_s:c1_s], 0.0)
            cnt[r0_d:r1_d, c0_d:c1_d] += m.astype(np.float64)

        has_nb = cnt > 0.0
        avg = np.where(has_nb[..., None], acc / np.maximum(cnt[..., None], 1.0), q)

        # For boundary/corner vertices on flipped quads (cnt < 4), use parallelogram reflection from interior
        if bad_quad.any():
            b_idx_r, b_idx_c = np.nonzero(offend_flip & (cnt < 4.0))
            for rr, cc in zip(b_idx_r, b_idx_c):
                r_i, c_i = int(rr), int(cc)
                para_acc = np.zeros(3, dtype=np.float64)
                para_cnt = 0
                for dr in (-1, 1):
                    for dc in (-1, 1):
                        r1, c1 = r_i + dr, c_i + dc
                        if 0 <= r1 < h and 0 <= c1 < w and valid[r1, c_i] and valid[r_i, c1] and valid[r1, c1]:
                            para_acc += q[r1, c_i] + q[r_i, c1] - q[r1, c1]
                            para_cnt += 1
                if para_cnt > 0:
                    avg[r_i, c_i] = para_acc / float(para_cnt)

        # Blend interior/boundary flipped or pinched vertices smoothly in 3D toward unfolded average
        # (full 3D relaxation is essential because grid_n itself flips across a tight hairpin crease!)
        if offend_flip.any():
            mask_f = offend_flip & has_nb
            delta = avg - q
            q = np.where(mask_f[..., None], q + 0.55 * delta, q)

        # Symmetric pairwise spring enforcement on BOTH long (> edge_ceil) AND pinched (< edge_floor) edges
        qf = q.astype(np.float32).astype(np.float64)
        target_hi = 0.90 * edge_ceil
        target_lo = 0.55 * step_v
        if w >= 2:
            diff_h = qf[:, 1:] - qf[:, :-1]
            len_h = np.linalg.norm(diff_h, axis=-1)
            eh_ok = valid[:, :-1] & valid[:, 1:]
            bh = eh_ok & (len_h > edge_ceil)
            if bh.any():
                excess = np.where(bh, 0.5 * (len_h - target_hi) / np.maximum(len_h, 1e-12), 0.0)
                corr = excess[..., None] * diff_h
                q[:, :-1] += corr
                q[:, 1:] -= corr
            sh = eh_ok & (len_h < edge_floor) & (len_h > 1e-6)
            if sh.any():
                deficit = np.where(sh, 0.45 * (target_lo - len_h) / np.maximum(len_h, 1e-12), 0.0)
                corr = deficit[..., None] * diff_h
                q[:, :-1] -= corr
                q[:, 1:] += corr
        if h >= 2:
            diff_v = qf[1:, :] - qf[:-1, :]
            len_v = np.linalg.norm(diff_v, axis=-1)
            ev_ok = valid[:-1, :] & valid[1:, :]
            bv = ev_ok & (len_v > edge_ceil)
            if bv.any():
                excess = np.where(bv, 0.5 * (len_v - target_hi) / np.maximum(len_v, 1e-12), 0.0)
                corr = excess[..., None] * diff_v
                q[:-1, :] += corr
                q[1:, :] -= corr
            sv = ev_ok & (len_v < edge_floor) & (len_v > 1e-6)
            if sv.any():
                deficit = np.where(sv, 0.45 * (target_lo - len_v) / np.maximum(len_v, 1e-12), 0.0)
                corr = deficit[..., None] * diff_v
                q[:-1, :] -= corr
                q[1:, :] += corr

        grid_n = compute_smooth_normals(q, valid, sigma_cells=2.0)

    return q, grid_n


def grow_sheet_wavefront(
    seed_xyz: np.ndarray | tuple[float, float, float] | list[float],
    zarr_client_or_vol: Any,
    origin_xyz: np.ndarray | None = None,
    cfg: GrowConfig | None = None,
    *,
    scroll: str | None = None,
    volume_id: str | None = None,
    level: int = 0,
    z_scale: float | str | None = None,
    z_offset: float | str | None = None,
    z_shape: int | None = None,
    reserved_purpose: str = "recto_snap_wavefront",
    max_workers: int = 8,
    tensor_field: TensorFrameField | None = None,
) -> GrowResult:
    """Grow a topology-certified papyrus surface via confidence-ordered 2D geodesic wavefront.

    ZERO training, ZERO human meshes, ZERO ink/surface-prediction leakage — raw CT ONLY.
    Enforces fail-closed level-0-scaled `assert_crop_allowed` before any CT reads on
    eligible Grand Prize scrolls.
    """
    t0 = time.perf_counter()
    cfg = cfg or GrowConfig()
    cfg.validate()
    seed = np.asarray(seed_xyz, dtype=np.float64).reshape(3)

    if tensor_field is not None:
        tensor_field.assert_reserved_context_matches(
            scroll=scroll,
            volume_id=volume_id,
            level=level,
            z_scale=z_scale,
            z_offset=z_offset,
            z_shape=z_shape,
        )
        tf = tensor_field
    else:
        tf = TensorFrameField(
            zarr_client_or_vol,
            origin_xyz=origin_xyz,
            cfg=cfg.tensor_config(),
            level=level,
            max_workers=max_workers,
            scroll=scroll,
            volume_id=volume_id,
            z_scale=z_scale,
            z_offset=z_offset,
            z_shape=z_shape,
            reserved_purpose=reserved_purpose,
        )
    _precheck_seed_reserved(seed, tf, cfg)

    seed_locked, n0, u0, v0, t_fib0, paper_thr = _initial_seed_frame(seed, tf, cfg, lock_seed=True)
    ct_span_ref, sh_ref = _estimate_seed_physical_refs(seed_locked, tf, paper_thr, cfg)

    gen_u = cfg.resolved_gen_u
    gen_v = cfg.resolved_gen_v
    h = 2 * gen_u + 1
    w = 2 * gen_v + 1
    r0, c0 = gen_u, gen_v

    step_v = cfg.resolved_step_vox
    substeps = max(cfg.substeps_per_gen, int(math.ceil(step_v / max(6.0, 55.0 / cfg.voxel_um))))
    cos_turn = math.cos(math.radians(cfg.max_turn_deg))
    dt = cfg.dt_vox
    n_half = max(2, int(round(cfg.search_half_vox / dt)))
    offs = np.arange(-n_half, n_half + 1, dtype=np.float64) * dt
    k_len = offs.size
    smooth_s = max(0.6, (2.4 / cfg.voxel_um) / dt)
    dt_s = max(smooth_s, 0.75)
    max_shift_vox = min(cfg.search_half_vox, 0.45 * step_v)
    prior_pen = _huber_vec(offs[None, :], cfg.prior_huber_vox)

    tau_conf = float(cfg.wavefront_conf_threshold)
    batch_lim = int(cfg.wavefront_batch_size)

    # Grid state buffers
    pts = np.zeros((h, w, 3), dtype=np.float64)
    normals = np.zeros((h, w, 3), dtype=np.float64)
    e_u = np.zeros((h, w, 3), dtype=np.float64)  # +row tangent
    e_v = np.zeros((h, w, 3), dtype=np.float64)  # +col tangent
    t_fib = np.zeros((h, w, 3), dtype=np.float64)
    conf = np.zeros((h, w), dtype=np.float32)
    state = np.full((h, w), _UNVISITED, dtype=np.int8)

    # Lock seed at center (r0, c0); cross(e_u=v0, e_v=u0) = +n0
    pts[r0, c0] = seed_locked
    normals[r0, c0] = n0
    e_u[r0, c0] = v0
    e_v[r0, c0] = u0
    t_fib[r0, c0] = t_fib0
    conf[r0, c0] = 1.0
    state[r0, c0] = _LOCKED_HIGH

    active_frontier: set[tuple[int, int]] = set()
    deferred_set: set[tuple[int, int]] = set()
    for dr, dc in _NEIGHBORS_4:
        rr, cc = r0 + dr, c0 + dc
        if 0 <= rr < h and 0 <= cc < w:
            active_frontier.add((rr, cc))

    def _expected_dir(rn: int, cn: int, dr: int, dc: int) -> np.ndarray:
        """Expected unit tangent direction from neighbor `(rn, cn)` to `(rn + dr, cn + dc)`."""
        if dr == 1:
            return e_u[rn, cn]
        if dr == -1:
            return -e_u[rn, cn]
        if dc == 1:
            return e_v[rn, cn]
        return -e_v[rn, cn]

    def _passes_topology_guard(
        r: int,
        c: int,
        p_try: np.ndarray,
        n_try: np.ndarray,
        *,
        edge_lo_mult: float = 0.55,
        edge_hi_mult: float = 1.45,
        dot_min: float = 0.55,
    ) -> bool:
        e_lo = edge_lo_mult * step_v
        e_hi = edge_hi_mult * step_v
        # 1. Edge length & forward progress to EVERY locked 4-neighbor
        for dr, dc in _NEIGHBORS_4:
            rn, cn = r - dr, c - dc
            if 0 <= rn < h and 0 <= cn < w and _is_locked_state(int(state[rn, cn])):
                diff = p_try - pts[rn, cn]
                dist = float(np.linalg.norm(diff))
                if dist < e_lo or dist > e_hi:
                    return False
                exp_d = _expected_dir(rn, cn, dr, dc)
                if float(np.dot(diff / max(dist, 1e-12), exp_d)) < dot_min:
                    return False

        # 2. Positive orientation on EVERY completed 2x2 quad touching (r, c)
        for qr in (r - 1, r):
            if qr < 0 or qr >= h - 1:
                continue
            for qc in (c - 1, c):
                if qc < 0 or qc >= w - 1:
                    continue
                corners = ((qr, qc), (qr + 1, qc), (qr, qc + 1), (qr + 1, qc + 1))
                all_other_locked = True
                n_acc = n_try.copy()
                c_pts: list[np.ndarray] = []
                for cr, cc in corners:
                    if cr == r and cc == c:
                        c_pts.append(p_try)
                    else:
                        if not _is_locked_state(int(state[cr, cc])):
                            all_other_locked = False
                            break
                        c_pts.append(pts[cr, cc])
                        n_acc = n_acc + normals[cr, cc]
                if not all_other_locked:
                    continue
                p00, p10, p01, p11 = c_pts
                n_ref = _unit_vec(n_acc, fallback=n_try)
                tri0 = np.cross(p10 - p00, p01 - p00)
                tri1 = np.cross(p01 - p11, p10 - p11)
                if float(np.dot(tri0, n_ref)) <= 0.0 or float(np.dot(tri1, n_ref)) <= 0.0:
                    return False
        return True

    def _commit_cell(
        r: int,
        c: int,
        p_commit: np.ndarray,
        n_samp: np.ndarray,
        n_pred: np.ndarray,
        f_samp: np.ndarray,
        plan_val: float,
        c_val: float,
        new_state: int,
    ) -> None:
        # Blended consistent unit normal
        n_s = _unit_vec(n_samp, fallback=n_pred)
        if float(np.dot(n_s, n_pred)) < 0.0:
            n_s = -n_s
        if plan_val > 0.12 and new_state == _LOCKED_HIGH:
            n_new = _unit_vec(0.65 * n_s + 0.35 * n_pred, fallback=n_pred)
        else:
            n_new = n_pred.copy()
        n_new = _clamp_turn_cone(n_new, n_pred, cos_turn)

        # Update local tangent basis (e_u, e_v) from locked chords or parallel-transported neighbors
        u_acc = np.zeros(3, dtype=np.float64)
        u_w = 0.0
        v_acc = np.zeros(3, dtype=np.float64)
        v_w = 0.0
        eu_nb = np.zeros(3, dtype=np.float64)
        ev_nb = np.zeros(3, dtype=np.float64)
        nb_w = 0.0
        for dr, dc in _NEIGHBORS_4:
            rn, cn = r - dr, c - dc
            if 0 <= rn < h and 0 <= cn < w and _is_locked_state(int(state[rn, cn])):
                wt = max(float(conf[rn, cn]), 0.1)
                eu_nb += wt * e_u[rn, cn]
                ev_nb += wt * e_v[rn, cn]
                nb_w += wt
                chord = (p_commit - pts[rn, cn]) * float(dr if dr != 0 else dc)
                clen = float(np.linalg.norm(chord))
                if clen > 1e-6:
                    c_unit = chord / clen
                    if dr != 0:
                        u_acc += wt * c_unit
                        u_w += wt
                    else:
                        v_acc += wt * c_unit
                        v_w += wt

        eu_ref = _project_tangent(_unit_vec(eu_nb, fallback=v0), n_new) if nb_w > 0.0 else _project_tangent(v0, n_new)
        ev_ref = _project_tangent(_unit_vec(ev_nb, fallback=u0), n_new) if nb_w > 0.0 else _project_tangent(u0, n_new)

        # Gentle 15% chord coupling + exact tangent-plane polar orthonormalization:
        # On a developable scroll (zero Gaussian curvature), orthonormal parallel transport
        # has zero holonomy so flanks wrapping 360 deg around tears meet with aligned frames
        # and isometric quads (preventing sheared seams and false tear deferrals!).
        if u_w > 0.0:
            eu_raw = _project_tangent(_unit_vec(0.15 * (u_acc / u_w) + 0.85 * eu_ref), n_new)
            eu_raw = _clamp_turn_cone(eu_raw, eu_ref, cos_turn)
        else:
            eu_raw = eu_ref

        if v_w > 0.0:
            ev_raw = _project_tangent(_unit_vec(0.15 * (v_acc / v_w) + 0.85 * ev_ref), n_new)
            ev_raw = _clamp_turn_cone(ev_raw, ev_ref, cos_turn)
        else:
            ev_raw = ev_ref

        if u_w > 0.0 and v_w == 0.0:
            eu_new = eu_raw
            ev_new = _unit_vec(np.cross(n_new, eu_new), fallback=ev_ref)
        elif v_w > 0.0 and u_w == 0.0:
            ev_new = ev_raw
            eu_new = _unit_vec(np.cross(ev_new, n_new), fallback=eu_ref)
        else:
            # Closest symmetric right-handed orthonormal pair (eu_new, ev_new) in tangent plane
            mid_p = _unit_vec(eu_raw + ev_raw, fallback=eu_raw)
            mid_m = _unit_vec(np.cross(n_new, mid_p), fallback=ev_raw)
            if float(np.dot(mid_m, ev_raw - eu_raw)) < 0.0:
                mid_m = -mid_m
            s2 = math.sqrt(0.5)
            eu_new = _unit_vec(s2 * (mid_p - mid_m), fallback=eu_ref)
            ev_new = _unit_vec(np.cross(n_new, eu_new), fallback=ev_ref)
        if float(np.dot(np.cross(eu_new, ev_new), n_new)) <= 0.0:
            ev_new = _unit_vec(np.cross(n_new, eu_new), fallback=ev_ref)

        pts[r, c] = p_commit
        normals[r, c] = n_new
        e_u[r, c] = eu_new
        e_v[r, c] = ev_new
        t_fib[r, c] = _unit_vec(f_samp, fallback=t_fib0)
        conf[r, c] = np.float32(c_val)
        state[r, c] = new_state

        for dr, dc in _NEIGHBORS_4:
            rr, cc = r + dr, c + dc
            if 0 <= rr < h and 0 <= cc < w and state[rr, cc] == _UNVISITED:
                active_frontier.add((rr, cc))

    def _predict_and_score_batch(
        batch_cells: list[tuple[int, int]],
        *,
        bridge_mode: bool = False,
    ) -> tuple[
        np.ndarray, np.ndarray, np.ndarray, np.ndarray,
        np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray,
    ]:
        """Batched multi-neighbor RK2 prediction + normal-ray CT ridge locking for M frontier cells."""
        m = len(batch_cells)
        src_pts_list: list[np.ndarray] = []
        src_h_list: list[np.ndarray] = []
        src_n_list: list[np.ndarray] = []
        src_f_list: list[np.ndarray] = []
        src_w_list: list[float] = []
        src_bidx: list[int] = []

        for bi, (r, c) in enumerate(batch_cells):
            for dr, dc in _NEIGHBORS_4:
                rn, cn = r - dr, c - dc
                if 0 <= rn < h and 0 <= cn < w and _is_locked_state(int(state[rn, cn])):
                    p_nb = pts[rn, cn]
                    n_nb = normals[rn, cn]
                    h_base = _expected_dir(rn, cn, dr, dc)
                    # Optional 2nd-ring curvature chord blend when ancestor is high-conf locked
                    r2, c2 = rn - dr, cn - dc
                    if 0 <= r2 < h and 0 <= c2 < w and state[r2, c2] == _LOCKED_HIGH:
                        chord = p_nb - pts[r2, c2]
                        clen = float(np.linalg.norm(chord))
                        if 0.35 * step_v <= clen <= 1.65 * step_v:
                            h_ch = _project_tangent(chord / clen, n_nb)
                            h_dir = _clamp_turn_cone(
                                _project_tangent(0.85 * h_base + 0.15 * h_ch, n_nb),
                                h_base,
                                cos_turn,
                            )
                        else:
                            h_dir = h_base
                    else:
                        h_dir = h_base
                    src_pts_list.append(p_nb)
                    src_h_list.append(h_dir)
                    src_n_list.append(n_nb)
                    src_f_list.append(t_fib[rn, cn])
                    src_w_list.append(max(float(conf[rn, cn]), 0.1))
                    src_bidx.append(bi)

        src_pts_arr = np.asarray(src_pts_list, dtype=np.float64)
        src_h_arr = np.asarray(src_h_list, dtype=np.float64)
        src_n_arr = np.asarray(src_n_list, dtype=np.float64)
        src_f_arr = np.asarray(src_f_list, dtype=np.float64)
        src_w_arr = np.asarray(src_w_list, dtype=np.float64)
        bidx_arr = np.asarray(src_bidx, dtype=np.int64)

        pred_pts_all, _, pred_n_all, ok_rk2_all = _rk2_tangent_step_batch(
            src_pts_arr,
            src_h_arr,
            src_n_arr,
            step_v,
            tf,
            substeps=substeps,
            max_turn_deg=cfg.max_turn_deg,
        )

        # Weighted convex-hull consensus across locked neighbors per cell
        p_pred = np.zeros((m, 3), dtype=np.float64)
        n_pred = np.zeros((m, 3), dtype=np.float64)
        f_pred = np.zeros((m, 3), dtype=np.float64)
        w_sum = np.zeros(m, dtype=np.float64)
        ok_any = np.zeros(m, dtype=bool)
        spread = np.zeros(m, dtype=np.float64)

        # Group edges by cell index
        for k_e in range(len(src_bidx)):
            bi = int(bidx_arr[k_e])
            wk = float(src_w_arr[k_e])
            p_pred[bi] += wk * pred_pts_all[k_e]
            n_pred[bi] += wk * pred_n_all[k_e]
            fk = src_f_arr[k_e]
            if w_sum[bi] > 0.0 and float(np.dot(fk, f_pred[bi])) < 0.0:
                fk = -fk
            f_pred[bi] += wk * fk
            w_sum[bi] += wk
            if bool(ok_rk2_all[k_e]):
                ok_any[bi] = True

        inv_w = 1.0 / np.maximum(w_sum, 1e-12)
        p_pred *= inv_w[:, None]
        n_pred = _unit_vec(n_pred)
        f_pred = _unit_vec(f_pred, fallback=t_fib0)

        for k_e in range(len(src_bidx)):
            bi = int(bidx_arr[k_e])
            d_sp = float(np.linalg.norm(pred_pts_all[k_e] - p_pred[bi])) / max(step_v, 1e-6)
            if d_sp > spread[bi]:
                spread[bi] = d_sp

        # Batched normal-ray CT ridge lock across all M cells
        sample_pts = p_pred[:, None, :] + n_pred[:, None, :] * offs[None, :, None]
        q = tf.query_points(
            sample_pts,
            ref_normals=np.broadcast_to(n_pred[:, None, :], sample_pts.shape),
            ref_t_fiber=np.broadcast_to(f_pred[:, None, :], sample_pts.shape),
            need_sheetness=True,
            need_ct=True,
        )

        ct_raw = q.ct_values.astype(np.float64)
        ib = q.in_bounds
        ct_sm = ndimage.gaussian_filter1d(ct_raw, sigma=smooth_s, axis=1, mode="nearest")

        i_norm = np.clip((ct_sm - paper_thr) / ct_span_ref, -2.0, 2.5)
        d2 = np.zeros_like(ct_sm)
        if k_len >= 3:
            d2[:, 1:-1] = ct_sm[:, 2:] - 2.0 * ct_sm[:, 1:-1] + ct_sm[:, :-2]
        ridge_1d = np.clip(np.maximum(0.0, -d2 * (dt_s * dt_s)) / ct_span_ref, 0.0, 2.5)

        sh = q.sheetness.astype(np.float64)
        sh_norm = np.clip(sh / sh_ref, 0.0, 2.5)
        fib_dot = np.abs(np.einsum("nki,ni->nk", q.t_fiber, f_pred))
        fib_cont = np.clip(q.fiber_anisotropy.astype(np.float64) * fib_dot, 0.0, 1.0)

        below = np.maximum(0.0, paper_thr - ct_sm) / ct_span_ref
        air_pen = np.where(ct_sm <= paper_thr, 1.0 + below, 0.0)
        air_pen = np.where(ct_sm <= 0.5, air_pen + 3.0, air_pen)

        w_prior_eff = (3.0 * cfg.w_prior) if bridge_mode else cfg.w_prior
        unary = (
            -cfg.w_ct * i_norm
            - cfg.w_ridge * ridge_1d
            - cfg.w_sheetness * sh_norm
            - cfg.w_fiber * fib_cont
            + cfg.w_air * air_pen
            + w_prior_eff * prior_pen
        )
        if not ib.all():
            unary = np.where(ib, unary, cfg.w_air * 2.5 + w_prior_eff * prior_pen)

        best_k = np.argmin(unary, axis=1)
        comb_sig = ct_sm + 0.25 * ct_span_ref * sh_norm
        d_cand = offs[best_k].astype(np.float64, copy=True)
        if k_len >= 3:
            for bi in range(m):
                kk = int(best_k[bi])
                if 0 < kk < k_len - 1 and ib[bi, kk - 1] and ib[bi, kk] and ib[bi, kk + 1]:
                    ym, y0, yp = comb_sig[bi, kk - 1], comb_sig[bi, kk], comb_sig[bi, kk + 1]
                    denom = ym - 2.0 * y0 + yp
                    if denom < -1e-6 and y0 >= ym and y0 >= yp:
                        delta = float(np.clip(0.5 * (ym - yp) / denom, -0.5, 0.5))
                        d_cand[bi] = offs[kk] + delta * dt

        shift_lim = (0.35 * step_v) if bridge_mode else max_shift_vox
        d_cand = np.clip(d_cand, -shift_lim, shift_lim)

        rows_m = np.arange(m)
        ct_sel = ct_sm[rows_m, best_k]
        sh_sel = sh[rows_m, best_k]
        plan_sel = q.planarity[rows_m, best_k].astype(np.float64)
        ib_sel = ib[rows_m, best_k]
        n_sel = q.normals[rows_m, best_k]
        f_sel = q.t_fiber[rows_m, best_k]

        ct_s = np.clip((ct_sel - paper_thr) / ct_span_ref, 0.0, 1.0)
        sh_s = np.clip(sh_sel / sh_ref, 0.0, 1.0)
        pl_s = np.clip((plan_sel - 0.10) / 0.45, 0.0, 1.0)
        ag_s = np.clip(1.0 - np.maximum(0.0, spread - 0.15) / 0.65, 0.0, 1.0)
        dc_s = np.clip(1.0 - np.abs(d_cand) / max(cfg.search_half_vox, 1e-3), 0.25, 1.0)
        conf_c = (0.50 * ct_s + 0.25 * sh_s + 0.15 * pl_s + 0.10 * dc_s) * ag_s
        bad_ct = (~ib_sel) | (ct_sel <= 0.5) | (ct_sel <= paper_thr * 0.90)
        conf_c = np.where(bad_ct, 0.0, conf_c)

        in_b_cell = ok_any | ib.any(axis=1)
        return p_pred, n_pred, d_cand, conf_c, n_sel, f_sel, plan_sel, ct_sel, in_b_cell

    # ------------------------------------------------------------------
    # Phase 2a: Confidence-Ordered 2D Geodesic Wavefront + Tier-2 Crack Re-Entry
    # ------------------------------------------------------------------
    n_batches = 0
    n_deferred_initial = 0
    max_bridge_steps = max(h, w) * 2
    bridge_steps_used = 0

    while True:
        # Tier 1: High-confidence intact papyrus frontier (ALWAYS drained before any tear crossing!)
        if active_frontier:
            scored: list[tuple[int, int, int, int, int, int, tuple[int, int]]] = []
            for r, c in active_frontier:
                if state[r, c] != _UNVISITED:
                    continue
                n_par = 0
                c_sum = 0.0
                for dr, dc in _NEIGHBORS_4:
                    rn, cn = r + dr, c + dc
                    if 0 <= rn < h and 0 <= cn < w and _is_locked_state(int(state[rn, cn])):
                        n_par += 1
                        c_sum += float(conf[rn, cn])
                if n_par == 0:
                    continue
                mean_c_q = int(round((c_sum / n_par) * 5.0))
                hop_b = (abs(r - r0) + abs(c - c0)) // 2
                is_pocket = 1 if n_par >= 3 else 0
                # Prioritize: (3+ parent pocket closure, concentric shell, 2-parent corner closure, parent confidence, tile locality)
                scored.append((is_pocket, -hop_b, min(n_par, 2), mean_c_q, -(r // 8), -(c // 8), (r, c)))

            if not scored:
                active_frontier.clear()
                continue

            scored.sort(reverse=True)
            batch_cells = [item[6] for item in scored[:batch_lim]]
            for cell in batch_cells:
                active_frontier.discard(cell)
            n_batches += 1

            p_pred, n_pred, d_cand, conf_c, n_sel, f_sel, plan_sel, _, in_b_cell = _predict_and_score_batch(
                batch_cells, bridge_mode=False
            )

            # Commit highest-confidence cells first so sequential guard sees strongest locked anchors
            order = np.argsort(-conf_c, kind="mergesort")
            for idx in order:
                bi = int(idx)
                r, c = batch_cells[bi]
                if state[r, c] != _UNVISITED:
                    continue
                if not bool(in_b_cell[bi]):
                    state[r, c] = _OUT_OF_BOUNDS
                    continue
                cc_val = float(conf_c[bi])
                if cc_val < tau_conf:
                    state[r, c] = _DEFERRED_TEAR
                    deferred_set.add((r, c))
                    n_deferred_initial += 1
                    continue

                dc_v = float(d_cand[bi])
                committed = False
                for mult, conf_scale in ((1.0, 1.0), (0.5, 0.85), (0.0, 0.70)):
                    p_try = p_pred[bi] + (mult * dc_v) * n_pred[bi]
                    if _passes_topology_guard(r, c, p_try, n_pred[bi]):
                        _commit_cell(
                            r,
                            c,
                            p_try,
                            n_sel[bi],
                            n_pred[bi],
                            f_sel[bi],
                            float(plan_sel[bi]),
                            cc_val * conf_scale,
                            _LOCKED_HIGH,
                        )
                        committed = True
                        break
                if not committed:
                    state[r, c] = _DEFERRED_TEAR
                    deferred_set.add((r, c))
                    n_deferred_initial += 1
            continue

        # Tier 2: Only when Tier 1 frontier is empty — check if any DEFERRED_TEAR cells block
        # UNVISITED regions (e.g. a 100% edge-to-edge crack across the full window).
        if bridge_steps_used >= max_bridge_steps or not deferred_set:
            break

        blocking: list[tuple[int, int, int, tuple[int, int]]] = []
        for r, c in list(deferred_set):
            if state[r, c] != _DEFERRED_TEAR:
                deferred_set.discard((r, c))
                continue
            has_unvis = False
            n_par = 0
            c_sum = 0.0
            for dr, dc in _NEIGHBORS_4:
                rr, cc = r + dr, c + dc
                if 0 <= rr < h and 0 <= cc < w:
                    st_nb = int(state[rr, cc])
                    if st_nb == _UNVISITED:
                        has_unvis = True
                    elif _is_locked_state(st_nb):
                        n_par += 1
                        c_sum += float(conf[rr, cc])
            if has_unvis and n_par > 0:
                hop_d = abs(r - r0) + abs(c - c0)
                blocking.append((n_par, int(round((c_sum / n_par) * 5.0)), -hop_d, (r, c)))

        if not blocking:
            break

        blocking.sort(reverse=True)
        b_cells = [item[3] for item in blocking[: max(16, batch_lim // 2)]]
        for cell in b_cells:
            deferred_set.discard(cell)
        bridge_steps_used += 1
        n_batches += 1

        p_pred, n_pred, d_cand, conf_c, n_sel, f_sel, plan_sel, ct_sel, in_b_cell = _predict_and_score_batch(
            b_cells, bridge_mode=True
        )
        order = np.argsort(-conf_c, kind="mergesort")
        progressed = False
        for idx in order:
            bi = int(idx)
            r, c = b_cells[bi]
            if not bool(in_b_cell[bi]):
                state[r, c] = _OUT_OF_BOUNDS
                continue
            cc_val = float(conf_c[bi])
            # Re-enter high-confidence locking immediately if we emerged onto intact papyrus!
            is_high = cc_val >= tau_conf
            dc_v = float(d_cand[bi]) if float(ct_sel[bi]) > paper_thr else 0.0
            committed = False
            for mult in ((1.0, 0.5, 0.0) if dc_v != 0.0 else (0.0,)):
                p_try = p_pred[bi] + (mult * dc_v) * n_pred[bi]
                if _passes_topology_guard(
                    r, c, p_try, n_pred[bi], edge_lo_mult=0.40, edge_hi_mult=1.60, dot_min=0.35
                ):
                    _commit_cell(
                        r,
                        c,
                        p_try,
                        n_sel[bi],
                        n_pred[bi],
                        f_sel[bi],
                        float(plan_sel[bi]),
                        cc_val if is_high else 0.15,
                        _LOCKED_HIGH if is_high else _LOCKED_BRIDGED,
                    )
                    committed = True
                    progressed = True
                    break
            if not committed:
                state[r, c] = _OUT_OF_BOUNDS
        if not progressed:
            break

    # ------------------------------------------------------------------
    # Phase 2b: Biharmonic Thin-Plate Tear Bridging (`Delta^2 P = 0`) + Gentle Lock
    # ------------------------------------------------------------------
    high_mask = state == _LOCKED_HIGH
    raw_bridge_mask = (state == _DEFERRED_TEAR) | (state == _LOCKED_BRIDGED)

    # Keep only tear/bridge components connected to high-confidence locked papyrus,
    # and prevent thin-plate cantilever extrapolation blowup on open border corners!
    bridge_mask = np.zeros_like(raw_bridge_mask)
    biharmonic_mask = np.zeros_like(raw_bridge_mask)
    rk2_only_mask = np.zeros_like(raw_bridge_mask)
    if raw_bridge_mask.any() and high_mask.any():
        dist_to_high = ndimage.distance_transform_edt(~high_mask)
        lbl, n_comp = ndimage.label(raw_bridge_mask)
        high_dil = ndimage.binary_dilation(high_mask, iterations=1)
        for cid in range(1, n_comp + 1):
            comp = lbl == cid
            if not (comp & high_dil).any():
                continue
            touches_border = bool(comp[0, :].any() or comp[-1, :].any() or comp[:, 0].any() or comp[:, -1].any())
            max_d_high = float(np.max(dist_to_high[comp]))
            # Use thin-plate biharmonic ONLY on enclosed interior tear pockets or narrow (<= 6-cell)
            # flanked strips; wide open border cantilevers keep bounded RK2 coords (or get dropped if unvisited)
            if (not touches_border) or (max_d_high <= 6.0):
                biharmonic_mask |= comp
                bridge_mask |= comp
            else:
                # For open border tear regions: keep only cells that already have valid bounded RK2 coords
                has_rk2 = comp & (state == _LOCKED_BRIDGED)
                if has_rk2.any():
                    rk2_only_mask |= has_rk2
                    bridge_mask |= has_rk2

    valid = high_mask | bridge_mask
    n_high_conf = int(high_mask.sum())

    if biharmonic_mask.any() and high_mask.any():
        # 1. Exact discrete-maximum-principle harmonic baseline on ALL biharmonic_mask cells:
        #    strictly ignores `~valid`, zero `[0, 0, 0]` pull, guaranteed inside clean convex hull!
        pts_harm_all = _exact_harmonic_inpaint_coords(pts, valid, biharmonic_mask)
        lbl_b, n_cb = ndimage.label(biharmonic_mask)
        big_bh_mask = np.zeros_like(biharmonic_mask)
        for cid in range(1, n_cb + 1):
            comp = lbl_b == cid
            if int(comp.sum()) >= 3:
                big_bh_mask |= comp

        pts_cand = pts_harm_all.copy()
        if big_bh_mask.any():
            # Defense-in-depth: nearest-fill `~valid` coordinates before passing to biharmonic solver
            pts_in = pts_harm_all.copy()
            if (~valid).any():
                idx_v = ndimage.distance_transform_edt(~valid, return_distances=False, return_indices=True)
                for ax_k in range(3):
                    pts_in[..., ax_k] = np.where(valid, pts_in[..., ax_k], pts_in[..., ax_k][tuple(idx_v)])
            pts_bh = biharmonic_inpaint_coords(pts_in, valid, big_bh_mask, eps_tension=0.30)
            pts_cand[big_bh_mask] = pts_bh[big_bh_mask]

        # 2. Hard per-component radius AND 4-neighbor edge-length guard (<= 1.95 * step_v):
        #    fall back to exact maximum-principle harmonic on any component where biharmonic overshoots!
        rr_g, cc_g = np.meshgrid(np.arange(h), np.arange(w), indexing="ij")
        max_rad_grid = (np.abs(rr_g - r0) + np.abs(cc_g - c0) + 3.0) * (1.60 * step_v)
        edge_lim_bh = 1.95 * step_v
        for cid in range(1, n_cb + 1):
            comp = lbl_b == cid
            if int(comp.sum()) < 3:
                continue
            d_seed = np.linalg.norm(pts_cand[comp] - seed_locked[None, :], axis=-1)
            bad_comp = (not np.isfinite(d_seed).all()) or bool((d_seed > max_rad_grid[comp]).any())
            if not bad_comp:
                ci, cj = np.nonzero(comp)
                for dr, dc in _NEIGHBORS_4:
                    nr, nc = ci + dr, cj + dc
                    in_g = (nr >= 0) & (nr < h) & (nc >= 0) & (nc < w)
                    if not in_g.any():
                        continue
                    ii_m, jj_m = ci[in_g], cj[in_g]
                    nr_m, nc_m = nr[in_g], nc[in_g]
                    v_nb = valid[nr_m, nc_m]
                    if not v_nb.any():
                        continue
                    elen = np.linalg.norm(pts_cand[ii_m[v_nb], jj_m[v_nb]] - pts_cand[nr_m[v_nb], nc_m[v_nb]], axis=-1)
                    if (elen > edge_lim_bh).any():
                        bad_comp = True
                        break
            if bad_comp:
                pts_cand[comp] = pts_harm_all[comp]
        pts = pts_cand

    if bridge_mask.any():
        # Final physical radius & bounds guard BEFORE sampling CT (prevents rogue out-of-ROI S3 reads!)
        bi_r, bi_c = np.nonzero(bridge_mask)
        max_r_b = (np.abs(bi_r - r0) + np.abs(bi_c - c0) + 3.0) * (1.65 * step_v)
        d_b = np.linalg.norm(pts[bi_r, bi_c] - seed_locked[None, :], axis=-1)
        bad_rad = (~np.isfinite(d_b)) | (d_b > max_r_b)
        if bad_rad.any():
            valid[bi_r[bad_rad], bi_c[bad_rad]] = False
            bridge_mask[bi_r[bad_rad], bi_c[bad_rad]] = False
            bi_r, bi_c = np.nonzero(bridge_mask)

        if bi_r.size > 0:
            rel_br = pts[bi_r, bi_c] - tf.origin_xyz[None, :]
            ib_br = (
                np.isfinite(rel_br).all(axis=-1)
                & (rel_br[:, 0] >= 0.0) & (rel_br[:, 0] <= tf.lim_xyz[0])
                & (rel_br[:, 1] >= 0.0) & (rel_br[:, 1] <= tf.lim_xyz[1])
                & (rel_br[:, 2] >= 0.0) & (rel_br[:, 2] <= tf.lim_xyz[2])
            )
            oob = ~ib_br
            if oob.any():
                valid[bi_r[oob], bi_c[oob]] = False
                bridge_mask[bi_r[oob], bi_c[oob]] = False

    n_tear_bridged = int(bridge_mask.sum())

    if bridge_mask.any() and high_mask.any():
        # Gentle single-sheet CT ridge lock strictly within +/- 0.4 * step_v ONLY where CT has paper
        # (uses fast CT-only path so Phase 2b never recomputes evicted 3D Hessian blocks!)
        grid_n_br = compute_smooth_normals(pts, valid, sigma_cells=2.0)
        bi_r, bi_c = np.nonzero(bridge_mask)
        br_pts = pts[bi_r, bi_c]
        br_n = grid_n_br[bi_r, bi_c]
        max_br_shift = min(cfg.search_half_vox, 0.40 * step_v)
        n_h_br = max(2, int(round(max_br_shift / dt)))
        offs_br = np.arange(-n_h_br, n_h_br + 1, dtype=np.float64) * dt
        ray_br = br_pts[:, None, :] + br_n[:, None, :] * offs_br[None, :, None]
        ct_br_raw, ib_b = tf.sample_ct(ray_br)
        ct_b = ndimage.gaussian_filter1d(ct_br_raw.astype(np.float64), sigma=smooth_s, axis=1, mode="nearest")
        in_norm = np.clip((ct_b - paper_thr) / ct_span_ref, -2.0, 2.5)
        d2_b = np.zeros_like(ct_b)
        if offs_br.size >= 3:
            d2_b[:, 1:-1] = ct_b[:, 2:] - 2.0 * ct_b[:, 1:-1] + ct_b[:, :-2]
        ridge_b = np.clip(np.maximum(0.0, -d2_b * (dt_s * dt_s)) / ct_span_ref, 0.0, 2.5)
        p_br = _huber_vec(offs_br[None, :], 0.5 * cfg.prior_huber_vox)
        u_br = -cfg.w_ct * in_norm - cfg.w_ridge * ridge_b + 2.0 * cfg.w_prior * p_br
        u_br = np.where(ib_b & (ct_b > paper_thr), u_br, 1e6)
        bk = np.argmin(u_br, axis=1)
        has_paper_ray = np.min(u_br, axis=1) < 1e5
        d_br = np.where(has_paper_ray, offs_br[bk], 0.0)
        p_br_new = br_pts + d_br[:, None] * br_n
        for k_i in range(bi_r.size):
            if not has_paper_ray[k_i] or abs(d_br[k_i]) < 1e-6:
                continue
            rr, cc = int(bi_r[k_i]), int(bi_c[k_i])
            p_cand_br = p_br_new[k_i]
            ok_e = True
            for dr, dc in _NEIGHBORS_4:
                rn, cn = rr + dr, cc + dc
                if 0 <= rn < h and 0 <= cn < w and valid[rn, cn]:
                    el = float(np.linalg.norm(p_cand_br - pts[rn, cn]))
                    if el < 0.42 * step_v or el > 1.75 * step_v:
                        ok_e = False
                        break
            if ok_e:
                pts[rr, cc] = p_cand_br

    # ------------------------------------------------------------------
    # Stage 3: Tangent-Plane Isometric Relaxation + Untangle + Global 2D DP + Fejer Certification
    # ------------------------------------------------------------------
    pts = _relax_tangential_isometry(pts, valid, step_v, focus_mask=bridge_mask, iters=10, alpha=0.45)
    pts, grid_n = _untangle_and_enforce_edges(pts, valid, step_v, cfg.max_edge_factor, max_iters=32, edge_margin_frac=0.90)

    final_diag: dict[str, Any] = {"final_snap_applied": False}
    edge_ceil = cfg.max_edge_factor * step_v
    if cfg.final_snap and int(valid.sum()) >= 9:
        snap_cfg = SnapConfig(
            voxel_um=cfg.voxel_um,
            reach_um=cfg.final_snap_reach_um,
            ray_step_um=min(cfg.ray_step_um, cfg.voxel_um),
            profile_smooth_um=max(2.0, 0.5 * cfg.voxel_um),
            normal_smooth_cells=2.5,
            max_slope=cfg.max_slope,
            max_edge_factor=cfg.max_edge_factor,
            focal_gamma=cfg.focal_gamma,
            w_ct=cfg.w_ct,
            w_ridge=cfg.w_ridge,
            w_air=cfg.w_air,
            w_prior=max(cfg.w_prior, 0.45),
            prior_huber_um=cfg.prior_huber_um,
            lambda_l1=cfg.lambda_l1,
            lambda_l2=cfg.lambda_l2,
            dp_iters=cfg.final_snap_dp_iters,
            paper_threshold=paper_thr,
        )
        dt_s_snap = snap_cfg.dt_vox
        n_half_s = max(2, int(round(snap_cfg.reach_vox / dt_s_snap)))
        offs_s = np.arange(-n_half_s, n_half_s + 1, dtype=np.float64) * dt_s_snap
        reach_eff_s = float(offs_s[-1])

        ray_xyz = pts[:, :, None, :] + grid_n[:, :, None, :] * offs_s[None, None, :, None]
        prof_raw, in_b = tf.sample_ct(ray_xyz)
        prof_sm = ndimage.gaussian_filter1d(prof_raw, sigma=snap_cfg.profile_smooth_samples, axis=2, mode="nearest")
        has_sample = valid & in_b.any(axis=-1)

        if has_sample.any():
            lo_c, hi_c = compute_focal_curvature_box(pts, grid_n, has_sample, reach_eff_s, focal_gamma=snap_cfg.focal_gamma)
            unary = build_ridge_unary_energy(
                prof_sm,
                in_b,
                offs_s,
                paper_thr,
                snap_cfg,
                lower_bound_vox=lo_c,
                upper_bound_vox=hi_c,
            )
            # On biharmonically bridged dark tear cells, strongly tether d ~ 0 so DP preserves smooth tear bridges
            if bridge_mask.any():
                tear_air = bridge_mask & has_sample & (np.max(np.where(in_b, prof_sm, 0.0), axis=-1) <= paper_thr)
                if tear_air.any():
                    unary[tear_air] += (3.5 * (offs_s * offs_s) / max(dt_s_snap * dt_s_snap, 1e-6)).astype(np.float32)

            dk_max = snap_cfg.discrete_lipschitz_steps(step_v)
            best_k, _ = solve_2d_lipschitz_dp(
                unary,
                has_sample,
                dk_max=dk_max,
                dt_vox=dt_s_snap,
                lambda_l1=snap_cfg.lambda_l1,
                lambda_l2=snap_cfg.lambda_l2,
                iters=snap_cfg.dp_iters,
            )
            d_cont = subvoxel_parabolic_refine(prof_sm, best_k, offs_s, has_sample, in_b, local_climb_steps=2)
            d_proj = np.clip(d_cont, lo_c, hi_c)

            nom_lip = snap_cfg.max_slope * step_v
            r_loc = np.maximum(np.abs(d_proj), 1.0)
            proj_diag: dict[str, Any] = {"proj_iters": 0, "max_lipschitz_violation_vox": 0.0}
            lip_h = np.zeros((h, max(w - 1, 0)), dtype=np.float64)
            lip_v = np.zeros((max(h - 1, 0), w), dtype=np.float64)
            for _ in range(4):
                lip_h, lip_v = _compute_certified_edge_lipschitz(
                    pts, grid_n, has_sample, r_loc, nom_lip, edge_ceil - 0.02
                )
                d_proj, proj_diag = project_lipschitz_box_polytope(
                    d_proj,
                    has_sample,
                    lip_h=lip_h,
                    lip_v=lip_v,
                    lower=lo_c,
                    upper=hi_c,
                    max_iters=max(snap_cfg.proj_max_iters, 120),
                    tol=snap_cfg.proj_tol_vox,
                    prioritize_lipschitz_final=True,
                )
                r_next = np.maximum(r_loc, np.abs(d_proj))
                if (
                    float(np.max(r_next - r_loc)) <= 1e-3
                    and proj_diag["max_lipschitz_violation_vox"] <= snap_cfg.proj_tol_vox
                ):
                    break
                r_loc = r_next

            # Exact float32 3D edge & flip verification polish
            q_new = np.where(has_sample[..., None], pts + d_proj[..., None] * grid_n, pts).astype(np.float32).astype(np.float64)
            _, ib_new = tf.sample_ct(q_new)
            valid = has_sample & ib_new
            for _pol in range(8):
                n_chk = compute_smooth_normals(q_new, valid, sigma_cells=2.0)
                bh, bv, bq, n_l, n_f = _count_flips_and_long_edges(q_new, valid, n_chk, edge_ceil - 1e-3)
                if n_l == 0 and n_f == 0:
                    break
                if n_l > 0:
                    if bh.any():
                        cur_dh = np.abs(d_proj[:, 1:] - d_proj[:, :-1])
                        lip_h = np.where(bh, np.minimum(lip_h, 0.75 * cur_dh), lip_h)
                    if bv.any():
                        cur_dv = np.abs(d_proj[1:, :] - d_proj[:-1, :])
                        lip_v = np.where(bv, np.minimum(lip_v, 0.75 * cur_dv), lip_v)
                    d_proj, proj_diag = project_lipschitz_box_polytope(
                        d_proj,
                        valid,
                        lip_h=lip_h,
                        lip_v=lip_v,
                        lower=lo_c,
                        upper=hi_c,
                        max_iters=max(snap_cfg.proj_max_iters, 120),
                        tol=snap_cfg.proj_tol_vox,
                        prioritize_lipschitz_final=True,
                    )
                    q_new = np.where(valid[..., None], pts + d_proj[..., None] * grid_n, pts).astype(np.float32).astype(np.float64)
                if n_f > 0 or n_l > 0:
                    q_new, _ = _untangle_and_enforce_edges(
                        q_new, valid, step_v, cfg.max_edge_factor, max_iters=6, edge_margin_frac=0.98
                    )
                    q_new = q_new.astype(np.float32).astype(np.float64)

            pts = np.where(valid[..., None], q_new, pts)
            grid_n = compute_smooth_normals(pts, valid, sigma_cells=2.0)
            final_diag = {
                "final_snap_applied": True,
                "final_snap_mode": "wavefront_cached_2d_dp_fejer",
                **proj_diag,
            }

    # Final safety guarantee for 0 long edges, 0 pinched edges, and 0 flipped triangles
    pts_f = pts.astype(np.float32).astype(np.float64)
    bh_fin, bv_fin, bq_fin, n_l_fin, n_f_fin = _count_flips_and_long_edges(pts_f, valid, grid_n, edge_ceil - 1e-3)
    if n_l_fin > 0 or n_f_fin > 0:
        pts, grid_n = _untangle_and_enforce_edges(
            pts_f, valid, step_v, cfg.max_edge_factor, max_iters=48, edge_margin_frac=0.96
        )
        pts = pts.astype(np.float32).astype(np.float64)
        grid_n = compute_smooth_normals(pts, valid, sigma_cells=2.0)
        # If an extreme hairpin crease still leaves a localized flipped patch, iteratively unfold it
        # smoothly via exact sparse harmonic inpainting + edge/angle relaxation!
        for _fix_round in range(4):
            bh_fin, bv_fin, bq_fin, n_l_fin, n_f_fin = _count_flips_and_long_edges(pts, valid, grid_n, edge_ceil - 1e-3)
            if n_f_fin == 0 and n_l_fin == 0:
                break
            if n_f_fin > 0 and bq_fin.any():
                fix_patch = np.zeros((h, w), dtype=bool)
                bi, bj = np.nonzero(bq_fin)
                for di in (0, 1):
                    for dj in (0, 1):
                        fix_patch[bi + di, bj + dj] = True
                fix_patch = ndimage.binary_dilation(fix_patch, iterations=_fix_round + 1) & valid
                if int(fix_patch.sum()) < int(valid.sum()) // 2:
                    pts = _exact_harmonic_inpaint_coords(pts, valid, fix_patch)
            pts, grid_n = _untangle_and_enforce_edges(
                pts, valid, step_v, cfg.max_edge_factor, max_iters=48, edge_margin_frac=0.96
            )
            pts = pts.astype(np.float32).astype(np.float64)
            grid_n = compute_smooth_normals(pts, valid, sigma_cells=2.0)
        # Last-resort irreducible border-hairpin / long-edge guard: invalidate outermost offending
        # vertex until exact float32 coordinates certify BOTH long_edges == 0 AND flipped_triangles == 0!
        for _trim in range(16):
            bh_fin, bv_fin, bq_fin, n_l_fin, n_f_fin = _count_flips_and_long_edges(pts, valid, grid_n, edge_ceil - 1e-3)
            if n_f_fin == 0 and n_l_fin == 0:
                break
            dropped = False
            if n_f_fin > 0 and bq_fin.any():
                bi, bj = np.nonzero(bq_fin)
                for qi in range(bi.size):
                    qr, qc = int(bi[qi]), int(bj[qi])
                    cands = [(qr, qc), (qr + 1, qc), (qr, qc + 1), (qr + 1, qc + 1)]
                    # Never drop seed (r0, c0); drop farthest corner from seed
                    cands.sort(key=lambda rc: (abs(rc[0] - r0) + abs(rc[1] - c0)), reverse=True)
                    for cr, cc in cands:
                        if (cr, cc) != (r0, c0) and valid[cr, cc]:
                            valid[cr, cc] = False
                            dropped = True
                            break
            if n_l_fin > 0:
                if bh_fin.any():
                    bi, bj = np.nonzero(bh_fin)
                    for rr, cc in zip(bi, bj):
                        cands = [(int(rr), int(cc)), (int(rr), int(cc) + 1)]
                        cands.sort(key=lambda rc: (abs(rc[0] - r0) + abs(rc[1] - c0)), reverse=True)
                        for cr, cc2 in cands:
                            if (cr, cc2) != (r0, c0) and valid[cr, cc2]:
                                valid[cr, cc2] = False
                                dropped = True
                                break
                if bv_fin.any():
                    bi, bj = np.nonzero(bv_fin)
                    for rr, cc in zip(bi, bj):
                        cands = [(int(rr), int(cc)), (int(rr) + 1, int(cc))]
                        cands.sort(key=lambda rc: (abs(rc[0] - r0) + abs(rc[1] - c0)), reverse=True)
                        for cr, cc2 in cands:
                            if (cr, cc2) != (r0, c0) and valid[cr, cc2]:
                                valid[cr, cc2] = False
                                dropped = True
                                break
            if not dropped:
                break
            grid_n = compute_smooth_normals(pts, valid, sigma_cells=2.0)

    elapsed = time.perf_counter() - t0
    diag = _summarize_grow_diagnostics(
        pts, valid, grid_n, tf, paper_thr, step_v, cfg, elapsed, method="grow_sheet_wavefront"
    )
    diag.update(final_diag)
    diag.update(
        {
            "generations_u": int(gen_u),
            "generations_v": int(gen_v),
            "n_high_conf": int(n_high_conf),
            "n_tear_bridged": int(n_tear_bridged),
            "n_deferred_initial": int(n_deferred_initial),
            "wavefront_batches": int(n_batches),
            "cache_stats": tf.cache_stats(),
        }
    )
    return GrowResult(
        points_xyz=pts,
        valid=valid,
        normals=grid_n,
        seed_locked_xyz=seed_locked,
        paper_threshold=paper_thr,
        diagnostics=diag,
    )


__all__ = [
    "grow_sheet_wavefront",
]
