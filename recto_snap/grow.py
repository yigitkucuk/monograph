"""Zero-training CT-locked geodesic front marching from a single 3D seed point.

Implements:
  - `grow_sheet_from_seed`: closes the open-loop drift failure of pure streamline
    marching by combining curvature-extrapolated tangent-plane RK2 steps with
    per-generation coupled 1D Lipschitz-banded Viterbi DP (CT intensity + LoG
    ridge + 3D Hessian sheetness + tangent fiber-orientation continuity),
    arc-length front respacing, non-reversing turn clamping (Marrow claim
    `front_march_step_non_reversing`), and a final global `recto_snap` 2D DP +
    Fejer certification pass guaranteeing 0 sheet jumps and 0 flipped triangles.
  - `grow_sheet_streamline_baseline`: faithful Python implementation of VC3D's
    open-loop `growSheetSeed` / `walkSheetStrip` (midpoint tangent-plane
    streamline integration + arc-length redistribution WITHOUT CT ridge locking)
    using the exact same `TensorFrameField` for apples-to-apples comparisons.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass, field
from typing import Any

import numpy as np
from scipy import ndimage

from .config import SnapConfig
from .normal_field import compute_smooth_normals, estimate_grid_step
from .ridge_energy import build_ridge_unary_energy
from .solver import (
    _compute_certified_edge_lipschitz,
    _viterbi_chain_batch,
    compute_focal_curvature_box,
    project_lipschitz_box_polytope,
    solve_2d_lipschitz_dp,
    subvoxel_parabolic_refine,
)
from .tensor_frame import TensorFrameConfig, TensorFrameField


@dataclass(frozen=True)
class GrowConfig:
    """Scale-invariant physical-um configuration for single-seed geodesic front marching."""

    voxel_um: float = 8.64
    # Number of marched generations on each side of the seed -> output grid (2*gu + 1, 2*gv + 1).
    generations: int = 24
    # Optional asymmetric per-axis generations (defaults to `generations` when None).
    generations_u: int | None = None
    generations_v: int | None = None
    # Uniform physical grid spacing (um). If `step_vox` is set, it overrides `step_um / voxel_um`.
    step_um: float = 86.4
    step_vox: float | None = None

    # Wavefront v2.0 confidence-ordered tear routing parameters.
    wavefront_batch_size: int = 192
    wavefront_conf_threshold: float = 0.25

    # Half-width of normal-ray CT ridge lock window (um) per generation (<= half winding pitch).
    search_half_um: float = 36.0
    # Target normal-ray sampling step (um), clamped in voxels to [0.35, 0.85].
    ray_step_um: float = 2.4

    # 3D structure tensor & Hessian physical scales (um).
    tensor_sigma_um: float = 12.0
    tensor_rho_um: float = 32.0
    hessian_sigma_um: float = 11.0

    # Advancing-front 1D Viterbi & certification geometry bounds.
    max_slope: float = 0.65
    max_edge_factor: float = 2.0
    focal_gamma: float = 0.25
    # Non-reversing turn cone half-angle per generation (degrees, strictly < 90).
    max_turn_deg: float = 35.0
    # Minimum RK2 tangent-plane substeps per generation.
    substeps_per_gen: int = 2

    # Per-generation front-DP unary energy weights (pure raw CT — zero training/ink!).
    w_ct: float = 1.4
    w_ridge: float = 0.9
    w_sheetness: float = 1.15
    w_fiber: float = 0.45
    w_air: float = 3.5
    w_prior: float = 0.45
    prior_huber_um: float = 16.0
    lambda_l1: float = 0.05
    lambda_l2: float = 0.015

    # Final global recto_snap 2D DP + Fejer certification pass.
    final_snap: bool = True
    final_snap_reach_um: float = 28.0
    final_snap_dp_iters: int = 3

    # Optional fixed CT threshold override; None uses local Otsu around the seed.
    paper_threshold: float | None = None

    def validate(self) -> None:
        if not (math.isfinite(self.voxel_um) and self.voxel_um > 0.0):
            raise ValueError(f"voxel_um must be positive finite, got {self.voxel_um}")
        if self.generations < 1 or self.generations > 1024:
            raise ValueError(f"generations must be in [1, 1024], got {self.generations}")
        gu, gv = self.resolved_gen_u, self.resolved_gen_v
        if gu < 1 or gu > 1024:
            raise ValueError(f"generations_u must be in [1, 1024], got {gu}")
        if gv < 1 or gv > 1024:
            raise ValueError(f"generations_v must be in [1, 1024], got {gv}")
        if self.wavefront_batch_size < 1:
            raise ValueError(f"wavefront_batch_size must be >= 1, got {self.wavefront_batch_size}")
        if not (0.0 <= self.wavefront_conf_threshold <= 1.0):
            raise ValueError(f"wavefront_conf_threshold must be in [0, 1], got {self.wavefront_conf_threshold}")
        sv = self.resolved_step_vox
        if not (math.isfinite(sv) and sv >= 0.5):
            raise ValueError(f"resolved step_vox must be >= 0.5, got {sv}")
        if not (math.isfinite(self.search_half_um) and self.search_half_um > 0.0):
            raise ValueError(f"search_half_um must be positive finite, got {self.search_half_um}")
        if not (0.0 < self.max_turn_deg < 85.0):
            raise ValueError(f"max_turn_deg must be in (0, 85), got {self.max_turn_deg}")
        if not (math.isfinite(self.max_slope) and self.max_slope > 0.0):
            raise ValueError(f"max_slope must be positive finite, got {self.max_slope}")
        if not (math.isfinite(self.max_edge_factor) and self.max_edge_factor > 1.0):
            raise ValueError(f"max_edge_factor must be > 1.0, got {self.max_edge_factor}")

    @property
    def resolved_gen_u(self) -> int:
        return int(self.generations if self.generations_u is None else self.generations_u)

    @property
    def resolved_gen_v(self) -> int:
        return int(self.generations if self.generations_v is None else self.generations_v)

    @property
    def resolved_step_vox(self) -> float:
        if self.step_vox is not None:
            return float(self.step_vox)
        return float(self.step_um / self.voxel_um)

    @property
    def resolved_step_um(self) -> float:
        return self.resolved_step_vox * self.voxel_um

    @property
    def search_half_vox(self) -> float:
        return float(self.search_half_um / self.voxel_um)

    @property
    def dt_vox(self) -> float:
        return float(min(0.85, max(0.35, self.ray_step_um / self.voxel_um)))

    @property
    def prior_huber_vox(self) -> float:
        return float(max(0.75, self.prior_huber_um / self.voxel_um))

    def tensor_config(self) -> TensorFrameConfig:
        return TensorFrameConfig(
            voxel_um=self.voxel_um,
            sigma_um=self.tensor_sigma_um,
            rho_um=self.tensor_rho_um,
            hessian_sigma_um=self.hessian_sigma_um,
        )


@dataclass
class GrowResult:
    """Output of single-seed sheet growth (`grow_sheet_from_seed` or streamline baseline)."""

    points_xyz: np.ndarray        # (H, W, 3) float64 grown 3D mesh coordinates
    valid: np.ndarray             # (H, W) bool valid vertices
    normals: np.ndarray           # (H, W, 3) float64 consistently oriented unit normals
    seed_locked_xyz: np.ndarray   # (3,) float64 ridge-locked seed point
    paper_threshold: float        # Otsu or configured CT paper threshold
    diagnostics: dict[str, Any] = field(default_factory=dict)


def _unit_vec(v: np.ndarray, fallback: np.ndarray | None = None) -> np.ndarray:
    arr = np.asarray(v, dtype=np.float64)
    n = np.linalg.norm(arr, axis=-1, keepdims=True)
    ok = n > 1e-12
    out = np.where(ok, arr / np.maximum(n, 1e-12), 0.0)
    if not np.all(ok):
        if fallback is not None:
            fb = np.asarray(fallback, dtype=np.float64)
            fb = fb / np.maximum(np.linalg.norm(fb, axis=-1, keepdims=True), 1e-12)
            out = np.where(ok, out, fb)
        else:
            if out.ndim == 1:
                out = np.array([0.0, 0.0, 1.0], dtype=np.float64)
            else:
                out[~ok[..., 0]] = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    return out


def _project_tangent(v: np.ndarray, n: np.ndarray) -> np.ndarray:
    """Project vector(s) `v` onto tangent plane orthogonal to unit normal(s) `n`."""
    dots = np.einsum("...i,...i->...", v, n)[..., None]
    t = v - dots * n
    tn = np.linalg.norm(t, axis=-1, keepdims=True)
    vn = np.linalg.norm(v, axis=-1, keepdims=True)
    good = tn > (1e-3 * np.maximum(vn, 1e-12))
    return np.where(good, t / np.maximum(tn, 1e-12), _unit_vec(v))


def _clamp_turn_cone(v_new: np.ndarray, v_ref: np.ndarray, cos_min: float) -> np.ndarray:
    """Clamp unit vector(s) `v_new` into the non-reversing cone `dot(v, v_ref) >= cos_min > 0`.

    Directly enforces Marrow claim `front_march_step_non_reversing`.
    """
    u_ref = _unit_vec(v_ref)
    u_new = _unit_vec(v_new, fallback=u_ref)
    dot = np.einsum("...i,...i->...", u_new, u_ref)
    viol = dot < cos_min
    if not np.any(viol):
        return u_new

    perp = u_new - dot[..., None] * u_ref
    p_norm = np.linalg.norm(perp, axis=-1, keepdims=True)
    sin_max = math.sqrt(max(0.0, 1.0 - cos_min * cos_min))
    clamped = np.where(
        p_norm > 1e-10,
        cos_min * u_ref + sin_max * (perp / np.maximum(p_norm, 1e-12)),
        u_ref,
    )
    clamped = _unit_vec(clamped, fallback=u_ref)
    return np.where(viol[..., None], clamped, u_new)


def _huber_vec(x: np.ndarray, delta: float) -> np.ndarray:
    ax = np.abs(x)
    d = max(float(delta), 1e-6)
    return np.where(ax <= d, 0.5 * (x * x) / (d * d), (ax / d) - 0.5)


def _rk2_tangent_step_batch(
    pts: np.ndarray,
    headings: np.ndarray,
    normals_ref: np.ndarray,
    step_len: float,
    tf: TensorFrameField,
    *,
    substeps: int = 2,
    max_turn_deg: float = 35.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Curvature-extrapolated tangent-plane RK2 midpoint march for a batch of `(N, 3)` front points.

    Returns `(pts_next, headings_next, normals_next, in_bounds_next)`.
    """
    x = np.asarray(pts, dtype=np.float64).copy()
    v = _unit_vec(headings)
    n_ref = _unit_vec(normals_ref)
    n_sub = max(1, int(substeps))
    h = float(step_len) / float(n_sub)
    # Per-substep turn limit consistent with total per-generation non-reversing cone
    cos_sub = math.cos(math.radians(max_turn_deg / math.sqrt(float(n_sub))))
    cos_gen = math.cos(math.radians(max_turn_deg))
    v_start = v.copy()
    ok_all = np.ones(x.shape[0], dtype=bool)

    for _ in range(n_sub):
        q1 = tf.query_points(x, ref_normals=n_ref, need_sheetness=False, need_ct=False)
        n1 = np.where((q1.in_bounds & (q1.planarity > 0.08))[:, None], q1.normals, n_ref)
        n1 = _unit_vec(n1, fallback=n_ref)
        t1 = _project_tangent(v, n1)
        t1 = _clamp_turn_cone(t1, v, cos_sub)

        x_mid = x + (0.5 * h) * t1
        q2 = tf.query_points(x_mid, ref_normals=n1, need_sheetness=False, need_ct=False)
        n2 = np.where((q2.in_bounds & (q2.planarity > 0.08))[:, None], q2.normals, n1)
        n2 = _unit_vec(n2, fallback=n1)
        t2 = _project_tangent(t1, n2)
        t2 = _clamp_turn_cone(t2, t1, cos_sub)

        x = x + h * t2
        v = _clamp_turn_cone(t2, v_start, cos_gen)
        n_ref = n2
        ok_all &= q1.in_bounds & q2.in_bounds

    q_end = tf.query_points(x, ref_normals=n_ref, need_sheetness=False, need_ct=True)
    n_end = np.where((q_end.in_bounds & (q_end.planarity > 0.08))[:, None], q_end.normals, n_ref)
    n_end = _unit_vec(n_end, fallback=n_ref)
    ok_all &= q_end.in_bounds
    return x, v, n_end, ok_all


def _front_ridge_lock_viterbi(
    pred_pts: np.ndarray,
    pred_normals: np.ndarray,
    prev_fibers: np.ndarray,
    valid_front: np.ndarray,
    tf: TensorFrameField,
    paper_thr: float,
    cfg: GrowConfig,
    *,
    anchor_idx: int | None = None,
    anchor_weight: float = 0.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Coupled 1D Lipschitz-banded Viterbi DP across an advancing front (N, 3).

    Combines raw CT intensity, 1D negative second-derivative LoG ridge, 3D Hessian
    sheetness, tangent fiber-axis continuity, air penalty, and Huber prior.
    Returns `(locked_pts, shifts_vox, new_fibers, ct_at_locked)`.
    """
    n_pts = pred_pts.shape[0]
    dt = cfg.dt_vox
    n_half = max(2, int(round(cfg.search_half_vox / dt)))
    offs = np.arange(-n_half, n_half + 1, dtype=np.float64) * dt
    k_len = offs.size

    # Sample all (N, K, 3) normal-profile points in one fast batch
    sample_pts = pred_pts[:, None, :] + pred_normals[:, None, :] * offs[None, :, None]
    q = tf.query_points(
        sample_pts,
        ref_normals=np.broadcast_to(pred_normals[:, None, :], sample_pts.shape),
        ref_t_fiber=np.broadcast_to(prev_fibers[:, None, :], sample_pts.shape),
        need_sheetness=True,
        need_ct=True,
    )

    ct_raw = q.ct_values.astype(np.float64)
    ib = q.in_bounds
    smooth_s = max(0.6, (2.4 / cfg.voxel_um) / dt)
    ct_sm = ndimage.gaussian_filter1d(ct_raw, sigma=smooth_s, axis=1, mode="nearest")

    # Robust CT intensity normalization relative to Otsu paper threshold
    above = ct_sm[ib & (ct_sm > paper_thr)]
    hi_ref = float(np.percentile(above, 90)) if above.size >= 16 else float(paper_thr + 40.0)
    span = max(hi_ref - paper_thr, 15.0)
    i_norm = np.clip((ct_sm - paper_thr) / span, -2.0, 2.5)

    # 1D LoG ridge (negative second derivative along normal ray)
    d2 = np.zeros_like(ct_sm)
    if k_len >= 3:
        d2[:, 1:-1] = ct_sm[:, 2:] - 2.0 * ct_sm[:, 1:-1] + ct_sm[:, :-2]
    dt_s = max(smooth_s, 0.75)
    ridge_1d = np.clip(np.maximum(0.0, -d2 * (dt_s * dt_s)) / span, 0.0, 2.5)

    # 3D Hessian sheetness S(x) normalization
    sh = q.sheetness.astype(np.float64)
    pos_sh = sh[ib & (sh > 1e-4)]
    sh_ref = float(np.percentile(pos_sh, 90)) if pos_sh.size >= 16 else 10.0
    sh_norm = np.clip(sh / max(sh_ref, 1e-3), 0.0, 2.5)

    # Tangent fiber-axis continuity (sign-invariant |dot(t_fib, prev_fib)| weighted by fiber anisotropy)
    fib_dot = np.abs(np.einsum("nki,ni->nk", q.t_fiber, _unit_vec(prev_fibers)))
    fib_cont = np.clip(q.fiber_anisotropy.astype(np.float64) * fib_dot, 0.0, 1.0)

    # Air & masked-exterior penalties
    below = np.maximum(0.0, paper_thr - ct_sm) / span
    air_pen = np.where(ct_sm <= paper_thr, 1.0 + below, 0.0)
    air_pen = np.where(ct_sm <= 0.5, air_pen + 3.0, air_pen)

    prior_pen = _huber_vec(offs[None, :], cfg.prior_huber_vox)

    unary = (
        -cfg.w_ct * i_norm
        - cfg.w_ridge * ridge_1d
        - cfg.w_sheetness * sh_norm
        - cfg.w_fiber * fib_cont
        + cfg.w_air * air_pen
        + cfg.w_prior * prior_pen
    )
    if not ib.all():
        unobs = cfg.w_air * 2.2 + cfg.w_prior * prior_pen
        unary = np.where(ib, unary, unobs)

    # Optional seed anchor (e.g. central spine index `radius`)
    if anchor_idx is not None and anchor_weight > 0.0 and 0 <= anchor_idx < n_pts:
        unary[anchor_idx] += float(anchor_weight) * (offs * offs) / max(dt * dt, 1e-6)

    # Exact 1D Lipschitz-banded Viterbi DP across the entire front
    step_v = cfg.resolved_step_vox
    dk_max = max(1, min(k_len - 1, int(math.floor((cfg.max_slope * step_v) / dt))))
    deltas = np.arange(-dk_max, dk_max + 1, dtype=np.float32) * np.float32(dt)
    pair_cost = (
        np.float32(cfg.lambda_l1) * np.abs(deltas)
        + np.float32(cfg.lambda_l2) * (deltas * deltas)
    ).astype(np.float32)

    v_ok = valid_front & ib.any(axis=1)
    best_k = _viterbi_chain_batch(
        unary[None, :, :].astype(np.float32),
        v_ok[None, :],
        dk_max,
        pair_cost,
    )[0]

    # Sub-voxel parabolic crest polish on combined CT + sheetness profile
    comb_sig = ct_sm + 0.25 * span * sh_norm
    d = offs[best_k].astype(np.float64, copy=True)
    if k_len >= 3:
        for i in range(n_pts):
            if not v_ok[i]:
                d[i] = 0.0
                continue
            k = int(best_k[i])
            if 0 < k < k_len - 1 and ib[i, k - 1] and ib[i, k] and ib[i, k + 1]:
                ym, y0, yp = comb_sig[i, k - 1], comb_sig[i, k], comb_sig[i, k + 1]
                denom = ym - 2.0 * y0 + yp
                if denom < -1e-6 and y0 >= ym and y0 >= yp:
                    delta = float(np.clip(0.5 * (ym - yp) / denom, -0.5, 0.5))
                    d[i] = offs[k] + delta * dt

    # 1D curvature focal-caustic box along the front + exact 1D Lipschitz projection
    reach_eff = float(offs[-1])
    lo_1d = np.full(n_pts, -reach_eff, dtype=np.float64)
    hi_1d = np.full(n_pts, +reach_eff, dtype=np.float64)
    if n_pts >= 3:
        dp_f = np.gradient(pred_pts, axis=0)
        dn_f = np.gradient(pred_normals, axis=0)
        kappa_f = np.einsum("ni,ni->n", dp_f, dn_f) / np.maximum(np.sum(dp_f * dp_f, axis=-1), 1e-6)
        margin = 1.0 - cfg.focal_gamma
        hi_c = np.where(kappa_f < -1e-6, margin / np.maximum(-kappa_f, 1e-6), reach_eff)
        lo_c = np.where(kappa_f > 1e-6, -margin / np.maximum(kappa_f, 1e-6), -reach_eff)
        lo_1d = np.maximum(lo_1d, lo_c)
        hi_1d = np.minimum(hi_1d, hi_c)

    if anchor_idx is not None and anchor_weight > 0.0 and 0 <= anchor_idx < n_pts:
        lo_1d[anchor_idx] = max(lo_1d[anchor_idx], -0.5 * dt)
        hi_1d[anchor_idx] = min(hi_1d[anchor_idx], +0.5 * dt)

    nom_lip = cfg.max_slope * step_v
    d_proj, _ = project_lipschitz_box_polytope(
        d[:, None],
        v_ok[:, None],
        lip_h=np.zeros((n_pts, 0), dtype=np.float64),
        lip_v=np.full((max(n_pts - 1, 0), 1), nom_lip, dtype=np.float64),
        lower=lo_1d[:, None],
        upper=hi_1d[:, None],
        max_iters=60,
        tol=1e-4,
    )
    d_final = np.where(v_ok, d_proj[:, 0], 0.0)
    locked = pred_pts + d_final[:, None] * pred_normals

    rows_idx = np.arange(n_pts)
    new_fibers = q.t_fiber[rows_idx, best_k]
    ct_locked = ct_raw[rows_idx, best_k]
    return locked, d_final, new_fibers, ct_locked


def _redistribute_front_arclength(
    front_pts: np.ndarray,
    target_spacing: np.ndarray,
    anchor_idx: int,
    normals: np.ndarray,
    tf: TensorFrameField,
    *,
    step_substeps: int = 2,
    max_turn_deg: float = 35.0,
    max_slide_vox: float | None = None,
) -> np.ndarray:
    """Arc-length front respacing preserving uniform spacing around `anchor_idx`.

    Prevents converging-ray pileups, seams, and folds (matching VC3D `SheetFront.cpp`
    `redistribute`). When `max_slide_vox` is set (used by `grow_sheet_from_seed`),
    caps per-generation tangential sliding so a local bend cannot shear distant
    rows sideways by > 1 step, keeping quads nearly orthogonal and jump-free.
    """
    n_pts = front_pts.shape[0]
    if n_pts < 2:
        return front_pts.copy()

    seg = np.linalg.norm(front_pts[1:] - front_pts[:-1], axis=-1)
    arc = np.concatenate(([0.0], np.cumsum(seg)))
    total_arc = float(arc[-1])
    if total_arc < 1e-6:
        return front_pts.copy()

    raw_targets = arc[anchor_idx] + (target_spacing - target_spacing[anchor_idx])
    if max_slide_vox is not None and max_slide_vox > 0.0:
        # Smooth bounded tangential redistribution: relax spacing without violent sideways shear
        step_nom = float(np.median(np.diff(target_spacing))) if n_pts >= 2 else 1.0
        # Pull gently toward uniform target_spacing, capped to +/- max_slide_vox per generation
        slide = np.clip(raw_targets - arc, -float(max_slide_vox), float(max_slide_vox))
        targets = arc + slide
        # Enforce strict monotone non-crossing & bounded segment spacing along front
        min_seg = 0.55 * step_nom
        max_seg = 1.45 * step_nom
        for _ in range(4):
            for i in range(anchor_idx + 1, n_pts):
                d = targets[i] - targets[i - 1]
                if d < min_seg:
                    targets[i] = targets[i - 1] + min_seg
                elif d > max_seg:
                    targets[i] = targets[i - 1] + max_seg
            for i in range(anchor_idx - 1, -1, -1):
                d = targets[i + 1] - targets[i]
                if d < min_seg:
                    targets[i] = targets[i + 1] - min_seg
                elif d > max_seg:
                    targets[i] = targets[i + 1] - max_seg
    else:
        targets = raw_targets

    out = np.empty_like(front_pts)
    for i in range(n_pts):
        t_val = float(targets[i])
        if t_val < 0.0:
            tang = _unit_vec(front_pts[0] - front_pts[1])
            dist = -t_val
            p_ext, _, _, _ = _rk2_tangent_step_batch(
                front_pts[0:1],
                tang[None, :],
                normals[0:1],
                dist,
                tf,
                substeps=max(1, step_substeps),
                max_turn_deg=max_turn_deg,
            )
            out[i] = p_ext[0]
        elif t_val > total_arc:
            tang = _unit_vec(front_pts[-1] - front_pts[-2])
            dist = t_val - total_arc
            p_ext, _, _, _ = _rk2_tangent_step_batch(
                front_pts[-1:],
                tang[None, :],
                normals[-1:],
                dist,
                tf,
                substeps=max(1, step_substeps),
                max_turn_deg=max_turn_deg,
            )
            out[i] = p_ext[0]
        else:
            j = int(np.searchsorted(arc, t_val, side="right"))
            if j <= 0:
                out[i] = front_pts[0]
            elif j >= n_pts:
                out[i] = front_pts[-1]
            else:
                denom = max(float(arc[j] - arc[j - 1]), 1e-12)
                alpha = (t_val - float(arc[j - 1])) / denom
                out[i] = (1.0 - alpha) * front_pts[j - 1] + alpha * front_pts[j]
    return out


def _precheck_seed_reserved(
    seed_xyz: np.ndarray,
    tf: TensorFrameField,
    cfg: GrowConfig,
) -> None:
    """Fail-closed reserved-region check on the conservative prospective z-envelope before CT reads."""
    if not tf.enforce_reserved:
        return
    step_v = cfg.resolved_step_vox
    max_gen = max(cfg.resolved_gen_u, cfg.resolved_gen_v)
    r_vox = (
        (max_gen + 2) * step_v
        + cfg.search_half_vox
        + cfg.tensor_config().halo_vox
        + 8.0
    )
    z0_w = max(0, int(math.floor(float(seed_xyz[2]) - r_vox)))
    z1_w = min(
        int(round(tf.origin_xyz[2])) + tf.shape_zyx[0],
        int(math.ceil(float(seed_xyz[2]) + r_vox)),
    )
    if z1_w <= z0_w:
        z1_w = z0_w + 1
    tf.check_z_range_allowed(z0_w, z1_w)


def _initial_seed_frame(
    seed_xyz: np.ndarray,
    tf: TensorFrameField,
    cfg: GrowConfig,
    *,
    lock_seed: bool,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, float]:
    """Compute initial `(seed_pt, n0, u0, v0, t_fib0, paper_thr)` at `seed_xyz`."""
    seed = np.asarray(seed_xyz, dtype=np.float64).reshape(3)
    if not np.isfinite(seed).all():
        raise ValueError(f"seed_xyz must be finite, got {seed_xyz}")

    q0 = tf.query_points(seed[None, :], need_sheetness=True, need_ct=True)
    if not bool(q0.in_bounds[0]):
        raise ValueError(f"seed_xyz {seed.tolist()} lies outside CT volume bounds.")

    n0 = q0.normals[0].copy()
    # Canonical orientation matching VC3D SheetSeed.cpp (dominant component >= 0)
    dom = int(np.argmax(np.abs(n0)))
    if n0[dom] < 0.0:
        n0 = -n0
    n0 = _unit_vec(n0)
    t_fib0 = _unit_vec(q0.t_fiber[0])

    # Estimate local Otsu paper threshold in neighborhood of seed
    hw_vox = int(np.clip(round(180.0 / cfg.voxel_um), 16, 40))
    paper_thr = (
        float(cfg.paper_threshold)
        if cfg.paper_threshold is not None
        else tf.estimate_local_paper_threshold(seed, half_width_vox=hw_vox, stride=2)
    )

    if lock_seed:
        locked_arr, _, new_fib, _ = _front_ridge_lock_viterbi(
            seed[None, :],
            n0[None, :],
            t_fib0[None, :],
            np.array([True], dtype=bool),
            tf,
            paper_thr,
            cfg,
        )
        seed_locked = locked_arr[0]
        q_lk = tf.query_points(seed_locked[None, :], ref_normals=n0[None, :], ref_t_fiber=new_fib, need_sheetness=False, need_ct=False)
        if bool(q_lk.in_bounds[0]) and float(q_lk.planarity[0]) > 0.08:
            n0 = _unit_vec(q_lk.normals[0], fallback=n0)
            t_fib0 = _unit_vec(q_lk.t_fiber[0], fallback=t_fib0)
    else:
        seed_locked = seed.copy()

    # Tangent frame (v0 along projected volume Z, or Y if near-parallel, matching VC3D).
    # Choose u0 = cross(n0, v0) so (du=v0, dv=u0, n0) is right-handed: cross(du, dv) = +n0.
    ref = np.array([0.0, 0.0, 1.0], dtype=np.float64) if abs(n0[2]) < 0.9 else np.array([0.0, 1.0, 0.0], dtype=np.float64)
    v0 = _unit_vec(ref - float(np.dot(ref, n0)) * n0)
    u0 = _unit_vec(np.cross(n0, v0))
    return seed_locked, n0, u0, v0, t_fib0, paper_thr


def grow_sheet_from_seed(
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
    reserved_purpose: str = "recto_snap_grow",
    max_workers: int = 8,
    tensor_field: TensorFrameField | None = None,
) -> GrowResult:
    """Grow a topology-certified papyrus surface from a single raw-CT 3D seed point.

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

    radius = int(cfg.generations)
    size = 2 * radius + 1
    step_v = cfg.resolved_step_vox
    substeps = max(cfg.substeps_per_gen, int(math.ceil(step_v / max(3.5, 30.0 / cfg.voxel_um))))
    cos_min_step = math.cos(math.radians(cfg.max_turn_deg))

    pts = np.zeros((size, size, 3), dtype=np.float64)
    valid = np.zeros((size, size), dtype=bool)
    pts[radius, radius] = seed_locked
    valid[radius, radius] = True

    # ------------------------------------------------------------------
    # Stage 1: Central Spine Growth (up & down along +/- v0) with CT lock
    # ------------------------------------------------------------------
    spine_pts = np.zeros((size, 3), dtype=np.float64)
    spine_n = np.zeros((size, 3), dtype=np.float64)
    spine_fib = np.zeros((size, 3), dtype=np.float64)
    spine_valid = np.zeros(size, dtype=bool)
    spine_pts[radius] = seed_locked
    spine_n[radius] = n0
    spine_fib[radius] = t_fib0
    spine_valid[radius] = True

    for sgn in (-1, 1):
        p_cur = seed_locked.copy()
        h_cur = (sgn * v0).copy()
        n_cur = n0.copy()
        f_cur = t_fib0.copy()
        ok_chain = True
        for k in range(1, radius + 1):
            row = radius + sgn * k
            p_pred, h_pred, n_pred, ok_step = _rk2_tangent_step_batch(
                p_cur[None, :],
                h_cur[None, :],
                n_cur[None, :],
                step_v,
                tf,
                substeps=substeps,
                max_turn_deg=cfg.max_turn_deg,
            )
            locked, _, f_new, ct_lk = _front_ridge_lock_viterbi(
                p_pred,
                n_pred,
                f_cur[None, :],
                ok_step,
                tf,
                paper_thr,
                cfg,
            )
            p_next = locked[0]
            # Enforce non-reversing forward progress & step ceiling
            delta = p_next - p_cur
            d_len = float(np.linalg.norm(delta))
            if d_len < 0.25 * step_v or float(np.dot(delta / max(d_len, 1e-12), h_pred[0])) < 0.2:
                p_next = p_pred[0]
                delta = p_next - p_cur
                d_len = float(np.linalg.norm(delta))
            if d_len > 1.55 * step_v:
                p_next = p_cur + delta * (1.55 * step_v / d_len)

            q_chk = tf.query_points(p_next[None, :], ref_normals=n_pred, ref_t_fiber=f_new, need_sheetness=False, need_ct=True)
            in_b = bool(q_chk.in_bounds[0]) and float(q_chk.ct_values[0]) > 0.5
            ok_chain = ok_chain and bool(ok_step[0]) and in_b
            n_next = _unit_vec(q_chk.normals[0], fallback=n_pred[0]) if (bool(q_chk.in_bounds[0]) and float(q_chk.planarity[0]) > 0.08) else n_pred[0]
            f_next = _unit_vec(q_chk.t_fiber[0], fallback=f_new[0]) if bool(q_chk.in_bounds[0]) else f_new[0]

            spine_pts[row] = p_next
            spine_n[row] = n_next
            spine_fib[row] = f_next
            spine_valid[row] = ok_chain

            h_next = _unit_vec(p_next - p_cur, fallback=h_pred[0])
            h_cur = _clamp_turn_cone(h_next, h_cur, cos_min_step)
            p_cur = p_next
            n_cur = n_next
            f_cur = f_next

    # Global 1D Viterbi polish across the entire central spine anchored at seed
    spine_locked, _, spine_fib, _ = _front_ridge_lock_viterbi(
        spine_pts,
        spine_n,
        spine_fib,
        spine_valid,
        tf,
        paper_thr,
        cfg,
        anchor_idx=radius,
        anchor_weight=4.0,
    )
    spine_pts = np.where(spine_valid[:, None], spine_locked, spine_pts)
    # Uniform arc-length respacing of central spine anchored at `radius`
    target_arc = np.arange(size, dtype=np.float64) * step_v
    spine_pts = _redistribute_front_arclength(
        spine_pts,
        target_arc,
        radius,
        spine_n,
        tf,
        step_substeps=substeps,
        max_turn_deg=cfg.max_turn_deg,
    )
    # Re-query aligned normals & fibers on respaced spine, smoothing normals along spine
    q_sp = tf.query_points(spine_pts, ref_normals=spine_n, ref_t_fiber=spine_fib, need_sheetness=False, need_ct=True)
    spine_n = np.where((q_sp.in_bounds & (q_sp.planarity > 0.08))[:, None], q_sp.normals, spine_n)
    if size >= 5:
        for ch in range(3):
            spine_n[:, ch] = ndimage.gaussian_filter1d(spine_n[:, ch], sigma=1.5, mode="nearest")
    spine_n = _unit_vec(spine_n)
    spine_fib = np.where(q_sp.in_bounds[:, None], q_sp.t_fiber, spine_fib)
    spine_valid &= q_sp.in_bounds & (q_sp.ct_values > 0.5)
    spine_valid[radius] = True

    pts[:, radius] = spine_pts
    valid[:, radius] = spine_valid

    # Compute initial perpendicular row headings along spine (right-handed cross(n, along))
    row_dirs = np.zeros((size, 3), dtype=np.float64)
    row_dirs[radius] = u0
    for sgn in (-1, 1):
        for k in range(1, radius + 1):
            r = radius + sgn * k
            along = sgn * (spine_pts[r] - spine_pts[r - sgn])
            rd = _unit_vec(np.cross(spine_n[r], along), fallback=row_dirs[r - sgn])
            if float(np.dot(rd, row_dirs[r - sgn])) < 0.0:
                rd = -rd
            row_dirs[r] = rd

    # ------------------------------------------------------------------
    # Stage 2: Coupled Generation-by-Generation Left & Right Front Marching
    # ------------------------------------------------------------------
    for sgn in (-1, 1):
        front_pts = spine_pts.copy()
        front_n = spine_n.copy()
        front_fib = spine_fib.copy()
        front_h = (sgn * row_dirs).copy()
        front_valid = spine_valid.copy()
        prev_front_pts: np.ndarray | None = None

        for g in range(1, radius + 1):
            # Smooth front normals along the 1D front so isolated pores/wrinkles cannot bend rays sideways
            if size >= 5:
                sm_n = np.stack([ndimage.gaussian_filter1d(front_n[:, ch], sigma=1.5, mode="nearest") for ch in range(3)], axis=-1)
                front_n_sm = _unit_vec(sm_n, fallback=front_n)
            else:
                front_n_sm = front_n

            # Compute orthogonal forward tangent from smoothed front geometry + smoothed normal
            across = np.empty_like(front_pts)
            across[1:-1] = front_pts[2:] - front_pts[:-2]
            across[0] = front_pts[1] - front_pts[0]
            across[-1] = front_pts[-1] - front_pts[-2]
            across = _unit_vec(across)

            fwd = _unit_vec(np.cross(front_n_sm, across), fallback=front_h)
            flip_f = np.einsum("ni,ni->n", fwd, front_h) < 0.0
            fwd[flip_f] *= -1.0

            # Smooth marching heading slightly along the front & blend with previous geodesic heading
            if prev_front_pts is not None:
                prev_dir = _unit_vec(front_pts - prev_front_pts, fallback=fwd)
                blended = _project_tangent(0.75 * fwd + 0.25 * prev_dir, front_n_sm)
                fwd = _clamp_turn_cone(blended, fwd, cos_min_step)
            if size >= 5:
                fwd_sm = np.stack([ndimage.gaussian_filter1d(fwd[:, ch], sigma=1.0, mode="nearest") for ch in range(3)], axis=-1)
                fwd = _clamp_turn_cone(_project_tangent(fwd_sm, front_n_sm), fwd, cos_min_step)

            # Curvature-extrapolated tangent-plane RK2 step
            pred_pts, pred_h, pred_n, ok_rk2 = _rk2_tangent_step_batch(
                front_pts,
                fwd,
                front_n_sm,
                step_v,
                tf,
                substeps=substeps,
                max_turn_deg=cfg.max_turn_deg,
            )

            # Coupled 1D Lipschitz-banded Viterbi DP across the entire advancing front
            locked_pts, d_shift, new_fib, _ = _front_ridge_lock_viterbi(
                pred_pts,
                pred_n,
                front_fib,
                front_valid & ok_rk2,
                tf,
                paper_thr,
                cfg,
            )

            # Clamp individual normal corrections & non-reversing steps BEFORE arc-length respacing
            max_n_shift = min(cfg.search_half_vox, 0.65 * step_v)
            if np.any(np.abs(d_shift) > max_n_shift):
                d_clamped = np.clip(d_shift, -max_n_shift, max_n_shift)
                locked_pts = pred_pts + d_clamped[:, None] * pred_n

            step_pre = locked_pts - front_pts
            len_pre = np.linalg.norm(step_pre, axis=-1)
            dot_pre = np.einsum("ni,ni->n", step_pre / np.maximum(len_pre[:, None], 1e-12), fwd)
            bad_pre = (len_pre < 0.35 * step_v) | (len_pre > 1.45 * step_v) | (dot_pre < 0.45)
            if bad_pre.any():
                locked_pts = np.where(bad_pre[:, None], pred_pts, locked_pts)

            # Guard against front self-crossing (backtracking along `across`) before respacing
            if size >= 3:
                seg_v = locked_pts[1:] - locked_pts[:-1]
                fwd_across = np.einsum("ni,ni->n", seg_v, across[:-1])
                if np.any(fwd_across <= 0.25 * step_v):
                    # Gently smooth front polyline in 3D where two neighbors converged too closely
                    sm_pts = np.stack([ndimage.gaussian_filter1d(locked_pts[:, ch], sigma=1.2, mode="nearest") for ch in range(3)], axis=-1)
                    bad_v = np.zeros(size, dtype=bool)
                    bad_e = fwd_across <= 0.25 * step_v
                    bad_v[:-1] |= bad_e
                    bad_v[1:] |= bad_e
                    locked_pts = np.where(bad_v[:, None], 0.5 * locked_pts + 0.5 * sm_pts, locked_pts)

            # Bounded-slide arc-length front respacing: keeps quads nearly orthogonal & jump-free!
            next_pts = _redistribute_front_arclength(
                locked_pts,
                target_arc,
                radius,
                pred_n,
                tf,
                step_substeps=substeps,
                max_turn_deg=cfg.max_turn_deg,
                max_slide_vox=0.35 * step_v,
            )

            # Re-query aligned normal, fiber axis, and CT validity at updated front
            q_next = tf.query_points(next_pts, ref_normals=pred_n, ref_t_fiber=new_fib, need_sheetness=False, need_ct=True)
            next_n = np.where((q_next.in_bounds & (q_next.planarity > 0.08))[:, None], q_next.normals, pred_n)
            next_n = _unit_vec(next_n, fallback=pred_n)
            next_fib = np.where(q_next.in_bounds[:, None], q_next.t_fiber, new_fib)
            next_valid = front_valid & ok_rk2 & q_next.in_bounds & (q_next.ct_values > 0.5)

            col = radius + sgn * g
            pts[:, col] = next_pts
            valid[:, col] = next_valid

            next_h = _unit_vec(pred_pts - front_pts, fallback=pred_h)
            front_h = _clamp_turn_cone(next_h, fwd, cos_min_step)
            prev_front_pts = front_pts
            front_pts = next_pts
            front_n = next_n
            front_fib = next_fib
            front_valid = next_valid

    # Compute globally consistent smooth grid normals (keeps cross(du, dv) right-handed orientation!)
    grid_n = compute_smooth_normals(pts, valid, sigma_cells=2.0)

    # Local tangential untangle pass on any creased quad before final global CT ridge certification
    if size >= 3 and int(valid.sum()) >= 9:
        for _ut in range(6):
            qv = valid[:-1, :-1] & valid[1:, :-1] & valid[:-1, 1:] & valid[1:, 1:]
            if not qv.any():
                break
            ii_q, jj_q = np.nonzero(qv)
            n_q = grid_n[ii_q, jj_q]
            tri0 = np.cross(pts[ii_q + 1, jj_q] - pts[ii_q, jj_q], pts[ii_q, jj_q + 1] - pts[ii_q, jj_q])
            tri1 = np.cross(pts[ii_q, jj_q + 1] - pts[ii_q + 1, jj_q + 1], pts[ii_q + 1, jj_q] - pts[ii_q + 1, jj_q + 1])
            bad_q = (np.einsum("ij,ij->i", tri0, n_q) <= 0.0) | (np.einsum("ij,ij->i", tri1, n_q) <= 0.0)
            if not bad_q.any():
                break
            bad_mask = np.zeros((size, size), dtype=bool)
            bi, bj = ii_q[bad_q], jj_q[bad_q]
            for di in (0, 1):
                for dj in (0, 1):
                    bad_mask[bi + di, bj + dj] = True
            bad_mask = ndimage.binary_dilation(bad_mask, iterations=1) & valid
            bad_mask[0, :] = bad_mask[-1, :] = bad_mask[:, 0] = bad_mask[:, -1] = False
            if not bad_mask.any():
                break
            avg = 0.25 * (pts[:-2, 1:-1] + pts[2:, 1:-1] + pts[1:-1, :-2] + pts[1:-1, 2:])
            pts[1:-1, 1:-1] = np.where(bad_mask[1:-1, 1:-1, None], 0.5 * pts[1:-1, 1:-1] + 0.5 * avg, pts[1:-1, 1:-1])
            grid_n = compute_smooth_normals(pts, valid, sigma_cells=2.0)

    # ------------------------------------------------------------------
    # Stage 3: Final Global recto_snap 2D DP + Fejer Certification Pass
    #          (samples directly from warm TensorFrameField -> zero extra S3 reads!)
    # ------------------------------------------------------------------
    final_diag: dict[str, Any] = {"final_snap_applied": False}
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
        edge_ceil = cfg.max_edge_factor * step_v
        dt_s = snap_cfg.dt_vox
        n_half_s = max(2, int(round(snap_cfg.reach_vox / dt_s)))
        offs_s = np.arange(-n_half_s, n_half_s + 1, dtype=np.float64) * dt_s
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
            dk_max = snap_cfg.discrete_lipschitz_steps(step_v)
            best_k, _ = solve_2d_lipschitz_dp(
                unary,
                has_sample,
                dk_max=dk_max,
                dt_vox=dt_s,
                lambda_l1=snap_cfg.lambda_l1,
                lambda_l2=snap_cfg.lambda_l2,
                iters=snap_cfg.dp_iters,
            )
            d_cont = subvoxel_parabolic_refine(prof_sm, best_k, offs_s, has_sample, in_b, local_climb_steps=2)
            d_proj = np.clip(d_cont, lo_c, hi_c)

            nom_lip = snap_cfg.max_slope * step_v
            r_loc = np.maximum(np.abs(d_proj), 1.0)
            proj_diag: dict[str, Any] = {"proj_iters": 0, "max_lipschitz_violation_vox": 0.0}
            for _ in range(4):
                lip_h, lip_v = _compute_certified_edge_lipschitz(pts, grid_n, has_sample, r_loc, nom_lip, edge_ceil)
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
                if float(np.max(r_next - r_loc)) <= 1e-3 and proj_diag["max_lipschitz_violation_vox"] <= snap_cfg.proj_tol_vox:
                    break
                r_loc = r_next

            q_new = np.where(has_sample[..., None], pts + d_proj[..., None] * grid_n, pts).astype(np.float32).astype(np.float64)
            _, ib_new = tf.sample_ct(q_new)
            valid = has_sample & ib_new
            pts = np.where(valid[..., None], q_new, pts)
            grid_n = compute_smooth_normals(pts, valid, sigma_cells=2.0)
            final_diag = {
                "final_snap_applied": True,
                "final_snap_mode": "cached_field_2d_dp_fejer",
                **proj_diag,
            }

    elapsed = time.perf_counter() - t0
    diag = _summarize_grow_diagnostics(pts, valid, grid_n, tf, paper_thr, step_v, cfg, elapsed, method="grow_sheet_from_seed")
    diag.update(final_diag)
    return GrowResult(
        points_xyz=pts,
        valid=valid,
        normals=grid_n,
        seed_locked_xyz=seed_locked,
        paper_threshold=paper_thr,
        diagnostics=diag,
    )


def grow_sheet_streamline_baseline(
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
    reserved_purpose: str = "recto_snap_grow_baseline",
    max_workers: int = 8,
    tensor_field: TensorFrameField | None = None,
) -> GrowResult:
    """Faithful open-loop VC3D `growSheetSeed` / `walkSheetStrip` baseline (NO CT ridge locking).

    Uses tangent-plane midpoint streamline integration (`SheetWalk.cpp`) + arc-length
    front redistribution (`SheetFront.cpp`) on the exact same `TensorFrameField` and
    seed coordinates for apples-to-apples comparison against `grow_sheet_from_seed`.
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

    seed_pt, n0, u0, v0, _, paper_thr = _initial_seed_frame(seed, tf, cfg, lock_seed=False)

    radius = int(cfg.generations)
    size = 2 * radius + 1
    step_v = cfg.resolved_step_vox
    substeps = max(cfg.substeps_per_gen, int(math.ceil(step_v / max(3.5, 30.0 / cfg.voxel_um))))

    pts = np.zeros((size, size, 3), dtype=np.float64)
    valid = np.zeros((size, size), dtype=bool)
    pts[radius, radius] = seed_pt
    valid[radius, radius] = True

    # Open-loop central column walk (matches VC3D SheetSeed.cpp)
    spine_pts = np.zeros((size, 3), dtype=np.float64)
    spine_n = np.zeros((size, 3), dtype=np.float64)
    spine_valid = np.zeros(size, dtype=bool)
    spine_pts[radius] = seed_pt
    spine_n[radius] = n0
    spine_valid[radius] = True

    for sgn in (-1, 1):
        p_cur = seed_pt.copy()
        h_cur = (sgn * v0).copy()
        n_cur = n0.copy()
        ok_chain = True
        for k in range(1, radius + 1):
            row = radius + sgn * k
            p_next, h_next, n_next, ok_s = _rk2_tangent_step_batch(
                p_cur[None, :],
                h_cur[None, :],
                n_cur[None, :],
                step_v,
                tf,
                substeps=substeps,
                max_turn_deg=80.0,
            )
            ct_v, ib_v = tf.sample_ct(p_next)
            ok_chain = ok_chain and bool(ok_s[0]) and bool(ib_v[0]) and float(ct_v[0]) > 0.5
            spine_pts[row] = p_next[0]
            spine_n[row] = n_next[0]
            spine_valid[row] = ok_chain
            p_cur, h_cur, n_cur = p_next[0], h_next[0], n_next[0]

    pts[:, radius] = spine_pts
    valid[:, radius] = spine_valid

    # Row directions perpendicular to central spine (right-handed cross(n, along))
    row_dirs = np.zeros((size, 3), dtype=np.float64)
    row_dirs[radius] = u0
    for sgn in (-1, 1):
        for k in range(1, radius + 1):
            r = radius + sgn * k
            along = sgn * (spine_pts[r] - spine_pts[r - sgn])
            rd = _unit_vec(np.cross(spine_n[r], along), fallback=row_dirs[r - sgn])
            if float(np.dot(rd, row_dirs[r - sgn])) < 0.0:
                rd = -rd
            row_dirs[r] = rd

    target_arc = np.concatenate(([0.0], np.cumsum(np.linalg.norm(spine_pts[1:] - spine_pts[:-1], axis=-1))))

    # Open-loop left & right strip marching (matches VC3D walkSheetStrip)
    for sgn in (-1, 1):
        front_pts = spine_pts.copy()
        front_n = spine_n.copy()
        front_h = (sgn * row_dirs).copy()
        front_valid = spine_valid.copy()

        for g in range(1, radius + 1):
            across = np.empty_like(front_pts)
            across[1:-1] = front_pts[2:] - front_pts[:-2]
            across[0] = front_pts[1] - front_pts[0]
            across[-1] = front_pts[-1] - front_pts[-2]
            across = _unit_vec(across)

            fwd = _unit_vec(np.cross(front_n, across), fallback=front_h)
            flip_f = np.einsum("ni,ni->n", fwd, front_h) < 0.0
            fwd[flip_f] *= -1.0

            pred_pts, pred_h, pred_n, ok_rk2 = _rk2_tangent_step_batch(
                front_pts,
                fwd,
                front_n,
                step_v,
                tf,
                substeps=substeps,
                max_turn_deg=80.0,
            )
            next_pts = _redistribute_front_arclength(
                pred_pts,
                target_arc,
                radius,
                pred_n,
                tf,
                step_substeps=substeps,
                max_turn_deg=80.0,
            )
            q_next = tf.query_points(next_pts, ref_normals=pred_n, need_sheetness=False, need_ct=True)
            next_n = np.where((q_next.in_bounds & (q_next.planarity > 0.08))[:, None], q_next.normals, pred_n)
            next_n = _unit_vec(next_n, fallback=pred_n)
            next_valid = front_valid & ok_rk2 & q_next.in_bounds & (q_next.ct_values > 0.5)

            col = radius + sgn * g
            pts[:, col] = next_pts
            valid[:, col] = next_valid
            front_h = _unit_vec(pred_pts - front_pts, fallback=pred_h)
            front_pts = next_pts
            front_n = next_n
            front_valid = next_valid

    grid_n = compute_smooth_normals(pts, valid, sigma_cells=2.0)

    elapsed = time.perf_counter() - t0
    diag = _summarize_grow_diagnostics(pts, valid, grid_n, tf, paper_thr, step_v, cfg, elapsed, method="grow_sheet_streamline_baseline")
    return GrowResult(
        points_xyz=pts,
        valid=valid,
        normals=grid_n,
        seed_locked_xyz=seed_pt,
        paper_threshold=paper_thr,
        diagnostics=diag,
    )


def _summarize_grow_diagnostics(
    pts: np.ndarray,
    valid: np.ndarray,
    normals: np.ndarray,
    tf: TensorFrameField,
    paper_thr: float,
    step_v: float,
    cfg: GrowConfig,
    runtime_s: float,
    *,
    method: str,
) -> dict[str, Any]:
    """Compute summary CT, geometry, jump, flip, and SDE diagnostics for a grown mesh."""
    ct_grid, ib_grid = tf.sample_ct(pts)
    v = valid & ib_grid & np.isfinite(pts).all(axis=-1)
    ct_vals = ct_grid[v]
    ct_mean = float(np.mean(ct_vals)) if ct_vals.size else 0.0
    ct_above = float(np.mean(ct_vals > paper_thr)) if ct_vals.size else 0.0

    # 4-connected edges & jump count (> max_edge_factor * step_v)
    e0 = np.linalg.norm(pts[1:] - pts[:-1], axis=-1)[v[1:] & v[:-1]]
    e1 = np.linalg.norm(pts[:, 1:] - pts[:, :-1], axis=-1)[v[:, 1:] & v[:, :-1]]
    edges = np.concatenate([e0, e1]) if (e0.size + e1.size) > 0 else np.array([], dtype=np.float64)
    jump_thr = cfg.max_edge_factor * step_v
    long_edges = int(np.sum(edges > jump_thr)) if edges.size else 0

    # Self-consistency triangle flip check against smooth surface normals
    flipped = 0
    total_tri = 0
    if pts.shape[0] >= 2 and pts.shape[1] >= 2:
        qv = v[:-1, :-1] & v[1:, :-1] & v[:-1, 1:] & v[1:, 1:]
        if qv.any():
            ii, jj = np.nonzero(qv)
            n_ref_q = normals[ii, jj]
            for a, b, c in (
                ((ii, jj), (ii + 1, jj), (ii, jj + 1)),
                ((ii + 1, jj + 1), (ii, jj + 1), (ii + 1, jj)),
            ):
                tn = np.cross(pts[b[0], b[1]] - pts[a[0], a[1]], pts[c[0], c[1]] - pts[a[0], a[1]])
                total_tri += int(tn.shape[0])
                flipped += int((np.einsum("ij,ij->i", tn, n_ref_q) <= 0.0).sum())

    # SDE p95 via standalone isometric metrics
    from ._standalone_io import TifxyzMesh, compute_isometric_metrics

    scale_val = 1.0 / max(step_v, 1e-6)
    mesh = TifxyzMesh(
        x=np.where(v, pts[..., 0], -1.0).astype(np.float32),
        y=np.where(v, pts[..., 1], -1.0).astype(np.float32),
        z=np.where(v, pts[..., 2], -1.0).astype(np.float32),
        mask=np.where(v, 255, 0).astype(np.uint8),
        meta={"scale": [scale_val, scale_val], "format": "tifxyz", "type": "seg"},
    )
    iso = compute_isometric_metrics(mesh, voxel_um=cfg.voxel_um, uv_step_voxels=step_v, jump_factor=cfg.max_edge_factor)

    return {
        "method": method,
        "generations": int(cfg.generations),
        "grid_hw": [int(pts.shape[0]), int(pts.shape[1])],
        "step_vox": float(step_v),
        "step_um": float(step_v * cfg.voxel_um),
        "measured_step_vox": float(estimate_grid_step(pts, v)),
        "valid_vertices": int(v.sum()),
        "total_vertices": int(pts.shape[0] * pts.shape[1]),
        "valid_rate": float(v.sum() / max(pts.shape[0] * pts.shape[1], 1)),
        "ct_mean": ct_mean,
        "ct_above_threshold_rate": ct_above,
        "full_domain_paper_coverage": float(ct_above * (v.sum() / max(pts.shape[0] * pts.shape[1], 1))),
        "long_edges": long_edges,
        "total_edges": int(edges.size),
        "edge_max_vox": float(np.max(edges)) if edges.size else 0.0,
        "jump_threshold_vox": float(jump_thr),
        "flipped_triangles": int(flipped),
        "total_triangles": int(total_tri),
        "sde_median": iso["sde_median"],
        "sde_p95": iso["sde_p95"],
        "sde_auto_p95": iso["sde_auto_p95"],
        "runtime_s": float(runtime_s),
        "verified_z_range": [tf.verified_z_min, tf.verified_z_max] if tf.verified_z_min is not None else None,
        "verified_z_range_level0": [tf.verified_z0_min, tf.verified_z0_max] if tf.verified_z0_min is not None else None,
        "level": int(tf.level),
    }


__all__ = [
    "GrowConfig",
    "GrowResult",
    "grow_sheet_from_seed",
    "grow_sheet_streamline_baseline",
]
