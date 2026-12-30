"""Self-supervised CT-only Recto-Verso Bilayer Auto-Focus (`recto_autofocus`, ScrollFoliate v2.0).

Ancient Herculaneum papyrus is a ~50-90 um bilayer whose writing surface (recto ply)
has circumferential fibers perpendicular to the scroll's vertical z-axis, while its
backing (verso ply) has axial fibers parallel to z. Standard CT centerline snapping
locks onto the sheet intensity centroid, which can lie 8-18 um away from the crisp
recto fiber surface where carbon ink sits.

`autofocus_recto_surface` solves this strictly from raw CT (ZERO ink labels, ZERO
neural networks!):
  1. Sweeps micro-offsets `delta in [-delta_max_um, +delta_max_um]` (strictly bounded
     `< 0.45 * min_sep_um` when inter-wrap separation is provided, guaranteeing zero
     cross-wrap bleed per Marrow claim `recto_slab_no_crosswrap_bleed`).
  2. Extracts three purely physical raw-CT features on each flattened depth slice:
       (a) Paper interior indicator (`CT > paper_thr`) preventing air excursions,
       (b) 2D in-plane fiber sharpness (Sobel + Laplacian gradient energy),
       (c) 2D structure-tensor circumferential-vs-axial bilayer fiber orientation
           (`(E_recto - E_verso) / (E_recto + E_verso + eps)`).
  3. Selects a globally consistent ply bias `delta_ply*` across the sheet (preventing
     recto <-> verso sign flips) and solves a smooth local micro-offset `delta(u, v)`
     via C99 2D Lipschitz DP (`max_slope = 0.25`) + Fejer box projection.
  4. Returns `points_recto_xyz`, `offsets_um`, physically bounded `slab_offsets_um`,
     and full physical diagnostics (`ply_bias_um`, `sheet_fwhm_um`, sharpness & fiber
     orientation gain, verified z-range).
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass, field
from typing import Any

import numpy as np
from scipy import ndimage

from .normal_field import compute_smooth_normals, estimate_grid_step, otsu_nonzero_profiles
from .solver import (
    compute_focal_curvature_box,
    project_lipschitz_box_polytope,
    solve_2d_lipschitz_dp,
    subvoxel_parabolic_refine,
)
from .tensor_frame import TensorFrameConfig, TensorFrameField


@dataclass(frozen=True)
class AutoFocusConfig:
    """Scale-invariant physical-um configuration for CT-only bilayer recto auto-focus."""

    voxel_um: float = 2.4
    # Maximum micro-offset half-range around the input centerline (um).
    delta_max_um: float = 20.0
    # Micro-offset sweep spacing (um), clamped to produce >= 9 slices.
    delta_step_um: float = 3.0
    # Optional known minimum inter-wrap separation (um); enforces |delta| + slab_half <= 0.45 * min_sep_um.
    min_sep_um: float | None = None
    # Half-width of the physically bounded recto slab (um) returned in `slab_offsets_um`.
    slab_half_um: float = 18.0
    slab_slices: int = 7

    # Purely physical raw-CT feature weights (ZERO ink labels!).
    w_paper: float = 0.85
    w_sharpness: float = 1.25
    w_orient: float = 1.10
    w_air: float = 4.0
    # Anchor strength to global consistent ply bias delta_ply* (prevents recto<->verso flips).
    w_ply_prior: float = 1.15
    ply_huber_um: float = 8.0

    # Smoothness & C99 2D Lipschitz DP regularization (tight slope = 0.25).
    max_slope: float = 0.25
    lambda_l1: float = 0.08
    lambda_l2: float = 0.03
    dp_iters: int = 3
    feature_smooth_cells: float = 1.5
    tensor_smooth_cells: float = 2.5

    # Scroll vertical axial axis in world xyz (default +Z); recto fibers are circumferential (orthogonal).
    axial_axis_xyz: tuple[float, float, float] = (0.0, 0.0, 1.0)
    # Optional explicit recto fiber axis in world xyz (overrides axial projection when set).
    recto_axis_xyz: tuple[float, float, float] | None = None
    paper_threshold: float | None = None

    def validate(self) -> None:
        if not (math.isfinite(self.voxel_um) and self.voxel_um > 0.0):
            raise ValueError(f"voxel_um must be positive finite, got {self.voxel_um}")
        if not (math.isfinite(self.delta_max_um) and self.delta_max_um > 0.0):
            raise ValueError(f"delta_max_um must be positive finite, got {self.delta_max_um}")
        if not (math.isfinite(self.delta_step_um) and self.delta_step_um > 0.0):
            raise ValueError(f"delta_step_um must be positive finite, got {self.delta_step_um}")
        if self.min_sep_um is not None and not (math.isfinite(self.min_sep_um) and self.min_sep_um > 0.0):
            raise ValueError(f"min_sep_um must be positive finite when set, got {self.min_sep_um}")
        if not (math.isfinite(self.slab_half_um) and self.slab_half_um >= 0.0):
            raise ValueError(f"slab_half_um must be non-negative finite, got {self.slab_half_um}")
        if self.slab_slices < 1:
            raise ValueError(f"slab_slices must be >= 1, got {self.slab_slices}")
        if not (math.isfinite(self.max_slope) and self.max_slope > 0.0):
            raise ValueError(f"max_slope must be positive finite, got {self.max_slope}")
        ax_n = float(np.linalg.norm(np.asarray(self.axial_axis_xyz, dtype=np.float64)))
        if ax_n <= 1e-9:
            raise ValueError(f"axial_axis_xyz must be nonzero, got {self.axial_axis_xyz}")


@dataclass
class AutoFocusResult:
    """Output of self-supervised CT-only bilayer recto auto-focus."""

    points_recto_xyz: np.ndarray   # (H, W, 3) float64 recto-focused 3D surface
    offsets_um: np.ndarray         # (H, W) float64 signed normal shift (um)
    slab_offsets_um: np.ndarray    # (S,) float64 physically bounded slab offsets around recto surface
    normals: np.ndarray            # (H, W, 3) float64 unit surface normals
    valid: np.ndarray              # (H, W) bool valid vertex mask
    paper_threshold: float
    diagnostics: dict[str, Any] = field(default_factory=dict)


def _compute_local_tangent_recto_dirs(
    pts: np.ndarray,
    normals: np.ndarray,
    valid: np.ndarray,
    axial_axis: np.ndarray,
    recto_axis: np.ndarray | None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute per-vertex 2D grid-coordinate unit vector `(c_u, c_v)` of recto fibers and confidence mask.

    Returns `(a_u, a_v, has_orient)` where `(a_u, a_v)` is the unit direction in `(row, col)`
    coordinates PERPENDICULAR to the recto fibers (i.e., the gradient direction of recto fibers!).
    """
    h, w, _ = pts.shape
    a_u = np.zeros((h, w), dtype=np.float64)
    a_v = np.zeros((h, w), dtype=np.float64)
    has_orient = np.zeros((h, w), dtype=bool)
    if h < 3 or w < 3 or not valid.any():
        return a_u, a_v, has_orient

    # Finite-difference grid tangents du (along row axis 0) and dv (along col axis 1)
    du = np.zeros_like(pts)
    du[1:-1, :] = 0.5 * (pts[2:, :] - pts[:-2, :])
    du[0, :] = pts[1, :] - pts[0, :]
    du[-1, :] = pts[-1, :] - pts[-2, :]

    dv = np.zeros_like(pts)
    dv[:, 1:-1] = 0.5 * (pts[:, 2:] - pts[:, :-2])
    dv[:, 0] = pts[:, 1] - pts[:, 0]
    dv[:, -1] = pts[:, -1] - pts[:, -2]

    # Orthonormal tangent frame (b_u, b_v) aligned with (du, dv)
    b_u = du - np.einsum("ijk,ijk->ij", du, normals)[..., None] * normals
    bu_n = np.linalg.norm(b_u, axis=-1, keepdims=True)
    b_u = np.where(bu_n > 1e-8, b_u / np.maximum(bu_n, 1e-12), np.array([1.0, 0.0, 0.0]))
    b_v_raw = np.cross(normals, b_u)
    bv_n = np.linalg.norm(b_v_raw, axis=-1, keepdims=True)
    b_v = np.where(bv_n > 1e-8, b_v_raw / np.maximum(bv_n, 1e-12), np.array([0.0, 1.0, 0.0]))
    # Align b_v with dv so positive v matches positive col index
    flip_v = np.einsum("ijk,ijk->ij", b_v, dv) < 0.0
    b_v = np.where(flip_v[..., None], -b_v, b_v)

    if recto_axis is not None:
        r_ax = recto_axis / max(float(np.linalg.norm(recto_axis)), 1e-12)
        # Project recto fiber axis onto tangent plane -> gradient direction is orthogonal to recto fiber
        r_tan = r_ax[None, None, :] - np.einsum("ijk,k->ij", normals, r_ax)[..., None] * normals
        rn = np.linalg.norm(r_tan, axis=-1)
        ok = valid & (rn > 0.25)
        r_unit = np.where(ok[..., None], r_tan / np.maximum(rn[..., None], 1e-12), 0.0)
        cu = np.einsum("ijk,ijk->ij", r_unit, b_u)
        cv = np.einsum("ijk,ijk->ij", r_unit, b_v)
        # Gradient of recto fibers is perpendicular to (cu, cv): (-cv, cu)
        a_u = np.where(ok, -cv, 0.0)
        a_v = np.where(ok, cu, 0.0)
        has_orient = ok
    else:
        ax = axial_axis / max(float(np.linalg.norm(axial_axis)), 1e-12)
        # Project scroll axial direction onto tangent plane:
        # Circumferential recto fibers are perpendicular to axial, so recto fiber gradients point ALONG axial!
        a_tan = ax[None, None, :] - np.einsum("ijk,k->ij", normals, ax)[..., None] * normals
        an = np.linalg.norm(a_tan, axis=-1)
        ok = valid & (an > 0.25)
        a_unit = np.where(ok[..., None], a_tan / np.maximum(an[..., None], 1e-12), 0.0)
        a_u = np.where(ok, np.einsum("ijk,ijk->ij", a_unit, b_u), 0.0)
        a_v = np.where(ok, np.einsum("ijk,ijk->ij", a_unit, b_v), 0.0)
        has_orient = ok

    norm_a = np.hypot(a_u, a_v)
    has_orient &= norm_a > 1e-6
    a_u = np.where(has_orient, a_u / np.maximum(norm_a, 1e-12), 0.0)
    a_v = np.where(has_orient, a_v / np.maximum(norm_a, 1e-12), 0.0)
    return a_u, a_v, has_orient


def _estimate_fwhm_um(mean_ct_profile: np.ndarray, offsets_um: np.ndarray, baseline_ct: float) -> float | None:
    """Estimate physical papyrus sheet FWHM (um) from the depth-averaged raw CT profile."""
    if offsets_um.size < 3:
        return None
    prof = np.asarray(mean_ct_profile, dtype=np.float64) - float(baseline_ct)
    peak = float(np.max(prof))
    if peak <= 1.0:
        return None
    half = 0.5 * peak
    above = prof >= half
    if not above.any():
        return None
    idx = np.flatnonzero(above)
    step = float(offsets_um[1] - offsets_um[0])
    # Linear interpolation at both crossings when inside sweep window
    i_lo = int(idx[0])
    i_hi = int(idx[-1])
    if i_lo > 0:
        denom = max(prof[i_lo] - prof[i_lo - 1], 1e-9)
        x_lo = float(offsets_um[i_lo - 1]) + step * ((half - prof[i_lo - 1]) / denom)
    else:
        x_lo = float(offsets_um[0])
    if i_hi < offsets_um.size - 1:
        denom = max(prof[i_hi] - prof[i_hi + 1], 1e-9)
        x_hi = float(offsets_um[i_hi]) + step * ((prof[i_hi] - half) / denom)
    else:
        x_hi = float(offsets_um[-1])
    return max(0.0, float(x_hi - x_lo))


def autofocus_recto_surface(
    points_xyz: np.ndarray,
    valid: np.ndarray,
    normals: np.ndarray | None,
    zarr_client_or_vol: Any,
    origin_xyz: np.ndarray | None = None,
    cfg: AutoFocusConfig | None = None,
    *,
    scroll: str | None = None,
    volume_id: str | None = None,
    level: int = 0,
    z_scale: float | str | None = None,
    z_offset: float | str | None = None,
    z_shape: int | None = None,
    reserved_purpose: str = "recto_snap_autofocus",
    max_workers: int = 8,
    tensor_field: TensorFrameField | None = None,
    use_native: bool = True,
) -> AutoFocusResult:
    """Self-supervised raw-CT-only bilayer recto auto-focus around a surface grid.

    ZERO ink labels, ZERO neural nets — uses ONLY raw CT paper interior, 2D in-plane
    fiber sharpness, and 2D structure-tensor circumferential-vs-axial fiber orientation.
    Enforces fail-closed level-0-scaled reserved-region checks before any CT read.
    """
    t0 = time.perf_counter()
    cfg = cfg or AutoFocusConfig()
    cfg.validate()

    pts = np.asarray(points_xyz, dtype=np.float64)
    if pts.ndim != 3 or pts.shape[-1] != 3:
        raise ValueError(f"points_xyz must have shape (H, W, 3), got {pts.shape}")
    h, w, _ = pts.shape
    v_mask = np.asarray(valid, dtype=bool) & np.isfinite(pts).all(axis=-1)

    if normals is None:
        nrm = compute_smooth_normals(pts, v_mask, sigma_cells=2.0)
    else:
        nrm = np.asarray(normals, dtype=np.float64)
        nrm = nrm / np.maximum(np.linalg.norm(nrm, axis=-1, keepdims=True), 1e-12)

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
            cfg=TensorFrameConfig(voxel_um=cfg.voxel_um),
            level=level,
            max_workers=max_workers,
            scroll=scroll,
            volume_id=volume_id,
            z_scale=z_scale,
            z_offset=z_offset,
            z_shape=z_shape,
            reserved_purpose=reserved_purpose,
            use_native=use_native,
        )

    # Physical cross-wrap separation bound (Marrow claim `recto_slab_no_crosswrap_bleed`)
    delta_max_um = float(cfg.delta_max_um)
    slab_half_um = float(cfg.slab_half_um)
    if cfg.min_sep_um is not None:
        budget_um = 0.44 * float(cfg.min_sep_um)
        delta_max_um = min(delta_max_um, budget_um)
        if delta_max_um + slab_half_um > budget_um:
            slab_half_um = max(0.0, budget_um - delta_max_um)

    # Fail-closed z-envelope reserved check BEFORE any CT reads
    delta_max_vox = delta_max_um / cfg.voxel_um
    if tf.enforce_reserved and v_mask.any():
        vpts = pts[v_mask]
        margin_z = delta_max_vox + 4.0
        z0_w = max(0, int(math.floor(float(vpts[:, 2].min()) - margin_z)))
        z1_w = min(
            int(round(tf.origin_xyz[2])) + tf.shape_zyx[0],
            int(math.ceil(float(vpts[:, 2].max()) + margin_z)),
        )
        if z1_w <= z0_w:
            z1_w = z0_w + 1
        tf.check_z_range_allowed(z0_w, z1_w)

    slab_offsets_um = (
        np.linspace(-slab_half_um, slab_half_um, int(cfg.slab_slices), dtype=np.float64)
        if int(cfg.slab_slices) > 1
        else np.array([0.0], dtype=np.float64)
    )

    if not v_mask.any():
        return AutoFocusResult(
            points_recto_xyz=pts.copy(),
            offsets_um=np.zeros((h, w), dtype=np.float64),
            slab_offsets_um=slab_offsets_um,
            normals=nrm,
            valid=v_mask,
            paper_threshold=float(cfg.paper_threshold or 80.0),
            diagnostics={
                "ply_bias_um": 0.0,
                "sheet_fwhm_um": None,
                "sharpness_before": 0.0,
                "sharpness_after": 0.0,
                "sharpness_gain": 0.0,
                "fiber_orient_before": 0.0,
                "fiber_orient_after": 0.0,
                "fiber_orient_gain": 0.0,
                "delta_max_um": delta_max_um,
                "slab_half_um": slab_half_um,
                "runtime_s": float(time.perf_counter() - t0),
                "verified_z_range": [tf.verified_z_min, tf.verified_z_max] if tf.verified_z_min is not None else None,
                "verified_z_range_level0": [tf.verified_z0_min, tf.verified_z0_max] if tf.verified_z0_min is not None else None,
                "level": int(tf.level),
            },
        )

    # Micro-offset sweep grid (centered symmetrically at 0)
    step_um = min(float(cfg.delta_step_um), delta_max_um / 4.0)
    step_um = max(step_um, 0.5)
    n_half = max(4, int(round(delta_max_um / step_um)))
    offs_um = np.linspace(-delta_max_um, delta_max_um, 2 * n_half + 1, dtype=np.float64)
    offs_vox = offs_um / cfg.voxel_um
    dt_vox = float(offs_vox[1] - offs_vox[0])
    k_len = offs_um.size
    k_zero = n_half

    # Sample all K depth slices from raw CT ONLY
    ct_stack = np.zeros((h, w, k_len), dtype=np.float32)
    in_b = np.zeros((h, w, k_len), dtype=bool)
    for k in range(k_len):
        pk = pts + offs_vox[k] * nrm
        ct_k, ib_k = tf.sample_ct(pk)
        ct_stack[:, :, k] = ct_k
        in_b[:, :, k] = v_mask & ib_k

    has_any = v_mask & in_b.any(axis=-1)
    paper_thr = (
        float(cfg.paper_threshold)
        if cfg.paper_threshold is not None
        else otsu_nonzero_profiles(ct_stack[in_b])
    )
    above = ct_stack[in_b & (ct_stack > paper_thr)]
    hi_ref = float(np.percentile(above, 90)) if above.size >= 16 else float(paper_thr + 40.0)
    span = max(hi_ref - paper_thr, 15.0)
    baseline_ct = float(np.percentile(ct_stack[in_b], 10)) if in_b.any() else 0.0

    # Local 2D tangent orientation target (circumferential recto vs axial verso)
    axial_vec = np.asarray(cfg.axial_axis_xyz, dtype=np.float64)
    recto_vec = None if cfg.recto_axis_xyz is None else np.asarray(cfg.recto_axis_xyz, dtype=np.float64)
    a_u, a_v, has_orient = _compute_local_tangent_recto_dirs(pts, nrm, v_mask, axial_vec, recto_vec)
    # Interior valid mask (1-pixel eroded when possible so borders don't distort Sobel/Laplacian)
    if h >= 5 and w >= 5:
        interior = ndimage.binary_erosion(v_mask, iterations=1)
        if not interior.any():
            interior = v_mask
    else:
        interior = v_mask

    sharp_stack = np.zeros((h, w, k_len), dtype=np.float64)
    orient_stack = np.zeros((h, w, k_len), dtype=np.float64)

    # Fill invalid pixels smoothly per slice before 2D derivatives to avoid step-edge artifacts
    need_fill = ~v_mask
    fill_idx = (
        ndimage.distance_transform_edt(need_fill, return_distances=False, return_indices=True)
        if (need_fill.any() and v_mask.any())
        else None
    )

    f_sig = max(0.5, float(cfg.feature_smooth_cells))
    t_sig = max(1.0, float(cfg.tensor_smooth_cells))

    for k in range(k_len):
        sl = ct_stack[:, :, k].astype(np.float64)
        if fill_idx is not None:
            sl = sl[tuple(fill_idx)]

        # 2D in-plane fiber sharpness: Sobel gradient + Laplacian energy
        gu = ndimage.sobel(sl, axis=0, mode="nearest") / 4.0
        gv = ndimage.sobel(sl, axis=1, mode="nearest") / 4.0
        lap = ndimage.laplace(sl, mode="nearest")
        sh_raw = np.hypot(gu, gv) + 0.35 * np.abs(lap)
        sharp_stack[:, :, k] = ndimage.gaussian_filter(sh_raw, sigma=f_sig, mode="nearest")

        # 2D structure tensor T = G_t * (grad I outer grad I) -> circumferential vs axial energy
        if has_orient.any():
            tuu = ndimage.gaussian_filter(gu * gu, sigma=t_sig, mode="nearest")
            tuv = ndimage.gaussian_filter(gu * gv, sigma=t_sig, mode="nearest")
            tvv = ndimage.gaussian_filter(gv * gv, sigma=t_sig, mode="nearest")
            # E_recto = a^T T a (gradient perpendicular to circumferential recto fibers)
            e_recto = a_u * a_u * tuu + 2.0 * a_u * a_v * tuv + a_v * a_v * tvv
            # E_verso = c^T T c where c = (-a_v, a_u)
            e_verso = a_v * a_v * tuu - 2.0 * a_u * a_v * tuv + a_u * a_u * tvv
            ori = (e_recto - e_verso) / (e_recto + e_verso + 1e-6)
            orient_stack[:, :, k] = np.where(has_orient, np.clip(ori, -1.0, 1.0), 0.0)

    # Normalize sharpness robustly across all valid depth samples
    sh_vals = sharp_stack[in_b & (ct_stack > paper_thr)]
    if sh_vals.size < 16:
        sh_vals = sharp_stack[in_b]
    sh_ref = float(np.percentile(sh_vals, 90)) if sh_vals.size >= 8 else 1.0
    sh_norm = np.clip(sharp_stack / max(sh_ref, 1e-6), 0.0, 2.5)

    i_norm = np.clip((ct_stack.astype(np.float64) - paper_thr) / span, -2.0, 2.0)
    below = np.maximum(0.0, paper_thr - ct_stack.astype(np.float64)) / span
    air_pen = np.where(ct_stack <= paper_thr, 1.0 + below, 0.0)
    air_pen = np.where(ct_stack <= 0.5, air_pen + 3.0, air_pen)

    # Global consistent ply bias selection across valid interior pixels (prevents recto<->verso flips!)
    global_scores = np.full(k_len, -1e9, dtype=np.float64)
    mean_ct_prof = np.zeros(k_len, dtype=np.float64)
    for k in range(k_len):
        mk = interior & in_b[:, :, k]
        if not mk.any():
            mk = in_b[:, :, k]
        if not mk.any():
            continue
        mean_ct_prof[k] = float(np.mean(ct_stack[mk, k]))
        sc_k = (
            cfg.w_paper * i_norm[mk, k]
            + cfg.w_sharpness * sh_norm[mk, k]
            + cfg.w_orient * orient_stack[mk, k]
            - cfg.w_air * air_pen[mk, k]
            - 0.15 * ((offs_um[k] / max(delta_max_um, 1e-6)) ** 2)
        )
        global_scores[k] = float(np.mean(sc_k))

    k_ply = int(np.argmax(global_scores))
    ply_bias_um = float(offs_um[k_ply])
    if 0 < k_ply < k_len - 1:
        ym, y0, yp = global_scores[k_ply - 1], global_scores[k_ply], global_scores[k_ply + 1]
        denom = ym - 2.0 * y0 + yp
        if denom < -1e-9 and y0 >= ym and y0 >= yp:
            delta_sub = float(np.clip(0.5 * (ym - yp) / denom, -0.5, 0.5))
            ply_bias_um = float(offs_um[k_ply] + delta_sub * (offs_um[1] - offs_um[0]))
    ply_bias_um = float(np.clip(ply_bias_um, -0.90 * delta_max_um, 0.90 * delta_max_um))

    # Build local 2D DP unary anchored gently to global ply bias `ply_bias_um`
    diff_ply = offs_um[None, None, :] - ply_bias_um
    hub_d = max(float(cfg.ply_huber_um), 1.0)
    ad = np.abs(diff_ply)
    ply_prior = np.where(ad <= hub_d, 0.5 * (diff_ply * diff_ply) / (hub_d * hub_d), (ad / hub_d) - 0.5)

    unary = (
        -cfg.w_paper * i_norm
        - cfg.w_sharpness * sh_norm
        - cfg.w_orient * orient_stack
        + cfg.w_air * air_pen
        + cfg.w_ply_prior * ply_prior
    )
    if not in_b.all():
        unary = np.where(in_b, unary, cfg.w_air * 2.5 + cfg.w_ply_prior * ply_prior)

    # Solve smooth local micro-offset delta(u, v) via C99 2D Lipschitz DP (tight slope = 0.25)
    step_vox = estimate_grid_step(pts, has_any)
    dk_max = max(1, min(k_len - 1, int(math.floor((cfg.max_slope * step_vox) / max(dt_vox, 1e-6)))))
    best_k, _ = solve_2d_lipschitz_dp(
        unary.astype(np.float32),
        has_any,
        dk_max=dk_max,
        dt_vox=dt_vox,
        lambda_l1=cfg.lambda_l1,
        lambda_l2=cfg.lambda_l2,
        iters=cfg.dp_iters,
        use_native=use_native,
    )

    # Sub-voxel parabolic refinement on negative unary energy
    d_cont_vox = subvoxel_parabolic_refine(-unary, best_k, offs_vox, has_any, in_b, local_climb_steps=0)
    # Intersect physical [-delta_max_vox, +delta_max_vox] with focal-caustic curvature box to avoid flips
    lo_foc, hi_foc = compute_focal_curvature_box(pts, nrm, has_any, delta_max_vox, focal_gamma=0.25)
    lo_box = np.maximum(-delta_max_vox, lo_foc)
    hi_box = np.minimum(+delta_max_vox, hi_foc)
    inv_box = lo_box > hi_box
    if inv_box.any():
        mid_b = np.clip(0.5 * (lo_box + hi_box), -delta_max_vox, delta_max_vox)
        lo_box = np.where(inv_box, mid_b, lo_box)
        hi_box = np.where(inv_box, mid_b, hi_box)

    nom_lip = cfg.max_slope * step_vox
    lip_h = np.full((h, max(w - 1, 0)), nom_lip, dtype=np.float64)
    lip_v = np.full((max(h - 1, 0), w), nom_lip, dtype=np.float64)

    d_proj_vox, proj_diag = project_lipschitz_box_polytope(
        d_cont_vox,
        has_any,
        lip_h=lip_h,
        lip_v=lip_v,
        lower=lo_box,
        upper=hi_box,
        max_iters=60,
        tol=1e-4,
        prioritize_lipschitz_final=False,
        use_native=use_native,
    )
    d_proj_vox = np.where(has_any, np.clip(d_proj_vox, lo_box, hi_box), 0.0)
    points_recto = np.where(has_any[..., None], pts + d_proj_vox[..., None] * nrm, pts)

    # Local post-shift topology guard (<2 ms): eliminate any new flipped triangles or long edges
    # introduced by normal displacement on curved/creased quads via local offset damping.
    damped_mask = np.zeros((h, w), dtype=bool)
    post_af_flips = 0
    post_af_long = 0
    if h >= 2 and w >= 2 and has_any.any():
        pts_in_f = pts.astype(np.float32).astype(np.float64)
        eh_in = np.linalg.norm(pts_in_f[:, 1:] - pts_in_f[:, :-1], axis=-1)
        ev_in = np.linalg.norm(pts_in_f[1:, :] - pts_in_f[:-1, :], axis=-1)
        # Never allow autofocus to stretch an already-longish edge (> 1.90 * step_vox) longer than
        # input (prevents new long edges even when measured step_vox exceeds nominal step_vox!).
        eh_ceil = np.where(eh_in <= 1.90 * step_vox, 1.92 * step_vox, eh_in + 1e-4)
        ev_ceil = np.where(ev_in <= 1.90 * step_vox, 1.92 * step_vox, ev_in + 1e-4)
        eh_ok = has_any[:, :-1] & has_any[:, 1:]
        ev_ok = has_any[:-1, :] & has_any[1:, :]
        qv = has_any[:-1, :-1] & has_any[1:, :-1] & has_any[:-1, 1:] & has_any[1:, 1:]
        ii_q, jj_q = np.nonzero(qv)

        for it_g in range(14):
            pr_f = points_recto.astype(np.float32).astype(np.float64)
            offend_flip = np.zeros((h, w), dtype=bool)
            offend_edge = np.zeros((h, w), dtype=bool)

            if ii_q.size > 0:
                n_chk = compute_smooth_normals(pr_f, has_any, sigma_cells=2.0)
                nq = n_chk[ii_q, jj_q]
                t0_q = np.cross(pr_f[ii_q + 1, jj_q] - pr_f[ii_q, jj_q], pr_f[ii_q, jj_q + 1] - pr_f[ii_q, jj_q])
                t1_q = np.cross(pr_f[ii_q, jj_q + 1] - pr_f[ii_q + 1, jj_q + 1], pr_f[ii_q + 1, jj_q] - pr_f[ii_q + 1, jj_q + 1])
                f0 = np.einsum("ij,ij->i", t0_q, nq) <= 0.0
                f1 = np.einsum("ij,ij->i", t1_q, nq) <= 0.0
                post_af_flips = int(f0.sum() + f1.sum())
                fq = f0 | f1
                if fq.any():
                    bi, bj = ii_q[fq], jj_q[fq]
                    for di in (0, 1):
                        for dj in (0, 1):
                            offend_flip[bi + di, bj + dj] = True
            else:
                post_af_flips = 0

            bh = eh_ok & (np.linalg.norm(pr_f[:, 1:] - pr_f[:, :-1], axis=-1) > eh_ceil)
            bv = ev_ok & (np.linalg.norm(pr_f[1:, :] - pr_f[:-1, :], axis=-1) > ev_ceil)
            post_af_long = int(bh.sum()) + int(bv.sum())
            if bh.any():
                offend_edge[:, :-1] |= bh
                offend_edge[:, 1:] |= bh
            if bv.any():
                offend_edge[:-1, :] |= bv
                offend_edge[1:, :] |= bv

            offend_flip &= has_any
            offend_edge &= has_any
            offend = offend_flip | offend_edge
            if not offend.any():
                break

            if it_g < 5:
                d_proj_vox = np.where(offend, 0.5 * d_proj_vox, d_proj_vox)
                damped_mask |= offend
            elif it_g == 5:
                d_proj_vox = np.where(offend, 0.0, d_proj_vox)
                damped_mask |= offend
            else:
                # Zero offending edge endpoints directly; only expand neighborhood dilation for flips
                # (covering sigma_cells=2.0 smooth-normal support when shifted neighbors tilt a quad).
                to_zero = offend_edge.copy()
                if offend_flip.any():
                    rad = min(it_g - 5, 6)
                    to_zero |= ndimage.binary_dilation(offend_flip, iterations=rad) & has_any
                d_proj_vox = np.where(to_zero, 0.0, d_proj_vox)
                damped_mask |= to_zero
            points_recto = np.where(has_any[..., None], pts + d_proj_vox[..., None] * nrm, pts)

        # Final flip/edge recount on settled float32 coordinates
        pr_f = points_recto.astype(np.float32).astype(np.float64)
        if ii_q.size > 0:
            n_chk = compute_smooth_normals(pr_f, has_any, sigma_cells=2.0)
            nq = n_chk[ii_q, jj_q]
            t0_q = np.cross(pr_f[ii_q + 1, jj_q] - pr_f[ii_q, jj_q], pr_f[ii_q, jj_q + 1] - pr_f[ii_q, jj_q])
            t1_q = np.cross(pr_f[ii_q, jj_q + 1] - pr_f[ii_q + 1, jj_q + 1], pr_f[ii_q + 1, jj_q] - pr_f[ii_q + 1, jj_q + 1])
            post_af_flips = int((np.einsum("ij,ij->i", t0_q, nq) <= 0.0).sum() + (np.einsum("ij,ij->i", t1_q, nq) <= 0.0).sum())
        post_af_long = int((eh_ok & (np.linalg.norm(pr_f[:, 1:] - pr_f[:, :-1], axis=-1) > eh_ceil)).sum()) + int(
            (ev_ok & (np.linalg.norm(pr_f[1:, :] - pr_f[:-1, :], axis=-1) > ev_ceil)).sum()
        )

    offsets_um = d_proj_vox * cfg.voxel_um
    nrm_out = compute_smooth_normals(points_recto, has_any, sigma_cells=2.0)
    if has_any.any() and float(np.median(np.einsum("ijk,ijk->ij", nrm_out, nrm)[has_any])) < 0.0:
        nrm_out = -nrm_out

    # Evaluate physical sharpness & bilayer fiber orientation BEFORE (at delta=0) vs AFTER (at delta*)
    eval_mask = interior & has_any
    if not eval_mask.any():
        eval_mask = has_any

    sharp_before = float(np.mean(sharp_stack[eval_mask, k_zero]))
    orient_before = float(np.mean(orient_stack[eval_mask, k_zero])) if has_orient.any() else 0.0

    # Sample final recto slice to measure exact post-autofocus 2D sharpness & fiber orientation
    ct_after, ib_after = tf.sample_ct(points_recto)
    sl_after = ct_after.astype(np.float64)
    if fill_idx is not None:
        sl_after = sl_after[tuple(fill_idx)]
    gu_a = ndimage.sobel(sl_after, axis=0, mode="nearest") / 4.0
    gv_a = ndimage.sobel(sl_after, axis=1, mode="nearest") / 4.0
    lap_a = ndimage.laplace(sl_after, mode="nearest")
    sh_after_map = ndimage.gaussian_filter(np.hypot(gu_a, gv_a) + 0.35 * np.abs(lap_a), sigma=f_sig, mode="nearest")
    sharp_after = float(np.mean(sh_after_map[eval_mask]))

    if has_orient.any():
        tuu_a = ndimage.gaussian_filter(gu_a * gu_a, sigma=t_sig, mode="nearest")
        tuv_a = ndimage.gaussian_filter(gu_a * gv_a, sigma=t_sig, mode="nearest")
        tvv_a = ndimage.gaussian_filter(gv_a * gv_a, sigma=t_sig, mode="nearest")
        er_a = a_u * a_u * tuu_a + 2.0 * a_u * a_v * tuv_a + a_v * a_v * tvv_a
        ev_a = a_v * a_v * tuu_a - 2.0 * a_u * a_v * tuv_a + a_u * a_u * tvv_a
        ori_a = np.where(has_orient, np.clip((er_a - ev_a) / (er_a + ev_a + 1e-6), -1.0, 1.0), 0.0)
        orient_after = float(np.mean(ori_a[eval_mask & has_orient])) if (eval_mask & has_orient).any() else 0.0
    else:
        orient_after = 0.0

    fwhm_um = _estimate_fwhm_um(mean_ct_prof, offs_um, baseline_ct)
    off_valid = offsets_um[has_any]
    elapsed = time.perf_counter() - t0

    diagnostics: dict[str, Any] = {
        "ply_bias_um": float(ply_bias_um),
        "sheet_fwhm_um": fwhm_um,
        "sharpness_before": float(sharp_before),
        "sharpness_after": float(sharp_after),
        "sharpness_gain": float(sharp_after - sharp_before),
        "sharpness_ratio": float(sharp_after / max(sharp_before, 1e-6)),
        "fiber_orient_before": float(orient_before),
        "fiber_orient_after": float(orient_after),
        "fiber_orient_gain": float(orient_after - orient_before),
        "has_bilayer_orientation": bool(has_orient.any()),
        "offset_median_um": float(np.median(off_valid)) if off_valid.size else 0.0,
        "offset_p95_abs_um": float(np.percentile(np.abs(off_valid), 95)) if off_valid.size else 0.0,
        "delta_max_um": float(delta_max_um),
        "slab_half_um": float(slab_half_um),
        "sweep_slices": int(k_len),
        "ct_mean_before": float(np.mean(ct_stack[eval_mask, k_zero])),
        "ct_mean_after": float(np.mean(ct_after[eval_mask & ib_after])) if (eval_mask & ib_after).any() else 0.0,
        "damped_vertices": int(damped_mask.sum()),
        "post_autofocus_flips": int(post_af_flips),
        "post_autofocus_long_edges": int(post_af_long),
        "runtime_s": float(elapsed),
        "verified_z_range": [tf.verified_z_min, tf.verified_z_max] if tf.verified_z_min is not None else None,
        "verified_z_range_level0": [tf.verified_z0_min, tf.verified_z0_max] if tf.verified_z0_min is not None else None,
        "level": int(tf.level),
        **proj_diag,
    }

    return AutoFocusResult(
        points_recto_xyz=points_recto,
        offsets_um=offsets_um,
        slab_offsets_um=slab_offsets_um,
        normals=nrm_out,
        valid=has_any,
        paper_threshold=paper_thr,
        diagnostics=diagnostics,
    )


__all__ = [
    "AutoFocusConfig",
    "AutoFocusResult",
    "autofocus_recto_surface",
]
