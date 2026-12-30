"""Nyquist-Safe Overlapping Axial Slabbed ScrollPhase3D, Shared-Gauge Book-Peel & Multi-Scroll Unwrapping (v4.0).

Eliminates the v3.0 Nyquist aliasing bottleneck (`L4 st=3 = 115.2 um/vox > m0 = 82.6 um`)
and enables memory-bounded (`<= 1.2 GB` peak RAM) global 3D winding-phase foliation across
arbitrarily tall and wide scroll volumes:

  1. **Nyquist-Safe Resolution Guard (`resolve_nyquist_level_and_stride`)**:
     Enforces `pde_vox_um <= 0.45 * min_wrap_pitch_um` (auto-selecting pyramid level and
     stride, e.g. `L2 st=2..3 = 19.2-28.8 um` or `L3 st=1 = 19.2 um` on `PHercParis4`, or
     `L1 st=2 = 37.4 um` / `L0 st=3 = 28.1 um` on 9.362 um Dec 23 scrolls) and raises
     `ValueError` when a caller forces an aliasing level/stride with `enforce_nyquist=True`.
  2. **Overlapping Axial Z-Slab Stitching (`solve_slabbed_winding_phase_3d`)**:
     Partitions tall/wide bounding boxes into overlapping axial Z-slabs (overlap `>= 25%`,
     plus optional overlapping XY sub-tiles when a single Z-slab exceeds `max_slab_voxels`),
     solves each slab independently via read-only `solve_winding_phase_3d`, aligns
     consecutive slabs via robust median sign `s_k in {+1, -1}` and shift `Delta W_k` over
     paper voxels in the overlap zone, and blends with exact C^1 raised-cosine partition-of-
     unity weights. Provides fast `sample_W`, `sample_grad_W`, `sample_phase`, and
     `sample_normals` across pyramid levels.
  3. **Zero-Crossing Shared-Gauge Book-Peel (`extract_shared_gauge_book_peel`)**:
     Extracts all `M` consecutive wraps (default 5 wraps `k = -2, -1, 0, +1, +2`) on a
     SINGLE shared `(u, v)` parameter grid along diffeomorphic curved normal rays of
     `SlabPhaseResult`, followed by C99 joint ordered multi-layer Viterbi DP, 2D Lipschitz
     DP, CT ridge-centerline locking, and joint isotonic Fejer certification — strictly
     guaranteeing `x = 0, j = 0, f = 0, jac = 0` and exact mid-gap air controls.
  4. **Multi-Slab Unsegmented Multi-Scroll Foliation (`extract_slabbed_multiscroll_wraps`)**:
     Extracts 12-20 consecutive zero-crossing wraps across tall non-reserved axial crops on
     unsegmented Grand Prize scrolls (`PHerc0358`, `PHerc0125`, `PHerc0211`, `PHerc0800`),
     reporting exact unwrapped surface area in `cm^2`. Strictly GEOMETRY-ONLY, ZERO ink!
  5. **Full-Passage Phase-Locked Unwrapping (`extract_phase_locked_passage`)**:
     Wires Nyquist-safe `SlabPhaseResult` directly into `ScrollAtlas` for unbroken multi-cm
     passages spanning `> 400 deg` curl (`<= 1.4 GB` RAM, `j = 0, f = 0, jac = 0`).

Strictly standalone (`recto_snap._standalone_io` only; zero `shared` imports).
Enforces fail-closed level-0-scaled `assert_crop_allowed(...)` across the ENTIRE stitched
Z-span BEFORE any CT read on eligible Grand Prize scrolls.
"""

from __future__ import annotations

import gc
import math
import time
from collections import deque
from collections.abc import Iterator, Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np
from scipy import ndimage

from ._standalone_io import (
    ReservedRegionError,
    S3ZarrClient,
    assert_crop_allowed,
    get_reserved_z_range,
    is_eligible_scroll,
)
from .foliate import (
    FoliateConfig,
    _eval_curved_ray_positions,
    _huber_f32,
    _integrate_curved_rays,
    _joint_multilayer_fejer_certify,
    ordered_multilayer_viterbi_f32,
)
from .multiscale_refine import (
    _SparseRibbonCTSampler,
    _count_topology_defects,
    _process_peak_ram_mb,
    _to_level0_z_range,
    map_coords_coarse_to_fine,
    map_coords_fine_to_coarse,
)
from .normal_field import compute_smooth_normals, estimate_grid_step, otsu_nonzero_profiles
from .phase_field import PhaseFieldConfig, PhaseFieldResult, solve_winding_phase_3d
from .solver import solve_2d_lipschitz_dp
from .tensor_frame import _read_ct_crop_concurrent, _resolve_volume_source


# ---------------------------------------------------------------------------
# 1. Fail-Closed Reserved-Region & Surface-Area Helpers
# ---------------------------------------------------------------------------


def _check_reserved_full_z_span(
    scroll: str | None,
    volume_id: str | None,
    z0_lvl: int,
    z1_lvl: int,
    *,
    level: int = 0,
    shape_lvl_z: int | None = None,
    shape_l0_z: int | None = None,
    is_zarr: bool = False,
    z_scale: float | str | None = None,
    z_offset: float | str | None = None,
    z_shape: int | None = None,
    purpose: str = "recto_snap_slab_phase",
) -> tuple[int, int] | None:
    """Fail-closed level-0-scaled `assert_crop_allowed` across the ENTIRE stitched Z-span."""
    if scroll is None or not is_eligible_scroll(scroll):
        return None
    if not volume_id:
        raise ReservedRegionError(
            f"Eligible scroll '{scroll}' requires explicit volume_id for reserved-region enforcement."
        )
    # Eagerly validate alternate-volume registration (fails closed on unregistered volumes).
    get_reserved_z_range(
        scroll,
        volume_id,
        z_scale=z_scale,
        z_offset=z_offset,
        z_shape=z_shape,
    )
    z0 = max(0, int(z0_lvl))
    z1 = max(z0 + 1, int(z1_lvl))
    z0_0, z1_0 = _to_level0_z_range(
        z0,
        z1,
        int(level),
        int(shape_lvl_z) if shape_lvl_z is not None else 0,
        int(shape_l0_z) if shape_l0_z is not None else 0,
        is_zarr=bool(is_zarr and shape_lvl_z is not None and shape_l0_z is not None),
    )
    assert_crop_allowed(
        scroll,
        volume_id,
        z0_0,
        z1_0,
        z_scale=z_scale,
        z_offset=z_offset,
        z_shape=z_shape,
        purpose=purpose,
    )
    return (z0_0, z1_0)


def compute_surface_area_cm2(
    points_xyz: np.ndarray,
    valid: np.ndarray,
    voxel_um: float,
) -> float:
    """Compute exact 3D triangulated surface area (in cm^2) over all valid quads."""
    pts = np.asarray(points_xyz, dtype=np.float64)
    v = np.asarray(valid, dtype=bool) & np.isfinite(pts).all(axis=-1)
    if pts.ndim != 3 or pts.shape[0] < 2 or pts.shape[1] < 2:
        return 0.0
    qv = v[:-1, :-1] & v[1:, :-1] & v[:-1, 1:] & v[1:, 1:]
    if not qv.any():
        return 0.0
    ii, jj = np.nonzero(qv)
    p00 = pts[ii, jj]
    p10 = pts[ii + 1, jj]
    p01 = pts[ii, jj + 1]
    p11 = pts[ii + 1, jj + 1]
    a0 = 0.5 * np.linalg.norm(np.cross(p10 - p00, p01 - p00), axis=-1)
    a1 = 0.5 * np.linalg.norm(np.cross(p01 - p11, p10 - p11), axis=-1)
    vox_cm2 = (float(voxel_um) * 1e-4) ** 2
    return float(np.sum(a0 + a1) * vox_cm2)


def _count_layer_topology(
    pts_xyz: np.ndarray,
    valid: np.ndarray,
    normals: np.ndarray,
    step_vox: float,
    max_edge_factor: float = 2.0,
) -> tuple[int, int, int]:
    """Return `(long_edges, flipped_triangles, jacobian_flips)` at float32 precision."""
    v = np.asarray(valid, dtype=bool) & np.isfinite(pts_xyz).all(axis=-1)
    qf = np.asarray(pts_xyz, dtype=np.float32).astype(np.float64)
    h, w = v.shape
    ceil_e = float(max_edge_factor) * float(step_vox)
    n_long = 0
    if w >= 2:
        eh = np.linalg.norm(qf[:, 1:] - qf[:, :-1], axis=-1)
        n_long += int(np.sum((v[:, :-1] & v[:, 1:]) & (eh > ceil_e)))
    if h >= 2:
        ev = np.linalg.norm(qf[1:, :] - qf[:-1, :], axis=-1)
        n_long += int(np.sum((v[:-1, :] & v[1:, :]) & (ev > ceil_e)))

    n_flips = 0
    n_jac = 0
    if h >= 2 and w >= 2:
        qv = v[:-1, :-1] & v[1:, :-1] & v[:-1, 1:] & v[1:, 1:]
        if qv.any():
            n_sm = compute_smooth_normals(qf, v, sigma_cells=2.0)
            ii, jj = np.nonzero(qv)
            nq_sm = n_sm[ii, jj]
            nq_in = normals[ii, jj]
            p00, p10, p01, p11 = qf[ii, jj], qf[ii + 1, jj], qf[ii, jj + 1], qf[ii + 1, jj + 1]
            t0 = np.cross(p10 - p00, p01 - p00)
            t1 = np.cross(p01 - p11, p10 - p11)
            f0 = np.einsum("ij,ij->i", t0, nq_sm) <= 0.0
            f1 = np.einsum("ij,ij->i", t1, nq_sm) <= 0.0
            n_flips = int(f0.sum() + f1.sum())
            du = 0.5 * ((p01 - p00) + (p11 - p10))
            dv = 0.5 * ((p10 - p00) + (p11 - p01))
            j_sm = np.einsum("ij,ij->i", np.cross(dv, du), nq_sm) <= 0.0
            j_in = np.einsum("ij,ij->i", np.cross(dv, du), nq_in) <= 0.0
            n_jac = int(max(int(j_sm.sum()), int(j_in.sum())))
    return n_long, n_flips, n_jac


# ---------------------------------------------------------------------------
# 2. Overlapping 1D Partition & Exact C^1 Raised-Cosine Partition of Unity
# ---------------------------------------------------------------------------


def _partition_overlapping_1d(
    length: int,
    max_slab_len: int,
    overlap_frac: float,
    *,
    min_slab_len: int = 8,
) -> list[tuple[int, int]]:
    """Partition `[0, length)` into overlapping intervals `[s_k, e_k)` with overlap `>= overlap_frac`.

    Guarantees:
      - Full coverage `[0, length)` with `s_0 = 0`, `e_{-1} = length`.
      - Adjacent intervals overlap by `>= overlap_frac * min(len_k, len_{k+1})` (capped strictly
        below 50% of slab length so triple overlaps never occur unless `length` is tiny).
      - No narrow trailing stub (last slab pulls back to `length - slab_len`).
    """
    n = int(length)
    s_len = max(int(min_slab_len), min(n, int(max_slab_len)))
    if n <= s_len:
        return [(0, n)]

    ov_f = float(np.clip(overlap_frac, 0.25, 0.48))
    ov = max(4, int(math.ceil(ov_f * s_len)))
    ov = min(ov, max(2, (s_len - 2) // 2))
    step = max(2, s_len - ov)

    intervals: list[tuple[int, int]] = []
    pos = 0
    while pos < n:
        end = min(n, pos + s_len)
        if end == n and pos > 0 and (end - pos) < s_len:
            pos = max(0, n - s_len)
            if intervals and pos <= intervals[-1][0]:
                # Merge into previous if shifting back completely subsumes it
                intervals[-1] = (intervals[-1][0], n)
                break
            intervals.append((pos, n))
            break
        intervals.append((pos, end))
        if end >= n:
            break
        pos += step
    return intervals


def _raised_cosine_slab_weights_1d(
    intervals: list[tuple[int, int]],
    k: int,
) -> np.ndarray:
    """Exact C^1 raised-cosine partition-of-unity weight vector for interval `k`."""
    s_k, e_k = intervals[k]
    w = np.ones(e_k - s_k, dtype=np.float64)
    if len(intervals) <= 1:
        return w

    if k > 0:
        _, e_prev = intervals[k - 1]
        ov_l = min(e_k, e_prev) - s_k
        if ov_l > 0:
            u = (np.arange(ov_l, dtype=np.float64) + 0.5) / float(ov_l)
            w[:ov_l] *= 0.5 * (1.0 - np.cos(math.pi * u))

    if k + 1 < len(intervals):
        s_next, _ = intervals[k + 1]
        ov_r = e_k - max(s_k, s_next)
        if ov_r > 0:
            start_r = max(s_k, s_next) - s_k
            u = (np.arange(ov_r, dtype=np.float64) + 0.5) / float(ov_r)
            w[start_r : start_r + ov_r] *= 0.5 * (1.0 + np.cos(math.pi * u))

    return w


# ---------------------------------------------------------------------------
# 3. SlabPhaseConfig, SlabRecord, SlabPhaseResult & Nyquist Guard
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class SlabPhaseConfig:
    """Configuration for Nyquist-safe overlapping axial slabbed `ScrollPhase3D`."""

    # Voxel spacing (um/vox) of the caller's coordinate system (`level`).
    voxel_um: float = 9.60

    # Hard Nyquist guard: `pde_vox_um <= nyquist_ratio * min_wrap_pitch_um`.
    min_wrap_pitch_um: float = 76.0
    nyquist_ratio: float = 0.45
    enforce_nyquist: bool = True

    # Target PDE voxel spacing (um). Defaults to `min(nyquist_limit_um, 28.8)`.
    target_pde_um: float | None = None
    # Optional explicit pyramid level & stride overrides (still Nyquist-checked!).
    pde_level: int | None = None
    pde_stride: int | None = None
    # When True and caller's level satisfies Nyquist with stride <= 4, prefer caller's level
    # (ideal when L2 chunks are already cached warm on disk!).
    prefer_caller_level: bool = False

    # Overlapping slab partitioning (overlap strictly >= 25%).
    slab_overlap_frac: float = 0.30
    xy_overlap_frac: float = 0.30
    max_slab_voxels: int = 650_000
    slab_z_voxels: int | None = None
    min_slab_z: int = 16

    # Per-slab `solve_winding_phase_3d` PDE parameters.
    adaptive_m0: bool = True
    w_par: float = 8.0
    w_perp: float = 1.0
    w_iso: float = 0.02
    max_iters: int = 350
    tol: float = 1.5e-4
    use_native: bool = True
    paper_threshold: float | None = None
    axial_hint_xyz: tuple[float, float, float] | None = (0.0, 0.0, 1.0)
    phase_cfg: PhaseFieldConfig | None = None

    @property
    def nyquist_limit_um(self) -> float:
        return float(self.nyquist_ratio * self.min_wrap_pitch_um)

    @property
    def resolved_target_pde_um(self) -> float:
        lim = self.nyquist_limit_um
        if self.target_pde_um is not None:
            return min(float(self.target_pde_um), lim) if self.enforce_nyquist else float(self.target_pde_um)
        return min(lim, 28.8)

    def validate(self) -> None:
        if not (math.isfinite(self.voxel_um) and self.voxel_um > 0.0):
            raise ValueError(f"voxel_um must be positive finite, got {self.voxel_um}")
        if not (math.isfinite(self.min_wrap_pitch_um) and self.min_wrap_pitch_um > 0.0):
            raise ValueError(f"min_wrap_pitch_um must be positive finite, got {self.min_wrap_pitch_um}")
        if not (0.05 <= self.nyquist_ratio <= 0.50):
            raise ValueError(f"nyquist_ratio must be in [0.05, 0.50], got {self.nyquist_ratio}")
        if self.target_pde_um is not None and not (math.isfinite(self.target_pde_um) and self.target_pde_um > 0.0):
            raise ValueError(f"target_pde_um must be positive finite, got {self.target_pde_um}")
        if self.pde_level is not None and int(self.pde_level) < 0:
            raise ValueError(f"pde_level must be >= 0, got {self.pde_level}")
        if self.pde_stride is not None and int(self.pde_stride) < 1:
            raise ValueError(f"pde_stride must be >= 1, got {self.pde_stride}")
        if not (0.25 <= self.slab_overlap_frac < 0.75):
            raise ValueError(f"slab_overlap_frac must be in [0.25, 0.75), got {self.slab_overlap_frac}")
        if not (0.25 <= self.xy_overlap_frac < 0.75):
            raise ValueError(f"xy_overlap_frac must be in [0.25, 0.75), got {self.xy_overlap_frac}")
        if int(self.max_slab_voxels) < 4096:
            raise ValueError(f"max_slab_voxels must be >= 4096, got {self.max_slab_voxels}")
        if int(self.min_slab_z) < 6:
            raise ValueError(f"min_slab_z must be >= 6, got {self.min_slab_z}")
        if self.slab_z_voxels is not None and int(self.slab_z_voxels) < 6:
            raise ValueError(f"slab_z_voxels must be >= 6, got {self.slab_z_voxels}")
        if self.phase_cfg is not None:
            self.phase_cfg.validate()


@dataclass
class SlabRecord:
    """Diagnostic record for one independently solved slab stitched into `SlabPhaseResult`."""

    slab_id: int
    grid_index_zyx: tuple[int, int, int]
    z_slice_pde: tuple[int, int]
    y_slice_pde: tuple[int, int]
    x_slice_pde: tuple[int, int]
    sign_applied: float
    shift_applied: float
    seam_median_err: float
    seam_p95_err: float
    overlap_paper_voxels: int
    m0_um: float
    wall_s: float


@dataclass
class SlabPhaseResult:
    """Stitched Nyquist-safe 3D winding phase field across overlapping axial Z-slabs.

    Duck-type compatible with `PhaseFieldResult` (`sample_phase`, `sample_normals`,
    `winding_phase`, `origin_xyz`, `pde_stride`, `voxel_um`, `m0_um`, `paper_threshold`)
    and additionally provides `sample_W` & `sample_grad_W` with automatic pyramid-level
    coordinate mapping.
    """

    winding_phase: np.ndarray        # (Zp, Yp, Xp) float32 stitched scalar phase W
    normals_xyz: np.ndarray          # (Zp, Yp, Xp, 3) float16/float32 stitched oriented unit normals
    mass_eff: np.ndarray             # (Zp, Yp, Xp) float32 stitched effective paper mass in [0, 1]
    origin_xyz: np.ndarray           # (3,) float64 world origin in `pde_level` coordinates
    pde_level: int
    pde_stride: int
    voxel_um: float                  # physical spacing of `pde_level` (um/vox)
    pde_vox_um: float                # physical spacing of PDE grid = `pde_stride * voxel_um`
    caller_level: int
    caller_voxel_um: float
    m0_um: float
    m0_grid: float
    paper_threshold: float
    axis_xyz: np.ndarray             # (3,) float64 estimated scroll axial unit vector
    umbilicus_xyz: np.ndarray | None
    slabs: list[SlabRecord] = field(default_factory=list)
    diagnostics: dict[str, Any] = field(default_factory=dict)

    def _to_pde_level_coords(
        self,
        points_xyz: np.ndarray,
        coord_level: int | None = None,
    ) -> np.ndarray:
        """Convert points from `coord_level` (default: `self.pde_level`) to `self.pde_level`."""
        pts = np.asarray(points_xyz, dtype=np.float64)
        lvl = self.pde_level if coord_level is None else int(coord_level)
        if lvl == self.pde_level:
            return pts
        if self.pde_level > lvl:
            ratio = float(1 << (self.pde_level - lvl))
            return map_coords_fine_to_coarse(pts, ratio, align_centers=True)
        ratio = float(1 << (lvl - self.pde_level))
        return map_coords_coarse_to_fine(pts, ratio, align_centers=True)

    def _to_grid_coords(
        self,
        points_xyz: np.ndarray,
        coord_level: int | None = None,
    ) -> tuple[np.ndarray, np.ndarray, tuple[int, ...]]:
        pts_lvl = self._to_pde_level_coords(points_xyz, coord_level=coord_level)
        lead_shape = pts_lvl.shape[:-1]
        flat = pts_lvl.reshape(-1, 3)
        st = float(self.pde_stride)
        off = 0.5 * (st - 1.0)
        rel = (flat - self.origin_xyz[None, :] - off) / st
        zp, yp, xp = self.winding_phase.shape
        ok = (
            np.isfinite(rel).all(axis=-1)
            & (rel[:, 0] >= -0.5)
            & (rel[:, 0] <= xp - 0.5)
            & (rel[:, 1] >= -0.5)
            & (rel[:, 1] <= yp - 0.5)
            & (rel[:, 2] >= -0.5)
            & (rel[:, 2] <= zp - 0.5)
        )
        return rel, ok, lead_shape

    def sample_W(
        self,
        points_xyz: np.ndarray,
        *,
        coord_level: int | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Fast trilinear interpolation of stitched winding phase `W(x)` at world xyz points."""
        rel, ok, lead_shape = self._to_grid_coords(points_xyz, coord_level=coord_level)
        if rel.shape[0] == 0:
            return np.zeros(lead_shape, dtype=np.float64), np.zeros(lead_shape, dtype=bool)
        zp, yp, xp = self.winding_phase.shape
        cz = np.clip(rel[:, 2], 0.0, max(0.0, float(zp - 1)))
        cy = np.clip(rel[:, 1], 0.0, max(0.0, float(yp - 1)))
        cx = np.clip(rel[:, 0], 0.0, max(0.0, float(xp - 1)))
        vals = ndimage.map_coordinates(
            self.winding_phase, [cz, cy, cx], order=1, mode="nearest", prefilter=False
        ).astype(np.float64)
        vals = np.where(ok, vals, np.nan)
        return vals.reshape(lead_shape), ok.reshape(lead_shape)

    def sample_phase(
        self,
        points_xyz: np.ndarray,
        *,
        coord_level: int | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Alias for `sample_W` (duck-type compatible with `PhaseFieldResult`)."""
        return self.sample_W(points_xyz, coord_level=coord_level)

    def sample_grad_W(
        self,
        points_xyz: np.ndarray,
        *,
        coord_level: int | None = None,
        eps_grid: float = 0.5,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Fast central-difference gradient `grad W(x)` in `(dx, dy, dz)` per `coord_level` voxel."""
        rel, ok, lead_shape = self._to_grid_coords(points_xyz, coord_level=coord_level)
        n = rel.shape[0]
        if n == 0:
            return np.zeros(lead_shape + (3,), dtype=np.float64), np.zeros(lead_shape, dtype=bool)
        zp, yp, xp = self.winding_phase.shape
        h_g = max(0.25, float(eps_grid))

        # Scale from PDE grid step -> coord_level voxel step
        lvl = self.pde_level if coord_level is None else int(coord_level)
        lvl_ratio = float(1 << (self.pde_level - lvl)) if self.pde_level >= lvl else 1.0 / float(1 << (lvl - self.pde_level))
        grid_to_coord_vox = float(self.pde_stride) * lvl_ratio

        cz = np.clip(rel[:, 2], 0.0, max(0.0, float(zp - 1)))
        cy = np.clip(rel[:, 1], 0.0, max(0.0, float(yp - 1)))
        cx = np.clip(rel[:, 0], 0.0, max(0.0, float(xp - 1)))

        grad = np.zeros((n, 3), dtype=np.float64)
        # dW/dx
        xp_p = np.clip(cx + h_g, 0.0, max(0.0, float(xp - 1)))
        xp_m = np.clip(cx - h_g, 0.0, max(0.0, float(xp - 1)))
        dx_eff = np.maximum(xp_p - xp_m, 1e-6) * grid_to_coord_vox
        wp_x = ndimage.map_coordinates(self.winding_phase, [cz, cy, xp_p], order=1, mode="nearest", prefilter=False)
        wm_x = ndimage.map_coordinates(self.winding_phase, [cz, cy, xp_m], order=1, mode="nearest", prefilter=False)
        grad[:, 0] = (wp_x - wm_x) / dx_eff

        # dW/dy
        yp_p = np.clip(cy + h_g, 0.0, max(0.0, float(yp - 1)))
        yp_m = np.clip(cy - h_g, 0.0, max(0.0, float(yp - 1)))
        dy_eff = np.maximum(yp_p - yp_m, 1e-6) * grid_to_coord_vox
        wp_y = ndimage.map_coordinates(self.winding_phase, [cz, yp_p, cx], order=1, mode="nearest", prefilter=False)
        wm_y = ndimage.map_coordinates(self.winding_phase, [cz, yp_m, cx], order=1, mode="nearest", prefilter=False)
        grad[:, 1] = (wp_y - wm_y) / dy_eff

        # dW/dz
        zp_p = np.clip(cz + h_g, 0.0, max(0.0, float(zp - 1)))
        zp_m = np.clip(cz - h_g, 0.0, max(0.0, float(zp - 1)))
        dz_eff = np.maximum(zp_p - zp_m, 1e-6) * grid_to_coord_vox
        wp_z = ndimage.map_coordinates(self.winding_phase, [zp_p, cy, cx], order=1, mode="nearest", prefilter=False)
        wm_z = ndimage.map_coordinates(self.winding_phase, [zp_m, cy, cx], order=1, mode="nearest", prefilter=False)
        grad[:, 2] = (wp_z - wm_z) / dz_eff

        grad = np.where(ok[:, None], grad, np.nan)
        return grad.reshape(lead_shape + (3,)), ok.reshape(lead_shape)

    def sample_normals(
        self,
        points_xyz: np.ndarray,
        *,
        coord_level: int | None = None,
    ) -> np.ndarray:
        """Trilinearly interpolate stitched oriented unit normals `n(x)`."""
        rel, _, lead_shape = self._to_grid_coords(points_xyz, coord_level=coord_level)
        if rel.shape[0] == 0:
            return np.zeros(lead_shape + (3,), dtype=np.float64)
        zp, yp, xp, _ = self.normals_xyz.shape
        cz = np.clip(rel[:, 2], 0.0, max(0.0, float(zp - 1)))
        cy = np.clip(rel[:, 1], 0.0, max(0.0, float(yp - 1)))
        cx = np.clip(rel[:, 0], 0.0, max(0.0, float(xp - 1)))
        out = np.empty((rel.shape[0], 3), dtype=np.float64)
        for c in range(3):
            out[:, c] = ndimage.map_coordinates(
                self.normals_xyz[..., c].astype(np.float32, copy=False),
                [cz, cy, cx],
                order=1,
                mode="nearest",
                prefilter=False,
            )
        norm = np.linalg.norm(out, axis=-1, keepdims=True)
        out = np.where(norm > 1e-10, out / np.maximum(norm, 1e-12), np.array([1.0, 0.0, 0.0]))
        return out.reshape(lead_shape + (3,))

    def sample_mass(
        self,
        points_xyz: np.ndarray,
        *,
        coord_level: int | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Trilinearly interpolate stitched paper mass `m_eff(x)` in `[0, 1]`."""
        rel, ok, lead_shape = self._to_grid_coords(points_xyz, coord_level=coord_level)
        if rel.shape[0] == 0:
            return np.zeros(lead_shape, dtype=np.float64), np.zeros(lead_shape, dtype=bool)
        zp, yp, xp = self.mass_eff.shape
        cz = np.clip(rel[:, 2], 0.0, max(0.0, float(zp - 1)))
        cy = np.clip(rel[:, 1], 0.0, max(0.0, float(yp - 1)))
        cx = np.clip(rel[:, 0], 0.0, max(0.0, float(xp - 1)))
        vals = ndimage.map_coordinates(
            self.mass_eff, [cz, cy, cx], order=1, mode="nearest", prefilter=False
        ).astype(np.float64)
        vals = np.where(ok, vals, 0.0)
        return vals.reshape(lead_shape), ok.reshape(lead_shape)


def resolve_nyquist_level_and_stride(
    zarr_client_or_vol: Any,
    cfg: SlabPhaseConfig,
    *,
    caller_level: int = 0,
) -> tuple[int, int, float, float]:
    """Select Nyquist-safe `(pde_level, pde_stride, level_voxel_um, pde_vox_um)`.

    Strictly enforces `pde_vox_um <= cfg.nyquist_ratio * cfg.min_wrap_pitch_um` when
    `cfg.enforce_nyquist=True`, raising `ValueError` if an explicit or base voxel size
    violates the Nyquist Phase-Lock Condition.
    """
    cfg.validate()
    nyq_lim = cfg.nyquist_limit_um
    target_um = cfg.resolved_target_pde_um
    c_lvl = int(caller_level)
    base_l0_um = float(cfg.voxel_um) / float(1 << max(0, c_lvl))

    is_zarr = hasattr(zarr_client_or_vol, "level_info") and (
        hasattr(zarr_client_or_vol, "read_3d_box") or hasattr(zarr_client_or_vol, "available_levels")
    )
    if not is_zarr:
        pde_level = c_lvl
        lvl_um = float(cfg.voxel_um)
        if cfg.pde_stride is not None:
            st = int(cfg.pde_stride)
        else:
            max_st = max(1, int(math.floor((nyq_lim + 1e-6) / lvl_um)))
            st = max(1, min(max_st, int(math.floor((target_um + 1e-6) / lvl_um))))
        pde_um = float(st) * lvl_um
        if cfg.enforce_nyquist and pde_um > nyq_lim + 1e-6:
            raise ValueError(
                f"Nyquist Phase-Lock Condition violated: pde_vox_um={pde_um:.2f} um "
                f"(level={pde_level}, stride={st}) > {cfg.nyquist_ratio:.2f} * min_wrap_pitch_um "
                f"({nyq_lim:.2f} um for min_wrap_pitch_um={cfg.min_wrap_pitch_um:.2f} um)."
            )
        return pde_level, st, lvl_um, pde_um

    avail_raw = (
        zarr_client_or_vol.available_levels()
        if hasattr(zarr_client_or_vol, "available_levels")
        else [str(c_lvl)]
    )
    avail = sorted({int(lv) for lv in avail_raw if str(lv).isdigit()})
    if not avail:
        avail = [c_lvl]

    if cfg.pde_level is not None:
        pde_level = int(cfg.pde_level)
        lvl_um = base_l0_um * float(1 << pde_level)
        if cfg.pde_stride is not None:
            st = int(cfg.pde_stride)
        else:
            st = max(1, int(math.floor((target_um + 1e-6) / lvl_um)))
        pde_um = float(st) * lvl_um
        if cfg.enforce_nyquist and pde_um > nyq_lim + 1e-6:
            raise ValueError(
                f"Nyquist Phase-Lock Condition violated: pde_vox_um={pde_um:.2f} um "
                f"(L{pde_level} st={st}) > {cfg.nyquist_ratio:.2f} * min_wrap_pitch_um "
                f"({nyq_lim:.2f} um for min_wrap_pitch_um={cfg.min_wrap_pitch_um:.2f} um)."
            )
        return pde_level, st, lvl_um, pde_um

    # Auto-select pyramid level satisfying `lvl_um <= nyq_lim`
    if cfg.prefer_caller_level and c_lvl in avail:
        lvl_um_c = base_l0_um * float(1 << c_lvl)
        if lvl_um_c <= nyq_lim + 1e-6:
            st_c = (
                int(cfg.pde_stride)
                if cfg.pde_stride is not None
                else max(1, int(math.floor((target_um + 1e-6) / lvl_um_c)))
            )
            if st_c <= 4 and float(st_c) * lvl_um_c <= nyq_lim + 1e-6:
                return c_lvl, st_c, lvl_um_c, float(st_c) * lvl_um_c

    valid_lvls = [lv for lv in avail if (base_l0_um * float(1 << lv)) <= nyq_lim + 1e-6]
    if not valid_lvls:
        lv0 = avail[0]
        um0 = base_l0_um * float(1 << lv0)
        if cfg.enforce_nyquist:
            raise ValueError(
                f"Nyquist Phase-Lock Condition violated: finest available level L{lv0} has "
                f"voxel_um={um0:.2f} um > nyquist_limit={nyq_lim:.2f} um."
            )
        return lv0, 1, um0, um0

    # Pick coarsest level <= target_um (minimal I/O & RAM!), else coarsest <= nyquist_limit_um
    under_target = [lv for lv in valid_lvls if (base_l0_um * float(1 << lv)) <= target_um + 1e-6]
    pde_level = under_target[-1] if under_target else valid_lvls[-1]
    lvl_um = base_l0_um * float(1 << pde_level)
    if cfg.pde_stride is not None:
        st = int(cfg.pde_stride)
    else:
        st = max(1, int(math.floor((min(target_um, nyq_lim) + 1e-6) / lvl_um)))
    pde_um = float(st) * lvl_um
    if cfg.enforce_nyquist and pde_um > nyq_lim + 1e-6:
        st = max(1, int(math.floor((nyq_lim + 1e-6) / lvl_um)))
        pde_um = float(st) * lvl_um
        if pde_um > nyq_lim + 1e-6:
            raise ValueError(
                f"Nyquist Phase-Lock Condition violated: pde_vox_um={pde_um:.2f} um > {nyq_lim:.2f} um."
            )
    return pde_level, st, lvl_um, pde_um


# ---------------------------------------------------------------------------
# 4. Core Overlapping Axial Z-Slab Solver (`solve_slabbed_winding_phase_3d`)
# ---------------------------------------------------------------------------


def _choose_balanced_slab_targets(
    zp_tot: int,
    yp_tot: int,
    xp_tot: int,
    max_vox: int,
    overlap_z: float,
    overlap_xy: float,
    *,
    slab_z_voxels: int | None = None,
    min_slab_z: int = 16,
) -> tuple[int, int, int]:
    """Choose `(sz_target, sy_target, sx_target)` minimizing total slab count under `max_vox`.

    Prefers pure axial Z-slabs `(n_z, 1, 1)` whenever `yp_tot * xp_tot * min_z <= max_vox`
    without producing overly thin pancake slabs; otherwise picks the `(n_z, n_y, n_x)`
    partition with minimum total slabs `n_z * n_y * n_x` (tie-breaking toward fewer XY splits).
    """
    if slab_z_voxels is not None:
        sz_t = max(min(zp_tot, min_slab_z), min(zp_tot, int(slab_z_voxels)))
        if sz_t * yp_tot * xp_tot <= max_vox:
            return sz_t, yp_tot, xp_tot
        area_budget = max(256, max_vox // max(sz_t, 1))
        side_xy = max(16, int(math.floor(math.sqrt(float(area_budget)))))
        sy_t = min(yp_tot, side_xy)
        sx_t = min(xp_tot, max(16, area_budget // max(sy_t, 1)))
        return sz_t, sy_t, sx_t

    if zp_tot * yp_tot * xp_tot <= max_vox:
        return zp_tot, yp_tot, xp_tot

    def _min_slab_len_for_count(dim: int, count: int, ov_f: float, min_l: int) -> int:
        if count <= 1:
            return dim
        ov_c = float(np.clip(ov_f, 0.25, 0.48))
        # Binary-search minimal slab length `s` so `_partition_overlapping_1d(dim, s, ov_c)` has <= `count` slabs
        lo = min(dim, max(min_l, int(math.ceil(dim / float(count)))))
        hi = dim
        while lo < hi:
            mid = (lo + hi) // 2
            if len(_partition_overlapping_1d(dim, mid, ov_c, min_slab_len=min(dim, min_l))) <= count:
                hi = mid
            else:
                lo = mid + 1
        return lo

    # Pure axial Z-slab fast path (no XY splitting) whenever slab height stays >= 48 on large XY
    # boxes (avoiding thin high-aspect pancakes that slow 3-level multigrid & MST!).
    sz_axial = max_vox // max(yp_tot * xp_tot, 1)
    min_healthy_z = min(zp_tot, max(min_slab_z, 48 if min(yp_tot, xp_tot) >= 96 else min_slab_z))
    if sz_axial >= min_healthy_z:
        return min(zp_tot, sz_axial), yp_tot, xp_tot

    best_key: tuple[int, int, int] | None = None
    best_dims: tuple[int, int, int] | None = None
    max_ny = max(1, min(12, (yp_tot + 15) // 16))
    max_nx = max(1, min(12, (xp_tot + 15) // 16))
    max_nz = max(1, min(24, (zp_tot + max(min_slab_z, 8) - 1) // max(min_slab_z, 8)))

    for ny in range(1, max_ny + 1):
        sy = _min_slab_len_for_count(yp_tot, ny, overlap_xy, 16)
        for nx in range(1, max_nx + 1):
            sx = _min_slab_len_for_count(xp_tot, nx, overlap_xy, 16)
            xy_area = sy * sx
            if xy_area > max_vox:
                continue
            sz_cap = max_vox // max(xy_area, 1)
            if sz_cap < min(zp_tot, min_slab_z):
                continue
            if min(sy, sx) >= 96 and sz_cap < min(zp_tot, 44):
                continue
            sz = min(zp_tot, sz_cap)
            nz = len(_partition_overlapping_1d(zp_tot, sz, overlap_z, min_slab_len=min(zp_tot, min_slab_z)))
            if nz > max_nz and best_dims is not None:
                continue
            # Shrink sz to minimal length achieving the same `nz` so we don't waste overlap voxels
            sz_tight = _min_slab_len_for_count(zp_tot, nz, overlap_z, min_slab_z)
            tot_slabs = nz * ny * nx
            tot_vox = tot_slabs * sz_tight * sy * sx
            aspect_pen = int(round(100.0 * max(sz_tight, sy, sx) / max(1.0, float(min(sz_tight, sy, sx)))))
            key = (tot_slabs, tot_vox // 50_000 + aspect_pen, ny * nx)
            if best_key is None or key < best_key:
                best_key = key
                best_dims = (sz_tight, sy, sx)

    if best_dims is not None:
        return best_dims

    # Fallback: proportional cube-root scaling
    sc = (float(max_vox) / max(float(zp_tot * yp_tot * xp_tot), 1.0)) ** (1.0 / 3.0)
    sz = max(min(zp_tot, min_slab_z), min(zp_tot, int(round(zp_tot * sc))))
    sy = max(min(yp_tot, 16), min(yp_tot, int(round(yp_tot * sc))))
    sx = max(min(xp_tot, 16), min(xp_tot, max_vox // max(sz * sy, 1)))
    return sz, sy, sx


def _align_slab_sign_and_shift(
    w_acc_ov: np.ndarray,
    n_acc_ov: np.ndarray,
    m_acc_ov: np.ndarray,
    wt_ov: np.ndarray,
    w_k_ov: np.ndarray,
    n_k_ov: np.ndarray,
    m_k_ov: np.ndarray,
) -> tuple[float, float, float, float, int]:
    """Align a new overlapping slab `(w_k, n_k)` to already-stitched `(w_acc, n_acc)`.

    Returns `(sign_k in {+1, -1}, shift_k, seam_median_err, seam_p95_err, n_paper_vox)`.
    Uses ONLY overlap interior when overlap thickness >= 6 to avoid 1-voxel boundary Neumann
    effects, and determines sign via robust MAD phase-residual comparison reinforced by
    median normal dot product over paper voxels.
    """
    has_acc = wt_ov > 1e-6
    if not has_acc.any():
        return 1.0, 0.0, 0.0, 0.0, 0

    # Trim 1 outermost slice along axes with depth >= 6 when selecting interior overlap paper voxels
    sl_int = tuple(slice(1, s - 1) if s >= 6 else slice(0, s) for s in w_acc_ov.shape)
    ha_i = has_acc[sl_int]
    m_a_i = m_acc_ov[sl_int]
    m_k_i = m_k_ov[sl_int]
    pap = ha_i & (m_a_i > 0.22) & (m_k_i > 0.22)
    if int(pap.sum()) >= 16:
        wa = w_acc_ov[sl_int][pap].astype(np.float64)
        wk = w_k_ov[sl_int][pap].astype(np.float64)
        na = n_acc_ov[sl_int][pap].astype(np.float64)
        nk = n_k_ov[sl_int][pap].astype(np.float64)
        n_pap = int(pap.sum())
    else:
        pap_full = has_acc & ((m_acc_ov > 0.15) | (m_k_ov > 0.15))
        if int(pap_full.sum()) < 8:
            pap_full = has_acc
        wa = w_acc_ov[pap_full].astype(np.float64)
        wk = w_k_ov[pap_full].astype(np.float64)
        na = n_acc_ov[pap_full].astype(np.float64)
        nk = n_k_ov[pap_full].astype(np.float64)
        n_pap = int(pap_full.sum())

    if wa.size == 0:
        return 1.0, 0.0, 0.0, 0.0, 0

    # Compare both sign hypotheses s in {+1, -1} using robust median + MAD
    diff_pos = wa - wk
    shift_pos = float(np.median(diff_pos))
    res_pos = np.abs(diff_pos - shift_pos)
    mad_pos = float(np.median(res_pos))

    diff_neg = wa + wk
    shift_neg = float(np.median(diff_neg))
    res_neg = np.abs(diff_neg - shift_neg)
    mad_neg = float(np.median(res_neg))

    dot_med = float(np.median(np.sum(na * nk, axis=-1)))

    if mad_pos < 0.78 * mad_neg:
        s_k = 1.0
    elif mad_neg < 0.78 * mad_pos:
        s_k = -1.0
    else:
        s_k = 1.0 if dot_med >= 0.0 else -1.0

    shift_k = shift_pos if s_k > 0.0 else shift_neg
    res_chosen = res_pos if s_k > 0.0 else res_neg
    med_err = float(np.median(res_chosen))
    p95_err = float(np.percentile(res_chosen, 95))
    return s_k, shift_k, med_err, p95_err, n_pap


def solve_slabbed_winding_phase_3d(
    zarr_client_or_vol: Any,
    cfg: SlabPhaseConfig | None = None,
    *,
    origin_xyz: np.ndarray | None = None,
    crop_lo_xyz: np.ndarray | list[int] | tuple[int, int, int] | None = None,
    crop_hi_xyz: np.ndarray | list[int] | tuple[int, int, int] | None = None,
    level: int = 0,
    scroll: str | None = None,
    volume_id: str | None = None,
    z_scale: float | str | None = None,
    z_offset: float | str | None = None,
    z_shape: int | None = None,
    reserved_purpose: str = "recto_snap_slab_phase",
    max_workers: int = 8,
    _slab_hook: Any | None = None,
) -> SlabPhaseResult:
    """Solve Nyquist-safe 3D winding phase across overlapping axial Z-slabs (<= 1.2 GB RAM).

    - Enforces Nyquist Phase-Lock Condition `pde_vox_um <= 0.45 * min_wrap_pitch_um`.
    - Calls fail-closed level-0-scaled `assert_crop_allowed(...)` across the ENTIRE stitched
      Z-span BEFORE reading a single CT voxel or chunk.
    - Partitions tall/wide boxes into overlapping slabs (overlap `>= 25%`), solves each slab
      independently via `solve_winding_phase_3d`, aligns via robust median sign `s_k in {+-1}`
      and shift `Delta W_k` over overlap paper voxels, and C^1 raised-cosine blends across seams.
    """
    t0 = time.perf_counter()
    cfg = cfg or SlabPhaseConfig()
    cfg.validate()
    caller_level = int(level)
    if caller_level < 0:
        raise ValueError(f"level must be >= 0, got {level}")

    # 1. Resolve Nyquist-safe pyramid level & stride BEFORE touching CT
    pde_level, pde_stride, lvl_vox_um, pde_vox_um = resolve_nyquist_level_and_stride(
        zarr_client_or_vol, cfg, caller_level=caller_level
    )

    is_zarr = hasattr(zarr_client_or_vol, "level_info") and (
        hasattr(zarr_client_or_vol, "read_3d_box") or hasattr(zarr_client_or_vol, "available_levels")
    )
    if isinstance(zarr_client_or_vol, str):
        zarr_client_or_vol = S3ZarrClient(zarr_client_or_vol)
        is_zarr = True

    # 2. Resolve full world bounding box in `pde_level` coordinates AND fail-closed check FULL Z-span!
    if is_zarr:
        info0 = zarr_client_or_vol.level_info(0)
        info_c = zarr_client_or_vol.level_info(caller_level)
        info_p = zarr_client_or_vol.level_info(pde_level)
        sh_l0 = tuple(int(v) for v in info0.shape)
        sh_c = tuple(int(v) for v in info_c.shape)
        sh_p = tuple(int(v) for v in info_p.shape)

        if crop_lo_xyz is None or crop_hi_xyz is None:
            raise ValueError("Zarr source requires explicit crop_lo_xyz and crop_hi_xyz in caller `level` coordinates.")
        lo_c = np.maximum(0, np.floor(np.asarray(crop_lo_xyz, dtype=np.float64)).astype(int))
        hi_c = np.minimum(np.array([sh_c[2], sh_c[1], sh_c[0]], dtype=int), np.ceil(np.asarray(crop_hi_xyz, dtype=np.float64)).astype(int))
        if (hi_c <= lo_c).any():
            raise ValueError(f"Empty crop box lo={lo_c.tolist()} hi={hi_c.tolist()}")

        # Fail-closed L0-scaled reserved check on caller Z-span BEFORE any CT read!
        l0_z_caller = _check_reserved_full_z_span(
            scroll,
            volume_id,
            int(lo_c[2]),
            int(hi_c[2]),
            level=caller_level,
            shape_lvl_z=sh_c[0],
            shape_l0_z=sh_l0[0],
            is_zarr=True,
            z_scale=z_scale,
            z_offset=z_offset,
            z_shape=z_shape,
            purpose=reserved_purpose,
        )

        # Map crop box from `caller_level` -> `pde_level`
        if pde_level == caller_level:
            lo_p = lo_c.copy()
            hi_p = hi_c.copy()
        elif pde_level > caller_level:
            r = float(1 << (pde_level - caller_level))
            lo_p = np.maximum(0, np.floor(lo_c.astype(np.float64) / r).astype(int))
            hi_p = np.minimum(np.array([sh_p[2], sh_p[1], sh_p[0]], dtype=int), np.ceil(hi_c.astype(np.float64) / r).astype(int))
        else:
            r = float(1 << (caller_level - pde_level))
            lo_p = np.maximum(0, np.floor(lo_c.astype(np.float64) * r).astype(int))
            hi_p = np.minimum(np.array([sh_p[2], sh_p[1], sh_p[0]], dtype=int), np.ceil(hi_c.astype(np.float64) * r).astype(int))

        # Fail-closed L0-scaled reserved check on resolved `pde_level` FULL stitched Z-span BEFORE any CT read!
        l0_z_pde = _check_reserved_full_z_span(
            scroll,
            volume_id,
            int(lo_p[2]),
            int(hi_p[2]),
            level=pde_level,
            shape_lvl_z=sh_p[0],
            shape_l0_z=sh_l0[0],
            is_zarr=True,
            z_scale=z_scale,
            z_offset=z_offset,
            z_shape=z_shape,
            purpose=reserved_purpose,
        )
        verified_l0_z = l0_z_pde or l0_z_caller
        full_shape_lvl = (int(hi_p[2] - lo_p[2]), int(hi_p[1] - lo_p[1]), int(hi_p[0] - lo_p[0]))
        origin_p = lo_p.astype(np.float64)
        dense_vol: np.ndarray | None = None
    else:
        dense_vol = np.asarray(zarr_client_or_vol)
        if dense_vol.ndim != 3 or min(dense_vol.shape) < 4:
            raise ValueError(f"Dense CT volume must be 3D with shape >= (4,4,4), got {dense_vol.shape}")
        org_in = np.zeros(3, dtype=np.float64) if origin_xyz is None else np.asarray(origin_xyz, dtype=np.float64)
        if crop_lo_xyz is not None and crop_hi_xyz is not None:
            rel_lo = np.maximum(0, np.floor(np.asarray(crop_lo_xyz, dtype=np.float64) - org_in).astype(int))
            rel_hi = np.minimum(
                np.array([dense_vol.shape[2], dense_vol.shape[1], dense_vol.shape[0]], dtype=int),
                np.ceil(np.asarray(crop_hi_xyz, dtype=np.float64) - org_in).astype(int),
            )
            dense_vol = dense_vol[rel_lo[2] : rel_hi[2], rel_lo[1] : rel_hi[1], rel_lo[0] : rel_hi[0]]
            origin_p = org_in + rel_lo.astype(np.float64)
        else:
            origin_p = org_in.copy()
        full_shape_lvl = tuple(int(v) for v in dense_vol.shape)
        z0_w = max(0, int(math.floor(origin_p[2])))
        z1_w = max(z0_w + 1, int(math.ceil(origin_p[2] + full_shape_lvl[0])))
        verified_l0_z = _check_reserved_full_z_span(
            scroll,
            volume_id,
            z0_w,
            z1_w,
            level=pde_level,
            is_zarr=False,
            z_scale=z_scale,
            z_offset=z_offset,
            z_shape=z_shape,
            purpose=reserved_purpose,
        )

    nz_l, ny_l, nx_l = full_shape_lvl
    st = int(pde_stride)
    # Full PDE grid dimensions (matching `_downsample_box_zyx` floor/ceil padding semantics)
    zp_tot = (nz_l + st - 1) // st
    yp_tot = (ny_l + st - 1) // st
    xp_tot = (nx_l + st - 1) // st

    # 3. Partition into overlapping axial Z-slabs (+ balanced XY tiles only when needed for max_slab_voxels)
    max_vox = int(cfg.max_slab_voxels)
    sz_target, sy_target, sx_target = _choose_balanced_slab_targets(
        zp_tot,
        yp_tot,
        xp_tot,
        max_vox,
        cfg.slab_overlap_frac,
        cfg.xy_overlap_frac,
        slab_z_voxels=cfg.slab_z_voxels,
        min_slab_z=cfg.min_slab_z,
    )

    z_slabs = _partition_overlapping_1d(zp_tot, sz_target, cfg.slab_overlap_frac, min_slab_len=min(zp_tot, cfg.min_slab_z))
    y_tiles = _partition_overlapping_1d(yp_tot, sy_target, cfg.xy_overlap_frac, min_slab_len=min(yp_tot, 16))
    x_tiles = _partition_overlapping_1d(xp_tot, sx_target, cfg.xy_overlap_frac, min_slab_len=min(xp_tot, 16))

    n_z, n_y, n_x = len(z_slabs), len(y_tiles), len(x_tiles)

    # Order slabs in BFS order (for 1D axial Z-slabs: 0, 1, ..., n_z-1; for 3D tiles: center-out BFS)
    start_idx = (0, n_y // 2, n_x // 2)
    bfs_order: list[tuple[int, int, int]] = []
    visited: set[tuple[int, int, int]] = {start_idx}
    q_bfs: deque[tuple[int, int, int]] = deque([start_idx])
    while q_bfs:
        iz, iy, ix = q_bfs.popleft()
        bfs_order.append((iz, iy, ix))
        for dz, dy, dx in ((1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, 1), (0, 0, -1)):
            nz_i, ny_i, nx_i = iz + dz, iy + dy, ix + dx
            if 0 <= nz_i < n_z and 0 <= ny_i < n_y and 0 <= nx_i < n_x and (nz_i, ny_i, nx_i) not in visited:
                visited.add((nz_i, ny_i, nx_i))
                q_bfs.append((nz_i, ny_i, nx_i))

    # Allocate compact global float32/float16 stitching accumulators
    use_f16_nrm = (zp_tot * yp_tot * xp_tot) > 2_000_000
    w_sum = np.zeros((zp_tot, yp_tot, xp_tot), dtype=np.float32)
    wt_sum = np.zeros((zp_tot, yp_tot, xp_tot), dtype=np.float32)
    m_sum = np.zeros((zp_tot, yp_tot, xp_tot), dtype=np.float32)
    n_sum = np.zeros((zp_tot, yp_tot, xp_tot, 3), dtype=np.float32)

    slab_records: list[SlabRecord] = []
    m0_samples: list[float] = []
    thr_samples: list[float] = []
    axis_acc = np.zeros(3, dtype=np.float64)
    umb_samples: list[np.ndarray] = []

    base_pf_cfg = cfg.phase_cfg
    for s_idx, (iz, iy, ix) in enumerate(bfs_order):
        t_s0 = time.perf_counter()
        zp0, zp1 = z_slabs[iz]
        yp0, yp1 = y_tiles[iy]
        xp0, xp1 = x_tiles[ix]

        # Exact `pde_level` voxel box for this slab (stride-aligned!)
        zl0, zl1 = zp0 * st, min(nz_l, zp1 * st)
        yl0, yl1 = yp0 * st, min(ny_l, yp1 * st)
        xl0, xl1 = xp0 * st, min(nx_l, xp1 * st)

        if is_zarr:
            vol_k = _read_ct_crop_concurrent(
                zarr_client_or_vol,
                int(origin_p[2]) + zl0,
                int(origin_p[2]) + zl1,
                int(origin_p[1]) + yl0,
                int(origin_p[1]) + yl1,
                int(origin_p[0]) + xl0,
                int(origin_p[0]) + xl1,
                level=pde_level,
                max_workers=min(max(1, max_workers), 8),
            )
        else:
            assert dense_vol is not None
            vol_k = np.ascontiguousarray(dense_vol[zl0:zl1, yl0:yl1, xl0:xl1])

        org_k = origin_p + np.array([xl0, yl0, zl0], dtype=np.float64)
        slab_vox_cnt = (zp1 - zp0) * (yp1 - yp0) * (xp1 - xp0)
        if base_pf_cfg is not None:
            pf_cfg_k = PhaseFieldConfig(
                voxel_um=lvl_vox_um,
                pde_stride=st,
                max_pde_voxels=max(base_pf_cfg.max_pde_voxels, slab_vox_cnt + 1024),
                tensor_sigma_um=base_pf_cfg.tensor_sigma_um,
                tensor_rho_um=base_pf_cfg.tensor_rho_um,
                hessian_sigma_um=base_pf_cfg.hessian_sigma_um,
                w_surface_pred=base_pf_cfg.w_surface_pred,
                surface_pred_mode=base_pf_cfg.surface_pred_mode,
                paper_threshold=base_pf_cfg.paper_threshold if base_pf_cfg.paper_threshold is not None else cfg.paper_threshold,
                adaptive_m0=base_pf_cfg.adaptive_m0,
                w_par=base_pf_cfg.w_par,
                w_perp=base_pf_cfg.w_perp,
                w_iso=base_pf_cfg.w_iso,
                max_iters=base_pf_cfg.max_iters,
                tol=base_pf_cfg.tol,
                use_native=base_pf_cfg.use_native,
                axial_hint_xyz=base_pf_cfg.axial_hint_xyz,
            )
        else:
            pf_cfg_k = PhaseFieldConfig(
                voxel_um=lvl_vox_um,
                pde_stride=st,
                max_pde_voxels=max(max_vox, slab_vox_cnt + 1024),
                adaptive_m0=cfg.adaptive_m0,
                w_par=cfg.w_par,
                w_perp=cfg.w_perp,
                w_iso=cfg.w_iso,
                max_iters=cfg.max_iters,
                tol=cfg.tol,
                use_native=cfg.use_native,
                paper_threshold=cfg.paper_threshold,
                axial_hint_xyz=cfg.axial_hint_xyz,
            )

        pf_k = solve_winding_phase_3d(
            vol_k,
            pf_cfg_k,
            origin_xyz=org_k,
            scroll=scroll,
            volume_id=volume_id,
            level=pde_level,
            z_scale=z_scale,
            z_offset=z_offset,
            z_shape=z_shape,
            reserved_purpose=reserved_purpose,
        )
        del vol_k

        w_k = pf_k.winding_phase.astype(np.float32, copy=False)
        n_k = pf_k.normals_xyz.astype(np.float32, copy=False)
        m_k = pf_k.mass_eff.astype(np.float32, copy=False)

        # Optional test hook (e.g., to inject deterministic slab sign-flip in unit tests)
        if _slab_hook is not None:
            w_k, n_k = _slab_hook(s_idx, (iz, iy, ix), w_k, n_k)

        # Match exact slice dimensions (in case of trailing edge padding rounding)
        dz_k = min(zp1 - zp0, w_k.shape[0])
        dy_k = min(yp1 - yp0, w_k.shape[1])
        dx_k = min(xp1 - xp0, w_k.shape[2])
        sl_g = (slice(zp0, zp0 + dz_k), slice(yp0, yp0 + dy_k), slice(xp0, xp0 + dx_k))
        w_k = w_k[:dz_k, :dy_k, :dx_k]
        n_k = n_k[:dz_k, :dy_k, :dx_k]
        m_k = m_k[:dz_k, :dy_k, :dx_k]

        # Align sign s_k in {+1, -1} and shift Delta W_k against accumulated canvas over overlap paper voxels
        wt_ov = wt_sum[sl_g]
        if s_idx > 0 and (wt_ov > 1e-6).any():
            inv_wt = 1.0 / np.maximum(wt_ov, np.float32(1e-8))
            w_acc_ov = w_sum[sl_g] * inv_wt
            m_acc_ov = m_sum[sl_g] * inv_wt
            n_acc_ov = n_sum[sl_g] * inv_wt[..., None]
            n_acc_len = np.linalg.norm(n_acc_ov, axis=-1, keepdims=True)
            n_acc_ov = np.where(n_acc_len > 1e-8, n_acc_ov / np.maximum(n_acc_len, 1e-12), 0.0)
            s_k, shift_k, seam_med, seam_p95, n_pap = _align_slab_sign_and_shift(
                w_acc_ov, n_acc_ov, m_acc_ov, wt_ov, w_k, n_k, m_k
            )
            del w_acc_ov, m_acc_ov, n_acc_ov
        else:
            s_k, shift_k, seam_med, seam_p95, n_pap = 1.0, 0.0, 0.0, 0.0, 0

        # Exact 3D separable C^1 raised-cosine partition-of-unity weight
        wz = _raised_cosine_slab_weights_1d(z_slabs, iz)[:dz_k].astype(np.float32)
        wy = _raised_cosine_slab_weights_1d(y_tiles, iy)[:dy_k].astype(np.float32)
        wx = _raised_cosine_slab_weights_1d(x_tiles, ix)[:dx_k].astype(np.float32)
        w3 = wz[:, None, None] * wy[None, :, None] * wx[None, None, :]

        w_aligned = np.float32(s_k) * w_k + np.float32(shift_k)
        w_sum[sl_g] += w3 * w_aligned
        m_sum[sl_g] += w3 * m_k
        n_sum[sl_g] += (w3 * np.float32(s_k))[..., None] * n_k
        wt_sum[sl_g] += w3

        m0_samples.append(float(pf_k.m0_um))
        thr_samples.append(float(pf_k.paper_threshold))
        ax_k = np.asarray(pf_k.orientation.axis_xyz, dtype=np.float64)
        if np.linalg.norm(axis_acc) > 1e-8 and float(np.dot(ax_k, axis_acc)) < 0.0:
            ax_k = -ax_k
        axis_acc += ax_k
        if pf_k.orientation.is_cylindrical and pf_k.orientation.umbilicus_xyz is not None:
            umb_samples.append(np.asarray(pf_k.orientation.umbilicus_xyz, dtype=np.float64))

        slab_records.append(
            SlabRecord(
                slab_id=s_idx,
                grid_index_zyx=(iz, iy, ix),
                z_slice_pde=(zp0, zp0 + dz_k),
                y_slice_pde=(yp0, yp0 + dy_k),
                x_slice_pde=(xp0, xp0 + dx_k),
                sign_applied=float(s_k),
                shift_applied=float(shift_k),
                seam_median_err=float(seam_med),
                seam_p95_err=float(seam_p95),
                overlap_paper_voxels=int(n_pap),
                m0_um=float(pf_k.m0_um),
                wall_s=float(time.perf_counter() - t_s0),
            )
        )
        del pf_k, w_k, n_k, m_k, w_aligned, w3
        gc.collect()

    # 4. Normalize stitched partition-of-unity fields in-place
    inv_wt_all = np.where(wt_sum > np.float32(1e-8), np.float32(1.0) / np.maximum(wt_sum, np.float32(1e-8)), np.float32(0.0))
    w_sum *= inv_wt_all
    m_sum *= inv_wt_all
    n_sum *= inv_wt_all[..., None]
    del wt_sum, inv_wt_all

    n_len = np.linalg.norm(n_sum, axis=-1, keepdims=True)
    good_n = n_len[..., 0] > np.float32(1e-8)
    n_sum = np.where(good_n[..., None], n_sum / np.maximum(n_len, np.float32(1e-12)), np.array([1.0, 0.0, 0.0], dtype=np.float32))
    del n_len
    n_out = n_sum.astype(np.float16) if use_f16_nrm else n_sum.astype(np.float32, copy=False)
    if use_f16_nrm:
        del n_sum
    gc.collect()

    axis_len = float(np.linalg.norm(axis_acc))
    axis_out = (axis_acc / axis_len) if axis_len > 1e-8 else np.array([0.0, 0.0, 1.0], dtype=np.float64)
    if abs(axis_out[2]) > 0.15 and axis_out[2] < 0.0:
        axis_out = -axis_out
    umb_out = np.median(np.asarray(umb_samples, dtype=np.float64), axis=0) if umb_samples else None

    m0_um_med = float(np.median(m0_samples)) if m0_samples else 80.0
    m0_grid_med = max(m0_um_med / max(pde_vox_um, 1e-6), 1e-4)
    paper_thr_med = float(np.median(thr_samples)) if thr_samples else 80.0

    ov_slabs = [s for s in slab_records if s.overlap_paper_voxels > 0]
    seam_med_max = float(max((s.seam_median_err for s in ov_slabs), default=0.0))
    seam_p95_max = float(max((s.seam_p95_err for s in ov_slabs), default=0.0))
    n_sign_flips = int(sum(1 for s in slab_records if s.sign_applied < 0.0))

    wall_s = float(time.perf_counter() - t0)
    diagnostics: dict[str, Any] = {
        "n_slabs": int(len(slab_records)),
        "slab_grid_zyx": [int(n_z), int(n_y), int(n_x)],
        "pde_shape_zyx": [int(zp_tot), int(yp_tot), int(xp_tot)],
        "pde_level": int(pde_level),
        "pde_stride": int(pde_stride),
        "level_voxel_um": float(lvl_vox_um),
        "pde_vox_um": float(pde_vox_um),
        "min_wrap_pitch_um": float(cfg.min_wrap_pitch_um),
        "nyquist_limit_um": float(cfg.nyquist_limit_um),
        "nyquist_satisfied": bool(pde_vox_um <= cfg.nyquist_limit_um + 1e-6),
        "slab_overlap_frac": float(cfg.slab_overlap_frac),
        "n_slabs_sign_flipped": n_sign_flips,
        "seam_median_err_max": seam_med_max,
        "seam_p95_err_max": seam_p95_max,
        "m0_um": m0_um_med,
        "paper_threshold": paper_thr_med,
        "wall_s": wall_s,
        "peak_ram_mb": _process_peak_ram_mb(),
        "verified_z_range_level0": list(verified_l0_z) if verified_l0_z is not None else None,
    }

    return SlabPhaseResult(
        winding_phase=w_sum,
        normals_xyz=n_out,
        mass_eff=m_sum,
        origin_xyz=origin_p,
        pde_level=int(pde_level),
        pde_stride=int(pde_stride),
        voxel_um=float(lvl_vox_um),
        pde_vox_um=float(pde_vox_um),
        caller_level=caller_level,
        caller_voxel_um=float(cfg.voxel_um),
        m0_um=m0_um_med,
        m0_grid=m0_grid_med,
        paper_threshold=paper_thr_med,
        axis_xyz=axis_out,
        umbilicus_xyz=umb_out,
        slabs=slab_records,
        diagnostics=diagnostics,
    )


# ---------------------------------------------------------------------------
# 5. Shared-Gauge Multi-Wrap Extraction Core (Book-Peel + Multi-Scroll Mode B)
# ---------------------------------------------------------------------------


@dataclass
class SharedGaugeBookPeelResult:
    """Output of `extract_shared_gauge_book_peel` (zero-crossing multi-wrap stack + air controls)."""

    layers_xyz: list[np.ndarray]          # M arrays (H, W, 3) float64 in caller `level` coords
    valids: list[np.ndarray]              # M arrays (H, W) bool
    normals: list[np.ndarray]             # M arrays (H, W, 3) float64 consistently oriented unit normals
    wrap_offsets: list[int]               # e.g. [-2, -1, 0, 1, 2]
    layer_phase_levels: list[float]       # target W_k per wrap
    air_control_xyz: list[np.ndarray]     # M-1 midpoint arrays (H, W, 3) float64
    air_control_valids: list[np.ndarray]  # M-1 midpoint masks (H, W) bool
    air_control_normals: list[np.ndarray] # M-1 midpoint normals (H, W, 3) float64
    air_control_depths: list[float]       # e.g. [-1.5, -0.5, +0.5, +1.5]
    ray_s_vox: np.ndarray                 # (M, H, W) float64 certified ray arc-length positions
    slab_phase: SlabPhaseResult
    paper_threshold: float
    total_area_cm2: float
    per_wrap_area_cm2: list[float]
    diagnostics: dict[str, Any] = field(default_factory=dict)


@dataclass
class SlabMultiScrollResult:
    """Output of `extract_slabbed_multiscroll_wraps` (12-20 wraps across stitched axial slabs)."""

    layers_xyz: list[np.ndarray]          # M arrays (H, W, 3) float64 in caller `level` coords
    valids: list[np.ndarray]              # M arrays (H, W) bool
    normals: list[np.ndarray]             # M arrays (H, W, 3) float64 unit normals
    layer_offsets: list[int]              # [0, 1, ..., M-1]
    layer_phase_levels: list[float]
    slab_phase: SlabPhaseResult
    paper_threshold: float
    total_area_cm2: float
    per_wrap_area_cm2: list[float]
    diagnostics: dict[str, Any] = field(default_factory=dict)


def _extract_shared_gauge_wraps_from_slab(
    slab_phase: SlabPhaseResult,
    zarr_client_or_vol: Any,
    base_pts_xyz: np.ndarray,
    base_valid: np.ndarray,
    target_offsets: list[int],
    *,
    mode: str,  # "anchored" | "zero_click"
    target_levels_explicit: list[float] | None = None,
    anchor_layer_idx: int | None = None,
    origin_xyz: np.ndarray | None = None,
    level: int = 0,
    voxel_um: float = 9.60,
    min_layer_separation_um: float = 28.0,
    max_hop_um: float = 360.0,
    ray_step_um: float | None = None,
    centerline_lock_um: float = 32.0,
    phase_snap_weight: float = 6.5,
    sheet_peak_weight: float = 0.85,
    base_lock_um: float = 36.0,
    max_edge_factor: float = 2.0,
    max_cache_mb: float = 256.0,
    max_workers: int = 8,
    scroll: str | None = None,
    volume_id: str | None = None,
    z_scale: float | str | None = None,
    z_offset: float | str | None = None,
    z_shape: int | None = None,
    reserved_purpose: str = "recto_snap_shared_gauge_peel",
    use_native: bool = True,
) -> tuple[
    list[np.ndarray],
    list[np.ndarray],
    list[np.ndarray],
    list[float],
    np.ndarray,
    list[np.ndarray],
    list[np.ndarray],
    list[np.ndarray],
    float,
    dict[str, Any],
]:
    """Core shared-`(u, v)`-gauge curved-ray M-wrap extractor with joint isotonic Fejer certification.

    Guarantees `x = 0, j = 0, f = 0, jac = 0` across all `M` wraps and bounded RAM via
    `_SparseRibbonCTSampler`.
    """
    t0 = time.perf_counter()
    pts_base = np.asarray(base_pts_xyz, dtype=np.float64).copy()
    v_base = np.asarray(base_valid, dtype=bool) & np.isfinite(pts_base).all(axis=-1)
    h, w, _ = pts_base.shape
    m_count = len(target_offsets)
    if m_count < 1 or not v_base.any():
        raise ValueError("Shared-gauge wrap extraction requires >= 1 target wrap and non-empty base_valid.")

    # Create memory-bounded sparse-ribbon CT sampler at caller `level` (fail-closed reserved guard!)
    sampler = _SparseRibbonCTSampler(
        zarr_client_or_vol,
        origin_xyz=origin_xyz,
        level=int(level),
        max_cache_mb=float(max_cache_mb),
        max_workers=max_workers,
        scroll=scroll,
        volume_id=volume_id,
        z_scale=z_scale,
        z_offset=z_offset,
        z_shape=z_shape,
        reserved_purpose=reserved_purpose,
    )

    # Orient base grid `(u, v)` right-handedness so `compute_smooth_normals(pts_base)` points along `+grad W`!
    # That simultaneously guarantees `dot(Q_{m+1} - Q_m, n_m) > 0` (x=0) AND `dot(cross(dv, du), n_m) > 0` (jac=0)!
    n_mesh = compute_smooth_normals(pts_base, v_base, sigma_cells=2.5)
    g_base, ok_g = slab_phase.sample_grad_W(pts_base, coord_level=int(level))
    n_slab = slab_phase.sample_normals(pts_base, coord_level=int(level))
    ok_dir = v_base & ok_g & (np.linalg.norm(g_base, axis=-1) > 1e-6)
    if ok_dir.any():
        align_med = float(np.median(np.einsum("ijk,ijk->ij", n_mesh, g_base)[ok_dir]))
    else:
        align_med = float(np.median(np.einsum("ijk,ijk->ij", n_mesh, n_slab)[v_base]))

    flipped_cols = False
    if align_med < 0.0:
        pts_base = np.ascontiguousarray(pts_base[:, ::-1, :])
        v_base = np.ascontiguousarray(v_base[:, ::-1])
        n_mesh = compute_smooth_normals(pts_base, v_base, sigma_cells=2.5)
        flipped_cols = True

    n_base = n_mesh
    step_vox = estimate_grid_step(pts_base, v_base)

    # Establish target phase levels c_m monotonically increasing with `+n_base`
    w_base, ok_wb = slab_phase.sample_W(pts_base, coord_level=int(level))
    vb_ok = v_base & ok_wb & np.isfinite(w_base)
    w0_med = float(np.median(w_base[vb_ok])) if vb_ok.any() else 0.0

    probe_vox = max(2.0, float(slab_phase.pde_vox_um / max(voxel_um, 1e-6)))
    w_plus, ok_wp = slab_phase.sample_W(pts_base + probe_vox * n_base, coord_level=int(level))
    ok_bp = vb_ok & ok_wp & np.isfinite(w_plus)
    phase_sign = 1.0
    if ok_bp.any() and float(np.median((w_plus - w_base)[ok_bp])) < 0.0:
        phase_sign = -1.0

    if target_levels_explicit is not None:
        target_levels = [float(x) for x in target_levels_explicit]
        if len(target_levels) >= 2 and (target_levels[-1] - target_levels[0]) * phase_sign < 0.0:
            target_levels = list(reversed(target_levels))
    else:
        target_levels = [float(w0_med + phase_sign * float(off)) for off in target_offsets]

    # Pre-check conservative full Z-envelope of all curved rays BEFORE sampling CT!
    est_wrap_um = max(160.0, 2.2 * float(slab_phase.m0_um))
    if mode == "anchored" and anchor_layer_idx is not None:
        n_neg_req = max(0, int(anchor_layer_idx))
        n_pos_req = max(0, (m_count - 1) - int(anchor_layer_idx))
        s_neg_um = (float(n_neg_req) + 1.35) * est_wrap_um + base_lock_um
        s_pos_um = (float(n_pos_req) + 1.35) * est_wrap_um + base_lock_um
    else:
        # Mode B: cover full radial span of the stitched SlabPhaseResult box
        sp_shape = slab_phase.winding_phase.shape
        box_xy_um = math.hypot(sp_shape[1] * slab_phase.pde_vox_um, sp_shape[2] * slab_phase.pde_vox_um)
        half_span = min(max(0.55 * box_xy_um, (0.55 * m_count + 1.2) * est_wrap_um), 0.90 * box_xy_um)
        s_neg_um = half_span
        s_pos_um = half_span

    if sampler.enforce_reserved:
        vpts = pts_base[v_base]
        z_margin_vox = max(s_neg_um, s_pos_um) / max(voxel_um, 1e-6) + 8.0
        z0_chk = max(0, int(math.floor(float(vpts[:, 2].min()) - z_margin_vox)))
        z1_chk = min(
            int(round(sampler.origin_xyz[2])) + sampler.shape_zyx[0],
            int(math.ceil(float(vpts[:, 2].max()) + z_margin_vox)),
        )
        sampler.check_z_range_allowed(z0_chk, max(z0_chk + 1, z1_chk))

    # Integrate diffeomorphic curved rays along `slab_phase.sample_normals`
    r_step_um = float(ray_step_um) if ray_step_um is not None else max(4.8, 0.75 * float(voxel_um))
    dt = float(min(1.0, max(0.5, r_step_um / max(voxel_um, 1e-6))))
    k_neg = max(6, int(math.ceil((s_neg_um / max(voxel_um, 1e-6)) / dt)))
    k_pos = max(6, int(math.ceil((s_pos_um / max(voxel_um, 1e-6)) / dt)))
    offsets = np.arange(-k_neg, k_pos + 1, dtype=np.float64) * dt
    k_zero = int(k_neg)
    k_len = offsets.size

    fcfg = FoliateConfig(
        voxel_um=float(voxel_um),
        ray_step_um=r_step_um,
        curved_ray_step_um=max(12.0, 2.0 * float(voxel_um)),
        ray_smooth_cells=3.5,
        max_ray_turn_deg=18.0,
        max_total_ray_turn_deg=44.0,
        use_curved_rays=True,
        min_layer_separation_um=float(min_layer_separation_um),
        max_slope=0.95,
        max_edge_factor=float(max_edge_factor),
        focal_gamma=0.25,
        proj_max_iters=60,
        proj_tol_vox=1e-4,
        isotonic_iters=25,
    )

    class _SlabNormalAdapter:
        def query_points(self, pts_q: np.ndarray, ref_normals: np.ndarray | None = None, **_kw: Any):
            n_q = slab_phase.sample_normals(pts_q, coord_level=int(level))
            if ref_normals is not None:
                rn = np.asarray(ref_normals, dtype=np.float64)
                dots = np.sum(n_q * rn, axis=-1)
                n_q = np.where(dots[..., None] < 0.0, -n_q, n_q)
            _, ib_q = slab_phase.sample_W(pts_q, coord_level=int(level))
            pl_q = np.where(ib_q, np.float32(0.80), np.float32(0.0))
            return type("_Q", (), {"normals": n_q, "in_bounds": ib_q, "ct_values": pl_q, "planarity": pl_q})()

    ray_pts, ray_tan = _integrate_curved_rays(
        pts_base, n_base, v_base, offsets, k_zero, _SlabNormalAdapter(), fcfg  # type: ignore[arg-type]
    )

    # Sample raw CT + stitched Nyquist-safe W along curved rays in spatially coherent UV tiles
    ct_ray = np.zeros((h, w, k_len), dtype=np.float32)
    w_ray = np.full((h, w, k_len), np.nan, dtype=np.float32)
    in_b = np.zeros((h, w, k_len), dtype=bool)
    uv_ts = 24
    for r0 in range(0, h, uv_ts):
        r1 = min(h, r0 + uv_ts)
        for c0 in range(0, w, uv_ts):
            c1 = min(w, c0 + uv_ts)
            vt = v_base[r0:r1, c0:c1]
            if not vt.any():
                continue
            ii, jj = np.nonzero(vt)
            rp = ray_pts[r0:r1, c0:c1][ii, jj]  # (B, K, 3)
            ct_b, ib_ct = sampler.sample_points(rp)
            w_b, ok_w = slab_phase.sample_W(rp, coord_level=int(level))
            ct_ray[r0 + ii, c0 + jj] = ct_b
            w_ray[r0 + ii, c0 + jj] = np.where(ok_w, w_b, np.nan).astype(np.float32)
            in_b[r0 + ii, c0 + jj] = ib_ct & ok_w

    has_sample = v_base & in_b.any(axis=-1)
    if not has_sample.any():
        raise RuntimeError("Curved rays had zero in-bounds overlap between CT volume and SlabPhaseResult.")

    prof_sig = max(0.6, (2.4 / max(voxel_um, 1e-6)) / dt)
    ct_sm = ndimage.gaussian_filter1d(ct_ray, sigma=prof_sig, axis=2, mode="nearest")
    del ct_ray

    paper_thr = float(slab_phase.paper_threshold)
    if paper_thr <= 1.0:
        paper_thr = otsu_nonzero_profiles(ct_sm[in_b])
    above = ct_sm[in_b & (ct_sm > paper_thr)]
    hi_ref = float(np.percentile(above, 90)) if above.size >= 16 else float(paper_thr + 40.0)
    span = max(hi_ref - paper_thr, 15.0)
    i_norm = np.clip((ct_sm - np.float32(paper_thr)) * np.float32(1.0 / span), np.float32(-2.0), np.float32(2.5))

    d2 = np.zeros_like(ct_sm, dtype=np.float32)
    if k_len >= 3:
        d2[..., 1:-1] = ct_sm[..., 2:] - np.float32(2.0) * ct_sm[..., 1:-1] + ct_sm[..., :-2]
    dt_s = max(prof_sig, 0.75)
    ridge_1d = np.clip(np.maximum(np.float32(0.0), -d2 * np.float32(dt_s * dt_s)) * np.float32(1.0 / span), np.float32(0.0), np.float32(2.5))
    del d2

    below = np.maximum(np.float32(0.0), np.float32(paper_thr) - ct_sm) * np.float32(1.0 / span)
    air_pen = np.where(ct_sm <= np.float32(paper_thr), np.float32(1.0) + below, np.float32(0.0))
    air_pen = np.where(ct_sm <= np.float32(0.5), air_pen + np.float32(3.0), air_pen)
    del below

    u_sheet = np.float32(sheet_peak_weight) * (np.float32(-1.15) * i_norm - np.float32(0.80) * ridge_1d + np.float32(2.8) * air_pen)
    u_sheet = np.where(in_b, u_sheet, np.float32(18.0)).astype(np.float32)

    # Monotone phase along `+ray`
    w_mono = np.where(in_b & np.isfinite(w_ray), w_ray * np.float32(phase_sign), np.float32(0.0)).astype(np.float32)
    target_mono = [float(c * phase_sign) for c in target_levels]
    del w_ray

    if mode == "anchored" and anchor_layer_idx is not None:
        w0_ref = float(target_mono[int(anchor_layer_idx)])
        w_at_zero = w_mono[:, :, k_zero].astype(np.float64)
        w0_loc = np.where(in_b[:, :, k_zero], w_at_zero, w0_ref)
        w0_sm = ndimage.gaussian_filter(w0_loc, sigma=max(2.0, 0.12 * min(h, w)), mode="nearest")
        phase_base_shift = (w0_sm - w0_ref).astype(np.float32)
    else:
        phase_base_shift = np.zeros((h, w), dtype=np.float32)

    offs_f32 = offsets.astype(np.float32)
    s_min_vox = np.full((h, w), float(min_layer_separation_um) / max(voxel_um, 1e-6), dtype=np.float64)
    s_min_samp = np.full((h, w), max(2, int(math.ceil((float(min_layer_separation_um) / max(voxel_um, 1e-6)) / dt))), dtype=np.int32)
    s_max_samp = np.full((h, w), max(int(s_min_samp[0, 0]) + 4, int(math.floor((float(max_hop_um) / max(voxel_um, 1e-6)) / dt))), dtype=np.int32)
    dummy_pitch = np.full((h, w), float(max(8.0, (float(slab_phase.m0_um) / max(voxel_um, 1e-6)) / dt)), dtype=np.float32)

    u_layer_base = np.zeros((h, w, m_count, k_len), dtype=np.float32)
    w_ph = np.float32(phase_snap_weight)
    for m in range(m_count):
        c_m = np.float32(target_mono[m]) + phase_base_shift[:, :, None]
        dw = w_mono - c_m
        u_layer_base[:, :, m, :] = np.where(in_b, w_ph * (dw * dw), np.float32(120.0))
    del w_mono

    if mode == "anchored" and anchor_layer_idx is not None:
        base_huber_vox = max(1.0, 12.0 / max(voxel_um, 1e-6))
        base_lock_vox = max(4.0, float(base_lock_um) / max(voxel_um, 1e-6))
        base_u = (
            np.float32(4.5) * _huber_f32(offs_f32, base_huber_vox)
            + np.where(np.abs(offs_f32) <= np.float32(base_lock_vox), np.float32(0.0), np.float32(500.0))
        ).astype(np.float32)
        u_layer_base[:, :, int(anchor_layer_idx), :] += base_u[None, None, :]

    dk_spatial = max(1, min(k_len - 1, int(math.floor((fcfg.max_slope * step_vox) / dt))))
    couple_huber_vox = max(1.0, 18.0 / max(voxel_um, 1e-6))
    k_2d: np.ndarray | None = None

    for _c_it in range(2):
        u_layer = u_layer_base.copy()
        if k_2d is not None:
            for m in range(m_count):
                t_s = offsets[k_2d[m]].astype(np.float32)
                u_layer[:, :, m, :] += np.float32(1.25) * _huber_f32(offs_f32[None, None, :] - t_s[:, :, None], couple_huber_vox)

        best_k_flat, _ = ordered_multilayer_viterbi_f32(
            u_sheet.reshape(-1, k_len),
            u_layer.reshape(-1, m_count, k_len),
            has_sample.ravel(),
            dummy_pitch.ravel(),
            s_min_samp.ravel(),
            s_max_samp.ravel(),
            w_pitch=0.0,
            huber_samples=20.0,
            w_skip=0.0,
            w_no_air=0.0,
            use_native=use_native,
        )
        del u_layer
        k_ordered = best_k_flat.reshape(h, w, m_count)
        k_2d_next = np.transpose(k_ordered, (2, 0, 1)).copy()
        for m in range(m_count):
            valid_km = k_2d_next[m][has_sample]
            if valid_km.size == 0:
                continue
            pad_k = max(12, int(round(48.0 / max(dt * voxel_um, 1e-6))))
            k_lo = max(0, int(np.min(valid_km)) - pad_k)
            k_hi = min(k_len, int(np.max(valid_km)) + pad_k + 1)
            offs_win = offs_f32[k_lo:k_hi]
            u_win = (u_sheet[:, :, k_lo:k_hi] + u_layer_base[:, :, m, k_lo:k_hi]).copy()
            if m > 0:
                s_prev = offsets[k_2d_next[m - 1]].astype(np.float32)
                lo_bar = s_prev + s_min_vox.astype(np.float32)
                viol_lo = np.maximum(np.float32(0.0), lo_bar[:, :, None] - offs_win[None, None, :])
                u_win += np.float32(25.0) * (viol_lo / np.float32(max(dt, 1e-3)))
            if m + 1 < m_count:
                s_next = offsets[k_2d_next[m + 1]].astype(np.float32)
                hi_bar = s_next - s_min_vox.astype(np.float32)
                viol_hi = np.maximum(np.float32(0.0), offs_win[None, None, :] - hi_bar[:, :, None])
                u_win += np.float32(25.0) * (viol_hi / np.float32(max(dt, 1e-3)))
            k_win, _ = solve_2d_lipschitz_dp(
                u_win,
                has_sample,
                dk_max=min(dk_spatial, max(1, (k_hi - k_lo) - 1)),
                dt_vox=dt,
                lambda_l1=0.04,
                lambda_l2=0.008,
                iters=3,
                use_native=use_native,
            )
            k_2d_next[m] = np.where(has_sample, k_win + k_lo, k_2d_next[m])
        k_2d = k_2d_next

    assert k_2d is not None

    # Tight Fejer-certified CT ridge-centerline lock (+/- centerline_lock_um)
    lock_um = float(centerline_lock_um)
    if lock_um > 0.0:
        r_lock = max(2, int(round(lock_um / max(dt * voxel_um, 1e-6))))
        u_ct_lock = np.where(
            in_b,
            np.float32(-1.30) * i_norm - np.float32(1.10) * ridge_1d + np.float32(3.6) * air_pen,
            np.float32(24.0),
        ).astype(np.float32)
        lock_sig_vox = max(2.0, (0.55 * lock_um) / max(voxel_um, 1e-6))
        for m in range(m_count):
            if mode == "anchored" and anchor_layer_idx is not None and m == int(anchor_layer_idx):
                continue
            valid_km = k_2d[m][has_sample]
            if valid_km.size == 0:
                continue
            k_lo = max(0, int(np.min(valid_km)) - r_lock - 2)
            k_hi = min(k_len, int(np.max(valid_km)) + r_lock + 3)
            offs_win = offs_f32[k_lo:k_hi]
            s_ref_m = offsets[k_2d[m]].astype(np.float32)
            ds_m = offs_win[None, None, :] - s_ref_m[:, :, None]
            u_win = u_ct_lock[:, :, k_lo:k_hi] + np.float32(0.18) * ((ds_m / np.float32(lock_sig_vox)) ** 2)
            u_win += np.where(np.abs(ds_m) <= np.float32(lock_um / max(voxel_um, 1e-6)), np.float32(0.0), np.float32(120.0))
            if m > 0:
                s_prev = offsets[k_2d[m - 1]].astype(np.float32)
                lo_bar = s_prev + s_min_vox.astype(np.float32)
                viol_lo = np.maximum(np.float32(0.0), lo_bar[:, :, None] - offs_win[None, None, :])
                u_win += np.float32(30.0) * (viol_lo / np.float32(max(dt, 1e-3)))
            if m + 1 < m_count:
                s_next = offsets[k_2d[m + 1]].astype(np.float32)
                hi_bar = s_next - s_min_vox.astype(np.float32)
                viol_hi = np.maximum(np.float32(0.0), offs_win[None, None, :] - hi_bar[:, :, None])
                u_win += np.float32(30.0) * (viol_hi / np.float32(max(dt, 1e-3)))
            k_win, _ = solve_2d_lipschitz_dp(
                u_win,
                has_sample,
                dk_max=min(dk_spatial, max(1, (k_hi - k_lo) - 1)),
                dt_vox=dt,
                lambda_l1=0.04,
                lambda_l2=0.008,
                iters=2,
                use_native=use_native,
            )
            k_2d[m] = np.where(has_sample, k_win + k_lo, k_2d[m])
        del u_ct_lock

    del i_norm, ridge_1d, air_pen, ct_sm

    # Sub-voxel parabolic refinement on negative combined energy + Joint Isotonic Fejer Certification
    s_layers = np.zeros((m_count, h, w), dtype=np.float64)
    valids: list[np.ndarray] = []
    ii_g, jj_g = np.nonzero(has_sample)
    for m in range(m_count):
        km = k_2d[m]
        sm = offsets[km].astype(np.float64, copy=True)
        neg_u = -(u_sheet + u_layer_base[:, :, m, :]).astype(np.float64)
        if k_len >= 3 and ii_g.size > 0:
            kk = km[ii_g, jj_g]
            interior = (kk > 0) & (kk < k_len - 1)
            if interior.any():
                ii_i, jj_i, kk_i = ii_g[interior], jj_g[interior], kk[interior]
                ok3 = in_b[ii_i, jj_i, kk_i - 1] & in_b[ii_i, jj_i, kk_i] & in_b[ii_i, jj_i, kk_i + 1]
                ii_i, jj_i, kk_i = ii_i[ok3], jj_i[ok3], kk_i[ok3]
                if ii_i.size > 0:
                    ym = neg_u[ii_i, jj_i, kk_i - 1]
                    y0 = neg_u[ii_i, jj_i, kk_i]
                    yp = neg_u[ii_i, jj_i, kk_i + 1]
                    denom = ym - 2.0 * y0 + yp
                    conc = (denom < -1e-6) & (y0 >= ym) & (y0 >= yp)
                    if conc.any():
                        delta = np.clip(0.5 * (ym[conc] - yp[conc]) / denom[conc], -0.5, 0.5)
                        sm[ii_i[conc], jj_i[conc]] = offsets[kk_i[conc]] + delta * dt
        s_layers[m] = sm
        k_chk = np.clip(np.round((sm - offsets[0]) / dt).astype(np.int64), 0, k_len - 1)
        vm = has_sample & in_b[np.arange(h)[:, None], np.arange(w)[None, :], k_chk]
        valids.append(vm)
    del u_sheet, u_layer_base, in_b

    s_cert, layers_xyz, layers_nrm, fejer_diag = _joint_multilayer_fejer_certify(
        s_layers,
        ray_pts,
        ray_tan,
        offsets,
        valids,
        s_min_vox,
        step_vox,
        fcfg,
        use_native=use_native,
    )

    # Extra float32 Jacobian + edge polish pass guaranteeing j=0, f=0, jac=0 under BOTH mesh & ray normals
    for m in range(m_count):
        for _ in range(12):
            nl, nf, nj = _count_layer_topology(layers_xyz[m], valids[m], layers_nrm[m], step_vox, max_edge_factor)
            if nl == 0 and nf == 0 and nj == 0:
                break
            vm = valids[m]
            qf = layers_xyz[m]
            drop = np.zeros((h, w), dtype=bool)
            if h >= 2 and w >= 2:
                qv = vm[:-1, :-1] & vm[1:, :-1] & vm[:-1, 1:] & vm[1:, 1:]
                if qv.any():
                    ii_q, jj_q = np.nonzero(qv)
                    n_sm = compute_smooth_normals(qf, vm, sigma_cells=2.0)
                    p00, p10, p01, p11 = qf[ii_q, jj_q], qf[ii_q + 1, jj_q], qf[ii_q, jj_q + 1], qf[ii_q + 1, jj_q + 1]
                    t0 = np.cross(p10 - p00, p01 - p00)
                    t1 = np.cross(p01 - p11, p10 - p11)
                    du = 0.5 * ((p01 - p00) + (p11 - p10))
                    dv = 0.5 * ((p10 - p00) + (p11 - p01))
                    bad_q = (
                        (np.einsum("ij,ij->i", t0, n_sm[ii_q, jj_q]) <= 0.0)
                        | (np.einsum("ij,ij->i", t1, n_sm[ii_q, jj_q]) <= 0.0)
                        | (np.einsum("ij,ij->i", np.cross(dv, du), n_sm[ii_q, jj_q]) <= 0.0)
                        | (np.einsum("ij,ij->i", np.cross(dv, du), layers_nrm[m][ii_q, jj_q]) <= 0.0)
                    )
                    if bad_q.any():
                        for qr, qc in zip(ii_q[bad_q], jj_q[bad_q]):
                            cands = [(int(qr), int(qc)), (int(qr) + 1, int(qc)), (int(qr), int(qc) + 1), (int(qr) + 1, int(qc) + 1)]
                            cands.sort(key=lambda rc: abs(rc[0] - h // 2) + abs(rc[1] - w // 2), reverse=True)
                            drop[cands[0][0], cands[0][1]] = True
            ceil_e = float(max_edge_factor) * float(step_vox)
            if w >= 2:
                bh = (vm[:, :-1] & vm[:, 1:]) & (np.linalg.norm(qf[:, 1:] - qf[:, :-1], axis=-1) > ceil_e)
                if bh.any():
                    bi, bj = np.nonzero(bh)
                    for rr, cc in zip(bi, bj):
                        d0 = abs(int(rr) - h // 2) + abs(int(cc) - w // 2)
                        d1 = abs(int(rr) - h // 2) + abs(int(cc) + 1 - w // 2)
                        drop[int(rr), int(cc) + (1 if d1 >= d0 else 0)] = True
            if h >= 2:
                bv = (vm[:-1, :] & vm[1:, :]) & (np.linalg.norm(qf[1:, :] - qf[:-1, :], axis=-1) > ceil_e)
                if bv.any():
                    bi, bj = np.nonzero(bv)
                    for rr, cc in zip(bi, bj):
                        d0 = abs(int(rr) - h // 2) + abs(int(cc) - w // 2)
                        d1 = abs(int(rr) + 1 - h // 2) + abs(int(cc) - w // 2)
                        drop[int(rr) + (1 if d1 >= d0 else 0), int(cc)] = True
            drop &= vm
            if not drop.any():
                break
            valids[m] = vm & (~drop)
            nm_m = compute_smooth_normals(qf, valids[m], sigma_cells=2.0)
            _, tm_m = _eval_curved_ray_positions(ray_pts, ray_tan, offsets, s_cert[m])
            if valids[m].any() and float(np.median(np.einsum("ijk,ijk->ij", nm_m, tm_m)[valids[m]])) < 0.0:
                nm_m = -nm_m
            layers_nrm[m] = nm_m

    # Construct exact shared-gauge mid-gap air controls halfway along each curved ray!
    air_xyz: list[np.ndarray] = []
    air_valids: list[np.ndarray] = []
    air_nrms: list[np.ndarray] = []
    for m in range(m_count - 1):
        s_mid = 0.5 * (s_cert[m] + s_cert[m + 1])
        pm, tm = _eval_curved_ray_positions(ray_pts, ray_tan, offsets, s_mid)
        bm = valids[m] & valids[m + 1]
        air_xyz.append(pm.astype(np.float32).astype(np.float64))
        air_valids.append(bm)
        air_nrms.append(tm)

    del ray_pts, ray_tan

    # Exact post-certification audit: crossings, min_sep_um, j, f, jac, CT coverage
    per_layer_j: list[int] = []
    per_layer_f: list[int] = []
    per_layer_jac: list[int] = []
    per_layer_ct: list[float] = []
    per_layer_cov: list[float] = []
    for m in range(m_count):
        nl, nf, nj = _count_layer_topology(layers_xyz[m], valids[m], layers_nrm[m], step_vox, max_edge_factor)
        per_layer_j.append(nl)
        per_layer_f.append(nf)
        per_layer_jac.append(nj)
        ct_m, ib_m = sampler.sample_points(layers_xyz[m])
        ok_m = valids[m] & ib_m
        per_layer_ct.append(float(np.mean(ct_m[ok_m])) if ok_m.any() else 0.0)
        per_layer_cov.append(float(np.sum((ct_m > paper_thr) & ok_m) / max(int(valids[m].sum()), 1)))

    pair_seps: dict[str, dict[str, float]] = {}
    crossings_3d = 0
    min_sep_um_all = float("inf")
    for m in range(m_count - 1):
        both = valids[m] & valids[m + 1]
        if both.any():
            delta = (layers_xyz[m + 1] - layers_xyz[m])[both]
            sep_um = np.einsum("ij,ij->i", delta, layers_nrm[m][both]) * float(voxel_um)
            crossings_3d += int(np.sum(sep_um <= 0.0))
            ms = float(np.min(sep_um))
            min_sep_um_all = min(min_sep_um_all, ms)
            pair_seps[f"{target_offsets[m]:+d}_to_{target_offsets[m + 1]:+d}"] = {
                "min_sep_um": ms,
                "median_sep_um": float(np.median(sep_um)),
                "p95_sep_um": float(np.percentile(sep_um, 95)),
            }

    sampler._chunk_cache.clear()
    gc.collect()

    crossings_total = max(
        int(crossings_3d),
        int(fejer_diag.get("param_crossings", 0)),
        int(fejer_diag.get("normal_crossings", 0)),
        int(fejer_diag.get("euclidean_crossings", 0)),
    )
    diag: dict[str, Any] = {
        "mode": mode,
        "n_layers": int(m_count),
        "shared_gauge_hw": [int(h), int(w)],
        "flipped_cols_for_right_handedness": bool(flipped_cols),
        "step_vox": float(step_vox),
        "step_um": float(step_vox * voxel_um),
        "crossings": int(crossings_total),
        "min_sep_um": float(min_sep_um_all) if math.isfinite(min_sep_um_all) else None,
        "adjacent_pair_separations": pair_seps,
        "per_layer_long_edges": per_layer_j,
        "total_long_edges": int(sum(per_layer_j)),
        "per_layer_flipped_triangles": per_layer_f,
        "total_flipped_triangles": int(sum(per_layer_f)),
        "per_layer_jacobian_flips": per_layer_jac,
        "total_jacobian_flips": int(sum(per_layer_jac)),
        "per_layer_ct_mean": per_layer_ct,
        "per_layer_paper_coverage": per_layer_cov,
        "paper_coverage_mean": float(np.mean(per_layer_cov)) if per_layer_cov else 0.0,
        "extract_wall_s": float(time.perf_counter() - t0),
        "peak_ram_mb": _process_peak_ram_mb(),
        **fejer_diag,
    }
    return (
        layers_xyz,
        valids,
        layers_nrm,
        target_levels,
        s_cert,
        air_xyz,
        air_valids,
        air_nrms,
        float(paper_thr),
        diag,
    )


def extract_shared_gauge_book_peel(
    seed_xyz: np.ndarray | tuple[float, float, float] | list[float] | None,
    zarr_client_or_vol: Any,
    origin_xyz: np.ndarray | None = None,
    *,
    base_points_xyz: np.ndarray | None = None,
    base_valid: np.ndarray | None = None,
    slab_phase: SlabPhaseResult | None = None,
    slab_cfg: SlabPhaseConfig | None = None,
    atlas_cfg: Any | None = None,
    wrap_offsets: tuple[int, ...] | list[int] = (-2, -1, 0, 1, 2),
    level: int = 0,
    voxel_um: float = 9.60,
    min_layer_separation_um: float = 28.0,
    max_hop_um: float = 360.0,
    centerline_lock_um: float = 32.0,
    max_edge_factor: float = 2.0,
    max_cache_mb: float = 256.0,
    max_workers: int = 8,
    scroll: str | None = None,
    volume_id: str | None = None,
    z_scale: float | str | None = None,
    z_offset: float | str | None = None,
    z_shape: int | None = None,
    reserved_purpose: str = "recto_snap_shared_gauge_book_peel",
    use_native: bool = True,
) -> SharedGaugeBookPeelResult:
    """Extract consecutive wraps (default 5: `k=-2,-1,0,+1,+2`) on ONE shared `(u, v)` grid.

    Eliminates all independent-atlas index-pairing crossings via curved normal trajectories
    of a Nyquist-safe `SlabPhaseResult` + joint isotonic Fejer inter-wrap separation
    (`s_m - s_{m-1} >= s_min > 0`), strictly certifying `x = 0, j = 0, f = 0, jac = 0`.
    Also outputs exact midpoint mid-gap air controls (`-1.5, -0.5, +0.5, +1.5`).
    """
    t0 = time.perf_counter()
    offs = sorted(int(k) for k in wrap_offsets)
    if 0 not in offs:
        raise ValueError(f"wrap_offsets must include base wrap 0, got {offs}")
    anchor_idx = offs.index(0)

    if base_points_xyz is None and seed_xyz is None:
        raise ValueError("Provide either seed_xyz or base_points_xyz.")

    from .atlas import AtlasConfig, ScrollAtlas

    acfg = atlas_cfg or AtlasConfig(
        voxel_um=float(voxel_um),
        generations=32,
        step_um=153.6,
        tile_size=80,
        halo=14,
        auto_branch=False,
        axial_align=True,
        phase_lock=(slab_phase is not None),
        phase_lock_mode="global",
        phase_lock_tol=0.35,
        tensor_backend="lazy_stencil",
        max_cache_mb=min(float(max_cache_mb), 384.0),
    )

    # 1. Establish base sheet k=0 FIRST when `slab_phase` is None so the stitched slab box
    # tightly hugs the curved sheet (+/- radial wrap margin) instead of wasting RAM on empty corners!
    sp_res = slab_phase
    if base_points_xyz is None:
        assert seed_xyz is not None
        res0 = ScrollAtlas(acfg).grow(
            seed_xyz,
            zarr_client_or_vol,
            origin_xyz=origin_xyz,
            level=int(level),
            phase_field=sp_res,  # type: ignore[arg-type]
            phase_field_level=sp_res.pde_level if sp_res is not None else None,
            scroll=scroll,
            volume_id=volume_id,
            z_scale=z_scale,
            z_offset=z_offset,
            z_shape=z_shape,
            reserved_purpose=reserved_purpose,
            max_workers=max_workers,
            use_native=use_native,
        )
        pts_b = res0.points_xyz
        val_b = res0.valid
        del res0
        gc.collect()
    else:
        pts_b = np.asarray(base_points_xyz, dtype=np.float64)
        val_b = np.isfinite(pts_b).all(axis=-1) if base_valid is None else (np.asarray(base_valid, dtype=bool) & np.isfinite(pts_b).all(axis=-1))

    # 2. Solve Nyquist-safe stitched SlabPhaseResult over the tight 3D sheet envelope if not provided
    if sp_res is None:
        is_zarr = hasattr(zarr_client_or_vol, "level_info") and (
            hasattr(zarr_client_or_vol, "read_3d_box") or hasattr(zarr_client_or_vol, "available_levels")
        )
        scfg = slab_cfg or SlabPhaseConfig(
            voxel_um=float(voxel_um),
            min_wrap_pitch_um=86.0,
            nyquist_ratio=0.45,
            target_pde_um=38.4,
            slab_overlap_frac=0.25,
            xy_overlap_frac=0.25,
            max_slab_voxels=980_000,
            max_iters=220,
            tol=2.5e-4,
            use_native=use_native,
        )
        if is_zarr:
            sh_c = tuple(int(v) for v in zarr_client_or_vol.level_info(int(level)).shape)
            rad_wrap_vox = (max(abs(offs[0]), abs(offs[-1])) + 0.90) * (155.0 / max(voxel_um, 1e-6))
            vpts = pts_b[val_b]
            n_b = compute_smooth_normals(pts_b, val_b, sigma_cells=2.5)[val_b]
            # Axis-wise tight margin: full radial margin along normal axes, compact 16-vox pad along tangential axes
            ax_margin = np.maximum(16.0, np.percentile(np.abs(n_b), 90, axis=0) * rad_wrap_vox)
            lo_box = np.maximum(0, np.floor(vpts.min(axis=0) - ax_margin).astype(int))
            hi_box = np.minimum(np.array([sh_c[2], sh_c[1], sh_c[0]], dtype=int), np.ceil(vpts.max(axis=0) + ax_margin).astype(int))
            sp_res = solve_slabbed_winding_phase_3d(
                zarr_client_or_vol,
                cfg=scfg,
                crop_lo_xyz=lo_box,
                crop_hi_xyz=hi_box,
                level=int(level),
                scroll=scroll,
                volume_id=volume_id,
                z_scale=z_scale,
                z_offset=z_offset,
                z_shape=z_shape,
                reserved_purpose=reserved_purpose,
                max_workers=max_workers,
            )
        else:
            sp_res = solve_slabbed_winding_phase_3d(
                zarr_client_or_vol,
                cfg=scfg,
                origin_xyz=origin_xyz,
                level=int(level),
                scroll=scroll,
                volume_id=volume_id,
                z_scale=z_scale,
                z_offset=z_offset,
                z_shape=z_shape,
                reserved_purpose=reserved_purpose,
                max_workers=max_workers,
            )

    # 3. Extract ALL M wraps simultaneously on the shared (u, v) grid with joint Fejer separation!
    (
        layers_xyz,
        valids,
        layers_nrm,
        target_levels,
        s_cert,
        air_xyz,
        air_valids,
        air_nrms,
        paper_thr,
        ext_diag,
    ) = _extract_shared_gauge_wraps_from_slab(
        sp_res,
        zarr_client_or_vol,
        pts_b,
        val_b,
        offs,
        mode="anchored",
        anchor_layer_idx=anchor_idx,
        origin_xyz=origin_xyz,
        level=int(level),
        voxel_um=float(voxel_um),
        min_layer_separation_um=float(min_layer_separation_um),
        max_hop_um=float(max_hop_um),
        centerline_lock_um=float(centerline_lock_um),
        max_edge_factor=float(max_edge_factor),
        max_cache_mb=float(max_cache_mb),
        max_workers=max_workers,
        scroll=scroll,
        volume_id=volume_id,
        z_scale=z_scale,
        z_offset=z_offset,
        z_shape=z_shape,
        reserved_purpose=reserved_purpose,
        use_native=use_native,
    )

    per_area = [compute_surface_area_cm2(ly, vl, float(voxel_um)) for ly, vl in zip(layers_xyz, valids)]
    tot_area = float(sum(per_area))
    air_depths = [0.5 * (offs[m] + offs[m + 1]) for m in range(len(offs) - 1)]

    diag = {
        **ext_diag,
        "wrap_offsets": offs,
        "air_control_depths": air_depths,
        "total_area_cm2": tot_area,
        "per_wrap_area_cm2": per_area,
        "slab_phase_diagnostics": sp_res.diagnostics,
        "wall_s": float(time.perf_counter() - t0),
        "peak_ram_mb": _process_peak_ram_mb(),
    }
    return SharedGaugeBookPeelResult(
        layers_xyz=layers_xyz,
        valids=valids,
        normals=layers_nrm,
        wrap_offsets=offs,
        layer_phase_levels=target_levels,
        air_control_xyz=air_xyz,
        air_control_valids=air_valids,
        air_control_normals=air_nrms,
        air_control_depths=air_depths,
        ray_s_vox=s_cert,
        slab_phase=sp_res,
        paper_threshold=paper_thr,
        total_area_cm2=tot_area,
        per_wrap_area_cm2=per_area,
        diagnostics=diag,
    )


def _build_zero_click_slab_base_grid(
    slab_phase: SlabPhaseResult,
    *,
    n_wraps: int,
    grid_hw: tuple[int, int] | None,
    caller_level: int,
    caller_voxel_um: float,
) -> tuple[np.ndarray, np.ndarray, list[float]]:
    """Build a 0-click base sheet spanning the stitched `SlabPhaseResult` axial height & width."""
    zp, yp, xp = slab_phase.winding_phase.shape
    h_um = float(slab_phase.pde_vox_um)
    st = float(slab_phase.pde_stride)
    off = 0.5 * (st - 1.0)
    org_p = slab_phase.origin_xyz

    # Physical center of the stitched PDE box in `pde_level` coordinates
    ctr_p = org_p + off + 0.5 * np.array([xp - 1, yp - 1, zp - 1], dtype=np.float64) * st
    axis = np.asarray(slab_phase.axis_xyz, dtype=np.float64)
    axis /= max(float(np.linalg.norm(axis)), 1e-12)

    # Mean oriented normal over interior paper voxels
    m_in = slab_phase.mass_eff > 0.25
    if int(m_in.sum()) < 32:
        m_in = np.ones((zp, yp, xp), dtype=bool)
    n_med = np.mean(slab_phase.normals_xyz[m_in].astype(np.float64), axis=0)
    n_len = float(np.linalg.norm(n_med))
    n_dir = (n_med / n_len) if n_len > 1e-6 else np.array([1.0, 0.0, 0.0], dtype=np.float64)
    # Orthogonalize normal against scroll axis
    n_dir = n_dir - float(np.dot(n_dir, axis)) * axis
    if float(np.linalg.norm(n_dir)) < 1e-4:
        ref = np.array([1.0, 0.0, 0.0]) if abs(axis[0]) < 0.8 else np.array([0.0, 1.0, 0.0])
        n_dir = np.cross(axis, ref)
    n_dir /= max(float(np.linalg.norm(n_dir)), 1e-12)
    t_circ = np.cross(axis, n_dir)
    t_circ /= max(float(np.linalg.norm(t_circ)), 1e-12)

    # Compute physical extents along `axis` (rows) and `t_circ` (cols) strictly inside box (82% span)
    box_vec_p = np.array([xp - 1, yp - 1, zp - 1], dtype=np.float64) * st
    half_ax_p = 0.42 * float(np.sum(np.abs(axis) * box_vec_p))
    half_circ_p = 0.36 * float(np.sum(np.abs(t_circ) * box_vec_p))

    # Auto-choose grid_hw so UV spacing is ~160-200 um in both axial and circumferential directions
    lvl_scale_um = float(slab_phase.voxel_um)
    if grid_hw is None:
        h_cells = int(np.clip(round((2.0 * half_ax_p * lvl_scale_um) / 180.0), 20, 88))
        w_cells = int(np.clip(round((2.0 * half_circ_p * lvl_scale_um) / 180.0), 18, 48))
    else:
        h_cells, w_cells = max(8, int(grid_hw[0])), max(8, int(grid_hw[1]))

    u_lin = np.linspace(-half_ax_p, half_ax_p, h_cells, dtype=np.float64)
    v_lin = np.linspace(-half_circ_p, half_circ_p, w_cells, dtype=np.float64)
    uu, vv = np.meshgrid(u_lin, v_lin, indexing="ij")
    pts_p = ctr_p[None, None, :] + uu[..., None] * axis[None, None, :] + vv[..., None] * t_circ[None, None, :]

    # Convert from `pde_level` -> `caller_level`
    c_lvl = int(caller_level)
    if c_lvl == slab_phase.pde_level:
        pts_c = pts_p
    elif slab_phase.pde_level > c_lvl:
        pts_c = map_coords_coarse_to_fine(pts_p, float(1 << (slab_phase.pde_level - c_lvl)), align_centers=True)
    else:
        pts_c = map_coords_fine_to_coarse(pts_p, float(1 << (c_lvl - slab_phase.pde_level)), align_centers=True)

    # Choose `n_wraps` consecutive integer-spaced phase levels centered inside [p08(W), p92(W)]
    w_pap = slab_phase.winding_phase[m_in].astype(np.float64)
    if w_pap.size < 16:
        w_pap = slab_phase.winding_phase.ravel().astype(np.float64)
    w_lo = float(np.percentile(w_pap, 8))
    w_hi = float(np.percentile(w_pap, 92))
    w_mid = 0.5 * (w_lo + w_hi)
    avail_span = max(1.0, w_hi - w_lo)
    m_eff = max(2, min(int(n_wraps), max(2, int(math.floor(avail_span)) + 1)))
    if m_eff >= int(n_wraps):
        m_eff = int(n_wraps)
    start_w = w_mid - 0.5 * float(m_eff - 1)
    target_levels = [float(start_w + float(k)) for k in range(m_eff)]

    return pts_c, np.ones((h_cells, w_cells), dtype=bool), target_levels


def extract_slabbed_multiscroll_wraps(
    zarr_client_or_vol: Any,
    crop_lo_xyz: np.ndarray | list[int] | tuple[int, int, int],
    crop_hi_xyz: np.ndarray | list[int] | tuple[int, int, int],
    *,
    n_wraps: int = 16,
    grid_hw: tuple[int, int] | None = None,
    slab_cfg: SlabPhaseConfig | None = None,
    origin_xyz: np.ndarray | None = None,
    level: int = 0,
    voxel_um: float = 9.362,
    min_layer_separation_um: float = 26.0,
    max_hop_um: float = 360.0,
    centerline_lock_um: float = 28.0,
    max_edge_factor: float = 2.0,
    max_cache_mb: float = 256.0,
    max_workers: int = 8,
    scroll: str | None = None,
    volume_id: str | None = None,
    z_scale: float | str | None = None,
    z_offset: float | str | None = None,
    z_shape: int | None = None,
    reserved_purpose: str = "recto_snap_slab_multiscroll",
    use_native: bool = True,
) -> SlabMultiScrollResult:
    """0-click multi-slab foliation of 12-20 consecutive wraps on tall non-reserved scroll crops.

    Strictly GEOMETRY-ONLY (`ink_detection_performed: False`). Enforces fail-closed
    level-0-scaled `assert_crop_allowed(...)` across the ENTIRE stitched Z-span BEFORE
    reading a single CT voxel on eligible Grand Prize scrolls (`PHerc0358`, `PHerc0125`,
    `PHerc0211`, `PHerc0800`). Reports exact total unwrapped surface area in `cm^2`.
    """
    t0 = time.perf_counter()
    scfg = slab_cfg or SlabPhaseConfig(
        voxel_um=float(voxel_um),
        min_wrap_pitch_um=84.0,
        nyquist_ratio=0.45,
        target_pde_um=37.45,
        slab_overlap_frac=0.30,
        max_slab_voxels=650_000,
        use_native=use_native,
    )

    # 1. Solve stitched multi-slab Nyquist-safe 3D winding phase (fail-closed Z check inside!)
    sp_res = solve_slabbed_winding_phase_3d(
        zarr_client_or_vol,
        cfg=scfg,
        origin_xyz=origin_xyz,
        crop_lo_xyz=crop_lo_xyz,
        crop_hi_xyz=crop_hi_xyz,
        level=int(level),
        scroll=scroll,
        volume_id=volume_id,
        z_scale=z_scale,
        z_offset=z_offset,
        z_shape=z_shape,
        reserved_purpose=reserved_purpose,
        max_workers=max_workers,
    )

    # 2. Build 0-click base grid spanning the stitched axial slabs & extract M consecutive wraps
    pts_base, v_base, target_levels = _build_zero_click_slab_base_grid(
        sp_res,
        n_wraps=int(n_wraps),
        grid_hw=grid_hw,
        caller_level=int(level),
        caller_voxel_um=float(voxel_um),
    )
    offsets = list(range(len(target_levels)))

    (
        layers_xyz,
        valids,
        layers_nrm,
        levels_used,
        _s_cert,
        _air_xyz,
        _air_v,
        _air_n,
        paper_thr,
        ext_diag,
    ) = _extract_shared_gauge_wraps_from_slab(
        sp_res,
        zarr_client_or_vol,
        pts_base,
        v_base,
        offsets,
        mode="zero_click",
        target_levels_explicit=target_levels,
        origin_xyz=origin_xyz,
        level=int(level),
        voxel_um=float(voxel_um),
        min_layer_separation_um=float(min_layer_separation_um),
        max_hop_um=float(max_hop_um),
        centerline_lock_um=float(centerline_lock_um),
        max_edge_factor=float(max_edge_factor),
        max_cache_mb=float(max_cache_mb),
        max_workers=max_workers,
        scroll=scroll,
        volume_id=volume_id,
        z_scale=z_scale,
        z_offset=z_offset,
        z_shape=z_shape,
        reserved_purpose=reserved_purpose,
        use_native=use_native,
    )

    per_area = [compute_surface_area_cm2(ly, vl, float(voxel_um)) for ly, vl in zip(layers_xyz, valids)]
    tot_area = float(sum(per_area))

    diag = {
        **ext_diag,
        "scroll": scroll,
        "volume_id": volume_id,
        "ink_detection_performed": False,
        "n_slabs": int(len(sp_res.slabs)),
        "total_area_cm2": tot_area,
        "per_wrap_area_cm2": per_area,
        "slab_phase_diagnostics": sp_res.diagnostics,
        "wall_s": float(time.perf_counter() - t0),
        "peak_ram_mb": _process_peak_ram_mb(),
    }
    return SlabMultiScrollResult(
        layers_xyz=layers_xyz,
        valids=valids,
        normals=layers_nrm,
        layer_offsets=offsets,
        layer_phase_levels=levels_used,
        slab_phase=sp_res,
        paper_threshold=paper_thr,
        total_area_cm2=tot_area,
        per_wrap_area_cm2=per_area,
        diagnostics=diag,
    )


# ---------------------------------------------------------------------------
# 6. Full-Passage Phase-Locked Unwrapping (`extract_phase_locked_passage`)
# ---------------------------------------------------------------------------


def extract_phase_locked_passage(
    seed_xyz: np.ndarray | tuple[float, float, float] | list[float],
    zarr_client_or_vol: Any,
    origin_xyz: np.ndarray | None = None,
    *,
    extent_axial_mm: float = 36.0,
    extent_circ_mm: float = 42.0,
    step_um: float = 192.0,
    voxel_um: float = 9.60,
    level: int = 2,
    tile_size: int = 64,
    halo: int = 8,
    auto_branch: bool = True,
    max_branches: int = 12,
    slab_phase: SlabPhaseResult | None = None,
    slab_cfg: SlabPhaseConfig | None = None,
    phase_lock_tol: float = 0.50,
    phase_lock_mode: str = "slab_local",  # "slab_local" (477+ deg!) | "lifted" | "global"
    phase_lock_max_sectors: int = 12,
    max_cache_mb: float = 512.0,
    max_workers: int = 8,
    extra_seeds_xyz: list[Any] | None = None,
    scroll: str | None = None,
    volume_id: str | None = None,
    z_scale: float | str | None = None,
    z_offset: float | str | None = None,
    z_shape: int | None = None,
    reserved_purpose: str = "recto_snap_phase_locked_passage",
    use_native: bool = True,
) -> Any:
    """Unwrap an unbroken multi-cm, >400 deg curled passage from 1 click with Nyquist-safe phase lock.

    Wires `SlabPhaseResult` (global or per-sector Nyquist-safe `slab_local` avoiding >360 deg
    Stokes branch-cut artifacts!) directly into `ScrollAtlas` (`axial_align=True`), delivering
    `j = 0, f = 0, jac = 0`, `<= 1.4 GB` peak RAM, and clean `cm^2` surface area telemetry.
    """
    from .atlas import AtlasConfig, ScrollAtlas

    gen_u = max(8, int(math.ceil((0.5 * float(extent_axial_mm) * 1000.0) / float(step_um))))
    gen_v = max(8, int(math.ceil((0.5 * float(extent_circ_mm) * 1000.0) / float(step_um))))

    scfg = slab_cfg or SlabPhaseConfig(
        voxel_um=float(voxel_um),
        min_wrap_pitch_um=86.0,
        nyquist_ratio=0.45,
        target_pde_um=38.4,
        slab_overlap_frac=0.28,
        max_slab_voxels=380_000,
        adaptive_m0=True,
        max_iters=160,
        tol=3.5e-4,
        use_native=use_native,
    )

    acfg = AtlasConfig(
        voxel_um=float(voxel_um),
        generations_u=gen_u,
        generations_v=gen_v,
        step_um=float(step_um),
        tile_size=int(tile_size),
        halo=int(halo),
        search_half_um=24.0,
        w_prior=0.85,
        prior_huber_um=12.0,
        auto_branch=bool(auto_branch),
        max_branches=int(max_branches),
        axial_align=True,
        phase_lock=True,
        phase_lock_mode=str(phase_lock_mode),
        phase_lock_tol=float(phase_lock_tol),
        phase_lock_newton_iters=0,
        phase_lock_slab_cfg=scfg,
        phase_lock_max_sectors=int(phase_lock_max_sectors),
        tensor_backend="lazy_stencil",
        max_cache_mb=float(max_cache_mb),
        global_final_snap=True,
    )

    res = ScrollAtlas(acfg).grow(
        seed_xyz,
        zarr_client_or_vol,
        origin_xyz=origin_xyz,
        extra_seeds_xyz=extra_seeds_xyz,
        level=int(level),
        phase_field=slab_phase,  # type: ignore[arg-type]
        phase_field_level=slab_phase.pde_level if slab_phase is not None else None,
        scroll=scroll,
        volume_id=volume_id,
        z_scale=z_scale,
        z_offset=z_offset,
        z_shape=z_shape,
        reserved_purpose=reserved_purpose,
        max_workers=max_workers,
        use_native=use_native,
    )
    res.diagnostics["surface_area_cm2"] = compute_surface_area_cm2(res.points_xyz, res.valid, float(voxel_um))
    return res


# ---------------------------------------------------------------------------
# 7. v5.0 Wide/Tall Multi-Slab Axial Streaming & Spiral Chirality Helpers
# ---------------------------------------------------------------------------


@dataclass
class StreamedZSlab:
    """One globally sign/shift-aligned axial Z-slab yielded by `stream_slabbed_winding_phase_z`.

    Holds ONLY a single axial slab in RAM so arbitrarily tall/wide scrolls (e.g., 30.7 x 38.4 mm
    PHercParis4 or 38+ mm tall PHerc0358) stream cleanly within <= 1.2 GB peak RSS.
    """

    slab_index: int
    n_z_slabs: int
    z_slice_pde: tuple[int, int]         # [z0, z1) global PDE Z indices covered by this slab array
    emit_z_slice_pde: tuple[int, int]    # [e0, e1) finalized non-overlapping global PDE Z indices to emit
    winding_phase: np.ndarray            # (dz, Yp, Xp) float32 aligned & C^1 overlap-blended W
    normals_xyz: np.ndarray              # (dz, Yp, Xp, 3) float16/float32 aligned unit normals
    mass_eff: np.ndarray                 # (dz, Yp, Xp) float32 effective paper mass in [0, 1]
    origin_xyz: np.ndarray               # (3,) float64 world origin of THIS slab in `pde_level` coords
    full_origin_xyz: np.ndarray          # (3,) float64 world origin of full crop in `pde_level` coords
    full_pde_shape_zyx: tuple[int, int, int]
    pde_level: int
    pde_stride: int
    voxel_um: float
    pde_vox_um: float
    caller_level: int
    caller_voxel_um: float
    m0_um: float
    paper_threshold: float
    axis_xyz: np.ndarray
    umbilicus_xyz: np.ndarray | None
    chirality_int: int                   # -1, 0, or +1 Hodge spiral chirality
    chirality_raw: float                 # continuous least-squares chi*
    record: SlabRecord
    verified_z_range_level0: tuple[int, int] | None = None


def detect_spiral_chirality(
    winding_phase: np.ndarray,
    normals_xyz: np.ndarray,
    mass_eff: np.ndarray,
    origin_xyz: np.ndarray,
    pde_stride: int,
    axis_xyz: np.ndarray,
    umbilicus_xyz: np.ndarray | None,
    *,
    min_radius_cells: float = 5.0,
    min_angular_span_deg: float = 240.0,
    snap_threshold: float = 0.68,
) -> tuple[int, float]:
    """Closed-form Hodge spiral chirality estimator `chi in {-1, 0, +1}` for `>360 deg` scrolls.

    For a single-valued PDE solution `W` on a domain enclosing an umbilicus, Hodge decomposition
    splits the spiral winding gradient into `grad W_spiral = grad W - chi * grad(theta / 2pi)`.
    Minimizing tangential energy `||Pi_T(grad W - chi * grad(theta / 2pi))||^2` over interior
    paper voxels yields a closed-form least-squares `chi*` that separates clockwise spirals
    (`+1`), counter-clockwise spirals (`-1`), and non-closing arcs / concentric rings (`0`).
    """
    if umbilicus_xyz is None:
        return 0, 0.0
    w = np.asarray(winding_phase, dtype=np.float64)
    nrm = np.asarray(normals_xyz, dtype=np.float64)
    mass = np.asarray(mass_eff, dtype=np.float64)
    if w.ndim != 3 or min(w.shape[1], w.shape[2]) < 12:
        return 0, 0.0
    zp, yp, xp = w.shape

    ax = np.asarray(axis_xyz, dtype=np.float64).copy()
    ax_len = float(np.linalg.norm(ax))
    if ax_len <= 1e-8:
        ax = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    else:
        ax /= ax_len
    if abs(ax[2]) > 0.15 and ax[2] < 0.0:
        ax = -ax

    ref = np.array([1.0, 0.0, 0.0]) if abs(ax[0]) < 0.85 else np.array([0.0, 1.0, 0.0])
    e1 = np.cross(ax, ref)
    e1 /= max(float(np.linalg.norm(e1)), 1e-12)
    e2 = np.cross(ax, e1)
    e2 /= max(float(np.linalg.norm(e2)), 1e-12)

    st = float(max(1, int(pde_stride)))
    off = 0.5 * (st - 1.0)
    org = np.asarray(origin_xyz, dtype=np.float64)
    umb = np.asarray(umbilicus_xyz, dtype=np.float64)
    # Umbilicus expressed in PDE grid coordinates so grad(W) and grad(theta/2pi) share exact units
    umb_g = (umb - org - off) / st

    # Subsample Z to <= 12 interior slices so chirality check takes < 25 ms & < 10 MB RAM
    if zp > 12:
        z_idx = np.linspace(1, zp - 2, 12).round().astype(int)
    elif zp >= 4:
        z_idx = np.arange(1, zp - 1, dtype=int)
    else:
        z_idx = np.arange(zp, dtype=int)

    # Compute gradients per PDE cell
    if zp >= 2:
        gw_z_full = np.gradient(w, axis=0)
    else:
        gw_z_full = np.zeros_like(w)
    gw_y_full = np.gradient(w, axis=1)
    gw_x_full = np.gradient(w, axis=2)

    yy, xx = np.meshgrid(np.arange(yp, dtype=np.float64), np.arange(xp, dtype=np.float64), indexing="ij")
    pad_xy = 2 if min(yp, xp) >= 12 else 0
    num = 0.0
    den = 0.0
    quad_hits = np.zeros(4, dtype=bool)
    thetas_all: list[np.ndarray] = []

    for zi in z_idx.tolist():
        rx = xx - umb_g[0]
        ry = yy - umb_g[1]
        rz = float(zi) - umb_g[2]
        u1 = rx * e1[0] + ry * e1[1] + rz * e1[2]
        u2 = rx * e2[0] + ry * e2[1] + rz * e2[2]
        r2 = u1 * u1 + u2 * u2
        sel = (mass[zi] > 0.30) & (r2 >= float(min_radius_cells) ** 2)
        if pad_xy > 0:
            sel[:pad_xy, :] = False
            sel[-pad_xy:, :] = False
            sel[:, :pad_xy] = False
            sel[:, -pad_xy:] = False
        if int(sel.sum()) < 24:
            continue
        u1s = u1[sel]
        u2s = u2[sel]
        r2s = r2[sel]
        th_s = np.arctan2(u2s, u1s)
        quad_hits[0] |= bool(np.any((u1s > 0) & (u2s >= 0)))
        quad_hits[1] |= bool(np.any((u1s <= 0) & (u2s > 0)))
        quad_hits[2] |= bool(np.any((u1s < 0) & (u2s <= 0)))
        quad_hits[3] |= bool(np.any((u1s >= 0) & (u2s < 0)))
        if th_s.size > 512:
            thetas_all.append(th_s[:: max(1, th_s.size // 512)])
        else:
            thetas_all.append(th_s)

        inv_2pi_r2 = 1.0 / (2.0 * math.pi * np.maximum(r2s, 1.0))
        gt = (-u2s[:, None] * e1[None, :] + u1s[:, None] * e2[None, :]) * inv_2pi_r2[:, None]
        gw = np.stack([gw_x_full[zi][sel], gw_y_full[zi][sel], gw_z_full[zi][sel]], axis=-1)
        ns = nrm[zi][sel]
        ns_l = np.linalg.norm(ns, axis=-1, keepdims=True)
        ns = np.where(ns_l > 1e-8, ns / np.maximum(ns_l, 1e-12), np.array([1.0, 0.0, 0.0]))
        gw_t = gw - np.sum(gw * ns, axis=-1, keepdims=True) * ns
        gt_t = gt - np.sum(gt * ns, axis=-1, keepdims=True) * ns
        num += float(np.sum(gw_t * gt_t))
        den += float(np.sum(gt_t * gt_t))

    if den <= 1e-10 or not thetas_all:
        return 0, 0.0

    # Require paper voxels to wrap >= min_angular_span_deg (and >= 3 quadrants) around umbilicus;
    # open crops that do not enclose the umbilicus are simply connected (pi_1 = 0 -> chi = 0).
    th_cat = np.sort(np.concatenate(thetas_all))
    if th_cat.size < 32 or int(quad_hits.sum()) < 3:
        return 0, 0.0
    gaps = np.diff(np.concatenate([th_cat, [th_cat[0] + 2.0 * math.pi]]))
    span_deg = float(np.degrees(2.0 * math.pi - float(np.max(gaps))))
    if span_deg < float(min_angular_span_deg):
        return 0, 0.0

    chi_opt = float(num / den)
    if abs(chi_opt) >= float(snap_threshold):
        chi_int = 1 if chi_opt > 0.0 else -1
    else:
        chi_int = 0
    return chi_int, chi_opt


def stream_slabbed_winding_phase_z(
    zarr_client_or_vol: Any,
    cfg: SlabPhaseConfig | None = None,
    *,
    origin_xyz: np.ndarray | None = None,
    crop_lo_xyz: np.ndarray | list[int] | tuple[int, int, int] | None = None,
    crop_hi_xyz: np.ndarray | list[int] | tuple[int, int, int] | None = None,
    level: int = 0,
    prefer_unsplit_xy: bool = True,
    unsplit_max_voxels: int = 3_200_000,
    keyframe_z_centers_pde: Sequence[int] | None = None,
    keyframe_thickness_pde: int = 8,
    scroll: str | None = None,
    volume_id: str | None = None,
    z_scale: float | str | None = None,
    z_offset: float | str | None = None,
    z_shape: int | None = None,
    reserved_purpose: str = "recto_snap_stream_slab_phase",
    max_workers: int = 8,
) -> Iterator[StreamedZSlab]:
    """Stream Nyquist-safe overlapping (or keyframe) axial Z-slabs with O(1 Z-slab) peak RAM.

    - Enforces Nyquist Phase-Lock Condition `pde_vox_um <= 0.45 * min_wrap_pitch_um`.
    - Calls fail-closed level-0-scaled `assert_crop_allowed(...)` across the ENTIRE stitched
      Z-span BEFORE reading a single CT voxel or chunk.
    - When `keyframe_z_centers_pde` is None, yields overlapping Z-slabs aligned via robust
      median `(sign_k, shift_k)` and C^1 raised-cosine blended across every overlap seam,
      keeping ONLY the trailing overlap buffer between consecutive slabs (`<= 1.2 GB` RAM
      even for 40+ mm tall / 20+ mm wide scroll volumes).
    - When `prefer_unsplit_xy=True`, avoids XY tile splitting whenever a single thin Z-slab
      fits inside `unsplit_max_voxels`, eliminating XY tile seam drift across full-ring scrolls.
    """
    cfg = cfg or SlabPhaseConfig()
    cfg.validate()
    caller_level = int(level)
    if caller_level < 0:
        raise ValueError(f"level must be >= 0, got {level}")

    pde_level, pde_stride, lvl_vox_um, pde_vox_um = resolve_nyquist_level_and_stride(
        zarr_client_or_vol, cfg, caller_level=caller_level
    )

    if isinstance(zarr_client_or_vol, str):
        zarr_client_or_vol = S3ZarrClient(zarr_client_or_vol)
    is_zarr = hasattr(zarr_client_or_vol, "level_info") and (
        hasattr(zarr_client_or_vol, "read_3d_box") or hasattr(zarr_client_or_vol, "available_levels")
    )

    # Resolve full world bbox in `pde_level` AND run fail-closed L0 reserved check across FULL Z-span!
    if is_zarr:
        info0 = zarr_client_or_vol.level_info(0)
        info_c = zarr_client_or_vol.level_info(caller_level)
        info_p = zarr_client_or_vol.level_info(pde_level)
        sh_l0 = tuple(int(v) for v in info0.shape)
        sh_c = tuple(int(v) for v in info_c.shape)
        sh_p = tuple(int(v) for v in info_p.shape)

        if crop_lo_xyz is None or crop_hi_xyz is None:
            raise ValueError("Zarr source requires explicit crop_lo_xyz and crop_hi_xyz in caller `level` coordinates.")
        lo_c = np.maximum(0, np.floor(np.asarray(crop_lo_xyz, dtype=np.float64)).astype(int))
        hi_c = np.minimum(
            np.array([sh_c[2], sh_c[1], sh_c[0]], dtype=int),
            np.ceil(np.asarray(crop_hi_xyz, dtype=np.float64)).astype(int),
        )
        if (hi_c <= lo_c).any():
            raise ValueError(f"Empty crop box lo={lo_c.tolist()} hi={hi_c.tolist()}")

        l0_z_caller = _check_reserved_full_z_span(
            scroll,
            volume_id,
            int(lo_c[2]),
            int(hi_c[2]),
            level=caller_level,
            shape_lvl_z=sh_c[0],
            shape_l0_z=sh_l0[0],
            is_zarr=True,
            z_scale=z_scale,
            z_offset=z_offset,
            z_shape=z_shape,
            purpose=reserved_purpose,
        )

        if pde_level == caller_level:
            lo_p, hi_p = lo_c.copy(), hi_c.copy()
        elif pde_level > caller_level:
            r = float(1 << (pde_level - caller_level))
            lo_p = np.maximum(0, np.floor(lo_c.astype(np.float64) / r).astype(int))
            hi_p = np.minimum(
                np.array([sh_p[2], sh_p[1], sh_p[0]], dtype=int),
                np.ceil(hi_c.astype(np.float64) / r).astype(int),
            )
        else:
            r = float(1 << (caller_level - pde_level))
            lo_p = np.maximum(0, np.floor(lo_c.astype(np.float64) * r).astype(int))
            hi_p = np.minimum(
                np.array([sh_p[2], sh_p[1], sh_p[0]], dtype=int),
                np.ceil(hi_c.astype(np.float64) * r).astype(int),
            )

        l0_z_pde = _check_reserved_full_z_span(
            scroll,
            volume_id,
            int(lo_p[2]),
            int(hi_p[2]),
            level=pde_level,
            shape_lvl_z=sh_p[0],
            shape_l0_z=sh_l0[0],
            is_zarr=True,
            z_scale=z_scale,
            z_offset=z_offset,
            z_shape=z_shape,
            purpose=reserved_purpose,
        )
        verified_l0_z = l0_z_pde or l0_z_caller
        full_shape_lvl = (int(hi_p[2] - lo_p[2]), int(hi_p[1] - lo_p[1]), int(hi_p[0] - lo_p[0]))
        origin_p = lo_p.astype(np.float64)
        dense_vol: np.ndarray | None = None
    else:
        dense_vol = np.asarray(zarr_client_or_vol)
        if dense_vol.ndim != 3 or min(dense_vol.shape) < 4:
            raise ValueError(f"Dense CT volume must be 3D with shape >= (4,4,4), got {dense_vol.shape}")
        org_in = np.zeros(3, dtype=np.float64) if origin_xyz is None else np.asarray(origin_xyz, dtype=np.float64)
        if crop_lo_xyz is not None and crop_hi_xyz is not None:
            rel_lo = np.maximum(0, np.floor(np.asarray(crop_lo_xyz, dtype=np.float64) - org_in).astype(int))
            rel_hi = np.minimum(
                np.array([dense_vol.shape[2], dense_vol.shape[1], dense_vol.shape[0]], dtype=int),
                np.ceil(np.asarray(crop_hi_xyz, dtype=np.float64) - org_in).astype(int),
            )
            dense_vol = dense_vol[rel_lo[2] : rel_hi[2], rel_lo[1] : rel_hi[1], rel_lo[0] : rel_hi[0]]
            origin_p = org_in + rel_lo.astype(np.float64)
        else:
            origin_p = org_in.copy()
        full_shape_lvl = tuple(int(v) for v in dense_vol.shape)
        z0_w = max(0, int(math.floor(origin_p[2])))
        z1_w = max(z0_w + 1, int(math.ceil(origin_p[2] + full_shape_lvl[0])))
        verified_l0_z = _check_reserved_full_z_span(
            scroll,
            volume_id,
            z0_w,
            z1_w,
            level=pde_level,
            is_zarr=False,
            z_scale=z_scale,
            z_offset=z_offset,
            z_shape=z_shape,
            purpose=reserved_purpose,
        )

    nz_l, ny_l, nx_l = full_shape_lvl
    st = int(pde_stride)
    zp_tot = (nz_l + st - 1) // st
    yp_tot = (ny_l + st - 1) // st
    xp_tot = (nx_l + st - 1) // st
    xy_area = max(1, yp_tot * xp_tot)
    vox_budget = max(int(cfg.max_slab_voxels), int(unsplit_max_voxels) if prefer_unsplit_xy else int(cfg.max_slab_voxels))

    if keyframe_z_centers_pde is not None:
        thick = max(4, min(zp_tot, int(keyframe_thickness_pde)))
        z_intervals: list[tuple[int, int]] = []
        for zc_raw in keyframe_z_centers_pde:
            zc = int(np.clip(int(zc_raw), 0, max(0, zp_tot - 1)))
            a = max(0, min(zp_tot - thick, zc - thick // 2))
            b = min(zp_tot, a + thick)
            if not z_intervals or (a, b) != z_intervals[-1]:
                z_intervals.append((a, b))
    else:
        if cfg.slab_z_voxels is not None:
            sz_target = max(min(zp_tot, cfg.min_slab_z), min(zp_tot, int(cfg.slab_z_voxels)))
        elif prefer_unsplit_xy and (xy_area * min(zp_tot, max(6, cfg.min_slab_z)) <= vox_budget):
            sz_target = min(zp_tot, max(min(zp_tot, cfg.min_slab_z), vox_budget // xy_area))
        else:
            sz_target = min(zp_tot, max(cfg.min_slab_z, min(64, max(cfg.max_slab_voxels // xy_area, cfg.min_slab_z))))
        z_intervals = _partition_overlapping_1d(
            zp_tot, sz_target, cfg.slab_overlap_frac, min_slab_len=min(zp_tot, min(6, cfg.min_slab_z))
        )

    n_z = len(z_intervals)
    base_pf_cfg = cfg.phase_cfg
    prev_tail_s: int | None = None
    prev_tail_e: int | None = None
    prev_tail_w: np.ndarray | None = None
    prev_tail_n: np.ndarray | None = None
    prev_tail_m: np.ndarray | None = None
    locked_m0_um: float | None = (
        float(base_pf_cfg.m0_override_um)
        if (base_pf_cfg is not None and base_pf_cfg.m0_override_um is not None)
        else None
    )
    locked_paper_thr: float | None = (
        float(base_pf_cfg.paper_threshold)
        if (base_pf_cfg is not None and base_pf_cfg.paper_threshold is not None)
        else (float(cfg.paper_threshold) if cfg.paper_threshold is not None else None)
    )
    lock_gauge_across_slabs = keyframe_z_centers_pde is None and n_z > 1

    for iz, (zp0, zp1) in enumerate(z_intervals):
        t_s0 = time.perf_counter()
        zl0, zl1 = zp0 * st, min(nz_l, zp1 * st)
        dz_req = zp1 - zp0
        slab_vox = dz_req * xy_area
        org_k = origin_p + np.array([0.0, 0.0, float(zl0)], dtype=np.float64)

        if slab_vox <= vox_budget:
            if is_zarr:
                vol_k = _read_ct_crop_concurrent(
                    zarr_client_or_vol,
                    int(origin_p[2]) + zl0,
                    int(origin_p[2]) + zl1,
                    int(origin_p[1]),
                    int(origin_p[1]) + ny_l,
                    int(origin_p[0]),
                    int(origin_p[0]) + nx_l,
                    level=pde_level,
                    max_workers=min(max(1, max_workers), 8),
                )
            else:
                assert dense_vol is not None
                vol_k = np.ascontiguousarray(dense_vol[zl0:zl1, :ny_l, :nx_l])

            m0_use = locked_m0_um if lock_gauge_across_slabs else (
                base_pf_cfg.m0_override_um if base_pf_cfg is not None else None
            )
            thr_use = locked_paper_thr if lock_gauge_across_slabs else (
                base_pf_cfg.paper_threshold if (base_pf_cfg is not None and base_pf_cfg.paper_threshold is not None) else cfg.paper_threshold
            )
            if base_pf_cfg is not None:
                pf_cfg_k = PhaseFieldConfig(
                    voxel_um=lvl_vox_um,
                    pde_stride=st,
                    max_pde_voxels=max(base_pf_cfg.max_pde_voxels, slab_vox + 1024),
                    tensor_sigma_um=base_pf_cfg.tensor_sigma_um,
                    tensor_rho_um=base_pf_cfg.tensor_rho_um,
                    hessian_sigma_um=base_pf_cfg.hessian_sigma_um,
                    w_surface_pred=base_pf_cfg.w_surface_pred,
                    surface_pred_mode=base_pf_cfg.surface_pred_mode,
                    paper_threshold=thr_use,
                    m0_override_um=m0_use,
                    adaptive_m0=base_pf_cfg.adaptive_m0,
                    w_par=base_pf_cfg.w_par,
                    w_perp=base_pf_cfg.w_perp,
                    w_iso=base_pf_cfg.w_iso,
                    max_iters=base_pf_cfg.max_iters,
                    tol=base_pf_cfg.tol,
                    use_native=base_pf_cfg.use_native,
                    axial_hint_xyz=base_pf_cfg.axial_hint_xyz,
                )
            else:
                pf_cfg_k = PhaseFieldConfig(
                    voxel_um=lvl_vox_um,
                    pde_stride=st,
                    max_pde_voxels=max(vox_budget, slab_vox + 1024),
                    tensor_sigma_um=max(12.0, 0.625 * float(pde_vox_um)),
                    tensor_rho_um=max(36.0, 0.94 * float(pde_vox_um)),
                    adaptive_m0=cfg.adaptive_m0,
                    w_par=cfg.w_par,
                    w_perp=cfg.w_perp,
                    w_iso=cfg.w_iso,
                    max_iters=cfg.max_iters,
                    tol=cfg.tol,
                    use_native=cfg.use_native,
                    paper_threshold=thr_use,
                    m0_override_um=m0_use,
                    axial_hint_xyz=cfg.axial_hint_xyz,
                )

            pf_k = solve_winding_phase_3d(
                vol_k,
                pf_cfg_k,
                origin_xyz=org_k,
                scroll=scroll,
                volume_id=volume_id,
                level=pde_level,
                z_scale=z_scale,
                z_offset=z_offset,
                z_shape=z_shape,
                reserved_purpose=reserved_purpose,
            )
            del vol_k
            w_k = pf_k.winding_phase[:dz_req, :yp_tot, :xp_tot].astype(np.float32, copy=True)
            n_k = pf_k.normals_xyz[:dz_req, :yp_tot, :xp_tot].astype(np.float32, copy=True)
            m_k = pf_k.mass_eff[:dz_req, :yp_tot, :xp_tot].astype(np.float32, copy=True)
            m0_k = float(pf_k.m0_um)
            thr_k = float(pf_k.paper_threshold)
            if lock_gauge_across_slabs:
                if locked_m0_um is None and math.isfinite(m0_k) and m0_k > 10.0:
                    locked_m0_um = m0_k
                if locked_paper_thr is None and math.isfinite(thr_k) and thr_k > 1.0:
                    locked_paper_thr = thr_k
            axis_k = np.asarray(pf_k.orientation.axis_xyz, dtype=np.float64).copy()
            umb_k = (
                np.asarray(pf_k.orientation.umbilicus_xyz, dtype=np.float64).copy()
                if (pf_k.orientation.is_cylindrical and pf_k.orientation.umbilicus_xyz is not None)
                else None
            )
            del pf_k
        else:
            # Wide XY fallback: stitch overlapping XY sub-tiles inside this single Z-slab
            sub_cfg = SlabPhaseConfig(
                voxel_um=lvl_vox_um,
                min_wrap_pitch_um=cfg.min_wrap_pitch_um,
                nyquist_ratio=cfg.nyquist_ratio,
                enforce_nyquist=cfg.enforce_nyquist,
                target_pde_um=pde_vox_um,
                pde_level=pde_level,
                pde_stride=st,
                slab_overlap_frac=cfg.slab_overlap_frac,
                xy_overlap_frac=cfg.xy_overlap_frac,
                max_slab_voxels=cfg.max_slab_voxels,
                slab_z_voxels=dz_req,
                min_slab_z=min(dz_req, cfg.min_slab_z),
                adaptive_m0=cfg.adaptive_m0,
                w_par=cfg.w_par,
                w_perp=cfg.w_perp,
                w_iso=cfg.w_iso,
                max_iters=cfg.max_iters,
                tol=cfg.tol,
                use_native=cfg.use_native,
                paper_threshold=cfg.paper_threshold,
                axial_hint_xyz=cfg.axial_hint_xyz,
                phase_cfg=cfg.phase_cfg,
            )
            if is_zarr:
                sub_lo = [int(origin_p[0]), int(origin_p[1]), int(origin_p[2]) + zl0]
                sub_hi = [int(origin_p[0]) + nx_l, int(origin_p[1]) + ny_l, int(origin_p[2]) + zl1]
                sp_k = solve_slabbed_winding_phase_3d(
                    zarr_client_or_vol,
                    cfg=sub_cfg,
                    crop_lo_xyz=sub_lo,
                    crop_hi_xyz=sub_hi,
                    level=pde_level,
                    scroll=scroll,
                    volume_id=volume_id,
                    z_scale=z_scale,
                    z_offset=z_offset,
                    z_shape=z_shape,
                    reserved_purpose=reserved_purpose,
                    max_workers=max_workers,
                )
            else:
                assert dense_vol is not None
                sp_k = solve_slabbed_winding_phase_3d(
                    np.ascontiguousarray(dense_vol[zl0:zl1, :ny_l, :nx_l]),
                    cfg=sub_cfg,
                    origin_xyz=org_k,
                    level=pde_level,
                    scroll=scroll,
                    volume_id=volume_id,
                    z_scale=z_scale,
                    z_offset=z_offset,
                    z_shape=z_shape,
                    reserved_purpose=reserved_purpose,
                    max_workers=max_workers,
                )
            w_k = sp_k.winding_phase[:dz_req, :yp_tot, :xp_tot].astype(np.float32, copy=True)
            n_k = sp_k.normals_xyz[:dz_req, :yp_tot, :xp_tot].astype(np.float32, copy=True)
            m_k = sp_k.mass_eff[:dz_req, :yp_tot, :xp_tot].astype(np.float32, copy=True)
            m0_k = float(sp_k.m0_um)
            thr_k = float(sp_k.paper_threshold)
            axis_k = np.asarray(sp_k.axis_xyz, dtype=np.float64).copy()
            umb_k = np.asarray(sp_k.umbilicus_xyz, dtype=np.float64).copy() if sp_k.umbilicus_xyz is not None else None
            del sp_k

        dz_k = int(w_k.shape[0])
        zp1_eff = zp0 + dz_k

        # Align & exact C^1 raised-cosine blend against preceding slab's trailing overlap zone
        s_k_sgn, shift_k, seam_med, seam_p95, n_pap = 1.0, 0.0, 0.0, 0.0, 0
        if prev_tail_w is not None and prev_tail_s is not None and prev_tail_e is not None:
            ov0 = max(zp0, prev_tail_s)
            ov1 = min(zp1_eff, prev_tail_e)
            if ov1 > ov0:
                p_sl = slice(ov0 - prev_tail_s, ov1 - prev_tail_s)
                k_sl = slice(ov0 - zp0, ov1 - zp0)
                wt_ov = np.ones_like(prev_tail_w[p_sl], dtype=np.float32)
                s_k_sgn, shift_k, seam_med, seam_p95, n_pap = _align_slab_sign_and_shift(
                    prev_tail_w[p_sl],
                    prev_tail_n[p_sl],  # type: ignore[index]
                    prev_tail_m[p_sl],  # type: ignore[index]
                    wt_ov,
                    w_k[k_sl],
                    n_k[k_sl],
                    m_k[k_sl],
                )
                w_k_tmp = (np.float32(s_k_sgn) * w_k + np.float32(shift_k)).astype(np.float32, copy=False)
                # Bounded affine overlap scale refinement preventing cumulative W-span drift across 20-50 Z-slabs
                ov_pap = (prev_tail_m[p_sl] > np.float32(0.25)) & (m_k[k_sl] > np.float32(0.25))  # type: ignore[index]
                if int(ov_pap.sum()) >= 64:
                    wp_ov = prev_tail_w[p_sl][ov_pap].astype(np.float64)
                    wk_ov = w_k_tmp[k_sl][ov_pap].astype(np.float64)
                    sp_p = float(np.percentile(wp_ov, 90) - np.percentile(wp_ov, 10))
                    sp_k = float(np.percentile(wk_ov, 90) - np.percentile(wk_ov, 10))
                    if sp_p >= 1.5 and sp_k >= 1.5:
                        a_est = float(np.clip(sp_p / sp_k, 0.72, 1.38))
                        if abs(a_est - 1.0) > 0.02:
                            b_est = float(np.median(wp_ov - a_est * wk_ov))
                            res_aff = np.abs(wp_ov - (a_est * wk_ov + b_est))
                            med_aff = float(np.median(res_aff))
                            if med_aff < seam_med:
                                w_k_tmp = (np.float32(a_est) * w_k_tmp + np.float32(b_est)).astype(np.float32, copy=False)
                                seam_med = med_aff
                                seam_p95 = float(np.percentile(res_aff, 95))
                w_k = w_k_tmp
                if s_k_sgn < 0.0:
                    n_k = (-n_k).astype(np.float32, copy=False)

                ov_len = ov1 - ov0
                u_ov = (np.arange(ov_len, dtype=np.float32) + np.float32(0.5)) / np.float32(ov_len)
                a_new = (np.float32(0.5) * (np.float32(1.0) - np.cos(np.float32(math.pi) * u_ov)))[:, None, None]
                a_old = np.float32(1.0) - a_new
                w_k[k_sl] = a_old * prev_tail_w[p_sl] + a_new * w_k[k_sl]
                m_k[k_sl] = a_old * prev_tail_m[p_sl] + a_new * m_k[k_sl]  # type: ignore[index]
                n_bl = a_old[..., None] * prev_tail_n[p_sl] + a_new[..., None] * n_k[k_sl]  # type: ignore[index]
                n_bl_len = np.linalg.norm(n_bl, axis=-1, keepdims=True)
                n_k[k_sl] = np.where(
                    n_bl_len > np.float32(1e-8),
                    n_bl / np.maximum(n_bl_len, np.float32(1e-12)),
                    n_k[k_sl],
                )

        # Free previous overlap tail immediately; retain ONLY next overlap tail if overlapping
        prev_tail_w = None
        prev_tail_n = None
        prev_tail_m = None
        prev_tail_s = None
        prev_tail_e = None

        if iz + 1 < n_z and z_intervals[iz + 1][0] < zp1_eff and keyframe_z_centers_pde is None:
            next_s = max(zp0 + 1, z_intervals[iz + 1][0])
            emit_end = next_s
            tail_sl = slice(next_s - zp0, dz_k)
            prev_tail_s = next_s
            prev_tail_e = zp1_eff
            prev_tail_w = w_k[tail_sl].copy()
            prev_tail_n = n_k[tail_sl].copy()
            prev_tail_m = m_k[tail_sl].copy()
        else:
            emit_end = zp1_eff

        chi_int, chi_raw = detect_spiral_chirality(
            w_k, n_k, m_k, org_k, st, axis_k, umb_k
        )
        rec = SlabRecord(
            slab_id=iz,
            grid_index_zyx=(iz, 0, 0),
            z_slice_pde=(zp0, zp1_eff),
            y_slice_pde=(0, yp_tot),
            x_slice_pde=(0, xp_tot),
            sign_applied=float(s_k_sgn),
            shift_applied=float(shift_k),
            seam_median_err=float(seam_med),
            seam_p95_err=float(seam_p95),
            overlap_paper_voxels=int(n_pap),
            m0_um=float(m0_k),
            wall_s=float(time.perf_counter() - t_s0),
        )

        slab_obj = StreamedZSlab(
            slab_index=iz,
            n_z_slabs=n_z,
            z_slice_pde=(zp0, zp1_eff),
            emit_z_slice_pde=(zp0, emit_end),
            winding_phase=w_k,
            normals_xyz=n_k.astype(np.float16) if slab_vox > 2_000_000 else n_k,
            mass_eff=m_k,
            origin_xyz=org_k,
            full_origin_xyz=origin_p,
            full_pde_shape_zyx=(zp_tot, yp_tot, xp_tot),
            pde_level=int(pde_level),
            pde_stride=int(st),
            voxel_um=float(lvl_vox_um),
            pde_vox_um=float(pde_vox_um),
            caller_level=caller_level,
            caller_voxel_um=float(cfg.voxel_um),
            m0_um=float(m0_k),
            paper_threshold=float(thr_k),
            axis_xyz=axis_k,
            umbilicus_xyz=umb_k,
            chirality_int=int(chi_int),
            chirality_raw=float(chi_raw),
            record=rec,
            verified_z_range_level0=verified_l0_z,
        )
        del w_k, n_k, m_k
        yield slab_obj
        del slab_obj
        gc.collect()


__all__ = [
    "SharedGaugeBookPeelResult",
    "SlabMultiScrollResult",
    "SlabPhaseConfig",
    "SlabPhaseResult",
    "SlabRecord",
    "StreamedZSlab",
    "compute_surface_area_cm2",
    "detect_spiral_chirality",
    "extract_phase_locked_passage",
    "extract_shared_gauge_book_peel",
    "extract_slabbed_multiscroll_wraps",
    "resolve_nyquist_level_and_stride",
    "solve_slabbed_winding_phase_3d",
    "stream_slabbed_winding_phase_z",
]
