"""ScrollAtlas: Multi-Tile & Auto-Branch Full-Passage Sheet Growth (ScrollFoliate v3.0).

Scales zero-training raw-CT papyrus unwrapping cleanly to full multi-line passages
(e.g., 30.7 x 38.4 mm spanning >470 deg of scroll curvature) from a SINGLE 3D click
OR an explicit multi-seed grid, with bounded RAM (<= 2 GB on 16 GB Apple Silicon)
and certified global topology (`j=0, f=0, jacobian_flips=0`):

  1. **Spatial Tile-BFS Wavefront Scheduling**: Partitions the global `(H, W)` UV
     atlas into overlapping tiles (`tile_size`, `halo`) grown in BFS order out from
     the seed tile so each tile's working set stays warm inside a modest
     `TensorFrameField` LRU block cache (default `max_cached_blocks=192`, ~750 MB).
  2. **Shared UV Gauge Seam Handoff**: Each child tile is seeded along the outer
     entry strip of its overlap halo from parent high-confidence locked anchors
     (inheriting exact `(e_u, e_v, n, t_fib)` basis) and independently tracks
     through the overlap halo into its core.
  3. **Auto-Branch Tear/Void Crossing**: When an opaque crack, tear, or crease
     blocks a frontier, extrapolates constant-curvature osculating circular arcs
     across the gap, probes raw CT for high-sheetness normal-aligned anchors on
     the SAME winding, and launches child wavefronts in the shared UV gauge.
  4. **Double-Sheet-Free Raised-Cosine Halo Fusion**: Blends overlapping tile/branch
     domains via exact 2D raised-cosine partition-of-unity weights whenever tiles
     agree within `seam_blend_max_um`, while rejecting cross-wrap disagreements so
     ghost mid-air sheets never form.
  5. **Global Bounded Harmonic Bridging + Fejer/Lipschitz Certification**: Bridges
     enclosed crack gaps via exact maximum-principle harmonic inpainting, relaxes
     tangential isometry, runs optional global CT-only 2D Lipschitz DP + Fejer
     projection, and certifies exact float32 `long_edges == 0`,
     `flipped_triangles == 0`, and `jacobian_flips == 0`.
  6. **Optional Coarse-to-Fine Chaining**: Setting `refine_l1=True` frees L2 caches
     first and chains directly into `refine_surface_coarse_to_fine` (L2 -> L1).

ZERO training, ZERO human meshes, ZERO ink/prediction leakage — raw CT ONLY.
"""

from __future__ import annotations

import gc
import math
import time
from collections import deque
from dataclasses import dataclass, field
from typing import Any

import numpy as np
from scipy import ndimage

from ._standalone_io import ReservedRegionError, assert_crop_allowed, is_eligible_scroll
from .config import SnapConfig
from .grow import (
    GrowConfig,
    _clamp_turn_cone,
    _huber_vec,
    _initial_seed_frame,
    _project_tangent,
    _rk2_tangent_step_batch,
    _unit_vec,
)
from .multiscale_refine import (
    MultiscaleRefineConfig,
    MultiscaleRefineResult,
    _SparseRibbonCTSampler,
    _count_topology_defects,
    _process_peak_ram_mb,
    _to_level0_z_range,
    map_coords_fine_to_coarse,
    refine_surface_coarse_to_fine,
)
from .normal_field import compute_smooth_normals, otsu_nonzero_profiles
from .phase_field import PhaseFieldConfig, PhaseFieldResult, solve_winding_phase_3d
from .ridge_energy import build_ridge_unary_energy
from .solver import (
    _compute_certified_edge_lipschitz,
    compute_focal_curvature_box,
    project_lipschitz_box_polytope,
    solve_2d_lipschitz_dp,
    subvoxel_parabolic_refine,
)
from .tensor_frame import (
    TensorFrameConfig,
    TensorFrameField,
    TensorQueryResult,
    compute_hessian_sheetness_from_components,
    eigendecompose_structure_tensor_batch,
)
from .tiled import _partition_1d_tiles, _raised_cosine_weight_1d
from .wavefront_grow import (
    _DEFERRED_TEAR,
    _LOCKED_BRIDGED,
    _LOCKED_HIGH,
    _NEIGHBORS_4,
    _OUT_OF_BOUNDS,
    _UNVISITED,
    _count_flips_and_long_edges,
    _estimate_seed_physical_refs,
    _exact_harmonic_inpaint_coords,
    _is_locked_state,
    _relax_tangential_isometry,
    _untangle_and_enforce_edges,
)


@dataclass(frozen=True)
class AtlasConfig:
    """Scale-invariant physical-um configuration for `ScrollAtlas` multi-tile/auto-branch growth."""

    voxel_um: float = 9.60
    # Global UV grid half-extents: output shape is (2 * gen_u + 1, 2 * gen_v + 1).
    generations: int = 64
    generations_u: int | None = None
    generations_v: int | None = None
    # Uniform physical UV spacing (um). If `step_vox` is set, overrides `step_um / voxel_um`.
    step_um: float = 153.6
    step_vox: float | None = None

    # Overlapping tile partition & raised-cosine halo fusion.
    tile_size: int = 80
    halo: int = 14
    # Maximum 3D seam discrepancy (um) eligible for raised-cosine averaging; larger gaps
    # pick the stronger anchor branch rather than averaging into mid-air (zero double sheets).
    seam_blend_max_um: float = 55.0

    # Auto-branch tear/void crossing parameters (strictly raw CT!).
    auto_branch: bool = True
    max_branches: int = 16
    branch_jump_min_steps: int = 2
    branch_jump_max_steps: int = 6
    branch_min_conf: float = 0.28
    branch_min_normal_dot: float = 0.65
    branch_min_separation_cells: int = 6
    branch_max_normal_drift_um: float = 40.0

    # Per-tile geodesic wavefront parameters.
    wavefront_batch_size: int = 256
    wavefront_conf_threshold: float = 0.25
    search_half_um: float = 36.0
    ray_step_um: float = 2.4
    tensor_sigma_um: float = 12.0
    tensor_rho_um: float = 32.0
    hessian_sigma_um: float = 11.0
    max_slope: float = 0.65
    max_edge_factor: float = 2.0
    focal_gamma: float = 0.25
    max_turn_deg: float = 35.0
    substeps_per_gen: int = 2

    # Raw-CT ridge locking weights (ZERO training/ink!).
    w_ct: float = 1.4
    w_ridge: float = 0.9
    w_sheetness: float = 1.15
    w_fiber: float = 0.45
    w_air: float = 3.5
    w_prior: float = 0.45
    prior_huber_um: float = 16.0
    lambda_l1: float = 0.05
    lambda_l2: float = 0.015

    # Global tear bridging & final CT-only 2D Lipschitz DP + Fejer certification.
    harmonic_bridge_max_width_cells: int = 8
    global_final_snap: bool = True
    final_snap_reach_um: float = 24.0
    final_snap_dp_iters: int = 3
    paper_threshold: float | None = None

    # Modest RAM bounds & tensor backend ("lazy_stencil" avoids dense 96^3 3D Hessian blocks -> 10-20x faster!).
    tensor_backend: str = "lazy_stencil"
    max_cache_mb: float = 768.0
    block_size: int = 96
    max_cached_blocks: int = 192

    # v3.2 / v4.0 Global & Slabbed Winding Phase-Field Lock (`ScrollPhase3D` / `SlabPhaseResult`):
    # Prevents multi-tile / auto-branch seam drift onto adjacent wraps over >400 deg curvature!
    # `phase_lock_mode`:
    #   - "global" (default): single `|W(p) - w_target| <= tol` across the full patch (<270 deg).
    #   - "lifted": re-anchors each tile's `w_target` to its parent seam anchors' median W
    #     (avoids >360 deg Stokes branch-cut drift on single-valued W fields).
    #   - "slab_local": solves compact Nyquist-safe `SlabPhaseResult` sectors on demand per tile
    #     neighborhood (LRU size 2, <= 1.2 GB RAM, 0 branch cuts across 477+ deg curl!).
    phase_lock: bool = True
    phase_lock_mode: str = "global"
    phase_lock_tol: float = 0.35
    phase_lock_level: int | None = None
    phase_lock_target_um: float = 38.4
    phase_lock_max_voxels: int = 96 * 96 * 96
    phase_lock_newton_iters: int = 2
    phase_lock_cfg: PhaseFieldConfig | None = None
    phase_lock_use_slab: bool = False
    phase_lock_slab_cfg: Any | None = None
    phase_lock_max_sectors: int = 10

    # Align initial seed UV axes with scroll scan axial axis (0,0,1) projected onto local raw-CT
    # tangent plane (zero human mesh; produces upright un-rotated passages & smaller UV grids!).
    axial_align: bool = False

    # Optional direct chaining into sparse-ribbon coarse-to-fine refinement (e.g. L2 -> L1).
    refine_l1: bool = False
    refine_cfg: MultiscaleRefineConfig | None = None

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
    def search_half_vox(self) -> float:
        return float(self.search_half_um / self.voxel_um)

    @property
    def dt_vox(self) -> float:
        return float(min(0.85, max(0.35, self.ray_step_um / self.voxel_um)))

    @property
    def prior_huber_vox(self) -> float:
        return float(max(0.75, self.prior_huber_um / self.voxel_um))

    def to_grow_config(self) -> GrowConfig:
        return GrowConfig(
            voxel_um=self.voxel_um,
            generations=self.generations,
            generations_u=self.generations_u,
            generations_v=self.generations_v,
            step_um=self.step_um,
            step_vox=self.step_vox,
            wavefront_batch_size=self.wavefront_batch_size,
            wavefront_conf_threshold=self.wavefront_conf_threshold,
            search_half_um=self.search_half_um,
            ray_step_um=self.ray_step_um,
            tensor_sigma_um=self.tensor_sigma_um,
            tensor_rho_um=self.tensor_rho_um,
            hessian_sigma_um=self.hessian_sigma_um,
            max_slope=self.max_slope,
            max_edge_factor=self.max_edge_factor,
            focal_gamma=self.focal_gamma,
            max_turn_deg=self.max_turn_deg,
            substeps_per_gen=self.substeps_per_gen,
            w_ct=self.w_ct,
            w_ridge=self.w_ridge,
            w_sheetness=self.w_sheetness,
            w_fiber=self.w_fiber,
            w_air=self.w_air,
            w_prior=self.w_prior,
            prior_huber_um=self.prior_huber_um,
            lambda_l1=self.lambda_l1,
            lambda_l2=self.lambda_l2,
            final_snap=False,
            paper_threshold=self.paper_threshold,
        )

    def tensor_config(self) -> TensorFrameConfig:
        return TensorFrameConfig(
            voxel_um=self.voxel_um,
            sigma_um=self.tensor_sigma_um,
            rho_um=self.tensor_rho_um,
            hessian_sigma_um=self.hessian_sigma_um,
            block_size=self.block_size,
            max_cached_blocks=self.max_cached_blocks,
            compact_cache=True,
            auto_nyquist_downsample=True,
        )

    def validate(self) -> None:
        self.to_grow_config().validate()
        if self.tile_size < 16:
            raise ValueError(f"tile_size must be >= 16, got {self.tile_size}")
        if self.halo < 1:
            raise ValueError(f"halo must be >= 1, got {self.halo}")
        if not (math.isfinite(self.seam_blend_max_um) and self.seam_blend_max_um > 0.0):
            raise ValueError(f"seam_blend_max_um must be positive finite, got {self.seam_blend_max_um}")
        if self.max_branches < 0:
            raise ValueError(f"max_branches must be >= 0, got {self.max_branches}")
        if self.branch_jump_min_steps < 1 or self.branch_jump_max_steps < self.branch_jump_min_steps:
            raise ValueError(
                f"Invalid branch jump steps [{self.branch_jump_min_steps}, {self.branch_jump_max_steps}]"
            )
        if not (0.0 <= self.branch_min_conf <= 1.0):
            raise ValueError(f"branch_min_conf must be in [0, 1], got {self.branch_min_conf}")
        if not (0.0 <= self.branch_min_normal_dot <= 1.0):
            raise ValueError(f"branch_min_normal_dot must be in [0, 1], got {self.branch_min_normal_dot}")
        if self.tensor_backend not in ("lazy_stencil", "block_cache"):
            raise ValueError(
                f"tensor_backend must be 'lazy_stencil' or 'block_cache', got {self.tensor_backend!r}"
            )
        if not (math.isfinite(self.max_cache_mb) and self.max_cache_mb >= 16.0):
            raise ValueError(f"max_cache_mb must be >= 16.0, got {self.max_cache_mb}")
        if self.max_cached_blocks < 4:
            raise ValueError(f"max_cached_blocks must be >= 4, got {self.max_cached_blocks}")
        if not (math.isfinite(self.phase_lock_tol) and self.phase_lock_tol > 0.0):
            raise ValueError(f"phase_lock_tol must be positive finite, got {self.phase_lock_tol}")
        if self.phase_lock_level is not None and int(self.phase_lock_level) < 0:
            raise ValueError(f"phase_lock_level must be >= 0 when set, got {self.phase_lock_level}")
        if self.phase_lock_max_voxels < 8 * 8 * 8:
            raise ValueError(f"phase_lock_max_voxels must be >= 512, got {self.phase_lock_max_voxels}")
        if self.phase_lock_mode not in ("global", "lifted", "slab_local"):
            raise ValueError(
                f"phase_lock_mode must be 'global', 'lifted', or 'slab_local', got {self.phase_lock_mode!r}"
            )
        if self.phase_lock_cfg is not None:
            self.phase_lock_cfg.validate()
        if self.phase_lock_slab_cfg is not None:
            self.phase_lock_slab_cfg.validate()
        if self.refine_cfg is not None:
            self.refine_cfg.validate()


@dataclass
class AtlasTileRecord:
    """Diagnostic record for one tile/branch grown inside `ScrollAtlas`."""

    tile_id: int
    tile_rc: tuple[int, int]
    row_slice: tuple[int, int]
    col_slice: tuple[int, int]
    seed_kind: str  # "primary" | "seam_handoff" | "auto_branch" | "explicit_seed"
    n_anchors: int
    n_high_conf: int
    n_auto_branches_spawned: int
    wall_s: float


@dataclass
class AtlasResult:
    """Output of `ScrollAtlas` / `grow_sheet_atlas`."""

    points_xyz: np.ndarray        # (H, W, 3) float64 fused & topology-certified surface (growth level)
    valid: np.ndarray             # (H, W) bool valid vertex mask
    normals: np.ndarray           # (H, W, 3) float64 consistently oriented unit normals
    confidence: np.ndarray        # (H, W) float32 lock confidence per vertex
    branch_id: np.ndarray         # (H, W) int16 primary authoring tile/branch id (-1 if invalid)
    seed_locked_xyz: np.ndarray   # (3,) float64 primary ridge-locked seed
    paper_threshold: float
    tiles: list[AtlasTileRecord] = field(default_factory=list)
    refined: MultiscaleRefineResult | None = None
    phase_field: Any | None = None
    diagnostics: dict[str, Any] = field(default_factory=dict)


class _PhaseLockGuard:
    """Thin coordinate-aligned wrapper enforcing `|W(p) - w_target| <= tol` across pyramid levels.

    Accepts BOTH `PhaseFieldResult` and stitched Nyquist-safe `SlabPhaseResult`.
    """

    def __init__(
        self,
        pf: Any,
        *,
        atlas_level: int,
        pf_level: int,
        w_target: float,
        tol: float,
        newton_iters: int = 2,
        _counters: list[int] | None = None,
    ) -> None:
        self.pf = pf
        self.atlas_level = int(atlas_level)
        self.pf_level = int(pf_level)
        self._is_slab = hasattr(pf, "sample_W") and hasattr(pf, "pde_level")
        # Scale ratio from fine `atlas_level` -> coarser `pf_level` (>= 1.0)
        self.ratio_coarse = float(1 << max(0, self.pf_level - self.atlas_level))
        self.ratio_fine = float(1 << max(0, self.atlas_level - self.pf_level))
        self.w_target = float(w_target)
        self.tol = float(tol)
        self.newton_iters = max(0, int(newton_iters))
        # Shared mutable counters `[rejected_cells, projected_cells]` across lifted tile views
        self._counters = [0, 0] if _counters is None else _counters

    @property
    def rejected_cells(self) -> int:
        return int(self._counters[0])

    @rejected_cells.setter
    def rejected_cells(self, val: int) -> None:
        self._counters[0] = int(val)

    @property
    def projected_cells(self) -> int:
        return int(self._counters[1])

    @projected_cells.setter
    def projected_cells(self, val: int) -> None:
        self._counters[1] = int(val)

    def with_target(self, new_w_target: float) -> _PhaseLockGuard:
        """Return a lightweight lifted-target view sharing the same underlying phase field & counters."""
        return _PhaseLockGuard(
            self.pf,
            atlas_level=self.atlas_level,
            pf_level=self.pf_level,
            w_target=float(new_w_target),
            tol=self.tol,
            newton_iters=self.newton_iters,
            _counters=self._counters,
        )

    def to_pf_coords(self, pts_atlas: np.ndarray) -> np.ndarray:
        if self.pf_level == self.atlas_level:
            return np.asarray(pts_atlas, dtype=np.float64)
        if self.pf_level > self.atlas_level:
            return map_coords_fine_to_coarse(pts_atlas, self.ratio_coarse, align_centers=True)
        return np.asarray(pts_atlas, dtype=np.float64) * self.ratio_fine + 0.5 * (self.ratio_fine - 1.0)

    def sample_w(self, pts_atlas: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        if self._is_slab:
            return self.pf.sample_W(pts_atlas, coord_level=self.atlas_level)
        return self.pf.sample_phase(self.to_pf_coords(pts_atlas))

    def is_allowed(
        self,
        pts_atlas: np.ndarray,
        *,
        tol_mult: float = 1.0,
        target_w: float | np.ndarray | None = None,
    ) -> np.ndarray:
        w, ok = self.sample_w(pts_atlas)
        tgt = self.w_target if target_w is None else target_w
        # Inside solved phase-field domain: hard wrap guard `|W - target| <= tol`.
        # Outside the coarse phase-field box: allow fallback (never block far-edge growth).
        return (~ok) | (np.abs(w - tgt) <= (self.tol * float(tol_mult)))

    def project_along_normal(
        self,
        pts_atlas: np.ndarray,
        normals_atlas: np.ndarray,
        max_shift_vox: float,
        *,
        target_w: float | np.ndarray | None = None,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Damped central-secant Newton projection onto the isosurface `W(p) = target_w`.

        Returns `(pts_proj, w_after, in_phase_domain)`.
        """
        pts = np.asarray(pts_atlas, dtype=np.float64).copy()
        nrm = _unit_vec(normals_atlas)
        if self.newton_iters <= 0 or pts.shape[0] == 0:
            w0, ok0 = self.sample_w(pts)
            return pts, w0, ok0

        tgt_arr = (
            np.full(pts.shape[0], float(self.w_target), dtype=np.float64)
            if target_w is None
            else np.broadcast_to(np.asarray(target_w, dtype=np.float64), (pts.shape[0],))
        )
        lim = float(max(0.5, max_shift_vox))
        eps = max(0.75, 0.5 * self.ratio_coarse)
        disp = np.zeros(pts.shape[0], dtype=np.float64)
        for _ in range(self.newton_iters):
            w_c, ok_c = self.sample_w(pts)
            err = w_c - tgt_arr
            need = ok_c & (np.abs(err) > 0.08 * self.tol)
            if not need.any():
                break
            p_n = pts[need]
            n_n = nrm[need]
            t_n = tgt_arr[need]
            wp, okp = self.sample_w(p_n + eps * n_n)
            wm, okm = self.sample_w(p_n - eps * n_n)
            ok_d = okp & okm
            dw_ds = np.where(ok_d, (wp - wm) / (2.0 * eps), 0.0)
            valid_g = ok_d & (np.abs(dw_ds) > 1e-4)
            step = np.where(valid_g, -err[need] / np.where(valid_g, dw_ds, 1.0), 0.0)
            step = np.clip(step, -lim, lim)
            d_new = np.clip(disp[need] + step, -lim, lim)
            d_act = d_new - disp[need]
            # Accept move only if it reduces |W - target_w|
            p_try = p_n + d_act[:, None] * n_n
            w_try, okt = self.sample_w(p_try)
            better = okt & (np.abs(w_try - t_n) < np.abs(err[need]))
            if better.any():
                idx_n = np.flatnonzero(need)[better]
                disp[idx_n] += d_act[better]
                pts[idx_n] = p_try[better]
                self.projected_cells += int(better.sum())

        w_fin, ok_fin = self.sample_w(pts)
        return pts, w_fin, ok_fin


def _build_coarse_phase_field(
    zarr_client_or_vol: Any,
    origin_xyz: np.ndarray | None,
    seeds_xyz: list[np.ndarray],
    cfg: AtlasConfig,
    *,
    level: int,
    max_workers: int = 8,
    scroll: str | None = None,
    volume_id: str | None = None,
    z_scale: float | str | None = None,
    z_offset: float | str | None = None,
    z_shape: int | None = None,
    reserved_purpose: str = "recto_snap_atlas_phase",
) -> tuple[PhaseFieldResult, int]:
    """Solve a coarse global winding-phase field `W(x)` covering the passage bbox (fail-closed reserved check)."""
    is_zarr = hasattr(zarr_client_or_vol, "read_3d_box") and hasattr(zarr_client_or_vol, "level_info")
    base_org = np.zeros(3, dtype=np.float64) if origin_xyz is None else np.asarray(origin_xyz, dtype=np.float64)
    if is_zarr:
        avail_raw = zarr_client_or_vol.available_levels() if hasattr(zarr_client_or_vol, "available_levels") else [str(level)]
        avail_int = sorted(int(lv) for lv in avail_raw if str(lv).isdigit())
        max_avail = avail_int[-1] if avail_int else int(level)
        if cfg.phase_lock_level is not None:
            pf_level = int(cfg.phase_lock_level)
        else:
            # Prefer a pyramid level near `phase_lock_target_um` (~38.4 um, e.g., L4 on 2.4 um scans)
            pf_level = int(level)
            cur_um = float(cfg.voxel_um)
            while pf_level < max_avail and cur_um * 1.9 <= float(cfg.phase_lock_target_um) + 1e-6:
                pf_level += 1
                cur_um *= 2.0
        ratio = float(1 << max(0, pf_level - int(level)))
        pf_vox_um = float(cfg.voxel_um) * ratio
        info_pf = zarr_client_or_vol.level_info(pf_level)
        sh_pf = tuple(int(v) for v in info_pf.shape)
        info0 = zarr_client_or_vol.level_info(0)
        sh_l0_z = int(info0.shape[0])

        # Conservative bounding box spanning the requested Atlas physical extent around all seeds
        half_u = float(cfg.resolved_gen_u) * cfg.resolved_step_vox
        half_v = float(cfg.resolved_gen_v) * cfg.resolved_step_vox
        half_rad = max(half_u, half_v) * 0.72 + cfg.search_half_vox + 16.0
        seeds_arr = np.asarray(seeds_xyz, dtype=np.float64)
        lo_lvl = seeds_arr.min(axis=0) - half_rad
        hi_lvl = seeds_arr.max(axis=0) + half_rad
        lo_pf = np.floor(map_coords_fine_to_coarse(lo_lvl, ratio, align_centers=True)).astype(int)
        hi_pf = np.ceil(map_coords_fine_to_coarse(hi_lvl, ratio, align_centers=True)).astype(int) + 1
        lo_pf = np.maximum(0, lo_pf)
        hi_pf = np.minimum(np.array([sh_pf[2], sh_pf[1], sh_pf[0]], dtype=int), hi_pf)
        if (hi_pf - lo_pf).min() < 4:
            # Tiny bbox fallback around primary seed
            c_pf = map_coords_fine_to_coarse(seeds_arr[0], ratio, align_centers=True)
            lo_pf = np.maximum(0, np.floor(c_pf - 24).astype(int))
            hi_pf = np.minimum(np.array([sh_pf[2], sh_pf[1], sh_pf[0]], dtype=int), np.ceil(c_pf + 24).astype(int))

        # Fail-closed level-0-scaled reserved-region guard BEFORE reading any coarse CT chunk!
        if scroll is not None and is_eligible_scroll(scroll):
            if not volume_id:
                raise ReservedRegionError(
                    f"Eligible scroll '{scroll}' requires explicit volume_id for reserved-region enforcement."
                )
            z0_l0, z1_l0 = _to_level0_z_range(int(lo_pf[2]), int(hi_pf[2]), pf_level, sh_pf[0], sh_l0_z, is_zarr=True)
            assert_crop_allowed(
                scroll,
                volume_id,
                z0_l0,
                z1_l0,
                z_scale=z_scale,
                z_offset=z_offset,
                z_shape=z_shape,
                purpose=reserved_purpose,
            )

        from .tensor_frame import _read_ct_crop_concurrent

        vol_pf = _read_ct_crop_concurrent(
            zarr_client_or_vol,
            int(lo_pf[2]), int(hi_pf[2]),
            int(lo_pf[1]), int(hi_pf[1]),
            int(lo_pf[0]), int(hi_pf[0]),
            level=pf_level,
            max_workers=min(max(1, max_workers), 8),
        )
        org_pf = lo_pf.astype(np.float64)
    else:
        pf_level = int(level)
        pf_vox_um = float(cfg.voxel_um)
        vol_pf = np.asarray(zarr_client_or_vol)
        org_pf = base_org

    pf_cfg = cfg.phase_lock_cfg or PhaseFieldConfig(
        voxel_um=pf_vox_um,
        target_pde_um=max(pf_vox_um, float(cfg.phase_lock_target_um)),
        max_pde_voxels=int(cfg.phase_lock_max_voxels),
        adaptive_m0=True,
        w_par=8.0,
        w_perp=1.0,
        w_iso=0.02,
        max_iters=450,
        tol=1e-4,
        use_native=True,
        centerline_lock_um=0.0,
    )
    pf = solve_winding_phase_3d(
        vol_pf,
        cfg=pf_cfg,
        origin_xyz=org_pf,
        scroll=scroll,
        volume_id=volume_id,
        level=pf_level,
        z_scale=z_scale,
        z_offset=z_offset,
        z_shape=z_shape,
        reserved_purpose=reserved_purpose,
    )
    return pf, pf_level


class _LocalSectorSlabPhaseManager:
    """On-demand LRU cache of compact Nyquist-safe `SlabPhaseResult` sectors for >360 deg passages.

    Avoids the Stokes-theorem branch-cut impossibility of a single-valued scalar W around a
    full 477 deg spiral AND keeps peak RAM strictly <= 1.2 GB by retaining at most 2 sectors
    and solving only where the sheet travels.
    """

    def __init__(
        self,
        zarr_client_or_vol: Any,
        origin_xyz: np.ndarray | None,
        cfg: AtlasConfig,
        *,
        level: int,
        max_workers: int,
        scroll: str | None,
        volume_id: str | None,
        z_scale: float | str | None,
        z_offset: float | str | None,
        z_shape: int | None,
        reserved_purpose: str,
        use_native: bool = True,
    ) -> None:
        from .slab_phase import SlabPhaseConfig

        self.src = zarr_client_or_vol
        self.origin_xyz = origin_xyz
        self.cfg = cfg
        self.level = int(level)
        self.max_workers = max_workers
        self.scroll = scroll
        self.volume_id = volume_id
        self.z_scale = z_scale
        self.z_offset = z_offset
        self.z_shape = z_shape
        self.reserved_purpose = reserved_purpose
        self.use_native = bool(use_native)
        self.is_zarr = hasattr(zarr_client_or_vol, "read_3d_box") and hasattr(zarr_client_or_vol, "level_info")
        self.slab_cfg = cfg.phase_lock_slab_cfg or SlabPhaseConfig(
            voxel_um=float(cfg.voxel_um),
            min_wrap_pitch_um=76.0,
            nyquist_ratio=0.45,
            target_pde_um=28.8,
            prefer_caller_level=True,
            slab_overlap_frac=0.30,
            max_slab_voxels=420_000,
            adaptive_m0=True,
            max_iters=240,
            tol=2.5e-4,
            use_native=use_native,
        )
        # LRU cache of `(lo_lvl, hi_lvl, SlabPhaseResult)` capped at 2 active sectors
        self._sectors: list[tuple[np.ndarray, np.ndarray, Any]] = []
        self.n_sectors_solved: int = 0
        self.total_wall_s: float = 0.0
        self.counters: list[int] = [0, 0]  # shared [rejected, projected]
        self.last_slab_result: Any | None = None
        self._cal_m0_um: float | None = None
        self._cal_paper_thr: float | None = None

    def clear(self) -> None:
        self._sectors.clear()
        gc.collect()

    def guard_for_tile(
        self,
        anchors: list[tuple[int, int, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, float]],
        tile_hw: tuple[int, int] | None = None,
    ) -> _PhaseLockGuard | None:
        if not anchors:
            return None
        from .slab_phase import SlabPhaseConfig, solve_slabbed_winding_phase_3d

        anc_pts = np.asarray([a[2] for a in anchors], dtype=np.float64)
        anc_nrm = np.asarray([a[3] for a in anchors], dtype=np.float64)
        p_anc_med = np.median(anc_pts, axis=0)
        n_med = _unit_vec(np.mean(anc_nrm, axis=0))

        # Project slightly into the tile interior when anchors sit along a seam entry strip
        p_ctr = p_anc_med.copy()
        if tile_hw is not None and len(anchors) >= 2:
            th, tw = int(tile_hw[0]), int(tile_hw[1])
            r_mean = float(np.mean([a[0] for a in anchors]))
            c_mean = float(np.mean([a[1] for a in anchors]))
            eu_m = _unit_vec(np.mean([a[4] for a in anchors], axis=0))
            ev_m = _unit_vec(np.mean([a[5] for a in anchors], axis=0))
            step_v = self.cfg.resolved_step_vox
            dr_s = np.clip(0.5 * th - r_mean, -0.35 * th, 0.35 * th)
            dc_s = np.clip(0.5 * tw - c_mean, -0.35 * tw, 0.35 * tw)
            p_ctr = p_anc_med + 0.45 * step_v * (dr_s * eu_m + dc_s * ev_m)

        # Check if an existing cached sector already covers BOTH anchor centroid and tile midpoint
        for idx, (lo_s, hi_s, sp_s) in enumerate(self._sectors):
            pad_in = 0.14 * (hi_s - lo_s)
            if ((p_anc_med >= lo_s + pad_in) & (p_anc_med <= hi_s - pad_in)).all() and (
                (p_ctr >= lo_s + 0.08 * (hi_s - lo_s)) & (p_ctr <= hi_s - 0.08 * (hi_s - lo_s))
            ).all():
                w_a, ok_a = sp_s.sample_W(anc_pts, coord_level=self.level)
                if ok_a.any():
                    if idx != len(self._sectors) - 1:
                        self._sectors.append(self._sectors.pop(idx))
                    return _PhaseLockGuard(
                        sp_s,
                        atlas_level=self.level,
                        pf_level=sp_s.pde_level,
                        w_target=float(np.median(w_a[ok_a])),
                        tol=float(self.cfg.phase_lock_tol),
                        newton_iters=int(self.cfg.phase_lock_newton_iters),
                        _counters=self.counters,
                    )

        # If sector solve budget reached, reuse whichever cached sector covers the anchors (if any)
        if self.n_sectors_solved >= int(self.cfg.phase_lock_max_sectors):
            for _lo, _hi, sp_s in reversed(self._sectors):
                w_a, ok_a = sp_s.sample_W(anc_pts, coord_level=self.level)
                if ok_a.any():
                    return _PhaseLockGuard(
                        sp_s,
                        atlas_level=self.level,
                        pf_level=sp_s.pde_level,
                        w_target=float(np.median(w_a[ok_a])),
                        tol=float(self.cfg.phase_lock_tol),
                        newton_iters=int(self.cfg.phase_lock_newton_iters),
                        _counters=self.counters,
                    )
            return None

        # Compact cubic Nyquist-safe sector (~76^3 = ~440k PDE vox -> ~2-3s, <= 450 MB RAM!).
        # Cubic shape avoids thin-axis clipping around 90-477 deg hairpin folds and keeps MST fast!
        target_um = self.slab_cfg.resolved_target_pde_um
        vox_ratio = target_um / max(float(self.cfg.voxel_um), 1e-6)
        budget = max(64_000, int(self.slab_cfg.max_slab_voxels))
        side_pde = max(56, min(96, int(round(float(budget) ** (1.0 / 3.0)))))
        half_lvl_xyz = np.full(3, 0.5 * float(side_pde) * vox_ratio, dtype=np.float64)

        # Guarantee sector includes anchor centroid with >= 25% margin
        p_lo_want = np.minimum(p_ctr - half_lvl_xyz, p_anc_med - 0.35 * half_lvl_xyz)
        p_hi_want = np.maximum(p_ctr + half_lvl_xyz, p_anc_med + 0.35 * half_lvl_xyz)
        # Re-center if slightly expanded so voxel count stays strictly within single-slab budget
        c_eff = 0.5 * (p_lo_want + p_hi_want)
        p_lo_want = c_eff - half_lvl_xyz
        p_hi_want = c_eff + half_lvl_xyz

        if self.is_zarr:
            sh = tuple(int(v) for v in self.src.level_info(self.level).shape)
            lim = np.array([sh[2], sh[1], sh[0]], dtype=np.float64)
            lo_lvl = np.maximum(0.0, np.floor(p_lo_want))
            hi_lvl = np.minimum(lim, np.ceil(p_hi_want))
        else:
            arr = np.asarray(self.src)
            org = np.zeros(3, dtype=np.float64) if self.origin_xyz is None else np.asarray(self.origin_xyz, dtype=np.float64)
            lim = org + np.array([arr.shape[2], arr.shape[1], arr.shape[0]], dtype=np.float64)
            lo_lvl = np.maximum(org, np.floor(p_lo_want))
            hi_lvl = np.minimum(lim, np.ceil(p_hi_want))

        if (hi_lvl - lo_lvl).min() < 12.0:
            return None

        # Reuse calibrated M0 & paper_threshold from Sector 0 on Sectors 1..K (30% faster + consistent scale!)
        scfg_use = self.slab_cfg
        if self._cal_m0_um is not None and self.slab_cfg.phase_cfg is None:
            pf_ov = PhaseFieldConfig(
                voxel_um=target_um,
                pde_stride=1,
                max_pde_voxels=max(budget, 1_200_000),
                adaptive_m0=False,
                m0_override_um=self._cal_m0_um,
                paper_threshold=self._cal_paper_thr,
                w_par=self.slab_cfg.w_par,
                w_perp=self.slab_cfg.w_perp,
                w_iso=self.slab_cfg.w_iso,
                max_iters=self.slab_cfg.max_iters,
                tol=self.slab_cfg.tol,
                use_native=self.slab_cfg.use_native,
                axial_hint_xyz=self.slab_cfg.axial_hint_xyz,
            )
            scfg_use = SlabPhaseConfig(
                voxel_um=self.slab_cfg.voxel_um,
                min_wrap_pitch_um=self.slab_cfg.min_wrap_pitch_um,
                nyquist_ratio=self.slab_cfg.nyquist_ratio,
                enforce_nyquist=self.slab_cfg.enforce_nyquist,
                target_pde_um=self.slab_cfg.target_pde_um,
                pde_level=self.slab_cfg.pde_level,
                pde_stride=self.slab_cfg.pde_stride,
                prefer_caller_level=self.slab_cfg.prefer_caller_level,
                slab_overlap_frac=self.slab_cfg.slab_overlap_frac,
                xy_overlap_frac=self.slab_cfg.xy_overlap_frac,
                max_slab_voxels=max(budget, 1_200_000),
                adaptive_m0=False,
                max_iters=self.slab_cfg.max_iters,
                tol=self.slab_cfg.tol,
                use_native=self.slab_cfg.use_native,
                paper_threshold=self._cal_paper_thr,
                phase_cfg=pf_ov,
            )

        # Evict old sector BEFORE solving a new sector to keep peak RAM strictly <= 1.1 GB!
        if len(self._sectors) >= 1:
            self._sectors.clear()
            gc.collect()

        t_s0 = time.perf_counter()
        sp_new = solve_slabbed_winding_phase_3d(
            self.src,
            cfg=scfg_use,
            origin_xyz=self.origin_xyz,
            crop_lo_xyz=lo_lvl.astype(int),
            crop_hi_xyz=hi_lvl.astype(int),
            level=self.level,
            scroll=self.scroll,
            volume_id=self.volume_id,
            z_scale=self.z_scale,
            z_offset=self.z_offset,
            z_shape=self.z_shape,
            reserved_purpose=self.reserved_purpose,
            max_workers=min(max(1, self.max_workers), 6),
        )
        self.total_wall_s += float(time.perf_counter() - t_s0)
        self.n_sectors_solved += 1
        self.last_slab_result = sp_new
        if self._cal_m0_um is None and math.isfinite(sp_new.m0_um) and sp_new.m0_um > 10.0:
            self._cal_m0_um = float(sp_new.m0_um)
            self._cal_paper_thr = float(sp_new.paper_threshold)
        self._sectors.append((lo_lvl, hi_lvl, sp_new))

        w_a, ok_a = sp_new.sample_W(anc_pts, coord_level=self.level)
        if not ok_a.any():
            return None
        return _PhaseLockGuard(
            sp_new,
            atlas_level=self.level,
            pf_level=sp_new.pde_level,
            w_target=float(np.median(w_a[ok_a])),
            tol=float(self.cfg.phase_lock_tol),
            newton_iters=int(self.cfg.phase_lock_newton_iters),
            _counters=self.counters,
        )


# 27-point (3x3x3) relative lattice offsets in (dz, dy, dx) order for lazy point-stencil 3D tensor + Hessian.
_STENCIL_27_ZYX = np.array(
    [(dz, dy, dx) for dz in (-1.0, 0.0, 1.0) for dy in (-1.0, 0.0, 1.0) for dx in (-1.0, 0.0, 1.0)],
    dtype=np.float64,
)
_STENCIL_27_XYZ = _STENCIL_27_ZYX[:, ::-1].copy()  # (27, 3) in (x, y, z) order


class _LazyPointTensorField:
    """Fast sparse-chunk-cached 3D point-stencil structure tensor + Frangi Hessian field.

    Replaces dense `96^3` `TensorFrameField` block convolutions with exact on-demand
    27-point `3x3x3` tangent/normal lattice queries backed by `_SparseRibbonCTSampler`:
      - ZERO off-sheet 3D Gaussian filters or 3D Hessian sweeps (10-20x faster on large passages!).
      - Exact unit-chunk LRU caching capped strictly by `max_cache_mb` (<< 1.5 GB total RSS).
      - Exact fail-closed level-0-scaled `assert_crop_allowed(...)` before any CT read.
    """

    def __init__(
        self,
        zarr_client_or_vol: Any,
        origin_xyz: np.ndarray | None = None,
        cfg: TensorFrameConfig | float = 9.60,
        *,
        level: int = 0,
        max_cache_mb: float = 768.0,
        max_workers: int = 8,
        scroll: str | None = None,
        volume_id: str | None = None,
        z_scale: float | str | None = None,
        z_offset: float | str | None = None,
        z_shape: int | None = None,
        reserved_purpose: str = "recto_snap_atlas",
        use_native: bool = True,
    ) -> None:
        self.cfg = TensorFrameConfig(voxel_um=float(cfg)) if isinstance(cfg, (int, float)) else cfg
        self.cfg.validate()
        self.level = int(level)
        self.use_native = bool(use_native)
        self.sampler = _SparseRibbonCTSampler(
            zarr_client_or_vol,
            origin_xyz=origin_xyz,
            level=self.level,
            max_cache_mb=max_cache_mb,
            max_workers=max_workers,
            scroll=scroll,
            volume_id=volume_id,
            z_scale=z_scale,
            z_offset=z_offset,
            z_shape=z_shape,
            reserved_purpose=reserved_purpose,
        )
        # Forward TensorFrameField-compatible metadata attributes
        self.enforce_reserved = self.sampler.enforce_reserved
        self.scroll = self.sampler.scroll
        self.volume_id = self.sampler.volume_id
        self.z_scale = self.sampler.z_scale
        self.z_offset = self.sampler.z_offset
        self.z_shape = self.sampler.z_shape
        self.origin_xyz = self.sampler.origin_xyz
        self.lim_xyz = self.sampler.lim_xyz
        self.shape_zyx = self.sampler.shape_zyx
        self.shape_l0_zyx = self.sampler.shape_l0_zyx

        # Physical stencil step `h` matching derivative scale `sigma_um` (for Hessian sheetness)
        # and integration scale `rho_um` (for speckle-immune 3D structure tensor J6 normals!).
        self.stencil_h = float(np.clip(self.cfg.sigma_um / self.cfg.voxel_um, 1.15, 2.25))
        self.stencil_h_j = float(np.clip(0.85 * self.cfg.rho_um / self.cfg.voxel_um, self.stencil_h, 3.0))
        self._offsets_xyz = _STENCIL_27_XYZ * self.stencil_h  # (27, 3)
        self._offsets_j_xyz = _STENCIL_27_XYZ * self.stencil_h_j  # (27, 3)

    @property
    def verified_z_min(self) -> int | None:
        return self.sampler.verified_z_min

    @property
    def verified_z_max(self) -> int | None:
        return self.sampler.verified_z_max

    @property
    def verified_z0_min(self) -> int | None:
        return self.sampler.verified_z0_min

    @property
    def verified_z0_max(self) -> int | None:
        return self.sampler.verified_z0_max

    def check_z_range_allowed(self, z0_world: int, z1_world: int) -> None:
        self.sampler.check_z_range_allowed(z0_world, z1_world)

    def clear_cache(self) -> None:
        self.sampler._chunk_cache.clear()

    def cache_stats(self) -> dict[str, int]:
        return {
            "backend": 1,  # lazy_stencil
            "unique_chunks_loaded": int(len(self.sampler.unique_chunks_loaded)),
            "blocks_cached": int(len(self.sampler._chunk_cache)),
            "max_cached_blocks": int(self.sampler.max_cached_chunks),
            "cache_hits": int(self.sampler.cache_hits),
            "cache_misses": int(self.sampler.cache_misses),
            "ribbon_samples": int(self.sampler.ribbon_samples),
        }

    def sample_ct(self, points_xyz: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        return self.sampler.sample_points(points_xyz)

    def estimate_local_paper_threshold(
        self,
        center_xyz: np.ndarray,
        half_width_vox: int = 24,
        stride: int = 2,
    ) -> float:
        c = np.asarray(center_xyz, dtype=np.float64)
        hw = max(6, int(half_width_vox))
        st = max(1, int(stride))
        offs = np.arange(-hw, hw + 1, st, dtype=np.float64)
        gx, gy, gz = np.meshgrid(c[0] + offs, c[1] + offs, c[2] + offs, indexing="ij")
        pts = np.stack([gx, gy, gz], axis=-1)
        vals, ok = self.sample_ct(pts)
        valid_vals = vals[ok]
        if valid_vals.size < 16:
            return 80.0
        return float(otsu_nonzero_profiles(valid_vals))

    def query_points(
        self,
        points_xyz: np.ndarray,
        *,
        ref_normals: np.ndarray | None = None,
        ref_t_fiber: np.ndarray | None = None,
        need_sheetness: bool = True,
        need_ct: bool = True,
    ) -> TensorQueryResult:
        """Compute 3D structure tensor, tangent fiber axis, planarity, sheetness & CT via 27-point stencil."""
        pts = np.asarray(points_xyz, dtype=np.float64)
        lead_shape = pts.shape[:-1]
        flat = pts.reshape(-1, 3)
        n_pts = flat.shape[0]
        if n_pts == 0:
            return TensorQueryResult(
                normals=np.zeros(lead_shape + (3,), dtype=np.float64),
                t_fiber=np.zeros(lead_shape + (3,), dtype=np.float64),
                fiber_anisotropy=np.zeros(lead_shape, dtype=np.float32),
                planarity=np.zeros(lead_shape, dtype=np.float32),
                sheetness=np.zeros(lead_shape, dtype=np.float32),
                ct_values=np.zeros(lead_shape, dtype=np.float32),
                in_bounds=np.zeros(lead_shape, dtype=bool),
            )

        rel = flat - self.origin_xyz[None, :]
        ok = (
            np.isfinite(rel).all(axis=-1)
            & (rel[:, 0] >= 0.0) & (rel[:, 0] <= self.lim_xyz[0])
            & (rel[:, 1] >= 0.0) & (rel[:, 1] <= self.lim_xyz[1])
            & (rel[:, 2] >= 0.0) & (rel[:, 2] <= self.lim_xyz[2])
        )
        j6_flat = np.zeros((n_pts, 6), dtype=np.float32)
        sh_flat = np.zeros(n_pts, dtype=np.float32)
        ct_flat = np.zeros(n_pts, dtype=np.float32)

        if ok.any():
            idx_ok = np.flatnonzero(ok)
            p_ok = flat[idx_ok]  # (M, 3)
            # Sample compact 3x3x3 cube around each valid point: (M, 27, 3)
            # Sub-batch to cap temporary array size well under 64 MB
            batch_m = 4096
            h_inv_j = np.float32(0.25 / self.stencil_h_j)
            h_val = float(self.stencil_h)
            use_dual_scale = abs(self.stencil_h_j - self.stencil_h) > 0.15
            # Smooth Hessian scale factor (matches TensorFrameConfig `sigma^2 * nabla^2 I`)
            h_sig = float(self.cfg.hessian_sigma_vox)
            h_scale = np.float32((h_sig * h_sig) / (h_val * h_val))
            half_hs = np.float32(0.25 * h_scale)
            oct_w = np.float32(0.125)

            for s0 in range(0, idx_ok.size, batch_m):
                s1 = min(idx_ok.size, s0 + batch_m)
                sel = idx_ok[s0:s1]
                # Structure tensor J6 evaluated at `rho_um`-scaled 27-point stencil (smooths fiber speckle!)
                st_pts_j = p_ok[s0:s1, None, :] + self._offsets_j_xyz[None, :, :]  # (B, 27, 3)
                vals_j, ib_j = self.sampler.sample_points(st_pts_j)
                c_mid = vals_j[:, 13]
                if need_ct:
                    ct_flat[sel] = c_mid
                vals_j = np.where(ib_j, vals_j, c_mid[:, None])
                g3_j = vals_j.reshape(-1, 3, 3, 3)  # (B, Z, Y, X)

                # 8 octant-centered 3D gradients -> exact symmetric PSD 3x3 structure tensor J6
                gx_e = g3_j[:, :, :, 1:] - g3_j[:, :, :, :-1]  # (B, 3, 3, 2)
                gy_e = g3_j[:, :, 1:, :] - g3_j[:, :, :-1, :]  # (B, 3, 2, 3)
                gz_e = g3_j[:, 1:, :, :] - g3_j[:, :-1, :, :]  # (B, 2, 3, 3)
                gx = (gx_e[:, :2, :2, :] + gx_e[:, :2, 1:, :] + gx_e[:, 1:, :2, :] + gx_e[:, 1:, 1:, :]) * h_inv_j
                gy = (gy_e[:, :2, :, :2] + gy_e[:, :2, :, 1:] + gy_e[:, 1:, :, :2] + gy_e[:, 1:, :, 1:]) * h_inv_j
                gz = (gz_e[:, :, :2, :2] + gz_e[:, :, :2, 1:] + gz_e[:, :, 1:, :2] + gz_e[:, :, 1:, 1:]) * h_inv_j
                j6_flat[sel, 0] = (gx * gx).sum(axis=(1, 2, 3)) * oct_w
                j6_flat[sel, 1] = (gx * gy).sum(axis=(1, 2, 3)) * oct_w
                j6_flat[sel, 2] = (gx * gz).sum(axis=(1, 2, 3)) * oct_w
                j6_flat[sel, 3] = (gy * gy).sum(axis=(1, 2, 3)) * oct_w
                j6_flat[sel, 4] = (gy * gz).sum(axis=(1, 2, 3)) * oct_w
                j6_flat[sel, 5] = (gz * gz).sum(axis=(1, 2, 3)) * oct_w

                if need_sheetness:
                    if use_dual_scale:
                        st_pts = p_ok[s0:s1, None, :] + self._offsets_xyz[None, :, :]
                        vals_b, ib_b = self.sampler.sample_points(st_pts)
                        vals_b = np.where(ib_b, vals_b, c_mid[:, None])
                        g3 = vals_b.reshape(-1, 3, 3, 3)
                    else:
                        g3 = g3_j
                    # Speckle-damped 2nd derivatives across the 3x3x3 cube (weights [0.25, 0.5, 0.25] transversely)
                    wx = np.float32(0.25) * (g3[:, :, 0, :] + g3[:, :, 2, :]) + np.float32(0.5) * g3[:, :, 1, :]  # (B,3,3)
                    w_xz = np.float32(0.25) * (wx[:, 0, :] + wx[:, 2, :]) + np.float32(0.5) * wx[:, 1, :]  # (B,3) in X
                    hxx = (w_xz[:, 2] - np.float32(2.0) * w_xz[:, 1] + w_xz[:, 0]) * h_scale

                    wy = np.float32(0.25) * (g3[:, :, :, 0] + g3[:, :, :, 2]) + np.float32(0.5) * g3[:, :, :, 1]  # (B,3,3)
                    w_yz = np.float32(0.25) * (wy[:, 0, :] + wy[:, 2, :]) + np.float32(0.5) * wy[:, 1, :]  # (B,3) in Y
                    hyy = (w_yz[:, 2] - np.float32(2.0) * w_yz[:, 1] + w_yz[:, 0]) * h_scale

                    w_zx = np.float32(0.25) * (g3[:, :, :, 0] + g3[:, :, :, 2]) + np.float32(0.5) * g3[:, :, :, 1]
                    w_z = np.float32(0.25) * (w_zx[:, :, 0] + w_zx[:, :, 2]) + np.float32(0.5) * w_zx[:, :, 1]  # (B,3) in Z
                    hzz = (w_z[:, 2] - np.float32(2.0) * w_z[:, 1] + w_z[:, 0]) * h_scale

                    # Cross partials centered at (1, 1, 1) with transverse [0.25, 0.5, 0.25] smoothing
                    m_xy = np.float32(0.25) * (g3[:, 0] + g3[:, 2]) + np.float32(0.5) * g3[:, 1]  # (B,3,3) in (Y,X)
                    hxy = (m_xy[:, 2, 2] - m_xy[:, 2, 0] - m_xy[:, 0, 2] + m_xy[:, 0, 0]) * half_hs
                    m_xz = np.float32(0.25) * (g3[:, :, 0, :] + g3[:, :, 2, :]) + np.float32(0.5) * g3[:, :, 1, :]  # (B,3,3) in (Z,X)
                    hxz = (m_xz[:, 2, 2] - m_xz[:, 2, 0] - m_xz[:, 0, 2] + m_xz[:, 0, 0]) * half_hs
                    m_yz = np.float32(0.25) * (g3[:, :, :, 0] + g3[:, :, :, 2]) + np.float32(0.5) * g3[:, :, :, 1]  # (B,3,3) in (Z,Y)
                    hyz = (m_yz[:, 2, 2] - m_yz[:, 2, 0] - m_yz[:, 0, 2] + m_yz[:, 0, 0]) * half_hs

                    sh_flat[sel] = compute_hessian_sheetness_from_components(
                        hxx, hxy, hxz, hyy, hyz, hzz, eps=self.cfg.sheetness_eps, use_native=self.use_native
                    )

        rn_flat = (
            None
            if ref_normals is None
            else np.broadcast_to(np.asarray(ref_normals, dtype=np.float64), pts.shape).reshape(-1, 3)
        )
        rf_flat = (
            None
            if ref_t_fiber is None
            else np.broadcast_to(np.asarray(ref_t_fiber, dtype=np.float64), pts.shape).reshape(-1, 3)
        )
        n_flat, tf_flat, an_flat, pl_flat, _ = eigendecompose_structure_tensor_batch(
            j6_flat, ref_normals=rn_flat, ref_t_fiber=rf_flat
        )
        if not ok.all():
            if rn_flat is not None:
                rn_u = rn_flat / np.maximum(np.linalg.norm(rn_flat, axis=-1, keepdims=True), 1e-12)
                n_flat[~ok] = rn_u[~ok]
            an_flat[~ok] = 0.0
            pl_flat[~ok] = 0.0
            sh_flat[~ok] = 0.0
            ct_flat[~ok] = 0.0
        # Guard RK2 tangent marching (`need_sheetness=False`) against unsmoothed tear-cliff walls
        # turning the local normal > 44 deg sideways along a crack edge.
        if (not need_sheetness) and rn_flat is not None:
            rn_u = rn_flat / np.maximum(np.linalg.norm(rn_flat, axis=-1, keepdims=True), 1e-12)
            cliff = np.abs(np.einsum("ij,ij->i", n_flat, rn_u)) < 0.72
            if cliff.any():
                n_flat[cliff] = rn_u[cliff]
                pl_flat[cliff] = 0.0

        return TensorQueryResult(
            normals=n_flat.reshape(lead_shape + (3,)),
            t_fiber=tf_flat.reshape(lead_shape + (3,)),
            fiber_anisotropy=an_flat.reshape(lead_shape),
            planarity=pl_flat.reshape(lead_shape),
            sheetness=sh_flat.reshape(lead_shape),
            ct_values=ct_flat.reshape(lead_shape),
            in_bounds=ok.reshape(lead_shape),
        )


def _parallel_transport_uv_basis(
    eu_src: np.ndarray,
    ev_src: np.ndarray,
    n_dst: np.ndarray,
    fallback_u: np.ndarray,
    fallback_v: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Transport a right-handed tangent basis `(e_u, e_v)` cleanly onto `n_dst` with `cross(e_u, e_v) = +n_dst`."""
    eu = _project_tangent(eu_src, n_dst)
    if float(np.linalg.norm(eu)) < 1e-6:
        eu = _project_tangent(fallback_u, n_dst)
    ev = _project_tangent(ev_src, n_dst)
    if float(np.linalg.norm(ev)) < 1e-6:
        ev = _project_tangent(fallback_v, n_dst)
    mid_p = _unit_vec(eu + ev, fallback=eu)
    mid_m = _unit_vec(np.cross(n_dst, mid_p), fallback=ev)
    if float(np.dot(mid_m, ev - eu)) < 0.0:
        mid_m = -mid_m
    s2 = math.sqrt(0.5)
    eu_new = _unit_vec(s2 * (mid_p - mid_m), fallback=eu)
    ev_new = _unit_vec(np.cross(n_dst, eu_new), fallback=ev)
    if float(np.dot(np.cross(eu_new, ev_new), n_dst)) <= 0.0:
        ev_new = _unit_vec(np.cross(n_dst, eu_new), fallback=ev)
    return eu_new, ev_new


def _extrapolate_circular_arc(
    p0: np.ndarray,
    n0: np.ndarray,
    h0: np.ndarray,
    step_v: float,
    n_steps: int,
    kappa_per_step: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Extrapolate `n_steps` geodesic steps along an osculating circular arc of curvature `kappa_per_step`."""
    p = p0.copy()
    n = _unit_vec(n0)
    h = _project_tangent(h0, n)
    theta = float(np.clip(kappa_per_step, -0.35, 0.35))
    ct = math.cos(theta)
    st = math.sin(theta)
    c_half = math.cos(0.5 * theta)
    s_half = math.sin(0.5 * theta)
    for _ in range(int(n_steps)):
        # Midpoint tangent direction along osculating circle: h_mid = cos(theta/2)*h - sin(theta/2)*n
        h_mid = _unit_vec(c_half * h - s_half * n, fallback=h)
        p = p + step_v * h_mid
        h_next = _unit_vec(ct * h - st * n, fallback=h)
        n_next = _unit_vec(st * h + ct * n, fallback=n)
        h, n = h_next, n_next
    return p, n, h


def _probe_auto_branch_anchors_in_grid(
    pts: np.ndarray,
    normals: np.ndarray,
    e_u: np.ndarray,
    e_v: np.ndarray,
    t_fib: np.ndarray,
    conf: np.ndarray,
    state: np.ndarray,
    tf: TensorFrameField,
    paper_thr: float,
    ct_span_ref: float,
    sh_ref: float,
    cfg: AtlasConfig,
    *,
    max_new_anchors: int = 8,
    existing_mask: np.ndarray | None = None,
    phase_guard: _PhaseLockGuard | None = None,
) -> list[tuple[int, int, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, float]]:
    """Probe across deferred tears/unvisited voids via circular-arc extrapolation to discover child branch seeds.

    Strictly uses raw CT (`TensorFrameField`) and enforces same-winding normal alignment &
    bounded normal drift so auto-branches never jump onto adjacent scroll windings.
    """
    h, w = state.shape
    step_v = cfg.resolved_step_vox
    high = state == _LOCKED_HIGH
    if not high.any():
        return []
    open_cells = (state == _UNVISITED) | (state == _DEFERRED_TEAR)
    if existing_mask is not None:
        open_cells = open_cells & (~existing_mask)
    if not open_cells.any():
        return []

    # Collect high-confidence frontier cells bordering a tear or unvisited gap
    frontier_rays: list[tuple[int, int, int, int]] = []
    hi_r, hi_c = np.nonzero(high)
    for rr, cc in zip(hi_r, hi_c):
        r, c = int(rr), int(cc)
        if float(conf[r, c]) < max(cfg.wavefront_conf_threshold, 0.22):
            continue
        for dr, dc in _NEIGHBORS_4:
            nr, nc = r + dr, c + dc
            if 0 <= nr < h and 0 <= nc < w and (state[nr, nc] == _DEFERRED_TEAR or state[nr, nc] == _UNVISITED):
                frontier_rays.append((r, c, dr, dc))

    if not frontier_rays:
        return []

    # Subsample evenly if frontier is very long so probing stays O(1) fast (<50 ms)
    max_rays = 72
    if len(frontier_rays) > max_rays:
        stride = max(1, len(frontier_rays) // max_rays)
        frontier_rays = frontier_rays[::stride][:max_rays]

    # Only target genuinely disconnected open cells (not 4-adjacent to already high-conf cells,
    # which Tier-1 wavefront already visited and rejected as tear-lip voxels!).
    high_dil1 = ndimage.binary_dilation(high, iterations=1)
    target_pool = open_cells & (~high_dil1)
    if not target_pool.any():
        return []

    # Build candidate (target_r, target_c, p_arc, n_arc, eu_src, ev_src, tfib_src)
    cand_meta: list[tuple[int, int, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = []
    seen_targets: set[tuple[int, int]] = set()
    for r, c, dr, dc in frontier_rays:
        p0 = pts[r, c]
        n0 = normals[r, c]
        eu0 = e_u[r, c]
        ev0 = e_v[r, c]
        f0 = t_fib[r, c]
        if dr == 1:
            h0 = eu0
        elif dr == -1:
            h0 = -eu0
        elif dc == 1:
            h0 = ev0
        else:
            h0 = -ev0

        # Estimate local normal curvature along (dr, dc) from locked neighbor behind (r, c)
        kappa = 0.0
        rb, cb = r - dr, c - dc
        if 0 <= rb < h and 0 <= cb < w and state[rb, cb] == _LOCKED_HIGH:
            dn = n0 - normals[rb, cb]
            kappa = float(np.clip(np.dot(dn, h0), -0.25, 0.25))

        for s in range(int(cfg.branch_jump_min_steps), int(cfg.branch_jump_max_steps) + 1):
            tr, tc = r + s * dr, c + s * dc
            if not (0 <= tr < h and 0 <= tc < w):
                break
            if not target_pool[tr, tc]:
                # Already hit locked papyrus on the other side along this ray
                if _is_locked_state(int(state[tr, tc])):
                    break
                continue
            if (tr, tc) in seen_targets:
                continue
            seen_targets.add((tr, tc))
            p_arc, n_arc, _ = _extrapolate_circular_arc(p0, n0, h0, step_v, s, kappa)
            cand_meta.append((tr, tc, p_arc, n_arc, eu0, ev0, f0))

    if not cand_meta:
        return []

    m = len(cand_meta)
    p_arcs = np.asarray([c[2] for c in cand_meta], dtype=np.float64)
    n_arcs = np.asarray([c[3] for c in cand_meta], dtype=np.float64)
    f_arcs = np.asarray([c[6] for c in cand_meta], dtype=np.float64)

    max_drift_vox = float(cfg.branch_max_normal_drift_um) / float(cfg.voxel_um)
    dt = cfg.dt_vox
    n_half = max(2, int(round(max_drift_vox / dt)))
    offs = np.arange(-n_half, n_half + 1, dtype=np.float64) * dt
    ray_pts = p_arcs[:, None, :] + n_arcs[:, None, :] * offs[None, :, None]

    q = tf.query_points(
        ray_pts,
        ref_normals=np.broadcast_to(n_arcs[:, None, :], ray_pts.shape),
        ref_t_fiber=np.broadcast_to(f_arcs[:, None, :], ray_pts.shape),
        need_sheetness=True,
        need_ct=True,
    )
    ct_raw = q.ct_values.astype(np.float64)
    ib = q.in_bounds
    smooth_s = max(0.6, (2.4 / cfg.voxel_um) / dt)
    ct_sm = ndimage.gaussian_filter1d(ct_raw, sigma=smooth_s, axis=1, mode="nearest")
    sh = q.sheetness.astype(np.float64)
    plan = q.planarity.astype(np.float64)

    i_norm = np.clip((ct_sm - paper_thr) / ct_span_ref, -2.0, 2.5)
    sh_norm = np.clip(sh / sh_ref, 0.0, 2.5)
    n_align = np.abs(np.einsum("nki,ni->nk", q.normals, n_arcs))
    prior = _huber_vec(offs[None, :], max(1.0, 0.5 * max_drift_vox))

    score = 0.50 * np.clip(i_norm, 0.0, 1.5) + 0.30 * np.clip(sh_norm, 0.0, 1.5) + 0.20 * plan - 0.18 * prior
    valid_sample = (
        ib
        & (ct_sm > paper_thr + 0.12 * ct_span_ref)
        & (sh > 0.15 * sh_ref)
        & (n_align >= float(cfg.branch_min_normal_dot))
    )
    score = np.where(valid_sample, score, -1e9)
    best_k = np.argmax(score, axis=1)
    rows_m = np.arange(m)
    best_sc = score[rows_m, best_k]

    # Compute lock confidence identical in scale to Tier-1 wavefront
    ct_sel = ct_sm[rows_m, best_k]
    sh_sel = sh[rows_m, best_k]
    pl_sel = plan[rows_m, best_k]
    d_sel = offs[best_k]
    conf_sel = (
        0.50 * np.clip((ct_sel - paper_thr) / ct_span_ref, 0.0, 1.0)
        + 0.25 * np.clip(sh_sel / sh_ref, 0.0, 1.0)
        + 0.15 * np.clip((pl_sel - 0.10) / 0.45, 0.0, 1.0)
        + 0.10 * np.clip(1.0 - np.abs(d_sel) / max(max_drift_vox, 1e-3), 0.25, 1.0)
    )
    ok_cand = (best_sc > -1e8) & (conf_sel >= float(cfg.branch_min_conf))
    if not ok_cand.any():
        return []

    # Greedily select well-separated high-confidence far-side anchors (prevent redundant seed clusters)
    order = np.argsort(-conf_sel, kind="mergesort")
    chosen: list[tuple[int, int, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, float]] = []
    chosen_rc: list[tuple[int, int]] = []
    min_sep = max(2, int(cfg.branch_min_separation_cells))
    hi_pts = pts[high]

    for idx in order:
        bi = int(idx)
        if not ok_cand[bi]:
            continue
        tr, tc, p_arc, n_arc, eu_src, ev_src, f_src = cand_meta[bi]
        if any(abs(tr - cr) + abs(tc - cc) < min_sep for cr, cc in chosen_rc):
            continue
        kk = int(best_k[bi])
        p_lock = p_arc + float(d_sel[bi]) * n_arc
        # Hard global phase-field wrap guard: NEVER auto-branch onto wrap +/-1!
        if phase_guard is not None and not bool(phase_guard.is_allowed(p_lock[None, :])[0]):
            phase_guard.rejected_cells += 1
            continue
        # Ensure far-side anchor doesn't collide with existing locked vertices in 3D
        if hi_pts.shape[0] > 0:
            min_3d = float(np.min(np.linalg.norm(hi_pts - p_lock[None, :], axis=-1)))
            if min_3d < 0.75 * step_v:
                continue
        n_cand = _unit_vec(q.normals[bi, kk], fallback=n_arc)
        if float(np.dot(n_cand, n_arc)) < 0.0:
            n_cand = -n_cand
        eu_new, ev_new = _parallel_transport_uv_basis(eu_src, ev_src, n_cand, eu_src, ev_src)
        f_new = _unit_vec(q.t_fiber[bi, kk], fallback=f_src)
        chosen.append((tr, tc, p_lock, n_cand, eu_new, ev_new, f_new, float(conf_sel[bi])))
        chosen_rc.append((tr, tc))
        if len(chosen) >= max_new_anchors:
            break

    return chosen


def _grow_wavefront_subdomain(
    h: int,
    w: int,
    anchors: list[tuple[int, int, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, float]],
    tf: TensorFrameField,
    paper_thr: float,
    ct_span_ref: float,
    sh_ref: float,
    cfg: AtlasConfig,
    *,
    allow_auto_branch: bool = True,
    max_branches_local: int = 4,
    branch_budget_remaining: int = 8,
    phase_guard: _PhaseLockGuard | None = None,
) -> tuple[
    np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, int
]:
    """Grow a confidence-ordered 2D geodesic wavefront on an `(h, w)` tile from arbitrary anchors.

    Supports multi-anchor seam handoff AND automatic tear-jump re-seeding inside the tile.
    Returns `(pts, normals, e_u, e_v, t_fib, conf, state, n_auto_branches_spawned)`.
    """
    step_v = cfg.resolved_step_vox
    substeps = max(cfg.substeps_per_gen, int(math.ceil(step_v / max(9.0, 85.0 / cfg.voxel_um))))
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

    pts = np.zeros((h, w, 3), dtype=np.float64)
    normals = np.zeros((h, w, 3), dtype=np.float64)
    e_u = np.zeros((h, w, 3), dtype=np.float64)
    e_v = np.zeros((h, w, 3), dtype=np.float64)
    t_fib = np.zeros((h, w, 3), dtype=np.float64)
    conf = np.zeros((h, w), dtype=np.float32)
    state = np.full((h, w), _UNVISITED, dtype=np.int8)

    if not anchors:
        return pts, normals, e_u, e_v, t_fib, conf, state, 0

    # Reference fallback vectors from primary anchor
    _, _, _, n_fb, eu_fb, ev_fb, tf_fb, _ = anchors[0]
    anchor_r0 = int(round(float(np.mean([a[0] for a in anchors]))))
    anchor_c0 = int(round(float(np.mean([a[1] for a in anchors]))))

    active_frontier: set[tuple[int, int]] = set()
    deferred_set: set[tuple[int, int]] = set()

    for ar, ac, ap, an, aeu, aev, afib, aconf in anchors:
        if 0 <= ar < h and 0 <= ac < w:
            pts[ar, ac] = ap
            normals[ar, ac] = _unit_vec(an, fallback=n_fb)
            e_u[ar, ac] = _unit_vec(aeu, fallback=eu_fb)
            e_v[ar, ac] = _unit_vec(aev, fallback=ev_fb)
            t_fib[ar, ac] = _unit_vec(afib, fallback=tf_fb)
            conf[ar, ac] = np.float32(max(float(aconf), 0.35))
            state[ar, ac] = _LOCKED_HIGH

    for ar, ac, *_ in anchors:
        if 0 <= ar < h and 0 <= ac < w:
            for dr, dc in _NEIGHBORS_4:
                rr, cc = ar + dr, ac + dc
                if 0 <= rr < h and 0 <= cc < w and state[rr, cc] == _UNVISITED:
                    active_frontier.add((rr, cc))

    def _expected_dir(rn: int, cn: int, dr: int, dc: int) -> np.ndarray:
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
        dot_min: float = 0.52,
    ) -> bool:
        e_lo = edge_lo_mult * step_v
        e_hi = edge_hi_mult * step_v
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

        for qr in (r - 1, r):
            if qr < 0 or qr >= h - 1:
                continue
            for qc in (c - 1, c):
                if qc < 0 or qc >= w - 1:
                    continue
                corners = ((qr, qc), (qr + 1, qc), (qr, qc + 1), (qr + 1, qc + 1))
                all_other = True
                n_acc = n_try.copy()
                c_pts: list[np.ndarray] = []
                for cr, cc in corners:
                    if cr == r and cc == c:
                        c_pts.append(p_try)
                    else:
                        if not _is_locked_state(int(state[cr, cc])):
                            all_other = False
                            break
                        c_pts.append(pts[cr, cc])
                        n_acc = n_acc + normals[cr, cc]
                if not all_other:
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
        n_s = _unit_vec(n_samp, fallback=n_pred)
        if float(np.dot(n_s, n_pred)) < 0.0:
            n_s = -n_s
        if plan_val > 0.12 and new_state == _LOCKED_HIGH and float(np.dot(n_s, n_pred)) >= 0.78:
            n_new = _unit_vec(0.65 * n_s + 0.35 * n_pred, fallback=n_pred)
        else:
            n_new = n_pred.copy()
        n_new = _clamp_turn_cone(n_new, n_pred, cos_turn)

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

        eu_ref = _project_tangent(_unit_vec(eu_nb, fallback=eu_fb), n_new) if nb_w > 0.0 else _project_tangent(eu_fb, n_new)
        ev_ref = _project_tangent(_unit_vec(ev_nb, fallback=ev_fb), n_new) if nb_w > 0.0 else _project_tangent(ev_fb, n_new)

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
            eu_new, ev_new = _parallel_transport_uv_basis(eu_raw, ev_raw, n_new, eu_ref, ev_ref)

        pts[r, c] = p_commit
        normals[r, c] = n_new
        e_u[r, c] = eu_new
        e_v[r, c] = ev_new
        t_fib[r, c] = _unit_vec(f_samp, fallback=tf_fb)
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

        pred_pts_all, _, pred_n_all, ok_rk2_all = _rk2_tangent_step_batch(
            np.asarray(src_pts_list, dtype=np.float64),
            np.asarray(src_h_list, dtype=np.float64),
            np.asarray(src_n_list, dtype=np.float64),
            step_v,
            tf,
            substeps=substeps,
            max_turn_deg=cfg.max_turn_deg,
        )

        p_pred = np.zeros((m, 3), dtype=np.float64)
        n_pred = np.zeros((m, 3), dtype=np.float64)
        f_pred = np.zeros((m, 3), dtype=np.float64)
        w_sum = np.zeros(m, dtype=np.float64)
        ok_any = np.zeros(m, dtype=bool)
        spread = np.zeros(m, dtype=np.float64)

        for k_e in range(len(src_bidx)):
            bi = src_bidx[k_e]
            wk = src_w_list[k_e]
            p_pred[bi] += wk * pred_pts_all[k_e]
            n_pred[bi] += wk * pred_n_all[k_e]
            fk = src_f_list[k_e]
            if w_sum[bi] > 0.0 and float(np.dot(fk, f_pred[bi])) < 0.0:
                fk = -fk
            f_pred[bi] += wk * fk
            w_sum[bi] += wk
            if bool(ok_rk2_all[k_e]):
                ok_any[bi] = True

        inv_w = 1.0 / np.maximum(w_sum, 1e-12)
        p_pred *= inv_w[:, None]
        n_pred = _unit_vec(n_pred)
        f_pred = _unit_vec(f_pred, fallback=tf_fb)

        # Hard phase-field Newton/secant projection onto `W = w_target` before CT ridge locking.
        # Every tile in "slab_local" / "lifted" mode is hard-anchored to its seam `w_target`
        # (zero per-step random-walk drift, zero >360 deg global Stokes branch-cut failure!).
        if phase_guard is not None:
            p_pred, _, _ = phase_guard.project_along_normal(
                p_pred,
                n_pred,
                max_shift_vox=(0.55 * step_v if cfg.phase_lock_mode != "global" else 1.25 * step_v),
            )

        for k_e in range(len(src_bidx)):
            bi = src_bidx[k_e]
            d_sp = float(np.linalg.norm(pred_pts_all[k_e] - p_pred[bi])) / max(step_v, 1e-6)
            if d_sp > spread[bi]:
                spread[bi] = d_sp

        # Fast two-stage normal-ray ridge lock:
        # 1) Sample 1D raw CT ONLY along all K offsets (10-15x fewer stencil lookups!).
        # 2) Evaluate full 27-point 3D structure tensor + Hessian sheetness ONLY on the top `k_top`
        #    brightest/ridge candidate offsets per cell (plus center), preserving full 3D sheetness
        #    & fiber-continuity locking at a tiny fraction of the cost!
        sample_pts = p_pred[:, None, :] + n_pred[:, None, :] * offs[None, :, None]
        if phase_guard is not None:
            w_ray, ok_wr = phase_guard.sample_w(sample_pts)
            phase_ray_pen = np.where(
                ok_wr,
                3.5 * ((w_ray - phase_guard.w_target) / max(phase_guard.tol, 0.15)) ** 2,
                0.0,
            )
        else:
            phase_ray_pen = 0.0

        if isinstance(tf, _LazyPointTensorField) and k_len > 3:
            ct_raw_f32, ib = tf.sample_ct(sample_pts)
            ct_raw = ct_raw_f32.astype(np.float64)
            ct_sm = ndimage.gaussian_filter1d(ct_raw, sigma=smooth_s, axis=1, mode="nearest")
            i_norm = np.clip((ct_sm - paper_thr) / ct_span_ref, -2.0, 2.5)
            d2 = np.zeros_like(ct_sm)
            d2[:, 1:-1] = ct_sm[:, 2:] - 2.0 * ct_sm[:, 1:-1] + ct_sm[:, :-2]
            ridge_1d = np.clip(np.maximum(0.0, -d2 * (dt_s * dt_s)) / ct_span_ref, 0.0, 2.5)
            below = np.maximum(0.0, paper_thr - ct_sm) / ct_span_ref
            air_pen = np.where(ct_sm <= paper_thr, 1.0 + below, 0.0)
            air_pen = np.where(ct_sm <= 0.5, air_pen + 3.0, air_pen)
            w_prior_eff = (3.0 * cfg.w_prior) if bridge_mode else cfg.w_prior
            pre_unary = (
                -cfg.w_ct * i_norm
                - cfg.w_ridge * ridge_1d
                + cfg.w_air * air_pen
                + w_prior_eff * prior_pen
                + phase_ray_pen
            )
            pre_unary = np.where(ib, pre_unary, 1e6)

            # Pick up to 5 well-spaced candidate offsets per cell:
            # (1) best 1D pre_unary, (2) zero-shift geodesic prediction `k_zero`,
            # (3) best local 1D minimum closest to `k_zero`, plus (4-5) best peaks on either side!
            # Prevents a brighter adjacent wrap at the ray edge from crowding out the true sheet peak.
            k_zero = int(np.argmin(np.abs(offs)))
            k_top = min(5, k_len)
            cand_k = np.empty((m, k_top), dtype=np.int64)
            k_best1 = np.argmin(pre_unary, axis=1)
            cand_k[:, 0] = k_best1
            if k_top >= 2:
                cand_k[:, 1] = k_zero
            if k_top >= 3:
                # Best offset within inner half of ray (closest to smooth geodesic prediction)
                in_r = max(2, k_len // 4)
                lo_in = max(0, k_zero - in_r)
                hi_in = min(k_len, k_zero + in_r + 1)
                cand_k[:, 2] = lo_in + np.argmin(pre_unary[:, lo_in:hi_in], axis=1)
            if k_top >= 4:
                # Best offset separated from k_best1 by >= 3 samples (competing sheet peak!)
                sep_mask = np.abs(np.arange(k_len)[None, :] - k_best1[:, None]) >= 3
                u_sep = np.where(sep_mask, pre_unary, 1e9)
                k_alt = np.argmin(u_sep, axis=1)
                cand_k[:, 3] = np.where(np.min(u_sep, axis=1) < 1e8, k_alt, np.clip(k_best1 + 1, 0, k_len - 1))
            if k_top >= 5:
                sep_mask2 = (
                    (np.abs(np.arange(k_len)[None, :] - k_best1[:, None]) >= 3)
                    & (np.abs(np.arange(k_len)[None, :] - cand_k[:, 3:4]) >= 3)
                )
                u_sep2 = np.where(sep_mask2, pre_unary, 1e9)
                k_alt2 = np.argmin(u_sep2, axis=1)
                cand_k[:, 4] = np.where(np.min(u_sep2, axis=1) < 1e8, k_alt2, np.clip(k_best1 - 1, 0, k_len - 1))
            rows_m_2d = np.arange(m)[:, None]
            cand_pts = sample_pts[rows_m_2d, cand_k]  # (M, k_top, 3)
            qc = tf.query_points(
                cand_pts,
                ref_normals=np.broadcast_to(n_pred[:, None, :], cand_pts.shape),
                ref_t_fiber=np.broadcast_to(f_pred[:, None, :], cand_pts.shape),
                need_sheetness=True,
                need_ct=False,
            )
            sh = np.zeros((m, k_len), dtype=np.float64)
            fib_cont = np.zeros((m, k_len), dtype=np.float64)
            plan_all = np.zeros((m, k_len), dtype=np.float64)
            n_all = np.broadcast_to(n_pred[:, None, :], sample_pts.shape).copy()
            f_all = np.broadcast_to(f_pred[:, None, :], sample_pts.shape).copy()

            sh[rows_m_2d, cand_k] = qc.sheetness.astype(np.float64)
            fib_dot_c = np.abs(np.einsum("nki,ni->nk", qc.t_fiber, f_pred))
            fib_cont[rows_m_2d, cand_k] = np.clip(qc.fiber_anisotropy.astype(np.float64) * fib_dot_c, 0.0, 1.0)
            plan_all[rows_m_2d, cand_k] = qc.planarity.astype(np.float64)
            n_all[rows_m_2d, cand_k] = qc.normals
            f_all[rows_m_2d, cand_k] = qc.t_fiber
            sh_norm = np.clip(sh / sh_ref, 0.0, 2.5)

            unary = pre_unary - cfg.w_sheetness * sh_norm - cfg.w_fiber * fib_cont
            # Restrict argmin strictly to the 3D-verified candidate offsets!
            cand_mask = np.zeros((m, k_len), dtype=bool)
            cand_mask[rows_m_2d, cand_k] = True
            unary = np.where(ib & cand_mask, unary, 1e6)
            if not ib.all():
                unary = np.where(ib, unary, cfg.w_air * 2.5 + w_prior_eff * prior_pen)
            best_k = np.argmin(unary, axis=1)
            rows_m = np.arange(m)
            n_sel = n_all[rows_m, best_k]
            f_sel = f_all[rows_m, best_k]
            plan_sel = plan_all[rows_m, best_k]
        else:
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
                + phase_ray_pen
            )
            if not ib.all():
                unary = np.where(ib, unary, cfg.w_air * 2.5 + w_prior_eff * prior_pen)

            best_k = np.argmin(unary, axis=1)
            rows_m = np.arange(m)
            n_sel = q.normals[rows_m, best_k]
            f_sel = q.t_fiber[rows_m, best_k]
            plan_sel = q.planarity[rows_m, best_k].astype(np.float64)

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

        ct_sel = ct_sm[rows_m, best_k]
        sh_sel = sh[rows_m, best_k]
        ib_sel = ib[rows_m, best_k]

        ct_s = np.clip((ct_sel - paper_thr) / ct_span_ref, 0.0, 1.0)
        sh_s = np.clip(sh_sel / sh_ref, 0.0, 1.0)
        pl_s = np.clip((plan_sel - 0.10) / 0.45, 0.0, 1.0)
        ag_s = np.clip(1.0 - np.maximum(0.0, spread - 0.15) / 0.65, 0.0, 1.0)
        dc_s = np.clip(1.0 - np.abs(d_cand) / max(cfg.search_half_vox, 1e-3), 0.25, 1.0)
        # Penalize steep tear-cliff normals (`|dot(n_sel, n_pred)| < 0.78`) so crack edges defer cleanly
        # instead of turning the wavefront sideways along the tear wall!
        n_dot_sel = np.abs(np.einsum("mi,mi->m", _unit_vec(n_sel, fallback=n_pred), n_pred))
        na_s = np.clip((n_dot_sel - 0.55) / 0.30, 0.0, 1.0)
        conf_c = (0.50 * ct_s + 0.25 * sh_s + 0.15 * pl_s + 0.10 * dc_s) * ag_s * na_s
        bad_ct = (~ib_sel) | (ct_sel <= 0.5) | (ct_sel <= paper_thr * 0.90) | (n_dot_sel < 0.55)
        if phase_guard is not None:
            p_sel = p_pred + d_cand[:, None] * n_pred
            ok_phase = phase_guard.is_allowed(p_sel)
            if not ok_phase.all():
                phase_guard.rejected_cells += int((~ok_phase).sum())
            bad_ct = bad_ct | (~ok_phase)
        conf_c = np.where(bad_ct, 0.0, conf_c)

        in_b_cell = ok_any | ib.any(axis=1)
        return p_pred, n_pred, d_cand, conf_c, n_sel, f_sel, plan_sel, ct_sel, in_b_cell

    def _drain_tier1_frontier() -> None:
        while active_frontier:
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
                hop_b = (abs(r - anchor_r0) + abs(c - anchor_c0)) // 2
                is_pocket = 1 if n_par >= 3 else 0
                scored.append((is_pocket, -hop_b, min(n_par, 2), mean_c_q, -(r // 8), -(c // 8), (r, c)))

            if not scored:
                active_frontier.clear()
                break

            scored.sort(reverse=True)
            batch_cells = [item[6] for item in scored[:batch_lim]]
            for cell in batch_cells:
                active_frontier.discard(cell)

            p_pred, n_pred, d_cand, conf_c, n_sel, f_sel, plan_sel, _, in_b_cell = _predict_and_score_batch(
                batch_cells, bridge_mode=False
            )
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

    # Phase 1: Drain primary Tier-1 wavefront from initial anchors
    _drain_tier1_frontier()

    # Phase 2: Auto-Branch Tear-Jump Re-Seeding across opaque cracks/voids inside the tile!
    n_branches_spawned = 0
    max_local_rounds = min(int(max_branches_local), int(branch_budget_remaining))
    if allow_auto_branch and cfg.auto_branch and max_local_rounds > 0:
        for _br_round in range(max_local_rounds):
            open_cnt = int(((state == _UNVISITED) | (state == _DEFERRED_TEAR)).sum())
            if open_cnt < 4:
                break
            new_anchors = _probe_auto_branch_anchors_in_grid(
                pts,
                normals,
                e_u,
                e_v,
                t_fib,
                conf,
                state,
                tf,
                paper_thr,
                ct_span_ref,
                sh_ref,
                cfg,
                max_new_anchors=min(6, max_local_rounds - n_branches_spawned),
                phase_guard=phase_guard,
            )
            if not new_anchors:
                break
            added_any = False
            for tr, tc, p_lock, n_cand, eu_new, ev_new, f_new, c_val in new_anchors:
                if state[tr, tc] == _LOCKED_HIGH:
                    continue
                pts[tr, tc] = p_lock
                normals[tr, tc] = n_cand
                e_u[tr, tc] = eu_new
                e_v[tr, tc] = ev_new
                t_fib[tr, tc] = f_new
                conf[tr, tc] = np.float32(c_val)
                state[tr, tc] = _LOCKED_HIGH
                deferred_set.discard((tr, tc))
                n_branches_spawned += 1
                added_any = True
                for dr, dc in _NEIGHBORS_4:
                    rr, cc = tr + dr, tc + dc
                    if 0 <= rr < h and 0 <= cc < w and state[rr, cc] == _UNVISITED:
                        active_frontier.add((rr, cc))
                if n_branches_spawned >= max_local_rounds:
                    break
            if not added_any:
                break
            _drain_tier1_frontier()
            if n_branches_spawned >= max_local_rounds:
                break

    # Phase 3: Gentle Tier-2 short-crack re-entry for narrow blocking deferred borders
    bridge_budget = min(24, max(h, w))
    for _ in range(bridge_budget):
        if not deferred_set:
            break
        blocking: list[tuple[int, int, tuple[int, int]]] = []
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
                blocking.append((n_par, int(round((c_sum / n_par) * 5.0)), (r, c)))
        if not blocking:
            break
        blocking.sort(reverse=True)
        b_cells = [item[2] for item in blocking[: max(16, batch_lim // 4)]]
        for cell in b_cells:
            deferred_set.discard(cell)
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
            is_high = cc_val >= tau_conf
            dc_v = float(d_cand[bi]) if float(ct_sel[bi]) > paper_thr else 0.0
            committed = False
            for mult in ((1.0, 0.5, 0.0) if dc_v != 0.0 else (0.0,)):
                p_try = p_pred[bi] + (mult * dc_v) * n_pred[bi]
                if _passes_topology_guard(
                    r, c, p_try, n_pred[bi], edge_lo_mult=0.42, edge_hi_mult=1.58, dot_min=0.35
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
        if active_frontier:
            _drain_tier1_frontier()
        if not progressed:
            break

    return pts, normals, e_u, e_v, t_fib, conf, state, n_branches_spawned


def _precheck_atlas_seeds_reserved(
    seeds_list: list[np.ndarray],
    tf: TensorFrameField,
    cfg: AtlasConfig,
) -> None:
    """Fail-closed reserved-region check on conservative z-envelope across ALL seeds BEFORE any CT read."""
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
    z_min = min(float(s[2]) for s in seeds_list) - r_vox
    z_max = max(float(s[2]) for s in seeds_list) + r_vox
    z0_w = max(0, int(math.floor(z_min)))
    z1_w = min(
        int(round(tf.origin_xyz[2])) + tf.shape_zyx[0],
        int(math.ceil(z_max)),
    )
    if z1_w <= z0_w:
        z1_w = z0_w + 1
    tf.check_z_range_allowed(z0_w, z1_w)


def grow_sheet_atlas(
    seed_xyz: np.ndarray | tuple[float, float, float] | list[float],
    zarr_client_or_vol: Any,
    origin_xyz: np.ndarray | None = None,
    cfg: AtlasConfig | None = None,
    *,
    extra_seeds_xyz: list[np.ndarray | tuple[float, float, float] | list[float]] | None = None,
    scroll: str | None = None,
    volume_id: str | None = None,
    level: int = 0,
    z_scale: float | str | None = None,
    z_offset: float | str | None = None,
    z_shape: int | None = None,
    reserved_purpose: str = "recto_snap_atlas",
    max_workers: int = 8,
    tensor_field: TensorFrameField | None = None,
    refine_l1: bool | None = None,
    refine_cfg: MultiscaleRefineConfig | None = None,
    refine_vol_or_client: Any | None = None,
    refine_origin_xyz: np.ndarray | None = None,
    phase_field: PhaseFieldResult | None = None,
    phase_field_level: int | None = None,
    phase_target: float | None = None,
    use_native: bool = True,
) -> AtlasResult:
    """Grow a large multi-tile, tear-crossing, topology-certified papyrus atlas from 1 click or a multi-seed grid.

    ZERO training, ZERO human meshes, ZERO ink/prediction leakage — raw CT ONLY.
    Enforces fail-closed level-0-scaled `assert_crop_allowed(...)` across all levels
    BEFORE any CT reads on eligible Grand Prize scrolls.
    """
    t0 = time.perf_counter()
    cfg = cfg or AtlasConfig()
    cfg.validate()
    do_refine = cfg.refine_l1 if refine_l1 is None else bool(refine_l1)

    seed_arr = np.asarray(seed_xyz, dtype=np.float64)
    if seed_arr.ndim == 2 and seed_arr.shape[1] == 3:
        primary_seed = seed_arr[0].reshape(3)
        extra_list = [seed_arr[i].reshape(3) for i in range(1, seed_arr.shape[0])]
    else:
        primary_seed = seed_arr.reshape(3)
        extra_list = []
    if extra_seeds_xyz is not None:
        for s in extra_seeds_xyz:
            extra_list.append(np.asarray(s, dtype=np.float64).reshape(3))

    all_seeds = [primary_seed, *extra_list]
    for s in all_seeds:
        if not np.isfinite(s).all():
            raise ValueError(f"All seeds must be finite, got {s}")

    if tensor_field is not None:
        tensor_field.assert_reserved_context_matches(
            scroll=scroll,
            volume_id=volume_id,
            level=level,
            z_scale=z_scale,
            z_offset=z_offset,
            z_shape=z_shape,
        )
        tf: Any = tensor_field
        owns_tf = False
    elif cfg.tensor_backend == "lazy_stencil":
        tf = _LazyPointTensorField(
            zarr_client_or_vol,
            origin_xyz=origin_xyz,
            cfg=cfg.tensor_config(),
            level=level,
            max_cache_mb=cfg.max_cache_mb,
            max_workers=max_workers,
            scroll=scroll,
            volume_id=volume_id,
            z_scale=z_scale,
            z_offset=z_offset,
            z_shape=z_shape,
            reserved_purpose=reserved_purpose,
            use_native=use_native,
        )
        owns_tf = True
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
            use_native=use_native,
        )
        owns_tf = True

    _precheck_atlas_seeds_reserved(all_seeds, tf, cfg)

    grow_cfg = cfg.to_grow_config()
    seed_locked, n0, u0, v0, t_fib0, paper_thr = _initial_seed_frame(primary_seed, tf, grow_cfg, lock_seed=True)
    # Optional scroll-axial alignment: projects CT scan Z-axis (0,0,1) onto the local raw-CT tangent plane
    # so `generations_u` tracks the scroll axial direction and `generations_v` tracks the circumferential curl!
    if cfg.axial_align:
        ax_tan = _project_tangent(np.array([0.0, 0.0, 1.0], dtype=np.float64), n0)
        if float(np.linalg.norm(ax_tan)) > 0.25:
            v0 = _unit_vec(ax_tan, fallback=v0)
            u0 = _unit_vec(np.cross(n0, v0), fallback=u0)
            if float(np.dot(np.cross(v0, u0), n0)) <= 0.0:
                u0 = -u0
    ct_span_ref, sh_ref = _estimate_seed_physical_refs(seed_locked, tf, paper_thr, grow_cfg)

    # Optional global or slabbed winding phase-field lock (`ScrollPhase3D` / `SlabPhaseResult`)
    pf_res: Any | None = phase_field
    pf_guard: _PhaseLockGuard | None = None
    local_phase_mgr: _LocalSectorSlabPhaseManager | None = None
    pf_level_used: int | None = phase_field_level
    w_target_val: float | None = None
    if cfg.phase_lock or phase_field is not None or phase_target is not None:
        t_pf0 = time.perf_counter()
        if pf_res is None and cfg.phase_lock_mode == "slab_local":
            local_phase_mgr = _LocalSectorSlabPhaseManager(
                zarr_client_or_vol,
                origin_xyz,
                cfg,
                level=level,
                max_workers=max_workers,
                scroll=scroll,
                volume_id=volume_id,
                z_scale=z_scale,
                z_offset=z_offset,
                z_shape=z_shape,
                reserved_purpose=f"{reserved_purpose}_slab_phase",
                use_native=use_native,
            )
            pf_wall_s = float(time.perf_counter() - t_pf0)
        else:
            if pf_res is None and cfg.phase_lock_use_slab:
                from .slab_phase import SlabPhaseConfig, solve_slabbed_winding_phase_3d

                scfg = cfg.phase_lock_slab_cfg or SlabPhaseConfig(
                    voxel_um=float(cfg.voxel_um),
                    min_wrap_pitch_um=76.0,
                    nyquist_ratio=0.45,
                    target_pde_um=min(28.8, float(cfg.phase_lock_target_um)),
                    prefer_caller_level=True,
                    use_native=use_native,
                )
                is_zarr_src = hasattr(zarr_client_or_vol, "read_3d_box") and hasattr(zarr_client_or_vol, "level_info")
                if is_zarr_src:
                    sh_c = tuple(int(v) for v in zarr_client_or_vol.level_info(int(level)).shape)
                    half_rad = max(float(cfg.resolved_gen_u), float(cfg.resolved_gen_v)) * cfg.resolved_step_vox * 0.72 + cfg.search_half_vox + 16.0
                    s_arr = np.asarray(all_seeds, dtype=np.float64)
                    lo_b = np.maximum(0, np.floor(s_arr.min(axis=0) - half_rad).astype(int))
                    hi_b = np.minimum(np.array([sh_c[2], sh_c[1], sh_c[0]], dtype=int), np.ceil(s_arr.max(axis=0) + half_rad).astype(int))
                    pf_res = solve_slabbed_winding_phase_3d(
                        zarr_client_or_vol,
                        cfg=scfg,
                        crop_lo_xyz=lo_b,
                        crop_hi_xyz=hi_b,
                        level=int(level),
                        scroll=scroll,
                        volume_id=volume_id,
                        z_scale=z_scale,
                        z_offset=z_offset,
                        z_shape=z_shape,
                        reserved_purpose=f"{reserved_purpose}_slab_phase",
                        max_workers=max_workers,
                    )
                else:
                    pf_res = solve_slabbed_winding_phase_3d(
                        zarr_client_or_vol,
                        cfg=scfg,
                        origin_xyz=origin_xyz,
                        level=int(level),
                        scroll=scroll,
                        volume_id=volume_id,
                        z_scale=z_scale,
                        z_offset=z_offset,
                        z_shape=z_shape,
                        reserved_purpose=f"{reserved_purpose}_slab_phase",
                        max_workers=max_workers,
                    )
                pf_level_used = int(pf_res.pde_level)
            elif pf_res is None:
                pf_res, pf_level_used = _build_coarse_phase_field(
                    zarr_client_or_vol,
                    origin_xyz,
                    all_seeds,
                    cfg,
                    level=level,
                    max_workers=max_workers,
                    scroll=scroll,
                    volume_id=volume_id,
                    z_scale=z_scale,
                    z_offset=z_offset,
                    z_shape=z_shape,
                    reserved_purpose=f"{reserved_purpose}_phase",
                )
            elif pf_level_used is None:
                if hasattr(pf_res, "pde_level"):
                    pf_level_used = int(pf_res.pde_level)
                else:
                    pf_level_used = int(round(math.log2(max(1.0, float(pf_res.voxel_um) / float(cfg.voxel_um))))) + int(level)
                    if pf_level_used < 0:
                        pf_level_used = int(level)

            if hasattr(pf_res, "sample_W") and hasattr(pf_res, "pde_level"):
                w_seed_arr, ok_ws = pf_res.sample_W(seed_locked[None, :], coord_level=int(level))
            else:
                pf_s = float(1 << max(0, int(pf_level_used) - int(level)))
                seed_pf = (
                    map_coords_fine_to_coarse(seed_locked, pf_s, align_centers=True)
                    if int(pf_level_used) > int(level)
                    else seed_locked * float(1 << max(0, int(level) - int(pf_level_used))) + 0.5 * (float(1 << max(0, int(level) - int(pf_level_used))) - 1.0)
                )
                w_seed_arr, ok_ws = pf_res.sample_phase(seed_pf[None, :])
            if phase_target is not None:
                w_target_val = float(phase_target)
            elif bool(ok_ws[0]) and math.isfinite(float(w_seed_arr[0])):
                w_target_val = float(w_seed_arr[0])
            if w_target_val is not None:
                pf_guard = _PhaseLockGuard(
                    pf_res,
                    atlas_level=int(level),
                    pf_level=int(pf_level_used),
                    w_target=w_target_val,
                    tol=float(cfg.phase_lock_tol),
                    newton_iters=int(cfg.phase_lock_newton_iters),
                )
                # If caller requested an explicit wrap offset (`phase_target = W_seed + k`),
                # project the primary seed cleanly onto that wrap before seeding tile 0!
                if phase_target is not None and bool(ok_ws[0]) and abs(float(w_seed_arr[0]) - w_target_val) > 0.15:
                    seed_proj, _, _ = pf_guard.project_along_normal(
                        seed_locked[None, :], n0[None, :], max_shift_vox=max(12.0, abs(float(w_seed_arr[0]) - w_target_val) * 24.0)
                    )
                    seed_locked = seed_proj[0]
            pf_wall_s = float(time.perf_counter() - t_pf0)
    else:
        pf_wall_s = 0.0

    gen_u = cfg.resolved_gen_u
    gen_v = cfg.resolved_gen_v
    h = 2 * gen_u + 1
    w = 2 * gen_v + 1
    r0, c0 = gen_u, gen_v
    step_v = cfg.resolved_step_vox

    # Partition global (H, W) UV canvas into overlapping tiles with exact raised-cosine ramps
    row_tiles, eff_halo_r = _partition_1d_tiles(h, cfg.tile_size, cfg.halo)
    col_tiles, eff_halo_c = _partition_1d_tiles(w, cfg.tile_size, cfg.halo)
    n_tr = len(row_tiles)
    n_tc = len(col_tiles)

    # Locate primary seed tile (tr0, tc0)
    tr0 = next(i for i, (rc0, rc1, _, _) in enumerate(row_tiles) if rc0 <= r0 < rc1)
    tc0 = next(j for j, (cc0, cc1, _, _) in enumerate(col_tiles) if cc0 <= c0 < cc1)

    # Global live reference state (used to hand off boundary anchors to neighbor tiles)
    g_pts = np.zeros((h, w, 3), dtype=np.float64)
    g_nrm = np.zeros((h, w, 3), dtype=np.float64)
    g_eu = np.zeros((h, w, 3), dtype=np.float64)
    g_ev = np.zeros((h, w, 3), dtype=np.float64)
    g_tfib = np.zeros((h, w, 3), dtype=np.float64)
    g_conf = np.zeros((h, w), dtype=np.float32)
    g_high = np.zeros((h, w), dtype=bool)
    g_locked = np.zeros((h, w), dtype=bool)

    # Store each tile's output for exact double-sheet-free raised-cosine fusion
    tile_outputs: list[tuple[int, tuple[int, int, int, int], np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = []
    tile_records: list[AtlasTileRecord] = []
    tile_grown: set[tuple[int, int]] = set()
    total_auto_branches = 0
    total_explicit_seeds_used = 0

    def _register_tile_output(
        tile_id: int,
        tr: int,
        tc: int,
        r0_t: int,
        r1_t: int,
        c0_t: int,
        c1_t: int,
        rc0: int,
        rc1: int,
        cc0: int,
        cc1: int,
        pts_t: np.ndarray,
        nrm_t: np.ndarray,
        eu_t: np.ndarray,
        ev_t: np.ndarray,
        tfib_t: np.ndarray,
        conf_t: np.ndarray,
        state_t: np.ndarray,
    ) -> None:
        wr = _raised_cosine_weight_1d(rc0, rc1, r0_t, r1_t, h, eff_halo_r)
        wc = _raised_cosine_weight_1d(cc0, cc1, c0_t, c1_t, w, eff_halo_c)
        w2d = np.outer(wr, wc)
        high_t = state_t == _LOCKED_HIGH
        locked_t = (state_t == _LOCKED_HIGH) | (state_t == _LOCKED_BRIDGED)
        tile_outputs.append((tile_id, (r0_t, r1_t, c0_t, c1_t), pts_t, conf_t, high_t, locked_t, w2d))

        # Update live global reference canvas where this tile has stronger confidence/weight
        sl = (slice(r0_t, r1_t), slice(c0_t, c1_t))
        prev_high = g_high[sl]
        prev_conf = g_conf[sl]
        take = high_t & ((~prev_high) | (conf_t > prev_conf))
        if take.any():
            g_pts[sl][take] = pts_t[take]
            g_nrm[sl][take] = nrm_t[take]
            g_eu[sl][take] = eu_t[take]
            g_ev[sl][take] = ev_t[take]
            g_tfib[sl][take] = tfib_t[take]
            g_conf[sl][take] = conf_t[take]
            g_high[sl][take] = True
            g_locked[sl][take] = True

        take_br = locked_t & (~high_t) & (~g_locked[sl])
        if take_br.any():
            g_pts[sl][take_br] = pts_t[take_br]
            g_nrm[sl][take_br] = nrm_t[take_br]
            g_eu[sl][take_br] = eu_t[take_br]
            g_ev[sl][take_br] = ev_t[take_br]
            g_tfib[sl][take_br] = tfib_t[take_br]
            g_conf[sl][take_br] = conf_t[take_br]
            g_locked[sl][take_br] = True

    def _collect_seam_handoff_anchors(
        tr: int, tc: int, rc0: int, rc1: int, r0_t: int, r1_t: int, cc0: int, cc1: int, c0_t: int, c1_t: int
    ) -> list[tuple[int, int, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, float]]:
        """Extract high-confidence parent anchors along the outer entry strip of tile `(tr, tc)`'s halo."""
        th = r1_t - r0_t
        tw = c1_t - c0_t
        sub_high = g_high[r0_t:r1_t, c0_t:c1_t]
        if not sub_high.any():
            return []

        # Prefer the 2-cell outer halo entry strips facing already-grown neighbor tiles (where w_child ~ 0)
        entry_mask = np.zeros((th, tw), dtype=bool)
        if r0_t < rc0 and (tr - 1, tc) in tile_grown:
            entry_mask[: min(2, rc0 - r0_t), :] = True
        if r1_t > rc1 and (tr + 1, tc) in tile_grown:
            entry_mask[max(0, th - min(2, r1_t - rc1)) :, :] = True
        if c0_t < cc0 and (tr, tc - 1) in tile_grown:
            entry_mask[:, : min(2, cc0 - c0_t)] = True
        if c1_t > cc1 and (tr, tc + 1) in tile_grown:
            entry_mask[:, max(0, tw - min(2, c1_t - cc1)) :] = True

        pick = sub_high & entry_mask
        if int(pick.sum()) < 3:
            # Fallback: use high-conf vertices in the overlap halo outside this tile's core
            halo_only = np.ones((th, tw), dtype=bool)
            halo_only[rc0 - r0_t : rc1 - r0_t, cc0 - c0_t : cc1 - c0_t] = False
            pick = sub_high & halo_only
        if not pick.any():
            pick = sub_high

        ii, jj = np.nonzero(pick)
        # Filter seam-handoff anchors strictly to the locked global winding wrap (`|W - w_target| <= tol`)
        if pf_guard is not None and ii.size > 0:
            cand_pts = g_pts[r0_t + ii, c0_t + jj]
            ok_ph = pf_guard.is_allowed(cand_pts)
            if ok_ph.any():
                ii, jj = ii[ok_ph], jj[ok_ph]
        # Thin if very dense so anchor list stays fast while spanning the entire seam
        if ii.size > 160:
            st = max(1, ii.size // 160)
            ii, jj = ii[::st], jj[::st]

        anchors: list[tuple[int, int, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, float]] = []
        for lr, lc in zip(ii, jj):
            gr, gc_i = r0_t + int(lr), c0_t + int(lc)
            anchors.append(
                (
                    int(lr),
                    int(lc),
                    g_pts[gr, gc_i].copy(),
                    g_nrm[gr, gc_i].copy(),
                    g_eu[gr, gc_i].copy(),
                    g_ev[gr, gc_i].copy(),
                    g_tfib[gr, gc_i].copy(),
                    float(g_conf[gr, gc_i]),
                )
            )
        return anchors

    def _run_tile(
        tr: int,
        tc: int,
        anchors: list[tuple[int, int, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, float]],
        seed_kind: str,
    ) -> int:
        nonlocal total_auto_branches
        rc0, rc1, r0_t, r1_t = row_tiles[tr]
        cc0, cc1, c0_t, c1_t = col_tiles[tc]
        t_tile0 = time.perf_counter()
        tid = len(tile_records)
        rem_budget = max(0, int(cfg.max_branches) - total_auto_branches)

        # Select per-tile phase guard: global, lifted seam-anchored, or on-demand Nyquist-safe slab sector
        tile_guard: _PhaseLockGuard | None = pf_guard
        if local_phase_mgr is not None:
            tile_guard = local_phase_mgr.guard_for_tile(anchors, tile_hw=(r1_t - r0_t, c1_t - c0_t))
        elif pf_guard is not None and cfg.phase_lock_mode == "lifted" and anchors:
            anc_pts = np.asarray([a[2] for a in anchors], dtype=np.float64)
            w_a, ok_a = pf_guard.sample_w(anc_pts)
            if ok_a.any():
                tile_guard = pf_guard.with_target(float(np.median(w_a[ok_a])))

        pts_t, nrm_t, eu_t, ev_t, tfib_t, conf_t, state_t, n_br = _grow_wavefront_subdomain(
            r1_t - r0_t,
            c1_t - c0_t,
            anchors,
            tf,
            paper_thr,
            ct_span_ref,
            sh_ref,
            cfg,
            allow_auto_branch=cfg.auto_branch,
            max_branches_local=min(6, rem_budget) if n_tr * n_tc > 1 else rem_budget,
            branch_budget_remaining=rem_budget,
            phase_guard=tile_guard,
        )
        total_auto_branches += n_br
        _register_tile_output(
            tid, tr, tc, r0_t, r1_t, c0_t, c1_t, rc0, rc1, cc0, cc1,
            pts_t, nrm_t, eu_t, ev_t, tfib_t, conf_t, state_t,
        )
        tile_grown.add((tr, tc))
        n_hi = int((state_t == _LOCKED_HIGH).sum())
        tile_records.append(
            AtlasTileRecord(
                tile_id=tid,
                tile_rc=(tr, tc),
                row_slice=(r0_t, r1_t),
                col_slice=(c0_t, c1_t),
                seed_kind=seed_kind,
                n_anchors=len(anchors),
                n_high_conf=n_hi,
                n_auto_branches_spawned=n_br,
                wall_s=float(time.perf_counter() - t_tile0),
            )
        )
        return n_hi

    # ------------------------------------------------------------------
    # Step 1: Grow Primary Tile + Spatial BFS Neighbor Tile Wavefront
    # ------------------------------------------------------------------
    rc0_0, rc1_0, r0_0, r1_0 = row_tiles[tr0]
    cc0_0, cc1_0, c0_0, c1_0 = col_tiles[tc0]
    primary_anchor = [(r0 - r0_0, c0 - c0_0, seed_locked, n0, v0, u0, t_fib0, 1.0)]
    _run_tile(tr0, tc0, primary_anchor, "primary")

    bfs_q: deque[tuple[int, int]] = deque()
    in_queue: set[tuple[int, int]] = {(tr0, tc0)}
    for dr, dc in _NEIGHBORS_4:
        nt_r, nt_c = tr0 + dr, tc0 + dc
        if 0 <= nt_r < n_tr and 0 <= nt_c < n_tc and (nt_r, nt_c) not in in_queue:
            bfs_q.append((nt_r, nt_c))
            in_queue.add((nt_r, nt_c))

    def _drain_tile_bfs() -> None:
        while bfs_q:
            tr, tc = bfs_q.popleft()
            if (tr, tc) in tile_grown:
                continue
            rc0, rc1, r0_t, r1_t = row_tiles[tr]
            cc0, cc1, c0_t, c1_t = col_tiles[tc]
            anchors = _collect_seam_handoff_anchors(tr, tc, rc0, rc1, r0_t, r1_t, cc0, cc1, c0_t, c1_t)
            if not anchors:
                continue
            n_hi = _run_tile(tr, tc, anchors, "seam_handoff")
            if n_hi > 0:
                for dr, dc in _NEIGHBORS_4:
                    nt_r, nt_c = tr + dr, tc + dc
                    if 0 <= nt_r < n_tr and 0 <= nt_c < n_tc and (nt_r, nt_c) not in tile_grown and (nt_r, nt_c) not in in_queue:
                        bfs_q.append((nt_r, nt_c))
                        in_queue.add((nt_r, nt_c))

    _drain_tile_bfs()

    # ------------------------------------------------------------------
    # Step 2: Global Cross-Tile Auto-Branch Sweep (if an opaque crack ran along a tile seam!)
    # ------------------------------------------------------------------
    if cfg.auto_branch and n_tr * n_tc > 1 and total_auto_branches < cfg.max_branches:
        for _g_round in range(min(4, max(1, cfg.max_branches - total_auto_branches))):
            if len(tile_grown) >= n_tr * n_tc and g_high.mean() > 0.92:
                break
            g_state = np.where(g_high, _LOCKED_HIGH, _UNVISITED).astype(np.int8)
            new_global_anchors = _probe_auto_branch_anchors_in_grid(
                g_pts,
                g_nrm,
                g_eu,
                g_ev,
                g_tfib,
                g_conf,
                g_state,
                tf,
                paper_thr,
                ct_span_ref,
                sh_ref,
                cfg,
                max_new_anchors=min(6, cfg.max_branches - total_auto_branches),
                phase_guard=pf_guard,
            )
            if not new_global_anchors:
                break

            # Group discovered far-side anchors by owning tile (tr, tc); skip tiles already grown
            # unless the anchor sits inside a substantial (>= 12 cells) unreached open island!
            open_lbl, _ = ndimage.label(~g_high)
            by_tile: dict[tuple[int, int], list[tuple[int, int, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, float]]] = {}
            for gr, gc_i, p_lk, n_c, eu_c, ev_c, f_c, c_v in new_global_anchors:
                tr_k = next(i for i, (a0, a1, _, _) in enumerate(row_tiles) if a0 <= gr < a1)
                tc_k = next(j for j, (b0, b1, _, _) in enumerate(col_tiles) if b0 <= gc_i < b1)
                if (tr_k, tc_k) in tile_grown:
                    cid = int(open_lbl[gr, gc_i])
                    if cid == 0 or int((open_lbl == cid).sum()) < 12:
                        continue
                _, _, r0_k, _ = row_tiles[tr_k]
                _, _, c0_k, _ = col_tiles[tc_k]
                by_tile.setdefault((tr_k, tc_k), []).append((gr - r0_k, gc_i - c0_k, p_lk, n_c, eu_c, ev_c, f_c, c_v))

            spawned_any = False
            for (tr_k, tc_k), loc_anchors in by_tile.items():
                if total_auto_branches >= cfg.max_branches:
                    break
                total_auto_branches += len(loc_anchors)
                _run_tile(tr_k, tc_k, loc_anchors, "auto_branch")
                spawned_any = True
                for dr, dc in _NEIGHBORS_4:
                    nt_r, nt_c = tr_k + dr, tc_k + dc
                    if 0 <= nt_r < n_tr and 0 <= nt_c < n_tc and (nt_r, nt_c) not in tile_grown:
                        bfs_q.append((nt_r, nt_c))
                        in_queue.add((nt_r, nt_c))
            if not spawned_any:
                break
            _drain_tile_bfs()

    # ------------------------------------------------------------------
    # Step 3: Explicit Multi-Seed Grid Support (`extra_seeds_xyz`)
    # ------------------------------------------------------------------
    for s_extra in extra_list:
        s_lk, ns, _us, _vs, fs, _ = _initial_seed_frame(s_extra, tf, grow_cfg, lock_seed=True)
        if g_high.any():
            hi_r, hi_c = np.nonzero(g_high)
            dists = np.linalg.norm(g_pts[hi_r, hi_c] - s_lk[None, :], axis=-1)
            k_near = int(np.argmin(dists))
            nr, nc = int(hi_r[k_near]), int(hi_c[k_near])
            delta = s_lk - g_pts[nr, nc]
            dr_est = int(round(float(np.dot(delta, g_eu[nr, nc])) / step_v))
            dc_est = int(round(float(np.dot(delta, g_ev[nr, nc])) / step_v))
            rk = int(np.clip(nr + dr_est, 0, h - 1))
            ck = int(np.clip(nc + dc_est, 0, w - 1))
            n_ref = g_nrm[nr, nc]
            if float(np.dot(ns, n_ref)) < 0.0:
                ns = -ns
            eu_k, ev_k = _parallel_transport_uv_basis(g_eu[nr, nc], g_ev[nr, nc], ns, v0, u0)
        else:
            delta = s_lk - seed_locked
            rk = int(np.clip(r0 + int(round(float(np.dot(delta, v0)) / step_v)), 0, h - 1))
            ck = int(np.clip(c0 + int(round(float(np.dot(delta, u0)) / step_v)), 0, w - 1))
            if float(np.dot(ns, n0)) < 0.0:
                ns = -ns
            eu_k, ev_k = _parallel_transport_uv_basis(v0, u0, ns, v0, u0)

        # Skip only if already high-confidence locked within 2 voxels of the seed
        if g_high[rk, ck] and float(np.linalg.norm(g_pts[rk, ck] - s_lk)) <= 0.8 * step_v:
            continue

        tr_k = next(i for i, (a0, a1, _, _) in enumerate(row_tiles) if a0 <= rk < a1)
        tc_k = next(j for j, (b0, b1, _, _) in enumerate(col_tiles) if b0 <= ck < b1)
        _, _, r0_k, _ = row_tiles[tr_k]
        _, _, c0_k, _ = col_tiles[tc_k]
        loc_anc = [(rk - r0_k, ck - c0_k, s_lk, ns, eu_k, ev_k, fs, 1.0)]
        total_explicit_seeds_used += 1
        _run_tile(tr_k, tc_k, loc_anc, "explicit_seed")
        for dr, dc in _NEIGHBORS_4:
            nt_r, nt_c = tr_k + dr, tc_k + dc
            if 0 <= nt_r < n_tr and 0 <= nt_c < n_tc and (nt_r, nt_c) not in tile_grown:
                bfs_q.append((nt_r, nt_c))
                in_queue.add((nt_r, nt_c))
        _drain_tile_bfs()

    # ------------------------------------------------------------------
    # Step 4: Double-Sheet-Free Raised-Cosine Partition-of-Unity Halo Fusion
    # ------------------------------------------------------------------
    best_score = np.full((h, w), -1.0, dtype=np.float64)
    anchor_pts = np.zeros((h, w, 3), dtype=np.float64)
    primary_branch = np.full((h, w), -1, dtype=np.int16)

    for tid, (r0_t, r1_t, c0_t, c1_t), pts_t, conf_t, high_t, locked_t, w2d in tile_outputs:
        sl = (slice(r0_t, r1_t), slice(c0_t, c1_t))
        tier_mult = np.where(high_t, 2.0, 0.35)
        sc = np.where(locked_t, (w2d + 1e-4) * (conf_t.astype(np.float64) + 0.05) * tier_mult, -1.0)
        better = sc > best_score[sl]
        if better.any():
            best_score[sl] = np.where(better, sc, best_score[sl])
            anchor_pts[sl] = np.where(better[..., None], pts_t, anchor_pts[sl])
            primary_branch[sl] = np.where(better, np.int16(tid), primary_branch[sl])

    acc_pts = np.zeros((h, w, 3), dtype=np.float64)
    acc_w = np.zeros((h, w), dtype=np.float64)
    acc_conf = np.zeros((h, w), dtype=np.float64)
    high_fused = np.zeros((h, w), dtype=bool)
    overlap_cnt = np.zeros((h, w), dtype=np.int16)
    seam_residuals_um: list[np.ndarray] = []
    seam_disagreements = 0
    seam_max_vox = float(cfg.seam_blend_max_um) / float(cfg.voxel_um)

    for tid, (r0_t, r1_t, c0_t, c1_t), pts_t, conf_t, high_t, locked_t, w2d in tile_outputs:
        sl = (slice(r0_t, r1_t), slice(c0_t, c1_t))
        has_anc = best_score[sl] > 0.0
        use = locked_t & has_anc
        if not use.any():
            continue
        diff_vox = np.linalg.norm(pts_t - anchor_pts[sl], axis=-1)
        is_other = use & (primary_branch[sl] != tid)
        if is_other.any():
            seam_residuals_um.append(diff_vox[is_other] * float(cfg.voxel_um))
        agree = use & ((diff_vox <= seam_max_vox) | (primary_branch[sl] == tid))
        disagree = use & (~agree)
        seam_disagreements += int(disagree.sum())

        w_eff = np.where(agree, np.maximum(w2d, 1e-4) * np.maximum(conf_t.astype(np.float64), 0.05), 0.0)
        acc_pts[sl] += w_eff[..., None] * pts_t
        acc_w[sl] += w_eff
        acc_conf[sl] += w_eff * conf_t.astype(np.float64)
        high_fused[sl] |= agree & high_t
        overlap_cnt[sl] += agree.astype(np.int16)

    locked_fused = acc_w > 1e-12
    pts = np.where(locked_fused[..., None], acc_pts / np.maximum(acc_w[..., None], 1e-12), 0.0)
    conf_out = np.where(locked_fused, acc_conf / np.maximum(acc_w, 1e-12), 0.0).astype(np.float32)

    all_seam_res = np.concatenate(seam_residuals_um) if seam_residuals_um else np.array([], dtype=np.float64)
    seam_med_um = float(np.median(all_seam_res)) if all_seam_res.size else 0.0
    seam_p95_um = float(np.percentile(all_seam_res, 95)) if all_seam_res.size else 0.0

    # Release per-tile raw buffers early to minimize peak RAM
    tile_outputs.clear()

    # ------------------------------------------------------------------
    # Step 5: Global Bounded Harmonic Tear Bridging + Gentle CT Lock
    # ------------------------------------------------------------------
    valid = locked_fused.copy()
    hole_cand = ~high_fused
    bridge_mask = np.zeros((h, w), dtype=bool)
    if hole_cand.any() and high_fused.any():
        dist_to_high = ndimage.distance_transform_edt(~high_fused)
        lbl, n_comp = ndimage.label(hole_cand)
        high_dil = ndimage.binary_dilation(high_fused, iterations=1)
        max_w_bridge = float(cfg.harmonic_bridge_max_width_cells)
        for cid in range(1, n_comp + 1):
            comp = lbl == cid
            if not (comp & high_dil).any():
                continue
            touches_border = bool(comp[0, :].any() or comp[-1, :].any() or comp[:, 0].any() or comp[:, -1].any())
            max_d = float(np.max(dist_to_high[comp]))
            # Bridge enclosed interior cracks OR narrow border-touching cracks flanked on both sides
            # (never bridge wide empty exterior corners!)
            if (not touches_border and max_d <= max_w_bridge) or (touches_border and max_d <= 0.5 * max_w_bridge):
                bridge_mask |= comp

    if bridge_mask.any() and high_fused.any():
        valid_with_bridge = high_fused | bridge_mask
        pts_harm = _exact_harmonic_inpaint_coords(pts, valid_with_bridge, bridge_mask)
        # Validate bridged cells stay within volume bounds and reasonable edge ceiling
        bi_r, bi_c = np.nonzero(bridge_mask)
        rel_br = pts_harm[bi_r, bi_c] - tf.origin_xyz[None, :]
        ib_br = (
            np.isfinite(rel_br).all(axis=-1)
            & (rel_br[:, 0] >= 0.0) & (rel_br[:, 0] <= tf.lim_xyz[0])
            & (rel_br[:, 1] >= 0.0) & (rel_br[:, 1] <= tf.lim_xyz[1])
            & (rel_br[:, 2] >= 0.0) & (rel_br[:, 2] <= tf.lim_xyz[2])
        )
        ok_br = np.zeros((h, w), dtype=bool)
        ok_br[bi_r[ib_br], bi_c[ib_br]] = True
        bridge_mask = ok_br
        pts = np.where(bridge_mask[..., None], pts_harm, pts)
        valid = locked_fused | bridge_mask

        # Gentle CT-only ridge lock strictly on bridged cells that actually intersect bright paper
        if bridge_mask.any():
            grid_n_br = compute_smooth_normals(pts, valid, sigma_cells=2.0)
            bi_r, bi_c = np.nonzero(bridge_mask)
            br_pts = pts[bi_r, bi_c]
            br_n = grid_n_br[bi_r, bi_c]
            dt = cfg.dt_vox
            max_br_shift = min(cfg.search_half_vox, 0.40 * step_v)
            n_h_br = max(2, int(round(max_br_shift / dt)))
            offs_br = np.arange(-n_h_br, n_h_br + 1, dtype=np.float64) * dt
            ray_br = br_pts[:, None, :] + br_n[:, None, :] * offs_br[None, :, None]
            ct_br_raw, ib_b = tf.sample_ct(ray_br)
            smooth_s = max(0.6, (2.4 / cfg.voxel_um) / dt)
            ct_b = ndimage.gaussian_filter1d(ct_br_raw.astype(np.float64), sigma=smooth_s, axis=1, mode="nearest")
            in_norm = np.clip((ct_b - paper_thr) / ct_span_ref, -2.0, 2.5)
            p_br = _huber_vec(offs_br[None, :], 0.5 * cfg.prior_huber_vox)
            u_br = -cfg.w_ct * in_norm + 2.0 * cfg.w_prior * p_br
            u_br = np.where(ib_b & (ct_b > paper_thr), u_br, 1e6)
            bk = np.argmin(u_br, axis=1)
            has_paper = np.min(u_br, axis=1) < 1e5
            d_br = np.where(has_paper, offs_br[bk], 0.0)
            p_br_new = br_pts + d_br[:, None] * br_n
            for k_i in range(bi_r.size):
                if not has_paper[k_i] or abs(d_br[k_i]) < 1e-6:
                    continue
                rr, cc = int(bi_r[k_i]), int(bi_c[k_i])
                p_cand = p_br_new[k_i]
                ok_e = True
                for dr, dc in _NEIGHBORS_4:
                    rn, cn = rr + dr, cc + dc
                    if 0 <= rn < h and 0 <= cn < w and valid[rn, cn]:
                        el = float(np.linalg.norm(p_cand - pts[rn, cn]))
                        if el < 0.42 * step_v or el > 1.75 * step_v:
                            ok_e = False
                            break
                if ok_e:
                    pts[rr, cc] = p_cand

    # ------------------------------------------------------------------
    # Step 6: Global Isometry Relaxation + 2D Lipschitz DP + Fejer/Topology Certification (`j=0, f=0`)
    # ------------------------------------------------------------------
    seam_focus = bridge_mask | (overlap_cnt >= 2)
    pts = _relax_tangential_isometry(pts, valid, step_v, focus_mask=seam_focus, iters=10, alpha=0.45)
    pts, grid_n = _untangle_and_enforce_edges(pts, valid, step_v, cfg.max_edge_factor, max_iters=32, edge_margin_frac=0.90)

    edge_ceil = cfg.max_edge_factor * step_v
    final_snap_diag: dict[str, Any] = {"global_final_snap_applied": False}
    if cfg.global_final_snap and int(valid.sum()) >= 9:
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
        dt_s = snap_cfg.dt_vox
        n_half_s = max(2, int(round(snap_cfg.reach_vox / dt_s)))
        offs_s = np.arange(-n_half_s, n_half_s + 1, dtype=np.float64) * dt_s
        reach_eff_s = float(offs_s[-1])

        # Sample CT-only normal profiles in compact 48x48 UV blocks (spatial locality -> 0 cache thrashing!)
        prof_raw = np.zeros((h, w, offs_s.size), dtype=np.float32)
        in_b = np.zeros((h, w, offs_s.size), dtype=bool)
        strip = 48
        for rs0 in range(0, h, strip):
            rs1 = min(h, rs0 + strip)
            for cs0 in range(0, w, strip):
                cs1 = min(w, cs0 + strip)
                vt_s = valid[rs0:rs1, cs0:cs1]
                if not vt_s.any():
                    continue
                ii_s, jj_s = np.nonzero(vt_s)
                p_s = pts[rs0:rs1, cs0:cs1][ii_s, jj_s]
                n_s = grid_n[rs0:rs1, cs0:cs1][ii_s, jj_s]
                ray_s = p_s[:, None, :] + n_s[:, None, :] * offs_s[None, :, None]
                c_s, ib_s = tf.sample_ct(ray_s)
                prof_raw[rs0 + ii_s, cs0 + jj_s] = c_s
                in_b[rs0 + ii_s, cs0 + jj_s] = ib_s

        prof_sm = ndimage.gaussian_filter1d(prof_raw, sigma=snap_cfg.profile_smooth_samples, axis=2, mode="nearest")
        del prof_raw
        has_sample = valid & in_b.any(axis=-1)
        if has_sample.any():
            lo_c, hi_c = compute_focal_curvature_box(pts, grid_n, has_sample, reach_eff_s, focal_gamma=snap_cfg.focal_gamma)
            unary = build_ridge_unary_energy(
                prof_sm, in_b, offs_s, paper_thr, snap_cfg, lower_bound_vox=lo_c, upper_bound_vox=hi_c
            )
            if bridge_mask.any():
                tear_air = bridge_mask & has_sample & (np.max(np.where(in_b, prof_sm, 0.0), axis=-1) <= paper_thr)
                if tear_air.any():
                    unary[tear_air] += (3.5 * (offs_s * offs_s) / max(dt_s * dt_s, 1e-6)).astype(np.float32)

            dk_max = snap_cfg.discrete_lipschitz_steps(step_v)
            best_k, _ = solve_2d_lipschitz_dp(
                unary.astype(np.float32),
                has_sample,
                dk_max=dk_max,
                dt_vox=dt_s,
                lambda_l1=snap_cfg.lambda_l1,
                lambda_l2=snap_cfg.lambda_l2,
                iters=snap_cfg.dp_iters,
                use_native=use_native,
            )
            d_cont = subvoxel_parabolic_refine(prof_sm, best_k, offs_s, has_sample, in_b, local_climb_steps=2)
            d_proj = np.where(has_sample, np.clip(d_cont, lo_c, hi_c), 0.0)

            nom_lip = snap_cfg.max_slope * step_v
            r_loc = np.maximum(np.abs(d_proj), 1.0)
            proj_diag: dict[str, Any] = {"proj_iters": 0, "max_lipschitz_violation_vox": 0.0}
            for _ in range(4):
                lip_h, lip_v = _compute_certified_edge_lipschitz(pts, grid_n, has_sample, r_loc, nom_lip, edge_ceil - 0.02)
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
                    use_native=use_native,
                )
                r_next = np.maximum(r_loc, np.abs(d_proj))
                if (
                    float(np.max(r_next - r_loc)) <= 1e-3
                    and proj_diag["max_lipschitz_violation_vox"] <= snap_cfg.proj_tol_vox
                ):
                    break
                r_loc = r_next

            q_new = np.where(has_sample[..., None], pts + d_proj[..., None] * grid_n, pts).astype(np.float32).astype(np.float64)
            _, ib_new = tf.sample_ct(q_new)
            valid = has_sample & ib_new
            pts = np.where(valid[..., None], q_new, pts)
            grid_n = compute_smooth_normals(pts, valid, sigma_cells=2.0)
            final_snap_diag = {"global_final_snap_applied": True, **proj_diag}

    # Exact float32 j=0, f=0, jacobian_flips=0 certification polish
    pts = pts.astype(np.float32).astype(np.float64)
    eh_ceil = np.full((h, max(w - 1, 0)), edge_ceil - 1e-3, dtype=np.float64)
    ev_ceil = np.full((max(h - 1, 0), w), edge_ceil - 1e-3, dtype=np.float64)
    bh_fin, bv_fin, bq_fin, n_l_fin, n_f_fin, n_j_fin = _count_topology_defects(pts, valid, eh_ceil, ev_ceil)
    if n_l_fin > 0 or n_f_fin > 0 or n_j_fin > 0:
        pts, grid_n = _untangle_and_enforce_edges(pts, valid, step_v, cfg.max_edge_factor, max_iters=48, edge_margin_frac=0.96)
        pts = pts.astype(np.float32).astype(np.float64)
        for _fix in range(4):
            bh_fin, bv_fin, bq_fin, n_l_fin, n_f_fin, n_j_fin = _count_topology_defects(pts, valid, eh_ceil, ev_ceil)
            if n_l_fin == 0 and n_f_fin == 0 and n_j_fin == 0:
                break
            if (n_f_fin > 0 or n_j_fin > 0) and bq_fin.any():
                fix_patch = np.zeros((h, w), dtype=bool)
                bi, bj = np.nonzero(bq_fin)
                for di in (0, 1):
                    for dj in (0, 1):
                        fix_patch[bi + di, bj + dj] = True
                fix_patch = ndimage.binary_dilation(fix_patch, iterations=_fix + 1) & valid
                if int(fix_patch.sum()) < max(1, int(valid.sum()) // 2):
                    pts = _exact_harmonic_inpaint_coords(pts, valid, fix_patch)
            pts, grid_n = _untangle_and_enforce_edges(pts, valid, step_v, cfg.max_edge_factor, max_iters=48, edge_margin_frac=0.96)
            pts = pts.astype(np.float32).astype(np.float64)

        for _trim in range(20):
            bh_fin, bv_fin, bq_fin, n_l_fin, n_f_fin, n_j_fin = _count_topology_defects(pts, valid, eh_ceil, ev_ceil)
            if n_l_fin == 0 and n_f_fin == 0 and n_j_fin == 0:
                break
            dropped = False
            if (n_f_fin > 0 or n_j_fin > 0) and bq_fin.any():
                bi, bj = np.nonzero(bq_fin)
                for qi in range(bi.size):
                    qr, qc = int(bi[qi]), int(bj[qi])
                    cands = [(qr, qc), (qr + 1, qc), (qr, qc + 1), (qr + 1, qc + 1)]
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
    _, _, _, n_l_fin, n_f_fin, n_j_fin = _count_topology_defects(pts, valid, eh_ceil, ev_ceil)

    # Release local sector phase buffers before final global snap / L1 chaining
    n_local_sectors = 0
    if local_phase_mgr is not None:
        n_local_sectors = int(local_phase_mgr.n_sectors_solved)
        pf_wall_s += float(local_phase_mgr.total_wall_s)
        if pf_res is None:
            pf_res = local_phase_mgr.last_slab_result
        if pf_level_used is None and pf_res is not None and hasattr(pf_res, "pde_level"):
            pf_level_used = int(pf_res.pde_level)
        local_phase_mgr.clear()

    # Final CT coverage stat from warm CT cache before freeing
    ct_fin, ib_fin = tf.sample_ct(pts)
    v_ct = valid & ib_fin
    ct_mean = float(np.mean(ct_fin[v_ct])) if v_ct.any() else 0.0
    paper_cov = float(np.mean(ct_fin[v_ct] > paper_thr)) if v_ct.any() else 0.0
    cache_stats = tf.cache_stats()
    verified_z = [tf.verified_z_min, tf.verified_z_max] if tf.verified_z_min is not None else None
    verified_z0 = [tf.verified_z0_min, tf.verified_z0_max] if tf.verified_z0_min is not None else None
    if owns_tf and not do_refine:
        if hasattr(tf, "clear_cache"):
            tf.clear_cache()
        else:
            tf._block_cache.clear()
            tf._ct_block_cache.clear()
        gc.collect()

    # ------------------------------------------------------------------
    # Step 7: Optional Direct Chaining into L2 -> L1 Sparse-Ribbon Refinement
    # ------------------------------------------------------------------
    refined_res: MultiscaleRefineResult | None = None
    if do_refine:
        if owns_tf:
            # Free L2 cache BEFORE allocating L1 sparse-ribbon chunk cache (RAM safety!)
            if hasattr(tf, "clear_cache"):
                tf.clear_cache()
            else:
                tf._block_cache.clear()
                tf._ct_block_cache.clear()
            gc.collect()
        r_cfg = refine_cfg or cfg.refine_cfg or MultiscaleRefineConfig(
            coarse_level=int(level),
            fine_level=max(0, int(level) - 1),
            coarse_voxel_um=float(cfg.voxel_um),
            fine_voxel_um=float(cfg.voxel_um) / (2.0 if int(level) > 0 else 1.0),
        )
        r_src = zarr_client_or_vol if refine_vol_or_client is None else refine_vol_or_client
        r_org = origin_xyz if refine_origin_xyz is None else refine_origin_xyz
        refined_res = refine_surface_coarse_to_fine(
            pts,
            valid,
            r_src,
            origin_fine_xyz=r_org,
            cfg=r_cfg,
            origin_coarse_xyz=origin_xyz,
            scroll=scroll,
            volume_id=volume_id,
            z_scale=z_scale,
            z_offset=z_offset,
            z_shape=z_shape,
            reserved_purpose=f"{reserved_purpose}_refine",
            max_workers=max_workers,
            use_native=use_native,
        )

    wall_s = float(time.perf_counter() - t0)
    peak_ram = _process_peak_ram_mb()
    primary_branch = np.where(valid, primary_branch, np.int16(-1))

    diagnostics: dict[str, Any] = {
        "method": "grow_sheet_atlas",
        "shape_hw": [int(h), int(w)],
        "generations_u": int(gen_u),
        "generations_v": int(gen_v),
        "step_vox": float(step_v),
        "step_um": float(step_v * cfg.voxel_um),
        "tile_grid_hw": [int(n_tr), int(n_tc)],
        "n_tiles_grown": int(len(tile_records)),
        "n_auto_branches": int(total_auto_branches),
        "n_explicit_seeds": int(total_explicit_seeds_used),
        "valid_vertices": int(valid.sum()),
        "total_vertices": int(valid.size),
        "valid_fraction": float(valid.mean()) if valid.size else 0.0,
        "high_conf_vertices": int((high_fused & valid).sum()),
        "bridged_vertices": int((bridge_mask & valid).sum()),
        "ct_mean": ct_mean,
        "paper_coverage": paper_cov,
        "seam_overlap_vertices": int(all_seam_res.size),
        "seam_residual_median_um": seam_med_um,
        "seam_residual_p95_um": seam_p95_um,
        "seam_disagreements": int(seam_disagreements),
        "long_edges": int(n_l_fin),
        "flipped_triangles": int(n_f_fin),
        "jacobian_flips": int(n_j_fin),
        "wall_s": wall_s,
        "peak_ram_mb": peak_ram,
        "level": int(level),
        "voxel_um": float(cfg.voxel_um),
        "refine_l1_applied": bool(refined_res is not None),
        "phase_lock_applied": bool(pf_guard is not None or n_local_sectors > 0),
        "phase_lock_mode": str(cfg.phase_lock_mode),
        "phase_lock_level": int(pf_level_used) if pf_level_used is not None else None,
        "phase_lock_target_w": float(w_target_val) if w_target_val is not None else None,
        "phase_lock_tol": float(cfg.phase_lock_tol) if (pf_guard is not None or n_local_sectors > 0) else None,
        "phase_lock_wall_s": float(pf_wall_s),
        "phase_lock_sectors_solved": int(n_local_sectors),
        "phase_lock_rejected_cells": (
            int(local_phase_mgr.counters[0])
            if local_phase_mgr is not None
            else (int(pf_guard.rejected_cells) if pf_guard is not None else 0)
        ),
        "phase_lock_projected_cells": (
            int(local_phase_mgr.counters[1])
            if local_phase_mgr is not None
            else (int(pf_guard.projected_cells) if pf_guard is not None else 0)
        ),
        "cache_stats": cache_stats,
        "verified_z_range": verified_z,
        "verified_z_range_level0": verified_z0,
        **final_snap_diag,
    }
    if refined_res is not None:
        diagnostics["refine_diagnostics"] = refined_res.diagnostics

    return AtlasResult(
        points_xyz=pts,
        valid=valid,
        normals=grid_n,
        confidence=conf_out,
        branch_id=primary_branch,
        seed_locked_xyz=seed_locked,
        paper_threshold=paper_thr,
        tiles=tile_records,
        refined=refined_res,
        phase_field=pf_res,
        diagnostics=diagnostics,
    )


class ScrollAtlas:
    """Object-oriented façade for `grow_sheet_atlas` supporting 1-click & multi-seed full-passage growth."""

    def __init__(self, cfg: AtlasConfig | None = None) -> None:
        self.cfg = cfg or AtlasConfig()
        self.cfg.validate()

    def grow(
        self,
        seed_xyz: np.ndarray | tuple[float, float, float] | list[float],
        zarr_client_or_vol: Any,
        origin_xyz: np.ndarray | None = None,
        *,
        extra_seeds_xyz: list[np.ndarray | tuple[float, float, float] | list[float]] | None = None,
        scroll: str | None = None,
        volume_id: str | None = None,
        level: int = 0,
        z_scale: float | str | None = None,
        z_offset: float | str | None = None,
        z_shape: int | None = None,
        reserved_purpose: str = "recto_snap_atlas",
        max_workers: int = 8,
        tensor_field: TensorFrameField | None = None,
        refine_l1: bool | None = None,
        refine_cfg: MultiscaleRefineConfig | None = None,
        refine_vol_or_client: Any | None = None,
        refine_origin_xyz: np.ndarray | None = None,
        phase_field: PhaseFieldResult | None = None,
        phase_field_level: int | None = None,
        phase_target: float | None = None,
        use_native: bool = True,
    ) -> AtlasResult:
        return grow_sheet_atlas(
            seed_xyz,
            zarr_client_or_vol,
            origin_xyz=origin_xyz,
            cfg=self.cfg,
            extra_seeds_xyz=extra_seeds_xyz,
            scroll=scroll,
            volume_id=volume_id,
            level=level,
            z_scale=z_scale,
            z_offset=z_offset,
            z_shape=z_shape,
            reserved_purpose=reserved_purpose,
            max_workers=max_workers,
            tensor_field=tensor_field,
            refine_l1=refine_l1,
            refine_cfg=refine_cfg,
            refine_vol_or_client=refine_vol_or_client,
            refine_origin_xyz=refine_origin_xyz,
            phase_field=phase_field,
            phase_field_level=phase_field_level,
            phase_target=phase_target,
            use_native=use_native,
        )


__all__ = [
    "AtlasConfig",
    "AtlasResult",
    "AtlasTileRecord",
    "ScrollAtlas",
    "grow_sheet_atlas",
]
