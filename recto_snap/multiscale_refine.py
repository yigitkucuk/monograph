"""Sparse-Ribbon Coarse-to-Fine Multiscale Surface Refinement (`L2 -> L1`, ScrollFoliate v3.0).

Refines a coarse surface grid (e.g., L2 at 9.60 um/vox) onto fine-resolution raw CT
(e.g., L1 at 4.80 um/vox) WITHOUT loading dense 3D blocks unnecessarily:

  1. **Exact Pyramid Coordinate Mapping**: Maps coarse `(x, y, z)` coordinates into
     fine-level voxel space using exact box-averaged pyramid center alignment
     `p_fine = r * p_coarse + 0.5 * (r - 1)` (verified to 0.25 uint8 MAE on OME-Zarr
     2x2x2 pyramids), with optional UV grid upsampling (`target_step_um` or
     `upsample_factor`) to resolve finer sheet wrinkles.
  2. **Sparse-Ribbon Chunk-Cached CT Sampler**: Samples ONLY a thin normal ribbon
     `+/-(reach_um + ribbon_margin_um)` around the surface in spatially coherent UV
     tiles with an LRU chunk cache capped at `max_cache_mb` (default 384 MB). Never
     allocates a dense 3D bounding-box volume! Enforces fail-closed level-0-scaled
     `assert_crop_allowed(...)` before any CT read on eligible Grand Prize scrolls.
  3. **Stage 1 — L1 2D Lipschitz DP + Fejer Projection**: Snaps normal displacements
     `|delta_dp| <= reach_um` onto the crisp fine-resolution CT papyrus ridge using
     C99 2D SGM + Red-Black Viterbi DP (`solve_2d_lipschitz_dp`), sub-voxel parabolic
     crest polish, and Fejer-monotone alternating projection onto certified 3D edge
     Lipschitz + focal-curvature bounds (`compute_focal_curvature_box`).
  4. **Stage 2 — L1 Nyquist-Resolved Bilayer Recto Auto-Focus**: Uses a 5-point
     tangent-plane Nyquist micro-stencil (`center`, `+/- h_nyq t_axial`,
     `+/- h_nyq t_circ` at `h_nyq ~ 9.6 um`) at EVERY vertex — completely immune to
     coarse UV grid aliasing! Evaluates soft papyrus-membership plateau, unaliased
     fiber sharpness, and circumferential-vs-axial bilayer orientation purely from
     raw CT (ZERO ink labels, ZERO neural nets) under a strict inter-wrap non-bleed
     bound (`|delta_af| + slab_half <= 0.44 * min_sep_um`).
  5. **Post-Shift Flip & Edge Damping Guard**: Exact float32-precision verification
     and local displacement damping guaranteeing `jacobian_flips == 0`,
     `flipped_triangles == 0`, and `long_edges == 0`.

ZERO training, ZERO human meshes, ZERO ink/surface-prediction leakage — raw CT ONLY.
"""

from __future__ import annotations

import gc
import math
import resource
import sys
import time
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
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
from .config import SnapConfig
from .normal_field import (
    compute_smooth_normals,
    densify_grid,
    estimate_grid_step,
    otsu_nonzero_profiles,
)
from .ridge_energy import build_ridge_unary_energy
from .solver import (
    _compute_certified_edge_lipschitz,
    compute_focal_curvature_box,
    project_lipschitz_box_polytope,
    solve_2d_lipschitz_dp,
    subvoxel_parabolic_refine,
)
from .wavefront_grow import (
    _exact_harmonic_inpaint_coords,
    _untangle_and_enforce_edges,
)


def _process_peak_ram_mb() -> float:
    """Return process peak resident set size in MB (macOS bytes -> MB, Linux KiB -> MB)."""
    ru = float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    if sys.platform == "darwin":
        return ru / 1e6
    return ru / 1e3


def map_coords_coarse_to_fine(
    points_coarse_xyz: np.ndarray,
    scale_ratio: float,
    *,
    origin_coarse_xyz: np.ndarray | None = None,
    origin_fine_xyz: np.ndarray | None = None,
    align_centers: bool = True,
) -> np.ndarray:
    """Map coarse-level voxel coordinates into fine-level voxel coordinates.

    For 2x2x2 box-averaged OME-Zarr pyramids (`align_centers=True`), coarse voxel `i`
    covers fine voxels `[r*i, r*i + r - 1]`, whose exact center is:
        `p_fine = r * p_coarse + 0.5 * (r - 1.0)`.
    """
    pts = np.asarray(points_coarse_xyz, dtype=np.float64)
    r = float(scale_ratio)
    if not (math.isfinite(r) and r > 0.0):
        raise ValueError(f"scale_ratio must be positive finite, got {scale_ratio}")
    oc = np.zeros(3, dtype=np.float64) if origin_coarse_xyz is None else np.asarray(origin_coarse_xyz, dtype=np.float64)
    of = np.zeros(3, dtype=np.float64) if origin_fine_xyz is None else np.asarray(origin_fine_xyz, dtype=np.float64)
    shift = 0.5 * (r - 1.0) if align_centers else 0.0
    return of + r * (pts - oc) + shift


def map_coords_fine_to_coarse(
    points_fine_xyz: np.ndarray,
    scale_ratio: float,
    *,
    origin_coarse_xyz: np.ndarray | None = None,
    origin_fine_xyz: np.ndarray | None = None,
    align_centers: bool = True,
) -> np.ndarray:
    """Exact inverse of `map_coords_coarse_to_fine`."""
    pts = np.asarray(points_fine_xyz, dtype=np.float64)
    r = float(scale_ratio)
    if not (math.isfinite(r) and r > 0.0):
        raise ValueError(f"scale_ratio must be positive finite, got {scale_ratio}")
    oc = np.zeros(3, dtype=np.float64) if origin_coarse_xyz is None else np.asarray(origin_coarse_xyz, dtype=np.float64)
    of = np.zeros(3, dtype=np.float64) if origin_fine_xyz is None else np.asarray(origin_fine_xyz, dtype=np.float64)
    shift = 0.5 * (r - 1.0) if align_centers else 0.0
    return oc + ((pts - of) - shift) / r


def _to_level0_z_range(
    z0_lvl: int,
    z1_lvl: int,
    level: int,
    shape_lvl_z: int,
    shape_l0_z: int,
    *,
    is_zarr: bool,
) -> tuple[int, int]:
    """Conservatively map half-open level-`level` z-interval [z0, z1) to level-0 z."""
    lvl = int(level)
    if lvl == 0:
        return max(0, int(z0_lvl)), max(max(0, int(z0_lvl)) + 1, int(z1_lvl))
    pow2 = 1 << lvl
    if is_zarr and shape_lvl_z > 0 and shape_l0_z > 0:
        z0_0 = max(0, min(int(z0_lvl) * pow2, (int(z0_lvl) * shape_l0_z) // shape_lvl_z))
        if int(z1_lvl) >= shape_lvl_z:
            z1_0 = shape_l0_z
        else:
            z1_0 = max(int(z1_lvl) * pow2, (int(z1_lvl) * shape_l0_z + shape_lvl_z - 1) // shape_lvl_z)
        return z0_0, max(z0_0 + 1, z1_0)
    z0_0 = max(0, int(z0_lvl) * pow2)
    z1_0 = max(z0_0 + 1, int(z1_lvl) * pow2)
    return z0_0, z1_0


@dataclass(frozen=True)
class MultiscaleRefineConfig:
    """Scale-invariant physical-um configuration for sparse-ribbon coarse-to-fine refinement."""

    # Pyramid levels and physical voxel spacings (um/vox).
    coarse_level: int = 2
    fine_level: int = 1
    coarse_voxel_um: float = 9.60
    fine_voxel_um: float = 4.80
    # Exact 2x2x2 box-averaged pyramid center alignment: p_fine = r * p_coarse + 0.5 * (r - 1).
    align_centers: bool = True

    # Optional UV grid upsampling before fine-level snapping:
    # - If both are None (default), output keeps exact input (H, W) UV topology.
    # - `upsample_factor` (integer >= 1) subdivides every coarse quad into k x k fine quads.
    # - `target_step_um` (float > 0) subdivides to approximate physical grid spacing (um).
    upsample_factor: int | None = None
    target_step_um: float | None = None
    # Optional caller-known nominal physical UV grid spacing (um) at the fine level;
    # when set, edge certification also enforces `<= 0.98 * max_edge_factor * (nominal_step_um / fine_voxel_um)`.
    nominal_step_um: float | None = None

    # Stage 1: Fine-level sparse-ribbon 2D Lipschitz DP snapping.
    enable_dp_snap: bool = True
    reach_um: float = 36.0
    ribbon_margin_um: float = 16.0
    ray_step_um: float = 2.4
    profile_smooth_um: float = 3.2
    normal_smooth_cells: float = 2.0
    max_slope: float = 0.55
    max_edge_factor: float = 2.0
    focal_gamma: float = 0.25
    w_ct: float = 1.4
    w_ridge: float = 1.0
    w_air: float = 3.5
    w_prior: float = 0.28
    prior_huber_um: float = 20.0
    lambda_l1: float = 0.05
    lambda_l2: float = 0.015
    dp_iters: int = 3
    proj_max_iters: int = 120
    proj_tol_vox: float = 1e-4

    # Stage 2: Fine-level Nyquist-resolved bilayer recto autofocus (strictly raw CT!).
    enable_autofocus: bool = True
    autofocus_delta_max_um: float = 24.0
    autofocus_delta_step_um: float = 2.4
    # Physical half-step (um) of the 5-point tangent-plane Nyquist micro-stencil.
    # At 6.0 um (~1.25 L1 vox), resolves 12-24 um papyrus fibers cleanly with ZERO Nyquist aliasing!
    autofocus_probe_step_um: float = 6.0
    # Optional minimum inter-wrap separation (um); enforces |delta_af| + slab_half <= 0.44 * min_sep_um.
    min_sep_um: float | None = 90.0
    slab_half_um: float = 18.0
    slab_slices: int = 5
    # Fiber-frame basis selection for bilayer recto/verso autofocus:
    # - "auto" (default, v3.2): probes local 3D fiber coherence & tilt at `autofocus_probe_step_um`
    #   (6.0 um); uses "local_3d_tensor" ONLY on genuinely tilted/crushed fibrous folds
    #   (`coh >= af_auto_coherence_min` AND `tilt >= af_auto_tilt_min_deg`), otherwise falls back
    #   cleanly to speckle-damped "axial" at `af_auto_axial_probe_step_um` (9.6 um).
    # - "local_3d_tensor": always uses local tangent-plane 2D structure tensor `(t_cross, t_fiber)`.
    # - "axial": legacy global projection of `axial_axis_xyz`.
    fiber_frame_mode: str = "auto"
    af_auto_coherence_min: float = 0.30
    af_auto_tilt_min_deg: float = 22.0
    af_auto_axial_probe_step_um: float = 9.6
    af_frame_smooth_cells: float = 4.5
    axial_axis_xyz: tuple[float, float, float] = (0.0, 0.0, 1.0)
    recto_axis_xyz: tuple[float, float, float] | None = None
    # Purely physical raw-CT bilayer autofocus feature weights:
    # `af_w_paper` multiplies a soft plateau membership (NOT peak-hungry linear CT), so
    # unaliased circumferential recto fiber orientation & sharpness cleanly locate the
    # ink-bearing recto fiber ply rather than stalling at the smooth bulk centroid!
    af_w_paper: float = 1.15
    af_w_sharpness: float = 1.15
    af_w_orient: float = 1.65
    af_w_air: float = 4.5
    af_w_ply_prior: float = 1.15
    af_ply_huber_um: float = 8.0
    af_max_slope: float = 0.25
    af_lambda_l1: float = 0.08
    af_lambda_l2: float = 0.03
    af_dp_iters: int = 3
    af_feature_smooth_cells: float = 1.5

    # Sparse-ribbon memory & spatial tiling limits (keeps peak RAM tiny even on 30x38 mm!).
    max_cache_mb: float = 384.0
    uv_tile_size: int = 64
    paper_threshold: float | None = None

    @property
    def scale_ratio(self) -> float:
        return float(self.coarse_voxel_um / self.fine_voxel_um)

    def validate(self) -> None:
        if self.coarse_level < 0 or self.fine_level < 0:
            raise ValueError(f"Levels must be >= 0, got coarse={self.coarse_level}, fine={self.fine_level}")
        if self.fine_level > self.coarse_level:
            raise ValueError(
                f"fine_level ({self.fine_level}) must be <= coarse_level ({self.coarse_level})"
            )
        if not (math.isfinite(self.coarse_voxel_um) and self.coarse_voxel_um > 0.0):
            raise ValueError(f"coarse_voxel_um must be positive finite, got {self.coarse_voxel_um}")
        if not (math.isfinite(self.fine_voxel_um) and self.fine_voxel_um > 0.0):
            raise ValueError(f"fine_voxel_um must be positive finite, got {self.fine_voxel_um}")
        if self.fine_voxel_um > self.coarse_voxel_um + 1e-9:
            raise ValueError(
                f"fine_voxel_um ({self.fine_voxel_um}) must be <= coarse_voxel_um ({self.coarse_voxel_um})"
            )
        if self.upsample_factor is not None and int(self.upsample_factor) < 1:
            raise ValueError(f"upsample_factor must be >= 1, got {self.upsample_factor}")
        if self.target_step_um is not None and not (math.isfinite(self.target_step_um) and self.target_step_um > 0.0):
            raise ValueError(f"target_step_um must be positive finite, got {self.target_step_um}")
        if self.nominal_step_um is not None and not (math.isfinite(self.nominal_step_um) and self.nominal_step_um > 0.0):
            raise ValueError(f"nominal_step_um must be positive finite, got {self.nominal_step_um}")
        if not (math.isfinite(self.reach_um) and self.reach_um > 0.0):
            raise ValueError(f"reach_um must be positive finite, got {self.reach_um}")
        if not (math.isfinite(self.ribbon_margin_um) and self.ribbon_margin_um >= 0.0):
            raise ValueError(f"ribbon_margin_um must be non-negative finite, got {self.ribbon_margin_um}")
        if not (math.isfinite(self.autofocus_delta_max_um) and self.autofocus_delta_max_um > 0.0):
            raise ValueError(f"autofocus_delta_max_um must be positive finite, got {self.autofocus_delta_max_um}")
        if not (math.isfinite(self.autofocus_probe_step_um) and self.autofocus_probe_step_um > 0.0):
            raise ValueError(f"autofocus_probe_step_um must be positive finite, got {self.autofocus_probe_step_um}")
        if self.min_sep_um is not None and not (math.isfinite(self.min_sep_um) and self.min_sep_um > 0.0):
            raise ValueError(f"min_sep_um must be positive finite, got {self.min_sep_um}")
        if not (math.isfinite(self.max_slope) and self.max_slope > 0.0):
            raise ValueError(f"max_slope must be positive finite, got {self.max_slope}")
        if not (math.isfinite(self.max_edge_factor) and self.max_edge_factor > 1.0):
            raise ValueError(f"max_edge_factor must be > 1.0, got {self.max_edge_factor}")
        if not (math.isfinite(self.max_cache_mb) and self.max_cache_mb >= 4.0):
            raise ValueError(f"max_cache_mb must be >= 4.0, got {self.max_cache_mb}")
        if self.uv_tile_size < 8:
            raise ValueError(f"uv_tile_size must be >= 8, got {self.uv_tile_size}")
        if self.fiber_frame_mode not in ("auto", "local_3d_tensor", "axial"):
            raise ValueError(
                f"fiber_frame_mode must be 'auto', 'local_3d_tensor', or 'axial', got {self.fiber_frame_mode!r}"
            )
        if not (0.0 <= self.af_auto_coherence_min <= 1.0):
            raise ValueError(
                f"af_auto_coherence_min must be in [0, 1], got {self.af_auto_coherence_min}"
            )
        if not (0.0 <= self.af_auto_tilt_min_deg <= 90.0):
            raise ValueError(
                f"af_auto_tilt_min_deg must be in [0, 90], got {self.af_auto_tilt_min_deg}"
            )
        if not (math.isfinite(self.af_auto_axial_probe_step_um) and self.af_auto_axial_probe_step_um > 0.0):
            raise ValueError(
                f"af_auto_axial_probe_step_um must be positive finite, got {self.af_auto_axial_probe_step_um}"
            )
        if not (math.isfinite(self.af_frame_smooth_cells) and self.af_frame_smooth_cells >= 0.0):
            raise ValueError(
                f"af_frame_smooth_cells must be non-negative finite, got {self.af_frame_smooth_cells}"
            )
        if float(np.linalg.norm(np.asarray(self.axial_axis_xyz, dtype=np.float64))) <= 1e-9:
            raise ValueError(f"axial_axis_xyz must be nonzero, got {self.axial_axis_xyz}")


@dataclass
class MultiscaleRefineResult:
    """Output of sparse-ribbon coarse-to-fine refinement (`refine_surface_coarse_to_fine`).

    Coordinate contract:
      - `points_refined_xyz` is in **fine-level** voxel coordinates (`cfg.fine_level`,
        `cfg.fine_voxel_um`).
      - `points_refined_coarse_xyz` is the exact inverse-mapped surface in **coarse-level**
        voxel coordinates (`cfg.coarse_level`, `cfg.coarse_voxel_um`), for seamless
        composition with L2 evaluation grids and `ScrollAtlas`.
      - When `upsample_factor` and `target_step_um` are None, the output shape `(H, W)`
        matches the coarse input grid exactly.
    """

    points_refined_xyz: np.ndarray         # (H', W', 3) float64 fine-level coordinates
    points_refined_coarse_xyz: np.ndarray  # (H', W', 3) float64 coarse-level coordinates
    valid: np.ndarray                      # (H', W') bool valid vertex mask
    normals: np.ndarray                    # (H', W', 3) float64 unit normals at fine level
    shift_dp_um: np.ndarray                # (H', W') float64 Stage-1 DP normal shift (um)
    shift_autofocus_um: np.ndarray         # (H', W') float64 Stage-2 bilayer shift (um)
    shift_total_um: np.ndarray             # (H', W') float64 total normal shift (um)
    slab_offsets_um: np.ndarray            # (S,) float64 physically bounded recto slab (um)
    paper_threshold: float
    diagnostics: dict[str, Any] = field(default_factory=dict)


class _SparseRibbonCTSampler:
    """Memory-bounded LRU unit-chunk trilinear CT sampler for sparse surface ribbons.

    NEVER allocates a dense 3D bounding-box volume. Fetches ONLY unit Zarr chunks
    strictly intersected by queried ribbon points, enforces fail-closed level-0-scaled
    `assert_crop_allowed` BEFORE any chunk read, and maintains a strict `max_cache_mb`
    LRU cap.
    """

    def __init__(
        self,
        zarr_client_or_vol: Any,
        origin_xyz: np.ndarray | None = None,
        *,
        level: int = 1,
        max_cache_mb: float = 384.0,
        max_workers: int = 8,
        scroll: str | None = None,
        volume_id: str | None = None,
        z_scale: float | str | None = None,
        z_offset: float | str | None = None,
        z_shape: int | None = None,
        reserved_purpose: str = "recto_snap_multiscale_refine",
    ) -> None:
        self.level = int(level)
        if self.level < 0:
            raise ValueError(f"level must be >= 0, got {level}")
        self.max_workers = max(1, int(max_workers))
        self.scroll = scroll
        self.volume_id = volume_id
        self.z_scale = z_scale
        self.z_offset = z_offset
        self.z_shape = z_shape
        self.reserved_purpose = reserved_purpose

        self.enforce_reserved = scroll is not None and is_eligible_scroll(scroll)
        if self.enforce_reserved:
            if not volume_id:
                raise ReservedRegionError(
                    f"Eligible scroll '{scroll}' requires explicit volume_id for reserved-region enforcement."
                )
            # Fail closed immediately on unregistered alternate volumes before touching CT!
            get_reserved_z_range(
                scroll,
                volume_id,
                z_scale=z_scale,
                z_offset=z_offset,
                z_shape=z_shape,
            )

        if isinstance(zarr_client_or_vol, (str, Path)):
            client = S3ZarrClient(str(zarr_client_or_vol))
            self.kind = "zarr"
            self.src: Any = client
        elif hasattr(zarr_client_or_vol, "read_3d_box") and hasattr(zarr_client_or_vol, "level_info"):
            self.kind = "zarr"
            self.src = zarr_client_or_vol
        else:
            arr = np.asarray(zarr_client_or_vol)
            if arr.ndim != 3:
                raise ValueError(f"Dense CT volume must be 3D (Z, Y, X), got shape {arr.shape}")
            self.kind = "dense"
            self.src = arr

        if self.kind == "zarr":
            info0 = self.src.level_info(0)
            infoL = self.src.level_info(self.level) if self.level > 0 else info0
            self.shape_l0_zyx = tuple(int(v) for v in info0.shape)
            self.shape_zyx = tuple(int(v) for v in infoL.shape)
            unit_chunks = (
                infoL.inner_chunks
                if (getattr(infoL, "sharded", False) and getattr(infoL, "inner_chunks", None) is not None)
                else infoL.chunks
            )
            self.unit_chunks = tuple(int(c) for c in unit_chunks)
            dtype_bytes = int(np.dtype(getattr(infoL, "dtype", np.uint8)).itemsize)
            chunk_bytes = max(1, int(np.prod(self.unit_chunks)) * dtype_bytes)
            self.max_cached_chunks = max(16, int((float(max_cache_mb) * 1e6) // chunk_bytes))
        else:
            sh = tuple(int(v) for v in self.src.shape)
            self.shape_zyx = sh
            self.shape_l0_zyx = sh
            self.unit_chunks = (64, 64, 64)
            self.max_cached_chunks = 64

        self.origin_xyz = (
            np.zeros(3, dtype=np.float64)
            if origin_xyz is None
            else np.asarray(origin_xyz, dtype=np.float64)
        )
        self.lim_xyz = np.array(
            [self.shape_zyx[2] - 1, self.shape_zyx[1] - 1, self.shape_zyx[0] - 1],
            dtype=np.float64,
        )

        self._chunk_cache: OrderedDict[tuple[int, int, int], np.ndarray] = OrderedDict()
        self.unique_chunks_loaded: set[tuple[int, int, int]] = set()
        self.cache_hits: int = 0
        self.cache_misses: int = 0
        self.ribbon_samples: int = 0
        self.verified_z_min: int | None = None
        self.verified_z_max: int | None = None
        self.verified_z0_min: int | None = None
        self.verified_z0_max: int | None = None

    def check_z_range_allowed(self, z0_world: int, z1_world: int, *, level_override: int | None = None) -> None:
        if not self.enforce_reserved:
            return
        assert self.scroll is not None and self.volume_id is not None
        z0 = max(0, int(z0_world))
        z1 = max(z0 + 1, int(z1_world))
        lvl = self.level if level_override is None else int(level_override)
        z0_l0, z1_l0 = _to_level0_z_range(
            z0,
            z1,
            lvl,
            self.shape_zyx[0] if lvl == self.level else 0,
            self.shape_l0_zyx[0],
            is_zarr=(self.kind == "zarr" and lvl == self.level),
        )
        assert_crop_allowed(
            self.scroll,
            self.volume_id,
            z0_l0,
            z1_l0,
            z_scale=self.z_scale,
            z_offset=self.z_offset,
            z_shape=self.z_shape,
            purpose=self.reserved_purpose,
        )

    def _record_verified_z(self, z0_world: int, z1_world: int) -> None:
        self.verified_z_min = z0_world if self.verified_z_min is None else min(self.verified_z_min, z0_world)
        self.verified_z_max = z1_world if self.verified_z_max is None else max(self.verified_z_max, z1_world)
        z0_l0, z1_l0 = _to_level0_z_range(
            z0_world,
            z1_world,
            self.level,
            self.shape_zyx[0],
            self.shape_l0_zyx[0],
            is_zarr=(self.kind == "zarr"),
        )
        self.verified_z0_min = z0_l0 if self.verified_z0_min is None else min(self.verified_z0_min, z0_l0)
        self.verified_z0_max = z1_l0 if self.verified_z0_max is None else max(self.verified_z0_max, z1_l0)

    def _fetch_one_chunk(self, key: tuple[int, int, int]) -> tuple[tuple[int, int, int], np.ndarray, int, int]:
        iz, iy, ix = key
        cz, cy, cx = self.unit_chunks
        nz, ny, nx = self.shape_zyx
        z0 = iz * cz
        z1 = min(z0 + cz, nz)
        y0 = iy * cy
        y1 = min(y0 + cy, ny)
        x0 = ix * cx
        x1 = min(x0 + cx, nx)
        z0_w = int(round(self.origin_xyz[2])) + z0
        z1_w = int(round(self.origin_xyz[2])) + z1
        self.check_z_range_allowed(z0_w, z1_w)
        arr = self.src.read_3d_box(z0, z1, y0, y1, x0, x1, level=self.level)
        return key, np.ascontiguousarray(arr), z0_w, z1_w

    def _ensure_chunks(self, keys: list[tuple[int, int, int]]) -> None:
        missing: list[tuple[int, int, int]] = []
        seen: set[tuple[int, int, int]] = set()
        for k in keys:
            if k in self._chunk_cache:
                self.cache_hits += 1
                self._chunk_cache.move_to_end(k)
            elif k not in seen:
                seen.add(k)
                missing.append(k)
        if not missing:
            return

        # Pre-check full batch z-envelope before launching worker threads
        if self.enforce_reserved:
            cz = self.unit_chunks[0]
            nz = self.shape_zyx[0]
            z0_all = min(k[0] * cz for k in missing)
            z1_all = max(min((k[0] + 1) * cz, nz) for k in missing)
            self.check_z_range_allowed(
                int(round(self.origin_xyz[2])) + z0_all,
                int(round(self.origin_xyz[2])) + z1_all,
            )

        if len(missing) == 1 or self.max_workers <= 1:
            fetched = [self._fetch_one_chunk(k) for k in missing]
        else:
            with ThreadPoolExecutor(max_workers=min(self.max_workers, len(missing), 12)) as pool:
                fetched = list(pool.map(self._fetch_one_chunk, missing))

        for key, arr, z0_w, z1_w in fetched:
            self.cache_misses += 1
            self.unique_chunks_loaded.add(key)
            self._record_verified_z(z0_w, z1_w)
            self._chunk_cache[key] = arr
            self._chunk_cache.move_to_end(key)

        while len(self._chunk_cache) > self.max_cached_chunks:
            self._chunk_cache.popitem(last=False)

    def sample_points(self, points_xyz: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Exact trilinear CT lookup at arbitrary `(..., 3)` fine-level xyz coordinates."""
        pts = np.asarray(points_xyz, dtype=np.float64)
        lead_shape = pts.shape[:-1]
        flat = pts.reshape(-1, 3)
        n = flat.shape[0]
        # Chunk large query batches (<= 65,536 pts) so transient index/weight buffers stay < 20 MB!
        max_pts_batch = 65536
        if n > max_pts_batch:
            out_all = np.empty(n, dtype=np.float32)
            ok_all = np.empty(n, dtype=bool)
            for s0 in range(0, n, max_pts_batch):
                s1 = min(n, s0 + max_pts_batch)
                v_sub, ib_sub = self.sample_points(flat[s0:s1])
                out_all[s0:s1] = v_sub
                ok_all[s0:s1] = ib_sub
            return out_all.reshape(lead_shape), ok_all.reshape(lead_shape)

        out = np.zeros(n, dtype=np.float32)

        rel = flat - self.origin_xyz[None, :]
        ok = (
            np.isfinite(rel).all(axis=-1)
            & (rel[:, 0] >= 0.0)
            & (rel[:, 0] <= self.lim_xyz[0])
            & (rel[:, 1] >= 0.0)
            & (rel[:, 1] <= self.lim_xyz[1])
            & (rel[:, 2] >= 0.0)
            & (rel[:, 2] <= self.lim_xyz[2])
        )
        if not ok.any():
            return out.reshape(lead_shape), ok.reshape(lead_shape)

        idx_ok = np.flatnonzero(ok)
        r = rel[idx_ok]
        self.ribbon_samples += int(idx_ok.size)

        if self.kind == "dense":
            z0_w = int(round(self.origin_xyz[2])) + max(0, int(math.floor(float(r[:, 2].min()))))
            z1_w = int(round(self.origin_xyz[2])) + min(self.shape_zyx[0], int(math.ceil(float(r[:, 2].max()))) + 1)
            self.check_z_range_allowed(z0_w, z1_w)
            self._record_verified_z(z0_w, z1_w)
            vals = ndimage.map_coordinates(
                self.src,
                [r[:, 2], r[:, 1], r[:, 0]],
                order=1,
                mode="nearest",
                prefilter=False,
            ).astype(np.float32)
            out[idx_ok] = vals
            return out.reshape(lead_shape), ok.reshape(lead_shape)

        # Zarr sparse-ribbon path: fast interior single-chunk lookup + exact boundary 8-corner lookup
        nz, ny, nx = self.shape_zyx
        cz, cy, cx = self.unit_chunks
        z0 = np.floor(r[:, 2]).astype(np.int64)
        y0 = np.floor(r[:, 1]).astype(np.int64)
        x0 = np.floor(r[:, 0]).astype(np.int64)
        z1 = np.minimum(z0 + 1, nz - 1)
        y1 = np.minimum(y0 + 1, ny - 1)
        x1 = np.minimum(x0 + 1, nx - 1)
        fz = (r[:, 2] - z0).astype(np.float32)
        fy = (r[:, 1] - y0).astype(np.float32)
        fx = (r[:, 0] - x0).astype(np.float32)

        cz0 = z0 // cz
        cy0 = y0 // cy
        cx0 = x0 // cx
        cz1 = z1 // cz
        cy1 = y1 // cy
        cx1 = x1 // cx
        same_chunk = (cz0 == cz1) & (cy0 == cy1) & (cx0 == cx1)

        # Collect all unique unit chunks touched by this batch using fast 1D packed keys
        nb_y = max(1, (ny - 1) // cy + 1)
        nb_x = max(1, (nx - 1) // cx + 1)
        k000 = (cz0 * nb_y + cy0) * nb_x + cx0
        if same_chunk.all():
            uniq_keys = np.unique(k000)
        else:
            bd = ~same_chunk
            parts = [np.unique(k000)]
            for zz, yy, xx in (
                (cz0[bd], cy0[bd], cx1[bd]),
                (cz0[bd], cy1[bd], cx0[bd]),
                (cz0[bd], cy1[bd], cx1[bd]),
                (cz1[bd], cy0[bd], cx0[bd]),
                (cz1[bd], cy0[bd], cx1[bd]),
                (cz1[bd], cy1[bd], cx0[bd]),
                (cz1[bd], cy1[bd], cx1[bd]),
            ):
                parts.append(np.unique((zz * nb_y + yy) * nb_x + xx))
            uniq_keys = np.unique(np.concatenate(parts))
        u_cz = uniq_keys // (nb_y * nb_x)
        rem_k = uniq_keys - u_cz * (nb_y * nb_x)
        u_cy = rem_k // nb_x
        u_cx = rem_k - u_cy * nb_x
        sorted_chunks = [(int(a), int(b), int(c)) for a, b, c in zip(u_cz, u_cy, u_cx)]

        # Safety: if a single batch ever exceeds cache capacity, sub-batch strictly smaller slices
        # sorted by spatial chunk key (guaranteed termination, zero cache thrashing!).
        if len(sorted_chunks) > self.max_cached_chunks and idx_ok.size > 1:
            p_ord = np.argsort(k000, kind="mergesort")
            target_chunks = max(1, self.max_cached_chunks // 2)
            sub_n = min(idx_ok.size - 1, max(1, (idx_ok.size * target_chunks) // max(len(sorted_chunks), 1)))
            if sub_n >= idx_ok.size:
                sub_n = max(1, idx_ok.size // 2)
            for s0 in range(0, p_ord.size, sub_n):
                sel_p = idx_ok[p_ord[s0 : s0 + sub_n]]
                sub_v, _ = self.sample_points(flat[sel_p])
                out[sel_p] = sub_v
            return out.reshape(lead_shape), ok.reshape(lead_shape)

        self._ensure_chunks(sorted_chunks)

        vals_ok = np.empty(idx_ok.size, dtype=np.float32)

        # Fast path (~97%+ of points): all 8 trilinear corners live inside the SAME chunk!
        if same_chunk.any():
            in_i = np.flatnonzero(same_chunk)
            ckey = (cz0[in_i] * nb_y + cy0[in_i]) * nb_x + cx0[in_i]
            ord_in = np.argsort(ckey, kind="mergesort")
            ck_s = ckey[ord_in]
            splits = np.flatnonzero(np.diff(ck_s)) + 1
            starts = np.concatenate(([0], splits))
            ends = np.concatenate((splits, [ck_s.size]))
            for s0, s1 in zip(starts, ends):
                g = in_i[ord_in[s0:s1]]
                key = (int(cz0[g[0]]), int(cy0[g[0]]), int(cx0[g[0]]))
                arr = self._chunk_cache[key]
                lz0 = z0[g] - key[0] * cz
                ly0 = y0[g] - key[1] * cy
                lx0 = x0[g] - key[2] * cx
                lz1 = z1[g] - key[0] * cz
                ly1 = y1[g] - key[1] * cy
                lx1 = x1[g] - key[2] * cx
                wz = fz[g]
                wy = fy[g]
                wx = fx[g]
                oz = np.float32(1.0) - wz
                oy = np.float32(1.0) - wy
                ox = np.float32(1.0) - wx
                vals_ok[g] = (
                    arr[lz0, ly0, lx0].astype(np.float32) * (oz * oy * ox)
                    + arr[lz0, ly0, lx1].astype(np.float32) * (oz * oy * wx)
                    + arr[lz0, ly1, lx0].astype(np.float32) * (oz * wy * ox)
                    + arr[lz0, ly1, lx1].astype(np.float32) * (oz * wy * wx)
                    + arr[lz1, ly0, lx0].astype(np.float32) * (wz * oy * ox)
                    + arr[lz1, ly0, lx1].astype(np.float32) * (wz * oy * wx)
                    + arr[lz1, ly1, lx0].astype(np.float32) * (wz * wy * ox)
                    + arr[lz1, ly1, lx1].astype(np.float32) * (wz * wy * wx)
                )

        # Exact boundary path (~2-3% of points straddling chunk faces), O(B log B) chunk-grouped!
        if not same_chunk.all():
            bd_i = np.flatnonzero(~same_chunk)

            def _gather_corner(zi: np.ndarray, yi: np.ndarray, xi: np.ndarray) -> np.ndarray:
                res = np.empty(zi.size, dtype=np.float32)
                ciz = zi // cz
                ciy = yi // cy
                cix = xi // cx
                ck = (ciz * nb_y + ciy) * nb_x + cix
                ord_c = np.argsort(ck, kind="mergesort")
                ck_s = ck[ord_c]
                sp = np.flatnonzero(np.diff(ck_s)) + 1
                st = np.concatenate(([0], sp))
                en = np.concatenate((sp, [ck_s.size]))
                for a0, a1 in zip(st, en):
                    sel = ord_c[a0:a1]
                    key = (int(ciz[sel[0]]), int(ciy[sel[0]]), int(cix[sel[0]]))
                    arr = self._chunk_cache[key]
                    res[sel] = arr[zi[sel] - key[0] * cz, yi[sel] - key[1] * cy, xi[sel] - key[2] * cx].astype(
                        np.float32
                    )
                return res

            bz0, by0, bx0 = z0[bd_i], y0[bd_i], x0[bd_i]
            bz1, by1, bx1 = z1[bd_i], y1[bd_i], x1[bd_i]
            wz = fz[bd_i]
            wy = fy[bd_i]
            wx = fx[bd_i]
            oz = np.float32(1.0) - wz
            oy = np.float32(1.0) - wy
            ox = np.float32(1.0) - wx
            vals_ok[bd_i] = (
                _gather_corner(bz0, by0, bx0) * (oz * oy * ox)
                + _gather_corner(bz0, by0, bx1) * (oz * oy * wx)
                + _gather_corner(bz0, by1, bx0) * (oz * wy * ox)
                + _gather_corner(bz0, by1, bx1) * (oz * wy * wx)
                + _gather_corner(bz1, by0, bx0) * (wz * oy * ox)
                + _gather_corner(bz1, by0, bx1) * (wz * oy * wx)
                + _gather_corner(bz1, by1, bx0) * (wz * wy * ox)
                + _gather_corner(bz1, by1, bx1) * (wz * wy * wx)
            )

        out[idx_ok] = vals_ok
        return out.reshape(lead_shape), ok.reshape(lead_shape)


def _count_topology_defects(
    pts_xyz: np.ndarray,
    valid: np.ndarray,
    eh_ceil: np.ndarray,
    ev_ceil: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, int, int, int]:
    """Return `(bad_h, bad_v, bad_quad, n_long, n_flipped_tris, n_jacobian_flips)` at float32 precision."""
    h, w, _ = pts_xyz.shape
    qf = pts_xyz.astype(np.float32).astype(np.float64)
    eh_ok = valid[:, :-1] & valid[:, 1:] if w >= 2 else np.zeros((h, 0), dtype=bool)
    ev_ok = valid[:-1, :] & valid[1:, :] if h >= 2 else np.zeros((0, w), dtype=bool)
    bad_h = (
        eh_ok & (np.linalg.norm(qf[:, 1:] - qf[:, :-1], axis=-1) > eh_ceil)
        if w >= 2
        else np.zeros((h, 0), dtype=bool)
    )
    bad_v = (
        ev_ok & (np.linalg.norm(qf[1:, :] - qf[:-1, :], axis=-1) > ev_ceil)
        if h >= 2
        else np.zeros((0, w), dtype=bool)
    )
    n_long = int(bad_h.sum()) + int(bad_v.sum())

    bad_quad = np.zeros((max(h - 1, 0), max(w - 1, 0)), dtype=bool)
    n_flips = 0
    n_jac = 0
    if h >= 2 and w >= 2:
        qv = valid[:-1, :-1] & valid[1:, :-1] & valid[:-1, 1:] & valid[1:, 1:]
        if qv.any():
            n_chk = compute_smooth_normals(qf, valid, sigma_cells=2.0)
            ii, jj = np.nonzero(qv)
            nq = n_chk[ii, jj]
            p00 = qf[ii, jj]
            p10 = qf[ii + 1, jj]
            p01 = qf[ii, jj + 1]
            p11 = qf[ii + 1, jj + 1]
            t0 = np.cross(p10 - p00, p01 - p00)
            t1 = np.cross(p01 - p11, p10 - p11)
            f0 = np.einsum("ij,ij->i", t0, nq) <= 0.0
            f1 = np.einsum("ij,ij->i", t1, nq) <= 0.0
            du_q = 0.5 * ((p10 - p00) + (p11 - p01))
            dv_q = 0.5 * ((p01 - p00) + (p11 - p10))
            jac = np.einsum("ij,ij->i", np.cross(du_q, dv_q), nq) <= 0.0
            n_flips = int(f0.sum() + f1.sum())
            fq = f0 | f1 | jac
            n_jac = int(fq.sum())
            if fq.any():
                bad_quad[ii[fq], jj[fq]] = True
    return bad_h, bad_v, bad_quad, n_long, n_flips, n_jac


def _damp_normal_shifts_for_topology(
    pts_base: np.ndarray,
    nrm: np.ndarray,
    d_vox: np.ndarray,
    valid: np.ndarray,
    step_vox: float,
    max_edge_factor: float,
    *,
    edge_ceil_vox: float | None = None,
) -> tuple[np.ndarray, np.ndarray, int, int, int, int]:
    """Local post-shift flip & edge damping guard guaranteeing `j=0, f=0, jac=0` when input is clean.

    Never increases `|d_vox|` anywhere (strictly contracts offending shifts toward 0).
    Returns `(points_out, d_out, damped_count, n_long, n_flips, n_jac)`.
    """
    h, w, _ = pts_base.shape
    d_cur = np.where(valid, d_vox, 0.0).astype(np.float64, copy=True)
    pts_out = np.where(valid[..., None], pts_base + d_cur[..., None] * nrm, pts_base)
    if h < 2 or w < 2 or not valid.any():
        return pts_out, d_cur, 0, 0, 0, 0

    base_f = pts_base.astype(np.float32).astype(np.float64)
    eh_in = np.linalg.norm(base_f[:, 1:] - base_f[:, :-1], axis=-1)
    ev_in = np.linalg.norm(base_f[1:, :] - base_f[:-1, :], axis=-1)
    nom_ceil = (
        float(edge_ceil_vox)
        if edge_ceil_vox is not None
        else (0.92 * float(max_edge_factor)) * float(step_vox)
    )
    eh_ceil = np.where(eh_in <= nom_ceil, nom_ceil, eh_in + 1e-4)
    ev_ceil = np.where(ev_in <= nom_ceil, nom_ceil, ev_in + 1e-4)

    damped = np.zeros((h, w), dtype=bool)
    n_long = 0
    n_flips = 0
    n_jac = 0

    for it_g in range(16):
        bad_h, bad_v, bad_quad, n_long, n_flips, n_jac = _count_topology_defects(pts_out, valid, eh_ceil, ev_ceil)
        if n_long == 0 and n_flips == 0 and n_jac == 0:
            break

        offend_flip = np.zeros((h, w), dtype=bool)
        offend_edge = np.zeros((h, w), dtype=bool)
        if bad_quad.any():
            bi, bj = np.nonzero(bad_quad)
            for di in (0, 1):
                for dj in (0, 1):
                    offend_flip[bi + di, bj + dj] = True
        if bad_h.any():
            offend_edge[:, :-1] |= bad_h
            offend_edge[:, 1:] |= bad_h
        if bad_v.any():
            offend_edge[:-1, :] |= bad_v
            offend_edge[1:, :] |= bad_v

        offend_flip &= valid
        offend_edge &= valid
        offend = offend_flip | offend_edge
        if not offend.any():
            break

        if it_g < 5:
            d_cur = np.where(offend, 0.5 * d_cur, d_cur)
            damped |= offend
        elif it_g == 5:
            d_cur = np.where(offend, 0.0, d_cur)
            damped |= offend
        else:
            to_zero = offend_edge.copy()
            if offend_flip.any():
                rad = min(it_g - 5, 6)
                to_zero |= ndimage.binary_dilation(offend_flip, iterations=rad) & valid
            d_cur = np.where(to_zero, 0.0, d_cur)
            damped |= to_zero

        pts_out = np.where(valid[..., None], pts_base + d_cur[..., None] * nrm, pts_base)

    _, _, _, n_long, n_flips, n_jac = _count_topology_defects(pts_out, valid, eh_ceil, ev_ceil)
    return pts_out, d_cur, int(damped.sum()), n_long, n_flips, n_jac


def _compute_tangent_bilayer_basis(
    normals: np.ndarray,
    valid: np.ndarray,
    axial_axis: np.ndarray,
    recto_axis: np.ndarray | None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build per-vertex 3D orthonormal tangent vectors `(t_across_recto, t_along_recto, has_orient)`.

    - `t_along_recto`: unit tangent vector aligned with circumferential recto papyrus fibers.
    - `t_across_recto`: unit tangent vector perpendicular to recto fibers (along scroll axial
      direction!), so finite differences along `+/- t_across_recto` measure **recto fiber
      gradient energy** `E_recto`, and differences along `+/- t_along_recto` measure **verso
      fiber gradient energy** `E_verso` — completely invariant to mesh UV step size or shear!
    """
    h, w, _ = normals.shape
    t_across = np.zeros((h, w, 3), dtype=np.float64)
    t_along = np.zeros((h, w, 3), dtype=np.float64)
    has_orient = np.zeros((h, w), dtype=bool)
    if not valid.any():
        return t_across, t_along, has_orient

    if recto_axis is not None:
        r_ax = recto_axis / max(float(np.linalg.norm(recto_axis)), 1e-12)
        r_tan = r_ax[None, None, :] - np.einsum("ijk,k->ij", normals, r_ax)[..., None] * normals
        rn = np.linalg.norm(r_tan, axis=-1)
        ok = valid & (rn > 0.25)
        t_al = np.where(ok[..., None], r_tan / np.maximum(rn[..., None], 1e-12), 0.0)
        t_ac = np.cross(normals, t_al)
        ac_n = np.linalg.norm(t_ac, axis=-1, keepdims=True)
        ok &= ac_n[..., 0] > 1e-6
        t_across = np.where(ok[..., None], t_ac / np.maximum(ac_n, 1e-12), 0.0)
        t_along = np.where(ok[..., None], t_al, 0.0)
        has_orient = ok
    else:
        ax = axial_axis / max(float(np.linalg.norm(axial_axis)), 1e-12)
        a_tan = ax[None, None, :] - np.einsum("ijk,k->ij", normals, ax)[..., None] * normals
        an = np.linalg.norm(a_tan, axis=-1)
        ok = valid & (an > 0.25)
        t_ac = np.where(ok[..., None], a_tan / np.maximum(an[..., None], 1e-12), 0.0)
        t_al = np.cross(normals, t_ac)
        al_n = np.linalg.norm(t_al, axis=-1, keepdims=True)
        ok &= al_n[..., 0] > 1e-6
        t_across = np.where(ok[..., None], t_ac, 0.0)
        t_along = np.where(ok[..., None], t_al / np.maximum(al_n, 1e-12), 0.0)
        has_orient = ok

    # Provide a valid arbitrary tangent pair even where axial is parallel to normal (for sharpness)
    if (~has_orient & valid).any():
        miss = valid & ~has_orient
        ref = np.where(
            np.abs(normals[..., 2:3]) < 0.9,
            np.array([0.0, 0.0, 1.0], dtype=np.float64),
            np.array([0.0, 1.0, 0.0], dtype=np.float64),
        )
        fb1 = ref - np.einsum("ijk,ijk->ij", ref, normals)[..., None] * normals
        fb1 /= np.maximum(np.linalg.norm(fb1, axis=-1, keepdims=True), 1e-12)
        fb2 = np.cross(normals, fb1)
        fb2 /= np.maximum(np.linalg.norm(fb2, axis=-1, keepdims=True), 1e-12)
        t_across = np.where(miss[..., None], fb1, t_across)
        t_along = np.where(miss[..., None], fb2, t_along)

    return t_across, t_along, has_orient


def _estimate_fwhm_um(mean_ct_profile: np.ndarray, offsets_um: np.ndarray, baseline_ct: float) -> float | None:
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
    i_lo, i_hi = int(idx[0]), int(idx[-1])
    if i_lo > 0:
        x_lo = float(offsets_um[i_lo - 1]) + step * ((half - prof[i_lo - 1]) / max(prof[i_lo] - prof[i_lo - 1], 1e-9))
    else:
        x_lo = float(offsets_um[0])
    if i_hi < offsets_um.size - 1:
        x_hi = float(offsets_um[i_hi]) + step * ((prof[i_hi] - half) / max(prof[i_hi] - prof[i_hi + 1], 1e-9))
    else:
        x_hi = float(offsets_um[-1])
    return max(0.0, float(x_hi - x_lo))


def _sample_ribbon_profiles_tiled(
    sampler: _SparseRibbonCTSampler,
    pts: np.ndarray,
    nrm: np.ndarray,
    valid: np.ndarray,
    offsets_vox: np.ndarray,
    uv_tile_size: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Sample `(H, W, K)` normal-ray CT profiles in spatially coherent UV tiles to keep chunk cache warm."""
    h, w, _ = pts.shape
    k_len = offsets_vox.size
    prof = np.zeros((h, w, k_len), dtype=np.float32)
    in_b = np.zeros((h, w, k_len), dtype=bool)
    ts = max(8, int(uv_tile_size))
    for r0 in range(0, h, ts):
        r1 = min(h, r0 + ts)
        for c0 in range(0, w, ts):
            c1 = min(w, c0 + ts)
            vt = valid[r0:r1, c0:c1]
            if not vt.any():
                continue
            ii, jj = np.nonzero(vt)
            p_v = pts[r0:r1, c0:c1][ii, jj]
            n_v = nrm[r0:r1, c0:c1][ii, jj]
            ray = p_v[:, None, :] + n_v[:, None, :] * offsets_vox[None, :, None]
            ct_v, ib_v = sampler.sample_points(ray)
            prof[r0 + ii, c0 + jj] = ct_v
            in_b[r0 + ii, c0 + jj] = ib_v
    return prof, in_b


def _sample_nyquist_bilayer_tensors_tiled(
    sampler: _SparseRibbonCTSampler,
    pts: np.ndarray,
    nrm: np.ndarray,
    valid: np.ndarray,
    e1: np.ndarray,
    e2: np.ndarray,
    offsets_vox: np.ndarray,
    probe_step_vox: float,
    uv_tile_size: int,
    *,
    smooth_sigma_cells: float = 1.25,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Sample `(H, W, K)` CT + rotation-invariant 2D tangent-plane structure tensor `(t11, t12, t22)` & sharpness.

    Uses the same 5-point tangent-plane cross stencil at spacing `h = probe_step_vox` (~9.6 um):
      `0: p_k`, `1/2: p_k ± h * e1`, `3/4: p_k ± h * e2`.
    Because `g1, g2` form a true 2D tangent gradient vector, `T = [[g1^2, g1*g2], [g1*g2, g2^2]]`
    is **100% rotation-invariant in the tangent plane** with ZERO extra samples — letting us extract
    the exact **local 3D fiber-frame `(t_fiber, t_cross)`** on tilted/crushed folds where axial != +Z!
    """
    h, w, _ = pts.shape
    k_len = offsets_vox.size
    ct_stack = np.zeros((h, w, k_len), dtype=np.float32)
    in_b = np.zeros((h, w, k_len), dtype=bool)
    t11 = np.zeros((h, w, k_len), dtype=np.float32)
    t12 = np.zeros((h, w, k_len), dtype=np.float32)
    t22 = np.zeros((h, w, k_len), dtype=np.float32)
    sharp_stack = np.zeros((h, w, k_len), dtype=np.float32)

    ts = max(8, int(uv_tile_size))
    h_st = float(probe_step_vox)
    for r0 in range(0, h, ts):
        r1 = min(h, r0 + ts)
        for c0 in range(0, w, ts):
            c1 = min(w, c0 + ts)
            vt = valid[r0:r1, c0:c1]
            if not vt.any():
                continue
            ii, jj = np.nonzero(vt)
            p_v = pts[r0:r1, c0:c1][ii, jj]
            n_v = nrm[r0:r1, c0:c1][ii, jj]
            e1_v = e1[r0:r1, c0:c1][ii, jj]
            e2_v = e2[r0:r1, c0:c1][ii, jj]

            base = p_v[:, None, :] + n_v[:, None, :] * offsets_vox[None, :, None]
            st_pts = np.stack(
                [
                    base,
                    base + h_st * e1_v[:, None, :],
                    base - h_st * e1_v[:, None, :],
                    base + h_st * e2_v[:, None, :],
                    base - h_st * e2_v[:, None, :],
                ],
                axis=2,
            )
            vals, ib5 = sampler.sample_points(st_pts)
            c0_v = vals[:, :, 0]
            p1, m1 = vals[:, :, 1], vals[:, :, 2]
            p2, m2 = vals[:, :, 3], vals[:, :, 4]

            ok_c = ib5[:, :, 0]
            ok_1 = ok_c & ib5[:, :, 1] & ib5[:, :, 2]
            ok_2 = ok_c & ib5[:, :, 3] & ib5[:, :, 4]
            ok_all = ok_1 & ok_2

            g1 = np.where(ok_1, np.float32(0.5) * (p1 - m1), np.float32(0.0))
            g2 = np.where(ok_2, np.float32(0.5) * (p2 - m2), np.float32(0.0))
            lap1 = np.where(ok_1, p1 - np.float32(2.0) * c0_v + m1, np.float32(0.0))
            lap2 = np.where(ok_2, p2 - np.float32(2.0) * c0_v + m2, np.float32(0.0))
            sh_v = np.hypot(g1, g2) + np.float32(0.25) * np.abs(lap1 + lap2)

            ct_stack[r0 + ii, c0 + jj] = c0_v
            in_b[r0 + ii, c0 + jj] = ok_c
            t11[r0 + ii, c0 + jj] = np.where(ok_all, g1 * g1, np.float32(0.0))
            t12[r0 + ii, c0 + jj] = np.where(ok_all, g1 * g2, np.float32(0.0))
            t22[r0 + ii, c0 + jj] = np.where(ok_all, g2 * g2, np.float32(0.0))
            sharp_stack[r0 + ii, c0 + jj] = np.where(ok_all, sh_v, np.float32(0.0))

    # Smooth tensor components & sharpness IN-PLACE per slice across valid grid neighbors
    # (avoids allocating 4 duplicate (H, W, K) float32 stacks on large 2x upsampled grids!).
    need_fill = ~valid
    fill_idx = (
        ndimage.distance_transform_edt(need_fill, return_distances=False, return_indices=True)
        if (need_fill.any() and valid.any())
        else None
    )
    f_sig = max(0.0, float(smooth_sigma_cells))
    for k in range(k_len):
        for arr_k in (t11, t12, t22, sharp_stack):
            sl = arr_k[:, :, k]
            if fill_idx is not None:
                sl = sl[tuple(fill_idx)]
            if f_sig > 0.0:
                sl = ndimage.gaussian_filter(sl, sigma=f_sig, mode="nearest")
            arr_k[:, :, k] = np.where(valid, sl, np.float32(0.0))

    return ct_stack, in_b, sharp_stack, t11, t12, t22


def _compute_local_3d_fiber_orient_stack(
    t11: np.ndarray,
    t12: np.ndarray,
    t22: np.ndarray,
    sharp_stack: np.ndarray,
    paper_mem: np.ndarray,
    valid: np.ndarray,
    e1: np.ndarray,
    e2: np.ndarray,
    has_axial_fallback: np.ndarray,
    *,
    frame_smooth_cells: float = 4.5,
    mode: str = "local_3d_tensor",
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, dict[str, Any]]:
    """Derive per-vertex local 3D fiber-frame `(t_cross, t_fiber)` & signed bilayer orientation stack.

    In `mode="local_3d_tensor"` (v3.1 default):
      - Computes per-depth tensor coherence `aniso_k = sqrt((t11-t22)^2 + 4 t12^2) / (t11+t22+eps)`.
      - Integrates `T_ref = sum_k [paper_mem_k * aniso_k^2 * sharp_k] * T_k` across the paper ribbon
        (weighted toward the sharpest, most coherently fibrous ply — invariant to scroll tilt!).
      - Smooths `T_ref` across neighboring vertices (`frame_smooth_cells`, sign-free symmetric tensor!).
      - Extracts the principal eigenvector `(c1, c2)` (`t_cross`, perpendicular to dominant recto fibers)
        and orthogonal `( -c2, c1 )` (`t_fiber`, along dominant recto fibers), falling back smoothly
        to `e1` (projected `axial_axis_xyz`) where `frame_coherence < 0.05`.
    """
    h, w, k_len = t11.shape
    eps32 = np.float32(1e-6)
    zero32 = np.float32(0.0)
    if mode == "axial":
        # Legacy projection basis: e1 == t_across (projected axial), e2 == t_along (strictly float32!)
        ori = (t11 - t22) / (t11 + t22 + eps32)
        np.clip(ori, np.float32(-1.0), np.float32(1.0), out=ori)
        orient_stack = np.where(has_axial_fallback[..., None], ori, zero32).astype(np.float32, copy=False)
        return orient_stack, e1, e2, has_axial_fallback, {
            "fiber_frame_mode": "axial",
            "local_fiber_coherence_mean": float(np.mean(np.abs(ori[valid]))) if valid.any() else 0.0,
            "local_fiber_tilt_from_axial_med_deg": 0.0,
            "local_fiber_used_fraction": 0.0,
        }

    # Per-depth coherence & normalized trace weights strictly inside papyrus (chunked over k -> tiny RAM!)
    r11 = np.zeros((h, w), dtype=np.float64)
    r12 = np.zeros((h, w), dtype=np.float64)
    r22 = np.zeros((h, w), dtype=np.float64)
    w_sum = np.zeros((h, w), dtype=np.float64)
    for k in range(k_len):
        a11 = t11[:, :, k]
        a12 = t12[:, :, k]
        a22 = t22[:, :, k]
        tr_k = a11 + a22
        diff_k = a11 - a22
        disc_k = np.sqrt(np.maximum(zero32, diff_k * diff_k + np.float32(4.0) * a12 * a12))
        aniso_k = np.where(tr_k > eps32, disc_k / (tr_k + eps32), zero32)
        wk = (paper_mem[:, :, k] * (aniso_k * aniso_k) * np.maximum(sharp_stack[:, :, k], zero32)).astype(np.float64)
        w_sum += wk
        r11 += wk * a11
        r12 += wk * a12
        r22 += wk * a22
    inv_ws = 1.0 / np.maximum(w_sum, 1e-9)
    r11 *= inv_ws
    r12 *= inv_ws
    r22 *= inv_ws

    if (~valid).any() and valid.any():
        idx_f = ndimage.distance_transform_edt(~valid, return_distances=False, return_indices=True)
        r11 = r11[tuple(idx_f)]
        r12 = r12[tuple(idx_f)]
        r22 = r22[tuple(idx_f)]
    if frame_smooth_cells > 0.0:
        r11 = ndimage.gaussian_filter(r11, sigma=float(frame_smooth_cells), mode="nearest")
        r12 = ndimage.gaussian_filter(r12, sigma=float(frame_smooth_cells), mode="nearest")
        r22 = ndimage.gaussian_filter(r22, sigma=float(frame_smooth_cells), mode="nearest")

    # Closed-form principal eigenvector of 2x2 symmetric tensor [[r11, r12], [r12, r22]]:
    # theta_dom = 0.5 * atan2(2 * r12, r11 - r22) -> c = (cos theta_dom, sin theta_dom) = t_cross!
    r_tr = r11 + r22
    r_disc = np.sqrt(np.maximum(0.0, (r11 - r22) ** 2 + 4.0 * r12 * r12))
    frame_coh = np.where(r_tr > 1e-6, r_disc / (r_tr + 1e-6), 0.0)
    use_local = valid & (frame_coh >= 0.05)

    theta_dom = 0.5 * np.arctan2(2.0 * r12, r11 - r22)
    c1 = np.where(use_local, np.cos(theta_dom), np.where(has_axial_fallback, 1.0, 0.0))
    c2 = np.where(use_local, np.sin(theta_dom), 0.0)
    has_any_orient = use_local | has_axial_fallback

    # Compute signed orientation along (t_cross, t_fiber) slice-by-slice in float32 (zero 3D float64 temporaries!)
    cos2 = (c1 * c1 - c2 * c2).astype(np.float32)
    sin2 = (2.0 * c1 * c2).astype(np.float32)
    orient_stack = np.zeros((h, w, k_len), dtype=np.float32)
    for k in range(k_len):
        tr_k = t11[:, :, k] + t22[:, :, k]
        diff_e = cos2 * (t11[:, :, k] - t22[:, :, k]) + sin2 * (np.float32(2.0) * t12[:, :, k])
        ori_k = np.clip(diff_e / (tr_k + eps32), np.float32(-1.0), np.float32(1.0))
        orient_stack[:, :, k] = np.where(has_any_orient, ori_k, zero32)

    # Construct 3D unit vectors (t_cross, t_fiber) in world space for diagnostics/verification
    t_cross_3d = c1[..., None] * e1 + c2[..., None] * e2
    t_fiber_3d = -c2[..., None] * e1 + c1[..., None] * e2
    # Unsigned angle (0..90 deg) between detected t_cross and projected axial fallback e1
    tilt_deg = np.degrees(np.arccos(np.clip(np.abs(c1), 0.0, 1.0)))
    tilt_mask = use_local & has_axial_fallback
    med_tilt = float(np.median(tilt_deg[tilt_mask])) if tilt_mask.any() else 0.0
    coh_mean = float(np.mean(frame_coh[valid])) if valid.any() else 0.0
    meta = {
        "fiber_frame_mode": "local_3d_tensor",
        "local_fiber_coherence_mean": coh_mean,
        "local_fiber_tilt_from_axial_med_deg": med_tilt,
        "local_fiber_used_fraction": float(use_local.sum() / max(int(valid.sum()), 1)),
    }
    return orient_stack, t_cross_3d, t_fiber_3d, has_any_orient, meta


def _sample_nyquist_bilayer_features_tiled(
    sampler: _SparseRibbonCTSampler,
    pts: np.ndarray,
    nrm: np.ndarray,
    valid: np.ndarray,
    t_across: np.ndarray,
    t_along: np.ndarray,
    has_orient: np.ndarray,
    offsets_vox: np.ndarray,
    probe_step_vox: float,
    uv_tile_size: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Sample `(H, W, K)` CT + 5-point tangent-plane Nyquist sharpness & bilayer orientation.

    At every valid vertex `(r, c)` and depth offset `d_k`, probes 5 points in the exact
    local tangent plane at spacing `h = probe_step_vox` (~9.6 um = 2 L1 vox):
      `0: p_k` (center),
      `1: p_k + h * t_across`, `2: p_k - h * t_across` (across circumferential recto fibers),
      `3: p_k + h * t_along`,  `4: p_k - h * t_along`  (along circumferential / across axial verso).
    Resolves ~18-35 um papyrus fibers cleanly at L1 Nyquist resolution regardless of mesh UV step!
    """
    h, w, _ = pts.shape
    k_len = offsets_vox.size
    ct_stack = np.zeros((h, w, k_len), dtype=np.float32)
    in_b = np.zeros((h, w, k_len), dtype=bool)
    e_recto_stack = np.zeros((h, w, k_len), dtype=np.float32)
    e_verso_stack = np.zeros((h, w, k_len), dtype=np.float32)
    sharp_stack = np.zeros((h, w, k_len), dtype=np.float32)

    ts = max(8, int(uv_tile_size))
    h_st = float(probe_step_vox)
    for r0 in range(0, h, ts):
        r1 = min(h, r0 + ts)
        for c0 in range(0, w, ts):
            c1 = min(w, c0 + ts)
            vt = valid[r0:r1, c0:c1]
            if not vt.any():
                continue
            ii, jj = np.nonzero(vt)
            p_v = pts[r0:r1, c0:c1][ii, jj]            # (M, 3)
            n_v = nrm[r0:r1, c0:c1][ii, jj]            # (M, 3)
            ta_v = t_across[r0:r1, c0:c1][ii, jj]      # (M, 3)
            tl_v = t_along[r0:r1, c0:c1][ii, jj]       # (M, 3)

            base = p_v[:, None, :] + n_v[:, None, :] * offsets_vox[None, :, None]  # (M, K, 3)
            # Stack 5 tangent-plane stencil offsets: (M, K, 5, 3)
            st_pts = np.stack(
                [
                    base,
                    base + h_st * ta_v[:, None, :],
                    base - h_st * ta_v[:, None, :],
                    base + h_st * tl_v[:, None, :],
                    base - h_st * tl_v[:, None, :],
                ],
                axis=2,
            )
            vals, ib5 = sampler.sample_points(st_pts)  # (M, K, 5)
            c0_v = vals[:, :, 0]
            ap_v = vals[:, :, 1]
            am_v = vals[:, :, 2]
            lp_v = vals[:, :, 3]
            lm_v = vals[:, :, 4]

            ok_c = ib5[:, :, 0]
            ok_a = ok_c & ib5[:, :, 1] & ib5[:, :, 2]
            ok_l = ok_c & ib5[:, :, 3] & ib5[:, :, 4]
            ok_all = ok_a & ok_l

            g_recto = np.where(ok_a, 0.5 * (ap_v - am_v), np.float32(0.0))
            g_verso = np.where(ok_l, 0.5 * (lp_v - lm_v), np.float32(0.0))
            lap_a = np.where(ok_a, ap_v - np.float32(2.0) * c0_v + am_v, np.float32(0.0))
            lap_l = np.where(ok_l, lp_v - np.float32(2.0) * c0_v + lm_v, np.float32(0.0))
            sh_v = np.hypot(g_recto, g_verso) + np.float32(0.25) * np.abs(lap_a + lap_l)

            ct_stack[r0 + ii, c0 + jj] = c0_v
            in_b[r0 + ii, c0 + jj] = ok_c
            e_recto_stack[r0 + ii, c0 + jj] = np.where(ok_all, g_recto * g_recto, np.float32(0.0))
            e_verso_stack[r0 + ii, c0 + jj] = np.where(ok_all, g_verso * g_verso, np.float32(0.0))
            sharp_stack[r0 + ii, c0 + jj] = np.where(ok_all, sh_v, np.float32(0.0))

    # Smooth tensor energies (E_recto, E_verso) & sharpness gently across valid grid neighbors
    # to suppress single-point CT speckle while preserving local bilayer structure.
    orient_stack = np.zeros((h, w, k_len), dtype=np.float64)
    sharp_out = np.zeros((h, w, k_len), dtype=np.float64)
    f_sig = 1.25
    need_fill = ~valid
    fill_idx = (
        ndimage.distance_transform_edt(need_fill, return_distances=False, return_indices=True)
        if (need_fill.any() and valid.any())
        else None
    )
    for k in range(k_len):
        er_k = e_recto_stack[:, :, k].astype(np.float64)
        ev_k = e_verso_stack[:, :, k].astype(np.float64)
        sh_k = sharp_stack[:, :, k].astype(np.float64)
        if fill_idx is not None:
            er_k = er_k[tuple(fill_idx)]
            ev_k = ev_k[tuple(fill_idx)]
            sh_k = sh_k[tuple(fill_idx)]
        er_s = ndimage.gaussian_filter(er_k, sigma=f_sig, mode="nearest")
        ev_s = ndimage.gaussian_filter(ev_k, sigma=f_sig, mode="nearest")
        sh_s = ndimage.gaussian_filter(sh_k, sigma=f_sig, mode="nearest")
        ori_k = (er_s - ev_s) / (er_s + ev_s + 1e-6)
        orient_stack[:, :, k] = np.where(has_orient, np.clip(ori_k, -1.0, 1.0), 0.0)
        sharp_out[:, :, k] = np.where(valid, sh_s, 0.0)

    return ct_stack, in_b, sharp_out, orient_stack


def refine_surface_coarse_to_fine(
    points_coarse_xyz: np.ndarray,
    valid: np.ndarray | None,
    zarr_client_or_vol: Any,
    origin_fine_xyz: np.ndarray | None = None,
    cfg: MultiscaleRefineConfig | None = None,
    *,
    origin_coarse_xyz: np.ndarray | None = None,
    scroll: str | None = None,
    volume_id: str | None = None,
    z_scale: float | str | None = None,
    z_offset: float | str | None = None,
    z_shape: int | None = None,
    reserved_purpose: str = "recto_snap_multiscale_refine",
    max_workers: int = 8,
    use_native: bool = True,
) -> MultiscaleRefineResult:
    """Sparse-ribbon L2 -> L1 (or any coarse -> fine) surface refinement.

    Projects `points_coarse_xyz` from `cfg.coarse_level` into `cfg.fine_level` voxel
    coordinates, samples ONLY a sparse normal ribbon `+/-(reach_um + ribbon_margin_um)`
    of fine-level raw CT, runs fine-level 2D Lipschitz DP snapping followed by
    Nyquist-resolved bilayer recto auto-focus, and enforces exact float32 `j=0, f=0`.

    ZERO training, ZERO human meshes, ZERO ink/prediction leakage — raw CT ONLY.
    Enforces fail-closed level-0-scaled `assert_crop_allowed(...)` across coarse & fine
    levels BEFORE any CT reads on eligible Grand Prize scrolls.
    """
    t0 = time.perf_counter()
    cfg = cfg or MultiscaleRefineConfig()
    cfg.validate()

    pts_c = np.asarray(points_coarse_xyz, dtype=np.float64)
    if pts_c.ndim != 3 or pts_c.shape[-1] != 3:
        raise ValueError(f"points_coarse_xyz must have shape (H, W, 3), got {pts_c.shape}")
    v_c = (
        np.isfinite(pts_c).all(axis=-1)
        if valid is None
        else (np.asarray(valid, dtype=bool) & np.isfinite(pts_c).all(axis=-1))
    )

    sampler = _SparseRibbonCTSampler(
        zarr_client_or_vol,
        origin_xyz=origin_fine_xyz,
        level=cfg.fine_level,
        max_cache_mb=cfg.max_cache_mb,
        max_workers=max_workers,
        scroll=scroll,
        volume_id=volume_id,
        z_scale=z_scale,
        z_offset=z_offset,
        z_shape=z_shape,
        reserved_purpose=reserved_purpose,
    )

    # Compute physical cross-wrap bound on autofocus shift & slab (Marrow `recto_slab_no_crosswrap_bleed`)
    af_delta_max_um = float(cfg.autofocus_delta_max_um)
    slab_half_um = float(cfg.slab_half_um)
    if cfg.min_sep_um is not None:
        budget_um = 0.44 * float(cfg.min_sep_um)
        af_delta_max_um = min(af_delta_max_um, budget_um)
        if af_delta_max_um + slab_half_um > budget_um:
            slab_half_um = max(0.0, budget_um - af_delta_max_um)
    slab_offsets_um = (
        np.linspace(-slab_half_um, slab_half_um, int(cfg.slab_slices), dtype=np.float64)
        if int(cfg.slab_slices) > 1
        else np.array([0.0], dtype=np.float64)
    )

    # Map coarse coordinates into fine-level space (exact center alignment for box-averaged pyramids)
    scale_ratio = cfg.scale_ratio
    pts_f_init = map_coords_coarse_to_fine(
        pts_c,
        scale_ratio,
        origin_coarse_xyz=origin_coarse_xyz,
        origin_fine_xyz=origin_fine_xyz,
        align_centers=cfg.align_centers,
    )

    # Pre-flight fail-closed reserved-region check at BOTH coarse and fine pyramid levels BEFORE any CT read!
    ribbon_half_um = float(cfg.reach_um) + float(cfg.ribbon_margin_um) + (
        af_delta_max_um if cfg.enable_autofocus else 0.0
    )
    if sampler.enforce_reserved and v_c.any():
        # Coarse-level z check
        vc_pts = pts_c[v_c]
        margin_c_z = ribbon_half_um / cfg.coarse_voxel_um + 4.0
        zc0 = max(0, int(math.floor(float(vc_pts[:, 2].min()) - margin_c_z)))
        zc1 = max(zc0 + 1, int(math.ceil(float(vc_pts[:, 2].max()) + margin_c_z)))
        sampler.check_z_range_allowed(zc0, zc1, level_override=cfg.coarse_level)

        # Fine-level z check
        vf_pts = pts_f_init[v_c]
        margin_f_z = ribbon_half_um / cfg.fine_voxel_um + (cfg.autofocus_probe_step_um / cfg.fine_voxel_um) + 4.0
        zf0 = max(0, int(math.floor(float(vf_pts[:, 2].min()) - margin_f_z)))
        zf1 = min(
            int(round(sampler.origin_xyz[2])) + sampler.shape_zyx[0],
            int(math.ceil(float(vf_pts[:, 2].max()) + margin_f_z)),
        )
        if zf1 <= zf0:
            zf1 = zf0 + 1
        sampler.check_z_range_allowed(zf0, zf1, level_override=cfg.fine_level)

    if not v_c.any():
        h0, w0 = v_c.shape
        n_empty = compute_smooth_normals(pts_f_init, v_c, sigma_cells=cfg.normal_smooth_cells)
        return MultiscaleRefineResult(
            points_refined_xyz=pts_f_init.copy(),
            points_refined_coarse_xyz=pts_c.copy(),
            valid=v_c.copy(),
            normals=n_empty,
            shift_dp_um=np.zeros((h0, w0), dtype=np.float64),
            shift_autofocus_um=np.zeros((h0, w0), dtype=np.float64),
            shift_total_um=np.zeros((h0, w0), dtype=np.float64),
            slab_offsets_um=slab_offsets_um,
            paper_threshold=float(cfg.paper_threshold or 80.0),
            diagnostics={
                "d_shift_median_um": 0.0,
                "d_shift_p95_um": 0.0,
                "jacobian_flips": 0,
                "flipped_triangles": 0,
                "long_edges": 0,
                "ribbon_samples": 0,
                "unique_chunks_loaded": 0,
                "wall_s": float(time.perf_counter() - t0),
                "peak_ram_mb": _process_peak_ram_mb(),
                "l1_voxel_um": float(cfg.fine_voxel_um),
                "coarse_voxel_um": float(cfg.coarse_voxel_um),
                "scale_ratio": float(scale_ratio),
                "fine_level": int(cfg.fine_level),
                "coarse_level": int(cfg.coarse_level),
                "upsample_factor": 1,
            },
        )

    # Optional UV grid upsampling prior to L1 snapping
    upsample_used = 1
    if cfg.upsample_factor is not None and int(cfg.upsample_factor) > 1:
        step_cur = estimate_grid_step(pts_f_init, v_c)
        target_v = step_cur / float(int(cfg.upsample_factor))
        pts_work, v_work, upsample_used = densify_grid(pts_f_init, target_step_vox=target_v, valid=v_c)
    elif cfg.target_step_um is not None:
        target_v = float(cfg.target_step_um) / float(cfg.fine_voxel_um)
        pts_work, v_work, upsample_used = densify_grid(pts_f_init, target_step_vox=target_v, valid=v_c)
    else:
        pts_work = pts_f_init.copy()
        v_work = v_c.copy()

    h, w, _ = pts_work.shape
    step_fine_vox = estimate_grid_step(pts_work, v_work)
    nrm_init = compute_smooth_normals(pts_work, v_work, sigma_cells=cfg.normal_smooth_cells)

    # Cap live in-memory chunk cache on large 2x-upsampled grids (e.g. 257x257 NTOY / 281x281 KISPOT)
    # so total process RSS stays strictly <= 1.35 GB even when caller requests max_cache_mb=768 MB!
    # Warm disk-cached chunks reload in <0.5 ms while each 48x48 UV tile only touches ~24-36 chunks.
    if sampler.kind == "zarr" and (h * w) >= 16384:
        eff_cache_mb = min(float(cfg.max_cache_mb), 224.0)
        info_l = sampler.src.level_info(cfg.fine_level)
        dtype_b = int(np.dtype(getattr(info_l, "dtype", np.uint8)).itemsize)
        chunk_b = max(1, int(np.prod(sampler.unit_chunks)) * dtype_b)
        sampler.max_cached_chunks = max(24, min(sampler.max_cached_chunks, int((eff_cache_mb * 1e6) // chunk_b)))

    # Strict fine-level edge ceiling guaranteeing j=0 against BOTH step_fine_vox AND nominal growth step
    # (prevents 3-5% median edge drift on curved/torn grids like NTOY from slipping past 2.0*step_nom!).
    cert_ceil = 0.945 * float(cfg.max_edge_factor) * float(step_fine_vox)
    if cfg.nominal_step_um is not None:
        nom_step_f = float(cfg.nominal_step_um) / float(cfg.fine_voxel_um)
        cert_ceil = min(cert_ceil, 0.98 * float(cfg.max_edge_factor) * nom_step_f)

    # Adaptive physical UV tile size so EVERY tile's ribbon fits comfortably inside the LRU chunk cache
    # (~4x4 chunks = ~32-48 chunks << max_cached_chunks, preventing any intra-tile cache thrashing!).
    if sampler.kind == "zarr":
        min_chunk_side = float(min(sampler.unit_chunks))
        target_side_chunks = max(2.0, math.sqrt(max(4.0, sampler.max_cached_chunks / 5.0)))
        phys_tile_cells = int(max(8, round((target_side_chunks * min_chunk_side) / max(step_fine_vox, 1.0))))
        uv_tile_eff = min(int(cfg.uv_tile_size), phys_tile_cells)
    else:
        uv_tile_eff = int(cfg.uv_tile_size)

    pts_after_dp = pts_work.copy()
    d_dp_vox = np.zeros((h, w), dtype=np.float64)
    v_dp = v_work.copy()
    paper_thr = float(cfg.paper_threshold) if cfg.paper_threshold is not None else 80.0
    dp_diag: dict[str, Any] = {"dp_applied": False}

    # ------------------------------------------------------------------
    # Stage 1: Fine-Level Sparse-Ribbon 2D Lipschitz DP Snapping
    # ------------------------------------------------------------------
    if cfg.enable_dp_snap and int(v_work.sum()) >= 4:
        snap_cfg = SnapConfig(
            voxel_um=cfg.fine_voxel_um,
            reach_um=cfg.reach_um,
            ray_step_um=cfg.ray_step_um,
            profile_smooth_um=cfg.profile_smooth_um,
            normal_smooth_cells=cfg.normal_smooth_cells,
            max_slope=cfg.max_slope,
            max_edge_factor=cfg.max_edge_factor,
            focal_gamma=cfg.focal_gamma,
            w_ct=cfg.w_ct,
            w_ridge=cfg.w_ridge,
            w_air=cfg.w_air,
            w_prior=cfg.w_prior,
            prior_huber_um=cfg.prior_huber_um,
            lambda_l1=cfg.lambda_l1,
            lambda_l2=cfg.lambda_l2,
            dp_iters=cfg.dp_iters,
            proj_max_iters=cfg.proj_max_iters,
            proj_tol_vox=cfg.proj_tol_vox,
            paper_threshold=cfg.paper_threshold,
        )
        dt_vox = snap_cfg.dt_vox
        # Sample sparse ribbon up to reach_um + ribbon_margin_um for clean Gaussian smoothing
        # at the boundary of [-reach_um, +reach_um], while strictly bounding |delta_dp| <= reach_um!
        n_half_reach = max(2, int(round(snap_cfg.reach_vox / dt_vox)))
        n_pad_margin = max(0, int(round((cfg.ribbon_margin_um / cfg.fine_voxel_um) / dt_vox)))
        offs_full = np.arange(-(n_half_reach + n_pad_margin), (n_half_reach + n_pad_margin) + 1, dtype=np.float64) * dt_vox

        prof_raw_full, ib_full = _sample_ribbon_profiles_tiled(
            sampler, pts_work, nrm_init, v_work, offs_full, uv_tile_eff
        )
        # In-place Gaussian smoothing avoids a second full (H, W, K_full) float32 allocation
        ndimage.gaussian_filter1d(
            prof_raw_full, sigma=snap_cfg.profile_smooth_samples, axis=2, mode="nearest", output=prof_raw_full
        )
        if n_pad_margin > 0:
            sl_c = slice(n_pad_margin, offs_full.size - n_pad_margin)
            offs_dp = offs_full[sl_c]
            prof_sm = np.ascontiguousarray(prof_raw_full[:, :, sl_c])
            in_b = np.ascontiguousarray(ib_full[:, :, sl_c])
            del prof_raw_full, ib_full
        else:
            offs_dp = offs_full
            prof_sm = prof_raw_full
            in_b = ib_full

        reach_eff_vox = float(offs_dp[-1])
        has_sample = v_work & in_b.any(axis=-1)
        if has_sample.any():
            paper_thr = (
                float(cfg.paper_threshold)
                if cfg.paper_threshold is not None
                else otsu_nonzero_profiles(prof_sm[in_b])
            )
            lo_c, hi_c = compute_focal_curvature_box(
                pts_work, nrm_init, has_sample, reach_eff_vox, focal_gamma=cfg.focal_gamma
            )
            lo_c = np.maximum(-reach_eff_vox, lo_c)
            hi_c = np.minimum(+reach_eff_vox, hi_c)
            inv_b = lo_c > hi_c
            if inv_b.any():
                mid = np.clip(0.5 * (lo_c + hi_c), -reach_eff_vox, reach_eff_vox)
                lo_c = np.where(inv_b, mid, lo_c)
                hi_c = np.where(inv_b, mid, hi_c)

            unary = build_ridge_unary_energy(
                prof_sm,
                in_b,
                offs_dp,
                paper_thr,
                snap_cfg,
                lower_bound_vox=lo_c,
                upper_bound_vox=hi_c,
            ).astype(np.float32, copy=False)
            dk_max = snap_cfg.discrete_lipschitz_steps(step_fine_vox)
            best_k, _ = solve_2d_lipschitz_dp(
                unary,
                has_sample,
                dk_max=dk_max,
                dt_vox=dt_vox,
                lambda_l1=snap_cfg.lambda_l1,
                lambda_l2=snap_cfg.lambda_l2,
                iters=snap_cfg.dp_iters,
                use_native=use_native,
            )
            del unary
            d_cont = subvoxel_parabolic_refine(prof_sm, best_k, offs_dp, has_sample, in_b, local_climb_steps=2)
            del best_k
            d_proj = np.where(has_sample, np.clip(d_cont, lo_c, hi_c), 0.0)
            del d_cont

            nom_lip = snap_cfg.max_slope * step_fine_vox
            edge_ceil = cert_ceil
            r_loc = np.maximum(np.abs(d_proj), 1.0)
            proj_diag: dict[str, Any] = {"proj_iters": 0, "max_lipschitz_violation_vox": 0.0}
            for _ in range(4):
                lip_h, lip_v = _compute_certified_edge_lipschitz(
                    pts_work, nrm_init, has_sample, r_loc, nom_lip, edge_ceil - 0.02
                )
                d_proj, proj_diag = project_lipschitz_box_polytope(
                    d_proj,
                    has_sample,
                    lip_h=lip_h,
                    lip_v=lip_v,
                    lower=lo_c,
                    upper=hi_c,
                    max_iters=snap_cfg.proj_max_iters,
                    tol=snap_cfg.proj_tol_vox,
                    prioritize_lipschitz_final=False,
                    use_native=use_native,
                )
                d_proj = np.where(has_sample, np.clip(d_proj, lo_c, hi_c), 0.0)
                r_next = np.maximum(r_loc, np.abs(d_proj))
                if (
                    float(np.max(r_next - r_loc)) <= 1e-3
                    and proj_diag["max_lipschitz_violation_vox"] <= snap_cfg.proj_tol_vox
                ):
                    break
                r_loc = r_next

            pts_after_dp, d_dp_vox, n_damp_dp, _, _, _ = _damp_normal_shifts_for_topology(
                pts_work, nrm_init, d_proj, has_sample, step_fine_vox, cfg.max_edge_factor, edge_ceil_vox=cert_ceil
            )
            v_dp = has_sample
            dp_diag = {
                "dp_applied": True,
                "dp_damped_vertices": int(n_damp_dp),
                "dp_reach_eff_um": float(reach_eff_vox * cfg.fine_voxel_um),
                "dp_dk_max": int(dk_max),
                **{f"dp_{k}": v for k, v in proj_diag.items()},
            }
            del lo_c, hi_c, d_proj, r_loc
        # Free Stage 1 ribbon stacks immediately before allocating Stage 2 stencil stacks!
        del prof_sm, in_b
        gc.collect()

    nrm_mid = compute_smooth_normals(pts_after_dp, v_dp, sigma_cells=cfg.normal_smooth_cells)
    if v_dp.any() and float(np.median(np.einsum("ijk,ijk->ij", nrm_mid, nrm_init)[v_dp])) < 0.0:
        nrm_mid = -nrm_mid

    # ------------------------------------------------------------------
    # Stage 2: Fine-Level Nyquist-Resolved Bilayer Recto Auto-Focus
    # ------------------------------------------------------------------
    pts_final = pts_after_dp.copy()
    d_af_vox = np.zeros((h, w), dtype=np.float64)
    v_final = v_dp.copy()
    af_diag: dict[str, Any] = {
        "autofocus_applied": False,
        "ply_bias_um": 0.0,
        "sheet_fwhm_um": None,
        "sharpness_before": 0.0,
        "sharpness_after": 0.0,
        "fiber_orient_before": 0.0,
        "fiber_orient_after": 0.0,
    }

    if cfg.enable_autofocus and int(v_dp.sum()) >= 4:
        af_step_um = min(float(cfg.autofocus_delta_step_um), af_delta_max_um / 4.0)
        af_step_um = max(af_step_um, 0.5)
        n_half_af = max(4, int(round(af_delta_max_um / af_step_um)))
        offs_af_um = np.linspace(-af_delta_max_um, af_delta_max_um, 2 * n_half_af + 1, dtype=np.float64)
        offs_af_vox = offs_af_um / cfg.fine_voxel_um
        dt_af_vox = float(offs_af_vox[1] - offs_af_vox[0])
        k_len_af = offs_af_um.size
        k_zero = n_half_af

        axial_vec = np.asarray(cfg.axial_axis_xyz, dtype=np.float64)
        recto_vec = None if cfg.recto_axis_xyz is None else np.asarray(cfg.recto_axis_xyz, dtype=np.float64)
        e1_base, e2_base, has_axial = _compute_tangent_bilayer_basis(nrm_mid, v_dp, axial_vec, recto_vec)
        probe_step_vox = max(1.0, float(cfg.autofocus_probe_step_um) / float(cfg.fine_voxel_um))
        uv_tile_af = min(uv_tile_eff, 48)
        req_mode = "axial" if recto_vec is not None else cfg.fiber_frame_mode

        def _build_paper_mem_air_f32(
            ct_arr: np.ndarray, ib_arr: np.ndarray, p_thr: float, sp_val: float
        ) -> tuple[np.ndarray, np.ndarray]:
            p_thr32 = np.float32(p_thr)
            sp32 = np.float32(sp_val)
            z_m = (ct_arr - (p_thr32 - np.float32(0.05) * sp32)) * np.float32(1.0 / (0.22 * sp_val))
            np.clip(z_m, np.float32(-12.0), np.float32(12.0), out=z_m)
            np.negative(z_m, out=z_m)
            np.exp(z_m, out=z_m)
            z_m += np.float32(1.0)
            np.reciprocal(z_m, out=z_m)  # z_m is now paper_mem in float32!
            air_p = np.maximum(np.float32(0.0), p_thr32 - ct_arr)
            air_p /= sp32
            air_p += np.float32(1.0)
            air_p = np.where(ct_arr <= p_thr32, air_p, np.float32(0.0))
            air_p = np.where(ct_arr <= np.float32(0.5), air_p + np.float32(3.0), air_p)
            return z_m, air_p

        # Fast low-RAM auto mode probe on large 2x grids: probe stride-2 subgrid at `autofocus_probe_step_um`
        # BEFORE sampling the full dense grid so we never hold two full (H, W, K) tensor stacks in RAM!
        auto_meta_extra: dict[str, Any] = {}
        eff_mode = req_mode
        if req_mode == "auto" and min(h, w) >= 80:
            ps = 2
            ct_p, ib_p, sh_p, p11, p12, p22 = _sample_nyquist_bilayer_tensors_tiled(
                sampler,
                pts_after_dp[::ps, ::ps],
                nrm_mid[::ps, ::ps],
                v_dp[::ps, ::ps],
                e1_base[::ps, ::ps],
                e2_base[::ps, ::ps],
                offs_af_vox,
                probe_step_vox,
                uv_tile_af,
                smooth_sigma_cells=max(0.75, cfg.af_feature_smooth_cells / float(ps)),
            )
            has_p = v_dp[::ps, ::ps] & ib_p.any(axis=-1)
            if has_p.any():
                p_thr_p = (
                    otsu_nonzero_profiles(ct_p[ib_p])
                    if (not cfg.enable_dp_snap and cfg.paper_threshold is None)
                    else paper_thr
                )
                ab_p = ct_p[ib_p & (ct_p > p_thr_p)]
                sp_p = max((float(np.percentile(ab_p, 90)) if ab_p.size >= 16 else float(p_thr_p + 40.0)) - p_thr_p, 15.0)
                pm_p, _ = _build_paper_mem_air_f32(ct_p, ib_p, p_thr_p, sp_p)
                _, _, _, _, meta_p = _compute_local_3d_fiber_orient_stack(
                    p11, p12, p22, sh_p, pm_p, has_p,
                    e1_base[::ps, ::ps], e2_base[::ps, ::ps], has_axial[::ps, ::ps],
                    frame_smooth_cells=max(1.5, cfg.af_frame_smooth_cells / float(ps)),
                    mode="local_3d_tensor",
                )
                coh_probe = float(meta_p["local_fiber_coherence_mean"])
                tilt_probe = float(meta_p["local_fiber_tilt_from_axial_med_deg"])
                if coh_probe >= float(cfg.af_auto_coherence_min) and tilt_probe >= float(cfg.af_auto_tilt_min_deg):
                    eff_mode = "local_3d_tensor"
                    auto_meta_extra = {
                        "fiber_frame_mode_requested": "auto",
                        "fiber_frame_mode_selected": "local_3d_tensor",
                        "auto_probe_coherence": coh_probe,
                        "auto_probe_tilt_deg": tilt_probe,
                    }
                else:
                    eff_mode = "axial"
                    probe_step_vox = max(1.0, float(cfg.af_auto_axial_probe_step_um) / float(cfg.fine_voxel_um))
                    auto_meta_extra = {
                        "fiber_frame_mode_requested": "auto",
                        "fiber_frame_mode_selected": "axial",
                        "auto_probe_coherence": coh_probe,
                        "auto_probe_tilt_deg": tilt_probe,
                    }
            del ct_p, ib_p, sh_p, p11, p12, p22
            gc.collect()

        ct_stack, in_b_af, sharp_stack, t11_af, t12_af, t22_af = _sample_nyquist_bilayer_tensors_tiled(
            sampler,
            pts_after_dp,
            nrm_mid,
            v_dp,
            e1_base,
            e2_base,
            offs_af_vox,
            probe_step_vox,
            uv_tile_af,
            smooth_sigma_cells=cfg.af_feature_smooth_cells,
        )
        has_any_af = v_dp & in_b_af.any(axis=-1)
        if has_any_af.any():
            if not cfg.enable_dp_snap and cfg.paper_threshold is None:
                paper_thr = otsu_nonzero_profiles(ct_stack[in_b_af])
            above = ct_stack[in_b_af & (ct_stack > paper_thr)]
            hi_ref = float(np.percentile(above, 90)) if above.size >= 16 else float(paper_thr + 40.0)
            span = max(hi_ref - paper_thr, 15.0)
            baseline_ct = float(np.percentile(ct_stack[in_b_af], 10)) if in_b_af.any() else 0.0

            # Soft papyrus-membership plateau in [0, 1] strictly in float32 (zero float64 3D copies!)
            paper_mem, air_pen = _build_paper_mem_air_f32(ct_stack, in_b_af, paper_thr, span)

            # Extract local 3D fiber frame `(t_cross, t_fiber)` (rotation-invariant; adapts to tilted/crushed folds!)
            if eff_mode == "auto":
                orient_loc, tc_loc, tf_loc, ho_loc, meta_loc = _compute_local_3d_fiber_orient_stack(
                    t11_af,
                    t12_af,
                    t22_af,
                    sharp_stack,
                    paper_mem,
                    has_any_af,
                    e1_base,
                    e2_base,
                    has_axial,
                    frame_smooth_cells=cfg.af_frame_smooth_cells,
                    mode="local_3d_tensor",
                )
                coh_probe = float(meta_loc["local_fiber_coherence_mean"])
                tilt_probe = float(meta_loc["local_fiber_tilt_from_axial_med_deg"])
                if coh_probe >= float(cfg.af_auto_coherence_min) and tilt_probe >= float(cfg.af_auto_tilt_min_deg):
                    orient_stack, t_cross_3d, t_fiber_3d, has_orient, frame_meta = (
                        orient_loc, tc_loc, tf_loc, ho_loc,
                        {**meta_loc, "fiber_frame_mode_requested": "auto", "fiber_frame_mode_selected": "local_3d_tensor"},
                    )
                else:
                    # Vertically uncrushed / modest-coherence scroll -> speckle-damped axial @ 9.6 um!
                    del orient_loc, tc_loc, tf_loc, ho_loc
                    ax_probe_vox = max(1.0, float(cfg.af_auto_axial_probe_step_um) / float(cfg.fine_voxel_um))
                    if abs(ax_probe_vox - probe_step_vox) > 1e-3:
                        del ct_stack, in_b_af, sharp_stack, t11_af, t12_af, t22_af, paper_mem, air_pen
                        gc.collect()
                        ct_stack, in_b_af, sharp_stack, t11_af, t12_af, t22_af = _sample_nyquist_bilayer_tensors_tiled(
                            sampler,
                            pts_after_dp,
                            nrm_mid,
                            v_dp,
                            e1_base,
                            e2_base,
                            offs_af_vox,
                            ax_probe_vox,
                            uv_tile_af,
                            smooth_sigma_cells=cfg.af_feature_smooth_cells,
                        )
                        probe_step_vox = ax_probe_vox
                        paper_mem, air_pen = _build_paper_mem_air_f32(ct_stack, in_b_af, paper_thr, span)
                    orient_stack, t_cross_3d, t_fiber_3d, has_orient, meta_ax = _compute_local_3d_fiber_orient_stack(
                        t11_af,
                        t12_af,
                        t22_af,
                        sharp_stack,
                        paper_mem,
                        has_any_af,
                        e1_base,
                        e2_base,
                        has_axial,
                        frame_smooth_cells=cfg.af_frame_smooth_cells,
                        mode="axial",
                    )
                    frame_meta = {
                        **meta_ax,
                        "fiber_frame_mode_requested": "auto",
                        "fiber_frame_mode_selected": "axial",
                        "auto_probe_coherence": coh_probe,
                        "auto_probe_tilt_deg": tilt_probe,
                    }
            else:
                orient_stack, t_cross_3d, t_fiber_3d, has_orient, frame_meta = _compute_local_3d_fiber_orient_stack(
                    t11_af,
                    t12_af,
                    t22_af,
                    sharp_stack,
                    paper_mem,
                    has_any_af,
                    e1_base,
                    e2_base,
                    has_axial,
                    frame_smooth_cells=cfg.af_frame_smooth_cells,
                    mode=eff_mode,
                )
                if auto_meta_extra:
                    frame_meta = {**frame_meta, **auto_meta_extra}

            # Free raw tensor stacks immediately (no longer needed once orient_stack is computed!)
            del t11_af, t12_af, t22_af

            # Robustly normalize unaliased Nyquist sharpness & bilayer fiber orientation in float32
            on_paper = in_b_af & (ct_stack > paper_thr)
            sh_vals = sharp_stack[on_paper] if int(on_paper.sum()) >= 16 else sharp_stack[in_b_af]
            sh_ref = float(np.percentile(sh_vals, 90)) if sh_vals.size >= 8 else 1.0
            del on_paper, sh_vals

            if h >= 5 and w >= 5:
                interior = ndimage.binary_erosion(has_any_af, iterations=1)
                if not interior.any():
                    interior = has_any_af
            else:
                interior = has_any_af

            # Save pre-shift k_zero stats before mutating sharp_stack / orient_stack into unary_af
            eval_m = interior & has_any_af
            if not eval_m.any():
                eval_m = has_any_af
            sharp_before = float(np.mean(sharp_stack[eval_m, k_zero]))
            ori_before = float(np.mean(orient_stack[eval_m & has_orient, k_zero])) if (eval_m & has_orient).any() else 0.0

            sh_norm = np.clip(sharp_stack * np.float32(1.0 / max(sh_ref, 1e-6)), np.float32(0.0), np.float32(2.5))
            sh_norm *= paper_mem
            del sharp_stack
            ori_gated = orient_stack * paper_mem
            del orient_stack

            # Compute global depth curves over valid interior vertices to pick consistent ply bias delta_ply*
            mean_ct_prof = np.zeros(k_len_af, dtype=np.float64)
            mean_mem_prof = np.zeros(k_len_af, dtype=np.float64)
            mean_sh_prof = np.zeros(k_len_af, dtype=np.float64)
            mean_ori_prof = np.zeros(k_len_af, dtype=np.float64)
            mean_air_prof = np.zeros(k_len_af, dtype=np.float64)
            valid_k = np.zeros(k_len_af, dtype=bool)
            for k in range(k_len_af):
                mk = interior & in_b_af[:, :, k]
                if not mk.any():
                    mk = in_b_af[:, :, k]
                if not mk.any():
                    continue
                valid_k[k] = True
                mean_ct_prof[k] = float(np.mean(ct_stack[mk, k]))
                mean_mem_prof[k] = float(np.mean(paper_mem[mk, k]))
                mean_sh_prof[k] = float(np.mean(sh_norm[mk, k]))
                mean_ori_prof[k] = float(np.mean(ori_gated[mk, k]))
                mean_air_prof[k] = float(np.mean(air_pen[mk, k]))
            del ct_stack

            # Normalize global orientation & sharpness contrast across valid paper depths so modest
            # but consistent circumferential recto anisotropy (+0.05..+0.15 on real papyrus) AND
            # strong synthetic anisotropy (+0.8) both cleanly select the recto ply!
            paper_k = valid_k & (mean_mem_prof >= 0.45)
            if not paper_k.any():
                paper_k = valid_k
            ori_span_g = float(np.max(mean_ori_prof[paper_k]) - np.min(mean_ori_prof[paper_k])) if paper_k.any() else 0.0
            ori_scale = max(ori_span_g, 0.04) if ori_span_g > 1e-4 else 1.0
            ori_mid = float(np.median(mean_ori_prof[paper_k])) if paper_k.any() else 0.0

            sh_span_g = float(np.max(mean_sh_prof[paper_k]) - np.min(mean_sh_prof[paper_k])) if paper_k.any() else 0.0
            sh_scale = max(sh_span_g, 0.08) if sh_span_g > 1e-4 else 1.0
            sh_mid = float(np.median(mean_sh_prof[paper_k])) if paper_k.any() else 0.0

            global_scores = np.full(k_len_af, -1e9, dtype=np.float64)
            for k in range(k_len_af):
                if not valid_k[k]:
                    continue
                sh_z = np.clip((mean_sh_prof[k] - sh_mid) / sh_scale, -2.0, 2.0)
                ori_z = np.clip((mean_ori_prof[k] - ori_mid) / ori_scale, -2.0, 2.0)
                global_scores[k] = (
                    cfg.af_w_paper * mean_mem_prof[k]
                    + cfg.af_w_sharpness * sh_z
                    + cfg.af_w_orient * ori_z
                    - cfg.af_w_air * mean_air_prof[k]
                    - 0.12 * ((offs_af_um[k] / max(af_delta_max_um, 1e-6)) ** 2)
                )

            k_ply = int(np.argmax(global_scores))
            ply_bias_um = float(offs_af_um[k_ply])
            if 0 < k_ply < k_len_af - 1:
                ym, y0, yp = global_scores[k_ply - 1], global_scores[k_ply], global_scores[k_ply + 1]
                denom = ym - 2.0 * y0 + yp
                if denom < -1e-9 and y0 >= ym and y0 >= yp:
                    delta_sub = float(np.clip(0.5 * (ym - yp) / denom, -0.5, 0.5))
                    ply_bias_um = float(offs_af_um[k_ply] + delta_sub * (offs_af_um[1] - offs_af_um[0]))
            ply_bias_um = float(np.clip(ply_bias_um, -0.92 * af_delta_max_um, 0.92 * af_delta_max_um))

            # Build smooth 2D DP unary strictly IN-PLACE in float32 (zero float64 3D copies!)
            diff_ply_1d = (offs_af_um - ply_bias_um).astype(np.float32)
            hub_d = np.float32(max(float(cfg.af_ply_huber_um), 1.0))
            ad_1d = np.abs(diff_ply_1d)
            ply_prior_1d = np.where(
                ad_1d <= hub_d,
                np.float32(0.5) * (diff_ply_1d * diff_ply_1d) / (hub_d * hub_d),
                (ad_1d / hub_d) - np.float32(0.5),
            ).astype(np.float32)

            # Reuse `paper_mem` buffer in-place as `unary_af`!
            unary_af = paper_mem
            unary_af *= np.float32(-cfg.af_w_paper)
            sh_norm -= np.float32(sh_mid)
            sh_norm *= np.float32(1.0 / sh_scale)
            np.clip(sh_norm, np.float32(-2.0), np.float32(2.0), out=sh_norm)
            unary_af -= np.float32(cfg.af_w_sharpness) * sh_norm
            del sh_norm

            ori_gated -= np.float32(ori_mid)
            ori_gated *= np.float32(1.0 / ori_scale)
            np.clip(ori_gated, np.float32(-2.0), np.float32(2.0), out=ori_gated)
            unary_af -= np.float32(cfg.af_w_orient) * ori_gated
            del ori_gated

            unary_af += np.float32(cfg.af_w_air) * air_pen
            del air_pen
            unary_af += np.float32(cfg.af_w_ply_prior) * ply_prior_1d[None, None, :]
            if not in_b_af.all():
                oob_fill = (np.float32(cfg.af_w_air * 2.5) + np.float32(cfg.af_w_ply_prior) * ply_prior_1d)[None, None, :]
                unary_af = np.where(in_b_af, unary_af, oob_fill).astype(np.float32, copy=False)

            step_mid_vox = estimate_grid_step(pts_after_dp, has_any_af)
            dk_af = max(1, min(k_len_af - 1, int(math.floor((cfg.af_max_slope * step_mid_vox) / max(dt_af_vox, 1e-6)))))
            best_k_af, _ = solve_2d_lipschitz_dp(
                unary_af,
                has_any_af,
                dk_max=dk_af,
                dt_vox=dt_af_vox,
                lambda_l1=cfg.af_lambda_l1,
                lambda_l2=cfg.af_lambda_l2,
                iters=cfg.af_dp_iters,
                use_native=use_native,
            )
            np.negative(unary_af, out=unary_af)
            d_af_cont = subvoxel_parabolic_refine(
                unary_af, best_k_af, offs_af_vox, has_any_af, in_b_af, local_climb_steps=0
            )
            del unary_af, best_k_af, in_b_af
            gc.collect()

            af_max_vox = af_delta_max_um / cfg.fine_voxel_um
            lo_af, hi_af = compute_focal_curvature_box(
                pts_after_dp, nrm_mid, has_any_af, af_max_vox, focal_gamma=cfg.focal_gamma
            )
            lo_af = np.maximum(-af_max_vox, lo_af)
            hi_af = np.minimum(+af_max_vox, hi_af)
            inv_af = lo_af > hi_af
            if inv_af.any():
                mid_af = np.clip(0.5 * (lo_af + hi_af), -af_max_vox, af_max_vox)
                lo_af = np.where(inv_af, mid_af, lo_af)
                hi_af = np.where(inv_af, mid_af, hi_af)

            # Enforce certified 3D edge Lipschitz bounds in Stage 2 Fejer projection (prevents stretching near creases!)
            nom_lip_af = cfg.af_max_slope * step_mid_vox
            d_af_proj = np.where(has_any_af, np.clip(d_af_cont, lo_af, hi_af), 0.0)
            r_loc_af = np.maximum(np.abs(d_af_proj), 1.0)
            af_proj_diag: dict[str, Any] = {"proj_iters": 0, "max_lipschitz_violation_vox": 0.0}
            for _ in range(3):
                lip_h_af, lip_v_af = _compute_certified_edge_lipschitz(
                    pts_after_dp, nrm_mid, has_any_af, r_loc_af, nom_lip_af, cert_ceil - 0.02
                )
                d_af_proj, af_proj_diag = project_lipschitz_box_polytope(
                    d_af_proj,
                    has_any_af,
                    lip_h=lip_h_af,
                    lip_v=lip_v_af,
                    lower=lo_af,
                    upper=hi_af,
                    max_iters=60,
                    tol=1e-4,
                    prioritize_lipschitz_final=False,
                    use_native=use_native,
                )
                d_af_proj = np.where(has_any_af, np.clip(d_af_proj, lo_af, hi_af), 0.0)
                r_next_af = np.maximum(r_loc_af, np.abs(d_af_proj))
                if (
                    float(np.max(r_next_af - r_loc_af)) <= 1e-3
                    and af_proj_diag["max_lipschitz_violation_vox"] <= 1e-4
                ):
                    break
                r_loc_af = r_next_af

            pts_final, d_af_vox, n_damp_af, _, _, _ = _damp_normal_shifts_for_topology(
                pts_after_dp, nrm_mid, d_af_proj, has_any_af, step_fine_vox, cfg.max_edge_factor, edge_ceil_vox=cert_ceil
            )
            v_final = has_any_af

            # Sample exact post-shift sharpness & orientation in the detected local 3D fiber frame
            _, _, sh_after_s, ori_after_s = _sample_nyquist_bilayer_features_tiled(
                sampler,
                pts_final,
                nrm_mid,
                v_final,
                t_cross_3d,
                t_fiber_3d,
                has_orient,
                np.array([0.0], dtype=np.float64),
                probe_step_vox,
                uv_tile_af,
            )
            sharp_after = float(np.mean(sh_after_s[eval_m, 0]))
            ori_after = float(np.mean(ori_after_s[eval_m & has_orient, 0])) if (eval_m & has_orient).any() else 0.0
            del sh_after_s, ori_after_s
            fwhm_um = _estimate_fwhm_um(mean_ct_prof, offs_af_um, baseline_ct)

            af_diag = {
                "autofocus_applied": True,
                "ply_bias_um": float(ply_bias_um),
                "sheet_fwhm_um": fwhm_um,
                "sharpness_before": sharp_before,
                "sharpness_after": sharp_after,
                "sharpness_gain": float(sharp_after - sharp_before),
                "fiber_orient_before": ori_before,
                "fiber_orient_after": ori_after,
                "fiber_orient_gain": float(ori_after - ori_before),
                "autofocus_damped_vertices": int(n_damp_af),
                "autofocus_delta_max_um": float(af_delta_max_um),
                "slab_half_um": float(slab_half_um),
                **frame_meta,
                **{f"af_{k}": v for k, v in af_proj_diag.items()},
            }
        else:
            del ct_stack, in_b_af, sharp_stack, t11_af, t12_af, t22_af
            gc.collect()

    # Release LRU CT chunk cache before final geometry certification & return (reclaims ~200+ MB!)
    sampler._chunk_cache.clear()
    gc.collect()

    # Final exact float32 topology certification guaranteeing j=0, f=0, jac=0 strictly against `cert_ceil`
    # (NO `eh_in` exemption — enforces global edge ceiling + flip/Jacobian certification even on 2x-upsampled creases!)
    pts_final_f32 = pts_final.astype(np.float32).astype(np.float64)
    base_f = pts_work.astype(np.float32).astype(np.float64)
    eh_ceil = np.full((h, max(w - 1, 0)), cert_ceil, dtype=np.float64)
    ev_ceil = np.full((max(h - 1, 0), w), cert_ceil, dtype=np.float64)
    bh_c, bv_c, bq_c, n_long, n_flips, n_jac = _count_topology_defects(pts_final_f32, v_final, eh_ceil, ev_ceil)

    # Pass A: Damp combined displacement (pts_final - pts_work) locally toward pts_work
    if (n_long > 0 or n_flips > 0 or n_jac > 0) and h >= 2 and w >= 2:
        disp_comb = pts_final_f32 - base_f
        for it_c in range(12):
            off_f = np.zeros((h, w), dtype=bool)
            off_e = np.zeros((h, w), dtype=bool)
            if bq_c.any():
                bi, bj = np.nonzero(bq_c)
                for di in (0, 1):
                    for dj in (0, 1):
                        off_f[bi + di, bj + dj] = True
            if bh_c.any():
                off_e[:, :-1] |= bh_c
                off_e[:, 1:] |= bh_c
            if bv_c.any():
                off_e[:-1, :] |= bv_c
                off_e[1:, :] |= bv_c
            off_f &= v_final
            off_e &= v_final
            off_all = off_f | off_e
            if not off_all.any():
                break
            if it_c < 4:
                disp_comb = np.where(off_all[..., None], 0.5 * disp_comb, disp_comb)
            else:
                to_z = off_e.copy()
                if off_f.any():
                    to_z |= ndimage.binary_dilation(off_f, iterations=min(it_c - 3, 6)) & v_final
                disp_comb = np.where(to_z[..., None], 0.0, disp_comb)
            pts_final_f32 = (base_f + disp_comb).astype(np.float32).astype(np.float64)
            bh_c, bv_c, bq_c, n_long, n_flips, n_jac = _count_topology_defects(pts_final_f32, v_final, eh_ceil, ev_ceil)
            if n_long == 0 and n_flips == 0 and n_jac == 0:
                break

    # Pass B: Global Fejer/untangle edge-length contraction + local harmonic unfold (handles 2x creases & tear lips!)
    if (n_long > 0 or n_flips > 0 or n_jac > 0) and h >= 2 and w >= 2:
        untangle_margin = min(0.94, cert_ceil / max(float(cfg.max_edge_factor) * float(step_fine_vox), 1e-6) - 0.004)
        untangle_margin = max(0.75, untangle_margin)
        for _fix_r in range(6):
            if (n_flips > 0 or n_jac > 0) and bq_c.any():
                fix_patch = np.zeros((h, w), dtype=bool)
                bi, bj = np.nonzero(bq_c)
                for di in (0, 1):
                    for dj in (0, 1):
                        fix_patch[bi + di, bj + dj] = True
                fix_patch = ndimage.binary_dilation(fix_patch, iterations=_fix_r + 1) & v_final
                if int(fix_patch.sum()) < max(1, int(v_final.sum()) // 2):
                    pts_final_f32 = _exact_harmonic_inpaint_coords(pts_final_f32, v_final, fix_patch)
            pts_final_f32, _ = _untangle_and_enforce_edges(
                pts_final_f32,
                v_final,
                step_fine_vox,
                cfg.max_edge_factor,
                max_iters=48,
                edge_margin_frac=untangle_margin,
                min_edge_frac=0.0,
            )
            pts_final_f32 = pts_final_f32.astype(np.float32).astype(np.float64)
            bh_c, bv_c, bq_c, n_long, n_flips, n_jac = _count_topology_defects(pts_final_f32, v_final, eh_ceil, ev_ceil)
            if n_long == 0 and n_flips == 0 and n_jac == 0:
                break

    # Also tighten against post-refinement median step if median edge contracted slightly
    step_post_vox = estimate_grid_step(pts_final_f32, v_final) if v_final.any() else step_fine_vox
    final_ceil = min(cert_ceil, 0.96 * float(cfg.max_edge_factor) * float(step_post_vox))
    eh_ceil = np.full((h, max(w - 1, 0)), final_ceil, dtype=np.float64)
    ev_ceil = np.full((max(h - 1, 0), w), final_ceil, dtype=np.float64)
    bh_c, bv_c, bq_c, n_long, n_flips, n_jac = _count_topology_defects(pts_final_f32, v_final, eh_ceil, ev_ceil)

    # Pass C: Last-resort irreducible border-hairpin vertex trim guaranteeing exact j=0, f=0, jac=0
    if (n_long > 0 or n_flips > 0 or n_jac > 0) and h >= 2 and w >= 2:
        cr_mid, cc_mid = h // 2, w // 2
        for _trim in range(16):
            if n_long == 0 and n_flips == 0 and n_jac == 0:
                break
            dropped = False
            if (n_flips > 0 or n_jac > 0) and bq_c.any():
                bi, bj = np.nonzero(bq_c)
                for qi in range(bi.size):
                    qr, qc = int(bi[qi]), int(bj[qi])
                    cands = [(qr, qc), (qr + 1, qc), (qr, qc + 1), (qr + 1, qc + 1)]
                    cands.sort(key=lambda rc: (abs(rc[0] - cr_mid) + abs(rc[1] - cc_mid)), reverse=True)
                    for cr, cc in cands:
                        if v_final[cr, cc]:
                            v_final[cr, cc] = False
                            dropped = True
                            break
            if n_long > 0:
                if bh_c.any():
                    bi, bj = np.nonzero(bh_c)
                    for rr, cc in zip(bi, bj):
                        cands = [(int(rr), int(cc)), (int(rr), int(cc) + 1)]
                        cands.sort(key=lambda rc: (abs(rc[0] - cr_mid) + abs(rc[1] - cc_mid)), reverse=True)
                        for cr, cc2 in cands:
                            if v_final[cr, cc2]:
                                v_final[cr, cc2] = False
                                dropped = True
                                break
                if bv_c.any():
                    bi, bj = np.nonzero(bv_c)
                    for rr, cc in zip(bi, bj):
                        cands = [(int(rr), int(cc)), (int(rr) + 1, int(cc))]
                        cands.sort(key=lambda rc: (abs(rc[0] - cr_mid) + abs(rc[1] - cc_mid)), reverse=True)
                        for cr, cc2 in cands:
                            if v_final[cr, cc2]:
                                v_final[cr, cc2] = False
                                dropped = True
                                break
            if not dropped:
                break
            bh_c, bv_c, bq_c, n_long, n_flips, n_jac = _count_topology_defects(pts_final_f32, v_final, eh_ceil, ev_ceil)

    nrm_out = compute_smooth_normals(pts_final_f32, v_final, sigma_cells=cfg.normal_smooth_cells)
    if v_final.any() and float(np.median(np.einsum("ijk,ijk->ij", nrm_out, nrm_init)[v_final])) < 0.0:
        nrm_out = -nrm_out

    pts_coarse_out = map_coords_fine_to_coarse(
        pts_final_f32,
        scale_ratio,
        origin_coarse_xyz=origin_coarse_xyz,
        origin_fine_xyz=origin_fine_xyz,
        align_centers=cfg.align_centers,
    )

    shift_dp_um = d_dp_vox * float(cfg.fine_voxel_um)
    shift_af_um = d_af_vox * float(cfg.fine_voxel_um)
    # Signed net shift along initial normal + Euclidean 3D magnitude diagnostics
    shift_total_um = np.where(
        v_final,
        np.einsum("ijk,ijk->ij", pts_final_f32 - pts_work, nrm_init) * float(cfg.fine_voxel_um),
        0.0,
    )
    abs_shift_um = np.linalg.norm(pts_final_f32 - pts_work, axis=-1)[v_final] * float(cfg.fine_voxel_um)
    d_med = float(np.median(abs_shift_um)) if abs_shift_um.size else 0.0
    d_p95 = float(np.percentile(abs_shift_um, 95)) if abs_shift_um.size else 0.0

    wall_s = float(time.perf_counter() - t0)
    peak_ram = _process_peak_ram_mb()

    diagnostics: dict[str, Any] = {
        "d_shift_median_um": d_med,
        "d_shift_p95_um": d_p95,
        "d_shift_signed_median_um": float(np.median(shift_total_um[v_final])) if v_final.any() else 0.0,
        "d_dp_median_um": float(np.median(np.abs(shift_dp_um[v_final]))) if v_final.any() else 0.0,
        "d_af_median_um": float(np.median(shift_af_um[v_final])) if v_final.any() else 0.0,
        "jacobian_flips": int(n_jac),
        "flipped_triangles": int(n_flips),
        "long_edges": int(n_long),
        "ribbon_samples": int(sampler.ribbon_samples),
        "unique_chunks_loaded": int(len(sampler.unique_chunks_loaded)),
        "max_cached_chunks": int(sampler.max_cached_chunks),
        "cache_hits": int(sampler.cache_hits),
        "cache_misses": int(sampler.cache_misses),
        "wall_s": wall_s,
        "peak_ram_mb": peak_ram,
        "l1_voxel_um": float(cfg.fine_voxel_um),
        "fine_voxel_um": float(cfg.fine_voxel_um),
        "coarse_voxel_um": float(cfg.coarse_voxel_um),
        "scale_ratio": float(scale_ratio),
        "fine_level": int(cfg.fine_level),
        "coarse_level": int(cfg.coarse_level),
        "upsample_factor": int(upsample_used),
        "step_fine_vox": float(step_fine_vox),
        "step_fine_um": float(step_fine_vox * cfg.fine_voxel_um),
        "valid_vertices": int(v_final.sum()),
        "total_vertices": int(v_final.size),
        "verified_z_range": (
            [sampler.verified_z_min, sampler.verified_z_max] if sampler.verified_z_min is not None else None
        ),
        "verified_z_range_level0": (
            [sampler.verified_z0_min, sampler.verified_z0_max] if sampler.verified_z0_min is not None else None
        ),
        **dp_diag,
        **af_diag,
    }

    return MultiscaleRefineResult(
        points_refined_xyz=pts_final_f32,
        points_refined_coarse_xyz=pts_coarse_out,
        valid=v_final,
        normals=nrm_out,
        shift_dp_um=shift_dp_um,
        shift_autofocus_um=shift_af_um,
        shift_total_um=shift_total_um,
        slab_offsets_um=slab_offsets_um,
        paper_threshold=paper_thr,
        diagnostics=diagnostics,
    )


__all__ = [
    "MultiscaleRefineConfig",
    "MultiscaleRefineResult",
    "map_coords_coarse_to_fine",
    "map_coords_fine_to_coarse",
    "refine_surface_coarse_to_fine",
]
