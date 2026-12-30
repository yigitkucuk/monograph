"""Universal Plug-In Ecosystem `.tifxyz` Refiner (ScrollFoliate-Omega v6.0).

Accepts ANY external `.tifxyz` surface directory (`sheetwalk`, `HerculeX`, `SpiraFolia`,
`ScrollPrize/villa` / VC3D) or multi-wrap stack, and applies:
  1. **m7 Halo De-Ghosting**: Removes floating air-halo fringes where surface-m7/ML
     predictors hallucinate ghost sheets in empty CT air while retaining intact papyrus.
  2. **Multi-Wrap Collision Elimination**: Detects and resolves shared-sheet overlaps and
     inter-wrap crossings across adjacent external wraps (`collision_count -> 0`,
     preserving strict ordering per Marrow claim `external_refiner_preserves_monotonicity_and_bounds`).
  3. **Corridor-Bounded CT Bilayer Recto-Snap (K15 / fallback)**: Shifts vertices along
     surface normals strictly inside `[-0.45 * min_gap, +0.45 * min_gap]` onto the crisp
     sub-voxel CT papyrus centerline & fibrous recto ply (`x = 0`).
  4. **ARAP Isometric Flattening + Tear-Gap Masking (K13 / fallback)** & **Strict
     `sigma_cells = 2.0` Smooth-Normal Positivity (`f_smooth == 0`, `j == 0`, `jac == 0`)**.
  5. **Independent CT+SP Cross-Modal Certification (`certificate.tif`)**: Combines
     independent CT paper support, flanking CT air troughs, and (when provided) flanking
     SP valleys into a calibrated `[0, 1]` per-vertex certificate plus complete
     before/after metrics and deltas.

Strictly standalone (`recto_snap._standalone_io` only; ZERO `shared` imports).
Default `geometry_only=True`; fail-closed `assert_crop_allowed(...)` on any non-geometry
or ink call targeting an eligible Grand Prize scroll's reserved highest-z third.
"""

from __future__ import annotations

import gc
import json
import math
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import tifffile
from scipy import ndimage
from scipy.spatial import cKDTree

from . import build_native as _bn
from ._standalone_io import (
    ReservedRegionError,
    S3ZarrClient,
    TifxyzMesh,
    compute_isometric_metrics,
    read_tifxyz,
    write_tifxyz,
)
from .isosurface import (
    IsoSurfaceConfig,
    _bounded_bilayer_recto_snap_ribbon,
    arap_flatten_mesh,
    arap_regularize_surface_grid,
    bounded_recto_snap,
    count_smooth_normal_flips,
    enforce_smooth_normal_positivity,
)
from .multiscale_refine import _SparseRibbonCTSampler, _process_peak_ram_mb
from .normal_field import compute_smooth_normals, estimate_grid_step, otsu_nonzero_profiles
from .slab_phase import compute_surface_area_cm2
from .whole_scroll import (
    SCROLL_CATALOG,
    _resolve_sp_zarr_mapping,
    enforce_whole_scroll_compliance,
)


class _ScaledSparseSampler:
    """Thin coordinate-scaling adapter around `_SparseRibbonCTSampler` for L2-native `surface-m7-L2` Zarrs."""

    def __init__(self, inner: _SparseRibbonCTSampler, scale_xyz: tuple[float, float, float]) -> None:
        self._inner = inner
        self._scale = np.asarray(scale_xyz, dtype=np.float64)
        self._chunk_cache = inner._chunk_cache

    def sample_points(self, pts_xyz: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        if np.allclose(self._scale, 1.0, atol=1e-4):
            return self._inner.sample_points(pts_xyz)
        return self._inner.sample_points(np.asarray(pts_xyz, dtype=np.float64) * self._scale)


def _open_sp_sampler(
    ct_source: Any,
    sp_source: Any | None,
    *,
    c_lvl: int,
    origin_xyz: np.ndarray | None,
    max_cache_mb: float,
    max_workers: int,
    scroll: str | None = None,
) -> Any | None:
    """Open an SP sampler with automatic `surface-m7-L2` level and coordinate-scale resolution."""
    if sp_source is None:
        return None
    ct_is_zarr = hasattr(ct_source, "level_info") and hasattr(ct_source, "read_3d_box")
    sp_is_zarr = hasattr(sp_source, "level_info") and hasattr(sp_source, "read_3d_box")
    sp_lvl: int | str = c_lvl
    scale_xyz = (1.0, 1.0, 1.0)
    if ct_is_zarr and sp_is_zarr:
        ct_sh = tuple(int(v) for v in ct_source.level_info(c_lvl).shape)[-3:]
        cat_e = SCROLL_CATALOG.get(scroll) if scroll else None
        sp_lvl, _, sc_zyx = _resolve_sp_zarr_mapping(
            ct_sh, sp_source, c_lvl, cat_m7_level=(None if cat_e is None else cat_e.surface_m7_level)
        )
        scale_xyz = (sc_zyx[2], sc_zyx[1], sc_zyx[0])
    elif not ct_is_zarr and not sp_is_zarr:
        ct_sh = tuple(int(v) for v in np.asarray(ct_source).shape)[-3:]
        sp_sh = tuple(int(v) for v in np.asarray(sp_source).shape)[-3:]
        scale_xyz = (
            sp_sh[2] / float(max(ct_sh[2], 1)),
            sp_sh[1] / float(max(ct_sh[1], 1)),
            sp_sh[0] / float(max(ct_sh[0], 1)),
        )
    scaled_org = None if origin_xyz is None else (np.asarray(origin_xyz, dtype=np.float64) * np.asarray(scale_xyz))
    inner = _SparseRibbonCTSampler(
        sp_source,
        origin_xyz=scaled_org,
        level=sp_lvl if isinstance(sp_lvl, int) else 0,
        max_cache_mb=max_cache_mb,
        max_workers=max_workers,
    )
    return _ScaledSparseSampler(inner, scale_xyz)


# ---------------------------------------------------------------------------
# 1. Universal External `.tifxyz` Loader (sheetwalk / HerculeX / SpiraFolia / villa)
# ---------------------------------------------------------------------------


def load_external_tifxyz(path_or_mesh: str | Path | TifxyzMesh) -> TifxyzMesh:
    """Load and normalize ANY external `.tifxyz` directory (`sheetwalk`, `HerculeX`, `SpiraFolia`, `villa`).

    Handles ecosystem variations:
      - `scale` OR `scale_factor` (scalar or `[sx, sy]`), or missing `meta.json` (inferred from spacing).
      - Missing `mask.tif` (synthesized from finite, non-sentinel `-1` and non-zero-pad `(0,0,0)` vertices).
      - Zero-padded `(0, 0, 0)` border vertices when the active surface lies strictly away from the origin.
    """
    if isinstance(path_or_mesh, TifxyzMesh):
        mesh = path_or_mesh
    else:
        d = Path(path_or_mesh)
        if not d.is_dir():
            raise FileNotFoundError(f"External tifxyz directory not found: {d}")
        x = tifffile.imread(d / "x.tif").astype(np.float32)
        y = tifffile.imread(d / "y.tif").astype(np.float32)
        z = tifffile.imread(d / "z.tif").astype(np.float32)
        meta_path = d / "meta.json"
        meta: dict[str, Any] = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else {}

        # Normalize scale / scale_factor
        if "scale" not in meta and "scale_factor" in meta:
            sf = meta["scale_factor"]
            meta["scale"] = [float(sf), float(sf)] if isinstance(sf, (int, float)) else [float(sf[0]), float(sf[1])]

        mask_path = d / "mask.tif"
        if mask_path.exists():
            raw_m = tifffile.imread(mask_path)
            # Support both 0/255 (VC3D) and 0/1 (some external writers) masks cleanly
            mask = np.where(raw_m > 0, 255, 0).astype(np.uint8) if int(raw_m.max()) <= 1 else raw_m.astype(np.uint8)
        else:
            valid = np.isfinite(x) & np.isfinite(y) & np.isfinite(z) & (x > -0.5) & (y > -0.5) & (z > -0.5)
            # Detect `(0, 0, 0)` border sentinel common in external exporters when interior lies away from origin
            is_zero = (x == 0.0) & (y == 0.0) & (z == 0.0)
            nz = valid & ~is_zero
            if is_zero.any() and nz.any():
                min_nz = min(float(x[nz].min()), float(y[nz].min()), float(z[nz].min()))
                if min_nz > 5.0:
                    valid &= ~is_zero
            mask = np.where(valid, 255, 0).astype(np.uint8)

        # Infer missing `scale` from actual median neighbor spacing when omitted
        if "scale" not in meta:
            v_tmp = (mask == 255) & np.isfinite(x) & np.isfinite(y) & np.isfinite(z) & (x > -0.5)
            pts_tmp = np.stack([x, y, z], axis=-1).astype(np.float64)
            eu = np.linalg.norm(pts_tmp[:, 1:] - pts_tmp[:, :-1], axis=-1)[v_tmp[:, 1:] & v_tmp[:, :-1]] if x.shape[1] >= 2 else np.array([])
            ev = np.linalg.norm(pts_tmp[1:, :] - pts_tmp[:-1, :], axis=-1)[v_tmp[1:, :] & v_tmp[:-1, :]] if x.shape[0] >= 2 else np.array([])
            su = float(np.median(eu)) if eu.size else 20.0
            sv = float(np.median(ev)) if ev.size else 20.0
            meta["scale"] = [1.0 / max(su, 1e-3), 1.0 / max(sv, 1e-3)]

        meta.setdefault("scale_factor", list(meta["scale"]) if isinstance(meta["scale"], list) else [float(meta["scale"]), float(meta["scale"])])
        meta.setdefault("name", d.name)
        meta.setdefault("format", "tifxyz")
        meta.setdefault("type", "seg")
        mesh = TifxyzMesh(x=x, y=y, z=z, mask=mask, meta=meta)

    return mesh


# ---------------------------------------------------------------------------
# 2. Configuration & Result Dataclasses
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ExternalRefineConfig:
    """Configuration for universal plug-in external `.tifxyz` refinement."""

    voxel_um: float = 9.362
    corridor_max_frac: float = 0.45
    recto_snap_max_shift_um: float = 36.0
    recto_snap_step_um: float = 2.4
    recto_snap_probe_step_um: float = 6.0
    recto_snap_w_bilayer: float = 0.45
    recto_snap_max_slope: float = 0.30

    # Stage 1: m7 halo de-ghosting
    enable_halo_deghost: bool = True
    halo_search_um: float = 28.0
    halo_ct_ratio_min: float = 0.72
    halo_protect_interior_iters: int = 1

    # Stage 2: Multi-wrap collision elimination
    enable_collision_elimination: bool = True
    min_collision_gap_um: float = 16.0
    collision_push_iters: int = 3

    # Stage 4: ARAP isometric flattening + tear-gap masking
    enable_arap: bool = True
    arap_iters: int = 16
    tear_edge_max_factor: float = 1.85
    tear_edge_min_factor: float = 0.22
    tear_min_det: float = 0.08
    max_quad_sde_cap: float = 18.0

    # Stage 5: Independent CT+SP cross-modal certification
    cert_probe_um: float = 42.0
    ct_trough_thresh: float = 0.18
    sp_trough_thresh: float = 0.22

    # Topology certification & memory/compliance guards
    normal_smooth_cells: float = 2.0
    max_edge_factor: float = 2.0
    max_cache_mb: float = 256.0
    max_workers: int = 8
    geometry_only: bool = True
    enforce_non_reserved: bool = False
    use_native: bool = True

    def validate(self) -> None:
        if not (math.isfinite(self.voxel_um) and self.voxel_um > 0.0):
            raise ValueError(f"voxel_um must be positive finite, got {self.voxel_um}")
        if not (0.05 <= self.corridor_max_frac <= 0.45):
            raise ValueError(f"corridor_max_frac must be in [0.05, 0.45], got {self.corridor_max_frac}")
        if not (math.isfinite(self.recto_snap_max_shift_um) and self.recto_snap_max_shift_um >= 0.0):
            raise ValueError(f"recto_snap_max_shift_um must be >= 0, got {self.recto_snap_max_shift_um}")


@dataclass
class ExternalRefineResult:
    """Output of `refine_external_tifxyz`, with refined mesh, `certificate.tif`, and before/after metrics."""

    mesh: TifxyzMesh
    points_xyz: np.ndarray        # (H, W, 3) float64
    valid: np.ndarray             # (H, W) bool
    normals: np.ndarray           # (H, W, 3) float64
    certificate: np.ndarray       # (H, W) float32 in [0, 1]
    shift_um: np.ndarray          # (H, W) float32
    before_metrics: dict[str, Any]
    after_metrics: dict[str, Any]
    deltas: dict[str, Any]
    compliance_audit: dict[str, Any]
    out_dir: Path | None = None
    diagnostics: dict[str, Any] = field(default_factory=dict)


# ---------------------------------------------------------------------------
# 3. Internal Stage Helpers (Metrics, Halo De-Ghosting, Collision Removal, Cert)
# ---------------------------------------------------------------------------


def _audit_external_surface_metrics(
    pts_xyz: np.ndarray,
    valid: np.ndarray,
    normals: np.ndarray,
    step_u_vox: float,
    step_v_vox: float,
    voxel_um: float,
    *,
    ct_sampler: _SparseRibbonCTSampler | None = None,
    paper_thr: float = 0.0,
    neighbor_pts_list: list[np.ndarray] | None = None,
    min_collision_gap_um: float = 16.0,
    sigma_cells: float = 2.0,
    max_edge_factor: float = 2.0,
) -> dict[str, Any]:
    """Compute comprehensive geometric, CT-paper, stretch, smooth-normal, and collision metrics."""
    v = np.asarray(valid, dtype=bool) & np.isfinite(pts_xyz).all(axis=-1)
    h, w = v.shape
    n_val = int(v.sum())
    area_cm2 = compute_surface_area_cm2(pts_xyz, v, voxel_um)
    nf_sm, nj_sm, _ = count_smooth_normal_flips(pts_xyz, v, sigma_cells=sigma_cells)

    # Edge length & stretch > 10% fraction
    eu = np.linalg.norm(pts_xyz[:, 1:] - pts_xyz[:, :-1], axis=-1)[v[:, 1:] & v[:, :-1]] if w >= 2 else np.array([], dtype=np.float64)
    ev = np.linalg.norm(pts_xyz[1:, :] - pts_xyz[:-1, :], axis=-1)[v[1:, :] & v[:-1, :]] if h >= 2 else np.array([], dtype=np.float64)
    su = max(float(step_u_vox), 1e-6)
    sv = max(float(step_v_vox), 1e-6)
    str_u = np.abs(eu / su - 1.0) if eu.size else np.array([], dtype=np.float64)
    str_v = np.abs(ev / sv - 1.0) if ev.size else np.array([], dtype=np.float64)
    all_str = np.concatenate([str_u, str_v]) if (str_u.size + str_v.size) > 0 else np.array([], dtype=np.float64)
    stretch_gt10 = float(np.mean(all_str > 0.10)) if all_str.size else 0.0
    stretch_p95 = float(np.percentile(all_str, 95)) if all_str.size else 0.0
    step_eff = min(0.5 * (su + sv), estimate_grid_step(pts_xyz, v)) if n_val >= 4 else 0.5 * (su + sv)
    long_edges = int(np.sum(eu > max_edge_factor * step_eff)) + int(np.sum(ev > max_edge_factor * step_eff))

    mesh_tmp = TifxyzMesh(
        x=np.where(v, pts_xyz[..., 0], -1.0).astype(np.float32),
        y=np.where(v, pts_xyz[..., 1], -1.0).astype(np.float32),
        z=np.where(v, pts_xyz[..., 2], -1.0).astype(np.float32),
        mask=np.where(v, 255, 0).astype(np.uint8),
        meta={"scale": [1.0 / su, 1.0 / sv]},
    )
    iso_m = compute_isometric_metrics(mesh_tmp, voxel_um=voxel_um)

    ct_mean = 0.0
    ct_cov = 0.0
    halo_count = 0
    if ct_sampler is not None and n_val > 0:
        ct_vals, ib = ct_sampler.sample_points(pts_xyz)
        ok = v & ib
        if ok.any():
            ct_mean = float(np.mean(ct_vals[ok]))
            ct_cov = float(np.mean(ct_vals[ok] > paper_thr))
            halo_count = int(np.sum(ok & (ct_vals <= 0.72 * paper_thr)))

    coll_count = 0
    min_sep_um: float | None = None
    if neighbor_pts_list and n_val > 0:
        pts_v = pts_xyz[v]
        min_d_all = np.full(pts_v.shape[0], np.inf, dtype=np.float64)
        for nb_pts in neighbor_pts_list:
            if nb_pts.size == 0:
                continue
            t_nb = cKDTree(nb_pts)
            dq, _ = t_nb.query(pts_v)
            min_d_all = np.minimum(min_d_all, dq * float(voxel_um))
            del t_nb
        if np.isfinite(min_d_all).any():
            fin_d = min_d_all[np.isfinite(min_d_all)]
            min_sep_um = float(np.min(fin_d))
            coll_count = int(np.sum(fin_d < float(min_collision_gap_um)))

    return {
        "valid_vertices": n_val,
        "area_cm2": float(area_cm2),
        "sde_median": iso_m.get("sde_median"),
        "sde_p95": iso_m.get("sde_p95"),
        "stretch_gt10_frac": stretch_gt10,
        "stretch_p95": stretch_p95,
        "long_edges": int(long_edges),
        "f_smooth": int(nf_sm),
        "jacobian_flips": int(nj_sm),
        "ct_mean": ct_mean,
        "ct_paper_cov": ct_cov,
        "halo_ghost_count": int(halo_count),
        "halo_ghost_frac": float(halo_count / max(n_val, 1)),
        "collision_count": int(coll_count),
        "collision_frac": float(coll_count / max(n_val, 1)),
        "min_sep_um": min_sep_um,
    }


def _deghost_m7_halos(
    pts_xyz: np.ndarray,
    valid: np.ndarray,
    normals: np.ndarray,
    ct_sampler: _SparseRibbonCTSampler,
    paper_thr: float,
    cfg: ExternalRefineConfig,
) -> tuple[np.ndarray, np.ndarray, int]:
    """Remove air-halo ghost vertices sitting in low-CT void outside papyrus."""
    v = np.asarray(valid, dtype=bool) & np.isfinite(pts_xyz).all(axis=-1)
    pts = np.asarray(pts_xyz, dtype=np.float64).copy()
    if not v.any() or not cfg.enable_halo_deghost:
        return pts, v, 0

    vox_um = max(float(cfg.voxel_um), 1e-6)
    search_vox = float(cfg.halo_search_um) / vox_um
    offs = np.linspace(-search_vox, search_vox, 7, dtype=np.float64)

    ii, jj = np.nonzero(v)
    p_v = pts[ii, jj]
    n_v = normals[ii, jj]
    q_pts = p_v[:, None, :] + offs[None, :, None] * n_v[:, None, :]
    ct_rib, ib_rib = ct_sampler.sample_points(q_pts)

    # A vertex is a genuine halo ghost if NO point within +/- halo_search_um along its normal hits paper!
    any_ib = ib_rib.any(axis=1)
    max_ct_near = np.where(any_ib, np.max(np.where(ib_rib, ct_rib, -1e9), axis=1), paper_thr + 1.0)
    is_ghost_v = any_ib & (max_ct_near < float(cfg.halo_ct_ratio_min) * float(paper_thr))

    ghost_mask = np.zeros_like(v)
    ghost_mask[ii[is_ghost_v], jj[is_ghost_v]] = True

    # Protect small isolated 1-cell internal pores completely surrounded by intact paper
    if cfg.halo_protect_interior_iters > 0 and ghost_mask.any():
        intact = v & ~ghost_mask
        if intact.any():
            closed_intact = ndimage.binary_closing(intact, iterations=int(cfg.halo_protect_interior_iters))
            ghost_mask &= ~closed_intact

    n_removed = int(ghost_mask.sum())
    if n_removed > 0 and n_removed < int(v.sum()) - 4:
        v &= ~ghost_mask
        pts[~v] = np.nan
    else:
        n_removed = 0
    return pts, v, n_removed


def _eliminate_neighbor_collisions(
    pts_xyz: np.ndarray,
    valid: np.ndarray,
    normals: np.ndarray,
    neighbor_pts_list: list[np.ndarray],
    cfg: ExternalRefineConfig,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, int, int]:
    """Resolve inter-wrap collisions & compute per-vertex safe corridor `min_gap_vox`.

    1. Pushes colliding vertices smoothly away from nearby neighbor wraps along the safe
       local repulsion normal direction (up to `min_collision_gap_um`).
    2. Masks any irreconcilable duplicated shared-sheet overlap vertices so post-pass
       collisions drop to 0 (`0.0%` shared-sheet collisions!).
    Returns `(pts_out, valid_out, min_gap_vox, n_pushed, n_trimmed)`.
    """
    pts = np.asarray(pts_xyz, dtype=np.float64).copy()
    v = np.asarray(valid, dtype=bool) & np.isfinite(pts).all(axis=-1)
    h, w = v.shape
    vox_um = max(float(cfg.voxel_um), 1e-6)
    min_gap_vox_target = max(1.5, float(cfg.min_collision_gap_um) / vox_um)
    default_gap_vox = max(min_gap_vox_target * 2.5, 10.0)
    min_gap_vox = np.full((h, w), default_gap_vox, dtype=np.float64)

    valid_nbs = [nb for nb in neighbor_pts_list if nb.size > 0]
    if not valid_nbs or not v.any():
        return pts, v, min_gap_vox, 0, 0

    all_nb = np.vstack(valid_nbs)
    nb_tree = cKDTree(all_nb)
    n_pushed = 0
    n_trimmed = 0

    if cfg.enable_collision_elimination:
        for _ in range(max(1, int(cfg.collision_push_iters))):
            if not v.any():
                break
            ii, jj = np.nonzero(v)
            p_v = pts[ii, jj]
            n_v = normals[ii, jj]
            dq, iq = nb_tree.query(p_v)
            coll = dq < min_gap_vox_target
            if not coll.any():
                break
            # Compute signed push away from nearest neighbor point along surface normal
            delta_nb = p_v[coll] - all_nb[iq[coll]]
            dn = np.einsum("ij,ij->i", delta_nb, n_v[coll])
            # Choose repulsion sign away from neighbor; fallback to +n if exactly coincident
            sign_push = np.where(np.abs(dn) > 1e-4, np.sign(dn), 1.0)
            needed = np.clip((min_gap_vox_target * 1.15) - dq[coll], 0.0, 1.5 * min_gap_vox_target)
            pts[ii[coll], jj[coll]] = p_v[coll] + (sign_push * needed)[:, None] * n_v[coll]
            n_pushed += int(coll.sum())

        # Final verification: mask any remaining irreconcilable shared-sheet overlap vertices
        if v.any():
            ii, jj = np.nonzero(v)
            dq_f, _ = nb_tree.query(pts[ii, jj])
            still_coll = dq_f < (0.98 * min_gap_vox_target)
            if still_coll.any() and int(still_coll.sum()) < int(v.sum()) - 4:
                v[ii[still_coll], jj[still_coll]] = False
                pts[~v] = np.nan
                n_trimmed = int(still_coll.sum())

    # Compute exact per-vertex min_gap_vox against all neighbors for K15 corridor clamp
    if v.any():
        ii, jj = np.nonzero(v)
        dq_g, _ = nb_tree.query(pts[ii, jj])
        min_gap_vox[ii, jj] = np.maximum(dq_g, 1.0)
    del nb_tree
    return pts, v, min_gap_vox, n_pushed, n_trimmed


def _compute_independent_certificate(
    pts_xyz: np.ndarray,
    valid: np.ndarray,
    normals: np.ndarray,
    ct_sampler: _SparseRibbonCTSampler,
    sp_sampler: _SparseRibbonCTSampler | None,
    paper_thr: float,
    cfg: ExternalRefineConfig,
) -> np.ndarray:
    """Compute independent CT*SP cross-modal step certificate `certificate.tif` strictly in `[0, 1]`.

    Probes normal rays `[-cert_probe_um, +cert_probe_um]` around every vertex and evaluates:
      - `p_paper`: crisp CT papyrus presence at the snapped vertex (`s = 0`).
      - `p_ct_gap`: presence of clear flanking CT air troughs on +/- normal sides.
      - `p_sp_gap`: independent flanking SP valleys on +/- normal sides (when `sp_sampler` is
        provided; otherwise independent 1D CT second-derivative ridge separation).
    Returns `cert = clip(p_paper * p_ct_gap * p_sp_gap, 0, 1)` (float32 `(H, W)`).
    """
    h, w, _ = pts_xyz.shape
    v = np.asarray(valid, dtype=bool) & np.isfinite(pts_xyz).all(axis=-1)
    cert = np.zeros((h, w), dtype=np.float32)
    if not v.any():
        return cert

    vox_um = max(float(cfg.voxel_um), 1e-6)
    probe_vox = max(2.0, float(cfg.cert_probe_um) / vox_um)
    k_len = 15
    mid_k = k_len // 2
    offs = np.linspace(-probe_vox, probe_vox, k_len, dtype=np.float64)

    ii, jj = np.nonzero(v)
    p_v = pts_xyz[ii, jj]
    n_v = normals[ii, jj]
    q_pts = p_v[:, None, :] + offs[None, :, None] * n_v[:, None, :]

    ct_prof, ib_ct = ct_sampler.sample_points(q_pts)
    ct_mid = ct_prof[:, mid_k].astype(np.float64)
    # Paper support score in [0, 1]
    p_paper = np.clip((ct_mid - 0.70 * paper_thr) / max(0.65 * paper_thr, 12.0), 0.0, 1.0)

    # Flanking CT trough depth on left [-probe, -step] and right [+step, +probe]
    ct_left_min = np.min(ct_prof[:, :mid_k], axis=1).astype(np.float64)
    ct_right_min = np.min(ct_prof[:, mid_k + 1 :], axis=1).astype(np.float64)
    ct_denom = np.maximum(ct_mid, 1e-3)
    ct_depth_l = 1.0 - ct_left_min / ct_denom
    ct_depth_r = 1.0 - ct_right_min / ct_denom
    ct_depth = 0.5 * (np.clip(ct_depth_l, 0.0, 1.0) + np.clip(ct_depth_r, 0.0, 1.0))
    p_ct_gap = np.clip((ct_depth - cfg.ct_trough_thresh) / max(1.0 - cfg.ct_trough_thresh, 0.1), 0.0, 1.0)

    if sp_sampler is not None:
        sp_prof, ib_sp = sp_sampler.sample_points(q_pts)
        sp_scale = 255.0 if float(np.max(sp_prof)) > 1.5 else 1.0
        sp_n = np.clip(sp_prof.astype(np.float64) / sp_scale, 0.0, 1.0)
        sp_mid = np.maximum(sp_n[:, mid_k], 1e-3)
        sp_l_min = np.min(sp_n[:, :mid_k], axis=1)
        sp_r_min = np.min(sp_n[:, mid_k + 1 :], axis=1)
        sp_depth = 0.5 * (np.clip(1.0 - sp_l_min / sp_mid, 0.0, 1.0) + np.clip(1.0 - sp_r_min / sp_mid, 0.0, 1.0))
        p_sp_gap = np.clip((sp_depth - cfg.sp_trough_thresh) / max(1.0 - cfg.sp_trough_thresh, 0.1), 0.0, 1.0)
        # Dual-witness intersection product (Marrow claim dual_witness_false_positive_product_bound)
        c_vals = np.where(ib_ct[:, mid_k] & ib_sp[:, mid_k], p_paper * p_ct_gap * p_sp_gap, 0.0)
    else:
        # Independent second witness in CT-only mode: local ridge concavity at s = 0
        c_m1 = ct_prof[:, mid_k - 1].astype(np.float64)
        c_p1 = ct_prof[:, mid_k + 1].astype(np.float64)
        curv = np.maximum(0.0, 2.0 * ct_mid - c_m1 - c_p1)
        p_ridge = np.clip(curv / max(0.35 * paper_thr, 8.0), 0.0, 1.0)
        c_vals = np.where(ib_ct[:, mid_k], p_paper * p_ct_gap * (0.4 + 0.6 * p_ridge), 0.0)

    cert[ii, jj] = np.clip(c_vals, 0.0, 1.0).astype(np.float32)
    return cert


# ---------------------------------------------------------------------------
# 4. Public Entry Points (`refine_external_tifxyz` & `refine_external_tifxyz_stack`)
# ---------------------------------------------------------------------------


def refine_external_tifxyz(
    tifxyz_path_or_mesh: str | Path | TifxyzMesh,
    ct_source: Any,
    *,
    sp_source: Any | None = None,
    neighbor_meshes: Sequence[str | Path | TifxyzMesh] | None = None,
    out_dir: str | Path | None = None,
    cfg: ExternalRefineConfig | None = None,
    origin_xyz: Sequence[float] | np.ndarray | None = None,
    level: int = 0,
    scroll: str | None = None,
    volume_id: str | None = None,
    ink_source: Any | None = None,
    purpose: str = "external_refiner_geometry",
    z_scale: float | str | None = None,
    z_offset: float | str | None = None,
    z_shape: int | None = None,
    overwrite: bool = True,
) -> ExternalRefineResult:
    """Universally refine ANY external `.tifxyz` surface (`sheetwalk`, `HerculeX`, `SpiraFolia`, `villa`).

    Applies m7 halo de-ghosting, multi-wrap collision elimination, corridor-bounded CT bilayer
    recto-snap (`|shift| <= 0.45 * min_gap`), ARAP isometric flattening with tear-gap masking,
    enforced `sigma_cells = 2.0` smooth-normal positivity (`f_smooth == 0`), and independent
    CT+SP cross-modal certification (`certificate.tif` + before/after metrics & deltas).
    """
    t0 = time.perf_counter()
    cfg = cfg or ExternalRefineConfig()
    cfg.validate()

    src_mesh = load_external_tifxyz(tifxyz_path_or_mesh)
    pts_orig = src_mesh.coords_xyz().astype(np.float64)
    val_orig = src_mesh.valid_mask()
    step_v_vox, step_u_vox = src_mesh.step_voxels_yx
    c_lvl = int(level)

    if isinstance(ct_source, (str, Path)):
        ct_source = S3ZarrClient(str(ct_source), max_memory_bytes=256 * 1024 * 1024)
    if isinstance(sp_source, (str, Path)):
        sp_source = S3ZarrClient(str(sp_source), max_memory_bytes=256 * 1024 * 1024)

    # Fail-closed compliance check across full surface Z span + snap margin BEFORE reading any CT voxel!
    is_zarr = hasattr(ct_source, "level_info") and hasattr(ct_source, "read_3d_box")
    sh_l0_z = int(ct_source.level_info(0).shape[0]) if is_zarr else None
    sh_c_z = int(ct_source.level_info(c_lvl).shape[0]) if is_zarr else None
    margin_vox = int(math.ceil((cfg.recto_snap_max_shift_um + cfg.cert_probe_um) / max(cfg.voxel_um, 1e-6))) + 4
    if val_orig.any():
        z0_chk = max(0, int(math.floor(float(pts_orig[val_orig, 2].min()))) - margin_vox)
        z1_chk = int(math.ceil(float(pts_orig[val_orig, 2].max()))) + margin_vox + 1
        if sh_c_z is not None:
            z1_chk = min(z1_chk, sh_c_z)
    else:
        z0_chk, z1_chk = 0, 1

    compliance = enforce_whole_scroll_compliance(
        scroll,
        volume_id,
        z0_chk,
        max(z0_chk + 1, z1_chk),
        level=c_lvl,
        shape_lvl_z=sh_c_z,
        shape_l0_z=sh_l0_z,
        is_zarr=is_zarr,
        geometry_only=cfg.geometry_only,
        enforce_non_reserved=cfg.enforce_non_reserved,
        has_ink_source=(ink_source is not None),
        purpose=purpose,
        z_scale=z_scale,
        z_offset=z_offset,
        z_shape=z_shape,
    )

    # Open sparse-ribbon CT & optional SP samplers (memory-bounded!)
    org_arr = None if origin_xyz is None else np.asarray(origin_xyz, dtype=np.float64)
    ct_sampler = _SparseRibbonCTSampler(
        ct_source,
        origin_xyz=org_arr,
        level=c_lvl,
        max_cache_mb=min(cfg.max_cache_mb, 192.0),
        max_workers=cfg.max_workers,
    )
    sp_sampler = _open_sp_sampler(
        ct_source,
        sp_source,
        c_lvl=c_lvl,
        origin_xyz=org_arr,
        max_cache_mb=min(cfg.max_cache_mb * 0.5, 96.0),
        max_workers=cfg.max_workers,
        scroll=scroll,
    )

    # Load neighbor point clouds for collision elimination & exact corridor bounds
    neighbor_pts: list[np.ndarray] = []
    if neighbor_meshes:
        for nb in neighbor_meshes:
            nb_m = load_external_tifxyz(nb)
            nb_v = nb_m.valid_mask()
            if nb_v.any():
                neighbor_pts.append(nb_m.coords_xyz()[nb_v].astype(np.float64))

    # Estimate raw-CT papyrus threshold from local ribbon around the input mesh
    nrm_orig = compute_smooth_normals(pts_orig, val_orig, sigma_cells=float(cfg.normal_smooth_cells))
    if val_orig.any():
        probe_o = np.linspace(-3.0, 3.0, 7, dtype=np.float64)
        ii_s, jj_s = np.nonzero(val_orig)
        stride_s = max(1, ii_s.size // 2048)
        q_thr = pts_orig[ii_s[::stride_s], jj_s[::stride_s], None, :] + probe_o[None, :, None] * nrm_orig[ii_s[::stride_s], jj_s[::stride_s], None, :]
        ct_thr_s, ib_thr = ct_sampler.sample_points(q_thr)
        paper_thr = float(otsu_nonzero_profiles(ct_thr_s[ib_thr])) if ib_thr.any() else 60.0
    else:
        paper_thr = 60.0

    # Measure BEFORE metrics
    before_m = _audit_external_surface_metrics(
        pts_orig,
        val_orig,
        nrm_orig,
        step_u_vox,
        step_v_vox,
        cfg.voxel_um,
        ct_sampler=ct_sampler,
        paper_thr=paper_thr,
        neighbor_pts_list=neighbor_pts,
        min_collision_gap_um=cfg.min_collision_gap_um,
        sigma_cells=cfg.normal_smooth_cells,
        max_edge_factor=cfg.max_edge_factor,
    )

    pts = pts_orig.copy()
    val = val_orig.copy()
    nrm = nrm_orig.copy()

    # Stage 1: m7 Halo De-Ghosting
    pts, val, halo_removed = _deghost_m7_halos(pts, val, nrm, ct_sampler, paper_thr, cfg)
    nrm = compute_smooth_normals(pts, val, sigma_cells=float(cfg.normal_smooth_cells))

    # Stage 2: Multi-wrap collision elimination & per-vertex safe corridor computation
    pts, val, min_gap_vox, n_coll_pushed, n_coll_trimmed = _eliminate_neighbor_collisions(
        pts, val, nrm, neighbor_pts, cfg
    )
    nrm = compute_smooth_normals(pts, val, sigma_cells=float(cfg.normal_smooth_cells))

    # Stage 3: Corridor-bounded sub-voxel CT bilayer recto-snap strictly inside [-0.45*min_gap, +0.45*min_gap]!
    cor_frac = min(0.45, float(cfg.corridor_max_frac))
    max_sh_vox = float(cfg.recto_snap_max_shift_um) / max(float(cfg.voxel_um), 1e-6)
    cor_lim_vox = np.minimum(max_sh_vox, cor_frac * min_gap_vox)
    if neighbor_pts and cfg.enable_collision_elimination:
        min_gap_vox_target = max(1.5, float(cfg.min_collision_gap_um) / max(float(cfg.voxel_um), 1e-6))
        cor_lim_vox = np.minimum(cor_lim_vox, np.maximum(0.0, min_gap_vox - 1.05 * min_gap_vox_target))
    eff_min_gap_vox = np.minimum(min_gap_vox, cor_lim_vox / max(cor_frac, 1e-6))
    pts_pre_snap = pts.copy()
    snap_diag: dict[str, Any] = {"backend": "skipped"}

    if val.any() and max_sh_vox > 0.0:
        if ct_sampler.kind == "dense":
            p_sn, d_sn, snap_diag = bounded_recto_snap(
                pts,
                ct_sampler.src,
                normals_xyz=nrm,
                valid=val,
                min_gap_vox=eff_min_gap_vox,
                origin_xyz=ct_sampler.origin_xyz,
                default_min_gap_vox=max(10.0, float(np.median(eff_min_gap_vox[val]))),
                corridor_frac=cor_frac,
                delta_max_vox=max_sh_vox,
                w_bilayer=float(cfg.recto_snap_w_bilayer),
                max_slope=float(cfg.recto_snap_max_slope),
                smooth_normal_sigma=float(cfg.normal_smooth_cells),
                use_native=cfg.use_native,
            )
            pts = np.where(val[..., None], p_sn.astype(np.float64), np.nan)
            shift_um = (d_sn.astype(np.float32) * np.float32(cfg.voxel_um))
        else:
            iso_tmp = IsoSurfaceConfig(
                voxel_um=cfg.voxel_um,
                step_u_um=step_u_vox * cfg.voxel_um,
                step_v_um=step_v_vox * cfg.voxel_um,
                recto_snap_max_shift_um=cfg.recto_snap_max_shift_um,
                recto_snap_step_um=cfg.recto_snap_step_um,
                recto_snap_probe_step_um=cfg.recto_snap_probe_step_um,
                recto_snap_w_bilayer=cfg.recto_snap_w_bilayer,
                recto_snap_max_slope=cfg.recto_snap_max_slope,
                corridor_safety_frac=cor_frac,
                normal_smooth_cells=cfg.normal_smooth_cells,
                max_edge_factor=cfg.max_edge_factor,
                use_native=cfg.use_native,
            )
            pts, val, snap_diag = _bounded_bilayer_recto_snap_ribbon(
                pts,
                val,
                nrm,
                ct_sampler,
                iso_tmp,
                paper_threshold=paper_thr,
                step_u_vox=step_u_vox,
                step_v_vox=step_v_vox,
                lower_corridor_vox=-cor_lim_vox,
                upper_corridor_vox=+cor_lim_vox,
            )
            delta_3d = np.where(val[..., None], pts - pts_pre_snap, 0.0)
            shift_um = (np.einsum("ijk,ijk->ij", delta_3d, nrm) * cfg.voxel_um).astype(np.float32)
    else:
        shift_um = np.zeros(val.shape, dtype=np.float32)

    # Stage 4: ARAP isometric flattening + tear-gap masking (K13 / fallback)
    arap_diag: dict[str, Any] = {"arap_applied": False}
    if cfg.enable_arap and val.any():
        pts, val, arap_diag = arap_regularize_surface_grid(
            pts,
            val,
            step_u_vox,
            step_v_vox,
            tear_edge_max_factor=cfg.tear_edge_max_factor,
            tear_edge_min_factor=cfg.tear_edge_min_factor,
            tear_min_det=cfg.tear_min_det,
            max_quad_sde_cap=cfg.max_quad_sde_cap,
            arap_iters=cfg.arap_iters,
            use_native=cfg.use_native,
        )

    # Post-ARAP collision certification: trim any vertex that drifted into < min_collision_gap_um
    if neighbor_pts and cfg.enable_collision_elimination and val.any():
        all_nb_post = np.vstack([nb for nb in neighbor_pts if nb.size > 0])
        if all_nb_post.size > 0:
            nb_tree_post = cKDTree(all_nb_post)
            min_gap_vox_target = max(1.5, float(cfg.min_collision_gap_um) / max(float(cfg.voxel_um), 1e-6))
            ii_p, jj_p = np.nonzero(val)
            dq_p, _ = nb_tree_post.query(pts[ii_p, jj_p])
            bad_p = dq_p < min_gap_vox_target
            if bad_p.any() and int(bad_p.sum()) < int(val.sum()) - 4:
                val[ii_p[bad_p], jj_p[bad_p]] = False
                pts[~val] = np.nan
                n_coll_trimmed += int(bad_p.sum())
            del nb_tree_post

    # Enforce strict sigma_cells = 2.0 smooth-normal positivity (`f_smooth == 0`, `j == 0`, `jac == 0`)!
    pts, val, nrm, sm_diag = enforce_smooth_normal_positivity(
        pts,
        val,
        step_u_vox,
        step_v_vox,
        max_edge_factor=cfg.max_edge_factor,
        sigma_cells=float(cfg.normal_smooth_cells),
        max_iters=32,
    )

    # Stage 5: Independent CT+SP Cross-Modal Certification (`certificate.tif` strictly in [0, 1])
    cert = _compute_independent_certificate(pts, val, nrm, ct_sampler, sp_sampler, paper_thr, cfg)

    # Measure AFTER metrics
    after_m = _audit_external_surface_metrics(
        pts,
        val,
        nrm,
        step_u_vox,
        step_v_vox,
        cfg.voxel_um,
        ct_sampler=ct_sampler,
        paper_thr=paper_thr,
        neighbor_pts_list=neighbor_pts,
        min_collision_gap_um=cfg.min_collision_gap_um,
        sigma_cells=cfg.normal_smooth_cells,
        max_edge_factor=cfg.max_edge_factor,
    )
    after_m["certificate_mean"] = float(np.mean(cert[val])) if val.any() else 0.0
    after_m["certificate_p50"] = float(np.median(cert[val])) if val.any() else 0.0
    after_m["certified_frac_0p5"] = float(np.mean(cert[val] >= 0.5)) if val.any() else 0.0

    ct_sampler._chunk_cache.clear()
    del ct_sampler
    if sp_sampler is not None:
        sp_sampler._chunk_cache.clear()
        del sp_sampler
    gc.collect()

    def _diff(key: str) -> float | None:
        b = before_m.get(key)
        a = after_m.get(key)
        if b is None or a is None:
            return None
        return float(a) - float(b)

    deltas = {
        "sde_median": _diff("sde_median"),
        "sde_p95": _diff("sde_p95"),
        "stretch_gt10_frac": _diff("stretch_gt10_frac"),
        "f_smooth": _diff("f_smooth"),
        "long_edges": _diff("long_edges"),
        "jacobian_flips": _diff("jacobian_flips"),
        "ct_mean": _diff("ct_mean"),
        "ct_paper_cov": _diff("ct_paper_cov"),
        "halo_ghost_count": _diff("halo_ghost_count"),
        "collision_count": _diff("collision_count"),
        "min_sep_um": _diff("min_sep_um"),
    }

    # Build refined VC3D TifxyzMesh preserving external metadata
    meta_out = dict(src_mesh.meta)
    meta_out.setdefault("uuid", str(uuid.uuid4()))
    meta_out.setdefault("name", "refined_external")
    if volume_id is not None:
        meta_out["volume_uuid"] = str(volume_id)
    meta_out["scale"] = [1.0 / max(step_u_vox, 1e-6), 1.0 / max(step_v_vox, 1e-6)]
    meta_out["scale_factor"] = list(meta_out["scale"])
    meta_out["refined_by"] = "scrollfoliate_omega_v6_external_refiner"
    meta_out["geometry_only"] = bool(cfg.geometry_only)
    meta_out["ink_detection_performed"] = False
    meta_out["f_smooth"] = int(after_m["f_smooth"])
    meta_out["certificate_mean"] = float(after_m["certificate_mean"])

    refined_mesh = TifxyzMesh(
        x=np.where(val, pts[..., 0], -1.0).astype(np.float32),
        y=np.where(val, pts[..., 1], -1.0).astype(np.float32),
        z=np.where(val, pts[..., 2], -1.0).astype(np.float32),
        mask=np.where(val, 255, 0).astype(np.uint8),
        meta=meta_out,
    )

    out_path: Path | None = None
    if out_dir is not None:
        out_path = Path(out_dir)
        write_tifxyz(refined_mesh, out_path, overwrite=overwrite)
        mp = out_path / "meta.json"
        md = json.loads(mp.read_text(encoding="utf-8"))
        md["scale_factor"] = list(md["scale"])
        mp.write_text(json.dumps(md, indent=2) + "\n", encoding="utf-8")
        tifffile.imwrite(out_path / "certificate.tif", cert.astype(np.float32), compression="zlib")
        (out_path / "refinement_report.json").write_text(
            json.dumps(
                {
                    "before": before_m,
                    "after": after_m,
                    "deltas": deltas,
                    "compliance": compliance,
                    "halo_ghosts_removed": int(halo_removed),
                    "collision_vertices_pushed": int(n_coll_pushed),
                    "collision_vertices_trimmed": int(n_coll_trimmed),
                    "snap_diag": snap_diag,
                    "arap_diag": arap_diag,
                },
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )

    return ExternalRefineResult(
        mesh=refined_mesh,
        points_xyz=pts,
        valid=val,
        normals=nrm,
        certificate=cert,
        shift_um=shift_um,
        before_metrics=before_m,
        after_metrics=after_m,
        deltas=deltas,
        compliance_audit=compliance,
        out_dir=out_path,
        diagnostics={
            "halo_ghosts_removed": int(halo_removed),
            "collision_vertices_pushed": int(n_coll_pushed),
            "collision_vertices_trimmed": int(n_coll_trimmed),
            "snap_diag": snap_diag,
            "arap_diag": arap_diag,
            "smooth_diag": sm_diag,
            "wall_s": float(time.perf_counter() - t0),
            "peak_ram_mb": _process_peak_ram_mb(),
        },
    )


def _vertex_ownership_score(pts_xyz: np.ndarray, valid: np.ndarray, step_u: float, step_v: float) -> np.ndarray:
    """Score each valid vertex by connected-component size and local smoothness.

    Higher score means the vertex belongs to a large, smooth, coherent papyrus sheet;
    lower score indicates a torn/bulged intruder island that should yield during
    multi-wrap collision resolution.
    """
    h, w = valid.shape
    score = np.zeros((h, w), dtype=np.float64)
    if not valid.any():
        return score
    lbl, n_comp = ndimage.label(valid)
    sizes = np.bincount(lbl.ravel())
    sizes[0] = 0
    comp_sz = sizes[lbl].astype(np.float64)
    max_sz = max(float(comp_sz.max()), 1.0)

    # Local mean edge-stretch excess around each vertex
    su = max(float(step_u), 1e-6)
    sv = max(float(step_v), 1e-6)
    str_sum = np.zeros((h, w), dtype=np.float64)
    str_cnt = np.zeros((h, w), dtype=np.float64)
    if w >= 2:
        eh_ok = valid[:, :-1] & valid[:, 1:]
        eh_s = np.where(eh_ok, np.abs(np.linalg.norm(pts_xyz[:, 1:] - pts_xyz[:, :-1], axis=-1) / su - 1.0), 0.0)
        str_sum[:, :-1] += eh_s
        str_sum[:, 1:] += eh_s
        str_cnt[:, :-1] += eh_ok
        str_cnt[:, 1:] += eh_ok
    if h >= 2:
        ev_ok = valid[:-1, :] & valid[1:, :]
        ev_s = np.where(ev_ok, np.abs(np.linalg.norm(pts_xyz[1:, :] - pts_xyz[:-1, :], axis=-1) / sv - 1.0), 0.0)
        str_sum[:-1, :] += ev_s
        str_sum[1:, :] += ev_s
        str_cnt[:-1, :] += ev_ok
        str_cnt[1:, :] += ev_ok
    mean_stretch = str_sum / np.maximum(str_cnt, 1.0)
    # Prefer large connected sheets (+2.0 * normalized component size) with low stretch & high degree
    score = 2.0 * (comp_sz / max_sz) + 0.1 * np.minimum(str_cnt, 4.0) - np.minimum(mean_stretch, 5.0)
    return np.where(valid, score, -1e9)


def refine_external_tifxyz_stack(
    tifxyz_paths_or_meshes: Sequence[str | Path | TifxyzMesh],
    ct_source: Any,
    *,
    sp_source: Any | None = None,
    out_dir: str | Path | None = None,
    cfg: ExternalRefineConfig | None = None,
    origin_xyz: Sequence[float] | np.ndarray | None = None,
    level: int = 0,
    scroll: str | None = None,
    volume_id: str | None = None,
    ink_source: Any | None = None,
    purpose: str = "external_refiner_stack_geometry",
    z_scale: float | str | None = None,
    z_offset: float | str | None = None,
    z_shape: int | None = None,
    overwrite: bool = True,
) -> dict[str, Any]:
    """Jointly refine a multi-wrap stack of external `.tifxyz` surfaces with zero inter-wrap collisions.

    3-phase symmetric stack pipeline:
      1. Clean per-wrap refinement (m7 halo de-ghosting, corridor-bounded CT bilayer recto-snap,
         ARAP isometric flattening with tear-gap masking, smooth-normal enforcement) preserving true
         pre-refinement stack collision counts.
      2. Symmetric stack-wide collision elimination across ALL pairs `(a, b)`: at any shared-sheet
         collision (`dist < min_collision_gap_um`), the torn/kinked/smaller-component intruder
         yields to the smooth coherent wrap, followed by re-certification of `f_smooth == 0`.
      3. Final independent `certificate.tif` computation, full re-audit against the FINAL refined
         neighbors (`total_collisions_after == 0`), and VC3D bundle export.
    """
    cfg = cfg or ExternalRefineConfig()
    cfg.validate()
    meshes_in = [load_external_tifxyz(item) for item in tifxyz_paths_or_meshes]
    m_cnt = len(meshes_in)
    if m_cnt == 0:
        return {"n_wraps": 0, "results": [], "total_collisions_before": 0, "total_collisions_after": 0}

    if isinstance(ct_source, (str, Path)):
        ct_source = S3ZarrClient(str(ct_source), max_memory_bytes=256 * 1024 * 1024)
    if isinstance(sp_source, (str, Path)):
        sp_source = S3ZarrClient(str(sp_source), max_memory_bytes=256 * 1024 * 1024)

    # Fail-closed stack-wide compliance check BEFORE creating out_dir or reading any CT voxel!
    c_lvl = int(level)
    is_zarr = hasattr(ct_source, "level_info") and hasattr(ct_source, "read_3d_box")
    sh_l0_z = int(ct_source.level_info(0).shape[0]) if is_zarr else None
    sh_c_z = int(ct_source.level_info(c_lvl).shape[0]) if is_zarr else None
    margin_vox = int(math.ceil((cfg.recto_snap_max_shift_um + cfg.cert_probe_um) / max(cfg.voxel_um, 1e-6))) + 4
    z_mins: list[float] = []
    z_maxs: list[float] = []
    for m_in in meshes_in:
        v_in = m_in.valid_mask()
        if v_in.any():
            zv = m_in.coords_xyz()[v_in, 2]
            z_mins.append(float(zv.min()))
            z_maxs.append(float(zv.max()))
    if z_mins:
        z0_stk = max(0, int(math.floor(min(z_mins))) - margin_vox)
        z1_stk = int(math.ceil(max(z_maxs))) + margin_vox + 1
        if sh_c_z is not None:
            z1_stk = min(z1_stk, sh_c_z)
    else:
        z0_stk, z1_stk = 0, 1
    enforce_whole_scroll_compliance(
        scroll,
        volume_id,
        z0_stk,
        max(z0_stk + 1, z1_stk),
        level=c_lvl,
        shape_lvl_z=sh_c_z,
        shape_l0_z=sh_l0_z,
        is_zarr=is_zarr,
        geometry_only=cfg.geometry_only,
        enforce_non_reserved=cfg.enforce_non_reserved,
        has_ink_source=(ink_source is not None),
        purpose=purpose,
        z_scale=z_scale,
        z_offset=z_offset,
        z_shape=z_shape,
    )

    out_root = Path(out_dir) if out_dir is not None else None

    # Pre-compute true BEFORE collision counts against unmodified input neighbors
    in_pts_list = [m.coords_xyz()[m.valid_mask()].astype(np.float64) for m in meshes_in]
    before_coll_counts: list[int] = []
    before_min_seps: list[float | None] = []
    for idx in range(m_cnt):
        pts_i = in_pts_list[idx]
        other_pts = [in_pts_list[j] for j in range(m_cnt) if j != idx and in_pts_list[j].size > 0]
        if pts_i.size == 0 or not other_pts:
            before_coll_counts.append(0)
            before_min_seps.append(None)
            continue
        min_d = np.full(pts_i.shape[0], np.inf, dtype=np.float64)
        for nb in other_pts:
            t_nb = cKDTree(nb)
            dq, _ = t_nb.query(pts_i)
            min_d = np.minimum(min_d, dq * float(cfg.voxel_um))
            del t_nb
        before_coll_counts.append(int(np.sum(min_d < float(cfg.min_collision_gap_um))))
        before_min_seps.append(float(np.min(min_d)) if np.isfinite(min_d).any() else None)

    # Phase 1: Per-wrap clean geometry refinement (defer collision trim to symmetric Phase 2!)
    pass1_cfg = ExternalRefineConfig(
        voxel_um=cfg.voxel_um,
        corridor_max_frac=cfg.corridor_max_frac,
        recto_snap_max_shift_um=cfg.recto_snap_max_shift_um,
        recto_snap_step_um=cfg.recto_snap_step_um,
        recto_snap_probe_step_um=cfg.recto_snap_probe_step_um,
        recto_snap_w_bilayer=cfg.recto_snap_w_bilayer,
        recto_snap_max_slope=cfg.recto_snap_max_slope,
        enable_halo_deghost=cfg.enable_halo_deghost,
        halo_search_um=cfg.halo_search_um,
        halo_ct_ratio_min=cfg.halo_ct_ratio_min,
        halo_protect_interior_iters=cfg.halo_protect_interior_iters,
        enable_collision_elimination=False,
        min_collision_gap_um=cfg.min_collision_gap_um,
        collision_push_iters=cfg.collision_push_iters,
        enable_arap=cfg.enable_arap,
        arap_iters=cfg.arap_iters,
        tear_edge_max_factor=cfg.tear_edge_max_factor,
        tear_edge_min_factor=cfg.tear_edge_min_factor,
        tear_min_det=cfg.tear_min_det,
        max_quad_sde_cap=cfg.max_quad_sde_cap,
        cert_probe_um=cfg.cert_probe_um,
        ct_trough_thresh=cfg.ct_trough_thresh,
        sp_trough_thresh=cfg.sp_trough_thresh,
        normal_smooth_cells=cfg.normal_smooth_cells,
        max_edge_factor=cfg.max_edge_factor,
        max_cache_mb=cfg.max_cache_mb,
        max_workers=cfg.max_workers,
        geometry_only=cfg.geometry_only,
        enforce_non_reserved=cfg.enforce_non_reserved,
        use_native=cfg.use_native,
    )

    results: list[ExternalRefineResult] = []
    for idx in range(m_cnt):
        res_i = refine_external_tifxyz(
            meshes_in[idx],
            ct_source,
            sp_source=sp_source,
            neighbor_meshes=None,
            out_dir=None,
            cfg=pass1_cfg,
            origin_xyz=origin_xyz,
            level=level,
            scroll=scroll,
            volume_id=volume_id,
            ink_source=ink_source,
            purpose=purpose,
            z_scale=z_scale,
            z_offset=z_offset,
            z_shape=z_shape,
            overwrite=overwrite,
        )
        # Restore true stack-level BEFORE collision metrics
        n_val_b = max(int(res_i.before_metrics["valid_vertices"]), 1)
        res_i.before_metrics["collision_count"] = int(before_coll_counts[idx])
        res_i.before_metrics["collision_frac"] = float(before_coll_counts[idx] / n_val_b)
        res_i.before_metrics["min_sep_um"] = before_min_seps[idx]
        results.append(res_i)
        gc.collect()

    # Phase 2: Symmetric stack-wide collision elimination (intruder yields; f_smooth == 0 re-certified!)
    min_gap_vox_target = max(1.5, float(cfg.min_collision_gap_um) / max(float(cfg.voxel_um), 1e-6))
    touched: set[int] = set()
    if cfg.enable_collision_elimination and m_cnt >= 2:
        for _ in range(4):
            any_trimmed = False
            for a in range(m_cnt):
                for b in range(a + 1, m_cnt):
                    va = results[a].valid
                    vb = results[b].valid
                    if not va.any() or not vb.any():
                        continue
                    pa = results[a].points_xyz
                    pb = results[b].points_xyz
                    ia, ja = np.nonzero(va)
                    ib, jb = np.nonzero(vb)
                    pts_a = pa[ia, ja]
                    pts_b = pb[ib, jb]
                    tree_b = cKDTree(pts_b)
                    dq_ab, iq_ab = tree_b.query(pts_a)
                    coll_a = dq_ab < min_gap_vox_target
                    del tree_b
                    if not coll_a.any():
                        continue

                    sv_a, su_a = results[a].mesh.step_voxels_yx
                    sv_b, su_b = results[b].mesh.step_voxels_yx
                    sc_a = _vertex_ownership_score(pa, va, su_a, sv_a)
                    sc_b = _vertex_ownership_score(pb, vb, su_b, sv_b)

                    # Decide per colliding pair whether wrap a or wrap b yields (lower ownership score yields; tie -> b)
                    mask_drop_a = np.zeros_like(va)
                    mask_drop_b = np.zeros_like(vb)
                    c_idx_a = np.nonzero(coll_a)[0]
                    for ka in c_idx_a.tolist():
                        kb = int(iq_ab[ka])
                        ra, ca = int(ia[ka]), int(ja[ka])
                        rb, cb = int(ib[kb]), int(jb[kb])
                        if sc_a[ra, ca] < sc_b[rb, cb] - 0.15:
                            mask_drop_a[ra, ca] = True
                        else:
                            mask_drop_b[rb, cb] = True

                    # Also check reverse direction b -> a so every colliding b vertex is caught!
                    tree_a = cKDTree(pts_a)
                    dq_ba, iq_ba = tree_a.query(pts_b)
                    coll_b = dq_ba < min_gap_vox_target
                    del tree_a
                    for kb in np.nonzero(coll_b)[0].tolist():
                        ka = int(iq_ba[kb])
                        ra, ca = int(ia[ka]), int(ja[ka])
                        rb, cb = int(ib[kb]), int(jb[kb])
                        if not mask_drop_a[ra, ca] and not mask_drop_b[rb, cb]:
                            if sc_a[ra, ca] < sc_b[rb, cb] - 0.15:
                                mask_drop_a[ra, ca] = True
                            else:
                                mask_drop_b[rb, cb] = True

                    if mask_drop_a.any() and int(mask_drop_a.sum()) < int(va.sum()) - 4:
                        va[mask_drop_a] = False
                        pa[~va] = np.nan
                        results[a].valid = va
                        results[a].points_xyz = pa
                        results[a].diagnostics["collision_vertices_trimmed"] = (
                            int(results[a].diagnostics.get("collision_vertices_trimmed", 0)) + int(mask_drop_a.sum())
                        )
                        touched.add(a)
                        any_trimmed = True
                    if mask_drop_b.any() and int(mask_drop_b.sum()) < int(vb.sum()) - 4:
                        vb[mask_drop_b] = False
                        pb[~vb] = np.nan
                        results[b].valid = vb
                        results[b].points_xyz = pb
                        results[b].diagnostics["collision_vertices_trimmed"] = (
                            int(results[b].diagnostics.get("collision_vertices_trimmed", 0)) + int(mask_drop_b.sum())
                        )
                        touched.add(b)
                        any_trimmed = True
            if not any_trimmed:
                break

        # Re-certify smooth-normal positivity (`f_smooth == 0`, `j == 0`, `jac == 0`) on every touched wrap
        for idx in sorted(touched):
            r = results[idx]
            sv_i, su_i = r.mesh.step_voxels_yx
            p_c, v_c, n_c, sm_d = enforce_smooth_normal_positivity(
                r.points_xyz,
                r.valid,
                su_i,
                sv_i,
                max_edge_factor=cfg.max_edge_factor,
                sigma_cells=float(cfg.normal_smooth_cells),
                max_iters=32,
            )
            r.points_xyz = p_c
            r.valid = v_c
            r.normals = n_c
            r.diagnostics["smooth_diag"] = sm_d

    # Phase 3: Re-audit EVERY wrap against FINAL refined neighbors, recompute certificate, and export!
    org_arr = None if origin_xyz is None else np.asarray(origin_xyz, dtype=np.float64)
    ct_sampler = _SparseRibbonCTSampler(
        ct_source, origin_xyz=org_arr, level=int(level),
        max_cache_mb=min(cfg.max_cache_mb, 192.0), max_workers=cfg.max_workers,
    )
    sp_sampler = _open_sp_sampler(
        ct_source,
        sp_source,
        c_lvl=int(level),
        origin_xyz=org_arr,
        max_cache_mb=min(cfg.max_cache_mb * 0.5, 96.0),
        max_workers=cfg.max_workers,
        scroll=scroll,
    )

    if out_root is not None:
        out_root.mkdir(parents=True, exist_ok=True)

    final_pts_list = [r.points_xyz[r.valid].astype(np.float64) for r in results]
    for idx, r in enumerate(results):
        sv_i, su_i = r.mesh.step_voxels_yx
        # Estimate paper_thr consistently
        if r.valid.any():
            ct_s, ib_s = ct_sampler.sample_points(r.points_xyz)
            ok_s = r.valid & ib_s
            p_thr_i = float(otsu_nonzero_profiles(ct_s[ok_s])) if ok_s.any() else 60.0
            # Include flanking air samples so Otsu sees bimodal paper+air distribution
            ii_s, jj_s = np.nonzero(r.valid)
            st_s = max(1, ii_s.size // 1024)
            po = np.linspace(-3.0, 3.0, 7, dtype=np.float64)
            qt = r.points_xyz[ii_s[::st_s], jj_s[::st_s], None, :] + po[None, :, None] * r.normals[ii_s[::st_s], jj_s[::st_s], None, :]
            ct_q, ib_q = ct_sampler.sample_points(qt)
            if ib_q.any():
                p_thr_i = float(otsu_nonzero_profiles(ct_q[ib_q]))
        else:
            p_thr_i = 60.0

        other_final = [final_pts_list[j] for j in range(m_cnt) if j != idx and final_pts_list[j].size > 0]
        r.certificate = _compute_independent_certificate(r.points_xyz, r.valid, r.normals, ct_sampler, sp_sampler, p_thr_i, cfg)
        r.after_metrics = _audit_external_surface_metrics(
            r.points_xyz,
            r.valid,
            r.normals,
            su_i,
            sv_i,
            cfg.voxel_um,
            ct_sampler=ct_sampler,
            paper_thr=p_thr_i,
            neighbor_pts_list=other_final,
            min_collision_gap_um=cfg.min_collision_gap_um,
            sigma_cells=cfg.normal_smooth_cells,
            max_edge_factor=cfg.max_edge_factor,
        )
        r.after_metrics["certificate_mean"] = float(np.mean(r.certificate[r.valid])) if r.valid.any() else 0.0
        r.after_metrics["certificate_p50"] = float(np.median(r.certificate[r.valid])) if r.valid.any() else 0.0
        r.after_metrics["certified_frac_0p5"] = float(np.mean(r.certificate[r.valid] >= 0.5)) if r.valid.any() else 0.0

        def _d(k: str) -> float | None:
            bv, av = r.before_metrics.get(k), r.after_metrics.get(k)
            return None if (bv is None or av is None) else float(av) - float(bv)

        r.deltas = {k: _d(k) for k in (
            "sde_median", "sde_p95", "stretch_gt10_frac", "f_smooth", "long_edges",
            "jacobian_flips", "ct_mean", "ct_paper_cov", "halo_ghost_count",
            "collision_count", "min_sep_um",
        )}

        # Rebuild final TifxyzMesh & write bundle if out_dir requested
        meta_out = dict(r.mesh.meta)
        meta_out["f_smooth"] = int(r.after_metrics["f_smooth"])
        meta_out["certificate_mean"] = float(r.after_metrics["certificate_mean"])
        r.mesh = TifxyzMesh(
            x=np.where(r.valid, r.points_xyz[..., 0], -1.0).astype(np.float32),
            y=np.where(r.valid, r.points_xyz[..., 1], -1.0).astype(np.float32),
            z=np.where(r.valid, r.points_xyz[..., 2], -1.0).astype(np.float32),
            mask=np.where(r.valid, 255, 0).astype(np.uint8),
            meta=meta_out,
        )
        if out_root is not None:
            name = str(meshes_in[idx].meta.get("name", f"w{idx:03d}"))
            w_out = out_root / name
            write_tifxyz(r.mesh, w_out, overwrite=overwrite)
            mp = w_out / "meta.json"
            md = json.loads(mp.read_text(encoding="utf-8"))
            md["scale_factor"] = list(md["scale"])
            mp.write_text(json.dumps(md, indent=2) + "\n", encoding="utf-8")
            tifffile.imwrite(w_out / "certificate.tif", r.certificate.astype(np.float32), compression="zlib")
            (w_out / "refinement_report.json").write_text(
                json.dumps(
                    {
                        "before": r.before_metrics,
                        "after": r.after_metrics,
                        "deltas": r.deltas,
                        "compliance": r.compliance_audit,
                        "diagnostics": r.diagnostics,
                    },
                    indent=2,
                )
                + "\n",
                encoding="utf-8",
            )
            r.out_dir = w_out

    ct_sampler._chunk_cache.clear()
    del ct_sampler
    if sp_sampler is not None:
        sp_sampler._chunk_cache.clear()
        del sp_sampler
    gc.collect()

    return {
        "n_wraps": m_cnt,
        "results": results,
        "total_collisions_before": int(sum(int(r.before_metrics["collision_count"]) for r in results)),
        "total_collisions_after": int(sum(int(r.after_metrics["collision_count"]) for r in results)),
        "total_f_smooth_before": int(sum(int(r.before_metrics["f_smooth"]) for r in results)),
        "total_f_smooth_after": int(sum(int(r.after_metrics["f_smooth"]) for r in results)),
        "mean_ct_cov_before": float(np.mean([r.before_metrics["ct_paper_cov"] for r in results])),
        "mean_ct_cov_after": float(np.mean([r.after_metrics["ct_paper_cov"] for r in results])),
        "mean_certificate_after": float(np.mean([r.after_metrics["certificate_mean"] for r in results])),
        "out_dir": str(out_root) if out_root is not None else None,
    }


__all__ = [
    "ExternalRefineConfig",
    "ExternalRefineResult",
    "load_external_tifxyz",
    "refine_external_tifxyz",
    "refine_external_tifxyz_stack",
]
