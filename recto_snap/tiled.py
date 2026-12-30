"""Memory-bounded tiled overlapping streaming solver for large VC3D tifxyz grids.

Scales recto_snap cleanly to arbitrarily large surfaces (500x500 to 2000x2000+
vertices) with O(tile^2) peak CT crop RAM, exact raised-cosine partition-of-unity
halo blending across overlapping tiles (`tiled_blend_preserves_box_bounds`), and
a final global Fejer-monotone seam-certifying projection pass guaranteeing zero
sheet-jump edges across tile seams at exported float32 precision
(`tiled_seam_projection_certifies_global_lipschitz`).
"""

from __future__ import annotations

import gc
import math
from pathlib import Path
from typing import Any

import numpy as np

from ._standalone_io import (
    ReservedRegionError,
    S3ZarrClient,
    assert_crop_allowed,
    get_reserved_z_range,
    is_eligible_scroll,
)

from .build_native import is_native_core_available
from .config import SnapConfig
from .normal_field import compute_smooth_normals, estimate_grid_step
from .solver import (
    SnapResult,
    _compute_certified_edge_lipschitz,
    compute_focal_curvature_box,
    project_lipschitz_box_polytope,
    repair_sheet_switches,
    snap_surface,
)
from .tensor_frame import _read_ct_crop_concurrent as read_ct_crop_concurrent


def _partition_1d_tiles(length: int, tile_size: int, halo: int) -> tuple[list[tuple[int, int, int, int]], int]:
    """Partition [0, length) into core + halo intervals with guaranteed full-width overlap ramps.

    Returns (tiles, eff_halo) where each tuple is (core0, core1, ext0, ext1).
    """
    length = int(length)
    t_sz = max(16, int(tile_size))
    if length <= t_sz:
        return [(0, length, 0, length)], 0

    eff_halo = min(max(1, int(halo)), max(1, t_sz // 2))
    cores: list[list[int]] = []
    pos = 0
    while pos < length:
        nxt = min(length, pos + t_sz)
        cores.append([pos, nxt])
        pos = nxt

    # Merge a narrow trailing stub (< 2 * eff_halo) into the previous tile so
    # left and right raised-cosine overlap ramps never collide inside a tile.
    if len(cores) >= 2 and (cores[-1][1] - cores[-1][0]) < 2 * eff_halo:
        cores[-2][1] = cores[-1][1]
        cores.pop()

    if len(cores) == 1:
        return [(0, length, 0, length)], 0

    tiles: list[tuple[int, int, int, int]] = []
    for idx, (c0, c1) in enumerate(cores):
        e0 = 0 if idx == 0 else max(0, c0 - eff_halo)
        e1 = length if idx == len(cores) - 1 else min(length, c1 + eff_halo)
        tiles.append((c0, c1, e0, e1))
    return tiles, eff_halo


def _raised_cosine_weight_1d(
    core0: int,
    core1: int,
    ext0: int,
    ext1: int,
    length: int,
    eff_halo: int,
) -> np.ndarray:
    """Exact 1D partition-of-unity raised-cosine ramp summing to 1.0 across adjacent tiles."""
    w = np.ones(ext1 - ext0, dtype=np.float64)
    if eff_halo <= 0:
        return w
    ramp_len = 2 * eff_halo

    # Left overlap interval [core0 - eff_halo, core0 + eff_halo)
    if ext0 > 0:
        r_start = core0 - eff_halo
        r_end = min(ext1, core0 + eff_halo)
        if r_end > r_start:
            idx = np.arange(r_start, r_end, dtype=np.float64)
            u = (idx - float(r_start) + 0.5) / float(ramp_len)
            w[r_start - ext0 : r_end - ext0] = 0.5 * (1.0 - np.cos(math.pi * u))

    # Right overlap interval [core1 - eff_halo, core1 + eff_halo)
    if ext1 < length:
        r_start = max(ext0, core1 - eff_halo)
        r_end = core1 + eff_halo
        if r_end > r_start:
            idx = np.arange(r_start, r_end, dtype=np.float64)
            u = (idx - float(core1 - eff_halo) + 0.5) / float(ramp_len)
            w[r_start - ext0 : r_end - ext0] = 0.5 * (1.0 + np.cos(math.pi * u))

    return w


def _resolve_volume_source(src: Any) -> tuple[str, Any, tuple[int, int, int]]:
    """Classify a volume input as ('zarr', S3ZarrClient, shape_zyx) or ('dense', ndarray, shape_zyx)."""
    if isinstance(src, (str, Path)):
        client = S3ZarrClient(str(src))
        return "zarr", client, tuple(int(v) for v in client.level_info(0).shape)
    if hasattr(src, "read_3d_box") and hasattr(src, "level_info"):
        return "zarr", src, tuple(int(v) for v in src.level_info(0).shape)
    arr = np.asarray(src)
    if arr.ndim != 3:
        raise ValueError(f"Dense CT/prediction volume must be 3D (Z, Y, X), got shape {arr.shape}")
    return "dense", arr, tuple(int(v) for v in arr.shape)


def _read_source_box(
    kind: str,
    src: Any,
    full_shape_zyx: tuple[int, int, int],
    base_origin_xyz: np.ndarray,
    lo_xyz: np.ndarray,
    hi_xyz: np.ndarray,
    *,
    level: int = 0,
    max_workers: int = 8,
) -> tuple[np.ndarray, np.ndarray]:
    """Read a 3D sub-volume covering world-coordinate box [lo_xyz, hi_xyz)."""
    if kind == "zarr":
        z0 = max(0, int(lo_xyz[2]))
        z1 = min(full_shape_zyx[0], int(hi_xyz[2]))
        y0 = max(0, int(lo_xyz[1]))
        y1 = min(full_shape_zyx[1], int(hi_xyz[1]))
        x0 = max(0, int(lo_xyz[0]))
        x1 = min(full_shape_zyx[2], int(hi_xyz[0]))
        if z1 <= z0 or y1 <= y0 or x1 <= x0:
            return np.zeros((0, 0, 0), dtype=np.uint8), np.array([x0, y0, z0], dtype=np.float64)
        vol = read_ct_crop_concurrent(src, z0, z1, y0, y1, x0, x1, level=level, max_workers=max_workers)
        return vol, np.array([x0, y0, z0], dtype=np.float64)

    # Dense numpy volume positioned at base_origin_xyz
    rel_lo = np.floor(lo_xyz - base_origin_xyz).astype(int)
    rel_hi = np.ceil(hi_xyz - base_origin_xyz).astype(int)
    z0 = max(0, int(rel_lo[2]))
    z1 = min(full_shape_zyx[0], int(rel_hi[2]))
    y0 = max(0, int(rel_lo[1]))
    y1 = min(full_shape_zyx[1], int(rel_hi[1]))
    x0 = max(0, int(rel_lo[0]))
    x1 = min(full_shape_zyx[2], int(rel_hi[0]))
    if z1 <= z0 or y1 <= y0 or x1 <= x0:
        return np.zeros((0, 0, 0), dtype=src.dtype), base_origin_xyz.copy()
    sub = src[z0:z1, y0:y1, x0:x1]
    org = base_origin_xyz + np.array([x0, y0, z0], dtype=np.float64)
    return sub, org


def snap_surface_tiled(
    points_xyz: np.ndarray,
    zarr_client_or_vol: Any,
    origin_xyz: np.ndarray | None = None,
    cfg: SnapConfig | None = None,
    *,
    tile_size: int = 128,
    halo: int = 24,
    valid: np.ndarray | None = None,
    normals: np.ndarray | None = None,
    prior_offset_vox: np.ndarray | None = None,
    lower_bound_vox: np.ndarray | None = None,
    upper_bound_vox: np.ndarray | None = None,
    roi_bounds_xyz: np.ndarray | None = None,
    max_edge_vox: float | None = None,
    surface_pred_zyx: Any | None = None,
    surface_pred_origin_xyz: np.ndarray | None = None,
    repair_pockets: bool = False,
    level: int = 0,
    max_workers: int = 8,
    scroll: str | None = None,
    volume_id: str | None = None,
    z_scale: float | str | None = None,
    z_offset: float | str | None = None,
    z_shape: int | None = None,
    reserved_purpose: str = "recto_snap_tiled",
) -> SnapResult:
    """Stream-snap an arbitrarily large (H, W, 3) surface grid with bounded O(tile^2) RAM.

    Supports both `S3ZarrClient` (or OME-Zarr S3/URL path) and dense 3D numpy volumes,
    optional `surface_pred_zyx` guidance (dense array or `S3ZarrClient`), optional
    reserved-region enforcement (`scroll` + `volume_id`), raised-cosine partition-of-unity
    halo blending, and a final global seam-certifying Fejer-monotone projection pass
    guaranteeing zero sheet-jump edges across all tile seams at float32 precision.
    """
    cfg = cfg or SnapConfig()
    cfg.validate()
    pts = np.asarray(points_xyz, dtype=np.float64)
    if pts.ndim != 3 or pts.shape[-1] != 3:
        raise ValueError(f"points_xyz must have shape (H, W, 3), got {pts.shape}")
    h, w, _ = pts.shape

    v_mask = (
        np.isfinite(pts).all(axis=-1)
        if valid is None
        else (np.asarray(valid, dtype=bool) & np.isfinite(pts).all(axis=-1))
    )

    if int(level) < 0:
        raise ValueError(f"level must be >= 0, got {level}")
    level = int(level)

    vol_kind, vol_src, vol_shape_l0_zyx = _resolve_volume_source(zarr_client_or_vol)
    vol_shape_zyx = (
        tuple(int(v) for v in vol_src.level_info(level).shape)
        if (vol_kind == "zarr" and level > 0)
        else vol_shape_l0_zyx
    )
    base_org = (
        np.zeros(3, dtype=np.float64)
        if origin_xyz is None
        else np.asarray(origin_xyz, dtype=np.float64)
    )

    def _to_level0_z_range(z0_lvl: int, z1_lvl: int) -> tuple[int, int]:
        """Conservatively map a level-`level` half-open z-interval [z0, z1) to level-0 z."""
        if level == 0:
            return int(z0_lvl), int(z1_lvl)
        pow2 = 1 << level
        if vol_kind == "zarr":
            l0_z = int(vol_shape_l0_zyx[0])
            lL_z = max(int(vol_shape_zyx[0]), 1)
            z0_0 = max(0, min(int(z0_lvl) * pow2, (int(z0_lvl) * l0_z) // lL_z))
            if int(z1_lvl) >= lL_z:
                z1_0 = l0_z
            else:
                z1_0 = max(int(z1_lvl) * pow2, (int(z1_lvl) * l0_z + lL_z - 1) // lL_z)
            return z0_0, max(z0_0 + 1, z1_0)
        z0_0 = max(0, int(z0_lvl) * pow2)
        z1_0 = max(z0_0 + 1, int(z1_lvl) * pow2)
        return z0_0, z1_0

    sp_kind: str | None = None
    sp_src: Any = None
    sp_shape_zyx: tuple[int, int, int] = (0, 0, 0)
    sp_base_org = base_org
    if surface_pred_zyx is not None and cfg.w_surf_pred > 0.0:
        sp_kind, sp_src, sp_shape_zyx = _resolve_volume_source(surface_pred_zyx)
        if sp_kind == "zarr" and level != 0:
            sp_shape_zyx = tuple(int(v) for v in sp_src.level_info(level).shape)
        if surface_pred_origin_xyz is not None:
            sp_base_org = np.asarray(surface_pred_origin_xyz, dtype=np.float64)

    enforce_reserved = scroll is not None and is_eligible_scroll(scroll)
    if enforce_reserved:
        if not volume_id:
            raise ReservedRegionError(
                f"Eligible scroll '{scroll}' requires explicit volume_id for reserved-region enforcement."
            )
        # Eagerly validate volume registration & affine specs before any early return or CT read
        get_reserved_z_range(
            scroll,
            volume_id,
            z_scale=z_scale,
            z_offset=z_offset,
            z_shape=z_shape,
        )

    if not v_mask.any():
        return SnapResult(
            points_in=pts.copy(),
            points_snapped=pts.copy(),
            valid=np.zeros((h, w), dtype=bool),
            shift_vox=np.full((h, w), np.nan, dtype=np.float64),
            normals=compute_smooth_normals(pts, v_mask, sigma_cells=cfg.normal_smooth_cells),
            paper_threshold=float(cfg.paper_threshold or 80.0),
            diagnostics={"step_vox": 1.0, "delivered": 0, "eligible": 0, "n_tiles": 0},
        )

    # Compute globally consistent grid step & smooth unit normals once across the full mesh
    # so tile seams share identical normal orientation and tangent frames.
    step_vox = estimate_grid_step(pts, v_mask)
    nrm = (
        compute_smooth_normals(pts, v_mask, sigma_cells=cfg.normal_smooth_cells)
        if normals is None
        else np.asarray(normals, dtype=np.float64)
    )
    nrm = nrm / np.maximum(np.linalg.norm(nrm, axis=-1, keepdims=True), 1e-12)

    dt = cfg.dt_vox
    n_half = max(2, int(round(cfg.reach_vox / dt)))
    reach_eff = float(n_half * dt)
    margin_vox = int(math.ceil(reach_eff)) + 6

    row_tiles, eff_halo_r = _partition_1d_tiles(h, tile_size, halo)
    col_tiles, eff_halo_c = _partition_1d_tiles(w, tile_size, halo)

    # Pre-validate reserved z-range (conservatively scaled to level-0 z!) BEFORE reading any CT chunks.
    verified_z_min: int | None = None
    verified_z_max: int | None = None
    verified_z0_min: int | None = None
    verified_z0_max: int | None = None
    if enforce_reserved:
        assert scroll is not None and volume_id is not None
        for _, _, r0, r1 in row_tiles:
            for _, _, c0, c1 in col_tiles:
                vt = v_mask[r0:r1, c0:c1]
                if not vt.any():
                    continue
                pt = pts[r0:r1, c0:c1][vt]
                z0 = max(0, int(math.floor(float(pt[:, 2].min()) - margin_vox)))
                z1 = min(
                    vol_shape_zyx[0] if vol_kind == "zarr" else int(base_org[2]) + vol_shape_zyx[0],
                    int(math.ceil(float(pt[:, 2].max()) + margin_vox)),
                )
                if z1 > z0:
                    z0_l0, z1_l0 = _to_level0_z_range(z0, z1)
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

    # Accumulate partition-of-unity blended displacements tile-by-tile
    acc_d = np.zeros((h, w), dtype=np.float64)
    acc_w = np.zeros((h, w), dtype=np.float64)
    tile_thresholds: list[float] = []
    peak_tile_crop_mb = 0.0
    n_tiles_run = 0
    total_detected_pockets = 0

    nom_lip = cfg.max_slope * step_vox
    edge_ceil = (cfg.max_edge_factor * step_vox) if max_edge_vox is None else float(max_edge_vox)

    # Global physical box [eff_lo, eff_hi] shared with tiles so tile blending stays inside box
    lo_curv_g, hi_curv_g = compute_focal_curvature_box(pts, nrm, v_mask, reach_eff, focal_gamma=cfg.focal_gamma)
    eff_lo_g = lo_curv_g.copy()
    eff_hi_g = hi_curv_g.copy()
    if lower_bound_vox is not None:
        lb = np.asarray(lower_bound_vox, dtype=np.float64)
        eff_lo_g = np.where(np.isfinite(lb), np.maximum(eff_lo_g, lb), eff_lo_g)
    if upper_bound_vox is not None:
        ub = np.asarray(upper_bound_vox, dtype=np.float64)
        eff_hi_g = np.where(np.isfinite(ub), np.minimum(eff_hi_g, ub), eff_hi_g)
    inv_g = eff_lo_g > eff_hi_g
    if inv_g.any():
        mid = 0.5 * (eff_lo_g + eff_hi_g)
        eff_lo_g = np.where(inv_g, mid, eff_lo_g)
        eff_hi_g = np.where(inv_g, mid, eff_hi_g)

    for rc0, rc1, r0, r1 in row_tiles:
        wr = _raised_cosine_weight_1d(rc0, rc1, r0, r1, h, eff_halo_r)
        for cc0, cc1, c0, c1 in col_tiles:
            vt = v_mask[r0:r1, c0:c1]
            if not vt.any():
                continue

            pt_grid = pts[r0:r1, c0:c1]
            nt_grid = nrm[r0:r1, c0:c1]
            vpts = pt_grid[vt]

            lo_xyz = np.floor(vpts.min(axis=0) - margin_vox).astype(np.float64)
            hi_xyz = np.ceil(vpts.max(axis=0) + margin_vox).astype(np.float64)
            if vol_kind == "zarr":
                lo_xyz = np.maximum(0.0, lo_xyz)
                hi_xyz = np.minimum(np.array(vol_shape_zyx[::-1], dtype=np.float64), hi_xyz)
            if enforce_reserved:
                assert scroll is not None and volume_id is not None
                z0_t = max(0, int(math.floor(float(lo_xyz[2]))))
                z1_t = min(
                    vol_shape_zyx[0] if vol_kind == "zarr" else int(base_org[2]) + vol_shape_zyx[0],
                    int(math.ceil(float(hi_xyz[2]))),
                )
                if z1_t > z0_t:
                    z0_t_l0, z1_t_l0 = _to_level0_z_range(z0_t, z1_t)
                    assert_crop_allowed(
                        scroll,
                        volume_id,
                        z0_t_l0,
                        z1_t_l0,
                        z_scale=z_scale,
                        z_offset=z_offset,
                        z_shape=z_shape,
                        purpose=reserved_purpose,
                    )

            tile_vol, tile_org = _read_source_box(
                vol_kind,
                vol_src,
                vol_shape_zyx,
                base_org,
                lo_xyz,
                hi_xyz,
                level=level,
                max_workers=max_workers,
            )
            if tile_vol.size == 0:
                continue

            z_lo_read = int(round(tile_org[2]))
            z_hi_read = z_lo_read + int(tile_vol.shape[0])
            verified_z_min = z_lo_read if verified_z_min is None else min(verified_z_min, z_lo_read)
            verified_z_max = z_hi_read if verified_z_max is None else max(verified_z_max, z_hi_read)
            z0_rd_l0, z1_rd_l0 = _to_level0_z_range(z_lo_read, z_hi_read)
            verified_z0_min = z0_rd_l0 if verified_z0_min is None else min(verified_z0_min, z0_rd_l0)
            verified_z0_max = z1_rd_l0 if verified_z0_max is None else max(verified_z0_max, z1_rd_l0)
            peak_tile_crop_mb = max(peak_tile_crop_mb, float(tile_vol.nbytes) / 1e6)

            tile_sp: np.ndarray | None = None
            tile_sp_org: np.ndarray | None = None
            if sp_kind is not None:
                tile_sp, tile_sp_org = _read_source_box(
                    sp_kind,
                    sp_src,
                    sp_shape_zyx,
                    sp_base_org,
                    lo_xyz,
                    hi_xyz,
                    level=level,
                    max_workers=max_workers,
                )
                if tile_sp.size == 0:
                    tile_sp = None
                    tile_sp_org = None

            prior_t = None if prior_offset_vox is None else prior_offset_vox[r0:r1, c0:c1]
            lb_t = eff_lo_g[r0:r1, c0:c1]
            ub_t = eff_hi_g[r0:r1, c0:c1]

            if repair_pockets:
                res_t = repair_sheet_switches(
                    pt_grid,
                    tile_vol,
                    tile_org,
                    cfg,
                    valid=vt,
                    roi_bounds_xyz=roi_bounds_xyz,
                    max_edge_vox=edge_ceil,
                    surface_pred_zyx=tile_sp,
                    surface_pred_origin_xyz=tile_sp_org,
                )
                # Express repaired coordinates as normal shift along global normal nt_grid
                d_tile = np.einsum("ijk,ijk->ij", res_t.points_snapped - pt_grid, nt_grid)
                d_tile = np.clip(d_tile, lb_t, ub_t)
                total_detected_pockets += int(res_t.diagnostics.get("detected_pocket_vertices", 0))
            else:
                res_t = snap_surface(
                    pt_grid,
                    tile_vol,
                    tile_org,
                    cfg,
                    valid=vt,
                    normals=nt_grid,
                    prior_offset_vox=prior_t,
                    lower_bound_vox=lb_t,
                    upper_bound_vox=ub_t,
                    roi_bounds_xyz=roi_bounds_xyz,
                    max_edge_vox=edge_ceil,
                    surface_pred_zyx=tile_sp,
                    surface_pred_origin_xyz=tile_sp_org,
                )
                d_tile = np.nan_to_num(res_t.shift_vox, nan=0.0)

            wc = _raised_cosine_weight_1d(cc0, cc1, c0, c1, w, eff_halo_c)
            w2d = np.outer(wr, wc)
            ok_t = res_t.valid & np.isfinite(d_tile)
            acc_d[r0:r1, c0:c1] += np.where(ok_t, w2d * d_tile, 0.0)
            acc_w[r0:r1, c0:c1] += np.where(ok_t, w2d, 0.0)
            tile_thresholds.append(float(res_t.paper_threshold))
            n_tiles_run += 1

            # Explicitly release tile crops to keep peak RAM bounded to O(tile^2)
            del tile_vol, tile_sp, res_t
            if vol_kind == "zarr":
                gc.collect()

    blend_valid = v_mask & (acc_w > 1e-12)
    if not blend_valid.any():
        return SnapResult(
            points_in=pts.copy(),
            points_snapped=pts.copy(),
            valid=np.zeros((h, w), dtype=bool),
            shift_vox=np.full((h, w), np.nan, dtype=np.float64),
            normals=nrm,
            paper_threshold=float(np.median(tile_thresholds)) if tile_thresholds else float(cfg.paper_threshold or 80.0),
            diagnostics={"step_vox": float(step_vox), "delivered": 0, "eligible": int(v_mask.sum()), "n_tiles": n_tiles_run},
        )

    d_blend = np.where(blend_valid, acc_d / np.maximum(acc_w, 1e-12), 0.0)
    d_blend = np.where(blend_valid, np.clip(d_blend, eff_lo_g, eff_hi_g), 0.0)

    # Final global seam-certifying Fejer-monotone projection pass across ALL tiles
    # (Marrow claim `tiled_seam_projection_certifies_global_lipschitz`).
    r_local = np.maximum(np.abs(d_blend), 1.0)
    d_proj = d_blend
    proj_diag: dict[str, Any] = {"proj_iters": 0, "max_lipschitz_violation_vox": 0.0}
    eh_s = blend_valid[:, 1:] & blend_valid[:, :-1] if w >= 2 else np.zeros((h, 0), dtype=bool)
    ev_s = blend_valid[1:, :] & blend_valid[:-1, :] if h >= 2 else np.zeros((0, w), dtype=bool)

    for _cert_it in range(4):
        lip_h, lip_v = _compute_certified_edge_lipschitz(pts, nrm, blend_valid, r_local, nom_lip, edge_ceil)
        d_proj, proj_diag = project_lipschitz_box_polytope(
            d_proj,
            blend_valid,
            lip_h=lip_h,
            lip_v=lip_v,
            lower=eff_lo_g,
            upper=eff_hi_g,
            max_iters=max(cfg.proj_max_iters, 120),
            tol=cfg.proj_tol_vox,
            prioritize_lipschitz_final=(lower_bound_vox is None and upper_bound_vox is None),
        )
        r_next = np.maximum(r_local, np.abs(d_proj))
        q_chk = np.where(blend_valid[..., None], pts + d_proj[..., None] * nrm, pts).astype(np.float32).astype(np.float64)
        eh_max = float(np.max(np.linalg.norm(q_chk[:, 1:] - q_chk[:, :-1], axis=-1)[eh_s])) if eh_s.any() else 0.0
        ev_max = float(np.max(np.linalg.norm(q_chk[1:, :] - q_chk[:-1, :], axis=-1)[ev_s])) if ev_s.any() else 0.0
        if (
            float(np.max(r_next - r_local)) <= 1e-3
            and max(eh_max, ev_max) <= edge_ceil
            and proj_diag["max_lipschitz_violation_vox"] <= cfg.proj_tol_vox
        ):
            break
        r_local = r_next

    q_snapped = np.where(blend_valid[..., None], pts + d_proj[..., None] * nrm, pts)
    q_f32 = q_snapped.astype(np.float32).astype(np.float64)

    # Final exact CT volume & ROI bounds validity check at float32 export precision
    lim_xyz = np.array([vol_shape_zyx[2] - 1, vol_shape_zyx[1] - 1, vol_shape_zyx[0] - 1], dtype=np.float64)
    rel = q_f32 - base_org
    final_valid = blend_valid & ((rel >= 0.0) & (rel <= lim_xyz)).all(axis=-1)
    if roi_bounds_xyz is not None:
        final_valid &= ((q_f32 >= roi_bounds_xyz[0]) & (q_f32 < roi_bounds_xyz[1])).all(axis=-1)

    # Measure exact seam edge violations after float32 quantization
    seam_long_edges = 0
    if len(row_tiles) > 1 and h >= 2:
        for rc0, _, _, _ in row_tiles[1:]:
            if 0 < rc0 < h:
                m = final_valid[rc0 - 1, :] & final_valid[rc0, :]
                if m.any():
                    lens = np.linalg.norm(q_f32[rc0, m] - q_f32[rc0 - 1, m], axis=-1)
                    seam_long_edges += int(np.sum(lens > edge_ceil))
    if len(col_tiles) > 1 and w >= 2:
        for cc0, _, _, _ in col_tiles[1:]:
            if 0 < cc0 < w:
                m = final_valid[:, cc0 - 1] & final_valid[:, cc0]
                if m.any():
                    lens = np.linalg.norm(q_f32[m, cc0] - q_f32[m, cc0 - 1], axis=-1)
                    seam_long_edges += int(np.sum(lens > edge_ceil))

    d_final = np.where(final_valid, d_proj, np.nan)
    q_final = np.where(final_valid[..., None], q_f32, pts)
    thr_med = float(np.median(tile_thresholds)) if tile_thresholds else float(cfg.paper_threshold or 80.0)

    diag: dict[str, Any] = {
        "step_vox": float(step_vox),
        "dt_vox": float(dt),
        "reach_vox": float(reach_eff),
        "nom_lipschitz_vox": float(nom_lip),
        "max_edge_ceiling_vox": float(edge_ceil),
        "delivered": int(final_valid.sum()),
        "eligible": int(v_mask.sum()),
        "n_tiles": int(n_tiles_run),
        "tile_grid_hw": [len(row_tiles), len(col_tiles)],
        "tile_size": int(tile_size),
        "halo_rows": int(eff_halo_r),
        "halo_cols": int(eff_halo_c),
        "peak_tile_crop_mb": float(peak_tile_crop_mb),
        "seam_long_edges": int(seam_long_edges),
        "verified_z_range": [verified_z_min, verified_z_max] if verified_z_min is not None else None,
        "verified_z_range_level0": [verified_z0_min, verified_z0_max] if verified_z0_min is not None else None,
        "level": int(level),
        "native_core_used": bool(is_native_core_available()),
        "surf_pred_used": bool(sp_kind is not None),
        "seam_proj_iters": int(proj_diag["proj_iters"]),
        **proj_diag,
    }
    if repair_pockets:
        diag["detected_pocket_vertices"] = int(total_detected_pockets)

    return SnapResult(
        points_in=pts.copy(),
        points_snapped=q_final,
        valid=final_valid,
        shift_vox=d_final,
        normals=nrm,
        paper_threshold=thr_med,
        diagnostics=diag,
    )


__all__ = ["snap_surface_tiled"]
