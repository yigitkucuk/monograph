"""Standalone `.tifxyz` CT/ink strip renderer and multi-tool PCL winding exporter.

Provides two standalone, zero-`shared`-import utilities for Vesuvius Challenge
surfaces produced by ScrollFoliate, SpiraFolia, sheetwalk, or turncount:

1. ``render_tifxyz_ct_strip``:
   Loads any ``.tifxyz`` surface, bilinearly upsamples strictly inside the valid
   (non-``-1``) mask to ~1 voxel spacing (scaled by ``scale_factor``), trilinearly
   samples raw CT (or slab-MIP across ``slab_offsets_vox``) from a dense 3D numpy
   array or ``S3ZarrClient``, optionally blends an ink overlay on non-eligible
   scrolls ONLY (fail-closed Grand Prize compliance gate), and writes a crisp
   auto-contrasted PNG (1-99.5% percentile ``uint8`` grayscale or RGB overlay).

2. ``export_pcl_from_windings_dir``:
   Loads any numbered ``.tifxyz`` directory across ecosystem layouts
   (ScrollFoliate ``meta["turn"]``/``foliation.turn``, SpiraFolia ``wNNN_k``,
   sheetwalk ``wNNN``, or turncount), normalizes optional ``certificate.tif``
   (explicitly flagging when absent and defaulted to ``100.0``), and delegates to
   ``recto_snap.global_k12.export_spiral_fit_constraints`` to emit ScrollPrize
   ``vc_pointcollections_json_version: "1"`` ``relative_windings.json``.
"""

from __future__ import annotations

import inspect
import json
import math
import re
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import tifffile
from PIL import Image
from scipy import ndimage

from recto_snap._standalone_io import (
    ELIGIBLE_SCROLLS,
    TifxyzMesh,
    assert_crop_allowed,
    is_eligible_scroll,
)
from recto_snap.external_refiner import load_external_tifxyz
from recto_snap.global_k12 import export_spiral_fit_constraints
from recto_snap.whole_scroll import WindingSurface

_NORMALIZED_ELIGIBLE: frozenset[str] = frozenset(
    re.sub(r"[^a-z0-9]", "", name.lower()) for name in ELIGIBLE_SCROLLS
)
_VALID_TOOLS: frozenset[str] = frozenset(
    {"auto", "scrollfoliate", "spirafolia", "sheetwalk", "turncount"}
)
_MAX_ZARR_TILE_VOXELS: int = 32 * 1024 * 1024


# ---------------------------------------------------------------------------
# Internal helpers: compliance, geometry, interpolation, certificate parsing
# ---------------------------------------------------------------------------


def _is_scroll_eligible_strict(scroll: str) -> bool:
    """Return True if ``scroll`` matches any Grand Prize eligible scroll (exact or normalized)."""
    s_clean = scroll.strip()
    if is_eligible_scroll(s_clean):
        return True
    s_norm = re.sub(r"[^a-z0-9]", "", s_clean.lower())
    return s_norm in _NORMALIZED_ELIGIBLE


def _enforce_ink_compliance_gate(
    scroll: str | None,
    volume_id: str | None,
    *,
    z0: int | None = None,
    z1: int | None = None,
) -> dict[str, Any]:
    """Fail-closed Grand Prize compliance gate for any ``ink_source`` overlay request.

    Refuses with ``PermissionError`` whenever ``scroll`` is ``None``, blank, non-string,
    or matches an eligible Grand Prize scroll (even if the z-range is non-reserved).
    When ``z0`` and ``z1`` are supplied for a non-eligible scroll, also calls
    ``assert_crop_allowed`` and returns its audit record.
    """
    if scroll is None or not isinstance(scroll, str) or not scroll.strip():
        raise PermissionError(
            "Fail-closed compliance refusal: ink_source overlay requires an explicit "
            "non-eligible scroll name (got scroll=None/empty)."
        )
    s_clean = scroll.strip()
    if _is_scroll_eligible_strict(s_clean):
        raise PermissionError(
            f"Fail-closed Grand Prize compliance refusal: ink_source overlay is strictly "
            f"forbidden on eligible scroll '{s_clean}'."
        )
    if z0 is not None and z1 is not None:
        return assert_crop_allowed(
            s_clean,
            str(volume_id) if volume_id is not None else "unknown",
            int(z0),
            int(z1),
            purpose="ink_overlay",
        )
    return {
        "allowed": True,
        "eligible_scroll": False,
        "scroll": s_clean,
        "volume": str(volume_id) if volume_id is not None else None,
        "purpose": "ink_overlay",
    }


def _strict_valid_mask(mesh: TifxyzMesh) -> np.ndarray:
    """Boolean validity mask rejecting non-finite, ``mask != 255``, and ``-1`` sentinels."""
    return (
        mesh.valid_mask(strict_sentinel=True)
        & (mesh.x > -0.5)
        & (mesh.y > -0.5)
        & (mesh.z > -0.5)
    )


def _measure_step_uv(
    pts_xyz: np.ndarray,
    valid: np.ndarray,
    meta: dict[str, Any],
) -> tuple[float, float]:
    """Measure median neighbor spacing ``(step_u_vox, step_v_vox)`` along cols/rows."""
    sx, sy = 0.05, 0.05
    sc = meta.get("scale")
    if isinstance(sc, (int, float)) and math.isfinite(float(sc)) and float(sc) > 0.0:
        sx = sy = float(sc)
    elif isinstance(sc, (list, tuple)) and len(sc) >= 2:
        if math.isfinite(float(sc[0])) and float(sc[0]) > 0.0:
            sx = float(sc[0])
        if math.isfinite(float(sc[1])) and float(sc[1]) > 0.0:
            sy = float(sc[1])

    fallback_u = 1.0 / sx
    fallback_v = 1.0 / sy

    step_u = fallback_u
    if pts_xyz.shape[1] >= 2:
        mu = valid[:, 1:] & valid[:, :-1]
        if bool(mu.any()):
            du = np.linalg.norm(pts_xyz[:, 1:] - pts_xyz[:, :-1], axis=-1)[mu]
            du_fin = du[np.isfinite(du) & (du > 1e-6)]
            if du_fin.size > 0:
                step_u = float(np.median(du_fin))

    step_v = fallback_v
    if pts_xyz.shape[0] >= 2:
        mv = valid[1:, :] & valid[:-1, :]
        if bool(mv.any()):
            dv = np.linalg.norm(pts_xyz[1:, :] - pts_xyz[:-1, :], axis=-1)[mv]
            dv_fin = dv[np.isfinite(dv) & (dv > 1e-6)]
            if dv_fin.size > 0:
                step_v = float(np.median(dv_fin))

    return max(step_u, 1e-4), max(step_v, 1e-4)


def _bilinear_upsample_masked_xyz(
    pts_xyz: np.ndarray,
    valid: np.ndarray,
    out_h: int,
    out_w: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Bilinearly resample ``(H, W, 3)`` strictly across valid corners (zero ``-1`` bleed)."""
    h, w, _ = pts_xyz.shape
    if out_h == h and out_w == w:
        pts_out = np.where(valid[..., None], pts_xyz, np.nan).astype(np.float64, copy=True)
        return pts_out, valid.astype(bool, copy=True)

    r_coords = np.linspace(0.0, float(max(0, h - 1)), out_h, dtype=np.float64)
    c_coords = np.linspace(0.0, float(max(0, w - 1)), out_w, dtype=np.float64)

    r0 = np.floor(r_coords).astype(np.int64)
    c0 = np.floor(c_coords).astype(np.int64)
    r1 = np.minimum(r0 + 1, h - 1)
    c1 = np.minimum(c0 + 1, w - 1)
    fr = (r_coords - r0)[:, None]
    fc = (c_coords - c0)[None, :]

    w00 = (1.0 - fr) * (1.0 - fc)
    w01 = (1.0 - fr) * fc
    w10 = fr * (1.0 - fc)
    w11 = fr * fc

    # Replace invalid source coords with 0 before weighted sum so NaN/Inf/-1 never poison
    # valid edge/vertex pixels whose weight on the invalid corner is zero.
    safe_pts = np.where(valid[..., None], pts_xyz, 0.0)

    v00 = valid[r0[:, None], c0[None, :]]
    v01 = valid[r0[:, None], c1[None, :]]
    v10 = valid[r1[:, None], c0[None, :]]
    v11 = valid[r1[:, None], c1[None, :]]

    eps = 1e-6
    valid_out = (
        ((w00 <= eps) | v00)
        & ((w01 <= eps) | v01)
        & ((w10 <= eps) | v10)
        & ((w11 <= eps) | v11)
    )

    out = (
        w00[..., None] * safe_pts[r0[:, None], c0[None, :]]
        + w01[..., None] * safe_pts[r0[:, None], c1[None, :]]
        + w10[..., None] * safe_pts[r1[:, None], c0[None, :]]
        + w11[..., None] * safe_pts[r1[:, None], c1[None, :]]
    )
    out[~valid_out] = np.nan
    return out, valid_out


def _compute_masked_unit_normals(pts_xyz: np.ndarray, valid: np.ndarray) -> np.ndarray:
    """Compute unit surface normals ``(H, W, 3)`` using valid central/one-sided differences."""
    h, w, _ = pts_xyz.shape
    du = np.zeros((h, w, 3), dtype=np.float64)
    dv = np.zeros((h, w, 3), dtype=np.float64)

    if w >= 2:
        # Central difference where both neighbors are valid
        if w >= 3:
            c_ok = valid[:, 1:-1] & valid[:, :-2] & valid[:, 2:]
            du[:, 1:-1] = np.where(
                c_ok[..., None], 0.5 * (pts_xyz[:, 2:] - pts_xyz[:, :-2]), du[:, 1:-1]
            )
            has_du_mid = c_ok
        else:
            has_du_mid = np.zeros((h, 0), dtype=bool)
        # Forward difference fallback
        fwd_ok = valid[:, :-1] & valid[:, 1:]
        if w >= 3:
            use_fwd = fwd_ok[:, 1:] & ~has_du_mid
            du[:, 1:-1] = np.where(
                use_fwd[..., None], pts_xyz[:, 2:] - pts_xyz[:, 1:-1], du[:, 1:-1]
            )
            has_du_mid = has_du_mid | use_fwd
        du[:, 0] = np.where(fwd_ok[:, 0, None], pts_xyz[:, 1] - pts_xyz[:, 0], 0.0)
        # Backward difference fallback
        if w >= 3:
            use_bwd = fwd_ok[:, :-1] & ~has_du_mid
            du[:, 1:-1] = np.where(
                use_bwd[..., None], pts_xyz[:, 1:-1] - pts_xyz[:, :-2], du[:, 1:-1]
            )
        du[:, -1] = np.where(fwd_ok[:, -1, None], pts_xyz[:, -1] - pts_xyz[:, -2], 0.0)

    if h >= 2:
        if h >= 3:
            c_ok = valid[1:-1, :] & valid[:-2, :] & valid[2:, :]
            dv[1:-1, :] = np.where(
                c_ok[..., None], 0.5 * (pts_xyz[2:, :] - pts_xyz[:-2, :]), dv[1:-1, :]
            )
            has_dv_mid = c_ok
        else:
            has_dv_mid = np.zeros((0, w), dtype=bool)
        fwd_ok = valid[:-1, :] & valid[1:, :]
        if h >= 3:
            use_fwd = fwd_ok[1:, :] & ~has_dv_mid
            dv[1:-1, :] = np.where(
                use_fwd[..., None], pts_xyz[2:, :] - pts_xyz[1:-1, :], dv[1:-1, :]
            )
            has_dv_mid = has_dv_mid | use_fwd
        dv[0, :] = np.where(fwd_ok[0, :, None], pts_xyz[1, :] - pts_xyz[0, :], 0.0)
        if h >= 3:
            use_bwd = fwd_ok[:-1, :] & ~has_dv_mid
            dv[1:-1, :] = np.where(
                use_bwd[..., None], pts_xyz[1:-1, :] - pts_xyz[:-2, :], dv[1:-1, :]
            )
        dv[-1, :] = np.where(fwd_ok[-1, :, None], pts_xyz[-1, :] - pts_xyz[-2, :], 0.0)

    nrm = np.cross(du, dv)
    nlen = np.linalg.norm(nrm, axis=-1)
    good = valid & np.isfinite(nlen) & (nlen > 1e-8)
    out = np.zeros((h, w, 3), dtype=np.float64)
    out[good] = nrm[good] / nlen[good, None]
    # Fallback normal for isolated 1px strips or degenerate vertices: +z
    fallback = valid & ~good
    out[fallback, 2] = 1.0
    return out


def _is_zarr_source(src: Any) -> bool:
    return callable(getattr(src, "level_info", None)) and callable(getattr(src, "read_crop", None))


def _source_level_scale_zyx(src: Any, level: int) -> tuple[float, float, float]:
    """Return coordinate scale ``(sz, sy, sx)`` from level-0 voxel space into ``level``."""
    if not _is_zarr_source(src) or int(level) == 0:
        return (1.0, 1.0, 1.0)
    sh0 = tuple(int(v) for v in src.level_info(0).shape)[-3:]
    shl = tuple(int(v) for v in src.level_info(int(level)).shape)[-3:]
    return (
        float(shl[0]) / float(max(sh0[0], 1)),
        float(shl[1]) / float(max(sh0[1], 1)),
        float(shl[2]) / float(max(sh0[2], 1)),
    )


def _sample_dense_slab_mip(
    vol: np.ndarray,
    pts_xyz_l0: np.ndarray,
    normals_l0: np.ndarray | None,
    valid: np.ndarray,
    offsets_vox: tuple[float, ...],
) -> tuple[np.ndarray, np.ndarray]:
    """Trilinearly sample a dense 3D ``(Z, Y, X)`` array with slab-MIP over ``offsets_vox``."""
    if vol.ndim != 3:
        raise ValueError(f"Expected 3D volume (Z, Y, X), got shape {vol.shape}")
    nz, ny, nx = vol.shape
    h, w = valid.shape
    out = np.full((h, w), -np.inf, dtype=np.float32)
    any_ok = np.zeros((h, w), dtype=bool)
    if not bool(valid.any()):
        return np.full((h, w), np.nan, dtype=np.float32), any_ok

    vol_f32 = np.asarray(vol, dtype=np.float32)
    vr, vc = np.nonzero(valid)
    px = pts_xyz_l0[vr, vc, 0]
    py = pts_xyz_l0[vr, vc, 1]
    pz = pts_xyz_l0[vr, vc, 2]
    nx_v = normals_l0[vr, vc, 0] if normals_l0 is not None else None
    ny_v = normals_l0[vr, vc, 1] if normals_l0 is not None else None
    nz_v = normals_l0[vr, vc, 2] if normals_l0 is not None else None

    for off in offsets_vox:
        if off != 0.0 and nx_v is not None and ny_v is not None and nz_v is not None:
            qx = px + off * nx_v
            qy = py + off * ny_v
            qz = pz + off * nz_v
        else:
            qx, qy, qz = px, py, pz
        inb = (
            np.isfinite(qx)
            & np.isfinite(qy)
            & np.isfinite(qz)
            & (qz >= 0.0)
            & (qz <= float(nz - 1))
            & (qy >= 0.0)
            & (qy <= float(ny - 1))
            & (qx >= 0.0)
            & (qx <= float(nx - 1))
        )
        if not bool(inb.any()):
            continue
        vals = ndimage.map_coordinates(
            vol_f32,
            [qz[inb], qy[inb], qx[inb]],
            order=1,
            mode="nearest",
            prefilter=False,
        ).astype(np.float32, copy=False)
        rr = vr[inb]
        cc = vc[inb]
        out[rr, cc] = np.maximum(out[rr, cc], vals)
        any_ok[rr, cc] = True

    out[~any_ok] = np.nan
    return out, any_ok


def _sample_zarr_slab_mip(
    src: Any,
    pts_xyz_l0: np.ndarray,
    normals_l0: np.ndarray | None,
    valid: np.ndarray,
    offsets_vox: tuple[float, ...],
    *,
    level: int = 0,
    max_workers: int = 8,
    tile_hw: int = 256,
) -> tuple[np.ndarray, np.ndarray]:
    """Tile-wise trilinear slab-MIP sampling from an ``S3ZarrClient`` with bounded RAM."""
    info = src.level_info(int(level))
    if len(info.shape) != 3:
        raise ValueError(f"Expected 3D Zarr volume, got shape {info.shape}")
    nz, ny, nx = (int(v) for v in info.shape)
    sz, sy, sx = _source_level_scale_zyx(src, int(level))
    h, w = valid.shape
    out = np.full((h, w), np.nan, dtype=np.float32)
    any_ok = np.zeros((h, w), dtype=bool)
    if not bool(valid.any()):
        return out, any_ok

    accepts_max_workers = "max_workers" in inspect.signature(src.read_crop).parameters

    def _run_tile(r0: int, r1: int, c0: int, c1: int) -> None:
        v_sub = valid[r0:r1, c0:c1]
        if not bool(v_sub.any()):
            return
        vr, vc = np.nonzero(v_sub)
        px = pts_xyz_l0[r0 + vr, c0 + vc, 0]
        py = pts_xyz_l0[r0 + vr, c0 + vc, 1]
        pz = pts_xyz_l0[r0 + vr, c0 + vc, 2]
        nx_v = normals_l0[r0 + vr, c0 + vc, 0] if normals_l0 is not None else None
        ny_v = normals_l0[r0 + vr, c0 + vc, 1] if normals_l0 is not None else None
        nz_v = normals_l0[r0 + vr, c0 + vc, 2] if normals_l0 is not None else None

        # Compute tight bounding box across all offsets in level coordinates.
        z_min = float("inf")
        z_max = float("-inf")
        y_min = float("inf")
        y_max = float("-inf")
        x_min = float("inf")
        x_max = float("-inf")
        offset_coords: list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = []
        for off in offsets_vox:
            if off != 0.0 and nx_v is not None and ny_v is not None and nz_v is not None:
                qz = (pz + off * nz_v) * sz
                qy = (py + off * ny_v) * sy
                qx = (px + off * nx_v) * sx
            else:
                qz = pz * sz
                qy = py * sy
                qx = px * sx
            inb = (
                np.isfinite(qz)
                & np.isfinite(qy)
                & np.isfinite(qx)
                & (qz >= 0.0)
                & (qz <= float(nz - 1))
                & (qy >= 0.0)
                & (qy <= float(ny - 1))
                & (qx >= 0.0)
                & (qx <= float(nx - 1))
            )
            offset_coords.append((qz, qy, qx, inb))
            if bool(inb.any()):
                z_min = min(z_min, float(qz[inb].min()))
                z_max = max(z_max, float(qz[inb].max()))
                y_min = min(y_min, float(qy[inb].min()))
                y_max = max(y_max, float(qy[inb].max()))
                x_min = min(x_min, float(qx[inb].min()))
                x_max = max(x_max, float(qx[inb].max()))

        if not math.isfinite(z_min):
            return

        z0 = max(0, int(math.floor(z_min)))
        z1 = min(nz, int(math.ceil(z_max)) + 1)
        y0 = max(0, int(math.floor(y_min)))
        y1 = min(ny, int(math.ceil(y_max)) + 1)
        x0 = max(0, int(math.floor(x_min)))
        x1 = min(nx, int(math.ceil(x_max)) + 1)
        if z1 <= z0 or y1 <= y0 or x1 <= x0:
            return

        box_vox = (z1 - z0) * (y1 - y0) * (x1 - x0)
        if box_vox > _MAX_ZARR_TILE_VOXELS and (r1 - r0 > 16 or c1 - c0 > 16):
            if (r1 - r0) >= (c1 - c0):
                rm = (r0 + r1) // 2
                _run_tile(r0, rm, c0, c1)
                _run_tile(rm, r1, c0, c1)
            else:
                cm = (c0 + c1) // 2
                _run_tile(r0, r1, c0, cm)
                _run_tile(r0, r1, cm, c1)
            return

        read_kw: dict[str, Any] = {"level": int(level)}
        if accepts_max_workers:
            read_kw["max_workers"] = int(max_workers)
        crop = np.asarray(
            src.read_crop(
                (slice(z0, z1), slice(y0, y1), slice(x0, x1)),
                **read_kw,
            ),
            dtype=np.float32,
        )
        tile_vals = np.full(vr.shape[0], -np.inf, dtype=np.float32)
        tile_ok = np.zeros(vr.shape[0], dtype=bool)
        for qz, qy, qx, inb in offset_coords:
            if not bool(inb.any()):
                continue
            vals = ndimage.map_coordinates(
                crop,
                [qz[inb] - float(z0), qy[inb] - float(y0), qx[inb] - float(x0)],
                order=1,
                mode="nearest",
                prefilter=False,
            ).astype(np.float32, copy=False)
            tile_vals[inb] = np.maximum(tile_vals[inb], vals)
            tile_ok[inb] = True

        if bool(tile_ok.any()):
            rr = r0 + vr[tile_ok]
            cc = c0 + vc[tile_ok]
            out[rr, cc] = tile_vals[tile_ok]
            any_ok[rr, cc] = True

    th = max(16, int(tile_hw))
    for r0 in range(0, h, th):
        for c0 in range(0, w, th):
            _run_tile(r0, min(r0 + th, h), c0, min(c0 + th, w))

    return out, any_ok


def _auto_contrast_u8(
    vals: np.ndarray,
    valid: np.ndarray,
) -> tuple[np.ndarray, float, float]:
    """Scale valid pixels using 1-99.5% percentiles into ``uint8`` grayscale (invalid=0)."""
    if not bool(valid.any()):
        return np.zeros(vals.shape, dtype=np.uint8), 0.0, 1.0
    v = vals[valid].astype(np.float64, copy=False)
    v = v[np.isfinite(v)]
    if v.size == 0:
        return np.zeros(vals.shape, dtype=np.uint8), 0.0, 1.0
    p_lo, p_hi = (float(x) for x in np.percentile(v, [1.0, 99.5]))
    if p_hi <= p_lo + 1e-9:
        vmin, vmax = float(v.min()), float(v.max())
        if vmax > vmin + 1e-9:
            p_lo, p_hi = vmin, vmax
        else:
            out = np.zeros(vals.shape, dtype=np.uint8)
            out[valid] = 128 if vmax > 0.0 else 0
            return out, p_lo, p_hi
    scaled = np.zeros(vals.shape, dtype=np.float64)
    safe_mask = valid & np.isfinite(vals)
    scaled[safe_mask] = np.clip((vals[safe_mask] - p_lo) / (p_hi - p_lo), 0.0, 1.0)
    out = np.round(scaled * 255.0).astype(np.uint8)
    out[~safe_mask] = 0
    return out, p_lo, p_hi


def _normalize_ink_overlay(ink_vals: np.ndarray, valid: np.ndarray) -> np.ndarray:
    """Normalize valid ink predictions into ``[0, 1]`` float32 (invalid=0)."""
    norm = np.zeros(ink_vals.shape, dtype=np.float32)
    if not bool(valid.any()):
        return norm
    v = ink_vals[valid].astype(np.float64, copy=False)
    v = v[np.isfinite(v)]
    if v.size == 0:
        return norm
    vmin, vmax = float(v.min()), float(v.max())
    if vmax <= 1.0 + 1e-6 and vmin >= 0.0:
        norm[valid] = np.clip(ink_vals[valid], 0.0, 1.0)
    elif vmax <= 255.0 + 1e-6 and vmin >= 0.0:
        norm[valid] = np.clip(ink_vals[valid] / 255.0, 0.0, 1.0)
    else:
        p_hi = float(np.percentile(v, 99.5))
        scale = p_hi if p_hi > 1e-9 else (vmax if vmax > 1e-9 else 1.0)
        norm[valid] = np.clip(ink_vals[valid] / scale, 0.0, 1.0)
    norm[~np.isfinite(norm)] = 0.0
    norm[~valid] = 0.0
    return norm


def _parse_umbilicus_input(
    umbilicus_xyz: np.ndarray | Sequence[Sequence[float]] | str | Path,
) -> np.ndarray:
    """Load and z-sort an umbilicus polyline ``(K, 3)`` from an array or JSON file path."""
    if isinstance(umbilicus_xyz, (str, Path)):
        obj = json.loads(Path(umbilicus_xyz).read_text(encoding="utf-8"))
        if isinstance(obj, list):
            arr = np.asarray(obj, dtype=np.float64)
        elif isinstance(obj, dict):
            if "points" in obj:
                arr = np.asarray(obj["points"], dtype=np.float64)
            elif "umbilicus" in obj:
                arr = np.asarray(obj["umbilicus"], dtype=np.float64)
            elif "umbilicus_xyz" in obj:
                arr = np.asarray(obj["umbilicus_xyz"], dtype=np.float64)
            elif "centerline" in obj:
                arr = np.asarray(obj["centerline"], dtype=np.float64)
            else:
                raise ValueError(
                    f"Unsupported umbilicus JSON keys in {umbilicus_xyz}: {sorted(obj.keys())}"
                )
        else:
            raise ValueError(f"Unsupported umbilicus JSON payload in {umbilicus_xyz}")
    else:
        arr = np.asarray(umbilicus_xyz, dtype=np.float64)

    if arr.ndim == 1 and arr.shape == (3,):
        arr = arr[None, :]
    if arr.ndim != 2 or arr.shape[1] != 3 or arr.shape[0] < 1:
        raise ValueError(f"umbilicus_xyz must have shape (K, 3) with K >= 1, got {arr.shape}")
    if not np.isfinite(arr).all():
        raise ValueError("umbilicus_xyz contains non-finite coordinates")
    order = np.argsort(arr[:, 2], kind="stable")
    return arr[order]


def _is_int_not_bool(val: Any) -> bool:
    return isinstance(val, int) and not isinstance(val, bool)


def _extract_turn_and_tool(
    surf_dir: Path,
    meta: dict[str, Any],
    tool: str,
) -> tuple[int | None, str]:
    """Parse integer turn index and detected tool name from a `.tifxyz` folder and metadata."""
    name = surf_dir.name
    meta_name = str(meta.get("name", ""))
    meta_uuid = str(meta.get("uuid", ""))
    fol = meta.get("foliation") if isinstance(meta.get("foliation"), dict) else {}

    def _from_regex(text: str, pattern: str) -> int | None:
        m = re.match(pattern, text)
        return int(m.group(1)) if m else None

    if tool == "scrollfoliate":
        if _is_int_not_bool(meta.get("turn")):
            return int(meta["turn"]), "scrollfoliate"
        if _is_int_not_bool(fol.get("turn")):
            return int(fol["turn"]), "scrollfoliate"
        if _is_int_not_bool(meta.get("winding_index")):
            return int(meta["winding_index"]), "scrollfoliate"
        t = _from_regex(name, r"^w(\d+)(?:_\d+)?$")
        if t is None:
            m = re.search(r"(?:^|[_-])w(\d+)(?:$|[_-])", meta_name)
            t = int(m.group(1)) if m else None
        return t, "scrollfoliate"

    if tool == "spirafolia":
        if _is_int_not_bool(fol.get("turn")):
            return int(fol["turn"]), "spirafolia"
        if _is_int_not_bool(meta.get("turn")):
            return int(meta["turn"]), "spirafolia"
        t = _from_regex(name, r"^w(\d+)(?:_\d+)?$")
        if t is None:
            t = _from_regex(meta_uuid, r"^w(\d+)(?:_\d+)?$")
        return t, "spirafolia"

    if tool == "sheetwalk":
        if _is_int_not_bool(meta.get("turn")):
            return int(meta["turn"]), "sheetwalk"
        if _is_int_not_bool(meta.get("winding_index")):
            return int(meta["winding_index"]), "sheetwalk"
        t = _from_regex(name, r"^w(\d+)$")
        if t is None:
            m = re.search(r"(?:^|[_-])w(\d+)(?:$|[_-])", meta_name)
            t = int(m.group(1)) if m else None
        return t, "sheetwalk"

    if tool == "turncount":
        for key in ("turn", "turn_index", "winding_index", "winding"):
            if _is_int_not_bool(meta.get(key)):
                return int(meta[key]), "turncount"
        if _is_int_not_bool(fol.get("turn")):
            return int(fol["turn"]), "turncount"
        t = _from_regex(name, r"^(?:turn[_-]?|t|w)?(\d+)(?:_\d+)?$")
        return t, "turncount"

    # tool == "auto"
    if _is_int_not_bool(meta.get("turn")):
        det = "scrollfoliate" if "scrollfoliate" in str(meta.get("method", "")).lower() else "scrollfoliate"
        return int(meta["turn"]), det
    if _is_int_not_bool(fol.get("turn")):
        det = "spirafolia" if re.match(r"^w\d+_\d+$", name) else "scrollfoliate"
        return int(fol["turn"]), det
    if _is_int_not_bool(meta.get("turn_index")):
        return int(meta["turn_index"]), "turncount"
    if _is_int_not_bool(meta.get("winding_index")):
        return int(meta["winding_index"]), "scrollfoliate"
    if _is_int_not_bool(meta.get("winding")):
        return int(meta["winding"]), "turncount"

    m_sf = re.match(r"^w(\d+)_\d+$", name)
    if m_sf:
        return int(m_sf.group(1)), "spirafolia"
    m_sw = re.match(r"^w(\d+)$", name)
    if m_sw:
        return int(m_sw.group(1)), "sheetwalk"
    m_tc = re.match(r"^(?:turn[_-]?|t)(\d+)(?:_\d+)?$", name)
    if m_tc:
        return int(m_tc.group(1)), "turncount"
    m_num = re.match(r"^(\d+)$", name)
    if m_num:
        return int(m_num.group(1)), "turncount"
    m_mn = re.search(r"(?:^|[_-])w(\d+)(?:$|[_-])", meta_name)
    if m_mn:
        return int(m_mn.group(1)), "sheetwalk"
    return None, "unknown"


def _load_certificate_100(
    surf_dir: Path,
    valid: np.ndarray,
) -> tuple[np.ndarray, bool]:
    """Load optional ``certificate.tif`` normalized to ``float32`` in ``[0, 100]``.

    Returns ``(cert_100, defaulted_flag)``. When ``certificate.tif`` is absent,
    returns ``100.0`` on valid vertices (``0.0`` elsewhere) with ``defaulted_flag=True``.
    Handles:
      - ScrollFoliate ``v6.0/v6.1`` float ``[0, 1]`` (scaled ``* 100``).
      - ScrollFoliate ``v6.2`` float ``[0, 100]``.
      - ``sheetwalk`` ``uint8`` ``0..100`` with ``255`` nodata sentinel (mapped to ``0.0``).
      - General ``uint8`` ``0..255`` (when values in ``101..254`` exist) and ``uint16``.
    """
    cert_path = surf_dir / "certificate.tif"
    if not cert_path.is_file():
        return np.where(valid, 100.0, 0.0).astype(np.float32), True

    raw = tifffile.imread(cert_path)
    if raw.shape != valid.shape:
        raise ValueError(
            f"certificate.tif shape {raw.shape} != surface shape {valid.shape} in {surf_dir}"
        )

    if np.issubdtype(raw.dtype, np.integer):
        if raw.dtype == np.uint8:
            has_mid_high = bool(np.any((raw > 100) & (raw < 255)))
            if has_mid_high:
                cert = raw.astype(np.float32) * (100.0 / 255.0)
            else:
                cert = np.where(raw == 255, 0.0, np.minimum(raw, 100)).astype(np.float32)
        else:
            raw_max = int(raw.max()) if raw.size else 0
            if raw_max <= 100:
                cert = np.clip(raw, 0, 100).astype(np.float32)
            else:
                cert = raw.astype(np.float32) * (100.0 / 65535.0)
    else:
        cert = np.nan_to_num(raw.astype(np.float32, copy=True), nan=0.0, posinf=0.0, neginf=0.0)
        if bool(valid.any()):
            vmax = float(cert[valid].max())
            if 0.0 < vmax <= 1.0 + 1e-6:
                cert *= 100.0
        cert = np.clip(cert, 0.0, 100.0)

    cert[~valid] = 0.0
    return cert.astype(np.float32, copy=False), False


def _load_confidence_01(surf_dir: Path, valid: np.ndarray) -> np.ndarray:
    """Load optional ``confidence.tif`` normalized to ``float32`` in ``[0, 1]``."""
    conf_path = surf_dir / "confidence.tif"
    if not conf_path.is_file():
        return np.where(valid, 1.0, 0.0).astype(np.float32)
    raw = tifffile.imread(conf_path)
    if raw.shape != valid.shape:
        return np.where(valid, 1.0, 0.0).astype(np.float32)
    if np.issubdtype(raw.dtype, np.integer):
        if raw.dtype == np.uint8:
            conf = np.where(raw == 255, 0.0, raw.astype(np.float32) / 100.0)
            if bool(np.any((raw > 100) & (raw < 255))):
                conf = raw.astype(np.float32) / 255.0
        else:
            vmax = float(raw.max()) if raw.size else 1.0
            conf = raw.astype(np.float32) / max(vmax, 1.0)
    else:
        conf = np.nan_to_num(raw.astype(np.float32, copy=True), nan=0.0, posinf=0.0, neginf=0.0)
        if bool(valid.any()) and float(conf[valid].max()) > 1.0 + 1e-6:
            conf /= 100.0
    conf = np.clip(conf, 0.0, 1.0)
    conf[~valid] = 0.0
    return conf.astype(np.float32, copy=False)


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def render_tifxyz_ct_strip(
    tifxyz_dir: str | Path,
    ct_source: Any,
    *,
    level: int = 0,
    scale_factor: float = 1.0,
    slab_offsets_vox: Sequence[float] = (0.0,),
    ink_source: Any | None = None,
    scroll: str | None = None,
    volume_id: str | None = None,
    max_workers: int = 8,
    out_png: str | Path | None = None,
) -> dict[str, Any]:
    """Render a crisp CT (or non-eligible ink-overlay) strip from a ``.tifxyz`` surface.

    Parameters
    ----------
    tifxyz_dir
        Path to a `.tifxyz` surface directory (``x.tif``, ``y.tif``, ``z.tif``, optional
        ``mask.tif`` and ``meta.json``).
    ct_source
        Dense 3D numpy array ``(Z, Y, X)`` OR an ``S3ZarrClient``-compatible object exposing
        ``level_info(level)`` and ``read_crop(slices, level=..., max_workers=...)``.
    level
        Pyramid level for ``S3ZarrClient`` sources (level-0 surface coordinates are scaled
        by ``level_info(level).shape / level_info(0).shape``). Dense arrays are indexed directly.
    scale_factor
        Output sampling density in pixels per level-0 voxel (default ``1.0`` => ~1 vox/px).
    slab_offsets_vox
        Normal-direction offsets in level-0 voxels for slab-MIP sampling (default ``(0.0,)``).
    ink_source
        Optional 3D ink prediction volume (dense 3D array or ``S3ZarrClient``).
        **Fail-closed compliance gate:** raises ``PermissionError`` whenever ``scroll`` is
        ``None``, blank, or matches any eligible Grand Prize scroll via ``is_eligible_scroll``.
    scroll
        Scroll identifier (required and must be non-eligible whenever ``ink_source`` is given).
    volume_id
        Optional scan volume ID forwarded to ``assert_crop_allowed`` and metadata.
    max_workers
        Concurrency limit for ``S3ZarrClient.read_crop``.
    out_png
        Optional output PNG path. Parent directories are created automatically.
    """
    has_ink = ink_source is not None
    # HARD FAIL-CLOSED COMPLIANCE GATE BEFORE ANY SURFACE/VOLUME I/O!
    if has_ink:
        compliance_audit = _enforce_ink_compliance_gate(scroll, volume_id)
    else:
        elig = bool(scroll is not None and isinstance(scroll, str) and scroll.strip() and _is_scroll_eligible_strict(scroll))
        compliance_audit = {
            "allowed": True,
            "eligible_scroll": elig,
            "scroll": scroll,
            "volume": str(volume_id) if volume_id is not None else None,
            "purpose": "ct_strip_geometry_only",
            "ink_overlay": False,
        }

    eff_level = int(level)
    if eff_level < 0:
        raise ValueError(f"level must be >= 0, got {level}")
    eff_scale = float(scale_factor)
    if not (math.isfinite(eff_scale) and eff_scale > 0.0):
        raise ValueError(f"scale_factor must be positive finite, got {scale_factor}")

    offsets = tuple(float(o) for o in slab_offsets_vox)
    if not offsets or not all(math.isfinite(o) for o in offsets):
        raise ValueError(f"slab_offsets_vox must be non-empty finite numbers, got {slab_offsets_vox!r}")

    mesh = load_external_tifxyz(tifxyz_dir)
    valid_src = _strict_valid_mask(mesh)
    pts_src = np.stack([mesh.x, mesh.y, mesh.z], axis=-1).astype(np.float64)
    h, w = mesh.shape

    # Second compliance gate pass: invoke assert_crop_allowed with actual Z bounds before reading voxels.
    if has_ink:
        if bool(valid_src.any()):
            z_pad = int(math.ceil(max(abs(o) for o in offsets))) + 1
            z_vals = pts_src[valid_src, 2]
            z0 = max(0, int(math.floor(float(z_vals.min()))) - z_pad)
            z1 = max(z0 + 1, int(math.ceil(float(z_vals.max()))) + z_pad + 1)
            compliance_audit = _enforce_ink_compliance_gate(scroll, volume_id, z0=z0, z1=z1)

    step_u, step_v = _measure_step_uv(pts_src, valid_src, mesh.meta)
    out_h = 1 if h <= 1 else max(2, int(round(float(h - 1) * step_v * eff_scale)) + 1)
    out_w = 1 if w <= 1 else max(2, int(round(float(w - 1) * step_u * eff_scale)) + 1)

    pts_up, valid_up = _bilinear_upsample_masked_xyz(pts_src, valid_src, out_h, out_w)
    need_normals = any(o != 0.0 for o in offsets)
    normals_up = _compute_masked_unit_normals(pts_up, valid_up) if need_normals else None

    if _is_zarr_source(ct_source):
        ct_strip, valid_out = _sample_zarr_slab_mip(
            ct_source,
            pts_up,
            normals_up,
            valid_up,
            offsets,
            level=eff_level,
            max_workers=max_workers,
        )
    else:
        ct_arr = np.asarray(ct_source)
        ct_strip, valid_out = _sample_dense_slab_mip(
            ct_arr,
            pts_up,
            normals_up,
            valid_up,
            offsets,
        )

    gray_u8, p_lo, p_hi = _auto_contrast_u8(ct_strip, valid_out)

    ink_strip: np.ndarray | None = None
    if has_ink:
        if _is_zarr_source(ink_source):
            ink_raw, ink_ok = _sample_zarr_slab_mip(
                ink_source,
                pts_up,
                normals_up,
                valid_out,
                offsets,
                level=eff_level,
                max_workers=max_workers,
            )
        else:
            ink_arr = np.asarray(ink_source)
            ink_raw, ink_ok = _sample_dense_slab_mip(
                ink_arr,
                pts_up,
                normals_up,
                valid_out,
                offsets,
            )
        ink_strip = np.where(ink_ok & valid_out, ink_raw, np.nan).astype(np.float32)
        ink_norm = _normalize_ink_overlay(ink_strip, ink_ok & valid_out)
        g_f = gray_u8.astype(np.float32) / 255.0
        alpha = 0.65 * ink_norm
        rgb = np.stack(
            [
                (1.0 - alpha) * g_f + alpha * 1.0,
                (1.0 - alpha) * g_f + alpha * 0.18,
                (1.0 - alpha) * g_f + alpha * 0.08,
            ],
            axis=-1,
        )
        img_u8 = np.round(np.clip(rgb, 0.0, 1.0) * 255.0).astype(np.uint8)
        img_u8[~valid_out] = 0
        img_mode = "RGB"
    else:
        img_u8 = gray_u8
        img_mode = "L"

    out_png_str: str | None = None
    if out_png is not None:
        out_p = Path(out_png)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(img_u8, mode=img_mode).save(out_p)
        out_png_str = str(out_p)

    return {
        "tifxyz_dir": str(tifxyz_dir),
        "out_png": out_png_str,
        "source_shape_hw": [int(h), int(w)],
        "output_shape_hw": [int(out_h), int(out_w)],
        "level": int(eff_level),
        "scale_factor": float(eff_scale),
        "slab_offsets_vox": [float(o) for o in offsets],
        "valid_pixels": int(valid_out.sum()),
        "total_pixels": int(valid_out.size),
        "valid_fraction": float(valid_out.mean()) if valid_out.size else 0.0,
        "contrast_p1": float(p_lo),
        "contrast_p995": float(p_hi),
        "mode": img_mode,
        "ink_overlay": bool(has_ink),
        "scroll": scroll,
        "volume_id": volume_id,
        "compliance_audit": compliance_audit,
        "image": img_u8,
        "ct_strip": ct_strip,
        "valid_mask": valid_out,
        "ink_strip": ink_strip,
    }


def export_pcl_from_windings_dir(
    windings_dir: str | Path,
    umbilicus_xyz: np.ndarray | Sequence[Sequence[float]] | str | Path,
    sense: int,
    out_path: str | Path,
    *,
    tool: str = "auto",
    min_cert: float = 85.0,
    z_step: int = 64,
    n_rays: int = 32,
    merge_tol_vox: float = 3.5,
    max_step_dist_vox: float | None = 44.0,
) -> dict[str, Any]:
    """Export ScrollPrize ``relative_windings.json`` from any numbered ``.tifxyz`` directory.

    Supports ScrollFoliate (``meta["turn"]`` / ``meta["foliation"]["turn"]``),
    SpiraFolia (``wNNN_k`` / ``foliation.turn``), sheetwalk (``wNNN``), and turncount
    directories. Reads ``certificate.tif`` when present and defaults to ``100.0`` ONLY
    when absent (explicitly surfaced via ``certificate_default_used`` and
    ``cert_defaulted_windings`` in the returned summary dict).
    """
    eff_tool = str(tool).strip().lower()
    if eff_tool not in _VALID_TOOLS:
        raise ValueError(f"Unsupported tool={tool!r}; expected one of {sorted(_VALID_TOOLS)}")

    w_root = Path(windings_dir)
    if not w_root.is_dir():
        raise FileNotFoundError(f"Windings directory not found: {w_root}")

    umb_arr = _parse_umbilicus_input(umbilicus_xyz)

    def _is_tifxyz_dir(p: Path) -> bool:
        return (
            p.is_dir()
            and (p / "x.tif").is_file()
            and (p / "y.tif").is_file()
            and (p / "z.tif").is_file()
        )

    candidates = sorted([p for p in w_root.iterdir() if _is_tifxyz_dir(p)])
    if not candidates:
        for sub_name in ("windings", "surfaces"):
            sub = w_root / sub_name
            if sub.is_dir():
                sub_cands = sorted([p for p in sub.iterdir() if _is_tifxyz_dir(p)])
                if sub_cands:
                    candidates = sub_cands
                    break

    windings: list[WindingSurface] = []
    skipped_dirs: list[str] = []
    cert_from_file_count = 0
    cert_defaulted_windings: list[str] = []
    detected_tools: dict[str, int] = {}

    for surf_dir in candidates:
        mesh = load_external_tifxyz(surf_dir)
        turn_idx, det_tool = _extract_turn_and_tool(surf_dir, mesh.meta, eff_tool)
        if turn_idx is None:
            skipped_dirs.append(surf_dir.name)
            continue

        valid = _strict_valid_mask(mesh)
        if int(valid.sum()) == 0:
            skipped_dirs.append(surf_dir.name)
            continue

        pts = np.stack([mesh.x, mesh.y, mesh.z], axis=-1).astype(np.float64)
        step_u, step_v = _measure_step_uv(pts, valid, mesh.meta)
        normals = _compute_masked_unit_normals(pts, valid)
        cert_100, defaulted = _load_certificate_100(surf_dir, valid)
        if defaulted:
            cert_defaulted_windings.append(surf_dir.name)
        else:
            cert_from_file_count += 1
        conf_01 = _load_confidence_01(surf_dir, valid)

        vox_um = float(mesh.meta.get("voxel_um", 9.362))
        if not (math.isfinite(vox_um) and vox_um > 0.0):
            vox_um = 9.362
        area_cm2 = float(mesh.meta.get("area_cm2", 0.0))
        if not math.isfinite(area_cm2):
            area_cm2 = 0.0

        windings.append(
            WindingSurface(
                winding_index=int(turn_idx),
                name=surf_dir.name,
                mesh_uuid=str(mesh.meta.get("uuid", surf_dir.name)),
                points_xyz=pts,
                valid=valid,
                normals=normals,
                confidence=conf_01,
                certificate=cert_100,
                step_u_vox=step_u,
                step_v_vox=step_v,
                voxel_um=vox_um,
                area_cm2=area_cm2,
                diagnostics={
                    "source_dir": str(surf_dir),
                    "tool_detected": det_tool,
                    "certificate_defaulted": bool(defaulted),
                },
            )
        )
        detected_tools[det_tool] = detected_tools.get(det_tool, 0) + 1

    if not windings:
        raise ValueError(
            f"No numbered .tifxyz winding directories found in {w_root} (tool={eff_tool!r}, "
            f"skipped={skipped_dirs})."
        )

    windings.sort(key=lambda ws: (ws.winding_index, ws.name))
    info = export_spiral_fit_constraints(
        windings,
        umb_arr,
        sense=int(sense),
        out_path=out_path,
        min_cert=float(min_cert),
        z_step=int(z_step),
        n_rays=int(n_rays),
        merge_tol_vox=float(merge_tol_vox),
        max_step_dist_vox=max_step_dist_vox,
    )

    tool_detected = (
        max(detected_tools.items(), key=lambda kv: kv[1])[0]
        if detected_tools
        else "unknown"
    )
    return {
        **info,
        "windings_dir": str(w_root),
        "tool_requested": eff_tool,
        "tool_detected": tool_detected,
        "n_windings_loaded": len(windings),
        "skipped_dirs": skipped_dirs,
        "cert_from_file_count": int(cert_from_file_count),
        "cert_defaulted_count": len(cert_defaulted_windings),
        "cert_defaulted_windings": cert_defaulted_windings,
        "certificate_default_used": len(cert_defaulted_windings) > 0,
        "certificate_default_value": 100.0,
    }


__all__ = [
    "render_tifxyz_ct_strip",
    "export_pcl_from_windings_dir",
]
