"""Drop-in ``lasagna-offset-ct-snap`` contract adapter & Gap-Vote Winding Safety Gate.

Provides full on-disk and Python API compatibility with ScrollPrize/villa's
``lasagna/snap_offset_surface.py`` (v0.2.0rc7 contract):
- Input validation and ``base_shape_zyx`` volume-shape mismatch rejection (exit code 3).
- Remote CT locator redaction (scheme + host + ``/[private-locator]``, never echoing
  userinfo, path, query, fragment, or remote error bodies).
- **Gap-Vote Winding Safety Gate**: evaluates forward normal motion and 1-air-gap ray
  consensus on the *raw* snapped fit (BEFORE ``snap_offset_surface_guided``'s lower
  barrier can push an inverted or 0-gap stays-on-start fit onto the next sheet), cleanly
  refusing inverted-sign, 0-gap, 2+-gap, near-tie, and undecided fits with exit code 2.
- Full compatibility verification against villa's ``ct_material_guard.secure_material``
  and ``mesh_integrity.guard_export_geometry`` (when locally present in
  ``.vesuvius-cache/villa/lasagna`` or importable on ``sys.path``).
- ``snap_state.tif`` uint8 extra channel declared in ``meta.json["extra_channels"]``,
  full ``snap_report.json`` (including ``ct_identity`` SHA-256, ``delivery_basis``,
  ``winding_verified: false``, ``refusal_reason``, ``evidence``, ``mesh_integrity``,
  ``sde_p95``, ``long_edges``, ``min_separation_um``), and ``artifact_array_sha256``.
- Atomic sibling-temp-dir staging with ``fcntl.flock`` lock, fsync, TIFF readback
  verification, ``meta.json`` published last, and atomic no-replace rename
  (``renamex_np(RENAME_EXCL)`` on macOS / ``renameat2(RENAME_NOREPLACE)`` on Linux).
  Existing destinations are never overwritten.

Exit codes (matching ``villa/lasagna/snap_offset_surface.py``):
- 0: accepted (local gap-vote safety gate & final mesh/material checks passed; winding unverified).
- 2: refused (complete empty tifxyz & diagnostic ``snap_report.json`` written; nothing delivered).
- 3: invalid input, ``base_shape_zyx`` mismatch, inaccessible CT, or destination exists.
- 4: non-strict fallback delivery (only when ``strict_gate=False``); inspect before use.
"""

from __future__ import annotations

import ctypes
import errno
import fcntl
import hashlib
import json
import math
import os
import signal
import sys
import tempfile
import threading
import time
import uuid
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Sequence
from urllib.parse import urlsplit

import numpy as np
import tifffile
from scipy import ndimage
from scipy.signal import find_peaks
from scipy.spatial import cKDTree

_TRACK_ROOT = Path(__file__).resolve().parents[1]
_DEFAULT_VILLA_LASAGNA = _TRACK_ROOT.parents[2] / ".vesuvius-cache" / "villa" / "lasagna"

from ._standalone_io import TifxyzMesh, compute_isometric_metrics  # noqa: E402

from .config import SnapConfig
from .normal_field import compute_smooth_normals, densify_grid, estimate_grid_step
from .solver import snap_offset_surface_guided, snap_surface

EXIT_ACCEPTED = 0
EXIT_REFUSED = 2
EXIT_INPUT_ERROR = 3
EXIT_FALLBACK = 4

VILLA_COMPAT_VERSION = "0.2.0rc7"
RECTO_SNAP_VERSION = "6.0.0"
MIN_EDGE_VOX = 1e-6


class VillaCompatError(ValueError):
    """Input, volume-mismatch, or atomic-publication error carrying a villa exit code."""

    def __init__(self, message: str, *, exit_code: int = EXIT_INPUT_ERROR) -> None:
        super().__init__(message)
        self.exit_code = int(exit_code)


def safe_ct_location(location: str) -> str:
    """Redact remote CT locators identically to ``villa/lasagna/snap_offset_surface.py``."""
    try:
        raw = str(location)
        u = urlsplit(raw)
        if u.scheme.lower() in ("http", "https", "s3") or "://" in raw:
            host = u.hostname or "remote"
            scheme = u.scheme.lower() if u.scheme else "remote"
            return f"{scheme}://{host}/[private-locator]"
    except ValueError:
        return "remote CT [private-locator]"
    return str(location)


def _json_sanitize(obj: Any) -> Any:
    """Recursively convert non-finite floats to ``None`` and NumPy scalars to Python types."""
    if isinstance(obj, dict):
        return {str(k): _json_sanitize(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_json_sanitize(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return _json_sanitize(obj.tolist())
    if isinstance(obj, (np.bool_, bool)):
        return bool(obj)
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, (np.floating, float)):
        val = float(obj)
        return val if math.isfinite(val) else None
    if isinstance(obj, Path):
        return str(obj)
    return obj


def _try_import_villa_guards(villa_lasagna_dir: Path | None = None) -> tuple[Any, Any] | tuple[None, None]:
    """Load ``ct_material_guard`` and ``mesh_integrity`` from local villa checkout if available."""
    cand = Path(villa_lasagna_dir) if villa_lasagna_dir is not None else _DEFAULT_VILLA_LASAGNA
    if cand.is_dir() and str(cand) not in sys.path:
        sys.path.insert(0, str(cand))
    try:
        import ct_material_guard  # type: ignore[import-not-found]
        import mesh_integrity  # type: ignore[import-not-found]
        return ct_material_guard, mesh_integrity
    except ImportError:
        return None, None


def _validate_base_shapes(
    ct_shape_zyx: Sequence[int],
    expect_shapes: Sequence[tuple[str, Sequence[int]]],
) -> list[str]:
    """Reject ``base_shape_zyx`` mismatches with exit code 3 (never snap across volumes)."""
    ct_sh = [int(v) for v in ct_shape_zyx]
    if len(ct_sh) != 3 or any(v <= 0 for v in ct_sh):
        raise VillaCompatError("CT array must have three positive dimensions (z, y, x)", exit_code=EXIT_INPUT_ERROR)
    checked: list[str] = []
    for name, want in expect_shapes:
        if not isinstance(want, (list, tuple, np.ndarray)) or len(want) != 3:
            raise VillaCompatError(
                f"{name} base_shape_zyx must be 3 integers (z, y, x), got {want!r}",
                exit_code=EXIT_INPUT_ERROR,
            )
        want_sh = [int(v) for v in want]
        if want_sh != ct_sh:
            raise VillaCompatError(
                f"{name} base_shape_zyx {want_sh} differs from CT shape {ct_sh}: not the same volume",
                exit_code=EXIT_INPUT_ERROR,
            )
        checked.append(name)
    return checked


def _validate_inputs(
    start_xyz: np.ndarray,
    fit_xyz: np.ndarray,
    vol_zyx: np.ndarray,
    origin_xyz: np.ndarray,
    offset_sign: float,
    roi_bounds_xyz: np.ndarray | None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray | None]:
    """Match ``villa/lasagna/offset_ct_snap._check_inputs`` (exit code 3 on violations)."""
    s_arr = np.asarray(start_xyz)
    f_arr = np.asarray(fit_xyz)
    for name, g in (("start", s_arr), ("fit", f_arr)):
        if g.ndim != 3 or g.shape[-1] != 3:
            raise VillaCompatError(f"{name} grid must have shape (h, w, 3), got {g.shape}", exit_code=EXIT_INPUT_ERROR)
        if g.shape[0] < 2 or g.shape[1] < 2:
            raise VillaCompatError(
                f"{name} grid must be at least 2 x 2 vertices, got {g.shape[:2]}",
                exit_code=EXIT_INPUT_ERROR,
            )
        if not np.isfinite(g).all():
            raise VillaCompatError(f"{name} grid has non-finite coordinates", exit_code=EXIT_INPUT_ERROR)
        if (g <= 0).all(axis=-1).any():
            raise VillaCompatError(
                f"{name} grid has absent vertices (the (-1, -1, -1) sentinel); pass a complete dense window",
                exit_code=EXIT_INPUT_ERROR,
            )
    if s_arr.shape != f_arr.shape:
        raise VillaCompatError(
            f"start and fit grids must have the same shape, got {s_arr.shape} and {f_arr.shape}",
            exit_code=EXIT_INPUT_ERROR,
        )
    for name, g in (("start", s_arr), ("fit", f_arr)):
        g64 = g.astype(np.float64)
        min_edge = min(
            float(np.linalg.norm(np.diff(g64, axis=0), axis=-1).min()),
            float(np.linalg.norm(np.diff(g64, axis=1), axis=-1).min()),
        )
        if min_edge < MIN_EDGE_VOX:
            raise VillaCompatError(
                f"{name} grid has coincident neighbouring vertices (edge < {MIN_EDGE_VOX} voxel)",
                exit_code=EXIT_INPUT_ERROR,
            )
        cells = np.linalg.norm(np.cross(g64[1:, :-1] - g64[:-1, :-1], g64[:-1, 1:] - g64[:-1, :-1]), axis=-1)
        if float(cells.max()) < MIN_EDGE_VOX**2:
            raise VillaCompatError(
                f"{name} grid is degenerate: all vertices lie on a line",
                exit_code=EXIT_INPUT_ERROR,
            )

    vol = np.asarray(vol_zyx)
    if vol.ndim != 3:
        raise VillaCompatError(f"CT crop must be 3D (z, y, x), got {vol.ndim}D", exit_code=EXIT_INPUT_ERROR)
    if vol.dtype != np.uint8:
        raise VillaCompatError(f"CT crop must be uint8, got {vol.dtype}", exit_code=EXIT_INPUT_ERROR)
    if vol.size == 0 or min(vol.shape) < 2:
        raise VillaCompatError(f"CT crop is empty or flat, shape {vol.shape}", exit_code=EXIT_INPUT_ERROR)
    strides = tuple(slice(None, None, max(1, size // 32)) for size in vol.shape)
    witness = vol[strides]
    if witness.min() == witness.max() and vol.min() == vol.max():
        raise VillaCompatError(
            f"CT crop has a single grey level ({int(vol.flat[0])}): no CT contrast to identify a ridge",
            exit_code=EXIT_INPUT_ERROR,
        )

    org = np.asarray(origin_xyz, dtype=np.float64)
    if org.shape != (3,) or not np.isfinite(org).all():
        raise VillaCompatError("origin_xyz must be 3 finite numbers (x, y, z)", exit_code=EXIT_INPUT_ERROR)
    if offset_sign not in (1, -1, 1.0, -1.0):
        raise VillaCompatError("offset_sign must be +1 or -1", exit_code=EXIT_INPUT_ERROR)

    roi_arr: np.ndarray | None = None
    if roi_bounds_xyz is not None:
        roi_arr = np.asarray(roi_bounds_xyz, dtype=np.float64).reshape(2, 3)
        if not np.isfinite(roi_arr).all() or not (roi_arr[1] > roi_arr[0]).all():
            raise VillaCompatError(
                "roi_bounds_xyz must be finite increasing [[x0, y0, z0], [x1, y1, z1]]",
                exit_code=EXIT_INPUT_ERROR,
            )
        pts = np.concatenate([s_arr.reshape(-1, 3), f_arr.reshape(-1, 3)], axis=0)
        if (pts.max(axis=0) < roi_arr[0]).any() or (pts.min(axis=0) > roi_arr[1]).any():
            raise VillaCompatError("roi_bounds_xyz does not touch the surfaces", exit_code=EXIT_INPUT_ERROR)

    return s_arr.astype(np.float64), f_arr.astype(np.float64), np.ascontiguousarray(vol), org, roi_arr


def _output_scale(fit_meta: dict[str, Any] | None, subdivision: int, grid_step_out: float) -> list[float]:
    if not fit_meta or "scale" not in fit_meta:
        step = max(float(grid_step_out), 1e-6)
        return [1.0 / step, 1.0 / step]
    scale = fit_meta["scale"]
    if (
        not isinstance(scale, (list, tuple))
        or len(scale) != 2
        or not all(isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v) and v > 0 for v in scale)
    ):
        raise VillaCompatError("--fit meta.json scale must be two finite positive numbers", exit_code=EXIT_INPUT_ERROR)
    return [float(v) * int(subdivision) for v in scale]


def _tangent_frame(u0: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    u_mean = u0.mean(axis=0)
    u_mean = u_mean / (np.linalg.norm(u_mean) + 1e-12)
    ref = np.array([1.0, 0.0, 0.0]) if abs(u_mean[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
    t1 = np.cross(u_mean, ref)
    t1 /= np.linalg.norm(t1) + 1e-12
    return t1, np.cross(u_mean, t1)


def _project_on_rays(
    q0: np.ndarray,
    u0: np.ndarray,
    mask0: np.ndarray,
    q1: np.ndarray,
    mask1: np.ndarray,
    r_max: float,
) -> tuple[np.ndarray, np.ndarray]:
    h, w = mask0.shape
    h_map = np.full((h, w), np.nan, dtype=np.float32)
    q1_proj = np.zeros_like(q0, dtype=np.float32)
    if not mask0.any() or not mask1.any():
        return h_map, q1_proj
    pts0, u_v, pts1 = q0[mask0], u0[mask0], q1[mask1]
    t1, t2 = _tangent_frame(u_v)
    c0 = np.c_[pts0 @ t1, pts0 @ t2]
    c1 = np.c_[pts1 @ t1, pts1 @ t2]
    k_nn = min(8, len(pts1))
    dists, nn = cKDTree(c1).query(c0, k=k_nn, distance_upper_bound=r_max)
    if dists.ndim == 1:
        dists, nn = dists[:, None], nn[:, None]
    diff = pts1[np.minimum(nn, len(pts1) - 1)] - pts0[:, None, :]
    hh = (diff @ u_v[..., None])[..., 0]
    perp = np.linalg.norm(diff - hh[..., None] * u_v[:, None, :], axis=-1)
    keep = (dists < r_max) & (perp <= r_max)
    wt = np.where(keep, 1.0 / (perp + 1.0) ** 2, 0.0)
    den = wt.sum(axis=1)
    rows = den > 0.0
    wt[rows] /= den[rows, None]
    height = (wt * hh).sum(axis=1)
    ii, jj = np.nonzero(mask0)
    h_map[ii[rows], jj[rows]] = height[rows]
    q1_proj[ii[rows], jj[rows]] = pts0[rows] + height[rows, None] * u_v[rows]
    return h_map, q1_proj


def _count_air_runs(
    a_pts: np.ndarray,
    b_pts: np.ndarray,
    vol_zyx: np.ndarray,
    origin_xyz: np.ndarray,
    thr: float,
    *,
    air_min_run_vox: int,
    end_margin_vox: int = 2,
    segment_step_vox: float = 1.0,
) -> np.ndarray:
    """Count dark air gaps of length >= ``air_min_run_vox`` along each segment A[k] -> B[k]."""
    if len(a_pts) == 0:
        return np.zeros(0, dtype=np.int64)
    lengths = np.linalg.norm(b_pts - a_pts, axis=1)
    m_pts = np.maximum(2, np.ceil(lengths / segment_step_vox).astype(np.int64) + 1)
    offsets = np.r_[0, np.cumsum(m_pts)]
    idx = np.arange(int(offsets[-1]))
    seg_id = np.repeat(np.arange(len(a_pts)), m_pts)
    local_i = idx - offsets[seg_id]
    s = (local_i / np.maximum(1, m_pts[seg_id] - 1))[:, None]
    pts = a_pts[seg_id] + s * (b_pts[seg_id] - a_pts[seg_id]) - origin_xyz
    air_all = ndimage.map_coordinates(
        vol_zyx, [pts[:, 2], pts[:, 1], pts[:, 0]], order=1, mode="nearest", prefilter=False
    ) <= thr
    if end_margin_vox > 0:
        air_all &= (local_i >= end_margin_vox) & (local_i < m_pts[seg_id] - end_margin_vox)
    prev_air = np.r_[False, air_all[:-1]]
    next_air = np.r_[air_all[1:], False]
    first = np.flatnonzero(air_all & (~prev_air | (local_i == 0)))
    last = np.flatnonzero(air_all & (~next_air | (local_i + 1 == m_pts[seg_id])))
    owners = seg_id[first]
    step_scale = lengths / np.maximum(1, m_pts - 1)
    long_enough = (last - first + 1) * step_scale[owners] >= air_min_run_vox
    return np.bincount(owners[long_enough], minlength=len(a_pts))


def _first_sheet_distance_map(
    q0_pts: np.ndarray,
    u0_pts: np.ndarray,
    vol_zyx: np.ndarray,
    origin_xyz: np.ndarray,
    thr: float,
    *,
    march_max_vox: float,
    air_min_run_vox: int,
    start_margin_vox: int = 2,
    ridge_window_vox: int = 12,
    ridge_prominence: float = 4.0,
) -> np.ndarray:
    """Estimate first-sheet arrival distance after the first resolved air gap along each ray."""
    n = len(q0_pts)
    out = np.full(n, np.nan, dtype=np.float32)
    if n == 0:
        return out
    s = np.arange(0.0, int(round(march_max_vox)) + 1.0, 1.0, dtype=np.float32)
    lim = np.array(vol_zyx.shape[::-1], dtype=np.float64) - 2.0
    batch = 1024
    index = np.arange(len(s))
    for st in range(0, n, batch):
        en = min(st + batch, n)
        pts = q0_pts[st:en, None, :] + s[None, :, None] * u0_pts[st:en, None, :] - origin_xyz
        ok = ((pts >= 1.0) & (pts < lim)).all(axis=-1)
        stop = np.where(ok.all(axis=1), len(s), ok.argmin(axis=1))
        rows = np.flatnonzero(stop >= max(10, air_min_run_vox + 4))
        if rows.size == 0:
            continue
        pos = pts[rows]
        vals = ndimage.map_coordinates(
            vol_zyx, [pos[..., 2], pos[..., 1], pos[..., 0]], order=1, mode="nearest", prefilter=False
        ).astype(np.float32)
        vals = ndimage.gaussian_filter1d(vals, 1.0, axis=1)
        air = (vals <= thr) & (index < stop[rows, None])
        air[:, :start_margin_vox] = False
        tr = np.diff(air.astype(np.int8), axis=1, prepend=np.int8(0), append=np.int8(0))
        rr, left = np.nonzero(tr == 1)
        _, right = np.nonzero(tr == -1)
        keep = ((right - left) >= air_min_run_vox) & (right < stop[rows][rr])
        rr, right = rr[keep], right[keep]
        if rr.size == 0:
            continue
        _, first_idx = np.unique(rr, return_index=True)
        r_u = rr[first_idx]
        rg_u = right[first_idx]
        win = vals[r_u[:, None], np.minimum(rg_u[:, None] + np.arange(ridge_window_vox + 1), len(s) - 1)]
        pad = np.pad(win, ((0, 0), (1, 1)), constant_values=1e9)
        peaks, _ = find_peaks(pad.ravel(), prominence=ridge_prominence, height=(None, 1e8))
        pr, pc = np.divmod(peaks, pad.shape[1])
        off = np.argmax(win, axis=1)
        pr_u, pi_u = np.unique(pr, return_index=True)
        off[pr_u] = pc[pi_u] - 1
        out[st + rows[r_u]] = (rg_u + off).astype(np.float32)
    return out


def compute_gap_vote_gate(
    p0_dense: np.ndarray,
    p1_dense: np.ndarray,
    q0_snapped: np.ndarray,
    q1_raw_snapped: np.ndarray,
    u0: np.ndarray,
    mask0: np.ndarray,
    mask1: np.ndarray,
    domain: np.ndarray,
    vol_zyx: np.ndarray,
    origin_xyz: np.ndarray,
    paper_threshold: float,
    cfg: SnapConfig,
    *,
    roi_bounds_xyz: np.ndarray | None = None,
    accept_margin_share: float = 0.05,
    min_valid_rays: int = 30,
    air_min_run_vox: int | None = None,
    min_forward_vox: float | None = None,
    march_max_vox: float | None = None,
    proj_radius_vox: float | None = None,
    double_step_excess_vox: float | None = None,
) -> dict[str, Any]:
    """Evaluate villa's gap-vote winding safety gate on the *raw* fit before lower barriers."""
    scale = 2.4 / float(cfg.voxel_um)
    eff_air_run = int(air_min_run_vox) if air_min_run_vox is not None else max(2, int(round(14.0 * scale)))
    eff_min_fwd = float(min_forward_vox) if min_forward_vox is not None else max(1.5, 6.0 * scale)
    eff_march_max = float(march_max_vox) if march_max_vox is not None else max(40.0, 220.0 * scale)
    eff_proj_r = float(proj_radius_vox) if proj_radius_vox is not None else max(4.0, 20.0 * scale)
    eff_double_ex = float(double_step_excess_vox) if double_step_excess_vox is not None else max(4.0, 20.0 * scale)
    eff_ridge_win = max(3, int(round(12.0 * scale)))
    eff_end_margin = 1 if cfg.voxel_um > 4.0 else 2

    move_all = np.einsum("ijk,ijk->ij", p1_dense - p0_dense, u0)
    move_dom = move_all[domain] if domain.any() else move_all.ravel()
    raw_move = float(np.median(move_dom))

    h_map, q1_proj = _project_on_rays(q0_snapped, u0, mask0, q1_raw_snapped, mask1, eff_proj_r)
    valid = domain & mask0 & np.isfinite(h_map)
    if roi_bounds_xyz is not None:
        valid &= ((q1_proj >= roi_bounds_xyz[0]) & (q1_proj < roi_bounds_xyz[1])).all(axis=-1)

    n_valid = int(valid.sum())
    d1_map = np.full(domain.shape, np.nan, dtype=np.float32)
    if mask0.any():
        d1_vals = _first_sheet_distance_map(
            q0_snapped[mask0],
            u0[mask0],
            vol_zyx,
            origin_xyz,
            paper_threshold,
            march_max_vox=eff_march_max,
            air_min_run_vox=eff_air_run,
            start_margin_vox=eff_end_margin,
            ridge_window_vox=eff_ridge_win,
        )
        d1_map[mask0] = d1_vals
    finite_d1 = np.isfinite(d1_map)
    if finite_d1.any():
        idx = ndimage.distance_transform_edt(~finite_d1, return_distances=False, return_indices=True)
        d1_smooth = ndimage.gaussian_filter(d1_map[tuple(idx)].astype(np.float32), sigma=2.5)
    else:
        d1_smooth = np.full(domain.shape, np.nan, dtype=np.float32)

    counts = np.zeros(3, dtype=np.int64)
    sampled_counts = np.zeros(3, dtype=np.int64)
    n_fwd = 0
    if n_valid >= min_valid_rays:
        crossed = np.zeros(n_valid, dtype=np.int64)
        h_vals = h_map[valid]
        fwd = h_vals >= eff_min_fwd
        n_fwd = int(fwd.sum())
        if fwd.any():
            c_air_raw = _count_air_runs(
                q0_snapped[valid][fwd],
                q1_proj[valid][fwd],
                vol_zyx,
                origin_xyz,
                paper_threshold,
                air_min_run_vox=eff_air_run,
                end_margin_vox=eff_end_margin,
            )
            sampled_counts = np.bincount(np.minimum(c_air_raw, 2), minlength=3)
            c_air = np.minimum(c_air_raw, 2)
            d1_fwd = d1_smooth[valid][fwd]
            reclass = (c_air == 1) & np.isfinite(d1_fwd) & ((h_vals[fwd] - d1_fwd) > eff_double_ex)
            c_air = np.where(reclass, 2, c_air)
            crossed[fwd] = c_air
        counts = np.bincount(crossed, minlength=3)
        c0, c1, c2 = int(counts[0]), int(counts[1]), int(counts[2])
        lead = c1 - max(c0, c2)
        if lead > accept_margin_share * n_valid:
            verdict = 1
        elif c2 > c0:
            verdict = 2
        else:
            verdict = 0
        if lead > accept_margin_share * n_valid:
            outcome = "one-gap class passed the vote"
        elif abs(lead) <= accept_margin_share * n_valid:
            outcome = "near tie: insufficient one-gap lead"
        elif c0 == c2:
            outcome = "tie between the no-gap and two-or-more classes; the one-gap class is behind"
        else:
            outcome = "no-gap class leads" if c0 > c2 else "two-or-more class leads"
        vote_reason = (
            f"{outcome}; vote counts (0/1/2+) = {c0}/{c1}/{c2} for {n_valid} valid projected rays; "
            f"one-gap lead {100.0 * lead / n_valid:+.2f} percentage points, "
            f"accept_margin_share requires more than {100.0 * accept_margin_share:g} percentage points"
        )
    else:
        verdict = -1
        c0 = c1 = c2 = 0
        lead = 0
        vote_reason = f"undecided: too few valid rays ({n_valid}, minimum {min_valid_rays}); no gap votes cast"

    forward_ok = raw_move >= eff_min_fwd
    refusal_reason: str | None = None
    if not forward_ok:
        if raw_move <= -eff_min_fwd:
            refusal_reason = (
                f"inverted offset direction: median fit movement {raw_move:+.2f} voxels is opposite "
                f"the requested start normal (require >= {eff_min_fwd:+.2f} voxels)"
            )
            if verdict == 1:
                verdict = 0
        else:
            refusal_reason = (
                f"fit stayed on start / did not move forward enough: median {raw_move:+.2f} voxels "
                f"(minimum {eff_min_fwd:+.2f} voxels); {vote_reason}"
            )
            if verdict == 1:
                verdict = 0
    elif verdict != 1:
        refusal_reason = vote_reason

    accepted = (verdict == 1) and forward_ok
    decided = verdict != -1 and n_valid >= min_valid_rays
    return {
        "accepted": bool(accepted),
        "verdict": int(verdict),
        "forward_ok": bool(forward_ok),
        "raw_move_vox": float(raw_move),
        "min_forward_vox": float(eff_min_fwd),
        "air_min_run_vox": int(eff_air_run),
        "valid_rays": n_valid,
        "forward_gap_samples": n_fwd,
        "counts": [int(v) for v in counts],
        "sampled_counts": [int(v) for v in sampled_counts],
        "one_gap_lead": int(lead),
        "one_gap_share": round(float(c1) / n_valid, 4) if decided else None,
        "no_gap_share": round(float(c0) / n_valid, 4) if decided else None,
        "double_share": round(float(c2) / n_valid, 4) if decided else None,
        "acceptance_margin": round(float(lead) / n_valid, 4) if decided else None,
        "vote_reason": vote_reason,
        "refusal_reason": refusal_reason,
        "params": {
            "accept_margin_share": float(accept_margin_share),
            "min_valid_rays": int(min_valid_rays),
            "air_min_run_vox": int(eff_air_run),
            "min_forward_vox": float(eff_min_fwd),
            "march_max_vox": float(eff_march_max),
            "proj_radius_vox": float(eff_proj_r),
            "double_step_excess_vox": float(eff_double_ex),
        },
    }


def _mesh_edge_metrics(xyz: np.ndarray, valid: np.ndarray, threshold: float = 8.0) -> dict[str, Any]:
    lengths = []
    for axis in (0, 1):
        a = [slice(None)] * 2
        b = [slice(None)] * 2
        a[axis], b[axis] = slice(0, -1), slice(1, None)
        a_t, b_t = tuple(a), tuple(b)
        lengths.append(np.linalg.norm(xyz[b_t] - xyz[a_t], axis=-1)[valid[a_t] & valid[b_t]])
    edges = np.concatenate(lengths) if lengths else np.empty(0, dtype=np.float64)
    n_gt = int((edges > threshold).sum()) if edges.size else 0
    return {
        "valid_neighbor_pairs": int(edges.size),
        "neighbor_pairs_gt_8_vox": n_gt,
        "long_edges": n_gt,
        "long_edge_threshold_vox": float(threshold),
        "max_neighbor_distance_vox": float(edges.max()) if edges.size else None,
    }


def _fsync_directory(path: Path) -> None:
    fd = os.open(path, os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def _rename_noreplace(source: Path, destination: Path) -> None:
    """Atomic directory publication that never replaces even an empty target."""
    libc = ctypes.CDLL(None, use_errno=True)
    if sys.platform == "darwin" and hasattr(libc, "renamex_np"):
        fn = libc.renamex_np
        fn.argtypes = [ctypes.c_char_p, ctypes.c_char_p, ctypes.c_uint]
        status = fn(os.fsencode(source), os.fsencode(destination), 0x00000004)  # RENAME_EXCL
    elif sys.platform.startswith("linux") and hasattr(libc, "renameat2"):
        fn = libc.renameat2
        fn.argtypes = [ctypes.c_int, ctypes.c_char_p, ctypes.c_int, ctypes.c_char_p, ctypes.c_uint]
        status = fn(-100, os.fsencode(source), -100, os.fsencode(destination), 1)  # AT_FDCWD, RENAME_NOREPLACE
    else:
        raise VillaCompatError(
            "atomic no-replace publication requires Linux renameat2 or macOS renamex_np",
            exit_code=EXIT_INPUT_ERROR,
        )
    if status:
        err = ctypes.get_errno()
        if err in (errno.EEXIST, errno.ENOTEMPTY):
            raise VillaCompatError(
                f"output destination {destination} already exists; it was preserved",
                exit_code=EXIT_INPUT_ERROR,
            )
        raise VillaCompatError(f"atomic output publication failed (errno {err})", exit_code=EXIT_INPUT_ERROR)


@contextmanager
def _publication_lock(parent: Path, name: str):
    lock_path = parent / ("." + name + ".offset-ct-snap.lock")
    fd = os.open(lock_path, os.O_CREAT | os.O_RDWR | getattr(os, "O_NOFOLLOW", 0), 0o600)
    previous: dict[int, Any] = {}

    def _interrupted(signum: int, _frame: Any) -> None:
        raise SystemExit(128 + signum)

    try:
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise VillaCompatError("another writer is publishing this destination", exit_code=EXIT_INPUT_ERROR) from None
        if threading.current_thread() is threading.main_thread():
            for sig in (signal.SIGTERM, signal.SIGHUP):
                previous[sig] = signal.signal(sig, _interrupted)
        yield
    finally:
        for sig, handler in previous.items():
            signal.signal(sig, handler)
        os.close(fd)


def _write_json_excl(path: Path, value: Any) -> None:
    clean = _json_sanitize(value)
    with path.open("x", encoding="utf-8") as f:
        json.dump(clean, f, indent=2, allow_nan=False)
        f.write("\n")
        f.flush()
        os.fsync(f.fileno())


def write_surface_villa_compat(
    out_dir: str | Path,
    xyz: np.ndarray,
    state: np.ndarray,
    meta: dict[str, Any],
    report: dict[str, Any],
) -> Path:
    """Atomically stage TIFFs, ``snap_report.json``, and ``meta.json`` (last), then rename no-replace."""
    dest_path = Path(out_dir)
    if os.path.lexists(dest_path):
        raise VillaCompatError(
            f"{dest_path} already exists; an existing surface is never overwritten",
            exit_code=EXIT_INPUT_ERROR,
        )
    valid = np.asarray(state) > 0
    state_u8 = np.ascontiguousarray(np.asarray(state, dtype=np.uint8))
    out = np.where(valid[..., None], np.asarray(xyz, dtype=np.float64), -1.0).astype(np.float32)
    if out.shape != state_u8.shape + (3,) or not np.isfinite(out).all():
        raise VillaCompatError(
            "output coordinates must be finite and match the state grid",
            exit_code=EXIT_INPUT_ERROR,
        )

    meta_out = dict(meta)
    if valid.any():
        pts = out[valid]
        meta_out["bbox"] = [[float(v) for v in pts.min(axis=0)], [float(v) for v in pts.max(axis=0)]]
    else:
        meta_out["bbox"] = [[-1.0, -1.0, -1.0], [-1.0, -1.0, -1.0]]
    max_state = int(max(3, int(state_u8.max()))) if state_u8.size else 3
    meta_out["extra_channels"] = [
        {"name": "snap_state", "file": "snap_state.tif", "dtype": "uint8", "range": [0, max_state]}
    ]

    dest_path.parent.mkdir(parents=True, exist_ok=True)
    parent = dest_path.parent.resolve()
    destination = parent / dest_path.name
    try:
        with _publication_lock(parent, dest_path.name):
            if os.path.lexists(destination):
                raise VillaCompatError(
                    f"{destination} already exists; it was preserved",
                    exit_code=EXIT_INPUT_ERROR,
                )
            with tempfile.TemporaryDirectory(prefix="." + dest_path.name + ".staging-", dir=parent) as tmp:
                stage = Path(tmp)
                arrays = {
                    "x.tif": np.ascontiguousarray(out[..., 0]),
                    "y.tif": np.ascontiguousarray(out[..., 1]),
                    "z.tif": np.ascontiguousarray(out[..., 2]),
                    "snap_state.tif": state_u8,
                }
                for fname, arr in arrays.items():
                    fpath = stage / fname
                    tifffile.imwrite(str(fpath), arr, compression=None)
                    with fpath.open("rb") as f:
                        os.fsync(f.fileno())
                report_out = _json_sanitize(dict(report))
                report_out["artifact_array_sha256"] = {
                    fname: hashlib.sha256(arr.tobytes()).hexdigest() for fname, arr in arrays.items()
                }
                meta_out["offset_ct_snap"] = {k: v for k, v in report_out.items() if k != "params"}
                _write_json_excl(stage / "snap_report.json", report_out)
                _write_json_excl(stage / "meta.json", meta_out)  # entry point, always last

                # Read back all four TIFFs byte-for-byte before atomic publication.
                for fname, expected in arrays.items():
                    actual = np.ascontiguousarray(tifffile.imread(str(stage / fname)))
                    if not np.array_equal(actual, expected):
                        raise VillaCompatError(
                            f"staged TIFF readback mismatch for {fname}",
                            exit_code=EXIT_INPUT_ERROR,
                        )
                _fsync_directory(stage)
                _rename_noreplace(stage, destination)
                _fsync_directory(parent)
                report["artifact_array_sha256"] = report_out["artifact_array_sha256"]
    except VillaCompatError:
        raise
    except (OSError, ValueError) as err:
        raise VillaCompatError(
            f"output publication failed ({type(err).__name__}); inspect the destination before retrying",
            exit_code=EXIT_INPUT_ERROR,
        ) from None
    return destination


def snap_offset_villa_compat(
    start_xyz: np.ndarray,
    fit_xyz: np.ndarray,
    vol_zyx: np.ndarray,
    origin_xyz: np.ndarray,
    offset_sign: float,
    cfg: SnapConfig | None = None,
    *,
    ct_location: str = "<in-memory>",
    full_ct_shape_zyx: Sequence[int] | None = None,
    chunks_zyx: Sequence[int] | None = None,
    start_meta: dict[str, Any] | None = None,
    fit_meta: dict[str, Any] | None = None,
    start_path: str | Path | None = None,
    fit_path: str | Path | None = None,
    out_dir: str | Path | None = None,
    roi_bounds_xyz: np.ndarray | None = None,
    dense_step_vox: float | None = None,
    max_edge_vox: float | None = None,
    strict_gate: bool = True,
    run_villa_guards: bool = True,
    accept_margin_share: float = 0.05,
    min_delivered_fraction: float = 0.55,
    min_valid_rays: int = 30,
    anchor_snap_vox: float | None = None,
    air_min_run_vox: int | None = None,
    min_forward_vox: float | None = None,
    march_max_vox: float | None = None,
    proj_radius_vox: float | None = None,
    double_step_excess_vox: float | None = None,
) -> dict[str, Any]:
    """Drop-in ``lasagna-offset-ct-snap`` pipeline backed by ``recto_snap`` + safety gate.

    Returns dict with keys: ``exit_code``, ``accepted``, ``verdict``, ``xyz``, ``state``,
    ``domain``, ``report``, ``meta``, ``out_dir``.
    """
    t0 = time.perf_counter()
    cfg = cfg or SnapConfig()
    cfg.validate()

    if out_dir is not None and os.path.lexists(out_dir):
        raise VillaCompatError(
            f"{out_dir} already exists; an existing surface is never overwritten",
            exit_code=EXIT_INPUT_ERROR,
        )

    s_arr, f_arr, vol, org, roi = _validate_inputs(
        start_xyz, fit_xyz, vol_zyx, origin_xyz, offset_sign, roi_bounds_xyz
    )
    ct_shape = [int(v) for v in (full_ct_shape_zyx if full_ct_shape_zyx is not None else vol.shape)]
    expect_shapes: list[tuple[str, Sequence[int]]] = []
    if start_meta and start_meta.get("base_shape_zyx") is not None:
        expect_shapes.append(("--start", start_meta["base_shape_zyx"]))
    if fit_meta and fit_meta.get("base_shape_zyx") is not None:
        expect_shapes.append(("--fit", fit_meta["base_shape_zyx"]))
    checked_against = _validate_base_shapes(ct_shape, expect_shapes)
    _output_scale(fit_meta, 1, 1.0)  # validate fit scale before doing heavy compute

    redacted_ct = safe_ct_location(ct_location)
    ct_identity = {
        "location": redacted_ct,
        "shape_zyx": ct_shape,
        "chunks_zyx": [int(v) for v in chunks_zyx] if chunks_zyx is not None else list(vol.shape),
        "dtype": "uint8",
        "crop_sha256": hashlib.sha256(vol.tobytes()).hexdigest(),
        "raw_crop_bytes": int(vol.nbytes),
        "checked_against": checked_against or "no surface states base_shape_zyx: shape not checked",
    }

    if dense_step_vox is None:
        eff_dense_step = max(1.5, min(4.0, 9.6 / float(cfg.voxel_um)))
    else:
        eff_dense_step = float(dense_step_vox)
    eff_anchor_vox = float(anchor_snap_vox) if anchor_snap_vox is not None else max(2.0, 6.0 * (2.4 / float(cfg.voxel_um)))
    edge_thresh = (cfg.max_edge_factor * eff_dense_step) if max_edge_vox is None else float(max_edge_vox)

    # 1. Densify and snap start and RAW fit independently (no lower barrier!) for the safety gate.
    step_in = estimate_grid_step(s_arr, np.ones(s_arr.shape[:2], dtype=bool))
    p0, v0, subdiv = densify_grid(s_arr, eff_dense_step)
    p1, v1, _ = densify_grid(f_arr, eff_dense_step)
    u0 = compute_smooth_normals(p0, v0, sigma_cells=3.0) * float(np.sign(offset_sign))
    u1_raw = compute_smooth_normals(p1, v1, sigma_cells=cfg.normal_smooth_cells)
    if float(np.median(np.einsum("ijk,ijk->ij", u1_raw, u0)[v0 & v1])) < 0.0:
        u1_raw = -u1_raw

    probe_cfg = SnapConfig(
        voxel_um=cfg.voxel_um,
        reach_um=min(cfg.reach_um, 60.0),
        ray_step_um=cfg.ray_step_um,
        profile_smooth_um=cfg.profile_smooth_um,
        normal_smooth_cells=cfg.normal_smooth_cells,
        max_slope=cfg.max_slope,
        max_edge_factor=cfg.max_edge_factor,
        focal_gamma=cfg.focal_gamma,
        dp_iters=2,
        paper_threshold=cfg.paper_threshold,
    )
    res0 = snap_surface(p0, vol, org, probe_cfg, valid=v0, normals=u0, roi_bounds_xyz=roi)
    res1_raw = snap_surface(p1, vol, org, probe_cfg, valid=v1, normals=u1_raw, roi_bounds_xyz=roi)
    thr = 0.5 * (float(res0.paper_threshold) + float(res1_raw.paper_threshold))

    lim = np.array(vol.shape[::-1], dtype=np.float64) - 1.0
    in0 = ((p0 - org >= 0.0) & (p0 - org <= lim)).all(axis=-1)
    in1 = ((p1 - org >= 0.0) & (p1 - org <= lim)).all(axis=-1)
    domain = v0 & v1 & in0 & in1
    if roi is not None:
        domain &= ((p0 >= roi[0]) & (p0 < roi[1])).all(axis=-1) & ((p1 >= roi[0]) & (p1 < roi[1])).all(axis=-1)
    if not domain.any():
        raise VillaCompatError(
            "no vertex lies inside the loaded CT crop / ROI: enlarge ROI or check coordinate frame",
            exit_code=EXIT_INPUT_ERROR,
        )

    gate = compute_gap_vote_gate(
        p0,
        p1,
        res0.points_snapped,
        res1_raw.points_snapped,
        u0,
        res0.valid,
        res1_raw.valid,
        domain,
        vol,
        org,
        thr,
        cfg,
        roi_bounds_xyz=roi,
        accept_margin_share=accept_margin_share,
        min_valid_rays=min_valid_rays,
        air_min_run_vox=air_min_run_vox,
        min_forward_vox=min_forward_vox,
        march_max_vox=march_max_vox,
        proj_radius_vox=proj_radius_vox,
        double_step_excess_vox=double_step_excess_vox,
    )

    should_deliver = gate["accepted"] or (not strict_gate)
    native_material_info: dict[str, Any] = {"available": False, "skipped": True}
    mesh_integrity_info: dict[str, Any] = {"available": False, "skipped": True}
    min_sep_vox: float | None = None
    min_sep_um: float | None = None
    sde_p95: float | None = None
    long_edges = 0
    refusal_reason: str | None = gate["refusal_reason"]
    delivery_basis: str | None = None
    accepted = bool(gate["accepted"])
    verdict = int(gate["verdict"])
    exit_code = EXIT_REFUSED

    if should_deliver:
        guided = snap_offset_surface_guided(
            s_arr,
            f_arr,
            vol,
            org,
            offset_sign,
            cfg,
            dense_step_vox=eff_dense_step,
            roi_bounds_xyz=roi,
            max_edge_vox=edge_thresh,
        )
        q_out = np.asarray(guided["xyz"], dtype=np.float32).astype(np.float64)
        shift_out = np.asarray(guided["shift_vox"], dtype=np.float64)
        valid_out = np.asarray(guided["valid"], dtype=bool) & domain
        # Encode villa-compatible snap_state: 1=anchored, 2=lifted, 0=not delivered
        state = np.zeros(domain.shape, dtype=np.uint8)
        anchored_m = valid_out & np.isfinite(shift_out) & (np.abs(shift_out) <= eff_anchor_vox)
        lifted_m = valid_out & ~anchored_m
        state[anchored_m] = 1
        state[lifted_m] = 2

        q_pre = q_out.copy()
        state_pre = state.copy()

        # Run upstream villa native-material & export-geometry guards when available.
        if run_villa_guards and np.any(state > 0):
            cmg, mi = _try_import_villa_guards()
            if cmg is not None and mi is not None:
                q_out, state, native_material_info = cmg.secure_material(
                    q_out, state, vol, org, thr, roi=roi, segment_minimum=mi.segment_min_ct
                )
                native_material_info["available"] = True
                if np.any(state > 0):
                    q_out, state, mesh_integrity_info = mi.guard_export_geometry(
                        q_out,
                        state,
                        p0,
                        p1,
                        vol,
                        org,
                        thr,
                        native_material_info["paper_threshold_uint8"],
                        roi=roi,
                        fallback_xyz=q_pre,
                        fallback_state=state_pre,
                        preserve_existing=True,
                    )
                    mesh_integrity_info["available"] = True
                    mesh_integrity_info["reference_stage"] = "recto_snap_float32_output"
                else:
                    mesh_integrity_info = {"available": True, "final_delivered": 0, "edge_violations_after": 0, "face_violations_after": 0, "dark_after": 0}

        # Final float32 support + ROI + threshold filter (matching villa contract).
        q_out = np.asarray(q_out, dtype=np.float32).astype(np.float64)
        final_ok = domain & (state > 0) & np.isfinite(q_out).all(axis=-1)
        rel = q_out - org
        final_ok &= ((rel >= 0.0) & (rel <= lim)).all(axis=-1)
        if roi is not None:
            final_ok &= ((q_out >= roi[0]) & (q_out < roi[1])).all(axis=-1)
        if final_ok.any():
            ii, jj = np.nonzero(final_ok)
            pts_rel = rel[final_ok]
            vals = ndimage.map_coordinates(
                vol, [pts_rel[:, 2], pts_rel[:, 1], pts_rel[:, 0]], order=1, mode="nearest", output=np.float64
            )
            final_ok[ii[vals <= thr], jj[vals <= thr]] = False
        state = np.where(final_ok, state, np.uint8(0)).astype(np.uint8)

        n_elig = int(domain.sum())
        n_deliv = int((state > 0).sum())
        frac = n_deliv / n_elig if n_elig else 0.0

        # Separation relative to snapped start surface.
        both = final_ok & np.asarray(guided["start_valid"], dtype=bool)
        if both.any():
            sep = np.einsum("ijk,ijk->ij", q_out - np.asarray(guided["start_snapped"], dtype=np.float64), u0)
            min_sep_vox = float(np.min(sep[both]))
            min_sep_um = min_sep_vox * float(cfg.voxel_um)

        scale_out = _output_scale(fit_meta, subdiv, step_in / max(subdiv, 1))
        iso = compute_isometric_metrics(
            TifxyzMesh(
                x=np.where(final_ok, q_out[..., 0], -1.0).astype(np.float32),
                y=np.where(final_ok, q_out[..., 1], -1.0).astype(np.float32),
                z=np.where(final_ok, q_out[..., 2], -1.0).astype(np.float32),
                mask=np.where(final_ok, 255, 0).astype(np.uint8),
                meta={"scale": scale_out, "format": "tifxyz", "type": "seg"},
            ),
            voxel_um=cfg.voxel_um,
            uv_step_voxels=eff_dense_step,
            jump_factor=cfg.max_edge_factor,
        )
        sde_p95 = iso["sde_auto_p95"] if iso["sde_auto_p95"] is not None else iso["sde_p95"]
        geom_metrics = _mesh_edge_metrics(q_out, final_ok, threshold=8.0)
        long_edges = int(geom_metrics["neighbor_pairs_gt_8_vox"])
        geom_metrics["sde_p95"] = sde_p95

        if frac < min_delivered_fraction and accepted:
            accepted = False
            verdict = 2
            delivery_basis = None
            refusal_reason = (
                f"final coverage too low: {n_deliv}/{n_elig} eligible vertices ({frac:.2%}), "
                f"minimum {min_delivered_fraction:.2%}"
            )
            state[:] = 0
            exit_code = EXIT_REFUSED
            long_edges = 0
            sde_p95 = None
            geom_metrics = _mesh_edge_metrics(q_out, state > 0, threshold=8.0)
            geom_metrics["sde_p95"] = None
        elif accepted:
            delivery_basis = "air_gap"
            refusal_reason = None
            exit_code = EXIT_ACCEPTED
        else:
            delivery_basis = "recto_snap_guided_unverified"
            exit_code = EXIT_FALLBACK
    else:
        q_out = res1_raw.points_snapped.astype(np.float32).astype(np.float64)
        state = np.zeros(domain.shape, dtype=np.uint8)
        scale_out = _output_scale(fit_meta, subdiv, step_in / max(subdiv, 1))
        geom_metrics = _mesh_edge_metrics(q_out, state > 0, threshold=8.0)
        geom_metrics["sde_p95"] = None

    n_elig = int(domain.sum())
    n_deliv = int((state > 0).sum())
    final_frac = n_deliv / n_elig if n_elig else 0.0

    evidence = {
        "fit_move_vox": round(gate["raw_move_vox"], 2),
        "gap_vote_counts": gate["counts"],
        "gap_votes_cast": int(sum(gate["counts"])),
        "gap_vote_reason": gate["vote_reason"],
        "sampled_gap_counts": gate["sampled_counts"],
        "forward_gap_samples": gate["forward_gap_samples"],
        "one_gap_share": gate["one_gap_share"],
        "no_gap_share": gate["no_gap_share"],
        "double_share": gate["double_share"],
        "acceptance_margin": gate["acceptance_margin"],
        "final_eligible_vertices": n_elig,
        "final_candidate_vertices": n_deliv,
        "final_candidate_fraction": round(final_frac, 6),
        "minimum_delivered_fraction": float(min_delivered_fraction),
        "paper_threshold": float(thr),
        "winding_identity": "unverified",
        "native_material": native_material_info,
        "mesh_integrity": mesh_integrity_info,
        "intensity_recipe": "native CT at exported float32 XYZ; recto_snap + villa material/geometry guards",
    }

    report: dict[str, Any] = _json_sanitize(
        {
            "tool": "recto_snap_villa_compat",
            "version": RECTO_SNAP_VERSION,
            "villa_compat_version": VILLA_COMPAT_VERSION,
            "report_schema": 2,
            "verdict": verdict,
            "accepted": accepted,
            "exit_code": exit_code,
            "delivery_basis": delivery_basis,
            "winding_verified": False,
            "registration_verified": False,
            "refusal_reason": refusal_reason,
            "vertices_in_domain": n_elig,
            "delivered": n_deliv,
            "anchored": int((state == 1).sum()),
            "lifted": int((state == 2).sum()),
            "recovered": int((state == 3).sum()),
            "marched": int((state == 4).sum()),
            "not_delivered": int((domain & (state == 0)).sum()),
            "grid_step_in": float(step_in),
            "grid_subdivision": int(subdiv),
            "grid_step_out": float(step_in / max(subdiv, 1)),
            "ct": redacted_ct,
            "ct_identity": ct_identity,
            "ct_crop_origin_xyz": [int(v) for v in org],
            "ct_crop_shape_zyx": [int(v) for v in vol.shape],
            "requested_roi_xyz": roi.tolist() if roi is not None else None,
            "paper_threshold": float(thr),
            "median_fit_normal_move_vox": round(gate["raw_move_vox"], 2),
            "valid_rays": gate["valid_rays"],
            "start_vertices_on_paper": int((domain & res0.valid).sum()),
            "sde_p95": sde_p95,
            "long_edges": long_edges,
            "min_separation_vox": min_sep_vox,
            "min_separation_um": min_sep_um,
            "geometry": geom_metrics,
            "mesh_integrity": mesh_integrity_info,
            "evidence": evidence,
            "interpretation": "provisional CT ridge placement; gap counts do not identify a winding",
            "start": str(start_path) if start_path is not None else "<in-memory>",
            "fit": str(fit_path) if fit_path is not None else "<in-memory>",
            "offset": float(offset_sign),
            "sources": {
                "start_uuid": start_meta.get("uuid") if start_meta else None,
                "fit_uuid": fit_meta.get("uuid") if fit_meta else None,
            },
            "seconds": round(time.perf_counter() - t0, 3),
            "params": {
                "voxel_um": float(cfg.voxel_um),
                "reach_um": float(cfg.reach_um),
                "max_slope": float(cfg.max_slope),
                "max_edge_factor": float(cfg.max_edge_factor),
                "dense_step_vox": float(eff_dense_step),
                "strict_gate": bool(strict_gate),
                "run_villa_guards": bool(run_villa_guards),
                "gate": gate["params"],
            },
        }
    )

    keep_meta = {}
    if fit_meta:
        keep_meta = {
            k: v
            for k, v in fit_meta.items()
            if k in ("type", "format", "base_shape_zyx", "lasagna_base_shape_zyx", "export_coordinate_scale")
        }
    valid_final = np.asarray(state) > 0
    if valid_final.any():
        pts_final = np.where(valid_final[..., None], q_out, -1.0).astype(np.float32)[valid_final]
        bbox_val = [[float(v) for v in pts_final.min(axis=0)], [float(v) for v in pts_final.max(axis=0)]]
    else:
        bbox_val = [[-1.0, -1.0, -1.0], [-1.0, -1.0, -1.0]]
    max_state_val = int(max(3, int(state.max()))) if state.size else 3
    meta: dict[str, Any] = _json_sanitize(
        {
            "uuid": str(uuid.uuid4()),
            "name": Path(out_dir).name if out_dir is not None else "recto_snap_villa_compat",
            "type": "seg",
            "format": "tifxyz",
            **keep_meta,
            "scale": scale_out,
            "bbox": bbox_val,
            "extra_channels": [
                {"name": "snap_state", "file": "snap_state.tif", "dtype": "uint8", "range": [0, max_state_val]}
            ],
        }
    )

    written_dir: Path | None = None
    if out_dir is not None:
        written_dir = write_surface_villa_compat(out_dir, q_out, state, meta, report)
        meta["offset_ct_snap"] = {k: v for k, v in report.items() if k != "params"}
    else:
        meta["offset_ct_snap"] = {k: v for k, v in report.items() if k != "params"}

    return {
        "exit_code": exit_code,
        "accepted": accepted,
        "verdict": verdict,
        "xyz": q_out,
        "state": state,
        "domain": domain,
        "report": report,
        "meta": meta,
        "out_dir": written_dir,
    }


__all__ = [
    "EXIT_ACCEPTED",
    "EXIT_FALLBACK",
    "EXIT_INPUT_ERROR",
    "EXIT_REFUSED",
    "VILLA_COMPAT_VERSION",
    "VillaCompatError",
    "compute_gap_vote_gate",
    "safe_ct_location",
    "snap_offset_villa_compat",
    "write_surface_villa_compat",
]
