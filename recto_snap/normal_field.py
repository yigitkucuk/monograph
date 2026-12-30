"""Mask-aware smooth surface normal estimation and normal-ray CT profiling."""

from __future__ import annotations

import numpy as np
from scipy import ndimage


def estimate_grid_step(points_xyz: np.ndarray, valid: np.ndarray | None = None) -> float:
    """Median 4-connected 3D edge length (voxels) across valid grid neighbors."""
    pts = np.asarray(points_xyz, dtype=np.float64)
    if valid is None:
        valid = np.isfinite(pts).all(axis=-1)
    else:
        valid = np.asarray(valid, dtype=bool) & np.isfinite(pts).all(axis=-1)
    e0 = np.linalg.norm(pts[1:] - pts[:-1], axis=-1)[valid[1:] & valid[:-1]]
    e1 = np.linalg.norm(pts[:, 1:] - pts[:, :-1], axis=-1)[valid[:, 1:] & valid[:, :-1]]
    edges = np.concatenate([e0, e1]) if (e0.size + e1.size) > 0 else np.array([], dtype=np.float64)
    if edges.size == 0:
        return 1.0
    return float(np.median(edges))


def densify_grid(
    points_xyz: np.ndarray,
    target_step_vox: float,
    valid: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, int]:
    """Bilinearly refine an (H, W, 3) grid to spacing ~target_step_vox.

    Preserves masked holes conservatively: a refined vertex is valid iff all
    surrounding source corners are valid.
    """
    pts = np.asarray(points_xyz, dtype=np.float64)
    h, w, _ = pts.shape
    if valid is None:
        valid = np.isfinite(pts).all(axis=-1)
    else:
        valid = np.asarray(valid, dtype=bool) & np.isfinite(pts).all(axis=-1)
    step_src = estimate_grid_step(pts, valid)
    subdiv = max(1, int(round(step_src / max(target_step_vox, 1e-6))))
    if subdiv == 1:
        return pts.astype(np.float64, copy=True), valid.copy(), 1

    gi = np.linspace(0.0, h - 1.0, (h - 1) * subdiv + 1)
    gj = np.linspace(0.0, w - 1.0, (w - 1) * subdiv + 1)
    aa, bb = np.meshgrid(gi, gj, indexing="ij")

    # Fill invalid corners by nearest valid before bilinear interpolation, then re-mask.
    filled = pts.copy()
    if not valid.all() and valid.any():
        idx = ndimage.distance_transform_edt(~valid, return_distances=False, return_indices=True)
        for k in range(3):
            filled[..., k] = pts[..., k][tuple(idx)]

    out = np.stack(
        [ndimage.map_coordinates(filled[..., k], [aa, bb], order=1, mode="nearest") for k in range(3)],
        axis=-1,
    )
    if valid.all():
        out_valid = np.ones(out.shape[:2], dtype=bool)
    else:
        v_interp = ndimage.map_coordinates(valid.astype(np.float64), [aa, bb], order=1, mode="nearest")
        out_valid = v_interp >= (1.0 - 1e-6)
    return out, out_valid, subdiv


def compute_smooth_normals(
    points_xyz: np.ndarray,
    valid: np.ndarray | None = None,
    sigma_cells: float = 2.0,
) -> np.ndarray:
    """Compute consistently oriented unit normals via normalized-convolution smoothing.

    Using Gaussian-smoothed coordinates guarantees low normal curvature kappa = ||n_u - n_v||,
    directly tightening the Marrow edge-length bound h + L + R * kappa.
    """
    pts = np.asarray(points_xyz, dtype=np.float64)
    h, w, _ = pts.shape
    if valid is None:
        valid = np.isfinite(pts).all(axis=-1)
    else:
        valid = np.asarray(valid, dtype=bool) & np.isfinite(pts).all(axis=-1)

    if not valid.any():
        out = np.zeros((h, w, 3), dtype=np.float64)
        out[..., 2] = 1.0
        return out

    filled = pts.copy()
    sparse_large = (h * w > 250_000) and (not valid.all())
    if sparse_large:
        # Fast normalized Gaussian convolution avoids expensive O(H*W) EDT on sparse shifted grids.
        pts0 = np.where(valid[..., None], pts, 0.0)
        if sigma_cells > 0.0:
            w_sm = ndimage.gaussian_filter(valid.astype(np.float64), sigma=sigma_cells, mode="nearest")
            inv_w = np.where(w_sm > 1e-8, 1.0 / np.maximum(w_sm, 1e-8), 0.0)
            smooth = np.stack(
                [ndimage.gaussian_filter(pts0[..., k], sigma=sigma_cells, mode="nearest") * inv_w for k in range(3)],
                axis=-1,
            )
        else:
            smooth = pts0
    else:
        if not valid.all():
            idx = ndimage.distance_transform_edt(~valid, return_distances=False, return_indices=True)
            for k in range(3):
                filled[..., k] = pts[..., k][tuple(idx)]

        if sigma_cells > 0.0:
            smooth = np.stack(
                [ndimage.gaussian_filter(filled[..., k], sigma=sigma_cells, mode="nearest") for k in range(3)],
                axis=-1,
            )
        else:
            smooth = filled

    du = np.gradient(smooth, axis=0)
    dv = np.gradient(smooth, axis=1)
    n = np.cross(du, dv)
    norm = np.linalg.norm(n, axis=-1, keepdims=True)
    good = norm[..., 0] > 1e-10
    unit = np.zeros_like(n)
    unit[good] = n[good] / norm[good]
    if not good.all():
        if good.any():
            if sparse_large:
                bad_valid = valid & (~good)
                unit[~valid & (~good), 2] = 1.0
                if bad_valid.any():
                    gw_sig = max(float(sigma_cells), 1.5)
                    gw = ndimage.gaussian_filter(good.astype(np.float64), sigma=gw_sig, mode="nearest")
                    g_ok = gw > 1e-8
                    inv_gw = np.where(g_ok, 1.0 / np.maximum(gw, 1e-8), 0.0)
                    u_sm = np.stack(
                        [
                            ndimage.gaussian_filter(np.where(good, unit[..., k], 0.0), sigma=gw_sig, mode="nearest") * inv_gw
                            for k in range(3)
                        ],
                        axis=-1,
                    )
                    fill_m = bad_valid & g_ok
                    unit[fill_m] = u_sm[fill_m]
                    unit[bad_valid & (~g_ok), 2] = 1.0
            else:
                idx = ndimage.distance_transform_edt(~good, return_distances=False, return_indices=True)
                for k in range(3):
                    unit[..., k] = unit[..., k][tuple(idx)]
        else:
            unit[..., 2] = 1.0
    # Re-normalize strictly to unit length
    unit /= np.maximum(np.linalg.norm(unit, axis=-1, keepdims=True), 1e-12)
    return unit


def otsu_nonzero_profiles(values: np.ndarray) -> float:
    """Otsu threshold over sampled non-zero uint8-range CT profile values."""
    arr = np.asarray(values, dtype=np.float64).ravel()
    arr = arr[np.isfinite(arr) & (arr > 0.5)]
    if arr.size == 0:
        return 80.0
    hist, _ = np.histogram(np.clip(arr, 0.0, 255.0), bins=256, range=(0.0, 256.0))
    hist[0] = 0
    total = float(hist.sum())
    if total <= 0.0:
        return 80.0
    p = hist / total
    w = np.cumsum(p)
    m = np.cumsum(p * np.arange(256, dtype=np.float64))
    denom = np.maximum(w * (1.0 - w), 1e-12)
    var = (m[-1] * w - m) ** 2 / denom
    return float(np.argmax(var))


def sample_normal_profiles(
    points_xyz: np.ndarray,
    normals: np.ndarray,
    valid: np.ndarray,
    vol_zyx: np.ndarray,
    origin_xyz: np.ndarray,
    offsets_vox: np.ndarray,
    smooth_sigma_samples: float = 1.0,
    roi_bounds_xyz: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Sample trilinear CT intensity profiles along each vertex normal.

    Returns:
      profiles_smooth: (H, W, K) float32 smoothed CT values along offsets_vox
      profiles_raw:    (H, W, K) float32 raw trilinear CT values
      in_bounds:       (H, W, K) bool mask of samples strictly inside CT volume & ROI
    """
    pts = np.asarray(points_xyz, dtype=np.float64)
    nrm = np.asarray(normals, dtype=np.float64)
    org = np.asarray(origin_xyz, dtype=np.float64)
    offs = np.asarray(offsets_vox, dtype=np.float64)
    h, w, _ = pts.shape
    k_len = offs.size

    # Volume valid trilinear bounds in xyz
    lim_xyz = np.array([vol_zyx.shape[2] - 1, vol_zyx.shape[1] - 1, vol_zyx.shape[0] - 1], dtype=np.float64)

    profiles_raw = np.zeros((h, w, k_len), dtype=np.float32)
    profiles_smooth = np.zeros((h, w, k_len), dtype=np.float32)
    in_bounds = np.zeros((h, w, k_len), dtype=bool)

    active = np.flatnonzero(valid.ravel())
    if active.size == 0:
        return profiles_smooth, profiles_raw, in_bounds

    pts_flat = pts.reshape(-1, 3)[active]
    nrm_flat = nrm.reshape(-1, 3)[active]

    # Batch to keep peak RAM tiny on 16 GB machines
    batch_rows = max(1, (128 * 1024) // max(k_len, 1))
    raw_act = np.zeros((active.size, k_len), dtype=np.float32)
    sm_act = np.zeros((active.size, k_len), dtype=np.float32)
    ib_act = np.zeros((active.size, k_len), dtype=bool)

    for start in range(0, active.size, batch_rows):
        end = min(start + batch_rows, active.size)
        # (B, K, 3) absolute xyz
        xyz = pts_flat[start:end, None, :] + nrm_flat[start:end, None, :] * offs[None, :, None]
        rel = xyz - org[None, None, :]
        ok = (
            (rel[..., 0] >= 0.0)
            & (rel[..., 0] <= lim_xyz[0])
            & (rel[..., 1] >= 0.0)
            & (rel[..., 1] <= lim_xyz[1])
            & (rel[..., 2] >= 0.0)
            & (rel[..., 2] <= lim_xyz[2])
        )
        if roi_bounds_xyz is not None:
            lo_r, hi_r = roi_bounds_xyz[0], roi_bounds_xyz[1]
            ok &= (
                (xyz[..., 0] >= lo_r[0])
                & (xyz[..., 0] < hi_r[0])
                & (xyz[..., 1] >= lo_r[1])
                & (xyz[..., 1] < hi_r[1])
                & (xyz[..., 2] >= lo_r[2])
                & (xyz[..., 2] < hi_r[2])
            )
        coords = [
            np.clip(rel[..., 2], 0.0, lim_xyz[2]),
            np.clip(rel[..., 1], 0.0, lim_xyz[1]),
            np.clip(rel[..., 0], 0.0, lim_xyz[0]),
        ]
        vals = ndimage.map_coordinates(vol_zyx, coords, order=1, mode="nearest", prefilter=False).astype(np.float32)
        if smooth_sigma_samples > 0.0:
            vals_sm = ndimage.gaussian_filter1d(vals, sigma=smooth_sigma_samples, axis=1, mode="nearest")
        else:
            vals_sm = vals
        raw_act[start:end] = vals
        sm_act[start:end] = vals_sm
        ib_act[start:end] = ok

    ii, jj = np.unravel_index(active, (h, w))
    profiles_raw[ii, jj] = raw_act
    profiles_smooth[ii, jj] = sm_act
    in_bounds[ii, jj] = ib_act
    return profiles_smooth, profiles_raw, in_bounds
