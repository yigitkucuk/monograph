"""Quantitative surface geometry, CT alignment, and flattened papyrus fiber metrics."""

from __future__ import annotations

import math
from typing import Any

import numpy as np
from scipy import ndimage

from ._standalone_io import TifxyzMesh, compute_isometric_metrics


def render_surface_texture(
    points_xyz: np.ndarray,
    valid: np.ndarray,
    vol_zyx: np.ndarray,
    origin_xyz: np.ndarray,
) -> np.ndarray:
    """Sample flattened 2D CT texture image on the (H, W) surface grid."""
    pts = np.asarray(points_xyz, dtype=np.float64)
    v = np.asarray(valid, dtype=bool) & np.isfinite(pts).all(axis=-1)
    org = np.asarray(origin_xyz, dtype=np.float64)
    lim = np.array([vol_zyx.shape[2] - 1, vol_zyx.shape[1] - 1, vol_zyx.shape[0] - 1], dtype=np.float64)
    rel = pts - org
    ok = v & ((rel >= 0.0) & (rel <= lim)).all(axis=-1)
    out = np.full(pts.shape[:2], np.nan, dtype=np.float32)
    if not ok.any():
        return out
    p = rel[ok]
    vals = ndimage.map_coordinates(vol_zyx, [p[:, 2], p[:, 1], p[:, 0]], order=1, mode="nearest", prefilter=False)
    out[ok] = vals.astype(np.float32)
    return out


def compute_fiber_clarity_metrics(tex: np.ndarray, paper_threshold: float) -> dict[str, float | None]:
    """Measure papyrus fiber texture quality and continuity on a flattened surface image.

    A surface locked onto the papyrus centerline exhibits:
    - High fraction of bright papyrus pixels (`tex > paper_threshold`),
    - High local contrast / directional gradient coherence (crisp fibers),
    - Low dark-hole fragmentation (smooth sheet without air-gap blotches).
    """
    valid = np.isfinite(tex)
    if valid.sum() < 16:
        return {
            "fiber_sobel_mean": None,
            "fiber_laplacian_std": None,
            "fiber_coherence_mean": None,
            "dark_hole_fraction": None,
        }
    # Fill isolated NaNs via nearest for derivative operators, then evaluate strictly on interior valid pixels
    filled = tex.astype(np.float64, copy=True)
    if not valid.all():
        idx = ndimage.distance_transform_edt(~valid, return_distances=False, return_indices=True)
        filled = filled[tuple(idx)]
    interior = ndimage.binary_erosion(valid, iterations=1)
    if not interior.any():
        interior = valid

    gx = ndimage.sobel(filled, axis=1) / 8.0
    gy = ndimage.sobel(filled, axis=0) / 8.0
    grad_mag = np.hypot(gx, gy)
    lap = ndimage.laplace(filled)

    # Structure-tensor directional coherence: (lambda1 - lambda2) / (lambda1 + lambda2 + eps)
    # High coherence = crisp parallel papyrus fibers; low coherence = isotropic CT air noise.
    jxx = ndimage.gaussian_filter(gx * gx, sigma=1.5)
    jyy = ndimage.gaussian_filter(gy * gy, sigma=1.5)
    jxy = ndimage.gaussian_filter(gx * gy, sigma=1.5)
    tr = jxx + jyy
    disc = np.sqrt(np.maximum(0.0, (jxx - jyy) ** 2 + 4.0 * jxy * jxy))
    coherence = np.where(tr > 1e-6, disc / (tr + 1e-6), 0.0)

    on_paper = interior & (tex > paper_threshold)
    return {
        "fiber_sobel_mean": float(np.mean(grad_mag[on_paper])) if on_paper.any() else 0.0,
        "fiber_laplacian_std": float(np.std(lap[interior])),
        "fiber_coherence_mean": float(np.mean(coherence[interior])),
        "dark_hole_fraction": float(np.mean(tex[valid] <= paper_threshold)),
    }


def compute_ridge_hit_rate(
    points_xyz: np.ndarray,
    normals: np.ndarray,
    valid: np.ndarray,
    vol_zyx: np.ndarray,
    origin_xyz: np.ndarray,
    paper_threshold: float,
    step_vox: float = 1.0,
) -> float:
    """Fraction of valid vertices sitting at or within +/-step_vox of a true 1D CT local maximum."""
    pts = np.asarray(points_xyz, dtype=np.float64)
    nrm = np.asarray(normals, dtype=np.float64)
    v = np.asarray(valid, dtype=bool) & np.isfinite(pts).all(axis=-1)
    org = np.asarray(origin_xyz, dtype=np.float64)
    lim = np.array([vol_zyx.shape[2] - 1, vol_zyx.shape[1] - 1, vol_zyx.shape[0] - 1], dtype=np.float64)
    if not v.any():
        return 0.0

    p = pts[v]
    n = nrm[v]
    offs = np.array([-2.0, -1.0, 0.0, 1.0, 2.0], dtype=np.float64) * float(step_vox)
    xyz = p[:, None, :] + n[:, None, :] * offs[None, :, None]
    rel = xyz - org[None, None, :]
    ok = ((rel >= 0.0) & (rel <= lim)).all(axis=-1).all(axis=-1)
    if not ok.any():
        return 0.0
    rel = rel[ok]
    vals = ndimage.map_coordinates(
        vol_zyx,
        [rel[..., 2], rel[..., 1], rel[..., 0]],
        order=1,
        mode="nearest",
        prefilter=False,
    ).astype(np.float64)
    # Vertex sits near a local ridge peak if center is above threshold and within 95% of local 5-pt max
    c = vals[:, 2]
    local_max = vals.max(axis=1)
    hit = (c > paper_threshold) & (c >= 0.92 * local_max)
    return float(hit.mean())


def compute_flipped_triangles(
    points_xyz: np.ndarray,
    ref_xyz: np.ndarray,
    valid: np.ndarray,
) -> tuple[int, int, float]:
    """Count triangles whose normal flips relative to the reference surface."""
    q = np.asarray(points_xyz, dtype=np.float64)
    r = np.asarray(ref_xyz, dtype=np.float64)
    v = np.asarray(valid, dtype=bool)
    if q.shape[0] < 2 or q.shape[1] < 2:
        return 0, 0, 0.0
    qv = v[:-1, :-1] & v[1:, :-1] & v[:-1, 1:] & v[1:, 1:]
    if not qv.any():
        return 0, 0, 0.0
    ii, jj = np.nonzero(qv)

    def tri_norm(arr, a, b, c):
        return np.cross(arr[b[0], b[1]] - arr[a[0], a[1]], arr[c[0], c[1]] - arr[a[0], a[1]])

    flipped = 0
    total = 0
    for a, b, c in (
        ((ii, jj), (ii + 1, jj), (ii, jj + 1)),
        ((ii + 1, jj + 1), (ii, jj + 1), (ii + 1, jj)),
    ):
        nr = tri_norm(r, a, b, c)
        nq = tri_norm(q, a, b, c)
        measurable = np.linalg.norm(nr, axis=-1) > 1e-8
        total += int(measurable.sum())
        if measurable.any():
            dots = np.einsum("ij,ij->i", nq[measurable], nr[measurable])
            flipped += int((dots <= 0.0).sum())
    return flipped, total, float(flipped / max(total, 1))


def evaluate_surface(
    points_xyz: np.ndarray,
    ref_xyz: np.ndarray,
    valid: np.ndarray,
    eligible_mask: np.ndarray,
    normals: np.ndarray,
    vol_zyx: np.ndarray,
    origin_xyz: np.ndarray,
    *,
    voxel_um: float,
    nominal_step_vox: float,
    paper_threshold: float,
    edge_jump_factor: float = 2.0,
) -> dict[str, Any]:
    """Unified apples-to-apples metric bundle across CT alignment, geometry, topology, and fibers."""
    q = np.asarray(points_xyz, dtype=np.float64)
    v = np.asarray(valid, dtype=bool) & np.isfinite(q).all(axis=-1)
    elig = np.asarray(eligible_mask, dtype=bool)
    n_elig = int(elig.sum())
    n_deliv = int((v & elig).sum())
    delivery_rate = float(n_deliv / max(n_elig, 1))

    tex = render_surface_texture(q, v, vol_zyx, origin_xyz)
    tex_vals = tex[v & np.isfinite(tex)]
    ct_mean = float(np.mean(tex_vals)) if tex_vals.size else 0.0
    ct_median = float(np.median(tex_vals)) if tex_vals.size else 0.0
    ct_above_thr = float(np.mean(tex_vals > paper_threshold)) if tex_vals.size else 0.0

    # 4-connected edge lengths
    e0 = np.linalg.norm(q[1:] - q[:-1], axis=-1)[v[1:] & v[:-1]]
    e1 = np.linalg.norm(q[:, 1:] - q[:, :-1], axis=-1)[v[:, 1:] & v[:, :-1]]
    edges = np.concatenate([e0, e1]) if (e0.size + e1.size) > 0 else np.array([], dtype=np.float64)
    jump_thresh_vox = float(edge_jump_factor) * float(nominal_step_vox)
    long_edges = int(np.sum(edges > jump_thresh_vox)) if edges.size else 0
    long_edge_rate = float(long_edges / max(edges.size, 1))
    edge_med_vox = float(np.median(edges)) if edges.size else 0.0
    edge_p95_vox = float(np.percentile(edges, 95)) if edges.size else 0.0
    edge_max_vox = float(np.max(edges)) if edges.size else 0.0

    # Normal displacement smoothness (RMS adjacent normal-shift difference)
    shift = np.einsum("ijk,ijk->ij", q - np.asarray(ref_xyz, dtype=np.float64), normals)
    dh = np.abs(shift[:, 1:] - shift[:, :-1])[v[:, 1:] & v[:, :-1]]
    dv = np.abs(shift[1:, :] - shift[:-1, :])[v[1:, :] & v[:-1, :]]
    d_all = np.concatenate([dh, dv]) if (dh.size + dv.size) > 0 else np.array([0.0], dtype=np.float64)
    normal_step_rms_vox = float(np.sqrt(np.mean(d_all * d_all)))
    normal_step_max_vox = float(np.max(d_all))

    # SDE via shared/tifxyz_utils.py using VC3D scale = [1/step, 1/step]
    scale_val = 1.0 / max(float(nominal_step_vox), 1e-6)
    mesh = TifxyzMesh(
        x=np.where(v, q[..., 0], -1.0).astype(np.float32),
        y=np.where(v, q[..., 1], -1.0).astype(np.float32),
        z=np.where(v, q[..., 2], -1.0).astype(np.float32),
        mask=np.where(v, 255, 0).astype(np.uint8),
        meta={"scale": [scale_val, scale_val], "format": "tifxyz", "type": "seg"},
    )
    iso = compute_isometric_metrics(
        mesh,
        voxel_um=voxel_um,
        uv_step_voxels=nominal_step_vox,
        jump_factor=edge_jump_factor,
    )

    flipped_n, flipped_tot, flipped_rate = compute_flipped_triangles(q, ref_xyz, v)
    ridge_hit = compute_ridge_hit_rate(
        q,
        normals,
        v,
        vol_zyx,
        origin_xyz,
        paper_threshold,
        step_vox=min(1.0, max(0.5, 2.4 / voxel_um)),
    )
    fiber = compute_fiber_clarity_metrics(tex, paper_threshold)

    return {
        "eligible_vertices": n_elig,
        "delivered_vertices": n_deliv,
        "delivery_rate": delivery_rate,
        "paper_threshold": float(paper_threshold),
        "ct_mean": ct_mean,
        "ct_median": ct_median,
        "ct_above_threshold_rate": ct_above_thr,
        "full_domain_paper_coverage": float(delivery_rate * ct_above_thr),
        "ridge_hit_rate": ridge_hit,
        "full_domain_ridge_coverage": float(delivery_rate * ridge_hit),
        "total_edges": int(edges.size),
        "jump_threshold_vox": jump_thresh_vox,
        "jump_threshold_um": jump_thresh_vox * float(voxel_um),
        "long_edges": long_edges,
        "long_edge_rate": long_edge_rate,
        "edge_median_vox": edge_med_vox,
        "edge_p95_vox": edge_p95_vox,
        "edge_max_vox": edge_max_vox,
        "edge_max_um": edge_max_vox * float(voxel_um),
        "normal_step_rms_vox": normal_step_rms_vox,
        "normal_step_max_vox": normal_step_max_vox,
        "sde_median": iso["sde_median"],
        "sde_p95": iso["sde_p95"],
        "sde_auto_median": iso["sde_auto_median"],
        "sde_auto_p95": iso["sde_auto_p95"],
        "degenerate_quads": iso["degenerate_quads"],
        "flipped_triangles": flipped_n,
        "total_triangles": flipped_tot,
        "flipped_triangle_rate": flipped_rate,
        **fiber,
    }
