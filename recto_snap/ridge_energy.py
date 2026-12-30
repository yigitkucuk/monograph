"""Scale-invariant CT papyrus ridge and centerline unary energy volume."""

from __future__ import annotations

import numpy as np

from .config import SnapConfig


def _huber(x: np.ndarray, delta: float) -> np.ndarray:
    """Dimensionless Huber penalty normalized by delta."""
    ax = np.abs(x)
    d = max(float(delta), 1e-6)
    return np.where(ax <= d, 0.5 * (x * x) / (d * d), (ax / d) - 0.5)


def _normalize_surface_pred_profiles(
    surf_profiles: np.ndarray,
    in_bounds: np.ndarray,
) -> np.ndarray:
    """Normalize surface-prediction profiles to [0, 1] probability scale.

    Handles uint8/float [0, 255] OME-Zarr probability volumes, float [0, 1]
    probabilities, and unconstrained real-valued logits cleanly.
    """
    sp = np.asarray(surf_profiles, dtype=np.float64)
    ib = np.asarray(in_bounds, dtype=bool)
    vals = sp[ib & np.isfinite(sp)]
    if vals.size == 0:
        return np.zeros_like(sp)
    vmin = float(np.min(vals))
    vmax = float(np.max(vals))
    if vmin >= -1e-4 and vmax <= 1.0 + 1e-4:
        p = np.clip(sp, 0.0, 1.0)
    elif vmin >= -1e-4 and vmax <= 255.0 + 1e-4:
        p = np.clip(sp / 255.0, 0.0, 1.0)
    else:
        # Signed logits -> logistic sigmoid
        p = 1.0 / (1.0 + np.exp(-np.clip(sp, -20.0, 20.0)))
    return np.where(np.isfinite(p), p, 0.0)


def build_ridge_unary_energy(
    profiles_smooth: np.ndarray,
    in_bounds: np.ndarray,
    offsets_vox: np.ndarray,
    paper_threshold: float,
    cfg: SnapConfig,
    *,
    prior_offset_vox: np.ndarray | None = None,
    lower_bound_vox: np.ndarray | None = None,
    upper_bound_vox: np.ndarray | None = None,
    surface_pred_profiles: np.ndarray | None = None,
    surface_pred_in_bounds: np.ndarray | None = None,
    invalid_cost: float = 1e4,
    oob_cost: float | None = None,
) -> np.ndarray:
    """Build (H, W, K) unary cost volume favoring smooth bright papyrus centerlines.

    Lower cost is better:
      U(i, j, k) = -w_ct * I_norm
                   - w_ridge * max(0, -d2I/dt2)_norm
                   - w_surf_pred * P_surf_norm       (optional when w_surf_pred > 0)
                   + w_air * air_penalty(I <= threshold)
                   + w_prior * huber(t_k - t_prior)

    Hard physical barrier violations (`lower_bound_vox`, `upper_bound_vox`) always
    receive `invalid_cost`. Samples outside CT observation bounds (`~in_bounds`)
    receive `oob_cost` when specified (or a finite unobserved penalty by default
    when `oob_cost is None`, preventing oblique crop boundaries from acting as
    artificial 10^4 walls that bend interior papyrus sheets into dark air).
    """
    prof = np.asarray(profiles_smooth, dtype=np.float64)
    h, w, k_len = prof.shape
    offs = np.asarray(offsets_vox, dtype=np.float64)
    ib = np.asarray(in_bounds, dtype=bool)

    # Normalize CT intensity robustly using paper_threshold and upper quantile of paper voxels
    above = prof[ib & (prof > paper_threshold)]
    if above.size >= 16:
        hi_ref = float(np.percentile(above, 90))
    else:
        hi_ref = float(paper_threshold + 40.0)
    span = max(hi_ref - float(paper_threshold), 15.0)
    i_norm = np.clip((prof - float(paper_threshold)) / span, -2.0, 2.5)

    # Discrete negative second derivative along the normal ray rewards exact ridge peaks
    # rather than flat shoulders or thick-sheet edges.
    d2 = np.zeros_like(prof)
    if k_len >= 3:
        d2[..., 1:-1] = prof[..., 2:] - 2.0 * prof[..., 1:-1] + prof[..., :-2]
    # Scale-normalized negative curvature (positive at bright local maxima)
    dt_s = max(cfg.profile_smooth_samples, 0.75)
    ridge_raw = np.maximum(0.0, -d2 * (dt_s * dt_s)) / span
    ridge_norm = np.clip(ridge_raw, 0.0, 2.5)

    # Smooth air penalty below paper_threshold (plus hard extra penalty at zero-masked CT)
    below = np.maximum(0.0, float(paper_threshold) - prof) / span
    air_pen = np.where(prof <= float(paper_threshold), 1.0 + below, 0.0)
    air_pen = np.where(prof <= 0.5, air_pen + 3.0, air_pen)

    # Gentle Huber tether to initial (or predicted) offset to break ties when adjacent windings touch
    if prior_offset_vox is None:
        diff = offs[None, None, :]
    else:
        diff = offs[None, None, :] - np.asarray(prior_offset_vox, dtype=np.float64)[..., None]
    prior_pen = _huber(diff, cfg.prior_huber_vox)

    unary = (
        -cfg.w_ct * i_norm
        - cfg.w_ridge * ridge_norm
        + cfg.w_air * air_pen
        + cfg.w_prior * prior_pen
    )

    # Optional neural surface-prediction guidance fused seamlessly under the same DP bounds
    if surface_pred_profiles is not None and cfg.w_surf_pred > 0.0:
        sp_ib = ib if surface_pred_in_bounds is None else (ib & np.asarray(surface_pred_in_bounds, dtype=bool))
        p_norm = _normalize_surface_pred_profiles(surface_pred_profiles, sp_ib)
        unary = unary - float(cfg.w_surf_pred) * np.where(sp_ib, p_norm, 0.0)

    # Out-of-volume samples lack CT data: assign a moderate unobserved penalty (> inter-layer air
    # so interior sheets stay inside the volume, but << invalid_cost so oblique volume exits
    # never pull interior bright papyrus rows backward into black air).
    if not ib.all():
        if oob_cost is None:
            unobs = float(cfg.w_air) * 2.2 + float(cfg.w_prior) * prior_pen
        else:
            unobs = float(oob_cost) + float(cfg.w_prior) * prior_pen
        unary = np.where(ib, unary, unobs)

    # Hard physical barrier constraints (focal-caustic curvature box, inter-layer non-crossing)
    barrier_ok = np.ones((h, w, k_len), dtype=bool)
    if lower_bound_vox is not None:
        lo = np.asarray(lower_bound_vox, dtype=np.float64)
        has_lo = np.isfinite(lo)
        barrier_ok &= (~has_lo[..., None]) | (offs[None, None, :] >= lo[..., None] - 1e-9)
    if upper_bound_vox is not None:
        hi = np.asarray(upper_bound_vox, dtype=np.float64)
        has_hi = np.isfinite(hi)
        barrier_ok &= (~has_hi[..., None]) | (offs[None, None, :] <= hi[..., None] + 1e-9)

    unary = np.where(barrier_ok, unary, float(invalid_cost))
    return unary.astype(np.float64)
