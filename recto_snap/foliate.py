"""Simultaneous M-Winding Spectral-Phase Coupled Volumetric Foliation (`ScrollFoliate`).

Given a single initial 3D surface grid (e.g., from `grow_sheet_from_seed` or an
existing winding trace), simultaneously foliates `n_minus` backward wraps and
`n_plus` forward wraps (`M = n_minus + 1 + n_plus` layers) strictly from raw CT:

  1. Curved-Ray Integration: integrates smooth arc-length-parameterized rays
     `gamma_{u,v}(s)` along the smoothed 3D structure-tensor normal field so rays
     stay orthogonal to curved scroll wraps over 5-8 windings (400-800+ um).
  2. Bandpass Autocorrelation / Harmonic Comb Pitch Field `Lambda(u, v)`:
     C99 `bandpass_autocorr_pitch_f32` estimates multi-wrap periodicity over
     `[pitch_min_um, pitch_max_um]`, rejecting internal delamination splits
     (`< Lambda/2`) and interpolating across zero-gap fused contacts via C99 2D
     Lipschitz DP regularization across `(u, v)`.
  3. Alternating Exact Joint M-Layer Ordered-State Foliation DP + 2D Intra-Layer DP:
     C99 `ordered_multilayer_viterbi_f32` globally optimizes `t_0 < t_1 < ... < t_{M-1}`
     subject to hard `s_min <= t_m - t_{m-1} <= s_max` and Huber pitch regularity,
     coupled with per-layer C99 2D Lipschitz DP (`solve_2d_lipschitz_dp`) anchored
     by neighboring wraps `m-1` and `m+1`.
  4. Final Joint M-Layer Fejer-Monotone Alternating Projection:
     Simultaneously certifies 0 jump edges on every wrap, 0 flipped triangles,
     and 0 crossings in BOTH ray arc-length parameter and 3D Euclidean/normal
     separation (backed by Marrow proofs in `proofs/recto_snap_bounds.mw`).
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass, field
from typing import Any

import numpy as np
from scipy import ndimage

from .build_native import (
    bandpass_autocorr_pitch_native,
    is_native_core_available,
    ordered_multilayer_viterbi_native,
)
from .normal_field import compute_smooth_normals, estimate_grid_step, otsu_nonzero_profiles
from .solver import (
    _compute_certified_edge_lipschitz,
    compute_focal_curvature_box,
    project_lipschitz_box_polytope,
    solve_2d_lipschitz_dp,
)
from .tensor_frame import TensorFrameConfig, TensorFrameField


@dataclass(frozen=True)
class FoliateConfig:
    """Scale-invariant physical-um configuration for simultaneous M-winding foliation."""

    voxel_um: float = 2.4

    # Admissible winding pitch range (um) for harmonic-comb autocorrelation.
    # Rejects internal delamination splits < pitch_min_um while spanning real scroll wraps
    # (including PHerc0139 58-180 um and whole-scroll 70-150 um).
    pitch_min_um: float = 48.0
    pitch_max_um: float = 180.0
    # Optional soft pitch hint (um); None = 100% blind automatic pitch estimation.
    pitch_hint_um: float | None = None

    # Inter-layer hard separation bounds (um & fraction of local pitch Lambda).
    # Rejects half-sheet delamination splits while permitting real tightly-pressed wraps
    # (36-58 um) and wide air gaps (up to ~260 um on PHerc0139).
    min_layer_separation_um: float = 26.0
    min_sep_pitch_frac: float = 0.42
    max_adaptive_min_sep_um: float = 34.0
    max_hop_pitch_mult: float = 2.15
    max_hop_um: float = 280.0

    # Ray discretization & curved-ray integration parameters (um).
    ray_step_um: float = 2.4
    curved_ray_step_um: float = 12.0
    ray_smooth_cells: float = 3.5
    max_ray_turn_deg: float = 18.0
    max_total_ray_turn_deg: float = 42.0
    use_curved_rays: bool = True

    # 3D structure tensor & Hessian scales (um).
    tensor_sigma_um: float = 12.0
    tensor_rho_um: float = 36.0
    hessian_sigma_um: float = 11.0

    # Ray unary energy weights (raw CT ONLY).
    w_ct: float = 1.6
    w_ridge: float = 1.0
    w_sheetness: float = 1.15
    w_fiber: float = 0.35
    w_air: float = 4.2

    # Harmonic comb autocorrelation weights & optional v2.0 run-centroid pitch consensus.
    comb_w_h2: float = 0.5
    comb_w_h3: float = 0.25
    comb_w_sub: float = 0.55
    w_run_pitch: float = 0.0
    run_pitch_huber_um: float = 32.0

    # Coupled inter-layer / intra-layer optimization parameters.
    # Sheet-envelope smoothing (`env_smooth_um`) merges internal recto/verso fiber pores
    # inside a single 50-90 um papyrus sheet so pitch autocorrelation, distinct-run skip
    # counting, and air-gap crossing operate at true wrap-to-wrap scale, while sharp
    # full-resolution CT + LoG + 3D Hessian sheetness locks exact wrap centerlines.
    env_smooth_um: float = 11.0
    pitch_env_smooth_um: float = 14.0
    pitch_uv_smooth_cells: float = 1.5
    min_sheet_run_um: float = 24.0
    min_sheet_peak_frac: float = 0.25
    w_env: float = 0.80
    w_pitch: float = 0.90
    pitch_huber_um: float = 42.0
    w_skip: float = 4.5
    skip_margin_um: float = 18.0
    w_no_air: float = 6.5
    min_air_um: float = 14.0
    no_air_pitch_frac: float = 0.95
    w_base_anchor: float = 4.5
    base_anchor_huber_um: float = 12.0
    base_lock_um: float = 36.0
    w_spatial_couple: float = 1.25
    spatial_couple_huber_um: float = 18.0
    w_neighbor_pitch_2d: float = 0.30

    couple_iters: int = 2
    dp_iters: int = 3
    lambda_l1: float = 0.04
    lambda_l2: float = 0.008

    # Certification geometry bounds.
    max_slope: float = 0.95
    max_edge_factor: float = 2.0
    focal_gamma: float = 0.25
    proj_max_iters: int = 60
    proj_tol_vox: float = 1e-4
    isotonic_iters: int = 25

    paper_threshold: float | None = None

    def validate(self) -> None:
        if not (math.isfinite(self.voxel_um) and self.voxel_um > 0.0):
            raise ValueError(f"voxel_um must be positive finite, got {self.voxel_um}")
        if not (math.isfinite(self.pitch_min_um) and self.pitch_min_um > 0.0):
            raise ValueError(f"pitch_min_um must be positive finite, got {self.pitch_min_um}")
        if not (math.isfinite(self.pitch_max_um) and self.pitch_max_um > self.pitch_min_um):
            raise ValueError(f"pitch_max_um ({self.pitch_max_um}) must exceed pitch_min_um ({self.pitch_min_um})")
        if not (math.isfinite(self.min_layer_separation_um) and self.min_layer_separation_um > 0.0):
            raise ValueError(f"min_layer_separation_um must be positive finite, got {self.min_layer_separation_um}")
        if not (0.0 < self.max_total_ray_turn_deg < 80.0):
            raise ValueError(f"max_total_ray_turn_deg must be in (0, 80), got {self.max_total_ray_turn_deg}")
        if self.couple_iters < 1:
            raise ValueError(f"couple_iters must be >= 1, got {self.couple_iters}")
        if not (math.isfinite(self.max_edge_factor) and self.max_edge_factor > 1.0):
            raise ValueError(f"max_edge_factor must be > 1.0, got {self.max_edge_factor}")

    @property
    def dt_vox(self) -> float:
        return float(min(1.0, max(0.5, self.ray_step_um / self.voxel_um)))

    @property
    def profile_smooth_samples(self) -> float:
        sigma_vox = max(0.6, 2.4 / self.voxel_um)
        return sigma_vox / self.dt_vox

    def tensor_config(self) -> TensorFrameConfig:
        return TensorFrameConfig(
            voxel_um=self.voxel_um,
            sigma_um=self.tensor_sigma_um,
            rho_um=self.tensor_rho_um,
            hessian_sigma_um=self.hessian_sigma_um,
        )


@dataclass
class FoliateResult:
    """Output of simultaneous M-winding foliation (`foliate_windings`)."""

    layers_xyz: list[np.ndarray]      # M arrays of shape (H, W, 3) float64
    valids: list[np.ndarray]          # M arrays of shape (H, W) bool
    layer_offsets: list[int]          # e.g. [0, 1, 2, 3, 4, 5] or [-2, -1, 0, 1, 2]
    ray_s_vox: np.ndarray             # (M, H, W) float64 arc-length along curved rays
    normals: list[np.ndarray]         # M arrays of shape (H, W, 3) float64 unit normals
    pitch_field_um: np.ndarray        # (H, W) float64 estimated local winding pitch (um)
    paper_threshold: float
    diagnostics: dict[str, Any] = field(default_factory=dict)


def _huber_f32(x: np.ndarray, delta: float) -> np.ndarray:
    ax = np.abs(x)
    d = np.float32(max(float(delta), 1e-6))
    return np.where(ax <= d, np.float32(0.5) * (x * x) / (d * d), (ax / d) - np.float32(0.5)).astype(np.float32)


def bandpass_autocorr_pitch_f32(
    signals: np.ndarray,
    in_bounds: np.ndarray,
    lag_min: int,
    lag_max: int,
    *,
    w_h2: float = 0.5,
    w_h3: float = 0.25,
    w_sub: float = 0.55,
    use_native: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute harmonic-comb normalized autocorrelation pitch cost over `[lag_min, lag_max]`.

    Uses compiled C99 `bandpass_autocorr_pitch_f32` when available, with an exact
    float32 pure-NumPy fallback matching within `atol <= 1e-5`.
    Returns `(cost_n_lags, best_lag_n)`.
    """
    sig = np.ascontiguousarray(signals, dtype=np.float32)
    ib = np.ascontiguousarray(in_bounds, dtype=bool)
    if sig.ndim != 2 or ib.shape != sig.shape:
        raise ValueError(f"signals and in_bounds must have matching 2D shape (N, K), got {sig.shape} vs {ib.shape}")
    n_rays, k_len = sig.shape
    lmin = max(1, int(lag_min))
    lmax = max(lmin, int(lag_max))
    n_lags = lmax - lmin + 1

    if use_native:
        nat = bandpass_autocorr_pitch_native(sig, ib, lmin, lmax, w_h2=w_h2, w_h3=w_h3, w_sub=w_sub)
        if nat is not None:
            return nat

    # Pure-NumPy exact float32 reference matching C99 kernel arithmetic
    cost_out = np.zeros((n_rays, n_lags), dtype=np.float32)
    best_lag_out = np.full(n_rays, (lmin + lmax) // 2, dtype=np.int32)
    max_d = min(3 * lmax, k_len - 3)
    if max_d < 1 or n_rays == 0:
        return cost_out, best_lag_out

    valid_cnt = ib.sum(axis=1)
    good_ray = valid_cnt >= (lmin + 4)
    if not good_ray.any():
        return cost_out, best_lag_out

    # Mean-center valid samples in float64 then cast to float32 (exact match to C99 double sum -> float mu)
    sums = np.where(ib, sig.astype(np.float64), 0.0).sum(axis=1)
    mu = np.where(good_ray, sums / np.maximum(valid_cnt, 1), 0.0).astype(np.float32)
    x = np.where(ib, sig - mu[:, None], np.float32(0.0)).astype(np.float32)

    # Precompute normalized autocorrelation R(d) for all d = 1..max_d across all rays
    r_arr = np.zeros((n_rays, max_d + 1), dtype=np.float32)
    r_ok = np.zeros((n_rays, max_d + 1), dtype=bool)
    r_arr[:, 0] = np.float32(1.0)
    r_ok[:, 0] = True

    for d in range(1, max_d + 1):
        pair_ok = ib[:, : k_len - d] & ib[:, d:]
        cnt = pair_ok.sum(axis=1)
        a = np.where(pair_ok, x[:, : k_len - d], np.float32(0.0))
        b = np.where(pair_ok, x[:, d:], np.float32(0.0))
        num = np.sum(a * b, axis=1, dtype=np.float32)
        ea = np.sum(a * a, axis=1, dtype=np.float32)
        eb = np.sum(b * b, axis=1, dtype=np.float32)
        prod = ea * eb
        ok_d = good_ray & (cnt >= 4) & (prod > np.float32(1e-12))
        r_arr[:, d] = np.where(ok_d, num / (np.sqrt(np.maximum(prod, np.float32(0.0))) + np.float32(1e-7)), np.float32(0.0))
        r_ok[:, d] = ok_d

    w2_f = np.float32(w_h2)
    w3_f = np.float32(w_h3)
    ws_f = np.float32(w_sub)

    for d in range(lmin, lmax + 1):
        if d > max_d:
            score = np.full(n_rays, np.float32(-1.0), dtype=np.float32)
        else:
            acc = r_arr[:, d].copy()
            w_sum = np.ones(n_rays, dtype=np.float32)
            d2 = 2 * d
            if d2 <= max_d:
                m2 = r_ok[:, d2]
                acc = np.where(m2, acc + w2_f * r_arr[:, d2], acc)
                w_sum = np.where(m2, w_sum + w2_f, w_sum)
            d3 = 3 * d
            if d3 <= max_d:
                m3 = r_ok[:, d3]
                acc = np.where(m3, acc + w3_f * r_arr[:, d3], acc)
                w_sum = np.where(m3, w_sum + w3_f, w_sum)
            sc = acc / w_sum
            dh = d // 2
            if 1 <= dh <= max_d:
                mh = r_ok[:, dh]
                r_half_pos = np.maximum(np.float32(0.0), r_arr[:, dh])
                sc = np.where(mh, sc - ws_f * r_half_pos, sc)
            score = np.where(r_ok[:, d], sc, np.float32(-1.0))
        cost_out[:, d - lmin] = np.where(good_ray, -score, np.float32(0.0))

    best_idx = np.argmin(cost_out, axis=1).astype(np.int32)
    best_lag_out = np.where(good_ray, best_idx + np.int32(lmin), np.int32((lmin + lmax) // 2))
    return cost_out, best_lag_out


def ordered_multilayer_viterbi_f32(
    u_ray: np.ndarray,
    u_layer: np.ndarray,
    valid: np.ndarray,
    pitch_samples: np.ndarray,
    s_min_samples: np.ndarray,
    s_max_samples: np.ndarray,
    *,
    w_pitch: float = 0.90,
    huber_samples: float = 18.0,
    run_start_pref: np.ndarray | None = None,
    run_end_pref: np.ndarray | None = None,
    air_prefix: np.ndarray | None = None,
    w_skip: float = 0.0,
    w_no_air: float = 0.0,
    min_air_samples: float = 0.0,
    no_air_pitch_frac: float = 0.78,
    use_native: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    """Exact joint M-layer ordered-state Viterbi DP along N rays of length K.

    Solves globally optimal `0 <= k_0 < k_1 < ... < k_{M-1} < K` subject to hard
    `s_min_samples[n] <= k_m - k_{m-1} <= s_max_samples[n]` minimizing summed unary
    costs plus Huber pitch deviation, exact parameter-free disjoint-interval skip
    count `w_skip * max(0, run_end_pref[k] - run_start_pref[p])`, and same-sheet
    no-air penalty (rejects recto/verso double peaks inside one un-separated sheet
    while permitting full-pitch fused zero-gap contacts).
    Uses C99 `ordered_multilayer_viterbi_f32` when available, with exact pure-NumPy
    fallback matching within `atol <= 1e-5`.
    """
    ur = np.ascontiguousarray(u_ray, dtype=np.float32)
    ul = np.ascontiguousarray(u_layer, dtype=np.float32)
    v = np.ascontiguousarray(valid, dtype=bool)
    pitch = np.ascontiguousarray(pitch_samples, dtype=np.float32)
    smin = np.ascontiguousarray(s_min_samples, dtype=np.int32)
    smax = np.ascontiguousarray(s_max_samples, dtype=np.int32)
    use_sk = run_start_pref is not None and run_end_pref is not None and w_skip > 0.0
    rsp = np.ascontiguousarray(run_start_pref, dtype=np.float32) if use_sk else None
    rep = np.ascontiguousarray(run_end_pref, dtype=np.float32) if use_sk else None
    ap = None if (air_prefix is None or w_no_air <= 0.0 or min_air_samples <= 0.0) else np.ascontiguousarray(air_prefix, dtype=np.float32)

    n_rays, m_layers, k_len = ul.shape
    if ur.shape != (n_rays, k_len):
        raise ValueError(f"u_ray shape {ur.shape} incompatible with u_layer {ul.shape}")
    if rsp is not None and rep is not None and (rsp.shape != (n_rays, k_len) or rep.shape != (n_rays, k_len)):
        raise ValueError(f"run_start_pref/run_end_pref must have shape ({n_rays}, {k_len})")
    if ap is not None and ap.shape != (n_rays, k_len + 1):
        raise ValueError(f"air_prefix must have shape ({n_rays}, {k_len + 1}), got {ap.shape}")

    if use_native:
        nat = ordered_multilayer_viterbi_native(
            ur,
            ul,
            v,
            pitch,
            smin,
            smax,
            float(w_pitch),
            float(huber_samples),
            run_start_pref=rsp,
            run_end_pref=rep,
            air_prefix=ap,
            w_skip=float(w_skip),
            w_no_air=float(w_no_air),
            min_air_samples=float(min_air_samples),
            no_air_pitch_frac=float(no_air_pitch_frac),
        )
        if nat is not None:
            return nat

    # Exact pure-NumPy float32 reference matching C99 kernel arithmetic
    best_k = np.zeros((n_rays, m_layers), dtype=np.int64)
    min_energy = np.zeros(n_rays, dtype=np.float32)
    if n_rays == 0 or m_layers == 0 or k_len == 0:
        return best_k, min_energy

    hd = np.float32(max(float(huber_samples), 1e-6))
    inv_hd = np.float32(1.0) / hd
    wp = np.float32(w_pitch)
    ws = np.float32(w_skip)
    wna = np.float32(w_no_air)
    ma = np.float32(min_air_samples)
    big = np.float32(1e30)

    smin_eff = np.maximum(1, smin.astype(np.int64))
    if m_layers > 1:
        max_feas = max(1, (k_len - 1) // (m_layers - 1))
        smin_eff = np.minimum(smin_eff, max_feas)
    smax_eff = np.minimum(k_len - 1, np.maximum(smin_eff, smax.astype(np.int64)))
    no_air_max_d = (np.float32(no_air_pitch_frac) * pitch).astype(np.int64)

    d_grid = np.arange(k_len, dtype=np.float32)[None, :]
    diff = d_grid - pitch[:, None]
    ad = np.abs(diff)
    hub = np.where(ad <= hd, np.float32(0.5) * diff * diff * inv_hd * inv_hd, ad * inv_hd - np.float32(0.5))
    pen_table = (wp * hub).astype(np.float32)

    dp_prev = (ur + ul[:, 0, :]).astype(np.float32, copy=True)
    backptr = np.zeros((n_rays, m_layers, k_len), dtype=np.int32)

    smin_g = int(np.min(smin_eff[v])) if v.any() else 1
    smax_g = int(np.max(smax_eff[v])) if v.any() else 1
    k_idx = np.arange(k_len, dtype=np.int64)[None, :]

    for m in range(1, m_layers):
        prev_min = (m - 1) * smin_eff[:, None]
        cur_min = m * smin_eff[:, None]
        best_v = np.full((n_rays, k_len), big, dtype=np.float32)
        best_p = np.zeros((n_rays, k_len), dtype=np.int32)

        for d in range(smax_g, smin_g - 1, -1):
            if d >= k_len:
                continue
            d_ok = (d >= smin_eff) & (d <= smax_eff)
            if not d_ok.any():
                continue
            p_arr = k_idx[:, d:] - d
            feas = d_ok[:, None] & (p_arr >= prev_min) & (k_idx[:, d:] >= cur_min)
            cand = dp_prev[:, : k_len - d] + pen_table[:, d : d + 1]
            if rsp is not None and rep is not None:
                skipped = np.maximum(np.float32(0.0), rep[:, d:] - rsp[:, : k_len - d])
                cand = cand + ws * skipped
            if ap is not None:
                need_air = (d < no_air_max_d)[:, None]
                if need_air.any():
                    air_gap = ap[:, d : k_len] - ap[:, : k_len - d]
                    air_pen = np.where(need_air & (air_gap < ma), wna * (np.float32(1.0) - air_gap / ma), np.float32(0.0))
                    cand = cand + air_pen
            cur = best_v[:, d:]
            better = feas & (cand < cur)
            best_v[:, d:] = np.where(better, cand, cur)
            best_p[:, d:] = np.where(better, p_arr.astype(np.int32), best_p[:, d:])

        dp_cur = np.where(k_idx >= cur_min, ur + ul[:, m, :] + best_v, big).astype(np.float32)
        backptr[:, m, :] = best_p
        dp_prev = dp_cur

    last_min = np.minimum(k_len - 1, (m_layers - 1) * smin_eff)
    masked_end = np.where(k_idx >= last_min[:, None], dp_prev, np.float32(2e30))
    end_k = np.argmin(masked_end, axis=1).astype(np.int64)
    rows = np.arange(n_rays)
    best_k[:, m_layers - 1] = np.where(v, end_k, 0)
    min_energy = np.where(v, dp_prev[rows, end_k], np.float32(0.0))

    for m in range(m_layers - 2, -1, -1):
        prev_k = backptr[rows, m + 1, best_k[:, m + 1]].astype(np.int64)
        best_k[:, m] = np.where(v, prev_k, 0)
    return best_k, min_energy


def estimate_winding_pitch_field(
    ray_signal: np.ndarray,
    in_bounds: np.ndarray,
    valid: np.ndarray,
    dt_vox: float,
    cfg: FoliateConfig,
    *,
    run_pitch_um: float | None = None,
    use_native: bool = True,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict[str, Any]]:
    """Estimate spatially regularized winding pitch field `Lambda(u, v)` (um) from curved rays.

    v2.0: Uses bandpass filtering + positive-only sub-harmonic C99 autocorrelation
    (`bandpass_autocorr_pitch_f32`) + 2D spatial Gaussian pooling of the cost volume
    + bright-sheet run-centroid inter-sheet spacing consensus (`Lambda_runs`) +
    C99 2D Lipschitz DP (`solve_2d_lipschitz_dp`) to reject delamination splits,
    eliminate 1.5x sub-harmonic overshoot, and interpolate over fused zero-gap contacts.
    """
    sig = np.asarray(ray_signal, dtype=np.float32)
    ib = np.asarray(in_bounds, dtype=bool)
    v = np.asarray(valid, dtype=bool)
    h, w, k_len = sig.shape
    dt_um = float(dt_vox) * float(cfg.voxel_um)

    lag_min = max(3, int(round(cfg.pitch_min_um / dt_um)))
    lag_max = max(lag_min + 1, min(k_len - 5, int(round(cfg.pitch_max_um / dt_um))))
    if lag_max <= lag_min:
        fallback_um = float(cfg.pitch_hint_um or (0.5 * (cfg.pitch_min_um + cfg.pitch_max_um)))
        return (
            np.full((h, w), fallback_um, dtype=np.float64),
            np.zeros((h, w, 1), dtype=np.float32),
            np.full((h, w), fallback_um, dtype=np.float64),
            {"lag_min_um": fallback_um, "lag_max_um": fallback_um, "pitch_median_um": fallback_um},
        )

    # Bandpass filter along ray axis: suppresses slow DC illumination drift & high-freq speckle
    sig_low = max(0.7, (0.10 * cfg.pitch_min_um) / dt_um)
    sig_high = max(sig_low * 3.0, (0.55 * cfg.pitch_max_um) / dt_um)
    bp = ndimage.gaussian_filter1d(sig, sigma=sig_low, axis=2, mode="nearest") - ndimage.gaussian_filter1d(
        sig, sigma=sig_high, axis=2, mode="nearest"
    )

    cost_flat, best_lag_flat = bandpass_autocorr_pitch_f32(
        bp.reshape(-1, k_len),
        ib.reshape(-1, k_len),
        lag_min,
        lag_max,
        w_h2=cfg.comb_w_h2,
        w_h3=cfg.comb_w_h3,
        w_sub=cfg.comb_w_sub,
        use_native=use_native,
    )
    n_lags = lag_max - lag_min + 1
    cost_vol = cost_flat.reshape(h, w, n_lags)
    raw_pitch_um = best_lag_flat.reshape(h, w).astype(np.float64) * dt_um

    # 2D spatially pooled cost volume BEFORE 2D Lipschitz DP (boosts SNR on fused contacts
    # while preserving local pitch variation across variable-gap wraps!)
    if h >= 3 and w >= 3 and v.any():
        sigma_pool = max(1.5, 0.08 * float(min(h, w)))
        w_mask = v.astype(np.float32)
        denom = np.maximum(ndimage.gaussian_filter(w_mask, sigma=sigma_pool, mode="nearest"), np.float32(1e-6))
        cost_pooled = np.empty_like(cost_vol)
        for l_idx in range(n_lags):
            cost_pooled[:, :, l_idx] = (
                ndimage.gaussian_filter(cost_vol[:, :, l_idx] * w_mask, sigma=sigma_pool, mode="nearest") / denom
            )
        cost_vol = (np.float32(0.50) * cost_vol + np.float32(0.50) * cost_pooled).astype(np.float32)

    lags_um = (np.arange(lag_min, lag_max + 1, dtype=np.float32) * np.float32(dt_um))[None, None, :]

    # Bright-sheet run-centroid inter-sheet spacing consensus prior (balances variable-gap stacks!)
    if run_pitch_um is not None and math.isfinite(float(run_pitch_um)) and cfg.w_run_pitch > 0.0:
        rp_clamped = float(np.clip(float(run_pitch_um), cfg.pitch_min_um, cfg.pitch_max_um))
        cost_vol = cost_vol + np.float32(cfg.w_run_pitch) * _huber_f32(
            lags_um - np.float32(rp_clamped), float(cfg.run_pitch_huber_um)
        )
    else:
        rp_clamped = None

    # Optional soft pitch hint bias (off by default: pitch_hint_um=None -> 100% blind)
    if cfg.pitch_hint_um is not None:
        cost_vol = cost_vol + np.float32(0.25) * _huber_f32(lags_um - np.float32(cfg.pitch_hint_um), 30.0)

    # Spatially regularize pitch across (u, v) via C99 2D Lipschitz DP (interpolates over fused contacts!)
    dk_pitch = max(1, min(n_lags - 1, int(round(4.5 / max(dt_um, 1e-6)))))
    k_pitch, _ = solve_2d_lipschitz_dp(
        cost_vol.astype(np.float32),
        v,
        dk_max=dk_pitch,
        dt_vox=float(dt_vox),
        lambda_l1=0.06,
        lambda_l2=0.02,
        iters=2,
        use_native=use_native,
    )
    pitch_dp_um = (k_pitch.astype(np.float64) + float(lag_min)) * dt_um

    # Fill invalid cells & apply mild spatial Gaussian smoothing for continuous pitch field Lambda(u, v)
    if v.any() and not v.all():
        idx = ndimage.distance_transform_edt(~v, return_distances=False, return_indices=True)
        pitch_fill = pitch_dp_um[tuple(idx)]
    else:
        pitch_fill = pitch_dp_um
    pitch_smooth_um = np.clip(
        ndimage.gaussian_filter(pitch_fill, sigma=1.5, mode="nearest"),
        cfg.pitch_min_um,
        cfg.pitch_max_um,
    )

    vp = pitch_smooth_um[v] if v.any() else pitch_smooth_um.ravel()
    diag = {
        "lag_min_um": float(lag_min * dt_um),
        "lag_max_um": float(lag_max * dt_um),
        "pitch_median_um": float(np.median(vp)),
        "pitch_p10_um": float(np.percentile(vp, 10)),
        "pitch_p90_um": float(np.percentile(vp, 90)),
        "raw_pitch_median_um": float(np.median(raw_pitch_um[v])) if v.any() else float(np.median(raw_pitch_um)),
        "run_pitch_consensus_um": rp_clamped,
    }
    return pitch_smooth_um, cost_vol, raw_pitch_um, diag


def _integrate_curved_rays(
    pts_init: np.ndarray,
    normals_init: np.ndarray,
    valid: np.ndarray,
    offsets_vox: np.ndarray,
    k_zero: int,
    tf: TensorFrameField,
    cfg: FoliateConfig,
) -> tuple[np.ndarray, np.ndarray]:
    """Integrate smooth arc-length-parameterized curved normal rays `gamma_{u,v}(s)`.

    Returns `(ray_pts, ray_tan)` both of shape `(H, W, K, 3)` float64.
    Rays stay orthogonal to curved scroll wraps while spatially smoothing ray directions
    across `(u, v)` and clamping cumulative turn <= `max_total_ray_turn_deg` so adjacent
    rays remain parallel and non-crossing (Marrow `curved_recenter_cumulative_separation`).
    """
    h, w, _ = pts_init.shape
    k_len = offsets_vox.size
    n0 = normals_init / np.maximum(np.linalg.norm(normals_init, axis=-1, keepdims=True), 1e-12)

    if not cfg.use_curved_rays:
        ray_pts = pts_init[:, :, None, :] + n0[:, :, None, :] * offsets_vox[None, None, :, None]
        ray_tan = np.broadcast_to(n0[:, :, None, :], (h, w, k_len, 3)).copy()
        return ray_pts, ray_tan

    ray_pts = np.empty((h, w, k_len, 3), dtype=np.float64)
    ray_tan = np.empty((h, w, k_len, 3), dtype=np.float64)
    ray_pts[:, :, k_zero, :] = pts_init
    ray_tan[:, :, k_zero, :] = n0

    # Integrate in macro-steps of `macro_step` samples (reduces tensor queries ~5x while RK2-accurate)
    dt = float(offsets_vox[1] - offsets_vox[0]) if k_len >= 2 else 1.0
    macro_samples = max(1, int(round((cfg.curved_ray_step_um / cfg.voxel_um) / max(dt, 1e-6))))
    cos_step = math.cos(math.radians(cfg.max_ray_turn_deg))
    cos_total = math.cos(math.radians(cfg.max_total_ray_turn_deg))

    def _clamp_cone_2d(v_new: np.ndarray, v_ref: np.ndarray, cos_lim: float) -> np.ndarray:
        dot = np.einsum("ijk,ijk->ij", v_new, v_ref)
        bad = dot < cos_lim
        if not bad.any():
            return v_new
        perp = v_new - dot[..., None] * v_ref
        pn = np.linalg.norm(perp, axis=-1, keepdims=True)
        sm = math.sqrt(max(0.0, 1.0 - cos_lim * cos_lim))
        clamped = np.where(pn > 1e-10, cos_lim * v_ref + sm * (perp / np.maximum(pn, 1e-12)), v_ref)
        clamped /= np.maximum(np.linalg.norm(clamped, axis=-1, keepdims=True), 1e-12)
        return np.where(bad[..., None], clamped, v_new)

    def _query_smooth_tangent(pos: np.ndarray, prev_t: np.ndarray) -> np.ndarray:
        q = tf.query_points(pos, ref_normals=prev_t, need_sheetness=False, need_ct=True)
        # Trust tensor normal where CT is non-zero & sheet planarity is crisp; glide smoothly across air gaps
        trust = np.where(
            valid & q.in_bounds & (q.ct_values > 1.0),
            np.clip((q.planarity.astype(np.float64) - 0.12) / 0.48, 0.0, 0.50),
            0.0,
        )
        blended = (1.0 - trust[..., None]) * prev_t + trust[..., None] * q.normals
        blended /= np.maximum(np.linalg.norm(blended, axis=-1, keepdims=True), 1e-12)
        if cfg.ray_smooth_cells > 0.0 and h >= 3 and w >= 3:
            for c in range(3):
                blended[..., c] = ndimage.gaussian_filter(blended[..., c], sigma=cfg.ray_smooth_cells, mode="nearest")
            blended /= np.maximum(np.linalg.norm(blended, axis=-1, keepdims=True), 1e-12)
        blended = _clamp_cone_2d(blended, prev_t, cos_step)
        blended = _clamp_cone_2d(blended, n0, cos_total)
        return blended

    step0 = estimate_grid_step(pts_init, valid)
    eh_v = valid[:, :-1] & valid[:, 1:] if w >= 2 else np.zeros((h, 0), dtype=bool)
    ev_v = valid[:-1, :] & valid[1:, :] if h >= 2 else np.zeros((0, w), dtype=bool)
    qv_v = valid[:-1, :-1] & valid[1:, :-1] & valid[:-1, 1:] & valid[1:, 1:] if (h >= 2 and w >= 2) else np.zeros((0, 0), dtype=bool)
    orient_sign = 1.0
    if qv_v.any():
        tn0 = np.cross(pts_init[1:, :-1] - pts_init[:-1, :-1], pts_init[:-1, 1:] - pts_init[:-1, :-1])
        med_d = float(np.median(np.einsum("ijk,ijk->ij", tn0, n0[:-1, :-1])[qv_v]))
        orient_sign = -1.0 if med_d < 0.0 else 1.0

    eh0 = np.linalg.norm(pts_init[:, 1:] - pts_init[:, :-1], axis=-1) if w >= 2 else np.zeros((h, 0), dtype=np.float64)
    ev0 = np.linalg.norm(pts_init[1:, :] - pts_init[:-1, :], axis=-1) if h >= 2 else np.zeros((0, w), dtype=np.float64)
    eh_lo_lim = np.minimum(0.50 * step0, 0.95 * eh0) if w >= 2 else eh0
    eh_hi_lim = np.maximum(1.50 * step0, 1.05 * eh0) if w >= 2 else eh0
    ev_lo_lim = np.minimum(0.50 * step0, 0.95 * ev0) if h >= 2 else ev0
    ev_hi_lim = np.maximum(1.50 * step0, 1.05 * ev0) if h >= 2 else ev0

    # Only enforce positive orientation on quads that are already non-degenerate at s = 0,
    # so a single creased input border quad can never collapse the whole ray bundle!
    qv_check = qv_v.copy()
    if qv_v.any():
        ref0 = orient_sign * n0[:-1, :-1]
        tn0_a = np.cross(pts_init[1:, :-1] - pts_init[:-1, :-1], pts_init[:-1, 1:] - pts_init[:-1, :-1])
        tn0_b = np.cross(pts_init[:-1, 1:] - pts_init[1:, 1:], pts_init[1:, :-1] - pts_init[1:, 1:])
        qv_check = qv_v & (np.einsum("ijk,ijk->ij", tn0_a, ref0) > 0.0) & (np.einsum("ijk,ijk->ij", tn0_b, ref0) > 0.0)

    def _ray_sheet_ok(p_cand: np.ndarray, t_cand: np.ndarray) -> bool:
        if eh_v.any():
            eh = np.linalg.norm(p_cand[:, 1:] - p_cand[:, :-1], axis=-1)
            if (eh[eh_v] < eh_lo_lim[eh_v]).any() or (eh[eh_v] > eh_hi_lim[eh_v]).any():
                return False
        if ev_v.any():
            ev = np.linalg.norm(p_cand[1:, :] - p_cand[:-1, :], axis=-1)
            if (ev[ev_v] < ev_lo_lim[ev_v]).any() or (ev[ev_v] > ev_hi_lim[ev_v]).any():
                return False
        if qv_check.any():
            ref = orient_sign * t_cand[:-1, :-1]
            tn_a = np.cross(p_cand[1:, :-1] - p_cand[:-1, :-1], p_cand[:-1, 1:] - p_cand[:-1, :-1])
            tn_b = np.cross(p_cand[:-1, 1:] - p_cand[1:, 1:], p_cand[1:, :-1] - p_cand[1:, 1:])
            if (np.einsum("ijk,ijk->ij", tn_a, ref)[qv_check] <= 0.0).any():
                return False
            if (np.einsum("ijk,ijk->ij", tn_b, ref)[qv_check] <= 0.0).any():
                return False
        return True

    # Integrate forward (+1) from k_zero -> K-1 and backward (-1) from k_zero -> 0
    for direction in (1, -1):
        k_cur = k_zero
        p_cur = pts_init.copy()
        t_cur = n0.copy()
        while True:
            k_next = k_cur + direction * macro_samples
            if direction > 0:
                if k_cur >= k_len - 1:
                    break
                k_next = min(k_len - 1, k_next)
            else:
                if k_cur <= 0:
                    break
                k_next = max(0, k_next)

            ds = float(offsets_vox[k_next] - offsets_vox[k_cur])  # signed arc-length step
            t1 = _query_smooth_tangent(p_cur, t_cur)
            p_mid = p_cur + (0.5 * ds) * t1
            t2 = _query_smooth_tangent(p_mid, t1)
            p_next = p_cur + ds * t2

            # Diffeomorphic ray-bundle guard: if curved rays converge/diverge past safe
            # spacing [0.50, 1.50]*step0 or fold a quad, damp tangent variation smoothly.
            # When global mean normal stays positively aligned with the entire sheet
            # (dot(t_mean, n0) > 0.20), parallel damping preserves exact spacing & 0 flips;
            # on >150 deg tight hairpin scroll cores, use local spatial Gaussian damping.
            if valid.any() and not _ray_sheet_ok(p_next, t2):
                t_mean = np.mean(t2[valid], axis=0)
                t_mean /= max(float(np.linalg.norm(t_mean)), 1e-12)
                min_align = float(np.min(np.einsum("ijk,k->ij", n0, t_mean)[valid]))
                if min_align > 0.20:
                    for damp in (0.65, 0.40, 0.20, 0.08, 0.0):
                        t_try = damp * t2 + (1.0 - damp) * t_mean[None, None, :]
                        t_try /= np.maximum(np.linalg.norm(t_try, axis=-1, keepdims=True), 1e-12)
                        p_try = p_cur + ds * t_try
                        if damp == 0.0 or _ray_sheet_ok(p_try, t_try):
                            t2 = t_try
                            p_next = p_try
                            break
                else:
                    for sig_d in (2.5, 5.0, 9.0, 14.0):
                        t_try = np.stack(
                            [ndimage.gaussian_filter(t2[..., c], sigma=sig_d, mode="nearest") for c in range(3)],
                            axis=-1,
                        )
                        t_try /= np.maximum(np.linalg.norm(t_try, axis=-1, keepdims=True), 1e-12)
                        t_try = _clamp_cone_2d(t_try, n0, cos_total)
                        p_try = p_cur + ds * t_try
                        if _ray_sheet_ok(p_try, t_try):
                            t2 = t_try
                            p_next = p_try
                            break

            # Linearly interpolate sub-samples along [k_cur, k_next]
            steps_n = abs(k_next - k_cur)
            for s_i in range(1, steps_n + 1):
                alpha = float(s_i) / float(steps_n)
                kk = k_cur + direction * s_i
                ray_pts[:, :, kk, :] = (1.0 - alpha) * p_cur + alpha * p_next
                t_interp = (1.0 - alpha) * t1 + alpha * t2
                t_interp /= np.maximum(np.linalg.norm(t_interp, axis=-1, keepdims=True), 1e-12)
                ray_tan[:, :, kk, :] = t_interp

            k_cur = k_next
            p_cur = p_next
            t_cur = t2

    return ray_pts, ray_tan


def _eval_curved_ray_positions(
    ray_pts: np.ndarray,
    ray_tan: np.ndarray,
    offsets_vox: np.ndarray,
    s_vals: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Evaluate 3D position `gamma(s)` and unit tangent `gamma'(s)` at continuous `s_vals (H, W)`."""
    h, w, k_len, _ = ray_pts.shape
    dt = float(offsets_vox[1] - offsets_vox[0]) if k_len >= 2 else 1.0
    f_idx = np.clip((s_vals - float(offsets_vox[0])) / max(dt, 1e-12), 0.0, float(k_len - 1))
    i0 = np.clip(np.floor(f_idx).astype(np.int64), 0, k_len - 1)
    i1 = np.minimum(i0 + 1, k_len - 1)
    alpha = (f_idx - i0.astype(np.float64))[..., None]

    ii = np.arange(h)[:, None]
    jj = np.arange(w)[None, :]
    pos = (1.0 - alpha) * ray_pts[ii, jj, i0] + alpha * ray_pts[ii, jj, i1]
    tan = (1.0 - alpha) * ray_tan[ii, jj, i0] + alpha * ray_tan[ii, jj, i1]
    tan /= np.maximum(np.linalg.norm(tan, axis=-1, keepdims=True), 1e-12)
    return pos, tan


def _precheck_foliate_reserved(
    pts_init: np.ndarray,
    valid: np.ndarray,
    tf: TensorFrameField,
    n_plus: int,
    n_minus: int,
    cfg: FoliateConfig,
) -> None:
    """Fail-closed reserved-region z-envelope check before any CT reads."""
    if not tf.enforce_reserved or not valid.any():
        return
    max_hop_vox = max(cfg.max_hop_um, cfg.pitch_max_um * 1.25) / cfg.voxel_um
    margin_vox = (max(n_plus, n_minus) + 1.2) * max_hop_vox + cfg.tensor_config().halo_vox + 8.0
    vpts = pts_init[valid]
    z0_w = max(0, int(math.floor(float(vpts[:, 2].min()) - margin_vox)))
    z1_w = min(
        int(round(tf.origin_xyz[2])) + tf.shape_zyx[0],
        int(math.ceil(float(vpts[:, 2].max()) + margin_vox)),
    )
    if z1_w <= z0_w:
        z1_w = z0_w + 1
    tf.check_z_range_allowed(z0_w, z1_w)


def _joint_multilayer_fejer_certify(
    s_layers: np.ndarray,
    ray_pts: np.ndarray,
    ray_tan: np.ndarray,
    offsets_vox: np.ndarray,
    valids: list[np.ndarray],
    s_min_vox: np.ndarray,
    step_vox: float,
    cfg: FoliateConfig,
    *,
    use_native: bool = True,
) -> tuple[np.ndarray, list[np.ndarray], list[np.ndarray], dict[str, Any]]:
    """Final joint M-layer Fejer-monotone alternating projection certifying:
      - 0 sheet-jump edges on every layer (`||Q_m(u) - Q_m(v)|| <= max_edge_factor * step_vox`),
      - 0 focal-caustic triangle flips on every layer,
      - 0 ray-parameter crossings (`t_{m+1} - t_m >= s_min_vox`),
      - 0 exact 3D Euclidean & normal crossings.
    """
    m_count, h, w = s_layers.shape
    s_cur = s_layers.astype(np.float64, copy=True)
    s_lo_ray = float(offsets_vox[0])
    s_hi_ray = float(offsets_vox[-1])
    nom_lip = cfg.max_slope * step_vox
    edge_ceil = cfg.max_edge_factor * step_vox

    # Precompute smooth parallel baseline anchor s_base[m] = median(s_cur[m]) per layer along
    # the curved rays so certified 3D edge limits are evaluated from a smooth, jump-free surface
    # (instantiating Marrow `orthogonal_normal_edge_bound` + `foliation_multilayer_edge_and_separation_joint`).
    s_base = np.zeros((m_count, h, w), dtype=np.float64)
    q_base: list[np.ndarray] = []
    t_base: list[np.ndarray] = []
    lo_box: list[np.ndarray] = []
    hi_box: list[np.ndarray] = []
    layer_steps: list[float] = []
    lip_h_list: list[np.ndarray] = []
    lip_v_list: list[np.ndarray] = []

    for m in range(m_count):
        med_s = float(np.median(s_cur[m][valids[m]])) if valids[m].any() else 0.0
        s_base[m].fill(np.clip(med_s, s_lo_ray, s_hi_ray))
        qb, tb = _eval_curved_ray_positions(ray_pts, ray_tan, offsets_vox, s_base[m])
        q_base.append(qb)
        t_base.append(tb)
        step_m = estimate_grid_step(qb, valids[m])
        step_cert_m = min(step_vox, step_m) if (math.isfinite(step_m) and step_m > 0.0) else step_vox
        layer_steps.append(step_cert_m)
        # Focal-caustic curvature box relative to smooth parallel base Q_base[m]
        reach_loc = max(24.0, float(np.max(np.abs(s_cur[m][valids[m]] - med_s))) + 8.0) if valids[m].any() else 24.0
        lo_c, hi_c = compute_focal_curvature_box(qb, tb, valids[m], reach_loc, focal_gamma=cfg.focal_gamma)
        lo_box.append(np.maximum(s_lo_ray, s_base[m] + lo_c))
        hi_box.append(np.minimum(s_hi_ray, s_base[m] + hi_c))
        r_loc = np.maximum(np.abs(s_cur[m] - s_base[m]), 1.0)
        lh, lv = _compute_certified_edge_lipschitz(
            qb, tb, valids[m], r_loc, cfg.max_slope * step_cert_m, 0.88 * cfg.max_edge_factor * step_cert_m
        )
        lip_h_list.append(lh)
        lip_v_list.append(lv)

    # Spatially constant separation floor for isotonic projection: makes pairwise isotonic
    # clamping strictly 1-Lipschitz across (u, v) so it NEVER re-introduces long edges!
    if s_min_vox.size and m_count > 1:
        max_feas_sep = 0.90 * (s_hi_ray - s_lo_ray) / float(m_count - 1)
        s_min_const_val = min(float(np.max(s_min_vox)), max(0.5, max_feas_sep))
        s_min_iso = np.full((h, w), s_min_const_val, dtype=np.float64)
    else:
        s_min_iso = s_min_vox

    def _isotonic_sweep(arr: np.ndarray, sep_req: np.ndarray, n_sweeps: int = 3) -> float:
        max_v = 0.0
        for _ in range(n_sweeps):
            for m in range(m_count - 1):
                both = valids[m] & valids[m + 1]
                if not both.any():
                    continue
                sep = arr[m + 1] - arr[m]
                delta = sep_req - sep
                bad = both & (delta > 0.0)
                if bad.any():
                    max_v = max(max_v, float(np.max(delta[bad])))
                    half = np.where(bad, 0.5 * delta, 0.0)
                    arr[m] = np.clip(arr[m] - half, s_lo_ray, s_hi_ray)
                    arr[m + 1] = np.clip(arr[m + 1] + half, s_lo_ray, s_hi_ray)
        return max_v

    # Alternating projection: isotonic inter-layer separation <-> per-layer certified 3D Lipschitz + focal box
    max_cross_viol = 0.0
    max_lip_viol = 0.0
    iters_used = 0
    for it in range(1, max(2, int(cfg.isotonic_iters)) + 1):
        iters_used = it
        max_cross_viol = _isotonic_sweep(s_cur, s_min_vox, n_sweeps=3)

        max_lip_viol = 0.0
        for m in range(m_count):
            d_rel = s_cur[m] - s_base[m]
            d_proj, pdiag = project_lipschitz_box_polytope(
                d_rel,
                valids[m],
                lip_h=lip_h_list[m],
                lip_v=lip_v_list[m],
                lower=lo_box[m] - s_base[m],
                upper=hi_box[m] - s_base[m],
                max_iters=cfg.proj_max_iters,
                tol=cfg.proj_tol_vox,
                prioritize_lipschitz_final=True,
                use_native=use_native,
            )
            s_cur[m] = np.where(valids[m], s_base[m] + d_proj, s_cur[m])
            max_lip_viol = max(max_lip_viol, float(pdiag["max_lipschitz_violation_vox"]))

        if max_cross_viol <= cfg.proj_tol_vox and max_lip_viol <= cfg.proj_tol_vox:
            break

    # Final exact curved-ray 3D edge, flip, and dual-normal separation certification polish:
    # verifies actual float32 3D edge lengths ||Q_m(u)-Q_m(v)|| <= ceil_m, 0 flipped triangles,
    # and strict separation s_{m+1} - s_m >= s_min_vox against BOTH ray tangent and mesh normals!
    for _cert in range(12):
        any_bad = False
        q_eval: list[np.ndarray] = []
        t_eval: list[np.ndarray] = []
        n_eval: list[np.ndarray] = []
        for m in range(m_count):
            qm, tm = _eval_curved_ray_positions(ray_pts, ray_tan, offsets_vox, s_cur[m])
            qm_f = qm.astype(np.float32).astype(np.float64)
            q_eval.append(qm_f)
            t_eval.append(tm)
            nm_m = compute_smooth_normals(qm_f, valids[m], sigma_cells=2.0)
            if valids[m].any() and float(np.median(np.einsum("ijk,ijk->ij", nm_m, tm)[valids[m]])) < 0.0:
                nm_m = -nm_m
            n_eval.append(nm_m)

        for m in range(m_count):
            vm = valids[m]
            qm_f = q_eval[m]
            nm_m = n_eval[m]
            step_m = estimate_grid_step(qm_f, vm)
            step_cert_m = min(step_vox, step_m) if (math.isfinite(step_m) and step_m > 0.0) else step_vox
            ceil_m = 0.88 * cfg.max_edge_factor * step_cert_m
            changed = False

            if w >= 2:
                eh_ok = vm[:, :-1] & vm[:, 1:]
                eh = np.linalg.norm(qm_f[:, 1:] - qm_f[:, :-1], axis=-1)
                bad_h = eh_ok & (eh > ceil_m)
                if bad_h.any():
                    changed = True
                    cur_ds = np.abs(s_cur[m, :, 1:] - s_cur[m, :, :-1])
                    lip_h_list[m] = np.where(bad_h, np.minimum(lip_h_list[m], 0.72 * cur_ds), lip_h_list[m])
            if h >= 2:
                ev_ok = vm[:-1, :] & vm[1:, :]
                ev = np.linalg.norm(qm_f[1:, :] - qm_f[:-1, :], axis=-1)
                bad_v = ev_ok & (ev > ceil_m)
                if bad_v.any():
                    changed = True
                    cur_ds = np.abs(s_cur[m, 1:, :] - s_cur[m, :-1, :])
                    lip_v_list[m] = np.where(bad_v, np.minimum(lip_v_list[m], 0.72 * cur_ds), lip_v_list[m])

            # Check triangle flips against mesh's own smooth normals
            flip_mask = np.zeros((h, w), dtype=bool)
            if h >= 2 and w >= 2:
                qv = vm[:-1, :-1] & vm[1:, :-1] & vm[:-1, 1:] & vm[1:, 1:]
                if qv.any():
                    ii_q, jj_q = np.nonzero(qv)
                    nm_raw = compute_smooth_normals(qm_f, vm, sigma_cells=2.0)
                    nr = nm_raw[ii_q, jj_q]
                    t0 = np.cross(qm_f[ii_q + 1, jj_q] - qm_f[ii_q, jj_q], qm_f[ii_q, jj_q + 1] - qm_f[ii_q, jj_q])
                    t1 = np.cross(qm_f[ii_q, jj_q + 1] - qm_f[ii_q + 1, jj_q + 1], qm_f[ii_q + 1, jj_q] - qm_f[ii_q + 1, jj_q + 1])
                    fq = (np.einsum("ij,ij->i", t0, nr) <= 0.0) | (np.einsum("ij,ij->i", t1, nr) <= 0.0)
                    if fq.any():
                        changed = True
                        bi, bj = ii_q[fq], jj_q[fq]
                        for di in (0, 1):
                            for dj in (0, 1):
                                flip_mask[bi + di, bj + dj] = True

            # Check normal-projected inter-layer crossings against BOTH ray tangent & mesh normals
            cross_mask = np.zeros((h, w), dtype=bool)
            if m + 1 < m_count:
                both = vm & valids[m + 1]
                if both.any():
                    diff3 = q_eval[m + 1] - qm_f
                    bad_n = both & (
                        (np.einsum("ijk,ijk->ij", diff3, nm_m) <= 0.0)
                        | (np.einsum("ijk,ijk->ij", diff3, t_eval[m]) <= 0.0)
                    )
                    if bad_n.any():
                        changed = True
                        cross_mask |= bad_n
            if m > 0:
                both = valids[m - 1] & vm
                if both.any():
                    diff3 = qm_f - q_eval[m - 1]
                    bad_n = both & (
                        (np.einsum("ijk,ijk->ij", diff3, n_eval[m - 1]) <= 0.0)
                        | (np.einsum("ijk,ijk->ij", diff3, t_eval[m - 1]) <= 0.0)
                    )
                    if bad_n.any():
                        changed = True
                        cross_mask |= bad_n

            if flip_mask.any() or cross_mask.any():
                # Order-preserving Gaussian smoothing across offending flips/crossings:
                # because G >= 0 with sum(G) = 1, smoothing preserves s_{m+1} - s_m >= s_min_iso
                # while eliminating local kinks that flip mesh normals or cross wraps!
                fix_m = ndimage.binary_dilation(flip_mask | cross_mask, iterations=2) & vm
                s_sm = ndimage.gaussian_filter(s_cur[m], sigma=1.6, mode="nearest")
                s_cur[m] = np.where(fix_m, 0.25 * s_cur[m] + 0.75 * s_sm, s_cur[m])

            if changed:
                any_bad = True
                d_proj, _ = project_lipschitz_box_polytope(
                    s_cur[m] - s_base[m],
                    vm,
                    lip_h=lip_h_list[m],
                    lip_v=lip_v_list[m],
                    lower=lo_box[m] - s_base[m],
                    upper=hi_box[m] - s_base[m],
                    max_iters=cfg.proj_max_iters,
                    tol=cfg.proj_tol_vox,
                    prioritize_lipschitz_final=True,
                    use_native=use_native,
                )
                s_cur[m] = np.where(vm, s_base[m] + d_proj, s_cur[m])

        sep_v = _isotonic_sweep(s_cur, s_min_iso, n_sweeps=max(4, m_count * 2))
        if not any_bad and sep_v <= 1e-6:
            break

    # Final safety sweep with spatially uniform s_min_iso (preserves Lipschitz & non-crossing simultaneously!)
    _isotonic_sweep(s_cur, s_min_iso, n_sweeps=max(4, m_count * 2))

    # Evaluate final 3D coordinates & surface normals; trim any irreducible focal-caustic singular
    # vertices (e.g. inward offset past center of curvature on >150 deg hairpin scroll cores)
    # so EVERY delivered wrap strictly satisfies 0 crossings, 0 long edges, and 0 flipped triangles!
    caustic_trimmed = 0
    layers_xyz: list[np.ndarray] = []
    layers_nrm: list[np.ndarray] = []
    layers_tan: list[np.ndarray] = []

    def _eval_all_layers() -> tuple[list[np.ndarray], list[np.ndarray], list[np.ndarray]]:
        l_xyz, l_nrm, l_tan = [], [], []
        for m in range(m_count):
            qm, tm = _eval_curved_ray_positions(ray_pts, ray_tan, offsets_vox, s_cur[m])
            qm_f32 = qm.astype(np.float32).astype(np.float64)
            l_xyz.append(qm_f32)
            l_tan.append(tm)
            nm_mesh = compute_smooth_normals(qm_f32, valids[m], sigma_cells=2.0)
            nm = nm_mesh.copy()
            if valids[m].any() and float(np.median(np.einsum("ijk,ijk->ij", nm, tm)[valids[m]])) < 0.0:
                nm = -nm
            l_nrm.append(nm)
        return l_xyz, l_nrm, l_tan

    layers_xyz, layers_nrm, layers_tan = _eval_all_layers()
    for _caustic_pass in range(24):
        trimmed_this_pass = 0
        for m in range(m_count):
            vm = valids[m]
            if not vm.any():
                continue
            qm = layers_xyz[m]
            nm_raw = compute_smooth_normals(qm, vm, sigma_cells=2.0)
            step_m = estimate_grid_step(qm, vm)
            step_cert_m = min(step_vox, step_m) if (math.isfinite(step_m) and step_m > 0.0) else step_vox
            ceil_m = 0.88 * cfg.max_edge_factor * step_cert_m
            drop = np.zeros((h, w), dtype=bool)

            # 1. Irreducible focal-caustic flipped triangles
            if h >= 2 and w >= 2:
                qv = vm[:-1, :-1] & vm[1:, :-1] & vm[:-1, 1:] & vm[1:, 1:]
                if qv.any():
                    ii_q, jj_q = np.nonzero(qv)
                    nr = nm_raw[ii_q, jj_q]
                    t0 = np.cross(qm[ii_q + 1, jj_q] - qm[ii_q, jj_q], qm[ii_q, jj_q + 1] - qm[ii_q, jj_q])
                    t1 = np.cross(qm[ii_q, jj_q + 1] - qm[ii_q + 1, jj_q + 1], qm[ii_q + 1, jj_q] - qm[ii_q + 1, jj_q + 1])
                    fq = (np.einsum("ij,ij->i", t0, nr) <= 0.0) | (np.einsum("ij,ij->i", t1, nr) <= 0.0)
                    if fq.any():
                        bi, bj = ii_q[fq], jj_q[fq]
                        # Drop the vertex of each folded quad with smallest normal alignment to ray tangent
                        for qr, qc in zip(bi, bj):
                            corners = [(int(qr), int(qc)), (int(qr) + 1, int(qc)), (int(qr), int(qc) + 1), (int(qr) + 1, int(qc) + 1)]
                            worst = min(
                                corners,
                                key=lambda rc: float(np.dot(layers_nrm[m][rc[0], rc[1]], layers_tan[m][rc[0], rc[1]])),
                            )
                            drop[worst[0], worst[1]] = True

            # 2. Irreducible long edges (> ceil_m)
            if w >= 2:
                eh_ok = vm[:, :-1] & vm[:, 1:]
                bad_h = eh_ok & (np.linalg.norm(qm[:, 1:] - qm[:, :-1], axis=-1) > ceil_m)
                if bad_h.any():
                    bi, bj = np.nonzero(bad_h)
                    for rr, cc in zip(bi, bj):
                        # Drop the endpoint farther from center of grid
                        d0 = abs(int(rr) - h // 2) + abs(int(cc) - w // 2)
                        d1 = abs(int(rr) - h // 2) + abs(int(cc) + 1 - w // 2)
                        drop[int(rr), int(cc) + (1 if d1 >= d0 else 0)] = True
            if h >= 2:
                ev_ok = vm[:-1, :] & vm[1:, :]
                bad_v = ev_ok & (np.linalg.norm(qm[1:, :] - qm[:-1, :], axis=-1) > ceil_m)
                if bad_v.any():
                    bi, bj = np.nonzero(bad_v)
                    for rr, cc in zip(bi, bj):
                        d0 = abs(int(rr) - h // 2) + abs(int(cc) - w // 2)
                        d1 = abs(int(rr) + 1 - h // 2) + abs(int(cc) - w // 2)
                        drop[int(rr) + (1 if d1 >= d0 else 0), int(cc)] = True

            # 3. Irreducible mesh-normal or ray-normal crossings against adjacent wraps
            if m + 1 < m_count:
                both = vm & valids[m + 1]
                if both.any():
                    diff3 = layers_xyz[m + 1] - qm
                    bad_c = both & (
                        (np.einsum("ijk,ijk->ij", diff3, layers_nrm[m]) <= 0.0)
                        | (np.einsum("ijk,ijk->ij", diff3, layers_tan[m]) <= 0.0)
                    )
                    drop |= bad_c

            drop &= vm
            if drop.any():
                valids[m] = vm & (~drop)
                trimmed_this_pass += int(drop.sum())

        caustic_trimmed += trimmed_this_pass
        if trimmed_this_pass == 0:
            break
        layers_xyz, layers_nrm, layers_tan = _eval_all_layers()

    # Verify ray-parameter, ray-tangent, mesh-normal, AND exact 3D Euclidean separation
    param_crossings = 0
    euclid_crossings = 0
    mesh_normal_crossings = 0
    ray_normal_crossings = 0
    min_param_sep = float("inf")
    min_normal_sep = float("inf")
    min_euclid_sep = float("inf")
    for m in range(m_count - 1):
        both = valids[m] & valids[m + 1]
        if not both.any():
            continue
        p_sep = (s_cur[m + 1] - s_cur[m])[both]
        diff3 = (layers_xyz[m + 1] - layers_xyz[m])[both]
        e_sep = np.linalg.norm(diff3, axis=-1)
        n_sep = np.einsum("ij,ij->i", diff3, layers_nrm[m][both])
        t_sep = np.einsum("ij,ij->i", diff3, layers_tan[m][both])
        param_crossings += int(np.sum(p_sep <= 0.0))
        mesh_normal_crossings += int(np.sum(n_sep <= 0.0))
        ray_normal_crossings += int(np.sum(t_sep <= 0.0))
        euclid_crossings += int(np.sum(e_sep <= 1e-6))
        min_param_sep = min(min_param_sep, float(np.min(p_sep)))
        min_normal_sep = min(min_normal_sep, float(np.min(n_sep)), float(np.min(t_sep)))
        min_euclid_sep = min(min_euclid_sep, float(np.min(e_sep)))
    normal_crossings = max(mesh_normal_crossings, ray_normal_crossings)

    diag = {
        "fejer_iters": int(iters_used),
        "max_cross_viol_vox": float(max_cross_viol),
        "max_lip_viol_vox": float(max_lip_viol),
        "param_crossings": int(param_crossings),
        "normal_crossings": int(normal_crossings),
        "mesh_normal_crossings": int(mesh_normal_crossings),
        "ray_normal_crossings": int(ray_normal_crossings),
        "euclidean_crossings": int(euclid_crossings),
        "caustic_trimmed_vertices": int(caustic_trimmed),
        "min_param_sep_vox": float(min_param_sep) if math.isfinite(min_param_sep) else None,
        "min_param_sep_um": float(min_param_sep * cfg.voxel_um) if math.isfinite(min_param_sep) else None,
        "min_normal_sep_vox": float(min_normal_sep) if math.isfinite(min_normal_sep) else None,
        "min_normal_sep_um": float(min_normal_sep * cfg.voxel_um) if math.isfinite(min_normal_sep) else None,
        "min_3d_sep_vox": float(min_euclid_sep) if math.isfinite(min_euclid_sep) else None,
        "min_3d_sep_um": float(min_euclid_sep * cfg.voxel_um) if math.isfinite(min_euclid_sep) else None,
    }
    return s_cur, layers_xyz, layers_nrm, diag


def foliate_windings(
    init_points_xyz: np.ndarray,
    zarr_client_or_vol: Any,
    origin_xyz: np.ndarray | None = None,
    cfg: FoliateConfig | None = None,
    *,
    n_plus: int = 4,
    n_minus: int = 0,
    valid: np.ndarray | None = None,
    normals: np.ndarray | None = None,
    direction_sign: float = 1.0,
    scroll: str | None = None,
    volume_id: str | None = None,
    level: int = 0,
    z_scale: float | str | None = None,
    z_offset: float | str | None = None,
    z_shape: int | None = None,
    reserved_purpose: str = "recto_snap_foliate",
    max_workers: int = 8,
    tensor_field: TensorFrameField | None = None,
    use_native: bool = True,
) -> FoliateResult:
    """Simultaneously foliate `M = n_minus + 1 + n_plus` coupled papyrus wraps from raw CT.

    ZERO training, ZERO ground-truth target meshes, ZERO ink/prediction leakage.
    Enforces fail-closed level-0-scaled `assert_crop_allowed` before any CT reads on
    eligible Grand Prize scrolls.
    """
    t0 = time.perf_counter()
    cfg = cfg or FoliateConfig()
    cfg.validate()
    if n_plus < 0 or n_minus < 0:
        raise ValueError(f"n_plus and n_minus must be >= 0, got n_plus={n_plus}, n_minus={n_minus}")
    if direction_sign not in (1, -1, 1.0, -1.0):
        raise ValueError(f"direction_sign must be +1 or -1, got {direction_sign}")

    pts = np.asarray(init_points_xyz, dtype=np.float64)
    if pts.ndim != 3 or pts.shape[-1] != 3:
        raise ValueError(f"init_points_xyz must have shape (H, W, 3), got {pts.shape}")
    h, w, _ = pts.shape
    v_mask = (
        np.isfinite(pts).all(axis=-1)
        if valid is None
        else (np.asarray(valid, dtype=bool) & np.isfinite(pts).all(axis=-1))
    )

    if tensor_field is not None:
        tensor_field.assert_reserved_context_matches(
            scroll=scroll,
            volume_id=volume_id,
            level=level,
            z_scale=z_scale,
            z_offset=z_offset,
            z_shape=z_shape,
        )
        tf = tensor_field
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
    _precheck_foliate_reserved(pts, v_mask, tf, int(n_plus), int(n_minus), cfg)

    m_count = int(n_minus) + 1 + int(n_plus)
    m0 = int(n_minus)
    layer_offsets = list(range(-int(n_minus), int(n_plus) + 1))

    if not v_mask.any():
        empty_n = compute_smooth_normals(pts, v_mask, sigma_cells=2.0)
        return FoliateResult(
            layers_xyz=[pts.copy() for _ in range(m_count)],
            valids=[np.zeros((h, w), dtype=bool) for _ in range(m_count)],
            layer_offsets=layer_offsets,
            ray_s_vox=np.zeros((m_count, h, w), dtype=np.float64),
            normals=[empty_n.copy() for _ in range(m_count)],
            pitch_field_um=np.full((h, w), 0.5 * (cfg.pitch_min_um + cfg.pitch_max_um), dtype=np.float64),
            paper_threshold=float(cfg.paper_threshold or 80.0),
            diagnostics={"n_layers": m_count, "delivered": 0, "runtime_s": float(time.perf_counter() - t0)},
        )

    step_vox = estimate_grid_step(pts, v_mask)
    if normals is None:
        n_init = compute_smooth_normals(pts, v_mask, sigma_cells=3.0) * float(np.sign(direction_sign))
    else:
        n_init = np.asarray(normals, dtype=np.float64) * float(np.sign(direction_sign))
    n_init = n_init / np.maximum(np.linalg.norm(n_init, axis=-1, keepdims=True), 1e-12)

    # ------------------------------------------------------------------
    # Stage 1: Curved-Ray Integration & Batched CT / Sheetness / Fiber Sampling
    # ------------------------------------------------------------------
    dt = cfg.dt_vox
    # Use realistic per-wrap ray budget (~0.84 * pitch_max_um per wrap + generous margin)
    # so deep stacks (n_plus=5) reach 200+ um wide gaps without wasting 2x extra depth.
    eff_wrap_um = float(cfg.pitch_hint_um) if cfg.pitch_hint_um is not None else max(140.0, 0.84 * cfg.pitch_max_um)
    s_pos_um = (float(n_plus) + 0.75) * eff_wrap_um + cfg.base_lock_um if n_plus > 0 else cfg.base_lock_um + 40.0
    s_neg_um = (float(n_minus) + 0.75) * eff_wrap_um + cfg.base_lock_um if n_minus > 0 else cfg.base_lock_um + 24.0
    if s_pos_um + s_neg_um < 2.6 * cfg.pitch_max_um:
        if n_plus >= n_minus:
            s_pos_um = max(s_pos_um, 2.6 * cfg.pitch_max_um - s_neg_um)
        else:
            s_neg_um = max(s_neg_um, 2.6 * cfg.pitch_max_um - s_pos_um)

    k_neg = max(4, int(math.ceil((s_neg_um / cfg.voxel_um) / dt)))
    k_pos = max(4, int(math.ceil((s_pos_um / cfg.voxel_um) / dt)))
    offsets = np.arange(-k_neg, k_pos + 1, dtype=np.float64) * dt
    k_zero = int(k_neg)
    k_len = offsets.size

    # Fast single-crop eager TensorFrameField when foliating a compact ROI on either an OME-Zarr
    # volume OR a large dense crop (> eager_max_voxels): with compact uint8/float16 storage &
    # Nyquist downsampling, a 520^3 crop computes J+H in ~2s vs ~90s tiled!
    work_tf = tf
    if tensor_field is None and tf._eager_j6 is None:
        s_lo_v = float(offsets[0])
        s_hi_v = float(offsets[-1])
        vpts = pts[v_mask]
        vnrm = n_init[v_mask]
        cand_pts = np.concatenate(
            [vpts, vpts + s_lo_v * vnrm, vpts + s_hi_v * vnrm],
            axis=0,
        )
        pad_box = float(tf.cfg.halo_vox) + 20.0
        max_world = tf.origin_xyz + np.array(tf.shape_zyx[::-1], dtype=np.float64)
        lo_b = np.maximum(tf.origin_xyz, np.floor(cand_pts.min(axis=0) - pad_box))
        hi_b = np.minimum(max_world, np.ceil(cand_pts.max(axis=0) + pad_box))
        ext_b = np.maximum(0.0, hi_b - lo_b)
        max_eager_cap = (520 * 520 * 520) if tf.cfg.tensor_ds >= 2 else (360 * 360 * 360)
        if float(ext_b[0] * ext_b[1] * ext_b[2]) <= float(max_eager_cap):
            sub_vol, sub_org = tf.read_ct_subvolume(lo_b, hi_b)
            if sub_vol.size > 0:
                sub_cfg = TensorFrameConfig(
                    voxel_um=cfg.voxel_um,
                    sigma_um=cfg.tensor_sigma_um,
                    rho_um=cfg.tensor_rho_um,
                    hessian_sigma_um=cfg.hessian_sigma_um,
                    eager_max_voxels=max_eager_cap,
                )
                work_tf = TensorFrameField(
                    sub_vol,
                    origin_xyz=sub_org,
                    cfg=sub_cfg,
                    use_native=use_native,
                )

    ray_pts, ray_tan = _integrate_curved_rays(pts, n_init, v_mask, offsets, k_zero, work_tf, cfg)

    # Query CT, 3D Hessian sheetness, and fiber orientation along all curved rays in memory-bounded batches
    ct_raw = np.zeros((h, w, k_len), dtype=np.float32)
    sh_raw = np.zeros((h, w, k_len), dtype=np.float32)
    fib_vec = np.zeros((h, w, k_len, 3), dtype=np.float32)
    fib_aniso = np.zeros((h, w, k_len), dtype=np.float32)
    in_b = np.zeros((h, w, k_len), dtype=bool)

    active = np.flatnonzero(v_mask.ravel())
    batch_rows = max(1, (160 * 1024) // max(k_len, 1))
    rp_flat = ray_pts.reshape(-1, k_len, 3)
    rt_flat = ray_tan.reshape(-1, k_len, 3)
    ii_all, jj_all = np.unravel_index(active, (h, w))

    for s0 in range(0, active.size, batch_rows):
        s1 = min(s0 + batch_rows, active.size)
        sel = active[s0:s1]
        q = work_tf.query_points(rp_flat[sel], ref_normals=rt_flat[sel], need_sheetness=True, need_ct=True)
        ii_b, jj_b = ii_all[s0:s1], jj_all[s0:s1]
        ct_raw[ii_b, jj_b] = q.ct_values
        sh_raw[ii_b, jj_b] = q.sheetness
        fib_vec[ii_b, jj_b] = q.t_fiber.astype(np.float32)
        fib_aniso[ii_b, jj_b] = q.fiber_anisotropy
        in_b[ii_b, jj_b] = q.in_bounds

    has_sample = v_mask & in_b.any(axis=-1)
    ct_sm = ndimage.gaussian_filter1d(ct_raw, sigma=cfg.profile_smooth_samples, axis=2, mode="nearest")
    paper_thr = (
        float(cfg.paper_threshold)
        if cfg.paper_threshold is not None
        else otsu_nonzero_profiles(ct_sm[in_b])
    )

    # Normalize CT, 1D negative 2nd-derivative ridge, 3D Hessian sheetness, and fiber continuity
    above = ct_sm[in_b & (ct_sm > paper_thr)]
    hi_ref = float(np.percentile(above, 90)) if above.size >= 16 else float(paper_thr + 40.0)
    span = max(hi_ref - paper_thr, 15.0)
    i_norm = np.clip((ct_sm.astype(np.float64) - paper_thr) / span, -2.0, 2.5)

    d2 = np.zeros_like(ct_sm, dtype=np.float64)
    if k_len >= 3:
        d2[..., 1:-1] = ct_sm[..., 2:].astype(np.float64) - 2.0 * ct_sm[..., 1:-1].astype(np.float64) + ct_sm[..., :-2].astype(np.float64)
    dt_s = max(cfg.profile_smooth_samples, 0.75)
    ridge_1d = np.clip(np.maximum(0.0, -d2 * (dt_s * dt_s)) / span, 0.0, 2.5)

    pos_sh = sh_raw[in_b & (sh_raw > 1e-4)]
    sh_ref = float(np.percentile(pos_sh, 90)) if pos_sh.size >= 16 else 10.0
    sh_norm = np.clip(sh_raw.astype(np.float64) / max(sh_ref, 1e-3), 0.0, 2.5)

    # Fiber continuity relative to base sheet fiber axis at s = 0
    base_fib = fib_vec[:, :, k_zero, :].astype(np.float64)
    base_fib /= np.maximum(np.linalg.norm(base_fib, axis=-1, keepdims=True), 1e-12)
    fib_dot = np.abs(np.einsum("hwkc,hwc->hwk", fib_vec.astype(np.float64), base_fib))
    fib_cont = np.clip(fib_aniso.astype(np.float64) * fib_dot, 0.0, 1.0)

    below = np.maximum(0.0, paper_thr - ct_sm.astype(np.float64)) / span
    air_pen = np.where(ct_sm <= paper_thr, 1.0 + below, 0.0)
    air_pen = np.where(ct_sm <= 0.5, air_pen + 3.0, air_pen)

    u_ray = (
        -cfg.w_ct * i_norm
        - cfg.w_ridge * ridge_1d
        - cfg.w_sheetness * sh_norm
        - cfg.w_fiber * fib_cont
        + cfg.w_air * air_pen
    )
    if not in_b.all():
        u_ray = np.where(in_b, u_ray, cfg.w_air * 2.5)
    # ------------------------------------------------------------------
    # Stage 2: Sheet-Envelope Bandpass Autocorrelation Pitch Field Lambda(u, v)
    # ------------------------------------------------------------------
    # Smooth CT along ray axis at physical half-sheet scale (`env_smooth_um ~ 11 um`)
    # so internal recto/verso fiber layers & micro-pores merge into one macro papyrus
    # sheet pulse while preserving true inter-sheet air gaps (scale-invariant in um!).
    dt_um = dt * cfg.voxel_um
    env_sigma_samp = max(1.0, cfg.env_smooth_um / max(dt_um, 1e-6))
    ct_env = ndimage.gaussian_filter1d(ct_raw, sigma=env_sigma_samp, axis=2, mode="nearest")
    paper_thr_env = (
        float(cfg.paper_threshold)
        if cfg.paper_threshold is not None
        else otsu_nonzero_profiles(ct_env[in_b])
    )
    if cfg.w_env > 0.0:
        env_norm = np.clip((ct_env.astype(np.float64) - paper_thr_env) / span, -2.0, 2.0)
        u_ray = np.where(in_b, u_ray - cfg.w_env * env_norm, u_ray)
    u_ray_f32 = u_ray.astype(np.float32)

    # Build exact parameter-free disjoint-interval run counters (`run_start_pref`, `run_end_pref`),
    # direct bright-sheet run-centroid inter-sheet spacing `Lambda_runs`, AND dark-air prefix
    # (`air_prefix`) from the macro sheet-envelope `ct_env`:
    # For disjoint bright runs [st, en), max(0, run_end_pref[k] - run_start_pref[p]) equals the
    # EXACT count of distinct bright sheet runs lying strictly inside (p, k) — NEVER counting
    # p's own run or k's own run regardless of sheet thickness (50-110 um)!
    close_k = max(1, int(round(6.0 / max(dt_um, 1e-6))))
    min_run_k = max(2, int(round(cfg.min_sheet_run_um / max(dt_um, 1e-6))))
    paper_mask = in_b & (ct_env > paper_thr_env)
    if close_k >= 1:
        paper_closed = ndimage.binary_closing(paper_mask, structure=np.ones((1, 1, 2 * close_k + 1), dtype=bool))
    else:
        paper_closed = paper_mask

    above_env = ct_env[in_b & (ct_env > paper_thr_env)]
    hi_env = float(np.percentile(above_env, 90)) if above_env.size >= 16 else float(paper_thr_env + 35.0)
    span_env = max(hi_env - paper_thr_env, 12.0)
    min_peak_ct = paper_thr_env + cfg.min_sheet_peak_frac * span_env

    start_mark = np.zeros((h, w, k_len), dtype=np.float32)
    end_mark = np.zeros((h, w, k_len), dtype=np.float32)
    run_spacings_um: list[float] = []
    ii_act, jj_act = np.nonzero(has_sample)
    for i_r, j_r in zip(ii_act, jj_act):
        row_m = paper_closed[i_r, j_r]
        if not row_m.any():
            continue
        padded = np.concatenate(([False], row_m, [False]))
        diff_m = np.diff(padded.astype(np.int8))
        starts = np.flatnonzero(diff_m == 1)
        ends = np.flatnonzero(diff_m == -1)
        ct_row = ct_env[i_r, j_r]
        valid_centroids: list[float] = []
        for st, en in zip(starts, ends):
            if (en - st) >= min_run_k and float(np.max(ct_row[st:en])) >= min_peak_ct:
                start_mark[i_r, j_r, st] += 1.0
                if en < k_len:
                    end_mark[i_r, j_r, en] += 1.0
                valid_centroids.append(0.5 * float(st + en) * dt_um)
        for c_idx in range(len(valid_centroids) - 1):
            dc_um = valid_centroids[c_idx + 1] - valid_centroids[c_idx]
            if max(cfg.pitch_min_um, 65.0) <= dc_um <= cfg.pitch_max_um:
                run_spacings_um.append(dc_um)

    run_start_pref = np.cumsum(start_mark, axis=2, dtype=np.float32)
    run_end_pref = np.cumsum(end_mark, axis=2, dtype=np.float32)

    run_pitch_um = (
        float(np.clip(float(np.median(run_spacings_um)), cfg.pitch_min_um, cfg.pitch_max_um))
        if len(run_spacings_um) >= 10
        else None
    )

    air_mask = (in_b & (~paper_closed)).astype(np.float32)
    air_prefix = np.zeros((h, w, k_len + 1), dtype=np.float32)
    np.cumsum(air_mask, axis=2, out=air_prefix[:, :, 1:])

    min_air_samp = max(1.0, float(cfg.min_air_um / max(dt_um, 1e-6)))

    # Estimate multi-wrap pitch on macro sheet-envelope smoothed mildly across (u, v)
    # fused with bright-sheet run-centroid spacing `run_pitch_um` via 2D pooled cost volume.
    pitch_env_samp = max(1.0, cfg.pitch_env_smooth_um / max(dt_um, 1e-6))
    ct_pitch = ndimage.gaussian_filter1d(ct_raw, sigma=pitch_env_samp, axis=2, mode="nearest")
    if cfg.pitch_uv_smooth_cells > 0.0 and h >= 3 and w >= 3:
        ct_pitch = ndimage.gaussian_filter(
            ct_pitch,
            sigma=(cfg.pitch_uv_smooth_cells, cfg.pitch_uv_smooth_cells, 0.0),
            mode="nearest",
        )

    pitch_um, _, _, pitch_diag = estimate_winding_pitch_field(
        ct_pitch.astype(np.float32),
        in_b,
        has_sample,
        dt,
        cfg,
        run_pitch_um=run_pitch_um,
        use_native=use_native,
    )
    pitch_diag["run_pitch_count"] = int(len(run_spacings_um))
    pitch_vox = pitch_um / cfg.voxel_um
    pitch_samples = (pitch_vox / dt).astype(np.float32)

    # Adaptive per-vertex hard separation bounds [s_min, s_max] in ray samples & voxels
    s_min_um_grid = np.maximum(
        cfg.min_layer_separation_um,
        np.minimum(cfg.min_sep_pitch_frac * pitch_um, cfg.max_adaptive_min_sep_um),
    )
    s_min_vox = s_min_um_grid / cfg.voxel_um
    s_max_um_grid = np.maximum(cfg.max_hop_pitch_mult * pitch_um, min(cfg.max_hop_um, cfg.pitch_max_um * 1.35))
    s_min_samp = np.maximum(2, np.ceil(s_min_vox / dt).astype(np.int32))
    s_max_samp = np.maximum(s_min_samp + 2, np.floor((s_max_um_grid / cfg.voxel_um) / dt).astype(np.int32))

    # ------------------------------------------------------------------
    # Stage 3: Alternating Exact Joint M-Layer Ordered DP <-> 2D Intra-Layer C99 DP
    # ------------------------------------------------------------------
    offs_f32 = offsets.astype(np.float32)
    base_huber_vox = max(1.0, cfg.base_anchor_huber_um / cfg.voxel_um)
    base_lock_vox = max(4.0, cfg.base_lock_um / cfg.voxel_um)
    pitch_huber_samp = max(1.0, (cfg.pitch_huber_um / cfg.voxel_um) / dt)
    couple_huber_vox = max(1.0, cfg.spatial_couple_huber_um / cfg.voxel_um)

    # Layer m0 anchor around s = 0 (hard box |s| <= base_lock_vox + smooth Huber tether)
    base_prior = np.float32(cfg.w_base_anchor) * _huber_f32(offs_f32, base_huber_vox)
    base_hard = np.where(np.abs(offs_f32) <= np.float32(base_lock_vox), np.float32(0.0), np.float32(500.0))
    base_u = (base_prior + base_hard).astype(np.float32)

    dk_spatial = max(1, min(k_len - 1, int(math.floor((cfg.max_slope * step_vox) / dt))))
    k_2d: np.ndarray | None = None
    k_ordered = np.zeros((h, w, m_count), dtype=np.int64)

    for c_it in range(cfg.couple_iters):
        # (a) Exact C99 Joint M-Layer Ordered-State Viterbi DP along every ray
        u_layer = np.zeros((h, w, m_count, k_len), dtype=np.float32)
        u_layer[:, :, m0, :] = base_u[None, None, :]
        if k_2d is not None:
            for m in range(m_count):
                target_s = offsets[k_2d[m]].astype(np.float32)
                diff_m = offs_f32[None, None, :] - target_s[:, :, None]
                u_layer[:, :, m, :] += np.float32(cfg.w_spatial_couple) * _huber_f32(diff_m, couple_huber_vox)

        best_k_flat, _ = ordered_multilayer_viterbi_f32(
            u_ray_f32.reshape(-1, k_len),
            u_layer.reshape(-1, m_count, k_len),
            has_sample.ravel(),
            pitch_samples.ravel(),
            s_min_samp.ravel(),
            s_max_samp.ravel(),
            w_pitch=cfg.w_pitch,
            huber_samples=pitch_huber_samp,
            run_start_pref=run_start_pref.reshape(-1, k_len),
            run_end_pref=run_end_pref.reshape(-1, k_len),
            air_prefix=air_prefix.reshape(-1, k_len + 1),
            w_skip=cfg.w_skip,
            w_no_air=cfg.w_no_air,
            min_air_samples=min_air_samp,
            no_air_pitch_frac=cfg.no_air_pitch_frac,
            use_native=use_native,
        )
        k_ordered = best_k_flat.reshape(h, w, m_count)

        # (b) Per-layer C99 2D Lipschitz DP across (u, v) anchored by ordered-DP consensus + neighbor barriers
        k_2d_next = np.transpose(k_ordered, (2, 0, 1)).copy()
        for m in range(m_count):
            valid_km = k_2d_next[m][has_sample]
            if valid_km.size == 0:
                continue
            pad_k = max(12, int(round(0.65 * float(np.median(pitch_samples[has_sample])))))
            k_lo = max(0, int(np.min(valid_km)) - pad_k)
            k_hi = min(k_len, int(np.max(valid_km)) + pad_k + 1)
            offs_win = offs_f32[k_lo:k_hi]
            u_win = u_ray_f32[:, :, k_lo:k_hi].copy()

            if m == m0:
                u_win += base_u[None, None, k_lo:k_hi]
            else:
                # Smooth spatial consensus anchor from ordered DP (large Gaussian smooth removes isolated
                # wrong-sheet pockets so global 2D Lipschitz DP pulls the entire grid onto the majority sheet!)
                s_ord_raw = offsets[k_ordered[:, :, m]].astype(np.float64)
                s_ord_sm = ndimage.gaussian_filter(s_ord_raw, sigma=max(2.0, 0.15 * min(h, w)), mode="nearest").astype(np.float32)
                u_win += np.float32(0.35) * _huber_f32(
                    offs_win[None, None, :] - s_ord_sm[:, :, None],
                    float(cfg.spatial_couple_huber_um / cfg.voxel_um),
                )

            if m > 0:
                s_prev = offsets[k_2d_next[m - 1]].astype(np.float32)
                pred_from_prev = s_prev + pitch_vox.astype(np.float32)
                u_win += np.float32(cfg.w_neighbor_pitch_2d) * _huber_f32(
                    offs_win[None, None, :] - pred_from_prev[:, :, None],
                    float(cfg.pitch_huber_um / cfg.voxel_um),
                )
                lo_bar = s_prev + s_min_vox.astype(np.float32)
                viol_lo = np.maximum(np.float32(0.0), lo_bar[:, :, None] - offs_win[None, None, :])
                u_win += np.float32(25.0) * (viol_lo / np.float32(max(dt, 1e-3)))

            if m + 1 < m_count:
                s_next = offsets[k_2d_next[m + 1]].astype(np.float32)
                pred_from_next = s_next - pitch_vox.astype(np.float32)
                u_win += np.float32(cfg.w_neighbor_pitch_2d) * _huber_f32(
                    offs_win[None, None, :] - pred_from_next[:, :, None],
                    float(cfg.pitch_huber_um / cfg.voxel_um),
                )
                hi_bar = s_next - s_min_vox.astype(np.float32)
                viol_hi = np.maximum(np.float32(0.0), offs_win[None, None, :] - hi_bar[:, :, None])
                u_win += np.float32(25.0) * (viol_hi / np.float32(max(dt, 1e-3)))

            k_win, _ = solve_2d_lipschitz_dp(
                u_win,
                has_sample,
                dk_max=min(dk_spatial, max(1, (k_hi - k_lo) - 1)),
                dt_vox=dt,
                lambda_l1=cfg.lambda_l1,
                lambda_l2=cfg.lambda_l2,
                iters=cfg.dp_iters,
                use_native=use_native,
            )
            k_2d_next[m] = np.where(has_sample, k_win + k_lo, k_2d_next[m])

        k_2d = k_2d_next

    assert k_2d is not None

    # ------------------------------------------------------------------
    # Stage 4: Sub-Voxel Parabolic Crest Refinement + Joint M-Layer Fejer Certification
    # ------------------------------------------------------------------
    comb_sig = ct_sm.astype(np.float64) + 0.25 * span * sh_norm
    s_layers = np.zeros((m_count, h, w), dtype=np.float64)
    valids: list[np.ndarray] = []

    ii_g, jj_g = np.nonzero(has_sample)
    for m in range(m_count):
        km = k_2d[m]
        sm = offsets[km].astype(np.float64, copy=True)
        # Sub-voxel parabolic crest polish (1-step local hill-climb + quadratic peak)
        if k_len >= 3 and ii_g.size > 0:
            kk = km[ii_g, jj_g].copy()
            kl = np.maximum(kk - 1, 0)
            kr = np.minimum(kk + 1, k_len - 1)
            vc = comb_sig[ii_g, jj_g, kk]
            vl = np.where(in_b[ii_g, jj_g, kl], comb_sig[ii_g, jj_g, kl], -1e9)
            vr = np.where(in_b[ii_g, jj_g, kr], comb_sig[ii_g, jj_g, kr], -1e9)
            kk = np.where((vl > vc) & (vl >= vr), kl, np.where((vr > vc) & (vr > vl), kr, kk))
            sm[ii_g, jj_g] = offsets[kk]

            interior = (kk > 0) & (kk < k_len - 1)
            if interior.any():
                ii_i, jj_i, kk_i = ii_g[interior], jj_g[interior], kk[interior]
                ok3 = in_b[ii_i, jj_i, kk_i - 1] & in_b[ii_i, jj_i, kk_i] & in_b[ii_i, jj_i, kk_i + 1]
                ii_i, jj_i, kk_i = ii_i[ok3], jj_i[ok3], kk_i[ok3]
                if ii_i.size > 0:
                    ym = comb_sig[ii_i, jj_i, kk_i - 1]
                    y0 = comb_sig[ii_i, jj_i, kk_i]
                    yp = comb_sig[ii_i, jj_i, kk_i + 1]
                    denom = ym - 2.0 * y0 + yp
                    conc = (denom < -1e-6) & (y0 >= ym) & (y0 >= yp)
                    if conc.any():
                        delta = np.clip(0.5 * (ym[conc] - yp[conc]) / denom[conc], -0.5, 0.5)
                        sm[ii_i[conc], jj_i[conc]] = offsets[kk_i[conc]] + delta * dt

        s_layers[m] = sm
        # Check which vertices stay inside the CT volume along the ray
        k_chk = np.clip(np.round((sm - offsets[0]) / dt).astype(np.int64), 0, k_len - 1)
        vm = has_sample & in_b[np.arange(h)[:, None], np.arange(w)[None, :], k_chk]
        valids.append(vm)

    s_cert, layers_xyz, layers_nrm, fejer_diag = _joint_multilayer_fejer_certify(
        s_layers,
        ray_pts,
        ray_tan,
        offsets,
        valids,
        s_min_vox,
        step_vox,
        cfg,
        use_native=use_native,
    )

    # Measure final per-layer jump edges (relative to each wrap's own nominal grid spacing) & triangle flips
    per_layer_jumps: list[int] = []
    per_layer_flips: list[int] = []
    per_layer_ct: list[float] = []
    per_layer_steps: list[float] = []
    for m in range(m_count):
        qm = layers_xyz[m]
        vm = valids[m]
        step_m = max(step_vox, estimate_grid_step(qm, vm))
        per_layer_steps.append(float(step_m))
        jump_thr_m = cfg.max_edge_factor * step_m
        e0 = np.linalg.norm(qm[1:] - qm[:-1], axis=-1)[vm[1:] & vm[:-1]]
        e1 = np.linalg.norm(qm[:, 1:] - qm[:, :-1], axis=-1)[vm[:, 1:] & vm[:, :-1]]
        edges = np.concatenate([e0, e1]) if (e0.size + e1.size) > 0 else np.array([], dtype=np.float64)
        per_layer_jumps.append(int(np.sum(edges > jump_thr_m)) if edges.size else 0)

        # Triangle orientation check uses mesh's own right-handed smooth normal `cross(du, dv)`
        nm_mesh = compute_smooth_normals(qm, vm, sigma_cells=2.0)
        flips = 0
        if h >= 2 and w >= 2:
            qv = vm[:-1, :-1] & vm[1:, :-1] & vm[:-1, 1:] & vm[1:, 1:]
            if qv.any():
                ii_q, jj_q = np.nonzero(qv)
                nr = nm_mesh[ii_q, jj_q]
                for a, b, c in (
                    ((ii_q, jj_q), (ii_q + 1, jj_q), (ii_q, jj_q + 1)),
                    ((ii_q + 1, jj_q + 1), (ii_q, jj_q + 1), (ii_q + 1, jj_q)),
                ):
                    tn = np.cross(qm[b[0], b[1]] - qm[a[0], a[1]], qm[c[0], c[1]] - qm[a[0], a[1]])
                    flips += int((np.einsum("ij,ij->i", tn, nr) <= 0.0).sum())
        per_layer_flips.append(int(flips))

        ct_m, ib_m = work_tf.sample_ct(qm)
        vals_m = ct_m[vm & ib_m]
        per_layer_ct.append(float(np.mean(vals_m)) if vals_m.size else 0.0)

    jump_thr = cfg.max_edge_factor * step_vox
    elapsed = time.perf_counter() - t0
    diagnostics: dict[str, Any] = {
        "n_layers": int(m_count),
        "n_plus": int(n_plus),
        "n_minus": int(n_minus),
        "layer_offsets": layer_offsets,
        "step_vox": float(step_vox),
        "per_layer_step_vox": per_layer_steps,
        "dt_vox": float(dt),
        "ray_samples": int(k_len),
        "use_curved_rays": bool(cfg.use_curved_rays),
        "native_core_used": bool(use_native and is_native_core_available()),
        "per_layer_long_edges": per_layer_jumps,
        "total_long_edges": int(sum(per_layer_jumps)),
        "per_layer_flipped_triangles": per_layer_flips,
        "total_flipped_triangles": int(sum(per_layer_flips)),
        "per_layer_ct_mean": per_layer_ct,
        "jump_threshold_vox": float(jump_thr),
        "runtime_s": float(elapsed),
        "verified_z_range": [tf.verified_z_min, tf.verified_z_max] if tf.verified_z_min is not None else None,
        "verified_z_range_level0": [tf.verified_z0_min, tf.verified_z0_max] if tf.verified_z0_min is not None else None,
        "level": int(tf.level),
        **pitch_diag,
        **fejer_diag,
    }

    return FoliateResult(
        layers_xyz=layers_xyz,
        valids=valids,
        layer_offsets=layer_offsets,
        ray_s_vox=s_cert,
        normals=layers_nrm,
        pitch_field_um=pitch_um,
        paper_threshold=paper_thr,
        diagnostics=diagnostics,
    )


__all__ = [
    "FoliateConfig",
    "FoliateResult",
    "bandpass_autocorr_pitch_f32",
    "estimate_winding_pitch_field",
    "foliate_windings",
    "ordered_multilayer_viterbi_f32",
]
