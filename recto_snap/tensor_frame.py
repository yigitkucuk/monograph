"""Physical-um 3D Structure Tensor, Hessian Sheetness & Papyrus Fiber-Axis Extractor.

Scale-invariant across 1.13 um ultra-high-res sub-scans, 2.4 um sub-scans
(PHerc0139, PHercParis4), and 7.9-9.4 um whole-scroll scans (PHerc0175A,
PHerc0358, PHerc0125, PHerc0211, PHerc0800, PHerc1447).

Design for CPU speed & bounded RAM:
  - Structure tensor J = G_rho * (grad(G_sigma * I) outer grad(G_sigma * I))
    has 6 symmetric components that are sign-invariant under normal flips.
  - Rather than interpolating unsigned eigenvectors (which cancel across sign
    flips), `TensorFrameField.query_points` trilinearly interpolates the 6
    smooth tensor components and eigendecomposes ONLY the queried points.
  - 3D Hessian H_sigma = sigma^2 * nabla^2(G_sigma * I) is reduced immediately
    to Frangi-style 3D sheetness
        S(x) = max(0, -mu1) * exp(-(mu2^2 + mu3^2) / (2 * mu1^2 + eps))
    (|mu1| >= |mu2| >= |mu3|) via the C99 analytical 3x3 eigensolver (with
    exact pure-NumPy fallback), avoiding storing 6 extra 3D Hessian volumes.
  - Small crops (<= eager_max_voxels) compute eagerly in ~50-200 ms; large
    dense crops and OME-Zarr volumes automatically use an LRU 3D block cache
    with strict fail-closed reserved-region enforcement on eligible scrolls.
"""

from __future__ import annotations

import inspect
import math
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
from .build_native import hessian_sheetness_3d_native
from .normal_field import otsu_nonzero_profiles


def _read_ct_crop_concurrent(
    client: Any,
    z0: int,
    z1: int,
    y0: int,
    y1: int,
    x0: int,
    x1: int,
    *,
    level: int | str = 0,
    max_workers: int = 8,
) -> np.ndarray:
    """Self-contained single-pass concurrent OME-Zarr crop reader (zero duplicate chunk fetches)."""
    if z1 <= z0 or y1 <= y0 or x1 <= x0:
        return client.read_3d_box(z0, z1, y0, y1, x0, x1, level=level)
    nw = max(1, int(max_workers))
    try:
        sig = inspect.signature(client.read_3d_box)
        has_mw = ("max_workers" in sig.parameters) or any(
            p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()
        )
    except (TypeError, ValueError):
        has_mw = False
    if has_mw:
        return client.read_3d_box(z0, z1, y0, y1, x0, x1, level=level, max_workers=nw)

    info = client.level_info(level)
    unit_chunks = (
        info.inner_chunks
        if (getattr(info, "sharded", False) and getattr(info, "inner_chunks", None) is not None)
        else info.chunks
    )
    cz, cy, cx = (int(c) for c in unit_chunks)
    coords = [
        (iz, iy, ix)
        for iz in range(z0 // cz, (z1 - 1) // cz + 1)
        for iy in range(y0 // cy, (y1 - 1) // cy + 1)
        for ix in range(x0 // cx, (x1 - 1) // cx + 1)
    ]
    if len(coords) <= 1 or nw <= 1:
        return client.read_3d_box(z0, z1, y0, y1, x0, x1, level=level)

    dtype = np.dtype(getattr(info, "dtype", np.uint8))
    fill_v = getattr(info, "fill_value", 0)
    out = np.full((z1 - z0, y1 - y0, x1 - x0), 0 if fill_v is None else fill_v, dtype=dtype)

    def _read_tile(idx: tuple[int, int, int]) -> None:
        iz, iy, ix = idx
        za, zb = max(z0, iz * cz), min((iz + 1) * cz, z1)
        ya, yb = max(y0, iy * cy), min((iy + 1) * cy, y1)
        xa, xb = max(x0, ix * cx), min((ix + 1) * cx, x1)
        out[za - z0 : zb - z0, ya - y0 : yb - y0, xa - x0 : xb - x0] = client.read_3d_box(
            za, zb, ya, yb, xa, xb, level=level
        )

    with ThreadPoolExecutor(max_workers=min(nw, len(coords))) as pool:
        list(pool.map(_read_tile, coords))
    return out


@dataclass(frozen=True)
class TensorFrameConfig:
    """Physical-um parameters for 3D structure tensor and Hessian sheetness."""

    voxel_um: float = 8.64
    # Derivative Gaussian scale (um) for gradient in J = G_rho * (grad I outer grad I).
    sigma_um: float = 12.0
    # Outer Gaussian integration scale (um) for J.
    rho_um: float = 32.0
    # 3D Hessian scale (um) for Frangi sheetness S(x).
    hessian_sigma_um: float = 11.0
    # Stability epsilon in Frangi denominator 2 * mu1^2 + eps.
    sheetness_eps: float = 1e-6
    # Lazy 3D block cache settings for large volumes / OME-Zarr.
    # With compact uint8 CT + float16 2x-Nyquist J6 (~4.2 MB/block), up to 512 blocks (~2.1 GB cap;
    # ~1.6 GB typical on 20x20 mm L2 crops) stay warm in RAM with zero cache evictions.
    block_size: int = 96
    max_cached_blocks: int = 512
    eager_max_voxels: int = 200 * 200 * 200
    # Nyquist-safe internal tensor/Hessian downsample factor (auto=2 when sigma_vox >= 2.4;
    # raw CT sampling ALWAYS stays at full 1x native resolution!).
    auto_nyquist_downsample: bool = True
    # Store cached CT as uint8 (when input is uint8) and J6/sheetness as float16 (~2-3x less RAM).
    compact_cache: bool = True

    def validate(self) -> None:
        if not (math.isfinite(self.voxel_um) and self.voxel_um > 0.0):
            raise ValueError(f"voxel_um must be positive finite, got {self.voxel_um}")
        if not (math.isfinite(self.sigma_um) and self.sigma_um > 0.0):
            raise ValueError(f"sigma_um must be positive finite, got {self.sigma_um}")
        if not (math.isfinite(self.rho_um) and self.rho_um > 0.0):
            raise ValueError(f"rho_um must be positive finite, got {self.rho_um}")
        if not (math.isfinite(self.hessian_sigma_um) and self.hessian_sigma_um > 0.0):
            raise ValueError(f"hessian_sigma_um must be positive finite, got {self.hessian_sigma_um}")
        if self.block_size < 16:
            raise ValueError(f"block_size must be >= 16, got {self.block_size}")
        if self.max_cached_blocks < 1:
            raise ValueError(f"max_cached_blocks must be >= 1, got {self.max_cached_blocks}")

    @property
    def sigma_vox(self) -> float:
        """Derivative Gaussian sigma clamped safely in voxels across 1.13-9.36 um."""
        return float(min(4.5, max(0.85, self.sigma_um / self.voxel_um)))

    @property
    def rho_vox(self) -> float:
        """Tensor integration Gaussian rho clamped safely in voxels across 1.13-9.36 um."""
        return float(min(8.0, max(1.3, self.rho_um / self.voxel_um)))

    @property
    def hessian_sigma_vox(self) -> float:
        """Hessian Gaussian sigma clamped safely in voxels across 1.13-9.36 um."""
        return float(min(4.2, max(0.85, self.hessian_sigma_um / self.voxel_um)))

    @property
    def tensor_ds(self) -> int:
        """Nyquist-safe internal downsample stride for J and H (1 for >=5 um, 2 for 2.4 um, 4 for 1.1 um)."""
        if not self.auto_nyquist_downsample:
            return 1
        raw_sig = self.sigma_um / self.voxel_um
        if raw_sig >= 7.5:
            return 4
        if raw_sig >= 2.5:
            return 2
        return 1

    @property
    def halo_vox(self) -> int:
        """Halo padding (voxels) so 3D block boundaries have negligible Gaussian truncation."""
        return int(math.ceil(2.2 * max(self.sigma_vox, self.hessian_sigma_vox) + 2.0 * self.rho_vox)) + 2


@dataclass
class TensorQueryResult:
    """Point-batch query result from `TensorFrameField` (all vectors in xyz order)."""

    normals: np.ndarray           # (..., 3) float64 unit sheet normal n(x)
    t_fiber: np.ndarray           # (..., 3) float64 unit tangent fiber axis t_fiber(x)
    fiber_anisotropy: np.ndarray  # (...,) float32 in [0, 1]
    planarity: np.ndarray         # (...,) float32 in [0, 1]
    sheetness: np.ndarray         # (...,) float32 Frangi 3D sheetness S(x) >= 0
    ct_values: np.ndarray         # (...,) float32 trilinear CT intensity
    in_bounds: np.ndarray         # (...,) bool strictly inside CT volume


@dataclass
class TensorFrameVolume:
    """Dense 3D subvolume tensor frame output (coordinates indexed Z, Y, X; vectors in xyz)."""

    normals: np.ndarray           # (Z, Y, X, 3) float32 unit sheet normal n(x)
    t_fiber: np.ndarray           # (Z, Y, X, 3) float32 unit tangent fiber axis
    fiber_anisotropy: np.ndarray  # (Z, Y, X) float32 in [0, 1]
    planarity: np.ndarray         # (Z, Y, X) float32 in [0, 1]
    sheetness: np.ndarray         # (Z, Y, X) float32 Frangi 3D sheetness S(x) >= 0
    voxel_um: float
    stride: int = 1
    meta: dict[str, Any] = field(default_factory=dict)


def _hessian_sheetness_3d_numpy(
    hxx: np.ndarray,
    hxy: np.ndarray,
    hxz: np.ndarray,
    hyy: np.ndarray,
    hyz: np.ndarray,
    hzz: np.ndarray,
    eps: float = 1e-6,
) -> np.ndarray:
    """Exact pure-NumPy Frangi 3D sheetness matching C99 `hessian_sheetness_3d_f32`."""
    shape = hxx.shape
    a11 = np.asarray(hxx, dtype=np.float64).ravel()
    a12 = np.asarray(hxy, dtype=np.float64).ravel()
    a13 = np.asarray(hxz, dtype=np.float64).ravel()
    a22 = np.asarray(hyy, dtype=np.float64).ravel()
    a23 = np.asarray(hyz, dtype=np.float64).ravel()
    a33 = np.asarray(hzz, dtype=np.float64).ravel()
    n = a11.size
    if n == 0:
        return np.zeros(shape, dtype=np.float32)

    # Analytical Smith (1961) closed-form 3x3 symmetric eigenvalues (fast & vectorized)
    p1 = a12 * a12 + a13 * a13 + a23 * a23
    diag_mask = p1 <= 1e-24

    q = (a11 + a22 + a33) / 3.0
    b11 = a11 - q
    b22 = a22 - q
    b33 = a33 - q
    p2 = b11 * b11 + b22 * b22 + b33 * b33 + 2.0 * p1
    p = np.sqrt(np.maximum(p2 / 6.0, 0.0))
    safe_p = np.where(p > 1e-18, p, 1.0)
    inv_p = 1.0 / safe_p

    c11 = b11 * inv_p
    c12 = a12 * inv_p
    c13 = a13 * inv_p
    c22 = b22 * inv_p
    c23 = a23 * inv_p
    c33 = b33 * inv_p
    det_b = (
        c11 * (c22 * c33 - c23 * c23)
        - c12 * (c12 * c33 - c23 * c13)
        + c13 * (c12 * c23 - c22 * c13)
    )
    r = np.clip(0.5 * det_b, -1.0, 1.0)
    phi = np.arccos(r) / 3.0

    e1_nd = q + 2.0 * p * np.cos(phi)
    e3_nd = q + 2.0 * p * np.cos(phi + (2.0 * math.pi / 3.0))
    e2_nd = 3.0 * q - e1_nd - e3_nd

    zero_p = p <= 1e-18
    e1 = np.where(diag_mask, a11, np.where(zero_p, q, e1_nd))
    e2 = np.where(diag_mask, a22, np.where(zero_p, q, e2_nd))
    e3 = np.where(diag_mask, a33, np.where(zero_p, q, e3_nd))

    # Order eigenvalues by descending magnitude: |mu1| >= |mu2| >= |mu3|
    eigs = np.stack([e1, e2, e3], axis=-1)
    order = np.argsort(-np.abs(eigs), axis=-1)
    rows = np.arange(n)[:, None]
    eigs_sorted = eigs[rows, order]
    mu1 = eigs_sorted[:, 0]
    mu2 = eigs_sorted[:, 1]
    mu3 = eigs_sorted[:, 2]

    num = mu2 * mu2 + mu3 * mu3
    den = 2.0 * mu1 * mu1 + float(eps)
    s = np.where(mu1 < 0.0, (-mu1) * np.exp(-num / den), 0.0)
    return s.astype(np.float32).reshape(shape)


def compute_hessian_sheetness_from_components(
    hxx: np.ndarray,
    hxy: np.ndarray,
    hxz: np.ndarray,
    hyy: np.ndarray,
    hyz: np.ndarray,
    hzz: np.ndarray,
    *,
    eps: float = 1e-6,
    use_native: bool = True,
) -> np.ndarray:
    """Compute Frangi 3D sheetness S(x) = max(0, -mu1) * exp(-(mu2^2 + mu3^2)/(2*mu1^2 + eps))."""
    if use_native:
        out = hessian_sheetness_3d_native(hxx, hxy, hxz, hyy, hyz, hzz, eps=float(eps))
        if out is not None:
            return out
    return _hessian_sheetness_3d_numpy(hxx, hxy, hxz, hyy, hyz, hzz, eps=float(eps))


def _downsample_box_zyx(vol_f: np.ndarray, ds: int) -> np.ndarray:
    """Anti-aliased box-average downsampling by integer factor `ds` (with edge padding if needed)."""
    if ds <= 1:
        return vol_f
    nz, ny, nx = vol_f.shape
    pz = (ds - (nz % ds)) % ds
    py = (ds - (ny % ds)) % ds
    px = (ds - (nx % ds)) % ds
    if pz or py or px:
        vol_f = np.pad(vol_f, ((0, pz), (0, py), (0, px)), mode="edge")
    nz2, ny2, nx2 = vol_f.shape
    return vol_f.reshape(nz2 // ds, ds, ny2 // ds, ds, nx2 // ds, ds).mean(axis=(1, 3, 5)).astype(np.float32)


def _ds2_box_f32(arr: np.ndarray) -> np.ndarray:
    """Fast 2x2x2 box average in float32 (even-trimmed; zero 6D reshape overhead)."""
    z2 = (arr.shape[0] // 2) * 2
    y2 = (arr.shape[1] // 2) * 2
    x2 = (arr.shape[2] // 2) * 2
    a = arr[:z2, :y2, :x2]
    b = a[0::2] + a[1::2]
    c = b[:, 0::2] + b[:, 1::2]
    return (c[:, :, 0::2] + c[:, :, 1::2]) * np.float32(0.125)


def _compute_j6_and_sheetness_scaled(
    vol_zyx: np.ndarray,
    cfg: TensorFrameConfig,
    *,
    ds: int = 1,
    compute_sheetness: bool = True,
    use_native: bool = True,
    core_slice: tuple[int, int, int, int, int, int] | None = None,
    allow_j_ds2: bool = False,
) -> tuple[np.ndarray, np.ndarray | None, int]:
    """Compute structure tensor J6 (6, Z', Y', X') + sheetness S (core or full).

    Returns `(j6, sheetness, j_extra_ds)` where `j_extra_ds` is 2 when `allow_j_ds2`
    is True and `rho / ds >= 2.2` (Nyquist-exact 2x downsampling of outer products
    before `G_rho`, saving 8x RAM and 6x compute on `J`), else 1.
    When `core_slice=(sz0, sz1, sy0, sy1, sx0, sx1)` is provided (in `ds`-grid coords
    when `ds == 1`), Hessian & Frangi sheetness are evaluated ONLY on the core region!
    """
    vol_f = np.asarray(vol_zyx, dtype=np.float32)
    ds_i = max(1, int(ds))
    if ds_i > 1 and min(vol_f.shape) >= 4 * ds_i:
        vol_work = _downsample_box_zyx(vol_f, ds_i)
        sig = max(0.75, cfg.sigma_vox / float(ds_i))
        rho = max(1.0, cfg.rho_vox / float(ds_i))
        hs = max(0.75, cfg.hessian_sigma_vox / float(ds_i))
    else:
        ds_i = 1
        vol_work = vol_f
        sig = cfg.sigma_vox
        rho = cfg.rho_vox
        hs = cfg.hessian_sigma_vox

    half = np.float32(0.5)
    two = np.float32(2.0)
    tr = 2.6

    # Single separable 3D Gaussian smoothing + fast float32 central-difference gradients
    sm = ndimage.gaussian_filter(vol_work, sigma=sig, mode="nearest", truncate=tr)
    gz = np.empty_like(sm)
    gz[1:-1] = (sm[2:] - sm[:-2]) * half
    gz[0] = sm[1] - sm[0]
    gz[-1] = sm[-1] - sm[-2]

    gy = np.empty_like(sm)
    gy[:, 1:-1] = (sm[:, 2:] - sm[:, :-2]) * half
    gy[:, 0] = sm[:, 1] - sm[:, 0]
    gy[:, -1] = sm[:, -1] - sm[:, -2]

    gx = np.empty_like(sm)
    gx[:, :, 1:-1] = (sm[:, :, 2:] - sm[:, :, :-2]) * half
    gx[:, :, 0] = sm[:, :, 1] - sm[:, :, 0]
    gx[:, :, -1] = sm[:, :, -1] - sm[:, :, -2]

    j_extra = 2 if (allow_j_ds2 and rho >= 2.2 and min(sm.shape) >= 8) else 1
    if j_extra == 2:
        rj = rho * 0.5
        j6 = np.empty((6, sm.shape[0] // 2, sm.shape[1] // 2, sm.shape[2] // 2), dtype=np.float32)
        ndimage.gaussian_filter(_ds2_box_f32(gx * gx), sigma=rj, mode="nearest", truncate=tr, output=j6[0])
        ndimage.gaussian_filter(_ds2_box_f32(gx * gy), sigma=rj, mode="nearest", truncate=tr, output=j6[1])
        ndimage.gaussian_filter(_ds2_box_f32(gx * gz), sigma=rj, mode="nearest", truncate=tr, output=j6[2])
        ndimage.gaussian_filter(_ds2_box_f32(gy * gy), sigma=rj, mode="nearest", truncate=tr, output=j6[3])
        ndimage.gaussian_filter(_ds2_box_f32(gy * gz), sigma=rj, mode="nearest", truncate=tr, output=j6[4])
        ndimage.gaussian_filter(_ds2_box_f32(gz * gz), sigma=rj, mode="nearest", truncate=tr, output=j6[5])
    else:
        j6 = np.empty((6,) + sm.shape, dtype=np.float32)
        ndimage.gaussian_filter(gx * gx, sigma=rho, mode="nearest", truncate=tr, output=j6[0])
        ndimage.gaussian_filter(gx * gy, sigma=rho, mode="nearest", truncate=tr, output=j6[1])
        ndimage.gaussian_filter(gx * gz, sigma=rho, mode="nearest", truncate=tr, output=j6[2])
        ndimage.gaussian_filter(gy * gy, sigma=rho, mode="nearest", truncate=tr, output=j6[3])
        ndimage.gaussian_filter(gy * gz, sigma=rho, mode="nearest", truncate=tr, output=j6[4])
        ndimage.gaussian_filter(gz * gz, sigma=rho, mode="nearest", truncate=tr, output=j6[5])

    if not compute_sheetness:
        return j6, None, j_extra

    hs2 = np.float32(hs * hs)
    half_hs2 = np.float32(0.5 * hs * hs)
    nz_w, ny_w, nx_w = sm.shape

    if abs(hs - sig) <= 0.25:
        sm_h = sm
        gx_h, gy_h = gx, gy
    else:
        sm_h = ndimage.gaussian_filter(vol_work, sigma=hs, mode="nearest", truncate=tr)
        gx_h = np.empty_like(sm_h)
        gx_h[:, :, 1:-1] = (sm_h[:, :, 2:] - sm_h[:, :, :-2]) * half
        gx_h[:, :, 0] = sm_h[:, :, 1] - sm_h[:, :, 0]
        gx_h[:, :, -1] = sm_h[:, :, -1] - sm_h[:, :, -2]
        gy_h = np.empty_like(sm_h)
        gy_h[:, 1:-1] = (sm_h[:, 2:] - sm_h[:, :-2]) * half
        gy_h[:, 0] = sm_h[:, 1] - sm_h[:, 0]
        gy_h[:, -1] = sm_h[:, -1] - sm_h[:, -2]

    if core_slice is not None:
        cz0, cz1, cy0, cy1, cx0, cx1 = core_slice
        cz0 = max(0, min(cz0, nz_w))
        cz1 = max(cz0, min(cz1, nz_w))
        cy0 = max(0, min(cy0, ny_w))
        cy1 = max(cy0, min(cy1, ny_w))
        cx0 = max(0, min(cx0, nx_w))
        cx1 = max(cx0, min(cx1, nx_w))
        # Pad by 1 voxel using edge clamping so central differences work on exact core bounds
        zi = np.arange(cz0, cz1)
        yi = np.arange(cy0, cy1)
        xi = np.arange(cx0, cx1)
        zm = np.maximum(zi - 1, 0)
        zp = np.minimum(zi + 1, nz_w - 1)
        ym = np.maximum(yi - 1, 0)
        yp = np.minimum(yi + 1, ny_w - 1)
        xm = np.maximum(xi - 1, 0)
        xp = np.minimum(xi + 1, nx_w - 1)
        sm_c = sm_h[cz0:cz1, cy0:cy1, cx0:cx1]
        hxx = (sm_h[cz0:cz1, cy0:cy1, :][:, :, xp] - two * sm_c + sm_h[cz0:cz1, cy0:cy1, :][:, :, xm]) * hs2
        hyy = (sm_h[cz0:cz1, :, cx0:cx1][:, yp, :] - two * sm_c + sm_h[cz0:cz1, :, cx0:cx1][:, ym, :]) * hs2
        hzz = (sm_h[zp, cy0:cy1, cx0:cx1] - two * sm_c + sm_h[zm, cy0:cy1, cx0:cx1]) * hs2
        hxy = (gx_h[cz0:cz1, :, cx0:cx1][:, yp, :] - gx_h[cz0:cz1, :, cx0:cx1][:, ym, :]) * half_hs2
        hxz = (gx_h[zp, cy0:cy1, cx0:cx1] - gx_h[zm, cy0:cy1, cx0:cx1]) * half_hs2
        hyz = (gy_h[zp, cy0:cy1, cx0:cx1] - gy_h[zm, cy0:cy1, cx0:cx1]) * half_hs2
    else:
        hxx = np.empty_like(sm_h)
        hxx[:, :, 1:-1] = (sm_h[:, :, 2:] - two * sm_h[:, :, 1:-1] + sm_h[:, :, :-2]) * hs2
        hxx[:, :, 0] = hxx[:, :, 1]
        hxx[:, :, -1] = hxx[:, :, -2]

        hyy = np.empty_like(sm_h)
        hyy[:, 1:-1, :] = (sm_h[:, 2:, :] - two * sm_h[:, 1:-1, :] + sm_h[:, :-2, :]) * hs2
        hyy[:, 0, :] = hyy[:, 1, :]
        hyy[:, -1, :] = hyy[:, -2, :]

        hzz = np.empty_like(sm_h)
        hzz[1:-1, :, :] = (sm_h[2:, :, :] - two * sm_h[1:-1, :, :] + sm_h[:-2, :, :]) * hs2
        hzz[0, :, :] = hzz[1, :, :]
        hzz[-1, :, :] = hzz[-2, :, :]

        hxy = np.empty_like(sm_h)
        hxy[:, 1:-1, :] = (gx_h[:, 2:, :] - gx_h[:, :-2, :]) * half_hs2
        hxy[:, 0, :] = hxy[:, 1, :]
        hxy[:, -1, :] = hxy[:, -2, :]

        hxz = np.empty_like(sm_h)
        hxz[1:-1, :, :] = (gx_h[2:, :, :] - gx_h[:-2, :, :]) * half_hs2
        hxz[0, :, :] = hxz[1, :, :]
        hxz[-1, :, :] = hxz[-2, :, :]

        hyz = np.empty_like(sm_h)
        hyz[1:-1, :, :] = (gy_h[2:, :, :] - gy_h[:-2, :, :]) * half_hs2
        hyz[0, :, :] = hyz[1, :, :]
        hyz[-1, :, :] = hyz[-2, :, :]

    sheetness = compute_hessian_sheetness_from_components(
        hxx, hxy, hxz, hyy, hyz, hzz, eps=cfg.sheetness_eps, use_native=use_native
    )
    return j6, sheetness, j_extra


def _compute_j6_and_sheetness_block(
    vol_zyx: np.ndarray,
    cfg: TensorFrameConfig,
    *,
    compute_sheetness: bool = True,
    use_native: bool = True,
) -> tuple[np.ndarray, np.ndarray | None]:
    """Compute full-resolution (6, Z, Y, X) float32 structure tensor J + sheetness S."""
    j6, sh, _ = _compute_j6_and_sheetness_scaled(
        vol_zyx, cfg, ds=1, compute_sheetness=compute_sheetness, use_native=use_native, allow_j_ds2=False
    )
    return j6, sh


def eigendecompose_structure_tensor_batch(
    j6: np.ndarray,
    *,
    ref_normals: np.ndarray | None = None,
    ref_t_fiber: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Eigendecompose a batch of symmetric 3x3 structure tensors stored as (..., 6) xyz components.

    Returns:
      normals:          (..., 3) float64 unit sheet normal (largest eigenvalue eigenvector)
      t_fiber:          (..., 3) float64 unit tangent fiber axis (smallest eigenvalue eigenvector)
      fiber_anisotropy: (...,) float32 in [0, 1], (lam1 - lam0) / (lam1 + lam0 + eps)
      planarity:        (...,) float32 in [0, 1], (lam2 - lam1) / (lam2 + eps)
      eigenvalues:      (..., 3) float32 ascending (lam0 <= lam1 <= lam2)
    """
    arr = np.asarray(j6, dtype=np.float64)
    lead_shape = arr.shape[:-1]
    n = int(np.prod(lead_shape)) if lead_shape else 1
    flat = arr.reshape(n, 6)
    if n == 0:
        return (
            np.zeros(lead_shape + (3,), dtype=np.float64),
            np.zeros(lead_shape + (3,), dtype=np.float64),
            np.zeros(lead_shape, dtype=np.float32),
            np.zeros(lead_shape, dtype=np.float32),
            np.zeros(lead_shape + (3,), dtype=np.float32),
        )

    mat = np.empty((n, 3, 3), dtype=np.float64)
    mat[:, 0, 0] = flat[:, 0]
    mat[:, 0, 1] = mat[:, 1, 0] = flat[:, 1]
    mat[:, 0, 2] = mat[:, 2, 0] = flat[:, 2]
    mat[:, 1, 1] = flat[:, 3]
    mat[:, 1, 2] = mat[:, 2, 1] = flat[:, 4]
    mat[:, 2, 2] = flat[:, 5]

    # Guard any non-finite rows
    bad = ~np.isfinite(mat).all(axis=(1, 2))
    if bad.any():
        mat[bad] = np.eye(3, dtype=np.float64)

    evals, evecs = np.linalg.eigh(mat)
    # evals[:, 0] <= evals[:, 1] <= evals[:, 2]
    lam0 = np.maximum(evals[:, 0], 0.0)
    lam1 = np.maximum(evals[:, 1], 0.0)
    lam2 = np.maximum(evals[:, 2], 0.0)

    normals = evecs[:, :, 2].copy()
    t_fiber = evecs[:, :, 0].copy()

    # Deterministic canonical sign when no reference is given (largest-magnitude component >= 0)
    if ref_normals is not None:
        rn = np.asarray(ref_normals, dtype=np.float64).reshape(n, 3)
        dots = np.einsum("ij,ij->i", normals, rn)
        normals[dots < 0.0] *= -1.0
    else:
        dom = np.argmax(np.abs(normals), axis=1)
        dom_vals = normals[np.arange(n), dom]
        normals[dom_vals < 0.0] *= -1.0

    if ref_t_fiber is not None:
        rf = np.asarray(ref_t_fiber, dtype=np.float64).reshape(n, 3)
        dots_f = np.einsum("ij,ij->i", t_fiber, rf)
        t_fiber[dots_f < 0.0] *= -1.0
    else:
        dom_f = np.argmax(np.abs(t_fiber), axis=1)
        dom_f_vals = t_fiber[np.arange(n), dom_f]
        t_fiber[dom_f_vals < 0.0] *= -1.0

    # Strict unit normalization
    normals /= np.maximum(np.linalg.norm(normals, axis=-1, keepdims=True), 1e-12)
    t_fiber /= np.maximum(np.linalg.norm(t_fiber, axis=-1, keepdims=True), 1e-12)

    # Re-orthogonalize t_fiber against normals in case of numerical drift
    t_fiber = t_fiber - np.einsum("ij,ij->i", t_fiber, normals)[:, None] * normals
    fnorm = np.linalg.norm(t_fiber, axis=-1, keepdims=True)
    t_fiber /= np.maximum(fnorm, 1e-12)

    aniso = ((lam1 - lam0) / (lam1 + lam0 + 1e-8)).astype(np.float32)
    planarity = ((lam2 - lam1) / (lam2 + 1e-8)).astype(np.float32)

    return (
        normals.reshape(lead_shape + (3,)),
        t_fiber.reshape(lead_shape + (3,)),
        aniso.reshape(lead_shape),
        planarity.reshape(lead_shape),
        np.stack([lam0, lam1, lam2], axis=-1).astype(np.float32).reshape(lead_shape + (3,)),
    )


def compute_tensor_frame_volume(
    vol_zyx: np.ndarray,
    cfg: TensorFrameConfig | float = 8.64,
    *,
    stride: int = 1,
    use_native: bool = True,
) -> TensorFrameVolume:
    """Compute dense 3D sheet normal, fiber axis, anisotropy, and Frangi sheetness on a subvolume."""
    tf_cfg = TensorFrameConfig(voxel_um=float(cfg)) if isinstance(cfg, (int, float)) else cfg
    tf_cfg.validate()
    st = max(1, int(stride))

    j6, sheetness = _compute_j6_and_sheetness_block(
        vol_zyx, tf_cfg, compute_sheetness=True, use_native=use_native
    )
    assert sheetness is not None

    if st > 1:
        j6_s = j6[:, ::st, ::st, ::st]
        sheet_s = sheetness[::st, ::st, ::st]
    else:
        j6_s = j6
        sheet_s = sheetness

    # Transpose (6, Z, Y, X) -> (Z, Y, X, 6) for eigendecomposition in chunks to cap peak RAM
    j_zyx6 = np.moveaxis(j6_s, 0, -1)
    nz, ny, nx, _ = j_zyx6.shape
    normals = np.empty((nz, ny, nx, 3), dtype=np.float32)
    t_fiber = np.empty((nz, ny, nx, 3), dtype=np.float32)
    aniso = np.empty((nz, ny, nx), dtype=np.float32)
    plan = np.empty((nz, ny, nx), dtype=np.float32)

    # Process slice slabs so peak memory stays small even for 128^3 volumes
    slab = max(1, 32768 // max(ny * nx, 1))
    for z0 in range(0, nz, slab):
        z1 = min(nz, z0 + slab)
        n_b, tf_b, an_b, pl_b, _ = eigendecompose_structure_tensor_batch(j_zyx6[z0:z1])
        normals[z0:z1] = n_b.astype(np.float32)
        t_fiber[z0:z1] = tf_b.astype(np.float32)
        aniso[z0:z1] = an_b
        plan[z0:z1] = pl_b

    return TensorFrameVolume(
        normals=normals,
        t_fiber=t_fiber,
        fiber_anisotropy=aniso,
        planarity=plan,
        sheetness=sheet_s.astype(np.float32, copy=False),
        voxel_um=tf_cfg.voxel_um,
        stride=st,
        meta={
            "sigma_um": tf_cfg.sigma_um,
            "rho_um": tf_cfg.rho_um,
            "hessian_sigma_um": tf_cfg.hessian_sigma_um,
            "sigma_vox": tf_cfg.sigma_vox,
            "rho_vox": tf_cfg.rho_vox,
            "hessian_sigma_vox": tf_cfg.hessian_sigma_vox,
        },
    )


def _resolve_volume_source(src: Any, level: int = 0) -> tuple[str, Any, tuple[int, int, int], tuple[int, int, int]]:
    """Classify volume as ('zarr' or 'dense', source, shape_at_level_zyx, shape_level0_zyx)."""
    if int(level) < 0:
        raise ValueError(f"level must be >= 0, got {level}")
    lvl = int(level)
    if isinstance(src, (str, Path)):
        client = S3ZarrClient(str(src))
        s0 = tuple(int(v) for v in client.level_info(0).shape)
        sL = tuple(int(v) for v in client.level_info(lvl).shape) if lvl > 0 else s0
        return "zarr", client, sL, s0
    if hasattr(src, "read_3d_box") and hasattr(src, "level_info"):
        s0 = tuple(int(v) for v in src.level_info(0).shape)
        sL = tuple(int(v) for v in src.level_info(lvl).shape) if lvl > 0 else s0
        return "zarr", src, sL, s0
    arr = np.asarray(src)
    if arr.ndim != 3:
        raise ValueError(f"Dense CT volume must be 3D (Z, Y, X), got shape {arr.shape}")
    sh = tuple(int(v) for v in arr.shape)
    return "dense", arr, sh, sh


def _pack_compact_float(arr: np.ndarray, *, compact: bool) -> tuple[np.ndarray, float]:
    """Pack float32 tensor/sheetness arrays into float16 with overflow/underflow-safe scale."""
    if not compact:
        return np.ascontiguousarray(arr, dtype=np.float32), 1.0
    if arr.size == 0:
        return np.empty(arr.shape, dtype=np.float16), 1.0
    amax = float(np.max(np.abs(arr)))
    if not math.isfinite(amax) or amax == 0.0:
        return np.zeros(arr.shape, dtype=np.float16), 1.0
    if amax > 32768.0:
        scale = amax / 32768.0
        return np.ascontiguousarray((arr * np.float32(1.0 / scale)).astype(np.float16)), scale
    if amax < 1.0:
        scale = amax / 1024.0
        return np.ascontiguousarray((arr * np.float32(1.0 / scale)).astype(np.float16)), scale
    return np.ascontiguousarray(arr.astype(np.float16)), 1.0


def _trilinear_weights(
    z: np.ndarray,
    y: np.ndarray,
    x: np.ndarray,
    shape_zyx: tuple[int, int, int],
) -> tuple[
    np.ndarray, np.ndarray, np.ndarray,
    np.ndarray, np.ndarray, np.ndarray,
    tuple[np.ndarray, ...],
]:
    """Precompute clamped 8-corner indices and float32 trilinear weights."""
    sz, sy, sx = shape_zyx
    zc = np.clip(z, 0.0, float(max(sz - 1, 0)))
    yc = np.clip(y, 0.0, float(max(sy - 1, 0)))
    xc = np.clip(x, 0.0, float(max(sx - 1, 0)))
    z0 = np.floor(zc).astype(np.intp)
    y0 = np.floor(yc).astype(np.intp)
    x0 = np.floor(xc).astype(np.intp)
    z1 = np.minimum(z0 + 1, max(sz - 1, 0))
    y1 = np.minimum(y0 + 1, max(sy - 1, 0))
    x1 = np.minimum(x0 + 1, max(sx - 1, 0))
    wz = (zc - z0).astype(np.float32)
    wy = (yc - y0).astype(np.float32)
    wx = (xc - x0).astype(np.float32)
    oz = np.float32(1.0) - wz
    oy = np.float32(1.0) - wy
    ox = np.float32(1.0) - wx
    w000 = oz * oy * ox
    w001 = oz * oy * wx
    w010 = oz * wy * ox
    w011 = oz * wy * wx
    w100 = wz * oy * ox
    w101 = wz * oy * wx
    w110 = wz * wy * ox
    w111 = wz * wy * wx
    return z0, y0, x0, z1, y1, x1, (w000, w001, w010, w011, w100, w101, w110, w111)


def _trilinear_eval(
    vol: np.ndarray,
    z0: np.ndarray,
    y0: np.ndarray,
    x0: np.ndarray,
    z1: np.ndarray,
    y1: np.ndarray,
    x1: np.ndarray,
    weights: tuple[np.ndarray, ...],
    scale: float = 1.0,
) -> np.ndarray:
    """Evaluate trilinear lookup in float32 directly from uint8 / float16 / float32 3D or 4D volumes."""
    w000, w001, w010, w011, w100, w101, w110, w111 = weights
    if vol.ndim == 4:
        out = (
            vol[z0, y0, x0].astype(np.float32) * w000[:, None]
            + vol[z0, y0, x1].astype(np.float32) * w001[:, None]
            + vol[z0, y1, x0].astype(np.float32) * w010[:, None]
            + vol[z0, y1, x1].astype(np.float32) * w011[:, None]
            + vol[z1, y0, x0].astype(np.float32) * w100[:, None]
            + vol[z1, y0, x1].astype(np.float32) * w101[:, None]
            + vol[z1, y1, x0].astype(np.float32) * w110[:, None]
            + vol[z1, y1, x1].astype(np.float32) * w111[:, None]
        )
    else:
        out = (
            vol[z0, y0, x0].astype(np.float32) * w000
            + vol[z0, y0, x1].astype(np.float32) * w001
            + vol[z0, y1, x0].astype(np.float32) * w010
            + vol[z0, y1, x1].astype(np.float32) * w011
            + vol[z1, y0, x0].astype(np.float32) * w100
            + vol[z1, y0, x1].astype(np.float32) * w101
            + vol[z1, y1, x0].astype(np.float32) * w110
            + vol[z1, y1, x1].astype(np.float32) * w111
        )
    if scale != 1.0:
        out *= np.float32(scale)
    return out


class TensorFrameField:
    """Fast trilinear point-batch query field for 3D sheet normal, fiber axis, and sheetness.

    Handles both in-memory dense crops (eager when small, block-cached when large)
    and remote/local OME-Zarr volumes via `S3ZarrClient` with strict level-0-scaled
    fail-closed reserved-region enforcement on eligible Grand Prize scrolls.
    """

    def __init__(
        self,
        zarr_client_or_vol: Any,
        origin_xyz: np.ndarray | None = None,
        cfg: TensorFrameConfig | float = 8.64,
        *,
        level: int = 0,
        max_workers: int = 8,
        scroll: str | None = None,
        volume_id: str | None = None,
        z_scale: float | str | None = None,
        z_offset: float | str | None = None,
        z_shape: int | None = None,
        reserved_purpose: str = "recto_snap_tensor_frame",
        use_native: bool = True,
    ) -> None:
        self.cfg = TensorFrameConfig(voxel_um=float(cfg)) if isinstance(cfg, (int, float)) else cfg
        self.cfg.validate()
        self.level = int(level)
        if self.level < 0:
            raise ValueError(f"level must be >= 0, got {level}")
        self.max_workers = int(max_workers)
        self.scroll = scroll
        self.volume_id = volume_id
        self.z_scale = z_scale
        self.z_offset = z_offset
        self.z_shape = z_shape
        self.reserved_purpose = reserved_purpose
        self.use_native = bool(use_native)

        self.enforce_reserved = scroll is not None and is_eligible_scroll(scroll)
        if self.enforce_reserved:
            if not volume_id:
                raise ReservedRegionError(
                    f"Eligible scroll '{scroll}' requires explicit volume_id for reserved-region enforcement."
                )
            # Eagerly validate volume registration & affine specs (fails closed immediately on
            # unregistered alternate volumes such as PHerc1447/20261223111419 before any CT read).
            get_reserved_z_range(
                scroll,
                volume_id,
                z_scale=z_scale,
                z_offset=z_offset,
                z_shape=z_shape,
            )

        self.kind, self.src, self.shape_zyx, self.shape_l0_zyx = _resolve_volume_source(
            zarr_client_or_vol, level=self.level
        )
        self.origin_xyz = (
            np.zeros(3, dtype=np.float64)
            if origin_xyz is None
            else np.asarray(origin_xyz, dtype=np.float64)
        )
        self.lim_xyz = np.array(
            [self.shape_zyx[2] - 1, self.shape_zyx[1] - 1, self.shape_zyx[0] - 1],
            dtype=np.float64,
        )

        self.verified_z_min: int | None = None
        self.verified_z_max: int | None = None
        self.verified_z0_min: int | None = None
        self.verified_z0_max: int | None = None

        self._eager_j6: np.ndarray | None = None
        self._eager_j6_scale: float = 1.0
        self._eager_j_ds: int = 1
        self._eager_sheet: np.ndarray | None = None
        self._eager_sh_scale: float = 1.0
        self._eager_ct: np.ndarray | None = None
        self._eager_ds: int = 1
        self.cache_hits: int = 0
        self.cache_misses: int = 0
        # LRU block cache mapping (bz, by, bx) ->
        # (j6_zyx6, j6_scale, j_ds_tot, j_org, sh_zyx, sh_scale, sh_ds, sh_org, ct_zyx, ct_org)
        self._block_cache: OrderedDict[
            tuple[int, int, int],
            tuple[
                np.ndarray, float, int, tuple[int, int, int],
                np.ndarray, float, int, tuple[int, int, int],
                np.ndarray, tuple[int, int, int],
            ],
        ] = OrderedDict()
        # Lightweight CT-only block cache (~0.9 MB/block uint8) so sample_ct(), Stage 3 snap,
        # and autofocus NEVER trigger 3D structure-tensor or 3D Hessian recomputation on evicted blocks!
        self._ct_block_cache: OrderedDict[tuple[int, int, int], tuple[np.ndarray, tuple[int, int, int]]] = OrderedDict()

        # Eager mode for compact dense volumes (fast, zero block overhead)
        n_vox = int(self.shape_zyx[0]) * int(self.shape_zyx[1]) * int(self.shape_zyx[2])
        if self.kind == "dense" and n_vox <= self.cfg.eager_max_voxels and n_vox > 0:
            if self.enforce_reserved:
                z0_w = max(0, int(math.floor(self.origin_xyz[2])))
                z1_w = max(z0_w + 1, int(math.ceil(self.origin_xyz[2] + self.shape_zyx[0])))
                self.check_z_range_allowed(z0_w, z1_w)
            ds_eff = self.cfg.tensor_ds if min(self.shape_zyx) >= 4 * self.cfg.tensor_ds else 1
            j6, sh, j_extra = _compute_j6_and_sheetness_scaled(
                self.src, self.cfg, ds=ds_eff, compute_sheetness=True, use_native=self.use_native,
                allow_j_ds2=self.cfg.compact_cache,
            )
            assert sh is not None
            j6_zyx6 = np.moveaxis(j6, 0, -1)
            self._eager_j6, self._eager_j6_scale = _pack_compact_float(j6_zyx6, compact=self.cfg.compact_cache)
            self._eager_j_ds = ds_eff * j_extra
            self._eager_sheet, self._eager_sh_scale = _pack_compact_float(sh, compact=self.cfg.compact_cache)
            if self.cfg.compact_cache and self.src.dtype == np.uint8:
                self._eager_ct = np.ascontiguousarray(self.src, dtype=np.uint8)
            else:
                self._eager_ct = np.ascontiguousarray(self.src, dtype=np.float32)
            self._eager_ds = ds_eff

    def assert_reserved_context_matches(
        self,
        *,
        scroll: str | None = None,
        volume_id: str | None = None,
        level: int = 0,
        z_scale: float | str | None = None,
        z_offset: float | str | None = None,
        z_shape: int | None = None,
    ) -> None:
        """Fail closed if a pre-built TensorFrameField conflicts with caller's reserved/level context."""
        req_level = int(level)
        if req_level < 0:
            raise ValueError(f"level must be >= 0, got {level}")

        caller_eligible = scroll is not None and is_eligible_scroll(scroll)
        caller_passed_meta = any(v is not None for v in (scroll, volume_id, z_scale, z_offset, z_shape))

        if caller_eligible:
            if not volume_id:
                raise ReservedRegionError(
                    f"Eligible scroll '{scroll}' requires explicit volume_id for reserved-region enforcement."
                )
            get_reserved_z_range(
                scroll,
                volume_id,
                z_scale=z_scale,
                z_offset=z_offset,
                z_shape=z_shape,
            )
            if not self.enforce_reserved:
                raise ReservedRegionError(
                    f"Pre-built TensorFrameField has enforce_reserved=False and cannot be used "
                    f"with eligible scroll '{scroll}' (volume_id='{volume_id}')."
                )
            if (
                self.scroll != scroll
                or self.volume_id != volume_id
                or self.level != req_level
                or self.z_scale != z_scale
                or self.z_offset != z_offset
                or self.z_shape != z_shape
            ):
                raise ReservedRegionError(
                    f"Pre-built TensorFrameField reserved context "
                    f"(scroll={self.scroll!r}, volume_id={self.volume_id!r}, level={self.level}, "
                    f"z_scale={self.z_scale!r}, z_offset={self.z_offset!r}, z_shape={self.z_shape!r}) "
                    f"does not match call arguments "
                    f"(scroll={scroll!r}, volume_id={volume_id!r}, level={req_level}, "
                    f"z_scale={z_scale!r}, z_offset={z_offset!r}, z_shape={z_shape!r})."
                )
            return

        if self.enforce_reserved:
            if (
                self.level != req_level
                or (scroll is not None and scroll != self.scroll)
                or (volume_id is not None and volume_id != self.volume_id)
                or (z_scale is not None and z_scale != self.z_scale)
                or (z_offset is not None and z_offset != self.z_offset)
                or (z_shape is not None and z_shape != self.z_shape)
            ):
                raise ReservedRegionError(
                    f"Pre-built TensorFrameField reserved context "
                    f"(scroll={self.scroll!r}, volume_id={self.volume_id!r}, level={self.level}, "
                    f"z_scale={self.z_scale!r}, z_offset={self.z_offset!r}, z_shape={self.z_shape!r}) "
                    f"does not match call arguments "
                    f"(scroll={scroll!r}, volume_id={volume_id!r}, level={req_level}, "
                    f"z_scale={z_scale!r}, z_offset={z_offset!r}, z_shape={z_shape!r})."
                )
            return

        if self.level != req_level:
            raise ReservedRegionError(
                f"Pre-built TensorFrameField level={self.level} does not match requested level={req_level}."
            )
        if caller_passed_meta and (
            (scroll is not None and scroll != self.scroll)
            or (volume_id is not None and volume_id != self.volume_id)
            or (z_scale is not None and z_scale != self.z_scale)
            or (z_offset is not None and z_offset != self.z_offset)
            or (z_shape is not None and z_shape != self.z_shape)
        ):
            raise ReservedRegionError(
                f"Pre-built TensorFrameField metadata "
                f"(scroll={self.scroll!r}, volume_id={self.volume_id!r}, z_scale={self.z_scale!r}, "
                f"z_offset={self.z_offset!r}, z_shape={self.z_shape!r}) does not match call arguments "
                f"(scroll={scroll!r}, volume_id={volume_id!r}, z_scale={z_scale!r}, "
                f"z_offset={z_offset!r}, z_shape={z_shape!r})."
            )

    def to_level0_z_range(self, z0_lvl: int, z1_lvl: int) -> tuple[int, int]:
        """Conservatively map a level-`level` half-open z-interval [z0, z1) to level-0 z."""
        if self.level == 0:
            return int(z0_lvl), int(z1_lvl)
        pow2 = 1 << self.level
        if self.kind == "zarr":
            l0_z = int(self.shape_l0_zyx[0])
            lL_z = max(int(self.shape_zyx[0]), 1)
            z0_0 = max(0, min(int(z0_lvl) * pow2, (int(z0_lvl) * l0_z) // lL_z))
            if int(z1_lvl) >= lL_z:
                z1_0 = l0_z
            else:
                z1_0 = max(int(z1_lvl) * pow2, (int(z1_lvl) * l0_z + lL_z - 1) // lL_z)
            return z0_0, max(z0_0 + 1, z1_0)
        z0_0 = max(0, int(z0_lvl) * pow2)
        z1_0 = max(z0_0 + 1, int(z1_lvl) * pow2)
        return z0_0, z1_0

    def check_z_range_allowed(self, z0_world: int, z1_world: int) -> None:
        """Fail-closed reserved-region guard (level-0-scaled!) before any CT read."""
        if not self.enforce_reserved:
            return
        assert self.scroll is not None and self.volume_id is not None
        z0 = max(0, int(z0_world))
        z1 = max(z0 + 1, int(z1_world))
        z0_l0, z1_l0 = self.to_level0_z_range(z0, z1)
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
        z0_l0, z1_l0 = self.to_level0_z_range(z0_world, z1_world)
        self.verified_z0_min = z0_l0 if self.verified_z0_min is None else min(self.verified_z0_min, z0_l0)
        self.verified_z0_max = z1_l0 if self.verified_z0_max is None else max(self.verified_z0_max, z1_l0)

    def _compute_block_entry(
        self, bz: int, by: int, bx: int
    ) -> tuple[
        tuple[int, int, int],
        tuple[
            np.ndarray, float, int, tuple[int, int, int],
            np.ndarray, float, int, tuple[int, int, int],
            np.ndarray, tuple[int, int, int],
        ],
        int,
        int,
    ]:
        """Compute one uncached 3D block (thread-safe; caller updates LRU cache and z-audit)."""
        key = (int(bz), int(by), int(bx))
        bs = self.cfg.block_size
        pad = self.cfg.halo_vox
        nz, ny, nx = self.shape_zyx

        cz0 = max(0, bz * bs)
        cz1 = min(nz, (bz + 1) * bs + 1)
        cy0 = max(0, by * bs)
        cy1 = min(ny, (by + 1) * bs + 1)
        cx0 = max(0, bx * bs)
        cx1 = min(nx, (bx + 1) * bs + 1)

        # Align pad origin down to an even multiple of 2*tensor_ds so 2x-Nyquist J6 boxes
        # align identically with eager mode across every block boundary!
        align = max(2, 2 * self.cfg.tensor_ds)
        pz0 = max(0, ((cz0 - pad) // align) * align)
        pz1 = min(nz, cz1 + pad)
        py0 = max(0, ((cy0 - pad) // align) * align)
        py1 = min(ny, cy1 + pad)
        px0 = max(0, ((cx0 - pad) // align) * align)
        px1 = min(nx, cx1 + pad)

        # Fail-closed reserved check BEFORE reading any CT chunks
        z0_world = int(round(self.origin_xyz[2])) + pz0
        z1_world = int(round(self.origin_xyz[2])) + pz1
        self.check_z_range_allowed(z0_world, z1_world)

        if self.kind == "zarr":
            sub_ct = _read_ct_crop_concurrent(
                self.src, pz0, pz1, py0, py1, px0, px1, level=self.level, max_workers=min(self.max_workers, 4)
            )
        else:
            sub_ct = self.src[pz0:pz1, py0:py1, px0:px1]

        ds_b = self.cfg.tensor_ds if min(sub_ct.shape) >= 4 * self.cfg.tensor_ds else 1
        sz0, sz1 = cz0 - pz0, cz1 - pz0
        sy0, sy1 = cy0 - py0, cy1 - py0
        sx0, sx1 = cx0 - px0, cx1 - px0

        # Evaluate Hessian + Frangi sheetness ONLY on the core slice (saves 2x-3x eigensolver work!)
        if ds_b == 1:
            sh_slice = (sz0, sz1, sy0, sy1, sx0, sx1)
            sh_org = (cz0, cy0, cx0)
        else:
            tz0_s = max(0, sz0 // ds_b)
            tz1_s = (sz1 + ds_b - 1) // ds_b + 2
            ty0_s = max(0, sy0 // ds_b)
            ty1_s = (sy1 + ds_b - 1) // ds_b + 2
            tx0_s = max(0, sx0 // ds_b)
            tx1_s = (sx1 + ds_b - 1) // ds_b + 2
            sh_slice = (tz0_s, tz1_s, ty0_s, ty1_s, tx0_s, tx1_s)
            sh_org = (pz0 + tz0_s * ds_b, py0 + ty0_s * ds_b, px0 + tx0_s * ds_b)

        j6_pad, sh_core_raw, j_extra = _compute_j6_and_sheetness_scaled(
            sub_ct,
            self.cfg,
            ds=ds_b,
            compute_sheetness=True,
            use_native=self.use_native,
            core_slice=sh_slice,
            allow_j_ds2=self.cfg.compact_cache,
        )
        assert sh_core_raw is not None

        ct_slice = sub_ct[sz0:sz1, sy0:sy1, sx0:sx1]
        if self.cfg.compact_cache and ct_slice.dtype == np.uint8:
            ct_core = np.ascontiguousarray(ct_slice, dtype=np.uint8)
        else:
            ct_core = np.ascontiguousarray(ct_slice, dtype=np.float32)

        j_ds_tot = ds_b * j_extra
        if j_ds_tot == 1:
            j6_raw = np.moveaxis(j6_pad[:, sz0:sz1, sy0:sy1, sx0:sx1], 0, -1)
            j_org = (cz0, cy0, cx0)
        else:
            jz0 = max(0, sz0 // j_ds_tot)
            jz1 = min(j6_pad.shape[1], (sz1 + j_ds_tot - 1) // j_ds_tot + 2)
            jy0 = max(0, sy0 // j_ds_tot)
            jy1 = min(j6_pad.shape[2], (sy1 + j_ds_tot - 1) // j_ds_tot + 2)
            jx0 = max(0, sx0 // j_ds_tot)
            jx1 = min(j6_pad.shape[3], (sx1 + j_ds_tot - 1) // j_ds_tot + 2)
            j6_raw = np.moveaxis(j6_pad[:, jz0:jz1, jy0:jy1, jx0:jx1], 0, -1)
            j_org = (pz0 + jz0 * j_ds_tot, py0 + jy0 * j_ds_tot, px0 + jx0 * j_ds_tot)

        j6_core, j6_scale = _pack_compact_float(j6_raw, compact=self.cfg.compact_cache)
        sh_core, sh_scale = _pack_compact_float(sh_core_raw, compact=self.cfg.compact_cache)
        entry = (j6_core, j6_scale, j_ds_tot, j_org, sh_core, sh_scale, ds_b, sh_org, ct_core, (cz0, cy0, cx0))
        return key, entry, z0_world, z1_world

    def _warm_blocks(self, block_keys: list[tuple[int, int, int]]) -> None:
        """Compute all uncached blocks in parallel across CPU threads (GIL-free SciPy/C99/IO)."""
        missing: list[tuple[int, int, int]] = []
        seen: set[tuple[int, int, int]] = set()
        for k in block_keys:
            if k not in self._block_cache and k not in seen:
                seen.add(k)
                missing.append(k)
        if not missing:
            return
        if len(missing) == 1 or self.max_workers <= 1:
            for bz, by, bx in missing:
                self._get_block(bz, by, bx)
            return

        # Pre-check reserved ranges eagerly before spawning worker threads
        bs = self.cfg.block_size
        pad = self.cfg.halo_vox
        nz = self.shape_zyx[0]
        if self.enforce_reserved:
            z0_all = min(max(0, bz * bs - pad) for bz, _, _ in missing)
            z1_all = max(min(nz, (bz + 1) * bs + 1 + pad) for bz, _, _ in missing)
            self.check_z_range_allowed(
                int(round(self.origin_xyz[2])) + z0_all,
                int(round(self.origin_xyz[2])) + z1_all,
            )

        n_w = min(max(1, self.max_workers), len(missing), 4)
        with ThreadPoolExecutor(max_workers=n_w) as pool:
            results = list(pool.map(lambda b: self._compute_block_entry(b[0], b[1], b[2]), missing))

        for key, entry, z0_w, z1_w in results:
            self.cache_misses += 1
            self._record_verified_z(z0_w, z1_w)
            self._block_cache[key] = entry
            self._block_cache.move_to_end(key)
        while len(self._block_cache) > self.cfg.max_cached_blocks:
            self._block_cache.popitem(last=False)

    def _get_ct_only_block(self, bz: int, by: int, bx: int) -> tuple[np.ndarray, tuple[int, int, int]]:
        """Fetch raw CT core block ONLY (no 3D tensor/Hessian compute!), fail-closed reserved guarded."""
        key = (int(bz), int(by), int(bx))
        full_entry = self._block_cache.get(key)
        if full_entry is not None:
            self.cache_hits += 1
            self._block_cache.move_to_end(key)
            return full_entry[8], full_entry[9]
        ct_cached = self._ct_block_cache.get(key)
        if ct_cached is not None:
            self.cache_hits += 1
            self._ct_block_cache.move_to_end(key)
            return ct_cached

        bs = self.cfg.block_size
        nz, ny, nx = self.shape_zyx
        cz0 = max(0, bz * bs)
        cz1 = min(nz, (bz + 1) * bs + 1)
        cy0 = max(0, by * bs)
        cy1 = min(ny, (by + 1) * bs + 1)
        cx0 = max(0, bx * bs)
        cx1 = min(nx, (bx + 1) * bs + 1)

        z0_world = int(round(self.origin_xyz[2])) + cz0
        z1_world = int(round(self.origin_xyz[2])) + cz1
        self.check_z_range_allowed(z0_world, z1_world)

        if self.kind == "zarr":
            sub_ct = _read_ct_crop_concurrent(
                self.src, cz0, cz1, cy0, cy1, cx0, cx1, level=self.level, max_workers=min(self.max_workers, 4)
            )
        else:
            sub_ct = self.src[cz0:cz1, cy0:cy1, cx0:cx1]
        self._record_verified_z(z0_world, z1_world)

        if self.cfg.compact_cache and sub_ct.dtype == np.uint8:
            ct_core = np.ascontiguousarray(sub_ct, dtype=np.uint8)
        else:
            ct_core = np.ascontiguousarray(sub_ct, dtype=np.float32)
        entry = (ct_core, (cz0, cy0, cx0))
        self._ct_block_cache[key] = entry
        max_ct_blks = max(512, self.cfg.max_cached_blocks * 2)
        while len(self._ct_block_cache) > max_ct_blks:
            self._ct_block_cache.popitem(last=False)
        return entry

    def _get_block(
        self, bz: int, by: int, bx: int
    ) -> tuple[
        np.ndarray, float, int, tuple[int, int, int],
        np.ndarray, float, int, tuple[int, int, int],
        np.ndarray, tuple[int, int, int],
    ]:
        key = (int(bz), int(by), int(bx))
        cached = self._block_cache.get(key)
        if cached is not None:
            self.cache_hits += 1
            self._block_cache.move_to_end(key)
            return cached
        self.cache_misses += 1
        _, entry, z0_w, z1_w = self._compute_block_entry(bz, by, bx)
        self._record_verified_z(z0_w, z1_w)
        self._block_cache[key] = entry
        while len(self._block_cache) > self.cfg.max_cached_blocks:
            self._block_cache.popitem(last=False)
        return entry

    def cache_stats(self) -> dict[str, int]:
        """Return block-cache hit/miss counts and resident block count."""
        return {
            "blocks_cached": len(self._block_cache),
            "max_cached_blocks": int(self.cfg.max_cached_blocks),
            "cache_hits": int(self.cache_hits),
            "cache_misses": int(self.cache_misses),
        }

    def _sample_fields_flat(
        self,
        rel_xyz: np.ndarray,
        ok: np.ndarray,
        *,
        need_j6: bool = True,
        need_sheetness: bool = True,
        need_ct: bool = True,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Trilinearly interpolate J6, sheetness, and CT at flat (N, 3) volume-local xyz coordinates."""
        n = rel_xyz.shape[0]
        j6_out = np.zeros((n, 6), dtype=np.float32)
        sh_out = np.zeros(n, dtype=np.float32)
        ct_out = np.zeros(n, dtype=np.float32)
        if not ok.any():
            return j6_out, sh_out, ct_out

        idx_ok = np.flatnonzero(ok)
        r = rel_xyz[idx_ok]

        if self._eager_j6 is not None:
            if need_j6:
                j_ds = self._eager_j_ds
                if j_ds == 1:
                    jz, jy, jx = r[:, 2], r[:, 1], r[:, 0]
                else:
                    off_j = 0.5 * (j_ds - 1.0)
                    jz = (r[:, 2] - off_j) / j_ds
                    jy = (r[:, 1] - off_j) / j_ds
                    jx = (r[:, 0] - off_j) / j_ds
                z0, y0, x0, z1, y1, x1, wts = _trilinear_weights(jz, jy, jx, self._eager_j6.shape[:3])
                j6_out[idx_ok] = _trilinear_eval(
                    self._eager_j6, z0, y0, x0, z1, y1, x1, wts, scale=self._eager_j6_scale
                )
            if need_sheetness and self._eager_sheet is not None:
                ds_e = self._eager_ds
                if ds_e == 1:
                    sz, sy, sx = r[:, 2], r[:, 1], r[:, 0]
                else:
                    off_s = 0.5 * (ds_e - 1.0)
                    sz = (r[:, 2] - off_s) / ds_e
                    sy = (r[:, 1] - off_s) / ds_e
                    sx = (r[:, 0] - off_s) / ds_e
                sz0, sy0, sx0, sz1, sy1, sx1, swts = _trilinear_weights(sz, sy, sx, self._eager_sheet.shape)
                sh_out[idx_ok] = _trilinear_eval(
                    self._eager_sheet, sz0, sy0, sx0, sz1, sy1, sx1, swts, scale=self._eager_sh_scale
                )
                if need_ct and self._eager_ct is not None:
                    if ds_e == 1 and self._eager_ct.shape == self._eager_sheet.shape:
                        ct_out[idx_ok] = _trilinear_eval(self._eager_ct, sz0, sy0, sx0, sz1, sy1, sx1, swts)
                    else:
                        cz0, cy0, cx0, cz1, cy1, cx1, cwts = _trilinear_weights(
                            r[:, 2], r[:, 1], r[:, 0], self._eager_ct.shape
                        )
                        ct_out[idx_ok] = _trilinear_eval(self._eager_ct, cz0, cy0, cx0, cz1, cy1, cx1, cwts)
            elif need_ct and self._eager_ct is not None:
                cz0, cy0, cx0, cz1, cy1, cx1, cwts = _trilinear_weights(
                    r[:, 2], r[:, 1], r[:, 0], self._eager_ct.shape
                )
                ct_out[idx_ok] = _trilinear_eval(self._eager_ct, cz0, cy0, cx0, cz1, cy1, cx1, cwts)
            return j6_out, sh_out, ct_out

        # Block-cached path: group points by their core block (bz, by, bx)
        bs = self.cfg.block_size
        bz = np.clip((r[:, 2] // bs).astype(np.int64), 0, max(0, (self.shape_zyx[0] - 1) // bs))
        by = np.clip((r[:, 1] // bs).astype(np.int64), 0, max(0, (self.shape_zyx[1] - 1) // bs))
        bx = np.clip((r[:, 0] // bs).astype(np.int64), 0, max(0, (self.shape_zyx[2] - 1) // bs))

        nb_y = max(1, (self.shape_zyx[1] - 1) // bs + 1)
        nb_x = max(1, (self.shape_zyx[2] - 1) // bs + 1)
        keys = (bz * nb_y + by) * nb_x + bx
        order = np.argsort(keys, kind="mergesort")
        keys_s = keys[order]
        splits = np.flatnonzero(np.diff(keys_s)) + 1
        starts = np.concatenate(([0], splits))
        ends = np.concatenate((splits, [keys_s.size]))

        # Fast CT-only path: NEVER compute 3D structure tensor or 3D Hessian when only CT is requested!
        if (not need_j6) and (not need_sheetness) and need_ct:
            for s0, s1 in zip(starts, ends):
                sel = order[s0:s1]
                pts_idx = idx_ok[sel]
                g_bz = int(bz[sel[0]])
                g_by = int(by[sel[0]])
                g_bx = int(bx[sel[0]])
                ct_b, (cz0, cy0, cx0) = self._get_ct_only_block(g_bz, g_by, g_bx)
                cz0_i, cy0_i, cx0_i, cz1_i, cy1_i, cx1_i, cwts = _trilinear_weights(
                    r[sel, 2] - cz0, r[sel, 1] - cy0, r[sel, 0] - cx0, ct_b.shape
                )
                ct_out[pts_idx] = _trilinear_eval(ct_b, cz0_i, cy0_i, cx0_i, cz1_i, cy1_i, cx1_i, cwts)
            return j6_out, sh_out, ct_out

        # Pre-warm all uncached blocks in parallel across CPU cores!
        batch_bkeys = [
            (int(bz[order[s0]]), int(by[order[s0]]), int(bx[order[s0]]))
            for s0 in starts
        ]
        self._warm_blocks(batch_bkeys)

        for s0, s1 in zip(starts, ends):
            sel = order[s0:s1]
            pts_idx = idx_ok[sel]
            g_bz = int(bz[sel[0]])
            g_by = int(by[sel[0]])
            g_bx = int(bx[sel[0]])
            (
                j6_b, j6_sc, j_ds, (jz0_w, jy0_w, jx0_w),
                sh_b, sh_sc, sh_ds, (sz0_w, sy0_w, sx0_w),
                ct_b, (cz0, cy0, cx0),
            ) = self._get_block(g_bz, g_by, g_bx)

            if need_j6:
                if j_ds == 1:
                    jz = r[sel, 2] - jz0_w
                    jy = r[sel, 1] - jy0_w
                    jx = r[sel, 0] - jx0_w
                else:
                    off_j = 0.5 * (j_ds - 1.0)
                    jz = (r[sel, 2] - jz0_w - off_j) / j_ds
                    jy = (r[sel, 1] - jy0_w - off_j) / j_ds
                    jx = (r[sel, 0] - jx0_w - off_j) / j_ds
                z0, y0, x0, z1, y1, x1, wts = _trilinear_weights(jz, jy, jx, j6_b.shape[:3])
                j6_out[pts_idx] = _trilinear_eval(j6_b, z0, y0, x0, z1, y1, x1, wts, scale=j6_sc)

            if need_sheetness:
                if sh_ds == 1:
                    sz = r[sel, 2] - sz0_w
                    sy = r[sel, 1] - sy0_w
                    sx = r[sel, 0] - sx0_w
                else:
                    off_s = 0.5 * (sh_ds - 1.0)
                    sz = (r[sel, 2] - sz0_w - off_s) / sh_ds
                    sy = (r[sel, 1] - sy0_w - off_s) / sh_ds
                    sx = (r[sel, 0] - sx0_w - off_s) / sh_ds
                lz0, ly0, lx0, lz1, ly1, lx1, swts = _trilinear_weights(sz, sy, sx, sh_b.shape)
                sh_out[pts_idx] = _trilinear_eval(sh_b, lz0, ly0, lx0, lz1, ly1, lx1, swts, scale=sh_sc)
                if need_ct:
                    if sh_ds == 1 and sz0_w == cz0 and sy0_w == cy0 and sx0_w == cx0 and ct_b.shape == sh_b.shape:
                        ct_out[pts_idx] = _trilinear_eval(ct_b, lz0, ly0, lx0, lz1, ly1, lx1, swts)
                    else:
                        cz0_i, cy0_i, cx0_i, cz1_i, cy1_i, cx1_i, cwts = _trilinear_weights(
                            r[sel, 2] - cz0, r[sel, 1] - cy0, r[sel, 0] - cx0, ct_b.shape
                        )
                        ct_out[pts_idx] = _trilinear_eval(ct_b, cz0_i, cy0_i, cx0_i, cz1_i, cy1_i, cx1_i, cwts)
            elif need_ct:
                cz0_i, cy0_i, cx0_i, cz1_i, cy1_i, cx1_i, cwts = _trilinear_weights(
                    r[sel, 2] - cz0, r[sel, 1] - cy0, r[sel, 0] - cx0, ct_b.shape
                )
                ct_out[pts_idx] = _trilinear_eval(ct_b, cz0_i, cy0_i, cx0_i, cz1_i, cy1_i, cx1_i, cwts)

        return j6_out, sh_out, ct_out

    def query_points(
        self,
        points_xyz: np.ndarray,
        *,
        ref_normals: np.ndarray | None = None,
        ref_t_fiber: np.ndarray | None = None,
        need_sheetness: bool = True,
        need_ct: bool = True,
    ) -> TensorQueryResult:
        """Query sheet normal, tangent fiber axis, anisotropy, sheetness, and CT at arbitrary xyz points."""
        pts = np.asarray(points_xyz, dtype=np.float64)
        if pts.shape[-1] != 3:
            raise ValueError(f"points_xyz last dimension must be 3, got shape {pts.shape}")
        lead_shape = pts.shape[:-1]
        flat_pts = pts.reshape(-1, 3)
        rel = flat_pts - self.origin_xyz[None, :]
        ok = (
            np.isfinite(rel).all(axis=-1)
            & (rel[:, 0] >= 0.0)
            & (rel[:, 0] <= self.lim_xyz[0])
            & (rel[:, 1] >= 0.0)
            & (rel[:, 1] <= self.lim_xyz[1])
            & (rel[:, 2] >= 0.0)
            & (rel[:, 2] <= self.lim_xyz[2])
        )

        j6_flat, sh_flat, ct_flat = self._sample_fields_flat(
            rel, ok, need_j6=True, need_sheetness=need_sheetness, need_ct=need_ct
        )
        rn_flat = None if ref_normals is None else np.broadcast_to(np.asarray(ref_normals, dtype=np.float64), pts.shape).reshape(-1, 3)
        rf_flat = None if ref_t_fiber is None else np.broadcast_to(np.asarray(ref_t_fiber, dtype=np.float64), pts.shape).reshape(-1, 3)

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

        return TensorQueryResult(
            normals=n_flat.reshape(lead_shape + (3,)),
            t_fiber=tf_flat.reshape(lead_shape + (3,)),
            fiber_anisotropy=an_flat.reshape(lead_shape),
            planarity=pl_flat.reshape(lead_shape),
            sheetness=sh_flat.reshape(lead_shape),
            ct_values=ct_flat.reshape(lead_shape),
            in_bounds=ok.reshape(lead_shape),
        )

    def sample_ct(self, points_xyz: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Fast trilinear CT sampling at arbitrary xyz points, returning (ct_values, in_bounds)."""
        pts = np.asarray(points_xyz, dtype=np.float64)
        lead_shape = pts.shape[:-1]
        flat_pts = pts.reshape(-1, 3)
        rel = flat_pts - self.origin_xyz[None, :]
        ok = (
            np.isfinite(rel).all(axis=-1)
            & (rel[:, 0] >= 0.0)
            & (rel[:, 0] <= self.lim_xyz[0])
            & (rel[:, 1] >= 0.0)
            & (rel[:, 1] <= self.lim_xyz[1])
            & (rel[:, 2] >= 0.0)
            & (rel[:, 2] <= self.lim_xyz[2])
        )
        _, _, ct_flat = self._sample_fields_flat(
            rel, ok, need_j6=False, need_sheetness=False, need_ct=True
        )
        return ct_flat.reshape(lead_shape), ok.reshape(lead_shape)

    def estimate_local_paper_threshold(
        self,
        center_xyz: np.ndarray,
        half_width_vox: int = 24,
        stride: int = 2,
    ) -> float:
        """Estimate Otsu paper/air CT threshold on a local cube around `center_xyz`."""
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

    def read_ct_subvolume(
        self,
        lo_xyz: np.ndarray,
        hi_xyz: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Read a raw CT subvolume covering [lo_xyz, hi_xyz) with reserved-region enforcement."""
        rel_lo = np.floor(np.asarray(lo_xyz, dtype=np.float64) - self.origin_xyz).astype(int)
        rel_hi = np.ceil(np.asarray(hi_xyz, dtype=np.float64) - self.origin_xyz).astype(int)
        z0 = max(0, int(rel_lo[2]))
        z1 = min(self.shape_zyx[0], int(rel_hi[2]))
        y0 = max(0, int(rel_lo[1]))
        y1 = min(self.shape_zyx[1], int(rel_hi[1]))
        x0 = max(0, int(rel_lo[0]))
        x1 = min(self.shape_zyx[2], int(rel_hi[0]))
        if z1 <= z0 or y1 <= y0 or x1 <= x0:
            return np.zeros((0, 0, 0), dtype=np.uint8), self.origin_xyz.copy()

        z0_w = int(round(self.origin_xyz[2])) + z0
        z1_w = int(round(self.origin_xyz[2])) + z1
        self.check_z_range_allowed(z0_w, z1_w)
        if self.kind == "zarr":
            vol = _read_ct_crop_concurrent(
                self.src, z0, z1, y0, y1, x0, x1, level=self.level, max_workers=self.max_workers
            )
        else:
            vol = self.src[z0:z1, y0:y1, x0:x1]
        self._record_verified_z(z0_w, z1_w)
        org = self.origin_xyz + np.array([x0, y0, z0], dtype=np.float64)
        return vol, org


__all__ = [
    "TensorFrameConfig",
    "TensorFrameField",
    "TensorFrameVolume",
    "TensorQueryResult",
    "compute_hessian_sheetness_from_components",
    "compute_tensor_frame_volume",
    "eigendecompose_structure_tensor_batch",
]
