"""Modular OME-Zarr + VC3D tifxyz I/O integration for recto_snap."""

from __future__ import annotations

import json
import math
import os
import shutil
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import tifffile

from ._standalone_io import (
    ReservedRegionError,
    S3ZarrClient,
    TifxyzMesh,
    ZarrArrayInfo,
    assert_crop_allowed,
    compute_isometric_metrics,
    fetch_tifxyz_from_s3,
    is_eligible_scroll,
    read_tifxyz,
    write_tifxyz,
)

from .atlas import AtlasConfig, AtlasResult, grow_sheet_atlas
from .config import SnapConfig
from .foliate import FoliateConfig, FoliateResult, foliate_windings
from .grow import GrowConfig, GrowResult, grow_sheet_from_seed, grow_sheet_streamline_baseline
from .isosurface import (
    IsoSurfaceConfig,
    IsoSurfaceResult,
    IsoSurfaceStackResult,
    extract_phase_isosurface_grid,
    extract_slabbed_multiscroll_isosurfaces,
)
from .multiscale_refine import MultiscaleRefineConfig, MultiscaleRefineResult, refine_surface_coarse_to_fine
from .normal_field import compute_smooth_normals, densify_grid, estimate_grid_step
from .phase_field import PhaseFieldConfig, PhaseFoliateResult, foliate_phase_3d
from .recto_autofocus import AutoFocusConfig, AutoFocusResult, autofocus_recto_surface
from .slab_phase import (
    SharedGaugeBookPeelResult,
    SlabMultiScrollResult,
    SlabPhaseConfig,
    extract_shared_gauge_book_peel,
    extract_slabbed_multiscroll_wraps,
)
from .solver import SnapResult, repair_sheet_switches, snap_offset_surface_guided, snap_surface
from .wavefront_grow import grow_sheet_wavefront

if TYPE_CHECKING:
    from .external_refiner import ExternalRefineConfig, ExternalRefineResult
    from .whole_scroll import WholeScrollConfig, WholeScrollResult


class LocalZarrClient:
    """Minimal ``S3ZarrClient``-compatible wrapper for local Zarr v2/v3 stores (multiscale or single-array)."""

    def __init__(self, path: str | Path) -> None:
        import zarr

        self.root_path = Path(path).resolve()
        if not self.root_path.exists():
            raise FileNotFoundError(f"Local Zarr store not found: {self.root_path}")
        self._store = zarr.open(str(self.root_path), mode="r")
        self._is_array = hasattr(self._store, "ndim")
        self._meta_cache: dict[str, ZarrArrayInfo] = {}
        self.multiscales: list[dict[str, Any]] = []
        if not self._is_array:
            attrs = dict(getattr(self._store, "attrs", {}) or {})
            ome = attrs.get("ome", {}) if isinstance(attrs.get("ome"), dict) else {}
            self.multiscales = list(ome.get("multiscales", attrs.get("multiscales", [])) or [])

    @property
    def resolved_url(self) -> str:
        return str(self.root_path)

    def _get_array(self, level: str | int = 0) -> Any:
        if self._is_array:
            return self._store
        lv = str(level)
        if lv not in self._store:
            raise FileNotFoundError(f"Missing Zarr level {lv!r} in {self.root_path}")
        return self._store[lv]

    def _scale_for_level(self, level: str) -> tuple[float, ...] | None:
        for ms in self.multiscales:
            for ds in ms.get("datasets", []):
                if str(ds.get("path")) == str(level):
                    for tr in ds.get("coordinateTransformations", []):
                        if tr.get("type") == "scale" and "scale" in tr:
                            return tuple(float(x) for x in tr["scale"])
        return None

    def available_levels(self) -> list[str]:
        if self._is_array:
            return ["."]
        levels: list[str] = []
        for ms in self.multiscales:
            for ds in ms.get("datasets", []):
                if "path" in ds:
                    levels.append(str(ds["path"]))
        if levels:
            return levels
        try:
            keys = sorted(str(k) for k in self._store.keys())
            return keys or ["0"]
        except Exception:
            return ["0"]

    def level_info(self, level: str | int = 0) -> ZarrArrayInfo:
        lv = "." if self._is_array else str(level)
        if lv in self._meta_cache:
            return self._meta_cache[lv]
        arr = self._get_array(lv)
        chunks = tuple(int(c) for c in (getattr(arr, "chunks", None) or arr.shape))
        zfmt = 3 if int(getattr(getattr(arr, "metadata", None), "zarr_format", 2)) == 3 else 2
        info = ZarrArrayInfo(
            level=lv,
            zarr_format=zfmt,
            shape=tuple(int(x) for x in arr.shape),
            chunks=chunks,
            dtype=np.dtype(arr.dtype),
            fill_value=getattr(arr, "fill_value", 0),
            separator="/",
            sharded=False,
            inner_chunks=None,
            voxel_scale_um=self._scale_for_level(lv),
            raw_meta={},
        )
        self._meta_cache[lv] = info
        return info

    def read_crop(self, slices: tuple[slice, ...], *, level: str | int = 0) -> np.ndarray:
        arr = self._get_array(level)
        if len(slices) != len(arr.shape):
            raise ValueError(f"Expected {len(arr.shape)} slices for shape {arr.shape}, got {len(slices)}")
        return np.asarray(arr[slices])

    def read_3d_box(
        self,
        z0: int,
        z1: int,
        y0: int,
        y1: int,
        x0: int,
        x1: int,
        *,
        level: str | int = 0,
    ) -> np.ndarray:
        return self.read_crop((slice(int(z0), int(z1)), slice(int(y0), int(y1)), slice(int(x0), int(x1))), level=level)


def open_zarr_client(path_or_url: str | Path) -> Any:
    """Open a local Zarr v2/v3 directory as ``LocalZarrClient`` or a remote URL/prefix as ``S3ZarrClient``."""
    p_str = str(path_or_url)
    p = Path(p_str)
    if p.exists() and not (p_str.startswith("http://") or p_str.startswith("https://") or p_str.startswith("s3://")):
        return LocalZarrClient(p)
    return S3ZarrClient(p_str)


def read_ct_crop_concurrent(
    client: S3ZarrClient,
    z0: int,
    z1: int,
    y0: int,
    y1: int,
    x0: int,
    x1: int,
    *,
    level: int = 0,
    max_workers: int = 8,
) -> np.ndarray:
    """Read a 3D CT crop from an OME-Zarr store, pre-warming chunks concurrently into cache.

    Uses ``info.inner_chunks`` on Zarr v3 ``sharding_indexed`` stores (e.g. Dec 23
    ``.vcd3d.zarr`` with ``1024^3`` shards and ``64^3`` inner chunks) and clamps every
    warm-up read strictly to ``[z0:z1, y0:y1, x0:x1]`` so no out-of-ROI/reserved voxel is read.
    """
    if z1 <= z0 or y1 <= y0 or x1 <= x0:
        return client.read_3d_box(z0, z1, y0, y1, x0, x1, level=level)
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
    if len(coords) > 1 and max_workers > 1:
        def _warm(idx: tuple[int, int, int]) -> None:
            iz, iy, ix = idx
            client.read_3d_box(
                max(z0, iz * cz),
                min((iz + 1) * cz, z1),
                max(y0, iy * cy),
                min((iy + 1) * cy, y1),
                max(x0, ix * cx),
                min((ix + 1) * cx, x1),
                level=level,
            )

        with ThreadPoolExecutor(max_workers=min(max_workers, len(coords))) as pool:
            list(pool.map(_warm, coords))
    return client.read_3d_box(z0, z1, y0, y1, x0, x1, level=level)


def load_tifxyz_any(path_or_s3: str | Path) -> TifxyzMesh:
    """Load a local tifxyz directory or fetch an S3 tifxyz prefix with disk caching."""
    p = Path(path_or_s3)
    if p.is_dir():
        return read_tifxyz(p)
    mesh, _ = fetch_tifxyz_from_s3(str(path_or_s3))
    return mesh


def _open_local_or_s3_volume(path_or_url: str | Path) -> Any:
    """Open a local ``.npy`` array, local Zarr store, or S3/HTTP Zarr store via ``S3ZarrClient``."""
    p_str = str(path_or_url)
    p = Path(p_str)
    if p.is_file() and p.suffix == ".npy":
        return np.load(str(p))
    if p.is_dir() and not (p_str.startswith("http://") or p_str.startswith("https://") or p_str.startswith("s3://")):
        import zarr

        store = zarr.open(str(p), mode="r")
        arr = store["0"] if hasattr(store, "__getitem__") and not hasattr(store, "ndim") else store
        return np.asarray(arr)
    return S3ZarrClient(p_str)


def snap_result_to_tifxyz(
    result: SnapResult,
    source_meta: dict[str, Any] | None = None,
    *,
    subdivision: int = 1,
    name: str | None = None,
) -> TifxyzMesh:
    """Convert a SnapResult into a VC3D-compliant TifxyzMesh (scale=[sx, sy], 2x3 bbox)."""
    meta = dict(source_meta or {})
    meta["format"] = "tifxyz"
    meta["type"] = "seg"
    if name:
        meta["name"] = name
    # Preserve VC3D [scale_x, scale_y] steps-per-voxel convention
    if "scale" in meta and isinstance(meta["scale"], (list, tuple)) and len(meta["scale"]) >= 2:
        sx, sy = float(meta["scale"][0]) * int(subdivision), float(meta["scale"][1]) * int(subdivision)
    else:
        step = max(estimate_grid_step(result.points_snapped, result.valid), 1e-6)
        sx = sy = 1.0 / step
    meta["scale"] = [sx, sy]
    meta["recto_snap"] = {
        "paper_threshold": float(result.paper_threshold),
        **result.diagnostics,
    }
    valid = result.valid
    pts = result.points_snapped
    return TifxyzMesh(
        x=np.where(valid, pts[..., 0], -1.0).astype(np.float32),
        y=np.where(valid, pts[..., 1], -1.0).astype(np.float32),
        z=np.where(valid, pts[..., 2], -1.0).astype(np.float32),
        mask=np.where(valid, 255, 0).astype(np.uint8),
        meta=meta,
    )


def snap_tifxyz_on_omezarr(
    tifxyz_path: str | Path,
    zarr_path_or_url: str,
    out_dir: str | Path,
    cfg: SnapConfig,
    *,
    dense_step_vox: float | None = None,
    row_slice: tuple[int, int] | None = None,
    col_slice: tuple[int, int] | None = None,
    roi_bounds_xyz: np.ndarray | None = None,
    repair_pockets: bool = False,
    tiled: bool = False,
    tile_size: int = 128,
    halo: int = 24,
    surface_pred_path_or_url: str | Path | None = None,
    surface_pred_zyx: Any = None,
    surface_pred_origin_xyz: np.ndarray | None = None,
    level: int = 0,
    max_workers: int = 8,
    scroll: str | None = None,
    volume_id: str | None = None,
    z_scale: float | str | None = None,
    z_offset: float | str | None = None,
    z_shape: int | None = None,
    reserved_purpose: str = "recto_snap",
) -> tuple[Path, SnapResult]:
    """End-to-end streaming OME-Zarr + tifxyz snapping pipeline writing VC3D-compliant output.

    Supports both single-crop execution and bounded-RAM tiled execution
    (``tiled=True`` via ``recto_snap.tiled.snap_surface_tiled``), optional neural
    surface-prediction guidance (``surface_pred_path_or_url`` or ``surface_pred_zyx``),
    and reserved-region enforcement when ``scroll`` is an eligible Grand Prize scroll.
    """
    mesh = load_tifxyz_any(tifxyz_path)
    pts = mesh.coords_xyz()
    valid = mesh.valid_mask()
    if row_slice is not None:
        pts = pts[row_slice[0] : row_slice[1]]
        valid = valid[row_slice[0] : row_slice[1]]
    if col_slice is not None:
        pts = pts[:, col_slice[0] : col_slice[1]]
        valid = valid[:, col_slice[0] : col_slice[1]]

    subdiv = 1
    if dense_step_vox is not None:
        pts, valid, subdiv = densify_grid(pts, dense_step_vox, valid)

    if not valid.any():
        raise ValueError("Selected tifxyz window has zero valid vertices")

    sp_source = surface_pred_zyx
    if sp_source is None and surface_pred_path_or_url is not None and cfg.w_surf_pred > 0.0:
        sp_source = _open_local_or_s3_volume(surface_pred_path_or_url)

    client = open_zarr_client(zarr_path_or_url)
    if int(level) < 0:
        raise ValueError(f"OME-Zarr pyramid level must be >= 0, got {level}")

    if tiled:
        from .tiled import snap_surface_tiled

        result = snap_surface_tiled(
            pts,
            client,
            origin_xyz=None,
            cfg=cfg,
            tile_size=int(tile_size),
            halo=int(halo),
            valid=valid,
            roi_bounds_xyz=roi_bounds_xyz,
            surface_pred_zyx=sp_source,
            surface_pred_origin_xyz=surface_pred_origin_xyz,
            repair_pockets=bool(repair_pockets),
            level=int(level),
            max_workers=int(max_workers),
            scroll=scroll,
            volume_id=volume_id,
            z_scale=z_scale,
            z_offset=z_offset,
            z_shape=z_shape,
            reserved_purpose=reserved_purpose,
        )
    else:
        shape_zyx = client.level_info(level).shape
        margin = int(math.ceil(cfg.reach_vox)) + 8
        vpts = pts[valid]
        lo = np.maximum(0, np.floor(vpts.min(axis=0) - margin).astype(int))
        hi = np.minimum(np.array(shape_zyx[::-1], dtype=int), np.ceil(vpts.max(axis=0) + margin).astype(int))
        if scroll is not None and is_eligible_scroll(scroll):
            if not volume_id:
                raise ReservedRegionError(
                    f"Eligible scroll '{scroll}' requires explicit volume_id for reserved-region enforcement."
                )
            if int(level) == 0:
                z0_l0, z1_l0 = int(lo[2]), int(hi[2])
            else:
                l0_z = int(client.level_info(0).shape[0])
                ratio_z = max(float(1 << int(level)), float(l0_z) / max(float(shape_zyx[0]), 1.0))
                z0_l0 = max(0, int(math.floor(float(lo[2]) * ratio_z)))
                z1_l0 = min(l0_z, int(math.ceil(float(hi[2]) * ratio_z)))
                if z1_l0 <= z0_l0:
                    z1_l0 = min(l0_z, z0_l0 + 1)
            assert_crop_allowed(
                scroll,
                volume_id,
                z0_l0,
                z1_l0,
                purpose=reserved_purpose,
                z_scale=z_scale,
                z_offset=z_offset,
                z_shape=z_shape,
            )
        vol = read_ct_crop_concurrent(
            client, int(lo[2]), int(hi[2]), int(lo[1]), int(hi[1]), int(lo[0]), int(hi[0]),
            level=level, max_workers=max_workers,
        )
        sp_crop: np.ndarray | None = None
        sp_org: np.ndarray | None = None
        if sp_source is not None and cfg.w_surf_pred > 0.0:
            if isinstance(sp_source, (S3ZarrClient, LocalZarrClient)):
                sp_crop = read_ct_crop_concurrent(
                    sp_source, int(lo[2]), int(hi[2]), int(lo[1]), int(hi[1]), int(lo[0]), int(hi[0]),
                    level=level, max_workers=max_workers,
                )
                sp_org = lo.astype(np.float64)
            else:
                sp_crop = np.asarray(sp_source)
                sp_org = (
                    np.zeros(3, dtype=np.float64)
                    if surface_pred_origin_xyz is None
                    else np.asarray(surface_pred_origin_xyz, dtype=np.float64)
                )

        if repair_pockets:
            result = repair_sheet_switches(
                pts, vol, lo.astype(np.float64), cfg,
                valid=valid, roi_bounds_xyz=roi_bounds_xyz,
                surface_pred_zyx=sp_crop, surface_pred_origin_xyz=sp_org,
            )
        else:
            result = snap_surface(
                pts, vol, lo.astype(np.float64), cfg,
                valid=valid, roi_bounds_xyz=roi_bounds_xyz,
                surface_pred_zyx=sp_crop, surface_pred_origin_xyz=sp_org,
            )

    out_mesh = snap_result_to_tifxyz(result, mesh.meta, subdivision=subdiv, name=Path(out_dir).name)
    saved = write_tifxyz(out_mesh, out_dir, overwrite=True)
    return saved, result


def _json_safe(obj: Any) -> Any:
    """Recursively convert NumPy scalars/arrays and non-finite floats into JSON-safe values."""
    if isinstance(obj, dict):
        return {str(k): _json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_json_safe(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return _json_safe(obj.tolist())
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


def _fsync_dir(path: Path) -> None:
    fd = os.open(path, os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def _fsync_tree(root: Path) -> None:
    for p in sorted(root.rglob("*")):
        if p.is_file():
            with p.open("rb") as f:
                os.fsync(f.fileno())
    for p in sorted(root.rglob("*"), reverse=True):
        if p.is_dir():
            _fsync_dir(p)
    _fsync_dir(root)


def _publish_dir_atomic(stage: Path, destination: Path, *, overwrite: bool = False) -> Path:
    """Atomically publish ``stage`` to ``destination`` (no-replace when ``overwrite=False``)."""
    from .villa_adapter import _rename_noreplace

    parent = destination.parent.resolve()
    dest = parent / destination.name
    _fsync_tree(stage)
    if not overwrite:
        _rename_noreplace(stage, dest)
        _fsync_dir(parent)
        return dest
    if not os.path.lexists(dest):
        _rename_noreplace(stage, dest)
        _fsync_dir(parent)
        return dest
    backup = Path(tempfile.mkdtemp(prefix=f".{dest.name}.backup-", dir=parent))
    shutil.rmtree(backup)
    dest.replace(backup)
    try:
        stage.replace(dest)
    except Exception:
        if not os.path.lexists(dest) and backup.exists():
            backup.replace(dest)
        raise
    _fsync_dir(parent)
    shutil.rmtree(backup, ignore_errors=True)
    return dest


def _points_to_tifxyz(
    pts_xyz: np.ndarray,
    valid: np.ndarray,
    *,
    scale_source_meta: dict[str, Any] | None = None,
    subdivision: int = 1,
    fallback_step_vox: float = 10.0,
    name: str | None = None,
    extra_meta: dict[str, Any] | None = None,
) -> TifxyzMesh:
    meta = dict(scale_source_meta or {})
    meta["format"] = "tifxyz"
    meta["type"] = "seg"
    if name:
        meta["name"] = name
    if "scale" in meta and isinstance(meta["scale"], (list, tuple)) and len(meta["scale"]) >= 2:
        sx, sy = float(meta["scale"][0]) * int(subdivision), float(meta["scale"][1]) * int(subdivision)
    else:
        step = estimate_grid_step(pts_xyz, valid) if int(np.sum(valid)) >= 2 else float(fallback_step_vox)
        if not (math.isfinite(step) and step > 1e-6):
            step = max(float(fallback_step_vox), 1e-6)
        sx = sy = 1.0 / step
    meta["scale"] = [sx, sy]
    if extra_meta:
        meta.update(_json_safe(extra_meta))
    v = np.asarray(valid, dtype=bool)
    p = np.asarray(pts_xyz, dtype=np.float32)
    return TifxyzMesh(
        x=np.where(v, p[..., 0], -1.0),
        y=np.where(v, p[..., 1], -1.0),
        z=np.where(v, p[..., 2], -1.0),
        mask=np.where(v, 255, 0).astype(np.uint8),
        meta=meta,
    )


def _winding_dirname(offset: int) -> str:
    if offset == 0:
        return "winding_00.tifxyz"
    if offset > 0:
        return f"winding_p{offset:02d}.tifxyz"
    return f"winding_m{abs(offset):02d}.tifxyz"


def _write_tifxyz_dir_verified(mesh: TifxyzMesh, target_dir: Path) -> Path:
    written = write_tifxyz(mesh, target_dir, overwrite=True)
    for fname in ("x.tif", "y.tif", "z.tif", "mask.tif"):
        arr = tifffile.imread(written / fname)
        if arr.shape != mesh.shape:
            raise IOError(f"Readback shape mismatch for {written / fname}: {arr.shape} != {mesh.shape}")
    return written


def grow_from_seed_on_zarr(
    zarr_path_or_url: str | Path,
    seed_xyz: tuple[float, float, float] | np.ndarray,
    out_dir: str | Path,
    cfg: GrowConfig,
    *,
    mode: str = "wavefront",
    level: int = 0,
    scroll: str | None = None,
    volume_id: str | None = None,
    z_scale: float | str | None = None,
    z_offset: float | str | None = None,
    z_shape: int | None = None,
    reserved_purpose: str = "recto_snap_grow",
    max_workers: int = 8,
    streamline_baseline: bool = False,
    overwrite: bool = False,
) -> tuple[Path, GrowResult, dict[str, Any]]:
    """Grow a single sheet from one 3D CT seed and atomically write a VC3D ``.tifxyz`` directory."""
    if int(level) < 0:
        raise ValueError(f"OME-Zarr pyramid level must be >= 0, got {level}")
    if mode not in ("wavefront", "cartesian"):
        raise ValueError(f"mode must be 'wavefront' or 'cartesian', got {mode!r}")
    dest = Path(out_dir)
    if not overwrite and os.path.lexists(dest):
        raise FileExistsError(f"Refusing to overwrite existing output directory: {dest}")

    client = open_zarr_client(zarr_path_or_url)
    shape_zyx = [int(v) for v in client.level_info(level).shape]
    if streamline_baseline:
        runner = grow_sheet_streamline_baseline
        tool_name = "grow_sheet_streamline_baseline"
        mode_name = "streamline_baseline"
    elif mode == "cartesian":
        runner = grow_sheet_from_seed
        tool_name = "grow_sheet_from_seed"
        mode_name = "ct_locked_front_march"
    else:
        runner = grow_sheet_wavefront
        tool_name = "grow_sheet_wavefront"
        mode_name = "wavefront"

    res = runner(
        np.asarray(seed_xyz, dtype=np.float64),
        client,
        origin_xyz=None,
        cfg=cfg,
        scroll=scroll,
        volume_id=volume_id,
        level=int(level),
        z_scale=z_scale,
        z_offset=z_offset,
        z_shape=z_shape,
        reserved_purpose=reserved_purpose,
        max_workers=int(max_workers),
    )

    extra_meta = {
        "base_shape_zyx": shape_zyx,
        "recto_snap_grow": {
            "tool": tool_name,
            "version": "2.0.0",
            "mode": mode_name,
            "level": int(level),
            "voxel_um": float(cfg.voxel_um),
            "generations": int(cfg.generations),
            "generations_u": int(cfg.resolved_gen_u),
            "generations_v": int(cfg.resolved_gen_v),
            "step_um": float(cfg.resolved_step_vox) * float(cfg.voxel_um),
            "seed_xyz": [float(v) for v in np.asarray(seed_xyz, dtype=np.float64)],
            "seed_locked_xyz": [float(v) for v in res.seed_locked_xyz],
            "paper_threshold": float(res.paper_threshold),
            "scroll": scroll,
            "volume_id": volume_id,
            "diagnostics": res.diagnostics,
        },
    }
    mesh = _points_to_tifxyz(
        res.points_xyz,
        res.valid,
        fallback_step_vox=cfg.resolved_step_vox,
        name=dest.name,
        extra_meta=extra_meta,
    )
    iso = compute_isometric_metrics(mesh, voxel_um=cfg.voxel_um, jump_factor=cfg.max_edge_factor)
    report = _json_safe(
        {
            "tool": "recto_snap_grow",
            "version": "2.0.0",
            "mode": mode_name,
            "out": str(dest),
            "level": int(level),
            "voxel_um": float(cfg.voxel_um),
            "generations": int(cfg.generations),
            "generations_u": int(cfg.resolved_gen_u),
            "generations_v": int(cfg.resolved_gen_v),
            "step_um": float(cfg.resolved_step_vox) * float(cfg.voxel_um),
            "seed_xyz": [float(v) for v in np.asarray(seed_xyz, dtype=np.float64)],
            "seed_locked_xyz": [float(v) for v in res.seed_locked_xyz],
            "shape_hw": list(mesh.shape),
            "valid_count": int(mesh.valid_mask().sum()),
            "valid_fraction": float(mesh.valid_mask().mean()),
            "paper_threshold": float(res.paper_threshold),
            "sde_auto_p95": iso["sde_auto_p95"],
            "sheet_jump_edges": iso["sheet_jump_edges"],
            "scroll": scroll,
            "volume_id": volume_id,
            "eligible_scroll": bool(scroll is not None and is_eligible_scroll(scroll)),
            "diagnostics": res.diagnostics,
        }
    )

    dest.parent.mkdir(parents=True, exist_ok=True)
    parent = dest.parent.resolve()
    with tempfile.TemporaryDirectory(prefix=f".{dest.name}.staging-", dir=parent) as tmp:
        stage = Path(tmp) / dest.name
        _write_tifxyz_dir_verified(mesh, stage)
        (stage / "grow_report.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        saved = _publish_dir_atomic(stage, dest, overwrite=overwrite)
    report["out"] = str(saved)
    return saved, res, report


def autofocus_on_zarr(
    mesh_path: str | Path,
    zarr_path_or_url: str | Path,
    out_dir: str | Path,
    cfg: AutoFocusConfig,
    *,
    row_slice: tuple[int, int] | None = None,
    col_slice: tuple[int, int] | None = None,
    level: int = 0,
    scroll: str | None = None,
    volume_id: str | None = None,
    z_scale: float | str | None = None,
    z_offset: float | str | None = None,
    z_shape: int | None = None,
    reserved_purpose: str = "recto_snap_autofocus",
    max_workers: int = 8,
    overwrite: bool = False,
) -> tuple[Path, AutoFocusResult, dict[str, Any]]:
    """Run CT-only bilayer recto auto-focus on a tifxyz surface and atomically write VC3D output."""
    if int(level) < 0:
        raise ValueError(f"OME-Zarr pyramid level must be >= 0, got {level}")
    dest = Path(out_dir)
    if not overwrite and os.path.lexists(dest):
        raise FileExistsError(f"Refusing to overwrite existing output directory: {dest}")

    from .villa_adapter import safe_ct_location

    mesh_in = load_tifxyz_any(mesh_path)
    pts = mesh_in.coords_xyz().astype(np.float64)
    valid = mesh_in.valid_mask()
    if row_slice is not None:
        pts = pts[row_slice[0] : row_slice[1]]
        valid = valid[row_slice[0] : row_slice[1]]
    if col_slice is not None:
        pts = pts[:, col_slice[0] : col_slice[1]]
        valid = valid[:, col_slice[0] : col_slice[1]]
    if not valid.any():
        raise ValueError("Selected --mesh window has zero valid vertices")

    client = open_zarr_client(zarr_path_or_url)
    shape_zyx = [int(v) for v in client.level_info(level).shape]

    af_res = autofocus_recto_surface(
        pts,
        valid,
        None,
        client,
        origin_xyz=None,
        cfg=cfg,
        scroll=scroll,
        volume_id=volume_id,
        level=int(level),
        z_scale=z_scale,
        z_offset=z_offset,
        z_shape=z_shape,
        reserved_purpose=reserved_purpose,
        max_workers=int(max_workers),
    )

    extra_meta = {
        "base_shape_zyx": shape_zyx,
        "recto_snap_autofocus": {
            "version": "2.0.0",
            "level": int(level),
            "voxel_um": float(cfg.voxel_um),
            "delta_max_um": float(cfg.delta_max_um),
            "slab_offsets_um": [float(v) for v in af_res.slab_offsets_um],
            "paper_threshold": float(af_res.paper_threshold),
            "scroll": scroll,
            "volume_id": volume_id,
            "diagnostics": af_res.diagnostics,
        },
    }
    out_mesh = _points_to_tifxyz(
        af_res.points_recto_xyz,
        af_res.valid,
        scale_source_meta=mesh_in.meta,
        name=dest.name,
        extra_meta=extra_meta,
    )
    iso = compute_isometric_metrics(out_mesh, voxel_um=cfg.voxel_um)
    report = _json_safe(
        {
            "tool": "recto_snap_autofocus",
            "version": "2.0.0",
            "out": str(dest),
            "ct": safe_ct_location(str(zarr_path_or_url)),
            "level": int(level),
            "voxel_um": float(cfg.voxel_um),
            "shape_hw": list(out_mesh.shape),
            "valid_count": int(out_mesh.valid_mask().sum()),
            "valid_fraction": float(out_mesh.valid_mask().mean()),
            "paper_threshold": float(af_res.paper_threshold),
            "slab_offsets_um": [float(v) for v in af_res.slab_offsets_um],
            "sde_auto_p95": iso["sde_auto_p95"],
            "sheet_jump_edges": iso["sheet_jump_edges"],
            "scroll": scroll,
            "volume_id": volume_id,
            "eligible_scroll": bool(scroll is not None and is_eligible_scroll(scroll)),
            "diagnostics": af_res.diagnostics,
        }
    )

    dest.parent.mkdir(parents=True, exist_ok=True)
    parent = dest.parent.resolve()
    with tempfile.TemporaryDirectory(prefix=f".{dest.name}.staging-", dir=parent) as tmp:
        stage = Path(tmp) / dest.name
        _write_tifxyz_dir_verified(out_mesh, stage)
        (stage / "autofocus_report.json").write_text(
            json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8"
        )
        saved = _publish_dir_atomic(stage, dest, overwrite=overwrite)
    report["out"] = str(saved)
    return saved, af_res, report


def foliate_on_zarr(
    zarr_path_or_url: str | Path,
    out_dir: str | Path,
    foliate_cfg: FoliateConfig,
    *,
    seed_xyz: tuple[float, float, float] | np.ndarray | None = None,
    init_mesh_path: str | Path | None = None,
    grow_cfg: GrowConfig | None = None,
    grow_mode: str = "wavefront",
    row_slice: tuple[int, int] | None = None,
    col_slice: tuple[int, int] | None = None,
    dense_step_vox: float | None = None,
    n_plus: int = 4,
    n_minus: int = 0,
    direction_sign: float = 1.0,
    level: int = 0,
    scroll: str | None = None,
    volume_id: str | None = None,
    z_scale: float | str | None = None,
    z_offset: float | str | None = None,
    z_shape: int | None = None,
    reserved_purpose: str = "recto_snap_foliate",
    max_workers: int = 8,
    overwrite: bool = False,
) -> tuple[Path, FoliateResult, dict[str, Any]]:
    """Foliate ``n_minus + 1 + n_plus`` wraps and atomically write per-winding VC3D ``.tifxyz`` + ``foliation_report.json``."""
    if (seed_xyz is None) == (init_mesh_path is None):
        raise ValueError("Specify exactly one of seed_xyz or init_mesh_path.")
    if int(level) < 0:
        raise ValueError(f"OME-Zarr pyramid level must be >= 0, got {level}")
    if int(n_plus) < 0 or int(n_minus) < 0:
        raise ValueError(f"n_plus and n_minus must be >= 0, got n_plus={n_plus}, n_minus={n_minus}")
    if grow_mode not in ("wavefront", "cartesian"):
        raise ValueError(f"grow_mode must be 'wavefront' or 'cartesian', got {grow_mode!r}")
    dest = Path(out_dir)
    if not overwrite and os.path.lexists(dest):
        raise FileExistsError(f"Refusing to overwrite existing output directory: {dest}")

    from .villa_adapter import safe_ct_location

    client = open_zarr_client(zarr_path_or_url)
    shape_zyx = [int(v) for v in client.level_info(level).shape]

    scale_meta: dict[str, Any] | None = None
    subdiv = 1
    grow_info: dict[str, Any] | None = None
    fallback_step_vox = max(1.0, 86.4 / float(foliate_cfg.voxel_um))

    if seed_xyz is not None:
        gcfg = grow_cfg or GrowConfig(voxel_um=foliate_cfg.voxel_um)
        fallback_step_vox = gcfg.resolved_step_vox
        seed_runner = grow_sheet_from_seed if grow_mode == "cartesian" else grow_sheet_wavefront
        g_res = seed_runner(
            np.asarray(seed_xyz, dtype=np.float64),
            client,
            origin_xyz=None,
            cfg=gcfg,
            scroll=scroll,
            volume_id=volume_id,
            level=int(level),
            z_scale=z_scale,
            z_offset=z_offset,
            z_shape=z_shape,
            reserved_purpose=reserved_purpose,
            max_workers=int(max_workers),
        )
        init_pts = g_res.points_xyz
        init_valid = g_res.valid
        init_normals = g_res.normals
        grow_info = {
            "mode": grow_mode,
            "seed_xyz": [float(v) for v in np.asarray(seed_xyz, dtype=np.float64)],
            "seed_locked_xyz": [float(v) for v in g_res.seed_locked_xyz],
            "generations": int(gcfg.generations),
            "generations_u": int(gcfg.resolved_gen_u),
            "generations_v": int(gcfg.resolved_gen_v),
            "step_um": float(gcfg.resolved_step_um),
            "paper_threshold": float(g_res.paper_threshold),
            "diagnostics": g_res.diagnostics,
        }
    else:
        assert init_mesh_path is not None
        mesh_in = load_tifxyz_any(init_mesh_path)
        init_pts = mesh_in.coords_xyz().astype(np.float64)
        init_valid = mesh_in.valid_mask()
        if row_slice is not None:
            init_pts = init_pts[row_slice[0] : row_slice[1]]
            init_valid = init_valid[row_slice[0] : row_slice[1]]
        if col_slice is not None:
            init_pts = init_pts[:, col_slice[0] : col_slice[1]]
            init_valid = init_valid[:, col_slice[0] : col_slice[1]]
        if dense_step_vox is not None:
            init_pts, init_valid, subdiv = densify_grid(init_pts, float(dense_step_vox), init_valid)
        if not init_valid.any():
            raise ValueError("Selected --init-mesh window has zero valid vertices")
        scale_meta = dict(mesh_in.meta)
        init_normals = None

    fol_res = foliate_windings(
        init_pts,
        client,
        origin_xyz=None,
        cfg=foliate_cfg,
        n_plus=int(n_plus),
        n_minus=int(n_minus),
        valid=init_valid,
        normals=init_normals,
        direction_sign=float(direction_sign),
        scroll=scroll,
        volume_id=volume_id,
        level=int(level),
        z_scale=z_scale,
        z_offset=z_offset,
        z_shape=z_shape,
        reserved_purpose=reserved_purpose,
        max_workers=int(max_workers),
    )

    pitch_finite = fol_res.pitch_field_um[np.isfinite(fol_res.pitch_field_um)]
    layer_summaries: list[dict[str, Any]] = []
    artifact_files: list[str] = []

    dest.parent.mkdir(parents=True, exist_ok=True)
    parent = dest.parent.resolve()
    with tempfile.TemporaryDirectory(prefix=f".{dest.name}.staging-", dir=parent) as tmp:
        stage = Path(tmp) / dest.name
        stage.mkdir(parents=True, exist_ok=True)

        for off, pts, vmask in zip(fol_res.layer_offsets, fol_res.layers_xyz, fol_res.valids):
            dirname = _winding_dirname(int(off))
            w_meta = {
                "base_shape_zyx": shape_zyx,
                "scroll_foliate": {
                    "version": "2.0.0",
                    "winding_offset": int(off),
                    "level": int(level),
                    "voxel_um": float(foliate_cfg.voxel_um),
                    "scroll": scroll,
                    "volume_id": volume_id,
                },
            }
            w_mesh = _points_to_tifxyz(
                pts,
                vmask,
                scale_source_meta=scale_meta,
                subdivision=subdiv,
                fallback_step_vox=fallback_step_vox,
                name=f"{dest.name}_{dirname[:-7]}",
                extra_meta=w_meta,
            )
            _write_tifxyz_dir_verified(w_mesh, stage / dirname)
            iso = compute_isometric_metrics(w_mesh, voxel_um=foliate_cfg.voxel_um, jump_factor=foliate_cfg.max_edge_factor)
            valid_w = w_mesh.valid_mask()
            if valid_w.any():
                wp = w_mesh.coords_xyz()[valid_w]
                bbox = [[float(v) for v in wp.min(axis=0)], [float(v) for v in wp.max(axis=0)]]
            else:
                bbox = [[0.0, 0.0, 0.0], [0.0, 0.0, 0.0]]
            layer_summaries.append(
                {
                    "offset": int(off),
                    "dirname": dirname,
                    "shape_hw": list(w_mesh.shape),
                    "valid_count": int(valid_w.sum()),
                    "valid_fraction": float(valid_w.mean()),
                    "bbox": bbox,
                    "sde_auto_p95": iso["sde_auto_p95"],
                    "sheet_jump_edges": iso["sheet_jump_edges"],
                }
            )
            artifact_files.append(dirname)

        report = _json_safe(
            {
                "tool": "recto_snap_foliate",
                "version": "2.0.0",
                "out": str(dest),
                "ct": safe_ct_location(str(zarr_path_or_url)),
                "level": int(level),
                "shape_zyx": shape_zyx,
                "voxel_um": float(foliate_cfg.voxel_um),
                "n_plus": int(n_plus),
                "n_minus": int(n_minus),
                "layer_offsets": [int(v) for v in fol_res.layer_offsets],
                "init_mode": "seed" if seed_xyz is not None else "mesh",
                "init_mesh": str(init_mesh_path) if init_mesh_path is not None else None,
                "grow": grow_info,
                "scroll": scroll,
                "volume_id": volume_id,
                "eligible_scroll": bool(scroll is not None and is_eligible_scroll(scroll)),
                "paper_threshold": float(fol_res.paper_threshold),
                "pitch_um_p05": float(np.percentile(pitch_finite, 5)) if pitch_finite.size else None,
                "pitch_um_median": float(np.median(pitch_finite)) if pitch_finite.size else None,
                "pitch_um_p95": float(np.percentile(pitch_finite, 95)) if pitch_finite.size else None,
                "layers": layer_summaries,
                "diagnostics": fol_res.diagnostics,
                "artifact_files": artifact_files + ["foliation_report.json"],
            }
        )
        (stage / "foliation_report.json").write_text(
            json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8"
        )
        saved = _publish_dir_atomic(stage, dest, overwrite=overwrite)
    report["out"] = str(saved)
    return saved, fol_res, report


def _assert_reserved_crop_l0(
    client: Any,
    z0_lvl: int,
    z1_lvl: int,
    *,
    level: int,
    scroll: str | None,
    volume_id: str | None,
    z_scale: float | str | None,
    z_offset: float | str | None,
    z_shape: int | None,
    purpose: str,
) -> None:
    if scroll is None or not is_eligible_scroll(scroll):
        return
    if not volume_id:
        raise ReservedRegionError(
            f"Eligible scroll '{scroll}' requires explicit volume_id for reserved-region enforcement."
        )
    if int(level) == 0:
        z0_l0, z1_l0 = int(z0_lvl), int(z1_lvl)
    else:
        l0_z = int(client.level_info(0).shape[0])
        lvl_z = int(client.level_info(level).shape[0])
        pow2 = 1 << int(level)
        if lvl_z > 0 and l0_z > 0:
            z0_l0 = max(0, min(int(z0_lvl) * pow2, (int(z0_lvl) * l0_z) // lvl_z))
            if int(z1_lvl) >= lvl_z:
                z1_l0 = l0_z
            else:
                ratio_z = max(float(pow2), float(l0_z) / float(lvl_z))
                z1_l0 = min(l0_z, int(math.ceil(float(z1_lvl) * ratio_z)))
        else:
            z0_l0 = max(0, int(z0_lvl) * pow2)
            z1_l0 = max(z0_l0 + 1, int(z1_lvl) * pow2)
        if z1_l0 <= z0_l0:
            z1_l0 = min(max(l0_z, z0_l0 + 1), z0_l0 + 1)
    assert_crop_allowed(
        scroll,
        volume_id,
        z0_l0,
        z1_l0,
        purpose=purpose,
        z_scale=z_scale,
        z_offset=z_offset,
        z_shape=z_shape,
    )


def phase3d_on_zarr(
    zarr_path_or_url: str | Path,
    out_dir: str | Path,
    cfg: PhaseFieldConfig,
    *,
    init_mesh_path: str | Path | None = None,
    crop_lo_xyz: tuple[int, int, int] | list[int] | np.ndarray | None = None,
    crop_hi_xyz: tuple[int, int, int] | list[int] | np.ndarray | None = None,
    row_slice: tuple[int, int] | None = None,
    col_slice: tuple[int, int] | None = None,
    dense_step_vox: float | None = None,
    n_plus: int = 4,
    n_minus: int = 0,
    n_wraps: int = 10,
    grid_hw: tuple[int, int] = (28, 28),
    surface_pred_path_or_url: str | Path | None = None,
    surface_pred_origin_xyz: np.ndarray | None = None,
    level: int = 0,
    scroll: str | None = None,
    volume_id: str | None = None,
    z_scale: float | str | None = None,
    z_offset: float | str | None = None,
    z_shape: int | None = None,
    reserved_purpose: str = "recto_snap_phase3d",
    max_workers: int = 8,
    overwrite: bool = False,
) -> tuple[Path, PhaseFoliateResult, dict[str, Any]]:
    """Run ScrollPhase3D (Mode A wrap-anchored or Mode B 0-click) and atomically write VC3D outputs."""
    cfg.validate()
    if int(level) < 0:
        raise ValueError(f"OME-Zarr pyramid level must be >= 0, got {level}")
    if (crop_lo_xyz is None) != (crop_hi_xyz is None):
        raise ValueError("Specify both crop_lo_xyz and crop_hi_xyz together (or neither in Mode A).")
    if init_mesh_path is None and crop_lo_xyz is None:
        raise ValueError("Specify either init_mesh_path (Mode A) or crop_lo_xyz + crop_hi_xyz (Mode B).")
    if init_mesh_path is not None and crop_lo_xyz is not None:
        raise ValueError("Specify either init_mesh_path (Mode A) or crop_lo_xyz + crop_hi_xyz (Mode B), not both.")
    if int(n_plus) < 0 or int(n_minus) < 0:
        raise ValueError(f"n_plus and n_minus must be >= 0, got n_plus={n_plus}, n_minus={n_minus}")
    if int(n_wraps) < 1:
        raise ValueError(f"n_wraps must be >= 1, got {n_wraps}")
    dest = Path(out_dir)
    if not overwrite and os.path.lexists(dest):
        raise FileExistsError(f"Refusing to overwrite existing output directory: {dest}")

    from .villa_adapter import safe_ct_location

    client = open_zarr_client(zarr_path_or_url)
    shape_zyx = [int(v) for v in client.level_info(level).shape]

    scale_meta: dict[str, Any] | None = None
    subdiv = 1
    init_pts: np.ndarray | None = None
    init_valid: np.ndarray | None = None
    fallback_step_vox = max(1.0, 86.4 / float(cfg.voxel_um))

    if init_mesh_path is not None:
        mesh_in = load_tifxyz_any(init_mesh_path)
        init_pts = mesh_in.coords_xyz().astype(np.float64)
        init_valid = mesh_in.valid_mask()
        if row_slice is not None:
            init_pts = init_pts[row_slice[0] : row_slice[1]]
            init_valid = init_valid[row_slice[0] : row_slice[1]]
        if col_slice is not None:
            init_pts = init_pts[:, col_slice[0] : col_slice[1]]
            init_valid = init_valid[:, col_slice[0] : col_slice[1]]
        if dense_step_vox is not None:
            init_pts, init_valid, subdiv = densify_grid(init_pts, float(dense_step_vox), init_valid)
        if not init_valid.any():
            raise ValueError("Selected --init-mesh window has zero valid vertices")
        scale_meta = dict(mesh_in.meta)

    # Resolve crop box for fail-closed check (and optional surface-pred cropping) BEFORE any CT/SP reads.
    if crop_lo_xyz is not None and crop_hi_xyz is not None:
        lo_box = np.maximum(0, np.asarray(crop_lo_xyz, dtype=int))
        hi_box = np.minimum(np.array(shape_zyx[::-1], dtype=int), np.asarray(crop_hi_xyz, dtype=int))
    else:
        assert init_pts is not None and init_valid is not None
        n_in = compute_smooth_normals(init_pts, init_valid, sigma_cells=2.5)
        n_in = n_in / np.maximum(np.linalg.norm(n_in, axis=-1, keepdims=True), 1e-12)
        vpts = init_pts[init_valid]
        vnrm = n_in[init_valid]
        reach_p = (float(n_plus) + 1.2) * (160.0 / float(cfg.voxel_um))
        reach_m = (float(n_minus) + 1.2) * (160.0 / float(cfg.voxel_um))
        bb = np.concatenate([vpts - reach_m * vnrm, vpts + reach_p * vnrm], axis=0)
        lo_box = np.maximum(0, np.floor(bb.min(axis=0) - 24.0).astype(int))
        hi_box = np.minimum(np.array(shape_zyx[::-1], dtype=int), np.ceil(bb.max(axis=0) + 24.0).astype(int))
    if (hi_box <= lo_box).any():
        raise ValueError(f"Empty crop box lo={lo_box.tolist()} hi={hi_box.tolist()}")

    _assert_reserved_crop_l0(
        client,
        int(lo_box[2]),
        int(hi_box[2]),
        level=int(level),
        scroll=scroll,
        volume_id=volume_id,
        z_scale=z_scale,
        z_offset=z_offset,
        z_shape=z_shape,
        purpose=reserved_purpose,
    )

    # Optional sheet-surface probability volume (zero ink detection anywhere).
    sp_arr: np.ndarray | None = None
    sp_org: np.ndarray | None = None
    want_sp = surface_pred_path_or_url is not None and (
        float(cfg.w_surface_pred) > 0.0 or cfg.surface_pred_mode == "neural_only"
    )
    if want_sp:
        sp_src = _open_local_or_s3_volume(surface_pred_path_or_url)
        if isinstance(sp_src, (S3ZarrClient, LocalZarrClient)):
            sp_arr = read_ct_crop_concurrent(
                sp_src,
                int(lo_box[2]),
                int(hi_box[2]),
                int(lo_box[1]),
                int(hi_box[1]),
                int(lo_box[0]),
                int(hi_box[0]),
                level=int(level),
                max_workers=int(max_workers),
            )
            sp_org = lo_box.astype(np.float64)
        else:
            sp_arr = np.asarray(sp_src)
            sp_org = (
                np.zeros(3, dtype=np.float64)
                if surface_pred_origin_xyz is None
                else np.asarray(surface_pred_origin_xyz, dtype=np.float64)
            )

    pf_res = foliate_phase_3d(
        client,
        origin_xyz=None,
        cfg=cfg,
        init_points_xyz=init_pts,
        valid=init_valid,
        n_plus=int(n_plus),
        n_minus=int(n_minus),
        n_wraps=int(n_wraps),
        grid_hw=(int(grid_hw[0]), int(grid_hw[1])),
        crop_lo_xyz=lo_box if init_pts is None else None,
        crop_hi_xyz=hi_box if init_pts is None else None,
        surface_pred_zyx=sp_arr,
        surface_pred_origin_xyz=sp_org,
        scroll=scroll,
        volume_id=volume_id,
        level=int(level),
        z_scale=z_scale,
        z_offset=z_offset,
        z_shape=z_shape,
        reserved_purpose=reserved_purpose,
        max_workers=int(max_workers),
    )

    layer_summaries: list[dict[str, Any]] = []
    artifact_files: list[str] = []
    dest.parent.mkdir(parents=True, exist_ok=True)
    parent = dest.parent.resolve()
    with tempfile.TemporaryDirectory(prefix=f".{dest.name}.staging-", dir=parent) as tmp:
        stage = Path(tmp) / dest.name
        stage.mkdir(parents=True, exist_ok=True)

        for off, phase_lvl, pts, vmask in zip(
            pf_res.layer_offsets, pf_res.layer_phase_levels, pf_res.layers_xyz, pf_res.valids
        ):
            dirname = _winding_dirname(int(off))
            w_meta = {
                "base_shape_zyx": shape_zyx,
                "scroll_foliate_phase3d": {
                    "version": "3.0.0",
                    "mode": pf_res.mode,
                    "winding_offset": int(off),
                    "phase_level": float(phase_lvl),
                    "level": int(level),
                    "voxel_um": float(cfg.voxel_um),
                    "scroll": scroll,
                    "volume_id": volume_id,
                },
            }
            w_mesh = _points_to_tifxyz(
                pts,
                vmask,
                scale_source_meta=scale_meta,
                subdivision=subdiv,
                fallback_step_vox=fallback_step_vox,
                name=f"{dest.name}_{dirname[:-7]}",
                extra_meta=w_meta,
            )
            _write_tifxyz_dir_verified(w_mesh, stage / dirname)
            iso = compute_isometric_metrics(w_mesh, voxel_um=cfg.voxel_um, jump_factor=cfg.max_edge_factor)
            valid_w = w_mesh.valid_mask()
            if valid_w.any():
                wp = w_mesh.coords_xyz()[valid_w]
                bbox = [[float(v) for v in wp.min(axis=0)], [float(v) for v in wp.max(axis=0)]]
            else:
                bbox = [[0.0, 0.0, 0.0], [0.0, 0.0, 0.0]]
            layer_summaries.append(
                {
                    "offset": int(off),
                    "phase_level": float(phase_lvl),
                    "dirname": dirname,
                    "shape_hw": list(w_mesh.shape),
                    "valid_count": int(valid_w.sum()),
                    "valid_fraction": float(valid_w.mean()),
                    "bbox": bbox,
                    "sde_auto_p95": iso["sde_auto_p95"],
                    "sheet_jump_edges": iso["sheet_jump_edges"],
                }
            )
            artifact_files.append(dirname)

        report = _json_safe(
            {
                "tool": "recto_snap_phase3d",
                "version": "3.0.0",
                "mode": pf_res.mode,
                "out": str(dest),
                "ct": safe_ct_location(str(zarr_path_or_url)),
                "level": int(level),
                "shape_zyx": shape_zyx,
                "crop_lo_xyz": lo_box.tolist(),
                "crop_hi_xyz": hi_box.tolist(),
                "voxel_um": float(cfg.voxel_um),
                "n_plus": int(n_plus),
                "n_minus": int(n_minus),
                "n_wraps": int(n_wraps),
                "layer_offsets": [int(v) for v in pf_res.layer_offsets],
                "layer_phase_levels": [float(v) for v in pf_res.layer_phase_levels],
                "m0_um": float(pf_res.phase_result.m0_um),
                "paper_threshold": float(pf_res.paper_threshold),
                "surface_pred_used": bool(want_sp),
                "scroll": scroll,
                "volume_id": volume_id,
                "eligible_scroll": bool(scroll is not None and is_eligible_scroll(scroll)),
                "layers": layer_summaries,
                "diagnostics": pf_res.diagnostics,
                "artifact_files": artifact_files + ["phase3d_report.json"],
            }
        )
        (stage / "phase3d_report.json").write_text(
            json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8"
        )
        saved = _publish_dir_atomic(stage, dest, overwrite=overwrite)
    report["out"] = str(saved)
    return saved, pf_res, report


def refine_on_zarr(
    mesh_path: str | Path,
    zarr_path_or_url: str | Path,
    out_dir: str | Path,
    cfg: MultiscaleRefineConfig,
    *,
    row_slice: tuple[int, int] | None = None,
    col_slice: tuple[int, int] | None = None,
    scroll: str | None = None,
    volume_id: str | None = None,
    z_scale: float | str | None = None,
    z_offset: float | str | None = None,
    z_shape: int | None = None,
    reserved_purpose: str = "recto_snap_refine",
    max_workers: int = 8,
    use_native: bool = True,
    overwrite: bool = False,
) -> tuple[Path, MultiscaleRefineResult, dict[str, Any]]:
    """Run sparse-ribbon coarse-to-fine refinement (raw CT only) and atomically write VC3D output."""
    cfg.validate()
    dest = Path(out_dir)
    if not overwrite and os.path.lexists(dest):
        raise FileExistsError(f"Refusing to overwrite existing output directory: {dest}")

    from .villa_adapter import safe_ct_location

    if scroll is not None and is_eligible_scroll(scroll) and not volume_id:
        raise ReservedRegionError(
            f"Eligible scroll '{scroll}' requires explicit volume_id for reserved-region enforcement."
        )

    mesh_in = load_tifxyz_any(mesh_path)
    pts = mesh_in.coords_xyz().astype(np.float64)
    valid = mesh_in.valid_mask()
    if row_slice is not None:
        pts = pts[row_slice[0] : row_slice[1]]
        valid = valid[row_slice[0] : row_slice[1]]
    if col_slice is not None:
        pts = pts[:, col_slice[0] : col_slice[1]]
        valid = valid[:, col_slice[0] : col_slice[1]]
    if not valid.any():
        raise ValueError("Selected --mesh window has zero valid vertices")

    client = open_zarr_client(zarr_path_or_url)
    fine_shape_zyx = [int(v) for v in client.level_info(cfg.fine_level).shape]

    ref_res = refine_surface_coarse_to_fine(
        pts,
        valid,
        client,
        origin_fine_xyz=None,
        cfg=cfg,
        origin_coarse_xyz=None,
        scroll=scroll,
        volume_id=volume_id,
        z_scale=z_scale,
        z_offset=z_offset,
        z_shape=z_shape,
        reserved_purpose=reserved_purpose,
        max_workers=int(max_workers),
        use_native=bool(use_native),
    )

    extra_meta = {
        "base_shape_zyx": fine_shape_zyx,
        "recto_snap_refine": {
            "version": "3.0.0",
            "coarse_level": int(cfg.coarse_level),
            "fine_level": int(cfg.fine_level),
            "coarse_voxel_um": float(cfg.coarse_voxel_um),
            "fine_voxel_um": float(cfg.fine_voxel_um),
            "fiber_frame_mode": cfg.fiber_frame_mode,
            "slab_offsets_um": [float(v) for v in ref_res.slab_offsets_um],
            "paper_threshold": float(ref_res.paper_threshold),
            "scroll": scroll,
            "volume_id": volume_id,
            "diagnostics": ref_res.diagnostics,
        },
    }
    out_mesh = _points_to_tifxyz(
        ref_res.points_refined_xyz,
        ref_res.valid,
        scale_source_meta=None,
        fallback_step_vox=max(1.0, 9.6 / float(cfg.fine_voxel_um)),
        name=dest.name,
        extra_meta=extra_meta,
    )
    iso = compute_isometric_metrics(out_mesh, voxel_um=cfg.fine_voxel_um, jump_factor=cfg.max_edge_factor)
    report = _json_safe(
        {
            "tool": "recto_snap_refine",
            "version": "3.0.0",
            "out": str(dest),
            "ct": safe_ct_location(str(zarr_path_or_url)),
            "coarse_level": int(cfg.coarse_level),
            "fine_level": int(cfg.fine_level),
            "coarse_voxel_um": float(cfg.coarse_voxel_um),
            "fine_voxel_um": float(cfg.fine_voxel_um),
            "fine_shape_zyx": fine_shape_zyx,
            "fiber_frame_mode": cfg.fiber_frame_mode,
            "shape_hw": list(out_mesh.shape),
            "valid_count": int(out_mesh.valid_mask().sum()),
            "valid_fraction": float(out_mesh.valid_mask().mean()),
            "paper_threshold": float(ref_res.paper_threshold),
            "slab_offsets_um": [float(v) for v in ref_res.slab_offsets_um],
            "sde_auto_p95": iso["sde_auto_p95"],
            "sheet_jump_edges": iso["sheet_jump_edges"],
            "scroll": scroll,
            "volume_id": volume_id,
            "eligible_scroll": bool(scroll is not None and is_eligible_scroll(scroll)),
            "diagnostics": ref_res.diagnostics,
        }
    )

    dest.parent.mkdir(parents=True, exist_ok=True)
    parent = dest.parent.resolve()
    with tempfile.TemporaryDirectory(prefix=f".{dest.name}.staging-", dir=parent) as tmp:
        stage = Path(tmp) / dest.name
        _write_tifxyz_dir_verified(out_mesh, stage)
        (stage / "refine_report.json").write_text(
            json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8"
        )
        saved = _publish_dir_atomic(stage, dest, overwrite=overwrite)
    report["out"] = str(saved)
    return saved, ref_res, report


def atlas_on_zarr(
    zarr_path_or_url: str | Path,
    seed_xyz: tuple[float, float, float] | np.ndarray,
    out_dir: str | Path,
    cfg: AtlasConfig,
    *,
    extra_seeds_xyz: list[tuple[float, float, float]] | None = None,
    level: int = 0,
    scroll: str | None = None,
    volume_id: str | None = None,
    z_scale: float | str | None = None,
    z_offset: float | str | None = None,
    z_shape: int | None = None,
    reserved_purpose: str = "recto_snap_atlas",
    max_workers: int = 8,
    refine_l1: bool | None = None,
    refine_cfg: MultiscaleRefineConfig | None = None,
    use_native: bool = True,
    overwrite: bool = False,
) -> tuple[Path, AtlasResult, dict[str, Any]]:
    """Grow a multi-tile ScrollAtlas (raw CT only) and atomically write VC3D output + ``atlas_report.json``."""
    cfg.validate()
    if int(level) < 0:
        raise ValueError(f"OME-Zarr pyramid level must be >= 0, got {level}")
    dest = Path(out_dir)
    if not overwrite and os.path.lexists(dest):
        raise FileExistsError(f"Refusing to overwrite existing output directory: {dest}")

    from .villa_adapter import safe_ct_location

    if scroll is not None and is_eligible_scroll(scroll) and not volume_id:
        raise ReservedRegionError(
            f"Eligible scroll '{scroll}' requires explicit volume_id for reserved-region enforcement."
        )

    client = open_zarr_client(zarr_path_or_url)
    shape_zyx = [int(v) for v in client.level_info(level).shape]

    ares = grow_sheet_atlas(
        np.asarray(seed_xyz, dtype=np.float64),
        client,
        origin_xyz=None,
        cfg=cfg,
        extra_seeds_xyz=[np.asarray(s, dtype=np.float64) for s in extra_seeds_xyz] if extra_seeds_xyz else None,
        scroll=scroll,
        volume_id=volume_id,
        level=int(level),
        z_scale=z_scale,
        z_offset=z_offset,
        z_shape=z_shape,
        reserved_purpose=reserved_purpose,
        max_workers=int(max_workers),
        refine_l1=refine_l1,
        refine_cfg=refine_cfg,
        use_native=bool(use_native),
    )

    extra_meta = {
        "base_shape_zyx": shape_zyx,
        "recto_snap_atlas": {
            "version": "3.0.0",
            "level": int(level),
            "voxel_um": float(cfg.voxel_um),
            "step_um": float(cfg.resolved_step_vox) * float(cfg.voxel_um),
            "tile_size": int(cfg.tile_size),
            "halo": int(cfg.halo),
            "auto_branch": bool(cfg.auto_branch),
            "phase_lock": bool(cfg.phase_lock),
            "seed_xyz": [float(v) for v in np.asarray(seed_xyz, dtype=np.float64)],
            "seed_locked_xyz": [float(v) for v in ares.seed_locked_xyz],
            "paper_threshold": float(ares.paper_threshold),
            "scroll": scroll,
            "volume_id": volume_id,
            "diagnostics": ares.diagnostics,
        },
    }
    mesh = _points_to_tifxyz(
        ares.points_xyz,
        ares.valid,
        fallback_step_vox=cfg.resolved_step_vox,
        name=dest.name,
        extra_meta=extra_meta,
    )
    iso = compute_isometric_metrics(mesh, voxel_um=cfg.voxel_um, jump_factor=cfg.max_edge_factor)
    tile_records = [
        {
            "tile_id": int(t.tile_id),
            "tile_rc": [int(t.tile_rc[0]), int(t.tile_rc[1])],
            "row_slice": [int(t.row_slice[0]), int(t.row_slice[1])],
            "col_slice": [int(t.col_slice[0]), int(t.col_slice[1])],
            "seed_kind": str(t.seed_kind),
            "n_anchors": int(t.n_anchors),
            "n_high_conf": int(t.n_high_conf),
            "n_auto_branches_spawned": int(t.n_auto_branches_spawned),
            "wall_s": float(t.wall_s),
        }
        for t in ares.tiles
    ]
    report = _json_safe(
        {
            "tool": "recto_snap_atlas",
            "version": "3.0.0",
            "out": str(dest),
            "ct": safe_ct_location(str(zarr_path_or_url)),
            "level": int(level),
            "shape_zyx": shape_zyx,
            "voxel_um": float(cfg.voxel_um),
            "step_um": float(cfg.resolved_step_vox) * float(cfg.voxel_um),
            "tile_size": int(cfg.tile_size),
            "halo": int(cfg.halo),
            "auto_branch": bool(cfg.auto_branch),
            "phase_lock": bool(cfg.phase_lock),
            "seed_xyz": [float(v) for v in np.asarray(seed_xyz, dtype=np.float64)],
            "seed_locked_xyz": [float(v) for v in ares.seed_locked_xyz],
            "shape_hw": list(mesh.shape),
            "valid_count": int(mesh.valid_mask().sum()),
            "valid_fraction": float(mesh.valid_mask().mean()),
            "n_tiles": len(tile_records),
            "tiles": tile_records,
            "has_refined": ares.refined is not None,
            "refined_dirname": "refined.tifxyz" if ares.refined is not None else None,
            "has_phase_field": ares.phase_field is not None,
            "paper_threshold": float(ares.paper_threshold),
            "sde_auto_p95": iso["sde_auto_p95"],
            "sheet_jump_edges": iso["sheet_jump_edges"],
            "scroll": scroll,
            "volume_id": volume_id,
            "eligible_scroll": bool(scroll is not None and is_eligible_scroll(scroll)),
            "diagnostics": ares.diagnostics,
        }
    )

    dest.parent.mkdir(parents=True, exist_ok=True)
    parent = dest.parent.resolve()
    with tempfile.TemporaryDirectory(prefix=f".{dest.name}.staging-", dir=parent) as tmp:
        stage = Path(tmp) / dest.name
        _write_tifxyz_dir_verified(mesh, stage)
        if ares.refined is not None:
            rcfg = refine_cfg or cfg.refine_cfg or MultiscaleRefineConfig()
            ref_shape_zyx = [int(v) for v in client.level_info(rcfg.fine_level).shape]
            ref_mesh = _points_to_tifxyz(
                ares.refined.points_refined_xyz,
                ares.refined.valid,
                scale_source_meta=None,
                fallback_step_vox=max(1.0, 9.6 / float(rcfg.fine_voxel_um)),
                name=f"{dest.name}_refined",
                extra_meta={
                    "base_shape_zyx": ref_shape_zyx,
                    "recto_snap_refine": {
                        "version": "3.0.0",
                        "coarse_level": int(rcfg.coarse_level),
                        "fine_level": int(rcfg.fine_level),
                        "fine_voxel_um": float(rcfg.fine_voxel_um),
                        "diagnostics": ares.refined.diagnostics,
                    },
                },
            )
            _write_tifxyz_dir_verified(ref_mesh, stage / "refined.tifxyz")
        (stage / "atlas_report.json").write_text(
            json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8"
        )
        saved = _publish_dir_atomic(stage, dest, overwrite=overwrite)
    report["out"] = str(saved)
    return saved, ares, report


def _air_control_dirname(depth: float) -> str:
    mag = f"{abs(float(depth)):.1f}".replace(".", "p")
    if depth > 0:
        return f"air_control_p{mag}.tifxyz"
    if depth < 0:
        return f"air_control_m{mag}.tifxyz"
    return f"air_control_{mag}.tifxyz"


def slab_phase_on_zarr(
    zarr_path_or_url: str | Path,
    out_dir: str | Path,
    cfg: SlabPhaseConfig | None = None,
    *,
    crop_lo_xyz: tuple[int, int, int] | list[int] | np.ndarray,
    crop_hi_xyz: tuple[int, int, int] | list[int] | np.ndarray,
    n_wraps: int = 16,
    grid_hw: tuple[int, int] | None = None,
    level: int = 0,
    voxel_um: float = 9.362,
    min_layer_separation_um: float = 26.0,
    max_hop_um: float = 360.0,
    centerline_lock_um: float = 28.0,
    max_edge_factor: float = 2.0,
    max_cache_mb: float = 256.0,
    max_workers: int = 8,
    scroll: str | None = None,
    volume_id: str | None = None,
    z_scale: float | str | None = None,
    z_offset: float | str | None = None,
    z_shape: int | None = None,
    reserved_purpose: str = "recto_snap_slab_phase",
    use_native: bool = True,
    overwrite: bool = False,
) -> tuple[Path, SlabMultiScrollResult, dict[str, Any]]:
    """Run 0-click Nyquist-safe multi-slab winding phase foliation (geometry-only, zero ink detection)."""
    if int(level) < 0:
        raise ValueError(f"OME-Zarr pyramid level must be >= 0, got {level}")
    if int(n_wraps) < 1:
        raise ValueError(f"n_wraps must be >= 1, got {n_wraps}")
    lo_raw = np.asarray(crop_lo_xyz, dtype=int)
    hi_raw = np.asarray(crop_hi_xyz, dtype=int)
    if lo_raw.shape != (3,) or hi_raw.shape != (3,):
        raise ValueError("crop_lo_xyz and crop_hi_xyz must each contain exactly 3 integer coordinates (x, y, z).")
    if (hi_raw <= lo_raw).any():
        raise ValueError(f"Empty crop box lo={lo_raw.tolist()} hi={hi_raw.tolist()}")
    dest = Path(out_dir)
    if not overwrite and os.path.lexists(dest):
        raise FileExistsError(f"Refusing to overwrite existing output directory: {dest}")

    scfg = cfg or SlabPhaseConfig(
        voxel_um=float(voxel_um),
        min_wrap_pitch_um=84.0,
        nyquist_ratio=0.45,
        target_pde_um=37.45,
        slab_overlap_frac=0.30,
        max_slab_voxels=650_000,
        use_native=bool(use_native),
    )
    scfg.validate()

    from .villa_adapter import safe_ct_location

    client = open_zarr_client(zarr_path_or_url)
    shape_zyx = [int(v) for v in client.level_info(int(level)).shape]
    lo_box = np.maximum(0, lo_raw)
    hi_box = np.minimum(np.array(shape_zyx[::-1], dtype=int), hi_raw)
    if (hi_box <= lo_box).any():
        raise ValueError(f"Empty clamped crop box lo={lo_box.tolist()} hi={hi_box.tolist()} for shape={shape_zyx}")

    # Fail-closed level-0-scaled reserved check across the FULL stitched Z-span BEFORE any CT read.
    _assert_reserved_crop_l0(
        client,
        int(lo_box[2]),
        int(hi_box[2]),
        level=int(level),
        scroll=scroll,
        volume_id=volume_id,
        z_scale=z_scale,
        z_offset=z_offset,
        z_shape=z_shape,
        purpose=reserved_purpose,
    )

    ms_res = extract_slabbed_multiscroll_wraps(
        client,
        lo_box,
        hi_box,
        n_wraps=int(n_wraps),
        grid_hw=(int(grid_hw[0]), int(grid_hw[1])) if grid_hw is not None else None,
        slab_cfg=scfg,
        origin_xyz=None,
        level=int(level),
        voxel_um=float(voxel_um),
        min_layer_separation_um=float(min_layer_separation_um),
        max_hop_um=float(max_hop_um),
        centerline_lock_um=float(centerline_lock_um),
        max_edge_factor=float(max_edge_factor),
        max_cache_mb=float(max_cache_mb),
        max_workers=int(max_workers),
        scroll=scroll,
        volume_id=volume_id,
        z_scale=z_scale,
        z_offset=z_offset,
        z_shape=z_shape,
        reserved_purpose=reserved_purpose,
        use_native=bool(use_native),
    )

    fallback_step_vox = max(1.0, 153.6 / max(float(voxel_um), 1e-6))
    layer_summaries: list[dict[str, Any]] = []
    artifact_files: list[str] = []
    dest.parent.mkdir(parents=True, exist_ok=True)
    parent = dest.parent.resolve()
    with tempfile.TemporaryDirectory(prefix=f".{dest.name}.staging-", dir=parent) as tmp:
        stage = Path(tmp) / dest.name
        stage.mkdir(parents=True, exist_ok=True)

        for off, phase_lvl, area_cm2, pts, vmask in zip(
            ms_res.layer_offsets,
            ms_res.layer_phase_levels,
            ms_res.per_wrap_area_cm2,
            ms_res.layers_xyz,
            ms_res.valids,
        ):
            dirname = _winding_dirname(int(off))
            w_meta = {
                "base_shape_zyx": shape_zyx,
                "scroll_foliate_slab_phase": {
                    "version": "4.0.0",
                    "winding_offset": int(off),
                    "phase_level": float(phase_lvl),
                    "area_cm2": float(area_cm2),
                    "level": int(level),
                    "voxel_um": float(voxel_um),
                    "scroll": scroll,
                    "volume_id": volume_id,
                    "ink_detection_performed": False,
                },
            }
            w_mesh = _points_to_tifxyz(
                pts,
                vmask,
                fallback_step_vox=fallback_step_vox,
                name=f"{dest.name}_{dirname[:-7]}",
                extra_meta=w_meta,
            )
            _write_tifxyz_dir_verified(w_mesh, stage / dirname)
            iso = compute_isometric_metrics(w_mesh, voxel_um=voxel_um, jump_factor=max_edge_factor)
            valid_w = w_mesh.valid_mask()
            if valid_w.any():
                wp = w_mesh.coords_xyz()[valid_w]
                bbox = [[float(v) for v in wp.min(axis=0)], [float(v) for v in wp.max(axis=0)]]
            else:
                bbox = [[0.0, 0.0, 0.0], [0.0, 0.0, 0.0]]
            layer_summaries.append(
                {
                    "offset": int(off),
                    "phase_level": float(phase_lvl),
                    "area_cm2": float(area_cm2),
                    "dirname": dirname,
                    "shape_hw": list(w_mesh.shape),
                    "valid_count": int(valid_w.sum()),
                    "valid_fraction": float(valid_w.mean()),
                    "bbox": bbox,
                    "sde_auto_p95": iso["sde_auto_p95"],
                    "sheet_jump_edges": iso["sheet_jump_edges"],
                }
            )
            artifact_files.append(dirname)

        report = _json_safe(
            {
                "tool": "recto_snap_slab_phase",
                "version": "4.0.0",
                "out": str(dest),
                "ct": safe_ct_location(str(zarr_path_or_url)),
                "level": int(level),
                "shape_zyx": shape_zyx,
                "crop_lo_xyz": lo_box.tolist(),
                "crop_hi_xyz": hi_box.tolist(),
                "voxel_um": float(voxel_um),
                "n_wraps": int(n_wraps),
                "layer_offsets": [int(v) for v in ms_res.layer_offsets],
                "layer_phase_levels": [float(v) for v in ms_res.layer_phase_levels],
                "n_slabs": int(len(ms_res.slab_phase.slabs)),
                "pde_level": int(ms_res.slab_phase.pde_level),
                "pde_stride": int(ms_res.slab_phase.pde_stride),
                "pde_vox_um": float(ms_res.slab_phase.pde_vox_um),
                "m0_um": float(ms_res.slab_phase.m0_um),
                "paper_threshold": float(ms_res.paper_threshold),
                "total_area_cm2": float(ms_res.total_area_cm2),
                "per_wrap_area_cm2": [float(a) for a in ms_res.per_wrap_area_cm2],
                "ink_detection_performed": False,
                "scroll": scroll,
                "volume_id": volume_id,
                "eligible_scroll": bool(scroll is not None and is_eligible_scroll(scroll)),
                "layers": layer_summaries,
                "diagnostics": ms_res.diagnostics,
                "artifact_files": artifact_files + ["slab_phase_report.json"],
            }
        )
        (stage / "slab_phase_report.json").write_text(
            json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8"
        )
        saved = _publish_dir_atomic(stage, dest, overwrite=overwrite)
    report["out"] = str(saved)
    return saved, ms_res, report


def book_peel_on_zarr(
    zarr_path_or_url: str | Path,
    out_dir: str | Path,
    *,
    seed_xyz: tuple[float, float, float] | list[float] | np.ndarray | None = None,
    base_mesh_path: str | Path | None = None,
    wrap_offsets: tuple[int, ...] | list[int] = (-2, -1, 0, 1, 2),
    slab_cfg: SlabPhaseConfig | None = None,
    atlas_cfg: AtlasConfig | None = None,
    row_slice: tuple[int, int] | None = None,
    col_slice: tuple[int, int] | None = None,
    dense_step_vox: float | None = None,
    level: int = 0,
    voxel_um: float = 9.6,
    min_layer_separation_um: float = 28.0,
    max_hop_um: float = 360.0,
    centerline_lock_um: float = 32.0,
    max_edge_factor: float = 2.0,
    max_cache_mb: float = 256.0,
    max_workers: int = 8,
    scroll: str | None = None,
    volume_id: str | None = None,
    z_scale: float | str | None = None,
    z_offset: float | str | None = None,
    z_shape: int | None = None,
    reserved_purpose: str = "recto_snap_book_peel",
    use_native: bool = True,
    overwrite: bool = False,
) -> tuple[Path, SharedGaugeBookPeelResult, dict[str, Any]]:
    """Run shared-gauge M-wrap book-peel foliation + mid-gap air controls (geometry-only, zero ink detection)."""
    if (seed_xyz is None) == (base_mesh_path is None):
        raise ValueError("Specify exactly one of seed_xyz or base_mesh_path.")
    if int(level) < 0:
        raise ValueError(f"OME-Zarr pyramid level must be >= 0, got {level}")
    offs = sorted(int(k) for k in wrap_offsets)
    if 0 not in offs:
        raise ValueError(f"wrap_offsets must include base wrap 0, got {offs}")
    if slab_cfg is not None:
        slab_cfg.validate()
    if atlas_cfg is not None:
        atlas_cfg.validate()
    dest = Path(out_dir)
    if not overwrite and os.path.lexists(dest):
        raise FileExistsError(f"Refusing to overwrite existing output directory: {dest}")

    from .villa_adapter import safe_ct_location

    client = open_zarr_client(zarr_path_or_url)
    shape_zyx = [int(v) for v in client.level_info(int(level)).shape]

    scale_meta: dict[str, Any] | None = None
    subdiv = 1
    base_pts: np.ndarray | None = None
    base_valid: np.ndarray | None = None
    fallback_step_vox = (
        float(atlas_cfg.resolved_step_vox) if atlas_cfg is not None else max(1.0, 153.6 / max(float(voxel_um), 1e-6))
    )
    rad_wrap_vox = max(
        (max(abs(offs[0]), abs(offs[-1])) + 0.90) * (155.0 / max(float(voxel_um), 1e-6)),
        float(max_hop_um) / max(float(voxel_um), 1e-6),
    )

    if base_mesh_path is not None:
        mesh_in = load_tifxyz_any(base_mesh_path)
        base_pts = mesh_in.coords_xyz().astype(np.float64)
        base_valid = mesh_in.valid_mask()
        if row_slice is not None:
            base_pts = base_pts[row_slice[0] : row_slice[1]]
            base_valid = base_valid[row_slice[0] : row_slice[1]]
        if col_slice is not None:
            base_pts = base_pts[:, col_slice[0] : col_slice[1]]
            base_valid = base_valid[:, col_slice[0] : col_slice[1]]
        if dense_step_vox is not None:
            base_pts, base_valid, subdiv = densify_grid(base_pts, float(dense_step_vox), base_valid)
        if not base_valid.any():
            raise ValueError("Selected --base-mesh window has zero valid vertices")
        scale_meta = dict(mesh_in.meta)
        vpts = base_pts[base_valid]
        z0_est = max(0, int(math.floor(float(vpts[:, 2].min()) - rad_wrap_vox - 16.0)))
        z1_est = min(shape_zyx[0], int(math.ceil(float(vpts[:, 2].max()) + rad_wrap_vox + 16.0)))
    else:
        assert seed_xyz is not None
        s_arr = np.asarray(seed_xyz, dtype=np.float64)
        if s_arr.shape != (3,) or not np.isfinite(s_arr).all():
            raise ValueError("seed_xyz must be 3 finite coordinates (x, y, z).")
        half_span = (
            float(atlas_cfg.resolved_gen_u) * float(atlas_cfg.resolved_step_vox)
            if atlas_cfg is not None
            else 32.0 * (153.6 / max(float(voxel_um), 1e-6))
        )
        z0_est = max(0, int(math.floor(float(s_arr[2]) - half_span - rad_wrap_vox - 16.0)))
        z1_est = min(shape_zyx[0], int(math.ceil(float(s_arr[2]) + half_span + rad_wrap_vox + 16.0)))

    # Fail-closed level-0-scaled reserved check across the FULL stitched Z-span BEFORE any CT read.
    _assert_reserved_crop_l0(
        client,
        z0_est,
        max(z0_est + 1, z1_est),
        level=int(level),
        scroll=scroll,
        volume_id=volume_id,
        z_scale=z_scale,
        z_offset=z_offset,
        z_shape=z_shape,
        purpose=reserved_purpose,
    )

    bp_res = extract_shared_gauge_book_peel(
        np.asarray(seed_xyz, dtype=np.float64) if seed_xyz is not None else None,
        client,
        origin_xyz=None,
        base_points_xyz=base_pts,
        base_valid=base_valid,
        slab_cfg=slab_cfg,
        atlas_cfg=atlas_cfg,
        wrap_offsets=offs,
        level=int(level),
        voxel_um=float(voxel_um),
        min_layer_separation_um=float(min_layer_separation_um),
        max_hop_um=float(max_hop_um),
        centerline_lock_um=float(centerline_lock_um),
        max_edge_factor=float(max_edge_factor),
        max_cache_mb=float(max_cache_mb),
        max_workers=int(max_workers),
        scroll=scroll,
        volume_id=volume_id,
        z_scale=z_scale,
        z_offset=z_offset,
        z_shape=z_shape,
        reserved_purpose=reserved_purpose,
        use_native=bool(use_native),
    )

    layer_summaries: list[dict[str, Any]] = []
    air_summaries: list[dict[str, Any]] = []
    artifact_files: list[str] = []
    dest.parent.mkdir(parents=True, exist_ok=True)
    parent = dest.parent.resolve()
    with tempfile.TemporaryDirectory(prefix=f".{dest.name}.staging-", dir=parent) as tmp:
        stage = Path(tmp) / dest.name
        stage.mkdir(parents=True, exist_ok=True)

        for off, phase_lvl, area_cm2, pts, vmask in zip(
            bp_res.wrap_offsets,
            bp_res.layer_phase_levels,
            bp_res.per_wrap_area_cm2,
            bp_res.layers_xyz,
            bp_res.valids,
        ):
            dirname = _winding_dirname(int(off))
            w_meta = {
                "base_shape_zyx": shape_zyx,
                "scroll_foliate_book_peel": {
                    "version": "4.0.0",
                    "winding_offset": int(off),
                    "phase_level": float(phase_lvl),
                    "area_cm2": float(area_cm2),
                    "level": int(level),
                    "voxel_um": float(voxel_um),
                    "scroll": scroll,
                    "volume_id": volume_id,
                    "ink_detection_performed": False,
                },
            }
            w_mesh = _points_to_tifxyz(
                pts,
                vmask,
                scale_source_meta=scale_meta,
                subdivision=subdiv,
                fallback_step_vox=fallback_step_vox,
                name=f"{dest.name}_{dirname[:-7]}",
                extra_meta=w_meta,
            )
            _write_tifxyz_dir_verified(w_mesh, stage / dirname)
            iso = compute_isometric_metrics(w_mesh, voxel_um=voxel_um, jump_factor=max_edge_factor)
            valid_w = w_mesh.valid_mask()
            if valid_w.any():
                wp = w_mesh.coords_xyz()[valid_w]
                bbox = [[float(v) for v in wp.min(axis=0)], [float(v) for v in wp.max(axis=0)]]
            else:
                bbox = [[0.0, 0.0, 0.0], [0.0, 0.0, 0.0]]
            layer_summaries.append(
                {
                    "offset": int(off),
                    "phase_level": float(phase_lvl),
                    "area_cm2": float(area_cm2),
                    "dirname": dirname,
                    "shape_hw": list(w_mesh.shape),
                    "valid_count": int(valid_w.sum()),
                    "valid_fraction": float(valid_w.mean()),
                    "bbox": bbox,
                    "sde_auto_p95": iso["sde_auto_p95"],
                    "sheet_jump_edges": iso["sheet_jump_edges"],
                }
            )
            artifact_files.append(dirname)

        for depth, a_pts, a_vmask in zip(
            bp_res.air_control_depths,
            bp_res.air_control_xyz,
            bp_res.air_control_valids,
        ):
            adirname = _air_control_dirname(float(depth))
            a_meta = {
                "base_shape_zyx": shape_zyx,
                "scroll_foliate_book_peel_air_control": {
                    "version": "4.0.0",
                    "air_control_depth": float(depth),
                    "level": int(level),
                    "voxel_um": float(voxel_um),
                    "ink_detection_performed": False,
                },
            }
            a_mesh = _points_to_tifxyz(
                a_pts,
                a_vmask,
                scale_source_meta=scale_meta,
                subdivision=subdiv,
                fallback_step_vox=fallback_step_vox,
                name=f"{dest.name}_{adirname[:-7]}",
                extra_meta=a_meta,
            )
            _write_tifxyz_dir_verified(a_mesh, stage / adirname)
            valid_a = a_mesh.valid_mask()
            air_summaries.append(
                {
                    "depth": float(depth),
                    "dirname": adirname,
                    "shape_hw": list(a_mesh.shape),
                    "valid_count": int(valid_a.sum()),
                    "valid_fraction": float(valid_a.mean()),
                }
            )
            artifact_files.append(adirname)

        report = _json_safe(
            {
                "tool": "recto_snap_book_peel",
                "version": "4.0.0",
                "out": str(dest),
                "ct": safe_ct_location(str(zarr_path_or_url)),
                "init_mode": "seed" if seed_xyz is not None else "base_mesh",
                "base_mesh": str(base_mesh_path) if base_mesh_path is not None else None,
                "level": int(level),
                "shape_zyx": shape_zyx,
                "voxel_um": float(voxel_um),
                "wrap_offsets": [int(v) for v in bp_res.wrap_offsets],
                "layer_phase_levels": [float(v) for v in bp_res.layer_phase_levels],
                "air_control_depths": [float(v) for v in bp_res.air_control_depths],
                "n_slabs": int(len(bp_res.slab_phase.slabs)),
                "pde_level": int(bp_res.slab_phase.pde_level),
                "pde_stride": int(bp_res.slab_phase.pde_stride),
                "pde_vox_um": float(bp_res.slab_phase.pde_vox_um),
                "m0_um": float(bp_res.slab_phase.m0_um),
                "paper_threshold": float(bp_res.paper_threshold),
                "total_area_cm2": float(bp_res.total_area_cm2),
                "per_wrap_area_cm2": [float(a) for a in bp_res.per_wrap_area_cm2],
                "ink_detection_performed": False,
                "scroll": scroll,
                "volume_id": volume_id,
                "eligible_scroll": bool(scroll is not None and is_eligible_scroll(scroll)),
                "layers": layer_summaries,
                "air_controls": air_summaries,
                "diagnostics": bp_res.diagnostics,
                "artifact_files": artifact_files + ["book_peel_report.json"],
            }
        )
        (stage / "book_peel_report.json").write_text(
            json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8"
        )
        saved = _publish_dir_atomic(stage, dest, overwrite=overwrite)
    report["out"] = str(saved)
    return saved, bp_res, report


def isosurface_on_zarr(
    zarr_path_or_url: str | Path,
    out_dir: str | Path,
    *,
    crop_lo_xyz: tuple[int, int, int] | list[int] | np.ndarray,
    crop_hi_xyz: tuple[int, int, int] | list[int] | np.ndarray,
    seed_xyz: tuple[float, float, float] | list[float] | np.ndarray | None = None,
    iso_cfg: IsoSurfaceConfig | None = None,
    slab_cfg: SlabPhaseConfig | None = None,
    target_phase: float | None = None,
    level: int = 0,
    voxel_um: float = 9.6,
    max_edge_factor: float = 2.0,
    max_cache_mb: float = 224.0,
    max_workers: int = 8,
    scroll: str | None = None,
    volume_id: str | None = None,
    z_scale: float | str | None = None,
    z_offset: float | str | None = None,
    z_shape: int | None = None,
    reserved_purpose: str = "recto_snap_isosurface",
    use_native: bool = True,
    overwrite: bool = False,
) -> tuple[Path, IsoSurfaceResult, dict[str, Any]]:
    """Extract one winding-field iso-surface grid directly from OME-Zarr (geometry-only, zero ink detection)."""
    if int(level) < 0:
        raise ValueError(f"OME-Zarr pyramid level must be >= 0, got {level}")
    lo_raw = np.asarray(crop_lo_xyz, dtype=int)
    hi_raw = np.asarray(crop_hi_xyz, dtype=int)
    if lo_raw.shape != (3,) or hi_raw.shape != (3,):
        raise ValueError("crop_lo_xyz and crop_hi_xyz must each contain exactly 3 integer coordinates (x, y, z).")
    if (hi_raw <= lo_raw).any():
        raise ValueError(f"Empty crop box lo={lo_raw.tolist()} hi={hi_raw.tolist()}")
    seed_arr: np.ndarray | None = None
    if seed_xyz is not None:
        seed_arr = np.asarray(seed_xyz, dtype=np.float64)
        if seed_arr.shape != (3,) or not np.isfinite(seed_arr).all():
            raise ValueError("seed_xyz must be 3 finite coordinates (x, y, z).")
    if target_phase is not None and not math.isfinite(float(target_phase)):
        raise ValueError(f"target_phase must be finite, got {target_phase!r}")
    dest = Path(out_dir)
    if not overwrite and os.path.lexists(dest):
        raise FileExistsError(f"Refusing to overwrite existing output directory: {dest}")

    icfg = iso_cfg or IsoSurfaceConfig(
        voxel_um=float(voxel_um),
        max_edge_factor=float(max_edge_factor),
        max_cache_mb=float(max_cache_mb),
        max_workers=int(max_workers),
        use_native=bool(use_native),
    )
    icfg.validate()
    if slab_cfg is not None:
        slab_cfg.validate()

    from .villa_adapter import safe_ct_location

    client = open_zarr_client(zarr_path_or_url)
    shape_zyx = [int(v) for v in client.level_info(int(level)).shape]
    lo_box = np.maximum(0, lo_raw)
    hi_box = np.minimum(np.array(shape_zyx[::-1], dtype=int), hi_raw)
    if (hi_box <= lo_box).any():
        raise ValueError(f"Empty clamped crop box lo={lo_box.tolist()} hi={hi_box.tolist()} for shape={shape_zyx}")

    # Fail-closed level-0-scaled reserved check across the FULL stitched Z-span (and seed Z) BEFORE any CT read.
    _assert_reserved_crop_l0(
        client,
        int(lo_box[2]),
        int(hi_box[2]),
        level=int(level),
        scroll=scroll,
        volume_id=volume_id,
        z_scale=z_scale,
        z_offset=z_offset,
        z_shape=z_shape,
        purpose=reserved_purpose,
    )
    if seed_arr is not None:
        sz_lo = max(0, int(math.floor(float(seed_arr[2]))))
        sz_hi = max(sz_lo + 1, int(math.ceil(float(seed_arr[2]))) + 1)
        _assert_reserved_crop_l0(
            client,
            sz_lo,
            sz_hi,
            level=int(level),
            scroll=scroll,
            volume_id=volume_id,
            z_scale=z_scale,
            z_offset=z_offset,
            z_shape=z_shape,
            purpose=reserved_purpose,
        )

    iso_res = extract_phase_isosurface_grid(
        client,
        seed_xyz=seed_arr,
        cfg=icfg,
        slab_cfg=slab_cfg,
        target_phase=float(target_phase) if target_phase is not None else None,
        origin_xyz=None,
        crop_lo_xyz=lo_box,
        crop_hi_xyz=hi_box,
        level=int(level),
        scroll=scroll,
        volume_id=volume_id,
        z_scale=z_scale,
        z_offset=z_offset,
        z_shape=z_shape,
        reserved_purpose=reserved_purpose,
    )

    extra_meta = _json_safe(
        {
            "name": dest.name,
            "base_shape_zyx": shape_zyx,
            "scroll_foliate_isosurface": {
                "version": "5.0.0",
                "level": int(level),
                "voxel_um": float(iso_res.voxel_um),
                "target_phase": float(iso_res.target_phase),
                "chirality": int(iso_res.chirality_int),
                "area_cm2": float(iso_res.area_cm2),
                "paper_threshold": float(iso_res.paper_threshold),
                "scroll": scroll,
                "volume_id": volume_id,
                "ink_detection_performed": False,
                "diagnostics": iso_res.diagnostics,
            },
        }
    )
    out_mesh = iso_res.to_tifxyz_mesh(meta_extra=extra_meta)
    iso_metrics = compute_isometric_metrics(out_mesh, voxel_um=iso_res.voxel_um, jump_factor=icfg.max_edge_factor)
    valid_m = out_mesh.valid_mask()
    report = _json_safe(
        {
            "tool": "recto_snap_isosurface",
            "version": "5.0.0",
            "out": str(dest),
            "ct": safe_ct_location(str(zarr_path_or_url)),
            "level": int(level),
            "shape_zyx": shape_zyx,
            "crop_lo_xyz": lo_box.tolist(),
            "crop_hi_xyz": hi_box.tolist(),
            "seed_xyz": [float(v) for v in seed_arr] if seed_arr is not None else None,
            "voxel_um": float(iso_res.voxel_um),
            "target_phase": float(iso_res.target_phase),
            "chirality": int(iso_res.chirality_int),
            "area_cm2": float(iso_res.area_cm2),
            "paper_threshold": float(iso_res.paper_threshold),
            "shape_hw": list(out_mesh.shape),
            "valid_count": int(valid_m.sum()),
            "valid_fraction": float(valid_m.mean()),
            "sde_auto_p95": iso_metrics["sde_auto_p95"],
            "sheet_jump_edges": iso_metrics["sheet_jump_edges"],
            "ink_detection_performed": False,
            "scroll": scroll,
            "volume_id": volume_id,
            "eligible_scroll": bool(scroll is not None and is_eligible_scroll(scroll)),
            "diagnostics": iso_res.diagnostics,
            "artifact_files": ["x.tif", "y.tif", "z.tif", "mask.tif", "meta.json", "isosurface_report.json"],
        }
    )

    dest.parent.mkdir(parents=True, exist_ok=True)
    parent = dest.parent.resolve()
    with tempfile.TemporaryDirectory(prefix=f".{dest.name}.staging-", dir=parent) as tmp:
        stage = Path(tmp) / dest.name
        _write_tifxyz_dir_verified(out_mesh, stage)
        (stage / "isosurface_report.json").write_text(
            json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8"
        )
        saved = _publish_dir_atomic(stage, dest, overwrite=overwrite)
    report["out"] = str(saved)
    return saved, iso_res, report


def multiscroll_isosurface_on_zarr(
    zarr_path_or_url: str | Path,
    out_dir: str | Path,
    *,
    crop_lo_xyz: tuple[int, int, int] | list[int] | np.ndarray,
    crop_hi_xyz: tuple[int, int, int] | list[int] | np.ndarray,
    n_wraps: int = 20,
    iso_cfg: IsoSurfaceConfig | None = None,
    slab_cfg: SlabPhaseConfig | None = None,
    level: int = 0,
    voxel_um: float = 9.362,
    max_edge_factor: float = 2.0,
    max_cache_mb: float = 224.0,
    max_workers: int = 8,
    scroll: str | None = None,
    volume_id: str | None = None,
    z_scale: float | str | None = None,
    z_offset: float | str | None = None,
    z_shape: int | None = None,
    reserved_purpose: str = "recto_snap_multiscroll_iso",
    use_native: bool = True,
    overwrite: bool = False,
) -> tuple[Path, IsoSurfaceStackResult, dict[str, Any]]:
    """Run 0-click wide/tall multi-slab iso-surface foliation (geometry-only, zero ink detection)."""
    if int(level) < 0:
        raise ValueError(f"OME-Zarr pyramid level must be >= 0, got {level}")
    if int(n_wraps) < 1:
        raise ValueError(f"n_wraps must be >= 1, got {n_wraps}")
    lo_raw = np.asarray(crop_lo_xyz, dtype=int)
    hi_raw = np.asarray(crop_hi_xyz, dtype=int)
    if lo_raw.shape != (3,) or hi_raw.shape != (3,):
        raise ValueError("crop_lo_xyz and crop_hi_xyz must each contain exactly 3 integer coordinates (x, y, z).")
    if (hi_raw <= lo_raw).any():
        raise ValueError(f"Empty crop box lo={lo_raw.tolist()} hi={hi_raw.tolist()}")
    dest = Path(out_dir)
    if not overwrite and os.path.lexists(dest):
        raise FileExistsError(f"Refusing to overwrite existing output directory: {dest}")

    vox_um = float(voxel_um) if iso_cfg is None else float(iso_cfg.voxel_um)
    icfg = iso_cfg or IsoSurfaceConfig(
        voxel_um=vox_um,
        step_u_um=max(149.8, 4.0 * vox_um),
        step_v_um=max(149.8, 4.0 * vox_um),
        min_contour_length_um=1200.0,
        enable_ct_ridge_lock=True,
        ct_lock_reach_um=36.0,
        ct_lock_step_um=max(4.68, 0.5 * vox_um),
        prefer_unsplit_xy=True,
        unsplit_max_voxels=2_200_000,
        max_edge_factor=float(max_edge_factor),
        max_cache_mb=float(max_cache_mb),
        max_workers=int(max_workers),
        use_native=bool(use_native),
    )
    icfg.validate()
    if slab_cfg is not None:
        slab_cfg.validate()

    from .villa_adapter import safe_ct_location

    client = open_zarr_client(zarr_path_or_url)
    shape_zyx = [int(v) for v in client.level_info(int(level)).shape]
    lo_box = np.maximum(0, lo_raw)
    hi_box = np.minimum(np.array(shape_zyx[::-1], dtype=int), hi_raw)
    if (hi_box <= lo_box).any():
        raise ValueError(f"Empty clamped crop box lo={lo_box.tolist()} hi={hi_box.tolist()} for shape={shape_zyx}")

    # Fail-closed level-0-scaled reserved check across the FULL stitched Z-span BEFORE any CT read.
    _assert_reserved_crop_l0(
        client,
        int(lo_box[2]),
        int(hi_box[2]),
        level=int(level),
        scroll=scroll,
        volume_id=volume_id,
        z_scale=z_scale,
        z_offset=z_offset,
        z_shape=z_shape,
        purpose=reserved_purpose,
    )

    stack_res = extract_slabbed_multiscroll_isosurfaces(
        client,
        lo_box,
        hi_box,
        n_wraps=int(n_wraps),
        cfg=icfg,
        slab_cfg=slab_cfg,
        origin_xyz=None,
        level=int(level),
        voxel_um=vox_um,
        scroll=scroll,
        volume_id=volume_id,
        z_scale=z_scale,
        z_offset=z_offset,
        z_shape=z_shape,
        reserved_purpose=reserved_purpose,
    )

    layer_summaries: list[dict[str, Any]] = []
    artifact_files: list[str] = []
    dest.parent.mkdir(parents=True, exist_ok=True)
    parent = dest.parent.resolve()
    with tempfile.TemporaryDirectory(prefix=f".{dest.name}.staging-", dir=parent) as tmp:
        stage = Path(tmp) / dest.name
        stage.mkdir(parents=True, exist_ok=True)

        for surf, off in zip(stack_res.surfaces, stack_res.wrap_offsets):
            dirname = _winding_dirname(int(off))
            w_meta = _json_safe(
                {
                    "name": f"{dest.name}_{dirname[:-7]}",
                    "base_shape_zyx": shape_zyx,
                    "scroll_foliate_multiscroll_iso": {
                        "version": "5.0.0",
                        "winding_offset": int(off),
                        "target_phase": float(surf.target_phase),
                        "chirality": int(surf.chirality_int),
                        "area_cm2": float(surf.area_cm2),
                        "level": int(level),
                        "voxel_um": float(surf.voxel_um),
                        "scroll": scroll,
                        "volume_id": volume_id,
                        "ink_detection_performed": False,
                    },
                }
            )
            w_mesh = surf.to_tifxyz_mesh(meta_extra=w_meta)
            _write_tifxyz_dir_verified(w_mesh, stage / dirname)
            iso_metrics = compute_isometric_metrics(w_mesh, voxel_um=surf.voxel_um, jump_factor=icfg.max_edge_factor)
            valid_w = w_mesh.valid_mask()
            if valid_w.any():
                wp = w_mesh.coords_xyz()[valid_w]
                bbox = [[float(v) for v in wp.min(axis=0)], [float(v) for v in wp.max(axis=0)]]
            else:
                bbox = [[0.0, 0.0, 0.0], [0.0, 0.0, 0.0]]
            layer_summaries.append(
                {
                    "offset": int(off),
                    "target_phase": float(surf.target_phase),
                    "chirality": int(surf.chirality_int),
                    "area_cm2": float(surf.area_cm2),
                    "dirname": dirname,
                    "shape_hw": list(w_mesh.shape),
                    "valid_count": int(valid_w.sum()),
                    "valid_fraction": float(valid_w.mean()),
                    "bbox": bbox,
                    "sde_auto_p95": iso_metrics["sde_auto_p95"],
                    "sheet_jump_edges": iso_metrics["sheet_jump_edges"],
                }
            )
            artifact_files.append(dirname)

        report = _json_safe(
            {
                "tool": "recto_snap_multiscroll_iso",
                "version": "5.0.0",
                "out": str(dest),
                "ct": safe_ct_location(str(zarr_path_or_url)),
                "level": int(level),
                "shape_zyx": shape_zyx,
                "crop_lo_xyz": lo_box.tolist(),
                "crop_hi_xyz": hi_box.tolist(),
                "voxel_um": float(vox_um),
                "n_wraps": int(n_wraps),
                "wrap_offsets": [int(v) for v in stack_res.wrap_offsets],
                "layer_phase_levels": [float(v) for v in stack_res.layer_phase_levels],
                "paper_threshold": float(stack_res.paper_threshold),
                "total_area_cm2": float(stack_res.total_area_cm2),
                "per_wrap_area_cm2": [float(a) for a in stack_res.per_wrap_area_cm2],
                "ink_detection_performed": False,
                "scroll": scroll,
                "volume_id": volume_id,
                "eligible_scroll": bool(scroll is not None and is_eligible_scroll(scroll)),
                "layers": layer_summaries,
                "diagnostics": stack_res.diagnostics,
                "artifact_files": artifact_files + ["multiscroll_iso_report.json"],
            }
        )
        (stage / "multiscroll_iso_report.json").write_text(
            json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8"
        )
        saved = _publish_dir_atomic(stage, dest, overwrite=overwrite)
    report["out"] = str(saved)
    return saved, stack_res, report


def _open_optional_sp_source(path_or_url: str | Path | None) -> Any:
    """Open an optional surface-prediction `.npy` file or local/remote Zarr store lazily."""
    if path_or_url is None:
        return None
    p_str = str(path_or_url)
    p = Path(p_str)
    if p.is_file() and p.suffix == ".npy":
        return np.load(str(p))
    return open_zarr_client(p_str)


def whole_scroll_on_zarr(
    zarr_path_or_url: str | Path,
    out_dir: str | Path,
    cfg: WholeScrollConfig | None = None,
    *,
    sp_path_or_url: str | Path | None = None,
    scroll: str = "synthetic",
    volume_id: str | None = None,
    crop_lo_xyz: tuple[int, int, int] | list[int] | np.ndarray | None = None,
    crop_hi_xyz: tuple[int, int, int] | list[int] | np.ndarray | None = None,
    umbilicus_xyz: tuple[float, float, float] | list[float] | np.ndarray | None = None,
    level: int = 0,
    ink_source: Any | None = None,
    purpose: str = "whole_scroll_geometry",
    z_scale: float | str | None = None,
    z_offset: float | str | None = None,
    z_shape: int | None = None,
    dec23_out_dir: str | Path | None = None,
    dec23_volume_id: str | None = None,
    overwrite: bool = False,
) -> tuple[Path, WholeScrollResult, dict[str, Any]]:
    """Run ScrollFoliate v6.0 whole-scroll unwrapping on a local/remote OME-Zarr and atomically export its bundle."""
    if int(level) < 0:
        raise ValueError(f"OME-Zarr pyramid level must be >= 0, got {level}")
    if (crop_lo_xyz is None) != (crop_hi_xyz is None):
        raise ValueError("crop_lo_xyz and crop_hi_xyz must be provided together.")
    lo_box: np.ndarray | None = None
    hi_box: np.ndarray | None = None
    if crop_lo_xyz is not None and crop_hi_xyz is not None:
        lo_raw = np.asarray(crop_lo_xyz, dtype=int)
        hi_raw = np.asarray(crop_hi_xyz, dtype=int)
        if lo_raw.shape != (3,) or hi_raw.shape != (3,):
            raise ValueError("crop_lo_xyz and crop_hi_xyz must each contain exactly 3 integer coordinates (x, y, z).")
        if (hi_raw <= lo_raw).any():
            raise ValueError(f"Empty crop box lo={lo_raw.tolist()} hi={hi_raw.tolist()}")
        lo_box = lo_raw
        hi_box = hi_raw
    umb_arr: np.ndarray | None = None
    if umbilicus_xyz is not None:
        raw_umb = np.asarray(umbilicus_xyz, dtype=np.float64)
        if not np.isfinite(raw_umb).all():
            raise ValueError("umbilicus_xyz must contain finite coordinates.")
        if raw_umb.ndim == 1 and raw_umb.shape == (3,):
            umb_arr = raw_umb.reshape(1, 3)
        elif raw_umb.ndim == 2 and raw_umb.shape[1] == 3 and raw_umb.shape[0] >= 1:
            umb_arr = raw_umb
        else:
            raise ValueError(f"umbilicus_xyz must have shape (3,) or (N, 3), got {raw_umb.shape}.")

    dest = Path(out_dir)
    if not overwrite and os.path.lexists(dest):
        raise FileExistsError(f"Refusing to overwrite existing output directory: {dest}")

    wcfg = cfg
    if wcfg is None:
        from .whole_scroll import WholeScrollConfig

        wcfg = WholeScrollConfig()
    wcfg.validate()

    from .villa_adapter import safe_ct_location
    from .whole_scroll import (
        SCROLL_CATALOG,
        enforce_whole_scroll_compliance,
        export_whole_scroll_bundle,
        transform_bundle_to_dec23,
        unwrap_whole_scroll,
    )

    client = open_zarr_client(zarr_path_or_url)
    sh_l0_z = int(client.level_info(0).shape[0])
    sh_lvl_zyx = [int(v) for v in client.level_info(int(level)).shape]
    if lo_box is not None and hi_box is not None:
        lo_box = np.maximum(0, lo_box)
        hi_box = np.minimum(np.array(sh_lvl_zyx[::-1], dtype=int), hi_box)
        if (hi_box <= lo_box).any():
            raise ValueError(f"Empty clamped crop box lo={lo_box.tolist()} hi={hi_box.tolist()} for shape={sh_lvl_zyx}")
        z0_chk, z1_chk = int(lo_box[2]), int(hi_box[2])
    else:
        z0_chk, z1_chk = 0, int(sh_lvl_zyx[0])

    # Fail-closed reserved-region guard BEFORE opening SP, creating dirs, or reading any CT voxel.
    enforce_whole_scroll_compliance(
        scroll,
        volume_id,
        z0_chk,
        max(z0_chk + 1, z1_chk),
        level=int(level),
        shape_lvl_z=sh_lvl_zyx[0],
        shape_l0_z=sh_l0_z,
        is_zarr=True,
        geometry_only=wcfg.geometry_only,
        enforce_non_reserved=wcfg.enforce_non_reserved,
        has_ink_source=(ink_source is not None),
        purpose=purpose,
        z_scale=z_scale,
        z_offset=z_offset,
        z_shape=z_shape,
    )

    sp_client = None if wcfg.ct_only_mode else _open_optional_sp_source(sp_path_or_url)
    ws_res = unwrap_whole_scroll(
        client,
        sp_source=sp_client,
        scroll=str(scroll),
        volume_id=volume_id,
        cfg=wcfg,
        crop_lo_xyz=lo_box.tolist() if lo_box is not None else None,
        crop_hi_xyz=hi_box.tolist() if hi_box is not None else None,
        umbilicus_xyz=umb_arr,
        level=int(level),
        ink_source=ink_source,
        purpose=purpose,
        z_scale=z_scale,
        z_offset=z_offset,
        z_shape=z_shape,
    )

    report = _json_safe(
        {
            "tool": "recto_snap_whole_scroll",
            "version": "6.0.0",
            "out": str(dest),
            "ct": safe_ct_location(str(zarr_path_or_url)),
            "sp": safe_ct_location(str(sp_path_or_url)) if sp_path_or_url is not None else None,
            "scroll": str(ws_res.scroll),
            "volume_id": str(ws_res.volume_id),
            "mode": str(ws_res.mode),
            "level": int(level),
            "shape_zyx": sh_lvl_zyx,
            "crop_lo_xyz": lo_box.tolist() if lo_box is not None else None,
            "crop_hi_xyz": hi_box.tolist() if hi_box is not None else None,
            "n_windings": int(len(ws_res.windings)),
            "total_area_cm2": float(sum(float(w.area_cm2) for w in ws_res.windings)),
            "ink_detection_performed": False,
            "eligible_scroll": bool(is_eligible_scroll(ws_res.scroll)),
            "compliance_audit": ws_res.compliance_audit,
            "diagnostics": ws_res.diagnostics,
            "dec23_out": str(dec23_out_dir) if dec23_out_dir is not None else None,
        }
    )

    dest.parent.mkdir(parents=True, exist_ok=True)
    parent = dest.parent.resolve()
    with tempfile.TemporaryDirectory(prefix=f".{dest.name}.staging-", dir=parent) as tmp:
        stage = Path(tmp) / dest.name
        export_whole_scroll_bundle(ws_res, stage, overwrite=True, min_cert=float(wcfg.min_cert))
        (stage / "whole_scroll_report.json").write_text(
            json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8"
        )
        saved = _publish_dir_atomic(stage, dest, overwrite=overwrite)
    report["out"] = str(saved)

    if dec23_out_dir is not None:
        cat = SCROLL_CATALOG.get(ws_res.scroll)
        target_vid = dec23_volume_id or (cat.dec23_volume_id if cat is not None else None)
        if not target_vid:
            raise ValueError(f"dec23_out_dir requires dec23_volume_id for scroll {ws_res.scroll!r}.")
        dec_res = transform_bundle_to_dec23(
            saved,
            ws_res.scroll,
            ws_res.volume_id,
            target_vid,
            dec23_out_dir,
            z_scale=z_scale,
            z_offset=z_offset,
            geometry_only=wcfg.geometry_only,
            enforce_non_reserved=wcfg.enforce_non_reserved,
            overwrite=overwrite,
        )
        report["dec23_transfer"] = _json_safe(dec_res)
    return saved, ws_res, report


def refine_external_on_zarr(
    tifxyz_paths_or_mesh: str | Path | Any,
    zarr_path_or_url: str | Path,
    out_dir: str | Path,
    cfg: ExternalRefineConfig | None = None,
    *,
    sp_path_or_url: str | Path | None = None,
    neighbor_paths: list[str | Path] | tuple[str | Path, ...] | None = None,
    level: int = 0,
    scroll: str | None = None,
    volume_id: str | None = None,
    ink_source: Any | None = None,
    purpose: str = "external_refiner_geometry",
    z_scale: float | str | None = None,
    z_offset: float | str | None = None,
    z_shape: int | None = None,
    overwrite: bool = False,
) -> tuple[Path, ExternalRefineResult | dict[str, Any], dict[str, Any]]:
    """Refine one or more external `.tifxyz` surfaces against a local/remote OME-Zarr CT volume."""
    if int(level) < 0:
        raise ValueError(f"OME-Zarr pyramid level must be >= 0, got {level}")
    dest = Path(out_dir)
    if not overwrite and os.path.lexists(dest):
        raise FileExistsError(f"Refusing to overwrite existing output directory: {dest}")

    from .external_refiner import (
        ExternalRefineConfig,
        load_external_tifxyz,
        refine_external_tifxyz,
        refine_external_tifxyz_stack,
    )
    from .villa_adapter import safe_ct_location
    from .whole_scroll import enforce_whole_scroll_compliance

    rcfg = cfg or ExternalRefineConfig()
    rcfg.validate()

    if isinstance(tifxyz_paths_or_mesh, (str, Path, TifxyzMesh)):
        raw_items: list[Any] = [tifxyz_paths_or_mesh]
    else:
        raw_items = list(tifxyz_paths_or_mesh)
    if not raw_items:
        raise ValueError("Provide at least one external .tifxyz path or mesh.")

    meshes_in: list[TifxyzMesh] = []
    for item in raw_items:
        if isinstance(item, TifxyzMesh):
            meshes_in.append(load_external_tifxyz(item))
        elif isinstance(item, Path) or (isinstance(item, str) and Path(item).is_dir()):
            meshes_in.append(load_external_tifxyz(item))
        else:
            meshes_in.append(load_external_tifxyz(load_tifxyz_any(item)))

    client = open_zarr_client(zarr_path_or_url)
    sh_l0_z = int(client.level_info(0).shape[0])
    sh_c_z = int(client.level_info(int(level)).shape[0])
    margin_vox = int(math.ceil((rcfg.recto_snap_max_shift_um + rcfg.cert_probe_um) / max(rcfg.voxel_um, 1e-6))) + 4
    z_mins: list[float] = []
    z_maxs: list[float] = []
    for m_in in meshes_in:
        vm = m_in.valid_mask()
        if vm.any():
            zv = m_in.coords_xyz()[vm, 2]
            z_mins.append(float(zv.min()))
            z_maxs.append(float(zv.max()))
    if z_mins:
        z0_chk = max(0, int(math.floor(min(z_mins))) - margin_vox)
        z1_chk = min(sh_c_z, int(math.ceil(max(z_maxs))) + margin_vox + 1)
    else:
        z0_chk, z1_chk = 0, 1

    # Fail-closed reserved-region guard BEFORE opening SP, creating dirs, or reading any CT voxel.
    enforce_whole_scroll_compliance(
        scroll,
        volume_id,
        z0_chk,
        max(z0_chk + 1, z1_chk),
        level=int(level),
        shape_lvl_z=sh_c_z,
        shape_l0_z=sh_l0_z,
        is_zarr=True,
        geometry_only=rcfg.geometry_only,
        enforce_non_reserved=rcfg.enforce_non_reserved,
        has_ink_source=(ink_source is not None),
        purpose=purpose,
        z_scale=z_scale,
        z_offset=z_offset,
        z_shape=z_shape,
    )

    sp_client = _open_optional_sp_source(sp_path_or_url)
    is_stack = len(meshes_in) > 1
    dest.parent.mkdir(parents=True, exist_ok=True)
    parent = dest.parent.resolve()
    with tempfile.TemporaryDirectory(prefix=f".{dest.name}.staging-", dir=parent) as tmp:
        stage = Path(tmp) / dest.name
        if is_stack:
            stack_res = refine_external_tifxyz_stack(
                meshes_in,
                client,
                sp_source=sp_client,
                out_dir=stage,
                cfg=rcfg,
                level=int(level),
                scroll=scroll,
                volume_id=volume_id,
                ink_source=ink_source,
                purpose=purpose,
                z_scale=z_scale,
                z_offset=z_offset,
                z_shape=z_shape,
                overwrite=True,
            )
            report = _json_safe(
                {
                    "tool": "recto_snap_refine_external",
                    "version": "6.0.0",
                    "mode": "stack",
                    "out": str(dest),
                    "ct": safe_ct_location(str(zarr_path_or_url)),
                    "sp": safe_ct_location(str(sp_path_or_url)) if sp_path_or_url is not None else None,
                    "n_wraps": int(stack_res.get("n_wraps", len(meshes_in))),
                    "total_collisions_before": int(stack_res.get("total_collisions_before", 0)),
                    "total_collisions_after": int(stack_res.get("total_collisions_after", 0)),
                    "level": int(level),
                    "scroll": scroll,
                    "volume_id": volume_id,
                    "ink_detection_performed": False,
                    "eligible_scroll": bool(scroll is not None and is_eligible_scroll(scroll)),
                }
            )
            result_obj: ExternalRefineResult | dict[str, Any] = stack_res
        else:
            nb_loaded: list[TifxyzMesh] = []
            for nb in neighbor_paths or ():
                if isinstance(nb, TifxyzMesh):
                    nb_loaded.append(load_external_tifxyz(nb))
                elif isinstance(nb, Path) or (isinstance(nb, str) and Path(nb).is_dir()):
                    nb_loaded.append(load_external_tifxyz(nb))
                else:
                    nb_loaded.append(load_external_tifxyz(load_tifxyz_any(nb)))
            single_res = refine_external_tifxyz(
                meshes_in[0],
                client,
                sp_source=sp_client,
                neighbor_meshes=nb_loaded or None,
                out_dir=stage,
                cfg=rcfg,
                level=int(level),
                scroll=scroll,
                volume_id=volume_id,
                ink_source=ink_source,
                purpose=purpose,
                z_scale=z_scale,
                z_offset=z_offset,
                z_shape=z_shape,
                overwrite=True,
            )
            report = _json_safe(
                {
                    "tool": "recto_snap_refine_external",
                    "version": "6.0.0",
                    "mode": "single",
                    "out": str(dest),
                    "ct": safe_ct_location(str(zarr_path_or_url)),
                    "sp": safe_ct_location(str(sp_path_or_url)) if sp_path_or_url is not None else None,
                    "n_wraps": 1,
                    "level": int(level),
                    "scroll": scroll,
                    "volume_id": volume_id,
                    "before_metrics": single_res.before_metrics,
                    "after_metrics": single_res.after_metrics,
                    "deltas": single_res.deltas,
                    "compliance_audit": single_res.compliance_audit,
                    "ink_detection_performed": False,
                    "eligible_scroll": bool(scroll is not None and is_eligible_scroll(scroll)),
                }
            )
            result_obj = single_res
        (stage / "refine_external_report.json").write_text(
            json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8"
        )
        saved = _publish_dir_atomic(stage, dest, overwrite=overwrite)
    report["out"] = str(saved)
    return saved, result_obj, report


__all__ = [
    "LocalZarrClient",
    "atlas_on_zarr",
    "autofocus_on_zarr",
    "book_peel_on_zarr",
    "foliate_on_zarr",
    "grow_from_seed_on_zarr",
    "isosurface_on_zarr",
    "multiscroll_isosurface_on_zarr",
    "open_zarr_client",
    "phase3d_on_zarr",
    "read_ct_crop_concurrent",
    "refine_external_on_zarr",
    "refine_on_zarr",
    "load_tifxyz_any",
    "slab_phase_on_zarr",
    "snap_result_to_tifxyz",
    "snap_tifxyz_on_omezarr",
    "snap_offset_surface_guided",
    "whole_scroll_on_zarr",
]
