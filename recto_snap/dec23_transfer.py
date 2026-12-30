"""Dec 23 ``vctomo-pag1000`` cross-reconstruction ``tifxyz`` mesh transfer.

Implements the inverse affine z-stretch from ``ScrollPrize/villa`` issue #3139
(embedded as exact rationals in ``recto_snap._standalone_io``):

- Measured affine matrix direction is **new -> original**:
      p_original = M @ [p_new, 1]
  where for the issue #3139 z-stretch fits ``z_orig = z_scale * z_new + z_offset``
  with ``x_orig = x_new``, ``y_orig = y_new``.
- Therefore, transferring a ``tifxyz`` mesh **original -> Dec 23** applies ``M^{-1}``:
      p_new = M^{-1} @ [p_original, 1]
  equivalently ``z_new = (z_orig - z_offset) / z_scale`` (~+18 to +40 vox along z!).
- Strictly enforces ``assert_crop_allowed(scroll, dec23_vol_id,
  z0, z1, ...)`` on the target Dec 23 ``.vcd3d.zarr`` volume BEFORE reading any CT chunk
  (failing closed with ``ReservedRegionError`` on reserved z slices OR unregistered
  alternate volumes of the 13 eligible Grand Prize / 3D Ink scrolls!).
- Streams Zarr v3 sharded ``vc-delta3d`` chunks via ``S3ZarrClient``
  (with HTTP Range requests) and re-snaps the transferred mesh onto the sharper Dec 23
  reconstruction using ``recto_snap``.
"""

from __future__ import annotations

import json
import math
from fractions import Fraction
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from ._standalone_io import (
    DEFAULT_SAFETY_MARGIN_VOXELS,
    ELIGIBLE_SCROLLS,
    ReservedRegionError,
    S3ZarrClient,
    TifxyzMesh,
    assert_crop_allowed,
    is_eligible_scroll,
    is_vcd3d_decoder_available,
    write_tifxyz,
)

from .config import SnapConfig
from .io_integration import load_tifxyz_any, read_ct_crop_concurrent, snap_result_to_tifxyz
from .normal_field import densify_grid
from .solver import SnapResult, repair_sheet_switches, snap_surface


def build_affine_new_to_orig(z_scale: float | str, z_offset: float | str) -> np.ndarray:
    """Construct 4x4 float64 matrix ``M`` mapping ``p_original = M @ [p_new, 1]``."""
    zsc = float(z_scale)
    zoff = float(z_offset)
    if not (math.isfinite(zsc) and zsc > 0.0 and math.isfinite(zoff)):
        raise ValueError(f"Invalid affine z params: z_scale={z_scale!r}, z_offset={z_offset!r}")
    mat = np.eye(4, dtype=np.float64)
    mat[2, 2] = zsc
    mat[2, 3] = zoff
    return mat


def resolve_dec23_affine(
    scroll: str,
    orig_vol_id: str,
    dec23_vol_id: str,
    *,
    affine_new_to_orig: np.ndarray | None = None,
    z_scale: float | str | None = None,
    z_offset: float | str | None = None,
    allow_identity: bool = False,
) -> tuple[np.ndarray, float | None, float | None, int | None, str]:
    """Resolve ``M`` (``p_original = M @ [p_new, 1]``) for ``orig_vol_id`` -> ``dec23_vol_id``.

    Returns ``(M_new_to_orig, z_scale_eff, z_offset_eff, known_z_shape, source_label)``.
    Raises ``ReservedRegionError`` immediately (fail-closed) when ``scroll`` is one of the
    13 eligible scrolls and ``dec23_vol_id`` is unregistered with no caller-supplied matrix.
    """
    orig_id = str(orig_vol_id)
    new_id = str(dec23_vol_id)

    if affine_new_to_orig is not None:
        mat = np.asarray(affine_new_to_orig, dtype=np.float64)
        if mat.shape != (4, 4) or not np.isfinite(mat).all():
            raise ValueError(f"affine_new_to_orig must be a finite 4x4 matrix, got shape {mat.shape}")
        if abs(float(np.linalg.det(mat))) < 1e-12:
            raise ValueError("affine_new_to_orig is singular")
        if not np.allclose(mat[3, :], [0.0, 0.0, 0.0, 1.0], atol=1e-12):
            raise ValueError(f"affine_new_to_orig must be affine (last row [0, 0, 0, 1]), got {mat[3, :]!r}")
        # Extract pure-z terms for reserved_regions check when matrix is purely axial in z.
        off_z = float(mat[2, 3])
        sc_z = float(mat[2, 2])
        known_z = None
        if scroll in ELIGIBLE_SCROLLS and new_id == ELIGIBLE_SCROLLS[scroll].dec23_volume_id:
            known_z = ELIGIBLE_SCROLLS[scroll].dec23_z_shape
        return mat, sc_z, off_z, known_z, "caller_supplied_4x4"

    if z_scale is not None or z_offset is not None:
        if z_scale is None or z_offset is None:
            raise ValueError("Both z_scale and z_offset must be provided together")
        mat = build_affine_new_to_orig(z_scale, z_offset)
        known_z = None
        if scroll in ELIGIBLE_SCROLLS and new_id == ELIGIBLE_SCROLLS[scroll].dec23_volume_id:
            known_z = ELIGIBLE_SCROLLS[scroll].dec23_z_shape
        return mat, float(z_scale), float(z_offset), known_z, "caller_supplied_z_affine"

    if scroll in ELIGIBLE_SCROLLS:
        spec = ELIGIBLE_SCROLLS[scroll]
        if new_id == spec.orig_volume_id and orig_id == spec.orig_volume_id:
            return np.eye(4, dtype=np.float64), 1.0, 0.0, spec.orig_z_shape, "identity_original_volume"
        if (
            new_id == spec.dec23_volume_id
            and orig_id == spec.orig_volume_id
            and spec.dec23_z_scale is not None
            and spec.dec23_z_offset is not None
        ):
            mat = build_affine_new_to_orig(spec.dec23_z_scale, spec.dec23_z_offset)
            return (
                mat,
                float(Fraction(spec.dec23_z_scale)),
                float(Fraction(spec.dec23_z_offset)),
                spec.dec23_z_shape,
                "villa_issue_3139_dec23_affine",
            )
        for vid, vs, sc_s, off_s, _err, note in spec.extra_transforms:
            if new_id == vid and orig_id == spec.orig_volume_id:
                mat = build_affine_new_to_orig(sc_s, off_s)
                return mat, float(Fraction(sc_s)), float(Fraction(off_s)), int(vs), note
        # Fail closed via _standalone_io.assert_crop_allowed!
        assert_crop_allowed(scroll, new_id, 0, 1, purpose="transfer")
        raise ReservedRegionError(
            f"Unregistered volume pair {orig_id} -> {new_id} for eligible scroll {scroll} (fail-closed)."
        )

    if allow_identity:
        return np.eye(4, dtype=np.float64), 1.0, 0.0, None, "identity_non_eligible"
    raise ValueError(
        f"No registered Dec 23 transform for scroll={scroll} ({orig_id} -> {new_id}); "
        "provide affine_new_to_orig, z_scale/z_offset, or allow_identity=True"
    )


def apply_affine_xyz(points_xyz: np.ndarray, valid: np.ndarray, matrix_4x4: np.ndarray) -> np.ndarray:
    """Apply a 4x4 homogeneous transform to valid XYZ vertices, leaving invalid vertices unchanged."""
    pts = np.asarray(points_xyz, dtype=np.float64).copy()
    v = np.asarray(valid, dtype=bool) & np.isfinite(pts).all(axis=-1)
    if not v.any():
        return pts
    mat = np.asarray(matrix_4x4, dtype=np.float64)
    hom = np.concatenate([pts[v], np.ones((int(v.sum()), 1), dtype=np.float64)], axis=1)
    pts[v] = (hom @ mat.T)[:, :3]
    return pts


def _is_tilted_z_affine(matrix_4x4: np.ndarray) -> bool:
    """Return True if ``z_orig`` depends on ``x_new`` or ``y_new`` (non-zero tilt/shear)."""
    return bool(abs(float(matrix_4x4[2, 0])) > 1e-12 or abs(float(matrix_4x4[2, 1])) > 1e-12)


def _assert_dec23_box_allowed(
    scroll: str,
    dec23_vol_id: str,
    lo_xyz: np.ndarray,
    hi_xyz: np.ndarray,
    m_new_to_orig: np.ndarray,
    *,
    purpose: str,
    z_check_scale: float | None,
    z_check_off: float | None,
    z_shape: int | None,
    margin_voxels: float | str | Fraction,
) -> dict[str, Any]:
    """Enforce ``reserved_regions.assert_crop_allowed`` for both pure-z and tilted 4x4 affines.

    For an affine map ``p_orig = M @ [p_new, 1]`` whose z-row depends on x or y,
    extrema of ``z_orig`` over the axis-aligned target crop box occur at its 8 corners.
    All 8 corners (padded by ``margin_voxels``) are mapped to original-volume coordinates
    and validated against ``spec.orig_volume_id`` so no tilted matrix can bypass the guard.
    """
    if is_eligible_scroll(scroll) and _is_tilted_z_affine(m_new_to_orig):
        spec = ELIGIBLE_SCROLLS[scroll]
        corners_new = np.array(
            [
                [x, y, z, 1.0]
                for x in (float(lo_xyz[0]), float(hi_xyz[0]))
                for y in (float(lo_xyz[1]), float(hi_xyz[1]))
                for z in (float(lo_xyz[2]), float(hi_xyz[2]))
            ],
            dtype=np.float64,
        )
        corners_orig_z = (corners_new @ m_new_to_orig.T)[:, 2]
        eff_margin = float(max(DEFAULT_SAFETY_MARGIN_VOXELS, Fraction(str(margin_voxels))))
        orig_z0 = max(0, int(math.floor(float(np.min(corners_orig_z)) - eff_margin)))
        orig_z1 = int(math.ceil(float(np.max(corners_orig_z)) + eff_margin))
        if orig_z1 <= orig_z0:
            raise ReservedRegionError(
                f"Tilted 4x4 transform maps box to invalid original z-interval [{orig_z0}, {orig_z1}) for {scroll}."
            )
        audit = assert_crop_allowed(
            scroll,
            spec.orig_volume_id,
            orig_z0,
            orig_z1,
            purpose=purpose,
        )
        audit = dict(audit)
        audit["check_mode"] = "tilted_4x4_8_corner_orig_volume"
        audit["dec23_volume_id"] = str(dec23_vol_id)
        audit["dec23_crop_z_range"] = [int(lo_xyz[2]), int(hi_xyz[2])]
        audit["mapped_orig_z_range_with_margin"] = [orig_z0, orig_z1]
        audit["margin_voxels"] = eff_margin
        return audit

    return assert_crop_allowed(
        scroll,
        str(dec23_vol_id),
        int(lo_xyz[2]),
        int(hi_xyz[2]),
        purpose=purpose,
        z_scale=z_check_scale,
        z_offset=z_check_off,
        z_shape=z_shape,
        margin_voxels=margin_voxels,
    )


def _read_crop_from_source(
    dec23_zarr_path: str | Path | None,
    lo_xyz: np.ndarray,
    hi_xyz: np.ndarray,
    *,
    vol_zyx: np.ndarray | None = None,
    origin_xyz: np.ndarray | None = None,
    full_shape_zyx: Sequence[int] | None = None,
    zarr_client: Any = None,
    max_workers: int = 8,
) -> tuple[np.ndarray, np.ndarray, list[int]]:
    """Read ``[z0:z1, y0:y1, x0:x1]`` from an in-memory volume, local Zarr v3, or ``S3ZarrClient``."""
    if vol_zyx is not None:
        org = np.zeros(3, dtype=np.float64) if origin_xyz is None else np.asarray(origin_xyz, dtype=np.float64)
        # Check against the true full volume height (not a cropped subvolume's shape!).
        if full_shape_zyx is not None:
            return np.asarray(vol_zyx), org, [int(x) for x in full_shape_zyx]
        return (
            np.asarray(vol_zyx),
            org,
            [int(round(org[2])) + int(vol_zyx.shape[0]), int(round(org[1])) + int(vol_zyx.shape[1]), int(round(org[0])) + int(vol_zyx.shape[2])],
        )

    if zarr_client is not None:
        shape_zyx = [int(x) for x in zarr_client.level_info(0).shape]
        lo = np.maximum(0, lo_xyz)
        hi = np.minimum(np.array(shape_zyx[::-1], dtype=int), hi_xyz)
        vol = read_ct_crop_concurrent(
            zarr_client, int(lo[2]), int(hi[2]), int(lo[1]), int(hi[1]), int(lo[0]), int(hi[0]), max_workers=max_workers
        )
        return vol, lo.astype(np.float64), shape_zyx

    if dec23_zarr_path is None:
        raise ValueError("Provide dec23_zarr_path, zarr_client, or vol_zyx")

    p_str = str(dec23_zarr_path)
    p = Path(p_str)
    if p.exists() and not (p_str.startswith("http://") or p_str.startswith("https://") or p_str.startswith("s3://")):
        import zarr

        store = zarr.open(str(p), mode="r")
        arr = store["0"] if hasattr(store, "__getitem__") and not hasattr(store, "ndim") else store
        shape_zyx = [int(x) for x in arr.shape]
        lo = np.maximum(0, lo_xyz)
        hi = np.minimum(np.array(shape_zyx[::-1], dtype=int), hi_xyz)
        vol = np.asarray(arr[int(lo[2]) : int(hi[2]), int(lo[1]) : int(hi[1]), int(lo[0]) : int(hi[0])])
        return vol, lo.astype(np.float64), shape_zyx

    client = S3ZarrClient(p_str)
    info = client.level_info(0)
    if info.zarr_format == 3 and not is_vcd3d_decoder_available():
        codecs = info.raw_meta.get("codecs", [])
        uses_vcd3d = any("vc-delta3d" in json.dumps(c) or "vcd3d" in json.dumps(c) for c in codecs)
        if uses_vcd3d:
            raise RuntimeError(
                f"Target volume {p_str} uses 'vc-delta3d' codec, which is not available in this Python environment."
            )
    shape_zyx = [int(x) for x in info.shape]
    lo = np.maximum(0, lo_xyz)
    hi = np.minimum(np.array(shape_zyx[::-1], dtype=int), hi_xyz)
    vol = read_ct_crop_concurrent(
        client, int(lo[2]), int(hi[2]), int(lo[1]), int(hi[1]), int(lo[0]), int(hi[0]), max_workers=max_workers
    )
    return vol, lo.astype(np.float64), shape_zyx


def transfer_tifxyz_to_dec23_vcd3d(
    tifxyz_path: str | Path | TifxyzMesh,
    scroll: str,
    orig_vol_id: str,
    dec23_vol_id: str,
    dec23_zarr_path: str | Path | None,
    out_dir: str | Path | None,
    cfg: SnapConfig | None = None,
    *,
    affine_new_to_orig: np.ndarray | None = None,
    z_scale: float | str | None = None,
    z_offset: float | str | None = None,
    purpose: str = "transfer",
    margin_voxels: float | str = DEFAULT_SAFETY_MARGIN_VOXELS,
    row_slice: tuple[int, int] | None = None,
    col_slice: tuple[int, int] | None = None,
    dense_step_vox: float | None = None,
    repair_pockets: bool = False,
    allow_identity: bool = False,
    dry_run_no_snap: bool = False,
    vol_zyx: np.ndarray | None = None,
    origin_xyz: np.ndarray | None = None,
    full_shape_zyx: Sequence[int] | None = None,
    zarr_client: Any = None,
    max_workers: int = 8,
    overwrite: bool = False,
) -> dict[str, Any]:
    """Transfer a ``tifxyz`` mesh from original scan to Dec 23 ``.vcd3d.zarr`` via ``M^{-1}`` and re-snap.

    Direction sanity:
      ``p_original = M @ [p_new, 1]``  (issue #3139)
      ``p_new      = M^{-1} @ [p_original, 1]``
    """
    cfg = cfg or SnapConfig(voxel_um=ELIGIBLE_SCROLLS[scroll].orig_voxel_um if scroll in ELIGIBLE_SCROLLS else 9.362)
    cfg.validate()

    # 1. Resolve M (new -> orig) and compute inverse M^{-1} (orig -> new).
    # Fails closed immediately on unregistered alternate volumes of eligible scrolls!
    m_new_to_orig, sc_z, off_z, known_z_shape, transform_source = resolve_dec23_affine(
        scroll,
        orig_vol_id,
        dec23_vol_id,
        affine_new_to_orig=affine_new_to_orig,
        z_scale=z_scale,
        z_offset=z_offset,
        allow_identity=allow_identity,
    )
    m_orig_to_new = np.linalg.inv(m_new_to_orig)

    # 2. Load mesh (supports path/S3 or in-memory TifxyzMesh).
    if isinstance(tifxyz_path, TifxyzMesh):
        src_mesh = tifxyz_path
    else:
        src_mesh = load_tifxyz_any(tifxyz_path)

    pts_orig = src_mesh.coords_xyz().astype(np.float64)
    valid = src_mesh.valid_mask()
    if row_slice is not None:
        pts_orig = pts_orig[row_slice[0] : row_slice[1]]
        valid = valid[row_slice[0] : row_slice[1]]
    if col_slice is not None:
        pts_orig = pts_orig[:, col_slice[0] : col_slice[1]]
        valid = valid[:, col_slice[0] : col_slice[1]]

    subdiv = 1
    if dense_step_vox is not None:
        pts_orig, valid, subdiv = densify_grid(pts_orig, float(dense_step_vox), valid)

    if not valid.any():
        raise ValueError("Selected tifxyz window has zero valid vertices")

    # 3. Apply M^{-1}: p_new = M^{-1} @ [p_original, 1].
    pts_new = apply_affine_xyz(pts_orig, valid, m_orig_to_new)
    dz = pts_new[valid, 2] - pts_orig[valid, 2]
    z_shift_stats = {
        "min_vox": float(np.min(dz)),
        "median_vox": float(np.median(dz)),
        "max_vox": float(np.max(dz)),
    }

    # 4. Enforce reserved-region guard BEFORE reading a single byte of CT data!
    margin = int(math.ceil(cfg.reach_vox)) + 8
    vpts_new = pts_new[valid]
    lo = np.maximum(0, np.floor(vpts_new.min(axis=0) - margin).astype(int))
    hi = np.ceil(vpts_new.max(axis=0) + margin).astype(int)

    # Pass caller-supplied z_scale/z_offset only when overriding/unregistered.
    use_caller_tr = transform_source in ("caller_supplied_4x4", "caller_supplied_z_affine")
    z_check_scale = sc_z if use_caller_tr else None
    z_check_off = off_z if use_caller_tr else None
    if full_shape_zyx is not None:
        target_z_shape: int | None = int(full_shape_zyx[0])
    elif known_z_shape is not None:
        target_z_shape = int(known_z_shape)
    elif vol_zyx is not None:
        org_z0 = int(round(float(origin_xyz[2]))) if origin_xyz is not None else 0
        target_z_shape = org_z0 + int(vol_zyx.shape[0])
    elif zarr_client is not None:
        target_z_shape = int(zarr_client.level_info(0).shape[0])
    else:
        target_z_shape = None
    if target_z_shape is not None:
        hi[2] = min(hi[2], target_z_shape)
    if hi[2] <= lo[2]:
        raise ValueError(f"Empty target z-interval [{lo[2]}, {hi[2]}) after affine transfer")

    # Exact reserved-region guard (handles both pure-z and tilted 4x4 affines!).
    audit = _assert_dec23_box_allowed(
        scroll,
        str(dec23_vol_id),
        lo,
        hi,
        m_new_to_orig,
        purpose=purpose,
        z_check_scale=z_check_scale,
        z_check_off=z_check_off,
        z_shape=target_z_shape,
        margin_voxels=margin_voxels,
    )

    out_path: Path | None = Path(out_dir) if out_dir is not None else None
    if dry_run_no_snap:
        mesh_tr = TifxyzMesh(
            x=np.where(valid, pts_new[..., 0], -1.0).astype(np.float32),
            y=np.where(valid, pts_new[..., 1], -1.0).astype(np.float32),
            z=np.where(valid, pts_new[..., 2], -1.0).astype(np.float32),
            mask=np.where(valid, 255, 0).astype(np.uint8),
            meta={
                **src_mesh.meta,
                "format": "tifxyz",
                "type": "seg",
                "base_shape_zyx": [target_z_shape, 0, 0] if target_z_shape is not None else src_mesh.meta.get("base_shape_zyx"),
                "dec23_transfer": {
                    "scroll": scroll,
                    "orig_vol_id": str(orig_vol_id),
                    "dec23_vol_id": str(dec23_vol_id),
                    "transform_source": transform_source,
                    "affine_new_to_orig": m_new_to_orig.tolist(),
                    "affine_orig_to_new": m_orig_to_new.tolist(),
                    "z_shift_vox_stats": z_shift_stats,
                    "reserved_region_audit": audit,
                    "snapped": False,
                },
            },
        )
        if out_path is not None:
            write_tifxyz(mesh_tr, out_path, overwrite=overwrite)
            (out_path / "transfer_report.json").write_text(
                json.dumps(mesh_tr.meta["dec23_transfer"], indent=2) + "\n", encoding="utf-8"
            )
        return {
            "out_dir": out_path,
            "mesh_transferred": mesh_tr,
            "points_transferred": pts_new,
            "valid": valid,
            "snap_result": None,
            "affine_new_to_orig": m_new_to_orig,
            "affine_orig_to_new": m_orig_to_new,
            "z_shift_vox_stats": z_shift_stats,
            "reserved_region_audit": audit,
            "transform_source": transform_source,
            "crop_origin_xyz": lo.astype(np.float64),
            "crop_shape_zyx": None,
        }

    # 5. Stream target Dec 23 .vcd3d.zarr chunk crop (only AFTER reserved_regions check passed!).
    vol, org, resolved_full_shape = _read_crop_from_source(
        dec23_zarr_path,
        lo,
        hi,
        vol_zyx=vol_zyx,
        origin_xyz=origin_xyz,
        full_shape_zyx=full_shape_zyx if full_shape_zyx is not None else ([target_z_shape, 0, 0] if (vol_zyx is not None and target_z_shape is not None) else None),
        zarr_client=zarr_client,
        max_workers=max_workers,
    )
    if vol_zyx is not None and full_shape_zyx is None:
        resolved_full_shape = [
            int(resolved_full_shape[0]),
            int(round(org[1])) + int(vol.shape[1]),
            int(round(org[0])) + int(vol.shape[2]),
        ]
    # Re-verify exact delivered crop box against reserved regions.
    crop_lo = np.array([int(round(org[0])), int(round(org[1])), int(round(org[2]))], dtype=int)
    crop_hi = crop_lo + np.array([int(vol.shape[2]), int(vol.shape[1]), int(vol.shape[0])], dtype=int)
    audit = _assert_dec23_box_allowed(
        scroll,
        str(dec23_vol_id),
        crop_lo,
        crop_hi,
        m_new_to_orig,
        purpose=purpose,
        z_check_scale=z_check_scale,
        z_check_off=z_check_off,
        z_shape=int(resolved_full_shape[0]),
        margin_voxels=margin_voxels,
    )

    # 6. Re-snap transferred mesh onto sharper Dec 23 reconstruction using recto_snap.
    if repair_pockets:
        snap_res: SnapResult = repair_sheet_switches(pts_new, vol, org, cfg, valid=valid)
    else:
        snap_res = snap_surface(pts_new, vol, org, cfg, valid=valid)

    transfer_info = {
        "scroll": scroll,
        "eligible_scroll": bool(is_eligible_scroll(scroll)),
        "orig_vol_id": str(orig_vol_id),
        "dec23_vol_id": str(dec23_vol_id),
        "transform_source": transform_source,
        "direction_note": "p_original = M @ [p_new, 1]; applied M^{-1} to map orig -> dec23",
        "affine_new_to_orig": m_new_to_orig.tolist(),
        "affine_orig_to_new": m_orig_to_new.tolist(),
        "z_shift_vox_stats": z_shift_stats,
        "reserved_region_audit": audit,
        "crop_origin_xyz": [int(v) for v in org],
        "crop_shape_zyx": [int(v) for v in vol.shape],
        "target_full_shape_zyx": [int(v) for v in resolved_full_shape],
        "snapped": True,
        "snap_diagnostics": snap_res.diagnostics,
    }
    out_meta = {
        **src_mesh.meta,
        "base_shape_zyx": [int(v) for v in resolved_full_shape],
        "dec23_transfer": transfer_info,
    }
    out_mesh = snap_result_to_tifxyz(
        snap_res,
        out_meta,
        subdivision=subdiv,
        name=out_path.name if out_path is not None else f"{scroll}_{dec23_vol_id}_transferred",
    )
    if out_path is not None:
        write_tifxyz(out_mesh, out_path, overwrite=overwrite)
        (out_path / "transfer_report.json").write_text(json.dumps(transfer_info, indent=2) + "\n", encoding="utf-8")

    return {
        "out_dir": out_path,
        "mesh_transferred": out_mesh,
        "points_transferred": pts_new,
        "valid": snap_res.valid,
        "snap_result": snap_res,
        "affine_new_to_orig": m_new_to_orig,
        "affine_orig_to_new": m_orig_to_new,
        "z_shift_vox_stats": z_shift_stats,
        "reserved_region_audit": audit,
        "transform_source": transform_source,
        "crop_origin_xyz": org,
        "crop_shape_zyx": [int(v) for v in vol.shape],
    }


__all__ = [
    "apply_affine_xyz",
    "build_affine_new_to_orig",
    "resolve_dec23_affine",
    "transfer_tifxyz_to_dec23_vcd3d",
]
