"""Read-only ScrollPrize / villa interoperability validation for ScrollFoliate v6.2.

Strictly read-only against `/Users/yigitkucuk/Documents/marrow/.vesuvius-cache/villa`
(uses `sys.dont_write_bytecode = True` for any live reader import and asserts `git status --short`
in `.vesuvius-cache/villa` remains completely empty).

Validates:
  1. `.tifxyz` schema (`x/y/z.tif` float32, invalid sentinel `-1.0`, `Z > 0` for valid vertices,
     `mask.tif`, `meta.json` `format="tifxyz"`, `scale`, `uuid`, `type`, `bbox`, `turn`,
     `foliation.turn`, `certificate.tif` in `0..100`) against `villa/lasagna/tifxyz_format.md`,
     `villa/vc_reader/src/cpp/tifxyz/tifxyz.cpp`, and live `villa/spiral-fitting/tifxyz.py::load_tifxyz`
     on BOTH real cached `atlas_v61_native_downloads` samples AND synthetic `global_k12` outputs.
  2. `relative_windings.json` (`vc_pointcollections_json_version: "1"`, document-unique uint64 point IDs,
     `p=[x, y, z]`, `wind_a`, monotone unit-step `+1` per collection, zero cut-ray duplicate radii within
     `merge_tol_vox`, `metadata.winding_is_absolute == False`) against `villa/volume-cartographer`
     `PointCollections.cpp`, `villa/vc_object_store` `PointCollectionInput.cpp`, and live
     `villa/spiral-fitting/pcl_views.py` ingestion.
  3. `.vesuvius-cache/villa` repository cleanliness (`git status --short` empty, zero bytecode writes).
"""

from __future__ import annotations

import json
import math
import subprocess
import sys
import uuid
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import tifffile

TRACK_ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = TRACK_ROOT.parents[2]  # /Users/yigitkucuk/Documents/marrow
CACHE_ROOT = REPO_ROOT / ".vesuvius-cache"
VILLA_ROOT = CACHE_ROOT / "villa"
V61_DOWNLOADS = CACHE_ROOT / "community_eval" / "atlas_v61_native_downloads"
PARIS4_REF_PCL = CACHE_ROOT / "community_eval" / "paris4" / "relative_windings.json"

if str(TRACK_ROOT) not in sys.path:
    sys.path.insert(0, str(TRACK_ROOT))

from recto_snap.global_k12 import export_spiral_fit_constraints  # noqa: E402
from recto_snap.whole_scroll import (  # noqa: E402
    WholeScrollConfig,
    WindingSurface,
    export_whole_scroll_bundle,
    unwrap_whole_scroll,
)


def _import_villa_spiral_fitting_readonly():
    """Import villa's `spiral-fitting` `tifxyz` and `pcl_views` modules strictly read-only.

    Sets `sys.dont_write_bytecode = True` so Python NEVER creates `__pycache__` inside `.vesuvius-cache/villa`.
    """
    sf_dir = VILLA_ROOT / "spiral-fitting"
    if not sf_dir.is_dir():
        pytest.skip(f"villa spiral-fitting directory not found: {sf_dir}")
    prev_flag = sys.dont_write_bytecode
    sys.dont_write_bytecode = True
    added = False
    if str(sf_dir) not in sys.path:
        sys.path.insert(0, str(sf_dir))
        added = True
    try:
        import pcl_views as villa_pcl_views  # type: ignore[import-not-found]
        import tifxyz as villa_tifxyz  # type: ignore[import-not-found]
    finally:
        if added and str(sf_dir) in sys.path:
            sys.path.remove(str(sf_dir))
        sys.dont_write_bytecode = prev_flag
    return villa_tifxyz, villa_pcl_views


def _optional_vc_reader_tifxyz():
    """Return `vc_reader.tifxyz` if built locally in this Python environment, else `None`."""
    try:
        from vc_reader import tifxyz as vcr_tifxyz  # type: ignore[import-not-found]

        return vcr_tifxyz
    except Exception:
        return None


def _is_valid_uuid_string(val: Any) -> bool:
    if not isinstance(val, str) or not val:
        return False
    try:
        parsed = uuid.UUID(val)
    except ValueError:
        return False
    return str(parsed) == val.lower()


def _validate_tifxyz_directory(
    surface_dir: Path,
    *,
    villa_tifxyz: Any,
    vcr_tifxyz: Any | None,
    require_v62_turn_fields: bool,
    expected_turn: int | None = None,
    require_cert_0_100: bool = True,
) -> dict[str, Any]:
    """Validate one `.tifxyz` surface directory against `tifxyz_format.md`, `vc_reader`, and `spiral-fitting`."""
    assert surface_dir.is_dir(), f"Missing surface directory: {surface_dir}"
    for req in ("x.tif", "y.tif", "z.tif", "meta.json"):
        assert (surface_dir / req).is_file(), f"Missing required tifxyz file {req} in {surface_dir}"

    x_img = tifffile.imread(surface_dir / "x.tif")
    y_img = tifffile.imread(surface_dir / "y.tif")
    z_img = tifffile.imread(surface_dir / "z.tif")

    # tifxyz_format.md §2 & §3.1: identical 2D single-channel float32 images
    for name, arr in (("x.tif", x_img), ("y.tif", y_img), ("z.tif", z_img)):
        assert arr.ndim == 2, f"{surface_dir}/{name} must be single-channel 2D, got shape {arr.shape}"
        assert arr.dtype == np.float32, f"{surface_dir}/{name} must be float32, got {arr.dtype}"
    assert x_img.shape == y_img.shape == z_img.shape, f"Mismatched xyz shapes in {surface_dir}"

    # tifxyz_format.md §4.1–4.2 & vc_reader::vertexValid:
    # invalid sentinel (-1, -1, -1), valid vertices have finite coordinates and Z > 0
    sentinel_invalid = (x_img == -1.0) & (y_img == -1.0) & (z_img == -1.0)
    z_invalid = z_img <= 0.0
    assert np.array_equal(sentinel_invalid, z_invalid), (
        f"Invalid sentinel (-1,-1,-1) mismatch with Z <= 0 in {surface_dir}: "
        f"sentinel={int(sentinel_invalid.sum())}, z<=0={int(z_invalid.sum())}"
    )
    valid = ~sentinel_invalid
    assert bool(valid.any()), f"Surface {surface_dir} has zero valid vertices"
    assert np.isfinite(x_img[valid]).all()
    assert np.isfinite(y_img[valid]).all()
    assert np.isfinite(z_img[valid]).all()
    assert float(z_img[valid].min()) > 0.0, f"Valid vertex with Z <= 0 violates tifxyz_format.md §4.2 in {surface_dir}"

    # Optional mask.tif consistency (§4.3 & §6: uint8, 255=keep, 0=invalid)
    mask_path = surface_dir / "mask.tif"
    if mask_path.is_file():
        mask_img = tifffile.imread(mask_path)
        assert mask_img.dtype == np.uint8, f"mask.tif must be uint8 in {surface_dir}, got {mask_img.dtype}"
        m_ch0 = mask_img[..., 0] if mask_img.ndim == 3 else mask_img
        assert m_ch0.shape[0] % x_img.shape[0] == 0 and m_ch0.shape[1] % x_img.shape[1] == 0
        if m_ch0.shape == x_img.shape:
            assert np.array_equal(m_ch0 >= 255, valid), f"mask.tif disagrees with (-1,-1,-1) validity in {surface_dir}"

    # meta.json schema (tifxyz_format.md §5 & vc_reader::parseMetadata)
    meta = json.loads((surface_dir / "meta.json").read_text(encoding="utf-8"))
    assert isinstance(meta, dict)
    assert meta.get("format") == "tifxyz", f"Bad format in {surface_dir}/meta.json: {meta.get('format')!r}"
    assert meta.get("type") == "seg", f"Bad type in {surface_dir}/meta.json: {meta.get('type')!r}"
    assert _is_valid_uuid_string(meta.get("uuid")), f"Invalid uuid in {surface_dir}/meta.json: {meta.get('uuid')!r}"

    scale = meta.get("scale")
    assert isinstance(scale, list) and len(scale) == 2, f"Bad scale in {surface_dir}/meta.json: {scale!r}"
    sx, sy = float(scale[0]), float(scale[1])
    assert math.isfinite(sx) and sx > 0.0 and math.isfinite(sy) and sy > 0.0
    # §5.1 reciprocal grid density check: never accidentally write step size (> 1) into scale
    assert sx <= 1.0 + 1e-6 and sy <= 1.0 + 1e-6, f"scale={scale} looks like step instead of reciprocal density"

    # Mirror vc_reader::checkScale: measured median neighbor spacing along cols (~1/sx) and rows (~1/sy)
    xyz_f64 = np.stack([x_img, y_img, z_img], axis=-1).astype(np.float64)
    mu = valid[:, 1:] & valid[:, :-1]
    mv = valid[1:, :] & valid[:-1, :]
    if bool(mu.any()):
        du_med = float(np.median(np.linalg.norm(xyz_f64[:, 1:] - xyz_f64[:, :-1], axis=-1)[mu]))
        if du_med > 0.0:
            assert 0.35 <= du_med * sx <= 2.5, f"scale[0]={sx} inconsistent with measured col step {du_med} in {surface_dir}"
    if bool(mv.any()):
        dv_med = float(np.median(np.linalg.norm(xyz_f64[1:, :] - xyz_f64[:-1, :], axis=-1)[mv]))
        if dv_med > 0.0:
            assert 0.35 <= dv_med * sy <= 2.5, f"scale[1]={sy} inconsistent with measured row step {dv_med} in {surface_dir}"

    bbox = meta.get("bbox")
    assert isinstance(bbox, list) and len(bbox) == 2 and len(bbox[0]) == 3 and len(bbox[1]) == 3
    exp_lo = [float(x_img[valid].min()), float(y_img[valid].min()), float(z_img[valid].min())]
    exp_hi = [float(x_img[valid].max()), float(y_img[valid].max()), float(z_img[valid].max())]
    for a in range(3):
        assert float(bbox[0][a]) == pytest.approx(exp_lo[a], abs=1e-2)
        assert float(bbox[1][a]) == pytest.approx(exp_hi[a], abs=1e-2)

    if require_v62_turn_fields:
        assert isinstance(meta.get("turn"), int) and not isinstance(meta.get("turn"), bool)
        assert isinstance(meta.get("foliation"), dict)
        assert isinstance(meta["foliation"].get("turn"), int) and not isinstance(meta["foliation"].get("turn"), bool)
        assert meta["turn"] == meta["foliation"]["turn"]
        if expected_turn is not None:
            assert meta["turn"] == expected_turn
        if "winding_index" in meta:
            assert meta["winding_index"] == meta["turn"]
    else:
        assert isinstance(meta.get("winding_index"), int)
        if "turn" in meta:
            assert meta["turn"] == meta["winding_index"]
        if "foliation" in meta:
            assert meta["foliation"]["turn"] == meta["winding_index"]

    # certificate.tif channel check (0..100 float32; v6.2 also guarantees exact 0.0 on invalid vertices)
    cert_path = surface_dir / "certificate.tif"
    cert_min, cert_max = float("nan"), float("nan")
    if require_cert_0_100 or cert_path.is_file():
        assert cert_path.is_file(), f"Missing certificate.tif in {surface_dir}"
        cert_img = tifffile.imread(cert_path)
        assert cert_img.ndim == 2 and cert_img.shape == x_img.shape
        assert cert_img.dtype == np.float32
        assert np.isfinite(cert_img).all()
        cert_min, cert_max = float(cert_img.min()), float(cert_img.max())
        assert cert_min >= 0.0 and cert_max <= 100.0 + 1e-4, f"certificate.tif out of 0..100: [{cert_min}, {cert_max}]"
        if require_v62_turn_fields and bool((~valid).any()):
            assert float(np.max(np.abs(cert_img[~valid]))) == 0.0

    # LIVE villa/spiral-fitting/tifxyz.py::load_tifxyz read-only round-trip
    patch = villa_tifxyz.load_tifxyz(str(surface_dir))
    assert tuple(patch.zyxs.shape) == (x_img.shape[0], x_img.shape[1], 3)
    assert int(patch.valid_vertex_mask.sum()) == int(valid.sum())
    assert bool(patch.valid_quad_mask.any())
    assert math.isfinite(float(patch.area)) and float(patch.area) > 0.0
    assert patch.uuid == meta["uuid"]

    # Optional native vc_reader check if compiled in local venv
    if vcr_tifxyz is not None:
        surf = vcr_tifxyz.read(str(surface_dir), mask=True)
        assert tuple(surf.xyz.shape) == (x_img.shape[0], x_img.shape[1], 3)
        assert int(np.asarray(surf.valid).sum()) == int(valid.sum())
        md = vcr_tifxyz.read_metadata(str(surface_dir))
        assert md.uuid == meta["uuid"]
        assert md.scale[0] == pytest.approx(sy, rel=1e-5)
        assert md.scale[1] == pytest.approx(sx, rel=1e-5)

    return {
        "shape": x_img.shape,
        "valid_vertices": int(valid.sum()),
        "valid_quads": int(patch.valid_quad_mask.sum()),
        "scale": [sx, sy],
        "cert_min": cert_min,
        "cert_max": cert_max,
    }


def _validate_relative_windings_json(
    rel_path: Path,
    *,
    villa_pcl_views: Any,
    umbilicus_xyz: np.ndarray | None = None,
    merge_tol_vox: float = 3.5,
    require_exact_unit_step: bool = True,
) -> dict[str, Any]:
    """Validate `relative_windings.json` against villa `PointCollections.cpp`, `PointCollectionInput.cpp`,
    and live `spiral-fitting/pcl_views.py` ingestion."""
    data = json.loads(rel_path.read_text(encoding="utf-8"))
    assert isinstance(data, dict)
    # PointCollections.cpp:591 & PointCollectionInput.cpp:39: exact string "1"
    assert data.get("vc_pointcollections_json_version") == "1", (
        f"Expected vc_pointcollections_json_version == '1', got {data.get('vc_pointcollections_json_version')!r}"
    )
    cols = data.get("collections")
    assert isinstance(cols, dict) and len(cols) > 0, "Expected non-empty collections dict"

    seen_point_ids: set[int] = set()
    n_points_total = 0
    n_pairs_total = 0
    in_mem_pcls: dict[int, dict[str, Any]] = {}

    def _umb_xy_at(zq: float) -> tuple[float, float]:
        assert umbilicus_xyz is not None
        if umbilicus_xyz.shape[0] == 1:
            return float(umbilicus_xyz[0, 0]), float(umbilicus_xyz[0, 1])
        zs = umbilicus_xyz[:, 2]
        cx = float(np.interp(zq, zs, umbilicus_xyz[:, 0]))
        cy = float(np.interp(zq, zs, umbilicus_xyz[:, 1]))
        return cx, cy

    for col_key, col in cols.items():
        # PointCollections.cpp:604: uint64_t id = std::stoull(it.key())
        col_id = int(col_key)
        assert col_id >= 0 and str(col_id) == col_key
        assert isinstance(col, dict)
        assert isinstance(col.get("name"), str) and len(col["name"]) > 0

        # Critical: PointCollections.cpp:93 defaults missing winding_is_absolute to True!
        meta = col.get("metadata")
        assert isinstance(meta, dict), f"Collection {col_key} missing metadata dict"
        assert meta.get("winding_is_absolute") is False, (
            f"Collection {col_key} must explicitly set metadata.winding_is_absolute == False"
        )

        if "uuid" in col:
            assert _is_valid_uuid_string(col["uuid"]), f"Invalid collection uuid in {col_key}"
        if "color" in col:
            assert isinstance(col["color"], list) and len(col["color"]) == 3
            assert all(isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v) for v in col["color"])
        if "autoFillMode" in col:
            assert isinstance(col["autoFillMode"], int) and 0 <= col["autoFillMode"] <= 3
        if "autoFillConstant" in col:
            assert isinstance(col["autoFillConstant"], (int, float)) and math.isfinite(float(col["autoFillConstant"]))

        pts = col.get("points")
        assert isinstance(pts, dict) and len(pts) >= 2, f"Collection {col_key} must have >= 2 points"

        # Sort by int(point_id) exactly as pcl_views.py:67 does
        ordered_items = sorted(pts.items(), key=lambda kv: int(kv[0]))
        ws: list[float] = []
        coords: list[list[float]] = []
        pcl_points_mem: dict[int, dict[str, Any]] = {}

        for pt_key, pt in ordered_items:
            pt_id = int(pt_key)
            assert pt_id >= 0 and str(pt_id) == pt_key
            # PointCollectionInput.cpp::collidingCollections: point IDs MUST be unique across whole document!
            assert pt_id not in seen_point_ids, f"Duplicate document-scoped point ID {pt_id} in collection {col_key}"
            seen_point_ids.add(pt_id)

            assert isinstance(pt, dict)
            p_xyz = pt.get("p")
            assert isinstance(p_xyz, list) and len(p_xyz) == 3
            assert all(isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(float(v)) for v in p_xyz)
            w_a = pt.get("wind_a")
            assert isinstance(w_a, (int, float)) and not isinstance(w_a, bool) and math.isfinite(float(w_a))
            if "creation_time" in pt:
                assert isinstance(pt["creation_time"], int) and not isinstance(pt["creation_time"], bool)

            p_f = [float(p_xyz[0]), float(p_xyz[1]), float(p_xyz[2])]
            ws.append(float(w_a))
            coords.append(p_f)
            pcl_points_mem[pt_id] = {
                "id": pt_id,
                "collectionId": col_id,
                "p": p_f,
                "zyx": np.asarray([p_f[2], p_f[1], p_f[0]], dtype=np.float32),
                "winding_annotation": float(w_a),
                "creation_time": int(pt.get("creation_time", 0)),
            }

        n_points_total += len(ws)
        n_pairs_total += len(ws) - 1

        if require_exact_unit_step:
            for a, b in zip(ws[:-1], ws[1:]):
                assert b - a == 1.0, f"Non-+1 wind_a step in collection {col_key} ({col['name']}): {ws}"

        coords_np = np.asarray(coords, dtype=np.float64)
        # Zero duplicate / co-located points within merge_tol_vox
        seg_dists = np.linalg.norm(np.diff(coords_np, axis=0), axis=1)
        assert bool(np.all(seg_dists >= float(merge_tol_vox) - 1e-6)), (
            f"Duplicate/too-close points within merge_tol_vox={merge_tol_vox} in {col['name']}: {seg_dists.tolist()}"
        )
        if umbilicus_xyz is not None:
            radii = np.array(
                [math.hypot(pt[0] - _umb_xy_at(pt[2])[0], pt[1] - _umb_xy_at(pt[2])[1]) for pt in coords_np],
                dtype=np.float64,
            )
            dr = np.diff(radii)
            assert bool(np.all(dr >= float(merge_tol_vox) - 1e-6)), (
                f"Cut-ray duplicate or non-monotone radii in {col['name']}: radii={radii.tolist()}, dr={dr.tolist()}"
            )

        in_mem_pcls[col_id] = {
            "id": col_id,
            "name": col["name"],
            "source_file": str(rel_path),
            "metadata": dict(meta),
            "sampling_group": "relative_windings",
            "points": pcl_points_mem,
        }

    # LIVE villa/spiral-fitting/pcl_views.py ingestion test
    all_zs = [pt["zyx"][0] for pcl in in_mem_pcls.values() for pt in pcl["points"].values()]
    z_begin = float(min(all_zs)) - 1.0
    z_end = float(max(all_zs)) + 2.0
    cross_patch, strips, strip_groups = villa_pcl_views.regular_pcl_views(
        in_mem_pcls,
        verified_patches={},
        z_begin=z_begin,
        z_end=z_end,
        z_margin=10.0,
        min_point_spacing=0.0,
    )
    assert len(cross_patch) == 0
    assert len(strips) == len(cols), f"pcl_views dropped strips: {len(strips)} vs {len(cols)}"
    assert all(g == "relative_windings" for g in strip_groups)
    for st in strips:
        assert st["zyxs"].shape[0] >= 2
        if require_exact_unit_step:
            diffs = np.diff(st["windings"])
            assert bool(np.allclose(diffs, 1.0, atol=1e-6)), f"pcl_views strip winding diffs != +1: {diffs}"

    return {
        "n_collections": len(cols),
        "n_points": n_points_total,
        "n_pairs": n_pairs_total,
        "n_strips_ingested": len(strips),
    }


def _make_synthetic_spiral(
    *,
    shape_zyx: tuple[int, int, int] = (28, 128, 128),
    n_wraps: int = 4,
    r0: float = 16.0,
    pitch: float = 10.5,
    sense: int = 1,
    origin_xyz: tuple[float, float, float] = (0.0, 0.0, 100.0),
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build a synthetic 3D Archimedean spiral with positive global Z > 0 (tifxyz_format.md §4.2)."""
    nz, ny, nx = shape_zyx
    cx, cy = 0.5 * (nx - 1), 0.5 * (ny - 1)
    yy, xx = np.meshgrid(np.arange(ny, dtype=np.float64), np.arange(nx, dtype=np.float64), indexing="ij")
    dy = yy - cy
    dx = xx - cx
    rr = np.hypot(dx, dy)
    th = np.arctan2(dy, dx)
    th_out = np.where(th < 0.0, th + 2.0 * np.pi, th) if sense >= 0 else np.where(th <= 0.0, -th, 2.0 * np.pi - th)

    ct_2d = np.full((ny, nx), 22.0, dtype=np.float32)
    sp_2d = np.zeros((ny, nx), dtype=np.float32)
    for k in range(n_wraps):
        rk = r0 + pitch * (k + th_out / (2.0 * np.pi))
        d = np.abs(rr - rk)
        ct_2d += (195.0 * np.exp(-0.5 * (d / 1.05) ** 2)).astype(np.float32)
        sp_2d = np.maximum(sp_2d, np.exp(-0.5 * (d / 0.90) ** 2).astype(np.float32))

    ct_vol = np.broadcast_to(np.clip(ct_2d, 1, 255).astype(np.uint8)[None, :, :], (nz, ny, nx)).copy()
    sp_vol = np.broadcast_to(np.where(sp_2d > 0.35, 255, 0).astype(np.uint8)[None, :, :], (nz, ny, nx)).copy()
    ox, oy, oz = origin_xyz
    umb = np.array([[ox + cx, oy + cy, oz], [ox + cx, oy + cy, oz + float(nz - 1)]], dtype=np.float64)
    return ct_vol, sp_vol, umb


def test_villa_spec_sources_match_v62_contract_readonly() -> None:
    """Read-only check confirming villa spec files exist and define the exact invariants tested here."""
    tifxyz_doc = (VILLA_ROOT / "lasagna" / "tifxyz_format.md").read_text(encoding="utf-8")
    assert '"tifxyz"' in tifxyz_doc
    assert "(-1, -1, -1)" in tifxyz_doc
    assert "Z <= 0" in tifxyz_doc
    assert "scale" in tifxyz_doc and "reciprocal" in tifxyz_doc

    pc_cpp = (VILLA_ROOT / "volume-cartographer" / "core" / "src" / "PointCollections.cpp").read_text(encoding="utf-8")
    assert '#define VC_POINTCOLLECTIONS_JSON_VERSION "1"' in pc_cpp
    assert '"winding_is_absolute"' in pc_cpp
    assert '"wind_a"' in pc_cpp

    pci_cpp = (VILLA_ROOT / "vc_object_store" / "src" / "formats" / "PointCollectionInput.cpp").read_text(encoding="utf-8")
    assert 'vc_pointcollections_json_version' in pci_cpp
    assert "point IDs must be unique within a document" in pci_cpp

    vcr_cpp = (VILLA_ROOT / "vc_reader" / "src" / "cpp" / "tifxyz" / "tifxyz.cpp").read_text(encoding="utf-8")
    assert 'document.value("scale"' in vcr_cpp
    assert 'out.scale = {scale[1].get<double>(), scale[0].get<double>()}' in vcr_cpp


def test_cached_atlas_v61_native_downloads_tifxyz_interop() -> None:
    """Validate real cached `atlas_v61_native_downloads` `.tifxyz` samples across all 4 scrolls
    against `tifxyz_format.md`, `vc_reader` rules, and live `villa/spiral-fitting/tifxyz.py::load_tifxyz`."""
    if not V61_DOWNLOADS.is_dir():
        pytest.skip(f"Cached v6.1 native downloads not present: {V61_DOWNLOADS}")

    villa_tifxyz, _ = _import_villa_spiral_fitting_readonly()
    vcr_tifxyz = _optional_vc_reader_tifxyz()

    scroll_dirs = [p for p in sorted(V61_DOWNLOADS.iterdir()) if p.is_dir() and (p / p.name / "windings").is_dir()]
    assert len(scroll_dirs) >= 1, f"No scroll winding folders found in {V61_DOWNLOADS}"

    checked = 0
    for sc_dir in scroll_dirs:
        w_root = sc_dir / sc_dir.name / "windings"
        windings = sorted([d for d in w_root.iterdir() if d.is_dir() and (d / "meta.json").is_file()])
        assert len(windings) > 0
        # Deterministically sample first, quartiles, and last windings (up to 5 per scroll)
        sample_idx = sorted({0, len(windings) // 4, len(windings) // 2, (3 * len(windings)) // 4, len(windings) - 1})
        for idx in sample_idx:
            stats = _validate_tifxyz_directory(
                windings[idx],
                villa_tifxyz=villa_tifxyz,
                vcr_tifxyz=vcr_tifxyz,
                require_v62_turn_fields=False,
                require_cert_0_100=True,
            )
            assert stats["valid_vertices"] > 0
            assert stats["valid_quads"] > 0
            checked += 1

    assert checked >= 12, f"Expected >= 12 sampled cached surfaces across scrolls, checked {checked}"


@pytest.mark.parametrize("sense", [1, -1])
def test_synthetic_global_k12_v62_tifxyz_and_relative_windings_villa_interop(tmp_path: Path, sense: int) -> None:
    """Validate synthetic `global_k12` v6.2 exports (both chiralities `+1` and `-1`) end-to-end against
    `villa/lasagna/tifxyz_format.md`, `villa/spiral-fitting/tifxyz.py`, `villa/volume-cartographer`
    `PointCollections.cpp`, `villa/vc_object_store` `PointCollectionInput.cpp`, and `villa/spiral-fitting/pcl_views.py`."""
    villa_tifxyz, villa_pcl_views = _import_villa_spiral_fitting_readonly()
    vcr_tifxyz = _optional_vc_reader_tifxyz()

    origin_xyz = (0.0, 0.0, 100.0)
    ct_vol, sp_vol, umb = _make_synthetic_spiral(
        shape_zyx=(28, 128, 128),
        n_wraps=4,
        r0=16.0,
        pitch=10.5,
        sense=sense,
        origin_xyz=origin_xyz,
    )
    cfg = WholeScrollConfig(
        voxel_um=9.362,
        engine="global_k12",
        z_ray_stride=4,
        subdivide_z=True,
        band_r=6,
        mc_recounts=5,
        global_k12_streaming_block_z=16,
    )
    res = unwrap_whole_scroll(
        ct_vol,
        sp_source=sp_vol,
        scroll=f"villa_interop_s{sense}",
        origin_xyz=list(origin_xyz),
        cfg=cfg,
        umbilicus_xyz=umb,
        engine="global_k12",
    )
    assert res.diagnostics["engine"] == "global_k12"
    assert res.diagnostics["chirality"] == sense
    assert res.diagnostics["total_f_smooth"] == 0
    assert res.diagnostics["total_crossings"] == 0
    assert len(res.windings) == 4

    out_dir = tmp_path / f"v62_bundle_s{sense}"
    export_whole_scroll_bundle(res, out_dir, overwrite=True, engine="global_k12")

    # 1. Validate EVERY exported winding `.tifxyz` directory
    for w in res.windings:
        w_dir = out_dir / "windings" / w.name
        stats = _validate_tifxyz_directory(
            w_dir,
            villa_tifxyz=villa_tifxyz,
            vcr_tifxyz=vcr_tifxyz,
            require_v62_turn_fields=True,
            expected_turn=w.winding_index,
            require_cert_0_100=True,
        )
        assert stats["cert_max"] >= 80.0, f"Expected calibrated v6.2 certificate >= 80 on clean spiral, got {stats}"
        assert stats["cert_max"] <= 100.0 + 1e-4

        # Check vc_reader-equivalent scale calibration (scale = [1/step_u, 1/step_v])
        assert stats["scale"][0] == pytest.approx(1.0 / w.step_u_vox, rel=1e-4)
        assert stats["scale"][1] == pytest.approx(1.0 / w.step_v_vox, rel=1e-4)

    # 2. Validate exported `relative_windings.json` against villa PointCollections + pcl_views
    rel_path = out_dir / "relative_windings.json"
    assert rel_path.is_file()
    pcl_stats = _validate_relative_windings_json(
        rel_path,
        villa_pcl_views=villa_pcl_views,
        umbilicus_xyz=res.umbilicus_xyz,
        merge_tol_vox=3.5,
        require_exact_unit_step=True,
    )
    assert pcl_stats["n_collections"] >= 16
    assert pcl_stats["n_pairs"] >= 32
    assert pcl_stats["n_strips_ingested"] == pcl_stats["n_collections"]


def test_relative_windings_cut_ray_dedup_and_split_villa_ingest(tmp_path: Path) -> None:
    """Stress-test `export_spiral_fit_constraints` with overlapping `+x` cut-ray endpoints, missing turns,
    and low-certificate turns, then verify strict villa PointCollections & `pcl_views` ingest compatibility."""
    _, villa_pcl_views = _import_villa_spiral_fitting_readonly()

    cx, cy = 200.0, 200.0
    z_vals = np.array([100.0, 132.0, 164.0, 196.0, 228.0], dtype=np.float64)
    umb = np.array([[cx, cy, 100.0], [cx, cy, 228.0]], dtype=np.float64)
    r0, pitch, merge_tol = 30.0, 14.0, 3.5

    def _mk_turn(t: int, cert_val: float) -> WindingSurface:
        th = np.linspace(-0.015, 2.0 * math.pi + 0.015, 180, dtype=np.float64)
        rad = r0 + pitch * (t + th / (2.0 * math.pi))
        pts = np.zeros((len(z_vals), len(th), 3), dtype=np.float64)
        pts[..., 0] = (cx + rad * np.cos(th))[None, :]
        pts[..., 1] = (cy + rad * np.sin(th))[None, :]
        pts[..., 2] = z_vals[:, None]
        val = np.ones((len(z_vals), len(th)), dtype=bool)
        nrm = np.zeros_like(pts)
        nrm[..., 0] = np.cos(th)[None, :]
        nrm[..., 1] = np.sin(th)[None, :]
        return WindingSurface(
            winding_index=t,
            name=f"w{t:03d}",
            mesh_uuid=str(uuid.uuid5(uuid.NAMESPACE_URL, f"villa-interop-test/w{t:03d}")),
            points_xyz=pts,
            valid=val,
            normals=nrm,
            confidence=np.ones_like(val, dtype=np.float32),
            certificate=np.full(val.shape, cert_val, dtype=np.float32),
            step_u_vox=4.0,
            step_v_vox=32.0,
            voxel_um=9.362,
            area_cm2=1.0,
        )

    windings = [
        _mk_turn(0, 94.0),
        _mk_turn(1, 93.0),
        _mk_turn(2, 91.0),
        _mk_turn(3, 52.0),  # below min_cert=80 -> must split & exclude
        _mk_turn(4, 92.0),
        _mk_turn(5, 92.0),
        _mk_turn(7, 92.0),  # gap 5->7 -> must split
    ]
    out_p = tmp_path / "relative_windings.json"
    info = export_spiral_fit_constraints(
        windings,
        umb,
        sense=1,
        out_path=out_p,
        min_cert=80.0,
        z_step=64,
        n_rays=32,
        merge_tol_vox=merge_tol,
    )
    assert info["n_cut_duplicates_merged"] > 0

    pcl_stats = _validate_relative_windings_json(
        out_p,
        villa_pcl_views=villa_pcl_views,
        umbilicus_xyz=umb,
        merge_tol_vox=merge_tol,
        require_exact_unit_step=True,
    )
    assert pcl_stats["n_collections"] == info["n_collections"]
    assert pcl_stats["n_points"] == info["n_points"]

    # Also cross-check against community reference paris4/relative_windings.json if cached locally
    if PARIS4_REF_PCL.is_file():
        ref_data = json.loads(PARIS4_REF_PCL.read_text(encoding="utf-8"))
        out_data = json.loads(out_p.read_text(encoding="utf-8"))
        assert out_data["vc_pointcollections_json_version"] == str(ref_data["vc_pointcollections_json_version"])
        ref_col = next(iter(ref_data["collections"].values()))
        out_col = next(iter(out_data["collections"].values()))
        for key in ("name", "metadata", "points", "color", "autoFillMode", "autoFillConstant"):
            assert key in ref_col and key in out_col, f"Missing common PCL key {key!r}"
        ref_pt = next(iter(ref_col["points"].values()))
        out_pt = next(iter(out_col["points"].values()))
        for pkey in ("p", "wind_a", "creation_time"):
            assert pkey in ref_pt and pkey in out_pt, f"Missing common point key {pkey!r}"


def test_villa_repo_strictly_clean_and_readonly() -> None:
    """Confirm `.vesuvius-cache/villa` remains completely clean with zero modified/untracked files."""
    proc = subprocess.run(
        ["git", "-C", str(VILLA_ROOT), "status", "--short"],
        capture_output=True,
        text=True,
        check=True,
    )
    assert proc.stdout.strip() == "", f".vesuvius-cache/villa is NOT clean:\n{proc.stdout}"
    assert not (VILLA_ROOT / "spiral-fitting" / "__pycache__").exists(), (
        "Read-only import leaked __pycache__ into .vesuvius-cache/villa/spiral-fitting!"
    )
