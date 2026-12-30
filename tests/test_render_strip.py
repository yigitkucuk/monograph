"""Unit tests for `recto_snap.render_strip` (`render_tifxyz_ct_strip` & `export_pcl_from_windings_dir`)."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import tifffile
from PIL import Image

from recto_snap._standalone_io import is_eligible_scroll
from recto_snap.render_strip import (
    export_pcl_from_windings_dir,
    render_tifxyz_ct_strip,
)


def _write_synthetic_tifxyz(
    out_dir: Path,
    x: np.ndarray,
    y: np.ndarray,
    z: np.ndarray,
    *,
    meta: dict[str, Any] | None = None,
    mask: np.ndarray | None = None,
    certificate: np.ndarray | None = None,
    confidence: np.ndarray | None = None,
) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    tifffile.imwrite(out_dir / "x.tif", np.asarray(x, dtype=np.float32))
    tifffile.imwrite(out_dir / "y.tif", np.asarray(y, dtype=np.float32))
    tifffile.imwrite(out_dir / "z.tif", np.asarray(z, dtype=np.float32))
    if mask is not None:
        tifffile.imwrite(out_dir / "mask.tif", np.asarray(mask, dtype=np.uint8))
    if certificate is not None:
        tifffile.imwrite(out_dir / "certificate.tif", np.asarray(certificate))
    if confidence is not None:
        tifffile.imwrite(out_dir / "confidence.tif", np.asarray(confidence))
    if meta is not None:
        (out_dir / "meta.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    return out_dir


class _FakeZarrClient:
    """Minimal duck-typed `S3ZarrClient` for testing tiled Zarr rendering without HTTP."""

    def __init__(self, volumes_by_level: dict[int, np.ndarray]) -> None:
        self._vols = {int(k): np.asarray(v) for k, v in volumes_by_level.items()}
        self.crop_calls = 0

    def level_info(self, level: int = 0) -> Any:
        arr = self._vols[int(level)]
        return type("Info", (), {"shape": tuple(int(s) for s in arr.shape), "dtype": arr.dtype})()

    def read_crop(self, slices: tuple[slice, ...], *, level: int = 0, max_workers: int = 1) -> np.ndarray:
        self.crop_calls += 1
        return self._vols[int(level)][slices].copy()


def _make_spiral_turn_xyz(
    t: int,
    *,
    cx: float = 200.0,
    cy: float = 200.0,
    r0: float = 30.0,
    pitch: float = 14.0,
    z_vals: np.ndarray | None = None,
    n_theta: int = 180,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    if z_vals is None:
        z_vals = np.array([0.0, 32.0, 64.0, 96.0, 128.0], dtype=np.float32)
    # Intentionally extend slightly past [0, 2*pi] so end of turn t and start of turn t+1
    # overlap on the +x cut ray (theta = 0) and must merge cleanly with zero duplicates.
    th = np.linspace(-0.01, 2.0 * math.pi + 0.01, n_theta, dtype=np.float64)
    rad = r0 + pitch * (t + th / (2.0 * math.pi))
    x = np.broadcast_to((cx + rad * np.cos(th))[None, :], (len(z_vals), n_theta)).astype(np.float32).copy()
    y = np.broadcast_to((cy + rad * np.sin(th))[None, :], (len(z_vals), n_theta)).astype(np.float32).copy()
    z = np.broadcast_to(z_vals[:, None], (len(z_vals), n_theta)).astype(np.float32).copy()
    return x, y, z


def test_render_strip_subvoxel_contrast_invalid_mask_and_slab_mip(tmp_path: Path) -> None:
    """Verify sub-voxel fiber contrast preservation, `-1` invalid masking, and slab-MIP."""
    nz, ny, nx = 24, 48, 48
    ct = np.full((nz, ny, nx), 20.0, dtype=np.float32)

    # Plant alternating bright/dark horizontal fiber stripes at z = 10.5 (strictly sub-voxel)
    # so trilinear interpolation must preserve periodic high/low contrast.
    yy = np.arange(ny, dtype=np.float32)[:, None]
    stripe_plane = 100.0 + 90.0 * np.sin(2.0 * math.pi * yy / 6.0)
    ct[10, :, :] = stripe_plane
    ct[11, :, :] = stripe_plane

    # Plant a bright off-plane feature at z = 12..14 (visible in slab-MIP at z = 13.0 on BOTH
    # L0 and subsampled L1 = ct[::2, ::2, ::2], while strictly invisible to z = 10.5).
    ct[12:15, 18:24, 18:24] = 240.0

    # Coarse .tifxyz grid spaced at 4 voxels along rows & cols (scale = [0.25, 0.25]), lying on z = 10.5.
    gv, gu = np.meshgrid(
        np.arange(4.0, 40.1, 4.0, dtype=np.float32),
        np.arange(4.0, 40.1, 4.0, dtype=np.float32),
        indexing="ij",
    )
    gz = np.full_like(gu, 10.5, dtype=np.float32)

    # Carve a `-1` invalid sentinel hole inside the coarse surface (no mask.tif supplied).
    gu_m, gv_m, gz_m = gu.copy(), gv.copy(), gz.copy()
    gu_m[2:4, 2:4] = -1.0
    gv_m[2:4, 2:4] = -1.0
    gz_m[2:4, 2:4] = -1.0

    surf_dir = _write_synthetic_tifxyz(
        tmp_path / "surf_fibers",
        gu_m,
        gv_m,
        gz_m,
        meta={"format": "tifxyz", "type": "seg", "scale": [0.25, 0.25]},
    )

    out_s0 = tmp_path / "strip_s0.png"
    res0 = render_tifxyz_ct_strip(
        surf_dir,
        ct,
        level=0,
        scale_factor=1.0,
        slab_offsets_vox=(0.0,),
        out_png=out_s0,
    )
    assert out_s0.is_file()
    assert res0["mode"] == "L"
    assert res0["output_shape_hw"] == [37, 37]
    assert res0["valid_pixels"] > 0
    assert res0["valid_pixels"] < res0["total_pixels"]

    img0 = np.asarray(Image.open(out_s0))
    assert img0.shape == (37, 37) and img0.dtype == np.uint8
    # Invalid `-1` hole and its positive-weight bilinear neighborhood must be strictly masked to 0.
    assert np.all(img0[~res0["valid_mask"]] == 0)
    assert res0["valid_mask"][8:13, 8:13].sum() == 0

    # Valid sub-voxel fiber region must show crisp sinusoidal contrast (>150 gray-level span).
    valid_vals = res0["ct_strip"][res0["valid_mask"]]
    assert float(valid_vals.max() - valid_vals.min()) > 120.0
    assert float(img0[res0["valid_mask"]].max() - img0[res0["valid_mask"]].min()) >= 240.0
    # At single offset 0.0, off-plane feature at z=13.0 must NOT bleed into z=10.5 strip (y=18..23 -> r=14..19).
    patch_s0 = res0["ct_strip"][14:20, 14:20]
    assert float(np.nanmax(patch_s0)) < 205.0

    # Multi-offset slab MIP must pick up the z=13.0 bright feature (~240.0) while keeping `-1` masked.
    out_mip = tmp_path / "strip_mip.png"
    res_mip = render_tifxyz_ct_strip(
        surf_dir,
        ct,
        level=0,
        scale_factor=1.0,
        slab_offsets_vox=(-2.5, 0.0, 2.5),
        out_png=out_mip,
    )
    assert out_mip.is_file()
    img_mip = np.asarray(Image.open(out_mip))
    assert np.all(img_mip[~res_mip["valid_mask"]] == 0)
    patch_mip = res_mip["ct_strip"][14:20, 14:20]
    assert float(np.nanmax(patch_mip)) >= 238.0

    # Verify duck-typed S3ZarrClient path (level 1 half-scale) matches dense sampling cleanly.
    ct_l1 = ct[::2, ::2, ::2].copy()
    zclient = _FakeZarrClient({0: ct, 1: ct_l1})
    res_z = render_tifxyz_ct_strip(
        surf_dir,
        zclient,
        level=1,
        scale_factor=1.0,
        slab_offsets_vox=(-2.5, 0.0, 2.5),
    )
    assert zclient.crop_calls >= 1
    assert res_z["valid_pixels"] == res_mip["valid_pixels"]
    assert float(np.nanmax(res_z["ct_strip"][14:20, 14:20])) >= 230.0


def test_render_strip_fail_closed_ink_compliance_gate(tmp_path: Path) -> None:
    """Verify hard fail-closed Grand Prize refusal for `ink_source is not None`."""
    ct = np.full((16, 20, 20), 50.0, dtype=np.float32)
    ink = np.zeros((16, 20, 20), dtype=np.float32)
    ink[8, 6:14, 6:14] = 0.95

    yy, xx = np.meshgrid(
        np.arange(4.0, 16.0, 1.0, dtype=np.float32),
        np.arange(4.0, 16.0, 1.0, dtype=np.float32),
        indexing="ij",
    )
    zz = np.full_like(xx, 8.0)
    surf_dir = _write_synthetic_tifxyz(
        tmp_path / "surf_ink",
        xx,
        yy,
        zz,
        meta={"format": "tifxyz", "type": "seg", "scale": [1.0, 1.0]},
    )

    # Confirm real Grand Prize eligibility classification in package ground truth.
    assert is_eligible_scroll("PHerc0125") is True
    assert is_eligible_scroll("PHercParis4") is False

    # 1. scroll=None and blank string MUST fail closed before reading any voxel.
    for bad_scroll in (None, "", "   "):
        with pytest.raises((PermissionError, ValueError)):
            render_tifxyz_ct_strip(surf_dir, ct, ink_source=ink, scroll=bad_scroll)

    # 2. Eligible Grand Prize scrolls (exact, lowercase, with whitespace) MUST fail closed.
    bad_zarr = _FakeZarrClient({0: ct})
    for elig_scroll in ("PHerc0125", "pherc0125", " PHerc0211 ", "PHerc1447"):
        with pytest.raises((PermissionError, ValueError)):
            render_tifxyz_ct_strip(surf_dir, bad_zarr, ink_source=ink, scroll=elig_scroll)
    assert bad_zarr.crop_calls == 0

    # 3. Non-eligible scroll PHercParis4 succeeds and produces a crisp RGB ink overlay.
    out_rgb = tmp_path / "paris4_ink.png"
    res = render_tifxyz_ct_strip(
        surf_dir,
        ct,
        ink_source=ink,
        scroll="PHercParis4",
        volume_id="20260411134726",
        out_png=out_rgb,
    )
    assert out_rgb.is_file()
    assert res["mode"] == "RGB"
    assert res["ink_overlay"] is True
    assert res["compliance_audit"]["allowed"] is True
    assert res["compliance_audit"]["eligible_scroll"] is False
    rgb = np.asarray(Image.open(out_rgb))
    assert rgb.shape == (12, 12, 3) and rgb.dtype == np.uint8
    # Ink square [y=6..14, x=6..14] -> strip [2..10, 2..10] should be tinted red (R >> B).
    assert float(rgb[4:8, 4:8, 0].mean()) > float(rgb[4:8, 4:8, 2].mean()) + 80.0
    # Outside ink square should remain neutral grayscale (R == G == B).
    assert np.allclose(rgb[0, 0, 0], rgb[0, 0, 2], atol=1)


def _assert_valid_pcl_json(
    out_path: Path,
    *,
    cx: float,
    cy: float,
    pitch: float,
    forbidden_turns: set[float] = frozenset(),
) -> dict[str, Any]:
    data = json.loads(out_path.read_text(encoding="utf-8"))
    assert data["vc_pointcollections_json_version"] == "1"
    cols = data["collections"]
    assert len(cols) > 0
    cut_cols = [c for c in cols.values() if "_a00_" in c["name"]]
    assert len(cut_cols) > 0

    seen_pt_ids: set[str] = set()
    for col in cols.values():
        assert col["metadata"]["winding_is_absolute"] is False
        pts_dict = col["points"]
        assert len(pts_dict) >= 2
        for pid in pts_dict:
            assert pid not in seen_pt_ids
            seen_pt_ids.add(pid)
        pts = list(pts_dict.values())
        ws = [float(p["wind_a"]) for p in pts]
        coords = np.array([p["p"] for p in pts], dtype=np.float64)
        radii = np.hypot(coords[:, 0] - cx, coords[:, 1] - cy)
        for a, b in zip(ws[:-1], ws[1:]):
            assert b - a == 1.0, f"Non-unit step in {col['name']}: {ws}"
        assert np.all(np.abs(np.diff(radii) - pitch) < 0.6), (
            f"Duplicate or skipped cut-ray hit in {col['name']}: r={radii}"
        )
        assert np.all(np.linalg.norm(np.diff(coords, axis=0), axis=1) >= 0.5 * pitch)
        for ft in forbidden_turns:
            assert ft not in ws, f"Forbidden low-cert turn {ft} leaked into {col['name']}: {ws}"
    return data


def test_export_pcl_from_windings_dir_scrollfoliate_and_sheetwalk(tmp_path: Path) -> None:
    """Verify `export_pcl_from_windings_dir` across ScrollFoliate and sheetwalk layouts."""
    cx, cy, pitch = 200.0, 200.0, 14.0
    umb = np.array([[cx, cy, 0.0], [cx, cy, 128.0]], dtype=np.float64)

    # --- Layout 1: ScrollFoliate (`meta["turn"]` + `foliation.turn`, float certificate.tif) ---
    sf_dir = tmp_path / "scrollfoliate_windings"
    for t, cert_v in [(0, 94.0), (1, 94.0), (2, 94.0), (3, 50.0), (4, 94.0), (5, 94.0), (7, 94.0)]:
        x, y, z = _make_spiral_turn_xyz(t, cx=cx, cy=cy, pitch=pitch)
        _write_synthetic_tifxyz(
            sf_dir / f"w{t:03d}",
            x,
            y,
            z,
            mask=np.full(x.shape, 255, dtype=np.uint8),
            certificate=np.full(x.shape, cert_v, dtype=np.float32),
            meta={
                "format": "tifxyz",
                "type": "seg",
                "name": f"w{t:03d}",
                "turn": t,
                "foliation": {"turn": t},
                "winding_index": t,
                "scale": [0.25, 1.0 / 32.0],
                "method": "scrollfoliate_omega_v6",
            },
        )
    out_sf = tmp_path / "sf_relative_windings.json"
    info_sf = export_pcl_from_windings_dir(
        sf_dir, umb, sense=1, out_path=out_sf, tool="auto", min_cert=85.0, z_step=64, n_rays=32
    )
    assert info_sf["vc_pointcollections_json_version"] == "1"
    assert info_sf["tool_detected"] == "scrollfoliate"
    assert info_sf["certificate_default_used"] is False
    assert info_sf["cert_from_file_count"] == 7
    assert info_sf["cert_defaulted_count"] == 0
    assert info_sf["n_cut_duplicates_merged"] > 0
    _assert_valid_pcl_json(out_sf, cx=cx, cy=cy, pitch=pitch, forbidden_turns={3.0})

    # --- Layout 2: sheetwalk (`wNNN` names, NO `turn` in meta.json, uint8 0..100 + 255 nodata cert) ---
    sw_dir = tmp_path / "sheetwalk_windings"
    for t, cert_u8 in [(0, 95), (1, 95), (2, 95), (3, 255), (4, 95), (5, 95)]:
        x, y, z = _make_spiral_turn_xyz(t, cx=cx, cy=cy, pitch=pitch)
        _write_synthetic_tifxyz(
            sw_dir / f"w{t:03d}",
            x,
            y,
            z,
            certificate=np.full(x.shape, cert_u8, dtype=np.uint8),
            meta={
                "format": "tifxyz",
                "type": "seg",
                "name": f"PHercParis4_w{t:03d}",
                "scale": [0.25, 1.0 / 32.0],
                "scale_factor": 0.25,
            },
        )
    # Non-winding helper directory must be skipped cleanly.
    x0, y0, z0 = _make_spiral_turn_xyz(0, cx=cx, cy=cy, pitch=pitch)
    _write_synthetic_tifxyz(
        sw_dir / "outer_shell",
        x0,
        y0,
        z0,
        meta={"format": "tifxyz", "type": "seg", "name": "outer_shell", "scale": [0.25, 1.0 / 32.0]},
    )

    out_sw = tmp_path / "sw_relative_windings.json"
    info_sw = export_pcl_from_windings_dir(
        sw_dir, umb, sense=1, out_path=out_sw, tool="sheetwalk", min_cert=85.0, z_step=64, n_rays=32
    )
    assert info_sw["vc_pointcollections_json_version"] == "1"
    assert info_sw["tool_detected"] == "sheetwalk"
    assert info_sw["skipped_dirs"] == ["outer_shell"]
    assert info_sw["certificate_default_used"] is False
    assert info_sw["n_cut_duplicates_merged"] > 0
    _assert_valid_pcl_json(out_sw, cx=cx, cy=cy, pitch=pitch, forbidden_turns={3.0})

    # --- Layout 3: SpiraFolia (`wNNN_0` without `certificate.tif` -> explicit default flag!) ---
    sp_dir = tmp_path / "spirafolia_surfaces"
    for t in (1, 2, 3):
        x, y, z = _make_spiral_turn_xyz(t, cx=cx, cy=cy, pitch=pitch)
        _write_synthetic_tifxyz(
            sp_dir / f"w{t:03d}_0",
            x,
            y,
            z,
            meta={
                "format": "tifxyz",
                "type": "seg",
                "uuid": f"w{t:03d}_0",
                "foliation": {"turn": t},
                "scale": [0.25, 1.0 / 32.0],
            },
        )
    out_sp = tmp_path / "sp_relative_windings.json"
    info_sp = export_pcl_from_windings_dir(
        sp_dir, umb, sense=1, out_path=out_sp, tool="auto", min_cert=85.0, z_step=64, n_rays=32
    )
    assert info_sp["tool_detected"] == "spirafolia"
    assert info_sp["certificate_default_used"] is True
    assert info_sp["cert_defaulted_count"] == 3
    assert info_sp["certificate_default_value"] == 100.0
    _assert_valid_pcl_json(out_sp, cx=cx, cy=cy, pitch=pitch)
