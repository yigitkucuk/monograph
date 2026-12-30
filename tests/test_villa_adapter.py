"""Tests for villa-compatible offset adapter, safety gate, atomic staging, and Dec 23 transfer."""

from __future__ import annotations

import hashlib
import json
import re
import sys
from pathlib import Path

import numpy as np
import pytest
import tifffile

TRACK_ROOT = Path(__file__).resolve().parents[1]
VC_ROOT = TRACK_ROOT.parents[1]
VILLA_LASAGNA = VC_ROOT.parent / ".vesuvius-cache" / "villa" / "lasagna"

for p in (str(TRACK_ROOT),):
    if p not in sys.path:
        sys.path.insert(0, p)

from recto_snap._standalone_io import ELIGIBLE_SCROLLS, ReservedRegionError, TifxyzMesh, read_tifxyz  # noqa: E402

from recto_snap.config import SnapConfig  # noqa: E402
from recto_snap.dec23_transfer import (  # noqa: E402
    apply_affine_xyz,
    build_affine_new_to_orig,
    resolve_dec23_affine,
    transfer_tifxyz_to_dec23_vcd3d,
)
from recto_snap.villa_adapter import (  # noqa: E402
    EXIT_ACCEPTED,
    EXIT_INPUT_ERROR,
    EXIT_REFUSED,
    VillaCompatError,
    safe_ct_location,
    snap_offset_villa_compat,
)


def _make_multilayer_ct(
    sheet_zs: list[float],
    *,
    shape_zyx: tuple[int, int, int] = (180, 120, 120),
    sigma_vox: float = 2.5,
    paper_val: float = 195.0,
    air_val: float = 28.0,
) -> np.ndarray:
    """Create a synthetic uint8 ZYX CT volume with bright papyrus sheets separated by air gaps."""
    nz, ny, nx = shape_zyx
    z = np.arange(nz, dtype=np.float32)[:, None, None]
    profile = np.full((nz, 1, 1), air_val, dtype=np.float32)
    for zc in sheet_zs:
        profile = np.maximum(profile, air_val + (paper_val - air_val) * np.exp(-0.5 * ((z - zc) / sigma_vox) ** 2))
    vol = np.broadcast_to(profile, (nz, ny, nx)).copy()
    return np.clip(np.rint(vol), 1, 255).astype(np.uint8)


def _make_flat_grid(z_val: float, *, h: int = 6, w: int = 6, step: float = 8.0, x0: float = 40.0, y0: float = 40.0) -> np.ndarray:
    """Build an (H, W, 3) grid whose row x col normal points strictly along +Z.

    Note: d/drow = (0, +step, 0), d/dcol = (+step, 0, 0) -> cross = (0, 0, -step^2).
    So use row=+x, col=+y to make cross(d/drow, d/dcol) = (0, 0, +step^2) = +Z!
    """
    ii, jj = np.meshgrid(np.arange(h, dtype=np.float64), np.arange(w, dtype=np.float64), indexing="ij")
    xx = x0 + ii * step
    yy = y0 + jj * step
    zz = np.full_like(xx, z_val)
    return np.stack([xx, yy, zz], axis=-1)


def test_safe_ct_location_redacts_secrets() -> None:
    assert (
        safe_ct_location("https://user:secret@example.com/private/vol.zarr/0?X-Amz-Signature=deadbeef#frag")
        == "https://example.com/[private-locator]"
    )
    assert safe_ct_location("s3://vesuvius-private/secret/prefix/0?token=123") == "s3://vesuvius-private/[private-locator]"
    assert safe_ct_location("http://127.0.0.1:8080/a/b/c?x=1") == "http://127.0.0.1/[private-locator]"
    assert safe_ct_location("/local/path/vol.zarr/0") == "/local/path/vol.zarr/0"


def test_villa_compat_accept_schema_atomic_and_no_overwrite(tmp_path: Path) -> None:
    vol = _make_multilayer_ct([36.0, 74.0], shape_zyx=(140, 128, 128))
    start = _make_flat_grid(36.0, h=6, w=6, step=8.0, x0=40.0, y0=40.0)
    fit = _make_flat_grid(72.5, h=6, w=6, step=8.0, x0=40.0, y0=40.0)
    out_dir = tmp_path / "accepted.tifxyz"
    secret_url = "https://alice:hunter2@private.example.org/scrolls/PHerc0139/vol.zarr/0?sig=TOPSECRET"
    cfg = SnapConfig(voxel_um=2.4, reach_um=96.0)

    res = snap_offset_villa_compat(
        start,
        fit,
        vol,
        np.zeros(3),
        offset_sign=+1.0,
        cfg=cfg,
        ct_location=secret_url,
        full_ct_shape_zyx=vol.shape,
        chunks_zyx=(64, 64, 64),
        start_meta={"base_shape_zyx": list(vol.shape), "uuid": "start-uuid"},
        fit_meta={"base_shape_zyx": list(vol.shape), "uuid": "fit-uuid", "scale": [0.125, 0.125]},
        out_dir=out_dir,
        strict_gate=True,
        run_villa_guards=True,
    )

    assert res["exit_code"] == EXIT_ACCEPTED
    assert res["accepted"] is True
    assert res["verdict"] == 1
    assert out_dir.is_dir()

    # Verify no leftover staging dirs in parent
    staging = [p.name for p in tmp_path.iterdir() if ".staging-" in p.name]
    assert staging == []

    # Verify all required files exist
    for fname in ("x.tif", "y.tif", "z.tif", "snap_state.tif", "snap_report.json", "meta.json"):
        assert (out_dir / fname).is_file(), f"Missing {fname}"

    report_text = (out_dir / "snap_report.json").read_text(encoding="utf-8")
    meta_text = (out_dir / "meta.json").read_text(encoding="utf-8")
    assert "hunter2" not in report_text and "TOPSECRET" not in report_text
    assert "hunter2" not in meta_text and "TOPSECRET" not in meta_text
    assert "https://private.example.org/[private-locator]" in report_text

    report = json.loads(report_text)
    meta = json.loads(meta_text)

    # Required report schema fields
    assert report["winding_verified"] is False
    assert report["registration_verified"] is False
    assert report["delivery_basis"] == "air_gap"
    assert report["refusal_reason"] is None
    assert report["ct_identity"]["crop_sha256"] == hashlib.sha256(vol.tobytes()).hexdigest()
    assert report["ct_identity"]["shape_zyx"] == list(vol.shape)
    assert report["ct_identity"]["checked_against"] == ["--start", "--fit"]
    assert "evidence" in report
    assert "mesh_integrity" in report
    assert report["sde_p95"] is not None and np.isfinite(report["sde_p95"])
    assert report["long_edges"] == 0
    assert report["min_separation_um"] is not None and report["min_separation_um"] >= 70.0

    # Extra channel contract
    assert meta["extra_channels"][0]["name"] == "snap_state"
    assert meta["extra_channels"][0]["file"] == "snap_state.tif"
    assert meta["extra_channels"][0]["dtype"] == "uint8"
    snap_state = tifffile.imread(out_dir / "snap_state.tif")
    assert snap_state.dtype == np.uint8
    assert (snap_state > 0).mean() >= 0.95

    # SHA-256 of written artifact arrays matches report
    for fname in ("x.tif", "y.tif", "z.tif", "snap_state.tif"):
        arr = np.ascontiguousarray(tifffile.imread(out_dir / fname))
        assert report["artifact_array_sha256"][fname] == hashlib.sha256(arr.tobytes()).hexdigest()

    # Villa mesh_integrity guard ran and certified 0 violations
    mi = report["mesh_integrity"]
    assert mi["available"] is True
    assert mi["edge_violations_after"] == 0
    assert mi["face_violations_after"] == 0
    assert mi["dark_after"] == 0

    # Shared tifxyz reader round-trips cleanly
    loaded = read_tifxyz(out_dir)
    assert loaded.valid_mask().sum() == int((snap_state > 0).sum())
    assert np.median(loaded.coords_xyz()[loaded.valid_mask()][:, 2]) == pytest.approx(74.0, abs=1.5)

    # Atomic non-overwrite guarantee: existing destination is preserved with exit code 3
    orig_report = (out_dir / "snap_report.json").read_bytes()
    orig_meta = (out_dir / "meta.json").read_bytes()
    with pytest.raises(VillaCompatError) as exc_info:
        snap_offset_villa_compat(start, fit, vol, np.zeros(3), +1.0, cfg=cfg, out_dir=out_dir)
    assert exc_info.value.exit_code == EXIT_INPUT_ERROR
    assert (out_dir / "snap_report.json").read_bytes() == orig_report
    assert (out_dir / "meta.json").read_bytes() == orig_meta


def test_villa_compat_inverted_sign_zero_gap_and_double_step_refused(tmp_path: Path) -> None:
    vol = _make_multilayer_ct([36.0, 74.0, 112.0], shape_zyx=(160, 128, 128))
    start = _make_flat_grid(36.0, h=6, w=6, step=8.0, x0=40.0, y0=40.0)
    fit_next = _make_flat_grid(73.0, h=6, w=6, step=8.0, x0=40.0, y0=40.0)
    fit_stay = _make_flat_grid(37.5, h=6, w=6, step=8.0, x0=40.0, y0=40.0)
    fit_double = _make_flat_grid(111.5, h=6, w=6, step=8.0, x0=40.0, y0=40.0)
    cfg = SnapConfig(voxel_um=2.4, reach_um=96.0)

    # 1. Inverted sign (-1 when fit moved +37 along +Z)
    r_inv = snap_offset_villa_compat(
        start, fit_next, vol, np.zeros(3), -1.0, cfg=cfg, out_dir=tmp_path / "inv.tifxyz", strict_gate=True
    )
    assert r_inv["exit_code"] == EXIT_REFUSED
    assert r_inv["accepted"] is False
    assert r_inv["report"]["delivery_basis"] is None
    assert r_inv["report"]["winding_verified"] is False
    assert int((r_inv["state"] > 0).sum()) == 0
    assert "opposite" in r_inv["report"]["refusal_reason"] or "inverted" in r_inv["report"]["refusal_reason"]
    assert r_inv["meta"]["bbox"] == [[-1.0, -1.0, -1.0], [-1.0, -1.0, -1.0]]

    # 2. 0-gap stays-on-start fit
    r_stay = snap_offset_villa_compat(
        start, fit_stay, vol, np.zeros(3), +1.0, cfg=cfg, out_dir=tmp_path / "stay.tifxyz", strict_gate=True
    )
    assert r_stay["exit_code"] == EXIT_REFUSED
    assert r_stay["accepted"] is False
    assert r_stay["report"]["delivery_basis"] is None
    assert int((r_stay["state"] > 0).sum()) == 0
    assert r_stay["report"]["refusal_reason"] is not None

    # 3. 2-air-gap double-step fit
    r_dbl = snap_offset_villa_compat(
        start, fit_double, vol, np.zeros(3), +1.0, cfg=cfg, out_dir=tmp_path / "double.tifxyz", strict_gate=True
    )
    assert r_dbl["exit_code"] == EXIT_REFUSED
    assert r_dbl["accepted"] is False
    assert r_dbl["verdict"] == 2
    assert r_dbl["report"]["delivery_basis"] is None
    assert int((r_dbl["state"] > 0).sum()) == 0


def test_villa_compat_input_and_base_shape_errors_exit_3(tmp_path: Path) -> None:
    vol = _make_multilayer_ct([36.0, 74.0], shape_zyx=(140, 128, 128))
    start = _make_flat_grid(36.0, h=6, w=6, step=8.0, x0=40.0, y0=40.0)
    fit = _make_flat_grid(73.0, h=6, w=6, step=8.0, x0=40.0, y0=40.0)
    cfg = SnapConfig(voxel_um=2.4)

    bad_out = tmp_path / "should_not_exist.tifxyz"
    with pytest.raises(VillaCompatError) as exc_info:
        snap_offset_villa_compat(
            start,
            fit,
            vol,
            np.zeros(3),
            +1.0,
            cfg=cfg,
            fit_meta={"base_shape_zyx": [999, 128, 128]},
            out_dir=bad_out,
        )
    assert exc_info.value.exit_code == EXIT_INPUT_ERROR
    assert not bad_out.exists()

    # Absent (-1, -1, -1) sentinel rejected
    start_hole = start.copy()
    start_hole[2, 2] = -1.0
    with pytest.raises(VillaCompatError) as exc_hole:
        snap_offset_villa_compat(start_hole, fit, vol, np.zeros(3), +1.0, cfg=cfg)
    assert exc_hole.value.exit_code == EXIT_INPUT_ERROR

    # Non-uint8 CT rejected
    with pytest.raises(VillaCompatError) as exc_dt:
        snap_offset_villa_compat(start, fit, vol.astype(np.float32), np.zeros(3), +1.0, cfg=cfg)
    assert exc_dt.value.exit_code == EXIT_INPUT_ERROR


def test_dec23_issue_3139_affine_direction_and_all_10_scrolls() -> None:
    issue = json.loads((VC_ROOT / "shared" / "villa_issue_3139.json").read_text(encoding="utf-8"))
    rows = re.findall(
        r"\|\s*(PHerc\d+)\s*\|\s*`(\d+)`\s*\|\s*`(\d+)`\s*\|\s*([0-9.]+)\s*\|\s*([+-]?[0-9.]+)\s*\|",
        issue["body"],
    )
    assert len(rows) == 10

    for scroll, dec23_id, orig_id, zsc_s, zoff_s in rows:
        m_new_to_orig, sc_z, off_z, _zs, src = resolve_dec23_affine(scroll, orig_id, dec23_id)
        assert src == "villa_issue_3139_dec23_affine"
        assert sc_z == pytest.approx(float(zsc_s), abs=1e-9)
        assert off_z == pytest.approx(float(zoff_s), abs=1e-9)
        m_orig_to_new = np.linalg.inv(m_new_to_orig)

        p_new = np.array([[[123.4, 567.8, 10000.0]]], dtype=np.float64)
        valid = np.ones((1, 1), dtype=bool)
        p_orig = apply_affine_xyz(p_new, valid, m_new_to_orig)
        expected_z_orig = float(zsc_s) * 10000.0 + float(zoff_s)
        assert p_orig[0, 0, 2] == pytest.approx(expected_z_orig, abs=1e-9)

        p_back = apply_affine_xyz(p_orig, valid, m_orig_to_new)
        assert np.allclose(p_back, p_new, atol=1e-9)

    # Direction sanity on PHerc0211: Dec 23 volume is longer in z, so z_new > z_orig at z=10000!
    m_p211 = build_affine_new_to_orig("0.99716", "2.0")
    z_orig = np.array([[[50.0, 60.0, 10000.0]]], dtype=np.float64)
    z_new = apply_affine_xyz(z_orig, np.ones((1, 1), dtype=bool), np.linalg.inv(m_p211))[0, 0, 2]
    assert z_new == pytest.approx((10000.0 - 2.0) / 0.99716, abs=1e-9)
    assert z_new > 10026.0


def test_dec23_transfer_reserved_region_and_unregistered_fail_closed(tmp_path: Path) -> None:
    class _ForbiddenClient:
        def level_info(self, _level=0):
            return type("Info", (), {"shape": (19982, 7949, 7949)})()

        def read_3d_box(self, *args, **kwargs):
            raise AssertionError("S3ZarrClient.read_3d_box must NEVER be called for reserved/unregistered crops!")

    # 1. Reserved top-third z-range on PHerc0211 (orig_z_shape=19416 -> orig_reserved_start=12944)
    pts_res = _make_flat_grid(13500.0, h=4, w=4, step=8.0, x0=100.0, y0=100.0)
    mesh_res = TifxyzMesh(
        x=pts_res[..., 0].astype(np.float32),
        y=pts_res[..., 1].astype(np.float32),
        z=pts_res[..., 2].astype(np.float32),
        mask=np.full((4, 4), 255, dtype=np.uint8),
        meta={"scale": [0.125, 0.125]},
    )
    with pytest.raises(ReservedRegionError):
        transfer_tifxyz_to_dec23_vcd3d(
            mesh_res,
            "PHerc0211",
            "20250821151803",
            "20261223201402",
            None,
            tmp_path / "forbidden.tifxyz",
            SnapConfig(voxel_um=9.362),
            zarr_client=_ForbiddenClient(),
        )

    # 2. Unregistered alternate volume on PHerc1447 (issue #3139 explicitly flags 20261223111419)
    with pytest.raises(ReservedRegionError):
        transfer_tifxyz_to_dec23_vcd3d(
            mesh_res,
            "PHerc1447",
            "20250521151220",
            "20261223111419",
            None,
            tmp_path / "unreg.tifxyz",
            SnapConfig(voxel_um=8.139),
            zarr_client=_ForbiddenClient(),
        )

    # 3. Unknown alternate volume ID on eligible scroll PHerc0211
    with pytest.raises(ReservedRegionError):
        transfer_tifxyz_to_dec23_vcd3d(
            mesh_res,
            "PHerc0211",
            "20250821151803",
            "20999999999999",
            None,
            tmp_path / "unknown.tifxyz",
            SnapConfig(voxel_um=9.362),
            zarr_client=_ForbiddenClient(),
        )


def test_dec23_transfer_resnap_non_reserved_and_local_zarr_v3(tmp_path: Path) -> None:
    import zarr

    # PHerc0211 non-reserved slice z_orig = 8000 -> z_new = (8000 - 2.0) / 0.99716 = 8020.779
    z_orig = 8000.0
    z_new_true = (z_orig - 2.0) / 0.99716
    origin_xyz = np.array([100.0, 100.0, 7960.0], dtype=np.float64)
    # Place sharper Dec 23 sheet 2.0 vox above M^{-1} prediction to verify re-snapping locks onto it.
    sheet_local = (z_new_true + 2.0) - origin_xyz[2]
    vol = _make_multilayer_ct([sheet_local], shape_zyx=(128, 128, 128), sigma_vox=1.8)

    pts_orig = _make_flat_grid(z_orig, h=6, w=6, step=6.0, x0=140.0, y0=140.0)
    mesh_orig = TifxyzMesh(
        x=pts_orig[..., 0].astype(np.float32),
        y=pts_orig[..., 1].astype(np.float32),
        z=pts_orig[..., 2].astype(np.float32),
        mask=np.full((6, 6), 255, dtype=np.uint8),
        meta={"scale": [1.0 / 6.0, 1.0 / 6.0], "base_shape_zyx": [ELIGIBLE_SCROLLS["PHerc0211"].orig_z_shape, 7948, 7948]},
    )

    out_dir = tmp_path / "p211_dec23.tifxyz"
    cfg = SnapConfig(voxel_um=9.362, reach_um=180.0)
    res = transfer_tifxyz_to_dec23_vcd3d(
        mesh_orig,
        "PHerc0211",
        "20250821151803",
        "20261223201402",
        None,
        out_dir,
        cfg,
        vol_zyx=vol,
        origin_xyz=origin_xyz,
        full_shape_zyx=(ELIGIBLE_SCROLLS["PHerc0211"].dec23_z_shape, 7949, 7949),
    )

    assert res["transform_source"] == "villa_issue_3139_dec23_affine"
    assert res["reserved_region_audit"]["allowed"] is True
    assert res["z_shift_vox_stats"]["median_vox"] == pytest.approx(z_new_true - z_orig, abs=1e-4)
    assert res["snap_result"] is not None
    snapped_z = res["snap_result"].points_snapped[res["snap_result"].valid, 2]
    assert np.median(snapped_z) == pytest.approx(z_new_true + 2.0, abs=0.75)
    assert (out_dir / "transfer_report.json").is_file()
    saved = read_tifxyz(out_dir)
    assert saved.meta["base_shape_zyx"][0] == ELIGIBLE_SCROLLS["PHerc0211"].dec23_z_shape

    # Non-overwrite guard (overwrite=False default)
    with pytest.raises(FileExistsError):
        transfer_tifxyz_to_dec23_vcd3d(
            mesh_orig,
            "PHerc0211",
            "20250821151803",
            "20261223201402",
            None,
            out_dir,
            cfg,
            vol_zyx=vol,
            origin_xyz=origin_xyz,
            full_shape_zyx=(ELIGIBLE_SCROLLS["PHerc0211"].dec23_z_shape, 7949, 7949),
        )

    # Also verify non-eligible scroll local Zarr v3 path read works cleanly
    zarr_dir = tmp_path / "local_v3.zarr"
    z_arr = zarr.open_array(str(zarr_dir), mode="w", shape=(96, 96, 96), chunks=(48, 48, 48), dtype="uint8", zarr_format=3)
    z_vol = _make_multilayer_ct([48.0], shape_zyx=(96, 96, 96), sigma_vox=1.8)
    z_arr[:] = z_vol
    pts_ne = _make_flat_grid(46.0, h=5, w=5, step=6.0, x0=30.0, y0=30.0)
    mesh_ne = TifxyzMesh(
        x=pts_ne[..., 0].astype(np.float32),
        y=pts_ne[..., 1].astype(np.float32),
        z=pts_ne[..., 2].astype(np.float32),
        mask=np.full((5, 5), 255, dtype=np.uint8),
        meta={"scale": [1.0 / 6.0, 1.0 / 6.0]},
    )
    res_ne = transfer_tifxyz_to_dec23_vcd3d(
        mesh_ne,
        "PHerc0139",
        "20250728140407",
        "20261223220525",
        zarr_dir,
        tmp_path / "ne_out.tifxyz",
        SnapConfig(voxel_um=9.362, reach_um=140.0),
        allow_identity=True,
    )
    assert res_ne["reserved_region_audit"]["eligible_scroll"] is False
    assert np.median(res_ne["snap_result"].points_snapped[:, :, 2]) == pytest.approx(48.0, abs=0.75)


def test_read_ct_crop_concurrent_uses_sharded_inner_chunks_and_clamps_bounds() -> None:
    from recto_snap.io_integration import read_ct_crop_concurrent

    calls: list[tuple[int, int, int, int, int, int]] = []

    class _ShardedMockClient:
        def level_info(self, _level: int = 0):
            return type(
                "Info",
                (),
                {"shape": (2048, 2048, 2048), "chunks": (1024, 1024, 1024), "sharded": True, "inner_chunks": (64, 64, 64)},
            )()

        def read_3d_box(self, z0: int, z1: int, y0: int, y1: int, x0: int, x1: int, *, level: int = 0):
            assert (z1 - z0) <= 100 and (y1 - y0) <= 100 and (x1 - x0) <= 100
            calls.append((z0, z1, y0, y1, x0, x1))
            return np.full((z1 - z0, y1 - y0, x1 - x0), 42, dtype=np.uint8)

    out = read_ct_crop_concurrent(_ShardedMockClient(), 100, 180, 200, 260, 300, 360, max_workers=4)
    assert out.shape == (80, 60, 60)
    # Every warm-up read stays strictly within [z0:z1, y0:y1, x0:x1] and uses 64^3 inner chunks (never 1024^3!).
    for z0, z1, y0, y1, x0, x1 in calls:
        assert 100 <= z0 < z1 <= 180
        assert 200 <= y0 < y1 <= 260
        assert 300 <= x0 < x1 <= 360
    assert len(calls) > 1


def test_cli_flags_and_transfer_dry_run(tmp_path: Path) -> None:
    from recto_snap.cli import build_parser, main as cli_main
    from recto_snap._standalone_io import write_tifxyz

    parser = build_parser()
    a_snap = parser.parse_args(
        [
            "snap", "--mesh", "m", "--ct", "c", "--out", "o",
            "--tiled", "--tile-size", "64", "--halo", "16",
            "--surface-pred", "sp.zarr", "--w-surf-pred", "0.5", "--repair-sheet-switches",
        ]
    )
    assert a_snap.tiled is True and a_snap.tile_size == 64 and a_snap.halo == 16
    assert a_snap.surface_pred == "sp.zarr" and a_snap.w_surf_pred == 0.5 and a_snap.repair_sheet_switches is True

    a_off = parser.parse_args(
        ["offset", "--start", "s", "--fit", "f", "--ct", "c", "--out", "o", "--villa-compat", "--strict-gate", "--roi", "0", "0", "0", "10", "10", "10"]
    )
    assert a_off.villa_compat is True and a_off.strict_gate is True and a_off.roi == [0.0, 0.0, 0.0, 10.0, 10.0, 10.0]

    # End-to-end CLI transfer --dry-run on non-reserved PHerc0211 mesh + fail-closed reserved exit code 3
    pts_ok = _make_flat_grid(8000.0, h=4, w=4, step=6.0, x0=100.0, y0=100.0)
    mesh_ok = tmp_path / "src_ok.tifxyz"
    write_tifxyz(
        TifxyzMesh(
            x=pts_ok[..., 0].astype(np.float32),
            y=pts_ok[..., 1].astype(np.float32),
            z=pts_ok[..., 2].astype(np.float32),
            mask=np.full((4, 4), 255, dtype=np.uint8),
            meta={"scale": [1.0 / 6.0, 1.0 / 6.0]},
        ),
        mesh_ok,
    )
    rc_ok = cli_main(
        [
            "transfer", "--mesh", str(mesh_ok), "--scroll", "PHerc0211",
            "--orig-vol", "20250821151803", "--dec23-vol", "20261223201402",
            "--dec23-zarr", "unused", "--out", str(tmp_path / "tr_ok.tifxyz"), "--dry-run",
        ]
    )
    assert rc_ok == 0
    assert (tmp_path / "tr_ok.tifxyz" / "transfer_report.json").is_file()

    # Unregistered alternate volume -> fail closed with exit code 3
    rc_bad = cli_main(
        [
            "transfer", "--mesh", str(mesh_ok), "--scroll", "PHerc1447",
            "--orig-vol", "20250521151220", "--dec23-vol", "20261223111419",
            "--dec23-zarr", "unused", "--out", str(tmp_path / "tr_bad.tifxyz"), "--dry-run",
        ]
    )
    assert rc_bad == EXIT_INPUT_ERROR
    assert not (tmp_path / "tr_bad.tifxyz").exists()


def test_io_integration_level1_reserved_region_enforced_at_level0(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Level-1 z=7000 on PHerc0211 corresponds to level-0 z=14000 (reserved >= 12944) and must fail closed."""
    from recto_snap import io_integration as ioi
    from recto_snap._standalone_io import write_tifxyz

    pts = _make_flat_grid(7000.0, h=4, w=4, step=6.0, x0=100.0, y0=100.0)
    mesh_dir = tmp_path / "p211_l1.tifxyz"
    write_tifxyz(
        TifxyzMesh(
            x=pts[..., 0].astype(np.float32),
            y=pts[..., 1].astype(np.float32),
            z=pts[..., 2].astype(np.float32),
            mask=np.full((4, 4), 255, dtype=np.uint8),
            meta={"scale": [1.0 / 6.0, 1.0 / 6.0]},
        ),
        mesh_dir,
    )

    class _MockL1Client:
        def __init__(self, _url: str) -> None:
            pass

        def level_info(self, level: int = 0):
            if int(level) == 0:
                return type("Info", (), {"shape": (19416, 7948, 7948), "chunks": (64, 64, 64), "sharded": False, "inner_chunks": None})()
            return type("Info", (), {"shape": (9708, 3974, 3974), "chunks": (64, 64, 64), "sharded": False, "inner_chunks": None})()

        def read_3d_box(self, *args, **kwargs):
            raise AssertionError("read_3d_box must NEVER be called for reserved level-1 crop!")

    monkeypatch.setattr(ioi, "S3ZarrClient", _MockL1Client)
    with pytest.raises(ReservedRegionError):
        ioi.snap_tifxyz_on_omezarr(
            mesh_dir,
            "mock://unused",
            tmp_path / "out_l1.tifxyz",
            SnapConfig(voxel_um=18.724, reach_um=144.0),
            tiled=False,
            level=1,
            scroll="PHerc0211",
            volume_id="20250821151803",
        )
    assert not (tmp_path / "out_l1.tifxyz").exists()

    with pytest.raises(ValueError):
        ioi.snap_tifxyz_on_omezarr(
            mesh_dir,
            "mock://unused",
            tmp_path / "out_neg.tifxyz",
            SnapConfig(voxel_um=9.362),
            tiled=False,
            level=-1,
        )


def test_dec23_transfer_tilted_4x4_reserved_region_fail_closed(tmp_path: Path) -> None:
    """A tilted 4x4 affine with M[2, 0] != 0 mapping z_orig=13500 -> z_new=3450 must be refused."""
    class _ForbiddenClient:
        def level_info(self, _level: int = 0):
            return type("Info", (), {"shape": (19982, 7949, 7949)})()

        def read_3d_box(self, *args, **kwargs):
            raise AssertionError("read_3d_box must NEVER be called for a tilted reserved-region crop!")

    # At x=20000, z_orig=13500 (reserved >= 12944!), z_new ~ (13500 - 0.5*20000 - 2.0) / 0.99716 ~ 3508.
    m_tilted = np.array(
        [
            [1.0, 0.0, 0.0, 0.0],
            [0.0, 1.0, 0.0, 0.0],
            [0.5, 0.0, 0.99716, 2.0],
            [0.0, 0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )
    pts_res = _make_flat_grid(13500.0, h=4, w=4, step=8.0, x0=20000.0, y0=100.0)
    mesh_res = TifxyzMesh(
        x=pts_res[..., 0].astype(np.float32),
        y=pts_res[..., 1].astype(np.float32),
        z=pts_res[..., 2].astype(np.float32),
        mask=np.full((4, 4), 255, dtype=np.uint8),
        meta={"scale": [0.125, 0.125]},
    )
    with pytest.raises(ReservedRegionError):
        transfer_tifxyz_to_dec23_vcd3d(
            mesh_res,
            "PHerc0211",
            "20250821151803",
            "20261223201402",
            None,
            tmp_path / "tilted_forbidden.tifxyz",
            SnapConfig(voxel_um=9.362),
            affine_new_to_orig=m_tilted,
            zarr_client=_ForbiddenClient(),
        )

    # Non-affine (projective) bottom row rejected cleanly.
    m_proj = m_tilted.copy()
    m_proj[3, 0] = 1e-4
    with pytest.raises(ValueError):
        resolve_dec23_affine("PHerc0211", "20250821151803", "20261223201402", affine_new_to_orig=m_proj)



