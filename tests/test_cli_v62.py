"""CLI & judge-reproducibility tests for ScrollFoliate v6.2 (18 subcommands, render-strip, export-pcl, global-k12 wiring)."""

from __future__ import annotations

import argparse
import ast
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import tifffile
import zarr
from PIL import Image

TRACK_ROOT = Path(__file__).resolve().parents[1]
if str(TRACK_ROOT) not in sys.path:
    sys.path.insert(0, str(TRACK_ROOT))

import recto_snap  # noqa: E402
from recto_snap import cli as cli_mod  # noqa: E402
from recto_snap import global_k12, render_strip  # noqa: E402
from recto_snap._standalone_io import ELIGIBLE_SCROLLS, TifxyzMesh, write_tifxyz  # noqa: E402
from recto_snap.villa_adapter import EXIT_INPUT_ERROR  # noqa: E402
from recto_snap.whole_scroll import (  # noqa: E402
    WholeScrollConfig,
    WholeScrollResult,
    WindingSurface,
    export_whole_scroll_bundle,
)

EXPECTED_SUBCOMMANDS_V62 = (
    "snap",
    "offset",
    "transfer",
    "grow",
    "foliate",
    "autofocus",
    "phase3d",
    "refine",
    "atlas",
    "slab-phase",
    "book-peel",
    "isosurface",
    "multiscroll-iso",
    "whole-scroll",
    "refine-external",
    "list-scrolls",
    "render-strip",
    "export-pcl",
)


def _make_spiral_volume(nz: int = 24, ny: int = 72, nx: int = 72) -> np.ndarray:
    """Create a synthetic concentric-sheet uint8 CT volume (Z, Y, X)."""
    zz, yy, xx = np.mgrid[0:nz, 0:ny, 0:nx].astype(np.float32)
    cy = 0.5 * (ny - 1)
    cx = 0.5 * (nx - 1)
    r = np.hypot(xx - cx, yy - cy)
    theta = np.arctan2(yy - cy, xx - cx)
    phase = (r - 12.0 - 1.5 * (theta / (2.0 * np.pi))) / 10.0
    dist = np.abs(phase - np.round(phase)) * 10.0
    in_band = (r >= 9.0) & (r <= 32.0)
    intensity = np.where(in_band, 210.0 * np.exp(-0.5 * (dist / 1.4) ** 2), 18.0)
    return np.clip(intensity, 0.0, 255.0).astype(np.uint8)


def _write_spiral_turn(
    out_dir: Path,
    turn_idx: int,
    *,
    r0: float,
    cx: float = 35.5,
    cy: float = 35.5,
    z0: float = 2.0,
    z1: float = 21.0,
    n_u: int = 72,
    n_v: int = 12,
    pitch: float = 10.0,
    cert_value: float | None = 96.0,
    meta_extra: dict[str, Any] | None = None,
) -> Path:
    """Write a synthetic full-360 spiral turn `.tifxyz` surface with optional `certificate.tif`."""
    theta = np.linspace(-np.pi, np.pi, n_u, endpoint=False, dtype=np.float32)
    zv = np.linspace(z0, z1, n_v, dtype=np.float32)
    th, zz = np.meshgrid(theta, zv)
    rr = r0 + pitch * (th / (2.0 * np.pi))
    xx = cx + rr * np.cos(th)
    yy = cy + rr * np.sin(th)
    mask = np.full((n_v, n_u), 255, dtype=np.uint8)
    step = max(float(r0 * (2.0 * np.pi / n_u)), 0.5)
    meta: dict[str, Any] = {
        "format": "tifxyz",
        "type": "seg",
        "name": out_dir.name,
        "turn": int(turn_idx),
        "foliation": {"turn": int(turn_idx)},
        "scale": [1.0 / step, 1.0 / step],
        "voxel_um": 9.362,
    }
    if meta_extra:
        meta.update(meta_extra)
    saved = write_tifxyz(
        TifxyzMesh(
            x=xx.astype(np.float32),
            y=yy.astype(np.float32),
            z=zz.astype(np.float32),
            mask=mask,
            meta=meta,
        ),
        out_dir,
        overwrite=True,
    )
    if cert_value is not None:
        cert = np.full((n_v, n_u), float(cert_value), dtype=np.float32)
        tifffile.imwrite(saved / "certificate.tif", cert, compression="zlib")
    return saved


def test_v62_public_exports() -> None:
    expected = set(render_strip.__all__) | set(global_k12.__all__)
    missing = sorted(name for name in expected if not hasattr(recto_snap, name))
    assert not missing, f"Missing top-level v6.2 exports: {missing}"
    not_in_all = sorted(name for name in expected if name not in recto_snap.__all__)
    assert not not_in_all, f"Missing v6.2 names in recto_snap.__all__: {not_in_all}"


def test_all_18_cli_subcommands_help_and_parse(capsys: pytest.CaptureFixture[str]) -> None:
    parser = cli_mod.build_parser()
    sub_actions = [a for a in parser._actions if isinstance(a, argparse._SubParsersAction)]
    assert len(sub_actions) == 1
    cmds = set(sub_actions[0].choices.keys())
    assert cmds == set(EXPECTED_SUBCOMMANDS_V62)
    assert len(cmds) == 18

    for subcmd in EXPECTED_SUBCOMMANDS_V62:
        with pytest.raises(SystemExit) as exc:
            parser.parse_args([subcmd, "--help"])
        assert exc.value.code == 0
        out = capsys.readouterr().out
        assert subcmd in out

    sample_invocations = {
        "snap": ["snap", "--mesh", "m", "--ct", "c", "--out", "o"],
        "offset": ["offset", "--start", "s", "--fit", "f", "--ct", "c", "--out", "o"],
        "transfer": [
            "transfer", "--mesh", "m", "--scroll", "PHerc0211",
            "--orig-vol", "20250821151803", "--dec23-vol", "20261223201402",
            "--dec23-zarr", "d", "--out", "o",
        ],
        "grow": ["grow", "--ct", "c", "--seed", "1", "2", "3", "--out", "o"],
        "foliate": ["foliate", "--ct", "c", "--seed", "1", "2", "3", "--out", "o"],
        "autofocus": ["autofocus", "--mesh", "m", "--ct", "c", "--out", "o"],
        "phase3d": ["phase3d", "--ct", "c", "--crop-lo", "0", "0", "0", "--crop-hi", "32", "32", "32", "--out", "o"],
        "refine": ["refine", "--mesh", "m", "--ct", "c", "--out", "o"],
        "atlas": ["atlas", "--ct", "c", "--seed", "1", "2", "3", "--out", "o"],
        "slab-phase": ["slab-phase", "--ct", "c", "--crop-lo", "0", "0", "0", "--crop-hi", "32", "32", "32", "--out", "o"],
        "book-peel": ["book-peel", "--ct", "c", "--seed", "1", "2", "3", "--out", "o"],
        "isosurface": ["isosurface", "--ct", "c", "--crop-lo", "0", "0", "0", "--crop-hi", "32", "32", "32", "--out", "o"],
        "multiscroll-iso": [
            "multiscroll-iso", "--ct", "c", "--crop-lo", "0", "0", "0",
            "--crop-hi", "32", "32", "32", "--out", "o",
        ],
        "whole-scroll": ["whole-scroll", "--ct", "c", "--scroll", "PHerc0139", "--global-k12", "--out", "o"],
        "refine-external": ["refine-external", "--mesh", "m1", "m2", "--ct", "c", "--out", "o"],
        "list-scrolls": ["list-scrolls"],
        "render-strip": ["render-strip", "--mesh", "m", "--ct", "c", "--out", "o.png"],
        "export-pcl": ["export-pcl", "--windings", "w", "--umbilicus", "u.json", "--out", "rel.json"],
    }
    for subcmd, argv in sample_invocations.items():
        parsed = parser.parse_args(argv)
        assert parsed.cmd == subcmd


def test_render_strip_cli_npy_and_zarr(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    vol = _make_spiral_volume()
    npy_path = tmp_path / "ct.npy"
    np.save(npy_path, vol)

    zarr_path = tmp_path / "ct.zarr"
    root = zarr.open_group(str(zarr_path), mode="w", zarr_format=3)
    arr = root.create_array("0", shape=vol.shape, chunks=(16, 32, 32), dtype="uint8")
    arr[:] = vol

    mesh_dir = _write_spiral_turn(tmp_path / "w001", 1, r0=15.0)
    out_npy = tmp_path / "strip_npy.png"
    rc1 = cli_mod.main([
        "render-strip",
        "--mesh", str(mesh_dir),
        "--ct", str(npy_path),
        "--out", str(out_npy),
        "--slab-offsets", "-1", "0", "1",
        "--scroll", "PHerc0211",
    ])
    assert rc1 == 0
    rep1 = json.loads(capsys.readouterr().out)
    assert rep1["mode"] == "L"
    assert rep1["ink_overlay"] is False
    assert rep1["valid_pixels"] > 0
    assert out_npy.is_file()
    with Image.open(out_npy) as im:
        assert im.mode == "L"
        assert im.size[0] == rep1["output_shape_hw"][1]
        assert im.size[1] == rep1["output_shape_hw"][0]

    out_zarr = tmp_path / "strip_zarr.png"
    rc2 = cli_mod.main([
        "render-strip",
        "--mesh", str(mesh_dir),
        "--ct", str(zarr_path),
        "--out", str(out_zarr),
        "--scale-factor", "0.5",
    ])
    assert rc2 == 0
    rep2 = json.loads(capsys.readouterr().out)
    assert rep2["mode"] == "L"
    assert rep2["ink_overlay"] is False
    assert out_zarr.is_file()


def test_render_strip_fail_closed_ink_gate_all_eligible_scrolls(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    assert len(ELIGIBLE_SCROLLS) == 13
    load_calls = {"count": 0}
    orig_loader = cli_mod._load_volume_or_zarr

    def _forbid_loader(path_or_url: str) -> object:
        load_calls["count"] += 1
        return orig_loader(path_or_url)

    monkeypatch.setattr(cli_mod, "_load_volume_or_zarr", _forbid_loader)

    out_png = tmp_path / "forbidden.png"
    bad_scrolls = [
        "",
        "   ",
        *sorted(ELIGIBLE_SCROLLS.keys()),
        "pherc0211",
        "PHerc-0125",
    ]
    for s_name in bad_scrolls:
        rc = cli_mod.main([
            "render-strip",
            "--mesh", str(tmp_path / "nonexistent_mesh"),
            "--ct", str(tmp_path / "nonexistent_ct.npy"),
            "--ink", str(tmp_path / "nonexistent_ink.npy"),
            "--scroll", s_name,
            "--out", str(out_png),
        ])
        assert rc == EXIT_INPUT_ERROR, f"Expected fail-closed refusal for scroll={s_name!r}, got rc={rc}"
        err = capsys.readouterr().err
        assert "compliance" in err.lower() or "forbidden" in err.lower() or "eligible" in err.lower()
        assert not out_png.exists()

    # Missing --scroll with --ink must also fail closed with zero volume loads.
    rc_none = cli_mod.main([
        "render-strip",
        "--mesh", str(tmp_path / "nonexistent_mesh"),
        "--ct", str(tmp_path / "nonexistent_ct.npy"),
        "--ink", str(tmp_path / "nonexistent_ink.npy"),
        "--out", str(out_png),
    ])
    assert rc_none == EXIT_INPUT_ERROR
    assert load_calls["count"] == 0
    assert not out_png.exists()
    capsys.readouterr()

    # Non-eligible scroll with --ink succeeds and writes RGB overlay.
    vol = _make_spiral_volume()
    ct_npy = tmp_path / "ct_nonelig.npy"
    ink_npy = tmp_path / "ink_nonelig.npy"
    np.save(ct_npy, vol)
    np.save(ink_npy, (vol > 120).astype(np.float32))
    mesh_dir = _write_spiral_turn(tmp_path / "w001_nonelig", 1, r0=15.0)
    monkeypatch.setattr(cli_mod, "_load_volume_or_zarr", orig_loader)
    ok_png = tmp_path / "nonelig_overlay.png"
    rc_ok = cli_mod.main([
        "render-strip",
        "--mesh", str(mesh_dir),
        "--ct", str(ct_npy),
        "--ink", str(ink_npy),
        "--scroll", "synthetic_noneligible_scroll",
        "--out", str(ok_png),
    ])
    assert rc_ok == 0
    rep_ok = json.loads(capsys.readouterr().out)
    assert rep_ok["mode"] == "RGB"
    assert rep_ok["ink_overlay"] is True
    assert ok_png.is_file()


def test_export_pcl_cli_schema_and_tool_conventions(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    w_dir = tmp_path / "windings"
    _write_spiral_turn(w_dir / "w001", 1, r0=12.0, pitch=10.0, cert_value=97.0)
    _write_spiral_turn(w_dir / "w002", 2, r0=22.0, pitch=10.0, cert_value=97.0)
    _write_spiral_turn(w_dir / "w003", 3, r0=32.0, pitch=10.0, cert_value=97.0)

    umb_json = tmp_path / "umbilicus.json"
    umb_json.write_text(json.dumps({"points": [[35.5, 35.5, 0.0], [35.5, 35.5, 24.0]]}), encoding="utf-8")

    out_json = tmp_path / "relative_windings.json"
    rc = cli_mod.main([
        "export-pcl",
        "--windings", str(w_dir),
        "--umbilicus", str(umb_json),
        "--sense", "1",
        "--out", str(out_json),
        "--min-cert", "90",
        "--z-step", "8",
        "--n-rays", "16",
    ])
    assert rc == 0
    info = json.loads(capsys.readouterr().out)
    assert info["certificate_default_used"] is False
    assert info["cert_from_file_count"] == 3
    assert info["n_windings_loaded"] == 3
    assert out_json.is_file()

    payload = json.loads(out_json.read_text(encoding="utf-8"))
    assert payload["vc_pointcollections_json_version"] == "1"
    assert isinstance(payload["collections"], dict)
    assert len(payload["collections"]) > 0
    first_col = next(iter(payload["collections"].values()))
    assert isinstance(first_col["points"], dict)
    assert len(first_col["points"]) >= 2
    first_pt = next(iter(first_col["points"].values()))
    assert isinstance(first_pt["p"], list) and len(first_pt["p"]) == 3
    assert "wind_a" in first_pt

    # Test --umbilicus-xyz + SpiraFolia naming without certificate.tif (explicit default flag).
    sf_dir = tmp_path / "spirafolia_windings"
    _write_spiral_turn(sf_dir / "w010_0", 10, r0=12.0, pitch=10.0, cert_value=None, meta_extra={"foliation": {"turn": 10}})
    _write_spiral_turn(sf_dir / "w011_0", 11, r0=22.0, pitch=10.0, cert_value=None, meta_extra={"foliation": {"turn": 11}})
    out_sf = tmp_path / "rel_sf.json"
    rc_sf = cli_mod.main([
        "export-pcl",
        "--windings", str(sf_dir),
        "--umbilicus-xyz", "35.5", "35.5", "12.0",
        "--tool", "spirafolia",
        "--out", str(out_sf),
        "--z-step", "8",
        "--n-rays", "16",
    ])
    assert rc_sf == 0
    info_sf = json.loads(capsys.readouterr().out)
    assert info_sf["tool_detected"] == "spirafolia"
    assert info_sf["certificate_default_used"] is True
    assert info_sf["cert_defaulted_count"] == 2
    assert json.loads(out_sf.read_text(encoding="utf-8"))["vc_pointcollections_json_version"] == "1"


def test_whole_scroll_global_k12_cli_flag_and_bundle_wiring(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    captured: list[dict[str, Any]] = []

    def _fake_whole_scroll_on_zarr(ct_loc: Any, out_dir: Any, cfg: WholeScrollConfig, **kwargs: Any):
        captured.append({"ct": ct_loc, "out": str(out_dir), "cfg": cfg, "kwargs": kwargs})
        return Path(out_dir), None, {"engine": cfg.engine, "min_cert": cfg.min_cert}

    monkeypatch.setattr(cli_mod, "whole_scroll_on_zarr", _fake_whole_scroll_on_zarr)

    rc = cli_mod.main([
        "whole-scroll",
        "--ct", "synthetic.zarr",
        "--out", str(tmp_path / "ws_k12"),
        "--scroll", "synthetic",
        "--global-k12",
        "--z-ray-stride", "12",
        "--band-r", "8",
        "--no-subdivide-z",
    ])
    assert rc == 0
    capsys.readouterr()
    assert len(captured) == 1
    cfg = captured[0]["cfg"]
    assert cfg.engine == "global_k12"
    assert cfg.min_cert == 90.0
    assert cfg.z_ray_stride == 12
    assert cfg.band_r == 8
    assert cfg.subdivide_z is False

    rc_def = cli_mod.main([
        "whole-scroll",
        "--ct", "synthetic.zarr",
        "--out", str(tmp_path / "ws_auto"),
        "--scroll", "synthetic",
        "--min-cert", "92.5",
    ])
    assert rc_def == 0
    capsys.readouterr()
    assert captured[1]["cfg"].engine == "auto"
    assert captured[1]["cfg"].min_cert == 92.5

    # Verify export_whole_scroll_bundle wires diagnostics["est_pitch_vox"] + min_cert into export_spiral_fit_constraints.
    def _build_ws(turn: int, r0: float) -> WindingSurface:
        theta = np.linspace(-np.pi, np.pi, 48, endpoint=False, dtype=np.float64)
        zv = np.linspace(2.0, 20.0, 8, dtype=np.float64)
        th, zz = np.meshgrid(theta, zv)
        rr = r0 + 10.0 * (th / (2.0 * np.pi))
        pts = np.stack([35.5 + rr * np.cos(th), 35.5 + rr * np.sin(th), zz], axis=-1)
        valid = np.ones((8, 48), dtype=bool)
        normals = np.stack([np.cos(th), np.sin(th), np.zeros_like(th)], axis=-1)
        return WindingSurface(
            winding_index=turn,
            name=f"w{turn:03d}",
            mesh_uuid=f"w{turn:03d}",
            points_xyz=pts,
            valid=valid,
            normals=normals,
            confidence=np.ones((8, 48), dtype=np.float32),
            certificate=np.full((8, 48), 96.0, dtype=np.float32),
            step_u_vox=2.0,
            step_v_vox=2.5,
            voxel_um=9.362,
            area_cm2=0.1,
        )

    ws_res = WholeScrollResult(
        scroll="synthetic",
        volume_id="synth_v1",
        mode="ct_only",
        windings=[_build_ws(1, 12.0), _build_ws(2, 22.0)],
        umbilicus_xyz=np.array([[35.5, 35.5, 0.0], [35.5, 35.5, 22.0]], dtype=np.float64),
        relative_windings=[],
        same_windings=[],
        certified_windings=[],
        compliance_audit={"geometry_only": True, "ink_detection_performed": False},
        diagnostics={"engine": "global_k12", "chirality": 1, "est_pitch_vox": 10.0},
    )
    bundle_dir = tmp_path / "k12_bundle"
    export_whole_scroll_bundle(ws_res, bundle_dir, overwrite=True, engine="global_k12", min_cert=90.0)
    pcl_meta = ws_res.diagnostics["relative_windings_pcl"]
    assert pcl_meta["min_cert"] == 90.0
    rel = json.loads((bundle_dir / "relative_windings.json").read_text(encoding="utf-8"))
    assert rel["vc_pointcollections_json_version"] == "1"


def test_zero_shared_imports_in_recto_snap_ast() -> None:
    offenders: list[str] = []
    for py_file in sorted((TRACK_ROOT / "recto_snap").rglob("*.py")):
        tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    if alias.name == "shared" or alias.name.startswith("shared."):
                        offenders.append(f"{py_file.name}:{node.lineno}: import {alias.name}")
            elif isinstance(node, ast.ImportFrom):
                mod = node.module or ""
                if node.level == 0 and (mod == "shared" or mod.startswith("shared.")):
                    offenders.append(f"{py_file.name}:{node.lineno}: from {mod} import ...")
    assert not offenders, f"Forbidden shared imports found: {offenders}"
