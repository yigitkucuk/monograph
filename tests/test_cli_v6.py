"""Integration tests for ScrollFoliate v6.0/v6.2 packaging, exports, 18 CLI subcommands, and io_integration helpers."""

from __future__ import annotations

import argparse
import json
import sys
import tomllib
from pathlib import Path

import numpy as np
import pytest
import zarr

TRACK_ROOT = Path(__file__).resolve().parents[1]
if str(TRACK_ROOT) not in sys.path:
    sys.path.insert(0, str(TRACK_ROOT))

import recto_snap  # noqa: E402
from recto_snap import (  # noqa: E402
    ExternalRefineConfig,
    ReservedRegionError,
    WholeScrollConfig,
    external_refiner,
    refine_external_on_zarr,
    whole_scroll,
    whole_scroll_on_zarr,
)
from recto_snap._standalone_io import TifxyzMesh, write_tifxyz  # noqa: E402
from recto_snap.cli import build_parser, main as cli_main  # noqa: E402
from recto_snap.villa_adapter import EXIT_INPUT_ERROR, RECTO_SNAP_VERSION  # noqa: E402

EXPECTED_SUBCOMMANDS = (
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


def _make_spiral_zarr(tmp_path: Path, *, nz: int = 24, ny: int = 64, nx: int = 64) -> Path:
    """Create a small local Zarr v3 concentric-cylinder CT volume for fast integration tests."""
    zz, yy, xx = np.mgrid[0:nz, 0:ny, 0:nx].astype(np.float32)
    cy = 0.5 * (ny - 1)
    cx = 0.5 * (nx - 1)
    r = np.hypot(xx - cx, yy - cy)
    theta = np.arctan2(yy - cy, xx - cx)
    # Two concentric spiral wraps separated by ~9 voxels
    phase = (r - 12.0 - 1.2 * (theta / (2.0 * np.pi))) / 9.0
    dist = np.abs(phase - np.round(phase)) * 9.0
    in_band = (r >= 9.0) & (r <= 26.0)
    intensity = np.where(in_band, 210.0 * np.exp(-0.5 * (dist / 1.4) ** 2), 0.0)
    vol = np.clip(intensity, 0.0, 255.0).astype(np.uint8)

    zarr_path = tmp_path / "spiral.zarr"
    root = zarr.open_group(str(zarr_path), mode="w", zarr_format=3)
    arr = root.create_array("0", shape=vol.shape, chunks=(16, 32, 32), dtype="uint8")
    arr[:] = vol
    return zarr_path


def _make_cylinder_mesh(
    out_dir: Path,
    radius: float,
    *,
    cx: float = 31.5,
    cy: float = 31.5,
    z0: float = 4.0,
    z1: float = 19.0,
    n_u: int = 28,
    n_v: int = 12,
) -> Path:
    """Write a cylindrical VC3D .tifxyz patch centered at (cx, cy)."""
    theta = np.linspace(-0.85, 0.85, n_u, dtype=np.float32)
    zv = np.linspace(z0, z1, n_v, dtype=np.float32)
    th, zz = np.meshgrid(theta, zv)
    xx = cx + radius * np.cos(th)
    yy = cy + radius * np.sin(th)
    mask = np.full((n_v, n_u), 255, dtype=np.uint8)
    step = float(radius * (theta[1] - theta[0]))
    mesh = TifxyzMesh(
        x=xx.astype(np.float32),
        y=yy.astype(np.float32),
        z=zz.astype(np.float32),
        mask=mask,
        meta={"format": "tifxyz", "type": "seg", "name": out_dir.name, "scale": [1.0 / step, 1.0 / step]},
    )
    return write_tifxyz(mesh, out_dir, overwrite=True)


def test_v6_version_strings_and_public_exports() -> None:
    pyproject_data = tomllib.loads((TRACK_ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    assert pyproject_data["project"]["version"] == "6.0.0"
    assert recto_snap.__version__ == "6.0.0"
    assert RECTO_SNAP_VERSION == "6.0.0"

    expected_exports = (
        set(whole_scroll.__all__)
        | set(external_refiner.__all__)
        | {
            "mincut_winding_graph_native",
            "arap_flatten_mesh_native",
            "dual_witness_ray_crests_native",
            "bounded_recto_snap_native",
            "whole_scroll_on_zarr",
            "refine_external_on_zarr",
        }
    )
    missing = sorted(name for name in expected_exports if not hasattr(recto_snap, name))
    assert not missing, f"Missing top-level v6 exports: {missing}"
    not_in_all = sorted(name for name in expected_exports if name not in recto_snap.__all__)
    assert not not_in_all, f"Missing v6 names in __all__: {not_in_all}"


def test_all_16_cli_subcommands_help_and_parse(capsys: pytest.CaptureFixture[str]) -> None:
    parser = build_parser()
    sub_actions = [a for a in parser._actions if isinstance(a, argparse._SubParsersAction)]
    assert len(sub_actions) == 1
    cmds = set(sub_actions[0].choices.keys())
    assert cmds == set(EXPECTED_SUBCOMMANDS)
    assert len(cmds) == 18

    for subcmd in EXPECTED_SUBCOMMANDS:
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
        "whole-scroll": ["whole-scroll", "--ct", "c", "--scroll", "PHerc0139", "--out", "o"],
        "refine-external": ["refine-external", "--mesh", "m1", "m2", "--ct", "c", "--out", "o"],
        "list-scrolls": ["list-scrolls"],
        "render-strip": ["render-strip", "--mesh", "m", "--ct", "c", "--out", "o.png"],
        "export-pcl": ["export-pcl", "--windings", "w", "--umbilicus", "u.json", "--out", "rel.json"],
    }
    for subcmd, argv in sample_invocations.items():
        parsed = parser.parse_args(argv)
        assert parsed.cmd == subcmd


def test_list_scrolls_cli_catalog_counts_and_filters(capsys: pytest.CaptureFixture[str]) -> None:
    rc = cli_main(["list-scrolls"])
    assert rc == 0
    data = json.loads(capsys.readouterr().out)
    assert data["version"] == "6.0.0"
    assert data["count"] == 46
    assert len(data["scrolls"]) == 46
    assert data["summary"]["surface_m7_total"] == 36
    assert data["summary"]["surface_m7_las1"] == 21
    assert data["summary"]["surface_m7_las0"] == 15
    assert data["summary"]["ct_only"] == 10
    assert data["summary"]["eligible_grand_prize"] == 13

    assert cli_main(["list-scrolls", "--mode", "ct_only"]) == 0
    assert json.loads(capsys.readouterr().out)["count"] == 10

    assert cli_main(["list-scrolls", "--mode", "ct_plus_m7", "--has-lasagna", "yes"]) == 0
    assert json.loads(capsys.readouterr().out)["count"] == 21

    assert cli_main(["list-scrolls", "--mode", "ct_plus_m7", "--has-lasagna", "no"]) == 0
    assert json.loads(capsys.readouterr().out)["count"] == 15

    assert cli_main(["list-scrolls", "--eligible-only", "--summary-only"]) == 0
    elig = json.loads(capsys.readouterr().out)
    assert elig["count"] == 13
    assert "scrolls" not in elig

    assert cli_main(["list-scrolls", "--format", "table"]) == 0
    lines = [ln for ln in capsys.readouterr().out.splitlines() if ln.strip()]
    assert len(lines) == 47  # header + 46 scrolls


def test_whole_scroll_on_zarr_and_cli_roundtrip(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    zarr_path = _make_spiral_zarr(tmp_path)
    out_py = tmp_path / "ws_py"
    cfg = WholeScrollConfig(
        voxel_um=9.362,
        work_voxel_um=9.362,
        min_wrap_pitch_um=50.0,
        n_angles=36,
        max_crests_per_ray=16,
        mc_recounts=3,
        step_u_um=28.0,
        step_v_um=28.0,
        arap_iters=6,
        slab_z_voxels=24,
        ct_only_mode=True,
    )
    saved, ws_res, rep = whole_scroll_on_zarr(
        zarr_path,
        out_py,
        cfg,
        scroll="synthetic",
        umbilicus_xyz=(31.5, 31.5, 12.0),
    )
    assert saved == out_py.resolve()
    assert rep["version"] == "6.0.0"
    assert rep["mode"] == "ct_only"
    assert rep["ink_detection_performed"] is False
    assert (saved / "windings").is_dir()
    assert (saved / "certified.csv").is_file()
    assert (saved / "umbilicus.json").is_file()
    assert (saved / "whole_scroll_report.json").is_file()
    assert len(ws_res.windings) >= 1

    with pytest.raises(FileExistsError):
        whole_scroll_on_zarr(zarr_path, out_py, cfg, scroll="synthetic", overwrite=False)

    out_cli = tmp_path / "ws_cli"
    rc = cli_main([
        "whole-scroll",
        "--ct", str(zarr_path),
        "--out", str(out_cli),
        "--scroll", "synthetic",
        "--work-voxel-um", "9.362",
        "--min-wrap-pitch-um", "50.0",
        "--n-angles", "36",
        "--max-crests-per-ray", "16",
        "--mc-recounts", "3",
        "--step-u-um", "28.0",
        "--step-v-um", "28.0",
        "--arap-iters", "6",
        "--slab-z-voxels", "24",
        "--umbilicus", "31.5", "31.5", "12.0",
        "--ct-only",
    ])
    assert rc == 0
    cli_rep = json.loads(capsys.readouterr().out)
    assert cli_rep["version"] == "6.0.0"
    assert (out_cli / "whole_scroll_report.json").is_file()


def test_refine_external_on_zarr_single_stack_and_cli(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    zarr_path = _make_spiral_zarr(tmp_path)
    m1 = _make_cylinder_mesh(tmp_path / "ext_w1.tifxyz", radius=12.4)
    m2 = _make_cylinder_mesh(tmp_path / "ext_w2.tifxyz", radius=21.2)

    ecfg = ExternalRefineConfig(voxel_um=9.362, arap_iters=6, recto_snap_max_shift_um=18.0)
    out_single = tmp_path / "ref_single"
    saved_s, _res_s, rep_s = refine_external_on_zarr(m1, zarr_path, out_single, ecfg)
    assert saved_s == out_single.resolve()
    assert rep_s["version"] == "6.0.0"
    assert rep_s["mode"] == "single"
    assert rep_s["ink_detection_performed"] is False
    assert (saved_s / "certificate.tif").is_file()
    assert (saved_s / "refine_external_report.json").is_file()

    out_stack = tmp_path / "ref_stack"
    rc = cli_main([
        "refine-external",
        "--mesh", str(m1), str(m2),
        "--ct", str(zarr_path),
        "--out", str(out_stack),
        "--arap-iters", "6",
        "--recto-snap-max-shift-um", "18.0",
    ])
    assert rc == 0
    rep_st = json.loads(capsys.readouterr().out)
    assert rep_st["version"] == "6.0.0"
    assert rep_st["mode"] == "stack"
    assert rep_st["total_collisions_after"] == 0
    assert (out_stack / "refine_external_report.json").is_file()


def test_v6_fail_closed_reserved_region_guards(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """Eligible Grand Prize scroll PHerc0211 reserved z>=12944 must fail closed with zero CT reads."""
    from recto_snap import io_integration

    zarr_path = tmp_path / "pherc0211_meta.zarr"
    root = zarr.open_group(str(zarr_path), mode="w", zarr_format=3)
    root.create_array("0", shape=(14000, 64, 64), chunks=(64, 64, 64), dtype="uint8")

    reads = {"count": 0}
    orig_read = io_integration.LocalZarrClient.read_3d_box

    def _counting_read(self, *args, **kwargs):
        reads["count"] += 1
        return orig_read(self, *args, **kwargs)

    monkeypatch.setattr(io_integration.LocalZarrClient, "read_3d_box", _counting_read)

    # 1. whole_scroll_on_zarr with enforce_non_reserved=True
    ws_out = tmp_path / "ws_forbidden"
    with pytest.raises(ReservedRegionError):
        whole_scroll_on_zarr(
            zarr_path,
            ws_out,
            WholeScrollConfig(enforce_non_reserved=True, ct_only_mode=True),
            scroll="PHerc0211",
            volume_id="20250821151803",
            crop_lo_xyz=(0, 0, 13000),
            crop_hi_xyz=(64, 64, 13040),
        )
    assert reads["count"] == 0
    assert not ws_out.exists()

    # 2. whole-scroll CLI with non-geometry purpose must exit 3
    rc_ws = cli_main([
        "whole-scroll",
        "--ct", str(zarr_path),
        "--out", str(ws_out),
        "--scroll", "PHerc0211",
        "--volume-id", "20250821151803",
        "--crop-lo", "0", "0", "13000",
        "--crop-hi", "64", "64", "13040",
        "--purpose", "ink_eval",
        "--ct-only",
    ])
    assert rc_ws == EXIT_INPUT_ERROR
    assert reads["count"] == 0
    assert not ws_out.exists()
    capsys.readouterr()

    # 3. whole_scroll_on_zarr missing volume_id on eligible scroll with enforce_non_reserved
    with pytest.raises(ReservedRegionError):
        whole_scroll_on_zarr(
            zarr_path,
            ws_out,
            WholeScrollConfig(enforce_non_reserved=True, ct_only_mode=True),
            scroll="PHerc0211",
            volume_id=None,
            crop_lo_xyz=(0, 0, 13000),
            crop_hi_xyz=(64, 64, 13040),
        )
    assert reads["count"] == 0

    # 4. refine_external_on_zarr & CLI on reserved z>=12944 must fail closed with zero CT reads
    mesh_res = _make_cylinder_mesh(tmp_path / "reserved.tifxyz", radius=12.0, z0=13010.0, z1=13040.0)
    ref_out = tmp_path / "ref_forbidden"
    with pytest.raises(ReservedRegionError):
        refine_external_on_zarr(
            mesh_res,
            zarr_path,
            ref_out,
            ExternalRefineConfig(enforce_non_reserved=True),
            scroll="PHerc0211",
            volume_id="20250821151803",
        )
    assert reads["count"] == 0
    assert not ref_out.exists()

    rc_ref = cli_main([
        "refine-external",
        "--mesh", str(mesh_res),
        "--ct", str(zarr_path),
        "--out", str(ref_out),
        "--scroll", "PHerc0211",
        "--volume-id", "20250821151803",
        "--purpose", "ink_check",
    ])
    assert rc_ref == EXIT_INPUT_ERROR
    assert reads["count"] == 0
    assert not ref_out.exists()
