"""Standalone packaging, zero-shared-dependency, and end-to-end grow/foliate CLI tests."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import zarr

TRACK_ROOT = Path(__file__).resolve().parents[1]
if str(TRACK_ROOT) not in sys.path:
    sys.path.insert(0, str(TRACK_ROOT))

from recto_snap._standalone_io import (  # noqa: E402
    ELIGIBLE_SCROLLS,
    ReservedRegionError,
    _default_cache_dir,
    compute_isometric_metrics,
    read_tifxyz,
    write_tifxyz,
    TifxyzMesh,
)
from recto_snap.cli import build_parser, main as cli_main  # noqa: E402
from recto_snap.villa_adapter import EXIT_INPUT_ERROR  # noqa: E402


def _make_multilayer_zarr_v3(
    dest: Path,
    sheet_zs: list[float],
    *,
    shape_zyx: tuple[int, int, int] = (140, 128, 128),
    chunks_zyx: tuple[int, int, int] = (64, 64, 64),
    sigma_vox: float = 2.0,
    paper_val: float = 200.0,
    air_val: float = 22.0,
) -> Path:
    nz, ny, nx = shape_zyx
    z = np.arange(nz, dtype=np.float32)[:, None, None]
    profile = np.full((nz, 1, 1), air_val, dtype=np.float32)
    for zc in sheet_zs:
        profile = np.maximum(profile, air_val + (paper_val - air_val) * np.exp(-0.5 * ((z - zc) / sigma_vox) ** 2))
    vol = np.clip(np.rint(np.broadcast_to(profile, (nz, ny, nx))), 1, 255).astype(np.uint8)
    root = zarr.open_group(str(dest), mode="w", zarr_format=3)
    arr = root.create_array("0", shape=shape_zyx, chunks=chunks_zyx, dtype="uint8")
    arr[:] = vol
    return dest


def _make_sparse_multiscale_pherc0211_zarr(dest: Path) -> Path:
    """Tiny on-disk Zarr v3 multiscale store matching PHerc0211 level-0/level-1 shapes."""
    root = zarr.open_group(str(dest), mode="w", zarr_format=3)
    z0_shape = (ELIGIBLE_SCROLLS["PHerc0211"].orig_z_shape, 96, 96)
    z1_shape = (ELIGIBLE_SCROLLS["PHerc0211"].orig_z_shape // 2, 48, 48)
    root.create_array("0", shape=z0_shape, chunks=(64, 48, 48), dtype="uint8", fill_value=0)
    root.create_array("1", shape=z1_shape, chunks=(64, 48, 48), dtype="uint8", fill_value=0)
    return dest


def _make_flat_tifxyz(
    dest: Path,
    z_val: float,
    *,
    h: int = 8,
    w: int = 8,
    step: float = 4.0,
    x0: float = 48.0,
    y0: float = 48.0,
) -> Path:
    ii, jj = np.meshgrid(np.arange(h, dtype=np.float32), np.arange(w, dtype=np.float32), indexing="ij")
    x = x0 + ii * step
    y = y0 + jj * step
    z = np.full_like(x, z_val)
    mesh = TifxyzMesh(
        x=x,
        y=y,
        z=z,
        mask=np.full((h, w), 255, dtype=np.uint8),
        meta={"scale": [1.0 / step, 1.0 / step]},
    )
    return write_tifxyz(mesh, dest, overwrite=True)


def test_standalone_import_from_tmp_zero_shared_dependency() -> None:
    env = dict(os.environ)
    env["PYTHONPATH"] = str(TRACK_ROOT)
    code = r"""
import sys
from pathlib import Path
import recto_snap
import recto_snap.cli
import recto_snap.dec23_transfer
import recto_snap.io_integration
import recto_snap.villa_adapter

assert "shared" not in sys.modules, f"shared loaded: {sys.modules['shared']}"
shared_mods = [k for k in sys.modules if k == "shared" or k.startswith("shared.")]
assert not shared_mods, f"shared submodules loaded: {shared_mods}"

pp = Path(recto_snap.__file__).resolve().parents[1]
bad_paths = []
for p in sys.path:
    if not p:
        continue
    rp = Path(p).resolve()
    # Reject any vesuvius-challenge parent path above tracks/progress-prize
    if rp != pp and pp.is_relative_to(rp) and "vesuvius-challenge" in str(rp):
        bad_paths.append(str(rp))
assert not bad_paths, f"vesuvius-challenge parent paths leaked into sys.path: {bad_paths}"

assert recto_snap.__version__ == "6.0.0", f"Unexpected version: {recto_snap.__version__}"

for sym in (
    "grow_sheet_from_seed",
    "grow_sheet_streamline_baseline",
    "foliate_windings",
    "estimate_winding_pitch_field",
    "ReservedRegionError",
    "PhaseFieldConfig",
    "PhaseFieldResult",
    "PhaseFoliateResult",
    "NormalOrientationResult",
    "calibrate_sheet_mass_m0",
    "orient_normal_field_3d",
    "solve_winding_phase_3d",
    "extract_phase_wraps",
    "foliate_phase_3d",
    "MultiscaleRefineConfig",
    "MultiscaleRefineResult",
    "map_coords_coarse_to_fine",
    "map_coords_fine_to_coarse",
    "refine_surface_coarse_to_fine",
    "AtlasConfig",
    "AtlasResult",
    "AtlasTileRecord",
    "ScrollAtlas",
    "grow_sheet_atlas",
    "phase3d_on_zarr",
    "refine_on_zarr",
    "atlas_on_zarr",
    "SharedGaugeBookPeelResult",
    "SlabMultiScrollResult",
    "SlabPhaseConfig",
    "SlabPhaseResult",
    "SlabRecord",
    "compute_surface_area_cm2",
    "extract_phase_locked_passage",
    "extract_shared_gauge_book_peel",
    "extract_slabbed_multiscroll_wraps",
    "resolve_nyquist_level_and_stride",
    "solve_slabbed_winding_phase_3d",
    "slab_phase_on_zarr",
    "book_peel_on_zarr",
    "IsoSurfaceConfig",
    "IsoSurfaceResult",
    "IsoSurfaceStackResult",
    "extract_multiwrap_isosurface_stack",
    "extract_phase_isosurface_grid",
    "extract_slabbed_multiscroll_isosurfaces",
    "StreamedZSlab",
    "detect_spiral_chirality",
    "stream_slabbed_winding_phase_z",
    "isosurface_on_zarr",
    "multiscroll_isosurface_on_zarr",
):
    assert hasattr(recto_snap, sym), f"Missing export {sym}"
print("STANDALONE_IMPORT_OK")
"""
    proc = subprocess.run(
        [sys.executable, "-c", code],
        cwd="/tmp",
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"stdout={proc.stdout}\nstderr={proc.stderr}"
    assert "STANDALONE_IMPORT_OK" in proc.stdout


def test_s3_cache_dir_env_and_home_fallback(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    custom = tmp_path / "my-s3-cache"
    monkeypatch.setenv("S3_CACHE_DIR", str(custom))
    assert _default_cache_dir() == custom

    # Unset S3_CACHE_DIR inside /tmp: still resolves to marrow's existing .vesuvius-cache/s3-cache
    # because the package sits inside marrow; confirm function returns a Path either way.
    monkeypatch.delenv("S3_CACHE_DIR", raising=False)
    monkeypatch.chdir(tmp_path)
    resolved = _default_cache_dir()
    assert isinstance(resolved, Path)
    assert resolved.name in ("s3-cache", "s3")


def test_cli_grow_end_to_end_local_zarr(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    zarr_path = _make_multilayer_zarr_v3(
        tmp_path / "synth_grow.zarr",
        [36.0, 64.0, 92.0],
        shape_zyx=(128, 128, 128),
        sigma_vox=2.2,
    )
    out_dir = tmp_path / "grown.tifxyz"
    rc = cli_main(
        [
            "grow",
            "--ct", str(zarr_path),
            "--seed", "64.0", "64.0", "63.5",
            "--voxel-um", "4.0",
            "--generations", "4",
            "--step-um", "16.0",
            "--search-half-um", "12.0",
            "--out", str(out_dir),
        ]
    )
    assert rc == 0
    stdout = capsys.readouterr().out
    report = json.loads(stdout)
    assert report["tool"] == "recto_snap_grow"
    assert report["mode"] == "wavefront"
    assert report["version"] == "2.0.0"
    assert out_dir.is_dir()
    assert (out_dir / "grow_report.json").is_file()
    assert not [p for p in tmp_path.iterdir() if ".staging-" in p.name]

    mesh = read_tifxyz(out_dir)
    assert mesh.shape == (9, 9)
    valid = mesh.valid_mask()
    assert valid.mean() >= 0.90
    z_med = float(np.median(mesh.coords_xyz()[valid, 2]))
    assert z_med == pytest.approx(64.0, abs=1.5)
    iso = compute_isometric_metrics(mesh, voxel_um=4.0)
    assert iso["sheet_jump_edges"] == 0

    # Non-overwrite guard preserves existing output bytes
    orig_meta = (out_dir / "meta.json").read_bytes()
    rc_dup = cli_main(
        [
            "grow",
            "--ct", str(zarr_path),
            "--seed", "64.0", "64.0", "63.5",
            "--voxel-um", "4.0",
            "--generations", "4",
            "--step-um", "16.0",
            "--out", str(out_dir),
        ]
    )
    assert rc_dup == EXIT_INPUT_ERROR
    assert (out_dir / "meta.json").read_bytes() == orig_meta


def test_cli_foliate_init_mesh_and_seed_end_to_end_local_zarr(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    # 5 crisp sheets spaced 20 voxels apart at voxel_um=4.0 -> 80 um pitch
    sheet_zs = [24.0, 44.0, 64.0, 84.0, 104.0]
    zarr_path = _make_multilayer_zarr_v3(
        tmp_path / "synth_foliate.zarr",
        sheet_zs,
        shape_zyx=(128, 128, 128),
        sigma_vox=2.0,
    )
    init_dir = _make_flat_tifxyz(tmp_path / "init_w0.tifxyz", 44.0, h=8, w=8, step=4.0, x0=48.0, y0=48.0)

    # Mode A: --init-mesh with n_minus=1, n_plus=2 -> offsets [-1, 0, +1, +2] matching z=24, 44, 64, 84
    stack_a = tmp_path / "stack_from_mesh"
    rc_a = cli_main(
        [
            "foliate",
            "--ct", str(zarr_path),
            "--init-mesh", str(init_dir),
            "--voxel-um", "4.0",
            "--n-minus", "1",
            "--n-plus", "2",
            "--pitch-min-um", "50.0",
            "--pitch-max-um", "120.0",
            "--min-sep-um", "32.0",
            "--out", str(stack_a),
        ]
    )
    assert rc_a == 0
    rep_a = json.loads(capsys.readouterr().out)
    assert rep_a["tool"] == "recto_snap_foliate"
    assert rep_a["layer_offsets"] == [-1, 0, 1, 2]
    assert not [p for p in tmp_path.iterdir() if ".staging-" in p.name]
    assert (stack_a / "foliation_report.json").is_file()

    expected_dirs = ["winding_m01.tifxyz", "winding_00.tifxyz", "winding_p01.tifxyz", "winding_p02.tifxyz"]
    z_medians = []
    for dname in expected_dirs:
        wdir = stack_a / dname
        assert wdir.is_dir(), f"Missing {wdir}"
        wm = read_tifxyz(wdir)
        vm = wm.valid_mask()
        assert vm.mean() >= 0.85
        z_medians.append(float(np.median(wm.coords_xyz()[vm, 2])))
        assert compute_isometric_metrics(wm, voxel_um=4.0)["sheet_jump_edges"] == 0
    assert z_medians == sorted(z_medians)
    for got, want in zip(z_medians, [24.0, 44.0, 64.0, 84.0]):
        assert got == pytest.approx(want, abs=3.0)

    # Non-overwrite guard on stack directory
    orig_rep = (stack_a / "foliation_report.json").read_bytes()
    rc_dup = cli_main(
        [
            "foliate",
            "--ct", str(zarr_path),
            "--init-mesh", str(init_dir),
            "--voxel-um", "4.0",
            "--n-plus", "1",
            "--out", str(stack_a),
        ]
    )
    assert rc_dup == EXIT_INPUT_ERROR
    assert (stack_a / "foliation_report.json").read_bytes() == orig_rep

    # Mode B: --seed with n_plus=2, n_minus=0 -> offsets [0, +1, +2]
    stack_b = tmp_path / "stack_from_seed"
    rc_b = cli_main(
        [
            "foliate",
            "--ct", str(zarr_path),
            "--seed", "64.0", "64.0", "44.0",
            "--voxel-um", "4.0",
            "--generations", "4",
            "--step-um", "16.0",
            "--n-plus", "2",
            "--n-minus", "0",
            "--pitch-min-um", "50.0",
            "--pitch-max-um", "120.0",
            "--min-sep-um", "32.0",
            "--out", str(stack_b),
        ]
    )
    assert rc_b == 0
    rep_b = json.loads(capsys.readouterr().out)
    assert rep_b["init_mode"] == "seed"
    assert rep_b["layer_offsets"] == [0, 1, 2]
    assert (stack_b / "foliation_report.json").is_file()
    for dname in ("winding_00.tifxyz", "winding_p01.tifxyz", "winding_p02.tifxyz"):
        assert (stack_b / dname).is_dir()


def test_cli_grow_and_foliate_reserved_region_fail_closed_l0_and_l1(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Level-0 z=13500 and level-1 z=7000 (= level-0 z=14000 >= 12944) on PHerc0211 must fail closed."""
    zarr_p211 = _make_sparse_multiscale_pherc0211_zarr(tmp_path / "p211.zarr")

    # 1. grow level-0 reserved
    out_g0 = tmp_path / "grow_l0_forbidden.tifxyz"
    rc_g0 = cli_main(
        [
            "grow", "--ct", str(zarr_p211), "--seed", "48", "48", "13500",
            "--voxel-um", "9.362", "--generations", "4", "--step-um", "40",
            "--level", "0", "--scroll", "PHerc0211", "--volume-id", "20250821151803",
            "--out", str(out_g0),
        ]
    )
    assert rc_g0 == EXIT_INPUT_ERROR
    assert not out_g0.exists()
    assert "RESERVED REGION" in capsys.readouterr().err

    # 2. grow level-1 reserved (z=7000 -> level-0 z=14000 >= 12944)
    out_g1 = tmp_path / "grow_l1_forbidden.tifxyz"
    rc_g1 = cli_main(
        [
            "grow", "--ct", str(zarr_p211), "--seed", "24", "24", "7000",
            "--voxel-um", "18.724", "--generations", "3", "--step-um", "80",
            "--level", "1", "--scroll", "PHerc0211", "--volume-id", "20250821151803",
            "--out", str(out_g1),
        ]
    )
    assert rc_g1 == EXIT_INPUT_ERROR
    assert not out_g1.exists()
    assert "RESERVED REGION" in capsys.readouterr().err

    # 3. foliate --seed level-0 reserved
    out_f0 = tmp_path / "fol_l0_forbidden"
    rc_f0 = cli_main(
        [
            "foliate", "--ct", str(zarr_p211), "--seed", "48", "48", "13500",
            "--voxel-um", "9.362", "--generations", "4", "--step-um", "40",
            "--n-plus", "2", "--n-minus", "0",
            "--level", "0", "--scroll", "PHerc0211", "--volume-id", "20250821151803",
            "--out", str(out_f0),
        ]
    )
    assert rc_f0 == EXIT_INPUT_ERROR
    assert not out_f0.exists()
    assert "RESERVED REGION" in capsys.readouterr().err

    # 4. foliate --init-mesh level-1 reserved
    l1_mesh = _make_flat_tifxyz(tmp_path / "l1_res.tifxyz", 7000.0, h=4, w=4, step=4.0, x0=16.0, y0=16.0)
    out_f1 = tmp_path / "fol_l1_forbidden"
    rc_f1 = cli_main(
        [
            "foliate", "--ct", str(zarr_p211), "--init-mesh", str(l1_mesh),
            "--voxel-um", "18.724", "--n-plus", "2", "--n-minus", "0",
            "--level", "1", "--scroll", "PHerc0211", "--volume-id", "20250821151803",
            "--out", str(out_f1),
        ]
    )
    assert rc_f1 == EXIT_INPUT_ERROR
    assert not out_f1.exists()
    assert "RESERVED REGION" in capsys.readouterr().err

    # 5. Missing --volume-id on eligible scroll fails closed
    rc_novol = cli_main(
        [
            "grow", "--ct", str(zarr_p211), "--seed", "48", "48", "5000",
            "--voxel-um", "9.362", "--generations", "3", "--step-um", "40",
            "--scroll", "PHerc0211", "--out", str(tmp_path / "novol.tifxyz"),
        ]
    )
    assert rc_novol == EXIT_INPUT_ERROR
    assert not (tmp_path / "novol.tifxyz").exists()

    # 6. Unregistered alternate Dec 23 volume on eligible scroll fails closed
    rc_unreg = cli_main(
        [
            "foliate", "--ct", str(zarr_p211), "--init-mesh", str(l1_mesh),
            "--voxel-um", "8.139", "--n-plus", "1",
            "--scroll", "PHerc1447", "--volume-id", "20261223111419",
            "--out", str(tmp_path / "unreg_fol"),
        ]
    )
    assert rc_unreg == EXIT_INPUT_ERROR
    assert not (tmp_path / "unreg_fol").exists()

    # Confirm parser requires mutually exclusive --seed | --init-mesh
    with pytest.raises(SystemExit):
        build_parser().parse_args(["foliate", "--ct", str(zarr_p211), "--out", str(tmp_path / "x")])


def _make_multiscale_multilayer_zarr_v3(
    dest: Path,
    sheet_zs_l0: list[float],
    *,
    shape_l0_zyx: tuple[int, int, int] = (128, 128, 128),
    chunks_zyx: tuple[int, int, int] = (64, 64, 64),
    sigma_l0_vox: float = 2.4,
    paper_val: float = 205.0,
    air_val: float = 22.0,
) -> Path:
    nz, ny, nx = shape_l0_zyx
    z = np.arange(nz, dtype=np.float32)[:, None, None]
    profile = np.full((nz, 1, 1), air_val, dtype=np.float32)
    for zc in sheet_zs_l0:
        profile = np.maximum(profile, air_val + (paper_val - air_val) * np.exp(-0.5 * ((z - zc) / sigma_l0_vox) ** 2))
    vol0 = np.clip(np.rint(np.broadcast_to(profile, (nz, ny, nx))), 1, 255).astype(np.uint8)
    vol1 = vol0.reshape(nz // 2, 2, ny // 2, 2, nx // 2, 2).mean(axis=(1, 3, 5)).astype(np.uint8)
    root = zarr.open_group(str(dest), mode="w", zarr_format=3)
    root.create_array("0", shape=vol0.shape, chunks=chunks_zyx, dtype="uint8")[:] = vol0
    root.create_array("1", shape=vol1.shape, chunks=(32, 32, 32), dtype="uint8")[:] = vol1
    return dest


def test_v3_version_and_nine_cli_subcommands(capsys: pytest.CaptureFixture[str]) -> None:
    import argparse
    import recto_snap

    assert recto_snap.__version__ == "6.0.0"
    parser = build_parser()
    sub_actions = [a for a in parser._actions if isinstance(a, argparse._SubParsersAction)]
    assert len(sub_actions) == 1
    cmds = set(sub_actions[0].choices.keys())
    expected_cmds = {
        "grow", "foliate", "autofocus", "snap", "offset", "transfer",
        "phase3d", "refine", "atlas", "slab-phase", "book-peel",
        "isosurface", "multiscroll-iso",
        "whole-scroll", "refine-external", "list-scrolls",
        "render-strip", "export-pcl",
    }
    assert cmds == expected_cmds
    assert len(cmds) == 18

    for subcmd in sorted(expected_cmds):
        with pytest.raises(SystemExit) as exc:
            parser.parse_args([subcmd, "--help"])
        assert exc.value.code == 0
        out = capsys.readouterr().out
        assert subcmd in out

    # phase3d requires mutually exclusive --init-mesh | --crop-lo
    with pytest.raises(SystemExit):
        parser.parse_args(["phase3d", "--ct", "x.zarr", "--out", "out"])
    # --crop-lo without --crop-hi fails cleanly with EXIT_INPUT_ERROR
    rc_pair = cli_main(["phase3d", "--ct", "x.zarr", "--crop-lo", "0", "0", "0", "--out", "out"])
    assert rc_pair == EXIT_INPUT_ERROR
    assert "--crop-hi" in capsys.readouterr().err

    # book-peel requires mutually exclusive --seed | --base-mesh
    with pytest.raises(SystemExit):
        parser.parse_args(["book-peel", "--ct", "x.zarr", "--out", "out"])


def test_cli_phase3d_refine_atlas_smoke_and_reserved_fail_closed(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    # 1. phase3d Mode A (--init-mesh) and Mode B (0-click --crop-lo/--crop-hi)
    zarr_p3 = _make_multilayer_zarr_v3(
        tmp_path / "synth_p3.zarr",
        [24.0, 48.0, 72.0],
        shape_zyx=(96, 96, 96),
        chunks_zyx=(48, 48, 48),
        sigma_vox=2.0,
    )
    init_p3 = _make_flat_tifxyz(tmp_path / "p3_init.tifxyz", 48.0, h=6, w=6, step=4.0, x0=32.0, y0=32.0)
    out_p3a = tmp_path / "p3_mode_a"
    rc_p3a = cli_main(
        [
            "phase3d",
            "--ct", str(zarr_p3),
            "--init-mesh", str(init_p3),
            "--voxel-um", "4.0",
            "--target-pde-um", "8.0",
            "--n-plus", "1",
            "--n-minus", "1",
            "--max-iters", "250",
            "--out", str(out_p3a),
        ]
    )
    assert rc_p3a == 0
    rep_p3a = json.loads(capsys.readouterr().out)
    assert rep_p3a["tool"] == "recto_snap_phase3d"
    assert rep_p3a["version"] == "3.0.0"
    assert rep_p3a["mode"] == "anchored"
    assert rep_p3a["layer_offsets"] == [-1, 0, 1]
    assert (out_p3a / "phase3d_report.json").is_file()
    assert (out_p3a / "winding_00.tifxyz").is_dir()

    out_p3b = tmp_path / "p3_mode_b"
    rc_p3b = cli_main(
        [
            "phase3d",
            "--ct", str(zarr_p3),
            "--crop-lo", "24", "24", "12",
            "--crop-hi", "72", "72", "84",
            "--voxel-um", "4.0",
            "--target-pde-um", "8.0",
            "--n-wraps", "2",
            "--grid-hw", "8", "8",
            "--max-iters", "250",
            "--out", str(out_p3b),
        ]
    )
    assert rc_p3b == 0
    rep_p3b = json.loads(capsys.readouterr().out)
    assert rep_p3b["version"] == "3.0.0"
    assert rep_p3b["mode"] == "zero_click"
    assert (out_p3b / "phase3d_report.json").is_file()

    # 2. refine (coarse level 1 -> fine level 0)
    zarr_ms = _make_multiscale_multilayer_zarr_v3(
        tmp_path / "synth_ms.zarr",
        [36.0, 64.0, 92.0],
        shape_l0_zyx=(128, 128, 128),
    )
    # Coarse level-1 sheet center corresponding to L0 z=64.0 under align_centers: (64 - 0.5) / 2 = 31.75
    coarse_mesh = _make_flat_tifxyz(tmp_path / "coarse_l1.tifxyz", 31.0, h=8, w=8, step=3.0, x0=20.0, y0=20.0)
    out_ref = tmp_path / "refined_l0.tifxyz"
    rc_ref = cli_main(
        [
            "refine",
            "--mesh", str(coarse_mesh),
            "--ct", str(zarr_ms),
            "--coarse-level", "1",
            "--fine-level", "0",
            "--coarse-voxel-um", "8.0",
            "--fine-voxel-um", "4.0",
            "--fiber-frame-mode", "auto",
            "--out", str(out_ref),
        ]
    )
    assert rc_ref == 0
    rep_ref = json.loads(capsys.readouterr().out)
    assert rep_ref["tool"] == "recto_snap_refine"
    assert rep_ref["version"] == "3.0.0"
    assert rep_ref["fiber_frame_mode"] == "auto"
    assert (out_ref / "refine_report.json").is_file()
    ref_m = read_tifxyz(out_ref)
    assert ref_m.valid_mask().mean() >= 0.85
    assert float(np.median(ref_m.coords_xyz()[ref_m.valid_mask(), 2])) == pytest.approx(64.0, abs=4.0)

    # 3. atlas (small single-sheet synthetic Zarr v3 store)
    out_at = tmp_path / "atlas_out.tifxyz"
    rc_at = cli_main(
        [
            "atlas",
            "--ct", str(zarr_p3),
            "--seed", "48.0", "48.0", "47.5",
            "--voxel-um", "4.0",
            "--generations", "6",
            "--step-um", "16.0",
            "--tile-size", "16",
            "--halo", "2",
            "--no-phase-lock",
            "--no-auto-branch",
            "--search-half-um", "12.0",
            "--out", str(out_at),
        ]
    )
    assert rc_at == 0
    rep_at = json.loads(capsys.readouterr().out)
    assert rep_at["tool"] == "recto_snap_atlas"
    assert rep_at["version"] == "3.0.0"
    assert (out_at / "atlas_report.json").is_file()
    at_m = read_tifxyz(out_at)
    assert at_m.valid_mask().mean() >= 0.85
    assert not [p for p in tmp_path.iterdir() if ".staging-" in p.name]

    # 4. Fail-closed reserved-region enforcement on PHerc0211 for phase3d, refine, atlas
    zarr_p211 = _make_sparse_multiscale_pherc0211_zarr(tmp_path / "p211_v3.zarr")
    l1_res_mesh = _make_flat_tifxyz(tmp_path / "l1_res_v3.tifxyz", 7000.0, h=4, w=4, step=4.0, x0=16.0, y0=16.0)
    for bad_argv, bad_out in (
        (
            [
                "phase3d", "--ct", str(zarr_p211),
                "--crop-lo", "10", "10", "6900", "--crop-hi", "38", "38", "7100",
                "--voxel-um", "18.724", "--level", "1",
                "--scroll", "PHerc0211", "--volume-id", "20250821151803",
                "--out", str(tmp_path / "p3_forb"),
            ],
            tmp_path / "p3_forb",
        ),
        (
            [
                "refine", "--mesh", str(l1_res_mesh), "--ct", str(zarr_p211),
                "--coarse-level", "1", "--fine-level", "0",
                "--coarse-voxel-um", "18.724", "--fine-voxel-um", "9.362",
                "--scroll", "PHerc0211", "--volume-id", "20250821151803",
                "--out", str(tmp_path / "ref_forb"),
            ],
            tmp_path / "ref_forb",
        ),
        (
            [
                "atlas", "--ct", str(zarr_p211),
                "--seed", "24", "24", "7000",
                "--voxel-um", "18.724", "--generations", "4", "--step-um", "40",
                "--level", "1", "--scroll", "PHerc0211", "--volume-id", "20250821151803",
                "--out", str(tmp_path / "at_forb"),
            ],
            tmp_path / "at_forb",
        ),
    ):
        rc_b = cli_main(bad_argv)
        assert rc_b == EXIT_INPUT_ERROR, f"Expected EXIT_INPUT_ERROR for {bad_argv[0]}, got {rc_b}"
        assert not bad_out.exists()
        assert "RESERVED REGION" in capsys.readouterr().err


def test_cli_isosurface_and_multiscroll_iso_smoke_and_reserved_fail_closed(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    zarr_tall = _make_tall_multiwrap_x_zarr_v3(tmp_path / "synth_iso.zarr")

    # 1. isosurface single-wrap smoke (--seed)
    out_iso = tmp_path / "iso_single.tifxyz"
    rc_iso = cli_main(
        [
            "isosurface",
            "--ct", str(zarr_tall),
            "--crop-lo", "0", "0", "0",
            "--crop-hi", "112", "64", "64",
            "--seed", "60.0", "32.0", "32.0",
            "--voxel-um", "9.6",
            "--step-u-um", "76.8",
            "--step-v-um", "76.8",
            "--min-contour-length-um", "150.0",
            "--min-wrap-pitch-um", "115.2",
            "--target-pde-um", "19.2",
            "--pde-stride", "2",
            "--slab-overlap-frac", "0.35",
            "--slab-z-voxels", "24",
            "--max-slab-voxels", "120000",
            "--max-iters", "220",
            "--tol", "2.5e-4",
            "--out", str(out_iso),
        ]
    )
    assert rc_iso == 0
    rep_iso = json.loads(capsys.readouterr().out)
    assert rep_iso["tool"] == "recto_snap_isosurface"
    assert rep_iso["version"] == "5.0.0"
    assert rep_iso["ink_detection_performed"] is False
    assert rep_iso["area_cm2"] > 0.0
    assert rep_iso["valid_count"] > 0
    assert (out_iso / "isosurface_report.json").is_file()
    assert not [p for p in tmp_path.iterdir() if ".staging-" in p.name]
    iso_m = read_tifxyz(out_iso)
    assert iso_m.valid_mask().sum() == rep_iso["valid_count"]
    assert compute_isometric_metrics(iso_m, voxel_um=9.6)["sheet_jump_edges"] == 0

    # Non-overwrite guard preserves isosurface_report.json bytes
    orig_iso = (out_iso / "isosurface_report.json").read_bytes()
    rc_iso_dup = cli_main(
        [
            "isosurface",
            "--ct", str(zarr_tall),
            "--crop-lo", "0", "0", "0",
            "--crop-hi", "112", "64", "64",
            "--out", str(out_iso),
        ]
    )
    assert rc_iso_dup == EXIT_INPUT_ERROR
    assert (out_iso / "isosurface_report.json").read_bytes() == orig_iso

    # 2. multiscroll-iso 0-click multi-slab smoke
    out_ms = tmp_path / "multiscroll_iso_out"
    rc_ms = cli_main(
        [
            "multiscroll-iso",
            "--ct", str(zarr_tall),
            "--crop-lo", "0", "0", "0",
            "--crop-hi", "112", "64", "64",
            "--voxel-um", "9.6",
            "--n-wraps", "5",
            "--step-u-um", "76.8",
            "--step-v-um", "76.8",
            "--min-contour-length-um", "150.0",
            "--min-wrap-pitch-um", "115.2",
            "--target-pde-um", "19.2",
            "--pde-stride", "2",
            "--slab-overlap-frac", "0.35",
            "--slab-z-voxels", "24",
            "--max-slab-voxels", "120000",
            "--max-iters", "220",
            "--tol", "2.5e-4",
            "--min-sep-um", "24.0",
            "--out", str(out_ms),
        ]
    )
    assert rc_ms == 0
    rep_ms = json.loads(capsys.readouterr().out)
    assert rep_ms["tool"] == "recto_snap_multiscroll_iso"
    assert rep_ms["version"] == "5.0.0"
    assert rep_ms["ink_detection_performed"] is False
    assert rep_ms["total_area_cm2"] > 0.0
    assert rep_ms["diagnostics"]["crossings"] == 0
    assert rep_ms["diagnostics"]["total_long_edges"] == 0
    assert rep_ms["diagnostics"]["total_flipped_triangles"] == 0
    assert rep_ms["diagnostics"]["total_jacobian_flips"] == 0
    assert (out_ms / "multiscroll_iso_report.json").is_file()
    assert (out_ms / "winding_00.tifxyz").is_dir()
    assert not [p for p in tmp_path.iterdir() if ".staging-" in p.name]

    # Non-overwrite guard preserves multiscroll_iso_report.json bytes
    orig_ms = (out_ms / "multiscroll_iso_report.json").read_bytes()
    rc_ms_dup = cli_main(
        [
            "multiscroll-iso",
            "--ct", str(zarr_tall),
            "--crop-lo", "0", "0", "0",
            "--crop-hi", "112", "64", "64",
            "--out", str(out_ms),
        ]
    )
    assert rc_ms_dup == EXIT_INPUT_ERROR
    assert (out_ms / "multiscroll_iso_report.json").read_bytes() == orig_ms

    # 3. Fail-closed full-Z reserved-region enforcement on PHerc0211 (L1 -> L0 >= 12944)
    zarr_p211 = _make_sparse_multiscale_pherc0211_zarr(tmp_path / "p211_v5.zarr")
    for bad_argv, bad_out in (
        (
            [
                "isosurface", "--ct", str(zarr_p211),
                "--crop-lo", "10", "10", "6400", "--crop-hi", "38", "38", "6600",
                "--seed", "24", "24", "6450",
                "--voxel-um", "18.724", "--level", "1",
                "--scroll", "PHerc0211", "--volume-id", "20250821151803",
                "--out", str(tmp_path / "iso_forb.tifxyz"),
            ],
            tmp_path / "iso_forb.tifxyz",
        ),
        (
            [
                "multiscroll-iso", "--ct", str(zarr_p211),
                "--crop-lo", "10", "10", "6400", "--crop-hi", "38", "38", "6600",
                "--voxel-um", "18.724", "--level", "1",
                "--scroll", "PHerc0211", "--volume-id", "20250821151803",
                "--out", str(tmp_path / "ms_iso_forb"),
            ],
            tmp_path / "ms_iso_forb",
        ),
    ):
        rc_b = cli_main(bad_argv)
        assert rc_b == EXIT_INPUT_ERROR, f"Expected EXIT_INPUT_ERROR for {bad_argv[0]}, got {rc_b}"
        assert not bad_out.exists()
        assert "RESERVED REGION" in capsys.readouterr().err


def _make_tall_multiwrap_x_zarr_v3(
    dest: Path,
    *,
    shape_zyx: tuple[int, int, int] = (64, 64, 112),
    pitch_vox: float = 12.0,
    sheet_sigma_vox: float = 1.8,
    waviness_amp: float = 1.6,
) -> Path:
    nz, ny, nx = shape_zyx
    zz, yy, xx = np.meshgrid(
        np.arange(nz, dtype=np.float64),
        np.arange(ny, dtype=np.float64),
        np.arange(nx, dtype=np.float64),
        indexing="ij",
    )
    x_shift = waviness_amp * np.sin(2.0 * np.pi * yy / max(ny, 1)) + 0.8 * np.cos(2.0 * np.pi * zz / max(nz, 1))
    vol_f = np.full(shape_zyx, 22.0, dtype=np.float64)
    for k in range(-1, int(np.ceil((nx + 8.0) / pitch_vox)) + 1):
        cx = 12.0 + float(k) * pitch_vox + x_shift
        vol_f += 185.0 * np.exp(-0.5 * ((xx - cx) / sheet_sigma_vox) ** 2)
    vol = np.clip(np.rint(vol_f), 1, 255).astype(np.uint8)
    root = zarr.open_group(str(dest), mode="w", zarr_format=3)
    root.create_array("0", shape=shape_zyx, chunks=(32, 32, 64), dtype="uint8")[:] = vol
    return dest


def test_cli_slab_phase_and_book_peel_smoke_and_reserved_fail_closed(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    zarr_tall = _make_tall_multiwrap_x_zarr_v3(tmp_path / "synth_tall.zarr")

    # 1. slab-phase 0-click smoke across 2 overlapping axial Z-slabs
    out_sp = tmp_path / "slab_phase_out"
    rc_sp = cli_main(
        [
            "slab-phase",
            "--ct", str(zarr_tall),
            "--crop-lo", "0", "0", "0",
            "--crop-hi", "112", "64", "64",
            "--voxel-um", "9.6",
            "--min-wrap-pitch-um", "115.2",
            "--target-pde-um", "19.2",
            "--pde-stride", "2",
            "--slab-overlap-frac", "0.35",
            "--slab-z-voxels", "24",
            "--max-slab-voxels", "120000",
            "--max-iters", "250",
            "--tol", "2e-4",
            "--n-wraps", "5",
            "--grid-hw", "12", "12",
            "--min-sep-um", "40.0",
            "--max-hop-um", "240.0",
            "--centerline-lock-um", "28.0",
            "--out", str(out_sp),
        ]
    )
    assert rc_sp == 0
    rep_sp = json.loads(capsys.readouterr().out)
    assert rep_sp["tool"] == "recto_snap_slab_phase"
    assert rep_sp["version"] == "4.0.0"
    assert rep_sp["ink_detection_performed"] is False
    assert rep_sp["n_slabs"] == 2
    assert rep_sp["total_area_cm2"] > 0.0
    assert (out_sp / "slab_phase_report.json").is_file()
    assert (out_sp / "winding_00.tifxyz").is_dir()
    assert not [p for p in tmp_path.iterdir() if ".staging-" in p.name]

    # Non-overwrite guard preserves slab_phase_report.json bytes
    orig_sp = (out_sp / "slab_phase_report.json").read_bytes()
    rc_sp_dup = cli_main(
        [
            "slab-phase",
            "--ct", str(zarr_tall),
            "--crop-lo", "0", "0", "0",
            "--crop-hi", "112", "64", "64",
            "--out", str(out_sp),
        ]
    )
    assert rc_sp_dup == EXIT_INPUT_ERROR
    assert (out_sp / "slab_phase_report.json").read_bytes() == orig_sp

    # 2. book-peel --base-mesh smoke with 5 wraps (-2..+2) and 4 mid-gap air controls
    zg, yg = np.meshgrid(np.linspace(14.0, 50.0, 12), np.linspace(14.0, 50.0, 12), indexing="ij")
    x0 = 60.0 + 1.6 * np.sin(2.0 * np.pi * yg / 64.0) + 0.8 * np.cos(2.0 * np.pi * zg / 64.0)
    base_dir = write_tifxyz(
        TifxyzMesh(
            x=x0.astype(np.float32),
            y=yg.astype(np.float32),
            z=zg.astype(np.float32),
            mask=np.full((12, 12), 255, dtype=np.uint8),
            meta={"scale": [1.0 / 3.2, 1.0 / 3.2]},
        ),
        tmp_path / "bp_base.tifxyz",
        overwrite=True,
    )
    out_bp = tmp_path / "book_peel_out"
    rc_bp = cli_main(
        [
            "book-peel",
            "--ct", str(zarr_tall),
            "--base-mesh", str(base_dir),
            "--wrap-offsets", "-2", "-1", "0", "1", "2",
            "--voxel-um", "9.6",
            "--min-wrap-pitch-um", "115.2",
            "--target-pde-um", "19.2",
            "--pde-stride", "2",
            "--slab-overlap-frac", "0.35",
            "--slab-z-voxels", "24",
            "--max-slab-voxels", "120000",
            "--max-iters", "250",
            "--tol", "2e-4",
            "--min-sep-um", "40.0",
            "--max-hop-um", "240.0",
            "--centerline-lock-um", "28.0",
            "--out", str(out_bp),
        ]
    )
    assert rc_bp == 0
    rep_bp = json.loads(capsys.readouterr().out)
    assert rep_bp["tool"] == "recto_snap_book_peel"
    assert rep_bp["version"] == "4.0.0"
    assert rep_bp["ink_detection_performed"] is False
    assert rep_bp["wrap_offsets"] == [-2, -1, 0, 1, 2]
    assert rep_bp["air_control_depths"] == [-1.5, -0.5, 0.5, 1.5]
    assert rep_bp["diagnostics"]["crossings"] == 0
    assert rep_bp["diagnostics"]["total_long_edges"] == 0
    assert rep_bp["diagnostics"]["total_flipped_triangles"] == 0
    assert rep_bp["diagnostics"]["total_jacobian_flips"] == 0
    assert (out_bp / "book_peel_report.json").is_file()
    for wname in ("winding_m02.tifxyz", "winding_m01.tifxyz", "winding_00.tifxyz", "winding_p01.tifxyz", "winding_p02.tifxyz"):
        assert (out_bp / wname).is_dir(), f"Missing {wname}"
    for aname in ("air_control_m1p5.tifxyz", "air_control_m0p5.tifxyz", "air_control_p0p5.tifxyz", "air_control_p1p5.tifxyz"):
        assert (out_bp / aname).is_dir(), f"Missing {aname}"

    # 3. Fail-closed full-Z reserved-region enforcement on PHerc0211 (level-1 -> level-0 >= 12944)
    zarr_p211 = _make_sparse_multiscale_pherc0211_zarr(tmp_path / "p211_v4.zarr")
    l1_res_mesh = _make_flat_tifxyz(tmp_path / "l1_res_v4.tifxyz", 6450.0, h=4, w=4, step=4.0, x0=16.0, y0=16.0)
    for bad_argv, bad_out in (
        (
            [
                "slab-phase", "--ct", str(zarr_p211),
                "--crop-lo", "10", "10", "6400", "--crop-hi", "38", "38", "6600",
                "--voxel-um", "18.724", "--level", "1",
                "--scroll", "PHerc0211", "--volume-id", "20250821151803",
                "--out", str(tmp_path / "sp_forb"),
            ],
            tmp_path / "sp_forb",
        ),
        (
            [
                "book-peel", "--ct", str(zarr_p211),
                "--base-mesh", str(l1_res_mesh),
                "--voxel-um", "18.724", "--level", "1",
                "--scroll", "PHerc0211", "--volume-id", "20250821151803",
                "--out", str(tmp_path / "bp_forb"),
            ],
            tmp_path / "bp_forb",
        ),
        (
            [
                "book-peel", "--ct", str(zarr_p211),
                "--seed", "24", "24", "6400",
                "--voxel-um", "18.724", "--level", "1",
                "--scroll", "PHerc0211", "--volume-id", "20250821151803",
                "--out", str(tmp_path / "bp_seed_forb"),
            ],
            tmp_path / "bp_seed_forb",
        ),
    ):
        rc_b = cli_main(bad_argv)
        assert rc_b == EXIT_INPUT_ERROR, f"Expected EXIT_INPUT_ERROR for {bad_argv[0]}, got {rc_b}"
        assert not bad_out.exists()
        assert "RESERVED REGION" in capsys.readouterr().err


def test_cli_isosurface_and_multiscroll_iso_smoke_and_reserved_fail_closed(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    zarr_tall = _make_tall_multiwrap_x_zarr_v3(tmp_path / "synth_iso.zarr")

    # 1. isosurface single-wrap smoke (--seed)
    out_iso = tmp_path / "iso_single.tifxyz"
    rc_iso = cli_main(
        [
            "isosurface",
            "--ct", str(zarr_tall),
            "--crop-lo", "0", "0", "0",
            "--crop-hi", "112", "64", "64",
            "--seed", "60.0", "32.0", "32.0",
            "--voxel-um", "9.6",
            "--step-u-um", "76.8",
            "--step-v-um", "76.8",
            "--min-contour-length-um", "150.0",
            "--min-wrap-pitch-um", "115.2",
            "--target-pde-um", "19.2",
            "--pde-stride", "2",
            "--slab-overlap-frac", "0.35",
            "--slab-z-voxels", "24",
            "--max-slab-voxels", "120000",
            "--max-iters", "220",
            "--tol", "2.5e-4",
            "--out", str(out_iso),
        ]
    )
    assert rc_iso == 0
    rep_iso = json.loads(capsys.readouterr().out)
    assert rep_iso["tool"] == "recto_snap_isosurface"
    assert rep_iso["version"] == "5.0.0"
    assert rep_iso["ink_detection_performed"] is False
    assert rep_iso["area_cm2"] > 0.0
    assert rep_iso["valid_count"] > 0
    assert (out_iso / "isosurface_report.json").is_file()
    assert not [p for p in tmp_path.iterdir() if ".staging-" in p.name]
    iso_m = read_tifxyz(out_iso)
    assert iso_m.valid_mask().sum() == rep_iso["valid_count"]
    assert compute_isometric_metrics(iso_m, voxel_um=9.6)["sheet_jump_edges"] == 0

    # Non-overwrite guard preserves isosurface_report.json bytes
    orig_iso = (out_iso / "isosurface_report.json").read_bytes()
    rc_iso_dup = cli_main(
        [
            "isosurface",
            "--ct", str(zarr_tall),
            "--crop-lo", "0", "0", "0",
            "--crop-hi", "112", "64", "64",
            "--out", str(out_iso),
        ]
    )
    assert rc_iso_dup == EXIT_INPUT_ERROR
    assert (out_iso / "isosurface_report.json").read_bytes() == orig_iso

    # 2. multiscroll-iso 0-click multi-slab smoke
    out_ms = tmp_path / "multiscroll_iso_out"
    rc_ms = cli_main(
        [
            "multiscroll-iso",
            "--ct", str(zarr_tall),
            "--crop-lo", "0", "0", "0",
            "--crop-hi", "112", "64", "64",
            "--voxel-um", "9.6",
            "--n-wraps", "5",
            "--step-u-um", "76.8",
            "--step-v-um", "76.8",
            "--min-contour-length-um", "150.0",
            "--min-wrap-pitch-um", "115.2",
            "--target-pde-um", "19.2",
            "--pde-stride", "2",
            "--slab-overlap-frac", "0.35",
            "--slab-z-voxels", "24",
            "--max-slab-voxels", "120000",
            "--max-iters", "220",
            "--tol", "2.5e-4",
            "--min-sep-um", "24.0",
            "--out", str(out_ms),
        ]
    )
    assert rc_ms == 0
    rep_ms = json.loads(capsys.readouterr().out)
    assert rep_ms["tool"] == "recto_snap_multiscroll_iso"
    assert rep_ms["version"] == "5.0.0"
    assert rep_ms["ink_detection_performed"] is False
    assert rep_ms["total_area_cm2"] > 0.0
    assert rep_ms["diagnostics"]["crossings"] == 0
    assert rep_ms["diagnostics"]["total_long_edges"] == 0
    assert rep_ms["diagnostics"]["total_flipped_triangles"] == 0
    assert rep_ms["diagnostics"]["total_jacobian_flips"] == 0
    assert (out_ms / "multiscroll_iso_report.json").is_file()
    assert (out_ms / "winding_00.tifxyz").is_dir()
    assert not [p for p in tmp_path.iterdir() if ".staging-" in p.name]

    # Non-overwrite guard preserves multiscroll_iso_report.json bytes
    orig_ms = (out_ms / "multiscroll_iso_report.json").read_bytes()
    rc_ms_dup = cli_main(
        [
            "multiscroll-iso",
            "--ct", str(zarr_tall),
            "--crop-lo", "0", "0", "0",
            "--crop-hi", "112", "64", "64",
            "--out", str(out_ms),
        ]
    )
    assert rc_ms_dup == EXIT_INPUT_ERROR
    assert (out_ms / "multiscroll_iso_report.json").read_bytes() == orig_ms

    # 3. Fail-closed full-Z reserved-region enforcement on PHerc0211 (L1 -> L0 >= 12944)
    zarr_p211 = _make_sparse_multiscale_pherc0211_zarr(tmp_path / "p211_v5.zarr")
    for bad_argv, bad_out in (
        (
            [
                "isosurface", "--ct", str(zarr_p211),
                "--crop-lo", "10", "10", "6400", "--crop-hi", "38", "38", "6600",
                "--seed", "24", "24", "6450",
                "--voxel-um", "18.724", "--level", "1",
                "--scroll", "PHerc0211", "--volume-id", "20250821151803",
                "--out", str(tmp_path / "iso_forb.tifxyz"),
            ],
            tmp_path / "iso_forb.tifxyz",
        ),
        (
            [
                "multiscroll-iso", "--ct", str(zarr_p211),
                "--crop-lo", "10", "10", "6400", "--crop-hi", "38", "38", "6600",
                "--voxel-um", "18.724", "--level", "1",
                "--scroll", "PHerc0211", "--volume-id", "20250821151803",
                "--out", str(tmp_path / "ms_iso_forb"),
            ],
            tmp_path / "ms_iso_forb",
        ),
    ):
        rc_b = cli_main(bad_argv)
        assert rc_b == EXIT_INPUT_ERROR, f"Expected EXIT_INPUT_ERROR for {bad_argv[0]}, got {rc_b}"
        assert not bad_out.exists()
        assert "RESERVED REGION" in capsys.readouterr().err
