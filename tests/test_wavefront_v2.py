"""Comprehensive unit, C99-vs-NumPy parity, tear-routing, bilayer autofocus, reserved-region, and CLI tests for ScrollFoliate v2.0."""

from __future__ import annotations

import json
import math
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import zarr

TRACK_ROOT = Path(__file__).resolve().parents[1]
if str(TRACK_ROOT) not in sys.path:
    sys.path.insert(0, str(TRACK_ROOT))

from recto_snap import (  # noqa: E402
    AutoFocusConfig,
    FoliateConfig,
    GrowConfig,
    ReservedRegionError,
    TensorFrameConfig,
    TensorFrameField,
    autofocus_recto_surface,
    bandpass_autocorr_pitch_f32,
    foliate_windings,
    grow_sheet_from_seed,
    grow_sheet_wavefront,
    is_native_core_available,
)
from recto_snap._standalone_io import (  # noqa: E402
    ELIGIBLE_SCROLLS,
    TifxyzMesh,
    compute_isometric_metrics,
    read_tifxyz,
    write_tifxyz,
)
from recto_snap.cli import main as cli_main  # noqa: E402
from recto_snap.villa_adapter import EXIT_INPUT_ERROR, RECTO_SNAP_VERSION  # noqa: E402


def _make_cracked_curved_sheet(
    shape_zyx: tuple[int, int, int] = (76, 140, 140),
    *,
    crack_half_width_y: float = 5.0,
    crack_x_range: tuple[float, float] = (44.0, 96.0),
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Synthetic curved papyrus sheet with bright flanks & a dark central horizontal tear."""
    nz, ny, nx = shape_zyx
    zz, yy, xx = np.meshgrid(
        np.arange(nz, dtype=np.float32),
        np.arange(ny, dtype=np.float32),
        np.arange(nx, dtype=np.float32),
        indexing="ij",
    )
    x0, y0, z0 = 70.0, 70.0, 38.0
    z_sheet = z0 + 5.5 * np.sin((xx - x0) / 24.0) + 4.0 * np.cos((yy - y0) / 26.0)
    vol_f = np.full(shape_zyx, 26.0, dtype=np.float32)

    # Dark central tear across y in [y0 + 10 - hw, y0 + 10 + hw], x in crack_x_range
    # (intact bright flanks on x < 44 and x > 96 let wavefront wrap 360 degrees around!)
    in_tear = (
        (np.abs(yy - (y0 + 12.0)) <= crack_half_width_y)
        & (xx >= crack_x_range[0])
        & (xx <= crack_x_range[1])
    )
    amp = np.where(in_tear, 0.0, 175.0)
    vol_f += amp * np.exp(-0.5 * ((zz - z_sheet) / 1.9) ** 2)
    # Parallel adjacent wraps +/- 22 vox away (testing single-sheet lock!)
    vol_f += 140.0 * np.exp(-0.5 * ((zz - (z_sheet + 22.0)) / 1.9) ** 2)
    vol_f += 140.0 * np.exp(-0.5 * ((zz - (z_sheet - 22.0)) / 1.9) ** 2)

    vol = np.clip(np.round(vol_f), 1, 255).astype(np.uint8)
    seed_xyz = np.array([x0, y0 - 8.0, float(z0 + 5.5 * math.sin(0.0) + 4.0 * math.cos(-8.0 / 26.0))], dtype=np.float64)
    return vol, seed_xyz, z_sheet


def _make_bilayer_cylinder_volume(
    shape_zyx: tuple[int, int, int] = (72, 112, 112),
    *,
    radius_vox: float = 52.0,
    center_xy: tuple[float, float] = (8.0, 56.0),
    recto_offset_vox: float = 4.0,
    verso_offset_vox: float = -4.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Synthetic vertical curved bilayer papyrus sheet:
    - Recto ply at radius + recto_offset_vox: sharp circumferential fibers (varying in Z -> high E_recto & sharpness!)
    - Verso ply at radius + verso_offset_vox: weaker axial fibers (varying in theta -> negative E_recto!)
    """
    nz, ny, nx = shape_zyx
    zz, yy, xx = np.meshgrid(
        np.arange(nz, dtype=np.float32),
        np.arange(ny, dtype=np.float32),
        np.arange(nx, dtype=np.float32),
        indexing="ij",
    )
    cx, cy = float(center_xy[0]), float(center_xy[1])
    rr = np.hypot(xx - cx, yy - cy)
    th = np.arctan2(yy - cy, xx - cx)
    arc = radius_vox * th

    # Core papyrus body centered at radius_vox
    body = 145.0 * np.exp(-0.5 * ((rr - radius_vox) / 4.2) ** 2)
    # Sharp circumferential recto fibers (stripes running along theta => periodic along Z!)
    recto_fib = (45.0 * np.sin(2.0 * np.pi * zz / 4.5)) * np.exp(-0.5 * ((rr - (radius_vox + recto_offset_vox)) / 1.4) ** 2)
    # Milder axial verso fibers (stripes running along Z => periodic along arc!)
    verso_fib = (24.0 * np.sin(2.0 * np.pi * arc / 6.0)) * np.exp(-0.5 * ((rr - (radius_vox + verso_offset_vox)) / 1.6) ** 2)

    vol = np.clip(np.round(28.0 + body + recto_fib + verso_fib), 1, 255).astype(np.uint8)

    z_g = np.linspace(12.0, nz - 12.0, 29)
    th_g = np.linspace(-0.45, 0.45, 29)
    zg, thg = np.meshgrid(z_g, th_g, indexing="ij")
    pts = np.stack([cx + radius_vox * np.cos(thg), cy + radius_vox * np.sin(thg), zg], axis=-1)
    n_out = np.stack([np.cos(thg), np.sin(thg), np.zeros_like(thg)], axis=-1)
    return vol, pts, n_out


def test_wavefront_tear_routing_and_asymmetric_generations() -> None:
    """Wavefront growth routes 360 degrees around a dark central tear with >95% intact coverage and 0 jumps/flips."""
    vol, seed_xyz, _ = _make_cracked_curved_sheet()
    cfg = GrowConfig(
        voxel_um=8.64,
        generations=10,
        generations_u=11,
        generations_v=9,
        step_vox=4.0,
        search_half_um=32.0,
    )
    cfg.validate()
    assert cfg.resolved_gen_u == 11
    assert cfg.resolved_gen_v == 9

    res = grow_sheet_wavefront(seed_xyz, vol, np.zeros(3), cfg)
    d = res.diagnostics
    assert res.points_xyz.shape == (23, 19, 3)
    assert res.valid.mean() >= 0.95
    assert d["long_edges"] == 0
    assert d["flipped_triangles"] == 0
    assert d["n_high_conf"] > 0
    assert d["n_deferred_initial"] > 0, "Expected dark central tear cells to be deferred before bridging"
    assert d["n_tear_bridged"] > 0, "Expected biharmonic tear bridging on deferred pocket"

    # Verify accuracy across BOTH sides of the tear (including far side y > 87 beyond crack!)
    q = res.points_xyz
    v = res.valid
    z_gt = 38.0 + 5.5 * np.sin((q[..., 0] - 70.0) / 24.0) + 4.0 * np.cos((q[..., 1] - 70.0) / 26.0)
    err_all = np.abs(q[..., 2] - z_gt)[v]
    assert float(np.median(err_all)) < 0.9
    far_side = v & (q[..., 1] > 88.0)
    assert int(far_side.sum()) >= 20, "Wavefront must reach far side of the horizontal tear"
    assert float(np.median(np.abs(q[..., 2] - z_gt)[far_side])) < 1.2


def test_compact_tensor_frame_cache_memory_and_stats() -> None:
    """Verify TensorFrameField v2.0 defaults (max_cached_blocks=192, compact uint8/float16 storage) and fast skip."""
    cfg_def = TensorFrameConfig(voxel_um=8.64)
    assert cfg_def.max_cached_blocks >= 192
    assert cfg_def.compact_cache is True

    vol = np.full((64, 64, 64), 30, dtype=np.uint8)
    vol[30:35, :, :] = 200
    tf = TensorFrameField(
        vol,
        np.zeros(3),
        TensorFrameConfig(voxel_um=8.64, block_size=32, eager_max_voxels=1, compact_cache=True),
    )
    pts = np.array([[16.0, 16.0, 32.0], [18.0, 18.0, 32.0]], dtype=np.float64)
    q1 = tf.query_points(pts, need_sheetness=False, need_ct=True)
    q2 = tf.query_points(pts, need_sheetness=True, need_ct=True)
    assert float(np.max(np.abs(q1.sheetness))) == 0.0
    assert float(np.min(q2.sheetness)) > 5.0
    st = tf.cache_stats()
    assert st["blocks_cached"] >= 1
    assert st["cache_hits"] >= 1
    # Confirm compact cache dtypes (uint8 CT + float16 J6/sheetness)
    entry = next(iter(tf._block_cache.values()))
    j6_c, _j6s, _jds, _jorg, sh_c, _shs, _sds, _sorg, ct_c, _corg = entry
    assert ct_c.dtype == np.uint8
    assert j6_c.dtype == np.float16
    assert sh_c.dtype == np.float16


def test_bilayer_recto_autofocus_locks_onto_sharp_circumferential_ply() -> None:
    """CT-only bilayer autofocus shifts centerline onto the high-sharpness circumferential recto ply."""
    vol, pts, n_out = _make_bilayer_cylinder_volume(recto_offset_vox=4.0, verso_offset_vox=-4.0)
    voxel_um = 2.4
    acfg = AutoFocusConfig(
        voxel_um=voxel_um,
        delta_max_um=18.0,
        delta_step_um=2.4,
        min_sep_um=90.0,
        slab_half_um=16.0,
    )
    res = autofocus_recto_surface(pts, np.ones(pts.shape[:2], dtype=bool), n_out, vol, np.zeros(3), acfg)
    d = res.diagnostics

    # True recto ply sits at +4.0 vox = +9.6 um
    assert d["ply_bias_um"] > 4.0, f"Expected positive ply_bias_um toward +9.6um recto ply, got {d['ply_bias_um']}"
    assert d["offset_median_um"] > 4.0
    assert abs(d["offset_median_um"] - 9.6) <= 4.5
    assert d["sharpness_after"] > d["sharpness_before"]
    assert d["fiber_orient_after"] > d["fiber_orient_before"]
    assert d["has_bilayer_orientation"] is True
    # Strict cross-wrap non-bleed bound: |offset| + slab_half <= 0.45 * min_sep_um
    max_abs_off = float(np.max(np.abs(res.offsets_um)))
    slab_half = float(np.max(np.abs(res.slab_offsets_um)))
    assert max_abs_off + slab_half <= 0.45 * 90.0 + 1e-6


def test_subharmonic_positive_only_fix_unbiased_and_c99_parity() -> None:
    """Verify positive-only sub-harmonic fix removes negative-trough 1.5x bias AND matches C99 <= 1e-5."""
    assert is_native_core_available()
    # Construct periodic pulse train with period = 40 samples (sharp sheets + wide air gaps)
    # where R(d/2) is strongly negative around d = 55..65 (1.4-1.6 * period).
    k_len = 260
    t = np.arange(k_len, dtype=np.float32)
    pulse = np.zeros(k_len, dtype=np.float32)
    for center in range(20, k_len, 40):
        pulse += np.exp(-0.5 * ((t - center) / 4.5) ** 2).astype(np.float32)
    rng = np.random.default_rng(123)
    sig = np.broadcast_to(pulse[None, :], (64, k_len)).copy() + 0.08 * rng.normal(size=(64, k_len)).astype(np.float32)
    ib = np.ones((64, k_len), dtype=bool)

    c_c, l_c = bandpass_autocorr_pitch_f32(sig, ib, 18, 85, w_h2=0.5, w_h3=0.25, w_sub=0.55, use_native=True)
    c_np, l_np = bandpass_autocorr_pitch_f32(sig, ib, 18, 85, w_h2=0.5, w_h3=0.25, w_sub=0.55, use_native=False)

    assert float(np.max(np.abs(c_c - c_np))) <= 1e-5
    assert np.array_equal(l_c, l_np)
    # Must lock accurately onto true fundamental period 40 (NOT 1.5x = 60 or 2x = 80!)
    assert abs(float(np.median(l_c)) - 40.0) <= 1.0

    # Specifically verify negative R(d/2) does NOT artificially reduce cost at d=56..64 vs w_sub=0
    c_zero_sub, _ = bandpass_autocorr_pitch_f32(sig, ib, 18, 85, w_h2=0.5, w_h3=0.25, w_sub=0.0, use_native=True)
    # With positive-only penalty, cost(w_sub=0.55) >= cost(w_sub=0.0) EVERYWHERE (never rewards negative troughs!)
    assert float(np.min(c_c - c_zero_sub)) >= -1e-5


def test_reserved_region_fail_closed_v2_wavefront_and_autofocus() -> None:
    """Fail-closed reserved-region tests for wavefront grow & autofocus: PHerc1447, level-1, mismatched tensor_field."""

    class _FakePyramidClient:
        def __init__(self, z_l0: int = 19416) -> None:
            self.z_l0 = z_l0
            self.reads = 0

        def level_info(self, lvl: int):
            s = 1 << lvl
            return SimpleNamespace(
                shape=(self.z_l0 // s, 512, 512), chunks=(128, 128, 128), sharded=False, inner_chunks=None
            )

        def read_3d_box(self, *args, **kwargs):
            self.reads += 1
            raise AssertionError("Must NEVER read CT chunks when crop violates reserved region")

    gy, gx = np.meshgrid(np.linspace(150, 210, 8), np.linspace(150, 210, 8), indexing="ij")
    pts_l0 = np.stack([gx, gy, np.full_like(gx, 13400.0)], axis=-1)
    pts_l1 = np.stack([gx, gy, np.full_like(gx, 6700.0)], axis=-1)
    pts_low = np.stack([gx, gy, np.full_like(gx, 1000.0)], axis=-1)
    val = np.ones((8, 8), dtype=bool)

    # 1. PHerc1447/20261223111419 unregistered alternate rejected eagerly with 0 CT reads
    c_unreg = _FakePyramidClient()
    with pytest.raises(ReservedRegionError):
        grow_sheet_wavefront(
            [200.0, 200.0, 1000.0], c_unreg, cfg=GrowConfig(voxel_um=8.139, generations=3, step_vox=5.0),
            scroll="PHerc1447", volume_id="20261223111419", level=0,
        )
    with pytest.raises(ReservedRegionError):
        autofocus_recto_surface(
            pts_low, val, None, c_unreg, cfg=AutoFocusConfig(voxel_um=8.139),
            scroll="PHerc1447", volume_id="20261223111419", level=0,
        )
    assert c_unreg.reads == 0

    # 2. Level-1 reserved check on PHerc0211 (z_L1=6700 -> z_L0=13400 >= 12944)
    c_l1 = _FakePyramidClient()
    with pytest.raises(ReservedRegionError):
        grow_sheet_wavefront(
            [200.0, 200.0, 6700.0], c_l1, cfg=GrowConfig(voxel_um=18.724, generations=3, step_vox=5.0),
            scroll="PHerc0211", volume_id="20250821151803", level=1,
        )
    with pytest.raises(ReservedRegionError):
        autofocus_recto_surface(
            pts_l1, val, None, c_l1, cfg=AutoFocusConfig(voxel_um=18.724),
            scroll="PHerc0211", volume_id="20250821151803", level=1,
        )
    assert c_l1.reads == 0

    # 3. Pre-built unguarded or level-mismatched TensorFrameField MUST fail closed
    c_mis = _FakePyramidClient()
    tf_unguarded = TensorFrameField(c_mis, cfg=TensorFrameConfig(voxel_um=9.362))
    with pytest.raises(ReservedRegionError):
        grow_sheet_wavefront(
            [200.0, 200.0, 13400.0], c_mis, cfg=GrowConfig(voxel_um=9.362, generations=3, step_vox=5.0),
            scroll="PHerc0211", volume_id="20250821151803", level=0, tensor_field=tf_unguarded,
        )
    with pytest.raises(ReservedRegionError):
        autofocus_recto_surface(
            pts_l0, val, None, c_mis, cfg=AutoFocusConfig(voxel_um=9.362),
            scroll="PHerc0211", volume_id="20250821151803", level=0, tensor_field=tf_unguarded,
        )
    tf_guarded = TensorFrameField(
        c_mis, cfg=TensorFrameConfig(voxel_um=9.362),
        scroll="PHerc0211", volume_id="20250821151803", level=0,
    )
    with pytest.raises(ReservedRegionError):
        autofocus_recto_surface(
            pts_l1, val, None, c_mis, cfg=AutoFocusConfig(voxel_um=18.724),
            scroll="PHerc0211", volume_id="20250821151803", level=1, tensor_field=tf_guarded,
        )
    assert c_mis.reads == 0


def test_cli_v2_wavefront_grow_and_autofocus_and_standalone_import(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """End-to-end CLI tests for `grow --mode wavefront|cartesian`, `autofocus`, v3.0.0 version pin, and /tmp import."""
    assert RECTO_SNAP_VERSION == "6.0.0"

    # Build local Zarr v3 bilayer cylinder volume
    vol, pts_init, _ = _make_bilayer_cylinder_volume(recto_offset_vox=4.0, verso_offset_vox=-4.0)
    zarr_path = tmp_path / "bilayer.zarr"
    root = zarr.open_group(str(zarr_path), mode="w", zarr_format=3)
    arr = root.create_array("0", shape=vol.shape, chunks=(32, 64, 64), dtype="uint8")
    arr[:] = vol

    # 1. CLI grow --mode wavefront with rectangular generations
    seed = pts_init[pts_init.shape[0] // 2, pts_init.shape[1] // 2]
    out_wf = tmp_path / "grown_wf.tifxyz"
    rc_wf = cli_main(
        [
            "grow",
            "--ct", str(zarr_path),
            "--seed", str(seed[0]), str(seed[1]), str(seed[2]),
            "--mode", "wavefront",
            "--voxel-um", "2.4",
            "--generations-u", "4",
            "--generations-v", "3",
            "--step-vox", "3.0",
            "--out", str(out_wf),
        ]
    )
    assert rc_wf == 0
    rep_wf = json.loads(capsys.readouterr().out)
    assert rep_wf["mode"] == "wavefront"
    assert rep_wf["version"] == "2.0.0"
    assert rep_wf["shape_hw"] == [9, 7]
    assert rep_wf["sheet_jump_edges"] == 0
    assert (out_wf / "grow_report.json").is_file()

    # 2. CLI grow --mode cartesian backward compatibility
    out_cart = tmp_path / "grown_cart.tifxyz"
    rc_cart = cli_main(
        [
            "grow",
            "--ct", str(zarr_path),
            "--seed", str(seed[0]), str(seed[1]), str(seed[2]),
            "--mode", "cartesian",
            "--voxel-um", "2.4",
            "--generations", "3",
            "--step-vox", "3.0",
            "--out", str(out_cart),
        ]
    )
    assert rc_cart == 0
    rep_cart = json.loads(capsys.readouterr().out)
    assert rep_cart["mode"] == "ct_locked_front_march"
    assert rep_cart["version"] == "2.0.0"

    # 3. CLI autofocus end-to-end
    mesh_in = TifxyzMesh(
        x=pts_init[..., 0].astype(np.float32),
        y=pts_init[..., 1].astype(np.float32),
        z=pts_init[..., 2].astype(np.float32),
        mask=np.full(pts_init.shape[:2], 255, dtype=np.uint8),
        meta={"scale": [0.5, 0.5]},
    )
    in_mesh_dir = write_tifxyz(mesh_in, tmp_path / "in_mesh.tifxyz", overwrite=True)
    out_af = tmp_path / "focused.tifxyz"
    rc_af = cli_main(
        [
            "autofocus",
            "--mesh", str(in_mesh_dir),
            "--ct", str(zarr_path),
            "--voxel-um", "2.4",
            "--delta-max-um", "18.0",
            "--delta-step-um", "2.4",
            "--min-sep-um", "90.0",
            "--slab-half-um", "16.0",
            "--out", str(out_af),
        ]
    )
    assert rc_af == 0
    rep_af = json.loads(capsys.readouterr().out)
    assert rep_af["tool"] == "recto_snap_autofocus"
    assert rep_af["version"] == "2.0.0"
    assert abs(rep_af["diagnostics"]["ply_bias_um"]) > 4.0
    assert rep_af["diagnostics"]["sharpness_after"] > rep_af["diagnostics"]["sharpness_before"]
    assert rep_af["diagnostics"]["fiber_orient_after"] > rep_af["diagnostics"]["fiber_orient_before"]
    assert (out_af / "autofocus_report.json").is_file()
    rb_af = read_tifxyz(out_af)
    assert rb_af.shape == pts_init.shape[:2]
    # Regardless of mesh normal orientation sign, autofocus shifts radially outward toward the +4 vox recto ply!
    r_before = np.hypot(pts_init[..., 0] - 8.0, pts_init[..., 1] - 56.0)
    rb_xyz = rb_af.coords_xyz()
    r_after = np.hypot(rb_xyz[..., 0] - 8.0, rb_xyz[..., 1] - 56.0)
    assert float(np.median(r_after - r_before)) > 1.5

    # Non-overwrite guard on autofocus
    rc_dup = cli_main(
        [
            "autofocus",
            "--mesh", str(in_mesh_dir),
            "--ct", str(zarr_path),
            "--out", str(out_af),
        ]
    )
    assert rc_dup == EXIT_INPUT_ERROR

    # 4. Isolated /tmp PYTHONPATH import verifies v2.0 exports, native core, and zero `shared` imports
    env = dict(os.environ)
    env["PYTHONPATH"] = str(TRACK_ROOT)
    code = r"""
import sys
import recto_snap
assert "shared" not in sys.modules
assert recto_snap.is_native_core_available()
for sym in ("grow_sheet_wavefront", "autofocus_recto_surface", "AutoFocusConfig", "AutoFocusResult"):
    assert hasattr(recto_snap, sym), f"Missing {sym}"
print("V2_STANDALONE_OK")
"""
    proc = subprocess.run([sys.executable, "-c", code], cwd="/tmp", env=env, capture_output=True, text=True)
    assert proc.returncode == 0, f"stdout={proc.stdout}\nstderr={proc.stderr}"
    assert "V2_STANDALONE_OK" in proc.stdout


def test_exact_harmonic_inpaint_zero_origin_pull_and_convex_hull() -> None:
    """v2.0.1 regression: exact sparse harmonic inpainting has zero [0,0,0] pull even touching ~valid cells."""
    from recto_snap.wavefront_grow import _exact_harmonic_inpaint_coords

    h, w = 41, 41
    step = 14.0
    rr, cc = np.meshgrid(np.arange(h, dtype=np.float64), np.arange(w, dtype=np.float64), indexing="ij")
    pts = np.stack(
        [
            4000.0 + (cc - 20.0) * step,
            6000.0 + (rr - 20.0) * step + 18.0 * np.sin((cc - 20.0) / 8.0),
            17000.0 + 14.0 * np.cos((rr - 20.0) / 9.0),
        ],
        axis=-1,
    )
    valid = np.ones((h, w), dtype=bool)
    # Invalid border cutout initialized to [0, 0, 0] (the exact NTOY failure trigger!)
    valid[0:6, 12:30] = False
    pts[~valid] = 0.0

    # Large interior hole + hole touching ~valid border + 1-cell hole touching ~valid border, all at [0, 0, 0]
    hole = np.zeros((h, w), dtype=bool)
    hole[14:27, 14:27] = True
    hole[6:11, 15:25] = True
    hole[6, 13] = True
    hole &= valid
    pts[hole] = 0.0

    clean = valid & ~hole
    out = _exact_harmonic_inpaint_coords(pts, valid, hole)

    # 1. Exact discrete maximum principle: every inpainted vertex stays inside clean coordinate bounds (zero [0,0,0] pull!)
    for ax in range(3):
        c_min = float(pts[clean, ax].min())
        c_max = float(pts[clean, ax].max())
        assert float(out[hole, ax].min()) >= c_min - 1e-6
        assert float(out[hole, ax].max()) <= c_max + 1e-6

    # 2. Exact 4-neighbor masked graph Laplacian residual == 0
    hi, hj = np.nonzero(hole)
    max_res = 0.0
    for r, c in zip(hi, hj):
        acc = np.zeros(3, dtype=np.float64)
        deg = 0
        for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
            rr_n, cc_n = int(r) + dr, int(c) + dc
            if 0 <= rr_n < h and 0 <= cc_n < w and valid[rr_n, cc_n]:
                acc += out[rr_n, cc_n]
                deg += 1
        assert deg > 0
        res_v = float(np.linalg.norm(deg * out[r, c] - acc))
        max_res = max(max_res, res_v)
    assert max_res < 1e-8

    # 3. Zero long edges (> 2.0 * step)
    eh = np.linalg.norm(out[:, 1:] - out[:, :-1], axis=-1)[valid[:, :-1] & valid[:, 1:]]
    ev = np.linalg.norm(out[1:, :] - out[:-1, :], axis=-1)[valid[:-1, :] & valid[1:, :]]
    assert int(np.sum(eh > 2.0 * step)) == 0
    assert int(np.sum(ev > 2.0 * step)) == 0


def test_autofocus_tightly_curved_mesh_zero_flips_and_zero_long_edges() -> None:
    """v2.0.1 regression: autofocus focal-box + post-shift damping guard guarantees 0 flips & 0 long edges."""
    from recto_snap.normal_field import compute_smooth_normals

    nz, ny, nx = 64, 96, 96
    zz, yy, xx = np.meshgrid(
        np.arange(nz, dtype=np.float32),
        np.arange(ny, dtype=np.float32),
        np.arange(nx, dtype=np.float32),
        indexing="ij",
    )
    cx, cy = 48.0, 48.0
    r_cyl = 16.0  # Very tight radius of curvature (16 vox)!
    rr = np.hypot(xx - cx, yy - cy)
    th = np.arctan2(yy - cy, xx - cx)

    # Strong inward sharp ridge at radius - 5 vox AND outward ridge at radius + 5 vox alternating in Z
    # to tempt aggressive non-uniform normal displacement near the focal caustic!
    body = 140.0 * np.exp(-0.5 * ((rr - r_cyl) / 4.5) ** 2)
    inward_bait = (65.0 * np.sin(2.0 * np.pi * zz / 3.5)) * np.exp(-0.5 * ((rr - (r_cyl - 5.0)) / 1.2) ** 2)
    outward_bait = (55.0 * np.sin(2.0 * np.pi * zz / 3.5)) * np.exp(-0.5 * ((rr - (r_cyl + 5.0)) / 1.2) ** 2)
    mix = (np.sin(2.0 * th) > 0.0).astype(np.float32)
    vol = np.clip(np.round(25.0 + body + mix * inward_bait + (1.0 - mix) * outward_bait), 1, 255).astype(np.uint8)

    z_g = np.linspace(12.0, nz - 12.0, 21)
    th_g = np.linspace(-1.4, 1.4, 25)  # ~160 deg tightly curved arc!
    zg, thg = np.meshgrid(z_g, th_g, indexing="ij")
    # Small radial wrinkle near the tight curve to stress-test quad orientation
    r_loc = r_cyl + 1.2 * np.sin(4.0 * thg) * np.cos(0.25 * (zg - 32.0))
    pts = np.stack([cx + r_loc * np.cos(thg), cy + r_loc * np.sin(thg), zg], axis=-1)
    valid = np.ones(pts.shape[:2], dtype=bool)
    n_in = compute_smooth_normals(pts, valid, sigma_cells=2.0)

    def _count_flips(p: np.ndarray, v: np.ndarray) -> int:
        pf = p.astype(np.float32).astype(np.float64)
        nm = compute_smooth_normals(pf, v, sigma_cells=2.0)
        qv = v[:-1, :-1] & v[1:, :-1] & v[:-1, 1:] & v[1:, 1:]
        ii, jj = np.nonzero(qv)
        nq = nm[ii, jj]
        t0 = np.cross(pf[ii + 1, jj] - pf[ii, jj], pf[ii, jj + 1] - pf[ii, jj])
        t1 = np.cross(pf[ii, jj + 1] - pf[ii + 1, jj + 1], pf[ii + 1, jj] - pf[ii + 1, jj + 1])
        return int((np.einsum("ij,ij->i", t0, nq) <= 0.0).sum() + (np.einsum("ij,ij->i", t1, nq) <= 0.0).sum())

    assert _count_flips(pts, valid) == 0

    acfg = AutoFocusConfig(voxel_um=2.4, delta_max_um=20.0, delta_step_um=2.4, slab_half_um=16.0)
    res = autofocus_recto_surface(pts, valid, n_in, vol, np.zeros(3), acfg)

    assert _count_flips(res.points_recto_xyz, res.valid) == 0
    assert res.diagnostics["post_autofocus_flips"] == 0
    assert res.diagnostics["post_autofocus_long_edges"] == 0
    # Verify offsets_um matches actual 3D shift magnitude
    actual_shift_um = np.linalg.norm(res.points_recto_xyz - pts, axis=-1)[res.valid] * 2.4
    assert float(np.max(np.abs(actual_shift_um - np.abs(res.offsets_um[res.valid])))) <= 1e-5
