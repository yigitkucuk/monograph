"""Unit, synthetic multi-slab stitching, Nyquist guard, shared-gauge book-peel, 2x crease stress,
fail-closed full-Z reserved-region, and zero-shared-import tests for ScrollFoliate v4.0."""

from __future__ import annotations

import ast
import math
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

TRACK_ROOT = Path(__file__).resolve().parents[1]
if str(TRACK_ROOT) not in sys.path:
    sys.path.insert(0, str(TRACK_ROOT))

from recto_snap._standalone_io import ReservedRegionError  # noqa: E402
from recto_snap.atlas import AtlasConfig, ScrollAtlas  # noqa: E402
from recto_snap.multiscale_refine import (  # noqa: E402
    MultiscaleRefineConfig,
    map_coords_fine_to_coarse,
    refine_surface_coarse_to_fine,
)
from recto_snap.slab_phase import (  # noqa: E402
    SlabPhaseConfig,
    compute_surface_area_cm2,
    extract_shared_gauge_book_peel,
    extract_slabbed_multiscroll_wraps,
    resolve_nyquist_level_and_stride,
    solve_slabbed_winding_phase_3d,
)


def _make_tall_multiwrap_scroll(
    shape_zyx: tuple[int, int, int] = (72, 64, 96),
    *,
    pitch_vox: float = 10.0,
    sheet_sigma_vox: float = 1.65,
    waviness_amp: float = 1.4,
) -> tuple[np.ndarray, np.ndarray]:
    """Synthetic tall gently curved multi-wrap papyrus volume with known ground-truth phase W_true(z, y, x).

    Wraps run perpendicular to X with mild Y/Z undulation, spaced by `pitch_vox` voxels.
    Returns `(vol_u8, w_true_zyx)`.
    """
    nz, ny, nx = shape_zyx
    zz, yy, xx = np.meshgrid(
        np.arange(nz, dtype=np.float64),
        np.arange(ny, dtype=np.float64),
        np.arange(nx, dtype=np.float64),
        indexing="ij",
    )
    x_shift = waviness_amp * np.sin(2.0 * np.pi * yy / max(ny, 1)) + 0.8 * np.cos(2.0 * np.pi * zz / max(nz, 1))
    u = xx - x_shift
    w_true = (u - 12.0) / float(pitch_vox)

    # Periodic bright papyrus sheets at integer W_true = 0, 1, 2, ..., 7
    vol_f = np.full(shape_zyx, 22.0, dtype=np.float64)
    n_sheets = int(math.ceil((nx + 8.0) / pitch_vox))
    for k in range(-1, n_sheets + 1):
        center_x = 12.0 + float(k) * pitch_vox + x_shift
        vol_f += 185.0 * np.exp(-0.5 * ((xx - center_x) / sheet_sigma_vox) ** 2)

    vol_u8 = np.clip(np.rint(vol_f), 1, 255).astype(np.uint8)
    return vol_u8, w_true


def test_tall_two_slab_overlapping_stitching_and_flipped_sign() -> None:
    """(a) 2-slab overlapping stitching achieves |W_stitched - W_true| < 0.08, 0 seam jump, handles flipped sign."""
    vol, w_true = _make_tall_multiwrap_scroll(shape_zyx=(72, 48, 84), pitch_vox=10.0, sheet_sigma_vox=1.55)
    # Force exactly 2 overlapping axial Z-slabs (overlap >= 30%) AND inject a deliberate sign flip on slab 1!
    cfg = SlabPhaseConfig(
        voxel_um=10.0,
        min_wrap_pitch_um=100.0,  # nyquist_limit = 45.0 um; pde_vox = 10.0 um strictly Nyquist-safe!
        nyquist_ratio=0.45,
        target_pde_um=10.0,
        pde_stride=1,
        slab_overlap_frac=0.35,
        slab_z_voxels=46,         # 72 -> 2 overlapping slabs [0, 46) and [26, 72), overlap=20 slices (43%)!
        max_slab_voxels=250_000,
        adaptive_m0=True,
        max_iters=300,
        tol=1e-4,
        use_native=True,
    )

    flipped_calls: list[int] = []

    def _inject_slab1_sign_flip(s_idx: int, grid_idx: tuple[int, int, int], w_k: np.ndarray, n_k: np.ndarray):
        if s_idx == 1:
            flipped_calls.append(s_idx)
            # Flip BOTH W_k and normals_k AND add an arbitrary constant phase offset (+7.25)
            return (-w_k + np.float32(7.25)), (-n_k)
        return w_k, n_k

    res = solve_slabbed_winding_phase_3d(vol, cfg=cfg, origin_xyz=np.zeros(3), _slab_hook=_inject_slab1_sign_flip)
    d = res.diagnostics

    assert d["n_slabs"] == 2, f"Expected 2 overlapping axial slabs, got {d['n_slabs']}"
    assert flipped_calls == [1], "Sign-flip hook must have fired on slab 1"
    assert res.slabs[1].sign_applied == pytest.approx(-1.0), "Stitcher must detect and undo flipped sign on slab 1!"
    assert d["n_slabs_sign_flipped"] == 1
    assert d["nyquist_satisfied"] is True
    assert res.winding_phase.shape == vol.shape

    # Compare stitched W against ground-truth integer wrap index W_true on interior sheet centerlines
    # (mass-metric W is constant across air gaps and steps by +1.0 across each sheet, so sheet centerlines
    # carry the exact integer wrap coordinates W_true = k, independent of air-gap staircase profile!)
    dist_to_center = np.abs(w_true - np.rint(w_true))
    interior = (
        (np.arange(vol.shape[0])[:, None, None] >= 6)
        & (np.arange(vol.shape[0])[:, None, None] < vol.shape[0] - 6)
        & (np.arange(vol.shape[1])[None, :, None] >= 6)
        & (np.arange(vol.shape[1])[None, :, None] < vol.shape[1] - 6)
        & (np.arange(vol.shape[2])[None, None, :] >= 18)
        & (np.arange(vol.shape[2])[None, None, :] < vol.shape[2] - 18)
        & (dist_to_center <= 0.08)
    )
    w_s = res.winding_phase[interior].astype(np.float64)
    w_t = w_true[interior].astype(np.float64)
    # Match global orientation of slab 0 (+1 or -1) + single constant offset across BOTH slabs
    err_p = np.abs((w_s - np.median(w_s - w_t)) - w_t)
    err_m = np.abs((-w_s - np.median(-w_s - w_t)) - w_t)
    if float(np.median(err_m)) < float(np.median(err_p)):
        sgn_g = -1.0
        err_all = err_m
    else:
        sgn_g = 1.0
        err_all = err_p

    med_err = float(np.median(err_all))
    assert med_err < 0.08, f"Expected |W_stitched - W_true| median < 0.08 across 2 slabs, got {med_err:.4f}"
    assert d["seam_median_err_max"] < 0.06, f"Expected clean overlap seam residual < 0.06, got {d['seam_median_err_max']:.4f}"

    # Verify ZERO seam discontinuity along Z across the entire overlap zone [26, 46)
    dz_abs = np.abs(np.diff(res.winding_phase[:, 12:-12, 20:-20], axis=0))
    seam_max_jump = float(np.percentile(dz_abs[24:48], 99))
    interior_step = float(np.percentile(dz_abs[8:22], 99))
    assert seam_max_jump < max(0.08, 2.5 * interior_step), (
        f"Seam Z-discontinuity detected: seam_p99={seam_max_jump:.4f} vs interior_p99={interior_step:.4f}"
    )

    # Verify fast sample_W and sample_grad_W on arbitrary continuous xyz query points
    pts_q = np.array([[42.0, 24.0, 20.0], [42.0, 24.0, 36.0], [52.0, 24.0, 52.0]], dtype=np.float64)
    w_q, ok_q = res.sample_W(pts_q)
    g_q, ok_g = res.sample_grad_W(pts_q)
    assert ok_q.all() and ok_g.all()
    assert abs(abs(float(w_q[2] - w_q[0])) - 1.0) < 0.15, f"Expected 1-wrap jump over +10 x vox, got {w_q[2]-w_q[0]:.3f}"
    # On sheet centers (thickness ~4.4 vox inside 10-vox pitch), mass-metric |dW/dx| ~ 1/thickness ~ 0.22 wraps/vox
    # and strongly dominates transverse gradient components (dW/dy, dW/dz)
    assert 0.12 <= float(np.median(np.abs(g_q[:, 0]))) <= 0.45
    assert float(np.median(np.abs(g_q[:, 0]))) > 3.0 * float(np.median(np.hypot(g_q[:, 1], g_q[:, 2])))
    assert sgn_g in (-1.0, 1.0)


def test_nyquist_guard_and_shared_gauge_five_wrap_book_peel() -> None:
    """(b) Nyquist guard rejects aliasing (L4 st=3 = 115.2 um) & shared-gauge 5-wrap book-peel gives x=j=f=jac=0."""
    # 1. Nyquist Phase-Lock Condition guard on mock Zarr pyramid (PHercParis4 2.4 um L0 -> L4=38.4 um)
    class _MockPyramid:
        def available_levels(self):
            return ["0", "1", "2", "3", "4", "5"]

        def level_info(self, lvl):
            s = 1 << int(lvl)
            return SimpleNamespace(shape=(2048 // s, 2048 // s, 2048 // s), chunks=(64, 64, 64), sharded=False, inner_chunks=None, dtype=np.dtype(np.uint8))

        def read_3d_box(self, *args, **kwargs):
            raise AssertionError("Nyquist check must run before any read_3d_box!")

    mock_p4 = _MockPyramid()
    # Explicit L4 st=3 (115.2 um/vox) MUST fail Nyquist when min_wrap_pitch_um=82.6 (limit=37.17 um)!
    with pytest.raises(ValueError, match="Nyquist"):
        resolve_nyquist_level_and_stride(
            mock_p4,
            SlabPhaseConfig(voxel_um=9.60, min_wrap_pitch_um=82.6, pde_level=4, pde_stride=3, enforce_nyquist=True),
            caller_level=2,
        )
    # Auto-selection on PHercParis4 (L2 = 9.60 um, min_wrap_pitch = 76 um -> limit = 34.2 um) picks Nyquist-safe <= 28.8 um!
    lv_auto, st_auto, um_lv, um_pde = resolve_nyquist_level_and_stride(
        mock_p4,
        SlabPhaseConfig(voxel_um=9.60, min_wrap_pitch_um=76.0, nyquist_ratio=0.45, target_pde_um=28.8),
        caller_level=2,
    )
    assert um_pde <= 0.45 * 76.0 + 1e-6, f"Auto-selected pde_vox_um={um_pde} violated Nyquist!"
    assert lv_auto in (2, 3) and st_auto >= 1

    # 2. Shared-gauge 5-wrap book-peel (k = -2, -1, 0, +1, +2) on synthetic 8-wrap curved scroll!
    vol, _ = _make_tall_multiwrap_scroll(shape_zyx=(64, 64, 112), pitch_vox=12.0, sheet_sigma_vox=1.8, waviness_amp=1.8)
    scfg = SlabPhaseConfig(
        voxel_um=9.60,
        min_wrap_pitch_um=115.2,  # 12 vox * 9.6 um -> Nyquist limit 51.8 um
        target_pde_um=19.2,
        pde_stride=2,
        slab_overlap_frac=0.35,
        slab_z_voxels=24,         # 32 PDE slices -> 2 overlapping axial Z-slabs!
        max_slab_voxels=120_000,
        adaptive_m0=True,
        max_iters=250,
        tol=2e-4,
    )
    # Base sheet on middle wrap (k=0 -> x = 12 + 4*12 = 60 + x_shift)
    zg, yg = np.meshgrid(np.linspace(14.0, 50.0, 15), np.linspace(14.0, 50.0, 15), indexing="ij")
    x0 = 60.0 + 1.8 * np.sin(2.0 * np.pi * yg / 64.0) + 0.8 * np.cos(2.0 * np.pi * zg / 64.0)
    base_pts = np.stack([x0, yg, zg], axis=-1)
    base_val = np.ones((15, 15), dtype=bool)

    res = extract_shared_gauge_book_peel(
        None,
        vol,
        origin_xyz=np.zeros(3),
        base_points_xyz=base_pts,
        base_valid=base_val,
        slab_cfg=scfg,
        wrap_offsets=(-2, -1, 0, 1, 2),
        level=0,
        voxel_um=9.60,
        min_layer_separation_um=40.0,
        max_hop_um=240.0,
        centerline_lock_um=28.0,
    )
    d = res.diagnostics
    assert len(res.layers_xyz) == 5
    assert len(res.air_control_xyz) == 4
    assert res.wrap_offsets == [-2, -1, 0, 1, 2]
    assert res.air_control_depths == [-1.5, -0.5, 0.5, 1.5]
    assert d["crossings"] == 0, f"Expected x=0 on shared-gauge 5-wrap book-peel, got {d['crossings']}"
    assert d["total_long_edges"] == 0, f"Expected j=0, got {d['total_long_edges']}"
    assert d["total_flipped_triangles"] == 0, f"Expected f=0, got {d['total_flipped_triangles']}"
    assert d["total_jacobian_flips"] == 0, f"Expected jac=0, got {d['total_jacobian_flips']}"
    assert d["min_sep_um"] is not None and d["min_sep_um"] > 35.0, f"Expected min_sep_um > 35, got {d['min_sep_um']}"
    assert res.total_area_cm2 > 0.0
    # Verify ALL 5 wraps sit on bright paper (> 140 CT) while ALL 4 mid-gap air controls sit in dark air (< 60 CT)!
    assert min(d["per_layer_ct_mean"]) > 140.0, f"Paper wrap CT too low: {d['per_layer_ct_mean']}"
    from scipy import ndimage
    for a_pts, a_val in zip(res.air_control_xyz, res.air_control_valids):
        ap = a_pts[a_val]
        air_ct = ndimage.map_coordinates(vol, [ap[:, 2], ap[:, 1], ap[:, 0]], order=1, mode="nearest", prefilter=False)
        assert float(np.mean(air_ct)) < 65.0, f"Mid-gap air control landed on paper (CT={float(np.mean(air_ct)):.1f})!"

    # 3. Also smoke-test 0-click multi-slab wrap extraction on the same tall synthetic scroll
    ms_res = extract_slabbed_multiscroll_wraps(
        vol,
        crop_lo_xyz=[0, 0, 0],
        crop_hi_xyz=[vol.shape[2], vol.shape[1], vol.shape[0]],
        n_wraps=6,
        grid_hw=(14, 14),
        slab_cfg=scfg,
        origin_xyz=np.zeros(3),
        level=0,
        voxel_um=9.60,
        min_layer_separation_um=40.0,
    )
    assert ms_res.diagnostics["crossings"] == 0
    assert ms_res.diagnostics["total_long_edges"] == 0
    assert ms_res.diagnostics["total_flipped_triangles"] == 0
    assert ms_res.diagnostics["total_jacobian_flips"] == 0
    assert ms_res.diagnostics["ink_detection_performed"] is False
    assert ms_res.total_area_cm2 > 0.0


def test_multiscale_refine_2x_curved_crease_stress_zero_defects() -> None:
    """(c) 2x upsampled curved crease with stretched edges near 2.0*step_nom still certifies j=0, f=0, jac=0."""
    nz, ny, nx = 112, 160, 160
    zz, yy, xx = np.meshgrid(
        np.arange(nz, dtype=np.float32),
        np.arange(ny, dtype=np.float32),
        np.arange(nx, dtype=np.float32),
        indexing="ij",
    )
    # Sharp S-shaped curved crease with adjacent wraps +/- 24 L1 vox
    x_mid = 76.0 + 10.0 * np.tanh((yy - 80.0) / 10.0) + 2.5 * np.cos((zz - 56.0) / 14.0)
    body = 160.0 * np.exp(-0.5 * ((xx - x_mid) / 2.6) ** 2)
    fib = 42.0 * np.sin(2.0 * np.pi * zz / 4.5) * np.exp(-0.5 * ((xx - (x_mid + 1.8)) / 1.1) ** 2)
    adj_p = 135.0 * np.exp(-0.5 * ((xx - (x_mid + 24.0)) / 2.5) ** 2)
    adj_m = 135.0 * np.exp(-0.5 * ((xx - (x_mid - 24.0)) / 2.5) ** 2)
    vol_l1 = np.clip(np.rint(22.0 + body + fib + adj_p + adj_m), 1, 255).astype(np.uint8)

    # Construct a coarse grid whose median edge is ~1.05x nominal step AND whose crease edges hit 1.97x nominal step
    # (exact stress mechanism that caused NTOY j=118 in v3.0!)
    zg_v = np.linspace(18.0, 94.0, 19)
    # Non-uniform Y spacing creating stretched crease edges ~1.95x nominal near y=80
    u_lin = np.linspace(-1.0, 1.0, 19)
    yg_v = 80.0 + 54.0 * (0.72 * u_lin + 0.28 * np.tanh(3.2 * u_lin) / math.tanh(3.2))
    zg, yg = np.meshgrid(zg_v, yg_v, indexing="ij")
    x_init = 76.0 + 10.0 * np.tanh((yg - 80.0) / 10.0) + 2.5 * np.cos((zg - 56.0) / 14.0) - 3.5
    pts_l1_init = np.stack([x_init, yg, zg], axis=-1)
    pts_l2 = map_coords_fine_to_coarse(pts_l1_init, 2.0, align_centers=True)
    valid = np.ones(pts_l2.shape[:2], dtype=bool)
    # Also inject a small tear hole right next to the crease!
    valid[8:11, 8:10] = False

    # Nominal L1 fine step after 2x upsampling
    nom_fine_step_vox = float(np.median(np.linalg.norm(pts_l1_init[1:] - pts_l1_init[:-1], axis=-1))) / 2.0
    cfg = MultiscaleRefineConfig(
        coarse_level=2,
        fine_level=1,
        coarse_voxel_um=9.60,
        fine_voxel_um=4.80,
        upsample_factor=2,
        nominal_step_um=nom_fine_step_vox * 4.80,
        fiber_frame_mode="auto",
        reach_um=36.0,
        autofocus_delta_max_um=20.0,
        min_sep_um=100.0,
    )
    res = refine_surface_coarse_to_fine(pts_l2, valid, vol_l1, cfg=cfg)
    d = res.diagnostics

    assert res.points_refined_xyz.shape == (37, 37, 3)
    assert d["long_edges"] == 0, f"Expected j=0 on 2x crease stress test, got {d['long_edges']}"
    assert d["flipped_triangles"] == 0, f"Expected f=0, got {d['flipped_triangles']}"
    assert d["jacobian_flips"] == 0, f"Expected jac=0, got {d['jacobian_flips']}"

    # Independently audit float32 edge lengths against BOTH nominal step AND post-refine step!
    qf = res.points_refined_xyz.astype(np.float32).astype(np.float64)
    vf = res.valid
    eh = np.linalg.norm(qf[:, 1:] - qf[:, :-1], axis=-1)[vf[:, 1:] & vf[:, :-1]]
    ev = np.linalg.norm(qf[1:, :] - qf[:-1, :], axis=-1)[vf[1:, :] & vf[:-1, :]]
    edges = np.concatenate([eh, ev])
    assert int(np.sum(edges > 2.0 * nom_fine_step_vox)) == 0, (
        f"Edges exceeded 2.0 * nominal_step ({2.0 * nom_fine_step_vox:.2f}): max={edges.max():.2f}"
    )


def test_fail_closed_full_stitched_z_span_reserved_and_zero_shared_imports() -> None:
    """(d) Fail-closed L0-scaled reserved guard across full stitched slab Z-span (0 CT reads) + 0 shared imports."""

    class _ZeroReadMultiLevelClient:
        def __init__(self, z_l0: int = 19416) -> None:
            self.z_l0 = z_l0
            self.reads = 0

        def available_levels(self):
            return ["0", "1", "2", "3"]

        def level_info(self, lvl: int | str = 0):
            s = 1 << int(lvl)
            return SimpleNamespace(
                shape=(self.z_l0 // s, 1024 // s, 1024 // s),
                chunks=(64, 64, 64),
                inner_chunks=None,
                sharded=False,
                dtype=np.dtype(np.uint8),
            )

        def read_3d_box(self, *args, **kwargs):
            self.reads += 1
            raise AssertionError("MUST NEVER read a single CT chunk when full stitched Z-span touches reserved region!")

    c = _ZeroReadMultiLevelClient(z_l0=19416)
    # PHerc0211/20250821151803 reserved starts at z_L0 = 12944 (z_L1 = 6472, z_L2 = 3236).
    # Tall multi-slab crop starts WELL inside allowed z (z_L0 = 10000) so slab 0 would be allowed,
    # while upper slab reaches z_L0 = 13500 > 12944 -> MUST fail closed BEFORE reading slab 0!
    with pytest.raises(ReservedRegionError):
        solve_slabbed_winding_phase_3d(
            c,
            cfg=SlabPhaseConfig(voxel_um=9.362, min_wrap_pitch_um=84.0, slab_z_voxels=32),
            crop_lo_xyz=[128, 128, 10000],
            crop_hi_xyz=[384, 384, 13500],
            level=0,
            scroll="PHerc0211",
            volume_id="20250821151803",
        )

    # Same check when called at L2 (`z_L2 = [2500, 3400)` -> `z_L0 = [10000, 13600)` > 12944!)
    with pytest.raises(ReservedRegionError):
        solve_slabbed_winding_phase_3d(
            c,
            cfg=SlabPhaseConfig(voxel_um=37.448, min_wrap_pitch_um=84.0, enforce_nyquist=False),
            crop_lo_xyz=[32, 32, 2500],
            crop_hi_xyz=[96, 96, 3400],
            level=2,
            scroll="PHerc0211",
            volume_id="20250821151803",
        )

    # Unregistered alternate volume on PHerc1447 fails closed even on low safe z
    with pytest.raises(ReservedRegionError):
        extract_slabbed_multiscroll_wraps(
            c,
            crop_lo_xyz=[128, 128, 1000],
            crop_hi_xyz=[384, 384, 2000],
            n_wraps=12,
            level=0,
            voxel_um=8.139,
            scroll="PHerc1447",
            volume_id="20261223111419",
        )

    # Missing volume_id on eligible scroll PHerc0358 fails closed
    with pytest.raises(ReservedRegionError):
        solve_slabbed_winding_phase_3d(
            c,
            cfg=SlabPhaseConfig(voxel_um=9.362, min_wrap_pitch_um=84.0),
            crop_lo_xyz=[128, 128, 1000],
            crop_hi_xyz=[384, 384, 2000],
            level=0,
            scroll="PHerc0358",
            volume_id=None,
        )

    assert c.reads == 0, f"Expected ZERO CT reads across all fail-closed tests, got {c.reads}"

    # Verify ZERO `shared` imports in all v4 owned modules & this test file
    checked_files = [
        TRACK_ROOT / "recto_snap" / "slab_phase.py",
        TRACK_ROOT / "recto_snap" / "atlas.py",
        TRACK_ROOT / "recto_snap" / "multiscale_refine.py",
        Path(__file__),
    ]
    for path in checked_files:
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert alias.name != "shared" and not alias.name.startswith("shared."), (
                        f"Forbidden `shared` import in {path}: {alias.name}"
                    )
            elif isinstance(node, ast.ImportFrom):
                mod = node.module or ""
                assert mod != "shared" and not mod.startswith("shared."), (
                    f"Forbidden `shared` import in {path}: from {mod}"
                )

    # Isolated import check from /tmp ensuring zero `shared` module load
    env = dict(os.environ)
    env["PYTHONPATH"] = str(TRACK_ROOT)
    code = r"""
import sys
import recto_snap.slab_phase as sp
import recto_snap.atlas as atl
import recto_snap.multiscale_refine as mr
assert "shared" not in sys.modules
for sym in (
    "SlabPhaseConfig",
    "SlabPhaseResult",
    "solve_slabbed_winding_phase_3d",
    "extract_slabbed_multiscroll_wraps",
    "extract_shared_gauge_book_peel",
    "extract_phase_locked_passage",
):
    assert hasattr(sp, sym), f"Missing {sym}"
print("V4_SLAB_ATLAS_ISOLATED_OK")
"""
    proc = subprocess.run([sys.executable, "-c", code], cwd="/tmp", env=env, capture_output=True, text=True)
    assert proc.returncode == 0, f"stdout={proc.stdout}\nstderr={proc.stderr}"
    assert "V4_SLAB_ATLAS_ISOLATED_OK" in proc.stdout
