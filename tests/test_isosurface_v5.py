"""Unit, synthetic 540-deg spiral + accordion-fold 5-wrap stack, streaming multi-slab,
VC3D tifxyz + refine_surface_coarse_to_fine compatibility, fail-closed full-Z reserved-region,
and zero-shared-import tests for ScrollFoliate v5.0 (`recto_snap.isosurface`)."""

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
from scipy import ndimage
from scipy.spatial import cKDTree

TRACK_ROOT = Path(__file__).resolve().parents[1]
if str(TRACK_ROOT) not in sys.path:
    sys.path.insert(0, str(TRACK_ROOT))

from recto_snap._standalone_io import ReservedRegionError, read_tifxyz, write_tifxyz  # noqa: E402
from recto_snap.isosurface import (  # noqa: E402
    IsoSurfaceConfig,
    extract_multiwrap_isosurface_stack,
    extract_phase_isosurface_grid,
    extract_slabbed_multiscroll_isosurfaces,
)
from recto_snap.multiscale_refine import MultiscaleRefineConfig, refine_surface_coarse_to_fine  # noqa: E402
from recto_snap.slab_phase import (  # noqa: E402
    SlabPhaseConfig,
    detect_spiral_chirality,
    solve_slabbed_winding_phase_3d,
    stream_slabbed_winding_phase_z,
)


def _make_540_spiral_accordion_scroll(
    shape_zyx: tuple[int, int, int] = (32, 136, 136),
    *,
    pitch_vox: float = 9.0,
    sheet_sigma_vox: float = 1.45,
    accordion_amp_vox: float = 3.2,
    accordion_angle_rad: float = 0.85,
    accordion_width_rad: float = 0.16,
) -> tuple[np.ndarray, tuple[float, float], float]:
    """Synthetic 5+-wrap Archimedean spiral with a sharp localized accordion fold.

    Every physical sheet satisfies `(r - bump(theta) - r_base) / pitch_vox - theta / (2*pi) in Z`,
    winding continuously past 360 deg, 540 deg (>1.5 turns), ..., 1800+ deg with a sharp
    accordion dent at `accordion_angle_rad` and mild axial Z-undulation.
    """
    nz, ny, nx = shape_zyx
    cx, cy = 0.5 * (nx - 1), 0.5 * (ny - 1)
    r_base = 13.0
    zz, yy, xx = np.meshgrid(
        np.arange(nz, dtype=np.float64),
        np.arange(ny, dtype=np.float64),
        np.arange(nx, dtype=np.float64),
        indexing="ij",
    )
    dx = xx - cx
    dy = yy - cy
    rr = np.hypot(dx, dy)
    th = np.arctan2(dy, dx)
    dth = np.arctan2(np.sin(th - accordion_angle_rad), np.cos(th - accordion_angle_rad))
    bump = accordion_amp_vox * np.exp(-0.5 * (dth / accordion_width_rad) ** 2) + 0.6 * np.sin(
        2.0 * np.pi * zz / max(nz, 1)
    )
    r_eff = rr - bump

    phase_true = (r_eff - r_base) / float(pitch_vox) - th / (2.0 * math.pi)
    frac = phase_true - np.rint(phase_true)
    dist_vox = np.abs(frac) * float(pitch_vox)
    in_scroll = (r_eff >= 10.5) & (r_eff <= (min(cx, cy) - 5.5))
    vol_f = 20.0 + np.where(in_scroll, 195.0 * np.exp(-0.5 * (dist_vox / sheet_sigma_vox) ** 2), 0.0)
    vol_u8 = np.clip(np.rint(vol_f), 1, 255).astype(np.uint8)
    return vol_u8, (cx, cy), r_base


def _sample_540_true_spiral_points(
    cx: float,
    cy: float,
    r_base: float,
    pitch_vox: float,
    z_vals: np.ndarray,
    nz: int,
    *,
    wrap_k: int = 2,
    theta_start: float = 0.0,
    theta_end: float = 3.0 * math.pi,  # 540 degrees (>1.5 full turns!)
    accordion_amp_vox: float = 3.2,
    accordion_angle_rad: float = 0.85,
    accordion_width_rad: float = 0.16,
    n_theta: int = 320,
) -> np.ndarray:
    """Exact ground-truth 3D surface points along a 540-deg (>1.5-turn) spiral + accordion sheet."""
    thetas = np.linspace(theta_start, theta_end, n_theta, dtype=np.float64)
    pts = np.empty((z_vals.size, n_theta, 3), dtype=np.float64)
    dth = np.arctan2(np.sin(thetas - accordion_angle_rad), np.cos(thetas - accordion_angle_rad))
    bump_th = accordion_amp_vox * np.exp(-0.5 * (dth / accordion_width_rad) ** 2)
    for i, zv in enumerate(z_vals.tolist()):
        bump = bump_th + 0.6 * math.sin(2.0 * math.pi * zv / max(nz, 1))
        rr = r_base + float(pitch_vox) * (float(wrap_k) + thetas / (2.0 * math.pi)) + bump
        pts[i, :, 0] = cx + rr * np.cos(thetas)
        pts[i, :, 1] = cy + rr * np.sin(thetas)
        pts[i, :, 2] = zv
    return pts


def test_540_deg_spiral_accordion_single_wrap_and_five_wrap_stack(tmp_path: Path) -> None:
    """(a) 540-deg (>1.5-turn) spiral + sharp accordion-fold 5-wrap scroll:
    - single wrap recovers cov >= 0.95, j=0, f=0, jac=0, low SDE, tifxyz + refine_surface_coarse_to_fine compatible;
    - 5-wrap stack recovers all 5 wraps with x=0, j=0, f=0, jac=0, min_sep > 0 & crisp paper-vs-air contrast.
    """
    pitch_vox = 9.0
    nz, ny, nx = 32, 136, 136
    vol, (cx, cy), r_base = _make_540_spiral_accordion_scroll(
        shape_zyx=(nz, ny, nx),
        pitch_vox=pitch_vox,
    )

    scfg = SlabPhaseConfig(
        voxel_um=10.0,
        min_wrap_pitch_um=90.0,
        nyquist_ratio=0.45,
        target_pde_um=10.0,
        pde_stride=1,
        slab_overlap_frac=0.30,
        max_slab_voxels=800_000,
        adaptive_m0=True,
        w_par=16.0,
        w_perp=1.0,
        w_iso=0.01,
        max_iters=300,
        tol=1e-4,
        use_native=True,
    )
    sp = solve_slabbed_winding_phase_3d(vol, cfg=scfg, origin_xyz=np.zeros(3))

    # Closed-form Hodge chirality detector MUST detect the +1 spiral automatically!
    chi_int, chi_raw = detect_spiral_chirality(
        sp.winding_phase, sp.normals_xyz, sp.mass_eff, sp.origin_xyz, sp.pde_stride, sp.axis_xyz, sp.umbilicus_xyz
    )
    assert chi_int in (-1, 1), f"Expected nonzero Hodge chirality on 540-deg spiral, got chi={chi_int} (raw={chi_raw:+.3f})"

    # Seed at the exact middle of the 540-deg arc (theta = 270 deg = 1.5*pi, wrap k=2, mid Z)
    z_mid = float(nz // 2)
    th_mid = 1.5 * math.pi
    dth_m = math.atan2(math.sin(th_mid - 0.85), math.cos(th_mid - 0.85))
    r_mid = r_base + pitch_vox * (2.0 + th_mid / (2.0 * math.pi)) + 3.2 * math.exp(-0.5 * (dth_m / 0.16) ** 2) + 0.6 * math.sin(2.0 * math.pi * z_mid / nz)
    seed_xyz = np.array([cx + r_mid * math.cos(th_mid), cy + r_mid * math.sin(th_mid), z_mid], dtype=np.float64)

    # Exact 540-deg arc length around wrap k=2 (mean radius ~ 38 vox -> 1.5 * 2*pi * 38 ~ 360 vox = 3600 um)
    # Extract slightly wider arc (4200 um) to cover the full 540-deg sheet + sharp accordion fold!
    icfg = IsoSurfaceConfig(
        voxel_um=10.0,
        step_u_um=25.0,
        step_v_um=25.0,
        min_contour_length_um=300.0,
        max_arc_length_um=4000.0,
        enable_ct_ridge_lock=True,
        ct_lock_reach_um=30.0,
        ct_lock_step_um=5.0,
        spiral_chirality_mode="auto",
        use_native=True,
    )
    surf = extract_phase_isosurface_grid(
        sp,
        seed_xyz=seed_xyz,
        cfg=icfg,
        zarr_client_or_vol=vol,
        origin_xyz=np.zeros(3),
        level=0,
    )
    sd = surf.diagnostics
    assert sd["long_edges"] == 0, f"Expected j=0, got {sd['long_edges']}"
    assert sd["flipped_triangles"] == 0, f"Expected f=0, got {sd['flipped_triangles']}"
    assert sd["jacobian_flips"] == 0, f"Expected jac=0, got {sd['jacobian_flips']}"
    assert sd["sde_median"] is not None and sd["sde_median"] < 5.0, f"Expected near-isometric SDE median < 5.0, got {sd['sde_median']}"
    assert sd["sde_p95"] is not None and sd["sde_p95"] < 8.5, f"Expected low SDE p95 < 8.5, got {sd['sde_p95']}"
    assert surf.area_cm2 > 0.0

    # Verify >= 95% coverage across the ENTIRE 540-deg (>1.5-turn) spiral + sharp accordion fold!
    z_eval = np.linspace(4.0, float(nz - 5), 10)
    gt_pts = _sample_540_true_spiral_points(cx, cy, r_base, pitch_vox, z_eval, nz, wrap_k=2, theta_start=0.0, theta_end=3.0 * math.pi)
    ext_pts = surf.points_xyz[surf.valid]
    assert ext_pts.shape[0] > 100
    tree = cKDTree(ext_pts)
    dq, _ = tree.query(gt_pts.reshape(-1, 3))
    cov_540 = float(np.mean(dq <= 2.5))  # within 2.5 vox (25 um, < 0.28 wrap pitch!)
    d_med_vox = float(np.median(dq))
    assert cov_540 >= 0.95, f"Expected cov >= 0.95 across 540-deg spiral + accordion fold, got {cov_540:.4f} (d_med={d_med_vox:.2f} vox)"

    # Verify VC3D .tifxyz round-trip export
    mesh = surf.to_tifxyz_mesh()
    out_dir = tmp_path / "spiral_540.tifxyz"
    write_tifxyz(mesh, out_dir)
    rb = read_tifxyz(out_dir)
    assert np.array_equal(rb.valid_mask(), surf.valid)
    assert float(np.max(np.abs(rb.coords_xyz()[surf.valid] - mesh.coords_xyz()[surf.valid]))) <= 1e-5

    # Verify direct compatibility with `refine_surface_coarse_to_fine` (1x same-level smoke)!
    rcfg = MultiscaleRefineConfig(
        coarse_level=0,
        fine_level=0,
        coarse_voxel_um=10.0,
        fine_voxel_um=10.0,
        enable_dp_snap=True,
        enable_autofocus=False,
        reach_um=25.0,
        ray_step_um=5.0,
    )
    ref_res = refine_surface_coarse_to_fine(surf.points_xyz, surf.valid, vol, cfg=rcfg, origin_coarse_xyz=np.zeros(3), origin_fine_xyz=np.zeros(3))
    assert ref_res.diagnostics["long_edges"] == 0
    assert ref_res.diagnostics["flipped_triangles"] == 0
    assert ref_res.diagnostics["jacobian_flips"] == 0

    # Now test 5-wrap stack extraction (`wrap_offsets=(-2, -1, 0, 1, 2)`) on the SAME 540-deg spiral + accordion scroll!
    seed_mid_wrap = np.array(
        [
            cx + (r_base + pitch_vox * 3.0 + 0.6 * math.sin(2.0 * math.pi * z_mid / nz)),
            cy,
            z_mid,
        ],
        dtype=np.float64,
    )
    icfg_stack = IsoSurfaceConfig(
        voxel_um=10.0,
        step_u_um=28.0,
        step_v_um=28.0,
        min_contour_length_um=250.0,
        multiwrap_spiral_max_deg=320.0,
        enable_ct_ridge_lock=True,
        ct_lock_reach_um=26.0,
        ct_lock_step_um=5.0,
        min_wrap_separation_um=30.0,
        use_native=True,
    )
    stack = extract_multiwrap_isosurface_stack(
        sp,
        seed_xyz=seed_mid_wrap,
        wrap_offsets=(-2, -1, 0, 1, 2),
        cfg=icfg_stack,
        zarr_client_or_vol=vol,
        origin_xyz=np.zeros(3),
        level=0,
        include_air_controls=True,
    )
    st_d = stack.diagnostics
    assert len(stack.layers_xyz) == 5, f"Expected all 5 wraps extracted, got {len(stack.layers_xyz)}"
    assert len(stack.air_control_xyz) == 4
    assert st_d["crossings"] == 0, f"Expected x=0 on 5-wrap stack, got {st_d['crossings']}"
    assert st_d["total_long_edges"] == 0, f"Expected j=0, got {st_d['total_long_edges']}"
    assert st_d["total_flipped_triangles"] == 0, f"Expected f=0, got {st_d['total_flipped_triangles']}"
    assert st_d["total_jacobian_flips"] == 0, f"Expected jac=0, got {st_d['total_jacobian_flips']}"
    assert st_d["min_sep_um"] is not None and st_d["min_sep_um"] > 25.0, f"Expected min_sep > 25 um, got {st_d['min_sep_um']}"
    assert stack.total_area_cm2 > 0.0

    # Verify all 5 extracted paper wraps sit on bright papyrus (> 130) while all 4 mid-gap air controls sit in dark air (< 65)!
    assert min(st_d["per_layer_ct_mean"]) > 130.0, f"Paper wrap CT too low: {st_d['per_layer_ct_mean']}"
    for a_pts, a_val in zip(stack.air_control_xyz, stack.air_control_valids):
        ap = a_pts[a_val]
        air_ct = ndimage.map_coordinates(vol, [ap[:, 2], ap[:, 1], ap[:, 0]], order=1, mode="nearest", prefilter=False)
        assert float(np.mean(air_ct)) < 65.0, f"Mid-gap air control landed on paper (CT={float(np.mean(air_ct)):.1f})!"


def test_streamed_multislab_isosurfaces_tall_curved_scroll() -> None:
    """Verify O(1)-RAM `stream_slabbed_winding_phase_z` + 0-click `extract_slabbed_multiscroll_isosurfaces` on a tall 2-slab scroll."""
    nz, ny, nx = 72, 64, 96
    zz, yy, xx = np.meshgrid(
        np.arange(nz, dtype=np.float64),
        np.arange(ny, dtype=np.float64),
        np.arange(nx, dtype=np.float64),
        indexing="ij",
    )
    pitch = 10.0
    x_shift = 2.2 * np.sin(2.0 * np.pi * yy / ny) + 1.0 * np.cos(2.0 * np.pi * zz / nz)
    vol_f = np.full((nz, ny, nx), 20.0, dtype=np.float64)
    for k in range(-1, 10):
        cx_k = 10.0 + float(k) * pitch + x_shift
        vol_f += 190.0 * np.exp(-0.5 * ((xx - cx_k) / 1.55) ** 2)
    vol = np.clip(np.rint(vol_f), 1, 255).astype(np.uint8)

    scfg = SlabPhaseConfig(
        voxel_um=10.0,
        min_wrap_pitch_um=100.0,
        nyquist_ratio=0.45,
        target_pde_um=10.0,
        pde_stride=1,
        slab_overlap_frac=0.35,
        slab_z_voxels=44,
        max_slab_voxels=300_000,
        adaptive_m0=True,
        max_iters=250,
        tol=1.5e-4,
        use_native=True,
    )
    # 1. Verify generator streams exactly 2 overlapping C^1-stitched Z-slabs covering [0, 72) with no gaps/duplicates
    emitted_z: list[int] = []
    slabs_seen = 0
    for sl in stream_slabbed_winding_phase_z(vol, cfg=scfg, origin_xyz=np.zeros(3)):
        slabs_seen += 1
        emitted_z.extend(range(sl.emit_z_slice_pde[0], sl.emit_z_slice_pde[1]))
    assert slabs_seen == 2
    assert emitted_z == list(range(nz))

    # 2. Verify 0-click `extract_slabbed_multiscroll_isosurfaces` extracts 6 wraps with x=j=f=jac=0 & cov >= 0.92
    icfg = IsoSurfaceConfig(
        voxel_um=10.0,
        step_u_um=30.0,
        step_v_um=30.0,
        min_contour_length_um=250.0,
        enable_ct_ridge_lock=True,
        ct_lock_reach_um=25.0,
        ct_lock_step_um=5.0,
        use_native=True,
    )
    ms = extract_slabbed_multiscroll_isosurfaces(
        vol,
        crop_lo_xyz=[0, 0, 0],
        crop_hi_xyz=[nx, ny, nz],
        n_wraps=6,
        cfg=icfg,
        slab_cfg=scfg,
        origin_xyz=np.zeros(3),
        level=0,
        voxel_um=10.0,
    )
    d = ms.diagnostics
    assert d["n_slabs"] == 2
    assert d["n_layers"] >= 5
    assert d["crossings"] == 0
    assert d["total_long_edges"] == 0
    assert d["total_flipped_triangles"] == 0
    assert d["total_jacobian_flips"] == 0
    assert d["paper_coverage_mean"] >= 0.92, f"Expected cov >= 0.92, got {d['paper_coverage_mean']}"
    assert d["ink_detection_performed"] is False
    assert ms.total_area_cm2 > 0.0


def test_fail_closed_full_z_span_reserved_and_zero_shared_imports() -> None:
    """(b) Fail-closed L0 reserved guard across full stitched Z-span (0 CT reads) & 0 `shared` imports."""

    class _ZeroReadClient:
        def __init__(self, z_l0: int = 15013) -> None:
            self.z_l0 = z_l0
            self.reads = 0

        def available_levels(self):
            return ["0", "1", "2", "3"]

        def level_info(self, lvl: int | str = 0):
            s = 1 << int(lvl)
            return SimpleNamespace(
                shape=(self.z_l0 // s, 2048 // s, 2048 // s),
                chunks=(64, 64, 64),
                inner_chunks=None,
                sharded=False,
                dtype=np.dtype(np.uint8),
            )

        def read_3d_box(self, *args, **kwargs):
            self.reads += 1
            raise AssertionError("MUST NEVER read a single CT chunk when full Z-span overlaps reserved region!")

    c = _ZeroReadClient(z_l0=15013)
    # PHerc0358 Dec 23 (20261223203033) conservative reserved starts at z_L0 = 9802.
    # Tall multi-slab crop starts at allowed z_L0 = 6000, ends at reserved z_L0 = 10400 -> MUST fail closed BEFORE slab 0!
    with pytest.raises(ReservedRegionError):
        list(
            stream_slabbed_winding_phase_z(
                c,
                cfg=SlabPhaseConfig(voxel_um=9.362, min_wrap_pitch_um=84.0, slab_z_voxels=32),
                crop_lo_xyz=[256, 256, 6000],
                crop_hi_xyz=[768, 768, 10400],
                level=0,
                scroll="PHerc0358",
                volume_id="20261223203033",
            )
        )

    # Same check through `extract_phase_isosurface_grid` (both dense & keyframe streaming modes!)
    for use_kf in (False, True):
        with pytest.raises(ReservedRegionError):
            extract_phase_isosurface_grid(
                c,
                seed_xyz=[512.0, 512.0, 7000.0],
                cfg=IsoSurfaceConfig(voxel_um=9.362, use_keyframe_streaming=use_kf),
                slab_cfg=SlabPhaseConfig(voxel_um=9.362, min_wrap_pitch_um=84.0),
                crop_lo_xyz=[256, 256, 6000],
                crop_hi_xyz=[768, 768, 10400],
                level=0,
                scroll="PHerc0358",
                volume_id="20261223203033",
            )

    # Same check through `extract_slabbed_multiscroll_isosurfaces` at L2 (z_L2=[1500, 2600) -> z_L0=[6000, 10400) > 9802!)
    with pytest.raises(ReservedRegionError):
        extract_slabbed_multiscroll_isosurfaces(
            c,
            crop_lo_xyz=[64, 64, 1500],
            crop_hi_xyz=[192, 192, 2600],
            n_wraps=12,
            level=2,
            voxel_um=37.448,
            scroll="PHerc0358",
            volume_id="20261223203033",
        )

    # Missing volume_id on eligible scroll fails closed
    with pytest.raises(ReservedRegionError):
        extract_multiwrap_isosurface_stack(
            c,
            seed_xyz=[512.0, 512.0, 6000.0],
            crop_lo_xyz=[256, 256, 5500],
            crop_hi_xyz=[768, 768, 6500],
            level=0,
            scroll="PHerc0358",
            volume_id=None,
        )

    assert c.reads == 0, f"Expected ZERO CT reads across all fail-closed tests, got {c.reads}"

    # Verify ZERO `shared` imports in owned v5 modules & this test file
    checked_files = [
        TRACK_ROOT / "recto_snap" / "isosurface.py",
        TRACK_ROOT / "recto_snap" / "slab_phase.py",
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
import recto_snap.isosurface as iso
import recto_snap.slab_phase as sp
assert "shared" not in sys.modules
for sym in (
    "IsoSurfaceConfig",
    "IsoSurfaceResult",
    "IsoSurfaceStackResult",
    "extract_phase_isosurface_grid",
    "extract_multiwrap_isosurface_stack",
    "extract_slabbed_multiscroll_isosurfaces",
):
    assert hasattr(iso, sym), f"Missing {sym} in recto_snap.isosurface"
for sym in ("StreamedZSlab", "detect_spiral_chirality", "stream_slabbed_winding_phase_z"):
    assert hasattr(sp, sym), f"Missing {sym} in recto_snap.slab_phase"
print("V5_ISOSURFACE_ISOLATED_OK")
"""
    proc = subprocess.run([sys.executable, "-c", code], cwd="/tmp", env=env, capture_output=True, text=True)
    assert proc.returncode == 0, f"stdout={proc.stdout}\nstderr={proc.stderr}"
    assert "V5_ISOSURFACE_ISOLATED_OK" in proc.stdout


def test_certify_topology_no_nan_poisoning_and_keyframe_ift_ode() -> None:
    """Verify (1) masked holes never NaN-poison valid vertices during topology certification, and
    (2) keyframe + streaming 3D IFT ODE extracts a tilted/deforming 3D scroll cleanly (native & fallback)."""
    from recto_snap.isosurface import _certify_isosurface_topology, _compute_ift_velocity_chunk

    # 1. Construct a grid with an interior masked NaN hole AND a deliberately stretched edge next to it
    h, w = 16, 20
    vv, uu = np.meshgrid(np.arange(h, dtype=np.float64) * 10.0, np.arange(w, dtype=np.float64) * 10.0, indexing="ij")
    pts = np.stack([uu, np.zeros_like(uu), vv], axis=-1)
    valid = np.ones((h, w), dtype=bool)
    valid[5:9, 7:11] = False
    pts[~valid] = np.nan
    # Stretch a valid edge right adjacent to the NaN hole so `_untangle_and_enforce_edges` MUST activate!
    pts[6, 11, 0] += 26.0
    n_valid_before = int(valid.sum())

    p_cert, v_cert, n_cert, diag = _certify_isosurface_topology(pts, valid, 10.0, 10.0, max_edge_factor=2.0)
    assert diag["long_edges"] == 0
    assert diag["flipped_triangles"] == 0
    assert diag["jacobian_flips"] == 0
    assert np.isfinite(p_cert[v_cert]).all(), "NaN poisoned valid vertices!"
    assert np.isfinite(n_cert[v_cert]).all()
    assert int(v_cert.sum()) >= n_valid_before - 4, f"Too many vertices lost to hole poisoning: {v_cert.sum()}/{n_valid_before}"

    # 2. Verify native & pure-SciPy fallback 3D IFT velocity match on a tilted curved sheet (`dy/dz = +0.25`)
    nz, ny, nx = 44, 72, 72
    zz, yy, xx = np.meshgrid(np.arange(nz, dtype=np.float64), np.arange(ny, dtype=np.float64), np.arange(nx, dtype=np.float64), indexing="ij")
    y_center = 24.0 + 0.25 * zz + 3.0 * np.sin(2.0 * np.pi * xx / nx)
    vol_f = 20.0 + 190.0 * np.exp(-0.5 * ((yy - y_center) / 1.6) ** 2)
    vol_u8 = np.clip(np.rint(vol_f), 1, 255).astype(np.uint8)

    vx_n, vy_n = _compute_ift_velocity_chunk(vol_u8.astype(np.float32), 6, nz - 6, sigma=1.0, rho=2.0, use_native=True)
    vx_p, vy_p = _compute_ift_velocity_chunk(vol_u8.astype(np.float32), 6, nz - 6, sigma=1.0, rho=2.0, use_native=False)
    # Near sheet center, vy should accurately measure dy/dz = +0.25!
    near_sheet = np.abs(yy[6 : nz - 6] - y_center[6 : nz - 6]) <= 1.2
    assert abs(float(np.median(vy_n[near_sheet])) - 0.25) < 0.08
    assert abs(float(np.median(vy_p[near_sheet])) - 0.25) < 0.08

    # Run full keyframe + streaming 3D IFT ODE extraction on this tilted curved sheet!
    seed_xyz = np.array([36.0, 24.0 + 0.25 * 22.0 + 3.0 * math.sin(2.0 * math.pi * 36.0 / nx), 22.0], dtype=np.float64)
    scfg = SlabPhaseConfig(
        voxel_um=10.0,
        min_wrap_pitch_um=90.0,
        nyquist_ratio=0.45,
        target_pde_um=10.0,
        pde_stride=1,
        adaptive_m0=False,
        w_par=10.0,
        w_perp=1.0,
        w_iso=0.015,
        max_iters=220,
        tol=2e-4,
        use_native=True,
    )
    icfg = IsoSurfaceConfig(
        voxel_um=10.0,
        step_u_um=30.0,
        step_v_um=30.0,
        min_contour_length_um=200.0,
        enable_ct_ridge_lock=True,
        ct_lock_reach_um=25.0,
        ct_lock_step_um=5.0,
        use_keyframe_streaming=True,
        keyframe_spacing_um=160.0,
        keyframe_thickness_pde=6,
        keyframe_ode_chunk_z=12,
        keyframe_ode_sigma=1.0,
        keyframe_ode_rho=2.0,
        use_native=True,
    )
    surf_kf = extract_phase_isosurface_grid(
        vol_u8,
        seed_xyz=seed_xyz,
        cfg=icfg,
        slab_cfg=scfg,
        origin_xyz=np.zeros(3),
        crop_lo_xyz=[0, 0, 0],
        crop_hi_xyz=[nx, ny, nz],
        level=0,
    )
    assert surf_kf.diagnostics["long_edges"] == 0
    assert surf_kf.diagnostics["flipped_triangles"] == 0
    assert surf_kf.diagnostics["jacobian_flips"] == 0
    assert np.isfinite(surf_kf.points_xyz[surf_kf.valid]).all()
    vp = surf_kf.points_xyz[surf_kf.valid]
    y_true = 24.0 + 0.25 * vp[:, 2] + 3.0 * np.sin(2.0 * np.pi * vp[:, 0] / nx)
    assert float(np.median(np.abs(vp[:, 1] - y_true))) < 1.2, "Keyframe 3D IFT ODE failed to track tilted sheet!"


def test_target_phase_plumbed_dense_and_keyframe_streaming() -> None:
    """Regression (#296 defect #1): `target_phase` must be honored on BOTH dense & keyframe streaming."""
    nz, ny, nx = 32, 80, 96
    zz, yy, xx = np.meshgrid(
        np.arange(nz, dtype=np.float64),
        np.arange(ny, dtype=np.float64),
        np.arange(nx, dtype=np.float64),
        indexing="ij",
    )
    pitch = 10.0
    vol_f = np.full((nz, ny, nx), 20.0, dtype=np.float64)
    for k in range(-1, 10):
        cx_k = 12.0 + float(k) * pitch
        vol_f += 195.0 * np.exp(-0.5 * ((xx - cx_k) / 1.55) ** 2)
    vol = np.clip(np.rint(vol_f), 1, 255).astype(np.uint8)
    seed_xyz = np.array([42.0, 40.0, 16.0], dtype=np.float64)

    scfg = SlabPhaseConfig(
        voxel_um=10.0,
        min_wrap_pitch_um=100.0,
        nyquist_ratio=0.45,
        target_pde_um=10.0,
        pde_stride=1,
        slab_overlap_frac=0.35,
        max_slab_voxels=600_000,
        adaptive_m0=True,
        max_iters=220,
        tol=2e-4,
        use_native=True,
    )
    for use_kf in (False, True):
        icfg = IsoSurfaceConfig(
            voxel_um=10.0,
            step_u_um=30.0,
            step_v_um=30.0,
            min_contour_length_um=200.0,
            enable_ct_ridge_lock=True,
            ct_lock_reach_um=22.0,
            ct_lock_step_um=5.0,
            use_keyframe_streaming=use_kf,
            keyframe_spacing_um=140.0,
            keyframe_thickness_pde=6,
            keyframe_ode_chunk_z=10,
            use_native=True,
        )
        s0 = extract_phase_isosurface_grid(
            vol,
            seed_xyz=seed_xyz,
            cfg=icfg,
            slab_cfg=scfg,
            origin_xyz=np.zeros(3),
            crop_lo_xyz=[0, 0, 0],
            crop_hi_xyz=[nx, ny, nz],
            level=0,
        )
        req_phase = float(s0.target_phase) + 1.0
        s1 = extract_phase_isosurface_grid(
            vol,
            seed_xyz=seed_xyz,
            cfg=icfg,
            slab_cfg=scfg,
            target_phase=req_phase,
            origin_xyz=np.zeros(3),
            crop_lo_xyz=[0, 0, 0],
            crop_hi_xyz=[nx, ny, nz],
            level=0,
        )
        assert s1.target_phase == pytest.approx(req_phase, abs=1e-6), (
            f"use_kf={use_kf}: expected target_phase={req_phase}, got {s1.target_phase}"
        )
        x0_med = float(np.median(s0.points_xyz[s0.valid, 0]))
        x1_med = float(np.median(s1.points_xyz[s1.valid, 0]))
        assert abs(abs(x1_med - x0_med) - pitch) < 3.0, (
            f"use_kf={use_kf}: expected ~{pitch} vox shift for +1.0 phase, got {x0_med:.2f} -> {x1_med:.2f}"
        )


def test_dense_streaming_spiral_chirality_and_later_z_slab_seed() -> None:
    """Regression (#296 defect #2): dense streaming subtracts chi*theta/(2*pi) and samples seed from its own slab."""
    # Part A: 540-deg spiral with seed at theta = pi (where chi*theta/(2*pi) = +/- 0.5, worst-case half-pitch error!)
    pitch_vox = 9.0
    nz, ny, nx = 24, 128, 128
    vol_sp, (cx, cy), r_base = _make_540_spiral_accordion_scroll(
        shape_zyx=(nz, ny, nx),
        pitch_vox=pitch_vox,
    )
    z_mid = float(nz // 2)
    th_pi = math.pi
    dth_m = math.atan2(math.sin(th_pi - 0.85), math.cos(th_pi - 0.85))
    r_pi = r_base + pitch_vox * (2.0 + th_pi / (2.0 * math.pi)) + 3.2 * math.exp(-0.5 * (dth_m / 0.16) ** 2) + 0.6 * math.sin(2.0 * math.pi * z_mid / nz)
    seed_pi = np.array([cx + r_pi * math.cos(th_pi), cy + r_pi * math.sin(th_pi), z_mid], dtype=np.float64)

    scfg_sp = SlabPhaseConfig(
        voxel_um=10.0,
        min_wrap_pitch_um=90.0,
        nyquist_ratio=0.45,
        target_pde_um=10.0,
        pde_stride=1,
        slab_overlap_frac=0.30,
        max_slab_voxels=600_000,
        adaptive_m0=True,
        w_par=16.0,
        w_perp=1.0,
        w_iso=0.01,
        max_iters=280,
        tol=1.5e-4,
        use_native=True,
    )
    icfg_sp = IsoSurfaceConfig(
        voxel_um=10.0,
        step_u_um=30.0,
        step_v_um=30.0,
        min_contour_length_um=250.0,
        max_arc_length_um=2500.0,
        enable_ct_ridge_lock=False,  # test raw iso-contour placement directly (no CT lock rescue!)
        use_keyframe_streaming=False,
        spiral_chirality_mode="auto",
        use_native=True,
    )
    surf_sp = extract_phase_isosurface_grid(
        vol_sp,
        seed_xyz=seed_pi,
        cfg=icfg_sp,
        slab_cfg=scfg_sp,
        origin_xyz=np.zeros(3),
        crop_lo_xyz=[0, 0, 0],
        crop_hi_xyz=[nx, ny, nz],
        level=0,
    )
    assert surf_sp.chirality_int in (-1, 1)
    pts_sp = surf_sp.points_xyz[surf_sp.valid]
    d_seed = float(np.min(np.linalg.norm(pts_sp - seed_pi[None, :], axis=-1)))
    ct_sp = ndimage.map_coordinates(vol_sp, [pts_sp[:, 2], pts_sp[:, 1], pts_sp[:, 0]], order=1, mode="nearest", prefilter=False)
    assert d_seed < 2.2, f"Expected dense spiral iso-contour through seed_pi (d < 2.2 vox), got {d_seed:.2f} vox"
    assert float(np.mean(ct_sp)) > 120.0, f"Expected spiral surface on bright paper (> 120), got {float(np.mean(ct_sp)):.1f}"

    # Part B: Tilted multi-sheet 2-slab volume with seed in slab 1 (z = 58 out of 72)
    nz2, ny2, nx2 = 72, 64, 96
    zz, yy, xx = np.meshgrid(
        np.arange(nz2, dtype=np.float64),
        np.arange(ny2, dtype=np.float64),
        np.arange(nx2, dtype=np.float64),
        indexing="ij",
    )
    pitch2 = 12.0
    tilt = 0.28 * zz  # shifts by ~16 vox (> 1 full wrap!) from z=0 to z=58!
    vol2_f = np.full((nz2, ny2, nx2), 20.0, dtype=np.float64)
    for k in range(-2, 10):
        cx_k = 12.0 + float(k) * pitch2 + tilt
        vol2_f += 195.0 * np.exp(-0.5 * ((xx - cx_k) / 1.55) ** 2)
    vol2 = np.clip(np.rint(vol2_f), 1, 255).astype(np.uint8)
    seed_z1 = 58.0
    seed_k3 = np.array([12.0 + 3.0 * pitch2 + 0.28 * seed_z1, 32.0, seed_z1], dtype=np.float64)

    scfg2 = SlabPhaseConfig(
        voxel_um=10.0,
        min_wrap_pitch_um=120.0,
        nyquist_ratio=0.45,
        target_pde_um=10.0,
        pde_stride=1,
        slab_overlap_frac=0.35,
        slab_z_voxels=44,
        max_slab_voxels=300_000,
        adaptive_m0=True,
        max_iters=250,
        tol=1.5e-4,
        use_native=True,
    )
    icfg2 = IsoSurfaceConfig(
        voxel_um=10.0,
        step_u_um=30.0,
        step_v_um=30.0,
        min_contour_length_um=200.0,
        enable_ct_ridge_lock=False,
        use_keyframe_streaming=False,
        use_native=True,
    )
    surf2 = extract_phase_isosurface_grid(
        vol2,
        seed_xyz=seed_k3,
        cfg=icfg2,
        slab_cfg=scfg2,
        origin_xyz=np.zeros(3),
        crop_lo_xyz=[0, 0, 0],
        crop_hi_xyz=[nx2, ny2, nz2],
        level=0,
    )
    assert surf2.diagnostics["n_slabs"] == 2
    pts2 = surf2.points_xyz[surf2.valid]
    d_seed2 = float(np.min(np.linalg.norm(pts2 - seed_k3[None, :], axis=-1)))
    assert d_seed2 < 2.5, f"Expected surface from later-slab seed to pass through seed (d < 2.5 vox), got {d_seed2:.2f} vox"


def test_reserved_seed_xyz_raises_not_swallowed(tmp_path: Path) -> None:
    """Regression (#296 defect #3): reserved `seed_xyz[2]` must raise `ReservedRegionError`, never be swallowed."""
    import zarr
    from recto_snap._standalone_io import ELIGIBLE_SCROLLS
    from recto_snap.io_integration import isosurface_on_zarr

    # 1. Dense array + keyframe streaming & dense streaming with allowed crop [100, 124) but reserved seed z=10500 >= 9829
    vol_small = np.full((24, 64, 64), 20, dtype=np.uint8)
    vol_small[:, :, 28:36] = 200
    for use_kf in (True, False):
        with pytest.raises(ReservedRegionError):
            extract_phase_isosurface_grid(
                vol_small,
                seed_xyz=[32.0, 32.0, 10500.0],
                cfg=IsoSurfaceConfig(voxel_um=10.0, use_keyframe_streaming=use_kf),
                slab_cfg=SlabPhaseConfig(voxel_um=10.0, min_wrap_pitch_um=90.0, target_pde_um=10.0, pde_stride=1),
                origin_xyz=np.array([0.0, 0.0, 100.0]),
                crop_lo_xyz=[0, 0, 100],
                crop_hi_xyz=[64, 64, 124],
                level=0,
                scroll="PHerc0358",
                volume_id="20250821151737",
            )

    # 2. Defense-in-depth through `isosurface_on_zarr` with allowed crop Z and reserved seed Z on PHerc0211
    z_path = tmp_path / "p211_seed_guard.zarr"
    root = zarr.open_group(str(z_path), mode="w", zarr_format=3)
    z0_sh = (ELIGIBLE_SCROLLS["PHerc0211"].orig_z_shape, 64, 64)
    root.create_array("0", shape=z0_sh, chunks=(64, 64, 64), dtype="uint8", fill_value=0)
    with pytest.raises(ReservedRegionError):
        isosurface_on_zarr(
            z_path,
            tmp_path / "iso_seed_forb.tifxyz",
            crop_lo_xyz=[0, 0, 5000],
            crop_hi_xyz=[64, 64, 5064],
            seed_xyz=[32.0, 32.0, 13500.0],
            level=0,
            scroll="PHerc0211",
            volume_id="20250821151803",
        )
    assert not (tmp_path / "iso_seed_forb.tifxyz").exists()


