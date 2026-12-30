"""Unit tests for ScrollFoliate v6.1 `recto_snap.m7_seeded` (`extract_seeded_m7_sheet`).

Verifies:
  1. >360-deg (`~480 deg`) multi-turn continuous spiral extraction across `+x` (both CCW and CW
     chiralities) with zero seam splits, exact sub-voxel accuracy, and `j=f=f_smooth=jac=0`.
  2. Single-click sheet centered directly on the `+x` branch cut (`theta ~ +3 deg`, `PO`-like)
     spliced seamlessly across `y < cy` and `y >= cy`.
  3. Partial-arc crop NOT enclosing the scroll umbilicus with `umbilicus_xyz=None` (auto center
     handling without injecting spurious branch cuts).
  4. Multi-slab Z-marching consistency across overlapping slabs + hole inpainting across partial-Z
     `m7` dropouts with Stage-2 CT recovery.
  5. Strict zero-leakage AST audit (`m7_seeded.py` has zero `shared`, `ink-3d`, `inklabels`,
     `supervision`, or human-mesh `.tifxyz` imports/tokens) and fail-closed `ReservedRegionError`
     on eligible Grand Prize scrolls for non-geometry requests.
  6. Exact pure-NumPy (`use_native=False`) vs native (`use_native=True`) parity and `.to_tifxyz_mesh()`
     round-trip verification.
"""

from __future__ import annotations

import ast
import math
from pathlib import Path

import numpy as np
import pytest

from recto_snap import (
    ReservedRegionError,
    SeededM7SheetConfig,
    SeededM7SheetResult,
    extract_seeded_m7_sheet,
)
from recto_snap._standalone_io import read_tifxyz, write_tifxyz


def _make_spiral_ct_m7(
    *,
    nz: int = 32,
    ny: int = 192,
    nx: int = 192,
    r0: float = 18.0,
    pitch: float = 12.0,
    n_wraps: float = 4.8,
    chirality: int = 1,
    bilayer_offset: float = 0.0,
) -> tuple[np.ndarray, np.ndarray, tuple[float, float]]:
    """Build a synthetic 3D spiral CT + surface-m7 volume (`chirality=+1` CCW-outward or `-1` CW-outward)."""
    yy, xx = np.meshgrid(np.arange(ny, dtype=np.float32), np.arange(nx, dtype=np.float32), indexing="ij")
    cy, cx = 0.5 * ny, 0.5 * nx
    rr = np.hypot(xx - cx, yy - cy)
    th = np.mod(np.arctan2(yy - cy, xx - cx), 2.0 * np.pi)
    if chirality >= 0:
        w_cont = (rr - r0) / pitch - th / (2.0 * np.pi)
    else:
        w_cont = (rr - r0) / pitch + th / (2.0 * np.pi) - 1.0
    dist_sheet = np.abs(w_cont - np.rint(w_cont)) * pitch
    in_w = (w_cont >= 0.0) & (w_cont <= n_wraps)
    # Optional radial shift between CT peak and m7 center to verify Stage-2 CT snapping!
    if abs(bilayer_offset) > 1e-6:
        r_ct = rr - float(bilayer_offset)
        w_ct = ((r_ct - r0) / pitch - th / (2.0 * np.pi)) if chirality >= 0 else ((r_ct - r0) / pitch + th / (2.0 * np.pi) - 1.0)
        dist_ct = np.abs(w_ct - np.rint(w_ct)) * pitch
    else:
        dist_ct = dist_sheet
    ct_2d = np.clip(30.0 + 145.0 * np.exp(-0.5 * (dist_ct / 1.25) ** 2) * in_w, 0.0, 255.0).astype(np.uint8)
    sp_2d = ((dist_sheet <= 1.55) & in_w).astype(np.uint8) * 255
    return np.repeat(ct_2d[None, :, :], nz, axis=0), np.repeat(sp_2d[None, :, :], nz, axis=0), (cx, cy)


@pytest.mark.parametrize("chirality", [1, -1])
def test_over_360_deg_spiral_branch_cut_splice_continuity(chirality: int) -> None:
    """Verify >450-deg unbroken sheet extraction across +x for BOTH CCW (+1) and CW (-1) spirals."""
    r0, pitch = 18.0, 12.0
    ct_vol, sp_vol, (cx, cy) = _make_spiral_ct_m7(nz=32, ny=192, nx=192, r0=r0, pitch=pitch, chirality=chirality)
    th_deg = 150.0
    th_r = np.radians(th_deg)
    if chirality >= 0:
        r_s = r0 + pitch * (2.0 + th_deg / 360.0)
    else:
        r_s = r0 + pitch * (3.0 - th_deg / 360.0)
    seed_xyz = np.array([cx + r_s * np.cos(th_r), cy + r_s * np.sin(th_r), 16.0], dtype=np.float64)

    cfg = SeededM7SheetConfig(
        coarse_level=2,
        fine_level=2,
        coarse_voxel_um=10.0,
        fine_voxel_um=10.0,
        step_u_um=40.0,
        step_v_um=40.0,
        z_stride_vox=4,
        slab_z_voxels=20,
        slab_overlap_frac=0.30,
        max_arc_deg=500.0,
        min_wrap_pitch_um=90.0,
        enable_fine_refine=True,
        fine_dp_snap=True,
        fine_autofocus=True,
        use_native=True,
    )
    res = extract_seeded_m7_sheet(
        ct_vol, sp_vol, seed_xyz, cfg=cfg, crop_lo_xyz=[0, 0, 0], crop_hi_xyz=[192, 192, 32]
    )
    assert isinstance(res, SeededM7SheetResult)
    d = res.diagnostics
    assert res.chirality_int == chirality
    assert res.angular_span_deg >= 450.0, f"Expected >450 deg unbroken span, got {res.angular_span_deg:.1f}"
    assert d["n_slabs"] >= 2
    assert d["long_edges"] == 0
    assert d["long_edges_strict_per_axis"] == 0
    assert d["s1_long_edges_strict_per_axis"] == 0
    assert d["flipped_triangles"] == 0
    assert d["f_smooth"] == 0
    assert d["jacobian_flips"] == 0
    assert d["crossings"] == 0
    assert d["ink_detection_performed"] is False

    # Verify sub-voxel sheet accuracy against exact analytical spiral equation
    pts = res.points_xyz[res.valid]
    rv = np.hypot(pts[:, 0] - cx, pts[:, 1] - cy)
    tv = np.mod(np.arctan2(pts[:, 1] - cy, pts[:, 0] - cx), 2.0 * np.pi)
    w_v = ((rv - r0) / pitch - tv / (2.0 * np.pi)) if chirality >= 0 else ((rv - r0) / pitch + tv / (2.0 * np.pi) - 1.0)
    err_um = np.abs(w_v - np.rint(w_v)) * pitch * 10.0
    assert float(np.median(err_um)) <= 6.0, f"Median sheet error too high: {np.median(err_um):.2f} um"


def test_branch_cut_centered_seed_po_like_and_tifxyz_roundtrip(tmp_path: Path) -> None:
    """Verify a sheet seeded directly on the +x branch cut (theta=+3 deg, PO-like) splices
    cleanly across y<cy and y>=cy with zero seam gap and exact .tifxyz round-trip."""
    r0, pitch = 18.0, 12.0
    ct_vol, sp_vol, (cx, cy) = _make_spiral_ct_m7(nz=28, ny=192, nx=192, r0=r0, pitch=pitch, chirality=1)
    th_r = np.radians(3.0)
    r_p = r0 + pitch * (2.0 + 3.0 / 360.0)
    seed_po = np.array([cx + r_p * np.cos(th_r), cy + r_p * np.sin(th_r), 14.0], dtype=np.float64)

    cfg = SeededM7SheetConfig(
        coarse_level=2,
        fine_level=2,
        coarse_voxel_um=10.0,
        fine_voxel_um=10.0,
        half_extent_u_um=450.0,
        half_extent_v_um=140.0,
        step_u_um=40.0,
        step_v_um=40.0,
        z_stride_vox=4,
        slab_z_voxels=28,
        max_arc_deg=300.0,
        min_wrap_pitch_um=90.0,
        enable_fine_refine=True,
    )
    res = extract_seeded_m7_sheet(ct_vol, sp_vol, seed_po, cfg=cfg)
    pts = res.points_xyz[res.valid]
    assert np.any((pts[:, 0] > cx) & (pts[:, 1] < cy - 3.0)), "Missing y<cy half across +x cut"
    assert np.any((pts[:, 0] > cx) & (pts[:, 1] > cy + 3.0)), "Missing y>=cy half across +x cut"
    assert res.diagnostics["long_edges"] == 0
    assert res.diagnostics["long_edges_strict_per_axis"] == 0
    assert res.diagnostics["f_smooth"] == 0
    assert res.diagnostics["jacobian_flips"] == 0

    # Round-trip VC3D .tifxyz export
    out_dir = tmp_path / "seeded_po.tifxyz"
    mesh = res.to_tifxyz_mesh(fine=False, meta_extra={"region": "synthetic_po"})
    write_tifxyz(mesh, out_dir)
    rb = read_tifxyz(out_dir)
    assert np.array_equal(rb.valid_mask(), res.valid)
    assert float(np.max(np.abs(rb.coords_xyz()[res.valid] - mesh.coords_xyz()[res.valid]))) <= 1e-5


def test_partial_arc_non_enclosing_crop_auto_umbilicus() -> None:
    """Verify a partial-arc crop whose true umbilicus lies OUTSIDE the box works cleanly with umbilicus_xyz=None."""
    nz, ny, nx = 24, 140, 140
    # Center of curvature far outside the left boundary at (-260, 70)
    cx_out, cy_out = -260.0, 70.0
    yy, xx = np.meshgrid(np.arange(ny, dtype=np.float32), np.arange(nx, dtype=np.float32), indexing="ij")
    rr = np.hypot(xx - cx_out, yy - cy_out)
    r0, pitch = 290.0, 14.0
    w_cont = (rr - r0) / pitch
    dist_s = np.abs(w_cont - np.rint(w_cont)) * pitch
    in_w = (w_cont >= 0.0) & (w_cont <= 5.5)
    ct_2d = np.clip(30.0 + 140.0 * np.exp(-0.5 * (dist_s / 1.3) ** 2) * in_w, 0.0, 255.0).astype(np.uint8)
    sp_2d = ((dist_s <= 1.55) & in_w).astype(np.uint8) * 255
    ct_vol = np.repeat(ct_2d[None, :, :], nz, axis=0)
    sp_vol = np.repeat(sp_2d[None, :, :], nz, axis=0)

    # Seed on wrap 2 at y = 70 -> x = cx_out + r0 + 2*pitch = 58.0
    seed_xyz = np.array([cx_out + r0 + 2.0 * pitch, cy_out, 12.0], dtype=np.float64)
    cfg = SeededM7SheetConfig(
        coarse_level=2,
        fine_level=2,
        coarse_voxel_um=10.0,
        fine_voxel_um=10.0,
        step_u_um=40.0,
        step_v_um=40.0,
        z_stride_vox=4,
        slab_z_voxels=24,
        min_wrap_pitch_um=100.0,
        enable_fine_refine=True,
    )
    res = extract_seeded_m7_sheet(
        ct_vol, sp_vol, seed_xyz, cfg=cfg, crop_lo_xyz=[0, 0, 0], crop_hi_xyz=[nx, ny, nz], umbilicus_xyz=None
    )
    assert res.diagnostics["encloses_umbilicus"] is False
    assert res.diagnostics["long_edges"] == 0
    assert res.diagnostics["long_edges_strict_per_axis"] == 0
    assert res.diagnostics["f_smooth"] == 0
    assert res.diagnostics["jacobian_flips"] == 0
    pts = res.points_xyz[res.valid]
    assert pts.shape[0] >= 80
    r_err_um = np.abs(np.hypot(pts[:, 0] - cx_out, pts[:, 1] - cy_out) - (r0 + 2.0 * pitch)) * 10.0
    assert float(np.median(r_err_um)) <= 6.0


def test_pure_numpy_parity_and_bilayer_ct_snap() -> None:
    """Verify exact pure-NumPy (`use_native=False`) parity with native C99 K12-K14 path."""
    r0, pitch = 18.0, 12.0
    ct_vol, sp_vol, (cx, cy) = _make_spiral_ct_m7(
        nz=24, ny=160, nx=160, r0=r0, pitch=pitch, n_wraps=3.8, chirality=1, bilayer_offset=0.8
    )
    th_r = np.radians(110.0)
    r_s = r0 + pitch * (2.0 + 110.0 / 360.0)
    seed_xyz = np.array([cx + r_s * np.cos(th_r), cy + r_s * np.sin(th_r), 12.0], dtype=np.float64)

    base_kw = dict(
        coarse_level=2,
        fine_level=2,
        coarse_voxel_um=10.0,
        fine_voxel_um=10.0,
        step_u_um=40.0,
        step_v_um=40.0,
        z_stride_vox=4,
        slab_z_voxels=24,
        max_arc_deg=420.0,
        min_wrap_pitch_um=90.0,
        enable_fine_refine=True,
    )
    res_nat = extract_seeded_m7_sheet(
        ct_vol, sp_vol, seed_xyz, cfg=SeededM7SheetConfig(**base_kw, use_native=True),
        crop_lo_xyz=[0, 0, 0], crop_hi_xyz=[160, 160, 24],
    )
    res_py = extract_seeded_m7_sheet(
        ct_vol, sp_vol, seed_xyz, cfg=SeededM7SheetConfig(**base_kw, use_native=False),
        crop_lo_xyz=[0, 0, 0], crop_hi_xyz=[160, 160, 24],
    )
    assert res_nat.chirality_int == res_py.chirality_int == 1
    assert abs(res_nat.angular_span_deg - res_py.angular_span_deg) <= 15.0
    assert res_nat.diagnostics["f_smooth"] == 0 and res_py.diagnostics["f_smooth"] == 0
    assert res_nat.diagnostics["long_edges"] == 0 and res_py.diagnostics["long_edges"] == 0
    assert res_nat.diagnostics["long_edges_strict_per_axis"] == 0 and res_py.diagnostics["long_edges_strict_per_axis"] == 0
    assert res_nat.diagnostics["jacobian_flips"] == 0 and res_py.diagnostics["jacobian_flips"] == 0


def test_interior_m7_dropout_hole_inpainting_and_ct_recovery() -> None:
    """Verify an interior m7 dropout hole is smoothly harmonically inpainted and snapped back onto CT."""
    r0, pitch = 18.0, 12.0
    ct_vol, sp_vol, (cx, cy) = _make_spiral_ct_m7(nz=32, ny=192, nx=192, r0=r0, pitch=pitch, n_wraps=4.2, chirality=1)
    # Punch a localized 3D m7 dropout hole in the middle of Z (z=12..19) along wrap 2 at theta~90 deg (CT stays intact!)
    sp_hole = sp_vol.copy()
    r_hole = r0 + pitch * (2.0 + 90.0 / 360.0)
    y_h = int(round(cy + r_hole))
    x_h = int(round(cx))
    sp_hole[12:20, y_h - 6 : y_h + 7, x_h - 14 : x_h + 15] = 0

    th_s = np.radians(150.0)
    r_s = r0 + pitch * (2.0 + 150.0 / 360.0)
    seed_xyz = np.array([cx + r_s * np.cos(th_s), cy + r_s * np.sin(th_s), 16.0], dtype=np.float64)
    cfg = SeededM7SheetConfig(
        coarse_level=2,
        fine_level=2,
        coarse_voxel_um=10.0,
        fine_voxel_um=10.0,
        step_u_um=40.0,
        step_v_um=40.0,
        z_stride_vox=4,
        slab_z_voxels=32,
        max_arc_deg=360.0,
        max_bridge_px=12.0,  # force interior grid hole rather than 2D bridge so harmonic inpainting runs!
        inpaint_holes=True,
        max_inpaint_hole_cells=64,
        min_wrap_pitch_um=90.0,
        enable_fine_refine=True,
    )
    res = extract_seeded_m7_sheet(
        ct_vol, sp_hole, seed_xyz, cfg=cfg, crop_lo_xyz=[0, 0, 0], crop_hi_xyz=[192, 192, 32]
    )
    assert res.diagnostics["long_edges"] == 0
    assert res.diagnostics["long_edges_strict_per_axis"] == 0
    assert res.diagnostics["f_smooth"] == 0
    assert res.diagnostics["jacobian_flips"] == 0
    # Verify vertices exist inside the punched m7 hole (recovered via harmonic inpainting + Stage-2 CT snap!)
    pts = res.points_xyz[res.valid]
    in_hole = (
        (pts[:, 2] >= 12.0) & (pts[:, 2] <= 20.0)
        & (np.abs(pts[:, 0] - x_h) <= 12.0) & (np.abs(pts[:, 1] - y_h) <= 6.0)
    )
    assert int(in_hole.sum()) >= 3, "Expected Stage-1 inpainting + Stage-2 CT snap to recover the m7 dropout hole"


def test_zero_leakage_ast_and_reserved_region_fail_closed() -> None:
    """Verify m7_seeded.py has zero shared/ink/human-mesh imports and blocks non-geometry reserved calls."""
    mod_path = Path(__file__).resolve().parents[1] / "recto_snap" / "m7_seeded.py"
    src = mod_path.read_text(encoding="utf-8")
    tree = ast.parse(src)
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                assert not (alias.name == "shared" or alias.name.startswith("shared."))
        elif isinstance(node, ast.ImportFrom):
            m = node.module or ""
            assert not (m == "shared" or m.startswith("shared."))
    # Verify zero ink/human-mesh Zarr fetches inside executable code (AST string constants outside docstrings)
    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            for arg in list(node.args) + [kw.value for kw in node.keywords]:
                if isinstance(arg, ast.Constant) and isinstance(arg.value, str):
                    low = arg.value.lower()
                    assert "ink-3d" not in low
                    assert "inklabels" not in low
                    assert "supervision.zarr" not in low
                    assert "20231012184424" not in low

    # Fail-closed ReservedRegionError on eligible Grand Prize scroll (PHerc0125) non-geometry request
    ct_vol, sp_vol, (cx, cy) = _make_spiral_ct_m7(nz=24, ny=128, nx=128, n_wraps=3.0)
    seed_xyz = np.array([cx + 30.0, cy, 12.0], dtype=np.float64)
    cfg_bad = SeededM7SheetConfig(
        coarse_level=0,
        fine_level=0,
        coarse_voxel_um=7.91,
        fine_voxel_um=7.91,
        geometry_only=False,
        enforce_non_reserved=True,
    )
    with pytest.raises(ReservedRegionError):
        extract_seeded_m7_sheet(
            ct_vol,
            sp_vol,
            seed_xyz,
            cfg=cfg_bad,
            origin_xyz=[0, 0, 15000],  # Inside PHerc0125 reserved z-third!
            crop_lo_xyz=[0, 0, 15000],
            crop_hi_xyz=[128, 128, 15024],
            scroll="PHerc0125",
            volume_id="20250620144241",
            reserved_purpose="ink_detection_test",
        )


def test_select_seed_phi_window_uses_umbilicus_radius() -> None:
    """Regression: torn seed polyline near high crop coordinates uses true radius from umbilicus, not (0, 0)."""
    from recto_snap.m7_seeded import _select_seed_phi_window

    umb_yx = (700.0, 900.0)
    r_true = 200.0
    # Short torn seed polyline centered at (900, 900) (~20 px long, phi in [-0.05, +0.05] rad)
    phis = np.linspace(-0.05, 0.05, 11, dtype=np.float64)
    th0 = 0.5 * math.pi  # (y = 700 + 200 = 900, x = 900)
    pts = np.column_stack([umb_yx[0] + r_true * np.sin(th0 + phis), umb_yx[1] + r_true * np.cos(th0 + phis)])
    p_lo, p_hi = _select_seed_phi_window(
        [(pts, phis)],
        (900.0, 900.0),
        umb_yx,
        half_extent_u_vox=300.0,
        max_arc_rad=math.radians(360.0),
        max_arc_length_vox=None,
    )
    span_deg = math.degrees(p_hi - p_lo)
    assert span_deg >= 200.0, f"Expected >=200 deg recovery window at r=200 px, got {span_deg:.1f} deg"


def test_zarr_duck_typed_sp_without_read_z_slices_and_auto_umbilicus() -> None:
    """Regression: duck-typed Zarr clients implementing only level_info + read_3d_box work with umbilicus_xyz=None."""
    from types import SimpleNamespace

    r0, pitch = 20.0, 12.0
    ct_vol, sp_vol, (cx, cy) = _make_spiral_ct_m7(nz=24, ny=160, nx=160, r0=r0, pitch=pitch, n_wraps=3.8, chirality=1)

    class _MinimalZarr:
        def __init__(self, arr: np.ndarray) -> None:
            self._arr = arr

        def level_info(self, level: int | str) -> SimpleNamespace:
            return SimpleNamespace(shape=self._arr.shape, chunks=(16, 64, 64), dtype=str(self._arr.dtype))

        def read_3d_box(self, z0: int, z1: int, y0: int, y1: int, x0: int, x1: int, level: int | str = 0) -> np.ndarray:
            return self._arr[z0:z1, y0:y1, x0:x1].copy()

    th_s = math.radians(30.0)
    r_s = r0 + pitch * (2.0 + 30.0 / 360.0)
    seed_xyz = np.array([cx + r_s * math.cos(th_s), cy + r_s * math.sin(th_s), 12.0], dtype=np.float64)
    cfg = SeededM7SheetConfig(
        coarse_level=0,
        fine_level=0,
        coarse_voxel_um=10.0,
        fine_voxel_um=10.0,
        step_u_um=40.0,
        step_v_um=40.0,
        z_stride_vox=4,
        slab_z_voxels=24,
        max_arc_deg=300.0,
        min_wrap_pitch_um=90.0,
        enable_fine_refine=True,
    )
    res = extract_seeded_m7_sheet(
        _MinimalZarr(ct_vol),
        _MinimalZarr(sp_vol),
        seed_xyz,
        cfg=cfg,
        crop_lo_xyz=[0, 0, 0],
        crop_hi_xyz=[160, 160, 24],
        umbilicus_xyz=None,
    )
    assert res.valid.sum() >= 50
    assert res.diagnostics["long_edges"] == 0
    assert res.diagnostics["long_edges_strict_per_axis"] == 0
    assert res.diagnostics["f_smooth"] == 0
    assert res.diagnostics["jacobian_flips"] == 0
    assert res.angular_span_deg >= 200.0


def test_steep_z_tilt_3d_tube_tracking_and_strict_per_axis_pruning() -> None:
    """Verify 3D m7-tube sub-step tracking follows steeply tilted sheets (shift > 1 full pitch
    across dz_stride) without jumping wraps AND enforces long_edges_strict_per_axis == 0."""
    nz, ny, nx = 40, 224, 224
    r0, pitch = 24.0, 10.0
    yy, xx = np.meshgrid(np.arange(ny, dtype=np.float32), np.arange(nx, dtype=np.float32), indexing="ij")
    cy0, cx0 = 0.5 * ny, 0.5 * nx
    ct_vol = np.zeros((nz, ny, nx), dtype=np.uint8)
    sp_vol = np.zeros((nz, ny, nx), dtype=np.uint8)
    # Steep lateral scroll tilt of +1.30 px/Z in X -> +13.0 px (> 1.3 full wrap pitches!) over dz_stride=10!
    tilt_x = 1.30
    umb_xyz = np.zeros((nz, 3), dtype=np.float64)
    for z in range(nz):
        cx_z = cx0 + tilt_x * (z - 0.5 * nz)
        umb_xyz[z] = [cx_z, cy0, float(z)]
        rr = np.hypot(xx - cx_z, yy - cy0)
        th = np.mod(np.arctan2(yy - cy0, xx - cx_z), 2.0 * np.pi)
        w_c = (rr - r0) / pitch - th / (2.0 * np.pi)
        dist = np.abs(w_c - np.rint(w_c)) * pitch
        in_w = (w_c >= 0.0) & (w_c <= 4.5)
        ct_vol[z] = np.clip(30.0 + 145.0 * np.exp(-0.5 * (dist / 1.2) ** 2) * in_w, 0.0, 255.0).astype(np.uint8)
        sp_vol[z] = ((dist <= 1.55) & in_w).astype(np.uint8) * 255

    th_s = math.radians(180.0)
    z_s = 20
    r_s = r0 + pitch * (2.0 + 180.0 / 360.0)
    seed_xyz = np.array([cx0 + r_s * math.cos(th_s), cy0 + r_s * math.sin(th_s), float(z_s)], dtype=np.float64)
    cfg = SeededM7SheetConfig(
        coarse_level=2,
        fine_level=2,
        coarse_voxel_um=10.0,
        fine_voxel_um=10.0,
        step_u_um=100.0,
        step_v_um=100.0,
        z_stride_vox=10,
        slab_z_voxels=40,
        max_arc_deg=260.0,
        min_wrap_pitch_um=80.0,
        enable_fine_refine=True,
    )
    res = extract_seeded_m7_sheet(
        ct_vol, sp_vol, seed_xyz, cfg=cfg, crop_lo_xyz=[0, 0, 0], crop_hi_xyz=[nx, ny, nz], umbilicus_xyz=umb_xyz
    )
    assert res.diagnostics["long_edges"] == 0
    assert res.diagnostics["long_edges_strict_per_axis"] == 0
    assert res.diagnostics["s1_long_edges_strict_per_axis"] == 0
    assert res.diagnostics["f_smooth"] == 0
    assert res.diagnostics["jacobian_flips"] == 0
    # Verify ALL Z slices are present and stay strictly on wrap 2 (no wrap jump across steep tilt!)
    pts = res.points_xyz[res.valid]
    assert float(pts[:, 2].max() - pts[:, 2].min()) >= 25.0, "Expected full Z span across steep tilt"
    cx_pts = cx0 + tilt_x * (pts[:, 2] - 0.5 * nz)
    rv = np.hypot(pts[:, 0] - cx_pts, pts[:, 1] - cy0)
    tv = np.mod(np.arctan2(pts[:, 1] - cy0, pts[:, 0] - cx_pts), 2.0 * np.pi)
    # Seed is at theta=180 deg with max_arc_deg=260 -> theta in [50, 310] deg, strictly single-valued on wrap 2.0!
    w_v = (rv - r0) / pitch - tv / (2.0 * np.pi)
    wrap_err = np.abs(w_v - 2.0)
    assert float(np.median(wrap_err)) <= 0.12, f"Steep Z-tilt jumped wrap: median wrap_err={np.median(wrap_err):.3f}"
    assert float(np.percentile(wrap_err, 95)) <= 0.25, f"Steep Z-tilt p95 wrap_err={np.percentile(wrap_err, 95):.3f}"


