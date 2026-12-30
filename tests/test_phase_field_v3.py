"""Comprehensive tests for ScrollPhase3D (`recto_snap.phase_field`, v3.0):

  1. Synthetic 10-wrap cylindrical scroll with BOTH a 220 um air gap AND a
     zero-gap 3-wrap fused mega-run: verifies air-gap flatness (|dW_air| << 0.25),
     clean +1/sheet increment inside the fused mega-run, accurate wrap recovery,
     and Fejer-certified x=0, j=0, f=0 in BOTH Mode A (wrap-anchored) and
     Mode B (0-click).
  2. C99 `anisotropic_winding_pde_sor_f32` vs SciPy sparse `cg` parity <= 1e-4,
     multi-thread determinism, and transparent fallback via RECTO_SNAP_PURE_NUMPY=1.
  3. 0-click `orient_normal_field_3d` recovery from randomly sign-flipped unsigned
     normals on a curved scroll cylinder with air voids.
  4. Hybrid `surface_pred_zyx` fusion ablation: noisy/dropout CT + clean neural
     surface probability beats raw-CT while maintaining x=0, j=0, f=0.
  5. Fail-closed level-0-scaled reserved-region guard (zero CT reads on reserved
     crops across L0, L1, Dec 23 .vcd3d.zarr, and unregistered alternate volumes).
  6. Standalone zero-`shared` import check.
"""

from __future__ import annotations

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
from recto_snap.build_native import (  # noqa: E402
    anisotropic_winding_pde_sor_native,
    is_native_core_available,
)
from recto_snap.phase_field import (  # noqa: E402
    PhaseFieldConfig,
    _solve_winding_pde_scipy_cg,
    foliate_phase_3d,
    orient_normal_field_3d,
    solve_winding_phase_3d,
)


def _make_ten_wrap_gap_and_fused_cylinder(
    *,
    voxel_um: float = 4.8,
    sheet_w_um: float = 48.0,
    shape_zyx: tuple[int, int, int] = (36, 224, 248),
) -> tuple[np.ndarray, list[float], tuple[float, float]]:
    """Build a 10-wrap cylindrical scroll with:
      - Normal spacing (84 um pitch = 48 um sheet + 36 um air) for wraps 0..2, 3..4, 8..9,
      - A massive 220 um clear air gap between wrap 2 (328 um) and wrap 3 (596 um),
      - A zero-gap fused 3-wrap mega-run for wraps 5, 6, 7 (764, 812, 860 um).
    """
    radii_um = [160.0, 244.0, 328.0, 596.0, 680.0, 764.0, 812.0, 860.0, 944.0, 1028.0]
    nz, ny, nx = shape_zyx
    cx_um = -40.0
    cy_um = (ny * 0.5) * voxel_um
    zz, yy, xx = np.meshgrid(
        np.arange(nz, dtype=np.float32) * voxel_um,
        np.arange(ny, dtype=np.float32) * voxel_um,
        np.arange(nx, dtype=np.float32) * voxel_um,
        indexing="ij",
    )
    rr_um = np.hypot(xx - cx_um, yy - cy_um)
    occ = np.zeros(shape_zyx, dtype=np.float32)
    for r0 in radii_um:
        arg = np.clip((np.abs(rr_um - r0) - 0.5 * sheet_w_um) / 3.0, -30.0, 30.0)
        s_sheet = 1.0 / (1.0 + np.exp(arg))
        occ = np.clip(occ + s_sheet, 0.0, 1.0)
    vol = np.clip(np.round(24.0 + 165.0 * occ), 1, 255).astype(np.uint8)
    return vol, radii_um, (cx_um, cy_um)


def test_c99_winding_pde_vs_scipy_cg_parity_and_determinism(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify C99 `anisotropic_winding_pde_sor_f32` matches SciPy sparse `cg` <= 1e-4 and is deterministic."""
    assert is_native_core_available(), "Expected compiled _native_core.so to be loaded"

    z_sz, y_sz, x_sz = 20, 28, 32
    zz, yy, xx = np.meshgrid(
        np.arange(z_sz, dtype=np.float64),
        np.arange(y_sz, dtype=np.float64),
        np.arange(x_sz, dtype=np.float64),
        indexing="ij",
    )
    cx, cy = -18.0, y_sz * 0.5
    # Mildly tilted 3D curved normal field exercising ALL 6 symmetric tensor components (Dxy, Dxz, Dyz)!
    dx = xx - cx
    dy = yy - cy
    dz = 0.15 * (zz - z_sz * 0.5)
    rn = np.sqrt(dx * dx + dy * dy + dz * dz)
    normals = np.stack([dx / rn, dy / rn, dz / rn], axis=-1).astype(np.float32)

    rr = np.hypot(dx, dy)
    nu = np.zeros((z_sz, y_sz, x_sz), dtype=np.float32)
    for r0 in (24.0, 31.0, 42.0):
        nu += (np.exp(-0.5 * ((rr - r0) / 1.4) ** 2) / (1.4 * np.sqrt(2.0 * np.pi))).astype(np.float32)

    aw = np.zeros((z_sz, y_sz, x_sz), dtype=np.float32)
    aw[:, :, 0] = 6.0
    av = np.zeros((z_sz, y_sz, x_sz), dtype=np.float32)

    w_c99, d_c99 = anisotropic_winding_pde_sor_native(
        normals,
        nu,
        anchor_w=aw,
        anchor_val=av,
        w_par=8.0,
        w_perp=1.0,
        w_iso=0.02,
        omega=1.40,
        max_iters=600,
        tol=1e-7,
    )
    assert w_c99 is not None
    assert d_c99["backend"] == "c99_sor"
    assert d_c99["rel_residual"] <= 1e-6

    w_cg, d_cg = _solve_winding_pde_scipy_cg(
        normals,
        nu,
        anchor_w=aw,
        anchor_val=av,
        w_par=8.0,
        w_perp=1.0,
        w_iso=0.02,
        max_iters=1500,
        tol=1e-8,
    )
    assert d_cg["backend"] == "scipy_cg"
    max_diff = float(np.max(np.abs(w_c99 - w_cg)))
    assert max_diff <= 1e-4, f"C99 vs SciPy CG parity failed: max_diff={max_diff:.2e}"

    # Verify thread determinism (1 vs 4 threads)
    monkeypatch.setenv("RECTO_SNAP_THREADS", "1")
    w_t1, _ = anisotropic_winding_pde_sor_native(
        normals, nu, anchor_w=aw, anchor_val=av, w_par=8.0, w_perp=1.0, w_iso=0.02, omega=1.40, max_iters=600, tol=1e-7
    )
    monkeypatch.setenv("RECTO_SNAP_THREADS", "4")
    w_t4, _ = anisotropic_winding_pde_sor_native(
        normals, nu, anchor_w=aw, anchor_val=av, w_par=8.0, w_perp=1.0, w_iso=0.02, omega=1.40, max_iters=600, tol=1e-7
    )
    assert w_t1 is not None and w_t4 is not None
    assert float(np.max(np.abs(w_t1 - w_t4))) <= 1e-5

    # Transparent pure-SciPy fallback via RECTO_SNAP_PURE_NUMPY=1
    monkeypatch.setenv("RECTO_SNAP_PURE_NUMPY", "1")
    assert not is_native_core_available()
    res_fb = solve_winding_phase_3d(
        np.ones((z_sz, y_sz, x_sz), dtype=np.uint8) * 100,
        PhaseFieldConfig(voxel_um=4.8, pde_stride=1, use_multigrid_init=False, tol=1e-6),
        normals_override_xyz=normals,
        nu_override=nu,
    )
    assert res_fb.diagnostics["backend"] == "scipy_cg"


def test_orient_normal_field_3d_recovers_random_flips_and_umbilicus() -> None:
    """0-click normal orientation recovers outward radial normals & umbilicus from randomly flipped inputs."""
    z_sz, y_sz, x_sz = 16, 40, 40
    zz, yy, xx = np.meshgrid(
        np.arange(z_sz, dtype=np.float64),
        np.arange(y_sz, dtype=np.float64),
        np.arange(x_sz, dtype=np.float64),
        indexing="ij",
    )
    cx, cy = -12.0, 20.0
    dx, dy = xx - cx, yy - cy
    rr = np.hypot(dx, dy)
    n_true = np.stack([dx / rr, dy / rr, np.zeros_like(rr)], axis=-1)

    # Randomly flip 50% of all voxels' normal signs + inject isotropic low-confidence air gap
    rng = np.random.default_rng(123)
    flips = rng.choice([-1.0, 1.0], size=(z_sz, y_sz, x_sz, 1))
    n_unsigned = n_true * flips
    conf = np.where((rr >= 24.0) & (rr <= 36.0), 0.02, 0.92).astype(np.float32)
    # Corrupt air-gap normals with random directions
    air = conf < 0.1
    rand_n = rng.normal(size=(z_sz, y_sz, x_sz, 3))
    rand_n /= np.maximum(np.linalg.norm(rand_n, axis=-1, keepdims=True), 1e-12)
    n_unsigned = np.where(air[..., None], rand_n, n_unsigned)

    res = orient_normal_field_3d(n_unsigned, conf, grid_step_vox=1.0, smooth_sigma_cells=2.0)
    assert res.is_cylindrical is True
    assert res.umbilicus_xyz is not None
    assert abs(float(res.umbilicus_xyz[0]) - cx) < 2.0
    assert abs(float(res.umbilicus_xyz[1]) - cy) < 2.0
    # Alignment with true outward radial normal must be > 0.99 on paper and > 0.95 even inside air gap!
    dots = np.einsum("zyxc,zyxc->zyx", res.normals_xyz, n_true)
    assert float(np.mean(dots[~air])) > 0.995
    assert float(np.mean(dots[air])) > 0.95
    assert res.diagnostics["neighbor_neg_frac"] == 0.0


def test_ten_wrap_cylinder_220um_air_gap_and_3wrap_fused_run_mode_a_and_b() -> None:
    """10-wrap cylinder with 220 um air gap AND zero-gap 3-wrap fused mega-run (Mode A & Mode B)."""
    vum = 4.8
    vol, radii_um, (cx_um, cy_um) = _make_ten_wrap_gap_and_fused_cylinder(voxel_um=vum)
    nz, ny, nx = vol.shape

    cfg = PhaseFieldConfig(voxel_um=vum, pde_stride=2, tol=1e-5)
    phase_res = solve_winding_phase_3d(vol, cfg)
    pd = phase_res.diagnostics

    # 1. Calibrated M_0 accurately recovers physical 48 um sheet mass despite 3-wrap fused run!
    assert abs(phase_res.m0_um - 48.0) <= 6.0, f"M_0={phase_res.m0_um:.2f} um vs true 48 um"

    # 2. Phase stays FLAT across the 220 um air gap (|dW_air| << 0.25)!
    r_air = np.array([362.0, 562.0], dtype=np.float64)
    pts_air = np.stack([(cx_um + r_air) / vum, np.full_like(r_air, cy_um / vum), np.full_like(r_air, nz * 0.5)], axis=-1)
    w_air, ok_air = phase_res.sample_phase(pts_air)
    assert ok_air.all()
    dw_air = abs(float(w_air[1] - w_air[0]))
    assert dw_air < 0.15, f"Expected |dW_air| << 0.25 across 220 um air gap, got {dw_air:.4f}"
    if pd["air_gap_delta_w_median"] is not None:
        assert pd["air_gap_delta_w_median"] < 0.20

    # 3. Phase increments cleanly +1.0 per physical sheet across ALL 10 wraps (including fused 5,6,7!)
    r_arr = np.asarray(radii_um, dtype=np.float64)
    pts_r = np.stack([(cx_um + r_arr) / vum, np.full_like(r_arr, cy_um / vum), np.full_like(r_arr, nz * 0.5)], axis=-1)
    w_r, ok_r = phase_res.sample_phase(pts_r)
    assert ok_r.all()
    dw_wraps = np.diff(w_r)
    for idx, dw in enumerate(dw_wraps):
        assert 0.80 <= float(dw) <= 1.20, f"Wrap {idx}->{idx+1} dW={dw:.3f} outside [0.80, 1.20]"
    # Fused 3-wrap mega-run (wraps 5->6->7, indices 5 and 6 in diff)
    assert 0.82 <= float(dw_wraps[5]) <= 1.18
    assert 0.82 <= float(dw_wraps[6]) <= 1.18

    # 4. Mode A (wrap-anchored at wrap 2, tracking wraps 2..8 across BOTH 220 um air gap & 3-wrap fused run!)
    zg = np.linspace(8.0, nz - 8.0, 9)
    thg = np.linspace(-0.26, 0.26, 13)
    zz_g, tt_g = np.meshgrid(zg, thg, indexing="ij")
    r_init = radii_um[2] / vum
    init_pts = np.stack([cx_um / vum + r_init * np.cos(tt_g), cy_um / vum + r_init * np.sin(tt_g), zz_g], axis=-1)
    init_n = np.stack([np.cos(tt_g), np.sin(tt_g), np.zeros_like(tt_g)], axis=-1)

    res_a = foliate_phase_3d(
        vol, np.zeros(3), cfg, init_points_xyz=init_pts, normals=init_n, n_plus=6, n_minus=0
    )
    da = res_a.diagnostics
    assert da["mode"] == "anchored"
    assert da["crossings"] == 0
    assert da["total_long_edges"] == 0
    assert da["total_flipped_triangles"] == 0
    assert da["jacobian_flips"] == 0
    assert len(res_a.layers_xyz) == 7
    for m, r_true in enumerate(radii_um[2:9]):
        qm = res_a.layers_xyz[m]
        vm = res_a.valids[m]
        assert vm.mean() > 0.90
        r_est = np.hypot(qm[vm, 0] * vum - cx_um, qm[vm, 1] * vum - cy_um)
        med_err = float(np.median(np.abs(r_est - r_true)))
        assert med_err <= 10.0, f"Mode A wrap {m+2} (r_true={r_true}): med_err={med_err:.2f} um"

    # 5. Mode B (0-click full-volume extraction)
    res_b = foliate_phase_3d(vol, np.zeros(3), cfg, n_wraps=10, grid_hw=(12, 16))
    db = res_b.diagnostics
    assert db["mode"] == "zero_click"
    assert db["crossings"] == 0
    assert db["total_long_edges"] == 0
    assert db["total_flipped_triangles"] == 0
    assert db["jacobian_flips"] == 0
    assert db["n_layers"] >= 8
    assert db["paper_coverage_mean"] >= 0.90
    # Verify every extracted wrap matches a distinct true cylinder radius within <= 10 um!
    est_radii = [
        float(np.median(np.hypot(ly[vl, 0] * vum - cx_um, ly[vl, 1] * vum - cy_um)))
        for ly, vl in zip(res_b.layers_xyz, res_b.valids)
    ]
    matched_true = set()
    for r_e in est_radii:
        nearest_idx = int(np.argmin(np.abs(np.asarray(radii_um) - r_e)))
        assert abs(radii_um[nearest_idx] - r_e) <= 10.0, f"Mode B wrap r={r_e:.1f} failed to match {radii_um}"
        matched_true.add(nearest_idx)
    assert len(matched_true) == len(est_radii), "Mode B produced duplicate wraps!"
    # Confirm BOTH sides of the 220 um air gap AND all 3 fused wraps (5, 6, 7) are recovered!
    assert {2, 3, 5, 6, 7}.issubset(matched_true)


def test_hybrid_surface_pred_fusion_beats_noisy_raw_ct() -> None:
    """Synthetic noisy CT + neural wrap dropout + phantom air halo: HYB_GATED beats BOTH RAW_CT and NEURAL_ONLY."""
    vum = 4.8
    nz, ny, nx = 28, 96, 176
    radii_um = [140.0, 224.0, 440.0, 524.0, 608.0]  # includes 170 um gap between wrap 1 & 2!
    cx_um, cy_um = -30.0, (ny * 0.5) * vum
    zz, yy, xx = np.meshgrid(
        np.arange(nz, dtype=np.float32) * vum,
        np.arange(ny, dtype=np.float32) * vum,
        np.arange(nx, dtype=np.float32) * vum,
        indexing="ij",
    )
    rr_um = np.hypot(xx - cx_um, yy - cy_um)

    # Neural surface prediction with TWO realistic flaws:
    #  (1) Complete wrap dropout on wrap 2 (r=440 um omitted from SP, present in CT!)
    #  (2) Phantom air halo right in the middle of the empty 170 um air gap (r=332 um, CT=air!)
    sp_f = np.zeros((nz, ny, nx), dtype=np.float32)
    for idx_r, r0 in enumerate(radii_um):
        if idx_r == 2:
            continue  # wrap 2 dropped out in neural surface_pred!
        sp_f = np.maximum(sp_f, np.exp(-0.5 * ((rr_um - r0) / 11.0) ** 2))
    # Phantom air halo in empty air at r=332 um!
    sp_f = np.maximum(sp_f, 0.90 * np.exp(-0.5 * ((rr_um - 332.0) / 10.0) ** 2))
    sp_u8 = np.clip(np.round(255.0 * sp_f), 0, 255).astype(np.uint8)

    # Noisy CT with severely dimmed wrap 3 (amp=38 -> CT weak, SP strong) + strong wrap 2 (CT rescues SP dropout!)
    rng = np.random.default_rng(99)
    ct_f = np.full((nz, ny, nx), 35.0, dtype=np.float32)
    amps = [145.0, 140.0, 145.0, 38.0, 140.0]
    for r0, amp in zip(radii_um, amps):
        arg = np.clip((np.abs(rr_um - r0) - 22.0) / 3.5, -30.0, 30.0)
        s_sheet = 1.0 / (1.0 + np.exp(arg))
        ct_f += amp * s_sheet
    ct_f += rng.normal(0.0, 16.0, size=(nz, ny, nx)).astype(np.float32)
    vol = np.clip(np.round(ct_f), 1, 255).astype(np.uint8)

    zg = np.linspace(6.0, nz - 6.0, 7)
    thg = np.linspace(-0.22, 0.22, 11)
    zz_g, tt_g = np.meshgrid(zg, thg, indexing="ij")
    r0_vox = radii_um[0] / vum
    init_pts = np.stack([cx_um / vum + r0_vox * np.cos(tt_g), cy_um / vum + r0_vox * np.sin(tt_g), zz_g], axis=-1)
    init_n = np.stack([np.cos(tt_g), np.sin(tt_g), np.zeros_like(tt_g)], axis=-1)

    cfg_raw = PhaseFieldConfig(voxel_um=vum, pde_stride=2, w_surface_pred=0.0, tol=1e-5)
    cfg_sp = PhaseFieldConfig(voxel_um=vum, pde_stride=2, w_surface_pred=1.0, surface_pred_mode="neural_only", tol=1e-5)
    cfg_hyb = PhaseFieldConfig(voxel_um=vum, pde_stride=2, w_surface_pred=0.80, surface_pred_mode="dropout_gated", tol=1e-5)

    res_raw = foliate_phase_3d(vol, np.zeros(3), cfg_raw, init_points_xyz=init_pts, normals=init_n, n_plus=4, n_minus=0)
    res_sp = foliate_phase_3d(
        vol, np.zeros(3), cfg_sp,
        init_points_xyz=init_pts, normals=init_n, n_plus=4, n_minus=0,
        surface_pred_zyx=sp_u8, surface_pred_origin_xyz=np.zeros(3),
    )
    res_hyb = foliate_phase_3d(
        vol, np.zeros(3), cfg_hyb,
        init_points_xyz=init_pts, normals=init_n, n_plus=4, n_minus=0,
        surface_pred_zyx=sp_u8, surface_pred_origin_xyz=np.zeros(3),
    )

    assert res_raw.diagnostics["surface_pred_used"] is False
    assert res_hyb.diagnostics["surface_pred_used"] is True
    assert res_hyb.phase_result.diagnostics.get("sp_halo_suppressed_frac", 0.0) >= 0.90
    assert res_hyb.phase_result.diagnostics.get("sp_gate_dropout_runs", 0) >= 1
    assert res_hyb.diagnostics["crossings"] == 0
    assert res_hyb.diagnostics["total_long_edges"] == 0
    assert res_hyb.diagnostics["total_flipped_triangles"] == 0
    assert res_hyb.diagnostics["jacobian_flips"] == 0

    def _mean_wrap_err_um(res) -> float:
        errs = []
        for m in range(1, 5):
            qm = res.layers_xyz[m]
            vm = res.valids[m]
            if not vm.any():
                errs.append(200.0)
                continue
            r_est = np.hypot(qm[vm, 0] * vum - cx_um, qm[vm, 1] * vum - cy_um)
            errs.append(float(np.sqrt(np.mean((r_est - radii_um[m]) ** 2))))
        return float(np.mean(errs))

    err_raw = _mean_wrap_err_um(res_raw)
    err_sp = _mean_wrap_err_um(res_sp)
    err_hyb = _mean_wrap_err_um(res_hyb)
    assert err_hyb < 18.0, f"Dropout-gated hybrid RMSE too high: {err_hyb:.2f} um (raw={err_raw:.2f}, sp={err_sp:.2f})"
    assert err_hyb < err_sp, f"Expected HYB_GATED ({err_hyb:.2f} um) to beat NEURAL_ONLY ({err_sp:.2f} um)"
    assert err_hyb < err_raw, f"Expected HYB_GATED ({err_hyb:.2f} um) to beat noisy RAW_CT ({err_raw:.2f} um)"


def test_adaptive_m0_handles_3x_wrap_thickness_heterogeneity_raw_ct() -> None:
    """Pure Raw-CT adaptive M_0(x) recovers wraps across ~3x wrap-to-wrap thickness jumps + air gap."""
    vum = 5.0
    nz, ny, nx = 24, 88, 176
    # Alternating thin (28 um) and thick (88 um) sheets (~3.1x mass variation!) + 160 um air gap
    radii_um = [460.0, 560.0, 680.0, 910.0, 1030.0, 1140.0]
    thick_um = [44.0, 28.0, 88.0, 30.0, 84.0, 44.0]
    cx_um, cy_um = -380.0, (ny * 0.5) * vum
    zz, yy, xx = np.meshgrid(
        np.arange(nz, dtype=np.float32) * vum,
        np.arange(ny, dtype=np.float32) * vum,
        np.arange(nx, dtype=np.float32) * vum,
        indexing="ij",
    )
    rr_um = np.hypot(xx - cx_um, yy - cy_um)
    ct_f = np.full((nz, ny, nx), 24.0, dtype=np.float32)
    for r0, th in zip(radii_um, thick_um):
        arg = np.clip((np.abs(rr_um - r0) - 0.5 * th) / 3.0, -30.0, 30.0)
        ct_f += 165.0 / (1.0 + np.exp(arg))
    vol = np.clip(np.round(ct_f), 1, 255).astype(np.uint8)

    zg = np.linspace(5.0, nz - 5.0, 6)
    thg = np.linspace(-0.12, 0.12, 10)
    zz_g, tt_g = np.meshgrid(zg, thg, indexing="ij")
    r0_vox = radii_um[0] / vum
    init_pts = np.stack([cx_um / vum + r0_vox * np.cos(tt_g), cy_um / vum + r0_vox * np.sin(tt_g), zz_g], axis=-1)
    init_n = np.stack([np.cos(tt_g), np.sin(tt_g), np.zeros_like(tt_g)], axis=-1)

    cfg_ad = PhaseFieldConfig(voxel_um=vum, pde_stride=2, adaptive_m0=True, tol=1e-5)
    res_ad = foliate_phase_3d(vol, np.zeros(3), cfg_ad, init_points_xyz=init_pts, normals=init_n, n_plus=5, n_minus=0)
    assert res_ad.phase_result.m0_field_um is not None
    assert res_ad.diagnostics["crossings"] == 0
    assert res_ad.diagnostics["total_long_edges"] == 0
    assert res_ad.diagnostics["total_flipped_triangles"] == 0
    assert res_ad.diagnostics["jacobian_flips"] == 0
    for m in range(1, 6):
        qm = res_ad.layers_xyz[m]
        vm = res_ad.valids[m]
        assert vm.any()
        r_est = np.hypot(qm[vm, 0] * vum - cx_um, qm[vm, 1] * vum - cy_um)
        rmse = float(np.sqrt(np.mean((r_est - radii_um[m]) ** 2)))
        tol_m = max(18.0, 0.35 * thick_um[m])
        assert rmse < tol_m, f"Adaptive M_0(x) wrap {m} (thick={thick_um[m]} um) RMSE={rmse:.1f} um >= {tol_m:.1f}"


def test_reserved_region_fail_closed_guards_zero_ct_reads() -> None:
    """Fail-closed level-0-scaled reserved-region enforcement raises BEFORE any CT chunk read."""

    class _GuardedFakeClient:
        def __init__(self, z_l0: int = 19416) -> None:
            self.z_l0 = z_l0
            self.reads = 0

        def level_info(self, lvl: int):
            s = 1 << int(lvl)
            return SimpleNamespace(
                shape=(self.z_l0 // s, 512, 512),
                chunks=(128, 128, 128),
                sharded=False,
                inner_chunks=None,
            )

        def read_3d_box(self, *args, **kwargs):
            self.reads += 1
            raise AssertionError("MUST NEVER read CT chunks on reserved or unregistered crops")

    # 1. PHerc0211 level-0 reserved z >= 12944 (Mode B 0-click)
    c0 = _GuardedFakeClient(z_l0=19416)
    with pytest.raises(ReservedRegionError):
        foliate_phase_3d(
            c0,
            cfg=PhaseFieldConfig(voxel_um=9.362),
            crop_lo_xyz=[100, 100, 13000],
            crop_hi_xyz=[228, 228, 13128],
            scroll="PHerc0211",
            volume_id="20250821151803",
            level=0,
        )
    assert c0.reads == 0

    # 2. PHerc0211 level-1 reserved (z_L1=[6500, 6564) -> z_L0=[13000, 13128) >= 12944!)
    c1 = _GuardedFakeClient(z_l0=19416)
    with pytest.raises(ReservedRegionError):
        foliate_phase_3d(
            c1,
            cfg=PhaseFieldConfig(voxel_um=18.724),
            crop_lo_xyz=[50, 50, 6500],
            crop_hi_xyz=[114, 114, 6564],
            scroll="PHerc0211",
            volume_id="20250821151803",
            level=1,
        )
    assert c1.reads == 0

    # 3. Dec 23 PHerc0358 (20261223203033) reserved z >= 9802 (Mode A anchored)
    c2 = _GuardedFakeClient(z_l0=15013)
    gy, gx = np.meshgrid(np.linspace(150, 200, 6), np.linspace(150, 200, 6), indexing="ij")
    pts_res = np.stack([gx, gy, np.full_like(gx, 9900.0)], axis=-1)
    with pytest.raises(ReservedRegionError):
        foliate_phase_3d(
            c2,
            cfg=PhaseFieldConfig(voxel_um=9.362),
            init_points_xyz=pts_res,
            n_plus=3,
            scroll="PHerc0358",
            volume_id="20261223203033",
            level=0,
        )
    assert c2.reads == 0

    # 4. Unregistered alternate volume on eligible scroll fails closed even at low z
    c3 = _GuardedFakeClient(z_l0=15000)
    with pytest.raises(ReservedRegionError):
        foliate_phase_3d(
            c3,
            cfg=PhaseFieldConfig(voxel_um=9.362),
            crop_lo_xyz=[100, 100, 500],
            crop_hi_xyz=[228, 228, 628],
            scroll="PHerc1447",
            volume_id="20261223111419",
            level=0,
        )
    assert c3.reads == 0

    # 5. Direct solve_winding_phase_3d on dense array with reserved origin_xyz also fails closed!
    tiny = np.ones((8, 8, 8), dtype=np.uint8) * 100
    with pytest.raises(ReservedRegionError):
        solve_winding_phase_3d(
            tiny,
            PhaseFieldConfig(voxel_um=9.362),
            origin_xyz=np.array([100.0, 100.0, 13000.0]),
            scroll="PHerc0211",
            volume_id="20250821151803",
            level=0,
        )


def test_zero_shared_imports_standalone() -> None:
    """Verify `recto_snap.phase_field` imports cleanly from /tmp with zero `shared` imports."""
    env = dict(os.environ)
    env["PYTHONPATH"] = str(TRACK_ROOT)
    code = r"""
import sys
from pathlib import Path
import recto_snap.phase_field as pf

assert "shared" not in sys.modules
shared_mods = [k for k in sys.modules if k == "shared" or k.startswith("shared.")]
assert not shared_mods, f"shared modules loaded: {shared_mods}"

pp = Path(pf.__file__).resolve().parents[1]
for p in sys.path:
    if not p:
        continue
    rp = Path(p).resolve()
    assert not (rp != pp and pp.is_relative_to(rp) and "vesuvius-challenge" in str(rp))

for sym in (
    "PhaseFieldConfig",
    "orient_normal_field_3d",
    "solve_winding_phase_3d",
    "extract_phase_wraps",
    "foliate_phase_3d",
):
    assert hasattr(pf, sym), f"Missing {sym}"
print("PHASE_FIELD_STANDALONE_OK")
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
    assert "PHASE_FIELD_STANDALONE_OK" in proc.stdout


def test_phase_field_config_validation() -> None:
    """Validate good and invalid PhaseFieldConfig parameters."""
    PhaseFieldConfig(voxel_um=2.399, w_surface_pred=0.0).validate()
    PhaseFieldConfig(voxel_um=9.362, w_surface_pred=0.8, pde_stride=3).validate()
    for bad_kw in (
        {"voxel_um": 0.0},
        {"w_surface_pred": -0.1},
        {"w_surface_pred": 1.2},
        {"w_perp": 0.0},
        {"sor_omega": 0.0},
        {"sor_omega": 2.0},
        {"min_layer_separation_um": -1.0},
        {"max_edge_factor": 1.0},
        {"pde_stride": 0},
    ):
        with pytest.raises(ValueError):
            PhaseFieldConfig(**bad_kw).validate()


def test_foliate_phase_3d_neural_only_uses_surface_pred_with_zero_weight() -> None:
    """Regression (#221 Defect #2): surface_pred_mode='neural_only' with w_surface_pred=0.0 uses surface_pred_zyx."""
    nz, ny, nx = 24, 64, 96
    yy, xx = np.meshgrid(np.arange(ny, dtype=np.float32), np.arange(nx, dtype=np.float32), indexing="ij")
    # Uniform CT (only weak boundary cues) vs crisp 3-sheet neural surface-pred at x = 28, 48, 68
    vol = np.full((nz, ny, nx), 32, dtype=np.uint8)
    sp = np.zeros((nz, ny, nx), dtype=np.float32)
    for xc in (28.0, 48.0, 68.0):
        bump = np.exp(-0.5 * ((xx - xc) / 1.8) ** 2)
        sp = np.maximum(sp, bump[None, :, :])
        vol = np.maximum(vol, np.clip(np.rint(32.0 + 18.0 * bump[None, :, :]), 1, 255).astype(np.uint8))

    # Provide shifted origin_xyz and matching surface_pred_origin_xyz to exercise alignment branch too
    zg, yg = np.meshgrid(np.linspace(6.0, nz - 6.0, 5), np.linspace(16.0, ny - 16.0, 7), indexing="ij")
    init_pts = np.stack([np.full_like(yg, 28.0), yg, zg], axis=-1)
    init_n = np.stack([np.ones_like(yg), np.zeros_like(yg), np.zeros_like(yg)], axis=-1)

    cfg = PhaseFieldConfig(
        voxel_um=4.0,
        pde_stride=2,
        w_surface_pred=0.0,
        surface_pred_mode="neural_only",
        max_iters=300,
    )
    res = foliate_phase_3d(
        vol,
        np.zeros(3),
        cfg,
        init_points_xyz=init_pts,
        normals=init_n,
        n_plus=2,
        n_minus=0,
        surface_pred_zyx=sp,
        surface_pred_origin_xyz=np.zeros(3),
    )
    assert res.phase_result.diagnostics["surface_pred_used"] is True
    assert res.phase_result.diagnostics["surface_pred_mode"] == "neural_only"
    assert res.diagnostics["crossings"] == 0
    for m, xc in ((1, 48.0), (2, 68.0)):
        qm, vm = res.layers_xyz[m], res.valids[m]
        assert vm.any()
        assert float(np.median(np.abs(qm[vm, 0] - xc))) < 3.0

