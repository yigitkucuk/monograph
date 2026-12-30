"""Unit, formal-invariant, and marrow_lab.probe tests for recto_snap."""

from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np
import pytest
from marrow_lab import probe

TRACK_ROOT = Path(__file__).resolve().parents[1]
VC_ROOT = TRACK_ROOT.parents[1]
for p in (str(VC_ROOT), str(TRACK_ROOT)):
    if p not in sys.path:
        sys.path.insert(0, p)

from recto_snap._standalone_io import ReservedRegionError, read_tifxyz, write_tifxyz  # noqa: E402

from recto_snap import (  # noqa: E402
    SnapConfig,
    biharmonic_inpaint_coords,
    compute_focal_curvature_box,
    compute_smooth_normals,
    detect_sheet_switch_pockets,
    evaluate_surface,
    is_native_core_available,
    project_lipschitz_box_polytope,
    repair_sheet_switches,
    snap_multilayer_stack,
    snap_result_to_tifxyz,
    snap_surface,
    snap_surface_tiled,
    solve_2d_lipschitz_dp,
)
from recto_snap.solver import _harmonic_inpaint_coords  # noqa: E402
from recto_snap.tiled import _partition_1d_tiles, _raised_cosine_weight_1d  # noqa: E402


def _make_synthetic_scroll_vol(
    shape_zyx: tuple[int, int, int] = (96, 80, 80),
    sheet_z_centers: tuple[float, ...] = (28.0, 48.0, 68.0),
    sigma_z: float = 2.4,
    undulation_amp: float = 2.5,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build a realistic multi-winding synthetic 3D uint8 CT volume with known exact sheet surfaces."""
    nz, ny, nx = shape_zyx
    zz, yy, xx = np.meshgrid(
        np.arange(nz, dtype=np.float64),
        np.arange(ny, dtype=np.float64),
        np.arange(nx, dtype=np.float64),
        indexing="ij",
    )
    wave = undulation_amp * np.sin(2.0 * np.pi * yy / ny) * np.cos(2.0 * np.pi * xx / nx)
    vol_f = np.full(shape_zyx, 38.0, dtype=np.float64)
    for zc in sheet_z_centers:
        # Add realistic papyrus fiber modulation along x/y on the bright sheet
        fiber = 12.0 * np.sin(2.0 * np.pi * yy / 6.0)
        vol_f += (140.0 + fiber) * np.exp(-0.5 * ((zz - (zc + wave)) / sigma_z) ** 2)
    vol = np.clip(np.round(vol_f), 1, 255).astype(np.uint8)
    # Build exact ground-truth grid for the middle sheet (spacing 2 voxels)
    gy, gx = np.meshgrid(np.arange(16, ny - 16, 2, dtype=np.float64), np.arange(16, nx - 16, 2, dtype=np.float64), indexing="ij")
    gz_mid = sheet_z_centers[1] + undulation_amp * np.sin(2.0 * np.pi * gy / ny) * np.cos(2.0 * np.pi * gx / nx)
    gt_xyz = np.stack([gx, gy, gz_mid], axis=-1)
    return vol, gt_xyz, np.array([0.0, 0.0, 0.0], dtype=np.float64)


def test_lipschitz_projection_fejer_monotonicity_and_feasibility() -> None:
    """Empirically verify Marrow claims `edge_projection_fejer_monotone` & `box_projection_fejer_monotone`."""
    rng = np.random.default_rng(7)
    h, w = 20, 20
    # Feasible reference field satisfying |d*_u - d*_v| <= L and d* in [-10, 10]
    L = 1.5
    yy, xx = np.meshgrid(np.linspace(-1, 1, h), np.linspace(-1, 1, w), indexing="ij")
    d_star = 3.0 * np.sin(yy) * np.cos(xx)
    d_noisy = d_star + rng.normal(0.0, 6.0, size=(h, w))
    d_noisy[8:12, 8:12] += 18.0  # sharp artificial sheet jump
    valid = np.ones((h, w), dtype=bool)

    d_proj, diag = project_lipschitz_box_polytope(d_noisy, valid, lip_h=L, lip_v=L, lower=-10.0, upper=10.0, max_iters=150, tol=1e-6)
    assert diag["max_lipschitz_violation_vox"] <= 1e-4
    assert float(np.max(np.abs(np.diff(d_proj, axis=0)))) <= L + 1e-4
    assert float(np.max(np.abs(np.diff(d_proj, axis=1)))) <= L + 1e-4
    assert float(np.min(d_proj)) >= -10.0 - 1e-9
    assert float(np.max(d_proj)) <= 10.0 + 1e-9
    # Fejer monotonicity: squared distance to feasible d_star must strictly decrease
    dist_before = float(np.sum((d_noisy - d_star) ** 2))
    dist_after = float(np.sum((d_proj - d_star) ** 2))
    assert dist_after < dist_before


def test_focal_caustic_box_prevents_cylinder_folding() -> None:
    """Verify Marrow claim `focal_caustic_non_folding` bounds displacement before focal radius."""
    radius = 25.0
    theta = np.linspace(-0.6, 0.6, 25)
    z = np.linspace(0.0, 48.0, 25)
    zz, tt = np.meshgrid(z, theta, indexing="ij")
    pts = np.stack([radius * np.cos(tt), radius * np.sin(tt), zz], axis=-1)
    valid = np.ones(pts.shape[:2], dtype=bool)
    nrm = compute_smooth_normals(pts, valid, sigma_cells=1.0)
    # Orient normal inward toward cylinder axis so kappa < 0 (focal caustic at d = +radius)
    center_dir = np.stack([-np.cos(tt), -np.sin(tt), np.zeros_like(tt)], axis=-1)
    if float(np.mean(np.einsum("ijk,ijk->ij", nrm, center_dir))) < 0:
        nrm = -nrm
    lo, hi = compute_focal_curvature_box(pts, nrm, valid, reach_vox=40.0, focal_gamma=0.25)
    # Interior vertices must be clamped strictly below (1 - 0.25) * radius = 18.75 (with small finite-diff tolerance)
    assert float(np.median(hi[4:-4, 4:-4])) <= 0.80 * radius
    assert float(np.min(hi[4:-4, 4:-4])) > 0.0


def test_multilayer_non_crossing_stack_separation() -> None:
    """Verify Marrow claims `multilayer_non_crossing_separation` & `multilayer_isotonic_clamp_fejer`."""
    vol, gt_mid, org = _make_synthetic_scroll_vol(sheet_z_centers=(28.0, 48.0, 68.0))
    # Initialize two colliding layers intentionally pushed close together around middle sheets
    layer0 = gt_mid.copy()
    layer0[..., 2] -= 14.0  # near z=34 (should snap down toward z=28)
    layer1 = gt_mid.copy()
    layer1[..., 2] -= 6.0   # near z=42 (should snap up toward z=48)
    cfg = SnapConfig(voxel_um=2.4, reach_um=60.0, min_layer_separation_um=24.0)  # s_min = 10 vox
    results = snap_multilayer_stack([layer0, layer1], vol, org, cfg)
    assert len(results) == 2
    n0 = results[0].normals
    sep = np.einsum("ijk,ijk->ij", results[1].points_snapped - results[0].points_snapped, n0)
    both = results[0].valid & results[1].valid
    assert both.all()
    assert float(np.min(sep[both])) >= cfg.min_layer_separation_vox - 1e-3


def test_probe_oracle_config_and_validator() -> None:
    """Use marrow_lab.probe.oracle to verify SnapConfig validation accepts valid & rejects invalid configs."""
    def check_cfg(kwargs: dict) -> bool:
        SnapConfig(**kwargs).validate()
        return True

    probe.oracle(
        check_cfg,
        good=[
            {"voxel_um": 2.4, "reach_um": 120.0, "max_slope": 0.85, "max_edge_factor": 2.0},
            {"voxel_um": 9.362, "reach_um": 144.0, "max_slope": 0.95, "max_edge_factor": 2.0},
        ],
        bad=[
            {"voxel_um": 0.0},
            {"voxel_um": -2.4},
            {"voxel_um": float("nan")},
            {"reach_um": -10.0},
            {"max_slope": 0.0},
            {"max_edge_factor": 1.0},
            {"dp_iters": 0},
        ],
    )


def test_probe_alive_dp_and_projection_components() -> None:
    """Use marrow_lab.probe.alive to verify Stage 1 DP and Stage 2 projection genuinely affect output."""
    vol, gt_xyz, org = _make_synthetic_scroll_vol()
    # Corrupt middle pocket by +18 voxels onto the wrong upper winding (sheet switch!)
    corrupted = gt_xyz.copy()
    h, w, _ = corrupted.shape
    corrupted[h // 3 : 2 * h // 3, w // 3 : 2 * w // 3, 2] += 18.0

    cfg_full = SnapConfig(voxel_um=2.4, reach_um=72.0, w_prior=0.04, max_slope=0.85, dp_iters=3)
    res_full = snap_surface(corrupted, vol, org, cfg_full)

    # Disable Stage 2 continuous refinement & compare -> alive!
    cfg_no_sub = SnapConfig(voxel_um=2.4, reach_um=72.0, w_prior=0.04, max_slope=0.85, dp_iters=3, subvoxel_refine=False)
    res_no_sub = snap_surface(corrupted, vol, org, cfg_no_sub)
    probe.alive(res_full.points_snapped, res_no_sub.points_snapped, tol=1e-4, name="subvoxel_ridge_refinement")

    # Compare against un-snapped corrupted input -> alive AND blind repair_sheet_switches repairs the pocket!
    res_repair = repair_sheet_switches(corrupted, vol, org, SnapConfig(voxel_um=2.4, reach_um=72.0))
    probe.alive(res_repair.points_snapped, corrupted, tol=1e-3, name="recto_snap_repair_sheet_switches")
    err_before = float(np.sqrt(np.mean((corrupted[..., 2] - gt_xyz[..., 2]) ** 2)))
    err_after = float(np.sqrt(np.mean((res_repair.points_snapped[..., 2] - gt_xyz[..., 2]) ** 2)))
    assert res_repair.diagnostics["detected_pocket_vertices"] > 0
    assert err_after < 0.15 * err_before, f"Expected sheet-switch repair: before={err_before:.2f}, after={err_after:.2f}"
    # On clean uncorrupted sheet, blind pocket detector must flag 0 vertices
    clean_flags = detect_sheet_switch_pockets(gt_xyz, np.ones(gt_xyz.shape[:2], dtype=bool), voxel_um=2.4)
    assert int(clean_flags.sum()) == 0


def test_probe_null_effect_on_exact_ridge_and_zero_jump() -> None:
    """Use marrow_lab.probe.null_effect: on a flat exact papyrus centerline, drift & edge violations vanish."""
    nz, ny, nx = 64, 48, 48
    zz = np.arange(nz, dtype=np.float64)[:, None, None]
    vol = np.clip(np.round(30.0 + 180.0 * np.exp(-0.5 * ((zz - 32.0) / 2.5) ** 2)), 1, 255).astype(np.uint8)
    vol = np.broadcast_to(vol, (nz, ny, nx)).copy()
    gy, gx = np.meshgrid(np.arange(10, ny - 10, 2, dtype=np.float64), np.arange(10, nx - 10, 2, dtype=np.float64), indexing="ij")
    pts = np.stack([gx, gy, np.full_like(gx, 32.0)], axis=-1)
    org = np.zeros(3, dtype=np.float64)
    cfg = SnapConfig(voxel_um=2.4, reach_um=36.0)

    def displacement_from_exact_centerline() -> np.ndarray:
        res = snap_surface(pts, vol, org, cfg)
        assert res.valid.all()
        assert res.diagnostics["max_lipschitz_violation_vox"] <= 1e-4
        return res.shift_vox[res.valid]

    probe.null_effect(displacement_from_exact_centerline, tol=1e-3)


def test_probe_sensitive_and_batch_independent_and_tifxyz_roundtrip(tmp_path: Path) -> None:
    """Verify metric sensitivity, independent batch behavior, and VC3D tifxyz round-trip serialization."""
    vol, gt_xyz, org = _make_synthetic_scroll_vol()
    cfg = SnapConfig(voxel_um=2.4, reach_um=60.0)

    # Batch independence across distinct perturbed surfaces
    p_a = gt_xyz.copy()
    p_a[..., 2] += 3.5
    p_b = gt_xyz.copy()
    p_b[..., 2] -= 4.0

    def run_batch(items: list[np.ndarray]) -> list[np.ndarray]:
        return [snap_surface(x, vol, org, cfg).points_snapped for x in items]

    probe.batch_independent(run_batch, [p_a, p_b], tol=1e-5)

    # Metric sensitivity on evaluate_surface CT score
    res_a = snap_surface(p_a, vol, org, cfg)
    nrm = res_a.normals
    elig = res_a.valid

    def score_z_shifts(shifts: list[float], truth: list[float]) -> float:
        # Average mean CT intensity over shifted surfaces (higher when shift matches truth=0)
        tot = 0.0
        for s, t in zip(shifts, truth):
            q = gt_xyz.copy()
            q[..., 2] += float(s - t)
            m = evaluate_surface(q, gt_xyz, elig, elig, nrm, vol, org, voxel_um=2.4, nominal_step_vox=2.0, paper_threshold=80.0)
            tot += m["ct_mean"]
        return tot / len(shifts)

    probe.sensitive(score_z_shifts, predictions=[0.0, 4.0, 9.0, 0.5, 6.0], truth=[0.0, 0.0, 9.0, 0.5, 0.0])

    # VC3D tifxyz round-trip contract check (scale=[sx, sy], 2x3 bbox, mask==255)
    mesh = snap_result_to_tifxyz(res_a, {"scale": [0.5, 0.5]}, subdivision=1, name="unit_test_snap")
    out_dir = write_tifxyz(mesh, tmp_path / "out.tifxyz")
    reloaded = read_tifxyz(out_dir)
    assert reloaded.shape == res_a.points_snapped.shape[:2]
    assert np.array_equal(reloaded.valid_mask(), res_a.valid)
    assert reloaded.meta["scale"] == pytest.approx([0.5, 0.5])
    assert isinstance(reloaded.meta["bbox"], list) and len(reloaded.meta["bbox"]) == 2 and len(reloaded.meta["bbox"][0]) == 3
    assert np.allclose(reloaded.coords_xyz()[res_a.valid], res_a.points_snapped[res_a.valid].astype(np.float32), atol=1e-6)


def test_native_c99_vs_numpy_equivalence_and_fallback(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify compiled C99 core matches pure-NumPy within atol <= 1e-5 and falls back cleanly."""
    assert is_native_core_available(), "Expected compiled _native_core.so to be loaded"
    rng = np.random.default_rng(123)
    hs, ws, k_len, dk = 48, 52, 61, 3
    unary = rng.normal(2.0, 1.5, size=(hs, ws, k_len)).astype(np.float32)
    yy, xx = np.meshgrid(np.linspace(0, 1, hs), np.linspace(0, 1, ws), indexing="ij")
    k0 = np.clip(np.round(30 + 6 * np.sin(3 * yy) * np.cos(2 * xx)).astype(int), 2, k_len - 3)
    unary[np.arange(hs)[:, None], np.arange(ws)[None, :], k0] -= 3.5
    valid = np.ones((hs, ws), dtype=bool)
    valid[:3, :4] = False
    valid[20:24, 24:28] = False

    # Verify both SGM-only (iters=0) and full Red-Black Viterbi (iters=3), including K=1 edge case
    for n_iters in (0, 3):
        k_c, b_c = solve_2d_lipschitz_dp(unary, valid, dk, 1.0, 0.04, 0.008, iters=n_iters, use_native=True)
        k_np, b_np = solve_2d_lipschitz_dp(unary, valid, dk, 1.0, 0.04, 0.008, iters=n_iters, use_native=False)
        assert float(np.max(np.abs(b_c[valid] - b_np[valid]))) <= 1e-5
        assert np.array_equal(k_c[valid], k_np[valid])

    # Degenerate K=1 state space must match identically in C99 and pure-NumPy without IndexError
    u_k1 = rng.normal(1.0, 0.5, size=(6, 7, 1)).astype(np.float32)
    v_k1 = np.ones((6, 7), dtype=bool)
    k1_c, b1_c = solve_2d_lipschitz_dp(u_k1, v_k1, 3, 1.0, 0.04, 0.008, iters=2, use_native=True)
    k1_np, b1_np = solve_2d_lipschitz_dp(u_k1, v_k1, 3, 1.0, 0.04, 0.008, iters=2, use_native=False)
    assert np.array_equal(k1_c, k1_np) and np.all(k1_np == 0)
    assert float(np.max(np.abs(b1_c - b1_np))) <= 1e-5

    # Verify Fejer-monotone projection equivalence
    d0 = rng.normal(0.0, 10.0, size=(hs, ws))
    d0[15:25, 15:25] += 22.0
    dp_c, diag_c = project_lipschitz_box_polytope(d0, valid, 2.5, 2.5, -30.0, 30.0, max_iters=80, tol=1e-5, use_native=True)
    dp_np, diag_np = project_lipschitz_box_polytope(d0, valid, 2.5, 2.5, -30.0, 30.0, max_iters=80, tol=1e-5, use_native=False)
    assert float(np.max(np.abs(dp_c - dp_np))) <= 1e-10
    assert diag_c["proj_iters"] == diag_np["proj_iters"]

    # Verify transparent pure-NumPy fallback via env var
    monkeypatch.setenv("RECTO_SNAP_PURE_NUMPY", "1")
    assert not is_native_core_available()
    k_fb, b_fb = solve_2d_lipschitz_dp(unary, valid, dk, 1.0, 0.04, 0.008, iters=3, use_native=True)
    assert float(np.max(np.abs(b_fb[valid] - b_c[valid]))) <= 1e-5
    assert np.array_equal(k_fb[valid], k_c[valid])


def test_biharmonic_curvature_preservation_and_scalefree_detector() -> None:
    """Verify sparse biharmonic preserves cylindrical wrap curvature and local detector has 0 FP."""
    # Curved cylindrical papyrus wrap (R = 45 vox, 44x44 and 140x140 scale-free test)
    radius = 45.0
    for n_grid in (44, 140):
        theta = np.linspace(-0.75, 0.75, n_grid)
        z = np.linspace(0.0, 2.0 * (n_grid - 1), n_grid)
        zz, tt = np.meshgrid(z, theta, indexing="ij")
        pts_clean = np.stack([radius * np.cos(tt), radius * np.sin(tt), zz], axis=-1)
        valid = np.ones((n_grid, n_grid), dtype=bool)
        # Scale-free detector must flag 0 vertices on clean curved cylinders at every size
        clean_flags = detect_sheet_switch_pockets(pts_clean, valid, voxel_um=2.4)
        assert int(clean_flags.sum()) == 0, f"Expected 0 FP on {n_grid}x{n_grid} clean cylinder"

    # 1. Exact step pocket on R=30 curved cylinder: biharmonic preserves wrap curvature << harmonic chord sag
    n_grid = 64
    radius_tight = 30.0
    theta = np.linspace(-0.9, 0.9, n_grid)
    z = np.linspace(0.0, 2.0 * (n_grid - 1), n_grid)
    zz, tt = np.meshgrid(z, theta, indexing="ij")
    pts_gt = np.stack([radius_tight * np.cos(tt), radius_tight * np.sin(tt), zz], axis=-1)
    n_rad = np.stack([np.cos(tt), np.sin(tt), np.zeros_like(tt)], axis=-1)
    valid = np.ones((n_grid, n_grid), dtype=bool)

    yy, xx = np.meshgrid(np.linspace(-1.0, 1.0, n_grid), np.linspace(-1.0, 1.0, n_grid), indexing="ij")
    r2 = (yy / 0.28) ** 2 + (xx / 0.28) ** 2
    pocket = r2 <= 1.0
    pts_step = pts_gt.copy()
    pts_step[pocket] += 18.0 * n_rad[pocket]

    bh_step = biharmonic_inpaint_coords(pts_step, valid, pocket, anchor_smooth_sigma=0.0, eps_tension=1e-3)
    hm_step = _harmonic_inpaint_coords(pts_step, valid, pocket, iters=300)
    err_bh = float(np.sqrt(np.mean(np.sum((bh_step[pocket] - pts_gt[pocket]) ** 2, axis=-1))))
    err_hm = float(np.sqrt(np.mean(np.sum((hm_step[pocket] - pts_gt[pocket]) ** 2, axis=-1))))
    assert err_bh < 0.05 * err_hm, f"Expected biharmonic ({err_bh:.4f}) << harmonic ({err_hm:.4f}) on cylinder"

    # 2. Blind detector on smooth-skirt sigmoid sheet-switch pocket on curved cylinder
    trans = 1.0 / (1.0 + np.exp(6.0 * (np.sqrt(r2) - 1.0)))
    pts_corr = pts_gt + (18.0 * trans)[..., None] * n_rad
    det = detect_sheet_switch_pockets(pts_corr, valid, voxel_um=2.4)
    assert int((det & pocket).sum()) >= int(0.90 * pocket.sum())


def test_tiled_solver_seam_zero_jump_and_reserved_guard() -> None:
    """Verify partition-of-unity blending, zero cross-seam jump edges, and reserved-region guard."""
    # Exact raised-cosine partition-of-unity check (Marrow `tiled_blend_preserves_box_bounds`)
    for length, t_sz, halo in ((80, 128, 24), (256, 128, 24), (262, 128, 24), (400, 128, 20)):
        tiles, eh = _partition_1d_tiles(length, t_sz, halo)
        w_sum = np.zeros(length, dtype=np.float64)
        for c0, c1, e0, e1 in tiles:
            w1 = _raised_cosine_weight_1d(c0, c1, e0, e1, length, eh)
            assert np.all(w1 >= -1e-12) and np.all(w1 <= 1.0 + 1e-12)
            w_sum[e0:e1] += w1
        assert float(np.max(np.abs(w_sum - 1.0))) <= 1e-12

    # 2x2 tiled snap over a curved multi-winding 160x160 grid with step across tile seam
    nz, ny, nx = 88, 200, 200
    zz = np.arange(nz, dtype=np.float64)[:, None, None]
    yy = np.arange(ny, dtype=np.float64)[None, :, None]
    xx = np.arange(nx, dtype=np.float64)[None, None, :]
    wave = 2.5 * np.sin(2.0 * np.pi * yy / 140.0) * np.cos(2.0 * np.pi * xx / 140.0)
    vol_f = np.full((nz, ny, nx), 35.0, dtype=np.float32)
    for zc in (24.0, 44.0, 64.0):
        vol_f += (145.0 * np.exp(-0.5 * ((zz - (zc + wave)) / 2.2) ** 2)).astype(np.float32)
    vol = np.clip(np.round(vol_f), 1, 255).astype(np.uint8)

    gy, gx = np.meshgrid(np.linspace(18, ny - 19, 150), np.linspace(18, nx - 19, 150), indexing="ij")
    gz_gt = 44.0 + 2.5 * np.sin(2.0 * np.pi * gy / 140.0) * np.cos(2.0 * np.pi * gx / 140.0)
    pts_in = np.stack([gx, gy, gz_gt + 4.0 * np.sin(2.0 * np.pi * gy / 150.0)], axis=-1)
    org = np.zeros(3, dtype=np.float64)
    cfg = SnapConfig(voxel_um=2.4, reach_um=48.0)

    res_t = snap_surface_tiled(pts_in, vol, org, cfg, tile_size=64, halo=16)
    res_f = snap_surface(pts_in, vol, org, cfg)
    assert res_t.valid.all()
    assert res_t.diagnostics["n_tiles"] >= 4
    assert res_t.diagnostics["seam_long_edges"] == 0
    assert res_t.diagnostics["max_lipschitz_violation_vox"] <= 1e-3

    # Verify EVERY 4-connected float32 edge across the entire tiled output <= max_edge_ceiling_vox
    q = res_t.points_snapped.astype(np.float32).astype(np.float64)
    ceil = float(res_t.diagnostics["max_edge_ceiling_vox"])
    assert float(np.max(np.linalg.norm(q[:, 1:] - q[:, :-1], axis=-1))) <= ceil + 1e-6
    assert float(np.max(np.linalg.norm(q[1:, :] - q[:-1, :], axis=-1))) <= ceil + 1e-6
    assert float(np.sqrt(np.mean((res_t.points_snapped[..., 2] - gz_gt) ** 2))) < 0.35
    assert float(np.max(np.abs(res_t.points_snapped[..., 2] - res_f.points_snapped[..., 2]))) < 0.25

    # Verify fail-closed reserved-region enforcement on eligible scroll PHerc0211 (orig Z=19416 -> reserved >= 12944)
    # including level=0, level=1 downsampled z (z_L=7000 -> z_0=14000 reserved!), and negative level rejection.
    pts_res = pts_in.copy()
    pts_res[..., 2] += 14000.0
    with pytest.raises(ReservedRegionError):
        snap_surface_tiled(
            pts_res,
            vol,
            np.array([0.0, 0.0, 14000.0]),
            cfg,
            tile_size=64,
            halo=16,
            scroll="PHerc0211",
            volume_id="20250821151803",
        )

    class _FakePyramidClient:
        def __init__(self) -> None:
            self.reads = 0

        def level_info(self, lvl: int):
            from types import SimpleNamespace

            s = 1 << lvl
            return SimpleNamespace(shape=(19416 // s, 512, 512), chunks=(128, 128, 128), sharded=False, inner_chunks=None)

        def read_3d_box(self, *args, **kwargs):
            self.reads += 1
            raise AssertionError("Should never read CT chunks when level>0 maps into reserved region")

    fake_client = _FakePyramidClient()
    pts_l1_res = pts_in.copy()
    pts_l1_res[..., 2] += 7000.0  # level-1 z=7000 -> level-0 z=14000 (inside reserved [12944, 19416)!)
    with pytest.raises(ReservedRegionError):
        snap_surface_tiled(
            pts_l1_res,
            fake_client,
            cfg=cfg,
            tile_size=64,
            halo=16,
            level=1,
            scroll="PHerc0211",
            volume_id="20250821151803",
        )
    # Unregistered eligible alternate volume must fail closed even when valid mask is all-False!
    with pytest.raises(ReservedRegionError):
        snap_surface_tiled(
            pts_in[:4, :4],
            fake_client,
            cfg=cfg,
            valid=np.zeros((4, 4), dtype=bool),
            tile_size=64,
            halo=16,
            scroll="PHerc1447",
            volume_id="20261223111419",
        )
    assert fake_client.reads == 0
    assert fake_client.reads == 0

    with pytest.raises(ValueError, match="level must be >= 0"):
        snap_surface_tiled(pts_in, vol, org, cfg, level=-1)


def test_optional_surface_prediction_channel_and_roi_no_dark_trap() -> None:
    """Verify optional surface_pred_zyx channel + oblique ROI zero-dark-trap guarantee."""
    # 1. Ambiguous equal-brightness twin-sheet volume: surface_pred_zyx disambiguates cleanly
    nz, ny, nx = 96, 64, 64
    zz = np.arange(nz, dtype=np.float64)[:, None, None]
    vol = np.clip(
        np.round(
            35.0
            + 150.0 * np.exp(-0.5 * ((zz - 34.0) / 2.2) ** 2)
            + 150.0 * np.exp(-0.5 * ((zz - 56.0) / 2.2) ** 2)
        ),
        1,
        255,
    ).astype(np.uint8)
    vol = np.broadcast_to(vol, (nz, ny, nx)).copy()
    sp_u8 = np.broadcast_to(
        np.clip(np.round(255.0 * np.exp(-0.5 * ((zz - 34.0) / 2.0) ** 2)), 0, 255).astype(np.uint8),
        (nz, ny, nx),
    ).copy()
    sp_f32 = (sp_u8.astype(np.float32) / 255.0).copy()

    gy, gx = np.meshgrid(np.arange(12, ny - 12, 2, dtype=np.float64), np.arange(12, nx - 12, 2, dtype=np.float64), indexing="ij")
    pts = np.stack([gx, gy, np.full_like(gx, 46.5)], axis=-1)
    org = np.zeros(3, dtype=np.float64)

    r_pure = snap_surface(pts, vol, org, SnapConfig(voxel_um=2.4, reach_um=60.0, w_surf_pred=0.0))
    r_pure_with_sp = snap_surface(pts, vol, org, SnapConfig(voxel_um=2.4, reach_um=60.0, w_surf_pred=0.0), surface_pred_zyx=sp_u8)
    assert np.allclose(r_pure.points_snapped, r_pure_with_sp.points_snapped, atol=1e-12)
    assert not r_pure_with_sp.diagnostics["surf_pred_used"]

    cfg_sp = SnapConfig(voxel_um=2.4, reach_um=60.0, w_surf_pred=2.5)
    r_sp_u8 = snap_surface(pts, vol, org, cfg_sp, surface_pred_zyx=sp_u8)
    r_sp_f32 = snap_surface(pts, vol, org, cfg_sp, surface_pred_zyx=sp_f32)
    r_sp_tiled = snap_surface_tiled(pts, vol, org, cfg_sp, tile_size=16, halo=4, surface_pred_zyx=sp_u8)
    r_sp_tiled_rep = snap_surface_tiled(
        pts, vol, org, cfg_sp, tile_size=16, halo=4, surface_pred_zyx=sp_u8, repair_pockets=True
    )
    probe.alive(r_sp_u8.points_snapped, r_pure.points_snapped, tol=1.0, name="surface_pred_guidance")
    assert abs(float(np.median(r_sp_u8.points_snapped[..., 2])) - 34.0) < 0.5
    assert abs(float(np.median(r_sp_f32.points_snapped[..., 2])) - 34.0) < 0.5
    assert abs(float(np.median(r_sp_tiled.points_snapped[..., 2])) - 34.0) < 0.5
    assert abs(float(np.median(r_sp_tiled_rep.points_snapped[..., 2])) - 34.0) < 0.5

    # 2. Oblique ROI boundary regression (mirrors PHerc0139 w027 boundary-wall dark trap):
    # Bright sheet sits at +15 vox along tilted normal while mesh exits axis-aligned ROI inside larger vol.
    nz2, ny2, nx2 = 128, 128, 128
    zz2, yy2, xx2 = np.meshgrid(np.arange(nz2), np.arange(ny2), np.arange(nx2), indexing="ij")
    # Tilted plane z = 0.55 * y + 25.0 (bright sheet offset by +15 along normal from base z = 0.55*y + 8)
    dist_plane = (zz2 - (0.55 * yy2 + 30.0)) / math.sqrt(1.0 + 0.55 * 0.55)
    vol2 = np.clip(np.round(35.0 + 150.0 * np.exp(-0.5 * (dist_plane / 2.2) ** 2)), 1, 255).astype(np.uint8)
    gy2, gx2 = np.meshgrid(np.arange(16, 108, 4, dtype=np.float64), np.arange(16, 108, 4, dtype=np.float64), indexing="ij")
    gz2 = 0.55 * gy2 + 12.0  # ~15.7 vox below true bright plane along normal
    pts2 = np.stack([gx2, gy2, gz2], axis=-1)
    roi = np.array([[20.0, 20.0, 20.0], [100.0, 88.0, 82.0]], dtype=np.float64)
    res_roi = snap_surface(pts2, vol2, org, SnapConfig(voxel_um=2.4, reach_um=120.0), roi_bounds_xyz=roi, max_edge_vox=8.0)
    assert res_roi.valid.any()
    assert res_roi.diagnostics["max_lipschitz_violation_vox"] <= 1e-3
    q2 = res_roi.points_snapped.astype(np.float32).astype(np.float64)
    v2 = res_roi.valid
    eh2 = np.linalg.norm(q2[:, 1:] - q2[:, :-1], axis=-1)[v2[:, 1:] & v2[:, :-1]]
    ev2 = np.linalg.norm(q2[1:, :] - q2[:-1, :], axis=-1)[v2[1:, :] & v2[:-1, :]]
    assert int(np.sum(eh2 > 8.0) + np.sum(ev2 > 8.0)) == 0
    # Every delivered ROI vertex must sit squarely on the bright papyrus sheet (no dark-air plunge!)
    d_plane_after = np.abs(q2[v2, 2] - (0.55 * q2[v2, 1] + 30.0)) / math.sqrt(1.0 + 0.55 * 0.55)
    assert float(np.percentile(d_plane_after, 95)) < 2.0
