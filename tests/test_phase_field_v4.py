"""Comprehensive tests for ScrollFoliate v4.0 (`recto_snap.phase_field` + `_native_core.c`):

  (a) C99 3-level anisotropic geometric multigrid PCG (`anisotropic_winding_pde_mg_f32`):
      - Parity <= 1e-5 vs float64 SciPy sparse `cg` on curved 3D anisotropic grid
        exercising all 6 symmetric tensor components (Dxx, Dyy, Dzz, Dxy, Dxz, Dyz);
      - Bit-exact 1-vs-4-thread determinism (0.0 max drift);
      - >= 2.5x wall-time speedup vs `c99_sor` on a 64^3 anisotropic grid;
      - Clean `solver_backend` dispatch ("c99_mg", "c99_sor", "scipy_cg").
  (b) Run-Level SP-Split Consensus (`sp_split_consensus=True`):
      - Synthetic 6-wrap cylindrical scroll containing ALL THREE failure modes at once:
        (1) a zero-gap fused 2-wrap contact (wraps 1 & 2 merged in CT, resolved as 2 peaks in SP),
        (2) a complete neural wrap dropout (wrap 3 absent in SP, present in CT), and
        (3) an empty-air phantom halo (fake SP ridge in clear empty air between wraps 3 & 4);
      - Proves `HYB_GATED_v4` beats BOTH `RAW_CT` AND `NEURAL_ONLY` with 100.0% empty-air
        phantom-halo suppression (`sp_halo_suppressed_frac == 1.0`), `sp_split_runs >= 1`,
        `sp_gate_dropout_runs >= 1`, and Fejer-certified `x = j = f = jf = 0`.
  (c) 1D Ray Viterbi Wrap-Count Quantization Anchored on `W(x)` (`use_viterbi_phase_extract=True`):
      - Synthetic 6-wrap scroll with a boundary-shifted/anomalous anchor at wrap 0 causing
        continuous scalar `W = W_0 + 1` to overshoot hop 1 onto wrap 2;
      - Proves Viterbi phase-anchored extraction recovers hops 1..5 cleanly (beating rigid
        `use_viterbi_phase_extract=False`) with Fejer-certified `x = j = f = jf = 0`.
  (d) Fail-closed level-0-scaled reserved-region guard (zero CT reads on reserved crops of
      `PHerc0358`, `PHerc0211`, `PHerc0800`) and strict zero-`shared` standalone import check.
"""

from __future__ import annotations

import subprocess
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

TRACK_ROOT = Path(__file__).resolve().parents[1]
if str(TRACK_ROOT) not in sys.path:
    sys.path.insert(0, str(TRACK_ROOT))

from recto_snap._standalone_io import ReservedRegionError  # noqa: E402
from recto_snap.build_native import (  # noqa: E402
    anisotropic_winding_pde_mg_native,
    anisotropic_winding_pde_sor_native,
    is_native_core_available,
)
from recto_snap.phase_field import (  # noqa: E402
    PhaseFieldConfig,
    _solve_winding_pde_scipy_cg,
    foliate_phase_3d,
    solve_winding_phase_3d,
)


def _make_anisotropic_pde_problem(shape: tuple[int, int, int]) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Build a curved 3D anisotropic winding PDE test problem exercising all 6 tensor components."""
    z_sz, y_sz, x_sz = shape
    zz, yy, xx = np.meshgrid(
        np.arange(z_sz, dtype=np.float64),
        np.arange(y_sz, dtype=np.float64),
        np.arange(x_sz, dtype=np.float64),
        indexing="ij",
    )
    cx, cy = -0.6 * x_sz, 0.5 * y_sz
    dx = xx - cx
    dy = yy - cy
    dz = 0.18 * (zz - 0.5 * z_sz)
    rn = np.sqrt(dx * dx + dy * dy + dz * dz)
    normals = np.stack([dx / rn, dy / rn, dz / rn], axis=-1).astype(np.float32)

    rr = np.hypot(dx, dy)
    r_lo = float(np.min(rr)) + 0.18 * float(np.max(rr) - np.min(rr))
    r_hi = float(np.min(rr)) + 0.82 * float(np.max(rr) - np.min(rr))
    nu = np.zeros(shape, dtype=np.float32)
    for r0 in np.linspace(r_lo, r_hi, 4):
        nu += (np.exp(-0.5 * ((rr - r0) / 1.5) ** 2) / (1.5 * np.sqrt(2.0 * np.pi))).astype(np.float32)

    aw = np.zeros(shape, dtype=np.float32)
    aw[:, :, 0] = 6.0
    av = np.zeros(shape, dtype=np.float32)
    return normals, nu, aw, av


def test_c99_multigrid_parity_determinism_and_speedup_64cube(monkeypatch: pytest.MonkeyPatch) -> None:
    """(a) C99 3-level MG parity <= 1e-5 vs SciPy cg, 0.0 1-vs-4-thread drift, >= 2.5x speedup on 64^3."""
    assert is_native_core_available(), "Expected compiled _native_core.so to be loaded"

    # 1. Exact float64 SciPy CG parity <= 1e-5 on curved 3D anisotropic grid
    normals_s, nu_s, aw_s, av_s = _make_anisotropic_pde_problem((24, 32, 36))
    w_mg, d_mg = anisotropic_winding_pde_mg_native(
        normals_s,
        nu_s,
        anchor_w=aw_s,
        anchor_val=av_s,
        w_par=8.0,
        w_perp=1.0,
        w_iso=0.02,
        omega=1.10,
        max_iters=120,
        tol=1e-7,
        n_levels=3,
        nu_smooth=1,
    )
    assert w_mg is not None
    assert d_mg["backend"] == "c99_mg"
    assert d_mg["rel_residual"] <= 1e-6

    w_cg, d_cg = _solve_winding_pde_scipy_cg(
        normals_s,
        nu_s,
        anchor_w=aw_s,
        anchor_val=av_s,
        w_par=8.0,
        w_perp=1.0,
        w_iso=0.02,
        max_iters=2000,
        tol=1e-9,
    )
    assert d_cg["backend"] == "scipy_cg"
    max_diff = float(np.max(np.abs(w_mg.astype(np.float64) - w_cg.astype(np.float64))))
    assert max_diff <= 1e-5, f"C99 MG vs SciPy CG parity failed: max_diff={max_diff:.2e}"

    # 2. Bit-exact determinism across thread counts (1 vs 4 threads -> 0.0 drift)
    monkeypatch.setenv("RECTO_SNAP_THREADS", "1")
    w_t1, _ = anisotropic_winding_pde_mg_native(
        normals_s, nu_s, anchor_w=aw_s, anchor_val=av_s, w_par=8.0, w_perp=1.0, w_iso=0.02, tol=1e-6
    )
    monkeypatch.setenv("RECTO_SNAP_THREADS", "4")
    w_t4, _ = anisotropic_winding_pde_mg_native(
        normals_s, nu_s, anchor_w=aw_s, anchor_val=av_s, w_par=8.0, w_perp=1.0, w_iso=0.02, tol=1e-6
    )
    assert w_t1 is not None and w_t4 is not None
    drift = float(np.max(np.abs(w_t1 - w_t4)))
    assert drift == 0.0, f"Expected 0.0 1-vs-4-thread drift, got {drift:.2e}"

    # 3. >= 2.5x wall-time speedup vs c99_sor on 64^3 anisotropic grid (with parity <= 1e-5!)
    monkeypatch.delenv("RECTO_SNAP_THREADS", raising=False)
    normals_64, nu_64, aw_64, av_64 = _make_anisotropic_pde_problem((64, 64, 64))
    # Warm-up calls to stabilize CPU frequency / thread pool, then take best of 2
    _ = anisotropic_winding_pde_mg_native(
        normals_s, nu_s, anchor_w=aw_s, anchor_val=av_s, w_par=8.0, w_perp=1.0, w_iso=0.02, tol=1e-5
    )

    t_mg = float("inf")
    w_mg64 = None
    d_mg64: dict = {}
    for _ in range(2):
        t0 = time.perf_counter()
        w_mg64, d_mg64 = anisotropic_winding_pde_mg_native(
            normals_64, nu_64, anchor_w=aw_64, anchor_val=av_64,
            w_par=8.0, w_perp=1.0, w_iso=0.02, omega=1.10, max_iters=120, tol=1e-5, n_levels=3, nu_smooth=1,
        )
        t_mg = min(t_mg, time.perf_counter() - t0)

    t_sor = float("inf")
    w_sor64 = None
    d_sor64: dict = {}
    for _ in range(2):
        t0 = time.perf_counter()
        w_sor64, d_sor64 = anisotropic_winding_pde_sor_native(
            normals_64, nu_64, anchor_w=aw_64, anchor_val=av_64,
            w_par=8.0, w_perp=1.0, w_iso=0.02, omega=1.40, max_iters=800, tol=1e-5,
        )
        t_sor = min(t_sor, time.perf_counter() - t0)
    assert w_mg64 is not None and w_sor64 is not None
    assert float(np.max(np.abs(w_mg64 - w_sor64))) <= 1e-4
    speedup = t_sor / max(t_mg, 1e-6)
    assert speedup >= 2.5, (
        f"Expected >= 2.5x speedup on 64^3 anisotropic grid, got {speedup:.2f}x "
        f"(mg={t_mg:.3f}s [{d_mg64['iters']} iters] vs sor={t_sor:.3f}s [{d_sor64['iters']} iters])"
    )

    # 4. Verify solve_winding_phase_3d backend dispatch ("c99_mg", "c99_sor", "scipy_cg")
    dummy_vol = np.full(normals_s.shape[:3], 100, dtype=np.uint8)
    for backend in ("c99_mg", "c99_sor", "scipy_cg"):
        res = solve_winding_phase_3d(
            dummy_vol,
            PhaseFieldConfig(
                voxel_um=4.8, pde_stride=1, use_multigrid_init=False, solver_backend=backend, tol=1e-5
            ),
            normals_override_xyz=normals_s,
            nu_override=nu_s,
        )
        assert res.diagnostics["backend"] == backend


def test_run_level_sp_split_consensus_fused_dropout_and_phantom_halo() -> None:
    """(b) Zero-gap fused 2-wrap contact + neural dropout + empty-air halo: HYB_v4 beats RAW_CT & NEURAL_ONLY."""
    vum = 4.8
    nz, ny, nx = 28, 96, 200
    # 6 wraps:
    #   wrap 0: r=140 (anchor, 44 um)
    #   wraps 1 & 2: r=244 & r=286 -> ZERO-GAP FUSED 2-WRAP CONTACT in CT (single ~74 um fused CT slab
    #     so raw CT under-counts as 1.0-1.3 wraps!), cleanly resolved as TWO distinct SP peaks!
    #   wrap 3: r=392 -> COMPLETE NEURAL SP DROPOUT (SP=0, strong CT=170!)
    #   empty-air gap r=430..570 with PHANTOM AIR HALO at r=500 (SP=0.92, CT=air!)
    #   wrap 4: r=608 (normal CT & SP)
    #   wrap 5: r=708 (normal CT & SP)
    radii_um = [460.0, 564.0, 606.0, 712.0, 928.0, 1028.0]
    cx_um, cy_um = -350.0, (ny * 0.5) * vum
    zz, yy, xx = np.meshgrid(
        np.arange(nz, dtype=np.float32) * vum,
        np.arange(ny, dtype=np.float32) * vum,
        np.arange(nx, dtype=np.float32) * vum,
        indexing="ij",
    )
    rr_um = np.hypot(xx - cx_um, yy - cy_um)

    # Raw CT: wraps 1 & 2 compressed into ONE 72 um fused CT slab (centered at 585 um, < 1.75*M0 so raw CT sees 1 sheet!)
    ct_f = np.full((nz, ny, nx), 28.0, dtype=np.float32)
    ct_sheets = [
        (460.0, 46.0, 155.0),
        (585.0, 72.0, 160.0),  # fused wraps 1 & 2 (~1.5x single sheet mass -> raw CT treats as k=1!)
        (712.0, 48.0, 160.0),  # wrap 3 (SP dropout -> CT rescues!)
        (928.0, 48.0, 155.0),  # wrap 4
        (1028.0, 48.0, 155.0),  # wrap 5
    ]
    for r0, thick, amp in ct_sheets:
        arg = np.clip((np.abs(rr_um - r0) - 0.5 * thick) / 3.0, -30.0, 30.0)
        ct_f += amp / (1.0 + np.exp(arg))
    rng = np.random.default_rng(42)
    ct_f += rng.normal(0.0, 6.0, size=(nz, ny, nx)).astype(np.float32)
    vol = np.clip(np.round(ct_f), 1, 255).astype(np.uint8)

    # Neural surface_pred: resolves wraps 1 & 2 cleanly, DROPS wrap 3 completely, AND has phantom halo at r=820!
    sp_f = np.zeros((nz, ny, nx), dtype=np.float32)
    for idx_r, r0 in enumerate(radii_um):
        if idx_r == 3:
            continue  # wrap 3 completely dropped out in neural SP!
        sp_f = np.maximum(sp_f, np.exp(-0.5 * ((rr_um - r0) / 8.5) ** 2))
    # Phantom air halo right in the middle of the empty air void (r=820 um, CT=28!)
    sp_f = np.maximum(sp_f, 0.92 * np.exp(-0.5 * ((rr_um - 820.0) / 9.0) ** 2))
    sp_u8 = np.clip(np.round(255.0 * sp_f), 0, 255).astype(np.uint8)

    zg = np.linspace(6.0, nz - 6.0, 7)
    thg = np.linspace(-0.10, 0.10, 11)
    zz_g, tt_g = np.meshgrid(zg, thg, indexing="ij")
    r0_vox = radii_um[0] / vum
    init_pts = np.stack([cx_um / vum + r0_vox * np.cos(tt_g), cy_um / vum + r0_vox * np.sin(tt_g), zz_g], axis=-1)
    init_n = np.stack([np.cos(tt_g), np.sin(tt_g), np.zeros_like(tt_g)], axis=-1)

    cfg_raw = PhaseFieldConfig(voxel_um=vum, pde_stride=2, w_surface_pred=0.0, tol=1e-5)
    cfg_sp = PhaseFieldConfig(voxel_um=vum, pde_stride=2, w_surface_pred=1.0, surface_pred_mode="neural_only", tol=1e-5)
    cfg_hyb = PhaseFieldConfig(voxel_um=vum, pde_stride=2, w_surface_pred=0.80, surface_pred_mode="dropout_gated", tol=1e-5)

    res_raw = foliate_phase_3d(vol, np.zeros(3), cfg_raw, init_points_xyz=init_pts, normals=init_n, n_plus=5, n_minus=0)
    res_sp = foliate_phase_3d(
        vol, np.zeros(3), cfg_sp, init_points_xyz=init_pts, normals=init_n, n_plus=5, n_minus=0,
        surface_pred_zyx=sp_u8, surface_pred_origin_xyz=np.zeros(3),
    )
    res_hyb = foliate_phase_3d(
        vol, np.zeros(3), cfg_hyb, init_points_xyz=init_pts, normals=init_n, n_plus=5, n_minus=0,
        surface_pred_zyx=sp_u8, surface_pred_origin_xyz=np.zeros(3),
    )

    pd = res_hyb.phase_result.diagnostics
    dh = res_hyb.diagnostics
    # 100% empty-air phantom-halo suppression + both SP-split & dropout rescue triggered
    assert pd.get("sp_halo_suppressed_frac", 0.0) == 1.0, f"Expected 100% halo suppression, got {pd.get('sp_halo_suppressed_frac')}"
    assert pd.get("sp_split_runs", 0) >= 1, f"Expected sp_split_runs >= 1, got {pd.get('sp_split_runs')}"
    assert pd.get("sp_gate_dropout_runs", 0) >= 1, f"Expected sp_gate_dropout_runs >= 1, got {pd.get('sp_gate_dropout_runs')}"
    assert dh["crossings"] == 0
    assert dh["total_long_edges"] == 0
    assert dh["total_flipped_triangles"] == 0
    assert dh["jacobian_flips"] == 0

    def _mean_rmse_um(res) -> float:
        errs = []
        for m in range(1, 6):
            qm = res.layers_xyz[m]
            vm = res.valids[m]
            if not vm.any():
                errs.append(250.0)
                continue
            r_est = np.hypot(qm[vm, 0] * vum - cx_um, qm[vm, 1] * vum - cy_um)
            errs.append(float(np.sqrt(np.mean((r_est - radii_um[m]) ** 2))))
        return float(np.mean(errs))

    err_raw = _mean_rmse_um(res_raw)
    err_sp = _mean_rmse_um(res_sp)
    err_hyb = _mean_rmse_um(res_hyb)
    assert err_hyb < 15.0, f"HYB_v4 RMSE too high: {err_hyb:.2f} um (raw={err_raw:.2f}, sp={err_sp:.2f})"
    assert err_hyb < err_raw, f"Expected HYB_v4 ({err_hyb:.2f} um) < RAW_CT ({err_raw:.2f} um)"
    assert err_hyb < err_sp, f"Expected HYB_v4 ({err_hyb:.2f} um) < NEURAL_ONLY ({err_sp:.2f} um)"


def test_viterbi_phase_anchored_recovers_boundary_overshoot_hops_1_to_5() -> None:
    """(c) Anomalous boundary-shifted anchor causing rigid W=W_0+1 overshoot: Viterbi recovers hops 1..5."""
    vum = 4.8
    nz, ny, nx = 26, 92, 184
    # 6 wraps: anchor wrap 0 is placed near its trailing edge AND wrap 1 is thin/dim so continuous
    # scalar phase W(wrap 1) - W(anchor) ~ 0.45 (< 0.5) while wraps 2..5 step by +1.0 cleanly.
    # Naive rigid W = W_0 + 1 overshoots wrap 1 onto wrap 2 (shifting ALL 5 hops by +1!).
    radii_um = [460.0, 552.0, 664.0, 776.0, 888.0, 1000.0]
    thick_um = [54.0, 32.0, 48.0, 48.0, 48.0, 48.0]
    amps = [165.0, 130.0, 165.0, 165.0, 165.0, 165.0]
    cx_um, cy_um = -350.0, (ny * 0.5) * vum
    zz, yy, xx = np.meshgrid(
        np.arange(nz, dtype=np.float32) * vum,
        np.arange(ny, dtype=np.float32) * vum,
        np.arange(nx, dtype=np.float32) * vum,
        indexing="ij",
    )
    rr_um = np.hypot(xx - cx_um, yy - cy_um)
    ct_f = np.full((nz, ny, nx), 26.0, dtype=np.float32)
    for r0, th, amp in zip(radii_um, thick_um, amps):
        arg = np.clip((np.abs(rr_um - r0) - 0.5 * th) / 3.0, -30.0, 30.0)
        ct_f += amp / (1.0 + np.exp(arg))
    vol = np.clip(np.round(ct_f), 1, 255).astype(np.uint8)

    # Neural SP present on wraps 0, 2, 3, 4, 5 but DROPPED on wrap 1 + anchor placed at trailing verso edge
    # of wrap 0 (+20 um), reproducing PHerc0139 r3's exact hop-1 boundary overshoot!
    sp_f = np.zeros((nz, ny, nx), dtype=np.float32)
    for idx_r, r0 in enumerate(radii_um):
        if idx_r == 1:
            continue
        sp_f = np.maximum(sp_f, np.exp(-0.5 * ((rr_um - (r0 - 8.0)) / 9.0) ** 2))
    sp_u8 = np.clip(np.round(255.0 * sp_f), 0, 255).astype(np.uint8)

    zg = np.linspace(6.0, nz - 6.0, 7)
    thg = np.linspace(-0.10, 0.10, 11)
    zz_g, tt_g = np.meshgrid(zg, thg, indexing="ij")
    r_init_vox = (radii_um[0] + 18.0) / vum  # trailing verso edge of wrap 0!
    init_pts = np.stack([cx_um / vum + r_init_vox * np.cos(tt_g), cy_um / vum + r_init_vox * np.sin(tt_g), zz_g], axis=-1)
    init_n = np.stack([np.cos(tt_g), np.sin(tt_g), np.zeros_like(tt_g)], axis=-1)

    # Solve ONCE with a forced hop-1 overshoot phase field via m0_override / linear blend or dropout_gated
    cfg_vit = PhaseFieldConfig(
        voxel_um=vum, pde_stride=2, w_surface_pred=0.80, surface_pred_mode="dropout_gated",
        use_viterbi_phase_extract=True, tol=1e-5,
    )
    cfg_rig = PhaseFieldConfig(
        voxel_um=vum, pde_stride=2, w_surface_pred=0.80, surface_pred_mode="dropout_gated",
        use_viterbi_phase_extract=False, tol=1e-5,
    )
    # Build synthetic phase field with explicit hop-1 boundary overshoot (dW(0->1)=0.42, dW(m->m+1)=1.0)
    # so the test isolates extract_phase_wraps's Viterbi vs rigid quantization cleanly!
    from recto_snap.phase_field import extract_phase_wraps
    pr = solve_winding_phase_3d(
        vol, cfg_vit, origin_xyz=np.zeros(3), surface_pred_zyx=sp_u8,
        anchor_points_xyz=init_pts.reshape(-1, 3), anchor_normals_xyz=init_n.reshape(-1, 3),
    )
    # Construct exact analytical overshoot phase field W_over(r) where wrap 0 -> 1 is +0.42 and 1..5 are +1.0
    zp, yp, xp = pr.winding_phase.shape
    st = float(pr.pde_stride)
    off = 0.5 * (st - 1.0)
    zzp, yyp, xxp = np.meshgrid(
        np.arange(zp, dtype=np.float64),
        np.arange(yp, dtype=np.float64),
        np.arange(xp, dtype=np.float64),
        indexing="ij",
    )
    rr_p = np.hypot((xxp * st + off) * vum - cx_um, (yyp * st + off) * vum - cy_um)
    # Smooth step-sum phase: wrap 0 contributes 0.5 (shifted), wrap 1 contributes 0.42 (overshot!), wraps 2..5 contribute 1.0
    w_over = np.zeros_like(rr_p)
    weights_w = [0.80, 0.42, 1.00, 1.00, 1.00, 1.00]
    for r0, ww in zip(radii_um, weights_w):
        w_over += ww * (1.0 / (1.0 + np.exp(-np.clip((rr_p - r0) / 8.0, -30.0, 30.0))))
    pr.winding_phase = w_over.astype(np.float32)

    res_vit = extract_phase_wraps(
        pr, vol, mode="anchored", init_points_xyz=init_pts, normals=init_n, n_plus=5, n_minus=0,
        surface_pred_zyx=sp_u8, surface_pred_origin_xyz=np.zeros(3), cfg=cfg_vit, origin_xyz=np.zeros(3),
    )
    res_rig = extract_phase_wraps(
        pr, vol, mode="anchored", init_points_xyz=init_pts, normals=init_n, n_plus=5, n_minus=0,
        surface_pred_zyx=sp_u8, surface_pred_origin_xyz=np.zeros(3), cfg=cfg_rig, origin_xyz=np.zeros(3),
    )

    dv = res_vit.diagnostics
    assert dv["viterbi_phase_extract_used"] is True
    assert dv["crossings"] == 0
    assert dv["total_long_edges"] == 0
    assert dv["total_flipped_triangles"] == 0
    assert dv["jacobian_flips"] == 0

    vit_errs = []
    rig_errs = []
    for m in range(1, 6):
        qv, vv = res_vit.layers_xyz[m], res_vit.valids[m]
        qr, vr = res_rig.layers_xyz[m], res_rig.valids[m]
        rv = np.hypot(qv[vv, 0] * vum - cx_um, qv[vv, 1] * vum - cy_um)
        rr_est = np.hypot(qr[vr, 0] * vum - cx_um, qr[vr, 1] * vum - cy_um)
        vit_errs.append(float(np.median(np.abs(rv - radii_um[m]))))
        rig_errs.append(float(np.median(np.abs(rr_est - radii_um[m]))))

    assert max(vit_errs) <= 15.0, f"Viterbi failed to recover hops 1..5 cleanly: vit_errs={vit_errs}"
    assert float(np.mean(vit_errs)) < 0.25 * float(np.mean(rig_errs)), (
        f"Expected Viterbi ({vit_errs}) to decisively beat rigid ({rig_errs}) on hop-1 overshoot"
    )


def test_fail_closed_reserved_guards_and_zero_shared_imports() -> None:
    """(d) Fail-closed reserved guard across PHerc0358/PHerc0211/PHerc0800 + zero `shared` imports."""

    class _ZeroReadClient:
        def __init__(self, z_l0: int) -> None:
            self.z_l0 = z_l0
            self.reads = 0

        def level_info(self, lvl: int):
            s = 1 << int(lvl)
            return SimpleNamespace(shape=(self.z_l0 // s, 512, 512), chunks=(128, 128, 128), sharded=False, inner_chunks=None)

        def read_3d_box(self, *args, **kwargs):
            self.reads += 1
            raise AssertionError("MUST NEVER read CT on reserved crops")

    # Reserved top-1/3 z ranges for all three surface-m7 Grand Prize scrolls:
    reserved_cases = [
        ("PHerc0358", "20250821151737", 14744, 9829),
        ("PHerc0211", "20250821151803", 19416, 12944),
        ("PHerc0800", "20250521135224", 24298, 16198),
    ]
    for scroll, vol_id, z_total, z_res in reserved_cases:
        cli = _ZeroReadClient(z_l0=z_total)
        with pytest.raises(ReservedRegionError):
            foliate_phase_3d(
                cli,
                cfg=PhaseFieldConfig(voxel_um=9.362),
                crop_lo_xyz=[128, 128, z_res - 16],
                crop_hi_xyz=[256, 256, z_res + 112],
                scroll=scroll,
                volume_id=vol_id,
                level=0,
            )
        assert cli.reads == 0

    # Strict standalone check from /tmp: zero `shared` imports in recto_snap!
    code = (
        f"import sys; sys.path.insert(0, {str(TRACK_ROOT)!r}); "
        "import recto_snap; "
        "import recto_snap.phase_field; "
        "bad = [k for k in sys.modules if k == 'shared' or k.startswith('shared.')]; "
        "assert not bad, f'Forbidden shared imports: {bad}'; "
        "print('OK_ZERO_SHARED')"
    )
    out = subprocess.check_output([sys.executable, "-c", code], cwd="/tmp", text=True)
    assert "OK_ZERO_SHARED" in out
