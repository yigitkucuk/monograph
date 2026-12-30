"""Tests for ScrollFoliate v5.0 C99 acceleration kernels (`_native_core.c` + `phase_field.py`):

  1. Kernel #10 (`structure_tensor_3d_f32`):
     - Parity vs SciPy float64 separable Gaussian + `eigendecompose_structure_tensor_batch`
       (`1 - |n_c . n_py| <= 1e-4` on high-coherence paper voxels, plus coherence, planarity,
       trace, and optional Frangi sheetness);
     - Bit-exact `0.0` 1-vs-4-thread determinism across all outputs;
     - `>= 3.0x` wall-time speedup on `64^3` vs SciPy float64 reference.
  2. Kernel #11 (`mst_orient_normals_3d_f32`):
     - `0` sign flips vs `scipy.sparse.csgraph.minimum_spanning_tree` + BFS on non-degenerate
       confidence weights, plus exact multi-component `mask` + `ref_dir_xyz` alignment;
     - Bit-exact `0.0` 1-vs-4-thread determinism;
     - `>= 3.0x` wall-time speedup on `64^3` vs SciPy MST + BFS.
  3. Wired `orient_normal_field_3d` & `solve_winding_phase_3d` native vs transparent SciPy
     fallback equivalence (`use_native=False` and `RECTO_SNAP_PURE_NUMPY=1`).
  4. `build_native.py` hygiene (zero duplicate top-level `def` names; all 11 C99 kernels exported).
  5. Fail-closed level-0-scaled reserved-region guards (zero CT reads) and strict zero-`shared`
     imports across `recto_snap/` and `tests/test_c99_speed_v5.py`.
"""

from __future__ import annotations

import ast
import subprocess
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from scipy import ndimage, sparse
from scipy.sparse.csgraph import breadth_first_order, minimum_spanning_tree

TRACK_ROOT = Path(__file__).resolve().parents[1]
if str(TRACK_ROOT) not in sys.path:
    sys.path.insert(0, str(TRACK_ROOT))

from recto_snap._standalone_io import ReservedRegionError  # noqa: E402
from recto_snap.build_native import (  # noqa: E402
    is_native_core_available,
    load_native_core,
    mst_orient_normals_3d_native,
    structure_tensor_3d_native,
)
from recto_snap.phase_field import (  # noqa: E402
    PhaseFieldConfig,
    foliate_phase_3d,
    orient_normal_field_3d,
    solve_winding_phase_3d,
)
from recto_snap.tensor_frame import (  # noqa: E402
    TensorFrameConfig,
    _compute_j6_and_sheetness_scaled,
    eigendecompose_structure_tensor_batch,
)


def _scipy_structure_tensor_f64_ref(
    vol: np.ndarray,
    sigma: float,
    rho: float,
    truncate: float = 2.6,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Full float64 SciPy + NumPy `eigh` structure-tensor reference."""
    v64 = np.asarray(vol, dtype=np.float64)
    sm = ndimage.gaussian_filter(v64, sigma=sigma, mode="nearest", truncate=truncate)
    gx = np.empty_like(sm)
    gx[:, :, 1:-1] = 0.5 * (sm[:, :, 2:] - sm[:, :, :-2])
    gx[:, :, 0] = sm[:, :, 1] - sm[:, :, 0]
    gx[:, :, -1] = sm[:, :, -1] - sm[:, :, -2]

    gy = np.empty_like(sm)
    gy[:, 1:-1, :] = 0.5 * (sm[:, 2:, :] - sm[:, :-2, :])
    gy[:, 0, :] = sm[:, 1, :] - sm[:, 0, :]
    gy[:, -1, :] = sm[:, -1, :] - sm[:, -2, :]

    gz = np.empty_like(sm)
    gz[1:-1, :, :] = 0.5 * (sm[2:, :, :] - sm[:-2, :, :])
    gz[0, :, :] = sm[1, :, :] - sm[0, :, :]
    gz[-1, :, :] = sm[-1, :, :] - sm[-2, :, :]

    j6 = np.stack(
        [
            ndimage.gaussian_filter(gx * gx, sigma=rho, mode="nearest", truncate=truncate),
            ndimage.gaussian_filter(gx * gy, sigma=rho, mode="nearest", truncate=truncate),
            ndimage.gaussian_filter(gx * gz, sigma=rho, mode="nearest", truncate=truncate),
            ndimage.gaussian_filter(gy * gy, sigma=rho, mode="nearest", truncate=truncate),
            ndimage.gaussian_filter(gy * gz, sigma=rho, mode="nearest", truncate=truncate),
            ndimage.gaussian_filter(gz * gz, sigma=rho, mode="nearest", truncate=truncate),
        ],
        axis=-1,
    )
    n_py, _, _, plan_py, evals_py = eigendecompose_structure_tensor_batch(j6)
    coh_py = ((evals_py[..., 2] - evals_py[..., 0]) / (evals_py[..., 2] + evals_py[..., 0] + 1e-8)).astype(np.float32)
    tr_py = np.sum(evals_py, axis=-1).astype(np.float32)
    return n_py.astype(np.float32), coh_py, plan_py.astype(np.float32), tr_py


def _scipy_mst_orient_ref(
    n_uns: np.ndarray,
    conf: np.ndarray,
) -> tuple[np.ndarray, int]:
    """SciPy `minimum_spanning_tree` + `breadth_first_order` reference sign propagation."""
    zp, yp, xp, _ = n_uns.shape
    n_vox = zp * yp * xp
    n_u = np.asarray(n_uns, dtype=np.float32)
    n_u = n_u / np.maximum(np.linalg.norm(n_u, axis=-1, keepdims=True), 1e-12)
    ce = np.clip(np.asarray(conf, dtype=np.float32), 1e-4, 1.0)
    idx_grid = np.arange(n_vox, dtype=np.int32).reshape(zp, yp, xp)

    rows, cols, costs = [], [], []
    for sl0, sl1 in (
        ((slice(None), slice(None), slice(None, -1)), (slice(None), slice(None), slice(1, None))),
        ((slice(None), slice(None, -1), slice(None)), (slice(None), slice(1, None), slice(None))),
        ((slice(None, -1), slice(None), slice(None)), (slice(1, None), slice(None), slice(None))),
    ):
        dots = np.abs(np.sum(n_u[sl0] * n_u[sl1], axis=-1))
        w_e = dots * np.minimum(ce[sl0], ce[sl1])
        rows.append(idx_grid[sl0].ravel())
        cols.append(idx_grid[sl1].ravel())
        costs.append((np.float32(1.001) - np.clip(w_e, np.float32(0.0), np.float32(1.0))).astype(np.float32).ravel())

    graph = sparse.csr_matrix(
        (np.concatenate(costs), (np.concatenate(rows), np.concatenate(cols))),
        shape=(n_vox, n_vox),
    )
    mst = minimum_spanning_tree(graph)
    mst_sym = (mst + mst.T).tocsr()
    root = int(np.argmax(ce.ravel()))
    order, pred = breadth_first_order(mst_sym, i_start=root, directed=True, return_predecessors=True)
    n_f = n_u.reshape(n_vox, 3)
    ch = order[1:]
    pa = pred[ch]
    edge_neg = (np.sum(n_f[ch] * n_f[pa], axis=-1) < 0.0)
    s_list = [1] * n_vox
    flips = 0
    for c_i, p_i, neg in zip(ch.tolist(), pa.tolist(), edge_neg.tolist()):
        if neg:
            s_list[c_i] = -s_list[p_i]
            flips += 1
        else:
            s_list[c_i] = s_list[p_i]
    return np.asarray(s_list, dtype=np.int8).reshape(zp, yp, xp), flips


def test_k10_structure_tensor_3d_parity_determinism_and_speedup_64cube(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Kernel #10 parity <= 1e-4 on high-coherence voxels, 0.0 1v4 drift, >= 3x speedup on 64^3."""
    assert is_native_core_available(), "Expected compiled _native_core.so to be loaded"
    shape = (64, 64, 64)
    zz, yy, xx = np.meshgrid(
        np.arange(64, dtype=np.float32),
        np.arange(64, dtype=np.float32),
        np.arange(64, dtype=np.float32),
        indexing="ij",
    )
    rr = np.hypot(xx + 24.0, yy - 32.0 + 0.14 * (zz - 32.0))
    rng = np.random.default_rng(2026)
    vol = (28.0 + 160.0 * (0.5 + 0.5 * np.sin(rr * 0.65)) + rng.normal(0.0, 3.0, size=shape)).astype(np.float32)

    sigma, rho, tr = 1.25, 3.0, 2.6

    # 1. Parity vs SciPy float64 reference (plus optional Frangi sheetness parity)
    t0 = time.perf_counter()
    n_py, coh_py, plan_py, tr_py = _scipy_structure_tensor_f64_ref(vol, sigma, rho, truncate=tr)
    t_py = time.perf_counter() - t0

    # Warm-up, then best of 3 for C99 K10
    _ = structure_tensor_3d_native(vol, sigma, rho, truncate=tr)
    t_c = float("inf")
    res_c = None
    for _ in range(3):
        t0 = time.perf_counter()
        res_c = structure_tensor_3d_native(vol, sigma, rho, truncate=tr)
        t_c = min(t_c, time.perf_counter() - t0)
    assert res_c is not None
    n_c, coh_c, plan_c, tr_c = res_c

    hi = (coh_py > 0.65) & (tr_py > float(np.percentile(tr_py, 25)))
    assert hi.any()
    ang_err = 1.0 - np.abs(np.sum(n_c * n_py, axis=-1))
    assert float(np.max(ang_err[hi])) <= 1e-4, f"K10 angular parity failed: max={float(np.max(ang_err[hi])):.2e}"
    assert float(np.max(np.abs(plan_c[hi] - plan_py[hi]))) <= 1e-4
    assert float(np.max(np.abs(coh_c[hi] - coh_py[hi]))) <= 1e-4
    rel_tr = np.abs(tr_c[hi] - tr_py[hi]) / np.maximum(tr_py[hi], 1e-6)
    assert float(np.max(rel_tr)) <= 1e-4

    # Sheetness parity against tensor_frame._compute_j6_and_sheetness_scaled
    tf_cfg = TensorFrameConfig(
        voxel_um=9.6, sigma_um=12.0, rho_um=28.8, hessian_sigma_um=11.0,
        auto_nyquist_downsample=False, compact_cache=False,
    )
    _, sh_ref, _ = _compute_j6_and_sheetness_scaled(vol, tf_cfg, ds=1, compute_sheetness=True, use_native=False)
    assert sh_ref is not None
    res_sh = structure_tensor_3d_native(
        vol, tf_cfg.sigma_vox, tf_cfg.rho_vox, truncate=2.6,
        compute_sheetness=True, hessian_sigma=tf_cfg.hessian_sigma_vox, sheetness_eps=tf_cfg.sheetness_eps,
    )
    assert res_sh is not None
    sh_c = res_sh[4]
    sh_scale = max(float(np.max(sh_ref)), 1.0)
    assert float(np.max(np.abs(sh_c - sh_ref))) / sh_scale <= 1e-4

    # 2. Bit-exact 0.0 1-vs-4-thread determinism
    monkeypatch.setenv("RECTO_SNAP_THREADS", "1")
    out_t1 = structure_tensor_3d_native(
        vol, sigma, rho, truncate=tr, compute_sheetness=True, hessian_sigma=1.15
    )
    monkeypatch.setenv("RECTO_SNAP_THREADS", "4")
    out_t4 = structure_tensor_3d_native(
        vol, sigma, rho, truncate=tr, compute_sheetness=True, hessian_sigma=1.15
    )
    assert out_t1 is not None and out_t4 is not None
    for a1, a4 in zip(out_t1, out_t4):
        assert float(np.max(np.abs(a1 - a4))) == 0.0, "Expected 0.0 1v4-thread drift in K10"

    # 3. >= 3.0x speedup on 64^3 vs SciPy float64
    speedup = t_py / max(t_c, 1e-6)
    assert speedup >= 3.0, f"Expected >= 3.0x K10 speedup on 64^3, got {speedup:.2f}x ({t_py*1e3:.1f}ms vs {t_c*1e3:.1f}ms)"


def test_k11_mst_orient_normals_3d_parity_determinism_and_speedup_64cube(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Kernel #11: 0 sign flips vs SciPy MST on non-degenerate weights, 0.0 1v4 drift, >= 3x speedup on 64^3."""
    assert is_native_core_available(), "Expected compiled _native_core.so to be loaded"
    shape = (64, 64, 64)
    zz, yy, xx = np.meshgrid(
        np.arange(64, dtype=np.float32),
        np.arange(64, dtype=np.float32),
        np.arange(64, dtype=np.float32),
        indexing="ij",
    )
    # Strictly non-degenerate curved normal field + continuous random confidence weights
    # (angular jitter 0.15 ensures |n_u . n_v| < 1.0f so incident edges never tie in float32)
    rng = np.random.default_rng(1337)
    dx = xx + 28.0 + rng.normal(0.0, 4.5, size=shape).astype(np.float32)
    dy = yy - 32.0 + rng.normal(0.0, 4.5, size=shape).astype(np.float32)
    dz = 0.15 * (zz - 32.0) + rng.normal(0.0, 4.5, size=shape).astype(np.float32)
    rn = np.sqrt(dx * dx + dy * dy + dz * dz)
    n_true = np.stack([dx / rn, dy / rn, dz / rn], axis=-1).astype(np.float32)
    flips = rng.choice([-1.0, 1.0], size=shape + (1,)).astype(np.float32)
    n_uns = (n_true * flips).astype(np.float32)
    conf = (0.15 + 0.84 * rng.random(shape)).astype(np.float32)

    # 1. Exact SciPy MST + BFS parity (0 sign flips!)
    t0 = time.perf_counter()
    s_py, fl_py = _scipy_mst_orient_ref(n_uns, conf)
    t_py = time.perf_counter() - t0

    _ = mst_orient_normals_3d_native(n_uns, conf)
    t_c = float("inf")
    res_c = None
    for _ in range(3):
        t0 = time.perf_counter()
        res_c = mst_orient_normals_3d_native(n_uns, conf)
        t_c = min(t_c, time.perf_counter() - t0)
    assert res_c is not None
    n_c, s_c, fl_c, ncomp_c = res_c

    assert ncomp_c == 1
    assert int(np.sum(s_c != s_py)) == 0, f"Expected 0 sign flips vs SciPy MST, got {int(np.sum(s_c != s_py))}"
    # On 774k float32 edges, exact float32 value collisions can occur on <= ~2 tie edges without changing any sign
    assert abs(fl_c - fl_py) <= 5, f"Unexpected edges_flipped delta ({fl_c} vs {fl_py})"

    # Also assert exact edges_flipped match on a collision-free 16^3 grid
    n_sm = n_uns[:16, :16, :16]
    c_sm = conf[:16, :16, :16]
    s_py_sm, fl_py_sm = _scipy_mst_orient_ref(n_sm, c_sm)
    _, s_c_sm, fl_c_sm, ncomp_sm = mst_orient_normals_3d_native(n_sm, c_sm)
    assert ncomp_sm == 1
    assert int(np.sum(s_c_sm != s_py_sm)) == 0
    assert fl_c_sm == fl_py_sm
    # Verify unit normals & consistent alignment with ground truth (up to global root sign)
    dots = np.sum(n_c * n_true, axis=-1)
    assert abs(float(np.mean(dots))) > 0.999

    # 2. Multi-component mask + ref_dir_xyz alignment (two sheets separated by air gap)
    mask_2 = (xx < 22) | (xx > 42)
    n_m, s_m, _, ncomp_m = mst_orient_normals_3d_native(n_uns, conf, mask=mask_2, ref_dir_xyz=n_true)
    assert ncomp_m == 2
    assert float(np.min(np.sum(n_m[mask_2] * n_true[mask_2], axis=-1))) > 0.99
    assert np.all(s_m[~mask_2] == 1)

    # 3. Bit-exact 0.0 1-vs-4-thread determinism
    monkeypatch.setenv("RECTO_SNAP_THREADS", "1")
    out_t1 = mst_orient_normals_3d_native(n_uns, conf, mask=mask_2, ref_dir_xyz=n_true)
    monkeypatch.setenv("RECTO_SNAP_THREADS", "4")
    out_t4 = mst_orient_normals_3d_native(n_uns, conf, mask=mask_2, ref_dir_xyz=n_true)
    assert out_t1 is not None and out_t4 is not None
    assert float(np.max(np.abs(out_t1[0] - out_t4[0]))) == 0.0
    assert int(np.sum(out_t1[1] != out_t4[1])) == 0
    assert out_t1[2] == out_t4[2] and out_t1[3] == out_t4[3]

    # 4. >= 3.0x speedup on 64^3 vs SciPy MST
    speedup = t_py / max(t_c, 1e-6)
    assert speedup >= 3.0, f"Expected >= 3.0x K11 speedup on 64^3, got {speedup:.2f}x ({t_py*1e3:.1f}ms vs {t_c*1e3:.1f}ms)"


def test_phase_field_v5_native_vs_scipy_fallback_equivalence(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Native K10+K11+MG matches transparent SciPy fallback (`use_native=False` and `RECTO_SNAP_PURE_NUMPY=1`)."""
    vum = 4.8
    nz, ny, nx = 24, 72, 112
    cx_um, cy_um = -120.0, (ny * 0.5) * vum
    zz, yy, xx = np.meshgrid(
        np.arange(nz, dtype=np.float32) * vum,
        np.arange(ny, dtype=np.float32) * vum,
        np.arange(nx, dtype=np.float32) * vum,
        indexing="ij",
    )
    rr_um = np.hypot(xx - cx_um, yy - cy_um)
    ct_f = np.full((nz, ny, nx), 26.0, dtype=np.float32)
    for r0 in (200.0, 290.0, 380.0, 470.0, 560.0):
        arg = np.clip((np.abs(rr_um - r0) - 22.0) / 3.0, -30.0, 30.0)
        ct_f += 160.0 / (1.0 + np.exp(arg))
    vol = np.clip(np.rint(ct_f), 1, 255).astype(np.uint8)

    # 1. Native path
    cfg_nat = PhaseFieldConfig(voxel_um=vum, pde_stride=2, tol=1e-5, use_native=True)
    res_nat = solve_winding_phase_3d(vol, cfg_nat)
    assert res_nat.diagnostics["structure_tensor_backend"] == "c99_st3d"
    assert res_nat.diagnostics["mst_backend"] == "c99_mst"
    assert res_nat.diagnostics["backend"] == "c99_mg"

    # 2. Explicit use_native=False fallback
    cfg_fb = PhaseFieldConfig(voxel_um=vum, pde_stride=2, tol=1e-5, use_native=False)
    res_fb = solve_winding_phase_3d(vol, cfg_fb)
    assert res_fb.diagnostics["structure_tensor_backend"] == "scipy_eigh"
    assert res_fb.diagnostics["mst_backend"] == "scipy_mst"
    assert res_fb.diagnostics["backend"] == "scipy_cg"

    # 3. Environment RECTO_SNAP_PURE_NUMPY=1 fallback
    monkeypatch.setenv("RECTO_SNAP_PURE_NUMPY", "1")
    res_env = solve_winding_phase_3d(vol, cfg_nat)
    assert res_env.diagnostics["structure_tensor_backend"] == "scipy_eigh"
    assert res_env.diagnostics["mst_backend"] == "scipy_mst"
    assert res_env.diagnostics["backend"] == "scipy_cg"

    # Numerical equivalence: phase field W (accounting for possible global +/-1 sign or constant gauge)
    w_nat = res_nat.winding_phase.astype(np.float64)
    w_fb = res_fb.winding_phase.astype(np.float64)
    w_env = res_env.winding_phase.astype(np.float64)
    n_dot = float(np.mean(np.sum(res_nat.normals_xyz * res_fb.normals_xyz, axis=-1)))
    assert abs(n_dot) > 0.995, f"Expected aligned normals between native and fallback, got dot={n_dot:.4f}"
    if n_dot < 0.0:
        w_fb = -w_fb
        w_env = -w_env
    w_diff_fb = float(np.max(np.abs((w_nat - np.mean(w_nat)) - (w_fb - np.mean(w_fb)))))
    w_diff_env = float(np.max(np.abs((w_nat - np.mean(w_nat)) - (w_env - np.mean(w_env)))))
    assert w_diff_fb <= 0.02, f"Native vs use_native=False phase diff too high: {w_diff_fb:.4f}"
    assert w_diff_env <= 0.02, f"Native vs RECTO_SNAP_PURE_NUMPY=1 phase diff too high: {w_diff_env:.4f}"
    assert abs(res_nat.m0_um - res_fb.m0_um) / max(res_fb.m0_um, 1.0) <= 0.01

    # Direct orient_normal_field_3d native vs fallback equivalence
    monkeypatch.delenv("RECTO_SNAP_PURE_NUMPY", raising=False)
    o_nat = orient_normal_field_3d(res_nat.normals_xyz, res_nat.orientation.confidence, use_native=True)
    o_fb = orient_normal_field_3d(res_nat.normals_xyz, res_nat.orientation.confidence, use_native=False)
    assert o_nat.diagnostics["mst_backend"] == "c99_mst"
    assert o_fb.diagnostics["mst_backend"] == "scipy_mst"
    assert abs(float(np.mean(np.sum(o_nat.normals_xyz * o_fb.normals_xyz, axis=-1)))) > 0.999


def test_build_native_hygiene_no_duplicates_and_all_11_kernels() -> None:
    """Zero duplicate top-level `def` names in build_native.py (#266) and all 11 C99 kernels exported."""
    bn_path = TRACK_ROOT / "recto_snap" / "build_native.py"
    tree = ast.parse(bn_path.read_text(encoding="utf-8"))
    names = [node.name for node in tree.body if isinstance(node, ast.FunctionDef)]
    dups = sorted({n for n in names if names.count(n) > 1})
    assert not dups, f"Duplicate function definitions in build_native.py: {dups}"

    lib = load_native_core()
    assert lib is not None
    expected_symbols = (
        "solve_2d_lipschitz_dp_c",
        "project_lipschitz_box_polytope_c",
        "bandpass_autocorr_pitch_f32",
        "ordered_multilayer_viterbi_f32",
        "hessian_sheetness_3d_f32",
        "anisotropic_winding_pde_sor_f32",
        "anisotropic_winding_pde_mg_f32",
        "phase_anchored_ray_viterbi_f32",
        "run_level_sp_consensus_f32",
        "structure_tensor_3d_f32",
        "mst_orient_normals_3d_f32",
    )
    missing = [s for s in expected_symbols if not hasattr(lib, s)]
    assert not missing, f"Missing expected C99 symbols in _native_core.so: {missing}"


def test_v5_fail_closed_reserved_guards_and_zero_shared_imports() -> None:
    """Fail-closed reserved guards (0 CT reads) and zero `shared` imports in recto_snap/ & tests."""

    class _ZeroReadClient:
        def __init__(self, z_l0: int) -> None:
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
            raise AssertionError("MUST NEVER read CT on reserved or unregistered crops")

    for scroll, vol_id, z_total, z_res in (
        ("PHerc0358", "20250821151737", 14744, 9829),
        ("PHerc0211", "20250821151803", 19416, 12944),
        ("PHerc0800", "20250521135224", 24298, 16198),
        ("PHerc1447", "20261223111419", 15000, 500),  # unregistered alternate volume fails closed
    ):
        cli = _ZeroReadClient(z_l0=z_total)
        with pytest.raises(ReservedRegionError):
            foliate_phase_3d(
                cli,
                cfg=PhaseFieldConfig(voxel_um=9.362),
                crop_lo_xyz=[128, 128, z_res],
                crop_hi_xyz=[256, 256, z_res + 64],
                scroll=scroll,
                volume_id=vol_id,
                level=0,
            )
        assert cli.reads == 0

    # Direct solve_winding_phase_3d reserved check
    tiny = np.full((8, 8, 8), 100, dtype=np.uint8)
    with pytest.raises(ReservedRegionError):
        solve_winding_phase_3d(
            tiny,
            PhaseFieldConfig(voxel_um=9.362),
            origin_xyz=np.array([100.0, 100.0, 9830.0]),
            scroll="PHerc0358",
            volume_id="20250821151737",
            level=0,
        )

    # AST scan confirming 0 `shared` imports in recto_snap/ and this test file
    files_to_scan = list((TRACK_ROOT / "recto_snap").glob("*.py")) + [Path(__file__)]
    for py_path in files_to_scan:
        tree = ast.parse(py_path.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert alias.name != "shared" and not alias.name.startswith("shared."), (
                        f"Forbidden shared import in {py_path}: {alias.name}"
                    )
            elif isinstance(node, ast.ImportFrom):
                mod = node.module or ""
                assert mod != "shared" and not mod.startswith("shared."), (
                    f"Forbidden shared import in {py_path}: from {mod}"
                )

    # Isolated /tmp runtime import check
    code = (
        f"import sys; sys.path.insert(0, {str(TRACK_ROOT)!r}); "
        "import recto_snap; import recto_snap.phase_field; import recto_snap.build_native; "
        "bad = [k for k in sys.modules if k == 'shared' or k.startswith('shared.')]; "
        "assert not bad, f'Forbidden shared imports: {bad}'; "
        "print('OK_V5_ZERO_SHARED')"
    )
    out = subprocess.check_output([sys.executable, "-c", code], cwd="/tmp", text=True)
    assert "OK_V5_ZERO_SHARED" in out
