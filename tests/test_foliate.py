"""Unit, C99-vs-NumPy parity, formal-invariant, and marrow_lab.probe tests for ScrollFoliate v1.0."""

from __future__ import annotations

import math
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from marrow_lab import probe

TRACK_ROOT = Path(__file__).resolve().parents[1]
if str(TRACK_ROOT) not in sys.path:
    sys.path.insert(0, str(TRACK_ROOT))

from recto_snap import (  # noqa: E402
    FoliateConfig,
    GrowConfig,
    ReservedRegionError,
    TensorFrameConfig,
    TensorFrameField,
    bandpass_autocorr_pitch_f32,
    compute_hessian_sheetness_from_components,
    compute_tensor_frame_volume,
    foliate_windings,
    grow_sheet_from_seed,
    grow_sheet_streamline_baseline,
    is_native_core_available,
    ordered_multilayer_viterbi_f32,
)


def _make_curved_multiwrap_cylinder(
    shape_zyx: tuple[int, int, int] = (44, 210, 220),
    radii_vox: tuple[float, ...] = (48.0, 80.0, 112.0, 144.0, 176.0),
    center_xy: tuple[float, float] = (10.0, 105.0),
    *,
    delam_layer: int | None = 1,
    delam_half_vox: float = 3.75,
    fused_pair: tuple[int, int] | None = (2, 3),
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build a curved concentric multi-wrap synthetic scroll volume with optional fused contact & delamination."""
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
    vol_f = np.full(shape_zyx, 32.0, dtype=np.float32)

    for idx, r0 in enumerate(radii_vox):
        fiber = 14.0 * np.sin(2.0 * np.pi * zz / 7.0)
        if delam_layer is not None and idx == delam_layer:
            # Internal delamination split (< Lambda / 2) inside a single papyrus sheet
            vol_f += (130.0 + fiber) * np.exp(-0.5 * ((rr - (r0 - delam_half_vox)) / 1.8) ** 2)
            vol_f += (130.0 + fiber) * np.exp(-0.5 * ((rr - (r0 + delam_half_vox)) / 1.8) ** 2)
        else:
            vol_f += (155.0 + fiber) * np.exp(-0.5 * ((rr - r0) / 2.6) ** 2)

    if fused_pair is not None:
        r_a, r_b = radii_vox[fused_pair[0]], radii_vox[fused_pair[1]]
        r_mid = 0.5 * (r_a + r_b)
        r_sig = 0.45 * abs(r_b - r_a)
        fused_ang = np.exp(-0.5 * (th / 0.16) ** 2)
        vol_f += 135.0 * fused_ang * np.exp(-0.5 * ((rr - r_mid) / r_sig) ** 2)

    vol = np.clip(np.round(vol_f), 1, 255).astype(np.uint8)
    z_g = np.linspace(10.0, nz - 10.0, 13)
    th_g = np.linspace(-0.42, 0.42, 21)
    zg, thg = np.meshgrid(z_g, th_g, indexing="ij")
    init_pts = np.stack([cx + radii_vox[0] * np.cos(thg), cy + radii_vox[0] * np.sin(thg), zg], axis=-1)
    n_out = np.stack([np.cos(thg), np.sin(thg), np.zeros_like(thg)], axis=-1)
    return vol, init_pts, n_out


def test_tensor_frame_normal_fiber_sheetness_and_scale_invariance() -> None:
    """Verify 3D structure tensor normal, tangent fiber axis, Frangi sheetness, and block-cache parity."""
    nz, ny, nx = 72, 72, 72
    zz, yy, xx = np.meshgrid(np.arange(nz), np.arange(ny), np.arange(nx), indexing="ij")
    n_true = np.array([0.3, 0.4, math.sqrt(1.0 - 0.09 - 0.16)], dtype=np.float64)
    t_fib_true = np.array([-n_true[1], n_true[0], 0.0], dtype=np.float64)
    t_fib_true /= np.linalg.norm(t_fib_true)
    t_cross = np.cross(n_true, t_fib_true)

    d_n = (xx - 36.0) * n_true[0] + (yy - 36.0) * n_true[1] + (zz - 36.0) * n_true[2]
    d_c = (xx - 36.0) * t_cross[0] + (yy - 36.0) * t_cross[1] + (zz - 36.0) * t_cross[2]
    vol = np.clip(
        np.round(30.0 + (155.0 + 28.0 * np.sin(2.0 * np.pi * d_c / 6.0)) * np.exp(-0.5 * (d_n / 2.2) ** 2)),
        1,
        255,
    ).astype(np.uint8)

    # Test physical-um clamping across 1.13 um .. 9.36 um
    for v_um in (1.13, 2.399, 8.64, 9.362):
        tc = TensorFrameConfig(voxel_um=v_um)
        tc.validate()
        assert 0.85 <= tc.sigma_vox <= 4.5
        assert 1.3 <= tc.rho_vox <= 8.0
        assert 0.85 <= tc.hessian_sigma_vox <= 4.2

    cfg = TensorFrameConfig(voxel_um=8.64, sigma_um=11.0, rho_um=32.0, hessian_sigma_um=11.0)
    tf_eager = TensorFrameField(vol, np.zeros(3), cfg)
    cfg_blk = TensorFrameConfig(
        voxel_um=8.64, sigma_um=11.0, rho_um=32.0, hessian_sigma_um=11.0, eager_max_voxels=1, block_size=32
    )
    tf_blk = TensorFrameField(vol, np.zeros(3), cfg_blk)

    query_pts = np.array([[36.0, 36.0, 36.0], [36.0, 36.0, 36.0] + 10.0 * n_true], dtype=np.float64)
    q_e = tf_eager.query_points(query_pts)
    q_b = tf_blk.query_points(query_pts)

    assert abs(float(np.dot(q_e.normals[0], n_true))) > 0.999
    assert abs(float(np.dot(q_e.t_fiber[0], t_fib_true))) > 0.99
    assert float(q_e.fiber_anisotropy[0]) > 0.85
    assert float(q_e.sheetness[0]) > 20.0
    assert float(q_e.sheetness[1]) < 1e-3
    assert float(np.max(np.abs(q_e.normals - q_b.normals))) < 1e-5
    assert float(np.max(np.abs(q_e.sheetness - q_b.sheetness))) < 1e-4

    # Dense subvolume helper check + C99 vs NumPy Hessian sheetness parity
    tf_vol = compute_tensor_frame_volume(vol, cfg, stride=2)
    assert tf_vol.normals.shape == (36, 36, 36, 3)
    assert float(tf_vol.sheetness[18, 18, 18]) > 20.0

    rng = np.random.default_rng(19)
    comps = [rng.normal(0.0, 12.0, size=(24, 24, 24)).astype(np.float32) for _ in range(6)]
    s_c = compute_hessian_sheetness_from_components(*comps, use_native=True)
    s_np = compute_hessian_sheetness_from_components(*comps, use_native=False)
    assert float(np.max(np.abs(s_c - s_np))) <= 1e-5


def test_grow_sheet_from_seed_beats_streamline_baseline_on_curved_sheet() -> None:
    """Verify CT-locked geodesic front marching outperforms open-loop streamline baseline on a warped sheet."""
    nz, ny, nx = 96, 128, 128
    zz, yy, xx = np.meshgrid(np.arange(nz), np.arange(ny), np.arange(nx), indexing="ij")
    # Curved sinusoidal-cylindrical sheet with bright papyrus centerline + secondary adjacent wrap
    # plus weak background gradient drift that causes open-loop streamline marching to drift off-sheet.
    x0, y0, z0 = 64.0, 64.0, 48.0
    z_sheet = z0 + 6.5 * np.sin((xx - x0) / 18.0) * np.cos((yy - y0) / 22.0) + 0.0022 * ((xx - x0) ** 2 - (yy - y0) ** 2)
    vol_f = np.full((nz, ny, nx), 30.0, dtype=np.float32)
    # Main sheet + parallel adjacent wrap 20 vox away + subtle oblique CT streak noise
    vol_f += 165.0 * np.exp(-0.5 * ((zz - z_sheet) / 1.7) ** 2)
    vol_f += 140.0 * np.exp(-0.5 * ((zz - (z_sheet + 20.0)) / 1.7) ** 2)
    vol_f += 140.0 * np.exp(-0.5 * ((zz - (z_sheet - 20.0)) / 1.7) ** 2)
    rng = np.random.default_rng(7)
    vol_f += rng.normal(0.0, 6.0, size=(nz, ny, nx)).astype(np.float32)
    vol = np.clip(np.round(vol_f), 1, 255).astype(np.uint8)

    # Start slightly off centerline (+3.0 vox) so ridge locking is genuinely exercised!
    seed_xyz = np.array([x0, y0, z0 + 3.0], dtype=np.float64)
    cfg = GrowConfig(voxel_um=8.64, generations=10, step_vox=4.0)
    tf = TensorFrameField(vol, np.zeros(3), cfg.tensor_config())

    r_grow = grow_sheet_from_seed(seed_xyz, vol, np.zeros(3), cfg, tensor_field=tf)
    r_base = grow_sheet_streamline_baseline(seed_xyz, vol, np.zeros(3), cfg, tensor_field=tf)

    dg = r_grow.diagnostics
    db = r_base.diagnostics
    assert r_grow.valid.all()
    assert dg["long_edges"] == 0
    assert dg["flipped_triangles"] == 0
    assert dg["ct_mean"] > db["ct_mean"] + 25.0
    assert dg["ct_above_threshold_rate"] > db["ct_above_threshold_rate"] + 0.25
    assert dg["sde_p95"] is not None and dg["sde_p95"] < 6.0

    # Ground-truth Z accuracy check on grown sheet
    q = r_grow.points_xyz
    z_gt = z0 + 6.5 * np.sin((q[..., 0] - x0) / 18.0) * np.cos((q[..., 1] - y0) / 22.0) + 0.0022 * ((q[..., 0] - x0) ** 2 - (q[..., 1] - y0) ** 2)
    rmse_grow = float(np.sqrt(np.mean((q[..., 2] - z_gt) ** 2)))
    qb = r_base.points_xyz
    z_gt_b = z0 + 6.5 * np.sin((qb[..., 0] - x0) / 18.0) * np.cos((qb[..., 1] - y0) / 22.0) + 0.0022 * ((qb[..., 0] - x0) ** 2 - (qb[..., 1] - y0) ** 2)
    rmse_base = float(np.sqrt(np.mean((qb[..., 2] - z_gt_b) ** 2)))
    assert rmse_grow < 0.75
    assert rmse_grow < 0.35 * rmse_base

    # marrow_lab.probe.alive: CT ridge locking genuinely transforms the grown sheet vs open-loop baseline
    probe.alive(r_grow.points_xyz, r_base.points_xyz, tol=0.5, name="grow_ct_ridge_locking")


def test_c99_vs_numpy_exact_parity_for_foliate_kernels(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify C99 `bandpass_autocorr_pitch_f32` & `ordered_multilayer_viterbi_f32` match pure-NumPy <= 1e-5."""
    assert is_native_core_available(), "Expected compiled _native_core.so to be loaded"
    rng = np.random.default_rng(2026)

    # 1. bandpass_autocorr_pitch_f32 parity
    n_rays, k_len = 240, 220
    t = np.arange(k_len, dtype=np.float32)[None, :]
    sig = np.sin(2.0 * np.pi * t / 34.0) + 0.25 * rng.normal(size=(n_rays, k_len)).astype(np.float32)
    ib = np.ones((n_rays, k_len), dtype=bool)
    ib[:4, :12] = False
    ib[:, -6:] = False

    c_c, l_c = bandpass_autocorr_pitch_f32(sig, ib, 16, 68, use_native=True)
    c_np, l_np = bandpass_autocorr_pitch_f32(sig, ib, 16, 68, use_native=False)
    assert float(np.max(np.abs(c_c - c_np))) <= 1e-5
    assert np.array_equal(l_c, l_np)
    assert abs(float(np.median(l_c)) - 34.0) <= 1.0

    # 2. ordered_multilayer_viterbi_f32 parity (with BOTH disjoint-run skip & air_prefix active!)
    m_layers = 6
    u_ray = rng.normal(0.0, 1.0, size=(n_rays, k_len)).astype(np.float32)
    u_layer = rng.normal(0.0, 0.25, size=(n_rays, m_layers, k_len)).astype(np.float32)
    valid = np.ones(n_rays, dtype=bool)
    valid[:3] = False
    pitch_s = rng.uniform(28.0, 42.0, size=n_rays).astype(np.float32)
    smin = np.full(n_rays, 12, dtype=np.int32)
    smax = np.full(n_rays, 72, dtype=np.int32)
    st_m = np.zeros((n_rays, k_len), dtype=np.float32)
    en_m = np.zeros((n_rays, k_len), dtype=np.float32)
    for st in range(10, k_len - 15, 32):
        st_m[:, st] = 1.0
        en_m[:, st + 12] = 1.0
    rsp = np.cumsum(st_m, axis=1, dtype=np.float32)
    rep = np.cumsum(en_m, axis=1, dtype=np.float32)
    am = (rng.random((n_rays, k_len)) < 0.45).astype(np.float32)
    ap = np.zeros((n_rays, k_len + 1), dtype=np.float32)
    np.cumsum(am, axis=1, out=ap[:, 1:])

    k_c, e_c = ordered_multilayer_viterbi_f32(
        u_ray, u_layer, valid, pitch_s, smin, smax,
        w_pitch=0.90, huber_samples=18.0,
        run_start_pref=rsp, run_end_pref=rep, air_prefix=ap,
        w_skip=4.5, w_no_air=6.5, min_air_samples=4.0, no_air_pitch_frac=0.78,
        use_native=True,
    )
    k_np, e_np = ordered_multilayer_viterbi_f32(
        u_ray, u_layer, valid, pitch_s, smin, smax,
        w_pitch=0.90, huber_samples=18.0,
        run_start_pref=rsp, run_end_pref=rep, air_prefix=ap,
        w_skip=4.5, w_no_air=6.5, min_air_samples=4.0, no_air_pitch_frac=0.78,
        use_native=False,
    )
    assert np.array_equal(k_c, k_np)
    assert float(np.max(np.abs(e_c - e_np))) <= 1e-5
    # Verify hard ordering invariant (`foliation_strict_ordering_invariant`) on every valid ray
    diffs = np.diff(k_c[valid], axis=1)
    assert int(diffs.min()) >= 12
    assert int(diffs.max()) <= 72

    # Transparent pure-NumPy fallback via RECTO_SNAP_PURE_NUMPY=1
    monkeypatch.setenv("RECTO_SNAP_PURE_NUMPY", "1")
    assert not is_native_core_available()
    k_fb, e_fb = ordered_multilayer_viterbi_f32(
        u_ray, u_layer, valid, pitch_s, smin, smax,
        w_pitch=0.90, huber_samples=18.0,
        run_start_pref=rsp, run_end_pref=rep, air_prefix=ap,
        w_skip=4.5, w_no_air=6.5, min_air_samples=4.0, no_air_pitch_frac=0.78,
        use_native=True,
    )
    assert np.array_equal(k_fb, k_c)
    assert float(np.max(np.abs(e_fb - e_c))) <= 1e-5


def test_foliate_synthetic_curved_cylinder_fused_and_delaminated() -> None:
    """Verify simultaneous M-winding foliation handles BOTH fused zero-gap contact AND delamination split."""
    radii = (48.0, 80.0, 112.0, 144.0, 176.0)  # pitch = 32 vox = 76.8 um at 2.4 um/vox
    cx, cy = 10.0, 105.0
    vol, init_pts, n_out = _make_curved_multiwrap_cylinder(
        radii_vox=radii, center_xy=(cx, cy), delam_layer=1, delam_half_vox=3.75, fused_pair=(2, 3)
    )
    cfg = FoliateConfig(voxel_um=2.4, pitch_min_um=48.0, pitch_max_um=150.0)
    res = foliate_windings(init_pts, vol, np.zeros(3), cfg, n_plus=4, n_minus=0, normals=n_out)
    d = res.diagnostics

    assert len(res.layers_xyz) == 5
    assert res.layer_offsets == [0, 1, 2, 3, 4]
    # Pitch field accurately recovers true 76.8 um spacing (rejecting 18 um delamination!)
    assert abs(d["pitch_median_um"] - 76.8) <= 3.0
    # Zero crossings in parameter, normal, and 3D Euclidean separation
    assert d["param_crossings"] == 0
    assert d["normal_crossings"] == 0
    assert d["euclidean_crossings"] == 0
    assert d["min_param_sep_um"] >= cfg.min_layer_separation_um - 0.5
    assert d["min_3d_sep_um"] >= cfg.min_layer_separation_um - 1.0
    # Zero sheet jumps & zero flipped triangles across ALL 5 curved wraps
    assert d["total_long_edges"] == 0
    assert d["total_flipped_triangles"] == 0

    # Verify each wrap lands squarely on its true cylinder (including fused wraps 2 & 3!)
    for m, r_true in enumerate(radii):
        qm = res.layers_xyz[m]
        r_est = np.hypot(qm[..., 0] - cx, qm[..., 1] - cy)
        med_err_um = float(np.median(np.abs(r_est - r_true)) * 2.4)
        if m == 1:
            # Delaminated sheet has sub-peaks at +/- 9.0 um; must stay on sheet 1 without spawning a 2nd wrap!
            assert med_err_um <= 11.0
        else:
            assert med_err_um <= 2.5, f"Layer {m} med_err_um={med_err_um:.2f}"


def test_reserved_region_fail_closed_guards_for_grow_and_foliate() -> None:
    """Verify level-0 and level-1 fail-closed reserved-region enforcement BEFORE any CT reads."""

    class _FakePyramidClient:
        def __init__(self, z_l0: int = 19416) -> None:
            self.z_l0 = z_l0
            self.reads = 0

        def level_info(self, lvl: int):
            s = 1 << lvl
            return SimpleNamespace(shape=(self.z_l0 // s, 512, 512), chunks=(128, 128, 128), sharded=False, inner_chunks=None)

        def read_3d_box(self, *args, **kwargs):
            self.reads += 1
            raise AssertionError("Must NEVER read CT chunks when crop overlaps reserved region")

    # PHerc0211 orig 20250821151803: Z=19416 -> reserved >= 12944
    # Level 0 reserved seed
    c0 = _FakePyramidClient()
    with pytest.raises(ReservedRegionError):
        grow_sheet_from_seed(
            [200.0, 200.0, 14000.0], c0, cfg=GrowConfig(voxel_um=9.362, generations=4, step_vox=5.0),
            scroll="PHerc0211", volume_id="20250821151803", level=0,
        )
    assert c0.reads == 0

    # Level 1 reserved seed (z_L1=7000 -> z_L0=14000 reserved!)
    c1 = _FakePyramidClient()
    with pytest.raises(ReservedRegionError):
        grow_sheet_from_seed(
            [200.0, 200.0, 7000.0], c1, cfg=GrowConfig(voxel_um=18.724, generations=4, step_vox=5.0),
            scroll="PHerc0211", volume_id="20250821151803", level=1,
        )
    assert c1.reads == 0

    # Foliate level-0 and level-1 reserved checks + unregistered alternate fail-closed
    gy, gx = np.meshgrid(np.linspace(150, 210, 8), np.linspace(150, 210, 8), indexing="ij")
    pts_l0 = np.stack([gx, gy, np.full_like(gx, 13200.0)], axis=-1)
    pts_l1 = np.stack([gx, gy, np.full_like(gx, 6600.0)], axis=-1)

    c2 = _FakePyramidClient()
    with pytest.raises(ReservedRegionError):
        foliate_windings(
            pts_l0, c2, cfg=FoliateConfig(voxel_um=9.362), n_plus=3,
            scroll="PHerc0211", volume_id="20250821151803", level=0,
        )
    assert c2.reads == 0

    c3 = _FakePyramidClient()
    with pytest.raises(ReservedRegionError):
        foliate_windings(
            pts_l1, c3, cfg=FoliateConfig(voxel_um=18.724), n_plus=3,
            scroll="PHerc0211", volume_id="20250821151803", level=1,
        )
    assert c3.reads == 0

    # Unregistered alternate volume on eligible scroll must fail closed even at low z AND on empty valid / init!
    c4 = _FakePyramidClient()
    pts_low = np.stack([gx, gy, np.full_like(gx, 1000.0)], axis=-1)
    with pytest.raises(ReservedRegionError):
        foliate_windings(
            pts_low, c4, cfg=FoliateConfig(voxel_um=9.362), n_plus=2,
            scroll="PHerc0211", volume_id="99999999999999", level=0,
        )
    assert c4.reads == 0

    c5 = _FakePyramidClient()
    with pytest.raises(ReservedRegionError):
        TensorFrameField(c5, cfg=TensorFrameConfig(voxel_um=9.362), scroll="PHerc1447", volume_id="20261223111419")
    assert c5.reads == 0

    c6 = _FakePyramidClient()
    with pytest.raises(ReservedRegionError):
        foliate_windings(
            pts_low, c6, cfg=FoliateConfig(voxel_um=9.362), n_plus=2,
            valid=np.zeros((8, 8), dtype=bool),
            scroll="PHerc1447", volume_id="20261223111419", level=0,
        )
    assert c6.reads == 0

    # Pre-built unguarded or mismatched TensorFrameField MUST NOT bypass reserved-region checks!
    c7 = _FakePyramidClient()
    tf_unguarded = TensorFrameField(c7, cfg=TensorFrameConfig(voxel_um=9.362))
    with pytest.raises(ReservedRegionError):
        grow_sheet_from_seed(
            [200.0, 200.0, 14000.0], c7, cfg=GrowConfig(voxel_um=9.362, generations=4, step_vox=5.0),
            scroll="PHerc0211", volume_id="20250821151803", level=0, tensor_field=tf_unguarded,
        )
    with pytest.raises(ReservedRegionError):
        grow_sheet_streamline_baseline(
            [200.0, 200.0, 14000.0], c7, cfg=GrowConfig(voxel_um=9.362, generations=4, step_vox=5.0),
            scroll="PHerc0211", volume_id="20250821151803", level=0, tensor_field=tf_unguarded,
        )
    with pytest.raises(ReservedRegionError):
        foliate_windings(
            pts_l0, c7, cfg=FoliateConfig(voxel_um=9.362), n_plus=2,
            scroll="PHerc0211", volume_id="20250821151803", level=0, tensor_field=tf_unguarded,
        )
    # Guarded TensorFrameField with mismatched level or missing volume_id must also fail closed!
    tf_guarded = TensorFrameField(
        c7, cfg=TensorFrameConfig(voxel_um=9.362),
        scroll="PHerc0211", volume_id="20250821151803", level=0,
    )
    with pytest.raises(ReservedRegionError):
        grow_sheet_from_seed(
            [200.0, 200.0, 7000.0], c7, cfg=GrowConfig(voxel_um=18.724, generations=4, step_vox=5.0),
            scroll="PHerc0211", volume_id="20250821151803", level=1, tensor_field=tf_guarded,
        )
    with pytest.raises(ReservedRegionError):
        foliate_windings(
            pts_low, c7, cfg=FoliateConfig(voxel_um=9.362), n_plus=2,
            scroll="PHerc0211", volume_id=None, level=0, tensor_field=tf_guarded,
        )
    assert c7.reads == 0


def test_probe_oracle_and_null_effect_scrollfoliate() -> None:
    """Use marrow_lab.probe.oracle and probe.null_effect on v1.0 configs and flat multi-wrap stack."""
    def check_foliate_cfg(kwargs: dict) -> bool:
        FoliateConfig(**kwargs).validate()
        return True

    probe.oracle(
        check_foliate_cfg,
        good=[
            {"voxel_um": 2.399, "pitch_min_um": 48.0, "pitch_max_um": 180.0},
            {"voxel_um": 9.362, "pitch_min_um": 55.0, "pitch_max_um": 160.0, "couple_iters": 2},
        ],
        bad=[
            {"voxel_um": 0.0},
            {"voxel_um": -2.4},
            {"pitch_min_um": 100.0, "pitch_max_um": 80.0},
            {"min_layer_separation_um": -5.0},
            {"max_total_ray_turn_deg": 90.0},
            {"couple_iters": 0},
            {"max_edge_factor": 1.0},
        ],
    )

    def check_grow_cfg(kwargs: dict) -> bool:
        GrowConfig(**kwargs).validate()
        return True

    probe.oracle(
        check_grow_cfg,
        good=[
            {"voxel_um": 8.64, "generations": 20, "step_vox": 10.0},
            {"voxel_um": 2.4, "generations": 15, "step_um": 48.0},
        ],
        bad=[
            {"voxel_um": 0.0},
            {"generations": 0},
            {"step_vox": 0.1},
            {"max_turn_deg": 90.0},
            {"max_edge_factor": 1.0},
        ],
    )

    # probe.null_effect: on exact planar multi-wrap stack with known exact Z planes, zero drift
    nz, ny, nx = 140, 48, 48
    zz = np.arange(nz, dtype=np.float32)[:, None, None]
    z_planes = (24.0, 56.0, 88.0, 120.0)
    vol_f = np.full((nz, ny, nx), 30.0, dtype=np.float32)
    for zp in z_planes:
        vol_f += 170.0 * np.exp(-0.5 * ((zz - zp) / 2.2) ** 2)
    vol = np.clip(np.round(vol_f), 1, 255).astype(np.uint8)
    gy, gx = np.meshgrid(np.arange(10, ny - 10, 4, dtype=np.float64), np.arange(10, nx - 10, 4, dtype=np.float64), indexing="ij")
    init_pts = np.stack([gx, gy, np.full_like(gx, z_planes[0])], axis=-1)
    n_up = np.zeros_like(init_pts)
    n_up[..., 2] = 1.0

    def exact_plane_errors() -> np.ndarray:
        res = foliate_windings(
            init_pts, vol, np.zeros(3),
            FoliateConfig(voxel_um=2.4, pitch_min_um=48.0, pitch_max_um=150.0, use_curved_rays=False),
            n_plus=3, n_minus=0, normals=n_up,
        )
        errs = [res.layers_xyz[m][..., 2] - zp for m, zp in enumerate(z_planes)]
        return np.concatenate([e.ravel() for e in errs])

    probe.null_effect(exact_plane_errors, tol=0.25)
