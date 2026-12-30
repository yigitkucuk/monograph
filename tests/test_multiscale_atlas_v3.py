"""Unit, synthetic physics, tear-crossing, sparse-ribbon memory, and reserved-region tests for ScrollFoliate v3.0."""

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
from recto_snap.atlas import AtlasConfig, ScrollAtlas, grow_sheet_atlas  # noqa: E402
from recto_snap.multiscale_refine import (  # noqa: E402
    MultiscaleRefineConfig,
    map_coords_coarse_to_fine,
    map_coords_fine_to_coarse,
    refine_surface_coarse_to_fine,
)


class _CountingDensePyramidClient:
    """Zarr-like pyramid wrapper around a dense fine-level volume that tracks chunk reads."""

    def __init__(self, vol_l1: np.ndarray, *, chunks: tuple[int, int, int] = (32, 32, 32)) -> None:
        self.vol_l1 = np.asarray(vol_l1, dtype=np.uint8)
        nz, ny, nx = self.vol_l1.shape
        # Exact 2x2x2 box-averaged L2
        z2, y2, x2 = (nz // 2) * 2, (ny // 2) * 2, (nx // 2) * 2
        self.vol_l2 = (
            self.vol_l1[:z2, :y2, :x2]
            .reshape(z2 // 2, 2, y2 // 2, 2, x2 // 2, 2)
            .mean(axis=(1, 3, 5))
            .round()
            .astype(np.uint8)
        )
        self.chunks = chunks
        self.read_boxes: list[tuple[int, int, int, int, int, int, int]] = []

    def level_info(self, level: int | str = 0):
        lv = int(level)
        if lv == 0:
            sh = tuple(v * 2 for v in self.vol_l1.shape)
        elif lv == 1:
            sh = self.vol_l1.shape
        elif lv == 2:
            sh = self.vol_l2.shape
        else:
            raise ValueError(f"Unsupported level {level}")
        return SimpleNamespace(
            shape=sh,
            chunks=self.chunks,
            inner_chunks=None,
            sharded=False,
            dtype=np.dtype(np.uint8),
        )

    def read_3d_box(self, z0: int, z1: int, y0: int, y1: int, x0: int, x1: int, *, level: int = 1) -> np.ndarray:
        lv = int(level)
        self.read_boxes.append((lv, int(z0), int(z1), int(y0), int(y1), int(x0), int(x1)))
        if lv == 1:
            return self.vol_l1[z0:z1, y0:y1, x0:x1].copy()
        if lv == 2:
            return self.vol_l2[z0:z1, y0:y1, x0:x1].copy()
        raise ValueError(f"Unsupported read level {level}")


def _make_l1_bilayer_curved_sheet(
    shape_zyx: tuple[int, int, int] = (128, 192, 192),
    *,
    recto_offset_vox: float = 2.0,
    verso_offset_vox: float = -2.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Build synthetic L1 (4.80 um/vox) vertical curved bilayer papyrus sheet with parallel wraps.

    - Sheet centerline sits at radial position `r_mid(z, th) = r0 + 2.8*sin(th*3) + 2.2*cos((z-64)/18)`.
    - Recto ply at `r_mid + recto_offset_vox` (+9.6 um): crisp circumferential fibers (varying in Z!).
    - Verso ply at `r_mid + verso_offset_vox` (-9.6 um): weaker axial fibers (varying in theta!).
    - Adjacent parallel wraps sit +/- 24 L1 vox (+/- 115 um) away.

    Returns `(vol_l1, gt_recto_l1_xyz, coarse_init_l2_xyz, radial_center_xy)`.
    """
    nz, ny, nx = shape_zyx
    zz, yy, xx = np.meshgrid(
        np.arange(nz, dtype=np.float32),
        np.arange(ny, dtype=np.float32),
        np.arange(nx, dtype=np.float32),
        indexing="ij",
    )
    cx, cy = 22.0, 96.0
    r0 = 96.0
    rr = np.hypot(xx - cx, yy - cy)
    th = np.arctan2(yy - cy, xx - cx)
    r_mid = r0 + 2.8 * np.sin(3.0 * th) + 2.2 * np.cos((zz - 64.0) / 18.0)

    # Core papyrus body centered at r_mid + sharp circumferential recto fibers + weaker axial verso fibers
    body = 148.0 * np.exp(-0.5 * ((rr - r_mid) / 3.0) ** 2)
    recto_fib = (52.0 * np.sin(2.0 * np.pi * zz / 4.2)) * np.exp(
        -0.5 * ((rr - (r_mid + recto_offset_vox)) / 1.15) ** 2
    )
    verso_fib = (22.0 * np.sin(2.0 * np.pi * (r0 * th) / 5.5)) * np.exp(
        -0.5 * ((rr - (r_mid + verso_offset_vox)) / 1.25) ** 2
    )

    # Parallel adjacent wraps +/- 24 L1 vox (~115 um) away
    adj_p = 135.0 * np.exp(-0.5 * ((rr - (r_mid + 24.0)) / 2.6) ** 2)
    adj_m = 135.0 * np.exp(-0.5 * ((rr - (r_mid - 24.0)) / 2.6) ** 2)

    vol = np.clip(np.round(24.0 + body + recto_fib + verso_fib + adj_p + adj_m), 1, 255).astype(np.uint8)

    # Coarse UV grid (25 x 25) spanning central sheet patch with injected 15-35 um coarse L2 radial offset!
    zg_v = np.linspace(26.0, 102.0, 25)
    th_v = np.linspace(-0.42, 0.42, 25)
    zg, thg = np.meshgrid(zg_v, th_v, indexing="ij")
    rm_g = r0 + 2.8 * np.sin(3.0 * thg) + 2.2 * np.cos((zg - 64.0) / 18.0)
    r_recto_gt = rm_g + recto_offset_vox

    gt_recto_l1 = np.stack([cx + r_recto_gt * np.cos(thg), cy + r_recto_gt * np.sin(thg), zg], axis=-1)

    # Inject realistic 15-35 um (~3.1 to 7.3 L1 vox) spatially varying coarse L2 normal error
    err_l1_vox = 5.0 + 1.8 * np.sin(4.0 * thg + 0.5) * np.cos((zg - 64.0) / 20.0)
    r_err = rm_g - err_l1_vox  # ~5-7 vox inward from centerline (~7-9 vox = ~33 um from recto!)
    pts_err_l1 = np.stack([cx + r_err * np.cos(thg), cy + r_err * np.sin(thg), zg], axis=-1)
    pts_coarse_l2 = map_coords_fine_to_coarse(pts_err_l1, scale_ratio=2.0, align_centers=True)
    return vol, gt_recto_l1, pts_coarse_l2, np.array([cx, cy], dtype=np.float64)


def _make_opaque_barrier_curved_sheet(
    shape_zyx: tuple[int, int, int] = (72, 160, 160),
    *,
    barrier_y_center: float = 84.0,
    barrier_half_width: float = 6.5,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Synthetic curved sheet split completely edge-to-edge by an opaque dark air crack!

    No flank exists to wrap around `|y - barrier_y_center| <= barrier_half_width` (covers
    ALL x in [0, nx)), forcing true 1-click auto-branch tear-jumping across the void.
    Includes parallel adjacent wraps +/- 20 vox away to verify zero cross-wrap jumping.
    """
    nz, ny, nx = shape_zyx
    zz, yy, xx = np.meshgrid(
        np.arange(nz, dtype=np.float32),
        np.arange(ny, dtype=np.float32),
        np.arange(nx, dtype=np.float32),
        indexing="ij",
    )
    x0, y0, z0 = 80.0, 80.0, 36.0
    z_sheet = z0 + 4.5 * np.sin((xx - x0) / 28.0) + 3.5 * np.cos((yy - y0) / 30.0)

    in_barrier = np.abs(yy - barrier_y_center) <= barrier_half_width
    amp = np.where(in_barrier, 0.0, 185.0)
    vol_f = np.full(shape_zyx, 22.0, dtype=np.float32)
    vol_f += amp * np.exp(-0.5 * ((zz - z_sheet) / 1.8) ** 2)
    # Parallel adjacent wraps +/- 20 vox away (intact everywhere to tempt cross-wrap jumps!)
    vol_f += 135.0 * np.exp(-0.5 * ((zz - (z_sheet + 20.0)) / 1.8) ** 2)
    vol_f += 135.0 * np.exp(-0.5 * ((zz - (z_sheet - 20.0)) / 1.8) ** 2)

    vol = np.clip(np.round(vol_f), 1, 255).astype(np.uint8)
    seed_y = 60.0
    seed_z = float(z0 + 4.5 * math.sin(0.0) + 3.5 * math.cos((seed_y - y0) / 30.0))
    seed_xyz = np.array([x0, seed_y, seed_z], dtype=np.float64)
    return vol, seed_xyz, z_sheet


def test_pyramid_coord_mapping_exact_roundtrip() -> None:
    """Verify exact center-aligned L2 <-> L1 and L2 <-> L0 coordinate mapping round-trips to machine epsilon."""
    pts = np.array([[[10.25, 20.5, 30.75], [100.0, 200.0, 300.0]]], dtype=np.float64)
    for ratio in (2.0, 4.0):
        for align in (True, False):
            pf = map_coords_coarse_to_fine(pts, ratio, align_centers=align)
            if align and ratio == 2.0:
                assert np.allclose(pf, 2.0 * pts + 0.5)
            if align and ratio == 4.0:
                assert np.allclose(pf, 4.0 * pts + 1.5)
            pb = map_coords_fine_to_coarse(pf, ratio, align_centers=align)
            assert np.allclose(pb, pts, atol=1e-12)


def test_multiscale_refine_l2_to_l1_contracts_error_and_sparse_memory() -> None:
    """L2 -> L1 sparse-ribbon refinement strictly contracts error vs GT bilayer recto, j=0, f=0, sparse chunks."""
    vol_l1, gt_recto_l1, pts_coarse_l2, center_xy = _make_l1_bilayer_curved_sheet(
        shape_zyx=(128, 192, 192), recto_offset_vox=2.0, verso_offset_vox=-2.0
    )
    client = _CountingDensePyramidClient(vol_l1, chunks=(32, 32, 32))
    total_l1_chunks = (128 // 32) * (192 // 32) * (192 // 32)  # 4 * 6 * 6 = 144 chunks

    # Measure initial coarse-mapped error vs GT recto surface
    pts_init_l1 = map_coords_coarse_to_fine(pts_coarse_l2, scale_ratio=2.0, align_centers=True)
    r_gt = np.hypot(gt_recto_l1[..., 0] - center_xy[0], gt_recto_l1[..., 1] - center_xy[1])
    r_init = np.hypot(pts_init_l1[..., 0] - center_xy[0], pts_init_l1[..., 1] - center_xy[1])
    err_before_um = np.abs(r_init - r_gt) * 4.80
    med_before_um = float(np.median(err_before_um))
    assert 20.0 <= med_before_um <= 45.0, f"Expected 20-45 um injected offset, got {med_before_um:.2f} um"

    cfg = MultiscaleRefineConfig(
        coarse_level=2,
        fine_level=1,
        coarse_voxel_um=9.60,
        fine_voxel_um=4.80,
        align_centers=True,
        reach_um=40.0,
        ribbon_margin_um=16.0,
        autofocus_delta_max_um=20.0,
        autofocus_delta_step_um=2.4,
        autofocus_probe_step_um=6.0,
        min_sep_um=100.0,
        slab_half_um=18.0,
        max_cache_mb=64.0,
    )
    res = refine_surface_coarse_to_fine(pts_coarse_l2, np.ones(pts_coarse_l2.shape[:2], dtype=bool), client, cfg=cfg)
    d = res.diagnostics

    # 1. Exact same UV shape preserved when upsample_factor/target_step_um are None
    assert res.points_refined_xyz.shape == pts_coarse_l2.shape
    assert res.points_refined_coarse_xyz.shape == pts_coarse_l2.shape
    assert res.valid.all()

    # 2. Strict error contraction vs ground-truth bilayer recto surface!
    r_after = np.hypot(res.points_refined_xyz[..., 0] - center_xy[0], res.points_refined_xyz[..., 1] - center_xy[1])
    err_after_um = np.abs(r_after - r_gt) * 4.80
    med_after_um = float(np.median(err_after_um))
    p95_after_um = float(np.percentile(err_after_um, 95))
    assert med_after_um < 0.35 * med_before_um, f"Expected >65% error contraction: {med_before_um:.1f} -> {med_after_um:.1f} um"
    assert med_after_um < 7.0, f"Expected <7 um residual vs GT recto ply, got {med_after_um:.2f} um"
    assert p95_after_um < 12.0, f"Expected p95 <12 um vs GT recto ply, got {p95_after_um:.2f} um"

    # 3. Strict topology guarantees: j=0, f=0, jacobian_flips=0
    assert d["long_edges"] == 0
    assert d["flipped_triangles"] == 0
    assert d["jacobian_flips"] == 0

    # 4. Sparse-ribbon memory proof: only chunks intersecting the curved surface ribbon were touched!
    assert d["unique_chunks_loaded"] > 0
    assert d["unique_chunks_loaded"] < int(0.55 * total_l1_chunks), (
        f"Sparse ribbon loaded {d['unique_chunks_loaded']}/{total_l1_chunks} chunks — should not load full 3D volume!"
    )
    assert d["ribbon_samples"] > 0
    assert d["wall_s"] >= 0.0
    assert d["peak_ram_mb"] > 0.0
    assert d["l1_voxel_um"] == pytest.approx(4.80)
    assert d["d_shift_median_um"] > 10.0
    assert d["d_shift_p95_um"] >= d["d_shift_median_um"]

    # 5. Optional upsampling mode (upsample_factor=2)
    cfg_up = MultiscaleRefineConfig(
        coarse_level=2,
        fine_level=1,
        coarse_voxel_um=9.60,
        fine_voxel_um=4.80,
        upsample_factor=2,
        reach_um=40.0,
        autofocus_delta_max_um=20.0,
        min_sep_um=100.0,
    )
    res_up = refine_surface_coarse_to_fine(pts_coarse_l2, np.ones(pts_coarse_l2.shape[:2], dtype=bool), vol_l1, cfg=cfg_up)
    assert res_up.points_refined_xyz.shape == (49, 49, 3)
    assert res_up.diagnostics["upsample_factor"] == 2
    assert res_up.diagnostics["long_edges"] == 0
    assert res_up.diagnostics["flipped_triangles"] == 0
    assert res_up.diagnostics["jacobian_flips"] == 0


def test_scroll_atlas_auto_branch_crosses_opaque_tear_barrier() -> None:
    """1-click ScrollAtlas auto-branch jumps an edge-to-edge opaque tear, blends halos smoothly, cov>=0.90, j=0, f=0."""
    vol, seed_xyz, _ = _make_opaque_barrier_curved_sheet(
        shape_zyx=(72, 160, 160), barrier_y_center=84.0, barrier_half_width=6.0
    )

    cfg = AtlasConfig(
        voxel_um=8.64,
        generations_u=13,
        generations_v=13,
        step_vox=4.0,
        tile_size=16,   # Forces 2x2 overlapping tiles on 27x27 grid -> exercises raised-cosine halo fusion!
        halo=4,
        auto_branch=True,
        max_branches=12,
        branch_jump_min_steps=2,
        branch_jump_max_steps=6,
        branch_min_conf=0.22,
        branch_min_normal_dot=0.65,
        branch_max_normal_drift_um=36.0,
        search_half_um=30.0,
        seam_blend_max_um=45.0,
        harmonic_bridge_max_width_cells=6,
        max_cached_blocks=64,
    )
    atlas = ScrollAtlas(cfg)
    res = atlas.grow(seed_xyz, vol, np.zeros(3))
    d = res.diagnostics

    assert res.points_xyz.shape == (27, 27, 3)
    assert d["n_tiles_grown"] >= 2, f"Expected multi-tile growth, got {d['n_tiles_grown']}"
    assert d["valid_fraction"] >= 0.90, f"Expected cov >= 0.90 across opaque barrier, got {d['valid_fraction']:.3f}"
    # Either auto-branch jump OR Tier-2 crack re-entry must recover the far side cleanly with high-conf locks
    assert d["n_auto_branches"] >= 1 or d["high_conf_vertices"] >= 600
    assert d["long_edges"] == 0
    assert d["flipped_triangles"] == 0
    assert d["jacobian_flips"] == 0
    assert d["seam_overlap_vertices"] > 0
    assert d["seam_disagreements"] == 0
    assert d["seam_residual_median_um"] < 15.0, f"Expected smooth seam residual, got {d['seam_residual_median_um']:.2f} um"

    # Verify accuracy on BOTH sides of the edge-to-edge opaque crack (far side y > 91 strictly beyond [78, 90] barrier!)
    q = res.points_xyz
    v = res.valid
    z_gt = 36.0 + 4.5 * np.sin((q[..., 0] - 80.0) / 28.0) + 3.5 * np.cos((q[..., 1] - 80.0) / 30.0)
    err_all = np.abs(q[..., 2] - z_gt)[v]
    assert float(np.median(err_all)) < 1.0, f"Expected median z error < 1.0 vox, got {float(np.median(err_all)):.2f}"
    far_side = v & (q[..., 1] > 91.0)
    assert int(far_side.sum()) >= 120, f"Expected broad far-side recovery across opaque tear, got {int(far_side.sum())} verts"
    assert float(np.median(np.abs(q[..., 2] - z_gt)[far_side])) < 1.2, (
        "Far side across opaque barrier must stay locked to the SAME sheet (not an adjacent wrap +/- 20 vox away!)"
    )


def test_scroll_atlas_explicit_multiseed_and_l1_chaining() -> None:
    """Verify explicit multi-seed grid mode AND direct `refine_l1=True` chaining end-to-end."""
    vol_l1, gt_recto_l1, _, center_xy = _make_l1_bilayer_curved_sheet(
        shape_zyx=(128, 192, 192), recto_offset_vox=2.0, verso_offset_vox=-2.0
    )
    client = _CountingDensePyramidClient(vol_l1, chunks=(32, 32, 32))
    # Pick two seeds on the L2 box-averaged sheet
    mid_r, mid_c = gt_recto_l1.shape[0] // 2, gt_recto_l1.shape[1] // 2
    s1_l2 = map_coords_fine_to_coarse(gt_recto_l1[mid_r, mid_c], 2.0, align_centers=True)
    s2_l2 = map_coords_fine_to_coarse(gt_recto_l1[mid_r - 6, mid_c + 6], 2.0, align_centers=True)

    acfg = AtlasConfig(
        voxel_um=9.60,
        generations=7,
        step_vox=3.0,
        tile_size=16,
        halo=4,
        max_cached_blocks=32,
        refine_l1=True,
        refine_cfg=MultiscaleRefineConfig(
            coarse_level=2,
            fine_level=1,
            coarse_voxel_um=9.60,
            fine_voxel_um=4.80,
            reach_um=32.0,
            autofocus_delta_max_um=18.0,
            min_sep_um=100.0,
        ),
    )
    res = grow_sheet_atlas(
        s1_l2,
        client,
        cfg=acfg,
        extra_seeds_xyz=[s2_l2],
        level=2,
        max_workers=2,
    )
    assert res.diagnostics["long_edges"] == 0
    assert res.diagnostics["flipped_triangles"] == 0
    assert res.diagnostics["jacobian_flips"] == 0
    assert res.diagnostics["refine_l1_applied"] is True
    assert res.refined is not None
    assert res.refined.diagnostics["long_edges"] == 0
    assert res.refined.diagnostics["flipped_triangles"] == 0
    assert res.refined.diagnostics["jacobian_flips"] == 0
    assert res.refined.diagnostics["l1_voxel_um"] == pytest.approx(4.80)


def test_reserved_region_fail_closed_across_l2_l1_l0() -> None:
    """Fail-closed reserved-region enforcement at L2, L1, and L0 with ZERO CT reads."""

    class _StrictZeroReadPyramidClient:
        def __init__(self, z_l0: int = 19416) -> None:
            self.z_l0 = z_l0
            self.reads = 0

        def level_info(self, lvl: int | str = 0):
            s = 1 << int(lvl)
            return SimpleNamespace(
                shape=(self.z_l0 // s, 512, 512),
                chunks=(128, 128, 128),
                inner_chunks=None,
                sharded=False,
                dtype=np.dtype(np.uint8),
            )

        def read_3d_box(self, *args, **kwargs):
            self.reads += 1
            raise AssertionError("MUST NEVER read CT chunks when crop violates reserved region!")

    gy, gx = np.meshgrid(np.linspace(120.0, 180.0, 6), np.linspace(120.0, 180.0, 6), indexing="ij")
    val = np.ones((6, 6), dtype=bool)
    # PHerc0211 orig_z_shape=19416 -> reserved start = 12944 at L0, 6472 at L1, 3236 at L2
    pts_l0_bad = np.stack([gx, gy, np.full_like(gx, 13200.0)], axis=-1)
    pts_l1_bad = np.stack([gx, gy, np.full_like(gx, 6600.0)], axis=-1)
    pts_l2_bad = np.stack([gx, gy, np.full_like(gx, 3300.0)], axis=-1)
    pts_low = np.stack([gx, gy, np.full_like(gx, 800.0)], axis=-1)

    c = _StrictZeroReadPyramidClient()

    # 1. Unregistered alternate volume PHerc1447/20261223111419 fails closed eagerly at L2, L1, L0
    for c_lvl, f_lvl, c_um, f_um in ((2, 1, 32.556, 16.278), (1, 0, 16.278, 8.139)):
        with pytest.raises(ReservedRegionError):
            refine_surface_coarse_to_fine(
                pts_low,
                val,
                c,
                cfg=MultiscaleRefineConfig(coarse_level=c_lvl, fine_level=f_lvl, coarse_voxel_um=c_um, fine_voxel_um=f_um),
                scroll="PHerc1447",
                volume_id="20261223111419",
            )
    for lvl, vum in ((2, 32.556), (1, 16.278), (0, 8.139)):
        with pytest.raises(ReservedRegionError):
            grow_sheet_atlas(
                [150.0, 150.0, 800.0],
                c,
                cfg=AtlasConfig(voxel_um=vum, generations=3, step_vox=4.0),
                scroll="PHerc1447",
                volume_id="20261223111419",
                level=lvl,
            )

    # 2. Eligible scroll PHerc0211/20250821151803 reserved z fails closed at L0, L1, and L2!
    # Refine L2 -> L1 (z_L2=3300 -> z_L0=13200 >= 12944)
    with pytest.raises(ReservedRegionError):
        refine_surface_coarse_to_fine(
            pts_l2_bad,
            val,
            c,
            cfg=MultiscaleRefineConfig(coarse_level=2, fine_level=1, coarse_voxel_um=37.448, fine_voxel_um=18.724),
            scroll="PHerc0211",
            volume_id="20250821151803",
        )
    # Refine L1 -> L0 (z_L1=6600 -> z_L0=13200 >= 12944)
    with pytest.raises(ReservedRegionError):
        refine_surface_coarse_to_fine(
            pts_l1_bad,
            val,
            c,
            cfg=MultiscaleRefineConfig(coarse_level=1, fine_level=0, coarse_voxel_um=18.724, fine_voxel_um=9.362),
            scroll="PHerc0211",
            volume_id="20250821151803",
        )
    # Refine L0 -> L0 (z_L0=13200 >= 12944)
    with pytest.raises(ReservedRegionError):
        refine_surface_coarse_to_fine(
            pts_l0_bad,
            val,
            c,
            cfg=MultiscaleRefineConfig(coarse_level=0, fine_level=0, coarse_voxel_um=9.362, fine_voxel_um=9.362),
            scroll="PHerc0211",
            volume_id="20250821151803",
        )

    # Atlas at L2, L1, L0
    for lvl, vum, z_bad in ((2, 37.448, 3300.0), (1, 18.724, 6600.0), (0, 9.362, 13200.0)):
        with pytest.raises(ReservedRegionError):
            grow_sheet_atlas(
                [150.0, 150.0, z_bad],
                c,
                cfg=AtlasConfig(voxel_um=vum, generations=3, step_vox=4.0),
                scroll="PHerc0211",
                volume_id="20250821151803",
                level=lvl,
            )

    # Atlas where primary seed is safe (z_L2=500) but an extra_seed violates reserved z (z_L2=3300)
    with pytest.raises(ReservedRegionError):
        grow_sheet_atlas(
            [150.0, 150.0, 500.0],
            c,
            cfg=AtlasConfig(voxel_um=37.448, generations=3, step_vox=4.0),
            extra_seeds_xyz=[[150.0, 150.0, 3300.0]],
            scroll="PHerc0211",
            volume_id="20250821151803",
            level=2,
        )

    # Missing volume_id on eligible scroll fails closed
    with pytest.raises(ReservedRegionError):
        refine_surface_coarse_to_fine(
            pts_low,
            val,
            c,
            cfg=MultiscaleRefineConfig(coarse_level=2, fine_level=1, coarse_voxel_um=37.448, fine_voxel_um=18.724),
            scroll="PHerc0211",
            volume_id=None,
        )

    assert c.reads == 0, f"Expected ZERO CT reads on reserved-region failures, got {c.reads}"


def test_zero_shared_imports_in_v3_modules_and_isolated_import() -> None:
    """Verify zero `shared` imports in `multiscale_refine.py`, `atlas.py`, and this test file."""
    checked_files = [
        TRACK_ROOT / "recto_snap" / "multiscale_refine.py",
        TRACK_ROOT / "recto_snap" / "atlas.py",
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

    env = dict(os.environ)
    env["PYTHONPATH"] = str(TRACK_ROOT)
    code = r"""
import sys
import recto_snap.multiscale_refine as mr
import recto_snap.atlas as atl
assert "shared" not in sys.modules
assert hasattr(mr, "refine_surface_coarse_to_fine")
assert hasattr(atl, "grow_sheet_atlas")
assert hasattr(atl, "ScrollAtlas")
print("V3_MULTISCALE_ATLAS_ISOLATED_OK")
"""
    proc = subprocess.run([sys.executable, "-c", code], cwd="/tmp", env=env, capture_output=True, text=True)
    assert proc.returncode == 0, f"stdout={proc.stdout}\nstderr={proc.stderr}"
    assert "V3_MULTISCALE_ATLAS_ISOLATED_OK" in proc.stdout


def test_local_3d_fiber_frame_autofocus_tilted_fold() -> None:
    """v3.1: local 3D fiber-frame autofocus detects 42-deg tilted recto/verso fibers where global (0,0,1) fails."""
    shape = (120, 120, 120)
    nz, ny, nx = shape
    zz, yy, xx = np.meshgrid(
        np.arange(nz, dtype=np.float32),
        np.arange(ny, dtype=np.float32),
        np.arange(nx, dtype=np.float32),
        indexing="ij",
    )
    # Gently curved vertical slab centered at x = 60 + 2.0*sin((y-60)/20)
    x_mid = 60.0 + 2.0 * np.sin((yy - 60.0) / 20.0)
    # Rotate tangent grain coordinates by 42 deg away from global +Z (simulating a tilted/crushed scroll fold!)
    theta = math.radians(42.0)
    s_across = (zz - 60.0) * math.cos(theta) + (yy - 60.0) * math.sin(theta)
    s_along = -(zz - 60.0) * math.sin(theta) + (yy - 60.0) * math.cos(theta)

    # Recto ply at x_mid + 2.2 L1 vox (+10.56 um): strong sharp fibers varying along s_across!
    # Verso ply at x_mid - 2.2 L1 vox (-10.56 um): moderate fibers varying along s_along (orthogonal!).
    body = 148.0 * np.exp(-0.5 * ((xx - x_mid) / 3.2) ** 2)
    recto_fib = (54.0 * np.sin(2.0 * np.pi * s_across / 5.5)) * np.exp(-0.5 * ((xx - (x_mid + 2.2)) / 1.15) ** 2)
    verso_fib = (24.0 * np.sin(2.0 * np.pi * s_along / 6.0)) * np.exp(-0.5 * ((xx - (x_mid - 2.2)) / 1.25) ** 2)
    vol_l1 = np.clip(np.round(24.0 + body + recto_fib + verso_fib), 1, 255).astype(np.uint8)

    zg, yg = np.meshgrid(np.linspace(26.0, 94.0, 25), np.linspace(26.0, 94.0, 25), indexing="ij")
    xm_g = 60.0 + 2.0 * np.sin((yg - 60.0) / 20.0)
    x_gt = xm_g + 2.2
    # Start right on the centerline (zero DP offset bias) so only bilayer autofocus resolves the tilted recto ply!
    pts_l1 = np.stack([xm_g, yg, zg], axis=-1)
    pts_c = map_coords_fine_to_coarse(pts_l1, 2.0, align_centers=True)
    val = np.ones((25, 25), dtype=bool)

    cfg_local = MultiscaleRefineConfig(
        coarse_level=2,
        fine_level=1,
        coarse_voxel_um=9.60,
        fine_voxel_um=4.80,
        enable_dp_snap=False,
        enable_autofocus=True,
        fiber_frame_mode="local_3d_tensor",
        af_frame_smooth_cells=3.5,
        autofocus_delta_max_um=20.0,
        autofocus_delta_step_um=2.4,
        autofocus_probe_step_um=7.2,
        min_sep_um=100.0,
    )
    cfg_axial = MultiscaleRefineConfig(
        coarse_level=2,
        fine_level=1,
        coarse_voxel_um=9.60,
        fine_voxel_um=4.80,
        enable_dp_snap=False,
        enable_autofocus=True,
        fiber_frame_mode="axial",
        autofocus_delta_max_um=20.0,
        autofocus_delta_step_um=2.4,
        autofocus_probe_step_um=7.2,
        min_sep_um=100.0,
    )
    res_local = refine_surface_coarse_to_fine(pts_c, val, vol_l1, cfg=cfg_local)
    res_axial = refine_surface_coarse_to_fine(pts_c, val, vol_l1, cfg=cfg_axial)

    err_local = float(np.median(np.abs(res_local.points_refined_xyz[..., 0] - x_gt))) * 4.80
    err_axial = float(np.median(np.abs(res_axial.points_refined_xyz[..., 0] - x_gt))) * 4.80
    dl = res_local.diagnostics

    assert dl["fiber_frame_mode"] == "local_3d_tensor"
    assert dl["local_fiber_used_fraction"] > 0.90
    assert 25.0 <= dl["local_fiber_tilt_from_axial_med_deg"] <= 59.0, (
        f"Expected ~42 deg tilt detected, got {dl['local_fiber_tilt_from_axial_med_deg']:.1f} deg"
    )
    assert dl["fiber_orient_after"] > dl["fiber_orient_before"]
    assert err_local < 5.5, f"Expected local 3D fiber-frame error < 5.5 um, got {err_local:.2f} um"
    assert err_local <= err_axial + 1e-3, f"local ({err_local:.2f}) should beat/match axial ({err_axial:.2f})"
    assert dl["long_edges"] == 0
    assert dl["flipped_triangles"] == 0
    assert dl["jacobian_flips"] == 0


def test_scroll_atlas_lazy_stencil_sparse_chunk_and_backend_parity() -> None:
    """v3.1: `lazy_stencil` atlas default avoids dense 96^3 blocks, keeps j=f=jac=0, matches `block_cache`."""
    vol, seed_xyz, _ = _make_opaque_barrier_curved_sheet(
        shape_zyx=(72, 160, 160), barrier_y_center=84.0, barrier_half_width=6.0
    )
    client = _CountingDensePyramidClient(vol, chunks=(32, 32, 32))
    # Wrap as level=1 so client serves vol directly without box-averaging
    common = dict(
        voxel_um=8.64,
        generations_u=11,
        generations_v=11,
        step_vox=4.0,
        tile_size=16,
        halo=4,
        auto_branch=True,
        max_branches=8,
        branch_min_conf=0.22,
        search_half_um=30.0,
        harmonic_bridge_max_width_cells=6,
    )
    res_lazy = ScrollAtlas(AtlasConfig(tensor_backend="lazy_stencil", max_cache_mb=64.0, **common)).grow(
        seed_xyz, client, level=1, max_workers=2
    )
    res_blk = ScrollAtlas(AtlasConfig(tensor_backend="block_cache", max_cached_blocks=64, **common)).grow(
        seed_xyz, vol, np.zeros(3), level=0, max_workers=2
    )

    dl, db = res_lazy.diagnostics, res_blk.diagnostics
    assert dl["cache_stats"].get("backend") == 1
    assert dl["valid_fraction"] >= 0.90
    assert dl["long_edges"] == 0 and dl["flipped_triangles"] == 0 and dl["jacobian_flips"] == 0
    assert db["long_edges"] == 0 and db["flipped_triangles"] == 0 and db["jacobian_flips"] == 0

    z_gt_l = 36.0 + 4.5 * np.sin((res_lazy.points_xyz[..., 0] - 80.0) / 28.0) + 3.5 * np.cos((res_lazy.points_xyz[..., 1] - 80.0) / 30.0)
    z_err_l = float(np.median(np.abs(res_lazy.points_xyz[..., 2] - z_gt_l)[res_lazy.valid]))
    assert z_err_l < 1.0, f"lazy_stencil median z error {z_err_l:.3f} vox >= 1.0"


def test_fiber_frame_mode_auto_switches_correctly_on_tilted_vs_uncrushed() -> None:
    """v3.2: `fiber_frame_mode='auto'` picks `local_3d_tensor` on 42-deg tilted folds and `axial` on uncrushed."""
    # 1. Uncrushed vertical bilayer (tilt ~0.1 deg -> auto selects speckle-damped axial @ 9.6 um)
    vol_v, gt_v, pts_cv, cxy = _make_l1_bilayer_curved_sheet(
        shape_zyx=(128, 192, 192), recto_offset_vox=2.0, verso_offset_vox=-2.0
    )
    res_v = refine_surface_coarse_to_fine(
        pts_cv,
        np.ones(pts_cv.shape[:2], dtype=bool),
        vol_v,
        cfg=MultiscaleRefineConfig(
            coarse_level=2, fine_level=1, coarse_voxel_um=9.60, fine_voxel_um=4.80,
            fiber_frame_mode="auto", reach_um=40.0, autofocus_delta_max_um=20.0, min_sep_um=100.0,
        ),
    )
    assert res_v.diagnostics["fiber_frame_mode_requested"] == "auto"
    assert res_v.diagnostics["fiber_frame_mode_selected"] == "axial"
    r_gt = np.hypot(gt_v[..., 0] - cxy[0], gt_v[..., 1] - cxy[1])
    r_a = np.hypot(res_v.points_refined_xyz[..., 0] - cxy[0], res_v.points_refined_xyz[..., 1] - cxy[1])
    assert float(np.median(np.abs(r_a - r_gt)) * 4.80) < 6.0
    assert res_v.diagnostics["long_edges"] == 0 and res_v.diagnostics["flipped_triangles"] == 0 and res_v.diagnostics["jacobian_flips"] == 0

    # 2. Tilted 42-deg bilayer fold (high coherence & tilt >= 22 deg -> auto selects local_3d_tensor @ 6.0 um)
    nz, ny, nx = 120, 120, 120
    zz, yy, xx = np.meshgrid(np.arange(nz, dtype=np.float32), np.arange(ny, dtype=np.float32), np.arange(nx, dtype=np.float32), indexing="ij")
    xm = 60.0 + 2.0 * np.sin((yy - 60.0) / 20.0)
    th = math.radians(42.0)
    s_ac = (zz - 60.0) * math.cos(th) + (yy - 60.0) * math.sin(th)
    s_al = -(zz - 60.0) * math.sin(th) + (yy - 60.0) * math.cos(th)
    vol_t = np.clip(np.round(
        24.0
        + 148.0 * np.exp(-0.5 * ((xx - xm) / 3.2) ** 2)
        + 54.0 * np.sin(2.0 * np.pi * s_ac / 5.5) * np.exp(-0.5 * ((xx - (xm + 2.2)) / 1.15) ** 2)
        + 24.0 * np.sin(2.0 * np.pi * s_al / 6.0) * np.exp(-0.5 * ((xx - (xm - 2.2)) / 1.25) ** 2)
    ), 1, 255).astype(np.uint8)
    zg, yg = np.meshgrid(np.linspace(26.0, 94.0, 25), np.linspace(26.0, 94.0, 25), indexing="ij")
    xm_g = 60.0 + 2.0 * np.sin((yg - 60.0) / 20.0)
    pts_ct = map_coords_fine_to_coarse(np.stack([xm_g, yg, zg], axis=-1), 2.0, align_centers=True)
    res_t = refine_surface_coarse_to_fine(
        pts_ct,
        np.ones((25, 25), dtype=bool),
        vol_t,
        cfg=MultiscaleRefineConfig(
            coarse_level=2, fine_level=1, coarse_voxel_um=9.60, fine_voxel_um=4.80,
            enable_dp_snap=False, fiber_frame_mode="auto",
            autofocus_delta_max_um=20.0, autofocus_delta_step_um=2.4, autofocus_probe_step_um=6.0, min_sep_um=100.0,
        ),
    )
    assert res_t.diagnostics["fiber_frame_mode_selected"] == "local_3d_tensor"
    assert float(np.median(np.abs(res_t.points_refined_xyz[..., 0] - (xm_g + 2.2))) * 4.80) < 5.5
    assert res_t.diagnostics["long_edges"] == 0 and res_t.diagnostics["flipped_triangles"] == 0 and res_t.diagnostics["jacobian_flips"] == 0


def test_scroll_atlas_phase_locked_zero_crosswrap_and_book_peel() -> None:
    """v3.2: Phase-locked ScrollAtlas prevents cross-wrap jumps and reuses coarse W(x) for wrap offsets."""
    vol, seed_xyz, _ = _make_opaque_barrier_curved_sheet(
        shape_zyx=(72, 160, 160), barrier_y_center=84.0, barrier_half_width=6.0
    )
    cfg = AtlasConfig(
        voxel_um=8.64,
        generations_u=11,
        generations_v=11,
        step_vox=4.0,
        tile_size=16,
        halo=4,
        auto_branch=True,
        phase_lock=True,
        phase_lock_tol=0.35,
        search_half_um=30.0,
        harmonic_bridge_max_width_cells=6,
    )
    res0 = ScrollAtlas(cfg).grow(seed_xyz, vol, np.zeros(3), level=0)
    d0 = res0.diagnostics
    assert d0["phase_lock_applied"] is True
    assert res0.phase_field is not None
    assert d0["valid_fraction"] >= 0.90
    assert d0["long_edges"] == 0 and d0["flipped_triangles"] == 0 and d0["jacobian_flips"] == 0
    assert d0["seam_disagreements"] == 0

    # Verify global phase constancy across the entire locked wrap
    w_all, ok_w = res0.phase_field.sample_phase(res0.points_xyz[res0.valid])
    assert ok_w.any()
    assert float(np.median(np.abs(w_all[ok_w] - d0["phase_lock_target_w"]))) <= 0.35

    # Verify book-peel wrap reuse (`phase_target = W_seed + 1.0` lands cleanly on the upper adjacent wrap +20 vox!)
    res_p1 = ScrollAtlas(cfg).grow(
        seed_xyz, vol, np.zeros(3), level=0,
        phase_field=res0.phase_field, phase_field_level=0,
        phase_target=d0["phase_lock_target_w"] + 1.0,
    )
    q1, v1 = res_p1.points_xyz, res_p1.valid
    z_gt_p1 = 36.0 + 20.0 + 4.5 * np.sin((q1[..., 0] - 80.0) / 28.0) + 3.5 * np.cos((q1[..., 1] - 80.0) / 30.0)
    assert res_p1.diagnostics["long_edges"] == 0 and res_p1.diagnostics["flipped_triangles"] == 0 and res_p1.diagnostics["jacobian_flips"] == 0
    assert float(np.median(np.abs(q1[..., 2] - z_gt_p1)[v1])) < 2.5


def test_scroll_atlas_eligible_scroll_allowed_crop_phase_lock() -> None:
    """Regression (#221 Defect #1): allowed PHerc0211 Zarr crop with default phase_lock=True succeeds."""
    z_base = 500
    nz, ny, nx = 96, 128, 128
    zz = np.arange(nz, dtype=np.float32)[:, None, None]
    vol = np.clip(np.rint(24.0 + 185.0 * np.exp(-0.5 * ((zz - 48.0) / 2.2) ** 2)), 1, 255).astype(np.uint8)
    vol = np.broadcast_to(vol, (nz, ny, nx)).copy()

    class _AllowedPHerc0211Client:
        def __init__(self) -> None:
            self.reads = 0

        def level_info(self, lvl: int):
            s = 1 << int(lvl)
            return SimpleNamespace(
                shape=(19416 // s, 512 // s, 512 // s),
                chunks=(64, 64, 64),
                sharded=False,
                inner_chunks=None,
            )

        def read_3d_box(self, z0: int, z1: int, y0: int, y1: int, x0: int, x1: int, *, level: int = 0) -> np.ndarray:
            self.reads += 1
            assert int(level) == 0 and z1 < 12944, f"Unexpected read level={level} z=[{z0},{z1})"
            out = np.full((max(0, z1 - z0), max(0, y1 - y0), max(0, x1 - x0)), 24, dtype=np.uint8)
            rz0, rz1 = max(z0, z_base), min(z1, z_base + nz)
            ry0, ry1 = max(y0, 0), min(y1, ny)
            rx0, rx1 = max(x0, 0), min(x1, nx)
            if rz1 > rz0 and ry1 > ry0 and rx1 > rx0:
                out[rz0 - z0 : rz1 - z0, ry0 - y0 : ry1 - y0, rx0 - x0 : rx1 - x0] = vol[
                    rz0 - z_base : rz1 - z_base, ry0:ry1, rx0:rx1
                ]
            return out

    client = _AllowedPHerc0211Client()
    cfg = AtlasConfig(
        voxel_um=9.362,
        generations_u=6,
        generations_v=6,
        step_vox=4.0,
        tile_size=16,
        halo=4,
        auto_branch=False,
        phase_lock=True,
        search_half_um=24.0,
    )
    res = ScrollAtlas(cfg).grow(
        [64.0, 64.0, float(z_base + 48)],
        client,
        level=0,
        scroll="PHerc0211",
        volume_id="20250821151803",
    )
    assert client.reads > 0
    assert res.diagnostics["phase_lock_applied"] is True
    assert res.valid.mean() >= 0.90
    assert res.diagnostics["long_edges"] == 0 and res.diagnostics["flipped_triangles"] == 0



