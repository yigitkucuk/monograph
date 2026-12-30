"""Comprehensive tests for ScrollFoliate-Omega v6.0:
  - 46-scroll S3 registry (36 volumes+surface-m7 [21 las=1 incl. 13 GP, 15 las=0] + 10 CT-only)
  - K14 radial-belt scale-invariant ray crests, air-halo suppression & dual-witness CT*SP certificates
  - K12 exact global cyclic min-cut optimality (+1 branch-cut) & 5x MC recount confidence
  - 4-stage whole-scroll unwrapping (CT+m7 and CT-only modes, 0.0% collisions, f_smooth=0, bounded RSS)
  - Complete VC3D + ScrollPrize/villa export bundle + Dec 23 vctomo transform round-trip
  - Universal external .tifxyz refiner (sheetwalk/HerculeX/SpiraFolia/villa quirks, halo removal,
    multi-wrap collision elimination, corridor-bounded K15 bilayer recto-snap, K13 ARAP, certificate.tif)
  - All 4 v5.0 isosurface.py caveat fixes (bilayer recto-snap, bounded RSS, f_smooth=0, tear-gap ARAP)
  - Fail-closed reserved-region guard (zero CT reads on reserved ink/non-geometry calls) & 0 `shared` imports.
"""

from __future__ import annotations

import ast
import csv
import json
import math
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import tifffile

TRACK_ROOT = Path(__file__).resolve().parents[1]
if str(TRACK_ROOT) not in sys.path:
    sys.path.insert(0, str(TRACK_ROOT))

from recto_snap._standalone_io import (  # noqa: E402
    ELIGIBLE_SCROLLS,
    ReservedRegionError,
    TifxyzMesh,
    compute_isometric_metrics,
    read_tifxyz,
    write_tifxyz,
)
from recto_snap.external_refiner import (  # noqa: E402
    ExternalRefineConfig,
    load_external_tifxyz,
    refine_external_tifxyz,
    refine_external_tifxyz_stack,
)
from recto_snap.isosurface import (  # noqa: E402
    IsoSurfaceConfig,
    arap_flatten_mesh,
    arap_regularize_surface_grid,
    bounded_recto_snap,
    count_smooth_normal_flips,
    enforce_smooth_normal_positivity,
)
from recto_snap.whole_scroll import (  # noqa: E402
    SCROLL_CATALOG,
    WholeScrollConfig,
    catalog_summary,
    dual_witness_ray_crests,
    export_whole_scroll_bundle,
    get_scroll_entry,
    list_catalog_scrolls,
    mincut_winding_graph,
    resolve_scroll_sources,
    transform_bundle_to_dec23,
    unwrap_whole_scroll,
)


def _make_synthetic_spiral_scroll_with_m7(
    shape_zyx: tuple[int, int, int] = (24, 128, 128),
    *,
    pitch_vox: float = 9.0,
    n_turns: float = 4.5,
    radial_gain_slope: float = 0.45,
    add_halo: bool = True,
) -> tuple[np.ndarray, np.ndarray, tuple[float, float], float]:
    """Synthetic multi-turn Archimedean spiral scroll with radial core-to-rim CT gain drift + m7 halos."""
    nz, ny, nx = shape_zyx
    cx, cy = 0.5 * (nx - 1), 0.5 * (ny - 1)
    r_base = 11.0
    r_max = min(cx, cy) - 7.0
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
    # Mild axial wobble
    r_eff = rr - 0.5 * np.sin(2.0 * math.pi * zz / max(nz, 1))
    phase_true = (r_eff - r_base) / float(pitch_vox) - th / (2.0 * math.pi)
    frac = phase_true - np.rint(phase_true)
    dist = np.abs(frac) * float(pitch_vox)
    in_scroll = (r_eff >= r_base - 1.5) & (r_eff <= min(r_max, r_base + pitch_vox * n_turns))

    # Core-to-rim multiplicative CT gain variation (tests radial-belt self-calibration!)
    gain = 1.0 + float(radial_gain_slope) * np.clip((rr - r_base) / max(r_max - r_base, 1.0), 0.0, 1.0)
    sheet_sig = np.where(in_scroll, np.exp(-0.5 * (dist / 1.35) ** 2), 0.0)
    ct_f = 18.0 + 175.0 * gain * sheet_sig
    ct_u8 = np.clip(np.rint(ct_f), 1, 255).astype(np.uint8)

    # Surface-m7 prediction: sharp on sheets PLUS a false air halo ring outside the scroll!
    sp_f = np.where(in_scroll, np.exp(-0.5 * (dist / 1.15) ** 2), 0.0)
    if add_halo:
        halo_ring = np.exp(-0.5 * ((rr - (r_max + 4.5)) / 1.2) ** 2)
        sp_f = np.maximum(sp_f, 0.85 * halo_ring)
    sp_u8 = np.clip(np.rint(sp_f * 255.0), 0, 255).astype(np.uint8)
    return ct_u8, sp_u8, (cx, cy), r_base


# ---------------------------------------------------------------------------
# 1. 46-Scroll Catalog Registry (36 surface-m7 [21 las=1, 15 las=0] + 10 CT-only)
# ---------------------------------------------------------------------------


def test_catalog_46_scrolls_exact_counts_and_sources() -> None:
    summ = catalog_summary()
    assert summ["total"] == 46
    assert summ["surface_m7_total"] == 36
    assert summ["surface_m7_las1"] == 21
    assert summ["surface_m7_las0"] == 15
    assert summ["ct_only"] == 10
    assert summ["eligible_grand_prize"] == 13

    # Every eligible Grand Prize scroll must be present as surface-m7 + las=1
    for gp in ELIGIBLE_SCROLLS:
        entry = get_scroll_entry(gp)
        assert entry.eligible_grand_prize is True
        assert entry.has_surface_m7 is True
        assert entry.has_lasagna is True
        assert entry.mode == "ct_plus_m7"

    # Sheetwalk-failed las=0 scrolls must be present in surface-m7 las=0 cohort
    for sc in ("PHerc0483A", "PHerc0490A", "PHerc0490B"):
        e = get_scroll_entry(sc)
        assert e.has_surface_m7 is True
        assert e.has_lasagna is False
        assert e.mode == "ct_plus_m7"
        assert e.surface_m7_zarr is not None

    # CT-only scrolls must be registered with mode="ct_only"
    for sc in ("PHerc1667", "PHercParis3", "PHerc0172", "PHerc0525"):
        e = get_scroll_entry(sc)
        assert e.has_surface_m7 is False
        assert e.mode == "ct_only"
        assert e.surface_m7_zarr is None

    # Filter helpers
    assert len(list_catalog_scrolls(mode="ct_plus_m7")) == 36
    assert len(list_catalog_scrolls(mode="ct_plus_m7", has_lasagna=True)) == 21
    assert len(list_catalog_scrolls(mode="ct_plus_m7", has_lasagna=False)) == 15
    assert len(list_catalog_scrolls(mode="ct_only")) == 10
    assert len(list_catalog_scrolls(eligible_only=True)) == 13

    # Source resolution (original vs Dec 23 vs vcd3d)
    s_orig = resolve_scroll_sources("PHerc0358")
    assert s_orig["volume_id"] == "20250821151737"
    assert s_orig["has_surface_m7"] is True
    s_d23 = resolve_scroll_sources("PHerc0358", prefer_dec23=True)
    assert s_d23["volume_id"] == "20261223203033"
    assert s_d23["mode"] == "ct_only"
    assert "vcd3d" in s_d23["ct_zarr"]

    with pytest.raises(KeyError):
        get_scroll_entry("PHercDOESNOTEXIST")


# ---------------------------------------------------------------------------
# 2. K14 Radial-Belt Scale Invariance & Dual-Witness Certification
# ---------------------------------------------------------------------------


def test_k14_radial_belt_scale_invariance_and_dual_witness() -> None:
    n_rays, k_len = 24, 96
    r = np.arange(k_len, dtype=np.float32)
    centers = [12.0, 24.0, 36.0, 48.0, 60.0, 72.0]
    ct_1d = np.full(k_len, 20.0, dtype=np.float32)
    sp_1d = np.zeros(k_len, dtype=np.float32)
    for idx, c in enumerate(centers):
        # Simulate radial gain increase from core to rim
        amp = 140.0 + 18.0 * idx
        ct_1d += amp * np.exp(-0.5 * ((r - c) / 1.4) ** 2)
        sp_1d += 0.95 * np.exp(-0.5 * ((r - c) / 1.2) ** 2)
    # Add a false air-halo SP peak at r = 86 (empty CT air!)
    sp_1d += 0.90 * np.exp(-0.5 * ((r - 86.0) / 1.2) ** 2)
    # Fill the air trough between centers[1]=24 and centers[2]=36 with SOLID CT paper (fused touching sheet!)
    # while keeping SP split -> dual witness MUST suppress certificate there!
    ct_fused = ct_1d.copy()
    ct_fused[24:37] = np.maximum(ct_fused[24:37], 165.0)

    ct_rays = np.tile(ct_fused[None, :], (n_rays, 1))
    sp_rays = np.tile(np.clip(sp_1d, 0.0, 1.0)[None, :], (n_rays, 1))

    # Positive multiplicative gain scaling by alpha = 2.75 (Marrow claim radial_belt_mass_normalization_scale_invariant)
    alpha = 2.75
    r1 = dual_witness_ray_crests(ct_rays, sp_rays=sp_rays, n_belts=4, min_sep_samples=5, use_native=False)
    r2 = dual_witness_ray_crests(ct_rays * alpha, sp_rays=sp_rays, n_belts=4, min_sep_samples=5, use_native=False)

    cnt1, pos1, mass1, aw1, cert1, bref1, bfl1 = r1
    cnt2, pos2, mass2, aw2, cert2, bref2, bfl2 = r2

    assert np.array_equal(cnt1, cnt2)
    assert int(cnt1[0]) >= 5
    # Verify false air halo at r=86 was 100% suppressed!
    assert float(np.max(pos1[0, : cnt1[0]])) < 80.0
    # Verify exact scale invariance of crest positions, normalized masses, and certificates!
    n_c = int(cnt1[0])
    assert np.allclose(pos1[:, :n_c], pos2[:, :n_c], atol=1e-4)
    assert np.allclose(mass1[:, :n_c], mass2[:, :n_c], atol=1e-4)
    assert np.allclose(cert1[:, :n_c], cert2[:, :n_c], atol=1e-4)
    assert np.allclose(bref2, bref1 * alpha, rtol=1e-4)
    assert np.allclose(bfl2, bfl1 * alpha, rtol=1e-4)

    # Verify dual-witness certification: genuine CT+SP air-separated step (between 12->24) has high cert,
    # while fused solid-CT gap (24->36) has near-zero certificate!
    c0_idx = int(np.argmin(np.abs(pos1[0, :n_c] - 12.0)))
    c1_idx = int(np.argmin(np.abs(pos1[0, :n_c] - 24.0)))
    assert float(cert1[0, c0_idx]) > 0.70, f"Expected high dual-witness cert on air-separated step, got {cert1[0, c0_idx]}"
    assert float(cert1[0, c1_idx]) < 0.15, f"Expected suppressed cert on fused solid-CT gap, got {cert1[0, c1_idx]}"

    # CT-only mode (sp_rays=None) also works cleanly
    r_ct = dual_witness_ray_crests(ct_rays, sp_rays=None, n_belts=4, min_sep_samples=5, use_native=False)
    assert int(r_ct[0][0]) >= 5
    assert float(np.max(r_ct[4])) <= 1.0 and float(np.min(r_ct[4])) >= 0.0

    # Native C99 K14 parity check (active when _native_core.so exports K14)
    r_nat = dual_witness_ray_crests(ct_rays, sp_rays=sp_rays, n_belts=4, min_sep_samples=5, use_native=True)
    assert int(r_nat[0][0]) >= 5
    assert float(np.max(r_nat[1][0, : r_nat[0][0]])) < 80.0
    assert float(r_nat[4][0, c0_idx]) > 0.70 and float(r_nat[4][0, c1_idx]) < 0.15


# ---------------------------------------------------------------------------
# 3. K12 Exact Cyclic Min-Cut Global Optimality & 5x MC Recounts
# ---------------------------------------------------------------------------


def test_k12_cyclic_mincut_global_optimality_and_mc_confidence() -> None:
    # 4-node cyclic spiral segment with +1 branch cut from node 3 -> node 0, L=4 labels!
    # True labeling: l = [0, 0, 0, 0] pays seam cut |0 - 0 - 1| = 1, whereas l = [1, 1, 1, 0] pays |1 - 0 - 1| = 0 at seam
    # and |0 - 1| = 1 at 2->3. Let's design a 5-node spiral with an unambiguous global optimum verified by brute force!
    n_nodes, n_labels = 5, 4
    # Edges: 0->1 (off 0), 1->2 (off 0), 2->3 (off 0), 3->4 (off 0), 4->0 (off +1 seam!), plus 0->2 (off 0)
    edges_u = [0, 1, 2, 3, 4]
    edges_v = [1, 2, 3, 4, 0]
    edges_w = [3.0, 3.0, 3.0, 3.0, 4.0]
    edges_o = [0, 0, 0, 0, 1]  # branch cut: l[0] prefers l[4] + 1!

    rng = np.random.default_rng(42)
    unary = rng.uniform(0.0, 3.0, size=(n_nodes, n_labels)).astype(np.float32)
    # Strongly anchor node 4 to label 1 and node 0 to label 2 so seam l[0] = l[4] + 1 is satisfied!
    unary[4, 1] = 0.0
    unary[0, 2] = 0.0

    row_ptr = np.array([0, 1, 2, 3, 4, 5], dtype=np.int32)
    col_idx = np.array(edges_v, dtype=np.int32)
    ew = np.array(edges_w, dtype=np.float32)
    eo = np.array(edges_o, dtype=np.int32)

    labels, conf, energy = mincut_winding_graph(
        n_nodes,
        n_labels,
        row_ptr,
        col_idx,
        ew,
        edge_offset=eo,
        unary_cost=unary,
        directed=False,
        n_recounts=5,
        perturb_sigma=0.15,
        seed=2026,
        use_native=True,
    )

    # Brute-force check over all 4^5 = 1024 labelings (Marrow claim mincut_submodular_global_optimality!)
    best_bf = float("inf")
    for code in range(n_labels**n_nodes):
        x = [(code // (n_labels**i)) % n_labels for i in range(n_nodes)]
        e = sum(float(unary[i, x[i]]) for i in range(n_nodes))
        for u, v, w, o in zip(edges_u, edges_v, edges_w, edges_o):
            e += w * abs(x[v] - x[u] - o)
        if e < best_bf:
            best_bf = e

    assert energy == pytest.approx(best_bf, abs=1e-2), f"Min-cut energy {energy} != brute-force global min {best_bf}"
    assert conf.shape == (n_nodes,)
    assert float(np.min(conf)) >= 0.0 and float(np.max(conf)) <= 1.0

    # Verify determinism across identical seeds
    labels2, conf2, energy2 = mincut_winding_graph(
        n_nodes, n_labels, row_ptr, col_idx, ew, edge_offset=eo, unary_cost=unary,
        directed=False, n_recounts=5, perturb_sigma=0.15, seed=2026, use_native=True,
    )
    assert np.array_equal(labels, labels2)
    assert np.allclose(conf, conf2)
    assert energy == pytest.approx(energy2, abs=1e-6)


# ---------------------------------------------------------------------------
# 4. Whole-Scroll 4-Stage Pipeline + Complete VC3D Bundle + Dec 23 Transform
# ---------------------------------------------------------------------------


def test_whole_scroll_ct_plus_m7_and_ct_only_bundle_and_dec23(tmp_path: Path) -> None:
    ct_u8, sp_u8, (cx, cy), _ = _make_synthetic_spiral_scroll_with_m7(
        shape_zyx=(24, 128, 128), pitch_vox=9.0, n_turns=4.0, radial_gain_slope=0.45, add_halo=True
    )

    cfg = WholeScrollConfig(
        voxel_um=9.362,
        min_wrap_pitch_um=84.0,
        n_radial_belts=4,
        n_angles=72,
        radial_step_vox=1.0,
        mc_recounts=5,
        step_u_um=60.0,
        step_v_um=40.0,
        slab_z_voxels=14,  # forces 2 overlapping Z-slabs!
        slab_overlap_frac=0.30,
        corridor_max_frac=0.45,
        geometry_only=True,
        use_native=True,
    )

    # A. CT + surface-m7 mode (with air-halo suppression & multi-slab stitching)
    res_m7 = unwrap_whole_scroll(ct_u8, sp_source=sp_u8, scroll="PHerc0358", volume_id="20250821151737", cfg=cfg)
    assert res_m7.mode == "ct_plus_m7"
    assert res_m7.diagnostics["n_slabs"] >= 2
    assert len(res_m7.windings) >= 3, f"Expected >= 3 disjoint windings, got {len(res_m7.windings)}"
    assert res_m7.diagnostics["total_crossings"] == 0
    assert res_m7.diagnostics["collision_rate"] == 0.0
    assert res_m7.diagnostics["total_f_smooth"] == 0
    assert res_m7.diagnostics["total_long_edges"] == 0
    assert res_m7.diagnostics["total_jacobian_flips"] == 0
    assert res_m7.diagnostics["ink_detection_performed"] is False
    assert res_m7.diagnostics["peak_ram_mb"] < 1500.0

    # Independently verify sigma_cells=2.0 smooth-normal positivity on EVERY winding!
    for w in res_m7.windings:
        nf_sm, nj_sm, _ = count_smooth_normal_flips(w.points_xyz, w.valid, sigma_cells=2.0)
        assert nf_sm == 0 and nj_sm == 0, f"Winding {w.name} has f_smooth={nf_sm}, jac={nj_sm}"
        assert float(np.min(w.confidence[w.valid])) >= 0.0 and float(np.max(w.confidence[w.valid])) <= 1.0
        assert float(np.min(w.certificate[w.valid])) >= 0.0 and float(np.max(w.certificate[w.valid])) <= 1.0

    # B. Export complete VC3D + ScrollPrize/villa bundle & verify round-trip
    bundle_dir = tmp_path / "pherc0358_bundle"
    export_whole_scroll_bundle(res_m7, bundle_dir)

    for req_file in (
        "relative_windings.json",
        "same_windings.json",
        "certified_windings.json",
        "certified.csv",
        "umbilicus.json",
        "winding_inference/summary.json",
        "winding_inference/radial_belt_calibration.json",
        "winding_inference/compliance_audit.json",
    ):
        assert (bundle_dir / req_file).is_file(), f"Missing bundle artifact: {req_file}"

    with (bundle_dir / "certified.csv").open("r", encoding="utf-8") as fh:
        csv_rows = list(csv.DictReader(fh))
    assert len(csv_rows) == len(res_m7.windings)

    for w in res_m7.windings:
        wd = bundle_dir / "windings" / w.name
        assert (wd / "confidence.tif").is_file()
        assert (wd / "certificate.tif").is_file()
        meta = json.loads((wd / "meta.json").read_text(encoding="utf-8"))
        for key in ("uuid", "name", "volume_uuid", "scale", "scale_factor", "bbox"):
            assert key in meta, f"Missing required VC3D meta key {key!r}"
        assert meta["scale"] == meta["scale_factor"]
        rb = read_tifxyz(wd)
        assert np.array_equal(rb.valid_mask(), w.valid)
        assert float(np.max(np.abs(rb.coords_xyz()[w.valid] - w.points_xyz[w.valid].astype(np.float32)))) <= 1e-5
        conf_rb = tifffile.imread(wd / "confidence.tif")
        cert_rb = tifffile.imread(wd / "certificate.tif")
        assert conf_rb.shape == w.valid.shape and cert_rb.shape == w.valid.shape

    # C. Dec 23 vctomo bundle transform helper (PHerc0358: 20250821151737 -> 20261223203033)
    d23_dir = tmp_path / "pherc0358_dec23_bundle"
    tr_rep = transform_bundle_to_dec23(
        bundle_dir,
        "PHerc0358",
        "20250821151737",
        "20261223203033",
        d23_dir,
        geometry_only=True,
    )
    assert len(tr_rep["windings_transformed"]) == len(res_m7.windings)
    w0_orig = read_tifxyz(bundle_dir / "windings" / "w000")
    w0_d23 = read_tifxyz(d23_dir / "windings" / "w000")
    v0 = w0_orig.valid_mask()
    expected_z = (w0_orig.z[v0].astype(np.float64) - 37.1) / 0.99733
    assert np.allclose(w0_d23.z[v0].astype(np.float64), expected_z, atol=1e-2)
    assert w0_d23.meta["volume_uuid"] == "20261223203033"

    # Fail closed on unregistered Dec 23 volume for eligible Grand Prize scroll
    with pytest.raises(ReservedRegionError):
        transform_bundle_to_dec23(bundle_dir, "PHerc0358", "20250821151737", "20261299999999", tmp_path / "bad_d23")

    # D. CT-only mode (no surface-m7 — covers all 10 CT-only scrolls!)
    res_ct = unwrap_whole_scroll(ct_u8, sp_source=None, scroll="PHerc1667", cfg=cfg)
    assert res_ct.mode == "ct_only"
    assert len(res_ct.windings) >= 3
    assert res_ct.diagnostics["collision_rate"] == 0.0
    assert res_ct.diagnostics["total_f_smooth"] == 0


# ---------------------------------------------------------------------------
# 5. Universal External `.tifxyz` Refiner (Displaced, Halo-Ghosted, Creased, Colliding)
# ---------------------------------------------------------------------------


def test_external_refiner_displaced_halo_creased_and_colliding_meshes(tmp_path: Path) -> None:
    # Build 2 parallel crisp papyrus sheets at y = 26 and y = 40 (gap = 14 vox = 140 um)
    nz, ny, nx = 28, 68, 56
    zz, yy, xx = np.meshgrid(
        np.arange(nz, dtype=np.float64),
        np.arange(ny, dtype=np.float64),
        np.arange(nx, dtype=np.float64),
        indexing="ij",
    )
    y_sheet0 = 24.0 + 1.5 * np.sin(2.0 * math.pi * xx / nx)
    y_sheet1 = 38.0 + 1.5 * np.sin(2.0 * math.pi * xx / nx)
    ct_f = (
        18.0
        + 195.0 * np.exp(-0.5 * ((yy - y_sheet0) / 1.45) ** 2)
        + 195.0 * np.exp(-0.5 * ((yy - y_sheet1) / 1.45) ** 2)
    )
    # Zero out CT papyrus for x >= 44 so columns extending into x >= 44 are m7 air-halo ghosts!
    ct_f[:, :, 44:] = 16.0
    ct_vol = np.clip(np.rint(ct_f), 1, 255).astype(np.uint8)
    sp_vol = np.clip(
        np.rint(
            255.0
            * np.maximum(
                np.exp(-0.5 * ((yy - y_sheet0) / 1.2) ** 2),
                np.exp(-0.5 * ((yy - y_sheet1) / 1.2) ** 2),
            )
        ),
        0,
        255,
    ).astype(np.uint8)

    # Create two synthetic external .tifxyz directories (sheetwalk/HerculeX style: NO mask.tif, scale_factor only!):
    # - Mesh 0: displaced by +2.6 vox off y_sheet0, extends into air-halo ghost x=46..50, has a creased vertex!
    # - Mesh 1: sits on y_sheet1 EXCEPT a colliding bulge dipped down into y_sheet0 (collision!)
    h_g, w_g = 12, 22
    zs = np.linspace(3.0, 24.0, h_g)
    xs = np.linspace(4.0, 50.0, w_g)
    xg, zg = np.meshgrid(xs, zs)
    yg0_true = 24.0 + 1.5 * np.sin(2.0 * math.pi * xg / nx)
    yg1_true = 38.0 + 1.5 * np.sin(2.0 * math.pi * xg / nx)

    yg0_in = yg0_true + 2.4  # displaced 24 um off paper centerline!
    # Deliberate crease inducing f_smooth > 0
    xg0_in = xg.copy()
    xg0_in[5, 8] += 4.2
    yg0_in[5, 8] -= 2.5

    yg1_in = yg1_true.copy()
    # Deliberate shared-sheet collision bulge touching sheet 0!
    yg1_in[4:8, 6:10] = yg0_true[4:8, 6:10] + 1.0

    def _write_external_quirky(path: Path, xa: np.ndarray, ya: np.ndarray, za: np.ndarray) -> None:
        path.mkdir(parents=True, exist_ok=True)
        tifffile.imwrite(path / "x.tif", xa.astype(np.float32))
        tifffile.imwrite(path / "y.tif", ya.astype(np.float32))
        tifffile.imwrite(path / "z.tif", za.astype(np.float32))
        # No mask.tif + scale_factor only (tests external loader compatibility!)
        (path / "meta.json").write_text(json.dumps({"scale_factor": 0.5, "name": path.name}), encoding="utf-8")

    d0 = tmp_path / "ext_wrap_0"
    d1 = tmp_path / "ext_wrap_1"
    _write_external_quirky(d0, xg0_in, yg0_in, zg)
    _write_external_quirky(d1, xg, yg1_in, zg)

    # Verify quirky external loader normalizes cleanly
    m0_loaded = load_external_tifxyz(d0)
    assert m0_loaded.scale == (0.5, 0.5)
    assert int(m0_loaded.valid_mask().sum()) == h_g * w_g

    # Run universal stack refiner across BOTH colliding external meshes!
    rcfg = ExternalRefineConfig(
        voxel_um=10.0,
        corridor_max_frac=0.45,
        recto_snap_max_shift_um=38.0,
        enable_halo_deghost=True,
        halo_search_um=25.0,
        enable_collision_elimination=True,
        min_collision_gap_um=30.0,
        enable_arap=True,
        geometry_only=True,
        use_native=True,
    )
    out_stack = tmp_path / "refined_stack"
    st_res = refine_external_tifxyz_stack(
        [d0, d1],
        ct_vol,
        sp_source=sp_vol,
        out_dir=out_stack,
        cfg=rcfg,
    )
    assert st_res["n_wraps"] == 2
    assert st_res["total_collisions_before"] > 0, "Expected synthetic colliding meshes to have collisions before!"
    assert st_res["total_collisions_after"] == 0, f"Expected 0 collisions after refinement, got {st_res['total_collisions_after']}"
    assert st_res["total_f_smooth_after"] == 0, f"Expected f_smooth==0 after refinement, got {st_res['total_f_smooth_after']}"

    r0 = st_res["results"][0]
    assert r0.after_metrics["ct_paper_cov"] > r0.before_metrics["ct_paper_cov"], (
        f"Expected CT paper coverage improvement: {r0.before_metrics['ct_paper_cov']} -> {r0.after_metrics['ct_paper_cov']}"
    )
    assert r0.after_metrics["ct_mean"] > r0.before_metrics["ct_mean"]
    assert r0.diagnostics["halo_ghosts_removed"] > 0, "Expected air-halo ghost fringe to be de-ghosted!"
    assert float(np.min(r0.certificate)) >= 0.0 and float(np.max(r0.certificate)) <= 1.0
    assert r0.after_metrics["certificate_mean"] > 0.35

    # Verify exported files & VC3D round-trip
    out0 = out_stack / "ext_wrap_0"
    assert (out0 / "certificate.tif").is_file()
    assert (out0 / "refinement_report.json").is_file()
    rb0 = read_tifxyz(out0)
    assert np.array_equal(rb0.valid_mask(), r0.valid)
    nf0, nj0, _ = count_smooth_normal_flips(rb0.coords_xyz(), rb0.valid_mask(), sigma_cells=2.0)
    assert nf0 == 0 and nj0 == 0


# ---------------------------------------------------------------------------
# 6. Direct Tests of All 4 v5.0 Caveat Fixes in `isosurface.py`
# ---------------------------------------------------------------------------


def test_v5_caveat_fixes_recto_snap_smooth_normals_and_tear_gap_arap() -> None:
    # A. Caveat #4 (PHerc0191 sde_p95 = 1846.17): ARAP + tear-gap masking destroys extreme SDE outlier!
    h, w = 24, 28
    vv, uu = np.meshgrid(np.arange(h, dtype=np.float64) * 4.0, np.arange(w, dtype=np.float64) * 4.0, indexing="ij")
    pts = np.stack([uu, 2.0 * np.sin(uu / 15.0), vv], axis=-1)
    valid = np.ones((h, w), dtype=bool)
    # Inject a huge PHerc0191-like vertical tear/pinch seam across >5% of quads (collapsing edge -> SDE > 1000!)
    pts[2:22, 14, 0] = pts[2:22, 13, 0] + 0.05  # near-zero edge -> det -> 0 -> SDE explodes!
    pts[2:22, 15, 0] += 18.0  # torn stretch jump > 4x step!

    mesh_before = TifxyzMesh(
        x=pts[..., 0].astype(np.float32),
        y=pts[..., 1].astype(np.float32),
        z=pts[..., 2].astype(np.float32),
        mask=np.full((h, w), 255, dtype=np.uint8),
        meta={"scale": [0.25, 0.25]},
    )
    m_before = compute_isometric_metrics(mesh_before, voxel_um=10.0)
    assert m_before["sde_p95"] is not None and m_before["sde_p95"] > 40.0

    # Verify ARAP local-global energy is monotonically non-increasing (E_{t+1} <= E_t)
    uv, v_arap, comp_id, stretch, info = arap_flatten_mesh(pts, valid, tear_edge_max=7.5, max_arap_iters=16, use_native=False)
    hist = info["energy_history"]
    assert len(hist) >= 2
    for t in range(len(hist) - 1):
        assert hist[t + 1] <= hist[t] + 1e-6, f"ARAP energy increased at iter {t}: {hist[t]} -> {hist[t+1]}"
    assert info["n_torn_edges"] > 0

    pts_reg, v_reg, reg_info = arap_regularize_surface_grid(pts, valid, 4.0, 4.0, use_native=True)
    pts_reg, v_reg, nrm_reg, sm_info = enforce_smooth_normal_positivity(pts_reg, v_reg, 4.0, 4.0, sigma_cells=2.0)
    mesh_after = TifxyzMesh(
        x=np.where(v_reg, pts_reg[..., 0], -1.0).astype(np.float32),
        y=np.where(v_reg, pts_reg[..., 1], -1.0).astype(np.float32),
        z=np.where(v_reg, pts_reg[..., 2], -1.0).astype(np.float32),
        mask=np.where(v_reg, 255, 0).astype(np.uint8),
        meta={"scale": [0.25, 0.25]},
    )
    m_after = compute_isometric_metrics(mesh_after, voxel_um=10.0)
    assert m_after["sde_p95"] is not None and m_after["sde_p95"] < 5.5, f"Expected sde_p95 < 5.5 after ARAP+tear-mask, got {m_after['sde_p95']}"
    assert sm_info["f_smooth"] == 0 and sm_info["jacobian_flips"] == 0 and sm_info["long_edges"] == 0

    # B. Caveat #3 (Part B smooth-normal flips f=[1,4,21,0,0]): deliberate folded crease -> enforced f_smooth == 0!
    pts_fold = np.stack([uu, np.zeros_like(uu), vv], axis=-1)
    # Fold interior quad backward so compute_smooth_normals(sigma=2.0) sees flipped triangles!
    pts_fold[8, 10, 0] -= 7.5
    pts_fold[8, 10, 1] += 2.0
    nf_pre, _, _ = count_smooth_normal_flips(pts_fold, np.ones((h, w), dtype=bool), sigma_cells=2.0)
    assert nf_pre > 0, "Expected synthetic fold to have smooth-normal flips before enforcement"
    p_fix, v_fix, _, d_fix = enforce_smooth_normal_positivity(pts_fold, np.ones((h, w), dtype=bool), 4.0, 4.0, sigma_cells=2.0)
    nf_post, nj_post, _ = count_smooth_normal_flips(p_fix, v_fix, sigma_cells=2.0)
    assert nf_post == 0 and nj_post == 0 and d_fix["f_smooth"] == 0

    # C. Caveat #1 (Bounded sub-voxel CT bilayer recto-snap <= 0.45 * min_gap):
    nz, ny, nx = 24, 48, 48
    zz, yy, xx = np.meshgrid(
        np.arange(nz, dtype=np.float64), np.arange(ny, dtype=np.float64), np.arange(nx, dtype=np.float64), indexing="ij"
    )
    # Bilayer papyrus sheet centered at y = 22.0 with sharp circumferential fiber ripples on recto ply at y = 23.0
    y_true = 22.0
    recto_fibers = 25.0 * np.cos(2.0 * math.pi * zz / 4.0) * np.exp(-0.5 * ((yy - (y_true + 0.8)) / 0.9) ** 2)
    vol_bi = np.clip(
        np.rint(18.0 + 185.0 * np.exp(-0.5 * ((yy - y_true) / 1.5) ** 2) + recto_fibers),
        1,
        255,
    ).astype(np.float32)

    zs_g = np.linspace(3.0, 20.0, 10)
    xs_g = np.linspace(4.0, 42.0, 14)
    xg, zg = np.meshgrid(xs_g, zs_g)
    pts_init = np.stack([xg, np.full_like(xg, y_true - 2.6), zg], axis=-1)  # 2.6 vox (26 um) off sheet!
    min_gap = np.full(xg.shape, 8.0, dtype=np.float64)  # 0.45 * 8.0 = 3.6 vox corridor limit

    p_sn, d_sn, info_sn = bounded_recto_snap(
        pts_init, vol_bi, valid=np.ones(xg.shape, dtype=bool), min_gap_vox=min_gap,
        corridor_frac=0.45, delta_max_vox=5.0, smooth_normal_sigma=2.0, use_native=True,
    )
    assert info_sn["flips_after"] == 0
    assert info_sn["max_corridor_ratio"] <= 0.45 + 1e-5
    err_before = float(np.median(np.abs(pts_init[..., 1] - y_true)))
    err_after = float(np.median(np.abs(p_sn[..., 1] - y_true)))
    assert err_after < 1.2 and err_after < 0.5 * err_before, f"Expected sub-voxel snap: {err_before:.2f} -> {err_after:.2f} vox"


# ---------------------------------------------------------------------------
# 7. Fail-Closed Reserved-Region Guard & Zero `shared` Imports
# ---------------------------------------------------------------------------


def test_fail_closed_reserved_region_guard_and_zero_shared_imports(tmp_path: Path) -> None:
    class _ZeroReadClient:
        def __init__(self, z_l0: int = 15013) -> None:
            self.z_l0 = z_l0
            self.reads = 0

        def available_levels(self):
            return ["0", "1", "2"]

        def level_info(self, lvl: int | str = 0):
            s = 1 << int(lvl)
            return SimpleNamespace(
                shape=(self.z_l0 // s, 512 // s, 512 // s),
                chunks=(64, 64, 64),
                inner_chunks=None,
                sharded=False,
                dtype=np.dtype(np.uint8),
            )

        def read_3d_box(self, *args, **kwargs):
            self.reads += 1
            raise AssertionError("MUST NEVER read a single CT chunk on a forbidden reserved call!")

    c = _ZeroReadClient(z_l0=15013)

    # 1. Non-geometry/ink call (`geometry_only=False`) overlapping PHerc0358 Dec 23 reserved z >= 9802 MUST fail closed!
    with pytest.raises(ReservedRegionError):
        unwrap_whole_scroll(
            c,
            scroll="PHerc0358",
            volume_id="20261223203033",
            cfg=WholeScrollConfig(geometry_only=False),
            crop_lo_xyz=[64, 64, 8000],
            crop_hi_xyz=[192, 192, 11000],
            level=0,
        )

    # 2. Passing an ink_source on reserved region MUST fail closed even if geometry_only=True!
    with pytest.raises(ReservedRegionError):
        unwrap_whole_scroll(
            c,
            scroll="PHerc0358",
            volume_id="20261223203033",
            cfg=WholeScrollConfig(geometry_only=True),
            crop_lo_xyz=[64, 64, 9900],
            crop_hi_xyz=[192, 192, 10200],
            ink_source=object(),
            level=0,
        )

    # 3. enforce_non_reserved=True on reserved region MUST fail closed!
    with pytest.raises(ReservedRegionError):
        unwrap_whole_scroll(
            c,
            scroll="PHerc0358",
            volume_id="20261223203033",
            cfg=WholeScrollConfig(geometry_only=True, enforce_non_reserved=True),
            crop_lo_xyz=[64, 64, 9850],
            crop_hi_xyz=[192, 192, 10200],
            level=0,
        )

    # 4. External refiner non-geometry/ink call overlapping reserved region MUST fail closed!
    m_res = TifxyzMesh(
        x=np.full((4, 4), 100.0, dtype=np.float32),
        y=np.full((4, 4), 100.0, dtype=np.float32),
        z=np.full((4, 4), 11000.0, dtype=np.float32),
        mask=np.full((4, 4), 255, dtype=np.uint8),
        meta={"scale": [0.2, 0.2]},
    )
    with pytest.raises(ReservedRegionError):
        refine_external_tifxyz(
            m_res,
            c,
            cfg=ExternalRefineConfig(geometry_only=False),
            scroll="PHerc0358",
            volume_id="20261223203033",
        )

    assert c.reads == 0, f"Expected ZERO CT reads on forbidden calls, got {c.reads}"

    # 5. AST check: ZERO `shared` imports across all v6 owned files!
    checked_files = [
        TRACK_ROOT / "recto_snap" / "whole_scroll.py",
        TRACK_ROOT / "recto_snap" / "external_refiner.py",
        TRACK_ROOT / "recto_snap" / "isosurface.py",
        Path(__file__),
    ]
    for path in checked_files:
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert alias.name != "shared" and not alias.name.startswith("shared."), f"Forbidden shared import in {path}"
            elif isinstance(node, ast.ImportFrom):
                mod = node.module or ""
                assert mod != "shared" and not mod.startswith("shared."), f"Forbidden shared import in {path}: from {mod}"

    # 6. Isolated import smoke test from /tmp
    env = dict(os.environ)
    env["PYTHONPATH"] = str(TRACK_ROOT)
    code = r"""
import sys
import recto_snap.whole_scroll as ws
import recto_snap.external_refiner as er
import recto_snap.isosurface as iso
assert "shared" not in sys.modules
assert len(ws.SCROLL_CATALOG) == 46
assert hasattr(er, "refine_external_tifxyz")
assert hasattr(iso, "arap_flatten_mesh") and hasattr(iso, "bounded_recto_snap")
print("V6_WHOLE_SCROLL_ISOLATED_OK")
"""
    proc = subprocess.run([sys.executable, "-c", code], cwd="/tmp", env=env, capture_output=True, text=True)
    assert proc.returncode == 0, f"stdout={proc.stdout}\nstderr={proc.stderr}"
    assert "V6_WHOLE_SCROLL_ISOLATED_OK" in proc.stdout


# ---------------------------------------------------------------------------
# 8. Round-1 Red-Team Regression Tests (All 5 Defects from #344)
# ---------------------------------------------------------------------------


def _make_clean_archimedean_spiral_vol(
    shape_zyx: tuple[int, int, int] = (12, 112, 112),
    *,
    n_wraps: int = 3,
    r0: float = 14.0,
    pitch: float = 10.0,
) -> tuple[np.ndarray, np.ndarray, tuple[float, float], np.ndarray]:
    """Exact noise-free Archimedean spiral r(k, th) = r0 + pitch * (k + th / (2*pi)), th in [0, 2*pi)."""
    nz, ny, nx = shape_zyx
    cx, cy = 0.5 * (nx - 1), 0.5 * (ny - 1)
    yy, xx = np.meshgrid(np.arange(ny, dtype=np.float64), np.arange(nx, dtype=np.float64), indexing="ij")
    rr = np.hypot(xx - cx, yy - cy)
    th = np.mod(np.arctan2(yy - cy, xx - cx), 2.0 * math.pi)
    ct_2d = np.full((ny, nx), 18.0, dtype=np.float64)
    sp_2d = np.zeros((ny, nx), dtype=np.float64)
    for k in range(n_wraps):
        rk = r0 + pitch * (float(k) + th / (2.0 * math.pi))
        ct_2d = np.maximum(ct_2d, 18.0 + 195.0 * np.exp(-0.5 * ((rr - rk) / 1.35) ** 2))
        sp_2d = np.maximum(sp_2d, 0.95 * np.exp(-0.5 * ((rr - rk) / 1.15) ** 2))
    ct_u8 = np.broadcast_to(np.clip(np.rint(ct_2d), 1, 255).astype(np.uint8)[None, :, :], (nz, ny, nx)).copy()
    sp_u8 = np.broadcast_to(np.clip(np.rint(255.0 * sp_2d), 0, 255).astype(np.uint8)[None, :, :], (nz, ny, nx)).copy()
    umb = np.column_stack([np.full(nz, cx), np.full(nz, cy), np.arange(nz, dtype=np.float64)])
    return ct_u8, sp_u8, (cx, cy), umb


def test_r1_defect1_k14_radial_pos_unit_parity_and_half_voxel_step() -> None:
    """Defect #1: Native K14 must map sample indices onto `radial_pos` units matching fallback."""
    n_rays, k_len = 16, 120
    r_vals = 20.0 + 0.5 * np.arange(k_len, dtype=np.float32)  # [20.0, 79.5]
    true_rs = [30.0, 45.0, 60.0]  # sample indices [20, 50, 80]
    ct_1d = np.full(k_len, 18.0, dtype=np.float32)
    sp_1d = np.zeros(k_len, dtype=np.float32)
    for c in true_rs:
        ct_1d += 190.0 * np.exp(-0.5 * ((r_vals - c) / 1.1) ** 2)
        sp_1d += 0.95 * np.exp(-0.5 * ((r_vals - c) / 1.0) ** 2)

    ct_rays = np.tile(ct_1d[None, :], (n_rays, 1))
    sp_rays = np.tile(np.clip(sp_1d, 0.0, 1.0)[None, :], (n_rays, 1))
    rpos = np.tile(r_vals[None, :], (n_rays, 1))

    r_nat = dual_witness_ray_crests(ct_rays, sp_rays=sp_rays, radial_pos=rpos, ds_vox=0.5, n_belts=4, min_sep_samples=8, use_native=True)
    r_fb = dual_witness_ray_crests(ct_rays, sp_rays=sp_rays, radial_pos=rpos, ds_vox=0.5, n_belts=4, min_sep_samples=8, use_native=False)

    assert int(r_nat[0][0]) == 3 and int(r_fb[0][0]) == 3
    p_nat = r_nat[1][0, :3]
    p_fb = r_fb[1][0, :3]
    assert np.allclose(p_nat, true_rs, atol=0.5), f"Native crest_pos not in radial_pos units: {p_nat}"
    assert np.allclose(p_nat, p_fb, atol=0.5), f"Native vs fallback mismatch: nat={p_nat} fb={p_fb}"

    # End-to-end unwrap_whole_scroll with radial_step_vox=0.5 on 3-wrap spiral (mean_r ~ [19, 29, 39])
    ct_vol, sp_vol, (cx, cy), umb = _make_clean_archimedean_spiral_vol(
        shape_zyx=(12, 112, 112), n_wraps=3, r0=14.0, pitch=10.0
    )
    wcfg = WholeScrollConfig(
        voxel_um=10.0,
        step_u_um=30.0,
        step_v_um=20.0,
        slab_z_voxels=12,
        n_angles=48,
        radial_step_vox=0.5,
        min_wrap_pitch_um=80.0,
        mc_recounts=3,
        use_native=True,
    )
    res = unwrap_whole_scroll(ct_vol, sp_source=sp_vol, umbilicus_xyz=umb, cfg=wcfg)
    assert len(res.windings) == 3, f"Expected 3 wraps at radial_step_vox=0.5, got {len(res.windings)}"
    mean_rs = sorted(
        float(np.mean(np.hypot(w.points_xyz[w.valid, 0] - cx, w.points_xyz[w.valid, 1] - cy)))
        for w in res.windings
    )
    for got_r, exp_r in zip(mean_rs, [19.0, 29.0, 39.0]):
        assert abs(got_r - exp_r) < 2.5, f"Expected mean_r ~ {exp_r}, got {mean_rs}"


def test_r1_defect2_archimedean_spiral_unbroken_360_wraps() -> None:
    """Defect #2: No double-subtraction of ang_corr; 3-wrap Archimedean spiral recovers 3 unbroken 360-deg wraps."""
    ct_vol, sp_vol, (cx, cy), umb = _make_clean_archimedean_spiral_vol(
        shape_zyx=(12, 112, 112), n_wraps=3, r0=14.0, pitch=10.0
    )
    for use_nat in (True, False):
        wcfg = WholeScrollConfig(
            voxel_um=10.0,
            step_u_um=25.0,
            step_v_um=20.0,
            slab_z_voxels=12,
            n_angles=48,
            radial_step_vox=1.0,
            min_wrap_pitch_um=80.0,
            mc_recounts=3,
            use_native=use_nat,
        )
        res = unwrap_whole_scroll(ct_vol, sp_source=sp_vol, umbilicus_xyz=umb, cfg=wcfg)
        assert len(res.windings) == 3, f"use_native={use_nat}: expected exactly 3 unbroken wraps, got {len(res.windings)}"
        assert res.diagnostics["collision_rate"] == 0.0
        for w in res.windings:
            # Every wrap must cover nearly full 360-deg azimuth (at least 85% of columns valid on mid-row!)
            mid_r = w.valid.shape[0] // 2
            col_frac = float(np.mean(w.valid[mid_r]))
            assert col_frac >= 0.85, f"use_native={use_nat} w={w.winding_index}: fragmented wrap col_frac={col_frac:.2f}"
            # Radius along grid column parametrization must progress monotonically by ~pitch (NO radius reversal!)
            pts_row = w.points_xyz[mid_r, w.valid[mid_r]]
            rad_row = np.hypot(pts_row[:, 0] - cx, pts_row[:, 1] - cy)
            # Outward normal orientation may reverse column order [2*pi -> 0]; orient inner -> outer for check
            r_mono = rad_row[::-1] if rad_row[0] > rad_row[-1] else rad_row
            assert float(r_mono[-1] - r_mono[0]) > 6.5, f"Expected +pitch radial progression, got {r_mono[0]:.2f}->{r_mono[-1]:.2f}"
            assert float(np.mean(np.diff(r_mono) >= -0.35)) >= 0.90, f"Radius reversed along wrap: {r_mono.round(2)}"


def test_r1_defect3_surface_m7_l2_zarr_level_resolution() -> None:
    """Defect #3: L2-native surface-m7-L2 Zarrs (PHercParis4, PHerc0332, etc.) resolve cleanly without KeyError or 4x mismatch."""
    ct_l2, sp_l2, _, umb_l2 = _make_clean_archimedean_spiral_vol(
        shape_zyx=(12, 110, 110), n_wraps=3, r0=14.0, pitch=10.0
    )

    class _MockPyramidZarr:
        def __init__(self, arrays_by_lvl: dict[int, np.ndarray], name: str) -> None:
            self.arrays = arrays_by_lvl
            self.name = name
            self.levels_read: list[int] = []

        def available_levels(self) -> list[str]:
            return [str(k) for k in sorted(self.arrays.keys())]

        def level_info(self, lvl: int | str = 0):
            li = int(lvl)
            if li not in self.arrays:
                raise KeyError(f"{self.name} has no level {li}, only {sorted(self.arrays.keys())}")
            sh = self.arrays[li].shape
            return SimpleNamespace(shape=sh, chunks=(16, 32, 32), inner_chunks=None, sharded=False, dtype=self.arrays[li].dtype)

        def read_3d_box(self, z0: int, z1: int, y0: int, y1: int, x0: int, x1: int, *, level: int | str = 0):
            li = int(level)
            if li not in self.arrays:
                raise KeyError(f"{self.name} has no level {li}, only {sorted(self.arrays.keys())}")
            self.levels_read.append(li)
            return self.arrays[li][z0:z1, y0:y1, x0:x1].copy()

    # CT has levels 0, 1, 2 (shape at L2 = (12, 110, 110))
    ct_l1 = np.repeat(np.repeat(np.repeat(ct_l2, 2, axis=0), 2, axis=1), 2, axis=2)
    ct_zarr = _MockPyramidZarr(
        {
            0: np.zeros((48, 440, 440), dtype=np.uint8),
            1: ct_l1,
            2: ct_l2,
        },
        name="ct_paris4",
    )
    # Case A: m7-L2 has ONLY level 0 (exact match to CT L2!)
    m7_l2_only0 = _MockPyramidZarr({0: sp_l2}, name="m7_L2")
    wcfg = WholeScrollConfig(
        voxel_um=31.64,
        step_u_um=90.0,
        step_v_um=63.28,
        slab_z_voxels=12,
        n_angles=40,
        radial_step_vox=1.0,
        min_wrap_pitch_um=220.0,
        mc_recounts=3,
        use_native=True,
    )
    res_l2 = unwrap_whole_scroll(
        ct_zarr, sp_source=m7_l2_only0, scroll="PHercParis4", level=2, umbilicus_xyz=umb_l2, cfg=wcfg
    )
    assert res_l2.mode == "ct_plus_m7" and len(res_l2.windings) == 3
    assert set(m7_l2_only0.levels_read) == {0}

    # Case B: m7-L2 ALSO has deeper levels {0, 1, 2} -> MUST pick level 0 (shape match), NOT 4x wrong level 2!
    m7_l2_pyr = _MockPyramidZarr(
        {0: sp_l2, 1: sp_l2[::2, ::2, ::2], 2: sp_l2[::4, ::4, ::4]}, name="m7_L2_pyr"
    )
    res_pyr = unwrap_whole_scroll(
        ct_zarr, sp_source=m7_l2_pyr, scroll="PHercParis4", level=2, umbilicus_xyz=umb_l2, cfg=wcfg
    )
    assert len(res_pyr.windings) == 3
    assert set(m7_l2_pyr.levels_read) == {0}, f"Expected m7_L2 level 0 (1:1 shape match), read {set(m7_l2_pyr.levels_read)}"

    # Case C: CT at level 1 (finer than m7-L2 level 0) -> resamples m7-L2 cleanly onto CT L1!
    m7_l2_up = _MockPyramidZarr({0: sp_l2}, name="m7_L2_up")
    umb_l1 = np.column_stack([umb_l2[:, 0] * 2.0, umb_l2[:, 1] * 2.0, umb_l2[:, 2] * 2.0])
    wcfg_l1 = WholeScrollConfig(
        voxel_um=15.82,
        step_u_um=90.0,
        step_v_um=63.28,
        slab_z_voxels=16,
        n_angles=36,
        radial_step_vox=1.5,
        min_wrap_pitch_um=220.0,
        mc_recounts=2,
        use_native=True,
    )
    res_l1 = unwrap_whole_scroll(
        ct_zarr,
        sp_source=m7_l2_up,
        scroll="PHercParis4",
        level=1,
        crop_lo_xyz=[0, 0, 4],
        crop_hi_xyz=[220, 220, 16],
        umbilicus_xyz=umb_l1,
        cfg=wcfg_l1,
    )
    assert res_l1.mode == "ct_plus_m7" and len(res_l1.windings) >= 2
    assert set(m7_l2_up.levels_read) == {0}


def test_r1_defect4_bounded_recto_snap_numpy_fallback_3d_ball_corridor() -> None:
    """Defect #4: NumPy fallback `bounded_recto_snap` must clamp full 3D displacement <= 0.45*min_gap."""
    nz, ny, nx = 28, 48, 48
    zz, yy, xx = np.meshgrid(
        np.arange(nz, dtype=np.float64), np.arange(ny, dtype=np.float64), np.arange(nx, dtype=np.float64), indexing="ij"
    )
    vol = np.clip(18.0 + 195.0 * np.exp(-0.5 * ((yy - 24.0) / 1.4) ** 2), 1, 255).astype(np.float32)

    h, w = 18, 18
    xs = np.linspace(4.0, 42.0, w)
    zs = np.linspace(3.0, 24.0, h)
    xg, zg = np.meshgrid(xs, zs)
    yg = np.full_like(xg, 22.8)
    # Inject a strong interior crease that triggers tangent relaxation
    xg_c = xg.copy()
    yg_c = yg.copy()
    xg_c[8, 9] -= 4.5
    yg_c[8, 9] += 2.2
    pts_in = np.stack([xg_c, yg_c, zg], axis=-1).astype(np.float32)
    valid = np.ones((h, w), dtype=bool)
    min_gap = np.full((h, w), 4.0, dtype=np.float32)

    for use_nat in (False, True):
        p_sn, d_sn, info = bounded_recto_snap(
            pts_in,
            vol,
            valid=valid,
            min_gap_vox=min_gap,
            corridor_frac=0.45,
            delta_max_vox=6.0,
            smooth_normal_sigma=2.0,
            smooth_iters=32,
            allow_tangent_relax=True,
            use_native=use_nat,
        )
        true_3d_ratio = float(
            np.max(np.linalg.norm(p_sn.astype(np.float64) - pts_in.astype(np.float64), axis=-1)[valid] / min_gap[valid])
        )
        assert true_3d_ratio <= 0.45 + 1e-6, f"use_native={use_nat}: 3D corridor violated ({true_3d_ratio:.6f} > 0.45)"
        assert abs(float(info["max_corridor_ratio"]) - true_3d_ratio) < 1e-5, (
            f"use_native={use_nat}: reported {info['max_corridor_ratio']} != true 3D ratio {true_3d_ratio}"
        )


def test_r1_defect5_external_stack_no_leaked_out_dir_on_reserved_refusal(tmp_path: Path) -> None:
    """Defect #5: `refine_external_tifxyz_stack` must NEVER create `out_dir` or read CT on reserved refusal."""
    class _ZeroReadGPClient:
        def __init__(self, z_l0: int = 16000) -> None:
            self.z_l0 = z_l0
            self.reads = 0

        def available_levels(self):
            return ["0", "1", "2"]

        def level_info(self, lvl: int | str = 0):
            s = 1 << int(lvl)
            return SimpleNamespace(shape=(self.z_l0 // s, 512 // s, 512 // s), chunks=(64, 64, 64), inner_chunks=None, sharded=False, dtype=np.dtype(np.uint8))

        def read_3d_box(self, *args, **kwargs):
            self.reads += 1
            raise AssertionError("MUST NEVER read a single CT chunk on forbidden reserved call!")

    ct_gp = _ZeroReadGPClient(z_l0=20840)  # PHerc0125 orig_z_shape=20840, reserved >= 13893 (at L2: >= 3474)
    m_res = TifxyzMesh(
        x=np.full((4, 4), 100.0, dtype=np.float32),
        y=np.full((4, 4), 100.0, dtype=np.float32),
        z=np.full((4, 4), 4000.0, dtype=np.float32),  # L2 z=4000 -> L0 z=16000 >= 13893 (RESERVED!)
        mask=np.full((4, 4), 255, dtype=np.uint8),
        meta={"scale": [0.2, 0.2]},
    )
    bad_out = tmp_path / "must_not_exist_out_dir"
    with pytest.raises(ReservedRegionError):
        refine_external_tifxyz_stack(
            [m_res],
            ct_gp,
            out_dir=bad_out,
            level=2,
            scroll="PHerc0125",
            volume_id="20250821151825",
            cfg=ExternalRefineConfig(geometry_only=False),
        )
    assert ct_gp.reads == 0, f"Expected 0 CT reads, got {ct_gp.reads}"
    assert not bad_out.exists(), f"Leaked empty out_dir on reserved refusal: {bad_out}"


def test_strided_z_and_residual_banded_k12_scaling() -> None:
    """Verify strided-Z ray extraction + residual-banded Ishikawa (`n_labels > 2B+1`) runs fast with exact wraps."""
    ct_vol, sp_vol, (cx, cy), umb = _make_clean_archimedean_spiral_vol(
        shape_zyx=(24, 112, 112), n_wraps=3, r0=14.0, pitch=10.0
    )
    # Force residual banding (`label_band_half_width=2` -> l_band=5 <= n_labels) AND strided Z (`z_ray_stride=4`)
    wcfg = WholeScrollConfig(
        voxel_um=10.0,
        step_u_um=25.0,
        step_v_um=40.0,
        slab_z_voxels=24,
        n_angles=48,
        radial_step_vox=1.0,
        min_wrap_pitch_um=80.0,
        z_ray_stride=4,
        label_band_half_width=2,
        mc_recounts=3,
        use_native=True,
    )
    res = unwrap_whole_scroll(ct_vol, sp_source=sp_vol, umbilicus_xyz=umb, cfg=wcfg)
    assert len(res.windings) == 3, f"Expected 3 wraps under strided-Z + banded K12, got {len(res.windings)}"
    assert res.diagnostics["total_crossings"] == 0
    assert res.diagnostics["collision_rate"] == 0.0
    assert res.diagnostics["total_f_smooth"] == 0
    if res.diagnostics["min_sep_um"] is not None:
        assert res.diagnostics["min_sep_um"] > 0.0


def test_m7_manifold_crushed_oval_and_s_fold_unwrapping() -> None:
    """Verify m7-manifold engine unwraps a severely crushed elliptical 3-wrap scroll (aspect 2.2:1)
    where polar ray-casting breaks, achieving >=95% m7 lock, 0% collisions, x=0, and f_smooth=0."""
    nz, ny, nx = 14, 144, 144
    cx, cy = 72.0, 72.0
    yy, xx = np.meshgrid(np.arange(ny, dtype=np.float64), np.arange(nx, dtype=np.float64), indexing="ij")
    # Crushed oval: x stretched by 1.35, y compressed by 0.62 -> aspect ratio ~2.18:1!
    dx = (xx - cx) / 1.35
    dy = (yy - cy) / 0.62
    r_ell = np.hypot(dx, dy)
    th_ell = np.arctan2(dy, dx)
    th_pos = np.where(th_ell < 0.0, th_ell + 2.0 * np.pi, th_ell)

    r0, pitch = 14.0, 12.0
    ct_2d = np.full((ny, nx), 22.0, dtype=np.float32)
    sp_2d = np.zeros((ny, nx), dtype=np.float32)
    for k in range(3):
        r_k = r0 + pitch * (k + th_pos / (2.0 * np.pi))
        # Physical Euclidean distance approximation to the crushed ellipse
        scale_n = np.hypot(np.cos(th_pos) / 1.35, np.sin(th_pos) / 0.62)
        d_phys = np.abs(r_ell - r_k) / np.maximum(scale_n, 1e-3)
        ct_2d += (185.0 * np.exp(-0.5 * (d_phys / 1.15) ** 2)).astype(np.float32)
        sp_2d = np.maximum(sp_2d, (np.exp(-0.5 * (d_phys / 0.95) ** 2)).astype(np.float32))
    ct_vol = np.broadcast_to(np.clip(ct_2d, 1, 255).astype(np.uint8)[None, :, :], (nz, ny, nx)).copy()
    sp_vol = np.broadcast_to(np.where(sp_2d > 0.35, 255, 0).astype(np.uint8)[None, :, :], (nz, ny, nx)).copy()
    umb = np.array([[cx, cy, 0.0], [cx, cy, float(nz - 1)]], dtype=np.float64)

    wcfg = WholeScrollConfig(
        voxel_um=10.0,
        step_u_um=25.0,
        step_v_um=20.0,
        slab_z_voxels=nz,
        min_wrap_pitch_um=70.0,
        mc_recounts=3,
        use_native=True,
    )
    res = unwrap_whole_scroll(ct_vol, sp_source=sp_vol, umbilicus_xyz=umb, cfg=wcfg)
    assert res.diagnostics["engine"] == "m7_manifold"
    assert len(res.windings) == 3, f"Expected 3 crushed-oval wraps, got {len(res.windings)}"
    assert res.diagnostics["chirality"] == 1
    assert res.diagnostics["total_crossings"] == 0
    assert res.diagnostics["collision_rate"] == 0.0
    assert res.diagnostics["total_f_smooth"] == 0

    # Verify >= 95% of surface vertices lie within <= 3 vox of ground-truth m7 > 128
    from scipy.ndimage import distance_transform_edt
    edt = distance_transform_edt(sp_vol[0] <= 128)
    dists = []
    for w in res.windings:
        pts = w.points_xyz[w.valid]
        yi = np.clip(np.rint(pts[:, 1]).astype(int), 0, ny - 1)
        xi = np.clip(np.rint(pts[:, 0]).astype(int), 0, nx - 1)
        dists.append(edt[yi, xi])
    all_d = np.concatenate(dists)
    assert float((all_d <= 3.0).mean()) >= 0.95, f"m7<=3 lock too low on crushed oval: {float((all_d <= 3.0).mean()):.3f}"


def test_honest_across_normal_collision_audit_catches_overlaps() -> None:
    """Verify `_measure_across_normal_collision_rate` reports 0.0 on disjoint sheets and >0.5 on colliding sheets."""
    from recto_snap.whole_scroll import WindingSurface, _measure_across_normal_collision_rate

    def _mk_sheet(idx: int, y_val: float) -> WindingSurface:
        xs = np.linspace(10.0, 50.0, 12)
        zs = np.linspace(0.0, 20.0, 6)
        xg, zg = np.meshgrid(xs, zs)
        pts = np.stack([xg, np.full_like(xg, y_val), zg], axis=-1)
        val = np.ones((6, 12), dtype=bool)
        nrm = np.zeros_like(pts)
        nrm[..., 1] = 1.0
        return WindingSurface(
            winding_index=idx, name=f"w{idx:03d}", mesh_uuid=f"u{idx}",
            points_xyz=pts, valid=val, normals=nrm,
            confidence=np.ones((6, 12), dtype=np.float32),
            certificate=np.ones((6, 12), dtype=np.float32),
            step_u_vox=3.5, step_v_vox=4.0, voxel_um=10.0, area_cm2=0.01,
        )

    # Disjoint sheets 10 vox apart -> 0.0 collision rate
    r_ok = _measure_across_normal_collision_rate([_mk_sheet(0, 20.0), _mk_sheet(1, 30.0)], thick_vox=4.0)
    assert r_ok == 0.0, f"Expected 0.0 collision on 10-vox separated sheets, got {r_ok}"
    # Colliding sheets 1.5 vox apart (< 4.0 vox) -> 1.0 collision rate!
    r_bad = _measure_across_normal_collision_rate([_mk_sheet(0, 20.0), _mk_sheet(1, 21.5)], thick_vox=4.0)
    assert r_bad > 0.95, f"Expected >0.95 collision on 1.5-vox overlapping sheets, got {r_bad}"


def test_banded_directed_hinge_k12_native_vs_scipy_parity() -> None:
    """Verify banded asymmetric directed-hinge K12 (`directed=True`, `label_lo/label_hi`)
    achieves exact label parity between C99 native K12 and SciPy fallback."""
    n_nodes, n_labels = 8, 10
    # Chain 0-1-2-3 on wrap ~2 and 4-5-6-7 on wrap ~3, with a fused pinch (1<->5, w_same=2.0)
    # overridden by strong asymmetric normal-ray lower bounds (u->v, w_lo=32.0, off=+1; v->u, w_hi=4.5, off=-1)
    du, dv, dw, do = [], [], [], []
    for chain in ((0, 1, 2, 3), (4, 5, 6, 7)):
        for a, b in zip(chain[:-1], chain[1:]):
            du += [a, b]; dv += [b, a]; dw += [10.0, 10.0]; do += [0, 0]
    # Fused pinch edge between node 1 and node 5
    du += [1, 5]; dv += [5, 1]; dw += [2.0, 2.0]; do += [0, 0]
    # Asymmetric directed normal-ray edges: l[v] >= l[u] + 1 strongly (32.0), l[v] <= l[u] + 1 softly (4.5)
    for u, v in ((0, 4), (1, 5), (2, 6), (3, 7)):
        du += [u, v]; dv += [v, u]; dw += [32.0, 4.5]; do += [1, -1]

    ord_e = np.argsort(du, kind="mergesort")
    eu_s = np.asarray(du, dtype=np.int32)[ord_e]
    ev_s = np.asarray(dv, dtype=np.int32)[ord_e]
    ew_s = np.asarray(dw, dtype=np.float32)[ord_e]
    eo_s = np.asarray(do, dtype=np.int32)[ord_e]
    row_ptr = np.concatenate(([0], np.cumsum(np.bincount(eu_s, minlength=n_nodes)))).astype(np.int32)

    prior = np.array([2.0, 2.1, 2.0, 2.0, 3.1, 2.9, 3.0, 3.0], dtype=np.float32)
    unary = 0.25 * np.abs(np.arange(n_labels, dtype=np.float32)[None, :] - prior[:, None])
    lo = np.array([2, 0, 0, 0, 1, 1, 1, 1], dtype=np.int32)
    hi = np.array([2, 6, 6, 6, 7, 7, 7, 7], dtype=np.int32)  # node 0 anchored at label 2

    lbl_nat, conf_nat, e_nat = mincut_winding_graph(
        n_nodes, n_labels, row_ptr, ev_s, ew_s, edge_offset=eo_s, unary_cost=unary,
        directed=True, n_recounts=3, seed=42, label_lo=lo, label_hi=hi, use_native=True,
    )
    lbl_fb, conf_fb, e_fb = mincut_winding_graph(
        n_nodes, n_labels, row_ptr, ev_s, ew_s, edge_offset=eo_s, unary_cost=unary,
        directed=True, n_recounts=3, seed=42, label_lo=lo, label_hi=hi, use_native=False,
    )
    expected = np.array([2, 2, 2, 2, 3, 3, 3, 3], dtype=np.int32)
    assert np.array_equal(lbl_nat, expected), f"Native K12 directed hinge wrong: {lbl_nat}"
    assert np.array_equal(lbl_fb, expected), f"Fallback K12 directed hinge wrong: {lbl_fb}"
    assert abs(e_nat - e_fb) < 1e-3, f"Energy mismatch: nat={e_nat} fb={e_fb}"
    assert conf_nat.shape == (n_nodes,) and conf_fb.shape == (n_nodes,)


def test_r1c_defect1_single_slice_slab_and_large_z_stride_no_crash() -> None:
    """Round-1c Defect #1: Single-slice slab (`nz == 1`) and `z_ray_stride >= nz_tot` must never crash
    in either `m7_manifold` or CT-only engines (both explicit and auto-estimated umbilicus)."""
    ct_vol, sp_vol, _, umb = _make_clean_archimedean_spiral_vol(shape_zyx=(6, 96, 96), n_wraps=2, r0=14.0, pitch=10.0)

    # 1. Genuine single-slice slab (`nz == 1`) in m7_manifold (explicit & auto umbilicus) and CT-only
    cfg_1 = WholeScrollConfig(voxel_um=10.0, step_u_um=25.0, step_v_um=20.0, slab_z_voxels=4, mc_recounts=2)
    for sp_in, umb_in, mode_exp in (
        (sp_vol[:1], umb[:1], "ct_plus_m7"),
        (sp_vol[:1], None, "ct_plus_m7"),
        (None, umb[:1], "ct_only"),
        (None, None, "ct_only"),
    ):
        res = unwrap_whole_scroll(ct_vol[:1], sp_source=sp_in, umbilicus_xyz=umb_in, cfg=cfg_1)
        assert res.mode == mode_exp
        assert res.windings == []
        assert res.diagnostics["total_crossings"] == 0
        assert res.diagnostics["total_f_smooth"] == 0
        assert res.diagnostics["collision_rate"] == 0.0

    # 2. Multi-slice volume (`nz == 6`) with `z_ray_stride >= nz_tot` must preserve >= 2 Z slices and never crash
    cfg_big_stride = WholeScrollConfig(
        voxel_um=10.0, step_u_um=25.0, step_v_um=20.0, slab_z_voxels=6, z_ray_stride=16, mc_recounts=2
    )
    res_m7 = unwrap_whole_scroll(ct_vol, sp_source=sp_vol, umbilicus_xyz=umb, cfg=cfg_big_stride)
    assert len(res_m7.windings) == 2
    assert res_m7.diagnostics["total_f_smooth"] == 0
    assert res_m7.diagnostics["total_crossings"] == 0
    res_ct = unwrap_whole_scroll(ct_vol, sp_source=None, umbilicus_xyz=umb, cfg=cfg_big_stride)
    assert res_ct.diagnostics["total_f_smooth"] == 0
    assert res_ct.diagnostics["total_crossings"] == 0


def test_r1c_defect2_mincut_scipy_fallback_banding_pins_and_large_offset_parity() -> None:
    """Round-1c Defect #2: `mincut_winding_graph(..., use_native=False)` must match C99 K12 exactly when:
    (a) `l_band == l_cnt` (full-width band with individual pinned nodes),
    (b) `l_cnt == 2` with pins, and
    (c) `|o_band| >= l_band` (disjoint bands linked by strong pairwise edges)."""
    # Case (a): N=4, L=6, l_band == L == 6, node 1 pinned at 3
    rp_a = np.array([0, 1, 2, 3, 3], dtype=np.int32)
    ci_a = np.array([1, 2, 3], dtype=np.int32)
    ew_a = np.array([5.0, 5.0, 5.0], dtype=np.float32)
    eo_a = np.zeros(3, dtype=np.int32)
    uc_a = np.zeros((4, 6), dtype=np.float32)
    uc_a[:, 0] = -10.0
    lo_a = np.array([0, 3, 0, 0], dtype=np.int32)
    hi_a = np.array([5, 3, 5, 5], dtype=np.int32)
    ln_a, _, en_a = mincut_winding_graph(4, 6, rp_a, ci_a, ew_a, edge_offset=eo_a, unary_cost=uc_a, directed=True, label_lo=lo_a, label_hi=hi_a, use_native=True)
    lf_a, _, ef_a = mincut_winding_graph(4, 6, rp_a, ci_a, ew_a, edge_offset=eo_a, unary_cost=uc_a, directed=True, label_lo=lo_a, label_hi=hi_a, use_native=False)
    assert np.array_equal(ln_a, np.array([0, 3, 0, 0], dtype=np.int32))
    assert np.array_equal(lf_a, ln_a), f"Case (a) mismatch: fb={lf_a} nat={ln_a}"
    assert abs(ef_a - en_a) < 1e-4, f"Case (a) energy mismatch: fb={ef_a} nat={en_a}"

    # Case (b): N=2, L=2 with node 1 pinned at 1
    rp_b = np.array([0, 1, 1], dtype=np.int32)
    ci_b = np.array([1], dtype=np.int32)
    ew_b = np.array([1.0], dtype=np.float32)
    eo_b = np.array([0], dtype=np.int32)
    uc_b = np.zeros((2, 2), dtype=np.float32)
    uc_b[:, 0] = -5.0
    lo_b = np.array([0, 1], dtype=np.int32)
    hi_b = np.array([1, 1], dtype=np.int32)
    ln_b, _, en_b = mincut_winding_graph(2, 2, rp_b, ci_b, ew_b, edge_offset=eo_b, unary_cost=uc_b, directed=True, label_lo=lo_b, label_hi=hi_b, use_native=True)
    lf_b, _, ef_b = mincut_winding_graph(2, 2, rp_b, ci_b, ew_b, edge_offset=eo_b, unary_cost=uc_b, directed=True, label_lo=lo_b, label_hi=hi_b, use_native=False)
    assert np.array_equal(ln_b, np.array([0, 1], dtype=np.int32))
    assert np.array_equal(lf_b, ln_b), f"Case (b) mismatch: fb={lf_b} nat={ln_b}"
    assert abs(ef_b - en_b) < 1e-4, f"Case (b) energy mismatch: fb={ef_b} nat={en_b}"

    # Case (c): N=2, L=12, disjoint bands [8,10] and [0,2] => o_band = +8 >= l_band=3!
    rp_c = np.array([0, 1, 1], dtype=np.int32)
    ci_c = np.array([1], dtype=np.int32)
    ew_c = np.array([10.0], dtype=np.float32)
    eo_c = np.array([0], dtype=np.int32)
    uc_c = np.zeros((2, 12), dtype=np.float32)
    uc_c[0, 10] = -1.0
    uc_c[1, 0] = -1.0
    lo_c = np.array([8, 0], dtype=np.int32)
    hi_c = np.array([10, 2], dtype=np.int32)
    ln_c, _, en_c = mincut_winding_graph(2, 12, rp_c, ci_c, ew_c, edge_offset=eo_c, unary_cost=uc_c, directed=True, label_lo=lo_c, label_hi=hi_c, use_native=True)
    lf_c, _, ef_c = mincut_winding_graph(2, 12, rp_c, ci_c, ew_c, edge_offset=eo_c, unary_cost=uc_c, directed=True, label_lo=lo_c, label_hi=hi_c, use_native=False)
    assert np.array_equal(ln_c, np.array([8, 2], dtype=np.int32))
    assert np.array_equal(lf_c, ln_c), f"Case (c) mismatch: fb={lf_c} nat={ln_c}"
    assert abs(ef_c - en_c) < 1e-4, f"Case (c) energy mismatch: fb={ef_c} nat={en_c}"

    # Also verify undirected mode with |o_band| >= l_band (tests negative o_band on reverse edge!)
    ln_u, _, en_u = mincut_winding_graph(2, 12, rp_c, ci_c, ew_c, edge_offset=eo_c, unary_cost=uc_c, directed=False, label_lo=lo_c, label_hi=hi_c, use_native=True)
    lf_u, _, ef_u = mincut_winding_graph(2, 12, rp_c, ci_c, ew_c, edge_offset=eo_c, unary_cost=uc_c, directed=False, label_lo=lo_c, label_hi=hi_c, use_native=False)
    assert np.array_equal(lf_u, ln_u), f"Case (c) undirected mismatch: fb={lf_u} nat={ln_u}"
    assert abs(ef_u - en_u) < 1e-4, f"Case (c) undirected energy mismatch: fb={ef_u} nat={en_u}"
