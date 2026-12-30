"""Unit & integration tests for ScrollFoliate-Omega v6.2 Single-Global-3D-K12 engine.

Covers (under BOTH C99 native K12-K15 and pure-NumPy `RECTO_SNAP_PURE_NUMPY=1`):
  1. Synthetic Archimedean spiral exact recovery for BOTH chiralities (`sense = +1` and `-1`).
  2. Chirality `+1 / -1` radial-growth + open-cut harmonic verification (incl. tilted eccentric ellipses).
  3. Crushed-lobe outward side normal propagation (`|n . r_hat| >= 0.45` anchors -> 2D chains & 3D Z-tubes).
  4. Debris immunity (Pass-2 flake downweighting `< 400 px`, clean wraps intact, flakes `< 80` cert).
  5. `relative_windings.json` (`vc_pointcollections_json_version: "1"`) schema, strict `+1` steps,
     `min_cert` splitting, and zero cut-ray duplicates on `theta = 0`.
  6. Multi-block streaming boundary Z-link continuity + super-node zero-ray/cut-collision invariants.
  7. Compliance (`geometry_only=True`, fail-closed reserved region, zero `shared` imports) & `--global-k12` CLI.
"""

from __future__ import annotations

import ast
import json
import math
import sys
from pathlib import Path

import numpy as np
import pytest
import tifffile
import zarr

TRACK_ROOT = Path(__file__).resolve().parents[1]
if str(TRACK_ROOT) not in sys.path:
    sys.path.insert(0, str(TRACK_ROOT))

from recto_snap._standalone_io import ReservedRegionError  # noqa: E402
from recto_snap.cli import main as cli_main  # noqa: E402
from recto_snap.global_k12 import (  # noqa: E402
    coarsen_global_graph_to_supernodes,
    export_spiral_fit_constraints,
    orient_normals_global_3d,
    solve_global_two_pass_k12,
)
from recto_snap.whole_scroll import (  # noqa: E402
    WholeScrollConfig,
    WindingSurface,
    export_whole_scroll_bundle,
    unwrap_whole_scroll,
)


def _make_spiral_volume(
    *,
    shape_zyx: tuple[int, int, int] = (28, 128, 128),
    n_wraps: int = 4,
    r0: float = 16.0,
    pitch: float = 10.0,
    sense: int = 1,
    ellip_ratio: float = 1.0,
    ellip_tilt_rad: float = 0.0,
    debris_blobs: list[tuple[int, int, float, float, float]] | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Generate a synthetic 3D spiral (CT uint8 + m7 uint8 + umbilicus) with configurable chirality,
    optional elliptical eccentricity & tilt, and optional floating debris flakes."""
    nz, ny, nx = shape_zyx
    cx, cy = 0.5 * (nx - 1), 0.5 * (ny - 1)
    yy, xx = np.meshgrid(np.arange(ny, dtype=np.float64), np.arange(nx, dtype=np.float64), indexing="ij")
    dy = yy - cy
    dx = xx - cx
    # Apply optional elliptical metric distortion rotated by ellip_tilt_rad
    ca, sa = math.cos(ellip_tilt_rad), math.sin(ellip_tilt_rad)
    u = dx * ca + dy * sa
    v = (-dx * sa + dy * ca) / max(float(ellip_ratio), 0.25)
    rr = np.hypot(u, v)
    th = np.arctan2(dy, dx)
    # Outward angle in [0, 2*pi): increases CCW for sense=+1, CW for sense=-1
    th_out = np.where(th < 0.0, th + 2.0 * np.pi, th) if sense >= 0 else np.where(th <= 0.0, -th, 2.0 * np.pi - th)

    ct_2d = np.full((ny, nx), 22.0, dtype=np.float32)
    sp_2d = np.zeros((ny, nx), dtype=np.float32)
    for k in range(n_wraps):
        rk = r0 + pitch * (k + th_out / (2.0 * np.pi))
        d = np.abs(rr - rk)
        ct_2d += (195.0 * np.exp(-0.5 * (d / 1.05) ** 2)).astype(np.float32)
        sp_2d = np.maximum(sp_2d, np.exp(-0.5 * (d / 0.90) ** 2).astype(np.float32))

    ct_vol = np.broadcast_to(np.clip(ct_2d, 1, 255).astype(np.uint8)[None, :, :], (nz, ny, nx)).copy()
    sp_vol = np.broadcast_to(np.where(sp_2d > 0.35, 255, 0).astype(np.uint8)[None, :, :], (nz, ny, nx)).copy()

    # Optional small floating debris flakes inserted strictly on a limited Z span
    if debris_blobs:
        for z0, z1, fy, fx, flen in debris_blobs:
            for zi in range(max(0, z0), min(nz, z1)):
                for s_off in np.linspace(-0.5 * flen, 0.5 * flen, int(max(4, flen * 2))):
                    py_i = int(round(fy + s_off))
                    px_i = int(round(fx))
                    if 1 <= py_i < ny - 1 and 1 <= px_i < nx - 1:
                        ct_vol[zi, py_i, px_i - 1 : px_i + 2] = 210
                        sp_vol[zi, py_i, px_i] = 255

    umb = np.array([[cx, cy, 0.0], [cx, cy, float(nz - 1)]], dtype=np.float64)
    return ct_vol, sp_vol, umb


@pytest.mark.parametrize("sense", [1, -1])
def test_synthetic_spiral_exact_recovery_and_chirality(tmp_path: Path, sense: int) -> None:
    """Verify exact recovery of 4-wrap spiral for BOTH chiralities (`+1` and `-1`), bundle schema,
    `meta["turn"]` & `meta["foliation"]["turn"]`, `reindex=False`, `f_smooth == 0`, `crossings == 0`,
    calibrated `certificate.tif` in `0..100`, and valid `relative_windings.json`."""
    ct_vol, sp_vol, umb = _make_spiral_volume(shape_zyx=(28, 128, 128), n_wraps=4, r0=16.0, pitch=10.5, sense=sense)
    cfg = WholeScrollConfig(
        voxel_um=9.362,
        engine="global_k12",
        z_ray_stride=4,
        subdivide_z=True,
        band_r=6,
        mc_recounts=5,
        global_k12_streaming_block_z=16,
    )
    res = unwrap_whole_scroll(
        ct_vol,
        sp_source=sp_vol,
        scroll=f"synth_s{sense}",
        cfg=cfg,
        umbilicus_xyz=umb,
        engine="global_k12",
    )
    diag = res.diagnostics
    assert diag["engine"] == "global_k12"
    assert diag["chirality"] == sense, f"Expected chirality {sense}, got {diag['chirality']} ({diag['chirality_probe']})"
    assert diag["reindex"] is False
    assert diag["total_f_smooth"] == 0
    assert diag["total_crossings"] == 0
    assert diag["collision_rate"] < 0.003
    assert diag["coarsening"]["ray_self_loops"] == 0
    assert diag["coarsening"]["cut_self_loops"] == 0
    assert len(res.windings) == 4, f"Expected 4 distinct global turns, got {len(res.windings)}"
    assert [w.winding_index for w in res.windings] == [0, 1, 2, 3]

    # Verify radii increase strictly monotonically with global turn index!
    cx, cy = float(umb[0, 0]), float(umb[0, 1])
    mean_radii = []
    for w in res.windings:
        pts = w.points_xyz[w.valid]
        mean_radii.append(float(np.mean(np.hypot(pts[:, 0] - cx, pts[:, 1] - cy))))
    for a, b in zip(mean_radii[:-1], mean_radii[1:]):
        assert b > a + 5.0, f"Expected radial growth between turns, got mean_radii={mean_radii}"

    # Export bundle and verify VC3D meta.json + certificate.tif (0..100) + relative_windings.json
    out_dir = tmp_path / f"bundle_s{sense}"
    export_whole_scroll_bundle(res, out_dir, overwrite=True)
    for w in res.windings:
        w_dir = out_dir / "windings" / w.name
        meta = json.loads((w_dir / "meta.json").read_text(encoding="utf-8"))
        assert meta["turn"] == w.winding_index
        assert meta["foliation"]["turn"] == w.winding_index
        cert_img = tifffile.imread(w_dir / "certificate.tif")
        assert cert_img.shape == w.valid.shape
        assert float(cert_img.min()) >= 0.0 and float(cert_img.max()) <= 100.0 + 1e-4

    rel = json.loads((out_dir / "relative_windings.json").read_text(encoding="utf-8"))
    assert str(rel["vc_pointcollections_json_version"]) == "1"
    assert isinstance(rel["collections"], dict)
    umb_disk = json.loads((out_dir / "umbilicus.json").read_text(encoding="utf-8"))
    assert umb_disk["spiral_outward_sense"] == sense


@pytest.mark.parametrize("sense", [1, -1])
def test_tilted_ellipse_chirality_detection(sense: int) -> None:
    """Tilted eccentric ellipse where local +x eccentricity is large still recovers exact global chirality."""
    ct_vol, sp_vol, umb = _make_spiral_volume(
        shape_zyx=(24, 144, 144),
        n_wraps=4,
        r0=18.0,
        pitch=9.5,
        sense=sense,
        ellip_ratio=0.78,
        ellip_tilt_rad=math.pi / 4.0,
    )
    cfg = WholeScrollConfig(
        voxel_um=9.362,
        engine="global_k12",
        z_ray_stride=4,
        subdivide_z=False,
        mc_recounts=3,
    )
    res = unwrap_whole_scroll(ct_vol, sp_source=sp_vol, scroll="synth_ellip", cfg=cfg, umbilicus_xyz=umb)
    assert res.diagnostics["chirality"] == sense, f"Tilted ellipse chirality failed: {res.diagnostics['chirality_probe']}"


def test_crushed_lobe_normal_propagation_2d_and_3d() -> None:
    """Verify outward side orientation rule:
    - Nodes with `|n . r_hat| >= 0.45` are hard-anchored outward (`n . r_hat > 0`).
    - Nodes inside a flattened/crushed lobe (`|n . r_hat| < 0.45`, including slight concave bend
      where `n_true . r_hat = -0.25`) inherit exact outward orientation via 2D chains & 3D Z-tubes
      even when initialized with flipped signs!
    """
    # Build a 2-slice 3D ribbon with 7 nodes per slice:
    # Nodes 0,1 (flank A: |n.r| >= 0.7) -> Nodes 2,3,4 (crushed flat/slightly concave lobe: |n.r| < 0.35) -> Nodes 5,6 (flank B)
    umb = np.array([[50.0, 50.0], [50.0, 50.0]], dtype=np.float64)
    # Place nodes along an arc from (y=50, x=90) curving inward along a crushed flat side
    mids_s0 = np.array(
        [
            [50.0, 90.0],  # r_hat = (0, 1), true_n = (0, 1) -> dot = +1.0 (anchor)
            [62.0, 88.0],  # r_hat ~ (0.30, 0.95), true_n = (0.3, 0.95) -> dot ~ +1.0 (anchor)
            [74.0, 78.0],  # r_hat ~ (0.65, 0.76), true_n = (0.15, 0.99) -> dot = +0.85? Make tangent radial!
            [84.0, 68.0],
            [90.0, 56.0],
        ],
        dtype=np.float32,
    )
    # Construct a true crushed lobe where true outward normal is (0, +1) (pointing +x) while position
    # runs along +y from (y=50, x=75) to (y=120, x=60) so r_hat tilts toward (0.98, 0.14)!
    # At y=50, x=75: r_hat = (0, 1), true_n = (0, 1) -> |dot| = 1.0 >= 0.45 (HARD ANCHOR!)
    # At y=105, x=60: r_hat = (0.984, 0.179), true_n = (-0.30, 0.954) -> true_n . r_hat = -0.12 (|dot| = 0.12 < 0.45!)
    # Even though true_n . r_hat is slightly NEGATIVE (-0.12), propagation from y=50 MUST keep true_n = (-0.30, 0.954)!
    pts_one = np.array(
        [
            [50.0, 80.0],
            [62.0, 78.0],
            [75.0, 73.0],
            [90.0, 67.0],
            [105.0, 60.0],
        ],
        dtype=np.float32,
    )
    true_n_one = np.array(
        [
            [0.0, 1.0],
            [-0.08, 0.9968],
            [-0.16, 0.9871],
            [-0.24, 0.9708],
            [-0.30, 0.9539],
        ],
        dtype=np.float32,
    )
    # Slice 1 has ONLY the crushed lobe (nodes 2, 3, 4), connected to slice 0 ONLY via 3D Z-tube!
    mids = np.vstack([pts_one, pts_one[2:]])
    true_n = np.vstack([true_n_one, true_n_one[2:]])
    zidx = np.array([0, 0, 0, 0, 0, 1, 1, 1], dtype=np.int32)

    # Deliberately scramble initial normal signs (flip anchors AND crushed-lobe nodes!)
    init_n = true_n.copy()
    init_n[[0, 2, 3, 4, 5, 6, 7]] *= -1.0

    # Verify crushed nodes 3,4 (and Z-linked 6,7) genuinely have |n . r_hat| < 0.45
    for idx_chk in (3, 4, 6, 7):
        rv = mids[idx_chk] - np.array([50.0, 50.0])
        rv /= np.linalg.norm(rv)
        assert abs(float(np.dot(true_n[idx_chk], rv))) < 0.45

    # 2D chain edges on slice 0 (0-1-2-3-4) + 3D Z-tube links (2-5, 3-6, 4-7) + 2D chain on slice 1 (5-6-7)
    edges = [
        (0, 1, 0.99), (1, 2, 0.99), (2, 3, 0.99), (3, 4, 0.99),
        (2, 5, 0.98), (3, 6, 0.98), (4, 7, 0.98),
        (5, 6, 0.99), (6, 7, 0.99),
    ]
    out_n, conf = orient_normals_global_3d(mids, init_n, zidx, umb, prop_edges=edges, anchor_cos_thresh=0.45)
    # EVERY SINGLE NODE (both 2D crushed lobe AND 3D Z-tube slice-1 lobe!) must match true_n > 0.99!
    dots = np.einsum("ij,ij->i", out_n, true_n)
    assert np.all(dots > 0.99), f"Crushed-lobe normal propagation failed: dots={dots.round(3)}"
    assert float(conf[0]) >= 0.99


def test_debris_immunity_and_certificate_calibration() -> None:
    """Pass 2 downweights across-sheet edges incident to `< 400 px` flakes so a floating flake
    with adversarial ray edges CANNOT corrupt clean wraps and receives `certificate < 80`."""
    # Construct a clean 3-wrap super-node graph (each wrap has 2 super-nodes of 1500 px = 3000 px total)
    # PLUS a tiny 30-px floating flake (`node 6`) that emits a bogus ray claiming wrap 2 == wrap 0 + 1!
    n_sup = 7
    super_px = np.array([1500.0, 1500.0, 1500.0, 1500.0, 1500.0, 1500.0, 30.0], dtype=np.float64)
    super_mid = np.array(
        [[0, 10], [5, 10], [0, 20], [5, 20], [0, 30], [5, 30], [2, 22]], dtype=np.float32
    )
    super_nrm = np.tile(np.array([0.0, 1.0], dtype=np.float32), (n_sup, 1))
    super_z = np.zeros(n_sup, dtype=np.float64)

    # Same-sheet strong links within each wrap: (0-1), (2-3), (4-5)
    sym_u = np.array([0, 2, 4], dtype=np.int32)
    sym_v = np.array([1, 3, 5], dtype=np.int32)
    sym_w = np.array([40.0, 40.0, 40.0], dtype=np.float32)
    sym_o = np.array([0, 0, 0], dtype=np.int32)
    sym_is_br = np.array([False, False, False], dtype=bool)

    # Clean across-sheet stacking: 0->2, 1->3, 2->4, 3->5 (each +1)
    # Plus adversarial flake 6 trying to link 0 -> 6 (+1) and 6 -> 4 (+1) AND contradicting 2!
    # Also attach a clean flake-to-wrap-0 edge so flake is connected in same CC, and check Pass-2 downweighting!
    ray_u = np.array([0, 1, 2, 3, 0, 6], dtype=np.int32)
    ray_v = np.array([2, 3, 4, 5, 6, 4], dtype=np.int32)
    ray_w_lo = np.array([32.0, 32.0, 32.0, 32.0, 20.0, 20.0], dtype=np.float32)
    ray_w_hi = np.array([5.0, 5.0, 5.0, 5.0, 5.0, 5.0], dtype=np.float32)
    ray_w_sym = np.array([5.0, 5.0, 5.0, 5.0, 5.0, 5.0], dtype=np.float32)
    ray_sc = np.array([0.92, 0.92, 0.92, 0.92, 0.25, 0.25], dtype=np.float32)

    lbls, conf, cert_100, diag = solve_global_two_pass_k12(
        n_sup,
        super_px,
        super_mid,
        super_nrm,
        super_z,
        sym_u=sym_u,
        sym_v=sym_v,
        sym_w=sym_w,
        sym_o=sym_o,
        sym_is_bridge=sym_is_br,
        ray_u=ray_u,
        ray_v=ray_v,
        ray_w_lo=ray_w_lo,
        ray_w_hi=ray_w_hi,
        ray_w_sym=ray_w_sym,
        ray_sc=ray_sc,
        est_pitch=10.0,
        band_r=6,
        flake_size_px=400.0,
        cert_area_ref_px=2500.0,
        n_recounts=5,
        recount_sigma=0.25,
    )
    assert diag["n_flakes_downweighted"] >= 1
    # Clean wraps must remain strictly consecutive integer turns: 0, 1, 2
    assert lbls[0] == lbls[1]
    assert lbls[2] == lbls[3] == lbls[0] + 1
    assert lbls[4] == lbls[5] == lbls[0] + 2
    # Clean wraps with high dual-witness margin & area 3000 >= 2500 must be certified (>= 80)
    assert np.all(cert_100[:6] >= 80.0), f"Expected clean wraps cert >= 80, got {cert_100[:6]}"
    # Tiny 30-px flake must NOT be certified (< 80)
    assert float(cert_100[6]) < 60.0, f"Expected tiny flake cert < 60, got {cert_100[6]}"


def test_export_spiral_fit_constraints_schema_and_no_cut_duplicates(tmp_path: Path) -> None:
    """Verify `export_spiral_fit_constraints`:
    - exact `vc_pointcollections_json_version: "1"` schema
    - cut-ray (`theta = 0`) where end of turn `t` meets start of turn `t+1` produces ZERO duplicates
    - splits cleanly wherever `step != +1` (missing turn 2 -> gap 1->3) OR `certificate < min_cert`
    """
    cx, cy = 200.0, 200.0
    z_vals = np.array([0.0, 32.0, 64.0, 96.0, 128.0], dtype=np.float64)
    umb = np.array([[cx, cy, 0.0], [cx, cy, 128.0]], dtype=np.float64)
    r0, pitch = 30.0, 14.0

    def _mk_turn(t: int, cert_val: float) -> WindingSurface:
        # Full 360-deg turn starting at theta = -0.01 and ending at 2*pi + 0.01 so BOTH end of t
        # and start of t+1 intentionally touch the +x cut ray (theta = 0) at identical radius!
        th = np.linspace(-0.01, 2.0 * math.pi + 0.01, 180, dtype=np.float64)
        rad = r0 + pitch * (t + th / (2.0 * math.pi))
        xs = cx + rad * np.cos(th)
        ys = cy + rad * np.sin(th)
        pts = np.zeros((len(z_vals), len(th), 3), dtype=np.float64)
        pts[..., 0] = xs[None, :]
        pts[..., 1] = ys[None, :]
        pts[..., 2] = z_vals[:, None]
        val = np.ones((len(z_vals), len(th)), dtype=bool)
        nrm = np.zeros_like(pts)
        nrm[..., 0] = np.cos(th)[None, :]
        nrm[..., 1] = np.sin(th)[None, :]
        return WindingSurface(
            winding_index=t,
            name=f"w{t:03d}",
            mesh_uuid=f"uuid-{t}",
            points_xyz=pts,
            valid=val,
            normals=nrm,
            confidence=np.ones_like(val, dtype=np.float32),
            certificate=np.full(val.shape, cert_val, dtype=np.float32),
            step_u_vox=4.0,
            step_v_vox=32.0,
            voxel_um=9.362,
            area_cm2=1.0,
        )

    # Turns 0, 1, 2 (certified=92), Turn 3 (low cert=55 -> must split!), Turns 4, 5 (certified=92), Turn 7 (gap 5->7 -> must split!)
    windings = [
        _mk_turn(0, 92.0),
        _mk_turn(1, 92.0),
        _mk_turn(2, 92.0),
        _mk_turn(3, 55.0),
        _mk_turn(4, 92.0),
        _mk_turn(5, 92.0),
        _mk_turn(7, 92.0),
    ]
    out_p = tmp_path / "relative_windings.json"
    info = export_spiral_fit_constraints(windings, umb, sense=1, out_path=out_p, min_cert=80.0, z_step=64, n_rays=32)
    assert info["vc_pointcollections_json_version"] == "1"
    assert info["n_collections"] > 0
    assert info["n_cut_duplicates_merged"] > 0, "Expected overlapping cut-ray hits at theta=0 to be merged"

    data = json.loads(out_p.read_text(encoding="utf-8"))
    assert data["vc_pointcollections_json_version"] == "1"
    cut_ray_cols = [c for c in data["collections"].values() if "_a00_" in c["name"]]
    assert len(cut_ray_cols) > 0, "Expected valid merged collections on theta=0 (+x) cut ray"

    for col in data["collections"].values():
        assert col["metadata"]["winding_is_absolute"] is False
        pts_list = list(col["points"].values())
        assert len(pts_list) >= 2
        ws = [float(p["wind_a"]) for p in pts_list]
        coords = np.array([p["p"] for p in pts_list], dtype=np.float64)
        # Strict +1 step monotonicity AND exact 1-pitch physical spacing (zero skipped wraps & zero cut-ray duplicates!)
        radii = np.hypot(coords[:, 0] - cx, coords[:, 1] - cy)
        for a, b in zip(ws[:-1], ws[1:]):
            assert b - a == 1.0, f"Non-+1 winding step in {col['name']}: {ws}"
        r_steps = np.diff(radii)
        assert np.all(np.abs(r_steps - pitch) < 0.6), f"Unexpected radial step in {col['name']}: {r_steps}"
        # Low-cert turn 3 must never appear in any collection (even on cut ray where end-of-2 merges with start-of-3!)
        assert 3.0 not in ws, f"Low-cert turn 3 leaked into {col['name']}: {ws}"
        if "_a00_" not in col["name"]:
            assert 7.0 not in ws, f"Isolated turn 7 after gap leaked into non-cut ray {col['name']}: {ws}"
        # Zero duplicate / co-located points along any ray (all consecutive points >= pitch * 0.5 apart)
        dists = np.linalg.norm(np.diff(coords, axis=0), axis=1)
        assert np.all(dists >= 0.5 * pitch), f"Duplicate/too-close points on {col['name']}: dists={dists}"


def test_coarsening_hard_invariants_and_multiblock_continuity() -> None:
    """Verify coarsening NEVER creates ray/cut self-loops or merges across pinches, and multi-block
    streaming matches single-block solving across block boundaries."""
    # Direct unit test of coarsen_global_graph_to_supernodes on a synthetic 2-wrap ribbon with a pinch
    n_raw = 6
    raw_z = np.array([0, 0, 1, 1, 0, 1], dtype=np.int32)
    raw_mid = np.array([[0, 10], [50, 10], [0, 10], [50, 10], [0, 22], [0, 22]], dtype=np.float32)
    raw_len = np.full(n_raw, 50, dtype=np.int32)
    # 0--1 is a PINCH edge (w=2.0 < 9.0 -> must NOT merge!); 0--2 and 4--5 are Z-links; 0->4 is a ray!
    # Also add a bogus Z-link 0--4 trying to merge across a ray -> MUST be refused!
    sup, n_s, cdiag = coarsen_global_graph_to_supernodes(
        n_raw,
        raw_z,
        raw_mid,
        raw_len,
        raw_same_u=np.array([0], dtype=np.int32),
        raw_same_v=np.array([1], dtype=np.int32),
        raw_same_w=np.array([2.0], dtype=np.float32),
        raw_zlink_u=np.array([0, 4, 0], dtype=np.int32),
        raw_zlink_v=np.array([2, 5, 4], dtype=np.int32),
        raw_zlink_w=np.array([14.0, 14.0, 14.0], dtype=np.float32),
        raw_ray_u=np.array([0], dtype=np.int32),
        raw_ray_v=np.array([4], dtype=np.int32),
        raw_cut_u=np.array([2], dtype=np.int32),
        raw_cut_v=np.array([3], dtype=np.int32),
        dz_stride=8,
        z_block_vox=56,
        max_arc_px=160.0,
        n_zs=2,
    )
    assert cdiag["ray_self_loops"] == 0
    assert cdiag["cut_self_loops"] == 0
    assert sup[0] != sup[1], "Pinch edge (w=2.0) must never be merged!"
    assert sup[0] != sup[4], "Nodes linked by an across-sheet ray must never be merged!"
    assert sup[2] != sup[3], "Nodes linked by a +x cut edge must never be merged!"
    assert sup[0] == sup[2], "Valid same-sheet Z-link (0, 2) should merge into one super-node"
    assert sup[4] == sup[5], "Valid same-sheet Z-link (4, 5) should merge into one super-node"

    # Multi-block streaming vs single-block parity on a 36-slice spiral
    ct_vol, sp_vol, umb = _make_spiral_volume(shape_zyx=(36, 120, 120), n_wraps=3, r0=16.0, pitch=10.5, sense=1)
    r_one = unwrap_whole_scroll(
        ct_vol,
        sp_source=sp_vol,
        cfg=WholeScrollConfig(engine="global_k12", z_ray_stride=4, global_k12_streaming_block_z=64, mc_recounts=3),
        umbilicus_xyz=umb,
    )
    r_mul = unwrap_whole_scroll(
        ct_vol,
        sp_source=sp_vol,
        cfg=WholeScrollConfig(engine="global_k12", z_ray_stride=4, global_k12_streaming_block_z=12, mc_recounts=3),
        umbilicus_xyz=umb,
    )
    assert r_one.diagnostics["n_slabs"] == 1
    assert r_mul.diagnostics["n_slabs"] >= 3
    assert r_one.diagnostics["chirality"] == r_mul.diagnostics["chirality"] == 1
    assert [w.winding_index for w in r_one.windings] == [w.winding_index for w in r_mul.windings] == [0, 1, 2]


def test_pure_numpy_parity(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify exact numerical parity between C99 native K12-K15 and `RECTO_SNAP_PURE_NUMPY=1`."""
    ct_vol, sp_vol, umb = _make_spiral_volume(shape_zyx=(24, 112, 112), n_wraps=3, r0=15.0, pitch=10.0, sense=-1)
    cfg = WholeScrollConfig(engine="global_k12", z_ray_stride=4, subdivide_z=True, mc_recounts=3)
    res_nat = unwrap_whole_scroll(ct_vol, sp_source=sp_vol, cfg=cfg, umbilicus_xyz=umb)

    monkeypatch.setenv("RECTO_SNAP_PURE_NUMPY", "1")
    res_py = unwrap_whole_scroll(ct_vol, sp_source=sp_vol, cfg=cfg, umbilicus_xyz=umb)
    monkeypatch.delenv("RECTO_SNAP_PURE_NUMPY", raising=False)

    assert res_nat.diagnostics["chirality"] == res_py.diagnostics["chirality"] == -1
    assert [w.winding_index for w in res_nat.windings] == [w.winding_index for w in res_py.windings] == [0, 1, 2]
    assert res_py.diagnostics["total_f_smooth"] == 0
    assert res_py.diagnostics["total_crossings"] == 0


def test_compliance_no_shared_imports_and_cli_global_k12(tmp_path: Path) -> None:
    """Verify ZERO `shared` imports in `global_k12.py`, fail-closed compliance on reserved Grand Prize
    region when non-geometry/ink is requested, and end-to-end `--global-k12` CLI execution."""
    src = (TRACK_ROOT / "recto_snap" / "global_k12.py").read_text(encoding="utf-8")
    tree = ast.parse(src)
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                assert not alias.name.startswith("shared"), f"Forbidden shared import: {alias.name}"
        elif isinstance(node, ast.ImportFrom) and node.module:
            assert not node.module.startswith("shared"), f"Forbidden shared import: {node.module}"

    # Fail-closed reserved-region guard for eligible Grand Prize scroll if geometry_only=False
    ct_vol, sp_vol, umb = _make_spiral_volume(shape_zyx=(20, 96, 96), n_wraps=2, r0=14.0, pitch=10.0, sense=1)
    with pytest.raises(ReservedRegionError):
        unwrap_whole_scroll(
            ct_vol,
            sp_source=sp_vol,
            scroll="PHerc0211",
            volume_id="20250821151803",
            origin_xyz=[0.0, 0.0, 15000.0],
            cfg=WholeScrollConfig(engine="global_k12", geometry_only=False),
        )

    # CLI `--global-k12` smoke test on local Zarr v3 CT + SP stores
    ct_z = tmp_path / "ct.zarr"
    sp_z = tmp_path / "sp.zarr"
    for zp, arr in ((ct_z, ct_vol), (sp_z, sp_vol)):
        grp = zarr.open_group(str(zp), mode="w", zarr_format=3)
        a = grp.create_array("0", shape=arr.shape, chunks=(16, 48, 48), dtype="uint8")
        a[:] = arr
    out_cli = tmp_path / "cli_out"
    rc = cli_main([
        "whole-scroll",
        "--ct", str(ct_z),
        "--sp", str(sp_z),
        "--out", str(out_cli),
        "--scroll", "synthetic_cli",
        "--global-k12",
        "--z-ray-stride", "4",
        "--mc-recounts", "2",
        "--overwrite",
    ])
    assert rc == 0
    rep = json.loads((out_cli / "whole_scroll_report.json").read_text(encoding="utf-8"))
    assert rep["diagnostics"]["engine"] == "global_k12"
    assert rep["ink_detection_performed"] is False
    rel = json.loads((out_cli / "relative_windings.json").read_text(encoding="utf-8"))
    assert rel["vc_pointcollections_json_version"] == "1"


def test_discover_bounds_rejects_mismatched_umbilicus_vid() -> None:
    """Verify `discover_scroll_bounds_and_umbilicus` refuses an S3 umbilicus JSON whose filename
    volume_id mismatches the active `volume_id` (preventing PHerc0139 650-px axis offset)."""
    from recto_snap.whole_scroll import ScrollCatalogEntry, discover_scroll_bounds_and_umbilicus

    ct_vol, sp_vol, _ = _make_spiral_volume(shape_zyx=(16, 128, 128), n_wraps=3, r0=16.0, pitch=10.0, sense=1)

    class _FakeZarr:
        def __init__(self, arr: np.ndarray) -> None:
            self._arr = arr
            self.fetched_json = False

        def available_levels(self) -> list[int]:
            return [0]

        def level_info(self, lv: int):
            return type("Info", (), {"shape": self._arr.shape, "dtype": self._arr.dtype})()

        def read_z_slices(self, zs, y0, y1, x0, x1, level=0, max_workers=4):
            return np.stack([self._arr[z, y0:y1, x0:x1] for z in zs], axis=0)

        def fetch_json_object(self, path: str):
            self.fetched_json = True
            return {"control_points": [{"x": 10.0, "y": 10.0, "z": 0.0}, {"x": 10.0, "y": 10.0, "z": 15.0}]}

    fake_ct = _FakeZarr(ct_vol)
    fake_sp = _FakeZarr(sp_vol)
    cat_mismatch = ScrollCatalogEntry(
        scroll="PHerc0139",
        primary_volume_id="20250728140407",
        voxel_um=9.362,
        mode="m7_manifold",
        has_surface_m7=True,
        has_lasagna=False,
        eligible_grand_prize=True,
        ct_zarr="PHerc0139/volumes/20250728140407.zarr/",
        umbilicus_path="PHerc0139/umbilicus/20260102150214-umbilicus-20260826112529.json",
    )
    _, _, umb_out, info = discover_scroll_bounds_and_umbilicus(
        fake_ct,
        fake_sp,
        c_lvl=0,
        sh_c=ct_vol.shape,
        sp_is_zarr=True,
        cat_entry=cat_mismatch,
        volume_id="20250728140407",
    )
    assert fake_ct.fetched_json is False, "Mismatched-volume-ID S3 umbilicus JSON must NOT even be fetched!"
    assert info["umbilicus_source"] == "coarse_probe_vid_mismatch_rejected"
    assert umb_out is not None
    # Estimated umbilicus should be near true center (63.5, 63.5), NOT bogus (10, 10)
    assert float(np.hypot(np.median(umb_out[:, 0]) - 63.5, np.median(umb_out[:, 1]) - 63.5)) < 16.0


def test_seam_penalty_and_phi0_unary_weight() -> None:
    """Verify seam-aware certificate drops `< 50` on cut strong same-sheet edges or violated rays,
    while clean wraps stay `>= 80` and `unary_weight == 0.002` + `recount_sigma == 0.30`."""
    # 2 wraps (nodes 0-1 on wrap 0, nodes 2-3 on wrap 1) with an explicit conflicting strong same-sheet edge (1-2, o=0)
    # that gets cut by the dominant rays (0->2, 1->3) + clean nodes (0, 3) vs seam-cut nodes (1, 2).
    n_sup = 6
    super_px = np.full(n_sup, 2000.0, dtype=np.float64)
    super_mid = np.array([[0, 10], [10, 10], [20, 10], [0, 20], [10, 20], [20, 20]], dtype=np.float32)
    super_nrm = np.tile(np.array([0.0, 1.0], dtype=np.float32), (n_sup, 1))
    super_z = np.zeros(n_sup, dtype=np.float64)
    # Wrap 0: 0--1--2, Wrap 1: 3--4--5, PLUS a bogus strong pinch shortcut 2--5 (w=9.0, o=0) that MUST be cut!
    sym_u = np.array([0, 1, 3, 4, 2], dtype=np.int32)
    sym_v = np.array([1, 2, 4, 5, 5], dtype=np.int32)
    sym_w = np.array([40.0, 40.0, 40.0, 40.0, 9.0], dtype=np.float32)
    sym_o = np.array([0, 0, 0, 0, 0], dtype=np.int32)
    sym_is_br = np.zeros(5, dtype=bool)
    ray_u = np.array([0, 1, 2], dtype=np.int32)
    ray_v = np.array([3, 4, 5], dtype=np.int32)
    ray_w_lo = np.array([32.0, 32.0, 32.0], dtype=np.float32)
    ray_w_hi = np.array([5.0, 5.0, 5.0], dtype=np.float32)
    ray_w_sym = np.array([5.0, 5.0, 5.0], dtype=np.float32)
    ray_sc = np.array([0.95, 0.95, 0.95], dtype=np.float32)

    lbls, _, cert_100, diag = solve_global_two_pass_k12(
        n_sup, super_px, super_mid, super_nrm, super_z,
        sym_u=sym_u, sym_v=sym_v, sym_w=sym_w, sym_o=sym_o, sym_is_bridge=sym_is_br,
        ray_u=ray_u, ray_v=ray_v, ray_w_lo=ray_w_lo, ray_w_hi=ray_w_hi, ray_w_sym=ray_w_sym, ray_sc=ray_sc,
        est_pitch=10.0, band_r=6, n_recounts=5,
    )
    assert diag["unary_weight"] <= 0.002 + 1e-6
    assert diag["recount_sigma"] == pytest.approx(0.30, abs=1e-6)
    assert diag["n_seam_flagged"] >= 2
    assert lbls[0] == lbls[1] == lbls[2]
    assert lbls[3] == lbls[4] == lbls[5] == lbls[0] + 1
    # Clean interior nodes (0, 1, 3, 4) certified >= 80; seam-cut endpoints (2, 5) strictly penalized < 50!
    assert np.all(cert_100[[0, 1, 3, 4]] >= 80.0), f"Clean nodes cert={cert_100}"
    assert np.all(cert_100[[2, 5]] < 50.0), f"Seam-cut nodes should be < 50, got {cert_100[[2, 5]]}"


def test_steep_z_tilt_substepped_tube_tracking() -> None:
    """Conical tilted spiral where radius shifts by `0.9 px/slice` (`7.2 px` over `dz=8`, > `0.5*pitch`)
    is tracked seamlessly by sub-stepped 3D `m7`-tube tracking without jumping wraps."""
    nz, ny, nx = 25, 144, 144
    cx, cy = 0.5 * (nx - 1), 0.5 * (ny - 1)
    yy, xx = np.meshgrid(np.arange(ny, dtype=np.float64), np.arange(nx, dtype=np.float64), indexing="ij")
    rr = np.hypot(xx - cx, yy - cy)
    th = np.arctan2(yy - cy, xx - cx)
    th_out = np.where(th < 0.0, th + 2.0 * np.pi, th)
    pitch = 11.0
    ct_vol = np.zeros((nz, ny, nx), dtype=np.uint8)
    sp_vol = np.zeros((nz, ny, nx), dtype=np.uint8)
    for zi in range(nz):
        r0_z = 16.0 + 0.85 * float(zi)  # 6.8 px lateral shift per dz=8 (> 0.6 * pitch!)
        ct_2d = np.full((ny, nx), 22.0, dtype=np.float32)
        sp_2d = np.zeros((ny, nx), dtype=np.float32)
        for k in range(3):
            rk = r0_z + pitch * (k + th_out / (2.0 * np.pi))
            d = np.abs(rr - rk)
            ct_2d += (195.0 * np.exp(-0.5 * (d / 1.05) ** 2)).astype(np.float32)
            sp_2d = np.maximum(sp_2d, np.exp(-0.5 * (d / 0.90) ** 2).astype(np.float32))
        ct_vol[zi] = np.clip(ct_2d, 1, 255).astype(np.uint8)
        sp_vol[zi] = np.where(sp_2d > 0.35, 255, 0).astype(np.uint8)
    umb = np.array([[cx, cy, 0.0], [cx, cy, float(nz - 1)]], dtype=np.float64)
    res = unwrap_whole_scroll(
        ct_vol,
        sp_source=sp_vol,
        cfg=WholeScrollConfig(engine="global_k12", z_ray_stride=8, subdivide_z=True, mc_recounts=3),
        umbilicus_xyz=umb,
    )
    assert res.diagnostics["chirality"] == 1
    assert len(res.windings) == 3
    assert [w.winding_index for w in res.windings] == [0, 1, 2]
    assert res.diagnostics["total_f_smooth"] == 0
    assert res.diagnostics["total_crossings"] == 0


def test_ct_guided_harmonic_hole_bridging() -> None:
    """Verify CT-guided harmonic hole bridging (`_bridge_interior_holes_and_snap_ct`) both directly
    (interior Z-dropouts <= 4 primary rows, interior 2D holes <= 64 cells, NaN separator & border refusal,
    adjacent-turn collision rejection, CT crest snap, `cert < 80`) AND end-to-end in `unwrap_whole_scroll`."""
    from recto_snap.global_k12 import _bridge_interior_holes_and_snap_ct

    # 1. Direct invariant test on a 2-turn grid with interior Z-dropout, interior 2D hole, NaN separator, and CT crests
    h_g, w_g = 9, 15
    z_grid = np.arange(h_g, dtype=np.float64) * 4.0
    pm0 = np.zeros((h_g, w_g, 3), dtype=np.float32)
    vm0 = np.ones((h_g, w_g), dtype=bool)
    for r in range(h_g):
        for c in range(w_g):
            pm0[r, c] = [float(20 + c * 6), 50.0, float(z_grid[r])]
    # Column 7 is a NaN piece separator (MUST NEVER be bridged!)
    vm0[:, 7] = False
    pm0[:, 7] = np.nan
    # Punch interior Z-dropout (rows 3..5, col 3) and interior 2x2 hole (rows 4..5, cols 10..11)
    vm0[3:6, 3] = False
    pm0[3:6, 3] = np.nan
    vm0[4:6, 10:12] = False
    pm0[4:6, 10:12] = np.nan
    # Punch an open border notch (row 0, col 5 -> MUST NEVER be bridged!)
    vm0[0, 5] = False
    pm0[0, 5] = np.nan

    cm0 = np.where(vm0, 1.0, 0.0).astype(np.float32)
    em0 = np.where(vm0, 92.0, 0.0).astype(np.float32)

    # Adjacent turns -1 (y=36) and +1 (y=64) sit 14 px away (safe), EXCEPT:
    # - at (4, 3), turn -1 sits at y=46.5 and turn +1 at y=53.0 -> corridor 6.5 < 8.1 -> MUST REJECT!
    # - at (4, 10), turn -1 sits at y=47.0 and turn +1 at y=57.0 -> corridor 10.0 >= 8.1,
    #   and harmonic inpaint (y=50.0) is within 3.0 < 4.05 of turn -1 -> MUST CLAMP to midpoint y=52.0!
    pm_m1 = np.zeros((h_g, w_g, 3), dtype=np.float32)
    pm1 = np.zeros((h_g, w_g, 3), dtype=np.float32)
    for r in range(h_g):
        for c in range(w_g):
            pm_m1[r, c] = [float(20 + c * 6), 36.0, float(z_grid[r])]
            pm1[r, c] = [float(20 + c * 6), 64.0, float(z_grid[r])]
    vm_m1 = np.ones((h_g, w_g), dtype=bool)
    vm1 = np.ones((h_g, w_g), dtype=bool)
    pm_m1[4, 3, 1] = 46.5
    pm1[4, 3, 1] = 53.0  # corridor width 6.5 < 8.1 -> must reject (4, 3)!
    pm_m1[4, 10, 1] = 47.0
    pm1[4, 10, 1] = 57.0  # corridor width 10.0 >= 8.1 -> must clamp (4, 10) to midpoint y=52.0!
    raw_turns = [
        (-1, pm_m1, vm_m1, np.ones((h_g, w_g), dtype=np.float32), np.full((h_g, w_g), 92.0, dtype=np.float32)),
        (0, pm0, vm0, cm0, em0),
        (1, pm1, vm1, np.ones((h_g, w_g), dtype=np.float32), np.full((h_g, w_g), 92.0, dtype=np.float32)),
    ]
    # Place Stage-1 CT papyrus crests slightly shifted (+1.5 px in Y -> y=51.5) inside the holes!
    ct_crests = [
        np.array([[51.5, float(20 + c * 6)] for c in range(w_g)], dtype=np.float32) for _ in range(h_g)
    ]
    hb_dir = _bridge_interior_holes_and_snap_ct(
        raw_turns,
        z_grid_vals=z_grid,
        org=np.zeros(3, dtype=np.float64),
        subdivide_z=False,
        step_u_vox=6.0,
        step_v_vox=4.0,
        est_pitch=14.0,
        row_ct_crest_pts=ct_crests,
    )
    assert hb_dir["n_bridged_cells"] == 6, f"Expected 6 safe bridged cells (7 hole cells - 1 narrow corridor), got {hb_dir}"
    assert hb_dir["n_clamped_corridor"] == 1, f"Expected 1 mid-corridor clamped cell at (4, 10), got {hb_dir}"
    assert hb_dir["n_rejected_collision"] == 1, f"Expected 1 collision-rejected cell at (4, 3), got {hb_dir}"
    assert hb_dir["n_ct_snapped"] == 6, f"Expected all 6 bridged cells to snap to CT crest, got {hb_dir}"
    assert not vm0[:, 7].any(), "NaN piece-separator column 7 must NEVER be bridged!"
    assert not vm0[0, 5], "Grid outer border notch must NEVER be bridged!"
    assert not vm0[4, 3], "Narrow-corridor (< 8.1 vox) hole cell (4, 3) must be rejected!"
    assert vm0[4, 10] and vm0[5, 11], "Mid-corridor clamped cell (4, 10) & interior 2x2 hole must be bridged!"
    # Clamped cell (4, 10) must stay >= 4.05 from both turn -1 (47.0) and turn +1 (57.0) even after CT snap!
    assert 51.05 <= float(pm0[4, 10, 1]) <= 52.95, f"Expected clamped cell in safe corridor, got y={pm0[4, 10, 1]}"
    assert abs(float(pm0[5, 11, 1]) - 51.5) < 0.25
    assert float(em0[4, 10]) < 80.0

    # 2. End-to-end unwrap_whole_scroll test with a 3-slice interior m7 dropout (CT intact!)
    ct_vol, sp_vol, umb = _make_spiral_volume(shape_zyx=(37, 128, 128), n_wraps=3, r0=16.0, pitch=11.0, sense=1)
    sp_vol[11:22, 20:50, 46:82] = 0
    res = unwrap_whole_scroll(
        ct_vol,
        sp_source=sp_vol,
        cfg=WholeScrollConfig(engine="global_k12", z_ray_stride=4, subdivide_z=False, mc_recounts=3),
        umbilicus_xyz=umb,
    )
    hb = res.diagnostics["hole_bridging"]
    assert hb["n_bridged_cells"] > 0, f"Expected interior m7 dropout to be bridged end-to-end, got {hb}"
    assert hb["n_ct_snapped"] > 0, f"Expected end-to-end bridged cells to snap onto CT crests, got {hb}"
    assert res.diagnostics["total_f_smooth"] == 0
    assert res.diagnostics["total_crossings"] == 0
    assert len(res.windings) == 3


def test_seam_adaptive_uncoarsening_and_radial_gap_guard(tmp_path: Path) -> None:
    """Verify #538 Seam-Adaptive Uncoarsening monotonically reduces exact pairwise energy by
    splitting an erroneously-merged seam super-node back into raw nodes, AND verify the
    radial-gap guard in `export_spiral_fit_constraints` splits rays across missing-sheet gaps."""
    from recto_snap.global_k12 import refine_seam_uncoarsened_k12
    from recto_snap.whole_scroll import WindingSurface

    # 1. Seam-adaptive uncoarsening:
    #    Raw nodes 0, 1 on wrap 0; raw node 2 (wrap 0) & raw node 3 (wrap 1) mistakenly grouped into
    #    ONE coarse super-node s=1 (connected by a weak pinch w=2.0), while super-node s=2 holds raw nodes 4, 5 (wrap 1).
    #    Strong rays: 0->4 (+1), 1->3 (+1), 2->5 (+1) force coarse s=1 into conflict -> seam uncoarsening expands s=1
    #    into raw 2 (turn 0) & raw 3 (turn 1), strictly dropping energy!
    n_raw = 6
    sup_of_raw = np.array([0, 0, 1, 1, 2, 2], dtype=np.int32)
    coarse_labels = np.array([0, 0, 1], dtype=np.int32)  # s=1 stuck at turn 0 -> violates ray 1->3!
    raw_len = np.full(n_raw, 1000, dtype=np.int32)
    raw_same_u = np.array([0, 1, 2, 3, 4], dtype=np.int32)
    raw_same_v = np.array([1, 2, 3, 4, 5], dtype=np.int32)
    raw_same_w = np.array([20.0, 20.0, 2.0, 20.0, 20.0], dtype=np.float32)  # 2-3 is weak pinch (2.0)!
    z0_i = np.zeros(0, dtype=np.int32)
    z0_f = np.zeros(0, dtype=np.float32)
    raw_ray_u = np.array([0, 1, 2], dtype=np.int32)
    raw_ray_v = np.array([4, 3, 5], dtype=np.int32)
    raw_ray_w_lo = np.array([32.0, 32.0, 32.0], dtype=np.float32)
    raw_ray_w_hi = np.array([4.5, 4.5, 4.5], dtype=np.float32)
    raw_ray_sc = np.array([0.95, 0.95, 0.95], dtype=np.float32)

    coarse_sym_u = np.array([0, 1], dtype=np.int32)
    coarse_sym_v = np.array([1, 2], dtype=np.int32)
    coarse_sym_w = np.array([20.0, 20.0], dtype=np.float32)
    coarse_sym_o = np.array([0, 0], dtype=np.int32)
    coarse_sym_is_br = np.zeros(2, dtype=bool)
    coarse_ray_u = np.array([0, 1], dtype=np.int32)
    coarse_ray_v = np.array([1, 2], dtype=np.int32)

    rl, _, rc, diag = refine_seam_uncoarsened_k12(
        n_raw,
        sup_of_raw,
        coarse_labels,
        raw_len=raw_len,
        raw_same_u=raw_same_u,
        raw_same_v=raw_same_v,
        raw_same_w=raw_same_w,
        raw_br_u=z0_i,
        raw_br_v=z0_i,
        raw_br_w=z0_f,
        raw_zl_u=z0_i,
        raw_zl_v=z0_i,
        raw_zl_w=z0_f,
        raw_cpx_u=z0_i,
        raw_cpx_v=z0_i,
        raw_ray_u=raw_ray_u,
        raw_ray_v=raw_ray_v,
        raw_ray_w_lo=raw_ray_w_lo,
        raw_ray_w_hi=raw_ray_w_hi,
        raw_ray_sc=raw_ray_sc,
        coarse_sym_u=coarse_sym_u,
        coarse_sym_v=coarse_sym_v,
        coarse_sym_w=coarse_sym_w,
        coarse_sym_o=coarse_sym_o,
        coarse_sym_is_bridge=coarse_sym_is_br,
        coarse_ray_u=coarse_ray_u,
        coarse_ray_v=coarse_ray_v,
        sense_global=1,
        n_recounts=5,
        band_r_refine=3,
        unary_weight=0.002,
    )
    assert diag["applied"] is True
    assert diag["e_uncoarsened_exact"] < diag["e_coarsened_exact"]
    assert rl[0] == rl[1] == rl[2], f"Wrap 0 nodes must agree: {rl}"
    assert rl[3] == rl[4] == rl[5] == rl[0] + 1, f"Wrap 1 nodes must shift to +1: {rl}"

    # 2. Radial-gap guard in export_spiral_fit_constraints:
    #    3 concentric rings at r=20 (t=0), r=32 (t=1), r=80 (t=2 -> gap 48 > max_step_dist_vox=30!).
    #    Must split so (t=0, t=1) is emitted as a pair while (t=1, t=2) across the 48-vox gap is split!
    umb = np.array([[100.0, 100.0, 0.0], [100.0, 100.0, 32.0]], dtype=np.float64)
    ang = np.linspace(0.0, 2.0 * np.pi, 65)
    zs = np.array([0.0, 16.0, 32.0])
    windings = []
    for t_i, rad in ((0, 20.0), (1, 32.0), (2, 80.0)):
        pts = np.zeros((3, 65, 3), dtype=np.float64)
        for ri, zv in enumerate(zs):
            pts[ri, :, 0] = 100.0 + rad * np.cos(ang)
            pts[ri, :, 1] = 100.0 + rad * np.sin(ang)
            pts[ri, :, 2] = zv
        windings.append(
            WindingSurface(
                winding_index=t_i,
                name=f"w{t_i:03d}",
                mesh_uuid=f"u-{t_i}",
                points_xyz=pts,
                valid=np.ones((3, 65), dtype=bool),
                normals=np.zeros((3, 65, 3), dtype=np.float64),
                confidence=np.ones((3, 65), dtype=np.float32),
                certificate=np.full((3, 65), 95.0, dtype=np.float32),
                step_u_vox=4.0,
                step_v_vox=16.0,
                voxel_um=9.0,
                area_cm2=1.0,
            )
        )
    out_json = tmp_path / "rel_gap.json"
    info = export_spiral_fit_constraints(windings, umb, 1, out_json, min_cert=85.0, z_step=16, n_rays=8, max_step_dist_vox=30.0)
    assert info["n_pairs"] > 0
    data = json.loads(out_json.read_text(encoding="utf-8"))
    for col in data["collections"].values():
        w_vals = [pt["wind_a"] for pt in col["points"].values()]
        assert 2.0 not in w_vals, f"Radial-gap guard failed to split across 48-vox gap: {w_vals}"


def test_pcl_adaptive_min_step_and_min_run_len_and_strict_zero_crossings(tmp_path: Path) -> None:
    """Verify #551 Caveat A1 (default min_cert=90, adaptive [min_dr, max_dr] rejecting tight pinched steps
    < 0.70*pitch_eff, and default min_run_len=3 on >=8-wrap scrolls filtering 2-point stubs) AND
    Caveat A2 (strict `total_crossings == 0` pruning in `_enforce_disjoint_windings_and_audit`)."""
    from recto_snap.whole_scroll import _enforce_disjoint_windings_and_audit, enforce_smooth_normal_positivity

    # 1. Caveat A1: 9 rings (so default min_run_len=3 applies!):
    #    - Rings 0,1,2,3 at r=30,45,60,75 (clean 15-vox pitch -> 4-point run emitted!)
    #    - Ring 4 at r=80 (tight 5-vox pinch from ring 3 -> dr=5 < 0.70*15=10.5 -> splits!)
    #    - Ring 5 at r=85 (tight 5-vox pinch from ring 4 -> Ring 4 isolated; starts [5, 6] 2-point stub!)
    #    - Ring 6 at r=100 (dr=15 from ring 5 -> [5, 6] is a 2-point stub -> filtered out by min_run_len=3!)
    #    - Ring 7 at r=115 low-cert (87.0 < default 90.0 -> filtered out!)
    #    - Ring 8 at r=130 (isolated -> filtered out!)
    umb = np.array([[200.0, 200.0, 0.0], [200.0, 200.0, 32.0]], dtype=np.float64)
    ang = np.linspace(0.0, 2.0 * np.pi, 97)
    zs = np.array([0.0, 16.0, 32.0])
    specs = [
        (0, 30.0, 95.0),
        (1, 45.0, 95.0),
        (2, 60.0, 95.0),
        (3, 75.0, 95.0),
        (4, 80.0, 95.0),
        (5, 85.0, 95.0),
        (6, 100.0, 95.0),
        (7, 115.0, 87.0),
        (8, 130.0, 95.0),
    ]
    ws_pcl = []
    for t_i, rad, cert_v in specs:
        pts = np.zeros((3, 97, 3), dtype=np.float64)
        for ri, zv in enumerate(zs):
            pts[ri, :, 0] = 200.0 + rad * np.cos(ang)
            pts[ri, :, 1] = 200.0 + rad * np.sin(ang)
            pts[ri, :, 2] = zv
        ws_pcl.append(
            WindingSurface(
                winding_index=t_i,
                name=f"w{t_i:03d}",
                mesh_uuid=f"u-{t_i}",
                points_xyz=pts,
                valid=np.ones((3, 97), dtype=bool),
                normals=np.zeros((3, 97, 3), dtype=np.float64),
                confidence=np.ones((3, 97), dtype=np.float32),
                certificate=np.full((3, 97), cert_v, dtype=np.float32),
                step_u_vox=4.0,
                step_v_vox=16.0,
                voxel_um=9.0,
                area_cm2=1.0,
            )
        )
    out_p = tmp_path / "rel_a1.json"
    info = export_spiral_fit_constraints(ws_pcl, umb, 1, out_p, z_step=16, n_rays=8, est_pitch_vox=15.0)
    assert info["min_cert"] == 90.0
    assert info["min_run_len"] == 3
    assert info["n_pairs"] > 0
    data = json.loads(out_p.read_text(encoding="utf-8"))
    for col in data["collections"].values():
        w_vals = [float(pt["wind_a"]) for pt in col["points"].values()]
        assert len(w_vals) >= 3, f"Expected min_run_len=3, got {w_vals}"
        # Tight pinch (4), isolated 2-point stub (5, 6), and cert=87 < 90 (7) must NOT appear!
        assert 4.0 not in w_vals and 5.0 not in w_vals and 6.0 not in w_vals and 7.0 not in w_vals

    # 2. Caveat A2: synthetic crossing where inner sheet w0 bulges PAST outer sheet w1 ->
    #    `_enforce_disjoint_windings_and_audit(..., reindex=False)` strictly enforces total_crossings == 0!
    h_g, w_g = 7, 15
    xs = np.arange(w_g, dtype=np.float64) * 6.0
    zv = np.arange(h_g, dtype=np.float64) * 4.0
    p0 = np.zeros((h_g, w_g, 3), dtype=np.float64)
    p1 = np.zeros((h_g, w_g, 3), dtype=np.float64)
    for r in range(h_g):
        for c in range(w_g):
            p0[r, c] = [xs[c], 40.0 + (18.0 if (2 <= r <= 4 and 6 <= c <= 8) else 0.0), zv[r]]
            p1[r, c] = [xs[c], 54.0, zv[r]]
    v0 = np.ones((h_g, w_g), dtype=bool)
    v1 = np.ones((h_g, w_g), dtype=bool)
    p0, v0, n0, _ = enforce_smooth_normal_positivity(p0, v0, 6.0, 4.0, max_edge_factor=4.0, allow_inpaint=False)
    p1, v1, n1, _ = enforce_smooth_normal_positivity(p1, v1, 6.0, 4.0, max_edge_factor=4.0, allow_inpaint=False)
    # Orient normals toward +y (from w0 to w1)
    if float(np.median(n0[v0, 1])) < 0.0:
        p0, v0, n0 = p0[:, ::-1].copy(), v0[:, ::-1].copy(), -n0[:, ::-1].copy()
    if float(np.median(n1[v1, 1])) < 0.0:
        p1, v1, n1 = p1[:, ::-1].copy(), v1[:, ::-1].copy(), -n1[:, ::-1].copy()
    w0 = WindingSurface(
        winding_index=10, name="w010", mesh_uuid="u10", points_xyz=p0, valid=v0, normals=n0,
        confidence=np.ones((h_g, w_g), dtype=np.float32), certificate=np.full((h_g, w_g), 95.0, dtype=np.float32),
        step_u_vox=6.0, step_v_vox=4.0, voxel_um=9.0, area_cm2=1.0,
    )
    w1 = WindingSurface(
        winding_index=11, name="w011", mesh_uuid="u11", points_xyz=p1, valid=v1, normals=n1,
        confidence=np.ones((h_g, w_g), dtype=np.float32), certificate=np.full((h_g, w_g), 95.0, dtype=np.float32),
        step_u_vox=6.0, step_v_vox=4.0, voxel_um=9.0, area_cm2=1.0,
    )
    cfg = WholeScrollConfig(voxel_um=9.0, max_edge_factor=4.0, max_workers=2)
    cur_w, tot_cross, _, coll_r = _enforce_disjoint_windings_and_audit(
        [w0, w1], est_pitch=14.0, cfg=cfg, scroll="synth_cross", volume_id="v0", reindex=False
    )
    assert tot_cross == 0, f"Expected strictly 0 crossings, got {tot_cross}"
    assert coll_r == 0.0
    assert [w.winding_index for w in cur_w] == [10, 11], "reindex=False must preserve exact turn indices"


def test_coarsening_adaptive_and_pass3_enforces_target_max_super() -> None:
    """Verify adaptive coarsening + Pass-3 hierarchical super-node merge strictly enforce
    `n_super <= target_max_super` with `ray_self_loops == 0`, `cut_self_loops == 0`,
    zero merges across pinch/tear-bridge edges, and zero behavior change on small graphs."""
    # Build a 40-slice x 6-wrap x 24-node/wrap spiral graph (5,760 raw nodes) with realistic
    # strong same edges (16.0), one pinch edge (2.0), one tear bridge, +x cut edges, Z-links (14.0),
    # and across-wrap radial rays.
    n_zs, n_wraps, n_seg_w = 40, 6, 24
    n_per_slice = n_wraps * n_seg_w
    n_raw = n_zs * n_per_slice
    raw_z = np.repeat(np.arange(n_zs, dtype=np.int32), n_per_slice)
    raw_len = np.full(n_raw, 48, dtype=np.int32)

    thetas = np.linspace(0.05, 2.0 * math.pi - 0.05, n_seg_w, dtype=np.float64)
    raw_mid = np.empty((n_raw, 2), dtype=np.float32)
    raw_nrm = np.empty((n_raw, 2), dtype=np.float32)
    for w in range(n_wraps):
        rad = 120.0 + 18.0 * (w + thetas / (2.0 * math.pi))
        yy = (500.0 + rad * np.sin(thetas)).astype(np.float32)
        xx = (500.0 + rad * np.cos(thetas)).astype(np.float32)
        ny = np.sin(thetas).astype(np.float32)
        nx = np.cos(thetas).astype(np.float32)
        for zi in range(n_zs):
            b0 = zi * n_per_slice + w * n_seg_w
            raw_mid[b0 : b0 + n_seg_w, 0] = yy
            raw_mid[b0 : b0 + n_seg_w, 1] = xx
            raw_nrm[b0 : b0 + n_seg_w, 0] = ny
            raw_nrm[b0 : b0 + n_seg_w, 1] = nx

    # Family A same-sheet edges along each wrap (except a pinch between seg 5-6 on wrap 0
    # and a tear bridge between seg 11-12 on wrap 1)
    su_l, sv_l, sw_l = [], [], []
    cu_l, cv_l = [], []
    bu_l, bv_l = [], []
    ru_l, rv_l = [], []
    zu_l, zv_l, zw_l = [], [], []
    for zi in range(n_zs):
        sb = zi * n_per_slice
        for w in range(n_wraps):
            wb = sb + w * n_seg_w
            for s in range(n_seg_w - 1):
                u, v = wb + s, wb + s + 1
                if w == 0 and s == 5:
                    su_l.append(u); sv_l.append(v); sw_l.append(2.0)  # weak pinch -> must NOT merge
                elif w == 1 and s == 11:
                    bu_l.append(u); bv_l.append(v)  # tear bridge -> must NOT merge
                else:
                    su_l.append(u); sv_l.append(v); sw_l.append(16.0)
            # +x cut edge from end of wrap w to start of wrap w+1
            if w + 1 < n_wraps:
                cu_l.append(wb + n_seg_w - 1)
                cv_l.append(sb + (w + 1) * n_seg_w)
                # Across-wrap radial rays from wrap w to wrap w+1
                for s in range(n_seg_w):
                    ru_l.append(wb + s)
                    rv_l.append(sb + (w + 1) * n_seg_w + s)
        # Vertical Z-links to zi + 1
        if zi + 1 < n_zs:
            nb = (zi + 1) * n_per_slice
            for k in range(n_per_slice):
                zu_l.append(sb + k)
                zv_l.append(nb + k)
                zw_l.append(14.0)

    raw_same_u = np.asarray(su_l, dtype=np.int32)
    raw_same_v = np.asarray(sv_l, dtype=np.int32)
    raw_same_w = np.asarray(sw_l, dtype=np.float32)
    raw_zl_u = np.asarray(zu_l, dtype=np.int32)
    raw_zl_v = np.asarray(zv_l, dtype=np.int32)
    raw_zl_w = np.asarray(zw_l, dtype=np.float32)
    raw_ray_u = np.asarray(ru_l, dtype=np.int32)
    raw_ray_v = np.asarray(rv_l, dtype=np.int32)
    raw_cut_u = np.asarray(cu_l, dtype=np.int32)
    raw_cut_v = np.asarray(cv_l, dtype=np.int32)
    raw_br_u = np.asarray(bu_l, dtype=np.int32)
    raw_br_v = np.asarray(bv_l, dtype=np.int32)

    # 1. Small/gate regime (`n_raw <= target_max_super * 12` and `n_super <= target_max_super`):
    #    default eff_zb & eff_arc remain strictly unchanged, adaptive_iters == 0, pass3_merges == 0.
    _, n_s_small, d_small = coarsen_global_graph_to_supernodes(
        n_raw, raw_z, raw_mid, raw_len,
        raw_same_u, raw_same_v, raw_same_w,
        raw_zl_u, raw_zl_v, raw_zl_w,
        raw_ray_u, raw_ray_v, raw_cut_u, raw_cut_v,
        raw_bridge_u=raw_br_u, raw_bridge_v=raw_br_v, raw_nrm=raw_nrm,
        dz_stride=8, z_block_vox=48, max_arc_px=128.0,
        target_max_super=36_000, n_zs=n_zs, min_merge_same_w=14.0, min_merge_normal_dot=0.94,
    )
    assert d_small["eff_z_block_vox"] == 48
    assert d_small["eff_max_arc_px"] == 128.0
    assert d_small["adaptive_iters"] == 0
    assert d_small["pass3_merges"] == 0
    assert d_small["ray_self_loops"] == 0
    assert d_small["cut_self_loops"] == 0
    assert n_s_small > 120

    # 2. Adaptive scaling brings 5,760 raw nodes under target_cap = 80 with zero self-loops:
    target_adapt = 80
    sup_ad, n_s_ad, d_ad = coarsen_global_graph_to_supernodes(
        n_raw, raw_z, raw_mid, raw_len,
        raw_same_u, raw_same_v, raw_same_w,
        raw_zl_u, raw_zl_v, raw_zl_w,
        raw_ray_u, raw_ray_v, raw_cut_u, raw_cut_v,
        raw_bridge_u=raw_br_u, raw_bridge_v=raw_br_v, raw_nrm=raw_nrm,
        dz_stride=8, z_block_vox=48, max_arc_px=128.0,
        target_max_super=target_adapt, n_zs=n_zs, min_merge_same_w=14.0, min_merge_normal_dot=0.94,
    )
    assert n_s_ad <= target_adapt, f"Expected n_super <= {target_adapt}, got {n_s_ad} ({d_ad})"
    assert d_ad["ray_self_loops"] == 0
    assert d_ad["cut_self_loops"] == 0
    assert np.all(sup_ad[raw_br_u] != sup_ad[raw_br_v]), "Adaptive coarsen must never merge across tear bridges!"

    # 3. Tight budget below Pass 1+2's 0.94 normal-dot floor forces Pass-3 hierarchical merges
    #    (normal_dot >= 0.85) down to <= 55 super-nodes with strict zero ray/cut self-loops & zero pinch/bridge merges:
    target_cap = 55
    sup_p3, n_s_p3, d_p3 = coarsen_global_graph_to_supernodes(
        n_raw, raw_z, raw_mid, raw_len,
        raw_same_u, raw_same_v, raw_same_w,
        raw_zl_u, raw_zl_v, raw_zl_w,
        raw_ray_u, raw_ray_v, raw_cut_u, raw_cut_v,
        raw_bridge_u=raw_br_u, raw_bridge_v=raw_br_v, raw_nrm=raw_nrm,
        dz_stride=8, z_block_vox=48, max_arc_px=128.0,
        target_max_super=target_cap, n_zs=n_zs, min_merge_same_w=14.0, min_merge_normal_dot=0.94,
    )
    assert n_s_p3 <= target_cap, f"Expected n_super <= {target_cap}, got {n_s_p3} ({d_p3})"
    assert d_p3["pass3_merges"] > 0, f"Expected Pass-3 merges to fire, got {d_p3}"
    assert d_p3["ray_self_loops"] == 0
    assert d_p3["cut_self_loops"] == 0
    # Verify tear-bridge endpoints and pinch endpoints NEVER merged
    assert np.all(sup_p3[raw_br_u] != sup_p3[raw_br_v]), "Pass-3 must never merge across tear bridges!"
    pinch_m = raw_same_w < 9.0
    assert np.all(sup_p3[raw_same_u[pinch_m]] != sup_p3[raw_same_v[pinch_m]]), "Must never merge across pinch edges!"


def test_audit_parallel_two_phase_preserves_float32_and_invariants() -> None:
    """Verify two-phase parallel `_enforce_disjoint_windings_and_audit` preserves `float32`,
    remaps `dirty_set` accurately across emptied-winding compaction, keeps `reindex=False` turn IDs,
    and guarantees `total_crossings == 0`, `f_smooth == 0`, `jacobian_flips == 0`, `long_edges == 0`."""
    from recto_snap.isosurface import count_smooth_normal_flips, enforce_smooth_normal_positivity
    from recto_snap.whole_scroll import (
        _enforce_disjoint_windings_and_audit,
        _measure_across_normal_collision_rate,
    )

    h_g, w_g = 12, 24
    xs = np.arange(w_g, dtype=np.float32) * 5.0
    zs = np.arange(h_g, dtype=np.float32) * 4.0
    xg, zg = np.meshgrid(xs, zs)

    def _mk_f32_winding(turn_id: int, y_grid: np.ndarray) -> WindingSurface:
        pts = np.stack([xg, y_grid.astype(np.float32), zg], axis=-1).astype(np.float32)
        val = np.ones((h_g, w_g), dtype=bool)
        p_s, v_s, n_s, sm_d = enforce_smooth_normal_positivity(
            pts, val, 5.0, 4.0, max_edge_factor=4.0, allow_inpaint=False
        )
        if float(np.median(n_s[v_s, 1])) < 0.0:
            p_s = np.ascontiguousarray(p_s[:, ::-1, :])
            v_s = np.ascontiguousarray(v_s[:, ::-1])
            n_s = np.ascontiguousarray(-n_s[:, ::-1, :])
        ws = WindingSurface(
            winding_index=turn_id,
            name=f"w{turn_id:03d}",
            mesh_uuid=f"u-{turn_id}",
            points_xyz=p_s.astype(np.float32),
            valid=v_s,
            normals=n_s.astype(np.float32),
            confidence=np.ones((h_g, w_g), dtype=np.float32),
            certificate=np.full((h_g, w_g), 95.0, dtype=np.float32),
            step_u_vox=5.0,
            step_v_vox=4.0,
            voxel_um=9.0,
            area_cm2=1.0,
        )
        ws.diagnostics.update(sm_d)
        return ws

    # 8 windings with turn IDs [10..17]:
    # - w10 has a crossing bulge past w11 (+18 vox)
    # - w12 is completely co-planar/colliding with w13 (within 1.0 vox) -> emptied & compacted!
    # - w14 has a < 4 vox near-collision patch with w15
    # - w15 has a crossing bulge past w16
    base_ys = [20.0, 34.0, 48.0, 49.0, 64.0, 78.0, 92.0, 106.0]
    ws_in: list[WindingSurface] = []
    for k, (tid, y0) in enumerate(zip(range(10, 18), base_ys)):
        yg = np.full((h_g, w_g), y0, dtype=np.float32)
        if tid == 10:
            yg[3:8, 8:14] += 18.0  # crosses past w11 (y=34)
        elif tid == 14:
            yg[4:7, 10:15] += 12.0  # within 2 vox of w15 (y=78)
        elif tid == 15:
            yg[2:6, 5:10] += 17.0  # crosses past w16 (y=92)
        ws_in.append(_mk_f32_winding(tid, yg))

    pre_coll = _measure_across_normal_collision_rate(ws_in, thick_vox=4.0, workers=4)
    assert pre_coll > 0.10, f"Expected substantial pre-audit collisions, got {pre_coll}"

    cfg = WholeScrollConfig(voxel_um=9.0, max_edge_factor=4.0, max_workers=4, max_ram_gb=16.0)
    cur_w, tot_cross, _, coll_r = _enforce_disjoint_windings_and_audit(
        ws_in, est_pitch=14.0, cfg=cfg, scroll="synth_f32_par", volume_id="v0", reindex=False
    )

    assert tot_cross == 0, f"Expected 0 crossings, got {tot_cross}"
    assert coll_r == 0.0, f"Expected 0.0 collision rate, got {coll_r}"
    # Standalone collision check (without cached w_trees) must match 0.0 too
    assert _measure_across_normal_collision_rate(cur_w, thick_vox=4.0, workers=4) == 0.0
    # w12 was completely colliding with w13 so it must be compacted while preserving all other turn IDs!
    surv_ids = [w.winding_index for w in cur_w]
    assert 12 not in surv_ids, f"Fully overlapping w12 should have been compacted, got {surv_ids}"
    assert surv_ids == [10, 11, 13, 14, 15, 16, 17], f"reindex=False turn IDs corrupted: {surv_ids}"
    for w in cur_w:
        assert w.points_xyz.dtype == np.float32, f"Expected float32 points_xyz on {w.name}, got {w.points_xyz.dtype}"
        assert w.normals.dtype == np.float32, f"Expected float32 normals on {w.name}, got {w.normals.dtype}"
        assert int(w.diagnostics.get("f_smooth", 0)) == 0
        assert int(w.diagnostics.get("jacobian_flips", 0)) == 0
        assert int(w.diagnostics.get("long_edges", 0)) == 0
        nf, nj, _ = count_smooth_normal_flips(w.points_xyz, w.valid, sigma_cells=float(cfg.normal_smooth_cells))
        assert nf == 0 and nj == 0, f"Residual smooth flips on {w.name}: nf={nf}, nj={nj}"


