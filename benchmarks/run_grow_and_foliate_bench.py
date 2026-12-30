"""Benchmark: Zero-Training Single-Seed Sheet Growth & Multi-Winding Foliation (`ScrollFoliate` v1.0).

Strictly standalone (uses ``recto_snap._standalone_io``; zero ``shared.*`` imports).
ZERO leakage: ``grow_sheet_from_seed``, ``grow_sheet_streamline_baseline``, and
``foliate_windings`` never see target ground-truth meshes, ``ink-3d.zarr``, or
``inklabels.zarr``. EVERY crop on an eligible Grand Prize scroll calls
``assert_crop_allowed(...)`` fail-closed before reading CT, and zero ink detection
is ever performed on eligible scrolls.

Three suites in one reproducible benchmark:
  Part A — Single-Seed Geodesic Front Marching across 4 Scrolls (streamline baseline vs grow_sheet_from_seed):
    1. PHerc0175A (20250521115057, 8.640 um) official VC3D seed (5826.711426, 5268.912109, 6671.941406)
    2. PHerc0139  (20260102150214, 2.399 um) w025 seed (11852.69, 13089.92, 8651.13)
    3. PHerc0211  (20250821151803, 9.362 um) non-reserved seed (3068.89, 3566.84, 8408.16)
    4. PHerc0358  (20261223203033, 9.362 um) Dec 23 .vcd3d.zarr non-reserved seed (5236.0, 3776.0, 6304.0)

  Part B — Real 6-Wrap Multi-Winding Foliation on PHerc0139 w025 -> w030 (7 regions, 35 hops):
    7 visually verified, non-overlapping regions (min pairwise 3D dist = 1481.2 vox = 3.55 mm;
    zig-zagged (280,120) excluded), starting ONLY from w025 (plus a 1-click seed-only variant on r0).
    Compares: constant_pitch, greedy_villa_scaled, greedy_recto_snap, and foliate_windings
    against ALL 5 published ground-truth traces w026..w030.

  Part C — Unsegmented (segs=0) Eligible Grand Prize Scrolls on Dec 23 .vcd3d.zarr:
    1-click grow + 6-winding foliation (strictly geometry/fiber metrics — ZERO ink detection!) on:
    1. PHerc0358 Dec 23 (20261223203033, 9.362 um, z=[6144, 6528) < reserved 9802)
    2. PHerc0125 Dec 23 (20261223220532, 9.362 um, z=[7424, 7808) < reserved 13913)

Outputs:
  - results/grow_4scroll_{streamline_baseline,grow_sheet_from_seed}.json
  - results/foliate_w25_w30_{constant_pitch,greedy_villa_scaled,greedy_recto_snap,foliate_windings}.json
  - results/foliate_dec23_unsegmented.json
  - results/grow_and_foliate_summary.json
  - results/grow_and_foliate_arrays.npz
  - outputs/pherc0175a_grown.tifxyz/
  - outputs/pherc0139_foliated_stack/
  - outputs/pherc0358_dec23_foliated_stack/
  - outputs/pherc0125_dec23_foliated_stack/
"""

from __future__ import annotations

import gc
import json
import math
import shutil
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
from scipy import ndimage
from scipy.spatial import cKDTree

TRACK_ROOT = Path(__file__).resolve().parents[1]
VC_ROOT = TRACK_ROOT.parents[1]
VILLA_LASAGNA = VC_ROOT.parent / ".vesuvius-cache" / "villa" / "lasagna"

for p in (str(TRACK_ROOT), str(VILLA_LASAGNA)):
    if p not in sys.path:
        sys.path.insert(0, p)

import offset_ct_snap as ocs  # noqa: E402

from recto_snap import (  # noqa: E402
    FoliateConfig,
    GrowConfig,
    SnapConfig,
    TensorFrameField,
    compute_smooth_normals,
    densify_grid,
    estimate_winding_pitch_field,
    evaluate_surface,
    foliate_windings,
    grow_sheet_from_seed,
    grow_sheet_streamline_baseline,
    grow_sheet_wavefront,
    read_ct_crop_concurrent,
    render_surface_texture,
    snap_surface,
)
from recto_snap._standalone_io import (  # noqa: E402
    S3ZarrClient,
    TifxyzMesh,
    assert_crop_allowed,
    fetch_tifxyz_from_s3,
    get_reserved_z_range,
    read_tifxyz,
    write_tifxyz,
)

OUTPUTS_DIR = TRACK_ROOT / "outputs"
RESULTS_DIR = TRACK_ROOT / "results"

# ---------------------------------------------------------------------------
# Part A: Single-seed grow specs across 4 scrolls
# ---------------------------------------------------------------------------
GROW_SPECS: list[dict[str, Any]] = [
    {
        "scroll_key": "PHerc0175A",
        "scroll": "PHerc0175A",
        "volume_id": "20250521115057",
        "voxel_um": 8.640,
        "zarr_path": "PHerc0175A/volumes/20250521115057-8.640um-1.2m-116keV-masked.zarr/",
        "seed_xyz": [5826.711426, 5268.912109, 6671.941406],
        "seed_note": "Official VC3D seed",
        "crop_lo_xyz": [5504, 4992, 6400],
        "crop_hi_xyz": [6144, 5632, 6912],
        "generations": 20,
        "step_vox": 12.0,
    },
    {
        "scroll_key": "PHerc0139_2um",
        "scroll": "PHerc0139",
        "volume_id": "20260102150214",
        "voxel_um": 2.399,
        "zarr_path": "PHerc0139/volumes/20260102150214-2.399um-0.2m-78keV-masked.zarr/",
        "seed_xyz": [11852.69, 13089.92, 8651.13],
        "seed_note": "Published w025 interior point",
        "crop_lo_xyz": [11520, 12736, 8448],
        "crop_hi_xyz": [12160, 13376, 8832],
        "generations": 18,
        "step_vox": 8.0,
    },
    {
        "scroll_key": "PHerc0211_orig",
        "scroll": "PHerc0211",
        "volume_id": "20250821151803",
        "voxel_um": 9.362,
        "zarr_path": "PHerc0211/volumes/20250821151803-9.362um-1.2m-113keV-masked.zarr/",
        "seed_xyz": [3068.89, 3566.84, 8408.16],
        "seed_note": "Non-reserved lower-2/3 z seed (z < 12944)",
        "crop_lo_xyz": [2816, 3328, 8192],
        "crop_hi_xyz": [3328, 3840, 8704],
        "generations": 16,
        "step_vox": 8.0,
    },
    {
        "scroll_key": "PHerc0358_dec23",
        "scroll": "PHerc0358",
        "volume_id": "20261223203033",
        "voxel_um": 9.362,
        "zarr_path": "PHerc0358/volumes/20261223203033-9.362um-1.2m-113keV-vctomo-pag1000-masked-fast-q1-c64-v0.3.2.vcd3d.zarr/",
        "seed_xyz": [5236.0, 3776.0, 6304.0],
        "seed_note": "Unsegmented Dec 23 .vcd3d.zarr non-reserved seed (z < 9802)",
        "crop_lo_xyz": [5056, 3584, 6144],
        "crop_hi_xyz": [5440, 3968, 6528],
        "generations": 14,
        "step_vox": 7.0,
    },
]

# ---------------------------------------------------------------------------
# Part B: 7 visually verified PHerc0139 w025..w030 consecutive 6-wrap regions
# ---------------------------------------------------------------------------
PHERC0139_SCROLL = "PHerc0139"
PHERC0139_VOL_ID = "20260102150214"
PHERC0139_VOXEL_UM = 2.399
PHERC0139_ZARR = "PHerc0139/volumes/20260102150214-2.399um-0.2m-78keV-masked.zarr/"
PHERC0139_DENSE_STEP = 4.0

WINDING_PATHS: dict[str, str] = {
    "w025": "PHerc0139/segments/20250108000000-w025_2025010863/mesh/20250108000000-on-20260102150214-2.399um.tifxyz/",
    "w026": "PHerc0139/segments/20250108000001-w026_2025010854/mesh/20250108000001-on-20260102150214-2.399um.tifxyz/",
    "w027": "PHerc0139/segments/20250108000002-w027_2025010845/mesh/20250108000002-on-20260102150214-2.399um.tifxyz/",
    "w028": "PHerc0139/segments/20250108000003-w028_2025010836/mesh/20250108000003-on-20260102150214-2.399um.tifxyz/",
    "w029": "PHerc0139/segments/20250108000004-w029_2025010827/mesh/20250108000004-on-20260102150214-2.399um.tifxyz/",
    "w030": "PHerc0139/segments/20250108000005-w030_2025010818/mesh/20250108000005-on-20260102150214-2.399um.tifxyz/",
}

# All >= 1481 vox (3.55 mm) pairwise apart; excluded zig-zagged (280,120).
FOLIATE_REGIONS: list[tuple[str, int, int, int, int, float]] = [
    ("r0_120_120", 122, 122, 12, 12, -1.0),
    ("r1_120_680", 122, 682, 12, 12, -1.0),
    ("r2_120_840", 122, 842, 12, 12, -1.0),
    ("r3_200_680", 202, 682, 12, 12, -1.0),
    ("r4_200_760", 202, 762, 12, 12, -1.0),
    ("r5_280_760", 282, 762, 12, 12, -1.0),
    ("r6_360_200", 362, 202, 12, 12, -1.0),
]

# ---------------------------------------------------------------------------
# Part C: Unsegmented (segs=0) Dec 23 .vcd3d.zarr scrolls (geometry/fiber ONLY)
# ---------------------------------------------------------------------------
DEC23_UNSEG_SPECS: list[dict[str, Any]] = [
    {
        "scroll": "PHerc0358",
        "volume_id": "20261223203033",
        "voxel_um": 9.362,
        "zarr_path": "PHerc0358/volumes/20261223203033-9.362um-1.2m-113keV-vctomo-pag1000-masked-fast-q1-c64-v0.3.2.vcd3d.zarr/",
        "seed_xyz": [5236.0, 3776.0, 6304.0],
        "crop_lo_xyz": [5056, 3584, 6144],
        "crop_hi_xyz": [5440, 3968, 6528],
        "generations": 10,
        "step_vox": 6.0,
        "n_minus": 2,
        "n_plus": 3,
        "out_dir": "pherc0358_dec23_foliated_stack",
    },
    {
        "scroll": "PHerc0125",
        "volume_id": "20261223220532",
        "voxel_um": 9.362,
        "zarr_path": "PHerc0125/volumes/20261223220532-9.362um-1.2m-113keV-vctomo-pag1000-masked-fast-q1-c64-v0.3.2.vcd3d.zarr/",
        "seed_xyz": [5312.0, 4506.0, 7584.0],
        "crop_lo_xyz": [5120, 4288, 7424],
        "crop_hi_xyz": [5504, 4672, 7808],
        "generations": 10,
        "step_vox": 6.0,
        "n_minus": 2,
        "n_plus": 3,
        "out_dir": "pherc0125_dec23_foliated_stack",
    },
]


def _villa_scaled_params(voxel_um: float, reach_um: float = 120.0) -> dict[str, Any]:
    p = dict(ocs.PARAMS)
    s = 2.4 / float(voxel_um)
    p["reach_vox"] = max(12, int(round(reach_um / float(voxel_um))))
    p["anchor_snap_vox"] = max(2.0, 6.0 * s)
    p["follow_tol_vox"] = max(2.0, 6.0 * s)
    p["island_step_vox"] = max(2.0, 6.0 * s)
    p["consensus_tol_vox"] = max(2.0, 6.0 * s)
    p["recover_tol_vox"] = max(3.0, 12.0 * s)
    return p


def _save_and_verify_tifxyz(
    out_dir: Path,
    pts_xyz: np.ndarray,
    valid: np.ndarray,
    step_vox: float,
    meta_extra: dict[str, Any],
) -> dict[str, Any]:
    if out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.parent.mkdir(parents=True, exist_ok=True)
    v = np.asarray(valid, dtype=bool) & np.isfinite(pts_xyz).all(axis=-1)
    scale_val = 1.0 / max(float(step_vox), 1e-6)
    x = np.where(v, pts_xyz[..., 0], -1.0).astype(np.float32)
    y = np.where(v, pts_xyz[..., 1], -1.0).astype(np.float32)
    z = np.where(v, pts_xyz[..., 2], -1.0).astype(np.float32)
    mask = np.where(v, 255, 0).astype(np.uint8)
    meta = {"format": "tifxyz", "type": "seg", "scale": [scale_val, scale_val], **meta_extra}
    mesh = TifxyzMesh(x=x, y=y, z=z, mask=mask, meta=meta)
    write_tifxyz(mesh, out_dir)
    # Exact round-trip readback verification
    rb = read_tifxyz(out_dir)
    rb_v = rb.valid_mask()
    mask_exact = bool(np.array_equal(rb_v, v))
    max_abs_err = float(np.max(np.abs(rb.coords_xyz()[v] - mesh.coords_xyz()[v]))) if v.any() else 0.0
    return {
        "path": str(out_dir.relative_to(TRACK_ROOT)),
        "shape": [int(v.shape[0]), int(v.shape[1])],
        "valid_vertices": int(v.sum()),
        "roundtrip_mask_exact": mask_exact,
        "roundtrip_max_abs_err_vox": max_abs_err,
        "roundtrip_ok": bool(mask_exact and max_abs_err <= 1e-5),
    }


def _save_and_verify_stack(
    stack_dir: Path,
    layers_xyz: list[np.ndarray],
    valids: list[np.ndarray],
    layer_offsets: list[int],
    step_vox: float,
    meta_extra: dict[str, Any],
    report: dict[str, Any],
) -> dict[str, Any]:
    if stack_dir.exists():
        shutil.rmtree(stack_dir)
    stack_dir.mkdir(parents=True, exist_ok=True)
    checks = []
    for k, (pts, val, off) in enumerate(zip(layers_xyz, valids, layer_offsets)):
        tag = f"wrap_{k:02d}_off{off:+d}.tifxyz"
        ck = _save_and_verify_tifxyz(
            stack_dir / tag,
            pts,
            val,
            step_vox,
            {**meta_extra, "layer_index": int(k), "layer_offset": int(off)},
        )
        checks.append(ck)
    rep = {**report, "layers": checks, "all_roundtrip_ok": all(c["roundtrip_ok"] for c in checks)}
    (stack_dir / "foliation_report.json").write_text(json.dumps(rep, indent=2) + "\n", encoding="utf-8")
    return {"path": str(stack_dir.relative_to(TRACK_ROOT)), "n_layers": len(checks), "all_roundtrip_ok": rep["all_roundtrip_ok"]}


def _compute_layer_crossings(layers_xyz: list[np.ndarray], valids: list[np.ndarray], normals: list[np.ndarray]) -> dict[str, Any]:
    cross = 0
    pairs = 0
    min_sep = float("inf")
    for m in range(len(layers_xyz) - 1):
        both = valids[m] & valids[m + 1] & np.isfinite(layers_xyz[m]).all(axis=-1) & np.isfinite(layers_xyz[m + 1]).all(axis=-1)
        if not both.any():
            continue
        sep = np.einsum("ijk,ijk->ij", layers_xyz[m + 1] - layers_xyz[m], normals[m])[both]
        cross += int(np.sum(sep <= 0.0))
        pairs += int(sep.size)
        min_sep = min(min_sep, float(np.min(sep)))
    return {
        "crossing_vertex_count": int(cross),
        "total_adjacent_pairs": int(pairs),
        "min_inter_sheet_sep_vox": float(min_sep) if math.isfinite(min_sep) else None,
    }


def _extract_xsec_image(
    pts_base: np.ndarray,
    n_base: np.ndarray,
    vol_zyx: np.ndarray,
    origin_xyz: np.ndarray,
    us: np.ndarray,
    ss: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    mr = pts_base.shape[0] // 2
    ctr = pts_base[mr, pts_base.shape[1] // 2]
    t_u = pts_base[mr, -1] - pts_base[mr, 0]
    t_u = t_u / max(float(np.linalg.norm(t_u)), 1e-12)
    n_c = n_base[mr, pts_base.shape[1] // 2]
    n_c = n_c / max(float(np.linalg.norm(n_c)), 1e-12)
    uu, ss_g = np.meshgrid(us, ss)
    pts = ctr + uu[..., None] * t_u + ss_g[..., None] * n_c
    rel = pts - origin_xyz
    img = ndimage.map_coordinates(vol_zyx, [rel[..., 2], rel[..., 1], rel[..., 0]], order=1, mode="nearest", prefilter=False)
    return img.astype(np.uint8), ctr, np.stack([t_u, n_c], axis=0)


def _score_foliation_arm(
    layers_xyz: list[np.ndarray],
    valids: list[np.ndarray],
    raw_w25: np.ndarray,
    normals_ref: list[np.ndarray],
    vol_zyx: np.ndarray,
    origin_xyz: np.ndarray,
    paper_thr: float,
    trace_trees: list[cKDTree],  # [w025, w026, w027, w028, w029, w030]
    step_vox: float,
    voxel_um: float,
) -> dict[str, Any]:
    """Score hops m=1..5 against ALL 6 published ground-truth traces w025..w030."""
    per_hop = []
    tot_dom = tot_r_near = tot_w15 = tot_w25 = tot_wrong = tot_dark = tot_nd = 0
    tot_jumps = tot_edges = tot_flips = tot_tris = 0
    all_dists_um = []
    sde_list = []
    ct_list = []

    for m in range(1, 6):
        q = layers_xyz[m]
        v = np.asarray(valids[m], dtype=bool) & np.isfinite(q).all(axis=-1)
        n_dom = int(v.size)
        n_deliv = int(v.sum())
        n_nd = n_dom - n_deliv
        if n_deliv > 0:
            pts_d = q[v]
            dmat = np.stack([tr.query(pts_d)[0] for tr in trace_trees], axis=1)  # (N, 6)
            nearest = np.argmin(dmat, axis=1)
            d_true_um = dmat[:, m] * voxel_um
            rel = pts_d - origin_xyz
            ct_v = ndimage.map_coordinates(vol_zyx, [rel[:, 2], rel[:, 1], rel[:, 0]], order=1, mode="nearest", prefilter=False)
            on_paper = ct_v > paper_thr
            is_right_near = (nearest == m) & on_paper
            is_wrong = nearest != m
            is_dark = (nearest == m) & (~on_paper)
            n_r = int(is_right_near.sum())
            n_w = int(is_wrong.sum())
            n_dk = int(is_dark.sum())
            n_15 = int(np.sum(d_true_um <= 15.0))
            n_25 = int(np.sum(d_true_um <= 25.0))
            rmse_um = float(np.sqrt(np.mean(d_true_um * d_true_um)))
            med_um = float(np.median(d_true_um))
            all_dists_um.append(d_true_um)
        else:
            n_r = n_w = n_dk = n_15 = n_25 = 0
            rmse_um = med_um = float("nan")

        ev = evaluate_surface(
            q, raw_w25, v, np.ones(v.shape, dtype=bool), normals_ref[m], vol_zyx, origin_xyz,
            voxel_um=voxel_um, nominal_step_vox=step_vox, paper_threshold=paper_thr, edge_jump_factor=2.0,
        )
        per_hop.append({
            "hop": m,
            "target": f"w{25 + m:03d}",
            "right_pct": 100.0 * n_r / max(n_dom, 1),
            "within_15um_pct": 100.0 * n_15 / max(n_dom, 1),
            "within_25um_pct": 100.0 * n_25 / max(n_dom, 1),
            "wrong_side_pct": 100.0 * n_w / max(n_dom, 1),
            "dark_pct": 100.0 * n_dk / max(n_dom, 1),
            "not_delivered_pct": 100.0 * n_nd / max(n_dom, 1),
            "rmse_um": rmse_um if math.isfinite(rmse_um) else None,
            "median_dist_um": med_um if math.isfinite(med_um) else None,
            "long_edges": int(ev["long_edges"]),
            "sde_p95": float(ev["sde_auto_p95"]) if ev["sde_auto_p95"] is not None else None,
            "ct_mean": float(ev["ct_mean"]),
        })
        tot_dom += n_dom
        tot_r_near += n_r
        tot_w15 += n_15
        tot_w25 += n_25
        tot_wrong += n_w
        tot_dark += n_dk
        tot_nd += n_nd
        tot_jumps += int(ev["long_edges"])
        tot_edges += int(ev["total_edges"])
        tot_flips += int(ev["flipped_triangles"])
        tot_tris += int(ev["total_triangles"])
        ct_list.append(float(ev["ct_mean"]))
        if ev["sde_auto_p95"] is not None:
            sde_list.append(float(ev["sde_auto_p95"]))

    # Crossings across all 6 layers (0..5)
    cx = _compute_layer_crossings(layers_xyz, valids, normals_ref)
    cat_d = np.concatenate(all_dists_um) if all_dists_um else np.array([float("nan")])
    all_rmse_um = float(np.sqrt(np.mean(cat_d * cat_d))) if np.isfinite(cat_d).any() else float("nan")
    return {
        "right_pct": 100.0 * tot_r_near / max(tot_dom, 1),
        "within_15um_pct": 100.0 * tot_w15 / max(tot_dom, 1),
        "within_25um_pct": 100.0 * tot_w25 / max(tot_dom, 1),
        "wrong_side_pct": 100.0 * tot_wrong / max(tot_dom, 1),
        "dark_pct": 100.0 * tot_dark / max(tot_dom, 1),
        "not_delivered_pct": 100.0 * tot_nd / max(tot_dom, 1),
        "mean_dist_rmse_um": all_rmse_um if math.isfinite(all_rmse_um) else None,
        "median_dist_um": float(np.nanmedian(cat_d)) if np.isfinite(cat_d).any() else None,
        "crossing_count": int(cx["crossing_vertex_count"]),
        "total_adjacent_pairs": int(cx["total_adjacent_pairs"]),
        "min_inter_sheet_sep_um": (float(cx["min_inter_sheet_sep_vox"]) * voxel_um) if cx["min_inter_sheet_sep_vox"] is not None else None,
        "long_edges_total": int(tot_jumps),
        "long_edge_rate": float(tot_jumps / max(tot_edges, 1)),
        "flipped_triangles_total": int(tot_flips),
        "flipped_triangle_rate": float(tot_flips / max(tot_tris, 1)),
        "sde_p95_mean": float(np.mean(sde_list)) if sde_list else None,
        "ct_mean": float(np.mean(ct_list)) if ct_list else 0.0,
        "per_hop": per_hop,
    }


def _count_flips_smooth(pts_xyz: np.ndarray, valid: np.ndarray) -> tuple[int, int]:
    """Single-layer flip check using mesh-oriented compute_smooth_normals (per verifier-v2 #120)."""
    v = np.asarray(valid, dtype=bool) & np.isfinite(pts_xyz).all(axis=-1)
    h, w = v.shape
    if h < 2 or w < 2:
        return 0, 0
    qv = v[:-1, :-1] & v[1:, :-1] & v[:-1, 1:] & v[1:, 1:]
    if not qv.any():
        return 0, 0
    n_sm = compute_smooth_normals(pts_xyz, v, sigma_cells=2.0)
    ii, jj = np.nonzero(qv)
    nq = n_sm[ii, jj]
    t0 = np.cross(pts_xyz[ii + 1, jj] - pts_xyz[ii, jj], pts_xyz[ii, jj + 1] - pts_xyz[ii, jj])
    t1 = np.cross(pts_xyz[ii, jj + 1] - pts_xyz[ii + 1, jj + 1], pts_xyz[ii + 1, jj] - pts_xyz[ii + 1, jj + 1])
    f0 = np.einsum("ij,ij->i", t0, nq) <= 0.0
    f1 = np.einsum("ij,ij->i", t1, nq) <= 0.0
    return int(f0.sum() + f1.sum()), int(2 * len(ii))


def _run_part_a(log: Any, npz_out: dict[str, np.ndarray]) -> dict[str, Any]:
    log("\n=== PART A: SINGLE-SEED SHEET GROWTH ACROSS 4 SCROLLS (v1.0 vs v2.0 WAVEFRONT) ===")
    rows_base: list[dict[str, Any]] = []
    rows_grow: list[dict[str, Any]] = []
    rows_wf: list[dict[str, Any]] = []
    reserved_audits: dict[str, Any] = {}
    tifxyz_check: dict[str, Any] = {}

    for spec in GROW_SPECS:
        sk = spec["scroll_key"]
        scroll = spec["scroll"]
        vid = spec["volume_id"]
        vum = float(spec["voxel_um"])
        lo = np.asarray(spec["crop_lo_xyz"], dtype=int)
        hi = np.asarray(spec["crop_hi_xyz"], dtype=int)
        seed = np.asarray(spec["seed_xyz"], dtype=np.float64)

        if get_reserved_z_range(scroll, vid) is not None:
            audit = assert_crop_allowed(scroll, vid, int(lo[2]), int(hi[2]), purpose="grow_4scroll_bench")
            reserved_audits[sk] = audit
            log(f"  [{sk}] reserved check PASSED: z=[{lo[2]},{hi[2]}) < {audit['reserved_range'][0]}")
        else:
            reserved_audits[sk] = {"eligible_scroll": False, "z": [int(lo[2]), int(hi[2])]}

        client = S3ZarrClient(spec["zarr_path"])
        vol = read_ct_crop_concurrent(client, int(lo[2]), int(hi[2]), int(lo[1]), int(hi[1]), int(lo[0]), int(hi[0]), max_workers=12)
        org = lo.astype(np.float64)

        gcfg = GrowConfig(
            voxel_um=vum,
            generations=int(spec["generations"]),
            step_vox=float(spec["step_vox"]),
        )
        # Shared stateless read-only CT tensor cache (exact same math, zero leakage!)
        shared_tf = TensorFrameField(vol, org, gcfg.tensor_config())
        t0 = time.perf_counter()
        res_b = grow_sheet_streamline_baseline(seed, vol, org, gcfg, tensor_field=shared_tf)
        t_b = time.perf_counter() - t0

        t0 = time.perf_counter()
        res_g = grow_sheet_from_seed(seed, vol, org, gcfg, tensor_field=shared_tf)
        t_g = time.perf_counter() - t0

        t0 = time.perf_counter()
        res_w = grow_sheet_wavefront(seed, vol, org, gcfg, tensor_field=shared_tf)
        t_w = time.perf_counter() - t0
        del shared_tf

        thr = float(res_w.paper_threshold)
        elig = np.ones(res_w.valid.shape, dtype=bool)
        for arm, res, secs, bucket in (
            ("streamline_baseline", res_b, t_b, rows_base),
            ("grow_sheet_from_seed", res_g, t_g, rows_grow),
            ("grow_sheet_wavefront", res_w, t_w, rows_wf),
        ):
            n_sm = compute_smooth_normals(res.points_xyz, res.valid, sigma_cells=2.0)
            ev = evaluate_surface(
                res.points_xyz, res.points_xyz, res.valid, elig, n_sm, vol, org,
                voxel_um=vum, nominal_step_vox=gcfg.resolved_step_vox, paper_threshold=thr, edge_jump_factor=2.0,
            )
            fl_sm, _ = _count_flips_smooth(res.points_xyz, res.valid)
            row = {
                "window_id": sk,
                "scroll": scroll,
                "volume_id": vid,
                "voxel_um": vum,
                "seed_xyz": spec["seed_xyz"],
                "seed_note": spec["seed_note"],
                "method": arm,
                "grid_hw": [int(res.valid.shape[0]), int(res.valid.shape[1])],
                "step_vox": gcfg.resolved_step_vox,
                "step_um": gcfg.resolved_step_um,
                "runtime_s": float(secs),
                "grow_flips": int(res.diagnostics.get("flipped_triangles", fl_sm)),
                "flipped_triangles_smooth": int(fl_sm),
                **ev,
            }
            bucket.append(row)

        if sk == "PHerc0175A":
            tifxyz_check["pherc0175a_grown"] = _save_and_verify_tifxyz(
                OUTPUTS_DIR / "pherc0175a_grown.tifxyz",
                res_w.points_xyz,
                res_w.valid,
                gcfg.resolved_step_vox,
                {"scroll": scroll, "volume_id": vid, "voxel_um": vum, "seed_xyz": spec["seed_xyz"], "method": "grow_sheet_wavefront", "recto_snap_version": "2.0.0"},
            )
            log(f"  Saved pherc0175a_grown.tifxyz roundtrip_ok={tifxyz_check['pherc0175a_grown']['roundtrip_ok']}")

        # Save textures + central XY CT slice for docs-visuals (backward-compatible keys + wf_*)
        tex_b = render_surface_texture(res_b.points_xyz, res_b.valid, vol, org)
        tex_g = render_surface_texture(res_g.points_xyz, res_g.valid, vol, org)
        tex_w = render_surface_texture(res_w.points_xyz, res_w.valid, vol, org)
        z_loc = int(np.clip(round(seed[2]) - lo[2], 0, vol.shape[0] - 1))
        npz_out[f"grow_{sk}__xy_ct"] = vol[z_loc].astype(np.uint8)
        npz_out[f"grow_{sk}__origin_xyz"] = org.astype(np.float64)
        npz_out[f"grow_{sk}__seed_xyz"] = seed.astype(np.float64)
        npz_out[f"grow_{sk}__base_xyz"] = res_b.points_xyz.astype(np.float32)
        npz_out[f"grow_{sk}__base_valid"] = res_b.valid.astype(np.uint8)
        npz_out[f"grow_{sk}__base_tex"] = np.where(np.isfinite(tex_b), np.clip(tex_b, 0, 255), 0).astype(np.uint8)
        npz_out[f"grow_{sk}__grow_xyz"] = res_g.points_xyz.astype(np.float32)
        npz_out[f"grow_{sk}__grow_valid"] = res_g.valid.astype(np.uint8)
        npz_out[f"grow_{sk}__grow_tex"] = np.where(np.isfinite(tex_g), np.clip(tex_g, 0, 255), 0).astype(np.uint8)
        npz_out[f"grow_{sk}__wf_xyz"] = res_w.points_xyz.astype(np.float32)
        npz_out[f"grow_{sk}__wf_valid"] = res_w.valid.astype(np.uint8)
        npz_out[f"grow_{sk}__wf_tex"] = np.where(np.isfinite(tex_w), np.clip(tex_w, 0, 255), 0).astype(np.uint8)
        npz_out[f"grow_{sk}__voxel_um"] = np.array([vum], dtype=np.float64)

        rb, rg, rw = rows_base[-1], rows_grow[-1], rows_wf[-1]
        log(
            f"  [{sk:15s}] BASE cov={rb['full_domain_paper_coverage']:.3f} j={rb['long_edges']:4d} t={rb['runtime_s']:.2f}s | "
            f"V1 cov={rg['full_domain_paper_coverage']:.3f} j={rg['long_edges']:4d} f={rg['flipped_triangles_smooth']} t={rg['runtime_s']:.2f}s | "
            f"WF cov={rw['full_domain_paper_coverage']:.3f} CT={rw['ct_mean']:5.1f} j={rw['long_edges']:4d} f={rw['flipped_triangles_smooth']} sde95={rw['sde_auto_p95']:5.2f} t={rw['runtime_s']:.2f}s"
        )
        del vol
        gc.collect()

    (RESULTS_DIR / "grow_4scroll_streamline_baseline.json").write_text(json.dumps(rows_base, indent=2) + "\n", encoding="utf-8")
    (RESULTS_DIR / "grow_4scroll_grow_sheet_from_seed.json").write_text(json.dumps(rows_grow, indent=2) + "\n", encoding="utf-8")
    (RESULTS_DIR / "grow_4scroll_grow_sheet_wavefront.json").write_text(json.dumps(rows_wf, indent=2) + "\n", encoding="utf-8")

    agg = {}
    for arm, rlist in (
        ("streamline_baseline", rows_base),
        ("grow_sheet_from_seed", rows_grow),
        ("grow_sheet_wavefront", rows_wf),
    ):
        agg[arm] = {
            "n_scrolls": len(rlist),
            "delivery_rate_mean": float(np.mean([r["delivery_rate"] for r in rlist])),
            "full_domain_paper_coverage_mean": float(np.mean([r["full_domain_paper_coverage"] for r in rlist])),
            "full_domain_ridge_coverage_mean": float(np.mean([r["full_domain_ridge_coverage"] for r in rlist])),
            "ct_mean_mean": float(np.mean([r["ct_mean"] for r in rlist])),
            "long_edges_total": int(sum(r["long_edges"] for r in rlist)),
            "long_edge_rate_mean": float(np.mean([r["long_edge_rate"] for r in rlist])),
            "flipped_triangles_smooth_total": int(sum(r["flipped_triangles_smooth"] for r in rlist)),
            "sde_auto_p95_mean": float(np.mean([r["sde_auto_p95"] for r in rlist])),
            "fiber_coherence_mean": float(np.mean([r["fiber_coherence_mean"] for r in rlist])),
            "runtime_s_mean": float(np.mean([r["runtime_s"] for r in rlist])),
        }
    return {"aggregate": agg, "reserved_audits": reserved_audits, "tifxyz_outputs": tifxyz_check}


def _run_part_b(log: Any, npz_out: dict[str, np.ndarray]) -> dict[str, Any]:
    log("\n=== PART B: REAL 6-WRAP FOLIATION ON PHerc0139 w025 -> w030 (7 REGIONS, 35 HOPS) ===")
    meshes: dict[str, np.ndarray] = {}
    trees: list[cKDTree] = []
    for wn in ("w025", "w026", "w027", "w028", "w029", "w030"):
        m, _ = fetch_tifxyz_from_s3(WINDING_PATHS[wn])
        pts = m.coords_xyz()
        vm = m.valid_mask()
        meshes[wn] = pts
        trees.append(cKDTree(pts[vm]))

    client = S3ZarrClient(PHERC0139_ZARR)
    shape_xyz = np.array(client.level_info(0).shape[::-1], dtype=int)
    arms = (
        "fixed_110um_pitch",
        "greedy_recto_snap_110um",
        "constant_pitch",
        "greedy_villa_scaled",
        "greedy_recto_snap",
        "foliate_windings",
    )
    rows_by_arm: dict[str, list[dict[str, Any]]] = {a: [] for a in arms}
    seed_only_summary: dict[str, Any] = {}
    tifxyz_check: dict[str, Any] = {}

    fcfg = FoliateConfig(voxel_um=PHERC0139_VOXEL_UM, pitch_min_um=48.0, pitch_max_um=190.0)
    scfg = SnapConfig(voxel_um=PHERC0139_VOXEL_UM, reach_um=60.0)
    vparams = _villa_scaled_params(PHERC0139_VOXEL_UM, reach_um=60.0)

    for ri, (wid, r0, c0, wh, ww, sgn) in enumerate(FOLIATE_REGIONS):
        p_coarse = meshes["w025"][r0 : r0 + wh, c0 : c0 + ww].astype(np.float64)
        p_base = ocs.dense_grid(p_coarse, ocs.grid_step(p_coarse), PHERC0139_DENSE_STEP)
        n_base = compute_smooth_normals(p_base, np.ones(p_base.shape[:2], dtype=bool), sigma_cells=2.5) * sgn
        pts_bb = np.concatenate([p_base.reshape(-1, 3) - 48.0 * n_base.reshape(-1, 3), p_base.reshape(-1, 3) + 340.0 * n_base.reshape(-1, 3)], axis=0)
        lo = np.maximum(0, np.floor(pts_bb.min(0) - 24).astype(int))
        hi = np.minimum(shape_xyz, np.ceil(pts_bb.max(0) + 24).astype(int))
        vol = read_ct_crop_concurrent(client, int(lo[2]), int(hi[2]), int(lo[1]), int(hi[1]), int(lo[0]), int(hi[0]), max_workers=12)
        org = lo.astype(np.float64)

        # Baseline 0a/0b: standard literature fixed 110 um pitch (no spectral pitch estimation!)
        fixed_110_vox = 110.0 / PHERC0139_VOXEL_UM
        fx_layers = [p_base + (m * fixed_110_vox) * n_base for m in range(6)]
        fx_vals = [np.ones(p_base.shape[:2], dtype=bool) for _ in range(6)]

        t0 = time.perf_counter()
        g110_layers = [p_base.copy()]
        g110_vals = [np.ones(p_base.shape[:2], dtype=bool)]
        cur = p_base.copy()
        for _m in range(1, 6):
            n_cur = compute_smooth_normals(cur, g110_vals[-1], sigma_cells=2.5)
            if np.mean(np.einsum("ijk,ijk->ij", n_cur, n_base)) < 0:
                n_cur = -n_cur
            guess = cur + fixed_110_vox * n_cur
            sr = snap_surface(guess, vol, org, scfg, normals=n_cur, max_edge_vox=8.0)
            g110_layers.append(sr.points_snapped)
            g110_vals.append(sr.valid)
            cur = np.where(sr.valid[..., None], sr.points_snapped, guess)
        t_g110 = time.perf_counter() - t0

        # Arm 4: foliate_windings (simultaneous 6-layer spectral-phase coupled foliation, ZERO target meshes!)
        # Run first ONLY to reuse its blind raw-CT spectral pitch field `fol.pitch_field_um` for the
        # blind-pitch greedy/constant baselines (zero leakage; exact apples-to-apples comparison!).
        t0 = time.perf_counter()
        fol = foliate_windings(
            p_base, vol, org, fcfg,
            n_plus=5, n_minus=0, normals=n_base, direction_sign=1.0,
        )
        t_fol = time.perf_counter() - t0
        thr = float(fol.paper_threshold)
        pitch_field_um = np.asarray(fol.pitch_field_um, dtype=np.float64)
        pitch_med_vox = float(np.median(pitch_field_um)) / PHERC0139_VOXEL_UM
        t_pitch = float(fol.diagnostics.get("pitch_runtime_s", 0.0))

        # Arm 1: constant_pitch (blind median pitch step, no CT snap)
        cp_layers = [p_base + (m * pitch_med_vox) * n_base for m in range(6)]
        cp_vals = [np.ones(p_base.shape[:2], dtype=bool) for _ in range(6)]

        # Arm 2: greedy_villa_scaled (hop-by-hop +pitch_field_um + villa offset_ct_snap.snap_to_paper + recover)
        t0 = time.perf_counter()
        gv_layers = [p_base.copy()]
        gv_vals = [np.ones(p_base.shape[:2], dtype=bool)]
        cur = p_base.copy()
        for _m in range(1, 6):
            n_cur = compute_smooth_normals(cur, gv_vals[-1], sigma_cells=2.5)
            if np.mean(np.einsum("ijk,ijk->ij", n_cur, n_base)) < 0:
                n_cur = -n_cur
            guess = cur + (pitch_field_um / PHERC0139_VOXEL_UM)[..., None] * n_cur
            sv = ocs.snap_to_paper(guess, vol, org, vparams)
            qv, stv, _, _ = ocs.recover(sv, sv.snapped, sv.state, sv.shift, vparams)
            # Keep finite fallback for next hop propagation only where invalid
            valid_m = (stv > 0) & np.isfinite(qv).all(axis=-1)
            gv_layers.append(qv)
            gv_vals.append(valid_m)
            cur = np.where(valid_m[..., None], qv, guess)
        t_gv = (time.perf_counter() - t0) + t_pitch

        # Arm 3: greedy_recto_snap (hop-by-hop +pitch_field_um + recto_snap.snap_surface)
        t0 = time.perf_counter()
        gr_layers = [p_base.copy()]
        gr_vals = [np.ones(p_base.shape[:2], dtype=bool)]
        cur = p_base.copy()
        for _m in range(1, 6):
            n_cur = compute_smooth_normals(cur, gr_vals[-1], sigma_cells=2.5)
            if np.mean(np.einsum("ijk,ijk->ij", n_cur, n_base)) < 0:
                n_cur = -n_cur
            guess = cur + (pitch_field_um / PHERC0139_VOXEL_UM)[..., None] * n_cur
            sr = snap_surface(guess, vol, org, scfg, normals=n_cur, max_edge_vox=8.0)
            gr_layers.append(sr.points_snapped)
            gr_vals.append(sr.valid)
            cur = np.where(sr.valid[..., None], sr.points_snapped, guess)
        t_gr = (time.perf_counter() - t0) + t_pitch

        for arm, lyrs, vals, secs in (
            ("fixed_110um_pitch", fx_layers, fx_vals, 0.0),
            ("greedy_recto_snap_110um", g110_layers, g110_vals, t_g110),
            ("constant_pitch", cp_layers, cp_vals, t_pitch),
            ("greedy_villa_scaled", gv_layers, gv_vals, t_gv),
            ("greedy_recto_snap", gr_layers, gr_vals, t_gr),
            ("foliate_windings", fol.layers_xyz, fol.valids, t_fol),
        ):
            sc = _score_foliation_arm(
                lyrs, vals, p_base, fol.normals, vol, org, thr, trees,
                step_vox=PHERC0139_DENSE_STEP, voxel_um=PHERC0139_VOXEL_UM,
            )
            row = {
                "window_id": wid,
                "start_rc_hw": [r0, c0, wh, ww],
                "dense_hw": [int(p_base.shape[0]), int(p_base.shape[1])],
                "pitch_median_um": float(np.median(pitch_field_um)),
                "foliate_pitch_median_um": float(np.median(fol.pitch_field_um)),
                "method": arm,
                "runtime_s": float(secs),
                **sc,
            }
            rows_by_arm[arm].append(row)

        if ri == 0:
            tifxyz_check["pherc0139_foliated_stack"] = _save_and_verify_stack(
                OUTPUTS_DIR / "pherc0139_foliated_stack",
                fol.layers_xyz, fol.valids, fol.layer_offsets, PHERC0139_DENSE_STEP,
                {"scroll": PHERC0139_SCROLL, "volume_id": PHERC0139_VOL_ID, "voxel_um": PHERC0139_VOXEL_UM, "region": wid},
                {"region": wid, "pitch_median_um": float(np.median(fol.pitch_field_um)), "diagnostics": {k: v for k, v in fol.diagnostics.items() if isinstance(v, (int, float, str, bool, list))}},
            )
            # 1-click seed-only variant on r0 (v2.0.1 wavefront grow w025 from ONE single 3D click -> foliate 6 wraps!)
            # Pad CT crop by +64 vox on non-eligible PHerc0139 so wavefront + 6-wrap foliation avoid crop clipping.
            seed_r0 = p_base[p_base.shape[0] // 2, p_base.shape[1] // 2].copy()
            lo_r0 = np.maximum(0, lo - 64)
            hi_r0 = np.minimum(shape_xyz, hi + 64)
            vol_r0 = read_ct_crop_concurrent(client, int(lo_r0[2]), int(hi_r0[2]), int(lo_r0[1]), int(hi_r0[1]), int(lo_r0[0]), int(hi_r0[0]), max_workers=8)
            org_r0 = lo_r0.astype(np.float64)
            gcfg_r0 = GrowConfig(voxel_um=PHERC0139_VOXEL_UM, generations=16, step_vox=4.5)
            t0 = time.perf_counter()
            rg0 = grow_sheet_wavefront(seed_r0, vol_r0, org_r0, gcfg_r0)
            n_g0 = rg0.normals
            if float(np.mean(np.einsum("ijk,k->ij", n_g0, n_base[p_base.shape[0] // 2, p_base.shape[1] // 2]))) < 0:
                n_g0 = -n_g0
            fol0 = foliate_windings(rg0.points_xyz, vol_r0, org_r0, fcfg, n_plus=5, n_minus=0, valid=rg0.valid, normals=n_g0, direction_sign=1.0)
            t_1click = time.perf_counter() - t0
            sc_1click = _score_foliation_arm(
                fol0.layers_xyz, fol0.valids, rg0.points_xyz, fol0.normals, vol_r0, org_r0, float(fol0.paper_threshold), trees,
                step_vox=gcfg_r0.resolved_step_vox, voxel_um=PHERC0139_VOXEL_UM,
            )
            del vol_r0
            seed_only_summary = {
                "region": wid,
                "seed_xyz": seed_r0.tolist(),
                "grow_method": "grow_sheet_wavefront",
                "zero_human_meshes_used": True,
                "runtime_s": float(t_1click),
                "pitch_median_um": float(np.median(fol0.pitch_field_um)),
                **sc_1click,
            }
            log(f"  [1-CLICK r0 WF] Right={sc_1click['right_pct']:.1f}% ND={sc_1click['not_delivered_pct']:.1f}% <=25um={sc_1click['within_25um_pct']:.1f}% RMSE={sc_1click['mean_dist_rmse_um']:.1f}um cross={sc_1click['crossing_count']} j={sc_1click['long_edges_total']} f={sc_1click['flipped_triangles_total']} t={t_1click:.2f}s")

        if ri in (0, 3):
            us = np.linspace(-130.0, 130.0, 131)
            ss = np.linspace(-30.0, 330.0, 181)
            ximg, ctr, axes_uv = _extract_xsec_image(p_base, n_base, vol, org, us, ss)
            npz_out[f"fol_{wid}__xsec_ct"] = ximg
            npz_out[f"fol_{wid}__us"] = us.astype(np.float32)
            npz_out[f"fol_{wid}__ss"] = ss.astype(np.float32)
            npz_out[f"fol_{wid}__ctr"] = ctr.astype(np.float64)
            npz_out[f"fol_{wid}__axes"] = axes_uv.astype(np.float64)
            npz_out[f"fol_{wid}__pitch_map_um"] = fol.pitch_field_um.astype(np.float32)
            npz_out[f"fol_{wid}__cp_xyz"] = np.stack(cp_layers, axis=0).astype(np.float32)
            npz_out[f"fol_{wid}__gv_xyz"] = np.stack(gv_layers, axis=0).astype(np.float32)
            npz_out[f"fol_{wid}__gr_xyz"] = np.stack(gr_layers, axis=0).astype(np.float32)
            npz_out[f"fol_{wid}__fol_xyz"] = np.stack(fol.layers_xyz, axis=0).astype(np.float32)
            # Project ground-truth traces along the middle cross-section row for honest visualization
            gt_s = np.full((6, len(us)), np.nan, dtype=np.float32)
            for m_gt in range(6):
                for ui, uval in enumerate(us):
                    ray = ctr + uval * axes_uv[0] + ss[:, None] * axes_uv[1]
                    dq, _ = trees[m_gt].query(ray)
                    b = int(np.argmin(dq))
                    if dq[b] < 18.0:
                        gt_s[m_gt, ui] = float(ss[b])
            npz_out[f"fol_{wid}__gt_s"] = gt_s

        rfx = rows_by_arm["fixed_110um_pitch"][-1]
        rg1 = rows_by_arm["greedy_recto_snap_110um"][-1]
        rcp = rows_by_arm["constant_pitch"][-1]
        rgv = rows_by_arm["greedy_villa_scaled"][-1]
        rgr = rows_by_arm["greedy_recto_snap"][-1]
        rfl = rows_by_arm["foliate_windings"][-1]
        log(
            f"  [{wid}] pitch={np.median(fol.pitch_field_um):5.1f}um | "
            f"FX110 R={rfx['right_pct']:4.1f}% | G110 R={rg1['right_pct']:4.1f}% | "
            f"CP R={rcp['right_pct']:4.1f}% | GV R={rgv['right_pct']:4.1f}% x={rgv['crossing_count']:4d} | "
            f"GR R={rgr['right_pct']:4.1f}% x={rgr['crossing_count']:4d} | "
            f"FOL R={rfl['right_pct']:4.1f}% rmse={rfl['mean_dist_rmse_um']:4.1f}um x={rfl['crossing_count']} j={rfl['long_edges_total']} t={rfl['runtime_s']:.2f}s"
        )
        del vol
        gc.collect()

    agg = {}
    for arm in arms:
        rlist = rows_by_arm[arm]
        (RESULTS_DIR / f"foliate_w25_w30_{arm}.json").write_text(json.dumps(rlist, indent=2) + "\n", encoding="utf-8")
        per_hop_agg = []
        for h in range(5):
            per_hop_agg.append({
                "hop": h + 1,
                "target": f"w{26 + h:03d}",
                "right_pct_mean": float(np.mean([r["per_hop"][h]["right_pct"] for r in rlist])),
                "within_25um_pct_mean": float(np.mean([r["per_hop"][h]["within_25um_pct"] for r in rlist])),
                "rmse_um_mean": float(np.nanmean([r["per_hop"][h]["rmse_um"] for r in rlist])),
            })
        agg[arm] = {
            "n_regions": len(rlist),
            "n_hops": 5 * len(rlist),
            "right_pct_mean": float(np.mean([r["right_pct"] for r in rlist])),
            "within_15um_pct_mean": float(np.mean([r["within_15um_pct"] for r in rlist])),
            "within_25um_pct_mean": float(np.mean([r["within_25um_pct"] for r in rlist])),
            "wrong_side_pct_mean": float(np.mean([r["wrong_side_pct"] for r in rlist])),
            "not_delivered_pct_mean": float(np.mean([r["not_delivered_pct"] for r in rlist])),
            "mean_dist_rmse_um_mean": float(np.nanmean([r["mean_dist_rmse_um"] for r in rlist])),
            "crossing_count_total": int(sum(r["crossing_count"] for r in rlist)),
            "long_edges_total": int(sum(r["long_edges_total"] for r in rlist)),
            "flipped_triangles_total": int(sum(r["flipped_triangles_total"] for r in rlist)),
            "sde_p95_mean": float(np.nanmean([r["sde_p95_mean"] for r in rlist])),
            "ct_mean": float(np.mean([r["ct_mean"] for r in rlist])),
            "runtime_s_mean": float(np.mean([r["runtime_s"] for r in rlist])),
            "per_hop": per_hop_agg,
        }
    return {"aggregate": agg, "seed_only_r0": seed_only_summary, "tifxyz_outputs": tifxyz_check}


def _run_part_c(log: Any, npz_out: dict[str, np.ndarray]) -> dict[str, Any]:
    log("\n=== PART C: UNSEGMENTED DEC 23 .vcd3d.zarr 1-CLICK 6-WINDING FOLIATION (GEOMETRY/FIBER ONLY) ===")
    rows = []
    reserved_audits = {}
    tifxyz_check = {}
    for spec in DEC23_UNSEG_SPECS:
        scroll = spec["scroll"]
        vid = spec["volume_id"]
        vum = float(spec["voxel_um"])
        lo = np.asarray(spec["crop_lo_xyz"], dtype=int)
        hi = np.asarray(spec["crop_hi_xyz"], dtype=int)
        seed = np.asarray(spec["seed_xyz"], dtype=np.float64)

        audit = assert_crop_allowed(scroll, vid, int(lo[2]), int(hi[2]), purpose="dec23_unsegmented_foliation")
        reserved_audits[scroll] = audit
        client = S3ZarrClient(spec["zarr_path"])
        vol = read_ct_crop_concurrent(client, int(lo[2]), int(hi[2]), int(lo[1]), int(hi[1]), int(lo[0]), int(hi[0]), max_workers=12)
        org = lo.astype(np.float64)

        gcfg = GrowConfig(voxel_um=vum, generations=int(spec["generations"]), step_vox=float(spec["step_vox"]))
        fcfg = FoliateConfig(voxel_um=vum, pitch_min_um=48.0, pitch_max_um=190.0)
        # Note: PHerc0358_dec23/PHerc0125_dec23 pass vol, org AFTER explicit assert_crop_allowed above
        shared_tf_c = TensorFrameField(vol, org, gcfg.tensor_config())
        t0 = time.perf_counter()
        gr = grow_sheet_wavefront(seed, vol, org, gcfg, tensor_field=shared_tf_c)
        fol = foliate_windings(
            gr.points_xyz, vol, org, fcfg,
            n_plus=int(spec["n_plus"]), n_minus=int(spec["n_minus"]),
            valid=gr.valid, normals=gr.normals,
        )
        secs = time.perf_counter() - t0
        del shared_tf_c
        # Inter-layer crossings use ray-oriented fol.normals (per verifier-v2 #120 advisory)
        cx = _compute_layer_crossings(fol.layers_xyz, fol.valids, fol.normals)

        layer_metrics = []
        tot_jumps = tot_edges = tot_flips = tot_tris = 0
        covs = []
        cohs = []
        sdes = []
        cts = []
        for k, (ly, vl) in enumerate(zip(fol.layers_xyz, fol.valids)):
            # Single-layer flip check uses mesh-oriented compute_smooth_normals (per verifier-v2 #120!)
            n_sm = compute_smooth_normals(ly, vl, sigma_cells=2.0)
            fl_sm, nt_sm = _count_flips_smooth(ly, vl)
            ev = evaluate_surface(
                ly, gr.points_xyz, vl, np.ones(vl.shape, dtype=bool), n_sm, vol, org,
                voxel_um=vum, nominal_step_vox=gcfg.resolved_step_vox, paper_threshold=float(fol.paper_threshold),
            )
            layer_metrics.append({
                "layer_index": k,
                "offset": int(fol.layer_offsets[k]),
                "delivery_rate": float(ev["delivery_rate"]),
                "full_domain_paper_coverage": float(ev["full_domain_paper_coverage"]),
                "ct_mean": float(ev["ct_mean"]),
                "fiber_coherence_mean": float(ev["fiber_coherence_mean"]),
                "long_edges": int(ev["long_edges"]),
                "flipped_triangles": int(fl_sm),
                "sde_auto_p95": float(ev["sde_auto_p95"]) if ev["sde_auto_p95"] is not None else None,
            })
            tot_jumps += int(ev["long_edges"])
            tot_edges += int(ev["total_edges"])
            tot_flips += int(fl_sm)
            tot_tris += int(nt_sm)
            covs.append(float(ev["full_domain_paper_coverage"]))
            cohs.append(float(ev["fiber_coherence_mean"]))
            cts.append(float(ev["ct_mean"]))
            if ev["sde_auto_p95"] is not None:
                sdes.append(float(ev["sde_auto_p95"]))

        row = {
            "scroll": scroll,
            "volume_id": vid,
            "voxel_um": vum,
            "seed_xyz": spec["seed_xyz"],
            "crop_z_range": [int(lo[2]), int(hi[2])],
            "reserved_z_range": audit["reserved_range"],
            "n_layers": len(fol.layers_xyz),
            "layer_offsets": [int(o) for o in fol.layer_offsets],
            "grid_hw": [int(gr.valid.shape[0]), int(gr.valid.shape[1])],
            "pitch_median_um": float(np.median(fol.pitch_field_um)),
            "paper_coverage_mean": float(np.mean(covs)),
            "ct_mean": float(np.mean(cts)),
            "fiber_coherence_mean": float(np.mean(cohs)),
            "crossing_count": int(cx["crossing_vertex_count"]),
            "diag_per_layer_flipped_triangles": [int(x) for x in fol.diagnostics.get("per_layer_flipped_triangles", [])],
            "min_inter_sheet_sep_um": (float(cx["min_inter_sheet_sep_vox"]) * vum) if cx["min_inter_sheet_sep_vox"] is not None else None,
            "long_edges_total": int(tot_jumps),
            "long_edge_rate": float(tot_jumps / max(tot_edges, 1)),
            "flipped_triangles_total": int(tot_flips),
            "sde_p95_mean": float(np.mean(sdes)) if sdes else None,
            "runtime_s": float(secs),
            "grow_method": "grow_sheet_wavefront",
            "ink_detection_performed": False,
            "layers": layer_metrics,
        }
        rows.append(row)
        tifxyz_check[spec["out_dir"]] = _save_and_verify_stack(
            OUTPUTS_DIR / spec["out_dir"],
            fol.layers_xyz, fol.valids, fol.layer_offsets, gcfg.resolved_step_vox,
            {"scroll": scroll, "volume_id": vid, "voxel_um": vum, "ink_detection": "none", "grow_method": "grow_sheet_wavefront", "recto_snap_version": "2.0.0"},
            row,
        )
        # Save XY CT slice + 6 wrap overlays for docs-visuals
        z_loc = int(np.clip(round(seed[2]) - lo[2], 0, vol.shape[0] - 1))
        npz_out[f"dec23_unseg_{scroll}__xy_ct"] = vol[z_loc].astype(np.uint8)
        npz_out[f"dec23_unseg_{scroll}__origin_xyz"] = org.astype(np.float64)
        npz_out[f"dec23_unseg_{scroll}__layers_xyz"] = np.stack(fol.layers_xyz, axis=0).astype(np.float32)
        npz_out[f"dec23_unseg_{scroll}__seed_xyz"] = seed.astype(np.float64)
        min_sep_s = f"{row['min_inter_sheet_sep_um']:.1f}um" if row["min_inter_sheet_sep_um"] is not None else "n/a"
        log(
            f"  [{scroll}] z=[{lo[2]},{hi[2]})<{audit['reserved_range'][0]} | 6 wraps pitch={row['pitch_median_um']:.1f}um "
            f"cov={row['paper_coverage_mean']:.3f} coh={row['fiber_coherence_mean']:.3f} "
            f"x={row['crossing_count']} j={row['long_edges_total']} flips={row['flipped_triangles_total']} min_sep={min_sep_s} t={secs:.2f}s"
        )
        del vol
        gc.collect()

    (RESULTS_DIR / "foliate_dec23_unsegmented.json").write_text(json.dumps(rows, indent=2) + "\n", encoding="utf-8")
    return {"scrolls": rows, "reserved_audits": reserved_audits, "tifxyz_outputs": tifxyz_check}


def run_benchmark() -> dict[str, Any]:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
    log_lines: list[str] = []

    def _log(msg: str) -> None:
        print(msg, flush=True)
        log_lines.append(msg)

    npz_out: dict[str, np.ndarray] = {}
    part_a = _run_part_a(_log, npz_out)
    part_b = _run_part_b(_log, npz_out)
    part_c = _run_part_c(_log, npz_out)

    npz_path = RESULTS_DIR / "grow_and_foliate_arrays.npz"
    np.savez_compressed(npz_path, **npz_out)

    summary = {
        "benchmark": "scrollfoliate_v2_grow_and_foliate",
        "recto_snap_version": "2.0.0",
        "part_a_grow_4scroll": part_a,
        "part_b_foliate_w25_w30": part_b,
        "part_c_dec23_unsegmented": part_c,
        "arrays_file": npz_path.name,
        "arrays_size_mb": float(npz_path.stat().st_size / 1e6),
    }
    (RESULTS_DIR / "grow_and_foliate_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    (RESULTS_DIR / "grow_and_foliate_bench.log").write_text("\n".join(log_lines) + "\n", encoding="utf-8")
    _log(f"\nSaved {npz_path.name} ({summary['arrays_size_mb']:.2f} MB) and grow_and_foliate_summary.json")
    return summary


if __name__ == "__main__":
    run_benchmark()
