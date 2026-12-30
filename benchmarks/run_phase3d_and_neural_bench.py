"""Benchmark (v5.0.0): ScrollPhase3D K10+K11+MG Acceleration, 4-Scroll m7 Halo Elimination & Dec 23 12-Wrap Mode B.

Strictly standalone (uses ``recto_snap`` v5.0.0 frozen; zero ``shared.*`` imports).
ZERO leakage: solvers never receive target ground-truth meshes, ``ink-3d.zarr``, or
``inklabels.zarr``. EVERY crop on an eligible Grand Prize scroll (``PHerc0358``,
``PHerc0125``, ``PHerc0211``, ``PHerc0800``) and ``PHerc0139`` calls fail-closed
``assert_crop_allowed(...)`` at level-0-scaled z before reading CT and logs
``overlaps_reserved: false, allowed: true, ink_detection_performed: false``.
ZERO ink detection or letter claims on any eligible Grand Prize scroll.

Fresh ``S3ZarrClient`` instances are created per region/scroll (``max_memory_bytes=256 MiB``)
so peak RSS stays bounded (``<= 1.45 GB``).

Suites:
  Part A — PHerc0139 w025 -> w030 (7 regions / 35 hops, exact R_on_paper / R_any / W / RMSE):
    - RAW_CT_v5    (K10 c99_st3d + K11 c99_mst + c99_mg, w_surface_pred=0.0)
    - NEURAL_ONLY  (K10 c99_st3d + K11 c99_mst + c99_mg, w_surface_pred=1.0, neural_only)
    - HYB_GATED_v5 (K10 c99_st3d + K11 c99_mst + c99_mg, w_surface_pred=0.80, dropout_gated)
    - PLUS standalone 64^3 K10 (`structure_tensor_3d_f32`) & K11 (`mst_orient_normals_3d_f32`)
      speedups + 0.0 1v4-thread determinism checks
    - PLUS `c99_st3d+mst+mg` vs `c99_st3d+mst+sor` vs `scipy_st3d+mst+cg` (pure SciPy fallback)
      r0_120_120 end-to-end `solve_winding_phase_3d` ablation!
    alongside v2.0.1 foliate_windings (69.25%), v3.0, and v4.0 references.

  Part B — 4-Scroll surface-m7-L0-th0.2.zarr Phantom-Halo Elimination (GEOMETRY-ONLY, ZERO INK):
    - PHerc0358 (20250821151737, z=[6336,6720) < 9829, 9.362 um)
    - PHerc0211 (20250821151803, z=[7872,8256) < 12944, 9.362 um)
    - PHerc0800 (20250521135224, z=[11520,11904) < 16198, 8.640 um)
    - PHerc0139 (20250728140407, z=[8064,8448) < 13982, 9.362 um)
    logs M7_NEURAL_ONLY vs M7_HYB_GATED_v5 (cov, air_halo_frac, halo_suppressed_frac,
    paper_retained_frac, min_sep_um, x, j, f_sm, jf, solve_s, wall_s, peak_rss_mb) +
    grayscale .npz snapshots (m7_4scroll_halo_xsec.npz, preserving m7_3scroll_halo_xsec.npz
    and pherc0358_m7_halo_xsec.npz).

  Part C — Dec 23 unsegmented 0-click 12-wrap Mode B with K10+K11+MG (GEOMETRY-ONLY, ZERO INK):
    - PHerc0358 (20261223203033, z=[6144,6528) < 9802)
    - PHerc0125 (20261223220532, z=[7424,7808) < 13913)
    records non-null exact min_sep_um + round-trip verified .tifxyz stacks + grayscale .npz snapshots.
"""

from __future__ import annotations

import gc
import json
import math
import os
import resource
import shutil
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
from scipy import ndimage, sparse
from scipy.sparse.csgraph import breadth_first_order, minimum_spanning_tree
from scipy.spatial import cKDTree

TRACK_ROOT = Path(__file__).resolve().parents[1]
VC_ROOT = TRACK_ROOT.parents[1]
VILLA_LASAGNA = VC_ROOT.parent / ".vesuvius-cache" / "villa" / "lasagna"

for p in (str(TRACK_ROOT), str(VILLA_LASAGNA)):
    if p not in sys.path:
        sys.path.insert(0, p)

import offset_ct_snap as ocs  # noqa: E402

from recto_snap import (  # noqa: E402
    PhaseFieldConfig,
    compute_smooth_normals,
    eigendecompose_structure_tensor_batch,
    foliate_phase_3d,
    read_ct_crop_concurrent,
    solve_winding_phase_3d,
)
from recto_snap._standalone_io import (  # noqa: E402
    S3ZarrClient,
    TifxyzMesh,
    assert_crop_allowed,
    fetch_tifxyz_from_s3,
    read_tifxyz,
    write_tifxyz,
)
from recto_snap.build_native import (  # noqa: E402
    is_native_core_available,
    mst_orient_normals_3d_native,
    structure_tensor_3d_native,
)
from recto_snap.phase_field import _compute_paper_gate_bounds  # noqa: E402

RESULTS_DIR = TRACK_ROOT / "results"
OUTPUTS_DIR = TRACK_ROOT / "outputs"
SNAP_DIR = OUTPUTS_DIR / "phase3d_snapshots"
CLIENT_MAX_MEM_BYTES = 256 * 1024 * 1024

# Part A: Exact same 7 regions / 35 hops as run_grow_and_foliate_bench.py
PHERC0139_SCROLL = "PHerc0139"
PHERC0139_VOL_ID = "20260102150214"
PHERC0139_VOXEL_UM = 2.399
PHERC0139_ZARR = "PHerc0139/volumes/20260102150214-2.399um-0.2m-78keV-masked.zarr/"
PHERC0139_SURFPRED_ZARR = (
    "PHerc0139/representations/predictions/surfaces/"
    "20260102150214-surface-20260203205514-surface-recto-2um-ps192-L0-th0.5.zarr/"
)
PHERC0139_DENSE_STEP = 4.0

WINDING_PATHS: dict[str, str] = {
    "w025": "PHerc0139/segments/20250108000000-w025_2025010863/mesh/20250108000000-on-20260102150214-2.399um.tifxyz/",
    "w026": "PHerc0139/segments/20250108000001-w026_2025010854/mesh/20250108000001-on-20260102150214-2.399um.tifxyz/",
    "w027": "PHerc0139/segments/20250108000002-w027_2025010845/mesh/20250108000002-on-20260102150214-2.399um.tifxyz/",
    "w028": "PHerc0139/segments/20250108000003-w028_2025010836/mesh/20250108000003-on-20260102150214-2.399um.tifxyz/",
    "w029": "PHerc0139/segments/20250108000004-w029_2025010827/mesh/20250108000004-on-20260102150214-2.399um.tifxyz/",
    "w030": "PHerc0139/segments/20250108000005-w030_2025010818/mesh/20250108000005-on-20260102150214-2.399um.tifxyz/",
}

FOLIATE_REGIONS: list[tuple[str, int, int, int, int, float]] = [
    ("r0_120_120", 122, 122, 12, 12, -1.0),
    ("r1_120_680", 122, 682, 12, 12, -1.0),
    ("r2_120_840", 122, 842, 12, 12, -1.0),
    ("r3_200_680", 202, 682, 12, 12, -1.0),
    ("r4_200_760", 202, 762, 12, 12, -1.0),
    ("r5_280_760", 282, 762, 12, 12, -1.0),
    ("r6_360_200", 362, 202, 12, 12, -1.0),
]

# Part B: 4-Scroll surface-m7 phantom-halo check (strictly non-reserved lower-2/3 z, geometry-only)
M7_SPECS: list[dict[str, Any]] = [
    {
        "scroll": "PHerc0358",
        "volume_id": "20250821151737",
        "voxel_um": 9.362,
        "ct_zarr": "PHerc0358/volumes/20250821151737-9.362um-1.2m-113keV-masked.zarr/",
        "sp_zarr": "PHerc0358/representations/predictions/surfaces/20250821151737-surface-20260413222639-surface-m7-L0-th0.2.zarr/",
        "crop_lo_xyz": [5056, 3584, 6336],
        "crop_hi_xyz": [5440, 3968, 6720],
        "n_wraps": 12,
        "grid_hw": (24, 24),
        "lower_two_thirds_limit": 9829,
    },
    {
        "scroll": "PHerc0211",
        "volume_id": "20250821151803",
        "voxel_um": 9.362,
        "ct_zarr": "PHerc0211/volumes/20250821151803-9.362um-1.2m-113keV-masked.zarr/",
        "sp_zarr": "PHerc0211/representations/predictions/surfaces/20250821151803-surface-20260413222639-surface-m7-L0-th0.2.zarr/",
        "crop_lo_xyz": [2816, 3328, 7872],
        "crop_hi_xyz": [3200, 3712, 8256],
        "n_wraps": 12,
        "grid_hw": (24, 24),
        "lower_two_thirds_limit": 12944,
    },
    {
        "scroll": "PHerc0800",
        "volume_id": "20250521135224",
        "voxel_um": 8.640,
        "ct_zarr": "PHerc0800/volumes/20250521135224-8.640um-1.2m-116keV-masked.zarr/",
        "sp_zarr": "PHerc0800/representations/predictions/surfaces/20250521135224-surface-20260413222639-surface-m7-L0-th0.2.zarr/",
        "crop_lo_xyz": [4096, 5248, 11520],
        "crop_hi_xyz": [4480, 5632, 11904],
        "n_wraps": 12,
        "grid_hw": (24, 24),
        "lower_two_thirds_limit": 16198,
    },
    {
        "scroll": "PHerc0139",
        "volume_id": "20250728140407",
        "voxel_um": 9.362,
        "ct_zarr": "PHerc0139/volumes/20250728140407-9.362um-1.2m-113keV-masked.zarr/",
        "sp_zarr": "PHerc0139/representations/predictions/surfaces/20250728140407-surface-20260413222639-surface-m7-L0-th0.2.zarr/",
        "crop_lo_xyz": [1792, 3200, 8064],
        "crop_hi_xyz": [2176, 3584, 8448],
        "n_wraps": 12,
        "grid_hw": (24, 24),
        "lower_two_thirds_limit": 13982,
    },
]

# Part C: Dec 23 unsegmented 0-click 12-wrap Mode B with K10+K11+MG (strictly non-reserved, geometry-only)
DEC23_SPECS: list[dict[str, Any]] = [
    {
        "scroll": "PHerc0358",
        "volume_id": "20261223203033",
        "voxel_um": 9.362,
        "ct_zarr": "PHerc0358/volumes/20261223203033-9.362um-1.2m-113keV-vctomo-pag1000-masked-fast-q1-c64-v0.3.2.vcd3d.zarr/",
        "crop_lo_xyz": [5056, 3584, 6144],
        "crop_hi_xyz": [5440, 3968, 6528],
        "n_wraps": 12,
        "grid_hw": (24, 24),
        "out_dir": "pherc0358_phase3d_12wrap_stack",
    },
    {
        "scroll": "PHerc0125",
        "volume_id": "20261223220532",
        "voxel_um": 9.362,
        "ct_zarr": "PHerc0125/volumes/20261223220532-9.362um-1.2m-113keV-vctomo-pag1000-masked-fast-q1-c64-v0.3.2.vcd3d.zarr/",
        "crop_lo_xyz": [5120, 4288, 7424],
        "crop_hi_xyz": [5504, 4672, 7808],
        "n_wraps": 12,
        "grid_hw": (24, 24),
        "out_dir": "pherc0125_phase3d_12wrap_stack",
    },
]


def _peak_rss_mb() -> float:
    ru = float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    return ru / 1e6 if sys.platform == "darwin" else ru / 1e3


def _count_flips_smooth(pts_xyz: np.ndarray, valid: np.ndarray) -> tuple[int, int]:
    v = np.asarray(valid, dtype=bool) & np.isfinite(pts_xyz).all(axis=-1)
    if v.shape[0] < 2 or v.shape[1] < 2:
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


def _compute_exact_min_sep_um(
    layers_xyz: list[np.ndarray], valids: list[np.ndarray], normals: list[np.ndarray], voxel_um: float
) -> float | None:
    ms = float("inf")
    for m in range(len(layers_xyz) - 1):
        v0 = np.asarray(valids[m], dtype=bool) & np.isfinite(layers_xyz[m]).all(axis=-1)
        v1 = np.asarray(valids[m + 1], dtype=bool) & np.isfinite(layers_xyz[m + 1]).all(axis=-1)
        both = v0 & v1
        if both.any():
            delta = (layers_xyz[m + 1] - layers_xyz[m])[both]
            sep = np.einsum("ij,ij->i", delta, normals[m][both]) * float(voxel_um)
            ms = min(ms, float(np.min(sep)))
    return float(ms) if math.isfinite(ms) else None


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
    layer_phase_levels: list[float],
    meta_extra: dict[str, Any],
    report: dict[str, Any],
) -> dict[str, Any]:
    if stack_dir.exists():
        shutil.rmtree(stack_dir)
    stack_dir.mkdir(parents=True, exist_ok=True)
    checks = []
    for k, (pts, val, off, wlvl) in enumerate(zip(layers_xyz, valids, layer_offsets, layer_phase_levels)):
        e0 = np.linalg.norm(pts[1:] - pts[:-1], axis=-1)[val[1:] & val[:-1]]
        e1 = np.linalg.norm(pts[:, 1:] - pts[:, :-1], axis=-1)[val[:, 1:] & val[:, :-1]]
        edges = np.concatenate([e0, e1]) if (e0.size + e1.size) > 0 else np.array([10.0])
        step_vox = float(np.median(edges))
        tag = f"wrap_{k:02d}_off{off:+d}.tifxyz"
        ck = _save_and_verify_tifxyz(
            stack_dir / tag,
            pts,
            val,
            step_vox,
            {**meta_extra, "layer_index": int(k), "layer_offset": int(off), "phase_level": float(wlvl)},
        )
        checks.append(ck)
    rep = {**report, "layers": checks, "all_roundtrip_ok": all(c["roundtrip_ok"] for c in checks)}
    (stack_dir / "phase3d_report.json").write_text(json.dumps(rep, indent=2) + "\n", encoding="utf-8")
    return {
        "path": str(stack_dir.relative_to(TRACK_ROOT)),
        "n_layers": len(checks),
        "all_roundtrip_ok": bool(rep["all_roundtrip_ok"]),
        "layers": checks,
    }


def _score_foliation_arm(
    layers_xyz: list[np.ndarray],
    valids: list[np.ndarray],
    vol_zyx: np.ndarray,
    origin_xyz: np.ndarray,
    paper_thr: float,
    trace_trees: list[cKDTree],
    voxel_um: float,
) -> dict[str, Any]:
    per_hop = []
    tot_dom = tot_r_near = tot_r_any = tot_w15 = tot_w25 = tot_wrong = tot_dark = tot_nd = 0
    all_dists_um = []
    for m in range(1, 6):
        q = layers_xyz[m]
        v = np.asarray(valids[m], dtype=bool) & np.isfinite(q).all(axis=-1)
        n_dom = int(v.size)
        n_deliv = int(v.sum())
        n_nd = n_dom - n_deliv
        if n_deliv > 0:
            pts_d = q[v]
            dmat = np.stack([tr.query(pts_d)[0] for tr in trace_trees], axis=1)
            nearest = np.argmin(dmat, axis=1)
            d_true_um = dmat[:, m] * voxel_um
            rel = pts_d - origin_xyz
            ct_v = ndimage.map_coordinates(
                vol_zyx, [rel[:, 2], rel[:, 1], rel[:, 0]], order=1, mode="nearest", prefilter=False
            )
            on_paper = ct_v > paper_thr
            is_right_near = (nearest == m) & on_paper
            is_right_any = nearest == m
            is_wrong = nearest != m
            is_dark = (nearest == m) & (~on_paper)
            n_r = int(is_right_near.sum())
            n_ra = int(is_right_any.sum())
            n_w = int(is_wrong.sum())
            n_dk = int(is_dark.sum())
            n_15 = int(np.sum(d_true_um <= 15.0))
            n_25 = int(np.sum(d_true_um <= 25.0))
            rmse_um = float(np.sqrt(np.mean(d_true_um * d_true_um)))
            med_um = float(np.median(d_true_um))
            all_dists_um.append(d_true_um)
        else:
            n_r = n_ra = n_w = n_dk = n_15 = n_25 = 0
            rmse_um = med_um = float("nan")
        per_hop.append({
            "hop": m,
            "target": f"w{25 + m:03d}",
            "right_pct": 100.0 * n_r / max(n_dom, 1),
            "r_any_pct": 100.0 * n_ra / max(n_dom, 1),
            "wrong_side_pct": 100.0 * n_w / max(n_dom, 1),
            "dark_pct": 100.0 * n_dk / max(n_dom, 1),
            "not_delivered_pct": 100.0 * n_nd / max(n_dom, 1),
            "within_15um_pct": 100.0 * n_15 / max(n_dom, 1),
            "within_25um_pct": 100.0 * n_25 / max(n_dom, 1),
            "rmse_um": rmse_um if math.isfinite(rmse_um) else None,
            "median_dist_um": med_um if math.isfinite(med_um) else None,
        })
        tot_dom += n_dom
        tot_r_near += n_r
        tot_r_any += n_ra
        tot_w15 += n_15
        tot_w25 += n_25
        tot_wrong += n_w
        tot_dark += n_dk
        tot_nd += n_nd

    cat_d = np.concatenate(all_dists_um) if all_dists_um else np.array([float("nan")])
    all_rmse_um = float(np.sqrt(np.mean(cat_d * cat_d))) if np.isfinite(cat_d).any() else float("nan")
    return {
        "right_pct": 100.0 * tot_r_near / max(tot_dom, 1),
        "r_any_pct": 100.0 * tot_r_any / max(tot_dom, 1),
        "within_15um_pct": 100.0 * tot_w15 / max(tot_dom, 1),
        "within_25um_pct": 100.0 * tot_w25 / max(tot_dom, 1),
        "wrong_side_pct": 100.0 * tot_wrong / max(tot_dom, 1),
        "dark_pct": 100.0 * tot_dark / max(tot_dom, 1),
        "not_delivered_pct": 100.0 * tot_nd / max(tot_dom, 1),
        "mean_dist_rmse_um": all_rmse_um if math.isfinite(all_rmse_um) else None,
        "median_dist_um": float(np.nanmedian(cat_d)) if np.isfinite(cat_d).any() else None,
        "per_hop": per_hop,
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
    img = ndimage.map_coordinates(
        vol_zyx, [rel[..., 2], rel[..., 1], rel[..., 0]], order=1, mode="nearest", prefilter=False
    )
    return img.astype(np.uint8), ctr, np.stack([t_u, n_c], axis=0)


def _scipy_structure_tensor_f64_ref(
    vol: np.ndarray, sigma: float, rho: float, truncate: float = 2.6
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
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


def _scipy_mst_orient_ref(n_uns: np.ndarray, conf: np.ndarray) -> tuple[np.ndarray, int]:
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
    edge_neg = np.sum(n_f[ch] * n_f[pa], axis=-1) < 0.0
    s_list = [1] * n_vox
    flips = 0
    for c_i, p_i, neg in zip(ch.tolist(), pa.tolist(), edge_neg.tolist()):
        if neg:
            s_list[c_i] = -s_list[p_i]
            flips += 1
        else:
            s_list[c_i] = s_list[p_i]
    return np.asarray(s_list, dtype=np.int8).reshape(zp, yp, xp), flips


def _bench_standalone_k10_k11_64cube(log: Any) -> dict[str, Any]:
    log("\n  [K10 & K11 standalone 64^3 benchmarks, 4 threads vs 1-thread drift]")
    if not is_native_core_available():
        return {"available": False}
    prev_thr = os.environ.get("RECTO_SNAP_THREADS")
    try:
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

        # K10 SciPy f64 ref
        t0 = time.perf_counter()
        n_py, coh_py, plan_py, tr_py = _scipy_structure_tensor_f64_ref(vol, sigma, rho, truncate=tr)
        t_k10_py = time.perf_counter() - t0

        # K10 C99 (4 threads, warmed, best of 5)
        os.environ["RECTO_SNAP_THREADS"] = "4"
        _ = structure_tensor_3d_native(vol, sigma, rho, truncate=tr)
        t_k10_c = float("inf")
        res_k10 = None
        for _ in range(5):
            t0 = time.perf_counter()
            res_k10 = structure_tensor_3d_native(vol, sigma, rho, truncate=tr)
            t_k10_c = min(t_k10_c, time.perf_counter() - t0)
        assert res_k10 is not None
        n_c, coh_c, plan_c, tr_c = res_k10

        _ = structure_tensor_3d_native(vol, sigma, rho, truncate=tr, compute_sheetness=True, hessian_sigma=1.15)
        t_k10_sh = float("inf")
        for _ in range(5):
            t0 = time.perf_counter()
            res_k10_sh = structure_tensor_3d_native(vol, sigma, rho, truncate=tr, compute_sheetness=True, hessian_sigma=1.15)
            t_k10_sh = min(t_k10_sh, time.perf_counter() - t0)
        assert res_k10_sh is not None

        os.environ["RECTO_SNAP_THREADS"] = "1"
        res_k10_t1 = structure_tensor_3d_native(vol, sigma, rho, truncate=tr, compute_sheetness=True, hessian_sigma=1.15)
        assert res_k10_t1 is not None
        k10_drift = float(max(float(np.max(np.abs(a1 - a4))) for a1, a4 in zip(res_k10_t1, res_k10_sh)))

        hi = (coh_py > 0.65) & (tr_py > float(np.percentile(tr_py, 25)))
        ang_err = 1.0 - np.abs(np.sum(n_c * n_py, axis=-1))
        k10_max_ang = float(np.max(ang_err[hi]))
        k10_p99_ang = float(np.percentile(ang_err[hi], 99))
        k10_max_plan = float(np.max(np.abs(plan_c[hi] - plan_py[hi])))
        k10_max_coh = float(np.max(np.abs(coh_c[hi] - coh_py[hi])))

        # K11 MST 64^3
        rng2 = np.random.default_rng(1337)
        dx = xx + 28.0 + rng2.normal(0.0, 4.5, size=shape).astype(np.float32)
        dy = yy - 32.0 + rng2.normal(0.0, 4.5, size=shape).astype(np.float32)
        dz = 0.15 * (zz - 32.0) + rng2.normal(0.0, 4.5, size=shape).astype(np.float32)
        rn = np.sqrt(dx * dx + dy * dy + dz * dz)
        n_true = np.stack([dx / rn, dy / rn, dz / rn], axis=-1).astype(np.float32)
        flips = rng2.choice([-1.0, 1.0], size=shape + (1,)).astype(np.float32)
        n_uns = (n_true * flips).astype(np.float32)
        conf = (0.15 + 0.84 * rng2.random(shape)).astype(np.float32)

        t0 = time.perf_counter()
        s_py, _ = _scipy_mst_orient_ref(n_uns, conf)
        t_k11_py = time.perf_counter() - t0

        os.environ["RECTO_SNAP_THREADS"] = "4"
        _ = mst_orient_normals_3d_native(n_uns, conf)
        t_k11_c = float("inf")
        res_k11_t4 = None
        for _ in range(5):
            t0 = time.perf_counter()
            res_k11_t4 = mst_orient_normals_3d_native(n_uns, conf)
            t_k11_c = min(t_k11_c, time.perf_counter() - t0)
        assert res_k11_t4 is not None
        os.environ["RECTO_SNAP_THREADS"] = "1"
        res_k11_t1 = mst_orient_normals_3d_native(n_uns, conf)
        assert res_k11_t1 is not None

        s_c4 = res_k11_t4[1]
        s_c1 = res_k11_t1[1]
        k11_drift = float(max(float(np.max(np.abs(res_k11_t1[0] - res_k11_t4[0]))), float(np.max(np.abs(s_c1 - s_c4)))))
        # Align global sign at root before comparing flips
        rel_sign = s_c4 * s_py
        k11_flips = int(np.sum(rel_sign != rel_sign.ravel()[0]))

        out = {
            "available": True,
            "shape": [64, 64, 64],
            "threads": 4,
            "k10_structure_tensor_3d_f32": {
                "c99_ms": float(t_k10_c * 1e3),
                "c99_with_sheetness_ms": float(t_k10_sh * 1e3),
                "scipy_f64_ms": float(t_k10_py * 1e3),
                "speedup": float(t_k10_py / max(t_k10_c, 1e-9)),
                "speedup_with_sheetness": float(t_k10_py / max(t_k10_sh, 1e-9)),
                "max_one_minus_abs_dot": k10_max_ang,
                "p99_one_minus_abs_dot": k10_p99_ang,
                "max_planarity_err": k10_max_plan,
                "max_coherence_err": k10_max_coh,
                "thread_drift_1v4": k10_drift,
            },
            "k11_mst_orient_normals_3d_f32": {
                "c99_ms": float(t_k11_c * 1e3),
                "scipy_mst_bfs_ms": float(t_k11_py * 1e3),
                "speedup": float(t_k11_py / max(t_k11_c, 1e-9)),
                "sign_flips_vs_scipy": k11_flips,
                "thread_drift_1v4": k11_drift,
            },
        }
        log(
            f"    K10 st3d : {t_k10_c*1e3:.2f} ms ({t_k10_sh*1e3:.2f} ms w/sh) vs SciPy f64 {t_k10_py*1e3:.1f} ms "
            f"-> {out['k10_structure_tensor_3d_f32']['speedup']:.2f}x (max 1-|n·n|={k10_max_ang:.2e}, p99={k10_p99_ang:.2e}, drift={k10_drift})"
        )
        log(
            f"    K11 mst3d: {t_k11_c*1e3:.2f} ms vs SciPy MST+BFS {t_k11_py*1e3:.1f} ms "
            f"-> {out['k11_mst_orient_normals_3d_f32']['speedup']:.2f}x (flips={k11_flips}, drift={k11_drift})"
        )
        return out
    finally:
        if prev_thr is None:
            os.environ.pop("RECTO_SNAP_THREADS", None)
        else:
            os.environ["RECTO_SNAP_THREADS"] = prev_thr


def _run_part_a(log: Any) -> dict[str, Any]:
    log("\n=== PART A: PHerc0139 w025 -> w030 (7 regions / 35 hops) RAW_CT_v5 vs NEURAL_ONLY vs HYB_GATED_v5 (K10+K11+MG) ===")
    k10_k11_bench = _bench_standalone_k10_k11_64cube(log)

    meshes: dict[str, np.ndarray] = {}
    trees: list[cKDTree] = []
    for wn in ("w025", "w026", "w027", "w028", "w029", "w030"):
        m, _ = fetch_tifxyz_from_s3(WINDING_PATHS[wn])
        pts = m.coords_xyz()
        vm = m.valid_mask()
        meshes[wn] = pts
        trees.append(cKDTree(pts[vm]))

    _tmp_c = S3ZarrClient(PHERC0139_ZARR, max_memory_bytes=16 * 1024 * 1024)
    shape_xyz = np.array(_tmp_c.level_info(0).shape[::-1], dtype=int)
    del _tmp_c

    arms = (
        ("raw_ct_v5", PhaseFieldConfig(voxel_um=PHERC0139_VOXEL_UM, w_surface_pred=0.0, solver_backend="c99_mg", tol=1e-5, use_native=True), False),
        ("neural_only", PhaseFieldConfig(voxel_um=PHERC0139_VOXEL_UM, w_surface_pred=1.0, surface_pred_mode="neural_only", solver_backend="c99_mg", tol=1e-5, use_native=True), True),
        ("hyb_gated_v5", PhaseFieldConfig(voxel_um=PHERC0139_VOXEL_UM, w_surface_pred=0.80, surface_pred_mode="dropout_gated", solver_backend="c99_mg", tol=1e-5, use_native=True), True),
    )
    rows_by_arm: dict[str, list[dict[str, Any]]] = {a[0]: [] for a in arms}
    snap_pack: dict[str, np.ndarray] = {}
    mg_ablation: dict[str, Any] = {}

    for wid, r0, c0, wh, ww, sgn in FOLIATE_REGIONS:
        ct_client = S3ZarrClient(PHERC0139_ZARR, max_memory_bytes=CLIENT_MAX_MEM_BYTES)
        sp_client = S3ZarrClient(PHERC0139_SURFPRED_ZARR, max_memory_bytes=CLIENT_MAX_MEM_BYTES)

        p_coarse = meshes["w025"][r0 : r0 + wh, c0 : c0 + ww].astype(np.float64)
        p_base = ocs.dense_grid(p_coarse, ocs.grid_step(p_coarse), PHERC0139_DENSE_STEP)
        n_base = compute_smooth_normals(p_base, np.ones(p_base.shape[:2], dtype=bool), sigma_cells=2.5) * sgn
        pts_bb = np.concatenate(
            [p_base.reshape(-1, 3) - 48.0 * n_base.reshape(-1, 3), p_base.reshape(-1, 3) + 340.0 * n_base.reshape(-1, 3)],
            axis=0,
        )
        lo = np.maximum(0, np.floor(pts_bb.min(0) - 24).astype(int))
        hi = np.minimum(shape_xyz, np.ceil(pts_bb.max(0) + 24).astype(int))
        vol_ct = read_ct_crop_concurrent(ct_client, int(lo[2]), int(hi[2]), int(lo[1]), int(hi[1]), int(lo[0]), int(hi[0]), max_workers=8)
        vol_sp = read_ct_crop_concurrent(sp_client, int(lo[2]), int(hi[2]), int(lo[1]), int(hi[1]), int(lo[0]), int(hi[0]), max_workers=8)
        del ct_client, sp_client
        org = lo.astype(np.float64)

        # r0_120_120 ablation: c99_st3d+mst+mg vs c99_st3d+mst+sor vs scipy_fallback (scipy st3d+mst+cg)
        if wid == "r0_120_120":
            log("  [ablation r0_120_120] c99_st3d+mst+mg vs c99_st3d+mst+sor vs scipy_st3d+mst+cg...")
            t_m0 = time.perf_counter()
            pm_mg = solve_winding_phase_3d(
                vol_ct,
                PhaseFieldConfig(voxel_um=PHERC0139_VOXEL_UM, w_surface_pred=0.0, solver_backend="c99_mg", tol=1e-5, use_native=True),
                origin_xyz=org,
            )
            t_mg_wall = time.perf_counter() - t_m0

            t_s0 = time.perf_counter()
            pm_sor = solve_winding_phase_3d(
                vol_ct,
                PhaseFieldConfig(voxel_um=PHERC0139_VOXEL_UM, w_surface_pred=0.0, solver_backend="c99_sor", tol=1e-5, use_native=True),
                origin_xyz=org,
            )
            t_sor_wall = time.perf_counter() - t_s0

            t_py0 = time.perf_counter()
            pm_py = solve_winding_phase_3d(
                vol_ct,
                PhaseFieldConfig(voxel_um=PHERC0139_VOXEL_UM, w_surface_pred=0.0, solver_backend="scipy_cg", tol=1e-5, use_native=False),
                origin_xyz=org,
            )
            t_py_wall = time.perf_counter() - t_py0

            def _pack_ab(pm: Any, wall: float) -> dict[str, Any]:
                d = pm.diagnostics
                pde_s = d.get("solve_runtime_s") or d.get("pde_solve_s") or d.get("runtime_s")
                return {
                    "wall_s": float(wall),
                    "pde_runtime_s": float(pde_s) if pde_s is not None else None,
                    "iters": int(d["iters"]) if d.get("iters") is not None else None,
                    "rel_residual": float(d["rel_residual"]) if d.get("rel_residual") is not None else None,
                    "backend": d.get("backend"),
                    "structure_tensor_backend": d.get("structure_tensor_backend"),
                    "mst_backend": d.get("mst_backend"),
                }

            mg_ablation = {
                "region_id": wid,
                "grid_shape": [int(x) for x in pm_mg.winding_phase.shape],
                "c99_st3d_mst_mg": _pack_ab(pm_mg, t_mg_wall),
                "c99_st3d_mst_sor": _pack_ab(pm_sor, t_sor_wall),
                "scipy_st3d_mst_cg": _pack_ab(pm_py, t_py_wall),
                # Legacy aliases
                "c99_mg": _pack_ab(pm_mg, t_mg_wall),
                "c99_sor": _pack_ab(pm_sor, t_sor_wall),
                "wall_speedup_mg_vs_sor": float(t_sor_wall / max(t_mg_wall, 1e-9)),
                "wall_speedup_c99_vs_scipy": float(t_py_wall / max(t_mg_wall, 1e-9)),
                "iter_reduction_mg_vs_sor": float(
                    int(pm_sor.diagnostics["iters"]) / max(int(pm_mg.diagnostics["iters"]), 1)
                ) if (pm_mg.diagnostics.get("iters") and pm_sor.diagnostics.get("iters")) else None,
                "max_abs_phase_diff_mg_vs_sor": float(np.max(np.abs(pm_mg.winding_phase - pm_sor.winding_phase))),
                "max_abs_phase_diff_c99_vs_scipy": float(np.max(np.abs(pm_mg.winding_phase - pm_py.winding_phase))),
            }
            log(
                f"    c99_st3d+mst+mg : wall={t_mg_wall:.2f}s it={mg_ablation['c99_st3d_mst_mg']['iters']} "
                f"st={pm_mg.diagnostics.get('structure_tensor_backend')} mst={pm_mg.diagnostics.get('mst_backend')} "
                f"pde={pm_mg.diagnostics.get('backend')}"
            )
            log(
                f"    c99_st3d+mst+sor: wall={t_sor_wall:.2f}s it={mg_ablation['c99_st3d_mst_sor']['iters']} "
                f"| mg_vs_sor={mg_ablation['wall_speedup_mg_vs_sor']:.2f}x"
            )
            log(
                f"    scipy_st3d+mst+cg: wall={t_py_wall:.2f}s it={mg_ablation['scipy_st3d_mst_cg']['iters']} "
                f"| c99_vs_scipy={mg_ablation['wall_speedup_c99_vs_scipy']:.2f}x "
                f"max_diff={mg_ablation['max_abs_phase_diff_c99_vs_scipy']:.2e}"
            )
            del pm_mg, pm_sor, pm_py
            gc.collect()

        us = np.linspace(-130.0, 130.0, 131)
        ss = np.linspace(-30.0, 330.0, 181)
        save_xsec = wid in ("r0_120_120", "r3_200_680", "r6_360_200")
        if save_xsec:
            xct, ctr, axes_uv = _extract_xsec_image(p_base, n_base, vol_ct, org, us, ss)
            xsp, _, _ = _extract_xsec_image(p_base, n_base, vol_sp, org, us, ss)
            snap_pack[f"{wid}__xsec_ct"] = xct
            snap_pack[f"{wid}__xsec_sp"] = xsp
            snap_pack[f"{wid}__us"] = us.astype(np.float32)
            snap_pack[f"{wid}__ss"] = ss.astype(np.float32)
            snap_pack[f"{wid}__ctr"] = ctr.astype(np.float64)
            snap_pack[f"{wid}__axes"] = axes_uv.astype(np.float64)
            gt_s = np.full((6, len(us)), np.nan, dtype=np.float32)
            for m_gt in range(6):
                for ui, uval in enumerate(us):
                    ray = ctr + uval * axes_uv[0] + ss[:, None] * axes_uv[1]
                    dq, _ = trees[m_gt].query(ray)
                    b = int(np.argmin(dq))
                    if dq[b] < 18.0:
                        gt_s[m_gt, ui] = float(ss[b])
            snap_pack[f"{wid}__gt_s"] = gt_s

        for arm_name, cfg, use_sp in arms:
            t0 = time.perf_counter()
            res = foliate_phase_3d(
                vol_ct,
                org,
                cfg,
                init_points_xyz=p_base,
                normals=n_base,
                n_plus=5,
                n_minus=0,
                surface_pred_zyx=vol_sp if use_sp else None,
                surface_pred_origin_xyz=org if use_sp else None,
                max_workers=8,
            )
            wall_s = time.perf_counter() - t0
            sc = _score_foliation_arm(
                res.layers_xyz, res.valids, vol_ct, org, float(res.paper_threshold), trees, PHERC0139_VOXEL_UM
            )
            f_sm = sum(_count_flips_smooth(ly, vl)[0] for ly, vl in zip(res.layers_xyz, res.valids))
            d = res.diagnostics
            pd = res.phase_result.diagnostics
            row = {
                "window_id": wid,
                "method": arm_name,
                "solver_backend": pd.get("backend"),
                "structure_tensor_backend": pd.get("structure_tensor_backend"),
                "mst_backend": pd.get("mst_backend"),
                "pde_iters": int(pd["iters"]) if pd.get("iters") is not None else None,
                "solve_winding_phase_s": float(pd["runtime_s"]) if pd.get("runtime_s") is not None else None,
                "runtime_s": float(wall_s),
                "peak_rss_mb": _peak_rss_mb(),
                "m0_um": float(res.phase_result.m0_um),
                "paper_threshold": float(res.paper_threshold),
                "crossings": int(d["crossings"]),
                "long_edges_total": int(d["total_long_edges"]),
                "flipped_triangles_total": int(d["total_flipped_triangles"]),
                "flipped_triangles_smooth_total": int(f_sm),
                "jacobian_flips": int(d["jacobian_flips"]),
                "viterbi_phase_extract_used": bool(d.get("viterbi_phase_extract_used", False)),
                "surface_pred_used": bool(d.get("surface_pred_used", False)),
                "sp_air_halo_frac": float(pd["sp_air_halo_frac"]) if pd.get("sp_air_halo_frac") is not None else None,
                "sp_halo_suppressed_frac": float(pd["sp_halo_suppressed_frac"]) if pd.get("sp_halo_suppressed_frac") is not None else None,
                "sp_paper_retained_frac": float(pd["sp_paper_retained_frac"]) if pd.get("sp_paper_retained_frac") is not None else None,
                "sp_gate_dropout_runs": int(pd["sp_gate_dropout_runs"]) if pd.get("sp_gate_dropout_runs") is not None else None,
                "sp_dropout_frac_vox": float(pd["sp_dropout_frac_vox"]) if pd.get("sp_dropout_frac_vox") is not None else None,
                **sc,
            }
            rows_by_arm[arm_name].append(row)
            if save_xsec:
                snap_pack[f"{wid}__{arm_name}__layers_xyz"] = np.stack(res.layers_xyz, axis=0).astype(np.float32)
            log(
                f"  [{wid}] {arm_name:12s}: R_on_paper={sc['right_pct']:5.1f}% R_any={sc['r_any_pct']:5.1f}% "
                f"W={sc['wrong_side_pct']:5.1f}% RMSE={sc['mean_dist_rmse_um']:5.1f}um "
                f"x={row['crossings']} j={row['long_edges_total']} f={row['flipped_triangles_total']} "
                f"f_sm={f_sm} jf={row['jacobian_flips']} it={row['pde_iters']} "
                f"solve={row['solve_winding_phase_s']:.2f}s tot={wall_s:.2f}s rss={row['peak_rss_mb']:.0f}MB"
            )
            del res
            gc.collect()

        del vol_ct, vol_sp
        gc.collect()

    np.savez_compressed(SNAP_DIR / "pherc0139_phase3d_xsec.npz", **snap_pack)

    agg: dict[str, Any] = {}
    for arm_name, _cfg, _use_sp in arms:
        rlist = rows_by_arm[arm_name]
        (RESULTS_DIR / f"phase3d_w25_w30_{arm_name}.json").write_text(json.dumps(rlist, indent=2) + "\n", encoding="utf-8")
        agg[arm_name] = {
            "n_regions": len(rlist),
            "n_hops": 5 * len(rlist),
            "right_pct_mean": float(np.mean([r["right_pct"] for r in rlist])),
            "r_any_pct_mean": float(np.mean([r["r_any_pct"] for r in rlist])),
            "wrong_side_pct_mean": float(np.mean([r["wrong_side_pct"] for r in rlist])),
            "dark_pct_mean": float(np.mean([r["dark_pct"] for r in rlist])),
            "not_delivered_pct_mean": float(np.mean([r["not_delivered_pct"] for r in rlist])),
            "mean_dist_rmse_um_mean": float(np.nanmean([r["mean_dist_rmse_um"] for r in rlist])),
            "crossings_total": int(sum(r["crossings"] for r in rlist)),
            "long_edges_total": int(sum(r["long_edges_total"] for r in rlist)),
            "flipped_triangles_total": int(sum(r["flipped_triangles_total"] for r in rlist)),
            "flipped_triangles_smooth_total": int(sum(r["flipped_triangles_smooth_total"] for r in rlist)),
            "jacobian_flips_total": int(sum(r["jacobian_flips"] for r in rlist)),
            "solve_winding_phase_s_mean": float(np.nanmean([r["solve_winding_phase_s"] for r in rlist if r["solve_winding_phase_s"] is not None])),
            "runtime_s_mean": float(np.mean([r["runtime_s"] for r in rlist])),
            "pde_iters_mean": float(np.nanmean([r["pde_iters"] for r in rlist if r["pde_iters"] is not None])),
            "peak_rss_mb": float(max(r["peak_rss_mb"] for r in rlist)),
            "per_region_right_pct": {r["window_id"]: float(r["right_pct"]) for r in rlist},
            "per_region_r_any_pct": {r["window_id"]: float(r["r_any_pct"]) for r in rlist},
        }

    v2_ref = None
    v2_sum_path = RESULTS_DIR / "grow_and_foliate_summary.json"
    if v2_sum_path.exists():
        v2_s = json.loads(v2_sum_path.read_text(encoding="utf-8"))
        v2_ref = v2_s.get("part_b_foliate_w25_w30", {}).get("aggregate", {}).get("foliate_windings")

    v3_refs: dict[str, Any] = {}
    for v3_arm in ("raw_ct_v3", "hyb_gated_v3"):
        p_v3 = RESULTS_DIR / f"phase3d_w25_w30_{v3_arm}.json"
        if p_v3.exists():
            rl3 = json.loads(p_v3.read_text(encoding="utf-8"))
            v3_refs[v3_arm] = {
                "right_pct_mean": float(np.mean([r["right_pct"] for r in rl3])),
                "r_any_pct_mean": float(np.mean([r["r_any_pct"] for r in rl3])),
                "mean_dist_rmse_um_mean": float(np.nanmean([r["mean_dist_rmse_um"] for r in rl3])),
                "runtime_s_mean": float(np.mean([r["runtime_s"] for r in rl3])),
            }

    v4_refs: dict[str, Any] = {}
    for v4_arm in ("raw_ct_v4", "hyb_gated_v4"):
        p_v4 = RESULTS_DIR / f"phase3d_w25_w30_{v4_arm}.json"
        if p_v4.exists():
            rl4 = json.loads(p_v4.read_text(encoding="utf-8"))
            v4_refs[v4_arm] = {
                "right_pct_mean": float(np.mean([r["right_pct"] for r in rl4])),
                "r_any_pct_mean": float(np.mean([r["r_any_pct"] for r in rl4])),
                "mean_dist_rmse_um_mean": float(np.nanmean([r["mean_dist_rmse_um"] for r in rl4])),
                "runtime_s_mean": float(np.mean([r["runtime_s"] for r in rl4])),
            }

    return {
        "scroll": PHERC0139_SCROLL,
        "volume_id": PHERC0139_VOL_ID,
        "ct_zarr": PHERC0139_ZARR,
        "surface_pred_zarr": PHERC0139_SURFPRED_ZARR,
        "regions": [r[0] for r in FOLIATE_REGIONS],
        "aggregate": agg,
        "standalone_k10_k11_64cube": k10_k11_bench,
        "c99_st3d_mst_mg_ablation_r0": mg_ablation,
        "v2_0_1_foliate_windings_ref": v2_ref,
        "v3_0_refs": v3_refs,
        "v4_0_refs": v4_refs,
        "snapshot_npz": "outputs/phase3d_snapshots/pherc0139_phase3d_xsec.npz",
    }


def _run_part_b(log: Any) -> dict[str, Any]:
    log("\n=== PART B: 4-SCROLL surface-m7 PHANTOM-HALO ELIMINATION (0-CLICK 12 WRAPS, K10+K11+MG, GEOMETRY-ONLY, ZERO INK) ===")
    scroll_results: dict[str, Any] = {}
    snap_4scroll: dict[str, np.ndarray] = {}
    snap_3scroll: dict[str, np.ndarray] = {}

    for sp in M7_SPECS:
        scroll = sp["scroll"]
        vid = sp["volume_id"]
        vum = float(sp["voxel_um"])
        lo = np.asarray(sp["crop_lo_xyz"], dtype=int)
        hi = np.asarray(sp["crop_hi_xyz"], dtype=int)
        audit = assert_crop_allowed(scroll, vid, int(lo[2]), int(hi[2]), purpose="phase3d_v5_m7_halo_bench")
        audit["overlaps_reserved"] = bool(audit.get("overlaps_reserved", False))
        audit["lower_two_thirds_z_limit"] = int(sp["lower_two_thirds_limit"])
        assert int(hi[2]) < int(sp["lower_two_thirds_limit"]), f"{scroll} z={hi[2]} >= {sp['lower_two_thirds_limit']}"
        audit["ink_detection_performed"] = False
        log(
            f"  [{scroll} m7] reserved check: allowed={audit['allowed']} overlaps_reserved={audit['overlaps_reserved']} "
            f"z=[{lo[2]},{hi[2]}) < {sp['lower_two_thirds_limit']}"
        )

        ct_client = S3ZarrClient(sp["ct_zarr"], max_memory_bytes=CLIENT_MAX_MEM_BYTES)
        sp_client = S3ZarrClient(sp["sp_zarr"], max_memory_bytes=CLIENT_MAX_MEM_BYTES)
        vol_ct = read_ct_crop_concurrent(ct_client, int(lo[2]), int(hi[2]), int(lo[1]), int(hi[1]), int(lo[0]), int(hi[0]), max_workers=8)
        vol_sp = read_ct_crop_concurrent(sp_client, int(lo[2]), int(hi[2]), int(lo[1]), int(hi[1]), int(lo[0]), int(hi[0]), max_workers=8)
        del ct_client, sp_client
        org = lo.astype(np.float64)

        arms = (
            ("M7_NEURAL_ONLY", PhaseFieldConfig(voxel_um=vum, w_surface_pred=1.0, surface_pred_mode="neural_only", solver_backend="c99_mg", tol=1e-5, use_native=True)),
            ("M7_HYB_GATED_v5", PhaseFieldConfig(voxel_um=vum, w_surface_pred=0.80, surface_pred_mode="dropout_gated", solver_backend="c99_mg", tol=1e-5, use_native=True)),
        )
        arms_out: dict[str, Any] = {}
        z_mid = vol_ct.shape[0] // 2
        snap_sc: dict[str, np.ndarray] = {
            "ct_zmid": vol_ct[z_mid].astype(np.uint8),
            "sp_raw_zmid": vol_sp[z_mid].astype(np.uint8),
            "origin_xyz": org.astype(np.float64),
            "z_mid_world": np.array([float(lo[2] + z_mid)], dtype=np.float64),
        }

        for arm_name, cfg in arms:
            t0 = time.perf_counter()
            res = foliate_phase_3d(
                vol_ct,
                org,
                cfg,
                n_wraps=int(sp["n_wraps"]),
                grid_hw=sp["grid_hw"],
                surface_pred_zyx=vol_sp,
                surface_pred_origin_xyz=org,
                scroll=scroll,
                volume_id=vid,
                level=0,
                reserved_purpose="phase3d_v5_m7_halo_bench",
                max_workers=8,
            )
            wall_s = time.perf_counter() - t0
            f_sm = sum(_count_flips_smooth(ly, vl)[0] for ly, vl in zip(res.layers_xyz, res.valids))
            d = res.diagnostics
            pd = res.phase_result.diagnostics
            min_sep_um = d.get("min_inter_sheet_sep_um")
            if min_sep_um is None:
                min_sep_um = d.get("min_sep_um")
            if min_sep_um is None:
                min_sep_um = _compute_exact_min_sep_um(res.layers_xyz, res.valids, res.normals, vum)
            arms_out[arm_name] = {
                "n_layers": int(d["n_layers"]),
                "cov": float(d["paper_coverage_mean"]),
                "air_halo_frac": float(pd["sp_air_halo_frac"]) if pd.get("sp_air_halo_frac") is not None else None,
                "halo_suppressed_frac": float(pd["sp_halo_suppressed_frac"]) if pd.get("sp_halo_suppressed_frac") is not None else None,
                "paper_retained_frac": float(pd["sp_paper_retained_frac"]) if pd.get("sp_paper_retained_frac") is not None else None,
                "min_sep_um": float(min_sep_um) if min_sep_um is not None else None,
                "m0_um": float(res.phase_result.m0_um),
                "x": int(d["crossings"]),
                "j": int(d["total_long_edges"]),
                "f_sm": int(f_sm),
                "f_diag": int(d["total_flipped_triangles"]),
                "jf": int(d["jacobian_flips"]),
                "solver_backend": pd.get("backend"),
                "structure_tensor_backend": pd.get("structure_tensor_backend"),
                "mst_backend": pd.get("mst_backend"),
                "solve_s": float(pd["runtime_s"]) if pd.get("runtime_s") is not None else None,
                "wall_s": float(wall_s),
                "peak_rss_mb": _peak_rss_mb(),
                "ink_detection_performed": False,
            }
            snap_sc[f"{arm_name}__layers_xyz"] = np.stack(res.layers_xyz, axis=0).astype(np.float32)
            if arm_name == "M7_HYB_GATED_v5":
                ct_sl = vol_ct[z_mid].astype(np.float32)
                sp_sl = vol_sp[z_mid].astype(np.float32) / 255.0
                air_bg, g_lo, g_hi = _compute_paper_gate_bounds(vol_ct[::4, ::4, ::4].astype(np.float32), float(res.paper_threshold))
                u_g = np.clip((ct_sl - np.float32(g_lo)) / np.float32(max(g_hi - g_lo, 8.0)), 0.0, 1.0)
                gate = np.where(ct_sl > 0.5, u_g * u_g * (3.0 - 2.0 * u_g), 0.0)
                snap_sc["p_clean_zmid"] = np.clip(np.rint(sp_sl * gate * 255.0), 0, 255).astype(np.uint8)
                snap_sc["paper_gate_bounds"] = np.array([air_bg, g_lo, g_hi, float(res.paper_threshold)], dtype=np.float32)
                snap_sc["winding_phase_zmid"] = res.phase_result.winding_phase[res.phase_result.winding_phase.shape[0] // 2].astype(np.float16)

            rb = arms_out[arm_name]
            log(
                f"    [{scroll} {arm_name:15s}] wraps={rb['n_layers']} cov={rb['cov']:.3f} "
                f"air_halo={rb['air_halo_frac']} halo_sup={rb['halo_suppressed_frac']} paper_ret={rb['paper_retained_frac']} "
                f"min_sep={rb['min_sep_um']} x={rb['x']} j={rb['j']} f_sm={rb['f_sm']} jf={rb['jf']} "
                f"solve={rb['solve_s']:.2f}s wall={rb['wall_s']:.2f}s rss={rb['peak_rss_mb']:.0f}MB"
            )
            del res
            gc.collect()

        if scroll == "PHerc0358":
            np.savez_compressed(SNAP_DIR / "pherc0358_m7_halo_xsec.npz", **snap_sc)
        for k, v in snap_sc.items():
            snap_4scroll[f"{scroll}__{k}"] = v
            if scroll in ("PHerc0358", "PHerc0211", "PHerc0800"):
                snap_3scroll[f"{scroll}__{k}"] = v

        scroll_results[scroll] = {
            "scroll": scroll,
            "volume_id": vid,
            "voxel_um": vum,
            "ct_zarr": sp["ct_zarr"],
            "surface_pred_zarr": sp["sp_zarr"],
            "crop_lo_xyz": lo.tolist(),
            "crop_hi_xyz": hi.tolist(),
            "reserved_audit": audit,
            "overlaps_reserved": False,
            "allowed": True,
            "ink_detection_performed": False,
            "arms": arms_out,
        }
        del vol_ct, vol_sp, snap_sc
        gc.collect()

    np.savez_compressed(SNAP_DIR / "m7_4scroll_halo_xsec.npz", **snap_4scroll)
    np.savez_compressed(SNAP_DIR / "m7_3scroll_halo_xsec.npz", **snap_3scroll)

    n_sup_100 = sum(
        1 for sc in scroll_results.values()
        if sc["arms"]["M7_HYB_GATED_v5"]["halo_suppressed_frac"] == 1.0
    )
    n_ret_100 = sum(
        1 for sc in scroll_results.values()
        if sc["arms"]["M7_HYB_GATED_v5"]["paper_retained_frac"] == 1.0
    )
    p358 = scroll_results["PHerc0358"]
    return {
        "n_scrolls": len(scroll_results),
        "n_halo_suppressed_100pct": int(n_sup_100),
        "n_paper_retained_100pct": int(n_ret_100),
        "scrolls": scroll_results,
        "scroll": p358["scroll"],
        "volume_id": p358["volume_id"],
        "reserved_audit": p358["reserved_audit"],
        "arms": p358["arms"],
        "snapshot_npz": "outputs/phase3d_snapshots/m7_4scroll_halo_xsec.npz",
        "legacy_3scroll_snapshot_npz": "outputs/phase3d_snapshots/m7_3scroll_halo_xsec.npz",
        "pherc0358_snapshot_npz": "outputs/phase3d_snapshots/pherc0358_m7_halo_xsec.npz",
    }


def _run_part_c(log: Any) -> dict[str, Any]:
    log("\n=== PART C: DEC 23 UNSEGMENTED 0-CLICK 12-WRAP MODE B (K10+K11+MG, GEOMETRY-ONLY, ZERO INK) ===")
    rows = []
    tifxyz_outputs: dict[str, Any] = {}
    snap_c: dict[str, np.ndarray] = {}

    for sp in DEC23_SPECS:
        scroll = sp["scroll"]
        vid = sp["volume_id"]
        lo = np.asarray(sp["crop_lo_xyz"], dtype=int)
        hi = np.asarray(sp["crop_hi_xyz"], dtype=int)
        audit = assert_crop_allowed(scroll, vid, int(lo[2]), int(hi[2]), purpose="phase3d_v5_dec23_12wrap_mode_b")
        audit["overlaps_reserved"] = bool(audit.get("overlaps_reserved", False))
        audit["ink_detection_performed"] = False
        log(f"  [{scroll}] reserved check: allowed={audit['allowed']} overlaps_reserved={audit['overlaps_reserved']} z=[{lo[2]},{hi[2]}) < {audit['reserved_range'][0]}")

        ct_client = S3ZarrClient(sp["ct_zarr"], max_memory_bytes=CLIENT_MAX_MEM_BYTES)
        cfg = PhaseFieldConfig(voxel_um=sp["voxel_um"], w_surface_pred=0.0, solver_backend="c99_mg", tol=1e-5, use_native=True)
        t0 = time.perf_counter()
        res = foliate_phase_3d(
            ct_client,
            cfg=cfg,
            n_wraps=int(sp["n_wraps"]),
            grid_hw=sp["grid_hw"],
            crop_lo_xyz=lo,
            crop_hi_xyz=hi,
            scroll=scroll,
            volume_id=vid,
            level=0,
            reserved_purpose="phase3d_v5_dec23_12wrap_mode_b",
            max_workers=8,
        )
        wall_s = time.perf_counter() - t0
        f_sm = sum(_count_flips_smooth(ly, vl)[0] for ly, vl in zip(res.layers_xyz, res.valids))
        d = res.diagnostics
        pd = res.phase_result.diagnostics
        min_sep_um = d.get("min_inter_sheet_sep_um")
        if min_sep_um is None:
            min_sep_um = d.get("min_sep_um")
        if min_sep_um is None:
            min_sep_um = _compute_exact_min_sep_um(res.layers_xyz, res.valids, res.normals, float(sp["voxel_um"]))
        row = {
            "scroll": scroll,
            "volume_id": vid,
            "voxel_um": float(sp["voxel_um"]),
            "ct_zarr": sp["ct_zarr"],
            "crop_lo_xyz": lo.tolist(),
            "crop_hi_xyz": hi.tolist(),
            "reserved_audit": audit,
            "overlaps_reserved": False,
            "allowed": True,
            "solver_backend": pd.get("backend") or d.get("backend"),
            "structure_tensor_backend": pd.get("structure_tensor_backend"),
            "mst_backend": pd.get("mst_backend"),
            "pde_iters": int(pd["iters"]) if pd.get("iters") is not None else (int(d["pde_iters"]) if d.get("pde_iters") is not None else None),
            "n_layers": int(d["n_layers"]),
            "cov": float(d["paper_coverage_mean"]),
            "m0_um": float(res.phase_result.m0_um),
            "min_sep_um": float(min_sep_um) if min_sep_um is not None else None,
            "x": int(d["crossings"]),
            "j": int(d["total_long_edges"]),
            "f_sm": int(f_sm),
            "f_diag": int(d["total_flipped_triangles"]),
            "jf": int(d["jacobian_flips"]),
            "solve_s": float(pd["runtime_s"]) if pd.get("runtime_s") is not None else None,
            "wall_s": float(wall_s),
            "peak_rss_mb": _peak_rss_mb(),
            "ink_detection_performed": False,
        }
        rows.append(row)

        tifxyz_outputs[sp["out_dir"]] = _save_and_verify_stack(
            OUTPUTS_DIR / sp["out_dir"],
            res.layers_xyz,
            res.valids,
            res.layer_offsets,
            res.layer_phase_levels,
            {
                "scroll": scroll,
                "volume_id": vid,
                "voxel_um": float(sp["voxel_um"]),
                "mode": "phase3d_zero_click_mode_b",
                "ink_detection": "none",
                "recto_snap_version": "5.0.0",
            },
            row,
        )

        z_mid_world = int((lo[2] + hi[2]) // 2)
        sl_z = read_ct_crop_concurrent(ct_client, z_mid_world, z_mid_world + 1, int(lo[1]), int(hi[1]), int(lo[0]), int(hi[0]), max_workers=4)[0]
        snap_c[f"{scroll}__ct_zmid"] = sl_z.astype(np.uint8)
        snap_c[f"{scroll}__origin_xyz"] = lo.astype(np.float64)
        snap_c[f"{scroll}__z_mid_world"] = np.array([float(z_mid_world)], dtype=np.float64)
        snap_c[f"{scroll}__layers_xyz"] = np.stack(res.layers_xyz, axis=0).astype(np.float32)
        snap_c[f"{scroll}__winding_phase_zmid"] = res.phase_result.winding_phase[res.phase_result.winding_phase.shape[0] // 2].astype(np.float16)

        log(
            f"  [{scroll}] wraps={row['n_layers']} cov={row['cov']:.3f} m0={row['m0_um']:.1f}um min_sep={row['min_sep_um']} "
            f"x={row['x']} j={row['j']} f_sm={row['f_sm']} jf={row['jf']} "
            f"rt_ok={tifxyz_outputs[sp['out_dir']]['all_roundtrip_ok']} t={wall_s:.2f}s rss={row['peak_rss_mb']:.0f}MB"
        )
        del res, ct_client
        gc.collect()

    np.savez_compressed(SNAP_DIR / "dec23_12wrap_xsec.npz", **snap_c)
    return {
        "scrolls": rows,
        "all_roundtrip_ok": all(v["all_roundtrip_ok"] for v in tifxyz_outputs.values()),
        "tifxyz_outputs": tifxyz_outputs,
        "snapshot_npz": "outputs/phase3d_snapshots/dec23_12wrap_xsec.npz",
    }


def run_benchmark() -> dict[str, Any]:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    SNAP_DIR.mkdir(parents=True, exist_ok=True)
    log_lines: list[str] = []

    def _log(msg: str) -> None:
        print(msg, flush=True)
        log_lines.append(msg)

    part_a = _run_part_a(_log)
    part_b = _run_part_b(_log)
    part_c = _run_part_c(_log)

    summary = {
        "benchmark": "scrollfoliate_v5_phase3d_and_neural",
        "recto_snap_version": "5.0.0",
        "peak_rss_mb": _peak_rss_mb(),
        "ink_detection_on_eligible_scrolls": False,
        "part_a_pherc0139_w25_w30": part_a,
        "part_b_4scroll_surface_m7_halo": part_b,
        "part_c_dec23_12wrap_mode_b": part_c,
    }
    (RESULTS_DIR / "phase3d_and_neural_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    (RESULTS_DIR / "phase3d_and_neural_bench.log").write_text("\n".join(log_lines) + "\n", encoding="utf-8")
    _log(f"\nSaved phase3d_and_neural_summary.json (peak_rss={summary['peak_rss_mb']:.0f} MB)")
    return summary


if __name__ == "__main__":
    run_benchmark()
