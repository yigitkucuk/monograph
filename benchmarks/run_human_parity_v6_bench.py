"""v6.1 Human-Mesh Parity Benchmark (PHercParis4 477 deg + all 6 Greek columns, L2 & L1).

STRICT ZERO-LEAKAGE ARCHITECTURE (enforced via separate OS subprocesses):
  - Phase 1 (SOLVER ONLY — ``solve-477``, ``solve-6col``):
      NEVER imports/instantiates/reads ``ink-3d.zarr``, ``inklabels.zarr``,
      ``supervision.zarr``, or published human ``.tifxyz`` meshes. Inputs are STRICTLY:
      raw CT (L2 + L1), public ``surface-m7-L2``, optional public umbilicus polyline,
      and the single 3D click per target (``CTR_L2`` for 477 deg; ``seed_l2_xyz`` for
      each of the 6 Greek columns). Logs uncontaminated ``solver_peak_rss_mb`` separately.
  - Phase 2 (POST-HOC EVAL ONLY — ``eval-477``, ``eval-6col``):
      Evaluates BOTH ``Stage1_m7`` (pre-L1) and ``Stage2_m7+L1`` (L2->L1 4.80 um) verbatim
      against ``published_human_mesh`` using the exact evaluators from
      ``run_full_passage_isosurface_bench.py`` (477 deg) and
      ``run_oneclick_greek_ink_bench.py`` (6 columns, L2 s0/+-18um slab & L1 exact slice),
      compares against saved v4/v5/v6.0 baselines, and computes paired Wilcoxon p-values.

Compliance: Public ``PHercParis4`` ONLY (``is_eligible_scroll("PHercParis4") == False``).
ZERO ink detection on any eligible Grand Prize scroll. ZERO gcloud calls.

Outputs:
  - ``results/human_parity_477deg_v6_arrays.npz``
  - ``results/human_parity_6col_v6_arrays.npz``
  - ``results/human_parity_v6_summary.json``
"""
from __future__ import annotations

import argparse
import gc
import json
import resource
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
from scipy import ndimage, stats
from scipy.spatial import cKDTree

TRACK_ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = TRACK_ROOT / "results"
CACHE_ROOT = Path("/Users/yigitkucuk/Documents/marrow/.vesuvius-cache/community_eval")
TMP_DIR = CACHE_ROOT / "human_parity_v6_tmp"
P4_UMB_JSON = CACHE_ROOT / "paris4/umbilicus.json"
if str(TRACK_ROOT) not in sys.path:
    sys.path.insert(0, str(TRACK_ROOT))

from recto_snap import (  # noqa: E402
    SeededM7SheetConfig,
    compute_smooth_normals,
    compute_surface_area_cm2,
    extract_seeded_m7_sheet,
)
from recto_snap._standalone_io import S3ZarrClient, is_eligible_scroll  # noqa: E402
from recto_snap.isosurface import count_smooth_normal_flips  # noqa: E402
from recto_snap.normal_field import densify_grid  # noqa: E402

CT_ZARR = "PHercParis4/volumes/20260411134726-2.400um-0.2m-78keV-masked.zarr/"
M7_L2_ZARR = "PHercParis4/representations/predictions/surfaces/20260411134726-surface-20260413222639-surface-m7-L2-th0.2.zarr/"
INK_ZARR = "PHercParis4/representations/predictions/ink-3d/20260411134726-ink3d-20260428123845-v3-78k-fullsup.zarr/"

PUB_477_MESH = "PHercParis4/segments/20231012184424/mesh/20231012184424-on-20260411134726-2.4um.tifxyz/"
PUB_477_LABELS = "PHercParis4/segments/20231012184424/ink-labels/2.4um-volume-20260411134726/20260918/"

L2_LEVEL = 2
L1_LEVEL = 1
L2_VOXEL_UM = 9.60
L1_VOXEL_UM = 4.80
CTR_L2 = np.array([3691.6, 4992.8, 15156.7], dtype=np.float64)
CROP_LO_L2 = np.array([3616, 3824, 13696], dtype=np.int32)
CROP_HI_L2 = np.array([5344, 5808, 16920], dtype=np.int32)
SLAB_OFFSETS_UM = np.array([-18.0, -9.0, 0.0, 9.0, 18.0], dtype=np.float64)
SLAB_OFFSETS_VOX_L2 = SLAB_OFFSETS_UM / L2_VOXEL_UM

# Exact 6 public PHercParis4 Greek columns from run_oneclick_greek_ink_bench.py
# (generations & step_vox are the exact pre-existing spherical search parameters!)
REGIONS: list[dict[str, Any]] = [
    {
        "region_id": "KISPOT_20231012184424",
        "letters": "ΚΙCΠ / ΡΗΤΟ",
        "segment_id": "20231012184424",
        "tifxyz_path": "PHercParis4/segments/20231012184424/mesh/20231012184424-on-20260411134726-2.4um.tifxyz/",
        "inklabels_prefix": "PHercParis4/segments/20231012184424/ink-labels/2.4um-volume-20260411134726/20260918/",
        "coord_mode": "l4",
        "l4_r0": 1000, "l4_r1": 1280, "l4_c0": 820, "l4_c1": 1300,
        "mesh_stride": 2,
        "seed_l2_xyz": [4317.73, 5084.81, 14284.26],
        "generations": 70, "step_vox": 14.0,
    },
    {
        "region_id": "THHP_20231106155351",
        "letters": "ΘΗΠ",
        "segment_id": "20231106155351",
        "tifxyz_path": "PHercParis4/segments/20231106155351/mesh/20231106155351-on-20260411134726-2.4um.tifxyz/",
        "inklabels_prefix": "PHercParis4/segments/20231106155351/ink-labels/2.4um-volume-20260411134726/20260918/",
        "coord_mode": "l4",
        "l4_r0": 860, "l4_r1": 1080, "l4_c0": 1040, "l4_c1": 1440,
        "mesh_stride": 2,
        "seed_l2_xyz": [4128.10, 3792.00, 11371.74],
        "generations": 60, "step_vox": 14.0,
    },
    {
        "region_id": "NTOY_20231210121321",
        "letters": "ΝΤΟΥ",
        "segment_id": "20231210121321",
        "tifxyz_path": "PHercParis4/segments/20231210121321/mesh/20231210121321-on-20260411134726-2.4um.tifxyz/",
        "inklabels_prefix": "PHercParis4/segments/20231210121321/ink-labels/2.4um-volume-20260411134726/20260918/",
        "coord_mode": "l4",
        "l4_r0": 80, "l4_r1": 320, "l4_c0": 1320, "l4_c1": 1740,
        "mesh_stride": 2,
        "seed_l2_xyz": [3866.30, 6055.80, 17520.00],
        "generations": 64, "step_vox": 14.0,
    },
    {
        "region_id": "PO_20230702185753",
        "letters": "Ρ Ο",
        "segment_id": "20230702185753",
        "tifxyz_path": "PHercParis4/segments/20230702185753/mesh/20230702185753-on-20260411134726-2.4um.tifxyz/",
        "inklabels_prefix": "PHercParis4/segments/20230702185753/ink-labels/2.4um-volume-20260411134726/20260918/",
        "coord_mode": "l0",
        "l0_r0": 5632, "l0_r1": 8192, "l0_c0": 10752, "l0_c1": 13312,
        "mesh_stride": 1,
        "seed_l2_xyz": [4806.57, 5214.17, 17152.47],
        "generations": 32, "step_vox": 12.0,
    },
    {
        "region_id": "TH_20231016151002",
        "letters": "Θ Η",
        "segment_id": "20231016151002",
        "tifxyz_path": "PHercParis4/segments/20231016151002/mesh/20231016151002-on-20260411134726-2.4um.tifxyz/",
        "inklabels_prefix": "PHercParis4/segments/20231016151002/ink-labels/2.4um-volume-20260411134726/20260918/",
        "coord_mode": "l0",
        "l0_r0": 9728, "l0_r1": 12288, "l0_c0": 20992, "l0_c1": 23552,
        "mesh_stride": 1,
        "seed_l2_xyz": [4520.00, 5143.35, 16111.60],
        "generations": 32, "step_vox": 12.0,
    },
    {
        "region_id": "AT_20231031143852",
        "letters": "Α Τ",
        "segment_id": "20231031143852",
        "tifxyz_path": "PHercParis4/segments/20231031143852/mesh/20231031143852-on-20260411134726-2.4um.tifxyz/",
        "inklabels_prefix": "PHercParis4/segments/20231031143852/ink-labels/2.4um-volume-20260411134726/20260918/",
        "coord_mode": "l0",
        "l0_r0": 27136, "l0_r1": 29696, "l0_c0": 27136, "l0_c1": 29696,
        "mesh_stride": 1,
        "seed_l2_xyz": [4411.54, 2997.82, 8587.98],
        "generations": 32, "step_vox": 12.0,
    },
]

OUT_477_NPZ = RESULTS_DIR / "human_parity_477deg_v6_arrays.npz"
OUT_6COL_NPZ = RESULTS_DIR / "human_parity_6col_v6_arrays.npz"
OUT_SUMMARY_JSON = RESULTS_DIR / "human_parity_v6_summary.json"


def _configure_tag(tag: str) -> None:
    """Route temporary NPZs and candidate outputs into an isolated tag namespace (e.g. `v62`)
    so verified baseline files (`v6`) are never overwritten during candidate runs."""
    global TMP_DIR, OUT_477_NPZ, OUT_6COL_NPZ, OUT_SUMMARY_JSON
    t = tag.strip()
    if not t or t == "v6":
        return
    TMP_DIR = CACHE_ROOT / f"human_parity_{t}_tmp"
    OUT_477_NPZ = RESULTS_DIR / f"human_parity_477deg_{t}_arrays.npz"
    OUT_6COL_NPZ = RESULTS_DIR / f"human_parity_6col_{t}_arrays.npz"
    OUT_SUMMARY_JSON = RESULTS_DIR / f"human_parity_{t}_summary.json"


def _assert_public_p4() -> None:
    if is_eligible_scroll("PHercParis4"):
        raise RuntimeError("Compliance refusal: PHercParis4 unexpectedly marked eligible!")


def _load_public_p4_umbilicus() -> np.ndarray | None:
    if not P4_UMB_JSON.exists():
        return None
    d = json.loads(P4_UMB_JSON.read_text())
    cps = d.get("control_points") or []
    if len(cps) < 2:
        return None
    pts = np.array([[float(p["x"]), float(p["y"]), float(p["z"])] for p in cps], dtype=np.float64)
    return pts[np.argsort(pts[:, 2])]


def _rss_mb() -> float:
    ru = float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    return ru / 1e6 if sys.platform == "darwin" else ru / 1e3


def _pack_u8(arr: np.ndarray) -> np.ndarray:
    return np.where(np.isfinite(arr), np.clip(np.rint(arr), 0, 255), 0).astype(np.uint8)


def _pr_auc(y_true: np.ndarray, y_score: np.ndarray) -> float:
    y = np.asarray(y_true, dtype=np.float64)
    s = np.asarray(y_score, dtype=np.float64)
    n1 = float(y.sum())
    if n1 <= 0.0:
        return float("nan")
    order = np.argsort(-s, kind="mergesort")
    ys, ss = y[order], s[order]
    distinct = np.r_[np.where(np.diff(ss))[0], len(ss) - 1]
    tps = np.cumsum(ys)[distinct]
    fps = (1 + distinct) - tps
    prec = tps / (tps + fps)
    rec = tps / n1
    return float(np.sum((rec - np.r_[0.0, rec[:-1]]) * prec))


def _roc_auc(y_true: np.ndarray, y_score: np.ndarray) -> float:
    y = np.asarray(y_true, dtype=bool)
    s = np.asarray(y_score, dtype=np.float64)
    n1, n0 = int(y.sum()), int((~y).sum())
    if n1 == 0 or n0 == 0:
        return float("nan")
    ranks = stats.rankdata(s)
    return float((ranks[y].sum() - n1 * (n1 + 1) / 2.0) / (n1 * n0))


def _best_f05_thr(y_true: np.ndarray, y_score: np.ndarray) -> float:
    best_t, best_v = 0.25, -1.0
    yt = np.asarray(y_true, dtype=bool)
    for thr in np.linspace(0.05, 0.70, 27):
        yp = y_score >= thr
        tp = float(np.sum(yt & yp))
        fp = float(np.sum(~yt & yp))
        fn = float(np.sum(yt & ~yp))
        den = 1.25 * tp + 0.25 * fn + fp
        v = 1.25 * tp / den if den > 0 else 0.0
        if v > best_v:
            best_v, best_t = v, float(thr)
    return best_t


def _sample_trilinear(
    client: S3ZarrClient,
    coords_xyz: np.ndarray,
    valid: np.ndarray | None = None,
    *,
    level: int = L2_LEVEL,
    workers: int = 8,
) -> np.ndarray:
    info = client.level_info(level)
    cz, cy, cx = info.chunks
    sz, sy, sx = info.shape
    pts_full = np.asarray(coords_xyz, dtype=np.float64)
    out = np.full(pts_full.shape[:2], np.nan, dtype=np.float32)
    m = np.isfinite(pts_full).all(axis=-1)
    if valid is not None:
        m &= np.asarray(valid, dtype=bool)
    m &= (
        (pts_full[..., 0] >= 0.0) & (pts_full[..., 0] <= sx - 1.001)
        & (pts_full[..., 1] >= 0.0) & (pts_full[..., 1] <= sy - 1.001)
        & (pts_full[..., 2] >= 0.0) & (pts_full[..., 2] <= sz - 1.001)
    )
    if not m.any():
        return out
    p = pts_full[m]
    z0, y0, x0 = np.floor(p[:, 2]).astype(int), np.floor(p[:, 1]).astype(int), np.floor(p[:, 0]).astype(int)
    fz, fy, fx = p[:, 2] - z0, p[:, 1] - y0, p[:, 0] - x0
    cset: set[tuple[int, int, int]] = set()
    for dz in (0, 1):
        for dy in (0, 1):
            for dx in (0, 1):
                for u in np.unique(np.stack([(z0 + dz) // cz, (y0 + dy) // cy, (x0 + dx) // cx], axis=1), axis=0):
                    cset.add((int(u[0]), int(u[1]), int(u[2])))

    def _fetch(u: tuple[int, int, int]):
        a0, b0, c0 = u[0] * cz, u[1] * cy, u[2] * cx
        return u, client.read_3d_box(a0, min(a0 + cz, sz), b0, min(b0 + cy, sy), c0, min(c0 + cx, sx), level=level)

    cache: dict[tuple[int, int, int], np.ndarray] = {}
    with ThreadPoolExecutor(max_workers=workers) as ex:
        for u, arr in ex.map(_fetch, sorted(cset)):
            cache[u] = arr

    def _g(zi: np.ndarray, yi: np.ndarray, xi: np.ndarray) -> np.ndarray:
        vals = np.empty(len(zi), dtype=np.float64)
        ids = np.stack([zi // cz, yi // cy, xi // cx], axis=1)
        for u in np.unique(ids, axis=0):
            tu = (int(u[0]), int(u[1]), int(u[2]))
            sel = (ids == u).all(axis=1)
            arr = cache[tu]
            vals[sel] = arr[zi[sel] - tu[0] * cz, yi[sel] - tu[1] * cy, xi[sel] - tu[2] * cx]
        return vals

    out[m] = (
        _g(z0, y0, x0) * (1 - fz) * (1 - fy) * (1 - fx)
        + _g(z0, y0, x0 + 1) * (1 - fz) * (1 - fy) * fx
        + _g(z0, y0 + 1, x0) * (1 - fz) * fy * (1 - fx)
        + _g(z0, y0 + 1, x0 + 1) * (1 - fz) * fy * fx
        + _g(z0 + 1, y0, x0) * fz * (1 - fy) * (1 - fx)
        + _g(z0 + 1, y0, x0 + 1) * fz * (1 - fy) * fx
        + _g(z0 + 1, y0 + 1, x0) * fz * fy * (1 - fx)
        + _g(z0 + 1, y0 + 1, x0 + 1) * fz * fy * fx
    ).astype(np.float32)
    cache.clear()
    return out


def _sample_trilinear_banded(
    client: S3ZarrClient,
    coords_xyz: np.ndarray,
    valid: np.ndarray | None = None,
    *,
    level: int = L2_LEVEL,
    workers: int = 6,
    band_rows: int = 48,
) -> np.ndarray:
    pts = np.asarray(coords_xyz, dtype=np.float64)
    if level >= 2 or pts.shape[0] <= band_rows:
        return _sample_trilinear(client, pts, valid, level=level, workers=workers)
    out = np.full(pts.shape[:2], np.nan, dtype=np.float32)
    for r0 in range(0, pts.shape[0], band_rows):
        r1 = min(pts.shape[0], r0 + band_rows)
        out[r0:r1] = _sample_trilinear(
            client, pts[r0:r1], None if valid is None else valid[r0:r1], level=level, workers=workers
        )
    return out


def _sample_slab_mip(
    client: S3ZarrClient,
    pts: np.ndarray,
    val: np.ndarray,
    nrm: np.ndarray,
    offsets_vox: np.ndarray,
    *,
    level: int = L2_LEVEL,
) -> np.ndarray:
    acc = np.full(val.shape, -1.0, dtype=np.float32)
    for off in offsets_vox:
        sl = _sample_trilinear(client, pts + float(off) * nrm, val, level=level)
        acc = np.where(np.isfinite(sl), np.maximum(acc, sl), acc)
    return np.where(acc >= 0.0, acc, np.nan)


def _geom_counts(
    pts_xyz: np.ndarray,
    valid: np.ndarray,
    normals: np.ndarray,
    step_vox: float | None = None,
) -> dict[str, Any]:
    v = np.asarray(valid, dtype=bool) & np.isfinite(pts_xyz).all(axis=-1)
    e0 = np.linalg.norm(pts_xyz[1:] - pts_xyz[:-1], axis=-1)[v[1:] & v[:-1]]
    e1 = np.linalg.norm(pts_xyz[:, 1:] - pts_xyz[:, :-1], axis=-1)[v[:, 1:] & v[:, :-1]]
    edges = np.concatenate([e0, e1]) if (e0.size + e1.size) > 0 else np.zeros(0, dtype=np.float64)
    dv_med = float(np.median(e0)) if e0.size else 0.0
    du_med = float(np.median(e1)) if e1.size else 0.0
    eff_step = float(step_vox) if (step_vox is not None and step_vox > 0.0) else max(dv_med, du_med)
    long_edges = int(np.sum(edges > 2.0 * eff_step)) if (edges.size and eff_step > 0.0) else 0
    le_strict_v = int(np.sum(e0 > 2.0 * dv_med)) if (e0.size and dv_med > 0.0) else 0
    le_strict_u = int(np.sum(e1 > 2.0 * du_med)) if (e1.size and du_med > 0.0) else 0
    f_sm, _, _ = count_smooth_normal_flips(pts_xyz, v, sigma_cells=2.0)
    flipped_tris = 0
    jac_flips = 0
    if v.shape[0] >= 2 and v.shape[1] >= 2:
        n_sm = compute_smooth_normals(pts_xyz, v, sigma_cells=2.0)
        qv = v[:-1, :-1] & v[1:, :-1] & v[:-1, 1:] & v[1:, 1:]
        if qv.any():
            ii, jj = np.nonzero(qv)
            nq_sm = n_sm[ii, jj]
            t0 = np.cross(pts_xyz[ii + 1, jj] - pts_xyz[ii, jj], pts_xyz[ii, jj + 1] - pts_xyz[ii, jj])
            t1 = np.cross(pts_xyz[ii, jj + 1] - pts_xyz[ii + 1, jj + 1], pts_xyz[ii + 1, jj] - pts_xyz[ii + 1, jj + 1])
            flipped_tris = int((np.einsum("ij,ij->i", t0, nq_sm) <= 0.0).sum() + (np.einsum("ij,ij->i", t1, nq_sm) <= 0.0).sum())
            du = 0.5 * ((pts_xyz[ii, jj + 1] - pts_xyz[ii, jj]) + (pts_xyz[ii + 1, jj + 1] - pts_xyz[ii + 1, jj]))
            dv = 0.5 * ((pts_xyz[ii + 1, jj] - pts_xyz[ii, jj]) + (pts_xyz[ii + 1, jj + 1] - pts_xyz[ii, jj + 1]))
            jac_flips = int(np.sum(np.einsum("ij,ij->i", np.cross(dv, du), normals[ii, jj]) <= 0.0))
    return {
        "long_edges": long_edges,
        "long_edges_strict_per_axis": le_strict_v + le_strict_u,
        "step_v_med_vox": round(dv_med, 3),
        "step_u_med_vox": round(du_med, 3),
        "step_eff_vox": round(eff_step, 3),
        "flipped_triangles": flipped_tris,
        "f_smooth": int(f_sm),
        "jacobian_flips": jac_flips,
    }


def _load_baseline_refs() -> dict[str, Any]:
    out: dict[str, Any] = {}
    fp_p = RESULTS_DIR / "full_passage_isosurface_summary.json"
    if fp_p.exists():
        pa = json.loads(fp_p.read_text())["part_a_full_passage_30p7x38p4mm_477deg"]
        out["p4_477_v5_published"] = pa.get("published_ref")
        out["p4_477_v5_iso_af"] = pa.get("iso_plus_l2_bilayer_autofocus_1click")
    fp6_p = RESULTS_DIR / "full_passage_isosurface_v6_summary.json"
    if fp6_p.exists():
        out["p4_477_v6_0_raw_ct"] = json.loads(fp6_p.read_text()).get("part_a_l2")
    l1_p = RESULTS_DIR / "oneclick_greek_v4_l1_refined.json"
    if l1_p.exists():
        d = json.loads(l1_p.read_text())
        out["greek_6col_v4_l1_agg"] = d.get("aggregate_l1_exact_slice")
        out["greek_6col_v4_l2_agg"] = d.get("aggregate_l2_paired")
        out["greek_6col_v4_per_region_l1"] = d.get("per_region_l1")
    return out


# ---------------------------------------------------------------------------
# PHASE 1: STRICTLY LEAK-FREE SOLVER SUBPROCESSES (CT + m7-L2 + 1 click ONLY)
# ---------------------------------------------------------------------------


def solve_477(*, use_public_umbilicus: bool = True) -> dict[str, Any]:
    """Phase 1 (zero leakage): solve 477 deg passage from CTR_L2 + CT + surface-m7-L2 ONLY."""
    _assert_public_p4()
    umb = _load_public_p4_umbilicus() if use_public_umbilicus else None
    ct_c = S3ZarrClient(CT_ZARR, max_memory_bytes=256 * 1024 * 1024)
    m7_c = S3ZarrClient(M7_L2_ZARR, max_memory_bytes=256 * 1024 * 1024)
    cfg = SeededM7SheetConfig(
        step_u_um=134.4,
        step_v_um=153.6,
        z_stride_vox=16,
        slab_z_voxels=352,
        slab_overlap_frac=0.22,
        max_arc_deg=540.0,
        enable_fine_refine=True,
        fine_upsample_factor=1,
    )
    t0 = time.perf_counter()
    res = extract_seeded_m7_sheet(
        ct_c,
        m7_c,
        CTR_L2,
        cfg=cfg,
        crop_lo_xyz=CROP_LO_L2,
        crop_hi_xyz=CROP_HI_L2,
        umbilicus_xyz=umb,
        scroll="PHercParis4",
        volume_id="20260411134726",
    )
    wall_s = time.perf_counter() - t0
    rss = _rss_mb()

    diag = {k: v for k, v in (res.diagnostics or {}).items() if isinstance(v, (int, float, str, bool))}
    TMP_DIR.mkdir(parents=True, exist_ok=True)
    sol_npz = TMP_DIR / "sol_477.npz"
    np.savez_compressed(
        sol_npz,
        pts_s1=np.asarray(res.points_stage1_xyz, dtype=np.float32),
        val_s1=np.asarray(res.valid_stage1, dtype=np.uint8),
        nrm_s1=np.asarray(res.normals_stage1, dtype=np.float32),
        pts_s2=np.asarray(res.points_xyz, dtype=np.float32),
        val_s2=np.asarray(res.valid, dtype=np.uint8),
        nrm_s2=np.asarray(res.normals, dtype=np.float32),
        slab_offsets_um=np.asarray(res.slab_offsets_um, dtype=np.float64),
    )
    meta = {
        "sol_npz": str(sol_npz),
        "shape_s1": [int(res.valid_stage1.shape[0]), int(res.valid_stage1.shape[1])],
        "shape_s2": [int(res.valid.shape[0]), int(res.valid.shape[1])],
        "valid_s1": int(res.valid_stage1.sum()),
        "valid_s2": int(res.valid.sum()),
        "area_cm2": round(float(res.area_cm2), 3),
        "chirality_int": int(res.chirality_int),
        "angular_span_deg": round(float(res.angular_span_deg), 2),
        "step_u_vox": float(max(cfg.step_u_um, cfg.step_v_um) / L2_VOXEL_UM),
        "used_public_umbilicus": umb is not None,
        "wall_s": round(wall_s, 2),
        "solver_peak_rss_mb": round(rss, 1),
        "leakage_guarantee": "Phase 1 instantiated CT_ZARR and M7_L2_ZARR ONLY (+ optional public umbilicus.json); zero ink/label/human-mesh access.",
        "diagnostics": diag,
    }
    (TMP_DIR / "sol_477.json").write_text(json.dumps(meta, indent=2) + "\n")
    del ct_c, m7_c, res
    gc.collect()
    return meta


def solve_6col(region_filter: list[str] | None = None, *, use_public_umbilicus: bool = True) -> dict[str, Any]:
    """Phase 1 (zero leakage): solve all 6 Greek columns from 1 click + CT + surface-m7-L2 ONLY."""
    _assert_public_p4()
    umb = _load_public_p4_umbilicus() if use_public_umbilicus else None
    TMP_DIR.mkdir(parents=True, exist_ok=True)
    per_col: dict[str, Any] = {}
    regs = [r for r in REGIONS if not region_filter or r["region_id"] in region_filter]
    for reg in regs:
        rid = reg["region_id"]
        seed = np.asarray(reg["seed_l2_xyz"], dtype=np.float64)
        gen = int(reg["generations"])
        step_v = float(reg["step_vox"])
        is_large = gen >= 60
        cfg = SeededM7SheetConfig(
            half_extent_u_um=1.25 * gen * step_v * L2_VOXEL_UM,
            half_extent_v_um=1.10 * gen * step_v * L2_VOXEL_UM,
            step_u_um=134.4 if is_large else 115.2,
            step_v_um=115.2,
            z_stride_vox=16 if is_large else 12,
            max_arc_deg=360.0,
            enable_fine_refine=True,
            fine_upsample_factor=2,
        )
        ct_c = S3ZarrClient(CT_ZARR, max_memory_bytes=256 * 1024 * 1024)
        m7_c = S3ZarrClient(M7_L2_ZARR, max_memory_bytes=256 * 1024 * 1024)
        t0 = time.perf_counter()
        res = extract_seeded_m7_sheet(
            ct_c,
            m7_c,
            seed,
            cfg=cfg,
            umbilicus_xyz=umb,
            scroll="PHercParis4",
            volume_id="20260411134726",
        )
        wall_s = time.perf_counter() - t0
        diag = {k: v for k, v in (res.diagnostics or {}).items() if isinstance(v, (int, float, str, bool))}
        sol_npz = TMP_DIR / f"sol_{rid}.npz"
        np.savez_compressed(
            sol_npz,
            pts_s1=np.asarray(res.points_stage1_xyz, dtype=np.float32),
            val_s1=np.asarray(res.valid_stage1, dtype=np.uint8),
            nrm_s1=np.asarray(res.normals_stage1, dtype=np.float32),
            pts_s2_l2=np.asarray(res.points_xyz, dtype=np.float32),
            pts_s2_l1=np.asarray(res.points_fine_xyz, dtype=np.float32),
            val_s2=np.asarray(res.valid, dtype=np.uint8),
            nrm_s2=np.asarray(res.normals, dtype=np.float32),
            slab_offsets_um=np.asarray(res.slab_offsets_um, dtype=np.float64),
        )
        per_col[rid] = {
            "sol_npz": str(sol_npz),
            "shape_s1": [int(res.valid_stage1.shape[0]), int(res.valid_stage1.shape[1])],
            "shape_s2": [int(res.valid.shape[0]), int(res.valid.shape[1])],
            "area_cm2": round(float(res.area_cm2), 3),
            "angular_span_deg": round(float(res.angular_span_deg), 2),
            "step_u_vox_l2": float(max(cfg.step_u_um, cfg.step_v_um) / L2_VOXEL_UM),
            "step_u_vox_s2_l2": float(max(cfg.step_u_um, cfg.step_v_um) / (L2_VOXEL_UM * cfg.fine_upsample_factor)),
            "used_public_umbilicus": umb is not None,
            "wall_s": round(wall_s, 2),
            "solver_rss_after_mb": round(_rss_mb(), 1),
            "diagnostics": diag,
        }
        print(f"[solve-6col] {rid}: area={res.area_cm2:.2f}cm2 ang={res.angular_span_deg:.1f}deg t={wall_s:.1f}s rss={_rss_mb():.1f}MB", flush=True)
        del ct_c, m7_c, res
        gc.collect()
    meta = {
        "regions": per_col,
        "solver_peak_rss_mb": round(_rss_mb(), 1),
        "leakage_guarantee": "Phase 1 instantiated CT_ZARR and M7_L2_ZARR ONLY (+ optional public umbilicus.json); zero ink/label/human-mesh access.",
    }
    (TMP_DIR / "sol_6col.json").write_text(json.dumps(meta, indent=2) + "\n")
    return meta


# ---------------------------------------------------------------------------
# PHASE 2: STRICTLY POST-HOC EVALUATION SUBPROCESSES
# ---------------------------------------------------------------------------


def _score_metrics_binary(
    arr: np.ndarray,
    cov: np.ndarray,
    gt_ink: np.ndarray,
    gt_sup: np.ndarray,
    thr: float,
) -> dict[str, float]:
    sup = np.asarray(gt_sup, dtype=bool)
    yt = np.asarray(gt_ink, dtype=bool) & sup
    val = np.asarray(cov, dtype=bool) & np.isfinite(arr)
    sf = np.where(val, np.nan_to_num(arr, nan=0.0) / 255.0, 0.0)
    ys, sc = yt[sup].astype(int), sf[sup]
    pred = sc >= thr
    tp = float(np.sum((ys == 1) & pred))
    fp = float(np.sum((ys == 0) & pred))
    fn = float(np.sum((ys == 1) & ~pred))
    dice = 2.0 * tp / (2.0 * tp + fp + fn) if (2.0 * tp + fp + fn) > 0 else 0.0
    iou = tp / (tp + fp + fn) if (tp + fp + fn) > 0 else 0.0
    return {
        "pr_auc": round(_pr_auc(ys, sc), 5),
        "roc_auc": round(_roc_auc(ys, sc), 5),
        "dice": round(float(dice), 5),
        "iou": round(float(iou), 5),
        "stroke_ink": round(float(np.mean(sf[yt]) * 255.0), 3) if yt.any() else 0.0,
    }


def eval_477() -> dict[str, Any]:
    """Phase 2 (post-hoc): exact verbatim scorer from run_full_passage_isosurface_bench.py."""
    _assert_public_p4()
    from recto_snap._standalone_io import fetch_tifxyz_from_s3

    sol_meta = json.loads((TMP_DIR / "sol_477.json").read_text())
    sol = np.load(sol_meta["sol_npz"])
    slab_vox = sol["slab_offsets_um"].astype(np.float64) / L2_VOXEL_UM

    m_pub, _ = fetch_tifxyz_from_s3(PUB_477_MESH)
    pts_all, vm_all = m_pub.coords_xyz(), m_pub.valid_mask()
    mr0, mr1 = int(500 * 16 / 20), min(pts_all.shape[0], int(1300 * 16 / 20))
    mc0, mc1 = int(1500 * 16 / 20), min(pts_all.shape[1], int(2500 * 16 / 20))
    pub_xyz = pts_all[mr0:mr1:4, mc0:mc1:4].astype(np.float64) / 4.0
    pub_val = vm_all[mr0:mr1:4, mc0:mc1:4].copy()
    pub_nrm = compute_smooth_normals(pub_xyz, pub_val, sigma_cells=2.0)

    ci = S3ZarrClient(PUB_477_LABELS + "inklabels.zarr/", max_memory_bytes=64 * 1024 * 1024)
    cs = S3ZarrClient(PUB_477_LABELS + "supervision.zarr/", max_memory_bytes=64 * 1024 * 1024)
    lbl2 = ci.read_crop((slice(2000, 5200), slice(6000, 10000)), level="2")
    sup2 = cs.read_crop((slice(2000, 5200), slice(6000, 10000)), level="2")
    yy, xx = np.meshgrid(
        np.linspace(0, lbl2.shape[0] - 1, pub_xyz.shape[0]),
        np.linspace(0, lbl2.shape[1] - 1, pub_xyz.shape[1]),
        indexing="ij",
    )
    gt_ink = (ndimage.map_coordinates(lbl2, [yy, xx], order=0) > 127) & pub_val
    gt_sup = (ndimage.map_coordinates(sup2, [yy, xx], order=0) > 0) & pub_val

    ink_c = S3ZarrClient(INK_ZARR, max_memory_bytes=256 * 1024 * 1024)
    pub_ink_s0 = _sample_trilinear(ink_c, pub_xyz, pub_val, level=L2_LEVEL)
    pub_ink_sl = _sample_slab_mip(ink_c, pub_xyz, pub_val, pub_nrm, SLAB_OFFSETS_VOX_L2, level=L2_LEVEL)
    thr_s0 = _best_f05_thr(gt_ink[gt_sup].astype(int), np.nan_to_num(pub_ink_s0, nan=0.0)[gt_sup] / 255.0)
    thr_sl = _best_f05_thr(gt_ink[gt_sup].astype(int), np.nan_to_num(pub_ink_sl, nan=0.0)[gt_sup] / 255.0)

    def _eval_stage(pts: np.ndarray, val: np.ndarray, nrm: np.ndarray, sl_v: np.ndarray) -> tuple[dict[str, Any], np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        d_pts, d_val, _ = densify_grid(pts, target_step_vox=4.0, valid=val)
        gv = np.asarray(d_val, dtype=bool) & np.isfinite(d_pts).all(axis=-1)
        tree = cKDTree(d_pts[gv])
        fp, fn, pv = pub_xyz.reshape(-1, 3), pub_nrm.reshape(-1, 3), pub_val.reshape(-1)
        dq, iq = tree.query(fp, workers=4)
        dn = np.einsum("ij,ij->i", tree.data[iq] - fp, fn)
        lat = np.sqrt(np.maximum(0.0, dq * dq - dn * dn))
        ok = pv & (lat <= 12.0) & (np.abs(dn) <= 18.75)
        proj = np.full(pub_xyz.shape, np.nan, dtype=np.float64)
        proj.reshape(-1, 3)[ok] = tree.data[iq][ok]
        cov = ok.reshape(pub_val.shape)
        ps0 = _sample_trilinear(ink_c, proj, cov, level=L2_LEVEL)
        psl = _sample_slab_mip(ink_c, proj, cov, pub_nrm, sl_v, level=L2_LEVEL)
        ns0 = _sample_trilinear(ink_c, pts, val, level=L2_LEVEL)
        nsl = _sample_slab_mip(ink_c, pts, val, nrm, sl_v, level=L2_LEVEL)
        gm = _geom_counts(pts, val, nrm, step_vox=float(sol_meta["step_u_vox"]))
        res_d = {
            "area_cm2": round(float(compute_surface_area_cm2(pts, val, L2_VOXEL_UM)), 2),
            "cov_on_pub": round(float((cov & pub_val).sum() / max(int(pub_val.sum()), 1)), 4),
            "d_cov_med_um": round(float(np.median(dq[ok]) * L2_VOXEL_UM), 2) if ok.any() else None,
            "d_all_med_um": round(float(np.median(dq[pv]) * L2_VOXEL_UM), 2) if pv.any() else None,
            "s0": _score_metrics_binary(ps0, cov, gt_ink, gt_sup & pub_val, thr_s0),
            "slab_18um": _score_metrics_binary(psl, cov, gt_ink, gt_sup & pub_val, thr_sl),
            "geometry": gm,
        }
        return res_d, ps0, psl, cov, ns0, nsl

    s1_pts, s1_val, s1_nrm = sol["pts_s1"].astype(np.float64), sol["val_s1"].astype(bool), sol["nrm_s1"].astype(np.float64)
    s2_pts, s2_val, s2_nrm = sol["pts_s2"].astype(np.float64), sol["val_s2"].astype(bool), sol["nrm_s2"].astype(np.float64)
    s1_res, s1_ps0, s1_psl, s1_cov, s1_ns0, s1_nsl = _eval_stage(s1_pts, s1_val, s1_nrm, SLAB_OFFSETS_VOX_L2)
    s2_res, s2_ps0, s2_psl, s2_cov, s2_ns0, s2_nsl = _eval_stage(s2_pts, s2_val, s2_nrm, slab_vox)

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        OUT_477_NPZ,
        pub_xyz=pub_xyz.astype(np.float32),
        pub_valid=pub_val.astype(np.uint8),
        pub_ink_s0=_pack_u8(pub_ink_s0),
        pub_ink_slab=_pack_u8(pub_ink_sl),
        gt_ink=gt_ink.astype(np.uint8),
        gt_sup=gt_sup.astype(np.uint8),
        stage1_pts=s1_pts.astype(np.float32),
        stage1_valid=s1_val.astype(np.uint8),
        stage1_proj_ink_s0=_pack_u8(s1_ps0),
        stage1_proj_ink_slab=_pack_u8(s1_psl),
        stage1_proj_valid=s1_cov.astype(np.uint8),
        stage1_native_ink_s0=_pack_u8(s1_ns0),
        stage1_native_ink_slab=_pack_u8(s1_nsl),
        m7_pts=s2_pts.astype(np.float32),
        m7_valid=s2_val.astype(np.uint8),
        m7_normals=s2_nrm.astype(np.float32),
        m7_proj_ink_s0=_pack_u8(s2_ps0),
        m7_proj_ink_slab=_pack_u8(s2_psl),
        m7_proj_valid=s2_cov.astype(np.uint8),
        m7_native_ink_s0=_pack_u8(s2_ns0),
        m7_native_ink_slab=_pack_u8(s2_nsl),
        ctr_l2=CTR_L2.astype(np.float64),
    )
    out = {
        "npz_path": str(OUT_477_NPZ.relative_to(TRACK_ROOT)),
        "stage1_m7": s1_res,
        "stage2_m7_plus_l1": s2_res,
        "published_ref": {
            "s0": _score_metrics_binary(pub_ink_s0, pub_val, gt_ink, gt_sup & pub_val, thr_s0),
            "slab_18um": _score_metrics_binary(pub_ink_sl, pub_val, gt_ink, gt_sup & pub_val, thr_sl),
        },
        "solver": sol_meta,
        "eval_peak_rss_mb": round(_rss_mb(), 1),
    }
    (TMP_DIR / "eval_477.json").write_text(json.dumps(out, indent=2) + "\n")
    return out


def eval_6col(region_filter: list[str] | None = None) -> dict[str, Any]:
    """Phase 2 (post-hoc): exact verbatim L2 & L1 evaluator for BOTH Stage1_m7 and Stage2_m7+L1."""
    _assert_public_p4()
    from recto_snap import map_coords_coarse_to_fine
    from recto_snap._standalone_io import fetch_tifxyz_from_s3

    sol_meta = json.loads((TMP_DIR / "sol_6col.json").read_text())
    ink_c = S3ZarrClient(INK_ZARR, max_memory_bytes=256 * 1024 * 1024)
    pack: dict[str, np.ndarray] = {}
    s1_l2_rows, s2_l2_rows, s1_l1_rows, s2_l1_rows = [], [], [], []
    pub_l1_rows, pub_l2_rows = [], []

    regs = [r for r in REGIONS if not region_filter or r["region_id"] in region_filter]
    for reg in regs:
        rid = reg["region_id"]
        rmeta = sol_meta["regions"][rid]
        sol = np.load(rmeta["sol_npz"])
        pts_s1 = sol["pts_s1"].astype(np.float64)
        val_s1 = sol["val_s1"].astype(bool)
        nrm_s1 = sol["nrm_s1"].astype(np.float64)
        pts_s2_l2 = sol["pts_s2_l2"].astype(np.float64)
        pts_s2_l1 = sol["pts_s2_l1"].astype(np.float64)
        val_s2 = sol["val_s2"].astype(bool)
        nrm_s2 = sol["nrm_s2"].astype(np.float64)
        slab_vox = sol["slab_offsets_um"].astype(np.float64) / L2_VOXEL_UM

        m_pub, _ = fetch_tifxyz_from_s3(reg["tifxyz_path"])
        pts_all, vm_all = m_pub.coords_xyz(), m_pub.valid_mask()
        stride = int(reg["mesh_stride"])
        if reg["coord_mode"] == "l4":
            r0, r1, c0, c1 = int(reg["l4_r0"]), int(reg["l4_r1"]), int(reg["l4_c0"]), int(reg["l4_c1"])
            mr0, mr1 = int(r0 * 16 / 20), min(pts_all.shape[0], int(r1 * 16 / 20))
            mc0, mc1 = int(c0 * 16 / 20), min(pts_all.shape[1], int(c1 * 16 / 20))
            l2_r0, l2_r1, l2_c0, l2_c1 = r0 * 4, r1 * 4, c0 * 4, c1 * 4
        else:
            r0, r1, c0, c1 = int(reg["l0_r0"]), int(reg["l0_r1"]), int(reg["l0_c0"]), int(reg["l0_c1"])
            mr0, mr1 = r0 // 20, min(pts_all.shape[0], r1 // 20)
            mc0, mc1 = c0 // 20, min(pts_all.shape[1], c1 // 20)
            l2_r0, l2_r1, l2_c0, l2_c1 = r0 // 4, r1 // 4, c0 // 4, c1 // 4
        pub_xyz = pts_all[mr0:mr1:stride, mc0:mc1:stride].astype(np.float64) / 4.0
        pub_val = vm_all[mr0:mr1:stride, mc0:mc1:stride].copy()
        pub_nrm = compute_smooth_normals(pub_xyz, pub_val, sigma_cells=2.0)

        ci = S3ZarrClient(reg["inklabels_prefix"] + "inklabels.zarr/", max_memory_bytes=64 * 1024 * 1024)
        cs = S3ZarrClient(reg["inklabels_prefix"] + "supervision.zarr/", max_memory_bytes=64 * 1024 * 1024)
        lbl2 = ci.read_crop((slice(l2_r0, l2_r1), slice(l2_c0, l2_c1)), level="2")
        sup2 = cs.read_crop((slice(l2_r0, l2_r1), slice(l2_c0, l2_c1)), level="2")
        yy, xx = np.meshgrid(
            np.linspace(0, lbl2.shape[0] - 1, pub_xyz.shape[0]),
            np.linspace(0, lbl2.shape[1] - 1, pub_xyz.shape[1]),
            indexing="ij",
        )
        gt_ink = (ndimage.map_coordinates(lbl2, [yy, xx], order=0) > 127) & pub_val
        gt_sup = (ndimage.map_coordinates(sup2, [yy, xx], order=0) > 0) & pub_val

        pub_ink_l2 = _sample_trilinear(ink_c, pub_xyz, pub_val, level=L2_LEVEL)
        pub_sl_l2 = _sample_slab_mip(ink_c, pub_xyz, pub_val, pub_nrm, SLAB_OFFSETS_VOX_L2, level=L2_LEVEL)
        thr_s0 = _best_f05_thr(gt_ink[gt_sup].astype(int), np.nan_to_num(pub_ink_l2, nan=0.0)[gt_sup] / 255.0)
        thr_sl = _best_f05_thr(gt_ink[gt_sup].astype(int), np.nan_to_num(pub_sl_l2, nan=0.0)[gt_sup] / 255.0)
        pub_l1 = map_coords_coarse_to_fine(pub_xyz, 2.0, align_centers=True)
        pub_l1_n = compute_smooth_normals(pub_l1, pub_val, sigma_cells=2.0)
        pub_ink_l1 = _sample_trilinear_banded(ink_c, pub_l1, pub_val, level=L1_LEVEL)
        thr_l1 = _best_f05_thr(gt_ink[gt_sup].astype(int), np.nan_to_num(pub_ink_l1, nan=0.0)[gt_sup] / 255.0)

        def _score_l2(pts: np.ndarray, val: np.ndarray, nrm: np.ndarray, sl_v: np.ndarray, solver_le: int | None):
            d_l2, dv_l2, _ = densify_grid(pts, target_step_vox=3.0, valid=val)
            tree = cKDTree(d_l2[np.asarray(dv_l2, dtype=bool) & np.isfinite(d_l2).all(axis=-1)])
            dq, iq = tree.query(pub_xyz.reshape(-1, 3), workers=4)
            dn = np.einsum("ij,ij->i", tree.data[iq] - pub_xyz.reshape(-1, 3), pub_nrm.reshape(-1, 3))
            lat = np.sqrt(np.maximum(0.0, dq * dq - dn * dn))
            ok = (lat <= 7.0) & (np.abs(dn) <= 18.75)
            proj = np.full(pub_xyz.shape, np.nan, dtype=np.float64)
            proj.reshape(-1, 3)[ok] = tree.data[iq][ok]
            cov = ok.reshape(pub_val.shape)
            i2 = _sample_trilinear(ink_c, proj, cov, level=L2_LEVEL)
            s2 = _sample_slab_mip(ink_c, proj, cov, pub_nrm, sl_v, level=L2_LEVEL)
            dum = (dq * L2_VOXEL_UM).reshape(pub_val.shape)
            gm_l2 = _geom_counts(pts, val, nrm, step_vox=None)
            if solver_le is not None:
                gm_l2["solver_certified_long_edges"] = int(solver_le)
            return {
                "region_id": rid,
                "letters": reg["letters"],
                "coverage": round(float((cov & gt_sup).sum() / max(int(gt_sup.sum()), 1)), 4),
                "mean_dist_um": round(float(np.mean(dum[cov & gt_sup])), 2) if (cov & gt_sup).any() else None,
                "med_dist_um": round(float(np.median(dum[cov & gt_sup])), 2) if (cov & gt_sup).any() else None,
                "s0": _score_metrics_binary(i2, cov, gt_ink, gt_sup, thr_s0),
                "slab_18um": _score_metrics_binary(s2, cov, gt_ink, gt_sup, thr_sl),
                "geometry": gm_l2,
                "wall_s": rmeta["wall_s"],
            }, i2, s2, cov

        def _score_l1(pts_l1: np.ndarray, val: np.ndarray):
            d_l1, dv_l1, _ = densify_grid(pts_l1, target_step_vox=6.0, valid=val)
            tree = cKDTree(d_l1[np.asarray(dv_l1, dtype=bool) & np.isfinite(d_l1).all(axis=-1)])
            dq1, iq1 = tree.query(pub_l1.reshape(-1, 3), workers=4)
            dn1 = np.einsum("ij,ij->i", tree.data[iq1] - pub_l1.reshape(-1, 3), pub_l1_n.reshape(-1, 3))
            lat1 = np.sqrt(np.maximum(0.0, dq1 * dq1 - dn1 * dn1))
            ok1 = (lat1 <= 14.0) & (np.abs(dn1) <= 37.5)
            proj1 = np.full(pub_l1.shape, np.nan, dtype=np.float64)
            proj1.reshape(-1, 3)[ok1] = tree.data[iq1][ok1]
            cov1 = ok1.reshape(pub_val.shape)
            i1 = _sample_trilinear_banded(ink_c, proj1, cov1, level=L1_LEVEL)
            dum1 = (dq1 * L1_VOXEL_UM).reshape(pub_val.shape)
            return {
                "region_id": rid,
                "letters": reg["letters"],
                "coverage": round(float((cov1 & gt_sup).sum() / max(int(gt_sup.sum()), 1)), 4),
                "mean_dist_um": round(float(np.mean(dum1[cov1 & gt_sup])), 2) if (cov1 & gt_sup).any() else None,
                "med_dist_um": round(float(np.median(dum1[cov1 & gt_sup])), 2) if (cov1 & gt_sup).any() else None,
                "s0": _score_metrics_binary(i1, cov1, gt_ink, gt_sup, thr_l1),
            }, i1, cov1

        r_diag = rmeta.get("diagnostics") or {}
        r1_l2, s1_i2, s1_sl2, _ = _score_l2(pts_s1, val_s1, nrm_s1, SLAB_OFFSETS_VOX_L2, r_diag.get("long_edges"))
        r2_l2, s2_i2, s2_sl2, _ = _score_l2(pts_s2_l2, val_s2, nrm_s2, slab_vox, r_diag.get("s2_long_edges"))
        r1_l1, s1_i1, _ = _score_l1(map_coords_coarse_to_fine(pts_s1, 2.0, align_centers=True), val_s1)
        r2_l1, s2_i1, s2_c1 = _score_l1(pts_s2_l1, val_s2)

        s1_l2_rows.append(r1_l2)
        s2_l2_rows.append(r2_l2)
        s1_l1_rows.append(r1_l1)
        s2_l1_rows.append(r2_l1)
        pub_l2_rows.append({
            "region_id": rid,
            "s0": _score_metrics_binary(pub_ink_l2, pub_val, gt_ink, gt_sup, thr_s0),
            "slab_18um": _score_metrics_binary(pub_sl_l2, pub_val, gt_ink, gt_sup, thr_sl),
        })
        pub_l1_rows.append({"region_id": rid, "s0": _score_metrics_binary(pub_ink_l1, pub_val, gt_ink, gt_sup, thr_l1)})

        pack[f"{rid}__gt_ink"] = gt_ink.astype(np.uint8)
        pack[f"{rid}__gt_sup"] = gt_sup.astype(np.uint8)
        pack[f"{rid}__pub_ink_l2"] = _pack_u8(pub_ink_l2)
        pack[f"{rid}__pub_slab_l2"] = _pack_u8(pub_sl_l2)
        pack[f"{rid}__pub_ink_l1"] = _pack_u8(pub_ink_l1)
        pack[f"{rid}__stage1_proj_ink_l2"] = _pack_u8(s1_i2)
        pack[f"{rid}__stage1_proj_slab_l2"] = _pack_u8(s1_sl2)
        pack[f"{rid}__stage1_proj_ink_l1"] = _pack_u8(s1_i1)
        pack[f"{rid}__m7_proj_ink_l2"] = _pack_u8(s2_i2)
        pack[f"{rid}__m7_proj_slab_l2"] = _pack_u8(s2_sl2)
        pack[f"{rid}__m7_proj_ink_l1"] = _pack_u8(s2_i1)
        pack[f"{rid}__m7_valid_l1"] = s2_c1.astype(np.uint8)
        print(
            f"[eval-6col] {rid}: cov={r2_l1['coverage']:.3f} d={r2_l1['mean_dist_um']}um "
            f"L1_PR={r2_l1['s0']['pr_auc']:.4f} (pub {pub_l1_rows[-1]['s0']['pr_auc']:.4f}) "
            f"L1_Dice={r2_l1['s0']['dice']:.4f} (pub {pub_l1_rows[-1]['s0']['dice']:.4f}) "
            f"L2_slPR={r2_l2['slab_18um']['pr_auc']:.4f} (pub {pub_l2_rows[-1]['slab_18um']['pr_auc']:.4f})",
            flush=True,
        )
        del ci, cs, lbl2, sup2
        gc.collect()

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(OUT_6COL_NPZ, **pack)

    def _agg_l2(rows: list[dict[str, Any]]) -> dict[str, Any]:
        return {
            "coverage_mean": round(float(np.mean([r["coverage"] for r in rows])), 4),
            "mean_dist_um": round(float(np.mean([r["mean_dist_um"] for r in rows])), 2),
            "s0_pr_auc_mean": round(float(np.mean([r["s0"]["pr_auc"] for r in rows])), 4),
            "s0_dice_mean": round(float(np.mean([r["s0"]["dice"] for r in rows])), 4),
            "slab_pr_auc_mean": round(float(np.mean([r["slab_18um"]["pr_auc"] for r in rows])), 4),
            "slab_dice_mean": round(float(np.mean([r["slab_18um"]["dice"] for r in rows])), 4),
            "slab_stroke_ink_mean": round(float(np.mean([r["slab_18um"]["stroke_ink"] for r in rows])), 2),
            "total_long_edges": sum(r["geometry"]["long_edges"] for r in rows),
            "total_long_edges_strict_per_axis": sum(r["geometry"]["long_edges_strict_per_axis"] for r in rows),
            "total_flipped_triangles": sum(r["geometry"]["flipped_triangles"] for r in rows),
            "total_f_smooth": sum(r["geometry"]["f_smooth"] for r in rows),
            "total_jacobian_flips": sum(r["geometry"]["jacobian_flips"] for r in rows),
        }

    def _agg_l1(rows: list[dict[str, Any]]) -> dict[str, Any]:
        return {
            "coverage_mean": round(float(np.mean([r["coverage"] for r in rows])), 4),
            "mean_dist_um": round(float(np.mean([r["mean_dist_um"] for r in rows])), 2),
            "pr_auc_mean": round(float(np.mean([r["s0"]["pr_auc"] for r in rows])), 4),
            "dice_mean": round(float(np.mean([r["s0"]["dice"] for r in rows])), 4),
            "stroke_ink_mean": round(float(np.mean([r["s0"]["stroke_ink"] for r in rows])), 2),
        }

    def _wilcoxon_p(a: list[float], b: list[float]) -> float | None:
        if len(a) < 3 or len(a) != len(b):
            return None
        diff = np.asarray(a, dtype=np.float64) - np.asarray(b, dtype=np.float64)
        if np.allclose(diff, 0.0):
            return 1.0
        return round(float(stats.wilcoxon(diff).pvalue), 6)

    refs = _load_baseline_refs()
    v4_l1_map = {r["region_id"]: r for r in (refs.get("greek_6col_v4_per_region_l1") or {}).get("v4_l1_refined_1click", [])}
    wilc: dict[str, Any] = {}
    if len(s2_l1_rows) >= 3:
        wilc["stage2_l1_vs_published_human_mesh"] = {
            "pr_auc_p": _wilcoxon_p([r["s0"]["pr_auc"] for r in s2_l1_rows], [p["s0"]["pr_auc"] for p in pub_l1_rows]),
            "dice_p": _wilcoxon_p([r["s0"]["dice"] for r in s2_l1_rows], [p["s0"]["dice"] for p in pub_l1_rows]),
            "stroke_ink_p": _wilcoxon_p([r["s0"]["stroke_ink"] for r in s2_l1_rows], [p["s0"]["stroke_ink"] for p in pub_l1_rows]),
        }
        if all(r["region_id"] in v4_l1_map for r in s2_l1_rows):
            wilc["stage2_l1_vs_v4_l1_refined"] = {
                "pr_auc_p": _wilcoxon_p([r["s0"]["pr_auc"] for r in s2_l1_rows], [v4_l1_map[r["region_id"]]["ink_pr_auc_full"] for r in s2_l1_rows]),
                "dice_p": _wilcoxon_p([r["s0"]["dice"] for r in s2_l1_rows], [v4_l1_map[r["region_id"]]["ink_dice_f1"] for r in s2_l1_rows]),
                "dist_um_p": _wilcoxon_p([r["mean_dist_um"] for r in s2_l1_rows], [v4_l1_map[r["region_id"]]["mean_dist_to_pub_mesh_um"] for r in s2_l1_rows]),
            }

    out = {
        "npz_path": str(OUT_6COL_NPZ.relative_to(TRACK_ROOT)),
        "n_regions": len(s2_l1_rows),
        "stage1_m7_aggregate_l2": _agg_l2(s1_l2_rows),
        "stage2_m7_l1_aggregate_l2": _agg_l2(s2_l2_rows),
        "stage1_m7_aggregate_l1": _agg_l1(s1_l1_rows),
        "stage2_m7_l1_aggregate_l1": _agg_l1(s2_l1_rows),
        "published_aggregate_l2": {
            "s0_pr_auc_mean": round(float(np.mean([r["s0"]["pr_auc"] for r in pub_l2_rows])), 4),
            "slab_pr_auc_mean": round(float(np.mean([r["slab_18um"]["pr_auc"] for r in pub_l2_rows])), 4),
            "slab_dice_mean": round(float(np.mean([r["slab_18um"]["dice"] for r in pub_l2_rows])), 4),
            "slab_stroke_ink_mean": round(float(np.mean([r["slab_18um"]["stroke_ink"] for r in pub_l2_rows])), 2),
        },
        "published_aggregate_l1": {
            "pr_auc_mean": round(float(np.mean([r["s0"]["pr_auc"] for r in pub_l1_rows])), 4),
            "dice_mean": round(float(np.mean([r["s0"]["dice"] for r in pub_l1_rows])), 4),
            "stroke_ink_mean": round(float(np.mean([r["s0"]["stroke_ink"] for r in pub_l1_rows])), 2),
        },
        "wilcoxon_paired_two_sided": wilc,
        "stage1_per_region_l2": s1_l2_rows,
        "stage2_per_region_l2": s2_l2_rows,
        "stage1_per_region_l1": s1_l1_rows,
        "stage2_per_region_l1": s2_l1_rows,
        "published_l1_per_region": pub_l1_rows,
        "published_l2_per_region": pub_l2_rows,
        "solver_peak_rss_mb": sol_meta["solver_peak_rss_mb"],
        "eval_peak_rss_mb": round(_rss_mb(), 1),
    }
    (TMP_DIR / "eval_6col.json").write_text(json.dumps(out, indent=2) + "\n")
    return out


def build_dry_run_plan() -> dict[str, Any]:
    return {
        "dry_run": True,
        "scroll": "PHercParis4",
        "eligible_grand_prize": bool(is_eligible_scroll("PHercParis4")),
        "solver_exported": callable(extract_seeded_m7_sheet),
        "public_umbilicus_present": P4_UMB_JSON.exists(),
        "ct_zarr": CT_ZARR,
        "m7_l2_zarr": M7_L2_ZARR,
        "part_1_477deg": {"ctr_l2": CTR_L2.tolist(), "crop_lo_l2": CROP_LO_L2.tolist(), "crop_hi_l2": CROP_HI_L2.tolist()},
        "part_2_6col_regions": [r["region_id"] for r in REGIONS],
        "leakage_isolation": "4 isolated subprocesses: solve-477, solve-6col (CT+m7 ONLY), eval-477, eval-6col (post-hoc ONLY)",
        "outputs": [str(OUT_477_NPZ), str(OUT_6COL_NPZ), str(OUT_SUMMARY_JSON)],
        "loaded_baseline_keys": sorted(_load_baseline_refs().keys()),
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument(
        "--mode",
        choices=("dry-run", "all", "solve-477", "eval-477", "solve-6col", "eval-6col"),
        default="dry-run",
    )
    ap.add_argument("--regions", nargs="*", default=None)
    ap.add_argument("--tag", default="v6", help="Output/tmp namespace tag (e.g. 'v62' to avoid overwriting verified v6 outputs).")
    ap.add_argument("--no-umbilicus", action="store_true")
    ap.add_argument("--skip-477", action="store_true")
    ap.add_argument("--skip-6col", action="store_true")
    args = ap.parse_args()
    _configure_tag(args.tag)

    use_umb = not args.no_umbilicus
    if args.mode == "dry-run":
        print(json.dumps(build_dry_run_plan(), indent=2))
        return 0
    if args.mode == "solve-477":
        print(json.dumps(solve_477(use_public_umbilicus=use_umb), indent=2))
        return 0
    if args.mode == "eval-477":
        print(json.dumps(eval_477(), indent=2))
        return 0
    if args.mode == "solve-6col":
        print(json.dumps(solve_6col(args.regions, use_public_umbilicus=use_umb), indent=2))
        return 0
    if args.mode == "eval-6col":
        print(json.dumps(eval_6col(args.regions), indent=2))
        return 0

    steps: list[list[str]] = []
    umb_flag = ["--no-umbilicus"] if args.no_umbilicus else []
    tag_flag = ["--tag", args.tag] if args.tag and args.tag != "v6" else []
    if not args.skip_477:
        steps += [
            [sys.executable, __file__, "--mode", "solve-477", *tag_flag, *umb_flag],
            [sys.executable, __file__, "--mode", "eval-477", *tag_flag],
        ]
    if not args.skip_6col:
        extra = ["--regions", *args.regions] if args.regions else []
        steps += [
            [sys.executable, __file__, "--mode", "solve-6col", *tag_flag, *umb_flag, *extra],
            [sys.executable, __file__, "--mode", "eval-6col", *tag_flag, *extra],
        ]
    for cmd in steps:
        subprocess.run(cmd, check=True)

    summary = {
        "schema": "scrollfoliate_v6p1_human_parity_summary",
        "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "scroll": "PHercParis4",
        "eligible_grand_prize": False,
        "leakage_guarantee": "Phase 1 subprocesses never import/read ink-3d, inklabels, supervision, or human .tifxyz.",
        "part_1_477deg": json.loads((TMP_DIR / "eval_477.json").read_text()) if not args.skip_477 else None,
        "part_2_6col": json.loads((TMP_DIR / "eval_6col.json").read_text()) if not args.skip_6col else None,
        "historical_baselines": _load_baseline_refs(),
    }
    OUT_SUMMARY_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_SUMMARY_JSON.write_text(json.dumps(summary, indent=2) + "\n")
    print(f"[done] Wrote {OUT_SUMMARY_JSON}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
