"""Benchmark: Downstream Greek-Letter Ink Legibility Recovery (PHercParis4 3D Ink-3D).

Evaluates 3 high-signal real Greek-letter pair regions across 3 distinct PHercParis4
segments on volume ``20260411134726`` (sampled at level 1 = ``4.800 um/vox`` using
the real published volumetric 3D ink prediction store
``PHercParis4/representations/predictions/ink-3d/20260411134726-ink3d-20260428123845-v3-78k-fullsup.zarr/``
and real human-annotated ``inklabels.zarr`` + ``supervision.zarr`` masks):

  1. ``PO_20230702185753`` (letters ``Ρ Ο``): l0=[5632:8192, 10752:13312] (sup=1.00, 14.6x ink contrast)
  2. ``TH_20231016151002`` (letters ``Θ Η``): l0=[9728:12288, 20992:23552] (sup=0.97, 9.6x ink contrast)
  3. ``AT_20231031143852`` (letters ``Α Τ``): l0=[27136:29696, 27136:29696] (sup=0.99, 26.0x ink contrast)

Note on PHerc0139: ``PHerc0139`` (``w030`` ``20250108000005``, ``w040`` ``20250831000000``)
publishes 2D ``inklabels.zarr`` and 2D ``ink-detection/*.tif`` on the reference sheet,
but does NOT publish a volumetric 3D ``ink-3d`` Zarr store on S3; hence exact 3D
off-sheet ink probability recovery (PR-AUC, ROC-AUC, F0.5, Dice/F1, IoU) is evaluated
on the 3 real PHercParis4 regions with full 3D ``ink-3d.zarr``.

Compares 7 arms per region on an identical ``128x128`` UV grid (``6.14 x 6.14 mm`` each,
``49,152`` vertices total):
  - ``clean_reference``                 : Published tifxyz mesh (upper-bound reference)
  - ``raw_drifted``                     : Smooth normal drift (+34 um mean + +/-22 um ripple)
  - ``villa_scaled_on_drifted``         : Resolution-scaled ScrollPrize/villa on raw_drifted
  - ``recto_snap_on_drifted``           : recto_snap.snap_surface on raw_drifted
  - ``raw_sheet_switched``              : Localized +1-winding (+58 um) pocket over letters + +/-6 um drift
  - ``villa_scaled_on_switched``        : Resolution-scaled ScrollPrize/villa on raw_sheet_switched
  - ``recto_snap_repair_on_switched``   : recto_snap.repair_sheet_switches (blind!) on raw_sheet_switched

Saves compact flattened CT + ink-overlay + validity + pocket-mask arrays to
``results/ink_legibility_arrays.npz`` for side-by-side Greek-letter visualization.
"""

from __future__ import annotations

import gc
import json
import math
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
from scipy import ndimage, stats

TRACK_ROOT = Path(__file__).resolve().parents[1]
VC_ROOT = TRACK_ROOT.parents[1]
VILLA_LASAGNA = VC_ROOT.parent / ".vesuvius-cache" / "villa" / "lasagna"

for p in (str(VC_ROOT), str(TRACK_ROOT), str(VILLA_LASAGNA)):
    if p not in sys.path:
        sys.path.insert(0, p)

from shared.reserved_regions import assert_crop_allowed  # noqa: E402
from shared.s3_zarr_client import S3ZarrClient  # noqa: E402
from shared.tifxyz_utils import fetch_tifxyz_from_s3  # noqa: E402
import offset_ct_snap as ocs  # noqa: E402

from recto_snap import (  # noqa: E402
    SnapConfig,
    compute_smooth_normals,
    evaluate_surface,
    repair_sheet_switches,
    snap_surface,
)

SCROLL = "PHercParis4"
VOLUME_ID = "20260411134726"
LEVEL = 1
VOXEL_UM = 4.800  # 2 * 2.400 um at level 1
CT_ZARR = "PHercParis4/volumes/20260411134726-2.400um-0.2m-78keV-masked.zarr/"
INK_ZARR = "PHercParis4/representations/predictions/ink-3d/20260411134726-ink3d-20260428123845-v3-78k-fullsup.zarr/"

REGIONS: list[dict[str, Any]] = [
    {
        "region_id": "PO_20230702185753",
        "letters": "Ρ Ο",
        "segment_id": "20230702185753",
        "tifxyz_path": "PHercParis4/segments/20230702185753/mesh/20230702185753-on-20260411134726-2.4um.tifxyz/",
        "inklabels_prefix": "PHercParis4/segments/20230702185753/ink-labels/2.4um-volume-20260411134726/20260918/",
        "l0_r0": 5632,
        "l0_c0": 10752,
        "l0_size": 2560,
        "seed": 101,
    },
    {
        "region_id": "TH_20231016151002",
        "letters": "Θ Η",
        "segment_id": "20231016151002",
        "tifxyz_path": "PHercParis4/segments/20231016151002/mesh/20231016151002-on-20260411134726-2.4um.tifxyz/",
        "inklabels_prefix": "PHercParis4/segments/20231016151002/ink-labels/2.4um-volume-20260411134726/20260918/",
        "l0_r0": 9728,
        "l0_c0": 20992,
        "l0_size": 2560,
        "seed": 202,
    },
    {
        "region_id": "AT_20231031143852",
        "letters": "Α Τ",
        "segment_id": "20231031143852",
        "tifxyz_path": "PHercParis4/segments/20231031143852/mesh/20231031143852-on-20260411134726-2.4um.tifxyz/",
        "inklabels_prefix": "PHercParis4/segments/20231031143852/ink-labels/2.4um-volume-20260411134726/20260918/",
        "l0_r0": 27136,
        "l0_c0": 27136,
        "l0_size": 2560,
        "seed": 303,
    },
]

ARMS = (
    "clean_reference",
    "raw_drifted",
    "villa_scaled_on_drifted",
    "recto_snap_on_drifted",
    "raw_sheet_switched",
    "villa_scaled_on_switched",
    "recto_snap_repair_on_switched",
)


def _villa_scaled_params(voxel_um: float, reach_um: float = 144.0) -> dict[str, Any]:
    p = dict(ocs.PARAMS)
    s = 2.4 / float(voxel_um)
    p["reach_vox"] = max(12, int(round(reach_um / float(voxel_um))))
    p["anchor_snap_vox"] = max(2.0, 6.0 * s)
    p["follow_tol_vox"] = max(2.0, 6.0 * s)
    p["island_step_vox"] = max(2.0, 6.0 * s)
    p["consensus_tol_vox"] = max(2.0, 6.0 * s)
    p["recover_tol_vox"] = max(3.0, 12.0 * s)
    return p


def roc_auc_exact(y_true: np.ndarray, y_score: np.ndarray) -> float:
    y = np.asarray(y_true, dtype=bool)
    s = np.asarray(y_score, dtype=np.float64)
    n1 = int(y.sum())
    n0 = len(y) - n1
    if n1 == 0 or n0 == 0:
        return float("nan")
    ranks = stats.rankdata(s)
    return float((ranks[y].sum() - n1 * (n1 + 1) / 2.0) / (n1 * n0))


def pr_auc_exact(y_true: np.ndarray, y_score: np.ndarray) -> float:
    y = np.asarray(y_true, dtype=np.float64)
    s = np.asarray(y_score, dtype=np.float64)
    n1 = float(y.sum())
    if n1 <= 0.0:
        return float("nan")
    order = np.argsort(-s, kind="mergesort")
    y_sorted = y[order]
    s_sorted = s[order]
    distinct = np.r_[np.where(np.diff(s_sorted))[0], len(s_sorted) - 1]
    tps = np.cumsum(y_sorted)[distinct]
    fps = (1 + distinct) - tps
    prec = tps / (tps + fps)
    rec = tps / n1
    rec_prev = np.r_[0.0, rec[:-1]]
    return float(np.sum((rec - rec_prev) * prec))


def f_beta(y_true: np.ndarray, y_pred: np.ndarray, beta: float = 0.5) -> float:
    yt = np.asarray(y_true, dtype=bool)
    yp = np.asarray(y_pred, dtype=bool)
    tp = float(np.sum(yt & yp))
    fp = float(np.sum(~yt & yp))
    fn = float(np.sum(yt & ~yp))
    b2 = beta * beta
    denom = (1.0 + b2) * tp + b2 * fn + fp
    return float((1.0 + b2) * tp / denom) if denom > 0.0 else 0.0


def best_f05_threshold(y_true: np.ndarray, y_score: np.ndarray) -> tuple[float, float]:
    best_t = 0.2
    best_v = -1.0
    for thr in np.linspace(0.02, 0.70, 69):
        val = f_beta(y_true, y_score >= thr, beta=0.5)
        if val > best_v:
            best_v = val
            best_t = float(thr)
    return best_t, best_v


def load_sparse_ribbon_volume(
    client: S3ZarrClient,
    pts_xyz: np.ndarray,
    normals: np.ndarray,
    *,
    reach_vox: float,
    level: int = 1,
    workers: int = 8,
) -> tuple[np.ndarray, np.ndarray]:
    """Allocate a compact uint8 volume and fetch ONLY chunks intersecting the surface +/- reach ribbon.

    Avoids downloading empty air chunks far from a curved papyrus sheet while giving
    dense-array solvers (recto_snap and villa offset_ct_snap) exact real CT along every ray.
    """
    info = client.level_info(level)
    cz, cy, cx = info.chunks
    sh_z, sh_y, sh_x = info.shape
    pad = int(math.ceil(reach_vox)) + 8

    # Sample bounding ribbon across -pad..+pad along normals so every ray endpoint chunk is included
    offs = np.linspace(-pad, pad, 5)
    ribbon_pts = np.concatenate([(pts_xyz + o * normals).reshape(-1, 3) for o in offs], axis=0)
    lo = np.maximum(0, np.floor(ribbon_pts.min(axis=0)).astype(int) - 4)
    hi = np.minimum(np.array([sh_x, sh_y, sh_z], dtype=int), np.ceil(ribbon_pts.max(axis=0)).astype(int) + 4)
    scale_z = 1 << int(level)
    assert_crop_allowed(
        SCROLL,
        VOLUME_ID,
        int(lo[2]) * scale_z,
        int(hi[2]) * scale_z,
        purpose="benchmark_ink_legibility",
    )

    # Align origin to chunk grid to minimize chunk splits
    lo_c = np.array([lo[0] // cx * cx, lo[1] // cy * cy, lo[2] // cz * cz], dtype=int)
    hi_c = np.minimum(
        np.array([sh_x, sh_y, sh_z], dtype=int),
        np.array([(hi[0] - 1) // cx * cx + cx, (hi[1] - 1) // cy * cy + cy, (hi[2] - 1) // cz * cz + cz], dtype=int),
    )

    # Identify exact chunks touched by the dense ray ribbon (+ lateral pad for tilted pocket-rim normals)
    offs_fine = np.arange(-pad, pad + 1, 8.0)
    c_set: set[tuple[int, int, int]] = set()
    lat = 16.0
    for o in offs_fine:
        p_o = pts_xyz + o * normals
        for shift_xyz in ((0.0, 0.0, 0.0), (lat, 0.0, 0.0), (-lat, 0.0, 0.0), (0.0, lat, 0.0), (0.0, -lat, 0.0), (0.0, 0.0, lat), (0.0, 0.0, -lat)):
            p_s = p_o + np.asarray(shift_xyz)
            zi = np.clip(np.floor(p_s[..., 2]).astype(int), lo_c[2], hi_c[2] - 1) // cz
            yi = np.clip(np.floor(p_s[..., 1]).astype(int), lo_c[1], hi_c[1] - 1) // cy
            xi = np.clip(np.floor(p_s[..., 0]).astype(int), lo_c[0], hi_c[0] - 1) // cx
            for u in np.unique(np.stack([zi, yi, xi], axis=-1).reshape(-1, 3), axis=0):
                c_set.add((int(u[0]), int(u[1]), int(u[2])))

    vol_shape = (int(hi_c[2] - lo_c[2]), int(hi_c[1] - lo_c[1]), int(hi_c[0] - lo_c[0]))
    vol = np.zeros(vol_shape, dtype=np.uint8)
    uniq = sorted(c_set)

    def _fetch(u: tuple[int, int, int]) -> tuple[tuple[int, int, int], np.ndarray]:
        z0, y0, x0 = u[0] * cz, u[1] * cy, u[2] * cx
        z1, y1, x1 = min(z0 + cz, sh_z), min(y0 + cy, sh_y), min(x0 + cx, sh_x)
        arr = client.read_3d_box(z0, z1, y0, y1, x0, x1, level=level)
        return u, arr

    with ThreadPoolExecutor(max_workers=workers) as pool:
        for u, arr in pool.map(_fetch, uniq):
            z0, y0, x0 = u[0] * cz - lo_c[2], u[1] * cy - lo_c[1], u[2] * cx - lo_c[0]
            vol[z0 : z0 + arr.shape[0], y0 : y0 + arr.shape[1], x0 : x0 + arr.shape[2]] = arr

    return vol, lo_c.astype(np.float64)


def sample_ink3d_trilinear_sparse(
    ink_client: S3ZarrClient,
    coords_xyz: np.ndarray,
    valid: np.ndarray,
    *,
    level: int = 1,
    workers: int = 8,
) -> np.ndarray:
    """Exact trilinear sampling of volumetric 3D ink-3d.zarr at arbitrary surface coordinates."""
    info = ink_client.level_info(level)
    cz, cy, cx = info.chunks
    sh_z, sh_y, sh_x = info.shape
    h, w = valid.shape
    out = np.full((h, w), np.nan, dtype=np.float32)

    ok = np.asarray(valid, dtype=bool) & np.isfinite(coords_xyz).all(axis=-1)
    if not ok.any():
        return out
    pts = coords_xyz[ok].astype(np.float64)
    # Clamp coordinates strictly inside volume for safe trilinear 2x2x2 corners
    z = np.clip(pts[:, 2], 0.0, sh_z - 1.001)
    y = np.clip(pts[:, 1], 0.0, sh_y - 1.001)
    x = np.clip(pts[:, 0], 0.0, sh_x - 1.001)
    z0 = np.floor(z).astype(int)
    y0 = np.floor(y).astype(int)
    x0 = np.floor(x).astype(int)
    fz = z - z0
    fy = y - y0
    fx = x - x0

    # Gather all unique chunks needed by the 8 trilinear corners
    chunk_set: set[tuple[int, int, int]] = set()
    for dz in (0, 1):
        for dy in (0, 1):
            for dx in (0, 1):
                c_ids = np.stack([(z0 + dz) // cz, (y0 + dy) // cy, (x0 + dx) // cx], axis=1)
                for u in np.unique(c_ids, axis=0):
                    chunk_set.add((int(u[0]), int(u[1]), int(u[2])))

    # Fetch chunks into a temporary bounded dict (one region's ribbon is ~30-60 chunks)
    def _fetch(u: tuple[int, int, int]) -> tuple[tuple[int, int, int], np.ndarray]:
        a0, b0, c0 = u[0] * cz, u[1] * cy, u[2] * cx
        arr = ink_client.read_3d_box(a0, min(a0 + cz, sh_z), b0, min(b0 + cy, sh_y), c0, min(c0 + cx, sh_x), level=level)
        return u, arr

    cache: dict[tuple[int, int, int], np.ndarray] = {}
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for u, arr in pool.map(_fetch, sorted(chunk_set)):
            cache[u] = arr

    def _gather(zi: np.ndarray, yi: np.ndarray, xi: np.ndarray) -> np.ndarray:
        vals = np.empty(len(zi), dtype=np.float64)
        c_ids = np.stack([zi // cz, yi // cy, xi // cx], axis=1)
        for u in np.unique(c_ids, axis=0):
            tu = (int(u[0]), int(u[1]), int(u[2]))
            sel = (c_ids == u).all(axis=1)
            arr = cache[tu]
            vals[sel] = arr[zi[sel] - tu[0] * cz, yi[sel] - tu[1] * cy, xi[sel] - tu[2] * cx]
        return vals

    c000 = _gather(z0, y0, x0)
    c001 = _gather(z0, y0, x0 + 1)
    c010 = _gather(z0, y0 + 1, x0)
    c011 = _gather(z0, y0 + 1, x0 + 1)
    c100 = _gather(z0 + 1, y0, x0)
    c101 = _gather(z0 + 1, y0, x0 + 1)
    c110 = _gather(z0 + 1, y0 + 1, x0)
    c111 = _gather(z0 + 1, y0 + 1, x0 + 1)
    interp = (
        c000 * (1 - fz) * (1 - fy) * (1 - fx)
        + c001 * (1 - fz) * (1 - fy) * fx
        + c010 * (1 - fz) * fy * (1 - fx)
        + c011 * (1 - fz) * fy * fx
        + c100 * fz * (1 - fy) * (1 - fx)
        + c101 * fz * (1 - fy) * fx
        + c110 * fz * fy * (1 - fx)
        + c111 * fz * fy * fx
    )
    out[ok] = interp.astype(np.float32)
    cache.clear()
    return out


def make_drifted_surface(ref_xyz: np.ndarray, normals: np.ndarray, voxel_um: float, seed: int) -> np.ndarray:
    """Smooth off-sheet normal drift mimicking an un-snapped offset / surface fit."""
    h, w, _ = ref_xyz.shape
    yy, xx = np.meshgrid(np.linspace(-1.0, 1.0, h), np.linspace(-1.0, 1.0, w), indexing="ij")
    rng = np.random.default_rng(seed)
    ph1, ph2 = rng.uniform(0.0, 2.0 * np.pi, size=2)
    # Mean +34 um off-sheet drift + +/-22 um low-frequency wave (crosses ink sheet boundary smoothly)
    shift_um = 34.0 + 22.0 * np.sin(0.9 * np.pi * yy + ph1) * np.cos(0.9 * np.pi * xx + ph2)
    return ref_xyz + (shift_um / float(voxel_um))[..., None] * normals


def make_sheet_switched_surface(
    ref_xyz: np.ndarray,
    normals: np.ndarray,
    gt_ink: np.ndarray,
    voxel_um: float,
    seed: int,
    *,
    jump_um: float = 58.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Inject a localized +1-winding (+58 um) sheet-switch pocket across the Greek letters."""
    h, w, _ = ref_xyz.shape
    yy, xx = np.meshgrid(np.linspace(-1.0, 1.0, h), np.linspace(-1.0, 1.0, w), indexing="ij")
    # Center pocket directly on the centroid of the ground-truth Greek letter strokes
    if gt_ink.any():
        cy_i, cx_i = np.mean(np.argwhere(gt_ink), axis=0)
        cy = -1.0 + 2.0 * cy_i / max(h - 1, 1)
        cx = -1.0 + 2.0 * cx_i / max(w - 1, 1)
    else:
        cy = cx = 0.0
    rad = 0.36
    r2 = ((yy - cy) / rad) ** 2 + ((xx - cx) / rad) ** 2
    pocket_mask = r2 <= 1.0
    transition = 1.0 / (1.0 + np.exp(7.0 * (np.sqrt(r2) - 1.0)))

    rng = np.random.default_rng(seed + 1000)
    ph1, ph2 = rng.uniform(0.0, 2.0 * np.pi, size=2)
    drift_um = 6.0 * np.sin(np.pi * yy + ph1) * np.cos(np.pi * xx + ph2)
    shift_um = float(jump_um) * transition + drift_um
    corrupted = ref_xyz + (shift_um / float(voxel_um))[..., None] * normals
    return corrupted, pocket_mask


def score_ink_metrics(
    ink_prob_0_255: np.ndarray,
    valid: np.ndarray,
    gt_ink: np.ndarray,
    gt_sup: np.ndarray,
    ref_thr_01: float,
    ref_stroke_mean_255: float,
) -> dict[str, Any]:
    """Exact downstream Greek-letter ink recovery metrics inside supervision mask."""
    sup = np.asarray(gt_sup, dtype=bool)
    yt = np.asarray(gt_ink, dtype=bool) & sup
    val = np.asarray(valid, dtype=bool) & np.isfinite(ink_prob_0_255)
    # Full-domain scores (undelivered pixels get probability 0.0 — penalizes dropped red holes honestly!)
    s_full = np.where(val, np.nan_to_num(ink_prob_0_255, nan=0.0) / 255.0, 0.0)
    y_sup = yt[sup].astype(int)
    s_sup_full = s_full[sup]

    pred_full = s_sup_full >= ref_thr_01
    tp = float(np.sum((y_sup == 1) & pred_full))
    fp = float(np.sum((y_sup == 0) & pred_full))
    fn = float(np.sum((y_sup == 1) & ~pred_full))
    dice = (2.0 * tp / (2.0 * tp + fp + fn)) if (2.0 * tp + fp + fn) > 0 else 0.0
    iou = (tp / (tp + fp + fn)) if (tp + fp + fn) > 0 else 0.0

    # Delivered-only scores
    sup_deliv = sup & val
    if sup_deliv.sum() > 20 and yt[sup_deliv].sum() > 0 and (~yt[sup_deliv]).sum() > 0:
        pr_deliv = pr_auc_exact(yt[sup_deliv], s_full[sup_deliv])
        roc_deliv = roc_auc_exact(yt[sup_deliv], s_full[sup_deliv])
    else:
        pr_deliv = float("nan")
        roc_deliv = float("nan")

    stroke_deliv_rate = float((yt & val).sum() / max(int(yt.sum()), 1))
    bg_mask = sup & ~yt
    mean_stroke_full = float(np.mean(s_full[yt]) * 255.0) if yt.any() else 0.0
    mean_stroke_deliv = float(np.mean(ink_prob_0_255[yt & val])) if (yt & val).any() else 0.0
    mean_bg_full = float(np.mean(s_full[bg_mask]) * 255.0) if bg_mask.any() else 0.0
    _, f05_best = best_f05_threshold(y_sup, s_sup_full)

    return {
        "supervised_pixels": int(sup.sum()),
        "gt_stroke_pixels": int(yt.sum()),
        "ink_stroke_delivery_rate": stroke_deliv_rate,
        "ink_pr_auc_full": pr_auc_exact(y_sup, s_sup_full),
        "ink_roc_auc_full": roc_auc_exact(y_sup, s_sup_full),
        "ink_pr_auc_delivered": pr_deliv if math.isfinite(pr_deliv) else None,
        "ink_roc_auc_delivered": roc_deliv if math.isfinite(roc_deliv) else None,
        "ink_f05_at_ref_thr": f_beta(y_sup, pred_full, beta=0.5),
        "ink_f05_best": f05_best,
        "ink_dice_f1": float(dice),
        "ink_iou": float(iou),
        "ink_mean_prob_on_strokes": mean_stroke_full,
        "ink_mean_prob_on_strokes_delivered": mean_stroke_deliv,
        "ink_stroke_retention_vs_clean": float(mean_stroke_full / max(ref_stroke_mean_255, 1e-6)),
        "ink_mean_prob_on_bg": mean_bg_full,
    }


def run_benchmark() -> dict[str, Any]:
    out_dir = TRACK_ROOT / "results"
    out_dir.mkdir(parents=True, exist_ok=True)
    log_lines: list[str] = []

    def _log(msg: str) -> None:
        print(msg, flush=True)
        log_lines.append(msg)

    ct_client = S3ZarrClient(CT_ZARR)
    ink_client = S3ZarrClient(INK_ZARR)
    rows_by_arm: dict[str, list[dict[str, Any]]] = {a: [] for a in ARMS}
    saved_npz: dict[str, np.ndarray] = {}

    for reg in REGIONS:
        rid = reg["region_id"]
        r0, c0, sz = int(reg["l0_r0"]), int(reg["l0_c0"]), int(reg["l0_size"])
        seed = int(reg["seed"])
        _log(f"\n=== INK LEGIBILITY: {rid} ({reg['letters']}) l0=[{r0}:{r0+sz}, {c0}:{c0+sz}] @ 4.8 um (level 1) ===")

        mesh, _ = fetch_tifxyz_from_s3(reg["tifxyz_path"])
        pts_all = mesh.coords_xyz()
        vm_all = mesh.valid_mask()
        cr0, cr1 = r0 // 20, (r0 + sz) // 20
        cc0, cc1 = c0 // 20, (c0 + sz) // 20
        sub_p = pts_all[cr0:cr1, cc0:cc1].astype(np.float64) / 2.0  # (128, 128, 3) @ level 1 (4.8 um)
        sub_v = vm_all[cr0:cr1, cc0:cc1].copy()
        nom_step_vox = float(np.median([
            np.median(np.linalg.norm(np.diff(sub_p, axis=0), axis=-1)),
            np.median(np.linalg.norm(np.diff(sub_p, axis=1), axis=-1)),
        ]))

        # Load real human-annotated Greek-letter inklabels & supervision (level 2 -> exact clean anti-aliased align to 128x128)
        ci = S3ZarrClient(reg["inklabels_prefix"] + "inklabels.zarr/")
        cs = S3ZarrClient(reg["inklabels_prefix"] + "supervision.zarr/")
        f_lv = 4  # level 2 = 4x downsampled -> 640x640 covering full 2560x2560 l0 cleanly
        lbl2 = ci.read_crop((slice(r0 // f_lv, (r0 + sz) // f_lv), slice(c0 // f_lv, (c0 + sz) // f_lv)), level="2")
        sup2 = cs.read_crop((slice(r0 // f_lv, (r0 + sz) // f_lv), slice(c0 // f_lv, (c0 + sz) // f_lv)), level="2")
        yi = np.linspace(0, lbl2.shape[0] - 1, sub_p.shape[0])
        xi = np.linspace(0, lbl2.shape[1] - 1, sub_p.shape[1])
        yy, xx = np.meshgrid(yi, xi, indexing="ij")
        gt_ink = ndimage.map_coordinates(lbl2, [yy, xx], order=0) > 127
        gt_sup = (ndimage.map_coordinates(sup2, [yy, xx], order=0) > 0) & sub_v
        _log(f"  Grid={sub_p.shape[:2]} step={nom_step_vox:.2f} l1-vox ({nom_step_vox*VOXEL_UM:.1f} um) sup_px={int(gt_sup.sum())} stroke_px={int((gt_ink & gt_sup).sum())}")

        # Smooth normals & sparse-ribbon CT loading (exact real CT along every ray, minimal RAM & S3 traffic)
        ref_nrm = compute_smooth_normals(sub_p, sub_v, sigma_cells=3.0)
        cfg = SnapConfig(voxel_um=VOXEL_UM, reach_um=144.0)
        # Include perturbation headroom (+58 um pocket + 22 um ripple + reach 144 um)
        ribbon_reach = cfg.reach_vox + math.ceil(66.0 / VOXEL_UM)
        t_ld = time.time()
        vol, org = load_sparse_ribbon_volume(ct_client, sub_p, ref_nrm, reach_vox=ribbon_reach, level=LEVEL, workers=8)
        _log(f"  Loaded sparse-ribbon CT zyx={vol.shape} org={org.astype(int).tolist()} in {time.time()-t_ld:.1f}s")

        # Establish CT-centered reference sheet (keeps published mesh tightly anchored within +/-12 um)
        ref_res = snap_surface(sub_p, vol, org, SnapConfig(voxel_um=VOXEL_UM, reach_um=24.0, w_prior=0.35), valid=sub_v)
        # Use original published surface as clean_reference (since inklabels were annotated on published mesh!)
        clean_xyz = sub_p
        clean_val = sub_v
        paper_thr = float(ref_res.paper_threshold)

        # Construct drifted & sheet-switched real-CT inputs
        drifted_xyz = make_drifted_surface(clean_xyz, ref_nrm, VOXEL_UM, seed=seed)
        switched_xyz, pocket_mask = make_sheet_switched_surface(clean_xyz, ref_nrm, gt_ink & gt_sup, VOXEL_UM, seed=seed, jump_um=58.0)

        vparams = _villa_scaled_params(VOXEL_UM, reach_um=144.0)

        # Run all arms
        t0 = time.perf_counter()
        sv_d = ocs.snap_to_paper(drifted_xyz, vol, org, vparams)
        q_vd, st_vd, _, _ = ocs.recover(sv_d, sv_d.snapped, sv_d.state, sv_d.shift, vparams)
        t_vd = time.perf_counter() - t0

        t0 = time.perf_counter()
        rs_d = snap_surface(drifted_xyz, vol, org, cfg, valid=sub_v)
        t_rsd = time.perf_counter() - t0

        t0 = time.perf_counter()
        sv_s = ocs.snap_to_paper(switched_xyz, vol, org, vparams)
        q_vs, st_vs, _, _ = ocs.recover(sv_s, sv_s.snapped, sv_s.state, sv_s.shift, vparams)
        t_vs = time.perf_counter() - t0

        t0 = time.perf_counter()
        rs_s = repair_sheet_switches(switched_xyz, vol, org, cfg, valid=sub_v, max_edge_vox=2.0 * nom_step_vox)
        t_rss = time.perf_counter() - t0

        elig = sub_v & sv_d.inside & sv_s.inside
        gt_sup_e = gt_sup & elig
        gt_ink_e = gt_ink & gt_sup_e

        arm_outputs = [
            ("clean_reference", clean_xyz, clean_val & elig, 0.0),
            ("raw_drifted", drifted_xyz, elig, 0.0),
            ("villa_scaled_on_drifted", q_vd, (st_vd > 0) & elig, t_vd),
            ("recto_snap_on_drifted", rs_d.points_snapped, rs_d.valid & elig, t_rsd),
            ("raw_sheet_switched", switched_xyz, elig, 0.0),
            ("villa_scaled_on_switched", q_vs, (st_vs > 0) & elig, t_vs),
            ("recto_snap_repair_on_switched", rs_s.points_snapped, rs_s.valid & elig, t_rss),
        ]

        # Calibrate reference F0.5 threshold strictly on clean_reference so all other arms use the same frozen threshold
        ink_clean = sample_ink3d_trilinear_sparse(ink_client, clean_xyz, clean_val & elig, level=LEVEL, workers=8)
        y_clean = gt_ink_e[gt_sup_e].astype(int)
        s_clean = np.nan_to_num(ink_clean, nan=0.0)[gt_sup_e] / 255.0
        ref_thr_01, _ = best_f05_threshold(y_clean, s_clean)
        ref_stroke_mean_255 = float(np.nanmean(ink_clean[gt_ink_e]))

        saved_npz[f"{rid}__gt_ink"] = gt_ink_e.astype(np.uint8)
        saved_npz[f"{rid}__gt_sup"] = gt_sup_e.astype(np.uint8)
        saved_npz[f"{rid}__pocket_mask"] = pocket_mask.astype(np.uint8)
        saved_npz[f"{rid}__eligible"] = elig.astype(np.uint8)

        for name, q_out, v_out, secs in arm_outputs:
            ink_map = ink_clean if name == "clean_reference" else sample_ink3d_trilinear_sparse(ink_client, q_out, v_out, level=LEVEL, workers=8)
            im = score_ink_metrics(ink_map, v_out, gt_ink_e, gt_sup_e, ref_thr_01, ref_stroke_mean_255)
            gm = evaluate_surface(
                q_out,
                clean_xyz,
                v_out,
                elig,
                ref_nrm,
                vol,
                org,
                voxel_um=VOXEL_UM,
                nominal_step_vox=nom_step_vox,
                paper_threshold=paper_thr,
                edge_jump_factor=2.0,
            )
            err_n_um = np.abs(np.einsum("ijk,ijk->ij", q_out - clean_xyz, ref_nrm)) * VOXEL_UM
            n_rmse = float(np.sqrt(np.mean(err_n_um[v_out & elig] ** 2))) if (v_out & elig).any() else float("nan")

            # Sample CT texture for visual side-by-side panels
            rel = q_out - org
            lim = np.array([vol.shape[2] - 1, vol.shape[1] - 1, vol.shape[0] - 1], dtype=np.float64)
            ok_ct = v_out & ((rel >= 0.0) & (rel <= lim)).all(axis=-1)
            ct_tex = np.full(q_out.shape[:2], np.nan, dtype=np.float32)
            if ok_ct.any():
                p_ok = rel[ok_ct]
                ct_tex[ok_ct] = ndimage.map_coordinates(vol, [p_ok[:, 2], p_ok[:, 1], p_ok[:, 0]], order=1, mode="nearest", prefilter=False)

            saved_npz[f"{rid}__{name}__ct"] = np.where(np.isfinite(ct_tex), np.clip(ct_tex, 0, 255), 0).astype(np.uint8)
            saved_npz[f"{rid}__{name}__ink"] = np.where(np.isfinite(ink_map), np.clip(ink_map, 0, 255), 0).astype(np.uint8)
            saved_npz[f"{rid}__{name}__valid"] = v_out.astype(np.uint8)

            row = {
                "region_id": rid,
                "letters": reg["letters"],
                "segment_id": reg["segment_id"],
                "voxel_um": VOXEL_UM,
                "arm": name,
                "ref_f05_threshold": ref_thr_01,
                "normal_rmse_delivered_um": n_rmse if math.isfinite(n_rmse) else None,
                "runtime_s": float(secs),
                **im,
                **gm,
            }
            rows_by_arm[name].append(row)
            _log(
                f"  {name:30s}: PR={im['ink_pr_auc_full']:.3f} ROC={im['ink_roc_auc_full']:.3f} "
                f"F0.5={im['ink_f05_at_ref_thr']:.3f} Dice={im['ink_dice_f1']:.3f} IoU={im['ink_iou']:.3f} "
                f"stroke_deliv={im['ink_stroke_delivery_rate']:.3f} ink_on_str={im['ink_mean_prob_on_strokes']:5.1f} "
                f"jumps={gm['long_edges']:4d} sde95={gm['sde_auto_p95']:4.2f} deliv={gm['delivery_rate']:.3f}"
            )

        del vol
        gc.collect()

    # Aggregate across all 3 Greek-letter regions
    agg: dict[str, Any] = {}
    for name in ARMS:
        rlist = rows_by_arm[name]
        agg[name] = {
            "n_regions": len(rlist),
            "ink_pr_auc_full_mean": float(np.mean([r["ink_pr_auc_full"] for r in rlist])),
            "ink_roc_auc_full_mean": float(np.mean([r["ink_roc_auc_full"] for r in rlist])),
            "ink_f05_at_ref_thr_mean": float(np.mean([r["ink_f05_at_ref_thr"] for r in rlist])),
            "ink_f05_best_mean": float(np.mean([r["ink_f05_best"] for r in rlist])),
            "ink_dice_f1_mean": float(np.mean([r["ink_dice_f1"] for r in rlist])),
            "ink_iou_mean": float(np.mean([r["ink_iou"] for r in rlist])),
            "ink_stroke_delivery_rate_mean": float(np.mean([r["ink_stroke_delivery_rate"] for r in rlist])),
            "ink_mean_prob_on_strokes_mean": float(np.mean([r["ink_mean_prob_on_strokes"] for r in rlist])),
            "ink_stroke_retention_vs_clean_mean": float(np.mean([r["ink_stroke_retention_vs_clean"] for r in rlist])),
            "delivery_rate_mean": float(np.mean([r["delivery_rate"] for r in rlist])),
            "long_edges_total": int(sum(r["long_edges"] for r in rlist)),
            "long_edge_rate_mean": float(np.mean([r["long_edge_rate"] for r in rlist])),
            "sde_auto_p95_mean": float(np.mean([r["sde_auto_p95"] for r in rlist])),
            "normal_rmse_delivered_um_mean": float(np.nanmean([r["normal_rmse_delivered_um"] for r in rlist])),
            "runtime_s_mean": float(np.mean([r["runtime_s"] for r in rlist])),
        }
        (out_dir / f"ink_legibility_{name}.json").write_text(json.dumps(rlist, indent=2) + "\n", encoding="utf-8")

    arrays_path = out_dir / "ink_legibility_arrays.npz"
    np.savez_compressed(arrays_path, **saved_npz)

    summary = {
        "benchmark": "downstream_greek_letter_ink_legibility",
        "scroll": SCROLL,
        "volume_id": VOLUME_ID,
        "level": LEVEL,
        "voxel_um": VOXEL_UM,
        "ct_zarr": CT_ZARR,
        "ink3d_zarr": INK_ZARR,
        "regions": [{k: v for k, v in r.items() if k != "seed"} for r in REGIONS],
        "aggregate": agg,
        "arrays_file": arrays_path.name,
        "arrays_size_mb": float(arrays_path.stat().st_size / 1e6),
        "pherc0139_note": (
            "PHerc0139 w030 (20250108000005) and w040 (20250831000000) have 2D inklabels.zarr "
            "and 2D ink-detection TIFs on S3, but no volumetric 3D ink-3d.zarr store for off-sheet "
            "3D probability evaluation; PHercParis4 provides full 3D ink-3d.zarr + human inklabels.zarr."
        ),
    }
    (out_dir / "ink_legibility_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    _log("\n=== AGGREGATE INK LEGIBILITY (3 REGIONS, 6 GREEK LETTERS: Ρ Ο, Θ Η, Α Τ) ===")
    for name in ARMS:
        a = agg[name]
        _log(
            f"  {name:30s}: PR={a['ink_pr_auc_full_mean']:.3f} ROC={a['ink_roc_auc_full_mean']:.3f} "
            f"F0.5={a['ink_f05_at_ref_thr_mean']:.3f} Dice={a['ink_dice_f1_mean']:.3f} IoU={a['ink_iou_mean']:.3f} "
            f"str_deliv={a['ink_stroke_delivery_rate_mean']:.3f} ink_on_str={a['ink_mean_prob_on_strokes_mean']:5.1f} "
            f"jumps={a['long_edges_total']:5d} sde95={a['sde_auto_p95_mean']:4.2f} deliv={a['delivery_rate_mean']:.3f}"
        )
    _log(f"  Saved {arrays_path.name} ({summary['arrays_size_mb']:.2f} MB)")
    (out_dir / "ink_legibility_bench.log").write_text("\n".join(log_lines) + "\n", encoding="utf-8")
    return summary


if __name__ == "__main__":
    run_benchmark()
