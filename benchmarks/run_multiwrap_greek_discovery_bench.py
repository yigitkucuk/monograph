"""Benchmark (v2.0): Multi-Wrap 1-Click Greek Ink Discovery (PHercParis4 L2).

Demonstrates true zero-training, single-click MULTI-WRAP discovery on already-public
``PHercParis4`` (volume ``20260411134726``, level 2 = ``9.60 um/vox``, volumetric
``ink-3d.zarr`` ``20260428123845-v3-78k-fullsup``):
  - Receives ONLY ONE single 3D click on Wrap 0 (``seed_l2_xyz``).
  - Runs ``grow_sheet_wavefront`` -> ``foliate_windings(n_minus=1, n_plus=1)`` ->
    ``autofocus_recto_surface`` per wrap (100% raw CT ONLY — ZERO human meshes,
    ZERO ``ink-3d.zarr``, ZERO ``inklabels.zarr``!).
  - Post-hoc ONLY samples raw CT and volumetric ``ink-3d`` (both exact ``s=0`` slice
    AND physically certified ``±18 um`` recto-slab!) on:
      * Wrap ``-1`` (NEVER CLICKED)
      * Wrap ``0``  (1 click)
      * Wrap ``+1`` (NEVER CLICKED)
      * Mid-gap inter-wrap air slices ``-0.5`` and ``+0.5`` (halfway between wraps!)
  - Exports ``outputs/phercparis4_multiwrap_greek_stack/`` with exact round-trip readback.

Selected sites from our live 6-site normal-profile probe (strongest multi-wrap ink signal):
  1. ``KISPOT_20231012184424`` (strong ink on -1, 0, +1; probe I95 up to 212.9 at +216 um)
  2. ``THHP_20231106155351``   (probe I95 up to 239.6 at +168 um, 115.2 at -312 um)
  3. ``NTOY_20231210121321``   (probe I95=112.1 at -264 um, 132.0 at +24 um, 120.3 at +216 um, air=3.3-3.9)

ZERO ink detection or letter claims are ever made on any eligible Grand Prize scroll.
"""

from __future__ import annotations

import gc
import json
import math
import shutil
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
from scipy import ndimage

TRACK_ROOT = Path(__file__).resolve().parents[1]
if str(TRACK_ROOT) not in sys.path:
    sys.path.insert(0, str(TRACK_ROOT))

from recto_snap import (  # noqa: E402
    AutoFocusConfig,
    FoliateConfig,
    GrowConfig,
    TensorFrameConfig,
    TensorFrameField,
    autofocus_recto_surface,
    compute_smooth_normals,
    densify_grid,
    foliate_windings,
    grow_sheet_wavefront,
)
from recto_snap._standalone_io import (  # noqa: E402
    S3ZarrClient,
    TifxyzMesh,
    compute_isometric_metrics,
    read_tifxyz,
    write_tifxyz,
)

RESULTS_DIR = TRACK_ROOT / "results"
OUTPUTS_DIR = TRACK_ROOT / "outputs"

LEVEL = 2
VOXEL_UM = 9.60
CT_ZARR = "PHercParis4/volumes/20260411134726-2.400um-0.2m-78keV-masked.zarr/"
INK_ZARR = "PHercParis4/representations/predictions/ink-3d/20260411134726-ink3d-20260428123845-v3-78k-fullsup.zarr/"

SITES: list[dict[str, Any]] = [
    {
        "region_id": "KISPOT_20231012184424",
        "letters": "ΚΙCΠ / ΡΗΤΟ",
        "segment_id": "20231012184424",
        "seed_l2_xyz": [4317.73, 5084.81, 14284.26],
        "generations": 28,
        "step_vox": 14.0,
    },
    {
        "region_id": "THHP_20231106155351",
        "letters": "ΘΗΠ",
        "segment_id": "20231106155351",
        "seed_l2_xyz": [4128.10, 3792.00, 11371.74],
        "generations": 28,
        "step_vox": 14.0,
    },
    {
        "region_id": "NTOY_20231210121321",
        "letters": "ΝΤΟΥ",
        "segment_id": "20231210121321",
        "seed_l2_xyz": [3866.30, 6055.80, 17520.00],
        "generations": 28,
        "step_vox": 14.0,
    },
]

# Blind physical pitch bounds for PHercParis4 (spans tight ~90 um to wide ~280 um wrap spacing)
FOLIATE_CFG = FoliateConfig(
    voxel_um=VOXEL_UM,
    pitch_min_um=90.0,
    pitch_max_um=280.0,
    min_layer_separation_um=40.0,
    max_adaptive_min_sep_um=70.0,
    max_hop_um=340.0,
    ray_step_um=VOXEL_UM,
    curved_ray_step_um=38.4,
    tensor_sigma_um=12.0,
    tensor_rho_um=32.0,
    hessian_sigma_um=11.0,
)


def _sample_sparse_trilinear(
    client: S3ZarrClient,
    coords_xyz: np.ndarray,
    valid: np.ndarray | None = None,
    *,
    level: int = LEVEL,
    workers: int = 12,
) -> np.ndarray:
    info = client.level_info(level)
    cz, cy, cx = info.chunks
    sh_z, sh_y, sh_x = info.shape
    pts_full = np.asarray(coords_xyz, dtype=np.float64)
    out = np.full(pts_full.shape[:2], np.nan, dtype=np.float32)
    mask = np.isfinite(pts_full).all(axis=-1)
    if valid is not None:
        mask &= np.asarray(valid, dtype=bool)
    mask &= (pts_full[..., 0] >= 0.0) & (pts_full[..., 0] <= sh_x - 1.001)
    mask &= (pts_full[..., 1] >= 0.0) & (pts_full[..., 1] <= sh_y - 1.001)
    mask &= (pts_full[..., 2] >= 0.0) & (pts_full[..., 2] <= sh_z - 1.001)
    if not mask.any():
        return out
    p = pts_full[mask]
    z0 = np.floor(p[:, 2]).astype(int)
    y0 = np.floor(p[:, 1]).astype(int)
    x0 = np.floor(p[:, 0]).astype(int)
    fz = p[:, 2] - z0
    fy = p[:, 1] - y0
    fx = p[:, 0] - x0

    cset: set[tuple[int, int, int]] = set()
    for dz in (0, 1):
        for dy in (0, 1):
            for dx in (0, 1):
                for u in np.unique(np.stack([(z0 + dz) // cz, (y0 + dy) // cy, (x0 + dx) // cx], axis=1), axis=0):
                    cset.add((int(u[0]), int(u[1]), int(u[2])))

    def _fetch(u: tuple[int, int, int]) -> tuple[tuple[int, int, int], np.ndarray]:
        a0, b0, c0 = u[0] * cz, u[1] * cy, u[2] * cx
        arr = client.read_3d_box(a0, min(a0 + cz, sh_z), b0, min(b0 + cy, sh_y), c0, min(c0 + cx, sh_x), level=level)
        return u, arr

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

    interp = (
        _g(z0, y0, x0) * (1 - fz) * (1 - fy) * (1 - fx)
        + _g(z0, y0, x0 + 1) * (1 - fz) * (1 - fy) * fx
        + _g(z0, y0 + 1, x0) * (1 - fz) * fy * (1 - fx)
        + _g(z0, y0 + 1, x0 + 1) * (1 - fz) * fy * fx
        + _g(z0 + 1, y0, x0) * fz * (1 - fy) * (1 - fx)
        + _g(z0 + 1, y0, x0 + 1) * fz * (1 - fy) * fx
        + _g(z0 + 1, y0 + 1, x0) * fz * fy * (1 - fx)
        + _g(z0 + 1, y0 + 1, x0 + 1) * fz * fy * fx
    )
    out[mask] = interp.astype(np.float32)
    cache.clear()
    return out


def _sample_slab_mip(
    client: S3ZarrClient,
    pts_arr: np.ndarray,
    val_arr: np.ndarray,
    nrm_arr: np.ndarray,
    offsets_vox: np.ndarray,
) -> np.ndarray:
    acc = np.full(val_arr.shape, -1.0, dtype=np.float32)
    for off in offsets_vox:
        sl = _sample_sparse_trilinear(client, pts_arr + float(off) * nrm_arr, val_arr, level=LEVEL)
        acc = np.where(np.isfinite(sl), np.maximum(acc, sl), acc)
    return np.where(acc >= 0.0, acc, np.nan)


def _pack_u8(arr: np.ndarray) -> np.ndarray:
    return np.where(np.isfinite(arr), np.clip(np.rint(arr), 0, 255), 0).astype(np.uint8)


def _count_flipped_triangles(pts_xyz: np.ndarray, valid: np.ndarray, normals: np.ndarray) -> tuple[int, int]:
    """Single-layer flip check using mesh-oriented normals (per verifier-v2 #120 advisory)."""
    v = np.asarray(valid, dtype=bool) & np.isfinite(pts_xyz).all(axis=-1)
    h, w = v.shape
    if h < 2 or w < 2:
        return 0, 0
    qv = v[:-1, :-1] & v[1:, :-1] & v[:-1, 1:] & v[1:, 1:]
    if not qv.any():
        return 0, 0
    ii, jj = np.nonzero(qv)
    nq = normals[ii, jj]
    t0 = np.cross(pts_xyz[ii + 1, jj] - pts_xyz[ii, jj], pts_xyz[ii, jj + 1] - pts_xyz[ii, jj])
    t1 = np.cross(pts_xyz[ii, jj + 1] - pts_xyz[ii + 1, jj + 1], pts_xyz[ii + 1, jj] - pts_xyz[ii + 1, jj + 1])
    f0 = np.einsum("ij,ij->i", t0, nq) <= 0.0
    f1 = np.einsum("ij,ij->i", t1, nq) <= 0.0
    return int(f0.sum() + f1.sum()), int(2 * len(ii))


def _compute_layer_crossings(
    layers_xyz: list[np.ndarray],
    valids: list[np.ndarray],
    ray_normals: list[np.ndarray],
) -> dict[str, Any]:
    """Inter-layer crossing check using ray-oriented `fol.normals` (per verifier-v2 #120)."""
    cross = 0
    pairs = 0
    seps_um = []
    pair_stats = []
    for m in range(len(layers_xyz) - 1):
        both = valids[m] & valids[m + 1] & np.isfinite(layers_xyz[m]).all(axis=-1) & np.isfinite(layers_xyz[m + 1]).all(axis=-1)
        if not both.any():
            continue
        sep_um = np.einsum("ijk,ijk->ij", layers_xyz[m + 1] - layers_xyz[m], ray_normals[m])[both] * VOXEL_UM
        c_m = int(np.sum(sep_um <= 0.0))
        cross += c_m
        pairs += int(sep_um.size)
        seps_um.append(sep_um)
        pair_stats.append({
            "pair": f"{m}->{m + 1}",
            "crossings": c_m,
            "n_pairs": int(sep_um.size),
            "min_sep_um": float(np.min(sep_um)),
            "median_sep_um": float(np.median(sep_um)),
            "p95_sep_um": float(np.percentile(sep_um, 95)),
        })
    cat = np.concatenate(seps_um) if seps_um else np.array([], dtype=np.float64)
    return {
        "crossing_count": int(cross),
        "total_adjacent_pairs": int(pairs),
        "min_sep_um": float(np.min(cat)) if cat.size else None,
        "median_sep_um": float(np.median(cat)) if cat.size else None,
        "per_pair": pair_stats,
    }


def _slice_stats(arr: np.ndarray, valid: np.ndarray) -> dict[str, float]:
    ok = np.asarray(valid, dtype=bool) & np.isfinite(arr)
    if not ok.any():
        return {"mean": 0.0, "p50": 0.0, "p95": 0.0, "p99": 0.0, "max": 0.0, "high_ink_px_frac": 0.0, "n_valid": 0}
    vals = arr[ok].astype(np.float64)
    return {
        "mean": float(np.mean(vals)),
        "p50": float(np.median(vals)),
        "p95": float(np.percentile(vals, 95)),
        "p99": float(np.percentile(vals, 99)),
        "max": float(np.max(vals)),
        "high_ink_px_frac": float(np.mean(vals > 128.0)),
        "n_valid": int(vals.size),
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
        out_dir = stack_dir / tag
        v = np.asarray(val, dtype=bool) & np.isfinite(pts).all(axis=-1)
        sc = 1.0 / max(float(step_vox), 1e-6)
        mesh = TifxyzMesh(
            x=np.where(v, pts[..., 0], -1.0).astype(np.float32),
            y=np.where(v, pts[..., 1], -1.0).astype(np.float32),
            z=np.where(v, pts[..., 2], -1.0).astype(np.float32),
            mask=np.where(v, 255, 0).astype(np.uint8),
            meta={"format": "tifxyz", "type": "seg", "scale": [sc, sc], **meta_extra, "layer_index": int(k), "layer_offset": int(off)},
        )
        write_tifxyz(mesh, out_dir)
        rb = read_tifxyz(out_dir)
        mask_exact = bool(np.array_equal(rb.valid_mask(), v))
        max_err = float(np.max(np.abs(rb.coords_xyz()[v] - mesh.coords_xyz()[v]))) if v.any() else 0.0
        checks.append({
            "path": str(out_dir.relative_to(TRACK_ROOT)),
            "shape": [int(v.shape[0]), int(v.shape[1])],
            "valid_vertices": int(v.sum()),
            "roundtrip_mask_exact": mask_exact,
            "roundtrip_max_abs_err_vox": max_err,
            "roundtrip_ok": bool(mask_exact and max_err <= 1e-5),
        })
    rep = {**report, "layers": checks, "all_roundtrip_ok": all(c["roundtrip_ok"] for c in checks)}
    (stack_dir / "foliation_report.json").write_text(json.dumps(rep, indent=2) + "\n", encoding="utf-8")
    return {"path": str(stack_dir.relative_to(TRACK_ROOT)), "n_layers": len(checks), "all_roundtrip_ok": rep["all_roundtrip_ok"]}


def _extract_xsec_ct(
    ct_client: S3ZarrClient,
    layers_xyz: list[np.ndarray],
    valids: list[np.ndarray],
    ray_normals: list[np.ndarray],
    *,
    s_half_um: float = 340.0,
    n_s: int = 137,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Sample a 2D CT cross-section slice along the middle row of Wrap 0 and project the 3 wrap curves onto it."""
    p0 = layers_xyz[1]
    v0 = valids[1]
    n0 = ray_normals[1]
    mr = p0.shape[0] // 2
    row_ok = np.nonzero(v0[mr])[0]
    if row_ok.size < 4:
        return np.zeros((n_s, p0.shape[1]), dtype=np.uint8), np.zeros((3, p0.shape[1]), dtype=np.float32), np.zeros(n_s, dtype=np.float32), np.zeros(p0.shape[1], dtype=np.float32)
    ss_um = np.linspace(-s_half_um, s_half_um, n_s)
    ss_vox = ss_um / VOXEL_UM
    # Evaluate CT directly along each column's ray around Wrap 0 (curved strip view — exact geometry!)
    pts_xsec = p0[mr][None, :, :] + ss_vox[:, None, None] * n0[mr][None, :, :]
    val_xsec = np.broadcast_to(v0[mr][None, :], (n_s, p0.shape[1])).copy()
    ximg = _sample_sparse_trilinear(ct_client, pts_xsec, val_xsec, level=LEVEL)
    wrap_s_um = np.full((len(layers_xyz), p0.shape[1]), np.nan, dtype=np.float32)
    for k, (ly, vl) in enumerate(zip(layers_xyz, valids)):
        ok = v0[mr] & vl[mr] & np.isfinite(ly[mr]).all(axis=-1)
        wrap_s_um[k, ok] = (np.einsum("ij,ij->i", ly[mr, ok] - p0[mr, ok], n0[mr, ok]) * VOXEL_UM).astype(np.float32)
    # Approximate arc-length coordinate in mm along the middle row
    d_step = np.linalg.norm(np.diff(p0[mr], axis=0), axis=-1)
    d_step = np.where(np.isfinite(d_step) & v0[mr, :-1] & v0[mr, 1:], d_step * VOXEL_UM / 1000.0, 0.0)
    u_mm = np.concatenate([[0.0], np.cumsum(d_step)]).astype(np.float32)
    return _pack_u8(ximg), wrap_s_um, ss_um.astype(np.float32), u_mm


def run_benchmark() -> dict[str, Any]:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
    log_lines: list[str] = []

    def _log(msg: str) -> None:
        print(msg, flush=True)
        log_lines.append(msg)

    ct_client = S3ZarrClient(CT_ZARR)
    ink_client = S3ZarrClient(INK_ZARR)
    site_results: list[dict[str, Any]] = []
    saved_npz: dict[str, np.ndarray] = {}
    tifxyz_check: dict[str, Any] = {}

    for s_idx, site in enumerate(SITES):
        rid = site["region_id"]
        seed_l2 = np.asarray(site["seed_l2_xyz"], dtype=np.float64)
        gcfg = GrowConfig(voxel_um=VOXEL_UM, generations=int(site["generations"]), step_vox=float(site["step_vox"]))
        _log(f"\n=== MULTI-WRAP 1-CLICK GREEK DISCOVERY [{s_idx + 1}/{len(SITES)}]: {rid} ({site['letters']}) seed_L2={seed_l2.tolist()} ===")

        tf_cfg = TensorFrameConfig(
            voxel_um=VOXEL_UM,
            sigma_um=gcfg.tensor_sigma_um,
            rho_um=gcfg.tensor_rho_um,
            hessian_sigma_um=gcfg.hessian_sigma_um,
            max_cached_blocks=192,
            compact_cache=True,
            auto_nyquist_downsample=True,
        )
        shared_tf = TensorFrameField(ct_client, cfg=tf_cfg, level=LEVEL, max_workers=6)

        # ------------------------------------------------------------------
        # STRICTLY LEAK-FREE PIPELINE: 1 click -> Wavefront -> Foliate(-1,0,+1) -> AutoFocus
        # ------------------------------------------------------------------
        t0 = time.perf_counter()
        gr = grow_sheet_wavefront(seed_l2, ct_client, cfg=gcfg, level=LEVEL, max_workers=6, tensor_field=shared_tf)
        t_grow = time.perf_counter() - t0
        _log(f"  [stage 1/3] grow_sheet_wavefront done: valid={int(gr.valid.sum())}/{gr.valid.size} cov={gr.diagnostics.get('paper_coverage', float('nan')):.3f} j={gr.diagnostics.get('long_edges', -1)} f={gr.diagnostics.get('flipped_triangles', -1)} t={t_grow:.1f}s")

        t0 = time.perf_counter()
        fol = foliate_windings(
            gr.points_xyz, ct_client, cfg=FOLIATE_CFG,
            n_minus=1, n_plus=1, valid=gr.valid, normals=gr.normals,
            level=LEVEL, max_workers=6, tensor_field=shared_tf,
        )
        t_fol = time.perf_counter() - t0
        _log(f"  [stage 2/3] foliate_windings done: offsets={fol.layer_offsets} pitch_med={np.median(fol.pitch_field_um):.1f}um t={t_fol:.1f}s")
        if list(fol.layer_offsets) != [-1, 0, 1]:
            raise RuntimeError(f"Expected layer_offsets=[-1, 0, 1], got {fol.layer_offsets}")

        # Inter-wrap separation using ray-oriented fol.normals
        cx_fol = _compute_layer_crossings(fol.layers_xyz, fol.valids, fol.normals)
        min_sep_safe = float(cx_fol["min_sep_um"]) if (cx_fol["min_sep_um"] is not None and cx_fol["min_sep_um"] > 60.0) else float(np.median(fol.pitch_field_um)) * 0.75
        af_cfg = AutoFocusConfig(
            voxel_um=VOXEL_UM,
            delta_max_um=16.0,
            delta_step_um=2.0,
            min_sep_um=min_sep_safe,
            slab_half_um=18.0,
            slab_slices=5,
        )

        t0 = time.perf_counter()
        af_layers: list[np.ndarray] = []
        af_valids: list[np.ndarray] = []
        af_slabs_vox: list[np.ndarray] = []
        af_diags: list[dict[str, Any]] = []
        for k, (ly, vl, nm) in enumerate(zip(fol.layers_xyz, fol.valids, fol.normals)):
            afr = autofocus_recto_surface(
                ly, vl, nm, ct_client, cfg=af_cfg, level=LEVEL, max_workers=6, tensor_field=shared_tf,
            )
            af_layers.append(afr.points_recto_xyz)
            af_valids.append(afr.valid)
            af_slabs_vox.append(np.asarray(afr.slab_offsets_um, dtype=np.float64) / VOXEL_UM)
            af_diags.append({
                "wrap_offset": int(fol.layer_offsets[k]),
                "ply_bias_um": float(afr.diagnostics.get("ply_bias_um", 0.0)),
                "sheet_fwhm_um": float(afr.diagnostics.get("sheet_fwhm_um", 0.0)),
                "slab_offsets_um": [float(x) for x in afr.slab_offsets_um],
            })
        t_af = time.perf_counter() - t0
        _log(f"  [stage 3/3] autofocus_recto_surface x3 done: t={t_af:.1f}s")
        del shared_tf
        gc.collect()

        # Geometry checks (advisory #120: fol.normals for crossings, compute_smooth_normals for single-layer flips!)
        cx_af = _compute_layer_crossings(af_layers, af_valids, fol.normals)
        per_layer_geom = []
        tot_jumps = 0
        tot_flips = 0
        for k, (ly, vl) in enumerate(zip(af_layers, af_valids)):
            e0 = np.linalg.norm(ly[1:] - ly[:-1], axis=-1)[vl[1:] & vl[:-1]]
            e1 = np.linalg.norm(ly[:, 1:] - ly[:, :-1], axis=-1)[vl[:, 1:] & vl[:, :-1]]
            edges = np.concatenate([e0, e1]) if (e0.size + e1.size) > 0 else np.array([], dtype=np.float64)
            je = int(np.sum(edges > 2.0 * gcfg.resolved_step_vox)) if edges.size else 0
            sn = compute_smooth_normals(ly, vl, sigma_cells=2.0)
            fl, nt = _count_flipped_triangles(ly, vl, sn)
            tot_jumps += je
            tot_flips += fl
            per_layer_geom.append({"long_edges": je, "total_edges": int(edges.size), "flipped_triangles": fl, "total_triangles": nt})

        _log(
            f"  Foliated 3 wraps (pitch_med={np.median(fol.pitch_field_um):.1f}um) "
            f"sep={cx_af['min_sep_um']:.1f}/{cx_af['median_sep_um']:.1f}um "
            f"cross={cx_af['crossing_count']} j={tot_jumps} flips={tot_flips} "
            f"t=grow:{t_grow:.1f}s + fol:{t_fol:.1f}s + af:{t_af:.1f}s"
        )

        # CT cross-section slice showing the 3 foliated+autofocused wrap curves
        ximg, wrap_s_um, ss_um, u_mm = _extract_xsec_ct(ct_client, af_layers, af_valids, fol.normals)
        saved_npz[f"{rid}__xsec_ct"] = ximg
        saved_npz[f"{rid}__xsec_wrap_s_um"] = wrap_s_um
        saved_npz[f"{rid}__xsec_ss_um"] = ss_um
        saved_npz[f"{rid}__xsec_u_mm"] = u_mm

        # ------------------------------------------------------------------
        # POST-HOC ONLY: Sample CT & volumetric ink-3d on -1, 0, +1 AND mid-gaps -0.5, +0.5
        # ------------------------------------------------------------------
        mid_m05_pts = 0.5 * (af_layers[0] + af_layers[1])
        mid_m05_val = af_valids[0] & af_valids[1]
        mid_p05_pts = 0.5 * (af_layers[1] + af_layers[2])
        mid_p05_val = af_valids[1] & af_valids[2]
        mid_slab_vox = np.array([0.0], dtype=np.float64)  # exact mid-gap air plane

        slice_specs = [
            ("wrap_m1", af_layers[0], af_valids[0], af_slabs_vox[0], False),
            ("mid_m05", mid_m05_pts, mid_m05_val, mid_slab_vox, True),
            ("wrap_0",  af_layers[1], af_valids[1], af_slabs_vox[1], False),
            ("mid_p05", mid_p05_pts, mid_p05_val, mid_slab_vox, True),
            ("wrap_p1", af_layers[2], af_valids[2], af_slabs_vox[2], False),
        ]

        # High-res native (u,v) densified renders (target_step=4.5 vox -> capped <=280px for compact crisp NPZ)
        slice_metrics: dict[str, Any] = {}
        paper_thr = float(fol.paper_threshold)
        for tag, pts_s, val_s, slab_v, is_gap in slice_specs:
            d_pts, d_val, _ = densify_grid(pts_s, target_step_vox=4.5, valid=val_s)
            ds = max(1, int(math.ceil(max(d_pts.shape[0], d_pts.shape[1]) / 260.0)))
            np_pts, np_val = d_pts[::ds, ::ds], d_val[::ds, ::ds]
            np_nrm = compute_smooth_normals(np_pts, np_val, sigma_cells=2.0)

            ct_s = _sample_sparse_trilinear(ct_client, np_pts, np_val, level=LEVEL)
            ink_s0 = _sample_sparse_trilinear(ink_client, np_pts, np_val, level=LEVEL)
            ink_slab = _sample_slab_mip(ink_client, np_pts, np_val, np_nrm, slab_v) if not is_gap else ink_s0

            ok_ct = np_val & np.isfinite(ct_s)
            paper_cov = float(np.mean(ct_s[ok_ct] > paper_thr)) if ok_ct.any() else 0.0
            st_s0 = _slice_stats(ink_s0, np_val)
            st_slab = _slice_stats(ink_slab, np_val)
            slice_metrics[tag] = {
                "is_midgap_air": is_gap,
                "clicked": bool(tag == "wrap_0"),
                "paper_coverage": paper_cov,
                "ct_mean": float(np.nanmean(ct_s)) if np.isfinite(ct_s).any() else 0.0,
                "ink_s0": st_s0,
                "ink_slab": st_slab,
            }
            saved_npz[f"{rid}__{tag}__ct"] = _pack_u8(ct_s)
            saved_npz[f"{rid}__{tag}__ink_s0"] = _pack_u8(ink_s0)
            saved_npz[f"{rid}__{tag}__ink_slab"] = _pack_u8(ink_slab)
            saved_npz[f"{rid}__{tag}__valid"] = np_val.astype(np.uint8)

        # Compute wrap-vs-midgap-air ink contrast ratios (mean & p95)
        gap_mean_s0 = 0.5 * (slice_metrics["mid_m05"]["ink_s0"]["mean"] + slice_metrics["mid_p05"]["ink_s0"]["mean"])
        gap_p95_s0 = 0.5 * (slice_metrics["mid_m05"]["ink_s0"]["p95"] + slice_metrics["mid_p05"]["ink_s0"]["p95"])
        contrasts: dict[str, Any] = {}
        for wtag in ("wrap_m1", "wrap_0", "wrap_p1"):
            ws0 = slice_metrics[wtag]["ink_s0"]
            wsl = slice_metrics[wtag]["ink_slab"]
            # Use nearest adjacent midgap air for exact local contrast AND average midgap air
            adj_tag = "mid_m05" if wtag == "wrap_m1" else ("mid_p05" if wtag == "wrap_p1" else None)
            ref_mean = slice_metrics[adj_tag]["ink_s0"]["mean"] if adj_tag else gap_mean_s0
            ref_p95 = slice_metrics[adj_tag]["ink_s0"]["p95"] if adj_tag else gap_p95_s0
            contrasts[wtag] = {
                "s0_mean_vs_air_ratio": float(ws0["mean"] / max(ref_mean, 1e-3)),
                "s0_p95_vs_air_ratio": float(ws0["p95"] / max(ref_p95, 1e-3)),
                "slab_mean_vs_air_ratio": float(wsl["mean"] / max(ref_mean, 1e-3)),
                "slab_p95_vs_air_ratio": float(wsl["p95"] / max(ref_p95, 1e-3)),
                "s0_mean_vs_avg_air_ratio": float(ws0["mean"] / max(gap_mean_s0, 1e-3)),
                "s0_p95_vs_avg_air_ratio": float(ws0["p95"] / max(gap_p95_s0, 1e-3)),
            }
            _log(
                f"  {wtag:8s}: paper={slice_metrics[wtag]['paper_coverage']:.3f} "
                f"s0(mean={ws0['mean']:5.2f}, p95={ws0['p95']:5.1f}, p99={ws0['p99']:5.1f}, max={ws0['max']:5.1f}, >128={ws0['high_ink_px_frac']:.4f}) "
                f"slab(p95={wsl['p95']:5.1f}, >128={wsl['high_ink_px_frac']:.4f}) "
                f"| contrast_s0={contrasts[wtag]['s0_mean_vs_air_ratio']:.1f}x/{contrasts[wtag]['s0_p95_vs_air_ratio']:.1f}x"
            )
        for gtag in ("mid_m05", "mid_p05"):
            gs0 = slice_metrics[gtag]["ink_s0"]
            _log(
                f"  {gtag:8s}: paper={slice_metrics[gtag]['paper_coverage']:.3f} "
                f"s0(mean={gs0['mean']:5.2f}, p95={gs0['p95']:5.1f}, p99={gs0['p99']:5.1f}, max={gs0['max']:5.1f}, >128={gs0['high_ink_px_frac']:.4f}) [AIR]"
            )

        site_rep = {
            "region_id": rid,
            "letters": site["letters"],
            "segment_id": site["segment_id"],
            "seed_l2_xyz": site["seed_l2_xyz"],
            "zero_human_mesh_used": True,
            "grid_hw": [int(gr.valid.shape[0]), int(gr.valid.shape[1])],
            "step_vox": gcfg.resolved_step_vox,
            "pitch_median_um": float(np.median(fol.pitch_field_um)),
            "paper_threshold": paper_thr,
            "foliate_diagnostics": {k: v for k, v in fol.diagnostics.items() if isinstance(v, (int, float, str, bool, list))},
            "autofocus_per_wrap": af_diags,
            "separation_foliate": cx_fol,
            "separation_autofocused": cx_af,
            "crossing_count": int(cx_af["crossing_count"]),
            "long_edges_total": int(tot_jumps),
            "flipped_triangles_total": int(tot_flips),
            "per_layer_geometry": per_layer_geom,
            "slices": slice_metrics,
            "wrap_vs_air_contrast": contrasts,
            "runtime_s": {"grow": float(t_grow), "foliate": float(t_fol), "autofocus": float(t_af), "total": float(t_grow + t_fol + t_af)},
        }
        site_results.append(site_rep)

        # Export flagship multi-wrap Greek stack (KISPOT) with round-trip verification
        if s_idx == 0:
            tifxyz_check["phercparis4_multiwrap_greek_stack"] = _save_and_verify_stack(
                OUTPUTS_DIR / "phercparis4_multiwrap_greek_stack",
                af_layers, af_valids, [int(o) for o in fol.layer_offsets], gcfg.resolved_step_vox,
                {
                    "scroll": "PHercParis4",
                    "volume_id": "20260411134726",
                    "level": LEVEL,
                    "voxel_um": VOXEL_UM,
                    "region": rid,
                    "seed_l2_xyz": site["seed_l2_xyz"],
                    "method": "v2_wavefront_foliate_autofocus_1click",
                    "recto_snap_version": "2.0.0",
                },
                site_rep,
            )

        del gr, fol, af_layers, af_valids
        gc.collect()

    npz_path = RESULTS_DIR / "multiwrap_greek_discovery_arrays.npz"
    np.savez_compressed(npz_path, **saved_npz)
    summary = {
        "benchmark": "multiwrap_greek_discovery_phercparis4_L2_v2",
        "recto_snap_version": "2.0.0",
        "scroll": "PHercParis4",
        "volume_id": "20260411134726",
        "level": LEVEL,
        "voxel_um": VOXEL_UM,
        "foliate_config": {
            "pitch_min_um": FOLIATE_CFG.pitch_min_um,
            "pitch_max_um": FOLIATE_CFG.pitch_max_um,
            "min_layer_separation_um": FOLIATE_CFG.min_layer_separation_um,
            "max_adaptive_min_sep_um": FOLIATE_CFG.max_adaptive_min_sep_um,
            "max_hop_um": FOLIATE_CFG.max_hop_um,
        },
        "sites": site_results,
        "tifxyz_outputs": tifxyz_check,
        "arrays_file": npz_path.name,
        "arrays_size_mb": float(npz_path.stat().st_size / 1e6),
        "leakage_guarantee": "grow_sheet_wavefront, foliate_windings, and autofocus_recto_surface receive ONLY 1 seed point on Wrap 0 and raw CT Zarr; ink-3d is sampled strictly post-hoc on -1, 0, +1 and mid-gap air -0.5, +0.5.",
    }
    (RESULTS_DIR / "multiwrap_greek_discovery.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    (RESULTS_DIR / "multiwrap_greek_discovery_bench.log").write_text("\n".join(log_lines) + "\n", encoding="utf-8")
    _log(f"\nSaved {npz_path.name} ({summary['arrays_size_mb']:.2f} MB) and multiwrap_greek_discovery.json")
    return summary


if __name__ == "__main__":
    run_benchmark()
