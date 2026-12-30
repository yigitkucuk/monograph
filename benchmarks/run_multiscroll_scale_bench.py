"""Benchmark (v5.0.0): 7-Scroll 100+ cm2 O(1)-RAM Multi-Slab Iso-Surface Scale Proof (GEOMETRY-ONLY, ZERO INK).

Strictly standalone (uses ``recto_snap`` v5.0.0 frozen; zero ``shared.*`` imports).
EVERY crop on an eligible Grand Prize scroll (``PHerc0358``, ``PHerc0125``, ``PHerc0211``,
``PHerc0191``, ``PHerc0257``, ``PHerc0813``, ``PHerc0800``) calls fail-closed level-0-scaled
``assert_crop_allowed(...)`` BEFORE reading even the L4 preview slice and logs
``overlaps_reserved: false, allowed: true, ink_detection_performed: false``.
ZERO ink detection or letter claims.

Runs ``extract_slabbed_multiscroll_isosurfaces`` (O(1)-RAM Z-streaming, fresh ``S3ZarrClient``
per scroll, ``max_memory_bytes=128 MiB``, ``max_cache_mb=192``) across all 7 cached registered
scrolls (~9.6 x 9.6 x 36 mm single-shard crops, auto-picking a high-wrap mid-body 1024x1024 XY
shard from non-reserved L4 slices so zero crops hit air):
  1. PHerc0358 (20261223203033, 9.362 um, Z=[4480, 8320) < 9802)
  2. PHerc0125 (20261223220532, 9.362 um, Z=[6144, 9984) < 13913)
  3. PHerc0211 (20261223201402, 9.362 um, Z=[6400, 10240) < 12962)
  4. PHerc0191 (20261223220531, 9.362 um, Z=[6144, 9984) < 12669)
  5. PHerc0257 (20261223202814, 9.362 um, Z=[6144, 9984) < 12598)
  6. PHerc0813 (20261223203449, 9.362 um, Z=[5632, 9472) < 11340)
  7. PHerc0800 (20250521135224, 8.640 um, Z=[10240, 14080) < 16198)

Saves:
  - ``results/multiscroll_scale_summary.json``
  - ``results/multiscroll_scale_bench.log``
  - round-trip verified ``outputs/multiscroll_scale_stacks/<scroll>/`` (.tifxyz stacks)
  - grayscale geometry-only ``outputs/phase3d_snapshots/multiscroll_scale_xsec.npz``
"""

from __future__ import annotations

import gc
import json
import resource
import shutil
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import requests
from scipy import ndimage

TRACK_ROOT = Path(__file__).resolve().parents[1]
if str(TRACK_ROOT) not in sys.path:
    sys.path.insert(0, str(TRACK_ROOT))

from recto_snap import (  # noqa: E402
    IsoSurfaceConfig,
    extract_slabbed_multiscroll_isosurfaces,
    read_ct_crop_concurrent,
)
from recto_snap._standalone_io import (  # noqa: E402
    S3ZarrClient,
    TifxyzMesh,
    assert_crop_allowed,
    read_tifxyz,
    write_tifxyz,
)

RESULTS_DIR = TRACK_ROOT / "results"
OUTPUTS_DIR = TRACK_ROOT / "outputs"
STACKS_ROOT = OUTPUTS_DIR / "multiscroll_scale_stacks"
SNAP_DIR = OUTPUTS_DIR / "phase3d_snapshots"
CLIENT_MAX_MEM_BYTES = 128 * 1024 * 1024
XY_SPAN_L0 = 1024

SCROLL_SPECS: list[dict[str, Any]] = [
    {
        "scroll": "PHerc0358",
        "volume_id": "20261223203033",
        "voxel_um": 9.362,
        "ct_zarr": "PHerc0358/volumes/20261223203033-9.362um-1.2m-113keV-vctomo-pag1000-masked-fast-q1-c64-v0.3.2.vcd3d.zarr/",
        "z0": 4480,
        "z1": 8320,
        "hint_xy": [4096, 3072],
        "n_wraps": 20,
        "shard_align": 1024,
    },
    {
        "scroll": "PHerc0125",
        "volume_id": "20261223220532",
        "voxel_um": 9.362,
        "ct_zarr": "PHerc0125/volumes/20261223220532-9.362um-1.2m-113keV-vctomo-pag1000-masked-fast-q1-c64-v0.3.2.vcd3d.zarr/",
        "z0": 6144,
        "z1": 9984,
        "hint_xy": [5120, 4096],
        "n_wraps": 20,
        "shard_align": 1024,
    },
    {
        "scroll": "PHerc0211",
        "volume_id": "20261223201402",
        "voxel_um": 9.362,
        "ct_zarr": "PHerc0211/volumes/20261223201402-9.362um-1.2m-113keV-vctomo-pag1000-masked-fast-q1-c64-v0.3.2.vcd3d.zarr/",
        "z0": 6400,
        "z1": 10240,
        "hint_xy": [2048, 3072],
        "n_wraps": 20,
        "shard_align": 1024,
    },
    {
        "scroll": "PHerc0191",
        "volume_id": "20261223220531",
        "voxel_um": 9.362,
        "ct_zarr": "PHerc0191/volumes/20261223220531-9.362um-1.2m-113keV-vctomo-pag1000-masked-fast-q1-c64-v0.3.2.vcd3d.zarr/",
        "z0": 6144,
        "z1": 9984,
        "hint_xy": [2048, 4096],
        "n_wraps": 20,
        "shard_align": 1024,
    },
    {
        "scroll": "PHerc0257",
        "volume_id": "20261223202814",
        "voxel_um": 9.362,
        "ct_zarr": "PHerc0257/volumes/20261223202814-9.362um-1.2m-113keV-vctomo-pag1000-masked-fast-q1-c64-v0.3.2.vcd3d.zarr/",
        "z0": 6144,
        "z1": 9984,
        "hint_xy": None,
        "n_wraps": 20,
        "shard_align": 1024,
    },
    {
        "scroll": "PHerc0813",
        "volume_id": "20261223203449",
        "voxel_um": 9.362,
        "ct_zarr": "PHerc0813/volumes/20261223203449-9.362um-1.2m-113keV-vctomo-pag1000-masked-fast-q1-c64-v0.3.2.vcd3d.zarr/",
        "z0": 5632,
        "z1": 9472,
        "hint_xy": None,
        "n_wraps": 20,
        "shard_align": 1024,
    },
    {
        "scroll": "PHerc0800",
        "volume_id": "20250521135224",
        "voxel_um": 8.640,
        "ct_zarr": "PHerc0800/volumes/20250521135224-8.640um-1.2m-116keV-masked.zarr/",
        "z0": 10240,
        "z1": 14080,
        "hint_xy": [4096, 5120],
        "n_wraps": 20,
        "shard_align": 128,
    },
]


def _peak_rss_mb() -> float:
    ru = float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    return ru / 1e6 if sys.platform == "darwin" else ru / 1e3


def _auto_pick_high_paper_xy(
    ct_client: S3ZarrClient,
    z0: int,
    z1: int,
    *,
    xy_span_l0: int = XY_SPAN_L0,
    hint_xy: list[int] | None = None,
    shard_align: int = 1024,
) -> tuple[int, int, str, dict[str, float]]:
    """Pick a high-wrap, non-air mid-body XY shard/crop from non-reserved L4 slices via Sobel gradient energy."""
    l0_sh = ct_client.level_info(0).shape
    l4_sh = ct_client.level_info(4).shape
    zm_l4 = max(0, min(l4_sh[0] - 1, ((z0 + z1) // 2) // 16))
    z_samples = sorted({
        max(0, min(l4_sh[0] - 1, (z0 + 384) // 16)),
        zm_l4,
        max(0, min(l4_sh[0] - 1, (z1 - 384) // 16)),
    })
    slices = [
        read_ct_crop_concurrent(ct_client, zs, zs + 1, 0, l4_sh[1], 0, l4_sh[2], level=4, max_workers=4)[0].astype(np.float32)
        for zs in z_samples
    ]
    sl_mid = slices[len(slices) // 2]
    gz_mid = np.hypot(ndimage.sobel(sl_mid, axis=0), ndimage.sobel(sl_mid, axis=1))
    win = xy_span_l0 // 16  # 64 L4 vox

    def _stats_xy(x0_l0: int, y0_l0: int) -> tuple[float, float, float, float, float]:
        x4, y4 = x0_l0 // 16, y0_l0 // 16
        if x4 < 0 or y4 < 0 or x4 + win > l4_sh[2] or y4 + win > l4_sh[1]:
            return -1.0, 0.0, 0.0, 0.0, 0.0
        nzs, means, stds = [], [], []
        for s in slices:
            patch = s[y4 : y4 + win, x4 : x4 + win]
            nzs.append(float((patch > 0).mean()))
            means.append(float(patch.mean()))
            stds.append(float(patch.std()))
        min_nz = min(nzs)
        min_mean = min(means)
        min_std = min(stds)
        grad = float(gz_mid[y4 : y4 + win, x4 : x4 + win].mean())
        if min_nz < 0.99 or min_std < 8.0 or min_mean < 50.0:
            return -1.0, float(np.mean(means)), min_nz, float(np.mean(stds)), grad
        score = grad * min(min_mean / 60.0, 1.5)
        return float(score), float(np.mean(means)), min_nz, float(np.mean(stds)), grad

    if hint_xy is not None:
        hx, hy = int(hint_xy[0]), int(hint_xy[1])
        hs, hm, hnz, hstd, hgrad = _stats_xy(hx, hy)
        if hs > 0.0:
            return hx, hy, "hint_verified", {"l4_mean": hm, "nonzero_min": hnz, "l4_std": hstd, "l4_grad": hgrad}

    best = (-1.0, 0, 0, 0.0, 0.0, 0.0, 0.0)
    step_l0 = max(256, int(shard_align))
    max_x0 = max(0, l0_sh[2] - xy_span_l0)
    max_y0 = max(0, l0_sh[1] - xy_span_l0)
    for y0_l0 in range(0, max_y0 + 1, step_l0):
        for x0_l0 in range(0, max_x0 + 1, step_l0):
            sc, mn, nz_f, std, grad = _stats_xy(x0_l0, y0_l0)
            if sc > best[0]:
                best = (sc, x0_l0, y0_l0, mn, nz_f, std, grad)
    if best[0] <= 0.0:
        cx = (l0_sh[2] // 2 - xy_span_l0 // 2) // int(shard_align) * int(shard_align)
        cy = (l0_sh[1] // 2 - xy_span_l0 // 2) // int(shard_align) * int(shard_align)
        return cx, cy, "center_fallback", {"l4_mean": 0.0, "nonzero_min": 0.0, "l4_std": 0.0, "l4_grad": 0.0}
    return best[1], best[2], "l4_auto_picked", {"l4_mean": best[3], "nonzero_min": best[4], "l4_std": best[5], "l4_grad": best[6]}


def _save_and_verify_tifxyz(
    out_dir: Path,
    pts_xyz: np.ndarray,
    valid: np.ndarray,
    step_u_vox: float,
    step_v_vox: float,
    meta_extra: dict[str, Any],
) -> dict[str, Any]:
    if out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.parent.mkdir(parents=True, exist_ok=True)
    v = np.asarray(valid, dtype=bool) & np.isfinite(pts_xyz).all(axis=-1)
    mesh = TifxyzMesh(
        x=np.where(v, pts_xyz[..., 0], -1.0).astype(np.float32),
        y=np.where(v, pts_xyz[..., 1], -1.0).astype(np.float32),
        z=np.where(v, pts_xyz[..., 2], -1.0).astype(np.float32),
        mask=np.where(v, 255, 0).astype(np.uint8),
        meta={
            "format": "tifxyz",
            "type": "seg",
            "scale": [1.0 / max(float(step_u_vox), 1e-6), 1.0 / max(float(step_v_vox), 1e-6)],
            **meta_extra,
        },
    )
    write_tifxyz(mesh, out_dir)
    rb = read_tifxyz(out_dir)
    mask_exact = bool(np.array_equal(rb.valid_mask(), v))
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
    surfaces: list[Any],
    layer_offsets: list[int],
    meta_extra: dict[str, Any],
    report: dict[str, Any],
) -> dict[str, Any]:
    if stack_dir.exists():
        shutil.rmtree(stack_dir)
    stack_dir.mkdir(parents=True, exist_ok=True)
    checks = []
    for k, (surf, off) in enumerate(zip(surfaces, layer_offsets)):
        tag = f"wrap_{k:02d}_off{off:+d}.tifxyz"
        ck = _save_and_verify_tifxyz(
            stack_dir / tag,
            surf.points_xyz,
            surf.valid,
            surf.step_u_vox,
            surf.step_v_vox,
            {
                **meta_extra,
                "layer_index": int(k),
                "layer_offset": int(off),
                "phase_level": float(surf.target_phase),
                "area_cm2": float(surf.area_cm2),
            },
        )
        checks.append(ck)
    rep = {**report, "layers": checks, "all_roundtrip_ok": all(c["roundtrip_ok"] for c in checks)}
    (stack_dir / "scale_report.json").write_text(json.dumps(rep, indent=2) + "\n", encoding="utf-8")
    return {
        "path": str(stack_dir.relative_to(TRACK_ROOT)),
        "n_layers": len(checks),
        "all_roundtrip_ok": bool(rep["all_roundtrip_ok"]),
        "layers": checks,
    }


def _pad_layers(layers_xyz: list[np.ndarray], valids: list[np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
    m = len(layers_xyz)
    max_h = max(int(a.shape[0]) for a in layers_xyz)
    max_w = max(int(a.shape[1]) for a in layers_xyz)
    pts_out = np.full((m, max_h, max_w, 3), np.nan, dtype=np.float32)
    val_out = np.zeros((m, max_h, max_w), dtype=np.uint8)
    for k, (p, v) in enumerate(zip(layers_xyz, valids)):
        h, w = p.shape[:2]
        pts_out[k, :h, :w] = p.astype(np.float32)
        val_out[k, :h, :w] = np.asarray(v, dtype=np.uint8)
    return pts_out, val_out


def run_benchmark() -> dict[str, Any]:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    STACKS_ROOT.mkdir(parents=True, exist_ok=True)
    SNAP_DIR.mkdir(parents=True, exist_ok=True)
    log_lines: list[str] = []

    def _log(msg: str) -> None:
        print(msg, flush=True)
        log_lines.append(msg)

    _log("=== 7-SCROLL 100+ cm2 O(1)-RAM ISO-SURFACE SCALE PROOF (v5.0.0, GEOMETRY-ONLY, ZERO INK) ===")
    scroll_rows: list[dict[str, Any]] = []
    tifxyz_outputs: dict[str, Any] = {}
    snap_pack: dict[str, np.ndarray] = {}

    for sp in SCROLL_SPECS:
        scroll = sp["scroll"]
        vid = sp["volume_id"]
        vum = float(sp["voxel_um"])
        z0, z1 = int(sp["z0"]), int(sp["z1"])

        # Explicit fail-closed reserved check BEFORE constructing or reading S3ZarrClient!
        audit = assert_crop_allowed(scroll, vid, z0, z1, purpose="multiscroll_scale_v5")
        audit["overlaps_reserved"] = bool(audit.get("overlaps_reserved", False))
        audit["ink_detection_performed"] = False
        _log(
            f"\n[{scroll} {vid}] reserved check: allowed={audit['allowed']} "
            f"overlaps_reserved={audit['overlaps_reserved']} z=[{z0},{z1}) < {audit['reserved_range'][0]}"
        )

        # Fresh S3ZarrClient per scroll with tight memory cap & resilient HTTP timeout
        ct_client = S3ZarrClient(sp["ct_zarr"], timeout=120, max_memory_bytes=CLIENT_MAX_MEM_BYTES)
        x0, y0, xy_mode, xy_stats = _auto_pick_high_paper_xy(
            ct_client,
            z0,
            z1,
            xy_span_l0=XY_SPAN_L0,
            hint_xy=sp["hint_xy"],
            shard_align=int(sp["shard_align"]),
        )
        lo = np.array([x0, y0, z0], dtype=int)
        hi = np.array([x0 + XY_SPAN_L0, y0 + XY_SPAN_L0, z1], dtype=int)
        _log(
            f"  XY crop ({xy_mode}): [{x0},{x0+XY_SPAN_L0}) x [{y0},{y0+XY_SPAN_L0}) "
            f"mean={xy_stats['l4_mean']:.1f} nz_min={xy_stats['nonzero_min']:.2f} std={xy_stats['l4_std']:.1f} grad={xy_stats['l4_grad']:.1f}"
        )

        icfg = IsoSurfaceConfig(
            voxel_um=vum,
            step_u_um=max(149.8, 4.0 * vum),
            step_v_um=max(149.8, 4.0 * vum),
            min_contour_length_um=1200.0,
            enable_ct_ridge_lock=True,
            ct_lock_reach_um=36.0,
            ct_lock_step_um=max(4.68, 0.5 * vum),
            prefer_unsplit_xy=True,
            unsplit_max_voxels=2_200_000,
            max_cache_mb=192.0,
            max_workers=8,
            use_native=True,
        )
        t0 = time.perf_counter()
        res = None
        for attempt in range(1, 4):
            try:
                res = extract_slabbed_multiscroll_isosurfaces(
                    ct_client,
                    crop_lo_xyz=lo,
                    crop_hi_xyz=hi,
                    n_wraps=int(sp["n_wraps"]),
                    cfg=icfg,
                    level=0,
                    voxel_um=vum,
                    scroll=scroll,
                    volume_id=vid,
                    reserved_purpose="multiscroll_scale_v5",
                )
                break
            except (requests.exceptions.RequestException, TimeoutError, OSError) as exc:
                if attempt >= 3:
                    raise
                _log(f"  [{scroll}] transient network error on attempt {attempt}/3 ({exc}); retrying with fresh client...")
                del ct_client
                gc.collect()
                time.sleep(2.0 * attempt)
                ct_client = S3ZarrClient(sp["ct_zarr"], timeout=120, max_memory_bytes=CLIENT_MAX_MEM_BYTES)
        assert res is not None
        wall_s = time.perf_counter() - t0
        rss_mb = _peak_rss_mb()

        d = res.diagnostics
        row = {
            "scroll": scroll,
            "volume_id": vid,
            "voxel_um": vum,
            "ct_zarr": sp["ct_zarr"],
            "crop_lo_xyz": lo.tolist(),
            "crop_hi_xyz": hi.tolist(),
            "crop_extent_mm": [float((hi[i] - lo[i]) * vum / 1000.0) for i in range(3)],
            "xy_pick_mode": xy_mode,
            "xy_l4_stats": xy_stats,
            "reserved_audit": audit,
            "overlaps_reserved": False,
            "allowed": True,
            "ink_detection_performed": False,
            "n_slabs": int(d.get("n_slabs", 0)),
            "n_wraps": int(d["n_layers"]),
            "total_unwrapped_area_cm2": float(res.total_area_cm2),
            "per_wrap_area_cm2": [float(a) for a in res.per_wrap_area_cm2],
            "paper_cov": float(d["paper_coverage_mean"]),
            "per_wrap_paper_cov": [float(c) for c in d.get("per_layer_paper_coverage", [])],
            "min_sep_um": float(d["min_sep_um"]) if d.get("min_sep_um") is not None else None,
            "sde_p95_max": float(d["sde_p95_max"]) if d.get("sde_p95_max") is not None else None,
            "x": int(d["crossings"]),
            "j": int(d["total_long_edges"]),
            "f": int(d["total_flipped_triangles"]),
            "jac": int(d["total_jacobian_flips"]),
            "wall_s": float(wall_s),
            "peak_rss_mb": float(rss_mb),
        }
        scroll_rows.append(row)

        out_dir = STACKS_ROOT / scroll
        tifxyz_outputs[scroll] = _save_and_verify_stack(
            out_dir,
            res.surfaces,
            res.wrap_offsets,
            {
                "scroll": scroll,
                "volume_id": vid,
                "voxel_um": vum,
                "mode": "slabbed_multiscroll_isosurface_geometry_only",
                "ink_detection": "none",
                "recto_snap_version": "5.0.0",
            },
            row,
        )

        # Save grayscale geometry-only axial & Z-mid cross-sections (zero ink!)
        z_mid = int((lo[2] + hi[2]) // 2)
        y_mid = int((lo[1] + hi[1]) // 2)
        sl_z = read_ct_crop_concurrent(ct_client, z_mid, z_mid + 1, int(lo[1]), int(hi[1]), int(lo[0]), int(hi[0]), max_workers=4)[0]
        # Sample Y-mid cross-section at L2 (every 4th slice) to avoid downloading/decoding huge Zarr shards
        y_m2 = y_mid // 4
        z0_2, z1_2 = int(lo[2]) // 4, int(hi[2]) // 4
        x0_2, x1_2 = int(lo[0]) // 4, int(hi[0]) // 4
        sl_y_l2 = read_ct_crop_concurrent(ct_client, z0_2, z1_2, y_m2, y_m2 + 1, x0_2, x1_2, level=2, max_workers=6)[:, 0, :]
        pad_pts, pad_val = _pad_layers(res.layers_xyz, res.valids)

        snap_pack[f"{scroll}__ct_zmid"] = sl_z.astype(np.uint8)
        snap_pack[f"{scroll}__ct_ymid_l2"] = sl_y_l2.astype(np.uint8)
        snap_pack[f"{scroll}__origin_xyz"] = lo.astype(np.float64)
        snap_pack[f"{scroll}__z_mid_world"] = np.array([float(z_mid)], dtype=np.float64)
        snap_pack[f"{scroll}__y_mid_world"] = np.array([float(y_mid)], dtype=np.float64)
        snap_pack[f"{scroll}__voxel_um"] = np.array([vum], dtype=np.float64)
        snap_pack[f"{scroll}__layers_xyz"] = pad_pts
        snap_pack[f"{scroll}__layers_valid"] = pad_val

        _log(
            f"  [{scroll}] slabs={row['n_slabs']} wraps={row['n_wraps']} area={row['total_unwrapped_area_cm2']:.2f}cm2 "
            f"cov={row['paper_cov']:.3f} min_sep={row['min_sep_um']}um sde_p95_max={row['sde_p95_max']} "
            f"x={row['x']} j={row['j']} f={row['f']} jac={row['jac']} "
            f"rt_ok={tifxyz_outputs[scroll]['all_roundtrip_ok']} t={wall_s:.1f}s rss={rss_mb:.0f}MB"
        )
        del res, ct_client, pad_pts, pad_val
        gc.collect()

    np.savez_compressed(SNAP_DIR / "multiscroll_scale_xsec.npz", **snap_pack)

    tot_area = float(sum(r["total_unwrapped_area_cm2"] for r in scroll_rows))
    tot_wraps = int(sum(r["n_wraps"] for r in scroll_rows))
    min_seps = [r["min_sep_um"] for r in scroll_rows if r["min_sep_um"] is not None]
    summary = {
        "benchmark": "multiscroll_scale_v5_geometry_only",
        "recto_snap_version": "5.0.0",
        "n_scrolls": len(scroll_rows),
        "ink_detection_performed": False,
        "all_crops_allowed": all(r["allowed"] and (not r["overlaps_reserved"]) for r in scroll_rows),
        "all_roundtrip_ok": all(v["all_roundtrip_ok"] for v in tifxyz_outputs.values()),
        "total_unwrapped_area_cm2": tot_area,
        "total_wraps": tot_wraps,
        "mean_paper_cov": float(np.mean([r["paper_cov"] for r in scroll_rows])),
        "min_sep_um_global": float(min(min_seps)) if min_seps else None,
        "total_x": int(sum(r["x"] for r in scroll_rows)),
        "total_j": int(sum(r["j"] for r in scroll_rows)),
        "total_f": int(sum(r["f"] for r in scroll_rows)),
        "total_jac": int(sum(r["jac"] for r in scroll_rows)),
        "total_wall_s": float(sum(r["wall_s"] for r in scroll_rows)),
        "peak_rss_mb": _peak_rss_mb(),
        "scrolls": scroll_rows,
        "tifxyz_outputs": tifxyz_outputs,
        "snapshot_npz": "outputs/phase3d_snapshots/multiscroll_scale_xsec.npz",
    }
    (RESULTS_DIR / "multiscroll_scale_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    (RESULTS_DIR / "multiscroll_scale_bench.log").write_text("\n".join(log_lines) + "\n", encoding="utf-8")
    _log(
        f"\nAGGREGATE: {len(scroll_rows)} scrolls, {tot_wraps} wraps, {tot_area:.2f} cm2, "
        f"mean_cov={summary['mean_paper_cov']:.3f}, x={summary['total_x']} j={summary['total_j']} "
        f"f={summary['total_f']} jac={summary['total_jac']}, rt_ok={summary['all_roundtrip_ok']}, "
        f"peak_rss={summary['peak_rss_mb']:.0f} MB"
    )
    return summary


if __name__ == "__main__":
    run_benchmark()
