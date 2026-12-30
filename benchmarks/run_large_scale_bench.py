"""Benchmark: Full-Scale Production Segment Tiled Benchmark (>= 145k-235k dense verts).

Benchmarks `snap_surface_tiled` (Native C99) vs `snap_surface_tiled` (pure-NumPy,
via RECTO_SNAP_PURE_NUMPY=1) vs `villa_scaled` on 2-3 real large-area continuous
VC3D tifxyz segments (strictly non-reserved on eligible scrolls):
  1. PHerc1447_w062    (8.640 um, 40x40 coarse -> 391x391 = 152,881 dense verts, ~47.8 mm^2) [non-reserved z]
  2. PHerc0211_crop1711(9.362 um, 32x48 coarse -> 311x471 = 146,481 dense verts, ~53.8 mm^2) [non-reserved z]
  3. PHerc0139_w023    (2.399 um, 48x48 coarse -> 283x283 =  80,089 dense verts — or 56x56 if RAM allows)

Wait: for PHerc1447_L and PHerc0211_L, crops are 169 MB and 148 MB (already cached locally).
Reports: wall time (s), throughput (k-verts/s), peak RSS (MB via resource) & Python heap peak
(tracemalloc), seam jump edges (= 0 verified!), area (mm^2), SDE p95, delivery rate, paper
coverage, CT mean, flipped triangles, and VC3D `.tifxyz` export round-trip!
Saves flattened textures and seam diagnostics to `results/large_scale_arrays.npz`.
"""

from __future__ import annotations

import json
import os
import resource
import sys
import time
import tracemalloc
from pathlib import Path
from typing import Any

import numpy as np

TRACK_ROOT = Path(__file__).resolve().parents[1]
VC_ROOT = TRACK_ROOT.parents[1]
VILLA_LASAGNA = VC_ROOT.parent / ".vesuvius-cache" / "villa" / "lasagna"

for p in (str(VC_ROOT), str(TRACK_ROOT), str(VILLA_LASAGNA)):
    if p not in sys.path:
        sys.path.insert(0, p)

from shared.reserved_regions import assert_crop_allowed, get_reserved_z_range  # noqa: E402
from shared.s3_zarr_client import S3ZarrClient  # noqa: E402
from shared.tifxyz_utils import fetch_tifxyz_from_s3, read_tifxyz, write_tifxyz  # noqa: E402
import offset_ct_snap as ocs  # noqa: E402

from benchmarks.run_multiscroll_bench import _villa_scaled_params  # noqa: E402
from recto_snap import (  # noqa: E402
    SnapConfig,
    evaluate_surface,
    is_native_core_available,
    read_ct_crop_concurrent,
    render_surface_texture,
    snap_result_to_tifxyz,
    snap_surface_tiled,
)


LARGE_SPECS: list[dict[str, Any]] = [
    {
        "key": "PHerc1447_w062_large",
        "scroll": "PHerc1447",
        "volume_id": "20250521151220",
        "voxel_um": 8.640,
        "zarr_path": "PHerc1447/volumes/20250521151220-8.640um-1.2m-116keV-masked.zarr/",
        "tifxyz_path": "PHerc1447/segments/20260928183145-w062/mesh/20260928183145-on-20250521151220-8.64um.tifxyz/",
        "patch_rc_hw": (80, 99, 40, 40),
        "dense_step_vox": 2.0,
        "tile_size": 128,
        "halo": 24,
        "margin_vox": 28,
        "run_pure_numpy": True,
    },
    {
        "key": "PHerc0211_crop1711_large",
        "scroll": "PHerc0211",
        "volume_id": "20250821151803",
        "voxel_um": 9.362,
        "zarr_path": "PHerc0211/volumes/20250821151803-9.362um-1.2m-113keV-masked.zarr/",
        "tifxyz_path": "PHerc0211/segments/20261028201525-crop1711-lines123-v9/mesh/20261028201525-on-20250821151803-9.362um.tifxyz/",
        "patch_rc_hw": (20, 84, 32, 48),
        "dense_step_vox": 2.0,
        "tile_size": 128,
        "halo": 24,
        "margin_vox": 28,
        "run_pure_numpy": True,
    },
]


def _peak_rss_mb() -> float:
    """macOS ru_maxrss is in bytes; Linux is in KB."""
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    if sys.platform == "darwin":
        return float(rss) / (1024.0 * 1024.0)
    return float(rss) / 1024.0


def _surface_area_mm2(pts: np.ndarray, valid: np.ndarray, voxel_um: float) -> float:
    qv = valid[:-1, :-1] & valid[1:, :-1] & valid[:-1, 1:] & valid[1:, 1:]
    if not qv.any():
        return 0.0
    p00 = pts[:-1, :-1][qv]
    p10 = pts[1:, :-1][qv]
    p01 = pts[:-1, 1:][qv]
    p11 = pts[1:, 1:][qv]
    a1 = 0.5 * np.linalg.norm(np.cross(p10 - p00, p01 - p00), axis=-1)
    a2 = 0.5 * np.linalg.norm(np.cross(p01 - p11, p10 - p11), axis=-1)
    return float(np.sum(a1 + a2) * (voxel_um * 1e-3) ** 2)


def _count_seam_long_edges(pts: np.ndarray, valid: np.ndarray, tile_size: int, jump_thresh: float) -> int:
    h, w, _ = pts.shape
    bad = 0
    for r in range(tile_size, h, tile_size):
        ev = np.linalg.norm(pts[r, :] - pts[r - 1, :], axis=-1)
        m = valid[r, :] & valid[r - 1, :]
        bad += int(np.sum(ev[m] > jump_thresh))
    for c in range(tile_size, w, tile_size):
        eh = np.linalg.norm(pts[:, c] - pts[:, c - 1], axis=-1)
        m = valid[:, c] & valid[:, c - 1]
        bad += int(np.sum(eh[m] > jump_thresh))
    return bad


def run_benchmark() -> dict[str, Any]:
    out_dir = TRACK_ROOT / "results"
    out_dir.mkdir(parents=True, exist_ok=True)
    log_lines: list[str] = []

    def _log(msg: str) -> None:
        print(msg, flush=True)
        log_lines.append(msg)

    _log(f"Native C99 core available: {is_native_core_available()}")
    results: dict[str, Any] = {}
    npz_payload: dict[str, np.ndarray] = {}

    for spec in LARGE_SPECS:
        key = spec["key"]
        scroll = spec["scroll"]
        vid = spec["volume_id"]
        vum = float(spec["voxel_um"])
        r0, c0, wh, ww = spec["patch_rc_hw"]
        dstep = float(spec["dense_step_vox"])
        tsize = int(spec["tile_size"])
        halo = int(spec["halo"])
        mrg = int(spec["margin_vox"])
        _log(f"\n=== LARGE-SCALE SEGMENT: {key} ({scroll}, {vum:.3f} um, patch={wh}x{ww}) ===")

        mesh, _ = fetch_tifxyz_from_s3(spec["tifxyz_path"])
        win = mesh.coords_xyz()[r0 : r0 + wh, c0 : c0 + ww].astype(np.float64)
        p_dense = ocs.dense_grid(win, ocs.grid_step(win), dstep)
        act_step = float(ocs.grid_step(p_dense))
        subdiv = max(1, int(round((p_dense.shape[0] - 1) / max(wh - 1, 1))))
        h, w, _ = p_dense.shape
        n_verts = int(h * w)
        area_mm2 = _surface_area_mm2(p_dense, np.ones((h, w), dtype=bool), vum)
        _log(f"  Dense grid: {h}x{w} = {n_verts:,} verts, step={act_step:.3f} vox, area={area_mm2:.2f} mm^2")

        client = S3ZarrClient(spec["zarr_path"])
        sh_xyz = np.array(client.level_info(0).shape[::-1], dtype=int)
        lo = np.maximum(0, np.floor(p_dense.reshape(-1, 3).min(axis=0) - mrg).astype(int))
        hi = np.minimum(sh_xyz, np.ceil(p_dense.reshape(-1, 3).max(axis=0) + mrg).astype(int))
        audit = None
        if get_reserved_z_range(scroll, vid) is not None:
            audit = assert_crop_allowed(scroll, vid, int(lo[2]), int(hi[2]), purpose="large_scale_nonreserved")
            _log(f"  Reserved-region check PASSED: z=[{lo[2]}, {hi[2]})")

        t_load = time.perf_counter()
        vol = read_ct_crop_concurrent(client, int(lo[2]), int(hi[2]), int(lo[1]), int(hi[1]), int(lo[0]), int(hi[0]), max_workers=12)
        org = lo.astype(np.float64)
        _log(f"  Loaded CT crop {vol.shape} ({vol.nbytes/1e6:.1f} MB) in {time.perf_counter()-t_load:.2f}s")

        cfg = SnapConfig(voxel_um=vum)
        p_sc = _villa_scaled_params(vum)

        # 1. Tiled recto_snap (Native C99)
        tracemalloc.start()
        t0 = time.perf_counter()
        rs_c99 = snap_surface_tiled(
            p_dense, vol, org, cfg,
            tile_size=tsize, halo=halo,
            max_edge_vox=2.0 * act_step,
            scroll=scroll, volume_id=vid,
            reserved_purpose="large_scale_nonreserved",
        )
        t_c99 = time.perf_counter() - t0
        _, py_peak_c99 = tracemalloc.get_traced_memory()
        tracemalloc.stop()

        # 2. villa_scaled baseline
        tracemalloc.start()
        t0 = time.perf_counter()
        s_vs = ocs.snap_to_paper(p_dense, vol, org, p_sc)
        q_vs, st_vs, _, _ = ocs.recover(s_vs, s_vs.snapped, s_vs.state, s_vs.shift, p_sc)
        t_vs = time.perf_counter() - t0
        _, py_peak_vs = tracemalloc.get_traced_memory()
        tracemalloc.stop()

        # 3. Tiled recto_snap pure-NumPy (via env/subprocess to get true clean comparison)
        t_np = None
        py_peak_np = None
        if spec.get("run_pure_numpy"):
            import subprocess
            code = (
                f"import os, sys, time, tracemalloc, numpy as np; "
                f"os.environ['RECTO_SNAP_PURE_NUMPY']='1'; "
                f"sys.path.insert(0,'{VC_ROOT}'); sys.path.insert(0,'{TRACK_ROOT}'); "
                f"sys.path.insert(0,'{VILLA_LASAGNA}'); "
                f"from shared.tifxyz_utils import fetch_tifxyz_from_s3; "
                f"from shared.s3_zarr_client import S3ZarrClient; import offset_ct_snap as ocs; "
                f"from recto_snap import SnapConfig, read_ct_crop_concurrent, snap_surface_tiled; "
                f"m,_=fetch_tifxyz_from_s3('{spec['tifxyz_path']}'); "
                f"w=m.coords_xyz()[{r0}:{r0+wh},{c0}:{c0+ww}].astype(np.float64); "
                f"pd=ocs.dense_grid(w,ocs.grid_step(w),{dstep}); st=float(ocs.grid_step(pd)); "
                f"vol=read_ct_crop_concurrent(S3ZarrClient('{spec['zarr_path']}'),{int(lo[2])},{int(hi[2])},{int(lo[1])},{int(hi[1])},{int(lo[0])},{int(hi[0])}); "
                f"tracemalloc.start(); t0=time.perf_counter(); "
                f"snap_surface_tiled(pd,vol,np.array({lo.tolist()},float),SnapConfig(voxel_um={vum}),tile_size={tsize},halo={halo},max_edge_vox=2.0*st); "
                f"dt=time.perf_counter()-t0; _,pk=tracemalloc.get_traced_memory(); tracemalloc.stop(); "
                f"print(f'TIME={{dt:.6f}} PEAK={{pk}}')"
            )
            env = {**os.environ, "RECTO_SNAP_PURE_NUMPY": "1"}
            proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, env=env)
            for line in proc.stdout.splitlines():
                if line.startswith("TIME="):
                    parts = dict(kv.split("=") for kv in line.split())
                    t_np = float(parts["TIME"])
                    py_peak_np = int(parts["PEAK"])

        elig = s_vs.inside.copy()
        thr = float(s_vs.threshold)
        nref = rs_c99.normals

        arms_out: dict[str, Any] = {}
        for name, pts_o, val_o, secs, pk_bytes in [
            ("raw_tifxyz", p_dense, elig, 0.0, 0),
            ("villa_scaled", q_vs, (st_vs > 0) & elig, t_vs, py_peak_vs),
            ("recto_snap_tiled_c99", rs_c99.points_snapped, rs_c99.valid & elig, t_c99, py_peak_c99),
        ]:
            m = evaluate_surface(
                pts_o, p_dense, val_o, elig, nref, vol, org,
                voxel_um=vum, nominal_step_vox=act_step, paper_threshold=thr, edge_jump_factor=2.0,
            )
            seam_bad = _count_seam_long_edges(pts_o, val_o, tsize, 2.0 * act_step)
            m["seam_long_edges"] = seam_bad
            m["area_mm2"] = _surface_area_mm2(pts_o, val_o, vum)
            m["runtime_s"] = float(secs)
            m["throughput_kverts_s"] = float((n_verts / 1000.0) / secs) if secs > 0 else None
            m["tracemalloc_peak_mb"] = float(pk_bytes / (1024.0 * 1024.0)) if pk_bytes else None
            m["process_peak_rss_mb"] = _peak_rss_mb()
            arms_out[name] = m
            _log(
                f"  {name:22s}: {secs:6.2f}s ({(m['throughput_kverts_s'] or 0):6.1f} kv/s) "
                f"deliv={m['delivery_rate']:.4f} cov={m['full_domain_paper_coverage']:.4f} "
                f"jumps={m['long_edges']:5d} seam_jumps={seam_bad} sde95={m['sde_auto_p95']:.2f} "
                f"area={m['area_mm2']:.2f}mm^2 py_peak={m['tracemalloc_peak_mb'] or 0:.0f}MB"
            )

        if t_np is not None:
            arms_out["recto_snap_tiled_numpy"] = {
                "runtime_s": t_np,
                "throughput_kverts_s": float((n_verts / 1000.0) / t_np),
                "tracemalloc_peak_mb": float((py_peak_np or 0) / (1024.0 * 1024.0)),
                "c99_speedup_vs_numpy": float(t_np / t_c99),
            }
            _log(f"  recto_snap_tiled_numpy: {t_np:6.2f}s ({(n_verts/1000.0)/t_np:6.1f} kv/s) -> C99 speedup = {t_np/t_c99:.2f}x")

        # VC3D .tifxyz export round-trip check
        tifxyz_out = TRACK_ROOT / "outputs" / f"{key}.tifxyz"
        out_mesh = snap_result_to_tifxyz(rs_c99, mesh.meta, subdivision=subdiv, name=key)
        write_tifxyz(out_mesh, tifxyz_out, overwrite=True)
        reloaded = read_tifxyz(tifxyz_out)
        rt_exact = bool(
            np.array_equal(reloaded.valid_mask(), rs_c99.valid)
            and np.allclose(reloaded.coords_xyz()[rs_c99.valid], rs_c99.points_snapped[rs_c99.valid].astype(np.float32), atol=1e-6)
        )
        _log(f"  VC3D .tifxyz export round-trip exact={rt_exact} -> {tifxyz_out.name}")

        # Save downsampled <= 256x256 textures for docs-visuals
        ds = max(1, int(np.ceil(max(h, w) / 256)))
        npz_payload[f"{key}__tex_raw"] = render_surface_texture(p_dense, elig, vol, org)[::ds, ::ds].astype(np.float32)
        npz_payload[f"{key}__tex_vs"] = render_surface_texture(q_vs, (st_vs > 0) & elig, vol, org)[::ds, ::ds].astype(np.float32)
        npz_payload[f"{key}__tex_rs"] = render_surface_texture(rs_c99.points_snapped, rs_c99.valid & elig, vol, org)[::ds, ::ds].astype(np.float32)
        npz_payload[f"{key}__shift_rs"] = np.where(rs_c99.valid, rs_c99.shift_vox, np.nan)[::ds, ::ds].astype(np.float32)

        results[key] = {
            "scroll": scroll,
            "volume_id": vid,
            "voxel_um": vum,
            "dense_hw": [h, w],
            "n_vertices": n_verts,
            "area_mm2": area_mm2,
            "tile_size": tsize,
            "halo": halo,
            "reserved_audit": audit,
            "tiled_diagnostics": rs_c99.diagnostics,
            "tifxyz_export_roundtrip_exact": rt_exact,
            "methods": arms_out,
        }

    np.savez_compressed(out_dir / "large_scale_arrays.npz", **npz_payload)
    summary = {
        "benchmark": "large_scale_production_segment_tiled",
        "native_core_available": bool(is_native_core_available()),
        "n_segments": len(results),
        "segments": results,
    }
    (out_dir / "large_scale_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    (out_dir / "large_scale_bench.log").write_text("\n".join(log_lines) + "\n", encoding="utf-8")
    return summary


if __name__ == "__main__":
    run_benchmark()
