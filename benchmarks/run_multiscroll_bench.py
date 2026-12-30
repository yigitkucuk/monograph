"""Benchmark 1: Expanded 8-Volume / 7-Scroll (>8.29x Resolution Span) Multi-Scroll Benchmark.

Evaluates 24 non-overlapping real windows (3 per scroll-volume entry, ~96x96 to 136x136
dense vertices — ~10x larger than the initial 35x35 windows) spanning 1.129 um to 9.362 um
(8.29x physical resolution span) across all 7 scrolls with registered VC3D tifxyz meshes:
  1. PHerc1667_1um   (1.129 um, vol 20260323082859, seg w013)
  2. PHerc1667_2um   (2.399 um, vol 20251217075048, seg w013)
  3. PHerc0139_2um   (2.399 um, vol 20260102150214, seg w023)
  4. PHercParis4_2um (2.400 um, vol 20260411134726, seg w053-058)
  5. PHerc0172_8um   (7.910 um, vol 20261206143101, seg w062)
  6. PHerc0800_9um   (8.640 um, vol 20250521135224, seg auto_grown) [non-reserved z]
  7. PHerc1447_9um   (8.640 um, vol 20250521151220, seg w062)       [non-reserved z]
  8. PHerc0211_9um   (9.362 um, vol 20250821151803, seg crop1711)   [non-reserved z]

Compares 4 arms on identical (P, vol, org, eligible_mask, paper_threshold):
  1. raw_tifxyz    : Unmodified S3 tifxyz mesh bilinearly densified
  2. villa_default : ScrollPrize/villa lasagna/offset_ct_snap.py (default PARAMS)
  3. villa_scaled  : villa snap_to_paper + recover with voxel-spacing-scaled PARAMS
  4. recto_snap    : Scale-invariant 2D Lipschitz DP + Fejer-monotone convex projection

Saves representative flattened textures and CT cross-sections to `results/multiscroll_arrays.npz`.
"""

from __future__ import annotations

import json
import sys
import time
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
from shared.tifxyz_utils import fetch_tifxyz_from_s3  # noqa: E402
import offset_ct_snap as ocs  # noqa: E402

from recto_snap import (  # noqa: E402
    SnapConfig,
    evaluate_surface,
    read_ct_crop_concurrent,
    render_surface_texture,
    snap_surface,
)


SCROLL_SPECS: list[dict[str, Any]] = [
    {
        "key": "PHerc1667_1um",
        "scroll": "PHerc1667",
        "volume_id": "20260323082859",
        "voxel_um": 1.129,
        "zarr_path": "PHerc1667/volumes/20260323082859-1.129um-0.2m-59keV-masked.zarr/",
        "tifxyz_path": "PHerc1667/segments/20240304141531-w013_20240304141531_flatboi/mesh/20240304141531-on-20260323082859-1.129um-t2.tifxyz/",
        "dense_step_vox": 2.8,
        "margin_vox": 140,
        "windows": [(252, 480, 3, 3), (252, 483, 3, 3), (252, 486, 3, 3)],
    },
    {
        "key": "PHerc1667_2um",
        "scroll": "PHerc1667",
        "volume_id": "20251217075048",
        "voxel_um": 2.399,
        "zarr_path": "PHerc1667/volumes/20251217075048-2.399um-0.2m-78keV-masked.zarr/",
        "tifxyz_path": "PHerc1667/segments/20240304141531-w013_20240304141531_flatboi/mesh/20240304141531-on-20251217075048-2.399um-t2.tifxyz/",
        "dense_step_vox": 3.5,
        "margin_vox": 72,
        "windows": [(558, 357, 6, 6), (558, 363, 6, 6), (558, 369, 6, 6)],
    },
    {
        "key": "PHerc0139_2um",
        "scroll": "PHerc0139",
        "volume_id": "20260102150214",
        "voxel_um": 2.399,
        "zarr_path": "PHerc0139/volumes/20260102150214-2.399um-0.2m-78keV-masked.zarr/",
        "tifxyz_path": "PHerc0139/segments/20260311000000-w023_202603112281/mesh/20260311000000-on-20260102150214-2.399um.tifxyz/",
        "dense_step_vox": 4.0,
        "margin_vox": 72,
        "windows": [(264, 708, 20, 20), (264, 728, 20, 20), (264, 748, 20, 20)],
    },
    {
        "key": "PHercParis4_2um",
        "scroll": "PHercParis4",
        "volume_id": "20260411134726",
        "voxel_um": 2.400,
        "zarr_path": "PHercParis4/volumes/20260411134726-2.400um-0.2m-78keV-masked.zarr/",
        "tifxyz_path": "PHercParis4/segments/20260623144957-w053-058/mesh/20260623144957-on-20260411134726-2.4um.tifxyz/",
        "dense_step_vox": 4.0,
        "margin_vox": 72,
        "windows": [(1928, 3708, 20, 20), (1928, 3728, 20, 20), (1928, 3748, 20, 20)],
    },
    {
        "key": "PHerc0172_8um",
        "scroll": "PHerc0172",
        "volume_id": "20261206143101",
        "voxel_um": 7.910,
        "zarr_path": "PHerc0172/volumes/20261206143101-7.910um-53keV-vctomo-pag80-masked.zarr/",
        "tifxyz_path": "PHerc0172/segments/20250917143559-w062_20250917143559205_flatboi/mesh/20250917143559-on-20261206143101-7.91um.tifxyz/",
        "dense_step_vox": 2.5,
        "margin_vox": 32,
        "windows": [(122, 504, 16, 16), (122, 520, 16, 16), (122, 536, 16, 16)],
    },
    {
        "key": "PHerc0800_9um",
        "scroll": "PHerc0800",
        "volume_id": "20250521135224",
        "voxel_um": 8.640,
        "zarr_path": "PHerc0800/volumes/20250521135224-8.640um-1.2m-116keV-masked.zarr/",
        "tifxyz_path": "PHerc0800/segments/20251028213516-auto_grown_20251028213516907/mesh/20251028213516-on-20250521135224-8.64um.tifxyz/",
        "dense_step_vox": 2.5,
        "margin_vox": 32,
        "windows": [(42, 36, 16, 16), (58, 36, 16, 16), (74, 36, 16, 16)],
    },
    {
        "key": "PHerc1447_9um",
        "scroll": "PHerc1447",
        "volume_id": "20250521151220",
        "voxel_um": 8.640,
        "zarr_path": "PHerc1447/volumes/20250521151220-8.640um-1.2m-116keV-masked.zarr/",
        "tifxyz_path": "PHerc1447/segments/20260928183145-w062/mesh/20260928183145-on-20250521151220-8.64um.tifxyz/",
        "dense_step_vox": 2.5,
        "margin_vox": 32,
        "windows": [(132, 117, 16, 16), (132, 133, 16, 16), (132, 149, 16, 16)],
    },
    {
        "key": "PHerc0211_9um",
        "scroll": "PHerc0211",
        "volume_id": "20250821151803",
        "voxel_um": 9.362,
        "zarr_path": "PHerc0211/volumes/20250821151803-9.362um-1.2m-113keV-masked.zarr/",
        "tifxyz_path": "PHerc0211/segments/20261028201525-crop1711-lines123-v9/mesh/20261028201525-on-20250821151803-9.362um.tifxyz/",
        "dense_step_vox": 2.5,
        "margin_vox": 32,
        "windows": [(14, 125, 16, 16), (14, 141, 16, 16), (14, 157, 16, 16)],
    },
]


def _villa_scaled_params(voxel_um: float) -> dict[str, Any]:
    """Fair physically scaled version of villa offset_ct_snap.PARAMS."""
    p = dict(ocs.PARAMS)
    s = 2.4 / float(voxel_um)
    p["reach_vox"] = max(12, int(round(60.0 * s)))
    p["anchor_snap_vox"] = max(2.0, 6.0 * s)
    p["follow_tol_vox"] = max(2.0, 6.0 * s)
    p["island_step_vox"] = max(2.0, 6.0 * s)
    p["consensus_tol_vox"] = max(2.0, 6.0 * s)
    p["recover_tol_vox"] = max(3.0, 12.0 * s)
    return p


def _find_valid_window(vm: np.ndarray, r0: int, c0: int, wh: int, ww: int) -> tuple[int, int]:
    """Use requested (r0, c0) if fully valid, else snap to nearest fully valid window."""
    h, w = vm.shape
    r0 = max(0, min(r0, h - wh))
    c0 = max(0, min(c0, w - ww))
    if vm[r0 : r0 + wh, c0 : c0 + ww].all():
        return r0, c0
    for rad in range(1, max(h, w)):
        for dr in range(-rad, rad + 1, 2):
            for dc in range(-rad, rad + 1, 2):
                rr, cc = r0 + dr, c0 + dc
                if 0 <= rr and rr + wh <= h and 0 <= cc and cc + ww <= w and vm[rr : rr + wh, cc : cc + ww].all():
                    return rr, cc
    raise RuntimeError(f"No valid {wh}x{ww} window found near ({r0}, {c0})")


def run_benchmark() -> dict[str, Any]:
    out_dir = TRACK_ROOT / "results"
    out_dir.mkdir(parents=True, exist_ok=True)
    log_lines: list[str] = []

    def _log(msg: str) -> None:
        print(msg, flush=True)
        log_lines.append(msg)

    rows_by_method: dict[str, list[dict[str, Any]]] = {
        "raw_tifxyz": [],
        "villa_default": [],
        "villa_scaled": [],
        "recto_snap": [],
    }
    per_scroll_summary: dict[str, Any] = {}
    reserved_audits: dict[str, Any] = {}
    npz_payload: dict[str, np.ndarray] = {}

    for spec in SCROLL_SPECS:
        key = spec["key"]
        scroll = spec["scroll"]
        vid = spec["volume_id"]
        vum = float(spec["voxel_um"])
        dstep = float(spec["dense_step_vox"])
        margin = int(spec["margin_vox"])
        _log(f"\n=== {key} ({scroll}, {vum:.3f} um, vol={vid}) ===")

        mesh, _ = fetch_tifxyz_from_s3(spec["tifxyz_path"])
        vm = mesh.valid_mask()
        client = S3ZarrClient(spec["zarr_path"])
        shape_zyx = client.level_info(0).shape

        resolved_wins = []
        dense_grids = []
        actual_steps = []
        for idx_w, (r_req, c_req, wh, ww) in enumerate(spec["windows"]):
            rr, cc = _find_valid_window(vm, r_req, c_req, wh, ww)
            win = mesh.coords_xyz()[rr : rr + wh, cc : cc + ww]
            p_dense = ocs.dense_grid(win, ocs.grid_step(win), dstep)
            actual_steps.append(float(ocs.grid_step(p_dense)))
            resolved_wins.append((idx_w, rr, cc, wh, ww))
            dense_grids.append(p_dense)

        all_pts = np.concatenate([g.reshape(-1, 3) for g in dense_grids], axis=0)
        lo = np.maximum(0, np.floor(all_pts.min(axis=0) - margin).astype(int))
        hi = np.minimum(
            np.array(shape_zyx[::-1], dtype=int),
            np.ceil(all_pts.max(axis=0) + margin).astype(int),
        )

        # Strict reserved-region verification on eligible Grand Prize scrolls
        res_range = get_reserved_z_range(scroll, vid)
        if res_range is not None:
            audit = assert_crop_allowed(scroll, vid, int(lo[2]), int(hi[2]), purpose="benchmark_nonreserved")
            reserved_audits[key] = audit
            _log(f"  Reserved-region check PASSED: z=[{lo[2]}, {hi[2]}) disjoint from {res_range}")
        else:
            reserved_audits[key] = {"eligible_scroll": False, "z0": int(lo[2]), "z1": int(hi[2])}

        t_load = time.time()
        vol = read_ct_crop_concurrent(client, int(lo[2]), int(hi[2]), int(lo[1]), int(hi[1]), int(lo[0]), int(hi[0]))
        _log(f"  Loaded CT crop shape={vol.shape} ({vol.nbytes/1e6:.1f} MB) origin_xyz={lo.tolist()} in {time.time()-t_load:.2f}s")

        p_def = dict(ocs.PARAMS)
        p_sc = _villa_scaled_params(vum)
        cfg = SnapConfig(voxel_um=vum)

        scroll_rows: dict[str, list[dict[str, Any]]] = {k: [] for k in rows_by_method}

        for (idx_w, rr, cc, wh, ww), p_dense, act_step in zip(resolved_wins, dense_grids, actual_steps):
            wid = f"{key}_w{idx_w}"

            # 1. villa_default
            t0 = time.perf_counter()
            s_vd = ocs.snap_to_paper(p_dense, vol, lo.astype(float), p_def)
            q_vd, st_vd, _, _ = ocs.recover(s_vd, s_vd.snapped, s_vd.state, s_vd.shift, p_def)
            t_vd = time.perf_counter() - t0

            # 2. villa_scaled
            t0 = time.perf_counter()
            s_vs = ocs.snap_to_paper(p_dense, vol, lo.astype(float), p_sc)
            q_vs, st_vs, _, _ = ocs.recover(s_vs, s_vs.snapped, s_vs.state, s_vs.shift, p_sc)
            t_vs = time.perf_counter() - t0

            # 3. recto_snap (ours)
            t0 = time.perf_counter()
            rs = snap_surface(p_dense, vol, lo.astype(float), cfg)
            t_rs = time.perf_counter() - t0

            elig = s_vs.inside.copy()
            thr = float(s_vs.threshold)
            nref = rs.normals

            arms = [
                ("raw_tifxyz", p_dense, elig, 0.0),
                ("villa_default", q_vd, (st_vd > 0) & elig, t_vd),
                ("villa_scaled", q_vs, (st_vs > 0) & elig, t_vs),
                ("recto_snap", rs.points_snapped, rs.valid & elig, t_rs),
            ]
            for name, pts_out, val_out, secs in arms:
                m = evaluate_surface(
                    pts_out,
                    p_dense,
                    val_out,
                    elig,
                    nref,
                    vol,
                    lo.astype(float),
                    voxel_um=vum,
                    nominal_step_vox=act_step,
                    paper_threshold=thr,
                    edge_jump_factor=2.0,
                )
                row = {
                    "window_id": wid,
                    "scroll_key": key,
                    "scroll": scroll,
                    "volume_id": vid,
                    "voxel_um": vum,
                    "method": name,
                    "window_rc_hw": [rr, cc, wh, ww],
                    "dense_hw": [int(p_dense.shape[0]), int(p_dense.shape[1])],
                    "actual_step_vox": float(act_step),
                    "runtime_s": float(secs),
                    **m,
                }
                if name == "recto_snap":
                    row["max_lipschitz_violation_vox"] = float(rs.diagnostics["max_lipschitz_violation_vox"])
                    row["backend"] = rs.diagnostics.get("backend", "unknown")
                rows_by_method[name].append(row)
                scroll_rows[name].append(row)

            # Save representative window 0 arrays for docs-visuals
            if idx_w == 0:
                npz_payload[f"{key}__tex_raw"] = render_surface_texture(p_dense, elig, vol, lo.astype(float)).astype(np.float32)
                npz_payload[f"{key}__tex_villa_scaled"] = render_surface_texture(q_vs, (st_vs > 0) & elig, vol, lo.astype(float)).astype(np.float32)
                npz_payload[f"{key}__tex_recto_snap"] = render_surface_texture(rs.points_snapped, rs.valid & elig, vol, lo.astype(float)).astype(np.float32)
                npz_payload[f"{key}__shift_recto_snap"] = np.where(rs.valid & elig, rs.shift_vox, np.nan).astype(np.float32)
                npz_payload[f"{key}__voxel_um"] = np.array([vum], dtype=np.float32)
                npz_payload[f"{key}__paper_threshold"] = np.array([thr], dtype=np.float32)
                # Central XY CT slice + projected curve traces
                z_mid = int(np.clip(round(float(np.median(p_dense[..., 2])) - lo[2]), 0, vol.shape[0] - 1))
                npz_payload[f"{key}__xy_slice"] = vol[z_mid].astype(np.uint8)
                # Normal cross-section slice along middle row
                rmid = p_dense.shape[0] // 2
                npz_payload[f"{key}__row_raw_rel"] = (p_dense[rmid] - lo).astype(np.float32)
                npz_payload[f"{key}__row_vs_rel"] = (q_vs[rmid] - lo).astype(np.float32)
                npz_payload[f"{key}__row_vs_valid"] = ((st_vs[rmid] > 0) & elig[rmid]).astype(np.uint8)
                npz_payload[f"{key}__row_rs_rel"] = (rs.points_snapped[rmid] - lo).astype(np.float32)
                npz_payload[f"{key}__row_rs_valid"] = (rs.valid[rmid] & elig[rmid]).astype(np.uint8)

            r_raw = scroll_rows["raw_tifxyz"][-1]
            r_vs = scroll_rows["villa_scaled"][-1]
            r_rs = scroll_rows["recto_snap"][-1]
            _log(
                f"  [{wid}] {p_dense.shape[0]}x{p_dense.shape[1]} (step={act_step:.2f}v) | "
                f"RAW cov={r_raw['full_domain_paper_coverage']:.3f} | "
                f"VILLA_SC deliv={r_vs['delivery_rate']:.3f} cov={r_vs['full_domain_paper_coverage']:.3f} jumps={r_vs['long_edges']} ({r_vs['long_edge_rate']:.4f}) sde95={r_vs['sde_auto_p95']:.2f} | "
                f"RECTO deliv={r_rs['delivery_rate']:.3f} cov={r_rs['full_domain_paper_coverage']:.3f} jumps={r_rs['long_edges']} ({r_rs['long_edge_rate']:.4f}) sde95={r_rs['sde_auto_p95']:.2f} ({r_rs['runtime_s']:.2f}s)"
            )

        per_scroll_summary[key] = {
            "scroll": scroll,
            "voxel_um": vum,
            "volume_id": vid,
            "windows": len(resolved_wins),
            "dense_hw_sample": [int(dense_grids[0].shape[0]), int(dense_grids[0].shape[1])],
            "reserved_audit": reserved_audits[key],
        }
        for name, rlist in scroll_rows.items():
            per_scroll_summary[key][name] = {
                "delivery_rate_mean": float(np.mean([r["delivery_rate"] for r in rlist])),
                "ct_mean_mean": float(np.mean([r["ct_mean"] for r in rlist])),
                "full_domain_paper_coverage_mean": float(np.mean([r["full_domain_paper_coverage"] for r in rlist])),
                "full_domain_ridge_coverage_mean": float(np.mean([r["full_domain_ridge_coverage"] for r in rlist])),
                "long_edges_total": int(sum(r["long_edges"] for r in rlist)),
                "long_edge_rate_mean": float(np.mean([r["long_edge_rate"] for r in rlist])),
                "edge_max_um_mean": float(np.mean([r["edge_max_um"] for r in rlist])),
                "sde_auto_p95_mean": float(np.mean([r["sde_auto_p95"] for r in rlist])),
                "flipped_triangles_total": int(sum(r["flipped_triangles"] for r in rlist)),
                "fiber_coherence_mean": float(np.mean([r["fiber_coherence_mean"] for r in rlist])),
                "runtime_s_mean": float(np.mean([r["runtime_s"] for r in rlist])),
            }

    # Global aggregate across all 8 volume pairs / 7 distinct scrolls / 24 windows
    aggregate: dict[str, Any] = {}
    for name, rlist in rows_by_method.items():
        aggregate[name] = {
            "n_windows": len(rlist),
            "n_volume_pairs": len({r["scroll_key"] for r in rlist}),
            "n_scrolls": len({r["scroll"] for r in rlist}),
            "delivery_rate_mean": float(np.mean([r["delivery_rate"] for r in rlist])),
            "ct_mean_mean": float(np.mean([r["ct_mean"] for r in rlist])),
            "full_domain_paper_coverage_mean": float(np.mean([r["full_domain_paper_coverage"] for r in rlist])),
            "full_domain_ridge_coverage_mean": float(np.mean([r["full_domain_ridge_coverage"] for r in rlist])),
            "long_edges_total": int(sum(r["long_edges"] for r in rlist)),
            "long_edge_rate_mean": float(np.mean([r["long_edge_rate"] for r in rlist])),
            "edge_max_um_mean": float(np.mean([r["edge_max_um"] for r in rlist])),
            "sde_auto_p95_mean": float(np.mean([r["sde_auto_p95"] for r in rlist])),
            "flipped_triangles_total": int(sum(r["flipped_triangles"] for r in rlist)),
            "fiber_coherence_mean": float(np.mean([r["fiber_coherence_mean"] for r in rlist])),
            "runtime_s_mean": float(np.mean([r["runtime_s"] for r in rlist])),
        }
        (out_dir / f"multiscroll_{name}.json").write_text(json.dumps(rlist, indent=2) + "\n", encoding="utf-8")

    # Save compact .npz (skip giant xy_slice if > 1024px side by downsampling 2x max)
    compact_npz: dict[str, np.ndarray] = {}
    for k, arr in npz_payload.items():
        if k.endswith("__xy_slice") and max(arr.shape) > 768:
            step = int(np.ceil(max(arr.shape) / 768))
            compact_npz[k] = arr[::step, ::step]
        else:
            compact_npz[k] = arr
    np.savez_compressed(out_dir / "multiscroll_arrays.npz", **compact_npz)

    vums = [float(s["voxel_um"]) for s in SCROLL_SPECS]
    summary = {
        "benchmark": "multiscroll_ct_ridge_snapping_expanded",
        "n_volume_pairs": len(SCROLL_SPECS),
        "n_scrolls": len({s["scroll"] for s in SCROLL_SPECS}),
        "n_windows": len(rows_by_method["recto_snap"]),
        "voxel_um_min": min(vums),
        "voxel_um_max": max(vums),
        "resolution_span_ratio": max(vums) / min(vums),
        "scroll_keys": [s["key"] for s in SCROLL_SPECS],
        "scrolls": sorted({s["scroll"] for s in SCROLL_SPECS}),
        "reserved_audits": reserved_audits,
        "aggregate": aggregate,
        "per_scroll": per_scroll_summary,
    }
    (out_dir / "multiscroll_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    _log(
        f"\n=== AGGREGATE ACROSS {summary['n_scrolls']} SCROLLS / {summary['n_volume_pairs']} VOLUMES / "
        f"{summary['n_windows']} WINDOWS ({summary['resolution_span_ratio']:.2f}x span: {min(vums):.3f}-{max(vums):.3f} um) ==="
    )
    for name in ("raw_tifxyz", "villa_default", "villa_scaled", "recto_snap"):
        a = aggregate[name]
        _log(
            f"  {name:14s}: deliv={a['delivery_rate_mean']:.4f} paper_cov={a['full_domain_paper_coverage_mean']:.4f} "
            f"ridge_cov={a['full_domain_ridge_coverage_mean']:.4f} CT={a['ct_mean_mean']:.1f} "
            f"jumps={a['long_edges_total']:6d} ({a['long_edge_rate_mean']:.4f}) emax={a['edge_max_um_mean']:.1f}um "
            f"sde95={a['sde_auto_p95_mean']:.2f} flips={a['flipped_triangles_total']} coh={a['fiber_coherence_mean']:.3f} "
            f"t={a['runtime_s_mean']:.2f}s"
        )
    (out_dir / "multiscroll_bench.log").write_text("\n".join(log_lines) + "\n", encoding="utf-8")
    return summary


if __name__ == "__main__":
    run_benchmark()
