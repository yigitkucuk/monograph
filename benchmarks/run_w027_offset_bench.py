"""Benchmark 2: Official ScrollPrize/villa PHerc0139 w027 Offset-Snapping Fixture.

Directly compares ScrollPrize/villa `lasagna/offset_ct_snap.py` (default & full modes)
against `recto_snap.snap_offset_surface_guided` AND `recto_snap.villa_adapter.snap_offset_villa_compat`
(atomic staging, `snap_report.json`, `snap_state.tif`, `mesh_integrity`, `ct_material_guard`,
and inverted-sign Gap-Vote Winding Safety Gate refusal) on the exact public fixture
`pherc0139_lot4_23_w027` (PHerc0139 vol 20260102150214, 2.399 um/vox) and exact `REAL_ROI`.
"""

from __future__ import annotations

import json
import shutil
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

from shared.s3_zarr_client import S3ZarrClient  # noqa: E402
from shared.tifxyz_utils import TifxyzMesh, read_tifxyz, write_tifxyz  # noqa: E402
import offset_ct_snap as ocs  # noqa: E402

from recto_snap import (  # noqa: E402
    SnapConfig,
    compute_smooth_normals,
    evaluate_surface,
    read_ct_crop_concurrent,
    snap_offset_surface_guided,
)
from recto_snap.villa_adapter import snap_offset_villa_compat  # noqa: E402

FIXTURE_DIR = VILLA_LASAGNA / "tests" / "data" / "offset_ct_snap" / "pherc0139_lot4_23_w027"
REAL_ROI = np.array(
    [[12025.289, 15121.054, 15915.914], [12531.616, 15587.340, 16474.970]],
    dtype=np.float64,
)
VOXEL_UM = 2.399
ZARR_PATH = "PHerc0139/volumes/20260102150214-2.399um-0.2m-78keV-masked.zarr/"


def run_benchmark() -> dict[str, Any]:
    out_dir = TRACK_ROOT / "results"
    out_dir.mkdir(parents=True, exist_ok=True)

    start_m = read_tifxyz(FIXTURE_DIR / "start.tifxyz")
    fit_m = read_tifxyz(FIXTURE_DIR / "fit.tifxyz")
    start_xyz = start_m.coords_xyz()
    fit_xyz = fit_m.coords_xyz()

    lo = np.floor(REAL_ROI[0] / 128).astype(int) * 128
    hi = (np.floor(REAL_ROI[1] / 128).astype(int) + 1) * 128
    client = S3ZarrClient(ZARR_PATH)
    vol = read_ct_crop_concurrent(client, int(lo[2]), int(hi[2]), int(lo[1]), int(hi[1]), int(lo[0]), int(hi[0]))
    org = lo.astype(np.float64)

    t0 = time.perf_counter()
    r_vd = ocs.snap_offset_surface(
        start_xyz, fit_xyz, vol, org, 1.0, roi_bounds_xyz=REAL_ROI, smooth_within_paper=False
    )
    t_vd = time.perf_counter() - t0

    t0 = time.perf_counter()
    r_vf = ocs.snap_offset_surface(
        start_xyz,
        fit_xyz,
        vol,
        org,
        1.0,
        roi_bounds_xyz=REAL_ROI,
        smooth_within_paper=True,
        repair_start_pockets=True,
        allow_march_fallback=True,
    )
    t_vf = time.perf_counter() - t0

    cfg = SnapConfig(voxel_um=VOXEL_UM)
    t0 = time.perf_counter()
    r_rs = snap_offset_surface_guided(
        start_xyz,
        fit_xyz,
        vol,
        org,
        1.0,
        cfg,
        dense_step_vox=4.0,
        roi_bounds_xyz=REAL_ROI,
        max_edge_vox=8.0,
    )
    t_rs = time.perf_counter() - t0

    dom = r_vd["domain"]
    p0 = ocs.dense_grid(start_xyz, ocs.grid_step(start_xyz), 4)
    p1 = ocs.dense_grid(fit_xyz, ocs.grid_step(start_xyz), 4)
    n0 = compute_smooth_normals(p0, np.ones(p0.shape[:2], dtype=bool), sigma_cells=3.0)
    n1 = compute_smooth_normals(p1, np.ones(p1.shape[:2], dtype=bool), sigma_cells=2.0)
    thr = float(r_vd["paper_threshold"])

    log_lines = []

    def _log(msg: str) -> None:
        print(msg, flush=True)
        log_lines.append(msg)

    metrics: dict[str, Any] = {}
    for name, pts, val, secs in [
        ("raw_fit", p1, dom, 0.0),
        ("villa_default", r_vd["xyz"], (r_vd["state"] > 0) & dom, t_vd),
        ("villa_full", r_vf["xyz"], (r_vf["state"] > 0) & dom, t_vf),
        ("recto_snap_guided", r_rs["xyz"], r_rs["valid"] & dom, t_rs),
    ]:
        m = evaluate_surface(
            pts,
            p1,
            val,
            dom,
            n1,
            vol,
            org,
            voxel_um=VOXEL_UM,
            nominal_step_vox=4.0,
            paper_threshold=thr,
            edge_jump_factor=2.0,
        )
        m["runtime_s"] = float(secs)
        metrics[name] = m
        _log(
            f"  {name:18s} ({secs:5.2f}s): deliv={m['delivery_rate']:.4f} paper_cov={m['full_domain_paper_coverage']:.4f} "
            f"CT={m['ct_mean']:5.1f} e>8={m['long_edges']:4d} ({m['long_edge_rate']:.4f}) emax={m['edge_max_vox']:5.2f} "
            f"sde95={m['sde_auto_p95']:5.2f} flip={m['flipped_triangles']} coh={m['fiber_coherence_mean']:.3f}"
        )

    both_roi = dom & r_rs["valid"] & r_rs["start_valid"]
    sep_roi = np.einsum("ijk,ijk->ij", r_rs["xyz"] - r_rs["start_snapped"], n0)[both_roi]
    both_vs = dom & (r_vd["state"] > 0) & r_rs["valid"]
    sheet_diff = np.abs(np.einsum("ijk,ijk->ij", r_rs["xyz"] - r_vd["xyz"], n1)[both_vs])

    # Export VC3D-compliant tifxyz artifact and verify round-trip readback
    tifxyz_out = TRACK_ROOT / "outputs" / "w027_recto_snap.tifxyz"
    subdiv = int(r_rs["grid_subdivision"])
    fit_scale = fit_m.meta.get("scale", [1.0 / 79.0, 1.0 / 79.0])
    out_valid = r_rs["valid"] & dom
    out_xyz = r_rs["xyz"]
    out_mesh = TifxyzMesh(
        x=np.where(out_valid, out_xyz[..., 0], -1.0).astype(np.float32),
        y=np.where(out_valid, out_xyz[..., 1], -1.0).astype(np.float32),
        z=np.where(out_valid, out_xyz[..., 2], -1.0).astype(np.float32),
        mask=np.where(out_valid, 255, 0).astype(np.uint8),
        meta={
            "format": "tifxyz",
            "type": "seg",
            "name": "w027_recto_snap",
            "scale": [float(fit_scale[0]) * subdiv, float(fit_scale[1]) * subdiv],
        },
    )
    write_tifxyz(out_mesh, tifxyz_out, overwrite=True)
    reloaded = read_tifxyz(tifxyz_out)
    roundtrip_exact = bool(
        np.array_equal(reloaded.valid_mask(), out_valid)
        and np.allclose(reloaded.coords_xyz()[out_valid], out_xyz[out_valid].astype(np.float32), atol=1e-6)
    )

    # Check villa_compat drop-in safety gate (positive +1.0 AND inverted -1.0 negative control)
    vc_out_dir = TRACK_ROOT / "outputs" / "w027_villa_compat.tifxyz"
    if vc_out_dir.exists():
        shutil.rmtree(vc_out_dir)
    full_ct_shape = tuple(int(v) for v in client.level_info(0).shape)
    vc_pos = snap_offset_villa_compat(
        start_xyz,
        fit_xyz,
        vol,
        org,
        1.0,
        cfg,
        ct_location=f"s3://vesuvius-challenge-open-data/{ZARR_PATH}",
        full_ct_shape_zyx=full_ct_shape,
        chunks_zyx=tuple(int(v) for v in client.level_info(0).chunks),
        start_meta=start_m.meta,
        fit_meta=fit_m.meta,
        start_path=FIXTURE_DIR / "start.tifxyz",
        fit_path=FIXTURE_DIR / "fit.tifxyz",
        out_dir=vc_out_dir,
        roi_bounds_xyz=REAL_ROI,
        dense_step_vox=4.0,
        max_edge_vox=8.0,
        strict_gate=True,
    )
    vc_neg = snap_offset_villa_compat(
        start_xyz,
        fit_xyz,
        vol,
        org,
        -1.0,
        cfg,
        ct_location=f"s3://vesuvius-challenge-open-data/{ZARR_PATH}",
        full_ct_shape_zyx=full_ct_shape,
        chunks_zyx=tuple(int(v) for v in client.level_info(0).chunks),
        start_meta=start_m.meta,
        fit_meta=fit_m.meta,
        start_path=FIXTURE_DIR / "start.tifxyz",
        fit_path=FIXTURE_DIR / "fit.tifxyz",
        out_dir=None,
        roi_bounds_xyz=REAL_ROI,
        dense_step_vox=4.0,
        max_edge_vox=8.0,
        strict_gate=True,
    )
    villa_compat_summary = {
        "positive_offset": {
            "exit_code": int(vc_pos["exit_code"]),
            "accepted": bool(vc_pos["accepted"]),
            "delivery_basis": vc_pos["report"].get("delivery_basis"),
            "delivered": int(vc_pos["report"].get("delivered", 0)),
            "vertices_in_domain": int(vc_pos["report"].get("vertices_in_domain", 0)),
            "long_edges": vc_pos["report"].get("long_edges"),
            "sde_p95": vc_pos["report"].get("sde_p95"),
            "ct_redacted": vc_pos["report"].get("ct"),
            "winding_verified": vc_pos["report"].get("winding_verified"),
            "one_gap_share": vc_pos["report"].get("evidence", {}).get("one_gap_share"),
            "out_dir_exists": vc_out_dir.is_dir(),
        },
        "inverted_offset_negative_control": {
            "exit_code": int(vc_neg["exit_code"]),
            "accepted": bool(vc_neg["accepted"]),
            "delivered": int(vc_neg["report"].get("delivered", 0)),
            "refusal_reason": vc_neg["report"].get("refusal_reason"),
        },
    }
    _log(
        f"  villa_compat (+1): exit={villa_compat_summary['positive_offset']['exit_code']} "
        f"accepted={villa_compat_summary['positive_offset']['accepted']} "
        f"long_edges={villa_compat_summary['positive_offset']['long_edges']} "
        f"sde95={villa_compat_summary['positive_offset']['sde_p95']} | "
        f"(-1 neg ctrl): exit={villa_compat_summary['inverted_offset_negative_control']['exit_code']} "
        f"delivered={villa_compat_summary['inverted_offset_negative_control']['delivered']}"
    )

    result = {
        "benchmark": "pherc0139_w027_official_villa_fixture",
        "scroll": "PHerc0139",
        "volume_id": "20260102150214",
        "voxel_um": VOXEL_UM,
        "roi_xyz": REAL_ROI.tolist(),
        "ct_crop_origin_xyz": lo.tolist(),
        "ct_crop_shape_zyx": [int(v) for v in vol.shape],
        "villa_full_equals_default_long_edges": bool(
            metrics["villa_full"]["long_edges"] == metrics["villa_default"]["long_edges"]
        ),
        "recto_snap_roi_separation_vox": {
            "min": float(np.min(sep_roi)),
            "p05": float(np.percentile(sep_roi, 5)),
            "median": float(np.median(sep_roi)),
            "min_um": float(np.min(sep_roi) * VOXEL_UM),
        },
        "recto_vs_villa_sheet_agreement": {
            "median_abs_diff_vox": float(np.median(sheet_diff)),
            "within_5vox_fraction": float(np.mean(sheet_diff <= 5.0)),
            "within_10vox_fraction": float(np.mean(sheet_diff <= 10.0)),
        },
        "recto_snap_diagnostics": r_rs["diagnostics"],
        "tifxyz_export_roundtrip_exact": roundtrip_exact,
        "villa_compat_gate": villa_compat_summary,
        "methods": metrics,
    }
    (out_dir / "w027_offset_benchmark.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    _log(
        f"  ROI min separation: {result['recto_snap_roi_separation_vox']['min']:.2f} vox "
        f"({result['recto_snap_roi_separation_vox']['min_um']:.1f} um); "
        f"median diff vs villa: {result['recto_vs_villa_sheet_agreement']['median_abs_diff_vox']:.2f} vox; "
        f"roundtrip_exact={roundtrip_exact}"
    )
    (out_dir / "w027_offset_bench.log").write_text("\n".join(log_lines) + "\n", encoding="utf-8")
    return result


if __name__ == "__main__":
    run_benchmark()
