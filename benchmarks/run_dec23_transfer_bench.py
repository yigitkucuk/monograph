"""Benchmark: Dec 23 `vctomo-pag1000` `.vcd3d.zarr` Cross-Reconstruction Transfer.

Evaluates 12 non-overlapping real windows (4 per scroll) transferring `tifxyz` meshes
from original OME-Zarr reconstructions onto Dec 23 Zarr v3 sharded `vc-delta3d` volumes:
  1. PHerc0211 (9.362 um, 20250821151803 -> 20261223201402, issue #3139 M^{-1}) [non-reserved z]
  2. PHerc1447 (8.640 um, 20250521151220 -> 20261223155235, issue #3139 M^{-1}) [non-reserved z]
  3. PHerc0139 (9.362 um, 20250728140407 -> 20261223220525, 5-pt 3D FFT-measured M^{-1}:
                z_orig = 0.997330 * z_dec + 3.096, max|resid|=0.33 vox — 11th Dec 23 volume!)

Compares 4 arms on the Dec 23 `.vcd3d.zarr` volume:
  1. unaligned_direct    : Direct voxel-index copy (no M^{-1})
  2. affine_only         : M^{-1} via transfer_tifxyz_to_dec23_vcd3d(..., dry_run_no_snap=True)
  3. affine_villa_scaled : M^{-1} + villa_scaled snap_to_paper + recover
  4. affine_recto_snap   : M^{-1} + recto_snap via transfer_tifxyz_to_dec23_vcd3d(...)

Also benchmarks `orig_recto_snap` on the original Zarr v2 reconstruction to quantify Dec 23
reconstruction contrast / fiber-coherence gain, and verifies fail-closed ReservedRegionError
on (a) a reserved-z Dec 23 crop and (b) unregistered alternate volume PHerc1447/20261223111419.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
from scipy import ndimage

TRACK_ROOT = Path(__file__).resolve().parents[1]
VC_ROOT = TRACK_ROOT.parents[1]
VILLA_LASAGNA = VC_ROOT.parent / ".vesuvius-cache" / "villa" / "lasagna"

for p in (str(VC_ROOT), str(TRACK_ROOT), str(VILLA_LASAGNA)):
    if p not in sys.path:
        sys.path.insert(0, p)

from recto_snap._standalone_io import (  # noqa: E402
    ReservedRegionError,
    S3ZarrClient,
    TifxyzMesh,
    assert_crop_allowed,
    fetch_tifxyz_from_s3,
    get_reserved_z_range,
)
import offset_ct_snap as ocs  # noqa: E402

from benchmarks.run_multiscroll_bench import _find_valid_window, _villa_scaled_params  # noqa: E402
from recto_snap import SnapConfig, evaluate_surface, read_ct_crop_concurrent, render_surface_texture, snap_surface  # noqa: E402
from recto_snap.dec23_transfer import transfer_tifxyz_to_dec23_vcd3d  # noqa: E402


# 5-point 3D FFT fit (z_orig in [3000, 18000]) for PHerc0139 20261223220525 -> 20250728140407
# z_orig = 0.997330 * z_dec + 3.096 (max |resid| = 0.33 vox), dy_med = +1.0, dx_med = +1.0
PHERC0139_M_NEW_TO_ORIG = np.array(
    [
        [1.0, 0.0, 0.0, -1.0],
        [0.0, 1.0, 0.0, -1.0],
        [0.0, 0.0, 0.997330, 3.096],
        [0.0, 0.0, 0.0, 1.0],
    ],
    dtype=np.float64,
)

TRANSFER_SPECS: list[dict[str, Any]] = [
    {
        "scroll": "PHerc0211",
        "voxel_um": 9.362,
        "orig_vol_id": "20250821151803",
        "dec23_vol_id": "20261223201402",
        "orig_zarr": "PHerc0211/volumes/20250821151803-9.362um-1.2m-113keV-masked.zarr/",
        "dec23_zarr": "PHerc0211/volumes/20261223201402-9.362um-1.2m-113keV-vctomo-pag1000-masked-fast-q1-c64-v0.3.2.vcd3d.zarr/",
        "tifxyz_path": "PHerc0211/segments/20261028201525-crop1711-lines123-v9/mesh/20261028201525-on-20250821151803-9.362um.tifxyz/",
        "dense_step_vox": 2.5,
        "windows": [(14, 109, 16, 16), (14, 125, 16, 16), (14, 141, 16, 16), (14, 157, 16, 16)],
        "affine_new_to_orig": None,  # pulled directly from shared.reserved_regions / issue #3139
    },
    {
        "scroll": "PHerc1447",
        "voxel_um": 8.640,
        "orig_vol_id": "20250521151220",
        "dec23_vol_id": "20261223155235",
        "orig_zarr": "PHerc1447/volumes/20250521151220-8.640um-1.2m-116keV-masked.zarr/",
        "dec23_zarr": "PHerc1447/volumes/20261223155235-8.640um-1.2m-116keV-vctomo-pag1000-masked-fast-q1-c64-v0.3.2.vcd3d.zarr/",
        "tifxyz_path": "PHerc1447/segments/20260928183145-w062/mesh/20260928183145-on-20250521151220-8.64um.tifxyz/",
        "dense_step_vox": 2.5,
        "windows": [(132, 101, 16, 16), (132, 117, 16, 16), (132, 133, 16, 16), (132, 149, 16, 16)],
        "affine_new_to_orig": None,
    },
    {
        "scroll": "PHerc0139",
        "voxel_um": 9.362,
        "orig_vol_id": "20250728140407",
        "dec23_vol_id": "20261223220525",
        "orig_zarr": "PHerc0139/volumes/20250728140407-9.362um-1.2m-113keV-masked.zarr/",
        "dec23_zarr": "PHerc0139/volumes/20261223220525-9.362um-1.2m-113keV-vctomo-pag1000-masked-fast-q1-c64-v0.3.2.vcd3d.zarr/",
        "tifxyz_path": "PHerc0139/segments/20250108000000-w025_2025010863/mesh/20250108000000-on-20250728140407-9.362um-t2.tifxyz/",
        "dense_step_vox": 2.5,
        "windows": [(132, 208, 16, 16), (132, 224, 16, 16), (132, 240, 16, 16), (132, 256, 16, 16)],
        "affine_new_to_orig": PHERC0139_M_NEW_TO_ORIG,
    },
]


def _sobel_variants(tex: np.ndarray, paper_threshold: float) -> dict[str, float]:
    """Compute whole-patch, paper-only, and eroded paper-interior Sobel sharpness.

    ``paper_interior_sobel_mean`` erodes the ``tex > paper_threshold`` mask by 1 pixel
    so bright-paper / dark-air cliff edges on misaligned surfaces cannot inflate sharpness.
    """
    valid = np.isfinite(tex)
    if valid.sum() < 16:
        return {
            "whole_patch_sobel_mean": 0.0,
            "paper_only_sobel_mean": 0.0,
            "paper_interior_sobel_mean": 0.0,
            "paper_interior_fraction": 0.0,
        }
    filled = tex.astype(np.float64, copy=True)
    if not valid.all():
        idx = ndimage.distance_transform_edt(~valid, return_distances=False, return_indices=True)
        filled = filled[tuple(idx)]
    interior = ndimage.binary_erosion(valid, iterations=1)
    if not interior.any():
        interior = valid
    gx = ndimage.sobel(filled, axis=1) / 8.0
    gy = ndimage.sobel(filled, axis=0) / 8.0
    grad_mag = np.hypot(gx, gy)
    on_paper = interior & (tex > paper_threshold)
    paper_int = ndimage.binary_erosion(on_paper, iterations=1)
    return {
        "whole_patch_sobel_mean": float(np.mean(grad_mag[interior])) if interior.any() else 0.0,
        "paper_only_sobel_mean": float(np.mean(grad_mag[on_paper])) if on_paper.any() else 0.0,
        "paper_interior_sobel_mean": float(np.mean(grad_mag[paper_int])) if paper_int.any() else 0.0,
        "paper_interior_fraction": float(paper_int.sum() / max(int(interior.sum()), 1)),
    }


def _read_crop_safe(
    client: S3ZarrClient,
    z0: int,
    z1: int,
    y0: int,
    y1: int,
    x0: int,
    x1: int,
    *,
    max_workers: int = 12,
) -> np.ndarray:
    """Read a 3D box concurrently (uses sharded inner_chunks after villa-bridge fix #11)."""
    return read_ct_crop_concurrent(client, z0, z1, y0, y1, x0, x1, max_workers=max_workers)


def _verify_fail_closed_guards() -> dict[str, bool]:
    res_blocked = False
    unreg_blocked = False
    try:
        transfer_tifxyz_to_dec23_vcd3d(
            TifxyzMesh(
                x=np.full((4, 4), 3000.0, dtype=np.float32),
                y=np.full((4, 4), 3000.0, dtype=np.float32),
                z=np.full((4, 4), 17000.0, dtype=np.float32),
                mask=np.full((4, 4), 255, dtype=np.uint8),
                meta={"format": "tifxyz", "type": "seg", "scale": [0.05, 0.05]},
            ),
            "PHerc0211",
            "20250821151803",
            "20261223201402",
            None,
            None,
            dry_run_no_snap=True,
        )
    except ReservedRegionError:
        res_blocked = True

    try:
        transfer_tifxyz_to_dec23_vcd3d(
            TifxyzMesh(
                x=np.full((4, 4), 3000.0, dtype=np.float32),
                y=np.full((4, 4), 3000.0, dtype=np.float32),
                z=np.full((4, 4), 4000.0, dtype=np.float32),
                mask=np.full((4, 4), 255, dtype=np.uint8),
                meta={"format": "tifxyz", "type": "seg", "scale": [0.05, 0.05]},
            ),
            "PHerc1447",
            "20250521151220",
            "20261223111419",  # unregistered 8.139um alternate volume!
            None,
            None,
            dry_run_no_snap=True,
        )
    except ReservedRegionError:
        unreg_blocked = True

    return {
        "reserved_z_crop_blocked": res_blocked,
        "unregistered_alt_volume_blocked": unreg_blocked,
    }


def run_benchmark() -> dict[str, Any]:
    out_dir = TRACK_ROOT / "results"
    out_dir.mkdir(parents=True, exist_ok=True)
    log_lines: list[str] = []

    def _log(msg: str) -> None:
        print(msg, flush=True)
        log_lines.append(msg)

    guard_checks = _verify_fail_closed_guards()
    _log(f"Fail-closed guard checks: {guard_checks}")

    rows_by_method: dict[str, list[dict[str, Any]]] = {
        "unaligned_direct": [],
        "affine_only": [],
        "affine_villa_scaled": [],
        "affine_recto_snap": [],
        "orig_recto_snap": [],
    }
    per_scroll: dict[str, Any] = {}
    reserved_audits: dict[str, Any] = {}
    npz_payload: dict[str, np.ndarray] = {}

    for spec in TRANSFER_SPECS:
        scroll = spec["scroll"]
        vum = float(spec["voxel_um"])
        ov = spec["orig_vol_id"]
        dv = spec["dec23_vol_id"]
        dstep = float(spec["dense_step_vox"])
        aff = spec["affine_new_to_orig"]
        _log(f"\n=== DEC 23 TRANSFER: {scroll} ({ov} -> {dv}, {vum:.3f} um) ===")

        mesh, _ = fetch_tifxyz_from_s3(spec["tifxyz_path"])
        vm = mesh.valid_mask()
        c_orig = S3ZarrClient(spec["orig_zarr"])
        c_dec = S3ZarrClient(spec["dec23_zarr"])
        sh_orig = c_orig.level_info(0).shape
        sh_dec = c_dec.level_info(0).shape

        resolved = []
        dense_orig = []
        act_steps = []
        for idx_w, (r_req, c_req, wh, ww) in enumerate(spec["windows"]):
            rr, cc = _find_valid_window(vm, r_req, c_req, wh, ww)
            win = mesh.coords_xyz()[rr : rr + wh, cc : cc + ww]
            pd = ocs.dense_grid(win, ocs.grid_step(win), dstep)
            act_steps.append(float(ocs.grid_step(pd)))
            resolved.append((idx_w, rr, cc, wh, ww))
            dense_orig.append(pd)

        # Union box covering BOTH original coordinates and affine-shifted Dec 23 coordinates (+ margin)
        all_pts = np.concatenate([g.reshape(-1, 3) for g in dense_orig], axis=0)
        margin = 96
        lo_d = np.maximum(0, np.floor(all_pts.min(0) - margin).astype(int))
        hi_d = np.minimum(np.array(sh_dec[::-1], dtype=int), np.ceil(all_pts.max(0) + margin).astype(int))
        lo_o = np.maximum(0, np.floor(all_pts.min(0) - 48).astype(int))
        hi_o = np.minimum(np.array(sh_orig[::-1], dtype=int), np.ceil(all_pts.max(0) + 48).astype(int))

        if get_reserved_z_range(scroll, ov) is not None:
            a_orig = assert_crop_allowed(scroll, ov, int(lo_o[2]), int(hi_o[2]), purpose="dec23_bench_orig")
            a_dec = assert_crop_allowed(scroll, dv, int(lo_d[2]), int(hi_d[2]), purpose="dec23_bench_dec23")
            reserved_audits[scroll] = {"orig": a_orig, "dec23": a_dec}
            _log(f"  Reserved checks PASSED: orig z=[{lo_o[2]},{hi_o[2]}) dec23 z=[{lo_d[2]},{hi_d[2]})")
        else:
            reserved_audits[scroll] = {"eligible_scroll": False, "orig_z": [int(lo_o[2]), int(hi_o[2])], "dec23_z": [int(lo_d[2]), int(hi_d[2])]}

        t0 = time.time()
        vol_orig = _read_crop_safe(c_orig, int(lo_o[2]), int(hi_o[2]), int(lo_o[1]), int(hi_o[1]), int(lo_o[0]), int(hi_o[0]))
        vol_dec = _read_crop_safe(c_dec, int(lo_d[2]), int(hi_d[2]), int(lo_d[1]), int(hi_d[1]), int(lo_d[0]), int(hi_d[0]))
        _log(f"  Loaded orig {vol_orig.shape} & dec23 {vol_dec.shape} (.vcd3d.zarr) in {time.time()-t0:.2f}s")

        cfg = SnapConfig(voxel_um=vum)
        p_sc = _villa_scaled_params(vum)
        s_rows: dict[str, list[dict[str, Any]]] = {k: [] for k in rows_by_method}

        for (idx_w, rr, cc, wh, ww), pd, act_step in zip(resolved, dense_orig, act_steps):
            wid = f"{scroll}_dec23_w{idx_w}"
            org_o = lo_o.astype(np.float64)
            org_d = lo_d.astype(np.float64)

            # Original volume recto_snap baseline (reference for sharpness comparison)
            t0 = time.perf_counter()
            rs_orig = snap_surface(pd, vol_orig, org_o, cfg)
            t_orig = time.perf_counter() - t0

            # Build in-memory TifxyzMesh for the dense window so transfer_tifxyz_to_dec23_vcd3d runs directly
            pd_mesh = TifxyzMesh(
                x=pd[..., 0].astype(np.float32),
                y=pd[..., 1].astype(np.float32),
                z=pd[..., 2].astype(np.float32),
                mask=np.full(pd.shape[:2], 255, dtype=np.uint8),
                meta={"format": "tifxyz", "type": "seg", "scale": [1.0 / act_step, 1.0 / act_step]},
            )

            # Arm 2: affine_only via villa-bridge transfer_tifxyz_to_dec23_vcd3d (dry_run_no_snap=True)
            tr_aff = transfer_tifxyz_to_dec23_vcd3d(
                pd_mesh, scroll, ov, dv, None, None, cfg,
                affine_new_to_orig=aff, dry_run_no_snap=True,
                full_shape_zyx=sh_dec, origin_xyz=org_d,
            )
            pts_aff = tr_aff["points_transferred"]
            dz_med = float(tr_aff["z_shift_vox_stats"]["median_vox"])

            # Arm 3: affine + villa_scaled
            t0 = time.perf_counter()
            s_vs = ocs.snap_to_paper(pts_aff, vol_dec, org_d, p_sc)
            q_vs, st_vs, _, _ = ocs.recover(s_vs, s_vs.snapped, s_vs.state, s_vs.shift, p_sc)
            t_vs = time.perf_counter() - t0

            # Arm 4: affine + recto_snap via transfer_tifxyz_to_dec23_vcd3d
            t0 = time.perf_counter()
            tr_rs = transfer_tifxyz_to_dec23_vcd3d(
                pd_mesh, scroll, ov, dv, None, None, cfg,
                affine_new_to_orig=aff,
                vol_zyx=vol_dec, origin_xyz=org_d, full_shape_zyx=sh_dec,
            )
            t_rs = time.perf_counter() - t0
            rs_dec = tr_rs["snap_result"]

            elig = s_vs.inside.copy()
            thr_dec = float(s_vs.threshold)
            nref = rs_dec.normals

            # 3D voxel correlation against snapped original surface texture (same paper patch check!)
            tex_orig_ref = render_surface_texture(rs_orig.points_snapped, rs_orig.valid & elig, vol_orig, org_o)

            for name, pts_out, val_out, vol_eval, org_eval, thr_eval, secs in [
                ("unaligned_direct", pd, elig, vol_dec, org_d, thr_dec, 0.0),
                ("affine_only", pts_aff, elig, vol_dec, org_d, thr_dec, 0.0),
                ("affine_villa_scaled", q_vs, (st_vs > 0) & elig, vol_dec, org_d, thr_dec, t_vs),
                ("affine_recto_snap", rs_dec.points_snapped, rs_dec.valid & elig, vol_dec, org_d, thr_dec, t_rs),
                ("orig_recto_snap", rs_orig.points_snapped, rs_orig.valid & elig, vol_orig, org_o, float(rs_orig.paper_threshold), t_orig),
            ]:
                m = evaluate_surface(
                    pts_out,
                    pts_aff if name != "orig_recto_snap" else pd,
                    val_out,
                    elig,
                    nref if name != "orig_recto_snap" else rs_orig.normals,
                    vol_eval,
                    org_eval,
                    voxel_um=vum,
                    nominal_step_vox=act_step,
                    paper_threshold=thr_eval,
                    edge_jump_factor=2.0,
                )
                # Texture Pearson r vs original snapped papyrus (measures whether we landed on the exact same sheet!)
                tex_cur = render_surface_texture(pts_out, val_out, vol_eval, org_eval)
                sob_v = _sobel_variants(tex_cur, thr_eval)
                ok_c = np.isfinite(tex_orig_ref) & np.isfinite(tex_cur)
                if ok_c.sum() > 25 and np.std(tex_orig_ref[ok_c]) > 1e-6 and np.std(tex_cur[ok_c]) > 1e-6:
                    corr_vs_orig = float(np.corrcoef(tex_orig_ref[ok_c], tex_cur[ok_c])[0, 1])
                else:
                    corr_vs_orig = 0.0
                row = {
                    "window_id": wid,
                    "scroll": scroll,
                    "orig_vol_id": ov,
                    "dec23_vol_id": dv,
                    "voxel_um": vum,
                    "z_shift_applied_vox": dz_med,
                    "method": name,
                    "corr_vs_orig_snapped": corr_vs_orig,
                    "runtime_s": float(secs),
                    **m,
                    **sob_v,
                }
                rows_by_method[name].append(row)
                s_rows[name].append(row)

            if idx_w == 0:
                npz_payload[f"{scroll}__tex_orig_rs"] = tex_orig_ref.astype(np.float32)
                npz_payload[f"{scroll}__tex_unaligned"] = render_surface_texture(pd, elig, vol_dec, org_d).astype(np.float32)
                npz_payload[f"{scroll}__tex_affine"] = render_surface_texture(pts_aff, elig, vol_dec, org_d).astype(np.float32)
                npz_payload[f"{scroll}__tex_affine_vs"] = render_surface_texture(q_vs, (st_vs > 0) & elig, vol_dec, org_d).astype(np.float32)
                npz_payload[f"{scroll}__tex_affine_rs"] = render_surface_texture(rs_dec.points_snapped, rs_dec.valid & elig, vol_dec, org_d).astype(np.float32)
                npz_payload[f"{scroll}__z_shift_vox"] = np.array([dz_med], dtype=np.float32)

            ru = s_rows["unaligned_direct"][-1]
            ra = s_rows["affine_only"][-1]
            rv = s_rows["affine_villa_scaled"][-1]
            rr_row = s_rows["affine_recto_snap"][-1]
            _log(
                f"  [{wid}] dz={dz_med:+.1f}v | UNAL cov={ru['full_domain_paper_coverage']:.3f} r={ru['corr_vs_orig_snapped']:.3f} | "
                f"AFF cov={ra['full_domain_paper_coverage']:.3f} r={ra['corr_vs_orig_snapped']:.3f} | "
                f"AFF+VS cov={rv['full_domain_paper_coverage']:.3f} jumps={rv['long_edges']} | "
                f"AFF+RS cov={rr_row['full_domain_paper_coverage']:.3f} r={rr_row['corr_vs_orig_snapped']:.3f} jumps={rr_row['long_edges']} sde95={rr_row['sde_auto_p95']:.2f}"
            )

        per_scroll[scroll] = {"voxel_um": vum, "orig_vol_id": ov, "dec23_vol_id": dv, "windows": len(resolved)}
        for name, rlist in s_rows.items():
            per_scroll[scroll][name] = {
                "delivery_rate_mean": float(np.mean([r["delivery_rate"] for r in rlist])),
                "ct_mean_mean": float(np.mean([r["ct_mean"] for r in rlist])),
                "full_domain_paper_coverage_mean": float(np.mean([r["full_domain_paper_coverage"] for r in rlist])),
                "corr_vs_orig_snapped_mean": float(np.mean([r["corr_vs_orig_snapped"] for r in rlist])),
                "long_edges_total": int(sum(r["long_edges"] for r in rlist)),
                "long_edge_rate_mean": float(np.mean([r["long_edge_rate"] for r in rlist])),
                "sde_auto_p95_mean": float(np.mean([r["sde_auto_p95"] for r in rlist])),
                "fiber_sobel_mean": float(np.mean([r["fiber_sobel_mean"] for r in rlist])),
                "whole_patch_sobel_mean": float(np.mean([r["whole_patch_sobel_mean"] for r in rlist])),
                "paper_only_sobel_mean": float(np.mean([r["paper_only_sobel_mean"] for r in rlist])),
                "paper_interior_sobel_mean": float(np.mean([r["paper_interior_sobel_mean"] for r in rlist])),
                "paper_interior_fraction": float(np.mean([r["paper_interior_fraction"] for r in rlist])),
                "fiber_coherence_mean": float(np.mean([r["fiber_coherence_mean"] for r in rlist])),
            }

    aggregate: dict[str, Any] = {}
    for name, rlist in rows_by_method.items():
        aggregate[name] = {
            "n_windows": len(rlist),
            "n_scrolls": len({r["scroll"] for r in rlist}),
            "delivery_rate_mean": float(np.mean([r["delivery_rate"] for r in rlist])),
            "ct_mean_mean": float(np.mean([r["ct_mean"] for r in rlist])),
            "full_domain_paper_coverage_mean": float(np.mean([r["full_domain_paper_coverage"] for r in rlist])),
            "corr_vs_orig_snapped_mean": float(np.mean([r["corr_vs_orig_snapped"] for r in rlist])),
            "long_edges_total": int(sum(r["long_edges"] for r in rlist)),
            "long_edge_rate_mean": float(np.mean([r["long_edge_rate"] for r in rlist])),
            "sde_auto_p95_mean": float(np.mean([r["sde_auto_p95"] for r in rlist])),
            "fiber_sobel_mean": float(np.mean([r["fiber_sobel_mean"] for r in rlist])),
            "whole_patch_sobel_mean": float(np.mean([r["whole_patch_sobel_mean"] for r in rlist])),
            "paper_only_sobel_mean": float(np.mean([r["paper_only_sobel_mean"] for r in rlist])),
            "paper_interior_sobel_mean": float(np.mean([r["paper_interior_sobel_mean"] for r in rlist])),
            "paper_interior_fraction": float(np.mean([r["paper_interior_fraction"] for r in rlist])),
            "fiber_coherence_mean": float(np.mean([r["fiber_coherence_mean"] for r in rlist])),
            "runtime_s_mean": float(np.mean([r["runtime_s"] for r in rlist])),
        }
        (out_dir / f"dec23_transfer_{name}.json").write_text(json.dumps(rlist, indent=2) + "\n", encoding="utf-8")

    np.savez_compressed(out_dir / "dec23_transfer_arrays.npz", **npz_payload)
    summary = {
        "benchmark": "dec23_vctomo_pag1000_vcd3d_transfer",
        "n_scrolls": len(TRANSFER_SPECS),
        "n_windows": len(rows_by_method["affine_recto_snap"]),
        "pherc0139_measured_affine_new_to_orig": {
            "matrix": PHERC0139_M_NEW_TO_ORIG.tolist(),
            "fit_max_abs_resid_vox": 0.33,
            "note": "Measured via 5-pt 3D FFT at z_orig in [3000, 18000]; not yet listed in villa issue #3139.",
        },
        "fail_closed_guards": guard_checks,
        "reserved_audits": reserved_audits,
        "aggregate": aggregate,
        "per_scroll": per_scroll,
    }
    (out_dir / "dec23_transfer_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    _log("\n=== AGGREGATE DEC 23 TRANSFER ACROSS 3 SCROLLS / 12 WINDOWS ===")
    for name in ("unaligned_direct", "affine_only", "affine_villa_scaled", "affine_recto_snap", "orig_recto_snap"):
        a = aggregate[name]
        _log(
            f"  {name:20s}: deliv={a['delivery_rate_mean']:.4f} cov={a['full_domain_paper_coverage_mean']:.4f} "
            f"r_orig={a['corr_vs_orig_snapped_mean']:.3f} sobel={a['fiber_sobel_mean']:.2f} "
            f"jumps={a['long_edges_total']:5d} ({a['long_edge_rate_mean']:.4f}) sde95={a['sde_auto_p95_mean']:.2f}"
        )
    (out_dir / "dec23_transfer_bench.log").write_text("\n".join(log_lines) + "\n", encoding="utf-8")
    return summary


if __name__ == "__main__":
    run_benchmark()
