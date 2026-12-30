"""Benchmark 3: Upgraded Sheet-Switch Repair (58 um & 90 um + Clean FP + Real Natural Drift).

Across all 8 scroll-volume pairs (7 distinct scrolls, 1.129-9.362 um, 24 large windows
~96x96 to 136x136 dense):
  1. Controlled localized sheet-switch pockets at BOTH 58.0 um (~1 wrap) AND 90.0 um (~1.5-2 wraps),
     verifying sparse biharmonic thin-plate repair (`Delta^2 P = 0`) + local detector RMSE improvement
     (especially on curved PHerc0211 & PHerc0800 wraps).
  2. Clean-surface false-positive audit (`detect_sheet_switch_pockets` on all 24 clean reference sheets).
  3. Real natural stretched-edge / wrap-drift region on non-reserved `PHerc1447_w062` (patch (146, 224),
     z=[13053, 13504] < 16198, containing genuine stretched edges up to 39.26 vox vs 19.97 vox median).

Saves flattened texture / residual / pocket arrays to `results/sheet_switch_arrays.npz`.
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

from benchmarks.run_multiscroll_bench import SCROLL_SPECS, _find_valid_window, _villa_scaled_params  # noqa: E402
from recto_snap import (  # noqa: E402
    SnapConfig,
    compute_smooth_normals,
    detect_sheet_switch_pockets,
    evaluate_surface,
    read_ct_crop_concurrent,
    render_surface_texture,
    repair_sheet_switches,
    snap_surface,
)


def inject_sheet_switch_pocket(
    ref_xyz: np.ndarray,
    normals: np.ndarray,
    voxel_um: float,
    *,
    jump_um: float = 58.0,
    pocket_radius_frac: float = 0.28,
    transition_cells: float = 0.35,
    drift_um: float = 5.0,
    seed: int = 0,
) -> tuple[np.ndarray, np.ndarray]:
    """Inject a realistic localized sheet-switch pocket (fixed ~0.85-cell cliff) + smooth drift."""
    h, w, _ = ref_xyz.shape
    yy_c, xx_c = np.meshgrid(np.arange(h, dtype=np.float64) - 0.5 * (h - 1), np.arange(w, dtype=np.float64) - 0.5 * (w - 1), indexing="ij")
    ry = max(3.0, float(pocket_radius_frac) * 0.5 * h)
    rx = max(3.0, float(pocket_radius_frac) * 0.5 * w)
    dist_norm = np.sqrt((yy_c / ry) ** 2 + (xx_c / rx) ** 2)
    pocket_mask = dist_norm <= 1.0
    # Signed distance to pocket rim in grid cells so cliff sharpness is window-size invariant
    r_mean = 0.5 * (ry + rx)
    signed_cells = (dist_norm - 1.0) * r_mean
    jump_vox = float(jump_um) / float(voxel_um)
    transition = 1.0 / (1.0 + np.exp(np.clip(signed_cells / max(float(transition_cells), 0.25), -40.0, 40.0)))

    yy, xx = np.meshgrid(np.linspace(-1.0, 1.0, h), np.linspace(-1.0, 1.0, w), indexing="ij")
    rng = np.random.default_rng(seed)
    phase_y = rng.uniform(0.0, 2.0 * np.pi)
    phase_x = rng.uniform(0.0, 2.0 * np.pi)
    drift_vox = (float(drift_um) / float(voxel_um)) * np.sin(np.pi * yy + phase_y) * np.cos(np.pi * xx + phase_x)

    shift = jump_vox * transition + drift_vox
    corrupted = ref_xyz + shift[..., None] * normals
    return corrupted, pocket_mask


def run_benchmark() -> dict[str, Any]:
    out_dir = TRACK_ROOT / "results"
    out_dir.mkdir(parents=True, exist_ok=True)
    log_lines: list[str] = []

    def _log(msg: str) -> None:
        print(msg, flush=True)
        log_lines.append(msg)

    jump_levels_um = (58.0, 90.0)
    rows_by_jump: dict[float, dict[str, list[dict[str, Any]]]] = {
        j: {"corrupted_input": [], "villa_scaled": [], "recto_snap": []} for j in jump_levels_um
    }
    per_scroll_by_jump: dict[str, dict[str, Any]] = {f"{int(j)}um": {} for j in jump_levels_um}
    clean_fp_records: list[dict[str, Any]] = []
    reserved_audits: dict[str, Any] = {}
    npz_payload: dict[str, np.ndarray] = {}

    for s_idx, spec in enumerate(SCROLL_SPECS):
        key = spec["key"]
        scroll = spec["scroll"]
        vid = spec["volume_id"]
        vum = float(spec["voxel_um"])
        dstep = float(spec["dense_step_vox"])
        margin = int(spec["margin_vox"]) + int(np.ceil(105.0 / vum))
        _log(f"\n=== SHEET-SWITCH REPAIR: {key} ({vum:.3f} um) ===")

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
        sh_xyz = np.array(shape_zyx[::-1], dtype=int)
        lo_u = np.maximum(0, np.floor(all_pts.min(axis=0) - margin).astype(int))
        hi_u = np.minimum(sh_xyz, np.ceil(all_pts.max(axis=0) + margin).astype(int))
        union_bytes = int(np.prod(hi_u - lo_u))
        use_union = union_bytes <= 380_000_000
        res_range = get_reserved_z_range(scroll, vid)
        if use_union:
            if res_range is not None:
                reserved_audits[key] = assert_crop_allowed(scroll, vid, int(lo_u[2]), int(hi_u[2]), purpose="sheet_switch_nonreserved")
            vol_union = read_ct_crop_concurrent(client, int(lo_u[2]), int(hi_u[2]), int(lo_u[1]), int(hi_u[1]), int(lo_u[0]), int(hi_u[0]))
            org_union = lo_u.astype(np.float64)
        else:
            vol_union = None
            org_union = None
            if res_range is not None:
                reserved_audits[key] = assert_crop_allowed(scroll, vid, int(lo_u[2]), int(hi_u[2]), purpose="sheet_switch_nonreserved")

        p_sc_base = _villa_scaled_params(vum)
        p_sc_base["reach_vox"] = max(p_sc_base["reach_vox"], int(np.ceil(135.0 / vum)))

        s_rows_j: dict[float, dict[str, list[dict[str, Any]]]] = {
            j: {"corrupted_input": [], "villa_scaled": [], "recto_snap": []} for j in jump_levels_um
        }

        for (idx_w, rr, cc, wh, ww), p_dense, act_step in zip(resolved_wins, dense_grids, actual_steps):
            wid = f"{key}_w{idx_w}"
            if use_union and vol_union is not None and org_union is not None:
                vol, org = vol_union, org_union
            else:
                lo_w = np.maximum(0, np.floor(p_dense.reshape(-1, 3).min(axis=0) - margin).astype(int))
                hi_w = np.minimum(sh_xyz, np.ceil(p_dense.reshape(-1, 3).max(axis=0) + margin).astype(int))
                if res_range is not None:
                    assert_crop_allowed(scroll, vid, int(lo_w[2]), int(hi_w[2]), purpose="sheet_switch_nonreserved")
                vol = read_ct_crop_concurrent(client, int(lo_w[2]), int(hi_w[2]), int(lo_w[1]), int(hi_w[1]), int(lo_w[0]), int(hi_w[0]))
                org = lo_w.astype(np.float64)
            ref_cfg = SnapConfig(voxel_um=vum, reach_um=60.0, w_prior=0.35)
            ref_res = snap_surface(p_dense, vol, org, ref_cfg)
            ref_xyz = ref_res.points_snapped
            ref_nrm = compute_smooth_normals(ref_xyz, np.ones(ref_xyz.shape[:2], dtype=bool), sigma_cells=3.0)

            # Clean-surface false-positive audit (zero injected pockets!)
            fp_mask = detect_sheet_switch_pockets(ref_xyz, ref_res.valid, vum, vol_zyx=vol, origin_xyz=org, paper_threshold=ref_res.paper_threshold)
            n_clean_v = max(int(ref_res.valid.sum()), 1)
            n_fp_v = int(fp_mask.sum())
            clean_fp_records.append(
                {
                    "window_id": wid,
                    "scroll_key": key,
                    "valid_vertices": n_clean_v,
                    "false_positive_vertices": n_fp_v,
                    "false_positive_rate": float(n_fp_v / n_clean_v),
                }
            )

            for j_um in jump_levels_um:
                corrupted, pocket_mask = inject_sheet_switch_pocket(
                    ref_xyz,
                    ref_nrm,
                    vum,
                    jump_um=j_um,
                    pocket_radius_frac=0.28,
                    drift_um=5.0,
                    seed=1000 * int(j_um) + 100 * s_idx + idx_w,
                )

                t0 = time.perf_counter()
                s_vs = ocs.snap_to_paper(corrupted, vol, org, p_sc_base)
                q_vs, st_vs, _, _ = ocs.recover(s_vs, s_vs.snapped, s_vs.state, s_vs.shift, p_sc_base)
                t_vs = time.perf_counter() - t0

                repair_cfg = SnapConfig(voxel_um=vum)
                t0 = time.perf_counter()
                rs = repair_sheet_switches(corrupted, vol, org, repair_cfg, max_edge_vox=2.0 * act_step)
                t_rs = time.perf_counter() - t0

                elig = s_vs.inside & ref_res.valid
                thr = float(s_vs.threshold)
                rec_tol_um = 15.0

                for name, pts_out, val_out, secs in [
                    ("corrupted_input", corrupted, elig, 0.0),
                    ("villa_scaled", q_vs, (st_vs > 0) & elig, t_vs),
                    ("recto_snap", rs.points_snapped, rs.valid & elig, t_rs),
                ]:
                    err_n_um = np.abs(np.einsum("ijk,ijk->ij", pts_out - ref_xyz, ref_nrm)) * vum
                    p_elig = pocket_mask & elig
                    p_deliv = p_elig & val_out
                    pocket_rmse_deliv_um = float(np.sqrt(np.mean(err_n_um[p_deliv] ** 2))) if p_deliv.any() else float("nan")
                    pocket_recovered_n = int(np.sum(err_n_um[p_deliv] <= rec_tol_um)) if p_deliv.any() else 0
                    full_err = np.where(val_out, err_n_um, np.abs(np.einsum("ijk,ijk->ij", corrupted - ref_xyz, ref_nrm)) * vum)
                    pocket_rmse_full_um = float(np.sqrt(np.mean(full_err[p_elig] ** 2)))
                    whole_rmse_full_um = float(np.sqrt(np.mean(full_err[elig] ** 2)))
                    pocket_recovery_rate = float(pocket_recovered_n / max(int(p_elig.sum()), 1))

                    m = evaluate_surface(
                        pts_out,
                        ref_xyz,
                        val_out,
                        elig,
                        ref_nrm,
                        vol,
                        org,
                        voxel_um=vum,
                        nominal_step_vox=act_step,
                        paper_threshold=thr,
                        edge_jump_factor=2.0,
                    )
                    row = {
                        "window_id": wid,
                        "scroll_key": key,
                        "scroll": scroll,
                        "voxel_um": vum,
                        "jump_um": float(j_um),
                        "method": name,
                        "pocket_vertices": int(p_elig.sum()),
                        "pocket_delivered_rate": float(p_deliv.sum() / max(int(p_elig.sum()), 1)),
                        "pocket_rmse_full_um": pocket_rmse_full_um,
                        "pocket_rmse_delivered_um": pocket_rmse_deliv_um if np.isfinite(pocket_rmse_deliv_um) else None,
                        "whole_rmse_full_um": whole_rmse_full_um,
                        "pocket_recovery_rate": pocket_recovery_rate,
                        "runtime_s": float(secs),
                        **m,
                    }
                    rows_by_jump[j_um][name].append(row)
                    s_rows_j[j_um][name].append(row)

                if idx_w == 0 and key in ("PHerc0139_2um", "PHerc0800_9um", "PHerc0211_9um"):
                    tag = f"{key}_{int(j_um)}um"
                    npz_payload[f"{tag}__err_in_um"] = (np.einsum("ijk,ijk->ij", corrupted - ref_xyz, ref_nrm) * vum).astype(np.float32)
                    npz_payload[f"{tag}__err_vs_um"] = (
                        np.where((st_vs > 0) & elig, np.einsum("ijk,ijk->ij", q_vs - ref_xyz, ref_nrm) * vum, np.nan)
                    ).astype(np.float32)
                    npz_payload[f"{tag}__err_rs_um"] = (
                        np.where(rs.valid & elig, np.einsum("ijk,ijk->ij", rs.points_snapped - ref_xyz, ref_nrm) * vum, np.nan)
                    ).astype(np.float32)
                    npz_payload[f"{tag}__pocket_mask"] = pocket_mask.astype(np.uint8)
                    npz_payload[f"{tag}__tex_ref"] = render_surface_texture(ref_xyz, elig, vol, org).astype(np.float32)
                    npz_payload[f"{tag}__tex_in"] = render_surface_texture(corrupted, elig, vol, org).astype(np.float32)
                    npz_payload[f"{tag}__tex_rs"] = render_surface_texture(rs.points_snapped, rs.valid & elig, vol, org).astype(np.float32)

                rc = s_rows_j[j_um]["corrupted_input"][-1]
                rv = s_rows_j[j_um]["villa_scaled"][-1]
                rr_row = s_rows_j[j_um]["recto_snap"][-1]
                _log(
                    f"  [{wid} @ {int(j_um)}um] IN rmse={rc['pocket_rmse_full_um']:.1f}um | "
                    f"VILLA rmse={rv['pocket_rmse_full_um']:.1f}um rec={rv['pocket_recovery_rate']:.2f} jumps={rv['long_edges']} | "
                    f"RECTO rmse={rr_row['pocket_rmse_full_um']:.1f}um rec={rr_row['pocket_recovery_rate']:.2f} jumps={rr_row['long_edges']}"
                )

        for j_um in jump_levels_um:
            jtag = f"{int(j_um)}um"
            per_scroll_by_jump[jtag][key] = {"voxel_um": vum, "windows": len(resolved_wins)}
            for name, rlist in s_rows_j[j_um].items():
                per_scroll_by_jump[jtag][key][name] = {
                    "pocket_rmse_full_um_mean": float(np.mean([r["pocket_rmse_full_um"] for r in rlist])),
                    "whole_rmse_full_um_mean": float(np.mean([r["whole_rmse_full_um"] for r in rlist])),
                    "pocket_recovery_rate_mean": float(np.mean([r["pocket_recovery_rate"] for r in rlist])),
                    "long_edges_total": int(sum(r["long_edges"] for r in rlist)),
                    "long_edge_rate_mean": float(np.mean([r["long_edge_rate"] for r in rlist])),
                    "sde_auto_p95_mean": float(np.mean([r["sde_auto_p95"] for r in rlist])),
                }

    # 3. Real natural stretched-edge / wrap-drift region on non-reserved PHerc1447_w062
    nat_result: dict[str, Any] = {}
    _log("\n=== NATURAL WRAP-DRIFT / STRETCHED-EDGE EVALUATION: PHerc1447_w062 (146,224,24,24) ===")
    m1447, _ = fetch_tifxyz_from_s3("PHerc1447/segments/20260928183145-w062/mesh/20260928183145-on-20250521151220-8.64um.tifxyz/")
    p_nat = m1447.coords_xyz()[146:170, 224:248].astype(np.float64)
    v_nat = m1447.valid_mask()[146:170, 224:248]
    p_nat_d = ocs.dense_grid(p_nat, ocs.grid_step(p_nat), 2.5)
    act_nat = float(ocs.grid_step(p_nat_d))
    lo_n = np.maximum(0, np.floor((p_nat.min((0, 1)) - 40) / 128).astype(int) * 128)
    hi_n = np.minimum(np.array([24297, 8343, 8343])[::-1], (np.floor((p_nat.max((0, 1)) + 40) / 128).astype(int) + 1) * 128)
    nat_audit = assert_crop_allowed("PHerc1447", "20250521151220", int(lo_n[2]), int(hi_n[2]), purpose="natural_jump_nonreserved")
    vol_n = read_ct_crop_concurrent(S3ZarrClient("PHerc1447/volumes/20250521151220-8.640um-1.2m-116keV-masked.zarr/"), int(lo_n[2]), int(hi_n[2]), int(lo_n[1]), int(hi_n[1]), int(lo_n[0]), int(hi_n[0]))
    org_n = lo_n.astype(np.float64)
    p_sc_n = _villa_scaled_params(8.640)
    s_nvs = ocs.snap_to_paper(p_nat_d, vol_n, org_n, p_sc_n)
    q_nvs, st_nvs, _, _ = ocs.recover(s_nvs, s_nvs.snapped, s_nvs.state, s_nvs.shift, p_sc_n)
    rs_nat = repair_sheet_switches(p_nat_d, vol_n, org_n, SnapConfig(voxel_um=8.640), max_edge_vox=2.0 * act_nat)
    elig_n = s_nvs.inside
    thr_n = float(s_nvs.threshold)
    nat_arms = {}
    for aname, pts_o, val_o in [
        ("raw_tifxyz", p_nat_d, elig_n),
        ("villa_scaled", q_nvs, (st_nvs > 0) & elig_n),
        ("recto_snap_repair", rs_nat.points_snapped, rs_nat.valid & elig_n),
    ]:
        nat_arms[aname] = evaluate_surface(
            pts_o, p_nat_d, val_o, elig_n, rs_nat.normals, vol_n, org_n,
            voxel_um=8.640, nominal_step_vox=act_nat, paper_threshold=thr_n, edge_jump_factor=2.0,
        )
        m_a = nat_arms[aname]
        _log(
            f"  [PHerc1447_natjump] {aname:18s}: deliv={m_a['delivery_rate']:.4f} "
            f"paper_cov={m_a['full_domain_paper_coverage']:.4f} jumps={m_a['long_edges']} "
            f"emax={m_a['edge_max_um']:.1f}um sde95={m_a['sde_auto_p95']:.2f}"
        )
    nat_result = {
        "segment": "PHerc1447/20260928183145-w062",
        "patch_rc_hw": [146, 224, 24, 24],
        "coarse_valid_ratio": float(v_nat.mean()),
        "reserved_audit": nat_audit,
        "detected_pocket_vertices": int(rs_nat.diagnostics.get("detected_pocket_vertices", 0)),
        "methods": nat_arms,
    }
    npz_payload["PHerc1447_natjump__tex_raw"] = render_surface_texture(p_nat_d, elig_n, vol_n, org_n).astype(np.float32)
    npz_payload["PHerc1447_natjump__tex_vs"] = render_surface_texture(q_nvs, (st_nvs > 0) & elig_n, vol_n, org_n).astype(np.float32)
    npz_payload["PHerc1447_natjump__tex_rs"] = render_surface_texture(rs_nat.points_snapped, rs_nat.valid & elig_n, vol_n, org_n).astype(np.float32)

    # Save per-jump JSONs + default 58um aliases
    aggregates: dict[str, Any] = {}
    for j_um in jump_levels_um:
        jtag = f"{int(j_um)}um"
        agg_j: dict[str, Any] = {}
        for name, rlist in rows_by_jump[j_um].items():
            agg_j[name] = {
                "n_windows": len(rlist),
                "n_volume_pairs": len({r["scroll_key"] for r in rlist}),
                "n_scrolls": len({r["scroll"] for r in rlist}),
                "pocket_rmse_full_um_mean": float(np.mean([r["pocket_rmse_full_um"] for r in rlist])),
                "whole_rmse_full_um_mean": float(np.mean([r["whole_rmse_full_um"] for r in rlist])),
                "pocket_recovery_rate_mean": float(np.mean([r["pocket_recovery_rate"] for r in rlist])),
                "delivery_rate_mean": float(np.mean([r["delivery_rate"] for r in rlist])),
                "long_edges_total": int(sum(r["long_edges"] for r in rlist)),
                "long_edge_rate_mean": float(np.mean([r["long_edge_rate"] for r in rlist])),
                "sde_auto_p95_mean": float(np.mean([r["sde_auto_p95"] for r in rlist])),
                "runtime_s_mean": float(np.mean([r["runtime_s"] for r in rlist])),
            }
            (out_dir / f"sheet_switch_{jtag}_{name}.json").write_text(json.dumps(rlist, indent=2) + "\n", encoding="utf-8")
            if j_um == 58.0:
                (out_dir / f"sheet_switch_{name}.json").write_text(json.dumps(rlist, indent=2) + "\n", encoding="utf-8")
        aggregates[jtag] = agg_j
        _log(f"\n=== AGGREGATE SHEET-SWITCH ({jtag}) ACROSS {len(SCROLL_SPECS)} VOLS / {len(rows_by_jump[j_um]['recto_snap'])} WINDOWS ===")
        for name in ("corrupted_input", "villa_scaled", "recto_snap"):
            a = agg_j[name]
            _log(
                f"  {name:16s}: pocket_rmse={a['pocket_rmse_full_um_mean']:5.1f}um whole_rmse={a['whole_rmse_full_um_mean']:4.1f}um "
                f"recovery={a['pocket_recovery_rate_mean']:.3f} deliv={a['delivery_rate_mean']:.3f} "
                f"jumps={a['long_edges_total']:5d} ({a['long_edge_rate_mean']:.4f}) sde95={a['sde_auto_p95_mean']:.2f}"
            )

    clean_fp_summary = {
        "n_windows": len(clean_fp_records),
        "false_positive_windows": int(sum(1 for r in clean_fp_records if r["false_positive_vertices"] > 0)),
        "false_positive_vertex_total": int(sum(r["false_positive_vertices"] for r in clean_fp_records)),
        "valid_vertex_total": int(sum(r["valid_vertices"] for r in clean_fp_records)),
        "false_positive_vertex_rate": float(
            sum(r["false_positive_vertices"] for r in clean_fp_records)
            / max(sum(r["valid_vertices"] for r in clean_fp_records), 1)
        ),
        "per_window": clean_fp_records,
    }
    _log(
        f"\nCLEAN-SURFACE FALSE POSITIVES: {clean_fp_summary['false_positive_windows']}/{clean_fp_summary['n_windows']} windows, "
        f"vertex_rate={clean_fp_summary['false_positive_vertex_rate']:.6f}"
    )

    np.savez_compressed(out_dir / "sheet_switch_arrays.npz", **npz_payload)

    summary = {
        "benchmark": "upgraded_sheet_switch_biharmonic_repair",
        "jump_levels_um": [float(j) for j in jump_levels_um],
        "recovery_tolerance_um": 15.0,
        "n_volume_pairs": len(SCROLL_SPECS),
        "n_scrolls": len({s["scroll"] for s in SCROLL_SPECS}),
        "n_windows_per_jump": len(rows_by_jump[58.0]["recto_snap"]),
        "reserved_audits": reserved_audits,
        "clean_false_positives": clean_fp_summary,
        "natural_drift_eval": nat_result,
        "aggregate": aggregates["58um"],
        "aggregates_by_jump": aggregates,
        "per_scroll": per_scroll_by_jump["58um"],
        "per_scroll_by_jump": per_scroll_by_jump,
    }
    (out_dir / "sheet_switch_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    (out_dir / "sheet_switch_bench.log").write_text("\n".join(log_lines) + "\n", encoding="utf-8")
    return summary


if __name__ == "__main__":
    run_benchmark()
