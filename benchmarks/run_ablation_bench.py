"""Benchmark: 6-Arm Component Ablation + Surface-Prediction Fusion + C99 vs NumPy Scaling.

Evaluates 24 real windows across all 8 scroll-volume pairs (7 scrolls, 1.129-9.362 um):
  1. argmax           : Per-ray unary argmin only (no DP, no Fejer projection)
  2. sgm_only         : Phase 1 4-direction SGM only (iters=0, no Red-Black Viterbi, no Stage 2)
  3. dp_2d_only       : Stage 1 full 2D DP (SGM + Red-Black Viterbi), NO Stage 2 subvoxel/Fejer
  4. no_ridge_log     : Full recto_snap with w_ridge=0.0 (intensity-only, no ridge LoG)
  5. no_focal_box     : Full recto_snap with focal_gamma=0.0 (focal-caustic bound disabled)
  6. full_recto_snap  : Complete default recto_snap pipeline

Plus on the 3 scrolls with public S3 `surface-prediction-zarr` volumes (PHerc0139_2um,
PHerc0800_9um, PHerc0211_9um; 9 windows, strictly non-reserved on eligible scrolls):
  7. recto_snap_plus_surfpred : Full recto_snap + neural surface-prediction fusion (w_surf_pred=0.8)

Plus Native C99 vs pure-NumPy runtime scaling across synthetic grids:
  64^2, 128^2, 256^2, 512^2 (K=121, dk_max=3, dp_iters=3, proj_max_iters=80).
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

from benchmarks.run_multiscroll_bench import SCROLL_SPECS, _find_valid_window  # noqa: E402
from recto_snap import (  # noqa: E402
    SnapConfig,
    compute_smooth_normals,
    evaluate_surface,
    is_native_core_available,
    read_ct_crop_concurrent,
    snap_surface,
)
from recto_snap.normal_field import otsu_nonzero_profiles, sample_normal_profiles  # noqa: E402
from recto_snap.ridge_energy import build_ridge_unary_energy  # noqa: E402
from recto_snap.solver import (  # noqa: E402
    compute_focal_curvature_box,
    project_lipschitz_box_polytope,
    solve_2d_lipschitz_dp,
)


SURFPRED_MAP: dict[str, str] = {
    "PHerc0139_2um": "PHerc0139/representations/predictions/surfaces/20260102150214-surface-20260203205514-surface-recto-2um-ps192-L0-th0.5.zarr/",
    "PHerc0800_9um": "PHerc0800/representations/predictions/surfaces/20250521135224-surface-20260413222639-surface-m7-L0-th0.2.zarr/",
    "PHerc0211_9um": "PHerc0211/representations/predictions/surfaces/20250821151803-surface-20260413222639-surface-m7-L0-th0.2.zarr/",
}


def _run_stage1_variant(
    p_dense: np.ndarray,
    vol: np.ndarray,
    org: np.ndarray,
    cfg: SnapConfig,
    mode: str,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float, float]:
    """Run argmax / sgm_only / dp_2d_only using exact recto_snap unary & DP building blocks."""
    t0 = time.perf_counter()
    v_mask = np.isfinite(p_dense).all(axis=-1)
    step_vox = float(ocs.grid_step(p_dense))
    nrm = compute_smooth_normals(p_dense, v_mask, sigma_cells=cfg.normal_smooth_cells)
    dt = cfg.dt_vox
    n_half = max(2, int(round(cfg.reach_vox / dt)))
    offsets = np.arange(-n_half, n_half + 1, dtype=np.float64) * dt
    reach_eff = float(offsets[-1])
    prof_sm, _, in_b = sample_normal_profiles(
        p_dense, nrm, v_mask, vol, org, offsets, smooth_sigma_samples=cfg.profile_smooth_samples
    )
    has_s = v_mask & in_b.any(axis=-1)
    thr = otsu_nonzero_profiles(prof_sm[in_b])
    lo_curv, hi_curv = compute_focal_curvature_box(p_dense, nrm, has_s, reach_eff, focal_gamma=cfg.focal_gamma)
    unary = build_ridge_unary_energy(
        prof_sm, in_b, offsets, thr, cfg, lower_bound_vox=lo_curv, upper_bound_vox=hi_curv
    )
    if mode == "argmax":
        best_k = np.argmin(unary, axis=-1)
    elif mode == "sgm_only":
        dk_max = cfg.discrete_lipschitz_steps(step_vox)
        best_k, _ = solve_2d_lipschitz_dp(
            unary, has_s, dk_max=dk_max, dt_vox=dt,
            lambda_l1=cfg.lambda_l1, lambda_l2=cfg.lambda_l2, iters=0,
        )
    elif mode == "dp_2d_only":
        dk_max = cfg.discrete_lipschitz_steps(step_vox)
        best_k, _ = solve_2d_lipschitz_dp(
            unary, has_s, dk_max=dk_max, dt_vox=dt,
            lambda_l1=cfg.lambda_l1, lambda_l2=cfg.lambda_l2, iters=cfg.dp_iters, damping=cfg.dp_damping,
        )
    else:
        raise ValueError(mode)
    d = offsets[best_k].astype(np.float64)
    q = np.where(has_s[..., None], p_dense + d[..., None] * nrm, p_dense).astype(np.float32).astype(np.float64)
    lim = np.array([vol.shape[2] - 1, vol.shape[1] - 1, vol.shape[0] - 1], dtype=np.float64)
    rel = q - org
    fin_v = has_s & ((rel >= 0.0) & (rel <= lim)).all(axis=-1)
    return q, fin_v, nrm, thr, time.perf_counter() - t0


def _benchmark_c99_scaling() -> list[dict[str, Any]]:
    """Measure exact C99 vs pure-NumPy kernel runtime scaling across 64^2..512^2."""
    rows: list[dict[str, Any]] = []
    rng = np.random.default_rng(20261225)
    k_len = 121
    dk = 3
    for side in (64, 128, 256, 512):
        u = rng.normal(0.0, 1.0, size=(side, side, k_len)).astype(np.float32)
        v = np.ones((side, side), dtype=bool)
        d_init = rng.uniform(-20.0, 20.0, size=(side, side)).astype(np.float64)

        # Warm-up small call on 64
        if side == 64:
            solve_2d_lipschitz_dp(u, v, dk, 1.0, 0.04, 0.008, iters=3, use_native=True)
            project_lipschitz_box_polytope(d_init, v, 3.0, 3.0, -60.0, 60.0, max_iters=80, use_native=True)

        t0 = time.perf_counter()
        k_c, _ = solve_2d_lipschitz_dp(u, v, dk, 1.0, 0.04, 0.008, iters=3, use_native=True)
        t_dp_c = time.perf_counter() - t0

        t0 = time.perf_counter()
        d_c, _ = project_lipschitz_box_polytope(d_init, v, 3.0, 3.0, -60.0, 60.0, max_iters=80, use_native=True)
        t_pr_c = time.perf_counter() - t0

        # Skip pure-NumPy 512^2 DP if huge? Measure 64/128/256 (and 512 proj only + 1-iter DP extrapolation or actual if quick)
        if side <= 256:
            t0 = time.perf_counter()
            k_n, _ = solve_2d_lipschitz_dp(u, v, dk, 1.0, 0.04, 0.008, iters=3, use_native=False)
            t_dp_n = time.perf_counter() - t0
            dp_mismatch = int(np.sum(k_c != k_n))
        else:
            t_dp_n = None
            dp_mismatch = None

        t0 = time.perf_counter()
        d_n, _ = project_lipschitz_box_polytope(d_init, v, 3.0, 3.0, -60.0, 60.0, max_iters=80, use_native=False)
        t_pr_n = time.perf_counter() - t0
        proj_max_diff = float(np.max(np.abs(d_c - d_n)))

        rows.append(
            {
                "grid_side": side,
                "n_vertices": side * side,
                "k_states": k_len,
                "dp_c99_s": t_dp_c,
                "dp_numpy_s": t_dp_n,
                "dp_speedup_x": (t_dp_n / t_dp_c) if (t_dp_n is not None and t_dp_c > 0) else None,
                "dp_k_mismatch": dp_mismatch,
                "proj_c99_s": t_pr_c,
                "proj_numpy_s": t_pr_n,
                "proj_speedup_x": t_pr_n / t_pr_c if t_pr_c > 0 else None,
                "proj_max_abs_diff": proj_max_diff,
            }
        )
    return rows


def run_benchmark() -> dict[str, Any]:
    out_dir = TRACK_ROOT / "results"
    out_dir.mkdir(parents=True, exist_ok=True)
    log_lines: list[str] = []

    def _log(msg: str) -> None:
        print(msg, flush=True)
        log_lines.append(msg)

    arms = ("argmax", "sgm_only", "dp_2d_only", "no_ridge_log", "no_focal_box", "full_recto_snap")
    rows_by_arm: dict[str, list[dict[str, Any]]] = {a: [] for a in arms}
    sp_subset_full: list[dict[str, Any]] = []
    sp_subset_fused: list[dict[str, Any]] = []
    reserved_audits: dict[str, Any] = {}

    for spec in SCROLL_SPECS:
        key = spec["key"]
        scroll = spec["scroll"]
        vid = spec["volume_id"]
        vum = float(spec["voxel_um"])
        dstep = float(spec["dense_step_vox"])
        margin = int(spec["margin_vox"])
        _log(f"\n=== ABLATION: {key} ({vum:.3f} um) ===")

        mesh, _ = fetch_tifxyz_from_s3(spec["tifxyz_path"])
        vm = mesh.valid_mask()
        client = S3ZarrClient(spec["zarr_path"])
        sh_xyz = np.array(client.level_info(0).shape[::-1], dtype=int)

        wins, dense_grids, act_steps = [], [], []
        for idx_w, (r_req, c_req, wh, ww) in enumerate(spec["windows"]):
            rr, cc = _find_valid_window(vm, r_req, c_req, wh, ww)
            win = mesh.coords_xyz()[rr : rr + wh, cc : cc + ww]
            pd = ocs.dense_grid(win, ocs.grid_step(win), dstep)
            act_steps.append(float(ocs.grid_step(pd)))
            wins.append((idx_w, rr, cc, wh, ww))
            dense_grids.append(pd)

        ap = np.concatenate([g.reshape(-1, 3) for g in dense_grids], axis=0)
        lo = np.maximum(0, np.floor(ap.min(axis=0) - margin).astype(int))
        hi = np.minimum(sh_xyz, np.ceil(ap.max(axis=0) + margin).astype(int))
        if get_reserved_z_range(scroll, vid) is not None:
            reserved_audits[key] = assert_crop_allowed(scroll, vid, int(lo[2]), int(hi[2]), purpose="ablation_nonreserved")

        vol = read_ct_crop_concurrent(client, int(lo[2]), int(hi[2]), int(lo[1]), int(hi[1]), int(lo[0]), int(hi[0]), max_workers=12)
        org = lo.astype(np.float64)

        vol_sp = None
        if key in SURFPRED_MAP:
            csp = S3ZarrClient(SURFPRED_MAP[key])
            vol_sp = read_ct_crop_concurrent(csp, int(lo[2]), int(hi[2]), int(lo[1]), int(hi[1]), int(lo[0]), int(hi[0]), max_workers=12)
            _log(f"  Loaded surface-prediction zarr crop: shape={vol_sp.shape} mean={vol_sp.mean():.2f}")

        cfg_full = SnapConfig(voxel_um=vum)
        cfg_noridge = SnapConfig(voxel_um=vum, w_ridge=0.0)
        cfg_nofocal = SnapConfig(voxel_um=vum, focal_gamma=0.0)

        for (idx_w, rr, cc, wh, ww), pd, act_step in zip(wins, dense_grids, act_steps):
            wid = f"{key}_w{idx_w}"
            elig = np.isfinite(pd).all(axis=-1)

            rs_full = snap_surface(pd, vol, org, cfg_full)
            nref = rs_full.normals
            thr = float(rs_full.paper_threshold)

            arm_outputs: list[tuple[str, np.ndarray, np.ndarray, float]] = []
            for mname in ("argmax", "sgm_only", "dp_2d_only"):
                q, v, _, _, dt = _run_stage1_variant(pd, vol, org, cfg_full, mname)
                arm_outputs.append((mname, q, v, dt))

            t0 = time.perf_counter()
            rs_nr = snap_surface(pd, vol, org, cfg_noridge)
            arm_outputs.append(("no_ridge_log", rs_nr.points_snapped, rs_nr.valid, time.perf_counter() - t0))

            t0 = time.perf_counter()
            rs_nf = snap_surface(pd, vol, org, cfg_nofocal)
            arm_outputs.append(("no_focal_box", rs_nf.points_snapped, rs_nf.valid, time.perf_counter() - t0))

            t0 = time.perf_counter()
            rs_f2 = snap_surface(pd, vol, org, cfg_full)
            arm_outputs.append(("full_recto_snap", rs_f2.points_snapped, rs_f2.valid, time.perf_counter() - t0))

            for aname, pts_o, val_o, secs in arm_outputs:
                m = evaluate_surface(
                    pts_o, pd, val_o & elig, elig, nref, vol, org,
                    voxel_um=vum, nominal_step_vox=act_step, paper_threshold=thr, edge_jump_factor=2.0,
                )
                row = {"window_id": wid, "scroll_key": key, "scroll": scroll, "voxel_um": vum, "method": aname, "runtime_s": float(secs), **m}
                rows_by_arm[aname].append(row)
                if aname == "full_recto_snap" and vol_sp is not None:
                    sp_subset_full.append(row)

            if vol_sp is not None:
                cfg_sp = SnapConfig(voxel_um=vum, w_surf_pred=0.8)
                t0 = time.perf_counter()
                rs_sp = snap_surface(pd, vol, org, cfg_sp, surface_pred_zyx=vol_sp, surface_pred_origin_xyz=org)
                dt_sp = time.perf_counter() - t0
                m_sp = evaluate_surface(
                    rs_sp.points_snapped, pd, rs_sp.valid & elig, elig, nref, vol, org,
                    voxel_um=vum, nominal_step_vox=act_step, paper_threshold=thr, edge_jump_factor=2.0,
                )
                sp_subset_fused.append({"window_id": wid, "scroll_key": key, "scroll": scroll, "voxel_um": vum, "method": "recto_snap_plus_surfpred", "runtime_s": float(dt_sp), **m_sp})

        _log(f"  [{key}] done 3 windows x 6 arms" + (" + surfpred" if vol_sp is not None else ""))

    agg: dict[str, Any] = {}
    _log("\n=== 6-ARM ABLATION AGGREGATE (24 WINDOWS / 8 VOLS / 7 SCROLLS) ===")
    for aname in arms:
        rlist = rows_by_arm[aname]
        agg[aname] = {
            "n_windows": len(rlist),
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
        (out_dir / f"ablation_{aname}.json").write_text(json.dumps(rlist, indent=2) + "\n", encoding="utf-8")
        a = agg[aname]
        _log(
            f"  {aname:18s}: cov={a['full_domain_paper_coverage_mean']:.4f} ridge={a['full_domain_ridge_coverage_mean']:.4f} "
            f"CT={a['ct_mean_mean']:.1f} jumps={a['long_edges_total']:6d} ({a['long_edge_rate_mean']:.4f}) "
            f"sde95={a['sde_auto_p95_mean']:.2f} flips={a['flipped_triangles_total']} coh={a['fiber_coherence_mean']:.3f}"
        )

    sp_agg: dict[str, Any] = {}
    if sp_subset_fused:
        (out_dir / "ablation_full_recto_snap_sp_subset.json").write_text(json.dumps(sp_subset_full, indent=2) + "\n", encoding="utf-8")
        (out_dir / "ablation_recto_snap_plus_surfpred.json").write_text(json.dumps(sp_subset_fused, indent=2) + "\n", encoding="utf-8")
        for label, rlist in [("full_recto_snap_sp_subset", sp_subset_full), ("recto_snap_plus_surfpred", sp_subset_fused)]:
            sp_agg[label] = {
                "n_windows": len(rlist),
                "ct_mean_mean": float(np.mean([r["ct_mean"] for r in rlist])),
                "full_domain_paper_coverage_mean": float(np.mean([r["full_domain_paper_coverage"] for r in rlist])),
                "full_domain_ridge_coverage_mean": float(np.mean([r["full_domain_ridge_coverage"] for r in rlist])),
                "long_edges_total": int(sum(r["long_edges"] for r in rlist)),
                "sde_auto_p95_mean": float(np.mean([r["sde_auto_p95"] for r in rlist])),
                "fiber_coherence_mean": float(np.mean([r["fiber_coherence_mean"] for r in rlist])),
            }
        _log("\n=== SURFACE-PREDICTION FUSION SUBSET (PHerc0139_2um, PHerc0800_9um, PHerc0211_9um; 9 WINDOWS) ===")
        for label, a in sp_agg.items():
            _log(
                f"  {label:28s}: cov={a['full_domain_paper_coverage_mean']:.4f} ridge={a['full_domain_ridge_coverage_mean']:.4f} "
                f"CT={a['ct_mean_mean']:.1f} jumps={a['long_edges_total']} sde95={a['sde_auto_p95_mean']:.2f}"
            )

    _log("\n=== C99 vs PURE-NUMPY SCALING BENCHMARK (64^2..512^2, K=121) ===")
    scaling = _benchmark_c99_scaling()
    for r in scaling:
        sp_dp = f"{r['dp_speedup_x']:.1f}x" if r["dp_speedup_x"] else "n/a"
        _log(
            f"  {r['grid_side']:3d}^2 ({r['n_vertices']:6d}v): DP c99={r['dp_c99_s']:.3f}s np={r['dp_numpy_s'] or -1:.3f}s ({sp_dp}) mismatch={r['dp_k_mismatch']} | "
            f"PROJ c99={r['proj_c99_s']:.4f}s np={r['proj_numpy_s']:.4f}s ({r['proj_speedup_x']:.1f}x) diff={r['proj_max_abs_diff']:.2e}"
        )

    summary = {
        "benchmark": "6_arm_ablation_surfpred_and_c99_scaling",
        "native_core_available": bool(is_native_core_available()),
        "n_windows": len(rows_by_arm["full_recto_snap"]),
        "n_volume_pairs": len(SCROLL_SPECS),
        "n_scrolls": len({s["scroll"] for s in SCROLL_SPECS}),
        "reserved_audits": reserved_audits,
        "ablation_aggregate": agg,
        "surfpred_fusion_subset": sp_agg,
        "c99_vs_numpy_scaling": scaling,
    }
    (out_dir / "ablation_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    (out_dir / "ablation_bench.log").write_text("\n".join(log_lines) + "\n", encoding="utf-8")
    return summary


if __name__ == "__main__":
    run_benchmark()
