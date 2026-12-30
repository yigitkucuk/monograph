"""Universal `refine_external_tifxyz_stack` A/B benchmark on real SpiraFolia 0.5.0 surfaces.

SpiraFolia explicitly states it never reads the CT volume ("It can only connect what the
prediction shows; it does not look at the CT itself"). This benchmark applies our
zero-retraining CT-guided ``refine_external_tifxyz_stack`` (``recto_snap/external_refiner.py``)
directly to real published ``SpiraFolia 0.5.0`` surfaces cached under
``.vesuvius-cache/community_eval/spirafolia/``:

  - (a) ``PHercParis4`` ``z=13824..14592`` (strictly public, ``is_eligible_scroll == False``):
        12 consecutive primary turns ``w088_0..w099_0`` (including hero turn ``w094_0``!) at
        ``level=2`` (``9.60 um``). Measures before/after ``ct_paper_cov``, ``ct_mean``,
        ``halo_ghost_count``, ``f_smooth``, ``long_edges``, ``jacobian_flips``,
        ``collision_count`` / ``collision_rate_pct``, ``sde_median``, ``ink3d r4/r6/r10``
        (with 10-60 vox transverse chance shifts + cluster CIs), and ``wall_s``.
  - (b) ``PHerc0139`` ``z=4864..5888`` (middle 1,024-slice slab of ``z=3072..7936``,
        strictly ``geometry_only=True``, ZERO ink access!): 10 consecutive primary turns
        ``w047_0..w056_0`` at ``level=0`` (``9.362 um``). Measures before/after
        ``ct_paper_cov``, ``ct_mean``, ``halo_ghost_count``, ``f_smooth``, ``long_edges``,
        ``jacobian_flips``, ``collision_count`` / ``collision_rate_pct``, ``sde_median``,
        and ``wall_s``.

Writes honest unedited before/after numbers (no cherry-picking) to
``results/external_refiner_spirafolia_v62_summary.json``.

Usage:
    /Users/yigitkucuk/Documents/marrow/.vesuvius-cache/venv/bin/python \
        benchmarks/run_external_refiner_spirafolia_bench.py --dry-run
    /Users/yigitkucuk/Documents/marrow/.vesuvius-cache/venv/bin/python \
        benchmarks/run_external_refiner_spirafolia_bench.py
"""

from __future__ import annotations

import argparse
import gc
import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
from scipy.spatial import cKDTree

TRACK_ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = TRACK_ROOT / "results"
if str(TRACK_ROOT) not in sys.path:
    sys.path.insert(0, str(TRACK_ROOT))
if str(TRACK_ROOT / "benchmarks") not in sys.path:
    sys.path.insert(0, str(TRACK_ROOT / "benchmarks"))

import run_community_h2h_bench as h2h  # noqa: E402
from recto_snap._standalone_io import S3ZarrClient, TifxyzMesh, is_eligible_scroll  # noqa: E402
from recto_snap.external_refiner import (  # noqa: E402
    ExternalRefineConfig,
    load_external_tifxyz,
    refine_external_tifxyz_stack,
)

CACHE_ROOT = Path("/Users/yigitkucuk/Documents/marrow/.vesuvius-cache/community_eval")
SF_P4_DIR = (
    CACHE_ROOT
    / "spirafolia/PHercParis4-z13824-14592/foliation-0.5.0-PHercParis4-z13824-14592/surfaces"
)
SF_P139_DIR = (
    CACHE_ROOT
    / "spirafolia/PHerc0139-z3072-7936/foliation-0.5.0-PHerc0139-z3072-7936/surfaces"
)

P4_CT_ZARR = "PHercParis4/volumes/20260411134726-2.400um-0.2m-78keV-masked.zarr/"
P4_INK_ZARR = "PHercParis4/representations/predictions/ink-3d/20260411134726-ink3d-20260428123845-v3-78k-fullsup.zarr/"
P139_CT_ZARR = "PHerc0139/volumes/20250728140407-9.362um-1.2m-113keV-masked.zarr/"

P4_TURNS = [f"w{t:03d}_0" for t in range(88, 100)]  # 12 consecutive turns incl. w094_0
P139_TURNS = [f"w{t:03d}_0" for t in range(47, 57)]  # 10 consecutive turns
P139_Z_CROP = (4864, 5888)  # 1,024 slices centered on middle slab of z=3072..7936

OUT_JSON = RESULTS_DIR / "external_refiner_spirafolia_v62_summary.json"


def _crop_mesh_z(mesh: TifxyzMesh, z_lo: int, z_hi: int) -> TifxyzMesh:
    """Crop an external TifxyzMesh to rows intersecting ``[z_lo, z_hi)``."""
    v = mesh.valid_mask()
    keep = v & (mesh.z >= float(z_lo)) & (mesh.z < float(z_hi))
    if not keep.any():
        return mesh
    rr = np.flatnonzero(keep.any(axis=1))
    cc = np.flatnonzero(keep.any(axis=0))
    rs = slice(int(rr[0]), int(rr[-1]) + 1)
    cs = slice(int(cc[0]), int(cc[-1]) + 1)
    m_sub = np.where(keep[rs, cs], 255, 0).astype(np.uint8)
    x_sub = np.where(keep[rs, cs], mesh.x[rs, cs], -1.0).astype(np.float32)
    y_sub = np.where(keep[rs, cs], mesh.y[rs, cs], -1.0).astype(np.float32)
    z_sub = np.where(keep[rs, cs], mesh.z[rs, cs], -1.0).astype(np.float32)
    meta = dict(mesh.meta)
    meta["z_crop_l0"] = [int(z_lo), int(z_hi)]
    return TifxyzMesh(x=x_sub, y=y_sub, z=z_sub, mask=m_sub, meta=meta)


def _summarize_stack(res_dict: dict[str, Any], *, elapsed_s: float) -> dict[str, Any]:
    results = res_dict["results"]
    b_list = [r.before_metrics for r in results]
    a_list = [r.after_metrics for r in results]
    tot_vb = int(sum(int(m["valid_vertices"]) for m in b_list))
    tot_va = int(sum(int(m["valid_vertices"]) for m in a_list))
    tot_cb = int(res_dict["total_collisions_before"])
    tot_ca = int(res_dict["total_collisions_after"])
    tot_hb = int(sum(int(m.get("halo_ghost_count", 0)) for m in b_list))
    tot_ha = int(sum(int(m.get("halo_ghost_count", 0)) for m in a_list))
    tot_fsb = int(res_dict["total_f_smooth_before"])
    tot_fsa = int(res_dict["total_f_smooth_after"])
    tot_leb = int(sum(int(m.get("long_edges", 0)) for m in b_list))
    tot_lea = int(sum(int(m.get("long_edges", 0)) for m in a_list))
    tot_jb = int(sum(int(m.get("jacobian_flips", 0)) for m in b_list))
    tot_ja = int(sum(int(m.get("jacobian_flips", 0)) for m in a_list))

    def _wmean(items: list[dict[str, Any]], key: str) -> float | None:
        vals = [(float(m[key]), float(m["valid_vertices"])) for m in items if m.get(key) is not None and m["valid_vertices"] > 0]
        if not vals:
            return None
        return float(sum(v * w for v, w in vals) / max(sum(w for _, w in vals), 1.0))

    b_cov = _wmean(b_list, "ct_paper_cov")
    a_cov = _wmean(a_list, "ct_paper_cov")
    b_ct = _wmean(b_list, "ct_mean")
    a_ct = _wmean(a_list, "ct_mean")
    b_sde = _wmean(b_list, "sde_median")
    a_sde = _wmean(a_list, "sde_median")
    b_str = _wmean(b_list, "stretch_gt10_frac")
    a_str = _wmean(a_list, "stretch_gt10_frac")
    b_r_pct = 100.0 * tot_cb / max(tot_vb, 1)
    a_r_pct = 100.0 * tot_ca / max(tot_va, 1)

    per_turn = []
    for r in results:
        nm = str(r.mesh.meta.get("name", "?"))
        bm, am = r.before_metrics, r.after_metrics
        per_turn.append(
            {
                "turn": nm,
                "valid_before": int(bm["valid_vertices"]),
                "valid_after": int(am["valid_vertices"]),
                "ct_paper_cov_before": round(float(bm["ct_paper_cov"]), 4),
                "ct_paper_cov_after": round(float(am["ct_paper_cov"]), 4),
                "ct_mean_before": round(float(bm["ct_mean"]), 2),
                "ct_mean_after": round(float(am["ct_mean"]), 2),
                "halo_ghost_before": int(bm.get("halo_ghost_count", 0)),
                "halo_ghost_after": int(am.get("halo_ghost_count", 0)),
                "f_smooth_before": int(bm["f_smooth"]),
                "f_smooth_after": int(am["f_smooth"]),
                "collision_before": int(bm["collision_count"]),
                "collision_after": int(am["collision_count"]),
                "certificate_mean_after": round(float(am.get("certificate_mean", 0.0)), 4),
            }
        )

    return {
        "n_turns": len(results),
        "wall_s": round(float(elapsed_s), 2),
        "before": {
            "total_valid_vertices": tot_vb,
            "ct_paper_cov": round(b_cov, 4) if b_cov is not None else None,
            "ct_mean": round(b_ct, 2) if b_ct is not None else None,
            "halo_ghost_count": tot_hb,
            "f_smooth": tot_fsb,
            "long_edges": tot_leb,
            "jacobian_flips": tot_jb,
            "collision_count": tot_cb,
            "collision_rate_pct": round(b_r_pct, 4),
            "sde_median": round(b_sde, 5) if b_sde is not None else None,
            "stretch_gt10_frac": round(b_str, 4) if b_str is not None else None,
        },
        "after": {
            "total_valid_vertices": tot_va,
            "ct_paper_cov": round(a_cov, 4) if a_cov is not None else None,
            "ct_mean": round(a_ct, 2) if a_ct is not None else None,
            "halo_ghost_count": tot_ha,
            "f_smooth": tot_fsa,
            "long_edges": tot_lea,
            "jacobian_flips": tot_ja,
            "collision_count": tot_ca,
            "collision_rate_pct": round(a_r_pct, 4),
            "sde_median": round(a_sde, 5) if a_sde is not None else None,
            "stretch_gt10_frac": round(a_str, 4) if a_str is not None else None,
            "mean_certificate": round(float(res_dict["mean_certificate_after"]), 4),
        },
        "deltas": {
            "ct_paper_cov_pp": round(100.0 * (a_cov - b_cov), 2) if (a_cov is not None and b_cov is not None) else None,
            "ct_mean": round(a_ct - b_ct, 2) if (a_ct is not None and b_ct is not None) else None,
            "halo_ghost_count": tot_ha - tot_hb,
            "f_smooth": tot_fsa - tot_fsb,
            "collision_count": tot_ca - tot_cb,
            "collision_rate_pp": round(a_r_pct - b_r_pct, 4),
            "valid_retention_pct": round(100.0 * tot_va / max(tot_vb, 1), 2),
        },
        "per_turn": per_turn,
    }


def _eval_p4_ink3d_ab(
    meshes_before: list[TifxyzMesh],
    res_dict: dict[str, Any],
    *,
    max_ink_pts: int = 80_000,
) -> dict[str, Any]:
    """Evaluate PHercParis4 ink-3d r4/r6/r10 recall before vs after refinement (strictly public)."""
    if is_eligible_scroll("PHercParis4"):
        raise RuntimeError("Safety refusal: PHercParis4 unexpectedly marked eligible!")

    # Surface vertices in (z, y, x) order
    b_pts = np.concatenate([m.coords_xyz()[m.valid_mask()][:, ::-1] for m in meshes_before], axis=0).astype(np.float32)
    a_pts = np.concatenate(
        [r.points_xyz[r.valid][:, ::-1] for r in res_dict["results"] if r.valid.any()],
        axis=0,
    ).astype(np.float32)
    t_b = cKDTree(b_pts)
    t_a = cKDTree(a_pts)

    # Bound box around loaded w088..w099 turns (keep ink3d box within 256 MB cap!)
    # Center 192x1024x1024 box on an actual vertex of the middle turn (avoiding hollow scroll core)
    ink_c = S3ZarrClient(P4_INK_ZARR, max_memory_bytes=256 * 1024 * 1024)
    sh = ink_c.level_info(2).shape
    mid_res = res_dict["results"][len(res_dict["results"]) // 2]
    mid_pts = mid_res.points_xyz[mid_res.valid][:, ::-1] if mid_res.valid.any() else b_pts
    anchor = mid_pts[len(mid_pts) // 2]
    z_mid = int(anchor[0])
    y_med = int(anchor[1])
    x_med = int(anchor[2])
    z0, z1 = max(0, z_mid - 96), min(sh[0], z_mid + 96)
    y0, y1 = max(0, y_med - 512), min(sh[1], y_med + 512)
    x0, x1 = max(0, x_med - 512), min(sh[2], x_med + 512)
    ink_vol = ink_c.read_3d_box(z0, z1, y0, y1, x0, x1, level=2)
    zz, yy, xx = np.nonzero(ink_vol >= 128)
    ink_pts = np.stack([zz + z0, yy + y0, xx + x0], axis=-1).astype(np.float64)
    if not len(ink_pts):
        return {"status": "no_ink_in_box", "box_l2_zyx": [z0, z1, y0, y1, x0, x1]}

    # Restrict to ink points near the loaded 12-turn stack (within 12 vox of BEFORE or AFTER union)
    db0 = t_b.query(ink_pts, distance_upper_bound=12.0, workers=4)[0]
    da0 = t_a.query(ink_pts, distance_upper_bound=12.0, workers=4)[0]
    near_stack = np.isfinite(db0) | np.isfinite(da0)
    ink_sub = ink_pts[near_stack]
    db = db0[near_stack]
    da = da0[near_stack]
    if len(ink_sub) > max_ink_pts:
        sel = np.random.default_rng(0).choice(len(ink_sub), max_ink_pts, replace=False)
        ink_sub, db, da = ink_sub[sel], db[sel], da[sel]

    if not len(ink_sub):
        return {"status": "no_ink_near_turns", "box_l2_zyx": [z0, z1, y0, y1, x0, x1], "n_ink_box": int(len(ink_pts))}

    ch_pts = h2h.chance_shift_points(ink_sub, None, seed=1)
    dcb = t_b.query(ch_pts, distance_upper_bound=12.0, workers=4)[0]
    dca = t_a.query(ch_pts, distance_upper_bound=12.0, workers=4)[0]
    grp = (ink_sub[:, 0] // 32.0).astype(np.int32)

    def _stats(d_arr: np.ndarray, dc_arr: np.ndarray) -> dict[str, Any]:
        return {
            "r4_pct": round(100.0 * float((d_arr <= 4.0).mean()), 2),
            "r6_pct": round(100.0 * float((d_arr <= 6.0).mean()), 2),
            "r10_pct": round(100.0 * float((d_arr <= 10.0).mean()), 2),
            "chance_r4_pct": round(100.0 * float((dc_arr <= 4.0).mean()), 2),
            "chance_r6_pct": round(100.0 * float((dc_arr <= 6.0).mean()), 2),
            "chance_r10_pct": round(100.0 * float((dc_arr <= 10.0).mean()), 2),
            "ci_r4": h2h.bootstrap_group_ci(d_arr <= 4.0, grp, n_resamples=1000),
            "median_dist_vox": round(float(np.median(d_arr[np.isfinite(d_arr)])), 3) if np.isfinite(d_arr).any() else None,
        }

    sb = _stats(db, dcb)
    sa = _stats(da, dca)
    return {
        "status": "ok",
        "box_l2_zyx": [z0, z1, y0, y1, x0, x1],
        "n_ink_box": int(len(ink_pts)),
        "n_ink_near_stack_12vox": int(len(ink_sub)),
        "before": sb,
        "after": sa,
        "delta_r4_pp": round(sa["r4_pct"] - sb["r4_pct"], 2),
        "delta_r6_pp": round(sa["r6_pct"] - sb["r6_pct"], 2),
        "delta_r10_pp": round(sa["r10_pct"] - sb["r10_pct"], 2),
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--out", type=Path, default=OUT_JSON)
    ap.add_argument("--skip-p4", action="store_true")
    ap.add_argument("--skip-p139", action="store_true")
    args = ap.parse_args()

    plan = {
        "schema": "external_refiner_spirafolia_v62_summary",
        "phercparis4": {
            "dir": str(SF_P4_DIR),
            "turns": P4_TURNS,
            "level": 2,
            "voxel_um": 9.60,
            "eligible_grand_prize": bool(is_eligible_scroll("PHercParis4")),
            "ink_eval": True,
        },
        "pherc0139": {
            "dir": str(SF_P139_DIR),
            "turns": P139_TURNS,
            "z_crop_l0": list(P139_Z_CROP),
            "level": 0,
            "voxel_um": 9.362,
            "geometry_only": True,
            "ink_eval": False,
        },
        "out": str(args.out),
    }
    if args.dry_run:
        print(json.dumps({"dry_run": True, **plan}, indent=2))
        return 0

    out: dict[str, Any] = {
        "schema": "external_refiner_spirafolia_v62_summary",
        "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "source_claim": (
            "SpiraFolia 0.5.0 published surfaces (never read CT directly). "
            "Refined zero-retraining by recto_snap.external_refiner.refine_external_tifxyz_stack."
        ),
        "plan": plan,
    }

    if not args.skip_p4:
        if is_eligible_scroll("PHercParis4"):
            raise RuntimeError("Safety refusal: PHercParis4 unexpectedly marked eligible!")
        print(f"[p4] Loading {len(P4_TURNS)} SpiraFolia 0.5.0 turns incl. w094_0...", flush=True)
        p4_meshes = [load_external_tifxyz(SF_P4_DIR / nm) for nm in P4_TURNS if (SF_P4_DIR / nm).is_dir()]
        t0 = time.perf_counter()
        p4_cfg = ExternalRefineConfig(
            voxel_um=9.60,
            geometry_only=True,
            enforce_non_reserved=False,
            max_cache_mb=256.0,
            max_workers=8,
        )
        p4_res = refine_external_tifxyz_stack(
            p4_meshes,
            P4_CT_ZARR,
            cfg=p4_cfg,
            level=2,
            scroll="PHercParis4",
            volume_id="20260411134726",
            ink_source=None,
            purpose="external_refiner_spirafolia_p4_ab",
        )
        p4_wall = time.perf_counter() - t0
        p4_sum = _summarize_stack(p4_res, elapsed_s=p4_wall)
        print(
            f"  [p4] done in {p4_wall:.1f}s | ct_cov {p4_sum['before']['ct_paper_cov']}->{p4_sum['after']['ct_paper_cov']} "
            f"| halo {p4_sum['before']['halo_ghost_count']}->{p4_sum['after']['halo_ghost_count']} "
            f"| f_sm {p4_sum['before']['f_smooth']}->{p4_sum['after']['f_smooth']} "
            f"| coll {p4_sum['before']['collision_count']}->{p4_sum['after']['collision_count']}",
            flush=True,
        )
        print("  [p4] evaluating ink-3d r4/r6/r10 (public PHercParis4)...", flush=True)
        p4_sum["ink3d_recall"] = _eval_p4_ink3d_ab(p4_meshes, p4_res)
        print(f"  [p4] ink3d: {p4_sum['ink3d_recall'].get('before')} -> {p4_sum['ink3d_recall'].get('after')}", flush=True)
        out["phercparis4_z13824_14592"] = p4_sum
        del p4_res, p4_meshes
        gc.collect()

    if not args.skip_p139:
        print(f"[p139] Loading {len(P139_TURNS)} SpiraFolia 0.5.0 turns (crop z={P139_Z_CROP}, geometry_only=True)...", flush=True)
        p139_meshes = [
            _crop_mesh_z(load_external_tifxyz(SF_P139_DIR / nm), P139_Z_CROP[0], P139_Z_CROP[1])
            for nm in P139_TURNS
            if (SF_P139_DIR / nm).is_dir()
        ]
        t0 = time.perf_counter()
        p139_cfg = ExternalRefineConfig(
            voxel_um=9.362,
            geometry_only=True,
            enforce_non_reserved=True,
            max_cache_mb=256.0,
            max_workers=8,
        )
        p139_res = refine_external_tifxyz_stack(
            p139_meshes,
            P139_CT_ZARR,
            cfg=p139_cfg,
            level=0,
            scroll="PHerc0139",
            volume_id="20250728140407",
            ink_source=None,
            purpose="external_refiner_spirafolia_p139_geometry",
        )
        p139_wall = time.perf_counter() - t0
        p139_sum = _summarize_stack(p139_res, elapsed_s=p139_wall)
        p139_sum["geometry_only"] = True
        p139_sum["ink_detection_performed"] = False
        p139_sum["z_crop_l0"] = list(P139_Z_CROP)
        print(
            f"  [p139] done in {p139_wall:.1f}s | ct_cov {p139_sum['before']['ct_paper_cov']}->{p139_sum['after']['ct_paper_cov']} "
            f"| ct_mean {p139_sum['before']['ct_mean']}->{p139_sum['after']['ct_mean']} "
            f"| halo {p139_sum['before']['halo_ghost_count']}->{p139_sum['after']['halo_ghost_count']} "
            f"| f_sm {p139_sum['before']['f_smooth']}->{p139_sum['after']['f_smooth']} "
            f"| coll {p139_sum['before']['collision_count']}->{p139_sum['after']['collision_count']}",
            flush=True,
        )
        out["pherc0139_z4864_5888"] = p139_sum
        del p139_res, p139_meshes
        gc.collect()

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out, indent=2) + "\n")
    print(f"[done] Wrote {args.out}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
