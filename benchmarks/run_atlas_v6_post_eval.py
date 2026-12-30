"""Post-Atlas ScrollFoliate v6.0 evaluation & aggregation CLI (Tasks #1/#2a/#3b prep).

Ready to execute as soon as GCP Atlas GCS archives (`sfv6-atlas-00`) are downloaded locally.
Reuses the calibrated verbatim community scorers from ``benchmarks/run_community_h2h_bench.py``
and enforces fail-closed Grand Prize reserved-region compliance (zero ink detection on any
eligible Grand Prize scroll).

Modes:
  - ``--mode full-scroll-h2h``: Whole-scroll PHerc0139 (z=3072..7936, 1M exact half-node pts,
      19 slabs) and PHercParis4 unseen heights (z=13824..14592 & z=15232..16000) with
      calibrated SpiraFolia + sheetwalk + KOLLEMA v1.2 + dense ink3d r4/r6/r10 scorers.
  - ``--mode cert-fp``: Whole-scroll PHerc0332 (239 pairs) & PHerc1451 (425 pairs)
      ``certificate.tif`` fibre-FP rates vs sheetwalk 1.1.0 (66.67% / 60.27% FP).
  - ``--mode p4-zero-click-greek``: Feeds downloaded zero-click whole-scroll PHercParis4
      windings (strictly public, ``is_eligible_scroll('PHercParis4') == False``) into
      ``refine_surface_coarse_to_fine`` (L2->L1) + ``ink-3d`` (and optional live
      ``argus-v3.pth``, depth-reversed 19..03), saving NPZ + JSON for Figure 19.
  - ``--mode aggregate-atlas``: Scans downloaded GCS ``*/.complete.json``, ``*/stats.json``,
      and ``*/SHA256SUMS``, optionally verifies archive SHA256s, audits 100%
      ``geometry_only=True`` compliance, and writes ``results/atlas_v6_summary.json``.

All 4 modes support ``--dry-run``. ZERO gcloud commands are ever invoked.
"""
from __future__ import annotations

import argparse
import gc
import gzip
import hashlib
import json
import statistics
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
import tifffile
from scipy.spatial import cKDTree

TRACK_ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = TRACK_ROOT / "results"
if str(TRACK_ROOT) not in sys.path:
    sys.path.insert(0, str(TRACK_ROOT))
if str(TRACK_ROOT / "benchmarks") not in sys.path:
    sys.path.insert(0, str(TRACK_ROOT / "benchmarks"))

import run_community_h2h_bench as h2h  # noqa: E402
from recto_snap import (  # noqa: E402
    MultiscaleRefineConfig,
    compute_smooth_normals,
    compute_surface_area_cm2,
    refine_surface_coarse_to_fine,
)
from recto_snap._standalone_io import S3ZarrClient, is_eligible_scroll  # noqa: E402
from recto_snap.isosurface import count_smooth_normal_flips  # noqa: E402

CACHE_ROOT = Path("/Users/yigitkucuk/Documents/marrow/.vesuvius-cache/community_eval")
SCORER_CAL_JSON = CACHE_ROOT / "scorer_calibration.json"
P4_RIVALS_JSON = CACHE_ROOT / "p4_unseen_rivals.json"
KOLLEMA_CSV_GZ = CACHE_ROOT / "kollema/pairs.csv.gz"
ARGUS_V3_PTH = CACHE_ROOT / "argus_v3/argus-v3.pth"
VILLA_SRC = Path("/Users/yigitkucuk/Documents/marrow/.vesuvius-cache/villa/vesuvius/src")

P4_CT_ZARR = "PHercParis4/volumes/20260411134726-2.400um-0.2m-78keV-masked.zarr/"
P4_INK_ZARR = "PHercParis4/representations/predictions/ink-3d/20260411134726-ink3d-20260428123845-v3-78k-fullsup.zarr/"
P4_UNSEEN_RANGES = (("z13824_14592", (13824, 14592)), ("z15232_16000", (15232, 16000)))
P4_SLAB_OFFSETS_UM = np.array([-18.0, -9.0, 0.0, 9.0, 18.0], dtype=np.float64)


def _resolve_bundle_dir(bundle_dir: Path | None) -> Path | None:
    """Resolve ``<scroll>/``, ``<scroll>/<scroll>/``, or ``<scroll>/extracted/<scroll>/``."""
    if bundle_dir is None:
        return None
    p = Path(bundle_dir)
    if (p / "windings").is_dir() or (p / "relative_windings.json").exists():
        return p
    for cand in (p / p.name, p / "extracted" / p.name):
        if (cand / "windings").is_dir() or (cand / "relative_windings.json").exists():
            return cand
    return p


def _detect_input_scale(bundle_dir: Path | None, override: float | None = None) -> float:
    """Return coordinate scale factor to reach base m7-native frame.

    ``whole_scroll.unwrap_whole_scroll`` already multiplies exported coordinates by
    ``coord_scale_to_base`` before writing ``tifxyz`` files (see ``whole_scroll.py``),
    so ScrollFoliate Atlas bundles are already in the base frame (scale 1.0) unless
    explicitly overridden via ``--input-scale``.
    """
    if override is not None:
        return float(override)
    bundle_dir = _resolve_bundle_dir(bundle_dir)
    if bundle_dir is not None and bundle_dir.exists():
        for name in ("stats.json", "bundle_manifest.json", "manifest.json"):
            p = bundle_dir / name
            if p.exists():
                try:
                    data = json.loads(p.read_text())
                except json.JSONDecodeError:
                    continue
                if "output_coord_scale" in data and data["output_coord_scale"] is not None:
                    return float(data["output_coord_scale"])
    return 1.0


def _assert_public_p4() -> None:
    if is_eligible_scroll("PHercParis4"):
        raise RuntimeError("Safety refusal: PHercParis4 unexpectedly marked eligible for Grand Prize!")


def _load_p4_kollema_pairs(z_lo: int, z_hi: int, max_pairs: int = 50_000) -> dict[str, np.ndarray]:
    if not KOLLEMA_CSV_GZ.exists():
        return {"pa": np.zeros((0, 3)), "pb": np.zeros((0, 3)), "apart": np.zeros(0, dtype=np.int32)}
    pa, pb, ap = [], [], []
    with gzip.open(KOLLEMA_CSV_GZ, "rt") as f:
        hdr = f.readline().strip().split(",")
        i_p = hdr.index("part")
        i_ap = hdr.index("apart")
        iza, iya, ixa = hdr.index("za"), hdr.index("ya"), hdr.index("xa")
        izb, iyb, ixb = hdr.index("zb"), hdr.index("yb"), hdr.index("xb")
        for line in f:
            if not line.startswith("PHercParis4,"):
                continue
            cols = line.rstrip("\n").split(",")
            if cols[i_p] != "PHercParis4":
                continue
            za, zb = float(cols[iza]), float(cols[izb])
            if z_lo <= za < z_hi and z_lo <= zb < z_hi:
                pa.append([za, float(cols[iya]), float(cols[ixa])])
                pb.append([zb, float(cols[iyb]), float(cols[ixb])])
                ap.append(int(cols[i_ap]))
                if len(ap) >= max_pairs:
                    break
    if not ap:
        return {"pa": np.zeros((0, 3)), "pb": np.zeros((0, 3)), "apart": np.zeros(0, dtype=np.int32)}
    return {
        "pa": np.asarray(pa, dtype=np.float64),
        "pb": np.asarray(pb, dtype=np.float64),
        "apart": np.asarray(ap, dtype=np.int32),
    }


def _eval_p4_kollema_and_ink3d(
    p4_dir: Path,
    z_lo: int,
    z_hi: int,
    *,
    input_scale: float = 1.0,
    max_ink_pts: int = 80_000,
) -> dict[str, Any]:
    """Compute KOLLEMA v1.2 touching-sheet separation + dense ink3d r4/r6/r10 recall."""
    _assert_public_p4()
    umb_p = CACHE_ROOT / "paris4/umbilicus.json"
    axis_fn, sense = h2h._load_axis_callable(umb_p, scale=1.0, sense=1)
    search_root = p4_dir / "windings" if (p4_dir / "windings").is_dir() else p4_dir
    pts_l, val_l = [], []
    for idx_w, x_tif in enumerate(sorted(search_root.rglob("x.tif"))):
        d = x_tif.parent
        g = np.stack([tifffile.imread(d / f"{c}.tif") for c in "zyx"], axis=-1).astype(np.float64)
        ok = (g > 0.0).all(axis=-1)
        if input_scale != 1.0:
            g = g * input_scale
        in_z = ok & (g[..., 0] >= z_lo - 24.0) & (g[..., 0] < z_hi + 24.0)
        if not in_z.any():
            continue
        p_ok = g[in_z]
        t_ok = h2h._turn_angle(p_ok, axis_fn, sense)
        v_ok = np.full(len(p_ok), float(idx_w), dtype=np.float64)
        # Anchor continuous winding number around mesh index + local wrapped turn angle
        v_ok = v_ok + h2h._wrap_half(t_ok - float(np.median(t_ok)))
        pts_l.append(p_ok.astype(np.float32))
        val_l.append(v_ok)
    if not pts_l:
        return {"status": "no_surfaces_in_z_range", "z_range": [z_lo, z_hi]}

    surf_pts = np.concatenate(pts_l)
    surf_trn = np.concatenate(val_l)
    tree = cKDTree(surf_pts)
    out: dict[str, Any] = {"z_range": [z_lo, z_hi], "n_surface_verts": int(len(surf_pts))}

    kol = _load_p4_kollema_pairs(z_lo, z_hi)
    if len(kol["apart"]):
        da, ia = tree.query(kol["pa"], distance_upper_bound=4.0, workers=4)
        db, ib = tree.query(kol["pb"], distance_upper_bound=4.0, workers=4)
        both = np.isfinite(da) & np.isfinite(db)
        if both.any():
            ap_b = kol["apart"][both]
            same_w = np.rint(surf_trn[ia[both]]) == np.rint(surf_trn[ib[both]])
            m0, m1 = ap_b == 0, ap_b == 1
            out["kollema_v1p2"] = {
                "n_pairs": int(len(kol["apart"])),
                "both_on_surface_pct": round(100.0 * float(both.mean()), 2),
                "same_sheet_correct_pct": round(100.0 * float(same_w[m0].mean()), 2) if m0.any() else None,
                "touching_separated_pct": round(100.0 * float((~same_w[m1]).mean()), 2) if m1.any() else None,
                "wrongly_merged_pct": round(100.0 * float(same_w[m1].mean()), 2) if m1.any() else None,
            }
        else:
            out["kollema_v1p2"] = {"n_pairs": int(len(kol["apart"])), "both_on_surface_pct": 0.0}

    ink_c = S3ZarrClient(P4_INK_ZARR, max_memory_bytes=256 * 1024 * 1024)
    info = ink_c.level_info(2)
    # Match calibrated 192x1024x1024 centered ink-3d evaluation box (201 MB uint8, fits 256 MB cap)
    z_mid = (max(0, z_lo) + min(info.shape[0], z_hi)) // 2
    z0, z1 = max(0, z_mid - 96), min(info.shape[0], z_mid + 96)
    cy, cx = info.shape[1] // 2, info.shape[2] // 2
    y0, y1 = max(0, cy - 512), min(info.shape[1], cy + 512)
    x0, x1 = max(0, cx - 512), min(info.shape[2], cx + 512)
    ink_vol = ink_c.read_3d_box(z0, z1, y0, y1, x0, x1, level=2)
    zz, yy, xx = np.nonzero(ink_vol >= 128)
    ink_pts = np.stack([zz + z0, yy + y0, xx + x0], axis=-1).astype(np.float64)
    if len(ink_pts) > max_ink_pts:
        ink_pts = ink_pts[np.random.default_rng(0).choice(len(ink_pts), max_ink_pts, replace=False)]
    if len(ink_pts):
        ch_pts = h2h.chance_shift_points(ink_pts, None, seed=1)
        di = tree.query(ink_pts, distance_upper_bound=12.0, workers=4)[0]
        dc = tree.query(ch_pts, distance_upper_bound=12.0, workers=4)[0]
        grp = (ink_pts[:, 0] // 64.0).astype(np.int32)
        out["ink3d_recall"] = {
            "box_l2_zyx": [z0, z1, y0, y1, x0, x1],
            "n_ink": int(len(ink_pts)),
            "r4_pct": round(100.0 * float((di <= 4.0).mean()), 2),
            "r6_pct": round(100.0 * float((di <= 6.0).mean()), 2),
            "r10_pct": round(100.0 * float((di <= 10.0).mean()), 2),
            "chance_r4_pct": round(100.0 * float((dc <= 4.0).mean()), 2),
            "chance_r6_pct": round(100.0 * float((dc <= 6.0).mean()), 2),
            "chance_r10_pct": round(100.0 * float((dc <= 10.0).mean()), 2),
            "ci_r4": h2h.bootstrap_group_ci(di <= 4.0, grp),
        }
    return out


def mode_full_scroll_h2h(args: argparse.Namespace) -> dict[str, Any]:
    plan = {
        "mode": "full-scroll-h2h",
        "p139_dir": str(args.p139_dir) if args.p139_dir else None,
        "p4_dir": str(args.p4_dir) if args.p4_dir else None,
        "p139_z_range": [3072, 7936],
        "p139_max_pts": int(args.max_pts),
        "p4_unseen_z_ranges": [list(zr) for _, zr in P4_UNSEEN_RANGES],
        "p4_chirality_sense": "+1 (physical CCW-outward primary; legacy -1 audit also recorded)",
        "scorers": [
            "run_community_h2h_bench.eval_pherc0139_winding (1M exact half-node pts, 19 slabs)",
            "run_community_h2h_bench.eval_phercparis4_unseen",
            "KOLLEMA v1.2 touching-sheet & same-sheet pairs",
            "PHercParis4 ink-3d r4/r6/r10 + 10-60 vox chance + 2000-resample CIs",
        ],
        "out": str(args.out),
    }
    if args.dry_run:
        return {"dry_run": True, **plan}

    out: dict[str, Any] = {
        "schema": "atlas_v6_full_scroll_h2h",
        "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "plan": plan,
    }
    if SCORER_CAL_JSON.exists():
        cal = json.loads(SCORER_CAL_JSON.read_text())
        out["reference_baselines_p139"] = {
            "spirafolia_0.5.0": cal.get("spirafolia_0.5.0_pherc0139"),
            "sheetwalk_1.1.0_r2": cal.get("sheetwalk_1.1.0_pherc0139_r2"),
            "published_targets": cal.get("targets"),
        }
    if P4_RIVALS_JSON.exists():
        out["reference_baselines_p4_unseen"] = json.loads(P4_RIVALS_JSON.read_text())

    if args.p139_dir is not None:
        p139_root = _resolve_bundle_dir(args.p139_dir)
        sc_139 = _detect_input_scale(p139_root, args.input_scale)
        sdir = p139_root / "windings" if (p139_root / "windings").is_dir() else p139_root
        out["pherc0139_scrollfoliate_v6"] = h2h.eval_pherc0139_winding(
            sdir, tool="scrollfoliate", max_pts=args.max_pts, input_scale=sc_139, sense=-1, compute_chance=True
        )
    else:
        out["pherc0139_scrollfoliate_v6"] = {"status": "skipped", "reason": "--p139-dir not provided"}

    if args.p4_dir is not None:
        _assert_public_p4()
        p4_root = _resolve_bundle_dir(args.p4_dir)
        sc_p4 = _detect_input_scale(p4_root, args.input_scale)
        sdir_p4 = p4_root / "windings" if (p4_root / "windings").is_dir() else p4_root
        p4_res: dict[str, Any] = {}
        for tag, (z0, z1) in P4_UNSEEN_RANGES:
            entry = h2h.eval_phercparis4_unseen(sdir_p4, tool="scrollfoliate", z_range=(z0, z1), sense=1)
            entry_legacy = h2h.eval_phercparis4_unseen(sdir_p4, tool="scrollfoliate", z_range=(z0, z1), sense=-1)
            entry["legacy_sense_minus1_audit"] = entry_legacy
            entry["kollema_and_ink3d"] = _eval_p4_kollema_and_ink3d(sdir_p4, z0, z1, input_scale=sc_p4)
            p4_res[tag] = entry
        out["phercparis4_unseen_scrollfoliate_v6"] = p4_res
    else:
        out["phercparis4_unseen_scrollfoliate_v6"] = {"status": "skipped", "reason": "--p4-dir not provided"}
    return out


CERT_SWEEP_THRESHOLDS = (40, 50, 60, 70, 80, 85, 90)
LOCAL_GATE_CERT_GE_80 = {
    "PHerc0139": 76.57,
    "PHercParis4": 75.82,
    "PHerc0332": 58.99,
    "PHerc1451": 32.96,
}


def _eval_cert_risk_coverage_sweep(
    scroll: str,
    surfaces_dir: Path,
    umbilicus_path: Path,
    *,
    scale: float = 4.0,
    sense: int | None = None,
    thresholds: tuple[int, ...] = CERT_SWEEP_THRESHOLDS,
) -> dict[str, Any]:
    """Compute exact selective-certification risk-coverage sweep + AURC from continuous certificate.tif."""
    import re as _re

    fib_dir = CACHE_ROOT / "fibers" / scroll
    if not fib_dir.exists() or not umbilicus_path.exists():
        return {"status": "skipped", "reason": f"Missing fibres or umbilicus for {scroll}"}

    axis_fn, resolved_sense = h2h._load_axis_callable(umbilicus_path, scale=scale, sense=sense)
    pa_list, pb_list, fg_list = [], [], []
    for fi, fp in enumerate(sorted(fib_dir.glob("*.json"))):
        try:
            d = json.loads(fp.read_text())
        except Exception:
            continue
        if (d.get("hv_classification") or {}).get("automatic_tag") != "H":
            continue
        line = np.asarray(d.get("line_points") or [], dtype=np.float64).reshape(-1, 3)
        if len(line) < 5:
            continue
        line = (line[:, ::-1] + 0.5) / h2h.FIBRE_FINER - 0.5
        s_len = np.append(0.0, np.cumsum(np.linalg.norm(np.diff(line, axis=0), axis=1)))
        pts = np.stack([np.interp(np.arange(0.0, s_len[-1], 2.0), s_len, c) for c in line.T], axis=1)
        trn = np.unwrap(h2h._turn_angle(pts, axis_fn, resolved_sense) * 2.0 * np.pi) / (2.0 * np.pi)
        if len(pts) < 20 or float(np.ptp(trn)) <= 1.0:
            continue
        order = np.argsort(trn)
        beg = np.arange(trn.min(), trn.max() - 1.0, h2h.FIBRE_STEP_TURN)
        ia = order[np.searchsorted(trn[order], beg).clip(max=len(trn) - 1)]
        ib = order[np.searchsorted(trn[order], beg + 1.0).clip(max=len(trn) - 1)]
        ok = (np.abs(trn[ia] - beg) < 0.02) & (np.abs(trn[ib] - beg - 1.0) < 0.02)
        if ok.any():
            pa_list.append(pts[ia[ok]])
            pb_list.append(pts[ib[ok]])
            fg_list.append(np.full(int(ok.sum()), fi, dtype=np.int32))
    if not pa_list:
        return {"status": "skipped", "reason": f"No multi-turn tag-H fibres in {fib_dir}"}

    PA, PB, FG = np.concatenate(pa_list), np.concatenate(pb_list), np.concatenate(fg_list)
    w_imgs: dict[int, list[np.ndarray]] = {}
    w_certs: dict[int, np.ndarray] = {}
    w_cert_is_unit: dict[int, bool] = {}
    w_heights: dict[int, tuple[np.ndarray, np.ndarray]] = {}
    w_cols: dict[int, int] = {}
    for x_tif in sorted(surfaces_dir.rglob("x.tif")):
        place = x_tif.parent
        m_w = _re.search(r"w(\d+)$", place.name) or _re.search(r"w(\d+)", place.name)
        if not m_w:
            continue
        num = int(m_w.group(1))
        imgs = [tifffile.imread(place / f"{c}.tif") for c in "zyx"]
        z_arr = np.where(np.asarray(imgs[0]) > 0.0, np.asarray(imgs[0]), np.nan)
        if not np.isfinite(z_arr).any():
            continue
        w_imgs[num] = imgs
        w_cols[num] = int(imgs[0].shape[1])
        w_heights[num] = (np.nanmin(z_arr, axis=1), np.nanmax(z_arr, axis=1))
        cp = place / "certificate.tif"
        if cp.exists():
            c_arr = tifffile.imread(cp)
            w_certs[num] = c_arr
            w_cert_is_unit[num] = bool(
                np.issubdtype(c_arr.dtype, np.floating)
                and np.isfinite(c_arr).any()
                and float(np.nanmax(c_arr)) <= 1.0 + 1e-6
            )
    if not w_imgs:
        return {"status": "skipped", "reason": "No valid winding meshes"}

    low_z = min(float(np.nanmin(lo)) for lo, _ in w_heights.values())
    high_z = max(float(np.nanmax(hi)) for _, hi in w_heights.values())
    inside = (np.minimum(PA[:, 0], PB[:, 0]) > low_z + 40.0) & (np.maximum(PA[:, 0], PB[:, 0]) < high_z - 40.0)
    PA, PB, FG = PA[inside], PB[inside], FG[inside]

    all_on, all_apart, all_score = [], [], []
    for g_id in np.unique(FG):
        gm = FG == g_id
        fa, fb = PA[gm], PB[gm]
        both_p = np.concatenate([fa, fb])
        z0, z1 = float(both_p[:, 0].min()) - 40.0, float(both_p[:, 0].max()) + 40.0
        ymin, ymax = both_p[:, 1:].min(axis=0) - 60.0, both_p[:, 1:].max(axis=0) + 60.0
        found = []
        for n_id, imgs in w_imgs.items():
            lo_r, hi_r = w_heights[n_id]
            rows = np.flatnonzero((hi_r >= z0) & (lo_r < z1))
            if len(rows) < 2:
                continue
            sl = slice(int(rows[0]), int(rows[-1]) + 1)
            pts = np.stack([im[sl] for im in imgs], axis=-1).astype(np.float64)
            ok = (pts > 0.0).all(axis=-1)
            pts[~ok] = np.nan
            t_grid = np.full(ok.shape, np.nan, dtype=np.float64)
            t_grid[ok] = h2h._turn_angle(pts[ok], axis_fn, resolved_sense)
            t_grid = h2h._follow_grid_turns(t_grid)
            across = np.cross(np.gradient(pts, axis=0), np.gradient(pts, axis=1))
            nlen = np.linalg.norm(across, axis=-1, keepdims=True)
            across = np.where(nlen > 1e-6, across / np.maximum(nlen, 1e-6), np.nan)
            good = np.isfinite(across).all(axis=-1) & np.isfinite(t_grid)
            if not good.any():
                continue
            p_g, a_g, t_g = pts[good], across[good], t_grid[good]
            k_box = ((p_g[:, 1:] > ymin) & (p_g[:, 1:] < ymax)).all(axis=1)
            if not k_box.any():
                continue
            run_g = t_g[k_box] + np.rint(np.median(n_id + 0.5 - t_g))
            rr, cc = np.nonzero(good)
            flat_idx = (rr[k_box] + int(rows[0])) * w_cols[n_id] + cc[k_box]
            found.append((p_g[k_box], a_g[k_box], run_g, np.full(int(k_box.sum()), n_id, dtype=np.int32), flat_idx))
        if not found:
            all_on.append(np.zeros(len(fa), dtype=np.bool_))
            all_apart.append(np.zeros(len(fa), dtype=np.float64))
            all_score.append(np.full(len(fa), -1.0, dtype=np.float64))
            continue

        P_m, A_m, R_m, WN_m, PL_m = (np.concatenate(part) for part in zip(*found))
        tree = cKDTree(P_m)
        t_pm = h2h._turn_angle(P_m, axis_fn, resolved_sense)

        def _nearest(q_pts: np.ndarray):
            away, nn = tree.query(q_pts, k=min(12, len(P_m)), distance_upper_bound=h2h.SW_NEAR_VOX + 6.0)
            if away.ndim == 1:
                away, nn = away[:, None], nn[:, None]
            miss = ~np.isfinite(away)
            nn_c = np.where(miss, 0, nn)
            ac = np.abs(((q_pts[:, None] - P_m[nn_c]) * A_m[nn_c]).sum(axis=-1))
            miss |= (away**2 - ac**2) > (h2h.SW_BESIDE_VOX**2)
            ac = np.where(miss, np.inf, ac)
            best = ac.argmin(axis=1)
            ri = np.arange(len(q_pts))
            bi = nn_c[ri, best]
            aside = h2h._turn_angle(q_pts, axis_fn, resolved_sense) - t_pm[bi]
            return ac[ri, best], R_m[bi] + aside - np.round(aside)

        oa, ra = _nearest(fa)
        ob, rb = _nearest(fb)
        on = (oa < h2h.SW_THICK_VOX) & (ob < h2h.SW_THICK_VOX)
        aside_ab = h2h._turn_angle(fb, axis_fn, resolved_sense) - h2h._turn_angle(fa, axis_fn, resolved_sense)
        apart = np.rint(rb - ra - (aside_ab - np.round(aside_ab)))
        score = np.full(len(fa), -1.0, dtype=np.float64)
        if w_certs:
            t_fa = h2h._turn_angle(fa, axis_fn, resolved_sense)
            for q in np.flatnonzero(on & (apart >= 1) & (apart <= h2h.CERT_MOST_STEPS)):
                way = fb[q] - fa[q]
                length = float(np.linalg.norm(way))
                samples = fa[q] + np.linspace(0.0, 1.0, int(length / 6.0) + 2)[:, None] * way
                hits_list = tree.query_ball_point(samples, h2h.CERT_ALONG_VOX)
                vv = np.unique(np.concatenate(hits_list).astype(np.int64))
                if not len(vv):
                    continue
                share = np.clip((P_m[vv] - fa[q]) @ way / max(length**2, 1e-9), 0.0, 1.0)
                away_l = np.linalg.norm(P_m[vv] - fa[q] - share[:, None] * way, axis=1)
                as_l = t_fa[q] - t_pm[vv]
                step = np.rint(R_m[vv] + as_l - np.round(as_l) - ra[q]).astype(np.int64)
                order = np.lexsort((away_l, step))
                vv, step = vv[order], step[order]
                uniq = np.append(True, np.diff(step) > 0)
                vv, step = vv[uniq], step[uniq]
                km = (step >= 0) & (step < int(apart[q]))
                if int(km.sum()) == int(apart[q]):
                    vals = []
                    valid_c = True
                    for wn_i, pl_i in zip(WN_m[vv[km]], PL_m[vv[km]]):
                        arr_c = w_certs.get(int(wn_i))
                        if arr_c is None:
                            valid_c = False
                            break
                        raw_v = float(arr_c.reshape(-1)[int(pl_i)])
                        if not np.isfinite(raw_v):
                            valid_c = False
                            break
                        v_norm = raw_v * 100.0 if w_cert_is_unit.get(int(wn_i), False) else raw_v
                        vals.append(min(max(v_norm, 0.0), 100.0))
                    if valid_c and vals:
                        score[q] = min(vals)
        all_on.append(on)
        all_apart.append(apart)
        all_score.append(score)

    on_all = np.concatenate(all_on)
    apart_all = np.concatenate(all_apart)
    sc_all = np.concatenate(all_score)
    judged = on_all & (apart_all >= 1)
    if not judged.any():
        return {"status": "no_judged_pairs"}

    right_j = (apart_all[judged] == 1)
    wrong_j = ~right_j
    sc_j = sc_all[judged]
    n_j = int(len(right_j))
    raw_acc = float(right_j.mean())
    raw_err = 1.0 - raw_acc

    sweep: list[dict[str, Any]] = []
    for th in thresholds:
        kept = sc_j >= float(th)
        n_k = int(kept.sum())
        cov = n_k / n_j
        sel_acc = float(right_j[kept].mean()) if n_k else None
        sel_err = (1.0 - sel_acc) if sel_acc is not None else None
        err_red = (100.0 * (raw_err - sel_err) / raw_err) if (sel_err is not None and raw_err > 0) else None
        fp_rate = float((wrong_j & kept).sum() / wrong_j.sum()) if wrong_j.any() else 0.0
        sweep.append(
            {
                "threshold": int(th),
                "n_certified": n_k,
                "coverage_pct": round(100.0 * cov, 2),
                "selective_accuracy_pct": round(100.0 * sel_acc, 2) if sel_acc is not None else None,
                "selective_error_pct": round(100.0 * sel_err, 2) if sel_err is not None else None,
                "error_reduction_vs_raw_pct": round(err_red, 2) if err_red is not None else None,
                "fp_cert_rate_pct": round(100.0 * fp_rate, 2),
            }
        )

    # Exact AURC (area under risk-coverage curve sorted by confidence descending)
    order_desc = np.argsort(-sc_j, kind="mergesort")
    err_desc = (~right_j[order_desc]).astype(np.float64)
    cum_err = np.cumsum(err_desc)
    ranks = np.arange(1, n_j + 1, dtype=np.float64)
    risks = cum_err / ranks
    covs = ranks / n_j
    aurc = float(np.trapezoid(risks, covs) if hasattr(np, "trapezoid") else np.trapz(risks, covs))
    return {
        "status": "ok",
        "judged_pairs": n_j,
        "raw_accuracy_pct": round(100.0 * raw_acc, 2),
        "raw_error_pct": round(100.0 * raw_err, 2),
        "aurc": round(aurc, 5),
        "aurc_gain_over_raw": round(raw_err - aurc, 5),
        "pair_min_cert_median": round(float(np.median(sc_j[sc_j >= 0])) if (sc_j >= 0).any() else -1.0, 2),
        "thresholds": sweep,
    }


def _vertex_cert_ge_80_pct(bundle_dir: Path) -> float | None:
    """Compute exact valid-vertex fraction with certificate >= 80 (0..100 scale)."""
    root = _resolve_bundle_dir(bundle_dir)
    if root is None or not root.exists():
        return None
    wdir = root / "windings" if (root / "windings").is_dir() else root
    n_tot, n_hi = 0, 0
    for cp in sorted(wdir.rglob("certificate.tif")):
        d = cp.parent
        if not (d / "z.tif").exists():
            continue
        z = tifffile.imread(d / "z.tif")
        c = tifffile.imread(cp)
        ok = (z > 0) & np.isfinite(c)
        if not ok.any():
            continue
        vals = c[ok].astype(np.float64)
        mx = float(vals.max())
        thr = 0.80 if (np.issubdtype(c.dtype, np.floating) and mx <= 1.001) else 80.0
        n_tot += int(vals.size)
        n_hi += int(np.sum(vals >= thr))
    return round(100.0 * n_hi / n_tot, 2) if n_tot else None


def mode_cert_fp(args: argparse.Namespace) -> dict[str, Any]:
    plan = {
        "mode": "cert-fp",
        "p0332_dir": str(args.p0332_dir) if args.p0332_dir else None,
        "p1451_dir": str(args.p1451_dir) if args.p1451_dir else None,
        "p139_dir": str(args.p139_dir) if args.p139_dir else None,
        "p4_dir": str(args.p4_dir) if args.p4_dir else None,
        "protocol": (
            "sheetwalk/bench/certify.py verbatim (scale=4.0, sense=-1/+1, 1:1 certificate.tif, "
            "ALONG=16, MOST=40, CERT>=80) + risk-coverage threshold sweep [40,50,60,70,80,85,90] + AURC"
        ),
        "targets_from_sheetwalk_1.1.0": {"PHerc0332_fp_pct": 66.67, "PHerc1451_fp_pct": 60.27},
        "out": str(args.out),
    }
    if args.dry_run:
        return {"dry_run": True, **plan}

    out: dict[str, Any] = {
        "schema": "atlas_v6_cert_fp",
        "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "plan": plan,
    }
    if SCORER_CAL_JSON.exists():
        cal = json.loads(SCORER_CAL_JSON.read_text())
        out["sheetwalk_1.1.0_refs"] = {
            "PHerc0332": cal.get("sheetwalk_1.1.0_pherc0332_fibers"),
            "PHerc1451": cal.get("sheetwalk_1.1.0_pherc1451_fibers"),
        }

    results: dict[str, Any] = {}
    rc_sweeps: dict[str, Any] = {}
    full_scroll_cert80: dict[str, float | None] = {}
    for scroll, sdir_arg in (("PHerc0332", args.p0332_dir), ("PHerc1451", args.p1451_dir)):
        if sdir_arg is None:
            results[scroll] = {"status": "skipped", "reason": f"--{scroll.lower()}-dir not provided"}
            continue
        umb_cands = [
            CACHE_ROOT / "fibers" / scroll / "umbilicus.json",
            CACHE_ROOT / "sheetwalk" / scroll / "umbilicus.json",
        ]
        umb_p = next((p for p in umb_cands if p.exists()), None)
        if umb_p is None:
            results[scroll] = {"status": "skipped", "reason": f"Missing umbilicus.json under fibers/ or sheetwalk/ for {scroll}"}
            continue
        sdir_root = _resolve_bundle_dir(sdir_arg)
        sdir = sdir_root / "windings" if (sdir_root / "windings").is_dir() else sdir_root
        in_scale = _detect_input_scale(sdir_root, args.input_scale)
        # Note: eval_fibers_certify expects coordinates matching base L0 / 4.0 frame
        eff_umb_scale = 4.0 / in_scale if in_scale > 0 else 4.0
        eff_sense = h2h.FIBRE_SCROLL_SENSE.get(scroll)
        results[scroll] = h2h.eval_fibers_certify(
            scroll,
            sdir,
            umb_p,
            tool="scrollfoliate",
            scale=eff_umb_scale,
            sense=eff_sense,
        )
        rc_sweeps[scroll] = _eval_cert_risk_coverage_sweep(
            scroll, sdir, umb_p, scale=eff_umb_scale, sense=eff_sense
        )
        full_scroll_cert80[scroll] = _vertex_cert_ge_80_pct(sdir_root)

    for scroll, sdir_arg in (("PHerc0139", args.p139_dir), ("PHercParis4", args.p4_dir)):
        if sdir_arg is not None:
            full_scroll_cert80[scroll] = _vertex_cert_ge_80_pct(sdir_arg)

    out["scrollfoliate_v6_cert_fp"] = results
    out["risk_coverage_sweeps"] = rc_sweeps
    out["cross_scroll_cert_ge_80_calibration"] = {
        "local_gate_pct": LOCAL_GATE_CERT_GE_80,
        "local_gate_monotonic": (
            LOCAL_GATE_CERT_GE_80["PHerc0139"]
            > LOCAL_GATE_CERT_GE_80["PHercParis4"]
            > LOCAL_GATE_CERT_GE_80["PHerc0332"]
            > LOCAL_GATE_CERT_GE_80["PHerc1451"]
        ),
        "full_scroll_gcp_pct": full_scroll_cert80,
    }
    return out


def _sample_trilinear(client: S3ZarrClient, coords_xyz: np.ndarray, valid: np.ndarray, level: int) -> np.ndarray:
    info = client.level_info(level)
    cz, cy, cx = info.chunks
    sz, sy, sx = info.shape
    p_all = np.asarray(coords_xyz, dtype=np.float64)
    out = np.full(p_all.shape[:2], np.nan, dtype=np.float32)
    m = np.isfinite(p_all).all(axis=-1) & np.asarray(valid, dtype=bool)
    m &= (
        (p_all[..., 0] >= 0.0) & (p_all[..., 0] <= sx - 1.001)
        & (p_all[..., 1] >= 0.0) & (p_all[..., 1] <= sy - 1.001)
        & (p_all[..., 2] >= 0.0) & (p_all[..., 2] <= sz - 1.001)
    )
    if not m.any():
        return out
    p = p_all[m]
    z0, y0, x0 = np.floor(p[:, 2]).astype(np.int32), np.floor(p[:, 1]).astype(np.int32), np.floor(p[:, 0]).astype(np.int32)
    fz, fy, fx = p[:, 2] - z0, p[:, 1] - y0, p[:, 0] - x0
    cset: set[tuple[int, int, int]] = set()
    for dz in (0, 1):
        for dy in (0, 1):
            for dx in (0, 1):
                for u in np.unique(np.stack([(z0 + dz) // cz, (y0 + dy) // cy, (x0 + dx) // cx], axis=1), axis=0):
                    cset.add((int(u[0]), int(u[1]), int(u[2])))

    def _fetch(u: tuple[int, int, int]):
        a0, b0, c0 = u[0] * cz, u[1] * cy, u[2] * cx
        return u, client.read_3d_box(a0, min(a0 + cz, sz), b0, min(b0 + cy, sy), c0, min(c0 + cx, sx), level=level)

    cache: dict[tuple[int, int, int], np.ndarray] = {}
    with ThreadPoolExecutor(8) as ex:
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

    out[m] = (
        _g(z0, y0, x0) * (1.0 - fz) * (1.0 - fy) * (1.0 - fx)
        + _g(z0, y0, x0 + 1) * (1.0 - fz) * (1.0 - fy) * fx
        + _g(z0, y0 + 1, x0) * (1.0 - fz) * fy * (1.0 - fx)
        + _g(z0, y0 + 1, x0 + 1) * (1.0 - fz) * fy * fx
        + _g(z0 + 1, y0, x0) * fz * (1.0 - fy) * (1.0 - fx)
        + _g(z0 + 1, y0, x0 + 1) * fz * (1.0 - fy) * fx
        + _g(z0 + 1, y0 + 1, x0) * fz * fy * (1.0 - fx)
        + _g(z0 + 1, y0 + 1, x0 + 1) * fz * fy * fx
    ).astype(np.float32)
    cache.clear()
    return out


def _run_argus_v3_on_stack(stack_17: np.ndarray) -> np.ndarray | None:
    """Optional live Argus V3 inference on a depth-reversed 17-layer CT normal stack."""
    if not ARGUS_V3_PTH.exists() or not VILLA_SRC.exists():
        return None
    h = hashlib.sha256()
    with ARGUS_V3_PTH.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    if h.hexdigest() != h2h.ARGUS_V3_SHA256:
        raise RuntimeError(f"Argus V3 SHA256 mismatch: {h.hexdigest()}")
    import torch

    if str(VILLA_SRC) not in sys.path:
        sys.path.insert(0, str(VILLA_SRC))
    from types import SimpleNamespace
    from vesuvius.ink_detection.models.hybrid_3d2d import Local3DStem2DUNet
    from vesuvius.models.build.build_network_from_config import NetworkFromConfig

    ckpt = torch.load(ARGUS_V3_PTH, map_location="cpu", weights_only=False)
    cfg = ckpt["config"]
    mc = dict(cfg["model_config"])
    stem_ch = int(mc.pop("stem_channels", 16))
    mgr = SimpleNamespace(
        model_config=mc,
        train_patch_size=(256, 256),
        train_batch_size=1,
        in_channels=stem_ch * 2,
        model_name="vesuvius_unet_3d_stem_2d",
        autoconfigure=True,
        spacing=(1.0, 1.0),
        targets=cfg["targets"],
        enable_deep_supervision=False,
        op_dims=2,
    )
    model = Local3DStem2DUNet(NetworkFromConfig(mgr), input_depth=17, stem_channels=stem_ch)
    model.load_state_dict(ckpt["model"], strict=False)
    model.eval()
    dev = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    model.to(dev)

    # Depth-reversed (19..03 equivalent) matches calibrated PHerc1447 polarity
    rev = np.nan_to_num(stack_17[::-1].astype(np.float32), nan=0.0)
    hh, ww = rev.shape[1], rev.shape[2]
    out_prob = np.zeros((hh, ww), dtype=np.float32)
    out_cnt = np.zeros((hh, ww), dtype=np.float32)
    with torch.no_grad():
        for r0 in range(0, max(hh - 255, 1), 256):
            for c0 in range(0, max(ww - 255, 1), 256):
                r1, c1 = min(r0 + 256, hh), min(c0 + 256, ww)
                patch = rev[:, r0:r1, c0:c1]
                pad_h, pad_w = 256 - patch.shape[1], 256 - patch.shape[2]
                if pad_h or pad_w:
                    patch = np.pad(patch, ((0, 0), (0, pad_h), (0, pad_w)), mode="edge")
                med = float(np.median(patch))
                mad = float(np.median(np.abs(patch - med))) * 1.4826 + 1e-6
                xn = ((patch - med) / mad).astype(np.float32)
                prob = torch.sigmoid(model(torch.from_numpy(xn[None, None]).to(dev))["ink"])[0, 0].cpu().numpy()
                out_prob[r0:r1, c0:c1] += prob[: r1 - r0, : c1 - c0]
                out_cnt[r0:r1, c0:c1] += 1.0
    del model, ckpt
    gc.collect()
    return np.where(out_cnt > 0, out_prob / np.maximum(out_cnt, 1.0), 0.0).astype(np.float32)


def mode_p4_zero_click_greek(args: argparse.Namespace) -> dict[str, Any]:
    _assert_public_p4()
    xy_box = tuple(int(v) for v in args.xy_box) if args.xy_box else None
    plan = {
        "mode": "p4-zero-click-greek",
        "scroll": "PHercParis4",
        "eligible_grand_prize": False,
        "p4_dir": str(args.p4_dir) if args.p4_dir else None,
        "z_range_l2": list(args.z_range),
        "xy_box_l2": list(xy_box) if xy_box is not None else None,
        "max_wraps": int(args.max_wraps),
        "min_cc_pts": int(args.min_cc_pts),
        "largest_cc": bool(args.largest_cc),
        "rank_by": str(args.rank_by),
        "upsample_factor": int(args.upsample_factor) if args.upsample_factor else None,
        "enable_dp_snap": bool(args.enable_dp_snap),
        "refine": "L2 (9.60 um) -> L1 (4.80 um) autofocus",
        "use_argus_v3": bool(args.use_argus_v3),
        "out_npz": str(args.out_npz),
        "out": str(args.out),
    }
    if args.dry_run:
        return {"dry_run": True, **plan}
    if args.p4_dir is None:
        raise RuntimeError("--p4-dir is required for non-dry-run --mode p4-zero-click-greek")

    from scipy.ndimage import label as nd_label

    t_start = time.perf_counter()
    z0, z1 = int(args.z_range[0]), int(args.z_range[1])
    in_scale = _detect_input_scale(args.p4_dir, args.input_scale)
    search_root = args.p4_dir / "windings" if (args.p4_dir / "windings").is_dir() else args.p4_dir
    ct_c = S3ZarrClient(P4_CT_ZARR, max_memory_bytes=256 * 1024 * 1024)
    ink_c = S3ZarrClient(P4_INK_ZARR, max_memory_bytes=256 * 1024 * 1024)

    candidates: list[tuple[float, int, Path]] = []
    for x_tif in sorted(search_root.rglob("x.tif")):
        wdir = x_tif.parent
        x_arr = tifffile.imread(x_tif).astype(np.float64) * in_scale
        y_arr = tifffile.imread(wdir / "y.tif").astype(np.float64) * in_scale
        z_arr = tifffile.imread(wdir / "z.tif").astype(np.float64) * in_scale
        ok = (x_arr > 0.0) & (y_arr > 0.0) & (z_arr >= z0) & (z_arr < z1)
        if xy_box is not None:
            bx0, bx1, by0, by1 = xy_box
            ok = ok & (x_arr >= bx0) & (x_arr < bx1) & (y_arr >= by0) & (y_arr < by1)
        if int(ok.sum()) < int(args.min_cc_pts):
            continue
        if args.largest_cc:
            lbl, _ = nd_label(ok)
            sizes = np.bincount(lbl.ravel())[1:]
            if not len(sizes):
                continue
            big = int(np.argmax(sizes)) + 1
            ok = lbl == big
            hits = int(sizes[big - 1])
        else:
            hits = int(ok.sum())
        if hits < int(args.min_cc_pts):
            continue
        score = float(hits)
        if args.rank_by == "ink":
            pts_sub = np.stack([x_arr[ok], y_arr[ok], z_arr[ok]], axis=-1)[::5]
            s_ink = _sample_trilinear(
                ink_c, pts_sub[None, :, :], np.ones((1, len(pts_sub)), dtype=bool), level=2
            )[0]
            score = float(np.nanmean(s_ink >= 12.0)) if np.isfinite(s_ink).any() else 0.0
        candidates.append((score, hits, wdir))

    candidates.sort(key=lambda kv: (-kv[0], -kv[1]))
    chosen = [p for _, _, p in candidates[: args.max_wraps]]
    if not chosen:
        raise RuntimeError(f"No PHercParis4 windings found overlapping z=[{z0}, {z1}) under {search_root}")
    print(
        f"[p4-zero-click] selected {len(chosen)} wraps from {len(candidates)} candidates "
        f"(rank_by={args.rank_by}, xy_box={xy_box}, largest_cc={args.largest_cc}): "
        f"{[p.name for p in chosen]}",
        flush=True,
    )

    slab_vox_l1 = P4_SLAB_OFFSETS_UM / 4.80
    panel_names = [p.name for p in chosen]
    pack: dict[str, np.ndarray] = {
        "wrap_ids": np.asarray(panel_names),
        "panel_names": np.asarray(panel_names),
    }
    rows: list[dict[str, Any]] = []
    for i, wdir in enumerate(chosen):
        tw = time.perf_counter()
        x = tifffile.imread(wdir / "x.tif").astype(np.float64) * in_scale
        y = tifffile.imread(wdir / "y.tif").astype(np.float64) * in_scale
        z = tifffile.imread(wdir / "z.tif").astype(np.float64) * in_scale
        ok = (x > 0.0) & (y > 0.0) & (z >= z0) & (z < z1)
        if xy_box is not None:
            bx0, bx1, by0, by1 = xy_box
            ok = ok & (x >= bx0) & (x < bx1) & (y >= by0) & (y < by1)
        if args.largest_cc:
            lbl, _ = nd_label(ok)
            sizes = np.bincount(lbl.ravel())[1:]
            ok = lbl == (int(np.argmax(sizes)) + 1)
        rr, cc = np.flatnonzero(ok.any(axis=1)), np.flatnonzero(ok.any(axis=0))
        sl = (slice(int(rr[0]), int(rr[-1]) + 1), slice(int(cc[0]), int(cc[-1]) + 1))
        pts_l2 = np.stack([x[sl], y[sl], z[sl]], axis=-1)
        val = ok[sl]
        m_du = val[:, :-1] & val[:, 1:]
        m_dv = val[:-1, :] & val[1:, :]
        step_u_l2 = float(np.median(np.linalg.norm(np.diff(pts_l2, axis=1), axis=-1)[m_du])) if m_du.any() else 0.0
        step_v_l2 = float(np.median(np.linalg.norm(np.diff(pts_l2, axis=0), axis=-1)[m_dv])) if m_dv.any() else 0.0
        ref = refine_surface_coarse_to_fine(
            pts_l2,
            val,
            ct_c,
            cfg=MultiscaleRefineConfig(
                coarse_level=2,
                fine_level=1,
                coarse_voxel_um=9.60,
                fine_voxel_um=4.80,
                upsample_factor=int(args.upsample_factor) if args.upsample_factor else None,
                enable_dp_snap=bool(args.enable_dp_snap),
                enable_autofocus=True,
                max_cache_mb=192.0,
            ),
            max_workers=8,
            use_native=True,
        )
        r_pts, r_val = ref.points_refined_xyz, ref.valid
        r_nrm = compute_smooth_normals(r_pts, r_val, sigma_cells=2.0)
        f_sm, _, _ = count_smooth_normal_flips(r_pts, r_val, sigma_cells=2.0)
        area_cm2 = round(float(compute_surface_area_cm2(r_pts, r_val, 4.80)), 2)
        ct_s0 = _sample_trilinear(ct_c, r_pts, r_val, level=1)
        ink_s0 = _sample_trilinear(ink_c, r_pts * 0.5, r_val, level=2)
        ink_sl = np.full(r_val.shape, -1.0, dtype=np.float32)
        for off_l1 in slab_vox_l1:
            samp = _sample_trilinear(ink_c, (r_pts + float(off_l1) * r_nrm) * 0.5, r_val, level=2)
            ink_sl = np.where(np.isfinite(samp), np.maximum(ink_sl, samp), ink_sl)
        ink_sl = np.where(ink_sl >= 0.0, ink_sl, np.nan)
        tag = wdir.name
        pack[f"{tag}__ct"] = np.clip(np.rint(np.nan_to_num(ct_s0, nan=0.0)), 0, 255).astype(np.uint8)
        pack[f"{tag}__ink_s0"] = np.clip(np.rint(np.nan_to_num(ink_s0, nan=0.0)), 0, 255).astype(np.uint8)
        pack[f"{tag}__ink_slab"] = np.clip(np.rint(np.nan_to_num(ink_sl, nan=0.0)), 0, 255).astype(np.uint8)
        pack[f"{tag}__valid"] = r_val.astype(np.uint8)

        argus_info: dict[str, Any] = {"enabled": bool(args.use_argus_v3)}
        if args.use_argus_v3:
            offs = np.arange(-8, 9, dtype=np.float64)
            stk = np.stack(
                [_sample_trilinear(ct_c, r_pts + float(o) * r_nrm, r_val, level=1) for o in offs], axis=0
            )
            prob = _run_argus_v3_on_stack(stk)
            if prob is not None:
                pack[f"{tag}__argus_prob"] = prob.astype(np.float32)
                vvals = prob[r_val]
                argus_info["p95"] = round(float(np.percentile(vvals, 95)), 4) if len(vvals) else 0.0
                argus_info["mean"] = round(float(np.mean(vvals)), 4) if len(vvals) else 0.0
            else:
                argus_info["status"] = "skipped_missing_weights_or_villa"

        s0_v = ink_s0[r_val]
        sl_v = ink_sl[r_val]
        ct_v = ct_s0[r_val]
        row = {
            "index": i,
            "id": tag,
            "prefix": tag,
            "label": tag,
            "winding_name": tag,
            "crop_shape_l2": [int(val.shape[0]), int(val.shape[1])],
            "raw_step_l2_vox": [round(step_v_l2, 2), round(step_u_l2, 2)],
            "upsample_used": int(ref.diagnostics.get("upsample_factor", 1)) if hasattr(ref, "diagnostics") else 1,
            "shape": [int(r_val.shape[0]), int(r_val.shape[1])],
            "valid_frac": round(float(r_val.mean()), 4),
            "area_cm2": area_cm2,
            "f_smooth": int(f_sm),
            "ct_valid_mean": round(float(np.nanmean(ct_v)), 2) if len(ct_v) else 0.0,
            "ink_s0_frac12": round(float(np.nanmean(s0_v >= 12.0)), 4) if len(s0_v) else 0.0,
            "ink_s0_p95": round(float(np.nanpercentile(s0_v, 95)), 2) if len(s0_v) else 0.0,
            "ink_slab_frac12": round(float(np.nanmean(sl_v >= 12.0)), 4) if len(sl_v) else 0.0,
            "ink_slab_p95": round(float(np.nanpercentile(sl_v, 95)), 2) if len(sl_v) else 0.0,
            "ink_slab_p99": round(float(np.nanpercentile(sl_v, 99)), 2) if len(sl_v) else 0.0,
            "elapsed_s": round(time.perf_counter() - tw, 2),
            "argus_v3": argus_info,
        }
        rows.append(row)
        print(
            f"  [{i + 1}/{len(chosen)}] {tag}: shape={row['shape']} area={area_cm2:.2f}cm2 "
            f"f_sm={f_sm} ink_s0_p95={row['ink_s0_p95']:.1f} ink_sl_p95={row['ink_slab_p95']:.1f} "
            f"ink>=12={row['ink_slab_frac12'] * 100:.1f}% ({row['elapsed_s']:.1f}s)",
            flush=True,
        )

    args.out_npz.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.out_npz, **pack)
    return {
        "schema": "p4_zero_click_greek_v6_summary",
        "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "scroll": "PHercParis4",
        "volume_id": "20260411134726",
        "eligible_grand_prize": False,
        "zero_human_clicks": True,
        "zero_human_meshes": True,
        "z_range_l2": [z0, z1],
        "xy_box_l2": list(xy_box) if xy_box is not None else None,
        "rank_by": str(args.rank_by),
        "largest_cc": bool(args.largest_cc),
        "min_cc_pts": int(args.min_cc_pts),
        "upsample_factor": int(args.upsample_factor) if args.upsample_factor else None,
        "enable_dp_snap": bool(args.enable_dp_snap),
        "selection_note": (
            "Zero-click whole-scroll PHercParis4 windings from Atlas v5 archive, restricted to "
            f"z=[{z0},{z1}), xy_box={list(xy_box) if xy_box is not None else None}, "
            f"largest_cc={bool(args.largest_cc)}, min_cc_pts={int(args.min_cc_pts)}, "
            f"ranked by public ink-3d>=12 density={args.rank_by == 'ink'}. Zero human clicks or meshes."
        ),
        "npz_path": str(args.out_npz),
        "n_wraps": len(rows),
        "total_area_cm2": round(sum(r["area_cm2"] for r in rows), 2),
        "total_f_smooth": sum(r["f_smooth"] for r in rows),
        "wall_s": round(time.perf_counter() - t_start, 2),
        "wraps": rows,
        "panels": rows,
    }


def _verify_sha256sums(sums_path: Path) -> dict[str, Any]:
    checked, ok, missing = 0, 0, []
    for line in sums_path.read_text().splitlines():
        parts = line.strip().split()
        if len(parts) < 2:
            continue
        expected, rel = parts[0], parts[-1].lstrip("*")
        target = sums_path.parent / rel
        if not target.exists():
            missing.append(rel)
            continue
        h = hashlib.sha256()
        with target.open("rb") as f:
            for chunk in iter(lambda: f.read(1 << 20), b""):
                h.update(chunk)
        checked += 1
        if h.hexdigest().lower() == expected.lower():
            ok += 1
    return {"checked": checked, "ok": ok, "missing": missing, "all_ok": checked == ok and not missing}


def _read_atlas_row(d: Path, *, atlas_version: str, verify_sha256: bool) -> dict[str, Any]:
    stats_p = d / "stats.json"
    comp_p = d / ".complete.json"
    sums_p = d / "SHA256SUMS"
    stats = json.loads(stats_p.read_text()) if stats_p.exists() else {}
    comp = json.loads(comp_p.read_text()) if comp_p.exists() else {}
    merged = {**comp, **stats}
    scroll = str(merged.get("scroll") or d.name.split("_")[0])
    eligible = bool(is_eligible_scroll(scroll))
    geom_only = merged.get("geometry_only")
    if eligible and geom_only is not True:
        raise RuntimeError(
            f"Compliance violation: eligible scroll {scroll} in {d} has geometry_only={geom_only!r}"
        )
    area_cm2 = float(merged.get("total_area_cm2") or merged.get("area_cm2") or 0.0)
    n_wind = int(merged.get("n_windings") or merged.get("windings") or 0)
    f_sm = int(merged.get("total_f_smooth") if merged.get("total_f_smooth") is not None else (merged.get("f_smooth") or 0))
    coll = merged.get("shared_sheet_collision_pct")
    if coll is None:
        coll = merged.get("collision_pct")
    if coll is None and merged.get("collision_rate") is not None:
        coll = 100.0 * float(merged["collision_rate"])
    row: dict[str, Any] = {
        "scroll": scroll,
        "atlas_version": atlas_version,
        "volume_id": merged.get("volume_id"),
        "eligible_grand_prize": eligible,
        "geometry_only": geom_only,
        "complete": comp_p.exists(),
        "area_cm2": round(area_cm2, 2),
        "area_m2": round(area_cm2 / 10_000.0, 4),
        "n_windings": n_wind,
        "f_smooth": f_sm,
        "collision_pct": round(float(coll), 4) if coll is not None else None,
        "run_level": merged.get("run_level"),
        "coord_scale_to_base": merged.get("coord_scale_to_base"),
        "slabs_done": merged.get("slabs_done") or (merged.get("diagnostics") or {}).get("n_slabs"),
        "engine": (merged.get("diagnostics") or {}).get("engine"),
        "z_range": merged.get("z_range") or (merged.get("diagnostics") or {}).get("z_range"),
        "wall_s": merged.get("elapsed_s") if merged.get("elapsed_s") is not None else merged.get("wall_s"),
    }
    if verify_sha256 and sums_p.exists():
        row["sha256_verify"] = _verify_sha256sums(sums_p)
    return row


def mode_aggregate_atlas(args: argparse.Namespace) -> dict[str, Any]:
    plan = {
        "mode": "aggregate-atlas",
        "atlas_dir": str(args.atlas_dir),
        "fallback_dir": str(args.fallback_dir) if args.fallback_dir else None,
        "overlay_dir": str(args.overlay_dir) if args.overlay_dir else None,
        "verify_sha256": bool(args.verify_sha256),
        "out": str(args.out),
    }
    if args.dry_run:
        return {"dry_run": True, **plan}

    root = Path(args.atlas_dir)
    if not root.exists():
        return {"schema": "atlas_v6_summary", "status": "no_scrolls_found", "atlas_dir": str(root), "n_scrolls": 0}

    markers = sorted(set(p.parent for p in root.rglob("stats.json")) | set(p.parent for p in root.rglob(".complete.json")))
    if not markers:
        return {"schema": "atlas_v6_summary", "status": "no_scrolls_found", "atlas_dir": str(root), "n_scrolls": 0}

    by_scroll: dict[str, dict[str, Any]] = {}
    for d in markers:
        row = _read_atlas_row(d, atlas_version="v6.0", verify_sha256=bool(args.verify_sha256))
        prev = by_scroll.get(row["scroll"])
        if prev is None or (row["complete"] and not prev["complete"]) or row["area_cm2"] >= prev["area_cm2"]:
            by_scroll[row["scroll"]] = row

    def _collect_version_rows(vroot: Path, version_tag: str) -> dict[str, dict[str, Any]]:
        vmarkers = sorted(
            set(p.parent for p in vroot.rglob("stats.json")) | set(p.parent for p in vroot.rglob(".complete.json"))
        )
        v_by_scroll: dict[str, dict[str, Any]] = {}
        for d in vmarkers:
            row = _read_atlas_row(d, atlas_version=version_tag, verify_sha256=bool(args.verify_sha256))
            prev = v_by_scroll.get(row["scroll"])
            if prev is None or (row["complete"] and not prev["complete"]):
                v_by_scroll[row["scroll"]] = row
        return v_by_scroll

    if args.fallback_dir is not None and Path(args.fallback_dir).is_dir():
        for sc, row in _collect_version_rows(Path(args.fallback_dir), "v6.1_native").items():
            if row["complete"] or sc not in by_scroll:
                by_scroll[sc] = row

    if args.overlay_dir is not None and Path(args.overlay_dir).is_dir():
        for sc, row in _collect_version_rows(Path(args.overlay_dir), "v6.2").items():
            if row["complete"] or sc not in by_scroll:
                by_scroll[sc] = row

    scroll_rows = list(by_scroll.values())
    collisions = [float(r["collision_pct"]) for r in scroll_rows if r["collision_pct"] is not None]
    total_cm2 = sum(r["area_cm2"] for r in scroll_rows)
    n_elig = sum(1 for r in scroll_rows if r["eligible_grand_prize"])
    n_geom = sum(1 for r in scroll_rows if r["geometry_only"] is True)
    n_v62 = sum(1 for r in scroll_rows if r.get("atlas_version") == "v6.2")
    n_v61 = sum(1 for r in scroll_rows if r.get("atlas_version") == "v6.1_native")
    n_v60 = len(scroll_rows) - n_v62 - n_v61
    return {
        "schema": "atlas_v62_summary" if (args.overlay_dir is not None or args.fallback_dir is not None) else "atlas_v6_summary",
        "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "status": "ok",
        "atlas_dir": str(root),
        "fallback_dir": str(args.fallback_dir) if args.fallback_dir else None,
        "overlay_dir": str(args.overlay_dir) if args.overlay_dir else None,
        "n_scrolls": len(scroll_rows),
        "n_v62_overlaid": n_v62,
        "n_v61_fallback": n_v61,
        "n_v60_retained": n_v60,
        "n_complete": sum(1 for r in scroll_rows if r["complete"]),
        "total_area_cm2": round(total_cm2, 2),
        "total_area_m2": round(total_cm2 / 10_000.0, 4),
        "total_windings": sum(r["n_windings"] for r in scroll_rows),
        "total_f_smooth": sum(r["f_smooth"] for r in scroll_rows),
        "mean_collision_pct": round(float(statistics.mean(collisions)), 4) if collisions else None,
        "median_collision_pct": round(float(statistics.median(collisions)), 4) if collisions else None,
        "compliance": {
            "n_eligible_scrolls": n_elig,
            "n_geometry_only_true": n_geom,
            "compliance_100pct_geometry_only": n_geom == len(scroll_rows),
        },
        "scrolls": sorted(scroll_rows, key=lambda r: -r["area_cm2"]),
    }


def _validate_tifxyz_bundle(bundle_dir: Path, *, max_errors: int = 10) -> dict[str, Any]:
    """Validate VC3D ``tifxyz`` schema per ``villa/lasagna/tifxyz_format.md`` + ``certificate.tif``."""
    root = _resolve_bundle_dir(bundle_dir)
    windings_dir = root / "windings" if (root / "windings").is_dir() else root
    surf_dirs = sorted(p.parent for p in windings_dir.rglob("x.tif"))
    n_total = len(surf_dirs)
    n_valid = 0
    n_cert = 0
    cert_means: list[float] = []
    cert_scales: set[str] = set()
    dtypes_seen: set[str] = set()
    errors: list[dict[str, Any]] = []

    for d in surf_dirs:
        errs: list[str] = []
        req_missing = [f for f in ("x.tif", "y.tif", "z.tif", "meta.json") if not (d / f).exists()]
        if req_missing:
            errs.append(f"missing:{req_missing}")
        else:
            try:
                xs = tifffile.imread(d / "x.tif")
                ys = tifffile.imread(d / "y.tif")
                zs = tifffile.imread(d / "z.tif")
                dtypes_seen.add(str(zs.dtype))
                if xs.ndim != 2 or ys.ndim != 2 or zs.ndim != 2:
                    errs.append(f"non_2d_shape:{xs.shape},{ys.shape},{zs.shape}")
                elif not (xs.shape == ys.shape == zs.shape):
                    errs.append(f"shape_mismatch:{xs.shape},{ys.shape},{zs.shape}")
                else:
                    if not (np.isfinite(xs).all() and np.isfinite(ys).all() and np.isfinite(zs).all()):
                        errs.append("nonfinite_xyz")
                    valid_z = zs > 0
                    if not valid_z.any():
                        errs.append("zero_valid_points")
                    if (d / "mask.tif").exists():
                        mk = tifffile.imread(d / "mask.tif")
                        mh, mw = mk.shape[:2]
                        h, w = zs.shape
                        if h == 0 or w == 0 or (mh % h != 0) or (mw % w != 0):
                            errs.append(f"mask_non_integer_scale:{mk.shape}_vs_{zs.shape}")
                meta = json.loads((d / "meta.json").read_text())
                if meta.get("format") != "tifxyz":
                    errs.append(f"bad_format:{meta.get('format')!r}")
                sc = meta.get("scale")
                if not (
                    isinstance(sc, list)
                    and len(sc) == 2
                    and all(isinstance(v, (int, float)) and np.isfinite(v) and 0.0 < float(v) < 1.0 for v in sc)
                ):
                    errs.append(f"bad_scale:{sc!r}")
                for key in ("uuid", "type"):
                    val = meta.get(key)
                    if not isinstance(val, str) or not val.strip():
                        errs.append(f"missing_or_empty:{key}")
                bb = meta.get("bbox")
                if not (
                    isinstance(bb, list)
                    and len(bb) == 2
                    and all(isinstance(pt, list) and len(pt) == 3 and all(np.isfinite(float(c)) for c in pt) for pt in bb)
                    and all(float(bb[0][k]) <= float(bb[1][k]) for k in range(3))
                ):
                    errs.append(f"bad_bbox:{bb!r}")
            except Exception as exc:  # noqa: BLE001
                errs.append(f"read_error:{exc}")

        cert_p = d / "certificate.tif"
        if cert_p.exists():
            try:
                ct = tifffile.imread(cert_p)
                if ct.ndim != 2 or ((d / "z.tif").exists() and ct.shape != tifffile.imread(d / "z.tif").shape):
                    errs.append(f"bad_certificate_shape:{ct.shape}")
                elif not np.isfinite(ct).all():
                    errs.append("nonfinite_certificate")
                else:
                    n_cert += 1
                    mx = float(ct.max()) if ct.size else 0.0
                    if mx <= 1.001:
                        cert_scales.add("0..1")
                        cert_means.append(float(ct.mean()))
                    else:
                        cert_scales.add("0..100")
                        cert_means.append(float(ct.mean()) / 100.0)
            except Exception as exc:  # noqa: BLE001
                errs.append(f"certificate_read_error:{exc}")

        if errs:
            if len(errors) < max_errors:
                errors.append({"surface": d.name, "errors": errs})
        else:
            n_valid += 1

    return {
        "bundle_dir": str(root),
        "windings_dir": str(windings_dir),
        "n_surfaces": n_total,
        "n_valid_tifxyz": n_valid,
        "n_invalid": n_total - n_valid,
        "n_with_certificate": n_cert,
        "certificate_all_present": n_total > 0 and n_cert == n_total,
        "certificate_scales_seen": sorted(cert_scales),
        "certificate_mean_normalized": round(float(np.mean(cert_means)), 4) if cert_means else None,
        "coord_dtypes_seen": sorted(dtypes_seen),
        "tifxyz_schema_ok": n_total > 0 and n_valid == n_total,
        "sample_errors": errors,
    }


def _validate_and_extract_pcl_pairs(pcl_path: Path) -> tuple[dict[str, Any], list[tuple[np.ndarray, np.ndarray, float]]]:
    """Validate ``vc_pointcollections_json_version: 1`` JSON and extract adjacent pairs."""
    if not pcl_path.exists():
        return {"pcl_path": str(pcl_path), "status": "missing", "schema_ok": False}, []
    data = json.loads(pcl_path.read_text())
    ver = data.get("vc_pointcollections_json_version")
    ver_ok = str(ver) == "1" and "collections" in data and isinstance(data["collections"], dict)
    if not ver_ok:
        detected = "legacy_summary_pairs" if isinstance(data.get("pairs"), list) else "unknown"
        return {
            "pcl_path": str(pcl_path),
            "status": "invalid_schema",
            "detected_format": detected,
            "vc_pointcollections_json_version": ver,
            "legacy_pair_count": len(data.get("pairs", [])) if isinstance(data.get("pairs"), list) else None,
            "schema_ok": False,
        }, []

    n_cols = 0
    n_pts = 0
    n_bad_pts = 0
    n_nonfinite = 0
    n_non_mono = 0
    n_step_gt1 = 0
    pairs: list[tuple[np.ndarray, np.ndarray, float]] = []

    for col_id, col in data["collections"].items():
        if not isinstance(col, dict) or not isinstance(col.get("points"), dict):
            n_bad_pts += 1
            continue
        n_cols += 1
        pts_raw = []
        for pid, pinfo in col["points"].items():
            if not isinstance(pinfo, dict) or "p" not in pinfo or "wind_a" not in pinfo:
                n_bad_pts += 1
                continue
            xyz = pinfo["p"]
            wa = pinfo["wind_a"]
            if not (isinstance(xyz, list) and len(xyz) == 3) or wa is None:
                n_bad_pts += 1
                continue
            px, py, pz = float(xyz[0]), float(xyz[1]), float(xyz[2])
            wv = float(wa)
            if not (np.isfinite(px) and np.isfinite(py) and np.isfinite(pz) and np.isfinite(wv)):
                n_nonfinite += 1
                continue
            try:
                sort_k = (0, int(pid))
            except (TypeError, ValueError):
                sort_k = (1, str(pid))
            pts_raw.append((sort_k, np.array([pz, py, px], dtype=np.float64), wv))
            n_pts += 1
        pts_raw.sort(key=lambda item: item[0])
        for (_, pa, wa), (_, pb, wb) in zip(pts_raw[:-1], pts_raw[1:]):
            dw = wb - wa
            if dw < 0.0:
                n_non_mono += 1
            if abs(dw) > 1.0001:
                n_step_gt1 += 1
            pairs.append((pa, pb, dw))

    return {
        "pcl_path": str(pcl_path),
        "status": "ok",
        "detected_format": "vc_pointcollections_v1",
        "vc_pointcollections_json_version": ver,
        "n_collections": n_cols,
        "n_points": n_pts,
        "n_pairs": len(pairs),
        "n_bad_entries": n_bad_pts,
        "n_nonfinite": n_nonfinite,
        "n_negative_steps": n_non_mono,
        "n_steps_gt_1": n_step_gt1,
        "schema_ok": n_cols > 0 and n_bad_pts == 0 and n_nonfinite == 0,
    }, pairs


def _score_pcl_pherc0139(
    pairs: list[tuple[np.ndarray, np.ndarray, float]],
    *,
    max_pairs: int = 200_000,
) -> dict[str, Any]:
    """Score adjacent PCL pairs against PHerc0139 team traces (SpiraFolia/bench/pcl.py rule: <=8 vox)."""
    axis_p = CACHE_ROOT / "refs/spirafolia/bench/PHerc0139_axis_9um.json"
    traces_dir = CACHE_ROOT / "traces/PHerc0139"
    if not axis_p.exists() or not traces_dir.exists():
        return {"status": "skipped", "reason": "Missing PHerc0139 axis or traces."}
    if not pairs:
        return {"status": "skipped", "reason": "No PCL pairs to score."}

    import re as _re

    axis_fn, sense = h2h._load_axis_callable(axis_p, scale=1.0, sense=-1)
    origin = h2h.P139_ORIGIN_ZYX
    shape = h2h.P139_SHAPE_ZYX

    by_trace: dict[int, tuple[np.ndarray, np.ndarray]] = {}
    for seg_d in sorted(traces_dir.iterdir()):
        if not seg_d.is_dir():
            continue
        m = _re.search(r"__w(\d+)_|-w(\d+)_", seg_d.name)
        if not m:
            continue
        w = int(m.group(1) or m.group(2))
        if not (23 <= w <= 59) or (41 <= w <= 46) or not (seg_d / "x.tif").exists():
            continue
        arr = np.stack([tifffile.imread(seg_d / f"{c}.tif") for c in "zyx"], axis=-1).astype(np.float64)
        v = (arr > 0.0).all(axis=-1)
        quad = v[:-1, :-1] & v[1:, :-1] & v[:-1, 1:] & v[1:, 1:]
        p_pts = arr[:-1, :-1][quad] - origin
        c_idx = np.nonzero(quad)[1]
        in_z = (p_pts[:, 0] >= 0.0) & (p_pts[:, 0] < shape[0])
        p_pts, c_idx = p_pts[in_z], c_idx[in_z]
        if len(p_pts) == 0:
            continue
        t_unw = h2h._unwrap_along_cols(h2h._turn_angle(p_pts + origin, axis_fn, sense), c_idx)
        by_trace[w] = (p_pts.astype(np.float32), t_unw)

    rng_al = np.random.default_rng(0)
    off: dict[int, int] = {}
    turn_scale = 2.0 * np.pi * 1200.0
    for w in sorted(by_trace):
        if (w - 1) not in by_trace:
            off[w] = 0
            continue
        p_cur, u_cur = by_trace[w]
        p_prv, u_prv = by_trace[w - 1]
        ia = rng_al.choice(len(p_cur), min(len(p_cur), 40_000), replace=False)
        ib = rng_al.choice(len(p_prv), min(len(p_prv), 150_000), replace=False)
        tree_al = cKDTree(np.c_[p_prv[ib, 0], u_prv[ib] * turn_scale])
        hits_k = {
            k: int(np.isfinite(tree_al.query(np.c_[p_cur[ia, 0], (u_cur[ia] + k) * turn_scale], distance_upper_bound=25.0, workers=4)[0]).sum())
            for k in range(-4, 5)
        }
        off[w] = off[w - 1] + max(hits_k, key=hits_k.get) + 1

    ls = sorted(by_trace)
    P = np.concatenate([by_trace[w][0] for w in ls])
    V = np.concatenate([by_trace[w][1] + off[w] for w in ls])
    L = np.concatenate([np.full(len(by_trace[w][0]), w, dtype=np.int32) for w in ls])
    groups = (L > 43).astype(np.int32)
    good = ~h2h._contradicting_points(P, V, groups, h2h.P139_SLAB_Z)
    P, V, groups = P[good], V[good], groups[good]
    tree = cKDTree(P)

    use_pairs = pairs if len(pairs) <= max_pairs else pairs[:max_pairs]
    pa = np.stack([p[0] for p in use_pairs], axis=0) - origin
    pb = np.stack([p[1] for p in use_pairs], axis=0) - origin
    dw = np.asarray([p[2] for p in use_pairs], dtype=np.float64)

    da, ia = tree.query(pa, distance_upper_bound=8.0, workers=4)
    db, ib = tree.query(pb, distance_upper_bound=8.0, workers=4)
    ok = np.isfinite(da) & np.isfinite(db)
    if ok.any():
        ok[ok] = groups[ia[ok]] == groups[ib[ok]]
    if not ok.any():
        return {"status": "ok", "pairs_total": len(use_pairs), "pairs_checked": 0, "exact_pct": None, "within_one_pct": None}

    ia_o, ib_o, dw_o = ia[ok], ib[ok], dw[ok]
    ref_dw = V[ib_o] - V[ia_o]
    err_pos = np.abs(np.rint(dw_o - ref_dw))
    err_neg = np.abs(np.rint(dw_o + ref_dw))
    # Primary uses direct sign match (sense=-1); report flipped check for sign auditing
    use_neg = float((err_neg == 0).mean()) > float((err_pos == 0).mean()) + 0.15
    err_direct = err_pos
    err_aligned = err_neg if use_neg else err_pos
    m1 = np.abs(np.rint(dw_o)) == 1
    mgt1 = np.abs(np.rint(dw_o)) > 1
    return {
        "status": "ok",
        "pairs_total": len(use_pairs),
        "pairs_checked": int(ok.sum()),
        "exact_pct": round(100.0 * float((err_direct == 0).mean()), 2),
        "within_one_pct": round(100.0 * float((err_direct <= 1).mean()), 2),
        "sign_aligned_exact_pct": round(100.0 * float((err_aligned == 0).mean()), 2),
        "sign_aligned_within_one_pct": round(100.0 * float((err_aligned <= 1).mean()), 2),
        "dominant_sign_relative_to_sense_minus1": -1 if use_neg else 1,
        "step_1_count": int(m1.sum()),
        "step_1_exact_pct": round(100.0 * float((err_direct[m1] == 0).mean()), 2) if m1.any() else None,
        "step_gt1_count": int(mgt1.sum()),
        "step_gt1_exact_pct": round(100.0 * float((err_direct[mgt1] == 0).mean()), 2) if mgt1.any() else None,
        "spirafolia_0.5.0_ref": {"pairs_total": 153769, "pairs_checked": 54280, "exact_pct": 91.6, "within_one_pct": 99.35},
    }


def _score_pcl_phercparis4(
    pairs: list[tuple[np.ndarray, np.ndarray, float]],
    *,
    z_ranges: tuple[tuple[str, tuple[int, int]], ...] = (
        ("all", (0, 20000)),
        ("z13824_14592", (13824, 14592)),
        ("z15232_16000", (15232, 16000)),
    ),
) -> dict[str, Any]:
    """Score adjacent PCL pairs against PHercParis4 hand-made segments (<=8 vox, <=3 along normal)."""
    _assert_public_p4()
    p4_dir = CACHE_ROOT / "paris4"
    umb_p = p4_dir / "umbilicus.json"
    seg_root = p4_dir / "hand_segments"
    if not umb_p.exists() or not seg_root.is_dir():
        return {"status": "skipped", "reason": "Missing PHercParis4 umbilicus or hand_segments."}
    if not pairs:
        return {"status": "skipped", "reason": "No PCL pairs to score."}

    axis_fn, sense = h2h._load_axis_callable(umb_p, scale=1.0, sense=1)
    pa_all = np.stack([p[0] for p in pairs], axis=0)
    pb_all = np.stack([p[1] for p in pairs], axis=0)
    dw_all = np.asarray([p[2] for p in pairs], dtype=np.float64)

    # Pre-load hand-made segments in L2 (9.6 um = L0 / 4.0) frame
    segs: list[tuple[str, np.ndarray, np.ndarray, np.ndarray, float, float]] = []
    for sd in sorted(seg_root.iterdir()):
        if not sd.is_dir() or not (sd / "x.tif").exists():
            continue
        arr = np.stack([tifffile.imread(sd / f"{c}.tif")[::2, ::2] for c in "zyx"], axis=-1).astype(np.float64)
        ok = (arr > 0.0).all(axis=-1)
        arr = arr / 4.0
        arr[~ok] = np.nan
        if min(arr.shape[:2]) < 2 or int(ok.sum()) < 50:
            continue
        turns = np.full(arr.shape[:2], np.nan, dtype=np.float64)
        turns[ok] = h2h._turn_angle(arr[ok], axis_fn, sense)
        turns_u = h2h._follow_grid_turns(turns)
        with np.errstate(all="ignore"):
            nrm = np.cross(np.gradient(arr, axis=0), np.gradient(arr, axis=1))
            nrm = nrm / np.linalg.norm(nrm, axis=-1, keepdims=True)
        good = np.isfinite(turns_u) & np.isfinite(nrm).all(axis=-1)
        if not good.any():
            continue
        pts = arr[good].astype(np.float32)
        segs.append((sd.name, pts, nrm[good].astype(np.float32), turns_u[good], float(pts[:, 0].min()), float(pts[:, 0].max())))

    out: dict[str, Any] = {
        "n_hand_segments_loaded": len(segs),
        "spirafolia_0.5.0_ref": {
            "z13824_14592": {"pairs_total": 37306, "pairs_checked": 4686, "exact_pct": 97.0, "within_one_pct": 99.96},
            "z15232_16000": {"pairs_total": 34723, "pairs_checked": 6104, "exact_pct": 99.0, "within_one_pct": 99.97},
        },
        "by_range": {},
    }
    for tag, (z0, z1) in z_ranges:
        in_z = (
            (pa_all[:, 0] >= z0) & (pa_all[:, 0] < z1)
            & (pb_all[:, 0] >= z0) & (pb_all[:, 0] < z1)
        )
        idx_z = np.flatnonzero(in_z)
        if not len(idx_z):
            out["by_range"][tag] = {"pairs_total": 0, "pairs_checked": 0, "exact_pct": None, "within_one_pct": None}
            continue
        pa, pb, dw = pa_all[idx_z], pb_all[idx_z], dw_all[idx_z]
        best_dist = np.full(len(idx_z), np.inf, dtype=np.float64)
        best_ref_dw = np.full(len(idx_z), np.nan, dtype=np.float64)

        for _, s_pts, s_nrm, s_trn, sz0, sz1 in segs:
            if sz1 < z0 - 8.0 or sz0 > z1 + 8.0:
                continue
            cand = (
                (pa[:, 0] >= sz0 - 8.0) & (pa[:, 0] <= sz1 + 8.0)
                & (pb[:, 0] >= sz0 - 8.0) & (pb[:, 0] <= sz1 + 8.0)
            )
            c_idx = np.flatnonzero(cand)
            if not len(c_idx):
                continue
            tree = cKDTree(s_pts)
            da, ia = tree.query(pa[c_idx], distance_upper_bound=8.0, workers=4)
            db, ib = tree.query(pb[c_idx], distance_upper_bound=8.0, workers=4)
            both = np.isfinite(da) & np.isfinite(db)
            if not both.any():
                continue
            b_idx = c_idx[both]
            ia_b, ib_b = ia[both], ib[both]
            na = np.abs(np.sum((pa[b_idx] - s_pts[ia_b]) * s_nrm[ia_b], axis=1))
            nb = np.abs(np.sum((pb[b_idx] - s_pts[ib_b]) * s_nrm[ib_b], axis=1))
            keep = (na <= 3.0) & (nb <= 3.0)
            if not keep.any():
                continue
            k_idx = b_idx[keep]
            score_d = np.maximum(da[both][keep], db[both][keep])
            better = score_d < best_dist[k_idx]
            upd = k_idx[better]
            best_dist[upd] = score_d[better]
            best_ref_dw[upd] = s_trn[ib_b[keep][better]] - s_trn[ia_b[keep][better]]

        chk = np.isfinite(best_ref_dw)
        if not chk.any():
            out["by_range"][tag] = {"pairs_total": int(len(idx_z)), "pairs_checked": 0, "exact_pct": None, "within_one_pct": None}
            continue
        dw_c, ref_c = dw[chk], best_ref_dw[chk]
        err_pos = np.abs(np.rint(dw_c - ref_c))
        err_neg = np.abs(np.rint(dw_c + ref_c))
        use_neg = float((err_neg == 0).mean()) > float((err_pos == 0).mean()) + 0.15
        err_al = err_neg if use_neg else err_pos
        m1 = np.abs(np.rint(dw_c)) == 1
        mgt1 = np.abs(np.rint(dw_c)) > 1
        out["by_range"][tag] = {
            "pairs_total": int(len(idx_z)),
            "pairs_checked": int(chk.sum()),
            "exact_pct": round(100.0 * float((err_pos == 0).mean()), 2),
            "within_one_pct": round(100.0 * float((err_pos <= 1).mean()), 2),
            "sign_aligned_exact_pct": round(100.0 * float((err_al == 0).mean()), 2),
            "sign_aligned_within_one_pct": round(100.0 * float((err_al <= 1).mean()), 2),
            "dominant_sign_relative_to_sense_plus1": -1 if use_neg else 1,
            "step_1_count": int(m1.sum()),
            "step_1_exact_pct": round(100.0 * float((err_pos[m1] == 0).mean()), 2) if m1.any() else None,
            "step_gt1_count": int(mgt1.sum()),
            "step_gt1_exact_pct": round(100.0 * float((err_pos[mgt1] == 0).mean()), 2) if mgt1.any() else None,
        }
    return out


def mode_pcl_eval(args: argparse.Namespace) -> dict[str, Any]:
    plan = {
        "mode": "pcl-eval",
        "p139_dir": str(args.p139_dir) if args.p139_dir else None,
        "p4_dir": str(args.p4_dir) if args.p4_dir else None,
        "p139_pcl": str(args.p139_pcl) if args.p139_pcl else None,
        "p4_pcl": str(args.p4_pcl) if args.p4_pcl else None,
        "protocol": (
            "SpiraFolia/bench/pcl.py verbatim rule (PHerc0139 traces <=8 vox; "
            "PHercParis4 hand-made segments <=8 vox & <=3 vox along normal) + "
            "VC3D tifxyz schema check (villa/lasagna/tifxyz_format.md + certificate.tif)"
        ),
        "out": str(args.out),
    }
    if args.dry_run:
        return {"dry_run": True, **plan}

    out: dict[str, Any] = {
        "schema": "atlas_v62_pcl_constraints_summary",
        "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "plan": plan,
        "scrolls": {},
    }

    for scroll, dir_arg, pcl_override in (
        ("PHerc0139", args.p139_dir, args.p139_pcl),
        ("PHercParis4", args.p4_dir, args.p4_pcl),
    ):
        if dir_arg is None and pcl_override is None:
            out["scrolls"][scroll] = {"status": "skipped", "reason": f"Neither --{scroll.lower()}-dir nor pcl override provided"}
            continue
        bdir = _resolve_bundle_dir(dir_arg) if dir_arg is not None else None
        pcl_path = Path(pcl_override) if pcl_override is not None else (bdir / "relative_windings.json")
        entry: dict[str, Any] = {"status": "ok"}
        if bdir is not None and bdir.exists():
            entry["tifxyz_validation"] = _validate_tifxyz_bundle(bdir)
        pcl_schema, pairs = _validate_and_extract_pcl_pairs(pcl_path)
        entry["pcl_schema"] = pcl_schema
        if pairs:
            if scroll == "PHerc0139":
                entry["pcl_pair_accuracy"] = _score_pcl_pherc0139(pairs, max_pairs=int(args.max_pcl_pairs))
            else:
                entry["pcl_pair_accuracy"] = _score_pcl_phercparis4(pairs)
        else:
            entry["pcl_pair_accuracy"] = {"status": "skipped_no_vc_v1_pairs"}
        out["scrolls"][scroll] = entry
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument(
        "--mode",
        required=True,
        choices=("full-scroll-h2h", "cert-fp", "pcl-eval", "p4-zero-click-greek", "aggregate-atlas"),
    )
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--input-scale", type=float, default=None, help="Override coordinate scale (default 1.0, already in base frame).")
    ap.add_argument("--out", type=Path, default=None)
    # full-scroll-h2h args
    ap.add_argument("--p139-dir", type=Path, default=None)
    ap.add_argument("--p4-dir", type=Path, default=None)
    ap.add_argument("--max-pts", type=int, default=1_000_000)
    # cert-fp args
    ap.add_argument("--p0332-dir", type=Path, default=None)
    ap.add_argument("--p1451-dir", type=Path, default=None)
    # pcl-eval args
    ap.add_argument("--p139-pcl", type=Path, default=None)
    ap.add_argument("--p4-pcl", type=Path, default=None)
    ap.add_argument("--max-pcl-pairs", type=int, default=200_000)
    # p4-zero-click-greek args
    ap.add_argument("--z-range", nargs=2, type=int, default=[14600, 15600])
    ap.add_argument("--xy-box", nargs=4, type=int, default=None, help="Optional L2 box: X0 X1 Y0 Y1.")
    ap.add_argument("--max-wraps", type=int, default=5)
    ap.add_argument("--min-cc-pts", type=int, default=200)
    ap.add_argument("--largest-cc", action="store_true")
    ap.add_argument("--rank-by", choices=("hits", "ink"), default="hits")
    ap.add_argument("--upsample-factor", type=int, default=None)
    ap.add_argument("--enable-dp-snap", action="store_true")
    ap.add_argument("--use-argus-v3", action="store_true")
    ap.add_argument("--out-npz", type=Path, default=RESULTS_DIR / "p4_zero_click_greek_v6_arrays.npz")
    # aggregate-atlas args
    ap.add_argument("--atlas-dir", type=Path, default=CACHE_ROOT / "atlas_v6_gcs")
    ap.add_argument("--fallback-dir", type=Path, default=None, help="Optional v6.1 native fallback dir overlaid before v6.2.")
    ap.add_argument("--overlay-dir", type=Path, default=None, help="Optional v6.2 downloads dir overlaid/deduped by scroll.")
    ap.add_argument("--verify-sha256", action="store_true")
    args = ap.parse_args()

    default_outs = {
        "full-scroll-h2h": RESULTS_DIR / "atlas_v6_full_scroll_h2h.json",
        "cert-fp": RESULTS_DIR / "atlas_v6_cert_fp.json",
        "pcl-eval": RESULTS_DIR / "atlas_v62_pcl_constraints_summary.json",
        "p4-zero-click-greek": RESULTS_DIR / "p4_zero_click_greek_v6_summary.json",
        "aggregate-atlas": RESULTS_DIR / "atlas_v6_summary.json",
    }
    if args.out is None:
        args.out = default_outs[args.mode]

    handlers = {
        "full-scroll-h2h": mode_full_scroll_h2h,
        "cert-fp": mode_cert_fp,
        "pcl-eval": mode_pcl_eval,
        "p4-zero-click-greek": mode_p4_zero_click_greek,
        "aggregate-atlas": mode_aggregate_atlas,
    }
    res = handlers[args.mode](args)
    if args.dry_run:
        print(json.dumps(res, indent=2))
        return 0
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(res, indent=2, default=str) + "\n")
    print(f"[done:{args.mode}] Wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
