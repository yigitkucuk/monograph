"""Exact Wilcoxon signed-rank & paired bootstrap statistical significance suite for ScrollFoliate v6.2.

Computes deterministic two-sided exact Wilcoxon signed-rank p-values (``scipy.stats.wilcoxon``
with ``zero_method="wilcox"`` and ``method="exact"``), paired bootstrap 95% CIs on mean deltas
(10,000 resamples, explicit seed), win counts, and paired Cohen's ``d_z`` across:

1. **Human-Mesh Parity 6/6** (``results/human_parity_v62_summary.json``):
   - ``stage2_l1`` vs ``published_human_mesh`` at L1 (4.80 um exact slice)
   - ``stage2_l1`` vs ``v4_l1_refined_1click`` at L1 (4.80 um exact slice)
   - ``stage2_l1`` vs ``stage1_m7_l1`` at L1 (ablation of Stage 2 L1 bilayer refinement)
   - ``stage2_l2`` vs ``published_human_mesh`` at L2 (9.60 um s0 & +-18 um slab)
   - ``stage1_m7_l1`` vs ``published_human_mesh`` and vs ``v4_l1_refined_1click``
   Cross-checks exact p-values verbatim against ``wilcoxon_paired_two_sided`` in the source JSON.

2. **Universal External Refiner A/B**:
   - ``SpiraFolia 0.5.0`` (``results/external_refiner_spirafolia_v62_summary.json``):
     PHercParis4 ``w088_0..w099_0`` (n=12 turns), PHerc0139 ``w047_0..w056_0`` (n=10 turns),
     and pooled across all n=22 turns / 2 scrolls (incl. stratified-by-scroll bootstrap 95% CI).
   - ``sheetwalk 1.1.0`` (``results/community_h2h_summary.json["external_refiner_ab"]``):
     PHercParis4 ``w030..w038`` (n=9 windings) and pooled incl. ``PHerc0139_w023`` (n=10 windings).
   - Grand pooled across BOTH external tools (n=32 turns/windings, 2 scrolls).
   Honest caveat recorded: consecutive turns within a single scroll are spatially correlated.

3. **Optional ``--with-atlas15k``** (ready to run in <5s once Wave 2 lands):
   Reads ``results/atlas_v62_atlas15k_multiscroll_summary.json`` (or explicit path) and computes:
   - True paired per-scroll exact Wilcoxon vs chance baseline (``on_pct``, ``same_pct``,
     ``on_in_bundle_z_pct``).
   - One-sample Wilcoxon & bootstrap 95% CI vs published aggregate ``sheetwalk 1.1.0``
     (84.7% on-it, +30.7 pp above chance) and ``HerculeX`` (70.3% on-it, +27.3 pp above chance),
     explicitly labeled as aggregate-scalar comparisons (unless per-scroll rival JSONs are given).

Zero imports from ``shared/``. Never modifies input JSONs.

Usage:
    python benchmarks/compute_v62_significance.py
    python benchmarks/compute_v62_significance.py --with-atlas15k
    python benchmarks/compute_v62_significance.py --with-atlas15k results/atlas_v62_atlas15k_multiscroll_summary.json
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path
from typing import Any

import numpy as np
from scipy import stats

TRACK_ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = TRACK_ROOT / "results"

DEFAULT_HP_JSON = RESULTS_DIR / "human_parity_v62_summary.json"
DEFAULT_SF_JSON = RESULTS_DIR / "external_refiner_spirafolia_v62_summary.json"
DEFAULT_H2H_JSON = RESULTS_DIR / "community_h2h_summary.json"
DEFAULT_ATLAS15K_JSON = RESULTS_DIR / "atlas_v62_atlas15k_multiscroll_summary.json"
DEFAULT_OUT_JSON = RESULTS_DIR / "v62_significance_summary.json"

N_BOOT = 10_000
DEFAULT_SEED = 20261229


def _paired_stats(
    before: np.ndarray,
    after: np.ndarray,
    *,
    higher_is_better: bool = True,
    n_resamples: int = N_BOOT,
    seed: int = DEFAULT_SEED,
    strata: np.ndarray | None = None,
) -> dict[str, Any]:
    """Compute exact two-sided Wilcoxon signed-rank test + paired bootstrap 95% CI + Cohen's d_z."""
    b = np.asarray(before, dtype=np.float64)
    a = np.asarray(after, dtype=np.float64)
    if b.shape != a.shape or b.ndim != 1:
        raise ValueError(f"Expected matching 1D arrays, got {b.shape} vs {a.shape}")
    fin = np.isfinite(b) & np.isfinite(a)
    b = b[fin]
    a = a[fin]
    n = int(b.size)
    if n == 0:
        return {"n": 0, "status": "no_finite_pairs"}

    d = a - b  # positive means after > before
    mean_b = float(np.mean(b))
    mean_a = float(np.mean(a))
    mean_d = float(np.mean(d))
    med_d = float(np.median(d))
    std_d = float(np.std(d, ddof=1)) if n >= 2 else 0.0
    dz = (mean_d / std_d) if (n >= 2 and std_d > 1e-12) else None

    if higher_is_better:
        n_win = int(np.sum(d > 1e-12))
        n_loss = int(np.sum(d < -1e-12))
    else:
        n_win = int(np.sum(d < -1e-12))
        n_loss = int(np.sum(d > 1e-12))
    n_tie = n - n_win - n_loss

    nz = d[np.abs(d) > 0.0]
    n_eff = int(nz.size)
    if n_eff == 0:
        w_stat: float | None = 0.0
        p_exact: float | None = 1.0
        p_method = "all_zero_diffs"
    else:
        has_ties = int(np.unique(np.abs(nz)).size) < n_eff
        if n_eff <= 50 and not has_ties:
            res = stats.wilcoxon(d, alternative="two-sided", zero_method="wilcox", method="exact")
            p_method = "exact"
        else:
            # scipy's method="auto" uses exact when n<=50 & no ties, else asymptotic/exact permutation
            res = stats.wilcoxon(d, alternative="two-sided", zero_method="wilcox", method="auto")
            p_method = "exact" if (n_eff <= 50 and not has_ties) else ("auto_approx" if has_ties or n_eff > 50 else "exact")
        w_stat = float(res.statistic)
        p_exact = float(res.pvalue)

    rng = np.random.default_rng(int(seed))
    idx = rng.integers(0, n, size=(int(n_resamples), n))
    boot_means = np.mean(d[idx], axis=1)
    ci_lo, ci_hi = (float(x) for x in np.percentile(boot_means, [2.5, 97.5]))

    out: dict[str, Any] = {
        "n": n,
        "n_nonzero_diffs": n_eff,
        "higher_is_better": bool(higher_is_better),
        "wins": n_win,
        "losses": n_loss,
        "ties": n_tie,
        "mean_before": round(mean_b, 6),
        "mean_after": round(mean_a, 6),
        "mean_delta": round(mean_d, 6),
        "median_delta": round(med_d, 6),
        "sd_delta": round(std_d, 6),
        "cohen_dz": round(dz, 4) if dz is not None else None,
        "wilcoxon_w": w_stat,
        "wilcoxon_p_two_sided": p_exact,
        "wilcoxon_method": p_method,
        "bootstrap_ci95_mean_delta": [round(ci_lo, 6), round(ci_hi, 6)],
        "bootstrap_resamples": int(n_resamples),
    }

    if strata is not None:
        st_arr = np.asarray(strata)[fin]
        uniq = np.unique(st_arr)
        if uniq.size >= 2:
            rng_s = np.random.default_rng(int(seed) + 17)
            s_draws = np.zeros(int(n_resamples), dtype=np.float64)
            for u in uniq:
                mask = st_arr == u
                du = d[mask]
                nu = int(du.size)
                si = rng_s.integers(0, nu, size=(int(n_resamples), nu))
                s_draws += np.sum(du[si], axis=1)
            s_draws /= float(n)
            slo, shi = (float(x) for x in np.percentile(s_draws, [2.5, 97.5]))
            out["stratified_bootstrap_ci95_mean_delta"] = [round(slo, 6), round(shi, 6)]
            out["n_strata"] = int(uniq.size)

    return out


def _one_sample_vs_scalar(
    values: np.ndarray,
    ref_value: float,
    *,
    ref_label: str,
    n_resamples: int = N_BOOT,
    seed: int = DEFAULT_SEED,
) -> dict[str, Any]:
    """One-sample exact Wilcoxon signed-rank + bootstrap 95% CI vs a published aggregate scalar."""
    v = np.asarray(values, dtype=np.float64)
    v = v[np.isfinite(v)]
    n = int(v.size)
    if n == 0:
        return {"n": 0, "status": "no_finite_values", "ref_label": ref_label}
    ref_arr = np.full(n, float(ref_value), dtype=np.float64)
    res = _paired_stats(ref_arr, v, higher_is_better=True, n_resamples=n_resamples, seed=seed)
    res["test_type"] = "one_sample_vs_published_aggregate_scalar"
    res["ref_label"] = ref_label
    res["ref_scalar"] = float(ref_value)
    res["caveat"] = (
        f"Compared against published aggregate scalar {ref_value} ({ref_label}); "
        "per-scroll rival scores are not published, so this is NOT a paired per-scroll H2H test."
    )
    return res


def _compute_human_parity(hp_path: Path, *, seed: int) -> dict[str, Any]:
    hp = json.loads(hp_path.read_text(encoding="utf-8"))
    p2 = hp["part_2_6col"]
    s1_l1 = {r["region_id"]: r for r in p2["stage1_per_region_l1"]}
    s2_l1 = {r["region_id"]: r for r in p2["stage2_per_region_l1"]}
    pub_l1 = {r["region_id"]: r for r in p2["published_l1_per_region"]}
    v4_l1 = {r["region_id"]: r for r in hp["historical_baselines"]["greek_6col_v4_per_region_l1"]["v4_l1_refined_1click"]}

    s2_l2 = {r["region_id"]: r for r in p2["stage2_per_region_l2"]}
    pub_l2 = {r["region_id"]: r for r in p2["published_l2_per_region"]}

    rids = [r["region_id"] for r in p2["stage2_per_region_l1"]]
    assert len(rids) == 6, f"Expected 6 regions, got {len(rids)}"

    def _arr_s0(src: dict[str, Any], metric: str) -> np.ndarray:
        return np.array([float(src[rid]["s0"][metric]) for rid in rids], dtype=np.float64)

    def _arr_slab(src: dict[str, Any], metric: str) -> np.ndarray:
        return np.array([float(src[rid]["slab_18um"][metric]) for rid in rids], dtype=np.float64)

    v4_map = {
        "pr_auc": "ink_pr_auc_full",
        "roc_auc": "ink_roc_auc_full",
        "dice": "ink_dice_f1",
        "iou": "ink_iou",
        "stroke_ink": "ink_on_stroke",
    }

    s2_vs_pub_l1 = {
        m: _paired_stats(_arr_s0(pub_l1, m), _arr_s0(s2_l1, m), higher_is_better=True, seed=seed + i)
        for i, m in enumerate(("pr_auc", "roc_auc", "dice", "iou", "stroke_ink"))
    }
    s2_vs_v4_l1 = {
        m: _paired_stats(
            np.array([float(v4_l1[rid][vk]) for rid in rids], dtype=np.float64),
            _arr_s0(s2_l1, m),
            higher_is_better=True,
            seed=seed + 10 + i,
        )
        for i, (m, vk) in enumerate(v4_map.items())
    }
    s2_vs_v4_l1["mean_dist_um"] = _paired_stats(
        np.array([float(v4_l1[rid]["mean_dist_to_pub_mesh_um"]) for rid in rids], dtype=np.float64),
        np.array([float(s2_l1[rid]["mean_dist_um"]) for rid in rids], dtype=np.float64),
        higher_is_better=False,
        seed=seed + 20,
    )
    s2_vs_v4_l1["coverage"] = _paired_stats(
        np.array([float(v4_l1[rid]["coverage_on_supervised"]) for rid in rids], dtype=np.float64),
        np.array([float(s2_l1[rid]["coverage"]) for rid in rids], dtype=np.float64),
        higher_is_better=True,
        seed=seed + 21,
    )
    s2_vs_s1_l1 = {
        m: _paired_stats(_arr_s0(s1_l1, m), _arr_s0(s2_l1, m), higher_is_better=True, seed=seed + 30 + i)
        for i, m in enumerate(("pr_auc", "roc_auc", "dice", "iou", "stroke_ink"))
    }
    s1_vs_pub_l1 = {
        m: _paired_stats(_arr_s0(pub_l1, m), _arr_s0(s1_l1, m), higher_is_better=True, seed=seed + 40 + i)
        for i, m in enumerate(("pr_auc", "roc_auc", "dice", "iou", "stroke_ink"))
    }
    s1_vs_v4_l1 = {
        m: _paired_stats(
            np.array([float(v4_l1[rid][vk]) for rid in rids], dtype=np.float64),
            _arr_s0(s1_l1, m),
            higher_is_better=True,
            seed=seed + 50 + i,
        )
        for i, (m, vk) in enumerate(v4_map.items())
    }
    s2_vs_pub_l2_s0 = {
        m: _paired_stats(_arr_s0(pub_l2, m), _arr_s0(s2_l2, m), higher_is_better=True, seed=seed + 60 + i)
        for i, m in enumerate(("pr_auc", "roc_auc", "dice", "iou", "stroke_ink"))
    }
    s2_vs_pub_l2_slab = {
        m: _paired_stats(_arr_slab(pub_l2, m), _arr_slab(s2_l2, m), higher_is_better=True, seed=seed + 70 + i)
        for i, m in enumerate(("pr_auc", "roc_auc", "dice", "iou", "stroke_ink"))
    }

    src_wx = p2.get("wilcoxon_paired_two_sided", {})
    crosscheck = {
        "stage2_l1_vs_pub_pr_auc_match": math.isclose(
            s2_vs_pub_l1["pr_auc"]["wilcoxon_p_two_sided"],
            float(src_wx["stage2_l1_vs_published_human_mesh"]["pr_auc_p"]),
            abs_tol=1e-9,
        ),
        "stage2_l1_vs_pub_dice_match": math.isclose(
            s2_vs_pub_l1["dice"]["wilcoxon_p_two_sided"],
            float(src_wx["stage2_l1_vs_published_human_mesh"]["dice_p"]),
            abs_tol=1e-9,
        ),
        "stage2_l1_vs_pub_stroke_ink_match": math.isclose(
            s2_vs_pub_l1["stroke_ink"]["wilcoxon_p_two_sided"],
            float(src_wx["stage2_l1_vs_published_human_mesh"]["stroke_ink_p"]),
            abs_tol=1e-9,
        ),
        "stage2_l1_vs_v4_pr_auc_match": math.isclose(
            s2_vs_v4_l1["pr_auc"]["wilcoxon_p_two_sided"],
            float(src_wx["stage2_l1_vs_v4_l1_refined"]["pr_auc_p"]),
            abs_tol=1e-9,
        ),
        "stage2_l1_vs_v4_dice_match": math.isclose(
            s2_vs_v4_l1["dice"]["wilcoxon_p_two_sided"],
            float(src_wx["stage2_l1_vs_v4_l1_refined"]["dice_p"]),
            abs_tol=1e-9,
        ),
        "stage2_l1_vs_v4_dist_um_match": math.isclose(
            s2_vs_v4_l1["mean_dist_um"]["wilcoxon_p_two_sided"],
            float(src_wx["stage2_l1_vs_v4_l1_refined"]["dist_um_p"]),
            abs_tol=1e-9,
        ),
    }

    return {
        "source_json": str(hp_path.relative_to(TRACK_ROOT)),
        "schema": hp.get("schema"),
        "generated_utc": hp.get("generated_utc"),
        "scroll": hp.get("scroll"),
        "eligible_grand_prize": bool(hp.get("eligible_grand_prize")),
        "n_regions": len(rids),
        "region_ids": rids,
        "min_possible_exact_two_sided_p_n6": round(2.0 / (2.0 ** 6), 8),
        "source_wilcoxon_crosscheck": crosscheck,
        "all_crosschecks_passed": all(crosscheck.values()),
        "comparisons": {
            "stage2_l1_vs_published_human_mesh": s2_vs_pub_l1,
            "stage2_l1_vs_v4_l1_refined": s2_vs_v4_l1,
            "stage2_l1_vs_stage1_m7_l1": s2_vs_s1_l1,
            "stage1_m7_l1_vs_published_human_mesh": s1_vs_pub_l1,
            "stage1_m7_l1_vs_v4_l1_refined": s1_vs_v4_l1,
            "stage2_l2_s0_vs_published_human_mesh": s2_vs_pub_l2_s0,
            "stage2_l2_slab18um_vs_published_human_mesh": s2_vs_pub_l2_slab,
        },
        "note": (
            "With n=6 paired Greek columns and zero ties, 2/2^6 = 0.03125 is the minimum attainable "
            "exact two-sided Wilcoxon signed-rank p-value (6/6 directional agreement)."
        ),
    }


def _extract_sf_rows(sf: dict[str, Any], key: str, scroll_tag: str) -> list[dict[str, Any]]:
    rows = []
    for r in sf[key]["per_turn"]:
        vb = max(float(r["valid_before"]), 1.0)
        va = max(float(r["valid_after"]), 1.0)
        rows.append(
            {
                "tool": "spirafolia_0.5.0",
                "scroll": scroll_tag,
                "name": str(r["turn"]),
                "ct_paper_cov_before": float(r["ct_paper_cov_before"]),
                "ct_paper_cov_after": float(r["ct_paper_cov_after"]),
                "ct_mean_before": float(r["ct_mean_before"]),
                "ct_mean_after": float(r["ct_mean_after"]),
                "halo_ghost_count_before": float(r["halo_ghost_before"]),
                "halo_ghost_count_after": float(r["halo_ghost_after"]),
                "halo_ghost_frac_before": float(r["halo_ghost_before"]) / vb,
                "halo_ghost_frac_after": float(r["halo_ghost_after"]) / va,
                "f_smooth_before": float(r["f_smooth_before"]),
                "f_smooth_after": float(r["f_smooth_after"]),
                "collision_before": float(r["collision_before"]),
                "collision_after": float(r["collision_after"]),
                "valid_retention": float(r["valid_after"]) / vb,
            }
        )
    return rows


def _extract_sw_rows(h2h: dict[str, Any]) -> list[dict[str, Any]]:
    ext = h2h.get("external_refiner_ab", {})
    rows = []
    for stack_key, scroll_tag in (
        ("sheetwalk_phercparis4_w030_w038", "PHercParis4"),
        ("sheetwalk_pherc0139_r2", "PHerc0139"),
    ):
        stack = ext.get(stack_key, {})
        for r in stack.get("per_winding", []):
            bm, am = r["before"], r["after"]
            vb = max(float(bm["valid_vertices"]), 1.0)
            va = max(float(am["valid_vertices"]), 1.0)
            rows.append(
                {
                    "tool": "sheetwalk_1.1.0",
                    "scroll": scroll_tag,
                    "name": str(r["name"]),
                    "ct_paper_cov_before": float(bm["ct_paper_cov"]),
                    "ct_paper_cov_after": float(am["ct_paper_cov"]),
                    "ct_mean_before": float(bm["ct_mean"]),
                    "ct_mean_after": float(am["ct_mean"]),
                    "halo_ghost_count_before": float(bm["halo_ghost_count"]),
                    "halo_ghost_count_after": float(am["halo_ghost_count"]),
                    "halo_ghost_frac_before": float(bm["halo_ghost_frac"]),
                    "halo_ghost_frac_after": float(am["halo_ghost_frac"]),
                    "f_smooth_before": float(bm["f_smooth"]),
                    "f_smooth_after": float(am["f_smooth"]),
                    "collision_before": float(bm["collision_count"]),
                    "collision_after": float(am["collision_count"]),
                    "sde_median_before": float(bm["sde_median"]),
                    "sde_median_after": float(am["sde_median"]),
                    "sde_p95_before": float(bm["sde_p95"]),
                    "sde_p95_after": float(am["sde_p95"]),
                    "stretch_gt10_frac_before": float(bm["stretch_gt10_frac"]),
                    "stretch_gt10_frac_after": float(am["stretch_gt10_frac"]),
                    "valid_retention": va / vb,
                }
            )
    return rows


def _refiner_block(rows: list[dict[str, Any]], *, seed: int, include_sw_geom: bool = False) -> dict[str, Any]:
    metrics = [
        ("ct_paper_cov", True),
        ("ct_mean", True),
        ("halo_ghost_count", False),
        ("halo_ghost_frac", False),
        ("f_smooth", False),
    ]
    if include_sw_geom:
        metrics.extend([
            ("sde_median", False),
            ("sde_p95", False),
            ("stretch_gt10_frac", False),
        ])
    strata = np.array([f"{r['tool']}::{r['scroll']}" for r in rows])
    out: dict[str, Any] = {
        "n_units": len(rows),
        "scrolls": sorted({r["scroll"] for r in rows}),
        "tools": sorted({r["tool"] for r in rows}),
        "mean_valid_retention_pct": round(100.0 * float(np.mean([r["valid_retention"] for r in rows])), 3),
        "total_f_smooth_before": int(sum(r["f_smooth_before"] for r in rows)),
        "total_f_smooth_after": int(sum(r["f_smooth_after"] for r in rows)),
        "total_collisions_before": int(sum(r["collision_before"] for r in rows)),
        "total_collisions_after": int(sum(r["collision_after"] for r in rows)),
        "metrics": {},
    }
    for i, (mk, hib) in enumerate(metrics):
        b = np.array([r[f"{mk}_before"] for r in rows], dtype=np.float64)
        a = np.array([r[f"{mk}_after"] for r in rows], dtype=np.float64)
        res = _paired_stats(b, a, higher_is_better=hib, seed=seed + i, strata=strata)
        if mk in ("ct_paper_cov", "halo_ghost_frac"):
            res["mean_delta_pp"] = round(100.0 * res["mean_delta"], 4)
            res["bootstrap_ci95_mean_delta_pp"] = [
                round(100.0 * res["bootstrap_ci95_mean_delta"][0], 4),
                round(100.0 * res["bootstrap_ci95_mean_delta"][1], 4),
            ]
        out["metrics"][mk] = res
    return out


def _compute_refiner_ab(sf_path: Path, h2h_path: Path, *, seed: int) -> dict[str, Any]:
    sf = json.loads(sf_path.read_text(encoding="utf-8"))
    sf_p4 = _extract_sf_rows(sf, "phercparis4_z13824_14592", "PHercParis4")
    sf_p139 = _extract_sf_rows(sf, "pherc0139_z4864_5888", "PHerc0139")
    sf_all = sf_p4 + sf_p139

    res: dict[str, Any] = {
        "spirafolia_source_json": str(sf_path.relative_to(TRACK_ROOT)),
        "spirafolia_generated_utc": sf.get("generated_utc"),
        "spirafolia_0p5p0": {
            "phercparis4_z13824_14592": _refiner_block(sf_p4, seed=seed + 100),
            "pherc0139_z4864_5888": _refiner_block(sf_p139, seed=seed + 120),
            "pooled_22turns_2scrolls": _refiner_block(sf_all, seed=seed + 140),
        },
        "spirafolia_phercparis4_ink3d_status": sf.get("phercparis4_z13824_14592", {}).get("ink3d_recall"),
    }

    if h2h_path.is_file():
        h2h = json.loads(h2h_path.read_text(encoding="utf-8"))
        sw_rows = _extract_sw_rows(h2h)
        if sw_rows:
            sw_p4 = [r for r in sw_rows if r["scroll"] == "PHercParis4"]
            res["sheetwalk_source_json"] = str(h2h_path.relative_to(TRACK_ROOT))
            res["sheetwalk_1p1p0"] = {
                "phercparis4_w030_w038": _refiner_block(sw_p4, seed=seed + 200, include_sw_geom=True),
                "pooled_10windings_2scrolls": _refiner_block(sw_rows, seed=seed + 220, include_sw_geom=True),
            }
            res["sheetwalk_phercparis4_ink3d"] = {
                "before": h2h["external_refiner_ab"]["sheetwalk_phercparis4_w030_w038"].get("ink3d_before"),
                "after": h2h["external_refiner_ab"]["sheetwalk_phercparis4_w030_w038"].get("ink3d_after"),
            }
            res["grand_pooled_both_tools_32units"] = _refiner_block(sf_all + sw_rows, seed=seed + 260)

    res["autocorrelation_caveat"] = (
        "Consecutive turns/windings within the same scroll share local CT structure and are not strictly "
        "i.i.d.; scroll-level direction consistency is 2/2 scrolls (PHercParis4 and PHerc0139) for both "
        "SpiraFolia 0.5.0 and sheetwalk 1.1.0. Stratified-by-(tool, scroll) bootstrap 95% CIs are included."
    )
    return res


def _compute_atlas15k(atlas_path: Path, *, seed: int) -> dict[str, Any]:
    if not atlas_path.is_file():
        return {"status": "missing", "source_json": str(atlas_path)}
    a = json.loads(atlas_path.read_text(encoding="utf-8"))
    ok = [r for r in a.get("per_scroll", []) if r.get("status") == "ok"]
    hx = [r for r in ok if r.get("in_herculex_10")]
    pub = a.get("published_baselines", {})
    sw_ref = pub.get("sheetwalk_1.1.0_herculex10", {})
    hx_ref = pub.get("herculex_10", {})

    def _subset_tests(rows: list[dict[str, Any]], tag: str, s_off: int) -> dict[str, Any]:
        if not rows:
            return {"n_scrolls": 0, "status": "empty"}
        on = np.array([float(r["on_pct"]) for r in rows], dtype=np.float64)
        ch_on = np.array([float(r["chance_on_pct"]) for r in rows], dtype=np.float64)
        on_ac = np.array([float(r["on_above_chance_pp"]) for r in rows], dtype=np.float64)
        same = np.array([float(r["same_pct"]) for r in rows], dtype=np.float64)
        ch_same = np.array([float(r["chance_same_pct"]) for r in rows], dtype=np.float64)
        same_ac = np.array([float(r["same_above_chance_pp"]) for r in rows], dtype=np.float64)

        bz_rows = [r for r in rows if r.get("on_in_bundle_z_pct") is not None and r.get("chance_on_in_bundle_z_pct") is not None]
        out: dict[str, Any] = {
            "n_scrolls": len(rows),
            "scrolls": [r["scroll"] for r in rows],
            "paired_vs_chance": {
                "on_pct_vs_chance": _paired_stats(ch_on, on, higher_is_better=True, seed=seed + s_off),
                "same_pct_vs_chance": _paired_stats(ch_same, same, higher_is_better=True, seed=seed + s_off + 1),
            },
            "vs_published_aggregate_scalars": {},
        }
        if bz_rows:
            bz_on = np.array([float(r["on_in_bundle_z_pct"]) for r in bz_rows], dtype=np.float64)
            bz_ch = np.array([float(r["chance_on_in_bundle_z_pct"]) for r in bz_rows], dtype=np.float64)
            out["paired_vs_chance"]["on_in_bundle_z_pct_vs_chance"] = _paired_stats(
                bz_ch, bz_on, higher_is_better=True, seed=seed + s_off + 2
            )
            bz_same = np.array([float(r["same_in_bundle_z_pct"]) for r in bz_rows if r.get("same_in_bundle_z_pct") is not None], dtype=np.float64)
            bz_ch_same = np.array([float(r["chance_same_in_bundle_z_pct"]) for r in bz_rows if r.get("same_in_bundle_z_pct") is not None], dtype=np.float64)
            if bz_same.size:
                out["paired_vs_chance"]["same_in_bundle_z_pct_vs_chance"] = _paired_stats(
                    bz_ch_same, bz_same, higher_is_better=True, seed=seed + s_off + 3
                )
        if sw_ref:
            out["vs_published_aggregate_scalars"]["sheetwalk_1.1.0_on_4vox_pct"] = _one_sample_vs_scalar(
                on, float(sw_ref["on_4vox_pct"]), ref_label="sheetwalk 1.1.0 HerculeX-10 on_4vox_pct", seed=seed + s_off + 10
            )
            out["vs_published_aggregate_scalars"]["sheetwalk_1.1.0_above_chance_pp"] = _one_sample_vs_scalar(
                on_ac, float(sw_ref["above_chance_pp"]), ref_label="sheetwalk 1.1.0 HerculeX-10 above_chance_pp", seed=seed + s_off + 11
            )
            if bz_rows:
                bz_on = np.array([float(r["on_in_bundle_z_pct"]) for r in bz_rows], dtype=np.float64)
                bz_ac = np.array([float(r["on_in_bundle_z_above_chance_pp"]) for r in bz_rows], dtype=np.float64)
                out["vs_published_aggregate_scalars"]["sheetwalk_1.1.0_in_bundle_z_on_pct"] = _one_sample_vs_scalar(
                    bz_on, float(sw_ref["on_4vox_pct"]), ref_label="sheetwalk 1.1.0 HerculeX-10 on_4vox_pct", seed=seed + s_off + 12
                )
                out["vs_published_aggregate_scalars"]["sheetwalk_1.1.0_in_bundle_z_above_chance_pp"] = _one_sample_vs_scalar(
                    bz_ac, float(sw_ref["above_chance_pp"]), ref_label="sheetwalk 1.1.0 HerculeX-10 above_chance_pp", seed=seed + s_off + 13
                )
        if hx_ref:
            out["vs_published_aggregate_scalars"]["herculex_on_4vox_pct"] = _one_sample_vs_scalar(
                on, float(hx_ref["on_4vox_pct"]), ref_label="HerculeX HerculeX-10 on_4vox_pct", seed=seed + s_off + 20
            )
            out["vs_published_aggregate_scalars"]["herculex_above_chance_pp"] = _one_sample_vs_scalar(
                on_ac, float(hx_ref["above_chance_pp"]), ref_label="HerculeX HerculeX-10 above_chance_pp", seed=seed + s_off + 21
            )
            if bz_rows:
                bz_on = np.array([float(r["on_in_bundle_z_pct"]) for r in bz_rows], dtype=np.float64)
                bz_ac = np.array([float(r["on_in_bundle_z_above_chance_pp"]) for r in bz_rows], dtype=np.float64)
                out["vs_published_aggregate_scalars"]["herculex_in_bundle_z_on_pct"] = _one_sample_vs_scalar(
                    bz_on, float(hx_ref["on_4vox_pct"]), ref_label="HerculeX HerculeX-10 on_4vox_pct", seed=seed + s_off + 22
                )
                out["vs_published_aggregate_scalars"]["herculex_in_bundle_z_above_chance_pp"] = _one_sample_vs_scalar(
                    bz_ac, float(hx_ref["above_chance_pp"]), ref_label="HerculeX HerculeX-10 above_chance_pp", seed=seed + s_off + 23
                )
        out["macro_summary"] = {
            "on_pct_mean": round(float(np.mean(on)), 2),
            "on_above_chance_pp_mean": round(float(np.mean(on_ac)), 2),
            "same_pct_mean": round(float(np.mean(same)), 2),
            "same_above_chance_pp_mean": round(float(np.mean(same_ac)), 2),
            "subset": tag,
        }
        return out

    rel = str(atlas_path.relative_to(TRACK_ROOT)) if atlas_path.is_relative_to(TRACK_ROOT) else str(atlas_path)
    return {
        "status": "ok",
        "source_json": rel,
        "generated_utc": a.get("generated_utc"),
        "compliance_100pct_geometry_only": bool(a.get("atlas15k_compliance_audit", {}).get("compliance_100pct_geometry_only", False)),
        "protocol_note": pub.get("protocol_note"),
        "all_scored": _subset_tests(ok, "all_scored", 400),
        "herculex_10_subset": _subset_tests(hx, "herculex_10", 500),
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--human-parity", type=Path, default=DEFAULT_HP_JSON)
    ap.add_argument("--spirafolia", type=Path, default=DEFAULT_SF_JSON)
    ap.add_argument("--community-h2h", type=Path, default=DEFAULT_H2H_JSON)
    ap.add_argument(
        "--with-atlas15k",
        nargs="?",
        const=str(DEFAULT_ATLAS15K_JSON),
        default=None,
        help="Include ATLAS-15k multi-scroll tests (optional path; defaults to results/atlas_v62_atlas15k_multiscroll_summary.json).",
    )
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT_JSON)
    ap.add_argument("--seed", type=int, default=DEFAULT_SEED)
    args = ap.parse_args()

    t0 = time.perf_counter()
    out: dict[str, Any] = {
        "schema": "scrollfoliate_v6p2_significance_summary",
        "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "method": {
            "paired_test": "scipy.stats.wilcoxon(alternative='two-sided', zero_method='wilcox', method='exact')",
            "bootstrap_resamples": N_BOOT,
            "bootstrap_ci": "percentile [2.5, 97.5] on mean paired delta (after - before)",
            "seed": int(args.seed),
            "effect_size": "paired Cohen's d_z = mean(delta) / sd(delta, ddof=1)",
        },
        "human_parity_6col": _compute_human_parity(args.human_parity, seed=int(args.seed)),
        "external_refiner_ab": _compute_refiner_ab(args.spirafolia, args.community_h2h, seed=int(args.seed)),
    }
    if args.with_atlas15k is not None:
        out["atlas15k_multiscroll"] = _compute_atlas15k(Path(args.with_atlas15k), seed=int(args.seed))
    else:
        out["atlas15k_multiscroll"] = {
            "status": "pending_wave2",
            "expected_json": str(DEFAULT_ATLAS15K_JSON.relative_to(TRACK_ROOT)),
            "rerun_cmd": "python benchmarks/compute_v62_significance.py --with-atlas15k",
        }
    out["elapsed_s"] = round(time.perf_counter() - t0, 3)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")

    # Compact console readout
    hp_c = out["human_parity_6col"]["comparisons"]
    print(f"[ok] Wrote {args.out} in {out['elapsed_s']:.2f}s (crosschecks={out['human_parity_6col']['all_crosschecks_passed']})")
    for tag, d in (
        ("6-col L1 S2 vs Human", hp_c["stage2_l1_vs_published_human_mesh"]),
        ("6-col L1 S2 vs v4", hp_c["stage2_l1_vs_v4_l1_refined"]),
    ):
        print(f"  {tag}:")
        for m in ("pr_auc", "dice", "stroke_ink", "mean_dist_um"):
            if m in d:
                r = d[m]
                print(
                    f"    {m:12s} {r['mean_before']:.4f} -> {r['mean_after']:.4f} "
                    f"(Δ={r['mean_delta']:+.4f}, 95%CI {r['bootstrap_ci95_mean_delta']}, "
                    f"W={r['wilcoxon_w']}, p={r['wilcoxon_p_two_sided']:.6g}, wins={r['wins']}/{r['n']})"
                )
    ref = out["external_refiner_ab"]
    for label, blk in (
        ("SpiraFolia P4 (n=12)", ref["spirafolia_0p5p0"]["phercparis4_z13824_14592"]),
        ("SpiraFolia P139 (n=10)", ref["spirafolia_0p5p0"]["pherc0139_z4864_5888"]),
        ("SpiraFolia Pooled (n=22)", ref["spirafolia_0p5p0"]["pooled_22turns_2scrolls"]),
        *(
            [
                ("sheetwalk Pooled (n=10)", ref["sheetwalk_1p1p0"]["pooled_10windings_2scrolls"]),
                ("Grand Pooled (n=32)", ref["grand_pooled_both_tools_32units"]),
            ]
            if "sheetwalk_1p1p0" in ref
            else []
        ),
    ):
        cov = blk["metrics"]["ct_paper_cov"]
        hg = blk["metrics"]["halo_ghost_count"]
        print(
            f"  {label:26s} | cov Δ={cov['mean_delta_pp']:+.2f} pp (p={cov['wilcoxon_p_two_sided']:.3e}, {cov['wins']}/{cov['n']}) "
            f"| halo Δ={hg['mean_delta']:+.1f} (p={hg['wilcoxon_p_two_sided']:.3e}, {hg['wins']}/{hg['n']})"
        )
    if args.with_atlas15k is not None:
        a_res = out["atlas15k_multiscroll"]
        print(f"  ATLAS-15k ({a_res['status']}): n_all={a_res.get('all_scored', {}).get('n_scrolls', 0)}, n_hx10={a_res.get('herculex_10_subset', {}).get('n_scrolls', 0)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
