"""Run paired `mlab compare` significance tests across all suites and `mlab bench` C99/NumPy/villa timing parity."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path
from typing import Any

TRACK_ROOT = Path(__file__).resolve().parents[1]
VC_ROOT = TRACK_ROOT.parents[1]
RESULTS_DIR = TRACK_ROOT / "results"
MLAB_BIN = str(Path.home() / ".marrow" / "mlab")


def _run_compare(file_a: Path, file_b: Path, key: str, pair: str = "window_id") -> dict[str, Any]:
    if not (file_a.exists() and file_b.exists()):
        return {"a": file_a.name, "b": file_b.name, "key": key, "skipped": True, "reason": "missing input file"}
    cmd = [
        MLAB_BIN,
        "compare",
        "--root",
        str(VC_ROOT),
        "--key",
        key,
        "--pair",
        pair,
        "--json",
        str(file_a),
        str(file_b),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True)
    parsed: Any
    try:
        parsed = json.loads(proc.stdout)
    except json.JSONDecodeError:
        parsed = {"raw_stdout": proc.stdout, "raw_stderr": proc.stderr}
    return {
        "a": file_a.name,
        "b": file_b.name,
        "key": key,
        "pair": pair,
        "returncode": proc.returncode,
        "result": parsed,
    }


def main() -> int:
    comparisons = [
        # Expanded multi-scroll (24 paired windows across 8 vol pairs / 7 scrolls, 1.129-9.362 um)
        ("ms_long_edge_rate_vs_villa_default", RESULTS_DIR / "multiscroll_villa_default.json", RESULTS_DIR / "multiscroll_recto_snap.json", "long_edge_rate"),
        ("ms_long_edge_rate_vs_villa_scaled", RESULTS_DIR / "multiscroll_villa_scaled.json", RESULTS_DIR / "multiscroll_recto_snap.json", "long_edge_rate"),
        ("ms_edge_max_um_vs_villa_scaled", RESULTS_DIR / "multiscroll_villa_scaled.json", RESULTS_DIR / "multiscroll_recto_snap.json", "edge_max_um"),
        ("ms_sde_p95_vs_villa_default", RESULTS_DIR / "multiscroll_villa_default.json", RESULTS_DIR / "multiscroll_recto_snap.json", "sde_auto_p95"),
        ("ms_sde_p95_vs_villa_scaled", RESULTS_DIR / "multiscroll_villa_scaled.json", RESULTS_DIR / "multiscroll_recto_snap.json", "sde_auto_p95"),
        ("ms_paper_cov_vs_raw", RESULTS_DIR / "multiscroll_raw_tifxyz.json", RESULTS_DIR / "multiscroll_recto_snap.json", "full_domain_paper_coverage"),
        ("ms_paper_cov_vs_villa_scaled", RESULTS_DIR / "multiscroll_villa_scaled.json", RESULTS_DIR / "multiscroll_recto_snap.json", "full_domain_paper_coverage"),
        ("ms_fiber_coherence_vs_villa_scaled", RESULTS_DIR / "multiscroll_villa_scaled.json", RESULTS_DIR / "multiscroll_recto_snap.json", "fiber_coherence_mean"),
        ("ms_delivery_vs_villa_scaled", RESULTS_DIR / "multiscroll_villa_scaled.json", RESULTS_DIR / "multiscroll_recto_snap.json", "delivery_rate"),
        # Sheet-switch 58 um (24 paired windows)
        ("ss58_pocket_rmse_vs_villa_scaled", RESULTS_DIR / "sheet_switch_58um_villa_scaled.json", RESULTS_DIR / "sheet_switch_58um_recto_snap.json", "pocket_rmse_full_um"),
        ("ss58_whole_rmse_vs_villa_scaled", RESULTS_DIR / "sheet_switch_58um_villa_scaled.json", RESULTS_DIR / "sheet_switch_58um_recto_snap.json", "whole_rmse_full_um"),
        ("ss58_recovery_rate_vs_villa_scaled", RESULTS_DIR / "sheet_switch_58um_villa_scaled.json", RESULTS_DIR / "sheet_switch_58um_recto_snap.json", "pocket_recovery_rate"),
        ("ss58_long_edge_rate_vs_villa_scaled", RESULTS_DIR / "sheet_switch_58um_villa_scaled.json", RESULTS_DIR / "sheet_switch_58um_recto_snap.json", "long_edge_rate"),
        ("ss58_sde_p95_vs_villa_scaled", RESULTS_DIR / "sheet_switch_58um_villa_scaled.json", RESULTS_DIR / "sheet_switch_58um_recto_snap.json", "sde_auto_p95"),
        # Sheet-switch 90 um (24 paired windows)
        ("ss90_pocket_rmse_vs_villa_scaled", RESULTS_DIR / "sheet_switch_90um_villa_scaled.json", RESULTS_DIR / "sheet_switch_90um_recto_snap.json", "pocket_rmse_full_um"),
        ("ss90_whole_rmse_vs_villa_scaled", RESULTS_DIR / "sheet_switch_90um_villa_scaled.json", RESULTS_DIR / "sheet_switch_90um_recto_snap.json", "whole_rmse_full_um"),
        ("ss90_recovery_rate_vs_villa_scaled", RESULTS_DIR / "sheet_switch_90um_villa_scaled.json", RESULTS_DIR / "sheet_switch_90um_recto_snap.json", "pocket_recovery_rate"),
        ("ss90_long_edge_rate_vs_villa_scaled", RESULTS_DIR / "sheet_switch_90um_villa_scaled.json", RESULTS_DIR / "sheet_switch_90um_recto_snap.json", "long_edge_rate"),
        ("ss90_sde_p95_vs_villa_scaled", RESULTS_DIR / "sheet_switch_90um_villa_scaled.json", RESULTS_DIR / "sheet_switch_90um_recto_snap.json", "sde_auto_p95"),
        # Dec 23 vctomo-pag1000 .vcd3d.zarr transfer (12 paired windows across 3 scrolls)
        ("dec23_paper_cov_vs_unaligned", RESULTS_DIR / "dec23_transfer_unaligned_direct.json", RESULTS_DIR / "dec23_transfer_affine_recto_snap.json", "full_domain_paper_coverage"),
        ("dec23_corr_vs_unaligned", RESULTS_DIR / "dec23_transfer_unaligned_direct.json", RESULTS_DIR / "dec23_transfer_affine_recto_snap.json", "corr_vs_orig_snapped"),
        ("dec23_corr_vs_affine_only", RESULTS_DIR / "dec23_transfer_affine_only.json", RESULTS_DIR / "dec23_transfer_affine_recto_snap.json", "corr_vs_orig_snapped"),
        ("dec23_long_edge_rate_vs_villa_scaled", RESULTS_DIR / "dec23_transfer_affine_villa_scaled.json", RESULTS_DIR / "dec23_transfer_affine_recto_snap.json", "long_edge_rate"),
        ("dec23_sde_p95_vs_villa_scaled", RESULTS_DIR / "dec23_transfer_affine_villa_scaled.json", RESULTS_DIR / "dec23_transfer_affine_recto_snap.json", "sde_auto_p95"),
        ("dec23_delivery_vs_villa_scaled", RESULTS_DIR / "dec23_transfer_affine_villa_scaled.json", RESULTS_DIR / "dec23_transfer_affine_recto_snap.json", "delivery_rate"),
        ("dec23_paper_int_sobel_vs_orig", RESULTS_DIR / "dec23_transfer_orig_recto_snap.json", RESULTS_DIR / "dec23_transfer_affine_recto_snap.json", "paper_interior_sobel_mean"),
        ("dec23_paper_int_sobel_vs_unaligned", RESULTS_DIR / "dec23_transfer_unaligned_direct.json", RESULTS_DIR / "dec23_transfer_affine_recto_snap.json", "paper_interior_sobel_mean"),
        ("dec23_whole_sobel_vs_orig", RESULTS_DIR / "dec23_transfer_orig_recto_snap.json", RESULTS_DIR / "dec23_transfer_affine_recto_snap.json", "whole_patch_sobel_mean"),
        # ScrollFoliate v1.0 & v2.0: 4-scroll single-seed grow
        ("grow_paper_cov_vs_streamline", RESULTS_DIR / "grow_4scroll_streamline_baseline.json", RESULTS_DIR / "grow_4scroll_grow_sheet_from_seed.json", "full_domain_paper_coverage"),
        ("grow_ct_mean_vs_streamline", RESULTS_DIR / "grow_4scroll_streamline_baseline.json", RESULTS_DIR / "grow_4scroll_grow_sheet_from_seed.json", "ct_mean"),
        ("grow_long_edge_rate_vs_streamline", RESULTS_DIR / "grow_4scroll_streamline_baseline.json", RESULTS_DIR / "grow_4scroll_grow_sheet_from_seed.json", "long_edge_rate"),
        ("grow_sde_p95_vs_streamline", RESULTS_DIR / "grow_4scroll_streamline_baseline.json", RESULTS_DIR / "grow_4scroll_grow_sheet_from_seed.json", "sde_auto_p95"),
        ("grow_wf_paper_cov_vs_streamline", RESULTS_DIR / "grow_4scroll_streamline_baseline.json", RESULTS_DIR / "grow_4scroll_grow_sheet_wavefront.json", "full_domain_paper_coverage"),
        ("grow_wf_paper_cov_vs_v1", RESULTS_DIR / "grow_4scroll_grow_sheet_from_seed.json", RESULTS_DIR / "grow_4scroll_grow_sheet_wavefront.json", "full_domain_paper_coverage"),
        ("grow_wf_long_edge_rate_vs_streamline", RESULTS_DIR / "grow_4scroll_streamline_baseline.json", RESULTS_DIR / "grow_4scroll_grow_sheet_wavefront.json", "long_edge_rate"),
        ("grow_wf_sde_p95_vs_streamline", RESULTS_DIR / "grow_4scroll_streamline_baseline.json", RESULTS_DIR / "grow_4scroll_grow_sheet_wavefront.json", "sde_auto_p95"),
        # ScrollFoliate v2.0: 7-region (35-hop) PHerc0139 w025->w030 foliation
        ("fol_right_pct_vs_fixed_110um", RESULTS_DIR / "foliate_w25_w30_fixed_110um_pitch.json", RESULTS_DIR / "foliate_w25_w30_foliate_windings.json", "right_pct"),
        ("fol_right_pct_vs_greedy_110um", RESULTS_DIR / "foliate_w25_w30_greedy_recto_snap_110um.json", RESULTS_DIR / "foliate_w25_w30_foliate_windings.json", "right_pct"),
        ("fol_rmse_um_vs_fixed_110um", RESULTS_DIR / "foliate_w25_w30_fixed_110um_pitch.json", RESULTS_DIR / "foliate_w25_w30_foliate_windings.json", "mean_dist_rmse_um"),
        ("fol_right_pct_vs_constant_pitch", RESULTS_DIR / "foliate_w25_w30_constant_pitch.json", RESULTS_DIR / "foliate_w25_w30_foliate_windings.json", "right_pct"),
        ("fol_right_pct_vs_greedy_villa", RESULTS_DIR / "foliate_w25_w30_greedy_villa_scaled.json", RESULTS_DIR / "foliate_w25_w30_foliate_windings.json", "right_pct"),
        ("fol_right_pct_vs_greedy_recto", RESULTS_DIR / "foliate_w25_w30_greedy_recto_snap.json", RESULTS_DIR / "foliate_w25_w30_foliate_windings.json", "right_pct"),
        ("fol_rmse_um_vs_greedy_recto", RESULTS_DIR / "foliate_w25_w30_greedy_recto_snap.json", RESULTS_DIR / "foliate_w25_w30_foliate_windings.json", "mean_dist_rmse_um"),
        ("fol_crossings_vs_greedy_recto", RESULTS_DIR / "foliate_w25_w30_greedy_recto_snap.json", RESULTS_DIR / "foliate_w25_w30_foliate_windings.json", "crossing_count"),
        ("fol_long_edge_rate_vs_greedy_villa", RESULTS_DIR / "foliate_w25_w30_greedy_villa_scaled.json", RESULTS_DIR / "foliate_w25_w30_foliate_windings.json", "long_edge_rate"),
        # ScrollFoliate v2.0: 6-column 1-click Greek text on PHercParis4 L2
        ("greek2_wf_cov_vs_streamline", RESULTS_DIR / "oneclick_greek_streamline_1click.json", RESULTS_DIR / "oneclick_greek_v2_wavefront_1click.json", "coverage_on_supervised"),
        ("greek2_wf_cov_vs_v1", RESULTS_DIR / "oneclick_greek_v1_cartesian_1click.json", RESULTS_DIR / "oneclick_greek_v2_wavefront_1click.json", "coverage_on_supervised"),
        ("greek2_wf_pr_auc_vs_streamline", RESULTS_DIR / "oneclick_greek_streamline_1click.json", RESULTS_DIR / "oneclick_greek_v2_wavefront_1click.json", "ink_pr_auc_full"),
        ("greek2_wf_pr_auc_vs_v1", RESULTS_DIR / "oneclick_greek_v1_cartesian_1click.json", RESULTS_DIR / "oneclick_greek_v2_wavefront_1click.json", "ink_pr_auc_full"),
        ("greek2_wf_slab_pr_auc_vs_streamline", RESULTS_DIR / "oneclick_greek_streamline_1click.json", RESULTS_DIR / "oneclick_greek_v2_wavefront_1click.json", "slab_ink_pr_auc_full"),
        ("greek2_wf_dice_vs_streamline", RESULTS_DIR / "oneclick_greek_streamline_1click.json", RESULTS_DIR / "oneclick_greek_v2_wavefront_1click.json", "ink_dice_f1"),
        ("greek2_wf_slab_dice_vs_streamline", RESULTS_DIR / "oneclick_greek_streamline_1click.json", RESULTS_DIR / "oneclick_greek_v2_wavefront_1click.json", "slab_ink_dice_f1"),
        ("greek2_wf_dice_vs_v1", RESULTS_DIR / "oneclick_greek_v1_cartesian_1click.json", RESULTS_DIR / "oneclick_greek_v2_wavefront_1click.json", "ink_dice_f1"),
        ("greek2_af_pr_auc_vs_wf", RESULTS_DIR / "oneclick_greek_v2_wavefront_1click.json", RESULTS_DIR / "oneclick_greek_v2_wavefront_autofocus_1click.json", "ink_pr_auc_full"),
        ("greek2_af_slab_pr_auc_vs_wf", RESULTS_DIR / "oneclick_greek_v2_wavefront_1click.json", RESULTS_DIR / "oneclick_greek_v2_wavefront_autofocus_1click.json", "slab_ink_pr_auc_full"),
        ("greek2_af_dice_vs_wf", RESULTS_DIR / "oneclick_greek_v2_wavefront_1click.json", RESULTS_DIR / "oneclick_greek_v2_wavefront_autofocus_1click.json", "ink_dice_f1"),
        ("greek2_af_slab_dice_vs_wf", RESULTS_DIR / "oneclick_greek_v2_wavefront_1click.json", RESULTS_DIR / "oneclick_greek_v2_wavefront_autofocus_1click.json", "slab_ink_dice_f1"),
        ("greek2_af_ink_on_stroke_vs_wf", RESULTS_DIR / "oneclick_greek_v2_wavefront_1click.json", RESULTS_DIR / "oneclick_greek_v2_wavefront_autofocus_1click.json", "ink_on_stroke"),
        ("greek2_af_pr_auc_vs_streamline", RESULTS_DIR / "oneclick_greek_streamline_1click.json", RESULTS_DIR / "oneclick_greek_v2_wavefront_autofocus_1click.json", "ink_pr_auc_full"),
        ("greek2_af_slab_pr_auc_vs_streamline", RESULTS_DIR / "oneclick_greek_streamline_1click.json", RESULTS_DIR / "oneclick_greek_v2_wavefront_autofocus_1click.json", "slab_ink_pr_auc_full"),
        ("greek2_af_dice_vs_streamline", RESULTS_DIR / "oneclick_greek_streamline_1click.json", RESULTS_DIR / "oneclick_greek_v2_wavefront_autofocus_1click.json", "ink_dice_f1"),
        ("greek2_af_slab_dice_vs_streamline", RESULTS_DIR / "oneclick_greek_streamline_1click.json", RESULTS_DIR / "oneclick_greek_v2_wavefront_autofocus_1click.json", "slab_ink_dice_f1"),
        # 6-arm ablation (paired windows)
        ("abl_long_edge_rate_vs_argmax", RESULTS_DIR / "ablation_argmax.json", RESULTS_DIR / "ablation_full_recto_snap.json", "long_edge_rate"),
        ("abl_long_edge_rate_vs_sgm_only", RESULTS_DIR / "ablation_sgm_only.json", RESULTS_DIR / "ablation_full_recto_snap.json", "long_edge_rate"),
        ("abl_long_edge_rate_vs_dp_2d_only", RESULTS_DIR / "ablation_dp_2d_only.json", RESULTS_DIR / "ablation_full_recto_snap.json", "long_edge_rate"),
        ("abl_sde_p95_vs_dp_2d_only", RESULTS_DIR / "ablation_dp_2d_only.json", RESULTS_DIR / "ablation_full_recto_snap.json", "sde_auto_p95"),
        ("abl_ridge_cov_vs_no_ridge_log", RESULTS_DIR / "ablation_no_ridge_log.json", RESULTS_DIR / "ablation_full_recto_snap.json", "full_domain_ridge_coverage"),
        ("abl_paper_cov_vs_no_ridge_log", RESULTS_DIR / "ablation_no_ridge_log.json", RESULTS_DIR / "ablation_full_recto_snap.json", "full_domain_paper_coverage"),
        ("abl_flips_vs_no_focal_box", RESULTS_DIR / "ablation_no_focal_box.json", RESULTS_DIR / "ablation_full_recto_snap.json", "flipped_triangle_rate"),
        ("abl_surfpred_paper_cov", RESULTS_DIR / "ablation_full_recto_snap_sp_subset.json", RESULTS_DIR / "ablation_recto_snap_plus_surfpred.json", "full_domain_paper_coverage"),
        # ScrollFoliate v4.0: PHerc0139 w025->w030 ScrollPhase3D (7 regions / 35 hops)
        ("phase3d_hyb_v4_vs_neural_only_right_pct", RESULTS_DIR / "phase3d_w25_w30_neural_only.json", RESULTS_DIR / "phase3d_w25_w30_hyb_gated_v4.json", "right_pct"),
        ("phase3d_hyb_v4_vs_neural_only_r_any_pct", RESULTS_DIR / "phase3d_w25_w30_neural_only.json", RESULTS_DIR / "phase3d_w25_w30_hyb_gated_v4.json", "r_any_pct"),
        ("phase3d_hyb_v4_vs_neural_only_rmse_um", RESULTS_DIR / "phase3d_w25_w30_neural_only.json", RESULTS_DIR / "phase3d_w25_w30_hyb_gated_v4.json", "mean_dist_rmse_um"),
        ("phase3d_hyb_v4_vs_v2_foliate_right_pct", RESULTS_DIR / "foliate_w25_w30_foliate_windings.json", RESULTS_DIR / "phase3d_w25_w30_hyb_gated_v4.json", "right_pct"),
        ("phase3d_hyb_v4_vs_v2_foliate_rmse_um", RESULTS_DIR / "foliate_w25_w30_foliate_windings.json", RESULTS_DIR / "phase3d_w25_w30_hyb_gated_v4.json", "mean_dist_rmse_um"),
        ("phase3d_hyb_v4_vs_raw_ct_v4_right_pct", RESULTS_DIR / "phase3d_w25_w30_raw_ct_v4.json", RESULTS_DIR / "phase3d_w25_w30_hyb_gated_v4.json", "right_pct"),
        ("phase3d_hyb_v4_vs_raw_ct_v4_r_any_pct", RESULTS_DIR / "phase3d_w25_w30_raw_ct_v4.json", RESULTS_DIR / "phase3d_w25_w30_hyb_gated_v4.json", "r_any_pct"),
        ("phase3d_hyb_v4_vs_raw_ct_v4_rmse_um", RESULTS_DIR / "phase3d_w25_w30_raw_ct_v4.json", RESULTS_DIR / "phase3d_w25_w30_hyb_gated_v4.json", "mean_dist_rmse_um"),
        ("phase3d_raw_ct_v4_vs_neural_only_right_pct", RESULTS_DIR / "phase3d_w25_w30_neural_only.json", RESULTS_DIR / "phase3d_w25_w30_raw_ct_v4.json", "right_pct"),
        ("phase3d_raw_ct_v4_vs_neural_only_r_any_pct", RESULTS_DIR / "phase3d_w25_w30_neural_only.json", RESULTS_DIR / "phase3d_w25_w30_raw_ct_v4.json", "r_any_pct"),
        ("phase3d_raw_ct_v4_vs_neural_only_rmse_um", RESULTS_DIR / "phase3d_w25_w30_neural_only.json", RESULTS_DIR / "phase3d_w25_w30_raw_ct_v4.json", "mean_dist_rmse_um"),
        ("phase3d_raw_ct_v4_vs_v2_foliate_right_pct", RESULTS_DIR / "foliate_w25_w30_foliate_windings.json", RESULTS_DIR / "phase3d_w25_w30_raw_ct_v4.json", "right_pct"),
        ("phase3d_raw_ct_v4_vs_v2_foliate_rmse_um", RESULTS_DIR / "foliate_w25_w30_foliate_windings.json", RESULTS_DIR / "phase3d_w25_w30_raw_ct_v4.json", "mean_dist_rmse_um"),
        # ScrollFoliate v4.0: PHercParis4 6-column L1 & L2 1-click Greek ink (j=f=jac=0 on 6/6)
        ("v4_l1_refined_vs_v2_wf_af_l1_pr_auc", RESULTS_DIR / "oneclick_greek_l1_v2_wavefront_autofocus_1click.json", RESULTS_DIR / "oneclick_greek_l1_v4_l1_refined_1click.json", "ink_pr_auc_full"),
        ("v4_l1_refined_vs_v2_wf_af_l1_dice", RESULTS_DIR / "oneclick_greek_l1_v2_wavefront_autofocus_1click.json", RESULTS_DIR / "oneclick_greek_l1_v4_l1_refined_1click.json", "ink_dice_f1"),
        ("v4_l1_refined_vs_v2_wf_af_l1_stroke_ink", RESULTS_DIR / "oneclick_greek_l1_v2_wavefront_autofocus_1click.json", RESULTS_DIR / "oneclick_greek_l1_v4_l1_refined_1click.json", "ink_on_stroke"),
        ("v4_l1_refined_vs_v2_wf_af_l2_pr_auc", RESULTS_DIR / "oneclick_greek_v2_wavefront_autofocus_1click.json", RESULTS_DIR / "oneclick_greek_v4_l1_refined_1click.json", "ink_pr_auc_full"),
        ("v4_l1_refined_vs_v2_wf_af_l2_dice", RESULTS_DIR / "oneclick_greek_v2_wavefront_autofocus_1click.json", RESULTS_DIR / "oneclick_greek_v4_l1_refined_1click.json", "ink_dice_f1"),
        ("v4_l1_refined_vs_v2_wf_af_l2_stroke_ink", RESULTS_DIR / "oneclick_greek_v2_wavefront_autofocus_1click.json", RESULTS_DIR / "oneclick_greek_v4_l1_refined_1click.json", "ink_on_stroke"),
        ("v4_l1_refined_vs_streamline_l1_pr_auc", RESULTS_DIR / "oneclick_greek_l1_streamline_1click.json", RESULTS_DIR / "oneclick_greek_l1_v4_l1_refined_1click.json", "ink_pr_auc_full"),
        ("v4_l1_refined_vs_streamline_l1_dice", RESULTS_DIR / "oneclick_greek_l1_streamline_1click.json", RESULTS_DIR / "oneclick_greek_l1_v4_l1_refined_1click.json", "ink_dice_f1"),
        ("v4_l1_refined_vs_streamline_l1_stroke_ink", RESULTS_DIR / "oneclick_greek_l1_streamline_1click.json", RESULTS_DIR / "oneclick_greek_l1_v4_l1_refined_1click.json", "ink_on_stroke"),
        ("v4_l1_refined_vs_streamline_l2_pr_auc", RESULTS_DIR / "oneclick_greek_streamline_1click.json", RESULTS_DIR / "oneclick_greek_v4_l1_refined_1click.json", "ink_pr_auc_full"),
        ("v4_l1_refined_vs_streamline_l2_dice", RESULTS_DIR / "oneclick_greek_streamline_1click.json", RESULTS_DIR / "oneclick_greek_v4_l1_refined_1click.json", "ink_dice_f1"),
        ("v4_l1_refined_vs_streamline_l2_stroke_ink", RESULTS_DIR / "oneclick_greek_streamline_1click.json", RESULTS_DIR / "oneclick_greek_v4_l1_refined_1click.json", "ink_on_stroke"),
        ("v4_l1_refined_vs_published_human_mesh_l1_pr_auc", RESULTS_DIR / "oneclick_greek_l1_published_human_mesh.json", RESULTS_DIR / "oneclick_greek_l1_v4_l1_refined_1click.json", "ink_pr_auc_full"),
        ("v4_l1_refined_vs_published_human_mesh_l1_dice", RESULTS_DIR / "oneclick_greek_l1_published_human_mesh.json", RESULTS_DIR / "oneclick_greek_l1_v4_l1_refined_1click.json", "ink_dice_f1"),
        ("v4_l1_refined_vs_published_human_mesh_l1_stroke_ink", RESULTS_DIR / "oneclick_greek_l1_published_human_mesh.json", RESULTS_DIR / "oneclick_greek_l1_v4_l1_refined_1click.json", "ink_on_stroke"),
        ("v4_l1_refined_vs_published_human_mesh_l2_pr_auc", RESULTS_DIR / "oneclick_greek_published_human_mesh.json", RESULTS_DIR / "oneclick_greek_v4_l1_refined_1click.json", "ink_pr_auc_full"),
        ("v4_l1_refined_vs_published_human_mesh_l2_dice", RESULTS_DIR / "oneclick_greek_published_human_mesh.json", RESULTS_DIR / "oneclick_greek_v4_l1_refined_1click.json", "ink_dice_f1"),
        ("v4_l1_refined_vs_published_human_mesh_l2_stroke_ink", RESULTS_DIR / "oneclick_greek_published_human_mesh.json", RESULTS_DIR / "oneclick_greek_v4_l1_refined_1click.json", "ink_on_stroke"),
        # ScrollFoliate v5.0: PHerc0139 w025->w030 ScrollPhase3D (7 regions / 35 hops, K10+K11+MG)
        ("phase3d_hyb_v5_vs_neural_only_right_pct", RESULTS_DIR / "phase3d_w25_w30_neural_only.json", RESULTS_DIR / "phase3d_w25_w30_hyb_gated_v5.json", "right_pct"),
        ("phase3d_hyb_v5_vs_neural_only_r_any_pct", RESULTS_DIR / "phase3d_w25_w30_neural_only.json", RESULTS_DIR / "phase3d_w25_w30_hyb_gated_v5.json", "r_any_pct"),
        ("phase3d_hyb_v5_vs_neural_only_rmse_um", RESULTS_DIR / "phase3d_w25_w30_neural_only.json", RESULTS_DIR / "phase3d_w25_w30_hyb_gated_v5.json", "mean_dist_rmse_um"),
        ("phase3d_hyb_v5_vs_v2_foliate_right_pct", RESULTS_DIR / "foliate_w25_w30_foliate_windings.json", RESULTS_DIR / "phase3d_w25_w30_hyb_gated_v5.json", "right_pct"),
        ("phase3d_hyb_v5_vs_v2_foliate_rmse_um", RESULTS_DIR / "foliate_w25_w30_foliate_windings.json", RESULTS_DIR / "phase3d_w25_w30_hyb_gated_v5.json", "mean_dist_rmse_um"),
        ("phase3d_hyb_v5_vs_raw_ct_v5_right_pct", RESULTS_DIR / "phase3d_w25_w30_raw_ct_v5.json", RESULTS_DIR / "phase3d_w25_w30_hyb_gated_v5.json", "right_pct"),
        ("phase3d_hyb_v5_vs_raw_ct_v5_r_any_pct", RESULTS_DIR / "phase3d_w25_w30_raw_ct_v5.json", RESULTS_DIR / "phase3d_w25_w30_hyb_gated_v5.json", "r_any_pct"),
        ("phase3d_hyb_v5_vs_raw_ct_v5_rmse_um", RESULTS_DIR / "phase3d_w25_w30_raw_ct_v5.json", RESULTS_DIR / "phase3d_w25_w30_hyb_gated_v5.json", "mean_dist_rmse_um"),
        ("phase3d_raw_ct_v5_vs_neural_only_right_pct", RESULTS_DIR / "phase3d_w25_w30_neural_only.json", RESULTS_DIR / "phase3d_w25_w30_raw_ct_v5.json", "right_pct"),
        ("phase3d_raw_ct_v5_vs_neural_only_r_any_pct", RESULTS_DIR / "phase3d_w25_w30_neural_only.json", RESULTS_DIR / "phase3d_w25_w30_raw_ct_v5.json", "r_any_pct"),
        ("phase3d_raw_ct_v5_vs_neural_only_rmse_um", RESULTS_DIR / "phase3d_w25_w30_neural_only.json", RESULTS_DIR / "phase3d_w25_w30_raw_ct_v5.json", "mean_dist_rmse_um"),
        ("phase3d_raw_ct_v5_vs_v2_foliate_right_pct", RESULTS_DIR / "foliate_w25_w30_foliate_windings.json", RESULTS_DIR / "phase3d_w25_w30_raw_ct_v5.json", "right_pct"),
        ("phase3d_raw_ct_v5_vs_v2_foliate_rmse_um", RESULTS_DIR / "foliate_w25_w30_foliate_windings.json", RESULTS_DIR / "phase3d_w25_w30_raw_ct_v5.json", "mean_dist_rmse_um"),
        # Preserve v3.0 comparisons (skipped automatically if obsolete inputs removed)
        ("phase3d_raw_ct_vs_neural_only_right_pct", RESULTS_DIR / "phase3d_w25_w30_neural_only.json", RESULTS_DIR / "phase3d_w25_w30_raw_ct_v3.json", "right_pct"),
        ("phase3d_hyb_gated_vs_neural_only_right_pct", RESULTS_DIR / "phase3d_w25_w30_neural_only.json", RESULTS_DIR / "phase3d_w25_w30_hyb_gated_v3.json", "right_pct"),
    ]

    log_lines = ["=== MLAB COMPARE PAIRED SIGNIFICANCE RESULTS ==="]
    out: dict[str, Any] = {"comparisons": {}}
    for name, fa, fb, key in comparisons:
        res = _run_compare(fa, fb, key)
        out["comparisons"][name] = res
        if res.get("skipped"):
            line = f"  {name:38s}: SKIPPED ({res['reason']})"
        else:
            r = res["result"] if isinstance(res["result"], dict) else {}
            verdict = r.get("verdict") or r.get("say") or str(r)[:120]
            diff = r.get("mean") if "mean" in r else r.get("diff")
            p_val = r.get("p") if "p" in r else r.get("p_value")
            diff_str = f"{diff:+.6f}" if isinstance(diff, (int, float)) else str(diff)
            p_str = f"{p_val:.3e}" if isinstance(p_val, (int, float)) else str(p_val)
            line = f"  {name:38s}: diff={diff_str} p={p_str} verdict={verdict}"
        print(line, flush=True)
        log_lines.append(line)

    # `mlab bench` C99 recto_snap vs villa_scaled on a cached real PHerc0139 115x115 window
    bench_setup = (
        f"import sys, numpy as np; "
        f"sys.path.insert(0, '{TRACK_ROOT}'); "
        f"sys.path.insert(0, '{VC_ROOT.parent}/.vesuvius-cache/villa/lasagna'); "
        f"from recto_snap._standalone_io import fetch_tifxyz_from_s3, S3ZarrClient; "
        f"import offset_ct_snap as ocs; "
        f"from recto_snap import SnapConfig, snap_surface, read_ct_crop_concurrent; "
        f"m,_=fetch_tifxyz_from_s3('PHerc0139/segments/20260311000000-w023_202603112281/mesh/20260311000000-on-20260102150214-2.399um.tifxyz/'); "
        f"w=m.coords_xyz()[264:284,708:728]; P=ocs.dense_grid(w, ocs.grid_step(w), 4.0); "
        f"lo=np.floor(P.reshape(-1,3).min(0)-72).astype(int); hi=np.ceil(P.reshape(-1,3).max(0)+72).astype(int); "
        f"vol=read_ct_crop_concurrent(S3ZarrClient('PHerc0139/volumes/20260102150214-2.399um-0.2m-78keV-masked.zarr/'),int(lo[2]),int(hi[2]),int(lo[1]),int(hi[1]),int(lo[0]),int(hi[0])); "
    )
    bench_recto = f"{sys.executable} -c \"{bench_setup} snap_surface(P,vol,lo.astype(float),SnapConfig(voxel_um=2.399))\""
    bench_villa = f"{sys.executable} -c \"{bench_setup} s=ocs.snap_to_paper(P,vol,lo.astype(float)); ocs.recover(s,s.snapped,s.state,s.shift)\""
    bench_proc = subprocess.run(
        [MLAB_BIN, "bench", "--root", str(VC_ROOT), "-n", "5", bench_recto, bench_villa],
        capture_output=True,
        text=True,
    )
    bench_text = (bench_proc.stdout + "\n" + bench_proc.stderr).strip()
    out["mlab_bench_pherc0139_115x115"] = {
        "a": "recto_snap_c99",
        "b": "villa_snap_to_paper_plus_recover",
        "rounds": 5,
        "returncode": bench_proc.returncode,
        "output": bench_text,
    }
    log_lines.append("\n=== MLAB BENCH (PHerc0139_2um_w0 115x115, 5 rounds, cached CT) ===")
    log_lines.append(bench_text)
    print("\n=== MLAB BENCH ===\n" + bench_text, flush=True)

    (RESULTS_DIR / "mlab_compare_summary.json").write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    (RESULTS_DIR / "mlab_stats.log").write_text("\n".join(log_lines) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
