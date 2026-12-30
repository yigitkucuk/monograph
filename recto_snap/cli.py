"""Command-line interface for recto_snap (OME-Zarr + VC3D tifxyz)."""

from __future__ import annotations

import argparse
import dataclasses
import json
import math
import sys
from pathlib import Path

import numpy as np

from ._standalone_io import ELIGIBLE_SCROLLS, ReservedRegionError, TifxyzMesh, write_tifxyz
from .atlas import AtlasConfig
from .config import SnapConfig
from .dec23_transfer import transfer_tifxyz_to_dec23_vcd3d
from .external_refiner import ExternalRefineConfig
from .foliate import FoliateConfig
from .grow import GrowConfig
from .io_integration import (
    atlas_on_zarr,
    autofocus_on_zarr,
    book_peel_on_zarr,
    foliate_on_zarr,
    grow_from_seed_on_zarr,
    isosurface_on_zarr,
    load_tifxyz_any,
    multiscroll_isosurface_on_zarr,
    open_zarr_client,
    phase3d_on_zarr,
    read_ct_crop_concurrent,
    refine_external_on_zarr,
    refine_on_zarr,
    slab_phase_on_zarr,
    snap_tifxyz_on_omezarr,
    whole_scroll_on_zarr,
)
from .isosurface import IsoSurfaceConfig
from .multiscale_refine import MultiscaleRefineConfig
from .phase_field import PhaseFieldConfig
from .recto_autofocus import AutoFocusConfig
from .render_strip import (
    _enforce_ink_compliance_gate,
    export_pcl_from_windings_dir,
    render_tifxyz_ct_strip,
)
from .slab_phase import SlabPhaseConfig
from .solver import snap_offset_surface_guided
from .villa_adapter import EXIT_INPUT_ERROR, RECTO_SNAP_VERSION, VillaCompatError, safe_ct_location, snap_offset_villa_compat
from .whole_scroll import (
    SCROLL_CATALOG,
    WholeScrollConfig,
    catalog_summary,
    list_catalog_scrolls,
    resolve_scroll_sources,
)


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="recto-snap",
        description=(
            "ScrollFoliate v6.2: Whole-scroll 46-scroll cylindrical/spiral unwrapping (whole-scroll, "
            "incl. --global-k12 Single-Global-3D-K12 engine), standalone CT/ink strip rendering "
            "(render-strip), multi-tool PCL winding export (export-pcl), universal external .tifxyz "
            "refiner (refine-external), 46-scroll S3 catalog (list-scrolls), direct winding-field "
            "iso-surface extraction (isosurface), 0-click wide/tall multi-slab iso-surface foliation "
            "(multiscroll-iso), Nyquist-safe multi-slab winding phase (slab-phase), shared-gauge "
            "M-wrap book-peel (book-peel), 3D winding phase PDE (phase3d), sparse-ribbon multiscale "
            "refinement (refine), multi-tile atlas growth (atlas), wavefront growth, bilayer "
            "auto-focus, multi-winding foliation, CT ridge snapping, villa-compat gate, and Dec 23 transfer."
        ),
    )
    sub = p.add_subparsers(dest="cmd", required=True)

    # 1. snap
    s1 = sub.add_parser("snap", help="Snap a single tifxyz surface onto an OME-Zarr CT volume.")
    s1.add_argument("--mesh", required=True, help="Input tifxyz directory or S3 prefix.")
    s1.add_argument("--ct", required=True, help="OME-Zarr CT volume S3 path or URL.")
    s1.add_argument("--out", required=True, help="Output VC3D tifxyz directory.")
    s1.add_argument("--voxel-um", type=float, default=2.4, help="Physical voxel spacing in um.")
    s1.add_argument("--reach-um", type=float, default=144.0, help="Normal-ray half search window in um.")
    s1.add_argument("--max-slope", type=float, default=0.95, help="Lipschitz normal slope limit.")
    s1.add_argument("--dense-step-vox", type=float, default=None, help="Optional bilinear densification step (voxels).")
    s1.add_argument("--rows", type=int, nargs=2, default=None, help="Optional row slice [r0, r1).")
    s1.add_argument("--cols", type=int, nargs=2, default=None, help="Optional col slice [c0, c1).")
    s1.add_argument("--repair-sheet-switches", action="store_true", help="Run scale-free local pocket detection & biharmonic pre-inpainting before snapping.")
    s1.add_argument("--tiled", action="store_true", help="Run memory-bounded overlapping tiled solver with global seam projection.")
    s1.add_argument("--tile-size", type=int, default=128, help="Core tile size (grid vertices) when --tiled is set.")
    s1.add_argument("--halo", type=int, default=24, help="Overlap halo width (grid vertices) when --tiled is set.")
    s1.add_argument("--surface-pred", default=None, help="Optional neural surface-prediction Zarr/S3 URL or local .npy volume.")
    s1.add_argument("--w-surf-pred", type=float, default=0.0, help="Weight for optional surface-prediction channel (default 0.0 = pure CT).")
    s1.add_argument("--level", type=int, default=0, help="OME-Zarr pyramid level (default 0).")
    s1.add_argument("--scroll", default=None, help="Optional scroll name for reserved-region enforcement.")
    s1.add_argument("--volume-id", default=None, help="Optional volume ID for reserved-region enforcement.")

    # 2. offset
    s2 = sub.add_parser("offset", help="Non-crossing guided snap of a fit surface relative to a start winding.")
    s2.add_argument("--start", required=True, help="Start winding tifxyz directory or S3 prefix.")
    s2.add_argument("--fit", required=True, help="Offset fit tifxyz directory or S3 prefix.")
    s2.add_argument("--offset", type=float, choices=(1.0, -1.0), default=1.0, help="Offset normal sign (+1 or -1).")
    s2.add_argument("--ct", required=True, help="OME-Zarr CT volume S3 path or URL.")
    s2.add_argument("--out", required=True, help="Output VC3D tifxyz directory.")
    s2.add_argument("--voxel-um", type=float, default=2.4, help="Physical voxel spacing in um.")
    s2.add_argument("--roi", type=float, nargs=6, default=None, metavar=("X0", "Y0", "Z0", "X1", "Y1", "Z1"), help="Optional XYZ ROI bounds: x0 y0 z0 x1 y1 z1.")
    s2.add_argument("--dense-step-vox", type=float, default=None, help="Optional dense grid spacing in voxels.")
    s2.add_argument("--max-ct-mib", type=float, default=512.0, help="Maximum raw uint8 CT crop size in MiB (default 512).")
    s2.add_argument("--villa-compat", action="store_true", help="Enable drop-in lasagna-offset-ct-snap contract (snap_report.json, snap_state.tif, atomic no-overwrite, Gap-Vote gate).")
    gate_grp = s2.add_mutually_exclusive_group()
    gate_grp.add_argument("--strict-gate", dest="strict_gate", action="store_true", default=True, help="Refuse inverted/0-gap/2+-gap fits with exit code 2 (default in --villa-compat).")
    gate_grp.add_argument("--no-strict-gate", dest="strict_gate", action="store_false", help="Allow provisional delivery on gate refusal with exit code 4 (requires inspection).")

    # 3. transfer
    s3 = sub.add_parser("transfer", help="Transfer a tifxyz mesh to a Dec 23 vctomo-pag1000 .vcd3d.zarr volume via M^{-1} and re-snap.")
    s3.add_argument("--mesh", required=True, help="Source original-volume tifxyz directory or S3 prefix.")
    s3.add_argument("--scroll", required=True, help="Scroll name (e.g., PHerc0211, PHerc1447, PHerc0139).")
    s3.add_argument("--orig-vol", required=True, help="Source original volume ID.")
    s3.add_argument("--dec23-vol", required=True, help="Target Dec 23 volume ID.")
    s3.add_argument("--dec23-zarr", required=True, help="Target Dec 23 .vcd3d.zarr S3 path, URL, or local Zarr v3 directory.")
    s3.add_argument("--out", required=True, help="Output VC3D tifxyz directory.")
    s3.add_argument("--voxel-um", type=float, default=None, help="Physical voxel spacing in um (defaults to scroll spec).")
    s3.add_argument("--reach-um", type=float, default=144.0, help="Normal-ray half search window in um.")
    s3.add_argument("--z-scale", type=float, default=None, help="Optional override z_scale for M (z_orig = z_scale * z_new + z_offset).")
    s3.add_argument("--z-offset", type=float, default=None, help="Optional override z_offset for M (z_orig = z_scale * z_new + z_offset).")
    s3.add_argument("--purpose", default="transfer", help="Audit purpose for reserved_regions.assert_crop_allowed.")
    s3.add_argument("--rows", type=int, nargs=2, default=None, help="Optional row slice [r0, r1).")
    s3.add_argument("--cols", type=int, nargs=2, default=None, help="Optional col slice [c0, c1).")
    s3.add_argument("--dense-step-vox", type=float, default=None, help="Optional bilinear densification step (voxels).")
    s3.add_argument("--repair-sheet-switches", action="store_true", help="Run biharmonic sheet-switch repair during re-snapping.")
    s3.add_argument("--allow-identity", action="store_true", help="Allow identity transform for non-eligible scrolls without registered transform.")
    s3.add_argument("--dry-run", action="store_true", help="Apply M^{-1} and reserved-region check without reading CT or re-snapping.")
    s3.add_argument("--overwrite", action="store_true", help="Allow overwriting an existing output directory.")

    # 4. grow
    s4 = sub.add_parser("grow", help="Zero-training CT-locked geodesic sheet growth from a single 3D seed point.")
    s4.add_argument("--ct", required=True, help="OME-Zarr CT volume S3 path, URL, or local Zarr store.")
    s4.add_argument("--seed", required=True, type=float, nargs=3, metavar=("X", "Y", "Z"), help="Initial 3D seed voxel coordinates (x y z).")
    s4.add_argument("--mode", choices=("wavefront", "cartesian"), default="wavefront", help="Growth algorithm: confidence-ordered 2D geodesic wavefront (default) or v1.0 Cartesian front march.")
    s4.add_argument("--voxel-um", type=float, default=8.64, help="Physical voxel spacing in um.")
    s4.add_argument("--generations", type=int, default=24, help="Marched generations per side (output grid is (2g+1)x(2g+1)).")
    s4.add_argument("--generations-u", type=int, default=None, help="Optional row-axis generations override (for rectangular wavefront extents).")
    s4.add_argument("--generations-v", type=int, default=None, help="Optional col-axis generations override (for rectangular wavefront extents).")
    s4.add_argument("--step-um", type=float, default=86.4, help="Uniform physical grid spacing in um.")
    s4.add_argument("--step-vox", type=float, default=None, help="Optional grid spacing in voxels (overrides --step-um / --voxel-um).")
    s4.add_argument("--search-half-um", type=float, default=36.0, help="Normal-ray ridge search half-width in um.")
    s4.add_argument("--no-final-snap", action="store_true", help="Skip the final global recto_snap 2D DP + Fejer certification pass.")
    s4.add_argument("--streamline-baseline", action="store_true", help="Run open-loop tangent-plane streamline baseline instead of CT-locked marching.")
    s4.add_argument("--out", required=True, help="Output VC3D tifxyz directory.")
    s4.add_argument("--scroll", default=None, help="Optional scroll name for reserved-region enforcement.")
    s4.add_argument("--volume-id", default=None, help="Optional volume ID for reserved-region enforcement.")
    s4.add_argument("--level", type=int, default=0, help="OME-Zarr pyramid level (default 0).")
    s4.add_argument("--z-scale", type=float, default=None, help="Optional z_scale override for unregistered eligible alternate volumes.")
    s4.add_argument("--z-offset", type=float, default=None, help="Optional z_offset override for unregistered eligible alternate volumes.")
    s4.add_argument("--z-shape", type=int, default=None, help="Optional level-0 z_shape override for unregistered eligible alternate volumes.")
    s4.add_argument("--max-workers", type=int, default=8, help="Concurrent chunk warm-up workers.")
    s4.add_argument("--overwrite", action="store_true", help="Allow overwriting an existing output directory.")

    # 5. foliate
    s5 = sub.add_parser("foliate", help="Simultaneous M-winding spectral-phase coupled foliation from a seed or init mesh.")
    s5.add_argument("--ct", required=True, help="OME-Zarr CT volume S3 path, URL, or local Zarr store.")
    init_grp = s5.add_mutually_exclusive_group(required=True)
    init_grp.add_argument("--seed", type=float, nargs=3, metavar=("X", "Y", "Z"), help="Grow initial wrap from a single 3D seed voxel (x y z).")
    init_grp.add_argument("--init-mesh", default=None, help="Initial wrap tifxyz directory or S3 prefix.")
    s5.add_argument("--mode", choices=("wavefront", "cartesian"), default="wavefront", help="Seed-growth mode when --seed is used (default: wavefront).")
    s5.add_argument("--voxel-um", type=float, default=2.4, help="Physical voxel spacing in um.")
    s5.add_argument("--n-plus", type=int, default=4, help="Number of forward (+normal) windings to foliate.")
    s5.add_argument("--n-minus", type=int, default=0, help="Number of backward (-normal) windings to foliate.")
    s5.add_argument("--direction-sign", type=float, choices=(1.0, -1.0), default=1.0, help="Normal direction sign (+1 or -1).")
    s5.add_argument("--generations", type=int, default=20, help="Seed-growth generations per side when --seed is used.")
    s5.add_argument("--generations-u", type=int, default=None, help="Optional row-axis generations override when --seed is used.")
    s5.add_argument("--generations-v", type=int, default=None, help="Optional col-axis generations override when --seed is used.")
    s5.add_argument("--step-um", type=float, default=86.4, help="Seed-growth grid spacing in um when --seed is used.")
    s5.add_argument("--step-vox", type=float, default=None, help="Optional seed-growth step in voxels when --seed is used.")
    s5.add_argument("--rows", type=int, nargs=2, default=None, help="Optional row slice [r0, r1) when --init-mesh is used.")
    s5.add_argument("--cols", type=int, nargs=2, default=None, help="Optional col slice [c0, c1) when --init-mesh is used.")
    s5.add_argument("--dense-step-vox", type=float, default=None, help="Optional bilinear densification step (voxels) for --init-mesh.")
    s5.add_argument("--pitch-min-um", type=float, default=48.0, help="Minimum admissible winding pitch in um.")
    s5.add_argument("--pitch-max-um", type=float, default=180.0, help="Maximum admissible winding pitch in um.")
    s5.add_argument("--pitch-hint-um", type=float, default=None, help="Optional soft winding pitch hint in um.")
    s5.add_argument("--min-sep-um", type=float, default=26.0, help="Hard minimum inter-layer separation in um.")
    s5.add_argument("--no-curved-rays", action="store_true", help="Disable curved structure-tensor ray integration.")
    s5.add_argument("--out", required=True, help="Output directory for per-winding VC3D .tifxyz dirs + foliation_report.json.")
    s5.add_argument("--scroll", default=None, help="Optional scroll name for reserved-region enforcement.")
    s5.add_argument("--volume-id", default=None, help="Optional volume ID for reserved-region enforcement.")
    s5.add_argument("--level", type=int, default=0, help="OME-Zarr pyramid level (default 0).")
    s5.add_argument("--z-scale", type=float, default=None, help="Optional z_scale override for unregistered eligible alternate volumes.")
    s5.add_argument("--z-offset", type=float, default=None, help="Optional z_offset override for unregistered eligible alternate volumes.")
    s5.add_argument("--z-shape", type=int, default=None, help="Optional level-0 z_shape override for unregistered eligible alternate volumes.")
    s5.add_argument("--max-workers", type=int, default=8, help="Concurrent chunk warm-up workers.")
    s5.add_argument("--overwrite", action="store_true", help="Allow overwriting an existing output directory.")

    # 6. autofocus
    s6 = sub.add_parser("autofocus", help="Self-supervised CT-only bilayer recto auto-focus on a tifxyz surface.")
    s6.add_argument("--mesh", required=True, help="Input tifxyz directory or S3 prefix.")
    s6.add_argument("--ct", required=True, help="OME-Zarr CT volume S3 path, URL, or local Zarr store.")
    s6.add_argument("--out", required=True, help="Output VC3D tifxyz directory + autofocus_report.json.")
    s6.add_argument("--voxel-um", type=float, default=2.4, help="Physical voxel spacing in um.")
    s6.add_argument("--delta-max-um", type=float, default=20.0, help="Maximum normal micro-offset half-range in um.")
    s6.add_argument("--delta-step-um", type=float, default=3.0, help="Micro-offset sweep spacing in um.")
    s6.add_argument("--slab-half-um", type=float, default=18.0, help="Physically bounded recto slab half-width in um.")
    s6.add_argument("--min-sep-um", type=float, default=None, help="Optional minimum inter-wrap separation in um (enforces zero cross-wrap bleed).")
    s6.add_argument("--rows", type=int, nargs=2, default=None, help="Optional row slice [r0, r1).")
    s6.add_argument("--cols", type=int, nargs=2, default=None, help="Optional col slice [c0, c1).")
    s6.add_argument("--scroll", default=None, help="Optional scroll name for reserved-region enforcement.")
    s6.add_argument("--volume-id", default=None, help="Optional volume ID for reserved-region enforcement.")
    s6.add_argument("--level", type=int, default=0, help="OME-Zarr pyramid level (default 0).")
    s6.add_argument("--z-scale", type=float, default=None, help="Optional z_scale override for unregistered eligible alternate volumes.")
    s6.add_argument("--z-offset", type=float, default=None, help="Optional z_offset override for unregistered eligible alternate volumes.")
    s6.add_argument("--z-shape", type=int, default=None, help="Optional level-0 z_shape override for unregistered eligible alternate volumes.")
    s6.add_argument("--max-workers", type=int, default=8, help="Concurrent chunk warm-up workers.")
    s6.add_argument("--overwrite", action="store_true", help="Allow overwriting an existing output directory.")

    # 7. phase3d
    s7 = sub.add_parser("phase3d", help="3D Mass-Metric Anisotropic Winding PDE foliation (Mode A wrap-anchored or Mode B 0-click).")
    s7.add_argument("--ct", required=True, help="OME-Zarr CT volume S3 path, URL, or local Zarr store.")
    p3_grp = s7.add_mutually_exclusive_group(required=True)
    p3_grp.add_argument("--init-mesh", default=None, help="Mode A anchor wrap tifxyz directory or S3 prefix.")
    p3_grp.add_argument("--crop-lo", type=int, nargs=3, default=None, metavar=("X0", "Y0", "Z0"), help="Mode B 0-click crop lower corner (x0 y0 z0).")
    s7.add_argument("--crop-hi", type=int, nargs=3, default=None, metavar=("X1", "Y1", "Z1"), help="Mode B 0-click crop upper corner (x1 y1 z1), required with --crop-lo.")
    s7.add_argument("--out", required=True, help="Output directory for per-winding VC3D .tifxyz dirs + phase3d_report.json.")
    s7.add_argument("--voxel-um", type=float, default=2.4, help="Physical voxel spacing in um.")
    s7.add_argument("--pde-stride", type=int, default=None, help="Optional PDE grid stride override (voxels).")
    s7.add_argument("--target-pde-um", type=float, default=10.0, help="Target PDE voxel spacing in um.")
    s7.add_argument("--max-pde-voxels", type=int, default=1124864, help="Maximum PDE grid voxel count.")
    s7.add_argument("--n-plus", type=int, default=4, help="Forward (+normal) wraps to extract in Mode A.")
    s7.add_argument("--n-minus", type=int, default=0, help="Backward (-normal) wraps to extract in Mode A.")
    s7.add_argument("--n-wraps", type=int, default=10, help="Consecutive wraps to extract in Mode B (0-click).")
    s7.add_argument("--grid-hw", type=int, nargs=2, default=[28, 28], metavar=("H", "W"), help="Output mesh grid size (H W) in Mode B.")
    s7.add_argument("--rows", type=int, nargs=2, default=None, help="Optional row slice [r0, r1) when --init-mesh is used.")
    s7.add_argument("--cols", type=int, nargs=2, default=None, help="Optional col slice [c0, c1) when --init-mesh is used.")
    s7.add_argument("--dense-step-vox", type=float, default=None, help="Optional bilinear densification step (voxels) for --init-mesh.")
    s7.add_argument("--surface-pred", default=None, help="Optional sheet-surface probability Zarr/S3 URL or local .npy volume (zero ink detection).")
    s7.add_argument("--w-surface-pred", type=float, default=0.0, help="Weight for optional surface-prediction channel (default 0.0 = raw CT).")
    s7.add_argument("--surface-pred-mode", choices=("dropout_gated", "neural_only", "linear"), default="dropout_gated", help="Surface-prediction fusion mode.")
    s7.add_argument("--m0-override-um", type=float, default=None, help="Optional manual single-sheet mass M_0 override in um.")
    s7.add_argument("--no-adaptive-m0", action="store_true", help="Disable spatially adaptive M_0(x) calibration.")
    s7.add_argument("--no-curved-rays", action="store_true", help="Disable curved ray integration during wrap extraction.")
    s7.add_argument("--max-iters", type=int, default=800, help="Maximum PDE solver iterations.")
    s7.add_argument("--min-sep-um", type=float, default=24.0, help="Hard minimum inter-layer separation in um.")
    s7.add_argument("--no-native", action="store_true", help="Disable C99 native solver kernel and use SciPy fallback.")
    s7.add_argument("--scroll", default=None, help="Optional scroll name for reserved-region enforcement.")
    s7.add_argument("--volume-id", default=None, help="Optional volume ID for reserved-region enforcement.")
    s7.add_argument("--level", type=int, default=0, help="OME-Zarr pyramid level (default 0).")
    s7.add_argument("--z-scale", type=float, default=None, help="Optional z_scale override for unregistered eligible alternate volumes.")
    s7.add_argument("--z-offset", type=float, default=None, help="Optional z_offset override for unregistered eligible alternate volumes.")
    s7.add_argument("--z-shape", type=int, default=None, help="Optional level-0 z_shape override for unregistered eligible alternate volumes.")
    s7.add_argument("--max-workers", type=int, default=8, help="Concurrent chunk warm-up workers.")
    s7.add_argument("--overwrite", action="store_true", help="Allow overwriting an existing output directory.")

    # 8. refine
    s8 = sub.add_parser("refine", help="Sparse-ribbon coarse-to-fine CT surface refinement and bilayer recto auto-focus (raw CT only).")
    s8.add_argument("--mesh", required=True, help="Input coarse-level tifxyz directory or S3 prefix.")
    s8.add_argument("--ct", required=True, help="Multiscale OME-Zarr CT volume S3 path, URL, or local Zarr store.")
    s8.add_argument("--out", required=True, help="Output fine-level VC3D tifxyz directory + refine_report.json.")
    s8.add_argument("--coarse-level", type=int, default=2, help="Coarse OME-Zarr pyramid level (default 2).")
    s8.add_argument("--fine-level", type=int, default=1, help="Fine OME-Zarr pyramid level (default 1).")
    s8.add_argument("--coarse-voxel-um", type=float, default=9.6, help="Coarse-level voxel spacing in um.")
    s8.add_argument("--fine-voxel-um", type=float, default=4.8, help="Fine-level voxel spacing in um.")
    s8.add_argument("--upsample-factor", type=int, default=None, help="Optional UV grid upsample factor.")
    s8.add_argument("--target-step-um", type=float, default=None, help="Optional target physical UV step in um.")
    s8.add_argument("--reach-um", type=float, default=36.0, help="Normal-ray DP search half-width in um.")
    s8.add_argument("--ribbon-margin-um", type=float, default=16.0, help="Extra sparse-ribbon CT margin in um.")
    s8.add_argument("--no-dp-snap", action="store_true", help="Skip fine-level 2D Lipschitz DP snapping.")
    s8.add_argument("--no-autofocus", action="store_true", help="Skip fine-level bilayer recto auto-focus.")
    s8.add_argument("--autofocus-delta-max-um", type=float, default=24.0, help="Auto-focus micro-offset half-range in um.")
    s8.add_argument("--autofocus-delta-step-um", type=float, default=2.4, help="Auto-focus micro-offset step in um.")
    s8.add_argument("--slab-half-um", type=float, default=18.0, help="Recto slab half-width in um.")
    s8.add_argument("--min-sep-um", type=float, default=90.0, help="Optional inter-wrap separation bound in um.")
    s8.add_argument("--no-min-sep", action="store_true", help="Disable inter-wrap separation bound.")
    s8.add_argument("--fiber-frame-mode", choices=("auto", "axial", "local_3d_tensor"), default="auto", help="Fiber-orientation frame selection mode (default: auto).")
    s8.add_argument("--rows", type=int, nargs=2, default=None, help="Optional row slice [r0, r1).")
    s8.add_argument("--cols", type=int, nargs=2, default=None, help="Optional col slice [c0, c1).")
    s8.add_argument("--no-native", action="store_true", help="Disable C99 native solver kernel.")
    s8.add_argument("--scroll", default=None, help="Optional scroll name for reserved-region enforcement.")
    s8.add_argument("--volume-id", default=None, help="Optional volume ID for reserved-region enforcement.")
    s8.add_argument("--z-scale", type=float, default=None, help="Optional z_scale override for unregistered eligible alternate volumes.")
    s8.add_argument("--z-offset", type=float, default=None, help="Optional z_offset override for unregistered eligible alternate volumes.")
    s8.add_argument("--z-shape", type=int, default=None, help="Optional level-0 z_shape override for unregistered eligible alternate volumes.")
    s8.add_argument("--max-workers", type=int, default=8, help="Concurrent chunk warm-up workers.")
    s8.add_argument("--overwrite", action="store_true", help="Allow overwriting an existing output directory.")

    # 9. atlas
    s9 = sub.add_parser("atlas", help="Multi-tile, tear-crossing ScrollAtlas sheet growth from 1 click or multi-seed grid (raw CT only).")
    s9.add_argument("--ct", required=True, help="OME-Zarr CT volume S3 path, URL, or local Zarr store.")
    s9.add_argument("--seed", type=float, nargs=3, required=True, metavar=("X", "Y", "Z"), help="Primary 3D seed voxel coordinates (x y z).")
    s9.add_argument("--extra-seed", type=float, nargs=3, action="append", default=None, metavar=("X", "Y", "Z"), help="Optional extra 3D seed voxel coordinates (repeatable).")
    s9.add_argument("--out", required=True, help="Output VC3D tifxyz directory + atlas_report.json.")
    s9.add_argument("--voxel-um", type=float, default=9.6, help="Physical voxel spacing in um.")
    s9.add_argument("--generations", type=int, default=64, help="Atlas grid generations per side.")
    s9.add_argument("--generations-u", type=int, default=None, help="Optional row-axis generations override.")
    s9.add_argument("--generations-v", type=int, default=None, help="Optional col-axis generations override.")
    s9.add_argument("--step-um", type=float, default=153.6, help="Physical grid step in um.")
    s9.add_argument("--step-vox", type=float, default=None, help="Optional grid step in voxels.")
    s9.add_argument("--tile-size", type=int, default=80, help="Tile core size (grid vertices).")
    s9.add_argument("--halo", type=int, default=14, help="Tile overlap halo width (grid vertices).")
    s9.add_argument("--no-auto-branch", action="store_true", help="Disable tear-crossing auto-branching.")
    s9.add_argument("--max-branches", type=int, default=16, help="Maximum number of auto-branches.")
    s9.add_argument("--no-phase-lock", action="store_true", help="Disable coarse 3D winding phase lock guard.")
    s9.add_argument("--phase-lock-tol", type=float, default=0.35, help="Allowed |W - W_seed| deviation under phase lock.")
    s9.add_argument("--phase-lock-level", type=int, default=None, help="Optional OME-Zarr pyramid level for coarse phase-lock solve.")
    s9.add_argument("--refine-l1", action="store_true", help="Run optional coarse-to-fine refinement and save refined.tifxyz.")
    s9.add_argument("--search-half-um", type=float, default=36.0, help="Normal-ray ridge search half-width in um.")
    s9.add_argument("--no-global-final-snap", action="store_true", help="Skip final global DP snap certification.")
    s9.add_argument("--no-native", action="store_true", help="Disable C99 native solver kernel.")
    s9.add_argument("--scroll", default=None, help="Optional scroll name for reserved-region enforcement.")
    s9.add_argument("--volume-id", default=None, help="Optional volume ID for reserved-region enforcement.")
    s9.add_argument("--level", type=int, default=0, help="OME-Zarr pyramid level (default 0).")
    s9.add_argument("--z-scale", type=float, default=None, help="Optional z_scale override for unregistered eligible alternate volumes.")
    s9.add_argument("--z-offset", type=float, default=None, help="Optional z_offset override for unregistered eligible alternate volumes.")
    s9.add_argument("--z-shape", type=int, default=None, help="Optional level-0 z_shape override for unregistered eligible alternate volumes.")
    s9.add_argument("--max-workers", type=int, default=8, help="Concurrent chunk warm-up workers.")
    s9.add_argument("--overwrite", action="store_true", help="Allow overwriting an existing output directory.")

    # 10. slab-phase
    s10 = sub.add_parser("slab-phase", help="0-click Nyquist-safe multi-slab 3D winding phase foliation (geometry-only, zero ink detection).")
    s10.add_argument("--ct", required=True, help="OME-Zarr CT volume S3 path, URL, or local Zarr store.")
    s10.add_argument("--crop-lo", type=int, nargs=3, required=True, metavar=("X0", "Y0", "Z0"), help="Crop lower corner (x0 y0 z0).")
    s10.add_argument("--crop-hi", type=int, nargs=3, required=True, metavar=("X1", "Y1", "Z1"), help="Crop upper corner (x1 y1 z1).")
    s10.add_argument("--out", required=True, help="Output directory for per-winding VC3D .tifxyz dirs + slab_phase_report.json.")
    s10.add_argument("--voxel-um", type=float, default=9.362, help="Physical voxel spacing at --level in um.")
    s10.add_argument("--n-wraps", type=int, default=16, help="Consecutive wraps to extract across the stitched slabs.")
    s10.add_argument("--grid-hw", type=int, nargs=2, default=None, metavar=("H", "W"), help="Optional output mesh grid size (H W).")
    s10.add_argument("--min-wrap-pitch-um", type=float, default=84.0, help="Minimum physical wrap pitch in um for Nyquist guard.")
    s10.add_argument("--nyquist-ratio", type=float, default=0.45, help="Maximum allowed pde_vox_um / min_wrap_pitch_um ratio (< 0.5).")
    s10.add_argument("--target-pde-um", type=float, default=37.45, help="Target PDE voxel spacing in um.")
    s10.add_argument("--pde-level", type=int, default=None, help="Optional explicit OME-Zarr pyramid level for slab PDE solves.")
    s10.add_argument("--pde-stride", type=int, default=None, help="Optional explicit stride on the PDE level.")
    s10.add_argument("--slab-overlap-frac", type=float, default=0.30, help="Axial Z-slab overlap fraction (>= 0.25 recommended).")
    s10.add_argument("--xy-overlap-frac", type=float, default=0.30, help="Lateral XY-slab overlap fraction.")
    s10.add_argument("--max-slab-voxels", type=int, default=650000, help="Maximum voxels per slab PDE grid.")
    s10.add_argument("--slab-z-voxels", type=int, default=None, help="Optional explicit Z-slab size in PDE voxels.")
    s10.add_argument("--max-iters", type=int, default=350, help="Maximum PDE iterations per slab.")
    s10.add_argument("--tol", type=float, default=1.5e-4, help="PDE convergence tolerance per slab.")
    s10.add_argument("--no-adaptive-m0", action="store_true", help="Disable spatially adaptive M_0(x) calibration.")
    s10.add_argument("--min-sep-um", type=float, default=26.0, help="Hard minimum inter-layer separation in um.")
    s10.add_argument("--max-hop-um", type=float, default=360.0, help="Maximum ray hop distance per wrap in um.")
    s10.add_argument("--centerline-lock-um", type=float, default=28.0, help="Centerline lock search window in um.")
    s10.add_argument("--max-edge-factor", type=float, default=2.0, help="Maximum certified edge-length factor.")
    s10.add_argument("--max-cache-mb", type=float, default=256.0, help="Maximum CT cache budget in MiB.")
    s10.add_argument("--no-native", action="store_true", help="Disable C99 native solver kernel.")
    s10.add_argument("--scroll", default=None, help="Optional scroll name for reserved-region enforcement.")
    s10.add_argument("--volume-id", default=None, help="Optional volume ID for reserved-region enforcement.")
    s10.add_argument("--level", type=int, default=0, help="OME-Zarr pyramid level for --crop-lo/--crop-hi (default 0).")
    s10.add_argument("--z-scale", type=float, default=None, help="Optional z_scale override for unregistered eligible alternate volumes.")
    s10.add_argument("--z-offset", type=float, default=None, help="Optional z_offset override for unregistered eligible alternate volumes.")
    s10.add_argument("--z-shape", type=int, default=None, help="Optional level-0 z_shape override for unregistered eligible alternate volumes.")
    s10.add_argument("--max-workers", type=int, default=8, help="Concurrent chunk warm-up workers.")
    s10.add_argument("--overwrite", action="store_true", help="Allow overwriting an existing output directory.")

    # 11. book-peel
    s11 = sub.add_parser("book-peel", help="Shared-gauge M-wrap book-peel foliation with mid-gap air controls (geometry-only, zero ink detection).")
    s11.add_argument("--ct", required=True, help="OME-Zarr CT volume S3 path, URL, or local Zarr store.")
    bp_grp = s11.add_mutually_exclusive_group(required=True)
    bp_grp.add_argument("--seed", type=float, nargs=3, default=None, metavar=("X", "Y", "Z"), help="Primary 3D seed voxel coordinates (x y z) to grow base wrap k=0.")
    bp_grp.add_argument("--base-mesh", default=None, help="Pre-existing base wrap (k=0) tifxyz directory or S3 prefix.")
    s11.add_argument("--out", required=True, help="Output directory for per-wrap + air-control VC3D .tifxyz dirs + book_peel_report.json.")
    s11.add_argument("--wrap-offsets", type=int, nargs="+", default=[-2, -1, 0, 1, 2], help="Integer wrap offsets to extract (must include 0).")
    s11.add_argument("--voxel-um", type=float, default=9.6, help="Physical voxel spacing at --level in um.")
    s11.add_argument("--min-wrap-pitch-um", type=float, default=86.0, help="Minimum physical wrap pitch in um for Nyquist guard.")
    s11.add_argument("--nyquist-ratio", type=float, default=0.45, help="Maximum allowed pde_vox_um / min_wrap_pitch_um ratio (< 0.5).")
    s11.add_argument("--target-pde-um", type=float, default=38.4, help="Target PDE voxel spacing in um.")
    s11.add_argument("--pde-level", type=int, default=None, help="Optional explicit OME-Zarr pyramid level for slab PDE solves.")
    s11.add_argument("--pde-stride", type=int, default=None, help="Optional explicit stride on the PDE level.")
    s11.add_argument("--slab-overlap-frac", type=float, default=0.25, help="Axial Z-slab overlap fraction.")
    s11.add_argument("--xy-overlap-frac", type=float, default=0.25, help="Lateral XY-slab overlap fraction.")
    s11.add_argument("--max-slab-voxels", type=int, default=980000, help="Maximum voxels per slab PDE grid.")
    s11.add_argument("--slab-z-voxels", type=int, default=None, help="Optional explicit Z-slab size in PDE voxels.")
    s11.add_argument("--max-iters", type=int, default=220, help="Maximum PDE iterations per slab.")
    s11.add_argument("--tol", type=float, default=2.5e-4, help="PDE convergence tolerance per slab.")
    s11.add_argument("--no-adaptive-m0", action="store_true", help="Disable spatially adaptive M_0(x) calibration.")
    s11.add_argument("--min-sep-um", type=float, default=28.0, help="Hard minimum inter-layer separation in um.")
    s11.add_argument("--max-hop-um", type=float, default=360.0, help="Maximum ray hop distance per wrap in um.")
    s11.add_argument("--centerline-lock-um", type=float, default=32.0, help="Centerline lock search window in um.")
    s11.add_argument("--max-edge-factor", type=float, default=2.0, help="Maximum certified edge-length factor.")
    s11.add_argument("--max-cache-mb", type=float, default=256.0, help="Maximum CT cache budget in MiB.")
    s11.add_argument("--rows", type=int, nargs=2, default=None, help="Optional row slice [r0, r1) when --base-mesh is used.")
    s11.add_argument("--cols", type=int, nargs=2, default=None, help="Optional col slice [c0, c1) when --base-mesh is used.")
    s11.add_argument("--dense-step-vox", type=float, default=None, help="Optional bilinear densification step (voxels) for --base-mesh.")
    s11.add_argument("--no-native", action="store_true", help="Disable C99 native solver kernel.")
    s11.add_argument("--scroll", default=None, help="Optional scroll name for reserved-region enforcement.")
    s11.add_argument("--volume-id", default=None, help="Optional volume ID for reserved-region enforcement.")
    s11.add_argument("--level", type=int, default=0, help="OME-Zarr pyramid level (default 0).")
    s11.add_argument("--z-scale", type=float, default=None, help="Optional z_scale override for unregistered eligible alternate volumes.")
    s11.add_argument("--z-offset", type=float, default=None, help="Optional z_offset override for unregistered eligible alternate volumes.")
    s11.add_argument("--z-shape", type=int, default=None, help="Optional level-0 z_shape override for unregistered eligible alternate volumes.")
    s11.add_argument("--max-workers", type=int, default=8, help="Concurrent chunk warm-up workers.")
    s11.add_argument("--overwrite", action="store_true", help="Allow overwriting an existing output directory.")

    # 12. isosurface
    s12 = sub.add_parser("isosurface", help="Direct winding-field iso-surface extraction W(x)=W_target (geometry-only, zero ink detection).")
    s12.add_argument("--ct", required=True, help="OME-Zarr CT volume S3 path, URL, or local Zarr store.")
    s12.add_argument("--crop-lo", type=int, nargs=3, required=True, metavar=("X0", "Y0", "Z0"), help="Crop lower corner (x0 y0 z0).")
    s12.add_argument("--crop-hi", type=int, nargs=3, required=True, metavar=("X1", "Y1", "Z1"), help="Crop upper corner (x1 y1 z1).")
    s12.add_argument("--seed", type=float, nargs=3, default=None, metavar=("X", "Y", "Z"), help="Optional 3D seed voxel coordinates (x y z) selecting the target wrap.")
    s12.add_argument("--out", required=True, help="Output VC3D tifxyz directory + isosurface_report.json.")
    s12.add_argument("--voxel-um", type=float, default=9.6, help="Physical voxel spacing at --level in um.")
    s12.add_argument("--step-u-um", type=float, default=153.6, help="Output grid arc-length spacing u in um.")
    s12.add_argument("--step-v-um", type=float, default=153.6, help="Output grid axial spacing v in um.")
    s12.add_argument("--target-phase", type=float, default=None, help="Optional explicit scalar target phase W_target.")
    s12.add_argument("--min-contour-length-um", type=float, default=400.0, help="Minimum per-slice contour length in um.")
    s12.add_argument("--spiral-chirality-mode", choices=("auto", "off", "force_pos", "force_neg"), default="auto", help="Hodge spiral chirality lift mode (default: auto).")
    s12.add_argument("--no-ct-ridge-lock", action="store_true", help="Disable sparse-ribbon CT ridge-centerline lock.")
    s12.add_argument("--min-wrap-pitch-um", type=float, default=86.0, help="Minimum physical wrap pitch in um for Nyquist guard.")
    s12.add_argument("--nyquist-ratio", type=float, default=0.45, help="Maximum allowed pde_vox_um / min_wrap_pitch_um ratio (< 0.5).")
    s12.add_argument("--target-pde-um", type=float, default=38.4, help="Target PDE voxel spacing in um.")
    s12.add_argument("--pde-level", type=int, default=None, help="Optional explicit OME-Zarr pyramid level for slab PDE solves.")
    s12.add_argument("--pde-stride", type=int, default=None, help="Optional explicit stride on the PDE level.")
    s12.add_argument("--slab-overlap-frac", type=float, default=0.30, help="Axial Z-slab overlap fraction (>= 0.25).")
    s12.add_argument("--xy-overlap-frac", type=float, default=0.30, help="Lateral XY-slab overlap fraction.")
    s12.add_argument("--max-slab-voxels", type=int, default=2400000, help="Maximum voxels per unsplit slab PDE grid.")
    s12.add_argument("--slab-z-voxels", type=int, default=None, help="Optional explicit Z-slab size in PDE voxels.")
    s12.add_argument("--max-iters", type=int, default=220, help="Maximum PDE iterations per slab.")
    s12.add_argument("--tol", type=float, default=3e-4, help="PDE convergence tolerance per slab.")
    s12.add_argument("--adaptive-m0", action="store_true", help="Enable spatially adaptive M_0(x) calibration.")
    kf_grp = s12.add_mutually_exclusive_group()
    kf_grp.add_argument("--keyframe-streaming", dest="use_keyframe_streaming", action="store_true", default=None, help="Force thin keyframe Z-slab streaming with 3D IFT ODE propagation.")
    kf_grp.add_argument("--no-keyframe-streaming", dest="use_keyframe_streaming", action="store_false", help="Disable keyframe streaming and use dense axial Z-slab streaming.")
    s12.add_argument("--max-edge-factor", type=float, default=2.0, help="Maximum certified edge-length factor.")
    s12.add_argument("--max-cache-mb", type=float, default=224.0, help="Maximum CT cache budget in MiB.")
    s12.add_argument("--no-native", action="store_true", help="Disable C99 native solver kernel.")
    s12.add_argument("--scroll", default=None, help="Optional scroll name for reserved-region enforcement.")
    s12.add_argument("--volume-id", default=None, help="Optional volume ID for reserved-region enforcement.")
    s12.add_argument("--level", type=int, default=0, help="OME-Zarr pyramid level for --crop-lo/--crop-hi/--seed (default 0).")
    s12.add_argument("--z-scale", type=float, default=None, help="Optional z_scale override for unregistered eligible alternate volumes.")
    s12.add_argument("--z-offset", type=float, default=None, help="Optional z_offset override for unregistered eligible alternate volumes.")
    s12.add_argument("--z-shape", type=int, default=None, help="Optional level-0 z_shape override for unregistered eligible alternate volumes.")
    s12.add_argument("--max-workers", type=int, default=8, help="Concurrent chunk warm-up workers.")
    s12.add_argument("--overwrite", action="store_true", help="Allow overwriting an existing output directory.")

    # 13. multiscroll-iso
    s13 = sub.add_parser("multiscroll-iso", help="0-click wide/tall multi-slab winding-field iso-surface foliation (geometry-only, zero ink detection).")
    s13.add_argument("--ct", required=True, help="OME-Zarr CT volume S3 path, URL, or local Zarr store.")
    s13.add_argument("--crop-lo", type=int, nargs=3, required=True, metavar=("X0", "Y0", "Z0"), help="Crop lower corner (x0 y0 z0).")
    s13.add_argument("--crop-hi", type=int, nargs=3, required=True, metavar=("X1", "Y1", "Z1"), help="Crop upper corner (x1 y1 z1).")
    s13.add_argument("--out", required=True, help="Output directory for per-winding VC3D .tifxyz dirs + multiscroll_iso_report.json.")
    s13.add_argument("--voxel-um", type=float, default=9.362, help="Physical voxel spacing at --level in um.")
    s13.add_argument("--n-wraps", type=int, default=20, help="Consecutive wraps to extract across the streamed Z-slabs.")
    s13.add_argument("--step-u-um", type=float, default=None, help="Output grid arc-length spacing u in um (default: max(149.8, 4 * voxel_um)).")
    s13.add_argument("--step-v-um", type=float, default=None, help="Output grid axial spacing v in um (default: max(149.8, 4 * voxel_um)).")
    s13.add_argument("--min-contour-length-um", type=float, default=1200.0, help="Minimum per-slice contour length in um.")
    s13.add_argument("--spiral-chirality-mode", choices=("auto", "off", "force_pos", "force_neg"), default="auto", help="Hodge spiral chirality lift mode (default: auto).")
    s13.add_argument("--no-ct-ridge-lock", action="store_true", help="Disable sparse-ribbon CT ridge-centerline lock.")
    s13.add_argument("--min-wrap-pitch-um", type=float, default=84.0, help="Minimum physical wrap pitch in um for Nyquist guard.")
    s13.add_argument("--nyquist-ratio", type=float, default=0.45, help="Maximum allowed pde_vox_um / min_wrap_pitch_um ratio (< 0.5).")
    s13.add_argument("--target-pde-um", type=float, default=None, help="Target PDE voxel spacing in um (default: min(37.45, nyquist_limit)).")
    s13.add_argument("--pde-level", type=int, default=None, help="Optional explicit OME-Zarr pyramid level for slab PDE solves.")
    s13.add_argument("--pde-stride", type=int, default=None, help="Optional explicit stride on the PDE level.")
    s13.add_argument("--slab-overlap-frac", type=float, default=0.30, help="Axial Z-slab overlap fraction (>= 0.25).")
    s13.add_argument("--xy-overlap-frac", type=float, default=0.30, help="Lateral XY-slab overlap fraction.")
    s13.add_argument("--max-slab-voxels", type=int, default=2200000, help="Maximum voxels per unsplit slab PDE grid.")
    s13.add_argument("--slab-z-voxels", type=int, default=None, help="Optional explicit Z-slab size in PDE voxels.")
    s13.add_argument("--max-iters", type=int, default=220, help="Maximum PDE iterations per slab.")
    s13.add_argument("--tol", type=float, default=3.5e-4, help="PDE convergence tolerance per slab.")
    s13.add_argument("--no-adaptive-m0", action="store_true", help="Disable spatially adaptive M_0(x) calibration.")
    s13.add_argument("--min-sep-um", type=float, default=24.0, help="Hard minimum inter-wrap separation in um.")
    s13.add_argument("--max-edge-factor", type=float, default=2.0, help="Maximum certified edge-length factor.")
    s13.add_argument("--max-cache-mb", type=float, default=224.0, help="Maximum CT cache budget in MiB.")
    s13.add_argument("--no-native", action="store_true", help="Disable C99 native solver kernel.")
    s13.add_argument("--scroll", default=None, help="Optional scroll name for reserved-region enforcement.")
    s13.add_argument("--volume-id", default=None, help="Optional volume ID for reserved-region enforcement.")
    s13.add_argument("--level", type=int, default=0, help="OME-Zarr pyramid level for --crop-lo/--crop-hi (default 0).")
    s13.add_argument("--z-scale", type=float, default=None, help="Optional z_scale override for unregistered eligible alternate volumes.")
    s13.add_argument("--z-offset", type=float, default=None, help="Optional z_offset override for unregistered eligible alternate volumes.")
    s13.add_argument("--z-shape", type=int, default=None, help="Optional level-0 z_shape override for unregistered eligible alternate volumes.")
    s13.add_argument("--max-workers", type=int, default=8, help="Concurrent chunk warm-up workers.")
    s13.add_argument("--overwrite", action="store_true", help="Allow overwriting an existing output directory.")

    # 14. whole-scroll
    s14 = sub.add_parser("whole-scroll", help="ScrollFoliate v6.0 4-stage whole-scroll unwrapping & VC3D/villa export bundle (geometry-only).")
    s14.add_argument("--ct", default=None, help="OME-Zarr CT path, URL, or local Zarr store (optional when --scroll is in the 46-scroll catalog).")
    s14.add_argument("--sp", default=None, help="Optional surface-m7 prediction Zarr S3 path, URL, local Zarr store, or .npy.")
    s14.add_argument("--out", required=True, help="Output bundle directory (windings/, certified.csv, umbilicus.json, reports).")
    s14.add_argument("--scroll", default="synthetic", help="Scroll ID (e.g. PHerc0139, PHerc0211, or synthetic).")
    s14.add_argument("--volume-id", default=None, help="Volume ID (required on eligible Grand Prize scrolls for reserved-region enforcement).")
    s14.add_argument("--crop-lo", type=int, nargs=3, default=None, metavar=("X0", "Y0", "Z0"), help="Optional crop lower corner (x0 y0 z0).")
    s14.add_argument("--crop-hi", type=int, nargs=3, default=None, metavar=("X1", "Y1", "Z1"), help="Optional crop upper corner (x1 y1 z1).")
    s14.add_argument("--umbilicus", type=float, nargs=3, default=None, metavar=("X", "Y", "Z"), help="Optional constant umbilicus center override (x y z).")
    s14.add_argument("--voxel-um", type=float, default=9.362, help="Physical voxel spacing at --level in um.")
    s14.add_argument("--work-voxel-um", type=float, default=37.45, help="Working voxel spacing for stages (a)-(c) in um.")
    s14.add_argument("--min-wrap-pitch-um", type=float, default=84.0, help="Minimum physical wrap pitch in um.")
    s14.add_argument("--n-radial-belts", type=int, default=8, help="Radial self-calibration belts for K14 dual-witness crests.")
    s14.add_argument("--n-angles", type=int, default=120, help="Angular rays around the umbilicus.")
    s14.add_argument("--max-crests-per-ray", type=int, default=48, help="Maximum candidate crests retained per ray.")
    s14.add_argument("--mc-recounts", type=int, default=5, help="Deterministic Monte-Carlo recounts for confidence.tif.")
    s14.add_argument("--step-u-um", type=float, default=150.0, help="Output grid arc-length spacing u in um.")
    s14.add_argument("--step-v-um", type=float, default=150.0, help="Output grid axial spacing v in um.")
    s14.add_argument("--arap-iters", type=int, default=16, help="K13 ARAP local-global flattening iterations.")
    s14.add_argument("--slab-z-voxels", type=int, default=48, help="Z-slab depth in working voxels.")
    s14.add_argument("--slab-overlap-frac", type=float, default=0.25, help="Z-slab overlap fraction.")
    s14.add_argument("--max-cache-mb", type=float, default=256.0, help="Maximum CT cache budget in MiB.")
    s14.add_argument("--max-workers", type=int, default=8, help="Concurrent chunk warm-up workers.")
    s14.add_argument("--ct-only", action="store_true", help="Force CT-only mode (ignore --sp and catalog surface-m7).")
    s14.add_argument("--global-k12", action="store_true", help="Use v6.2 Single-Global-3D-K12 whole-scroll engine (one global K12 solve, reindex=False, fit_spiral constraints).")
    s14.add_argument("--z-ray-stride", type=int, default=None, help="Optional explicit Z-slice stride for whole-scroll extraction.")
    s14.add_argument("--band-r", type=int, default=None, help="Optional Ishikawa label band half-width (default 6 for --global-k12).")
    s14.add_argument("--no-subdivide-z", action="store_true", help="Disable 2x Z-subdivision mid-row lock in --global-k12.")
    s14.add_argument("--min-cert", type=float, default=90.0, help="Minimum certificate threshold (0..100) for relative_windings.json constraints.")
    s14.add_argument("--enforce-non-reserved", action="store_true", help="Fail closed on reserved highest-z third even for geometry-only calls.")
    s14.add_argument("--prefer-vcd3d", action="store_true", help="When resolving --ct from catalog, prefer the .vcd3d.zarr volume.")
    s14.add_argument("--dec23-out", default=None, help="Optional output dir for Dec 23 vctomo-transformed bundle.")
    s14.add_argument("--dec23-volume-id", default=None, help="Optional Dec 23 target volume ID override.")
    s14.add_argument("--purpose", default="whole_scroll_geometry", help="Compliance audit purpose string.")
    s14.add_argument("--no-native", action="store_true", help="Disable C99 native kernels K12-K15.")
    s14.add_argument("--level", type=int, default=0, help="OME-Zarr pyramid level (default 0).")
    s14.add_argument("--z-scale", type=float, default=None, help="Optional z_scale override for unregistered eligible alternate volumes.")
    s14.add_argument("--z-offset", type=float, default=None, help="Optional z_offset override for unregistered eligible alternate volumes.")
    s14.add_argument("--z-shape", type=int, default=None, help="Optional level-0 z_shape override for unregistered eligible alternate volumes.")
    s14.add_argument("--overwrite", action="store_true", help="Allow overwriting an existing output directory.")

    # 15. refine-external
    s15 = sub.add_parser("refine-external", help="Universal ScrollFoliate v6.0 refiner for ANY external .tifxyz surface or multi-wrap stack.")
    s15.add_argument("--mesh", nargs="+", required=True, help="One or more external .tifxyz directories or S3 prefixes (2+ runs symmetric stack mode).")
    s15.add_argument("--neighbor", action="append", default=None, help="Optional neighbor .tifxyz directory/prefix for single-mesh collision avoidance (repeatable).")
    s15.add_argument("--ct", required=True, help="OME-Zarr CT volume S3 path, URL, or local Zarr store.")
    s15.add_argument("--sp", default=None, help="Optional surface-m7 prediction Zarr S3 path, URL, local Zarr store, or .npy.")
    s15.add_argument("--out", required=True, help="Output directory for refined .tifxyz, certificate.tif, and refinement reports.")
    s15.add_argument("--voxel-um", type=float, default=9.362, help="Physical voxel spacing at --level in um.")
    s15.add_argument("--corridor-max-frac", type=float, default=0.45, help="Max normal shift as fraction of min_gap (< 0.5).")
    s15.add_argument("--recto-snap-max-shift-um", type=float, default=36.0, help="Max corridor-bounded recto-snap shift in um.")
    s15.add_argument("--min-collision-gap-um", type=float, default=16.0, help="Minimum inter-wrap collision gap in um.")
    s15.add_argument("--arap-iters", type=int, default=16, help="K13 ARAP local-global flattening iterations.")
    s15.add_argument("--no-halo-deghost", action="store_true", help="Disable m7 air-halo de-ghosting.")
    s15.add_argument("--no-collision-elimination", action="store_true", help="Disable inter-wrap collision elimination.")
    s15.add_argument("--no-arap", action="store_true", help="Disable K13 ARAP flattening.")
    s15.add_argument("--max-cache-mb", type=float, default=256.0, help="Maximum CT cache budget in MiB.")
    s15.add_argument("--max-workers", type=int, default=8, help="Concurrent chunk warm-up workers.")
    s15.add_argument("--enforce-non-reserved", action="store_true", help="Fail closed on reserved highest-z third even for geometry-only calls.")
    s15.add_argument("--purpose", default="external_refiner_geometry", help="Compliance audit purpose string.")
    s15.add_argument("--no-native", action="store_true", help="Disable C99 native kernels K12-K15.")
    s15.add_argument("--scroll", default=None, help="Optional scroll ID for reserved-region enforcement.")
    s15.add_argument("--volume-id", default=None, help="Optional volume ID for reserved-region enforcement.")
    s15.add_argument("--level", type=int, default=0, help="OME-Zarr pyramid level (default 0).")
    s15.add_argument("--z-scale", type=float, default=None, help="Optional z_scale override for unregistered eligible alternate volumes.")
    s15.add_argument("--z-offset", type=float, default=None, help="Optional z_offset override for unregistered eligible alternate volumes.")
    s15.add_argument("--z-shape", type=int, default=None, help="Optional level-0 z_shape override for unregistered eligible alternate volumes.")
    s15.add_argument("--overwrite", action="store_true", help="Allow overwriting an existing output directory.")

    # 16. list-scrolls
    s16 = sub.add_parser("list-scrolls", help="List the verified 46-scroll Vesuvius Challenge S3 catalog (36 volumes+m7, 10 CT-only).")
    s16.add_argument("--mode", choices=("ct_plus_m7", "ct_only"), default=None, help="Filter by catalog mode.")
    s16.add_argument("--has-lasagna", choices=("any", "yes", "no"), default="any", help="Filter by lasagna availability.")
    s16.add_argument("--eligible-only", action="store_true", help="List only the 13 eligible Grand Prize scrolls.")
    s16.add_argument("--summary-only", action="store_true", help="Print only aggregate catalog counts.")
    s16.add_argument("--format", choices=("json", "table"), default="json", help="Output format (default: json).")

    # 17. render-strip
    s17 = sub.add_parser("render-strip", help="Render an auto-contrasted CT (or non-eligible ink-overlay) strip PNG from a .tifxyz surface.")
    s17.add_argument("--mesh", required=True, help="Input .tifxyz surface directory.")
    s17.add_argument("--ct", required=True, help="OME-Zarr CT path/URL, local Zarr store, or local .npy/.tif volume.")
    s17.add_argument("--out", required=True, help="Output PNG path.")
    s17.add_argument("--level", type=int, default=0, help="OME-Zarr pyramid level (default 0).")
    s17.add_argument("--scale-factor", type=float, default=1.0, help="Output sampling density in px per level-0 voxel (default 1.0).")
    s17.add_argument("--slab-offsets", type=float, nargs="+", default=[0.0], help="Normal-direction offsets (level-0 voxels) for slab-MIP.")
    s17.add_argument("--ink", default=None, help="Optional 3D ink volume (Zarr/URL or .npy/.tif). Fail-closed gate refuses eligible scrolls & blank --scroll.")
    s17.add_argument("--scroll", default=None, help="Scroll name (required and non-eligible whenever --ink is provided).")
    s17.add_argument("--volume-id", default=None, help="Optional scan volume ID for compliance audit metadata.")
    s17.add_argument("--max-workers", type=int, default=8, help="Concurrent Zarr chunk read workers.")

    # 18. export-pcl
    s18 = sub.add_parser("export-pcl", help="Export ScrollPrize vc_pointcollections v1 relative_windings.json from any numbered .tifxyz directory.")
    s18.add_argument("--windings", required=True, help="Directory of numbered .tifxyz winding folders (or parent containing windings/ or surfaces/).")
    umb_grp = s18.add_mutually_exclusive_group(required=True)
    umb_grp.add_argument("--umbilicus", default=None, help="Path to umbilicus JSON file (points/umbilicus/umbilicus_xyz/centerline or [[x,y,z],...]).")
    umb_grp.add_argument("--umbilicus-xyz", type=float, nargs=3, default=None, metavar=("X", "Y", "Z"), help="Constant umbilicus center (x y z).")
    s18.add_argument("--sense", type=int, choices=(-1, 1), default=1, help="Spiral winding chirality (+1 or -1; default 1).")
    s18.add_argument("--out", required=True, help="Output relative_windings.json path.")
    s18.add_argument("--tool", choices=("auto", "scrollfoliate", "spirafolia", "sheetwalk", "turncount"), default="auto", help="Winding directory naming convention (default: auto).")
    s18.add_argument("--min-cert", type=float, default=85.0, help="Minimum certificate (0..100) for emitted constraints (default: 85.0; pass 90.0 for strict global-k12).")
    s18.add_argument("--z-step", type=int, default=64, help="Z-slice spacing between ray planes (default: 64).")
    s18.add_argument("--n-rays", type=int, default=32, help="Number of angular rays per Z-slice (default: 32).")
    s18.add_argument("--merge-tol-vox", type=float, default=3.5, help="Cut-ray duplicate merge tolerance in voxels (default: 3.5).")
    s18.add_argument("--max-step-dist-vox", type=float, default=44.0, help="Maximum adjacent-turn radial step distance in voxels (default: 44.0).")
    return p


def _load_volume_or_zarr(path_or_url: str) -> object:
    """Open a local `.npy`/`.tif` array or an OME-Zarr client (local or remote S3/HTTP)."""
    p_str = str(path_or_url)
    if p_str.startswith(("http://", "https://", "s3://")):
        return open_zarr_client(p_str)
    p = Path(p_str)
    if p.is_file():
        suf = p.suffix.lower()
        if suf == ".npy":
            return np.load(p, mmap_mode="r")
        if suf in (".tif", ".tiff"):
            import tifffile

            return tifffile.imread(p)
        raise ValueError(f"Unsupported volume file extension {p.suffix!r} for {p}")
    return open_zarr_client(p_str)


def _load_offset_ct(
    ct_location: str,
    lo_xyz: np.ndarray,
    hi_xyz: np.ndarray,
    max_ct_mib: float,
    expect_shapes: list[tuple[str, list[int]]] | None = None,
) -> tuple[np.ndarray, np.ndarray, list[int], list[int]]:
    if not math.isfinite(max_ct_mib) or max_ct_mib <= 0:
        raise VillaCompatError("--max-ct-mib must be finite and positive", exit_code=EXIT_INPUT_ERROR)
    label = safe_ct_location(ct_location)
    try:
        client = open_zarr_client(ct_location)
        info = client.level_info(0)
    except Exception as err:
        raise VillaCompatError(
            f"cannot open CT array {label} ({type(err).__name__}; remote diagnostics withheld)",
            exit_code=EXIT_INPUT_ERROR,
        ) from None
    shape_zyx = [int(v) for v in info.shape]
    if expect_shapes:
        for name, want in expect_shapes:
            if [int(v) for v in want] != shape_zyx:
                raise VillaCompatError(
                    f"{name} base_shape_zyx {[int(v) for v in want]} differs from CT shape {shape_zyx}: not the same volume",
                    exit_code=EXIT_INPUT_ERROR,
                )
    lo = np.maximum(0, lo_xyz)
    hi = np.minimum(np.array(shape_zyx[::-1], dtype=int), hi_xyz)
    if (hi <= lo).any():
        raise VillaCompatError("requested CT crop is empty or outside the volume", exit_code=EXIT_INPUT_ERROR)
    nbytes = int(np.prod(hi - lo, dtype=object))
    max_bytes = int(max_ct_mib * 1024**2)
    if nbytes > max_bytes:
        raise VillaCompatError(
            f"CT crop needs {nbytes} raw bytes, exceeding {max_bytes} byte limit; set --roi or increase --max-ct-mib",
            exit_code=EXIT_INPUT_ERROR,
        )
    try:
        vol = read_ct_crop_concurrent(client, int(lo[2]), int(hi[2]), int(lo[1]), int(hi[1]), int(lo[0]), int(hi[0]))
    except Exception as err:
        raise VillaCompatError(
            f"cannot read CT array {label} ({type(err).__name__}; remote diagnostics withheld)",
            exit_code=EXIT_INPUT_ERROR,
        ) from None
    chunks = list(info.inner_chunks) if (info.sharded and info.inner_chunks is not None) else list(info.chunks)
    return vol, lo.astype(np.float64), shape_zyx, [int(v) for v in chunks]


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)

    try:
        if args.cmd == "snap":
            cfg = SnapConfig(
                voxel_um=args.voxel_um,
                reach_um=args.reach_um,
                max_slope=args.max_slope,
                w_surf_pred=float(args.w_surf_pred),
            )
            saved, res = snap_tifxyz_on_omezarr(
                args.mesh,
                args.ct,
                args.out,
                cfg,
                dense_step_vox=args.dense_step_vox,
                row_slice=tuple(args.rows) if args.rows else None,
                col_slice=tuple(args.cols) if args.cols else None,
                repair_pockets=bool(args.repair_sheet_switches),
                tiled=bool(args.tiled),
                tile_size=int(args.tile_size),
                halo=int(args.halo),
                surface_pred_path_or_url=args.surface_pred,
                level=int(args.level),
                scroll=args.scroll,
                volume_id=args.volume_id,
            )
            print(json.dumps({"out": str(saved), "paper_threshold": res.paper_threshold, **res.diagnostics}, indent=2))
            return 0

        if args.cmd == "offset":
            cfg = SnapConfig(voxel_um=args.voxel_um)
            start_m = load_tifxyz_any(args.start)
            fit_m = load_tifxyz_any(args.fit)
            roi = np.array([args.roi[:3], args.roi[3:]], dtype=np.float64) if args.roi else None
            pts = np.concatenate([start_m.coords_xyz().reshape(-1, 3), fit_m.coords_xyz().reshape(-1, 3)], axis=0)
            if roi is not None:
                lo = np.floor(roi[0] / 128).astype(int) * 128
                hi = (np.floor(roi[1] / 128).astype(int) + 1) * 128
            else:
                margin = int(math.ceil(cfg.reach_vox)) + 16
                lo = np.floor(pts.min(axis=0) - margin).astype(int)
                hi = np.ceil(pts.max(axis=0) + margin).astype(int)

            expect = []
            if args.villa_compat:
                if start_m.meta.get("base_shape_zyx") is not None:
                    expect.append(("--start", start_m.meta["base_shape_zyx"]))
                if fit_m.meta.get("base_shape_zyx") is not None:
                    expect.append(("--fit", fit_m.meta["base_shape_zyx"]))

            vol, org, full_shape_zyx, chunks_zyx = _load_offset_ct(args.ct, lo, hi, float(args.max_ct_mib), expect)

            if args.villa_compat:
                res = snap_offset_villa_compat(
                    start_m.coords_xyz(),
                    fit_m.coords_xyz(),
                    vol,
                    org,
                    args.offset,
                    cfg,
                    ct_location=args.ct,
                    full_ct_shape_zyx=full_shape_zyx,
                    chunks_zyx=chunks_zyx,
                    start_meta=start_m.meta,
                    fit_meta=fit_m.meta,
                    start_path=args.start,
                    fit_path=args.fit,
                    out_dir=args.out,
                    roi_bounds_xyz=roi,
                    dense_step_vox=args.dense_step_vox,
                    strict_gate=bool(args.strict_gate),
                )
                rep = {k: v for k, v in res["report"].items() if k != "params"}
                print(json.dumps(rep, indent=2))
                if res["exit_code"] == 2:
                    print(f"recto-snap offset: refused (verdict {res['verdict']}): {rep.get('refusal_reason')}", file=sys.stderr)
                elif res["exit_code"] == 4:
                    print("recto-snap offset: delivered with --no-strict-gate; inspect before use (winding_verified=false)", file=sys.stderr)
                else:
                    print("recto-snap offset: safety gate passed; winding_verified=false", file=sys.stderr)
                return int(res["exit_code"])

            out = snap_offset_surface_guided(
                start_m.coords_xyz(),
                fit_m.coords_xyz(),
                vol,
                org,
                args.offset,
                cfg,
                dense_step_vox=args.dense_step_vox,
                roi_bounds_xyz=roi,
            )
            valid = out["valid"]
            xyz = out["xyz"]
            subdiv = out["grid_subdivision"]
            fit_scale = fit_m.meta.get("scale", [0.05, 0.05])
            meta = {
                "format": "tifxyz",
                "type": "seg",
                "name": Path(args.out).name,
                "scale": [float(fit_scale[0]) * subdiv, float(fit_scale[1]) * subdiv],
                "recto_snap_offset": {
                    "paper_threshold": out["paper_threshold"],
                    "min_separation_vox": out["min_separation_vox"],
                    "min_separation_um": out["min_separation_um"],
                    **out["diagnostics"],
                },
            }
            mesh = TifxyzMesh(
                x=np.where(valid, xyz[..., 0], -1.0).astype(np.float32),
                y=np.where(valid, xyz[..., 1], -1.0).astype(np.float32),
                z=np.where(valid, xyz[..., 2], -1.0).astype(np.float32),
                mask=np.where(valid, 255, 0).astype(np.uint8),
                meta=meta,
            )
            saved = write_tifxyz(mesh, args.out, overwrite=True)
            print(json.dumps({"out": str(saved), **meta["recto_snap_offset"]}, indent=2))
            return 0

        if args.cmd == "transfer":
            vox_um = (
                float(args.voxel_um)
                if args.voxel_um is not None
                else (ELIGIBLE_SCROLLS[args.scroll].orig_voxel_um if args.scroll in ELIGIBLE_SCROLLS else 9.362)
            )
            cfg = SnapConfig(voxel_um=vox_um, reach_um=float(args.reach_um))
            res = transfer_tifxyz_to_dec23_vcd3d(
                args.mesh,
                args.scroll,
                args.orig_vol,
                args.dec23_vol,
                args.dec23_zarr,
                args.out,
                cfg,
                z_scale=args.z_scale,
                z_offset=args.z_offset,
                purpose=args.purpose,
                row_slice=tuple(args.rows) if args.rows else None,
                col_slice=tuple(args.cols) if args.cols else None,
                dense_step_vox=args.dense_step_vox,
                repair_pockets=bool(args.repair_sheet_switches),
                allow_identity=bool(args.allow_identity),
                dry_run_no_snap=bool(args.dry_run),
                overwrite=bool(args.overwrite),
            )
            print(
                json.dumps(
                    {
                        "out": str(res["out_dir"]) if res["out_dir"] is not None else None,
                        "transform_source": res["transform_source"],
                        "z_shift_vox_stats": res["z_shift_vox_stats"],
                        "reserved_region_audit": res["reserved_region_audit"],
                        "crop_origin_xyz": res["crop_origin_xyz"].tolist() if res["crop_origin_xyz"] is not None else None,
                        "crop_shape_zyx": res["crop_shape_zyx"],
                    },
                    indent=2,
                )
            )
            return 0

        if args.cmd == "grow":
            gcfg = GrowConfig(
                voxel_um=float(args.voxel_um),
                generations=int(args.generations),
                generations_u=int(args.generations_u) if args.generations_u is not None else None,
                generations_v=int(args.generations_v) if args.generations_v is not None else None,
                step_um=float(args.step_um),
                step_vox=float(args.step_vox) if args.step_vox is not None else None,
                search_half_um=float(args.search_half_um),
                final_snap=not bool(args.no_final_snap),
            )
            gcfg.validate()
            _saved, _gres, report = grow_from_seed_on_zarr(
                args.ct,
                tuple(float(v) for v in args.seed),
                args.out,
                gcfg,
                mode=str(args.mode),
                level=int(args.level),
                scroll=args.scroll,
                volume_id=args.volume_id,
                z_scale=args.z_scale,
                z_offset=args.z_offset,
                z_shape=args.z_shape,
                max_workers=int(args.max_workers),
                streamline_baseline=bool(args.streamline_baseline),
                overwrite=bool(args.overwrite),
            )
            print(json.dumps(report, indent=2))
            return 0

        if args.cmd == "foliate":
            fcfg = FoliateConfig(
                voxel_um=float(args.voxel_um),
                pitch_min_um=float(args.pitch_min_um),
                pitch_max_um=float(args.pitch_max_um),
                pitch_hint_um=float(args.pitch_hint_um) if args.pitch_hint_um is not None else None,
                min_layer_separation_um=float(args.min_sep_um),
                use_curved_rays=not bool(args.no_curved_rays),
            )
            fcfg.validate()
            gcfg = (
                GrowConfig(
                    voxel_um=float(args.voxel_um),
                    generations=int(args.generations),
                    generations_u=int(args.generations_u) if args.generations_u is not None else None,
                    generations_v=int(args.generations_v) if args.generations_v is not None else None,
                    step_um=float(args.step_um),
                    step_vox=float(args.step_vox) if args.step_vox is not None else None,
                )
                if args.seed is not None
                else None
            )
            if gcfg is not None:
                gcfg.validate()
            _saved, _fres, report = foliate_on_zarr(
                args.ct,
                args.out,
                fcfg,
                seed_xyz=tuple(float(v) for v in args.seed) if args.seed is not None else None,
                init_mesh_path=args.init_mesh,
                grow_cfg=gcfg,
                grow_mode=str(args.mode),
                row_slice=tuple(args.rows) if args.rows else None,
                col_slice=tuple(args.cols) if args.cols else None,
                dense_step_vox=float(args.dense_step_vox) if args.dense_step_vox is not None else None,
                n_plus=int(args.n_plus),
                n_minus=int(args.n_minus),
                direction_sign=float(args.direction_sign),
                level=int(args.level),
                scroll=args.scroll,
                volume_id=args.volume_id,
                z_scale=args.z_scale,
                z_offset=args.z_offset,
                z_shape=args.z_shape,
                max_workers=int(args.max_workers),
                overwrite=bool(args.overwrite),
            )
            print(json.dumps(report, indent=2))
            return 0

        if args.cmd == "autofocus":
            acfg = AutoFocusConfig(
                voxel_um=float(args.voxel_um),
                delta_max_um=float(args.delta_max_um),
                delta_step_um=float(args.delta_step_um),
                slab_half_um=float(args.slab_half_um),
                min_sep_um=float(args.min_sep_um) if args.min_sep_um is not None else None,
            )
            acfg.validate()
            _saved, _ares, report = autofocus_on_zarr(
                args.mesh,
                args.ct,
                args.out,
                acfg,
                row_slice=tuple(args.rows) if args.rows else None,
                col_slice=tuple(args.cols) if args.cols else None,
                level=int(args.level),
                scroll=args.scroll,
                volume_id=args.volume_id,
                z_scale=args.z_scale,
                z_offset=args.z_offset,
                z_shape=args.z_shape,
                max_workers=int(args.max_workers),
                overwrite=bool(args.overwrite),
            )
            print(json.dumps(report, indent=2))
            return 0

        if args.cmd == "phase3d":
            if (args.crop_lo is None) != (args.crop_hi is None):
                raise VillaCompatError("--crop-lo and --crop-hi must be provided together", exit_code=EXIT_INPUT_ERROR)
            if args.init_mesh is not None and args.crop_hi is not None:
                raise VillaCompatError("--crop-hi cannot be used with --init-mesh", exit_code=EXIT_INPUT_ERROR)
            pcfg = PhaseFieldConfig(
                voxel_um=float(args.voxel_um),
                pde_stride=int(args.pde_stride) if args.pde_stride is not None else None,
                target_pde_um=float(args.target_pde_um),
                max_pde_voxels=int(args.max_pde_voxels),
                w_surface_pred=float(args.w_surface_pred),
                surface_pred_mode=str(args.surface_pred_mode),
                m0_override_um=float(args.m0_override_um) if args.m0_override_um is not None else None,
                adaptive_m0=not bool(args.no_adaptive_m0),
                use_curved_rays=not bool(args.no_curved_rays),
                max_iters=int(args.max_iters),
                min_layer_separation_um=float(args.min_sep_um),
                use_native=not bool(args.no_native),
            )
            pcfg.validate()
            _saved, _pfres, report = phase3d_on_zarr(
                args.ct,
                args.out,
                pcfg,
                init_mesh_path=args.init_mesh,
                crop_lo_xyz=tuple(int(v) for v in args.crop_lo) if args.crop_lo is not None else None,
                crop_hi_xyz=tuple(int(v) for v in args.crop_hi) if args.crop_hi is not None else None,
                row_slice=tuple(args.rows) if args.rows else None,
                col_slice=tuple(args.cols) if args.cols else None,
                dense_step_vox=float(args.dense_step_vox) if args.dense_step_vox is not None else None,
                n_plus=int(args.n_plus),
                n_minus=int(args.n_minus),
                n_wraps=int(args.n_wraps),
                grid_hw=(int(args.grid_hw[0]), int(args.grid_hw[1])),
                surface_pred_path_or_url=args.surface_pred,
                level=int(args.level),
                scroll=args.scroll,
                volume_id=args.volume_id,
                z_scale=args.z_scale,
                z_offset=args.z_offset,
                z_shape=args.z_shape,
                max_workers=int(args.max_workers),
                overwrite=bool(args.overwrite),
            )
            print(json.dumps(report, indent=2))
            return 0

        if args.cmd == "refine":
            rcfg = MultiscaleRefineConfig(
                coarse_level=int(args.coarse_level),
                fine_level=int(args.fine_level),
                coarse_voxel_um=float(args.coarse_voxel_um),
                fine_voxel_um=float(args.fine_voxel_um),
                upsample_factor=int(args.upsample_factor) if args.upsample_factor is not None else None,
                target_step_um=float(args.target_step_um) if args.target_step_um is not None else None,
                enable_dp_snap=not bool(args.no_dp_snap),
                reach_um=float(args.reach_um),
                ribbon_margin_um=float(args.ribbon_margin_um),
                enable_autofocus=not bool(args.no_autofocus),
                autofocus_delta_max_um=float(args.autofocus_delta_max_um),
                autofocus_delta_step_um=float(args.autofocus_delta_step_um),
                slab_half_um=float(args.slab_half_um),
                min_sep_um=None if args.no_min_sep else (float(args.min_sep_um) if args.min_sep_um is not None else None),
                fiber_frame_mode=str(args.fiber_frame_mode),
            )
            rcfg.validate()
            _saved, _rres, report = refine_on_zarr(
                args.mesh,
                args.ct,
                args.out,
                rcfg,
                row_slice=tuple(args.rows) if args.rows else None,
                col_slice=tuple(args.cols) if args.cols else None,
                scroll=args.scroll,
                volume_id=args.volume_id,
                z_scale=args.z_scale,
                z_offset=args.z_offset,
                z_shape=args.z_shape,
                max_workers=int(args.max_workers),
                use_native=not bool(args.no_native),
                overwrite=bool(args.overwrite),
            )
            print(json.dumps(report, indent=2))
            return 0

        if args.cmd == "atlas":
            at_cfg = AtlasConfig(
                voxel_um=float(args.voxel_um),
                generations=int(args.generations),
                generations_u=int(args.generations_u) if args.generations_u is not None else None,
                generations_v=int(args.generations_v) if args.generations_v is not None else None,
                step_um=float(args.step_um),
                step_vox=float(args.step_vox) if args.step_vox is not None else None,
                tile_size=int(args.tile_size),
                halo=int(args.halo),
                auto_branch=not bool(args.no_auto_branch),
                max_branches=int(args.max_branches),
                search_half_um=float(args.search_half_um),
                global_final_snap=not bool(args.no_global_final_snap),
                phase_lock=not bool(args.no_phase_lock),
                phase_lock_tol=float(args.phase_lock_tol),
                phase_lock_level=int(args.phase_lock_level) if args.phase_lock_level is not None else None,
                refine_l1=bool(args.refine_l1),
            )
            at_cfg.validate()
            _saved, _ares, report = atlas_on_zarr(
                args.ct,
                tuple(float(v) for v in args.seed),
                args.out,
                at_cfg,
                extra_seeds_xyz=[tuple(float(v) for v in s) for s in args.extra_seed] if args.extra_seed else None,
                level=int(args.level),
                scroll=args.scroll,
                volume_id=args.volume_id,
                z_scale=args.z_scale,
                z_offset=args.z_offset,
                z_shape=args.z_shape,
                max_workers=int(args.max_workers),
                refine_l1=bool(args.refine_l1),
                use_native=not bool(args.no_native),
                overwrite=bool(args.overwrite),
            )
            print(json.dumps(report, indent=2))
            return 0

        if args.cmd == "slab-phase":
            scfg = SlabPhaseConfig(
                voxel_um=float(args.voxel_um),
                min_wrap_pitch_um=float(args.min_wrap_pitch_um),
                nyquist_ratio=float(args.nyquist_ratio),
                target_pde_um=float(args.target_pde_um),
                pde_level=int(args.pde_level) if args.pde_level is not None else None,
                pde_stride=int(args.pde_stride) if args.pde_stride is not None else None,
                slab_overlap_frac=float(args.slab_overlap_frac),
                xy_overlap_frac=float(args.xy_overlap_frac),
                max_slab_voxels=int(args.max_slab_voxels),
                slab_z_voxels=int(args.slab_z_voxels) if args.slab_z_voxels is not None else None,
                adaptive_m0=not bool(args.no_adaptive_m0),
                max_iters=int(args.max_iters),
                tol=float(args.tol),
                use_native=not bool(args.no_native),
            )
            scfg.validate()
            _saved, _msres, report = slab_phase_on_zarr(
                args.ct,
                args.out,
                scfg,
                crop_lo_xyz=tuple(int(v) for v in args.crop_lo),
                crop_hi_xyz=tuple(int(v) for v in args.crop_hi),
                n_wraps=int(args.n_wraps),
                grid_hw=(int(args.grid_hw[0]), int(args.grid_hw[1])) if args.grid_hw is not None else None,
                level=int(args.level),
                voxel_um=float(args.voxel_um),
                min_layer_separation_um=float(args.min_sep_um),
                max_hop_um=float(args.max_hop_um),
                centerline_lock_um=float(args.centerline_lock_um),
                max_edge_factor=float(args.max_edge_factor),
                max_cache_mb=float(args.max_cache_mb),
                max_workers=int(args.max_workers),
                scroll=args.scroll,
                volume_id=args.volume_id,
                z_scale=args.z_scale,
                z_offset=args.z_offset,
                z_shape=args.z_shape,
                use_native=not bool(args.no_native),
                overwrite=bool(args.overwrite),
            )
            print(json.dumps(report, indent=2))
            return 0

        if args.cmd == "book-peel":
            scfg = SlabPhaseConfig(
                voxel_um=float(args.voxel_um),
                min_wrap_pitch_um=float(args.min_wrap_pitch_um),
                nyquist_ratio=float(args.nyquist_ratio),
                target_pde_um=float(args.target_pde_um),
                pde_level=int(args.pde_level) if args.pde_level is not None else None,
                pde_stride=int(args.pde_stride) if args.pde_stride is not None else None,
                slab_overlap_frac=float(args.slab_overlap_frac),
                xy_overlap_frac=float(args.xy_overlap_frac),
                max_slab_voxels=int(args.max_slab_voxels),
                slab_z_voxels=int(args.slab_z_voxels) if args.slab_z_voxels is not None else None,
                adaptive_m0=not bool(args.no_adaptive_m0),
                max_iters=int(args.max_iters),
                tol=float(args.tol),
                use_native=not bool(args.no_native),
            )
            scfg.validate()
            _saved, _bpres, report = book_peel_on_zarr(
                args.ct,
                args.out,
                seed_xyz=tuple(float(v) for v in args.seed) if args.seed is not None else None,
                base_mesh_path=args.base_mesh,
                wrap_offsets=tuple(int(v) for v in args.wrap_offsets),
                slab_cfg=scfg,
                row_slice=tuple(args.rows) if args.rows else None,
                col_slice=tuple(args.cols) if args.cols else None,
                dense_step_vox=float(args.dense_step_vox) if args.dense_step_vox is not None else None,
                level=int(args.level),
                voxel_um=float(args.voxel_um),
                min_layer_separation_um=float(args.min_sep_um),
                max_hop_um=float(args.max_hop_um),
                centerline_lock_um=float(args.centerline_lock_um),
                max_edge_factor=float(args.max_edge_factor),
                max_cache_mb=float(args.max_cache_mb),
                max_workers=int(args.max_workers),
                scroll=args.scroll,
                volume_id=args.volume_id,
                z_scale=args.z_scale,
                z_offset=args.z_offset,
                z_shape=args.z_shape,
                use_native=not bool(args.no_native),
                overwrite=bool(args.overwrite),
            )
            print(json.dumps(report, indent=2))
            return 0

        if args.cmd == "isosurface":
            icfg = IsoSurfaceConfig(
                voxel_um=float(args.voxel_um),
                step_u_um=float(args.step_u_um),
                step_v_um=float(args.step_v_um),
                min_contour_length_um=float(args.min_contour_length_um),
                spiral_chirality_mode=str(args.spiral_chirality_mode),
                enable_ct_ridge_lock=not bool(args.no_ct_ridge_lock),
                max_edge_factor=float(args.max_edge_factor),
                unsplit_max_voxels=int(args.max_slab_voxels),
                use_keyframe_streaming=args.use_keyframe_streaming,
                max_cache_mb=float(args.max_cache_mb),
                max_workers=int(args.max_workers),
                use_native=not bool(args.no_native),
            )
            icfg.validate()
            scfg = SlabPhaseConfig(
                voxel_um=float(args.voxel_um),
                min_wrap_pitch_um=float(args.min_wrap_pitch_um),
                nyquist_ratio=float(args.nyquist_ratio),
                target_pde_um=float(args.target_pde_um),
                pde_level=int(args.pde_level) if args.pde_level is not None else None,
                pde_stride=int(args.pde_stride) if args.pde_stride is not None else None,
                slab_overlap_frac=float(args.slab_overlap_frac),
                xy_overlap_frac=float(args.xy_overlap_frac),
                max_slab_voxels=int(args.max_slab_voxels),
                slab_z_voxels=int(args.slab_z_voxels) if args.slab_z_voxels is not None else None,
                adaptive_m0=bool(args.adaptive_m0),
                w_par=80.0,
                w_perp=1.0,
                w_iso=0.005,
                max_iters=int(args.max_iters),
                tol=float(args.tol),
                use_native=not bool(args.no_native),
            )
            scfg.validate()
            _saved, _ires, report = isosurface_on_zarr(
                args.ct,
                args.out,
                crop_lo_xyz=tuple(int(v) for v in args.crop_lo),
                crop_hi_xyz=tuple(int(v) for v in args.crop_hi),
                seed_xyz=tuple(float(v) for v in args.seed) if args.seed is not None else None,
                iso_cfg=icfg,
                slab_cfg=scfg,
                target_phase=float(args.target_phase) if args.target_phase is not None else None,
                level=int(args.level),
                voxel_um=float(args.voxel_um),
                max_edge_factor=float(args.max_edge_factor),
                max_cache_mb=float(args.max_cache_mb),
                max_workers=int(args.max_workers),
                scroll=args.scroll,
                volume_id=args.volume_id,
                z_scale=args.z_scale,
                z_offset=args.z_offset,
                z_shape=args.z_shape,
                use_native=not bool(args.no_native),
                overwrite=bool(args.overwrite),
            )
            print(json.dumps(report, indent=2))
            return 0

        if args.cmd == "multiscroll-iso":
            vox_um = float(args.voxel_um)
            step_u_um = float(args.step_u_um) if args.step_u_um is not None else max(149.8, 4.0 * vox_um)
            step_v_um = float(args.step_v_um) if args.step_v_um is not None else max(149.8, 4.0 * vox_um)
            icfg = IsoSurfaceConfig(
                voxel_um=vox_um,
                step_u_um=step_u_um,
                step_v_um=step_v_um,
                min_contour_length_um=float(args.min_contour_length_um),
                spiral_chirality_mode=str(args.spiral_chirality_mode),
                enable_ct_ridge_lock=not bool(args.no_ct_ridge_lock),
                ct_lock_reach_um=36.0,
                ct_lock_step_um=max(4.68, 0.5 * vox_um),
                min_wrap_separation_um=float(args.min_sep_um),
                max_edge_factor=float(args.max_edge_factor),
                prefer_unsplit_xy=True,
                unsplit_max_voxels=int(args.max_slab_voxels),
                max_cache_mb=float(args.max_cache_mb),
                max_workers=int(args.max_workers),
                use_native=not bool(args.no_native),
            )
            icfg.validate()
            target_pde = (
                float(args.target_pde_um)
                if args.target_pde_um is not None
                else min(37.45, float(args.nyquist_ratio) * float(args.min_wrap_pitch_um))
            )
            scfg = SlabPhaseConfig(
                voxel_um=vox_um,
                min_wrap_pitch_um=float(args.min_wrap_pitch_um),
                nyquist_ratio=float(args.nyquist_ratio),
                target_pde_um=target_pde,
                pde_level=int(args.pde_level) if args.pde_level is not None else None,
                pde_stride=int(args.pde_stride) if args.pde_stride is not None else None,
                slab_overlap_frac=float(args.slab_overlap_frac),
                xy_overlap_frac=float(args.xy_overlap_frac),
                max_slab_voxels=int(args.max_slab_voxels),
                slab_z_voxels=int(args.slab_z_voxels) if args.slab_z_voxels is not None else None,
                adaptive_m0=not bool(args.no_adaptive_m0),
                w_par=24.0,
                w_perp=1.0,
                w_iso=0.01,
                max_iters=int(args.max_iters),
                tol=float(args.tol),
                use_native=not bool(args.no_native),
            )
            scfg.validate()
            _saved, _sres, report = multiscroll_isosurface_on_zarr(
                args.ct,
                args.out,
                crop_lo_xyz=tuple(int(v) for v in args.crop_lo),
                crop_hi_xyz=tuple(int(v) for v in args.crop_hi),
                n_wraps=int(args.n_wraps),
                iso_cfg=icfg,
                slab_cfg=scfg,
                level=int(args.level),
                voxel_um=vox_um,
                max_edge_factor=float(args.max_edge_factor),
                max_cache_mb=float(args.max_cache_mb),
                max_workers=int(args.max_workers),
                scroll=args.scroll,
                volume_id=args.volume_id,
                z_scale=args.z_scale,
                z_offset=args.z_offset,
                z_shape=args.z_shape,
                use_native=not bool(args.no_native),
                overwrite=bool(args.overwrite),
            )
            print(json.dumps(report, indent=2))
            return 0

        if args.cmd == "whole-scroll":
            if (args.crop_lo is None) != (args.crop_hi is None):
                raise VillaCompatError("--crop-lo and --crop-hi must be provided together", exit_code=EXIT_INPUT_ERROR)
            s3_prefix = "s3://vesuvius-challenge-open-data/"
            ct_loc = args.ct
            sp_loc = None if args.ct_only else args.sp
            eff_vid = args.volume_id
            eff_vox = float(args.voxel_um)
            if ct_loc is None:
                if args.scroll not in SCROLL_CATALOG:
                    raise VillaCompatError(
                        "--ct is required unless --scroll is one of the 46 catalog scrolls (see list-scrolls)",
                        exit_code=EXIT_INPUT_ERROR,
                    )
                resolved = resolve_scroll_sources(args.scroll, volume_id=eff_vid, prefer_vcd3d=bool(args.prefer_vcd3d))
                ct_key = str(resolved["ct_zarr"])
                ct_loc = ct_key if "://" in ct_key else f"{s3_prefix}{ct_key}"
                if sp_loc is None and not args.ct_only and resolved.get("surface_m7_zarr"):
                    sp_key = str(resolved["surface_m7_zarr"])
                    sp_loc = sp_key if "://" in sp_key else f"{s3_prefix}{sp_key}"
                eff_vid = eff_vid or str(resolved["volume_id"])
                eff_vox = float(resolved["voxel_um"]) * float(1 << max(0, int(args.level)))
            wcfg = WholeScrollConfig(
                voxel_um=eff_vox,
                work_voxel_um=float(args.work_voxel_um),
                min_wrap_pitch_um=float(args.min_wrap_pitch_um),
                n_radial_belts=int(args.n_radial_belts),
                n_angles=int(args.n_angles),
                max_crests_per_ray=int(args.max_crests_per_ray),
                ct_only_mode=bool(args.ct_only),
                mc_recounts=int(args.mc_recounts),
                z_ray_stride=int(args.z_ray_stride) if args.z_ray_stride is not None else None,
                step_u_um=float(args.step_u_um),
                step_v_um=float(args.step_v_um),
                arap_iters=int(args.arap_iters),
                slab_z_voxels=int(args.slab_z_voxels),
                slab_overlap_frac=float(args.slab_overlap_frac),
                max_cache_mb=float(args.max_cache_mb),
                max_workers=int(args.max_workers),
                engine=("global_k12" if bool(args.global_k12) else "auto"),
                subdivide_z=not bool(args.no_subdivide_z),
                band_r=int(args.band_r) if args.band_r is not None else None,
                min_cert=float(args.min_cert),
                enforce_non_reserved=bool(args.enforce_non_reserved),
                use_native=not bool(args.no_native),
            )
            wcfg.validate()
            _saved, _wres, report = whole_scroll_on_zarr(
                ct_loc,
                args.out,
                wcfg,
                sp_path_or_url=sp_loc,
                scroll=str(args.scroll),
                volume_id=eff_vid,
                crop_lo_xyz=tuple(int(v) for v in args.crop_lo) if args.crop_lo is not None else None,
                crop_hi_xyz=tuple(int(v) for v in args.crop_hi) if args.crop_hi is not None else None,
                umbilicus_xyz=tuple(float(v) for v in args.umbilicus) if args.umbilicus is not None else None,
                level=int(args.level),
                purpose=str(args.purpose),
                z_scale=args.z_scale,
                z_offset=args.z_offset,
                z_shape=args.z_shape,
                dec23_out_dir=args.dec23_out,
                dec23_volume_id=args.dec23_volume_id,
                overwrite=bool(args.overwrite),
            )
            print(json.dumps(report, indent=2))
            return 0

        if args.cmd == "refine-external":
            ecfg = ExternalRefineConfig(
                voxel_um=float(args.voxel_um),
                corridor_max_frac=float(args.corridor_max_frac),
                recto_snap_max_shift_um=float(args.recto_snap_max_shift_um),
                min_collision_gap_um=float(args.min_collision_gap_um),
                enable_halo_deghost=not bool(args.no_halo_deghost),
                enable_collision_elimination=not bool(args.no_collision_elimination),
                enable_arap=not bool(args.no_arap),
                arap_iters=int(args.arap_iters),
                max_cache_mb=float(args.max_cache_mb),
                max_workers=int(args.max_workers),
                enforce_non_reserved=bool(args.enforce_non_reserved),
                use_native=not bool(args.no_native),
            )
            ecfg.validate()
            _saved, _eres, report = refine_external_on_zarr(
                args.mesh,
                args.ct,
                args.out,
                ecfg,
                sp_path_or_url=args.sp,
                neighbor_paths=tuple(args.neighbor) if args.neighbor else None,
                level=int(args.level),
                scroll=args.scroll,
                volume_id=args.volume_id,
                purpose=str(args.purpose),
                z_scale=args.z_scale,
                z_offset=args.z_offset,
                z_shape=args.z_shape,
                overwrite=bool(args.overwrite),
            )
            print(json.dumps(report, indent=2))
            return 0

        if args.cmd == "list-scrolls":
            has_las: bool | None = None
            if args.has_lasagna == "yes":
                has_las = True
            elif args.has_lasagna == "no":
                has_las = False
            entries = list_catalog_scrolls(
                mode=args.mode,
                has_lasagna=has_las,
                eligible_only=bool(args.eligible_only),
            )
            summary = catalog_summary()
            if args.format == "table":
                if args.summary_only:
                    print(
                        f"total={summary['total']} m7={summary['surface_m7_total']} "
                        f"las1={summary['surface_m7_las1']} las0={summary['surface_m7_las0']} "
                        f"ct_only={summary['ct_only']} eligible={summary['eligible_grand_prize']}"
                    )
                else:
                    print(f"{'SCROLL':<16} {'MODE':<11} {'LAS':<4} {'GP':<4} {'VOX_UM':<7} {'PRIMARY_VOL'}")
                    for e in entries:
                        print(
                            f"{e.scroll:<16} {e.mode:<11} {int(e.has_lasagna):<4} "
                            f"{int(e.eligible_grand_prize):<4} {e.voxel_um:<7.3f} {e.primary_volume_id}"
                        )
            else:
                payload: dict[str, object] = {
                    "version": RECTO_SNAP_VERSION,
                    "summary": summary,
                    "count": len(entries),
                }
                if not args.summary_only:
                    rows = []
                    for e in entries:
                        d = dataclasses.asdict(e)
                        d["volume_ids"] = list(e.volume_ids)
                        rows.append(d)
                    payload["scrolls"] = rows
                print(json.dumps(payload, indent=2))
            return 0

        if args.cmd == "render-strip":
            # Enforce fail-closed Grand Prize ink gate BEFORE touching CT or ink volumes.
            if args.ink is not None:
                _enforce_ink_compliance_gate(args.scroll, args.volume_id)
            ct_src = _load_volume_or_zarr(args.ct)
            ink_src = _load_volume_or_zarr(args.ink) if args.ink is not None else None
            res = render_tifxyz_ct_strip(
                args.mesh,
                ct_src,
                level=int(args.level),
                scale_factor=float(args.scale_factor),
                slab_offsets_vox=tuple(float(v) for v in args.slab_offsets),
                ink_source=ink_src,
                scroll=args.scroll,
                volume_id=args.volume_id,
                max_workers=int(args.max_workers),
                out_png=args.out,
            )
            summary = {
                k: v
                for k, v in res.items()
                if k not in ("image", "ct_strip", "valid_mask", "ink_strip")
            }
            print(json.dumps(summary, indent=2))
            return 0

        if args.cmd == "export-pcl":
            umb_in: str | list[list[float]] = (
                [[float(v) for v in args.umbilicus_xyz]]
                if args.umbilicus_xyz is not None
                else str(args.umbilicus)
            )
            info = export_pcl_from_windings_dir(
                args.windings,
                umb_in,
                sense=int(args.sense),
                out_path=args.out,
                tool=str(args.tool),
                min_cert=float(args.min_cert),
                z_step=int(args.z_step),
                n_rays=int(args.n_rays),
                merge_tol_vox=float(args.merge_tol_vox),
                max_step_dist_vox=float(args.max_step_dist_vox),
            )
            print(json.dumps(info, indent=2))
            return 0
    except VillaCompatError as err:
        print(f"recto-snap: {err}", file=sys.stderr)
        return int(err.exit_code)
    except (ReservedRegionError, FileExistsError, FileNotFoundError, PermissionError) as err:
        print(f"recto-snap: {err}", file=sys.stderr)
        return EXIT_INPUT_ERROR
    except ValueError as err:
        print(f"recto-snap: {err}", file=sys.stderr)
        return EXIT_INPUT_ERROR

    return 2


if __name__ == "__main__":
    raise SystemExit(main())
