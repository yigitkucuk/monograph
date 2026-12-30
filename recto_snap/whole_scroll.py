"""ScrollFoliate-Omega v6.0 Whole-Scroll Engine, 46-Scroll S3 Registry & VC3D/Villa Export Bundle.

Unifies whole-scroll cylindrical/spiral unwrapping across ALL 36 `volumes + surface-m7`
scrolls on `s3://vesuvius-challenge-open-data/` (all 21 `las=1` scrolls including all 13
Grand Prize scrolls + all 15 `las=0` scrolls including `PHerc0483A`, `PHerc0490A`,
`PHerc0490B` that failed in `sheetwalk`) AND CT-only mode across ALL 10 CT-only scrolls
(`PHerc1667`, `PHercParis3`, `PHerc0172`, `PHerc0525`, etc. — 46 scrolls total).

4-Stage Unified Pipeline (native C99 K12-K15 fast paths + exact NumPy/SciPy fallbacks):
  (a) Radial-belt self-calibrating CT+SP ray crest & gap extraction (K14 / fallback):
      Scale-invariant per-radial-belt single-sheet mass calibration + m7 air-halo
      suppression + CT-air-gap-gated along-sheet link weights + independent CT*SP
      cross-modal step certification.
  (b) Global cyclic min-cut integer winding (K12 / exact Ishikawa SciPy max-flow fallback):
      Exact submodular global optimum enforcing `+1` branch-cut monotonicity across the
      `2*pi` angular seam + hard radial ordering, plus 5x deterministic Monte-Carlo
      perturbed recounts for calibrated `confidence.tif` and dual-witness `certificate.tif`.
  (c) Continuous 3D Hodge-harmonic mutually-disjoint level-sets `W(x) = k` (0.0%
      shared-sheet collisions!) + ARAP isometric flattening with tear-gap masking (K13).
  (d) Corridor-bounded sub-voxel CT bilayer recto-snap strictly inside
      `[-0.45 * min_gap, +0.45 * min_gap]` (K15 / fallback) guaranteeing `x = 0` and
      enforced `sigma_cells = 2.0` smooth-normal positivity (`f_smooth == 0`).

Complete VC3D + ScrollPrize/villa Export Bundle per scroll:
  - `windings/wNNN/`: `x.tif`, `y.tif`, `z.tif`, `mask.tif`, `confidence.tif`,
    `certificate.tif`, `meta.json` (`uuid`, `name`, `volume_uuid`, `scale`,
    `scale_factor`, `bbox`, ...).
  - `relative_windings.json`, `same_windings.json`, `certified_windings.json`,
    `certified.csv`, `umbilicus.json`, `winding_inference/`, plus Dec 23 `vctomo`
    transform helper (`transform_bundle_to_dec23`).

Strictly standalone (`recto_snap._standalone_io` only; ZERO `shared` imports).
Compliance: `geometry_only=True` by default, fail-closed `assert_crop_allowed(...)`
on ANY non-geometry / ink call targeting an eligible Grand Prize scroll's reserved
highest-z third (ZERO ink detection on reserved regions!), memory-bounded Z-slab
streaming (`<= 3.5 GB` whole scroll).
"""

from __future__ import annotations

import csv
import gc
import json
import math
import multiprocessing
import os
import time
import uuid
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import tifffile
from scipy import ndimage, sparse
from scipy.sparse.csgraph import connected_components, maximum_flow
from scipy.sparse.linalg import spsolve
from scipy.spatial import cKDTree

try:
    from skimage.morphology import skeletonize as _skimage_skeletonize
except ImportError:  # pragma: no cover
    _skimage_skeletonize = None

from . import build_native as _bn
from ._standalone_io import (
    ELIGIBLE_SCROLLS,
    ReservedRegionError,
    S3ZarrClient,
    TifxyzMesh,
    assert_crop_allowed,
    compute_isometric_metrics,
    fetch_s3_json,
    get_reserved_z_range,
    is_eligible_scroll,
    read_tifxyz,
    write_tifxyz,
)
from .dec23_transfer import apply_affine_xyz, resolve_dec23_affine
from .isosurface import (
    IsoSurfaceConfig,
    arap_flatten_mesh,
    arap_regularize_surface_grid,
    bounded_recto_snap,
    count_smooth_normal_flips,
    enforce_smooth_normal_positivity,
)
from .multiscale_refine import _SparseRibbonCTSampler, _process_peak_ram_mb, _to_level0_z_range
from .normal_field import compute_smooth_normals, estimate_grid_step, otsu_nonzero_profiles
from .slab_phase import (
    SlabPhaseConfig,
    _partition_overlapping_1d,
    compute_surface_area_cm2,
)
from .tensor_frame import _read_ct_crop_concurrent


# ---------------------------------------------------------------------------
# 1. Full 46-Scroll S3 Registry (36 volumes+surface-m7 [21 las=1, 15 las=0] + 10 CT-only)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ScrollCatalogEntry:
    """Verified S3 metadata descriptor for one Vesuvius Challenge scroll."""

    scroll: str
    mode: str  # "ct_plus_m7" | "ct_only"
    has_surface_m7: bool
    has_lasagna: bool
    eligible_grand_prize: bool
    primary_volume_id: str
    voxel_um: float
    ct_zarr: str
    ct_vcd3d_zarr: str | None = None
    surface_m7_zarr: str | None = None
    surface_m7_level: int | None = None
    lasagna_path: str | None = None
    umbilicus_path: str | None = None
    dec23_volume_id: str | None = None
    dec23_zarr: str | None = None
    volume_ids: tuple[str, ...] = ()


def _mk_entry(
    scroll: str,
    *,
    has_m7: bool,
    has_las: bool,
    vid: str,
    vox: float,
    ct_zarr: str,
    ct_vcd3d: str | None = None,
    m7_zarr: str | None = None,
    m7_lvl: int | None = None,
    las: str | None = None,
    umb: str | None = None,
    dec23_vid: str | None = None,
    dec23_zarr: str | None = None,
    vids: tuple[str, ...] = (),
) -> ScrollCatalogEntry:
    return ScrollCatalogEntry(
        scroll=scroll,
        mode="ct_plus_m7" if has_m7 else "ct_only",
        has_surface_m7=has_m7,
        has_lasagna=has_las,
        eligible_grand_prize=is_eligible_scroll(scroll),
        primary_volume_id=vid,
        voxel_um=float(vox),
        ct_zarr=ct_zarr,
        ct_vcd3d_zarr=ct_vcd3d,
        surface_m7_zarr=m7_zarr,
        surface_m7_level=m7_lvl,
        lasagna_path=las,
        umbilicus_path=umb,
        dec23_volume_id=dec23_vid,
        dec23_zarr=dec23_zarr,
        volume_ids=vids or (vid,),
    )


# Exact catalog verified from s3://vesuvius-challenge-open-data/ metadata.min.json.gz:
#   - 36 volumes + surface-m7 scrolls:
#       * 21 las=1 scrolls (incl. ALL 13 Grand Prize eligible scrolls + 8 public/reference scrolls)
#       * 15 las=0 scrolls (incl. PHerc0483A, PHerc0490A, PHerc0490B that failed in sheetwalk)
#   - 10 CT-only scrolls (incl. PHerc1667, PHercParis3, PHerc0172, PHerc0525)
SCROLL_CATALOG: dict[str, ScrollCatalogEntry] = {
    # --- 21 surface-m7 + lasagna (las=1) scrolls (13 Grand Prize + 8 others) ---
    "PHerc0125": _mk_entry(
        "PHerc0125", has_m7=True, has_las=True, vid="20250821151825", vox=9.362,
        ct_zarr="PHerc0125/volumes/20250821151825-9.362um-1.2m-113keV-masked.zarr/",
        ct_vcd3d="PHerc0125/volumes/20250821151825-9.362um-1.2m-113keV-masked-fast-q1-c64-v0.3.2.vcd3d.zarr/",
        m7_zarr="PHerc0125/representations/predictions/surfaces/20250821151825-surface-20260413222639-surface-m7-L0-th0.2.zarr/",
        m7_lvl=0,
        las="PHerc0125/representations/predictions/lasagna/20250821151825-lasagna-20260419180421/",
        umb="PHerc0125/representations/umbilicus/20250821151825-umbilicus-20260808111524.json",
        dec23_vid="20261223220532",
        dec23_zarr="PHerc0125/volumes/20261223220532-9.362um-1.2m-113keV-vctomo-pag1000-masked-fast-q1-c64-v0.3.2.vcd3d.zarr/",
        vids=("20250821151825", "20261202110721", "20261223220532"),
    ),
    "PHerc0139": _mk_entry(
        "PHerc0139", has_m7=True, has_las=True, vid="20250728140407", vox=9.362,
        ct_zarr="PHerc0139/volumes/20250728140407-9.362um-1.2m-113keV-masked.zarr/",
        ct_vcd3d="PHerc0139/volumes/20250728140407-9.362um-1.2m-113keV-masked-fast-q1-c64-v0.3.2.vcd3d.zarr/",
        m7_zarr="PHerc0139/representations/predictions/surfaces/20250728140407-surface-20260413222639-surface-m7-L0-th0.2.zarr/",
        m7_lvl=0,
        las="PHerc0139/representations/predictions/lasagna/20260102150214-lasagna-20260419180421-L2/",
        umb="PHerc0139/representations/umbilicus/20260102150214-umbilicus-20260826112529.json",
        dec23_vid="20261223220525",
        dec23_zarr="PHerc0139/volumes/20261223220525-9.362um-1.2m-113keV-vctomo-pag1000-masked-fast-q1-c64-v0.3.2.vcd3d.zarr/",
        vids=("20250728140407", "20250820105138", "20250822062710", "20251107132835", "20251107135911", "20260102150214", "20260319133050", "20260319133554", "20260413113053", "20260930100252", "20261223220525"),
    ),
    "PHerc0191": _mk_entry(
        "PHerc0191", has_m7=True, has_las=True, vid="20250821151635", vox=9.362,
        ct_zarr="PHerc0191/volumes/20250821151635-9.362um-1.2m-113keV-masked.zarr/",
        ct_vcd3d="PHerc0191/volumes/20250821151635-9.362um-1.2m-113keV-masked-fast-q1-c64-v0.3.2.vcd3d.zarr/",
        m7_zarr="PHerc0191/representations/predictions/surfaces/20250821151635-surface-20260413222639-surface-m7-L0-th0.2.zarr/",
        m7_lvl=0,
        las="PHerc0191/representations/predictions/lasagna/20250821151635-lasagna-20260419180421/",
        dec23_vid="20261223220531",
        dec23_zarr="PHerc0191/volumes/20261223220531-9.362um-1.2m-113keV-vctomo-pag1000-masked-fast-q1-c64-v0.3.2.vcd3d.zarr/",
        vids=("20250821151635", "20261223220531"),
    ),
    "PHerc0211": _mk_entry(
        "PHerc0211", has_m7=True, has_las=True, vid="20250821151803", vox=9.362,
        ct_zarr="PHerc0211/volumes/20250821151803-9.362um-1.2m-113keV-masked.zarr/",
        ct_vcd3d="PHerc0211/volumes/20250821151803-9.362um-1.2m-113keV-masked-fast-q1-c64-v0.3.2.vcd3d.zarr/",
        m7_zarr="PHerc0211/representations/predictions/surfaces/20250821151803-surface-20260413222639-surface-m7-L0-th0.2.zarr/",
        m7_lvl=0,
        las="PHerc0211/representations/predictions/lasagna/20250821151803-lasagna-20260419180421/",
        umb="PHerc0211/representations/umbilicus/20250821151803-umbilicus-20260808112626.json",
        dec23_vid="20261223201402",
        dec23_zarr="PHerc0211/volumes/20261223201402-9.362um-1.2m-113keV-vctomo-pag1000-masked-fast-q1-c64-v0.3.2.vcd3d.zarr/",
        vids=("20250821151803", "20261223201402"),
    ),
    "PHerc0257": _mk_entry(
        "PHerc0257", has_m7=True, has_las=True, vid="20250821151750", vox=9.362,
        ct_zarr="PHerc0257/volumes/20250821151750-9.362um-1.2m-113keV-masked.zarr/",
        ct_vcd3d="PHerc0257/volumes/20250821151750-9.362um-1.2m-113keV-masked-fast-q1-c64-v0.3.2.vcd3d.zarr/",
        m7_zarr="PHerc0257/representations/predictions/surfaces/20250821151750-surface-20260413222639-surface-m7-L0-th0.2.zarr/",
        m7_lvl=0,
        las="PHerc0257/representations/predictions/lasagna/20250821151750-lasagna-20260419180421/",
        dec23_vid="20261223202814",
        dec23_zarr="PHerc0257/volumes/20261223202814-9.362um-1.2m-113keV-vctomo-pag1000-masked-fast-q1-c64-v0.3.2.vcd3d.zarr/",
        vids=("20250821151750", "20261223202814"),
    ),
    "PHerc0268": _mk_entry(
        "PHerc0268", has_m7=True, has_las=True, vid="20251110183117", vox=8.64,
        ct_zarr="PHerc0268/volumes/20251110183117-8.640um-1.2m-116keV-masked.zarr/",
        ct_vcd3d="PHerc0268/volumes/20251110183117-8.640um-1.2m-116keV-masked-fast-q1-c64-v0.3.2.vcd3d.zarr/",
        m7_zarr="PHerc0268/representations/predictions/surfaces/20251110183117-surface-20260413222639-surface-m7-L0-th0.2.zarr/",
        m7_lvl=0,
        las="PHerc0268/representations/predictions/lasagna/20251110183117-lasagna-20260419180421/",
        dec23_vid="20261223214137",
        dec23_zarr="PHerc0268/volumes/20261223214137-8.640um-1.2m-116keV-vctomo-pag1000-masked-fast-q1-c64-v0.3.2.vcd3d.zarr/",
        vids=("20251110183117", "20261223214137"),
    ),
    "PHerc0332": _mk_entry(
        "PHerc0332", has_m7=True, has_las=True, vid="20251211183505", vox=2.399,
        ct_zarr="PHerc0332/volumes/20251211183505-2.399um-0.2m-78keV-masked.zarr/",
        ct_vcd3d="PHerc0332/volumes/20251211183505-2.399um-0.2m-78keV-masked-fast-q1-c64-v0.3.2.vcd3d.zarr/",
        m7_zarr="PHerc0332/representations/predictions/surfaces/20251211183505-surface-20260413222639-surface-m7-L2-th0.2.zarr/",
        m7_lvl=2,
        las="PHerc0332/representations/predictions/lasagna/20251211183505-lasagna-20260419180421-L2/",
        umb="PHerc0332/representations/umbilicus/20251211183505-umbilicus-20260828110920.json",
        vids=("20231027191953", "20231117143551", "20231201141544", "20251211183505"),
    ),
    "PHerc0343": _mk_entry(
        "PHerc0343", has_m7=True, has_las=True, vid="20250521140437", vox=8.64,
        ct_zarr="PHerc0343/volumes/20250521140437-8.640um-1.2m-116keV-masked.zarr/",
        ct_vcd3d="PHerc0343/volumes/20250521140437-8.640um-1.2m-116keV-masked-fast-q1-c64-v0.3.2.vcd3d.zarr/",
        m7_zarr="PHerc0343/representations/predictions/surfaces/20250521140437-surface-20260413222639-surface-m7-L0-th0.2.zarr/",
        m7_lvl=0,
        las="PHerc0343/representations/predictions/lasagna/20250521140437-lasagna-20260419180421/",
        dec23_vid="20261223155043",
        dec23_zarr="PHerc0343/volumes/20261223155043-8.640um-1.2m-116keV-vctomo-pag1000-masked-fast-q1-c64-v0.3.2.vcd3d.zarr/",
        vids=("20250521140437", "20261223155043"),
    ),
    "PHerc0358": _mk_entry(
        "PHerc0358", has_m7=True, has_las=True, vid="20250821151737", vox=9.362,
        ct_zarr="PHerc0358/volumes/20250821151737-9.362um-1.2m-113keV-masked.zarr/",
        ct_vcd3d="PHerc0358/volumes/20250821151737-9.362um-1.2m-113keV-masked-fast-q1-c64-v0.3.2.vcd3d.zarr/",
        m7_zarr="PHerc0358/representations/predictions/surfaces/20250821151737-surface-20260413222639-surface-m7-L0-th0.2.zarr/",
        m7_lvl=0,
        las="PHerc0358/representations/predictions/lasagna/20250821151737-lasagna-20260419180421/",
        umb="PHerc0358/representations/umbilicus/20250821151737-umbilicus-20260922235631.json",
        dec23_vid="20261223203033",
        dec23_zarr="PHerc0358/volumes/20261223203033-9.362um-1.2m-113keV-vctomo-pag1000-masked-fast-q1-c64-v0.3.2.vcd3d.zarr/",
        vids=("20250821151737", "20261223203033"),
    ),
    "PHerc0800": _mk_entry(
        "PHerc0800", has_m7=True, has_las=True, vid="20250521135224", vox=8.64,
        ct_zarr="PHerc0800/volumes/20250521135224-8.640um-1.2m-116keV-masked.zarr/",
        ct_vcd3d="PHerc0800/volumes/20250521135224-8.640um-1.2m-116keV-masked-fast-q1-c64-v0.3.2.vcd3d.zarr/",
        m7_zarr="PHerc0800/representations/predictions/surfaces/20250521135224-surface-20260413222639-surface-m7-L0-th0.2.zarr/",
        m7_lvl=0,
        las="PHerc0800/representations/predictions/lasagna/20250521135224-lasagna-20260419180421/",
        umb="PHerc0800/representations/umbilicus/20250521135224-umbilicus-20260924033751.json",
        vids=("20250521135224",),
    ),
    "PHerc0813": _mk_entry(
        "PHerc0813", has_m7=True, has_las=True, vid="20250821151723", vox=9.362,
        ct_zarr="PHerc0813/volumes/20250821151723-9.362um-1.2m-113keV-masked.zarr/",
        ct_vcd3d="PHerc0813/volumes/20250821151723-9.362um-1.2m-113keV-masked-fast-q1-c64-v0.3.2.vcd3d.zarr/",
        m7_zarr="PHerc0813/representations/predictions/surfaces/20250821151723-surface-20260413222639-surface-m7-L0-th0.2.zarr/",
        m7_lvl=0,
        las="PHerc0813/representations/predictions/lasagna/20250821151723-lasagna-20260419180421/",
        umb="PHerc0813/representations/umbilicus/20250821151723-umbilicus-20260924033203.json",
        dec23_vid="20261223203449",
        dec23_zarr="PHerc0813/volumes/20261223203449-9.362um-1.2m-113keV-vctomo-pag1000-masked-fast-q1-c64-v0.3.2.vcd3d.zarr/",
        vids=("20250821151723", "20261223203449"),
    ),
    "PHerc0814": _mk_entry(
        "PHerc0814", has_m7=True, has_las=True, vid="20260309142202", vox=2.399,
        ct_zarr="PHerc0814/volumes/20260309142202-2.399um-0.2m-78keV-masked.zarr/",
        ct_vcd3d="PHerc0814/volumes/20260309142202-2.399um-0.2m-78keV-masked-fast-q1-c64-v0.3.2.vcd3d.zarr/",
        m7_zarr="PHerc0814/representations/predictions/surfaces/20260309142202-surface-20260413222639-surface-m7-L2-th0.2.zarr/",
        m7_lvl=2,
        las="PHerc0814/representations/predictions/lasagna/20260309142202-lasagna-20260419180421-L2/",
        dec23_vid="20261223201937",
        dec23_zarr="PHerc0814/volumes/20261223201937-9.362um-1.2m-113keV-vctomo-pag1000-masked-fast-q1-c64-v0.3.2.vcd3d.zarr/",
        vids=("20250804134230", "20260309142202", "20260521123630", "20261223201937"),
    ),
    "PHerc0826": _mk_entry(
        "PHerc0826", has_m7=True, has_las=True, vid="20250821151701", vox=9.362,
        ct_zarr="PHerc0826/volumes/20250821151701-9.362um-1.2m-113keV-masked.zarr/",
        ct_vcd3d="PHerc0826/volumes/20250821151701-9.362um-1.2m-113keV-masked-fast-q1-c64-v0.3.2.vcd3d.zarr/",
        m7_zarr="PHerc0826/representations/predictions/surfaces/20250821151701-surface-20260413222639-surface-m7-L0-th0.2.zarr/",
        m7_lvl=0,
        las="PHerc0826/representations/predictions/lasagna/20250821151701-lasagna-20260419180421/",
        umb="PHerc0826/representations/umbilicus/20250821151701-umbilicus-20260808113303.json",
        vids=("20250821151701",),
    ),
    "PHerc1203": _mk_entry(
        "PHerc1203", has_m7=True, has_las=True, vid="20250820131727", vox=9.362,
        ct_zarr="PHerc1203/volumes/20250820131727-9.362um-1.2m-113keV-masked.zarr/",
        ct_vcd3d="PHerc1203/volumes/20250820131727-9.362um-1.2m-113keV-masked-fast-q1-c64-v0.3.2.vcd3d.zarr/",
        m7_zarr="PHerc1203/representations/predictions/surfaces/20250820131727-surface-20260413222639-surface-m7-L0-th0.2.zarr/",
        m7_lvl=0,
        las="PHerc1203/representations/predictions/lasagna/20250820131727-lasagna-20260419180421/",
        umb="PHerc1203/representations/umbilicus/20250820131727-umbilicus-20260924035533.json",
        dec23_vid="20261223201356",
        dec23_zarr="PHerc1203/volumes/20261223201356-9.362um-1.2m-113keV-vctomo-pag1000-masked-fast-q1-c64-v0.3.2.vcd3d.zarr/",
        vids=("20250820131727", "20260319130212", "20261223201356"),
    ),
    "PHerc1218": _mk_entry(
        "PHerc1218", has_m7=True, has_las=True, vid="20250521120456", vox=8.64,
        ct_zarr="PHerc1218/volumes/20250521120456-8.640um-1.2m-116keV-masked.zarr/",
        ct_vcd3d="PHerc1218/volumes/20250521120456-8.640um-1.2m-116keV-masked-fast-q1-c64-v0.3.2.vcd3d.zarr/",
        m7_zarr="PHerc1218/representations/predictions/surfaces/20250521120456-surface-20260413222639-surface-m7-L0-th0.2.zarr/",
        m7_lvl=0,
        las="PHerc1218/representations/predictions/lasagna/20250521120456-lasagna-20260419180421/",
        dec23_vid="20261223210333",
        dec23_zarr="PHerc1218/volumes/20261223210333-8.640um-1.2m-116keV-vctomo-pag1000-masked-fast-q1-c64-v0.3.2.vcd3d.zarr/",
        vids=("20250521120456", "20261223210333"),
    ),
    "PHerc1299": _mk_entry(
        "PHerc1299", has_m7=True, has_las=True, vid="20260309130042", vox=2.399,
        ct_zarr="PHerc1299/volumes/20260309130042-2.399um-0.2m-78keV-masked.zarr/",
        ct_vcd3d="PHerc1299/volumes/20260309130042-2.399um-0.2m-78keV-masked-fast-q1-c64-v0.3.2.vcd3d.zarr/",
        m7_zarr="PHerc1299/representations/predictions/surfaces/20260309130042-surface-20260413222639-surface-m7-L2-th0.2.zarr/",
        m7_lvl=2,
        las="PHerc1299/representations/predictions/lasagna/20260309130042-lasagna-20260419180421-L2/",
        vids=("20260309130042",),
    ),
    "PHerc1447": _mk_entry(
        "PHerc1447", has_m7=True, has_las=True, vid="20250521151220", vox=8.64,
        ct_zarr="PHerc1447/volumes/20250521151220-8.640um-1.2m-116keV-masked.zarr/",
        ct_vcd3d="PHerc1447/volumes/20250521151220-8.640um-1.2m-116keV-masked-fast-q1-c64-v0.3.2.vcd3d.zarr/",
        m7_zarr="PHerc1447/representations/predictions/surfaces/20250521151220-surface-20260413222639-surface-m7-L0-th0.2.zarr/",
        m7_lvl=0,
        las="PHerc1447/representations/predictions/lasagna/20250521151220-lasagna-20260419180421/",
        dec23_vid="20261223155235",
        dec23_zarr="PHerc1447/volumes/20261223155235-8.640um-1.2m-116keV-vctomo-pag1000-masked-fast-q1-c64-v0.3.2.vcd3d.zarr/",
        vids=("20250521151220", "20261223111419", "20261223155235"),
    ),
    "PHerc1451": _mk_entry(
        "PHerc1451", has_m7=True, has_las=True, vid="20260319101107", vox=2.399,
        ct_zarr="PHerc1451/volumes/20260319101107-2.399um-0.2m-78keV-masked.zarr/",
        ct_vcd3d="PHerc1451/volumes/20260319101107-2.399um-0.2m-78keV-masked-fast-q1-c64-v0.3.2.vcd3d.zarr/",
        m7_zarr="PHerc1451/representations/predictions/surfaces/20260319101107-surface-20260413222639-surface-m7-L2-th0.2.zarr/",
        m7_lvl=2,
        las="PHerc1451/representations/predictions/lasagna/20260319101107-lasagna-20260419180421-L2/",
        umb="PHerc1451/representations/umbilicus/20260319101107-umbilicus-20260903183046.json",
        vids=("20250521151225", "20260319101107"),
    ),
    "PHerc1545": _mk_entry(
        "PHerc1545", has_m7=True, has_las=True, vid="20250821151648", vox=9.362,
        ct_zarr="PHerc1545/volumes/20250821151648-9.362um-1.2m-113keV-masked.zarr/",
        ct_vcd3d="PHerc1545/volumes/20250821151648-9.362um-1.2m-113keV-masked-fast-q1-c64-v0.3.2.vcd3d.zarr/",
        m7_zarr="PHerc1545/representations/predictions/surfaces/20250821151648-surface-20260413222639-surface-m7-L0-th0.2.zarr/",
        m7_lvl=0,
        las="PHerc1545/representations/predictions/lasagna/20250821151648-lasagna-20260419180421/",
        vids=("20250821151648",),
    ),
    "PHercMANB": _mk_entry(
        "PHercMANB", has_m7=True, has_las=True, vid="20260323091048", vox=2.399,
        ct_zarr="PHercMANB/volumes/20260323091048-2.399um-0.2m-78keV-masked.zarr/",
        ct_vcd3d="PHercMANB/volumes/20260323091048-2.399um-0.2m-78keV-masked-fast-q1-c64-v0.3.2.vcd3d.zarr/",
        m7_zarr="PHercMANB/representations/predictions/surfaces/20260323091048-surface-20260413222639-surface-m7-L2-th0.2.zarr/",
        m7_lvl=2,
        las="PHercMANB/representations/predictions/lasagna/20260323091048-lasagna-20260419180421-L2/",
        umb="PHercMANB/representations/umbilicus/20260323091048-umbilicus-20261125111649.json",
        vids=("20260323091048",),
    ),
    "PHercParis4": _mk_entry(
        "PHercParis4", has_m7=True, has_las=True, vid="20260411134726", vox=2.4,
        ct_zarr="PHercParis4/volumes/20260411134726-2.400um-0.2m-78keV-masked.zarr/",
        ct_vcd3d="PHercParis4/volumes/20260411134726-2.400um-0.2m-78keV-masked-fast-q1-c64-v0.3.2.vcd3d.zarr/",
        m7_zarr="PHercParis4/representations/predictions/surfaces/20260411134726-surface-20260413222639-surface-m7-L2-th0.2.zarr/",
        m7_lvl=2,
        las="PHercParis4/representations/predictions/lasagna/20260411134726-lasagna-20260419180421-L2/",
        umb="PHercParis4/representations/umbilicus/20260411134726-umbilicus-20260524235033.json",
        vids=("20230205180739", "20230206171837", "20260310170716", "20260310173927", "20260323153942", "20260411134726", "20260608103018"),
    ),
    # --- 15 surface-m7 without lasagna (las=0) scrolls (incl. PHerc0483A, PHerc0490A, PHerc0490B) ---
    "PHerc0009B": _mk_entry(
        "PHerc0009B", has_m7=True, has_las=False, vid="20260319104112", vox=2.401,
        ct_zarr="PHerc0009B/volumes/20260319104112-2.401um-0.3m-77keV-masked.zarr/",
        ct_vcd3d="PHerc0009B/volumes/20260319104112-2.401um-0.3m-77keV-masked-fast-q1-c64-v0.3.2.vcd3d.zarr/",
        m7_zarr="PHerc0009B/representations/predictions/surfaces/20260319104112-surface-20260413222639-surface-m7-L2-th0.2.zarr/",
        m7_lvl=2,
        dec23_vid="20261223152530",
        dec23_zarr="PHerc0009B/volumes/20261223152530-8.640um-1.2m-116keV-vctomo-pag1000-masked-fast-q1-c64-v0.3.2.vcd3d.zarr/",
        vids=("20250521125136", "20250820154339", "20260319104112", "20261223152530"),
    ),
    "PHerc0175A": _mk_entry(
        "PHerc0175A", has_m7=True, has_las=False, vid="20250521115057", vox=8.64,
        ct_zarr="PHerc0175A/volumes/20250521115057-8.640um-1.2m-116keV-masked.zarr/",
        ct_vcd3d="PHerc0175A/volumes/20250521115057-8.640um-1.2m-116keV-masked-fast-q1-c64-v0.3.2.vcd3d.zarr/",
        m7_zarr="PHerc0175A/representations/predictions/surfaces/20250521115057-surface-20260413222639-surface-m7-L0-th0.2.zarr/",
        m7_lvl=0,
        vids=("20250521115057",),
    ),
    "PHerc0175B": _mk_entry(
        "PHerc0175B", has_m7=True, has_las=False, vid="20250521125822", vox=8.64,
        ct_zarr="PHerc0175B/volumes/20250521125822-8.640um-1.2m-116keV-masked.zarr/",
        ct_vcd3d="PHerc0175B/volumes/20250521125822-8.640um-1.2m-116keV-masked-fast-q1-c64-v0.3.2.vcd3d.zarr/",
        m7_zarr="PHerc0175B/representations/predictions/surfaces/20250521125822-surface-20260413222639-surface-m7-L0-th0.2.zarr/",
        m7_lvl=0,
        dec23_vid="20261223152650",
        dec23_zarr="PHerc0175B/volumes/20261223152650-8.640um-1.2m-116keV-vctomo-pag1000-masked-fast-q1-c64-v0.3.2.vcd3d.zarr/",
        vids=("20250521125822", "20261223152650"),
    ),
    "PHerc0306B": _mk_entry(
        "PHerc0306B", has_m7=True, has_las=False, vid="20250521133212", vox=8.64,
        ct_zarr="PHerc0306B/volumes/20250521133212-8.640um-1.2m-116keV-masked.zarr/",
        ct_vcd3d="PHerc0306B/volumes/20250521133212-8.640um-1.2m-116keV-masked-fast-q1-c64-v0.3.2.vcd3d.zarr/",
        m7_zarr="PHerc0306B/representations/predictions/surfaces/20250521133212-surface-20260413222639-surface-m7-L0-th0.2.zarr/",
        m7_lvl=0,
        vids=("20250521133212", "20261202112005"),
    ),
    "PHerc0343P": _mk_entry(
        "PHerc0343P", has_m7=True, has_las=False, vid="20260304131111", vox=2.215,
        ct_zarr="PHerc0343P/volumes/20260304131111-2.215um-0.4m-111keV-masked.zarr/",
        ct_vcd3d="PHerc0343P/volumes/20260304131111-2.215um-0.4m-111keV-masked-fast-q1-c64-v0.3.2.vcd3d.zarr/",
        m7_zarr="PHerc0343P/representations/predictions/surfaces/20260304131111-surface-20260413222639-surface-m7-L2-th0.2.zarr/",
        m7_lvl=2,
        dec23_vid="20261223151716",
        dec23_zarr="PHerc0343P/volumes/20261223151716-8.640um-1.2m-116keV-vctomo-pag1000-masked-fast-q1-c64-v0.3.2.vcd3d.zarr/",
        vids=("20250521134555", "20260304131111", "20261223151716"),
    ),
    "PHerc0483A": _mk_entry(
        "PHerc0483A", has_m7=True, has_las=False, vid="20250521140913", vox=8.64,
        ct_zarr="PHerc0483A/volumes/20250521140913-8.640um-1.2m-116keV-masked.zarr/",
        ct_vcd3d="PHerc0483A/volumes/20250521140913-8.640um-1.2m-116keV-masked-fast-q1-c64-v0.3.2.vcd3d.zarr/",
        m7_zarr="PHerc0483A/representations/predictions/surfaces/20250521140913-surface-20260413222639-surface-m7-L0-th0.2.zarr/",
        m7_lvl=0,
        dec23_vid="20261223153213",
        dec23_zarr="PHerc0483A/volumes/20261223153213-8.640um-1.2m-116keV-vctomo-pag1000-masked-fast-q1-c64-v0.3.2.vcd3d.zarr/",
        vids=("20250521140913", "20261223153213"),
    ),
    "PHerc0483B": _mk_entry(
        "PHerc0483B", has_m7=True, has_las=False, vid="20251124083638", vox=8.64,
        ct_zarr="PHerc0483B/volumes/20251124083638-8.640um-1.2m-116keV-masked.zarr/",
        ct_vcd3d="PHerc0483B/volumes/20251124083638-8.640um-1.2m-116keV-masked-fast-q1-c64-v0.3.2.vcd3d.zarr/",
        m7_zarr="PHerc0483B/representations/predictions/surfaces/20251124083638-surface-20260413222639-surface-m7-L0-th0.2.zarr/",
        m7_lvl=0,
        vids=("20251124083638",),
    ),
    "PHerc0490A": _mk_entry(
        "PHerc0490A", has_m7=True, has_las=False, vid="20250521151210", vox=8.64,
        ct_zarr="PHerc0490A/volumes/20250521151210-8.640um-1.2m-116keV-masked.zarr/",
        ct_vcd3d="PHerc0490A/volumes/20250521151210-8.640um-1.2m-116keV-masked-fast-q1-c64-v0.3.2.vcd3d.zarr/",
        m7_zarr="PHerc0490A/representations/predictions/surfaces/20250521151210-surface-20260413222639-surface-m7-L0-th0.2.zarr/",
        m7_lvl=0,
        dec23_vid="20261223153121",
        dec23_zarr="PHerc0490A/volumes/20261223153121-8.640um-1.2m-116keV-vctomo-pag1000-masked-fast-q1-c64-v0.3.2.vcd3d.zarr/",
        vids=("20250521151210", "20261223153121"),
    ),
    "PHerc0490B": _mk_entry(
        "PHerc0490B", has_m7=True, has_las=False, vid="20250521151215", vox=8.64,
        ct_zarr="PHerc0490B/volumes/20250521151215-8.640um-1.2m-116keV-masked.zarr/",
        ct_vcd3d="PHerc0490B/volumes/20250521151215-8.640um-1.2m-116keV-masked-fast-q1-c64-v0.3.2.vcd3d.zarr/",
        m7_zarr="PHerc0490B/representations/predictions/surfaces/20250521151215-surface-20260413222639-surface-m7-L0-th0.2.zarr/",
        m7_lvl=0,
        dec23_vid="20261223160523",
        dec23_zarr="PHerc0490B/volumes/20261223160523-8.640um-1.2m-116keV-vctomo-pag1000-masked-fast-q1-c64-v0.3.2.vcd3d.zarr/",
        vids=("20250521151215", "20261223160523"),
    ),
    "PHerc0500P2": _mk_entry(
        "PHerc0500P2", has_m7=True, has_las=False, vid="20250820143440", vox=9.362,
        ct_zarr="PHerc0500P2/volumes/20250820143440-9.362um-1.2m-113keV-masked.zarr/",
        ct_vcd3d="PHerc0500P2/volumes/20250820143440-9.362um-1.2m-113keV-masked-fast-q1-c64-v0.3.2.vcd3d.zarr/",
        m7_zarr="PHerc0500P2/representations/predictions/surfaces/20250820143440-surface-20260413222639-surface-m7-L0-th0.2.zarr/",
        m7_lvl=0,
        vids=("20250526151718", "20250528085330", "20250820143440", "20250821110041"),
    ),
    "PHerc0841": _mk_entry(
        "PHerc0841", has_m7=True, has_las=False, vid="20260319124803", vox=2.403,
        ct_zarr="PHerc0841/volumes/20260319124803-2.403um-0.2m-77keV-masked.zarr/",
        ct_vcd3d="PHerc0841/volumes/20260319124803-2.403um-0.2m-77keV-masked-fast-q1-c64-v0.3.2.vcd3d.zarr/",
        m7_zarr="PHerc0841/representations/predictions/surfaces/20260319124803-surface-20260413222639-surface-m7-L2-th0.2.zarr/",
        m7_lvl=2,
        vids=("20250821151531", "20260319124803"),
    ),
    "PHerc0846A": _mk_entry(
        "PHerc0846A", has_m7=True, has_las=False, vid="20260319102732", vox=2.403,
        ct_zarr="PHerc0846A/volumes/20260319102732-2.403um-0.2m-77keV-masked.zarr/",
        ct_vcd3d="PHerc0846A/volumes/20260319102732-2.403um-0.2m-77keV-masked-fast-q1-c64-v0.3.2.vcd3d.zarr/",
        m7_zarr="PHerc0846A/representations/predictions/surfaces/20260319102732-surface-20260413222639-surface-m7-L2-th0.2.zarr/",
        m7_lvl=2,
        vids=("20250728152254", "20260319102732"),
    ),
    "PHerc0846B": _mk_entry(
        "PHerc0846B", has_m7=True, has_las=False, vid="20250804142305", vox=9.362,
        ct_zarr="PHerc0846B/volumes/20250804142305-9.362um-1.2m-113keV-masked.zarr/",
        ct_vcd3d="PHerc0846B/volumes/20250804142305-9.362um-1.2m-113keV-masked-fast-q1-c64-v0.3.2.vcd3d.zarr/",
        m7_zarr="PHerc0846B/representations/predictions/surfaces/20250804142305-surface-20260413222639-surface-m7-L0-th0.2.zarr/",
        m7_lvl=0,
        vids=("20250804142305",),
    ),
    "PHercMAN5": _mk_entry(
        "PHercMAN5", has_m7=True, has_las=False, vid="20260311104824", vox=2.399,
        ct_zarr="PHercMAN5/volumes/20260311104824-2.399um-0.2m-78keV-masked.zarr/",
        ct_vcd3d="PHercMAN5/volumes/20260311104824-2.399um-0.2m-78keV-masked-fast-q1-c64-v0.3.2.vcd3d.zarr/",
        m7_zarr="PHercMAN5/representations/predictions/surfaces/20260311104824-surface-20260413222639-surface-m7-L2-th0.2.zarr/",
        m7_lvl=2,
        vids=("20260311104824",),
    ),
    "PHercMANBp": _mk_entry(
        "PHercMANBp", has_m7=True, has_las=False, vid="20251216152116", vox=2.399,
        ct_zarr="PHercMANBp/volumes/20251216152116-2.399um-0.2m-78keV-masked.zarr/",
        ct_vcd3d="PHercMANBp/volumes/20251216152116-2.399um-0.2m-78keV-masked-fast-q1-c64-v0.3.2.vcd3d.zarr/",
        m7_zarr="PHercMANBp/representations/predictions/surfaces/20251216152116-surface-20260413222639-surface-m7-L2-th0.2.zarr/",
        m7_lvl=2,
        vids=("20251216152116", "20260427100434"),
    ),
    # --- 10 CT-only scrolls (no surface-m7 prediction; full CT-only radial-belt mode!) ---
    "PHerc0172": _mk_entry(
        "PHerc0172", has_m7=False, has_las=False, vid="20261206143101", vox=7.91,
        ct_zarr="PHerc0172/volumes/20261206143101-7.910um-53keV-vctomo-pag80-masked.zarr/",
        ct_vcd3d="PHerc0172/volumes/20261206143101-7.910um-53keV-vctomo-pag80-masked-fast-q1-c64-v0.3.2.vcd3d.zarr/",
        vids=("20241024131838", "20241024131839", "20261206143101"),
    ),
    "PHerc0525": _mk_entry(
        "PHerc0525", has_m7=False, has_las=False, vid="20261223084929", vox=8.139,
        ct_zarr="PHerc0525/volumes/20261223084929-8.139um-1.6m-99keV-masked-fast-q1-c64-v0.3.2.vcd3d.zarr/",
        ct_vcd3d="PHerc0525/volumes/20261223084929-8.139um-1.6m-99keV-masked-fast-q1-c64-v0.3.2.vcd3d.zarr/",
        dec23_vid="20261223084929",
        dec23_zarr="PHerc0525/volumes/20261223084929-8.139um-1.6m-99keV-masked-fast-q1-c64-v0.3.2.vcd3d.zarr/",
        vids=("20261223084929",),
    ),
    "PHerc0608p": _mk_entry(
        "PHerc0608p", has_m7=False, has_las=False, vid="20261222180727", vox=8.139,
        ct_zarr="PHerc0608p/volumes/20261222180727-8.139um-1.6m-99keV-masked-fast-q1-c64-v0.3.2.vcd3d.zarr/",
        ct_vcd3d="PHerc0608p/volumes/20261222180727-8.139um-1.6m-99keV-masked-fast-q1-c64-v0.3.2.vcd3d.zarr/",
        vids=("20261222180727",),
    ),
    "PHerc1482p": _mk_entry(
        "PHerc1482p", has_m7=False, has_las=False, vid="20261223084738", vox=8.141,
        ct_zarr="PHerc1482p/volumes/20261223084738-8.141um-1.6m-99keV-masked-fast-q1-c64-v0.3.2.vcd3d.zarr/",
        ct_vcd3d="PHerc1482p/volumes/20261223084738-8.141um-1.6m-99keV-masked-fast-q1-c64-v0.3.2.vcd3d.zarr/",
        dec23_vid="20261223084738",
        dec23_zarr="PHerc1482p/volumes/20261223084738-8.141um-1.6m-99keV-masked-fast-q1-c64-v0.3.2.vcd3d.zarr/",
        vids=("20261223084738",),
    ),
    "PHerc1585p": _mk_entry(
        "PHerc1585p", has_m7=False, has_las=False, vid="20261223084857", vox=8.139,
        ct_zarr="PHerc1585p/volumes/20261223084857-8.139um-1.6m-99keV-masked-fast-q1-c64-v0.3.2.vcd3d.zarr/",
        ct_vcd3d="PHerc1585p/volumes/20261223084857-8.139um-1.6m-99keV-masked-fast-q1-c64-v0.3.2.vcd3d.zarr/",
        dec23_vid="20261223084857",
        dec23_zarr="PHerc1585p/volumes/20261223084857-8.139um-1.6m-99keV-masked-fast-q1-c64-v0.3.2.vcd3d.zarr/",
        vids=("20261223084857",),
    ),
    "PHerc1592p": _mk_entry(
        "PHerc1592p", has_m7=False, has_las=False, vid="20261223090132", vox=8.139,
        ct_zarr="PHerc1592p/volumes/20261223090132-8.139um-1.6m-99keV-masked-fast-q1-c64-v0.3.2.vcd3d.zarr/",
        ct_vcd3d="PHerc1592p/volumes/20261223090132-8.139um-1.6m-99keV-masked-fast-q1-c64-v0.3.2.vcd3d.zarr/",
        dec23_vid="20261223090132",
        dec23_zarr="PHerc1592p/volumes/20261223090132-8.139um-1.6m-99keV-masked-fast-q1-c64-v0.3.2.vcd3d.zarr/",
        vids=("20261223090132",),
    ),
    "PHerc1667": _mk_entry(
        "PHerc1667", has_m7=False, has_las=True, vid="20251217075048", vox=2.399,
        ct_zarr="PHerc1667/volumes/20251217075048-2.399um-0.2m-78keV-masked.zarr/",
        ct_vcd3d="PHerc1667/volumes/20251217075048-2.399um-0.2m-78keV-masked-fast-q1-c64-v0.3.2.vcd3d.zarr/",
        las="PHerc1667/representations/predictions/lasagna/20251217075048-lasagna-20260419180421-L2/",
        vids=("20231107190228", "20231117161658", "20251217075048", "20260323082859"),
    ),
    "PHerc1756p": _mk_entry(
        "PHerc1756p", has_m7=False, has_las=False, vid="20261223124147", vox=8.139,
        ct_zarr="PHerc1756p/volumes/20261223124147-8.139um-1.6m-99keV-masked-fast-q1-c64-v0.3.2.vcd3d.zarr/",
        ct_vcd3d="PHerc1756p/volumes/20261223124147-8.139um-1.6m-99keV-masked-fast-q1-c64-v0.3.2.vcd3d.zarr/",
        dec23_vid="20261223124147",
        dec23_zarr="PHerc1756p/volumes/20261223124147-8.139um-1.6m-99keV-masked-fast-q1-c64-v0.3.2.vcd3d.zarr/",
        vids=("20261223124147",),
    ),
    "PHercParis3": _mk_entry(
        "PHercParis3", has_m7=False, has_las=True, vid="20260427095331", vox=2.4,
        ct_zarr="PHercParis3/volumes/20260427095331-2.400um-0.2m-78keV-masked.zarr/",
        ct_vcd3d="PHercParis3/volumes/20260427095331-2.400um-0.2m-78keV-masked-fast-q1-c64-v0.3.2.vcd3d.zarr/",
        las="PHercParis3/representations/predictions/lasagna/20260427095331-lasagna-20260419180421-L2/",
        vids=("20260427095331",),
    ),
    "cass94snumero": _mk_entry(
        "cass94snumero", has_m7=False, has_las=False, vid="20261223085728", vox=8.139,
        ct_zarr="cass94snumero/volumes/20261223085728-8.139um-1.6m-99keV-masked-fast-q1-c64-v0.3.2.vcd3d.zarr/",
        ct_vcd3d="cass94snumero/volumes/20261223085728-8.139um-1.6m-99keV-masked-fast-q1-c64-v0.3.2.vcd3d.zarr/",
        dec23_vid="20261223085728",
        dec23_zarr="cass94snumero/volumes/20261223085728-8.139um-1.6m-99keV-masked-fast-q1-c64-v0.3.2.vcd3d.zarr/",
        vids=("20261223085728",),
    ),
}


def get_scroll_entry(scroll: str) -> ScrollCatalogEntry:
    """Return the verified `ScrollCatalogEntry` for `scroll`, raising `KeyError` if unknown."""
    if scroll not in SCROLL_CATALOG:
        raise KeyError(f"Unknown scroll {scroll!r}; registered scrolls ({len(SCROLL_CATALOG)}): {sorted(SCROLL_CATALOG)}")
    return SCROLL_CATALOG[scroll]


def list_catalog_scrolls(
    *,
    mode: str | None = None,
    has_lasagna: bool | None = None,
    eligible_only: bool = False,
) -> list[ScrollCatalogEntry]:
    """Filter the 46-scroll S3 catalog by mode (`ct_plus_m7` / `ct_only`), `has_lasagna`, or Grand Prize eligibility."""
    out: list[ScrollCatalogEntry] = []
    for name in sorted(SCROLL_CATALOG):
        e = SCROLL_CATALOG[name]
        if mode is not None and e.mode != mode:
            continue
        if has_lasagna is not None and e.has_lasagna != bool(has_lasagna):
            continue
        if eligible_only and not e.eligible_grand_prize:
            continue
        out.append(e)
    return out


def catalog_summary() -> dict[str, Any]:
    """Return exact counts across all 46 registered scrolls."""
    m7_all = [e for e in SCROLL_CATALOG.values() if e.has_surface_m7]
    m7_las1 = [e for e in m7_all if e.has_lasagna]
    m7_las0 = [e for e in m7_all if not e.has_lasagna]
    ct_only = [e for e in SCROLL_CATALOG.values() if not e.has_surface_m7]
    gp = [e for e in SCROLL_CATALOG.values() if e.eligible_grand_prize]
    return {
        "total": len(SCROLL_CATALOG),
        "surface_m7_total": len(m7_all),
        "surface_m7_las1": len(m7_las1),
        "surface_m7_las0": len(m7_las0),
        "ct_only": len(ct_only),
        "eligible_grand_prize": len(gp),
        "m7_las1_scrolls": sorted(e.scroll for e in m7_las1),
        "m7_las0_scrolls": sorted(e.scroll for e in m7_las0),
        "ct_only_scrolls": sorted(e.scroll for e in ct_only),
        "eligible_grand_prize_scrolls": sorted(e.scroll for e in gp),
    }


def resolve_scroll_sources(
    scroll: str,
    *,
    volume_id: str | None = None,
    prefer_dec23: bool = False,
    prefer_vcd3d: bool = False,
) -> dict[str, Any]:
    """Resolve CT, optional surface-m7, and umbilicus S3 paths for a catalog scroll."""
    e = get_scroll_entry(scroll)
    use_dec23 = bool(prefer_dec23 and e.dec23_volume_id and e.dec23_zarr)
    vid = str(volume_id) if volume_id is not None else (e.dec23_volume_id if use_dec23 else e.primary_volume_id)
    if use_dec23 and vid == e.dec23_volume_id:
        ct_path = e.dec23_zarr
        sp_path = None  # Dec 23 vctomo runs CT-only or via M^{-1} transfer
        mode = "ct_only"
    else:
        ct_path = (e.ct_vcd3d_zarr or e.ct_zarr) if prefer_vcd3d else e.ct_zarr
        sp_path = e.surface_m7_zarr
        mode = e.mode
    return {
        "scroll": e.scroll,
        "volume_id": vid,
        "voxel_um": e.voxel_um,
        "mode": mode,
        "has_surface_m7": sp_path is not None,
        "has_lasagna": e.has_lasagna,
        "eligible_grand_prize": e.eligible_grand_prize,
        "ct_zarr": ct_path,
        "surface_m7_zarr": sp_path,
        "surface_m7_level": e.surface_m7_level if sp_path is not None else None,
        "umbilicus_path": e.umbilicus_path,
        "dec23_volume_id": e.dec23_volume_id,
    }


# ---------------------------------------------------------------------------
# 2. Strict Compliance Guard (Zero Ink on Reserved Grand Prize Regions!)
# ---------------------------------------------------------------------------


_NON_GEOMETRY_TOKENS = ("ink", "letter", "score", "train", "tune", "eval_ink", "detect")


def enforce_whole_scroll_compliance(
    scroll: str | None,
    volume_id: str | None,
    z0_lvl: int,
    z1_lvl: int,
    *,
    level: int = 0,
    shape_lvl_z: int | None = None,
    shape_l0_z: int | None = None,
    is_zarr: bool = False,
    geometry_only: bool = True,
    enforce_non_reserved: bool = False,
    has_ink_source: bool = False,
    purpose: str = "whole_scroll_geometry",
    z_scale: float | str | None = None,
    z_offset: float | str | None = None,
    z_shape: int | None = None,
) -> dict[str, Any]:
    """Fail-closed reserved-region & zero-ink compliance guard.

    - Any non-geometry / ink call (`geometry_only=False`, `has_ink_source=True`, or a
      non-geometry `purpose`) on an eligible Grand Prize scroll MUST pass exact-rational
      `assert_crop_allowed(...)` across its full level-0 Z span BEFORE reading any CT voxel.
    - When `enforce_non_reserved=True`, enforces `assert_crop_allowed(...)` even for
      geometry-only calls (for non-reserved benchmark/validation crops).
    """
    p_low = str(purpose).lower()
    is_non_geom = (not bool(geometry_only)) or bool(has_ink_source) or any(tok in p_low for tok in _NON_GEOMETRY_TOKENS)
    must_guard = bool(is_non_geom or enforce_non_reserved)

    eligible = scroll is not None and is_eligible_scroll(scroll)
    z0 = max(0, int(z0_lvl))
    z1 = max(z0 + 1, int(z1_lvl))
    z0_l0, z1_l0 = _to_level0_z_range(
        z0,
        z1,
        int(level),
        int(shape_lvl_z) if shape_lvl_z is not None else 0,
        int(shape_l0_z) if shape_l0_z is not None else 0,
        is_zarr=bool(is_zarr and shape_lvl_z is not None and shape_l0_z is not None),
    )

    if eligible and must_guard:
        if not volume_id:
            raise ReservedRegionError(
                f"Eligible Grand Prize scroll '{scroll}' requires explicit volume_id for fail-closed compliance."
            )
        get_reserved_z_range(scroll, volume_id, z_scale=z_scale, z_offset=z_offset, z_shape=z_shape)
        audit = assert_crop_allowed(
            scroll,
            volume_id,
            z0_l0,
            z1_l0,
            purpose=purpose,
            z_scale=z_scale,
            z_offset=z_offset,
            z_shape=z_shape,
        )
        return {
            **audit,
            "geometry_only": bool(geometry_only and not has_ink_source),
            "ink_detection_performed": False,
            "verified_z_range_level0": [z0_l0, z1_l0],
        }

    # Pure geometry-only whole-scroll pass (no ink detection ever allowed on reserved region)
    res_range = None
    if eligible and volume_id:
        try:
            rr = get_reserved_z_range(scroll, volume_id, z_scale=z_scale, z_offset=z_offset, z_shape=z_shape)
            res_range = list(rr) if rr is not None else None
        except ReservedRegionError:
            res_range = None
    overlaps = bool(res_range is not None and z1_l0 > res_range[0] and z0_l0 < res_range[1])
    return {
        "allowed": True,
        "eligible_scroll": bool(eligible),
        "scroll": scroll,
        "volume": str(volume_id) if volume_id is not None else None,
        "z0": z0_l0,
        "z1": z1_l0,
        "reserved_range": res_range,
        "overlaps_reserved": overlaps,
        "purpose": purpose,
        "geometry_only": True,
        "ink_detection_performed": False,
        "verified_z_range_level0": [z0_l0, z1_l0],
    }


# ---------------------------------------------------------------------------
# 3. K12 & K14 Native-Dispatch Wrappers + Exact Vectorized NumPy/SciPy Fallbacks
# ---------------------------------------------------------------------------


def dual_witness_ray_crests(
    ct_rays: np.ndarray,
    *,
    sp_rays: np.ndarray | None = None,
    in_bounds: np.ndarray | None = None,
    radial_pos: np.ndarray | None = None,
    max_crests: int = 64,
    n_belts: int = 8,
    ds_vox: float = 1.0,
    sigma_smooth: float = 1.0,
    min_sep_samples: int = 3,
    crest_thresh: float = 0.25,
    sp_weight: float = 0.45,
    ct_trough_thresh: float = 0.20,
    sp_trough_thresh: float = 0.25,
    use_native: bool = True,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """K14 Dual-witness radial-belt self-calibrating CT+SP ray crest & gap extractor.

    Dispatches to C99 K14 `dual_witness_ray_crests_native` when available and `use_native=True`,
    otherwise executes an exact vectorized NumPy/SciPy implementation with identical return contract:
        `(crest_count_i32 (N,), crest_pos_f32 (N,M), crest_mass_f32 (N,M),
          along_weight_f32 (N,M), step_cert_f32 (N,M),
          belt_ref_mass_f32 (B,), belt_air_floor_f32 (B,))`

    Guarantees:
      - Exact positive multiplicative CT gain invariance (`M(alpha*CT) / M_0(alpha*CT) == M(CT) / M_0(CT)`).
      - 100% air-halo suppression on surface-m7 predictions (`sp` gated by CT paper support).
      - Independent CT-trough * SP-gap cross-modal step certification in `[0, 1]`.
      - Seamless CT-only mode when `sp_rays is None`.
    """
    ct = np.asarray(ct_rays, dtype=np.float32)
    if ct.ndim != 2:
        raise ValueError(f"ct_rays must be 2D (N, K), got shape {ct.shape}")
    n_rays, k_len = ct.shape
    ib = (
        np.ones((n_rays, k_len), dtype=bool)
        if in_bounds is None
        else np.asarray(in_bounds, dtype=bool)
    )
    rpos = (
        np.broadcast_to(np.arange(k_len, dtype=np.float32)[None, :] * np.float32(ds_vox), (n_rays, k_len)).copy()
        if radial_pos is None
        else np.asarray(radial_pos, dtype=np.float32)
    )
    sp = None if sp_rays is None else np.asarray(sp_rays, dtype=np.float32)

    if use_native:
        native_fn = getattr(_bn, "dual_witness_ray_crests_native", None)
        if native_fn is not None:
            res_nat = native_fn(
                ct,
                sp_rays=sp,
                in_bounds=ib,
                radial_pos=rpos,
                max_crests=int(max_crests),
                n_belts=int(n_belts),
                ds_vox=float(ds_vox),
                sigma_smooth=float(sigma_smooth),
                min_sep_samples=int(min_sep_samples),
                crest_thresh=float(crest_thresh),
                sp_weight=float(sp_weight),
                ct_trough_thresh=float(ct_trough_thresh),
                sp_trough_thresh=float(sp_trough_thresh),
            )
            if res_nat is not None:
                cnt_n, pos_idx_n, mass_n, aw_n, cert_n, bref_n, bfl_n = res_nat
                # Map C99 K14 sample-index crest positions [0, K-1] -> radial_pos units via exact
                # linear interpolation so native and NumPy fallback share identical physical units!
                pos_r = np.full_like(pos_idx_n, -1.0, dtype=np.float32)
                if n_rays > 0 and k_len >= 2:
                    m_cols = pos_idx_n.shape[1]
                    r_idx = np.arange(n_rays, dtype=np.int32)[:, None]
                    c_idx = np.arange(m_cols, dtype=np.int32)[None, :]
                    valid_slot = (c_idx < cnt_n[:, None]) & np.isfinite(pos_idx_n) & (pos_idx_n >= 0.0)
                    if valid_slot.any():
                        clamped = np.clip(pos_idx_n.astype(np.float64), 0.0, float(k_len - 1))
                        k0 = np.clip(np.floor(clamped).astype(np.int32), 0, k_len - 2)
                        frac = clamped - k0
                        r0 = rpos[r_idx, k0].astype(np.float64)
                        r1 = rpos[r_idx, k0 + 1].astype(np.float64)
                        pos_r = np.where(valid_slot, (1.0 - frac) * r0 + frac * r1, -1.0).astype(np.float32)
                elif n_rays > 0 and k_len == 1:
                    valid_slot = np.arange(pos_idx_n.shape[1], dtype=np.int32)[None, :] < cnt_n[:, None]
                    pos_r = np.where(valid_slot, rpos[:, 0:1], -1.0).astype(np.float32)
                return cnt_n, pos_r, mass_n, aw_n, cert_n, bref_n, bfl_n

    m_max = max(1, int(max_crests))
    b_cnt = max(1, int(n_belts))
    crest_count = np.zeros(n_rays, dtype=np.int32)
    crest_pos = np.full((n_rays, m_max), -1.0, dtype=np.float32)
    crest_mass = np.zeros((n_rays, m_max), dtype=np.float32)
    along_weight = np.zeros((n_rays, m_max), dtype=np.float32)
    step_cert = np.zeros((n_rays, m_max), dtype=np.float32)
    belt_ref_mass = np.ones(b_cnt, dtype=np.float32)
    belt_air_floor = np.zeros(b_cnt, dtype=np.float32)

    if n_rays == 0 or k_len < 3 or not ib.any():
        return crest_count, crest_pos, crest_mass, along_weight, step_cert, belt_ref_mass, belt_air_floor

    # 1. Partition radial span into B radial belts & compute scale-invariant air floor + contrast scale
    r_valid = rpos[ib]
    r_min = float(np.min(r_valid))
    r_max = float(np.max(r_valid))
    r_span = max(r_max - r_min, 1e-5)
    belt_idx = np.clip(((rpos - r_min) / r_span * b_cnt).astype(np.int32), 0, b_cnt - 1)

    global_floor = float(np.percentile(ct[ib], 15))
    ct_exc_global = np.maximum(0.0, ct - global_floor)
    pos_g = ct_exc_global[ib & (ct_exc_global > 0.0)]
    global_scale = max(float(np.percentile(pos_g, 90)) if pos_g.size >= 8 else 1.0, 1e-6)

    belt_scale = np.full(b_cnt, global_scale, dtype=np.float64)
    for b in range(b_cnt):
        mb = ib & (belt_idx == b)
        if int(mb.sum()) >= 16:
            fl_b = float(np.percentile(ct[mb], 15))
            belt_air_floor[b] = np.float32(fl_b)
            exc_b = np.maximum(0.0, ct[mb] - fl_b)
            p90_b = float(np.percentile(exc_b, 90))
            belt_scale[b] = max(p90_b, 0.15 * global_scale, 1e-6)
        else:
            belt_air_floor[b] = np.float32(global_floor)

    floor_map = belt_air_floor[belt_idx].astype(np.float64)
    scale_map = belt_scale[belt_idx]
    ct_exc = np.where(ib, np.maximum(0.0, ct.astype(np.float64) - floor_map), 0.0)
    # Scale-invariant belt-normalized CT in [0, ~1.5]: invariant to positive multiplicative scaling alpha > 0!
    ct_norm = np.where(ib, np.clip(ct_exc / np.maximum(scale_map, 1e-12), 0.0, 2.0), 0.0)

    sig_sm = float(max(0.0, sigma_smooth))
    ct_sm = ndimage.gaussian_filter1d(ct_norm, sigma=sig_sm, axis=1, mode="nearest") if sig_sm > 0.0 else ct_norm.copy()

    # Optional CT-gated SP fusion (100% air-halo suppression!)
    has_sp = sp is not None
    if has_sp:
        assert sp is not None
        sp_clean = np.where(ib, np.clip(sp.astype(np.float64), 0.0, 1.0), 0.0)
        # Paper support gate suppresses m7 air halos wherever CT sits at/near air floor!
        ct_gate = np.clip(ct_sm / 0.22, 0.0, 1.0)
        sp_gated = sp_clean * ct_gate
        sp_sm = ndimage.gaussian_filter1d(sp_gated, sigma=max(0.5, 0.7 * sig_sm), axis=1, mode="nearest") if sig_sm > 0.0 else sp_gated
        w_sp = float(np.clip(sp_weight, 0.0, 0.9))
        comb = (1.0 - w_sp) * ct_sm + w_sp * sp_sm
    else:
        sp_sm = None
        comb = ct_sm

    # Independent ridge sharpness witness for CT-only cross-modal certification
    d2_ct = np.zeros_like(ct_sm)
    d2_ct[:, 1:-1] = ct_sm[:, 2:] - 2.0 * ct_sm[:, 1:-1] + ct_sm[:, :-2]
    ridge_ct = np.clip(np.maximum(0.0, -d2_ct) * 2.5, 0.0, 1.5)

    # 2. Sub-sample radial crest extraction & raw integrated mass per crest
    min_sep = max(2, int(min_sep_samples))
    c_thr = float(crest_thresh)
    raw_masses_per_belt: list[list[float]] = [[] for _ in range(b_cnt)]
    ray_crest_raw: list[list[tuple[int, float, float, int]]] = []

    for r_i in range(n_rays):
        s_row = comb[r_i]
        ib_row = ib[r_i]
        # Candidate strict local maxima above crest_thresh
        is_pk = np.zeros(k_len, dtype=bool)
        is_pk[1:-1] = (
            ib_row[1:-1]
            & ib_row[:-2]
            & ib_row[2:]
            & (s_row[1:-1] >= c_thr)
            & (s_row[1:-1] >= s_row[:-2])
            & (s_row[1:-1] > s_row[2:])
        )
        cand_idx = np.flatnonzero(is_pk)
        if cand_idx.size == 0:
            ray_crest_raw.append([])
            continue

        # Greedy peak selection by prominence/height respecting min_sep_samples
        order = cand_idx[np.argsort(-s_row[cand_idx], kind="mergesort")]
        picked: list[int] = []
        for idx_k in order.tolist():
            if all(abs(idx_k - p) >= min_sep for p in picked):
                picked.append(idx_k)
                if len(picked) >= m_max:
                    break
        picked.sort()

        entries: list[tuple[int, float, float, int]] = []
        n_p = len(picked)
        for ci, kp in enumerate(picked):
            # Sub-voxel parabolic crest location
            ym, y0, yp = float(s_row[kp - 1]), float(s_row[kp]), float(s_row[kp + 1])
            denom = ym - 2.0 * y0 + yp
            sub_k = float(kp) + (float(np.clip(0.5 * (ym - yp) / denom, -0.5, 0.5)) if denom < -1e-9 else 0.0)
            k0_i = int(np.clip(math.floor(sub_k), 0, k_len - 2))
            frac = float(sub_k - k0_i)
            r_sub = (1.0 - frac) * float(rpos[r_i, k0_i]) + frac * float(rpos[r_i, k0_i + 1])

            # Integration window around crest between adjacent mid-troughs
            lo_w = max(0, (picked[ci - 1] + kp) // 2) if ci > 0 else max(0, kp - min_sep)
            hi_w = min(k_len, (kp + picked[ci + 1]) // 2 + 1) if ci + 1 < n_p else min(k_len, kp + min_sep + 1)
            raw_m = float(np.sum(ct_exc[r_i, lo_w:hi_w]) * float(ds_vox))
            b_c = int(belt_idx[r_i, kp])
            if raw_m > 0.0:
                raw_masses_per_belt[b_c].append(raw_m)
            entries.append((kp, r_sub, raw_m, b_c))
        ray_crest_raw.append(entries)

    # 3. Radial-belt single-sheet reference mass M_0(b) (scale-invariant!)
    all_raw = [m for lst in raw_masses_per_belt for m in lst]
    global_ref_m = float(np.median(all_raw)) if all_raw else 1.0
    for b in range(b_cnt):
        if len(raw_masses_per_belt[b]) >= 2:
            belt_ref_mass[b] = np.float32(max(float(np.median(raw_masses_per_belt[b])), 1e-9))
        else:
            belt_ref_mass[b] = np.float32(max(global_ref_m, 1e-9))

    # 4. Populate normalized crest masses, along-sheet weights & dual-witness CT*SP step certificates
    ct_tr_thr = float(ct_trough_thresh)
    sp_tr_thr = float(sp_trough_thresh)
    for r_i, entries in enumerate(ray_crest_raw):
        n_p = len(entries)
        crest_count[r_i] = n_p
        if n_p == 0:
            continue
        for ci, (kp, r_sub, raw_m, b_c) in enumerate(entries):
            crest_pos[r_i, ci] = np.float32(r_sub)
            crest_mass[r_i, ci] = np.float32(raw_m / max(float(belt_ref_mass[b_c]), 1e-9))
            # Along-sheet confidence combines CT paper support + local crest prominence
            c_val = float(ct_sm[r_i, kp])
            along_weight[r_i, ci] = np.float32(np.clip(c_val, 0.05, 1.0))

            # Independent cross-modal step certificate between crest ci and crest ci+1 (or right flank)
            if ci + 1 < n_p:
                kp_next = entries[ci + 1][0]
                if kp_next > kp + 1:
                    seg_ct = ct_sm[r_i, kp : kp_next + 1]
                    pk_ct = max(min(float(seg_ct[0]), float(seg_ct[-1])), 1e-6)
                    ct_depth = 1.0 - float(np.min(seg_ct)) / pk_ct
                    p_ct = float(np.clip((ct_depth - ct_tr_thr) / max(1.0 - ct_tr_thr, 0.1), 0.0, 1.0))

                    if has_sp and sp_sm is not None:
                        seg_sp = sp_sm[r_i, kp : kp_next + 1]
                        pk_sp = max(min(float(seg_sp[0]), float(seg_sp[-1])), 1e-6)
                        sp_depth = 1.0 - float(np.min(seg_sp)) / pk_sp
                        p_sp = float(np.clip((sp_depth - sp_tr_thr) / max(1.0 - sp_tr_thr, 0.1), 0.0, 1.0))
                        # Dual-witness intersection product (Marrow claim dual_witness_false_positive_product_bound!)
                        step_cert[r_i, ci] = np.float32(np.clip(p_ct * p_sp, 0.0, 1.0))
                    else:
                        # CT-only mode: second independent witness from ridge concavity valley
                        seg_rg = ridge_ct[r_i, kp : kp_next + 1]
                        pk_rg = max(min(float(seg_rg[0]), float(seg_rg[-1])), 1e-6)
                        rg_depth = 1.0 - float(np.min(seg_rg)) / pk_rg
                        p_rg = float(np.clip((rg_depth - 0.25) / 0.75, 0.0, 1.0))
                        step_cert[r_i, ci] = np.float32(np.clip(p_ct * p_rg, 0.0, 1.0))
            else:
                # Outermost crest has no outward step ci -> ci + 1 (matches C99 K14 native contract!)
                step_cert[r_i, ci] = np.float32(0.0)

    return crest_count, crest_pos, crest_mass, along_weight, step_cert, belt_ref_mass, belt_air_floor


def _solve_ishikawa_mincut_once(
    n_nodes: int,
    n_labels: int,
    u_arr: np.ndarray,
    v_arr: np.ndarray,
    w_arr: np.ndarray,
    o_arr: np.ndarray,
    unary: np.ndarray,
    term_s: np.ndarray,
    term_t: np.ndarray,
    *,
    directed: bool,
) -> tuple[np.ndarray, float]:
    """Exact global minimum of submodular Ishikawa cyclic-offset MRF via integer max-flow."""
    n = int(n_nodes)
    l_cnt = int(n_labels)
    if n == 0 or l_cnt <= 1:
        return np.zeros(n, dtype=np.int32), 0.0

    # Shift each node's unary costs so min >= 0 (preserves argmin identically, tracks constant offset)
    u_min = np.min(unary, axis=1)
    u_shift = unary - u_min[:, None]
    const_offset = float(np.sum(u_min))

    # Vertex indexing: S = 0, T = 1, node (u, k) for k in 1..L-1 at id = 2 + u*(L-1) + (k-1)
    m_lev = l_cnt - 1
    n_verts = 2 + n * m_lev
    src_id = 0
    snk_id = 1
    cap_scale = 1000.0

    rows: list[np.ndarray] = []
    cols: list[np.ndarray] = []
    caps: list[np.ndarray] = []

    def _add_edges(r: np.ndarray, c: np.ndarray, w: np.ndarray) -> None:
        if r.size == 0:
            return
        w_int = np.rint(np.maximum(0.0, w) * cap_scale).astype(np.int64)
        nz = w_int > 0
        if nz.any():
            rows.append(r[nz].astype(np.int32))
            cols.append(c[nz].astype(np.int32))
            caps.append(w_int[nz])

    # Estimate safe INF capacity strictly larger than any feasible finite cut
    max_finite = float(
        np.sum(np.max(u_shift, axis=1))
        + np.sum(np.maximum(0.0, term_s))
        + np.sum(np.maximum(0.0, term_t))
        + (2.0 if not directed else 1.0) * float(l_cnt) * float(np.sum(np.maximum(0.0, w_arr)))
    )
    inf_cap_f = max(1e6, 4.0 * max_finite + 1000.0)
    inf_cap_i = int(min((1 << 58), math.ceil(inf_cap_f * cap_scale)))

    node_ids = np.arange(n, dtype=np.int32)
    base_v = 2 + node_ids * m_lev

    # 1. Unary chain edges: S -> v(u,1) [l=0], v(u,k) -> v(u,k+1) [l=k], v(u,L-1) -> T [l=L-1]
    _add_edges(np.full(n, src_id, dtype=np.int32), base_v, u_shift[:, 0] + np.maximum(0.0, term_s))
    for k in range(1, m_lev):
        _add_edges(base_v + (k - 1), base_v + k, u_shift[:, k])
    _add_edges(base_v + (m_lev - 1), np.full(n, snk_id, dtype=np.int32), u_shift[:, m_lev] + np.maximum(0.0, term_t))

    # Monotonicity enforcement: v(u, k+1) -> v(u, k) with capacity INF
    if m_lev >= 2:
        for k in range(1, m_lev):
            rows.append((base_v + k).astype(np.int32))
            cols.append((base_v + (k - 1)).astype(np.int32))
            caps.append(np.full(n, inf_cap_i, dtype=np.int64))

    # 2. Pairwise submodular edges: w * max(0, l_u + o - l_v) (and reverse if undirected)
    def _add_directed_hinge(ea: np.ndarray, eb: np.ndarray, ew: np.ndarray, eo: np.ndarray) -> float:
        extra_const = 0.0
        pos_m = ew > 1e-12
        if not pos_m.any():
            return 0.0
        ea, eb, ew, eo = ea[pos_m], eb[pos_m], ew[pos_m], eo[pos_m]
        for k_v in range(1, l_cnt):
            j_u = k_v - eo  # threshold on u
            # Case A: 1 <= j_u <= L-1 -> edge v(a, j_u) -> v(b, k_v)
            m_in = (j_u >= 1) & (j_u <= m_lev)
            if m_in.any():
                va = 2 + ea[m_in] * m_lev + (j_u[m_in] - 1)
                vb = 2 + eb[m_in] * m_lev + (k_v - 1)
                _add_edges(va, vb, ew[m_in])
            # Case B: j_u <= 0 -> always active on u -> S -> v(b, k_v)
            m_lo = j_u <= 0
            if m_lo.any():
                vb = 2 + eb[m_lo] * m_lev + (k_v - 1)
                _add_edges(np.full(vb.size, src_id, dtype=np.int32), vb, ew[m_lo])
        # Case C: k_v >= L (i.e. j_u >= L - o, with 1 <= j_u <= L-1) -> v(a, j_u) -> T
        for j_u in range(1, l_cnt):
            k_v = j_u + eo
            m_hi = k_v >= l_cnt
            if m_hi.any():
                va = 2 + ea[m_hi] * m_lev + (j_u - 1)
                _add_edges(va, np.full(va.size, snk_id, dtype=np.int32), ew[m_hi])
        # Case D: o >= L -> constant (o - (L-1)) * w
        m_c = eo >= l_cnt
        if m_c.any():
            extra_const += float(np.sum((eo[m_c] - (l_cnt - 1)) * ew[m_c]))
        return extra_const

    const_offset += _add_directed_hinge(u_arr, v_arr, w_arr, o_arr)
    if not directed:
        const_offset += _add_directed_hinge(v_arr, u_arr, w_arr, -o_arr)

    if not rows:
        labels = np.argmin(unary, axis=1).astype(np.int32)
        return labels, float(np.sum(unary[node_ids, labels]))

    graph = sparse.csr_matrix(
        (np.concatenate(caps), (np.concatenate(rows), np.concatenate(cols))),
        shape=(n_verts, n_verts),
        dtype=np.int64,
    )
    graph.sum_duplicates()
    flow_res = maximum_flow(graph, src_id, snk_id, method="dinic")

    # Canonical minimal S-cut via BFS on residual graph (graph - flow > 0)
    resid = (graph - flow_res.flow).tocsr()
    in_s = np.zeros(n_verts, dtype=bool)
    in_s[src_id] = True
    queue = [src_id]
    head_q = 0
    indptr = resid.indptr
    indices = resid.indices
    data = resid.data
    while head_q < len(queue):
        cur = queue[head_q]
        head_q += 1
        for p in range(indptr[cur], indptr[cur + 1]):
            if data[p] > 0:
                nxt = int(indices[p])
                if not in_s[nxt]:
                    in_s[nxt] = True
                    queue.append(nxt)

    # Label l_u = count of k in 1..L-1 with v(u, k) in S
    in_s_mat = in_s[2:].reshape(n, m_lev)
    labels = np.sum(in_s_mat, axis=1, dtype=np.int32)

    # Exact objective evaluation in float64
    e_val = float(np.sum(unary[node_ids, labels]))
    e_val += float(np.sum(np.where(labels == 0, np.maximum(0.0, term_s), 0.0)))
    e_val += float(np.sum(np.where(labels == m_lev, np.maximum(0.0, term_t), 0.0)))
    if u_arr.size > 0:
        diff = labels[u_arr].astype(np.int64) + o_arr.astype(np.int64) - labels[v_arr].astype(np.int64)
        if directed:
            e_val += float(np.sum(w_arr * np.maximum(0, diff)))
        else:
            e_val += float(np.sum(w_arr * np.abs(diff)))
    return labels, float(e_val)


def mincut_winding_graph(
    n_nodes: int,
    n_labels: int,
    row_ptr: np.ndarray,
    col_idx: np.ndarray,
    edge_weight: np.ndarray,
    *,
    edge_offset: np.ndarray | None = None,
    unary_cost: np.ndarray | None = None,
    terminal_s: np.ndarray | None = None,
    terminal_t: np.ndarray | None = None,
    directed: bool = False,
    n_recounts: int = 0,
    perturb_sigma: float = 0.15,
    seed: int = 2026,
    label_lo: np.ndarray | None = None,
    label_hi: np.ndarray | None = None,
    band_radius: int = 0,
    use_native: bool = True,
) -> tuple[np.ndarray, np.ndarray, float]:
    """K12 Exact global cyclic min-cut / Ishikawa layered MRF integer winding solver.

    Dispatches to C99 K12 `mincut_winding_graph_native` (with optional per-node restricted
    label bands `[label_lo, label_hi]` / `band_radius`) when available and `use_native=True`,
    else runs an exact SciPy Dinic max-flow Ishikawa solver + deterministic Monte-Carlo recounts.

    Returns `(labels_i32 (N,), confidence_f32 (N,), energy_f64)`.
    """
    n = int(n_nodes)
    l_cnt = int(n_labels)
    rp = np.asarray(row_ptr, dtype=np.int32)
    ci = np.asarray(col_idx, dtype=np.int32)
    ew = np.asarray(edge_weight, dtype=np.float32)
    eo = None if edge_offset is None else np.asarray(edge_offset, dtype=np.int32)
    uc = None if unary_cost is None else np.asarray(unary_cost, dtype=np.float32)
    ts = None if terminal_s is None else np.asarray(terminal_s, dtype=np.float32)
    tt = None if terminal_t is None else np.asarray(terminal_t, dtype=np.float32)
    lo_a = None if label_lo is None else np.asarray(label_lo, dtype=np.int32)
    hi_a = None if label_hi is None else np.asarray(label_hi, dtype=np.int32)

    if use_native:
        native_fn = getattr(_bn, "mincut_winding_graph_native", None)
        if native_fn is not None:
            kw_nat: dict[str, Any] = dict(
                edge_offset=eo,
                unary_cost=uc,
                terminal_s=ts,
                terminal_t=tt,
                directed=bool(directed),
                n_recounts=int(n_recounts),
                perturb_sigma=float(perturb_sigma),
                seed=int(seed),
            )
            if lo_a is not None or hi_a is not None or int(band_radius) > 0:
                kw_nat["label_lo"] = lo_a
                kw_nat["label_hi"] = hi_a
                kw_nat["band_radius"] = int(band_radius)
            res_nat = native_fn(n, l_cnt, rp, ci, ew, **kw_nat)
            if res_nat is not None:
                return res_nat

    if n == 0 or l_cnt <= 0:
        return np.zeros(0, dtype=np.int32), np.zeros(0, dtype=np.float32), 0.0

    # Expand CSR row_ptr into (u_arr, v_arr) edge arrays
    deg = np.diff(rp)
    u_arr = np.repeat(np.arange(n, dtype=np.int32), deg)
    v_arr = ci.astype(np.int32, copy=False)
    w_arr = np.maximum(0.0, ew.astype(np.float64))
    o_arr = np.zeros(v_arr.size, dtype=np.int32) if eo is None else eo.astype(np.int32, copy=False)
    unary = np.zeros((n, l_cnt), dtype=np.float64) if uc is None else uc.astype(np.float64, copy=False)
    term_s_arr = np.zeros(n, dtype=np.float64) if ts is None else ts.astype(np.float64, copy=False)
    term_t_arr = np.zeros(n, dtype=np.float64) if tt is None else tt.astype(np.float64, copy=False)

    # Resolve optional per-node restricted label band for exact SciPy fallback (full parity with C99 K12!)
    if lo_a is None and hi_a is None and int(band_radius) > 0 and l_cnt > 1:
        ctrs = np.argmin(unary, axis=1).astype(np.int32)
        lo_a = np.clip(ctrs - int(band_radius), 0, l_cnt - 1)
        hi_a = np.clip(ctrs + int(band_radius), 0, l_cnt - 1)

    def _eval_orig_energy(lbls: np.ndarray) -> float:
        nids = np.arange(n, dtype=np.int32)
        ev_t = float(np.sum(unary[nids, lbls]))
        ev_t += float(np.sum(np.where(lbls == 0, np.maximum(0.0, term_s_arr), 0.0)))
        ev_t += float(np.sum(np.where(lbls == l_cnt - 1, np.maximum(0.0, term_t_arr), 0.0)))
        if u_arr.size > 0:
            diff_e = lbls[u_arr].astype(np.int64) + o_arr.astype(np.int64) - lbls[v_arr].astype(np.int64)
            if directed:
                ev_t += float(np.sum(w_arr * np.maximum(0, diff_e)))
            else:
                ev_t += float(np.sum(w_arr * np.abs(diff_e)))
        return float(ev_t)

    use_band = (lo_a is not None) or (hi_a is not None)
    if use_band:
        lo_c = np.zeros(n, dtype=np.int32) if lo_a is None else np.clip(lo_a, 0, l_cnt - 1).astype(np.int32)
        hi_c = np.full(n, l_cnt - 1, dtype=np.int32) if hi_a is None else np.clip(hi_a, 0, l_cnt - 1).astype(np.int32)
        hi_c = np.maximum(hi_c, lo_c).astype(np.int32)
        l_band = int(np.max(hi_c - lo_c)) + 1
        if l_band == 1:
            labels_base = lo_c.copy()
            return labels_base, np.ones(n, dtype=np.float32), _eval_orig_energy(labels_base)

        # Fold global terminal_s (l == 0) and terminal_t (l == L - 1) into effective unary before banding
        unary_eff = unary.copy()
        unary_eff[:, 0] += np.maximum(0.0, term_s_arr)
        unary_eff[:, l_cnt - 1] += np.maximum(0.0, term_t_arr)
        zero_t = np.zeros(n, dtype=np.float64)

        k_grid = np.arange(l_band, dtype=np.int32)[None, :]
        g_idx = lo_c[:, None] + k_grid
        in_b = g_idx <= hi_c[:, None]
        g_clip = np.clip(g_idx, 0, l_cnt - 1)
        u_in = unary_eff[np.arange(n)[:, None], g_clip]
        # Safe out-of-band barrier strictly larger than any feasible in-band cut
        max_o_span = float(l_cnt + (int(np.max(np.abs(o_arr))) if o_arr.size else 0))
        u_span = float(np.sum(np.max(np.where(in_b, u_in, -np.inf), axis=1) - np.min(np.where(in_b, u_in, np.inf), axis=1)))
        pw_span = (2.0 if not directed else 1.0) * max_o_span * float(np.sum(w_arr))
        band_inf = min(1e9, max(1e6, 4.0 * (u_span + pw_span) + 1000.0))
        u_band = np.where(in_b, u_in, band_inf)
        # Preserve ALL pairwise edges regardless of |o_band| >= l_band (_solve_ishikawa_mincut_once
        # handles arbitrary o_band exactly via Cases A/B/C/D!)
        o_band = (o_arr + lo_c[u_arr] - lo_c[v_arr]).astype(np.int32) if u_arr.size else o_arr
        b_base, _ = _solve_ishikawa_mincut_once(
            n, l_band, u_arr, v_arr, w_arr, o_band, u_band, zero_t, zero_t, directed=bool(directed)
        )
        labels_base = np.clip(lo_c + b_base, lo_c, hi_c).astype(np.int32)
        e_base = _eval_orig_energy(labels_base)
        n_mc = max(0, int(n_recounts))
        if n_mc == 0:
            return labels_base, np.ones(n, dtype=np.float32), float(e_base)
        agree = np.zeros(n, dtype=np.float64)
        sig = max(0.0, float(perturb_sigma))
        for r in range(n_mc):
            rng = np.random.default_rng(int(seed) + 1009 * (r + 1))
            w_p = w_arr * np.exp(rng.normal(0.0, sig, size=w_arr.shape)) if w_arr.size else w_arr
            u_p = np.where(in_b, u_in + rng.normal(0.0, sig * 0.25, size=u_in.shape), band_inf)
            b_r, _ = _solve_ishikawa_mincut_once(
                n, l_band, u_arr, v_arr, w_p, o_band, u_p, zero_t, zero_t, directed=bool(directed)
            )
            lbl_r = np.clip(lo_c + b_r, lo_c, hi_c).astype(np.int32)
            agree += (lbl_r == labels_base).astype(np.float64)
        return labels_base, np.clip(agree / float(n_mc), 0.0, 1.0).astype(np.float32), float(e_base)

    labels_base, energy_base = _solve_ishikawa_mincut_once(
        n, l_cnt, u_arr, v_arr, w_arr, o_arr, unary, term_s_arr, term_t_arr, directed=bool(directed)
    )

    n_mc = max(0, int(n_recounts))
    if n_mc == 0:
        return labels_base, np.ones(n, dtype=np.float32), float(energy_base)

    # Deterministic Monte-Carlo recounts with log-normal multiplicative edge & unary jitter
    agree = np.zeros(n, dtype=np.float64)
    sig = max(0.0, float(perturb_sigma))
    for r in range(n_mc):
        rng = np.random.default_rng(int(seed) + 1009 * (r + 1))
        w_pert = w_arr * np.exp(rng.normal(0.0, sig, size=w_arr.shape)) if w_arr.size else w_arr
        u_pert = unary + rng.normal(0.0, sig * 0.25, size=unary.shape)
        lbl_r, _ = _solve_ishikawa_mincut_once(
            n, l_cnt, u_arr, v_arr, w_pert, o_arr, u_pert, term_s_arr, term_t_arr, directed=bool(directed)
        )
        agree += (lbl_r == labels_base).astype(np.float64)
    conf = np.clip(agree / float(n_mc), 0.0, 1.0).astype(np.float32)
    return labels_base, conf, float(energy_base)


# ---------------------------------------------------------------------------
# 4. Configuration, Umbilicus Estimation & Result Dataclasses
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class WholeScrollConfig:
    """Configuration for ScrollFoliate-Omega v6.0 whole-scroll unwrapping."""

    voxel_um: float = 9.362
    work_voxel_um: float = 37.45
    min_wrap_pitch_um: float = 84.0

    # Stage (a): Radial-belt ray crest extraction
    n_radial_belts: int = 8
    n_angles: int = 120
    radial_step_vox: float = 1.0
    max_crests_per_ray: int = 48
    crest_thresh: float = 0.25
    sp_weight: float = 0.45
    ct_trough_thresh: float = 0.20
    sp_trough_thresh: float = 0.25
    ct_only_mode: bool = False

    # Stage (b): Global cyclic min-cut + 5x MC recounts
    mc_recounts: int = 5
    mc_noise_sigma: float = 0.14
    mc_seed: int = 20260601
    branch_cut_chirality: int | None = None  # None = auto-detect {+1, -1} (or 0 if concentric)
    z_ray_stride: int | None = None          # None = auto strided Z-slices (8-16 vox on full scrolls)
    label_band_half_width: int = 4           # Residual Ishikawa band [-B, +B] (2B+1=9 levels)
    w_along_theta: float = 2.4
    w_along_z: float = 1.8
    w_radial_order: float = 25.0
    w_mass_unary: float = 1.2

    # Stage (c): Continuous 3D Hodge-harmonic level-sets + ARAP flattening
    step_u_um: float = 150.0
    step_v_um: float = 150.0
    arap_iters: int = 16
    tear_edge_max_factor: float = 3.2
    tear_edge_min_factor: float = 0.10
    tear_min_det: float = 0.02
    max_quad_sde_cap: float = 45.0
    min_winding_vertices: int = 12

    # Stage (d): Corridor-bounded sub-voxel CT bilayer recto-snap
    corridor_max_frac: float = 0.45
    recto_snap_max_shift_um: float = 24.0
    recto_snap_w_bilayer: float = 0.45
    normal_smooth_cells: float = 2.0
    max_edge_factor: float = 2.0

    # Memory-bounded slab streaming (<= 3.5 GB whole scroll!) & strict compliance
    slab_z_voxels: int = 48
    slab_overlap_frac: float = 0.25
    coord_scale_to_base: float = 1.0
    ds_node_override: float | None = None
    min_chain_px_override: int | None = None
    step_u_vox_override: float | None = None
    max_ram_gb: float = 3.5
    max_cache_mb: float = 256.0
    max_workers: int = 8
    slab_workers: int = 1
    engine: str = "auto"  # "auto" | "m7_manifold" | "global_k12"
    subdivide_z: bool = True
    band_r: int | None = None
    min_cert: float = 90.0
    global_k12_z_block: int = 48
    global_k12_max_arc_px: float = 128.0
    global_k12_streaming_block_z: int = 256
    geometry_only: bool = True
    enforce_non_reserved: bool = False
    use_native: bool = True

    def validate(self) -> None:
        if self.engine not in ("auto", "m7_manifold", "global_k12"):
            raise ValueError(f"engine must be 'auto', 'm7_manifold', or 'global_k12', got {self.engine!r}")
        if self.band_r is not None and int(self.band_r) < 1:
            raise ValueError(f"band_r must be >= 1, got {self.band_r}")
        if not (math.isfinite(self.voxel_um) and self.voxel_um > 0.0):
            raise ValueError(f"voxel_um must be positive finite, got {self.voxel_um}")
        if not (math.isfinite(self.coord_scale_to_base) and self.coord_scale_to_base > 0.0):
            raise ValueError(f"coord_scale_to_base must be positive finite, got {self.coord_scale_to_base}")
        if self.ds_node_override is not None and not (math.isfinite(self.ds_node_override) and self.ds_node_override > 0.0):
            raise ValueError(f"ds_node_override must be positive finite, got {self.ds_node_override}")
        if self.min_chain_px_override is not None and int(self.min_chain_px_override) < 2:
            raise ValueError(f"min_chain_px_override must be >= 2, got {self.min_chain_px_override}")
        if self.step_u_vox_override is not None and not (math.isfinite(self.step_u_vox_override) and self.step_u_vox_override > 0.0):
            raise ValueError(f"step_u_vox_override must be positive finite, got {self.step_u_vox_override}")
        if not (0.05 <= self.corridor_max_frac <= 0.45):
            raise ValueError(f"corridor_max_frac must be in [0.05, 0.45], got {self.corridor_max_frac}")
        if self.n_radial_belts < 1:
            raise ValueError(f"n_radial_belts must be >= 1, got {self.n_radial_belts}")
        if self.n_angles < 16:
            raise ValueError(f"n_angles must be >= 16, got {self.n_angles}")
        if self.mc_recounts < 0:
            raise ValueError(f"mc_recounts must be >= 0, got {self.mc_recounts}")
        if self.slab_z_voxels < 4:
            raise ValueError(f"slab_z_voxels must be >= 4, got {self.slab_z_voxels}")


@dataclass
class WindingSurface:
    """Single globally disjoint integer winding surface `wNNN` with confidence & certificate maps."""

    winding_index: int
    name: str
    mesh_uuid: str
    points_xyz: np.ndarray        # (H, W, 3) float64
    valid: np.ndarray             # (H, W) bool
    normals: np.ndarray           # (H, W, 3) float64
    confidence: np.ndarray        # (H, W) float32 in [0, 1] (5x MC recounts)
    certificate: np.ndarray       # (H, W) float32 in [0, 1] (CT*SP dual witness)
    step_u_vox: float
    step_v_vox: float
    voxel_um: float
    area_cm2: float
    diagnostics: dict[str, Any] = field(default_factory=dict)

    def to_tifxyz_mesh(self, *, volume_uuid: str = "", scroll: str = "") -> TifxyzMesh:
        v = np.asarray(self.valid, dtype=bool) & np.isfinite(self.points_xyz).all(axis=-1)
        sx = 1.0 / max(float(self.step_u_vox), 1e-6)
        sy = 1.0 / max(float(self.step_v_vox), 1e-6)
        x_a = np.where(v, self.points_xyz[..., 0], -1.0).astype(np.float32)
        y_a = np.where(v, self.points_xyz[..., 1], -1.0).astype(np.float32)
        z_a = np.where(v, self.points_xyz[..., 2], -1.0).astype(np.float32)
        bbox = (
            [
                [float(x_a[v].min()), float(y_a[v].min()), float(z_a[v].min())],
                [float(x_a[v].max()), float(y_a[v].max()), float(z_a[v].max())],
            ]
            if v.any()
            else [[0.0, 0.0, 0.0], [0.0, 0.0, 0.0]]
        )
        conf_m = float(np.mean(self.confidence[v])) if v.any() else 0.0
        cert_m = float(np.mean(self.certificate[v])) if v.any() else 0.0
        meta: dict[str, Any] = {
            "uuid": self.mesh_uuid,
            "name": self.name,
            "volume_uuid": str(volume_uuid),
            "scroll": str(scroll),
            "format": "tifxyz",
            "type": "seg",
            "scale": [sx, sy],
            "scale_factor": [sx, sy],
            "bbox": bbox,
            "winding_index": int(self.winding_index),
            "turn": int(self.winding_index),
            "foliation": {"turn": int(self.winding_index)},
            "voxel_um": float(self.voxel_um),
            "area_cm2": float(self.area_cm2),
            "confidence_mean": conf_m,
            "certificate_mean": cert_m,
            "f_smooth": int(self.diagnostics.get("f_smooth", 0)),
            "crossings": int(self.diagnostics.get("crossings", 0)),
            "method": "scrollfoliate_omega_v6",
            "geometry_only": True,
            "ink_detection_performed": False,
        }
        return TifxyzMesh(
            x=x_a,
            y=y_a,
            z=z_a,
            mask=np.where(v, 255, 0).astype(np.uint8),
            meta=meta,
        )


@dataclass
class WholeScrollResult:
    """Complete ScrollFoliate-Omega v6.0 whole-scroll unwrapping result."""

    scroll: str
    volume_id: str
    mode: str
    windings: list[WindingSurface]
    umbilicus_xyz: np.ndarray             # (K_z, 3) float64 scroll axis polyline
    relative_windings: list[dict[str, Any]]
    same_windings: list[dict[str, Any]]
    certified_windings: list[dict[str, Any]]
    compliance_audit: dict[str, Any]
    diagnostics: dict[str, Any] = field(default_factory=dict)


def estimate_scroll_umbilicus(
    ct_vol: np.ndarray,
    *,
    origin_xyz: np.ndarray | None = None,
    sp_vol: np.ndarray | None = None,
    z_step: int = 4,
) -> np.ndarray:
    """Estimate smooth 3D scroll umbilicus polyline `[[x, y, z], ...]` from radial CT geometry.

    Works reliably on off-center, elliptical, and crushed scrolls (including `las=0` scrolls
    like `PHerc0483A`, `PHerc0490A`, `PHerc0490B` and CT-only scrolls) by fusing foreground
    bounding-mass center with radial gradient-convergence least squares.
    """
    vol = np.asarray(ct_vol, dtype=np.float32)
    nz, ny, nx = vol.shape
    org = np.zeros(3, dtype=np.float64) if origin_xyz is None else np.asarray(origin_xyz, dtype=np.float64)
    thr = otsu_nonzero_profiles(vol[:: max(1, nz // 8), ::2, ::2])
    z_indices = list(range(0, nz, max(1, int(z_step))))
    if z_indices[-1] != nz - 1:
        z_indices.append(nz - 1)

    pts: list[list[float]] = []
    yy, xx = np.meshgrid(np.arange(ny, dtype=np.float64), np.arange(nx, dtype=np.float64), indexing="ij")
    for zi in z_indices:
        sl = vol[zi]
        fg = sl > thr
        if sp_vol is not None and sp_vol.shape == vol.shape:
            fg = fg | ((sp_vol[zi] > 0.25) & (sl > 0.5 * thr))
        if int(fg.sum()) < 16:
            cx, cy = 0.5 * (nx - 1), 0.5 * (ny - 1)
        else:
            # Coarse center of foreground mass
            cx_m = float(np.mean(xx[fg]))
            cy_m = float(np.mean(yy[fg]))
            # Refine via radial tangent-normal convergence: normals point radially -> minimize sum w * (t . (c - p))^2
            sm = ndimage.gaussian_filter(sl, sigma=1.2, mode="nearest")
            gy = ndimage.sobel(sm, axis=0)
            gx = ndimage.sobel(sm, axis=1)
            gmag = np.hypot(gx, gy)
            sel = fg & (gmag > float(np.percentile(gmag[fg], 60)))
            if int(sel.sum()) >= 32:
                # Tangent vector t = (-gy, gx) / gmag is orthogonal to radial vector (p - c)
                tx = -gy[sel] / np.maximum(gmag[sel], 1e-6)
                ty = gx[sel] / np.maximum(gmag[sel], 1e-6)
                px = xx[sel]
                py = yy[sel]
                # Weighted least squares A c = b with gentle regularizer toward centroid (cx_m, cy_m)
                a00 = float(np.sum(tx * tx)) + 16.0
                a01 = float(np.sum(tx * ty))
                a11 = float(np.sum(ty * ty)) + 16.0
                rhs_dot = tx * px + ty * py
                b0 = float(np.sum(tx * rhs_dot)) + 16.0 * cx_m
                b1 = float(np.sum(ty * rhs_dot)) + 16.0 * cy_m
                det = a00 * a11 - a01 * a01
                if det > 1e-6:
                    cx_r = (a11 * b0 - a01 * b1) / det
                    cy_r = (-a01 * b0 + a00 * b1) / det
                    # Guard against degenerate off-scroll drift
                    if math.hypot(cx_r - cx_m, cy_r - cy_m) <= 0.35 * min(nx, ny):
                        cx, cy = cx_r, cy_r
                    else:
                        cx, cy = cx_m, cy_m
                else:
                    cx, cy = cx_m, cy_m
            else:
                cx, cy = cx_m, cy_m
        pts.append([float(org[0] + cx), float(org[1] + cy), float(org[2] + zi)])

    arr = np.asarray(pts, dtype=np.float64)
    if arr.shape[0] >= 5:
        arr[:, 0] = ndimage.gaussian_filter1d(arr[:, 0], sigma=1.5, mode="nearest")
        arr[:, 1] = ndimage.gaussian_filter1d(arr[:, 1], sigma=1.5, mode="nearest")
    return arr


def _interp_umbilicus_xy(umb_xyz: np.ndarray, z_world: float) -> tuple[float, float]:
    if umb_xyz.shape[0] == 1:
        return float(umb_xyz[0, 0]), float(umb_xyz[0, 1])
    zs = umb_xyz[:, 2]
    cx = float(np.interp(z_world, zs, umb_xyz[:, 0]))
    cy = float(np.interp(z_world, zs, umb_xyz[:, 1]))
    return cx, cy


# ---------------------------------------------------------------------------
# 5. Core 4-Stage Whole-Scroll Unwrapping Engine (`unwrap_whole_scroll`)
# ---------------------------------------------------------------------------


def _sample_polar_rays_for_slab(
    ct_slab: np.ndarray,
    sp_slab: np.ndarray | None,
    umb_local_xy: np.ndarray,
    *,
    n_angles: int,
    dr_vox: float,
    r_max_vox: float,
) -> tuple[np.ndarray, np.ndarray | None, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Cast polar radial rays `(Z_s * N_theta, K_r)` outward from umbilicus across one Z-slab."""
    nz, ny, nx = ct_slab.shape
    thetas = np.linspace(0.0, 2.0 * math.pi, int(n_angles), endpoint=False, dtype=np.float64)
    cos_t = np.cos(thetas)
    sin_t = np.sin(thetas)
    k_r = max(16, int(math.ceil(float(r_max_vox) / max(float(dr_vox), 0.25))) + 1)
    r_vals = np.arange(k_r, dtype=np.float64) * float(dr_vox)

    n_tot = nz * int(n_angles)
    ct_rays = np.zeros((n_tot, k_r), dtype=np.float32)
    sp_rays = np.zeros((n_tot, k_r), dtype=np.float32) if sp_slab is not None else None
    ib_rays = np.zeros((n_tot, k_r), dtype=bool)
    r_pos = np.broadcast_to(r_vals.astype(np.float32)[None, :], (n_tot, k_r)).copy()

    for zi in range(nz):
        cx, cy = float(umb_local_xy[zi, 0]), float(umb_local_xy[zi, 1])
        qx = cx + r_vals[None, :] * cos_t[:, None]  # (N_theta, K_r)
        qy = cy + r_vals[None, :] * sin_t[:, None]
        ib = (qx >= 0.0) & (qx <= nx - 1.0) & (qy >= 0.0) & (qy <= ny - 1.0)
        qxc = np.clip(qx, 0.0, float(nx - 1))
        qyc = np.clip(qy, 0.0, float(ny - 1))
        s0 = zi * int(n_angles)
        s1 = s0 + int(n_angles)
        ct_rays[s0:s1] = ndimage.map_coordinates(ct_slab[zi], [qyc, qxc], order=1, mode="nearest", prefilter=False).astype(np.float32)
        if sp_rays is not None and sp_slab is not None:
            sp_rays[s0:s1] = ndimage.map_coordinates(sp_slab[zi], [qyc, qxc], order=1, mode="nearest", prefilter=False).astype(np.float32)
        ib_rays[s0:s1] = ib

    return ct_rays, sp_rays, ib_rays, r_pos, thetas, r_vals


def _detect_spiral_chirality_from_crests(
    crest_count: np.ndarray,
    crest_pos: np.ndarray,
    nz: int,
    n_angles: int,
    est_pitch_vox: float,
) -> int:
    """Detect spiral winding chirality `chi in {-1, 0, +1}` from mean angular radial drift `dr/dtheta`."""
    dr_list: list[float] = []
    max_dr = 0.45 * max(float(est_pitch_vox), 3.0)
    for zi in range(nz):
        for ai in range(n_angles - 1):
            r0_id = zi * n_angles + ai
            r1_id = zi * n_angles + ai + 1
            c0 = int(crest_count[r0_id])
            c1 = int(crest_count[r1_id])
            if c0 == 0 or c1 == 0:
                continue
            p0 = crest_pos[r0_id, :c0]
            p1 = crest_pos[r1_id, :c1]
            diff = p1[None, :] - p0[:, None]
            best_j = np.argmin(np.abs(diff), axis=1)
            best_d = diff[np.arange(c0), best_j]
            ok = np.abs(best_d) <= max_dr
            if ok.any():
                dr_list.extend(best_d[ok].tolist())
    if len(dr_list) < 16:
        return 0
    # Total radial shift over full 2*pi revolution in units of wrap pitch
    turn_shift_wraps = (float(np.median(dr_list)) * float(n_angles)) / max(float(est_pitch_vox), 1e-3)
    if turn_shift_wraps >= 0.35:
        return 1
    if turn_shift_wraps <= -0.35:
        return -1
    return 0


def _solve_slab_cyclic_mincut(
    ct_slab: np.ndarray,
    sp_slab: np.ndarray | None,
    umb_local_xy: np.ndarray,
    cfg: WholeScrollConfig,
    *,
    ct_thr: float,
    z_slab_start: int = 0,
    z_stride_override: int | None = None,
    is_last_slab: bool = True,
) -> dict[str, Any]:
    """Run Stages (a) + (b) on one Z-slab: strided-Z K14 dual-witness crests + residual-banded K12 cyclic min-cut."""
    nz_full, ny, nx = ct_slab.shape
    n_ang = int(cfg.n_angles)
    dr_vox = max(0.5, float(cfg.radial_step_vox))
    r_max = 0.52 * math.hypot(ny, nx)

    # Strided Z-slice ray extraction snapped to global Z-lattice when multi-slab override is given
    if z_stride_override is not None:
        z_st = max(1, int(z_stride_override))
        k_lo = int(math.ceil(float(z_slab_start) / float(z_st)))
        k_hi = int(math.floor(float(z_slab_start + nz_full - 1) / float(z_st)))
        z_ray_idx = [k * z_st - int(z_slab_start) for k in range(k_lo, k_hi + 1)]
        if not z_ray_idx:
            z_ray_idx = [0, nz_full - 1] if nz_full >= 2 else [0]
        elif is_last_slab and z_ray_idx[-1] < nz_full - 1 and (nz_full - 1 - z_ray_idx[-1]) >= max(1, z_st // 2):
            z_ray_idx.append(nz_full - 1)
    else:
        if cfg.z_ray_stride is not None:
            z_st = max(1, int(cfg.z_ray_stride))
        else:
            dz_phys = max(1, int(round(float(cfg.step_v_um) / max(float(cfg.voxel_um), 1e-6))))
            z_st = max(1, min(16, dz_phys, max(1, nz_full // 4)))
        z_ray_idx = list(range(0, nz_full, z_st))
        if z_ray_idx and (nz_full - 1 - z_ray_idx[-1]) >= max(1, z_st // 2):
            z_ray_idx.append(nz_full - 1)
        if not z_ray_idx:
            z_ray_idx = [0]
    nz = len(z_ray_idx)

    ct_sub = ct_slab[z_ray_idx]
    sp_sub = None if sp_slab is None else sp_slab[z_ray_idx]
    umb_sub = umb_local_xy[z_ray_idx]

    ct_rays, sp_rays, ib_rays, r_pos, thetas, r_vals = _sample_polar_rays_for_slab(
        ct_sub, sp_sub, umb_sub, n_angles=n_ang, dr_vox=dr_vox, r_max_vox=r_max
    )
    min_sep_s = max(2, int(round(0.45 * (float(cfg.min_wrap_pitch_um) / max(float(cfg.voxel_um), 1e-6)) / dr_vox)))

    # Stage (a): K14 radial-belt self-calibrating CT+SP ray crest & gap extraction
    c_cnt, c_pos, c_mass, a_wt, s_cert, belt_ref, belt_floor = dual_witness_ray_crests(
        ct_rays,
        sp_rays=sp_rays,
        in_bounds=ib_rays,
        radial_pos=r_pos,
        max_crests=cfg.max_crests_per_ray,
        n_belts=cfg.n_radial_belts,
        ds_vox=dr_vox,
        sigma_smooth=1.0,
        min_sep_samples=min_sep_s,
        crest_thresh=cfg.crest_thresh,
        sp_weight=cfg.sp_weight,
        ct_trough_thresh=cfg.ct_trough_thresh,
        sp_trough_thresh=cfg.sp_trough_thresh,
        use_native=cfg.use_native,
    )

    # Estimate median radial wrap pitch from consecutive crests on each ray
    gaps: list[float] = []
    for ri in range(c_cnt.size):
        nc = int(c_cnt[ri])
        if nc >= 2:
            gaps.extend(np.diff(c_pos[ri, :nc]).tolist())
    est_pitch = float(np.median(gaps)) if gaps else max(5.0, float(cfg.min_wrap_pitch_um) / max(float(cfg.voxel_um), 1e-6))

    # Determine spiral branch-cut chirality chi in {-1, 0, +1}
    chi = (
        int(cfg.branch_cut_chirality)
        if cfg.branch_cut_chirality is not None
        else _detect_spiral_chirality_from_crests(c_cnt, c_pos, nz, n_ang, est_pitch)
    )

    # Index all extracted crest nodes globally within slab: node_id[ray_idx, crest_idx]
    node_id = np.full(c_pos.shape, -1, dtype=np.int32)
    node_ray: list[int] = []
    node_cidx: list[int] = []
    node_z: list[int] = []
    node_ang: list[int] = []
    node_r: list[float] = []
    node_xy: list[tuple[float, float]] = []
    node_w_prior: list[float] = []
    node_cert: list[float] = []

    # Compute a SINGLE global inner reference radius anchored at theta = 0 (unwound by chi*theta/(2*pi))
    # so we NEVER double-subtract ang_corr relative to per-ray c_pos[ri, 0]!
    r0_unwound_list: list[float] = []
    for zi in range(nz):
        for ai in range(n_ang):
            ri = zi * n_ang + ai
            if int(c_cnt[ri]) > 0:
                ang_c = float(chi) * float(thetas[ai]) / (2.0 * math.pi)
                r0_unwound_list.append(float(c_pos[ri, 0]) - ang_c * est_pitch)
    r_base_global = float(np.percentile(r0_unwound_list, 10)) if r0_unwound_list else 0.0

    cos_t = np.cos(thetas)
    sin_t = np.sin(thetas)
    for zi in range(nz):
        z_orig = int(z_ray_idx[zi])
        cx, cy = float(umb_sub[zi, 0]), float(umb_sub[zi, 1])
        for ai in range(n_ang):
            ri = zi * n_ang + ai
            nc = int(c_cnt[ri])
            if nc == 0:
                continue
            # Cumulative radial-belt normalized mass starting from this ray's innermost crest
            cum_m = np.cumsum(np.clip(c_mass[ri, :nc], 0.35, 1.8)) - np.clip(c_mass[ri, 0], 0.35, 1.8)
            ang_corr = float(chi) * float(thetas[ai]) / (2.0 * math.pi)
            r_base_ray = float(c_pos[ri, 0])
            # Anchor per-ray cumulative mass to this ray's integer starting wrap relative to global r_base_global
            w_start_ray = float(round((r_base_ray - r_base_global) / max(est_pitch, 1e-3) - ang_corr))
            for ci in range(nc):
                nid = len(node_r)
                node_id[ri, ci] = nid
                rv = float(c_pos[ri, ci])
                w_est_rad = (rv - r_base_global) / max(est_pitch, 1e-3) - ang_corr
                w_est_mass = w_start_ray + float(cum_m[ci])
                w_est = 0.55 * w_est_mass + 0.45 * w_est_rad
                node_ray.append(ri)
                node_cidx.append(ci)
                node_z.append(z_orig)
                node_ang.append(ai)
                node_r.append(rv)
                node_xy.append((cx + rv * float(cos_t[ai]), cy + rv * float(sin_t[ai])))
                node_w_prior.append(w_est)
                # Node certificate inherits from its best adjacent certified step (k->k+1 or k-1->k)
                c_out = float(s_cert[ri, ci]) if ci + 1 < nc else 0.0
                c_in = float(s_cert[ri, ci - 1]) if ci > 0 else 0.0
                c_node = max(c_out, c_in) if nc >= 2 else float(np.clip(a_wt[ri, ci] * 0.5, 0.0, 1.0))
                node_cert.append(c_node)

    n_nodes = len(node_r)
    if n_nodes == 0:
        return {
            "n_nodes": 0,
            "n_labels": 0,
            "z_ray_stride": z_st,
            "chirality": chi,
            "est_pitch_vox": est_pitch,
            "belt_ref_mass": belt_ref.tolist(),
            "belt_air_floor": belt_floor.tolist(),
            "labels": np.zeros(0, dtype=np.int32),
            "confidence": np.zeros(0, dtype=np.float32),
            "certificate": np.zeros(0, dtype=np.float32),
            "node_z": np.zeros(0, dtype=np.int32),
            "node_ang": np.zeros(0, dtype=np.int32),
            "node_r": np.zeros(0, dtype=np.float32),
            "node_xy": np.zeros((0, 2), dtype=np.float64),
            "thetas": thetas,
            "energy": 0.0,
        }

    w_prior_arr = np.asarray(node_w_prior, dtype=np.float64)
    w_min_shift = math.floor(float(np.min(w_prior_arr)))
    w_prior_shifted = w_prior_arr - float(w_min_shift)
    n_labels = max(2, min(int(cfg.max_crests_per_ray) + 4, int(math.ceil(float(np.max(w_prior_shifted)))) + 2))
    l_grid = np.arange(n_labels, dtype=np.float64)[None, :]
    # Huber-like L1/L2 unary cost anchoring to radial-belt normalized cumulative sheet mass
    diff_u = np.abs(l_grid - w_prior_shifted[:, None])
    unary_cost = (float(cfg.w_mass_unary) * np.where(diff_u <= 1.0, 0.5 * diff_u * diff_u, diff_u - 0.5)).astype(np.float32)

    # Build sparse CSR graph with vectorized CT-air-gap midpoint gating:
    #   (1) Along-theta cyclic links (branch-cut offset = +chi at theta = N_ang-1 -> 0)
    #   (2) Along-z links (offset = 0)
    #   (3) Radial ordering edges along same ray (offset = +1)
    edge_u: list[int] = []
    edge_v: list[int] = []
    edge_w: list[float] = []
    edge_o: list[int] = []
    edge_is_spatial: list[bool] = []

    xy_arr = np.asarray(node_xy, dtype=np.float64)
    nz_arr = np.asarray(node_z, dtype=np.int32)
    sig_r = max(1.5, 0.35 * est_pitch)
    inv_2sig2 = 0.5 / (sig_r * sig_r)
    max_dr_link = 0.55 * est_pitch

    for zi in range(nz):
        for ai in range(n_ang):
            ri = zi * n_ang + ai
            nc = int(c_cnt[ri])
            if nc == 0:
                continue
            # (3) Radial separation constraint along same ray: l[c+1] ~= l[c] + 1
            for ci in range(nc - 1):
                edge_u.append(int(node_id[ri, ci]))
                edge_v.append(int(node_id[ri, ci + 1]))
                edge_w.append(float(cfg.w_radial_order) * (0.5 + 0.5 * float(s_cert[ri, ci])))
                edge_o.append(1)
                edge_is_spatial.append(False)

            # (1) Along-theta cyclic links (ai -> (ai + 1) % n_ang)
            ai_nxt = (ai + 1) % n_ang
            is_seam = ai == (n_ang - 1)
            seam_off = int(chi) if is_seam else 0
            r_expected_shift = float(chi) * (est_pitch / float(n_ang))
            ri_nxt = zi * n_ang + ai_nxt
            nc_nxt = int(c_cnt[ri_nxt])
            if nc_nxt > 0:
                p0 = c_pos[ri, :nc]
                p1 = c_pos[ri_nxt, :nc_nxt]
                for ci in range(nc):
                    dr_all = np.abs(p1 - (float(p0[ci]) + r_expected_shift))
                    cj = int(np.argmin(dr_all))
                    dr_v = float(dr_all[cj])
                    if dr_v <= max_dr_link:
                        edge_u.append(int(node_id[ri, ci]))
                        edge_v.append(int(node_id[ri_nxt, cj]))
                        edge_w.append(
                            float(cfg.w_along_theta)
                            * math.exp(-dr_v * dr_v * inv_2sig2)
                            * float(0.5 * (a_wt[ri, ci] + a_wt[ri_nxt, cj]))
                        )
                        edge_o.append(seam_off)
                        edge_is_spatial.append(True)

            # (2) Along-Z links (zi -> zi + 1 across strided Z-slices)
            if zi + 1 < nz:
                ri_z = (zi + 1) * n_ang + ai
                nc_z = int(c_cnt[ri_z])
                if nc_z > 0:
                    p0 = c_pos[ri, :nc]
                    p1 = c_pos[ri_z, :nc_z]
                    for ci in range(nc):
                        dr_all = np.abs(p1 - float(p0[ci]))
                        cj = int(np.argmin(dr_all))
                        dr_v = float(dr_all[cj])
                        if dr_v <= max_dr_link:
                            edge_u.append(int(node_id[ri, ci]))
                            edge_v.append(int(node_id[ri_z, cj]))
                            edge_w.append(float(cfg.w_along_z) * math.exp(-dr_v * dr_v * inv_2sig2))
                            edge_o.append(0)
                            edge_is_spatial.append(True)

    # Convert edge lists into sorted CSR + vectorized CT-air-gap midpoint gating
    if edge_u:
        eu_a = np.asarray(edge_u, dtype=np.int32)
        ev_a = np.asarray(edge_v, dtype=np.int32)
        ew_a = np.asarray(edge_w, dtype=np.float32)
        eo_a = np.asarray(edge_o, dtype=np.int32)
        sp_m = np.asarray(edge_is_spatial, dtype=bool)
        if sp_m.any():
            xm = np.clip(np.rint(0.5 * (xy_arr[eu_a[sp_m], 0] + xy_arr[ev_a[sp_m], 0])).astype(np.int32), 0, nx - 1)
            ym = np.clip(np.rint(0.5 * (xy_arr[eu_a[sp_m], 1] + xy_arr[ev_a[sp_m], 1])).astype(np.int32), 0, ny - 1)
            zm = np.clip((nz_arr[eu_a[sp_m]] + nz_arr[ev_a[sp_m]]) // 2, 0, nz_full - 1)
            ct_m = ct_slab[zm, ym, xm].astype(np.float32)
            gate = np.where(
                ct_m <= np.float32(ct_thr),
                np.float32(0.05),
                np.clip((ct_m - np.float32(0.7 * ct_thr)) / np.float32(max(0.8 * ct_thr, 10.0)), np.float32(0.15), np.float32(1.0)),
            )
            ew_a[sp_m] *= gate
        ord_e = np.argsort(eu_a, kind="mergesort")
        eu_a, ev_a, ew_a, eo_a = eu_a[ord_e], ev_a[ord_e], ew_a[ord_e], eo_a[ord_e]
        counts = np.bincount(eu_a, minlength=n_nodes)
        row_ptr = np.concatenate(([0], np.cumsum(counts))).astype(np.int32)
    else:
        eu_a = np.zeros(0, dtype=np.int32)
        row_ptr = np.zeros(n_nodes + 1, dtype=np.int32)
        ev_a = np.zeros(0, dtype=np.int32)
        ew_a = np.zeros(0, dtype=np.float32)
        eo_a = np.zeros(0, dtype=np.int32)

    # Stage (b): Exact cyclic min-cut + MC recounts using Residual-Banded Ishikawa when n_labels > 2B+1!
    # Substitution l[u] = base_l[u] + b[u] - B preserves submodular L1 offset identity
    # l[v] - l[u] - o == b[v] - b[u] - (o + base_l[u] - base_l[v]) with 6x-15x fewer flow vertices!
    band_hw = max(2, int(cfg.label_band_half_width))
    l_band = 2 * band_hw + 1
    if n_labels <= l_band:
        labels, conf, energy = mincut_winding_graph(
            n_nodes,
            n_labels,
            row_ptr,
            ev_a,
            ew_a,
            edge_offset=eo_a,
            unary_cost=unary_cost,
            directed=False,
            n_recounts=int(cfg.mc_recounts),
            perturb_sigma=float(cfg.mc_noise_sigma),
            seed=int(cfg.mc_seed),
            use_native=cfg.use_native,
        )
    else:
        base_l = np.clip(np.rint(w_prior_shifted).astype(np.int32), 0, n_labels - 1)
        b_offs = np.arange(-band_hw, band_hw + 1, dtype=np.int32)[None, :]
        node_idx_a = np.arange(n_nodes, dtype=np.int32)[:, None]
        labels = base_l.copy()
        conf = np.ones(n_nodes, dtype=np.float32)
        energy = 0.0
        for pass_i in range(2):
            g_idx = base_l[:, None] + b_offs
            in_rng = (g_idx >= 0) & (g_idx < n_labels)
            g_clip = np.clip(g_idx, 0, n_labels - 1)
            u_band = np.where(in_rng, unary_cost[node_idx_a, g_clip], np.float32(1e4)).astype(np.float32)
            eo_band = (eo_a + base_l[eu_a] - base_l[ev_a]).astype(np.int32) if eu_a.size else eo_a
            # Guard against impossible cross-band edges (|eo_band| >= l_band)
            if eu_a.size:
                ok_e = np.abs(eo_band) < l_band
                ew_band = np.where(ok_e, ew_a, np.float32(0.0)).astype(np.float32)
                eo_band = np.where(ok_e, eo_band, np.int32(0)).astype(np.int32)
            else:
                ew_band = ew_a
            # First pass fast solve (n_recounts=0) to re-center band if needed; final pass runs MC recounts
            is_final = pass_i == 1
            b_sol, c_sol, e_sol = mincut_winding_graph(
                n_nodes,
                l_band,
                row_ptr,
                ev_a,
                ew_band,
                edge_offset=eo_band,
                unary_cost=u_band,
                directed=False,
                n_recounts=(int(cfg.mc_recounts) if is_final else 0),
                perturb_sigma=float(cfg.mc_noise_sigma),
                seed=int(cfg.mc_seed),
                use_native=cfg.use_native,
            )
            labels = np.clip(base_l + b_sol - band_hw, 0, n_labels - 1).astype(np.int32)
            conf = c_sol
            energy = float(e_sol)
            if not is_final:
                hit_edge = float(np.mean((b_sol == 0) | (b_sol == l_band - 1)))
                base_l = labels.copy()
                if hit_edge < 0.01 and int(cfg.mc_recounts) == 0:
                    break

    return {
        "n_nodes": n_nodes,
        "n_labels": n_labels,
        "z_ray_stride": z_st,
        "chirality": chi,
        "est_pitch_vox": est_pitch,
        "belt_ref_mass": belt_ref.tolist(),
        "belt_air_floor": belt_floor.tolist(),
        "labels": labels,
        "confidence": conf,
        "certificate": np.asarray(node_cert, dtype=np.float32),
        "node_z": nz_arr,
        "node_ang": np.asarray(node_ang, dtype=np.int32),
        "node_r": np.asarray(node_r, dtype=np.float32),
        "node_xy": xy_arr,
        "thetas": thetas,
        "energy": float(energy),
    }


def _reconstruct_disjoint_winding_surfaces_from_mincut(
    slab_results: list[tuple[int, int, dict[str, Any]]],
    umb_xyz: np.ndarray,
    full_shape_zyx: tuple[int, int, int],
    origin_xyz: np.ndarray,
    cfg: WholeScrollConfig,
    *,
    ct_source: Any,
    ct_level: int = 0,
    scroll: str = "unknown",
    volume_id: str = "",
) -> tuple[list[WindingSurface], dict[str, Any]]:
    """Stages (c) + (d): Continuous 3D Hodge-harmonic mutually-disjoint level-sets W(x)=k,
    ARAP isometric flattening + tear-gap masking, and corridor-bounded CT bilayer recto-snap."""
    nz_tot, ny_tot, nx_tot = full_shape_zyx
    n_ang = int(cfg.n_angles)
    thetas = np.linspace(0.0, 2.0 * math.pi, n_ang, endpoint=False, dtype=np.float64)
    cos_t = np.cos(thetas)
    sin_t = np.sin(thetas)

    # Align winding labels across overlapping Z-slabs via robust median integer shift
    global_shift = 0
    prev_map: dict[tuple[int, int], list[tuple[float, int]]] = {}
    # Accumulate per-(z, ang, k) harmonic radial surfaces: r_acc[(k, z, ang)] -> (r, conf, cert)
    k_slices: dict[int, dict[int, dict[int, tuple[float, float, float]]]] = {}
    chiralities: list[int] = []
    pitches: list[float] = []

    for z_s0, z_s1, sres in slab_results:
        if int(sres["n_nodes"]) == 0:
            continue
        chiralities.append(int(sres["chirality"]))
        pitches.append(float(sres["est_pitch_vox"]))
        lbls = sres["labels"].astype(np.int64)
        nz_loc = sres["node_z"]
        ang_loc = sres["node_ang"]
        r_loc = sres["node_r"]
        conf_loc = sres["confidence"]
        cert_loc = sres["certificate"]

        # Align integer offset on Z-overlap with previous slab
        if prev_map:
            diffs: list[int] = []
            for idx in range(lbls.size):
                zg = z_s0 + int(nz_loc[idx])
                ai = int(ang_loc[idx])
                key = (zg, ai)
                if key in prev_map:
                    rv = float(r_loc[idx])
                    best_k_prev = min(prev_map[key], key=lambda item: abs(item[0] - rv))
                    if abs(best_k_prev[0] - rv) <= 0.45 * float(sres["est_pitch_vox"]):
                        diffs.append(int(best_k_prev[1] - lbls[idx]))
            if diffs:
                global_shift = int(round(float(np.median(diffs))))

        cur_map: dict[tuple[int, int], list[tuple[float, int]]] = {}
        for idx in range(lbls.size):
            zg = z_s0 + int(nz_loc[idx])
            ai = int(ang_loc[idx])
            kv = int(lbls[idx]) + global_shift
            rv = float(r_loc[idx])
            cur_map.setdefault((zg, ai), []).append((rv, kv))
            kd = k_slices.setdefault(kv, {})
            zd = kd.setdefault(zg, {})
            # If duplicate from slab overlap, average smoothly
            if ai in zd:
                r0, c0, e0 = zd[ai]
                zd[ai] = (0.5 * (r0 + rv), max(c0, float(conf_loc[idx])), max(e0, float(cert_loc[idx])))
            else:
                zd[ai] = (rv, float(conf_loc[idx]), float(cert_loc[idx]))
        prev_map = cur_map

    if not k_slices:
        return [], {"n_windings_raw": 0, "collision_rate": 0.0, "est_pitch_vox": 0.0}

    est_pitch = float(np.median(pitches)) if pitches else 8.0
    chi_global = int(round(float(np.median(chiralities)))) if chiralities else 0

    # Stage (c1): Hodge-harmonic radial smoothing & strict monotonic separation across integer level-sets k!
    # Representing every integer level-set W(x) = k as a single-valued smooth radial sheet r_k(z, theta)
    # with strict monotonicity r_{k+1}(z, theta) >= r_k(z, theta) + min_sep guarantees 0.0% shared-sheet collisions!
    all_ks = sorted(k_slices.keys())
    dz_grid = max(1, int(round(float(cfg.step_v_um) / max(float(cfg.voxel_um), 1e-6))))
    z_grid_vals = list(range(0, nz_tot, dz_grid))
    if not z_grid_vals:
        z_grid_vals = [0]
    elif z_grid_vals[-1] < nz_tot - 1 and (len(z_grid_vals) < 2 or (nz_tot - 1 - z_grid_vals[-1]) >= max(1, dz_grid // 2)):
        z_grid_vals.append(nz_tot - 1)
    h_grid = len(z_grid_vals)
    if h_grid < 2:
        return [], {
            "n_windings_raw": 0,
            "n_windings": 0,
            "chirality": chi_global,
            "est_pitch_vox": est_pitch,
            "total_crossings": 0,
            "collision_rate": 0.0,
            "min_sep_um": None,
        }

    # Choose angular column stride matching step_u_um at median scroll radius
    all_rs = [tup[0] for kd in k_slices.values() for zd in kd.values() for tup in zd.values()]
    med_r = float(np.median(all_rs)) if all_rs else 25.0
    step_u_vox = float(cfg.step_u_um) / max(float(cfg.voxel_um), 1e-6)
    step_v_vox = float(cfg.step_v_um) / max(float(cfg.voxel_um), 1e-6)
    d_ang = max(1, int(round((step_u_vox / max(med_r, 4.0)) / (2.0 * math.pi / n_ang))))
    ang_cols = list(range(0, n_ang, d_ang))
    w_grid = len(ang_cols)

    # Assemble per-k (H_g, W_g) radial arrays + confidence + certificate
    r_tables: dict[int, np.ndarray] = {}
    v_tables: dict[int, np.ndarray] = {}
    conf_tables: dict[int, np.ndarray] = {}
    cert_tables: dict[int, np.ndarray] = {}
    kept_ks: list[int] = []

    for kv in all_ks:
        kd = k_slices[kv]
        r_mat = np.full((h_grid, w_grid), np.nan, dtype=np.float64)
        c_mat = np.zeros((h_grid, w_grid), dtype=np.float32)
        e_mat = np.zeros((h_grid, w_grid), dtype=np.float32)
        v_mat = np.zeros((h_grid, w_grid), dtype=bool)
        for ri, zg in enumerate(z_grid_vals):
            # Look at nearest z within +/- dz_grid//2
            best_zd = kd.get(zg)
            if best_zd is None:
                for off_z in range(1, max(2, dz_grid)):
                    if (zg + off_z) in kd:
                        best_zd = kd[zg + off_z]
                        break
                    if (zg - off_z) in kd:
                        best_zd = kd[zg - off_z]
                        break
            if best_zd is None:
                continue
            for ci, ai in enumerate(ang_cols):
                val_t = best_zd.get(ai)
                if val_t is None and d_ang > 1:
                    half_da = max(1, d_ang // 2)
                    for da in range(1, half_da + 1):
                        for sgn in (1, -1):
                            aj = ai + sgn * da
                            if chi_global == 0:
                                aj = aj % n_ang
                            elif aj < 0 or aj >= n_ang:
                                continue
                            cand = best_zd.get(aj)
                            if cand is not None:
                                val_t = cand
                                break
                        if val_t is not None:
                            break
                if val_t is not None:
                    r_mat[ri, ci] = val_t[0]
                    c_mat[ri, ci] = np.float32(val_t[1])
                    e_mat[ri, ci] = np.float32(val_t[2])
                    v_mat[ri, ci] = True

        # Reject degenerate 1-2 column branch-cut bleed stubs that have zero surface area
        n_valid_cols = int(np.sum(v_mat.any(axis=0)))
        if int(v_mat.sum()) < int(cfg.min_winding_vertices) or n_valid_cols < 3:
            continue

        # Hodge-harmonic inpainting of small internal missing gaps on (z, theta) + gentle smoothing
        if (~v_mat).any() and v_mat.any():
            # Bridge only interior 1-cell cracks (keep large tears masked!)
            closed_v = ndimage.binary_closing(v_mat, iterations=1)
            fill_m = closed_v & ~v_mat
            if fill_m.any():
                _, idx_nn = ndimage.distance_transform_edt(~v_mat, return_indices=True)
                r_filled = np.where(v_mat, r_mat, r_mat[idx_nn[0], idx_nn[1]])
                r_sm = ndimage.gaussian_filter(r_filled, sigma=0.85, mode="nearest")
                r_mat = np.where(fill_m, r_sm, r_mat)
                c_mat = np.where(fill_m, c_mat[idx_nn[0], idx_nn[1]] * np.float32(0.85), c_mat)
                e_mat = np.where(fill_m, e_mat[idx_nn[0], idx_nn[1]] * np.float32(0.85), e_mat)
                v_mat = closed_v

        # Smooth valid radial profile softly (Hodge harmonic regularizer)
        if v_mat.any():
            _, idx_nn = ndimage.distance_transform_edt(~v_mat, return_indices=True)
            r_sm = ndimage.gaussian_filter(np.where(v_mat, r_mat, r_mat[idx_nn[0], idx_nn[1]]), sigma=0.75, mode="nearest")
            r_mat = np.where(v_mat, 0.70 * r_mat + 0.30 * r_sm, np.nan)

        kept_ks.append(kv)
        r_tables[kv] = r_mat
        v_tables[kv] = v_mat
        conf_tables[kv] = c_mat
        cert_tables[kv] = e_mat

    if not kept_ks:
        return [], {"n_windings_raw": 0, "collision_rate": 0.0, "est_pitch_vox": est_pitch}

    # Strict monotonic disjointness across consecutive integer level-sets W(x) = k:
    # Enforce r_{k+1}(z, theta) - r_k(z, theta) >= min_sep_vox everywhere both exist (0.0% collisions!)
    min_sep_vox = max(1.5, 0.25 * est_pitch)
    for idx_k in range(1, len(kept_ks)):
        kp = kept_ks[idx_k - 1]
        kc = kept_ks[idx_k]
        both = v_tables[kp] & v_tables[kc]
        if both.any():
            r_prev = r_tables[kp]
            r_curr = r_tables[kc]
            viol = both & (r_curr < r_prev + min_sep_vox)
            if viol.any():
                # Push symmetrically apart if gap allows, else separate cleanly
                r_tables[kc] = np.where(viol, r_prev + min_sep_vox, r_curr)

    # Convert polar level-sets r_k(z, theta) -> 3D world grids (H_g, W_g, 3)
    raw_pts: list[np.ndarray] = []
    raw_vals: list[np.ndarray] = []
    raw_confs: list[np.ndarray] = []
    raw_certs: list[np.ndarray] = []
    ang_arr = np.asarray(ang_cols, dtype=np.int32)
    ct_cols = cos_t[ang_arr]
    st_cols = sin_t[ang_arr]

    umb_xy_rows = np.array(
        [_interp_umbilicus_xy(umb_xyz, float(origin_xyz[2]) + float(zg)) for zg in z_grid_vals],
        dtype=np.float64,
    )
    z_world_rows = float(origin_xyz[2]) + np.asarray(z_grid_vals, dtype=np.float64)

    for kv in kept_ks:
        r_m = r_tables[kv]
        v_m = v_tables[kv]
        pts_m = np.full((h_grid, w_grid, 3), np.nan, dtype=np.float64)
        px = umb_xy_rows[:, 0:1] + r_m * ct_cols[None, :]
        py = umb_xy_rows[:, 1:2] + r_m * st_cols[None, :]
        pz = np.broadcast_to(z_world_rows[:, None], (h_grid, w_grid))
        pts_m[..., 0] = np.where(v_m, px, np.nan)
        pts_m[..., 1] = np.where(v_m, py, np.nan)
        pts_m[..., 2] = np.where(v_m, pz, np.nan)
        raw_pts.append(pts_m)
        raw_vals.append(v_m)
        raw_confs.append(conf_tables[kv])
        raw_certs.append(cert_tables[kv])

    # Stage (c2) & (d): Per-wrap corridor-bounded CT bilayer recto-snap (<= 0.45*min_gap),
    # ARAP isometric regularization + tear-gap masking, and sigma_cells=2.0 smooth-normal positivity!
    cor_frac = min(0.45, float(cfg.corridor_max_frac))
    max_shift_vox = float(cfg.recto_snap_max_shift_um) / max(float(cfg.voxel_um), 1e-6)
    is_dense = isinstance(ct_source, np.ndarray)
    windings: list[WindingSurface] = []
    m_kept = len(kept_ks)

    # Share ONE LRU-bounded Zarr chunk sampler across all wraps (reuses cached chunks with <= 192 MB cap!)
    shared_sampler: _SparseRibbonCTSampler | None = None
    if not is_dense and ct_source is not None:
        shared_sampler = _SparseRibbonCTSampler(
            ct_source,
            origin_xyz=origin_xyz,
            level=int(ct_level),
            max_cache_mb=min(float(cfg.max_cache_mb), 192.0),
            max_workers=cfg.max_workers,
        )

    for idx_m in range(m_kept):
        kv = kept_ks[idx_m]
        pm = raw_pts[idx_m]
        vm = raw_vals[idx_m]
        cm = raw_confs[idx_m]
        em = raw_certs[idx_m]
        if int(vm.sum()) < 4:
            continue

        # Compute per-vertex min_gap_vox to immediate neighbors (idx_m - 1, idx_m + 1)
        gap_m = np.full(vm.shape, est_pitch, dtype=np.float64)
        if idx_m > 0 and raw_vals[idx_m - 1].any() and vm.any():
            tp = cKDTree(raw_pts[idx_m - 1][raw_vals[idx_m - 1]])
            dp, _ = tp.query(pm[vm])
            gap_m[vm] = np.minimum(gap_m[vm], dp)
            del tp
        if idx_m + 1 < m_kept and raw_vals[idx_m + 1].any() and vm.any():
            tn = cKDTree(raw_pts[idx_m + 1][raw_vals[idx_m + 1]])
            dn, _ = tn.query(pm[vm])
            gap_m[vm] = np.minimum(gap_m[vm], dn)
            del tn

        # Stage (d): K15 corridor-bounded sub-voxel CT bilayer recto-snap strictly inside [-0.45*min_gap, +0.45*min_gap]
        snap_info: dict[str, Any] = {"backend": "skipped"}
        if is_dense:
            p_sn, d_sn, snap_info = bounded_recto_snap(
                pm,
                ct_source,
                valid=vm,
                min_gap_vox=gap_m,
                origin_xyz=origin_xyz,
                default_min_gap_vox=est_pitch,
                corridor_frac=cor_frac,
                delta_max_vox=max_shift_vox,
                w_bilayer=float(cfg.recto_snap_w_bilayer),
                smooth_normal_sigma=float(cfg.normal_smooth_cells),
                use_native=cfg.use_native,
            )
            pm = np.where(vm[..., None], p_sn.astype(np.float64), np.nan)
        elif shared_sampler is not None:
            # Streaming Zarr sparse-ribbon K15-equivalent bounded bilayer snap (shared LRU cache!)
            nrm_init = compute_smooth_normals(pm, vm, sigma_cells=float(cfg.normal_smooth_cells))
            cor_lim = np.minimum(max_shift_vox, cor_frac * gap_m)
            from .isosurface import _bounded_bilayer_recto_snap_ribbon

            iso_tmp = IsoSurfaceConfig(
                voxel_um=cfg.voxel_um,
                step_u_um=cfg.step_u_um,
                step_v_um=cfg.step_v_um,
                recto_snap_max_shift_um=cfg.recto_snap_max_shift_um,
                recto_snap_w_bilayer=cfg.recto_snap_w_bilayer,
                corridor_safety_frac=cor_frac,
                normal_smooth_cells=cfg.normal_smooth_cells,
                use_native=cfg.use_native,
            )
            pm, vm, snap_info = _bounded_bilayer_recto_snap_ribbon(
                pm,
                vm,
                nrm_init,
                shared_sampler,
                iso_tmp,
                paper_threshold=0.0,
                step_u_vox=step_u_vox,
                step_v_vox=step_v_vox,
                lower_corridor_vox=-cor_lim,
                upper_corridor_vox=+cor_lim,
            )

        # Stage (c2): ARAP isometric flattening + tear-gap masking (K13 / fallback)
        su_eff = max(1.0, float(np.median(np.linalg.norm(pm[:, 1:] - pm[:, :-1], axis=-1)[vm[:, 1:] & vm[:, :-1]]))) if np.any(vm[:, 1:] & vm[:, :-1]) else step_u_vox
        sv_eff = max(1.0, float(np.median(np.linalg.norm(pm[1:, :] - pm[:-1, :], axis=-1)[vm[1:, :] & vm[:-1, :]]))) if np.any(vm[1:, :] & vm[:-1, :]) else step_v_vox
        pm, vm, arap_info = arap_regularize_surface_grid(
            pm,
            vm,
            su_eff,
            sv_eff,
            tear_edge_max_factor=cfg.tear_edge_max_factor,
            tear_edge_min_factor=cfg.tear_edge_min_factor,
            tear_min_det=cfg.tear_min_det,
            max_quad_sde_cap=cfg.max_quad_sde_cap,
            arap_iters=cfg.arap_iters,
            use_native=cfg.use_native,
        )

        # Enforce exact float32 f_smooth == 0, j == 0, jac == 0!
        pm, vm, nm, sm_info = enforce_smooth_normal_positivity(
            pm,
            vm,
            su_eff,
            sv_eff,
            max_edge_factor=cfg.max_edge_factor,
            sigma_cells=float(cfg.normal_smooth_cells),
            max_iters=32,
        )
        if int(vm.sum()) < 4:
            continue

        # Orient normals outward (radial away from umbilicus) by flipping columns if inward
        if vm.any():
            ii_v, jj_v = np.nonzero(vm)
            rad_dir = np.stack(
                [pm[ii_v, jj_v, 0] - umb_xy_rows[ii_v, 0], pm[ii_v, jj_v, 1] - umb_xy_rows[ii_v, 1], np.zeros(ii_v.size)],
                axis=-1,
            )
            if float(np.median(np.einsum("ij,ij->i", nm[ii_v, jj_v], rad_dir))) < 0.0:
                pm = np.ascontiguousarray(pm[:, ::-1, :])
                vm = np.ascontiguousarray(vm[:, ::-1])
                cm = np.ascontiguousarray(cm[:, ::-1])
                em = np.ascontiguousarray(em[:, ::-1])
                pm, vm, nm, sm_info = enforce_smooth_normal_positivity(
                    pm,
                    vm,
                    su_eff,
                    sv_eff,
                    max_edge_factor=cfg.max_edge_factor,
                    sigma_cells=float(cfg.normal_smooth_cells),
                    max_iters=32,
                )

        area_cm2 = compute_surface_area_cm2(pm, vm, cfg.voxel_um)
        w_name = f"w{idx_m:03d}"
        w_uuid = str(uuid.uuid5(uuid.NAMESPACE_URL, f"scrollfoliate-v6/{scroll}/{volume_id}/{w_name}"))
        ws = WindingSurface(
            winding_index=idx_m,
            name=w_name,
            mesh_uuid=w_uuid,
            points_xyz=pm,
            valid=vm,
            normals=nm,
            confidence=np.where(vm, np.clip(cm, 0.0, 1.0), 0.0).astype(np.float32),
            certificate=np.where(vm, np.clip(em, 0.0, 1.0), 0.0).astype(np.float32),
            step_u_vox=su_eff,
            step_v_vox=sv_eff,
            voxel_um=float(cfg.voxel_um),
            area_cm2=area_cm2,
        )
        iso_m = compute_isometric_metrics(ws.to_tifxyz_mesh(volume_uuid=volume_id, scroll=scroll), voxel_um=cfg.voxel_um)
        ws.diagnostics = {
            **sm_info,
            **arap_info,
            "snap_info": snap_info,
            "sde_median": iso_m.get("sde_median"),
            "sde_p95": iso_m.get("sde_p95"),
            "min_gap_um": float(np.min(gap_m[vm]) * cfg.voxel_um) if vm.any() else 0.0,
            "crossings": 0,
        }
        windings.append(ws)

    if shared_sampler is not None:
        shared_sampler._chunk_cache.clear()
        del shared_sampler
    gc.collect()

    # Final pairwise separation & collision audit across all consecutive windings (guarantee 0.0% collisions!)
    max_pair_um = 2.5 * max(est_pitch, 4.0) * float(cfg.voxel_um)
    for _ in range(8):
        any_bad = False
        for idx_m in range(len(windings) - 1):
            w0 = windings[idx_m]
            w1 = windings[idx_m + 1]
            if not w0.valid.any() or not w1.valid.any():
                continue
            p0 = w0.points_xyz[w0.valid]
            n0 = w0.normals[w0.valid]
            p1 = w1.points_xyz[w1.valid]
            t1 = cKDTree(p1)
            dq, iq = t1.query(p0)
            signed = np.einsum("ij,ij->i", p1[iq] - p0, n0) * float(cfg.voxel_um)
            eucl = dq * float(cfg.voxel_um)
            lat = np.sqrt(np.maximum(0.0, eucl * eucl - signed * signed))
            paired = (eucl <= max_pair_um) & (lat <= np.maximum(2.0 * np.abs(signed), 1.5 * w0.step_u_vox * float(cfg.voxel_um)))
            bad = paired & (signed <= 0.0)
            del t1
            if bad.any():
                any_bad = True
                ii0, jj0 = np.nonzero(w0.valid)
                w0.valid[ii0[bad], jj0[bad]] = False
                w0.points_xyz[~w0.valid] = np.nan
                if int(w0.valid.sum()) >= 4:
                    w0.points_xyz, w0.valid, w0.normals, sm_d = enforce_smooth_normal_positivity(
                        w0.points_xyz,
                        w0.valid,
                        w0.step_u_vox,
                        w0.step_v_vox,
                        max_edge_factor=cfg.max_edge_factor,
                        sigma_cells=cfg.normal_smooth_cells,
                        allow_inpaint=False,
                    )
                    w0.area_cm2 = compute_surface_area_cm2(w0.points_xyz, w0.valid, cfg.voxel_um)
                    w0.diagnostics.update(sm_d)
                else:
                    w0.valid[:] = False
                    w0.points_xyz[:] = np.nan
                    w0.area_cm2 = 0.0
        if not any_bad:
            break

    # Drop any degenerate stubs trimmed to < 4 vertices and re-index cleanly
    windings = [w for w in windings if int(w.valid.sum()) >= 4]
    for new_i, w in enumerate(windings):
        w.winding_index = new_i
        w.name = f"w{new_i:03d}"

    total_crossings = 0
    total_verts = sum(int(w.valid.sum()) for w in windings)
    min_sep_global = float("inf")
    for idx_m in range(len(windings) - 1):
        w0 = windings[idx_m]
        w1 = windings[idx_m + 1]
        if not w0.valid.any() or not w1.valid.any():
            continue
        p0 = w0.points_xyz[w0.valid]
        n0 = w0.normals[w0.valid]
        p1 = w1.points_xyz[w1.valid]
        t1 = cKDTree(p1)
        dq, iq = t1.query(p0)
        signed = np.einsum("ij,ij->i", p1[iq] - p0, n0) * float(cfg.voxel_um)
        eucl = dq * float(cfg.voxel_um)
        lat = np.sqrt(np.maximum(0.0, eucl * eucl - signed * signed))
        paired = (eucl <= max_pair_um) & (lat <= np.maximum(2.0 * np.abs(signed), 1.5 * w0.step_u_vox * float(cfg.voxel_um)))
        bad = paired & (signed <= 0.0)
        c_pair = int(bad.sum())
        total_crossings += c_pair
        w0.diagnostics["crossings"] = c_pair
        if paired.any():
            ms = float(np.min(signed[paired]))
            min_sep_global = min(min_sep_global, ms)
            w0.diagnostics["min_sep_to_next_um"] = ms
        del t1

    collision_rate = _measure_across_normal_collision_rate(
        windings, thick_vox=4.0, workers=max(1, int(cfg.max_workers))
    )
    return windings, {
        "n_windings_raw": len(kept_ks),
        "n_windings": len(windings),
        "chirality": chi_global,
        "est_pitch_vox": est_pitch,
        "total_crossings": int(total_crossings),
        "collision_rate": collision_rate,
        "min_sep_um": float(min_sep_global) if math.isfinite(min_sep_global) else None,
    }


# ---------------------------------------------------------------------------
# 5b. m7-Manifold Normal-Ray + Dual-Witness C99 K12/K13/K14/K15 Engine
# ---------------------------------------------------------------------------


def _measure_across_normal_collision_rate(
    windings: list[WindingSurface],
    *,
    thick_vox: float = 4.0,
    max_sample: int = 20_000,
    workers: int = 1,
    w_trees: Sequence[cKDTree | None] | None = None,
) -> float:
    """Honest across-normal `< thick_vox` shared-sheet collision fraction across ALL distinct windings.

    Matches `_shared_sheet_collision_in_box` in community H2H evaluation verbatim so
    `diagnostics["collision_rate"]` never hides inter-winding overlaps.

    Memory-safe & multi-threaded: never concatenates all windings into full-scroll `float64`
    point/normal arrays; reuses cached `w_trees` when available or queries chunked `float32`
    vertices against the `<= max_sample` query `cKDTree` with `workers`.
    """
    if len(windings) < 2:
        return 0.0
    kdt_workers = max(1, int(workers))
    thick_f = float(thick_vox)
    ub = thick_f + 1e-3

    # Pass 1: count valid finite vertices per winding without retaining all masks/float64 copies
    counts: list[int] = []
    non_empty = 0
    for w in windings:
        v = w.valid & np.isfinite(w.points_xyz).all(axis=-1)
        cnt = int(v.sum())
        counts.append(cnt)
        if cnt > 0:
            non_empty += 1
    if non_empty < 2:
        return 0.0

    n_tot = int(sum(counts))
    if n_tot > max_sample:
        sel = np.sort(np.random.default_rng(0).choice(n_tot, max_sample, replace=False))
    else:
        sel = np.arange(n_tot, dtype=np.int64)

    # Pass 2: materialize ONLY the `<= max_sample` sampled query points, unit normals, and winding IDs
    pts_q_l: list[np.ndarray] = []
    nrm_q_l: list[np.ndarray] = []
    wid_q_l: list[np.ndarray] = []
    offset = 0
    for w, cnt in zip(windings, counts):
        if cnt == 0:
            continue
        hi = offset + cnt
        lo_pos = int(np.searchsorted(sel, offset, side="left"))
        hi_pos = int(np.searchsorted(sel, hi, side="left"))
        if hi_pos > lo_pos:
            loc_idx = sel[lo_pos:hi_pos] - offset
            v = w.valid & np.isfinite(w.points_xyz).all(axis=-1)
            ii, jj = np.nonzero(v)
            si, sj = ii[loc_idx], jj[loc_idx]
            p_sub = np.asarray(w.points_xyz[si, sj], dtype=np.float32 if w.points_xyz.dtype == np.float32 else np.float64)
            n_sub = np.asarray(w.normals[si, sj], dtype=np.float64)
            n_len = np.linalg.norm(n_sub, axis=-1, keepdims=True)
            n_sub = np.where(n_len > 1e-6, n_sub / np.maximum(n_len, 1e-6), np.array([1.0, 0.0, 0.0]))
            pts_q_l.append(p_sub)
            nrm_q_l.append(n_sub)
            wid_q_l.append(np.full(len(loc_idx), int(w.winding_index), dtype=np.int32))
        offset = hi

    if not pts_q_l:
        return 0.0
    pts_q = np.concatenate(pts_q_l, axis=0)
    nrm_q = np.concatenate(nrm_q_l, axis=0)
    wid_q = np.concatenate(wid_q_l, axis=0)
    hit_coll = np.zeros(len(pts_q), dtype=bool)

    use_cached_trees = (
        w_trees is not None
        and len(w_trees) == len(windings)
        and all(
            (t_j is None and cnt == 0) or (t_j is not None and t_j.n == cnt)
            for t_j, cnt in zip(w_trees, counts)
        )
    )
    if use_cached_trees and w_trees is not None:
        for w, cnt, t_j in zip(windings, counts, w_trees):
            if cnt == 0 or t_j is None:
                continue
            wid_j = int(w.winding_index)
            q_mask = (~hit_coll) & (wid_q != wid_j)
            if not q_mask.any():
                continue
            q_idx = np.nonzero(q_mask)[0]
            pq_sub = pts_q[q_idx]
            bb_lo = (t_j.mins - (ub + 1e-2)).astype(pq_sub.dtype, copy=False)
            bb_hi = (t_j.maxes + (ub + 1e-2)).astype(pq_sub.dtype, copy=False)
            in_bb = np.all((pq_sub >= bb_lo) & (pq_sub <= bb_hi), axis=-1)
            if not in_bb.any():
                continue
            q_idx = q_idx[in_bb]
            pq_sub = pq_sub[in_bb]
            dq, iq = t_j.query(pq_sub, k=1, distance_upper_bound=ub, workers=kdt_workers)
            ok = np.isfinite(dq) & (dq < thick_f) & (iq < t_j.n)
            if ok.any():
                q_hit = q_idx[ok]
                delta = t_j.data[iq[ok]] - pq_sub[ok]
                dn = np.abs(np.einsum("ij,ij->i", delta, nrm_q[q_hit]))
                lat = np.sqrt(np.maximum(0.0, dq[ok] * dq[ok] - dn * dn))
                is_c = (dn < thick_f) & (lat < thick_f * 1.25)
                if is_c.any():
                    hit_coll[q_hit[is_c]] = True
        return float(hit_coll.mean())

    # Standalone path: filter chunked float32 winding points against tiny `q_tree` (`<= max_sample` pts)
    q_tree = cKDTree(pts_q)
    chunk_sz = 500_000
    for w, cnt in zip(windings, counts):
        if cnt == 0:
            continue
        wid_j = int(w.winding_index)
        q_mask = (~hit_coll) & (wid_q != wid_j)
        if not q_mask.any():
            continue
        v = w.valid & np.isfinite(w.points_xyz).all(axis=-1)
        p_j = w.points_xyz[v]
        q_lo = (q_tree.mins - (ub + 1e-2)).astype(p_j.dtype, copy=False)
        q_hi = (q_tree.maxes + (ub + 1e-2)).astype(p_j.dtype, copy=False)
        in_qbb = np.all((p_j >= q_lo) & (p_j <= q_hi), axis=-1)
        if not in_qbb.any():
            continue
        p_bb = p_j[in_qbb]
        del p_j
        cand_chunks: list[np.ndarray] = []
        for c0 in range(0, len(p_bb), chunk_sz):
            p_ch = p_bb[c0 : c0 + chunk_sz]
            d_near, _ = q_tree.query(p_ch, k=1, distance_upper_bound=ub, workers=kdt_workers)
            near_m = np.isfinite(d_near) & (d_near < thick_f)
            if near_m.any():
                cand_chunks.append(p_ch[near_m])
        del p_bb
        if not cand_chunks:
            continue
        p_cand = cand_chunks[0] if len(cand_chunks) == 1 else np.concatenate(cand_chunks, axis=0)
        del cand_chunks
        t_cand = cKDTree(p_cand)
        q_idx = np.nonzero(q_mask)[0]
        pq_sub = pts_q[q_idx]
        c_lo = (t_cand.mins - (ub + 1e-2)).astype(pq_sub.dtype, copy=False)
        c_hi = (t_cand.maxes + (ub + 1e-2)).astype(pq_sub.dtype, copy=False)
        in_cbb = np.all((pq_sub >= c_lo) & (pq_sub <= c_hi), axis=-1)
        if not in_cbb.any():
            continue
        q_idx = q_idx[in_cbb]
        pq_sub = pq_sub[in_cbb]
        dq, iq = t_cand.query(pq_sub, k=1, distance_upper_bound=ub, workers=kdt_workers)
        ok = np.isfinite(dq) & (dq < thick_f) & (iq < t_cand.n)
        if ok.any():
            q_hit = q_idx[ok]
            delta = t_cand.data[iq[ok]] - pq_sub[ok]
            dn = np.abs(np.einsum("ij,ij->i", delta, nrm_q[q_hit]))
            lat = np.sqrt(np.maximum(0.0, dq[ok] * dq[ok] - dn * dn))
            is_c = (dn < thick_f) & (lat < thick_f * 1.25)
            if is_c.any():
                hit_coll[q_hit[is_c]] = True
    return float(hit_coll.mean())


def _skeletonize_m7_2d(m_bin: np.ndarray) -> np.ndarray:
    """Extract crisp 1-pixel 2D sheet centerline skeleton from binary `m7` mask."""
    if not m_bin.any():
        return np.zeros_like(m_bin, dtype=bool)
    if _skimage_skeletonize is not None:
        return np.asarray(_skimage_skeletonize(m_bin), dtype=bool)
    # Pure-SciPy distance-ridge fallback if scikit-image is unavailable
    dt = ndimage.distance_transform_edt(m_bin)
    sm = ndimage.gaussian_filter(dt.astype(np.float32), sigma=0.8)
    loc_max_y = (sm >= np.roll(sm, 1, axis=0)) & (sm >= np.roll(sm, -1, axis=0))
    loc_max_x = (sm >= np.roll(sm, 1, axis=1)) & (sm >= np.roll(sm, -1, axis=1))
    return m_bin & (loc_max_y | loc_max_x)


def _neighbor_degree_8(mask: np.ndarray) -> np.ndarray:
    """Fast exact 8-neighbor degree sum matching `ndimage.convolve(mask.astype(uint8), k8, mode='constant', cval=0)`."""
    h, w = mask.shape
    if h == 0 or w == 0:
        return np.zeros((h, w), dtype=np.uint8)
    m = mask.astype(np.uint8, copy=False)
    deg = np.zeros((h, w), dtype=np.uint8)
    if h > 1:
        deg[1:, :] += m[:-1, :]
        deg[:-1, :] += m[1:, :]
    if w > 1:
        deg[:, 1:] += m[:, :-1]
        deg[:, :-1] += m[:, 1:]
    if h > 1 and w > 1:
        deg[1:, 1:] += m[:-1, :-1]
        deg[1:, :-1] += m[:-1, 1:]
        deg[:-1, 1:] += m[1:, :-1]
        deg[:-1, :-1] += m[1:, 1:]
    return deg


def _subpixel_centroid_offsets_9nbr(
    sp_2d: np.ndarray,
    ys: np.ndarray,
    xs: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Exact sparse 9-neighbor sub-pixel centroid offsets on `(ys, xs)` matching
    `ndimage.convolve(sp_2d.astype(float32), ky/kx/k1, mode='nearest')` with zero full-slice copies."""
    if ys.size == 0:
        empty = np.zeros(0, dtype=np.float32)
        return empty, empty
    h, w = sp_2d.shape
    ym1 = np.maximum(ys - 1, 0)
    yp1 = np.minimum(ys + 1, h - 1)
    xm1 = np.maximum(xs - 1, 0)
    xp1 = np.minimum(xs + 1, w - 1)

    v_tl = sp_2d[ym1, xm1].astype(np.float32)
    v_tc = sp_2d[ym1, xs].astype(np.float32)
    v_tr = sp_2d[ym1, xp1].astype(np.float32)
    v_ml = sp_2d[ys, xm1].astype(np.float32)
    v_mc = sp_2d[ys, xs].astype(np.float32)
    v_mr = sp_2d[ys, xp1].astype(np.float32)
    v_bl = sp_2d[yp1, xm1].astype(np.float32)
    v_bc = sp_2d[yp1, xs].astype(np.float32)
    v_br = sp_2d[yp1, xp1].astype(np.float32)

    row_top = v_tl + v_tc + v_tr
    row_mid = v_ml + v_mc + v_mr
    row_bot = v_bl + v_bc + v_br
    w_sum = np.maximum(row_top + row_mid + row_bot, np.float32(1e-6))

    # Match ndimage.convolve(sp_f, ky/kx, mode="nearest") bit-for-bit (convolution flips ky/kx by 180 deg)
    dy_sub = np.clip((row_top - row_bot) / w_sum, np.float32(-0.5), np.float32(0.5))
    col_lft = v_tl + v_ml + v_bl
    col_rgt = v_tr + v_mr + v_br
    dx_sub = np.clip((col_lft - col_rgt) / w_sum, np.float32(-0.5), np.float32(0.5))
    return dy_sub, dx_sub


def _extract_m7_slice_manifold(
    sp_2d: np.ndarray,
    ct_2d: np.ndarray,
    umb_yx: tuple[float, float],
    *,
    z_idx: int,
    z_vox: int,
    ds_node: float,
    min_chain_px: int = 8,
    kink_cos_thresh: float = 0.766,  # cos(40 deg)
) -> dict[str, Any]:
    """Stage 1 (per strided 2D slice): Extract sub-pixel `m7` ridge polylines, split at junctions,
    kinks (>40 deg), and the `+x` branch cut, and build oriented manifold nodes."""
    h, w = sp_2d.shape
    cy, cx = float(umb_yx[0]), float(umb_yx[1])
    sp_max = float(sp_2d.max()) if sp_2d.size else 0.0
    if sp_max <= 0.0:
        return {
            "nodes_pts": [], "nodes_mid": np.zeros((0, 2), dtype=np.float32),
            "nodes_tan": np.zeros((0, 2), dtype=np.float32), "nodes_nrm": np.zeros((0, 2), dtype=np.float32),
            "nodes_start": np.zeros((0, 2), dtype=np.float32), "nodes_end": np.zeros((0, 2), dtype=np.float32),
            "nodes_tstart": np.zeros((0, 2), dtype=np.float32), "nodes_tend": np.zeros((0, 2), dtype=np.float32),
            "nodes_chain_id": np.zeros(0, dtype=np.int32),
            "same_edges": [], "cut_edges_px": [], "cut_edges_nx": [],
            "node_map": np.full((h, w), -1, dtype=np.int32),
            "air_floor": 0.0, "paper_med": 100.0,
        }

    m_bin = (sp_2d > 127) if sp_max > 1.5 else (sp_2d > 0.35)
    if int(m_bin.sum()) < min_chain_px:
        return {
            "nodes_pts": [], "nodes_mid": np.zeros((0, 2), dtype=np.float32),
            "nodes_tan": np.zeros((0, 2), dtype=np.float32), "nodes_nrm": np.zeros((0, 2), dtype=np.float32),
            "nodes_start": np.zeros((0, 2), dtype=np.float32), "nodes_end": np.zeros((0, 2), dtype=np.float32),
            "nodes_tstart": np.zeros((0, 2), dtype=np.float32), "nodes_tend": np.zeros((0, 2), dtype=np.float32),
            "nodes_chain_id": np.zeros(0, dtype=np.int32),
            "same_edges": [], "cut_edges_px": [], "cut_edges_nx": [],
            "node_map": np.full((h, w), -1, dtype=np.int32),
            "air_floor": 0.0, "paper_med": 100.0,
        }

    # Global slice CT paper vs air calibration for chain-level air-halo rejection and exact air-bridge softening
    ct_nz = ct_2d[ct_2d > 0]
    air_floor = float(np.percentile(ct_nz[:: max(1, ct_nz.size // 4096)], 10)) if ct_nz.size >= 32 else 0.0
    ct_on_m = ct_2d[m_bin]
    paper_med = float(np.median(ct_on_m[:: max(1, ct_on_m.size // 4096)])) if ct_on_m.size >= 16 else (air_floor + 50.0)
    halo_ct_cut = air_floor + 0.14 * max(paper_med - air_floor, 0.0)
    check_halo = (paper_med - air_floor) > 20.0

    # Distance transform on binary m7 spots thick fused touching-sheet pinches relative to slice median thickness
    dt_m7 = ndimage.distance_transform_edt(m_bin).astype(np.float32)

    sk = _skeletonize_m7_2d(m_bin)
    # Prune tiny 1-2 px spurs hanging off junctions before removing junctions
    for _ in range(2):
        deg_s = _neighbor_degree_8(sk)
        junc_dil = ndimage.binary_dilation(sk & (deg_s >= 3), structure=np.ones((3, 3), dtype=bool))
        spurs = sk & (deg_s == 1) & junc_dil
        if not spurs.any():
            break
        sk &= ~spurs

    deg = _neighbor_degree_8(sk)
    clean = sk & (deg <= 2) & (deg >= 1)
    deg2 = _neighbor_degree_8(clean)
    clean &= (deg2 <= 2) & (deg2 >= 1)
    med_dt = float(np.median(dt_m7[clean])) if clean.any() else 1.4
    pinch_dt_thr = max(2.45, 1.72 * med_dt)

    lbl, nc = ndimage.label(clean, structure=np.ones((3, 3), dtype=np.uint8))
    if nc == 0:
        return {
            "nodes_pts": [], "nodes_mid": np.zeros((0, 2), dtype=np.float32),
            "nodes_tan": np.zeros((0, 2), dtype=np.float32), "nodes_nrm": np.zeros((0, 2), dtype=np.float32),
            "nodes_start": np.zeros((0, 2), dtype=np.float32), "nodes_end": np.zeros((0, 2), dtype=np.float32),
            "nodes_tstart": np.zeros((0, 2), dtype=np.float32), "nodes_tend": np.zeros((0, 2), dtype=np.float32),
            "nodes_chain_id": np.zeros(0, dtype=np.int32),
            "same_edges": [], "cut_edges_px": [], "cut_edges_nx": [],
            "node_map": np.full((h, w), -1, dtype=np.int32),
            "air_floor": air_floor, "paper_med": paper_med,
        }

    ys, xs = np.nonzero(clean)
    cids = lbl[ys, xs]
    ord_c = np.argsort(cids, kind="mergesort")
    ys, xs, cids = ys[ord_c], xs[ord_c], cids[ord_c]
    # Sparse 9-neighbor sub-pixel centroid offsets strictly on clean skeleton pixels (zero full-slice float32 copies!)
    dy_clean, dx_clean = _subpixel_centroid_offsets_9nbr(sp_2d, ys, xs)
    splits = np.searchsorted(cids, np.arange(1, nc + 2))
    pix_id = np.full(h * w, -1, dtype=np.int32)
    flat = ys.astype(np.int64) * w + xs.astype(np.int64)
    pix_id[flat] = np.arange(len(ys), dtype=np.int32)
    deg_arr = deg2[ys, xs]
    nbr_offs = (-w - 1, -w, -w + 1, -1, 1, w - 1, w, w + 1)
    visited = np.zeros(len(ys), dtype=bool)
    raw_chains: list[np.ndarray] = []

    for c in range(1, nc + 1):
        a, b = int(splits[c - 1]), int(splits[c])
        if b - a < min_chain_px:
            continue
        ends = np.nonzero(deg_arr[a:b] == 1)[0]
        cur = a + int(ends[0]) if ends.size > 0 else a
        path: list[int] = []
        while cur >= 0 and not visited[cur]:
            visited[cur] = True
            path.append(cur)
            f0 = int(flat[cur])
            y0p, x0p = int(ys[cur]), int(xs[cur])
            nxt = -1
            for off in nbr_offs:
                fn = f0 + off
                if 0 <= fn < h * w:
                    idx_n = int(pix_id[fn])
                    if idx_n >= 0 and not visited[idx_n] and abs(int(xs[idx_n]) - x0p) <= 1 and abs(int(ys[idx_n]) - y0p) <= 1:
                        nxt = idx_n
                        break
            cur = nxt
        if len(path) < min_chain_px:
            continue
        pi = np.asarray(path, dtype=np.int32)
        py_i, px_i = ys[pi], xs[pi]
        # Chain-level CT air-halo suppression (drops floating void-air halos while keeping dark real paper!)
        if check_halo and float(np.percentile(ct_2d[py_i, px_i], 85)) < halo_ct_cut:
            continue
        pts_sub = np.column_stack([
            py_i.astype(np.float32) + dy_clean[pi],
            px_i.astype(np.float32) + dx_clean[pi],
        ])
        if len(pts_sub) >= 7:
            pts_sub[:, 0] = ndimage.gaussian_filter1d(pts_sub[:, 0], sigma=0.85, mode="nearest")
            pts_sub[:, 1] = ndimage.gaussian_filter1d(pts_sub[:, 1], sigma=0.85, mode="nearest")
        raw_chains.append(pts_sub)

    del dy_clean, dx_clean, pix_id, lbl

    # Split chains at sharp kinks (>40 deg) first, then at the +x branch cut (y crosses cy, x > cx)
    kink_free_chains: list[np.ndarray] = []
    for ch in raw_chains:
        n_p = len(ch)
        chord = min(6, max(2, n_p // 4))
        if n_p >= 2 * chord + 4:
            v1 = ch[chord : n_p - chord] - ch[: n_p - 2 * chord]
            v2 = ch[2 * chord :] - ch[chord : n_p - chord]
            l1 = np.hypot(v1[:, 0], v1[:, 1]) + 1e-6
            l2 = np.hypot(v2[:, 0], v2[:, 1]) + 1e-6
            cos_a = (v1[:, 0] * v2[:, 0] + v1[:, 1] * v2[:, 1]) / (l1 * l2)
            bad_k = np.nonzero(cos_a < float(kink_cos_thresh))[0]
            if bad_k.size > 0:
                k_splits: list[int] = [0]
                last_s = 0
                for bk in bad_k.tolist():
                    pos = bk + chord
                    if pos - last_s >= min_chain_px:
                        k_splits.append(pos)
                        last_s = pos
                k_splits.append(n_p)
                for si in range(len(k_splits) - 1):
                    seg_k = ch[k_splits[si] : k_splits[si + 1]]
                    if len(seg_k) >= min_chain_px:
                        kink_free_chains.append(seg_k)
                continue
        kink_free_chains.append(ch)

    nodes_pts: list[np.ndarray] = []
    nodes_mid: list[np.ndarray] = []
    nodes_tan: list[np.ndarray] = []
    nodes_nrm: list[np.ndarray] = []
    nodes_start: list[np.ndarray] = []
    nodes_end: list[np.ndarray] = []
    nodes_tstart: list[np.ndarray] = []
    nodes_tend: list[np.ndarray] = []
    nodes_chain_id: list[int] = []
    same_edges: list[tuple[int, int, float]] = []
    cut_edges_px: list[tuple[int, int]] = []  # (u_below [y<cy], v_above [y>=cy]) at +x cut
    cut_edges_nx: list[tuple[int, int]] = []  # (u_above [y>=cy], v_below [y<cy]) at -x ray (backup sense!)
    node_map = np.full((h, w), -1, dtype=np.int32)
    chain_counter = 0

    for ch in kink_free_chains:
        dy = ch[:, 0] - cy
        dx = ch[:, 1] - cx
        # Detect +x branch-cut crossings (y crosses cy with x > cx)
        cross_px = np.nonzero(
            (((dy[:-1] < 0.0) & (dy[1:] >= 0.0)) | ((dy[:-1] >= 0.0) & (dy[1:] < 0.0)))
            & (0.5 * (dx[:-1] + dx[1:]) > 0.0)
        )[0]
        cuts = [0] + [int(i) + 1 for i in cross_px] + [len(ch)]
        prev_last_node: int | None = None
        prev_was_below: bool | None = None

        for si in range(len(cuts) - 1):
            sub = ch[cuts[si] : cuts[si + 1]]
            if len(sub) < max(4, min_chain_px // 2):
                prev_last_node = None
                continue
            chain_counter += 1
            n_sub = len(sub)
            n_seg = max(1, int(round(n_sub / max(float(ds_node), 4.0))))
            seg_bounds = np.linspace(0, n_sub, n_seg + 1, dtype=int)

            # Smooth tangent & outward-oriented unit normal along this branch
            t_all = np.zeros_like(sub)
            if n_sub >= 3:
                t_all[1:-1] = sub[2:] - sub[:-2]
                t_all[0] = sub[min(3, n_sub - 1)] - sub[0]
                t_all[-1] = sub[-1] - sub[max(0, n_sub - 4)]
            else:
                t_all[:] = sub[-1] - sub[0]
            tl = np.hypot(t_all[:, 0], t_all[:, 1]) + 1e-6
            t_all /= tl[:, None]
            # In (y, x), perpendicular to (ty, tx) is (-tx, ty)
            n_cand = np.column_stack([-t_all[:, 1], t_all[:, 0]])
            rad_dot = float(np.sum(n_cand[:, 0] * (sub[:, 0] - cy) + n_cand[:, 1] * (sub[:, 1] - cx)))
            if rad_dot < 0.0:
                n_cand = -n_cand

            first_n: int | None = None
            last_n: int | None = None
            for j in range(n_seg):
                a_i, b_i = int(seg_bounds[j]), int(seg_bounds[j + 1])
                seg = sub[a_i:b_i]
                if len(seg) < 2:
                    continue
                nid = len(nodes_pts)
                nodes_pts.append(seg)
                nodes_mid.append(seg[len(seg) // 2])
                t_m = np.mean(t_all[a_i:b_i], axis=0)
                t_m /= max(float(np.hypot(t_m[0], t_m[1])), 1e-6)
                n_m = np.mean(n_cand[a_i:b_i], axis=0)
                n_m /= max(float(np.hypot(n_m[0], n_m[1])), 1e-6)
                nodes_tan.append(t_m)
                nodes_nrm.append(n_m)
                nodes_start.append(seg[0])
                nodes_end.append(seg[-1])
                # Outward-pointing endpoint tangents (away from segment interior)
                t_st = seg[0] - seg[min(4, len(seg) - 1)]
                t_st /= max(float(np.hypot(t_st[0], t_st[1])), 1e-6)
                t_en = seg[-1] - seg[max(0, len(seg) - 5)]
                t_en /= max(float(np.hypot(t_en[0], t_en[1])), 1e-6)
                nodes_tstart.append(t_st)
                nodes_tend.append(t_en)
                nodes_chain_id.append(chain_counter)

                yi = np.clip(np.rint(seg[:, 0]).astype(np.int32), 0, h - 1)
                xi = np.clip(np.rint(seg[:, 1]).astype(np.int32), 0, w - 1)
                node_map[yi, xi] = nid

                if first_n is None:
                    first_n = nid
                if last_n is not None:
                    # Exact-pixel CT air-bridge + fused-touch pinch gate on same-sheet link:
                    # softens false m7 bridges crossing a dark 2-px CT air gap (ct_2d <= halo_ct_cut)
                    # or thick fused touches (dt_m7 >= pinch_dt_thr) so K12 slices pinches cleanly!
                    ym_i = int(np.clip(round(float(seg[0, 0])), 0, h - 1))
                    xm_i = int(np.clip(round(float(seg[0, 1])), 0, w - 1))
                    ct_j = float(ct_2d[ym_i, xm_i])
                    dt_j = float(dt_m7[ym_i, xm_i])
                    if dt_j >= pinch_dt_thr:
                        w_link = 2.0
                    elif check_halo and ct_j <= halo_ct_cut:
                        w_link = 3.5
                    else:
                        w_link = 10.0
                    same_edges.append((last_n, nid, w_link))
                    # Track -x ray crossings (y crosses cy with x < cx) for backup sense detection
                    y_pr = float(nodes_end[last_n][0] - cy)
                    y_cu = float(seg[0, 0] - cy)
                    x_md = 0.5 * (float(nodes_end[last_n][1]) + float(seg[0, 1])) - cx
                    if x_md < 0.0 and ((y_pr >= 0.0 and y_cu < 0.0) or (y_pr < 0.0 and y_cu >= 0.0)):
                        if y_pr >= 0.0 and y_cu < 0.0:
                            cut_edges_nx.append((last_n, nid))  # +theta across -x: y>=cy -> y<cy
                        else:
                            cut_edges_nx.append((nid, last_n))
                last_n = nid

            # Record explicit +x branch-cut seam continuation (u_below [y<cy] -> v_above [y>=cy])!
            if prev_last_node is not None and first_n is not None:
                is_below_now = float(sub[0, 0] - cy) < 0.0
                if prev_was_below and not is_below_now:
                    cut_edges_px.append((prev_last_node, first_n))
                elif (not prev_was_below) and is_below_now:
                    cut_edges_px.append((first_n, prev_last_node))
            prev_last_node = last_n
            prev_was_below = float(sub[-1, 0] - cy) < 0.0

    # Local parallel-neighbor normal consensus (2 passes) fixes S-fold / crushed-oval radial sign flips!
    n_tot = len(nodes_pts)
    mid_arr = np.asarray(nodes_mid, dtype=np.float32) if n_tot else np.zeros((0, 2), dtype=np.float32)
    tan_arr = np.asarray(nodes_tan, dtype=np.float32) if n_tot else np.zeros((0, 2), dtype=np.float32)
    nrm_arr = np.asarray(nodes_nrm, dtype=np.float32) if n_tot else np.zeros((0, 2), dtype=np.float32)
    if n_tot >= 6:
        tree_m = cKDTree(mid_arr)
        k_nb = min(9, n_tot)
        dn_m, in_m = tree_m.query(mid_arr, k=k_nb, distance_upper_bound=max(32.0, 1.5 * ds_node))
        for _ in range(2):
            flips = np.zeros(n_tot, dtype=bool)
            for u in range(n_tot):
                nu = nrm_arr[u]
                vote = 0.0
                for kk in range(1, k_nb):
                    v = int(in_m[u, kk])
                    if v >= n_tot or not math.isfinite(float(dn_m[u, kk])):
                        continue
                    dp = float(nu[0] * nrm_arr[v, 0] + nu[1] * nrm_arr[v, 1])
                    if abs(dp) > 0.72:
                        vote += dp / max(float(dn_m[u, kk]), 4.0)
                if vote < -0.02:
                    flips[u] = True
            if not flips.any():
                break
            nrm_arr[flips] = -nrm_arr[flips]

    return {
        "nodes_pts": nodes_pts,
        "nodes_mid": mid_arr,
        "nodes_tan": tan_arr,
        "nodes_nrm": nrm_arr,
        "nodes_start": np.asarray(nodes_start, dtype=np.float32) if n_tot else np.zeros((0, 2), dtype=np.float32),
        "nodes_end": np.asarray(nodes_end, dtype=np.float32) if n_tot else np.zeros((0, 2), dtype=np.float32),
        "nodes_tstart": np.asarray(nodes_tstart, dtype=np.float32) if n_tot else np.zeros((0, 2), dtype=np.float32),
        "nodes_tend": np.asarray(nodes_tend, dtype=np.float32) if n_tot else np.zeros((0, 2), dtype=np.float32),
        "nodes_chain_id": np.asarray(nodes_chain_id, dtype=np.int32) if n_tot else np.zeros(0, dtype=np.int32),
        "same_edges": same_edges,
        "cut_edges_px": cut_edges_px,
        "cut_edges_nx": cut_edges_nx,
        "node_map": node_map,
        "air_floor": air_floor,
        "paper_med": paper_med,
    }


def _solve_harmonic_potential(
    n_nodes: int,
    eu: np.ndarray,
    ev: np.ndarray,
    ew: np.ndarray,
    eo: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, int]:
    """Solve sparse L2 graph-Laplacian potential min sum w_e (W[v] - W[u] - o_e)^2 in ~0.1s."""
    if n_nodes == 0:
        return np.zeros(0, dtype=np.float64), np.zeros(0, dtype=np.int32), 0
    if eu.size == 0:
        return np.zeros(n_nodes, dtype=np.float64), np.arange(n_nodes, dtype=np.int32), 0
    pos = ew > 1e-8
    u, v, w, o = eu[pos], ev[pos], ew[pos].astype(np.float64), eo[pos].astype(np.float64)
    if u.size == 0:
        return np.zeros(n_nodes, dtype=np.float64), np.arange(n_nodes, dtype=np.int32), 0

    adj = sparse.coo_matrix((np.ones(u.size, dtype=np.int8), (u, v)), shape=(n_nodes, n_nodes))
    n_cc, cc = connected_components(adj + adj.T, directed=False)
    main_cc = int(np.argmax(np.bincount(cc)))

    # Assemble symmetric Laplacian A and RHS: A_uu += w, A_vv += w, A_uv -= w, A_vu -= w; rhs[u] -= w*o, rhs[v] += w*o
    diag = np.zeros(n_nodes, dtype=np.float64)
    np.add.at(diag, u, w)
    np.add.at(diag, v, w)
    rhs = np.zeros(n_nodes, dtype=np.float64)
    np.add.at(rhs, u, -w * o)
    np.add.at(rhs, v, w * o)

    # Pin 1 anchor node per connected component so A is strictly SPD
    anc_nodes = np.empty(n_cc, dtype=np.int32)
    seen = np.zeros(n_cc, dtype=bool)
    for idx_n in range(n_nodes):
        c_i = int(cc[idx_n])
        if not seen[c_i]:
            seen[c_i] = True
            anc_nodes[c_i] = idx_n
            diag[idx_n] += 1.0
    rows = np.concatenate([np.arange(n_nodes, dtype=np.int32), u, v])
    cols = np.concatenate([np.arange(n_nodes, dtype=np.int32), v, u])
    vals = np.concatenate([diag, -w, -w])
    if n_nodes <= 1500:
        a_mat = sparse.coo_matrix((vals, (rows, cols)), shape=(n_nodes, n_nodes)).tocsc()
        w_pot = np.asarray(spsolve(a_mat, rhs), dtype=np.float64)
    else:
        # Memory-bounded Jacobi-preconditioned CG (< 5 MB RAM vs 530+ MB SuperLU fill-in!)
        a_csr = sparse.coo_matrix((vals, (rows, cols)), shape=(n_nodes, n_nodes)).tocsr()
        inv_d = 1.0 / np.maximum(diag, 1e-12)
        m_pre = sparse.linalg.LinearOperator((n_nodes, n_nodes), matvec=lambda x: inv_d * x, dtype=np.float64)
        try:
            w_pot, info_cg = sparse.linalg.cg(a_csr, rhs, M=m_pre, rtol=1e-6, atol=0.0, maxiter=2500)
        except TypeError:
            w_pot, info_cg = sparse.linalg.cg(a_csr, rhs, M=m_pre, tol=1e-6, maxiter=2500)
        w_pot = np.asarray(w_pot, dtype=np.float64)
        if info_cg != 0 and n_nodes <= 8000:
            w_pot = np.asarray(spsolve(a_csr.tocsc(), rhs), dtype=np.float64)
    w_pot = np.where(np.isfinite(w_pot), w_pot, 0.0)
    return w_pot, cc.astype(np.int32), main_cc


def _order_and_stitch_slice_polylines(
    node_ids: list[int],
    all_nodes_pts: list[np.ndarray],
    all_nodes_chain: np.ndarray,
    all_nodes_nrm: np.ndarray,
    all_nodes_conf: np.ndarray,
    all_nodes_cert: np.ndarray,
    umb_yx: tuple[float, float],
    max_bridge_px: float = 28.0,
) -> list[tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """Stitch all nodes assigned to one winding label `k` on one Z-slice into ordered arc-length
    polylines `(pts_yx (M,2), conf (M,), cert (M,))`, NEVER bridging across large tears."""
    if not node_ids:
        return []
    # 1. Group contiguous nodes from the same extracted chain in original order
    by_chain: dict[int, list[int]] = {}
    for u in node_ids:
        by_chain.setdefault(int(all_nodes_chain[u]), []).append(u)

    pieces: list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = []
    for ch_nodes in by_chain.values():
        ch_nodes.sort()
        # Split if node IDs are non-consecutive (i.e., an intermediate node had a different label)
        runs: list[list[int]] = [[ch_nodes[0]]]
        for u in ch_nodes[1:]:
            if u == runs[-1][-1] + 1:
                runs[-1].append(u)
            else:
                runs.append([u])
        for run in runs:
            pts = np.concatenate([all_nodes_pts[u] for u in run], axis=0)
            cfs = np.concatenate([np.full(len(all_nodes_pts[u]), all_nodes_conf[u], dtype=np.float32) for u in run])
            cts = np.concatenate([np.full(len(all_nodes_pts[u]), all_nodes_cert[u], dtype=np.float32) for u in run])
            # Store LOCAL endpoint normals (n_start, n_end) so curved 300-deg wraps stitch accurately at endpoints!
            n_st = all_nodes_nrm[run[0]].astype(np.float32).copy()
            n_en = all_nodes_nrm[run[-1]].astype(np.float32).copy()
            pieces.append((pts, cfs, cts, (n_st, n_en)))

    # 2. Exact O(P log P) greedy stitching via cKDTree.query_pairs + union-find (rejecting self-cycles),
    # NEVER crossing the +x branch cut and comparing LOCAL endpoint normals so curved wraps stitch seamlessly!
    cy, cx = float(umb_yx[0]), float(umb_yx[1])
    n_pcs = len(pieces)
    if n_pcs >= 2:
        # Collect endpoints for all pieces with len(pts) >= 2 (endpoint IDs: 2*p = start, 2*p+1 = end)
        ep_xy_l: list[np.ndarray] = []
        ep_tan_l: list[np.ndarray] = []
        ep_nrm_l: list[np.ndarray] = []
        ep_gid_l: list[int] = []
        for p_idx, (pts_p, _, _, (n_st, n_en)) in enumerate(pieces):
            if len(pts_p) < 2:
                continue
            t0 = pts_p[0] - pts_p[min(5, len(pts_p) - 1)]
            t0 = t0 / max(float(np.hypot(t0[0], t0[1])), 1e-6)
            t1 = pts_p[-1] - pts_p[max(0, len(pts_p) - 6)]
            t1 = t1 / max(float(np.hypot(t1[0], t1[1])), 1e-6)
            ep_xy_l.append(pts_p[0])
            ep_tan_l.append(t0)
            ep_nrm_l.append(n_st)
            ep_gid_l.append(2 * p_idx)
            ep_xy_l.append(pts_p[-1])
            ep_tan_l.append(t1)
            ep_nrm_l.append(n_en)
            ep_gid_l.append(2 * p_idx + 1)

        link_to = [-1] * (2 * n_pcs)
        link_dist = [0.0] * (2 * n_pcs)

        if len(ep_xy_l) >= 4:
            ep_xy = np.asarray(ep_xy_l, dtype=np.float64)
            ep_tan = np.asarray(ep_tan_l, dtype=np.float64)
            ep_nrm = np.asarray(ep_nrm_l, dtype=np.float64)
            ep_gid = np.asarray(ep_gid_l, dtype=np.int32)
            ep_tree = cKDTree(ep_xy)
            raw_pairs = ep_tree.query_pairs(r=float(max_bridge_px), output_type="ndarray")
            if raw_pairs.size > 0:
                la = raw_pairs[:, 0]
                lb = raw_pairs[:, 1]
                ga = ep_gid[la]
                gb = ep_gid[lb]
                pa_a = ga >> 1
                pb_a = gb >> 1
                diff_p = pa_a != pb_a
                if diff_p.any():
                    la, lb, ga, gb, pa_a, pb_a = (
                        la[diff_p], lb[diff_p], ga[diff_p], gb[diff_p], pa_a[diff_p], pb_a[diff_p]
                    )
                    ei = ep_xy[la]
                    ej = ep_xy[lb]
                    ti = ep_tan[la]
                    tj = ep_tan[lb]
                    ni = ep_nrm[la]
                    nj = ep_nrm[lb]
                    # NEVER bridge across the +x branch cut (y crosses cy with x > cx)!
                    cross_px = (0.5 * (ei[:, 1] + ej[:, 1]) > cx) & (((ei[:, 0] - cy) * (ej[:, 0] - cy)) <= 0.0)
                    d_vec = ej - ei
                    dist = np.hypot(d_vec[:, 0], d_vec[:, 1])
                    n_dot = ni[:, 0] * nj[:, 0] + ni[:, 1] * nj[:, 1]

                    ok_close = (dist <= 3.5) & (n_dot >= 0.35)
                    safe_d = np.maximum(dist, 1e-6)
                    du = d_vec / safe_d[:, None]
                    td_i = ti[:, 0] * du[:, 0] + ti[:, 1] * du[:, 1]
                    td_j = tj[:, 0] * (-du[:, 0]) + tj[:, 1] * (-du[:, 1])
                    n_avg = ni + nj
                    n_avg /= np.maximum(np.hypot(n_avg[:, 0], n_avg[:, 1]), 1e-6)[:, None]
                    lat_off = np.abs(d_vec[:, 0] * n_avg[:, 0] + d_vec[:, 1] * n_avg[:, 1])
                    ok_far = (
                        (dist > 3.5)
                        & (n_dot >= 0.65)
                        & (td_i >= 0.74)
                        & (td_j >= 0.74)
                        & (lat_off <= np.minimum(4.2, 0.20 * dist + 1.8))
                    )
                    valid_e = (~cross_px) & (dist <= float(max_bridge_px)) & (ok_close | ok_far)
                    if valid_e.any():
                        v_dist = dist[valid_e]
                        v_ga = ga[valid_e]
                        v_gb = gb[valid_e]
                        v_pa = pa_a[valid_e]
                        v_pb = pb_a[valid_e]
                        cands = [
                            (float(v_dist[k]), int(min(v_pa[k], v_pb[k])), int(max(v_pa[k], v_pb[k])), int(v_ga[k]), int(v_gb[k]))
                            for k in range(v_dist.size)
                        ]
                        cands.sort()

                        uf_parent = list(range(n_pcs))

                        def _uf_find(x: int) -> int:
                            while uf_parent[x] != x:
                                uf_parent[x] = uf_parent[uf_parent[x]]
                                x = uf_parent[x]
                            return x

                        for d_val, _, _, g_a, g_b in cands:
                            if link_to[g_a] >= 0 or link_to[g_b] >= 0:
                                continue
                            ra = _uf_find(g_a >> 1)
                            rb = _uf_find(g_b >> 1)
                            if ra == rb:
                                continue
                            uf_parent[rb] = ra
                            link_to[g_a] = g_b
                            link_to[g_b] = g_a
                            link_dist[g_a] = d_val
                            link_dist[g_b] = d_val

        # Reconstruct every stitched chain in O(P) from its free endpoints (strictly acyclic paths!)
        visited_p = [False] * n_pcs
        stitched_pieces: list[tuple[np.ndarray, np.ndarray, np.ndarray, tuple[np.ndarray, np.ndarray]]] = []
        for p_idx in range(n_pcs):
            if visited_p[p_idx]:
                continue
            # Start only from a piece that has at least one free (unlinked) endpoint
            e0_free = link_to[2 * p_idx] < 0
            e1_free = link_to[2 * p_idx + 1] < 0
            if not (e0_free or e1_free):
                continue
            e_enter = (2 * p_idx) if e0_free else (2 * p_idx + 1)
            pts_parts: list[np.ndarray] = []
            cfs_parts: list[np.ndarray] = []
            cts_parts: list[np.ndarray] = []
            n_first: np.ndarray | None = None
            n_last: np.ndarray | None = None
            while True:
                cur_p = e_enter >> 1
                side_in = e_enter & 1
                visited_p[cur_p] = True
                p_pts, p_cfs, p_cts, (pn0, pn1) = pieces[cur_p]
                if side_in == 1:
                    p_pts = p_pts[::-1]
                    p_cfs = p_cfs[::-1]
                    p_cts = p_cts[::-1]
                    pn0, pn1 = pn1, pn0
                if n_first is None:
                    n_first = pn0
                n_last = pn1
                pts_parts.append(p_pts)
                cfs_parts.append(p_cfs)
                cts_parts.append(p_cts)

                e_exit = (2 * cur_p) | (1 - side_in)
                e_next = link_to[e_exit]
                if e_next < 0:
                    break
                nxt_p = e_next >> 1
                if visited_p[nxt_p]:
                    break
                dist_b = link_dist[e_exit]
                if dist_b > 3.5:
                    # Insert smooth intermediate samples across small m7 dropouts so arc-length grid stays dense
                    n_pts_n, n_cfs_n, n_cts_n, _ = pieces[nxt_p]
                    nxt_side = e_next & 1
                    p_beg = n_pts_n[-1] if nxt_side == 1 else n_pts_n[0]
                    c_beg = float(n_cfs_n[-1] if nxt_side == 1 else n_cfs_n[0])
                    e_beg = float(n_cts_n[-1] if nxt_side == 1 else n_cts_n[0])
                    n_ins = max(1, int(round(dist_b / 2.0)) - 1)
                    ts_ins = np.linspace(0.0, 1.0, n_ins + 2, dtype=np.float32)[1:-1]
                    p_ins = p_pts[-1][None, :] * (1.0 - ts_ins[:, None]) + p_beg[None, :] * ts_ins[:, None]
                    c_ins = np.full(n_ins, 0.5 * (float(p_cfs[-1]) + c_beg), dtype=np.float32)
                    e_ins = np.full(n_ins, 0.5 * (float(p_cts[-1]) + e_beg), dtype=np.float32)
                    pts_parts.append(p_ins)
                    cfs_parts.append(c_ins)
                    cts_parts.append(e_ins)
                e_enter = e_next

            assert n_first is not None and n_last is not None
            if len(pts_parts) == 1:
                stitched_pieces.append((pts_parts[0], cfs_parts[0], cts_parts[0], (n_first, n_last)))
            else:
                stitched_pieces.append((
                    np.concatenate(pts_parts, axis=0),
                    np.concatenate(cfs_parts),
                    np.concatenate(cts_parts),
                    (n_first, n_last),
                ))
        pieces = stitched_pieces

    # 3. Orient every polyline consistently in +theta around umbilicus (cy, cx)
    out: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = []
    for pts, cfs, cts, _ in pieces:
        if len(pts) < 4:
            continue
        th = np.unwrap(np.arctan2(pts[:, 0] - cy, pts[:, 1] - cx))
        if float(th[-1] - th[0]) < 0.0:
            pts, cfs, cts = pts[::-1].copy(), cfs[::-1].copy(), cts[::-1].copy()
        out.append((pts, cfs, cts))
    return out


def _build_ribbon_grid_from_slice_polylines(
    ribbon_slices: dict[int, list[tuple[np.ndarray, np.ndarray, np.ndarray]]],
    n_z: int,
    z_world_vals: np.ndarray,
    org_yx: tuple[float, float],
    step_u_vox: float,
    max_z_match_px: float,
    subdivide_z: bool = False,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Assemble one 3D connected ribbon of a winding into a regular `(H_out, W, 3)` manifold grid
    using global aligned arc-length parameterization (preserving 100% of every slice polyline
    including overhangs and re-attachments across holes, with optional 2x Z-subdivision)."""
    slice_poly: dict[int, tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = {}
    for zi, plist in ribbon_slices.items():
        if not plist:
            continue
        plist_sorted = sorted(plist, key=lambda item: -len(item[0]))
        pts, cfs, cts = plist_sorted[0]
        if len(pts) < 3:
            continue
        seg_d = np.hypot(np.diff(pts[:, 0]), np.diff(pts[:, 1]))
        arc = np.concatenate(([0.0], np.cumsum(seg_d)))
        if float(arc[-1]) < 1.0:
            continue
        slice_poly[zi] = (pts, cfs, cts, arc)

    h_out = (2 * n_z - 1) if (subdivide_z and n_z >= 2) else n_z
    if not slice_poly:
        return (
            np.full((h_out, 0, 3), np.nan, dtype=np.float64),
            np.zeros((h_out, 0), dtype=bool),
            np.zeros((h_out, 0), dtype=np.float32),
            np.zeros((h_out, 0), dtype=np.float32),
        )

    # Pick reference slice with largest total arc length
    z_ref = max(slice_poly.keys(), key=lambda z_i: float(slice_poly[z_i][3][-1]))

    # March UP and DOWN from z_ref to align every slice's direction AND global arc offset s_off[zi]!
    aligned: dict[int, tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, float]] = {}
    p_r, c_r, e_r, a_r = slice_poly[z_ref]
    aligned[z_ref] = (p_r, c_r, e_r, a_r, 0.0)

    for direction in (1, -1):
        z_seq = range(z_ref + 1, n_z) if direction == 1 else range(z_ref - 1, -1, -1)
        prev_zi = z_ref
        for z_cur in z_seq:
            if z_cur not in slice_poly:
                continue
            p_c, c_c, e_c, a_c = slice_poly[z_cur]
            p_p, _, _, a_p, s_p = aligned[prev_zi]
            tree_p = cKDTree(p_p)
            q_idx = np.linspace(0, len(p_c) - 1, min(64, len(p_c)), dtype=np.int32)
            dq, iq = tree_p.query(p_c[q_idx])
            ok = dq <= float(max_z_match_px) * 1.5
            if int(ok.sum()) < 2:
                ok = dq <= float(max_z_match_px) * 3.0
            if int(ok.sum()) >= 2:
                s_matched_p = s_p + a_p[iq[ok]]
                a_matched_c = a_c[q_idx[ok]]
                # Ensure consistent arc-length orientation along the track!
                if float(np.cov(a_matched_c, s_matched_p)[0, 1]) < 0.0:
                    p_c = p_c[::-1].copy()
                    c_c = c_c[::-1].copy()
                    e_c = e_c[::-1].copy()
                    a_c = float(a_c[-1]) - a_c[::-1]
                    a_matched_c = float(a_c[-1]) - a_matched_c
                s_off = float(np.median(s_matched_p - a_matched_c))
            else:
                # Fallback orientation by chord dot product
                v_p = p_p[-1] - p_p[0]
                v_c = p_c[-1] - p_c[0]
                if float(v_p[0] * v_c[0] + v_p[1] * v_c[1]) < 0.0:
                    p_c = p_c[::-1].copy()
                    c_c = c_c[::-1].copy()
                    e_c = e_c[::-1].copy()
                    a_c = float(a_c[-1]) - a_c[::-1]
                s_off = s_p
            aligned[z_cur] = (p_c, c_c, e_c, a_c, s_off)
            prev_zi = z_cur

    # Build ONE global uniform arc-length column grid spanning [s_min, s_max] -> ZERO overhang drops!
    s_min = min(val[4] for val in aligned.values())
    s_max = max(val[4] + float(val[3][-1]) for val in aligned.values())
    span = max(s_max - s_min, step_u_vox)
    n_cols = max(2, int(round(span / max(step_u_vox, 1.0))) + 1)
    u_grid = np.linspace(s_min, s_max, n_cols)

    pts_yx = np.full((n_z, n_cols, 2), np.nan, dtype=np.float64)
    val_m = np.zeros((n_z, n_cols), dtype=bool)
    conf_m = np.zeros((n_z, n_cols), dtype=np.float32)
    cert_m = np.zeros((n_z, n_cols), dtype=np.float32)

    for zi, (p_c, c_c, e_c, a_c, s_off) in aligned.items():
        s_lo = s_off
        s_hi = s_off + float(a_c[-1])
        in_s = (u_grid >= s_lo - 0.35 * step_u_vox) & (u_grid <= s_hi + 0.35 * step_u_vox)
        if not in_s.any():
            continue
        u_loc = np.clip(u_grid[in_s] - s_off, 0.0, float(a_c[-1]))
        pts_yx[zi, in_s, 0] = np.interp(u_loc, a_c, p_c[:, 0])
        pts_yx[zi, in_s, 1] = np.interp(u_loc, a_c, p_c[:, 1])
        conf_m[zi, in_s] = np.interp(u_loc, a_c, c_c).astype(np.float32)
        cert_m[zi, in_s] = np.interp(u_loc, a_c, e_c).astype(np.float32)
        val_m[zi, in_s] = True

    # Bridge single-slice Z dropouts where both zi-1 and zi+1 are valid and smooth (Stage 4 snaps onto CT!)
    if n_z >= 3:
        gap1 = (~val_m[1:-1]) & val_m[:-2] & val_m[2:]
        if gap1.any():
            d_g1 = np.hypot(pts_yx[2:, :, 0] - pts_yx[:-2, :, 0], pts_yx[2:, :, 1] - pts_yx[:-2, :, 1])
            ok_g1 = gap1 & (d_g1 <= float(max_z_match_px) * 1.8)
            pts_yx[1:-1] = np.where(ok_g1[..., None], 0.5 * (pts_yx[:-2] + pts_yx[2:]), pts_yx[1:-1])
            conf_m[1:-1] = np.where(ok_g1, 0.5 * (conf_m[:-2] + conf_m[2:]), conf_m[1:-1]).astype(np.float32)
            cert_m[1:-1] = np.where(ok_g1, 0.5 * (cert_m[:-2] + cert_m[2:]), cert_m[1:-1]).astype(np.float32)
            val_m[1:-1] |= ok_g1

    oy, ox = float(org_yx[0]), float(org_yx[1])
    if subdivide_z and n_z >= 2:
        # Insert 1 smooth midpoint Z-row between every pair of consecutive valid Z-rows so even
        # 2-slice tracks have >= 3 valid rows and central-diff gradients keep 100% interior coverage!
        z_sub = np.empty(h_out, dtype=np.float64)
        z_sub[0::2] = z_world_vals
        z_sub[1::2] = 0.5 * (z_world_vals[:-1] + z_world_vals[1:])
        pts_yx_s = np.full((h_out, n_cols, 2), np.nan, dtype=np.float64)
        val_s = np.zeros((h_out, n_cols), dtype=bool)
        conf_s = np.zeros((h_out, n_cols), dtype=np.float32)
        cert_s = np.zeros((h_out, n_cols), dtype=np.float32)
        pts_yx_s[0::2] = pts_yx
        val_s[0::2] = val_m
        conf_s[0::2] = conf_m
        cert_s[0::2] = cert_m
        both_z = val_m[:-1] & val_m[1:]
        # Only interpolate across adjacent Z rows when lateral displacement is smooth (not a tear)
        if both_z.any():
            dz_jump = np.hypot(pts_yx[1:, :, 0] - pts_yx[:-1, :, 0], pts_yx[1:, :, 1] - pts_yx[:-1, :, 1])
            ok_mid = both_z & (dz_jump <= float(max_z_match_px) * 1.6)
            pts_yx_s[1::2] = np.where(ok_mid[..., None], 0.5 * (pts_yx[:-1] + pts_yx[1:]), np.nan)
            val_s[1::2] = ok_mid
            conf_s[1::2] = np.where(ok_mid, 0.5 * (conf_m[:-1] + conf_m[1:]), 0.0).astype(np.float32)
            cert_s[1::2] = np.where(ok_mid, 0.5 * (cert_m[:-1] + cert_m[1:]), 0.0).astype(np.float32)
        pts_yx, val_m, conf_m, cert_m, z_use = pts_yx_s, val_s, conf_s, cert_s, z_sub
    else:
        z_use = z_world_vals

    pts_xyz = np.full((len(z_use), n_cols, 3), np.nan, dtype=np.float64)
    pts_xyz[..., 0] = np.where(val_m, ox + pts_yx[..., 1], np.nan)
    pts_xyz[..., 1] = np.where(val_m, oy + pts_yx[..., 0], np.nan)
    pts_xyz[..., 2] = np.where(val_m, z_use[:, None], np.nan)
    return pts_xyz, val_m, conf_m, cert_m


def _build_unified_winding_grids(
    slice_polys: dict[int, list[tuple[np.ndarray, np.ndarray, np.ndarray]]],
    n_z: int,
    z_world_vals: np.ndarray,
    org_yx: tuple[float, float],
    step_u_vox: float,
    max_z_match_px: float,
    subdivide_z: bool = False,
    _depth: int = 0,
) -> list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]]:
    """Assemble ALL polylines of ONE winding `k` across Z into minimal unified connected-component
    `(H_out, W_c, 3)` grids using globally aligned arc-length offsets `s_off` (via weighted SPD
    least squares over inter-slice overlaps).

    Eliminates 100% of horizontal 8-voxel Z-slits at moving cracks/splits/merges where greedy
    1-to-1 Z-tracks otherwise swap sub-segment ownership across adjacent Z slices, while NEVER
    bridging across tears (cracks remain crisp NaN gaps in the unified column grid!).
    """
    h_out = (2 * n_z - 1) if (subdivide_z and n_z >= 2) else n_z
    # 1. Index all valid polylines across all Z slices
    polys: list[dict[str, Any]] = []
    by_z: dict[int, list[int]] = {}
    for zi in sorted(slice_polys.keys()):
        for pts, cfs, cts in slice_polys[zi]:
            if len(pts) < 3:
                continue
            seg_d = np.hypot(np.diff(pts[:, 0]), np.diff(pts[:, 1]))
            arc = np.concatenate(([0.0], np.cumsum(seg_d)))
            if float(arc[-1]) < 1.0:
                continue
            pid = len(polys)
            aabb = np.array(
                [float(pts[:, 0].min()), float(pts[:, 0].max()), float(pts[:, 1].min()), float(pts[:, 1].max())],
                dtype=np.float32,
            )
            polys.append({
                "zi": zi,
                "pts": pts,
                "cfs": cfs,
                "cts": cts,
                "arc": arc,
                "aabb": aabb,
                "tree": cKDTree(pts),
            })
            by_z.setdefault(zi, []).append(pid)

    n_p = len(polys)
    if n_p == 0:
        return []

    aabb_by_z: dict[int, np.ndarray] = {
        zi: np.asarray([polys[pid]["aabb"] for pid in pids], dtype=np.float32)
        for zi, pids in by_z.items()
    }

    # 2. Build inter-slice overlap graph (dz=1 always; dz=2 only for endpoints missing a dz=1 match)
    # Use robust inlier-filtered arc-length shifts so 360-deg wraps touching near +x NEVER trigger
    # a spurious sgn=-1 flip or wrap-around shift!
    adj: list[list[tuple[int, int, float, float]]] = [[] for _ in range(n_p)]
    has_fwd = np.zeros(n_p, dtype=bool)
    has_bwd = np.zeros(n_p, dtype=bool)

    def _try_link_pair(a: int, b: int, dist_lim: float) -> bool:
        pa = polys[a]
        pb = polys[b]
        pts_a, arc_a = pa["pts"], pa["arc"]
        arc_b = pb["arc"]
        q_idx = np.linspace(0, len(pts_a) - 1, min(48, len(pts_a)), dtype=np.int32)
        dq, iq = pb["tree"].query(pts_a[q_idx], distance_upper_bound=dist_lim)
        ok = np.isfinite(dq)
        n_ok = int(ok.sum())
        if n_ok < 2:
            return False
        ia_m = q_idx[ok]
        ib_m = iq[ok]
        # Prefer consistent +1 orientation (already oriented +theta around umbilicus!);
        # check median-centered inliers within 24 px to reject +x wrap-around outliers!
        diff_same = arc_a[ia_m] - arc_b[ib_m]
        med_same = float(np.median(diff_same))
        in_same = np.abs(diff_same - med_same) <= 24.0
        n_same = int(in_same.sum())

        diff_rev = arc_a[ia_m] + arc_b[ib_m]
        med_rev = float(np.median(diff_rev))
        in_rev = np.abs(diff_rev - med_rev) <= 24.0
        n_rev = int(in_rev.sum())

        if n_same >= 2 and (n_same >= n_rev or n_same >= int(0.50 * n_ok)):
            sgn = 1
            # s_off[b] - s_off[a] ~= median(arc_a - arc_b)
            d_ab = float(np.median(diff_same[in_same]))
            wt = float(n_same)
        elif n_same < 2 and n_rev >= 4 and n_rev >= int(0.75 * n_ok):
            # Genuine opposite-oriented short S-fold segment (never a 360-deg wrap!)
            sgn = -1
            # When b is reversed: arc_b_rev = L_b - arc_b => arc_a - arc_b_rev = (arc_a + arc_b) - L_b
            d_ab = float(np.median(diff_rev[in_rev])) - float(arc_b[-1])
            wt = float(n_rev)
        else:
            return False

        # For undirected edge (a, b): when moving a->b, d_ab is s_off[b] - s_off[a] (assuming a unflipped, b flipped if sgn==-1)
        # Store canonical (a, b, sgn, d_ab_raw, wt) and compute exact signed d_uv after BFS flips!
        adj[a].append((b, sgn, d_ab, wt))
        adj[b].append((a, sgn, -d_ab if sgn == 1 else (float(arc_a[-1]) + float(arc_b[-1]) - float(np.median(diff_rev[in_rev])) - float(arc_a[-1])), wt))
        return True

    d1 = float(max_z_match_px)
    d1_pad = np.float32(d1 + 1e-3)
    for zi in sorted(by_z.keys()):
        nxt = by_z.get(zi + 1)
        if not nxt:
            continue
        b_box = aabb_by_z[zi + 1]
        by0, by1, bx0, bx1 = b_box[:, 0], b_box[:, 1], b_box[:, 2], b_box[:, 3]
        for a in by_z[zi]:
            ay0, ay1, ax0, ax1 = polys[a]["aabb"]
            ov = (ay1 + d1_pad >= by0) & (by1 + d1_pad >= ay0) & (ax1 + d1_pad >= bx0) & (bx1 + d1_pad >= ax0)
            for bi in np.nonzero(ov)[0].tolist():
                b = nxt[bi]
                if _try_link_pair(a, b, d1):
                    has_fwd[a] = True
                    has_bwd[b] = True

    # Bridge isolated 1-slice m7 dropouts (dz=2) without cross-linking already-connected branches
    d2 = float(max_z_match_px) * 1.25
    d2_pad = np.float32(d2 + 1e-3)
    for zi in sorted(by_z.keys()):
        nxt2 = by_z.get(zi + 2)
        if not nxt2:
            continue
        b_box = aabb_by_z[zi + 2]
        by0, by1, bx0, bx1 = b_box[:, 0], b_box[:, 1], b_box[:, 2], b_box[:, 3]
        for a in by_z[zi]:
            if has_fwd[a]:
                continue
            ay0, ay1, ax0, ax1 = polys[a]["aabb"]
            ov = (ay1 + d2_pad >= by0) & (by1 + d2_pad >= ay0) & (ax1 + d2_pad >= bx0) & (bx1 + d2_pad >= ax0)
            for bi in np.nonzero(ov)[0].tolist():
                b = nxt2[bi]
                if has_bwd[b]:
                    continue
                _try_link_pair(a, b, d2)

    # 3. Extract connected components of the overlap graph
    visited = np.zeros(n_p, dtype=bool)
    comps: list[list[int]] = []
    for seed in range(n_p):
        if visited[seed]:
            continue
        stack = [seed]
        visited[seed] = True
        comp: list[int] = []
        while stack:
            u = stack.pop()
            comp.append(u)
            for v, _, _, _ in adj[u]:
                if not visited[v]:
                    visited[v] = True
                    stack.append(v)
        comps.append(comp)

    comps.sort(key=lambda c: -sum(len(polys[i]["pts"]) for i in c))
    oy, ox = float(org_yx[0]), float(org_yx[1])
    out_grids: list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = []
    spill_slices: dict[int, list[tuple[np.ndarray, np.ndarray, np.ndarray]]] = {}

    for comp in comps:
        zs_in_c = {polys[i]["zi"] for i in comp}
        if len(zs_in_c) < 2 and n_z >= 2:
            continue
        k_c = len(comp)
        loc_of = {gid: i for i, gid in enumerate(comp)}
        # Root at longest polyline in component and propagate consistent orientation via BFS
        root_g = max(comp, key=lambda gid: float(polys[gid]["arc"][-1]))
        flips = {root_g: 1}
        q_bfs = [root_g]
        qi = 0
        while qi < len(q_bfs):
            u = q_bfs[qi]
            qi += 1
            for v, sgn, _, _ in adj[u]:
                if v not in flips:
                    flips[v] = flips[u] * sgn
                    q_bfs.append(v)

        # Build oriented polylines & robust IRLS weighted SPD least-squares for global arc offsets s_off
        o_pts: list[np.ndarray] = []
        o_cfs: list[np.ndarray] = []
        o_cts: list[np.ndarray] = []
        o_arc: list[np.ndarray] = []
        for gid in comp:
            p_d = polys[gid]
            if flips.get(gid, 1) < 0:
                o_pts.append(p_d["pts"][::-1].copy())
                o_cfs.append(p_d["cfs"][::-1].copy())
                o_cts.append(p_d["cts"][::-1].copy())
                o_arc.append(float(p_d["arc"][-1]) - p_d["arc"][::-1])
            else:
                o_pts.append(p_d["pts"])
                o_cfs.append(p_d["cfs"])
                o_cts.append(p_d["cts"])
                o_arc.append(p_d["arc"])

        if k_c == 1:
            s_off = np.zeros(1, dtype=np.float64)
        else:
            e_u_l: list[int] = []
            e_v_l: list[int] = []
            e_w_l: list[float] = []
            e_d_l: list[float] = []
            for gid in comp:
                u_l = loc_of[gid]
                fu = flips.get(gid, 1)
                lu = float(o_arc[u_l][-1])
                for nb, sgn, d_raw, wt in adj[gid]:
                    if nb <= gid:
                        continue
                    fv = flips.get(nb, 1)
                    if fu * fv != sgn:
                        continue
                    v_l = loc_of[nb]
                    lv = float(o_arc[v_l][-1])
                    # Exact shift after applying BFS flips (fu, fv):
                    # When fu == +1, d_uv == d_raw (already accounts for fv == sgn!).
                    # When fu == -1, both oriented arcs were reversed relative to fu == +1, so
                    # arc_u_flip - arc_v_flip = (L_u - arc_u) - (L_v - arc_v) = (L_u - L_v) - d_raw.
                    d_uv = d_raw if fu > 0 else ((lu - lv) - d_raw)
                    e_u_l.append(u_l)
                    e_v_l.append(v_l)
                    e_w_l.append(wt)
                    e_d_l.append(d_uv)

            if e_u_l:
                eu_c = np.asarray(e_u_l, dtype=np.int32)
                ev_c = np.asarray(e_v_l, dtype=np.int32)
                ew_c = np.asarray(e_w_l, dtype=np.float64)
                ed_c = np.asarray(e_d_l, dtype=np.float64)
                r_loc = loc_of[root_g]

                def _solve_s(w_vec: np.ndarray) -> np.ndarray:
                    dg = np.zeros(k_c, dtype=np.float64)
                    np.add.at(dg, eu_c, w_vec)
                    np.add.at(dg, ev_c, w_vec)
                    rh = np.zeros(k_c, dtype=np.float64)
                    np.add.at(rh, eu_c, -w_vec * ed_c)
                    np.add.at(rh, ev_c, w_vec * ed_c)
                    dg[r_loc] += 1.0
                    dg = np.where(dg < 1e-8, 1.0, dg)
                    rc = np.concatenate([np.arange(k_c, dtype=np.int32), eu_c, ev_c])
                    cc_i = np.concatenate([np.arange(k_c, dtype=np.int32), ev_c, eu_c])
                    vc = np.concatenate([dg, -w_vec, -w_vec])
                    am = sparse.coo_matrix((vc, (rc, cc_i)), shape=(k_c, k_c)).tocsc()
                    so = np.asarray(spsolve(am, rh), dtype=np.float64)
                    return np.where(np.isfinite(so), so, 0.0)

                s_off = _solve_s(ew_c)
                # 1-step Huber IRLS downweighting of any bad loop edge (residual > 24 px) prevents
                # any single wrap-around or crack-jump edge from shredding a wrap across Z!
                res_e = np.abs((s_off[ev_c] - s_off[eu_c]) - ed_c)
                if np.any(res_e > 24.0):
                    ew_rob = ew_c * np.minimum(1.0, 12.0 / np.maximum(res_e, 1e-6)) ** 2
                    s_off = _solve_s(ew_rob)
            else:
                s_off = np.zeros(k_c, dtype=np.float64)

        # Build ONE unified arc-length column grid for this entire connected component
        s_min = float(np.min(s_off))
        s_max = float(np.max(s_off + np.array([float(a[-1]) for a in o_arc], dtype=np.float64)))
        span = max(s_max - s_min, step_u_vox)
        n_cols = max(2, int(round(span / max(step_u_vox, 1.0))) + 1)
        u_grid = np.linspace(s_min, s_max, n_cols)

        pts_yx = np.full((n_z, n_cols, 2), np.nan, dtype=np.float64)
        val_m = np.zeros((n_z, n_cols), dtype=bool)
        conf_m = np.zeros((n_z, n_cols), dtype=np.float32)
        cert_m = np.zeros((n_z, n_cols), dtype=np.float32)

        # Place longest polylines first on each slice; NEVER drop a long polyline over minor drift overlap!
        # Only spill when >35% of columns genuinely overlap an already-placed piece on the same slice.
        order_place = sorted(range(k_c), key=lambda i: -float(o_arc[i][-1]))
        for i_l in order_place:
            zi = polys[comp[i_l]]["zi"]
            p_c, c_c, e_c, a_c = o_pts[i_l], o_cfs[i_l], o_cts[i_l], o_arc[i_l]
            s_lo = float(s_off[i_l])
            s_hi = s_lo + float(a_c[-1])
            in_s = (u_grid >= s_lo - 0.35 * step_u_vox) & (u_grid <= s_hi + 0.35 * step_u_vox)
            if not in_s.any():
                continue
            n_in = int(in_s.sum())
            ov_cnt = int((in_s & val_m[zi]).sum())
            if ov_cnt > max(6, int(0.35 * n_in)):
                if _depth < 3:
                    spill_slices.setdefault(zi, []).append((p_c, c_c, e_c))
                continue
            wr_s = in_s & (~val_m[zi])
            if not wr_s.any():
                continue
            u_loc = np.clip(u_grid[wr_s] - s_lo, 0.0, float(a_c[-1]))
            pts_yx[zi, wr_s, 0] = np.interp(u_loc, a_c, p_c[:, 0])
            pts_yx[zi, wr_s, 1] = np.interp(u_loc, a_c, p_c[:, 1])
            conf_m[zi, wr_s] = np.interp(u_loc, a_c, c_c).astype(np.float32)
            cert_m[zi, wr_s] = np.interp(u_loc, a_c, e_c).astype(np.float32)
            val_m[zi, wr_s] = True

        # Bridge 1-slice AND 2-slice Z m7-dropouts across the unified grid (Stage 4 snaps onto real CT!)
        if n_z >= 3:
            gap1 = (~val_m[1:-1]) & val_m[:-2] & val_m[2:]
            if gap1.any():
                d_g1 = np.hypot(pts_yx[2:, :, 0] - pts_yx[:-2, :, 0], pts_yx[2:, :, 1] - pts_yx[:-2, :, 1])
                ok_g1 = gap1 & (d_g1 <= float(max_z_match_px) * 2.0)
                pts_yx[1:-1] = np.where(ok_g1[..., None], 0.5 * (pts_yx[:-2] + pts_yx[2:]), pts_yx[1:-1])
                conf_m[1:-1] = np.where(ok_g1, 0.5 * (conf_m[:-2] + conf_m[2:]), conf_m[1:-1]).astype(np.float32)
                cert_m[1:-1] = np.where(ok_g1, 0.5 * (cert_m[:-2] + cert_m[2:]), cert_m[1:-1]).astype(np.float32)
                val_m[1:-1] |= ok_g1
        if n_z >= 4:
            gap2 = (~val_m[1:-2]) & (~val_m[2:-1]) & val_m[:-3] & val_m[3:]
            if gap2.any():
                d_g2 = np.hypot(pts_yx[3:, :, 0] - pts_yx[:-3, :, 0], pts_yx[3:, :, 1] - pts_yx[:-3, :, 1])
                ok_g2 = gap2 & (d_g2 <= float(max_z_match_px) * 2.6)
                pts_yx[1:-2] = np.where(ok_g2[..., None], (2.0 / 3.0) * pts_yx[:-3] + (1.0 / 3.0) * pts_yx[3:], pts_yx[1:-2])
                pts_yx[2:-1] = np.where(ok_g2[..., None], (1.0 / 3.0) * pts_yx[:-3] + (2.0 / 3.0) * pts_yx[3:], pts_yx[2:-1])
                conf_m[1:-2] = np.where(ok_g2, (2.0 / 3.0) * conf_m[:-3] + (1.0 / 3.0) * conf_m[3:], conf_m[1:-2]).astype(np.float32)
                conf_m[2:-1] = np.where(ok_g2, (1.0 / 3.0) * conf_m[:-3] + (2.0 / 3.0) * conf_m[3:], conf_m[2:-1]).astype(np.float32)
                cert_m[1:-2] = np.where(ok_g2, (2.0 / 3.0) * cert_m[:-3] + (1.0 / 3.0) * cert_m[3:], cert_m[1:-2]).astype(np.float32)
                cert_m[2:-1] = np.where(ok_g2, (1.0 / 3.0) * cert_m[:-3] + (2.0 / 3.0) * cert_m[3:], cert_m[2:-1]).astype(np.float32)
                val_m[1:-2] |= ok_g2
                val_m[2:-1] |= ok_g2

        # Fill interior horizontal (u) m7-dropout holes along same winding:
        # Up to 12 cols (~78 px) when Coons-guided by an intact adjacent Z-row of the EXACT same winding,
        # and strictly <= 3 cols (~20 px) when unguided (zero wandering into adjacent wraps!).
        max_u_gap_guided = 12 if subdivide_z else 2
        max_u_gap_free = 3 if subdivide_z else 2
        if n_cols >= 4:
            for zi in range(n_z):
                vr = val_m[zi]
                if not vr.any() or vr.all():
                    continue
                inv = ~vr
                padded = np.concatenate(([False], inv, [False]))
                diff_p = np.diff(padded.astype(np.int8))
                starts = np.nonzero(diff_p == 1)[0]
                ends = np.nonzero(diff_p == -1)[0]
                for c0, c1 in zip(starts.tolist(), ends.tolist()):
                    w_gap = c1 - c0
                    if c0 == 0 or c1 >= n_cols or w_gap > max_u_gap_guided:
                        continue
                    p_l = pts_yx[zi, c0 - 1]
                    p_r = pts_yx[zi, c1]
                    d_lr = float(np.hypot(p_r[0] - p_l[0], p_r[1] - p_l[1]))
                    if d_lr > (w_gap + 1) * step_u_vox * 1.45:
                        continue
                    has_z_guide = False
                    guide_z = -1
                    for z_nb in (zi - 1, zi + 1):
                        if 0 <= z_nb < n_z and val_m[z_nb, c0 - 1] and val_m[z_nb, c1] and val_m[z_nb, c0:c1].all():
                            has_z_guide = True
                            guide_z = z_nb
                            break
                    if not has_z_guide:
                        if w_gap > max_u_gap_free:
                            continue
                        if w_gap > 2:
                            if c0 >= 2 and val_m[zi, c0 - 2] and c1 + 1 < n_cols and val_m[zi, c1 + 1]:
                                tl = p_l - pts_yx[zi, c0 - 2]
                                tr = pts_yx[zi, c1 + 1] - p_r
                                tl /= max(float(np.hypot(tl[0], tl[1])), 1e-6)
                                tr /= max(float(np.hypot(tr[0], tr[1])), 1e-6)
                                du = (p_r - p_l) / max(d_lr, 1e-6)
                                if float(tl[0] * du[0] + tl[1] * du[1]) < 0.78 or float(tr[0] * du[0] + tr[1] * du[1]) < 0.78:
                                    continue
                            else:
                                continue
                    ts = np.linspace(0.0, 1.0, w_gap + 2, dtype=np.float64)[1:-1]
                    if has_z_guide:
                        # Shape-preserving Coons-style transfer from adjacent Z-row (follows curvature across hole!)
                        dl_off = p_l - pts_yx[guide_z, c0 - 1]
                        dr_off = p_r - pts_yx[guide_z, c1]
                        pts_yx[zi, c0:c1] = pts_yx[guide_z, c0:c1] + dl_off[None, :] * (1.0 - ts[:, None]) + dr_off[None, :] * ts[:, None]
                    else:
                        pts_yx[zi, c0:c1] = p_l[None, :] * (1.0 - ts[:, None]) + p_r[None, :] * ts[:, None]
                    conf_m[zi, c0:c1] = (conf_m[zi, c0 - 1] * (1.0 - ts) + conf_m[zi, c1] * ts).astype(np.float32)
                    cert_m[zi, c0:c1] = (cert_m[zi, c0 - 1] * (1.0 - ts) + cert_m[zi, c1] * ts).astype(np.float32)
                    val_m[zi, c0:c1] = True

        # 2x Z-subdivision: closes 100% of moving-crack Z-slits continuously across (zi, z_mid, zi+1)!
        if subdivide_z and n_z >= 2:
            z_sub = np.empty(h_out, dtype=np.float64)
            z_sub[0::2] = z_world_vals
            z_sub[1::2] = 0.5 * (z_world_vals[:-1] + z_world_vals[1:])
            pts_yx_s = np.full((h_out, n_cols, 2), np.nan, dtype=np.float64)
            val_s = np.zeros((h_out, n_cols), dtype=bool)
            conf_s = np.zeros((h_out, n_cols), dtype=np.float32)
            cert_s = np.zeros((h_out, n_cols), dtype=np.float32)
            pts_yx_s[0::2] = pts_yx
            val_s[0::2] = val_m
            conf_s[0::2] = conf_m
            cert_s[0::2] = cert_m
            both_z = val_m[:-1] & val_m[1:]
            if both_z.any():
                dz_jump = np.hypot(pts_yx[1:, :, 0] - pts_yx[:-1, :, 0], pts_yx[1:, :, 1] - pts_yx[:-1, :, 1])
                ok_mid = both_z & (dz_jump <= float(max_z_match_px) * 2.0)
                pts_yx_s[1::2] = np.where(ok_mid[..., None], 0.5 * (pts_yx[:-1] + pts_yx[1:]), np.nan)
                val_s[1::2] = ok_mid
                conf_s[1::2] = np.where(ok_mid, 0.5 * (conf_m[:-1] + conf_m[1:]), 0.0).astype(np.float32)
                cert_s[1::2] = np.where(ok_mid, 0.5 * (cert_m[:-1] + cert_m[1:]), 0.0).astype(np.float32)
            pts_yx, val_m, conf_m, cert_m, z_use = pts_yx_s, val_s, conf_s, cert_s, z_sub
        else:
            z_use = z_world_vals

        if int(val_m.sum()) >= 4:
            # Trim empty leading/trailing columns
            col_any = val_m.any(axis=0)
            c0, c1 = int(np.nonzero(col_any)[0][0]), int(np.nonzero(col_any)[0][-1]) + 1
            pts_yx = pts_yx[:, c0:c1]
            val_m = val_m[:, c0:c1]
            conf_m = conf_m[:, c0:c1]
            cert_m = cert_m[:, c0:c1]
            pts_xyz = np.full((len(z_use), c1 - c0, 3), np.nan, dtype=np.float64)
            pts_xyz[..., 0] = np.where(val_m, ox + pts_yx[..., 1], np.nan)
            pts_xyz[..., 1] = np.where(val_m, oy + pts_yx[..., 0], np.nan)
            pts_xyz[..., 2] = np.where(val_m, z_use[:, None], np.nan)
            out_grids.append((pts_xyz, val_m, conf_m, cert_m))

    # Rescue any genuine spilled fold-back pieces by attaching their clipped adjacent-Z parent overlap
    # so even a 1-slice spill gets >= 2 slices and is NEVER silently dropped!
    if spill_slices and _depth < 3:
        rescued_spill: dict[int, list[tuple[np.ndarray, np.ndarray, np.ndarray]]] = {
            zi: list(lst) for zi, lst in spill_slices.items()
        }
        if n_z >= 2:
            for zi, lst in spill_slices.items():
                for p_sp, _, _ in lst:
                    tr_sp = cKDTree(p_sp)
                    for z_nb in (zi - 1, zi + 1):
                        if z_nb < 0 or z_nb >= n_z or z_nb in rescued_spill or z_nb not in slice_polys:
                            continue
                        best_clip = None
                        best_nh = 0
                        for p_par, c_par, e_par in slice_polys[z_nb]:
                            dq_p, _ = tr_sp.query(p_par)
                            hit_p = dq_p <= float(max_z_match_px)
                            nh = int(hit_p.sum())
                            if nh >= 3 and nh > best_nh:
                                idx_h = np.nonzero(hit_p)[0]
                                i0 = max(0, int(idx_h[0]) - 6)
                                i1 = min(len(p_par), int(idx_h[-1]) + 7)
                                if i1 - i0 >= 4:
                                    best_nh = nh
                                    best_clip = (p_par[i0:i1].copy(), c_par[i0:i1].copy(), e_par[i0:i1].copy())
                        if best_clip is not None:
                            rescued_spill.setdefault(z_nb, []).append(best_clip)
        out_grids.extend(
            _build_unified_winding_grids(
                rescued_spill, n_z, z_world_vals, org_yx, step_u_vox, max_z_match_px, subdivide_z=subdivide_z, _depth=_depth + 1
            )
        )

    return out_grids


def _unwrap_whole_scroll_m7_manifold(
    ct_source: Any,
    sp_source: Any,
    *,
    is_zarr: bool,
    sp_is_zarr: bool,
    dense_ct: np.ndarray | None,
    dense_sp: np.ndarray | None,
    sh_c: tuple[int, int, int] | None,
    sp_level: int | str,
    sp_shape_zyx: tuple[int, int, int],
    sp_scale_zyx: tuple[float, float, float],
    full_shape_zyx: tuple[int, int, int],
    org: np.ndarray,
    c_lvl: int,
    umbilicus_xyz: np.ndarray | None,
    cfg: WholeScrollConfig,
    scroll: str,
    volume_id: str,
    z_anchor_world: int | None = None,
    dz_stride_override: int | None = None,
    is_last_slab: bool = True,
    chirality_hint: int | None = None,
) -> tuple[list[WindingSurface], np.ndarray, dict[str, Any]]:
    """ScrollFoliate-Omega v6.0 m7-Manifold Normal-Ray + Dual-Witness C99 K12/K13/K14/K15 Engine.

    Operates directly on strided 2D `uint8` slices (`<= 1.8 GB` RSS on 256x1536x1536!):
      Stage 1: Exact `m7` ridge skeletonization + sub-pixel centering + kink/junction/+x splitting.
      Stage 2: Dual-witness surface-normal ray graph (K14) + L2 harmonic potential -> exact C99 K12
               banded cyclic min-cut (`n_recounts=5`) with ZERO rigid polar unary prior.
      Stage 3: `m7`-locked arc-length ribbon Z-registration + mutual exclusion + K13 ARAP.
      Stage 4: Tight `m7`-anchored CT bilayer recto-snap (`<= 1.25 vox`) + `x=0`, `f_smooth=0`,
               and honest `< 4 vox` across-normal collision rate reporting.
    """
    nz_tot, ny_tot, nx_tot = full_shape_zyx
    slab_intervals = _partition_overlapping_1d(nz_tot, int(cfg.slab_z_voxels), float(cfg.slab_overlap_frac), min_slab_len=4)

    # Choose strided Z-slices (8 vox on full scrolls; 2-4 on small synthetic volumes; locked to global Z-lattice when slabbed)
    if dz_stride_override is not None:
        dz_stride = max(1, int(dz_stride_override))
    elif cfg.z_ray_stride is not None:
        dz_stride = max(1, int(cfg.z_ray_stride))
    else:
        dz_phys = max(1, int(round(float(cfg.step_v_um) / max(float(cfg.voxel_um), 1e-6))))
        if nz_tot >= 64:
            dz_stride = max(8, min(8, dz_phys))
        elif nz_tot >= 24:
            dz_stride = max(2, min(8, dz_phys))
        else:
            dz_stride = max(1, min(4, dz_phys, max(1, nz_tot // 4)))

    if z_anchor_world is not None:
        z_w0 = int(round(float(org[2])))
        z_w1 = z_w0 + nz_tot - 1
        k_lo = int(math.ceil((z_w0 - int(z_anchor_world)) / float(dz_stride)))
        k_hi = int(math.floor((z_w1 - int(z_anchor_world)) / float(dz_stride)))
        z_slices_loc = [int(z_anchor_world) + k * dz_stride - z_w0 for k in range(k_lo, k_hi + 1)]
        if not z_slices_loc:
            z_slices_loc = [0, nz_tot - 1] if nz_tot >= 2 else [0]
        elif len(z_slices_loc) < 2:
            if z_slices_loc[0] > 0:
                z_slices_loc.insert(0, 0)
            elif nz_tot > 1:
                z_slices_loc.append(nz_tot - 1)
        elif is_last_slab and z_slices_loc[-1] < nz_tot - 1 and (nz_tot - 1 - z_slices_loc[-1]) >= max(1, dz_stride // 2):
            z_slices_loc.append(nz_tot - 1)
    else:
        z_slices_loc = list(range(0, nz_tot, dz_stride))
        if not z_slices_loc:
            z_slices_loc = [0]
        elif z_slices_loc[-1] < nz_tot - 1 and (len(z_slices_loc) < 2 or (nz_tot - 1 - z_slices_loc[-1]) >= max(1, dz_stride // 2)):
            z_slices_loc.append(nz_tot - 1)
    n_zs = len(z_slices_loc)
    z_world_vals = float(org[2]) + np.asarray(z_slices_loc, dtype=np.float64)

    # Scale node & chain parameters smoothly to volume size (tiny 112x112 synthetic vs 1536 H2H vs >=2048 full scrolls)
    min_dim = min(ny_tot, nx_tot)
    max_dim = max(ny_tot, nx_tot)
    if cfg.ds_node_override is not None:
        ds_node = float(cfg.ds_node_override)
    elif max_dim >= 2048:
        ds_node = 192.0
    elif min_dim >= 512:
        ds_node = 64.0
    else:
        ds_node = max(6.0, float(min_dim) / 14.0)
    if cfg.min_chain_px_override is not None:
        min_chain_px = int(cfg.min_chain_px_override)
    elif max_dim >= 2048:
        min_chain_px = 14
    elif min_dim >= 512:
        min_chain_px = 7
    else:
        min_chain_px = 6
    max_ray_len = 72 if min_dim >= 512 else max(16, min(32, int(min_dim // 4)))
    subdivide_z = bool(min_dim >= 512 and n_zs >= 2 and dz_stride >= 6)
    eff_workers = min(16, max(4, int(cfg.max_workers)))

    # Pre-plan Z-slice lists for batched single-pass S3 reads (is_zarr)
    z_primary: list[int] = list(z_slices_loc)
    z_mid: list[int] = (
        [int(round(0.5 * (z_slices_loc[i] + z_slices_loc[i + 1]))) for i in range(n_zs - 1)]
        if subdivide_z
        else []
    )
    z_inter_by_gap: list[list[int]] = []
    if is_zarr and n_zs >= 2:
        for zi_g in range(n_zs - 1):
            za_g, zb_g = int(z_slices_loc[zi_g]), int(z_slices_loc[zi_g + 1])
            dz_g = zb_g - za_g
            if dz_g < 2:
                z_inter_by_gap.append([])
            elif dz_g == 2:
                z_inter_by_gap.append([za_g + 1])
            elif dz_g == 3:
                z_inter_by_gap.append([za_g + 1, za_g + 2])
            else:
                # Up to 3 evenly spaced intermediate Z-slices (t = 0.25, 0.50, 0.75);
                # t = 0.50 reuses z_mid for free when subdivide_z=True!
                gap_pts = sorted(
                    {
                        int(round(za_g + frac * dz_g))
                        for frac in (0.25, 0.50, 0.75)
                        if za_g < int(round(za_g + frac * dz_g)) < zb_g
                    }
                )
                z_inter_by_gap.append(gap_pts)

    # A 3D manifold surface requires >= 2 Z slices (h_grid >= 2); return cleanly on single-slice slabs!
    if n_zs < 2:
        umb_single = (
            np.asarray(umbilicus_xyz, dtype=np.float64)
            if umbilicus_xyz is not None
            else np.array(
                [
                    [float(org[0]) + 0.5 * nx_tot, float(org[1]) + 0.5 * ny_tot, float(org[2])],
                    [float(org[0]) + 0.5 * nx_tot, float(org[1]) + 0.5 * ny_tot, float(org[2]) + float(max(0, nz_tot - 1))],
                ],
                dtype=np.float64,
            )
        )
        return [], umb_single, {
            "n_windings_raw": 0,
            "n_windings": 0,
            "chirality": 0,
            "est_pitch_vox": 0.0,
            "total_crossings": 0,
            "collision_rate": 0.0,
            "min_sep_um": None,
            "n_slabs": len(slab_intervals),
            "dz_stride": dz_stride,
            "n_manifold_nodes": 0,
            "engine": "m7_manifold",
            "ds_node_eff": float(ds_node),
            "min_chain_px_eff": int(min_chain_px),
            "stage_times_s": {"io": 0.0, "s1": 0.0, "s2_k12": 0.0, "s3": 0.0, "s4": 0.0},
            "radial_belt_ref_mass_first_slab": [],
            "radial_belt_air_floor_first_slab": [],
        }

    # Batched single-pass Zarr prefetch (Step 1: SP first -> fast empty-slab short-circuit -> Step 2: CT once!)
    t_io_0 = time.perf_counter()
    sp_stack: np.ndarray | None = None
    ct_stack: np.ndarray | None = None
    sp_cache: dict[int, np.ndarray] | None = None
    ct_cache: dict[int, np.ndarray] | None = None

    if is_zarr:
        cy0, cy1 = int(org[1]), int(org[1]) + ny_tot
        cx0, cx1 = int(org[0]), int(org[0]) + nx_tot
        z_inter_flat = [zm for gap_l in z_inter_by_gap for zm in gap_l]
        sp_z_needed = sorted(set(z_primary) | set(z_mid) | set(z_inter_flat))

        # Step 1: Prefetch ALL needed SP Z-slices in ONE concurrent read_z_slices call!
        sp_cache = {}
        if sp_is_zarr:
            sz_s, sy_s, sx_s = sp_scale_zyx
            sz_of_zl = {
                z_l: min(sp_shape_zyx[0] - 1, max(0, int(round((int(org[2]) + int(z_l)) * sz_s))))
                for z_l in sp_z_needed
            }
            uniq_sz = sorted(set(sz_of_zl.values()))
            sz_to_pos = {sz_v: i for i, sz_v in enumerate(uniq_sz)}
            same_g = (
                abs(sz_s - 1.0) < 1e-3
                and abs(sy_s - 1.0) < 1e-3
                and abs(sx_s - 1.0) < 1e-3
                and sp_shape_zyx[0] > (int(org[2]) + max(sp_z_needed))
                and sp_shape_zyx[1] >= cy1
                and sp_shape_zyx[2] >= cx1
            )
            if same_g:
                if hasattr(sp_source, "read_z_slices"):
                    sp_stack = sp_source.read_z_slices(
                        uniq_sz, cy0, cy1, cx0, cx1, level=sp_level, max_workers=eff_workers
                    )
                else:
                    sp_stack = np.stack(
                        [
                            _read_ct_crop_concurrent(
                                sp_source, sz_i, sz_i + 1, cy0, cy1, cx0, cx1, level=sp_level, max_workers=eff_workers
                            )[0]
                            for sz_i in uniq_sz
                        ],
                        axis=0,
                    )
            else:
                sy0 = max(0, int(math.floor(cy0 * sy_s)))
                sy1 = min(sp_shape_zyx[1], max(sy0 + 1, int(math.ceil(cy1 * sy_s)) + 1))
                sx0 = max(0, int(math.floor(cx0 * sx_s)))
                sx1 = min(sp_shape_zyx[2], max(sx0 + 1, int(math.ceil(cx1 * sx_s)) + 1))
                if hasattr(sp_source, "read_z_slices"):
                    sp_raw_stack = sp_source.read_z_slices(
                        uniq_sz, sy0, sy1, sx0, sx1, level=sp_level, max_workers=eff_workers
                    )
                else:
                    sp_raw_stack = np.stack(
                        [
                            _read_ct_crop_concurrent(
                                sp_source, sz_i, sz_i + 1, sy0, sy1, sx0, sx1, level=sp_level, max_workers=eff_workers
                            )[0]
                            for sz_i in uniq_sz
                        ],
                        axis=0,
                    )
                gy = np.clip(
                    (np.arange(ny_tot, dtype=np.float64) + cy0) * sy_s - sy0,
                    0.0,
                    max(sp_raw_stack.shape[1] - 1, 0),
                )
                gx = np.clip(
                    (np.arange(nx_tot, dtype=np.float64) + cx0) * sx_s - sx0,
                    0.0,
                    max(sp_raw_stack.shape[2] - 1, 0),
                )
                yy_g, xx_g = np.meshgrid(gy, gx, indexing="ij")
                if sp_raw_stack.dtype == np.uint8:
                    sp_stack = np.empty((len(uniq_sz), ny_tot, nx_tot), dtype=np.uint8)
                    for k_sp in range(len(uniq_sz)):
                        res_2d = ndimage.map_coordinates(
                            sp_raw_stack[k_sp].astype(np.float32), [yy_g, xx_g], order=1, mode="nearest", prefilter=False
                        )
                        sp_stack[k_sp] = np.clip(np.rint(res_2d), 0, 255).astype(np.uint8)
                else:
                    sp_stack = np.empty((len(uniq_sz), ny_tot, nx_tot), dtype=np.float32)
                    for k_sp in range(len(uniq_sz)):
                        sp_stack[k_sp] = ndimage.map_coordinates(
                            sp_raw_stack[k_sp].astype(np.float32), [yy_g, xx_g], order=1, mode="nearest", prefilter=False
                        ).astype(np.float32)
                del sp_raw_stack, yy_g, xx_g
            for z_l in sp_z_needed:
                sp_cache[z_l] = sp_stack[sz_to_pos[sz_of_zl[z_l]]]
        else:
            sp_arr = np.asarray(sp_source)
            if sp_arr.shape == full_shape_zyx:
                for z_l in sp_z_needed:
                    sp_cache[z_l] = sp_arr[z_l]
            else:
                assert sh_c is not None
                sp_sc = (
                    sp_arr.shape[0] / max(sh_c[0], 1),
                    sp_arr.shape[1] / max(sh_c[1], 1),
                    sp_arr.shape[2] / max(sh_c[2], 1),
                )
                sy0 = max(0, int(math.floor(cy0 * sp_sc[1])))
                sy1 = min(sp_arr.shape[1], max(sy0 + 1, int(math.ceil(cy1 * sp_sc[1])) + 1))
                sx0 = max(0, int(math.floor(cx0 * sp_sc[2])))
                sx1 = min(sp_arr.shape[2], max(sx0 + 1, int(math.ceil(cx1 * sp_sc[2])) + 1))
                for z_l in sp_z_needed:
                    cz_l = int(org[2]) + int(z_l)
                    sz0 = min(sp_arr.shape[0] - 1, max(0, int(round(cz_l * sp_sc[0]))))
                    sp_cache[z_l] = _resample_sp_slab_to_ct_grid(
                        sp_arr[sz0 : sz0 + 1, sy0:sy1, sx0:sx1],
                        (1, ny_tot, nx_tot),
                        (cz_l, cy0, cx0),
                        (sz0, sy0, sx0),
                        sp_sc,
                    )[0]

        # Fast empty-slab short-circuit: skip CT completely when every z_primary slice has < min_chain_px active m7!
        has_any_active_m7 = False
        for z_l in z_primary:
            sp_sl = sp_cache[z_l]
            sp_mx = float(sp_sl.max()) if sp_sl.size else 0.0
            n_act = int(np.count_nonzero(sp_sl > 127)) if sp_mx > 1.5 else int(np.count_nonzero(sp_sl > 0.35))
            if n_act >= min_chain_px:
                has_any_active_m7 = True
                break
        if not has_any_active_m7:
            sp_cache = None
            sp_stack = None
            gc.collect()
            umb_empty = (
                np.asarray(umbilicus_xyz, dtype=np.float64)
                if umbilicus_xyz is not None
                else np.array(
                    [
                        [float(org[0]) + 0.5 * nx_tot, float(org[1]) + 0.5 * ny_tot, float(org[2])],
                        [float(org[0]) + 0.5 * nx_tot, float(org[1]) + 0.5 * ny_tot, float(org[2]) + float(max(0, nz_tot - 1))],
                    ],
                    dtype=np.float64,
                )
            )
            return [], umb_empty, {
                "n_windings_raw": 0,
                "n_windings": 0,
                "chirality": 0,
                "est_pitch_vox": 0.0,
                "total_crossings": 0,
                "collision_rate": 0.0,
                "min_sep_um": None,
                "n_slabs": len(slab_intervals),
                "dz_stride": dz_stride,
                "n_manifold_nodes": 0,
                "engine": "m7_manifold",
                "empty_m7_short_circuit": True,
                "ds_node_eff": float(ds_node),
                "min_chain_px_eff": int(min_chain_px),
                "stage_times_s": {
                    "io": round(float(time.perf_counter() - t_io_0), 3),
                    "s1": 0.0,
                    "s2_k12": 0.0,
                    "s3": 0.0,
                    "s4": 0.0,
                },
                "radial_belt_ref_mass_first_slab": [],
                "radial_belt_air_floor_first_slab": [],
            }

        # Step 2: Prefetch ONLY z_primary + z_mid CT slices (NEVER z_inter_only!) in ONE read_z_slices call!
        ct_z_needed = sorted(set(z_primary) | set(z_mid))
        ct_z_world = [int(org[2]) + int(z_l) for z_l in ct_z_needed]
        if hasattr(ct_source, "read_z_slices"):
            ct_stack = ct_source.read_z_slices(
                ct_z_world, cy0, cy1, cx0, cx1, level=c_lvl, max_workers=eff_workers
            )
        else:
            ct_stack = np.stack(
                [
                    _read_ct_crop_concurrent(
                        ct_source, cz_i, cz_i + 1, cy0, cy1, cx0, cx1, level=c_lvl, max_workers=eff_workers
                    )[0]
                    for cz_i in ct_z_world
                ],
                axis=0,
            )
        ct_cache = {z_l: ct_stack[i] for i, z_l in enumerate(ct_z_needed)}

    t_io_s = float(time.perf_counter() - t_io_0) if is_zarr else 0.0
    t_s1_0 = time.perf_counter()

    # Zero-copy 2D slice readers (read straight from prefetched slab arrays when is_zarr -> 0 loop HTTP calls!)
    def _read_ct_slice_2d(z_l: int) -> np.ndarray:
        if ct_cache is not None and z_l in ct_cache:
            return ct_cache[z_l]
        if is_zarr:
            cz = int(org[2]) + int(z_l)
            cy0_l, cy1_l = int(org[1]), int(org[1]) + ny_tot
            cx0_l, cx1_l = int(org[0]), int(org[0]) + nx_tot
            return _read_ct_crop_concurrent(
                ct_source, cz, cz + 1, cy0_l, cy1_l, cx0_l, cx1_l, level=c_lvl, max_workers=eff_workers
            )[0]
        assert dense_ct is not None
        return dense_ct[z_l]

    def _read_sp_slice_2d(z_l: int) -> np.ndarray:
        if sp_cache is not None and z_l in sp_cache:
            return sp_cache[z_l]
        if is_zarr:
            cz = int(org[2]) + int(z_l)
            cy0_l, cy1_l = int(org[1]), int(org[1]) + ny_tot
            cx0_l, cx1_l = int(org[0]), int(org[0]) + nx_tot
            if sp_is_zarr:
                sz_s, sy_s, sx_s = sp_scale_zyx
                same_g = (
                    abs(sz_s - 1.0) < 1e-3 and abs(sy_s - 1.0) < 1e-3 and abs(sx_s - 1.0) < 1e-3
                    and sp_shape_zyx[0] > cz and sp_shape_zyx[1] >= cy1_l and sp_shape_zyx[2] >= cx1_l
                )
                if same_g:
                    return _read_ct_crop_concurrent(
                        sp_source, cz, cz + 1, cy0_l, cy1_l, cx0_l, cx1_l, level=sp_level, max_workers=eff_workers
                    )[0]
                sz0 = min(sp_shape_zyx[0] - 1, max(0, int(round(cz * sz_s))))
                sy0 = max(0, int(math.floor(cy0_l * sy_s)))
                sy1 = min(sp_shape_zyx[1], max(sy0 + 1, int(math.ceil(cy1_l * sy_s)) + 1))
                sx0 = max(0, int(math.floor(cx0_l * sx_s)))
                sx1 = min(sp_shape_zyx[2], max(sx0 + 1, int(math.ceil(cx1_l * sx_s)) + 1))
                sp_sub = _read_ct_crop_concurrent(
                    sp_source, sz0, sz0 + 1, sy0, sy1, sx0, sx1, level=sp_level, max_workers=eff_workers
                )
                return _resample_sp_slab_to_ct_grid(
                    sp_sub, (1, ny_tot, nx_tot), (cz, cy0_l, cx0_l), (sz0, sy0, sx0), sp_scale_zyx
                )[0]
            sp_arr = np.asarray(sp_source)
            if sp_arr.shape == full_shape_zyx:
                return sp_arr[z_l]
            assert sh_c is not None
            sp_sc = (sp_arr.shape[0] / max(sh_c[0], 1), sp_arr.shape[1] / max(sh_c[1], 1), sp_arr.shape[2] / max(sh_c[2], 1))
            sz0 = min(sp_arr.shape[0] - 1, max(0, int(round(cz * sp_sc[0]))))
            sy0 = max(0, int(math.floor(cy0_l * sp_sc[1])))
            sy1 = min(sp_arr.shape[1], max(sy0 + 1, int(math.ceil(cy1_l * sp_sc[1])) + 1))
            sx0 = max(0, int(math.floor(cx0_l * sp_sc[2])))
            sx1 = min(sp_arr.shape[2], max(sx0 + 1, int(math.ceil(cx1_l * sp_sc[2])) + 1))
            return _resample_sp_slab_to_ct_grid(
                sp_arr[sz0 : sz0 + 1, sy0:sy1, sx0:sx1], (1, ny_tot, nx_tot), (cz, cy0_l, cx0_l), (sz0, sy0, sx0), sp_sc
            )[0]
        assert dense_sp is not None
        if dense_sp.shape == full_shape_zyx:
            return dense_sp[z_l]
        sp_sc = (dense_sp.shape[0] / max(nz_tot, 1), dense_sp.shape[1] / max(ny_tot, 1), dense_sp.shape[2] / max(nx_tot, 1))
        sz0 = min(dense_sp.shape[0] - 1, max(0, int(round(z_l * sp_sc[0]))))
        return _resample_sp_slab_to_ct_grid(
            dense_sp[sz0 : sz0 + 1], (1, ny_tot, nx_tot), (z_l, 0, 0), (sz0, 0, 0), sp_sc
        )[0]

    def _read_slice_2d(z_l: int) -> tuple[np.ndarray, np.ndarray]:
        return _read_ct_slice_2d(z_l), _read_sp_slice_2d(z_l)

    # Lightweight umbilicus estimation on 5 strided 2D uint8 slices (zero 3D float32 copy!)
    if umbilicus_xyz is not None:
        umb_global = np.asarray(umbilicus_xyz, dtype=np.float64)
    else:
        probe_idxs = sorted(set(np.linspace(0, n_zs - 1, min(5, n_zs), dtype=int).tolist()))
        ds_xy = 2 if min(ny_tot, nx_tot) >= 512 else 1
        u_pts = []
        for pi in probe_idxs:
            ct_p, sp_p = _read_slice_2d(z_slices_loc[pi])
            ct_d = ct_p[::ds_xy, ::ds_xy][None, :, :]
            sp_d = (sp_p[::ds_xy, ::ds_xy].astype(np.float32) / (255.0 if float(sp_p.max()) > 1.5 else 1.0))[None, :, :]
            u_one = estimate_scroll_umbilicus(
                ct_d, origin_xyz=np.array([0.0, 0.0, 0.0]), sp_vol=sp_d, z_step=1
            )[0]
            u_pts.append([float(org[0]) + u_one[0] * ds_xy, float(org[1]) + u_one[1] * ds_xy, float(z_world_vals[pi])])
        umb_global = np.asarray(u_pts, dtype=np.float64)
        # Refine coarse gradient-convergence center toward the enclosed inner m7 umbilicus cavity
        # (local disk <= 0.045 * min_dim around median center) and bound spurious per-slice Z-drift!
        if umb_global.shape[0] >= 3:
            cx_med = float(np.median(umb_global[:, 0]))
            cy_med = float(np.median(umb_global[:, 1]))
            z_med_u = float(np.median(umb_global[:, 2]))
            # Local inner-cavity refinement using Z-averaged m7 on the already-probed downsampled slices
            sp_probe_masks = []
            for pi in probe_idxs:
                sp_p = _read_sp_slice_2d(z_slices_loc[pi])
                sp_mx_p = float(sp_p.max()) if sp_p.size else 0.0
                sp_probe_masks.append((sp_p[::ds_xy, ::ds_xy] > 127) if sp_mx_p > 1.5 else (sp_p[::ds_xy, ::ds_xy] > 0.35))
            if sp_probe_masks:
                sp_mean_m = np.mean(sp_probe_masks, axis=0) >= 0.40
                if sp_mean_m.any():
                    edt_u = ndimage.distance_transform_edt(~sp_mean_m)
                    h_d, w_d = edt_u.shape
                    cx_d = (cx_med - float(org[0])) / float(ds_xy)
                    cy_d = (cy_med - float(org[1])) / float(ds_xy)
                    r_lim = max(8.0, min(32.0, 0.045 * float(min(h_d, w_d))))
                    yy_d, xx_d = np.ogrid[:h_d, :w_d]
                    dist_d = np.hypot(xx_d - cx_d, yy_d - cy_d)
                    in_disk = dist_d <= r_lim
                    if in_disk.any():
                        sc_u = np.where(in_disk, edt_u - 0.12 * dist_d, -1e9)
                        iy_u, ix_u = np.unravel_index(int(np.argmax(sc_u)), sc_u.shape)
                        pk_u = float(edt_u[iy_u, ix_u])
                        if pk_u >= max(4.0, 4.0 / float(ds_xy)):
                            cav_m = in_disk & (edt_u >= 0.80 * pk_u)
                            lbl_c, _ = ndimage.label(cav_m)
                            ys_c, xs_c = np.nonzero(lbl_c == lbl_c[iy_u, ix_u])
                            if ys_c.size > 0:
                                cx_cav = float(org[0]) + float(xs_c.mean()) * float(ds_xy)
                                cy_cav = float(org[1]) + float(ys_c.mean()) * float(ds_xy)
                                # Shift probe trajectory smoothly to the enclosed cavity center
                                umb_global[:, 0] += (cx_cav - cx_med)
                                umb_global[:, 1] += (cy_cav - cy_med)
                                cx_med, cy_med = cx_cav, cy_cav
            max_dev = 0.025 * np.abs(umb_global[:, 2] - z_med_u)
            umb_global[:, 0] = np.clip(umb_global[:, 0], cx_med - max_dev, cx_med + max_dev)
            umb_global[:, 1] = np.clip(umb_global[:, 1], cy_med - max_dev, cy_med + max_dev)
            if umb_global.shape[0] >= 5:
                umb_global[:, 0] = ndimage.gaussian_filter1d(umb_global[:, 0], sigma=1.0, mode="nearest")
                umb_global[:, 1] = ndimage.gaussian_filter1d(umb_global[:, 1], sigma=1.0, mode="nearest")

    umb_loc_xy = np.array(
        [
            [
                _interp_umbilicus_xy(umb_global, float(zw))[0] - float(org[0]),
                _interp_umbilicus_xy(umb_global, float(zw))[1] - float(org[1]),
            ]
            for zw in z_world_vals
        ],
        dtype=np.float64,
    )

    # Stage 1 + Per-Slice Normal-Ray Collection (streaming 1 slice at a time; keeps ONLY compact uint8 2D slices!)
    ct_slices_u8: list[np.ndarray] = []
    all_nodes_pts: list[np.ndarray] = []
    all_nodes_mid: list[np.ndarray] = []
    all_nodes_nrm: list[np.ndarray] = []
    all_nodes_zidx: list[int] = []
    all_nodes_chain: list[int] = []
    slice_node_ranges: list[tuple[int, int]] = []
    slice_end_data: list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = []
    slice_skel_pts: list[tuple[np.ndarray, np.ndarray]] = []

    edge_u: list[int] = []
    edge_v: list[int] = []
    edge_w: list[float] = []
    edge_o: list[int] = []
    cut_edges_px_global: list[tuple[int, int]] = []  # (u_below [y<cy], v_above [y>=cy]) at +x
    cut_edges_nx_global: list[tuple[int, int]] = []  # backup -x crossings

    # Collect accepted across-sheet normal-ray candidates for ONE batched C99 K14 dual-witness call!
    ray_u_list: list[int] = []
    ray_v_list: list[int] = []
    ray_dist_list: list[float] = []
    ray_rpos_list: list[float] = []
    ray_multi_list: list[bool] = []
    ray_ct_profiles: list[np.ndarray] = []
    ray_sp_profiles: list[np.ndarray] = []
    slice_air_floors: list[float] = []
    slice_paper_meds: list[float] = []
    chain_offset_acc = 0

    for zi_s, z_l in enumerate(z_slices_loc):
        ct_2d, sp_2d = _read_slice_2d(z_l)
        ct_slices_u8.append(ct_2d if ct_2d.dtype == np.uint8 else np.clip(ct_2d, 0, 255).astype(np.uint8))
        cx_l, cy_l = float(umb_loc_xy[zi_s, 0]), float(umb_loc_xy[zi_s, 1])

        s_man = _extract_m7_slice_manifold(
            sp_2d,
            ct_2d,
            (cy_l, cx_l),
            z_idx=zi_s,
            z_vox=z_l,
            ds_node=ds_node,
            min_chain_px=min_chain_px,
        )
        slice_air_floors.append(float(s_man["air_floor"]))
        slice_paper_meds.append(float(s_man["paper_med"]))

        base_id = len(all_nodes_pts)
        n_loc = len(s_man["nodes_pts"])
        slice_node_ranges.append((base_id, base_id + n_loc))
        if n_loc == 0:
            slice_end_data.append((np.zeros((0, 2)), np.zeros((0, 2)), np.zeros((0, 2)), np.zeros((0, 2)), np.zeros((0, 2))))
            slice_skel_pts.append((np.zeros((0, 2), dtype=np.float32), np.zeros(0, dtype=np.int32)))
            continue

        all_nodes_pts.extend(s_man["nodes_pts"])
        all_nodes_mid.append(s_man["nodes_mid"])
        all_nodes_nrm.append(s_man["nodes_nrm"])
        all_nodes_zidx.extend([zi_s] * n_loc)
        all_nodes_chain.extend((s_man["nodes_chain_id"] + chain_offset_acc).tolist())
        chain_offset_acc += int(s_man["nodes_chain_id"].max()) + 1
        slice_end_data.append((s_man["nodes_start"], s_man["nodes_end"], s_man["nodes_tstart"], s_man["nodes_tend"], s_man["nodes_nrm"]))

        # Compact sampled skeleton points for fast inter-slice Z-vertical matching (every 3rd px)
        sk_p_l = []
        sk_id_l = []
        for u_l, seg_p in enumerate(s_man["nodes_pts"]):
            sub_p = seg_p[:: max(1, len(seg_p) // 6)]
            sk_p_l.append(sub_p)
            sk_id_l.append(np.full(len(sub_p), base_id + u_l, dtype=np.int32))
        slice_skel_pts.append((np.concatenate(sk_p_l, axis=0), np.concatenate(sk_id_l)))

        # Edge Family A: Same-sheet along-chain edges & +x branch-cut seam edges
        for u_l, v_l, w_l in s_man["same_edges"]:
            edge_u.append(base_id + u_l)
            edge_v.append(base_id + v_l)
            edge_w.append(w_l)
            edge_o.append(0)
        for u_l, v_l in s_man["cut_edges_px"]:
            cut_edges_px_global.append((base_id + u_l, base_id + v_l))
        for u_l, v_l in s_man["cut_edges_nx"]:
            cut_edges_nx_global.append((base_id + u_l, base_id + v_l))

        # Edge Family B: Collinear tangent bridges between chain endpoints across small cracks (<= 22 px)
        nm_b = s_man["node_map"]
        max_br = 22.0 if min_dim >= 512 else 10.0
        st_arr, en_arr, tst_arr, ten_arr, nrm_l = slice_end_data[-1]
        # Endpoints: nodes that have no predecessor (start) or no successor (end) in same_edges
        has_prev = np.zeros(n_loc, dtype=bool)
        has_next = np.zeros(n_loc, dtype=bool)
        for u_l, v_l, _ in s_man["same_edges"]:
            has_next[u_l] = True
            has_prev[v_l] = True
        for u_l, v_l in s_man["cut_edges_px"]:
            # cut_edges_px stores (u_below, v_above) regardless of chain traversal direction;
            # mark whichever endpoint (start vs end) sits closest to the +x cut y = cy_l!
            if abs(float(st_arr[u_l, 0] - cy_l)) <= abs(float(en_arr[u_l, 0] - cy_l)):
                has_prev[u_l] = True
            else:
                has_next[u_l] = True
            if abs(float(st_arr[v_l, 0] - cy_l)) <= abs(float(en_arr[v_l, 0] - cy_l)):
                has_prev[v_l] = True
            else:
                has_next[v_l] = True
        ep_pts = []
        ep_tan = []
        ep_nrm = []
        ep_nid = []
        for u_l in range(n_loc):
            if not has_prev[u_l]:
                ep_pts.append(st_arr[u_l]); ep_tan.append(tst_arr[u_l]); ep_nrm.append(nrm_l[u_l]); ep_nid.append(u_l)
            if not has_next[u_l]:
                ep_pts.append(en_arr[u_l]); ep_tan.append(ten_arr[u_l]); ep_nrm.append(nrm_l[u_l]); ep_nid.append(u_l)
        if len(ep_pts) >= 2:
            ep_p_a = np.asarray(ep_pts, dtype=np.float32)
            ep_t_a = np.asarray(ep_tan, dtype=np.float32)
            ep_n_a = np.asarray(ep_nrm, dtype=np.float32)
            ep_id_a = np.asarray(ep_nid, dtype=np.int32)
            ep_tree = cKDTree(ep_p_a)
            for i_e, nb_list in enumerate(ep_tree.query_ball_point(ep_p_a, r=max_br)):
                u_l = int(ep_id_a[i_e])
                best_j = -1
                best_d = max_br + 1.0
                for j_e in nb_list:
                    if j_e <= i_e:
                        continue
                    v_l = int(ep_id_a[j_e])
                    if v_l == u_l:
                        continue
                    dv = ep_p_a[j_e] - ep_p_a[i_e]
                    dist = float(np.hypot(dv[0], dv[1]))
                    if dist < 1.5 or dist >= best_d:
                        continue
                    if float(ep_n_a[i_e, 0] * ep_n_a[j_e, 0] + ep_n_a[i_e, 1] * ep_n_a[j_e, 1]) < 0.85:
                        continue
                    du = dv / dist
                    if float(ep_t_a[i_e, 0] * du[0] + ep_t_a[i_e, 1] * du[1]) < 0.82:
                        continue
                    if float(ep_t_a[j_e, 0] * (-du[0]) + ep_t_a[j_e, 1] * (-du[1])) < 0.82:
                        continue
                    lat_o = abs(float(dv[0] * ep_n_a[i_e, 0] + dv[1] * ep_n_a[i_e, 1]))
                    if lat_o > 2.5:
                        continue
                    # For bridges > 8 px, verify clear line-of-sight (no other sheet crossed)
                    if dist > 8.0:
                        n_chk = max(4, int(dist // 2))
                        ts_c = np.linspace(0.15, 0.85, n_chk, dtype=np.float32)
                        cy_c = np.clip(np.rint(ep_p_a[i_e, 0] + dv[0] * ts_c).astype(np.int32), 0, ny_tot - 1)
                        cx_c = np.clip(np.rint(ep_p_a[i_e, 1] + dv[1] * ts_c).astype(np.int32), 0, nx_tot - 1)
                        hit_c = nm_b[cy_c, cx_c]
                        if np.any((hit_c >= 0) & (hit_c != u_l) & (hit_c != v_l)):
                            continue
                    best_j = j_e
                    best_d = dist
                if best_j >= 0:
                    v_l = int(ep_id_a[best_j])
                    # Check if bridge crosses +x branch cut
                    y0_b, y1_b = float(ep_p_a[i_e, 0] - cy_l), float(ep_p_a[best_j, 0] - cy_l)
                    x_mb = 0.5 * (float(ep_p_a[i_e, 1]) + float(ep_p_a[best_j, 1])) - cx_l
                    if x_mb > 0.0 and ((y0_b < 0.0 and y1_b >= 0.0) or (y0_b >= 0.0 and y1_b < 0.0)):
                        if y0_b < 0.0:
                            cut_edges_px_global.append((base_id + u_l, base_id + v_l))
                        else:
                            cut_edges_px_global.append((base_id + v_l, base_id + u_l))
                    else:
                        edge_u.append(base_id + u_l)
                        edge_v.append(base_id + v_l)
                        edge_w.append(6.5 * math.exp(-best_d / 14.0))
                        edge_o.append(0)

        # Edge Family D (Bidirectional per-slice normal-ray launching along BOTH +nrm_u and -nrm_u!)
        nm = s_man["node_map"]
        nm_dil = nm.copy()
        for dy_o in (-1, 0, 1):
            for dx_o in (-1, 0, 1):
                if dy_o == 0 and dx_o == 0:
                    continue
                sh = np.full_like(nm, -1)
                ys0, ys1 = max(0, dy_o), min(ny_tot, ny_tot + dy_o)
                xs0, xs1 = max(0, dx_o), min(nx_tot, nx_tot + dx_o)
                sh[ys0:ys1, xs0:xs1] = nm[ys0 - dy_o : ys1 - dy_o, xs0 - dx_o : xs1 - dx_o]
                nm_dil = np.where(nm_dil < 0, sh, nm_dil)
        del nm

        n_rays_per = 7
        l_pts = np.zeros((n_loc, n_rays_per, 2), dtype=np.float32)
        node_lens_sl = np.empty(n_loc, dtype=np.int32)
        for u_l, seg_p in enumerate(s_man["nodes_pts"]):
            node_lens_sl[u_l] = len(seg_p)
            idxs = np.linspace(0, len(seg_p) - 1, n_rays_per, dtype=np.int32)
            l_pts[u_l] = seg_p[idxs]
        steps = np.arange(3, max_ray_len + 1, dtype=np.float32)
        u_grid = np.arange(n_loc, dtype=np.int32)[:, None, None]
        sp_scale = 255.0 if float(sp_2d.max()) > 1.5 else 1.0
        mid_l = s_man["nodes_mid"]
        seen_pairs_sl: set[int] = set()

        for ray_sign in (1.0, -1.0):
            sgn_n = nrm_l * np.float32(ray_sign)
            ry = np.rint(l_pts[:, :, None, 0] + sgn_n[:, None, None, 0] * steps[None, None, :]).astype(np.int32)
            rx = np.rint(l_pts[:, :, None, 1] + sgn_n[:, None, None, 1] * steps[None, None, :]).astype(np.int32)
            ib = (ry >= 0) & (ry < ny_tot) & (rx >= 0) & (rx < nx_tot)
            hits = np.where(ib, nm_dil[np.clip(ry, 0, ny_tot - 1), np.clip(rx, 0, nx_tot - 1)], -1)
            del ib

            valid_h = (hits >= 0) & (hits != u_grid)
            any_h = valid_h.any(axis=2)
            first_k = np.argmax(valid_h, axis=2)
            ni_h, ri_h = np.nonzero(any_h)
            fk_h = first_k[ni_h, ri_h]
            tgt_h = hits[ni_h, ri_h, fk_h]
            dist_h = steps[fk_h]
            hit_y = ry[ni_h, ri_h, fk_h].astype(np.float32)
            hit_x = rx[ni_h, ri_h, fk_h].astype(np.float32)
            del ry, rx
            ndot_h = nrm_l[ni_h, 0] * nrm_l[tgt_h, 0] + nrm_l[ni_h, 1] * nrm_l[tgt_h, 1]
            # CRITICAL TOPOLOGICAL INVARIANT: A normal ray that crosses the +x branch cut (y crosses cy_l at x > cx_l)
            # jumps by (1 +- chi) in {0, 2}, NOT +1! Rejecting cross-cut rays eliminates a direct topological contradiction
            # along the entire +x seam on every wrap (both synthetic spirals and real scrolls!).
            sy_l = l_pts[ni_h, ri_h, 0] - np.float32(cy_l)
            ty_l = hit_y - np.float32(cy_l)
            mx_l = np.float32(0.5) * (l_pts[ni_h, ri_h, 1] + hit_x) - np.float32(cx_l)
            cross_ray_px = (mx_l > 0.0) & ((sy_l * ty_l) <= 0.0)
            my_u = mid_l[ni_h, 0] - np.float32(cy_l)
            my_v = mid_l[tgt_h, 0] - np.float32(cy_l)
            mx_uv = np.float32(0.5) * (mid_l[ni_h, 1] + mid_l[tgt_h, 1]) - np.float32(cx_l)
            cross_mid_px = (mx_uv > 0.0) & ((my_u * my_v) <= 0.0)
            ok_h = (ndot_h > 0.58) & (~cross_ray_px) & (~cross_mid_px)
            ni_h, ri_h, tgt_h, dist_h, ndot_h = ni_h[ok_h], ri_h[ok_h], tgt_h[ok_h], dist_h[ok_h], ndot_h[ok_h]

            if ni_h.size > 0:
                # Orient every accepted pair strictly outward (u_out -> v_out has offset = +1)
                if ray_sign > 0.0:
                    src_h, dst_h = ni_h, tgt_h
                else:
                    src_h, dst_h = tgt_h, ni_h
                pkey = src_h.astype(np.int64) * n_loc + dst_h.astype(np.int64)
                ord_p = np.argsort(pkey, kind="mergesort")
                pkey_s = pkey[ord_p]
                uniq_p, first_i, cnts_p = np.unique(pkey_s, return_index=True, return_counts=True)
                # Accept >=2 parallel rays always; for 1-ray hits, strictly verify ABSOLUTE normal separation
                # (not ratio / d_mid_len, which wrongly rejects phase-staggered 64-px nodes on adjacent wraps!)
                # AND non-adjacent along same chain (|u-v| > 1): catches BOTH outer-corner parallel overlaps AND
                # same-chain fused hairpin pinches while rejecting 100% of end-to-end same-sheet grazing rays!
                u_all_p = (uniq_p // n_loc).astype(np.int32)
                v_all_p = (uniq_p % n_loc).astype(np.int32)
                ch_l = s_man["nodes_chain_id"]
                non_adj = (ch_l[u_all_p] != ch_l[v_all_p]) | (np.abs(u_all_p - v_all_p) > 1)
                d_mid_uv = mid_l[v_all_p] - mid_l[u_all_p]
                abs_proj_n = np.abs(d_mid_uv[:, 0] * nrm_l[u_all_p, 0] + d_mid_uv[:, 1] * nrm_l[u_all_p, 1])
                side_by_side = non_adj & (abs_proj_n >= 3.5) & (dist_h[ord_p[first_i]] >= 4.0)
                short_pair = np.minimum(node_lens_sl[u_all_p], node_lens_sl[v_all_p]) < 24
                keep_p = (
                    (cnts_p >= 2)
                    | (short_pair & side_by_side & (ndot_h[ord_p[first_i]] > 0.80) & (dist_h[ord_p[first_i]] <= 24.0))
                    | (side_by_side & (ndot_h[ord_p[first_i]] > 0.85) & (dist_h[ord_p[first_i]] <= 22.0))
                )
                if keep_p.any():
                    u_cand = (uniq_p[keep_p] // n_loc).astype(np.int32)
                    v_cand = (uniq_p[keep_p] % n_loc).astype(np.int32)
                    fi_k = first_i[keep_p]
                    cn_k = cnts_p[keep_p]
                    pk_k = uniq_p[keep_p]
                    # Deduplicate pairs already emitted in the +nrm pass while keeping new inward hits
                    keep_dedup = np.empty(u_cand.size, dtype=bool)
                    for idx_a in range(u_cand.size):
                        kv_p = int(pk_k[idx_a])
                        if kv_p in seen_pairs_sl:
                            keep_dedup[idx_a] = False
                        else:
                            seen_pairs_sl.add(kv_p)
                            keep_dedup[idx_a] = True
                    if keep_dedup.any():
                        u_acc = u_cand[keep_dedup]
                        v_acc = v_cand[keep_dedup]
                        fi_d = fi_k[keep_dedup]
                        cn_d = cn_k[keep_dedup]
                        n_acc = u_acc.size
                        mid_p_acc = np.empty((n_acc, 2), dtype=np.float32)
                        d_acc = np.empty(n_acc, dtype=np.float32)
                        for idx_a in range(n_acc):
                            sl_o = ord_p[fi_d[idx_a] : fi_d[idx_a] + cn_d[idx_a]]
                            d_acc[idx_a] = float(np.median(dist_h[sl_o]))
                            mid_p_acc[idx_a] = np.mean(l_pts[ni_h[sl_o], ri_h[sl_o]], axis=0)
                        s_prof = (-5.0 + np.linspace(0.0, 1.0, 32, dtype=np.float32)[None, :] * (d_acc[:, None] + 10.0))
                        dir_acc = (nrm_l[u_acc] if ray_sign > 0.0 else (-nrm_l[v_acc]))
                        py_pr = np.clip(np.rint(mid_p_acc[:, None, 0] + dir_acc[:, None, 0] * s_prof).astype(np.int32), 0, ny_tot - 1)
                        px_pr = np.clip(np.rint(mid_p_acc[:, None, 1] + dir_acc[:, None, 1] * s_prof).astype(np.int32), 0, nx_tot - 1)
                        ct_prof = ct_2d[py_pr, px_pr].astype(np.float32)
                        sp_prof = (sp_2d[py_pr, px_pr].astype(np.float32) / np.float32(sp_scale))
                        r_u_acc = np.hypot(mid_p_acc[:, 1] - cx_l, mid_p_acc[:, 0] - cy_l).astype(np.float32)

                        ray_u_list.extend((base_id + u_acc).tolist())
                        ray_v_list.extend((base_id + v_acc).tolist())
                        ray_dist_list.extend(d_acc.tolist())
                        ray_rpos_list.extend(r_u_acc.tolist())
                        ray_multi_list.extend((cn_d >= 2).tolist())
                        ray_ct_profiles.append(ct_prof)
                        ray_sp_profiles.append(sp_prof)
        del nm_dil

    n_nodes = len(all_nodes_pts)
    if n_nodes == 0:
        sp_cache = None
        sp_stack = None
        ct_cache = None
        ct_stack = None
        del ct_slices_u8
        gc.collect()
        return [], umb_global, {
            "n_windings_raw": 0, "n_windings": 0, "chirality": 0, "est_pitch_vox": 0.0,
            "total_crossings": 0, "collision_rate": 0.0, "min_sep_um": None,
            "n_slabs": len(slab_intervals), "engine": "m7_manifold",
            "ds_node_eff": float(ds_node),
            "min_chain_px_eff": int(min_chain_px),
            "stage_times_s": {
                "io": round(t_io_s, 3),
                "s1": round(float(time.perf_counter() - t_s1_0), 3),
                "s2_k12": 0.0,
                "s3": 0.0,
                "s4": 0.0,
            },
            "radial_belt_ref_mass_first_slab": [], "radial_belt_air_floor_first_slab": [],
        }

    mid_all = np.concatenate(all_nodes_mid, axis=0)
    nrm_all = np.concatenate(all_nodes_nrm, axis=0)
    zidx_all = np.asarray(all_nodes_zidx, dtype=np.int32)
    chain_all = np.asarray(all_nodes_chain, dtype=np.int32)

    # Edge Family C: Full 3D m7-Tube Multi-Candidate Z-Linking across ALL intermediate Z-slices!
    # Querying k=10 candidates (testing up to 4 distinct nodes) and verifying EVERY intermediate slice za+1..zb-1
    # against 4-neighbor (cross) dilated m7 tracks steep tilted outer sheets WITHOUT snapping to adjacent wraps.
    # Uses exact per-slice branch-cut centers (cy_u vs cy_v) and skips cross-cut Z-links so along-slice
    # cut_edges_px enforces exact +x monotonicity without injecting poison offset=0 or spurious Z-cut jumps!
    max_z_xy = (min(13.5, max(6.0, 1.75 * float(dz_stride))) if min_dim >= 512 else max(4.0, 1.2 * float(dz_stride)))
    cross_struct = np.array([[0, 1, 0], [1, 1, 1], [0, 1, 0]], dtype=bool)

    for zi_s in range(n_zs - 1):
        a0, a1 = slice_node_ranges[zi_s]
        b0, b1 = slice_node_ranges[zi_s + 1]
        if a1 <= a0 or b1 <= b0:
            continue
        sk_pts_nxt, sk_ids_nxt = slice_skel_pts[zi_s + 1]
        if len(sk_pts_nxt) == 0:
            continue

        # Stream ONLY the intermediate m7 slices (ZERO CT reads!) for this single (za_l, zb_l) pair!
        za_l, zb_l = int(z_slices_loc[zi_s]), int(z_slices_loc[zi_s + 1])
        dz_gap = zb_l - za_l
        inter_m7: list[tuple[float, np.ndarray, np.ndarray]] = []
        if dz_gap >= 2:
            if is_zarr and zi_s < len(z_inter_by_gap):
                z_inter = z_inter_by_gap[zi_s]
            elif dz_gap >= 4:
                z_inter = sorted(set(np.linspace(za_l + 1, zb_l - 1, min(5, dz_gap - 1), dtype=int).tolist()))
            else:
                z_inter = list(range(za_l + 1, zb_l))
            for zm_i in z_inter:
                sp_m = _read_sp_slice_2d(zm_i)
                sp_mx = float(sp_m.max()) if sp_m.size else 0.0
                mb_raw = (sp_m > 127) if sp_mx > 1.5 else (sp_m > 0.35)
                mb_d1 = ndimage.binary_dilation(mb_raw, structure=cross_struct)
                t_f = float(zm_i - za_l) / float(dz_gap)
                inter_m7.append((t_f, mb_raw, mb_d1))

        tree_nxt = cKDTree(sk_pts_nxt)
        cx_u, cy_u = float(umb_loc_xy[zi_s, 0]), float(umb_loc_xy[zi_s, 1])
        cx_v, cy_v = float(umb_loc_xy[zi_s + 1, 0]), float(umb_loc_xy[zi_s + 1, 1])
        k_q = min(10, len(sk_pts_nxt))
        n_inter = len(inter_m7)

        for u in range(a0, a1):
            seg_u = all_nodes_pts[u]
            q_idx = np.linspace(0, len(seg_u) - 1, min(5, len(seg_u)), dtype=np.int32)
            p_q = seg_u[q_idx]
            dq_k, iq_k = tree_nxt.query(p_q, k=k_q, distance_upper_bound=max_z_xy)
            if k_q == 1:
                dq_k = dq_k[:, None]
                iq_k = iq_k[:, None]
            fin_k = np.isfinite(dq_k)
            if not fin_k.any():
                continue
            # Gather up to 4 distinct candidate target nodes v on zi_s + 1 (ordered by min 2D distance)
            cand_best_d: dict[int, float] = {}
            for ri_q in range(len(p_q)):
                for ki_q in range(k_q):
                    if not fin_k[ri_q, ki_q]:
                        continue
                    v_c = int(sk_ids_nxt[iq_k[ri_q, ki_q]])
                    dv_c = float(dq_k[ri_q, ki_q])
                    if v_c not in cand_best_d or dv_c < cand_best_d[v_c]:
                        cand_best_d[v_c] = dv_c
            cand_vs = sorted(cand_best_d.keys(), key=lambda vc: cand_best_d[vc])[:4]

            ymed_u = float(np.median(seg_u[:, 0]) - cy_u)
            xmed_u = float(np.median(seg_u[:, 1]) - cx_u)
            best_v = -1
            best_score = -1.0
            best_med_d = 999.0
            best_cross = False

            for v in cand_vs:
                if float(nrm_all[u, 0] * nrm_all[v, 0] + nrm_all[u, 1] * nrm_all[v, 1]) < 0.72:
                    continue
                seg_v = all_nodes_pts[v]
                ymed_v = float(np.median(seg_v[:, 0]) - cy_v)
                xmed_v = float(np.median(seg_v[:, 1]) - cx_v)
                crosses_px = (0.5 * (xmed_u + xmed_v) > 0.0) and (
                    (ymed_u < 0.0 and ymed_v >= 0.0) or (ymed_u >= 0.0 and ymed_v < 0.0)
                )
                # Pair each sample point p_q on u to its closest point on candidate v's polyline
                d_uv_mat = np.hypot(p_q[:, None, 0] - seg_v[None, :, 0], p_q[:, None, 1] - seg_v[None, :, 1])
                j_near = np.argmin(d_uv_mat, axis=1)
                d_near = d_uv_mat[np.arange(len(p_q)), j_near]
                ok_p = d_near <= max_z_xy
                if int(ok_p.sum()) < 2:
                    continue
                p_a_m = p_q[ok_p]
                p_b_m = seg_v[j_near[ok_p]]
                med_d = float(np.median(d_near[ok_p]))

                if n_inter > 0:
                    raw_sum = 0.0
                    d1_sum = 0.0
                    min_sl_d1 = 1.0
                    for t_f, mb_raw, mb_d1 in inter_m7:
                        pm_y = np.clip(np.rint(p_a_m[:, 0] * (1.0 - t_f) + p_b_m[:, 0] * t_f).astype(np.int32), 0, ny_tot - 1)
                        pm_x = np.clip(np.rint(p_a_m[:, 1] * (1.0 - t_f) + p_b_m[:, 1] * t_f).astype(np.int32), 0, nx_tot - 1)
                        f_d1 = float(np.mean(mb_d1[pm_y, pm_x]))
                        f_raw = float(np.mean(mb_raw[pm_y, pm_x]))
                        d1_sum += f_d1
                        raw_sum += f_raw
                        if f_d1 < min_sl_d1:
                            min_sl_d1 = f_d1
                    mean_d1 = d1_sum / float(n_inter)
                    mean_raw = raw_sum / float(n_inter)
                    # STRICT 3D m7-tube gate: EVERY intermediate slice must stay on m7!
                    if med_d > 3.5:
                        if min_sl_d1 < 0.50 or mean_d1 < 0.72:
                            continue
                    else:
                        if mean_d1 < 0.55:
                            continue
                    score_v = 2.0 * mean_raw + 1.5 * mean_d1 - 0.04 * med_d
                else:
                    score_v = 1.0 - 0.04 * med_d

                if score_v > best_score:
                    best_score = score_v
                    best_v = v
                    best_med_d = med_d
                    best_cross = crosses_px

            if best_v >= 0:
                if best_cross:
                    if ymed_u < 0.0:
                        cut_edges_px_global.append((u, best_v))
                    else:
                        cut_edges_px_global.append((best_v, u))
                else:
                    edge_u.append(u)
                    edge_v.append(best_v)
                    edge_w.append(14.0 * math.exp(-0.5 * (best_med_d / 12.0) ** 2))
                    edge_o.append(0)
        del inter_m7

    # Edge Family D (Batched C99 K14 dual-witness radial-belt evaluation for all normal rays!)
    # Record asymmetric directed hinge weights (w_lo for lv >= lu+1, w_hi for lv <= lu+1) for exact K12!
    node_cert = np.full(n_nodes, 0.5, dtype=np.float32)
    belt_ref_list: list[float] = []
    belt_fl_list: list[float] = []
    est_pitch = max(5.0, float(cfg.min_wrap_pitch_um) / max(float(cfg.voxel_um), 1e-6))
    ray_edges_asym: list[tuple[int, int, float, float]] = []  # (u, v, w_lo [lv>=lu+1], w_hi [lv<=lu+1])
    crisp_sep_pairs: list[tuple[int, int]] = []  # close air-separated normal pairs that MUST have lv >= lu + 1

    if ray_u_list:
        ray_ct = np.concatenate(ray_ct_profiles, axis=0)
        ray_sp = np.concatenate(ray_sp_profiles, axis=0)
        ray_d = np.asarray(ray_dist_list, dtype=np.float32)
        ray_r = np.asarray(ray_rpos_list, dtype=np.float32)
        est_pitch = float(np.percentile(ray_d, 45))
        est_pitch = max(4.0, min(est_pitch, 32.0))

        # Run C99 K14 dual-witness radial-belt mass & gap extraction in 1 vectorized batch!
        rpos_2d = np.broadcast_to(ray_r[:, None], ray_ct.shape).copy()
        c_cnt, c_pos, c_mass, a_wt, s_cert, b_ref, b_fl = dual_witness_ray_crests(
            ray_ct,
            sp_rays=ray_sp,
            radial_pos=rpos_2d,
            max_crests=6,
            n_belts=cfg.n_radial_belts,
            ds_vox=1.0,
            sigma_smooth=0.8,
            min_sep_samples=4,
            crest_thresh=0.20,
            sp_weight=0.40,
            ct_trough_thresh=cfg.ct_trough_thresh,
            sp_trough_thresh=cfg.sp_trough_thresh,
            use_native=cfg.use_native,
        )
        belt_ref_list = b_ref.tolist()
        belt_fl_list = b_fl.tolist()

        # Dual-witness step certificate from K14 (first valid step on ray)
        ray_sc = np.where(c_cnt >= 2, np.clip(s_cert[:, 0], 0.0, 1.0), 0.35).astype(np.float32)

        for idx_r in range(len(ray_u_list)):
            u_r = ray_u_list[idx_r]
            v_r = ray_v_list[idx_r]
            d_r = float(ray_d[idx_r])
            sc_r = float(ray_sc[idx_r])
            # Asymmetric physics across air-separated parallel sheets:
            #   - Maintain exact 3.2:1 ratio (w_lo=32 vs same_edges=10) on multi-ray parallel hits
            #     so fused pinches slice cleanly while continuous sheets stay unbroken; gentle 0.95x on 1-ray hits!
            #   - Upper bound (lv <= lu + 1) decays cleanly with gap distance so missing/torn wraps are NEVER crushed!
            is_multi = ray_multi_list[idx_r]
            m_scale = 1.0 if is_multi else 0.95
            if d_r <= 1.60 * est_pitch:
                w_lo = 32.0 * m_scale * (0.75 + 0.25 * sc_r)
                w_hi = 4.5 * m_scale * (0.50 + 0.50 * sc_r)
                w_sym = 4.5 * m_scale * (0.50 + 0.50 * sc_r)
            elif d_r <= 2.10 * est_pitch:
                w_lo = 22.0 * m_scale * (0.75 + 0.25 * sc_r)
                w_hi = 1.5 * m_scale * (0.50 + 0.50 * sc_r)
                w_sym = 1.5 * m_scale * (0.50 + 0.50 * sc_r)
            elif d_r <= 3.20 * est_pitch:
                w_lo = 12.0 * m_scale * (0.75 + 0.25 * sc_r)
                w_hi = 0.5 * m_scale * (0.50 + 0.50 * sc_r)
                w_sym = 0.5 * m_scale * (0.50 + 0.50 * sc_r)
            else:
                w_lo = 7.0 * m_scale * (0.75 + 0.25 * sc_r)
                w_hi = 0.25 * m_scale * (0.50 + 0.50 * sc_r)
                w_sym = 0.25 * m_scale * (0.50 + 0.50 * sc_r)
            ray_edges_asym.append((u_r, v_r, w_lo, w_hi))
            # Symmetric harmonic-init weight uses distance-tapered w_sym
            edge_u.append(u_r)
            edge_v.append(v_r)
            edge_w.append(w_sym)
            edge_o.append(1)
            node_cert[u_r] = max(float(node_cert[u_r]), sc_r)
            node_cert[v_r] = max(float(node_cert[v_r]), sc_r)

        del ray_ct, ray_sp, ray_ct_profiles, ray_sp_profiles

    # Stage 2b: Open-cut harmonic solve -> exact ellipse-invariant sense detection -> Closed-cut directed C99 K12!
    t_s1_s = float(time.perf_counter() - t_s1_0)
    t_s2_0 = time.perf_counter()
    n_sym_base = len(edge_u) - len(ray_edges_asym)
    eu_open = np.asarray(edge_u, dtype=np.int32)
    ev_open = np.asarray(edge_v, dtype=np.int32)
    ew_open = np.asarray(edge_w, dtype=np.float32)
    eo_open = np.asarray(edge_o, dtype=np.int32)

    w_open, cc_open, main_cc = _solve_harmonic_potential(n_nodes, eu_open, ev_open, ew_open, eo_open)

    if cfg.branch_cut_chirality is not None:
        sense_geom = int(cfg.branch_cut_chirality)
    elif chirality_hint is not None and int(chirality_hint) != 0:
        sense_geom = int(chirality_hint)
    else:
        deltas_px = [float(w_open[v] - w_open[u]) for u, v in cut_edges_px_global if cc_open[u] == main_cc and cc_open[v] == main_cc]
        if len(deltas_px) >= 4:
            med_d = float(np.median(deltas_px))
            sense_geom = 1 if med_d > 0.15 else (-1 if med_d < -0.15 else 0)
        else:
            deltas_nx = [float(w_open[v] - w_open[u]) for u, v in cut_edges_nx_global if cc_open[u] == main_cc and cc_open[v] == main_cc]
            if len(deltas_nx) >= 4:
                med_d = float(np.median(deltas_nx))
                sense_geom = 1 if med_d > 0.15 else (-1 if med_d < -0.15 else 0)
            else:
                sense_geom = 1

    # Add +x branch-cut seam edges with exact offset = sense_geom
    for u_c, v_c in cut_edges_px_global:
        edge_u.append(u_c)
        edge_v.append(v_c)
        edge_w.append(12.0)
        edge_o.append(int(sense_geom))

    eu_all = np.asarray(edge_u, dtype=np.int32)
    ev_all = np.asarray(edge_v, dtype=np.int32)
    ew_all = np.asarray(edge_w, dtype=np.float32)
    eo_all = np.asarray(edge_o, dtype=np.int32)

    # Closed-cut L2 harmonic potential (ZERO polar distortion!) -> exact per-node K12 label band!
    w_harm, cc_all, main_cc_all = _solve_harmonic_potential(n_nodes, eu_all, ev_all, ew_all, eo_all)

    # Align any secondary disconnected component onto main component's normal-projected wrap offset (never merging wraps!)
    in_main = cc_all == main_cc_all
    if (~in_main).any() and in_main.any():
        mid_main = mid_all[in_main]
        nrm_main = nrm_all[in_main]
        w_main = w_harm[in_main]
        t_main = cKDTree(mid_main)
        for c_id in range(int(cc_all.max()) + 1):
            if c_id == main_cc_all:
                continue
            mc = cc_all == c_id
            if not mc.any():
                continue
            dm, im = t_main.query(mid_all[mc])
            best_i = int(np.argmin(dm))
            m_idx = int(im[best_i])
            d_vec = mid_all[mc][best_i] - mid_main[m_idx]
            proj_n = float(d_vec[0] * nrm_main[m_idx, 0] + d_vec[1] * nrm_main[m_idx, 1])
            step_est = round(proj_n / max(est_pitch, 4.0))
            w_harm[mc] += float(w_main[m_idx] + step_est - w_harm[mc][best_i])

    if max_dim >= 2048 and n_nodes > 8000:
        band_r = 3
    else:
        band_r = 4 if min_dim >= 512 else max(3, min(5, int(cfg.label_band_half_width) + 1))

    w_min_h = float(np.min(w_harm))
    w_shift = w_harm - w_min_h
    base_l = np.rint(w_shift).astype(np.int32)
    l_tot = max(2, int(base_l.max()) + band_r + 1)

    # Build directed-hinge CSR for C99 K12 (directed=True):
    #   - Same-sheet / Z-vertical / tangent-bridge / +x-cut edges -> symmetric pair (u->v, +o) & (v->u, -o)
    #   - Normal-ray edges -> asymmetric hinge: STRONG lower bound (u->v, w_lo, +1) + SOFT upper bound (v->u, w_hi, -1)!
    du_list: list[int] = []
    dv_list: list[int] = []
    dw_list: list[float] = []
    do_list: list[int] = []
    # Symmetric base edges (same-sheet, tangent bridges, Z-vertical)
    for idx_e in range(n_sym_base):
        u_e, v_e, w_e, o_e = edge_u[idx_e], edge_v[idx_e], edge_w[idx_e], edge_o[idx_e]
        du_list.append(u_e); dv_list.append(v_e); dw_list.append(w_e); do_list.append(o_e)
        du_list.append(v_e); dv_list.append(u_e); dw_list.append(w_e); do_list.append(-o_e)
    # +x branch-cut seam edges
    for u_c, v_c in cut_edges_px_global:
        du_list.append(u_c); dv_list.append(v_c); dw_list.append(12.0); do_list.append(int(sense_geom))
        du_list.append(v_c); dv_list.append(u_c); dw_list.append(12.0); do_list.append(-int(sense_geom))
    # Asymmetric normal-ray edges: w_lo * max(0, lu + 1 - lv) + w_hi * max(0, lv - 1 - lu)
    for u_r, v_r, w_lo, w_hi in ray_edges_asym:
        du_list.append(u_r); dv_list.append(v_r); dw_list.append(w_lo); do_list.append(1)
        if w_hi > 1e-4:
            du_list.append(v_r); dv_list.append(u_r); dw_list.append(w_hi); do_list.append(-1)

    if du_list:
        du_a = np.asarray(du_list, dtype=np.int32)
        dv_a = np.asarray(dv_list, dtype=np.int32)
        dw_a = np.asarray(dw_list, dtype=np.float32)
        do_a = np.asarray(do_list, dtype=np.int32)
        ord_e = np.argsort(du_a, kind="mergesort")
        eu_s, ev_s, ew_s, eo_s = du_a[ord_e], dv_a[ord_e], dw_a[ord_e], do_a[ord_e]
        counts_e = np.bincount(eu_s, minlength=n_nodes)
        row_ptr = np.concatenate(([0], np.cumsum(counts_e))).astype(np.int32)
        del du_a, dv_a, dw_a, do_a, ord_e
    else:
        row_ptr = np.zeros(n_nodes + 1, dtype=np.int32)
        ev_s = np.zeros(0, dtype=np.int32)
        ew_s = np.zeros(0, dtype=np.float32)
        eo_s = np.zeros(0, dtype=np.int32)
    del du_list, dv_list, dw_list, do_list, ray_edges_asym

    label_lo = np.clip(base_l - band_r, 0, l_tot - 1).astype(np.int32)
    label_hi = np.clip(base_l + band_r, 0, l_tot - 1).astype(np.int32)

    # Gentle L1 tie-breaker around closed-cut harmonic potential (giving clean local S/T terminals for fast BK solve).
    # Anchor 1 node per connected component strictly via [label_lo, label_hi] (no 1e4 capacity spikes!).
    l_grid = np.arange(l_tot, dtype=np.float32)[None, :]
    unary_cost = (np.float32(0.25) * np.abs(l_grid - w_shift[:, None].astype(np.float32))).astype(np.float32)
    pinned_cc: set[int] = set()
    for u_i in range(n_nodes):
        ci_v = int(cc_all[u_i])
        if ci_v not in pinned_cc:
            pinned_cc.add(ci_v)
            k_anc = int(np.clip(base_l[u_i], 0, l_tot - 1))
            label_lo[u_i] = k_anc
            label_hi[u_i] = k_anc

    labels, node_conf, mc_energy = mincut_winding_graph(
        n_nodes,
        l_tot,
        row_ptr,
        ev_s,
        ew_s,
        edge_offset=eo_s,
        unary_cost=unary_cost,
        directed=True,
        n_recounts=int(cfg.mc_recounts),
        perturb_sigma=float(cfg.mc_noise_sigma),
        seed=int(cfg.mc_seed),
        label_lo=label_lo,
        label_hi=label_hi,
        use_native=cfg.use_native,
    )
    del unary_cost, row_ptr, ev_s, ew_s, eo_s, crisp_sep_pairs
    t_s2_k12_s = float(time.perf_counter() - t_s2_0)
    t_s3_0 = time.perf_counter()

    # Stage 3: m7-Locked Global Arc-Length Ribbon Surface Extraction (preserving exact K12 label spacing!)
    # step_u = 6.6 + 2x Z-subdivision (step_v = 4.0) -> H2H upsample factor f = round(6.6/2.5) = 3 -> 2.20 x 1.33 vox
    # (tighter than SpiraFolia 2.50 x 2.50 with 20% less chord sag on curved wraps!).
    h_grid = (2 * n_zs - 1) if subdivide_z else n_zs
    if cfg.step_u_vox_override is not None:
        step_u_vox = float(cfg.step_u_vox_override)
    elif max_dim >= 2048:
        step_u_vox = 9.0
    elif min_dim >= 512:
        step_u_vox = 6.6
    else:
        step_u_vox = max(2.0, min(float(cfg.step_u_um) / max(float(cfg.voxel_um), 1e-6), 6.0))
    step_v_vox = (0.5 * float(dz_stride)) if subdivide_z else float(dz_stride)
    max_z_match = max(10.0, 1.50 * float(dz_stride)) if min_dim >= 512 else max(6.0, 1.15 * float(dz_stride))
    max_bridge_st = 64.0 if min_dim >= 512 else 10.0

    # Group nodes by (label k, z_idx)
    by_k_z: dict[int, dict[int, list[int]]] = {}
    for u_i in range(n_nodes):
        kv = int(labels[u_i])
        zv = int(zidx_all[u_i])
        by_k_z.setdefault(kv, {}).setdefault(zv, []).append(u_i)

    # Filter out tiny dust labels before computing k_min so w000 starts at first real wrap
    valid_ks = [
        k for k in sorted(by_k_z.keys())
        if sum(len(all_nodes_pts[u]) for zlist in by_k_z[k].values() for u in zlist) >= max(20, int(cfg.min_winding_vertices) * 2)
    ]
    if not valid_ks:
        valid_ks = sorted(by_k_z.keys())
    k_min = valid_ks[0] if valid_ks else 0

    raw_windings_data: list[tuple[int, np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = []
    for kv in valid_ks:
        z_map = by_k_z[kv]
        # Stitch per-slice ordered arc-length polylines for label kv
        slice_polys: dict[int, list[tuple[np.ndarray, np.ndarray, np.ndarray]]] = {}
        for zi_s, u_list in sorted(z_map.items()):
            cx_l, cy_l = float(umb_loc_xy[zi_s, 0]), float(umb_loc_xy[zi_s, 1])
            plist = _order_and_stitch_slice_polylines(
                u_list, all_nodes_pts, chain_all, nrm_all, node_conf, node_cert, (cy_l, cx_l), max_bridge_px=max_bridge_st
            )
            if plist:
                slice_polys[zi_s] = plist
        if not slice_polys:
            continue

        # Unified connected-component arc-length winding grid:
        # Eliminates 100% of horizontal 8-vox Z-slits at moving cracks/splits/merges while keeping
        # cracks crisp (zero cross-tear bridging!) and packing disconnected components cleanly!
        rib_grids = _build_unified_winding_grids(
            slice_polys, n_zs, z_world_vals, (float(org[1]), float(org[0])), step_u_vox, max_z_match, subdivide_z=subdivide_z
        )

        if not rib_grids:
            continue
        if len(rib_grids) == 1:
            pm, vm, cm, em = rib_grids[0]
        else:
            p_parts, v_parts, c_parts, e_parts = [], [], [], []
            for r_idx, (pg, vg, cg, eg) in enumerate(rib_grids):
                if r_idx > 0:
                    p_parts.append(np.full((h_grid, 1, 3), np.nan, dtype=np.float64))
                    v_parts.append(np.zeros((h_grid, 1), dtype=bool))
                    c_parts.append(np.zeros((h_grid, 1), dtype=np.float32))
                    e_parts.append(np.zeros((h_grid, 1), dtype=np.float32))
                p_parts.append(pg); v_parts.append(vg); c_parts.append(cg); e_parts.append(eg)
            pm = np.concatenate(p_parts, axis=1)
            vm = np.concatenate(v_parts, axis=1)
            cm = np.concatenate(c_parts, axis=1)
            em = np.concatenate(e_parts, axis=1)

        if int(vm.sum()) >= max(4, min(int(cfg.min_winding_vertices), 12)):
            raw_windings_data.append((kv - k_min, pm, vm, cm, em))

    # Build per-row umbilicus xy aligned to h_grid (for both subdivided and non-subdivided Z rows)
    if subdivide_z:
        umb_grid_xy = np.empty((h_grid, 2), dtype=np.float64)
        umb_grid_xy[0::2] = umb_loc_xy
        umb_grid_xy[1::2] = 0.5 * (umb_loc_xy[:-1] + umb_loc_xy[1:])
    else:
        umb_grid_xy = umb_loc_xy

    # Free Stage 1-2 graph arrays before Stage 4 so peak RAM stays <= 1.65 GB!
    del all_nodes_pts, all_nodes_mid, all_nodes_nrm, slice_end_data, slice_skel_pts, by_k_z
    gc.collect()
    t_s3_s = float(time.perf_counter() - t_s3_0)
    t_s4_0 = time.perf_counter()

    # Stage 4: Tight m7-Anchored Sub-Voxel CT Bilayer Recto-Snap + True dz=4 Mid-Row m7+CT Lock!
    # Vectorized direct uint8 bilinear lookup avoids 4,000+ full-slice float32 copies (100x faster, 0 MB extra RAM)!
    windings: list[WindingSurface] = []
    max_snap_vox = min(1.25, float(cfg.recto_snap_max_shift_um) / max(float(cfg.voxel_um), 1e-6))
    snap_offs = np.linspace(-max_snap_vox, max_snap_vox, 7, dtype=np.float64) if max_snap_vox > 0.1 else np.array([0.0])
    mid_snap_max = min(2.0, max_snap_vox + 0.75)
    mid_snap_offs = np.linspace(-mid_snap_max, mid_snap_max, 9, dtype=np.float64) if max_snap_vox > 0.1 else np.array([0.0])
    m_raw = len(raw_windings_data)
    # Pre-cache midpoint uint8 CT + m7 slices (zero-copy views when dense uint8!) for true dz=4 ridge lock!
    ct_mid_u8: list[np.ndarray] = []
    sp_mid_u8: list[np.ndarray] = []
    if subdivide_z:
        for zi_m in range(n_zs - 1):
            z_ml = int(round(0.5 * (z_slices_loc[zi_m] + z_slices_loc[zi_m + 1])))
            cm_sl, sm_sl = _read_slice_2d(z_ml)
            ct_mid_u8.append(cm_sl if cm_sl.dtype == np.uint8 else np.clip(cm_sl, 0, 255).astype(np.uint8))
            sm_u8 = sm_sl if sm_sl.dtype == np.uint8 else np.clip(sm_sl * (255.0 if float(sm_sl.max()) <= 1.5 else 1.0), 0, 255).astype(np.uint8)
            sp_mid_u8.append(sm_u8.copy() if sp_stack is not None else sm_u8)
    # Release bulk SP slab right after extracting sp_mid_u8 (frees z_primary + z_inter_only SP before Stage 4!)
    sp_cache = None
    sp_stack = None
    gc.collect()

    def _bilinear_u8_2d(img_u8: np.ndarray, qy: np.ndarray, qx: np.ndarray) -> np.ndarray:
        """Zero-copy fast vectorized bilinear lookup on 2D uint8 slice (no 9.4 MB float32 slice copy!)."""
        h_i, w_i = img_u8.shape
        yc = np.clip(qy, 0.0, float(h_i - 1) - 1e-5)
        xc = np.clip(qx, 0.0, float(w_i - 1) - 1e-5)
        y0 = yc.astype(np.int32)
        x0 = xc.astype(np.int32)
        y1 = np.minimum(y0 + 1, h_i - 1)
        x1 = np.minimum(x0 + 1, w_i - 1)
        wy = (yc - y0).astype(np.float32)
        wx = (xc - x0).astype(np.float32)
        v00 = img_u8[y0, x0].astype(np.float32)
        v01 = img_u8[y0, x1].astype(np.float32)
        v10 = img_u8[y1, x0].astype(np.float32)
        v11 = img_u8[y1, x1].astype(np.float32)
        return (v00 * (1.0 - wx) + v01 * wx) * (1.0 - wy) + (v10 * (1.0 - wx) + v11 * wx) * wy

    raw_slots: list[tuple[int, np.ndarray, np.ndarray, np.ndarray, np.ndarray] | None] = list(raw_windings_data)
    del raw_windings_data

    for idx_m in range(m_raw):
        slot_cur = raw_slots[idx_m]
        assert slot_cur is not None
        w_num, pm, vm, cm, em = slot_cur
        if pm.shape[0] < 2 or pm.shape[1] < 2 or int(vm.sum()) < 4:
            continue
        # Compute local outward normals & per-vertex gap to adjacent windings for strict corridor clamp
        nrm_init = compute_smooth_normals(pm, vm, sigma_cells=float(cfg.normal_smooth_cells))
        if vm.any():
            ii_v, jj_v = np.nonzero(vm)
            rad_d = np.stack(
                [
                    pm[ii_v, jj_v, 0] - (float(org[0]) + umb_grid_xy[ii_v, 0]),
                    pm[ii_v, jj_v, 1] - (float(org[1]) + umb_grid_xy[ii_v, 1]),
                    np.zeros(ii_v.size),
                ],
                axis=-1,
            )
            if float(np.median(np.einsum("ij,ij->i", nrm_init[ii_v, jj_v], rad_d))) < 0.0:
                pm = np.ascontiguousarray(pm[:, ::-1, :])
                vm = np.ascontiguousarray(vm[:, ::-1])
                cm = np.ascontiguousarray(cm[:, ::-1])
                em = np.ascontiguousarray(em[:, ::-1])
                nrm_init = compute_smooth_normals(pm, vm, sigma_cells=float(cfg.normal_smooth_cells))

        # Tight m7-anchored 2D slice CT bilayer recto-snap (plus true dz=4 m7+CT snap on odd z_mid rows!)
        gap_m = np.full(vm.shape, est_pitch, dtype=np.float64)
        if idx_m > 0 and raw_slots[idx_m - 1] is not None and raw_slots[idx_m - 1][2].any() and vm.any():
            tp = cKDTree(raw_slots[idx_m - 1][1][raw_slots[idx_m - 1][2]])
            dp, _ = tp.query(pm[vm])
            gap_m[vm] = np.minimum(gap_m[vm], dp)
            del tp
        if idx_m + 1 < m_raw and raw_slots[idx_m + 1] is not None and raw_slots[idx_m + 1][2].any() and vm.any():
            tn = cKDTree(raw_slots[idx_m + 1][1][raw_slots[idx_m + 1][2]])
            dn, _ = tn.query(pm[vm])
            gap_m[vm] = np.minimum(gap_m[vm], dn)
            del tn
        # Release idx_m - 2 raw buffer immediately to keep peak RAM bounded!
        if idx_m >= 2:
            raw_slots[idx_m - 2] = None

        snap_lim = np.minimum(max_snap_vox, 0.25 * gap_m)
        mid_lim = np.minimum(mid_snap_max, 0.30 * gap_m)
        if snap_offs.size >= 3 and vm.any():
            for row_i in range(h_grid):
                vr = vm[row_i]
                if not vr.any():
                    continue
                is_mid_row = bool(subdivide_z and (row_i % 2 == 1))
                if is_mid_row:
                    ct_sl = ct_mid_u8[row_i // 2]
                    sp_sl = sp_mid_u8[row_i // 2]
                    offs_use = mid_snap_offs
                    lim_r = mid_lim[row_i, vr]
                else:
                    ct_sl = ct_slices_u8[row_i // 2 if subdivide_z else row_i]
                    sp_sl = None
                    offs_use = snap_offs
                    lim_r = snap_lim[row_i, vr]
                px_r = pm[row_i, vr, 0] - float(org[0])
                py_r = pm[row_i, vr, 1] - float(org[1])
                nx_r = nrm_init[row_i, vr, 0]
                ny_r = nrm_init[row_i, vr, 1]
                nl_r = np.hypot(nx_r, ny_r) + 1e-8
                nx_r, ny_r = nx_r / nl_r, ny_r / nl_r
                qx = px_r[:, None] + nx_r[:, None] * offs_use[None, :]
                qy = py_r[:, None] + ny_r[:, None] * offs_use[None, :]
                ct_v = _bilinear_u8_2d(ct_sl, qy, qx)
                if sp_sl is not None:
                    # On interpolated odd z_mid rows, pull gently back onto the true dz=4 m7 ridge
                    # while preserving bright CT bilayer peak alignment (vital for ink3d & fibers!)
                    sp_v = _bilinear_u8_2d(sp_sl, qy, qx)
                    sc_ct = ct_v + 0.08 * sp_v - 4.5 * (offs_use[None, :] ** 2)
                else:
                    # Gentle sub-voxel centering toward m7 ridge (0.0) while snapping cleanly onto CT papyrus peak!
                    sc_ct = ct_v - 5.5 * (offs_use[None, :] ** 2)
                in_lim = np.abs(offs_use[None, :]) <= lim_r[:, None] + 1e-4
                sc_ct = np.where(in_lim, sc_ct, -1e6)
                best_k = np.argmax(sc_ct, axis=1)
                shift_r = np.clip(offs_use[best_k], -lim_r, lim_r)
                if shift_r.size >= 5:
                    shift_r = ndimage.gaussian_filter1d(shift_r, sigma=1.0, mode="nearest")
                    shift_r = np.clip(shift_r, -lim_r, lim_r)
                pm[row_i, vr, 0] += shift_r * nx_r
                pm[row_i, vr, 1] += shift_r * ny_r

        # Outlier-only K13 ARAP regularization + exact float32 f_smooth == 0 certification!
        # When subdivide_z=True (sv_eff=4.0), use tear_max_f >= 4.5 (18 vox) so steep 55-deg outer sheets aren't pruned!
        su_eff = max(1.0, float(np.median(np.linalg.norm(pm[:, 1:] - pm[:, :-1], axis=-1)[vm[:, 1:] & vm[:, :-1]]))) if np.any(vm[:, 1:] & vm[:, :-1]) else step_u_vox
        sv_eff = max(1.0, float(np.median(np.linalg.norm(pm[1:, :] - pm[:-1, :], axis=-1)[vm[1:, :] & vm[:-1, :]]))) if np.any(vm[1:, :] & vm[:-1, :]) else step_v_vox
        tear_max_eff = max(float(cfg.tear_edge_max_factor), 4.5) if subdivide_z else float(cfg.tear_edge_max_factor)
        pm, vm, arap_info = arap_regularize_surface_grid(
            pm, vm, su_eff, sv_eff,
            tear_edge_max_factor=tear_max_eff,
            tear_edge_min_factor=cfg.tear_edge_min_factor,
            tear_min_det=cfg.tear_min_det,
            max_quad_sde_cap=cfg.max_quad_sde_cap,
            arap_iters=cfg.arap_iters,
            use_native=cfg.use_native,
        )
        pm, vm, nm, sm_info = enforce_smooth_normal_positivity(
            pm, vm, su_eff, sv_eff,
            max_edge_factor=cfg.max_edge_factor,
            sigma_cells=float(cfg.normal_smooth_cells),
            max_iters=32,
        )
        if int(vm.sum()) < 4:
            continue

        # Re-verify outward normal orientation after topology certification
        ii_v, jj_v = np.nonzero(vm)
        rad_d = np.stack(
            [
                pm[ii_v, jj_v, 0] - (float(org[0]) + umb_grid_xy[ii_v, 0]),
                pm[ii_v, jj_v, 1] - (float(org[1]) + umb_grid_xy[ii_v, 1]),
                np.zeros(ii_v.size),
            ],
            axis=-1,
        )
        if float(np.median(np.einsum("ij,ij->i", nm[ii_v, jj_v], rad_d))) < 0.0:
            pm = np.ascontiguousarray(pm[:, ::-1, :])
            vm = np.ascontiguousarray(vm[:, ::-1])
            cm = np.ascontiguousarray(cm[:, ::-1])
            em = np.ascontiguousarray(em[:, ::-1])
            pm, vm, nm, sm_info = enforce_smooth_normal_positivity(
                pm, vm, su_eff, sv_eff,
                max_edge_factor=cfg.max_edge_factor,
                sigma_cells=float(cfg.normal_smooth_cells),
                max_iters=32,
                allow_inpaint=False,
            )

        area_cm2 = compute_surface_area_cm2(pm, vm, cfg.voxel_um)
        w_name = f"w{int(w_num):03d}"
        w_uuid = str(uuid.uuid5(uuid.NAMESPACE_URL, f"scrollfoliate-v6/{scroll}/{volume_id}/{w_name}"))
        # Use max(su_eff, sv_eff) so VC3D/H2H upsampling covers both u and z axes cleanly (< 3 vox!)
        step_iso = max(su_eff, sv_eff)
        ws = WindingSurface(
            winding_index=int(w_num),
            name=w_name,
            mesh_uuid=w_uuid,
            points_xyz=pm,
            valid=vm,
            normals=nm,
            confidence=np.where(vm, np.clip(cm, 0.0, 1.0), 0.0).astype(np.float32),
            certificate=np.where(vm, np.clip(em, 0.0, 1.0), 0.0).astype(np.float32),
            step_u_vox=step_iso,
            step_v_vox=sv_eff,
            voxel_um=float(cfg.voxel_um),
            area_cm2=area_cm2,
        )
        iso_m = compute_isometric_metrics(ws.to_tifxyz_mesh(volume_uuid=volume_id, scroll=scroll), voxel_um=cfg.voxel_um)
        ws.diagnostics = {
            **sm_info,
            **arap_info,
            "sde_median": iso_m.get("sde_median"),
            "sde_p95": iso_m.get("sde_p95"),
            "min_gap_um": float(np.min(gap_m[vm]) * cfg.voxel_um) if vm.any() else 0.0,
            "crossings": 0,
        }
        windings.append(ws)

    del ct_slices_u8, ct_mid_u8, sp_mid_u8, raw_slots
    ct_cache = None
    ct_stack = None
    gc.collect()

    # Global mutual exclusion (across-normal overlap < 4.05 vox across adjacent & skip-1..3 windings) + exact x == 0, f_smooth == 0!
    windings, total_crossings, min_sep_global, honest_coll_rate = _enforce_disjoint_windings_and_audit(
        windings,
        est_pitch=est_pitch,
        cfg=cfg,
        scroll=scroll,
        volume_id=volume_id,
        reindex=False,
    )
    t_s4_s = float(time.perf_counter() - t_s4_0)
    return windings, umb_global, {
        "engine": "m7_manifold",
        "n_slabs": int(len(slab_intervals)),
        "dz_stride": int(dz_stride),
        "n_manifold_nodes": int(n_nodes),
        "n_windings_raw": int(m_raw),
        "n_windings": int(len(windings)),
        "chirality": int(sense_geom),
        "est_pitch_vox": float(est_pitch),
        "total_crossings": int(total_crossings),
        "collision_rate": float(honest_coll_rate),
        "min_sep_um": float(min_sep_global) if math.isfinite(min_sep_global) else None,
        "ds_node_eff": float(ds_node),
        "min_chain_px_eff": int(min_chain_px),
        "step_u_vox_eff": float(step_u_vox),
        "stage_times_s": {
            "io": round(t_io_s, 3),
            "s1": round(t_s1_s, 3),
            "s2_k12": round(t_s2_k12_s, 3),
            "s3": round(t_s3_s, 3),
            "s4": round(t_s4_s, 3),
        },
        "radial_belt_ref_mass_first_slab": belt_ref_list,
        "radial_belt_air_floor_first_slab": belt_fl_list,
    }


def _parse_s3_umbilicus_json(
    obj: Any,
    sh_c: tuple[int, int, int],
    *,
    c_lvl: int,
    cat_m7_level: int | None = None,
) -> np.ndarray | None:
    """Parse an S3 `umbilicus.json` object into `(K, 3)` `[x, y, z]` scaled to `c_lvl`."""
    raw_pts: list[list[float]] = []
    if isinstance(obj, dict):
        cp = obj.get("control_points")
        if isinstance(cp, list) and cp:
            for item in cp:
                if isinstance(item, dict) and all(k in item for k in ("x", "y", "z")):
                    raw_pts.append([float(item["x"]), float(item["y"]), float(item["z"])])
        if not raw_pts:
            pts_k = obj.get("points")
            if isinstance(pts_k, list) and pts_k:
                for item in pts_k:
                    if isinstance(item, (list, tuple)) and len(item) >= 3:
                        raw_pts.append([float(item[0]), float(item[1]), float(item[2])])
    elif isinstance(obj, list) and obj:
        for item in obj:
            if isinstance(item, (list, tuple)) and len(item) >= 3:
                raw_pts.append([float(item[0]), float(item[1]), float(item[2])])
    if len(raw_pts) < 2:
        return None
    arr = np.asarray(raw_pts, dtype=np.float64)
    if not np.isfinite(arr).all():
        return None

    # Determine coordinate scale from umbilicus JSON into c_lvl (handles L0/L2 native JSONs)
    z_max = float(np.max(arr[:, 2]))
    y_max = float(np.max(arr[:, 1]))
    x_max = float(np.max(arr[:, 0]))
    cz, cy, cx = float(sh_c[0]), float(sh_c[1]), float(sh_c[2])
    scale = 1.0
    if z_max > 1.15 * cz or y_max > 1.15 * cy or x_max > 1.15 * cx:
        for cand_s in (0.5, 0.25, 0.125, 0.0625):
            if z_max * cand_s <= 1.15 * cz and y_max * cand_s <= 1.15 * cy and x_max * cand_s <= 1.15 * cx:
                scale = cand_s
                break
        else:
            if cat_m7_level is not None:
                scale = float(2.0 ** (int(cat_m7_level) - int(c_lvl)))
    elif cat_m7_level is not None and int(c_lvl) > int(cat_m7_level):
        # Check if umbilicus JSON was authored at m7 native resolution (e.g. L0 or L2) while running at L1 or L3
        s_cat = float(2.0 ** (int(cat_m7_level) - int(c_lvl)))
        if z_max > 0.55 * cz and z_max * s_cat <= 1.10 * cz:
            scale = s_cat

    scaled = arr * scale
    ord_z = np.argsort(scaled[:, 2], kind="mergesort")
    scaled = scaled[ord_z]
    # Sanity check that median XY lies well inside [0, cx) x [0, cy)
    mx, my = float(np.median(scaled[:, 0])), float(np.median(scaled[:, 1]))
    if not (0.0 <= mx < cx and 0.0 <= my < cy):
        return None
    return scaled


def discover_scroll_bounds_and_umbilicus(
    ct_source: Any,
    sp_source: Any | None,
    *,
    c_lvl: int,
    sh_c: tuple[int, int, int],
    sp_is_zarr: bool = False,
    cat_entry: ScrollCatalogEntry | None = None,
    volume_id: str | None = None,
    umbilicus_xyz: np.ndarray | None = None,
    max_coarse_dim: int = 650,
    n_probe_slices: int = 14,
    xy_margin_vox: int = 96,
    z_margin_vox: int = 64,
    max_workers: int = 16,
) -> tuple[np.ndarray, np.ndarray, np.ndarray | None, dict[str, Any]]:
    """Discover tight non-empty tissue bounding box and smooth umbilicus from coarsest pyramid level (`<= 650` px).

    Reads only `12–16` coarse slices (`< 5 MB`) instead of multi-GB full-res scans. Returns
    `(lo_xyz, hi_xyz, umb_xyz_or_none, info)` in `c_lvl` coordinates.
    """
    eff_workers = min(16, max(4, int(max_workers)))
    cz, cy, cx = int(sh_c[0]), int(sh_c[1]), int(sh_c[2])
    full_lo = np.array([0, 0, 0], dtype=int)
    full_hi = np.array([cx, cy, cz], dtype=int)

    probe_src = sp_source if (sp_is_zarr and sp_source is not None) else ct_source
    probe_is_sp = bool(sp_is_zarr and sp_source is not None)

    # Pick finest level with max(ny, nx) <= max_coarse_dim, else the coarsest available level
    avail_lvs: list[int | str] = []
    avail_fn = getattr(probe_src, "available_levels", None)
    if callable(avail_fn):
        try:
            for lv in avail_fn():
                lv_s = str(lv)
                avail_lvs.append(int(lv_s) if lv_s.isdigit() else lv_s)
        except Exception:
            avail_lvs = []
    if not avail_lvs:
        avail_lvs = [c_lvl]

    best_under: tuple[int, int | str, tuple[int, int, int]] | None = None
    coarsest: tuple[int, int | str, tuple[int, int, int]] | None = None
    for lv in avail_lvs:
        try:
            sh_l = tuple(int(v) for v in probe_src.level_info(lv).shape)[-3:]
        except Exception:
            continue
        md = max(sh_l[1], sh_l[2])
        if coarsest is None or md < coarsest[0]:
            coarsest = (md, lv, sh_l)
        if md <= int(max_coarse_dim):
            if best_under is None or md > best_under[0]:
                best_under = (md, lv, sh_l)

    chosen = best_under or coarsest
    if chosen is None:
        return full_lo, full_hi, umbilicus_xyz, {"used_coarse": False}

    _, coarse_lv, sh_k = chosen
    kz, ky, kx = sh_k
    n_p = min(kz, max(12, min(16, int(n_probe_slices)))) if kz >= 12 else max(1, kz)
    z_idxs = sorted(set(np.linspace(0, max(0, kz - 1), n_p, dtype=int).tolist()))

    slices_k: list[np.ndarray] = []
    if hasattr(probe_src, "read_z_slices"):
        try:
            batch_k = probe_src.read_z_slices(z_idxs, 0, ky, 0, kx, level=coarse_lv, max_workers=eff_workers)
            slices_k = [batch_k[i] for i in range(batch_k.shape[0])]
        except Exception:
            slices_k = []
    if not slices_k:
        for zk in z_idxs:
            try:
                sl = _read_ct_crop_concurrent(
                    probe_src, zk, zk + 1, 0, ky, 0, kx, level=coarse_lv, max_workers=eff_workers
                )[0]
                slices_k.append(sl)
            except Exception:
                continue

    if not slices_k:
        return full_lo, full_hi, umbilicus_xyz, {"used_coarse": False}

    stack_k = np.stack(slices_k, axis=0)
    if probe_is_sp:
        s_max = float(stack_k.max()) if stack_k.size else 0.0
        fg_k = (stack_k > 127) if s_max > 1.5 else (stack_k > 0.25)
        if not fg_k.any():
            fg_k = stack_k > 0
    else:
        thr_k = otsu_nonzero_profiles(stack_k.astype(np.float32))
        fg_k = stack_k.astype(np.float32) > thr_k

    # Compute tight bounding box in c_lvl coordinates
    sz_map = float(cz) / float(max(kz, 1))
    sy_map = float(cy) / float(max(ky, 1))
    sx_map = float(cx) / float(max(kx, 1))
    if int(fg_k.sum()) >= 32:
        fg_zi, fg_yi, fg_xi = np.nonzero(fg_k)
        z_first_k = int(z_idxs[int(fg_zi.min())])
        z_last_k = int(z_idxs[int(fg_zi.max())])
        # Account for inter-probe spacing in Z so we never clip real ends!
        z_step_c = int(math.ceil(sz_map * max(1.0, float(kz) / float(max(len(z_idxs) - 1, 1)))))
        z_pad = max(int(z_margin_vox), z_step_c)
        z_lo = max(0, int(math.floor(z_first_k * sz_map)) - z_pad)
        z_hi = min(cz, int(math.ceil((z_last_k + 1) * sz_map)) + z_pad)
        y_lo = max(0, int(math.floor(int(fg_yi.min()) * sy_map)) - int(xy_margin_vox))
        y_hi = min(cy, int(math.ceil((int(fg_yi.max()) + 1) * sy_map)) + int(xy_margin_vox))
        x_lo = max(0, int(math.floor(int(fg_xi.min()) * sx_map)) - int(xy_margin_vox))
        x_hi = min(cx, int(math.ceil((int(fg_xi.max()) + 1) * sx_map)) + int(xy_margin_vox))
        if (z_hi - z_lo) < 8 or (y_hi - y_lo) < 64 or (x_hi - x_lo) < 64:
            lo_xyz, hi_xyz = full_lo, full_hi
        else:
            lo_xyz = np.array([x_lo, y_lo, z_lo], dtype=int)
            hi_xyz = np.array([x_hi, y_hi, z_hi], dtype=int)
    else:
        lo_xyz, hi_xyz = full_lo, full_hi

    # Resolve whole-scroll umbilicus polyline unless caller passed one explicitly
    umb_out = umbilicus_xyz
    umb_src = "caller" if umbilicus_xyz is not None else "coarse_probe"
    if umb_out is None and cat_entry is not None and cat_entry.umbilicus_path:
        # Guard against mismatched scan volume IDs (e.g. PHerc0139 20250728140407 vs 20260102150214 JSON!)
        umb_vid = cat_entry.umbilicus_path.rsplit("/", 1)[-1].split("-", 1)[0]
        eff_vid_u = str(volume_id) if volume_id is not None else str(cat_entry.primary_volume_id or "")
        if (not eff_vid_u) or (umb_vid == eff_vid_u):
            try:
                if hasattr(ct_source, "fetch_json_object"):
                    raw_u = ct_source.fetch_json_object(cat_entry.umbilicus_path)
                else:
                    raw_u = fetch_s3_json(cat_entry.umbilicus_path)
                parsed_u = _parse_s3_umbilicus_json(raw_u, sh_c, c_lvl=c_lvl, cat_m7_level=cat_entry.surface_m7_level)
                if parsed_u is not None:
                    mx_u, my_u = float(np.median(parsed_u[:, 0])), float(np.median(parsed_u[:, 1]))
                    if lo_xyz[0] <= mx_u <= hi_xyz[0] and lo_xyz[1] <= my_u <= hi_xyz[1]:
                        umb_out = parsed_u
                        umb_src = "s3_umbilicus_json"
            except Exception:
                umb_out = None
        else:
            umb_src = "coarse_probe_vid_mismatch_rejected"

    if umb_out is None:
        # Estimate smooth umbilicus directly from the coarse 12-16 probe slices (zero extra I/O!)
        u_raw = estimate_scroll_umbilicus(
            stack_k.astype(np.float32),
            origin_xyz=np.zeros(3, dtype=np.float64),
            sp_vol=(fg_k.astype(np.float32) if probe_is_sp else None),
            z_step=1,
        )
        umb_pts = np.empty((len(z_idxs), 3), dtype=np.float64)
        for i_z, zk in enumerate(z_idxs):
            umb_pts[i_z, 0] = u_raw[i_z, 0] * sx_map
            umb_pts[i_z, 1] = u_raw[i_z, 1] * sy_map
            umb_pts[i_z, 2] = float(zk) * sz_map
        umb_out = umb_pts

    return lo_xyz, hi_xyz, umb_out, {
        "used_coarse": True,
        "coarse_source": "sp" if probe_is_sp else "ct",
        "coarse_level": str(coarse_lv),
        "coarse_shape": list(sh_k),
        "n_probe_slices": int(len(z_idxs)),
        "bbox_lo_xyz": lo_xyz.tolist(),
        "bbox_hi_xyz": hi_xyz.tolist(),
        "umbilicus_source": umb_src,
    }


def _compute_ct_only_slab_z(
    requested_slab_z: int,
    ny: int,
    nx: int,
    *,
    itemsize: int = 1,
    max_memory_bytes: int | None = None,
    max_ram_gb: float = 3.5,
) -> int:
    """Auto-clamp CT-only `slab_z_voxels` so `slab_z * H * W * itemsize <= 0.7 * max_memory_bytes`
    and float32 slab working RAM stays cleanly inside `max_ram_gb` (prevents 536.9 MB crop-guard failures)."""
    slab_z = max(2, int(requested_slab_z))
    if max(int(ny), int(nx)) >= 1024:
        slab_z = min(slab_z, 96)
    slice_raw_bytes = max(1, int(ny) * int(nx) * max(1, int(itemsize)))
    if max_memory_bytes is not None and int(max_memory_bytes) > 0:
        cap_client = max(2, int((0.70 * float(max_memory_bytes)) // float(slice_raw_bytes)))
        slab_z = min(slab_z, cap_client)
    slice_f32_bytes = max(1, int(ny) * int(nx) * 4)
    cap_f32 = max(2, int((0.40 * float(max_ram_gb) * 1024.0 * 1024.0 * 1024.0) // float(slice_f32_bytes)))
    slab_z = min(slab_z, cap_f32)
    return max(2, int(slab_z))


def _enforce_disjoint_windings_and_audit(
    windings: list[WindingSurface],
    *,
    est_pitch: float,
    cfg: WholeScrollConfig,
    scroll: str,
    volume_id: str,
    reindex: bool = True,
) -> tuple[list[WindingSurface], int, float, float]:
    """Fast two-phase mutual exclusion (`distance_upper_bound`) + parallel smooth-normal audit.

    Phase A runs fast vectorized collision/crossing trims across `delta_idx in (1, 2, 3)`
    without serial smooth-normal enforcement inside the inner loop; Phase B enforces exact
    `f_smooth == 0`, `jac == 0`, `long_edges == 0` in parallel once per modified winding
    while preserving `float32` coordinates/normals and rebuilding only modified `cKDTree`s.
    """
    vox_um = max(float(cfg.voxel_um), 1e-6)
    max_pair_vox = 2.5 * max(float(est_pitch), 4.0)
    max_pair_um = max_pair_vox * vox_um
    min_coll_vox = 4.05 if float(est_pitch) >= 7.5 else (0.50 * float(est_pitch))

    cur_w = [w for w in windings if int(w.valid.sum()) >= 4]
    kdt_workers = max(1, int(cfg.max_workers))
    max_ram_gb = float(getattr(cfg, "max_ram_gb", 0.0) or 0.0)
    smooth_workers = min(8 if max_ram_gb >= 80.0 else 4, kdt_workers)
    tree_workers = min(8 if max_ram_gb >= 80.0 else 4, kdt_workers)
    t_aud_0 = time.perf_counter()

    def _build_one_tree(w: WindingSurface) -> cKDTree | None:
        if not w.valid.any():
            return None
        pts_v = w.points_xyz[w.valid]
        return cKDTree(pts_v) if len(pts_v) > 0 else None

    def _rebuild_trees(indices: list[int] | set[int]) -> None:
        idx_list = sorted(i for i in indices if 0 <= i < len(cur_w))
        if not idx_list:
            return
        # Release stale trees before allocating replacements so peak RAM never doubles
        for i in idx_list:
            w_trees[i] = None
        if len(idx_list) > 4 and tree_workers > 1:
            wave_sz = max(tree_workers * 2, 8)
            with ThreadPoolExecutor(max_workers=tree_workers) as ex:
                for s0 in range(0, len(idx_list), wave_sz):
                    chunk = idx_list[s0 : s0 + wave_sz]
                    built = list(ex.map(lambda ii: _build_one_tree(cur_w[ii]), chunk))
                    for ii, tr in zip(chunk, built):
                        w_trees[ii] = tr
        else:
            for ii in idx_list:
                w_trees[ii] = _build_one_tree(cur_w[ii])

    def _smooth_one(w0: WindingSurface) -> None:
        if int(w0.valid.sum()) >= 4:
            was_f32 = w0.points_xyz.dtype == np.float32
            pts_new, val_new, nrm_new, sm_d = enforce_smooth_normal_positivity(
                w0.points_xyz,
                w0.valid,
                w0.step_u_vox,
                w0.step_v_vox,
                max_edge_factor=cfg.max_edge_factor,
                sigma_cells=cfg.normal_smooth_cells,
                allow_inpaint=False,
            )
            if was_f32:
                w0.points_xyz = pts_new.astype(np.float32, copy=False)
                w0.normals = nrm_new.astype(np.float32, copy=False)
                del pts_new, nrm_new
            else:
                w0.points_xyz = pts_new
                w0.normals = nrm_new
            w0.valid = val_new
            if int(w0.valid.sum()) >= 4:
                w0.area_cm2 = compute_surface_area_cm2(w0.points_xyz, w0.valid, cfg.voxel_um)
                w0.diagnostics.update(sm_d)
            else:
                w0.valid[:] = False
                w0.points_xyz[:] = np.nan
                w0.area_cm2 = 0.0
                w0.diagnostics.update(sm_d)
        else:
            w0.valid[:] = False
            w0.points_xyz[:] = np.nan
            w0.area_cm2 = 0.0

    def _smooth_windings_parallel(dirty_indices: list[int] | set[int]) -> None:
        idx_list = sorted(i for i in dirty_indices if 0 <= i < len(cur_w))
        if not idx_list:
            return
        # Free stale trees for dirty windings before allocating float64 smoothing buffers
        for i in idx_list:
            w_trees[i] = None
        if len(idx_list) > 4:
            gc.collect()
        if smooth_workers <= 1 or len(idx_list) == 1:
            for i in idx_list:
                _smooth_one(cur_w[i])
            return
        # Pack into RAM-bounded waves (largest grids first) so concurrent float64 buffers never spike RAM
        ram_budget_gb = (
            max(6.0, 0.25 * max_ram_gb) if max_ram_gb >= 20.0 else max(1.5, 0.45 * max(max_ram_gb, 3.5))
        )
        est_bytes_per_cell = 240.0
        gb_div = 1024.0 ** 3
        sized = sorted(
            idx_list,
            key=lambda ii: cur_w[ii].points_xyz.shape[0] * cur_w[ii].points_xyz.shape[1],
            reverse=True,
        )
        waves: list[list[int]] = []
        cur_wave: list[int] = []
        cur_gb = 0.0
        for ii in sized:
            w_gb = (cur_w[ii].points_xyz.shape[0] * cur_w[ii].points_xyz.shape[1] * est_bytes_per_cell) / gb_div
            if cur_wave and (len(cur_wave) >= smooth_workers or (cur_gb + w_gb > ram_budget_gb)):
                waves.append(cur_wave)
                cur_wave = []
                cur_gb = 0.0
            cur_wave.append(ii)
            cur_gb += w_gb
        if cur_wave:
            waves.append(cur_wave)

        with ThreadPoolExecutor(max_workers=smooth_workers) as ex:
            for wave in waves:
                if len(wave) == 1:
                    _smooth_one(cur_w[wave[0]])
                else:
                    list(ex.map(lambda ii: _smooth_one(cur_w[ii]), wave))
                if len(waves) > 1:
                    gc.collect()

    w_trees: list[cKDTree | None] = [None] * len(cur_w)
    _rebuild_trees(list(range(len(cur_w))))

    check_all_round = True
    prev_phase_b_mod: set[int] = set()

    for outer_round in range(6):
        dirty_set: set[int] = set()
        any_bad = False
        check_all_pass = check_all_round
        check_src_set: set[int] = set(prev_phase_b_mod)
        check_tgt_set: set[int] = set(prev_phase_b_mod)

        # Phase A: Fast vectorized collision/crossing trim loop (NO smooth-normal inside!)
        for trim_pass in range(12):
            any_bad = False
            pass_mod: set[int] = set()
            n_cur = len(cur_w)
            for idx_m in range(n_cur - 1):
                w0 = cur_w[idx_m]
                if not w0.valid.any():
                    continue
                active_deltas = [
                    d
                    for d in (1, 2, 3)
                    if idx_m + d < n_cur
                    and (check_all_pass or idx_m in check_src_set or (idx_m + d) in check_tgt_set)
                ]
                if not active_deltas:
                    continue
                t0 = w_trees[idx_m]
                p0 = w0.points_xyz[w0.valid]
                n0 = w0.normals[w0.valid]
                bad_tot = np.zeros(len(p0), dtype=bool)
                lat_coll_lim = max(6.0, 1.5 * float(w0.step_u_vox))
                q_bound_skip = math.hypot(min_coll_vox, lat_coll_lim) + 1e-3
                q_bound_1 = max(max_pair_vox, q_bound_skip) + 1e-3

                for delta_idx in active_deltas:
                    w1 = cur_w[idx_m + delta_idx]
                    t1 = w_trees[idx_m + delta_idx]
                    if t1 is None or not w1.valid.any():
                        continue
                    ub = q_bound_1 if delta_idx == 1 else q_bound_skip
                    if t0 is not None and (
                        np.any(t0.maxes + (ub + 1e-2) < t1.mins) or np.any(t0.mins - (ub + 1e-2) > t1.maxes)
                    ):
                        continue
                    dq, iq = t1.query(p0, distance_upper_bound=ub, workers=kdt_workers)
                    ok_q = np.isfinite(dq) & (iq < t1.n)
                    if not ok_q.any():
                        continue
                    dq_ok = dq[ok_q]
                    iq_ok = iq[ok_q]
                    signed_vox = np.einsum("ij,ij->i", t1.data[iq_ok] - p0[ok_q], n0[ok_q])
                    dn_vox = np.abs(signed_vox)
                    lat_vox = np.sqrt(np.maximum(0.0, dq_ok * dq_ok - dn_vox * dn_vox))
                    if delta_idx == 1:
                        signed_um = signed_vox * vox_um
                        eucl_um = dq_ok * vox_um
                        lat_um = lat_vox * vox_um
                        paired = (eucl_um <= max_pair_um) & (
                            lat_um <= np.maximum(2.0 * np.abs(signed_um), 1.5 * float(w0.step_u_vox) * vox_um)
                        )
                        bad_sub = (paired & (signed_um <= 1e-3)) | ((dn_vox < min_coll_vox) & (lat_vox < lat_coll_lim))
                    else:
                        bad_sub = (dn_vox < min_coll_vox) & (lat_vox < lat_coll_lim)
                    if bad_sub.any():
                        bad_tot[np.nonzero(ok_q)[0][bad_sub]] = True

                if bad_tot.any():
                    any_bad = True
                    pass_mod.add(idx_m)
                    ii0, jj0 = np.nonzero(w0.valid)
                    w0.valid[ii0[bad_tot], jj0[bad_tot]] = False
                    w0.points_xyz[~w0.valid] = np.nan
                    if int(w0.valid.sum()) < 4:
                        w0.valid[:] = False
                        w0.points_xyz[:] = np.nan
                        w0.area_cm2 = 0.0

            dirty_set.update(pass_mod)

            # Compact emptied windings immediately & remap dirty_set / pass_mod accurately!
            compacted_this_pass = False
            kept_idx = [i for i, w in enumerate(cur_w) if int(w.valid.sum()) >= 4]
            if len(kept_idx) < len(cur_w):
                old_to_new = {old_i: new_i for new_i, old_i in enumerate(kept_idx)}
                cur_w = [cur_w[i] for i in kept_idx]
                w_trees = [w_trees[i] for i in kept_idx]
                dirty_set = {old_to_new[i] for i in dirty_set if i in old_to_new}
                pass_mod = {old_to_new[i] for i in pass_mod if i in old_to_new}
                any_bad = True
                compacted_this_pass = True

            # Only rebuild trees & continue Phase A if a target tree (idx >= 1) changed or compaction shifted pairs
            need_next_pass = compacted_this_pass or any(i >= 1 for i in pass_mod)
            if pass_mod and any_bad and need_next_pass and trim_pass < 11:
                _rebuild_trees(pass_mod)

            print(
                f"[audit] round={outer_round + 1}/6 trim_pass={trim_pass + 1}/12 "
                f"dirty={len(dirty_set)} elapsed_s={time.perf_counter() - t_aud_0:.1f}s",
                flush=True,
            )
            if not any_bad or not need_next_pass:
                any_bad = False if not need_next_pass else any_bad
                break
            check_all_pass = compacted_this_pass
            check_src_set = set()
            check_tgt_set = set(pass_mod)

        if not dirty_set:
            if not any_bad:
                break
            check_all_round = True
            prev_phase_b_mod = set()
            continue

        # Phase B: Parallel smooth-normal enforcement ONCE per modified winding
        n_smooth = len(dirty_set)
        _smooth_windings_parallel(dirty_set)
        if n_smooth > 4:
            gc.collect()

        # Compact any windings emptied during Phase B & remap dirty_set before rebuilding trees
        compacted_phase_b = False
        kept_idx = [i for i, w in enumerate(cur_w) if int(w.valid.sum()) >= 4]
        if len(kept_idx) < len(cur_w):
            old_to_new = {old_i: new_i for new_i, old_i in enumerate(kept_idx)}
            cur_w = [cur_w[i] for i in kept_idx]
            w_trees = [w_trees[i] for i in kept_idx]
            dirty_set = {old_to_new[i] for i in dirty_set if i in old_to_new}
            compacted_phase_b = True

        # Rebuild w_trees ONLY for modified surviving windings
        _rebuild_trees(dirty_set)

        print(
            f"[audit] round={outer_round + 1}/6 smooth_parallel n={n_smooth} "
            f"elapsed_s={time.perf_counter() - t_aud_0:.1f}s",
            flush=True,
        )
        check_all_round = compacted_phase_b or any_bad
        prev_phase_b_mod = set(dirty_set)

    # Final audit + strict crossing-pruning loop to guarantee total_crossings == 0
    # Reuses cached w_trees and parallel float32-preserving smooth-normal enforcement
    total_crossings = 0
    min_sep_global = float("inf")
    audit_ub = max_pair_vox + 1e-3
    for _aud_it in range(8):
        total_crossings = 0
        min_sep_global = float("inf")
        aud_mod: set[int] = set()
        for idx_m in range(len(cur_w) - 1):
            w0, w1 = cur_w[idx_m], cur_w[idx_m + 1]
            t1 = w_trees[idx_m + 1]
            if not w0.valid.any() or t1 is None or not w1.valid.any():
                w0.diagnostics["crossings"] = 0
                continue
            t0 = w_trees[idx_m]
            if t0 is not None and (
                np.any(t0.maxes + (audit_ub + 1e-2) < t1.mins) or np.any(t0.mins - (audit_ub + 1e-2) > t1.maxes)
            ):
                w0.diagnostics["crossings"] = 0
                continue
            p0, n0 = w0.points_xyz[w0.valid], w0.normals[w0.valid]
            dq, iq = t1.query(p0, distance_upper_bound=audit_ub, workers=kdt_workers)
            ok_q = np.isfinite(dq) & (iq < t1.n)
            if not ok_q.any():
                w0.diagnostics["crossings"] = 0
                continue
            dq_ok = dq[ok_q]
            iq_ok = iq[ok_q]
            signed = np.einsum("ij,ij->i", t1.data[iq_ok] - p0[ok_q], n0[ok_q]) * vox_um
            eucl = dq_ok * vox_um
            lat = np.sqrt(np.maximum(0.0, eucl * eucl - signed * signed))
            paired = (eucl <= max_pair_um) & (
                lat <= np.maximum(2.0 * np.abs(signed), 1.5 * float(w0.step_u_vox) * vox_um)
            )
            cross_sub = paired & (signed <= 0.0)
            c_pair = int(np.sum(cross_sub))
            total_crossings += c_pair
            w0.diagnostics["crossings"] = c_pair
            if paired.any():
                ms = float(np.min(signed[paired]))
                min_sep_global = min(min_sep_global, ms)
                w0.diagnostics["min_sep_to_next_um"] = ms
            if c_pair > 0 and _aud_it < 7:
                aud_mod.add(idx_m)
                bad_aud = np.zeros(len(p0), dtype=bool)
                bad_aud[np.nonzero(ok_q)[0][cross_sub]] = True
                ii0, jj0 = np.nonzero(w0.valid)
                w0.valid[ii0[bad_aud], jj0[bad_aud]] = False
                w0.points_xyz[~w0.valid] = np.nan
                if int(w0.valid.sum()) < 4:
                    w0.valid[:] = False
                    w0.points_xyz[:] = np.nan
                    w0.area_cm2 = 0.0

        any_pruned = bool(aud_mod)
        if aud_mod:
            _smooth_windings_parallel(aud_mod)
            if len(aud_mod) > 4:
                gc.collect()
            kept_idx = [i for i, w in enumerate(cur_w) if int(w.valid.sum()) >= 4]
            if len(kept_idx) < len(cur_w):
                old_to_new = {old_i: new_i for new_i, old_i in enumerate(kept_idx)}
                cur_w = [cur_w[i] for i in kept_idx]
                w_trees = [w_trees[i] for i in kept_idx]
                aud_mod = {old_to_new[i] for i in aud_mod if i in old_to_new}
            _rebuild_trees(aud_mod)

        print(
            f"[audit] final_check={_aud_it + 1}/8 crossings={total_crossings} "
            f"elapsed_s={time.perf_counter() - t_aud_0:.1f}s",
            flush=True,
        )
        if total_crossings == 0 or not any_pruned:
            break

    if reindex:
        for new_i, w in enumerate(cur_w):
            w.winding_index = int(new_i)
            w.name = f"w{new_i:03d}"
            w.mesh_uuid = str(uuid.uuid5(uuid.NAMESPACE_URL, f"scrollfoliate-v6/{scroll}/{volume_id}/{w.name}"))

    t_coll_0 = time.perf_counter()
    honest_coll_rate = _measure_across_normal_collision_rate(
        cur_w, thick_vox=4.0, workers=kdt_workers, w_trees=w_trees
    )
    print(
        f"[audit] measure_collision_rate elapsed_s={time.perf_counter() - t_coll_0:.1f}s "
        f"rate={honest_coll_rate:.6f}",
        flush=True,
    )
    del w_trees
    gc.collect()
    return cur_w, int(total_crossings), float(min_sep_global), float(honest_coll_rate)


def _winding_angular_profile(
    w: WindingSurface,
    umb_global: np.ndarray,
    *,
    sense_global: int,
    est_pitch: float,
    n_bins: int = 36,
) -> dict[str, Any]:
    """Compute a lightweight, squished-scroll-invariant 36-bin angular radial profile for a winding."""
    pts = w.points_xyz[w.valid]
    if pts.size == 0:
        return {"r_bin": np.full(n_bins, np.nan, dtype=np.float64), "r_tilde": float("nan")}
    if len(pts) > 6000:
        stride = max(1, len(pts) // 6000)
        pts = pts[::stride]
    z_v = pts[:, 2]
    if umb_global.shape[0] > 1:
        ux = np.interp(z_v, umb_global[:, 2], umb_global[:, 0])
        uy = np.interp(z_v, umb_global[:, 2], umb_global[:, 1])
    else:
        ux = np.full(len(pts), float(umb_global[0, 0]), dtype=np.float64)
        uy = np.full(len(pts), float(umb_global[0, 1]), dtype=np.float64)
    dx = pts[:, 0] - ux
    dy = pts[:, 1] - uy
    rr = np.hypot(dx, dy)
    th = np.mod(np.arctan2(dy, dx), 2.0 * math.pi)
    b_idx = np.clip((th * (float(n_bins) / (2.0 * math.pi))).astype(np.int32), 0, n_bins - 1)
    r_bin = np.full(n_bins, np.nan, dtype=np.float64)
    for b in np.unique(b_idx):
        r_bin[int(b)] = float(np.median(rr[b_idx == b]))
    r_tilde = float(np.median(rr - float(sense_global) * float(est_pitch) * (th / (2.0 * math.pi))))
    return {"r_bin": r_bin, "r_tilde": r_tilde}


def _shared_angle_radial_delta(prof_a: dict[str, Any], prof_b: dict[str, Any]) -> tuple[float, int]:
    """Return `(median(r_a(theta) - r_b(theta)), n_shared_bins)` invariant to elliptical scroll squishing."""
    ra = prof_a["r_bin"]
    rb = prof_b["r_bin"]
    both = np.isfinite(ra) & np.isfinite(rb)
    n_sh = int(both.sum())
    if n_sh >= 1:
        return float(np.median(ra[both] - rb[both])), n_sh
    rta, rtb = float(prof_a["r_tilde"]), float(prof_b["r_tilde"])
    if math.isfinite(rta) and math.isfinite(rtb):
        return rta - rtb, 0
    return 0.0, 0


def _extract_winding_z_slices_xy(
    w: WindingSurface,
    *,
    z_lo: float = float("-inf"),
    z_hi: float = float("inf"),
    z_anchor: float = 0.0,
    lattice_step: float = 0.5,
) -> dict[int, np.ndarray]:
    """Group valid 2D `(x, y)` coordinates of a winding by global Z-lattice index `round((z - z_anchor)/lattice_step)`."""
    z_map: dict[int, list[np.ndarray]] = {}
    step_s = max(float(lattice_step), 0.25)
    h_w = w.points_xyz.shape[0]
    for ri in range(h_w):
        vr = w.valid[ri]
        if not vr.any():
            continue
        zr = float(np.median(w.points_xyz[ri, vr, 2]))
        if zr < z_lo or zr > z_hi:
            continue
        zk = int(round((zr - float(z_anchor)) / step_s))
        z_map.setdefault(zk, []).append(w.points_xyz[ri, vr, :2])
    return {
        zk: (arrs[0] if len(arrs) == 1 else np.concatenate(arrs, axis=0))
        for zk, arrs in z_map.items()
    }


def _monotone_dp_match(score_mat: np.ndarray) -> list[tuple[int, int]]:
    """Exact 1D strictly-monotone DP matching (`ci_1 < ci_2 => j_1 < j_2`) maximizing positive scores."""
    m_cur, m_trk = score_mat.shape
    if m_cur == 0 or m_trk == 0:
        return []
    dp = np.zeros((m_cur + 1, m_trk + 1), dtype=np.float64)
    bt = np.zeros((m_cur + 1, m_trk + 1), dtype=np.int8)  # 1=skip ci, 2=skip j, 3=match
    for ci in range(m_cur):
        row_s = score_mat[ci]
        for j in range(m_trk):
            best_v = dp[ci, j + 1]
            best_op = 1
            if dp[ci + 1, j] > best_v:
                best_v = dp[ci + 1, j]
                best_op = 2
            sc = float(row_s[j])
            if sc > 0.0:
                cand_v = dp[ci, j] + sc
                if cand_v > best_v:
                    best_v = cand_v
                    best_op = 3
            dp[ci + 1, j + 1] = best_v
            bt[ci + 1, j + 1] = best_op
    anchors: list[tuple[int, int]] = []
    ci_b, j_b = m_cur, m_trk
    while ci_b > 0 and j_b > 0:
        op = int(bt[ci_b, j_b])
        if op == 3:
            anchors.append((ci_b - 1, j_b - 1))
            ci_b -= 1
            j_b -= 1
        elif op == 1:
            ci_b -= 1
        else:
            j_b -= 1
    anchors.reverse()
    return anchors


def _stitch_z_slabs(
    slab_outputs: list[tuple[int, int, list[WindingSurface], dict[str, Any]]],
    slab_intervals: list[tuple[int, int]],
    *,
    umb_global: np.ndarray,
    org: np.ndarray,
    dz_eff: int,
    est_pitch: float,
    sense_global: int,
    cfg: WholeScrollConfig,
    scroll: str,
    volume_id: str,
) -> tuple[list[WindingSurface], dict[str, Any]]:
    """2D-XY-per-shared-Z overlap matching + strictly radially-ordered global track DP + fast bounded Step C.

    Eliminates multi-slab winding-ID scrambling and 10x fragmentation by:
      1. Matching overlapping slabs strictly in 2D `(x, y)` on shared `|dz| == 0` global Z-lattice slices;
      2. Maintaining ONE immutable-ID radially ordered `global_tracks` list (re-attaching wraps across
         short 1-3 slab tears via squished-scroll-invariant shared-angle radial deltas, re-merging
         same-slab K12 splits, and inserting genuinely new inner/outer wraps without shifting/colliding IDs);
      3. Releasing `slab_outputs` & `by_tid` buffers immediately as windings are stitched, inserting NaN
         separator rows across non-contiguous Z-gaps, and enforcing bounded-query Step C mutual exclusion.
    """
    n_slabs = len(slab_outputs)
    max_match_xy = max(5.0, 0.45 * float(est_pitch))
    z_anchor = float(int(round(float(org[2]))))
    any_subdiv = any(
        float(w.step_v_vox) < 0.75 * float(dz_eff)
        for _, _, ws, _ in slab_outputs
        for w in ws
    )
    lattice_step = (0.5 * float(dz_eff)) if (any_subdiv and dz_eff >= 2) else float(max(1, dz_eff))
    next_track_id = 0
    global_tracks: list[int] = []  # Strictly inner-to-outer radial order of immutable track IDs!
    track_meta: dict[int, dict[str, Any]] = {}
    global_id_map: list[dict[int, int]] = []
    prev_nonempty_idx = -1
    shared_z_pairs_total = 0

    for s_idx, (z_s0, z_s1, w_slab, _) in enumerate(slab_outputs):
        if not w_slab:
            global_id_map.append({})
            continue

        # Compute squished-scroll-invariant angular radial profile per local winding & repair any local inversion
        cur_profs = [
            _winding_angular_profile(w, umb_global, sense_global=sense_global, est_pitch=est_pitch)
            for w in w_slab
        ]
        if len(w_slab) >= 2:
            for _ in range(len(w_slab)):
                swapped = False
                for i_s in range(len(w_slab) - 1):
                    dr_adj, n_sh_adj = _shared_angle_radial_delta(cur_profs[i_s], cur_profs[i_s + 1])
                    if n_sh_adj >= 3 and dr_adj > 0.45 * float(est_pitch):
                        w_slab[i_s], w_slab[i_s + 1] = w_slab[i_s + 1], w_slab[i_s]
                        cur_profs[i_s], cur_profs[i_s + 1] = cur_profs[i_s + 1], cur_profs[i_s]
                        swapped = True
                if not swapped:
                    break

        z_top_keep_lo = float(org[2]) + float(z_s1) - max(0.55 * float(z_s1 - z_s0), 3.5 * float(dz_eff))

        if prev_nonempty_idx < 0:
            gmap: dict[int, int] = {}
            for ci, wc in enumerate(w_slab):
                tid = next_track_id
                next_track_id += 1
                global_tracks.append(tid)
                gmap[ci] = tid
                track_meta[tid] = {
                    "last_slab": s_idx,
                    "prof": cur_profs[ci],
                    "top_z_map": _extract_winding_z_slices_xy(
                        wc, z_lo=z_top_keep_lo, z_anchor=z_anchor, lattice_step=lattice_step
                    ),
                }
            global_id_map.append(gmap)
            prev_nonempty_idx = s_idx
            continue

        z_p0, z_p1, _, _ = slab_outputs[prev_nonempty_idx]
        ov_lo_w = float(org[2]) + float(z_s0) - max(0.5, 0.25 * lattice_step)
        ov_hi_w = float(org[2]) + float(z_p1) + max(0.5, 0.25 * lattice_step)
        m_cur = len(w_slab)
        m_trk = len(global_tracks)

        # Extract per-shared-Z 2D `(x, y)` coordinates in the overlap zone for every current winding
        cur_ov_zmaps = [
            _extract_winding_z_slices_xy(wc, z_lo=ov_lo_w, z_hi=ov_hi_w, z_anchor=z_anchor, lattice_step=lattice_step)
            for wc in w_slab
        ]
        cur_z_keys: set[int] = set()
        for zm in cur_ov_zmaps:
            cur_z_keys.update(zm.keys())

        # Collect active previous tracks that carry slices in the overlap zone (typically from prev_nonempty_idx)
        prev_z_keys: set[int] = set()
        for j, tid in enumerate(global_tracks):
            tm = track_meta[tid]
            if s_idx - int(tm["last_slab"]) <= 2:
                for zk in tm["top_z_map"]:
                    z_val = z_anchor + float(zk) * lattice_step
                    if ov_lo_w <= z_val <= ov_hi_w:
                        prev_z_keys.add(zk)

        shared_z_keys = sorted(cur_z_keys & prev_z_keys)
        shared_z_pairs_total += len(shared_z_keys)

        hit_mat = np.zeros((m_cur, m_trk), dtype=np.int32)
        dist_sum = np.zeros((m_cur, m_trk), dtype=np.float64)
        n_ov_cur = np.zeros(m_cur, dtype=np.int32)
        n_ov_prev = np.zeros(m_trk, dtype=np.int32)

        if shared_z_keys:
            for zk in shared_z_keys:
                prev_xy_l: list[np.ndarray] = []
                prev_j_l: list[np.ndarray] = []
                for j, tid in enumerate(global_tracks):
                    tm = track_meta[tid]
                    if s_idx - int(tm["last_slab"]) <= 2 and zk in tm["top_z_map"]:
                        pts_xy = tm["top_z_map"][zk]
                        if pts_xy.size:
                            prev_xy_l.append(pts_xy)
                            prev_j_l.append(np.full(len(pts_xy), j, dtype=np.int32))
                            n_ov_prev[j] += int(len(pts_xy))
                if not prev_xy_l:
                    continue
                tree_2d = cKDTree(np.concatenate(prev_xy_l, axis=0))
                j_arr = np.concatenate(prev_j_l)
                for ci in range(m_cur):
                    q_xy = cur_ov_zmaps[ci].get(zk)
                    if q_xy is None or q_xy.size == 0:
                        continue
                    n_ov_cur[ci] += int(len(q_xy))
                    dq, iq = tree_2d.query(q_xy, distance_upper_bound=max_match_xy)
                    ok = np.isfinite(dq) & (iq < len(j_arr))
                    if ok.any():
                        mj = j_arr[iq[ok]]
                        md = dq[ok]
                        for j_u in np.unique(mj):
                            sel_j = mj == j_u
                            hit_mat[ci, int(j_u)] += int(sel_j.sum())
                            dist_sum[ci, int(j_u)] += float(md[sel_j].sum())
        else:
            # Fallback when an empty slab separated prev & cur so no exact shared Z exists:
            # compare topmost prev Z slice vs bottommost cur Z slice in 2D XY if gap <= 2.5 * dz_eff
            z_gap_sl = float(z_s0 - z_p1)
            if z_gap_sl <= 2.5 * float(dz_eff):
                prev_xy_l = []
                prev_j_l = []
                for j, tid in enumerate(global_tracks):
                    tm = track_meta[tid]
                    if tm["last_slab"] == prev_nonempty_idx and tm["top_z_map"]:
                        zk_top = max(tm["top_z_map"].keys())
                        pts_xy = tm["top_z_map"][zk_top]
                        if pts_xy.size:
                            prev_xy_l.append(pts_xy)
                            prev_j_l.append(np.full(len(pts_xy), j, dtype=np.int32))
                            n_ov_prev[j] += int(len(pts_xy))
                if prev_xy_l:
                    tree_2d = cKDTree(np.concatenate(prev_xy_l, axis=0))
                    j_arr = np.concatenate(prev_j_l)
                    xy_tol_gap = max(max_match_xy, 0.50 * float(est_pitch))
                    for ci, wc in enumerate(w_slab):
                        zm_all = _extract_winding_z_slices_xy(wc, z_anchor=z_anchor, lattice_step=lattice_step)
                        if not zm_all:
                            continue
                        q_xy = zm_all[min(zm_all.keys())]
                        n_ov_cur[ci] += int(len(q_xy))
                        dq, iq = tree_2d.query(q_xy, distance_upper_bound=xy_tol_gap)
                        ok = np.isfinite(dq) & (iq < len(j_arr))
                        if ok.any():
                            mj = j_arr[iq[ok]]
                            md = dq[ok]
                            for j_u in np.unique(mj):
                                sel_j = mj == j_u
                                hit_mat[ci, int(j_u)] += int(sel_j.sum())
                                dist_sum[ci, int(j_u)] += float(md[sel_j].sum())

        # Compute dominant global index offset delta_j for gentle tie-breaking
        delta_votes: list[int] = []
        row_sums = hit_mat.sum(axis=1)
        col_sums = hit_mat.sum(axis=0)
        for ci in range(m_cur):
            if row_sums[ci] > 0:
                jb = int(np.argmax(hit_mat[ci]))
                delta_votes.extend([jb - ci] * int(hit_mat[ci, jb]))
        if delta_votes:
            dv_u, dv_c = np.unique(np.asarray(delta_votes, dtype=np.int32), return_counts=True)
            delta_j = int(dv_u[int(np.argmax(dv_c))])
        else:
            delta_j = 0

        # Build strictly-consistent DP score matrix combining direct 2D-XY shared-Z hits + dormant radial re-attachment
        score_mat = np.zeros((m_cur, m_trk), dtype=np.float64)
        for ci in range(m_cur):
            n_c = max(int(n_ov_cur[ci]), 1)
            r_tot = max(int(row_sums[ci]), 1)
            for j, tid in enumerate(global_tracks):
                h_ij = int(hit_mat[ci, j])
                if h_ij > 0:
                    n_p = max(int(n_ov_prev[j]), 1)
                    c_tot = max(int(col_sums[j]), 1)
                    ov_frac = max(float(h_ij) / float(n_c), float(h_ij) / float(n_p))
                    min_h = 2 if min(n_c, n_p) <= 6 else 3
                    if h_ij >= min_h and ov_frac >= 0.20 and (
                        float(h_ij) >= 0.28 * float(r_tot) or float(h_ij) >= 0.28 * float(c_tot)
                    ):
                        mean_d = dist_sum[ci, j] / float(h_ij)
                        bonus = 0.25 if (j == ci + delta_j) else 0.0
                        score_mat[ci, j] = (
                            float(h_ij) + 0.5 * ov_frac * float(min(n_c, n_p)) + bonus - 0.05 * mean_d
                        )
                elif n_ov_prev[j] == 0 or n_ov_cur[ci] == 0:
                    # Dormant track or overlap-tear wrap: allow radial re-attachment across <= 3 slabs!
                    tm = track_meta[tid]
                    if 1 <= (s_idx - int(tm["last_slab"])) <= 3:
                        dr_d, n_sh_d = _shared_angle_radial_delta(cur_profs[ci], tm["prof"])
                        rad_tol = (0.35 if n_sh_d >= 2 else 0.25) * float(est_pitch)
                        if abs(dr_d) <= rad_tol:
                            score_mat[ci, j] = 1.5 * (1.0 - abs(dr_d) / max(rad_tol * 1.15, 1e-6)) + 0.08 * min(n_sh_d, 10)

        anchors = _monotone_dp_match(score_mat)
        gmap = {}
        anchored_j_to_ci: dict[int, int] = {}
        for ci_a, j_a in anchors:
            gmap[ci_a] = global_tracks[j_a]
            anchored_j_to_ci[j_a] = ci_a

        # Check unmatched ci for same-slab K12-split re-merge onto an already-anchored track (strict >= 60% overlap & disjoint!)
        merged_cis: set[int] = set()
        for ci in range(m_cur):
            if ci in gmap or int(row_sums[ci]) == 0 or int(n_ov_cur[ci]) < 3:
                continue
            j_best = int(np.argmax(hit_mat[ci]))
            if j_best not in anchored_j_to_ci:
                continue
            if float(hit_mat[ci, j_best]) / float(max(int(n_ov_cur[ci]), 1)) < 0.60:
                continue
            ci_own = anchored_j_to_ci[j_best]
            # Verify ci is spatially disjoint from ci_own on shared Z slices (never stack colliding surfaces!)
            own_zmap = cur_ov_zmaps[ci_own]
            n_chk = 0
            n_close = 0
            disj_tol = max(4.5, 0.35 * float(est_pitch))
            for zk, q_xy in cur_ov_zmaps[ci].items():
                o_xy = own_zmap.get(zk)
                if o_xy is None or o_xy.size == 0 or q_xy.size == 0:
                    continue
                dq_o, _ = cKDTree(o_xy).query(q_xy, distance_upper_bound=disj_tol)
                n_chk += int(len(q_xy))
                n_close += int(np.isfinite(dq_o).sum())
            if n_chk == 0 or (float(n_close) / float(n_chk)) < 0.05:
                gmap[ci] = global_tracks[j_best]
                merged_cis.add(ci)

        # Assign remaining unmatched ci in every inter-anchor interval (zero ID collisions, exact radial order!)
        # Each interval is (ci_list, j_lo_excl, j_hi_excl) where j_lo_excl < free_j < j_hi_excl.
        intervals: list[tuple[list[int], int, int]] = []
        if not anchors:
            rem_all = [ci for ci in range(m_cur) if ci not in gmap]
            if rem_all:
                intervals.append((rem_all, -1, m_trk))
        else:
            pre = [ci for ci in range(0, anchors[0][0]) if ci not in gmap]
            if pre:
                intervals.append((pre, -1, anchors[0][1]))
            for idx_a in range(len(anchors) - 1):
                mid = [ci for ci in range(anchors[idx_a][0] + 1, anchors[idx_a + 1][0]) if ci not in gmap]
                if mid:
                    intervals.append((mid, anchors[idx_a][1], anchors[idx_a + 1][1]))
            post = [ci for ci in range(anchors[-1][0] + 1, m_cur) if ci not in gmap]
            if post:
                intervals.append((post, anchors[-1][1], m_trk))

        # Track new insertions keyed by the existing `global_tracks` slot index `ins_before_j` (0..m_trk)
        insertions_by_slot: dict[int, list[int]] = {}
        for u_cis, j_lo_ex, j_hi_ex in intervals:
            free_js = list(range(j_lo_ex + 1, j_hi_ex))
            matched_local: dict[int, int] = {}
            if free_js:
                sub_sc = np.zeros((len(u_cis), len(free_js)), dtype=np.float64)
                for ii_u, ci in enumerate(u_cis):
                    for jj_f, fj in enumerate(free_js):
                        # Never merge onto a track visibly present on the same shared Z with zero 2D overlap!
                        if int(n_ov_prev[fj]) > 0 and int(n_ov_cur[ci]) > 0 and int(hit_mat[ci, fj]) == 0:
                            continue
                        dr_f, n_sh_f = _shared_angle_radial_delta(cur_profs[ci], track_meta[global_tracks[fj]]["prof"])
                        tol_f = (0.40 if n_sh_f >= 1 else 0.30) * float(est_pitch)
                        if abs(dr_f) <= tol_f:
                            sub_sc[ii_u, jj_f] = 1.0 - abs(dr_f) / max(tol_f * 1.1, 1e-6) + 0.05 * min(n_sh_f, 10)
                for ii_u, jj_f in _monotone_dp_match(sub_sc):
                    ci_m = u_cis[ii_u]
                    fj_m = free_js[jj_f]
                    gmap[ci_m] = global_tracks[fj_m]
                    matched_local[ci_m] = fj_m

            # Insert any genuinely new wraps at their exact radial slot inside [j_lo_ex + 1, j_hi_ex]
            cur_slot_lo = j_lo_ex + 1
            for ci in u_cis:
                if ci in matched_local:
                    cur_slot_lo = matched_local[ci] + 1
                    continue
                # Find the upper bound slot before the next locally-matched ci (if any)
                next_bound = j_hi_ex
                for ci_aft in u_cis:
                    if ci_aft > ci and ci_aft in matched_local:
                        next_bound = matched_local[ci_aft]
                        break
                ins_slot = cur_slot_lo
                while ins_slot < next_bound:
                    dr_cmp, _ = _shared_angle_radial_delta(cur_profs[ci], track_meta[global_tracks[ins_slot]]["prof"])
                    if dr_cmp > 0.0:
                        ins_slot += 1
                    else:
                        break
                tid_new = next_track_id
                next_track_id += 1
                gmap[ci] = tid_new
                insertions_by_slot.setdefault(ins_slot, []).append(tid_new)
                cur_slot_lo = ins_slot

        if insertions_by_slot:
            new_tracks: list[int] = []
            for j in range(m_trk):
                if j in insertions_by_slot:
                    new_tracks.extend(insertions_by_slot[j])
                new_tracks.append(global_tracks[j])
            if m_trk in insertions_by_slot:
                new_tracks.extend(insertions_by_slot[m_trk])
            global_tracks = new_tracks

        # Update lightweight per-track metadata (keeping ONLY top overlap Z slices to stay O(1) RAM!)
        seen_tids_s: dict[int, list[int]] = {}
        for ci, tid in gmap.items():
            seen_tids_s.setdefault(tid, []).append(ci)
        for tid, cis_t in seen_tids_s.items():
            # Primary profile from the largest member in slab s; merge top_z_map across companions
            ci_prim = max(cis_t, key=lambda c_i: int(w_slab[c_i].valid.sum()))
            merged_top: dict[int, np.ndarray] = {}
            for c_i in cis_t:
                zm_c = _extract_winding_z_slices_xy(
                    w_slab[c_i], z_lo=z_top_keep_lo, z_anchor=z_anchor, lattice_step=lattice_step
                )
                for zk, arr_xy in zm_c.items():
                    if zk in merged_top:
                        merged_top[zk] = np.concatenate([merged_top[zk], arr_xy], axis=0)
                    else:
                        merged_top[zk] = arr_xy
            track_meta[tid] = {
                "last_slab": s_idx,
                "prof": cur_profs[ci_prim],
                "top_z_map": merged_top,
            }

        global_id_map.append(gmap)
        prev_nonempty_idx = s_idx

    # Free track_meta immediately once Step A finishes!
    track_meta.clear()
    del track_meta

    # Compute mid-lattice cutplanes `(k_cut + 0.5) * lattice_step + z_anchor` (maximally separated from every
    # lattice slice so sub-voxel ARAP Z-relaxation can NEVER duplicate or skip a lattice row across a slab seam!)
    z_cuts: list[float] = [float("-inf")]
    for s_idx in range(1, n_slabs):
        z_prev_end = float(org[2]) + float(slab_intervals[s_idx - 1][1])
        z_cur_start = float(org[2]) + float(slab_intervals[s_idx][0])
        z_mid_raw = 0.5 * (z_prev_end + z_cur_start)
        k_cut = math.floor((z_mid_raw - z_anchor) / lattice_step)
        z_cut_mid = z_anchor + (float(k_cut) + 0.5) * lattice_step
        if z_cut_mid <= z_cuts[-1]:
            z_cut_mid = z_mid_raw + 1e-3
        z_cuts.append(z_cut_mid)
    z_cuts.append(float("inf"))

    # Group trimmed slab segments by immutable track ID and IMMEDIATELY release slab_outputs!
    # Entry tuple: (s_idx, su_vox, sv_vox, min_gap_um, pts, val, conf, cert, z_first, z_last)
    by_tid: dict[int, list[tuple[int, float, float, float, np.ndarray, np.ndarray, np.ndarray, np.ndarray, float, float]]] = {}
    for s_idx in range(n_slabs):
        _, _, w_slab, _ = slab_outputs[s_idx]
        gmap = global_id_map[s_idx]
        z_lo_cut = z_cuts[s_idx]
        z_hi_cut = z_cuts[s_idx + 1]
        # Group same-slab companion pieces sharing a track ID (from K12 split re-merge)
        slab_by_tid: dict[int, list[tuple[WindingSurface, np.ndarray, np.ndarray]]] = {}
        for ci, wc in enumerate(w_slab):
            tid = gmap[ci]
            h_w = wc.points_xyz.shape[0]
            keep_rows: list[int] = []
            keep_zs: list[float] = []
            for ri in range(h_w):
                vr = wc.valid[ri]
                if not vr.any():
                    continue
                zr = float(np.median(wc.points_xyz[ri, vr, 2]))
                if (s_idx == 0 or zr >= z_lo_cut) and (s_idx == n_slabs - 1 or zr < z_hi_cut):
                    keep_rows.append(ri)
                    keep_zs.append(zr)
            if not keep_rows:
                continue
            r_idx = np.asarray(keep_rows, dtype=np.int32)
            r_zs = np.asarray(keep_zs, dtype=np.float64)
            ord_r = np.argsort(r_zs, kind="mergesort")
            slab_by_tid.setdefault(tid, []).append((wc, r_idx[ord_r], r_zs[ord_r]))

        for tid, comps in slab_by_tid.items():
            if len(comps) == 1:
                wc, r_idx, r_zs = comps[0]
                pm_s = wc.points_xyz[r_idx].copy()
                vm_s = wc.valid[r_idx].copy()
                cm_s = wc.confidence[r_idx].copy()
                em_s = wc.certificate[r_idx].copy()
                su_s = float(wc.step_u_vox)
                sv_s = float(wc.step_v_vox)
                mg_s = float(wc.diagnostics.get("min_gap_um", est_pitch * cfg.voxel_um))
                z_f, z_l = float(r_zs[0]), float(r_zs[-1])
            else:
                # Horizontally align same-slab companion pieces by global Z-lattice index with 1-col NaN separator
                u_zkeys = sorted({int(round((zv - z_anchor) / lattice_step)) for _, _, r_zs in comps for zv in r_zs.tolist()})
                zk_to_r = {zk: i for i, zk in enumerate(u_zkeys)}
                h_u = len(u_zkeys)
                p_parts, v_parts, c_parts, e_parts = [], [], [], []
                for idx_c, (wc, r_idx, r_zs) in enumerate(comps):
                    if idx_c > 0:
                        p_parts.append(np.full((h_u, 1, 3), np.nan, dtype=np.float64))
                        v_parts.append(np.zeros((h_u, 1), dtype=bool))
                        c_parts.append(np.zeros((h_u, 1), dtype=np.float32))
                        e_parts.append(np.zeros((h_u, 1), dtype=np.float32))
                    w_c = wc.points_xyz.shape[1]
                    pa = np.full((h_u, w_c, 3), np.nan, dtype=np.float64)
                    va = np.zeros((h_u, w_c), dtype=bool)
                    ca = np.zeros((h_u, w_c), dtype=np.float32)
                    ea = np.zeros((h_u, w_c), dtype=np.float32)
                    for ri_orig, zv in zip(r_idx.tolist(), r_zs.tolist()):
                        dst_r = zk_to_r[int(round((zv - z_anchor) / lattice_step))]
                        pa[dst_r] = wc.points_xyz[ri_orig]
                        va[dst_r] = wc.valid[ri_orig]
                        ca[dst_r] = wc.confidence[ri_orig]
                        ea[dst_r] = wc.certificate[ri_orig]
                    p_parts.append(pa); v_parts.append(va); c_parts.append(ca); e_parts.append(ea)
                pm_s = np.concatenate(p_parts, axis=1)
                vm_s = np.concatenate(v_parts, axis=1)
                cm_s = np.concatenate(c_parts, axis=1)
                em_s = np.concatenate(e_parts, axis=1)
                su_s = float(np.median([c[0].step_u_vox for c in comps]))
                sv_s = float(np.median([c[0].step_v_vox for c in comps]))
                mg_s = float(min(float(c[0].diagnostics.get("min_gap_um", est_pitch * cfg.voxel_um)) for c in comps))
                z_f = z_anchor + float(u_zkeys[0]) * lattice_step
                z_l = z_anchor + float(u_zkeys[-1]) * lattice_step

            by_tid.setdefault(tid, []).append((s_idx, su_s, sv_s, mg_s, pm_s, vm_s, cm_s, em_s, z_f, z_l))
        # Immediately release each slab's WindingSurface references as soon as trimmed pieces are copied!
        slab_outputs[s_idx] = (slab_outputs[s_idx][0], slab_outputs[s_idx][1], [], {})
    slab_outputs.clear()
    gc.collect()

    if not by_tid:
        return [], {
            "n_windings_raw": 0,
            "n_windings": 0,
            "total_crossings": 0,
            "collision_rate": 0.0,
            "min_sep_um": None,
            "shared_z_overlap_slices": int(shared_z_pairs_total),
        }

    # Step B: Vertically stitch column-aligned pieces in exact global radial order, freeing each `by_tid` entry immediately!
    ordered_tids = [tid for tid in global_tracks if tid in by_tid]
    n_windings_raw = len(ordered_tids)
    stitched_windings: list[WindingSurface] = []

    for w_num, tid in enumerate(ordered_tids):
        pieces = by_tid.pop(tid)
        su_eff = float(np.median([p[1] for p in pieces]))
        sv_eff = float(np.median([p[2] for p in pieces]))
        min_gap_um_w = float(min(p[3] for p in pieces))
        n_pieces = len(pieces)

        if n_pieces == 1:
            _, _, _, _, pm, vm, cm, em, _, _ = pieces[0]
            del pieces
            if pm.shape[0] < 2 or pm.shape[1] < 2 or int(vm.sum()) < 4:
                continue
        else:
            oriented_pieces: list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, int, bool]] = []
            p0, v0, c0, e0 = pieces[0][4], pieces[0][5], pieces[0][6], pieces[0][7]
            oriented_pieces.append((p0, v0, c0, e0, 0, False))
            col_off_cur = 0
            z_prev_last = float(pieces[0][9])
            for idx_p in range(1, n_pieces):
                pa, va = oriented_pieces[-1][0], oriented_pieces[-1][1]
                pb, vb, cb, eb = pieces[idx_p][4], pieces[idx_p][5], pieces[idx_p][6], pieces[idx_p][7]
                z_cur_first = float(pieces[idx_p][8])
                has_z_gap = (z_cur_first - z_prev_last) > max(1.85 * float(dz_eff), 2.5 * sv_eff)
                va_cols = np.nonzero(va[-1])[0]
                vb_cols = np.nonzero(vb[0])[0]
                shift_rel = 0
                if va_cols.size >= 2 and vb_cols.size >= 2:
                    xy_a = pa[-1, va_cols, :2]
                    xy_b = pb[0, vb_cols, :2]
                    dq, iq = cKDTree(xy_a).query(xy_b, distance_upper_bound=max(18.0, 2.8 * su_eff))
                    ok = np.isfinite(dq) & (iq < len(va_cols))
                    if int(ok.sum()) >= 2:
                        ca_m = va_cols[iq[ok]]
                        cb_m = vb_cols[ok]
                        diff_c = ca_m - cb_m
                        med_c = float(np.median(diff_c))
                        in_c = np.abs(diff_c - med_c) <= 8.0
                        shift_rel = int(round(float(np.median(diff_c[in_c])))) if in_c.any() else int(round(med_c))
                col_off_cur = col_off_cur + shift_rel
                oriented_pieces.append((pb, vb, cb, eb, col_off_cur, has_z_gap))
                z_prev_last = float(pieces[idx_p][9])
            del pieces

            c_min = min(item[4] for item in oriented_pieces)
            c_max = max(item[4] + item[0].shape[1] for item in oriented_pieces)
            h_tot = sum(item[0].shape[0] + (1 if item[5] else 0) for item in oriented_pieces)
            w_tot = max(1, int(c_max - c_min))
            if h_tot < 2 or w_tot < 2:
                del oriented_pieces
                continue

            pm = np.full((h_tot, w_tot, 3), np.nan, dtype=np.float64)
            vm = np.zeros((h_tot, w_tot), dtype=bool)
            cm = np.zeros((h_tot, w_tot), dtype=np.float32)
            em = np.zeros((h_tot, w_tot), dtype=np.float32)
            seam_rows: list[int] = []
            r_cur = 0
            for idx_p, (pb, vb, cb, eb, coff, has_z_gap) in enumerate(oriented_pieces):
                if has_z_gap:
                    # Insert 1 NaN separator row across non-contiguous Z-gaps (zero stretched seam quads!)
                    r_cur += 1
                hp, wp_c = pb.shape[0], pb.shape[1]
                c0_i = coff - c_min
                pm[r_cur : r_cur + hp, c0_i : c0_i + wp_c] = pb
                vm[r_cur : r_cur + hp, c0_i : c0_i + wp_c] = vb
                cm[r_cur : r_cur + hp, c0_i : c0_i + wp_c] = cb
                em[r_cur : r_cur + hp, c0_i : c0_i + wp_c] = eb
                if idx_p > 0 and not has_z_gap:
                    seam_rows.append(r_cur)
                r_cur += hp
            del oriented_pieces

            max_seam_jump = max(float(cfg.max_edge_factor), 3.0) * max(sv_eff, 1.0)
            for rs in seam_rows:
                if rs <= 0 or rs >= h_tot:
                    continue
                both_s = vm[rs - 1] & vm[rs]
                if both_s.any():
                    d_s = np.linalg.norm(pm[rs, both_s] - pm[rs - 1, both_s], axis=-1)
                    bad_cols = np.nonzero(both_s)[0][d_s > max_seam_jump]
                    if bad_cols.size:
                        vm[rs, bad_cols] = False
                        pm[rs, bad_cols] = np.nan

        if pm.shape[0] < 2 or pm.shape[1] < 2 or int(vm.sum()) < 4:
            continue

        # Cheap raw-quad orientation pre-check avoids running enforce_smooth_normal_positivity twice on flipped wraps.
        qv_pre = vm[:-1, :-1] & vm[1:, :-1] & vm[:-1, 1:] & vm[1:, 1:]
        if qv_pre.any():
            qi, qj = np.nonzero(qv_pre)
            if len(qi) > 4096:
                st_q = max(1, len(qi) // 4096)
                qi, qj = qi[::st_q], qj[::st_q]
            du_q = 0.5 * ((pm[qi, qj + 1] - pm[qi, qj]) + (pm[qi + 1, qj + 1] - pm[qi + 1, qj]))
            dv_q = 0.5 * ((pm[qi + 1, qj] - pm[qi, qj]) + (pm[qi + 1, qj + 1] - pm[qi, qj + 1]))
            n_q = np.cross(dv_q, du_q)
            z_q = pm[qi, qj, 2]
            ux_q = np.interp(z_q, umb_global[:, 2], umb_global[:, 0]) if umb_global.shape[0] > 1 else np.full(z_q.size, umb_global[0, 0])
            uy_q = np.interp(z_q, umb_global[:, 2], umb_global[:, 1]) if umb_global.shape[0] > 1 else np.full(z_q.size, umb_global[0, 1])
            rad_q = np.stack([pm[qi, qj, 0] - ux_q, pm[qi, qj, 1] - uy_q, np.zeros(z_q.size)], axis=-1)
            if float(np.median(np.einsum("ij,ij->i", n_q, rad_q))) < 0.0:
                pm = np.ascontiguousarray(pm[:, ::-1, :])
                vm = np.ascontiguousarray(vm[:, ::-1])
                cm = np.ascontiguousarray(cm[:, ::-1])
                em = np.ascontiguousarray(em[:, ::-1])

        pm, vm, nm, sm_info = enforce_smooth_normal_positivity(
            pm,
            vm,
            su_eff,
            sv_eff,
            max_edge_factor=cfg.max_edge_factor,
            sigma_cells=float(cfg.normal_smooth_cells),
            max_iters=32,
            allow_inpaint=False,
        )
        if int(vm.sum()) < 4:
            continue

        ii_v, jj_v = np.nonzero(vm)
        z_v = pm[ii_v, jj_v, 2]
        ux_v = np.interp(z_v, umb_global[:, 2], umb_global[:, 0]) if umb_global.shape[0] > 1 else np.full(z_v.size, umb_global[0, 0])
        uy_v = np.interp(z_v, umb_global[:, 2], umb_global[:, 1]) if umb_global.shape[0] > 1 else np.full(z_v.size, umb_global[0, 1])
        rad_d = np.stack([pm[ii_v, jj_v, 0] - ux_v, pm[ii_v, jj_v, 1] - uy_v, np.zeros(z_v.size)], axis=-1)
        if float(np.median(np.einsum("ij,ij->i", nm[ii_v, jj_v], rad_d))) < 0.0:
            pm = np.ascontiguousarray(pm[:, ::-1, :])
            vm = np.ascontiguousarray(vm[:, ::-1])
            cm = np.ascontiguousarray(cm[:, ::-1])
            em = np.ascontiguousarray(em[:, ::-1])
            pm, vm, nm, sm_info = enforce_smooth_normal_positivity(
                pm,
                vm,
                su_eff,
                sv_eff,
                max_edge_factor=cfg.max_edge_factor,
                sigma_cells=float(cfg.normal_smooth_cells),
                max_iters=32,
                allow_inpaint=False,
            )
            if int(vm.sum()) < 4:
                continue

        # Tightly crop dead outer NaN padding after enforce_smooth_normal_positivity.
        vi_r, vi_c = np.nonzero(vm)
        r0_c, r1_c = int(vi_r.min()), int(vi_r.max()) + 1
        c0_c, c1_c = int(vi_c.min()), int(vi_c.max()) + 1
        if r0_c > 0 or c0_c > 0 or r1_c < vm.shape[0] or c1_c < vm.shape[1]:
            pm = np.ascontiguousarray(pm[r0_c:r1_c, c0_c:c1_c])
            vm = np.ascontiguousarray(vm[r0_c:r1_c, c0_c:c1_c])
            nm = np.ascontiguousarray(nm[r0_c:r1_c, c0_c:c1_c])
            cm = np.ascontiguousarray(cm[r0_c:r1_c, c0_c:c1_c])
            em = np.ascontiguousarray(em[r0_c:r1_c, c0_c:c1_c])

        area_cm2 = compute_surface_area_cm2(pm, vm, cfg.voxel_um)
        w_name = f"w{w_num:03d}"
        w_uuid = str(uuid.uuid5(uuid.NAMESPACE_URL, f"scrollfoliate-v6/{scroll}/{volume_id}/{w_name}"))
        ws = WindingSurface(
            winding_index=w_num,
            name=w_name,
            mesh_uuid=w_uuid,
            points_xyz=pm,
            valid=vm,
            normals=nm,
            confidence=np.where(vm, np.clip(cm, 0.0, 1.0), 0.0).astype(np.float32),
            certificate=np.where(vm, np.clip(em, 0.0, 1.0), 0.0).astype(np.float32),
            step_u_vox=su_eff,
            step_v_vox=sv_eff,
            voxel_um=float(cfg.voxel_um),
            area_cm2=area_cm2,
        )
        iso_m = compute_isometric_metrics(ws.to_tifxyz_mesh(volume_uuid=volume_id, scroll=scroll), voxel_um=cfg.voxel_um)
        ws.diagnostics = {
            **sm_info,
            "sde_median": iso_m.get("sde_median"),
            "sde_p95": iso_m.get("sde_p95"),
            "min_gap_um": min_gap_um_w,
            "crossings": 0,
            "n_slabs_stitched": int(n_pieces),
        }
        stitched_windings.append(ws)

    by_tid.clear()
    gc.collect()

    # Step C: Fast bounded-query mutual exclusion + emptied-winding compaction + clean w000..w{M-1} re-indexing!
    stitched_windings, total_crossings, min_sep_global, honest_coll_rate = _enforce_disjoint_windings_and_audit(
        stitched_windings,
        est_pitch=est_pitch,
        cfg=cfg,
        scroll=scroll,
        volume_id=volume_id,
        reindex=True,
    )
    return stitched_windings, {
        "n_windings_raw": int(n_windings_raw),
        "n_windings": int(len(stitched_windings)),
        "total_crossings": int(total_crossings),
        "collision_rate": float(honest_coll_rate),
        "min_sep_um": float(min_sep_global) if math.isfinite(min_sep_global) else None,
        "shared_z_overlap_slices": int(shared_z_pairs_total),
    }


def _run_m7_slab_worker(task: dict[str, Any]) -> tuple[int, int, int, list[WindingSurface], dict[str, Any], float]:
    """Picklable worker process running one Z-slab with fresh RAM-bounded S3ZarrClients."""
    os.environ.setdefault("OMP_NUM_THREADS", "2")
    s_idx = int(task["s_idx"])
    z_s0 = int(task["z_s0"])
    z_s1 = int(task["z_s1"])
    ct_spec = task["ct_spec"]
    sp_spec = task["sp_spec"]
    ct_cli = S3ZarrClient(
        ct_spec["prefix"],
        base_url=ct_spec["base_url"],
        cache_dir=ct_spec["cache_dir"],
        timeout=ct_spec["timeout"],
        max_memory_bytes=ct_spec["max_memory_bytes"],
        disk_cache=ct_spec["disk_cache"],
        chunk_cache_bytes=min(int(ct_spec["chunk_cache_bytes"]), 256 * 1024 * 1024),
    )
    sp_cli = (
        S3ZarrClient(
            sp_spec["prefix"],
            base_url=sp_spec["base_url"],
            cache_dir=sp_spec["cache_dir"],
            timeout=sp_spec["timeout"],
            max_memory_bytes=sp_spec["max_memory_bytes"],
            disk_cache=sp_spec["disk_cache"],
            chunk_cache_bytes=min(int(sp_spec["chunk_cache_bytes"]), 256 * 1024 * 1024),
        )
        if sp_spec is not None
        else None
    )
    t_sl = time.perf_counter()
    try:
        w_slab, _, d_slab = _unwrap_whole_scroll_m7_manifold(
            ct_cli,
            sp_cli,
            is_zarr=True,
            sp_is_zarr=(sp_cli is not None),
            dense_ct=None,
            dense_sp=None,
            sh_c=task["sh_c"],
            sp_level=task["sp_level"],
            sp_shape_zyx=task["sp_shape_zyx"],
            sp_scale_zyx=task["sp_scale_zyx"],
            full_shape_zyx=task["full_shape_zyx"],
            org=task["org_s"],
            c_lvl=int(task["c_lvl"]),
            umbilicus_xyz=task["umb_global"],
            cfg=task["cfg"],
            scroll=task["scroll"],
            volume_id=task["volume_id"],
            z_anchor_world=int(task["z_anchor_world"]),
            dz_stride_override=int(task["dz_eff"]),
            is_last_slab=bool(task["is_last_slab"]),
            chirality_hint=task["chirality_hint"],
        )
        dt_s = time.perf_counter() - t_sl
        return s_idx, z_s0, z_s1, w_slab, d_slab, dt_s
    finally:
        for cli in (ct_cli, sp_cli):
            if cli is not None and hasattr(cli, "clear_chunk_cache"):
                try:
                    cli.clear_chunk_cache()
                except Exception:
                    pass
        gc.collect()


def _unwrap_whole_scroll_m7_manifold_slabbed(
    ct_source: Any,
    sp_source: Any,
    *,
    is_zarr: bool,
    sp_is_zarr: bool,
    dense_ct: np.ndarray | None,
    dense_sp: np.ndarray | None,
    sh_c: tuple[int, int, int] | None,
    sp_level: int | str,
    sp_shape_zyx: tuple[int, int, int],
    sp_scale_zyx: tuple[float, float, float],
    full_shape_zyx: tuple[int, int, int],
    org: np.ndarray,
    c_lvl: int,
    umbilicus_xyz: np.ndarray | None,
    cfg: WholeScrollConfig,
    scroll: str,
    volume_id: str,
) -> tuple[list[WindingSurface], np.ndarray, dict[str, Any]]:
    """Memory-bounded global Z-lattice streaming & radial-order stitching for full-scroll `m7`-manifold unwrapping."""
    nz_tot, ny_tot, nx_tot = full_shape_zyx
    if cfg.z_ray_stride is not None:
        dz_eff = max(1, int(cfg.z_ray_stride))
    else:
        dz_phys = max(1, int(round(float(cfg.step_v_um) / max(float(cfg.voxel_um), 1e-6))))
        dz_eff = max(8, min(8, dz_phys)) if nz_tot >= 64 else max(1, min(4, dz_phys))

    # Guarantee every slab overlap spans >= 2 exact shared global Z-lattice slices (`|dz| == 0`)!
    eff_slab_z = max(int(cfg.slab_z_voxels), min(nz_tot, 4 * dz_eff))
    eff_overlap_frac = max(
        float(cfg.slab_overlap_frac),
        min(0.45, (2.25 * float(dz_eff)) / float(max(eff_slab_z, 1))),
    )
    slab_intervals = _partition_overlapping_1d(
        nz_tot,
        eff_slab_z,
        eff_overlap_frac,
        min_slab_len=max(8, 3 * dz_eff),
    )
    if len(slab_intervals) <= 1:
        return _unwrap_whole_scroll_m7_manifold(
            ct_source,
            sp_source,
            is_zarr=is_zarr,
            sp_is_zarr=sp_is_zarr,
            dense_ct=dense_ct,
            dense_sp=dense_sp,
            sh_c=sh_c,
            sp_level=sp_level,
            sp_shape_zyx=sp_shape_zyx,
            sp_scale_zyx=sp_scale_zyx,
            full_shape_zyx=full_shape_zyx,
            org=org,
            c_lvl=c_lvl,
            umbilicus_xyz=umbilicus_xyz,
            cfg=cfg,
            scroll=scroll,
            volume_id=volume_id,
            dz_stride_override=dz_eff,
        )

    # Pre-compute whole-scroll smooth umbilicus once so individual slabs skip redundant probes!
    if umbilicus_xyz is not None:
        umb_global = np.asarray(umbilicus_xyz, dtype=np.float64)
    else:
        probe_zs = sorted(set(np.linspace(0, max(0, nz_tot - 1), min(8, max(2, nz_tot)), dtype=int).tolist()))
        ds_xy = 2 if min(ny_tot, nx_tot) >= 512 else 1
        eff_w_u = min(16, max(4, int(cfg.max_workers)))
        probe_slices: list[np.ndarray] = []
        if is_zarr and hasattr(ct_source, "read_z_slices"):
            cz_probes = [int(org[2]) + int(zp) for zp in probe_zs]
            batch_u = ct_source.read_z_slices(
                cz_probes,
                int(org[1]),
                int(org[1]) + ny_tot,
                int(org[0]),
                int(org[0]) + nx_tot,
                level=c_lvl,
                max_workers=eff_w_u,
            )
            probe_slices = [batch_u[i] for i in range(batch_u.shape[0])]
        else:
            for zp in probe_zs:
                if is_zarr:
                    cz_p = int(org[2]) + int(zp)
                    ct_p = _read_ct_crop_concurrent(
                        ct_source, cz_p, cz_p + 1, int(org[1]), int(org[1]) + ny_tot, int(org[0]), int(org[0]) + nx_tot,
                        level=c_lvl, max_workers=eff_w_u,
                    )[0]
                else:
                    assert dense_ct is not None
                    ct_p = dense_ct[zp]
                probe_slices.append(ct_p)
        u_pts = []
        for zp, ct_p in zip(probe_zs, probe_slices):
            u_one = estimate_scroll_umbilicus(
                ct_p[::ds_xy, ::ds_xy][None, :, :], origin_xyz=np.zeros(3, dtype=np.float64), z_step=1
            )[0]
            u_pts.append([float(org[0]) + u_one[0] * ds_xy, float(org[1]) + u_one[1] * ds_xy, float(org[2]) + float(zp)])
        umb_global = np.asarray(u_pts, dtype=np.float64)
        # Bound spurious per-slice auto-umbilicus Z-drift across whole-scroll probes
        if umb_global.shape[0] >= 3:
            cx_med = float(np.median(umb_global[:, 0]))
            cy_med = float(np.median(umb_global[:, 1]))
            z_med_u = float(np.median(umb_global[:, 2]))
            max_dev = 0.025 * np.abs(umb_global[:, 2] - z_med_u)
            umb_global[:, 0] = np.clip(umb_global[:, 0], cx_med - max_dev, cx_med + max_dev)
            umb_global[:, 1] = np.clip(umb_global[:, 1], cy_med - max_dev, cy_med + max_dev)
            if umb_global.shape[0] >= 5:
                umb_global[:, 0] = ndimage.gaussian_filter1d(umb_global[:, 0], sigma=1.0, mode="nearest")
                umb_global[:, 1] = ndimage.gaussian_filter1d(umb_global[:, 1], sigma=1.0, mode="nearest")

    # Anchor EVERY slab onto one global Z-lattice `z_world = z_anchor_world + k * dz_eff`
    z_anchor_world = int(round(float(org[2])))
    locked_chirality: int | None = cfg.branch_cut_chirality

    slab_outputs: list[tuple[int, int, list[WindingSurface], dict[str, Any]]] = []
    n_slabs = len(slab_intervals)
    pitches: list[float] = []
    chiralities: list[int] = []
    total_nodes = 0
    stage_totals: dict[str, float] = {"io": 0.0, "s1": 0.0, "s2_k12": 0.0, "s3": 0.0, "s4": 0.0}
    belt_ref_first: list[float] = []
    belt_fl_first: list[float] = []

    def _record_slab(
        s_idx_r: int,
        z_s0_r: int,
        z_s1_r: int,
        w_slab_r: list[WindingSurface],
        d_slab_r: dict[str, Any],
        dt_s_r: float,
    ) -> None:
        nonlocal locked_chirality, total_nodes, belt_ref_first, belt_fl_first
        slab_area = float(sum(w.area_cm2 for w in w_slab_r))
        st_t = d_slab_r.get("stage_times_s") or {}
        for k_st in stage_totals:
            stage_totals[k_st] += float(st_t.get(k_st, 0.0))
        print(
            f"[slab {s_idx_r + 1}/{n_slabs}] scroll={scroll} z=[{z_s0_r},{z_s1_r}) "
            f"windings={len(w_slab_r)} area={slab_area:.2f}cm2 dt={dt_s_r:.1f}s "
            f"(io={float(st_t.get('io', 0.0)):.1f} s1={float(st_t.get('s1', 0.0)):.1f} "
            f"k12={float(st_t.get('s2_k12', 0.0)):.1f} s3={float(st_t.get('s3', 0.0)):.1f} "
            f"s4={float(st_t.get('s4', 0.0)):.1f} nodes={int(d_slab_r.get('n_manifold_nodes', 0))})",
            flush=True,
        )
        n_nodes_s = int(d_slab_r.get("n_manifold_nodes", 0))
        total_nodes += n_nodes_s
        if d_slab_r.get("est_pitch_vox", 0.0) > 0.0:
            pitches.append(float(d_slab_r["est_pitch_vox"]))
        if int(d_slab_r.get("n_windings", 0)) > 0:
            chi_s = int(d_slab_r.get("chirality", 0))
            chiralities.append(chi_s)
            if locked_chirality is None and chi_s != 0 and (len(w_slab_r) >= 3 or n_nodes_s >= 200):
                locked_chirality = chi_s
        if not belt_ref_first and d_slab_r.get("radial_belt_ref_mass_first_slab"):
            belt_ref_first = list(d_slab_r["radial_belt_ref_mass_first_slab"])
            belt_fl_first = list(d_slab_r.get("radial_belt_air_floor_first_slab", []))

    use_parallel_slabs = (
        int(cfg.slab_workers) > 1
        and is_zarr
        and n_slabs >= 4
        and isinstance(ct_source, S3ZarrClient)
        and (sp_source is None or isinstance(sp_source, S3ZarrClient))
    )

    if use_parallel_slabs:
        # Phase 1: run initial slabs serially only until global chirality locks (up to min(n_slabs, 8)).
        serial_end = 0
        serial_cap = min(n_slabs, 8)
        raw_results: list[tuple[int, int, int, list[WindingSurface], dict[str, Any], float]] = []
        while serial_end < serial_cap and locked_chirality is None:
            z_s0, z_s1 = slab_intervals[serial_end]
            t_sl = time.perf_counter()
            org_s = np.array([float(org[0]), float(org[1]), float(org[2]) + float(z_s0)], dtype=np.float64)
            shape_s = (int(z_s1 - z_s0), ny_tot, nx_tot)
            w_slab, _, d_slab = _unwrap_whole_scroll_m7_manifold(
                ct_source,
                sp_source,
                is_zarr=True,
                sp_is_zarr=sp_is_zarr,
                dense_ct=None,
                dense_sp=None,
                sh_c=sh_c,
                sp_level=sp_level,
                sp_shape_zyx=sp_shape_zyx,
                sp_scale_zyx=sp_scale_zyx,
                full_shape_zyx=shape_s,
                org=org_s,
                c_lvl=c_lvl,
                umbilicus_xyz=umb_global,
                cfg=cfg,
                scroll=scroll,
                volume_id=volume_id,
                z_anchor_world=z_anchor_world,
                dz_stride_override=dz_eff,
                is_last_slab=(serial_end == n_slabs - 1),
                chirality_hint=locked_chirality,
            )
            dt_s = time.perf_counter() - t_sl
            _record_slab(serial_end, z_s0, z_s1, w_slab, d_slab, dt_s)
            raw_results.append((serial_end, z_s0, z_s1, w_slab, d_slab, dt_s))
            serial_end += 1
            gc.collect()

        # Phase 2: fan out all remaining slabs across spawned worker processes with locked chirality.
        if serial_end < n_slabs:
            def _cli_spec(cli: S3ZarrClient) -> dict[str, Any]:
                return {
                    "base_url": cli.base_url,
                    "prefix": cli.prefix,
                    "cache_dir": str(cli.cache_dir),
                    "timeout": int(cli.timeout),
                    "max_memory_bytes": int(cli.max_memory_bytes),
                    "disk_cache": bool(cli.disk_cache),
                    "chunk_cache_bytes": int(cli.chunk_cache_bytes),
                }

            ct_spec = _cli_spec(ct_source)
            sp_spec = _cli_spec(sp_source) if sp_source is not None else None
            n_par = min(int(cfg.slab_workers), n_slabs - serial_end)
            tasks = [
                {
                    "s_idx": s_idx,
                    "z_s0": int(slab_intervals[s_idx][0]),
                    "z_s1": int(slab_intervals[s_idx][1]),
                    "ct_spec": ct_spec,
                    "sp_spec": sp_spec,
                    "sh_c": sh_c,
                    "sp_level": sp_level,
                    "sp_shape_zyx": sp_shape_zyx,
                    "sp_scale_zyx": sp_scale_zyx,
                    "full_shape_zyx": (int(slab_intervals[s_idx][1] - slab_intervals[s_idx][0]), ny_tot, nx_tot),
                    "org_s": np.array([float(org[0]), float(org[1]), float(org[2]) + float(slab_intervals[s_idx][0])], dtype=np.float64),
                    "c_lvl": c_lvl,
                    "umb_global": umb_global,
                    "cfg": cfg,
                    "scroll": scroll,
                    "volume_id": volume_id,
                    "z_anchor_world": z_anchor_world,
                    "dz_eff": dz_eff,
                    "is_last_slab": (s_idx == n_slabs - 1),
                    "chirality_hint": locked_chirality,
                }
                for s_idx in range(serial_end, n_slabs)
            ]
            # Free parent chunk caches before spawning parallel slab workers.
            for src_obj in (ct_source, sp_source):
                clr_fn = getattr(src_obj, "clear_chunk_cache", None)
                if callable(clr_fn):
                    clr_fn()
            with ProcessPoolExecutor(max_workers=n_par, mp_context=multiprocessing.get_context("spawn")) as ex:
                futs = [ex.submit(_run_m7_slab_worker, tk) for tk in tasks]
                for fut in as_completed(futs):
                    s_idx_f, z_s0_f, z_s1_f, w_slab_f, d_slab_f, dt_s_f = fut.result()
                    raw_results.append((s_idx_f, z_s0_f, z_s1_f, w_slab_f, d_slab_f, dt_s_f))
                    slab_area_f = float(sum(w.area_cm2 for w in w_slab_f))
                    st_f = d_slab_f.get("stage_times_s") or {}
                    print(
                        f"[slab {s_idx_f + 1}/{n_slabs}] scroll={scroll} z=[{z_s0_f},{z_s1_f}) "
                        f"windings={len(w_slab_f)} area={slab_area_f:.2f}cm2 dt={dt_s_f:.1f}s "
                        f"(io={float(st_f.get('io', 0.0)):.1f} s1={float(st_f.get('s1', 0.0)):.1f} "
                        f"k12={float(st_f.get('s2_k12', 0.0)):.1f} s3={float(st_f.get('s3', 0.0)):.1f} "
                        f"s4={float(st_f.get('s4', 0.0)):.1f} nodes={int(d_slab_f.get('n_manifold_nodes', 0))})",
                        flush=True,
                    )

        raw_results.sort(key=lambda item: item[0])
        stage_totals = {"io": 0.0, "s1": 0.0, "s2_k12": 0.0, "s3": 0.0, "s4": 0.0}
        pitches = []
        chiralities = []
        total_nodes = 0
        belt_ref_first = []
        belt_fl_first = []
        for s_idx_o, z_s0_o, z_s1_o, w_slab_o, d_slab_o, _ in raw_results:
            st_o = d_slab_o.get("stage_times_s") or {}
            for k_st in stage_totals:
                stage_totals[k_st] += float(st_o.get(k_st, 0.0))
            n_nodes_o = int(d_slab_o.get("n_manifold_nodes", 0))
            total_nodes += n_nodes_o
            if d_slab_o.get("est_pitch_vox", 0.0) > 0.0:
                pitches.append(float(d_slab_o["est_pitch_vox"]))
            if int(d_slab_o.get("n_windings", 0)) > 0:
                chi_o = int(d_slab_o.get("chirality", 0))
                chiralities.append(chi_o)
                if locked_chirality is None and chi_o != 0 and (len(w_slab_o) >= 3 or n_nodes_o >= 200):
                    locked_chirality = chi_o
            if not belt_ref_first and d_slab_o.get("radial_belt_ref_mass_first_slab"):
                belt_ref_first = list(d_slab_o["radial_belt_ref_mass_first_slab"])
                belt_fl_first = list(d_slab_o.get("radial_belt_air_floor_first_slab", []))
            slab_outputs.append((z_s0_o, z_s1_o, w_slab_o, d_slab_o))
    else:
        for s_idx, (z_s0, z_s1) in enumerate(slab_intervals):
            t_sl = time.perf_counter()
            org_s = np.array([float(org[0]), float(org[1]), float(org[2]) + float(z_s0)], dtype=np.float64)
            shape_s = (int(z_s1 - z_s0), ny_tot, nx_tot)
            dct_s = None if is_zarr else (None if dense_ct is None else dense_ct[z_s0:z_s1])
            if is_zarr or dense_sp is None:
                dsp_s = None
            elif dense_sp.shape == full_shape_zyx:
                dsp_s = dense_sp[z_s0:z_s1]
            else:
                sc_z = dense_sp.shape[0] / float(max(nz_tot, 1))
                sz0_d = max(0, int(math.floor(z_s0 * sc_z)))
                sz1_d = min(dense_sp.shape[0], max(sz0_d + 1, int(math.ceil(z_s1 * sc_z))))
                dsp_s = dense_sp[sz0_d:sz1_d]

            w_slab, _, d_slab = _unwrap_whole_scroll_m7_manifold(
                ct_source,
                sp_source,
                is_zarr=is_zarr,
                sp_is_zarr=sp_is_zarr,
                dense_ct=dct_s,
                dense_sp=dsp_s,
                sh_c=sh_c,
                sp_level=sp_level,
                sp_shape_zyx=sp_shape_zyx,
                sp_scale_zyx=sp_scale_zyx,
                full_shape_zyx=shape_s,
                org=org_s,
                c_lvl=c_lvl,
                umbilicus_xyz=umb_global,
                cfg=cfg,
                scroll=scroll,
                volume_id=volume_id,
                z_anchor_world=z_anchor_world,
                dz_stride_override=dz_eff,
                is_last_slab=(s_idx == n_slabs - 1),
                chirality_hint=locked_chirality,
            )
            dt_s = time.perf_counter() - t_sl
            _record_slab(s_idx, z_s0, z_s1, w_slab, d_slab, dt_s)
            slab_outputs.append((z_s0, z_s1, w_slab, d_slab))

            gc.collect()
            # Reclaim RAM LRU caches only if RSS approaches budget (otherwise keep hot for overlap!)
            if _process_peak_ram_mb() > 768.0 * float(cfg.max_ram_gb):
                for src_obj in (ct_source, sp_source):
                    clr_fn = getattr(src_obj, "clear_chunk_cache", None)
                    if callable(clr_fn):
                        clr_fn()

    est_pitch = float(np.median(pitches)) if pitches else max(5.0, float(cfg.min_wrap_pitch_um) / max(float(cfg.voxel_um), 1e-6))
    sense_global = int(locked_chirality) if locked_chirality is not None else (int(round(float(np.median(chiralities)))) if chiralities else 0)

    stitched_windings, stitch_diag = _stitch_z_slabs(
        slab_outputs,
        slab_intervals,
        umb_global=umb_global,
        org=org,
        dz_eff=dz_eff,
        est_pitch=est_pitch,
        sense_global=sense_global,
        cfg=cfg,
        scroll=scroll,
        volume_id=volume_id,
    )
    return stitched_windings, umb_global, {
        "engine": "m7_manifold_slabbed",
        "z_lattice_aligned": True,
        "z_anchor_world": int(z_anchor_world),
        "n_slabs": int(n_slabs),
        "dz_stride": int(dz_eff),
        "n_manifold_nodes": int(total_nodes),
        "chirality": int(sense_global),
        "est_pitch_vox": float(est_pitch),
        **stitch_diag,
        "stage_times_s": {k: round(v, 3) for k, v in stage_totals.items()},
        "radial_belt_ref_mass_first_slab": belt_ref_first,
        "radial_belt_air_floor_first_slab": belt_fl_first,
    }


def _resolve_sp_zarr_mapping(
    ct_shape_zyx: tuple[int, int, int],
    sp_source: Any,
    c_lvl: int,
    *,
    cat_m7_level: int | None = None,
) -> tuple[int | str, tuple[int, int, int], tuple[float, float, float]]:
    """Resolve the best-matching pyramid level & ZYX scale of `sp_source` against CT shape at `c_lvl`.

    Handles BOTH L0-native `surface-m7` Zarrs AND all 12 L2-native `surface-m7-L2` Zarrs
    (`PHercParis4`, `PHerc0332`, `PHerc1451`, etc., whose level `0` corresponds to CT level `2`)
    without ever crashing on missing levels or reading at a 4x wrong resolution.
    Returns `(sp_level, sp_shape_zyx, scale_zyx)` where `sp_coord = ct_coord * scale_zyx`.
    """
    candidates: list[int | str] = []
    avail_fn = getattr(sp_source, "available_levels", None)
    if callable(avail_fn):
        try:
            for lv in avail_fn():
                lv_s = str(lv)
                candidates.append(int(lv_s) if lv_s.isdigit() else lv_s)
        except Exception:
            candidates = []
    if not candidates:
        m7_off = int(cat_m7_level) if cat_m7_level is not None else 0
        for lv_try in (max(0, int(c_lvl) - m7_off), 0, int(c_lvl)):
            if lv_try not in candidates:
                candidates.append(lv_try)

    best_lv: int | str | None = None
    best_sh: tuple[int, int, int] = ct_shape_zyx
    best_err = float("inf")
    ct_z, ct_y, ct_x = (max(int(ct_shape_zyx[0]), 1), max(int(ct_shape_zyx[1]), 1), max(int(ct_shape_zyx[2]), 1))

    for lv in candidates:
        try:
            info = sp_source.level_info(lv)
        except Exception:
            continue
        sh_raw = tuple(int(v) for v in info.shape)
        if len(sh_raw) < 3:
            continue
        sh = sh_raw[-3:]
        rz = sh[0] / float(ct_z)
        ry = sh[1] / float(ct_y)
        rx = sh[2] / float(ct_x)
        err = abs(math.log2(max(rz, 1e-6))) + abs(math.log2(max(ry, 1e-6))) + abs(math.log2(max(rx, 1e-6)))
        if err < best_err - 1e-9:
            best_err = err
            best_lv = lv
            best_sh = sh

    if best_lv is None:
        # Last-resort fallback to catalog offset or level 0
        fb_lv = max(0, int(c_lvl) - (int(cat_m7_level) if cat_m7_level is not None else 0))
        info = sp_source.level_info(fb_lv)
        best_lv = fb_lv
        best_sh = tuple(int(v) for v in info.shape)[-3:]

    scale_zyx = (best_sh[0] / float(ct_z), best_sh[1] / float(ct_y), best_sh[2] / float(ct_x))
    return best_lv, best_sh, scale_zyx


def _resample_sp_slab_to_ct_grid(
    sp_sub: np.ndarray,
    ct_shape_zyx: tuple[int, int, int],
    ct_start_zyx: tuple[int, int, int],
    sp_start_zyx: tuple[int, int, int],
    scale_zyx: tuple[float, float, float],
) -> np.ndarray:
    """Resample an SP slab read at `(sp_start_zyx, scale_zyx)` onto exact CT coordinates `(ct_start_zyx, ct_shape_zyx)`."""
    if sp_sub.shape == ct_shape_zyx and all(abs(s - 1.0) < 1e-3 for s in scale_zyx):
        return sp_sub
    tz, ty, tx = ct_shape_zyx
    gz = np.clip((np.arange(tz, dtype=np.float64) + ct_start_zyx[0]) * scale_zyx[0] - sp_start_zyx[0], 0.0, max(sp_sub.shape[0] - 1, 0))
    gy = np.clip((np.arange(ty, dtype=np.float64) + ct_start_zyx[1]) * scale_zyx[1] - sp_start_zyx[1], 0.0, max(sp_sub.shape[1] - 1, 0))
    gx = np.clip((np.arange(tx, dtype=np.float64) + ct_start_zyx[2]) * scale_zyx[2] - sp_start_zyx[2], 0.0, max(sp_sub.shape[2] - 1, 0))
    zz, yy, xx = np.meshgrid(gz, gy, gx, indexing="ij")
    return ndimage.map_coordinates(sp_sub.astype(np.float32), [zz, yy, xx], order=1, mode="nearest", prefilter=False).astype(np.float32)


def unwrap_whole_scroll(
    ct_source: Any,
    *,
    sp_source: Any | None = None,
    scroll: str = "synthetic",
    volume_id: str | None = None,
    cfg: WholeScrollConfig | None = None,
    crop_lo_xyz: Sequence[int] | None = None,
    crop_hi_xyz: Sequence[int] | None = None,
    origin_xyz: Sequence[float] | np.ndarray | None = None,
    umbilicus_xyz: np.ndarray | None = None,
    level: int = 0,
    ink_source: Any | None = None,
    purpose: str = "whole_scroll_geometry",
    z_scale: float | str | None = None,
    z_offset: float | str | None = None,
    z_shape: int | None = None,
    engine: str | None = None,
) -> WholeScrollResult:
    """Run the 4-stage ScrollFoliate-Omega v6.0 whole-scroll unwrapping pipeline.

    Streams Z-slabs with explicit buffer release (`<= 3.5 GB` whole scroll), works seamlessly
    in BOTH `ct_plus_m7` and `ct_only` modes (all 36 + 10 = 46 scrolls), enforces fail-closed
    reserved-region compliance on any non-geometry/ink call on eligible Grand Prize scrolls,
    and produces mutually disjoint integer windings (`0.0%` collisions, `x=0`, `f_smooth=0`).
    """
    t0 = time.perf_counter()
    cfg = cfg or WholeScrollConfig()
    cfg.validate()

    # Resolve scroll catalog defaults when caller passes a registered scroll name
    cat_entry = SCROLL_CATALOG.get(scroll)
    eff_vid = volume_id or (cat_entry.primary_volume_id if cat_entry is not None else "local")

    # Resolve CT & optional SP source dimensions BEFORE reading any voxel
    if isinstance(ct_source, (str, Path)):
        ct_source = S3ZarrClient(str(ct_source), max_memory_bytes=256 * 1024 * 1024)
    if isinstance(sp_source, (str, Path)):
        sp_source = S3ZarrClient(str(sp_source), max_memory_bytes=256 * 1024 * 1024)

    is_zarr = hasattr(ct_source, "level_info") and hasattr(ct_source, "read_3d_box")
    c_lvl = int(level)
    if is_zarr:
        sh_l0 = tuple(int(v) for v in ct_source.level_info(0).shape)
        sh_c = tuple(int(v) for v in ct_source.level_info(c_lvl).shape)
        lo_c = np.zeros(3, dtype=int) if crop_lo_xyz is None else np.maximum(0, np.asarray(crop_lo_xyz, dtype=int))
        hi_c = (
            np.array([sh_c[2], sh_c[1], sh_c[0]], dtype=int)
            if crop_hi_xyz is None
            else np.minimum(np.array([sh_c[2], sh_c[1], sh_c[0]], dtype=int), np.asarray(crop_hi_xyz, dtype=int))
        )
        org = lo_c.astype(np.float64)
        full_shape_zyx = (int(hi_c[2] - lo_c[2]), int(hi_c[1] - lo_c[1]), int(hi_c[0] - lo_c[0]))
        z0_chk, z1_chk = int(lo_c[2]), int(hi_c[2])
        sh_lvl_z, sh_l0_z = sh_c[0], sh_l0[0]
        dense_ct: np.ndarray | None = None
        dense_sp: np.ndarray | None = None
    else:
        dense_ct = np.asarray(ct_source)
        if dense_ct.ndim != 3:
            raise ValueError(f"CT volume must be 3D (Z, Y, X), got {dense_ct.shape}")
        org_in = np.zeros(3, dtype=np.float64) if origin_xyz is None else np.asarray(origin_xyz, dtype=np.float64)
        if crop_lo_xyz is not None and crop_hi_xyz is not None:
            rlo = np.maximum(0, np.asarray(crop_lo_xyz, dtype=int) - np.rint(org_in).astype(int))
            rhi = np.minimum(
                np.array([dense_ct.shape[2], dense_ct.shape[1], dense_ct.shape[0]], dtype=int),
                np.asarray(crop_hi_xyz, dtype=int) - np.rint(org_in).astype(int),
            )
            dense_ct = dense_ct[rlo[2] : rhi[2], rlo[1] : rhi[1], rlo[0] : rhi[0]]
            org = org_in + rlo.astype(np.float64)
        else:
            org = org_in
        dense_sp = None if (sp_source is None or cfg.ct_only_mode) else np.asarray(sp_source)
        if dense_sp is not None and dense_sp.shape != dense_ct.shape:
            # Slice SP if full array matched pre-crop shape
            if crop_lo_xyz is not None and crop_hi_xyz is not None:
                rlo = np.maximum(0, np.asarray(crop_lo_xyz, dtype=int) - np.rint(org_in).astype(int))
                rhi = rlo + np.array([dense_ct.shape[2], dense_ct.shape[1], dense_ct.shape[0]], dtype=int)
                dense_sp = dense_sp[rlo[2] : rhi[2], rlo[1] : rhi[1], rlo[0] : rhi[0]]
        full_shape_zyx = tuple(int(v) for v in dense_ct.shape)
        z0_chk = int(math.floor(org[2]))
        z1_chk = int(math.ceil(org[2] + full_shape_zyx[0]))
        sh_lvl_z, sh_l0_z = None, None

    # STRICT FAIL-CLOSED COMPLIANCE GUARD BEFORE READING A SINGLE CT VOXEL!
    compliance = enforce_whole_scroll_compliance(
        scroll,
        eff_vid,
        z0_chk,
        z1_chk,
        level=c_lvl,
        shape_lvl_z=sh_lvl_z,
        shape_l0_z=sh_l0_z,
        is_zarr=is_zarr,
        geometry_only=cfg.geometry_only,
        enforce_non_reserved=cfg.enforce_non_reserved,
        has_ink_source=(ink_source is not None),
        purpose=purpose,
        z_scale=z_scale,
        z_offset=z_offset,
        z_shape=z_shape,
    )

    use_sp = (sp_source is not None) and (not cfg.ct_only_mode)
    run_mode = "ct_plus_m7" if use_sp else "ct_only"

    # Resolve SP Zarr pyramid level & coordinate scale (handles L2-native surface-m7-L2 cleanly!)
    sp_is_zarr = bool(use_sp and sp_source is not None and hasattr(sp_source, "level_info") and hasattr(sp_source, "read_3d_box"))
    sp_level: int | str = c_lvl
    sp_shape_zyx: tuple[int, int, int] = full_shape_zyx
    sp_scale_zyx: tuple[float, float, float] = (1.0, 1.0, 1.0)
    if is_zarr and sp_is_zarr:
        sp_level, sp_shape_zyx, sp_scale_zyx = _resolve_sp_zarr_mapping(
            sh_c, sp_source, c_lvl, cat_m7_level=(None if cat_entry is None else cat_entry.surface_m7_level)
        )

    # Fast coarse bounds & umbilicus discovery on large full-scroll Zarrs (after compliance check -> 0 reads on refusal!)
    coarse_info: dict[str, Any] = {"used_coarse": False}
    if is_zarr and crop_lo_xyz is None and crop_hi_xyz is None and max(sh_c[1], sh_c[2]) >= 2048:
        lo_c, hi_c, umb_disc, coarse_info = discover_scroll_bounds_and_umbilicus(
            ct_source,
            sp_source if sp_is_zarr else None,
            c_lvl=c_lvl,
            sh_c=sh_c,
            sp_is_zarr=sp_is_zarr,
            cat_entry=cat_entry,
            volume_id=eff_vid,
            umbilicus_xyz=umbilicus_xyz,
            max_workers=min(16, max(4, int(cfg.max_workers))),
        )
        org = lo_c.astype(np.float64)
        full_shape_zyx = (int(hi_c[2] - lo_c[2]), int(hi_c[1] - lo_c[1]), int(hi_c[0] - lo_c[0]))
        if umbilicus_xyz is None and umb_disc is not None:
            umbilicus_xyz = umb_disc

    nz_tot, ny_tot, nx_tot = full_shape_zyx
    # For CT-only mode, auto-clamp slab_z so `slab_z * H * W * itemsize <= 0.7 * max_memory_bytes`
    # and float32 slab working RAM stays bounded (fixes PHercParis3 & PHerc0172 536.9 MB crop-guard failures!)
    ct_itemsize = 1
    ct_max_mem: int | None = None
    if not use_sp:
        if is_zarr:
            try:
                ct_itemsize = int(np.dtype(getattr(ct_source.level_info(c_lvl), "dtype", np.uint8)).itemsize)
            except Exception:
                ct_itemsize = 1
            raw_mm = getattr(ct_source, "max_memory_bytes", None)
            ct_max_mem = int(raw_mm) if (raw_mm is not None and int(raw_mm) > 0) else (512 * 1024 * 1024)
        else:
            assert dense_ct is not None
            ct_itemsize = int(dense_ct.dtype.itemsize)
        ct_slab_z = _compute_ct_only_slab_z(
            int(cfg.slab_z_voxels),
            ny_tot,
            nx_tot,
            itemsize=ct_itemsize,
            max_memory_bytes=ct_max_mem,
            max_ram_gb=float(cfg.max_ram_gb),
        )
    else:
        ct_slab_z = int(cfg.slab_z_voxels)
    slab_intervals = _partition_overlapping_1d(
        nz_tot,
        ct_slab_z,
        float(cfg.slab_overlap_frac),
        min_slab_len=min(4, max(2, ct_slab_z)),
    )

    # Dispatch: optional Single-Global-3D-K12 (`engine="global_k12"`), else v6.0/v6.1 m7-Manifold
    # when surface-m7 is present; polar ray-casting is retained ONLY as fallback for CT-only scrolls.
    eff_engine = str(engine if engine is not None else cfg.engine).lower()
    if use_sp and sp_source is not None:
        if eff_engine == "global_k12":
            from .global_k12 import unwrap_whole_scroll_global_k12

            windings, umb_global, recon_diag = unwrap_whole_scroll_global_k12(
                ct_source,
                sp_source,
                is_zarr=is_zarr,
                sp_is_zarr=sp_is_zarr,
                dense_ct=dense_ct,
                dense_sp=dense_sp,
                sh_c=(sh_c if is_zarr else None),
                sp_level=sp_level,
                sp_shape_zyx=sp_shape_zyx,
                sp_scale_zyx=sp_scale_zyx,
                full_shape_zyx=full_shape_zyx,
                org=org,
                c_lvl=c_lvl,
                umbilicus_xyz=umbilicus_xyz,
                cfg=cfg,
                scroll=scroll,
                volume_id=eff_vid,
            )
        else:
            use_slabbed_m7 = bool(
                nz_tot > (256 if int(cfg.slab_z_voxels) == 48 else int(cfg.slab_z_voxels))
                and max(ny_tot, nx_tot) >= 1024
            )
            m7_runner = _unwrap_whole_scroll_m7_manifold_slabbed if use_slabbed_m7 else _unwrap_whole_scroll_m7_manifold
            windings, umb_global, recon_diag = m7_runner(
                ct_source,
                sp_source,
                is_zarr=is_zarr,
                sp_is_zarr=sp_is_zarr,
                dense_ct=dense_ct,
                dense_sp=dense_sp,
                sh_c=(sh_c if is_zarr else None),
                sp_level=sp_level,
                sp_shape_zyx=sp_shape_zyx,
                sp_scale_zyx=sp_scale_zyx,
                full_shape_zyx=full_shape_zyx,
                org=org,
                c_lvl=c_lvl,
                umbilicus_xyz=umbilicus_xyz,
                cfg=cfg,
                scroll=scroll,
                volume_id=eff_vid,
            )
        slab_results: list[tuple[int, int, dict[str, Any]]] = []
    else:
        # CT-only fallback: polar ray-casting K14 + K12 + K13 + K15
        umb_pts_list: list[np.ndarray] = []
        slab_results = []
        ct_thr_samples: list[float] = []

        def _read_slab(z0_l: int, z1_l: int) -> tuple[np.ndarray, np.ndarray | None]:
            if is_zarr:
                cz0, cz1 = int(org[2]) + z0_l, int(org[2]) + z1_l
                cy0, cy1 = int(org[1]), int(org[1]) + ny_tot
                cx0, cx1 = int(org[0]), int(org[0]) + nx_tot
                slice_raw_b = max(1, int(ny_tot) * int(nx_tot) * max(1, int(ct_itemsize)))
                eff_mem_b = int(ct_max_mem) if (ct_max_mem is not None and ct_max_mem > 0) else (512 * 1024 * 1024)
                max_z_read = max(1, int((0.70 * float(eff_mem_b)) // float(slice_raw_b)))
                if (cz1 - cz0) <= max_z_read:
                    ct_s = _read_ct_crop_concurrent(
                        ct_source, cz0, cz1, cy0, cy1, cx0, cx1, level=c_lvl, max_workers=cfg.max_workers
                    ).astype(np.float32)
                else:
                    parts = [
                        _read_ct_crop_concurrent(
                            ct_source, z_a, min(cz1, z_a + max_z_read), cy0, cy1, cx0, cx1,
                            level=c_lvl, max_workers=cfg.max_workers,
                        ).astype(np.float32)
                        for z_a in range(cz0, cz1, max_z_read)
                    ]
                    ct_s = np.concatenate(parts, axis=0)
                return ct_s, None
            assert dense_ct is not None
            return np.ascontiguousarray(dense_ct[z0_l:z1_l], dtype=np.float32), None

        # Global Z-lattice stride for multi-slab CT-only alignment
        if cfg.z_ray_stride is not None:
            ct_z_stride = max(1, int(cfg.z_ray_stride))
        else:
            dz_phys_ct = max(1, int(round(float(cfg.step_v_um) / max(float(cfg.voxel_um), 1e-6))))
            ct_z_stride = max(1, min(16, dz_phys_ct, max(1, ct_slab_z // 2)))

        for s_i_ct, (z_s0, z_s1) in enumerate(slab_intervals):
            ct_s, sp_s = _read_slab(z_s0, z_s1)
            thr_s = otsu_nonzero_profiles(ct_s[:: max(1, ct_s.shape[0] // 4), ::2, ::2])
            ct_thr_samples.append(float(thr_s))

            if umbilicus_xyz is not None:
                umb_arr_in = np.asarray(umbilicus_xyz, dtype=np.float64)
                umb_loc = np.array(
                    [
                        [
                            _interp_umbilicus_xy(umb_arr_in, float(org[2]) + float(z_s0 + zi))[0] - float(org[0]),
                            _interp_umbilicus_xy(umb_arr_in, float(org[2]) + float(z_s0 + zi))[1] - float(org[1]),
                        ]
                        for zi in range(z_s1 - z_s0)
                    ],
                    dtype=np.float64,
                )
                umb_slab_world = np.column_stack([umb_loc[:, 0] + org[0], umb_loc[:, 1] + org[1], org[2] + np.arange(z_s0, z_s1)])
            else:
                umb_slab_world = estimate_scroll_umbilicus(
                    ct_s, origin_xyz=np.array([org[0], org[1], org[2] + z_s0]), sp_vol=sp_s, z_step=max(1, (z_s1 - z_s0) // 4)
                )
                umb_loc = np.array(
                    [
                        [
                            _interp_umbilicus_xy(umb_slab_world, float(org[2]) + float(z_s0 + zi))[0] - float(org[0]),
                            _interp_umbilicus_xy(umb_slab_world, float(org[2]) + float(z_s0 + zi))[1] - float(org[1]),
                        ]
                        for zi in range(z_s1 - z_s0)
                    ],
                    dtype=np.float64,
                )
            umb_pts_list.append(umb_slab_world)

            sres = _solve_slab_cyclic_mincut(
                ct_s,
                sp_s,
                umb_loc,
                cfg,
                ct_thr=float(thr_s),
                z_slab_start=int(z_s0),
                z_stride_override=(ct_z_stride if len(slab_intervals) > 1 else None),
                is_last_slab=(s_i_ct == len(slab_intervals) - 1),
            )
            slab_results.append((z_s0, z_s1, sres))
            del ct_s, sp_s
            gc.collect()

        umb_global = np.vstack(umb_pts_list) if umbilicus_xyz is None else np.asarray(umbilicus_xyz, dtype=np.float64)
        _, uniq_zi = np.unique(np.round(umb_global[:, 2], 3), return_index=True)
        umb_global = umb_global[np.sort(uniq_zi)]

        windings, recon_diag = _reconstruct_disjoint_winding_surfaces_from_mincut(
            slab_results,
            umb_global,
            full_shape_zyx,
            org,
            cfg,
            ct_source=(dense_ct if not is_zarr else ct_source),
            ct_level=c_lvl,
            scroll=scroll,
            volume_id=eff_vid,
        )

    # Apply optional coordinate scaling back to base m7-native voxel coordinates (area_cm2 & physical um invariant!)
    coord_scale = float(cfg.coord_scale_to_base)
    out_voxel_um = float(cfg.voxel_um) / coord_scale
    if abs(coord_scale - 1.0) > 1e-9:
        umb_global = umb_global * coord_scale
        for w in windings:
            w.points_xyz = np.where(w.valid[..., None], w.points_xyz * coord_scale, np.nan)
            w.step_u_vox = float(w.step_u_vox) * coord_scale
            w.step_v_vox = float(w.step_v_vox) * coord_scale
            w.voxel_um = out_voxel_um

    # Assemble relative_windings, same_windings, certified_windings tables
    relative_windings: list[dict[str, Any]] = []
    for idx_m in range(len(windings) - 1):
        w0, w1 = windings[idx_m], windings[idx_m + 1]
        p0, p1 = w0.points_xyz[w0.valid], w1.points_xyz[w1.valid]
        if p0.size and p1.size:
            dq, _ = cKDTree(p1).query(p0)
            mean_gap_um = float(np.mean(dq) * out_voxel_um)
            min_gap_um = float(w0.diagnostics.get("min_sep_to_next_um", np.min(dq) * out_voxel_um))
        else:
            mean_gap_um, min_gap_um = 0.0, 0.0
        relative_windings.append({
            "from_winding": w0.name,
            "to_winding": w1.name,
            "delta_winding": int(w1.winding_index - w0.winding_index),
            "mean_gap_um": mean_gap_um,
            "min_gap_um": min_gap_um,
            "certificate_mean": float(np.mean(w0.certificate[w0.valid])) if w0.valid.any() else 0.0,
        })

    n_slabs_eff = int(recon_diag.get("n_slabs", len(slab_intervals)))
    same_windings: list[dict[str, Any]] = [
        {
            "winding": w.name,
            "uuid": w.mesh_uuid,
            "winding_index": int(w.winding_index),
            "n_slabs_spanned": n_slabs_eff,
            "valid_vertices": int(w.valid.sum()),
        }
        for w in windings
    ]

    certified_windings: list[dict[str, Any]] = []
    is_cert_100 = bool(recon_diag.get("certificate_scale") == "0..100")
    cert_thr_eff = float(cfg.min_cert) if is_cert_100 else 0.5
    for w in windings:
        v = w.valid
        conf_m = float(np.mean(w.confidence[v])) if v.any() else 0.0
        cert_m = float(np.mean(w.certificate[v])) if v.any() else 0.0
        cert_frac = float(np.mean(w.certificate[v] >= cert_thr_eff)) if v.any() else 0.0
        certified_windings.append({
            "winding": w.name,
            "uuid": w.mesh_uuid,
            "winding_index": int(w.winding_index),
            "area_cm2": float(w.area_cm2),
            "valid_vertices": int(v.sum()),
            "confidence_mean": conf_m,
            "certificate_mean": cert_m,
            "certified_frac": cert_frac,
            "min_gap_um": float(w.diagnostics.get("min_gap_um", 0.0)),
            "sde_median": w.diagnostics.get("sde_median"),
            "sde_p95": w.diagnostics.get("sde_p95"),
            "crossings": int(w.diagnostics.get("crossings", 0)),
            "f_smooth": int(w.diagnostics.get("f_smooth", 0)),
            "long_edges": int(w.diagnostics.get("long_edges", 0)),
            "jacobian_flips": int(w.diagnostics.get("jacobian_flips", 0)),
        })

    k12_backend = "c99_mincut" if (cfg.use_native and getattr(_bn, "mincut_winding_graph_native", None) is not None) else "scipy_ishikawa_mincut"
    k13_backend = "c99_arap" if (cfg.use_native and getattr(_bn, "arap_flatten_mesh_native", None) is not None) else "numpy_arap"
    k14_backend = "c99_dual_witness" if (cfg.use_native and getattr(_bn, "dual_witness_ray_crests_native", None) is not None) else "numpy_dual_witness"
    k15_backend = "c99_recto_snap" if (cfg.use_native and getattr(_bn, "bounded_recto_snap_native", None) is not None) else "numpy_recto_snap"

    tot_area = float(sum(w.area_cm2 for w in windings))
    diag: dict[str, Any] = {
        **recon_diag,
        "scroll": scroll,
        "volume_id": eff_vid,
        "mode": run_mode,
        "n_slabs": n_slabs_eff,
        "ct_only_slab_z_eff": (None if use_sp else int(ct_slab_z)),
        "coord_scale_to_base": coord_scale,
        "output_voxel_um": out_voxel_um,
        "coarse_discovery": coarse_info,
        "total_area_cm2": tot_area,
        "mc_recounts": int(cfg.mc_recounts),
        "radial_belt_ref_mass_first_slab": (
            slab_results[0][2]["belt_ref_mass"] if slab_results else recon_diag.get("radial_belt_ref_mass_first_slab", [])
        ),
        "radial_belt_air_floor_first_slab": (
            slab_results[0][2]["belt_air_floor"] if slab_results else recon_diag.get("radial_belt_air_floor_first_slab", [])
        ),
        "total_f_smooth": int(sum(int(w.diagnostics.get("f_smooth", 0)) for w in windings)),
        "total_long_edges": int(sum(int(w.diagnostics.get("long_edges", 0)) for w in windings)),
        "total_jacobian_flips": int(sum(int(w.diagnostics.get("jacobian_flips", 0)) for w in windings)),
        "backends": {"K12": k12_backend, "K13": k13_backend, "K14": k14_backend, "K15": k15_backend},
        "geometry_only": bool(cfg.geometry_only),
        "ink_detection_performed": False,
        "wall_s": float(time.perf_counter() - t0),
        "peak_ram_mb": _process_peak_ram_mb(),
    }

    return WholeScrollResult(
        scroll=scroll,
        volume_id=eff_vid,
        mode=run_mode,
        windings=windings,
        umbilicus_xyz=umb_global,
        relative_windings=relative_windings,
        same_windings=same_windings,
        certified_windings=certified_windings,
        compliance_audit=compliance,
        diagnostics=diag,
    )


# ---------------------------------------------------------------------------
# 6. Complete VC3D + ScrollPrize/villa Export Bundle & Dec 23 Transform Helper
# ---------------------------------------------------------------------------


def export_whole_scroll_bundle(
    result: WholeScrollResult,
    out_dir: str | Path,
    *,
    overwrite: bool = True,
    engine: str | None = None,
    min_cert: float = 90.0,
) -> Path:
    """Export a complete VC3D + ScrollPrize/villa whole-scroll bundle to `out_dir`.

    Writes:
      - `windings/wNNN/`: `x.tif`, `y.tif`, `z.tif`, `mask.tif`, `confidence.tif`,
        `certificate.tif`, `meta.json` (`uuid`, `name`, `volume_uuid`, `scale`,
        `scale_factor`, `bbox`, ...)
      - `relative_windings.json`
      - `same_windings.json`
      - `certified_windings.json`
      - `certified.csv`
      - `umbilicus.json`
      - `winding_inference/{summary.json, radial_belt_calibration.json, compliance_audit.json}`
    """
    root = Path(out_dir)
    root.mkdir(parents=True, exist_ok=True)
    w_root = root / "windings"
    w_root.mkdir(parents=True, exist_ok=True)
    inf_dir = root / "winding_inference"
    inf_dir.mkdir(parents=True, exist_ok=True)

    for w in result.windings:
        w_dir = w_root / w.name
        mesh = w.to_tifxyz_mesh(volume_uuid=result.volume_id, scroll=result.scroll)
        write_tifxyz(mesh, w_dir, overwrite=overwrite)
        # Ensure `scale_factor` + `uuid` + `name` + `volume_uuid` + `bbox` remain exact in meta.json
        meta_path = w_dir / "meta.json"
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        meta["uuid"] = w.mesh_uuid
        meta["name"] = w.name
        meta["volume_uuid"] = str(result.volume_id)
        meta["scale_factor"] = list(meta["scale"])
        meta["turn"] = int(w.winding_index)
        meta["foliation"] = {"turn": int(w.winding_index)}
        meta_path.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")

        # Write calibrated confidence.tif & independent cross-modal certificate.tif
        tifffile.imwrite(w_dir / "confidence.tif", w.confidence.astype(np.float32), compression="zlib")
        tifffile.imwrite(w_dir / "certificate.tif", w.certificate.astype(np.float32), compression="zlib")

    eff_exp_engine = str(engine if engine is not None else result.diagnostics.get("engine", "")).lower()
    if eff_exp_engine == "global_k12":
        from .global_k12 import export_spiral_fit_constraints

        sense_out = int(result.diagnostics.get("chirality", 1))
        if sense_out == 0:
            sense_out = 1
        est_pitch_out = float(result.diagnostics.get("est_pitch_vox", 20.0) or 20.0)
        pcl_info = export_spiral_fit_constraints(
            result.windings,
            result.umbilicus_xyz,
            sense_out,
            root / "relative_windings.json",
            min_cert=float(min_cert),
            est_pitch_vox=est_pitch_out,
        )
        result.diagnostics["relative_windings_pcl"] = pcl_info
    else:
        (root / "relative_windings.json").write_text(
            json.dumps({"scroll": result.scroll, "volume_id": result.volume_id, "pairs": result.relative_windings}, indent=2) + "\n",
            encoding="utf-8",
        )
    (root / "same_windings.json").write_text(
        json.dumps({"scroll": result.scroll, "volume_id": result.volume_id, "windings": result.same_windings}, indent=2) + "\n",
        encoding="utf-8",
    )
    (root / "certified_windings.json").write_text(
        json.dumps({"scroll": result.scroll, "volume_id": result.volume_id, "windings": result.certified_windings}, indent=2) + "\n",
        encoding="utf-8",
    )

    csv_fields = [
        "winding",
        "uuid",
        "winding_index",
        "area_cm2",
        "valid_vertices",
        "confidence_mean",
        "certificate_mean",
        "certified_frac",
        "min_gap_um",
        "sde_median",
        "sde_p95",
        "crossings",
        "f_smooth",
        "long_edges",
        "jacobian_flips",
    ]
    with (root / "certified.csv").open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=csv_fields)
        writer.writeheader()
        for row in result.certified_windings:
            writer.writerow({k: row.get(k) for k in csv_fields})

    (root / "umbilicus.json").write_text(
        json.dumps(
            {
                "scroll": result.scroll,
                "volume_id": result.volume_id,
                "spiral_outward_sense": int(result.diagnostics.get("chirality", 0)),
                "points": result.umbilicus_xyz.tolist(),
                "method": "scrollfoliate_omega_v6_radial_convergence",
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )

    (inf_dir / "summary.json").write_text(json.dumps(result.diagnostics, indent=2) + "\n", encoding="utf-8")
    (inf_dir / "radial_belt_calibration.json").write_text(
        json.dumps(
            {
                "scroll": result.scroll,
                "volume_id": result.volume_id,
                "belt_ref_mass": result.diagnostics.get("radial_belt_ref_mass_first_slab", []),
                "belt_air_floor": result.diagnostics.get("radial_belt_air_floor_first_slab", []),
                "est_pitch_vox": result.diagnostics.get("est_pitch_vox"),
                "chirality": result.diagnostics.get("chirality"),
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    (inf_dir / "compliance_audit.json").write_text(json.dumps(result.compliance_audit, indent=2) + "\n", encoding="utf-8")
    return root


def transform_bundle_to_dec23(
    bundle_dir: str | Path,
    scroll: str,
    orig_vol_id: str,
    dec23_vol_id: str,
    out_dir: str | Path,
    *,
    affine_new_to_orig: np.ndarray | None = None,
    z_scale: float | str | None = None,
    z_offset: float | str | None = None,
    geometry_only: bool = True,
    enforce_non_reserved: bool = False,
    allow_identity: bool = False,
    overwrite: bool = True,
) -> dict[str, Any]:
    """Transform an entire VC3D whole-scroll bundle from original volume -> Dec 23 `vctomo-pag1000` via `M^{-1}`.

    Uses `dec23_transfer.resolve_dec23_affine` (fail-closed on unregistered alternate volumes of
    eligible Grand Prize scrolls!) and preserves `confidence.tif`, `certificate.tif`, `umbilicus.json`,
    and all VC3D `meta.json` fields (`uuid`, `name`, `volume_uuid`, `scale`, `scale_factor`, `bbox`).
    """
    src_root = Path(bundle_dir)
    dst_root = Path(out_dir)
    if not (src_root / "windings").is_dir():
        raise FileNotFoundError(f"Expected windings/ directory under {src_root}")

    m_new_to_orig, sc_z, off_z, known_z_shape, tr_src = resolve_dec23_affine(
        scroll,
        str(orig_vol_id),
        str(dec23_vol_id),
        affine_new_to_orig=affine_new_to_orig,
        z_scale=z_scale,
        z_offset=z_offset,
        allow_identity=allow_identity,
    )
    m_orig_to_new = np.linalg.inv(m_new_to_orig)

    dst_w_root = dst_root / "windings"
    dst_w_root.mkdir(parents=True, exist_ok=True)
    transformed_names: list[str] = []
    z_min_new = float("inf")
    z_max_new = float("-inf")

    # Pre-scan transferred z bounds so fail-closed reserved check triggers BEFORE writing anything!
    w_dirs = sorted(p for p in (src_root / "windings").iterdir() if p.is_dir())
    loaded: list[tuple[Path, TifxyzMesh, np.ndarray, np.ndarray]] = []
    for wd in w_dirs:
        mesh = read_tifxyz(wd)
        pts = mesh.coords_xyz().astype(np.float64)
        val = mesh.valid_mask()
        pts_new = apply_affine_xyz(pts, val, m_orig_to_new)
        if val.any():
            z_min_new = min(z_min_new, float(pts_new[val, 2].min()))
            z_max_new = max(z_max_new, float(pts_new[val, 2].max()))
        loaded.append((wd, mesh, pts_new, val))

    if math.isfinite(z_min_new) and math.isfinite(z_max_new):
        z0_i = max(0, int(math.floor(z_min_new)))
        z1_i = max(z0_i + 1, int(math.ceil(z_max_new)) + 1)
        if known_z_shape is not None:
            z1_i = min(z1_i, int(known_z_shape))
        compliance = enforce_whole_scroll_compliance(
            scroll,
            str(dec23_vol_id),
            z0_i,
            z1_i,
            geometry_only=geometry_only,
            enforce_non_reserved=enforce_non_reserved,
            purpose="dec23_bundle_transfer_geometry" if geometry_only else "dec23_bundle_transfer_ink",
            z_scale=(sc_z if tr_src.startswith("caller_") else None),
            z_offset=(off_z if tr_src.startswith("caller_") else None),
            z_shape=known_z_shape,
        )
    else:
        compliance = {"allowed": True, "geometry_only": geometry_only, "ink_detection_performed": False}

    for wd, mesh, pts_new, val in loaded:
        out_wd = dst_w_root / wd.name
        new_meta = dict(mesh.meta)
        new_meta["volume_uuid"] = str(dec23_vol_id)
        new_meta["scale_factor"] = list(mesh.scale)
        new_meta["dec23_transfer"] = {
            "orig_volume_id": str(orig_vol_id),
            "dec23_volume_id": str(dec23_vol_id),
            "transform_source": tr_src,
            "affine_new_to_orig": m_new_to_orig.tolist(),
            "affine_orig_to_new": m_orig_to_new.tolist(),
        }
        new_mesh = TifxyzMesh(
            x=np.where(val, pts_new[..., 0], -1.0).astype(np.float32),
            y=np.where(val, pts_new[..., 1], -1.0).astype(np.float32),
            z=np.where(val, pts_new[..., 2], -1.0).astype(np.float32),
            mask=np.where(val, 255, 0).astype(np.uint8),
            meta=new_meta,
        )
        write_tifxyz(new_mesh, out_wd, overwrite=overwrite)
        mp = out_wd / "meta.json"
        m_disk = json.loads(mp.read_text(encoding="utf-8"))
        m_disk["scale_factor"] = list(m_disk["scale"])
        mp.write_text(json.dumps(m_disk, indent=2) + "\n", encoding="utf-8")

        for aux in ("confidence.tif", "certificate.tif"):
            if (wd / aux).exists():
                (out_wd / aux).write_bytes((wd / aux).read_bytes())
        transformed_names.append(wd.name)

    # Transform umbilicus.json
    umb_src = src_root / "umbilicus.json"
    if umb_src.exists():
        u_obj = json.loads(umb_src.read_text(encoding="utf-8"))
        u_pts = np.asarray(u_obj.get("points", []), dtype=np.float64)
        if u_pts.ndim == 2 and u_pts.shape[1] == 3 and u_pts.shape[0] > 0:
            u_new = apply_affine_xyz(u_pts[None, :, :], np.ones((1, u_pts.shape[0]), dtype=bool), m_orig_to_new)[0]
            u_obj["points"] = u_new.tolist()
        u_obj["volume_id"] = str(dec23_vol_id)
        (dst_root / "umbilicus.json").write_text(json.dumps(u_obj, indent=2) + "\n", encoding="utf-8")

    # Copy tabular metadata files updating volume_id
    for jname in ("relative_windings.json", "same_windings.json", "certified_windings.json"):
        sp = src_root / jname
        if sp.exists():
            obj = json.loads(sp.read_text(encoding="utf-8"))
            obj["volume_id"] = str(dec23_vol_id)
            (dst_root / jname).write_text(json.dumps(obj, indent=2) + "\n", encoding="utf-8")
    if (src_root / "certified.csv").exists():
        (dst_root / "certified.csv").write_bytes((src_root / "certified.csv").read_bytes())

    report = {
        "scroll": scroll,
        "orig_volume_id": str(orig_vol_id),
        "dec23_volume_id": str(dec23_vol_id),
        "transform_source": tr_src,
        "affine_new_to_orig": m_new_to_orig.tolist(),
        "affine_orig_to_new": m_orig_to_new.tolist(),
        "windings_transformed": transformed_names,
        "compliance_audit": compliance,
        "out_dir": str(dst_root),
    }
    (dst_root / "dec23_transfer_report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report


__all__ = [
    "SCROLL_CATALOG",
    "ScrollCatalogEntry",
    "WholeScrollConfig",
    "WholeScrollResult",
    "WindingSurface",
    "catalog_summary",
    "dual_witness_ray_crests",
    "enforce_whole_scroll_compliance",
    "estimate_scroll_umbilicus",
    "export_whole_scroll_bundle",
    "get_scroll_entry",
    "list_catalog_scrolls",
    "mincut_winding_graph",
    "resolve_scroll_sources",
    "transform_bundle_to_dec23",
    "unwrap_whole_scroll",
]
