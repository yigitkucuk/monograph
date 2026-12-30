"""Self-contained GCP Spot VM Fleet Orchestrator & Worker for ScrollFoliate-Atlas-v6.

Generates and executes (ONLY when explicitly approved — NEVER runs ``gcloud`` in
``--dry-run`` mode!) a cost-capped ``us-east1`` Spot VM fleet processing ALL 36
``volumes + surface-m7`` scrolls + 10 CT-only scrolls directly from
``s3://vesuvius-challenge-open-data/`` into HuggingFace-ready
``ScrollFoliate-Atlas-v6/`` archives in GCS.

Key properties:
- **Zero-egress low-latency S3 reads:** ``us-east1`` GCP Spot VMs pull directly from
  ``vesuvius-challenge-open-data`` (AWS ``us-east-1``).
- **Hard budget & runtime watchdog:** Strictly ``<= $45.00`` total budget ceiling across
  8-12 Spot VMs (``n2d-standard-8`` / ``n2-standard-8`` / ``c3-standard-8``), with
  per-VM wall-clock cap + background watchdog + automatic ``sudo poweroff`` on finish
  or budget exhaustion.
- **Resumable & atomic:** Checks ``<gcs_bucket>/ScrollFoliate-Atlas-v6/<scroll>/.complete.json``
  before starting each scroll, writes ``<scroll>-windings.tar.xz`` + ``SHA256SUMS`` +
  ``stats.json`` + VC3D meta bundle.
- **Strict Grand Prize compliance:** ``geometry_only=True`` is hardcoded for EVERY
  scroll in the fleet (ZERO ink detection performed on any eligible scroll!).

Usage:
    # Dry-run plan (does NOT invoke gcloud or network):
    /Users/yigitkucuk/Documents/marrow/.vesuvius-cache/venv/bin/python \
        benchmarks/gcp_fleet_runner.py --dry-run --num-vms 10 --budget-usd 45

    # Emit exact startup script without launching VMs:
    /Users/yigitkucuk/Documents/marrow/.vesuvius-cache/venv/bin/python \
        benchmarks/gcp_fleet_runner.py --emit-startup-script --project MY_PROJECT --bucket gs://MY_BUCKET

    # On-VM worker mode (invoked by startup script):
    python3 gcp_fleet_runner.py --worker --scrolls PHerc0125,PHerc0191 --bucket gs://MY_BUCKET
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shlex
import subprocess
import sys
import tarfile
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

S3_BASE_URL = "https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com"
HF_ATLAS_LAYOUT = "atlas-v6"
MAX_ALLOWED_BUDGET_USD = 45.0
DEFAULT_GCP_PROJECT = "vesuvius-atlas-2026"
DEFAULT_GCS_BUCKET = "gs://vesuvius-atlas-2026-scrolls"
DEFAULT_GCP_ZONES = ("us-east1-b", "us-east1-c", "us-east1-d")
DEFAULT_NUM_VMS = 1
DEFAULT_MACHINE_TYPE = "n2-standard-32"
DEFAULT_WORKERS_PER_VM = 24
DEFAULT_BOOT_DISK_GB = 300
DEFAULT_MAX_RAM_GB = 4.8
DEFAULT_MAX_VM_HOURS = 14.0
DEFAULT_SLAB_Z_VOXELS = 192
DEFAULT_CT_ONLY_SLAB_Z_VOXELS = 96
DEFAULT_SLAB_OVERLAP_FRAC = 0.15
DEFAULT_Z_RAY_STRIDE = 24
DEFAULT_MC_RECOUNTS = 3
DEFAULT_ARAP_ITERS = 8
DEFAULT_CHUNK_CACHE_BYTES = 192 * 1024 * 1024
DEFAULT_MAX_WORKERS = 6
DEFAULT_RUN_LEVEL_OFFSET = 1
DEFAULT_COORD_SCALE_TO_BASE = 2.0


def _parse_z_range_json(raw: str) -> dict[str, tuple[int, int]]:
    """Parse optional `--z-range-json` mapping `scroll_id -> [z0, z1]` (in run_level voxel coords)."""
    s = (raw or "").strip()
    if not s:
        return {}
    p = Path(s)
    if p.is_file():
        data = json.loads(p.read_text(encoding="utf-8"))
    else:
        data = json.loads(s)
    if not isinstance(data, dict):
        raise ValueError(f"--z-range-json must decode to a JSON object mapping scroll -> [z0, z1], got {type(data).__name__}")
    out: dict[str, tuple[int, int]] = {}
    for sid, bounds in data.items():
        if not isinstance(bounds, (list, tuple)) or len(bounds) != 2:
            raise ValueError(f"--z-range-json[{sid!r}] must be a 2-element [z0, z1] list, got {bounds!r}")
        z0, z1 = int(bounds[0]), int(bounds[1])
        if z1 <= z0:
            raise ValueError(f"--z-range-json[{sid!r}] requires z1 > z0, got [{z0}, {z1}]")
        out[str(sid)] = (z0, z1)
    return out


def _render_worker_extra_flags(
    *,
    layout: str,
    run_level_offset: int,
    z_ray_stride: int,
    slab_z_voxels: int,
    slab_overlap_frac: float,
    z_range_json: str,
) -> str:
    """Format extra CLI flags for worker invocations inside startup/resume scripts."""
    parts = [
        f"  --layout {shlex.quote(layout.strip('/') or HF_ATLAS_LAYOUT)} \\",
        f"  --run-level-offset {int(run_level_offset)} \\",
        f"  --z-ray-stride {int(z_ray_stride)} \\",
        f"  --slab-z-voxels {int(slab_z_voxels)} \\",
        f"  --slab-overlap-frac {float(slab_overlap_frac)} \\",
    ]
    if (z_range_json or "").strip():
        parts.append(f"  --z-range-json {shlex.quote(z_range_json.strip())} \\")
    return "\n".join(parts)

# Verified live quotas for project vesuvius-atlas-2026 (#370, #377)
LIVE_US_EAST1_QUOTAS: dict[str, int] = {
    "CPUS_ALL_REGIONS": 32,
    "N2_CPUS": 200,
    "C2D_CPUS": 100,
    "IN_USE_ADDRESSES": 8,
    "INSTANCES": 24,
    "DISKS_TOTAL_GB": 4096,
    "PREEMPTIBLE_CPUS": 0,
}

# Conservative us-east1 hourly rates (USD/hr) for Spot and Standard fallback
MACHINE_SPECS: dict[str, dict[str, Any]] = {
    "n2-standard-32": {"vcpus": 32, "ram_gb": 128, "quota_family": "N2_CPUS", "spot_usd_hr": 0.48, "standard_usd_hr": 1.55},
    "n2d-standard-32": {"vcpus": 32, "ram_gb": 128, "quota_family": "C2D_CPUS", "spot_usd_hr": 0.44, "standard_usd_hr": 1.35},
    "n2-standard-16": {"vcpus": 16, "ram_gb": 64, "quota_family": "N2_CPUS", "spot_usd_hr": 0.24, "standard_usd_hr": 0.78},
    "n2d-standard-8": {"vcpus": 8, "ram_gb": 32, "quota_family": "C2D_CPUS", "spot_usd_hr": 0.125, "standard_usd_hr": 0.35},
    "n2-standard-8": {"vcpus": 8, "ram_gb": 32, "quota_family": "N2_CPUS", "spot_usd_hr": 0.135, "standard_usd_hr": 0.39},
    "c3-standard-8": {"vcpus": 8, "ram_gb": 32, "quota_family": "N2_CPUS", "spot_usd_hr": 0.165, "standard_usd_hr": 0.42},
}
SPOT_HOURLY_USD: dict[str, float] = {k: float(v["spot_usd_hr"]) for k, v in MACHINE_SPECS.items()}
GCS_STORAGE_BUFFER_USD = 2.00


@dataclass(frozen=True)
class ScrollManifestEntry:
    scroll: str
    sample_type: str  # "scroll" or "fragment"
    volume_id: str
    voxel_um: float
    has_m7: bool
    has_las: bool
    grand_prize: bool
    in_sheetwalk: bool
    priority: int  # 0=GP, 1=non-sheetwalk m7, 2=other m7, 3=CT-only
    ct_zarr: str
    m7_zarr: str | None
    est_minutes: int
    est_area_m2: float
    geometry_only: bool = True


# Exact 46-entry catalog derived verbatim from shared/metadata.min.json:
#   36 volumes + surface-m7 (13 Grand Prize + 15 non-sheetwalk + 8 other sheetwalk-covered)
#   10 CT-only (no surface-m7)
SCROLL_MANIFEST: tuple[ScrollManifestEntry, ...] = (
    # --- Wave 0 (Priority 0): All 13 Grand Prize 2027 scrolls (GEOMETRY ONLY) ---
    ScrollManifestEntry("PHerc0125", "scroll", "20250821151825", 9.362, True, True, True, True, 0, "PHerc0125/volumes/20250821151825-9.362um-1.2m-113keV-masked-fast-q1-c64-v0.3.2.vcd3d.zarr/", "PHerc0125/representations/predictions/surfaces/20250821151825-surface-20260413222639-surface-m7-L0-th0.2-fast-q1-c64-v0.3.2.vcd3d.zarr/", 95, 1.35),
    ScrollManifestEntry("PHerc0191", "scroll", "20250821151635", 9.362, True, True, True, True, 0, "PHerc0191/volumes/20250821151635-9.362um-1.2m-113keV-masked-fast-q1-c64-v0.3.2.vcd3d.zarr/", "PHerc0191/representations/predictions/surfaces/20250821151635-surface-20260413222639-surface-m7-L0-th0.2-fast-q1-c64-v0.3.2.vcd3d.zarr/", 90, 1.25),
    ScrollManifestEntry("PHerc0211", "scroll", "20250821151803", 9.362, True, True, True, True, 0, "PHerc0211/volumes/20250821151803-9.362um-1.2m-113keV-masked-fast-q1-c64-v0.3.2.vcd3d.zarr/", "PHerc0211/representations/predictions/surfaces/20250821151803-surface-20260413222639-surface-m7-L0-th0.2-fast-q1-c64-v0.3.2.vcd3d.zarr/", 90, 1.25),
    ScrollManifestEntry("PHerc0257", "scroll", "20250821151750", 9.362, True, True, True, True, 0, "PHerc0257/volumes/20250821151750-9.362um-1.2m-113keV-masked-fast-q1-c64-v0.3.2.vcd3d.zarr/", "PHerc0257/representations/predictions/surfaces/20250821151750-surface-20260413222639-surface-m7-L0-th0.2-fast-q1-c64-v0.3.2.vcd3d.zarr/", 85, 1.15),
    ScrollManifestEntry("PHerc0268", "scroll", "20251110183117", 8.640, True, True, True, True, 0, "PHerc0268/volumes/20251110183117-8.640um-1.2m-116keV-masked-fast-q1-c64-v0.3.2.vcd3d.zarr/", "PHerc0268/representations/predictions/surfaces/20251110183117-surface-20260413222639-surface-m7-L0-th0.2-fast-q1-c64-v0.3.2.vcd3d.zarr/", 110, 1.60),
    ScrollManifestEntry("PHerc0358", "scroll", "20250821151737", 9.362, True, True, True, True, 0, "PHerc0358/volumes/20250821151737-9.362um-1.2m-113keV-masked-fast-q1-c64-v0.3.2.vcd3d.zarr/", "PHerc0358/representations/predictions/surfaces/20250821151737-surface-20260413222639-surface-m7-L0-th0.2-fast-q1-c64-v0.3.2.vcd3d.zarr/", 85, 1.10),
    ScrollManifestEntry("PHerc0800", "scroll", "20250521135224", 8.640, True, True, True, True, 0, "PHerc0800/volumes/20250521135224-8.640um-1.2m-116keV-masked-fast-q1-c64-v0.3.2.vcd3d.zarr/", "PHerc0800/representations/predictions/surfaces/20250521135224-surface-20260413222639-surface-m7-L0-th0.2-fast-q1-c64-v0.3.2.vcd3d.zarr/", 120, 2.00),
    ScrollManifestEntry("PHerc0813", "scroll", "20250821151723", 9.362, True, True, True, True, 0, "PHerc0813/volumes/20250821151723-9.362um-1.2m-113keV-masked-fast-q1-c64-v0.3.2.vcd3d.zarr/", "PHerc0813/representations/predictions/surfaces/20250821151723-surface-20260413222639-surface-m7-L0-th0.2-fast-q1-c64-v0.3.2.vcd3d.zarr/", 90, 1.25),
    ScrollManifestEntry("PHerc0826", "scroll", "20250821151701", 9.362, True, True, True, True, 0, "PHerc0826/volumes/20250821151701-9.362um-1.2m-113keV-masked-fast-q1-c64-v0.3.2.vcd3d.zarr/", "PHerc0826/representations/predictions/surfaces/20250821151701-surface-20260413222639-surface-m7-L0-th0.2-fast-q1-c64-v0.3.2.vcd3d.zarr/", 80, 0.90),
    ScrollManifestEntry("PHerc1203", "scroll", "20250820131727", 9.362, True, True, True, True, 0, "PHerc1203/volumes/20250820131727-9.362um-1.2m-113keV-masked-fast-q1-c64-v0.3.2.vcd3d.zarr/", "PHerc1203/representations/predictions/surfaces/20250820131727-surface-20260413222639-surface-m7-L0-th0.2-fast-q1-c64-v0.3.2.vcd3d.zarr/", 90, 1.20),
    ScrollManifestEntry("PHerc1218", "scroll", "20250521120456", 8.640, True, True, True, True, 0, "PHerc1218/volumes/20250521120456-8.640um-1.2m-116keV-masked-fast-q1-c64-v0.3.2.vcd3d.zarr/", "PHerc1218/representations/predictions/surfaces/20250521120456-surface-20260413222639-surface-m7-L0-th0.2-fast-q1-c64-v0.3.2.vcd3d.zarr/", 95, 1.25),
    ScrollManifestEntry("PHerc1447", "scroll", "20250521151220", 8.640, True, True, True, True, 0, "PHerc1447/volumes/20250521151220-8.640um-1.2m-116keV-masked-fast-q1-c64-v0.3.2.vcd3d.zarr/", "PHerc1447/representations/predictions/surfaces/20250521151220-surface-20260413222639-surface-m7-L0-th0.2-fast-q1-c64-v0.3.2.vcd3d.zarr/", 115, 1.75),
    ScrollManifestEntry("PHerc1545", "scroll", "20250821151648", 9.362, True, True, True, True, 0, "PHerc1545/volumes/20250821151648-9.362um-1.2m-113keV-masked-fast-q1-c64-v0.3.2.vcd3d.zarr/", "PHerc1545/representations/predictions/surfaces/20250821151648-surface-20260413222639-surface-m7-L0-th0.2-fast-q1-c64-v0.3.2.vcd3d.zarr/", 90, 1.15),
    # --- Wave 1 (Priority 1): 15 non-sheetwalk m7 scrolls (incl. 0483A, 0490A, 0490B!) ---
    ScrollManifestEntry("PHerc0483A", "scroll", "20250521140913", 8.640, True, False, False, False, 1, "PHerc0483A/volumes/20250521140913-8.640um-1.2m-116keV-masked-fast-q1-c64-v0.3.2.vcd3d.zarr/", "PHerc0483A/representations/predictions/surfaces/20250521140913-surface-20260413222639-surface-m7-L0-th0.2-fast-q1-c64-v0.3.2.vcd3d.zarr/", 85, 1.05),
    ScrollManifestEntry("PHerc0483B", "scroll", "20251124083638", 8.640, True, False, False, False, 1, "PHerc0483B/volumes/20251124083638-8.640um-1.2m-116keV-masked-fast-q1-c64-v0.3.2.vcd3d.zarr/", "PHerc0483B/representations/predictions/surfaces/20251124083638-surface-20260413222639-surface-m7-L0-th0.2-fast-q1-c64-v0.3.2.vcd3d.zarr/", 75, 0.90),
    ScrollManifestEntry("PHerc0490A", "scroll", "20250521151210", 8.640, True, False, False, False, 1, "PHerc0490A/volumes/20250521151210-8.640um-1.2m-116keV-masked-fast-q1-c64-v0.3.2.vcd3d.zarr/", "PHerc0490A/representations/predictions/surfaces/20250521151210-surface-20260413222639-surface-m7-L0-th0.2-fast-q1-c64-v0.3.2.vcd3d.zarr/", 75, 0.85),
    ScrollManifestEntry("PHerc0490B", "scroll", "20250521151215", 8.640, True, False, False, False, 1, "PHerc0490B/volumes/20250521151215-8.640um-1.2m-116keV-masked-fast-q1-c64-v0.3.2.vcd3d.zarr/", "PHerc0490B/representations/predictions/surfaces/20250521151215-surface-20260413222639-surface-m7-L0-th0.2-fast-q1-c64-v0.3.2.vcd3d.zarr/", 70, 0.70),
    ScrollManifestEntry("PHerc0175A", "scroll", "20250521115057", 8.640, True, False, False, False, 1, "PHerc0175A/volumes/20250521115057-8.640um-1.2m-116keV-masked-fast-q1-c64-v0.3.2.vcd3d.zarr/", "PHerc0175A/representations/predictions/surfaces/20250521115057-surface-20260413222639-surface-m7-L0-th0.2-fast-q1-c64-v0.3.2.vcd3d.zarr/", 95, 1.35),
    ScrollManifestEntry("PHerc0175B", "scroll", "20250521125822", 8.640, True, False, False, False, 1, "PHerc0175B/volumes/20250521125822-8.640um-1.2m-116keV-masked-fast-q1-c64-v0.3.2.vcd3d.zarr/", "PHerc0175B/representations/predictions/surfaces/20250521125822-surface-20260413222639-surface-m7-L0-th0.2-fast-q1-c64-v0.3.2.vcd3d.zarr/", 80, 1.00),
    ScrollManifestEntry("PHerc0306B", "scroll", "20250521133212", 8.640, True, False, False, False, 1, "PHerc0306B/volumes/20250521133212-8.640um-1.2m-116keV-masked-fast-q1-c64-v0.3.2.vcd3d.zarr/", "PHerc0306B/representations/predictions/surfaces/20250521133212-surface-20260413222639-surface-m7-L0-th0.2-fast-q1-c64-v0.3.2.vcd3d.zarr/", 90, 1.20),
    ScrollManifestEntry("PHerc0846A", "scroll", "20250728152254", 9.362, True, False, False, False, 1, "PHerc0846A/volumes/20250728152254-9.362um-1.2m-113keV-masked-fast-q1-c64-v0.3.2.vcd3d.zarr/", "PHerc0846A/representations/predictions/surfaces/20250728152254-surface-20260413222639-surface-m7-L0-th0.2-fast-q1-c64-v0.3.2.vcd3d.zarr/", 80, 1.05),
    ScrollManifestEntry("PHerc0846B", "scroll", "20250804142305", 9.362, True, False, False, False, 1, "PHerc0846B/volumes/20250804142305-9.362um-1.2m-113keV-masked-fast-q1-c64-v0.3.2.vcd3d.zarr/", "PHerc0846B/representations/predictions/surfaces/20250804142305-surface-20260413222639-surface-m7-L0-th0.2-fast-q1-c64-v0.3.2.vcd3d.zarr/", 80, 1.00),
    ScrollManifestEntry("PHerc0841", "scroll", "20250821151531", 9.366, True, False, False, False, 1, "PHerc0841/volumes/20250821151531-9.366um-1.2m-113keV-masked-fast-q1-c64-v0.3.2.vcd3d.zarr/", "PHerc0841/representations/predictions/surfaces/20250821151531-surface-20260413222639-surface-m7-L0-th0.2-fast-q1-c64-v0.3.2.vcd3d.zarr/", 85, 1.10),
    ScrollManifestEntry("PHercMAN5", "scroll", "20260311104824", 2.399, True, False, False, False, 1, "PHercMAN5/volumes/20260311104824-2.399um-0.2m-78keV-masked-fast-q1-c64-v0.3.2.vcd3d.zarr/", "PHercMAN5/representations/predictions/surfaces/20260311104824-surface-20260413222639-surface-m7-L2-th0.2-fast-q1-c64-v0.3.2.vcd3d.zarr/", 60, 0.55),
    ScrollManifestEntry("PHerc0009B", "fragment", "20260319104112", 2.401, True, False, False, False, 1, "PHerc0009B/volumes/20260319104112-2.401um-0.3m-77keV-masked-fast-q1-c64-v0.3.2.vcd3d.zarr/", "PHerc0009B/representations/predictions/surfaces/20260319104112-surface-20260413222639-surface-m7-L2-th0.2-fast-q1-c64-v0.3.2.vcd3d.zarr/", 35, 0.25),
    ScrollManifestEntry("PHerc0343P", "fragment", "20260304131111", 2.215, True, False, False, False, 1, "PHerc0343P/volumes/20260304131111-2.215um-0.4m-111keV-masked-fast-q1-c64-v0.3.2.vcd3d.zarr/", "PHerc0343P/representations/predictions/surfaces/20260304131111-surface-20260413222639-surface-m7-L2-th0.2-fast-q1-c64-v0.3.2.vcd3d.zarr/", 30, 0.20),
    ScrollManifestEntry("PHerc0500P2", "fragment", "20250526151718", 2.215, True, False, False, False, 1, "PHerc0500P2/volumes/20250526151718-2.215um-0.4m-111keV-masked-fast-q1-c64-v0.3.2.vcd3d.zarr/", "PHerc0500P2/representations/predictions/surfaces/20250526151718-surface-20260413222639-surface-m7-L2-th0.2-fast-q1-c64-v0.3.2.vcd3d.zarr/", 30, 0.20),
    ScrollManifestEntry("PHercMANBp", "fragment", "20251216152116", 2.399, True, False, False, False, 1, "PHercMANBp/volumes/20251216152116-2.399um-0.2m-78keV-masked-fast-q1-c64-v0.3.2.vcd3d.zarr/", "PHercMANBp/representations/predictions/surfaces/20251216152116-surface-20260413222639-surface-m7-L2-th0.2-fast-q1-c64-v0.3.2.vcd3d.zarr/", 30, 0.20),
    # --- Wave 2 (Priority 2): Remaining 8 sheetwalk-covered non-GP m7 scrolls ---
    ScrollManifestEntry("PHercParis4", "scroll", "20260411134726", 2.400, True, True, False, True, 2, "PHercParis4/volumes/20260411134726-2.400um-0.2m-78keV-masked-fast-q1-c64-v0.3.2.vcd3d.zarr/", "PHercParis4/representations/predictions/surfaces/20260411134726-surface-20260413222639-surface-m7-L2-th0.2-fast-q1-c64-v0.3.2.vcd3d.zarr/", 110, 1.50),
    ScrollManifestEntry("PHerc0139", "scroll", "20250728140407", 9.362, True, True, False, True, 2, "PHerc0139/volumes/20250728140407-9.362um-1.2m-113keV-masked-fast-q1-c64-v0.3.2.vcd3d.zarr/", "PHerc0139/representations/predictions/surfaces/20250728140407-surface-20260413222639-surface-m7-L0-th0.2-fast-q1-c64-v0.3.2.vcd3d.zarr/", 85, 1.25),
    ScrollManifestEntry("PHerc0332", "scroll", "20251211183505", 2.399, True, True, False, True, 2, "PHerc0332/volumes/20251211183505-2.399um-0.2m-78keV-masked-fast-q1-c64-v0.3.2.vcd3d.zarr/", "PHerc0332/representations/predictions/surfaces/20251211183505-surface-20260413222639-surface-m7-L2-th0.2-fast-q1-c64-v0.3.2.vcd3d.zarr/", 55, 0.55),
    ScrollManifestEntry("PHerc0343", "scroll", "20250521140437", 8.640, True, True, False, True, 2, "PHerc0343/volumes/20250521140437-8.640um-1.2m-116keV-masked-fast-q1-c64-v0.3.2.vcd3d.zarr/", "PHerc0343/representations/predictions/surfaces/20250521140437-surface-20260413222639-surface-m7-L0-th0.2-fast-q1-c64-v0.3.2.vcd3d.zarr/", 90, 1.30),
    ScrollManifestEntry("PHerc0814", "scroll", "20250804134230", 9.362, True, True, False, True, 2, "PHerc0814/volumes/20250804134230-9.362um-1.2m-113keV-masked-fast-q1-c64-v0.3.2.vcd3d.zarr/", "PHerc0814/representations/predictions/surfaces/20250804134230-surface-20260413222639-surface-m7-L0-th0.2-fast-q1-c64-v0.3.2.vcd3d.zarr/", 75, 0.85),
    ScrollManifestEntry("PHerc1299", "scroll", "20260309130042", 2.399, True, True, False, True, 2, "PHerc1299/volumes/20260309130042-2.399um-0.2m-78keV-masked-fast-q1-c64-v0.3.2.vcd3d.zarr/", "PHerc1299/representations/predictions/surfaces/20260309130042-surface-20260413222639-surface-m7-L2-th0.2-fast-q1-c64-v0.3.2.vcd3d.zarr/", 50, 0.45),
    ScrollManifestEntry("PHerc1451", "scroll", "20260319101107", 2.399, True, True, False, True, 2, "PHerc1451/volumes/20260319101107-2.399um-0.2m-78keV-masked-fast-q1-c64-v0.3.2.vcd3d.zarr/", "PHerc1451/representations/predictions/surfaces/20260319101107-surface-20260413222639-surface-m7-L2-th0.2-fast-q1-c64-v0.3.2.vcd3d.zarr/", 65, 0.70),
    ScrollManifestEntry("PHercMANB", "scroll", "20260323091048", 2.399, True, True, False, True, 2, "PHercMANB/volumes/20260323091048-2.399um-0.2m-78keV-masked-fast-q1-c64-v0.3.2.vcd3d.zarr/", "PHercMANB/representations/predictions/surfaces/20260323091048-surface-20260413222639-surface-m7-L2-th0.2-fast-q1-c64-v0.3.2.vcd3d.zarr/", 70, 0.75),
    # --- Wave 3 (Priority 3): 10 CT-only scrolls/fragments (no surface-m7) ---
    ScrollManifestEntry("PHerc1667", "scroll", "20251217075048", 2.399, False, True, False, False, 3, "PHerc1667/volumes/20251217075048-2.399um-0.2m-78keV-masked.zarr/", None, 80, 0.70),
    ScrollManifestEntry("PHercParis3", "scroll", "20260427095331", 2.400, False, True, False, False, 3, "PHercParis3/volumes/20260427095331-2.400um-0.2m-78keV-masked.zarr/", None, 95, 1.00),
    ScrollManifestEntry("PHerc0172", "scroll", "20241024131838", 7.910, False, False, False, False, 3, "PHerc0172/volumes/20241024131838-7.910um-53keV-masked.zarr/", None, 65, 0.60),
    ScrollManifestEntry("PHerc0525", "fragment", "20261223084929", 8.139, False, False, False, False, 3, "PHerc0525/volumes/20261223084929-8.139um-1.6m-99keV-masked-fast-q1-c64-v0.3.2.vcd3d.zarr/", None, 40, 0.35),
    ScrollManifestEntry("PHerc0608p", "fragment", "20261222180727", 8.139, False, False, False, False, 3, "PHerc0608p/volumes/20261222180727-8.139um-1.6m-99keV-masked-fast-q1-c64-v0.3.2.vcd3d.zarr/", None, 40, 0.35),
    ScrollManifestEntry("PHerc1482p", "fragment", "20261223084738", 8.141, False, False, False, False, 3, "PHerc1482p/volumes/20261223084738-8.141um-1.6m-99keV-masked-fast-q1-c64-v0.3.2.vcd3d.zarr/", None, 40, 0.35),
    ScrollManifestEntry("PHerc1585p", "fragment", "20261223084857", 8.139, False, False, False, False, 3, "PHerc1585p/volumes/20261223084857-8.139um-1.6m-99keV-masked-fast-q1-c64-v0.3.2.vcd3d.zarr/", None, 40, 0.35),
    ScrollManifestEntry("PHerc1592p", "fragment", "20261223090132", 8.139, False, False, False, False, 3, "PHerc1592p/volumes/20261223090132-8.139um-1.6m-99keV-masked-fast-q1-c64-v0.3.2.vcd3d.zarr/", None, 40, 0.35),
    ScrollManifestEntry("PHerc1756p", "fragment", "20261223124147", 8.139, False, False, False, False, 3, "PHerc1756p/volumes/20261223124147-8.139um-1.6m-99keV-masked-fast-q1-c64-v0.3.2.vcd3d.zarr/", None, 40, 0.35),
    ScrollManifestEntry("cass94snumero", "fragment", "20261223085728", 8.139, False, False, False, False, 3, "cass94snumero/volumes/20261223085728-8.139um-1.6m-99keV-masked-fast-q1-c64-v0.3.2.vcd3d.zarr/", None, 40, 0.35),
)

MANIFEST_BY_SCROLL: dict[str, ScrollManifestEntry] = {e.scroll: e for e in SCROLL_MANIFEST}


def assign_shards(
    entries: list[ScrollManifestEntry],
    num_vms: int,
) -> list[list[ScrollManifestEntry]]:
    """Priority-respecting LPT bin-packing across Spot VMs so GP/non-SW finish earliest."""
    if num_vms < 1:
        raise ValueError("num_vms must be >= 1")
    buckets: list[list[ScrollManifestEntry]] = [[] for _ in range(num_vms)]
    loads = [0] * num_vms
    for entry in sorted(entries, key=lambda e: (e.priority, -e.est_minutes, e.scroll)):
        target = min(range(num_vms), key=lambda i: loads[i])
        buckets[target].append(entry)
        loads[target] += entry.est_minutes
    return buckets


def compute_budget_plan(
    *,
    num_vms: int,
    machine_type: str,
    budget_usd: float,
    max_vm_hours: float = DEFAULT_MAX_VM_HOURS,
    workers_per_vm: int = DEFAULT_WORKERS_PER_VM,
    boot_disk_gb: int = DEFAULT_BOOT_DISK_GB,
    provisioning_model: str = "SPOT",
    fallback_provisioning_model: str | None = "STANDARD",
    include_ct_only: bool = True,
) -> dict[str, Any]:
    """Compute exact worst-case fleet cost, quota validation, runtime cap, and shard assignments."""
    if budget_usd > MAX_ALLOWED_BUDGET_USD:
        raise ValueError(f"Budget ${budget_usd:.2f} exceeds hard cap ${MAX_ALLOWED_BUDGET_USD:.2f}!")
    if machine_type not in MACHINE_SPECS:
        raise ValueError(f"Unsupported machine_type {machine_type!r}; choose from {sorted(MACHINE_SPECS)}")
    if not (1 <= workers_per_vm <= 32):
        raise ValueError(f"workers_per_vm must be in [1, 32], got {workers_per_vm}")
    if provisioning_model not in ("SPOT", "STANDARD"):
        raise ValueError(f"provisioning_model must be SPOT or STANDARD, got {provisioning_model!r}")
    if fallback_provisioning_model not in (None, "SPOT", "STANDARD"):
        raise ValueError(f"Invalid fallback_provisioning_model: {fallback_provisioning_model!r}")

    spec = MACHINE_SPECS[machine_type]
    total_vcpus = num_vms * int(spec["vcpus"])
    total_ram_gb = num_vms * int(spec["ram_gb"])
    total_disk_gb = num_vms * int(boot_disk_gb)
    fam = str(spec["quota_family"])
    quota_checks = {
        "vcpus_requested": total_vcpus,
        "cpus_all_regions_limit": LIVE_US_EAST1_QUOTAS["CPUS_ALL_REGIONS"],
        "cpus_all_regions_ok": total_vcpus <= LIVE_US_EAST1_QUOTAS["CPUS_ALL_REGIONS"],
        "vcpu_quota_family": fam,
        "vcpu_quota_limit": LIVE_US_EAST1_QUOTAS[fam],
        "vcpu_ok": total_vcpus <= LIVE_US_EAST1_QUOTAS[fam],
        "instances_requested": num_vms,
        "instances_limit": LIVE_US_EAST1_QUOTAS["INSTANCES"],
        "instances_ok": num_vms <= LIVE_US_EAST1_QUOTAS["INSTANCES"],
        "external_ips_requested": num_vms,
        "external_ips_limit": LIVE_US_EAST1_QUOTAS["IN_USE_ADDRESSES"],
        "external_ips_ok": num_vms <= LIVE_US_EAST1_QUOTAS["IN_USE_ADDRESSES"],
        "disk_gb_requested": total_disk_gb,
        "disk_gb_limit": LIVE_US_EAST1_QUOTAS["DISKS_TOTAL_GB"],
        "disk_ok": total_disk_gb <= LIVE_US_EAST1_QUOTAS["DISKS_TOTAL_GB"],
        "preemptible_cpus_quota": LIVE_US_EAST1_QUOTAS["PREEMPTIBLE_CPUS"],
        "spot_may_require_standard_fallback": (
            provisioning_model == "SPOT" and LIVE_US_EAST1_QUOTAS["PREEMPTIBLE_CPUS"] < total_vcpus
        ),
    }

    selected = [e for e in SCROLL_MANIFEST if include_ct_only or e.has_m7]
    shards = assign_shards(selected, num_vms)
    rate_spot = float(spec["spot_usd_hr"])
    rate_std = float(spec["standard_usd_hr"])
    rate_active = rate_spot if provisioning_model == "SPOT" else rate_std
    # Parallel workers inside each VM divide sequential single-scroll wall hours
    # Use conservative 0.85 parallel efficiency factor across 4-8 workers/VM
    eff_workers = max(1.0, float(workers_per_vm) * 0.85)
    est_vm_cpu_hours = [sum(e.est_minutes for e in sh) / 60.0 for sh in shards]
    est_vm_wall_hours = [h / eff_workers for h in est_vm_cpu_hours]
    max_est_h = max(est_vm_wall_hours)
    est_compute_spot_usd = sum(est_vm_wall_hours) * rate_spot
    est_compute_std_usd = sum(est_vm_wall_hours) * rate_std
    est_compute_usd = est_compute_spot_usd if provisioning_model == "SPOT" else est_compute_std_usd
    usable_compute_budget = max(0.5, budget_usd - GCS_STORAGE_BUFFER_USD)
    budget_cap_hours_spot = usable_compute_budget / (num_vms * rate_spot)
    budget_cap_hours_std = usable_compute_budget / (num_vms * rate_std)
    # Hard per-VM cap respects active provisioning ceiling AND runtime cap
    active_budget_cap = budget_cap_hours_spot if provisioning_model == "SPOT" else budget_cap_hours_std
    hard_vm_max_hours = round(min(max_vm_hours, active_budget_cap), 2)
    hard_vm_max_hours_std = round(min(max_vm_hours, budget_cap_hours_std), 2)
    return {
        "layout": HF_ATLAS_LAYOUT,
        "region": "us-east1",
        "zones": list(DEFAULT_GCP_ZONES),
        "zone": DEFAULT_GCP_ZONES[0],
        "machine_type": machine_type,
        "provisioning_model": provisioning_model,
        "fallback_provisioning_model": fallback_provisioning_model,
        "num_vms": num_vms,
        "workers_per_vm": workers_per_vm,
        "boot_disk_gb": boot_disk_gb,
        "total_vcpus": total_vcpus,
        "total_ram_gb": total_ram_gb,
        "quota_checks": quota_checks,
        "spot_rate_usd_per_vm_hr": rate_spot,
        "standard_rate_usd_per_vm_hr": rate_std,
        "active_rate_usd_per_vm_hr": rate_active,
        "budget_ceiling_usd": budget_usd,
        "gcs_storage_buffer_usd": GCS_STORAGE_BUFFER_USD,
        "hard_vm_max_hours": hard_vm_max_hours,
        "hard_vm_max_hours_if_standard_fallback": hard_vm_max_hours_std,
        "budget_cap_hours_per_vm": round(active_budget_cap, 2),
        "hard_worst_case_total_usd": round(hard_vm_max_hours * num_vms * rate_active + GCS_STORAGE_BUFFER_USD, 2),
        "hard_worst_case_total_usd_if_standard_fallback": round(
            hard_vm_max_hours_std * num_vms * rate_std + GCS_STORAGE_BUFFER_USD, 2
        ),
        "estimated_compute_spot_usd": round(est_compute_spot_usd, 2),
        "estimated_compute_standard_usd": round(est_compute_std_usd, 2),
        "estimated_compute_usd": round(est_compute_usd, 2),
        "estimated_total_usd": round(est_compute_usd + GCS_STORAGE_BUFFER_USD, 2),
        "estimated_total_usd_if_standard_fallback": round(est_compute_std_usd + GCS_STORAGE_BUFFER_USD, 2),
        "estimated_wall_hours": round(max_est_h, 2),
        "scroll_counts": {
            "total": len(selected),
            "with_surface_m7": sum(1 for e in selected if e.has_m7),
            "ct_only": sum(1 for e in selected if not e.has_m7),
            "grand_prize_geometry_only": sum(1 for e in selected if e.grand_prize),
            "non_sheetwalk_m7": sum(1 for e in selected if e.has_m7 and not e.in_sheetwalk),
            "est_total_area_m2": round(sum(e.est_area_m2 for e in selected), 2),
        },
        "shards": [
            {
                "vm_name": f"sfv6-atlas-{i:02d}",
                "zone": DEFAULT_GCP_ZONES[i % len(DEFAULT_GCP_ZONES)],
                "est_cpu_hours": round(est_vm_cpu_hours[i], 2),
                "est_wall_hours": round(est_vm_wall_hours[i], 2),
                "scrolls": [e.scroll for e in sh],
            }
            for i, sh in enumerate(shards)
        ],
    }


def render_startup_script(
    *,
    project: str,
    bucket: str,
    vm_name: str,
    vm_zone: str,
    scrolls: list[str],
    max_vm_hours: float,
    bundle_gcs_url: str,
    workers_per_vm: int = DEFAULT_WORKERS_PER_VM,
    max_ram_gb: float = DEFAULT_MAX_RAM_GB,
    layout: str = HF_ATLAS_LAYOUT,
    run_level_offset: int = DEFAULT_RUN_LEVEL_OFFSET,
    z_ray_stride: int = DEFAULT_Z_RAY_STRIDE,
    slab_z_voxels: int = DEFAULT_SLAB_Z_VOXELS,
    slab_overlap_frac: float = DEFAULT_SLAB_OVERLAP_FRAC,
    z_range_json: str = "",
) -> str:
    """Generate VM startup bash bootstrap script with native C99 build, parallel workers & self-delete."""
    max_secs = int(max(300.0, max_vm_hours * 3600.0))
    scroll_csv = ",".join(scrolls)
    layout_clean = layout.strip("/") or HF_ATLAS_LAYOUT
    extra_flags = _render_worker_extra_flags(
        layout=layout_clean,
        run_level_offset=run_level_offset,
        z_ray_stride=z_ray_stride,
        slab_z_voxels=slab_z_voxels,
        slab_overlap_frac=slab_overlap_frac,
        z_range_json=z_range_json,
    )
    return f"""#!/usr/bin/env bash
set -euo pipefail

export DEBIAN_FRONTEND=noninteractive
WORKDIR=/var/tmp/scrollfoliate_v6
LOGFILE=/var/tmp/sfv6_worker.log
PROJECT={shlex.quote(project)}
BUCKET={shlex.quote(bucket.rstrip('/'))}
VM_NAME={shlex.quote(vm_name)}
VM_ZONE={shlex.quote(vm_zone)}
MAX_SECS={max_secs}

mkdir -p "$WORKDIR" /var/tmp/s3-cache
exec > >(tee -a "$LOGFILE") 2>&1

cleanup_and_delete() {{
  gcloud storage cp "$LOGFILE" "$BUCKET/{layout_clean}/_logs/${{VM_NAME}}.log" || true
  echo "[watchdog] Self-deleting $VM_NAME ($VM_ZONE) at $(date -u +%Y-%m-%dT%H:%M:%SZ)"
  gcloud compute instances delete "$VM_NAME" --zone="$VM_ZONE" --project="$PROJECT" --quiet || sudo poweroff || true
}}
trap cleanup_and_delete EXIT

# Hard runtime watchdog (terminates workers & triggers self-delete at budget ceiling)
(
  sleep "$MAX_SECS"
  echo "[watchdog] Hit hard max runtime (${{MAX_SECS}}s) — aborting for budget cap!"
  pkill -TERM -f "gcp_fleet_runner.py --worker" || true
  sleep 15
  gcloud compute instances delete "$VM_NAME" --zone="$VM_ZONE" --project="$PROJECT" --quiet || sudo poweroff || true
) &
WATCHDOG_PID=$!

echo "[bootstrap] Installing OS packages & build toolchain on $VM_NAME ($VM_ZONE) ..."
apt-get update -qq
apt-get install -y -qq gcc g++ make python3-venv python3-dev xz-utils curl libgomp1 >/dev/null

python3 -m venv "$WORKDIR/venv"
source "$WORKDIR/venv/bin/activate"
pip install -q --upgrade pip wheel
pip install -q numpy scipy scikit-image tifffile zarr numcodecs requests huggingface_hub pyarrow Pillow
pip install -q vc-delta3d || pip install -q vc_delta3d || true
python -c "import importlib.util, sys; ok = bool(importlib.util.find_spec('vc_delta3d') or importlib.util.find_spec('vc_delta3d_numcodecs')); print('[bootstrap] python=' + sys.version.split()[0] + ' vc_delta3d_available=' + str(ok)); sys.exit(0 if ok else 1)"

echo "[bootstrap] Fetching recto_snap bundle from {bundle_gcs_url} ..."
gcloud storage cp {shlex.quote(bundle_gcs_url)} "$WORKDIR/recto_snap_bundle.tar.gz"
tar -xzf "$WORKDIR/recto_snap_bundle.tar.gz" -C "$WORKDIR"

echo "[bootstrap] Compiling native _native_core.so (-std=c99 -O3 -fno-math-errno -march=native -pthread) ..."
cd "$WORKDIR/progress-prize"
rm -f recto_snap/_native_core.so
gcc -std=c99 -O3 -fno-math-errno -march=native -pthread -shared -fPIC \\
  -Wall -Wextra -Werror -Wno-maybe-uninitialized \\
  recto_snap/_native_core.c -o recto_snap/_native_core.so -lm

export S3_CACHE_DIR=/var/tmp/s3-cache
export OMP_NUM_THREADS=2
python "$WORKDIR/progress-prize/benchmarks/gcp_fleet_runner.py" \\
  --worker \\
  --scrolls {shlex.quote(scroll_csv)} \\
  --bucket "$BUCKET" \\
  --work-dir "$WORKDIR/jobs" \\
  --workers-per-vm {int(workers_per_vm)} \\
  --max-ram-gb {float(max_ram_gb)} \\
{extra_flags}
  --geometry-only

kill "$WATCHDOG_PID" || true
echo "[bootstrap] Shard complete on $VM_NAME"
"""


def render_resume_worker_script(
    *,
    project: str,
    bucket: str,
    vm_name: str,
    vm_zone: str,
    scrolls: list[str],
    max_vm_hours: float,
    bundle_gcs_url: str,
    workers_per_vm: int = DEFAULT_WORKERS_PER_VM,
    max_ram_gb: float = DEFAULT_MAX_RAM_GB,
    layout: str = HF_ATLAS_LAYOUT,
    run_level_offset: int = DEFAULT_RUN_LEVEL_OFFSET,
    z_ray_stride: int = DEFAULT_Z_RAY_STRIDE,
    slab_z_voxels: int = DEFAULT_SLAB_Z_VOXELS,
    slab_overlap_frac: float = DEFAULT_SLAB_OVERLAP_FRAC,
    z_range_json: str = "",
) -> str:
    """Generate hot-swap resume script reusing existing venv on a live VM (e.g. sfv6-atlas-00)."""
    max_secs = int(max(300.0, max_vm_hours * 3600.0))
    scroll_csv = ",".join(scrolls)
    layout_clean = layout.strip("/") or HF_ATLAS_LAYOUT
    extra_flags = _render_worker_extra_flags(
        layout=layout_clean,
        run_level_offset=run_level_offset,
        z_ray_stride=z_ray_stride,
        slab_z_voxels=slab_z_voxels,
        slab_overlap_frac=slab_overlap_frac,
        z_range_json=z_range_json,
    )
    return f"""#!/usr/bin/env bash
set -euo pipefail

WORKDIR=/var/tmp/scrollfoliate_v6
LOGFILE=/var/tmp/sfv6_worker_v5.log
PROJECT={shlex.quote(project)}
BUCKET={shlex.quote(bucket.rstrip('/'))}
VM_NAME={shlex.quote(vm_name)}
VM_ZONE={shlex.quote(vm_zone)}
MAX_SECS={max_secs}

mkdir -p "$WORKDIR/jobs" /var/tmp/s3-cache
exec > >(tee -a "$LOGFILE") 2>&1

cleanup_and_delete() {{
  gcloud storage cp "$LOGFILE" "$BUCKET/{layout_clean}/_logs/${{VM_NAME}}_v5.log" || true
  echo "[watchdog] Self-deleting $VM_NAME ($VM_ZONE) at $(date -u +%Y-%m-%dT%H:%M:%SZ)"
  gcloud compute instances delete "$VM_NAME" --zone="$VM_ZONE" --project="$PROJECT" --quiet || sudo poweroff || true
}}
trap cleanup_and_delete EXIT

# Hard runtime watchdog (terminates workers & triggers self-delete at budget ceiling)
(
  sleep "$MAX_SECS"
  echo "[watchdog] Hit hard max runtime (${{MAX_SECS}}s) — aborting for budget cap!"
  pkill -TERM -f "gcp_fleet_runner.py --worker" || true
  sleep 15
  gcloud compute instances delete "$VM_NAME" --zone="$VM_ZONE" --project="$PROJECT" --quiet || sudo poweroff || true
) &
WATCHDOG_PID=$!

echo "[resume] Reusing existing venv at $WORKDIR/venv on $VM_NAME ($VM_ZONE) ..."
source "$WORKDIR/venv/bin/activate"
python -c "import importlib.util, sys; ok = bool(importlib.util.find_spec('vc_delta3d') or importlib.util.find_spec('vc_delta3d_numcodecs')); print('[resume] python=' + sys.version.split()[0] + ' vc_delta3d_available=' + str(ok)); sys.exit(0 if ok else 1)"

echo "[resume] Clearing stale disk chunk cache under /var/tmp/s3-cache ..."
rm -rf /var/tmp/s3-cache/*

echo "[resume] Fetching updated recto_snap bundle from {bundle_gcs_url} ..."
gcloud storage cp {shlex.quote(bundle_gcs_url)} "$WORKDIR/recto_snap_bundle.tar.gz"
rm -rf "$WORKDIR/progress-prize"
tar -xzf "$WORKDIR/recto_snap_bundle.tar.gz" -C "$WORKDIR"

echo "[resume] Recompiling native _native_core.so (-std=c99 -O3 -fno-math-errno -march=native -pthread) ..."
cd "$WORKDIR/progress-prize"
rm -f recto_snap/_native_core.so
gcc -std=c99 -O3 -fno-math-errno -march=native -pthread -shared -fPIC \\
  -Wall -Wextra -Werror -Wno-maybe-uninitialized \\
  recto_snap/_native_core.c -o recto_snap/_native_core.so -lm

export S3_CACHE_DIR=/var/tmp/s3-cache
export OMP_NUM_THREADS=2
python "$WORKDIR/progress-prize/benchmarks/gcp_fleet_runner.py" \\
  --worker \\
  --scrolls {shlex.quote(scroll_csv)} \\
  --bucket "$BUCKET" \\
  --work-dir "$WORKDIR/jobs" \\
  --workers-per-vm {int(workers_per_vm)} \\
  --max-ram-gb {float(max_ram_gb)} \\
{extra_flags}
  --geometry-only

kill "$WATCHDOG_PID" || true
echo "[resume] Shard complete on $VM_NAME"
"""


def write_startup_scripts(
    plan: dict[str, Any],
    *,
    out_dir: Path,
    project: str,
    bucket: str,
    bundle_gcs_url: str,
) -> list[Path]:
    """Write per-VM startup scripts (each embedding its own VM_NAME, VM_ZONE, and scrolls)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    written: list[Path] = []
    for sh in plan["shards"]:
        vm = sh["vm_name"]
        vm_zone = sh.get("zone", plan["zone"])
        script_path = out_dir / f"startup_{vm}.sh"
        script_path.write_text(
            render_startup_script(
                project=project,
                bucket=bucket,
                vm_name=vm,
                vm_zone=vm_zone,
                scrolls=sh["scrolls"],
                max_vm_hours=float(plan["hard_vm_max_hours"]),
                bundle_gcs_url=bundle_gcs_url,
                workers_per_vm=int(plan["workers_per_vm"]),
                max_ram_gb=float(plan.get("max_ram_gb", DEFAULT_MAX_RAM_GB)),
                layout=str(plan.get("layout", HF_ATLAS_LAYOUT)),
                run_level_offset=int(plan.get("run_level_offset", DEFAULT_RUN_LEVEL_OFFSET)),
                z_ray_stride=int(plan.get("z_ray_stride", DEFAULT_Z_RAY_STRIDE)),
                slab_z_voxels=int(plan.get("slab_z_voxels", DEFAULT_SLAB_Z_VOXELS)),
                slab_overlap_frac=float(plan.get("slab_overlap_frac", DEFAULT_SLAB_OVERLAP_FRAC)),
                z_range_json=str(plan.get("z_range_json", "")),
            )
        )
        script_path.chmod(0o755)
        written.append(script_path)
    return written


def render_gcloud_commands(
    plan: dict[str, Any],
    *,
    project: str,
    bucket: str,
    bundle_gcs_url: str,
    startup_dir: str = "/tmp/sfv6_startups",
) -> dict[str, list[str]]:
    """Emit clean single-line gcloud commands (no comma-broken --metadata, no || chaining)."""
    prov = plan["provisioning_model"]
    fallback = plan.get("fallback_provisioning_model")
    disk_gb = int(plan["boot_disk_gb"])
    max_s = int(plan["hard_vm_max_hours"] * 3600)
    max_s_std = int(plan["hard_vm_max_hours_if_standard_fallback"] * 3600)
    setup_cmds = [
        "COPYFILE_DISABLE=1 tar --no-xattrs --exclude='__pycache__' --exclude='*.so' --exclude='*.pyc' --exclude='.DS_Store' "
        "-czf /tmp/recto_snap_bundle.tar.gz "
        "-C /Users/yigitkucuk/Documents/marrow/vesuvius-challenge/tracks "
        "progress-prize/recto_snap progress-prize/benchmarks/gcp_fleet_runner.py",
        f"gcloud storage cp /tmp/recto_snap_bundle.tar.gz {bundle_gcs_url} --project={project}",
    ]
    primary_cmds: list[str] = []
    fallback_cmds: list[str] = []
    for sh in plan["shards"]:
        vm = sh["vm_name"]
        vm_zone = sh.get("zone", plan["zone"])
        script_file = f"{startup_dir.rstrip('/')}/startup_{vm}.sh"
        primary_cmds.append(
            "gcloud compute instances create "
            f"{vm} --project={project} --zone={vm_zone} "
            f"--machine-type={plan['machine_type']} "
            f"--provisioning-model={prov} --instance-termination-action=DELETE "
            f"--boot-disk-size={disk_gb}GB --boot-disk-type=pd-balanced "
            "--image-family=ubuntu-2404-lts-amd64 --image-project=ubuntu-os-cloud "
            "--scopes=storage-rw,compute-rw "
            f"--max-run-duration={max_s}s "
            f"--metadata-from-file=startup-script={script_file}"
        )
        if prov == "SPOT" and fallback == "STANDARD":
            fallback_cmds.append(
                "gcloud compute instances create "
                f"{vm} --project={project} --zone={vm_zone} "
                f"--machine-type={plan['machine_type']} "
                "--provisioning-model=STANDARD --instance-termination-action=DELETE "
                f"--boot-disk-size={disk_gb}GB --boot-disk-type=pd-balanced "
                "--image-family=ubuntu-2404-lts-amd64 --image-project=ubuntu-os-cloud "
                "--scopes=storage-rw,compute-rw "
                f"--max-run-duration={max_s_std}s "
                f"--metadata-from-file=startup-script={script_file}"
            )
    return {
        "setup_commands": setup_cmds,
        "create_commands": primary_cmds,
        "standard_fallback_commands": fallback_cmds,
    }


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _gcs_exists(uri: str) -> bool:
    cp = subprocess.run(["gcloud", "storage", "ls", uri], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=False)
    return cp.returncode == 0


def _gcs_upload(local_path: Path, uri: str) -> None:
    subprocess.run(["gcloud", "storage", "cp", str(local_path), uri], check=True)


def _process_one_scroll(
    sid: str,
    bucket_clean: str,
    work_dir: Path,
    max_ram_gb: float,
    geometry_only: bool,
    *,
    layout: str = HF_ATLAS_LAYOUT,
    run_level_offset: int = DEFAULT_RUN_LEVEL_OFFSET,
    z_ray_stride: int = DEFAULT_Z_RAY_STRIDE,
    slab_z_voxels: int = DEFAULT_SLAB_Z_VOXELS,
    slab_overlap_frac: float = DEFAULT_SLAB_OVERLAP_FRAC,
    z_range_map: dict[str, tuple[int, int]] | None = None,
    slab_workers: int = 1,
) -> dict[str, Any]:
    """Process and upload a single scroll (invoked per worker process, geometry_only=True)."""
    if not geometry_only:
        raise RuntimeError("REFUSED: Fleet worker enforces geometry_only=True.")
    if int(run_level_offset) < 0:
        raise ValueError(f"run_level_offset must be >= 0, got {run_level_offset}")
    import importlib.util
    import shutil
    import traceback

    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from recto_snap._standalone_io import S3ZarrClient  # type: ignore[import-not-found]
    from recto_snap.whole_scroll import (  # type: ignore[import-not-found]
        WholeScrollConfig,
        discover_scroll_bounds_and_umbilicus,
        export_whole_scroll_bundle,
        get_scroll_entry,
        unwrap_whole_scroll,
    )

    layout_clean = layout.strip("/") or HF_ATLAS_LAYOUT
    entry = MANIFEST_BY_SCROLL[sid]
    marker_uri = f"{bucket_clean}/{layout_clean}/{sid}/.complete.json"
    if _gcs_exists(marker_uri):
        print(f"[skip] {sid} already completed in GCS ({marker_uri})", flush=True)
        return {"scroll": sid, "status": "skipped_complete"}

    cache_root = Path(os.environ.get("S3_CACHE_DIR", "/var/tmp/s3-cache")) / sid
    out_dir = work_dir / sid
    tar_path = work_dir / f"{sid}-windings.tar.xz"
    sha_path = work_dir / f"{sid}-SHA256SUMS"
    marker_path = work_dir / f"{sid}.complete.json"
    err_path = work_dir / f"{sid}.err"
    ct_client = None
    sp_client = None
    t0 = time.time()
    try:
        cache_root.mkdir(parents=True, exist_ok=True)
        out_dir.mkdir(parents=True, exist_ok=True)
        ws_entry = get_scroll_entry(sid)
        # Default run_level_offset=1 targets ~16-19 um (L1 / L3); offset=0 runs at NATIVE base_coord_level (9.36-9.60 um).
        if ws_entry.surface_m7_level is not None:
            base_coord_level = int(ws_entry.surface_m7_level)
        elif float(ws_entry.voxel_um) < 4.0:
            base_coord_level = 2
        else:
            base_coord_level = 0
        lv_off = int(run_level_offset)
        run_level = base_coord_level + lv_off
        coord_scale_to_base = float(1 << lv_off)
        base_voxel_um = float(ws_entry.voxel_um) * float(1 << base_coord_level)
        atlas_voxel_um = float(ws_entry.voxel_um) * float(1 << run_level)
        ct_url = ws_entry.ct_zarr or ws_entry.ct_vcd3d_zarr
        ct_source_kind = "vcd3d" if (ct_url and "vcd3d" in ct_url) else "zarr"
        has_vcd3d = bool(importlib.util.find_spec("vc_delta3d") or importlib.util.find_spec("vc_delta3d_numcodecs"))
        if ct_url and "vcd3d" in ct_url and not has_vcd3d:
            raise RuntimeError(f"vc_delta3d codec unavailable on VM for vcd3d scroll {sid}: {ct_url}")

        zarr_max_mem_bytes = (2 * 1024 * 1024 * 1024) if float(max_ram_gb) >= 12.0 else (512 * 1024 * 1024)
        z_range_req = (z_range_map or {}).get(sid)
        print(
            f"[run] {sid} (layout={layout_clean}, base_lvl={base_coord_level}, run_lvl={run_level}, "
            f"scale={coord_scale_to_base:g}, base_vox={base_voxel_um:.3f}um, atlas_vox={atlas_voxel_um:.3f}um, "
            f"stride={int(z_ray_stride)}, slab_z={int(slab_z_voxels)}, ov={float(slab_overlap_frac):.2f}, "
            f"slab_w={int(slab_workers)}, "
            f"z_range={list(z_range_req) if z_range_req is not None else 'full'}, "
            f"zarr_mem_mb={zarr_max_mem_bytes // (1024 * 1024)}, "
            f"ct={ct_source_kind}, has_m7={entry.has_m7}, gp={entry.grand_prize}, "
            f"geometry_only=True, vcd3d={has_vcd3d}) ...",
            flush=True,
        )
        ct_client = S3ZarrClient(
            ct_url,
            cache_dir=cache_root,
            max_memory_bytes=zarr_max_mem_bytes,
            disk_cache=False,
            chunk_cache_bytes=DEFAULT_CHUNK_CACHE_BYTES,
        )
        sp_client = (
            S3ZarrClient(
                ws_entry.surface_m7_zarr,
                cache_dir=cache_root,
                max_memory_bytes=zarr_max_mem_bytes,
                disk_cache=False,
                chunk_cache_bytes=DEFAULT_CHUNK_CACHE_BYTES,
            )
            if ws_entry.surface_m7_zarr
            else None
        )

        # Respect optional per-scroll `[z0, z1)` in run_level coords without reading run_level voxels outside `[z0, z1)`,
        # while still preserving tight coarse XY tissue bounds & public s3_umbilicus_json on large volumes!
        crop_lo_xyz: list[int] | None = None
        crop_hi_xyz: list[int] | None = None
        umb_override = None
        z_range_eff: list[int] | None = None
        if z_range_req is not None:
            sh_c = tuple(int(v) for v in ct_client.level_info(run_level).shape)
            z0_eff = max(0, min(sh_c[0] - 1, int(z_range_req[0])))
            z1_eff = max(z0_eff + 1, min(sh_c[0], int(z_range_req[1])))
            z_range_eff = [z0_eff, z1_eff]
            if max(sh_c[1], sh_c[2]) >= 2048:
                lo_d, hi_d, umb_disc, _ = discover_scroll_bounds_and_umbilicus(
                    ct_client,
                    sp_client,
                    c_lvl=run_level,
                    sh_c=sh_c,
                    sp_is_zarr=(sp_client is not None),
                    cat_entry=ws_entry,
                    max_workers=DEFAULT_MAX_WORKERS,
                )
                crop_lo_xyz = [int(lo_d[0]), int(lo_d[1]), z0_eff]
                crop_hi_xyz = [int(hi_d[0]), int(hi_d[1]), z1_eff]
                umb_override = umb_disc
            else:
                crop_lo_xyz = [0, 0, z0_eff]
                crop_hi_xyz = [int(sh_c[2]), int(sh_c[1]), z1_eff]

        slab_z = int(slab_z_voxels) if sp_client is not None else min(int(slab_z_voxels), DEFAULT_CT_ONLY_SLAB_Z_VOXELS)
        ws_cfg = WholeScrollConfig(
            voxel_um=atlas_voxel_um,
            coord_scale_to_base=coord_scale_to_base,
            slab_z_voxels=slab_z,
            slab_overlap_frac=float(slab_overlap_frac),
            z_ray_stride=int(z_ray_stride),
            mc_recounts=DEFAULT_MC_RECOUNTS,
            arap_iters=DEFAULT_ARAP_ITERS,
            max_workers=DEFAULT_MAX_WORKERS,
            slab_workers=max(1, int(slab_workers)),
            ct_only_mode=(sp_client is None),
            max_ram_gb=float(max_ram_gb),
            geometry_only=True,
            enforce_non_reserved=False,
            use_native=True,
        )
        ws_res = unwrap_whole_scroll(
            ct_client,
            sp_source=sp_client,
            scroll=sid,
            volume_id=ws_entry.primary_volume_id,
            cfg=ws_cfg,
            crop_lo_xyz=crop_lo_xyz,
            crop_hi_xyz=crop_hi_xyz,
            umbilicus_xyz=umb_override,
            level=run_level,
            purpose="whole_scroll_geometry",
        )
        export_whole_scroll_bundle(ws_res, out_dir, overwrite=True)
        diag = ws_res.diagnostics if isinstance(ws_res.diagnostics, dict) else {}
        stats: dict[str, Any] = {
            "layout": layout_clean,
            "scroll": ws_res.scroll,
            "volume_id": ws_res.volume_id,
            "mode": ws_res.mode,
            "run_level": run_level,
            "run_level_offset": lv_off,
            "base_coord_level": base_coord_level,
            "coord_scale_to_base": coord_scale_to_base,
            "atlas_voxel_um": round(atlas_voxel_um, 4),
            "base_voxel_um": round(base_voxel_um, 4),
            "z_ray_stride": int(z_ray_stride),
            "slab_z_voxels": slab_z,
            "slab_overlap_frac": float(slab_overlap_frac),
            "z_range_run_level": z_range_eff,
            "mc_recounts": DEFAULT_MC_RECOUNTS,
            "arap_iters": DEFAULT_ARAP_ITERS,
            "ct_source_kind": ct_source_kind,
            "n_windings": len(ws_res.windings),
            "total_area_cm2": round(sum(float(w.area_cm2) for w in ws_res.windings), 3),
            "collision_rate": diag.get("collision_rate"),
            "total_f_smooth": diag.get("total_f_smooth"),
            "total_crossings": diag.get("total_crossings"),
            "compliance_audit": ws_res.compliance_audit,
            "diagnostics": diag,
            "geometry_only": True,
            "ink_detection_performed": False,
            "elapsed_s": round(time.time() - t0, 1),
        }
        del ws_res
        (out_dir / "stats.json").write_text(json.dumps(stats, indent=2))

        with tarfile.open(tar_path, "w:xz") as tf:
            tf.add(out_dir, arcname=sid)
        sha = _sha256_file(tar_path)
        sha_path.write_text(f"{sha}  {tar_path.name}\n")

        marker = {
            "layout": layout_clean,
            "scroll": sid,
            "volume_id": entry.volume_id,
            "run_level": run_level,
            "run_level_offset": lv_off,
            "base_coord_level": base_coord_level,
            "coord_scale_to_base": coord_scale_to_base,
            "atlas_voxel_um": round(atlas_voxel_um, 4),
            "base_voxel_um": round(base_voxel_um, 4),
            "z_ray_stride": int(z_ray_stride),
            "slab_z_voxels": slab_z,
            "slab_overlap_frac": float(slab_overlap_frac),
            "z_range_run_level": z_range_eff,
            "mc_recounts": DEFAULT_MC_RECOUNTS,
            "arap_iters": DEFAULT_ARAP_ITERS,
            "ct_source_kind": ct_source_kind,
            "n_windings": stats["n_windings"],
            "total_area_cm2": stats["total_area_cm2"],
            "collision_rate": stats["collision_rate"],
            "total_f_smooth": stats["total_f_smooth"],
            "total_crossings": stats["total_crossings"],
            "archive": tar_path.name,
            "archive_bytes": tar_path.stat().st_size,
            "sha256": sha,
            "geometry_only": True,
            "ink_detection_performed": False,
            "elapsed_s": stats["elapsed_s"],
            "completed_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "stats": stats,
        }
        marker_path.write_text(json.dumps(marker, indent=2))

        base_uri = f"{bucket_clean}/{layout_clean}/{sid}"
        _gcs_upload(tar_path, f"{base_uri}/{tar_path.name}")
        _gcs_upload(sha_path, f"{base_uri}/SHA256SUMS")
        _gcs_upload(out_dir / "stats.json", f"{base_uri}/stats.json")
        _gcs_upload(marker_path, f"{base_uri}/.complete.json")
        print(f"[done] {sid} uploaded ({tar_path.stat().st_size / 1e6:.1f} MB in {stats['elapsed_s']:.1f}s)", flush=True)
        return {"scroll": sid, "status": "ok", "elapsed_s": stats["elapsed_s"]}
    except Exception as exc:
        err_text = f"scroll={sid} elapsed_s={time.time() - t0:.1f} error={exc}\n{traceback.format_exc()}"
        err_path.write_text(err_text)
        try:
            _gcs_upload(err_path, f"{bucket_clean}/{layout_clean}/_logs/{sid}.err")
        except Exception:
            pass
        print(f"[error] {sid} failed (uploaded _logs/{sid}.err): {exc}", flush=True)
        raise
    finally:
        for cl in (ct_client, sp_client):
            if cl is not None and hasattr(cl, "clear_chunk_cache"):
                try:
                    cl.clear_chunk_cache()
                except Exception:
                    pass
        tar_path.unlink(missing_ok=True)
        sha_path.unlink(missing_ok=True)
        marker_path.unlink(missing_ok=True)
        err_path.unlink(missing_ok=True)
        shutil.rmtree(out_dir, ignore_errors=True)
        shutil.rmtree(cache_root, ignore_errors=True)


def run_worker_shard(
    *,
    scrolls: list[str],
    bucket: str,
    work_dir: Path,
    max_ram_gb: float,
    geometry_only: bool,
    workers_per_vm: int = DEFAULT_WORKERS_PER_VM,
    layout: str = HF_ATLAS_LAYOUT,
    run_level_offset: int = DEFAULT_RUN_LEVEL_OFFSET,
    z_ray_stride: int = DEFAULT_Z_RAY_STRIDE,
    slab_z_voxels: int = DEFAULT_SLAB_Z_VOXELS,
    slab_overlap_frac: float = DEFAULT_SLAB_OVERLAP_FRAC,
    z_range_map: dict[str, tuple[int, int]] | None = None,
    slab_workers: int = 1,
) -> int:
    """Execute assigned scroll shard across parallel worker processes (STRICTLY geometry_only=True)."""
    if not geometry_only:
        raise RuntimeError("REFUSED: Fleet worker enforces geometry_only=True (ZERO ink detection on Grand Prize scrolls).")
    bucket_clean = bucket.rstrip("/")
    work_dir.mkdir(parents=True, exist_ok=True)
    kw: dict[str, Any] = {
        "layout": layout,
        "run_level_offset": int(run_level_offset),
        "z_ray_stride": int(z_ray_stride),
        "slab_z_voxels": int(slab_z_voxels),
        "slab_overlap_frac": float(slab_overlap_frac),
        "z_range_map": z_range_map,
        "slab_workers": max(1, int(slab_workers)),
    }
    if workers_per_vm <= 1 or len(scrolls) <= 1:
        for sid in scrolls:
            _process_one_scroll(sid, bucket_clean, work_dir, max_ram_gb, geometry_only, **kw)
        return 0
    from concurrent.futures import ProcessPoolExecutor, as_completed

    failures: list[str] = []
    with ProcessPoolExecutor(max_workers=min(workers_per_vm, len(scrolls))) as ex:
        futs = {
            ex.submit(_process_one_scroll, sid, bucket_clean, work_dir, max_ram_gb, geometry_only, **kw): sid
            for sid in scrolls
        }
        for fut in as_completed(futs):
            sid = futs[fut]
            try:
                fut.result()
            except Exception as exc:
                print(f"[error] {sid} failed: {exc}", flush=True)
                failures.append(sid)
    return 1 if failures else 0


def build_hf_dataset_manifest(out_path: Path) -> dict[str, Any]:
    """Emit HuggingFace-ready ScrollFoliate-Atlas-v6 dataset manifest JSON."""
    payload = {
        "dataset": HF_ATLAS_LAYOUT,
        "license_code": "MIT",
        "license_data": "CC-BY-NC-4.0",
        "geometry_only": True,
        "ink_detection_performed": False,
        "s3_source": S3_BASE_URL,
        "layout": {
            "<scroll>/": [
                "<scroll>-windings.tar.xz",
                "SHA256SUMS",
                "stats.json",
                "windings/wNNN/{x.tif,y.tif,z.tif,meta.json,confidence.tif,certificate.tif}",
                "relative_windings.json",
                "same_windings.json",
                "certified_windings.json",
                "certified.csv",
                "umbilicus.json",
            ]
        },
        "scrolls": [asdict(e) for e in SCROLL_MANIFEST],
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2))
    return payload


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dry-run", action="store_true", help="Print full fleet & budget plan without invoking gcloud.")
    ap.add_argument("--emit-startup-script", action="store_true", help="Print sample startup bash script to stdout.")
    ap.add_argument("--write-startup-scripts", type=Path, default=None, help="Write per-VM startup_<vm>.sh files into DIR.")
    ap.add_argument("--write-resume-script", type=Path, default=None, help="Write hot-swap run_atlas_v6.sh reusing existing venv on sfv6-atlas-00.")
    ap.add_argument("--build-hf-manifest", type=Path, default=None, help="Write HF ScrollFoliate-Atlas-v6 manifest JSON.")
    ap.add_argument("--worker", action="store_true", help="Run shard worker loop (intended for execution on Spot VM).")
    ap.add_argument("--num-vms", type=int, default=DEFAULT_NUM_VMS, help="VM count (default 6 x n2-standard-32 = 192 vCPUs <= 200).")
    ap.add_argument("--machine-type", default=DEFAULT_MACHINE_TYPE, choices=sorted(MACHINE_SPECS))
    ap.add_argument("--workers-per-vm", type=int, default=DEFAULT_WORKERS_PER_VM, help="Parallel scroll worker processes per VM (4-8 recommended).")
    ap.add_argument("--boot-disk-gb", type=int, default=DEFAULT_BOOT_DISK_GB, help="pd-balanced boot disk GB per VM.")
    ap.add_argument("--provisioning-model", default="SPOT", choices=("SPOT", "STANDARD"))
    ap.add_argument("--fallback-provisioning-model", default="STANDARD", choices=("none", "SPOT", "STANDARD"))
    ap.add_argument("--budget-usd", type=float, default=45.0, help="Hard budget ceiling (<= $45.00).")
    ap.add_argument("--max-vm-hours", type=float, default=DEFAULT_MAX_VM_HOURS, help="Per-VM runtime watchdog cap (hours).")
    ap.add_argument("--no-ct-only", action="store_true", help="Exclude the 10 CT-only scrolls/fragments.")
    ap.add_argument("--project", default=DEFAULT_GCP_PROJECT, help="GCP project ID.")
    ap.add_argument("--bucket", default=DEFAULT_GCS_BUCKET, help="GCS destination bucket.")
    ap.add_argument("--scrolls", default="", help="Comma-separated scroll IDs (worker mode).")
    ap.add_argument("--work-dir", type=Path, default=Path("/var/tmp/scrollfoliate_v6/jobs"))
    ap.add_argument("--max-ram-gb", type=float, default=DEFAULT_MAX_RAM_GB)
    ap.add_argument("--layout", default=HF_ATLAS_LAYOUT, help="GCS subdir prefix ({bucket}/{layout}/{sid}/...).")
    ap.add_argument("--run-level-offset", type=int, default=DEFAULT_RUN_LEVEL_OFFSET, help="Pyramid offset above base_coord_level (0=native, 1=2x coarse).")
    ap.add_argument("--z-ray-stride", type=int, default=DEFAULT_Z_RAY_STRIDE, help="Z-slice stride in run_level voxels.")
    ap.add_argument("--slab-z-voxels", type=int, default=DEFAULT_SLAB_Z_VOXELS, help="Z-slab thickness in run_level voxels.")
    ap.add_argument("--slab-overlap-frac", type=float, default=DEFAULT_SLAB_OVERLAP_FRAC, help="Fractional Z overlap between adjacent slabs.")
    ap.add_argument("--slab-workers", type=int, default=1, help="Parallel Z-slab worker processes per scroll (default 1).")
    ap.add_argument("--z-range-json", default="", help="Optional JSON dict (or path) mapping scroll_id -> [z0, z1] in run_level coords.")
    ap.add_argument("--geometry-only", action="store_true", default=True, help="Strictly enforced True.")
    args = ap.parse_args()

    if args.run_level_offset < 0:
        raise ValueError(f"--run-level-offset must be >= 0, got {args.run_level_offset}")
    layout_clean = args.layout.strip("/") or HF_ATLAS_LAYOUT
    z_range_map = _parse_z_range_json(args.z_range_json)

    if args.build_hf_manifest is not None:
        m = build_hf_dataset_manifest(args.build_hf_manifest)
        print(f"Wrote {len(m['scrolls'])} entries -> {args.build_hf_manifest}")
        return 0

    fb = None if args.fallback_provisioning_model == "none" else args.fallback_provisioning_model
    plan = compute_budget_plan(
        num_vms=args.num_vms,
        machine_type=args.machine_type,
        budget_usd=args.budget_usd,
        max_vm_hours=args.max_vm_hours,
        workers_per_vm=args.workers_per_vm,
        boot_disk_gb=args.boot_disk_gb,
        provisioning_model=args.provisioning_model,
        fallback_provisioning_model=fb,
        include_ct_only=not args.no_ct_only,
    )
    plan["layout"] = layout_clean
    plan["max_ram_gb"] = float(args.max_ram_gb)
    plan["run_level_offset"] = int(args.run_level_offset)
    plan["z_ray_stride"] = int(args.z_ray_stride)
    plan["slab_z_voxels"] = int(args.slab_z_voxels)
    plan["slab_overlap_frac"] = float(args.slab_overlap_frac)
    plan["z_range_json"] = args.z_range_json.strip()
    bundle_uri = f"{args.bucket.rstrip('/')}/{layout_clean}/_bootstrap/recto_snap_bundle.tar.gz"

    if args.write_resume_script is not None:
        sh0 = plan["shards"][0]
        args.write_resume_script.parent.mkdir(parents=True, exist_ok=True)
        args.write_resume_script.write_text(
            render_resume_worker_script(
                project=args.project,
                bucket=args.bucket,
                vm_name=sh0["vm_name"],
                vm_zone=sh0["zone"],
                scrolls=sh0["scrolls"],
                max_vm_hours=plan["hard_vm_max_hours"],
                bundle_gcs_url=bundle_uri,
                workers_per_vm=args.workers_per_vm,
                max_ram_gb=args.max_ram_gb,
                layout=layout_clean,
                run_level_offset=args.run_level_offset,
                z_ray_stride=args.z_ray_stride,
                slab_z_voxels=args.slab_z_voxels,
                slab_overlap_frac=args.slab_overlap_frac,
                z_range_json=args.z_range_json,
            )
        )
        args.write_resume_script.chmod(0o755)
        print(json.dumps({"wrote_resume_script": str(args.write_resume_script), "vm": sh0["vm_name"], "zone": sh0["zone"], "n_scrolls": len(sh0["scrolls"]), "layout": layout_clean, "gcloud_invoked": False}, indent=2))
        return 0

    if args.write_startup_scripts is not None:
        paths = write_startup_scripts(
            plan,
            out_dir=args.write_startup_scripts,
            project=args.project,
            bucket=args.bucket,
            bundle_gcs_url=bundle_uri,
        )
        print(json.dumps({"wrote": [str(p) for p in paths], "layout": layout_clean, "gcloud_invoked": False}, indent=2))
        return 0

    if args.emit_startup_script:
        sh0 = plan["shards"][0]
        print(
            render_startup_script(
                project=args.project,
                bucket=args.bucket,
                vm_name=sh0["vm_name"],
                vm_zone=sh0["zone"],
                scrolls=sh0["scrolls"],
                max_vm_hours=plan["hard_vm_max_hours"],
                bundle_gcs_url=bundle_uri,
                workers_per_vm=args.workers_per_vm,
                max_ram_gb=args.max_ram_gb,
                layout=layout_clean,
                run_level_offset=args.run_level_offset,
                z_ray_stride=args.z_ray_stride,
                slab_z_voxels=args.slab_z_voxels,
                slab_overlap_frac=args.slab_overlap_frac,
                z_range_json=args.z_range_json,
            )
        )
        return 0

    if args.worker:
        scroll_list = [s.strip() for s in args.scrolls.split(",") if s.strip()]
        if not scroll_list:
            raise ValueError("--worker requires --scrolls")
        return run_worker_shard(
            scrolls=scroll_list,
            bucket=args.bucket,
            work_dir=args.work_dir,
            max_ram_gb=args.max_ram_gb,
            geometry_only=bool(args.geometry_only),
            workers_per_vm=args.workers_per_vm,
            layout=layout_clean,
            run_level_offset=args.run_level_offset,
            z_ray_stride=args.z_ray_stride,
            slab_z_voxels=args.slab_z_voxels,
            slab_overlap_frac=args.slab_overlap_frac,
            z_range_map=z_range_map,
            slab_workers=args.slab_workers,
        )

    # Default / --dry-run: NEVER call gcloud
    startup_dir = str(args.write_startup_scripts) if args.write_startup_scripts else "/tmp/sfv6_startups"
    cmds = render_gcloud_commands(
        plan, project=args.project, bucket=args.bucket, bundle_gcs_url=bundle_uri, startup_dir=startup_dir
    )
    output = {
        "mode": "dry_run",
        "gcloud_invoked": False,
        "geometry_only_enforced": True,
        "plan": plan,
        "setup_commands": cmds["setup_commands"],
        "gcloud_commands_preview": cmds["create_commands"],
        "standard_fallback_commands_preview": cmds["standard_fallback_commands"],
    }
    print(json.dumps(output, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
