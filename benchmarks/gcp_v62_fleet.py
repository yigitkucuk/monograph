"""GCP Spot fleet startup generator, VM worker, manifest tracker, and download verifier for ScrollFoliate v6.2.

Design constraints:
- ZERO ``gcloud`` CLI calls are executed or spawned by Python in this module.
  All local GCP operations are run manually (or by the operator) outside Python.
  Generated bash startup scripts run on the remote Spot VM and perform GCS
  transfer + VM self-deletion on completion or timeout.
- ``geometry_only=True`` is hardcoded for every scroll (zero ink detection).
- Supports Wave 1 (4-hero native global-K12) and Wave 2 (prioritized ATLAS-15k
  multi-scroll queues), keeping aggregate active vCPUs <= 32 (4 x c2d-highmem-8).
- Handles macOS ``gcloud storage cp`` ``*.tar.xz_.gstmp`` downloads strictly by
  verifying exact SHA256 against GCS ``SHA256SUMS`` BEFORE renaming & extracting.

Usage:
    # Preview Wave 1 plan & write startup scripts:
    python benchmarks/gcp_v62_fleet.py \\
        --write-wave1-scripts /Users/yigitkucuk/Documents/marrow/.vesuvius-cache/community_eval/sfv62_startups \\
        --code-tarball v62_code_bundle.tar.gz

    # Preview Wave 2 plan & write startup scripts:
    python benchmarks/gcp_v62_fleet.py \\
        --write-wave2-scripts /Users/yigitkucuk/Documents/marrow/.vesuvius-cache/community_eval/sfv62_startups \\
        --code-tarball v62_code_bundle.tar.gz \\
        --scrolls PHerc0125,PHerc0191,PHerc0211,PHerc0257,PHerc0268,PHerc0358,PHerc0800,PHerc0813

    # Verify downloaded archives (incl. *.tar.xz_.gstmp SHA256-gated rename) & extract:
    python benchmarks/gcp_v62_fleet.py \\
        --verify-downloads /Users/yigitkucuk/Documents/marrow/.vesuvius-cache/community_eval/atlas_v62_downloads
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shlex
import shutil
import subprocess
import sys
import tarfile
import time
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path
from typing import Any

DEFAULT_PROJECT = "vesuvius-atlas-2026"
DEFAULT_BUCKET = "gs://vesuvius-atlas-2026-scrolls"
CODE_PREFIX = "v62_code"
WAVE1_PREFIX = "v62"
WAVE2_PREFIX = "v62_atlas15k"

DEFAULT_ZONES = ("us-east1-b", "us-east1-c", "us-east1-d")
GLOBAL_CPU_QUOTA = 32
DEFAULT_MACHINE_TYPE = "c2d-highmem-8"
FALLBACK_MACHINE_TYPES = ("n2-highmem-8", "c2d-standard-8")
DEFAULT_BOOT_DISK_GB = 200
DEFAULT_SWAP_GB = 32
DEFAULT_MAX_RUN_DURATION = "5h"
DEFAULT_WATCHDOG_SECS = 17400  # 4h50m < 5h hard GCP cap for clean log upload & self-delete
DEFAULT_CHUNK_CACHE_BYTES = 512 * 1024 * 1024
DEFAULT_MAX_WORKERS = 8
S3_BUCKET_PREFIX = "s3://vesuvius-challenge-open-data/"

MACHINE_VCPUS: dict[str, int] = {
    "c2d-highmem-8": 8,
    "n2-highmem-8": 8,
    "c2d-standard-8": 8,
    "c2d-highmem-16": 16,
    "n2-highmem-16": 16,
}
MACHINE_RAM_GB: dict[str, int] = {
    "c2d-highmem-8": 64,
    "n2-highmem-8": 64,
    "c2d-standard-8": 32,
    "c2d-highmem-16": 128,
    "n2-highmem-16": 128,
}
MACHINE_SPOT_USD_HR: dict[str, float] = {
    "c2d-highmem-8": 0.10,
    "n2-highmem-8": 0.11,
    "c2d-standard-8": 0.085,
    "c2d-highmem-16": 0.20,
    "n2-highmem-16": 0.22,
}

REQUIRED_PIP_PACKAGES = (
    "numpy",
    "scipy",
    "scikit-image",
    "tifffile",
    "zarr",
    "numcodecs",
    "requests",
    "huggingface_hub",
    "pyarrow",
    "Pillow",
)


@dataclass(frozen=True)
class ScrollJobSpec:
    scroll: str
    run_level: int | None = None  # None = auto base_coord_level (m7 level or L2/L0)
    z_range: tuple[int, int] | None = None
    dz_stride: int | None = None
    subdivide_z: bool = True
    band_r: int | None = None
    min_cert: int = 90
    volume_id: str | None = None
    voxel_um_override: float | None = None
    ct_zarr_override: str | None = None
    m7_zarr_override: str | None = None
    gcs_prefix: str | None = None  # None = inherit parent VMJobSpec.gcs_prefix
    geometry_only: bool = True

    def __post_init__(self) -> None:
        if not self.geometry_only:
            raise ValueError(f"ScrollJobSpec({self.scroll}): geometry_only must be True")
        if self.z_range is not None:
            z0, z1 = int(self.z_range[0]), int(self.z_range[1])
            if z1 <= z0:
                raise ValueError(f"Invalid z_range for {self.scroll}: {self.z_range}")


@dataclass(frozen=True)
class VMJobSpec:
    vm_name: str
    zone: str
    wave: str  # "wave1" or "wave2"
    gcs_prefix: str
    machine_type: str
    scroll_jobs: tuple[ScrollJobSpec, ...]
    boot_disk_gb: int = DEFAULT_BOOT_DISK_GB
    max_run_duration: str = DEFAULT_MAX_RUN_DURATION
    watchdog_secs: int = DEFAULT_WATCHDOG_SECS
    max_ram_gb: float = 48.0
    max_workers: int = DEFAULT_MAX_WORKERS
    provisioning_model: str = "SPOT"
    boot_disk_type: str = "pd-balanced"
    extra_cli_args: tuple[str, ...] = field(default_factory=tuple)

    def __post_init__(self) -> None:
        if self.machine_type not in MACHINE_VCPUS:
            raise ValueError(f"Unsupported machine_type {self.machine_type!r}; choose from {sorted(MACHINE_VCPUS)}")
        if not self.scroll_jobs:
            raise ValueError(f"VMJobSpec({self.vm_name}) requires at least one scroll job")
        for sj in self.scroll_jobs:
            if not sj.geometry_only:
                raise ValueError(f"VMJobSpec({self.vm_name}): geometry_only must be True for {sj.scroll}")


WAVE1_SPECS: tuple[VMJobSpec, ...] = (
    VMJobSpec(
        vm_name="sfv62-p139",
        zone="us-east1-b",
        wave="wave1",
        gcs_prefix=WAVE1_PREFIX,
        machine_type=DEFAULT_MACHINE_TYPE,
        scroll_jobs=(ScrollJobSpec("PHerc0139", run_level=0, z_range=(3072, 7936), subdivide_z=True),),
    ),
    VMJobSpec(
        vm_name="sfv62-p4",
        zone="us-east1-c",
        wave="wave1",
        gcs_prefix=WAVE1_PREFIX,
        machine_type=DEFAULT_MACHINE_TYPE,
        scroll_jobs=(ScrollJobSpec("PHercParis4", run_level=2, z_range=(13568, 16256), dz_stride=4, subdivide_z=True),),
    ),
    VMJobSpec(
        vm_name="sfv62-0332",
        zone="us-east1-d",
        wave="wave1",
        gcs_prefix=WAVE1_PREFIX,
        machine_type=DEFAULT_MACHINE_TYPE,
        scroll_jobs=(ScrollJobSpec("PHerc0332", run_level=2, z_range=None, subdivide_z=True),),
    ),
    VMJobSpec(
        vm_name="sfv62-1451",
        zone="us-east1-b",
        wave="wave1",
        gcs_prefix=WAVE1_PREFIX,
        machine_type=DEFAULT_MACHINE_TYPE,
        scroll_jobs=(ScrollJobSpec("PHerc1451", run_level=2, z_range=None, subdivide_z=True),),
    ),
)


# Prioritized 15 ATLAS-15k Wave 2 scrolls from #523 (10/10 HerculeX-10 + 5 high-count extras).
# PHerc0814 explicitly pins scan 20250804134230 (L0, 9.362 um) to match ATLAS-15k verbatim
# (SCROLL_CATALOG.primary_volume_id defaults to 20260309142202 L2).
WAVE2_ATLAS15K_JOBS: tuple[ScrollJobSpec, ...] = (
    # Tier 0 — All 10 HerculeX-10 H2H scrolls (eligible GP, geometry_only=True, L0)
    ScrollJobSpec("PHerc0800", run_level=0, volume_id="20250521135224", subdivide_z=True),
    ScrollJobSpec("PHerc1447", run_level=0, volume_id="20250521151220", subdivide_z=True),
    ScrollJobSpec("PHerc1203", run_level=0, volume_id="20250820131727", subdivide_z=True),
    ScrollJobSpec("PHerc1545", run_level=0, volume_id="20250821151648", subdivide_z=True),
    ScrollJobSpec("PHerc0826", run_level=0, volume_id="20250821151701", subdivide_z=True),
    ScrollJobSpec("PHerc0813", run_level=0, volume_id="20250821151723", subdivide_z=True),
    ScrollJobSpec("PHerc0211", run_level=0, volume_id="20250821151803", subdivide_z=True),
    ScrollJobSpec("PHerc0358", run_level=0, volume_id="20250821151737", subdivide_z=True),
    ScrollJobSpec("PHerc0191", run_level=0, volume_id="20250821151635", subdivide_z=True),
    ScrollJobSpec("PHerc0257", run_level=0, volume_id="20250821151750", subdivide_z=True),
    # Tier 1 — 5 high-count direct-match extras (PHerc0139 is already in Wave 1)
    ScrollJobSpec("PHerc0175A", run_level=0, volume_id="20250521115057", subdivide_z=True),
    ScrollJobSpec("PHerc0306B", run_level=0, volume_id="20250521133212", subdivide_z=True),
    ScrollJobSpec("PHerc0125", run_level=0, volume_id="20250821151825", subdivide_z=True),
    ScrollJobSpec("PHerc1218", run_level=0, volume_id="20250521120456", subdivide_z=True),
    ScrollJobSpec(
        "PHerc0814",
        run_level=0,
        volume_id="20250804134230",
        voxel_um_override=9.362,
        ct_zarr_override=f"{S3_BUCKET_PREFIX}PHerc0814/volumes/20250804134230-9.362um-1.2m-113keV-masked-fast-q1-c64-v0.3.2.vcd3d.zarr/",
        m7_zarr_override=f"{S3_BUCKET_PREFIX}PHerc0814/representations/predictions/surfaces/20250804134230-surface-20260413222639-surface-m7-L0-th0.2-fast-q1-c64-v0.3.2.vcd3d.zarr/",
        subdivide_z=True,
    ),
)
WAVE2_ATLAS15K_BY_SCROLL: dict[str, ScrollJobSpec] = {j.scroll: j for j in WAVE2_ATLAS15K_JOBS}

# Unified pipelined 4-VM 32/32-vCPU fleet (#560): 4 Wave-1 heroes -> 15 ATLAS-15k scrolls
# without waiting for a Wave-2 cold boot. Each ScrollJobSpec pins its own GCS prefix.
UNIFIED_FLEET_SPECS: tuple[VMJobSpec, ...] = (
    VMJobSpec(
        vm_name="sfv62-w1",
        zone="us-east1-b",
        wave="unified",
        gcs_prefix=WAVE1_PREFIX,
        machine_type=DEFAULT_MACHINE_TYPE,
        scroll_jobs=(
            ScrollJobSpec("PHerc0139", run_level=0, z_range=(3072, 7936), subdivide_z=True, gcs_prefix=WAVE1_PREFIX),
            replace(WAVE2_ATLAS15K_BY_SCROLL["PHerc0800"], gcs_prefix=WAVE2_PREFIX),
            replace(WAVE2_ATLAS15K_BY_SCROLL["PHerc1447"], gcs_prefix=WAVE2_PREFIX),
            replace(WAVE2_ATLAS15K_BY_SCROLL["PHerc1203"], gcs_prefix=WAVE2_PREFIX),
        ),
    ),
    VMJobSpec(
        vm_name="sfv62-w2",
        zone="us-east1-c",
        wave="unified",
        gcs_prefix=WAVE1_PREFIX,
        machine_type=DEFAULT_MACHINE_TYPE,
        scroll_jobs=(
            ScrollJobSpec("PHercParis4", run_level=2, z_range=(13568, 16256), dz_stride=4, subdivide_z=True, gcs_prefix=WAVE1_PREFIX),
            replace(WAVE2_ATLAS15K_BY_SCROLL["PHerc1545"], gcs_prefix=WAVE2_PREFIX),
            replace(WAVE2_ATLAS15K_BY_SCROLL["PHerc0826"], gcs_prefix=WAVE2_PREFIX),
            replace(WAVE2_ATLAS15K_BY_SCROLL["PHerc0813"], gcs_prefix=WAVE2_PREFIX),
        ),
    ),
    VMJobSpec(
        vm_name="sfv62-w3",
        zone="us-east1-d",
        wave="unified",
        gcs_prefix=WAVE1_PREFIX,
        machine_type=DEFAULT_MACHINE_TYPE,
        scroll_jobs=(
            ScrollJobSpec("PHerc0332", run_level=2, z_range=None, subdivide_z=True, gcs_prefix=WAVE1_PREFIX),
            replace(WAVE2_ATLAS15K_BY_SCROLL["PHerc0211"], gcs_prefix=WAVE2_PREFIX),
            replace(WAVE2_ATLAS15K_BY_SCROLL["PHerc0358"], gcs_prefix=WAVE2_PREFIX),
            replace(WAVE2_ATLAS15K_BY_SCROLL["PHerc0191"], gcs_prefix=WAVE2_PREFIX),
            replace(WAVE2_ATLAS15K_BY_SCROLL["PHerc0257"], gcs_prefix=WAVE2_PREFIX),
        ),
    ),
    VMJobSpec(
        vm_name="sfv62-w4",
        zone="us-east1-b",
        wave="unified",
        gcs_prefix=WAVE1_PREFIX,
        machine_type=DEFAULT_MACHINE_TYPE,
        scroll_jobs=(
            ScrollJobSpec("PHerc1451", run_level=2, z_range=None, subdivide_z=True, gcs_prefix=WAVE1_PREFIX),
            replace(WAVE2_ATLAS15K_BY_SCROLL["PHerc0175A"], gcs_prefix=WAVE2_PREFIX),
            replace(WAVE2_ATLAS15K_BY_SCROLL["PHerc0306B"], gcs_prefix=WAVE2_PREFIX),
            replace(WAVE2_ATLAS15K_BY_SCROLL["PHerc0125"], gcs_prefix=WAVE2_PREFIX),
            replace(WAVE2_ATLAS15K_BY_SCROLL["PHerc1218"], gcs_prefix=WAVE2_PREFIX),
            replace(WAVE2_ATLAS15K_BY_SCROLL["PHerc0814"], gcs_prefix=WAVE2_PREFIX),
        ),
    ),
)

# 2 x c2d-highmem-16 Turbo Relaunch Fleet (#600): 32/32 vCPUs, 128 GB RAM each (0 swap),
# max_run_duration=10h (watchdog=35400s), max_workers=16, max_ram_gb=96.0, non-reserved
# #582 Z-spans for all 10/10 HerculeX-10 scrolls. Every job auto-skips if .complete.json
# already exists in GCS (preserving anything finished by w1..w4 or m4-steal-v62).
TURBO_RELAUNCH_SPECS: tuple[VMJobSpec, ...] = (
    VMJobSpec(
        vm_name="sfv62-t1",
        zone="us-east1-b",
        wave="turbo_relaunch",
        gcs_prefix=WAVE1_PREFIX,
        machine_type="c2d-highmem-16",
        boot_disk_gb=200,
        max_run_duration="10h",
        watchdog_secs=35400,
        max_ram_gb=96.0,
        max_workers=16,
        scroll_jobs=(
            ScrollJobSpec("PHerc0139", run_level=0, z_range=(3072, 7936), subdivide_z=True, gcs_prefix=WAVE1_PREFIX),
            ScrollJobSpec("PHerc0332", run_level=2, z_range=None, dz_stride=12, subdivide_z=True, gcs_prefix=WAVE1_PREFIX),
            replace(WAVE2_ATLAS15K_BY_SCROLL["PHerc0800"], z_range=(4352, 16320), gcs_prefix=WAVE2_PREFIX),
            replace(WAVE2_ATLAS15K_BY_SCROLL["PHerc1447"], z_range=(4352, 16160), gcs_prefix=WAVE2_PREFIX),
            replace(WAVE2_ATLAS15K_BY_SCROLL["PHerc1203"], z_range=(4224, 12736), gcs_prefix=WAVE2_PREFIX),
            replace(WAVE2_ATLAS15K_BY_SCROLL["PHerc0211"], z_range=(4352, 9488), gcs_prefix=WAVE2_PREFIX),
            replace(WAVE2_ATLAS15K_BY_SCROLL["PHerc0358"], z_range=(3456, 9900), gcs_prefix=WAVE2_PREFIX),
        ),
    ),
    VMJobSpec(
        vm_name="sfv62-t2",
        zone="us-east1-c",
        wave="turbo_relaunch",
        gcs_prefix=WAVE1_PREFIX,
        machine_type="c2d-highmem-16",
        boot_disk_gb=200,
        max_run_duration="10h",
        watchdog_secs=35400,
        max_ram_gb=96.0,
        max_workers=16,
        scroll_jobs=(
            ScrollJobSpec("PHercParis4", run_level=2, z_range=(13568, 16256), dz_stride=6, subdivide_z=True, gcs_prefix=WAVE1_PREFIX),
            ScrollJobSpec("PHerc1451", run_level=2, z_range=None, dz_stride=12, subdivide_z=True, gcs_prefix=WAVE1_PREFIX),
            replace(WAVE2_ATLAS15K_BY_SCROLL["PHerc1545"], z_range=(4480, 14080), gcs_prefix=WAVE2_PREFIX),
            replace(WAVE2_ATLAS15K_BY_SCROLL["PHerc0826"], z_range=(2816, 11392), gcs_prefix=WAVE2_PREFIX),
            replace(WAVE2_ATLAS15K_BY_SCROLL["PHerc0813"], z_range=(4352, 11440), gcs_prefix=WAVE2_PREFIX),
            replace(WAVE2_ATLAS15K_BY_SCROLL["PHerc0191"], z_range=(4096, 11072), gcs_prefix=WAVE2_PREFIX),
            replace(WAVE2_ATLAS15K_BY_SCROLL["PHerc0257"], z_range=(5632, 12768), gcs_prefix=WAVE2_PREFIX),
        ),
    ),
)


# 2 x STANDARD c2d-highmem-16 Turbo-2 Fleet (#614): 32/32 vCPUs, 128 GB RAM each (0 swap),
# 200 GB pd-standard each (avoids SSD_TOTAL_GB=500 cap), max_run_duration=10h (watchdog=35400s),
# max_workers=15 (matching uncapped cpu_workers on 16-vCPU VM), max_ram_gb=96.0.
# Pairs with v62_code_bundle_turbo2.tar.gz (Pass-3 coarsen cap <= 36,000 + Stage-2 telemetry).
TURBO2_SPECS: tuple[VMJobSpec, ...] = (
    VMJobSpec(
        vm_name="sfv62-u1",
        zone="us-east1-b",
        wave="turbo2",
        gcs_prefix=WAVE1_PREFIX,
        machine_type="c2d-highmem-16",
        boot_disk_gb=200,
        boot_disk_type="pd-standard",
        provisioning_model="STANDARD",
        max_run_duration="10h",
        watchdog_secs=35400,
        max_ram_gb=96.0,
        max_workers=15,
        scroll_jobs=(
            ScrollJobSpec("PHerc0139", run_level=0, z_range=(3072, 7936), dz_stride=8, subdivide_z=True, gcs_prefix=WAVE1_PREFIX),
            ScrollJobSpec("PHerc0332", run_level=2, z_range=None, dz_stride=12, subdivide_z=True, gcs_prefix=WAVE1_PREFIX),
            replace(WAVE2_ATLAS15K_BY_SCROLL["PHerc0800"], z_range=(4352, 16320), dz_stride=16, subdivide_z=True, gcs_prefix=WAVE2_PREFIX),
            replace(WAVE2_ATLAS15K_BY_SCROLL["PHerc1447"], z_range=(4352, 16160), dz_stride=16, subdivide_z=True, gcs_prefix=WAVE2_PREFIX),
            replace(WAVE2_ATLAS15K_BY_SCROLL["PHerc1203"], z_range=(4224, 12736), dz_stride=16, subdivide_z=True, gcs_prefix=WAVE2_PREFIX),
            replace(WAVE2_ATLAS15K_BY_SCROLL["PHerc0211"], z_range=(4352, 9488), dz_stride=16, subdivide_z=True, gcs_prefix=WAVE2_PREFIX),
            replace(WAVE2_ATLAS15K_BY_SCROLL["PHerc0358"], z_range=(3456, 9900), dz_stride=16, subdivide_z=True, gcs_prefix=WAVE2_PREFIX),
        ),
    ),
    VMJobSpec(
        vm_name="sfv62-u2",
        zone="us-east1-c",
        wave="turbo2",
        gcs_prefix=WAVE1_PREFIX,
        machine_type="c2d-highmem-16",
        boot_disk_gb=200,
        boot_disk_type="pd-standard",
        provisioning_model="STANDARD",
        max_run_duration="10h",
        watchdog_secs=35400,
        max_ram_gb=96.0,
        max_workers=15,
        scroll_jobs=(
            ScrollJobSpec("PHercParis4", run_level=2, z_range=(13568, 16256), dz_stride=8, subdivide_z=True, gcs_prefix=WAVE1_PREFIX),
            ScrollJobSpec("PHerc1451", run_level=2, z_range=None, dz_stride=12, subdivide_z=True, gcs_prefix=WAVE1_PREFIX),
            replace(WAVE2_ATLAS15K_BY_SCROLL["PHerc1545"], z_range=(4480, 14080), dz_stride=16, subdivide_z=True, gcs_prefix=WAVE2_PREFIX),
            replace(WAVE2_ATLAS15K_BY_SCROLL["PHerc0826"], z_range=(2816, 11392), dz_stride=16, subdivide_z=True, gcs_prefix=WAVE2_PREFIX),
            replace(WAVE2_ATLAS15K_BY_SCROLL["PHerc0813"], z_range=(4352, 11440), dz_stride=16, subdivide_z=True, gcs_prefix=WAVE2_PREFIX),
            replace(WAVE2_ATLAS15K_BY_SCROLL["PHerc0191"], z_range=(4096, 11072), dz_stride=16, subdivide_z=True, gcs_prefix=WAVE2_PREFIX),
            replace(WAVE2_ATLAS15K_BY_SCROLL["PHerc0257"], z_range=(5632, 12768), dz_stride=16, subdivide_z=True, gcs_prefix=WAVE2_PREFIX),
        ),
    ),
)


def check_fleet_quota(vm_specs: list[VMJobSpec] | tuple[VMJobSpec, ...]) -> dict[str, Any]:
    """Validate total fleet vCPUs against project global quota (CPUS_ALL_REGIONS = 32)."""
    total_vcpus = sum(MACHINE_VCPUS[v.machine_type] for v in vm_specs)
    total_ram_gb = sum(MACHINE_RAM_GB[v.machine_type] for v in vm_specs)
    est_usd_hr = sum(MACHINE_SPOT_USD_HR[v.machine_type] for v in vm_specs)
    ok = total_vcpus <= GLOBAL_CPU_QUOTA
    return {
        "vm_count": len(vm_specs),
        "total_vcpus": total_vcpus,
        "cpu_quota_limit": GLOBAL_CPU_QUOTA,
        "quota_ok": ok,
        "total_ram_gb": total_ram_gb,
        "est_spot_usd_hr": round(est_usd_hr, 3),
    }


def plan_wave2_vms(
    scrolls: list[str],
    *,
    max_vms: int = 4,
    scrolls_per_vm: int = 3,
    machine_type: str = DEFAULT_MACHINE_TYPE,
    zones: tuple[str, ...] = DEFAULT_ZONES,
    vm_prefix: str = "sfv62-a15k",
    dz_stride: int | None = None,
    z_range_map: dict[str, tuple[int, int]] | None = None,
    run_level_map: dict[str, int] | None = None,
    extra_cli_args: tuple[str, ...] = (),
) -> list[VMJobSpec]:
    """Queue prioritized ATLAS-15k scrolls across Spot VMs while honoring <= 32 vCPUs."""
    cleaned = [s.strip() for s in scrolls if s.strip()]
    if not cleaned:
        raise ValueError("Wave 2 requires at least one scroll")
    if max_vms < 1:
        raise ValueError("max_vms must be >= 1")
    vcpus_per_vm = MACHINE_VCPUS[machine_type]
    quota_max_vms = max(1, GLOBAL_CPU_QUOTA // vcpus_per_vm)
    eff_max_vms = min(max_vms, quota_max_vms)
    n_vms = min(eff_max_vms, max(1, (len(cleaned) + scrolls_per_vm - 1) // scrolls_per_vm))
    # Round-robin fill keeps queues balanced when scroll order is priority-ranked.
    buckets: list[list[str]] = [[] for _ in range(n_vms)]
    for idx, sid in enumerate(cleaned):
        buckets[idx % n_vms].append(sid)

    max_ram_gb = 48.0 if MACHINE_RAM_GB[machine_type] >= 64 else 24.0
    specs: list[VMJobSpec] = []
    for idx, queue in enumerate(buckets):
        jobs_list: list[ScrollJobSpec] = []
        for sid in queue:
            base = WAVE2_ATLAS15K_BY_SCROLL.get(sid)
            if base is not None:
                jobs_list.append(
                    replace(
                        base,
                        run_level=(run_level_map or {}).get(sid, base.run_level),
                        z_range=(z_range_map or {}).get(sid, base.z_range),
                        dz_stride=dz_stride if dz_stride is not None else base.dz_stride,
                        subdivide_z=True,
                        geometry_only=True,
                    )
                )
            else:
                jobs_list.append(
                    ScrollJobSpec(
                        scroll=sid,
                        run_level=(run_level_map or {}).get(sid),
                        z_range=(z_range_map or {}).get(sid),
                        dz_stride=dz_stride,
                        subdivide_z=True,
                        geometry_only=True,
                    )
                )
        jobs = tuple(jobs_list)
        specs.append(
            VMJobSpec(
                vm_name=f"{vm_prefix}-{idx:02d}",
                zone=zones[idx % len(zones)],
                wave="wave2",
                gcs_prefix=WAVE2_PREFIX,
                machine_type=machine_type,
                scroll_jobs=jobs,
                max_ram_gb=max_ram_gb,
                extra_cli_args=extra_cli_args,
            )
        )
    return specs


def render_vm_startup_script(
    spec: VMJobSpec,
    *,
    project: str = DEFAULT_PROJECT,
    bucket: str = DEFAULT_BUCKET,
    code_tarball: str = "v62_code_bundle.tar.gz",
    code_sha256: str = "",
    runner_mode: str = "auto",
) -> str:
    """Generate a self-contained bash startup script for a single GCP Spot VM.

    The script runs strictly on the remote VM:
    1. Installs OS deps (`gcc`, `g++`, `make`, `python3-venv`, `xz-utils`, etc.).
    2. Creates a 32 GiB swapfile for memory headroom.
    3. Fetches the code bundle from `gs://<bucket>/v62_code/<code_tarball>` (verifying SHA256 if given).
    4. Compiles `recto_snap/_native_core.so`.
    5. Runs each queued scroll sequentially using `global_k12` with `geometry_only=True`,
       computes `SHA256SUMS`, uploads `.tar.xz`, `stats.json`, `relative_windings.json`
       (when produced), and `.complete.json` to `gs://<bucket>/<gcs_prefix>/<scroll>/`.
    6. Uploads the VM log and self-deletes the VM via `gcloud compute instances delete "$(hostname)"`.
    """
    bucket_clean = bucket.rstrip("/")
    gcs_prefix = spec.gcs_prefix.strip("/")
    code_uri = f"{bucket_clean}/{CODE_PREFIX}/{code_tarball.lstrip('/')}"
    pip_pkgs = " ".join(REQUIRED_PIP_PACKAGES)
    jobs_payload = json.dumps([asdict(j) for j in spec.scroll_jobs], separators=(",", ":"))
    extra_args_json = json.dumps(list(spec.extra_cli_args), separators=(",", ":"))
    sha_check_block = ""
    if code_sha256.strip():
        expected = code_sha256.strip().lower()
        sha_check_block = (
            f'echo "{expected}  $WORKDIR/{code_tarball}" | sha256sum -c -\n'
        )
    scroll_names = " ".join(shlex.quote(j.scroll) for j in spec.scroll_jobs)

    return f"""#!/usr/bin/env bash
set -euo pipefail

export DEBIAN_FRONTEND=noninteractive
WORKDIR=/var/tmp/scrollfoliate_v62
JOBS_ROOT="$WORKDIR/jobs"
LOGFILE=/var/tmp/sfv62_worker.log
PROJECT={shlex.quote(project)}
BUCKET={shlex.quote(bucket_clean)}
GCS_PREFIX={shlex.quote(gcs_prefix)}
VM_NAME={shlex.quote(spec.vm_name)}
VM_ZONE={shlex.quote(spec.zone)}
MAX_SECS={int(spec.watchdog_secs)}
CODE_URI={shlex.quote(code_uri)}
CODE_TAR={shlex.quote(code_tarball)}
RUNNER_MODE={shlex.quote(runner_mode)}
MAX_RAM_GB={float(spec.max_ram_gb):.1f}

mkdir -p "$WORKDIR" "$JOBS_ROOT" /var/tmp/s3-cache
exec > >(tee -a "$LOGFILE") 2>&1

cleanup_and_delete() {{
  local rc=$?
  echo "[cleanup] rc=$rc uploading log for $VM_NAME at $(date -u +%Y-%m-%dT%H:%M:%SZ)"
  gcloud storage cp "$LOGFILE" "$BUCKET/$GCS_PREFIX/_logs/${{VM_NAME}}.log" --project="$PROJECT" --quiet || true
  echo "[watchdog] Self-deleting $(hostname) ($VM_ZONE) ..."
  gcloud compute instances delete "$(hostname)" --zone="$VM_ZONE" --project="$PROJECT" --quiet || sudo poweroff || true
}}
trap cleanup_and_delete EXIT

(
  sleep "$MAX_SECS"
  echo "[watchdog] Hit soft timeout (${{MAX_SECS}}s) before GCP max-run-duration — stopping workers!"
  pkill -TERM -f '[g]cp_v62_fleet.py --vm-worker' || true
  sleep 20
  gcloud storage cp "$LOGFILE" "$BUCKET/$GCS_PREFIX/_logs/${{VM_NAME}}.log" --project="$PROJECT" --quiet || true
  gcloud compute instances delete "$(hostname)" --zone="$VM_ZONE" --project="$PROJECT" --quiet || sudo poweroff || true
) &
WATCHDOG_PID=$!

echo "[bootstrap] Starting $VM_NAME ($VM_ZONE) wave={spec.wave} scrolls=({scroll_names}) at $(date -u +%Y-%m-%dT%H:%M:%SZ)"

if [ ! -f /var/tmp/swapfile ]; then
  echo "[bootstrap] Adding {DEFAULT_SWAP_GB} GiB swapfile ..."
  fallocate -l {DEFAULT_SWAP_GB}G /var/tmp/swapfile || true
  chmod 600 /var/tmp/swapfile || true
  mkswap /var/tmp/swapfile || true
  swapon /var/tmp/swapfile || true
  sysctl -w vm.swappiness=20 || true
fi

echo "[bootstrap] Installing OS packages & build toolchain ..."
apt-get update -qq
apt-get install -y -qq gcc g++ make python3-venv python3-dev xz-utils curl libgomp1 >/dev/null

python3 -m venv "$WORKDIR/venv"
source "$WORKDIR/venv/bin/activate"
pip install -q --prefer-binary {pip_pkgs} vc-delta3d || (pip install -q --prefer-binary {pip_pkgs} && (pip install -q --prefer-binary vc_delta3d || true))
python -c "import importlib.util, sys; ok = bool(importlib.util.find_spec('vc_delta3d') or importlib.util.find_spec('vc_delta3d_numcodecs')); print('[bootstrap] python=' + sys.version.split()[0] + ' vc_delta3d=' + str(ok)); sys.exit(0 if ok else 1)"

echo "[bootstrap] Fetching code bundle $CODE_URI ..."
gcloud storage cp "$CODE_URI" "$WORKDIR/$CODE_TAR" --project="$PROJECT" --quiet
{sha_check_block}tar -xzf "$WORKDIR/$CODE_TAR" -C "$WORKDIR"

REPO_ROOT="$WORKDIR/progress-prize"
if [ ! -d "$REPO_ROOT/recto_snap" ]; then
  if [ -d "$WORKDIR/recto_snap" ]; then
    REPO_ROOT="$WORKDIR"
  else
    echo "[error] Extracted code tarball missing recto_snap/ under $WORKDIR"
    exit 1
  fi
fi

echo "[bootstrap] Compiling native _native_core.so (-std=c99 -O3 -fno-math-errno -march=native -pthread) ..."
cd "$REPO_ROOT"
rm -f recto_snap/_native_core.so
gcc -std=c99 -O3 -fno-math-errno -march=native -pthread -shared -fPIC \\
  -Wall -Wextra -Werror -Wno-maybe-uninitialized \\
  recto_snap/_native_core.c -o recto_snap/_native_core.so -lm

export S3_CACHE_DIR=/var/tmp/s3-cache
export OMP_NUM_THREADS={int(spec.max_workers)}
export PYTHONPATH="$REPO_ROOT"

JOBS_JSON={shlex.quote(jobs_payload)}
EXTRA_ARGS_JSON={shlex.quote(extra_args_json)}
WORKER_PY="$REPO_ROOT/benchmarks/gcp_v62_fleet.py"
if [ ! -f "$WORKER_PY" ]; then
  WORKER_PY="$WORKDIR/gcp_v62_fleet.py"
fi

QUEUE_FAILURES=0
for SID in {scroll_names}; do
  DEST_PREFIX=$(python -c "import json, sys; j = [x for x in json.loads(sys.argv[1]) if x['scroll'] == sys.argv[2]]; print((j[0].get('gcs_prefix') or sys.argv[3]).strip('/'))" "$JOBS_JSON" "$SID" "$GCS_PREFIX")
  DEST_URI="$BUCKET/$DEST_PREFIX/$SID"
  if gcloud storage ls "$DEST_URI/.complete.json" --project="$PROJECT" --quiet >/dev/null 2>&1; then
    echo "[skip] $SID already has .complete.json at $DEST_URI"
    continue
  fi
  SCROLL_STAGE="$JOBS_ROOT/$SID"
  rm -rf "$SCROLL_STAGE"
  mkdir -p "$SCROLL_STAGE"

  echo "[run] $SID (prefix=$DEST_PREFIX, global_k12, geometry_only=True) starting at $(date -u +%Y-%m-%dT%H:%M:%SZ) ..."
  set +e
  python -u "$WORKER_PY" \\
    --vm-worker \\
    --scroll "$SID" \\
    --jobs-json "$JOBS_JSON" \\
    --extra-cli-args-json "$EXTRA_ARGS_JSON" \\
    --runner-mode "$RUNNER_MODE" \\
    --repo-root "$REPO_ROOT" \\
    --out-dir "$SCROLL_STAGE" \\
    --gcs-prefix "$DEST_PREFIX" \\
    --max-ram-gb "$MAX_RAM_GB" \\
    --max-workers {int(spec.max_workers)}
  W_RC=$?
  set -e

  if [ "$W_RC" -ne 0 ]; then
    echo "[error] $SID worker exited rc=$W_RC"
    if [ -f "$SCROLL_STAGE/${{SID}}.err" ]; then
      gcloud storage cp "$SCROLL_STAGE/${{SID}}.err" "$BUCKET/$DEST_PREFIX/_logs/${{SID}}.err" --project="$PROJECT" --quiet || true
    fi
    rm -rf "$SCROLL_STAGE" "/var/tmp/s3-cache/$SID"
    QUEUE_FAILURES=$((QUEUE_FAILURES + 1))
    continue
  fi

  echo "[upload] Uploading $SID artifacts to $DEST_URI ..."
  gcloud storage cp "$SCROLL_STAGE/${{SID}}-windings.tar.xz" "$DEST_URI/${{SID}}-windings.tar.xz" --project="$PROJECT" --quiet
  gcloud storage cp "$SCROLL_STAGE/SHA256SUMS" "$DEST_URI/SHA256SUMS" --project="$PROJECT" --quiet
  gcloud storage cp "$SCROLL_STAGE/stats.json" "$DEST_URI/stats.json" --project="$PROJECT" --quiet
  if [ -f "$SCROLL_STAGE/relative_windings.json" ]; then
    gcloud storage cp "$SCROLL_STAGE/relative_windings.json" "$DEST_URI/relative_windings.json" --project="$PROJECT" --quiet
  fi
  gcloud storage cp "$SCROLL_STAGE/.complete.json" "$DEST_URI/.complete.json" --project="$PROJECT" --quiet
  echo "[done] $SID uploaded cleanly at $(date -u +%Y-%m-%dT%H:%M:%SZ)"
  rm -rf "$SCROLL_STAGE" "/var/tmp/s3-cache/$SID"
done

kill "$WATCHDOG_PID" || true
echo "[bootstrap] Finished queue on $VM_NAME with failures=$QUEUE_FAILURES at $(date -u +%Y-%m-%dT%H:%M:%SZ)"
if [ "$QUEUE_FAILURES" -ne 0 ]; then
  exit 1
fi
"""


def render_create_command_preview(
    spec: VMJobSpec,
    *,
    startup_script_path: Path,
    project: str = DEFAULT_PROJECT,
    machine_type_override: str | None = None,
) -> str:
    """Format a reference `gcloud compute instances create` command string (NOT executed)."""
    mtype = machine_type_override or spec.machine_type
    return (
        "gcloud compute instances create "
        f"{spec.vm_name} "
        f"--project={project} "
        f"--zone={spec.zone} "
        f"--machine-type={mtype} "
        f"--provisioning-model={spec.provisioning_model} "
        "--instance-termination-action=DELETE "
        f"--max-run-duration={spec.max_run_duration} "
        f"--boot-disk-size={int(spec.boot_disk_gb)}GB "
        f"--boot-disk-type={spec.boot_disk_type} "
        "--image-family=ubuntu-2404-lts-amd64 "
        "--image-project=ubuntu-os-cloud "
        "--scopes=storage-rw,compute-rw "
        f"--metadata-from-file=startup-script={startup_script_path} "
        "--quiet"
    )


def write_startup_scripts(
    vm_specs: list[VMJobSpec] | tuple[VMJobSpec, ...],
    *,
    out_dir: Path,
    project: str = DEFAULT_PROJECT,
    bucket: str = DEFAULT_BUCKET,
    code_tarball: str = "v62_code_bundle.tar.gz",
    code_sha256: str = "",
    runner_mode: str = "auto",
) -> list[dict[str, Any]]:
    """Write per-VM startup scripts and return metadata + reference create commands."""
    out_dir.mkdir(parents=True, exist_ok=True)
    quota = check_fleet_quota(vm_specs)
    if not quota["quota_ok"]:
        raise ValueError(f"Fleet exceeds global CPU quota: {quota}")
    emitted: list[dict[str, Any]] = []
    for spec in vm_specs:
        script_path = out_dir / f"startup_{spec.vm_name}.sh"
        script_path.write_text(
            render_vm_startup_script(
                spec,
                project=project,
                bucket=bucket,
                code_tarball=code_tarball,
                code_sha256=code_sha256,
                runner_mode=runner_mode,
            ),
            encoding="utf-8",
        )
        script_path.chmod(0o755)
        emitted.append(
            {
                "vm_name": spec.vm_name,
                "zone": spec.zone,
                "wave": spec.wave,
                "gcs_prefix": spec.gcs_prefix,
                "machine_type": spec.machine_type,
                "scrolls": [j.scroll for j in spec.scroll_jobs],
                "scroll_prefixes": {j.scroll: (j.gcs_prefix or spec.gcs_prefix) for j in spec.scroll_jobs},
                "script_path": str(script_path),
                "create_command": render_create_command_preview(
                    spec, startup_script_path=script_path, project=project
                ),
            }
        )
    return emitted


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def parse_sha256sums(path: Path) -> dict[str, str]:
    """Parse standard GNU/BSD SHA256SUMS (`<hex>  <filename>`) into `{filename: hex}`."""
    out: dict[str, str] = {}
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        parts = line.split(None, 1)
        if len(parts) != 2:
            raise ValueError(f"Malformed SHA256SUMS line in {path}: {raw!r}")
        digest = parts[0].strip().lower()
        name = parts[1].strip().lstrip("*").strip()
        if len(digest) != 64 or not all(c in "0123456789abcdef" for c in digest):
            raise ValueError(f"Invalid SHA256 hex digest in {path}: {digest!r}")
        out[Path(name).name] = digest
    if not out:
        raise ValueError(f"No entries found in {path}")
    return out


def _safe_extract_tar_xz(tar_path: Path, dest_dir: Path) -> None:
    """Safely extract `.tar.xz` rejecting absolute paths and `..` path traversal."""
    dest_resolved = dest_dir.resolve()
    with tarfile.open(tar_path, mode="r:xz") as tf:
        for member in tf.getmembers():
            member_path = (dest_dir / member.name).resolve()
            if member.isabs() if hasattr(member, "isabs") else member.name.startswith("/"):
                raise ValueError(f"Refusing absolute tar member: {member.name!r}")
            try:
                member_path.relative_to(dest_resolved)
            except ValueError as exc:
                raise ValueError(f"Refusing escaping tar member: {member.name!r}") from exc
            if member.issym() or member.islnk():
                raise ValueError(f"Refusing link member in archive: {member.name!r}")
        tf.extractall(dest_dir)


def verify_and_extract_download(
    scroll_dir: Path,
    *,
    extract: bool = True,
    allow_gstmp_rename: bool = True,
) -> dict[str, Any]:
    """Verify SHA256SUMS (including macOS `*.tar.xz_.gstmp` quirk) and extract safely."""
    sha_file = scroll_dir / "SHA256SUMS"
    if not sha_file.is_file():
        return {"scroll_dir": str(scroll_dir), "status": "missing_sha256sums", "ok": False}

    expected = parse_sha256sums(sha_file)
    verified: dict[str, dict[str, Any]] = {}
    renamed: list[str] = []
    errors: list[str] = []

    for filename, exp_hash in expected.items():
        target = scroll_dir / filename
        candidate = target
        used_gstmp = False
        if not target.is_file():
            gstmp = scroll_dir / f"{filename}_.gstmp"
            if allow_gstmp_rename and gstmp.is_file():
                candidate = gstmp
                used_gstmp = True
            else:
                errors.append(f"missing:{filename}")
                continue
        got_hash = sha256_file(candidate)
        if got_hash != exp_hash:
            errors.append(f"sha_mismatch:{candidate.name}:{got_hash}!={exp_hash}")
            continue
        if used_gstmp:
            candidate.rename(target)
            renamed.append(f"{candidate.name}->{target.name}")
        verified[filename] = {
            "sha256": got_hash,
            "bytes": target.stat().st_size,
            "renamed_from_gstmp": used_gstmp,
        }

    ok = not errors
    extracted_path: str | None = None
    if ok and extract:
        archives = [fn for fn in expected if fn.endswith(".tar.xz")]
        for arch_name in archives:
            arch_path = scroll_dir / arch_name
            sid = arch_name.removesuffix("-windings.tar.xz").removesuffix(".tar.xz")
            cand_extracted = scroll_dir / sid
            if not cand_extracted.is_dir():
                _safe_extract_tar_xz(arch_path, scroll_dir)
            extracted_path = str(cand_extracted if cand_extracted.is_dir() else scroll_dir)

    return {
        "scroll_dir": str(scroll_dir),
        "ok": ok,
        "status": "verified" if ok else "failed",
        "renamed_gstmp": renamed,
        "verified_files": verified,
        "extracted_dir": extracted_path,
        "errors": errors,
    }


def _utc_now() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def load_manifest(path: Path) -> dict[str, Any]:
    if path.is_file():
        return json.loads(path.read_text(encoding="utf-8"))
    return {
        "schema_version": 1,
        "project": DEFAULT_PROJECT,
        "bucket": DEFAULT_BUCKET,
        "updated_utc": _utc_now(),
        "scrolls": {},
    }


def save_manifest(manifest: dict[str, Any], path: Path) -> None:
    manifest["updated_utc"] = _utc_now()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")


def register_vms_in_manifest(manifest: dict[str, Any], emitted_vms: list[dict[str, Any]], *, status: str = "planned") -> None:
    scrolls_map = manifest.setdefault("scrolls", {})
    for vm in emitted_vms:
        sp = vm.get("scroll_prefixes", {})
        for sid in vm["scrolls"]:
            eff_prefix = str(sp.get(sid) or vm["gcs_prefix"]).strip("/")
            prev = scrolls_map.get(sid, {})
            scrolls_map[sid] = {
                **prev,
                "scroll": sid,
                "wave": vm["wave"],
                "vm_name": vm["vm_name"],
                "zone": vm["zone"],
                "machine_type": vm["machine_type"],
                "gcs_prefix": eff_prefix,
                "gcs_uri": f"{manifest.get('bucket', DEFAULT_BUCKET).rstrip('/')}/{eff_prefix}/{sid}/",
                "status": prev.get("status", status) if status == "planned" else status,
                "updated_utc": _utc_now(),
            }


def update_manifest_from_ls_json(manifest: dict[str, Any], ls_json_path: Path, *, gcs_prefix: str) -> int:
    """Update manifest completion entries using saved output of `gcloud storage ls --json`."""
    raw = json.loads(ls_json_path.read_text(encoding="utf-8"))
    items = raw if isinstance(raw, list) else raw.get("items", [])
    scrolls_map = manifest.setdefault("scrolls", {})
    prefix_tok = f"/{gcs_prefix.strip('/')}/"
    updated = 0
    for item in items:
        url = str(item.get("url") or item.get("name") or "")
        if not url.endswith("/.complete.json") or prefix_tok not in url:
            continue
        tail = url.split(prefix_tok, 1)[1]
        sid = tail.split("/", 1)[0]
        if not sid or sid.startswith("_"):
            continue
        rec = scrolls_map.setdefault(sid, {"scroll": sid, "gcs_prefix": gcs_prefix.strip("/")})
        if rec.get("status") != "verified":
            rec["status"] = "complete_in_gcs"
        rec["gcs_complete_uri"] = url
        rec["updated_utc"] = _utc_now()
        updated += 1
    return updated


def _run_vm_worker(args: argparse.Namespace) -> int:
    """Execute one scroll on the remote Spot VM (`geometry_only=True`, zero `gcloud` calls)."""
    import inspect
    import traceback

    jobs_raw = json.loads(args.jobs_json)
    job_dict = next((j for j in jobs_raw if j.get("scroll") == args.scroll), None)
    if job_dict is None:
        raise ValueError(f"Scroll {args.scroll!r} not found in --jobs-json")
    job = ScrollJobSpec(
        scroll=str(job_dict["scroll"]),
        run_level=int(job_dict["run_level"]) if job_dict.get("run_level") is not None else None,
        z_range=tuple(int(v) for v in job_dict["z_range"]) if job_dict.get("z_range") is not None else None,
        dz_stride=int(job_dict["dz_stride"]) if job_dict.get("dz_stride") is not None else None,
        subdivide_z=bool(job_dict.get("subdivide_z", True)),
        band_r=int(job_dict["band_r"]) if job_dict.get("band_r") is not None else None,
        min_cert=int(job_dict.get("min_cert", 90)),
        volume_id=str(job_dict["volume_id"]) if job_dict.get("volume_id") else None,
        voxel_um_override=float(job_dict["voxel_um_override"]) if job_dict.get("voxel_um_override") is not None else None,
        ct_zarr_override=str(job_dict["ct_zarr_override"]) if job_dict.get("ct_zarr_override") else None,
        m7_zarr_override=str(job_dict["m7_zarr_override"]) if job_dict.get("m7_zarr_override") else None,
        geometry_only=True,
    )
    if not job.geometry_only:
        raise RuntimeError("REFUSED: geometry_only must be True")

    repo_root = Path(args.repo_root).resolve()
    sys.path.insert(0, str(repo_root))

    out_dir = Path(args.out_dir).resolve()
    bundle_dir = out_dir / job.scroll
    bundle_dir.mkdir(parents=True, exist_ok=True)
    cache_root = Path(os.environ.get("S3_CACHE_DIR", "/var/tmp/s3-cache")) / job.scroll
    cache_root.mkdir(parents=True, exist_ok=True)
    err_path = out_dir / f"{job.scroll}.err"
    t0 = time.time()

    try:
        from recto_snap._standalone_io import S3ZarrClient  # type: ignore[import-not-found]
        from recto_snap.whole_scroll import (  # type: ignore[import-not-found]
            WholeScrollConfig,
            discover_scroll_bounds_and_umbilicus,
            export_whole_scroll_bundle,
            get_scroll_entry,
            unwrap_whole_scroll,
        )

        ws_entry = get_scroll_entry(job.scroll)
        eff_volume_id = job.volume_id or ws_entry.primary_volume_id
        if job.ct_zarr_override is not None:
            base_coord_level = int(job.run_level) if job.run_level is not None else 0
            eff_base_vox_um = float(job.voxel_um_override or ws_entry.voxel_um)
            ct_url = job.ct_zarr_override
            m7_url = job.m7_zarr_override
        else:
            if ws_entry.surface_m7_level is not None:
                base_coord_level = int(ws_entry.surface_m7_level)
            elif float(ws_entry.voxel_um) < 4.0:
                base_coord_level = 2
            else:
                base_coord_level = 0
            eff_base_vox_um = float(ws_entry.voxel_um)
            ct_url = ws_entry.ct_zarr or ws_entry.ct_vcd3d_zarr
            m7_url = ws_entry.surface_m7_zarr
        run_level = int(job.run_level) if job.run_level is not None else base_coord_level
        lv_off = run_level - base_coord_level
        if lv_off < 0:
            raise ValueError(f"run_level {run_level} < base_coord_level {base_coord_level} for {job.scroll}")
        coord_scale_to_base = float(1 << lv_off)
        if job.ct_zarr_override is not None:
            base_voxel_um = eff_base_vox_um
            atlas_voxel_um = eff_base_vox_um * float(1 << lv_off)
        else:
            base_voxel_um = eff_base_vox_um * float(1 << base_coord_level)
            atlas_voxel_um = eff_base_vox_um * float(1 << run_level)
        ct_source_kind = "vcd3d" if (ct_url and "vcd3d" in ct_url) else "zarr"

        extra_cli_args: list[str] = json.loads(args.extra_cli_args_json or "[]")
        mode = args.runner_mode
        if mode == "auto":
            mode = "cli" if extra_cli_args else "api"

        z_range_eff: list[int] | None = None
        if mode == "cli":
            cmd = [
                sys.executable,
                "-m",
                "recto_snap.cli",
                "whole-scroll",
                "--scroll",
                job.scroll,
                "--volume-id",
                eff_volume_id,
                "--global-k12",
                "--max-workers",
                str(int(getattr(args, "max_workers", DEFAULT_MAX_WORKERS))),
                "--level",
                str(run_level),
                "--out",
                str(bundle_dir),
                "--overwrite",
            ]
            if job.ct_zarr_override is not None:
                cmd.extend(["--ct", ct_url])
            if job.voxel_um_override is not None:
                cmd.extend(["--voxel-um", str(job.voxel_um_override)])
            if m7_url is not None and job.m7_zarr_override is not None:
                cmd.extend(["--sp", m7_url])
            if m7_url is None:
                cmd.append("--ct-only")
            if job.z_range is not None:
                z_range_eff = [int(job.z_range[0]), int(job.z_range[1])]
                ct_client = S3ZarrClient(
                    ct_url,
                    cache_dir=cache_root,
                    max_memory_bytes=2 * 1024 * 1024 * 1024,
                    disk_cache=False,
                    chunk_cache_bytes=DEFAULT_CHUNK_CACHE_BYTES,
                )
                sh_c = tuple(int(v) for v in ct_client.level_info(run_level).shape)
                z0_eff = max(0, min(sh_c[0] - 1, int(job.z_range[0])))
                z1_eff = max(z0_eff + 1, min(sh_c[0], int(job.z_range[1])))
                z_range_eff = [z0_eff, z1_eff]
                crop_lo = [0, 0, z0_eff]
                crop_hi = [int(sh_c[2]), int(sh_c[1]), z1_eff]
                cmd.extend(["--crop-lo", *(str(v) for v in crop_lo), "--crop-hi", *(str(v) for v in crop_hi)])
                if hasattr(ct_client, "clear_chunk_cache"):
                    ct_client.clear_chunk_cache()
            cmd.extend(extra_cli_args)
            print(f"[vm-worker] Running CLI: {' '.join(shlex.quote(x) for x in cmd)}", flush=True)
            cp = subprocess.run(cmd, check=True, text=True, capture_output=False)
            _ = cp
            stats_path_existing = bundle_dir / "stats.json"
            stats = json.loads(stats_path_existing.read_text(encoding="utf-8")) if stats_path_existing.is_file() else {}
            stats.setdefault("layout", args.gcs_prefix)
            stats.setdefault("engine", "global_k12")
            stats.setdefault("scroll", job.scroll)
            stats.setdefault("volume_id", eff_volume_id)
            stats.setdefault("run_level", run_level)
            stats.setdefault("run_level_offset", lv_off)
            stats.setdefault("base_coord_level", base_coord_level)
            stats.setdefault("coord_scale_to_base", coord_scale_to_base)
            stats.setdefault("atlas_voxel_um", round(atlas_voxel_um, 4))
            stats.setdefault("base_voxel_um", round(base_voxel_um, 4))
            stats.setdefault("z_range_run_level", z_range_eff)
            stats.setdefault("ct_source_kind", ct_source_kind)
            stats["geometry_only"] = True
            stats["ink_detection_performed"] = False
            stats["elapsed_s"] = round(time.time() - t0, 1)
        else:
            ct_client = S3ZarrClient(
                ct_url,
                cache_dir=cache_root,
                max_memory_bytes=2 * 1024 * 1024 * 1024,
                disk_cache=False,
                chunk_cache_bytes=DEFAULT_CHUNK_CACHE_BYTES,
            )
            sp_client = (
                S3ZarrClient(
                    m7_url,
                    cache_dir=cache_root,
                    max_memory_bytes=2 * 1024 * 1024 * 1024,
                    disk_cache=False,
                    chunk_cache_bytes=DEFAULT_CHUNK_CACHE_BYTES,
                )
                if m7_url
                else None
            )
            crop_lo_xyz: list[int] | None = None
            crop_hi_xyz: list[int] | None = None
            umb_override = None
            if job.z_range is not None:
                sh_c = tuple(int(v) for v in ct_client.level_info(run_level).shape)
                z0_eff = max(0, min(sh_c[0] - 1, int(job.z_range[0])))
                z1_eff = max(z0_eff + 1, min(sh_c[0], int(job.z_range[1])))
                z_range_eff = [z0_eff, z1_eff]
                if max(sh_c[1], sh_c[2]) >= 2048:
                    lo_d, hi_d, umb_disc, _ = discover_scroll_bounds_and_umbilicus(
                        ct_client,
                        sp_client,
                        c_lvl=run_level,
                        sh_c=sh_c,
                        sp_is_zarr=(sp_client is not None),
                        cat_entry=ws_entry,
                        max_workers=int(getattr(args, "max_workers", DEFAULT_MAX_WORKERS)),
                        volume_id=eff_volume_id,
                    )
                    crop_lo_xyz = [int(lo_d[0]), int(lo_d[1]), z0_eff]
                    crop_hi_xyz = [int(hi_d[0]), int(hi_d[1]), z1_eff]
                    umb_override = umb_disc
                else:
                    crop_lo_xyz = [0, 0, z0_eff]
                    crop_hi_xyz = [int(sh_c[2]), int(sh_c[1]), z1_eff]

            cfg_fields = set(inspect.signature(WholeScrollConfig).parameters)
            eff_max_workers = int(getattr(args, "max_workers", DEFAULT_MAX_WORKERS))
            cfg_kw: dict[str, Any] = {
                "voxel_um": atlas_voxel_um,
                "coord_scale_to_base": coord_scale_to_base,
                "ct_only_mode": (sp_client is None),
                "max_workers": eff_max_workers,
                "max_ram_gb": float(args.max_ram_gb),
                "geometry_only": True,
                "enforce_non_reserved": False,
                "use_native": True,
            }
            if "engine" in cfg_fields:
                cfg_kw["engine"] = "global_k12"
            if job.dz_stride is not None and "z_ray_stride" in cfg_fields:
                cfg_kw["z_ray_stride"] = int(job.dz_stride)
            if "subdivide_z" in cfg_fields:
                cfg_kw["subdivide_z"] = bool(job.subdivide_z)
            if job.band_r is not None and "band_r" in cfg_fields:
                cfg_kw["band_r"] = int(job.band_r)
            if "min_cert" in cfg_fields:
                cfg_kw["min_cert"] = float(job.min_cert)
            ws_cfg = WholeScrollConfig(**cfg_kw)

            unwrap_params = set(inspect.signature(unwrap_whole_scroll).parameters)
            unwrap_kw: dict[str, Any] = {
                "sp_source": sp_client,
                "scroll": job.scroll,
                "volume_id": eff_volume_id,
                "cfg": ws_cfg,
                "crop_lo_xyz": crop_lo_xyz,
                "crop_hi_xyz": crop_hi_xyz,
                "umbilicus_xyz": umb_override,
                "level": run_level,
                "purpose": "whole_scroll_geometry",
            }
            if "engine" in unwrap_params:
                unwrap_kw["engine"] = "global_k12"
            ws_res = unwrap_whole_scroll(ct_client, **unwrap_kw)
            exp_params = set(inspect.signature(export_whole_scroll_bundle).parameters)
            exp_kw: dict[str, Any] = {"overwrite": True}
            if "engine" in exp_params:
                exp_kw["engine"] = "global_k12"
            if "min_cert" in exp_params:
                exp_kw["min_cert"] = float(job.min_cert)
            export_whole_scroll_bundle(ws_res, bundle_dir, **exp_kw)

            diag = ws_res.diagnostics if isinstance(ws_res.diagnostics, dict) else {}
            if diag.get("est_pitch_vox") is not None:
                from recto_snap.global_k12 import export_spiral_fit_constraints  # type: ignore[import-not-found]

                pcl_params = set(inspect.signature(export_spiral_fit_constraints).parameters)
                if "est_pitch_vox" in pcl_params:
                    sense_out = int(diag.get("chirality", 1)) or 1
                    est_pitch_out = float(diag["est_pitch_vox"])
                    pcl_kw: dict[str, Any] = {
                        "min_cert": float(job.min_cert),
                        "est_pitch_vox": est_pitch_out,
                    }
                    pcl_info = export_spiral_fit_constraints(
                        ws_res.windings,
                        ws_res.umbilicus_xyz,
                        sense_out,
                        bundle_dir / "relative_windings.json",
                        **pcl_kw,
                    )
                    diag["relative_windings_pcl"] = pcl_info
                    print(
                        f"[vm-worker] Exported relative_windings.json with est_pitch_vox={est_pitch_out:.3f} "
                        f"min_cert={float(job.min_cert):.1f}: {pcl_info.get('n_collections')} collections",
                        flush=True,
                    )
            stats = {
                "layout": args.gcs_prefix,
                "engine": "global_k12",
                "scroll": ws_res.scroll,
                "volume_id": ws_res.volume_id,
                "mode": ws_res.mode,
                "run_level": run_level,
                "run_level_offset": lv_off,
                "base_coord_level": base_coord_level,
                "coord_scale_to_base": coord_scale_to_base,
                "atlas_voxel_um": round(atlas_voxel_um, 4),
                "base_voxel_um": round(base_voxel_um, 4),
                "z_range_run_level": z_range_eff,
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
            for cl in (ct_client, sp_client):
                if cl is not None and hasattr(cl, "clear_chunk_cache"):
                    try:
                        cl.clear_chunk_cache()
                    except Exception:
                        pass

        stats_out_bundle = bundle_dir / "stats.json"
        stats_out_bundle.write_text(json.dumps(stats, indent=2) + "\n", encoding="utf-8")
        stats_out_stage = out_dir / "stats.json"
        shutil.copy2(stats_out_bundle, stats_out_stage)

        rel_src = bundle_dir / "relative_windings.json"
        rel_stage = out_dir / "relative_windings.json"
        if rel_src.is_file():
            shutil.copy2(rel_src, rel_stage)

        tar_path = out_dir / f"{job.scroll}-windings.tar.xz"
        try:
            subprocess.run(
                ["tar", "-I", "xz -1 -T0", "-cf", str(tar_path), "-C", str(out_dir), job.scroll],
                check=True,
            )
        except Exception as tar_exc:
            print(f"[vm-worker] Multithreaded tar/xz unavailable ({tar_exc}); falling back to tarfile preset=1", flush=True)
            with tarfile.open(tar_path, "w:xz", preset=1) as tf:
                tf.add(bundle_dir, arcname=job.scroll)

        sha_lines: list[str] = []
        files_sha256: dict[str, str] = {}
        for fn in [tar_path.name, "stats.json"] + (["relative_windings.json"] if rel_stage.is_file() else []):
            digest = sha256_file(out_dir / fn)
            files_sha256[fn] = digest
            sha_lines.append(f"{digest}  {fn}")
        (out_dir / "SHA256SUMS").write_text("\n".join(sha_lines) + "\n", encoding="utf-8")

        marker = {
            "layout": args.gcs_prefix,
            "engine": "global_k12",
            "scroll": job.scroll,
            "volume_id": stats.get("volume_id"),
            "run_level": stats.get("run_level"),
            "coord_scale_to_base": stats.get("coord_scale_to_base"),
            "atlas_voxel_um": stats.get("atlas_voxel_um"),
            "z_range_run_level": stats.get("z_range_run_level"),
            "n_windings": stats.get("n_windings"),
            "total_area_cm2": stats.get("total_area_cm2"),
            "collision_rate": stats.get("collision_rate"),
            "total_f_smooth": stats.get("total_f_smooth"),
            "total_crossings": stats.get("total_crossings"),
            "archive": tar_path.name,
            "archive_bytes": tar_path.stat().st_size,
            "sha256": files_sha256[tar_path.name],
            "files_sha256": files_sha256,
            "relative_windings_present": rel_stage.is_file(),
            "geometry_only": True,
            "ink_detection_performed": False,
            "elapsed_s": stats.get("elapsed_s"),
            "completed_utc": _utc_now(),
            "stats": stats,
        }
        (out_dir / ".complete.json").write_text(json.dumps(marker, indent=2) + "\n", encoding="utf-8")
        print(
            f"[vm-worker] OK {job.scroll}: {tar_path.stat().st_size / 1e6:.1f} MB "
            f"sha256={files_sha256[tar_path.name][:12]} elapsed_s={stats.get('elapsed_s')}",
            flush=True,
        )
        return 0
    except Exception as exc:
        err_path.write_text(
            f"scroll={job.scroll} elapsed_s={time.time() - t0:.1f} error={exc}\n{traceback.format_exc()}",
            encoding="utf-8",
        )
        print(f"[vm-worker] FAIL {job.scroll}: {exc}", flush=True)
        return 1
    finally:
        shutil.rmtree(cache_root, ignore_errors=True)


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--project", default=DEFAULT_PROJECT)
    ap.add_argument("--bucket", default=DEFAULT_BUCKET)
    ap.add_argument("--code-tarball", default="v62_code_bundle.tar.gz")
    ap.add_argument("--code-sha256", default="")
    ap.add_argument("--runner-mode", choices=("auto", "api", "cli"), default="auto")
    ap.add_argument("--machine-type", choices=sorted(MACHINE_VCPUS), default=DEFAULT_MACHINE_TYPE)
    ap.add_argument("--manifest", type=Path, default=None, help="Optional manifest JSON path to load/update.")

    ap.add_argument("--plan-unified", action="store_true", help="Print unified pipelined 4-VM 19-scroll plan as JSON.")
    ap.add_argument("--write-unified-scripts", type=Path, default=None, help="Write 4 unified pipelined startup scripts to DIR.")
    ap.add_argument("--plan-turbo-relaunch", action="store_true", help="Print 2x c2d-highmem-16 turbo relaunch plan (4 heroes + 10/10 HerculeX-10).")
    ap.add_argument("--write-turbo-relaunch-scripts", type=Path, default=None, help="Write 2x c2d-highmem-16 turbo relaunch startup scripts to DIR.")
    ap.add_argument("--plan-turbo2", action="store_true", help="Print 2x STANDARD c2d-highmem-16 turbo2 plan (#614: dz=16/8/12, max_workers=15).")
    ap.add_argument("--write-turbo2-scripts", type=Path, default=None, help="Write 2x STANDARD c2d-highmem-16 turbo2 startup scripts to DIR.")
    ap.add_argument("--plan-wave1", action="store_true", help="Print Wave 1 fleet plan as JSON.")
    ap.add_argument("--plan-wave2", action="store_true", help="Print Wave 2 fleet plan (defaults to all 15 ATLAS-15k scrolls from #523).")
    ap.add_argument("--write-wave1-scripts", type=Path, default=None, help="Write 4 Wave 1 startup scripts to DIR.")
    ap.add_argument("--write-wave2-scripts", type=Path, default=None, help="Write Wave 2 startup scripts to DIR (defaults to all 15 ATLAS-15k scrolls from #523).")
    ap.add_argument("--scrolls", default="", help="Comma-separated prioritized ATLAS-15k scroll IDs for Wave 2 (empty = WAVE2_ATLAS15K_JOBS).")
    ap.add_argument("--max-vms", type=int, default=4)
    ap.add_argument("--scrolls-per-vm", type=int, default=4)
    ap.add_argument("--vm-prefix", default="sfv62-a15k")
    ap.add_argument("--extra-cli-args-json", default="[]", help="JSON array of extra CLI flags passed to recto_snap.cli.")

    ap.add_argument("--update-manifest-from-ls-json", type=Path, default=None)
    ap.add_argument("--gcs-prefix", default=WAVE1_PREFIX)
    ap.add_argument("--verify-downloads", type=Path, default=None, help="Verify SHA256SUMS and extract scroll subdirs.")
    ap.add_argument("--no-extract", action="store_true")

    # Remote VM worker mode (invoked inside generated bash startup script)
    ap.add_argument("--vm-worker", action="store_true")
    ap.add_argument("--scroll", default="")
    ap.add_argument("--jobs-json", default="[]")
    ap.add_argument("--repo-root", type=Path, default=Path("."))
    ap.add_argument("--out-dir", type=Path, default=Path("."))
    ap.add_argument("--max-ram-gb", type=float, default=48.0)
    ap.add_argument("--max-workers", type=int, default=DEFAULT_MAX_WORKERS)
    return ap


def main() -> int:
    args = build_parser().parse_args()

    if args.vm_worker:
        return _run_vm_worker(args)

    manifest = load_manifest(args.manifest) if args.manifest else None
    result: dict[str, Any] = {}

    if args.plan_turbo_relaunch:
        specs = list(TURBO_RELAUNCH_SPECS)
        result["turbo_relaunch_quota"] = check_fleet_quota(specs)
        result["turbo_relaunch_vms"] = [
            {
                "vm_name": s.vm_name,
                "zone": s.zone,
                "machine_type": s.machine_type,
                "boot_disk_gb": s.boot_disk_gb,
                "max_run_duration": s.max_run_duration,
                "watchdog_secs": s.watchdog_secs,
                "max_ram_gb": s.max_ram_gb,
                "max_workers": s.max_workers,
                "scrolls": [j.scroll for j in s.scroll_jobs],
                "scroll_prefixes": {j.scroll: (j.gcs_prefix or s.gcs_prefix) for j in s.scroll_jobs},
                "volume_ids": {j.scroll: j.volume_id for j in s.scroll_jobs},
                "z_ranges": {j.scroll: list(j.z_range) if j.z_range else None for j in s.scroll_jobs},
                "dz_strides": {j.scroll: j.dz_stride for j in s.scroll_jobs},
                "min_certs": {j.scroll: j.min_cert for j in s.scroll_jobs},
            }
            for s in specs
        ]

    if args.write_turbo_relaunch_scripts is not None:
        extra_args = tuple(str(x) for x in json.loads(args.extra_cli_args_json or "[]"))
        specs = [
            replace(s, extra_cli_args=extra_args)
            for s in TURBO_RELAUNCH_SPECS
        ]
        emitted = write_startup_scripts(
            specs,
            out_dir=args.write_turbo_relaunch_scripts,
            project=args.project,
            bucket=args.bucket,
            code_tarball=args.code_tarball,
            code_sha256=args.code_sha256,
            runner_mode=args.runner_mode,
        )
        result["turbo_relaunch_quota"] = check_fleet_quota(specs)
        result["turbo_relaunch_scripts"] = emitted
        if manifest is not None:
            register_vms_in_manifest(manifest, emitted, status="planned_turbo")

    if args.plan_turbo2:
        specs = list(TURBO2_SPECS)
        result["turbo2_quota"] = check_fleet_quota(specs)
        result["turbo2_vms"] = [
            {
                "vm_name": s.vm_name,
                "zone": s.zone,
                "machine_type": s.machine_type,
                "provisioning_model": s.provisioning_model,
                "boot_disk_gb": s.boot_disk_gb,
                "boot_disk_type": s.boot_disk_type,
                "max_run_duration": s.max_run_duration,
                "watchdog_secs": s.watchdog_secs,
                "max_ram_gb": s.max_ram_gb,
                "max_workers": s.max_workers,
                "scrolls": [j.scroll for j in s.scroll_jobs],
                "scroll_prefixes": {j.scroll: (j.gcs_prefix or s.gcs_prefix) for j in s.scroll_jobs},
                "volume_ids": {j.scroll: j.volume_id for j in s.scroll_jobs},
                "z_ranges": {j.scroll: list(j.z_range) if j.z_range else None for j in s.scroll_jobs},
                "dz_strides": {j.scroll: j.dz_stride for j in s.scroll_jobs},
                "subdivide_z": {j.scroll: j.subdivide_z for j in s.scroll_jobs},
                "min_certs": {j.scroll: j.min_cert for j in s.scroll_jobs},
            }
            for s in specs
        ]

    if args.write_turbo2_scripts is not None:
        extra_args = tuple(str(x) for x in json.loads(args.extra_cli_args_json or "[]"))
        specs = [
            replace(s, extra_cli_args=extra_args)
            for s in TURBO2_SPECS
        ]
        emitted = write_startup_scripts(
            specs,
            out_dir=args.write_turbo2_scripts,
            project=args.project,
            bucket=args.bucket,
            code_tarball=args.code_tarball,
            code_sha256=args.code_sha256,
            runner_mode=args.runner_mode,
        )
        result["turbo2_quota"] = check_fleet_quota(specs)
        result["turbo2_scripts"] = emitted
        if manifest is not None:
            register_vms_in_manifest(manifest, emitted, status="planned_turbo2")

    if args.plan_unified:
        specs = [
            replace(s, machine_type=args.machine_type)
            for s in UNIFIED_FLEET_SPECS
        ]
        result["unified_quota"] = check_fleet_quota(specs)
        result["unified_vms"] = [
            {
                "vm_name": s.vm_name,
                "zone": s.zone,
                "machine_type": s.machine_type,
                "max_run_duration": s.max_run_duration,
                "watchdog_secs": s.watchdog_secs,
                "scrolls": [j.scroll for j in s.scroll_jobs],
                "scroll_prefixes": {j.scroll: (j.gcs_prefix or s.gcs_prefix) for j in s.scroll_jobs},
                "volume_ids": {j.scroll: j.volume_id for j in s.scroll_jobs},
                "z_ranges": {j.scroll: list(j.z_range) if j.z_range else None for j in s.scroll_jobs},
                "dz_strides": {j.scroll: j.dz_stride for j in s.scroll_jobs},
                "min_certs": {j.scroll: j.min_cert for j in s.scroll_jobs},
            }
            for s in specs
        ]

    if args.write_unified_scripts is not None:
        extra_args = tuple(str(x) for x in json.loads(args.extra_cli_args_json or "[]"))
        specs = [
            replace(
                s,
                machine_type=args.machine_type,
                max_ram_gb=48.0 if MACHINE_RAM_GB[args.machine_type] >= 64 else 24.0,
                extra_cli_args=extra_args,
            )
            for s in UNIFIED_FLEET_SPECS
        ]
        emitted = write_startup_scripts(
            specs,
            out_dir=args.write_unified_scripts,
            project=args.project,
            bucket=args.bucket,
            code_tarball=args.code_tarball,
            code_sha256=args.code_sha256,
            runner_mode=args.runner_mode,
        )
        result["unified_quota"] = check_fleet_quota(specs)
        result["unified_scripts"] = emitted
        if manifest is not None:
            register_vms_in_manifest(manifest, emitted, status="planned")

    if args.plan_wave1:
        specs = [
            replace(s, machine_type=args.machine_type)
            for s in WAVE1_SPECS
        ]
        result["wave1_quota"] = check_fleet_quota(specs)
        result["wave1_vms"] = [
            {
                "vm_name": s.vm_name,
                "zone": s.zone,
                "machine_type": s.machine_type,
                "gcs_prefix": s.gcs_prefix,
                "scrolls": [j.scroll for j in s.scroll_jobs],
                "z_ranges": {j.scroll: list(j.z_range) if j.z_range else None for j in s.scroll_jobs},
                "run_levels": {j.scroll: j.run_level for j in s.scroll_jobs},
                "dz_strides": {j.scroll: j.dz_stride for j in s.scroll_jobs},
                "min_certs": {j.scroll: j.min_cert for j in s.scroll_jobs},
            }
            for s in specs
        ]

    if args.write_wave1_scripts is not None:
        extra_args = tuple(str(x) for x in json.loads(args.extra_cli_args_json or "[]"))
        specs = [
            replace(
                s,
                machine_type=args.machine_type,
                max_ram_gb=48.0 if MACHINE_RAM_GB[args.machine_type] >= 64 else 24.0,
                extra_cli_args=extra_args,
            )
            for s in WAVE1_SPECS
        ]
        emitted = write_startup_scripts(
            specs,
            out_dir=args.write_wave1_scripts,
            project=args.project,
            bucket=args.bucket,
            code_tarball=args.code_tarball,
            code_sha256=args.code_sha256,
            runner_mode=args.runner_mode,
        )
        result["wave1_scripts"] = emitted
        if manifest is not None:
            register_vms_in_manifest(manifest, emitted, status="planned")

    if args.plan_wave2:
        scroll_list = [s.strip() for s in args.scrolls.split(",") if s.strip()] or [j.scroll for j in WAVE2_ATLAS15K_JOBS]
        specs = plan_wave2_vms(
            scroll_list,
            max_vms=args.max_vms,
            scrolls_per_vm=args.scrolls_per_vm,
            machine_type=args.machine_type,
            vm_prefix=args.vm_prefix,
        )
        result["wave2_quota"] = check_fleet_quota(specs)
        result["wave2_vms"] = [
            {
                "vm_name": s.vm_name,
                "zone": s.zone,
                "machine_type": s.machine_type,
                "gcs_prefix": s.gcs_prefix,
                "scrolls": [j.scroll for j in s.scroll_jobs],
                "volume_ids": {j.scroll: j.volume_id for j in s.scroll_jobs},
                "run_levels": {j.scroll: j.run_level for j in s.scroll_jobs},
                "has_url_override": {j.scroll: (j.ct_zarr_override is not None) for j in s.scroll_jobs},
            }
            for s in specs
        ]

    if args.write_wave2_scripts is not None:
        scroll_list = [s.strip() for s in args.scrolls.split(",") if s.strip()] or [j.scroll for j in WAVE2_ATLAS15K_JOBS]
        extra_args = tuple(str(x) for x in json.loads(args.extra_cli_args_json or "[]"))
        specs = plan_wave2_vms(
            scroll_list,
            max_vms=args.max_vms,
            scrolls_per_vm=args.scrolls_per_vm,
            machine_type=args.machine_type,
            vm_prefix=args.vm_prefix,
            extra_cli_args=extra_args,
        )
        emitted = write_startup_scripts(
            specs,
            out_dir=args.write_wave2_scripts,
            project=args.project,
            bucket=args.bucket,
            code_tarball=args.code_tarball,
            code_sha256=args.code_sha256,
            runner_mode=args.runner_mode,
        )
        result["wave2_quota"] = check_fleet_quota(specs)
        result["wave2_scripts"] = emitted
        if manifest is not None:
            register_vms_in_manifest(manifest, emitted, status="planned")

    if args.update_manifest_from_ls_json is not None:
        if manifest is None:
            raise ValueError("--update-manifest-from-ls-json requires --manifest")
        result["manifest_updated_from_ls"] = update_manifest_from_ls_json(
            manifest, args.update_manifest_from_ls_json, gcs_prefix=args.gcs_prefix
        )

    if args.verify_downloads is not None:
        dl_root = args.verify_downloads
        reports = []
        for sub in sorted(dl_root.iterdir()) if dl_root.is_dir() else []:
            if not sub.is_dir() or sub.name.startswith("."):
                continue
            rep = verify_and_extract_download(sub, extract=not args.no_extract, allow_gstmp_rename=True)
            reports.append(rep)
            if manifest is not None:
                rec = manifest.setdefault("scrolls", {}).setdefault(sub.name, {"scroll": sub.name})
                rec["status"] = "verified" if rep["ok"] else "verify_failed"
                rec["local_dir"] = str(sub)
                rec["extracted_dir"] = rep.get("extracted_dir")
                rec["verify_errors"] = rep.get("errors", [])
                rec["updated_utc"] = _utc_now()
        result["download_verifications"] = reports
        result["all_downloads_ok"] = bool(reports) and all(r["ok"] for r in reports)

    if manifest is not None and args.manifest is not None:
        save_manifest(manifest, args.manifest)
        result["manifest_path"] = str(args.manifest)

    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
