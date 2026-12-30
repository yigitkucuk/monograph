"""Unit tests for ScrollFoliate-Omega v6.0 cloud streaming, RAM LRU cache, Z-slab stitching,
coordinate scaling, coarse bounds/umbilicus discovery, and SP-only Edge Family C reads.
"""

from __future__ import annotations

import json
import math
import time
import zlib
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from scipy import ndimage

from recto_snap._standalone_io import S3ZarrClient
from recto_snap.tensor_frame import _read_ct_crop_concurrent
from recto_snap.whole_scroll import (
    SCROLL_CATALOG,
    WholeScrollConfig,
    WindingSurface,
    _build_unified_winding_grids,
    _compute_ct_only_slab_z,
    _neighbor_degree_8,
    _order_and_stitch_slice_polylines,
    _resolve_sp_zarr_mapping,
    _stitch_z_slabs,
    _subpixel_centroid_offsets_9nbr,
    _unwrap_whole_scroll_m7_manifold_slabbed,
    discover_scroll_bounds_and_umbilicus,
    unwrap_whole_scroll,
)


def _make_spiral_volume(
    *,
    shape_zyx: tuple[int, int, int] = (28, 112, 112),
    n_wraps: int = 3,
    r0: float = 14.0,
    pitch: float = 10.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Generate a clean synthetic 3D Archimedean spiral (CT uint8 + m7 uint8 + umbilicus)."""
    nz, ny, nx = shape_zyx
    cx, cy = 0.5 * (nx - 1), 0.5 * (ny - 1)
    yy, xx = np.meshgrid(np.arange(ny, dtype=np.float64), np.arange(nx, dtype=np.float64), indexing="ij")
    rr = np.hypot(xx - cx, yy - cy)
    th = np.arctan2(yy - cy, xx - cx)
    th_pos = np.where(th < 0.0, th + 2.0 * np.pi, th)

    ct_2d = np.full((ny, nx), 20.0, dtype=np.float32)
    sp_2d = np.zeros((ny, nx), dtype=np.float32)
    for k in range(n_wraps):
        rk = r0 + pitch * (k + th_pos / (2.0 * np.pi))
        d = np.abs(rr - rk)
        ct_2d += (190.0 * np.exp(-0.5 * (d / 1.1) ** 2)).astype(np.float32)
        sp_2d = np.maximum(sp_2d, np.exp(-0.5 * (d / 0.95) ** 2).astype(np.float32))
    ct_vol = np.broadcast_to(np.clip(ct_2d, 1, 255).astype(np.uint8)[None, :, :], (nz, ny, nx)).copy()
    sp_vol = np.broadcast_to(np.where(sp_2d > 0.35, 255, 0).astype(np.uint8)[None, :, :], (nz, ny, nx)).copy()
    umb = np.array([[cx, cy, 0.0], [cx, cy, float(nz - 1)]], dtype=np.float64)
    return ct_vol, sp_vol, umb


def test_s3_zarr_client_no_disk_cache_and_bounded_ram_lru(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify `S3ZarrClient(..., disk_cache=False, chunk_cache_bytes=...)`:
    - stores COMPRESSED raw bytes (`bytes`, `b""` for empty/404) in RAM LRU (not decoded arrays!),
    - accounts `max(16, len(raw))` bytes per entry (far smaller than decoded `arr.nbytes`),
    - serves repeated reads from RAM LRU without duplicate HTTP fetches,
    - enforces strict byte-cap LRU eviction, reclaims on `clear_chunk_cache()`, and
    - writes 0 files on disk when `disk_cache=False`.
    """
    # Build an in-memory mock Zarr v3 sharded store: shape (16, 16, 16), shard (16, 16, 16),
    # inner chunk (8, 8, 8) = 512 decoded bytes each, zlib-compressed to ~18-25 bytes!
    # Leave inner chunk (1, 1, 1) empty (sentinel u64_max) to test `b""` -> 16-byte accounting.
    chunk_shape = (8, 8, 8)
    raw_lens: dict[tuple[int, int, int], int] = {}
    body = bytearray()
    index_table = np.full((2, 2, 2, 2), (1 << 64) - 1, dtype="<u8")
    for iz in range(2):
        for iy in range(2):
            for ix in range(2):
                if (iz, iy, ix) == (1, 1, 1):
                    continue
                val = 10 + iz * 4 + iy * 2 + ix
                arr = np.full(chunk_shape, val, dtype=np.uint8)
                # Mix slight pattern so zlib compressed size is > 16 B and << 512 B decoded!
                arr[0, 0, :8] = np.arange(8, dtype=np.uint8) + val
                b = zlib.compress(arr.tobytes())
                assert 16 < len(b) < 128, f"Expected compact compressed chunk, got {len(b)} bytes"
                raw_lens[(iz, iy, ix)] = len(b)
                off = len(body)
                body.extend(b)
                index_table[iz, iy, ix, 0] = off
                index_table[iz, iy, ix, 1] = len(b)
    shard_blob = bytes(body) + index_table.tobytes()

    root_zarr = {
        "zarr_format": 3,
        "node_type": "group",
        "attributes": {"ome": {"multiscales": [{"datasets": [{"path": "0"}]}]}},
    }
    lvl0_zarr = {
        "zarr_format": 3,
        "node_type": "array",
        "shape": [16, 16, 16],
        "data_type": "uint8",
        "fill_value": 0,
        "chunk_grid": {"name": "regular", "configuration": {"chunk_shape": [16, 16, 16]}},
        "chunk_key_encoding": {"name": "default", "configuration": {"separator": "/"}},
        "codecs": [
            {
                "name": "sharding_indexed",
                "configuration": {
                    "chunk_shape": [8, 8, 8],
                    "codecs": [
                        {"name": "bytes", "configuration": {"endian": "little"}},
                        {"name": "zlib", "configuration": {"level": 6}},
                    ],
                    "index_codecs": [{"name": "bytes", "configuration": {"endian": "little"}}],
                    "index_location": "end",
                },
            }
        ],
    }

    http_calls: list[tuple[str, tuple[int, int] | None]] = []

    def _fake_http_get(self: S3ZarrClient, rel_path: str, *, byte_range: tuple[int, int] | None = None) -> bytes | None:
        http_calls.append((rel_path, byte_range))
        clean = rel_path.lstrip("/")
        if clean == "zarr.json":
            return json.dumps(root_zarr).encode("utf-8")
        if clean == "0/zarr.json":
            return json.dumps(lvl0_zarr).encode("utf-8")
        if clean == "0/c/0/0/0":
            if byte_range is not None:
                lo, hi = byte_range
                return shard_blob[lo : hi + 1]
            return shard_blob
        return None

    def _fake_http_head(self: S3ZarrClient, rel_path: str) -> int | None:
        if rel_path.lstrip("/") == "0/c/0/0/0":
            return len(shard_blob)
        return None

    monkeypatch.setattr(S3ZarrClient, "_http_get", _fake_http_get)
    monkeypatch.setattr(S3ZarrClient, "_http_head_size", _fake_http_head)

    cache_root = tmp_path / "no_disk_cache"
    len0 = raw_lens[(0, 0, 0)]
    len1 = raw_lens[(0, 0, 1)]
    len2 = raw_lens[(0, 1, 0)]
    # Cap RAM LRU to hold exactly 2 compressed chunks (much smaller than ONE 512 B decoded chunk!)
    cap_bytes = max(len0 + len1, len1 + len2)
    assert cap_bytes < 512
    cli = S3ZarrClient(
        "mock-scroll/volumes/mock-vcd3d.zarr/",
        cache_dir=cache_root,
        disk_cache=False,
        chunk_cache_bytes=cap_bytes,
    )

    # Read chunk (0, 0, 0) twice -> cached as raw compressed bytes, 0 duplicate HTTP calls on 2nd read!
    a1 = cli.read_3d_box(0, 8, 0, 8, 0, 8, level=0)
    assert int(a1[1, 1, 1]) == 10
    calls_after_first = len(http_calls)
    assert cli._chunk_lru_bytes == max(16, len0)
    assert all(isinstance(v, bytes) for v in cli._chunk_lru.values())

    a2 = cli.read_3d_box(0, 8, 0, 8, 0, 8, level=0)
    assert np.array_equal(a1, a2)
    assert len(http_calls) == calls_after_first, "Expected compressed RAM LRU hit with zero duplicate HTTP calls"

    # Read empty inner chunk (1, 1, 1) -> cached as b"" with 16-byte sentinel accounting!
    e1 = cli.read_3d_box(8, 16, 8, 16, 8, 16, level=0)
    assert np.all(e1 == 0)
    assert cli._chunk_lru[("v3s", "0", (0, 0, 0), (1, 1, 1))] == b""
    assert cli._chunk_lru_bytes == max(16, len0) + 16

    # Read 2 more distinct compressed inner chunks -> byte cap must evict oldest entries cleanly!
    b1 = cli.read_3d_box(0, 8, 0, 8, 8, 16, level=0)
    c1 = cli.read_3d_box(0, 8, 8, 16, 0, 8, level=0)
    assert int(b1[1, 1, 1]) == 11 and int(c1[1, 1, 1]) == 12
    assert cli._chunk_lru_bytes <= cap_bytes
    assert ("v3s", "0", (0, 0, 0), (0, 0, 0)) not in cli._chunk_lru

    # Reading evicted chunk (0,0,0) again must re-fetch via HTTP (confirming LRU eviction)
    calls_before_evicted = len(http_calls)
    a3 = cli.read_3d_box(0, 8, 0, 8, 0, 8, level=0)
    assert np.array_equal(a3, a1)
    assert len(http_calls) == calls_before_evicted + 1

    # clear_chunk_cache() must reclaim all bytes
    cli.clear_chunk_cache()
    assert cli._chunk_lru_bytes == 0
    assert len(cli._chunk_lru) == 0

    # Zero files or chunk directories written on disk when disk_cache=False!
    assert not cache_root.exists(), f"Expected zero disk writes with disk_cache=False, found {list(cache_root.rglob('*'))}"


def _build_mock_v2_zarr_volume(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    vol: np.ndarray,
    chunks: tuple[int, int, int] = (16, 16, 16),
    *,
    prefix: str = "mock-scroll/volumes/mock-v2.zarr/",
    chunk_cache_bytes: int = 0,
    disk_cache: bool = False,
) -> tuple[S3ZarrClient, list[str]]:
    """Build an in-memory mock Zarr v2 store with zlib-compressed chunks & HTTP call log."""
    nz, ny, nx = vol.shape
    cz, cy, cx = chunks
    root_attrs = {"multiscales": [{"datasets": [{"path": "0"}]}]}
    lvl0_meta = {
        "zarr_format": 2,
        "shape": [nz, ny, nx],
        "chunks": [cz, cy, cx],
        "dtype": vol.dtype.str,
        "fill_value": 0,
        "order": "C",
        "dimension_separator": "/",
        "compressor": {"id": "zlib", "level": 1},
        "filters": None,
    }
    chunk_blobs: dict[str, bytes] = {}
    for iz in range(math.ceil(nz / cz)):
        for iy in range(math.ceil(ny / cy)):
            for ix in range(math.ceil(nx / cx)):
                tile = np.zeros(chunks, dtype=vol.dtype)
                sub = vol[iz * cz : (iz + 1) * cz, iy * cy : (iy + 1) * cy, ix * cx : (ix + 1) * cx]
                tile[: sub.shape[0], : sub.shape[1], : sub.shape[2]] = sub
                chunk_blobs[f"0/{iz}/{iy}/{ix}"] = zlib.compress(tile.tobytes())

    chunk_fetches: list[str] = []

    def _fake_http_get(self: S3ZarrClient, rel_path: str, *, byte_range: tuple[int, int] | None = None) -> bytes | None:
        clean = rel_path.lstrip("/")
        if clean == ".zattrs":
            return json.dumps(root_attrs).encode("utf-8")
        if clean == "0/.zarray":
            return json.dumps(lvl0_meta).encode("utf-8")
        if clean in chunk_blobs:
            chunk_fetches.append(clean)
            return chunk_blobs[clean]
        return None

    monkeypatch.setattr(S3ZarrClient, "_http_get", _fake_http_get)
    cli = S3ZarrClient(
        prefix,
        cache_dir=tmp_path / "v2_cache",
        disk_cache=disk_cache,
        chunk_cache_bytes=chunk_cache_bytes,
    )
    return cli, chunk_fetches


def test_s3_zarr_client_read_z_slices_dedup_and_parity(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify `S3ZarrClient.read_z_slices`:
    - 10 Z-slices inside 1 Z-chunk perform EXACTLY 1 HTTP GET per XY chunk (0 duplicates even with 0 cache!),
    - matches `read_3d_box` bit-for-bit (including unsorted and duplicate `z_indices` across Z-chunks), and
    - writes 0 files when `disk_cache=False`.
    """
    rng = np.random.default_rng(2026)
    vol = rng.integers(0, 255, size=(32, 32, 32), dtype=np.uint8)
    cli, chunk_fetches = _build_mock_v2_zarr_volume(
        tmp_path, monkeypatch, vol, chunks=(16, 16, 16), chunk_cache_bytes=0, disk_cache=False
    )

    # 10 Z-slices all inside Z-chunk 0 (z in 0..15), covering 2x2 = 4 XY chunks -> MUST do exactly 4 HTTP GETs!
    z_req = [0, 1, 2, 3, 5, 7, 9, 11, 13, 15]
    got = cli.read_z_slices(z_req, 0, 32, 0, 32, level=0, max_workers=8)
    assert len(chunk_fetches) == 4, f"Expected 1 HTTP GET per XY chunk (4 total), got {len(chunk_fetches)}: {chunk_fetches}"
    assert len(set(chunk_fetches)) == 4
    assert np.array_equal(got, vol[z_req, 0:32, 0:32])

    # Unsorted + duplicate z_indices spanning BOTH Z-chunks over a sub-XY crop [4:28, 6:26]
    chunk_fetches.clear()
    z_dup = [25, 3, 25, 16, 3, 0]
    got_dup = cli.read_z_slices(z_dup, 4, 28, 6, 26, level=0, max_workers=8)
    assert len(chunk_fetches) == 8, f"Expected 8 unique chunks (2 Z x 2 Y x 2 X), got {len(chunk_fetches)}"
    assert len(set(chunk_fetches)) == 8
    ref_full = cli.read_3d_box(0, 32, 4, 28, 6, 26, level=0, max_workers=8)
    assert np.array_equal(got_dup, ref_full[z_dup])
    assert not (tmp_path / "v2_cache").exists()


def test_read_ct_crop_concurrent_zero_cache_single_fetch_per_chunk(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify `_read_ct_crop_concurrent` with `disk_cache=False, chunk_cache_bytes=0` fetches
    EVERY chunk EXACTLY ONCE (eliminating the old `_warm()` + second `read_3d_box()` double-fetch!)."""
    rng = np.random.default_rng(77)
    vol = rng.integers(0, 255, size=(32, 32, 32), dtype=np.uint8)
    cli, chunk_fetches = _build_mock_v2_zarr_volume(
        tmp_path, monkeypatch, vol, chunks=(16, 16, 16), chunk_cache_bytes=0, disk_cache=False
    )

    # Full 2x2x2 = 8 chunks via S3ZarrClient -> MUST fetch exactly 8 chunks (never 16!)
    out = _read_ct_crop_concurrent(cli, 0, 32, 0, 32, 0, 32, level=0, max_workers=8)
    assert np.array_equal(out, vol)
    assert len(chunk_fetches) == 8, f"Expected exactly 1 fetch per chunk (8), got {len(chunk_fetches)}"
    assert len(set(chunk_fetches)) == 8

    # Also verify fallback direct-assembly path for custom clients lacking `max_workers` on `read_3d_box`
    calls_mock: list[tuple[int, int, int, int, int, int]] = []

    class _NoMaxWorkersClient:
        def level_info(self, level: int | str = 0) -> SimpleNamespace:
            return SimpleNamespace(shape=vol.shape, chunks=(16, 16, 16), inner_chunks=None, sharded=False, dtype=vol.dtype, fill_value=0)

        def read_3d_box(self, z0: int, z1: int, y0: int, y1: int, x0: int, x1: int, *, level: int | str = 0) -> np.ndarray:
            calls_mock.append((z0, z1, y0, y1, x0, x1))
            return vol[z0:z1, y0:y1, x0:x1].copy()

    out_m = _read_ct_crop_concurrent(_NoMaxWorkersClient(), 2, 30, 3, 29, 4, 28, level=0, max_workers=8)
    assert np.array_equal(out_m, vol[2:30, 3:29, 4:28])
    assert len(calls_mock) == 8, f"Expected single-pass 8 tile reads (no second full read!), got {len(calls_mock)}"


def test_m7_manifold_empty_slab_short_circuit_zero_ct_reads() -> None:
    """Verify an empty `m7` Zarr slab short-circuits after Step 1 (SP) with ZERO CT reads."""
    ct_vol = np.full((24, 96, 96), 120, dtype=np.uint8)
    sp_empty = np.zeros((24, 96, 96), dtype=np.uint8)

    class _StrictZarr:
        def __init__(self, arr: np.ndarray) -> None:
            self.arr = arr
            self.reads = 0

        def available_levels(self) -> list[str]:
            return ["0"]

        def level_info(self, level: int | str = 0) -> SimpleNamespace:
            return SimpleNamespace(shape=self.arr.shape, chunks=(16, 64, 64), inner_chunks=None, sharded=False, dtype=self.arr.dtype)

        def read_3d_box(self, z0: int, z1: int, y0: int, y1: int, x0: int, x1: int, *, level: int | str = 0, max_workers: int = 1) -> np.ndarray:
            self.reads += 1
            return self.arr[z0:z1, y0:y1, x0:x1].copy()

        def read_z_slices(self, z_indices: list[int], y0: int, y1: int, x0: int, x1: int, *, level: int | str = 0, max_workers: int = 16) -> np.ndarray:
            self.reads += 1
            return self.arr[list(z_indices), y0:y1, x0:x1].copy()

    ct_z = _StrictZarr(ct_vol)
    sp_z = _StrictZarr(sp_empty)
    wcfg = WholeScrollConfig(voxel_um=10.0, slab_z_voxels=24, z_ray_stride=4, mc_recounts=2, use_native=True)
    res = unwrap_whole_scroll(ct_z, sp_source=sp_z, cfg=wcfg)
    assert len(res.windings) == 0
    assert res.diagnostics.get("empty_m7_short_circuit") is True
    assert sp_z.reads == 1, f"Expected single batched SP read_z_slices, got {sp_z.reads}"
    assert ct_z.reads == 0, f"Expected ZERO CT reads on empty m7 slab, got {ct_z.reads}"


def test_m7_manifold_slabbed_stitching_monotone_z_and_clean_topology() -> None:
    """Verify `_unwrap_whole_scroll_m7_manifold_slabbed` stitches >= 2 overlapping slabs into
    globally consistent windings with strictly monotone Z, x == 0, f_smooth == 0, and 0 collisions."""
    ct_vol, sp_vol, umb = _make_spiral_volume(shape_zyx=(28, 112, 112), n_wraps=3, r0=14.0, pitch=10.0)
    wcfg = WholeScrollConfig(
        voxel_um=10.0,
        step_u_um=25.0,
        step_v_um=20.0,
        slab_z_voxels=16,
        slab_overlap_frac=0.25,
        z_ray_stride=2,
        min_wrap_pitch_um=80.0,
        mc_recounts=2,
        use_native=True,
    )
    windings, umb_out, diag = _unwrap_whole_scroll_m7_manifold_slabbed(
        ct_vol,
        sp_vol,
        is_zarr=False,
        sp_is_zarr=False,
        dense_ct=ct_vol,
        dense_sp=sp_vol,
        sh_c=None,
        sp_level=0,
        sp_shape_zyx=sp_vol.shape,
        sp_scale_zyx=(1.0, 1.0, 1.0),
        full_shape_zyx=ct_vol.shape,
        org=np.zeros(3, dtype=np.float64),
        c_lvl=0,
        umbilicus_xyz=umb,
        cfg=wcfg,
        scroll="synthetic_slabbed",
        volume_id="local",
    )
    assert diag["engine"] == "m7_manifold_slabbed"
    assert diag["n_slabs"] >= 2
    assert len(windings) == 3, f"Expected 3 stitched wraps across slabs, got {len(windings)}"
    assert diag["total_crossings"] == 0
    assert diag["collision_rate"] == 0.0
    assert umb_out.shape[0] >= 2

    for w in windings:
        assert int(w.diagnostics.get("f_smooth", -1)) == 0
        # Verify row-wise median Z is strictly increasing across slab seam!
        row_zs = [float(np.median(w.points_xyz[r, w.valid[r], 2])) for r in range(w.points_xyz.shape[0]) if w.valid[r].any()]
        assert len(row_zs) >= 6, f"Expected full Z span on stitched {w.name}, got {len(row_zs)} rows"
        assert all(row_zs[i + 1] > row_zs[i] for i in range(len(row_zs) - 1)), f"Non-monotone Z rows on {w.name}: {row_zs}"
        # Confirm Z covers both bottom and top slabs (near 0 to near 27)
        assert row_zs[0] <= 2.0 and row_zs[-1] >= 24.0


def test_m7_manifold_slabbed_extra_inner_wrap_strict_monotonicity_zero_crossings() -> None:
    """Regression test for slab-stitching radial inversion bug: when slab 2+ introduces an extra
    inner wrap absent in slab 1, strictly-monotone 1D DP matching + post-stitch mutual exclusion
    must preserve radial wrap ordering and guarantee total_crossings == 0, f_smooth == 0, coll == 0."""
    nz, ny, nx = 40, 128, 128
    cx, cy = 0.5 * (nx - 1), 0.5 * (ny - 1)
    yy, xx = np.meshgrid(np.arange(ny, dtype=np.float64), np.arange(nx, dtype=np.float64), indexing="ij")
    rr = np.hypot(xx - cx, yy - cy)
    th = np.arctan2(yy - cy, xx - cx)
    th_pos = np.where(th < 0.0, th + 2.0 * np.pi, th)

    ct_vol = np.full((nz, ny, nx), 20, dtype=np.uint8)
    sp_vol = np.zeros((nz, ny, nx), dtype=np.uint8)
    r0, pitch = 14.0, 10.0
    for zi in range(nz):
        ct_2d = np.full((ny, nx), 20.0, dtype=np.float32)
        sp_2d = np.zeros((ny, nx), dtype=np.float32)
        # Bottom slab (z < 14) has 3 wraps (k=1,2,3); middle & top slabs (z >= 14) add extra inner wrap k=0!
        k_list = (1, 2, 3) if zi < 14 else (0, 1, 2, 3)
        for k in k_list:
            rk = r0 + pitch * (k + th_pos / (2.0 * np.pi))
            d = np.abs(rr - rk)
            ct_2d += (190.0 * np.exp(-0.5 * (d / 1.1) ** 2)).astype(np.float32)
            sp_2d = np.maximum(sp_2d, np.exp(-0.5 * (d / 0.95) ** 2).astype(np.float32))
        ct_vol[zi] = np.clip(ct_2d, 1, 255).astype(np.uint8)
        sp_vol[zi] = np.where(sp_2d > 0.35, 255, 0).astype(np.uint8)
    umb = np.array([[cx, cy, 0.0], [cx, cy, float(nz - 1)]], dtype=np.float64)

    wcfg = WholeScrollConfig(
        voxel_um=10.0,
        step_u_um=25.0,
        step_v_um=20.0,
        slab_z_voxels=16,
        slab_overlap_frac=0.25,
        z_ray_stride=2,
        min_wrap_pitch_um=80.0,
        mc_recounts=2,
        use_native=True,
    )
    windings, _, diag = _unwrap_whole_scroll_m7_manifold_slabbed(
        ct_vol,
        sp_vol,
        is_zarr=False,
        sp_is_zarr=False,
        dense_ct=ct_vol,
        dense_sp=sp_vol,
        sh_c=None,
        sp_level=0,
        sp_shape_zyx=sp_vol.shape,
        sp_scale_zyx=(1.0, 1.0, 1.0),
        full_shape_zyx=ct_vol.shape,
        org=np.zeros(3, dtype=np.float64),
        c_lvl=0,
        umbilicus_xyz=umb,
        cfg=wcfg,
        scroll="synthetic_extra_inner",
        volume_id="local",
    )
    assert diag["n_slabs"] >= 3
    assert len(windings) == 4, f"Expected 4 strictly-monotone wraps, got {len(windings)}"
    assert diag["total_crossings"] == 0, f"Expected 0 crossings, got {diag['total_crossings']}"
    assert diag["collision_rate"] == 0.0
    r_meds = []
    for w in windings:
        assert int(w.diagnostics.get("f_smooth", -1)) == 0
        pts = w.points_xyz[w.valid]
        r_meds.append(float(np.median(np.hypot(pts[:, 0] - cx, pts[:, 1] - cy))))
    assert all(r_meds[i + 1] > r_meds[i] + 4.0 for i in range(len(r_meds) - 1)), f"Non-monotone wrap radii: {r_meds}"


def test_coord_scale_to_base_scales_coords_and_preserves_area_cm2() -> None:
    """Verify `coord_scale_to_base=2.0` scales `points_xyz`, `umbilicus_xyz`, `step_u_vox`,
    `step_v_vox` by 2x, halves `voxel_um`, and keeps physical `area_cm2` and gap um invariant."""
    ct_vol, sp_vol, umb = _make_spiral_volume(shape_zyx=(12, 112, 112), n_wraps=3, r0=14.0, pitch=10.0)
    cfg_1x = WholeScrollConfig(
        voxel_um=18.724,
        coord_scale_to_base=1.0,
        step_u_um=45.0,
        step_v_um=37.448,
        slab_z_voxels=12,
        min_wrap_pitch_um=140.0,
        mc_recounts=2,
        use_native=True,
    )
    cfg_2x = WholeScrollConfig(
        voxel_um=18.724,
        coord_scale_to_base=2.0,
        step_u_um=45.0,
        step_v_um=37.448,
        slab_z_voxels=12,
        min_wrap_pitch_um=140.0,
        mc_recounts=2,
        use_native=True,
    )
    res_1x = unwrap_whole_scroll(ct_vol, sp_source=sp_vol, umbilicus_xyz=umb, cfg=cfg_1x)
    res_2x = unwrap_whole_scroll(ct_vol, sp_source=sp_vol, umbilicus_xyz=umb, cfg=cfg_2x)

    assert len(res_1x.windings) == len(res_2x.windings) == 3
    assert np.allclose(res_2x.umbilicus_xyz, res_1x.umbilicus_xyz * 2.0, atol=1e-6)
    assert math.isclose(res_2x.diagnostics["total_area_cm2"], res_1x.diagnostics["total_area_cm2"], rel_tol=1e-6)
    assert math.isclose(res_2x.diagnostics["output_voxel_um"], 9.362, rel_tol=1e-6)

    for w1, w2 in zip(res_1x.windings, res_2x.windings):
        assert np.array_equal(w1.valid, w2.valid)
        assert np.allclose(w2.points_xyz[w2.valid], w1.points_xyz[w1.valid] * 2.0, atol=1e-5)
        assert math.isclose(w2.step_u_vox, w1.step_u_vox * 2.0, rel_tol=1e-6)
        assert math.isclose(w2.step_v_vox, w1.step_v_vox * 2.0, rel_tol=1e-6)
        assert math.isclose(w2.voxel_um, w1.voxel_um / 2.0, rel_tol=1e-6)
        assert math.isclose(w2.area_cm2, w1.area_cm2, rel_tol=1e-6)
        m1 = w1.to_tifxyz_mesh(volume_uuid="v", scroll="s")
        m2 = w2.to_tifxyz_mesh(volume_uuid="v", scroll="s")
        # Scale in VC3D meta is 1/step_vox -> halved when step_vox doubles
        assert math.isclose(m2.meta["scale"][0], m1.meta["scale"][0] * 0.5, rel_tol=1e-5)
        assert math.isclose(m2.meta["scale"][1], m1.meta["scale"][1] * 0.5, rel_tol=1e-5)

    for r1, r2 in zip(res_1x.relative_windings, res_2x.relative_windings):
        assert math.isclose(r2["mean_gap_um"], r1["mean_gap_um"], rel_tol=1e-5)


def test_edge_family_c_reads_only_sp_zero_intermediate_ct_reads() -> None:
    """Verify Edge Family C calls `_read_sp_slice_2d` ONLY and NEVER invokes CT reads on intermediate Z slices."""
    ct_vol, sp_vol, umb = _make_spiral_volume(shape_zyx=(20, 112, 112), n_wraps=3, r0=14.0, pitch=10.0)

    class _CountingZarr:
        def __init__(self, arr: np.ndarray, name: str) -> None:
            self.arr = arr
            self.name = name
            self.read_zs: list[int] = []

        def available_levels(self) -> list[str]:
            return ["0"]

        def level_info(self, level: int | str = 0) -> SimpleNamespace:
            return SimpleNamespace(
                shape=self.arr.shape,
                chunks=(16, 64, 64),
                inner_chunks=None,
                sharded=False,
                dtype=self.arr.dtype,
            )

        def read_3d_box(self, z0: int, z1: int, y0: int, y1: int, x0: int, x1: int, *, level: int | str = 0) -> np.ndarray:
            self.read_zs.extend(range(int(z0), int(z1)))
            return self.arr[z0:z1, y0:y1, x0:x1].copy()

    ct_z = _CountingZarr(ct_vol, "ct")
    sp_z = _CountingZarr(sp_vol, "sp")
    # With z_ray_stride=6 on nz=20 -> strided Z slices are [0, 6, 12, 18] (subdivide_z=False since min_dim=112 < 512)
    wcfg = WholeScrollConfig(
        voxel_um=10.0,
        step_u_um=25.0,
        step_v_um=60.0,
        slab_z_voxels=20,
        z_ray_stride=6,
        min_wrap_pitch_um=80.0,
        mc_recounts=2,
        use_native=True,
    )
    res = unwrap_whole_scroll(ct_z, sp_source=sp_z, umbilicus_xyz=umb, cfg=wcfg)
    assert len(res.windings) == 3

    strided_zs = {0, 6, 12, 18}
    ct_read_set = set(ct_z.read_zs)
    sp_read_set = set(sp_z.read_zs)
    # CT MUST ONLY be read on strided key slices, NEVER on intermediate slices (1..5, 7..11, 13..17)!
    assert ct_read_set == strided_zs, f"Wasted intermediate CT reads detected: {sorted(ct_read_set - strided_zs)}"
    # SP MUST be read on BOTH strided key slices AND intermediate Z-tube slices!
    assert len(sp_read_set - strided_zs) >= 9, f"Expected intermediate SP reads in Edge Family C, got {sorted(sp_read_set)}"


def test_coarse_bounds_umbilicus_discovery_and_m7_l2_l3_mapping() -> None:
    """Verify `discover_scroll_bounds_and_umbilicus` extracts tight bbox & umbilicus from coarse L4
    AND verify `_resolve_sp_zarr_mapping` maps CT L3 to `m7-L2` level 1 (`scale=(1,1,1)`)."""
    class _MockPyramid:
        def __init__(self, shapes: dict[int, tuple[int, int, int]], coarse_arr: np.ndarray, coarse_lv: int) -> None:
            self.shapes = shapes
            self.coarse_arr = coarse_arr
            self.coarse_lv = coarse_lv
            self.levels_read: list[int] = []

        def available_levels(self) -> list[str]:
            return [str(k) for k in sorted(self.shapes.keys())]

        def level_info(self, level: int | str = 0) -> SimpleNamespace:
            li = int(level)
            return SimpleNamespace(shape=self.shapes[li], chunks=(64, 64, 64), inner_chunks=None, sharded=False, dtype=np.uint8)

        def read_3d_box(self, z0: int, z1: int, y0: int, y1: int, x0: int, x1: int, *, level: int | str = 0) -> np.ndarray:
            li = int(level)
            self.levels_read.append(li)
            assert li == self.coarse_lv, f"Expected coarse probe at level {self.coarse_lv}, got {li}"
            return self.coarse_arr[z0:z1, y0:y1, x0:x1].copy()

    # Coarse L4 (32, 256, 256) with centered tissue ring at y=[80..176], x=[90..186], z=[4..28]
    coarse_sp = np.zeros((32, 256, 256), dtype=np.uint8)
    yy, xx = np.meshgrid(np.arange(256), np.arange(256), indexing="ij")
    ring = (np.hypot(xx - 138.0, yy - 128.0) >= 12.0) & (np.hypot(xx - 138.0, yy - 128.0) <= 44.0)
    coarse_sp[4:28, ring] = 255

    # Simulate PHercParis4: CT L3=(512, 4096, 4096), m7-L2 has L0==CT L2, L1==CT L3, L2==CT L4, L3==CT L5, L4==CT L6
    ct_shapes = {0: (4096, 32768, 32768), 1: (2048, 16384, 16384), 2: (1024, 8192, 8192), 3: (512, 4096, 4096), 4: (256, 2048, 2048)}
    sp_shapes = {0: (1024, 8192, 8192), 1: (512, 4096, 4096), 2: (256, 2048, 2048), 3: (128, 1024, 1024), 4: (64, 512, 512), 5: (32, 256, 256)}
    sp_mock = _MockPyramid(sp_shapes, coarse_sp, coarse_lv=5)
    ct_mock = _MockPyramid(ct_shapes, coarse_sp, coarse_lv=4)

    # 1. Verify CT L3 maps to m7-L2 level 1 with exact 1:1 scale!
    sp_lv, sp_sh, sp_sc = _resolve_sp_zarr_mapping(
        ct_shapes[3], sp_mock, 3, cat_m7_level=SCROLL_CATALOG["PHercParis4"].surface_m7_level
    )
    assert sp_lv == 1 and sp_sh == (512, 4096, 4096) and sp_sc == (1.0, 1.0, 1.0)

    # 2. Verify coarse bounds & umbilicus discovery probes ONLY coarse SP level <= 650 (here L4=512 or L5=256)
    sp_mock_l4 = _MockPyramid({k: v for k, v in sp_shapes.items() if k != 4}, coarse_sp, coarse_lv=5)
    lo_xyz, hi_xyz, umb_xyz, info = discover_scroll_bounds_and_umbilicus(
        ct_mock, sp_mock_l4, c_lvl=3, sh_c=ct_shapes[3], sp_is_zarr=True
    )
    assert info["used_coarse"] is True
    assert info["coarse_level"] == "5"
    assert len(ct_mock.levels_read) == 0, "Coarse discovery should read SP only when sp_is_zarr=True"
    assert umb_xyz is not None and umb_xyz.shape[0] >= 12
    # Tight XY box should be strictly smaller than full 4096x4096 while containing center (138*16=2208, 128*16=2048)
    assert lo_xyz[0] > 500 and hi_xyz[0] < 3600
    assert lo_xyz[1] > 500 and hi_xyz[1] < 3600
    assert abs(float(np.median(umb_xyz[:, 0])) - 138.0 * 16.0) < 120.0
    assert abs(float(np.median(umb_xyz[:, 1])) - 128.0 * 16.0) < 120.0


def test_fast_9nbr_centroid_and_8nbr_degree_match_ndimage_convolve() -> None:
    """Verify vectorized `_subpixel_centroid_offsets_9nbr` and `_neighbor_degree_8` match
    `ndimage.convolve` identically across interior, borders, corners, and all-zero patches."""
    rng = np.random.default_rng(403)
    k8 = np.array([[1, 1, 1], [1, 0, 1], [1, 1, 1]], dtype=np.uint8)
    ky = np.array([[-1, -1, -1], [0, 0, 0], [1, 1, 1]], dtype=np.float32)
    kx = np.array([[-1, 0, 1], [-1, 0, 1], [-1, 0, 1]], dtype=np.float32)
    k1 = np.ones((3, 3), dtype=np.float32)

    # 1. Exact uint8 degree equivalence across general + degenerate (1xN, Nx1) shapes
    for shape in ((37, 43), (1, 17), (19, 1), (1, 1), (0, 5)):
        mask = rng.random(shape) > 0.65
        got_deg = _neighbor_degree_8(mask)
        if mask.size > 0:
            ref_deg = ndimage.convolve(mask.astype(np.uint8), k8, mode="constant", cval=0)
            assert np.array_equal(got_deg, ref_deg), f"Degree mismatch on shape {shape}"
        else:
            assert got_deg.shape == shape and got_deg.dtype == np.uint8

    # 2. Exact float32 9-neighbor centroid equivalence (including all 4 corners, all 4 edges, and zero island)
    for dt in (np.uint8, np.float32):
        img = rng.integers(0, 256, size=(41, 53), dtype=np.uint8) if dt == np.uint8 else rng.random((41, 53)).astype(np.float32)
        img[10:15, 10:15] = 0  # all-zero 3x3 neighborhood at (12, 12)
        img_f = img.astype(np.float32)
        w_ref = ndimage.convolve(img_f, k1, mode="nearest")
        dy_ref = np.clip(ndimage.convolve(img_f, ky, mode="nearest") / np.maximum(w_ref, 1e-6), -0.5, 0.5)
        dx_ref = np.clip(ndimage.convolve(img_f, kx, mode="nearest") / np.maximum(w_ref, 1e-6), -0.5, 0.5)

        # Query every boundary pixel, all 4 corners, the zero island, and random interior pixels
        h, w = img.shape
        pts = [
            (0, 0), (0, w - 1), (h - 1, 0), (h - 1, w - 1),
            (0, w // 2), (h - 1, w // 2), (h // 2, 0), (h // 2, w - 1),
            (12, 12),
        ]
        pts.extend(zip(rng.integers(0, h, size=120).tolist(), rng.integers(0, w, size=120).tolist()))
        ys = np.asarray([p[0] for p in pts], dtype=np.intp)
        xs = np.asarray([p[1] for p in pts], dtype=np.intp)

        dy_got, dx_got = _subpixel_centroid_offsets_9nbr(img, ys, xs)
        assert np.allclose(dy_got, dy_ref[ys, xs], atol=1e-6, rtol=1e-6)
        assert np.allclose(dx_got, dx_ref[ys, xs], atol=1e-6, rtol=1e-6)


def test_overrides_and_stage_times_s_telemetry() -> None:
    """Verify `ds_node_override`, `min_chain_px_override`, `step_u_vox_override` take effect
    cleanly and `stage_times_s` contains all 5 stages (`io`, `s1`, `s2_k12`, `s3`, `s4`)."""
    ct_vol, sp_vol, umb = _make_spiral_volume(shape_zyx=(16, 112, 112), n_wraps=3, r0=14.0, pitch=10.0)
    cfg_fine = WholeScrollConfig(
        voxel_um=10.0,
        slab_z_voxels=16,
        z_ray_stride=4,
        min_wrap_pitch_um=80.0,
        mc_recounts=2,
        ds_node_override=10.0,
        min_chain_px_override=5,
        step_u_vox_override=3.5,
        use_native=True,
    )
    cfg_coarse = WholeScrollConfig(
        voxel_um=10.0,
        slab_z_voxels=16,
        z_ray_stride=4,
        min_wrap_pitch_um=80.0,
        mc_recounts=2,
        ds_node_override=40.0,
        min_chain_px_override=8,
        step_u_vox_override=5.5,
        use_native=True,
    )
    res_fine = unwrap_whole_scroll(ct_vol, sp_source=sp_vol, umbilicus_xyz=umb, cfg=cfg_fine)
    res_coarse = unwrap_whole_scroll(ct_vol, sp_source=sp_vol, umbilicus_xyz=umb, cfg=cfg_coarse)

    assert len(res_fine.windings) == 3 and len(res_coarse.windings) == 3
    assert res_fine.diagnostics["ds_node_eff"] == 10.0
    assert res_coarse.diagnostics["ds_node_eff"] == 40.0
    assert res_fine.diagnostics["min_chain_px_eff"] == 5
    assert res_coarse.diagnostics["min_chain_px_eff"] == 8
    assert res_fine.diagnostics["step_u_vox_eff"] == 3.5
    assert res_coarse.diagnostics["step_u_vox_eff"] == 5.5
    # Coarser ds_node MUST produce strictly fewer graph nodes!
    assert res_coarse.diagnostics["n_manifold_nodes"] < res_fine.diagnostics["n_manifold_nodes"]

    for res in (res_fine, res_coarse):
        st = res.diagnostics.get("stage_times_s")
        assert isinstance(st, dict)
        assert set(st.keys()) == {"io", "s1", "s2_k12", "s3", "s4"}
        assert all(isinstance(v, float) and v >= 0.0 for v in st.values())


def test_order_and_stitch_slice_polylines_fast_250_pieces_and_invariants() -> None:
    """Verify O(P log P) `_order_and_stitch_slice_polylines` handles P = 250 chain pieces in < 0.15s,
    stitches cracks & reversed pieces & close hairpins accurately, and NEVER crosses the +x branch cut."""
    cy, cx = 2000.0, 2000.0
    radius = 1200.0
    n_pieces = 250
    # Split a nearly-full circle (staying strictly off +x branch cut: theta in [0.02, 2*pi - 0.02])
    # into 250 small pieces with alternating reversed orientations, 10-px cracks, plus 1 large 120-px tear
    # and a tight 2-px hairpin near the +x branch cut that MUST stay split across y=cy, x>cx!
    all_pts: list[np.ndarray] = []
    all_chain: list[int] = []
    all_nrm: list[np.ndarray] = []
    all_conf: list[float] = []
    all_cert: list[float] = []

    thetas_full = np.linspace(0.015, 2.0 * np.pi - 0.015, n_pieces + 1)
    tear_idx = n_pieces // 2
    for p in range(n_pieces):
        # Skip 5 consecutive pieces (~150 px tear >> max_bridge_px=64) to split the circle into 2 arcs
        if tear_idx <= p < tear_idx + 5:
            continue
        th0 = float(thetas_full[p])
        th1 = float(thetas_full[p + 1])
        # Leave a 10 px gap between pieces (within max_bridge_px=64)
        gap_ang = 10.0 / radius
        th_end = max(th0 + 0.002, th1 - gap_ang)
        ts = np.linspace(th0, th_end, 12)
        pts = np.column_stack([cy + radius * np.sin(ts), cx + radius * np.cos(ts)]).astype(np.float32)
        if p % 3 == 1:
            pts = pts[::-1].copy()  # reversed orientation must stitch cleanly!
        th_m = 0.5 * (th0 + th_end)
        nrm = np.array([math.sin(th_m), math.cos(th_m)], dtype=np.float32)
        all_pts.append(pts)
        all_chain.append(p)
        all_nrm.append(nrm)
        all_conf.append(0.9)
        all_cert.append(0.85)

    # Add 2 pieces straddling the +x branch cut only 2 px apart (y=cy-1 and y=cy+1 at x=cx+radius):
    # MUST NOT bridge across +x cut!
    p_below = np.column_stack([
        np.linspace(cy - 18.0, cy - 1.0, 10),
        np.full(10, cx + radius + 40.0),
    ]).astype(np.float32)
    p_above = np.column_stack([
        np.linspace(cy + 1.0, cy + 18.0, 10),
        np.full(10, cx + radius + 40.0),
    ]).astype(np.float32)
    for k_extra, pe in enumerate((p_below, p_above)):
        all_pts.append(pe)
        all_chain.append(n_pieces + k_extra)
        all_nrm.append(np.array([0.0, 1.0], dtype=np.float32))
        all_conf.append(0.9)
        all_cert.append(0.8)

    # Add a tight 2-px hairpin pair on the -x side (n_dot = cos(60 deg) = 0.50 >= 0.35 -> MUST stitch into 1!)
    hp_a = np.column_stack([np.linspace(cy - 20.0, cy - 1.0, 8), np.full(8, cx - radius - 80.0)]).astype(np.float32)
    hp_b = np.column_stack([np.linspace(cy + 1.0, cy + 16.0, 8), cx - radius - 80.0 - np.linspace(0.0, 15.0, 8)]).astype(np.float32)
    all_pts.extend([hp_a, hp_b])
    all_chain.extend([n_pieces + 2, n_pieces + 3])
    all_nrm.extend([np.array([0.0, -1.0], dtype=np.float32), np.array([math.sin(math.pi / 3.0), -math.cos(math.pi / 3.0)], dtype=np.float32)])
    all_conf.extend([0.9, 0.9])
    all_cert.extend([0.8, 0.8])

    node_ids = list(range(len(all_pts)))
    chain_arr = np.asarray(all_chain, dtype=np.int32)
    nrm_arr = np.asarray(all_nrm, dtype=np.float32)
    conf_arr = np.asarray(all_conf, dtype=np.float32)
    cert_arr = np.asarray(all_cert, dtype=np.float32)

    t0 = time.perf_counter()
    stitched = _order_and_stitch_slice_polylines(
        node_ids, all_pts, chain_arr, nrm_arr, conf_arr, cert_arr, (cy, cx), max_bridge_px=64.0
    )
    dt = time.perf_counter() - t0
    assert dt < 0.15, f"Expected O(P log P) stitching < 0.15s for {len(all_pts)} pieces, took {dt:.3f}s"
    # Expect exactly 5 polylines: 2 halves of the 250-piece circle + 2 split at +x cut + 1 stitched hairpin!
    assert len(stitched) == 5, f"Expected 5 stitched polylines (2 arcs + 2 +x split + 1 hairpin), got {len(stitched)}"
    # Verify NO polyline bridges across the +x branch cut!
    for pts_s, _, _ in stitched:
        dy_s = pts_s[:, 0] - cy
        dx_s = pts_s[:, 1] - cx
        cross = (0.5 * (dx_s[:-1] + dx_s[1:]) > 0.0) & ((dy_s[:-1] * dy_s[1:]) <= 0.0)
        assert not np.any(cross), "Stitched polyline bridged across +x branch cut!"


def test_build_unified_winding_grids_fast_200_polylines_aabb_prefilter() -> None:
    """Verify AABB-prefiltered `_build_unified_winding_grids` links 200 multi-slice polylines
    in < 0.5s with exact connected-component separation."""
    n_z = 5
    n_comp = 40  # 40 spatially separated components x 5 Z-slices = 200 polylines!
    slice_polys: dict[int, list[tuple[np.ndarray, np.ndarray, np.ndarray]]] = {zi: [] for zi in range(n_z)}
    for c in range(n_comp):
        x_base = 100.0 + c * 90.0  # spaced 90 px apart >> max_z_match_px=15 -> 40 distinct components!
        for zi in range(n_z):
            ys = np.linspace(50.0, 120.0, 16, dtype=np.float32)
            xs = np.full(16, x_base + 1.5 * zi, dtype=np.float32)
            pts = np.column_stack([ys, xs])
            cfs = np.full(16, 0.9, dtype=np.float32)
            cts = np.full(16, 0.85, dtype=np.float32)
            slice_polys[zi].append((pts, cfs, cts))

    z_world = np.arange(n_z, dtype=np.float64) * 16.0
    t0 = time.perf_counter()
    grids = _build_unified_winding_grids(
        slice_polys, n_z, z_world, (0.0, 0.0), step_u_vox=9.0, max_z_match_px=15.0, subdivide_z=False
    )
    dt = time.perf_counter() - t0
    assert dt < 0.5, f"Expected AABB-prefiltered grid build < 0.5s for 200 polylines, took {dt:.3f}s"
    assert len(grids) == n_comp, f"Expected {n_comp} distinct connected components, got {len(grids)}"
    for pm, vm, _, _ in grids:
        assert pm.shape[0] == n_z
        assert int(vm.sum()) >= n_z * 4


def test_drifting_umbilicus_and_crosscut_z_link_branch_cut_integrity() -> None:
    """Verify (1) per-slice Edge Family C branch-cut promotion handles a tilted umbilicus cleanly
    without +x seam dislocations, and (2) auto-umbilicus slope clamping blocks spurious per-slice
    Y-drift on asymmetric/cropped slabs (`#422`)."""
    nz, ny, nx = 24, 128, 128
    # Build a 4-wrap spiral whose center shifts smoothly by +6 px in Y across Z (forcing +x cut crossings in Z)
    yy, xx = np.meshgrid(np.arange(ny, dtype=np.float32), np.arange(nx, dtype=np.float32), indexing="ij")
    ct_vol = np.full((nz, ny, nx), 32.0, dtype=np.float32)
    sp_vol = np.zeros((nz, ny, nx), dtype=np.float32)
    umb_true = np.zeros((nz, 3), dtype=np.float64)
    r0, pitch = 15.0, 10.0
    for zi in range(nz):
        cx_z = 64.0
        cy_z = 61.0 + 6.0 * (zi / max(nz - 1, 1))
        umb_true[zi] = [cx_z, cy_z, float(zi)]
        dx = xx - cx_z
        dy = yy - cy_z
        rr = np.hypot(dx, dy)
        th = np.mod(np.arctan2(dy, dx), 2.0 * np.pi)
        w_cont = (rr - r0) / pitch - th / (2.0 * np.pi)
        dist_sheet = np.abs(w_cont - np.rint(w_cont)) * pitch
        in_wraps = (w_cont >= -0.45) & (w_cont <= 3.45)
        sheet_prof = np.exp(-0.5 * (dist_sheet / 1.15) ** 2) * in_wraps.astype(np.float32)
        ct_vol[zi] = np.clip(32.0 + 130.0 * sheet_prof, 0.0, 255.0)
        sp_vol[zi] = (dist_sheet <= 1.35) & in_wraps
    ct_u8 = ct_vol.astype(np.uint8)
    sp_u8 = (sp_vol * 255.0).astype(np.uint8)

    cfg = WholeScrollConfig(
        voxel_um=10.0,
        slab_z_voxels=24,
        z_ray_stride=4,
        min_wrap_pitch_um=80.0,
        mc_recounts=0,
        use_native=True,
    )
    # 1. Explicit tilted umbilicus crossing +x across Z-slices -> 4 unbroken wraps, 0 crossings, 0 flips
    res_tilt = unwrap_whole_scroll(ct_u8, sp_source=sp_u8, umbilicus_xyz=umb_true, cfg=cfg)
    assert len(res_tilt.windings) == 4
    assert res_tilt.diagnostics["total_crossings"] == 0
    assert res_tilt.diagnostics["total_f_smooth"] == 0
    assert res_tilt.diagnostics["collision_rate"] == 0.0
    # Verify outer wrap stays on the SAME winding label at z=2 and z=22 on both sides of +x!
    w_outer = res_tilt.windings[-1]
    z_ok = w_outer.points_xyz[w_outer.valid, 2]
    assert float(z_ok.min()) <= 4.0 and float(z_ok.max()) >= 20.0

    # 2. Auto-umbilicus (`umbilicus_xyz=None`) with asymmetric outer blob on z=0..5 -> cavity-anchored & slope-clamped!
    ct_asym = ct_u8.copy()
    ct_asym[:6, 4:24, 96:124] = 220  # asymmetric bright artifact at top-right corner on low Z
    res_auto = unwrap_whole_scroll(ct_asym, sp_source=sp_u8, umbilicus_xyz=None, cfg=cfg)
    assert res_auto.diagnostics["total_crossings"] == 0
    assert res_auto.diagnostics["total_f_smooth"] == 0
    umb_est = res_auto.umbilicus_xyz
    assert float(np.ptp(umb_est[:, 1])) <= 2.5, f"Expected bounded auto-umbilicus Y-drift <= 2.5 px, got {np.ptp(umb_est[:, 1]):.2f}"
    assert float(np.ptp(umb_est[:, 0])) <= 2.5, f"Expected bounded auto-umbilicus X-drift <= 2.5 px, got {np.ptp(umb_est[:, 0]):.2f}"
    # Enclosed m7 cavity anchor keeps estimated center close to true spiral core (64, 64) despite bright corner artifact!
    assert abs(float(np.median(umb_est[:, 0])) - 64.0) <= 6.0
    assert abs(float(np.median(umb_est[:, 1])) - 64.0) <= 6.0

    # 3. Multi-slab auto-umbilicus (`slab_z_voxels=12`, `umbilicus_xyz=None`) also runs cleanly with bounded drift
    cfg_slab = WholeScrollConfig(
        voxel_um=10.0,
        slab_z_voxels=12,
        slab_overlap_frac=0.35,
        z_ray_stride=2,
        min_wrap_pitch_um=80.0,
        mc_recounts=0,
        use_native=True,
    )
    res_slab = unwrap_whole_scroll(ct_asym, sp_source=sp_u8, umbilicus_xyz=None, cfg=cfg_slab)
    assert res_slab.diagnostics["n_slabs"] >= 2
    assert res_slab.diagnostics["total_crossings"] == 0
    assert res_slab.diagnostics["total_f_smooth"] == 0
    assert float(np.ptp(res_slab.umbilicus_xyz[:, 0])) <= 2.5
    assert float(np.ptp(res_slab.umbilicus_xyz[:, 1])) <= 2.5


def test_cavity_anchored_branch_cut_preserves_labels_across_partial_z_m7_dropout() -> None:
    """Verify cavity-anchored auto-umbilicus + Edge Family C per-slice cross-cut promotion +
    asymmetric Edge Family D preserve all 5 wraps unbroken across a partial-Z NE m7 dropout (`#422`)."""
    nz, ny, nx = 24, 144, 144
    ct_vol, sp_vol, _ = _make_spiral_volume(shape_zyx=(nz, ny, nx), n_wraps=5, r0=14.0, pitch=10.5)
    # Drop m7 ONLY on wrap 2 in the NE quadrant (dx > 0, dy > 0) for the first half of Z (z < 12)
    yy, xx = np.meshgrid(np.arange(ny, dtype=np.float32), np.arange(nx, dtype=np.float32), indexing="ij")
    cy_c, cx_c = 0.5 * (ny - 1), 0.5 * (nx - 1)
    dx, dy = xx - cx_c, yy - cy_c
    rr = np.hypot(dx, dy)
    th = np.mod(np.arctan2(dy, dx), 2.0 * np.pi)
    w_cont = (rr - 14.0) / 10.5 - th / (2.0 * np.pi)
    dropout_mask = (dx > 0.0) & (dy > 0.0) & (w_cont >= 1.55) & (w_cont <= 2.45)
    sp_drop = sp_vol.copy()
    sp_drop[:12, dropout_mask] = 0

    cfg = WholeScrollConfig(
        voxel_um=10.0,
        slab_z_voxels=24,
        z_ray_stride=4,
        min_wrap_pitch_um=85.0,
        mc_recounts=0,
        use_native=True,
    )
    res = unwrap_whole_scroll(ct_vol, sp_source=sp_drop, umbilicus_xyz=None, cfg=cfg)
    assert len(res.windings) == 5, f"Expected all 5 wraps preserved across partial-Z m7 dropout, got {len(res.windings)}"
    assert res.diagnostics["total_crossings"] == 0
    assert res.diagnostics["total_f_smooth"] == 0
    assert res.diagnostics["collision_rate"] == 0.0

    # Verify outer wrap w4 stays continuously on the SAME winding label in NE at BOTH z<=4 and z>=20!
    w_outer = res.windings[-1]
    pts_o = w_outer.points_xyz[w_outer.valid]
    ne_o = (pts_o[:, 0] > cx_c) & (pts_o[:, 1] > cy_c)
    assert ne_o.any()
    z_ne = pts_o[ne_o, 2]
    assert float(z_ne.min()) <= 4.0 and float(z_ne.max()) >= 20.0, (
        f"Outer wrap split in Z across NE m7 dropout: z_ne range [{z_ne.min():.1f}, {z_ne.max():.1f}]"
    )


def test_global_z_lattice_3slab_multi_winding_stitch_zero_fragmentation_and_radial_order() -> None:
    """Verify `#488` global Z-lattice alignment + 2D-XY-per-shared-Z `_stitch_z_slabs`:
    (1) 3+ overlapping slabs with non-stride-multiple slab boundaries preserve exact 1:1 winding count
        (0 fragmentation), strict consecutive +1 radial ordering at all Z levels, x=0, f_smooth=0, coll=0;
    (2) Adversarial 4-slab `_stitch_z_slabs` test with 1-slab wrap dropout + same-slab K12 split +
        local radial inversion + new inner wrap preserves exact 1:1 count & frees `slab_outputs`."""
    # Part 1: End-to-end 3+ slab, 5-wrap spiral with odd nz=55, slab_z=23, dz=4 (non-multiple boundaries!)
    ct_vol, sp_vol, umb = _make_spiral_volume(shape_zyx=(55, 144, 144), n_wraps=5, r0=14.0, pitch=10.0)
    cx, cy = float(umb[0, 0]), float(umb[0, 1])
    wcfg = WholeScrollConfig(
        voxel_um=10.0,
        step_u_um=25.0,
        step_v_um=40.0,
        slab_z_voxels=23,
        slab_overlap_frac=0.30,
        z_ray_stride=4,
        min_wrap_pitch_um=80.0,
        mc_recounts=0,
        use_native=True,
    )
    windings, _, diag = _unwrap_whole_scroll_m7_manifold_slabbed(
        ct_vol,
        sp_vol,
        is_zarr=False,
        sp_is_zarr=False,
        dense_ct=ct_vol,
        dense_sp=sp_vol,
        sh_c=None,
        sp_level=0,
        sp_shape_zyx=sp_vol.shape,
        sp_scale_zyx=(1.0, 1.0, 1.0),
        full_shape_zyx=ct_vol.shape,
        org=np.zeros(3, dtype=np.float64),
        c_lvl=0,
        umbilicus_xyz=umb,
        cfg=wcfg,
        scroll="synthetic_3slab_lattice",
        volume_id="local",
    )
    assert diag["z_lattice_aligned"] is True
    assert diag["n_slabs"] >= 3
    assert diag["shared_z_overlap_slices"] >= 4, f"Expected >=4 exact |dz|==0 shared overlap slices, got {diag}"
    assert len(windings) == 5, f"Expected exact 1:1 count (5 windings, 0 fragmentation), got {len(windings)}"
    assert diag["total_crossings"] == 0
    assert diag["collision_rate"] == 0.0
    assert [w.winding_index for w in windings] == [0, 1, 2, 3, 4]

    # Verify consecutive +1 radial ordering at bottom, middle, AND top Z levels + global Z-lattice rows!
    for z_lo_chk, z_hi_chk in ((0.0, 18.0), (18.0, 38.0), (38.0, 55.0)):
        r_slice = []
        for w in windings:
            assert int(w.diagnostics.get("f_smooth", -1)) == 0
            assert int(w.diagnostics.get("long_edges", -1)) == 0
            assert int(w.diagnostics.get("jacobian_flips", -1)) == 0
            pts = w.points_xyz[w.valid]
            m_z = (pts[:, 2] >= z_lo_chk) & (pts[:, 2] <= z_hi_chk)
            assert m_z.any(), f"Winding {w.name} missing in Z range [{z_lo_chk}, {z_hi_chk}]"
            r_slice.append(float(np.median(np.hypot(pts[m_z, 0] - cx, pts[m_z, 1] - cy))))
        assert all(r_slice[i + 1] > r_slice[i] + 5.0 for i in range(len(r_slice) - 1)), (
            f"Broken consecutive +1 radial order in Z=[{z_lo_chk},{z_hi_chk}]: {r_slice}"
        )

    for w in windings:
        row_zs = [float(np.median(w.points_xyz[r, w.valid[r], 2])) for r in range(w.points_xyz.shape[0]) if w.valid[r].any()]
        assert all(row_zs[i + 1] > row_zs[i] for i in range(len(row_zs) - 1))
        # Every interior global-lattice row (excluding tail endpoint z=54 and its ARAP-coupled neighbor z=52) sits on z % 4 == 0
        for rz in row_zs[:-2]:
            assert abs(rz - round(rz / 4.0) * 4.0) < 0.15, f"Off-lattice Z row {rz} on {w.name}"
        assert abs(row_zs[-2] - round(row_zs[-2] / 4.0) * 4.0) < 0.75, f"Off-lattice penultimate Z row {row_zs[-2]} on {w.name}"

    # Part 2: Adversarial 4-slab direct `_stitch_z_slabs` test (1-slab dropout + K12 split + local inversion + new inner wrap)
    def _mk_wrap(w_idx: int, r_base: float, z_vals: list[float], th_lo: float = 0.08, th_hi: float = 2.0 * math.pi - 0.08) -> WindingSurface:
        th = np.linspace(th_lo, th_hi, 48, dtype=np.float64)
        hh, ww = len(z_vals), len(th)
        pts = np.empty((hh, ww, 3), dtype=np.float64)
        nrm = np.empty((hh, ww, 3), dtype=np.float64)
        for ri, zv in enumerate(z_vals):
            rk = r_base + 10.0 * (th / (2.0 * math.pi))
            pts[ri, :, 0] = cx + rk * np.cos(th)
            pts[ri, :, 1] = cy + rk * np.sin(th)
            pts[ri, :, 2] = zv
            nrm[ri, :, 0] = np.cos(th)
            nrm[ri, :, 1] = np.sin(th)
            nrm[ri, :, 2] = 0.0
        val = np.ones((hh, ww), dtype=bool)
        su = float(np.median(np.linalg.norm(pts[:, 1:] - pts[:, :-1], axis=-1)))
        sv = float(z_vals[1] - z_vals[0])
        return WindingSurface(
            winding_index=w_idx,
            name=f"w{w_idx:03d}",
            mesh_uuid=f"u-{w_idx}",
            points_xyz=pts,
            valid=val,
            normals=nrm,
            confidence=np.ones((hh, ww), dtype=np.float32),
            certificate=np.ones((hh, ww), dtype=np.float32),
            step_u_vox=su,
            step_v_vox=sv,
            voxel_um=10.0,
            area_cm2=1.0,
            diagnostics={"min_gap_um": 100.0},
        )

    radii = [16.0, 26.0, 36.0, 46.0, 56.0, 66.0]
    slab_ints = [(0, 24), (16, 40), (32, 56), (48, 72)]
    z_lists = [
        [0.0, 4.0, 8.0, 12.0, 16.0, 20.0],
        [16.0, 20.0, 24.0, 28.0, 32.0, 36.0],
        [32.0, 36.0, 40.0, 44.0, 48.0, 52.0],
        [48.0, 52.0, 56.0, 60.0, 64.0, 68.0],
    ]
    # Slab 0: wraps 1..5 (inner wrap 0 absent); Slab 1: wraps 1, 3, 4, 5 (wrap 2 drops out! AND 3 & 4 inverted!);
    # Slab 2: wraps 0, 1, 2 (rejoins!), 3 split into two disjoint arcs (re-merges!), 4, 5; Slab 3: all 0..5!
    s0_w = [_mk_wrap(k, radii[k], z_lists[0]) for k in (1, 2, 3, 4, 5)]
    s1_w = [
        _mk_wrap(1, radii[1], z_lists[1]),
        _mk_wrap(4, radii[4], z_lists[1]),  # deliberately inverted before wrap 3!
        _mk_wrap(3, radii[3], z_lists[1]),
        _mk_wrap(5, radii[5], z_lists[1]),
    ]
    s2_w = [
        _mk_wrap(0, radii[0], z_lists[2]),  # brand-new inner wrap
        _mk_wrap(1, radii[1], z_lists[2]),
        _mk_wrap(2, radii[2], z_lists[2]),  # re-appears after 1-slab dropout!
        _mk_wrap(3, radii[3], z_lists[2], th_lo=0.10, th_hi=2.80),  # K12 split part A
        _mk_wrap(4, radii[3], z_lists[2], th_lo=3.30, th_hi=6.10),  # K12 split part B (same radius!)
        _mk_wrap(5, radii[4], z_lists[2]),
        _mk_wrap(6, radii[5], z_lists[2]),
    ]
    s3_w = [_mk_wrap(k, radii[k], z_lists[3]) for k in range(6)]
    slab_outs = [
        (slab_ints[0][0], slab_ints[0][1], s0_w, {}),
        (slab_ints[1][0], slab_ints[1][1], s1_w, {}),
        (slab_ints[2][0], slab_ints[2][1], s2_w, {}),
        (slab_ints[3][0], slab_ints[3][1], s3_w, {}),
    ]
    umb_4 = np.array([[cx, cy, 0.0], [cx, cy, 72.0]], dtype=np.float64)
    stitched, sdiag = _stitch_z_slabs(
        slab_outs,
        slab_ints,
        umb_global=umb_4,
        org=np.zeros(3, dtype=np.float64),
        dz_eff=4,
        est_pitch=10.0,
        sense_global=1,
        cfg=wcfg,
        scroll="synthetic_adversarial_4slab",
        volume_id="local",
    )
    assert len(slab_outs) == 0, "Expected `_stitch_z_slabs` to release `slab_outputs` early for bounded RAM"
    assert len(stitched) == 6, f"Expected exact 6 stitched wraps (0 fragmentation!), got {len(stitched)}"
    assert [w.winding_index for w in stitched] == [0, 1, 2, 3, 4, 5]
    assert sdiag["total_crossings"] == 0
    assert sdiag["collision_rate"] == 0.0
    r_st = []
    for w in stitched:
        assert int(w.diagnostics.get("f_smooth", -1)) == 0
        pts = w.points_xyz[w.valid]
        r_st.append(float(np.median(np.hypot(pts[:, 0] - cx, pts[:, 1] - cy))))
    assert all(r_st[i + 1] > r_st[i] + 5.0 for i in range(len(r_st) - 1)), f"Non-monotone stitched radii: {r_st}"
    # Verify wrap 2 re-joined across the Slab-1 dropout (spans both Z<=12 and Z>=48!)
    z_w2 = stitched[2].points_xyz[stitched[2].valid, 2]
    assert float(z_w2.min()) <= 4.0 and float(z_w2.max()) >= 64.0


def test_ct_only_large_xy_slab_auto_clamp_respects_max_memory_bytes() -> None:
    """Verify `#488` CT-only large-XY slab auto-clamp guarantees `slab_z * H * W * itemsize <= 0.7 * max_memory_bytes`
    (preventing 536.9 MB crop-guard MemoryError on PHercParis3 & PHerc0172)."""
    # 1. Direct formula verification on PHercParis3 / PHerc0172 scale dimensions
    for req_z, ny, nx, itemsize, max_mem in (
        (96, 2500, 2500, 1, 512 * 1024 * 1024),
        (96, 4096, 4096, 1, 512 * 1024 * 1024),
        (96, 4096, 4096, 2, 512 * 1024 * 1024),
        (64, 3072, 3072, 1, 256 * 1024 * 1024),
    ):
        clamped_z = _compute_ct_only_slab_z(req_z, ny, nx, itemsize=itemsize, max_memory_bytes=max_mem, max_ram_gb=3.5)
        assert clamped_z < req_z, f"Expected auto-clamp below {req_z}, got {clamped_z}"
        assert clamped_z * ny * nx * itemsize <= int(0.70 * max_mem) + 1
        assert clamped_z * ny * nx * 4 <= int(0.40 * 3.5 * 1024**3) + 1

    # 2. End-to-end CT-only `unwrap_whole_scroll` on a strict memory-guarded Zarr client:
    # Volume (32, 96, 96) uint8 -> 1 slice = 9,216 B; cap max_memory_bytes = 120,000 B (~13 slices max,
    # 0.7 * cap = 84,000 B -> auto-clamps requested slab_z_voxels=32 down to 9 slices!).
    ct_vol, _, umb = _make_spiral_volume(shape_zyx=(32, 96, 96), n_wraps=3, r0=12.0, pitch=9.5)
    cap_bytes = 120_000

    class _GuardedCTZarr:
        def __init__(self, arr: np.ndarray, max_memory_bytes: int) -> None:
            self._arr = arr
            self.max_memory_bytes = int(max_memory_bytes)
            self.max_read_bytes = 0
            self.n_reads = 0

        def available_levels(self) -> list[str]:
            return ["0"]

        def level_info(self, level: int | str = 0) -> SimpleNamespace:
            return SimpleNamespace(
                shape=self._arr.shape,
                chunks=(16, 64, 64),
                inner_chunks=None,
                sharded=False,
                dtype=self._arr.dtype,
            )

        def read_3d_box(self, z0: int, z1: int, y0: int, y1: int, x0: int, x1: int, *, level: int | str = 0, max_workers: int = 1) -> np.ndarray:
            est_b = int(z1 - z0) * int(y1 - y0) * int(x1 - x0) * int(self._arr.dtype.itemsize)
            if est_b > self.max_memory_bytes:
                raise MemoryError(f"Requested crop ({est_b} B) exceeds max_memory_bytes ({self.max_memory_bytes} B)")
            self.max_read_bytes = max(self.max_read_bytes, est_b)
            self.n_reads += 1
            return self._arr[z0:z1, y0:y1, x0:x1].copy()

    z_cli = _GuardedCTZarr(ct_vol, max_memory_bytes=cap_bytes)
    cfg_ct = WholeScrollConfig(
        voxel_um=10.0,
        slab_z_voxels=32,  # Would be 294,912 B > 120,000 B without auto-clamp!
        slab_overlap_frac=0.25,
        step_u_um=30.0,
        step_v_um=30.0,
        n_angles=96,
        min_wrap_pitch_um=75.0,
        mc_recounts=2,
        ct_only_mode=True,
        use_native=True,
    )
    res = unwrap_whole_scroll(z_cli, sp_source=None, umbilicus_xyz=umb, cfg=cfg_ct, scroll="PHercParis3")
    assert res.mode == "ct_only"
    assert res.diagnostics["ct_only_slab_z_eff"] <= 9
    assert res.diagnostics["n_slabs"] >= 4
    assert z_cli.n_reads >= 4
    assert z_cli.max_read_bytes <= int(0.70 * cap_bytes) + 1
    assert len(res.windings) >= 2
    assert res.diagnostics["total_crossings"] == 0
    assert res.diagnostics["total_f_smooth"] == 0
    assert res.diagnostics["collision_rate"] == 0.0


def test_sparse_large_smooth_normals_and_slab_workers_cfg() -> None:
    """Verify sparse-large normalized-convolution path in `compute_smooth_normals` is fast,
    finite, unit-length, yields `f_smooth == 0` under `enforce_smooth_normal_positivity`,
    and `WholeScrollConfig.slab_workers` defaults to 1 while accepting >1."""
    import time
    from recto_snap.isosurface import enforce_smooth_normal_positivity
    from recto_snap.normal_field import compute_smooth_normals

    assert WholeScrollConfig().slab_workers == 1
    assert WholeScrollConfig(slab_workers=6).slab_workers == 6

    h, w = 600, 600  # 360,000 > 250,000 triggers fast sparse normalized-convolution path
    pts = np.full((h, w, 3), np.nan, dtype=np.float64)
    valid = np.zeros((h, w), dtype=bool)
    for r in range(40, h - 40):
        c0 = max(10, r - 25)
        c1 = min(w - 10, r + 25)
        cc = np.arange(c0, c1, dtype=np.float64)
        pts[r, c0:c1, 0] = 200.0 + cc * 3.0
        pts[r, c0:c1, 1] = 200.0 + r * 3.0 + 2.0 * np.sin(cc * 0.05)
        pts[r, c0:c1, 2] = r * 4.0
        valid[r, c0:c1] = True

    t0 = time.perf_counter()
    nrm = compute_smooth_normals(pts, valid, sigma_cells=2.0)
    dt = time.perf_counter() - t0
    assert dt < 2.0, f"Expected fast sparse compute_smooth_normals (<2s), got {dt:.2f}s"
    assert np.isfinite(nrm).all()
    lens = np.linalg.norm(nrm, axis=-1)
    assert np.allclose(lens, 1.0, atol=1e-6)

    _, vm, nm_out, sm_info = enforce_smooth_normal_positivity(
        pts, valid, 3.0, 4.0, max_edge_factor=2.5, sigma_cells=2.0, allow_inpaint=False
    )
    assert int(vm.sum()) > 10_000
    assert int(sm_info["f_smooth"]) == 0
    assert np.isfinite(nm_out).all()



