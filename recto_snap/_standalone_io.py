"""Self-contained MIT-compatible I/O, tifxyz mesh, and reserved-region primitives.

Vendors the exact runtime surface required by ``recto_snap`` with zero dependency
on any parent workspace directory:

1. **OME-Zarr HTTP/S3 reader** (``S3ZarrClient``, ``ZarrArrayInfo``, ``fetch_s3_json``,
   ``CodecUnavailableError``, ``is_vcd3d_decoder_available``):
   - Zarr v2 multiscales and single-array stores (``blosc``, ``zstd``, ``zlib``,
     ``gzip``, raw).
   - Zarr v3 multiscales including ``sharding_indexed`` via HTTP ``Range`` requests
     (fetching only the shard index footer and requested inner chunk byte ranges).
   - Optional ``vc-delta3d`` codec decoding when ``vc_delta3d`` / ``vcd3d`` is installed.
   - Automatic fallback stripping stale leading ``samples/`` prefixes.
   - Disk cache path resolved from ``S3_CACHE_DIR``, falling back to an existing
     ``.vesuvius-cache/s3-cache`` directory, else ``~/.cache/recto_snap/s3``.

2. **VC3D ``tifxyz`` reader/writer & isometric metrics** (``TifxyzMesh``,
   ``read_tifxyz``, ``write_tifxyz``, ``fetch_tifxyz_from_s3``,
   ``compute_isometric_metrics``):
   - ``meta['scale']`` is ``[scale_x, scale_y]`` in grid steps per full-resolution voxel.
   - ``meta['bbox']`` is ``[[min_x, min_y, min_z], [max_x, max_y, max_z]]``.
   - Invalid vertices use ``mask < 255`` and sentinel coordinates ``(-1, -1, -1)``.

3. **Exact-rational reserved-region guard** (``ELIGIBLE_SCROLLS``,
   ``EligibleScrollSpec``, ``DEFAULT_SAFETY_MARGIN_VOXELS``, ``CUBE_LIMIT_UM``,
   ``ReservedRegionError``, ``original_reserved_start``, ``is_eligible_scroll``,
   ``get_reserved_z_range``, ``assert_crop_allowed``, ``max_crop_voxels_for_2_5mm``,
   ``is_crop_within_2_5mm``, ``reserved_table``, ``update_specs_from_inventory``):
   - Exact ``fractions.Fraction`` enforcement of the highest-z third reserved region
     across all 13 eligible scrolls and all 10 Dec 23 ``ScrollPrize/villa`` issue #3139
     affine z mappings, failing closed on unregistered alternate volumes.
"""

from __future__ import annotations

import gzip
import hashlib
import itertools
import json
import math
import numbers
import os
import threading
import urllib.error
import urllib.request
import zlib
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from fractions import Fraction
from pathlib import Path
from typing import Any, Sequence

import numcodecs
import numpy as np
import requests
import tifffile
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

S3_BASE_URL = "https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/"


def _default_cache_dir() -> Path:
    """Resolve S3 cache dir from ``S3_CACHE_DIR``, existing ``.vesuvius-cache/s3-cache``, or ``~/.cache/recto_snap/s3``."""
    env_dir = os.environ.get("S3_CACHE_DIR")
    if env_dir:
        return Path(env_dir).expanduser()
    here = Path(__file__).resolve()
    for base in (Path.cwd(), *here.parents):
        cand = base / ".vesuvius-cache" / "s3-cache"
        if cand.is_dir():
            return cand
    return Path.home() / ".cache" / "recto_snap" / "s3"


DEFAULT_CACHE_DIR: Path = _default_cache_dir()


def _resolve_cache_dir(cache_dir: str | Path | None) -> Path:
    return Path(cache_dir).expanduser() if cache_dir is not None else _default_cache_dir()


def _atomic_write_bytes(dest: Path, data: bytes) -> None:
    """Write ``data`` to ``dest`` atomically so concurrent warm-up threads never see partial files."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_name(f".{dest.name}.{os.getpid()}.{threading.get_ident()}.tmp")
    tmp.write_bytes(data)
    tmp.replace(dest)


# ---------------------------------------------------------------------------
# 1. Streaming OME-Zarr v2/v3 HTTP/S3 Client
# ---------------------------------------------------------------------------


class CodecUnavailableError(RuntimeError):
    """Raised when a Zarr chunk uses a codec not installed locally (e.g. vc-delta3d)."""


def _try_register_vcd3d() -> Any:
    for modname in ("vc_delta3d", "vcd3d"):
        try:
            mod = __import__(modname)
            if hasattr(mod, "register"):
                try:
                    mod.register()
                except Exception:
                    pass
            return mod
        except ImportError:
            continue
    return None


_VCD3D_MODULE = _try_register_vcd3d()
_VCD3D_AVAILABLE = _VCD3D_MODULE is not None


def _make_session() -> requests.Session:
    s = requests.Session()
    retry = Retry(
        total=3,
        backoff_factor=0.5,
        status_forcelist=(429, 500, 502, 503, 504),
        allowed_methods=("GET", "HEAD"),
    )
    adapter = HTTPAdapter(max_retries=retry, pool_connections=32, pool_maxsize=32)
    s.mount("https://", adapter)
    s.mount("http://", adapter)
    s.headers.update({"User-Agent": "recto-snap/1.0"})
    return s


def _normalize_prefix(path_or_url: str, base_url: str) -> tuple[str, str]:
    """Return ``(resolved_base_url, clean_prefix_with_trailing_slash)``."""
    raw = path_or_url.strip()
    if raw.startswith("s3://vesuvius-challenge-open-data/"):
        raw = raw[len("s3://vesuvius-challenge-open-data/") :]
    elif raw.startswith("http://") or raw.startswith("https://"):
        parts = raw.split("/", 3)
        if len(parts) < 4:
            raise ValueError(f"Invalid S3/HTTP Zarr URL: {path_or_url}")
        base = "/".join(parts[:3]) + "/"
        prefix = parts[3].lstrip("/")
        if not prefix.endswith("/"):
            prefix += "/"
        return base, prefix
    prefix = raw.lstrip("/")
    if not prefix.endswith("/"):
        prefix += "/"
    b = base_url.rstrip("/") + "/"
    return b, prefix


def _cache_key(prefix: str) -> str:
    safe = prefix.strip("/").replace("/", "__")
    if len(safe) <= 120:
        return safe
    h = hashlib.sha256(prefix.encode("utf-8")).hexdigest()[:12]
    return f"{safe[:100]}__{h}"


def _parse_v2_dtype(dtype_str: str) -> np.dtype:
    return np.dtype(dtype_str)


def _parse_v3_dtype(dt: str) -> np.dtype:
    mapping = {
        "uint8": np.uint8,
        "int8": np.int8,
        "uint16": np.uint16,
        "int16": np.int16,
        "uint32": np.uint32,
        "int32": np.int32,
        "float16": np.float16,
        "float32": np.float32,
        "float64": np.float64,
        "bool": np.bool_,
    }
    if dt in mapping:
        return np.dtype(mapping[dt])
    return np.dtype(dt)


def _decode_v2_chunk(raw: bytes, meta: dict[str, Any], chunk_shape: tuple[int, ...]) -> np.ndarray:
    comp = meta.get("compressor")
    buf = raw
    if comp is not None:
        codec = numcodecs.get_codec(comp)
        buf = codec.decode(raw)
    dtype = _parse_v2_dtype(meta["dtype"])
    order = meta.get("order", "C")
    arr = np.frombuffer(buf, dtype=dtype)
    expected = int(np.prod(chunk_shape))
    if arr.size != expected:
        raise ValueError(f"Decoded v2 chunk size {arr.size} != expected {expected} for shape {chunk_shape}")
    return arr.reshape(chunk_shape, order=order)


def _decode_v3_inner_bytes(
    raw: bytes,
    codecs: list[dict[str, Any]],
    chunk_shape: tuple[int, ...],
    dtype: np.dtype,
) -> np.ndarray:
    """Decode Zarr v3 codec pipeline (array -> bytes -> bytes-to-bytes)."""
    buf = raw
    endian = "<"
    for c in reversed(codecs):
        name = c.get("name", "")
        cfg = c.get("configuration", {}) or {}
        if name == "bytes":
            endian = ">" if cfg.get("endian") == "big" else "<"
        elif name == "gzip":
            buf = gzip.decompress(buf)
        elif name == "zlib":
            buf = zlib.decompress(buf)
        elif name == "blosc":
            cname = cfg.get("cname", "zstd")
            clevel = cfg.get("clevel", 3)
            shuffle_str = cfg.get("shuffle", "noshuffle")
            sh_map = {"noshuffle": 0, "shuffle": 1, "bitshuffle": 2}
            codec = numcodecs.Blosc(cname=cname, clevel=clevel, shuffle=sh_map.get(shuffle_str, 0))
            buf = codec.decode(buf)
        elif name == "zstd":
            codec = numcodecs.Zstd(level=cfg.get("level", 3))
            buf = codec.decode(buf)
        elif name == "crc32c":
            if len(buf) < 4:
                raise ValueError("crc32c payload shorter than 4 bytes")
            buf = buf[:-4]
        elif name in ("vc-delta3d", "vcd3d"):
            if not _VCD3D_AVAILABLE:
                raise CodecUnavailableError(
                    "Chunk uses Zarr v3 codec 'vc-delta3d', which requires the native "
                    "vc-delta3d decoder package (install with `pip install recto-snap[vc-delta3d]`)."
                )
            expected_bytes = int(np.prod(chunk_shape)) * dtype.itemsize
            if hasattr(_VCD3D_MODULE, "decompress"):
                buf = _VCD3D_MODULE.decompress(buf, expected_bytes)
            else:
                codec = numcodecs.get_codec({"id": name, **cfg})
                buf = codec.decode(buf)
        elif name == "transpose":
            raise NotImplementedError("Zarr v3 transpose codec decoding not yet implemented")
        else:
            raise CodecUnavailableError(f"Unsupported Zarr v3 codec: {name!r} ({cfg})")
    dt = dtype.newbyteorder(endian) if dtype.itemsize > 1 else dtype
    arr = np.frombuffer(buf, dtype=dt)
    expected = int(np.prod(chunk_shape))
    if arr.size != expected:
        raise ValueError(f"Decoded v3 chunk size {arr.size} != expected {expected} for shape {chunk_shape}")
    return arr.reshape(chunk_shape).astype(dtype, copy=False)


@dataclass
class ZarrArrayInfo:
    """Metadata descriptor for one resolution level of an OME-Zarr array."""

    level: str
    zarr_format: int
    shape: tuple[int, ...]
    chunks: tuple[int, ...]
    dtype: np.dtype
    fill_value: Any
    separator: str
    sharded: bool
    inner_chunks: tuple[int, ...] | None
    voxel_scale_um: tuple[float, ...] | None
    raw_meta: dict[str, Any]

    def summary(self) -> dict[str, Any]:
        return {
            "level": self.level,
            "zarr_format": self.zarr_format,
            "shape": list(self.shape),
            "chunks": list(self.chunks),
            "inner_chunks": list(self.inner_chunks) if self.inner_chunks else None,
            "sharded": self.sharded,
            "dtype": str(self.dtype),
            "separator": self.separator,
            "voxel_scale_um": list(self.voxel_scale_um) if self.voxel_scale_um else None,
        }


class S3ZarrClient:
    """Streaming HTTP client for Vesuvius Challenge OME-Zarr v2/v3 volumes."""

    def __init__(
        self,
        path_or_url: str,
        *,
        base_url: str = S3_BASE_URL,
        cache_dir: str | Path | None = None,
        timeout: int = 30,
        max_memory_bytes: int = 512 * 1024 * 1024,
        disk_cache: bool = True,
        chunk_cache_bytes: int = 0,
    ) -> None:
        self.base_url, self.prefix = _normalize_prefix(path_or_url, base_url)
        self.disk_cache = bool(disk_cache)
        self.chunk_cache_bytes = max(0, int(chunk_cache_bytes))
        self.cache_dir = _resolve_cache_dir(cache_dir)
        if self.disk_cache:
            self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.timeout = int(timeout)
        self.max_memory_bytes = int(max_memory_bytes)
        self._tls = threading.local()
        self._lock = threading.Lock()
        self._meta_cache: dict[str, ZarrArrayInfo] = {}
        self._json_cache: dict[str, dict[str, Any] | None] = {}
        self._shard_index_cache: dict[str, np.ndarray | None] = {}
        self._shard_locks: dict[str, threading.Lock] = {}
        self._chunk_lru: OrderedDict[tuple[Any, ...], bytes] = OrderedDict()
        self._chunk_lru_bytes: int = 0
        self.zarr_format: int = 0
        self.root_meta: dict[str, Any] = {}
        self.multiscales: list[dict[str, Any]] = []
        self._resolve_root()

    def clear_chunk_cache(self) -> None:
        """Reclaim all compressed raw chunks held in the bounded RAM LRU cache."""
        with self._lock:
            self._chunk_lru.clear()
            self._chunk_lru_bytes = 0

    def _lru_get(self, key: tuple[Any, ...]) -> bytes | None:
        if self.chunk_cache_bytes <= 0:
            return None
        with self._lock:
            raw = self._chunk_lru.get(key)
            if raw is not None:
                self._chunk_lru.move_to_end(key)
            return raw

    def _lru_put(self, key: tuple[Any, ...], raw: bytes) -> None:
        cap = self.chunk_cache_bytes
        if cap <= 0:
            return
        nb = max(16, len(raw))
        if nb > cap:
            return
        with self._lock:
            old = self._chunk_lru.pop(key, None)
            if old is not None:
                self._chunk_lru_bytes -= max(16, len(old))
            self._chunk_lru[key] = raw
            self._chunk_lru_bytes += nb
            self._chunk_lru.move_to_end(key)
            while self._chunk_lru_bytes > cap and self._chunk_lru:
                _, evicted = self._chunk_lru.popitem(last=False)
                self._chunk_lru_bytes -= max(16, len(evicted))

    @property
    def _session(self) -> requests.Session:
        sess = getattr(self._tls, "session", None)
        if sess is None:
            sess = _make_session()
            self._tls.session = sess
        return sess

    @property
    def store_cache_dir(self) -> Path:
        d = self.cache_dir / "zarr" / _cache_key(self.prefix)
        if self.disk_cache:
            d.mkdir(parents=True, exist_ok=True)
        return d

    @property
    def resolved_url(self) -> str:
        return self.base_url + self.prefix

    def _http_get(self, rel_path: str, *, byte_range: tuple[int, int] | None = None) -> bytes | None:
        url = self.base_url + self.prefix + rel_path.lstrip("/")
        headers: dict[str, str] = {}
        if byte_range is not None:
            lo, hi = byte_range
            headers["Range"] = f"bytes={lo}-{hi}"
        resp = self._session.get(url, headers=headers, timeout=self.timeout)
        if resp.status_code == 404:
            return None
        resp.raise_for_status()
        return resp.content

    def _http_head_size(self, rel_path: str) -> int | None:
        url = self.base_url + self.prefix + rel_path.lstrip("/")
        resp = self._session.head(url, timeout=self.timeout)
        if resp.status_code == 404:
            return None
        resp.raise_for_status()
        cl = resp.headers.get("Content-Length")
        return int(cl) if cl is not None else None

    def _get_json_cached(self, rel_path: str) -> dict[str, Any] | None:
        cache_k = self.prefix + rel_path.lstrip("/")
        with self._lock:
            if cache_k in self._json_cache:
                return self._json_cache[cache_k]
        dest = self.store_cache_dir / rel_path.lstrip("/") if self.disk_cache else None
        if dest is not None and dest.exists():
            obj = json.loads(dest.read_text(encoding="utf-8"))
            with self._lock:
                self._json_cache[cache_k] = obj
            return obj
        raw = self._http_get(rel_path)
        if raw is None:
            with self._lock:
                self._json_cache[cache_k] = None
            return None
        if raw[:2] == b"\x1f\x8b":
            raw = gzip.decompress(raw)
        obj = json.loads(raw.decode("utf-8"))
        if dest is not None:
            _atomic_write_bytes(dest, raw)
        with self._lock:
            self._json_cache[cache_k] = obj
        return obj

    def _resolve_root(self) -> None:
        candidates = [self.prefix]
        if self.prefix.startswith("samples/"):
            candidates.append(self.prefix[len("samples/") :])

        for cand in candidates:
            self.prefix = cand
            z3 = self._get_json_cached("zarr.json")
            if z3 is not None:
                self.zarr_format = 3
                self.root_meta = z3
                ome = z3.get("attributes", {}).get("ome", {})
                self.multiscales = ome.get("multiscales", z3.get("attributes", {}).get("multiscales", []))
                return
            z2 = self._get_json_cached(".zattrs")
            if z2 is not None:
                self.zarr_format = 2
                self.root_meta = z2
                self.multiscales = z2.get("multiscales", [])
                return
            z2_arr = self._get_json_cached(".zarray")
            if z2_arr is not None:
                self.zarr_format = 2
                self.root_meta = {"single_array": True}
                self.multiscales = []
                return

        raise FileNotFoundError(
            f"Could not find Zarr v2 (.zattrs/.zarray) or v3 (zarr.json) at {self.base_url}{candidates[0]}"
        )

    def _scale_for_level(self, level: str) -> tuple[float, ...] | None:
        for ms in self.multiscales:
            for ds in ms.get("datasets", []):
                if str(ds.get("path")) == str(level):
                    for tr in ds.get("coordinateTransformations", []):
                        if tr.get("type") == "scale" and "scale" in tr:
                            return tuple(float(x) for x in tr["scale"])
        return None

    def available_levels(self) -> list[str]:
        if self.root_meta.get("single_array"):
            return ["."]
        levels: list[str] = []
        for ms in self.multiscales:
            for ds in ms.get("datasets", []):
                if "path" in ds:
                    levels.append(str(ds["path"]))
        return levels or ["0"]

    def level_info(self, level: str | int = 0) -> ZarrArrayInfo:
        lv = "." if self.root_meta.get("single_array") else str(level)
        with self._lock:
            cached = self._meta_cache.get(lv)
        if cached is not None:
            return cached

        prefix = "" if lv == "." else f"{lv}/"
        if self.zarr_format == 3:
            meta = self._get_json_cached(f"{prefix}zarr.json")
            if meta is None:
                raise FileNotFoundError(f"Missing Zarr v3 array metadata: {self.resolved_url}{prefix}zarr.json")
            shape = tuple(int(x) for x in meta["shape"])
            chunks = tuple(int(x) for x in meta["chunk_grid"]["configuration"]["chunk_shape"])
            sep = meta.get("chunk_key_encoding", {}).get("configuration", {}).get("separator", "/")
            codecs = meta.get("codecs", [])
            sharded = any(c.get("name") == "sharding_indexed" for c in codecs)
            inner_chunks = None
            if sharded:
                scfg = next(c["configuration"] for c in codecs if c.get("name") == "sharding_indexed")
                inner_chunks = tuple(int(x) for x in scfg["chunk_shape"])
            info = ZarrArrayInfo(
                level=lv,
                zarr_format=3,
                shape=shape,
                chunks=chunks,
                dtype=_parse_v3_dtype(meta["data_type"]),
                fill_value=meta.get("fill_value", 0),
                separator=sep,
                sharded=sharded,
                inner_chunks=inner_chunks,
                voxel_scale_um=self._scale_for_level(lv),
                raw_meta=meta,
            )
        else:
            meta = self._get_json_cached(f"{prefix}.zarray")
            if meta is None:
                raise FileNotFoundError(f"Missing Zarr v2 array metadata: {self.resolved_url}{prefix}.zarray")
            info = ZarrArrayInfo(
                level=lv,
                zarr_format=2,
                shape=tuple(int(x) for x in meta["shape"]),
                chunks=tuple(int(x) for x in meta["chunks"]),
                dtype=_parse_v2_dtype(meta["dtype"]),
                fill_value=meta.get("fill_value", 0),
                separator=meta.get("dimension_separator", "."),
                sharded=False,
                inner_chunks=None,
                voxel_scale_um=self._scale_for_level(lv),
                raw_meta=meta,
            )
        with self._lock:
            self._meta_cache[lv] = info
        return info

    def _chunk_rel_path(self, info: ZarrArrayInfo, idx: tuple[int, ...]) -> str:
        key = info.separator.join(str(i) for i in idx)
        if info.zarr_format == 3:
            key = "c" + info.separator + key
        return key if info.level == "." else f"{info.level}/{key}"

    def _fetch_v2_chunk(self, info: ZarrArrayInfo, idx: tuple[int, ...]) -> np.ndarray:
        lru_k = ("v2", info.level, idx)
        hit = self._lru_get(lru_k)
        if hit is not None:
            return (
                np.full(info.chunks, info.fill_value or 0, dtype=info.dtype)
                if not hit
                else _decode_v2_chunk(hit, info.raw_meta, info.chunks)
            )
        rel = self._chunk_rel_path(info, idx)
        dest = (self.store_cache_dir / "chunks" / rel) if self.disk_cache else None
        if dest is not None and dest.exists():
            raw = dest.read_bytes()
            self._lru_put(lru_k, raw)
            return (
                np.full(info.chunks, info.fill_value or 0, dtype=info.dtype)
                if not raw
                else _decode_v2_chunk(raw, info.raw_meta, info.chunks)
            )
        raw = self._http_get(rel)
        if raw is None:
            if dest is not None:
                _atomic_write_bytes(dest, b"")
            self._lru_put(lru_k, b"")
            return np.full(info.chunks, info.fill_value or 0, dtype=info.dtype)
        if dest is not None:
            _atomic_write_bytes(dest, raw)
        self._lru_put(lru_k, raw)
        return _decode_v2_chunk(raw, info.raw_meta, info.chunks)

    def _fetch_v3_regular_chunk(self, info: ZarrArrayInfo, idx: tuple[int, ...]) -> np.ndarray:
        lru_k = ("v3", info.level, idx)
        hit = self._lru_get(lru_k)
        if hit is not None:
            return (
                np.full(info.chunks, info.fill_value or 0, dtype=info.dtype)
                if not hit
                else _decode_v3_inner_bytes(hit, info.raw_meta["codecs"], info.chunks, info.dtype)
            )
        rel = self._chunk_rel_path(info, idx)
        dest = (self.store_cache_dir / "chunks" / rel) if self.disk_cache else None
        if dest is not None and dest.exists():
            raw = dest.read_bytes()
            self._lru_put(lru_k, raw)
            return (
                np.full(info.chunks, info.fill_value or 0, dtype=info.dtype)
                if not raw
                else _decode_v3_inner_bytes(raw, info.raw_meta["codecs"], info.chunks, info.dtype)
            )
        raw = self._http_get(rel)
        if raw is None:
            if dest is not None:
                _atomic_write_bytes(dest, b"")
            self._lru_put(lru_k, b"")
            return np.full(info.chunks, info.fill_value or 0, dtype=info.dtype)
        if dest is not None:
            _atomic_write_bytes(dest, raw)
        self._lru_put(lru_k, raw)
        return _decode_v3_inner_bytes(raw, info.raw_meta["codecs"], info.chunks, info.dtype)

    def _load_shard_index(self, info: ZarrArrayInfo, shard_idx: tuple[int, ...]) -> np.ndarray | None:
        """Fetch and parse only the Zarr v3 ``sharding_indexed`` index table via HTTP Range."""
        rel = self._chunk_rel_path(info, shard_idx)
        with self._lock:
            if rel in self._shard_index_cache:
                return self._shard_index_cache[rel]
            slock = self._shard_locks.setdefault(rel, threading.Lock())

        with slock:
            with self._lock:
                if rel in self._shard_index_cache:
                    return self._shard_index_cache[rel]

            dest = (self.store_cache_dir / "shard_indices" / (rel + ".idx.bin")) if self.disk_cache else None
            scfg = next(c["configuration"] for c in info.raw_meta["codecs"] if c.get("name") == "sharding_indexed")
            inner = tuple(int(x) for x in scfg["chunk_shape"])
            grid = tuple(math.ceil(s / c) for s, c in zip(info.chunks, inner))
            n_inner = int(np.prod(grid))
            has_crc = any(c.get("name") == "crc32c" for c in scfg.get("index_codecs", []))
            idx_bytes_len = n_inner * 16 + (4 if has_crc else 0)
            idx_loc = scfg.get("index_location", "end")

            if dest is not None and dest.exists():
                raw_idx = dest.read_bytes()
                if not raw_idx:
                    with self._lock:
                        self._shard_index_cache[rel] = None
                    return None
            else:
                if idx_loc == "start":
                    raw_idx = self._http_get(rel, byte_range=(0, idx_bytes_len - 1))
                else:
                    total = self._http_head_size(rel)
                    if total is None:
                        if dest is not None:
                            _atomic_write_bytes(dest, b"")
                        with self._lock:
                            self._shard_index_cache[rel] = None
                        return None
                    raw_idx = self._http_get(rel, byte_range=(max(0, total - idx_bytes_len), total - 1))
                if raw_idx is None:
                    if dest is not None:
                        _atomic_write_bytes(dest, b"")
                    with self._lock:
                        self._shard_index_cache[rel] = None
                    return None
                if dest is not None:
                    _atomic_write_bytes(dest, raw_idx)

            payload = raw_idx[:-4] if has_crc else raw_idx
            if len(payload) != n_inner * 16:
                raise ValueError(f"Unexpected shard index length {len(payload)} != {n_inner * 16} for {rel}")
            table = np.frombuffer(payload, dtype="<u8").reshape(*grid, 2)
            with self._lock:
                self._shard_index_cache[rel] = table
            return table

    def _fetch_v3_sharded_inner_chunk(
        self,
        info: ZarrArrayInfo,
        shard_idx: tuple[int, ...],
        inner_idx: tuple[int, ...],
    ) -> np.ndarray:
        assert info.inner_chunks is not None
        lru_k = ("v3s", info.level, shard_idx, inner_idx)
        scfg = next(c["configuration"] for c in info.raw_meta["codecs"] if c.get("name") == "sharding_indexed")
        hit = self._lru_get(lru_k)
        if hit is not None:
            return (
                np.full(info.inner_chunks, info.fill_value or 0, dtype=info.dtype)
                if not hit
                else _decode_v3_inner_bytes(hit, scfg.get("codecs", []), info.inner_chunks, info.dtype)
            )
        table = self._load_shard_index(info, shard_idx)
        if table is None:
            self._lru_put(lru_k, b"")
            return np.full(info.inner_chunks, info.fill_value or 0, dtype=info.dtype)
        offset, nbytes = (int(table[inner_idx][0]), int(table[inner_idx][1]))
        u64_max = (1 << 64) - 1
        if (offset == u64_max and nbytes == u64_max) or nbytes == 0:
            self._lru_put(lru_k, b"")
            return np.full(info.inner_chunks, info.fill_value or 0, dtype=info.dtype)

        rel = self._chunk_rel_path(info, shard_idx)
        inner_key = "_".join(str(i) for i in inner_idx)
        dest = (self.store_cache_dir / "sharded_inner" / rel / f"{inner_key}.bin") if self.disk_cache else None
        if dest is not None and dest.exists():
            raw = dest.read_bytes()
        else:
            raw = self._http_get(rel, byte_range=(offset, offset + nbytes - 1))
            if raw is None:
                self._lru_put(lru_k, b"")
                return np.full(info.inner_chunks, info.fill_value or 0, dtype=info.dtype)
            if dest is not None:
                _atomic_write_bytes(dest, raw)
        self._lru_put(lru_k, raw)
        return _decode_v3_inner_bytes(raw, scfg.get("codecs", []), info.inner_chunks, info.dtype)

    def _fetch_unit_chunk(self, info: ZarrArrayInfo, idx: tuple[int, ...]) -> np.ndarray:
        """Fetch and decode one unit chunk (regular v2/v3 or sharded v3 inner chunk)."""
        if info.zarr_format == 2:
            return self._fetch_v2_chunk(info, idx)
        if info.sharded:
            assert info.inner_chunks is not None
            per_shard = tuple(s // c for s, c in zip(info.chunks, info.inner_chunks))
            s_idx = tuple(i // p for i, p in zip(idx, per_shard))
            in_idx = tuple(i % p for i, p in zip(idx, per_shard))
            return self._fetch_v3_sharded_inner_chunk(info, s_idx, in_idx)
        return self._fetch_v3_regular_chunk(info, idx)

    def read_crop(
        self,
        slices: tuple[slice, ...],
        *,
        level: str | int = 0,
        max_workers: int = 1,
    ) -> np.ndarray:
        """Read an arbitrary N-D subvolume (typically 3D ``(z, y, x)``) on demand.

        When ``max_workers > 1`` and multiple chunks overlap the crop, fetches and assembles
        chunks directly into ``out`` in a single concurrent pass (zero duplicate reads).
        """
        info = self.level_info(level)
        if len(slices) != len(info.shape):
            raise ValueError(f"Expected {len(info.shape)} slices for shape {info.shape}, got {len(slices)}")

        norm_slices: list[tuple[int, int]] = []
        for s, dim in zip(slices, info.shape):
            start, stop, step = s.indices(dim)
            if step != 1:
                raise ValueError(f"Only step=1 slices supported in read_crop, got step={step}")
            if stop < start:
                raise ValueError(f"Invalid slice [{start}, {stop})")
            norm_slices.append((start, stop))

        out_shape = tuple(b - a for a, b in norm_slices)
        est_bytes = int(np.prod(out_shape)) * info.dtype.itemsize
        if est_bytes > self.max_memory_bytes:
            raise MemoryError(
                f"Requested crop {out_shape} ({est_bytes / 1e6:.1f} MB) exceeds "
                f"max_memory_bytes ({self.max_memory_bytes / 1e6:.1f} MB)."
            )

        out = np.full(out_shape, info.fill_value or 0, dtype=info.dtype)
        if est_bytes == 0:
            return out

        unit_chunks = info.inner_chunks if (info.sharded and info.inner_chunks is not None) else info.chunks
        ranges = [range(a // c, (b - 1) // c + 1) for (a, b), c in zip(norm_slices, unit_chunks)]
        coords = list(itertools.product(*ranges))

        def _copy_one(idx: tuple[int, ...]) -> None:
            chunk = self._fetch_unit_chunk(info, idx)
            dst_sl = []
            src_sl = []
            for axis in range(len(info.shape)):
                c0 = idx[axis] * unit_chunks[axis]
                c1 = c0 + unit_chunks[axis]
                lo = max(norm_slices[axis][0], c0)
                hi = min(norm_slices[axis][1], c1)
                dst_sl.append(slice(lo - norm_slices[axis][0], hi - norm_slices[axis][0]))
                src_sl.append(slice(lo - c0, hi - c0))
            out[tuple(dst_sl)] = chunk[tuple(src_sl)]

        nw = max(1, int(max_workers))
        if nw > 1 and len(coords) > 1:
            with ThreadPoolExecutor(max_workers=min(nw, len(coords))) as pool:
                list(pool.map(_copy_one, coords))
        else:
            for idx in coords:
                _copy_one(idx)

        return out

    def read_z_slices(
        self,
        z_indices: Sequence[int],
        y0: int,
        y1: int,
        x0: int,
        x1: int,
        *,
        level: str | int = 0,
        max_workers: int = 16,
    ) -> np.ndarray:
        """Read arbitrary Z-slices over ``[y0:y1, x0:x1]``, fetching & decoding each unique
        covering 3D chunk AT MOST ONCE concurrently via ``ThreadPoolExecutor``.

        Preserves exact order and duplicates in ``z_indices`` and immediately releases each
        decoded 3D chunk after scattering its matching Z-rows into ``out``.
        """
        info = self.level_info(level)
        if len(info.shape) != 3:
            raise ValueError(f"read_z_slices requires a 3D array, got shape {info.shape}")
        nz_dim, ny_dim, nx_dim = (int(v) for v in info.shape)
        ya, yb, _ = slice(int(y0), int(y1)).indices(ny_dim)
        xa, xb, _ = slice(int(x0), int(x1)).indices(nx_dim)
        if yb < ya or xb < xa:
            raise ValueError(f"Invalid XY bounds y=[{ya},{yb}), x=[{xa},{xb})")

        z_list: list[int] = []
        for zv in z_indices:
            zi = int(zv)
            if zi < 0:
                zi += nz_dim
            if zi < 0 or zi >= nz_dim:
                raise IndexError(f"z index {zv} out of bounds for axis 0 with size {nz_dim}")
            z_list.append(zi)

        out_shape = (len(z_list), yb - ya, xb - xa)
        out = np.full(out_shape, info.fill_value or 0, dtype=info.dtype)
        if out.size == 0:
            return out

        unit_chunks = info.inner_chunks if (info.sharded and info.inner_chunks is not None) else info.chunks
        cz, cy, cx = (int(c) for c in unit_chunks)

        by_iz: dict[int, list[tuple[int, int]]] = {}
        for out_row, zi in enumerate(z_list):
            iz = zi // cz
            by_iz.setdefault(iz, []).append((out_row, zi - iz * cz))

        iy_range = range(ya // cy, (yb - 1) // cy + 1)
        ix_range = range(xa // cx, (xb - 1) // cx + 1)
        coords = [
            (iz, iy, ix)
            for iz in sorted(by_iz.keys())
            for iy in iy_range
            for ix in ix_range
        ]

        def _process_chunk(idx: tuple[int, int, int]) -> None:
            iz, iy, ix = idx
            chunk = self._fetch_unit_chunk(info, idx)
            c_y0 = iy * cy
            c_x0 = ix * cx
            ylo = max(ya, c_y0)
            yhi = min(yb, c_y0 + cy)
            xlo = max(xa, c_x0)
            xhi = min(xb, c_x0 + cx)
            dst_y = slice(ylo - ya, yhi - ya)
            dst_x = slice(xlo - xa, xhi - xa)
            src_y = slice(ylo - c_y0, yhi - c_y0)
            src_x = slice(xlo - c_x0, xhi - c_x0)
            for out_row, lz in by_iz[iz]:
                out[out_row, dst_y, dst_x] = chunk[lz, src_y, src_x]

        nw = max(1, int(max_workers))
        if nw > 1 and len(coords) > 1:
            with ThreadPoolExecutor(max_workers=min(nw, len(coords))) as pool:
                list(pool.map(_process_chunk, coords))
        else:
            for idx in coords:
                _process_chunk(idx)

        return out

    def read_3d_box(
        self,
        z0: int,
        z1: int,
        y0: int,
        y1: int,
        x0: int,
        x1: int,
        *,
        level: str | int = 0,
        max_workers: int = 1,
    ) -> np.ndarray:
        """Convenience wrapper for half-open 3D box ``[z0:z1, y0:y1, x0:x1]``."""
        return self.read_crop(
            (slice(z0, z1), slice(y0, y1), slice(x0, x1)),
            level=level,
            max_workers=max_workers,
        )

    def fetch_json_object(self, rel_path: str) -> dict[str, Any]:
        """Download and cache an auxiliary JSON file (e.g., umbilicus or transform) from S3."""
        full = rel_path.lstrip("/")
        cache_k = "obj::" + full
        with self._lock:
            if cache_k in self._json_cache and self._json_cache[cache_k] is not None:
                return self._json_cache[cache_k]  # type: ignore[return-value]
        dest = (self.cache_dir / "objects" / _cache_key(full)) if self.disk_cache else None
        if dest is not None and dest.exists():
            obj = json.loads(dest.read_text(encoding="utf-8"))
            with self._lock:
                self._json_cache[cache_k] = obj
            return obj
        url = self.base_url + full
        resp = self._session.get(url, timeout=self.timeout)
        resp.raise_for_status()
        raw = resp.content
        if raw[:2] == b"\x1f\x8b":
            raw = gzip.decompress(raw)
        if dest is not None:
            _atomic_write_bytes(dest, raw)
        obj = json.loads(raw.decode("utf-8"))
        with self._lock:
            self._json_cache[cache_k] = obj
        return obj


def fetch_s3_json(
    s3_path: str,
    *,
    base_url: str = S3_BASE_URL,
    cache_dir: str | Path | None = None,
    timeout: int = 30,
) -> dict[str, Any]:
    """Standalone cached helper to fetch any JSON object from S3."""
    clean = s3_path.strip()
    if clean.startswith("s3://vesuvius-challenge-open-data/"):
        clean = clean[len("s3://vesuvius-challenge-open-data/") :]
    clean = clean.lstrip("/")
    dest = _resolve_cache_dir(cache_dir) / "objects" / _cache_key(clean)
    if dest.exists():
        return json.loads(dest.read_text(encoding="utf-8"))
    url = base_url.rstrip("/") + "/" + clean
    resp = _make_session().get(url, timeout=timeout)
    resp.raise_for_status()
    raw = resp.content
    if raw[:2] == b"\x1f\x8b":
        raw = gzip.decompress(raw)
    _atomic_write_bytes(dest, raw)
    return json.loads(raw.decode("utf-8"))


def is_vcd3d_decoder_available() -> bool:
    """Return True if a native ``vc-delta3d`` codec decoder package is importable."""
    return _VCD3D_AVAILABLE


# ---------------------------------------------------------------------------
# 2. VC3D tifxyz Reader/Writer & Isometric Metrics
# ---------------------------------------------------------------------------


@dataclass
class TifxyzMesh:
    """In-memory representation of a VC3D ``tifxyz`` surface patch."""

    x: np.ndarray  # float32 (H, W)
    y: np.ndarray  # float32 (H, W)
    z: np.ndarray  # float32 (H, W)
    mask: np.ndarray  # uint8 (H, W); strictly 255 == valid
    meta: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.x = np.asarray(self.x, dtype=np.float32)
        self.y = np.asarray(self.y, dtype=np.float32)
        self.z = np.asarray(self.z, dtype=np.float32)
        self.mask = np.asarray(self.mask, dtype=np.uint8)
        if not (self.x.ndim == 2 and self.x.shape == self.y.shape == self.z.shape == self.mask.shape):
            raise ValueError(
                f"tifxyz arrays must be matching 2D shapes, got "
                f"x={self.x.shape}, y={self.y.shape}, z={self.z.shape}, mask={self.mask.shape}"
            )

    @property
    def shape(self) -> tuple[int, int]:
        return (int(self.x.shape[0]), int(self.x.shape[1]))

    @property
    def scale(self) -> tuple[float, float]:
        """VC3D grid scale ``(scale_x, scale_y)`` in stored grid steps per full-res voxel."""
        sc = self.meta.get("scale", [0.05, 0.05])
        if isinstance(sc, (int, float)):
            sx = sy = float(sc)
        elif len(sc) >= 2:
            sx, sy = float(sc[0]), float(sc[1])
        else:
            sx, sy = 0.05, 0.05
        if not (math.isfinite(sx) and math.isfinite(sy) and sx > 0.0 and sy > 0.0):
            raise ValueError(f"tifxyz meta['scale'] must contain two positive finite values, got {sc!r}")
        return (sx, sy)

    @property
    def step_voxels_yx(self) -> tuple[float, float]:
        """Nominal full-resolution voxel spacing per grid step ``(row_step_v, col_step_u)``."""
        sx, sy = self.scale
        return (1.0 / sy, 1.0 / sx)

    def valid_mask(self, *, strict_sentinel: bool = True) -> np.ndarray:
        """Boolean mask of valid vertices (strictly ``mask == 255``, finite, non-``-1``)."""
        valid = self.mask == 255
        valid &= np.isfinite(self.x) & np.isfinite(self.y) & np.isfinite(self.z)
        if strict_sentinel:
            sentinel = (self.x <= -0.5) & (self.y <= -0.5) & (self.z <= -0.5)
            single_neg1 = (self.x == -1.0) | (self.y == -1.0) | (self.z == -1.0)
            valid &= ~(sentinel | single_neg1)
        return valid

    def coords_xyz(self, *, masked_nan: bool = False) -> np.ndarray:
        """Return ``(H, W, 3)`` array in ``(x, y, z)`` order."""
        pts = np.stack([self.x, self.y, self.z], axis=-1).astype(np.float32, copy=True)
        if masked_nan:
            pts[~self.valid_mask()] = np.nan
        return pts

    def coords_zyx(self, *, masked_nan: bool = False) -> np.ndarray:
        """Return ``(H, W, 3)`` array in ``(z, y, x)`` order."""
        pts = np.stack([self.z, self.y, self.x], axis=-1).astype(np.float32, copy=True)
        if masked_nan:
            pts[~self.valid_mask()] = np.nan
        return pts


def _compute_bbox(x: np.ndarray, y: np.ndarray, z: np.ndarray, valid: np.ndarray) -> list[list[float]]:
    if not np.any(valid):
        return [[0.0, 0.0, 0.0], [0.0, 0.0, 0.0]]
    return [
        [float(x[valid].min()), float(y[valid].min()), float(z[valid].min())],
        [float(x[valid].max()), float(y[valid].max()), float(z[valid].max())],
    ]


def read_tifxyz(path: str | Path) -> TifxyzMesh:
    """Read a local ``tifxyz`` directory containing ``x.tif``, ``y.tif``, ``z.tif``, ``meta.json``, and optional ``mask.tif``."""
    d = Path(path)
    if not d.is_dir():
        raise FileNotFoundError(f"tifxyz directory not found: {d}")
    x = tifffile.imread(d / "x.tif").astype(np.float32)
    y = tifffile.imread(d / "y.tif").astype(np.float32)
    z = tifffile.imread(d / "z.tif").astype(np.float32)
    meta_path = d / "meta.json"
    meta: dict[str, Any] = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else {}
    mask_path = d / "mask.tif"
    if mask_path.exists():
        mask = tifffile.imread(mask_path).astype(np.uint8)
    else:
        valid = np.isfinite(x) & np.isfinite(y) & np.isfinite(z) & (x != -1.0) & (y != -1.0) & (z != -1.0)
        mask = np.where(valid, 255, 0).astype(np.uint8)
    return TifxyzMesh(x=x, y=y, z=z, mask=mask, meta=meta)


def write_tifxyz(mesh: TifxyzMesh, path: str | Path, *, overwrite: bool = True) -> Path:
    """Write a ``TifxyzMesh`` to a directory in standard VC3D ``tifxyz`` layout."""
    d = Path(path)
    if d.exists() and not overwrite:
        raise FileExistsError(f"Refusing to overwrite existing tifxyz directory: {d}")
    d.mkdir(parents=True, exist_ok=True)

    valid = mesh.valid_mask()
    clean_mask = np.where(valid, 255, np.minimum(mesh.mask, 254)).astype(np.uint8)
    x_out = mesh.x.astype(np.float32, copy=True)
    y_out = mesh.y.astype(np.float32, copy=True)
    z_out = mesh.z.astype(np.float32, copy=True)
    x_out[~valid] = -1.0
    y_out[~valid] = -1.0
    z_out[~valid] = -1.0

    tifffile.imwrite(d / "x.tif", x_out, compression="zlib")
    tifffile.imwrite(d / "y.tif", y_out, compression="zlib")
    tifffile.imwrite(d / "z.tif", z_out, compression="zlib")
    tifffile.imwrite(d / "mask.tif", clean_mask, compression="zlib")

    meta = dict(mesh.meta)
    meta.setdefault("format", "tifxyz")
    meta.setdefault("type", "seg")
    sx, sy = mesh.scale
    meta["scale"] = [sx, sy]
    meta["bbox"] = _compute_bbox(x_out, y_out, z_out, valid)
    meta["shape_hw"] = [int(x_out.shape[0]), int(x_out.shape[1])]
    meta["valid_count"] = int(valid.sum())
    (d / "meta.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    return d


def _download_cached(url: str, dest: Path, timeout: int = 30) -> Path:
    if dest.exists() and dest.stat().st_size > 0:
        return dest
    req = urllib.request.Request(url, headers={"User-Agent": "recto-snap/1.0"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        data = resp.read()
    _atomic_write_bytes(dest, data)
    return dest


def fetch_tifxyz_from_s3(
    s3_prefix: str,
    *,
    base_url: str = S3_BASE_URL,
    cache_dir: str | Path | None = None,
    timeout: int = 30,
) -> tuple[TifxyzMesh, Path]:
    """Download (with disk cache) and load a ``tifxyz`` directory from S3."""
    clean = s3_prefix.lstrip("/")
    if not clean.endswith("/"):
        clean += "/"
    local_dir = _resolve_cache_dir(cache_dir) / "tifxyz" / clean.rstrip("/")
    local_dir.mkdir(parents=True, exist_ok=True)
    for fname in ("x.tif", "y.tif", "z.tif", "meta.json", "mask.tif"):
        url = base_url.rstrip("/") + "/" + clean + fname
        dest = local_dir / fname
        try:
            _download_cached(url, dest, timeout=timeout)
        except urllib.error.HTTPError as exc:
            if fname == "mask.tif" and exc.code in (403, 404):
                continue
            raise
    return read_tifxyz(local_dir), local_dir


def compute_isometric_metrics(
    mesh: TifxyzMesh,
    *,
    voxel_um: float = 1.0,
    uv_step_voxels: float | None = None,
    jump_factor: float = 3.0,
    max_sde_clip: float = 1e6,
) -> dict[str, Any]:
    """Compute Symmetric Dirichlet Energy (SDE), area/length stretch, and sheet-jump stats."""
    valid = mesh.valid_mask()
    h, w = mesh.shape
    pts = mesh.coords_xyz(masked_nan=False).astype(np.float64) * float(voxel_um)

    step_v_vox, step_u_vox = mesh.step_voxels_yx
    if uv_step_voxels is not None:
        step_v_um = float(uv_step_voxels) * float(voxel_um)
        step_u_um = float(uv_step_voxels) * float(voxel_um)
    else:
        step_v_um = max(step_v_vox, 1e-6) * float(voxel_um)
        step_u_um = max(step_u_vox, 1e-6) * float(voxel_um)

    eu_valid = valid[:, :-1] & valid[:, 1:]
    ev_valid = valid[:-1, :] & valid[1:, :]
    du_vec = pts[:, 1:, :] - pts[:, :-1, :]
    dv_vec = pts[1:, :, :] - pts[:-1, :, :]
    du_len = np.linalg.norm(du_vec, axis=-1)
    dv_len = np.linalg.norm(dv_vec, axis=-1)

    eu_lens = du_len[eu_valid]
    ev_lens = dv_len[ev_valid]
    all_lens = np.concatenate([eu_lens, ev_lens]) if (eu_lens.size + ev_lens.size) > 0 else np.array([], dtype=np.float64)

    if all_lens.size == 0:
        return {
            "shape_hw": [h, w],
            "valid_vertices": int(valid.sum()),
            "valid_fraction": float(valid.mean()) if valid.size else 0.0,
            "valid_quads": 0,
            "sde_mean": None,
            "sde_median": None,
            "sde_p95": None,
            "sde_auto_median": None,
            "sde_auto_p95": None,
            "degenerate_quads": 0,
            "sheet_jump_edges": 0,
            "sheet_jump_fraction": 0.0,
            "edge_length_um_median": None,
            "edge_length_um_p95": None,
            "edge_length_um_max": None,
            "nominal_step_um": [step_v_um, step_u_um],
        }

    med_edge_um = float(np.median(all_lens))
    jump_thresh_um = float(jump_factor) * max(med_edge_um, 1e-9)
    jump_u = int(np.sum(du_len[eu_valid] > jump_thresh_um))
    jump_v = int(np.sum(dv_len[ev_valid] > jump_thresh_um))
    total_edges = int(eu_lens.size + ev_lens.size)

    q_valid = valid[:-1, :-1] & valid[:-1, 1:] & valid[1:, :-1] & valid[1:, 1:]
    ju = du_vec[:-1, :, :][q_valid] / step_u_um
    jv = dv_vec[:, :-1, :][q_valid] / step_v_um

    g11 = np.sum(ju * ju, axis=-1)
    g22 = np.sum(jv * jv, axis=-1)
    g12 = np.sum(ju * jv, axis=-1)
    tr = g11 + g22
    det = g11 * g22 - g12 * g12

    eps = 1e-12
    degenerate = det <= eps
    nondeg = ~degenerate
    sde_vals = np.full(tr.shape, max_sde_clip, dtype=np.float64)
    if np.any(nondeg):
        sde_vals[nondeg] = np.clip(tr[nondeg] * (1.0 + 1.0 / det[nondeg]), 4.0, max_sde_clip)

    med_u = float(np.median(eu_lens)) if eu_lens.size else med_edge_um
    med_v = float(np.median(ev_lens)) if ev_lens.size else med_edge_um
    ju_a = du_vec[:-1, :, :][q_valid] / max(med_u, 1e-9)
    jv_a = dv_vec[:, :-1, :][q_valid] / max(med_v, 1e-9)
    ga11 = np.sum(ju_a * ju_a, axis=-1)
    ga22 = np.sum(jv_a * jv_a, axis=-1)
    ga12 = np.sum(ju_a * jv_a, axis=-1)
    tra = ga11 + ga22
    deta = ga11 * ga22 - ga12 * ga12
    nondeg_a = deta > eps
    sde_auto = np.full(tra.shape, max_sde_clip, dtype=np.float64)
    if np.any(nondeg_a):
        sde_auto[nondeg_a] = np.clip(tra[nondeg_a] * (1.0 + 1.0 / deta[nondeg_a]), 4.0, max_sde_clip)

    nominal_area = step_u_um * step_v_um
    area_ratio = np.sqrt(np.maximum(det, 0.0))

    return {
        "shape_hw": [h, w],
        "valid_vertices": int(valid.sum()),
        "valid_fraction": float(valid.mean()),
        "valid_quads": int(q_valid.sum()),
        "nominal_step_um": [step_v_um, step_u_um],
        "voxel_um": float(voxel_um),
        "sde_mean": float(np.mean(sde_vals)) if sde_vals.size else None,
        "sde_median": float(np.median(sde_vals)) if sde_vals.size else None,
        "sde_p95": float(np.percentile(sde_vals, 95)) if sde_vals.size else None,
        "sde_auto_mean": float(np.mean(sde_auto)) if sde_auto.size else None,
        "sde_auto_median": float(np.median(sde_auto)) if sde_auto.size else None,
        "sde_auto_p95": float(np.percentile(sde_auto, 95)) if sde_auto.size else None,
        "area_ratio_median": float(np.median(area_ratio)) if area_ratio.size else None,
        "area_ratio_p05": float(np.percentile(area_ratio, 5)) if area_ratio.size else None,
        "area_ratio_p95": float(np.percentile(area_ratio, 95)) if area_ratio.size else None,
        "nominal_area_um2": float(nominal_area),
        "degenerate_quads": int(degenerate.sum()),
        "jump_threshold_um": jump_thresh_um,
        "jump_factor": float(jump_factor),
        "sheet_jump_edges": int(jump_u + jump_v),
        "sheet_jump_fraction": float((jump_u + jump_v) / max(total_edges, 1)),
        "edge_length_um_median": med_edge_um,
        "edge_length_um_u_median": med_u,
        "edge_length_um_v_median": med_v,
        "edge_length_um_p95": float(np.percentile(all_lens, 95)),
        "edge_length_um_max": float(np.max(all_lens)),
        "total_edges": total_edges,
    }


# ---------------------------------------------------------------------------
# 3. Exact-Rational Reserved-Region Enforcement (13 Eligible Scrolls + Dec 23)
# ---------------------------------------------------------------------------


class ReservedRegionError(ValueError):
    """Raised when a requested crop overlaps a reserved evaluation region."""


@dataclass(frozen=True)
class EligibleScrollSpec:
    """Verified original-volume Z height and Dec 23 affine mapping for an eligible scroll."""

    scroll: str
    orig_volume_id: str
    orig_z_shape: int
    orig_voxel_um: float
    dec23_volume_id: str | None = None
    dec23_z_shape: int | None = None
    dec23_z_scale: str | None = None
    dec23_z_offset: str | None = None
    dec23_max_reported_err: float = 0.0
    extra_transforms: tuple[tuple[str, int, str, str, float, str], ...] = ()


DEFAULT_SAFETY_MARGIN_VOXELS: Fraction = Fraction(16, 1)
CUBE_LIMIT_UM: Fraction = Fraction(2500, 1)

# Exact decimal strings ensure Fraction(...) uses exact rational arithmetic.
# Source: S3 ome-zarr 0/.zarray + ScrollPrize/villa issue #3139 (campbelltron1, 2026-12-25).
ELIGIBLE_SCROLLS: dict[str, EligibleScrollSpec] = {
    "PHerc0125": EligibleScrollSpec(
        scroll="PHerc0125",
        orig_volume_id="20250821151825",
        orig_z_shape=20840,
        orig_voxel_um=9.362,
        dec23_volume_id="20261223220532",
        dec23_z_shape=20976,
        dec23_z_scale="0.99724",
        dec23_z_offset="1.8",
        dec23_max_reported_err=1.52,
        extra_transforms=(
            ("20261202110721", 20976, "0.99724", "1.904", 1.0, "metadata.min.json volume_transforms rev1"),
        ),
    ),
    "PHerc0191": EligibleScrollSpec(
        scroll="PHerc0191",
        orig_volume_id="20250821151635",
        orig_z_shape=18977,
        orig_voxel_um=9.362,
        dec23_volume_id="20261223220531",
        dec23_z_shape=18989,
        dec23_z_scale="0.99731",
        dec23_z_offset="-0.2",
        dec23_max_reported_err=1.33,
    ),
    "PHerc0211": EligibleScrollSpec(
        scroll="PHerc0211",
        orig_volume_id="20250821151803",
        orig_z_shape=19416,
        orig_voxel_um=9.362,
        dec23_volume_id="20261223201402",
        dec23_z_shape=19982,
        dec23_z_scale="0.99716",
        dec23_z_offset="2.0",
        dec23_max_reported_err=4.6,
    ),
    "PHerc0257": EligibleScrollSpec(
        scroll="PHerc0257",
        orig_volume_id="20250821151750",
        orig_z_shape=18872,
        orig_voxel_um=9.362,
        dec23_volume_id="20261223202814",
        dec23_z_shape=18988,
        dec23_z_scale="0.99720",
        dec23_z_offset="1.9",
        dec23_max_reported_err=0.70,
    ),
    "PHerc0268": EligibleScrollSpec(
        scroll="PHerc0268",
        orig_volume_id="20251110183117",
        orig_z_shape=14833,
        orig_voxel_um=8.64,
        dec23_volume_id="20261223214137",
        dec23_z_shape=14848,
        dec23_z_scale="0.99683",
        dec23_z_offset="44.0",
        dec23_max_reported_err=1.27,
    ),
    "PHerc0358": EligibleScrollSpec(
        scroll="PHerc0358",
        orig_volume_id="20250821151737",
        orig_z_shape=14744,
        orig_voxel_um=9.362,
        dec23_volume_id="20261223203033",
        dec23_z_shape=15013,
        dec23_z_scale="0.99733",
        dec23_z_offset="37.1",
        dec23_max_reported_err=1.99,
    ),
    "PHerc0800": EligibleScrollSpec(
        scroll="PHerc0800",
        orig_volume_id="20250521135224",
        orig_z_shape=24298,
        orig_voxel_um=8.64,
    ),
    "PHerc0813": EligibleScrollSpec(
        scroll="PHerc0813",
        orig_volume_id="20250821151723",
        orig_z_shape=16993,
        orig_voxel_um=9.362,
        dec23_volume_id="20261223203449",
        dec23_z_shape=17000,
        dec23_z_scale="0.99731",
        dec23_z_offset="2.4",
        dec23_max_reported_err=0.60,
    ),
    "PHerc0826": EligibleScrollSpec(
        scroll="PHerc0826",
        orig_volume_id="20250821151701",
        orig_z_shape=16920,
        orig_voxel_um=9.362,
    ),
    "PHerc1203": EligibleScrollSpec(
        scroll="PHerc1203",
        orig_volume_id="20250820131727",
        orig_z_shape=18977,
        orig_voxel_um=9.362,
        dec23_volume_id="20261223201356",
        dec23_z_shape=18987,
        dec23_z_scale="0.99736",
        dec23_z_offset="1.9",
        dec23_max_reported_err=1.07,
    ),
    "PHerc1218": EligibleScrollSpec(
        scroll="PHerc1218",
        orig_volume_id="20250521120456",
        orig_z_shape=23247,
        orig_voxel_um=8.64,
        dec23_volume_id="20261223210333",
        dec23_z_shape=23249,
        dec23_z_scale="0.99665",
        dec23_z_offset="75.7",
        dec23_max_reported_err=1.78,
    ),
    "PHerc1447": EligibleScrollSpec(
        scroll="PHerc1447",
        orig_volume_id="20250521151220",
        orig_z_shape=24297,
        orig_voxel_um=8.64,
        dec23_volume_id="20261223155235",
        dec23_z_shape=24298,
        dec23_z_scale="0.99666",
        dec23_z_offset="76.8",
        dec23_max_reported_err=1.50,
    ),
    "PHerc1545": EligibleScrollSpec(
        scroll="PHerc1545",
        orig_volume_id="20250821151648",
        orig_z_shape=20961,
        orig_voxel_um=9.362,
    ),
}


def _to_fraction(val: int | float | str | Fraction) -> Fraction:
    if isinstance(val, Fraction):
        return val
    if isinstance(val, int):
        return Fraction(val, 1)
    if isinstance(val, str):
        return Fraction(val)
    return Fraction(str(val))


def _floor_fraction(q: Fraction) -> int:
    return q.numerator // q.denominator


def _require_int(val: Any, name: str) -> int:
    if isinstance(val, bool) or not isinstance(val, numbers.Integral):
        raise TypeError(f"{name} must be an integer (not bool or float), got {type(val).__name__}: {val!r}")
    return int(val)


def original_reserved_start(z_shape: int) -> int:
    """Return conservative reserved start ``floor(2 * z_shape / 3)``."""
    z_i = _require_int(z_shape, "z_shape")
    if z_i < 3:
        raise ValueError(f"z_shape must be >= 3, got {z_i}")
    return (2 * z_i) // 3


def update_specs_from_inventory(inventory: dict[str, Any]) -> None:
    """Verify ``ELIGIBLE_SCROLLS`` matches a generated ``scroll_inventory.json``."""
    scrolls = inventory.get("scrolls", {})
    for name, spec in ELIGIBLE_SCROLLS.items():
        if name not in scrolls:
            continue
        vols = scrolls[name].get("volumes", {})
        if spec.orig_volume_id in vols:
            inv_z = vols[spec.orig_volume_id].get("shape_zyx", [None])[0]
            if inv_z is not None and int(inv_z) != spec.orig_z_shape:
                raise RuntimeError(
                    f"orig_z_shape mismatch for {name}/{spec.orig_volume_id}: "
                    f"spec={spec.orig_z_shape}, inventory={inv_z}"
                )
            inv_px = vols[spec.orig_volume_id].get("voxel_um")
            if inv_px is not None and abs(float(inv_px) - spec.orig_voxel_um) > 1e-3:
                raise RuntimeError(
                    f"orig_voxel_um mismatch for {name}/{spec.orig_volume_id}: "
                    f"spec={spec.orig_voxel_um}, inventory={inv_px}"
                )


def is_eligible_scroll(scroll: str) -> bool:
    """Return True if ``scroll`` is one of the 13 Grand Prize / 3D Ink eligible scrolls."""
    return scroll in ELIGIBLE_SCROLLS


def _resolve_volume_transform(
    spec: EligibleScrollSpec,
    volume: str,
    *,
    z_scale: float | str | Fraction | None = None,
    z_offset: float | str | Fraction | None = None,
    z_shape: int | None = None,
    margin_voxels: float | str | Fraction = DEFAULT_SAFETY_MARGIN_VOXELS,
) -> tuple[Fraction, Fraction, int, Fraction, str]:
    margin_f = _to_fraction(margin_voxels)
    if margin_f < 0:
        raise ValueError(f"margin_voxels must be >= 0, got {margin_voxels}")

    if volume == spec.orig_volume_id:
        return (Fraction(1, 1), Fraction(0, 1), spec.orig_z_shape, Fraction(0, 1), "original_volume")

    if z_scale is not None or z_offset is not None:
        if z_scale is None or z_offset is None:
            raise ValueError("Both z_scale and z_offset must be provided together.")
        sc = _to_fraction(z_scale)
        off = _to_fraction(z_offset)
        if sc <= 0:
            raise ValueError(f"z_scale must be > 0, got {z_scale}")
        vs = _require_int(z_shape, "z_shape") if z_shape is not None else spec.orig_z_shape
        return (sc, off, vs, margin_f, "caller_supplied_transform")

    if volume == spec.dec23_volume_id and spec.dec23_z_scale is not None and spec.dec23_z_offset is not None:
        min_margin = max(margin_f, _to_fraction(spec.dec23_max_reported_err) + Fraction(4, 1))
        return (
            _to_fraction(spec.dec23_z_scale),
            _to_fraction(spec.dec23_z_offset),
            spec.dec23_z_shape or spec.orig_z_shape,
            min_margin,
            "villa_issue_3139_dec23_affine",
        )

    for vid, vs, sc_s, off_s, err_f, note in spec.extra_transforms:
        if volume == vid:
            min_margin = max(margin_f, _to_fraction(err_f) + Fraction(4, 1))
            return (_to_fraction(sc_s), _to_fraction(off_s), vs, min_margin, note)

    raise ReservedRegionError(
        f"Unregistered alternate volume '{volume}' for eligible scroll '{spec.scroll}'. "
        f"Refusing to guess z-mapping (fail-closed). Provide explicit z_scale, z_offset, "
        f"and z_shape verified against original volume '{spec.orig_volume_id}'."
    )


def get_reserved_z_range(
    scroll: str,
    volume: str | None = None,
    *,
    z_scale: float | str | Fraction | None = None,
    z_offset: float | str | Fraction | None = None,
    z_shape: int | None = None,
    margin_voxels: float | str | Fraction = DEFAULT_SAFETY_MARGIN_VOXELS,
) -> tuple[int, int] | None:
    """Return conservative reserved half-open z-interval ``(reserved_start, z_end)`` or ``None``."""
    if scroll not in ELIGIBLE_SCROLLS:
        return None
    spec = ELIGIBLE_SCROLLS[scroll]
    vol = spec.orig_volume_id if volume is None else str(volume)

    r_orig = original_reserved_start(spec.orig_z_shape)
    if vol == spec.orig_volume_id:
        return (r_orig, spec.orig_z_shape)

    sc, off, vs, eff_margin, _src = _resolve_volume_transform(
        spec,
        vol,
        z_scale=z_scale,
        z_offset=z_offset,
        z_shape=z_shape,
        margin_voxels=margin_voxels,
    )
    allowed_end = _floor_fraction((Fraction(r_orig, 1) - off - eff_margin) / sc)
    reserved_start = max(0, min(allowed_end, vs))
    return (reserved_start, vs)


def assert_crop_allowed(
    scroll: str,
    volume: str,
    z0: int,
    z1: int,
    *,
    purpose: str = "train",
    z_scale: float | str | Fraction | None = None,
    z_offset: float | str | Fraction | None = None,
    z_shape: int | None = None,
    margin_voxels: float | str | Fraction = DEFAULT_SAFETY_MARGIN_VOXELS,
) -> dict[str, Any]:
    """Assert that half-open z-interval ``[z0, z1)`` does not overlap any reserved region."""
    z0_i = _require_int(z0, "z0")
    z1_i = _require_int(z1, "z1")
    if z0_i < 0 or z1_i <= z0_i:
        raise ValueError(f"Invalid z-interval [{z0_i}, {z1_i}): require 0 <= z0 < z1.")

    if scroll not in ELIGIBLE_SCROLLS:
        return {
            "allowed": True,
            "eligible_scroll": False,
            "scroll": scroll,
            "volume": str(volume),
            "z0": z0_i,
            "z1": z1_i,
            "reserved_range": None,
            "purpose": purpose,
        }

    spec = ELIGIBLE_SCROLLS[scroll]
    r_start, r_end = get_reserved_z_range(
        scroll,
        str(volume),
        z_scale=z_scale,
        z_offset=z_offset,
        z_shape=z_shape,
        margin_voxels=margin_voxels,
    )  # type: ignore[misc]

    if z1_i > r_end:
        raise ReservedRegionError(
            f"Crop z1={z1_i} exceeds volume height z_end={r_end} for {scroll}/{volume}."
        )

    overlaps = z1_i > r_start and z0_i < r_end
    if overlaps and purpose != "eval_reserved":
        raise ReservedRegionError(
            f"RESERVED REGION VIOLATION for {purpose}: scroll={scroll} volume={volume} "
            f"crop=[{z0_i}, {z1_i}) overlaps conservative reserved range [{r_start}, {r_end}) "
            f"(original {spec.orig_volume_id} Z={spec.orig_z_shape}, "
            f"orig_reserved=[{original_reserved_start(spec.orig_z_shape)}, {spec.orig_z_shape}))."
        )

    return {
        "allowed": not overlaps,
        "eligible_scroll": True,
        "scroll": scroll,
        "volume": str(volume),
        "z0": z0_i,
        "z1": z1_i,
        "reserved_range": [r_start, r_end],
        "orig_volume_id": spec.orig_volume_id,
        "orig_z_shape": spec.orig_z_shape,
        "orig_reserved_start": original_reserved_start(spec.orig_z_shape),
        "purpose": purpose,
        "overlaps_reserved": overlaps,
    }


def max_crop_voxels_for_2_5mm(voxel_um: float | str | Fraction) -> int:
    """Exact largest integer crop side ``n`` such that ``n * voxel_um <= 2500``."""
    v = _to_fraction(voxel_um)
    if v <= 0:
        raise ValueError(f"voxel_um must be > 0, got {voxel_um}")
    return _floor_fraction(CUBE_LIMIT_UM / v)


def is_crop_within_2_5mm(
    crop_voxels: int | tuple[int, ...] | list[int],
    voxel_um: float | str | Fraction | tuple[float, ...] | list[float],
) -> bool:
    """Return True iff every side satisfies ``crop_voxels[i] * voxel_um[i] <= 2500``."""
    if isinstance(crop_voxels, (tuple, list)):
        dims = tuple(_require_int(d, "crop_voxels") for d in crop_voxels)
    else:
        dims = (_require_int(crop_voxels, "crop_voxels"),)
    if not dims or any(d <= 0 for d in dims):
        return False

    if isinstance(voxel_um, (int, float, str, Fraction)):
        vums = (_to_fraction(voxel_um),) * len(dims)
    else:
        vums = tuple(_to_fraction(v) for v in voxel_um)
        if len(vums) != len(dims):
            raise ValueError(f"Length mismatch: crop_voxels={dims}, voxel_um={voxel_um}")

    if any(v <= 0 for v in vums):
        return False

    return all(Fraction(d, 1) * v <= CUBE_LIMIT_UM for d, v in zip(dims, vums))


def reserved_table() -> dict[str, dict[str, Any]]:
    """Return a JSON-serializable summary table of reserved z-ranges for all 13 eligible scrolls."""
    table: dict[str, dict[str, Any]] = {}
    for name, spec in sorted(ELIGIBLE_SCROLLS.items()):
        orig_r = get_reserved_z_range(name, spec.orig_volume_id)
        entry: dict[str, Any] = {
            "orig_volume_id": spec.orig_volume_id,
            "orig_z_shape": spec.orig_z_shape,
            "orig_voxel_um": spec.orig_voxel_um,
            "orig_reserved_z_range": list(orig_r) if orig_r else None,
            "orig_max_training_z_exclusive": orig_r[0] if orig_r else None,
            "max_crop_voxels_2_5mm": max_crop_voxels_for_2_5mm(spec.orig_voxel_um),
        }
        if spec.dec23_volume_id is not None:
            dec_r = get_reserved_z_range(name, spec.dec23_volume_id)
            entry["dec23_volume_id"] = spec.dec23_volume_id
            entry["dec23_z_shape"] = spec.dec23_z_shape
            entry["dec23_z_scale"] = float(spec.dec23_z_scale) if spec.dec23_z_scale else None
            entry["dec23_z_offset"] = float(spec.dec23_z_offset) if spec.dec23_z_offset else None
            entry["dec23_max_reported_err_voxels"] = spec.dec23_max_reported_err
            entry["dec23_reserved_z_range"] = list(dec_r) if dec_r else None
            entry["dec23_max_training_z_exclusive"] = dec_r[0] if dec_r else None
            entry["dec23_safety_margin_voxels"] = float(
                max(DEFAULT_SAFETY_MARGIN_VOXELS, _to_fraction(spec.dec23_max_reported_err) + Fraction(4, 1))
            )
        table[name] = entry
    return table


__all__ = [
    "CUBE_LIMIT_UM",
    "DEFAULT_CACHE_DIR",
    "DEFAULT_SAFETY_MARGIN_VOXELS",
    "ELIGIBLE_SCROLLS",
    "S3_BASE_URL",
    "CodecUnavailableError",
    "EligibleScrollSpec",
    "ReservedRegionError",
    "S3ZarrClient",
    "TifxyzMesh",
    "ZarrArrayInfo",
    "assert_crop_allowed",
    "compute_isometric_metrics",
    "fetch_s3_json",
    "fetch_tifxyz_from_s3",
    "get_reserved_z_range",
    "is_crop_within_2_5mm",
    "is_eligible_scroll",
    "is_vcd3d_decoder_available",
    "max_crop_voxels_for_2_5mm",
    "original_reserved_start",
    "read_tifxyz",
    "reserved_table",
    "update_specs_from_inventory",
    "write_tifxyz",
]
