"""Comprehensive verification & micro-benchmarks for ScrollFoliate v6.0 C99 kernels (K12-K15).

Verifies:
  1. Symbol & hygiene checks: all 18 exported C99 symbols (14 preserved v5 + 4 new K12-K15),
     0 duplicate `def` names in `build_native.py`, 0 `shared` imports, clean `RECTO_SNAP_PURE_NUMPY=1`.
  2. K12 (`mincut_winding_graph_i32`):
     - Exact global optimality parity vs brute-force enumeration (directed & undirected, cyclic
       integer offsets, terminals, canonical minimal-S-cut tie-breaking);
     - Exact binary & multi-label Ishikawa parity vs `scipy.sparse.csgraph.maximum_flow`;
     - Cyclic +1 branch-cut monotonicity across 2*pi seam;
     - 5x Monte-Carlo recount calibrated confidence + bit-exact 0.0 1v4 thread drift;
     - Whole-scroll scale timing & speedup vs SciPy.
  3. K13 (`arap_flatten_mesh_f32`):
     - Near-zero stretch on developable 3D curved cylinders/cones (stretch >10% << 19%, p95 < 2%);
     - Monotone energy decrease across iterations;
     - Torn-gap masking & component shelf packing (eliminating outlier stretch spikes);
     - Parity vs SciPy float64 sparse direct-solve ARAP reference + 0.0 1v4 drift + speedup.
  4. K14 (`dual_witness_ray_crests_f32`):
     - Exact multiplicative scanner-gain scale invariance (alpha in [0.01, 1000.0]);
     - Self-calibrating radial-belt mass normalization removing 3.5x core-to-rim brightness drift;
     - CT-air-gap-gated along-sheet weight suppression on touching sheets;
     - Dual-witness CT*SP false-positive suppression (both SP-hallucinated gaps and CT-cracks rejected)
       + CT-only graceful mode;
     - Parity vs pure-Python/NumPy reference + 0.0 1v4 drift + speedup.
  5. K15 (`bounded_recto_snap_f32`):
     - Strict per-vertex corridor clamp |shift| <= 0.45 * min_gap even under over-wide request;
     - Multi-wrap zero inter-wrap crossings (x=0, min_sep >= 0.10 * gap);
     - Accurate sub-voxel CT ridge & bilayer recto locking;
     - Exact sigma_cells=2.0 smooth-normal positivity (`f_smooth == 0`, `jac == 0`) verified
       independently by `recto_snap.normal_field.compute_smooth_normals` (even with masked holes
       and pre-existing input creases);
     - Parity vs Python/SciPy reference + 0.0 1v4 drift + speedup.
"""

from __future__ import annotations

import ast
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pytest
from scipy import ndimage, sparse
from scipy.sparse.csgraph import maximum_flow
from scipy.sparse.linalg import spsolve

TRACK_ROOT = Path(__file__).resolve().parents[1]
if str(TRACK_ROOT) not in sys.path:
    sys.path.insert(0, str(TRACK_ROOT))

from recto_snap.build_native import (  # noqa: E402
    arap_flatten_mesh_native,
    bounded_recto_snap_native,
    dual_witness_ray_crests_native,
    is_native_core_available,
    load_native_core,
    mincut_winding_graph_native,
    shared_lib_path,
)
from recto_snap.normal_field import compute_smooth_normals  # noqa: E402


# ---------------------------------------------------------------------------
# Reference implementations in pure Python / SciPy for exact parity & speedup
# ---------------------------------------------------------------------------


def _eval_mrf_energy_py(
    labels: np.ndarray,
    row_ptr: np.ndarray,
    col_idx: np.ndarray,
    edge_weight: np.ndarray,
    edge_offset: np.ndarray | None,
    unary_cost: np.ndarray | None,
    terminal_s: np.ndarray | None,
    terminal_t: np.ndarray | None,
    n_labels: int,
    directed: bool,
) -> float:
    n = int(labels.size)
    tot = 0.0
    for i in range(n):
        l = int(labels[i])
        if unary_cost is not None:
            tot += float(unary_cost[i, l])
        if l == 0 and terminal_s is not None:
            tot += float(terminal_s[i])
        if l == n_labels - 1 and terminal_t is not None:
            tot += float(terminal_t[i])
    for u in range(n):
        lu = int(labels[u])
        for e in range(int(row_ptr[u]), int(row_ptr[u + 1])):
            v = int(col_idx[e])
            if v == u:
                continue
            w = float(edge_weight[e])
            if w <= 0.0:
                continue
            d = int(edge_offset[e]) if edge_offset is not None else 0
            lv = int(labels[v])
            if directed:
                diff = lu + d - lv
                if diff > 0:
                    tot += w * diff
            else:
                tot += w * abs(lv - lu - d)
    return tot


def _bruteforce_mrf_exact(
    n_nodes: int,
    n_labels: int,
    row_ptr: np.ndarray,
    col_idx: np.ndarray,
    edge_weight: np.ndarray,
    edge_offset: np.ndarray | None,
    unary_cost: np.ndarray | None,
    terminal_s: np.ndarray | None,
    terminal_t: np.ndarray | None,
    directed: bool,
) -> tuple[np.ndarray, float]:
    """Exhaustive enumeration over all L^N labelings (picks coordinatewise minimal tie)."""
    best_e = float("inf")
    best_lbl: np.ndarray | None = None
    total_states = n_labels ** n_nodes
    for state in range(total_states):
        x = state
        lbl = np.empty(n_nodes, dtype=np.int32)
        for i in range(n_nodes):
            lbl[i] = x % n_labels
            x //= n_labels
        e = _eval_mrf_energy_py(
            lbl, row_ptr, col_idx, edge_weight, edge_offset,
            unary_cost, terminal_s, terminal_t, n_labels, directed,
        )
        if e < best_e - 1e-9:
            best_e = e
            best_lbl = lbl.copy()
        elif abs(e - best_e) <= 1e-9 and best_lbl is not None:
            # Canonical minimal-S-cut minimizes sum(l_i) / coordinatewise <=
            if int(np.sum(lbl)) < int(np.sum(best_lbl)):
                best_lbl = lbl.copy()
    assert best_lbl is not None
    return best_lbl, best_e


def _scipy_ishikawa_mincut_ref(
    n_nodes: int,
    n_labels: int,
    row_ptr: np.ndarray,
    col_idx: np.ndarray,
    edge_weight: np.ndarray,
    edge_offset: np.ndarray | None,
    unary_cost: np.ndarray | None,
    directed: bool = False,
    scale: int = 1024,
) -> tuple[np.ndarray, float]:
    """Exact SciPy `maximum_flow` Ishikawa layered graph reference solver."""
    lm1 = n_labels - 1
    v_tot = n_nodes * lm1
    src = v_tot
    snk = v_tot + 1
    inf_c = 10**9

    rows: list[int] = []
    cols: list[int] = []
    caps: list[int] = []

    def add_arc(a: int, b: int, c: int) -> None:
        if c <= 0:
            return
        rows.append(a)
        cols.append(b)
        caps.append(int(c))

    for i in range(n_nodes):
        u_i = unary_cost[i] if unary_cost is not None else np.zeros(n_labels, dtype=np.float64)
        u_shift = u_i - np.min(u_i)
        base = i * lm1
        for l in range(n_labels):
            c = int(round(float(u_shift[l]) * scale))
            if l == 0:
                add_arc(src, base, c)
            elif l == n_labels - 1:
                add_arc(base + lm1 - 1, snk, c)
            else:
                add_arc(base + l - 1, base + l, c)
                add_arc(base + l, base + l - 1, inf_c)

    def add_hinge(u: int, v: int, delta: int, w_int: int) -> None:
        k_lo = max(1, 1 - delta)
        k_hi = min(lm1, lm1 - delta)
        for k in range(k_lo, k_hi + 1):
            add_arc(u * lm1 + (k - 1), v * lm1 + (k + delta - 1), w_int)
        if delta >= 1:
            for m in range(1, min(lm1, delta) + 1):
                add_arc(src, v * lm1 + (m - 1), w_int)
            for k in range(max(1, n_labels - delta), lm1 + 1):
                add_arc(u * lm1 + (k - 1), snk, w_int)

    for u in range(n_nodes):
        for e in range(int(row_ptr[u]), int(row_ptr[u + 1])):
            v = int(col_idx[e])
            if v == u:
                continue
            w_int = int(round(float(edge_weight[e]) * scale))
            if w_int <= 0:
                continue
            delta = int(edge_offset[e]) if edge_offset is not None else 0
            add_hinge(u, v, delta, w_int)
            if not directed:
                add_hinge(v, u, -delta, w_int)

    cap_mat = sparse.coo_matrix((caps, (rows, cols)), shape=(v_tot + 2, v_tot + 2), dtype=np.int64).tocsr()
    res = maximum_flow(cap_mat, src, snk)
    # Residual graph reachability from src
    resid = (cap_mat - res.flow).tocsr()
    visited = np.zeros(v_tot + 2, dtype=bool)
    q = [src]
    visited[src] = True
    head = 0
    indptr = resid.indptr
    indices = resid.indices
    data = resid.data
    while head < len(q):
        cur = q[head]
        head += 1
        for p in range(indptr[cur], indptr[cur + 1]):
            if data[p] > 0:
                nxt = int(indices[p])
                if not visited[nxt]:
                    visited[nxt] = True
                    q.append(nxt)
    labels = np.zeros(n_nodes, dtype=np.int32)
    for i in range(n_nodes):
        labels[i] = int(np.sum(visited[i * lm1 : (i + 1) * lm1]))
    energy = _eval_mrf_energy_py(
        labels, row_ptr, col_idx, edge_weight, edge_offset, unary_cost, None, None, n_labels, directed
    )
    return labels, energy


def _scipy_arap_reference(
    pts_xyz: np.ndarray,
    n_iters: int = 30,
) -> tuple[np.ndarray, float]:
    """Float64 SciPy sparse direct-solve ARAP 2D parameterization reference (no tears)."""
    pts = np.asarray(pts_xyz, dtype=np.float64)
    h, w, _ = pts.shape
    n = h * w
    # Local isometric triangles
    tris: list[tuple[int, int, int, float, float, float, float, float, float]] = []
    l_rows, l_cols, l_vals = [], [], []
    diag = np.zeros(n, dtype=np.float64)

    def add_edge_w(a: int, b: int, wt: float) -> None:
        l_rows.extend([a, b])
        l_cols.extend([b, a])
        l_vals.extend([-wt, -wt])
        diag[a] += wt
        diag[b] += wt

    for i in range(h - 1):
        for j in range(w - 1):
            p00, p01, p10, p11 = i * w + j, i * w + j + 1, (i + 1) * w + j, (i + 1) * w + j + 1
            for a, b, c in ((p00, p01, p10), (p11, p10, p01)):
                pa, pb, pc = pts.reshape(-1, 3)[a], pts.reshape(-1, 3)[b], pts.reshape(-1, 3)[c]
                e1 = pb - pa
                e2 = pc - pa
                l1 = float(np.linalg.norm(e1))
                x2u = float(np.dot(e1, e2) / l1)
                x2v = float(np.linalg.norm(e2 - (x2u / l1) * e1))
                area2 = l1 * x2v
                cot_c = ((-x2u) * (l1 - x2u) + x2v * x2v) / area2
                cot_a = x2u / x2v
                cot_b = (l1 - x2u) / x2v
                w01 = max(0.5 * cot_c, 0.05)
                w12 = max(0.5 * cot_a, 0.05)
                w20 = max(0.5 * cot_b, 0.05)
                tris.append((a, b, c, l1, x2u, x2v, w01, w12, w20))
                add_edge_w(a, b, w01)
                add_edge_w(b, c, w12)
                add_edge_w(c, a, w20)

    # Pin vertex 0 symmetrically
    pin_w = diag[0]
    diag[0] += pin_w
    l_rows.extend(range(n))
    l_cols.extend(range(n))
    l_vals.extend(diag.tolist())
    l_mat = sparse.coo_matrix((l_vals, (l_rows, l_cols)), shape=(n, n)).tocsc()

    eu = float(np.median(np.linalg.norm(pts[:, 1:] - pts[:, :-1], axis=-1)))
    ev = float(np.median(np.linalg.norm(pts[1:] - pts[:-1], axis=-1)))
    ii, jj = np.meshgrid(np.arange(h, dtype=np.float64), np.arange(w, dtype=np.float64), indexing="ij")
    u = (jj * eu).ravel()
    v = (ii * ev).ravel()
    u0_pin, v0_pin = u[0], v[0]

    energy = 0.0
    for _ in range(n_iters):
        bu = np.zeros(n, dtype=np.float64)
        bv = np.zeros(n, dtype=np.float64)
        bu[0] += pin_w * u0_pin
        bv[0] += pin_w * v0_pin
        rots = []
        for a, b, c, x1u, x2u, x2v, w01, w12, w20 in tris:
            uab, vab = u[a] - u[b], v[a] - v[b]
            ubc, vbc = u[b] - u[c], v[b] - v[c]
            uca, vca = u[c] - u[a], v[c] - v[a]
            s00 = w01 * uab * (-x1u) + w12 * ubc * (x1u - x2u) + w20 * uca * x2u
            s01 = w12 * ubc * (-x2v) + w20 * uca * x2v
            s10 = w01 * vab * (-x1u) + w12 * vbc * (x1u - x2u) + w20 * vca * x2u
            s11 = w12 * vbc * (-x2v) + w20 * vca * x2v
            cc = s00 + s11
            ss = s10 - s01
            rr = float(np.hypot(cc, ss))
            ct, st = (cc / rr, ss / rr) if rr > 1e-14 else (1.0, 0.0)
            rots.append((ct, st))

            def rot(ex: float, ey: float) -> tuple[float, float]:
                return ct * ex - st * ey, st * ex + ct * ey

            rx, ry = rot(w01 * (-x1u) + w20 * (-x2u), w20 * (-x2v))
            bu[a] += rx
            bv[a] += ry
            rx, ry = rot(w01 * x1u + w12 * (x1u - x2u), w12 * (-x2v))
            bu[b] += rx
            bv[b] += ry
            rx, ry = rot(w12 * (x2u - x1u) + w20 * x2u, (w12 + w20) * x2v)
            bu[c] += rx
            bv[c] += ry

        u = spsolve(l_mat, bu)
        v = spsolve(l_mat, bv)

        energy = 0.0
        for (a, b, c, x1u, x2u, x2v, w01, w12, w20), (ct, st) in zip(tris, rots):
            r01x, r01y = ct * (-x1u), st * (-x1u)
            r12x, r12y = ct * (x1u - x2u) - st * (-x2v), st * (x1u - x2u) + ct * (-x2v)
            r20x, r20y = ct * x2u - st * x2v, st * x2u + ct * x2v
            energy += 0.5 * (
                w01 * ((u[a] - u[b] - r01x) ** 2 + (v[a] - v[b] - r01y) ** 2)
                + w12 * ((u[b] - u[c] - r12x) ** 2 + (v[b] - v[c] - r12y) ** 2)
                + w20 * ((u[c] - u[a] - r20x) ** 2 + (v[c] - v[a] - r20y) ** 2)
            )
    uv = np.stack([u.reshape(h, w) - np.min(u), v.reshape(h, w) - np.min(v)], axis=-1)
    return uv, float(energy)


def _count_python_smooth_flips(pts_xyz: np.ndarray, valid: np.ndarray, sigma_cells: float = 2.0) -> tuple[int, int]:
    """Independent Python verifier matching `multiscale_refine._count_topology_defects`."""
    qf = np.asarray(pts_xyz, dtype=np.float32).astype(np.float64)
    v = np.asarray(valid, dtype=bool)
    n_chk = compute_smooth_normals(qf, v, sigma_cells=sigma_cells)
    qv = v[:-1, :-1] & v[1:, :-1] & v[:-1, 1:] & v[1:, 1:]
    if not qv.any():
        return 0, 0
    ii, jj = np.nonzero(qv)
    nq = n_chk[ii, jj]
    p00 = qf[ii, jj]
    p10 = qf[ii + 1, jj]
    p01 = qf[ii, jj + 1]
    p11 = qf[ii + 1, jj + 1]
    t0 = np.cross(p10 - p00, p01 - p00)
    t1 = np.cross(p01 - p11, p10 - p11)
    f0 = np.einsum("ij,ij->i", t0, nq) <= 0.0
    f1 = np.einsum("ij,ij->i", t1, nq) <= 0.0
    du_q = 0.5 * ((p10 - p00) + (p11 - p01))
    dv_q = 0.5 * ((p01 - p00) + (p11 - p10))
    jac = np.einsum("ij,ij->i", np.cross(du_q, dv_q), nq) <= 0.0
    return int(np.sum(f0 | f1)), int(np.sum(jac))


def _python_ray_crests_ref(
    ct_rays: np.ndarray,
    sp_rays: np.ndarray | None,
    n_belts: int = 8,
    sigma_smooth: float = 1.0,
    min_sep: int = 3,
    crest_thresh: float = 0.25,
    sp_weight: float = 0.45,
    ct_trough_thresh: float = 0.20,
    sp_trough_thresh: float = 0.25,
) -> tuple[np.ndarray, list[np.ndarray]]:
    """Pure-Python/SciPy reference for K14 parity & timing comparison."""
    n_rays, k_len = ct_rays.shape
    r_grid = np.arange(k_len, dtype=np.float64)
    belt_edges = np.linspace(0.0, float(k_len - 1), n_belts + 1)
    b_air = np.zeros(n_belts, dtype=np.float64)
    b_p90 = np.ones(n_belts, dtype=np.float64)
    for b in range(n_belts):
        lo, hi = belt_edges[b], belt_edges[b + 1]
        sel = (r_grid >= lo) & (r_grid <= hi if b == n_belts - 1 else r_grid < hi)
        vals = ct_rays[:, sel].ravel()
        b_air[b] = float(np.percentile(vals, 15.0))
        b_p90[b] = float(np.percentile(vals, 90.0))
    r_centers = 0.5 * (belt_edges[:-1] + belt_edges[1:])
    air_r = np.interp(r_grid, r_centers, b_air)
    p90_r = np.interp(r_grid, r_centers, b_p90)
    span_r = np.maximum(p90_r - air_r, 1e-12)

    counts = np.zeros(n_rays, dtype=np.int32)
    certs_list: list[np.ndarray] = []
    for n in range(n_rays):
        ct_sm = ndimage.gaussian_filter1d(ct_rays[n].astype(np.float64), sigma=sigma_smooth, mode="nearest", truncate=3.0)
        cn = np.clip(np.maximum(0.0, ct_sm - air_r) / span_r, 0.0, 2.5)
        if sp_rays is not None:
            sp_sm = ndimage.gaussian_filter1d(np.clip(sp_rays[n].astype(np.float64), 0.0, 1.0), sigma=sigma_smooth, mode="nearest", truncate=3.0)
            g_ct = np.clip(cn / 0.15, 0.0, 1.0)
            sc = (1.0 - sp_weight) * cn + sp_weight * (sp_sm * g_ct)
        else:
            sp_sm = None
            sc = cn
        cands = []
        for s in range(k_len):
            if sc[s] < crest_thresh:
                continue
            vl = sc[s - 1] if s > 0 else -1.0
            vr = sc[s + 1] if s + 1 < k_len else -1.0
            if sc[s] >= vl and sc[s] >= vr and (sc[s] > vl or sc[s] > vr):
                cands.append((sc[s], s))
        cands.sort(key=lambda t: (-t[0], t[1]))
        acc: list[int] = []
        for _, s in cands:
            if all(abs(s - a) >= min_sep for a in acc):
                acc.append(s)
        acc.sort()
        counts[n] = len(acc)
        certs = np.zeros(len(acc), dtype=np.float64)
        for c in range(len(acc) - 1):
            s0, s1 = acc[c], acc[c + 1]
            pk_ct = min(cn[s0], cn[s1])
            dct = np.clip(1.0 - np.min(cn[s0 : s1 + 1]) / pk_ct, 0.0, 1.0) if pk_ct > 0 else 0.0
            w_ct = np.clip((dct - ct_trough_thresh) / max(1.0 - ct_trough_thresh, 1e-6), 0.0, 1.0)
            if sp_sm is not None:
                pk_sp = min(sp_sm[s0], sp_sm[s1])
                dsp = np.clip(1.0 - np.min(sp_sm[s0 : s1 + 1]) / pk_sp, 0.0, 1.0) if pk_sp > 1e-4 else 0.0
                w_sp = np.clip((dsp - sp_trough_thresh) / max(1.0 - sp_trough_thresh, 1e-6), 0.0, 1.0)
                certs[c] = w_ct * w_sp
            else:
                certs[c] = w_ct
        certs_list.append(certs)
    return counts, certs_list


def _python_bounded_snap_ref(
    pts_xyz: np.ndarray,
    vol_zyx: np.ndarray,
    min_gap: float = 8.0,
    delta_max: float = 5.0,
    n_samples: int = 21,
    w_bilayer: float = 0.45,
    max_slope: float = 0.25,
    smooth_iters: int = 24,
) -> np.ndarray:
    """Faithful pure-Python/SciPy reference for K15 parity & speedup comparison."""
    pts = np.asarray(pts_xyz, dtype=np.float64)
    h, w, _ = pts.shape
    valid = np.ones((h, w), dtype=bool)
    nrm = compute_smooth_normals(pts, valid, sigma_cells=2.0)
    offs = np.linspace(-delta_max, delta_max, n_samples)
    bound = min(delta_max, 0.45 * min_gap)
    prof = np.empty((n_samples, h, w), dtype=np.float64)
    for k, off in enumerate(offs):
        p = pts + off * nrm
        coords = [
            np.clip(p[..., 2], 0, vol_zyx.shape[0] - 1),
            np.clip(p[..., 1], 0, vol_zyx.shape[1] - 1),
            np.clip(p[..., 0], 0, vol_zyx.shape[2] - 1),
        ]
        prof[k] = ndimage.map_coordinates(vol_zyx, coords, order=1, mode="nearest", prefilter=False)
    pos_vals = prof[prof > 0.0]
    pthr = float(np.percentile(pos_vals, 50.0)) if pos_vals.size else 0.0
    p95 = float(np.percentile(pos_vals, 95.0)) if pos_vals.size else 1.0
    scale = max(p95 - pthr, 1.0)
    # 1D 3-tap smoothing + 2D bilayer gradients + ridge scoring
    p_sm = prof.copy()
    p_sm[1:-1] = 0.25 * prof[:-2] + 0.50 * prof[1:-1] + 0.25 * prof[2:]
    gu = np.gradient(prof, axis=1) / scale
    gv = np.gradient(prof, axis=2) / scale
    g2 = gu * gu + gv * gv
    sharp_ori = np.sqrt(g2) * (1.0 + 0.35 * (gv * gv - gu * gu) / (g2 + 1e-6))
    ct_n = (p_sm - pthr) / scale
    u_pap = np.where(ct_n >= 0.0, ct_n, 3.0 * ct_n)
    ridge = np.zeros_like(p_sm)
    ridge[1:-1] = np.maximum(0.0, (2.0 * p_sm[1:-1] - p_sm[:-2] - p_sm[2:]) / scale)
    bil = np.where(ct_n > 0.0, w_bilayer * sharp_ori, 0.0)
    score = u_pap + 0.60 * ridge + bil - 0.02 * ((offs[:, None, None] / max(delta_max, 1.0)) ** 2)
    feas = np.abs(offs) <= bound
    best_k = np.argmax(np.where(feas[:, None, None], score, -1e30), axis=0)
    delta = np.clip(offs[best_k], -bound, bound)
    lip_h = max_slope * np.linalg.norm(pts[:, 1:] - pts[:, :-1], axis=-1)
    lip_v = max_slope * np.linalg.norm(pts[1:] - pts[:-1], axis=-1)
    for it in range(smooth_iters):
        if it < smooth_iters // 2:
            delta = 0.85 * delta + 0.15 * ndimage.uniform_filter(delta, size=3, mode="nearest")
        for par in (0, 1):
            u_sl = slice(par, w - 1, 2)
            v_sl = slice(par + 1, w, 2)
            diff = delta[:, v_sl] - delta[:, u_sl]
            lim = lip_h[:, u_sl]
            ex = np.maximum(0.0, np.abs(diff) - lim)
            corr = np.where(diff >= 0.0, 0.5, -0.5) * ex
            delta[:, u_sl] += corr
            delta[:, v_sl] -= corr
        for par in (0, 1):
            u_sl = slice(par, h - 1, 2)
            v_sl = slice(par + 1, h, 2)
            diff = delta[v_sl, :] - delta[u_sl, :]
            lim = lip_v[u_sl, :]
            ex = np.maximum(0.0, np.abs(diff) - lim)
            corr = np.where(diff >= 0.0, 0.5, -0.5) * ex
            delta[u_sl, :] += corr
            delta[v_sl, :] -= corr
        delta = np.clip(delta, -bound, bound)
    q = (pts + delta[..., None] * nrm).astype(np.float32)
    _count_python_smooth_flips(q, valid, sigma_cells=2.0)
    return q


# ---------------------------------------------------------------------------
# 1. Symbol count (18), hygiene, and PURE_NUMPY fallback check
# ---------------------------------------------------------------------------


def test_v6_18_exported_symbols_and_hygiene(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify exact 18 exported C99 symbols, 0 duplicate defs, 0 shared imports, PURE_NUMPY fallback."""
    assert is_native_core_available()
    lib = load_native_core()
    assert lib is not None

    expected_18 = (
        # 14 preserved v5 symbols (K1-K11 + 3 helpers)
        "solve_2d_lipschitz_dp_c",
        "project_lipschitz_box_polytope_c",
        "bandpass_autocorr_pitch_f32",
        "ordered_multilayer_viterbi_f32",
        "hessian_sheetness_3d_f32",
        "anisotropic_winding_pde_sor_f32",
        "anisotropic_winding_pde_mg_f32",
        "phase_anchored_ray_viterbi_f32",
        "run_level_sp_consensus_f32",
        "structure_tensor_3d_f32",
        "mst_orient_normals_3d_f32",
        "gaussian_filter_3d_f32",
        "box_downsample_3d_u8_f32",
        "gate_fine_ct_sp_u8",
        # 4 new v6.0 kernels (K12-K15)
        "mincut_winding_graph_i32",
        "arap_flatten_mesh_f32",
        "dual_witness_ray_crests_f32",
        "bounded_recto_snap_f32",
    )
    missing = [s for s in expected_18 if not hasattr(lib, s)]
    assert not missing, f"Missing exported symbols: {missing}"

    # Verify via nm -gU that the exact exported symbol count is 18 (no leaked non-static helpers)
    nm_out = subprocess.check_output(["nm", "-gU", str(shared_lib_path())], text=True)
    exported = sorted(line.split()[-1].lstrip("_") for line in nm_out.strip().splitlines() if line.strip())
    assert len(exported) == 18, f"Expected exactly 18 exported symbols, got {len(exported)}: {exported}"
    assert set(exported) == set(expected_18)

    # Zero duplicate top-level def names in build_native.py
    bn_path = TRACK_ROOT / "recto_snap" / "build_native.py"
    tree = ast.parse(bn_path.read_text(encoding="utf-8"))
    names = [node.name for node in tree.body if isinstance(node, ast.FunctionDef)]
    dups = sorted({n for n in names if names.count(n) > 1})
    assert not dups, f"Duplicate function definitions in build_native.py: {dups}"

    # Zero `shared` imports in build_native.py and this test file
    for py_path in (bn_path, Path(__file__)):
        t = ast.parse(py_path.read_text(encoding="utf-8"))
        for node in ast.walk(t):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert alias.name != "shared" and not alias.name.startswith("shared.")
            elif isinstance(node, ast.ImportFrom):
                mod = node.module or ""
                assert mod != "shared" and not mod.startswith("shared.")

    # RECTO_SNAP_PURE_NUMPY=1 cleanly disables all 4 new native wrappers
    monkeypatch.setenv("RECTO_SNAP_PURE_NUMPY", "1")
    assert mincut_winding_graph_native(2, 2, np.array([0, 0, 0], np.int32), np.zeros(0, np.int32), np.zeros(0, np.float32)) is None
    assert arap_flatten_mesh_native(np.zeros((4, 4, 3), np.float32)) is None
    assert dual_witness_ray_crests_native(np.zeros((4, 16), np.float32)) is None
    assert bounded_recto_snap_native(np.zeros((4, 4, 3), np.float32), np.zeros((8, 8, 8), np.float32)) is None


# ---------------------------------------------------------------------------
# 2. K12: mincut_winding_graph_i32
# ---------------------------------------------------------------------------


def test_k12_mincut_exact_bruteforce_parity_and_cyclic_branch_cut() -> None:
    """Exact global min-cut parity vs brute force (directed & undirected + cyclic offsets + terminals)."""
    rng = np.random.default_rng(202601)
    for directed in (False, True):
        for trial in range(12):
            n_nodes, n_labels = 6, 4
            unary = rng.uniform(0.0, 5.0, size=(n_nodes, n_labels)).astype(np.float32)
            term_s = rng.uniform(0.0, 2.0, size=(n_nodes,)).astype(np.float32) if (trial % 2 == 0) else None
            term_t = rng.uniform(0.0, 2.0, size=(n_nodes,)).astype(np.float32) if (trial % 3 == 0) else None
            rows_list: list[list[tuple[int, float, int]]] = [[] for _ in range(n_nodes)]
            for u in range(n_nodes):
                for v in range(n_nodes):
                    if u == v:
                        continue
                    if not directed and v < u:
                        continue
                    if rng.random() < 0.45:
                        w = float(rng.uniform(0.2, 4.0))
                        off = int(rng.integers(-2, 3))
                        rows_list[u].append((v, w, off))
            row_ptr = np.zeros(n_nodes + 1, dtype=np.int32)
            col_idx_l, ew_l, eo_l = [], [], []
            for u in range(n_nodes):
                for v, w, off in rows_list[u]:
                    col_idx_l.append(v)
                    ew_l.append(w)
                    eo_l.append(off)
                row_ptr[u + 1] = len(col_idx_l)
            col_idx = np.asarray(col_idx_l, dtype=np.int32)
            ew = np.asarray(ew_l, dtype=np.float32)
            eo = np.asarray(eo_l, dtype=np.int32)

            ref_lbl, ref_e = _bruteforce_mrf_exact(
                n_nodes, n_labels, row_ptr, col_idx, ew, eo, unary, term_s, term_t, directed
            )
            res = mincut_winding_graph_native(
                n_nodes, n_labels, row_ptr, col_idx, ew,
                edge_offset=eo, unary_cost=unary, terminal_s=term_s, terminal_t=term_t,
                directed=directed,
            )
            assert res is not None
            c_lbl, c_conf, c_e = res
            assert np.all(c_conf == 1.0)
            assert abs(c_e - ref_e) <= 1e-3, f"Suboptimal min-cut (dir={directed}, t={trial}): C={c_e} vs exact={ref_e}"
            # Re-evaluate C labels in Python to confirm reported energy matches exactly
            eval_e = _eval_mrf_energy_py(c_lbl, row_ptr, col_idx, ew, eo, unary, term_s, term_t, n_labels, directed)
            assert abs(eval_e - ref_e) <= 1e-3
            if abs(_eval_mrf_energy_py(ref_lbl, row_ptr, col_idx, ew, eo, unary, term_s, term_t, n_labels, directed) - eval_e) <= 1e-6:
                assert int(np.sum(c_lbl)) <= int(np.sum(ref_lbl)) + 1e-6

    # Cyclic +1 branch-cut monotonicity across 2*pi seam on a 4-wrap x 16-angle spiral ring
    n_wraps, n_ang = 4, 16
    n_nodes = n_wraps * n_ang
    n_labels = 6
    adj: list[list[tuple[int, float, int]]] = [[] for _ in range(n_nodes)]
    for w_i in range(n_wraps):
        for a_i in range(n_ang):
            u = w_i * n_ang + a_i
            # Angular edge along same sheet; crossing a_i=15 -> 0 steps winding by +1!
            a_next = (a_i + 1) % n_ang
            v_ang = w_i * n_ang + a_next
            if a_i == n_ang - 1:
                # Crossing seam connects wrap w_i end to wrap w_i+1 start with delta=0, OR same wrap ring with +1:
                # Here wrap w_i at a=15 connects to wrap w_i+1 at a=0 (continuous spiral: same sheet, +1 turn!).
                if w_i + 1 < n_wraps:
                    adj[u].append(((w_i + 1) * n_ang + 0, 8.0, 1))
            else:
                adj[u].append((v_ang, 8.0, 0))
            # Radial step to next outward wrap: l[w+1, a] = l[w, a] + 1
            if w_i + 1 < n_wraps:
                adj[u].append(((w_i + 1) * n_ang + a_i, 6.0, 1))
    row_ptr = np.zeros(n_nodes + 1, dtype=np.int32)
    ci_l, ew_l, eo_l = [], [], []
    for u in range(n_nodes):
        for v, wt, off in adj[u]:
            ci_l.append(v)
            ew_l.append(wt)
            eo_l.append(off)
        row_ptr[u + 1] = len(ci_l)
    unary = np.zeros((n_nodes, n_labels), dtype=np.float32)
    # Anchor node (0, 0) strongly to winding 0; corrupt 25% of other nodes with misleading unary noise
    unary[0, :] = 100.0
    unary[0, 0] = 0.0
    for u in range(1, n_nodes):
        if rng.random() < 0.25:
            bad_l = int(rng.integers(0, n_labels))
            unary[u, bad_l] = -1.5
    res = mincut_winding_graph_native(
        n_nodes, n_labels, row_ptr, np.asarray(ci_l, np.int32), np.asarray(ew_l, np.float32),
        edge_offset=np.asarray(eo_l, np.int32), unary_cost=unary, directed=False,
    )
    assert res is not None
    lbl, _, _ = res
    lbl_2d = lbl.reshape(n_wraps, n_ang)
    expected_2d = np.repeat(np.arange(n_wraps, dtype=np.int32)[:, None], n_ang, axis=1)
    assert np.array_equal(lbl_2d, expected_2d), f"Cyclic +1 branch-cut spiral failed:\n{lbl_2d}"


def test_k12_mincut_mc_recount_determinism_and_scipy_speedup(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """5x MC recounts, bit-exact 0.0 1v4 thread drift, SciPy maximum_flow parity & speedup."""
    # Build a 40 x 40 scroll-grid Ishikawa graph (1,600 nodes, 6 labels => 8,000 flow vertices)
    h, w, n_labels = 40, 40, 6
    n_nodes = h * w
    rng = np.random.default_rng(4242)
    adj: list[list[tuple[int, float, int]]] = [[] for _ in range(n_nodes)]
    for i in range(h):
        for j in range(w):
            u = i * w + j
            if j + 1 < w:
                adj[u].append((u + 1, float(rng.uniform(1.5, 4.0)), 0))
            if i + 1 < h:
                # Radial step every 8 rows
                off = 1 if (i % 8 == 7) else 0
                adj[u].append((u + w, float(rng.uniform(1.5, 4.0)), off))
    row_ptr = np.zeros(n_nodes + 1, dtype=np.int32)
    ci_l, ew_l, eo_l = [], [], []
    for u in range(n_nodes):
        for v, wt, off in adj[u]:
            ci_l.append(v)
            ew_l.append(wt)
            eo_l.append(off)
        row_ptr[u + 1] = len(ci_l)
    ci = np.asarray(ci_l, dtype=np.int32)
    ew = np.asarray(ew_l, dtype=np.float32)
    eo = np.asarray(eo_l, dtype=np.int32)

    true_l = (np.arange(h, dtype=np.int32) // 8)[:, None] * np.ones((1, w), dtype=np.int32)
    unary = np.abs(np.arange(n_labels, dtype=np.float32)[None, :] - true_l.ravel()[:, None]) * 1.5
    unary += rng.uniform(0.0, 0.8, size=unary.shape).astype(np.float32)
    # Create an ambiguous strip in the middle where two labels tie closely
    amb = np.zeros((h, w), dtype=bool)
    amb[18:22, 18:22] = True
    unary[amb.ravel(), :] = 1.0
    unary[amb.ravel(), 2] = 0.98
    unary[amb.ravel(), 3] = 1.00

    # 1. Parity & speedup vs SciPy maximum_flow Ishikawa reference
    t0 = time.perf_counter()
    ref_lbl, ref_e = _scipy_ishikawa_mincut_ref(n_nodes, n_labels, row_ptr, ci, ew, eo, unary, directed=False)
    t_scipy = time.perf_counter() - t0

    _ = mincut_winding_graph_native(n_nodes, n_labels, row_ptr, ci, ew, edge_offset=eo, unary_cost=unary)
    t_c = float("inf")
    res_c = None
    for _ in range(3):
        t0 = time.perf_counter()
        res_c = mincut_winding_graph_native(n_nodes, n_labels, row_ptr, ci, ew, edge_offset=eo, unary_cost=unary)
        t_c = min(t_c, time.perf_counter() - t0)
    assert res_c is not None
    c_lbl, _, c_e = res_c
    assert abs(c_e - ref_e) / max(abs(ref_e), 1.0) <= 1e-4, f"K12 vs SciPy energy mismatch: {c_e} vs {ref_e}"
    assert int(np.sum(c_lbl != ref_lbl)) == 0, "Expected exact label match with SciPy canonical min-cut"

    speedup = t_scipy / max(t_c, 1e-6)
    assert speedup >= 3.0, f"Expected >= 3x K12 speedup vs SciPy, got {speedup:.2f}x ({t_scipy*1e3:.1f}ms vs {t_c*1e3:.1f}ms)"

    # 2. 5x Monte-Carlo recount confidence + 0.0 1v4 thread drift
    monkeypatch.setenv("RECTO_SNAP_THREADS", "1")
    mc_t1 = mincut_winding_graph_native(
        n_nodes, n_labels, row_ptr, ci, ew, edge_offset=eo, unary_cost=unary,
        n_recounts=5, perturb_sigma=0.35, seed=9999,
    )
    monkeypatch.setenv("RECTO_SNAP_THREADS", "4")
    mc_t4 = mincut_winding_graph_native(
        n_nodes, n_labels, row_ptr, ci, ew, edge_offset=eo, unary_cost=unary,
        n_recounts=5, perturb_sigma=0.35, seed=9999,
    )
    assert mc_t1 is not None and mc_t4 is not None
    assert np.array_equal(mc_t1[0], mc_t4[0])
    assert float(np.max(np.abs(mc_t1[1] - mc_t4[1]))) == 0.0, "Expected 0.0 1v4 drift in K12 MC confidence"
    assert mc_t1[2] == mc_t4[2]
    assert float(np.min(mc_t1[1])) >= 0.0 and float(np.max(mc_t1[1])) <= 1.0
    assert float(np.mean(mc_t1[1][~amb.ravel()])) > 0.95

    # 3. Whole-scroll scale check (8,000 nodes x 8 labels = 56,000 flow vertices) completes in < 2.0s
    hs, ws, ls = 80, 100, 8
    ns = hs * ws
    ii, jj = np.meshgrid(np.arange(hs, dtype=np.int32), np.arange(ws, dtype=np.int32), indexing="ij")
    u_r = np.concatenate([
        (ii[:, :-1] * ws + jj[:, :-1]).ravel(),
        (ii[:-1, :] * ws + jj[:-1, :]).ravel(),
    ])
    v_r = np.concatenate([
        (ii[:, 1:] * ws + jj[:, 1:]).ravel(),
        (ii[1:, :] * ws + jj[1:, :]).ravel(),
    ])
    order = np.argsort(u_r, kind="stable")
    u_r, v_r = u_r[order], v_r[order]
    rp_s = np.zeros(ns + 1, dtype=np.int32)
    np.add.at(rp_s, u_r + 1, 1)
    np.cumsum(rp_s, out=rp_s)
    ew_s = np.full(u_r.size, 2.5, dtype=np.float32)
    eo_s = np.where((v_r - u_r == ws) & ((u_r // ws) % 10 == 9), 1, 0).astype(np.int32)
    u_cost_s = np.abs(np.arange(ls, dtype=np.float32)[None, :] - (ii.ravel() // 10)[:, None]).astype(np.float32)
    t0 = time.perf_counter()
    res_big = mincut_winding_graph_native(ns, ls, rp_s, v_r.astype(np.int32), ew_s, edge_offset=eo_s, unary_cost=u_cost_s)
    dt_big = time.perf_counter() - t0
    assert res_big is not None
    assert dt_big < 2.0, f"Whole-scroll K12 took too long: {dt_big:.2f}s"
    assert np.array_equal(res_big[0].reshape(hs, ws), (ii // 10))


# ---------------------------------------------------------------------------
# 3. K13: arap_flatten_mesh_f32
# ---------------------------------------------------------------------------


def test_k13_arap_developable_cone_tears_packing_parity_and_speedup(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """K13 ARAP: low stretch on cone, tear masking & packing, SciPy parity, 0.0 1v4 drift, speedup."""
    # 1. Curved tapered conical scroll sheet (naive grid has >25% stretch!)
    h, w = 28, 36
    ii, jj = np.meshgrid(np.arange(h, dtype=np.float64), np.arange(w, dtype=np.float64), indexing="ij")
    z = ii * 3.0
    rad = 30.0 + 0.55 * z  # radius grows by ~1.5x from bottom to top -> strong conical fan
    theta = (jj - w * 0.5) * (0.08)
    pts_cone = np.stack([rad * np.cos(theta), rad * np.sin(theta), z], axis=-1).astype(np.float32)

    # Check ARAP energy monotonically decreases with iterations
    energies = []
    for n_it in (0, 2, 10, 40):
        res_it = arap_flatten_mesh_native(pts_cone, max_arap_iters=n_it, cg_iters_per_step=25, tol=0.0)
        assert res_it is not None
        energies.append(res_it[4]["energy"])
    for a, b in zip(energies[:-1], energies[1:]):
        assert b <= a + 1e-8, f"ARAP energy increased: {energies}"
    assert energies[-1] < 0.05 * energies[0], f"Expected dramatic ARAP energy reduction: {energies}"

    # Verify stretch > 10% << 19% and p95 < 2% on developable cone
    res_cone = arap_flatten_mesh_native(pts_cone, max_arap_iters=60, cg_iters_per_step=25, tol=1e-7)
    assert res_cone is not None
    uv_c, v_out, comp_c, stretch_c, info_c = res_cone
    assert info_c["n_components"] == 1
    assert info_c["n_torn_edges"] == 0
    assert v_out.all()
    pct_gt10 = float(np.mean(stretch_c[v_out] > 0.10)) * 100.0
    p95_s = float(np.percentile(stretch_c[v_out], 95.0)) * 100.0
    assert pct_gt10 < 1.0, f"Expected stretch>10% < 1% on cone, got {pct_gt10:.2f}%"
    assert p95_s < 2.0, f"Expected p95 stretch < 2% on cone, got {p95_s:.2f}%"

    # 2. Parity vs SciPy float64 sparse direct-solve ARAP reference
    uv_ref, e_ref = _scipy_arap_reference(pts_cone, n_iters=30)
    res_30 = arap_flatten_mesh_native(pts_cone, max_arap_iters=30, cg_iters_per_step=100, tol=0.0)
    assert res_30 is not None
    e_c30 = res_30[4]["energy"]
    assert abs(e_c30 - e_ref) / max(e_ref, 1.0) <= 1e-4, f"ARAP energy vs SciPy ref: {e_c30:.6f} vs {e_ref:.6f}"
    # Compare 2D edge lengths against SciPy reference
    uv_c30 = res_30[0].astype(np.float64)
    eh_c = np.linalg.norm(uv_c30[:, 1:] - uv_c30[:, :-1], axis=-1)
    eh_r = np.linalg.norm(uv_ref[:, 1:] - uv_ref[:, :-1], axis=-1)
    assert float(np.percentile(np.abs(eh_c - eh_r) / np.maximum(eh_r, 1e-6), 95)) < 0.01

    # 3. Torn-gap masking & component packing (eliminates PHerc0191-like outlier spikes!)
    pts_torn = pts_cone.copy()
    pts_torn[:, 18:, 0] += 85.0  # 85-voxel tear splitting mesh into 2 disjoint sheets
    pts_torn[10, 10, 2] += 200.0  # wild single-vertex outlier spike
    res_torn = arap_flatten_mesh_native(pts_torn, tear_ratio=2.5, max_arap_iters=40, pack_components=True)
    assert res_torn is not None
    uv_t, v_t, comp_t, st_t, info_t = res_torn
    assert info_t["n_torn_edges"] >= h + 4
    assert info_t["n_components"] == 2
    assert not v_t[10, 10], "Isolated 200-vox outlier spike must be masked out"
    # Verify the two packed components have strictly non-overlapping 2D UV bounding boxes
    c0 = comp_t == 0
    c1 = comp_t == 1
    assert c0.any() and c1.any()
    u0_min, u0_max = float(uv_t[c0, 0].min()), float(uv_t[c0, 0].max())
    v0_min, v0_max = float(uv_t[c0, 1].min()), float(uv_t[c0, 1].max())
    u1_min, u1_max = float(uv_t[c1, 0].min()), float(uv_t[c1, 0].max())
    v1_min, v1_max = float(uv_t[c1, 1].min()), float(uv_t[c1, 1].max())
    disjoint = (u0_max < u1_min) or (u1_max < u0_min) or (v0_max < v1_min) or (v1_max < v0_min)
    assert disjoint, f"Packed components overlap: [{u0_min},{u0_max}]x[{v0_min},{v0_max}] vs [{u1_min},{u1_max}]x[{v1_min},{v1_max}]"
    assert float(np.percentile(st_t[v_t], 95.0)) < 0.03, "Tear masking must eliminate outlier stretch spikes"

    # 4. Bit-exact 0.0 1v4 thread drift & speedup on 64x64 curved sheet
    hb, wb = 64, 64
    iib, jjb = np.meshgrid(np.arange(hb, dtype=np.float64), np.arange(wb, dtype=np.float64), indexing="ij")
    zb = iib * 2.5
    rb = 40.0 + 0.4 * zb
    thb = (jjb - wb * 0.5) * 0.05
    pts_big = np.stack([rb * np.cos(thb), rb * np.sin(thb), zb], axis=-1).astype(np.float32)

    monkeypatch.setenv("RECTO_SNAP_THREADS", "1")
    out_t1 = arap_flatten_mesh_native(pts_big, max_arap_iters=25, cg_iters_per_step=20, tol=1e-6)
    monkeypatch.setenv("RECTO_SNAP_THREADS", "4")
    out_t4 = arap_flatten_mesh_native(pts_big, max_arap_iters=25, cg_iters_per_step=20, tol=1e-6)
    assert out_t1 is not None and out_t4 is not None
    assert float(np.max(np.abs(out_t1[0] - out_t4[0]))) == 0.0, "Expected 0.0 1v4 drift in K13 UV"
    assert np.array_equal(out_t1[1], out_t4[1])
    assert np.array_equal(out_t1[2], out_t4[2])
    assert float(np.max(np.abs(out_t1[3] - out_t4[3]))) == 0.0
    assert out_t1[4]["energy"] == out_t4[4]["energy"]

    t0 = time.perf_counter()
    _ = _scipy_arap_reference(pts_big, n_iters=20)
    t_py = time.perf_counter() - t0

    t_c = float("inf")
    for _ in range(3):
        t0 = time.perf_counter()
        _ = arap_flatten_mesh_native(pts_big, max_arap_iters=20, cg_iters_per_step=20, tol=0.0)
        t_c = min(t_c, time.perf_counter() - t0)
    speedup = t_py / max(t_c, 1e-6)
    assert speedup >= 3.0, f"Expected >= 3x K13 speedup vs SciPy ARAP, got {speedup:.2f}x ({t_py*1e3:.1f}ms vs {t_c*1e3:.1f}ms)"


# ---------------------------------------------------------------------------
# 4. K14: dual_witness_ray_crests_f32
# ---------------------------------------------------------------------------


def test_k14_dual_witness_scale_invariance_belts_gating_and_speedup(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """K14: exact alpha scale invariance, core-to-rim self-calibration, touching-sheet gating, dual-witness FP cut."""
    n_rays, n_samples = 64, 240
    s = np.arange(n_samples, dtype=np.float64)[None, :]
    # 12 sheets placed at s = 15, 34, 53, ..., 224 (pitch = 19) with a 3.5x core-to-rim intensity decay!
    peaks = np.arange(15, 230, 19, dtype=np.float64)
    gain_r = 3.5 - 2.5 * (s / (n_samples - 1))  # 3.5 at core -> 1.0 at rim
    ct = np.full((n_rays, n_samples), 20.0, dtype=np.float64) * gain_r
    sp = np.zeros((n_rays, n_samples), dtype=np.float64)
    for pk in peaks:
        bump = np.exp(-0.5 * ((s - pk) / 2.2) ** 2)
        ct += (140.0 * gain_r) * bump
        sp += 0.92 * bump
    sp = np.clip(sp, 0.0, 1.0)
    ct_f32 = ct.astype(np.float32)
    sp_f32 = sp.astype(np.float32)

    # 1. Core-to-rim self-calibrating radial-belt mass normalization (fixes core-to-rim drift)
    base = dual_witness_ray_crests_native(ct_f32, sp_rays=sp_f32, n_belts=8, max_crests=32)
    assert base is not None
    cnt, pos, mass, aw, cert, b_mref, b_air = base
    assert np.all(cnt == len(peaks)), f"Expected {len(peaks)} crests/ray, got min={cnt.min()}, max={cnt.max()}"
    core_mass = float(np.median(mass[:, :3]))
    rim_mass = float(np.median(mass[:, len(peaks) - 3 : len(peaks)]))
    assert abs(core_mass - 1.0) < 0.15 and abs(rim_mass - 1.0) < 0.15
    assert abs(core_mass - rim_mass) < 0.15, f"Core-to-rim drift not calibrated: core={core_mass:.3f}, rim={rim_mass:.3f}"
    # All true clean inter-sheet gaps are strongly certified & high along-sheet weight
    assert float(np.min(cert[:, : len(peaks) - 1])) > 0.80
    assert float(np.min(aw[:, : len(peaks)])) > 0.70

    # 2. Exact multiplicative scanner gain scale invariance (alpha in [0.01, 1000.0])
    for alpha in (0.01, 0.37, 7.5, 1000.0):
        scaled = dual_witness_ray_crests_native((ct_f32 * alpha).astype(np.float32), sp_rays=sp_f32, n_belts=8, max_crests=32)
        assert scaled is not None
        assert np.array_equal(scaled[0], cnt)
        assert float(np.max(np.abs(scaled[1] - pos))) <= 1e-4
        assert float(np.max(np.abs(scaled[2] - mass))) <= 1e-3
        assert float(np.max(np.abs(scaled[3] - aw))) <= 1e-3
        assert float(np.max(np.abs(scaled[4] - cert))) <= 1e-3
        rel_mref = np.abs(scaled[5] - b_mref * alpha) / np.maximum(b_mref * alpha, 1e-12)
        assert float(np.max(rel_mref)) <= 1e-3

    # 3. Touching-sheet along-sheet weight gating & independent dual-witness FP rejection
    # Build 4 explicit scenarios on separate rays:
    #   ray 0..15:  clean separated sheets (both CT air trough + SP gap) -> cert > 0.7, aw > 0.7
    #   ray 16..31: touching sheets / SP-hallucinated gap in solid CT (CT solid, SP dips) -> cert < 0.05, aw < 0.2
    #   ray 32..47: CT internal crack with continuous SP (CT dips, SP solid=0.9) -> cert < 0.05
    ct_sc = ct_f32[:48].copy()
    sp_sc = sp_f32[:48].copy()
    # Gap between peak 4 (s=91) and peak 5 (s=110)
    p4, p5 = int(peaks[4]), int(peaks[5])
    # Regime B (rays 16..31): fill CT valley solid (no CT air gap!) while keeping SP gap
    ct_sc[16:32, p4 : p5 + 1] = np.maximum(ct_sc[16:32, p4 : p5 + 1], ct_sc[16:32, p4 : p4 + 1] * 0.96)
    # Regime C (rays 32..47): fill SP valley solid (no SP gap!) while keeping CT air trough
    sp_sc[32:48, p4 : p5 + 1] = 0.90

    res_sc = dual_witness_ray_crests_native(ct_sc, sp_rays=sp_sc, n_belts=4, max_crests=32)
    assert res_sc is not None
    _, _, _, aw_sc, cert_sc, _, _ = res_sc
    assert float(np.mean(cert_sc[:16, 4])) > 0.80, "True dual-witness gap must certify high"
    assert float(np.mean(cert_sc[16:32, 4])) < 0.05, "SP-only hallucinated gap in solid CT must NOT certify"
    assert float(np.mean(cert_sc[32:48, 4])) < 0.05, "CT-only crack in continuous SP must NOT certify"
    assert float(np.mean(aw_sc[16:32, 4])) < 0.25, "Touching sheets must get strongly down-weighted along-sheet weight"
    assert float(np.mean(aw_sc[:16, 4])) > 0.70

    # CT-only mode (sp_rays=None): merged solid sheets fuse into a double-mass crest (mass ~ 2.0),
    # while partially touching sheets (shallow 12% CT dip < ct_trough_thresh=0.20) reject certification.
    ct_touch_ctonly = ct_f32[:32].copy()
    ct_touch_ctonly[16:32, p4 : p5 + 1] = np.maximum(
        ct_touch_ctonly[16:32, p4 : p5 + 1],
        ct_touch_ctonly[16:32, p4 : p4 + 1] * 0.88,
    )
    res_ctonly = dual_witness_ray_crests_native(ct_touch_ctonly, sp_rays=None, n_belts=4, max_crests=32)
    assert res_ctonly is not None
    assert float(np.mean(res_ctonly[4][:16, 4])) > 0.80
    assert float(np.mean(res_ctonly[4][16:32, 4])) < 0.05
    # Verify merged solid lump in CT-only mode has double normalized mass (~2.0) and suppressed along_weight
    res_merged = dual_witness_ray_crests_native(ct_sc, sp_rays=None, n_belts=4, max_crests=32)
    assert res_merged is not None
    assert np.all(res_merged[0][16:32] == len(peaks) - 1)
    assert float(np.median(res_merged[2][16:32, 4])) > 1.70
    assert float(np.mean(res_merged[3][16:32, 4])) < 0.45

    # 4. Parity vs Python/SciPy reference
    ref_cnt, ref_certs = _python_ray_crests_ref(ct_sc, sp_sc, n_belts=4)
    assert np.array_equal(res_sc[0], ref_cnt)
    max_cert_err = max(float(np.max(np.abs(cert_sc[i, : ref_cnt[i]] - ref_certs[i]))) for i in range(48))
    assert max_cert_err <= 0.02, f"K14 dual-witness cert parity error vs Python ref: {max_cert_err:.4f}"

    # 5. Bit-exact 0.0 1v4 thread drift & speedup on 512 x 256 rays
    rng = np.random.default_rng(777)
    ct_big = np.tile(ct_f32[:1], (512, 1)) + rng.normal(0.0, 2.5, size=(512, n_samples)).astype(np.float32)
    sp_big = np.clip(np.tile(sp_f32[:1], (512, 1)) + rng.normal(0.0, 0.03, size=(512, n_samples)), 0.0, 1.0).astype(np.float32)

    monkeypatch.setenv("RECTO_SNAP_THREADS", "1")
    out_t1 = dual_witness_ray_crests_native(ct_big, sp_rays=sp_big, n_belts=8, max_crests=32)
    monkeypatch.setenv("RECTO_SNAP_THREADS", "4")
    out_t4 = dual_witness_ray_crests_native(ct_big, sp_rays=sp_big, n_belts=8, max_crests=32)
    assert out_t1 is not None and out_t4 is not None
    for a1, a4 in zip(out_t1, out_t4):
        assert float(np.max(np.abs(a1 - a4))) == 0.0, "Expected 0.0 1v4 drift in K14"

    t0 = time.perf_counter()
    _ = _python_ray_crests_ref(ct_big, sp_big, n_belts=8)
    t_py = time.perf_counter() - t0

    t_c = float("inf")
    for _ in range(3):
        t0 = time.perf_counter()
        _ = dual_witness_ray_crests_native(ct_big, sp_rays=sp_big, n_belts=8, max_crests=32)
        t_c = min(t_c, time.perf_counter() - t0)
    speedup = t_py / max(t_c, 1e-6)
    assert speedup >= 5.0, f"Expected >= 5x K14 speedup vs Python/SciPy, got {speedup:.2f}x ({t_py*1e3:.1f}ms vs {t_c*1e3:.1f}ms)"


# ---------------------------------------------------------------------------
# 5. K15: bounded_recto_snap_f32
# ---------------------------------------------------------------------------


def test_k15_bounded_recto_snap_corridor_zero_crossing_and_smooth_flips(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """K15: |shift|<=0.45*min_gap, 0 inter-wrap crossings, f_smooth==0, CT lock, 0.0 1v4 drift, speedup."""
    # Build 3D CT volume (Z=36, Y=64, X=64) with 3 parallel curved papyrus wraps separated by gap = 7.0 vox
    nz, ny, nx = 36, 64, 64
    zz, yy, xx = np.meshgrid(
        np.arange(nz, dtype=np.float32),
        np.arange(ny, dtype=np.float32),
        np.arange(nx, dtype=np.float32),
        indexing="ij",
    )
    # Curved wrap centers x = x_k + 2.5 * sin(y / 14) + 0.05 * z
    curve = 2.5 * np.sin(yy / 14.0) + 0.05 * zz
    gap = 7.0
    x_centers = (22.0, 22.0 + gap, 22.0 + 2.0 * gap)
    vol = np.full((nz, ny, nx), 22.0, dtype=np.float32)
    # Add papyrus sheets + circumferential bilayer fiber modulation along recto side (+0.5 vox)
    for xc in x_centers:
        d = xx - (xc + curve)
        vol += 165.0 * np.exp(-0.5 * (d / 1.35) ** 2)
        vol += 22.0 * np.exp(-0.5 * ((d - 0.5) / 0.8) ** 2) * np.sin(yy * 1.1)

    # Create 3 initial wrap meshes displaced off-center by +1.8, -1.6, +2.0 voxels
    h, w = 24, 36
    gi, gj = np.meshgrid(
        np.linspace(5.0, nz - 6.0, h, dtype=np.float32),
        np.linspace(8.0, ny - 9.0, w, dtype=np.float32),
        indexing="ij",
    )
    snapped_wraps = []
    min_gap_arr = np.full((h, w), gap, dtype=np.float32)
    for k_idx, (xc, init_err) in enumerate(zip(x_centers, (1.8, -1.6, 2.0))):
        px = xc + 2.5 * np.sin(gj / 14.0) + 0.05 * gi + init_err
        pts_init = np.stack([px, gj, gi], axis=-1).astype(np.float32)

        # Intentionally pass corridor_frac=0.95 & delta_max_vox=12.0 to verify hard <= 0.45 clamp!
        res = bounded_recto_snap_native(
            pts_init, vol, min_gap_vox=min_gap_arr,
            corridor_frac=0.95, delta_max_vox=12.0, n_samples=25,
            w_bilayer=0.40, max_slope=0.25, smooth_normal_sigma=2.0, smooth_iters=24,
        )
        assert res is not None
        pts_out, delta_out, info = res
        assert info["flips_after"] == 0, f"Wrap {k_idx} had flips_after={info['flips_after']}"
        assert info["max_corridor_ratio"] <= 0.45 + 1e-6

        # Strict float64 verification of corridor bound |shift| <= 0.45 * min_gap
        disp = np.linalg.norm(pts_out.astype(np.float64) - pts_init.astype(np.float64), axis=-1)
        assert float(np.max(disp / gap)) <= 0.45 + 1e-7, f"Corridor exceeded 0.45: {float(np.max(disp / gap))}"

        # Independent Python sigma_cells=2.0 smooth-normal flip & Jacobian check == 0
        py_flips, py_jac = _count_python_smooth_flips(pts_out, np.ones((h, w), dtype=bool), sigma_cells=2.0)
        assert py_flips == 0 and py_jac == 0, f"Independent Python check found flips={py_flips}, jac={py_jac}"

        # Verify snapping moved vertices accurately onto the CT papyrus ridge
        true_x = xc + 2.5 * np.sin(pts_out[..., 1] / 14.0) + 0.05 * pts_out[..., 2]
        med_err_after = float(np.median(np.abs(pts_out[..., 0] - true_x)))
        assert med_err_after < 0.65, f"Wrap {k_idx} did not lock onto CT sheet: med_err={med_err_after:.3f} (was {abs(init_err)})"
        snapped_wraps.append(pts_out)

    # Verify strict 0 inter-wrap crossings (min separation >= 0.10 * gap = 0.70 vox)
    for k in range(2):
        sep = snapped_wraps[k + 1][..., 0] - snapped_wraps[k][..., 0]
        assert float(np.min(sep)) >= 0.10 * gap, f"Inter-wrap crossing / corridor breach: min_sep={float(np.min(sep)):.3f}"

    # Test pre-existing base-mesh creases + masked hole -> K15 enforces flips_after == 0!
    px_bad = x_centers[1] + 2.5 * np.sin(gj / 14.0) + 0.05 * gi
    pts_creased = np.stack([px_bad, gj, gi], axis=-1).astype(np.float32)
    # Inject a deliberate local fold crease in the input mesh (pinching column 18 past column 19!)
    pts_creased[10:14, 18, 1] += 2.2
    pts_creased[10:14, 19, 1] -= 2.2
    valid_hole = np.ones((h, w), dtype=bool)
    valid_hole[3:6, 4:7] = False
    flips_in, _ = _count_python_smooth_flips(pts_creased, valid_hole, sigma_cells=2.0)
    assert flips_in > 0, "Expected synthetic creased input to have pre-existing flips"

    res_fix = bounded_recto_snap_native(
        pts_creased, vol, valid=valid_hole, min_gap_vox=np.full((h, w), 8.0, np.float32),
        corridor_frac=0.45, delta_max_vox=3.6, allow_tangent_relax=True,
    )
    assert res_fix is not None
    pts_fixed, _, info_fix = res_fix
    assert info_fix["flips_before"] > 0
    assert info_fix["flips_after"] == 0, f"Failed to eliminate pre-existing flips: {info_fix}"
    assert info_fix["max_corridor_ratio"] <= 0.45 + 1e-6
    py_flips_fix, py_jac_fix = _count_python_smooth_flips(pts_fixed, valid_hole, sigma_cells=2.0)
    assert py_flips_fix == 0 and py_jac_fix == 0

    # Bit-exact 0.0 1v4 thread drift + speedup benchmark on 80 x 80 mesh
    hb, wb = 80, 80
    gib, gjb = np.meshgrid(
        np.linspace(4.0, nz - 5.0, hb, dtype=np.float32),
        np.linspace(6.0, ny - 7.0, wb, dtype=np.float32),
        indexing="ij",
    )
    pxb = x_centers[1] + 2.5 * np.sin(gjb / 14.0) + 0.05 * gib + 1.4
    pts_big = np.stack([pxb, gjb, gib], axis=-1).astype(np.float32)

    monkeypatch.setenv("RECTO_SNAP_THREADS", "1")
    out_t1 = bounded_recto_snap_native(pts_big, vol, default_min_gap_vox=gap, delta_max_vox=3.5, n_samples=21)
    monkeypatch.setenv("RECTO_SNAP_THREADS", "4")
    out_t4 = bounded_recto_snap_native(pts_big, vol, default_min_gap_vox=gap, delta_max_vox=3.5, n_samples=21)
    assert out_t1 is not None and out_t4 is not None
    assert float(np.max(np.abs(out_t1[0] - out_t4[0]))) == 0.0, "Expected 0.0 1v4 drift in K15 pts"
    assert float(np.max(np.abs(out_t1[1] - out_t4[1]))) == 0.0, "Expected 0.0 1v4 drift in K15 delta"
    assert out_t1[2] == out_t4[2]

    t0 = time.perf_counter()
    _ = _python_bounded_snap_ref(pts_big, vol, min_gap=gap, delta_max=3.5, n_samples=21)
    t_py = time.perf_counter() - t0

    t_c = float("inf")
    for _ in range(3):
        t0 = time.perf_counter()
        _ = bounded_recto_snap_native(pts_big, vol, default_min_gap_vox=gap, delta_max_vox=3.5, n_samples=21)
        t_c = min(t_c, time.perf_counter() - t0)
    speedup = t_py / max(t_c, 1e-6)
    assert speedup >= 3.0, f"Expected >= 3x K15 speedup vs Python/SciPy, got {speedup:.2f}x ({t_py*1e3:.1f}ms vs {t_c*1e3:.1f}ms)"


# ---------------------------------------------------------------------------
# 6. Adversarial edge-case & stress verification across K12-K15
# ---------------------------------------------------------------------------


def test_v6_adversarial_edge_cases_and_dual_witness_fp_bound() -> None:
    """Stress-test corner cases: degenerate inputs, NaNs, multi-component packing, FP product bound, variable corridors."""
    # --- K12 edge cases ---
    # Empty graph, 1-label graph, negative weight rejection, binary s-t terminal-only cut, hard directed monotonicity
    res0 = mincut_winding_graph_native(0, 4, np.array([0], np.int32), np.zeros(0, np.int32), np.zeros(0, np.float32))
    assert res0 is not None and res0[0].size == 0 and res0[2] == 0.0

    res1 = mincut_winding_graph_native(4, 1, np.zeros(5, np.int32), np.zeros(0, np.int32), np.zeros(0, np.float32))
    assert res1 is not None and np.all(res1[0] == 0)

    # Reject negative edge weight cleanly
    bad_w = mincut_winding_graph_native(
        2, 2, np.array([0, 1, 1], np.int32), np.array([1], np.int32), np.array([-1.0], np.float32)
    )
    assert bad_w is None

    # Binary s-t terminal-only cut (L=2, unary=None): node 0 attached to S (ts=10), node 1 attached to T (tt=10), edge w=3
    res_bin = mincut_winding_graph_native(
        2, 2, np.array([0, 1, 1], np.int32), np.array([1], np.int32), np.array([3.0], np.float32),
        terminal_s=np.array([10.0, 0.0], np.float32),
        terminal_t=np.array([0.0, 10.0], np.float32),
        directed=False,
    )
    assert res_bin is not None
    assert list(res_bin[0]) == [1, 0] and abs(res_bin[2] - 3.0) <= 1e-5

    # Hard directed monotonicity l[i+1] >= l[i] + 1 across a 5-node chain even against opposing unaries
    rp_ch = np.array([0, 1, 2, 3, 4, 4], np.int32)
    ci_ch = np.array([1, 2, 3, 4], np.int32)
    ew_ch = np.full(4, 1e5, np.float32)
    eo_ch = np.ones(4, np.int32)
    # Opposing unary prefers label 0 for ALL nodes, yet hard constraint forces 0 < 1 < 2 < 3 < 4!
    u_opp = np.arange(5, dtype=np.float32)[None, :].repeat(5, axis=0)
    res_mono = mincut_winding_graph_native(
        5, 5, rp_ch, ci_ch, ew_ch, edge_offset=eo_ch, unary_cost=u_opp, directed=True
    )
    assert res_mono is not None
    assert list(res_mono[0]) == [0, 1, 2, 3, 4], f"Hard monotonicity violated: {res_mono[0]}"

    # --- K13 edge cases ---
    # 1x5 degenerate grid, NaNs in masked cells, 480-deg Archimedean spiral, 4 disconnected components packing
    res_1d = arap_flatten_mesh_native(np.zeros((1, 5, 3), np.float32))
    assert res_1d is not None and res_1d[4]["n_components"] == 0

    # 480-degree Archimedean spiral (like PHercParis4!)
    hs, ws = 24, 96
    ii, jj = np.meshgrid(np.arange(hs, dtype=np.float64), np.arange(ws, dtype=np.float64), indexing="ij")
    th = jj * (np.deg2rad(480.0) / (ws - 1))
    rad = 18.0 + 3.2 * th  # spirals outward smoothly over 480 deg
    pts_spiral = np.stack([rad * np.cos(th), rad * np.sin(th), ii * 3.0], axis=-1).astype(np.float32)
    res_sp = arap_flatten_mesh_native(pts_spiral, max_arap_iters=50, cg_iters_per_step=30, tol=1e-6)
    assert res_sp is not None
    assert res_sp[4]["n_components"] == 1
    assert float(np.mean(res_sp[3][res_sp[1]] > 0.10)) == 0.0, "480-deg spiral must have 0% stretch > 10%"
    assert float(np.percentile(res_sp[3][res_sp[1]], 95.0)) < 0.01

    # 4 disjoint blocks + NaN hole
    pts_4 = np.zeros((20, 20, 3), np.float32)
    gi, gj = np.meshgrid(np.arange(20, dtype=np.float32), np.arange(20, dtype=np.float32), indexing="ij")
    pts_4[..., 0] = gj * 2.0
    pts_4[..., 1] = gi * 2.0
    v_4 = np.ones((20, 20), dtype=bool)
    v_4[9:11, :] = False
    v_4[:, 9:11] = False
    pts_4[9:11, 9:11, :] = np.nan
    res_4 = arap_flatten_mesh_native(pts_4, valid=v_4, pack_components=True)
    assert res_4 is not None
    uv4, v4_out, cid4, st4, info4 = res_4
    assert info4["n_components"] == 4
    assert np.isfinite(uv4).all() and np.isfinite(st4).all()
    # Check pairwise non-overlap across all 4 packed component bboxes
    boxes = []
    for c in range(4):
        m = cid4 == c
        boxes.append((float(uv4[m, 0].min()), float(uv4[m, 0].max()), float(uv4[m, 1].min()), float(uv4[m, 1].max())))
    for a in range(4):
        for b in range(a + 1, 4):
            ba, bb = boxes[a], boxes[b]
            assert (ba[1] < bb[0]) or (bb[1] < ba[0]) or (ba[3] < bb[2]) or (bb[3] < ba[2]), f"Overlap {ba} vs {bb}"

    # --- K14 edge cases + statistical dual-witness FP product bound ---
    # Constant flat air rays & all-invalid rays produce 0 crests and no NaNs
    flat_res = dual_witness_ray_crests_native(np.full((8, 64), 25.0, np.float32))
    assert flat_res is not None and np.all(flat_res[0] == 0) and all(np.isfinite(x).all() for x in flat_res)

    # Statistical FP product bound across 400 rays with independent false dips in CT (p_ct ~ 0.30) & SP (p_sp ~ 0.30)
    rng = np.random.default_rng(202606)
    n_stat, k_stat = 400, 120
    s_ax = np.arange(k_stat, dtype=np.float64)[None, :]
    ct_fp = np.full((n_stat, k_stat), 20.0, dtype=np.float64)
    sp_fp = np.zeros((n_stat, k_stat), dtype=np.float64)
    # 5 clean sheets at 15, 35, 55, 75, 95, EXCEPT gap (35->55) is a SOLID touching region (no real gap!)
    for pk in (15.0, 35.0, 55.0, 75.0, 95.0):
        bump = np.exp(-0.5 * ((s_ax - pk) / 2.2) ** 2)
        ct_fp += 150.0 * bump
        sp_fp += 0.90 * bump
    # Fill valley between 35 and 55 solid in both CT and SP, with weak local dip so crests stay separate
    ct_fp[:, 35:56] = np.maximum(ct_fp[:, 35:56], 155.0)
    sp_fp[:, 35:56] = np.maximum(sp_fp[:, 35:56], 0.82)
    # Inject independent random false troughs at s=45 with p_ct = 0.30 and p_sp = 0.30
    ct_drop = rng.random(n_stat) < 0.30
    sp_drop = rng.random(n_stat) < 0.30
    trough_shape = np.exp(-0.5 * ((s_ax[0] - 45.0) / 2.0) ** 2)
    ct_fp[ct_drop] -= 130.0 * trough_shape[None, :]
    sp_fp[sp_drop] -= 0.78 * trough_shape[None, :]
    sp_fp = np.clip(sp_fp, 0.0, 1.0)
    # Pass explicit non-zero radial_pos
    r_pos = (120.0 + 4.0 * s_ax).repeat(n_stat, axis=0).astype(np.float32)

    res_ct_only = dual_witness_ray_crests_native(ct_fp.astype(np.float32), sp_rays=None, radial_pos=r_pos, n_belts=4)
    res_dual = dual_witness_ray_crests_native(ct_fp.astype(np.float32), sp_rays=sp_fp.astype(np.float32), radial_pos=r_pos, n_belts=4)
    assert res_ct_only is not None and res_dual is not None
    # Count false-positive certifications (>= 0.5) on the touching gap between s=35 and s=55
    fp_ct = float(np.mean(ct_drop))
    fp_sp = float(np.mean(sp_drop))
    fp_dual_emp = float(np.mean([
        1.0 if any(
            (30.0 <= res_dual[1][r, c] <= 40.0) and (50.0 <= res_dual[1][r, c + 1] <= 60.0) and (res_dual[4][r, c] >= 0.5)
            for c in range(max(0, int(res_dual[0][r]) - 1))
        ) else 0.0
        for r in range(n_stat)
    ]))
    assert fp_dual_emp <= fp_ct * fp_sp + 0.04, f"Dual-witness FP {fp_dual_emp:.3f} exceeded product {fp_ct*fp_sp:.3f}"
    assert fp_dual_emp < 0.5 * min(fp_ct, fp_sp), f"Dual-witness did not sharply cut FP: {fp_dual_emp:.3f} vs {min(fp_ct, fp_sp):.3f}"

    # --- K15 edge cases ---
    # Variable per-vertex min_gap (including 0.0 touching zone & tight 1.5 vox pinch), unnormalized normals, non-zero origin, allow_tangent_relax=False
    vol_s = np.full((24, 32, 32), 20.0, np.float32)
    vol_s[:, :, 14:19] = 180.0
    hi, wi = 16, 16
    gi, gj = np.meshgrid(
        np.linspace(104.0, 118.0, hi, dtype=np.float32),
        np.linspace(204.0, 224.0, wi, dtype=np.float32),
        indexing="ij",
    )
    pts_off = np.stack([np.full_like(gi, 314.0), gj, gi], axis=-1)
    # Intentionally pass unnormalized normals (length 2.5!) and non-zero origin (300, 200, 100)
    nrm_unnorm = np.zeros_like(pts_off)
    nrm_unnorm[..., 0] = 2.5
    nrm_unnorm[0, 0, :] = 0.0  # degenerate zero normal on corner
    mg_var = np.full((hi, wi), 10.0, np.float32)
    mg_var[:6, :] = 1.5     # tight pinch
    mg_var[12:, :] = 0.0    # zero-gap touching zone -> MUST stay 0.0 displacement!

    res_var = bounded_recto_snap_native(
        pts_off, vol_s, normals_xyz=nrm_unnorm, min_gap_vox=mg_var,
        origin_xyz=(300.0, 200.0, 100.0), corridor_frac=0.45, delta_max_vox=6.0,
        allow_tangent_relax=False,
    )
    assert res_var is not None
    q_var, d_var, info_var = res_var
    assert info_var["flips_after"] == 0
    assert info_var["max_corridor_ratio"] <= 0.45 + 1e-6
    disp_var = np.linalg.norm(q_var.astype(np.float64) - pts_off.astype(np.float64), axis=-1)
    assert np.all(disp_var[12:, :] == 0.0), "Zero-gap zone must have exact 0.0 shift"
    assert float(np.max(disp_var[:6, :])) <= 0.45 * 1.5 + 1e-6, "Tight pinch exceeded 0.45 * 1.5"
    # Verify pure normal shift when allow_tangent_relax=False (y and z coords unchanged where normal is +x)
    assert float(np.max(np.abs(q_var[1:, :, 1:] - pts_off[1:, :, 1:]))) <= 1e-5


# ---------------------------------------------------------------------------
# 7. K12 Banded Ishikawa exactness & large-scroll stress (N>=20k/L>=80, N=40k/L=120)
# ---------------------------------------------------------------------------


def test_k12_banded_ishikawa_exact_bruteforce_parity() -> None:
    """Verify per-node restricted label bands [label_lo, label_hi] match exact brute-force optimum."""
    rng = np.random.default_rng(202612)
    for directed in (False, True):
        for trial in range(10):
            n_nodes, n_labels = 6, 7
            unary = rng.uniform(0.0, 6.0, size=(n_nodes, n_labels)).astype(np.float32)
            term_s = rng.uniform(0.0, 2.0, size=(n_nodes,)).astype(np.float32) if (trial % 2 == 0) else None
            term_t = rng.uniform(0.0, 2.0, size=(n_nodes,)).astype(np.float32) if (trial % 3 == 0) else None
            lo = rng.integers(0, n_labels - 1, size=n_nodes, dtype=np.int32)
            hi = np.minimum(n_labels - 1, lo + rng.integers(0, 4, size=n_nodes, dtype=np.int32)).astype(np.int32)
            # Ensure at least one pinned single-label node (lo == hi) in half the trials
            if trial % 2 == 0:
                hi[0] = lo[0]

            rows_list: list[list[tuple[int, float, int]]] = [[] for _ in range(n_nodes)]
            for u in range(n_nodes):
                for v in range(n_nodes):
                    if u == v or (not directed and v < u):
                        continue
                    if rng.random() < 0.50:
                        rows_list[u].append((v, float(rng.uniform(0.3, 3.5)), int(rng.integers(-2, 3))))
            row_ptr = np.zeros(n_nodes + 1, dtype=np.int32)
            ci_l, ew_l, eo_l = [], [], []
            for u in range(n_nodes):
                for v, w, off in rows_list[u]:
                    ci_l.append(v)
                    ew_l.append(w)
                    eo_l.append(off)
                row_ptr[u + 1] = len(ci_l)
            ci = np.asarray(ci_l, dtype=np.int32)
            ew = np.asarray(ew_l, dtype=np.float32)
            eo = np.asarray(eo_l, dtype=np.int32)

            # Brute-force over restricted Cartesian product prod_i [lo[i], hi[i]]
            best_e = float("inf")
            best_lbl: np.ndarray | None = None
            ranges = [range(int(lo[i]), int(hi[i]) + 1) for i in range(n_nodes)]
            import itertools
            for tup in itertools.product(*ranges):
                cand = np.asarray(tup, dtype=np.int32)
                e = _eval_mrf_energy_py(cand, row_ptr, ci, ew, eo, unary, term_s, term_t, n_labels, directed)
                if e < best_e - 1e-9 or (abs(e - best_e) <= 1e-9 and best_lbl is not None and int(cand.sum()) < int(best_lbl.sum())):
                    best_e = e
                    best_lbl = cand.copy()
            assert best_lbl is not None

            res = mincut_winding_graph_native(
                n_nodes, n_labels, row_ptr, ci, ew,
                edge_offset=eo, unary_cost=unary, terminal_s=term_s, terminal_t=term_t,
                label_lo=lo, label_hi=hi, directed=directed,
            )
            assert res is not None
            c_lbl, _, c_e = res
            assert np.all(c_lbl >= lo) and np.all(c_lbl <= hi), f"Labels escaped band: {c_lbl} vs [{lo}, {hi}]"
            assert abs(c_e - best_e) <= 1e-3, f"Banded K12 suboptimal (dir={directed}, t={trial}): {c_e} vs {best_e}"


def test_k12_large_scroll_stress_runtime_and_1v4_determinism(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Realistic large-scroll K12 stress: N=20k/L=80 (5x MC < 3s, 0.0 1v4 drift) and N=40k/L=120 (< 2s)."""
    rng = np.random.default_rng(202607)

    def _build_3d_cyclic_scroll_graph(nz: int, nang: int, nc: int, n_labels: int):
        n_nodes = nz * nang * nc
        a_a = np.tile(np.repeat(np.arange(nang, dtype=np.int32), nc), nz)
        c_a = np.tile(np.arange(nc, dtype=np.int32), nz * nang)
        idx = np.arange(n_nodes, dtype=np.int32).reshape(nz, nang, nc)
        u1, v1 = idx[:, :, :-1].ravel(), idx[:, :, 1:].ravel()
        u2, v2 = idx.ravel(), np.roll(idx, -1, axis=1).ravel()
        u3, v3 = idx[:-1, :, :].ravel(), idx[1:, :, :].ravel()
        eu = np.concatenate([u1, u2, u3])
        ev = np.concatenate([v1, v2, v3])
        ew = np.concatenate([
            np.full(u1.size, 3.5, dtype=np.float32),
            np.full(u2.size, 2.0, dtype=np.float32),
            np.full(u3.size, 2.5, dtype=np.float32),
        ])
        eo = np.concatenate([
            np.ones(u1.size, dtype=np.int32),
            np.where(a_a == nang - 1, 1, 0).astype(np.int32),
            np.zeros(u3.size, dtype=np.int32),
        ])
        ord_e = np.argsort(eu, kind="mergesort")
        eu, ev, ew, eo = eu[ord_e], ev[ord_e], ew[ord_e], eo[ord_e]
        rp = np.concatenate(([0], np.cumsum(np.bincount(eu, minlength=n_nodes)))).astype(np.int32)
        w_prior = np.clip(c_a.astype(np.float32) * (n_labels / float(nc + 2)) + rng.normal(0.0, 1.0, n_nodes), 0, n_labels - 1)
        diff = np.abs(np.arange(n_labels, dtype=np.float32)[None, :] - w_prior[:, None])
        uc = (1.5 * np.where(diff <= 1.0, 0.5 * diff * diff, diff - 0.5)).astype(np.float32)
        return n_nodes, rp, ev, ew, eo, uc

    # 1. N = 20,000, L = 80, cyclic offsets, 5x MC recounts: runtime < 3.0 s & 0.0 1v4 drift
    n20, rp20, ci20, ew20, eo20, uc20 = _build_3d_cyclic_scroll_graph(10, 80, 25, 80)
    assert n20 == 20_000
    monkeypatch.setenv("RECTO_SNAP_THREADS", "1")
    t0 = time.perf_counter()
    out_t1 = mincut_winding_graph_native(
        n20, 80, rp20, ci20, ew20,
        edge_offset=eo20, unary_cost=uc20, band_radius=6, n_recounts=5, perturb_sigma=0.15, seed=2026,
    )
    dt_t1 = time.perf_counter() - t0
    monkeypatch.setenv("RECTO_SNAP_THREADS", "4")
    t0 = time.perf_counter()
    out_t4 = mincut_winding_graph_native(
        n20, 80, rp20, ci20, ew20,
        edge_offset=eo20, unary_cost=uc20, band_radius=6, n_recounts=5, perturb_sigma=0.15, seed=2026,
    )
    dt_t4 = time.perf_counter() - t0
    assert out_t1 is not None and out_t4 is not None
    assert dt_t4 < 3.0, f"K12 N=20k/L=80/5MC too slow: {dt_t4:.3f}s (1-thread={dt_t1:.3f}s)"
    assert np.array_equal(out_t1[0], out_t4[0]), "Expected 0 label drift 1v4 on N=20k/L=80"
    assert float(np.max(np.abs(out_t1[1] - out_t4[1]))) == 0.0, "Expected 0.0 1v4 confidence drift on N=20k/L=80"
    assert out_t1[2] == out_t4[2], "Expected 0.0 1v4 energy drift on N=20k/L=80"
    assert float(np.min(out_t4[1])) >= 0.0 and float(np.max(out_t4[1])) <= 1.0

    # 2. N = 40,000, L = 120, explicit label_lo/label_hi (band radius 6), 5x MC recounts: runtime < 2.0 s
    n40, rp40, ci40, ew40, eo40, uc40 = _build_3d_cyclic_scroll_graph(16, 100, 25, 120)
    assert n40 == 40_000
    centers = np.argmin(uc40, axis=1).astype(np.int32)
    lo40 = np.clip(centers - 6, 0, 119).astype(np.int32)
    hi40 = np.clip(centers + 6, 0, 119).astype(np.int32)
    t0 = time.perf_counter()
    res40 = mincut_winding_graph_native(
        n40, 120, rp40, ci40, ew40,
        edge_offset=eo40, unary_cost=uc40, label_lo=lo40, label_hi=hi40,
        n_recounts=5, perturb_sigma=0.15, seed=2026,
    )
    dt40 = time.perf_counter() - t0
    assert res40 is not None
    assert dt40 < 2.0, f"K12 N=40k/L=120/5MC exceeded 2.0s budget: {dt40:.3f}s"
    assert np.all(res40[0] >= lo40) and np.all(res40[0] <= hi40)


