"""Regression test demonstrating the all-or-nothing rollback bug in villa/lasagna/offset_ct_snap.py
and verifying that the local per-vertex rollback patch resolves it without any edge regressions.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

TRACK_ROOT = Path(__file__).resolve().parents[1]
VC_ROOT = TRACK_ROOT.parents[1]
VILLA_LASAGNA = VC_ROOT.parent / ".vesuvius-cache" / "villa" / "lasagna"

if str(VILLA_LASAGNA) not in sys.path:
    sys.path.insert(0, str(VILLA_LASAGNA))

import offset_ct_snap as ocs  # noqa: E402


def _per_vertex_rollback(Q_work: np.ndarray, Q_next: np.ndarray, d_work: np.ndarray, d_next: np.ndarray, valid: np.ndarray, threshold: float = 8.0):
    """Exact per-vertex rollback algorithm from 0001-regularize-within-paper-per-vertex-rollback.patch."""
    Qn = Q_next.copy()
    dn = d_next.copy()
    while True:
        bad_v = np.zeros(valid.shape, dtype=bool)
        for Q_b, Q_a in (
            (Q_work, Qn),
            (Q_work.astype(np.float32).astype(np.float64), Qn.astype(np.float32).astype(np.float64)),
        ):
            for axis in (0, 1):
                a, b = [slice(None)] * 2, [slice(None)] * 2
                a[axis], b[axis] = slice(0, -1), slice(1, None)
                a, b = tuple(a), tuple(b)
                old_v = valid[a] & valid[b]
                before_l = np.linalg.norm(Q_b[b] - Q_b[a], axis=-1)
                after_l = np.linalg.norm(Q_a[b] - Q_a[a], axis=-1)
                bad_e = old_v & (after_l > threshold + 1e-6) & ((before_l <= threshold) | (after_l > before_l + 1e-6))
                if bad_e.any():
                    bad_v[a] |= bad_e
                    bad_v[b] |= bad_e
        revert = bad_v & (Qn != Q_work).any(axis=-1)
        if not revert.any():
            break
        Qn[revert] = Q_work[revert]
        dn[revert] = d_work[revert]
    return Qn, dn


def test_per_vertex_rollback_commits_safe_repairs_when_one_edge_conflicts() -> None:
    """Reproduce the exact all-or-nothing abort failure mode and verify per-vertex rollback fixes it."""
    h, w = 12, 12
    gy, gx = np.meshgrid(np.arange(h, dtype=np.float64) * 4.0, np.arange(w, dtype=np.float64) * 4.0, indexing="ij")
    Q_work = np.stack([gx, gy, np.full_like(gx, 30.0)], axis=-1)
    # Plant TWO separate defects far apart:
    # (1) Safe repairable spike at (3, 3): +9 vox (edge=sqrt(16+81)=9.85 > 8) -> proposed +2 vox (edge=4.47 <= 8)
    Q_work[3, 3, 2] += 9.0
    # (2) Conflicting move at (9, 9): +6.5 vox (edge=sqrt(16+42.25)=7.63 <= 8) -> proposed +7.5 vox (edge=8.50 > 8)
    Q_work[9, 9, 2] += 6.5

    Q_cand = Q_work.copy()
    Q_cand[3, 3, 2] = 32.0   # safe repair!
    Q_cand[9, 9, 2] = 37.5   # single bad move creating 4 NEW > 8-vox edges!
    valid = np.ones((h, w), dtype=bool)
    d_work = Q_work[..., 2] - 30.0
    d_cand = Q_cand[..., 2] - 30.0

    # Upstream villa behavior: _new_or_worse_long_edge returns True -> aborts EVERYTHING (including (3, 3)!)
    assert ocs._new_or_worse_long_edge(Q_work, valid, Q_cand, valid, 8.0) is True
    edges_before = ocs._count_steps(Q_work, valid, 8.0)
    assert edges_before == 4  # the 4 edges incident to (3, 3)

    # Patched per-vertex rollback: reverts ONLY (9, 9) and commits the safe repair at (3, 3)!
    Q_fixed, _ = _per_vertex_rollback(Q_work, Q_cand, d_work, d_cand, valid, threshold=8.0)
    assert ocs._new_or_worse_long_edge(Q_work, valid, Q_fixed, valid, 8.0) is False
    edges_after = ocs._count_steps(Q_fixed, valid, 8.0)
    assert edges_after == 0, f"Expected all 4 long edges repaired, got {edges_after}"
    assert Q_fixed[3, 3, 2] == 32.0
    assert Q_fixed[9, 9, 2] == Q_work[9, 9, 2]
