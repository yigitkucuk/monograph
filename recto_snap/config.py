"""Scale-invariant physical-unit configuration for recto_snap."""

from __future__ import annotations

import math
from dataclasses import dataclass


@dataclass(frozen=True)
class SnapConfig:
    """Physical-scale (micrometer) and solver parameters for recto_snap.

    All geometric distances are specified in micrometers (um) or dimensionless
    ratios so the exact same defaults transfer cleanly from 2.4 um high-res
    sub-scans (PHerc0139, PHercParis4, PHerc1667) to 7.9-9.4 um whole-scroll
    scans (PHerc0172, PHerc0800, PHerc1447, PHerc0211).
    """

    # Physical voxel spacing of the target CT volume (um / voxel).
    voxel_um: float = 2.4

    # Half-length of normal-ray CT search window (um).
    # 144 um = 60 voxels at 2.4 um (matches villa reach_vox=60) and ~16.7 voxels at 8.64 um.
    reach_um: float = 144.0

    # Target normal-ray sampling step (um). Clamped in voxel units to [0.5, 1.0].
    ray_step_um: float = 2.4

    # Gaussian smoothing sigma along normal profiles (um) to suppress CT speckle.
    profile_smooth_um: float = 2.4

    # Normal-field smoothing sigma in grid cells.
    normal_smooth_cells: float = 3.0

    # Dimensionless Lipschitz slope bound |d_u - d_v| / h_step for Stage 1 & 2.
    # Allows genuine papyrus undulations (~45 deg) while blocking sheet-switch cliffs.
    max_slope: float = 0.95

    # Hard physical 3D edge-length ceiling as a multiple of nominal dense grid step.
    # For dense_step = 4 vox at 2.4 um, 2.0 * 4 = 8.0 vox (matches villa EDGE_LIMIT).
    max_edge_factor: float = 2.0

    # Minimum Weingarten tangent-Jacobian factor 1 + d*kappa >= focal_gamma > 0
    # preventing parallel-surface focal-caustic triangle flips (Marrow `focal_caustic_non_folding`).
    focal_gamma: float = 0.25

    # Minimum inter-layer normal separation (um) for offset / multi-layer non-crossing.
    min_layer_separation_um: float = 24.0

    # Energy weights (dimensionless, operating on Otsu-normalized CT profiles):
    # U(i, j, k) = -w_ct * I_norm - w_ridge * ridge_pos - w_surf_pred * P_surf
    #              + w_air * air_pen + w_prior * huber(t)
    w_ct: float = 1.4
    w_ridge: float = 0.9
    w_air: float = 3.5
    w_prior: float = 0.28
    prior_huber_um: float = 24.0
    # Optional neural surface-prediction guidance weight (0.0 preserves pure-CT default).
    w_surf_pred: float = 0.0

    # Pairwise smoothness weights in Stage 1 2D DP (per voxel offset):
    lambda_l1: float = 0.04
    lambda_l2: float = 0.008

    # Stage 1 iterative 2D Red-Black Viterbi sweeps.
    dp_iters: int = 3
    dp_damping: float = 0.5

    # Stage 2 sub-voxel parabolic ridge refinement + Fejer-monotone alternating projection.
    subvoxel_refine: bool = True
    proj_max_iters: int = 80
    proj_tol_vox: float = 1e-4

    # Optional fixed CT threshold override; None uses Otsu on non-zero sampled profiles.
    paper_threshold: float | None = None

    def validate(self) -> None:
        if not (math.isfinite(self.voxel_um) and self.voxel_um > 0.0):
            raise ValueError(f"voxel_um must be positive finite, got {self.voxel_um}")
        if not (math.isfinite(self.reach_um) and self.reach_um > 0.0):
            raise ValueError(f"reach_um must be positive finite, got {self.reach_um}")
        if not (math.isfinite(self.max_slope) and self.max_slope > 0.0):
            raise ValueError(f"max_slope must be positive finite, got {self.max_slope}")
        if not (math.isfinite(self.max_edge_factor) and self.max_edge_factor > 1.0):
            raise ValueError(f"max_edge_factor must be > 1.0, got {self.max_edge_factor}")
        if self.dp_iters < 1:
            raise ValueError(f"dp_iters must be >= 1, got {self.dp_iters}")
        if self.proj_max_iters < 1:
            raise ValueError(f"proj_max_iters must be >= 1, got {self.proj_max_iters}")
        if not (math.isfinite(self.w_surf_pred) and self.w_surf_pred >= 0.0):
            raise ValueError(f"w_surf_pred must be non-negative finite, got {self.w_surf_pred}")

    @property
    def reach_vox(self) -> float:
        return self.reach_um / self.voxel_um

    @property
    def dt_vox(self) -> float:
        """Exact ray sample step in voxels, bounded to [0.5, 1.0] for sub-voxel fidelity."""
        raw = self.ray_step_um / self.voxel_um
        return float(min(1.0, max(0.5, raw)))

    @property
    def profile_smooth_samples(self) -> float:
        """Gaussian smoothing sigma in units of ray samples."""
        sigma_vox = max(0.6, self.profile_smooth_um / self.voxel_um)
        return sigma_vox / self.dt_vox

    @property
    def prior_huber_vox(self) -> float:
        return self.prior_huber_um / self.voxel_um

    @property
    def min_layer_separation_vox(self) -> float:
        return self.min_layer_separation_um / self.voxel_um

    def discrete_lipschitz_steps(self, step_vox: float) -> int:
        """Exact integer discrete transition radius dk_max = floor(L / dt_vox).

        Guaranteed by Marrow claim `scale_invariant_um_discretization` to satisfy
        dk_max * dt_vox * voxel_um <= L_um.
        """
        l_vox = self.max_slope * max(step_vox, 1e-6)
        return max(1, int(math.floor(l_vox / self.dt_vox)))
