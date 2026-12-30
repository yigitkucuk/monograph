"""Build & ctypes loader for the zero-dependency C99 accelerated recto_snap core."""

from __future__ import annotations

import ctypes
import os
import platform
import shutil
import subprocess
from pathlib import Path
from typing import Any

import numpy as np

_HERE = Path(__file__).resolve().parent
_SRC_PATH = _HERE / "_native_core.c"


def shared_lib_name() -> str:
    sys_name = platform.system().lower()
    if sys_name == "windows":
        return "_native_core.dll"
    return "_native_core.so"


def shared_lib_path() -> Path:
    return _HERE / shared_lib_name()


def find_c_compiler() -> str | None:
    for cand in (os.environ.get("CC"), "/usr/bin/clang", "clang", "gcc", "cc"):
        if not cand:
            continue
        resolved = shutil.which(cand)
        if resolved:
            return resolved
    return None


def build_native_core(*, force: bool = False, cc: str | None = None, verbose: bool = False) -> Path:
    """Compile `_native_core.c` into `_native_core.so` using a standard C99 compiler."""
    out_path = shared_lib_path()
    if not _SRC_PATH.exists():
        raise FileNotFoundError(f"C99 source not found: {_SRC_PATH}")
    if (
        not force
        and out_path.exists()
        and out_path.stat().st_mtime >= _SRC_PATH.stat().st_mtime
    ):
        return out_path

    compiler = cc or find_c_compiler()
    if compiler is None:
        raise RuntimeError("No C99 compiler found (tried $CC, /usr/bin/clang, clang, gcc, cc).")

    tmp_out = out_path.with_name(out_path.name + f".tmp.{os.getpid()}")
    cmd = [
        compiler,
        "-std=c99",
        "-O3",
        "-fno-math-errno",
        "-pthread",
        "-shared",
        "-fPIC",
        "-Wall",
        "-Wextra",
        "-Werror",
        "-o",
        str(tmp_out),
        str(_SRC_PATH),
        "-lm",
    ]
    if verbose:
        print("Building native core:", " ".join(cmd), flush=True)
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0:
        if tmp_out.exists():
            tmp_out.unlink()
        raise RuntimeError(f"Failed compiling {_SRC_PATH}:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}")
    os.replace(tmp_out, out_path)
    return out_path


_LIB_CACHE: ctypes.CDLL | None = None
_LIB_TRIED: bool = False


def _configure_signatures(lib: ctypes.CDLL) -> ctypes.CDLL:
    c_f32_p = ctypes.POINTER(ctypes.c_float)
    c_f64_p = ctypes.POINTER(ctypes.c_double)
    c_u8_p = ctypes.POINTER(ctypes.c_uint8)
    c_i32_p = ctypes.POINTER(ctypes.c_int32)
    c_i64_p = ctypes.POINTER(ctypes.c_int64)
    c_int_p = ctypes.POINTER(ctypes.c_int)

    lib.solve_2d_lipschitz_dp_c.argtypes = [
        c_f32_p,  # u_sub
        c_u8_p,   # v_sub
        ctypes.c_int,  # hs
        ctypes.c_int,  # ws
        ctypes.c_int,  # K
        ctypes.c_int,  # dk
        ctypes.c_float,  # dt_vox
        ctypes.c_float,  # lambda_l1
        ctypes.c_float,  # lambda_l2
        ctypes.c_float,  # hard_pen
        c_f32_p,  # pair_cost
        ctypes.c_int,  # n_iters
        c_i64_p,  # k_sub_out
        c_f32_p,  # belief_out
    ]
    lib.solve_2d_lipschitz_dp_c.restype = ctypes.c_int

    lib.project_lipschitz_box_polytope_c.argtypes = [
        c_f64_p,  # d
        c_u8_p,   # valid
        c_f64_p,  # lip_h
        c_f64_p,  # lip_v
        c_f64_p,  # lo_eff
        c_f64_p,  # hi_eff
        ctypes.c_int,  # H
        ctypes.c_int,  # W
        ctypes.c_int,  # max_iters
        ctypes.c_double,  # tol
        ctypes.c_int,  # prioritize_lipschitz_final
        c_int_p,  # iters_used_out
        c_f64_p,  # max_viol_out
    ]
    lib.project_lipschitz_box_polytope_c.restype = ctypes.c_int

    if hasattr(lib, "bandpass_autocorr_pitch_f32"):
        lib.bandpass_autocorr_pitch_f32.argtypes = [
            c_f32_p,  # signals
            c_u8_p,   # in_bounds
            ctypes.c_int,  # N
            ctypes.c_int,  # K
            ctypes.c_int,  # lag_min
            ctypes.c_int,  # lag_max
            ctypes.c_float,  # w_h2
            ctypes.c_float,  # w_h3
            ctypes.c_float,  # w_sub
            c_f32_p,  # cost_out
            c_i32_p,  # best_lag_out
        ]
        lib.bandpass_autocorr_pitch_f32.restype = ctypes.c_int

    if hasattr(lib, "ordered_multilayer_viterbi_f32"):
        lib.ordered_multilayer_viterbi_f32.argtypes = [
            c_f32_p,  # u_ray
            c_f32_p,  # u_layer
            c_f32_p,  # run_start_pref (NULL if unused)
            c_f32_p,  # run_end_pref (NULL if unused)
            c_f32_p,  # air_prefix (NULL if unused)
            c_u8_p,   # valid
            c_f32_p,  # pitch_samples
            c_i32_p,  # s_min_samples
            c_i32_p,  # s_max_samples
            ctypes.c_int,  # N
            ctypes.c_int,  # M
            ctypes.c_int,  # K
            ctypes.c_float,  # w_pitch
            ctypes.c_float,  # huber_samples
            ctypes.c_float,  # w_skip
            ctypes.c_float,  # w_no_air
            ctypes.c_float,  # min_air_samples
            ctypes.c_float,  # no_air_pitch_frac
            c_i64_p,  # best_k_out
            c_f32_p,  # min_energy_out
        ]
        lib.ordered_multilayer_viterbi_f32.restype = ctypes.c_int

    if hasattr(lib, "hessian_sheetness_3d_f32"):
        lib.hessian_sheetness_3d_f32.argtypes = [
            c_f32_p,  # hxx
            c_f32_p,  # hxy
            c_f32_p,  # hxz
            c_f32_p,  # hyy
            c_f32_p,  # hyz
            c_f32_p,  # hzz
            ctypes.c_int64,  # N
            ctypes.c_float,  # eps
            c_f32_p,  # sheetness_out
        ]
        lib.hessian_sheetness_3d_f32.restype = ctypes.c_int

    if hasattr(lib, "anisotropic_winding_pde_sor_f32"):
        lib.anisotropic_winding_pde_sor_f32.argtypes = [
            c_f32_p,  # normals_xyz
            c_f32_p,  # nu
            c_f32_p,  # anchor_w (NULL if unused)
            c_f32_p,  # anchor_val (NULL if unused)
            ctypes.c_int,  # Z
            ctypes.c_int,  # Y
            ctypes.c_int,  # X
            ctypes.c_float,  # w_par
            ctypes.c_float,  # w_perp
            ctypes.c_float,  # w_iso
            ctypes.c_float,  # omega
            ctypes.c_int,  # max_iters
            ctypes.c_float,  # tol
            ctypes.c_int,  # check_every
            c_f32_p,  # W_inout
            c_int_p,  # iters_out
            c_f32_p,  # rel_res_out
        ]
        lib.anisotropic_winding_pde_sor_f32.restype = ctypes.c_int

    if hasattr(lib, "anisotropic_winding_pde_mg_f32"):
        lib.anisotropic_winding_pde_mg_f32.argtypes = [
            c_f32_p,  # normals_xyz
            c_f32_p,  # nu
            c_f32_p,  # anchor_w (NULL if unused)
            c_f32_p,  # anchor_val (NULL if unused)
            ctypes.c_int,  # Z
            ctypes.c_int,  # Y
            ctypes.c_int,  # X
            ctypes.c_float,  # w_par
            ctypes.c_float,  # w_perp
            ctypes.c_float,  # w_iso
            ctypes.c_float,  # omega
            ctypes.c_int,  # max_iters
            ctypes.c_float,  # tol
            ctypes.c_int,  # n_levels
            ctypes.c_int,  # nu_smooth
            c_f32_p,  # W_inout
            c_int_p,  # iters_out
            c_f32_p,  # rel_res_out
        ]
        lib.anisotropic_winding_pde_mg_f32.restype = ctypes.c_int

    if hasattr(lib, "phase_anchored_ray_viterbi_f32"):
        lib.phase_anchored_ray_viterbi_f32.argtypes = [
            c_f32_p,  # u_ray
            c_f32_p,  # u_layer
            c_f32_p,  # w_ray
            c_f32_p,  # run_start_pref (NULL if unused)
            c_f32_p,  # run_end_pref (NULL if unused)
            c_f32_p,  # air_prefix (NULL if unused)
            c_u8_p,   # valid
            c_i32_p,  # s_min_samples
            c_i32_p,  # s_max_samples
            ctypes.c_int,  # N
            ctypes.c_int,  # M
            ctypes.c_int,  # K
            ctypes.c_float,  # lambda_dw
            ctypes.c_float,  # dw_huber
            ctypes.c_float,  # w_skip
            ctypes.c_float,  # w_same
            ctypes.c_float,  # min_air_samples
            ctypes.c_float,  # same_dw_thresh
            c_i64_p,  # best_k_out
            c_f32_p,  # min_energy_out
        ]
        lib.phase_anchored_ray_viterbi_f32.restype = ctypes.c_int

    if hasattr(lib, "run_level_sp_consensus_f32"):
        lib.run_level_sp_consensus_f32.argtypes = [
            c_f32_p,  # m_ct_pde
            c_f32_p,  # m_sp_pde
            c_f32_p,  # nu_ct_pde
            c_f32_p,  # nu_sp_pde
            c_f32_p,  # p_tan_pde (NULL if unused)
            c_f32_p,  # normals_xyz
            ctypes.c_int,  # Z
            ctypes.c_int,  # Y
            ctypes.c_int,  # X
            c_u8_p,   # fine_ct_u8 (NULL if unused)
            c_u8_p,   # fine_sp_u8 (NULL if unused)
            ctypes.c_int,  # Fz
            ctypes.c_int,  # Fy
            ctypes.c_int,  # Fx
            ctypes.c_float,  # fine_scale
            ctypes.c_float,  # nu_ct_fine_scale
            ctypes.c_float,  # nu_sp_fine_scale
            ctypes.c_float,  # thr_ct
            ctypes.c_float,  # ds_grid
            ctypes.c_int,  # max_half_steps
            c_f32_p,  # g_sp_out
            c_i64_p,  # n_split_vox_out
            c_i64_p,  # n_drop_vox_out
            c_i64_p,  # n_pap_vox_out
        ]
        lib.run_level_sp_consensus_f32.restype = ctypes.c_int

    if hasattr(lib, "gaussian_filter_3d_f32"):
        lib.gaussian_filter_3d_f32.argtypes = [
            c_f32_p,  # in
            ctypes.c_int,  # Z
            ctypes.c_int,  # Y
            ctypes.c_int,  # X
            ctypes.c_float,  # sigma
            ctypes.c_float,  # truncate
            c_f32_p,  # out
        ]
        lib.gaussian_filter_3d_f32.restype = ctypes.c_int

    if hasattr(lib, "box_downsample_3d_u8_f32"):
        lib.box_downsample_3d_u8_f32.argtypes = [
            c_u8_p,   # vol_u8
            ctypes.c_int,  # Z
            ctypes.c_int,  # Y
            ctypes.c_int,  # X
            ctypes.c_int,  # stride
            ctypes.c_float,  # scale_div
            c_f32_p,  # lut_256 (NULL if unused)
            c_f32_p,  # out_f32
        ]
        lib.box_downsample_3d_u8_f32.restype = ctypes.c_int

    if hasattr(lib, "structure_tensor_3d_f32"):
        lib.structure_tensor_3d_f32.argtypes = [
            c_f32_p,  # vol_zyx
            ctypes.c_int,  # Z
            ctypes.c_int,  # Y
            ctypes.c_int,  # X
            ctypes.c_float,  # sigma
            ctypes.c_float,  # rho
            ctypes.c_float,  # truncate
            c_f32_p,  # normals_xyz_out
            c_f32_p,  # coherence_out
            c_f32_p,  # planarity_out
            c_f32_p,  # trace_out
            c_f32_p,  # sheetness_out (NULL if unused)
            ctypes.c_float,  # hessian_sigma
            ctypes.c_float,  # sheetness_eps
        ]
        lib.structure_tensor_3d_f32.restype = ctypes.c_int

    if hasattr(lib, "mst_orient_normals_3d_f32"):
        c_i8_p = ctypes.POINTER(ctypes.c_int8)
        lib.mst_orient_normals_3d_f32.argtypes = [
            c_f32_p,  # normals_xyz
            c_f32_p,  # confidence (NULL if uniform)
            c_u8_p,   # mask (NULL if all voxels)
            c_f32_p,  # ref_dir_xyz (NULL if root keeps +1)
            ctypes.c_int,  # Z
            ctypes.c_int,  # Y
            ctypes.c_int,  # X
            c_f32_p,  # normals_out_xyz
            c_i8_p,   # signs_out (NULL if unused)
            c_i64_p,  # edges_flipped_out (NULL if unused)
            c_i64_p,  # n_components_out (NULL if unused)
        ]
        lib.mst_orient_normals_3d_f32.restype = ctypes.c_int

    if hasattr(lib, "gate_fine_ct_sp_u8"):
        lib.gate_fine_ct_sp_u8.argtypes = [
            c_u8_p,   # ct_u8
            c_u8_p,   # sp_u8 (NULL if unused)
            ctypes.c_int64,  # N
            c_u8_p,   # lut_occ_u8
            c_f32_p,  # lut_gate_f32 (NULL if unused)
            ctypes.c_int,    # do_gate
            ctypes.c_int,    # g_lo_i
            ctypes.c_int,    # pap_i
            c_u8_p,   # fine_ct_out
            c_u8_p,   # fine_sp_out (NULL if unused)
            c_i64_p,  # pos_cnt_out
            c_i64_p,  # air_cnt_out
            c_i64_p,  # air_sup_cnt_out
            c_f64_p,  # pap_raw_sum_out
            c_f64_p,  # pap_clean_sum_out
        ]
        lib.gate_fine_ct_sp_u8.restype = ctypes.c_int

    if hasattr(lib, "mincut_winding_graph_i32"):
        lib.mincut_winding_graph_i32.argtypes = [
            ctypes.c_int,     # n_nodes
            ctypes.c_int,     # n_labels
            c_i32_p,          # row_ptr
            c_i32_p,          # col_idx
            c_f32_p,          # edge_weight
            c_i32_p,          # edge_offset (NULL if unused)
            c_f32_p,          # unary_cost (NULL if unused)
            c_f32_p,          # terminal_s (NULL if unused)
            c_f32_p,          # terminal_t (NULL if unused)
            c_i32_p,          # label_lo (NULL => 0 for all nodes)
            c_i32_p,          # label_hi (NULL => n_labels-1 for all nodes)
            ctypes.c_int,     # directed
            ctypes.c_int,     # n_recounts
            ctypes.c_float,   # perturb_sigma
            ctypes.c_uint64,  # seed
            c_i32_p,          # labels_out
            c_f32_p,          # confidence_out (NULL if unused)
            c_f64_p,          # energy_out (NULL if unused)
        ]
        lib.mincut_winding_graph_i32.restype = ctypes.c_int

    if hasattr(lib, "arap_flatten_mesh_f32"):
        lib.arap_flatten_mesh_f32.argtypes = [
            c_f32_p,          # pts_xyz
            c_u8_p,           # valid (NULL if unused)
            c_f32_p,          # uv_init (NULL if unused)
            ctypes.c_int,     # H
            ctypes.c_int,     # W
            ctypes.c_float,   # tear_edge_max
            ctypes.c_float,   # tear_ratio
            ctypes.c_int,     # max_arap_iters
            ctypes.c_int,     # cg_iters_per_step
            ctypes.c_float,   # tol
            ctypes.c_int,     # pack_components
            ctypes.c_float,   # pack_pad
            c_f32_p,          # uv_out
            c_u8_p,           # valid_out (NULL if unused)
            c_i32_p,          # comp_id_out (NULL if unused)
            c_f32_p,          # stretch_out (NULL if unused)
            c_i32_p,          # n_components_out (NULL if unused)
            c_i32_p,          # n_torn_edges_out (NULL if unused)
            c_f64_p,          # energy_out (NULL if unused)
        ]
        lib.arap_flatten_mesh_f32.restype = ctypes.c_int

    if hasattr(lib, "dual_witness_ray_crests_f32"):
        lib.dual_witness_ray_crests_f32.argtypes = [
            c_f32_p,          # ct_rays
            c_f32_p,          # sp_rays (NULL => CT-only)
            c_u8_p,           # in_bounds (NULL => all valid)
            c_f32_p,          # radial_pos (NULL => s * ds_vox)
            ctypes.c_int,     # n_rays
            ctypes.c_int,     # n_samples
            ctypes.c_int,     # max_crests
            ctypes.c_int,     # n_belts
            ctypes.c_float,   # ds_vox
            ctypes.c_float,   # sigma_smooth
            ctypes.c_int,     # min_sep_samples
            ctypes.c_float,   # crest_thresh
            ctypes.c_float,   # sp_weight
            ctypes.c_float,   # ct_trough_thresh
            ctypes.c_float,   # sp_trough_thresh
            c_i32_p,          # crest_count_out
            c_f32_p,          # crest_pos_out
            c_f32_p,          # crest_mass_out
            c_f32_p,          # along_weight_out
            c_f32_p,          # step_cert_out
            c_f32_p,          # belt_ref_mass_out (NULL if unused)
            c_f32_p,          # belt_air_floor_out (NULL if unused)
        ]
        lib.dual_witness_ray_crests_f32.restype = ctypes.c_int

    if hasattr(lib, "bounded_recto_snap_f32"):
        lib.bounded_recto_snap_f32.argtypes = [
            c_f32_p,          # pts_xyz
            c_f32_p,          # normals_xyz (NULL => auto smooth normals)
            c_u8_p,           # valid (NULL => all valid)
            c_f32_p,          # min_gap_vox (NULL => default_min_gap_vox)
            c_f32_p,          # vol_zyx
            ctypes.c_int,     # H
            ctypes.c_int,     # W
            ctypes.c_int,     # Z
            ctypes.c_int,     # Y
            ctypes.c_int,     # X
            ctypes.c_float,   # origin_x
            ctypes.c_float,   # origin_y
            ctypes.c_float,   # origin_z
            ctypes.c_float,   # default_min_gap_vox
            ctypes.c_float,   # corridor_frac
            ctypes.c_float,   # delta_max_vox
            ctypes.c_int,     # n_samples
            ctypes.c_float,   # w_bilayer
            ctypes.c_float,   # max_slope
            ctypes.c_float,   # smooth_normal_sigma
            ctypes.c_int,     # smooth_iters
            ctypes.c_int,     # allow_tangent_relax
            c_f32_p,          # pts_out_xyz
            c_f32_p,          # delta_out (NULL if unused)
            c_i32_p,          # flips_before_out (NULL if unused)
            c_i32_p,          # flips_after_out (NULL if unused)
            c_f32_p,          # max_corridor_ratio_out (NULL if unused)
        ]
        lib.bounded_recto_snap_f32.restype = ctypes.c_int

    return lib


def load_native_core(*, reload: bool = False) -> ctypes.CDLL | None:
    """Return loaded ctypes CDLL handle if `_native_core.so` is present, else None.

    Set environment variable `RECTO_SNAP_PURE_NUMPY=1` to force the pure-NumPy fallback.
    """
    global _LIB_CACHE, _LIB_TRIED
    if os.environ.get("RECTO_SNAP_PURE_NUMPY", "").strip() in ("1", "true", "yes"):
        return None
    if _LIB_TRIED and not reload:
        return _LIB_CACHE
    _LIB_TRIED = True
    path = shared_lib_path()
    if not path.exists():
        _LIB_CACHE = None
        return None
    try:
        lib = ctypes.CDLL(str(path))
        _LIB_CACHE = _configure_signatures(lib)
    except OSError:
        _LIB_CACHE = None
    return _LIB_CACHE


def is_native_core_available() -> bool:
    """Return True iff the compiled C99 shared library is loaded and active."""
    return load_native_core() is not None


def solve_2d_lipschitz_dp_native(
    u_sub: np.ndarray,
    v_sub: np.ndarray,
    dk: int,
    dt_vox: float,
    lambda_l1: float,
    lambda_l2: float,
    hard_pen: float,
    pair_cost: np.ndarray,
    n_iters: int,
) -> tuple[np.ndarray, np.ndarray] | None:
    """Run C99 4-dir SGM + Red-Black Viterbi on contiguous (hs, ws, K) arrays."""
    lib = load_native_core()
    if lib is None:
        return None
    u_c = np.ascontiguousarray(u_sub, dtype=np.float32)
    v_c = np.ascontiguousarray(v_sub, dtype=np.uint8)
    pc_c = np.ascontiguousarray(pair_cost, dtype=np.float32)
    hs, ws, k_len = u_c.shape
    k_out = np.empty((hs, ws), dtype=np.int64)
    b_out = np.empty((hs, ws, k_len), dtype=np.float32)
    rc = lib.solve_2d_lipschitz_dp_c(
        u_c.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        v_c.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
        int(hs),
        int(ws),
        int(k_len),
        int(dk),
        float(dt_vox),
        float(lambda_l1),
        float(lambda_l2),
        float(hard_pen),
        pc_c.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        int(n_iters),
        k_out.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
        b_out.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
    )
    if rc != 0:
        return None
    return k_out, b_out


def project_lipschitz_box_polytope_native(
    d: np.ndarray,
    valid: np.ndarray,
    lip_h: np.ndarray,
    lip_v: np.ndarray,
    lo_eff: np.ndarray,
    hi_eff: np.ndarray,
    max_iters: int,
    tol: float,
    prioritize_lipschitz_final: bool,
) -> tuple[np.ndarray, dict[str, Any]] | None:
    """Run C99 Fejer-monotone alternating projection on contiguous float64 arrays."""
    lib = load_native_core()
    if lib is None:
        return None
    d_c = np.ascontiguousarray(d, dtype=np.float64).copy()
    v_c = np.ascontiguousarray(valid, dtype=np.uint8)
    lh_c = np.ascontiguousarray(lip_h, dtype=np.float64)
    lv_c = np.ascontiguousarray(lip_v, dtype=np.float64)
    lo_c = np.ascontiguousarray(lo_eff, dtype=np.float64)
    hi_c = np.ascontiguousarray(hi_eff, dtype=np.float64)
    h, w = d_c.shape
    iters_out = ctypes.c_int(0)
    viol_out = ctypes.c_double(0.0)
    # Use dummy 1-element pointers if lh_c or lv_c is empty (H<2 or W<2)
    dummy = np.zeros(1, dtype=np.float64)
    lh_ptr = (lh_c if lh_c.size > 0 else dummy).ctypes.data_as(ctypes.POINTER(ctypes.c_double))
    lv_ptr = (lv_c if lv_c.size > 0 else dummy).ctypes.data_as(ctypes.POINTER(ctypes.c_double))

    rc = lib.project_lipschitz_box_polytope_c(
        d_c.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        v_c.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
        lh_ptr,
        lv_ptr,
        lo_c.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        hi_c.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        int(h),
        int(w),
        int(max_iters),
        float(tol),
        1 if prioritize_lipschitz_final else 0,
        ctypes.byref(iters_out),
        ctypes.byref(viol_out),
    )
    if rc != 0:
        return None
    return d_c, {
        "proj_iters": int(iters_out.value),
        "max_lipschitz_violation_vox": float(viol_out.value),
    }


def bandpass_autocorr_pitch_native(
    signals: np.ndarray,
    in_bounds: np.ndarray,
    lag_min: int,
    lag_max: int,
    w_h2: float = 0.5,
    w_h3: float = 0.25,
    w_sub: float = 0.55,
) -> tuple[np.ndarray, np.ndarray] | None:
    """Run C99 harmonic-comb normalized autocorrelation pitch estimation over (N, K) rays."""
    lib = load_native_core()
    if lib is None or not hasattr(lib, "bandpass_autocorr_pitch_f32"):
        return None
    sig_c = np.ascontiguousarray(signals, dtype=np.float32)
    ib_c = np.ascontiguousarray(in_bounds, dtype=np.uint8)
    n_rays, k_len = sig_c.shape
    n_lags = int(lag_max) - int(lag_min) + 1
    if n_rays <= 0 or k_len <= 0 or n_lags <= 0:
        return None
    cost_out = np.empty((n_rays, n_lags), dtype=np.float32)
    best_lag_out = np.empty((n_rays,), dtype=np.int32)
    rc = lib.bandpass_autocorr_pitch_f32(
        sig_c.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        ib_c.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
        int(n_rays),
        int(k_len),
        int(lag_min),
        int(lag_max),
        float(w_h2),
        float(w_h3),
        float(w_sub),
        cost_out.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        best_lag_out.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
    )
    if rc != 0:
        return None
    return cost_out, best_lag_out


def ordered_multilayer_viterbi_native(
    u_ray: np.ndarray,
    u_layer: np.ndarray,
    valid: np.ndarray,
    pitch_samples: np.ndarray,
    s_min_samples: np.ndarray,
    s_max_samples: np.ndarray,
    w_pitch: float,
    huber_samples: float,
    *,
    run_start_pref: np.ndarray | None = None,
    run_end_pref: np.ndarray | None = None,
    air_prefix: np.ndarray | None = None,
    w_skip: float = 0.0,
    w_no_air: float = 0.0,
    min_air_samples: float = 0.0,
    no_air_pitch_frac: float = 0.78,
) -> tuple[np.ndarray, np.ndarray] | None:
    """Run C99 exact joint M-layer ordered-state Viterbi DP over (N, K) rays."""
    lib = load_native_core()
    if lib is None or not hasattr(lib, "ordered_multilayer_viterbi_f32"):
        return None
    ur_c = np.ascontiguousarray(u_ray, dtype=np.float32)
    ul_c = np.ascontiguousarray(u_layer, dtype=np.float32)
    v_c = np.ascontiguousarray(valid, dtype=np.uint8)
    p_c = np.ascontiguousarray(pitch_samples, dtype=np.float32)
    smin_c = np.ascontiguousarray(s_min_samples, dtype=np.int32)
    smax_c = np.ascontiguousarray(s_max_samples, dtype=np.int32)
    n_rays, m_layers, k_len = ul_c.shape
    if n_rays <= 0 or m_layers <= 0 or k_len <= 0:
        return None
    if run_start_pref is not None and run_end_pref is not None and w_skip > 0.0:
        rsp_c = np.ascontiguousarray(run_start_pref, dtype=np.float32)
        rep_c = np.ascontiguousarray(run_end_pref, dtype=np.float32)
        rsp_ptr = rsp_c.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
        rep_ptr = rep_c.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
    else:
        rsp_ptr = ctypes.POINTER(ctypes.c_float)()
        rep_ptr = ctypes.POINTER(ctypes.c_float)()
    if air_prefix is not None and w_no_air > 0.0 and min_air_samples > 0.0:
        ap_c = np.ascontiguousarray(air_prefix, dtype=np.float32)
        ap_ptr = ap_c.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
    else:
        ap_ptr = ctypes.POINTER(ctypes.c_float)()
    best_k = np.empty((n_rays, m_layers), dtype=np.int64)
    min_e = np.empty((n_rays,), dtype=np.float32)
    rc = lib.ordered_multilayer_viterbi_f32(
        ur_c.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        ul_c.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        rsp_ptr,
        rep_ptr,
        ap_ptr,
        v_c.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
        p_c.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        smin_c.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        smax_c.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        int(n_rays),
        int(m_layers),
        int(k_len),
        float(w_pitch),
        float(huber_samples),
        float(w_skip),
        float(w_no_air),
        float(min_air_samples),
        float(no_air_pitch_frac),
        best_k.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
        min_e.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
    )
    if rc != 0:
        return None
    return best_k, min_e


def run_level_sp_consensus_native(
    m_ct_pde: np.ndarray,
    m_sp_pde: np.ndarray,
    nu_ct_pde: np.ndarray,
    nu_sp_pde: np.ndarray,
    normals_xyz: np.ndarray,
    *,
    p_tan_pde: np.ndarray | None = None,
    fine_ct_u8: np.ndarray | None = None,
    fine_sp_u8: np.ndarray | None = None,
    fine_scale: float = 1.0,
    nu_ct_fine_scale: float = 1.0,
    nu_sp_fine_scale: float = 1.0,
    thr_ct: float = 0.30,
    ds_grid: float = 0.4,
    max_half_steps: int = 36,
) -> tuple[np.ndarray, int, int, int] | None:
    """Run C99 dense 3D two-pass contiguous-CT-run SP-split consensus kernel."""
    lib = load_native_core()
    if lib is None or not hasattr(lib, "run_level_sp_consensus_f32"):
        return None
    mct_c = np.ascontiguousarray(m_ct_pde, dtype=np.float32)
    msp_c = np.ascontiguousarray(m_sp_pde, dtype=np.float32)
    nct_c = np.ascontiguousarray(nu_ct_pde, dtype=np.float32)
    nsp_c = np.ascontiguousarray(nu_sp_pde, dtype=np.float32)
    ptan_c = np.ascontiguousarray(p_tan_pde, dtype=np.float32) if p_tan_pde is not None else None
    ptan_ptr = ptan_c.ctypes.data_as(ctypes.POINTER(ctypes.c_float)) if ptan_c is not None else ctypes.POINTER(ctypes.c_float)()
    nrm_c = np.ascontiguousarray(normals_xyz, dtype=np.float32)
    z_sz, y_sz, x_sz = (int(v) for v in mct_c.shape)
    if fine_ct_u8 is not None and fine_sp_u8 is not None and fine_scale > 1.01 and fine_ct_u8.dtype == np.uint8 and fine_sp_u8.dtype == np.uint8:
        fct_c = np.ascontiguousarray(fine_ct_u8, dtype=np.uint8)
        fsp_c = np.ascontiguousarray(fine_sp_u8, dtype=np.uint8)
        fz, fy, fx = (int(v) for v in fct_c.shape)
        fct_ptr = fct_c.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8))
        fsp_ptr = fsp_c.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8))
    else:
        fct_c = fsp_c = None
        fz = fy = fx = 0
        fct_ptr = ctypes.POINTER(ctypes.c_uint8)()
        fsp_ptr = ctypes.POINTER(ctypes.c_uint8)()
        fine_scale = 1.0

    g_out = np.empty((z_sz, y_sz, x_sz), dtype=np.float32)
    n_split = ctypes.c_int64(0)
    n_drop = ctypes.c_int64(0)
    n_pap = ctypes.c_int64(0)
    rc = lib.run_level_sp_consensus_f32(
        mct_c.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        msp_c.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        nct_c.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        nsp_c.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        ptan_ptr,
        nrm_c.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        int(z_sz),
        int(y_sz),
        int(x_sz),
        fct_ptr,
        fsp_ptr,
        int(fz),
        int(fy),
        int(fx),
        float(fine_scale),
        float(nu_ct_fine_scale),
        float(nu_sp_fine_scale),
        float(thr_ct),
        float(ds_grid),
        int(max_half_steps),
        g_out.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        ctypes.byref(n_split),
        ctypes.byref(n_drop),
        ctypes.byref(n_pap),
    )
    if rc != 0:
        return None
    return g_out, int(n_split.value), int(n_drop.value), int(n_pap.value)


def hessian_sheetness_3d_native(
    hxx: np.ndarray,
    hxy: np.ndarray,
    hxz: np.ndarray,
    hyy: np.ndarray,
    hyz: np.ndarray,
    hzz: np.ndarray,
    eps: float = 1e-6,
) -> np.ndarray | None:
    """Run C99 analytical 3x3 symmetric Hessian Frangi sheetness kernel."""
    lib = load_native_core()
    if lib is None or not hasattr(lib, "hessian_sheetness_3d_f32"):
        return None
    shape = hxx.shape
    a11 = np.ascontiguousarray(hxx, dtype=np.float32).ravel()
    a12 = np.ascontiguousarray(hxy, dtype=np.float32).ravel()
    a13 = np.ascontiguousarray(hxz, dtype=np.float32).ravel()
    a22 = np.ascontiguousarray(hyy, dtype=np.float32).ravel()
    a23 = np.ascontiguousarray(hyz, dtype=np.float32).ravel()
    a33 = np.ascontiguousarray(hzz, dtype=np.float32).ravel()
    out = np.empty(a11.size, dtype=np.float32)
    rc = lib.hessian_sheetness_3d_f32(
        a11.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        a12.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        a13.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        a22.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        a23.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        a33.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        int(a11.size),
        float(eps),
        out.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
    )
    if rc != 0:
        return None
    return out.reshape(shape)


def anisotropic_winding_pde_sor_native(
    normals_xyz: np.ndarray,
    nu: np.ndarray,
    *,
    anchor_w: np.ndarray | None = None,
    anchor_val: np.ndarray | None = None,
    w_par: float = 8.0,
    w_perp: float = 1.0,
    w_iso: float = 0.02,
    omega: float = 1.40,
    max_iters: int = 800,
    tol: float = 1e-6,
    check_every: int = 1,
    w_init: np.ndarray | None = None,
) -> tuple[np.ndarray, dict[str, Any]] | None:
    """Run C99 deterministic 8-color SSOR-PCG solver for the Mass-Metric Anisotropic 3D Winding PDE."""
    lib = load_native_core()
    if lib is None or not hasattr(lib, "anisotropic_winding_pde_sor_f32"):
        return None
    n_c = np.ascontiguousarray(normals_xyz, dtype=np.float32)
    nu_c = np.ascontiguousarray(nu, dtype=np.float32)
    if n_c.ndim != 4 or n_c.shape[-1] != 3 or nu_c.shape != n_c.shape[:3]:
        raise ValueError(f"Expected normals_xyz (Z,Y,X,3) and nu (Z,Y,X), got {n_c.shape} vs {nu_c.shape}")
    z_sz, y_sz, x_sz = (int(v) for v in nu_c.shape)
    if z_sz < 2 or y_sz < 2 or x_sz < 2:
        return None

    if anchor_w is not None:
        aw_c = np.ascontiguousarray(anchor_w, dtype=np.float32)
        if aw_c.shape != nu_c.shape:
            raise ValueError(f"anchor_w shape {aw_c.shape} != {nu_c.shape}")
        aw_ptr = aw_c.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
    else:
        aw_c = None
        aw_ptr = ctypes.POINTER(ctypes.c_float)()

    if anchor_val is not None:
        av_c = np.ascontiguousarray(anchor_val, dtype=np.float32)
        if av_c.shape != nu_c.shape:
            raise ValueError(f"anchor_val shape {av_c.shape} != {nu_c.shape}")
        av_ptr = av_c.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
    else:
        av_c = None
        av_ptr = ctypes.POINTER(ctypes.c_float)()

    if w_init is not None:
        w_out = np.ascontiguousarray(w_init, dtype=np.float32).copy()
        if w_out.shape != nu_c.shape:
            raise ValueError(f"w_init shape {w_out.shape} != {nu_c.shape}")
    else:
        w_out = np.zeros(nu_c.shape, dtype=np.float32)

    iters_out = ctypes.c_int(0)
    res_out = ctypes.c_float(0.0)
    rc = lib.anisotropic_winding_pde_sor_f32(
        n_c.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        nu_c.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        aw_ptr,
        av_ptr,
        int(z_sz),
        int(y_sz),
        int(x_sz),
        float(w_par),
        float(w_perp),
        float(w_iso),
        float(omega),
        int(max_iters),
        float(tol),
        int(check_every),
        w_out.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        ctypes.byref(iters_out),
        ctypes.byref(res_out),
    )
    if rc != 0:
        return None
    return w_out, {
        "iters": int(iters_out.value),
        "rel_residual": float(res_out.value),
        "backend": "c99_sor",
    }


def anisotropic_winding_pde_mg_native(
    normals_xyz: np.ndarray,
    nu: np.ndarray,
    *,
    anchor_w: np.ndarray | None = None,
    anchor_val: np.ndarray | None = None,
    w_par: float = 8.0,
    w_perp: float = 1.0,
    w_iso: float = 0.02,
    omega: float = 1.05,
    max_iters: int = 200,
    tol: float = 1e-6,
    n_levels: int = 3,
    nu_smooth: int = 1,
    w_init: np.ndarray | None = None,
) -> tuple[np.ndarray, dict[str, Any]] | None:
    """Run C99 deterministic 3-level Anisotropic Geometric Multigrid V-Cycle PCG solver."""
    lib = load_native_core()
    if lib is None or not hasattr(lib, "anisotropic_winding_pde_mg_f32"):
        return None
    n_c = np.ascontiguousarray(normals_xyz, dtype=np.float32)
    nu_c = np.ascontiguousarray(nu, dtype=np.float32)
    if n_c.ndim != 4 or n_c.shape[-1] != 3 or nu_c.shape != n_c.shape[:3]:
        raise ValueError(f"Expected normals_xyz (Z,Y,X,3) and nu (Z,Y,X), got {n_c.shape} vs {nu_c.shape}")
    z_sz, y_sz, x_sz = (int(v) for v in nu_c.shape)
    if z_sz < 2 or y_sz < 2 or x_sz < 2:
        return None

    if anchor_w is not None:
        aw_c = np.ascontiguousarray(anchor_w, dtype=np.float32)
        if aw_c.shape != nu_c.shape:
            raise ValueError(f"anchor_w shape {aw_c.shape} != {nu_c.shape}")
        aw_ptr = aw_c.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
    else:
        aw_c = None
        aw_ptr = ctypes.POINTER(ctypes.c_float)()

    if anchor_val is not None:
        av_c = np.ascontiguousarray(anchor_val, dtype=np.float32)
        if av_c.shape != nu_c.shape:
            raise ValueError(f"anchor_val shape {av_c.shape} != {nu_c.shape}")
        av_ptr = av_c.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
    else:
        av_c = None
        av_ptr = ctypes.POINTER(ctypes.c_float)()

    if w_init is not None:
        w_out = np.ascontiguousarray(w_init, dtype=np.float32).copy()
        if w_out.shape != nu_c.shape:
            raise ValueError(f"w_init shape {w_out.shape} != {nu_c.shape}")
    else:
        w_out = np.zeros(nu_c.shape, dtype=np.float32)

    iters_out = ctypes.c_int(0)
    res_out = ctypes.c_float(0.0)
    rc = lib.anisotropic_winding_pde_mg_f32(
        n_c.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        nu_c.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        aw_ptr,
        av_ptr,
        int(z_sz),
        int(y_sz),
        int(x_sz),
        float(w_par),
        float(w_perp),
        float(w_iso),
        float(omega),
        int(max_iters),
        float(tol),
        int(n_levels),
        int(nu_smooth),
        w_out.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        ctypes.byref(iters_out),
        ctypes.byref(res_out),
    )
    if rc != 0:
        return None
    return w_out, {
        "iters": int(iters_out.value),
        "rel_residual": float(res_out.value),
        "n_levels": int(n_levels),
        "nu_smooth": int(nu_smooth),
        "backend": "c99_mg",
    }


def phase_anchored_ray_viterbi_native(
    u_ray: np.ndarray,
    u_layer: np.ndarray,
    w_ray: np.ndarray,
    valid: np.ndarray,
    s_min_samples: np.ndarray,
    s_max_samples: np.ndarray,
    *,
    run_start_pref: np.ndarray | None = None,
    run_end_pref: np.ndarray | None = None,
    air_prefix: np.ndarray | None = None,
    lambda_dw: float = 2.6,
    dw_huber: float = 0.55,
    w_skip: float = 4.5,
    w_same: float = 5.0,
    min_air_samples: float = 4.0,
    same_dw_thresh: float = 0.72,
) -> tuple[np.ndarray, np.ndarray] | None:
    """Run C99 phase-anchored ordered multi-layer 1D ray Viterbi DP."""
    lib = load_native_core()
    if lib is None or not hasattr(lib, "phase_anchored_ray_viterbi_f32"):
        return None
    ur_c = np.ascontiguousarray(u_ray, dtype=np.float32)
    ul_c = np.ascontiguousarray(u_layer, dtype=np.float32)
    wr_c = np.ascontiguousarray(w_ray, dtype=np.float32)
    v_c = np.ascontiguousarray(valid, dtype=np.uint8)
    smin_c = np.ascontiguousarray(s_min_samples, dtype=np.int32)
    smax_c = np.ascontiguousarray(s_max_samples, dtype=np.int32)
    n_rays, m_layers, k_len = ul_c.shape
    if n_rays <= 0 or m_layers <= 0 or k_len <= 0:
        return None
    if run_start_pref is not None and run_end_pref is not None and w_skip > 0.0:
        rsp_c = np.ascontiguousarray(run_start_pref, dtype=np.float32)
        rep_c = np.ascontiguousarray(run_end_pref, dtype=np.float32)
        rsp_ptr = rsp_c.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
        rep_ptr = rep_c.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
    else:
        rsp_ptr = ctypes.POINTER(ctypes.c_float)()
        rep_ptr = ctypes.POINTER(ctypes.c_float)()
    if air_prefix is not None and w_same > 0.0 and min_air_samples > 0.0:
        ap_c = np.ascontiguousarray(air_prefix, dtype=np.float32)
        ap_ptr = ap_c.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
    else:
        ap_ptr = ctypes.POINTER(ctypes.c_float)()
    best_k = np.empty((n_rays, m_layers), dtype=np.int64)
    min_e = np.empty((n_rays,), dtype=np.float32)
    rc = lib.phase_anchored_ray_viterbi_f32(
        ur_c.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        ul_c.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        wr_c.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        rsp_ptr,
        rep_ptr,
        ap_ptr,
        v_c.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
        smin_c.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        smax_c.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        int(n_rays),
        int(m_layers),
        int(k_len),
        float(lambda_dw),
        float(dw_huber),
        float(w_skip),
        float(w_same),
        float(min_air_samples),
        float(same_dw_thresh),
        best_k.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
        min_e.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
    )
    if rc != 0:
        return None
    return best_k, min_e


def gaussian_filter_3d_native(
    vol_zyx: np.ndarray,
    sigma: float,
    *,
    truncate: float = 4.0,
) -> np.ndarray | None:
    """Run C99 multi-threaded deterministic separable 3D Gaussian filter (mode='nearest')."""
    lib = load_native_core()
    if lib is None or not hasattr(lib, "gaussian_filter_3d_f32"):
        return None
    v_c = np.ascontiguousarray(vol_zyx, dtype=np.float32)
    if v_c.ndim != 3:
        raise ValueError(f"Expected 3D array (Z,Y,X), got {v_c.shape}")
    z_sz, y_sz, x_sz = (int(v) for v in v_c.shape)
    out = np.empty((z_sz, y_sz, x_sz), dtype=np.float32)
    rc = lib.gaussian_filter_3d_f32(
        v_c.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        int(z_sz),
        int(y_sz),
        int(x_sz),
        float(sigma),
        float(truncate),
        out.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
    )
    if rc != 0:
        return None
    return out


def box_downsample_3d_u8_native(
    vol_u8: np.ndarray,
    stride: int,
    *,
    scale_div: float = 1.0,
    lut_256: np.ndarray | None = None,
) -> np.ndarray | None:
    """Run C99 multi-threaded uint8 -> float32 box downsampler (optional 256-entry LUT)."""
    lib = load_native_core()
    if lib is None or not hasattr(lib, "box_downsample_3d_u8_f32"):
        return None
    ds = int(stride)
    if ds < 1 or ds > 16 or vol_u8.dtype != np.uint8 or vol_u8.ndim != 3:
        return None
    v_c = np.ascontiguousarray(vol_u8, dtype=np.uint8)
    z_sz, y_sz, x_sz = (int(v) for v in v_c.shape)
    zp = (z_sz + ds - 1) // ds
    yp = (y_sz + ds - 1) // ds
    xp = (x_sz + ds - 1) // ds
    if lut_256 is not None:
        lut_c = np.ascontiguousarray(lut_256, dtype=np.float32)
        if lut_c.size != 256:
            raise ValueError(f"lut_256 must have 256 entries, got {lut_c.size}")
        lut_ptr = lut_c.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
    else:
        lut_c = None
        lut_ptr = ctypes.POINTER(ctypes.c_float)()
    out = np.empty((zp, yp, xp), dtype=np.float32)
    rc = lib.box_downsample_3d_u8_f32(
        v_c.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
        int(z_sz),
        int(y_sz),
        int(x_sz),
        int(ds),
        float(scale_div),
        lut_ptr,
        out.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
    )
    if rc != 0:
        return None
    return out


def structure_tensor_3d_native(
    vol_zyx: np.ndarray,
    sigma: float,
    rho: float,
    *,
    truncate: float = 2.6,
    compute_sheetness: bool = False,
    hessian_sigma: float | None = None,
    sheetness_eps: float = 1e-6,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray] | tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray] | None:
    """Run C99 Kernel #10 (`structure_tensor_3d_f32`): separable 3D Gaussian derivative +
    outer product + 3D Gaussian smoothing + analytical closed-form 3x3 symmetric eigensolver.

    Returns `(normals_xyz, coherence, planarity, trace)` when `compute_sheetness=False`, or
    `(normals_xyz, coherence, planarity, trace, sheetness)` when `compute_sheetness=True`.
    """
    lib = load_native_core()
    if lib is None or not hasattr(lib, "structure_tensor_3d_f32"):
        return None
    v_c = np.ascontiguousarray(vol_zyx, dtype=np.float32)
    if v_c.ndim != 3 or min(v_c.shape) < 2:
        raise ValueError(f"Expected 3D array (Z,Y,X) with dims >= 2, got {v_c.shape}")
    z_sz, y_sz, x_sz = (int(v) for v in v_c.shape)

    normals_out = np.empty((z_sz, y_sz, x_sz, 3), dtype=np.float32)
    coherence_out = np.empty((z_sz, y_sz, x_sz), dtype=np.float32)
    planarity_out = np.empty((z_sz, y_sz, x_sz), dtype=np.float32)
    trace_out = np.empty((z_sz, y_sz, x_sz), dtype=np.float32)

    if compute_sheetness:
        sheetness_out = np.empty((z_sz, y_sz, x_sz), dtype=np.float32)
        sh_ptr = sheetness_out.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
        hs = float(sigma if hessian_sigma is None else hessian_sigma)
    else:
        sheetness_out = None
        sh_ptr = ctypes.POINTER(ctypes.c_float)()
        hs = 0.0

    rc = lib.structure_tensor_3d_f32(
        v_c.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        int(z_sz),
        int(y_sz),
        int(x_sz),
        float(sigma),
        float(rho),
        float(truncate),
        normals_out.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        coherence_out.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        planarity_out.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        trace_out.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        sh_ptr,
        float(hs),
        float(sheetness_eps),
    )
    if rc != 0:
        return None
    if compute_sheetness:
        assert sheetness_out is not None
        return normals_out, coherence_out, planarity_out, trace_out, sheetness_out
    return normals_out, coherence_out, planarity_out, trace_out


def mst_orient_normals_3d_native(
    normals_xyz: np.ndarray,
    confidence: np.ndarray | None = None,
    *,
    mask: np.ndarray | None = None,
    ref_dir_xyz: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, int, int] | None:
    """Run C99 Kernel #11 (`mst_orient_normals_3d_f32`): deterministic 6-neighbor
    confidence-weighted Kruskal MST normal-sign propagation.

    Returns `(normals_oriented_xyz, signs_i8, edges_flipped, n_components)`.
    """
    lib = load_native_core()
    if lib is None or not hasattr(lib, "mst_orient_normals_3d_f32"):
        return None
    n_c = np.ascontiguousarray(normals_xyz, dtype=np.float32)
    if n_c.ndim != 4 or n_c.shape[-1] != 3:
        raise ValueError(f"Expected normals_xyz (Z,Y,X,3), got {n_c.shape}")
    z_sz, y_sz, x_sz = (int(v) for v in n_c.shape[:3])

    if confidence is not None:
        c_c = np.ascontiguousarray(confidence, dtype=np.float32)
        if c_c.shape != (z_sz, y_sz, x_sz):
            raise ValueError(f"confidence shape {c_c.shape} != {(z_sz, y_sz, x_sz)}")
        c_ptr = c_c.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
    else:
        c_c = None
        c_ptr = ctypes.POINTER(ctypes.c_float)()

    if mask is not None:
        m_c = np.ascontiguousarray(mask, dtype=np.uint8)
        if m_c.shape != (z_sz, y_sz, x_sz):
            raise ValueError(f"mask shape {m_c.shape} != {(z_sz, y_sz, x_sz)}")
        m_ptr = m_c.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8))
    else:
        m_c = None
        m_ptr = ctypes.POINTER(ctypes.c_uint8)()

    if ref_dir_xyz is not None:
        r_c = np.ascontiguousarray(ref_dir_xyz, dtype=np.float32)
        if r_c.shape != (z_sz, y_sz, x_sz, 3):
            raise ValueError(f"ref_dir_xyz shape {r_c.shape} != {(z_sz, y_sz, x_sz, 3)}")
        r_ptr = r_c.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
    else:
        r_c = None
        r_ptr = ctypes.POINTER(ctypes.c_float)()

    normals_out = np.empty((z_sz, y_sz, x_sz, 3), dtype=np.float32)
    signs_out = np.empty((z_sz, y_sz, x_sz), dtype=np.int8)
    edges_flipped = ctypes.c_int64(0)
    n_components = ctypes.c_int64(0)

    rc = lib.mst_orient_normals_3d_f32(
        n_c.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        c_ptr,
        m_ptr,
        r_ptr,
        int(z_sz),
        int(y_sz),
        int(x_sz),
        normals_out.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        signs_out.ctypes.data_as(ctypes.POINTER(ctypes.c_int8)),
        ctypes.byref(edges_flipped),
        ctypes.byref(n_components),
    )
    if rc != 0:
        return None
    return normals_out, signs_out, int(edges_flipped.value), int(n_components.value)


def gate_fine_ct_sp_u8_native(
    ct_u8: np.ndarray,
    lut_occ_u8: np.ndarray,
    *,
    sp_u8: np.ndarray | None = None,
    lut_gate_f32: np.ndarray | None = None,
    do_gate: bool = True,
    g_lo_i: int = 0,
    pap_i: int = 0,
) -> tuple[np.ndarray, np.ndarray | None, int, int, int, float, float] | None:
    """Run C99 multi-threaded uint8 CT occupancy LUT + optional SP paper-gate & halo stats."""
    lib = load_native_core()
    if lib is None or not hasattr(lib, "gate_fine_ct_sp_u8"):
        return None
    if ct_u8.dtype != np.uint8:
        return None
    ct_c = np.ascontiguousarray(ct_u8, dtype=np.uint8)
    lo_c = np.ascontiguousarray(lut_occ_u8, dtype=np.uint8)
    if lo_c.size != 256:
        raise ValueError(f"lut_occ_u8 must have 256 entries, got {lo_c.size}")
    fine_ct_out = np.empty_like(ct_c)

    if sp_u8 is not None and sp_u8.dtype == np.uint8 and sp_u8.shape == ct_c.shape:
        sp_c = np.ascontiguousarray(sp_u8, dtype=np.uint8)
        sp_ptr = sp_c.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8))
        fine_sp_out: np.ndarray | None = np.empty_like(sp_c)
        fsp_ptr = fine_sp_out.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8))
    else:
        sp_c = None
        sp_ptr = ctypes.POINTER(ctypes.c_uint8)()
        fine_sp_out = None
        fsp_ptr = ctypes.POINTER(ctypes.c_uint8)()

    if lut_gate_f32 is not None:
        lg_c = np.ascontiguousarray(lut_gate_f32, dtype=np.float32)
        if lg_c.size != 256:
            raise ValueError(f"lut_gate_f32 must have 256 entries, got {lg_c.size}")
        lg_ptr = lg_c.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
    else:
        lg_c = None
        lg_ptr = ctypes.POINTER(ctypes.c_float)()

    pos_c = ctypes.c_int64(0)
    air_c = ctypes.c_int64(0)
    sup_c = ctypes.c_int64(0)
    raw_s = ctypes.c_double(0.0)
    cl_s = ctypes.c_double(0.0)
    rc = lib.gate_fine_ct_sp_u8(
        ct_c.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
        sp_ptr,
        int(ct_c.size),
        lo_c.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
        lg_ptr,
        1 if do_gate else 0,
        int(g_lo_i),
        int(pap_i),
        fine_ct_out.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
        fsp_ptr,
        ctypes.byref(pos_c),
        ctypes.byref(air_c),
        ctypes.byref(sup_c),
        ctypes.byref(raw_s),
        ctypes.byref(cl_s),
    )
    if rc != 0:
        return None
    return (
        fine_ct_out,
        fine_sp_out,
        int(pos_c.value),
        int(air_c.value),
        int(sup_c.value),
        float(raw_s.value),
        float(cl_s.value),
    )


def mincut_winding_graph_native(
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
    label_lo: np.ndarray | None = None,
    label_hi: np.ndarray | None = None,
    band_radius: int = 0,
    directed: bool = False,
    n_recounts: int = 0,
    perturb_sigma: float = 0.15,
    seed: int = 2026,
) -> tuple[np.ndarray, np.ndarray, float] | None:
    """Run C99 Kernel #12 (`mincut_winding_graph_i32`): exact telescoping direct-terminal
    Boykov-Kolmogorov + Dinic-safeguarded Ishikawa layered MRF solver for cyclic integer
    winding assignment, optional per-node restricted label band (`label_lo`/`label_hi` or
    `band_radius` around unary argmin), and memory-bounded multi-threaded Monte-Carlo recounts.

    Returns `(labels_i32, confidence_f32, energy_f64)` or `None` if unavailable.
    """
    lib = load_native_core()
    if lib is None or not hasattr(lib, "mincut_winding_graph_i32"):
        return None
    n_n = int(n_nodes)
    n_l = int(n_labels)
    if n_n < 0 or n_l < 1:
        raise ValueError(f"Expected n_nodes >= 0 and n_labels >= 1, got ({n_n}, {n_l})")

    rp_c = np.ascontiguousarray(row_ptr, dtype=np.int32).ravel()
    if rp_c.size != n_n + 1:
        raise ValueError(f"row_ptr must have length n_nodes+1 ({n_n + 1}), got {rp_c.size}")
    nnz = int(rp_c[-1])
    ci_c = np.ascontiguousarray(col_idx, dtype=np.int32).ravel()
    ew_c = np.ascontiguousarray(edge_weight, dtype=np.float32).ravel()
    if ci_c.size < nnz or ew_c.size < nnz:
        raise ValueError(f"col_idx ({ci_c.size}) / edge_weight ({ew_c.size}) smaller than nnz ({nnz})")

    dummy_i32 = np.zeros(1, dtype=np.int32)
    dummy_f32 = np.zeros(1, dtype=np.float32)
    ci_ptr = (ci_c if nnz > 0 else dummy_i32).ctypes.data_as(ctypes.POINTER(ctypes.c_int32))
    ew_ptr = (ew_c if nnz > 0 else dummy_f32).ctypes.data_as(ctypes.POINTER(ctypes.c_float))

    if edge_offset is not None:
        eo_c = np.ascontiguousarray(edge_offset, dtype=np.int32).ravel()
        if eo_c.size < nnz:
            raise ValueError(f"edge_offset size {eo_c.size} < nnz {nnz}")
        eo_ptr = (eo_c if nnz > 0 else dummy_i32).ctypes.data_as(ctypes.POINTER(ctypes.c_int32))
    else:
        eo_c = None
        eo_ptr = ctypes.POINTER(ctypes.c_int32)()

    if unary_cost is not None:
        uc_c = np.ascontiguousarray(unary_cost, dtype=np.float32)
        if uc_c.shape != (n_n, n_l):
            raise ValueError(f"unary_cost shape {uc_c.shape} != {(n_n, n_l)}")
        uc_ptr = (uc_c if uc_c.size > 0 else dummy_f32).ctypes.data_as(ctypes.POINTER(ctypes.c_float))
    else:
        uc_c = None
        uc_ptr = ctypes.POINTER(ctypes.c_float)()

    if terminal_s is not None:
        ts_c = np.ascontiguousarray(terminal_s, dtype=np.float32).ravel()
        if ts_c.size != n_n:
            raise ValueError(f"terminal_s size {ts_c.size} != n_nodes {n_n}")
        ts_ptr = (ts_c if n_n > 0 else dummy_f32).ctypes.data_as(ctypes.POINTER(ctypes.c_float))
    else:
        ts_c = None
        ts_ptr = ctypes.POINTER(ctypes.c_float)()

    if terminal_t is not None:
        tt_c = np.ascontiguousarray(terminal_t, dtype=np.float32).ravel()
        if tt_c.size != n_n:
            raise ValueError(f"terminal_t size {tt_c.size} != n_nodes {n_n}")
        tt_ptr = (tt_c if n_n > 0 else dummy_f32).ctypes.data_as(ctypes.POINTER(ctypes.c_float))
    else:
        tt_c = None
        tt_ptr = ctypes.POINTER(ctypes.c_float)()

    # Optional per-node restricted label band [label_lo[i], label_hi[i]]
    if label_lo is None and label_hi is None and int(band_radius) > 0 and uc_c is not None and n_n > 0 and n_l > 1:
        b_rad = int(band_radius)
        centers = np.argmin(uc_c, axis=1).astype(np.int32)
        lo_c: np.ndarray | None = np.clip(centers - b_rad, 0, n_l - 1).astype(np.int32)
        hi_c: np.ndarray | None = np.clip(centers + b_rad, 0, n_l - 1).astype(np.int32)
    else:
        lo_c = None if label_lo is None else np.ascontiguousarray(label_lo, dtype=np.int32).ravel()
        hi_c = None if label_hi is None else np.ascontiguousarray(label_hi, dtype=np.int32).ravel()
        if lo_c is not None and lo_c.size != n_n:
            raise ValueError(f"label_lo size {lo_c.size} != n_nodes {n_n}")
        if hi_c is not None and hi_c.size != n_n:
            raise ValueError(f"label_hi size {hi_c.size} != n_nodes {n_n}")

    lo_ptr = (
        (lo_c if n_n > 0 else dummy_i32).ctypes.data_as(ctypes.POINTER(ctypes.c_int32))
        if lo_c is not None
        else ctypes.POINTER(ctypes.c_int32)()
    )
    hi_ptr = (
        (hi_c if n_n > 0 else dummy_i32).ctypes.data_as(ctypes.POINTER(ctypes.c_int32))
        if hi_c is not None
        else ctypes.POINTER(ctypes.c_int32)()
    )

    labels_out = np.empty((n_n,), dtype=np.int32)
    conf_out = np.empty((n_n,), dtype=np.float32)
    energy_out = ctypes.c_double(0.0)

    rc = lib.mincut_winding_graph_i32(
        int(n_n),
        int(n_l),
        rp_c.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        ci_ptr,
        ew_ptr,
        eo_ptr,
        uc_ptr,
        ts_ptr,
        tt_ptr,
        lo_ptr,
        hi_ptr,
        1 if directed else 0,
        int(n_recounts),
        float(perturb_sigma),
        ctypes.c_uint64(int(seed) & 0xFFFFFFFFFFFFFFFF),
        (labels_out if n_n > 0 else dummy_i32).ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        (conf_out if n_n > 0 else dummy_f32).ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        ctypes.byref(energy_out),
    )
    if rc != 0:
        return None
    return labels_out, conf_out, float(energy_out.value)


def arap_flatten_mesh_native(
    pts_xyz: np.ndarray,
    valid: np.ndarray | None = None,
    *,
    uv_init: np.ndarray | None = None,
    tear_edge_max: float = 0.0,
    tear_ratio: float = 2.5,
    max_arap_iters: int = 40,
    cg_iters_per_step: int = 20,
    tol: float = 1e-5,
    pack_components: bool = True,
    pack_pad: float = 0.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, dict[str, Any]] | None:
    """Run C99 Kernel #13 (`arap_flatten_mesh_f32`): multi-threaded ARAP 2D isometric
    parameterization with torn-gap masking and component shelf packing.

    Returns `(uv_f32, valid_out_bool, comp_id_i32, stretch_f32, info_dict)` or `None`.
    """
    lib = load_native_core()
    if lib is None or not hasattr(lib, "arap_flatten_mesh_f32"):
        return None
    pts_c = np.ascontiguousarray(pts_xyz, dtype=np.float32)
    if pts_c.ndim != 3 or pts_c.shape[-1] != 3:
        raise ValueError(f"Expected pts_xyz (H, W, 3), got {pts_c.shape}")
    h, w, _ = pts_c.shape

    if valid is not None:
        v_c = np.ascontiguousarray(valid, dtype=np.uint8)
        if v_c.shape != (h, w):
            raise ValueError(f"valid shape {v_c.shape} != {(h, w)}")
        v_ptr = v_c.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8))
    else:
        v_c = None
        v_ptr = ctypes.POINTER(ctypes.c_uint8)()

    if uv_init is not None:
        ui_c = np.ascontiguousarray(uv_init, dtype=np.float32)
        if ui_c.shape != (h, w, 2):
            raise ValueError(f"uv_init shape {ui_c.shape} != {(h, w, 2)}")
        ui_ptr = ui_c.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
    else:
        ui_c = None
        ui_ptr = ctypes.POINTER(ctypes.c_float)()

    uv_out = np.empty((h, w, 2), dtype=np.float32)
    v_out = np.empty((h, w), dtype=np.uint8)
    comp_out = np.empty((h, w), dtype=np.int32)
    stretch_out = np.empty((h, w), dtype=np.float32)
    n_comp = ctypes.c_int32(0)
    n_torn = ctypes.c_int32(0)
    energy = ctypes.c_double(0.0)

    rc = lib.arap_flatten_mesh_f32(
        pts_c.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        v_ptr,
        ui_ptr,
        int(h),
        int(w),
        float(tear_edge_max),
        float(tear_ratio),
        int(max_arap_iters),
        int(cg_iters_per_step),
        float(tol),
        1 if pack_components else 0,
        float(pack_pad),
        uv_out.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        v_out.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
        comp_out.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        stretch_out.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        ctypes.byref(n_comp),
        ctypes.byref(n_torn),
        ctypes.byref(energy),
    )
    if rc != 0:
        return None
    return (
        uv_out,
        v_out.astype(bool),
        comp_out,
        stretch_out,
        {
            "n_components": int(n_comp.value),
            "n_torn_edges": int(n_torn.value),
            "energy": float(energy.value),
            "backend": "c99_arap",
        },
    )


def dual_witness_ray_crests_native(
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
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray] | None:
    """Run C99 Kernel #14 (`dual_witness_ray_crests_f32`): self-calibrating radial-belt
    CT+SP ray-crest & mass/gap extractor + CT-air-gap-gated along-sheet weights +
    independent CT*SP cross-modal dual-witness step certificates in `[0, 1]`.

    Returns `(crest_count, crest_pos, crest_mass, along_weight, step_cert,
    belt_ref_mass, belt_air_floor)` or `None`.
    """
    lib = load_native_core()
    if lib is None or not hasattr(lib, "dual_witness_ray_crests_f32"):
        return None
    ct_c = np.ascontiguousarray(ct_rays, dtype=np.float32)
    if ct_c.ndim != 2:
        raise ValueError(f"Expected ct_rays (n_rays, n_samples), got {ct_c.shape}")
    n_rays, n_samples = ct_c.shape
    m_c = int(max_crests)
    b_c = max(1, min(64, int(n_belts)))

    if sp_rays is not None:
        sp_c = np.ascontiguousarray(sp_rays, dtype=np.float32)
        if sp_c.shape != (n_rays, n_samples):
            raise ValueError(f"sp_rays shape {sp_c.shape} != {(n_rays, n_samples)}")
        sp_ptr = sp_c.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
    else:
        sp_c = None
        sp_ptr = ctypes.POINTER(ctypes.c_float)()

    if in_bounds is not None:
        ib_c = np.ascontiguousarray(in_bounds, dtype=np.uint8)
        if ib_c.shape != (n_rays, n_samples):
            raise ValueError(f"in_bounds shape {ib_c.shape} != {(n_rays, n_samples)}")
        ib_ptr = ib_c.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8))
    else:
        ib_c = None
        ib_ptr = ctypes.POINTER(ctypes.c_uint8)()

    if radial_pos is not None:
        rp_c = np.ascontiguousarray(radial_pos, dtype=np.float32)
        if rp_c.shape != (n_rays, n_samples):
            raise ValueError(f"radial_pos shape {rp_c.shape} != {(n_rays, n_samples)}")
        rp_ptr = rp_c.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
    else:
        rp_c = None
        rp_ptr = ctypes.POINTER(ctypes.c_float)()

    crest_count = np.empty((n_rays,), dtype=np.int32)
    crest_pos = np.empty((n_rays, m_c), dtype=np.float32)
    crest_mass = np.empty((n_rays, m_c), dtype=np.float32)
    along_weight = np.empty((n_rays, m_c), dtype=np.float32)
    step_cert = np.empty((n_rays, m_c), dtype=np.float32)
    belt_ref_mass = np.empty((b_c,), dtype=np.float32)
    belt_air_floor = np.empty((b_c,), dtype=np.float32)

    rc = lib.dual_witness_ray_crests_f32(
        ct_c.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        sp_ptr,
        ib_ptr,
        rp_ptr,
        int(n_rays),
        int(n_samples),
        int(m_c),
        int(b_c),
        float(ds_vox),
        float(sigma_smooth),
        int(min_sep_samples),
        float(crest_thresh),
        float(sp_weight),
        float(ct_trough_thresh),
        float(sp_trough_thresh),
        crest_count.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        crest_pos.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        crest_mass.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        along_weight.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        step_cert.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        belt_ref_mass.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        belt_air_floor.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
    )
    if rc != 0:
        return None
    return (
        crest_count,
        crest_pos,
        crest_mass,
        along_weight,
        step_cert,
        belt_ref_mass,
        belt_air_floor,
    )


def bounded_recto_snap_native(
    pts_xyz: np.ndarray,
    vol_zyx: np.ndarray,
    *,
    normals_xyz: np.ndarray | None = None,
    valid: np.ndarray | None = None,
    min_gap_vox: np.ndarray | None = None,
    origin_xyz: tuple[float, float, float] | np.ndarray = (0.0, 0.0, 0.0),
    default_min_gap_vox: float = 10.0,
    corridor_frac: float = 0.45,
    delta_max_vox: float = 6.0,
    n_samples: int = 21,
    w_bilayer: float = 0.45,
    max_slope: float = 0.25,
    smooth_normal_sigma: float = 2.0,
    smooth_iters: int = 24,
    allow_tangent_relax: bool = True,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]] | None:
    """Run C99 Kernel #15 (`bounded_recto_snap_f32`): corridor-bounded sub-voxel CT
    bilayer recto-snapper enforcing `|shift| <= 0.45 * min_gap` (x=0) and
    `sigma_cells=2.0` smooth-normal positivity (`flips_after == 0`).

    Returns `(pts_snapped_f32, delta_f32, info_dict)` or `None`.
    """
    lib = load_native_core()
    if lib is None or not hasattr(lib, "bounded_recto_snap_f32"):
        return None
    pts_c = np.ascontiguousarray(pts_xyz, dtype=np.float32)
    vol_c = np.ascontiguousarray(vol_zyx, dtype=np.float32)
    if pts_c.ndim != 3 or pts_c.shape[-1] != 3:
        raise ValueError(f"Expected pts_xyz (H, W, 3), got {pts_c.shape}")
    if vol_c.ndim != 3:
        raise ValueError(f"Expected vol_zyx (Z, Y, X), got {vol_c.shape}")
    h, w, _ = pts_c.shape
    z_sz, y_sz, x_sz = vol_c.shape

    if normals_xyz is not None:
        nrm_c = np.ascontiguousarray(normals_xyz, dtype=np.float32)
        if nrm_c.shape != (h, w, 3):
            raise ValueError(f"normals_xyz shape {nrm_c.shape} != {(h, w, 3)}")
        nrm_ptr = nrm_c.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
    else:
        nrm_c = None
        nrm_ptr = ctypes.POINTER(ctypes.c_float)()

    if valid is not None:
        v_c = np.ascontiguousarray(valid, dtype=np.uint8)
        if v_c.shape != (h, w):
            raise ValueError(f"valid shape {v_c.shape} != {(h, w)}")
        v_ptr = v_c.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8))
    else:
        v_c = None
        v_ptr = ctypes.POINTER(ctypes.c_uint8)()

    if min_gap_vox is not None:
        mg_c = np.ascontiguousarray(min_gap_vox, dtype=np.float32)
        if mg_c.shape != (h, w):
            raise ValueError(f"min_gap_vox shape {mg_c.shape} != {(h, w)}")
        mg_ptr = mg_c.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
    else:
        mg_c = None
        mg_ptr = ctypes.POINTER(ctypes.c_float)()

    ox, oy, oz = (float(origin_xyz[0]), float(origin_xyz[1]), float(origin_xyz[2]))
    pts_out = np.empty((h, w, 3), dtype=np.float32)
    delta_out = np.empty((h, w), dtype=np.float32)
    flips_before = ctypes.c_int32(0)
    flips_after = ctypes.c_int32(0)
    max_ratio = ctypes.c_float(0.0)

    rc = lib.bounded_recto_snap_f32(
        pts_c.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        nrm_ptr,
        v_ptr,
        mg_ptr,
        vol_c.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        int(h),
        int(w),
        int(z_sz),
        int(y_sz),
        int(x_sz),
        float(ox),
        float(oy),
        float(oz),
        float(default_min_gap_vox),
        float(corridor_frac),
        float(delta_max_vox),
        int(n_samples),
        float(w_bilayer),
        float(max_slope),
        float(smooth_normal_sigma),
        int(smooth_iters),
        1 if allow_tangent_relax else 0,
        pts_out.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        delta_out.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        ctypes.byref(flips_before),
        ctypes.byref(flips_after),
        ctypes.byref(max_ratio),
    )
    if rc != 0:
        return None
    return (
        pts_out,
        delta_out,
        {
            "flips_before": int(flips_before.value),
            "flips_after": int(flips_after.value),
            "max_corridor_ratio": float(max_ratio.value),
            "backend": "c99_recto_snap",
        },
    )


def main() -> int:
    out = build_native_core(force=True, verbose=True)
    lib = load_native_core(reload=True)
    print(f"Built {out} ({out.stat().st_size} bytes), loaded={lib is not None}")
    return 0 if lib is not None else 1


if __name__ == "__main__":
    raise SystemExit(main())
