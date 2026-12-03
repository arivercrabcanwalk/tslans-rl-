"""
V4.2 H-DRL-ALNS ctypes Wrapper & Wind/OOD Instance Generators (`src/env_wrapper_v4.py`).

Strictly matches `native/alns_v4_types.h` field-for-field and exports:
  - Exact ctypes structures:
      CWindConfigV4, CEnvInstanceV4, CALNSActionV4, CALNSObsV4,
      CALNSStepInfoV4, CALNSRunSummaryV4, CALNSSolverParamsV4
  - Shared-library loader: `get_alns_lib_v4()` -> `native/libalns_v4.{so,dylib}`
  - Stateful ALNS environment wrapper: `ALNSEnvV4`
  - Pure-C frozen actor handle helper: `CActorHandleV4`
  - Wind regime & zero-shot OOD generators (single-sortie feasibility verified):
      make_calm_wind_v4, make_wdyn_wind_v4, make_operational_bft34_wind_v4,
      make_severe_bft56_wind_v4, make_shear_jet_ood_wind_v4,
      make_synoptic_front_ood_wind_v4, generate_feasible_instance_v4
"""
import ctypes
import hashlib
import inspect
import math
import random
from pathlib import Path

import numpy as np

from independent_auditor import DEFAULT_PARAMS, leg_minutes_py

ROOT = Path(__file__).resolve().parents[1]

# ---------------------------------------------------------------------------
# Exact Constants from `native/alns_v4_types.h`
# ---------------------------------------------------------------------------
V4_PI = 3.14159265358979323846
V4_WIND_QUAD_STEPS = 6

V4_MAX_NODES = 512
V4_MAX_STATIONS = 24
V4_MAX_TRIPS_PER_DRONE = 64
V4_MAX_TRIP_LEN = 16
V4_BITWORDS = 8
V4_KNN_K = 16
V4_PHASES = 8
V4_POOL_CAP = 4096
V4_TABU_CAP = 64

V4_N_MODES = 4
V4_N_LOC = 7
V4_N_DESTROY = 10
V4_N_REPAIR = 8
V4_N_INTENSITY = 4
V4_N_ACCEPT = 4

V4_G_DIM = 52
V4_V_DIM = 12
V4_E_DIM = 4
V4_HIST_H = 6
V4_HIST_DIM = 14

V4_D_GRAPH = 24
V4_H_GRAPH = 4
V4_DK_GRAPH = 6
V4_FFN_GRAPH = 48
V4_N_GRAPH_LAYERS = 2
V4_D_GRU = 32
V4_D_FUSE = 128
V4_D_EMB = 16

V4_ACTOR_MAGIC = 0x56344143
V4_ACTOR_VERSION = 1
V4_ACTOR_EXPECTED_FLOATS = 114509
V4_DEBUG_LOGITS_DIM = 113

# Ablation / feature bitflags (`op_mask_flags`)
V4_FLAG_DISABLE_L5 = 1 << 0
V4_FLAG_DISABLE_R4 = 1 << 1
V4_FLAG_DISABLE_R8 = 1 << 2
V4_FLAG_NO_DR_COND = 1 << 3
V4_FLAG_OP_ONLY = 1 << 4
V4_FLAG_ZERO_BETA = 1 << 5
V4_FLAG_INIT_C123 = 1 << 6

# Solver modes for `alns_run_solver_c`
SOLVER_MODE_AUTHOR_C = 0
SOLVER_MODE_URS = 1
SOLVER_MODE_RW = 2
SOLVER_MODE_MAB = 3
SOLVER_MODE_RL_C = 4

_WIND_DOUBLE_FIELDS = (
    "w_syn_base",
    "w_syn_amp",
    "period_speed_min",
    "phase_speed",
    "theta0",
    "omega_rot",
    "theta_osc_amp",
    "period_theta_min",
    "vortex_amp",
    "L_x",
    "L_y",
    "center_x",
    "center_y",
    "vortex_omega",
    "gust_amp",
    "gust_seed",
    "w_cap",
    "shear_amp",
    "shear_angle",
    "shear_wavelength",
    "shear_drift_m_per_min",
    "front_amp",
    "front_angle",
    "front_x0",
    "front_speed_m_per_min",
    "front_width",
)


# ---------------------------------------------------------------------------
# Exact ctypes Structure Definitions (1:1 with `native/alns_v4_types.h`)
# ---------------------------------------------------------------------------
class CWindConfigV4(ctypes.Structure):
    _fields_ = [
        ("enabled", ctypes.c_int),
        ("w_syn_base", ctypes.c_double),
        ("w_syn_amp", ctypes.c_double),
        ("period_speed_min", ctypes.c_double),
        ("phase_speed", ctypes.c_double),
        ("theta0", ctypes.c_double),
        ("omega_rot", ctypes.c_double),
        ("theta_osc_amp", ctypes.c_double),
        ("period_theta_min", ctypes.c_double),
        ("vortex_amp", ctypes.c_double),
        ("L_x", ctypes.c_double),
        ("L_y", ctypes.c_double),
        ("center_x", ctypes.c_double),
        ("center_y", ctypes.c_double),
        ("vortex_omega", ctypes.c_double),
        ("gust_amp", ctypes.c_double),
        ("gust_seed", ctypes.c_double),
        ("w_cap", ctypes.c_double),
        ("shear_amp", ctypes.c_double),
        ("shear_angle", ctypes.c_double),
        ("shear_wavelength", ctypes.c_double),
        ("shear_drift_m_per_min", ctypes.c_double),
        ("front_amp", ctypes.c_double),
        ("front_angle", ctypes.c_double),
        ("front_x0", ctypes.c_double),
        ("front_speed_m_per_min", ctypes.c_double),
        ("front_width", ctypes.c_double),
    ]


class CEnvInstanceV4(ctypes.Structure):
    _fields_ = [
        ("n_targets", ctypes.c_int),
        ("n_stations", ctypes.c_int),
        ("target_ids", ctypes.c_int * V4_MAX_NODES),
        ("station_ids", ctypes.c_int * V4_MAX_STATIONS),
        ("x", ctypes.c_double * V4_MAX_NODES),
        ("y", ctypes.c_double * V4_MAX_NODES),
        ("svc_time", ctypes.c_double * V4_MAX_NODES),
        ("svc_energy", ctypes.c_double * V4_MAX_NODES),
        ("dist", (ctypes.c_double * V4_MAX_NODES) * V4_MAX_NODES),
        ("speed_m_per_min", ctypes.c_double),
        ("p1_flight", ctypes.c_double),
        ("small_bat", ctypes.c_double),
        ("large_bat", ctypes.c_double),
        ("small_rad", ctypes.c_double),
        ("large_rad", ctypes.c_double),
        ("small_dur", ctypes.c_double),
        ("large_dur", ctypes.c_double),
        ("small_st_cost", ctypes.c_double),
        ("large_st_cost", ctypes.c_double),
        ("small_dr_cost", ctypes.c_double),
        ("large_dr_cost", ctypes.c_double),
        ("time_cost", ctypes.c_double),
        ("wind", CWindConfigV4),
        ("knn_j", (ctypes.c_int * V4_KNN_K) * V4_MAX_NODES),
        ("knn_cnt", ctypes.c_int * V4_MAX_NODES),
        ("nn3_avg_dist", ctypes.c_double * V4_MAX_NODES),
    ]


class CALNSActionV4(ctypes.Structure):
    _fields_ = [
        ("mode", ctypes.c_int),
        ("loc_op", ctypes.c_int),
        ("destroy_op", ctypes.c_int),
        ("repair_op", ctypes.c_int),
        ("intensity", ctypes.c_int),
        ("accept_op", ctypes.c_int),
        ("ptr_s1", ctypes.c_int),
        ("ptr_s2", ctypes.c_int),
    ]


class CALNSObsV4(ctypes.Structure):
    _fields_ = [
        ("g", ctypes.c_float * V4_G_DIM),
        ("x_v", ctypes.c_float * (V4_MAX_STATIONS * V4_V_DIM)),
        ("x_e", ctypes.c_float * (V4_MAX_STATIONS * V4_MAX_STATIONS * V4_E_DIM)),
        ("hist", ctypes.c_float * (V4_HIST_H * V4_HIST_DIM)),
        ("mask_mode", ctypes.c_uint8 * V4_N_MODES),
        ("mask_loc", ctypes.c_uint8 * V4_N_LOC),
        ("mask_destroy", ctypes.c_uint8 * V4_N_DESTROY),
        ("mask_repair", ctypes.c_uint8 * V4_N_REPAIR),
        ("mask_intensity", ctypes.c_uint8 * V4_N_INTENSITY),
        ("mask_accept", ctypes.c_uint8 * V4_N_ACCEPT),
        ("mask_ptr1_loc", (ctypes.c_uint8 * V4_MAX_STATIONS) * V4_N_LOC),
        ("mask_ptr1_dr", ctypes.c_uint8 * V4_MAX_STATIONS),
        ("n_stations", ctypes.c_int),
        ("graph_dirty", ctypes.c_int),
    ]


class CALNSStepInfoV4(ctypes.Structure):
    _fields_ = [
        ("reward", ctypes.c_double),
        ("step_c_ms", ctypes.c_double),
        ("elapsed_ms", ctypes.c_double),
        ("cur_cost", ctypes.c_double),
        ("best_cost", ctypes.c_double),
        ("best_auc_cost", ctypes.c_double),
        ("accepted", ctypes.c_int),
        ("improved_cur", ctypes.c_int),
        ("new_best", ctypes.c_int),
        ("feasible", ctypes.c_int),
        ("done", ctypes.c_int),
    ]


class CALNSRunSummaryV4(ctypes.Structure):
    _fields_ = [
        ("init_cost", ctypes.c_double),
        ("best_cost", ctypes.c_double),
        ("best_fixed_cost", ctypes.c_double),
        ("best_flight_cost", ctypes.c_double),
        ("best_auc_cost", ctypes.c_double),
        ("elapsed_ms", ctypes.c_double),
        ("infer_total_ms", ctypes.c_double),
        ("total_steps", ctypes.c_int),
        ("mode_counts", ctypes.c_int * V4_N_MODES),
        ("loc_counts", ctypes.c_int * V4_N_LOC),
        ("destroy_counts", ctypes.c_int * V4_N_DESTROY),
        ("repair_counts", ctypes.c_int * V4_N_REPAIR),
        ("intensity_counts", ctypes.c_int * V4_N_INTENSITY),
        ("accept_counts", ctypes.c_int * V4_N_ACCEPT),
        ("anytime_best", ctypes.c_double * 10),
    ]


class CALNSSolverParamsV4(ctypes.Structure):
    _fields_ = [
        ("rw_sigma1", ctypes.c_double),
        ("rw_sigma2", ctypes.c_double),
        ("rw_sigma3", ctypes.c_double),
        ("rw_decay", ctypes.c_double),
        ("rw_segment", ctypes.c_int),
        ("mab_gamma", ctypes.c_double),
        ("mab_c_ucb", ctypes.c_double),
        ("beta_lr", ctypes.c_double),
        ("beta_decay", ctypes.c_double),
        ("beta_scale", ctypes.c_double),
        ("author_outer_iters", ctypes.c_int),
        ("author_local_iters", ctypes.c_int),
        ("author_alns_iters", ctypes.c_int),
    ]


def default_solver_params_v4(**overrides) -> CALNSSolverParamsV4:
    """Return a CALNSSolverParamsV4 populated with sensible defaults."""
    p = CALNSSolverParamsV4()
    defaults = {
        "rw_sigma1": 33.0,
        "rw_sigma2": 9.0,
        "rw_sigma3": 13.0,
        "rw_decay": 0.10,
        "rw_segment": 25,
        "mab_gamma": 0.95,
        "mab_c_ucb": 0.70,
        "beta_lr": 0.05,
        "beta_decay": 0.98,
        "beta_scale": 1.0,
        "author_outer_iters": 500,
        "author_local_iters": 500,
        "author_alns_iters": 270,
    }
    defaults.update(overrides)
    for k, v in defaults.items():
        setattr(p, k, v)
    return p


# ---------------------------------------------------------------------------
# Shared Library Loader
# ---------------------------------------------------------------------------
_LIB_V4 = None


def _find_alns_lib_v4() -> Path:
    for name in ("libalns_v4.so", "libalns_v4.dylib"):
        p = ROOT / "native" / name
        if p.exists():
            return p
    return ROOT / "native" / "libalns_v4.so"


def get_alns_lib_v4():
    """Load `native/libalns_v4.{so,dylib}` once and bind all exported C functions."""
    global _LIB_V4
    if _LIB_V4 is not None:
        return _LIB_V4

    lib_path = _find_alns_lib_v4()
    L = ctypes.CDLL(str(lib_path))

    # Core engine lifecycle & RL stepping
    L.alns_create_v4.argtypes = [
        ctypes.POINTER(CEnvInstanceV4),
        ctypes.c_uint64,
        ctypes.c_uint32,
    ]
    L.alns_create_v4.restype = ctypes.c_void_p

    L.alns_destroy_v4.argtypes = [ctypes.c_void_p]
    L.alns_destroy_v4.restype = None

    L.alns_reset_v4.argtypes = [
        ctypes.c_void_p,
        ctypes.c_uint64,
        ctypes.c_double,
        ctypes.c_int,
        ctypes.c_uint32,
    ]
    L.alns_reset_v4.restype = ctypes.c_int

    L.alns_get_obs_v4.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(CALNSObsV4),
    ]
    L.alns_get_obs_v4.restype = None

    L.alns_step_v4.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(CALNSActionV4),
        ctypes.POINTER(CALNSStepInfoV4),
    ]
    L.alns_step_v4.restype = ctypes.c_int

    L.alns_export_best_v4.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_int),
        ctypes.POINTER(ctypes.c_int),
        ctypes.POINTER(ctypes.c_int),
        ctypes.POINTER(ctypes.c_int),
    ]
    L.alns_export_best_v4.restype = None

    L.alns_get_summary_v4.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(CALNSRunSummaryV4),
    ]
    L.alns_get_summary_v4.restype = None

    # Pure-C frozen actor & equal-wall-clock batch runner
    L.alns_load_actor_c.argtypes = [ctypes.c_char_p]
    L.alns_load_actor_c.restype = ctypes.c_void_p

    L.alns_free_actor_c.argtypes = [ctypes.c_void_p]
    L.alns_free_actor_c.restype = None

    L.alns_actor_debug_logits_c.argtypes = [
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.POINTER(CALNSObsV4),
        ctypes.POINTER(CALNSActionV4),
        ctypes.POINTER(ctypes.c_float),
    ]
    L.alns_actor_debug_logits_c.restype = None

    L.alns_run_solver_c.argtypes = [
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.c_void_p,
        ctypes.POINTER(CALNSSolverParamsV4),
        ctypes.c_double,
        ctypes.c_int,
        ctypes.POINTER(CALNSRunSummaryV4),
    ]
    L.alns_run_solver_c.restype = None

    # Unit-test direct operator & uniform-wind probes
    L.alns_test_single_op_v4.argtypes = [
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.POINTER(ctypes.c_double),
    ]
    L.alns_test_single_op_v4.restype = ctypes.c_int

    L.alns_test_uniform_wind_loop_v4.argtypes = [
        ctypes.POINTER(CEnvInstanceV4),
        ctypes.c_int,
        ctypes.POINTER(ctypes.c_int),
        ctypes.c_int,
    ]
    L.alns_test_uniform_wind_loop_v4.restype = ctypes.c_double

    _LIB_V4 = L
    return _LIB_V4


class CActorHandleV4:
    """RAII handle for a loaded pure-C frozen actor (`ALNSActorC *`)."""

    def __init__(self, bin_path):
        self.lib = get_alns_lib_v4()
        self.path = str(bin_path)
        self.ptr = self.lib.alns_load_actor_c(self.path.encode("utf-8"))
        if not self.ptr:
            raise RuntimeError(f"Failed to load C actor binary from {self.path}")

    def close(self):
        if getattr(self, "ptr", None):
            self.lib.alns_free_actor_c(self.ptr)
            self.ptr = None

    def __del__(self):
        try:
            self.close()
        except Exception:
            pass

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        self.close()
        return False


# ---------------------------------------------------------------------------
# Helpers: Build CEnvInstanceV4, Convert Obs/Action/Summary
# ---------------------------------------------------------------------------
def populate_wind_struct_v4(w_struct: CWindConfigV4, wind_dict: dict):
    w_struct.enabled = 1 if (wind_dict and wind_dict.get("enabled", False)) else 0
    src = wind_dict or {}
    for k in _WIND_DOUBLE_FIELDS:
        setattr(w_struct, k, float(src.get(k, 0.0)))
    # Ensure safe positive wavelengths/periods/widths even if omitted
    if w_struct.period_speed_min <= 0.0:
        w_struct.period_speed_min = 120.0
    if w_struct.period_theta_min <= 0.0:
        w_struct.period_theta_min = 120.0
    if w_struct.L_x <= 0.0:
        w_struct.L_x = 10000.0
    if w_struct.L_y <= 0.0:
        w_struct.L_y = 10000.0
    if w_struct.shear_wavelength <= 0.0:
        w_struct.shear_wavelength = 6000.0
    if w_struct.front_width <= 0.0:
        w_struct.front_width = 2200.0


def build_c_instance_v4(raw_ins: dict, wind_dict: dict = None) -> CEnvInstanceV4:
    """Populate a `CEnvInstanceV4` from `raw_ins` and `wind_dict`."""
    c = CEnvInstanceV4()
    t_list = sorted(raw_ins["targets"].values(), key=lambda z: z["id"])
    s_list = list(raw_ins["stations"])
    n_targets = len(t_list)
    n_stations = len(s_list)

    max_id = 0
    for nd in t_list + s_list:
        if nd["id"] > max_id:
            max_id = nd["id"]
    if max_id >= V4_MAX_NODES:
        raise ValueError(f"Node id {max_id} >= V4_MAX_NODES ({V4_MAX_NODES})")
    if n_stations > V4_MAX_STATIONS:
        raise ValueError(f"n_stations {n_stations} > V4_MAX_STATIONS ({V4_MAX_STATIONS})")

    c.n_targets = n_targets
    c.n_stations = n_stations
    for i, t in enumerate(t_list):
        c.target_ids[i] = int(t["id"])
    for i, s in enumerate(s_list):
        c.station_ids[i] = int(s["id"])

    all_nodes = t_list + s_list
    for nd in all_nodes:
        nid = int(nd["id"])
        c.x[nid] = float(nd["x"])
        c.y[nid] = float(nd["y"])
        c.svc_time[nid] = float(nd["service"])
        c.svc_energy[nid] = float(nd["energy"])

    for a in all_nodes:
        ai = int(a["id"])
        ax, ay = float(a["x"]), float(a["y"])
        for b in all_nodes:
            bi = int(b["id"])
            c.dist[ai][bi] = math.sqrt((ax - float(b["x"])) ** 2 + (ay - float(b["y"])) ** 2)

    c.speed_m_per_min = float(DEFAULT_PARAMS["speed"])
    c.p1_flight = float(DEFAULT_PARAMS["flight_energy"])
    c.small_bat = float(DEFAULT_PARAMS["small_battery"])
    c.large_bat = float(DEFAULT_PARAMS["large_battery"])
    c.small_rad = float(DEFAULT_PARAMS["small_radius"])
    c.large_rad = float(DEFAULT_PARAMS["large_radius"])
    c.small_dur = float(DEFAULT_PARAMS["small_duration"])
    c.large_dur = float(DEFAULT_PARAMS["large_duration"])
    c.small_st_cost = float(DEFAULT_PARAMS["small_station_cost"])
    c.large_st_cost = float(DEFAULT_PARAMS["large_station_cost"])
    c.small_dr_cost = float(DEFAULT_PARAMS["small_drone_cost"])
    c.large_dr_cost = float(DEFAULT_PARAMS["large_drone_cost"])
    c.time_cost = float(DEFAULT_PARAMS["time_cost"])

    populate_wind_struct_v4(c.wind, wind_dict if wind_dict is not None else make_calm_wind_v4())
    return c


def obs_struct_to_dict(c_obs: CALNSObsV4) -> dict:
    """Convert `CALNSObsV4` into a clean dictionary of numpy arrays.

    Matches `native/alns_actor_c.h` exact stride contract:
      - `x_v`: `[V4_MAX_STATIONS, 12]` (valid rows `0..S-1`)
      - `x_e`: `[V4_MAX_STATIONS, V4_MAX_STATIONS, 4]` (fixed stride 24 on both axes)
      - `hist`: `[6, 14]` oldest (0) to newest (5)
    """
    S = int(c_obs.n_stations)
    g = np.ctypeslib.as_array(c_obs.g).copy()
    x_v_full = np.ctypeslib.as_array(c_obs.x_v).reshape(V4_MAX_STATIONS, V4_V_DIM)
    x_v = x_v_full[:S, :].copy()
    x_e_full = np.ctypeslib.as_array(c_obs.x_e).reshape(
        V4_MAX_STATIONS, V4_MAX_STATIONS, V4_E_DIM
    )
    x_e = x_e_full[:S, :S, :].copy()
    hist = np.ctypeslib.as_array(c_obs.hist).reshape(V4_HIST_H, V4_HIST_DIM).copy()

    mask_ptr1_loc_full = np.ctypeslib.as_array(c_obs.mask_ptr1_loc)
    mask_ptr1_loc = mask_ptr1_loc_full[:, :S].copy()
    mask_ptr1_dr = np.ctypeslib.as_array(c_obs.mask_ptr1_dr)[:S].copy()

    return {
        "g": g,
        "x_v": x_v,
        "x_e": x_e,
        "hist": hist,
        "mask_mode": np.ctypeslib.as_array(c_obs.mask_mode).copy(),
        "mask_loc": np.ctypeslib.as_array(c_obs.mask_loc).copy(),
        "mask_destroy": np.ctypeslib.as_array(c_obs.mask_destroy).copy(),
        "mask_repair": np.ctypeslib.as_array(c_obs.mask_repair).copy(),
        "mask_intensity": np.ctypeslib.as_array(c_obs.mask_intensity).copy(),
        "mask_accept": np.ctypeslib.as_array(c_obs.mask_accept).copy(),
        "mask_ptr1_loc": mask_ptr1_loc,
        "mask_ptr1_dr": mask_ptr1_dr,
        "n_stations": S,
        "graph_dirty": int(c_obs.graph_dirty),
    }


def obs_dict_to_struct(obs_dict: dict, out: CALNSObsV4 = None) -> CALNSObsV4:
    """Pack a Python obs dict back into `CALNSObsV4` with exact fixed stride 24."""
    c_obs = out if out is not None else CALNSObsV4()
    ctypes.memset(ctypes.byref(c_obs), 0, ctypes.sizeof(CALNSObsV4))
    S = int(obs_dict["n_stations"])
    c_obs.n_stations = S
    c_obs.graph_dirty = int(obs_dict.get("graph_dirty", 1))

    np.ctypeslib.as_array(c_obs.g)[:] = np.asarray(obs_dict["g"], dtype=np.float32)
    xv_view = np.ctypeslib.as_array(c_obs.x_v).reshape(V4_MAX_STATIONS, V4_V_DIM)
    xv_view[:S, :] = np.asarray(obs_dict["x_v"], dtype=np.float32)[:S, :]
    xe_view = np.ctypeslib.as_array(c_obs.x_e).reshape(
        V4_MAX_STATIONS, V4_MAX_STATIONS, V4_E_DIM
    )
    xe_view[:S, :S, :] = np.asarray(obs_dict["x_e"], dtype=np.float32)[:S, :S, :]
    np.ctypeslib.as_array(c_obs.hist).reshape(V4_HIST_H, V4_HIST_DIM)[:] = np.asarray(
        obs_dict["hist"], dtype=np.float32
    )

    np.ctypeslib.as_array(c_obs.mask_mode)[:] = np.asarray(obs_dict["mask_mode"], dtype=np.uint8)
    np.ctypeslib.as_array(c_obs.mask_loc)[:] = np.asarray(obs_dict["mask_loc"], dtype=np.uint8)
    np.ctypeslib.as_array(c_obs.mask_destroy)[:] = np.asarray(
        obs_dict["mask_destroy"], dtype=np.uint8
    )
    np.ctypeslib.as_array(c_obs.mask_repair)[:] = np.asarray(
        obs_dict["mask_repair"], dtype=np.uint8
    )
    np.ctypeslib.as_array(c_obs.mask_intensity)[:] = np.asarray(
        obs_dict["mask_intensity"], dtype=np.uint8
    )
    np.ctypeslib.as_array(c_obs.mask_accept)[:] = np.asarray(
        obs_dict["mask_accept"], dtype=np.uint8
    )
    p1l = np.ctypeslib.as_array(c_obs.mask_ptr1_loc)
    p1l[:, :S] = np.asarray(obs_dict["mask_ptr1_loc"], dtype=np.uint8)[:, :S]
    p1d = np.ctypeslib.as_array(c_obs.mask_ptr1_dr)
    p1d[:S] = np.asarray(obs_dict["mask_ptr1_dr"], dtype=np.uint8)[:S]
    return c_obs


def action_dict_to_struct(action_dict: dict, out: CALNSActionV4 = None) -> CALNSActionV4:
    act = out if out is not None else CALNSActionV4()
    act.mode = int(action_dict.get("mode", 1))
    act.loc_op = int(action_dict.get("loc_op", 0))
    act.destroy_op = int(action_dict.get("destroy_op", 0))
    act.repair_op = int(action_dict.get("repair_op", 0))
    act.intensity = int(action_dict.get("intensity", 0))
    act.accept_op = int(action_dict.get("accept_op", 0))
    act.ptr_s1 = int(action_dict.get("ptr_s1", -1))
    act.ptr_s2 = int(action_dict.get("ptr_s2", -1))
    return act


def summary_struct_to_dict(c_sum: CALNSRunSummaryV4) -> dict:
    return {
        "init_cost": float(c_sum.init_cost),
        "best_cost": float(c_sum.best_cost),
        "best_fixed_cost": float(c_sum.best_fixed_cost),
        "best_flight_cost": float(c_sum.best_flight_cost),
        "best_auc_cost": float(c_sum.best_auc_cost),
        "elapsed_ms": float(c_sum.elapsed_ms),
        "infer_total_ms": float(c_sum.infer_total_ms),
        "total_steps": int(c_sum.total_steps),
        "mode_counts": [int(c_sum.mode_counts[i]) for i in range(V4_N_MODES)],
        "loc_counts": [int(c_sum.loc_counts[i]) for i in range(V4_N_LOC)],
        "destroy_counts": [int(c_sum.destroy_counts[i]) for i in range(V4_N_DESTROY)],
        "repair_counts": [int(c_sum.repair_counts[i]) for i in range(V4_N_REPAIR)],
        "intensity_counts": [int(c_sum.intensity_counts[i]) for i in range(V4_N_INTENSITY)],
        "accept_counts": [int(c_sum.accept_counts[i]) for i in range(V4_N_ACCEPT)],
        "anytime_best": [float(c_sum.anytime_best[i]) for i in range(10)],
    }


# ---------------------------------------------------------------------------
# Stateful Python Wrapper: ALNSEnvV4
# ---------------------------------------------------------------------------
class ALNSEnvV4:
    """Zero-allocation ctypes wrapper around `ALNSEngineV4` in `libalns_v4`."""

    def __init__(self, raw_ins: dict, wind_dict: dict = None, seed: int = 0, op_mask_flags: int = 0):
        self.lib = get_alns_lib_v4()
        self.raw = raw_ins
        self.name = raw_ins.get("name", "unnamed")
        self.wind_dict = dict(wind_dict) if wind_dict is not None else make_calm_wind_v4()
        self.op_mask_flags = int(op_mask_flags)

        self.c_ins = build_c_instance_v4(raw_ins, self.wind_dict)
        self.n_targets = int(self.c_ins.n_targets)
        self.n_stations = int(self.c_ins.n_stations)

        self.ptr = self.lib.alns_create_v4(
            ctypes.byref(self.c_ins),
            ctypes.c_uint64(seed),
            ctypes.c_uint32(self.op_mask_flags),
        )
        if not self.ptr:
            raise RuntimeError("alns_create_v4 returned NULL")

        # Pre-allocated reusable structs & export buffers
        self._c_obs = CALNSObsV4()
        self._c_act = CALNSActionV4()
        self._c_info = CALNSStepInfoV4()
        self._c_sum = CALNSRunSummaryV4()

        self._exp_st = (ctypes.c_int * V4_MAX_STATIONS)()
        self._exp_ntrips = (ctypes.c_int * (V4_MAX_STATIONS * 2))()
        self._exp_tlens = (ctypes.c_int * (V4_MAX_STATIONS * 2 * V4_MAX_TRIPS_PER_DRONE))()
        self._exp_trips = (
            ctypes.c_int * (V4_MAX_STATIONS * 2 * V4_MAX_TRIPS_PER_DRONE * V4_MAX_TRIP_LEN)
        )()

    def close(self):
        if getattr(self, "ptr", None):
            self.lib.alns_destroy_v4(self.ptr)
            self.ptr = None

    def __del__(self):
        try:
            self.close()
        except Exception:
            pass

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        self.close()
        return False

    def get_obs(self) -> dict:
        self.lib.alns_get_obs_v4(self.ptr, ctypes.byref(self._c_obs))
        return obs_struct_to_dict(self._c_obs)

    def reset(
        self,
        seed: int = 0,
        budget_ms: float = 1500.0,
        max_steps: int = 1200,
        op_mask_flags: int = None,
    ) -> dict:
        if op_mask_flags is not None:
            self.op_mask_flags = int(op_mask_flags)
        rc = self.lib.alns_reset_v4(
            self.ptr,
            ctypes.c_uint64(seed),
            ctypes.c_double(budget_ms),
            ctypes.c_int(max_steps),
            ctypes.c_uint32(self.op_mask_flags),
        )
        if rc < 0:
            raise RuntimeError(f"alns_reset_v4 failed with code {rc}")
        return self.get_obs()

    def step(self, action_dict: dict):
        action_dict_to_struct(action_dict, self._c_act)
        self.lib.alns_step_v4(self.ptr, ctypes.byref(self._c_act), ctypes.byref(self._c_info))
        obs = self.get_obs()
        info = {
            "reward": float(self._c_info.reward),
            "step_c_ms": float(self._c_info.step_c_ms),
            "elapsed_ms": float(self._c_info.elapsed_ms),
            "cur_cost": float(self._c_info.cur_cost),
            "best_cost": float(self._c_info.best_cost),
            "best_auc_cost": float(self._c_info.best_auc_cost),
            "accepted": bool(self._c_info.accepted),
            "improved_cur": bool(self._c_info.improved_cur),
            "new_best": bool(self._c_info.new_best),
            "feasible": bool(self._c_info.feasible),
            "done": bool(self._c_info.done),
        }
        return obs, info["reward"], info["done"], info

    def export_best_solution(self) -> dict:
        """
        Export best solution in exact format accepted by
        `independent_auditor.audit_solution_zero_tol`:
            {"station_types": [...], "routes": [[[...], [...]], ...]}
        """
        self.lib.alns_export_best_v4(
            self.ptr,
            self._exp_st,
            self._exp_ntrips,
            self._exp_tlens,
            self._exp_trips,
        )
        S = self.n_stations
        station_types = [int(self._exp_st[s]) for s in range(S)]
        routes = []
        for s in range(S):
            st_routes = [[], []]
            for di in (0, 1):
                sd_idx = s * 2 + di
                nt = int(self._exp_ntrips[sd_idx])
                base_len = sd_idx * V4_MAX_TRIPS_PER_DRONE
                for tr in range(nt):
                    L = int(self._exp_tlens[base_len + tr])
                    if L <= 0:
                        continue
                    base_trip = (base_len + tr) * V4_MAX_TRIP_LEN
                    st_routes[di].append([int(self._exp_trips[base_trip + k]) for k in range(L)])
            routes.append(st_routes)
        return {"station_types": station_types, "routes": routes}

    def get_summary(self) -> dict:
        self.lib.alns_get_summary_v4(self.ptr, ctypes.byref(self._c_sum))
        return summary_struct_to_dict(self._c_sum)

    def run_solver_c(
        self,
        solver_mode: int,
        actor_ptr=None,
        params: CALNSSolverParamsV4 = None,
        budget_ms: float = 10000.0,
        max_steps: int = 1000000,
    ):
        """
        Run a pure-C solver mode inside `libalns_v4` under equal wall-clock budget.
        Returns `(best_sol_dict, summary_dict)`.
        """
        if isinstance(actor_ptr, CActorHandleV4):
            a_ptr = actor_ptr.ptr
        else:
            a_ptr = actor_ptr if actor_ptr else None

        p_struct = params if params is not None else default_solver_params_v4()
        self.lib.alns_run_solver_c(
            self.ptr,
            ctypes.c_int(solver_mode),
            a_ptr,
            ctypes.byref(p_struct),
            ctypes.c_double(budget_ms),
            ctypes.c_int(max_steps),
            ctypes.byref(self._c_sum),
        )
        best_sol = self.export_best_solution()
        summary = summary_struct_to_dict(self._c_sum)
        return best_sol, summary

    def test_single_op(self, tier: int, op_id: int, q_nodes: int = 8):
        """Direct unit-test probe into `alns_test_single_op_v4`. Returns `(rc, elapsed_ms)`."""
        out_ms = ctypes.c_double(0.0)
        rc = self.lib.alns_test_single_op_v4(
            self.ptr,
            ctypes.c_int(tier),
            ctypes.c_int(op_id),
            ctypes.c_int(q_nodes),
            ctypes.byref(out_ms),
        )
        return int(rc), float(out_ms.value)

    def test_uniform_wind_loop(self, st_idx: int, trip: list) -> float:
        """Direct unit-test probe for uniform-wind closed-loop energy/time."""
        L = len(trip)
        arr = (ctypes.c_int * max(L, 1))(*trip)
        return float(
            self.lib.alns_test_uniform_wind_loop_v4(
                ctypes.byref(self.c_ins),
                ctypes.c_int(st_idx),
                arr,
                ctypes.c_int(L),
            )
        )


# ---------------------------------------------------------------------------
# Wind Regime & Non-Vortex OOD Generators
# ---------------------------------------------------------------------------
def make_calm_wind_v4() -> dict:
    """Zero-wind calm-air configuration (backward-compatible with Liu et al.)."""
    return {
        "enabled": False,
        "w_syn_base": 0.0,
        "w_syn_amp": 0.0,
        "period_speed_min": 120.0,
        "phase_speed": 0.0,
        "theta0": 0.0,
        "omega_rot": 0.0,
        "theta_osc_amp": 0.0,
        "period_theta_min": 120.0,
        "vortex_amp": 0.0,
        "L_x": 10000.0,
        "L_y": 10000.0,
        "center_x": 8000.0,
        "center_y": 8000.0,
        "vortex_omega": 0.0,
        "gust_amp": 0.0,
        "gust_seed": 0.0,
        "w_cap": 6.8,
        "shear_amp": 0.0,
        "shear_angle": 0.0,
        "shear_wavelength": 6000.0,
        "shear_drift_m_per_min": 0.0,
        "front_amp": 0.0,
        "front_angle": 0.0,
        "front_x0": 6000.0,
        "front_speed_m_per_min": 0.0,
        "front_width": 2200.0,
    }


def make_wdyn_wind_v4(seed: int = 0, area_size: float = 16000.0) -> dict:
    """Matches existing `W_dyn` spatiotemporal cellular-vortex wind regime bit-for-bit."""
    rng = random.Random(f"WIND_CFG|W_dyn|{seed}")
    theta0 = rng.uniform(0.0, 2.0 * V4_PI)
    phase_s = rng.uniform(0.0, 2.0 * V4_PI)
    rot_sign = 1.0 if (seed % 2 == 0) else -1.0
    return {
        "enabled": True,
        "w_syn_base": 3.8,
        "w_syn_amp": 1.5,
        "period_speed_min": 90.0,
        "phase_speed": phase_s,
        "theta0": theta0,
        "omega_rot": rot_sign * (2.0 * V4_PI / 115.0),
        "theta_osc_amp": 0.35,
        "period_theta_min": 80.0,
        "vortex_amp": 4.2,
        "L_x": area_size * 0.50,
        "L_y": area_size * 0.50,
        "center_x": area_size * 0.5,
        "center_y": area_size * 0.5,
        "vortex_omega": 2.0 * V4_PI / 150.0,
        "gust_amp": 0.0,
        "gust_seed": float(seed % 97) * 0.73 + 1.1,
        "w_cap": 6.8,
        "shear_amp": 0.0,
        "shear_angle": 0.0,
        "shear_wavelength": 6000.0,
        "shear_drift_m_per_min": 0.0,
        "front_amp": 0.0,
        "front_angle": 0.0,
        "front_x0": 6000.0,
        "front_speed_m_per_min": 0.0,
        "front_width": 2200.0,
    }


def make_operational_bft34_wind_v4(base_wdyn: dict) -> dict:
    """
    Operational Beaufort 3-4 cruise wind (~4.6 m/s mean, cap 8.0 m/s):
    scales `w_syn_base`, `w_syn_amp`, `vortex_amp` of `base_wdyn` by 1.30x.
    """
    w = dict(make_calm_wind_v4())
    w.update(base_wdyn)
    w["enabled"] = True
    w["w_syn_base"] = float(w["w_syn_base"]) * 1.30
    w["w_syn_amp"] = float(w["w_syn_amp"]) * 1.30
    w["vortex_amp"] = float(w["vortex_amp"]) * 1.30
    w["w_cap"] = 8.0
    return w


def make_severe_bft56_wind_v4(base_wdyn: dict) -> dict:
    """
    Severe Beaufort 5-6 gust stress-test (~5.5 m/s mean, cap 10.5 m/s):
    scales `w_syn_base`, `w_syn_amp`, `vortex_amp` of `base_wdyn` by 1.55x.
    """
    w = dict(make_calm_wind_v4())
    w.update(base_wdyn)
    w["enabled"] = True
    w["w_syn_base"] = float(w["w_syn_base"]) * 1.55
    w["w_syn_amp"] = float(w["w_syn_amp"]) * 1.55
    w["vortex_amp"] = float(w["vortex_amp"]) * 1.55
    w["w_cap"] = 10.5
    return w


def make_shear_jet_ood_wind_v4(seed: int = 0, area_size: float = 16000.0) -> dict:
    """
    Pure non-vortex Shear-Jet OOD wind field:
      vortex_amp = 0.0, front_amp = 0.0, shear_amp in [3.2, 4.2] m/s, w_cap = 8.5 m/s.
    """
    rng = random.Random(f"WIND_CFG|W_shear_ood|{seed}")
    theta0 = rng.uniform(0.0, 2.0 * V4_PI)
    phase_s = rng.uniform(0.0, 2.0 * V4_PI)
    rot_sign = 1.0 if (seed % 2 == 0) else -1.0
    drift_sign = 1.0 if ((seed // 2) % 2 == 0) else -1.0
    return {
        "enabled": True,
        "w_syn_base": rng.uniform(2.6, 3.4),
        "w_syn_amp": rng.uniform(0.9, 1.3),
        "period_speed_min": rng.uniform(80.0, 115.0),
        "phase_speed": phase_s,
        "theta0": theta0,
        "omega_rot": rot_sign * (2.0 * V4_PI / rng.uniform(120.0, 170.0)),
        "theta_osc_amp": rng.uniform(0.20, 0.35),
        "period_theta_min": rng.uniform(75.0, 110.0),
        "vortex_amp": 0.0,
        "L_x": area_size * 0.50,
        "L_y": area_size * 0.50,
        "center_x": area_size * 0.5,
        "center_y": area_size * 0.5,
        "vortex_omega": 0.0,
        "gust_amp": rng.uniform(0.0, 0.4),
        "gust_seed": float(seed % 97) * 0.61 + 2.3,
        "w_cap": 8.5,
        "shear_amp": rng.uniform(3.2, 4.2),
        "shear_angle": rng.uniform(0.0, 2.0 * V4_PI),
        "shear_wavelength": rng.uniform(0.35 * area_size, 0.55 * area_size),
        "shear_drift_m_per_min": drift_sign * rng.uniform(18.0, 34.0),
        "front_amp": 0.0,
        "front_angle": 0.0,
        "front_x0": 6000.0,
        "front_speed_m_per_min": 0.0,
        "front_width": 2200.0,
    }


def make_synoptic_front_ood_wind_v4(seed: int = 0, area_size: float = 16000.0) -> dict:
    """
    Pure non-vortex Moving Synoptic-Front OOD wind field:
      vortex_amp = 0.0, shear_amp = 0.0, front_amp in [3.2, 4.2] m/s, w_cap = 8.5 m/s.
    """
    rng = random.Random(f"WIND_CFG|W_front_ood|{seed}")
    theta0 = rng.uniform(0.0, 2.0 * V4_PI)
    phase_s = rng.uniform(0.0, 2.0 * V4_PI)
    rot_sign = 1.0 if (seed % 2 == 0) else -1.0
    front_angle = rng.uniform(0.0, 2.0 * V4_PI)
    ca, sa = math.cos(front_angle), math.sin(front_angle)
    s_center = 0.5 * area_size * (ca + sa)
    front_x0 = s_center - rng.uniform(0.28, 0.42) * area_size
    front_speed = rng.uniform(26.0, 44.0)
    return {
        "enabled": True,
        "w_syn_base": rng.uniform(2.5, 3.3),
        "w_syn_amp": rng.uniform(0.8, 1.2),
        "period_speed_min": rng.uniform(85.0, 120.0),
        "phase_speed": phase_s,
        "theta0": theta0,
        "omega_rot": rot_sign * (2.0 * V4_PI / rng.uniform(130.0, 180.0)),
        "theta_osc_amp": rng.uniform(0.15, 0.30),
        "period_theta_min": rng.uniform(80.0, 115.0),
        "vortex_amp": 0.0,
        "L_x": area_size * 0.50,
        "L_y": area_size * 0.50,
        "center_x": area_size * 0.5,
        "center_y": area_size * 0.5,
        "vortex_omega": 0.0,
        "gust_amp": rng.uniform(0.0, 0.4),
        "gust_seed": float(seed % 97) * 0.89 + 3.7,
        "w_cap": 8.5,
        "shear_amp": 0.0,
        "shear_angle": 0.0,
        "shear_wavelength": 6000.0,
        "shear_drift_m_per_min": 0.0,
        "front_amp": rng.uniform(3.2, 4.2),
        "front_angle": front_angle,
        "front_x0": front_x0,
        "front_speed_m_per_min": front_speed,
        "front_width": rng.uniform(1600.0, 2600.0),
    }


def _target_sortie_feasible_across_horizon(
    tx: float,
    ty: float,
    stations_xy: list,
    wind_dict: dict,
    svc_time: float = 10.0,
    svc_energy: float = 0.2,
    check_epochs=(0.0, 45.0, 90.0, 135.0, 180.0, 240.0, 300.0, 360.0, 420.0, 480.0, 540.0),
) -> bool:
    """
    Verify target (tx, ty) has at least one station within DABS radius (5000 m)
    whose single-target round-trip sortie energy <= large_battery (1.00) across
    all checked mission epochs (and also <= small_battery if within 4000 m when no DABS needed).
    """
    p = DEFAULT_PARAMS
    speed = p["speed"]
    p1 = p["flight_energy"]
    large_rad = p["large_radius"]
    large_bat = p["large_battery"]
    margin = 1e-6

    for sx, sy in stations_xy:
        d = math.hypot(tx - sx, ty - sy)
        if d > large_rad - 1.0:
            continue
        if not wind_dict or not wind_dict.get("enabled", False):
            # Calm-air exact check
            e_calm = (2.0 * d / speed) * p1 + svc_energy
            if e_calm <= large_bat - margin:
                return True
            continue

        all_ok = True
        for t0 in check_epochs:
            dt_go = leg_minutes_py(sx, sy, tx, ty, t0, wind_dict, speed)
            if dt_go >= 1e9:
                all_ok = False
                break
            dt_ret = leg_minutes_py(tx, ty, sx, sy, t0 + dt_go + svc_time, wind_dict, speed)
            if dt_ret >= 1e9:
                all_ok = False
                break
            e_tot = (dt_go + dt_ret) * p1 + svc_energy
            if e_tot > large_bat - margin:
                all_ok = False
                break
        if all_ok:
            return True
    return False


def verify_instance_single_sortie_feasible(raw_ins: dict, wind_dict: dict) -> tuple:
    """
    Verify every target in `raw_ins` is single-target round-trip feasible under `wind_dict`
    across the full mission horizon. Returns `(all_ok: bool, bad_target_ids: list)`.
    """
    stations_xy = [(float(s["x"]), float(s["y"])) for s in raw_ins["stations"]]
    bad = []
    for tid, tg in raw_ins["targets"].items():
        ok = _target_sortie_feasible_across_horizon(
            float(tg["x"]),
            float(tg["y"]),
            stations_xy,
            wind_dict,
            svc_time=float(tg["service"]),
            svc_energy=float(tg["energy"]),
        )
        if not ok:
            bad.append(int(tid))
    return (len(bad) == 0), bad


def _resolve_wind_maker(wind_maker, seed: int, area_size: float) -> dict:
    if wind_maker is None:
        return make_calm_wind_v4()
    if isinstance(wind_maker, dict):
        w = dict(make_calm_wind_v4())
        w.update(wind_maker)
        return w
    if callable(wind_maker):
        sig = inspect.signature(wind_maker)
        params = [
            p
            for p in sig.parameters.values()
            if p.kind in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)
        ]
        if len(params) == 0:
            return wind_maker()
        if len(params) == 1:
            return wind_maker(seed)
        return wind_maker(seed, area_size)
    raise TypeError(f"Unsupported wind_maker type: {type(wind_maker)}")


def generate_feasible_instance_v4(
    n_stations: int,
    n_targets: int,
    seed: int,
    wind_maker=None,
    area_size: float = None,
    write_txt_path=None,
):
    """
    Generate a Liu et al. (EJOR 2026 §5.1) compliant synthetic map AND guarantee
    every target has at least one covering station where single-target round-trip
    energy <= bat_cap across the mission horizon (rejecting/re-sampling any outlier
    target so zero strawman infeasibility occurs).

    Returns:
        `(raw_ins, wind_dict)` where `raw_ins` has keys
        `name, sha256, targets, stations, area_size, wind_dict`.
    """
    rng = random.Random(seed)
    if area_size is None:
        if n_targets <= 80:
            area_size = 14000.0
        elif n_targets <= 100:
            area_size = 15000.0
        elif n_targets <= 130:
            area_size = 16000.0
        elif n_targets <= 160:
            area_size = 17500.0
        elif n_targets <= 200:
            area_size = 19500.0
        else:
            area_size = 21500.0

    wind_dict = _resolve_wind_maker(wind_maker, seed, area_size)

    margin = 1200.0
    stations = []
    attempts = 0
    while len(stations) < n_stations:
        attempts += 1
        if attempts > 50000:
            stations = []
            attempts = 0
        sx = rng.uniform(margin, area_size - margin)
        sy = rng.uniform(margin, area_size - margin)
        if all(math.hypot(sx - ox, sy - oy) > 2050.0 for ox, oy in stations):
            stations.append((sx, sy))

    targets = []
    t_attempts = 0
    while len(targets) < n_targets:
        t_attempts += 1
        if t_attempts > 400000:
            raise RuntimeError(
                f"Could not place {n_targets} wind-feasible targets for S={n_stations}, seed={seed}"
            )
        if rng.random() < 0.70:
            cx, cy = stations[rng.randrange(n_stations)]
            r = rng.uniform(550.0, 4650.0)
            ang = rng.uniform(0.0, 2.0 * V4_PI)
            tx = cx + r * math.cos(ang)
            ty = cy + r * math.sin(ang)
            if not (100.0 <= tx <= area_size - 100.0 and 100.0 <= ty <= area_size - 100.0):
                continue
        else:
            tx = rng.uniform(100.0, area_size - 100.0)
            ty = rng.uniform(100.0, area_size - 100.0)

        nearest_st = min(math.hypot(tx - sx, ty - sy) for sx, sy in stations)
        if nearest_st > 4850.0:
            continue
        if any(math.hypot(tx - ox, ty - oy) < 205.0 for ox, oy in targets):
            continue
        # Pre-verify single-target round-trip feasibility across full horizon
        if not _target_sortie_feasible_across_horizon(
            round(tx, 4), round(ty, 4), [(round(sx, 4), round(sy, 4)) for sx, sy in stations], wind_dict
        ):
            continue
        targets.append((round(tx, 4), round(ty, 4)))

    stations_rounded = [(round(sx, 4), round(sy, 4)) for sx, sy in stations]

    lines = ["CUST_NO          XCOORD           YCOORD           SERVICE_ENERGY   SERVICE_TIME"]
    t_dict = {}
    for idx, (tx, ty) in enumerate(targets, start=1):
        lines.append(f"{idx:<16d} {tx:<16.4f} {ty:<16.4f} {0.2000:<16.4f} {10.0000:<16.4f}")
        t_dict[idx] = {"id": idx, "x": tx, "y": ty, "energy": 0.2, "service": 10.0}
    s_list = []
    for jdx, (sx, sy) in enumerate(stations_rounded, start=n_targets + 1):
        lines.append(f"{jdx:<16d} {sx:<16.4f} {sy:<16.4f} {0.0000:<16.4f} {0.0000:<16.4f}")
        s_list.append({"id": jdx, "x": sx, "y": sy, "energy": 0.0, "service": 0.0})

    txt_bytes = ("\n".join(lines) + "\n").encode("utf-8")
    if write_txt_path is not None:
        Path(write_txt_path).parent.mkdir(parents=True, exist_ok=True)
        Path(write_txt_path).write_bytes(txt_bytes)
    sha = hashlib.sha256(txt_bytes).hexdigest()
    raw_ins = {
        "name": f"v4_syn_{n_stations}_{n_targets}_s{seed}",
        "sha256": sha,
        "targets": t_dict,
        "stations": s_list,
        "area_size": float(area_size),
        "wind_dict": wind_dict,
    }
    return raw_ins, wind_dict
