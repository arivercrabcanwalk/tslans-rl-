"""
v2 High-Throughput Zero-Copy ctypes Wrapper (`env_wrapper_v2.py`) for `libenvkernel_v2`.
Provides:
  - Exact IEEE-754 parity with `independent_auditor.py` (`tol = 0.0`).
  - `FastEnvV2`: single-instance wrapper + exact 3^S BnB station enumerator + `polish_station_v2`.
  - `BatchEnvV2`: zero-allocation C-batched vectorized rollout engine (`B <= 128`) directly writing
    into pre-allocated PyTorch CPU tensor memory (`data_ptr()`).
  - `make_true_gust_wind_dict`: overlays unseen `1.1 m/s` spatiotemporal gusts onto `W_dyn`
    without scrambling synoptic `theta0` or `phase_speed`.
"""
import ctypes
import math
from pathlib import Path

import numpy as np
import torch

from env_wrapper import (
    PI_VAL,
    generate_synthetic_instance,
    make_calm_wind_dict,
    make_dynamic_wind_dict,
)

ROOT = Path(__file__).resolve().parents[1]

MAX_NODES_V2 = 512
MAX_STATIONS_V2 = 24
MAX_BATCH_V2 = 128
MAX_CANDS_V2 = 96
KNN_K_V2 = 10

NODE_FEAT_T_DIM = 14
NODE_FEAT_S_DIM = 8
PAIR_BIAS_DIM = 6
CTX_SCAL_DIM = 12
EDGE_FEAT_DIM = 18
STOP_FEAT_DIM = 7


def _find_env_lib_v2():
    for name in ("libenvkernel_v2.so", "libenvkernel_v2.dylib"):
        p = ROOT / "native" / name
        if p.exists():
            return p
    return ROOT / "native" / "libenvkernel_v2.so"


class CWindConfigV2(ctypes.Structure):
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
    ]


class CEnvInstanceV2(ctypes.Structure):
    _fields_ = [
        ("n_targets", ctypes.c_int),
        ("n_stations", ctypes.c_int),
        ("target_ids", ctypes.c_int * MAX_NODES_V2),
        ("station_ids", ctypes.c_int * MAX_STATIONS_V2),
        ("x", ctypes.c_double * MAX_NODES_V2),
        ("y", ctypes.c_double * MAX_NODES_V2),
        ("svc_time", ctypes.c_double * MAX_NODES_V2),
        ("svc_energy", ctypes.c_double * MAX_NODES_V2),
        ("dist", (ctypes.c_double * MAX_NODES_V2) * MAX_NODES_V2),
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
        ("wind", CWindConfigV2),
        ("knn_j", (ctypes.c_int * KNN_K_V2) * MAX_NODES_V2),
        ("knn_cnt", ctypes.c_int * MAX_NODES_V2),
        ("nn3_avg_dist", ctypes.c_double * MAX_NODES_V2),
    ]


_LIB_V2 = None


def get_clib_v2():
    global _LIB_V2
    if _LIB_V2 is not None:
        return _LIB_V2
    L = ctypes.CDLL(str(_find_env_lib_v2()))

    L.eval_wind_vec_v2.argtypes = [
        ctypes.POINTER(CWindConfigV2), ctypes.c_double, ctypes.c_double, ctypes.c_double,
        ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double),
    ]
    L.eval_wind_vec_v2.restype = None

    L.init_instance_knn.argtypes = [ctypes.POINTER(CEnvInstanceV2)]
    L.init_instance_knn.restype = None

    L.leg_flight_minutes_v2.argtypes = [
        ctypes.POINTER(CEnvInstanceV2), ctypes.c_int, ctypes.c_int, ctypes.c_double,
    ]
    L.leg_flight_minutes_v2.restype = ctypes.c_double

    L.eval_single_trip_v2.argtypes = [
        ctypes.POINTER(CEnvInstanceV2), ctypes.c_int, ctypes.POINTER(ctypes.c_int),
        ctypes.c_int, ctypes.c_double, ctypes.c_double,
        ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double),
    ]
    L.eval_single_trip_v2.restype = ctypes.c_int

    L.eval_drone_schedule_v2.argtypes = [
        ctypes.POINTER(CEnvInstanceV2), ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_int), ctypes.c_int,
        ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double),
    ]
    L.eval_drone_schedule_v2.restype = ctypes.c_int

    L.enumerate_top_station_configs.argtypes = [
        ctypes.POINTER(CEnvInstanceV2), ctypes.c_int,
        ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_double),
    ]
    L.enumerate_top_station_configs.restype = ctypes.c_int

    L.cbatch_alloc.argtypes = []
    L.cbatch_alloc.restype = ctypes.c_void_p

    L.cbatch_free.argtypes = [ctypes.c_void_p]
    L.cbatch_free.restype = None

    L.build_static_graph_features_v2.argtypes = [
        ctypes.POINTER(CEnvInstanceV2),
        ctypes.POINTER(ctypes.c_int),
        ctypes.c_int,
        ctypes.c_double,
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_float),
    ]
    L.build_static_graph_features_v2.restype = None

    L.batch_init_rollouts_v2.argtypes = [
        ctypes.POINTER(CEnvInstanceV2),
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.POINTER(ctypes.c_uint8),
        ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_int32),
    ]
    L.batch_init_rollouts_v2.restype = ctypes.c_int

    L.batch_featurize_step_v2.argtypes = [
        ctypes.POINTER(CEnvInstanceV2),
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_int64),
        ctypes.POINTER(ctypes.c_uint8),
        ctypes.POINTER(ctypes.c_int64),
        ctypes.POINTER(ctypes.c_int64),
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_float),
    ]
    L.batch_featurize_step_v2.restype = ctypes.c_int

    L.batch_apply_actions_v2.argtypes = [
        ctypes.POINTER(CEnvInstanceV2),
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_int32),
        ctypes.POINTER(ctypes.c_int64),
        ctypes.POINTER(ctypes.c_uint8),
    ]
    L.batch_apply_actions_v2.restype = ctypes.c_int

    L.batch_get_results_v2.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_uint8),
        ctypes.POINTER(ctypes.c_double),
    ]
    L.batch_get_results_v2.restype = None

    L.batch_export_single_rollout.argtypes = [
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.POINTER(ctypes.c_int),
        ctypes.POINTER(ctypes.c_int),
        ctypes.POINTER(ctypes.c_int),
        ctypes.POINTER(ctypes.c_int),
        ctypes.POINTER(ctypes.c_int),
    ]
    L.batch_export_single_rollout.restype = ctypes.c_int

    L.batch_clone_slot_v2.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_int]
    L.batch_clone_slot_v2.restype = None

    L.batch_set_size_v2.argtypes = [ctypes.c_void_p, ctypes.c_int]
    L.batch_set_size_v2.restype = None

    TripRow = ctypes.c_int * 16
    TripMat = TripRow * 64
    LenArr = ctypes.c_int * 64
    L.polish_station_routes_v2.argtypes = [
        ctypes.POINTER(CEnvInstanceV2), ctypes.c_int, ctypes.c_int,
        ctypes.POINTER(ctypes.c_int), TripMat, LenArr,
        ctypes.POINTER(ctypes.c_int), TripMat, LenArr,
        ctypes.c_int,
    ]
    L.polish_station_routes_v2.restype = ctypes.c_double

    _LIB_V2 = L
    return _LIB_V2


def make_true_gust_wind_dict(w_dyn: dict, seed: int = 0, gust_amp: float = 1.1) -> dict:
    """
    Overlays unseen high-frequency spatiotemporal gusts (`gust_amp = 1.1 m/s`) onto an existing
    `W_dyn` configuration WITHOUT scrambling synoptic `theta0` or `phase_speed`.
    """
    out = dict(w_dyn)
    out["enabled"] = True
    out["gust_amp"] = float(gust_amp)
    out["gust_seed"] = float(seed % 97) * 0.73 + 1.1
    return out


class FastEnvV2:
    def __init__(self, raw_ins, wind_dict=None):
        self.lib = get_clib_v2()
        self.raw = raw_ins
        self.name = raw_ins["name"]
        self.wind_dict = wind_dict or make_calm_wind_dict()
        self.c = CEnvInstanceV2()

        t_list = sorted(raw_ins["targets"].values(), key=lambda z: z["id"])
        s_list = list(raw_ins["stations"])
        self.targets = t_list
        self.stations = s_list
        self.n_targets = len(t_list)
        self.n_stations = len(s_list)
        if self.n_targets + self.n_stations + 2 >= MAX_NODES_V2:
            raise ValueError(f"Too many nodes ({self.n_targets + self.n_stations}) for MAX_NODES_V2={MAX_NODES_V2}")

        self.target_ids = [t["id"] for t in t_list]
        self.station_ids = [s["id"] for s in s_list]
        self.tid_to_idx = {tid: idx for idx, tid in enumerate(self.target_ids)}

        self.c.n_targets = self.n_targets
        self.c.n_stations = self.n_stations
        for i, tid in enumerate(self.target_ids):
            self.c.target_ids[i] = tid
        for i, sid in enumerate(self.station_ids):
            self.c.station_ids[i] = sid

        all_nodes = t_list + s_list
        for nd in all_nodes:
            nid = nd["id"]
            self.c.x[nid] = nd["x"]
            self.c.y[nid] = nd["y"]
            self.c.svc_time[nid] = nd["service"]
            self.c.svc_energy[nid] = nd["energy"]

        for a in all_nodes:
            ai = a["id"]
            ax, ay = a["x"], a["y"]
            for b in all_nodes:
                bi = b["id"]
                self.c.dist[ai][bi] = math.sqrt((ax - b["x"]) ** 2 + (ay - b["y"]) ** 2)

        self.c.speed_m_per_min = 900.0
        self.c.p1_flight = 0.018
        self.c.small_bat = 0.81
        self.c.large_bat = 1.00
        self.c.small_rad = 4000.0
        self.c.large_rad = 5000.0
        self.c.small_dur = 480.0
        self.c.large_dur = 600.0
        self.c.small_st_cost = 22.8
        self.c.large_st_cost = 30.4
        self.c.small_dr_cost = 5.0
        self.c.large_dr_cost = 8.0
        self.c.time_cost = 0.5
        self.set_wind(self.wind_dict)
        self.lib.init_instance_knn(ctypes.byref(self.c))

    def set_wind(self, wind_dict):
        self.wind_dict = dict(wind_dict)
        w = self.c.wind
        w.enabled = 1 if wind_dict.get("enabled", False) else 0
        for k in (
            "w_syn_base", "w_syn_amp", "period_speed_min", "phase_speed",
            "theta0", "omega_rot", "theta_osc_amp", "period_theta_min",
            "vortex_amp", "L_x", "L_y", "center_x", "center_y",
            "vortex_omega", "gust_amp", "gust_seed", "w_cap",
        ):
            setattr(w, k, float(wind_dict.get(k, 0.0)))

    def query_wind(self, px, py, t_min):
        wx = ctypes.c_double()
        wy = ctypes.c_double()
        self.lib.eval_wind_vec_v2(ctypes.byref(self.c.wind), px, py, t_min, ctypes.byref(wx), ctypes.byref(wy))
        return wx.value, wy.value

    def leg_minutes(self, a_id, b_id, t_dep_min=0.0):
        return self.lib.leg_flight_minutes_v2(ctypes.byref(self.c), a_id, b_id, t_dep_min)

    def eval_single_trip(self, si, trip, t_start_min, bat_cap):
        depot_id = self.station_ids[si]
        L = len(trip)
        arr = (ctypes.c_int * max(L, 1))(*trip)
        t_end = ctypes.c_double()
        eng = ctypes.c_double()
        fly = ctypes.c_double()
        ok = self.lib.eval_single_trip_v2(
            ctypes.byref(self.c), depot_id, arr, L, t_start_min, bat_cap,
            ctypes.byref(t_end), ctypes.byref(eng), ctypes.byref(fly),
        )
        return bool(ok), t_end.value, eng.value, fly.value

    def eval_drone(self, si, kind, di, trips):
        depot_id = self.station_ids[si]
        n_tr = len(trips)
        starts = (ctypes.c_int * (n_tr + 1))()
        flat_list = []
        starts[0] = 0
        for idx, tr in enumerate(trips):
            flat_list.extend(tr)
            starts[idx + 1] = len(flat_list)
        flat = (ctypes.c_int * max(len(flat_list), 1))(*flat_list)
        tot_t = ctypes.c_double()
        tot_f = ctypes.c_double()
        ok = self.lib.eval_drone_schedule_v2(
            ctypes.byref(self.c), depot_id, kind, di, starts, flat, n_tr,
            ctypes.byref(tot_t), ctypes.byref(tot_f),
        )
        return bool(ok), tot_t.value, tot_f.value

    def eval_solution(self, sol):
        stypes = sol["station_types"]
        routes = sol["routes"]
        fixed = 0.0
        op_time = 0.0
        fly_time = 0.0
        for si, kind in enumerate(stypes):
            if kind == 1:
                fixed += 27.8
            elif kind == 2:
                fixed += 43.4
            for di in (0, 1):
                ok, dt, df = self.eval_drone(si, kind, di, routes[si][di])
                if not ok:
                    return False, 1e18, fixed, op_time, fly_time
                op_time += dt
                fly_time += df
        return True, fixed + 0.5 * op_time, fixed, op_time, fly_time

    def enumerate_station_configs(self, max_configs=16):
        """Exact 3^S Bitmask Cover + Load-Shedding BnB Station Config Enumerator (< 2 ms in C)."""
        cfgs_buf = (ctypes.c_int * (max_configs * MAX_STATIONS_V2))()
        scores_buf = (ctypes.c_double * max_configs)()
        cnt = self.lib.enumerate_top_station_configs(
            ctypes.byref(self.c), max_configs, cfgs_buf, scores_buf
        )
        out = []
        S = self.n_stations
        for i in range(cnt):
            base = i * MAX_STATIONS_V2
            out.append([cfgs_buf[base + s] for s in range(S)])
        return out

    def polish_station(self, si, kind, drone0_trips, drone1_trips, max_passes=6):
        if kind == 0:
            return [], [], 0.0
        TripRow = ctypes.c_int * 16
        TripMat = TripRow * 64
        LenArr = ctypes.c_int * 64
        tr0 = TripMat()
        len0 = LenArr()
        tr1 = TripMat()
        len1 = LenArr()
        d0_clean = [t for t in drone0_trips if t]
        d1_clean = [t for t in drone1_trips if t]
        nt0 = ctypes.c_int(len(d0_clean))
        nt1 = ctypes.c_int(len(d1_clean))
        for i, t in enumerate(d0_clean):
            len0[i] = len(t)
            for j, nid in enumerate(t):
                tr0[i][j] = nid
        for i, t in enumerate(d1_clean):
            len1[i] = len(t)
            for j, nid in enumerate(t):
                tr1[i][j] = nid
        best_t = self.lib.polish_station_routes_v2(
            ctypes.byref(self.c), si, kind,
            ctypes.byref(nt0), tr0, len0,
            ctypes.byref(nt1), tr1, len1,
            max_passes,
        )
        out0 = [[tr0[i][j] for j in range(len0[i])] for i in range(nt0.value) if len0[i] > 0]
        out1 = [[tr1[i][j] for j in range(len1[i])] for i in range(nt1.value) if len1[i] > 0]
        return out0, out1, best_t

    def polish_full_solution(self, sol, max_passes=6):
        stypes = list(sol["station_types"])
        new_routes = []
        for si, kind in enumerate(stypes):
            d0, d1 = sol["routes"][si]
            if kind == 0 or (not d0 and not d1):
                new_routes.append([[], []])
            else:
                o0, o1, _ = self.polish_station(si, kind, d0, d1, max_passes=max_passes)
                new_routes.append([o0, o1])
        return {"station_types": stypes, "routes": new_routes}


class BatchEnvV2:
    """
    Zero-allocation C-batched vectorized RL rollout engine (`B <= 128`).
    Writes step features directly into PyTorch CPU tensor buffers via `data_ptr()`.
    """

    def __init__(self):
        self.lib = get_clib_v2()
        self.ptr = self.lib.cbatch_alloc()
        if not self.ptr:
            raise MemoryError("Failed to allocate CBatchEnv")
        self.env: FastEnvV2 = None
        self.station_types = None
        self.B = 0

        # Pre-allocated contiguous step tensors (reused across all steps & episodes!)
        self.cand_idx = torch.zeros((MAX_BATCH_V2, MAX_CANDS_V2), dtype=torch.int64)
        self.action_mask = torch.zeros((MAX_BATCH_V2, 1 + MAX_CANDS_V2), dtype=torch.uint8)
        self.cur_gidx = torch.zeros((MAX_BATCH_V2,), dtype=torch.int64)
        self.dep_si = torch.zeros((MAX_BATCH_V2,), dtype=torch.int64)
        self.ctx_scal = torch.zeros((MAX_BATCH_V2, CTX_SCAL_DIM), dtype=torch.float32)
        self.edge_f = torch.zeros((MAX_BATCH_V2, MAX_CANDS_V2, EDGE_FEAT_DIM), dtype=torch.float32)
        self.stop_f = torch.zeros((MAX_BATCH_V2, STOP_FEAT_DIM), dtype=torch.float32)
        self.visited_j = torch.zeros((MAX_BATCH_V2,), dtype=torch.int64)
        self.was_active = torch.zeros((MAX_BATCH_V2,), dtype=torch.uint8)
        self._actions_i32 = torch.zeros((MAX_BATCH_V2,), dtype=torch.int32)
        self._feas_u8 = np.zeros((MAX_BATCH_V2,), dtype=np.uint8)
        self._costs_f64 = np.zeros((MAX_BATCH_V2,), dtype=np.float64)

        # Cached ctypes pointers to tensor memory
        self._p_cand_idx = ctypes.cast(self.cand_idx.data_ptr(), ctypes.POINTER(ctypes.c_int64))
        self._p_action_mask = ctypes.cast(self.action_mask.data_ptr(), ctypes.POINTER(ctypes.c_uint8))
        self._p_cur_gidx = ctypes.cast(self.cur_gidx.data_ptr(), ctypes.POINTER(ctypes.c_int64))
        self._p_dep_si = ctypes.cast(self.dep_si.data_ptr(), ctypes.POINTER(ctypes.c_int64))
        self._p_ctx_scal = ctypes.cast(self.ctx_scal.data_ptr(), ctypes.POINTER(ctypes.c_float))
        self._p_edge_f = ctypes.cast(self.edge_f.data_ptr(), ctypes.POINTER(ctypes.c_float))
        self._p_stop_f = ctypes.cast(self.stop_f.data_ptr(), ctypes.POINTER(ctypes.c_float))
        self._p_visited_j = ctypes.cast(self.visited_j.data_ptr(), ctypes.POINTER(ctypes.c_int64))
        self._p_was_active = ctypes.cast(self.was_active.data_ptr(), ctypes.POINTER(ctypes.c_uint8))
        self._p_actions = ctypes.cast(self._actions_i32.data_ptr(), ctypes.POINTER(ctypes.c_int32))

    def __del__(self):
        if getattr(self, "ptr", None):
            self.lib.cbatch_free(self.ptr)
            self.ptr = None

    def setup_static_graph(
        self,
        env: FastEnvV2,
        station_types,
        wind_aware: bool,
        bat_reserve_scale: float = 1.0,
    ):
        self.env = env
        self.station_types = list(station_types)
        N = env.n_targets
        S = env.n_stations
        M = N + S

        st_arr = (ctypes.c_int * S)(*self.station_types)
        x_t = torch.empty((N, NODE_FEAT_T_DIM), dtype=torch.float32)
        x_s = torch.empty((S, NODE_FEAT_S_DIM), dtype=torch.float32)
        pair_b = torch.empty((M, M, PAIR_BIAS_DIM), dtype=torch.float32)

        self.lib.build_static_graph_features_v2(
            ctypes.byref(env.c),
            st_arr,
            1 if wind_aware else 0,
            float(bat_reserve_scale),
            self.ptr,
            ctypes.cast(x_t.data_ptr(), ctypes.POINTER(ctypes.c_float)),
            ctypes.cast(x_s.data_ptr(), ctypes.POINTER(ctypes.c_float)),
            ctypes.cast(pair_b.data_ptr(), ctypes.POINTER(ctypes.c_float)),
        )
        # Build drone slot ordering matching build_static_graph_features_v2:
        # for each s: if k==2 -> (s,0) then (s,1); if k==1 -> (s,1)
        self.drone_slots = []
        for si, k in enumerate(self.station_types):
            if k == 2:
                self.drone_slots.append((si, 0))
                self.drone_slots.append((si, 1))
            elif k == 1:
                self.drone_slots.append((si, 1))
        return x_t, x_s, pair_b

    def init_rollouts(
        self,
        B: int,
        subset_target_indices=None,
        initial_drone_clocks=None,
        st_perms_np=None,
    ) -> int:
        assert 1 <= B <= MAX_BATCH_V2
        self.B = B
        N = self.env.n_targets
        S = self.env.n_stations

        p_mask = None
        mask_arr = None
        if subset_target_indices is not None:
            mask_arr = np.zeros((N,), dtype=np.uint8)
            for j in subset_target_indices:
                mask_arr[j] = 1
            p_mask = mask_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8))

        p_clk = None
        clk_arr = None
        if initial_drone_clocks is not None:
            clk_arr = np.zeros((len(self.drone_slots),), dtype=np.float64)
            for d_idx, (si, di) in enumerate(self.drone_slots):
                clk_arr[d_idx] = float(initial_drone_clocks[si][di])
            p_clk = clk_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_double))

        p_perms = None
        perms_i32 = None
        if st_perms_np is not None:
            perms_i32 = np.ascontiguousarray(st_perms_np[:B, :S], dtype=np.int32)
            p_perms = perms_i32.ctypes.data_as(ctypes.POINTER(ctypes.c_int32))

        return self.lib.batch_init_rollouts_v2(
            ctypes.byref(self.env.c), self.ptr, B, p_mask, p_clk, p_perms
        )

    def featurize_step(self):
        B = self.B
        k_max = self.lib.batch_featurize_step_v2(
            ctypes.byref(self.env.c),
            self.ptr,
            self._p_cand_idx,
            self._p_action_mask,
            self._p_cur_gidx,
            self._p_dep_si,
            self._p_ctx_scal,
            self._p_edge_f,
            self._p_stop_f,
        )
        return (
            k_max,
            self.cand_idx[:B, :k_max],
            self.action_mask[:B, : 1 + k_max],
            self.cur_gidx[:B],
            self.dep_si[:B],
            self.ctx_scal[:B],
            self.edge_f[:B, :k_max],
            self.stop_f[:B],
        )

    def apply_actions(self, actions_tensor: torch.Tensor):
        B = self.B
        self._actions_i32[:B].copy_(actions_tensor[:B])
        still_active = self.lib.batch_apply_actions_v2(
            ctypes.byref(self.env.c),
            self.ptr,
            self._p_actions,
            self._p_visited_j,
            self._p_was_active,
        )
        return still_active, self.visited_j[:B], self.was_active[:B]

    def get_results(self):
        B = self.B
        self.lib.batch_get_results_v2(
            self.ptr,
            self._feas_u8.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            self._costs_f64.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        )
        return self._feas_u8[:B].copy(), self._costs_f64[:B].copy()

    def clone_slot(self, src_b: int, dst_b: int):
        self.lib.batch_clone_slot_v2(self.ptr, int(src_b), int(dst_b))

    def set_size(self, B: int):
        assert 1 <= B <= MAX_BATCH_V2
        self.B = B
        self.lib.batch_set_size_v2(self.ptr, int(B))

    def export_rollout_solution(self, b: int, fixed_routes=None):
        S = self.env.n_stations
        n_dr = max(len(self.drone_slots), 1)
        dr_si = (ctypes.c_int * n_dr)()
        dr_di = (ctypes.c_int * n_dr)()
        ntrips = (ctypes.c_int * n_dr)()
        starts = (ctypes.c_int * (n_dr * 65))()
        flat = (ctypes.c_int * (n_dr * MAX_NODES_V2))()

        actual_dr = self.lib.batch_export_single_rollout(
            self.ptr, int(b), dr_si, dr_di, ntrips, starts, flat
        )
        if fixed_routes is not None:
            routes = [[[list(t) for t in fixed_routes[si][0]], [list(t) for t in fixed_routes[si][1]]] for si in range(S)]
        else:
            routes = [[[], []] for _ in range(S)]

        for d in range(actual_dr):
            si = dr_si[d]
            di = dr_di[d]
            nt = ntrips[d]
            s_base = d * 65
            f_base = d * MAX_NODES_V2
            for tr_i in range(nt):
                b_idx = starts[s_base + tr_i]
                e_idx = starts[s_base + tr_i + 1]
                if e_idx > b_idx:
                    routes[si][di].append([flat[f_base + k] for k in range(b_idx, e_idx)])

        return {"station_types": list(self.station_types), "routes": routes}
