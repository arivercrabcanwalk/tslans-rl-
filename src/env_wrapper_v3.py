"""
v3 Zero-Copy High-Throughput ctypes Wrapper (`env_wrapper_v3.py`) for `libenvkernel_v3`.
Binds:
  - Exact IEEE-754 calm & dynamic-wind physics (`tol = 0.0` parity with `independent_auditor.py`).
  - Wind-aware exact 3^S Bitmask Cover + Load-Shedding station enumerator (`enumerate_station_configs`).
  - `BatchEnvV3`: zero-allocation C-batched vectorized rollout engine (`EDGE_FEAT_DIM_V3 = 22`,
    asymmetric `bat_res_ld / bat_res_sd`).
  - Exact Single-Drone & 2-Drone DABS Wind-Phase Bitmask DP (`dp_schedule_single_drone`, `dp_station_two_drone`),
    embedded inside `polish_station` (`polish_station_routes_v3`).
  - Acyclic 128-bit Elementary Time-Bucketed Pricing DP (`StationTripGrid`, `price_drone_schedules_wind`).
  - Exact Calm-Air Branch-and-Bound `1..5`-Node Trip Enumerator/Pricer (`enumerate_calm_trips_bnb`).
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
from env_wrapper_v2 import make_true_gust_wind_dict

ROOT = Path(__file__).resolve().parents[1]

MAX_NODES_V3 = 512
MAX_STATIONS_V3 = 24
MAX_BATCH_V3 = 128
MAX_CANDS_V3 = 96
KNN_K_V3 = 10

NODE_FEAT_T_DIM = 14
NODE_FEAT_S_DIM = 8
PAIR_BIAS_DIM = 6
CTX_SCAL_DIM = 12
EDGE_FEAT_DIM_V3 = 22
STOP_FEAT_DIM = 7


def _find_env_lib_v3():
    for name in ("libenvkernel_v3.so", "libenvkernel_v3.dylib"):
        p = ROOT / "native" / name
        if p.exists():
            return p
    return ROOT / "native" / "libenvkernel_v3.so"


class CWindConfigV3(ctypes.Structure):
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


class CEnvInstanceV3(ctypes.Structure):
    _fields_ = [
        ("n_targets", ctypes.c_int),
        ("n_stations", ctypes.c_int),
        ("target_ids", ctypes.c_int * MAX_NODES_V3),
        ("station_ids", ctypes.c_int * MAX_STATIONS_V3),
        ("x", ctypes.c_double * MAX_NODES_V3),
        ("y", ctypes.c_double * MAX_NODES_V3),
        ("svc_time", ctypes.c_double * MAX_NODES_V3),
        ("svc_energy", ctypes.c_double * MAX_NODES_V3),
        ("dist", (ctypes.c_double * MAX_NODES_V3) * MAX_NODES_V3),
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
        ("wind", CWindConfigV3),
        ("knn_j", (ctypes.c_int * KNN_K_V3) * MAX_NODES_V3),
        ("knn_cnt", ctypes.c_int * MAX_NODES_V3),
        ("nn3_avg_dist", ctypes.c_double * MAX_NODES_V3),
    ]


_LIB_V3 = None


def get_clib_v3():
    global _LIB_V3
    if _LIB_V3 is not None:
        return _LIB_V3
    L = ctypes.CDLL(str(_find_env_lib_v3()))

    L.eval_wind_vec_v3.argtypes = [
        ctypes.POINTER(CWindConfigV3), ctypes.c_double, ctypes.c_double, ctypes.c_double,
        ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double),
    ]
    L.eval_wind_vec_v3.restype = None

    L.init_instance_knn_v3.argtypes = [ctypes.POINTER(CEnvInstanceV3)]
    L.init_instance_knn_v3.restype = None

    L.leg_flight_minutes_v3.argtypes = [
        ctypes.POINTER(CEnvInstanceV3), ctypes.c_int, ctypes.c_int, ctypes.c_double,
    ]
    L.leg_flight_minutes_v3.restype = ctypes.c_double

    L.eval_single_trip_v3.argtypes = [
        ctypes.POINTER(CEnvInstanceV3), ctypes.c_int, ctypes.POINTER(ctypes.c_int),
        ctypes.c_int, ctypes.c_double, ctypes.c_double,
        ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double),
    ]
    L.eval_single_trip_v3.restype = ctypes.c_int

    L.eval_drone_schedule_v3.argtypes = [
        ctypes.POINTER(CEnvInstanceV3), ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_int), ctypes.c_int,
        ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double),
    ]
    L.eval_drone_schedule_v3.restype = ctypes.c_int

    L.enumerate_top_station_configs_v3.argtypes = [
        ctypes.POINTER(CEnvInstanceV3), ctypes.c_int,
        ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_double),
    ]
    L.enumerate_top_station_configs_v3.restype = ctypes.c_int

    L.cbatch_alloc_v3.argtypes = []
    L.cbatch_alloc_v3.restype = ctypes.c_void_p

    L.cbatch_free_v3.argtypes = [ctypes.c_void_p]
    L.cbatch_free_v3.restype = None

    L.build_static_graph_features_v3.argtypes = [
        ctypes.POINTER(CEnvInstanceV3),
        ctypes.POINTER(ctypes.c_int),
        ctypes.c_int,
        ctypes.c_double,
        ctypes.c_double,
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_float),
    ]
    L.build_static_graph_features_v3.restype = None

    L.batch_init_rollouts_v3.argtypes = [
        ctypes.POINTER(CEnvInstanceV3),
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.POINTER(ctypes.c_uint8),
        ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_int32),
    ]
    L.batch_init_rollouts_v3.restype = ctypes.c_int

    L.batch_featurize_step_v3.argtypes = [
        ctypes.POINTER(CEnvInstanceV3),
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_int64),
        ctypes.POINTER(ctypes.c_uint8),
        ctypes.POINTER(ctypes.c_int64),
        ctypes.POINTER(ctypes.c_int64),
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_float),
    ]
    L.batch_featurize_step_v3.restype = ctypes.c_int

    L.batch_apply_actions_v3.argtypes = [
        ctypes.POINTER(CEnvInstanceV3),
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_int32),
        ctypes.POINTER(ctypes.c_int64),
        ctypes.POINTER(ctypes.c_uint8),
    ]
    L.batch_apply_actions_v3.restype = ctypes.c_int

    L.batch_get_results_v3.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_uint8),
        ctypes.POINTER(ctypes.c_double),
    ]
    L.batch_get_results_v3.restype = None

    L.batch_export_single_rollout_v3.argtypes = [
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.POINTER(ctypes.c_int),
        ctypes.POINTER(ctypes.c_int),
        ctypes.POINTER(ctypes.c_int),
        ctypes.POINTER(ctypes.c_int),
        ctypes.POINTER(ctypes.c_int),
    ]
    L.batch_export_single_rollout_v3.restype = ctypes.c_int

    L.batch_clone_slot_v3.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_int]
    L.batch_clone_slot_v3.restype = None

    L.batch_set_size_v3.argtypes = [ctypes.c_void_p, ctypes.c_int]
    L.batch_set_size_v3.restype = None

    TripRow = ctypes.c_int * 16
    TripMat = TripRow * 64
    LenArr = ctypes.c_int * 64

    L.dp_schedule_trips_wind.argtypes = [
        ctypes.POINTER(CEnvInstanceV3), ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.c_int, TripMat, LenArr, ctypes.POINTER(ctypes.c_double),
    ]
    L.dp_schedule_trips_wind.restype = ctypes.c_int

    L.dp_station_two_drone_wind.argtypes = [
        ctypes.POINTER(CEnvInstanceV3), ctypes.c_int, ctypes.c_int,
        ctypes.POINTER(ctypes.c_int), TripMat, LenArr,
        ctypes.POINTER(ctypes.c_int), TripMat, LenArr,
        ctypes.POINTER(ctypes.c_double),
    ]
    L.dp_station_two_drone_wind.restype = ctypes.c_int

    L.polish_station_routes_v3.argtypes = [
        ctypes.POINTER(CEnvInstanceV3), ctypes.c_int, ctypes.c_int,
        ctypes.POINTER(ctypes.c_int), TripMat, LenArr,
        ctypes.POINTER(ctypes.c_int), TripMat, LenArr,
        ctypes.c_int,
    ]
    L.polish_station_routes_v3.restype = ctypes.c_double

    L.alloc_station_trip_grid.argtypes = []
    L.alloc_station_trip_grid.restype = ctypes.c_void_p

    L.free_station_trip_grid.argtypes = [ctypes.c_void_p]
    L.free_station_trip_grid.restype = None

    L.build_station_trip_grid.argtypes = [
        ctypes.POINTER(CEnvInstanceV3), ctypes.c_void_p, ctypes.c_int, ctypes.c_int,
        ctypes.c_int, ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_int),
    ]
    L.build_station_trip_grid.restype = ctypes.c_int

    L.price_drone_schedules_wind.argtypes = [
        ctypes.POINTER(CEnvInstanceV3), ctypes.c_void_p, ctypes.c_int,
        ctypes.POINTER(ctypes.c_double), ctypes.c_double, ctypes.c_int,
        ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_int),
        ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_double),
    ]
    L.price_drone_schedules_wind.restype = ctypes.c_int

    L.enumerate_calm_trips_bnb.argtypes = [
        ctypes.POINTER(CEnvInstanceV3), ctypes.c_int, ctypes.c_int,
        ctypes.POINTER(ctypes.c_double), ctypes.c_double, ctypes.c_int,
        ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_int),
        ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double),
    ]
    L.enumerate_calm_trips_bnb.restype = ctypes.c_int

    _LIB_V3 = L
    return _LIB_V3


class FastEnvV3:
    def __init__(self, raw_ins, wind_dict=None):
        self.lib = get_clib_v3()
        self.raw = raw_ins
        self.name = raw_ins["name"]
        self.wind_dict = wind_dict or make_calm_wind_dict()
        self.c = CEnvInstanceV3()

        t_list = sorted(raw_ins["targets"].values(), key=lambda z: z["id"])
        s_list = list(raw_ins["stations"])
        self.targets = t_list
        self.stations = s_list
        self.n_targets = len(t_list)
        self.n_stations = len(s_list)
        if self.n_targets + self.n_stations + 2 >= MAX_NODES_V3:
            raise ValueError(f"Too many nodes ({self.n_targets + self.n_stations})")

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
        self.lib.init_instance_knn_v3(ctypes.byref(self.c))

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

    def leg_minutes(self, a_id, b_id, t_dep_min=0.0):
        return self.lib.leg_flight_minutes_v3(ctypes.byref(self.c), a_id, b_id, t_dep_min)

    def eval_single_trip(self, si, trip, t_start_min, bat_cap):
        depot_id = self.station_ids[si]
        L = len(trip)
        arr = (ctypes.c_int * max(L, 1))(*trip)
        t_end = ctypes.c_double()
        eng = ctypes.c_double()
        fly = ctypes.c_double()
        ok = self.lib.eval_single_trip_v3(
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
        ok = self.lib.eval_drone_schedule_v3(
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

    def enumerate_station_configs(self, max_configs=24):
        cfgs_buf = (ctypes.c_int * (max_configs * MAX_STATIONS_V3))()
        scores_buf = (ctypes.c_double * max_configs)()
        cnt = self.lib.enumerate_top_station_configs_v3(
            ctypes.byref(self.c), max_configs, cfgs_buf, scores_buf
        )
        out = []
        S = self.n_stations
        for i in range(cnt):
            base = i * MAX_STATIONS_V3
            out.append([cfgs_buf[base + s] for s in range(S)])
        return out

    def dp_schedule_single_drone(self, si: int, kind: int, di: int, trips):
        clean = [t for t in trips if t]
        m = len(clean)
        if m == 0:
            return True, [], 0.0
        TripRow = ctypes.c_int * 16
        TripMat = TripRow * 64
        LenArr = ctypes.c_int * 64
        tr = TripMat()
        ln = LenArr()
        for i, t in enumerate(clean):
            ln[i] = len(t)
            for j, nid in enumerate(t):
                tr[i][j] = nid
        best_t = ctypes.c_double()
        ok = self.lib.dp_schedule_trips_wind(
            ctypes.byref(self.c), si, kind, di, m, tr, ln, ctypes.byref(best_t)
        )
        if not ok:
            return False, clean, 1e18
        out = [[tr[i][j] for j in range(ln[i])] for i in range(m)]
        return True, out, best_t.value

    def dp_station_two_drone(self, si: int, kind: int, d0_trips, d1_trips):
        if kind == 0:
            return True, [], [], 0.0
        c0 = [t for t in d0_trips if t]
        c1 = [t for t in d1_trips if t]
        TripRow = ctypes.c_int * 16
        TripMat = TripRow * 64
        LenArr = ctypes.c_int * 64
        nt0 = ctypes.c_int(len(c0))
        nt1 = ctypes.c_int(len(c1))
        tr0, ln0 = TripMat(), LenArr()
        tr1, ln1 = TripMat(), LenArr()
        for i, t in enumerate(c0):
            ln0[i] = len(t)
            for j, nid in enumerate(t):
                tr0[i][j] = nid
        for i, t in enumerate(c1):
            ln1[i] = len(t)
            for j, nid in enumerate(t):
                tr1[i][j] = nid
        tot_t = ctypes.c_double()
        ok = self.lib.dp_station_two_drone_wind(
            ctypes.byref(self.c), si, kind,
            ctypes.byref(nt0), tr0, ln0,
            ctypes.byref(nt1), tr1, ln1,
            ctypes.byref(tot_t),
        )
        if not ok:
            return False, c0, c1, 1e18
        o0 = [[tr0[i][j] for j in range(ln0[i])] for i in range(nt0.value) if ln0[i] > 0]
        o1 = [[tr1[i][j] for j in range(ln1[i])] for i in range(nt1.value) if ln1[i] > 0]
        return True, o0, o1, tot_t.value

    def polish_station(self, si, kind, drone0_trips, drone1_trips, max_passes=5):
        if kind == 0:
            return [], [], 0.0
        TripRow = ctypes.c_int * 16
        TripMat = TripRow * 64
        LenArr = ctypes.c_int * 64
        tr0, len0 = TripMat(), LenArr()
        tr1, len1 = TripMat(), LenArr()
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
        best_t = self.lib.polish_station_routes_v3(
            ctypes.byref(self.c), si, kind,
            ctypes.byref(nt0), tr0, len0,
            ctypes.byref(nt1), tr1, len1,
            max_passes,
        )
        out0 = [[tr0[i][j] for j in range(len0[i])] for i in range(nt0.value) if len0[i] > 0]
        out1 = [[tr1[i][j] for j in range(len1[i])] for i in range(nt1.value) if len1[i] > 0]
        return out0, out1, best_t

    def polish_full_solution(self, sol, max_passes=5):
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

    def price_calm_trips_bnb(self, si: int, kind: int, pi_by_tid_arr=None, rc_cutoff=-1e-5, max_out=512):
        lens_b = (ctypes.c_int * max_out)()
        nodes_b = (ctypes.c_int * (max_out * 8))()
        durs_b = (ctypes.c_double * max_out)()
        engs_b = (ctypes.c_double * max_out)()
        p_pi = None
        if pi_by_tid_arr is not None:
            p_pi = pi_by_tid_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_double))
        cnt = self.lib.enumerate_calm_trips_bnb(
            ctypes.byref(self.c), si, kind, p_pi, float(rc_cutoff), int(max_out),
            lens_b, nodes_b, durs_b, engs_b,
        )
        out = []
        for i in range(cnt):
            L = lens_b[i]
            perm = [nodes_b[i * 8 + k] for k in range(L)]
            out.append((perm, float(durs_b[i]), float(engs_b[i])))
        return out


class BatchEnvV3:
    def __init__(self):
        self.lib = get_clib_v3()
        self.ptr = self.lib.cbatch_alloc_v3()
        if not self.ptr:
            raise MemoryError("Failed to allocate CBatchEnvV3")
        self.env: FastEnvV3 = None
        self.station_types = None
        self.B = 0

        self.cand_idx = torch.zeros((MAX_BATCH_V3, MAX_CANDS_V3), dtype=torch.int64)
        self.action_mask = torch.zeros((MAX_BATCH_V3, 1 + MAX_CANDS_V3), dtype=torch.uint8)
        self.cur_gidx = torch.zeros((MAX_BATCH_V3,), dtype=torch.int64)
        self.dep_si = torch.zeros((MAX_BATCH_V3,), dtype=torch.int64)
        self.ctx_scal = torch.zeros((MAX_BATCH_V3, CTX_SCAL_DIM), dtype=torch.float32)
        self.edge_f = torch.zeros((MAX_BATCH_V3, MAX_CANDS_V3, EDGE_FEAT_DIM_V3), dtype=torch.float32)
        self.stop_f = torch.zeros((MAX_BATCH_V3, STOP_FEAT_DIM), dtype=torch.float32)
        self.visited_j = torch.zeros((MAX_BATCH_V3,), dtype=torch.int64)
        self.was_active = torch.zeros((MAX_BATCH_V3,), dtype=torch.uint8)
        self._actions_i32 = torch.zeros((MAX_BATCH_V3,), dtype=torch.int32)
        self._feas_u8 = np.zeros((MAX_BATCH_V3,), dtype=np.uint8)
        self._costs_f64 = np.zeros((MAX_BATCH_V3,), dtype=np.float64)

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
            self.lib.cbatch_free_v3(self.ptr)
            self.ptr = None

    def setup_static_graph(
        self,
        env: FastEnvV3,
        station_types,
        wind_aware: bool,
        bat_res_ld: float = 1.0,
        bat_res_sd: float = 1.0,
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

        self.lib.build_static_graph_features_v3(
            ctypes.byref(env.c),
            st_arr,
            1 if wind_aware else 0,
            float(bat_res_ld),
            float(bat_res_sd),
            self.ptr,
            ctypes.cast(x_t.data_ptr(), ctypes.POINTER(ctypes.c_float)),
            ctypes.cast(x_s.data_ptr(), ctypes.POINTER(ctypes.c_float)),
            ctypes.cast(pair_b.data_ptr(), ctypes.POINTER(ctypes.c_float)),
        )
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
        assert 1 <= B <= MAX_BATCH_V3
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

        return self.lib.batch_init_rollouts_v3(
            ctypes.byref(self.env.c), self.ptr, B, p_mask, p_clk, p_perms
        )

    def featurize_step(self):
        B = self.B
        k_max = self.lib.batch_featurize_step_v3(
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
        still_active = self.lib.batch_apply_actions_v3(
            ctypes.byref(self.env.c),
            self.ptr,
            self._p_actions,
            self._p_visited_j,
            self._p_was_active,
        )
        return still_active, self.visited_j[:B], self.was_active[:B]

    def get_results(self):
        B = self.B
        self.lib.batch_get_results_v3(
            self.ptr,
            self._feas_u8.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            self._costs_f64.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        )
        return self._feas_u8[:B].copy(), self._costs_f64[:B].copy()

    def clone_slot(self, src_b: int, dst_b: int):
        self.lib.batch_clone_slot_v3(self.ptr, int(src_b), int(dst_b))

    def set_size(self, B: int):
        assert 1 <= B <= MAX_BATCH_V3
        self.B = B
        self.lib.batch_set_size_v3(self.ptr, int(B))

    def export_rollout_solution(self, b: int, fixed_routes=None):
        S = self.env.n_stations
        n_dr = max(len(self.drone_slots), 1)
        dr_si = (ctypes.c_int * n_dr)()
        dr_di = (ctypes.c_int * n_dr)()
        ntrips = (ctypes.c_int * n_dr)()
        starts = (ctypes.c_int * (n_dr * 65))()
        flat = (ctypes.c_int * (n_dr * MAX_NODES_V3))()

        actual_dr = self.lib.batch_export_single_rollout_v3(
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
            f_base = d * MAX_NODES_V3
            for tr_i in range(nt):
                b_idx = starts[s_base + tr_i]
                e_idx = starts[s_base + tr_i + 1]
                if e_idx > b_idx:
                    routes[si][di].append([flat[f_base + k] for k in range(b_idx, e_idx)])

        return {"station_types": list(self.station_types), "routes": routes}
