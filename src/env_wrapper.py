"""
ctypes wrapper for native/libenvkernel.dylib + Benchmark Dataset Generator.
Strictly separates Training, Validation, and Formal Test seed namespaces.
"""
import ctypes
import hashlib
import json
import math
import random
from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _find_env_lib():
    for name in ("libenvkernel.so", "libenvkernel.dylib"):
        p = ROOT / "native" / name
        if p.exists():
            return p
    return ROOT / "native" / "libenvkernel.so"

MAX_NODES = 1024
MAX_STATIONS = 32
PI_VAL = 3.14159265358979323846


class CWindConfig(ctypes.Structure):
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


class CEnvInstance(ctypes.Structure):
    _fields_ = [
        ("n_targets", ctypes.c_int),
        ("n_stations", ctypes.c_int),
        ("target_ids", ctypes.c_int * MAX_NODES),
        ("station_ids", ctypes.c_int * MAX_STATIONS),
        ("x", ctypes.c_double * MAX_NODES),
        ("y", ctypes.c_double * MAX_NODES),
        ("svc_time", ctypes.c_double * MAX_NODES),
        ("svc_energy", ctypes.c_double * MAX_NODES),
        ("dist", (ctypes.c_double * MAX_NODES) * MAX_NODES),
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
        ("wind", CWindConfig),
    ]


_LIB = None


def get_clib():
    global _LIB
    if _LIB is not None:
        return _LIB
    L = ctypes.CDLL(str(_find_env_lib()))
    L.eval_wind_vec.argtypes = [
        ctypes.POINTER(CWindConfig), ctypes.c_double, ctypes.c_double, ctypes.c_double,
        ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double),
    ]
    L.eval_wind_vec.restype = None

    L.leg_flight_minutes.argtypes = [
        ctypes.POINTER(CEnvInstance), ctypes.c_int, ctypes.c_int, ctypes.c_double,
    ]
    L.leg_flight_minutes.restype = ctypes.c_double

    L.eval_single_trip.argtypes = [
        ctypes.POINTER(CEnvInstance), ctypes.c_int, ctypes.POINTER(ctypes.c_int),
        ctypes.c_int, ctypes.c_double, ctypes.c_double,
        ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double),
    ]
    L.eval_single_trip.restype = ctypes.c_int

    L.eval_drone_schedule.argtypes = [
        ctypes.POINTER(CEnvInstance), ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_int), ctypes.c_int,
        ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double),
    ]
    L.eval_drone_schedule.restype = ctypes.c_int

    L.compute_step_Transition.argtypes = [
        ctypes.POINTER(CEnvInstance), ctypes.c_int, ctypes.c_int,
        ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double,
        ctypes.POINTER(ctypes.c_uint8), ctypes.POINTER(ctypes.c_uint8),
        ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_double),
    ]
    L.compute_step_Transition.restype = None

    TripRow = ctypes.c_int * 16
    TripMat = TripRow * 64
    LenArr = ctypes.c_int * 64
    L.polish_station_routes.argtypes = [
        ctypes.POINTER(CEnvInstance), ctypes.c_int, ctypes.c_int,
        ctypes.POINTER(ctypes.c_int), TripMat, LenArr,
        ctypes.POINTER(ctypes.c_int), TripMat, LenArr,
        ctypes.c_int,
    ]
    L.polish_station_routes.restype = ctypes.c_double
    _LIB = L
    return _LIB


def make_calm_wind_dict():
    return {
        "enabled": False,
        "w_syn_base": 0.0, "w_syn_amp": 0.0, "period_speed_min": 120.0, "phase_speed": 0.0,
        "theta0": 0.0, "omega_rot": 0.0, "theta_osc_amp": 0.0, "period_theta_min": 120.0,
        "vortex_amp": 0.0, "L_x": 10000.0, "L_y": 10000.0, "center_x": 8000.0, "center_y": 8000.0,
        "vortex_omega": 0.0, "gust_amp": 0.0, "gust_seed": 0.0, "w_cap": 6.8,
    }


def make_dynamic_wind_dict(seed=0, area_size=16000.0, regime="W_dyn"):
    """
    Generates a physically realistic spatiotemporal wind field:
      - Wind speed varies smoothly in [~2.2, ~6.6] m/s (< 45% of 15 m/s airspeed)
      - Wind direction rotates smoothly over the multi-hour mission + valley circulation shear
      - Divergence-free streamfunction vortex cells guarantee mass conservation.
    """
    rng = random.Random(f"WIND_CFG|{regime}|{seed}")
    theta0 = rng.uniform(0.0, 2.0 * PI_VAL)
    phase_s = rng.uniform(0.0, 2.0 * PI_VAL)
    rot_sign = 1.0 if (seed % 2 == 0) else -1.0
    if regime == "W_calm":
        return make_calm_wind_dict()
    if regime == "W_rot_only":
        return {
            "enabled": True,
            "w_syn_base": 5.0,
            "w_syn_amp": 1.3,
            "period_speed_min": 85.0,
            "phase_speed": phase_s,
            "theta0": theta0,
            "omega_rot": rot_sign * (2.0 * PI_VAL / 110.0),  # 180 deg in 55 min
            "theta_osc_amp": 0.30,
            "period_theta_min": 75.0,
            "vortex_amp": 0.0,
            "L_x": area_size * 0.55,
            "L_y": area_size * 0.55,
            "center_x": area_size * 0.5,
            "center_y": area_size * 0.5,
            "vortex_omega": 2.0 * PI_VAL / 140.0,
            "gust_amp": 0.0,
            "gust_seed": 0.0,
            "w_cap": 6.8,
        }
    gust = 1.1 if regime == "W_gust" else 0.0
    return {
        "enabled": True,
        "w_syn_base": 3.8,
        "w_syn_amp": 1.5,
        "period_speed_min": 90.0,
        "phase_speed": phase_s,
        "theta0": theta0,
        "omega_rot": rot_sign * (2.0 * PI_VAL / 115.0),  # 180 deg shift over ~57.5 min
        "theta_osc_amp": 0.35,
        "period_theta_min": 80.0,
        "vortex_amp": 4.2,
        "L_x": area_size * 0.50,
        "L_y": area_size * 0.50,
        "center_x": area_size * 0.5,
        "center_y": area_size * 0.5,
        "vortex_omega": 2.0 * PI_VAL / 150.0,
        "gust_amp": gust,
        "gust_seed": float(seed % 97) * 0.73 + 1.1,
        "w_cap": 6.8,
    }


class FastEnv:
    def __init__(self, raw_ins, wind_dict=None):
        self.lib = get_clib()
        self.raw = raw_ins
        self.name = raw_ins["name"]
        self.wind_dict = wind_dict or make_calm_wind_dict()
        self.c = CEnvInstance()

        t_list = sorted(raw_ins["targets"].values(), key=lambda z: z["id"])
        s_list = list(raw_ins["stations"])
        self.targets = t_list
        self.stations = s_list
        self.n_targets = len(t_list)
        self.n_stations = len(s_list)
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

        # Reusable C buffers for fast step queries
        self._vis = (ctypes.c_uint8 * MAX_NODES)()
        self._feas = (ctypes.c_uint8 * MAX_NODES)()
        self._dt_to = (ctypes.c_double * MAX_NODES)()
        self._e_step = (ctypes.c_double * MAX_NODES)()
        self._dt_ret = (ctypes.c_double * MAX_NODES)()
        self._tw_go = (ctypes.c_double * MAX_NODES)()
        self._tw_ret = (ctypes.c_double * MAX_NODES)()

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
        self.lib.eval_wind_vec(ctypes.byref(self.c.wind), px, py, t_min, ctypes.byref(wx), ctypes.byref(wy))
        return wx.value, wy.value

    def leg_minutes(self, a_id, b_id, t_dep_min=0.0):
        return self.lib.leg_flight_minutes(ctypes.byref(self.c), a_id, b_id, t_dep_min)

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
        ok = self.lib.eval_drone_schedule(
            ctypes.byref(self.c), depot_id, kind, di, starts, flat, n_tr,
            ctypes.byref(tot_t), ctypes.byref(tot_f)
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
        best_t = self.lib.polish_station_routes(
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


def generate_synthetic_instance(n_stations, n_targets, seed, area_size=None, write_txt_path=None):
    """
    Strictly follows Liu et al. (EJOR 2026, Section 5.1) spatial spacing standards:
      (i)   dist(target_a, target_b) >= 200 m
      (ii)  dist(station_a, station_b) > 2000 m
      (iii) dist(target, nearest_station) <= 5000 m (DABS coverage radius)
      Also ensures at least one valid global cover exists.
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
        else:
            area_size = 19000.0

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
        if t_attempts > 200000:
            raise RuntimeError("Could not place targets within spacing rules")
        # Mix 65% corridor/ring targets around stations (rich azimuthal coverage) + 35% uniform
        if rng.random() < 0.65:
            cx, cy = stations[rng.randrange(n_stations)]
            r = rng.uniform(600.0, 4650.0)
            ang = rng.uniform(0.0, 2.0 * PI_VAL)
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
        targets.append((tx, ty))

    lines = ["CUST_NO          XCOORD           YCOORD           SERVICE_ENERGY   SERVICE_TIME"]
    t_dict = {}
    for idx, (tx, ty) in enumerate(targets, start=1):
        lines.append(f"{idx:<16d} {tx:<16.4f} {ty:<16.4f} {0.2000:<16.4f} {10.0000:<16.4f}")
        t_dict[idx] = {"id": idx, "x": round(tx, 4), "y": round(ty, 4), "energy": 0.2, "service": 10.0}
    s_list = []
    for jdx, (sx, sy) in enumerate(stations, start=n_targets + 1):
        lines.append(f"{jdx:<16d} {sx:<16.4f} {sy:<16.4f} {0.0000:<16.4f} {0.0000:<16.4f}")
        s_list.append({"id": jdx, "x": round(sx, 4), "y": round(sy, 4), "energy": 0.0, "service": 0.0})

    txt_bytes = ("\n".join(lines) + "\n").encode("utf-8")
    if write_txt_path is not None:
        Path(write_txt_path).parent.mkdir(parents=True, exist_ok=True)
        Path(write_txt_path).write_bytes(txt_bytes)
    sha = hashlib.sha256(txt_bytes).hexdigest()
    return {
        "name": f"syn_{n_stations}_{n_targets}_s{seed}",
        "sha256": sha,
        "targets": t_dict,
        "stations": s_list,
        "area_size": area_size,
    }
