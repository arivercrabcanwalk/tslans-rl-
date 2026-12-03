"""
100% Standalone Zero-Tolerance Physical & Spatiotemporal Wind Auditor.
Deliberately imports ONLY Python stdlib (no solver, no ctypes, no cached tables).
Verifies:
  1. Calm-air LRPHSD contract (identical to Liu et al. EJOR 2026)
  2. Dynamic Spatiotemporal Wind TVW-LRPHSD contract (6-step midpoint quadrature)
  3. Safe-Recourse execution when a Calm-planned solution is flown in Dynamic Wind
"""
import hashlib
import json
import math
from collections import Counter
from pathlib import Path

PI_VAL = 3.14159265358979323846
WIND_QUAD_STEPS = 6

DEFAULT_PARAMS = {
    "speed": 900.0,            # 15 m/s = 900 m/min
    "flight_energy": 0.018,    # per minute
    "hover_energy": 0.020,     # per minute
    "small_battery": 0.81,
    "large_battery": 1.00,
    "small_radius": 4000.0,
    "large_radius": 5000.0,
    "small_duration": 480.0,
    "large_duration": 600.0,
    "small_station_cost": 22.8,
    "large_station_cost": 30.4,
    "small_drone_cost": 5.0,
    "large_drone_cost": 8.0,
    "time_cost": 0.5,
}


def load_raw_txt(path):
    raw = Path(path).read_bytes()
    sha = hashlib.sha256(raw).hexdigest()
    lines = [ln.strip() for ln in raw.decode("utf-8-sig").splitlines() if ln.strip()]
    if not lines or "CUST_NO" not in lines[0]:
        raise ValueError(f"Missing official header in {path}")
    targets = {}
    stations = []
    for ln in lines[1:]:
        parts = ln.split()
        nid = int(float(parts[0]))
        x, y, se, st = map(float, parts[1:5])
        if se > 0.0:
            targets[nid] = {"id": nid, "x": x, "y": y, "energy": se, "service": st}
        else:
            stations.append({"id": nid, "x": x, "y": y, "energy": se, "service": st})
    return {"name": Path(path).stem, "sha256": sha, "targets": targets, "stations": stations}


def query_wind_py(wind_cfg, px, py, t_min):
    if not wind_cfg or not wind_cfg.get("enabled", False):
        return 0.0, 0.0
    w_mag = wind_cfg["w_syn_base"] + wind_cfg["w_syn_amp"] * math.cos(
        2.0 * PI_VAL * t_min / wind_cfg["period_speed_min"] + wind_cfg["phase_speed"]
    )
    if w_mag < 0.0:
        w_mag = 0.0
    theta = (
        wind_cfg["theta0"]
        + wind_cfg["omega_rot"] * t_min
        + wind_cfg["theta_osc_amp"] * math.sin(2.0 * PI_VAL * t_min / wind_cfg["period_theta_min"])
    )
    wx = w_mag * math.cos(theta)
    wy = w_mag * math.sin(theta)

    v_amp = wind_cfg.get("vortex_amp", 0.0)
    if v_amp != 0.0:
        mod_t = 0.75 + 0.25 * math.cos(wind_cfg["vortex_omega"] * t_min + wind_cfg["phase_speed"])
        kx = 2.0 * PI_VAL * (px - wind_cfg["center_x"]) / wind_cfg["L_x"]
        ky = 2.0 * PI_VAL * (py - wind_cfg["center_y"]) / wind_cfg["L_y"]
        scale_y = wind_cfg["L_x"] / wind_cfg["L_y"]
        wx += v_amp * mod_t * math.sin(kx) * math.cos(ky) * scale_y
        wy -= v_amp * mod_t * math.cos(kx) * math.sin(ky)

    g_amp = wind_cfg.get("gust_amp", 0.0)
    if g_amp != 0.0:
        gs = wind_cfg.get("gust_seed", 0.0)
        g1 = math.sin(0.37 * t_min + 0.0007 * px + gs) * math.cos(0.23 * t_min - 0.0005 * py + 1.7 * gs)
        g2 = math.cos(0.29 * t_min - 0.0006 * px + 2.3 * gs) * math.sin(0.41 * t_min + 0.0008 * py - 0.9 * gs)
        wx += g_amp * g1
        wy += g_amp * g2

    sh_amp = wind_cfg.get("shear_amp", 0.0)
    if sh_amp != 0.0:
        sh_ang = wind_cfg.get("shear_angle", 0.0)
        ca, sa = math.cos(sh_ang), math.sin(sh_ang)
        s_perp = -sa * px + ca * py
        sh_len = max(wind_cfg.get("shear_wavelength", 6000.0), 500.0)
        sh_drift = wind_cfg.get("shear_drift_m_per_min", 25.0)
        sh_val = sh_amp * math.sin(2.0 * PI_VAL * (s_perp - sh_drift * t_min) / sh_len + wind_cfg.get("phase_speed", 0.0))
        wx += sh_val * ca
        wy += sh_val * sa

    fr_amp = wind_cfg.get("front_amp", 0.0)
    if fr_amp != 0.0:
        fr_ang = wind_cfg.get("front_angle", 0.0)
        ca, sa = math.cos(fr_ang), math.sin(fr_ang)
        s_along = ca * px + sa * py
        fr_pos = wind_cfg.get("front_x0", 6000.0) + wind_cfg.get("front_speed_m_per_min", 35.0) * t_min
        fr_w = max(wind_cfg.get("front_width", 2200.0), 300.0)
        # Smooth cross-front wind jump (tangent along front + normal component)
        sw = math.tanh((s_along - fr_pos) / fr_w)
        wx += fr_amp * (0.35 * sw * ca - 0.94 * sw * sa)
        wy += fr_amp * (0.35 * sw * sa + 0.94 * sw * ca)

    norm = math.sqrt(wx * wx + wy * wy)
    w_cap = wind_cfg.get("w_cap", 6.8)
    if norm > 1e-12 and w_cap > 0.0:
        capped = w_cap * math.tanh(norm / w_cap)
        ratio = capped / norm
        wx *= ratio
        wy *= ratio
    return wx, wy


def leg_minutes_py(ax, ay, bx, by, t_dep_min, wind_cfg, speed_m_per_min=900.0):
    dx = bx - ax
    dy = by - ay
    d = math.sqrt(dx * dx + dy * dy)
    if d <= 0.0:
        return 0.0
    if not wind_cfg or not wind_cfg.get("enabled", False):
        return d / speed_m_per_min
    ux = dx / d
    uy = dy / d
    ds = d / WIND_QUAD_STEPS
    va = speed_m_per_min / 60.0
    t_cur = t_dep_min
    for k in range(WIND_QUAD_STEPS):
        s_mid = (k + 0.5) * ds
        mx = ax + s_mid * ux
        my = ay + s_mid * uy
        wx, wy = query_wind_py(wind_cfg, mx, my, t_cur)
        w_par = wx * ux + wy * uy
        w_perp2 = (wx * wx + wy * wy) - w_par * w_par
        disc = va * va - w_perp2
        if disc <= 1e-6:
            return 1e12
        vg = w_par + math.sqrt(disc)
        if vg <= 0.05:
            return 1e12
        t_cur += ds / (60.0 * vg)
    return t_cur - t_dep_min


def audit_solution_zero_tol(raw_ins, sol, wind_cfg=None, params=None):
    """Strict zero-tolerance audit (tol = 0.0) of any solution under calm or dynamic wind."""
    p = {**DEFAULT_PARAMS, **(params or {})}
    issues = []
    targets = raw_ins["targets"]
    stations = raw_ins["stations"]
    stypes = sol.get("station_types")
    routes = sol.get("routes")

    if not isinstance(stypes, list) or not isinstance(routes, list):
        return {"feasible": False, "cost": None, "issues": ["invalid_structure"]}
    if len(stypes) != len(stations) or len(routes) != len(stations):
        return {"feasible": False, "cost": None, "issues": ["station_count_mismatch"]}

    visited = Counter()
    fixed_cost = 0.0
    total_op_min = 0.0
    total_flight_min = 0.0
    total_trips = 0
    max_energy_excess = -1e9
    max_cov_excess = -1e9
    max_dur_excess = -1e9

    for si, st in enumerate(stations):
        kind = stypes[si]
        if kind not in (0, 1, 2):
            issues.append(f"bad_station_type:{si}:{kind}")
            continue
        if kind == 1:
            fixed_cost += p["small_station_cost"] + p["small_drone_cost"]
            rad = p["small_radius"]
            max_dur = p["small_duration"]
        elif kind == 2:
            fixed_cost += p["large_station_cost"] + p["small_drone_cost"] + p["large_drone_cost"]
            rad = p["large_radius"]
            max_dur = p["large_duration"]
        else:
            rad = 0.0
            max_dur = 0.0

        drones = routes[si]
        if not isinstance(drones, list) or len(drones) != 2:
            issues.append(f"bad_drone_slots:{si}")
            continue

        for di in (0, 1):
            cap = p["large_battery"] if (kind == 2 and di == 0) else p["small_battery"]
            t_cur = 0.0
            for ti, trip in enumerate(drones[di]):
                if not trip:
                    continue
                total_trips += 1
                if kind == 0:
                    issues.append(f"closed_station_active:{si}")
                if kind == 1 and di == 0:
                    issues.append(f"sabs_large_drone_active:{si}")

                px, py = st["x"], st["y"]
                trip_fly = 0.0
                trip_svc_e = 0.0
                for nid in trip:
                    if nid not in targets:
                        issues.append(f"invalid_target:{nid}")
                        continue
                    visited[nid] += 1
                    tg = targets[nid]
                    cov_d = math.sqrt((tg["x"] - st["x"]) ** 2 + (tg["y"] - st["y"]) ** 2)
                    cov_exc = cov_d - rad
                    if cov_exc > max_cov_excess:
                        max_cov_excess = cov_exc
                    if cov_exc > 0.0:
                        issues.append(f"coverage_violation:{si}:{nid}:{cov_exc:.6f}")

                    dt = leg_minutes_py(px, py, tg["x"], tg["y"], t_cur, wind_cfg, p["speed"])
                    trip_fly += dt
                    t_cur += dt + tg["service"]
                    trip_svc_e += tg["energy"]
                    px, py = tg["x"], tg["y"]

                dt_back = leg_minutes_py(px, py, st["x"], st["y"], t_cur, wind_cfg, p["speed"])
                trip_fly += dt_back
                t_cur += dt_back

                eng = trip_fly * p["flight_energy"] + trip_svc_e
                if eng - cap > max_energy_excess:
                    max_energy_excess = eng - cap
                if eng > cap:
                    issues.append(f"battery_violation:{si}:{di}:{ti}:{eng - cap:.6e}")

                total_flight_min += trip_fly

            if kind > 0:
                if t_cur - max_dur > max_dur_excess:
                    max_dur_excess = t_cur - max_dur
                if t_cur > max_dur:
                    issues.append(f"duration_violation:{si}:{di}:{t_cur - max_dur:.4f}")
            total_op_min += t_cur

    for tid in targets:
        if visited[tid] == 0:
            issues.append(f"missing_target:{tid}")
        elif visited[tid] > 1:
            issues.append(f"duplicate_target:{tid}:{visited[tid]}")

    total_cost = fixed_cost + p["time_cost"] * total_op_min
    return {
        "feasible": len(issues) == 0,
        "cost": total_cost,
        "fixed_cost": fixed_cost,
        "operating_minutes": total_op_min,
        "flight_minutes": total_flight_min,
        "flight_cost": p["time_cost"] * total_flight_min,
        "trip_count": total_trips,
        "max_cov_excess": max_cov_excess,
        "max_energy_excess": max_energy_excess,
        "max_dur_excess": max_dur_excess,
        "issues": issues,
    }


def execute_with_safe_recourse(raw_ins, planned_sol, wind_cfg, params=None):
    """
    Executes a planned solution (e.g. from Calm-TSALNS or Calm-RL) in a real dynamic wind field.
    If headwind causes remaining battery to be insufficient to visit the next target AND safely
    return to base, the drone returns early to swap its battery and dispatches a continuation trip.
    The resulting executed trajectory is then verified by audit_solution_zero_tol!
    """
    p = {**DEFAULT_PARAMS, **(params or {})}
    targets = raw_ins["targets"]
    stations = raw_ins["stations"]
    stypes = list(planned_sol["station_types"])
    exec_routes = [[[], []] for _ in stations]
    recourse_detours = 0

    for si, st in enumerate(stations):
        kind = stypes[si]
        if kind == 0:
            continue
        for di in (0, 1):
            if kind == 1 and di == 0:
                continue
            cap = p["large_battery"] if (kind == 2 and di == 0) else p["small_battery"]
            t_cur = 0.0
            for orig_trip in planned_sol["routes"][si][di]:
                if not orig_trip:
                    continue
                queue = list(orig_trip)
                cur_trip = []
                px, py = st["x"], st["y"]
                fly_so_far = 0.0
                svc_e_so_far = 0.0

                while queue:
                    nid = queue[0]
                    tg = targets[nid]
                    dt_go = leg_minutes_py(px, py, tg["x"], tg["y"], t_cur, wind_cfg, p["speed"])
                    t_after = t_cur + dt_go + tg["service"]
                    dt_ret = leg_minutes_py(tg["x"], tg["y"], st["x"], st["y"], t_after, wind_cfg, p["speed"])
                    needed_e = (fly_so_far + dt_go + dt_ret) * p["flight_energy"] + svc_e_so_far + tg["energy"]

                    if needed_e <= cap - 1e-12:
                        cur_trip.append(nid)
                        fly_so_far += dt_go
                        svc_e_so_far += tg["energy"]
                        t_cur = t_after
                        px, py = tg["x"], tg["y"]
                        queue.pop(0)
                    else:
                        if not cur_trip:
                            # Direct single-target sortie exceeded cap (should not happen under w_cap < 0.5*va)
                            raise RuntimeError(f"Single-target sortie infeasible in wind at station {si}, target {nid}")
                        # Safe early return to swap battery
                        dt_early = leg_minutes_py(px, py, st["x"], st["y"], t_cur, wind_cfg, p["speed"])
                        t_cur += dt_early
                        exec_routes[si][di].append(cur_trip)
                        recourse_detours += 1
                        cur_trip = []
                        px, py = st["x"], st["y"]
                        fly_so_far = 0.0
                        svc_e_so_far = 0.0

                if cur_trip:
                    dt_end = leg_minutes_py(px, py, st["x"], st["y"], t_cur, wind_cfg, p["speed"])
                    t_cur += dt_end
                    exec_routes[si][di].append(cur_trip)

    exec_sol = {
        "station_types": stypes,
        "routes": exec_routes,
    }
    audit = audit_solution_zero_tol(raw_ins, exec_sol, wind_cfg=wind_cfg, params=p)
    audit["recourse_extra_swaps"] = recourse_detours
    audit["executed_solution"] = exec_sol
    return audit
