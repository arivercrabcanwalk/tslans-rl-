/*
 * V4.2 H-DRL-ALNS Exact Physics, Telemetry, Bitmask DP, Polishing & Initializers
 * (`native/alns_physics_v4.h`)
 *
 * Guarantees:
 *   - All functions static / static inline; ZERO mutable globals; ZERO OpenMP.
 *   - Bit-exact IEEE-754 parity with `src/independent_auditor.py` at tol = 0.0
 *     (compile with `-O3 -ffp-contract=off -fno-fast-math`).
 *   - Zero vortex-specific heuristics or features; purely generic black-box oracle.
 */
#ifndef ALNS_PHYSICS_V4_H
#define ALNS_PHYSICS_V4_H

#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include "alns_v4_types.h"

/* =========================================================================
 * 1. Timing & Reentrant xoshiro256** PRNG
 * ========================================================================= */
static inline double alns_now_ms(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1000.0 + (double)ts.tv_nsec * 1e-6;
}

static inline uint64_t alns_splitmix64_v4(uint64_t *x) {
    uint64_t z = (*x += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}

static inline void alns_rng_seed(uint64_t rng[4], uint64_t seed) {
    uint64_t s = seed;
    rng[0] = alns_splitmix64_v4(&s);
    rng[1] = alns_splitmix64_v4(&s);
    rng[2] = alns_splitmix64_v4(&s);
    rng[3] = alns_splitmix64_v4(&s);
    if ((rng[0] | rng[1] | rng[2] | rng[3]) == 0ULL) {
        rng[0] = 0x9e3779b97f4a7c15ULL;
    }
}

static inline uint64_t alns_rotl64_v4(const uint64_t x, int k) {
    return (x << k) | (x >> (64 - k));
}

static inline uint64_t alns_rng_u64(ALNSEngineV4 *eng) {
    uint64_t *s = eng->rng;
    const uint64_t result = alns_rotl64_v4(s[1] * 5ULL, 7) * 9ULL;
    const uint64_t t = s[1] << 17;
    s[2] ^= s[0];
    s[3] ^= s[1];
    s[1] ^= s[2];
    s[0] ^= s[3];
    s[2] ^= t;
    s[3] = alns_rotl64_v4(s[3], 45);
    return result;
}

static inline double alns_rng_dbl(ALNSEngineV4 *eng) {
    return (double)(alns_rng_u64(eng) >> 11) * (1.0 / 9007199254740992.0);
}

static inline int alns_rng_int(ALNSEngineV4 *eng, int hi) {
    if (hi <= 1) return 0;
    return (int)(alns_rng_u64(eng) % (uint64_t)hi);
}

static inline double alns_station_fixed_cost_v4(const EnvInstanceV4 *base, int kind) {
    if (kind == 1) return base->small_st_cost + base->small_dr_cost;
    if (kind == 2) return base->large_st_cost + base->small_dr_cost + base->large_dr_cost;
    return 0.0;
}

/* =========================================================================
 * 2. Exact IEEE-754 Wind & Flight Physics (Bit-Exact with independent_auditor.py)
 * ========================================================================= */
static inline void eval_wind_vec_v4(const WindConfigV4 *w, double px, double py, double t_min,
                                    double *wx_out, double *wy_out) {
    if (!w || !w->enabled) {
        *wx_out = 0.0;
        *wy_out = 0.0;
        return;
    }
    double w_mag = w->w_syn_base + w->w_syn_amp * cos(2.0 * V4_PI * t_min / w->period_speed_min + w->phase_speed);
    if (w_mag < 0.0) w_mag = 0.0;
    double theta = w->theta0 + w->omega_rot * t_min
                 + w->theta_osc_amp * sin(2.0 * V4_PI * t_min / w->period_theta_min);
    double wx = w_mag * cos(theta);
    double wy = w_mag * sin(theta);

    if (w->vortex_amp != 0.0) {
        double mod_t = 0.75 + 0.25 * cos(w->vortex_omega * t_min + w->phase_speed);
        double kx = 2.0 * V4_PI * (px - w->center_x) / w->L_x;
        double ky = 2.0 * V4_PI * (py - w->center_y) / w->L_y;
        double scale_y = w->L_x / w->L_y;
        wx += w->vortex_amp * mod_t * sin(kx) * cos(ky) * scale_y;
        wy -= w->vortex_amp * mod_t * cos(kx) * sin(ky);
    }

    if (w->gust_amp != 0.0) {
        double gs = w->gust_seed;
        double g1 = sin(0.37 * t_min + 0.0007 * px + gs)
                  * cos(0.23 * t_min - 0.0005 * py + 1.7 * gs);
        double g2 = cos(0.29 * t_min - 0.0006 * px + 2.3 * gs)
                  * sin(0.41 * t_min + 0.0008 * py - 0.9 * gs);
        wx += w->gust_amp * g1;
        wy += w->gust_amp * g2;
    }

    if (w->shear_amp != 0.0) {
        double sh_ang = w->shear_angle;
        double ca = cos(sh_ang);
        double sa = sin(sh_ang);
        double s_perp = -sa * px + ca * py;
        double sh_len = (w->shear_wavelength > 500.0) ? w->shear_wavelength : 500.0;
        double sh_val = w->shear_amp * sin(2.0 * V4_PI * (s_perp - w->shear_drift_m_per_min * t_min) / sh_len + w->phase_speed);
        wx += sh_val * ca;
        wy += sh_val * sa;
    }

    if (w->front_amp != 0.0) {
        double fr_ang = w->front_angle;
        double ca = cos(fr_ang);
        double sa = sin(fr_ang);
        double s_along = ca * px + sa * py;
        double fr_pos = w->front_x0 + w->front_speed_m_per_min * t_min;
        double fr_w = (w->front_width > 300.0) ? w->front_width : 300.0;
        double sw = tanh((s_along - fr_pos) / fr_w);
        wx += w->front_amp * (0.35 * sw * ca - 0.94 * sw * sa);
        wy += w->front_amp * (0.35 * sw * sa + 0.94 * sw * ca);
    }

    double norm = sqrt(wx * wx + wy * wy);
    if (norm > 1e-12 && w->w_cap > 0.0) {
        double capped = w->w_cap * tanh(norm / w->w_cap);
        double ratio = capped / norm;
        wx *= ratio;
        wy *= ratio;
    }
    *wx_out = wx;
    *wy_out = wy;
}

static inline double fast_leg_minutes_1pt_v4(const EnvInstanceV4 *ins, int a, int b, double t_dep) {
    if (a == b) return 0.0;
    double d = ins->dist[a][b];
    if (d <= 0.0) return 0.0;
    if (!ins->wind.enabled) return d / ins->speed_m_per_min;
    double ax = ins->x[a], ay = ins->y[a];
    double bx = ins->x[b], by = ins->y[b];
    double ux = (bx - ax) / d, uy = (by - ay) / d;
    double va = ins->speed_m_per_min / 60.0;
    double wx, wy;
    eval_wind_vec_v4(&ins->wind, 0.5 * (ax + bx), 0.5 * (ay + by),
                     t_dep + 0.5 * (d / ins->speed_m_per_min), &wx, &wy);
    double w_par = wx * ux + wy * uy;
    double w_perp2 = (wx * wx + wy * wy) - w_par * w_par;
    double disc = va * va - w_perp2;
    if (disc <= 1e-6) return 1e12;
    double vg = w_par + sqrt(disc);
    if (vg <= 0.05) return 1e12;
    return d / (60.0 * vg);
}

static double leg_flight_minutes_v4(const EnvInstanceV4 *ins, int a, int b, double t_dep) {
    if (a == b) return 0.0;
    double d = ins->dist[a][b];
    if (d <= 0.0) return 0.0;
    if (!ins->wind.enabled) {
        return d / ins->speed_m_per_min;
    }
    double ax = ins->x[a], ay = ins->y[a];
    double bx = ins->x[b], by = ins->y[b];
    double ux = (bx - ax) / d;
    double uy = (by - ay) / d;
    double ds = d / (double)V4_WIND_QUAD_STEPS;
    double va = ins->speed_m_per_min / 60.0;
    double t_cur = t_dep;
    for (int k = 0; k < V4_WIND_QUAD_STEPS; k++) {
        double s_mid = ((double)k + 0.5) * ds;
        double mx = ax + s_mid * ux;
        double my = ay + s_mid * uy;
        double wx, wy;
        eval_wind_vec_v4(&ins->wind, mx, my, t_cur, &wx, &wy);
        double w_par = wx * ux + wy * uy;
        double w_perp2 = (wx * wx + wy * wy) - w_par * w_par;
        double disc = va * va - w_perp2;
        if (disc <= 1e-6) return 1e12;
        double vg = w_par + sqrt(disc);
        if (vg <= 0.05) return 1e12;
        t_cur += ds / (60.0 * vg);
    }
    return t_cur - t_dep;
}

static int eval_single_trip_v4(const EnvInstanceV4 *ins, int depot_id, const int *trip, int len,
                               double t_start, double bat_cap,
                               double *t_end_out, double *eng_out, double *fly_out) {
    if (len <= 0) {
        if (t_end_out) *t_end_out = t_start;
        if (eng_out) *eng_out = 0.0;
        if (fly_out) *fly_out = 0.0;
        return 1;
    }
    double min_svc_e = 0.0;
    double euclid_len = 0.0;
    int prev0 = depot_id;
    for (int i = 0; i < len; i++) {
        int cur = trip[i];
        min_svc_e += ins->svc_energy[cur];
        euclid_len += ins->dist[prev0][cur];
        prev0 = cur;
    }
    euclid_len += ins->dist[prev0][depot_id];
    if (min_svc_e > bat_cap) {
        return 0;
    }
    if (!ins->wind.enabled) {
        double fly_min = euclid_len / ins->speed_m_per_min;
        double energy = fly_min * ins->p1_flight + min_svc_e;
        if (energy > bat_cap) {
            if (eng_out) *eng_out = energy;
            if (fly_out) *fly_out = fly_min;
            return 0;
        }
        double t = t_start;
        int prev = depot_id;
        double fly_exact = 0.0;
        for (int i = 0; i < len; i++) {
            int cur = trip[i];
            double dt = ins->dist[prev][cur] / ins->speed_m_per_min;
            fly_exact += dt;
            t += dt + ins->svc_time[cur];
            prev = cur;
        }
        double dt_back = ins->dist[prev][depot_id] / ins->speed_m_per_min;
        fly_exact += dt_back;
        t += dt_back;
        double energy_exact = fly_exact * ins->p1_flight + min_svc_e;
        if (t_end_out) *t_end_out = t;
        if (eng_out) *eng_out = energy_exact;
        if (fly_out) *fly_out = fly_exact;
        return (energy_exact <= bat_cap) ? 1 : 0;
    }

    if (ins->wind.w_cap > 0.0) {
        double va = ins->speed_m_per_min / 60.0;
        double max_vg_m_per_min = 60.0 * (va + ins->wind.w_cap);
        if (min_svc_e + (euclid_len / max_vg_m_per_min) * ins->p1_flight > bat_cap + 1e-12) {
            return 0;
        }
    }

    double t = t_start;
    double fly_min = 0.0;
    int prev = depot_id;
    for (int i = 0; i < len; i++) {
        int cur = trip[i];
        double dt = leg_flight_minutes_v4(ins, prev, cur, t);
        if (dt >= 1e11) return 0;
        fly_min += dt;
        t += dt + ins->svc_time[cur];
        prev = cur;
    }
    double dt_back = leg_flight_minutes_v4(ins, prev, depot_id, t);
    if (dt_back >= 1e11) return 0;
    fly_min += dt_back;
    t += dt_back;
    double energy = fly_min * ins->p1_flight + min_svc_e;
    if (t_end_out) *t_end_out = t;
    if (eng_out) *eng_out = energy;
    if (fly_out) *fly_out = fly_min;
    return (energy <= bat_cap) ? 1 : 0;
}

static int eval_drone_schedule_v4(const EnvInstanceV4 *ins, int depot_id, int kind, int drone_idx,
                                  const int trips[V4_MAX_TRIPS_PER_DRONE][V4_MAX_TRIP_LEN],
                                  const int lens[V4_MAX_TRIPS_PER_DRONE], int n_trips,
                                  double *total_time_out, double *fly_time_out) {
    if (kind == 0 || (kind == 1 && drone_idx == 0)) {
        for (int tr = 0; tr < n_trips; tr++) {
            if (lens[tr] > 0) return 0;
        }
        if (total_time_out) *total_time_out = 0.0;
        if (fly_time_out) *fly_time_out = 0.0;
        return 1;
    }
    double bat_cap = (kind == 2 && drone_idx == 0) ? ins->large_bat : ins->small_bat;
    double max_dur = (kind == 2) ? ins->large_dur : ins->small_dur;
    double rad = (kind == 2) ? ins->large_rad : ins->small_rad;

    double t_cur = 0.0;
    double total_fly = 0.0;
    for (int tr = 0; tr < n_trips; tr++) {
        int len = lens[tr];
        if (len <= 0) continue;
        if (len > V4_MAX_TRIP_LEN) return 0;
        for (int j = 0; j < len; j++) {
            if (ins->dist[depot_id][trips[tr][j]] > rad) return 0;
        }
        double t_end, eng, fly_m;
        if (!eval_single_trip_v4(ins, depot_id, trips[tr], len, t_cur, bat_cap,
                                 &t_end, &eng, &fly_m)) {
            return 0;
        }
        t_cur = t_end;
        total_fly += fly_m;
        if (t_cur > max_dur) return 0;
    }
    if (total_time_out) *total_time_out = t_cur;
    if (fly_time_out) *fly_time_out = total_fly;
    return 1;
}

/* =========================================================================
 * 3. Incremental Station Evaluator & Solution Telemetry
 * ========================================================================= */
static void strip_empty_trips_v4(ALNSSolutionV4 *sol, int si, int di) {
    int nt = sol->n_trips[si][di];
    int w = 0;
    for (int t = 0; t < nt; t++) {
        int L = sol->trip_len[si][di][t];
        if (L > 0) {
            if (w != t) {
                memcpy(sol->trips[si][di][w], sol->trips[si][di][t], sizeof(int) * (size_t)L);
                sol->trip_len[si][di][w] = L;
            }
            w++;
        }
    }
    sol->n_trips[si][di] = w;
}

static inline double interp_phase_rt_v4(const ALNSInstanceV4 *ins, int si, int tidx, double t_min) {
    if (!ins->base.wind.enabled) return ins->st_rt_min[si][tidx];
    double span = (ins->base.large_dur > 1.0) ? ins->base.large_dur : 600.0;
    double step = span / (double)V4_PHASES;
    if (t_min <= 0.0) return ins->st_rt_phase[si][tidx][0];
    double f = t_min / step;
    int p0 = (int)f;
    if (p0 >= V4_PHASES - 1) return ins->st_rt_phase[si][tidx][V4_PHASES - 1];
    double frac = f - (double)p0;
    return ins->st_rt_phase[si][tidx][p0] + frac * (ins->st_rt_phase[si][tidx][p0 + 1] - ins->st_rt_phase[si][tidx][p0]);
}

static void eval_station_v4(const ALNSInstanceV4 *ins, ALNSSolutionV4 *sol, int si) {
    const EnvInstanceV4 *base = &ins->base;
    int kind = sol->station_types[si];
    int depot_id = base->station_ids[si];
    double rad = (kind == 2) ? base->large_rad : ((kind == 1) ? base->small_rad : 0.0);
    double max_dur = (kind == 2) ? base->large_dur : ((kind == 1) ? base->small_dur : 0.0);
    int wind_on = base->wind.enabled;

    double st_wind_fly = 0.0;
    double st_calm_fly = 0.0;
    double st_min_hr = 1.0;
    int st_cnt = 0;

    for (int di = 0; di < 2; di++) {
        int nt = sol->n_trips[si][di];
        if (kind == 0 || (kind == 1 && di == 0)) {
            int ok = 1;
            for (int tr = 0; tr < nt; tr++) {
                if (sol->trip_len[si][di][tr] > 0) ok = 0;
            }
            sol->dr_time[si][di] = 0.0;
            sol->dr_flight[si][di] = 0.0;
            sol->dr_feasible[si][di] = ok;
            continue;
        }

        double cap = (kind == 2 && di == 0) ? base->large_bat : base->small_bat;
        double t_cur = 0.0;
        double dr_fly = 0.0;
        int dr_ok = 1;

        for (int tr = 0; tr < nt; tr++) {
            int L = sol->trip_len[si][di][tr];
            if (L <= 0) {
                sol->trip_t_start[si][di][tr] = t_cur;
                sol->trip_t_end[si][di][tr] = t_cur;
                sol->trip_energy[si][di][tr] = 0.0;
                sol->trip_calm_fly[si][di][tr] = 0.0;
                sol->trip_wind_fly[si][di][tr] = 0.0;
                sol->trip_tw_dist[si][di][tr] = 0.0;
                sol->trip_tot_dist[si][di][tr] = 0.0;
                sol->trip_max_drag[si][di][tr] = 0.0;
                sol->trip_phase_regret[si][di][tr] = 0.0;
                sol->trip_n_legs[si][di][tr] = 0;
                sol->trip_n_strong_hw[si][di][tr] = 0;
                sol->trip_n_severe_hw[si][di][tr] = 0;
                continue;
            }
            if (L > V4_MAX_TRIP_LEN) {
                dr_ok = 0;
                continue;
            }

            const int *nodes = sol->trips[si][di][tr];
            double t_start = t_cur;
            double trip_fly = 0.0;
            double trip_calm = 0.0;
            double trip_svc_e = 0.0;
            double trip_tw_d = 0.0;
            double trip_tot_d = 0.0;
            double trip_max_d = 0.0;
            double trip_reg_sum = 0.0;
            int16_t n_legs = 0;
            int16_t n_strong = 0;
            int16_t n_severe = 0;

            double leg_w[V4_MAX_TRIP_LEN + 1];
            double leg_c[V4_MAX_TRIP_LEN + 1];
            double leg_dep[V4_MAX_TRIP_LEN + 1];
            int prev = depot_id;

            for (int pos = 0; pos < L; pos++) {
                int nid = nodes[pos];
                int j = (nid >= 0 && nid < V4_MAX_NODES) ? ins->node_to_tidx[nid] : -1;
                if (j < 0 || base->dist[depot_id][nid] > rad) {
                    dr_ok = 0;
                }
                double d = base->dist[prev][nid];
                double dt_c = d / base->speed_m_per_min;
                leg_dep[pos] = t_cur;
                double dt_w = leg_flight_minutes_v4(base, prev, nid, t_cur);
                if (dt_w >= 1e11) {
                    dr_ok = 0;
                    dt_w = dt_c * 3.0;
                }
                leg_w[pos] = dt_w;
                leg_c[pos] = dt_c;

                trip_fly += dt_w;
                trip_calm += dt_c;
                trip_tot_d += d;
                n_legs++;
                if (wind_on && dt_c > 1e-12) {
                    double rho = dt_w / dt_c;
                    if (dt_w < dt_c - 1e-12) trip_tw_d += d;
                    double drag = rho - 1.0;
                    if (drag > trip_max_d) trip_max_d = drag;
                    if (rho > 1.2) n_strong++;
                    if (rho > 1.4) n_severe++;
                }

                double t_arr = t_cur + dt_w;
                if (j >= 0) {
                    sol->t_s[j] = (int16_t)si;
                    sol->t_d[j] = (int16_t)di;
                    sol->t_tr[j] = (int16_t)tr;
                    sol->t_pos[j] = (int16_t)pos;
                    sol->node_arr_time[j] = t_arr;
                    if (wind_on) {
                        double rt_now = interp_phase_rt_v4(ins, si, j, t_start);
                        double reg = rt_now - ins->st_rt_min[si][j];
                        if (reg > 0.0) trip_reg_sum += reg;
                    }
                    st_cnt++;
                }
                t_cur = t_arr + base->svc_time[nid];
                trip_svc_e += base->svc_energy[nid];
                prev = nid;
            }

            /* Return leg to depot */
            double d_ret = base->dist[prev][depot_id];
            double dt_ret_c = d_ret / base->speed_m_per_min;
            leg_dep[L] = t_cur;
            double dt_ret_w = leg_flight_minutes_v4(base, prev, depot_id, t_cur);
            if (dt_ret_w >= 1e11) {
                dr_ok = 0;
                dt_ret_w = dt_ret_c * 3.0;
            }
            leg_w[L] = dt_ret_w;
            leg_c[L] = dt_ret_c;

            trip_fly += dt_ret_w;
            trip_calm += dt_ret_c;
            trip_tot_d += d_ret;
            n_legs++;
            if (wind_on && dt_ret_c > 1e-12) {
                double rho = dt_ret_w / dt_ret_c;
                if (dt_ret_w < dt_ret_c - 1e-12) trip_tw_d += d_ret;
                double drag = rho - 1.0;
                if (drag > trip_max_d) trip_max_d = drag;
                if (rho > 1.2) n_strong++;
                if (rho > 1.4) n_severe++;
            }
            t_cur += dt_ret_w;

            double eng = trip_fly * base->p1_flight + trip_svc_e;
            if (eng > cap) dr_ok = 0;
            if (t_cur > max_dur) dr_ok = 0;

            /* Per-node black-box drag & removal saving */
            for (int pos = 0; pos < L; pos++) {
                int nid = nodes[pos];
                int j = (nid >= 0 && nid < V4_MAX_NODES) ? ins->node_to_tidx[nid] : -1;
                if (j < 0) continue;
                int prev_n = (pos == 0) ? depot_id : nodes[pos - 1];
                int next_n = (pos == L - 1) ? depot_id : nodes[pos + 1];
                if (wind_on) {
                    double tw = leg_w[pos] + leg_w[pos + 1];
                    double tc = leg_c[pos] + leg_c[pos + 1];
                    sol->node_drag_score[j] = (tc > 1e-12) ? (tw / tc - 1.0) : 0.0;
                } else {
                    double d_avg = 0.5 * (base->dist[prev_n][nid] + base->dist[nid][next_n]);
                    double nn3 = base->nn3_avg_dist[j];
                    sol->node_drag_score[j] = (nn3 > 1e-6) ? (d_avg / nn3) : 1.0;
                }
                if (L == 1) {
                    sol->node_rem_saving[j] = leg_w[0] + leg_w[1];
                } else {
                    double dt_direct = fast_leg_minutes_1pt_v4(base, prev_n, next_n, leg_dep[pos]);
                    sol->node_rem_saving[j] = (leg_w[pos] + leg_w[pos + 1]) - dt_direct;
                }
            }

            sol->trip_t_start[si][di][tr] = t_start;
            sol->trip_t_end[si][di][tr] = t_cur;
            sol->trip_energy[si][di][tr] = eng;
            sol->trip_calm_fly[si][di][tr] = trip_calm;
            sol->trip_wind_fly[si][di][tr] = trip_fly;
            sol->trip_tw_dist[si][di][tr] = trip_tw_d;
            sol->trip_tot_dist[si][di][tr] = trip_tot_d;
            sol->trip_max_drag[si][di][tr] = trip_max_d;
            sol->trip_phase_regret[si][di][tr] = (L > 0) ? (trip_reg_sum / (double)L) : 0.0;
            sol->trip_n_legs[si][di][tr] = n_legs;
            sol->trip_n_strong_hw[si][di][tr] = n_strong;
            sol->trip_n_severe_hw[si][di][tr] = n_severe;

            dr_fly += trip_fly;
            st_wind_fly += trip_fly;
            st_calm_fly += trip_calm;
            double hr = (cap > 1e-9) ? ((cap - eng) / cap) : 0.0;
            if (hr < st_min_hr) st_min_hr = hr;
        }

        sol->dr_time[si][di] = t_cur;
        sol->dr_flight[si][di] = dr_fly;
        sol->dr_feasible[si][di] = dr_ok;
    }

    sol->st_served_cnt[si] = st_cnt;
    sol->st_drag_ratio[si] = (wind_on && st_calm_fly > 1e-9) ? (st_wind_fly / st_calm_fly - 1.0) : 0.0;
    sol->st_min_headroom[si] = st_min_hr;
    sol->dirty_station[si] = 0;
}

static void recompute_solution_totals_v4(const ALNSInstanceV4 *ins, ALNSSolutionV4 *sol) {
    const EnvInstanceV4 *base = &ins->base;
    int S = base->n_stations;
    int N = base->n_targets;

    double fc = 0.0;
    double op_sum = 0.0;
    double fly_sum = 0.0;
    double calm_sum = 0.0;
    int all_ok = 1;

    uint8_t seen[V4_MAX_NODES];
    memset(seen, 0, sizeof(uint8_t) * (size_t)N);

    for (int si = 0; si < S; si++) {
        if (sol->dirty_station[si]) {
            eval_station_v4(ins, sol, si);
        }
        int kind = sol->station_types[si];
        if (kind < 0 || kind > 2) {
            all_ok = 0;
            continue;
        }
        fc += alns_station_fixed_cost_v4(base, kind);
        if (!sol->dr_feasible[si][0] || !sol->dr_feasible[si][1]) {
            all_ok = 0;
        }
        op_sum += sol->dr_time[si][0] + sol->dr_time[si][1];
        fly_sum += sol->dr_flight[si][0] + sol->dr_flight[si][1];
        for (int di = 0; di < 2; di++) {
            int nt = sol->n_trips[si][di];
            for (int tr = 0; tr < nt; tr++) {
                int L = sol->trip_len[si][di][tr];
                if (L <= 0) continue;
                calm_sum += sol->trip_calm_fly[si][di][tr];
                for (int p = 0; p < L; p++) {
                    int nid = sol->trips[si][di][tr][p];
                    int j = (nid >= 0 && nid < V4_MAX_NODES) ? ins->node_to_tidx[nid] : -1;
                    if (j < 0 || j >= N) {
                        all_ok = 0;
                    } else {
                        if (seen[j] > 0) all_ok = 0;
                        seen[j]++;
                    }
                }
            }
        }
    }

    for (int j = 0; j < N; j++) {
        if (seen[j] != 1) {
            all_ok = 0;
            if (seen[j] == 0) {
                sol->t_s[j] = -1;
                sol->t_d[j] = -1;
                sol->t_tr[j] = -1;
                sol->t_pos[j] = -1;
            }
        }
    }

    sol->fixed_cost = fc;
    sol->op_time_sum = op_sum;
    sol->flight_time_sum = fly_sum;
    sol->calm_flight_sum = calm_sum;
    sol->total_cost = fc + base->time_cost * op_sum;
    sol->feasible = all_ok;
}

static void eval_full_solution_v4(const ALNSInstanceV4 *ins, ALNSSolutionV4 *sol) {
    int N = ins->base.n_targets;
    int S = ins->base.n_stations;
    for (int j = 0; j < N; j++) {
        sol->t_s[j] = -1;
        sol->t_d[j] = -1;
        sol->t_tr[j] = -1;
        sol->t_pos[j] = -1;
    }
    for (int si = 0; si < S; si++) {
        eval_station_v4(ins, sol, si);
    }
    recompute_solution_totals_v4(ins, sol);
}

static int config_covers_all_v4(const ALNSInstanceV4 *ins, const int *st_types) {
    uint64_t cov[V4_BITWORDS];
    int nw = ins->n_words;
    for (int w = 0; w < nw; w++) cov[w] = 0ULL;
    for (int s = 0; s < ins->base.n_stations; s++) {
        int k = st_types[s];
        if (k == 1 || k == 2) {
            for (int w = 0; w < nw; w++) {
                cov[w] |= ins->cov_mask[s][k][w];
            }
        }
    }
    for (int w = 0; w < nw; w++) {
        if ((cov[w] & ins->all_targets_mask[w]) != ins->all_targets_mask[w]) return 0;
    }
    return 1;
}

static uint64_t config_zobrist_hash_v4(const ALNSInstanceV4 *ins, const int *st_types) {
    uint64_t h = 0ULL;
    for (int s = 0; s < ins->base.n_stations; s++) {
        int k = st_types[s];
        if (k < 0 || k > 2) k = 0;
        h ^= ins->zobrist_st[s][k];
    }
    return h;
}

/* =========================================================================
 * 4. Capped Wind-Phase Bitmask DP (M <= 12) & Upgraded polish_station_routes_v4
 * ========================================================================= */
#define V4_MAX_DP_TRIPS 12
#define V4_MAX_PERMS_PER_TRIP 24
#define V4_DP_TAB_STEP 20.0
#define V4_DP_TAB_PTS 32

static const int V4_P2_TAB[2][2] = {{0, 1}, {1, 0}};
static const int V4_P3_TAB[6][3] = {
    {0, 1, 2}, {0, 2, 1}, {1, 0, 2}, {1, 2, 0}, {2, 0, 1}, {2, 1, 0}
};
static const int V4_P4_TAB[24][4] = {
    {0,1,2,3},{0,1,3,2},{0,2,1,3},{0,2,3,1},{0,3,1,2},{0,3,2,1},
    {1,0,2,3},{1,0,3,2},{1,2,0,3},{1,2,3,0},{1,3,0,2},{1,3,2,0},
    {2,0,1,3},{2,0,3,1},{2,1,0,3},{2,1,3,0},{2,3,0,1},{2,3,1,0},
    {3,0,1,2},{3,0,2,1},{3,1,0,2},{3,1,2,0},{3,2,0,1},{3,2,1,0}
};

typedef struct {
    int n_perms;
    int L;
    int perms[V4_MAX_PERMS_PER_TRIP][V4_MAX_TRIP_LEN];
    double min_opt_energy;
} TripPermBankV4;

static void build_trip_perm_bank_v4(const EnvInstanceV4 *ins, int depot_id, const int *nodes, int L,
                                    double max_cap_consider, TripPermBankV4 *bank) {
    bank->L = L;
    bank->n_perms = 0;
    bank->min_opt_energy = 1e18;
    if (L <= 0 || L > V4_MAX_TRIP_LEN) return;

    double svc_e = 0.0;
    for (int i = 0; i < L; i++) svc_e += ins->svc_energy[nodes[i]];
    double va = ins->speed_m_per_min / 60.0;
    double max_vg_m_per_min = (ins->wind.enabled && ins->wind.w_cap > 0.0)
                            ? (60.0 * (va + ins->wind.w_cap))
                            : ins->speed_m_per_min;

    if (L == 1) {
        double euc = 2.0 * ins->dist[depot_id][nodes[0]];
        double opt_e = svc_e + (euc / max_vg_m_per_min) * ins->p1_flight;
        bank->min_opt_energy = opt_e;
        if (opt_e <= max_cap_consider + 1e-12) {
            bank->perms[0][0] = nodes[0];
            bank->n_perms = 1;
        }
        return;
    }

    if (L >= 5) {
        int cands[2][V4_MAX_TRIP_LEN];
        for (int i = 0; i < L; i++) {
            cands[0][i] = nodes[i];
            cands[1][i] = nodes[L - 1 - i];
        }
        for (int c = 0; c < 2; c++) {
            double euc = ins->dist[depot_id][cands[c][0]] + ins->dist[cands[c][L - 1]][depot_id];
            for (int i = 0; i < L - 1; i++) euc += ins->dist[cands[c][i]][cands[c][i + 1]];
            double opt_e = svc_e + (euc / max_vg_m_per_min) * ins->p1_flight;
            if (opt_e < bank->min_opt_energy) bank->min_opt_energy = opt_e;
            if (opt_e <= max_cap_consider + 1e-12) {
                memcpy(bank->perms[bank->n_perms], cands[c], sizeof(int) * (size_t)L);
                bank->n_perms++;
            }
        }
        return;
    }

    int raw_cnt = (L == 2) ? 2 : ((L == 3) ? 6 : 24);
    double euc_arr[24];
    int tmp_p[24][4];
    double min_euc = 1e18;

    for (int p = 0; p < raw_cnt; p++) {
        for (int i = 0; i < L; i++) {
            int idx = (L == 2) ? V4_P2_TAB[p][i] : ((L == 3) ? V4_P3_TAB[p][i] : V4_P4_TAB[p][i]);
            tmp_p[p][i] = nodes[idx];
        }
        double euc = ins->dist[depot_id][tmp_p[p][0]] + ins->dist[tmp_p[p][L - 1]][depot_id];
        for (int i = 0; i < L - 1; i++) euc += ins->dist[tmp_p[p][i]][tmp_p[p][i + 1]];
        euc_arr[p] = euc;
        if (euc < min_euc) min_euc = euc;
    }
    bank->min_opt_energy = svc_e + (min_euc / max_vg_m_per_min) * ins->p1_flight;

    double euc_cutoff = min_euc + 300.0;
    for (int p = 0; p < raw_cnt && bank->n_perms < 4; p++) {
        if (euc_arr[p] > euc_cutoff) continue;
        double opt_e = svc_e + (euc_arr[p] / max_vg_m_per_min) * ins->p1_flight;
        if (opt_e <= max_cap_consider + 1e-12) {
            for (int i = 0; i < L; i++) bank->perms[bank->n_perms][i] = tmp_p[p][i];
            bank->n_perms++;
        }
    }
    if (bank->n_perms == 0) {
        for (int p = 0; p < raw_cnt; p++) {
            if (euc_arr[p] <= min_euc + 1e-9) {
                double opt_e = svc_e + (euc_arr[p] / max_vg_m_per_min) * ins->p1_flight;
                if (opt_e <= max_cap_consider + 1e-12 && bank->n_perms < 2) {
                    for (int i = 0; i < L; i++) bank->perms[bank->n_perms][i] = tmp_p[p][i];
                    bank->n_perms++;
                }
            }
        }
    }
}

static inline int eval_best_perm_from_bank_v4(const EnvInstanceV4 *ins, int depot_id,
                                              const TripPermBankV4 *bank, double t_start, double cap,
                                              double *best_t_end, int *best_p_idx) {
    if (bank->min_opt_energy > cap + 1e-12 || bank->n_perms == 0) return 0;
    double b_end = 1e18;
    int b_p = -1;
    int L = bank->L;
    for (int p = 0; p < bank->n_perms; p++) {
        double te, eng, fm;
        if (eval_single_trip_v4(ins, depot_id, bank->perms[p], L, t_start, cap, &te, &eng, &fm)) {
            if (te < b_end) {
                b_end = te;
                b_p = p;
            }
        }
    }
    if (b_p < 0) return 0;
    *best_t_end = b_end;
    *best_p_idx = b_p;
    return 1;
}

static inline double lerp_dp_tab_v4(const double *row, int max_g, double t) {
    if (t <= 0.0) return row[0];
    double gf = t / V4_DP_TAB_STEP;
    int g0 = (int)gf;
    if (g0 >= max_g) return row[max_g];
    double d0 = row[g0], d1 = row[g0 + 1];
    if (d0 >= 1e17 || d1 >= 1e17) return (d0 > d1) ? d0 : d1;
    return d0 + (gf - (double)g0) * (d1 - d0);
}

static int eval_exact_seq_from_banks_v4(
    const EnvInstanceV4 *ins, int depot_id, double cap, double max_dur,
    const TripPermBankV4 *banks, const int *seq_k, int m,
    int out_tr[V4_MAX_DP_TRIPS][V4_MAX_TRIP_LEN], int out_ln[V4_MAX_DP_TRIPS], double *t_out
) {
    double t_cur = 0.0;
    for (int s = 0; s < m; s++) {
        int k = seq_k[s];
        double te; int bp;
        if (!eval_best_perm_from_bank_v4(ins, depot_id, &banks[k], t_cur, cap, &te, &bp)) return 0;
        if (te > max_dur) return 0;
        out_ln[s] = banks[k].L;
        memcpy(out_tr[s], banks[k].perms[bp], sizeof(int) * (size_t)banks[k].L);
        t_cur = te;
    }
    *t_out = t_cur;
    return 1;
}

static int dp_schedule_trips_wind_v4(
    const EnvInstanceV4 *ins,
    int station_idx,
    int kind,
    int di,
    int m,
    int tr_io[V4_MAX_TRIPS_PER_DRONE][V4_MAX_TRIP_LEN],
    int len_io[V4_MAX_TRIPS_PER_DRONE],
    double *best_time_out
) {
    if (kind == 0 || (kind == 1 && di == 0)) {
        *best_time_out = 0.0;
        return (m == 0) ? 1 : 0;
    }
    int depot_id = ins->station_ids[station_idx];
    double cap = (kind == 2 && di == 0) ? ins->large_bat : ins->small_bat;
    double max_dur = (kind == 2) ? ins->large_dur : ins->small_dur;
    double rad = (kind == 2) ? ins->large_rad : ins->small_rad;

    if (m <= 0) {
        *best_time_out = 0.0;
        return 1;
    }
    for (int k = 0; k < m; k++) {
        for (int j = 0; j < len_io[k]; j++) {
            if (ins->dist[depot_id][tr_io[k][j]] > rad) return 0;
        }
    }

    /* Hard cap M <= 12: fallback to sequential per-trip perm optimization when M > 12 */
    if (m > V4_MAX_DP_TRIPS) {
        double t_cur = 0.0;
        for (int k = 0; k < m; k++) {
            TripPermBankV4 bk;
            build_trip_perm_bank_v4(ins, depot_id, tr_io[k], len_io[k], cap, &bk);
            double te; int bp;
            if (!eval_best_perm_from_bank_v4(ins, depot_id, &bk, t_cur, cap, &te, &bp)) return 0;
            memcpy(tr_io[k], bk.perms[bp], sizeof(int) * (size_t)len_io[k]);
            t_cur = te;
            if (t_cur > max_dur) return 0;
        }
        *best_time_out = t_cur;
        return 1;
    }

    TripPermBankV4 banks[V4_MAX_DP_TRIPS];
    for (int k = 0; k < m; k++) {
        build_trip_perm_bank_v4(ins, depot_id, tr_io[k], len_io[k], cap, &banks[k]);
        if (banks[k].n_perms == 0) return 0;
    }

    int id_seq[V4_MAX_DP_TRIPS];
    for (int k = 0; k < m; k++) id_seq[k] = k;
    int best_tr[V4_MAX_DP_TRIPS][V4_MAX_TRIP_LEN], best_ln[V4_MAX_DP_TRIPS];
    double best_exact_t = 1e18;
    int has_best = eval_exact_seq_from_banks_v4(ins, depot_id, cap, max_dur, banks, id_seq, m,
                                                best_tr, best_ln, &best_exact_t);

    int n_states = 1 << m;
    double dp[1 << V4_MAX_DP_TRIPS];
    int16_t prev_k[1 << V4_MAX_DP_TRIPS];
    for (int s = 0; s < n_states; s++) {
        dp[s] = 1e18;
        prev_k[s] = -1;
    }
    dp[0] = 0.0;

    if (m <= 6) {
        for (int mask = 0; mask < n_states - 1; mask++) {
            double t_cur = dp[mask];
            if (t_cur >= max_dur) continue;
            for (int k = 0; k < m; k++) {
                if (mask & (1 << k)) continue;
                double te; int bp;
                if (eval_best_perm_from_bank_v4(ins, depot_id, &banks[k], t_cur, cap, &te, &bp)) {
                    int nxt = mask | (1 << k);
                    if (te <= max_dur && te < dp[nxt] - 1e-12) {
                        dp[nxt] = te;
                        prev_k[nxt] = (int16_t)k;
                    }
                }
            }
        }
    } else {
        int max_g = (int)(max_dur / V4_DP_TAB_STEP) + 1;
        if (max_g >= V4_DP_TAB_PTS) max_g = V4_DP_TAB_PTS - 1;
        double dur_tab[V4_MAX_DP_TRIPS][V4_DP_TAB_PTS];
        for (int k = 0; k < m; k++) {
            for (int g = 0; g <= max_g; g++) {
                double t0 = (double)g * V4_DP_TAB_STEP;
                double te; int bp;
                if (eval_best_perm_from_bank_v4(ins, depot_id, &banks[k], t0, cap, &te, &bp)) {
                    dur_tab[k][g] = te - t0;
                } else {
                    dur_tab[k][g] = 1e18;
                }
            }
        }
        for (int mask = 0; mask < n_states - 1; mask++) {
            double t_cur = dp[mask];
            if (t_cur >= max_dur) continue;
            int rem = ((n_states - 1) ^ mask);
            while (rem) {
                int k = __builtin_ctz((unsigned int)rem);
                rem &= (rem - 1);
                double dt = lerp_dp_tab_v4(dur_tab[k], max_g, t_cur);
                if (dt >= 1e17) continue;
                double te = t_cur + dt;
                int nxt = mask | (1 << k);
                if (te <= max_dur && te < dp[nxt] - 1e-12) {
                    dp[nxt] = te;
                    prev_k[nxt] = (int16_t)k;
                }
            }
        }
    }

    int full = n_states - 1;
    if (dp[full] <= max_dur) {
        int seq_k[V4_MAX_DP_TRIPS];
        int cur_m = full, ok_rec = 1;
        for (int step = m - 1; step >= 0; step--) {
            int k = prev_k[cur_m];
            if (k < 0) { ok_rec = 0; break; }
            seq_k[step] = k;
            cur_m ^= (1 << k);
        }
        if (ok_rec) {
            int cand_tr[V4_MAX_DP_TRIPS][V4_MAX_TRIP_LEN], cand_ln[V4_MAX_DP_TRIPS];
            double cand_t;
            if (eval_exact_seq_from_banks_v4(ins, depot_id, cap, max_dur, banks, seq_k, m,
                                             cand_tr, cand_ln, &cand_t)) {
                if (!has_best || cand_t < best_exact_t - 1e-12) {
                    best_exact_t = cand_t;
                    memcpy(best_tr, cand_tr, sizeof(best_tr));
                    memcpy(best_ln, cand_ln, sizeof(best_ln));
                    has_best = 1;
                }
            }
        }
    }

    if (!has_best) return 0;
    for (int step = 0; step < m; step++) {
        len_io[step] = best_ln[step];
        memcpy(tr_io[step], best_tr[step], sizeof(int) * (size_t)best_ln[step]);
    }
    *best_time_out = best_exact_t;
    return 1;
}

static int dp_station_two_drone_wind_v4(
    const EnvInstanceV4 *ins,
    int station_idx,
    int kind,
    int *nt0_io, int tr0[V4_MAX_TRIPS_PER_DRONE][V4_MAX_TRIP_LEN], int len0[V4_MAX_TRIPS_PER_DRONE],
    int *nt1_io, int tr1[V4_MAX_TRIPS_PER_DRONE][V4_MAX_TRIP_LEN], int len1[V4_MAX_TRIPS_PER_DRONE],
    double *tot_time_out
) {
    if (kind == 0) {
        *nt0_io = 0; *nt1_io = 0; *tot_time_out = 0.0;
        return 1;
    }
    if (kind == 1) {
        if (*nt0_io > 0) return 0;
        return dp_schedule_trips_wind_v4(ins, station_idx, 1, 1, *nt1_io, tr1, len1, tot_time_out);
    }

    int depot_id = ins->station_ids[station_idx];
    int pool_tr[2 * V4_MAX_TRIPS_PER_DRONE][V4_MAX_TRIP_LEN];
    int pool_ln[2 * V4_MAX_TRIPS_PER_DRONE];
    int M = 0;
    for (int i = 0; i < *nt0_io; i++) {
        if (len0[i] > 0) {
            memcpy(pool_tr[M], tr0[i], sizeof(int) * (size_t)len0[i]);
            pool_ln[M++] = len0[i];
        }
    }
    for (int i = 0; i < *nt1_io; i++) {
        if (len1[i] > 0) {
            memcpy(pool_tr[M], tr1[i], sizeof(int) * (size_t)len1[i]);
            pool_ln[M++] = len1[i];
        }
    }
    if (M == 0) {
        *nt0_io = 0; *nt1_io = 0; *tot_time_out = 0.0;
        return 1;
    }
    for (int k = 0; k < M; k++) {
        for (int j = 0; j < pool_ln[k]; j++) {
            if (ins->dist[depot_id][pool_tr[k][j]] > ins->large_rad) return 0;
        }
    }

    double base_t0 = 0.0, base_t1 = 0.0;
    int ok_b0 = dp_schedule_trips_wind_v4(ins, station_idx, 2, 0, *nt0_io, tr0, len0, &base_t0);
    int ok_b1 = dp_schedule_trips_wind_v4(ins, station_idx, 2, 1, *nt1_io, tr1, len1, &base_t1);
    double best_exact_tot = (ok_b0 && ok_b1) ? (base_t0 + base_t1) : 1e18;

    /* Hard cap M <= 12 */
    if (M > V4_MAX_DP_TRIPS) {
        if (best_exact_tot >= 1e17) return 0;
        *tot_time_out = best_exact_tot;
        return 1;
    }

    double cap_ld = ins->large_bat;
    double cap_sd = ins->small_bat;
    double max_dur = ins->large_dur;
    int max_g = (int)(max_dur / V4_DP_TAB_STEP) + 1;
    if (max_g >= V4_DP_TAB_PTS) max_g = V4_DP_TAB_PTS - 1;

    TripPermBankV4 banks_ld[V4_MAX_DP_TRIPS];
    double tab_ld[V4_MAX_DP_TRIPS][V4_DP_TAB_PTS];
    double tab_sd[V4_MAX_DP_TRIPS][V4_DP_TAB_PTS];
    int sd_elig_mask = 0;

    for (int k = 0; k < M; k++) {
        build_trip_perm_bank_v4(ins, depot_id, pool_tr[k], pool_ln[k], cap_ld, &banks_ld[k]);
        if (banks_ld[k].n_perms == 0) {
            if (best_exact_tot < 1e17) { *tot_time_out = best_exact_tot; return 1; }
            return 0;
        }
        int any_sd = 0;
        int try_sd = (banks_ld[k].min_opt_energy <= cap_sd + 1e-12);
        for (int g = 0; g <= max_g; g++) {
            double t0 = (double)g * V4_DP_TAB_STEP;
            double te; int bp;
            if (eval_best_perm_from_bank_v4(ins, depot_id, &banks_ld[k], t0, cap_ld, &te, &bp)) {
                tab_ld[k][g] = te - t0;
            } else {
                tab_ld[k][g] = 1e18;
            }
            if (try_sd && eval_best_perm_from_bank_v4(ins, depot_id, &banks_ld[k], t0, cap_sd, &te, &bp)) {
                tab_sd[k][g] = te - t0;
                any_sd = 1;
            } else {
                tab_sd[k][g] = 1e18;
            }
        }
        if (any_sd) sd_elig_mask |= (1 << k);
    }

    int n_states = 1 << M;
    int full = n_states - 1;
    double dp_ld[1 << V4_MAX_DP_TRIPS], dp_sd[1 << V4_MAX_DP_TRIPS];
    int16_t pk_ld[1 << V4_MAX_DP_TRIPS], pk_sd[1 << V4_MAX_DP_TRIPS];

    for (int s = 0; s < n_states; s++) {
        dp_ld[s] = 1e18; pk_ld[s] = -1;
        dp_sd[s] = 1e18; pk_sd[s] = -1;
    }
    dp_ld[0] = 0.0;
    dp_sd[0] = 0.0;

    for (int mask = 0; mask < full; mask++) {
        double t_cur = dp_ld[mask];
        if (t_cur >= max_dur) continue;
        int rem = full ^ mask;
        while (rem) {
            int k = __builtin_ctz((unsigned int)rem);
            rem &= (rem - 1);
            double dt = lerp_dp_tab_v4(tab_ld[k], max_g, t_cur);
            if (dt >= 1e17) continue;
            double te = t_cur + dt;
            int nxt = mask | (1 << k);
            if (te <= max_dur && te < dp_ld[nxt] - 1e-12) {
                dp_ld[nxt] = te;
                pk_ld[nxt] = (int16_t)k;
            }
        }
    }

    for (int mask = 0; mask < full; mask++) {
        if (mask & ~sd_elig_mask) continue;
        double t_cur = dp_sd[mask];
        if (t_cur >= max_dur) continue;
        int rem = sd_elig_mask & ~mask;
        while (rem) {
            int k = __builtin_ctz((unsigned int)rem);
            rem &= (rem - 1);
            double dt = lerp_dp_tab_v4(tab_sd[k], max_g, t_cur);
            if (dt >= 1e17) continue;
            double te = t_cur + dt;
            int nxt = mask | (1 << k);
            if (te <= max_dur && te < dp_sd[nxt] - 1e-12) {
                dp_sd[nxt] = te;
                pk_sd[nxt] = (int16_t)k;
            }
        }
    }

    int top_A[3] = {-1, -1, -1};
    double top_est[3] = {1e18, 1e18, 1e18};
    for (int A = 0; A <= full; A++) {
        int B = full ^ A;
        if (B & ~sd_elig_mask) continue;
        if (dp_ld[A] <= max_dur && dp_sd[B] <= max_dur) {
            double s = dp_ld[A] + dp_sd[B];
            if (s < top_est[2]) {
                int pos = 2;
                while (pos > 0 && s < top_est[pos - 1]) {
                    top_est[pos] = top_est[pos - 1];
                    top_A[pos] = top_A[pos - 1];
                    pos--;
                }
                top_est[pos] = s;
                top_A[pos] = A;
            }
        }
    }

    for (int rank = 0; rank < 3; rank++) {
        int best_A = top_A[rank];
        if (best_A < 0) break;
        int best_B = full ^ best_A;
        int n0 = __builtin_popcount((unsigned int)best_A);
        int n1 = __builtin_popcount((unsigned int)best_B);
        int seq0[V4_MAX_DP_TRIPS], seq1[V4_MAX_DP_TRIPS];
        int cA = best_A, cB = best_B, ok_r = 1;
        for (int s = n0 - 1; s >= 0; s--) {
            int k = pk_ld[cA]; if (k < 0) { ok_r = 0; break; }
            seq0[s] = k; cA ^= (1 << k);
        }
        for (int s = n1 - 1; s >= 0 && ok_r; s--) {
            int k = pk_sd[cB]; if (k < 0) { ok_r = 0; break; }
            seq1[s] = k; cB ^= (1 << k);
        }
        if (!ok_r) continue;

        int c_tr0[V4_MAX_DP_TRIPS][V4_MAX_TRIP_LEN], c_ln0[V4_MAX_DP_TRIPS];
        int c_tr1[V4_MAX_DP_TRIPS][V4_MAX_TRIP_LEN], c_ln1[V4_MAX_DP_TRIPS];
        double tv0 = 0.0, tv1 = 0.0;
        if (eval_exact_seq_from_banks_v4(ins, depot_id, cap_ld, max_dur, banks_ld, seq0, n0, c_tr0, c_ln0, &tv0)
            && eval_exact_seq_from_banks_v4(ins, depot_id, cap_sd, max_dur, banks_ld, seq1, n1, c_tr1, c_ln1, &tv1)) {
            if (tv0 + tv1 < best_exact_tot - 1e-12) {
                best_exact_tot = tv0 + tv1;
                *nt0_io = n0;
                for (int s = 0; s < n0; s++) {
                    len0[s] = c_ln0[s];
                    memcpy(tr0[s], c_tr0[s], sizeof(int) * (size_t)c_ln0[s]);
                }
                *nt1_io = n1;
                for (int s = 0; s < n1; s++) {
                    len1[s] = c_ln1[s];
                    memcpy(tr1[s], c_tr1[s], sizeof(int) * (size_t)c_ln1[s]);
                }
            }
        }
    }

    if (best_exact_tot >= 1e17) return 0;
    *tot_time_out = best_exact_tot;
    return 1;
}

static int eval_single_drone_array_v4(
    const EnvInstanceV4 *ins, int depot_id, int kind, int di,
    int nt, int (*tr)[V4_MAX_TRIP_LEN], const int *ln,
    double *prefix_t_out, double *tot_t_out
) {
    if (kind == 0 || (kind == 1 && di == 0)) {
        for (int t = 0; t < nt; t++) if (ln[t] > 0) return 0;
        if (prefix_t_out) prefix_t_out[0] = 0.0;
        *tot_t_out = 0.0;
        return 1;
    }
    double cap = (kind == 2 && di == 0) ? ins->large_bat : ins->small_bat;
    double max_dur = (kind == 2) ? ins->large_dur : ins->small_dur;
    double rad = (kind == 2) ? ins->large_rad : ins->small_rad;

    double t_cur = 0.0;
    for (int t = 0; t < nt; t++) {
        if (prefix_t_out) prefix_t_out[t] = t_cur;
        int L = ln[t];
        if (L <= 0) continue;
        for (int j = 0; j < L; j++) {
            if (ins->dist[depot_id][tr[t][j]] > rad) return 0;
        }
        double t_end, eng, fly_m;
        if (!eval_single_trip_v4(ins, depot_id, tr[t], L, t_cur, cap, &t_end, &eng, &fly_m)) {
            return 0;
        }
        t_cur = t_end;
        if (t_cur > max_dur) return 0;
    }
    if (prefix_t_out) prefix_t_out[nt] = t_cur;
    *tot_t_out = t_cur;
    return 1;
}

static int optimize_small_trip_perm_v4(
    const EnvInstanceV4 *ins, int depot_id, double t_start, double cap,
    int *trip, int L, double *new_end_out
) {
    if (L < 2 || L > 4) return 0;
    int orig[4], cand[4], best_arr[4];
    for (int i = 0; i < L; i++) { orig[i] = trip[i]; best_arr[i] = trip[i]; }
    double best_end, eng, fm;
    if (!eval_single_trip_v4(ins, depot_id, orig, L, t_start, cap, &best_end, &eng, &fm)) return 0;
    int changed = 0;

    int raw_cnt = (L == 2) ? 2 : ((L == 3) ? 6 : 24);
    for (int k = 1; k < raw_cnt; k++) {
        for (int i = 0; i < L; i++) {
            int idx = (L == 2) ? V4_P2_TAB[k][i] : ((L == 3) ? V4_P3_TAB[k][i] : V4_P4_TAB[k][i]);
            cand[i] = orig[idx];
        }
        double te;
        if (eval_single_trip_v4(ins, depot_id, cand, L, t_start, cap, &te, &eng, &fm) && te < best_end - 1e-9) {
            best_end = te;
            memcpy(best_arr, cand, sizeof(int) * (size_t)L);
            changed = 1;
        }
    }
    if (changed) {
        for (int i = 0; i < L; i++) trip[i] = best_arr[i];
    }
    if (new_end_out) *new_end_out = best_end;
    return changed;
}

/* Upgraded Move A for L >= 5: Exact Wind-Aware 2-Opt */
static int optimize_long_trip_2opt_v4(
    const EnvInstanceV4 *ins, int depot_id, double t_start, double cap,
    int *trip, int L, double *new_end_out
) {
    if (L < 5 || L > V4_MAX_TRIP_LEN) return 0;
    double best_end, eng, fm;
    if (!eval_single_trip_v4(ins, depot_id, trip, L, t_start, cap, &best_end, &eng, &fm)) return 0;

    int any_changed = 0;
    int cand[V4_MAX_TRIP_LEN];
    for (int iter = 0; iter < 8; iter++) {
        int imp = 0;
        int best_i = -1, best_j = -1;
        double iter_best_end = best_end;
        for (int i = 0; i < L - 1; i++) {
            for (int j = i + 1; j < L; j++) {
                memcpy(cand, trip, sizeof(int) * (size_t)L);
                int a = i, b = j;
                while (a < b) {
                    int tmp = cand[a]; cand[a] = cand[b]; cand[b] = tmp;
                    a++; b--;
                }
                double te;
                if (eval_single_trip_v4(ins, depot_id, cand, L, t_start, cap, &te, &eng, &fm)
                    && te < iter_best_end - 1e-9) {
                    iter_best_end = te;
                    best_i = i;
                    best_j = j;
                    imp = 1;
                }
            }
        }
        if (!imp) break;
        int a = best_i, b = best_j;
        while (a < b) {
            int tmp = trip[a]; trip[a] = trip[b]; trip[b] = tmp;
            a++; b--;
        }
        best_end = iter_best_end;
        any_changed = 1;
    }
    if (new_end_out) *new_end_out = best_end;
    return any_changed;
}

static void strip_empty_local_v4(int *nt_p, int tr[V4_MAX_TRIPS_PER_DRONE][V4_MAX_TRIP_LEN], int ln[V4_MAX_TRIPS_PER_DRONE]) {
    int w = 0, nt = *nt_p;
    for (int t = 0; t < nt; t++) {
        if (ln[t] > 0) {
            if (w != t) {
                memcpy(tr[w], tr[t], sizeof(int) * (size_t)ln[t]);
                ln[w] = ln[t];
            }
            w++;
        }
    }
    *nt_p = w;
}

static double polish_station_routes_v4(const ALNSInstanceV4 *ins, ALNSSolutionV4 *sol, int si, int max_passes) {
    const EnvInstanceV4 *base = &ins->base;
    int kind = sol->station_types[si];
    if (kind == 0) {
        eval_station_v4(ins, sol, si);
        return 0.0;
    }
    int depot_id = base->station_ids[si];
    int nt[2] = { sol->n_trips[si][0], sol->n_trips[si][1] };
    int (*trs[2])[V4_MAX_TRIP_LEN] = { sol->trips[si][0], sol->trips[si][1] };
    int *lns[2] = { sol->trip_len[si][0], sol->trip_len[si][1] };
    double dr_t[2] = { 0.0, 0.0 };
    double pref[2][V4_MAX_TRIPS_PER_DRONE + 1];

    for (int di = 0; di < 2; di++) {
        if (!eval_single_drone_array_v4(base, depot_id, kind, di, nt[di], trs[di], lns[di], pref[di], &dr_t[di])) {
            eval_station_v4(ins, sol, si);
            return 1e18;
        }
    }

    int d_start = (kind == 2) ? 0 : 1;

    for (int pass = 0; pass < max_passes; pass++) {
        int improved = 0;

        /* Move A: Exact L!-Permutation (L<=4) + Exact Wind-Aware 2-Opt (L>=5) */
        for (int di = d_start; di <= 1; di++) {
            double cap = (kind == 2 && di == 0) ? base->large_bat : base->small_bat;
            for (int t = 0; t < nt[di]; t++) {
                int L = lns[di][t];
                if (L < 2) continue;
                int bak[V4_MAX_TRIP_LEN];
                memcpy(bak, trs[di][t], sizeof(int) * (size_t)L);
                double te_dummy = 0.0;
                int chg = (L <= 4)
                    ? optimize_small_trip_perm_v4(base, depot_id, pref[di][t], cap, trs[di][t], L, &te_dummy)
                    : optimize_long_trip_2opt_v4(base, depot_id, pref[di][t], cap, trs[di][t], L, &te_dummy);
                if (chg) {
                    double cand_dt;
                    if (eval_single_drone_array_v4(base, depot_id, kind, di, nt[di], trs[di], lns[di], pref[di], &cand_dt)
                        && cand_dt < dr_t[di] - 1e-9) {
                        dr_t[di] = cand_dt;
                        improved = 1;
                    } else {
                        memcpy(trs[di][t], bak, sizeof(int) * (size_t)L);
                        eval_single_drone_array_v4(base, depot_id, kind, di, nt[di], trs[di], lns[di], pref[di], &dr_t[di]);
                    }
                }
            }
        }

        /* Move C: Whole-Trip Stub Dissolution across LD & SD */
        for (int s_di = 1; s_di >= d_start; s_di--) {
            for (int st_i = 0; st_i < nt[s_di]; st_i++) {
                int L = lns[s_di][st_i];
                if (L <= 0 || L > 3) continue;

                int bak0_tr[V4_MAX_TRIPS_PER_DRONE][V4_MAX_TRIP_LEN], bak0_ln[V4_MAX_TRIPS_PER_DRONE];
                int bak1_tr[V4_MAX_TRIPS_PER_DRONE][V4_MAX_TRIP_LEN], bak1_ln[V4_MAX_TRIPS_PER_DRONE];
                int bak_nt0 = nt[0], bak_nt1 = nt[1];
                double orig_tot = dr_t[0] + dr_t[1];
                if (nt[0] > 0) {
                    memcpy(bak0_tr, trs[0], sizeof(int) * V4_MAX_TRIP_LEN * (size_t)nt[0]);
                    memcpy(bak0_ln, lns[0], sizeof(int) * (size_t)nt[0]);
                }
                if (nt[1] > 0) {
                    memcpy(bak1_tr, trs[1], sizeof(int) * V4_MAX_TRIP_LEN * (size_t)nt[1]);
                    memcpy(bak1_ln, lns[1], sizeof(int) * (size_t)nt[1]);
                }

                int orphans[3];
                for (int k = 0; k < L; k++) orphans[k] = trs[s_di][st_i][k];
                lns[s_di][st_i] = 0;

                double cur_d_t[2] = { dr_t[0], dr_t[1] };
                eval_single_drone_array_v4(base, depot_id, kind, s_di, nt[s_di], trs[s_di], lns[s_di], pref[s_di], &cur_d_t[s_di]);

                int all_placed = 1;
                for (int oi = 0; oi < L; oi++) {
                    int nid = orphans[oi];
                    int best_dd = -1, best_dt = -1, best_dp = -1;
                    double best_inc = 1e18;
                    for (int d_di = d_start; d_di <= 1; d_di++) {
                        int max_trip_L = (kind == 2 && d_di == 0) ? 8 : 6;
                        if (max_trip_L > V4_MAX_TRIP_LEN) max_trip_L = V4_MAX_TRIP_LEN;
                        for (int dt_i = 0; dt_i < nt[d_di]; dt_i++) {
                            if (d_di == s_di && dt_i == st_i) continue;
                            int dL = lns[d_di][dt_i];
                            if (dL <= 0 || dL >= max_trip_L) continue;
                            for (int dp = 0; dp <= dL; dp++) {
                                for (int k = dL; k > dp; k--) trs[d_di][dt_i][k] = trs[d_di][dt_i][k - 1];
                                trs[d_di][dt_i][dp] = nid;
                                lns[d_di][dt_i]++;

                                double new_dt_val;
                                if (eval_single_drone_array_v4(base, depot_id, kind, d_di, nt[d_di], trs[d_di], lns[d_di], NULL, &new_dt_val)) {
                                    double inc = new_dt_val - cur_d_t[d_di];
                                    if (inc < best_inc) {
                                        best_inc = inc;
                                        best_dd = d_di; best_dt = dt_i; best_dp = dp;
                                    }
                                }

                                for (int k = dp; k < dL; k++) trs[d_di][dt_i][k] = trs[d_di][dt_i][k + 1];
                                lns[d_di][dt_i]--;
                            }
                        }
                    }
                    if (best_dd < 0) {
                        all_placed = 0;
                        break;
                    }
                    int dL = lns[best_dd][best_dt];
                    for (int k = dL; k > best_dp; k--) trs[best_dd][best_dt][k] = trs[best_dd][best_dt][k - 1];
                    trs[best_dd][best_dt][best_dp] = nid;
                    lns[best_dd][best_dt]++;
                    eval_single_drone_array_v4(base, depot_id, kind, best_dd, nt[best_dd], trs[best_dd], lns[best_dd], pref[best_dd], &cur_d_t[best_dd]);
                }

                if (all_placed && (cur_d_t[0] + cur_d_t[1] < orig_tot - 1e-9)) {
                    dr_t[0] = cur_d_t[0]; dr_t[1] = cur_d_t[1];
                    eval_single_drone_array_v4(base, depot_id, kind, 0, nt[0], trs[0], lns[0], pref[0], &dr_t[0]);
                    eval_single_drone_array_v4(base, depot_id, kind, 1, nt[1], trs[1], lns[1], pref[1], &dr_t[1]);
                    improved = 1;
                } else {
                    nt[0] = bak_nt0; nt[1] = bak_nt1;
                    if (nt[0] > 0) {
                        memcpy(trs[0], bak0_tr, sizeof(int) * V4_MAX_TRIP_LEN * (size_t)nt[0]);
                        memcpy(lns[0], bak0_ln, sizeof(int) * (size_t)nt[0]);
                    }
                    if (nt[1] > 0) {
                        memcpy(trs[1], bak1_tr, sizeof(int) * V4_MAX_TRIP_LEN * (size_t)nt[1]);
                        memcpy(lns[1], bak1_ln, sizeof(int) * (size_t)nt[1]);
                    }
                    eval_single_drone_array_v4(base, depot_id, kind, 0, nt[0], trs[0], lns[0], pref[0], &dr_t[0]);
                    eval_single_drone_array_v4(base, depot_id, kind, 1, nt[1], trs[1], lns[1], pref[1], &dr_t[1]);
                }
            }
        }

        /* Move D: Or-opt-1 & Or-opt-2 Relocate across trips & drones */
        for (int d_sc = d_start; d_sc <= 1; d_sc++) {
            if (nt[d_sc] < V4_MAX_TRIPS_PER_DRONE - 2 && (nt[d_sc] == 0 || lns[d_sc][nt[d_sc] - 1] > 0)) {
                lns[d_sc][nt[d_sc]] = 0;
                nt[d_sc]++;
                pref[d_sc][nt[d_sc]] = dr_t[d_sc];
            }
        }

        for (int seg_len = 1; seg_len <= 2; seg_len++) {
            for (int s_di = d_start; s_di <= 1; s_di++) {
                for (int st_i = 0; st_i < nt[s_di]; st_i++) {
                    for (int sp = 0; sp + seg_len <= lns[s_di][st_i]; sp++) {
                        int seg[2];
                        for (int k = 0; k < seg_len; k++) seg[k] = trs[s_di][st_i][sp + k];
                        int old_sL = lns[s_di][st_i];
                        for (int k = sp; k < old_sL - seg_len; k++) trs[s_di][st_i][k] = trs[s_di][st_i][k + seg_len];
                        lns[s_di][st_i] -= seg_len;

                        double new_st_d;
                        if (!eval_single_drone_array_v4(base, depot_id, kind, s_di, nt[s_di], trs[s_di], lns[s_di], NULL, &new_st_d)) {
                            for (int k = old_sL - 1; k >= sp + seg_len; k--) trs[s_di][st_i][k] = trs[s_di][st_i][k - seg_len];
                            for (int k = 0; k < seg_len; k++) trs[s_di][st_i][sp + k] = seg[k];
                            lns[s_di][st_i] = old_sL;
                            continue;
                        }

                        int best_dd = -1, best_dt = -1, best_dp = -1, best_rev = 0;
                        double best_tot = dr_t[0] + dr_t[1] - 1e-9;

                        for (int d_di = d_start; d_di <= 1; d_di++) {
                            int max_L = (kind == 2 && d_di == 0) ? 8 : 6;
                            if (max_L > V4_MAX_TRIP_LEN) max_L = V4_MAX_TRIP_LEN;
                            for (int dt_i = 0; dt_i < nt[d_di]; dt_i++) {
                                if (lns[d_di][dt_i] + seg_len > max_L) continue;
                                if (s_di == d_di && st_i == dt_i && old_sL == seg_len) continue;
                                for (int dp = 0; dp <= lns[d_di][dt_i]; dp++) {
                                    if (s_di == d_di && st_i == dt_i && dp == sp) continue;
                                    int n_rev = (seg_len == 2) ? 2 : 1;
                                    for (int rev = 0; rev < n_rev; rev++) {
                                        int cur_dL = lns[d_di][dt_i];
                                        for (int k = cur_dL + seg_len - 1; k >= dp + seg_len; k--) {
                                            trs[d_di][dt_i][k] = trs[d_di][dt_i][k - seg_len];
                                        }
                                        if (!rev) {
                                            for (int k = 0; k < seg_len; k++) trs[d_di][dt_i][dp + k] = seg[k];
                                        } else {
                                            trs[d_di][dt_i][dp] = seg[1]; trs[d_di][dt_i][dp + 1] = seg[0];
                                        }
                                        lns[d_di][dt_i] += seg_len;

                                        double cand_dd_t;
                                        if (eval_single_drone_array_v4(base, depot_id, kind, d_di, nt[d_di], trs[d_di], lns[d_di], NULL, &cand_dd_t)) {
                                            double tot = (s_di == d_di) ? (cand_dd_t + dr_t[1 - d_di]) : (new_st_d + cand_dd_t);
                                            if (tot < best_tot) {
                                                best_tot = tot;
                                                best_dd = d_di; best_dt = dt_i; best_dp = dp; best_rev = rev;
                                            }
                                        }

                                        for (int k = dp; k < cur_dL; k++) trs[d_di][dt_i][k] = trs[d_di][dt_i][k + seg_len];
                                        lns[d_di][dt_i] = cur_dL;
                                    }
                                }
                            }
                        }

                        if (best_dd >= 0) {
                            int cur_dL = lns[best_dd][best_dt];
                            for (int k = cur_dL + seg_len - 1; k >= best_dp + seg_len; k--) {
                                trs[best_dd][best_dt][k] = trs[best_dd][best_dt][k - seg_len];
                            }
                            if (!best_rev) {
                                for (int k = 0; k < seg_len; k++) trs[best_dd][best_dt][best_dp + k] = seg[k];
                            } else {
                                trs[best_dd][best_dt][best_dp] = seg[1]; trs[best_dd][best_dt][best_dp + 1] = seg[0];
                            }
                            lns[best_dd][best_dt] += seg_len;
                            eval_single_drone_array_v4(base, depot_id, kind, s_di, nt[s_di], trs[s_di], lns[s_di], pref[s_di], &dr_t[s_di]);
                            if (best_dd != s_di) {
                                eval_single_drone_array_v4(base, depot_id, kind, best_dd, nt[best_dd], trs[best_dd], lns[best_dd], pref[best_dd], &dr_t[best_dd]);
                            }
                            improved = 1;
                            if (lns[s_di][st_i] == 0) break;
                            sp--;
                        } else {
                            for (int k = old_sL - 1; k >= sp + seg_len; k--) trs[s_di][st_i][k] = trs[s_di][st_i][k - seg_len];
                            for (int k = 0; k < seg_len; k++) trs[s_di][st_i][sp + k] = seg[k];
                            lns[s_di][st_i] = old_sL;
                        }
                    }
                }
            }
        }

        /* Move E: (1,1) Swap + Forward/Reversed 2-opt* Tail Exchange */
        for (int di1 = d_start; di1 <= 1; di1++) {
            for (int t1 = 0; t1 < nt[di1]; t1++) {
                if (lns[di1][t1] == 0) continue;
                for (int di2 = di1; di2 <= 1; di2++) {
                    int t2_start = (di2 == di1) ? (t1 + 1) : 0;
                    for (int t2 = t2_start; t2 < nt[di2]; t2++) {
                        if (lns[di2][t2] == 0) continue;

                        for (int p1 = 0; p1 < lns[di1][t1]; p1++) {
                            for (int p2 = 0; p2 < lns[di2][t2]; p2++) {
                                int z = trs[di1][t1][p1];
                                trs[di1][t1][p1] = trs[di2][t2][p2];
                                trs[di2][t2][p2] = z;

                                double c1, c2 = 0.0;
                                int ok1 = eval_single_drone_array_v4(base, depot_id, kind, di1, nt[di1], trs[di1], lns[di1], NULL, &c1);
                                int ok2 = (di1 == di2) ? ok1 : eval_single_drone_array_v4(base, depot_id, kind, di2, nt[di2], trs[di2], lns[di2], NULL, &c2);
                                double tot = (di1 == di2) ? (c1 + dr_t[1 - di1]) : (c1 + c2);
                                if (ok1 && ok2 && tot < dr_t[0] + dr_t[1] - 1e-9) {
                                    eval_single_drone_array_v4(base, depot_id, kind, di1, nt[di1], trs[di1], lns[di1], pref[di1], &dr_t[di1]);
                                    if (di2 != di1) eval_single_drone_array_v4(base, depot_id, kind, di2, nt[di2], trs[di2], lns[di2], pref[di2], &dr_t[di2]);
                                    improved = 1;
                                } else {
                                    z = trs[di1][t1][p1];
                                    trs[di1][t1][p1] = trs[di2][t2][p2];
                                    trs[di2][t2][p2] = z;
                                }
                            }
                        }

                        int L1 = lns[di1][t1], L2 = lns[di2][t2];
                        if (L1 >= 2 && L2 >= 2) {
                            int bak1[V4_MAX_TRIP_LEN], bak2[V4_MAX_TRIP_LEN];
                            memcpy(bak1, trs[di1][t1], sizeof(int) * (size_t)L1);
                            memcpy(bak2, trs[di2][t2], sizeof(int) * (size_t)L2);
                            int done_2opt_s = 0;
                            for (int s1 = 1; s1 < L1 && !done_2opt_s; s1++) {
                                for (int s2 = 1; s2 < L2 && !done_2opt_s; s2++) {
                                    int nL1 = s1 + (L2 - s2);
                                    int nL2 = s2 + (L1 - s1);
                                    if (nL1 > 8 || nL2 > 8 || nL1 > V4_MAX_TRIP_LEN || nL2 > V4_MAX_TRIP_LEN) continue;
                                    for (int rev_t = 0; rev_t < 2; rev_t++) {
                                        if (!rev_t) {
                                            for (int k = 0; k < L2 - s2; k++) trs[di1][t1][s1 + k] = bak2[s2 + k];
                                            for (int k = 0; k < L1 - s1; k++) trs[di2][t2][s2 + k] = bak1[s1 + k];
                                        } else {
                                            for (int k = 0; k < L2 - s2; k++) trs[di1][t1][s1 + k] = bak2[L2 - 1 - k];
                                            for (int k = 0; k < L1 - s1; k++) trs[di2][t2][s2 + k] = bak1[L1 - 1 - k];
                                        }
                                        lns[di1][t1] = nL1;
                                        lns[di2][t2] = nL2;

                                        double c1, c2 = 0.0;
                                        int ok1 = eval_single_drone_array_v4(base, depot_id, kind, di1, nt[di1], trs[di1], lns[di1], NULL, &c1);
                                        int ok2 = (di1 == di2) ? ok1 : eval_single_drone_array_v4(base, depot_id, kind, di2, nt[di2], trs[di2], lns[di2], NULL, &c2);
                                        double tot = (di1 == di2) ? (c1 + dr_t[1 - di1]) : (c1 + c2);
                                        if (ok1 && ok2 && tot < dr_t[0] + dr_t[1] - 1e-9) {
                                            eval_single_drone_array_v4(base, depot_id, kind, di1, nt[di1], trs[di1], lns[di1], pref[di1], &dr_t[di1]);
                                            if (di2 != di1) eval_single_drone_array_v4(base, depot_id, kind, di2, nt[di2], trs[di2], lns[di2], pref[di2], &dr_t[di2]);
                                            improved = 1;
                                            done_2opt_s = 1;
                                            break;
                                        } else {
                                            memcpy(trs[di1][t1], bak1, sizeof(int) * (size_t)L1);
                                            memcpy(trs[di2][t2], bak2, sizeof(int) * (size_t)L2);
                                            lns[di1][t1] = L1;
                                            lns[di2][t2] = L2;
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }

        /* Move F: Joint 2-Drone Wind-Phase Bitmask DP (strictly capped at total_trips <= 12) */
        strip_empty_local_v4(&nt[0], trs[0], lns[0]);
        strip_empty_local_v4(&nt[1], trs[1], lns[1]);
        if (base->wind.enabled && (nt[0] + nt[1]) <= V4_MAX_DP_TRIPS) {
            double dp_tot = 0.0;
            if (dp_station_two_drone_wind_v4(base, si, kind, &nt[0], trs[0], lns[0],
                                             &nt[1], trs[1], lns[1], &dp_tot)
                && dp_tot < dr_t[0] + dr_t[1] - 1e-9) {
                eval_single_drone_array_v4(base, depot_id, kind, 0, nt[0], trs[0], lns[0], pref[0], &dr_t[0]);
                eval_single_drone_array_v4(base, depot_id, kind, 1, nt[1], trs[1], lns[1], pref[1], &dr_t[1]);
                improved = 1;
            }
        }

        if (!improved) break;
    }

    strip_empty_local_v4(&nt[0], trs[0], lns[0]);
    strip_empty_local_v4(&nt[1], trs[1], lns[1]);
    sol->n_trips[si][0] = nt[0];
    sol->n_trips[si][1] = nt[1];
    eval_station_v4(ins, sol, si);
    return sol->dr_time[si][0] + sol->dr_time[si][1];
}

/* =========================================================================
 * 5. Instance Initialization (`alns_init_instance_v4`)
 * ========================================================================= */
static void alns_init_instance_v4(ALNSInstanceV4 *ins, const EnvInstanceV4 *raw_ins) {
    memset(ins, 0, sizeof(*ins));
    ins->base = *raw_ins;
    EnvInstanceV4 *base = &ins->base;
    int N = base->n_targets;
    int S = base->n_stations;

    for (int i = 0; i < V4_MAX_NODES; i++) ins->node_to_tidx[i] = -1;
    for (int j = 0; j < N; j++) {
        int tid = base->target_ids[j];
        if (tid >= 0 && tid < V4_MAX_NODES) ins->node_to_tidx[tid] = j;
    }

    /* KNN-16 and nn3_avg_dist */
    for (int j = 0; j < N; j++) {
        int tid = base->target_ids[j];
        double best_d[V4_KNN_K];
        int best_k[V4_KNN_K];
        int cnt = 0;
        for (int k = 0; k < N; k++) {
            if (k == j) continue;
            double d = base->dist[tid][base->target_ids[k]];
            int pos = cnt;
            if (cnt < V4_KNN_K) {
                cnt++;
            } else if (d >= best_d[V4_KNN_K - 1]) {
                continue;
            } else {
                pos = V4_KNN_K - 1;
            }
            while (pos > 0 && d < best_d[pos - 1]) {
                best_d[pos] = best_d[pos - 1];
                best_k[pos] = best_k[pos - 1];
                pos--;
            }
            best_d[pos] = d;
            best_k[pos] = k;
        }
        base->knn_cnt[j] = cnt;
        for (int m = 0; m < cnt; m++) base->knn_j[j][m] = best_k[m];
        int n3 = (cnt < 3) ? cnt : 3;
        double sum3 = 0.0;
        for (int m = 0; m < n3; m++) sum3 += best_d[m];
        base->nn3_avg_dist[j] = (n3 > 0) ? (sum3 / (double)n3) : 1500.0;
    }

    /* Coverage bitboards & covering stations per target */
    ins->n_words = (N + 63) / 64;
    if (ins->n_words < 1) ins->n_words = 1;
    if (ins->n_words > V4_BITWORDS) ins->n_words = V4_BITWORDS;
    for (int j = 0; j < N; j++) {
        ins->all_targets_mask[j >> 6] |= (1ULL << (j & 63));
    }

    for (int s = 0; s < S; s++) {
        int sid = base->station_ids[s];
        for (int j = 0; j < N; j++) {
            int tid = base->target_ids[j];
            double d = base->dist[sid][tid];
            if (d <= base->small_rad) ins->cov_mask[s][1][j >> 6] |= (1ULL << (j & 63));
            if (d <= base->large_rad) ins->cov_mask[s][2][j >> 6] |= (1ULL << (j & 63));
        }
    }

    for (int j = 0; j < N; j++) {
        int tid = base->target_ids[j];
        for (int tier = 0; tier < 2; tier++) {
            double rad = (tier == 0) ? base->small_rad : base->large_rad;
            int cnt = 0;
            double d_arr[V4_MAX_STATIONS];
            int s_arr[V4_MAX_STATIONS];
            for (int s = 0; s < S; s++) {
                double d = base->dist[base->station_ids[s]][tid];
                if (d <= rad) {
                    int pos = cnt++;
                    while (pos > 0 && d < d_arr[pos - 1]) {
                        d_arr[pos] = d_arr[pos - 1];
                        s_arr[pos] = s_arr[pos - 1];
                        pos--;
                    }
                    d_arr[pos] = d;
                    s_arr[pos] = s;
                }
            }
            ins->cov_cnt[j][tier] = cnt;
            for (int m = 0; m < cnt; m++) ins->cov_sts[j][tier][m] = s_arr[m];
        }
    }

    /* Station neighbor ordering, mean_st_dist, overlap fraction, wind asymmetry */
    double sum_sd = 0.0;
    int cnt_sd = 0;
    for (int s = 0; s < S; s++) {
        int sid = base->station_ids[s];
        double d_arr[V4_MAX_STATIONS];
        int o_arr[V4_MAX_STATIONS];
        for (int s2 = 0; s2 < S; s2++) {
            double d = base->dist[sid][base->station_ids[s2]];
            if (s2 > s) { sum_sd += d; cnt_sd++; }
            int pos = s2;
            while (pos > 0 && d < d_arr[pos - 1]) {
                d_arr[pos] = d_arr[pos - 1];
                o_arr[pos] = o_arr[pos - 1];
                pos--;
            }
            d_arr[pos] = d;
            o_arr[pos] = s2;
        }
        for (int m = 0; m < S; m++) ins->st_nbrs[s][m] = o_arr[m];
    }
    ins->mean_st_dist = (cnt_sd > 0) ? (sum_sd / (double)cnt_sd) : 2000.0;

    double max_pd = 1.0;
    for (int j = 0; j < N; j++) {
        int t1 = base->target_ids[j];
        for (int k = j + 1; k < N; k++) {
            double d = base->dist[t1][base->target_ids[k]];
            if (d > max_pd) max_pd = d;
        }
        for (int s = 0; s < S; s++) {
            double d = base->dist[t1][base->station_ids[s]];
            if (d > max_pd) max_pd = d;
        }
    }
    ins->max_pair_dist = max_pd;

    /* 8-Phase black-box round-trip proxy table */
    double phase_span = (base->large_dur > 1.0) ? base->large_dur : 600.0;
    for (int s = 0; s < S; s++) {
        int sid = base->station_ids[s];
        for (int j = 0; j < N; j++) {
            int tid = base->target_ids[j];
            double d = base->dist[sid][tid];
            if (d > base->large_rad) {
                for (int p = 0; p < V4_PHASES; p++) ins->st_rt_phase[s][j][p] = 1e9;
                ins->st_rt_min[s][j] = 1e9;
                ins->st_rt_mean[s][j] = 1e9;
            } else if (!base->wind.enabled) {
                double rt = 2.0 * d / base->speed_m_per_min;
                for (int p = 0; p < V4_PHASES; p++) ins->st_rt_phase[s][j][p] = rt;
                ins->st_rt_min[s][j] = rt;
                ins->st_rt_mean[s][j] = rt;
            } else {
                double r_min = 1e18, r_sum = 0.0;
                for (int p = 0; p < V4_PHASES; p++) {
                    double t0 = (double)p * (phase_span / (double)V4_PHASES);
                    double dg = fast_leg_minutes_1pt_v4(base, sid, tid, t0);
                    double dr = fast_leg_minutes_1pt_v4(base, tid, sid, t0 + dg + base->svc_time[tid]);
                    double rt = dg + dr;
                    ins->st_rt_phase[s][j][p] = rt;
                    if (rt < r_min) r_min = rt;
                    r_sum += rt;
                }
                ins->st_rt_min[s][j] = r_min;
                ins->st_rt_mean[s][j] = r_sum / (double)V4_PHASES;
            }
        }
    }

    /* Station-station overlap & black-box wind asymmetry */
    for (int s1 = 0; s1 < S; s1++) {
        int id1 = base->station_ids[s1];
        for (int s2 = 0; s2 < S; s2++) {
            int id2 = base->station_ids[s2];
            int inter_c = 0, union_c = 0;
            for (int w = 0; w < ins->n_words; w++) {
                uint64_t m1 = ins->cov_mask[s1][2][w];
                uint64_t m2 = ins->cov_mask[s2][2][w];
                inter_c += __builtin_popcountll(m1 & m2);
                union_c += __builtin_popcountll(m1 | m2);
            }
            ins->st_overlap_frac[s1][s2] = (union_c > 0) ? ((double)inter_c / (double)union_c) : 0.0;

            if (s1 == s2 || !base->wind.enabled) {
                ins->st_asym_mean[s1][s2] = 0.0;
            } else {
                double sum_diff = 0.0, sum_tot = 0.0;
                for (int p = 0; p < V4_PHASES; p++) {
                    double t0 = (double)p * (phase_span / (double)V4_PHASES);
                    double t12 = fast_leg_minutes_1pt_v4(base, id1, id2, t0);
                    double t21 = fast_leg_minutes_1pt_v4(base, id2, id1, t0);
                    sum_diff += (t12 - t21);
                    sum_tot += (t12 + t21);
                }
                ins->st_asym_mean[s1][s2] = (sum_tot > 1e-9) ? (sum_diff / (0.5 * sum_tot)) : 0.0;
            }
        }
    }

    /* Mandatory service cost constant & admissible fixed-cost lower bound */
    double tot_svc_t = 0.0;
    for (int j = 0; j < N; j++) tot_svc_t += base->svc_time[base->target_ids[j]];
    ins->svc_cost_const = base->time_cost * tot_svc_t;

    double fc1 = alns_station_fixed_cost_v4(base, 1);
    double fc2 = alns_station_fixed_cost_v4(base, 2);
    double cap_rate = (fc2 / (2.0 * base->large_dur) < fc1 / base->small_dur)
                    ? (fc2 / (2.0 * base->large_dur))
                    : (fc1 / base->small_dur);
    double lb_cap = tot_svc_t * cap_rate;

    /* Rigorous LP dual packing lower bound on set-cover fixed cost */
    double rem_b[V4_MAX_STATIONS][3];
    for (int s = 0; s < S; s++) {
        rem_b[s][0] = 0.0;
        rem_b[s][1] = fc1;
        rem_b[s][2] = fc2;
    }
    int order_j[V4_MAX_NODES];
    for (int j = 0; j < N; j++) order_j[j] = j;
    for (int a = 0; a < N - 1; a++) {
        int best = a;
        int c_best = ins->cov_cnt[order_j[a]][1];
        for (int b = a + 1; b < N; b++) {
            int cb = ins->cov_cnt[order_j[b]][1];
            if (cb < c_best) { c_best = cb; best = b; }
        }
        if (best != a) { int tmp = order_j[a]; order_j[a] = order_j[best]; order_j[best] = tmp; }
    }
    double lb_dual = 0.0;
    for (int idx = 0; idx < N; idx++) {
        int j = order_j[idx];
        int w = j >> 6;
        uint64_t bit = 1ULL << (j & 63);
        double yj = 1e18;
        for (int s = 0; s < S; s++) {
            if (ins->cov_mask[s][1][w] & bit) {
                if (rem_b[s][1] < yj) yj = rem_b[s][1];
            }
            if (ins->cov_mask[s][2][w] & bit) {
                if (rem_b[s][2] < yj) yj = rem_b[s][2];
            }
        }
        if (yj > 0.0 && yj < 1e17) {
            lb_dual += yj;
            for (int s = 0; s < S; s++) {
                if (ins->cov_mask[s][1][w] & bit) rem_b[s][1] -= yj;
                if (ins->cov_mask[s][2][w] & bit) rem_b[s][2] -= yj;
            }
        }
    }
    double lb = (lb_dual > lb_cap) ? lb_dual : lb_cap;
    if (N > 0 && lb < fc1) lb = fc1;
    ins->min_fixed_cost_lb = lb;

    /* Generic black-box spatiotemporal wind grid statistics (ZERO vortex params!) */
    if (!base->wind.enabled) {
        ins->wind_bar_ratio = 0.0;
        ins->wind_cv = 0.0;
    } else {
        double minx = 1e18, maxx = -1e18, miny = 1e18, maxy = -1e18;
        for (int j = 0; j < N; j++) {
            int tid = base->target_ids[j];
            if (base->x[tid] < minx) minx = base->x[tid];
            if (base->x[tid] > maxx) maxx = base->x[tid];
            if (base->y[tid] < miny) miny = base->y[tid];
            if (base->y[tid] > maxy) maxy = base->y[tid];
        }
        for (int s = 0; s < S; s++) {
            int sid = base->station_ids[s];
            if (base->x[sid] < minx) minx = base->x[sid];
            if (base->x[sid] > maxx) maxx = base->x[sid];
            if (base->y[sid] < miny) miny = base->y[sid];
            if (base->y[sid] > maxy) maxy = base->y[sid];
        }
        double sum_w = 0.0, sum_w2 = 0.0;
        int cnt_w = 0;
        for (int ix = 0; ix < 4; ix++) {
            double px = minx + (maxx - minx) * ((double)ix + 0.5) / 4.0;
            for (int iy = 0; iy < 4; iy++) {
                double py = miny + (maxy - miny) * ((double)iy + 0.5) / 4.0;
                for (int p = 0; p < V4_PHASES; p++) {
                    double t0 = (double)p * (phase_span / (double)V4_PHASES);
                    double wx, wy;
                    eval_wind_vec_v4(&base->wind, px, py, t0, &wx, &wy);
                    double wm = sqrt(wx * wx + wy * wy);
                    sum_w += wm;
                    sum_w2 += wm * wm;
                    cnt_w++;
                }
            }
        }
        double mean_w = (cnt_w > 0) ? (sum_w / (double)cnt_w) : 0.0;
        double var_w = (cnt_w > 0) ? (sum_w2 / (double)cnt_w - mean_w * mean_w) : 0.0;
        if (var_w < 0.0) var_w = 0.0;
        double va = base->speed_m_per_min / 60.0;
        ins->wind_bar_ratio = (va > 1e-6) ? (mean_w / va) : 0.0;
        ins->wind_cv = (mean_w > 1e-9) ? (sqrt(var_w) / mean_w) : 0.0;
    }

    /* Deterministic Zobrist hashes for station configurations */
    uint64_t zseed = 0x56345A4F4252ULL;
    for (int s = 0; s < V4_MAX_STATIONS; s++) {
        for (int k = 0; k < 3; k++) {
            ins->zobrist_st[s][k] = alns_splitmix64_v4(&zseed);
        }
    }
}

/* =========================================================================
 * 6. Zero-Discard `reanchor_trip_v4` Helper
 * ========================================================================= */
static int reanchor_trip_v4(const ALNSInstanceV4 *ins, ALNSSolutionV4 *sol,
                            const int *trip_nodes, int len,
                            int dst_si, int dst_di,
                            int *peeled_out, int *n_peeled_out) {
    if (len <= 0 || len > V4_MAX_TRIP_LEN) return 0;
    const EnvInstanceV4 *base = &ins->base;
    int kind = sol->station_types[dst_si];
    if (kind == 0 || (kind == 1 && dst_di == 0)) return 0;
    int nt = sol->n_trips[dst_si][dst_di];
    if (nt >= V4_MAX_TRIPS_PER_DRONE) return 0;

    int depot_id = base->station_ids[dst_si];
    double rad = (kind == 2) ? base->large_rad : base->small_rad;
    double cap = (kind == 2 && dst_di == 0) ? base->large_bat : base->small_bat;
    double max_dur = (kind == 2) ? base->large_dur : base->small_dur;

    /* Ensure exact t_start of (dst_si, dst_di) */
    double t_start = 0.0;
    if (nt == 0) {
        t_start = 0.0;
        sol->dr_time[dst_si][dst_di] = 0.0;
    } else if (sol->dirty_station[dst_si] == 0 || sol->dirty_station[dst_si] == 2) {
        t_start = sol->dr_time[dst_si][dst_di];
    } else {
        double fly_tmp = 0.0;
        if (!eval_drone_schedule_v4(base, depot_id, kind, dst_di,
                                    (const int (*)[V4_MAX_TRIP_LEN])sol->trips[dst_si][dst_di],
                                    sol->trip_len[dst_si][dst_di], nt, &t_start, &fly_tmp)) {
            return 0;
        }
        sol->dr_time[dst_si][dst_di] = t_start;
        sol->dirty_station[dst_si] = 2;
    }

    int n_out = 0, out_idx = -1;
    for (int i = 0; i < len; i++) {
        if (base->dist[depot_id][trip_nodes[i]] > rad) {
            n_out++;
            out_idx = i;
        }
    }
    if (n_out >= 2 || (n_out == 1 && len == 1)) return 0;

    /* Try full trip: forward & reversed */
    if (n_out == 0) {
        int rev[V4_MAX_TRIP_LEN];
        double te_f = 1e18, te_r = 1e18, eng_tmp, fly_tmp;
        int ok_f = eval_single_trip_v4(base, depot_id, trip_nodes, len, t_start, cap, &te_f, &eng_tmp, &fly_tmp)
                   && (te_f <= max_dur);
        int ok_r = 0;
        if (len >= 2) {
            for (int i = 0; i < len; i++) rev[i] = trip_nodes[len - 1 - i];
            ok_r = eval_single_trip_v4(base, depot_id, rev, len, t_start, cap, &te_r, &eng_tmp, &fly_tmp)
                   && (te_r <= max_dur);
        }
        if (ok_f || ok_r) {
            if (ok_r && (!ok_f || te_r < te_f)) {
                memcpy(sol->trips[dst_si][dst_di][nt], rev, sizeof(int) * (size_t)len);
                sol->dr_time[dst_si][dst_di] = te_r;
            } else {
                memcpy(sol->trips[dst_si][dst_di][nt], trip_nodes, sizeof(int) * (size_t)len);
                sol->dr_time[dst_si][dst_di] = te_f;
            }
            sol->trip_len[dst_si][dst_di][nt] = len;
            sol->n_trips[dst_si][dst_di] = nt + 1;
            sol->dirty_station[dst_si] = 2;
            return 1;
        }
    }

    /* 1-node peel fallback (keeps len-1 nodes intact) */
    if (len >= 2) {
        int peel_order[V4_MAX_TRIP_LEN];
        int n_try = 0;
        if (n_out == 1) {
            peel_order[n_try++] = out_idx;
        } else {
            double scores[V4_MAX_TRIP_LEN];
            for (int i = 0; i < len; i++) {
                int nid = trip_nodes[i];
                scores[i] = base->dist[depot_id][nid] + base->svc_energy[nid] * 3000.0;
                peel_order[i] = i;
            }
            for (int a = 0; a < len - 1; a++) {
                int best = a;
                for (int b = a + 1; b < len; b++) {
                    if (scores[b] > scores[best]) best = b;
                }
                if (best != a) {
                    double ts = scores[a]; scores[a] = scores[best]; scores[best] = ts;
                    int ti = peel_order[a]; peel_order[a] = peel_order[best]; peel_order[best] = ti;
                }
            }
            n_try = (len <= 4) ? len : 2;
        }

        int sub_f[V4_MAX_TRIP_LEN], sub_r[V4_MAX_TRIP_LEN];
        int sub_len = len - 1;
        double best_te = 1e18;
        int best_peel_k = -1;
        int best_arr[V4_MAX_TRIP_LEN];

        for (int ti = 0; ti < n_try; ti++) {
            int pk = peel_order[ti];
            int w = 0;
            for (int i = 0; i < len; i++) {
                if (i != pk) sub_f[w++] = trip_nodes[i];
            }
            double te_f = 1e18, te_r = 1e18, eng_tmp, fly_tmp;
            int ok_f = eval_single_trip_v4(base, depot_id, sub_f, sub_len, t_start, cap, &te_f, &eng_tmp, &fly_tmp)
                       && (te_f <= max_dur);
            if (ok_f && te_f < best_te) {
                best_te = te_f;
                best_peel_k = pk;
                memcpy(best_arr, sub_f, sizeof(int) * (size_t)sub_len);
            }
            if (sub_len >= 2) {
                for (int i = 0; i < sub_len; i++) sub_r[i] = sub_f[sub_len - 1 - i];
                int ok_r = eval_single_trip_v4(base, depot_id, sub_r, sub_len, t_start, cap, &te_r, &eng_tmp, &fly_tmp)
                           && (te_r <= max_dur);
                if (ok_r && te_r < best_te) {
                    best_te = te_r;
                    best_peel_k = pk;
                    memcpy(best_arr, sub_r, sizeof(int) * (size_t)sub_len);
                }
            }
        }

        if (best_peel_k >= 0) {
            memcpy(sol->trips[dst_si][dst_di][nt], best_arr, sizeof(int) * (size_t)sub_len);
            sol->trip_len[dst_si][dst_di][nt] = sub_len;
            sol->n_trips[dst_si][dst_di] = nt + 1;
            sol->dr_time[dst_si][dst_di] = best_te;
            sol->dirty_station[dst_si] = 2;
            if (peeled_out && n_peeled_out) {
                peeled_out[(*n_peeled_out)++] = trip_nodes[best_peel_k];
            }
            return 1;
        }
    }

    return 0;
}

/* =========================================================================
 * 7. Initializers: A0 Equal-Start Greedy (`alns_build_greedy_v4`)
 *                  A1 Constructive C1-C3 (`alns_build_constructive_c123_v4`)
 * ========================================================================= */
static void clear_solution_routes_v4(ALNSSolutionV4 *sol, const int *st_types, int S) {
    memset(sol, 0, sizeof(*sol));
    for (int s = 0; s < S; s++) {
        sol->station_types[s] = st_types[s];
        sol->dirty_station[s] = 1;
    }
}

static int pack_drone_trips_exact_v4(const EnvInstanceV4 *base, int depot_id, int kind, int di,
                                     const int *group_tids, int group_cnt,
                                     int trips_out[V4_MAX_TRIPS_PER_DRONE][V4_MAX_TRIP_LEN],
                                     int lens_out[V4_MAX_TRIPS_PER_DRONE], int *nt_out) {
    double cap = (kind == 2 && di == 0) ? base->large_bat : base->small_bat;
    double max_dur = (kind == 2) ? base->large_dur : base->small_dur;
    double rad = (kind == 2) ? base->large_rad : base->small_rad;

    int pending[V4_MAX_NODES];
    int n_pend = group_cnt;
    for (int i = 0; i < group_cnt; i++) pending[i] = group_tids[i];

    int nt = 0;
    double t_cur = 0.0;
    while (n_pend > 0) {
        if (nt >= V4_MAX_TRIPS_PER_DRONE) return 0;
        int cur_trip[V4_MAX_TRIP_LEN];
        int cur_len = 0;
        int last = depot_id;

        while (cur_len < V4_MAX_TRIP_LEN && n_pend > 0) {
            int best_pi = -1;
            double best_d = 1e18;
            int best_nid = 1 << 30;
            for (int pi = 0; pi < n_pend; pi++) {
                int nid = pending[pi];
                if (base->dist[depot_id][nid] > rad) continue;
                cur_trip[cur_len] = nid;
                double te, eng, fm;
                if (eval_single_trip_v4(base, depot_id, cur_trip, cur_len + 1, t_cur, cap, &te, &eng, &fm)
                    && te <= max_dur) {
                    double d = base->dist[last][nid];
                    if (d < best_d - 1e-12 || (fabs(d - best_d) <= 1e-12 && nid < best_nid)) {
                        best_d = d;
                        best_nid = nid;
                        best_pi = pi;
                    }
                }
            }
            if (best_pi < 0) break;
            int chosen = pending[best_pi];
            cur_trip[cur_len++] = chosen;
            last = chosen;
            for (int k = best_pi; k < n_pend - 1; k++) pending[k] = pending[k + 1];
            n_pend--;
        }
        if (cur_len == 0) return 0;
        double te, eng, fm;
        if (!eval_single_trip_v4(base, depot_id, cur_trip, cur_len, t_cur, cap, &te, &eng, &fm)
            || te > max_dur) {
            return 0;
        }
        memcpy(trips_out[nt], cur_trip, sizeof(int) * (size_t)cur_len);
        lens_out[nt] = cur_len;
        nt++;
        t_cur = te;
    }
    *nt_out = nt;
    return 1;
}

/* Exact multi-station greedy insertion fallback (guarantees feasibility under heavy wind/load) */
static int build_routes_global_greedy_insert_v4(const ALNSInstanceV4 *ins, const int *st_types_in,
                                                ALNSSolutionV4 *sol, int allow_promote) {
    const EnvInstanceV4 *base = &ins->base;
    int S = base->n_stations;
    int N = base->n_targets;
    int st_types[V4_MAX_STATIONS];
    memcpy(st_types, st_types_in, sizeof(int) * (size_t)S);

    for (int attempt = 0; attempt < S + 4; attempt++) {
        clear_solution_routes_v4(sol, st_types, S);

        /* Order targets by fewest covering open stations, then descending distance to nearest open station */
        int ord[V4_MAX_NODES];
        int deg[V4_MAX_NODES];
        double min_rt[V4_MAX_NODES];
        for (int j = 0; j < N; j++) {
            ord[j] = j;
            int tid = base->target_ids[j];
            int c = 0;
            double mrt = 1e18;
            for (int s = 0; s < S; s++) {
                int k = st_types[s];
                if (!k) continue;
                double rad = (k == 2) ? base->large_rad : base->small_rad;
                if (base->dist[base->station_ids[s]][tid] <= rad) {
                    c++;
                    if (ins->st_rt_min[s][j] < mrt) mrt = ins->st_rt_min[s][j];
                }
            }
            deg[j] = c;
            min_rt[j] = mrt;
        }
        for (int a = 0; a < N - 1; a++) {
            int best = a;
            for (int b = a + 1; b < N; b++) {
                int ja = ord[best], jb = ord[b];
                if (deg[jb] < deg[ja] || (deg[jb] == deg[ja] && min_rt[jb] > min_rt[ja])) {
                    best = b;
                }
            }
            if (best != a) { int t = ord[a]; ord[a] = ord[best]; ord[best] = t; }
        }

        int failed_j = -1;
        for (int idx = 0; idx < N; idx++) {
            int j = ord[idx];
            int tid = base->target_ids[j];
            int best_s = -1, best_d = -1, best_tr = -1, best_pos = -1;
            double best_inc = 1e18;

            for (int s = 0; s < S; s++) {
                int kind = st_types[s];
                if (!kind) continue;
                int depot_id = base->station_ids[s];
                double rad = (kind == 2) ? base->large_rad : base->small_rad;
                if (base->dist[depot_id][tid] > rad) continue;
                int d_start = (kind == 2) ? 0 : 1;

                for (int di = d_start; di <= 1; di++) {
                    int nt = sol->n_trips[s][di];
                    double cur_dt = sol->dr_time[s][di];
                    /* Try existing trips */
                    for (int tr = 0; tr < nt; tr++) {
                        int L = sol->trip_len[s][di][tr];
                        if (L <= 0 || L >= V4_MAX_TRIP_LEN) continue;
                        for (int pos = 0; pos <= L; pos++) {
                            for (int k = L; k > pos; k--) sol->trips[s][di][tr][k] = sol->trips[s][di][tr][k - 1];
                            sol->trips[s][di][tr][pos] = tid;
                            sol->trip_len[s][di][tr] = L + 1;

                            double new_dt, new_fly;
                            if (eval_drone_schedule_v4(base, depot_id, kind, di,
                                                       (const int (*)[V4_MAX_TRIP_LEN])sol->trips[s][di],
                                                       sol->trip_len[s][di], nt, &new_dt, &new_fly)) {
                                double inc = new_dt - cur_dt;
                                if (inc < best_inc) {
                                    best_inc = inc;
                                    best_s = s; best_d = di; best_tr = tr; best_pos = pos;
                                }
                            }

                            for (int k = pos; k < L; k++) sol->trips[s][di][tr][k] = sol->trips[s][di][tr][k + 1];
                            sol->trip_len[s][di][tr] = L;
                        }
                    }
                    /* Try appending as new trip */
                    if (nt < V4_MAX_TRIPS_PER_DRONE) {
                        sol->trips[s][di][nt][0] = tid;
                        sol->trip_len[s][di][nt] = 1;
                        double new_dt, new_fly;
                        if (eval_drone_schedule_v4(base, depot_id, kind, di,
                                                   (const int (*)[V4_MAX_TRIP_LEN])sol->trips[s][di],
                                                   sol->trip_len[s][di], nt + 1, &new_dt, &new_fly)) {
                            double inc = new_dt - cur_dt;
                            if (inc < best_inc) {
                                best_inc = inc;
                                best_s = s; best_d = di; best_tr = nt; best_pos = 0;
                            }
                        }
                        sol->trip_len[s][di][nt] = 0;
                    }
                }
            }

            if (best_s < 0) {
                failed_j = j;
                break;
            }
            int nt = sol->n_trips[best_s][best_d];
            if (best_tr == nt) {
                sol->trips[best_s][best_d][nt][0] = tid;
                sol->trip_len[best_s][best_d][nt] = 1;
                sol->n_trips[best_s][best_d] = nt + 1;
            } else {
                int L = sol->trip_len[best_s][best_d][best_tr];
                for (int k = L; k > best_pos; k--) sol->trips[best_s][best_d][best_tr][k] = sol->trips[best_s][best_d][best_tr][k - 1];
                sol->trips[best_s][best_d][best_tr][best_pos] = tid;
                sol->trip_len[best_s][best_d][best_tr] = L + 1;
            }
            double new_dt = 0.0, new_fly = 0.0;
            eval_drone_schedule_v4(base, base->station_ids[best_s], st_types[best_s], best_d,
                                   (const int (*)[V4_MAX_TRIP_LEN])sol->trips[best_s][best_d],
                                   sol->trip_len[best_s][best_d], sol->n_trips[best_s][best_d], &new_dt, &new_fly);
            sol->dr_time[best_s][best_d] = new_dt;
        }

        if (failed_j < 0) {
            eval_full_solution_v4(ins, sol);
            if (sol->feasible) return 1;
        }
        if (!allow_promote) return 0;

        /* Upgrade nearest covering SABS -> DABS, or open nearest closed station as DABS */
        int promoted = 0;
        int fail_tid = base->target_ids[failed_j >= 0 ? failed_j : 0];
        double best_d = 1e18;
        int best_s = -1;
        for (int s = 0; s < S; s++) {
            if (st_types[s] == 1 && base->dist[base->station_ids[s]][fail_tid] <= base->large_rad) {
                double d = base->dist[base->station_ids[s]][fail_tid];
                if (d < best_d) { best_d = d; best_s = s; }
            }
        }
        if (best_s >= 0) {
            st_types[best_s] = 2;
            promoted = 1;
        } else {
            for (int s = 0; s < S; s++) {
                if (st_types[s] == 0 && base->dist[base->station_ids[s]][fail_tid] <= base->large_rad) {
                    double d = base->dist[base->station_ids[s]][fail_tid];
                    if (d < best_d) { best_d = d; best_s = s; }
                }
            }
            if (best_s >= 0) {
                st_types[best_s] = 2;
                promoted = 1;
            } else {
                for (int s = 0; s < S; s++) {
                    if (st_types[s] < 2) { st_types[s] = 2; promoted = 1; break; }
                }
            }
        }
        if (!promoted) break;
    }
    return 0;
}

static int build_routes_for_config_greedy_v4(const ALNSInstanceV4 *ins, const int *st_types_in,
                                             ALNSSolutionV4 *sol, int allow_promote) {
    const EnvInstanceV4 *base = &ins->base;
    int S = base->n_stations;
    int N = base->n_targets;
    int st_types[V4_MAX_STATIONS];
    memcpy(st_types, st_types_in, sizeof(int) * (size_t)S);

    /* Attempt 1: Liu-style legacy nearest-station + even/odd split + nearest-feasible pack */
    {
        clear_solution_routes_v4(sol, st_types, S);
        int assign[V4_MAX_STATIONS][V4_MAX_NODES];
        int acnt[V4_MAX_STATIONS];
        memset(acnt, 0, sizeof(acnt));
        int ok = 1;
        for (int j = 0; j < N; j++) {
            int tid = base->target_ids[j];
            int best_s = -1;
            double best_d = 1e18;
            for (int s = 0; s < S; s++) {
                int k = st_types[s];
                if (!k) continue;
                double rad = (k == 2) ? base->large_rad : base->small_rad;
                double d = base->dist[base->station_ids[s]][tid];
                if (d <= rad && d < best_d) {
                    best_d = d;
                    best_s = s;
                }
            }
            if (best_s < 0) { ok = 0; break; }
            assign[best_s][acnt[best_s]++] = tid;
        }
        if (ok) {
            for (int si = 0; si < S && ok; si++) {
                int kind = st_types[si];
                int cnt = acnt[si];
                if (!kind || cnt == 0) continue;
                int depot_id = base->station_ids[si];
                int grp[2][V4_MAX_NODES];
                int gcnt[2] = {0, 0};

                if (kind == 2) {
                    /* Sort ascending by distance from station */
                    for (int a = 0; a < cnt - 1; a++) {
                        int bmin = a;
                        double dmin = base->dist[depot_id][assign[si][a]];
                        for (int b = a + 1; b < cnt; b++) {
                            double db = base->dist[depot_id][assign[si][b]];
                            if (db < dmin) { dmin = db; bmin = b; }
                        }
                        if (bmin != a) {
                            int t = assign[si][a]; assign[si][a] = assign[si][bmin]; assign[si][bmin] = t;
                        }
                    }
                    for (int i = 0; i < cnt; i++) {
                        int di = i & 1;
                        grp[di][gcnt[di]++] = assign[si][i];
                    }
                    if (gcnt[1] == 0 && gcnt[0] > 0) {
                        grp[1][gcnt[1]++] = grp[0][0];
                        for (int k = 0; k < gcnt[0] - 1; k++) grp[0][k] = grp[0][k + 1];
                        gcnt[0]--;
                    }
                } else {
                    for (int i = 0; i < cnt; i++) grp[1][gcnt[1]++] = assign[si][i];
                }

                for (int di = 0; di < 2 && ok; di++) {
                    if (gcnt[di] > 0) {
                        if (!pack_drone_trips_exact_v4(base, depot_id, kind, di, grp[di], gcnt[di],
                                                       sol->trips[si][di], sol->trip_len[si][di],
                                                       &sol->n_trips[si][di])) {
                            ok = 0;
                        }
                    }
                }
            }
        }
        if (ok) {
            eval_full_solution_v4(ins, sol);
            if (sol->feasible) return 1;
        }
    }

    /* Attempt 2: Robust LPT fallback with SABS promotion if allowed */
    {
        int assign[V4_MAX_STATIONS][V4_MAX_NODES];
        int acnt[V4_MAX_STATIONS];
        memset(acnt, 0, sizeof(acnt));
        int ok = 1;
        for (int j = 0; j < N; j++) {
            int tid = base->target_ids[j];
            int best_s = -1;
            double best_d = 1e18;
            for (int s = 0; s < S; s++) {
                int k = st_types[s];
                if (!k) continue;
                double rad = (k == 2) ? base->large_rad : base->small_rad;
                double d = base->dist[base->station_ids[s]][tid];
                if (d <= rad && d < best_d) { best_d = d; best_s = s; }
            }
            if (best_s < 0) { ok = 0; break; }
            assign[best_s][acnt[best_s]++] = tid;
        }
        if (ok && allow_promote) {
            int any_prom = 0;
            for (int si = 0; si < S; si++) {
                if (st_types[si] != 1 || acnt[si] == 0) continue;
                int depot_id = base->station_ids[si];
                double direct_work = 0.0;
                int req_ld = 0;
                for (int i = 0; i < acnt[si]; i++) {
                    int tid = assign[si][i];
                    int tj = ins->node_to_tidx[tid];
                    double rt = ins->st_rt_mean[si][tj];
                    direct_work += rt + base->svc_time[tid];
                    double te, eng, fm;
                    if (!eval_single_trip_v4(base, depot_id, &tid, 1, 0.0, base->small_bat, &te, &eng, &fm)) {
                        req_ld = 1;
                    }
                }
                if (req_ld || direct_work > base->small_dur) {
                    st_types[si] = 2;
                    any_prom = 1;
                }
            }
            if (any_prom) {
                memset(acnt, 0, sizeof(acnt));
                for (int j = 0; j < N; j++) {
                    int tid = base->target_ids[j];
                    int best_s = -1;
                    double best_d = 1e18;
                    for (int s = 0; s < S; s++) {
                        int k = st_types[s];
                        if (!k) continue;
                        double rad = (k == 2) ? base->large_rad : base->small_rad;
                        double d = base->dist[base->station_ids[s]][tid];
                        if (d <= rad && d < best_d) { best_d = d; best_s = s; }
                    }
                    assign[best_s][acnt[best_s]++] = tid;
                }
            }
        }
        if (ok) {
            clear_solution_routes_v4(sol, st_types, S);
            for (int si = 0; si < S && ok; si++) {
                int kind = st_types[si];
                int cnt = acnt[si];
                if (!kind || cnt == 0) continue;
                int depot_id = base->station_ids[si];

                /* Sort descending by direct work */
                for (int a = 0; a < cnt - 1; a++) {
                    int bmax = a;
                    double wmax = ins->st_rt_mean[si][ins->node_to_tidx[assign[si][a]]] + base->svc_time[assign[si][a]];
                    for (int b = a + 1; b < cnt; b++) {
                        double wb = ins->st_rt_mean[si][ins->node_to_tidx[assign[si][b]]] + base->svc_time[assign[si][b]];
                        if (wb > wmax) { wmax = wb; bmax = b; }
                    }
                    if (bmax != a) { int t = assign[si][a]; assign[si][a] = assign[si][bmax]; assign[si][bmax] = t; }
                }

                int grp[2][V4_MAX_NODES];
                int gcnt[2] = {0, 0};
                double loads[2] = {0.0, 0.0};
                for (int i = 0; i < cnt; i++) {
                    int tid = assign[si][i];
                    int tj = ins->node_to_tidx[tid];
                    double w = ins->st_rt_mean[si][tj] + base->svc_time[tid];
                    double te, eng, fm;
                    int ok_sd = eval_single_trip_v4(base, depot_id, &tid, 1, 0.0, base->small_bat, &te, &eng, &fm);
                    int di;
                    if (kind == 1) {
                        if (!ok_sd) { ok = 0; break; }
                        di = 1;
                    } else {
                        if (!ok_sd) di = 0;
                        else di = (loads[0] <= loads[1]) ? 0 : 1;
                    }
                    grp[di][gcnt[di]++] = tid;
                    loads[di] += w;
                }
                for (int di = 0; di < 2 && ok; di++) {
                    if (gcnt[di] > 0) {
                        if (!pack_drone_trips_exact_v4(base, depot_id, kind, di, grp[di], gcnt[di],
                                                       sol->trips[si][di], sol->trip_len[si][di],
                                                       &sol->n_trips[si][di])) {
                            ok = 0;
                        }
                    }
                }
            }
            if (ok) {
                eval_full_solution_v4(ins, sol);
                if (sol->feasible) return 1;
            }
        }
    }

    /* Attempt 3: Global exact greedy insertion fallback */
    return build_routes_global_greedy_insert_v4(ins, st_types, sol, allow_promote);
}

/* A0: 100% deterministic Liu-style greedy set-cover + nearest-station + feasible trip builder */
static int alns_build_greedy_v4(ALNSEngineV4 *eng, ALNSSolutionV4 *sol) {
    const ALNSInstanceV4 *ins = &eng->ins;
    const EnvInstanceV4 *base = &ins->base;
    int S = base->n_stations;
    int nw = ins->n_words;

    int st_types[V4_MAX_STATIONS];
    memset(st_types, 0, sizeof(st_types));
    uint64_t uncov[V4_BITWORDS];
    for (int w = 0; w < nw; w++) uncov[w] = ins->all_targets_mask[w];

    while (1) {
        int rem_cnt = 0;
        for (int w = 0; w < nw; w++) rem_cnt += __builtin_popcountll(uncov[w]);
        if (rem_cnt == 0) break;

        int best_s = -1, best_k = 0, best_cov = 0;
        for (int s = 0; s < S; s++) {
            if (st_types[s] != 0) continue;
            for (int k = 1; k <= 2; k++) {
                int c = 0;
                for (int w = 0; w < nw; w++) {
                    c += __builtin_popcountll(uncov[w] & ins->cov_mask[s][k][w]);
                }
                /* Strict > matches Liu's deterministic Java tie-breaking */
                if (c > best_cov) {
                    best_cov = c;
                    best_s = s;
                    best_k = k;
                }
            }
        }
        if (best_s < 0 || best_cov == 0) return 0;
        st_types[best_s] = best_k;
        for (int w = 0; w < nw; w++) uncov[w] &= ~ins->cov_mask[best_s][best_k][w];
    }

    return build_routes_for_config_greedy_v4(ins, st_types, sol, 1);
}

/* ---- C3: Dominance-Pruned 3^S Bitboard BnB (HARD-GATED: S<=12, <=100k states, <=20ms) ---- */
typedef struct {
    const ALNSInstanceV4 *ins;
    int S, N, nw;
    uint64_t suffix_union[V4_MAX_STATIONS + 1][V4_BITWORDS];
    double min_work_needed;
    double best_min_fc;
    double fc_cutoff;
    double t0_ms;
    int expanded;
    int aborted;
    int cur_cfg[V4_MAX_STATIONS];
    int max_out;
    int out_cnt;
    int out_cfgs[16][V4_MAX_STATIONS];
    double out_scores[16];
} C3DomCoverCtxV4;

static double score_config_proxy_v4(const ALNSInstanceV4 *ins, const int *cfg) {
    const EnvInstanceV4 *base = &ins->base;
    int N = base->n_targets, S = base->n_stations;
    double fc = 0.0;
    double st_load[V4_MAX_STATIONS];
    int uniq_cnt[V4_MAX_STATIONS];
    for (int s = 0; s < S; s++) {
        fc += alns_station_fixed_cost_v4(base, cfg[s]);
        st_load[s] = 0.0;
        uniq_cnt[s] = 0;
    }

    double proxy_fly_min = 0.0;
    int assign_s[V4_MAX_NODES], second_s[V4_MAX_NODES];
    double delta_sec[V4_MAX_NODES], item_load[V4_MAX_NODES];

    for (int j = 0; j < N; j++) {
        int tid = base->target_ids[j];
        double best_eff = 1e18, sec_eff = 1e18;
        int b_s = -1, s_s = -1;
        for (int s = 0; s < S; s++) {
            int k = cfg[s];
            if (!k) continue;
            double rad = (k == 2) ? base->large_rad : base->small_rad;
            if (base->dist[base->station_ids[s]][tid] <= rad) {
                double rt_blend = 0.65 * ins->st_rt_min[s][j] + 0.35 * ins->st_rt_mean[s][j];
                double stem_min = rt_blend / ((k == 2) ? 3.55 : 2.75);
                if (stem_min < best_eff) {
                    sec_eff = best_eff; s_s = b_s;
                    best_eff = stem_min; b_s = s;
                } else if (stem_min < sec_eff) {
                    sec_eff = stem_min; s_s = s;
                }
            }
        }
        if (b_s < 0) return 1e18;
        if (s_s < 0) uniq_cnt[b_s]++;
        double link_min = (0.72 * base->nn3_avg_dist[j]) / base->speed_m_per_min;
        double est_min = best_eff + link_min;
        proxy_fly_min += est_min;
        assign_s[j] = b_s;
        second_s[j] = s_s;
        delta_sec[j] = (s_s >= 0) ? (sec_eff - best_eff) : 1e9;
        item_load[j] = est_min + base->svc_time[tid];
        st_load[b_s] += item_load[j];
    }

    for (int s = 0; s < S; s++) {
        int k = cfg[s];
        if (!k) continue;
        double max_cap = (k == 2) ? (2.0 * base->large_dur) : base->small_dur;
        if ((double)uniq_cnt[s] * 10.2 > max_cap) return 1e18;
    }

    for (int s = 0; s < S; s++) {
        int k = cfg[s];
        if (!k) continue;
        double soft_cap = (k == 2) ? (2.0 * base->large_dur - 40.0) : (base->small_dur - 15.0);
        if (st_load[s] <= soft_cap) continue;
        for (int j = 0; j < N && st_load[s] > soft_cap; j++) {
            if (assign_s[j] == s && second_s[j] >= 0) {
                int s2 = second_s[j];
                double cap2 = (cfg[s2] == 2) ? (2.0 * base->large_dur - 40.0) : (base->small_dur - 15.0);
                if (st_load[s2] + item_load[j] <= cap2) {
                    st_load[s] -= item_load[j];
                    st_load[s2] += item_load[j];
                    assign_s[j] = s2;
                    proxy_fly_min += delta_sec[j];
                }
            }
        }
    }

    double over_pen = 0.0;
    for (int s = 0; s < S; s++) {
        int k = cfg[s];
        if (k == 1 && st_load[s] > base->small_dur + 5.0) {
            over_pen += (st_load[s] - base->small_dur - 5.0) * 1.2;
        }
        if (k == 2 && st_load[s] > 2.0 * base->large_dur + 5.0) {
            over_pen += (st_load[s] - 2.0 * base->large_dur - 5.0) * 1.2;
        }
    }
    return fc + base->time_cost * proxy_fly_min + over_pen;
}

static void dfs_c3_domcover_v4(C3DomCoverCtxV4 *ctx, int idx, const uint64_t *cov_so_far,
                               double fc_so_far, double cap_so_far) {
    if (ctx->aborted) return;
    ctx->expanded++;
    if (ctx->expanded >= 100000) {
        ctx->aborted = 1;
        return;
    }
    if ((ctx->expanded & 1023) == 0 && (alns_now_ms() - ctx->t0_ms >= 20.0)) {
        ctx->aborted = 1;
        return;
    }
    if (fc_so_far > ctx->fc_cutoff) return;
    const ALNSInstanceV4 *ins = ctx->ins;
    for (int w = 0; w < ctx->nw; w++) {
        if (((cov_so_far[w] | ctx->suffix_union[idx][w]) & ins->all_targets_mask[w]) != ins->all_targets_mask[w]) {
            return;
        }
    }
    if (idx == ctx->S) {
        if (cap_so_far < ctx->min_work_needed) return;
        double sc = score_config_proxy_v4(ins, ctx->cur_cfg);
        if (sc >= 1e17) return;
        if (fc_so_far < ctx->best_min_fc) {
            ctx->best_min_fc = fc_so_far;
            if (fc_so_far + 68.0 < ctx->fc_cutoff) ctx->fc_cutoff = fc_so_far + 68.0;
        }
        int pos = ctx->out_cnt;
        if (ctx->out_cnt < ctx->max_out) {
            ctx->out_cnt++;
        } else if (sc >= ctx->out_scores[ctx->max_out - 1]) {
            return;
        } else {
            pos = ctx->max_out - 1;
        }
        while (pos > 0 && sc < ctx->out_scores[pos - 1]) {
            ctx->out_scores[pos] = ctx->out_scores[pos - 1];
            memcpy(ctx->out_cfgs[pos], ctx->out_cfgs[pos - 1], sizeof(int) * V4_MAX_STATIONS);
            pos--;
        }
        ctx->out_scores[pos] = sc;
        memcpy(ctx->out_cfgs[pos], ctx->cur_cfg, sizeof(int) * V4_MAX_STATIONS);
        return;
    }

    const EnvInstanceV4 *base = &ins->base;
    double fcs[3] = { 0.0, alns_station_fixed_cost_v4(base, 1), alns_station_fixed_cost_v4(base, 2) };
    double caps[3] = { 0.0, base->small_dur, 2.0 * base->large_dur };
    for (int k = 0; k < 3; k++) {
        ctx->cur_cfg[idx] = k;
        uint64_t next_cov[V4_BITWORDS];
        for (int w = 0; w < ctx->nw; w++) next_cov[w] = cov_so_far[w] | ins->cov_mask[idx][k][w];
        dfs_c3_domcover_v4(ctx, idx + 1, next_cov, fc_so_far + fcs[k], cap_so_far + caps[k]);
        if (ctx->aborted) return;
    }
}

/* A1: Constructive C1 (WAR-GRASP-Cover) + C2 (Lag-CFLP-Init) + C3 (DomCover-Pool, S<=12) */
static int alns_build_constructive_c123_v4(ALNSEngineV4 *eng, ALNSSolutionV4 *sol) {
    const ALNSInstanceV4 *ins = &eng->ins;
    const EnvInstanceV4 *base = &ins->base;
    int S = base->n_stations;
    int N = base->n_targets;
    int nw = ins->n_words;
    double fc1 = alns_station_fixed_cost_v4(base, 1);
    double fc2 = alns_station_fixed_cost_v4(base, 2);

    int cand_cfgs[32][V4_MAX_STATIONS];
    uint64_t cand_hashes[32];
    double cand_scores[32];
    int n_cands = 0;

    /* Helper macro to add deduplicated cover-feasible config */
    #define ADD_CAND_CFG_V4(cfg_arr) do { \
        if (n_cands < 32 && config_covers_all_v4(ins, (cfg_arr))) { \
            uint64_t _h = config_zobrist_hash_v4(ins, (cfg_arr)); \
            int _dup = 0; \
            for (int _c = 0; _c < n_cands; _c++) { if (cand_hashes[_c] == _h) { _dup = 1; break; } } \
            if (!_dup) { \
                double _sc = score_config_proxy_v4(ins, (cfg_arr)); \
                if (_sc < 1e17) { \
                    memcpy(cand_cfgs[n_cands], (cfg_arr), sizeof(int) * (size_t)S); \
                    cand_hashes[n_cands] = _h; \
                    cand_scores[n_cands] = _sc; \
                    n_cands++; \
                } \
            } \
        } \
    } while (0)

    /* --- C1: WAR-GRASP-Cover (8 draws with coverage-degree weights + prune) --- */
    double w_deg[V4_MAX_NODES];
    double tot_svc_t = 0.0;
    for (int j = 0; j < N; j++) {
        w_deg[j] = 1.0 / (double)(ins->cov_cnt[j][1] + 1);
        tot_svc_t += base->svc_time[base->target_ids[j]];
    }
    for (int draw = 0; draw < 8; draw++) {
        int cfg[V4_MAX_STATIONS];
        memset(cfg, 0, sizeof(cfg));
        uint64_t uncov[V4_BITWORDS];
        for (int w = 0; w < nw; w++) uncov[w] = ins->all_targets_mask[w];

        int rcl_k = (draw == 0) ? 1 : 3;
        while (1) {
            int rem = 0;
            for (int w = 0; w < nw; w++) rem += __builtin_popcountll(uncov[w]);
            if (rem == 0) break;

            int top_s[3] = {-1, -1, -1}, top_k[3] = {0, 0, 0};
            double top_sc[3] = {1e18, 1e18, 1e18};
            int n_top = 0;

            for (int s = 0; s < S; s++) {
                if (cfg[s] != 0) continue;
                for (int k = 1; k <= 2; k++) {
                    double w_sum = 0.0, stem_sum = 0.0;
                    int cov_c = 0;
                    double lbar = (k == 2) ? 3.55 : 2.75;
                    for (int j = 0; j < N; j++) {
                        if ((uncov[j >> 6] & ins->cov_mask[s][k][j >> 6]) & (1ULL << (j & 63))) {
                            cov_c++;
                            w_sum += w_deg[j];
                            stem_sum += (0.65 * ins->st_rt_min[s][j] + 0.35 * ins->st_rt_mean[s][j]) / lbar;
                        }
                    }
                    if (cov_c == 0 || w_sum <= 1e-12) continue;
                    double fk = (k == 2) ? fc2 : fc1;
                    double ratio = (fk + base->time_cost * stem_sum) / w_sum;
                    int pos = n_top;
                    if (n_top < rcl_k) {
                        n_top++;
                    } else if (ratio >= top_sc[rcl_k - 1]) {
                        continue;
                    } else {
                        pos = rcl_k - 1;
                    }
                    while (pos > 0 && ratio < top_sc[pos - 1]) {
                        top_sc[pos] = top_sc[pos - 1];
                        top_s[pos] = top_s[pos - 1];
                        top_k[pos] = top_k[pos - 1];
                        pos--;
                    }
                    top_sc[pos] = ratio;
                    top_s[pos] = s;
                    top_k[pos] = k;
                }
            }
            if (n_top == 0) break;
            int pick = (n_top == 1) ? 0 : alns_rng_int(eng, n_top);
            int cs = top_s[pick], ck = top_k[pick];
            cfg[cs] = ck;
            for (int w = 0; w < nw; w++) uncov[w] &= ~ins->cov_mask[cs][ck][w];
        }

        /* Redundant-station prune */
        for (int s = 0; s < S; s++) {
            if (cfg[s] == 0) continue;
            int old_k = cfg[s];
            cfg[s] = 0;
            double cap_sum = 0.0;
            for (int u = 0; u < S; u++) {
                if (cfg[u] == 1) cap_sum += base->small_dur;
                else if (cfg[u] == 2) cap_sum += 2.0 * base->large_dur;
            }
            if (!config_covers_all_v4(ins, cfg) || cap_sum < 1.15 * tot_svc_t) {
                cfg[s] = old_k;
                if (old_k == 2) {
                    cfg[s] = 1;
                    cap_sum = 0.0;
                    for (int u = 0; u < S; u++) {
                        if (cfg[u] == 1) cap_sum += base->small_dur;
                        else if (cfg[u] == 2) cap_sum += 2.0 * base->large_dur;
                    }
                    if (!config_covers_all_v4(ins, cfg) || cap_sum < 1.15 * tot_svc_t) {
                        cfg[s] = 2;
                    }
                }
            }
        }
        ADD_CAND_CFG_V4(cfg);
    }

    /* --- C2: Lag-CFLP-Init (35 Polyak subgradient iterations; populates eng->c2_lambda) --- */
    {
        double lam[V4_MAX_NODES];
        for (int j = 0; j < N; j++) {
            double best_c = 1e18;
            for (int s = 0; s < S; s++) {
                if (ins->st_rt_mean[s][j] < 1e8) {
                    double c = base->time_cost * (ins->st_rt_mean[s][j] / 3.0 + base->svc_time[base->target_ids[j]]);
                    if (c < best_c) best_c = c;
                }
            }
            lam[j] = (best_c < 1e17) ? (best_c + 2.5) : 10.0;
        }

        double best_ub = (n_cands > 0) ? cand_scores[0] : (fc2 * (double)S);
        for (int c = 1; c < n_cands; c++) if (cand_scores[c] < best_ub) best_ub = cand_scores[c];
        double alpha = 1.6;
        double best_ld = -1e18;
        int stall = 0;

        for (int it = 0; it < 35; it++) {
            int y_cfg[V4_MAX_STATIONS];
            int x_cnt[V4_MAX_NODES];
            memset(x_cnt, 0, sizeof(int) * (size_t)N);
            double z_ld = 0.0;
            for (int j = 0; j < N; j++) z_ld += lam[j];

            for (int s = 0; s < S; s++) {
                int best_k = 0;
                double best_val = 0.0;
                int best_sel[V4_MAX_NODES];
                int best_nsel = 0;

                for (int k = 1; k <= 2; k++) {
                    double fk = (k == 2) ? fc2 : fc1;
                    double cap_k = (k == 2) ? (2.0 * base->large_dur) : base->small_dur;
                    double lbar = (k == 2) ? 3.55 : 2.75;

                    int p_j[V4_MAX_NODES];
                    double p_prof[V4_MAX_NODES], p_load[V4_MAX_NODES], p_ratio[V4_MAX_NODES];
                    int np = 0;
                    for (int j = 0; j < N; j++) {
                        if (!(ins->cov_mask[s][k][j >> 6] & (1ULL << (j & 63)))) continue;
                        double rt = 0.65 * ins->st_rt_min[s][j] + 0.35 * ins->st_rt_mean[s][j];
                        double est_fly = rt / lbar + (0.72 * base->nn3_avg_dist[j]) / base->speed_m_per_min;
                        double c_assign = base->time_cost * (est_fly + base->svc_time[base->target_ids[j]]);
                        double prof = lam[j] - c_assign;
                        if (prof > 0.0) {
                            double load = est_fly + base->svc_time[base->target_ids[j]];
                            p_j[np] = j;
                            p_prof[np] = prof;
                            p_load[np] = (load > 1.0) ? load : 1.0;
                            p_ratio[np] = prof / p_load[np];
                            np++;
                        }
                    }
                    /* Sort descending by profit/load ratio */
                    for (int a = 0; a < np - 1; a++) {
                        int bm = a;
                        for (int b = a + 1; b < np; b++) {
                            if (p_ratio[b] > p_ratio[bm]) bm = b;
                        }
                        if (bm != a) {
                            int tj = p_j[a]; p_j[a] = p_j[bm]; p_j[bm] = tj;
                            double tp = p_prof[a]; p_prof[a] = p_prof[bm]; p_prof[bm] = tp;
                            double tl = p_load[a]; p_load[a] = p_load[bm]; p_load[bm] = tl;
                            double tr = p_ratio[a]; p_ratio[a] = p_ratio[bm]; p_ratio[bm] = tr;
                        }
                    }
                    double used_cap = 0.0, sum_prof = 0.0;
                    int sel[V4_MAX_NODES], nsel = 0;
                    for (int i = 0; i < np; i++) {
                        if (used_cap + p_load[i] <= cap_k) {
                            used_cap += p_load[i];
                            sum_prof += p_prof[i];
                            sel[nsel++] = p_j[i];
                        }
                    }
                    double val = fk - sum_prof;
                    if (val < best_val) {
                        best_val = val;
                        best_k = k;
                        best_nsel = nsel;
                        memcpy(best_sel, sel, sizeof(int) * (size_t)nsel);
                    }
                }
                y_cfg[s] = best_k;
                z_ld += best_val;
                for (int i = 0; i < best_nsel; i++) x_cnt[best_sel[i]]++;
            }

            if (z_ld > best_ld + 1e-6) { best_ld = z_ld; stall = 0; }
            else { stall++; if (stall >= 6) { alpha *= 0.65; stall = 0; } }

            /* Primal cover repair every 5 iterations & final iteration */
            if ((it % 5 == 4) || it == 34) {
                int p_cfg[V4_MAX_STATIONS];
                memcpy(p_cfg, y_cfg, sizeof(int) * (size_t)S);
                uint64_t uncov[V4_BITWORDS];
                for (int w = 0; w < nw; w++) {
                    uint64_t cov = 0ULL;
                    for (int s = 0; s < S; s++) if (p_cfg[s]) cov |= ins->cov_mask[s][p_cfg[s]][w];
                    uncov[w] = ins->all_targets_mask[w] & ~cov;
                }
                while (1) {
                    int rem = 0;
                    for (int w = 0; w < nw; w++) rem += __builtin_popcountll(uncov[w]);
                    if (rem == 0) break;
                    int bs = -1, bk = 0;
                    double bsc = 1e18;
                    for (int s = 0; s < S; s++) {
                        for (int k = p_cfg[s] + 1; k <= 2; k++) {
                            int c = 0;
                            for (int w = 0; w < nw; w++) c += __builtin_popcountll(uncov[w] & ins->cov_mask[s][k][w]);
                            if (c == 0) continue;
                            double dfc = alns_station_fixed_cost_v4(base, k) - alns_station_fixed_cost_v4(base, p_cfg[s]);
                            double sc = dfc / (double)c;
                            if (sc < bsc) { bsc = sc; bs = s; bk = k; }
                        }
                    }
                    if (bs < 0) break;
                    p_cfg[bs] = bk;
                    for (int w = 0; w < nw; w++) uncov[w] &= ~ins->cov_mask[bs][bk][w];
                }
                ADD_CAND_CFG_V4(p_cfg);
                double psc = score_config_proxy_v4(ins, p_cfg);
                if (psc < best_ub) best_ub = psc;
            }

            double g2 = 0.0;
            for (int j = 0; j < N; j++) {
                double gj = 1.0 - (double)x_cnt[j];
                g2 += gj * gj;
            }
            if (g2 < 1e-9) break;
            double gap = best_ub - z_ld;
            if (gap < 1.0) gap = 1.0;
            double step = alpha * gap / g2;
            for (int j = 0; j < N; j++) {
                double gj = 1.0 - (double)x_cnt[j];
                lam[j] += step * gj;
                if (lam[j] < 0.0) lam[j] = 0.0;
                if (lam[j] > 200.0) lam[j] = 200.0;
            }
        }
        for (int j = 0; j < N; j++) eng->c2_lambda[j] = lam[j];
        eng->has_c2_lambda = 1;
    }

    /* --- C3: DomCover-Pool (HARD GATE: S <= 12, <= 100,000 states, <= 20.0 ms) --- */
    if (S <= 12) {
        C3DomCoverCtxV4 ctx;
        memset(&ctx, 0, sizeof(ctx));
        ctx.ins = ins;
        ctx.S = S;
        ctx.N = N;
        ctx.nw = nw;
        ctx.min_work_needed = 1.02 * tot_svc_t;
        ctx.best_min_fc = 1e18;
        ctx.fc_cutoff = fc2 * (double)S;
        ctx.t0_ms = alns_now_ms();
        ctx.max_out = 8;

        for (int s = S - 1; s >= 0; s--) {
            for (int w = 0; w < nw; w++) {
                ctx.suffix_union[s][w] = ctx.suffix_union[s + 1][w] | ins->cov_mask[s][2][w];
            }
        }
        uint64_t zero_cov[V4_BITWORDS];
        memset(zero_cov, 0, sizeof(zero_cov));
        dfs_c3_domcover_v4(&ctx, 0, zero_cov, 0.0, 0.0);

        for (int i = 0; i < ctx.out_cnt; i++) {
            ADD_CAND_CFG_V4(ctx.out_cfgs[i]);
        }
    }

    #undef ADD_CAND_CFG_V4

    /* Sort candidate configs ascending by proxy score and evaluate top-6 */
    for (int a = 0; a < n_cands - 1; a++) {
        int bm = a;
        for (int b = a + 1; b < n_cands; b++) {
            if (cand_scores[b] < cand_scores[bm]) bm = b;
        }
        if (bm != a) {
            double ts = cand_scores[a]; cand_scores[a] = cand_scores[bm]; cand_scores[bm] = ts;
            uint64_t th = cand_hashes[a]; cand_hashes[a] = cand_hashes[bm]; cand_hashes[bm] = th;
            int tcfg[V4_MAX_STATIONS];
            memcpy(tcfg, cand_cfgs[a], sizeof(int) * (size_t)S);
            memcpy(cand_cfgs[a], cand_cfgs[bm], sizeof(int) * (size_t)S);
            memcpy(cand_cfgs[bm], tcfg, sizeof(int) * (size_t)S);
        }
    }

    /* Always start with A0 greedy baseline so A1 is guaranteed feasible & <= A0 */
    int has_best = alns_build_greedy_v4(eng, sol);
    double best_cost = has_best ? sol->total_cost : 1e18;

    ALNSSolutionV4 *trial = (ALNSSolutionV4 *)malloc(sizeof(ALNSSolutionV4));
    if (trial) {
        int try_n = (n_cands < 6) ? n_cands : 6;
        for (int c = 0; c < try_n; c++) {
            if (build_routes_for_config_greedy_v4(ins, cand_cfgs[c], trial, 0) && trial->feasible) {
                if (!has_best || trial->total_cost < best_cost - 1e-9) {
                    *sol = *trial;
                    best_cost = trial->total_cost;
                    has_best = 1;
                }
            }
        }
        free(trial);
    }

    return has_best ? 1 : 0;
}

#endif /* ALNS_PHYSICS_V4_H */
