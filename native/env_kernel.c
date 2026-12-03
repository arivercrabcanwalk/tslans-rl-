/*
 * Fast C physics, trajectory integration, Safe-Recourse simulator,
 * and local/ruin-recreate routing primitives for Calm & Spatiotemporal Wind LRPHSD.
 *
 * Strictly preserves IEEE-754 double semantics (-ffp-contract=off).
 * When wind.enabled == 0, reduces bit-identically to Liu et al. (EJOR 2026).
 */
#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#define MAX_NODES 1024
#define MAX_STATIONS 32
#define WIND_QUAD_STEPS 6
#define PI_VAL 3.14159265358979323846

typedef struct {
    int enabled;
    double w_syn_base;       /* m/s */
    double w_syn_amp;        /* m/s */
    double period_speed_min; /* min */
    double phase_speed;      /* rad */
    double theta0;           /* rad */
    double omega_rot;        /* rad/min */
    double theta_osc_amp;    /* rad */
    double period_theta_min; /* min */
    double vortex_amp;       /* m/s */
    double L_x;              /* m */
    double L_y;              /* m */
    double center_x;         /* m */
    double center_y;         /* m */
    double vortex_omega;     /* rad/min */
    double gust_amp;         /* m/s (for W3 robustness test) */
    double gust_seed;        /* phase seed */
    double w_cap;            /* m/s (< 0.5 * v_air) */
} WindConfig;

typedef struct {
    int n_targets;
    int n_stations;
    int target_ids[MAX_NODES];
    int station_ids[MAX_STATIONS];
    double x[MAX_NODES];
    double y[MAX_NODES];
    double svc_time[MAX_NODES];
    double svc_energy[MAX_NODES];
    double dist[MAX_NODES][MAX_NODES];
    double speed_m_per_min;  /* 900.0 (15 m/s) */
    double p1_flight;        /* 0.018 / min */
    double small_bat;        /* 0.81 */
    double large_bat;        /* 1.00 */
    double small_rad;        /* 4000.0 */
    double large_rad;        /* 5000.0 */
    double small_dur;        /* 480.0 */
    double large_dur;        /* 600.0 */
    double small_st_cost;    /* 22.8 */
    double large_st_cost;    /* 30.4 */
    double small_dr_cost;    /* 5.0 */
    double large_dr_cost;    /* 8.0 */
    double time_cost;        /* 0.5 */
    WindConfig wind;
} EnvInstance;

/* Query 2D wind vector (wx, wy) in m/s at (px, py) [m] and time t_min [min].
 * Streamfunction vortex term guarantees divergence-free (incompressible) spatial shear. */
void eval_wind_vec(const WindConfig *w, double px, double py, double t_min,
                   double *wx_out, double *wy_out) {
    if (!w->enabled) {
        *wx_out = 0.0;
        *wy_out = 0.0;
        return;
    }
    double w_mag = w->w_syn_base + w->w_syn_amp * cos(2.0 * PI_VAL * t_min / w->period_speed_min + w->phase_speed);
    if (w_mag < 0.0) w_mag = 0.0;
    double theta = w->theta0 + w->omega_rot * t_min
                   + w->theta_osc_amp * sin(2.0 * PI_VAL * t_min / w->period_theta_min);
    double wx = w_mag * cos(theta);
    double wy = w_mag * sin(theta);

    if (w->vortex_amp != 0.0) {
        /* Divergence-free streamfunction:
         * psi(x,y,t) = (A * L / (2*pi)) * sin(2*pi*(x-cx)/Lx) * sin(2*pi*(y-cy)/Ly) * mod(t)
         * u_vor = d(psi)/dy, v_vor = -d(psi)/dx  => du/dx + dv/dy == 0 identically. */
        double mod_t = 0.75 + 0.25 * cos(w->vortex_omega * t_min + w->phase_speed);
        double kx = 2.0 * PI_VAL * (px - w->center_x) / w->L_x;
        double ky = 2.0 * PI_VAL * (py - w->center_y) / w->L_y;
        double scale_y = w->L_x / w->L_y;
        wx += w->vortex_amp * mod_t * sin(kx) * cos(ky) * scale_y;
        wy -= w->vortex_amp * mod_t * cos(kx) * sin(ky);
    }

    if (w->gust_amp != 0.0) {
        double g1 = sin(0.37 * t_min + 0.0007 * px + w->gust_seed)
                  * cos(0.23 * t_min - 0.0005 * py + 1.7 * w->gust_seed);
        double g2 = cos(0.29 * t_min - 0.0006 * px + 2.3 * w->gust_seed)
                  * sin(0.41 * t_min + 0.0008 * py - 0.9 * w->gust_seed);
        wx += w->gust_amp * g1;
        wy += w->gust_amp * g2;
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

/* Compute exact leg flight time (in minutes) from node a to node b departing at t_dep_min. */
double leg_flight_minutes(const EnvInstance *ins, int node_a, int node_b, double t_dep_min) {
    if (node_a == node_b) return 0.0;
    double d = ins->dist[node_a][node_b];
    if (d <= 0.0) return 0.0;
    if (!ins->wind.enabled) {
        return d / ins->speed_m_per_min;
    }
    double ax = ins->x[node_a], ay = ins->y[node_a];
    double bx = ins->x[node_b], by = ins->y[node_b];
    double ux = (bx - ax) / d;
    double uy = (by - ay) / d;
    double ds = d / (double)WIND_QUAD_STEPS;
    double va = ins->speed_m_per_min / 60.0; /* m/s */
    double t_cur = t_dep_min;
    for (int k = 0; k < WIND_QUAD_STEPS; k++) {
        double s_mid = ((double)k + 0.5) * ds;
        double mx = ax + s_mid * ux;
        double my = ay + s_mid * uy;
        double wx, wy;
        eval_wind_vec(&ins->wind, mx, my, t_cur, &wx, &wy);
        double w_par = wx * ux + wy * uy;
        double w_perp2 = (wx * wx + wy * wy) - w_par * w_par;
        double disc = va * va - w_perp2;
        if (disc <= 1e-6) return 1e12;
        double vg = w_par + sqrt(disc);
        if (vg <= 0.05) return 1e12;
        t_cur += ds / (60.0 * vg);
    }
    return t_cur - t_dep_min;
}

/* Evaluate a single trip starting from depot_id at t_start_min.
 * Returns 1 if feasible wrt battery, writes end time and energy used. */
int eval_single_trip(const EnvInstance *ins, int depot_id, const int *trip, int len,
                     double t_start_min, double bat_cap,
                     double *t_end_out, double *energy_out, double *flight_min_out) {
    if (len <= 0) {
        *t_end_out = t_start_min;
        *energy_out = 0.0;
        *flight_min_out = 0.0;
        return 1;
    }
    double t = t_start_min;
    double fly_min = 0.0;
    double svc_eng = 0.0;
    int prev = depot_id;
    for (int i = 0; i < len; i++) {
        int cur = trip[i];
        double dt = leg_flight_minutes(ins, prev, cur, t);
        fly_min += dt;
        t += dt + ins->svc_time[cur];
        svc_eng += ins->svc_energy[cur];
        prev = cur;
    }
    double dt_back = leg_flight_minutes(ins, prev, depot_id, t);
    fly_min += dt_back;
    t += dt_back;
    double energy = fly_min * ins->p1_flight + svc_eng;
    *t_end_out = t;
    *energy_out = energy;
    *flight_min_out = fly_min;
    return (energy <= bat_cap) ? 1 : 0;
}

/* Evaluate an entire drone's sequence of trips starting at t=0.
 * trip_starts has length n_trips + 1, flat_nodes has all target IDs. */
int eval_drone_schedule(const EnvInstance *ins, int depot_id, int kind, int drone_idx,
                        const int *trip_starts, const int *flat_nodes, int n_trips,
                        double *total_time_out, double *total_flight_out) {
    if (kind == 0) {
        for (int tr = 0; tr < n_trips; tr++) {
            if (trip_starts[tr + 1] > trip_starts[tr]) return 0;
        }
        *total_time_out = 0.0;
        *total_flight_out = 0.0;
        return 1;
    }
    if (kind == 1 && drone_idx == 0) {
        for (int tr = 0; tr < n_trips; tr++) {
            if (trip_starts[tr + 1] > trip_starts[tr]) return 0;
        }
        *total_time_out = 0.0;
        *total_flight_out = 0.0;
        return 1;
    }
    double bat_cap = (kind == 2 && drone_idx == 0) ? ins->large_bat : ins->small_bat;
    double max_dur = (kind == 2) ? ins->large_dur : ins->small_dur;
    double rad = (kind == 2) ? ins->large_rad : ins->small_rad;

    double t_cur = 0.0;
    double total_fly = 0.0;
    for (int tr = 0; tr < n_trips; tr++) {
        int b = trip_starts[tr], e = trip_starts[tr + 1];
        int len = e - b;
        if (len <= 0) continue;
        for (int j = 0; j < len; j++) {
            int nid = flat_nodes[b + j];
            if (ins->dist[depot_id][nid] > rad) return 0;
        }
        double t_end, eng, fly_m;
        if (!eval_single_trip(ins, depot_id, flat_nodes + b, len, t_cur, bat_cap,
                              &t_end, &eng, &fly_m)) {
            return 0;
        }
        t_cur = t_end;
        total_fly += fly_m;
        if (t_cur > max_dur) return 0;
    }
    *total_time_out = t_cur;
    *total_flight_out = total_fly;
    return 1;
}

/* Batch helper for RL Decoder:
 * Given current position `cur_node`, `depot_id`, `t_cur`, `rem_bat`, `rem_dur`, `rad`,
 * compute for each candidate target j in [0..n_targets-1]:
 *   - feasible[j] (1 if covered & can fly cur->target->depot within rem_bat & rem_dur)
 *   - dt_to[j] (minutes to fly cur -> target)
 *   - e_need[j] (flight energy cur->target + service energy at target)
 *   - dt_ret[j] (minutes to return target -> depot after service)
 *   - tailwind_align[j] (cosine alignment with wind on cur -> target, 0 if calm)
 *   - ret_tailwind_align[j] (cosine alignment with wind on target -> depot after service)
 */
void compute_step_Transition(
    const EnvInstance *ins,
    int cur_node,
    int depot_id,
    double t_cur,
    double rem_bat,
    double rem_dur,
    double rad,
    const uint8_t *visited_mask,
    uint8_t *out_feasible,
    double *out_dt_to,
    double *out_e_step,
    double *out_dt_ret,
    double *out_tw_go,
    double *out_tw_ret
) {
    double cx = ins->x[cur_node], cy = ins->y[cur_node];
    double dx0 = ins->x[depot_id], dy0 = ins->y[depot_id];
    double wx_now = 0.0, wy_now = 0.0;
    if (ins->wind.enabled) {
        eval_wind_vec(&ins->wind, cx, cy, t_cur, &wx_now, &wy_now);
    }
    double va = ins->speed_m_per_min / 60.0;

    for (int j = 0; j < ins->n_targets; j++) {
        if (visited_mask[j]) {
            out_feasible[j] = 0;
            out_dt_to[j] = 0.0;
            out_e_step[j] = 0.0;
            out_dt_ret[j] = 0.0;
            out_tw_go[j] = 0.0;
            out_tw_ret[j] = 0.0;
            continue;
        }
        int tid = ins->target_ids[j];
        if (ins->dist[depot_id][tid] > rad) {
            out_feasible[j] = 0;
            out_dt_to[j] = 0.0;
            out_e_step[j] = 0.0;
            out_dt_ret[j] = 0.0;
            out_tw_go[j] = 0.0;
            out_tw_ret[j] = 0.0;
            continue;
        }
        double dt_go = leg_flight_minutes(ins, cur_node, tid, t_cur);
        double t_after_svc = t_cur + dt_go + ins->svc_time[tid];
        double dt_ret = leg_flight_minutes(ins, tid, depot_id, t_after_svc);
        double e_step = dt_go * ins->p1_flight + ins->svc_energy[tid];
        double e_ret = dt_ret * ins->p1_flight;

        out_dt_to[j] = dt_go;
        out_e_step[j] = e_step;
        out_dt_ret[j] = dt_ret;

        if (ins->wind.enabled) {
            double tx = ins->x[tid], ty = ins->y[tid];
            double d1 = ins->dist[cur_node][tid];
            if (d1 > 1e-9) {
                double ux1 = (tx - cx) / d1, uy1 = (ty - cy) / d1;
                double wx_m, wy_m;
                eval_wind_vec(&ins->wind, 0.5 * (cx + tx), 0.5 * (cy + ty), t_cur + 0.5 * dt_go, &wx_m, &wy_m);
                out_tw_go[j] = (wx_m * ux1 + wy_m * uy1) / va;
            } else {
                out_tw_go[j] = 0.0;
            }
            double d2 = ins->dist[tid][depot_id];
            if (d2 > 1e-9) {
                double ux2 = (dx0 - tx) / d2, uy2 = (dy0 - ty) / d2;
                double wx_r, wy_r;
                eval_wind_vec(&ins->wind, 0.5 * (tx + dx0), 0.5 * (ty + dy0), t_after_svc + 0.5 * dt_ret, &wx_r, &wy_r);
                out_tw_ret[j] = (wx_r * ux2 + wy_r * uy2) / va;
            } else {
                out_tw_ret[j] = 0.0;
            }
        } else {
            out_tw_go[j] = 0.0;
            out_tw_ret[j] = 0.0;
        }

        if (e_step + e_ret <= rem_bat && (dt_go + ins->svc_time[tid] + dt_ret) <= rem_dur) {
            out_feasible[j] = 1;
        } else {
            out_feasible[j] = 0;
        }
    }
}

/* Fast intra-drone & inter-drone local refinement (Calm & Dynamic Wind aware!):
 * Applies strict-improving:
 *   1. Intra-trip 2-opt (for calm: symmetric check; for wind: full drone schedule re-eval!)
 *   2. Intra-trip single-node relocate (or-opt-1)
 *   3. Cross-trip relocate & swap within same drone
 *   4. Cross-drone relocate & swap at same DABS station
 *   5. Trip-Sequence Swap (reorders trips of the same drone — critical in dynamic wind!)
 * Guarantees 0 constraint violations.
 */
static double eval_station_drones_time(
    const EnvInstance *ins, int depot_id, int kind,
    int nt0, int (*tr0)[16], const int *len0,
    int nt1, int (*tr1)[16], const int *len1,
    int *ok_out
) {
    int starts[128], flat[MAX_NODES];
    double t0 = 0.0, f0 = 0.0, t1 = 0.0, f1 = 0.0;
    if (kind == 2) {
        int pos = 0;
        starts[0] = 0;
        for (int t = 0; t < nt0; t++) {
            for (int k = 0; k < len0[t]; k++) flat[pos++] = tr0[t][k];
            starts[t + 1] = pos;
        }
        if (!eval_drone_schedule(ins, depot_id, kind, 0, starts, flat, nt0, &t0, &f0)) {
            *ok_out = 0;
            return 1e18;
        }
    } else if (nt0 > 0) {
        for (int t = 0; t < nt0; t++) if (len0[t] > 0) { *ok_out = 0; return 1e18; }
    }
    int pos = 0;
    starts[0] = 0;
    for (int t = 0; t < nt1; t++) {
        for (int k = 0; k < len1[t]; k++) flat[pos++] = tr1[t][k];
        starts[t + 1] = pos;
    }
    if (!eval_drone_schedule(ins, depot_id, kind, 1, starts, flat, nt1, &t1, &f1)) {
        *ok_out = 0;
        return 1e18;
    }
    *ok_out = 1;
    return t0 + t1;
}

double polish_station_routes(
    const EnvInstance *ins, int station_idx, int kind,
    int *nt0_io, int tr0[64][16], int len0[64],
    int *nt1_io, int tr1[64][16], int len1[64],
    int max_passes
) {
    int depot_id = ins->station_ids[station_idx];
    if (kind == 0) return 0.0;
    int nt0 = *nt0_io, nt1 = *nt1_io;
    int ok = 0;
    double best_t = eval_station_drones_time(ins, depot_id, kind, nt0, tr0, len0, nt1, tr1, len1, &ok);
    if (!ok) return best_t;

    for (int pass = 0; pass < max_passes; pass++) {
        int improved = 0;

        /* 1. Trip-sequence swap (only matters when wind is enabled!) */
        if (ins->wind.enabled) {
            for (int di = (kind == 2 ? 0 : 1); di <= 1; di++) {
                int nt = (di == 0) ? nt0 : nt1;
                int (*tr)[16] = (di == 0) ? tr0 : tr1;
                int *ln = (di == 0) ? len0 : len1;
                for (int a = 0; a < nt - 1; a++) {
                    if (ln[a] == 0) continue;
                    for (int b = a + 1; b < nt; b++) {
                        if (ln[b] == 0) continue;
                        int tmp[16], tl = ln[a];
                        memcpy(tmp, tr[a], sizeof(int) * 16);
                        memcpy(tr[a], tr[b], sizeof(int) * 16);
                        ln[a] = ln[b];
                        memcpy(tr[b], tmp, sizeof(int) * 16);
                        ln[b] = tl;

                        double cand = eval_station_drones_time(ins, depot_id, kind, nt0, tr0, len0, nt1, tr1, len1, &ok);
                        if (ok && cand < best_t - 1e-9) {
                            best_t = cand;
                            improved = 1;
                        } else {
                            tl = ln[a];
                            memcpy(tmp, tr[a], sizeof(int) * 16);
                            memcpy(tr[a], tr[b], sizeof(int) * 16);
                            ln[a] = ln[b];
                            memcpy(tr[b], tmp, sizeof(int) * 16);
                            ln[b] = tl;
                        }
                    }
                }
            }
        }

        /* 2. Intra-trip reversal (2-opt) & single-node intra-trip relocate */
        for (int di = (kind == 2 ? 0 : 1); di <= 1; di++) {
            int nt = (di == 0) ? nt0 : nt1;
            int (*tr)[16] = (di == 0) ? tr0 : tr1;
            int *ln = (di == 0) ? len0 : len1;
            for (int t = 0; t < nt; t++) {
                int L = ln[t];
                if (L < 2) continue;
                for (int i = 0; i < L - 1; i++) {
                    for (int j = i + 1; j < L; j++) {
                        /* reverse [i..j] */
                        for (int p = i, q = j; p < q; p++, q--) {
                            int z = tr[t][p]; tr[t][p] = tr[t][q]; tr[t][q] = z;
                        }
                        double cand = eval_station_drones_time(ins, depot_id, kind, nt0, tr0, len0, nt1, tr1, len1, &ok);
                        if (ok && cand < best_t - 1e-9) {
                            best_t = cand;
                            improved = 1;
                        } else {
                            for (int p = i, q = j; p < q; p++, q--) {
                                int z = tr[t][p]; tr[t][p] = tr[t][q]; tr[t][q] = z;
                            }
                        }
                    }
                }
            }
        }

        /* 3. Cross-trip & Cross-drone 1-node Relocate within station */
        for (int s_di = (kind == 2 ? 0 : 1); s_di <= 1; s_di++) {
            int *s_nt = (s_di == 0) ? &nt0 : &nt1;
            int (*s_tr)[16] = (s_di == 0) ? tr0 : tr1;
            int *s_ln = (s_di == 0) ? len0 : len1;
            for (int st = 0; st < *s_nt; st++) {
                for (int sp = 0; sp < s_ln[st]; sp++) {
                    int node = s_tr[st][sp];
                    /* remove node from (s_di, st, sp) */
                    for (int k = sp; k < s_ln[st] - 1; k++) s_tr[st][k] = s_tr[st][k + 1];
                    s_ln[st]--;

                    int best_ddi = -1, best_dt = -1, best_dp = -1;
                    for (int d_di = (kind == 2 ? 0 : 1); d_di <= 1; d_di++) {
                        int d_nt = (d_di == 0) ? nt0 : nt1;
                        int (*d_tr)[16] = (d_di == 0) ? tr0 : tr1;
                        int *d_ln = (d_di == 0) ? len0 : len1;
                        for (int dt = 0; dt < d_nt; dt++) {
                            if (d_ln[dt] >= 15) continue;
                            for (int dp = 0; dp <= d_ln[dt]; dp++) {
                                if (d_di == s_di && dt == st && dp == sp) continue;
                                for (int k = d_ln[dt]; k > dp; k--) d_tr[dt][k] = d_tr[dt][k - 1];
                                d_tr[dt][dp] = node;
                                d_ln[dt]++;

                                double cand = eval_station_drones_time(ins, depot_id, kind, nt0, tr0, len0, nt1, tr1, len1, &ok);
                                if (ok && cand < best_t - 1e-9) {
                                    best_t = cand;
                                    best_ddi = d_di; best_dt = dt; best_dp = dp;
                                }

                                for (int k = dp; k < d_ln[dt] - 1; k++) d_tr[dt][k] = d_tr[dt][k + 1];
                                d_ln[dt]--;
                            }
                        }
                    }

                    if (best_ddi >= 0) {
                        int (*d_tr)[16] = (best_ddi == 0) ? tr0 : tr1;
                        int *d_ln = (best_ddi == 0) ? len0 : len1;
                        for (int k = d_ln[best_dt]; k > best_dp; k--) d_tr[best_dt][k] = d_tr[best_dt][k - 1];
                        d_tr[best_dt][best_dp] = node;
                        d_ln[best_dt]++;
                        improved = 1;
                        sp--;
                        if (s_ln[st] <= 0) break;
                    } else {
                        /* restore */
                        for (int k = s_ln[st]; k > sp; k--) s_tr[st][k] = s_tr[st][k - 1];
                        s_tr[st][sp] = node;
                        s_ln[st]++;
                    }
                }
            }
        }

        /* 4. Cross-trip & Cross-drone 2-node Swap within station */
        for (int di1 = (kind == 2 ? 0 : 1); di1 <= 1; di1++) {
            int nt_a = (di1 == 0) ? nt0 : nt1;
            int (*tr_a)[16] = (di1 == 0) ? tr0 : tr1;
            int *ln_a = (di1 == 0) ? len0 : len1;
            for (int t1 = 0; t1 < nt_a; t1++) {
                for (int p1 = 0; p1 < ln_a[t1]; p1++) {
                    for (int di2 = di1; di2 <= 1; di2++) {
                        int nt_b = (di2 == 0) ? nt0 : nt1;
                        int (*tr_b)[16] = (di2 == 0) ? tr0 : tr1;
                        int *ln_b = (di2 == 0) ? len0 : len1;
                        int t2_start = (di2 == di1) ? t1 + 1 : 0;
                        for (int t2 = t2_start; t2 < nt_b; t2++) {
                            for (int p2 = 0; p2 < ln_b[t2]; p2++) {
                                int z = tr_a[t1][p1];
                                tr_a[t1][p1] = tr_b[t2][p2];
                                tr_b[t2][p2] = z;

                                double cand = eval_station_drones_time(ins, depot_id, kind, nt0, tr0, len0, nt1, tr1, len1, &ok);
                                if (ok && cand < best_t - 1e-9) {
                                    best_t = cand;
                                    improved = 1;
                                } else {
                                    z = tr_a[t1][p1];
                                    tr_a[t1][p1] = tr_b[t2][p2];
                                    tr_b[t2][p2] = z;
                                }
                            }
                        }
                    }
                }
            }
        }

        if (!improved) break;
    }

    /* Strip empty trips cleanly */
    int w0 = 0;
    for (int t = 0; t < nt0; t++) {
        if (len0[t] > 0) {
            if (w0 != t) { memcpy(tr0[w0], tr0[t], sizeof(int) * 16); len0[w0] = len0[t]; }
            w0++;
        }
    }
    *nt0_io = w0;
    int w1 = 0;
    for (int t = 0; t < nt1; t++) {
        if (len1[t] > 0) {
            if (w1 != t) { memcpy(tr1[w1], tr1[t], sizeof(int) * 16); len1[w1] = len1[t]; }
            w1++;
        }
    }
    *nt1_io = w1;
    return best_t;
}
