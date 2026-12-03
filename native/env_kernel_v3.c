/*
 * v3 High-Throughput Exact Physics, Rollout & Dynamic-Programming C Kernel (`env_kernel_v3.c`):
 *   1. Exact IEEE-754 Calm & Divergence-Free Spatiotemporal Wind Quadrature (-ffp-contract=off).
 *   2. Wind-Aware 3^S Bitmask Cover + Boundary Load-Shedding Branch-and-Bound (`enumerate_top_station_configs_v3`).
 *   3. Upgraded Bitboard C-Batched Vectorized RL Rollout Engine (`CBatchEnvV3`, B <= 128):
 *        - Fixes Bug K1: Voronoi-weighted primary workload holdback on DABS-SD + primary-territory station priority.
 *        - Fixes Bug K2: Full-pack (`target_L = 4` LD / `3` SD) premature-stop gate + 3-step `L=4` clique lookahead.
 *        - Fixes Bug K3: Signed Active-Station Voronoi Margin `e[10]` (eliminates cross-station target theft).
 *        - Fixes Bug K4: Step-0 KNN-3 chiral entry cross-product + angular-extremum & chord-crossing flags (`EDGE_FEAT_DIM=22`).
 *        - Asymmetric planning battery reserves (`bat_res_ld`, `bat_res_sd`).
 *   4. Exact Single-Drone & 2-Drone DABS Wind-Phase Bitmask DP (`dp_schedule_trips_wind`, `dp_station_two_drone_wind`)
 *      embedded directly inside `polish_station_routes_v3`.
 *   5. Acyclic 128-bit Elementary Time-Bucketed Pricing DP (`build_station_trip_grid`, `price_drone_schedules_wind`)
 *      & Exact Calm-Air Branch-and-Bound 1..5-Node Trip Pricer (`enumerate_calm_trips_bnb`).
 *   Zero mutable static globals — 100% thread-safe & OpenMP-reentrant.
 */
#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#ifdef _OPENMP
#include <omp.h>
#endif

#define MAX_NODES 512
#define MAX_STATIONS 24
#define MAX_BATCH 128
#define MAX_CANDS 96
#define BITWORDS 8
#define KNN_K 10
#define WIND_QUAD_STEPS 6
#define PI_VAL 3.14159265358979323846

#define NODE_FEAT_T_DIM 14
#define NODE_FEAT_S_DIM 8
#define PAIR_BIAS_DIM 6
#define CTX_SCAL_DIM 12
#define EDGE_FEAT_DIM_V3 22
#define STOP_FEAT_DIM 7

typedef struct {
    int enabled;
    double w_syn_base;
    double w_syn_amp;
    double period_speed_min;
    double phase_speed;
    double theta0;
    double omega_rot;
    double theta_osc_amp;
    double period_theta_min;
    double vortex_amp;
    double L_x;
    double L_y;
    double center_x;
    double center_y;
    double vortex_omega;
    double gust_amp;
    double gust_seed;
    double w_cap;
} WindConfigV3;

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
    double speed_m_per_min;
    double p1_flight;
    double small_bat;
    double large_bat;
    double small_rad;
    double large_rad;
    double small_dur;
    double large_dur;
    double small_st_cost;
    double large_st_cost;
    double small_dr_cost;
    double large_dr_cost;
    double time_cost;
    WindConfigV3 wind;
    int knn_j[MAX_NODES][KNN_K];
    int knn_cnt[MAX_NODES];
    double nn3_avg_dist[MAX_NODES];
} EnvInstanceV3;

/* ---------- Exact Wind Vector, Analytic Curl & 1-Pt Feature Helper ---------- */
void eval_wind_vec_v3(const WindConfigV3 *w, double px, double py, double t_min,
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

static inline double eval_local_vorticity_v3(const WindConfigV3 *w, double px, double py, double t_min, double va) {
    if (!w->enabled || w->vortex_amp == 0.0) return 0.0;
    double mod_t = 0.75 + 0.25 * cos(w->vortex_omega * t_min + w->phase_speed);
    double kx = 2.0 * PI_VAL * (px - w->center_x) / w->L_x;
    double ky = 2.0 * PI_VAL * (py - w->center_y) / w->L_y;
    double s_xy = sin(kx) * sin(ky);
    double curl = w->vortex_amp * mod_t * s_xy * (2.0 * PI_VAL / w->L_x)
                  * (1.0 + (w->L_x * w->L_x) / (w->L_y * w->L_y));
    return curl * (w->L_x / (2.0 * PI_VAL * va));
}

static inline double fast_leg_minutes_1pt_v3(const EnvInstanceV3 *ins, int node_a, int node_b, double t_dep_min) {
    double d = ins->dist[node_a][node_b];
    if (d <= 0.0) return 0.0;
    if (!ins->wind.enabled) return d / ins->speed_m_per_min;
    double ax = ins->x[node_a], ay = ins->y[node_a];
    double bx = ins->x[node_b], by = ins->y[node_b];
    double ux = (bx - ax) / d, uy = (by - ay) / d;
    double va = ins->speed_m_per_min / 60.0;
    double wx, wy;
    eval_wind_vec_v3(&ins->wind, 0.5 * (ax + bx), 0.5 * (ay + by), t_dep_min + 0.5 * (d / 900.0), &wx, &wy);
    double w_par = wx * ux + wy * uy;
    double w_perp2 = (wx * wx + wy * wy) - w_par * w_par;
    double disc = va * va - w_perp2;
    double vg = w_par + sqrt(disc > 1.0 ? disc : 1.0);
    if (vg < 1.0) vg = 1.0;
    return d / (60.0 * vg);
}

void init_instance_knn_v3(EnvInstanceV3 *ins) {
    int N = ins->n_targets;
    for (int j = 0; j < N; j++) {
        int tid = ins->target_ids[j];
        double best_d[KNN_K];
        int best_k[KNN_K];
        int cnt = 0;
        for (int k = 0; k < N; k++) {
            if (k == j) continue;
            double d = ins->dist[tid][ins->target_ids[k]];
            int pos = cnt;
            if (cnt < KNN_K) {
                cnt++;
            } else if (d >= best_d[KNN_K - 1]) {
                continue;
            } else {
                pos = KNN_K - 1;
            }
            while (pos > 0 && d < best_d[pos - 1]) {
                best_d[pos] = best_d[pos - 1];
                best_k[pos] = best_k[pos - 1];
                pos--;
            }
            best_d[pos] = d;
            best_k[pos] = k;
        }
        ins->knn_cnt[j] = cnt;
        for (int m = 0; m < cnt; m++) ins->knn_j[j][m] = best_k[m];
        int n3 = cnt < 3 ? cnt : 3;
        double s = 0.0;
        for (int m = 0; m < n3; m++) s += best_d[m];
        ins->nn3_avg_dist[j] = (n3 > 0) ? (s / n3) : 1500.0;
    }
}

double leg_flight_minutes_v3(const EnvInstanceV3 *ins, int node_a, int node_b, double t_dep_min) {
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
    double va = ins->speed_m_per_min / 60.0;
    double t_cur = t_dep_min;
    for (int k = 0; k < WIND_QUAD_STEPS; k++) {
        double s_mid = ((double)k + 0.5) * ds;
        double mx = ax + s_mid * ux;
        double my = ay + s_mid * uy;
        double wx, wy;
        eval_wind_vec_v3(&ins->wind, mx, my, t_cur, &wx, &wy);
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

int eval_single_trip_v3(const EnvInstanceV3 *ins, int depot_id, const int *trip, int len,
                        double t_start_min, double bat_cap,
                        double *t_end_out, double *energy_out, double *flight_min_out) {
    if (len <= 0) {
        *t_end_out = t_start_min;
        *energy_out = 0.0;
        *flight_min_out = 0.0;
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
    double max_vg_m_per_min = ins->wind.enabled ? (60.0 * (15.0 + ins->wind.w_cap)) : ins->speed_m_per_min;
    if (min_svc_e + (euclid_len / max_vg_m_per_min) * ins->p1_flight > bat_cap + 1e-12) {
        return 0;
    }

    double t = t_start_min;
    double fly_min = 0.0;
    int prev = depot_id;
    for (int i = 0; i < len; i++) {
        int cur = trip[i];
        double dt = leg_flight_minutes_v3(ins, prev, cur, t);
        fly_min += dt;
        t += dt + ins->svc_time[cur];
        prev = cur;
    }
    double dt_back = leg_flight_minutes_v3(ins, prev, depot_id, t);
    fly_min += dt_back;
    t += dt_back;
    double energy = fly_min * ins->p1_flight + min_svc_e;
    *t_end_out = t;
    *energy_out = energy;
    *flight_min_out = fly_min;
    return (energy <= bat_cap) ? 1 : 0;
}

static int eval_drone_schedule_from_t_v3(const EnvInstanceV3 *ins, int depot_id, int kind, int drone_idx,
                                         double t_init,
                                         const int *trip_starts, const int *flat_nodes, int n_trips,
                                         double *total_time_out, double *total_flight_out) {
    if (kind == 0 || (kind == 1 && drone_idx == 0)) {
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

    double t_cur = t_init;
    double total_fly = 0.0;
    if (t_cur > max_dur) return 0;
    for (int tr = 0; tr < n_trips; tr++) {
        int b = trip_starts[tr], e = trip_starts[tr + 1];
        int len = e - b;
        if (len <= 0) continue;
        for (int j = 0; j < len; j++) {
            if (ins->dist[depot_id][flat_nodes[b + j]] > rad) return 0;
        }
        double t_end, eng, fly_m;
        if (!eval_single_trip_v3(ins, depot_id, flat_nodes + b, len, t_cur, bat_cap,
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

int eval_drone_schedule_v3(const EnvInstanceV3 *ins, int depot_id, int kind, int drone_idx,
                           const int *trip_starts, const int *flat_nodes, int n_trips,
                           double *total_time_out, double *total_flight_out) {
    return eval_drone_schedule_from_t_v3(
        ins, depot_id, kind, drone_idx, 0.0, trip_starts, flat_nodes, n_trips, total_time_out, total_flight_out
    );
}

/* =========================================================================
 * 1. Wind-Aware Exact 3^S Bitmask Cover + Load-Shedding Station Enumerator
 * ========================================================================= */
typedef struct {
    int S, N, n_words;
    uint64_t cov_mask[MAX_STATIONS][3][BITWORDS];
    uint64_t suffix_union[MAX_STATIONS + 1][BITWORDS];
    uint64_t full_mask[BITWORDS];
    double st_rt_min[MAX_STATIONS][MAX_NODES]; /* best multi-phase round-trip min from station s to j */
    double min_work_needed;
    double best_min_fc;
    double fc_cutoff;
    int cur_cfg[MAX_STATIONS];
    int max_out;
    int out_cnt;
    int *out_cfgs;
    double *out_scores;
    const EnvInstanceV3 *ins;
} CoverBnBV3;

static double score_station_cfg_proxy_v3(const CoverBnBV3 *ctx, const int *cfg, double fc) {
    const EnvInstanceV3 *ins = ctx->ins;
    int N = ins->n_targets, S = ins->n_stations;
    double proxy_fly_min = 0.0;
    double st_load[MAX_STATIONS];
    int uniq_cnt[MAX_STATIONS];
    int assign_s[MAX_NODES];
    int second_s[MAX_NODES];
    double delta_second[MAX_NODES];
    double item_load[MAX_NODES];

    for (int s = 0; s < S; s++) {
        st_load[s] = 0.0;
        uniq_cnt[s] = 0;
    }

    for (int j = 0; j < N; j++) {
        int tid = ins->target_ids[j];
        double best_eff = 1e18, sec_eff = 1e18;
        int b_s = -1, s_s = -1;
        for (int s = 0; s < S; s++) {
            int k = cfg[s];
            if (!k) continue;
            double rad = (k == 2) ? ins->large_rad : ins->small_rad;
            if (ins->dist[ins->station_ids[s]][tid] <= rad) {
                /* Use wind-phase-aware stem round-trip minutes divided by expected loop size! */
                double stem_min = ctx->st_rt_min[s][j] / ((k == 2) ? 3.55 : 2.75);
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
        double link_min = (0.72 * ins->nn3_avg_dist[j]) / (ins->wind.enabled ? 960.0 : 900.0);
        double est_min = best_eff + link_min;
        proxy_fly_min += est_min;
        assign_s[j] = b_s;
        second_s[j] = s_s;
        delta_second[j] = (s_s >= 0) ? (sec_eff - best_eff) : 1e9;
        item_load[j] = est_min + 10.0;
        st_load[b_s] += item_load[j];
    }

    for (int s = 0; s < S; s++) {
        int k = cfg[s];
        if (!k) continue;
        double max_cap = (k == 2) ? 1200.0 : 480.0;
        if ((double)uniq_cnt[s] * 10.2 > max_cap) return 1e18;
    }
    for (int s = 0; s < S; s++) {
        int k = cfg[s];
        if (!k) continue;
        double soft_cap = (k == 2) ? 1160.0 : 465.0;
        if (st_load[s] <= soft_cap) continue;
        for (int j = 0; j < N && st_load[s] > soft_cap; j++) {
            if (assign_s[j] == s && second_s[j] >= 0) {
                int s2 = second_s[j];
                double cap2 = (cfg[s2] == 2) ? 1160.0 : 465.0;
                if (st_load[s2] + item_load[j] <= cap2) {
                    st_load[s] -= item_load[j];
                    st_load[s2] += item_load[j];
                    assign_s[j] = s2;
                    proxy_fly_min += delta_second[j];
                }
            }
        }
    }
    double over_pen = 0.0;
    for (int s = 0; s < S; s++) {
        int k = cfg[s];
        if (k == 1 && st_load[s] > 485.0) over_pen += (st_load[s] - 485.0) * 1.2;
        if (k == 2 && st_load[s] > 1205.0) over_pen += (st_load[s] - 1205.0) * 1.2;
    }
    return fc + 0.5 * proxy_fly_min + over_pen;
}

static void dfs_cover_bnb_v3(CoverBnBV3 *ctx, int idx, const uint64_t *cov_so_far, double fc_so_far, double cap_so_far) {
    if (fc_so_far > ctx->fc_cutoff) return;
    for (int w = 0; w < ctx->n_words; w++) {
        if (((cov_so_far[w] | ctx->suffix_union[idx][w]) & ctx->full_mask[w]) != ctx->full_mask[w]) {
            return;
        }
    }
    if (idx == ctx->S) {
        if (cap_so_far < ctx->min_work_needed) return;
        double sc = score_station_cfg_proxy_v3(ctx, ctx->cur_cfg, fc_so_far);
        if (sc >= 1e17) return;
        if (fc_so_far < ctx->best_min_fc) {
            ctx->best_min_fc = fc_so_far;
            if (fc_so_far + 68.0 < ctx->fc_cutoff) {
                ctx->fc_cutoff = fc_so_far + 68.0;
            }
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
            memcpy(ctx->out_cfgs + pos * MAX_STATIONS, ctx->out_cfgs + (pos - 1) * MAX_STATIONS, sizeof(int) * MAX_STATIONS);
            pos--;
        }
        ctx->out_scores[pos] = sc;
        memcpy(ctx->out_cfgs + pos * MAX_STATIONS, ctx->cur_cfg, sizeof(int) * MAX_STATIONS);
        return;
    }

    static const double fcs[3] = {0.0, 27.8, 43.4};
    static const double caps[3] = {0.0, 480.0, 1200.0};
    for (int k = 0; k < 3; k++) {
        ctx->cur_cfg[idx] = k;
        uint64_t next_cov[BITWORDS];
        for (int w = 0; w < ctx->n_words; w++) {
            next_cov[w] = cov_so_far[w] | ctx->cov_mask[idx][k][w];
        }
        dfs_cover_bnb_v3(ctx, idx + 1, next_cov, fc_so_far + fcs[k], cap_so_far + caps[k]);
    }
}

int enumerate_top_station_configs_v3(const EnvInstanceV3 *ins, int max_out, int *out_cfgs_flat, double *out_scores) {
    CoverBnBV3 ctx;
    memset(&ctx, 0, sizeof(ctx));
    ctx.S = ins->n_stations;
    ctx.N = ins->n_targets;
    ctx.n_words = (ctx.N + 63) / 64;
    ctx.ins = ins;
    ctx.min_work_needed = 10.5 * (double)ctx.N;
    ctx.best_min_fc = 1e18;
    ctx.fc_cutoff = 43.4 * ctx.S;
    ctx.max_out = max_out;
    ctx.out_cnt = 0;
    ctx.out_cfgs = out_cfgs_flat;
    ctx.out_scores = out_scores;

    for (int j = 0; j < ctx.N; j++) {
        ctx.full_mask[j >> 6] |= (1ULL << (j & 63));
    }
    for (int s = 0; s < ctx.S; s++) {
        int sid = ins->station_ids[s];
        for (int j = 0; j < ctx.N; j++) {
            int tid = ins->target_ids[j];
            double d = ins->dist[sid][tid];
            if (d <= ins->small_rad) ctx.cov_mask[s][1][j >> 6] |= (1ULL << (j & 63));
            if (d <= ins->large_rad) ctx.cov_mask[s][2][j >> 6] |= (1ULL << (j & 63));
            if (d <= ins->large_rad) {
                if (!ins->wind.enabled) {
                    ctx.st_rt_min[s][j] = 2.0 * d / 900.0;
                } else {
                    /* Evaluate wind stem round-trip over 4 wind-cycle phases (0, 38, 76, 114 min)
                     * and blend best-window (65%) + mean-window (35%) so tied-fc configs rank wind-accurately! */
                    double best_rt = 1e18, sum_rt = 0.0;
                    for (int p = 0; p < 4; p++) {
                        double t0 = 38.0 * p;
                        double dg = fast_leg_minutes_1pt_v3(ins, sid, tid, t0);
                        double dr = fast_leg_minutes_1pt_v3(ins, tid, sid, t0 + dg + 10.0);
                        double rt = dg + dr;
                        if (rt < best_rt) best_rt = rt;
                        sum_rt += rt;
                    }
                    ctx.st_rt_min[s][j] = 0.65 * best_rt + 0.35 * (0.25 * sum_rt);
                }
            } else {
                ctx.st_rt_min[s][j] = 1e9;
            }
        }
    }
    for (int s = ctx.S - 1; s >= 0; s--) {
        for (int w = 0; w < ctx.n_words; w++) {
            ctx.suffix_union[s][w] = ctx.suffix_union[s + 1][w] | ctx.cov_mask[s][2][w];
        }
    }
    uint64_t zero_cov[BITWORDS];
    memset(zero_cov, 0, sizeof(zero_cov));
    dfs_cover_bnb_v3(&ctx, 0, zero_cov, 0.0, 0.0);
    return ctx.out_cnt;
}

/* =========================================================================
 * 2. C-Batched Bitboard Vectorized RL Rollout Engine (`CBatchEnvV3`)
 * ========================================================================= */
typedef struct {
    int station_types[MAX_STATIONS];
    double fixed_cost;
    int n_drones;
    int dr_si[MAX_STATIONS * 2];
    int dr_di[MAX_STATIONS * 2];
    int dr_is_ld[MAX_STATIONS * 2];
    double dr_cap[MAX_STATIONS * 2];
    double dr_plan_cap[MAX_STATIONS * 2];
    double dr_max_dur[MAX_STATIONS * 2];
    double dr_rad[MAX_STATIONS * 2];
    int st_cov_cnt[MAX_STATIONS];
    int st_cov_j[MAX_STATIONS][MAX_NODES];
    uint64_t st_cov_bits[MAX_STATIONS][BITWORDS];
    int cov_deg[MAX_NODES];
    double second_st_margin[MAX_NODES];
    double rt_epoch[MAX_NODES][5];
    double ang_extremum[MAX_STATIONS][MAX_NODES]; /* precomputed angular extremum per (s, j) */
} CConfigCacheV3;

typedef struct {
    uint64_t unvis_bits[BITWORDS];
    int rem_unvisited;
    int done;
    int feasible;
    double total_cost;
    int active_dr;
    int cur_node;
    int cur_gidx;
    double t_cur;
    double rem_bat;
    double rem_dur;
    int cur_trip_len;
    int cur_trip[16];
    double init_clock[MAX_STATIONS * 2];
    double dr_clock[MAX_STATIONS * 2];
    uint8_t dr_exhausted[MAX_STATIONS * 2];
    uint8_t st_tie_rank[MAX_STATIONS];
    uint8_t rollout_mode; /* diversifies wind resonance weight across rollouts */
    int n_trips[MAX_STATIONS * 2];
    int trip_starts[MAX_STATIONS * 2][65];
    int flat_nodes[MAX_STATIONS * 2][MAX_NODES];
    /* Cached current step feasible candidates */
    int cand_cnt;
    int can_stop_early;
    int cand_j[MAX_CANDS];
    double cand_dt_go[MAX_CANDS];
    double cand_e_step[MAX_CANDS];
    double cand_dt_ret[MAX_CANDS];
    double cand_detour[MAX_CANDS];
    double cand_tw_go[MAX_CANDS];
    double cand_tw_ret[MAX_CANDS];
    double cand_2step_det[MAX_CANDS];
    double cand_tw_chain[MAX_CANDS];
    uint8_t cand_can_chain[MAX_CANDS];
    uint8_t cand_can_pack3[MAX_CANDS];
    double cand_3step_det[MAX_CANDS];
    double cand_vor_margin[MAX_CANDS];
    double dt_cur_ret;
    double min_detour;
    int n_chainable_cands;
} CRolloutStateV3;

typedef struct {
    int B;
    int wind_aware;
    double bat_res_ld;
    double bat_res_sd;
    CConfigCacheV3 cfg;
    CRolloutStateV3 s[MAX_BATCH];
} CBatchEnvV3;

CBatchEnvV3 *cbatch_alloc_v3(void) {
    return (CBatchEnvV3 *)calloc(1, sizeof(CBatchEnvV3));
}

void cbatch_free_v3(CBatchEnvV3 *p) {
    if (p) free(p);
}

static inline int drone_has_unvisited_v3(const CConfigCacheV3 *cfg, const CRolloutStateV3 *st, int d_idx, int n_words) {
    int si = cfg->dr_si[d_idx];
    for (int w = 0; w < n_words; w++) {
        if (st->unvis_bits[w] & cfg->st_cov_bits[si][w]) return 1;
    }
    return 0;
}

static inline int segments_properly_intersect(
    double ax, double ay, double bx, double by,
    double cx, double cy, double dx, double dy
) {
    double c1 = (bx - ax) * (cy - ay) - (by - ay) * (cx - ax);
    double c2 = (bx - ax) * (dy - ay) - (by - ay) * (dx - ax);
    if (c1 * c2 >= -1e-6) return 0;
    double c3 = (dx - cx) * (ay - cy) - (dy - cy) * (ax - cx);
    double c4 = (dx - cx) * (by - cy) - (dy - cy) * (bx - cx);
    return (c3 * c4 < -1e-6) ? 1 : 0;
}

/* Compute closest OTHER unexhausted open station distance to target `tid` */
static inline double closest_other_active_station_dist(
    const EnvInstanceV3 *ins, const CConfigCacheV3 *cfg, const CRolloutStateV3 *st,
    int si_self, int tid
) {
    double d_oth = 1e9;
    for (int d = 0; d < cfg->n_drones; d++) {
        if (st->dr_exhausted[d]) continue;
        int so = cfg->dr_si[d];
        if (so == si_self) continue;
        if (st->dr_clock[d] >= cfg->dr_max_dur[d] - 12.0) continue;
        double dist_o = ins->dist[ins->station_ids[so]][tid];
        if (dist_o <= cfg->dr_rad[d] && dist_o < d_oth) {
            d_oth = dist_o;
        }
    }
    return d_oth;
}

/* Upgraded Voronoi-Respecting & Wind-Resonant `select_next_drone_v3` (Fixes Bug K1!) */
static int select_next_drone_v3(const EnvInstanceV3 *ins, const CConfigCacheV3 *cfg,
                                const CRolloutStateV3 *st, int wind_aware) {
    int n_words = (ins->n_targets + 63) / 64;
    int best_d = -1;
    double best_key = 1e18;
    double va = ins->speed_m_per_min / 60.0;

    int ld_of_st[MAX_STATIONS];
    for (int s = 0; s < ins->n_stations; s++) ld_of_st[s] = -1;
    for (int d = 0; d < cfg->n_drones; d++) {
        if (cfg->dr_is_ld[d]) ld_of_st[cfg->dr_si[d]] = d;
    }

    for (int d = 0; d < cfg->n_drones; d++) {
        if (st->dr_exhausted[d]) continue;
        if (!drone_has_unvisited_v3(cfg, st, d, n_words)) continue;
        int si = cfg->dr_si[d];
        double clk = st->dr_clock[d];
        double rem_d = cfg->dr_max_dur[d] - clk;
        if (rem_d <= 12.0) continue;

        int depot_id = ins->station_ids[si];
        int st_unvis = 0;
        int primary_cnt = 0;
        double vor_work_min = 0.0;
        double min_d = 1e9;
        double min_prim_d = 1e9;

        for (int m = 0; m < cfg->st_cov_cnt[si]; m++) {
            int j = cfg->st_cov_j[si][m];
            if (st->unvis_bits[j >> 6] & (1ULL << (j & 63))) {
                st_unvis++;
                int tid = ins->target_ids[j];
                double dd = ins->dist[depot_id][tid];
                if (dd < min_d) min_d = dd;
                double d_oth = closest_other_active_station_dist(ins, cfg, st, si, tid);
                if (dd <= d_oth + 50.0) {
                    primary_cnt++;
                    vor_work_min += 13.8;
                    if (dd < min_prim_d) min_prim_d = dd;
                } else if (dd <= d_oth + 650.0) {
                    vor_work_min += 4.8;
                }
            }
        }
        if (st_unvis == 0) continue;

        /* Fix Bug K1:
         *   - Calm Air (`!wind_aware`): time-invariant v_g=15 m/s -> hold back DABS-SD whenever LD fits vor_work_min <= 565!
         *   - Dynamic Wind (`wind_aware`): wind rotates with t, so forcing LD to fly t=0..530 across headwind epochs
         *     while paid-for SD sits idle destroys tailwind surfing! Unlock SD on dense stations or tailwind windows! */
        int ld_d = ld_of_st[si];
        double key;
        if (!wind_aware) {
            if (ld_d >= 0 && !cfg->dr_is_ld[d] && !st->dr_exhausted[ld_d]) {
                double clk_ld = st->dr_clock[ld_d];
                if (clk_ld < 525.0 && (clk_ld + vor_work_min <= 565.0)) {
                    continue;
                }
            }
            double eff_min_d = (primary_cnt > 0) ? min_prim_d : min_d;
            double no_prim_pen = (primary_cnt == 0) ? 13.5 : 0.0;
            double ld_bonus = cfg->dr_is_ld[d] ? -2.8 : 0.0;
            key = clk * 0.35 + (eff_min_d / 900.0) * 2.4 + no_prim_pen + ld_bonus + (double)st->st_tie_rank[si] * 2.2;
        } else {
            double sx = ins->x[depot_id], sy = ins->y[depot_id];
            double wx, wy;
            eval_wind_vec_v3(&ins->wind, sx, sy, clk, &wx, &wy);
            double max_tw = -2.0;
            for (int m = 0; m < cfg->st_cov_cnt[si]; m++) {
                int j = cfg->st_cov_j[si][m];
                if (!(st->unvis_bits[j >> 6] & (1ULL << (j & 63)))) continue;
                int tid = ins->target_ids[j];
                double dd = ins->dist[depot_id][tid];
                if (dd > 1e-6 && dd <= min_d + 1950.0) {
                    double tw = (wx * (ins->x[tid] - sx) + wy * (ins->y[tid] - sy)) / (dd * va);
                    if (tw > max_tw) max_tw = tw;
                }
            }
            if (max_tw < -1.5) max_tw = 0.0;

            if (ld_d >= 0 && !cfg->dr_is_ld[d] && !st->dr_exhausted[ld_d]) {
                double clk_ld = st->dr_clock[ld_d];
                if (clk_ld < 520.0 && (clk_ld + (double)st_unvis * 15.5 <= 555.0)) {
                    continue;
                }
            }

            double ld_bonus = cfg->dr_is_ld[d] ? -6.0 : 0.0;
            key = clk * 0.45 + (min_d / 900.0) * 2.2 - 8.5 * max_tw + ld_bonus + 1.8 * (double)st->st_tie_rank[si];
        }
        if (key < best_key) {
            best_key = key;
            best_d = d;
        }
    }
    return best_d;
}

static void compute_candidates_for_state_v3(const EnvInstanceV3 *ins, const CConfigCacheV3 *cfg,
                                            CRolloutStateV3 *st, int wind_aware) {
    int d_idx = st->active_dr;
    int si = cfg->dr_si[d_idx];
    int depot_id = ins->station_ids[si];
    int cur = st->cur_node;
    double t_cur = st->t_cur;
    double rem_bat = st->rem_bat;
    double rem_dur = st->rem_dur;
    double cx = ins->x[cur], cy = ins->y[cur];
    double sx = ins->x[depot_id], sy = ins->y[depot_id];
    double va = ins->speed_m_per_min / 60.0;

    st->dt_cur_ret = (cur == depot_id) ? 0.0 : leg_flight_minutes_v3(ins, cur, depot_id, t_cur);
    st->cand_cnt = 0;
    st->min_detour = 1e9;
    st->n_chainable_cands = 0;

    int raw_j[MAX_NODES];
    double raw_dt_go[MAX_NODES], raw_dt_ret[MAX_NODES], raw_e_step[MAX_NODES], raw_det[MAX_NODES];
    int n_raw = 0;

    int n_cov = cfg->st_cov_cnt[si];
    for (int m = 0; m < n_cov; m++) {
        int j = cfg->st_cov_j[si][m];
        if (!(st->unvis_bits[j >> 6] & (1ULL << (j & 63)))) continue;
        int tid = ins->target_ids[j];
        double dt_go = leg_flight_minutes_v3(ins, cur, tid, t_cur);
        double t_af = t_cur + dt_go + ins->svc_time[tid];
        double dt_ret = leg_flight_minutes_v3(ins, tid, depot_id, t_af);
        double e_step = dt_go * ins->p1_flight + ins->svc_energy[tid];
        double e_ret = dt_ret * ins->p1_flight;
        if (e_step + e_ret <= rem_bat && (dt_go + ins->svc_time[tid] + dt_ret) <= rem_dur) {
            raw_j[n_raw] = j;
            raw_dt_go[n_raw] = dt_go;
            raw_dt_ret[n_raw] = dt_ret;
            raw_e_step[n_raw] = e_step;
            raw_det[n_raw] = dt_go + dt_ret - st->dt_cur_ret;
            n_raw++;
        }
    }

    /* Always sort feasible candidates ascending by detour (`raw_det`) so `cand_idx[:, :K_sub]`
     * holds the K_sub lowest-detour targets for LEHD dynamic candidate subgraph attention! */
    int keep_n = (n_raw > MAX_CANDS) ? MAX_CANDS : n_raw;
    for (int a = 0; a < keep_n; a++) {
        int best = a;
        for (int b = a + 1; b < n_raw; b++) {
            if (raw_det[b] < raw_det[best]) best = b;
        }
        if (best != a) {
            int tj = raw_j[a]; raw_j[a] = raw_j[best]; raw_j[best] = tj;
            double v;
            v = raw_dt_go[a]; raw_dt_go[a] = raw_dt_go[best]; raw_dt_go[best] = v;
            v = raw_dt_ret[a]; raw_dt_ret[a] = raw_dt_ret[best]; raw_dt_ret[best] = v;
            v = raw_e_step[a]; raw_e_step[a] = raw_e_step[best]; raw_e_step[best] = v;
            v = raw_det[a]; raw_det[a] = raw_det[best]; raw_det[best] = v;
        }
    }
    n_raw = keep_n;

    st->cand_cnt = n_raw;
    int has_owned_low_det = 0;
    int target_L = cfg->dr_is_ld[d_idx] ? 4 : 3;
    double det_gate = (st->cur_trip_len < target_L - 1) ? 3.6 : 2.5;
    double rad = cfg->dr_rad[d_idx];

    for (int c = 0; c < n_raw; c++) {
        int j = raw_j[c];
        int tid = ins->target_ids[j];
        double dt_go = raw_dt_go[c];
        double dt_ret = raw_dt_ret[c];
        double e_step = raw_e_step[c];
        double det = raw_det[c];
        if (det < st->min_detour) st->min_detour = det;

        st->cand_j[c] = j;
        st->cand_dt_go[c] = dt_go;
        st->cand_dt_ret[c] = dt_ret;
        st->cand_e_step[c] = e_step;
        st->cand_detour[c] = det;

        /* Fix Bug K3: Signed Active-Station Voronoi Margin */
        double d_self = ins->dist[depot_id][tid];
        double d_oth = closest_other_active_station_dist(ins, cfg, st, si, tid);
        double vor_m = (d_oth < 1e8) ? ((d_oth - d_self) / 5000.0) : 1.0;
        if (vor_m > 1.0) vor_m = 1.0;
        if (vor_m < -1.0) vor_m = -1.0;
        st->cand_vor_margin[c] = vor_m;
        if (!wind_aware) {
            if (vor_m >= -0.14 && det < det_gate) {
                has_owned_low_det = 1;
            }
        } else {
            double w_gate = (st->cur_trip_len < target_L - 1) ? 4.4 : 3.2;
            if (vor_m >= -0.32 && det < w_gate) {
                has_owned_low_det = 1;
            }
        }

        double tx = ins->x[tid], ty = ins->y[tid];
        double t_af = t_cur + dt_go + ins->svc_time[tid];

        if (wind_aware && ins->wind.enabled) {
            double d1 = ins->dist[cur][tid];
            if (d1 > 1e-9) {
                double wx_m, wy_m;
                eval_wind_vec_v3(&ins->wind, 0.5 * (cx + tx), 0.5 * (cy + ty), t_cur + 0.5 * dt_go, &wx_m, &wy_m);
                st->cand_tw_go[c] = (wx_m * (tx - cx) / d1 + wy_m * (ty - cy) / d1) / va;
            } else {
                st->cand_tw_go[c] = 0.0;
            }
            double d2 = ins->dist[tid][depot_id];
            if (d2 > 1e-9) {
                double wx_r, wy_r;
                eval_wind_vec_v3(&ins->wind, 0.5 * (tx + sx), 0.5 * (ty + sy), t_af + 0.5 * dt_ret, &wx_r, &wy_r);
                st->cand_tw_ret[c] = (wx_r * (sx - tx) / d2 + wy_r * (sy - ty) / d2) / va;
            } else {
                st->cand_tw_ret[c] = 0.0;
            }
        } else {
            st->cand_tw_go[c] = 0.0;
            st->cand_tw_ret[c] = 0.0;
        }

        /* 2-Step & 3-Step (`L=4` LD Clique!) Lookahead over KNN_10(j) */
        double rem_bat_j = rem_bat - e_step;
        double rem_dur_j = rem_dur - (dt_go + ins->svc_time[tid]);
        double best_2det = det;
        double best_3det = det;
        double best_tw_ch = -1.0;
        uint8_t can_ch = 0;
        uint8_t can_p3 = 0;

        if (rem_bat_j > 0.202) {
            int kcnt = ins->knn_cnt[j];
            int feas_k_tk[KNN_K];
            double feas_k_dt[KNN_K];
            double feas_k_e[KNN_K];
            int n_fk = 0;

            for (int m = 0; m < kcnt; m++) {
                int k = ins->knn_j[j][m];
                if (!(st->unvis_bits[k >> 6] & (1ULL << (k & 63)))) continue;
                int tk = ins->target_ids[k];
                if (ins->dist[depot_id][tk] > rad) continue;
                double min_e2 = 0.20 + (ins->dist[tid][tk] + ins->dist[tk][depot_id]) / 1350.0 * 0.018;
                if (min_e2 > rem_bat_j) continue;

                double dt_jk = fast_leg_minutes_1pt_v3(ins, tid, tk, t_af);
                double t_afk = t_af + dt_jk + ins->svc_time[tk];
                double dt_kret = fast_leg_minutes_1pt_v3(ins, tk, depot_id, t_afk);
                double e2 = (dt_jk + dt_kret) * ins->p1_flight + ins->svc_energy[tk];
                if (e2 <= rem_bat_j && (dt_jk + ins->svc_time[tk] + dt_kret) <= rem_dur_j) {
                    double amort_det = 0.5 * (dt_go + dt_jk + dt_kret - st->dt_cur_ret);
                    if (!can_ch || amort_det < best_2det) best_2det = amort_det;
                    can_ch = 1;
                    feas_k_tk[n_fk] = tk;
                    feas_k_dt[n_fk] = dt_jk;
                    feas_k_e[n_fk] = dt_jk * ins->p1_flight + ins->svc_energy[tk];
                    n_fk++;

                    if (wind_aware && ins->wind.enabled) {
                        double djk = ins->dist[tid][tk];
                        if (djk > 1e-9) {
                            double wx_c, wy_c;
                            eval_wind_vec_v3(&ins->wind, 0.5 * (tx + ins->x[tk]), 0.5 * (ty + ins->y[tk]), t_af + 0.5 * dt_jk, &wx_c, &wy_c);
                            double twc = (wx_c * (ins->x[tk] - tx) + wy_c * (ins->y[tk] - ty)) / (djk * va);
                            if (twc > best_tw_ch) best_tw_ch = twc;
                        }
                    }
                }
            }

            /* Check 3-step `L=4` clique packability (`cur -> j -> k1 -> k2 -> depot`) when `rem_bat_j > 0.402`! */
            if (rem_bat_j > 0.402 && n_fk >= 2) {
                int lim_fk = n_fk < 5 ? n_fk : 5;
                for (int a = 0; a < lim_fk; a++) {
                    int tk1 = feas_k_tk[a];
                    double rem_b1 = rem_bat_j - feas_k_e[a];
                    if (rem_b1 <= 0.201) continue;
                    double t_af1 = t_af + feas_k_dt[a] + ins->svc_time[tk1];
                    for (int b = 0; b < lim_fk; b++) {
                        if (a == b) continue;
                        int tk2 = feas_k_tk[b];
                        double min_e3 = 0.20 + (ins->dist[tk1][tk2] + ins->dist[tk2][depot_id]) / 1350.0 * 0.018;
                        if (min_e3 > rem_b1) continue;
                        double dt_12 = fast_leg_minutes_1pt_v3(ins, tk1, tk2, t_af1);
                        double dt_2r = fast_leg_minutes_1pt_v3(ins, tk2, depot_id, t_af1 + dt_12 + ins->svc_time[tk2]);
                        double e3 = (dt_12 + dt_2r) * ins->p1_flight + ins->svc_energy[tk2];
                        if (e3 <= rem_b1 && (feas_k_dt[a] + ins->svc_time[tk1] + dt_12 + ins->svc_time[tk2] + dt_2r) <= rem_dur_j) {
                            double amort3 = (dt_go + feas_k_dt[a] + dt_12 + dt_2r - st->dt_cur_ret) / 3.0;
                            if (!can_p3 || amort3 < best_3det) best_3det = amort3;
                            can_p3 = 1;
                        }
                    }
                }
            }
        }
        st->cand_can_chain[c] = can_ch;
        st->cand_2step_det[c] = best_2det;
        st->cand_tw_chain[c] = can_ch ? (wind_aware ? best_tw_ch : 0.0) : 0.0;
        st->cand_can_pack3[c] = can_p3;
        st->cand_3step_det[c] = can_p3 ? best_3det : best_2det;
        if (wind_aware && can_ch && best_2det < 3.4 && vor_m >= -0.35) {
            has_owned_low_det = 1;
        }
        if (can_ch) st->n_chainable_cands++;
    }

    /* Premature-stop gate (`can_stop_early`):
     *   - Calm Air (`!wind_aware`): v_g = 15 m/s time-invariant -> protect ALL packable slots up to target_L (4 LD / 3 SD)!
     *   - Dynamic Wind (`wind_aware`): allow early depot return after L>=3 (or whenever min_detour >= 3.5 headwind!)
     *     so stop_mlp can immediately escape headwinds and wait for the next tailwind wave! */
    if (st->cur_trip_len == 0) {
        st->can_stop_early = 0;
    } else if (!wind_aware) {
        st->can_stop_early = (st->cur_trip_len < target_L && has_owned_low_det) ? 0 : 1;
    } else {
        int exists_short_chain = (st->n_chainable_cands > 0 && st->min_detour < 3.5) ? 1 : 0;
        st->can_stop_early = (st->cur_trip_len <= 2 && exists_short_chain) ? 0 : 1;
    }
}

static void record_finished_trip_v3(CRolloutStateV3 *st, int d_idx) {
    if (st->cur_trip_len <= 0) return;
    int nt = st->n_trips[d_idx];
    int base = st->trip_starts[d_idx][nt];
    for (int i = 0; i < st->cur_trip_len; i++) {
        st->flat_nodes[d_idx][base + i] = st->cur_trip[i];
    }
    st->trip_starts[d_idx][nt + 1] = base + st->cur_trip_len;
    st->n_trips[d_idx] = nt + 1;
    st->cur_trip_len = 0;
}

static void finalize_rollout_cost_v3(const EnvInstanceV3 *ins, const CConfigCacheV3 *cfg, CRolloutStateV3 *st) {
    double op_time = 0.0;
    for (int d = 0; d < cfg->n_drones; d++) {
        int si = cfg->dr_si[d];
        int di = cfg->dr_di[d];
        int kind = cfg->station_types[si];
        double dt = 0.0, df = 0.0;
        if (!eval_drone_schedule_from_t_v3(ins, ins->station_ids[si], kind, di,
                                           st->init_clock[d],
                                           st->trip_starts[d], st->flat_nodes[d], st->n_trips[d],
                                           &dt, &df)) {
            st->feasible = 0;
            st->total_cost = 1e18;
            return;
        }
        op_time += dt;
    }
    st->feasible = 1;
    st->total_cost = cfg->fixed_cost + ins->time_cost * op_time;
}

static void auto_advance_state_v3(const EnvInstanceV3 *ins, const CConfigCacheV3 *cfg,
                                  CRolloutStateV3 *st, int wind_aware) {
    int guard = 0;
    while (!st->done) {
        if (++guard > ins->n_targets * 8 + 64) {
            st->done = 1;
            st->feasible = 0;
            st->total_cost = 1e18;
            st->cand_cnt = 0;
            return;
        }
        if (st->rem_unvisited <= 0) {
            if (st->active_dr >= 0 && st->cur_trip_len > 0) {
                int si = cfg->dr_si[st->active_dr];
                double dt_ret = leg_flight_minutes_v3(ins, st->cur_node, ins->station_ids[si], st->t_cur);
                st->dr_clock[st->active_dr] = st->t_cur + dt_ret;
                record_finished_trip_v3(st, st->active_dr);
            }
            st->done = 1;
            st->cand_cnt = 0;
            finalize_rollout_cost_v3(ins, cfg, st);
            return;
        }

        if (st->active_dr < 0) {
            int nd = select_next_drone_v3(ins, cfg, st, wind_aware);
            if (nd < 0) {
                st->done = 1;
                st->feasible = 0;
                st->total_cost = 1e18;
                st->cand_cnt = 0;
                return;
            }
            st->active_dr = nd;
            int si = cfg->dr_si[nd];
            st->cur_node = ins->station_ids[si];
            st->cur_gidx = ins->n_targets + si;
            st->t_cur = st->dr_clock[nd];
            st->rem_bat = cfg->dr_plan_cap[nd];
            st->rem_dur = cfg->dr_max_dur[nd] - st->t_cur;
            st->cur_trip_len = 0;
        }

        compute_candidates_for_state_v3(ins, cfg, st, wind_aware);
        if (st->cand_cnt > 0) {
            return;
        }

        int d = st->active_dr;
        if (st->cur_trip_len > 0) {
            st->dr_clock[d] = st->t_cur + st->dt_cur_ret;
            record_finished_trip_v3(st, d);
            st->active_dr = -1;
        } else {
            st->dr_exhausted[d] = 1;
            st->active_dr = -1;
        }
    }
}

void build_static_graph_features_v3(
    const EnvInstanceV3 *ins,
    const int *station_types,
    int wind_aware,
    double bat_res_ld,
    double bat_res_sd,
    CBatchEnvV3 *batch_env,
    float *out_x_t,
    float *out_x_s,
    float *out_pair_b
) {
    int N = ins->n_targets, S = ins->n_stations, M = N + S;
    batch_env->wind_aware = wind_aware;
    double r_ld = (bat_res_ld > 0.85 && bat_res_ld <= 1.0) ? bat_res_ld : 1.0;
    double r_sd = (bat_res_sd > 0.85 && bat_res_sd <= 1.0) ? bat_res_sd : 1.0;
    batch_env->bat_res_ld = r_ld;
    batch_env->bat_res_sd = r_sd;

    CConfigCacheV3 *cfg = &batch_env->cfg;
    memset(cfg, 0, sizeof(CConfigCacheV3));

    double cx_mean = 0.0, cy_mean = 0.0;
    int open_cnt = 0;
    for (int s = 0; s < S; s++) {
        int k = station_types[s];
        cfg->station_types[s] = k;
        if (k == 1) cfg->fixed_cost += 27.8;
        else if (k == 2) cfg->fixed_cost += 43.4;
        if (k > 0) {
            cx_mean += ins->x[ins->station_ids[s]];
            cy_mean += ins->y[ins->station_ids[s]];
            open_cnt++;
            if (k == 2) {
                int d0 = cfg->n_drones++;
                cfg->dr_si[d0] = s; cfg->dr_di[d0] = 0; cfg->dr_is_ld[d0] = 1;
                cfg->dr_cap[d0] = ins->large_bat; cfg->dr_plan_cap[d0] = ins->large_bat * r_ld;
                cfg->dr_max_dur[d0] = ins->large_dur; cfg->dr_rad[d0] = ins->large_rad;
            }
            int d1 = cfg->n_drones++;
            cfg->dr_si[d1] = s; cfg->dr_di[d1] = 1; cfg->dr_is_ld[d1] = 0;
            cfg->dr_cap[d1] = ins->small_bat; cfg->dr_plan_cap[d1] = ins->small_bat * r_sd;
            cfg->dr_max_dur[d1] = (k == 2) ? ins->large_dur : ins->small_dur;
            cfg->dr_rad[d1] = (k == 2) ? ins->large_rad : ins->small_rad;
        }
    }
    if (open_cnt > 0) { cx_mean /= open_cnt; cy_mean /= open_cnt; }

    for (int s = 0; s < S; s++) {
        int k = station_types[s];
        if (!k) continue;
        double rad = (k == 2) ? ins->large_rad : ins->small_rad;
        int sid = ins->station_ids[s];
        for (int j = 0; j < N; j++) {
            if (ins->dist[sid][ins->target_ids[j]] <= rad) {
                cfg->st_cov_j[s][cfg->st_cov_cnt[s]++] = j;
                cfg->st_cov_bits[s][j >> 6] |= (1ULL << (j & 63));
                cfg->cov_deg[j]++;
            }
        }
    }

    /* Precompute angular extremum per (s, j) */
    for (int s = 0; s < S; s++) {
        if (!station_types[s]) continue;
        int sid = ins->station_ids[s];
        double sx = ins->x[sid], sy = ins->y[sid];
        for (int m = 0; m < cfg->st_cov_cnt[s]; m++) {
            int j = cfg->st_cov_j[s][m];
            int tid = ins->target_ids[j];
            double rx = ins->x[tid] - sx, ry = ins->y[tid] - sy;
            int n_left = 0, n_right = 0;
            for (int u = 0; u < ins->knn_cnt[j]; u++) {
                int nb = ins->knn_j[j][u];
                if (!(cfg->st_cov_bits[s][nb >> 6] & (1ULL << (nb & 63)))) continue;
                int tnb = ins->target_ids[nb];
                if (ins->dist[tid][tnb] > 2600.0) continue;
                double cross = rx * (ins->y[tnb] - sy) - ry * (ins->x[tnb] - sx);
                if (cross > 0.0) n_left++;
                else n_right++;
            }
            cfg->ang_extremum[s][j] = fabs((double)(n_left - n_right)) / (double)(n_left + n_right + 1);
        }
    }

    double va = ins->speed_m_per_min / 60.0;
    for (int j = 0; j < N; j++) {
        int tid = ins->target_ids[j];
        double tx = ins->x[tid], ty = ins->y[tid];
        double d1 = 1e9, d2 = 1e9, ang1 = 0.0, ld_cov = 0.0;
        int best_s = 0;
        for (int s = 0; s < S; s++) {
            int k = station_types[s];
            if (!k) continue;
            double rad = (k == 2) ? ins->large_rad : ins->small_rad;
            int sid = ins->station_ids[s];
            double d = ins->dist[sid][tid];
            if (d <= rad) {
                if (k == 2) ld_cov = 1.0;
                if (d < d1) {
                    d2 = d1; d1 = d; best_s = s;
                    ang1 = atan2(ty - ins->y[sid], tx - ins->x[sid]);
                } else if (d < d2) {
                    d2 = d;
                }
            }
        }
        double margin = (d2 < 1e8) ? ((d2 - d1) / 5000.0) : 1.0;
        cfg->second_st_margin[j] = margin;

        int st_near_id = ins->station_ids[best_s];
        for (int ep = 0; ep < 5; ep++) {
            double t0 = 35.0 * ep;
            if (wind_aware && ins->wind.enabled) {
                double dg = leg_flight_minutes_v3(ins, st_near_id, tid, t0);
                double dr = leg_flight_minutes_v3(ins, tid, st_near_id, t0 + dg + ins->svc_time[tid]);
                cfg->rt_epoch[j][ep] = dg + dr;
            } else {
                cfg->rt_epoch[j][ep] = 2.0 * d1 / 900.0;
            }
        }
        double vort0 = (wind_aware && ins->wind.enabled) ? eval_local_vorticity_v3(&ins->wind, tx, ty, 20.0, va) : 0.0;
        double om_scaled = (wind_aware && ins->wind.enabled) ? (ins->wind.omega_rot * 40.0) : 0.0;

        float *ft = out_x_t + j * NODE_FEAT_T_DIM;
        ft[0] = (float)((tx - cx_mean) / 5000.0);
        ft[1] = (float)((ty - cy_mean) / 5000.0);
        ft[2] = (float)(d1 / 5000.0);
        ft[3] = (float)cos(ang1);
        ft[4] = (float)sin(ang1);
        ft[5] = (float)((cfg->cov_deg[j] < 4 ? cfg->cov_deg[j] : 4) / 4.0);
        ft[6] = (float)ld_cov;
        ft[7] = (float)(ins->nn3_avg_dist[j] / 2000.0);
        ft[8] = (float)margin;
        ft[9] = (float)(cfg->rt_epoch[j][0] / 12.0);
        ft[10] = (float)((cfg->rt_epoch[j][1] - cfg->rt_epoch[j][0]) / 4.0);
        ft[11] = (float)((cfg->rt_epoch[j][2] - cfg->rt_epoch[j][0]) / 4.0);
        ft[12] = (float)vort0;
        ft[13] = (float)om_scaled;
    }

    for (int s = 0; s < S; s++) {
        int sid = ins->station_ids[s];
        int k = station_types[s];
        int uniq_cnt = 0;
        double sum_d = 0.0, sum_rt = 0.0;
        for (int m = 0; m < cfg->st_cov_cnt[s]; m++) {
            int j = cfg->st_cov_j[s][m];
            if (cfg->cov_deg[j] == 1) uniq_cnt++;
            sum_d += ins->dist[sid][ins->target_ids[j]];
            sum_rt += cfg->rt_epoch[j][0];
        }
        int cnt = cfg->st_cov_cnt[s];
        float *fs = out_x_s + s * NODE_FEAT_S_DIM;
        fs[0] = (float)((ins->x[sid] - cx_mean) / 5000.0);
        fs[1] = (float)((ins->y[sid] - cy_mean) / 5000.0);
        fs[2] = (k == 1) ? 1.0f : 0.0f;
        fs[3] = (k == 2) ? 1.0f : 0.0f;
        fs[4] = (float)(cnt / 25.0);
        fs[5] = (float)(uniq_cnt / 15.0);
        fs[6] = cnt > 0 ? (float)((sum_d / cnt) / 5000.0) : 0.0f;
        fs[7] = cnt > 0 ? (float)((sum_rt / cnt) / 12.0) : 0.0f;
    }

    int all_ids[MAX_NODES + MAX_STATIONS];
    for (int j = 0; j < N; j++) all_ids[j] = ins->target_ids[j];
    for (int s = 0; s < S; s++) all_ids[N + s] = ins->station_ids[s];

    for (int u = 0; u < M; u++) {
        int id_u = all_ids[u];
        double scale_u = (u < N) ? (ins->nn3_avg_dist[u] + 250.0) : 2000.0;
        for (int v = 0; v < M; v++) {
            int id_v = all_ids[v];
            double d = ins->dist[id_u][id_v];
            int co_cov = 0;
            if (u < N && v < N) {
                for (int s = 0; s < S; s++) {
                    if (station_types[s] > 0
                        && (cfg->st_cov_bits[s][u >> 6] & (1ULL << (u & 63)))
                        && (cfg->st_cov_bits[s][v >> 6] & (1ULL << (v & 63)))) {
                        co_cov = 1;
                        break;
                    }
                }
            } else if (u >= N && v < N) {
                int s = u - N;
                co_cov = (station_types[s] > 0 && (cfg->st_cov_bits[s][v >> 6] & (1ULL << (v & 63)))) ? 1 : 0;
            } else if (u < N && v >= N) {
                int s = v - N;
                co_cov = (station_types[s] > 0 && (cfg->st_cov_bits[s][u >> 6] & (1ULL << (u & 63)))) ? 1 : 0;
            }
            double dt0_uv = d / 900.0;
            double asym0 = 0.0, dt_shift = 0.0;
            if (wind_aware && ins->wind.enabled && u != v && d <= 8500.0) {
                double mx = 0.5 * (ins->x[id_u] + ins->x[id_v]);
                double my = 0.5 * (ins->y[id_u] + ins->y[id_v]);
                double ux = (ins->x[id_v] - ins->x[id_u]) / d;
                double uy = (ins->y[id_v] - ins->y[id_u]) / d;
                double wx0, wy0, wx60, wy60;
                eval_wind_vec_v3(&ins->wind, mx, my, 15.0, &wx0, &wy0);
                eval_wind_vec_v3(&ins->wind, mx, my, 65.0, &wx60, &wy60);
                double wp0 = wx0 * ux + wy0 * uy;
                double wp60 = wx60 * ux + wy60 * uy;
                double d_disc0 = va * va - ((wx0 * wx0 + wy0 * wy0) - wp0 * wp0);
                double d_disc60 = va * va - ((wx60 * wx60 + wy60 * wy60) - wp60 * wp60);
                double vg_uv = wp0 + sqrt(d_disc0 > 1.0 ? d_disc0 : 1.0);
                double vg_vu = -wp0 + sqrt(d_disc0 > 1.0 ? d_disc0 : 1.0);
                double vg_uv60 = wp60 + sqrt(d_disc60 > 1.0 ? d_disc60 : 1.0);
                dt0_uv = d / (60.0 * vg_uv);
                asym0 = (d / (60.0 * vg_vu)) - dt0_uv;
                dt_shift = (d / (60.0 * vg_uv60)) - dt0_uv;
            }
            float *pb = out_pair_b + (u * M + v) * PAIR_BIAS_DIM;
            pb[0] = (float)(d / 5000.0);
            pb[1] = (float)(-log(1.0 + d / scale_u));
            pb[2] = (float)co_cov;
            pb[3] = (float)(dt0_uv / 10.0);
            pb[4] = (float)(asym0 / 4.0);
            pb[5] = (float)(dt_shift / 4.0);
        }
    }
}

int batch_init_rollouts_v3(
    const EnvInstanceV3 *ins,
    CBatchEnvV3 *batch,
    int B,
    const uint8_t *init_unvis_mask,
    const double *init_clocks,
    const int32_t *st_perms
) {
    if (B > MAX_BATCH) B = MAX_BATCH;
    batch->B = B;
    int N = ins->n_targets, S = ins->n_stations;
    const CConfigCacheV3 *cfg = &batch->cfg;

    #ifdef _OPENMP
    #pragma omp parallel for schedule(dynamic, 2) if(B >= 8)
    #endif
    for (int b = 0; b < B; b++) {
        CRolloutStateV3 *st = &batch->s[b];
        memset(st, 0, sizeof(CRolloutStateV3));
        st->active_dr = -1;
        st->rollout_mode = (uint8_t)(b & 7);
        for (int j = 0; j < N; j++) {
            int need = (init_unvis_mask == NULL) ? 1 : (init_unvis_mask[j] != 0);
            if (need) {
                st->unvis_bits[j >> 6] |= (1ULL << (j & 63));
                st->rem_unvisited++;
            }
        }
        if (init_clocks != NULL) {
            for (int d = 0; d < cfg->n_drones; d++) {
                st->init_clock[d] = init_clocks[d];
                st->dr_clock[d] = init_clocks[d];
            }
        }
        for (int s = 0; s < S; s++) {
            st->st_tie_rank[s] = st_perms ? (uint8_t)st_perms[b * S + s] : (uint8_t)((s + b) % (S > 0 ? S : 1));
        }
        auto_advance_state_v3(ins, cfg, st, batch->wind_aware);
    }

    int active = 0;
    for (int b = 0; b < B; b++) if (!batch->s[b].done) active++;
    return active;
}

int batch_featurize_step_v3(
    const EnvInstanceV3 *ins,
    CBatchEnvV3 *batch,
    int64_t *out_cand_idx,
    uint8_t *out_action_mask,
    int64_t *out_cur_gidx,
    int64_t *out_dep_si,
    float *out_ctx_scal,
    float *out_edge_f,
    float *out_stop_f
) {
    int B = batch->B, N = ins->n_targets;
    const CConfigCacheV3 *cfg = &batch->cfg;
    int wind_aware = batch->wind_aware;
    double va = ins->speed_m_per_min / 60.0;

    int k_max = 1;
    for (int b = 0; b < B; b++) {
        if (!batch->s[b].done && batch->s[b].cand_cnt > k_max) {
            k_max = batch->s[b].cand_cnt;
        }
    }

    #ifdef _OPENMP
    #pragma omp parallel for schedule(dynamic, 2) if(B >= 8)
    #endif
    for (int b = 0; b < B; b++) {
        const CRolloutStateV3 *st = &batch->s[b];
        uint8_t *amask = out_action_mask + b * (1 + MAX_CANDS);
        int64_t *cidx = out_cand_idx + b * MAX_CANDS;
        float *cscal = out_ctx_scal + b * CTX_SCAL_DIM;
        float *ef = out_edge_f + b * MAX_CANDS * EDGE_FEAT_DIM_V3;
        float *sf = out_stop_f + b * STOP_FEAT_DIM;

        memset(amask, 0, 1 + MAX_CANDS);
        if (st->done || st->active_dr < 0) {
            amask[0] = 1;
            out_cur_gidx[b] = N;
            out_dep_si[b] = 0;
            memset(cidx, 0, sizeof(int64_t) * k_max);
            memset(cscal, 0, sizeof(float) * CTX_SCAL_DIM);
            memset(ef, 0, sizeof(float) * k_max * EDGE_FEAT_DIM_V3);
            memset(sf, 0, sizeof(float) * STOP_FEAT_DIM);
            continue;
        }

        int d_idx = st->active_dr;
        int si = cfg->dr_si[d_idx];
        int depot_id = ins->station_ids[si];
        int cur = st->cur_node;
        double cx = ins->x[cur], cy = ins->y[cur];
        double sx = ins->x[depot_id], sy = ins->y[depot_id];
        double cur_ang = (cur == depot_id) ? 0.0 : atan2(cy - sy, cx - sx);

        out_cur_gidx[b] = st->cur_gidx;
        out_dep_si[b] = si;
        amask[0] = (uint8_t)st->can_stop_early;

        int st_unvis = 0;
        for (int w = 0; w < (N + 63) / 64; w++) {
            st_unvis += __builtin_popcountll(st->unvis_bits[w] & cfg->st_cov_bits[si][w]);
        }

        double wx0 = 0.0, wy0 = 0.0, wx30 = 0.0, wy30 = 0.0, wx60 = 0.0, wy60 = 0.0;
        if (wind_aware && ins->wind.enabled) {
            eval_wind_vec_v3(&ins->wind, cx, cy, st->t_cur, &wx0, &wy0);
            eval_wind_vec_v3(&ins->wind, sx, sy, st->t_cur + 30.0, &wx30, &wy30);
            eval_wind_vec_v3(&ins->wind, sx, sy, st->t_cur + 60.0, &wx60, &wy60);
        }
        cscal[0] = (float)st->rem_bat;
        cscal[1] = (float)(st->rem_dur / 600.0);
        cscal[2] = (float)cfg->dr_is_ld[d_idx];
        cscal[3] = (float)(st->cur_trip_len / 4.0);
        cscal[4] = (float)(st->rem_unvisited / (double)(N > 0 ? N : 1));
        cscal[5] = (float)(st_unvis / 20.0);
        cscal[6] = (float)(wx0 / va);
        cscal[7] = (float)(wy0 / va);
        cscal[8] = (float)(wx30 / va);
        cscal[9] = (float)(wy30 / va);
        cscal[10] = (float)(wx60 / va);
        cscal[11] = (float)(wy60 / va);

        double tw_cur_ret = 0.0;
        if (wind_aware && ins->wind.enabled && cur != depot_id) {
            double dcr = ins->dist[cur][depot_id];
            if (dcr > 1e-9) {
                double wxr, wyr;
                eval_wind_vec_v3(&ins->wind, 0.5 * (cx + sx), 0.5 * (cy + sy), st->t_cur + 0.5 * st->dt_cur_ret, &wxr, &wyr);
                tw_cur_ret = (wxr * (sx - cx) + wyr * (sy - cy)) / (dcr * va);
            }
        }
        sf[0] = (float)(st->dt_cur_ret / 10.0);
        sf[1] = (float)(st->min_detour / 10.0);
        sf[2] = (float)st->rem_bat;
        sf[3] = (float)(st->cur_trip_len / 4.0);
        sf[4] = (float)tw_cur_ret;
        sf[5] = (float)cfg->dr_is_ld[d_idx];
        sf[6] = (float)(st->n_chainable_cands / 8.0);

        double om_rot = (wind_aware && ins->wind.enabled) ? (ins->wind.omega_rot * 40.0) : 0.0;
        int first_tid = (st->cur_trip_len >= 1) ? st->cur_trip[0] : depot_id;
        double f_tx = ins->x[first_tid], f_ty = ins->y[first_tid];

        for (int c = 0; c < k_max; c++) {
            float *e = ef + c * EDGE_FEAT_DIM_V3;
            if (c >= st->cand_cnt) {
                cidx[c] = 0;
                memset(e, 0, sizeof(float) * EDGE_FEAT_DIM_V3);
                continue;
            }
            int j = st->cand_j[c];
            int tid = ins->target_ids[j];
            cidx[c] = j;
            amask[1 + c] = 1;

            double tx = ins->x[tid], ty = ins->y[tid];
            double ang_j = atan2(ty - sy, tx - sx);
            double sin_d = 0.0, cos_d = 1.0;

            /* Nearest still-unvisited neighbor & KNN-3 unvisited centroid for step-0 chiral entry! */
            double nn_d = 1.8;
            double nb_cx = 0.0, nb_cy = 0.0;
            int nb_cnt = 0;
            for (int m = 0; m < ins->knn_cnt[j]; m++) {
                int nb = ins->knn_j[j][m];
                if ((st->unvis_bits[nb >> 6] & (1ULL << (nb & 63)))
                    && (cfg->st_cov_bits[si][nb >> 6] & (1ULL << (nb & 63)))) {
                    int tnb = ins->target_ids[nb];
                    if (nb_cnt == 0) nn_d = ins->dist[tid][tnb] / 2000.0;
                    if (nb_cnt < 3) {
                        nb_cx += ins->x[tnb];
                        nb_cy += ins->y[tnb];
                        nb_cnt++;
                    } else {
                        break;
                    }
                }
            }

            if (cur != depot_id) {
                double d_ang = ang_j - cur_ang;
                sin_d = sin(d_ang);
                cos_d = cos(d_ang);
            } else if (!wind_aware && nb_cnt > 0) {
                /* Fix Bug K4 (Calm): Step-0 pseudoscalar chiral entry cross-product (transforms by det(R_g) under D4!) */
                nb_cx /= nb_cnt; nb_cy /= nb_cnt;
                double rx = tx - sx, ry = ty - sy;
                double qx = nb_cx - tx, qy = nb_cy - ty;
                double rn = sqrt(rx * rx + ry * ry) + 1e-6;
                double qn = sqrt(qx * qx + qy * qy) + 1e-6;
                sin_d = (rx * qy - ry * qx) / (rn * qn);
                cos_d = (rx * qx + ry * qy) / (rn * qn);
            }

            double rem_after = st->rem_bat - st->cand_e_step[c] - st->cand_dt_ret[c] * ins->p1_flight;

            double slope_rt = 0.0, chiral_match = 0.0;
            if (wind_aware && ins->wind.enabled) {
                double dg_now = fast_leg_minutes_1pt_v3(ins, depot_id, tid, st->t_cur);
                double dr_now = fast_leg_minutes_1pt_v3(ins, tid, depot_id, st->t_cur + dg_now + 10.0);
                double dg_fut = fast_leg_minutes_1pt_v3(ins, depot_id, tid, st->t_cur + 38.0);
                double dr_fut = fast_leg_minutes_1pt_v3(ins, tid, depot_id, st->t_cur + 38.0 + dg_fut + 10.0);
                slope_rt = ((dg_fut + dr_fut) - (dg_now + dr_now)) / 4.0;
                double vort_j = eval_local_vorticity_v3(&ins->wind, tx, ty, st->t_cur, va);
                /* Product of two D4 pseudoscalars -> strictly D4-invariant scalar! */
                chiral_match = sin_d * (vort_j + 1.5 * om_rot);
            }

            int chord_cross = 0;
            if (st->cur_trip_len >= 2 && cur != first_tid) {
                chord_cross = segments_properly_intersect(sx, sy, f_tx, f_ty, cx, cy, tx, ty);
            }

            e[0] = (float)(st->cand_dt_go[c] / 10.0);
            e[1] = (float)(st->cand_dt_ret[c] / 10.0);
            e[2] = (float)(st->cand_detour[c] / 10.0);
            e[3] = (float)((st->cand_detour[c] - st->min_detour) / 5.0);
            e[4] = (float)rem_after;
            e[5] = (float)(rem_after / cfg->dr_plan_cap[d_idx]);
            e[6] = (float)(ins->dist[depot_id][tid] / 5000.0);
            e[7] = (float)cos_d;
            e[8] = (float)sin_d; /* ONLY pseudoscalar channel in edge_f (flipped by det(R_g) under D4)! */
            e[9] = (float)((cfg->cov_deg[j] < 3 ? cfg->cov_deg[j] : 3) / 3.0);
            /* In Calm Air use signed Voronoi margin; in Dynamic Wind use non-negative overlap margin so upwind stations
             * are never penalized for surfing tailwind corridors into overlap zones! */
            e[10] = wind_aware ? (float)cfg->second_st_margin[j] : (float)st->cand_vor_margin[c];
            e[11] = (float)(nn_d < 2.5 ? nn_d : 2.5);
            e[12] = (float)st->cand_can_chain[c];
            e[13] = (float)(st->cand_2step_det[c] / 10.0);
            e[14] = (float)st->cand_tw_go[c];
            e[15] = (float)st->cand_tw_chain[c];
            e[16] = (float)slope_rt;
            e[17] = (float)chiral_match;
            e[18] = (float)st->cand_can_pack3[c];
            e[19] = (float)(st->cand_3step_det[c] / 10.0);
            e[20] = (float)cfg->ang_extremum[si][j];
            e[21] = (float)chord_cross;
        }
    }
    return k_max;
}

int batch_apply_actions_v3(
    const EnvInstanceV3 *ins,
    CBatchEnvV3 *batch,
    const int32_t *actions,
    int64_t *out_visited_j,
    uint8_t *out_was_active
) {
    int B = batch->B;
    const CConfigCacheV3 *cfg = &batch->cfg;
    int still_active = 0;

    #ifdef _OPENMP
    #pragma omp parallel for schedule(dynamic, 2) reduction(+:still_active) if(B >= 8)
    #endif
    for (int b = 0; b < B; b++) {
        CRolloutStateV3 *st = &batch->s[b];
        if (st->done || st->active_dr < 0) {
            out_was_active[b] = 0;
            out_visited_j[b] = -1;
            continue;
        }
        out_was_active[b] = 1;
        int act = actions[b];
        int d_idx = st->active_dr;

        if (act <= 0 || act > st->cand_cnt) {
            out_visited_j[b] = -1;
            st->dr_clock[d_idx] = st->t_cur + st->dt_cur_ret;
            record_finished_trip_v3(st, d_idx);
            st->active_dr = -1;
        } else {
            int c = act - 1;
            int j = st->cand_j[c];
            int tid = ins->target_ids[j];
            out_visited_j[b] = j;
            st->unvis_bits[j >> 6] &= ~(1ULL << (j & 63));
            st->rem_unvisited--;
            st->cur_trip[st->cur_trip_len++] = tid;
            st->t_cur += st->cand_dt_go[c] + ins->svc_time[tid];
            st->rem_bat -= st->cand_e_step[c];
            st->rem_dur = cfg->dr_max_dur[d_idx] - st->t_cur;
            st->cur_node = tid;
            st->cur_gidx = j;
        }

        auto_advance_state_v3(ins, cfg, st, batch->wind_aware);
        if (!st->done) still_active++;
    }
    return still_active;
}

void batch_get_results_v3(const CBatchEnvV3 *batch, uint8_t *out_feas, double *out_costs) {
    for (int b = 0; b < batch->B; b++) {
        out_feas[b] = (uint8_t)batch->s[b].feasible;
        out_costs[b] = batch->s[b].total_cost;
    }
}

int batch_export_single_rollout_v3(
    const CBatchEnvV3 *batch,
    int b,
    int *out_dr_si,
    int *out_dr_di,
    int *out_ntrips,
    int *out_starts,
    int *out_flat
) {
    if (b < 0 || b >= batch->B) return 0;
    const CConfigCacheV3 *cfg = &batch->cfg;
    const CRolloutStateV3 *st = &batch->s[b];
    for (int d = 0; d < cfg->n_drones; d++) {
        out_dr_si[d] = cfg->dr_si[d];
        out_dr_di[d] = cfg->dr_di[d];
        out_ntrips[d] = st->n_trips[d];
        memcpy(out_starts + d * 65, st->trip_starts[d], sizeof(int) * (st->n_trips[d] + 1));
        int tot = st->trip_starts[d][st->n_trips[d]];
        if (tot > 0) memcpy(out_flat + d * MAX_NODES, st->flat_nodes[d], sizeof(int) * tot);
    }
    return cfg->n_drones;
}

void batch_clone_slot_v3(CBatchEnvV3 *batch, int src_b, int dst_b) {
    if (src_b == dst_b || src_b < 0 || dst_b < 0 || src_b >= MAX_BATCH || dst_b >= MAX_BATCH) return;
    batch->s[dst_b] = batch->s[src_b];
}

void batch_set_size_v3(CBatchEnvV3 *batch, int B) {
    if (B >= 1 && B <= MAX_BATCH) batch->B = B;
}

/* =========================================================================
 * 3. Exact Single-Drone & 2-Drone DABS Wind-Phase Bitmask DP Schedulers
 * ========================================================================= */
#define MAX_DP_TRIPS 12
#define MAX_PERMS_PER_TRIP 24
#define DP_TAB_STEP 20.0
#define DP_TAB_PTS 32

static const int P2_TAB[2][2] = {{0, 1}, {1, 0}};
static const int P3_TAB[6][3] = {
    {0, 1, 2}, {0, 2, 1}, {1, 0, 2}, {1, 2, 0}, {2, 0, 1}, {2, 1, 0}
};
static const int P4_TAB[24][4] = {
    {0,1,2,3},{0,1,3,2},{0,2,1,3},{0,2,3,1},{0,3,1,2},{0,3,2,1},
    {1,0,2,3},{1,0,3,2},{1,2,0,3},{1,2,3,0},{1,3,0,2},{1,3,2,0},
    {2,0,1,3},{2,0,3,1},{2,1,0,3},{2,1,3,0},{2,3,0,1},{2,3,1,0},
    {3,0,1,2},{3,0,2,1},{3,1,0,2},{3,1,2,0},{3,2,0,1},{3,2,1,0}
};

typedef struct {
    int n_perms;
    int L;
    int perms[MAX_PERMS_PER_TRIP][16];
    double min_opt_energy;
} TripPermBank;

static void build_trip_perm_bank(const EnvInstanceV3 *ins, int depot_id, const int *nodes, int L,
                                 double max_cap_consider, TripPermBank *bank) {
    bank->L = L;
    bank->n_perms = 0;
    bank->min_opt_energy = 1e18;
    if (L <= 0) return;

    double svc_e = 0.0;
    for (int i = 0; i < L; i++) svc_e += ins->svc_energy[nodes[i]];
    double max_vg_m_per_min = ins->wind.enabled ? (60.0 * (15.0 + ins->wind.w_cap)) : ins->speed_m_per_min;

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
        int cands[2][16];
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
                memcpy(bank->perms[bank->n_perms], cands[c], sizeof(int) * L);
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
            int idx = (L == 2) ? P2_TAB[p][i] : ((L == 3) ? P3_TAB[p][i] : P4_TAB[p][i]);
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

static inline int eval_best_perm_from_bank(const EnvInstanceV3 *ins, int depot_id,
                                           const TripPermBank *bank, double t_start, double cap,
                                           double *best_t_end, int *best_p_idx) {
    if (bank->min_opt_energy > cap + 1e-12 || bank->n_perms == 0) return 0;
    double b_end = 1e18;
    int b_p = -1;
    int L = bank->L;
    for (int p = 0; p < bank->n_perms; p++) {
        double te, eng, fm;
        if (eval_single_trip_v3(ins, depot_id, bank->perms[p], L, t_start, cap, &te, &eng, &fm)) {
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

static inline double lerp_dp_tab(const double *row, int max_g, double t) {
    if (t <= 0.0) return row[0];
    double gf = t / DP_TAB_STEP;
    int g0 = (int)gf;
    if (g0 >= max_g) return row[max_g];
    double d0 = row[g0], d1 = row[g0 + 1];
    if (d0 >= 1e17 || d1 >= 1e17) return (d0 > d1) ? d0 : d1;
    return d0 + (gf - (double)g0) * (d1 - d0);
}

static int eval_exact_seq_from_banks(
    const EnvInstanceV3 *ins, int depot_id, double cap, double max_dur,
    const TripPermBank *banks, const int *seq_k, int m,
    int out_tr[MAX_DP_TRIPS][16], int out_ln[MAX_DP_TRIPS], double *t_out
) {
    double t_cur = 0.0;
    for (int s = 0; s < m; s++) {
        int k = seq_k[s];
        double te; int bp;
        if (!eval_best_perm_from_bank(ins, depot_id, &banks[k], t_cur, cap, &te, &bp)) return 0;
        if (te > max_dur) return 0;
        out_ln[s] = banks[k].L;
        memcpy(out_tr[s], banks[k].perms[bp], sizeof(int) * banks[k].L);
        t_cur = te;
    }
    *t_out = t_cur;
    return 1;
}

int dp_schedule_trips_wind(
    const EnvInstanceV3 *ins,
    int station_idx,
    int kind,
    int di,
    int m,
    int tr_io[64][16],
    int len_io[64],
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

    TripPermBank banks[MAX_DP_TRIPS];
    if (m > MAX_DP_TRIPS) {
        double t_cur = 0.0;
        for (int k = 0; k < m; k++) {
            TripPermBank bk;
            build_trip_perm_bank(ins, depot_id, tr_io[k], len_io[k], cap, &bk);
            double te; int bp;
            if (!eval_best_perm_from_bank(ins, depot_id, &bk, t_cur, cap, &te, &bp)) return 0;
            memcpy(tr_io[k], bk.perms[bp], sizeof(int) * len_io[k]);
            t_cur = te;
            if (t_cur > max_dur) return 0;
        }
        *best_time_out = t_cur;
        return 1;
    }

    for (int k = 0; k < m; k++) {
        build_trip_perm_bank(ins, depot_id, tr_io[k], len_io[k], cap, &banks[k]);
        if (banks[k].n_perms == 0) return 0;
    }

    int id_seq[MAX_DP_TRIPS];
    for (int k = 0; k < m; k++) id_seq[k] = k;
    int best_tr[MAX_DP_TRIPS][16], best_ln[MAX_DP_TRIPS];
    double best_exact_t = 1e18;
    int has_best = eval_exact_seq_from_banks(ins, depot_id, cap, max_dur, banks, id_seq, m, best_tr, best_ln, &best_exact_t);

    int n_states = 1 << m;
    double dp[1 << MAX_DP_TRIPS];
    int16_t prev_k[1 << MAX_DP_TRIPS];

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
                if (eval_best_perm_from_bank(ins, depot_id, &banks[k], t_cur, cap, &te, &bp)) {
                    int nxt = mask | (1 << k);
                    if (te <= max_dur && te < dp[nxt] - 1e-12) {
                        dp[nxt] = te;
                        prev_k[nxt] = (int16_t)k;
                    }
                }
            }
        }
    } else {
        int max_g = (int)(max_dur / DP_TAB_STEP) + 1;
        if (max_g >= DP_TAB_PTS) max_g = DP_TAB_PTS - 1;
        double dur_tab[MAX_DP_TRIPS][DP_TAB_PTS];
        for (int k = 0; k < m; k++) {
            for (int g = 0; g <= max_g; g++) {
                double t0 = (double)g * DP_TAB_STEP;
                double te; int bp;
                if (eval_best_perm_from_bank(ins, depot_id, &banks[k], t0, cap, &te, &bp)) {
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
                int k = __builtin_ctz(rem);
                rem &= (rem - 1);
                double dt = lerp_dp_tab(dur_tab[k], max_g, t_cur);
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
        int seq_k[MAX_DP_TRIPS];
        int cur_m = full, ok_rec = 1;
        for (int step = m - 1; step >= 0; step--) {
            int k = prev_k[cur_m];
            if (k < 0) { ok_rec = 0; break; }
            seq_k[step] = k;
            cur_m ^= (1 << k);
        }
        if (ok_rec) {
            int cand_tr[MAX_DP_TRIPS][16], cand_ln[MAX_DP_TRIPS];
            double cand_t;
            if (eval_exact_seq_from_banks(ins, depot_id, cap, max_dur, banks, seq_k, m, cand_tr, cand_ln, &cand_t)) {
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
        memcpy(tr_io[step], best_tr[step], sizeof(int) * best_ln[step]);
    }
    *best_time_out = best_exact_t;
    return 1;
}

int dp_station_two_drone_wind(
    const EnvInstanceV3 *ins,
    int station_idx,
    int kind,
    int *nt0_io, int tr0[64][16], int len0[64],
    int *nt1_io, int tr1[64][16], int len1[64],
    double *tot_time_out
) {
    if (kind == 0) {
        *nt0_io = 0; *nt1_io = 0; *tot_time_out = 0.0;
        return 1;
    }
    if (kind == 1) {
        if (*nt0_io > 0) return 0;
        return dp_schedule_trips_wind(ins, station_idx, 1, 1, *nt1_io, tr1, len1, tot_time_out);
    }

    int depot_id = ins->station_ids[station_idx];
    int pool_tr[128][16], pool_ln[128];
    int M = 0;
    for (int i = 0; i < *nt0_io; i++) {
        if (len0[i] > 0) {
            memcpy(pool_tr[M], tr0[i], sizeof(int) * len0[i]);
            pool_ln[M++] = len0[i];
        }
    }
    for (int i = 0; i < *nt1_io; i++) {
        if (len1[i] > 0) {
            memcpy(pool_tr[M], tr1[i], sizeof(int) * len1[i]);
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
    int ok_b0 = dp_schedule_trips_wind(ins, station_idx, 2, 0, *nt0_io, tr0, len0, &base_t0);
    int ok_b1 = dp_schedule_trips_wind(ins, station_idx, 2, 1, *nt1_io, tr1, len1, &base_t1);
    double best_exact_tot = (ok_b0 && ok_b1) ? (base_t0 + base_t1) : 1e18;

    if (M > MAX_DP_TRIPS) {
        if (best_exact_tot >= 1e17) return 0;
        *tot_time_out = best_exact_tot;
        return 1;
    }

    double cap_ld = ins->large_bat;
    double cap_sd = ins->small_bat;
    double max_dur = ins->large_dur;
    int max_g = (int)(max_dur / DP_TAB_STEP) + 1;
    if (max_g >= DP_TAB_PTS) max_g = DP_TAB_PTS - 1;

    TripPermBank banks_ld[MAX_DP_TRIPS];
    double tab_ld[MAX_DP_TRIPS][DP_TAB_PTS];
    double tab_sd[MAX_DP_TRIPS][DP_TAB_PTS];
    int sd_elig_mask = 0;

    for (int k = 0; k < M; k++) {
        build_trip_perm_bank(ins, depot_id, pool_tr[k], pool_ln[k], cap_ld, &banks_ld[k]);
        if (banks_ld[k].n_perms == 0) {
            if (best_exact_tot < 1e17) { *tot_time_out = best_exact_tot; return 1; }
            return 0;
        }
        int any_sd = 0;
        int try_sd = (banks_ld[k].min_opt_energy <= cap_sd + 1e-12);
        for (int g = 0; g <= max_g; g++) {
            double t0 = (double)g * DP_TAB_STEP;
            double te; int bp;
            if (eval_best_perm_from_bank(ins, depot_id, &banks_ld[k], t0, cap_ld, &te, &bp)) {
                tab_ld[k][g] = te - t0;
            } else {
                tab_ld[k][g] = 1e18;
            }
            if (try_sd && eval_best_perm_from_bank(ins, depot_id, &banks_ld[k], t0, cap_sd, &te, &bp)) {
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
    /* Stack-allocated (80 KB total) — 100% reentrant & thread-safe! */
    double dp_ld[1 << MAX_DP_TRIPS], dp_sd[1 << MAX_DP_TRIPS];
    int16_t pk_ld[1 << MAX_DP_TRIPS], pk_sd[1 << MAX_DP_TRIPS];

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
            int k = __builtin_ctz(rem);
            rem &= (rem - 1);
            double dt = lerp_dp_tab(tab_ld[k], max_g, t_cur);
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
            int k = __builtin_ctz(rem);
            rem &= (rem - 1);
            double dt = lerp_dp_tab(tab_sd[k], max_g, t_cur);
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
        int n0 = __builtin_popcount(best_A), n1 = __builtin_popcount(best_B);
        int seq0[MAX_DP_TRIPS], seq1[MAX_DP_TRIPS];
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

        int c_tr0[MAX_DP_TRIPS][16], c_ln0[MAX_DP_TRIPS];
        int c_tr1[MAX_DP_TRIPS][16], c_ln1[MAX_DP_TRIPS];
        double tv0 = 0.0, tv1 = 0.0;
        if (eval_exact_seq_from_banks(ins, depot_id, cap_ld, max_dur, banks_ld, seq0, n0, c_tr0, c_ln0, &tv0)
            && eval_exact_seq_from_banks(ins, depot_id, cap_sd, max_dur, banks_ld, seq1, n1, c_tr1, c_ln1, &tv1)) {
            if (tv0 + tv1 < best_exact_tot - 1e-12) {
                best_exact_tot = tv0 + tv1;
                *nt0_io = n0;
                for (int s = 0; s < n0; s++) {
                    len0[s] = c_ln0[s];
                    memcpy(tr0[s], c_tr0[s], sizeof(int) * c_ln0[s]);
                }
                *nt1_io = n1;
                for (int s = 0; s < n1; s++) {
                    len1[s] = c_ln1[s];
                    memcpy(tr1[s], c_tr1[s], sizeof(int) * c_ln1[s]);
                }
            }
        }
    }

    if (best_exact_tot >= 1e17) return 0;
    *tot_time_out = best_exact_tot;
    return 1;
}

/* =========================================================================
 * 4. Multi-Move `polish_station_routes_v3` (with Embedded 2-Drone Bitmask DP)
 * ========================================================================= */
static int eval_single_drone_array_v3(
    const EnvInstanceV3 *ins, int depot_id, int kind, int di,
    int nt, int (*tr)[16], const int *ln,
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
        if (!eval_single_trip_v3(ins, depot_id, tr[t], L, t_cur, cap, &t_end, &eng, &fly_m)) {
            return 0;
        }
        t_cur = t_end;
        if (t_cur > max_dur) return 0;
    }
    if (prefix_t_out) prefix_t_out[nt] = t_cur;
    *tot_t_out = t_cur;
    return 1;
}

static int optimize_small_trip_perm_v3(
    const EnvInstanceV3 *ins, int depot_id, double t_start, double cap,
    int *trip, int L, double *new_end_out
) {
    if (L < 2 || L > 4) return 0;
    int orig[4], cand[4], best_arr[4];
    for (int i = 0; i < L; i++) { orig[i] = trip[i]; best_arr[i] = trip[i]; }
    double best_end, eng, fm;
    if (!eval_single_trip_v3(ins, depot_id, orig, L, t_start, cap, &best_end, &eng, &fm)) return 0;
    int changed = 0;

    int raw_cnt = (L == 2) ? 2 : ((L == 3) ? 6 : 24);
    for (int k = 1; k < raw_cnt; k++) {
        for (int i = 0; i < L; i++) {
            int idx = (L == 2) ? P2_TAB[k][i] : ((L == 3) ? P3_TAB[k][i] : P4_TAB[k][i]);
            cand[i] = orig[idx];
        }
        double te;
        if (eval_single_trip_v3(ins, depot_id, cand, L, t_start, cap, &te, &eng, &fm) && te < best_end - 1e-9) {
            best_end = te;
            memcpy(best_arr, cand, sizeof(int) * L);
            changed = 1;
        }
    }
    if (changed) {
        for (int i = 0; i < L; i++) trip[i] = best_arr[i];
    }
    *new_end_out = best_end;
    return changed;
}

static void strip_empty_trips_v3(int *nt_p, int tr[64][16], int ln[64]) {
    int w = 0, nt = *nt_p;
    for (int t = 0; t < nt; t++) {
        if (ln[t] > 0) {
            if (w != t) {
                memcpy(tr[w], tr[t], sizeof(int) * 16);
                ln[w] = ln[t];
            }
            w++;
        }
    }
    *nt_p = w;
}

double polish_station_routes_v3(
    const EnvInstanceV3 *ins, int station_idx, int kind,
    int *nt0_io, int tr0[64][16], int len0[64],
    int *nt1_io, int tr1[64][16], int len1[64],
    int max_passes
) {
    int depot_id = ins->station_ids[station_idx];
    if (kind == 0) return 0.0;
    int nt[2] = {*nt0_io, *nt1_io};
    int (*trs[2])[16] = {tr0, tr1};
    int *lns[2] = {len0, len1};
    double dr_t[2] = {0.0, 0.0};
    double pref[2][65];

    for (int di = 0; di < 2; di++) {
        if (!eval_single_drone_array_v3(ins, depot_id, kind, di, nt[di], trs[di], lns[di], pref[di], &dr_t[di])) {
            return 1e18;
        }
    }

    int d_start = (kind == 2) ? 0 : 1;

    for (int pass = 0; pass < max_passes; pass++) {
        int improved = 0;

        /* Move A: Exact L!-Permutation (L<=4) + 2-opt (L>=5) */
        for (int di = d_start; di <= 1; di++) {
            double cap = (kind == 2 && di == 0) ? ins->large_bat : ins->small_bat;
            for (int t = 0; t < nt[di]; t++) {
                int L = lns[di][t];
                if (L < 2) continue;
                int bak[16];
                memcpy(bak, trs[di][t], sizeof(int) * L);
                double te_dummy;
                if (L <= 4) {
                    if (optimize_small_trip_perm_v3(ins, depot_id, pref[di][t], cap, trs[di][t], L, &te_dummy)) {
                        double cand_dt;
                        if (eval_single_drone_array_v3(ins, depot_id, kind, di, nt[di], trs[di], lns[di], pref[di], &cand_dt)
                            && cand_dt < dr_t[di] - 1e-9) {
                            dr_t[di] = cand_dt;
                            improved = 1;
                        } else {
                            memcpy(trs[di][t], bak, sizeof(int) * L);
                            eval_single_drone_array_v3(ins, depot_id, kind, di, nt[di], trs[di], lns[di], pref[di], &dr_t[di]);
                        }
                    }
                }
            }
        }

        /* Move C: Whole-Trip Dissolution (`dissolve_trip` across LD & SD) */
        for (int s_di = 1; s_di >= d_start; s_di--) {
            for (int st_i = 0; st_i < nt[s_di]; st_i++) {
                int L = lns[s_di][st_i];
                if (L <= 0 || L > 3) continue;

                int bak0_tr[64][16], bak0_ln[64], bak1_tr[64][16], bak1_ln[64];
                int bak_nt0 = nt[0], bak_nt1 = nt[1];
                double orig_tot = dr_t[0] + dr_t[1];
                memcpy(bak0_tr, trs[0], sizeof(int) * 16 * nt[0]);
                memcpy(bak0_ln, lns[0], sizeof(int) * nt[0]);
                memcpy(bak1_tr, trs[1], sizeof(int) * 16 * nt[1]);
                memcpy(bak1_ln, lns[1], sizeof(int) * nt[1]);

                int orphans[3];
                for (int k = 0; k < L; k++) orphans[k] = trs[s_di][st_i][k];
                lns[s_di][st_i] = 0;

                double cur_d_t[2] = {dr_t[0], dr_t[1]};
                eval_single_drone_array_v3(ins, depot_id, kind, s_di, nt[s_di], trs[s_di], lns[s_di], pref[s_di], &cur_d_t[s_di]);

                int all_placed = 1;
                for (int oi = 0; oi < L; oi++) {
                    int nid = orphans[oi];
                    int best_dd = -1, best_dt = -1, best_dp = -1;
                    double best_inc = 1e18;
                    for (int d_di = d_start; d_di <= 1; d_di++) {
                        int max_trip_L = (kind == 2 && d_di == 0) ? 4 : 3;
                        for (int dt_i = 0; dt_i < nt[d_di]; dt_i++) {
                            if (d_di == s_di && dt_i == st_i) continue;
                            int dL = lns[d_di][dt_i];
                            if (dL <= 0 || dL >= max_trip_L) continue;
                            for (int dp = 0; dp <= dL; dp++) {
                                for (int k = dL; k > dp; k--) trs[d_di][dt_i][k] = trs[d_di][dt_i][k - 1];
                                trs[d_di][dt_i][dp] = nid;
                                lns[d_di][dt_i]++;

                                double new_dt_val;
                                if (eval_single_drone_array_v3(ins, depot_id, kind, d_di, nt[d_di], trs[d_di], lns[d_di], NULL, &new_dt_val)) {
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
                    eval_single_drone_array_v3(ins, depot_id, kind, best_dd, nt[best_dd], trs[best_dd], lns[best_dd], pref[best_dd], &cur_d_t[best_dd]);
                }

                if (all_placed && (cur_d_t[0] + cur_d_t[1] < orig_tot - 1e-9)) {
                    dr_t[0] = cur_d_t[0]; dr_t[1] = cur_d_t[1];
                    eval_single_drone_array_v3(ins, depot_id, kind, 0, nt[0], trs[0], lns[0], pref[0], &dr_t[0]);
                    eval_single_drone_array_v3(ins, depot_id, kind, 1, nt[1], trs[1], lns[1], pref[1], &dr_t[1]);
                    improved = 1;
                } else {
                    nt[0] = bak_nt0; nt[1] = bak_nt1;
                    memcpy(trs[0], bak0_tr, sizeof(int) * 16 * nt[0]);
                    memcpy(lns[0], bak0_ln, sizeof(int) * nt[0]);
                    memcpy(trs[1], bak1_tr, sizeof(int) * 16 * nt[1]);
                    memcpy(lns[1], bak1_ln, sizeof(int) * nt[1]);
                    eval_single_drone_array_v3(ins, depot_id, kind, 0, nt[0], trs[0], lns[0], pref[0], &dr_t[0]);
                    eval_single_drone_array_v3(ins, depot_id, kind, 1, nt[1], trs[1], lns[1], pref[1], &dr_t[1]);
                }
            }
        }

        /* Move D: Or-opt-1 & Or-opt-2 Relocate across trips & drones */
        for (int d_sc = d_start; d_sc <= 1; d_sc++) {
            if (nt[d_sc] < 62 && (nt[d_sc] == 0 || lns[d_sc][nt[d_sc] - 1] > 0)) {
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
                        if (!eval_single_drone_array_v3(ins, depot_id, kind, s_di, nt[s_di], trs[s_di], lns[s_di], NULL, &new_st_d)) {
                            for (int k = old_sL - 1; k >= sp + seg_len; k--) trs[s_di][st_i][k] = trs[s_di][st_i][k - seg_len];
                            for (int k = 0; k < seg_len; k++) trs[s_di][st_i][sp + k] = seg[k];
                            lns[s_di][st_i] = old_sL;
                            continue;
                        }

                        int best_dd = -1, best_dt = -1, best_dp = -1, best_rev = 0;
                        double best_tot = dr_t[0] + dr_t[1] - 1e-9;

                        for (int d_di = d_start; d_di <= 1; d_di++) {
                            int max_L = (kind == 2 && d_di == 0) ? 4 : 3;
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
                                        if (eval_single_drone_array_v3(ins, depot_id, kind, d_di, nt[d_di], trs[d_di], lns[d_di], NULL, &cand_dd_t)) {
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
                            eval_single_drone_array_v3(ins, depot_id, kind, s_di, nt[s_di], trs[s_di], lns[s_di], pref[s_di], &dr_t[s_di]);
                            if (best_dd != s_di) {
                                eval_single_drone_array_v3(ins, depot_id, kind, best_dd, nt[best_dd], trs[best_dd], lns[best_dd], pref[best_dd], &dr_t[best_dd]);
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

                                double c1, c2;
                                int ok1 = eval_single_drone_array_v3(ins, depot_id, kind, di1, nt[di1], trs[di1], lns[di1], NULL, &c1);
                                int ok2 = (di1 == di2) ? ok1 : eval_single_drone_array_v3(ins, depot_id, kind, di2, nt[di2], trs[di2], lns[di2], NULL, &c2);
                                double tot = (di1 == di2) ? (c1 + dr_t[1 - di1]) : (c1 + c2);
                                if (ok1 && ok2 && tot < dr_t[0] + dr_t[1] - 1e-9) {
                                    eval_single_drone_array_v3(ins, depot_id, kind, di1, nt[di1], trs[di1], lns[di1], pref[di1], &dr_t[di1]);
                                    if (di2 != di1) eval_single_drone_array_v3(ins, depot_id, kind, di2, nt[di2], trs[di2], lns[di2], pref[di2], &dr_t[di2]);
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
                            int bak1[16], bak2[16];
                            memcpy(bak1, trs[di1][t1], sizeof(int) * L1);
                            memcpy(bak2, trs[di2][t2], sizeof(int) * L2);
                            int done_2opt_s = 0;
                            for (int s1 = 1; s1 < L1 && !done_2opt_s; s1++) {
                                for (int s2 = 1; s2 < L2 && !done_2opt_s; s2++) {
                                    int nL1 = s1 + (L2 - s2);
                                    int nL2 = s2 + (L1 - s1);
                                    if (nL1 > 4 || nL2 > 4) continue;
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

                                        double c1, c2;
                                        int ok1 = eval_single_drone_array_v3(ins, depot_id, kind, di1, nt[di1], trs[di1], lns[di1], NULL, &c1);
                                        int ok2 = (di1 == di2) ? ok1 : eval_single_drone_array_v3(ins, depot_id, kind, di2, nt[di2], trs[di2], lns[di2], NULL, &c2);
                                        double tot = (di1 == di2) ? (c1 + dr_t[1 - di1]) : (c1 + c2);
                                        if (ok1 && ok2 && tot < dr_t[0] + dr_t[1] - 1e-9) {
                                            eval_single_drone_array_v3(ins, depot_id, kind, di1, nt[di1], trs[di1], lns[di1], pref[di1], &dr_t[di1]);
                                            if (di2 != di1) eval_single_drone_array_v3(ins, depot_id, kind, di2, nt[di2], trs[di2], lns[di2], pref[di2], &dr_t[di2]);
                                            improved = 1;
                                            done_2opt_s = 1;
                                            break;
                                        } else {
                                            memcpy(trs[di1][t1], bak1, sizeof(int) * L1);
                                            memcpy(trs[di2][t2], bak2, sizeof(int) * L2);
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

        /* Move F (Dynamic Wind Breakthrough): Joint 2-Drone DABS Exact Partition + Wind-Phase Bitmask DP! */
        if (ins->wind.enabled) {
            strip_empty_trips_v3(&nt[0], trs[0], lns[0]);
            strip_empty_trips_v3(&nt[1], trs[1], lns[1]);
            double dp_tot = 0.0;
            if (dp_station_two_drone_wind(ins, station_idx, kind, &nt[0], trs[0], lns[0], &nt[1], trs[1], lns[1], &dp_tot)
                && dp_tot < dr_t[0] + dr_t[1] - 1e-9) {
                eval_single_drone_array_v3(ins, depot_id, kind, 0, nt[0], trs[0], lns[0], pref[0], &dr_t[0]);
                eval_single_drone_array_v3(ins, depot_id, kind, 1, nt[1], trs[1], lns[1], pref[1], &dr_t[1]);
                improved = 1;
            }
        }

        if (!improved) break;
    }

    strip_empty_trips_v3(&nt[0], trs[0], lns[0]);
    strip_empty_trips_v3(&nt[1], trs[1], lns[1]);
    *nt0_io = nt[0];
    *nt1_io = nt[1];
    return dr_t[0] + dr_t[1];
}

/* =========================================================================
 * 5. Acyclic 128-Bit Elementary Time-Bucketed Pricing DP (`TD-CG`)
 * ========================================================================= */
#define MAX_PRICE_TRIPS 512
#define TIME_GRID_PTS 25
#define TIME_GRID_STEP 25.0
#define PRICE_BUCKETS 121
#define PRICE_BUCKET_W 5.0
#define BEAM_PER_BUCKET 16

typedef struct {
    int station_idx;
    int kind;
    int n_cov;
    int cov_tids[128];
    int tid_to_loc[MAX_NODES];
    int n_trips;
    int trip_len[MAX_PRICE_TRIPS];
    int trip_nodes[MAX_PRICE_TRIPS][16];
    uint64_t trip_mask_lo[MAX_PRICE_TRIPS];
    uint64_t trip_mask_hi[MAX_PRICE_TRIPS];
    double grid_dur_ld[MAX_PRICE_TRIPS][TIME_GRID_PTS];
    double grid_dur_sd[MAX_PRICE_TRIPS][TIME_GRID_PTS];
    double min_dur_ld[MAX_PRICE_TRIPS];
    double min_dur_sd[MAX_PRICE_TRIPS];
} StationTripGrid;

StationTripGrid *alloc_station_trip_grid(void) {
    return (StationTripGrid *)calloc(1, sizeof(StationTripGrid));
}

void free_station_trip_grid(StationTripGrid *g) {
    if (g) free(g);
}

int build_station_trip_grid(
    const EnvInstanceV3 *ins,
    StationTripGrid *g,
    int station_idx,
    int kind,
    int n_cand_trips,
    const int *flat_trips,
    const int *trip_lens
) {
    memset(g, 0, sizeof(*g));
    g->station_idx = station_idx;
    g->kind = kind;
    if (kind == 0) return 0;

    int depot_id = ins->station_ids[station_idx];
    double rad = (kind == 2) ? ins->large_rad : ins->small_rad;
    for (int i = 0; i < MAX_NODES; i++) g->tid_to_loc[i] = -1;

    for (int j = 0; j < ins->n_targets; j++) {
        int tid = ins->target_ids[j];
        if (ins->dist[depot_id][tid] <= rad && g->n_cov < 128) {
            g->tid_to_loc[tid] = g->n_cov;
            g->cov_tids[g->n_cov++] = tid;
        }
    }

    double cap_ld = ins->large_bat;
    double cap_sd = ins->small_bat;
    int cnt = 0;

    for (int r = 0; r < n_cand_trips && cnt < MAX_PRICE_TRIPS; r++) {
        int L = trip_lens[r];
        if (L <= 0 || L > 5) continue;
        const int *src = flat_trips + r * 8;
        uint64_t m_lo = 0ULL, m_hi = 0ULL;
        int ok_cov = 1;
        for (int i = 0; i < L; i++) {
            int loc = g->tid_to_loc[src[i]];
            if (loc < 0) { ok_cov = 0; break; }
            if (loc < 64) m_lo |= (1ULL << loc);
            else m_hi |= (1ULL << (loc - 64));
        }
        if (!ok_cov) continue;

        TripPermBank bk;
        build_trip_perm_bank(ins, depot_id, src, L, (kind == 2) ? cap_ld : cap_sd, &bk);
        if (bk.n_perms == 0) continue;

        double min_ld = 1e18, min_sd = 1e18;
        for (int gp = 0; gp < TIME_GRID_PTS; gp++) {
            double t0 = (double)gp * TIME_GRID_STEP;
            if (kind == 2) {
                double te_ld; int bp_ld;
                if (eval_best_perm_from_bank(ins, depot_id, &bk, t0, cap_ld, &te_ld, &bp_ld)) {
                    double dur = te_ld - t0;
                    g->grid_dur_ld[cnt][gp] = dur;
                    if (dur < min_ld) min_ld = dur;
                } else {
                    g->grid_dur_ld[cnt][gp] = 1e18;
                }
            } else {
                g->grid_dur_ld[cnt][gp] = 1e18;
            }

            if (bk.min_opt_energy <= cap_sd + 1e-12) {
                double te_sd; int bp_sd;
                if (eval_best_perm_from_bank(ins, depot_id, &bk, t0, cap_sd, &te_sd, &bp_sd)) {
                    double dur = te_sd - t0;
                    g->grid_dur_sd[cnt][gp] = dur;
                    if (dur < min_sd) min_sd = dur;
                } else {
                    g->grid_dur_sd[cnt][gp] = 1e18;
                }
            } else {
                g->grid_dur_sd[cnt][gp] = 1e18;
            }
        }
        if (min_ld >= 1e17 && min_sd >= 1e17) continue;

        g->trip_len[cnt] = L;
        for (int i = 0; i < L; i++) g->trip_nodes[cnt][i] = src[i];
        g->trip_mask_lo[cnt] = m_lo;
        g->trip_mask_hi[cnt] = m_hi;
        g->min_dur_ld[cnt] = min_ld;
        g->min_dur_sd[cnt] = min_sd;
        cnt++;
    }
    g->n_trips = cnt;
    return cnt;
}

static inline double interp_grid_dur(const double *row, double t) {
    if (t <= 0.0) return row[0];
    double idx_f = t / TIME_GRID_STEP;
    int i0 = (int)idx_f;
    if (i0 >= TIME_GRID_PTS - 1) return row[TIME_GRID_PTS - 1];
    double d0 = row[i0], d1 = row[i0 + 1];
    if (d0 >= 1e17 || d1 >= 1e17) return (d0 < d1) ? d0 : d1;
    double frac = idx_f - (double)i0;
    return d0 + frac * (d1 - d0);
}

typedef struct {
    double profit;
    double t_est;
    uint64_t m_lo;
    uint64_t m_hi;
    int parent_pool_idx;
    int last_r;
    int n_steps;
} PriceLabel;

int price_drone_schedules_wind(
    const EnvInstanceV3 *ins,
    const StationTripGrid *g,
    int di,
    const double *pi_by_tid,
    double mu_u,
    int max_out_scheds,
    int *out_ntrips,
    int *out_trip_lens,
    int *out_flat_nodes,
    double *out_exact_times,
    double *out_reduced_costs
) {
    int kind = g->kind;
    if (kind == 0 || (kind == 1 && di == 0) || g->n_trips == 0) return 0;
    double max_dur = (kind == 2) ? ins->large_dur : ins->small_dur;
    int max_b = (int)(max_dur / PRICE_BUCKET_W);
    if (max_b >= PRICE_BUCKETS) max_b = PRICE_BUCKETS - 1;

    int act_r[MAX_PRICE_TRIPS];
    double r_pi[MAX_PRICE_TRIPS];
    double r_score[MAX_PRICE_TRIPS];
    int n_act = 0;

    for (int r = 0; r < g->n_trips; r++) {
        double min_d = (kind == 2 && di == 0) ? g->min_dur_ld[r] : g->min_dur_sd[r];
        if (min_d >= 1e17) continue;
        double sum_p = 0.0;
        for (int i = 0; i < g->trip_len[r]; i++) sum_p += pi_by_tid[g->trip_nodes[r][i]];
        double max_net = sum_p - 0.5 * min_d;
        if (max_net > -0.35) {
            act_r[n_act] = r;
            r_pi[n_act] = sum_p;
            r_score[n_act] = max_net / (min_d > 5.0 ? min_d : 5.0);
            n_act++;
        }
    }
    if (n_act > 160) {
        for (int a = 0; a < 160; a++) {
            int best = a;
            for (int b = a + 1; b < n_act; b++) {
                if (r_score[b] > r_score[best]) best = b;
            }
            if (best != a) {
                int tr = act_r[a]; act_r[a] = act_r[best]; act_r[best] = tr;
                double vp = r_pi[a]; r_pi[a] = r_pi[best]; r_pi[best] = vp;
                double vs = r_score[a]; r_score[a] = r_score[best]; r_score[best] = vs;
            }
        }
        n_act = 160;
    }
    if (n_act == 0) return 0;

    /* Heap-allocated label pool (~96 KB) -> 100% thread-safe! */
    int pool_cap = PRICE_BUCKETS * BEAM_PER_BUCKET + 8;
    PriceLabel *label_pool = (PriceLabel *)malloc(sizeof(PriceLabel) * pool_cap);
    if (!label_pool) return 0;

    int bucket_idx[PRICE_BUCKETS][BEAM_PER_BUCKET];
    int bucket_cnt[PRICE_BUCKETS];
    memset(bucket_cnt, 0, sizeof(bucket_cnt));

    label_pool[0].profit = 0.0;
    label_pool[0].t_est = 0.0;
    label_pool[0].m_lo = 0ULL;
    label_pool[0].m_hi = 0ULL;
    label_pool[0].parent_pool_idx = -1;
    label_pool[0].last_r = -1;
    label_pool[0].n_steps = 0;
    bucket_idx[0][0] = 0;
    bucket_cnt[0] = 1;
    int pool_sz = 1;

    int cand_lbl[96];
    double cand_prof[96];
    int n_cand = 0;

    for (int b = 0; b <= max_b; b++) {
        int bcnt = bucket_cnt[b];
        for (int li = 0; li < bcnt; li++) {
            int l_id = bucket_idx[b][li];
            PriceLabel cur = label_pool[l_id];

            if (cur.n_steps > 0 && cur.profit > mu_u + 1e-4) {
                int dup = -1;
                for (int c = 0; c < n_cand; c++) {
                    if (label_pool[cand_lbl[c]].m_lo == cur.m_lo && label_pool[cand_lbl[c]].m_hi == cur.m_hi) {
                        dup = c;
                        break;
                    }
                }
                if (dup >= 0) {
                    if (cur.profit > cand_prof[dup]) {
                        cand_lbl[dup] = l_id;
                        cand_prof[dup] = cur.profit;
                    }
                } else if (n_cand < 96) {
                    cand_lbl[n_cand] = l_id;
                    cand_prof[n_cand] = cur.profit;
                    n_cand++;
                } else {
                    int worst = 0;
                    for (int c = 1; c < 96; c++) if (cand_prof[c] < cand_prof[worst]) worst = c;
                    if (cur.profit > cand_prof[worst]) {
                        cand_lbl[worst] = l_id;
                        cand_prof[worst] = cur.profit;
                    }
                }
            }

            if (cur.n_steps >= MAX_DP_TRIPS) continue;

            for (int ai = 0; ai < n_act; ai++) {
                int r = act_r[ai];
                if ((cur.m_lo & g->trip_mask_lo[r]) | (cur.m_hi & g->trip_mask_hi[r])) continue;
                const double *grow = (kind == 2 && di == 0) ? g->grid_dur_ld[r] : g->grid_dur_sd[r];
                double dur_est = interp_grid_dur(grow, cur.t_est);
                if (dur_est >= 1e17) continue;
                double t_nxt = cur.t_est + dur_est;
                if (t_nxt > max_dur - 0.5) continue;
                int b_nxt = (int)(t_nxt / PRICE_BUCKET_W);
                if (b_nxt <= b) b_nxt = b + 1;
                if (b_nxt > max_b) continue;

                double p_nxt = cur.profit + r_pi[ai] - 0.5 * dur_est;
                uint64_t n_lo = cur.m_lo | g->trip_mask_lo[r];
                uint64_t n_hi = cur.m_hi | g->trip_mask_hi[r];

                int *b_arr = bucket_idx[b_nxt];
                int *b_n = &bucket_cnt[b_nxt];
                int same = -1;
                for (int q = 0; q < *b_n; q++) {
                    PriceLabel *oq = &label_pool[b_arr[q]];
                    if (oq->m_lo == n_lo && oq->m_hi == n_hi) {
                        same = q;
                        break;
                    }
                }
                if (same >= 0) {
                    PriceLabel *oq = &label_pool[b_arr[same]];
                    if (p_nxt > oq->profit + 1e-9) {
                        oq->profit = p_nxt;
                        oq->t_est = t_nxt;
                        oq->parent_pool_idx = l_id;
                        oq->last_r = r;
                        oq->n_steps = cur.n_steps + 1;
                    }
                    continue;
                }

                if (*b_n < BEAM_PER_BUCKET && pool_sz < pool_cap - 2) {
                    int nid = pool_sz++;
                    label_pool[nid].profit = p_nxt;
                    label_pool[nid].t_est = t_nxt;
                    label_pool[nid].m_lo = n_lo;
                    label_pool[nid].m_hi = n_hi;
                    label_pool[nid].parent_pool_idx = l_id;
                    label_pool[nid].last_r = r;
                    label_pool[nid].n_steps = cur.n_steps + 1;
                    b_arr[(*b_n)++] = nid;
                } else if (*b_n > 0) {
                    int worst_q = 0;
                    for (int q = 1; q < *b_n; q++) {
                        if (label_pool[b_arr[q]].profit < label_pool[b_arr[worst_q]].profit) worst_q = q;
                    }
                    if (p_nxt > label_pool[b_arr[worst_q]].profit + 1e-9) {
                        PriceLabel *wq = &label_pool[b_arr[worst_q]];
                        wq->profit = p_nxt;
                        wq->t_est = t_nxt;
                        wq->m_lo = n_lo;
                        wq->m_hi = n_hi;
                        wq->parent_pool_idx = l_id;
                        wq->last_r = r;
                        wq->n_steps = cur.n_steps + 1;
                    }
                }
            }
        }
    }

    if (n_cand == 0) {
        free(label_pool);
        return 0;
    }

    for (int a = 0; a < n_cand - 1; a++) {
        int best = a;
        for (int b = a + 1; b < n_cand; b++) {
            if (cand_prof[b] > cand_prof[best]) best = b;
        }
        if (best != a) {
            int tl = cand_lbl[a]; cand_lbl[a] = cand_lbl[best]; cand_lbl[best] = tl;
            double tp = cand_prof[a]; cand_prof[a] = cand_prof[best]; cand_prof[best] = tp;
        }
    }

    int out_cnt = 0;
    int check_lim = n_cand < (max_out_scheds * 2) ? n_cand : (max_out_scheds * 2);

    for (int ci = 0; ci < check_lim && out_cnt < max_out_scheds; ci++) {
        int lid = cand_lbl[ci];
        int m = label_pool[lid].n_steps;
        if (m <= 0 || m > MAX_DP_TRIPS) continue;

        int tr_tmp[64][16], ln_tmp[64];
        double sum_pi_exact = 0.0;
        int cur_id = lid;
        for (int s = m - 1; s >= 0; s--) {
            int r = label_pool[cur_id].last_r;
            ln_tmp[s] = g->trip_len[r];
            for (int i = 0; i < ln_tmp[s]; i++) {
                int nid = g->trip_nodes[r][i];
                tr_tmp[s][i] = nid;
                sum_pi_exact += pi_by_tid[nid];
            }
            cur_id = label_pool[cur_id].parent_pool_idx;
        }

        double exact_t = 0.0;
        if (dp_schedule_trips_wind(ins, g->station_idx, kind, di, m, tr_tmp, ln_tmp, &exact_t)) {
            double rc = 0.5 * exact_t - sum_pi_exact + mu_u;
            if (rc < -1e-5) {
                out_ntrips[out_cnt] = m;
                int f_off = 0;
                for (int s = 0; s < m; s++) {
                    out_trip_lens[out_cnt * 16 + s] = ln_tmp[s];
                    for (int i = 0; i < ln_tmp[s]; i++) {
                        out_flat_nodes[out_cnt * 64 + f_off++] = tr_tmp[s][i];
                    }
                }
                out_exact_times[out_cnt] = exact_t;
                out_reduced_costs[out_cnt] = rc;
                out_cnt++;
            }
        }
    }
    free(label_pool);
    return out_cnt;
}

/* =========================================================================
 * 6. Exact Calm-Air Branch-and-Bound 1..5-Node Trip Pricer
 * ========================================================================= */
typedef struct {
    const EnvInstanceV3 *ins;
    int depot_id;
    double cap;
    double max_dur;
    int n_cov;
    int cov_tids[128];
    const double *pi_by_tid;
    double max_single_pi;
    double rc_cutoff;
    int path[8];
    int used[128];
    int max_out;
    int out_cnt;
    int *out_lens;
    int *out_nodes;
    double *out_durs;
    double *out_engs;
} CalmBnBCtx;

static void dfs_calm_trips(CalmBnBCtx *ctx, int depth, int last_node, double d_so_far,
                           double svc_t_so_far, double svc_e_so_far, double pi_so_far) {
    const EnvInstanceV3 *ins = ctx->ins;
    int depot = ctx->depot_id;

    if (depth >= 1) {
        if (depth == 1 || ctx->path[0] < ctx->path[depth - 1]) {
            double tot_d = d_so_far + ins->dist[last_node][depot];
            double fly_m = tot_d / ins->speed_m_per_min;
            double eng = fly_m * ins->p1_flight + svc_e_so_far;
            double dur = fly_m + svc_t_so_far;
            if (eng <= ctx->cap - 1e-12 && dur <= ctx->max_dur - 1e-9) {
                int keep = 1;
                if (ctx->pi_by_tid != NULL) {
                    double rc = 0.5 * dur - pi_so_far;
                    if (rc > ctx->rc_cutoff) keep = 0;
                }
                if (keep && ctx->out_cnt < ctx->max_out) {
                    int idx = ctx->out_cnt++;
                    ctx->out_lens[idx] = depth;
                    for (int i = 0; i < depth; i++) ctx->out_nodes[idx * 8 + i] = ctx->path[i];
                    ctx->out_durs[idx] = dur;
                    ctx->out_engs[idx] = eng;
                }
            }
        }
    }

    if (depth >= 5) return;

    if (ctx->pi_by_tid != NULL) {
        int rem_slots = 4 - depth;
        if (rem_slots < 0) rem_slots = 0;
        double min_poss_dur = (d_so_far + ins->dist[last_node][depot]) / ins->speed_m_per_min + svc_t_so_far + 10.0;
        double best_poss_rc = 0.5 * min_poss_dur - (pi_so_far + (double)(rem_slots + 1) * ctx->max_single_pi);
        if (best_poss_rc > ctx->rc_cutoff) return;
    }

    for (int i = 0; i < ctx->n_cov; i++) {
        if (ctx->used[i]) continue;
        int nxt = ctx->cov_tids[i];
        double n_svc_e = svc_e_so_far + ins->svc_energy[nxt];
        if (n_svc_e >= ctx->cap - 1e-12) continue;
        double n_d = d_so_far + ins->dist[last_node][nxt];
        double lb_tot_d = n_d + ins->dist[nxt][depot];
        double lb_eng = (lb_tot_d / ins->speed_m_per_min) * ins->p1_flight + n_svc_e;
        if (lb_eng > ctx->cap - 1e-12) continue;
        double n_svc_t = svc_t_so_far + ins->svc_time[nxt];
        if ((lb_tot_d / ins->speed_m_per_min) + n_svc_t > ctx->max_dur - 1e-9) continue;

        ctx->used[i] = 1;
        ctx->path[depth] = nxt;
        double n_pi = pi_so_far + (ctx->pi_by_tid ? ctx->pi_by_tid[nxt] : 0.0);
        dfs_calm_trips(ctx, depth + 1, nxt, n_d, n_svc_t, n_svc_e, n_pi);
        ctx->used[i] = 0;
    }
}

int enumerate_calm_trips_bnb(
    const EnvInstanceV3 *ins,
    int station_idx,
    int kind,
    const double *pi_by_tid,
    double rc_cutoff,
    int max_out,
    int *out_lens,
    int *out_nodes,
    double *out_durs,
    double *out_engs
) {
    if (kind == 0 || max_out <= 0) return 0;
    CalmBnBCtx ctx;
    memset(&ctx, 0, sizeof(ctx));
    ctx.ins = ins;
    ctx.depot_id = ins->station_ids[station_idx];
    ctx.cap = (kind == 2) ? ins->large_bat : ins->small_bat;
    ctx.max_dur = (kind == 2) ? ins->large_dur : ins->small_dur;
    double rad = (kind == 2) ? ins->large_rad : ins->small_rad;

    ctx.pi_by_tid = pi_by_tid;
    ctx.rc_cutoff = rc_cutoff;
    ctx.max_single_pi = 0.0;

    for (int j = 0; j < ins->n_targets; j++) {
        int tid = ins->target_ids[j];
        if (ins->dist[ctx.depot_id][tid] <= rad && ctx.n_cov < 128) {
            ctx.cov_tids[ctx.n_cov++] = tid;
            if (pi_by_tid && pi_by_tid[tid] > ctx.max_single_pi) {
                ctx.max_single_pi = pi_by_tid[tid];
            }
        }
    }
    ctx.max_out = max_out;
    ctx.out_cnt = 0;
    ctx.out_lens = out_lens;
    ctx.out_nodes = out_nodes;
    ctx.out_durs = out_durs;
    ctx.out_engs = out_engs;

    dfs_calm_trips(&ctx, 0, ctx.depot_id, 0.0, 0.0, 0.0, 0.0);
    return ctx.out_cnt;
}
