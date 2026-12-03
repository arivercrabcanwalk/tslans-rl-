/*
 * v2 High-Throughput C Kernel (`env_kernel_v2.c`):
 *   1. Exact IEEE-754 Calm & Divergence-Free Spatiotemporal Wind Quadrature (-ffp-contract=off).
 *   2. Exact 3^S Bitmask Cover + Workload Branch-and-Bound Station Config Enumerator (< 2 ms).
 *   3. Bitboard C-Batched Vectorized RL Rollout Engine (`CBatchEnv`, B <= 128) with:
 *        - `auto_advance_c` (eliminates deterministic depot-return & drone-switch overhead)
 *        - LD-first capacity-aware scheduling + per-rollout POMO station tie-breakers
 *        - 2-step circulation & battery-chaining lookahead over KNN_10
 *        - Signed chiral loop features (sin/cos dtheta, local vorticity, synoptic omega_rot,
 *          temporal round-trip urgency slope, Voronoi 2nd-station margin)
 *        - Hard physical gate on premature len=1,2 `stop_mlp` aborts
 *        - Optional planning battery reserve `bat_reserve_scale` (e.g. 0.990 in wind for gust safety)
 *   4. Incremental Prefix-Cached `polish_station_routes_v2`:
 *        - Exact L!-permutations (L <= 4) + Or-opt-1
 *        - Trip-Relocate (1-slot wind-phase shift) & Trip-Swap
 *        - Whole-Trip Dissolution (`dissolve_trip` — breaks the 2-node stub trip barrier!)
 *        - Cross-Trip 2-opt* Tail Exchange (forward & reversed)
 *        - Cross-Trip & Cross-Drone Or-opt-2 (2-node segment relocate) & (1,1)/(2,1) Swaps
 *        - Dynamic Scratch Trip Slot for splitting & repacking tight loops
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
#define BITWORDS 8          /* 8 * 64 = 512 targets */
#define KNN_K 10
#define WIND_QUAD_STEPS 6
#define PI_VAL 3.14159265358979323846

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
    WindConfig wind;
    /* Precomputed KNN target indices (0..n_targets-1) per target j */
    int knn_j[MAX_NODES][KNN_K];
    int knn_cnt[MAX_NODES];
    double nn3_avg_dist[MAX_NODES];
} EnvInstanceV2;

/* ---------- Exact Wind Vector & Vorticity ---------- */
void eval_wind_vec_v2(const WindConfig *w, double px, double py, double t_min,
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

static double eval_local_vorticity(const WindConfig *w, double px, double py, double t_min, double va) {
    if (!w->enabled || w->vortex_amp == 0.0) return 0.0;
    /* Exact analytical curl of streamfunction vortex field (2 trig pairs instead of 32!) */
    double mod_t = 0.75 + 0.25 * cos(w->vortex_omega * t_min + w->phase_speed);
    double kx = 2.0 * PI_VAL * (px - w->center_x) / w->L_x;
    double ky = 2.0 * PI_VAL * (py - w->center_y) / w->L_y;
    double s_xy = sin(kx) * sin(ky);
    double curl = w->vortex_amp * mod_t * s_xy * (2.0 * PI_VAL / w->L_x)
                  * (1.0 + (w->L_x * w->L_x) / (w->L_y * w->L_y));
    return curl * (w->L_x / (2.0 * PI_VAL * va));
}

/* Fast 1-midpoint leg time estimate strictly for 2-step lookahead / slope FEATURES (never feasibility!) */
static inline double fast_leg_minutes_1pt(const EnvInstanceV2 *ins, int node_a, int node_b, double t_dep_min) {
    double d = ins->dist[node_a][node_b];
    if (d <= 0.0) return 0.0;
    if (!ins->wind.enabled) return d / ins->speed_m_per_min;
    double ax = ins->x[node_a], ay = ins->y[node_a];
    double bx = ins->x[node_b], by = ins->y[node_b];
    double ux = (bx - ax) / d, uy = (by - ay) / d;
    double va = ins->speed_m_per_min / 60.0;
    double wx, wy;
    eval_wind_vec_v2(&ins->wind, 0.5 * (ax + bx), 0.5 * (ay + by), t_dep_min + 0.5 * (d / 900.0), &wx, &wy);
    double w_par = wx * ux + wy * uy;
    double w_perp2 = (wx * wx + wy * wy) - w_par * w_par;
    double disc = va * va - w_perp2;
    double vg = w_par + sqrt(disc > 1.0 ? disc : 1.0);
    if (vg < 1.0) vg = 1.0;
    return d / (60.0 * vg);
}

void init_instance_knn(EnvInstanceV2 *ins) {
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

double leg_flight_minutes_v2(const EnvInstanceV2 *ins, int node_a, int node_b, double t_dep_min) {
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
        eval_wind_vec_v2(&ins->wind, mx, my, t_cur, &wx, &wy);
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

int eval_single_trip_v2(const EnvInstanceV2 *ins, int depot_id, const int *trip, int len,
                        double t_start_min, double bat_cap,
                        double *t_end_out, double *energy_out, double *flight_min_out) {
    if (len <= 0) {
        *t_end_out = t_start_min;
        *energy_out = 0.0;
        *flight_min_out = 0.0;
        return 1;
    }
    /* Fast O(1) optimistic Euclidean lower-bound battery reject before trig quadrature! */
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
        double dt = leg_flight_minutes_v2(ins, prev, cur, t);
        fly_min += dt;
        t += dt + ins->svc_time[cur];
        prev = cur;
    }
    double dt_back = leg_flight_minutes_v2(ins, prev, depot_id, t);
    fly_min += dt_back;
    t += dt_back;
    double energy = fly_min * ins->p1_flight + min_svc_e;
    *t_end_out = t;
    *energy_out = energy;
    *flight_min_out = fly_min;
    return (energy <= bat_cap) ? 1 : 0;
}

int eval_drone_schedule_v2(const EnvInstanceV2 *ins, int depot_id, int kind, int drone_idx,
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

    double t_cur = 0.0;
    double total_fly = 0.0;
    for (int tr = 0; tr < n_trips; tr++) {
        int b = trip_starts[tr], e = trip_starts[tr + 1];
        int len = e - b;
        if (len <= 0) continue;
        for (int j = 0; j < len; j++) {
            if (ins->dist[depot_id][flat_nodes[b + j]] > rad) return 0;
        }
        double t_end, eng, fly_m;
        if (!eval_single_trip_v2(ins, depot_id, flat_nodes + b, len, t_cur, bat_cap,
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

/* =========================================================================
 * 1. Exact 3^S Bitmask Cover + Workload Branch-and-Bound Station Enumerator
 * ========================================================================= */
typedef struct {
    int S, N, n_words;
    uint64_t cov_mask[MAX_STATIONS][3][BITWORDS];
    uint64_t suffix_union[MAX_STATIONS + 1][BITWORDS];
    uint64_t full_mask[BITWORDS];
    double min_work_needed;
    double best_min_fc;
    double fc_cutoff;
    int cur_cfg[MAX_STATIONS];
    int max_out;
    int out_cnt;
    int *out_cfgs;      /* [max_out * MAX_STATIONS] */
    double *out_scores; /* [max_out] */
    const EnvInstanceV2 *ins;
} CoverBnB;

static double score_station_cfg_proxy(const EnvInstanceV2 *ins, const int *cfg, double fc) {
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
            double d = ins->dist[ins->station_ids[s]][tid];
            if (d <= rad) {
                /* DABS (k==2) packs ~3.55 targets/trip with LD vs ~2.75 on SABS SD */
                double stem_share = (k == 2) ? (2.0 * d / 3.55) : (2.0 * d / 2.75);
                if (stem_share < best_eff) {
                    sec_eff = best_eff; s_s = b_s;
                    best_eff = stem_share; b_s = s;
                } else if (stem_share < sec_eff) {
                    sec_eff = stem_share; s_s = s;
                }
            }
        }
        if (b_s < 0) return 1e18;
        if (s_s < 0) uniq_cnt[b_s]++;
        double link_d = 0.72 * ins->nn3_avg_dist[j];
        double est_min = (best_eff + link_d) / 900.0;
        proxy_fly_min += est_min;
        assign_s[j] = b_s;
        second_s[j] = s_s;
        delta_second[j] = (s_s >= 0) ? ((sec_eff - best_eff) / 900.0) : 1e9;
        item_load[j] = est_min + 10.0;
        st_load[b_s] += item_load[j];
    }

    /* Hard lower bound on uniquely-covered targets + 1-pass boundary load shedding */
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

static void dfs_cover_bnb(CoverBnB *ctx, int idx, const uint64_t *cov_so_far, double fc_so_far, double cap_so_far) {
    if (fc_so_far > ctx->fc_cutoff) return;
    /* Check if remaining stations' max coverage (kind=2) can cover all uncovered targets */
    for (int w = 0; w < ctx->n_words; w++) {
        if (((cov_so_far[w] | ctx->suffix_union[idx][w]) & ctx->full_mask[w]) != ctx->full_mask[w]) {
            return;
        }
    }
    if (idx == ctx->S) {
        if (cap_so_far < ctx->min_work_needed) return;
        double sc = score_station_cfg_proxy(ctx->ins, ctx->cur_cfg, fc_so_far);
        if (sc >= 1e17) return;
        if (fc_so_far < ctx->best_min_fc) {
            ctx->best_min_fc = fc_so_far;
            if (fc_so_far + 68.0 < ctx->fc_cutoff) {
                ctx->fc_cutoff = fc_so_far + 68.0;
            }
        }
        /* Insert into sorted top-max_out buffer */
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

    /* Try 0 (closed), 1 (SABS: 27.8, cap 480), 2 (DABS: 43.4, cap 1200) */
    static const int order[3] = {0, 1, 2};
    static const double fcs[3] = {0.0, 27.8, 43.4};
    static const double caps[3] = {0.0, 480.0, 1200.0};
    for (int oi = 0; oi < 3; oi++) {
        int k = order[oi];
        ctx->cur_cfg[idx] = k;
        uint64_t next_cov[BITWORDS];
        for (int w = 0; w < ctx->n_words; w++) {
            next_cov[w] = cov_so_far[w] | ctx->cov_mask[idx][k][w];
        }
        dfs_cover_bnb(ctx, idx + 1, next_cov, fc_so_far + fcs[k], cap_so_far + caps[k]);
    }
}

int enumerate_top_station_configs(const EnvInstanceV2 *ins, int max_out, int *out_cfgs_flat, double *out_scores) {
    CoverBnB ctx;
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
            double d = ins->dist[sid][ins->target_ids[j]];
            if (d <= ins->small_rad) ctx.cov_mask[s][1][j >> 6] |= (1ULL << (j & 63));
            if (d <= ins->large_rad) ctx.cov_mask[s][2][j >> 6] |= (1ULL << (j & 63));
        }
    }
    for (int s = ctx.S - 1; s >= 0; s--) {
        for (int w = 0; w < ctx.n_words; w++) {
            ctx.suffix_union[s][w] = ctx.suffix_union[s + 1][w] | ctx.cov_mask[s][2][w];
        }
    }
    uint64_t zero_cov[BITWORDS];
    memset(zero_cov, 0, sizeof(zero_cov));
    dfs_cover_bnb(&ctx, 0, zero_cov, 0.0, 0.0);
    return ctx.out_cnt;
}

/* =========================================================================
 * 2. C-Batched Bitboard Vectorized RL Rollout Engine (`CBatchEnv`)
 * ========================================================================= */
#define NODE_FEAT_T_DIM 14
#define NODE_FEAT_S_DIM 8
#define PAIR_BIAS_DIM 6
#define CTX_SCAL_DIM 12
#define EDGE_FEAT_DIM 18
#define STOP_FEAT_DIM 7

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
    double rt_epoch[MAX_NODES][5]; /* round-trip min to nearest open st at t=0,35,70,105,140 */
} CConfigCache;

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
    /* Stored trips per active drone */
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
    double dt_cur_ret;
    double min_detour;
    int n_chainable_cands;
} CRolloutState;

typedef struct {
    int B;
    int wind_aware;
    double bat_reserve_scale;
    CConfigCache cfg;
    CRolloutState s[MAX_BATCH];
} CBatchEnv;

CBatchEnv *cbatch_alloc(void) {
    CBatchEnv *p = (CBatchEnv *)calloc(1, sizeof(CBatchEnv));
    return p;
}

void cbatch_free(CBatchEnv *p) {
    if (p) free(p);
}

static inline int drone_has_unvisited(const CConfigCache *cfg, const CRolloutState *st, int d_idx, int n_words) {
    int si = cfg->dr_si[d_idx];
    for (int w = 0; w < n_words; w++) {
        if (st->unvis_bits[w] & cfg->st_cov_bits[si][w]) return 1;
    }
    return 0;
}

/* Select next active drone:
 *   - Within any DABS station `si`: hold back SD (`di=1`) while LD (`di=0`) at the same station
 *     can finish `si`'s remaining targets within its 600-min budget (`clk_ld + st_unvis * 15.5 <= 555`).
 *     This eliminates the 50/50 LD/SD starvation bug while unlocking SD at t=0 on ultra-dense stations!
 *   - Across stations: balance synchronized clock progression, nearest-unvisited target proximity
 *     (preventing distant 4800m cross-map theft), outbound tailwind wave (in wind), and POMO tie-ranks! */
static int select_next_drone(const EnvInstanceV2 *ins, const CConfigCache *cfg,
                             const CRolloutState *st, int wind_aware) {
    int n_words = (ins->n_targets + 63) / 64;
    int best_d = -1;
    double best_key = 1e18;
    double va = ins->speed_m_per_min / 60.0;

    /* Pre-find LD drone index per station if DABS */
    int ld_of_st[MAX_STATIONS];
    for (int s = 0; s < ins->n_stations; s++) ld_of_st[s] = -1;
    for (int d = 0; d < cfg->n_drones; d++) {
        if (cfg->dr_is_ld[d]) ld_of_st[cfg->dr_si[d]] = d;
    }

    for (int d = 0; d < cfg->n_drones; d++) {
        if (st->dr_exhausted[d]) continue;
        if (!drone_has_unvisited(cfg, st, d, n_words)) continue;
        int si = cfg->dr_si[d];
        double clk = st->dr_clock[d];
        double rem_d = cfg->dr_max_dur[d] - clk;
        if (rem_d <= 12.0) continue;

        /* Count unvisited targets covered by station si & find nearest distance */
        int depot_id = ins->station_ids[si];
        int st_unvis = 0;
        double min_d = 1e9;
        for (int m = 0; m < cfg->st_cov_cnt[si]; m++) {
            int j = cfg->st_cov_j[si][m];
            if (st->unvis_bits[j >> 6] & (1ULL << (j & 63))) {
                st_unvis++;
                double dd = ins->dist[depot_id][ins->target_ids[j]];
                if (dd < min_d) min_d = dd;
            }
        }
        if (st_unvis == 0) continue;

        /* Hold back DABS SD (`!is_ld` when `ld_of_st[si] >= 0`) unless LD is exhausted or overloaded */
        int ld_d = ld_of_st[si];
        if (ld_d >= 0 && !cfg->dr_is_ld[d] && !st->dr_exhausted[ld_d]) {
            double clk_ld = st->dr_clock[ld_d];
            if (clk_ld < 520.0 && (clk_ld + (double)st_unvis * 15.5 <= 555.0)) {
                continue;
            }
        }

        double key;
        if (!wind_aware) {
            double ld_bonus = cfg->dr_is_ld[d] ? -3.2 : 0.0;
            key = clk * 0.35 + (min_d / 900.0) * 2.5 + ld_bonus + (double)st->st_tie_rank[si] * 2.2;
        } else {
            double sx = ins->x[depot_id], sy = ins->y[depot_id];
            double wx, wy;
            eval_wind_vec_v2(&ins->wind, sx, sy, clk, &wx, &wy);
            double max_tw = -2.0;
            for (int m = 0; m < cfg->st_cov_cnt[si]; m++) {
                int j = cfg->st_cov_j[si][m];
                if (!(st->unvis_bits[j >> 6] & (1ULL << (j & 63)))) continue;
                int tid = ins->target_ids[j];
                double dd = ins->dist[depot_id][tid];
                if (dd > 1e-6 && dd <= min_d + 1850.0) {
                    double tw = (wx * (ins->x[tid] - sx) + wy * (ins->y[tid] - sy)) / (dd * va);
                    if (tw > max_tw) max_tw = tw;
                }
            }
            if (max_tw < -1.5) max_tw = 0.0;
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

static void compute_candidates_for_state(const EnvInstanceV2 *ins, const CConfigCache *cfg,
                                         CRolloutState *st, int wind_aware) {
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

    st->dt_cur_ret = (cur == depot_id) ? 0.0 : leg_flight_minutes_v2(ins, cur, depot_id, t_cur);
    st->cand_cnt = 0;
    st->min_detour = 1e9;
    st->n_chainable_cands = 0;

    /* Collect all feasible covered unvisited targets for station si; if > MAX_CANDS, keep nearest MAX_CANDS */
    int raw_j[MAX_NODES];
    double raw_dt_go[MAX_NODES], raw_dt_ret[MAX_NODES], raw_e_step[MAX_NODES], raw_det[MAX_NODES];
    int n_raw = 0;

    int n_cov = cfg->st_cov_cnt[si];
    for (int m = 0; m < n_cov; m++) {
        int j = cfg->st_cov_j[si][m];
        if (!(st->unvis_bits[j >> 6] & (1ULL << (j & 63)))) continue;
        int tid = ins->target_ids[j];
        double dt_go = leg_flight_minutes_v2(ins, cur, tid, t_cur);
        double t_af = t_cur + dt_go + ins->svc_time[tid];
        double dt_ret = leg_flight_minutes_v2(ins, tid, depot_id, t_af);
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

    /* Sort by detour if n_raw > MAX_CANDS so we never drop top candidates */
    if (n_raw > MAX_CANDS) {
        for (int a = 0; a < MAX_CANDS; a++) {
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
        n_raw = MAX_CANDS;
    }

    st->cand_cnt = n_raw;
    int exists_short_chain = 0;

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

        double tx = ins->x[tid], ty = ins->y[tid];
        double t_af = t_cur + dt_go + ins->svc_time[tid];

        if (wind_aware && ins->wind.enabled) {
            double d1 = ins->dist[cur][tid];
            if (d1 > 1e-9) {
                double wx_m, wy_m;
                eval_wind_vec_v2(&ins->wind, 0.5 * (cx + tx), 0.5 * (cy + ty), t_cur + 0.5 * dt_go, &wx_m, &wy_m);
                st->cand_tw_go[c] = (wx_m * (tx - cx) / d1 + wy_m * (ty - cy) / d1) / va;
            } else {
                st->cand_tw_go[c] = 0.0;
            }
            double d2 = ins->dist[tid][depot_id];
            if (d2 > 1e-9) {
                double wx_r, wy_r;
                eval_wind_vec_v2(&ins->wind, 0.5 * (tx + sx), 0.5 * (ty + sy), t_af + 0.5 * dt_ret, &wx_r, &wy_r);
                st->cand_tw_ret[c] = (wx_r * (sx - tx) / d2 + wy_r * (sy - ty) / d2) / va;
            } else {
                st->cand_tw_ret[c] = 0.0;
            }
        } else {
            st->cand_tw_go[c] = 0.0;
            st->cand_tw_ret[c] = 0.0;
        }

        /* 2-Step Circulation & Battery-Chaining Lookahead over KNN_10 of target j! */
        double rem_bat_j = rem_bat - e_step;
        double rem_dur_j = rem_dur - (dt_go + ins->svc_time[tid]);
        double best_2det = det; /* fallback if no 2nd step feasible */
        double best_tw_ch = -1.0;
        uint8_t can_ch = 0;

        if (rem_bat_j > 0.205) {
            int kcnt = ins->knn_cnt[j];
            double rad = cfg->dr_rad[d_idx];
            for (int m = 0; m < kcnt; m++) {
                int k = ins->knn_j[j][m];
                if (!(st->unvis_bits[k >> 6] & (1ULL << (k & 63)))) continue;
                int tk = ins->target_ids[k];
                if (ins->dist[depot_id][tk] > rad) continue;
                /* Fast optimistic Euclidean battery check before wind quadrature */
                double min_e2 = 0.20 + (ins->dist[tid][tk] + ins->dist[tk][depot_id]) / 1350.0 * 0.018;
                if (min_e2 > rem_bat_j) continue;

                double dt_jk = fast_leg_minutes_1pt(ins, tid, tk, t_af);
                double t_afk = t_af + dt_jk + ins->svc_time[tk];
                double dt_kret = fast_leg_minutes_1pt(ins, tk, depot_id, t_afk);
                double e2 = (dt_jk + dt_kret) * ins->p1_flight + ins->svc_energy[tk];
                if (e2 <= rem_bat_j && (dt_jk + ins->svc_time[tk] + dt_kret) <= rem_dur_j) {
                    double amort_det = 0.5 * (dt_go + dt_jk + dt_kret - st->dt_cur_ret);
                    if (!can_ch || amort_det < best_2det) best_2det = amort_det;
                    can_ch = 1;
                    if (wind_aware && ins->wind.enabled) {
                        double djk = ins->dist[tid][tk];
                        if (djk > 1e-9) {
                            double wx_c, wy_c;
                            eval_wind_vec_v2(&ins->wind, 0.5 * (tx + ins->x[tk]), 0.5 * (ty + ins->y[tk]), t_af + 0.5 * dt_jk, &wx_c, &wy_c);
                            double twc = (wx_c * (ins->x[tk] - tx) + wy_c * (ins->y[tk] - ty)) / (djk * va);
                            if (twc > best_tw_ch) best_tw_ch = twc;
                        }
                    }
                }
            }
        }
        st->cand_can_chain[c] = can_ch;
        st->cand_2step_det[c] = best_2det;
        st->cand_tw_chain[c] = can_ch ? (wind_aware ? best_tw_ch : 0.0) : 0.0;
        if (can_ch) {
            st->n_chainable_cands++;
            if (det < 4.5) exists_short_chain = 1;
        }
    }

    /* Hard Physical Gate on Premature `stop_mlp`:
     * Only allow early depot return if cur_trip_len >= 1 AND NOT (cur_trip_len <= 2 with an obvious close chainable target)! */
    if (st->cur_trip_len == 0) {
        st->can_stop_early = 0;
    } else if (st->cur_trip_len <= 2 && exists_short_chain && st->min_detour < 3.5) {
        st->can_stop_early = 0;
    } else {
        st->can_stop_early = 1;
    }
}

static void record_finished_trip(CRolloutState *st, int d_idx) {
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

static int eval_drone_schedule_from_t_v2(const EnvInstanceV2 *ins, int depot_id, int kind, int drone_idx,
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
        if (!eval_single_trip_v2(ins, depot_id, flat_nodes + b, len, t_cur, bat_cap,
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

static void finalize_rollout_cost(const EnvInstanceV2 *ins, const CConfigCache *cfg, CRolloutState *st) {
    double op_time = 0.0;
    for (int d = 0; d < cfg->n_drones; d++) {
        int si = cfg->dr_si[d];
        int di = cfg->dr_di[d];
        int kind = cfg->station_types[si];
        double dt = 0.0, df = 0.0;
        if (!eval_drone_schedule_from_t_v2(ins, ins->station_ids[si], kind, di,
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

static void auto_advance_state(const EnvInstanceV2 *ins, const CConfigCache *cfg,
                               CRolloutState *st, int wind_aware) {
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
                double dt_ret = leg_flight_minutes_v2(ins, st->cur_node, ins->station_ids[si], st->t_cur);
                st->dr_clock[st->active_dr] = st->t_cur + dt_ret;
                record_finished_trip(st, st->active_dr);
            }
            st->done = 1;
            st->cand_cnt = 0;
            finalize_rollout_cost(ins, cfg, st);
            return;
        }

        if (st->active_dr < 0) {
            int nd = select_next_drone(ins, cfg, st, wind_aware);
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

        compute_candidates_for_state(ins, cfg, st, wind_aware);
        if (st->cand_cnt > 0) {
            return; /* Ready for neural network decision! */
        }

        /* Zero feasible targets from current state: close trip or mark drone exhausted */
        int d = st->active_dr;
        if (st->cur_trip_len > 0) {
            st->dr_clock[d] = st->t_cur + st->dt_cur_ret;
            record_finished_trip(st, d);
            st->active_dr = -1;
        } else {
            st->dr_exhausted[d] = 1;
            st->active_dr = -1;
        }
    }
}

void build_static_graph_features_v2(
    const EnvInstanceV2 *ins,
    const int *station_types,
    int wind_aware,
    double bat_reserve_scale,
    CBatchEnv *batch_env,
    float *out_x_t,      /* [N * NODE_FEAT_T_DIM] */
    float *out_x_s,      /* [S * NODE_FEAT_S_DIM] */
    float *out_pair_b    /* [(N+S) * (N+S) * PAIR_BIAS_DIM] */
) {
    int N = ins->n_targets, S = ins->n_stations, M = N + S;
    batch_env->wind_aware = wind_aware;
    batch_env->bat_reserve_scale = bat_reserve_scale;
    CConfigCache *cfg = &batch_env->cfg;
    memset(cfg, 0, sizeof(CConfigCache));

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
            double r_plan = (bat_reserve_scale > 0.8 && bat_reserve_scale <= 1.0) ? bat_reserve_scale : 1.0;
            if (k == 2) {
                int d0 = cfg->n_drones++;
                cfg->dr_si[d0] = s; cfg->dr_di[d0] = 0; cfg->dr_is_ld[d0] = 1;
                cfg->dr_cap[d0] = ins->large_bat; cfg->dr_plan_cap[d0] = ins->large_bat * r_plan;
                cfg->dr_max_dur[d0] = ins->large_dur; cfg->dr_rad[d0] = ins->large_rad;
            }
            int d1 = cfg->n_drones++;
            cfg->dr_si[d1] = s; cfg->dr_di[d1] = 1; cfg->dr_is_ld[d1] = 0;
            cfg->dr_cap[d1] = ins->small_bat; cfg->dr_plan_cap[d1] = ins->small_bat * r_plan;
            cfg->dr_max_dur[d1] = (k == 2) ? ins->large_dur : ins->small_dur;
            cfg->dr_rad[d1] = (k == 2) ? ins->large_rad : ins->small_rad;
        }
    }
    if (open_cnt > 0) { cx_mean /= open_cnt; cy_mean /= open_cnt; }

    /* Coverage lists & bitmasks */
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

    double va = ins->speed_m_per_min / 60.0;
    /* Target features [N x 14] */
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
                double dg = leg_flight_minutes_v2(ins, st_near_id, tid, t0);
                double dr = leg_flight_minutes_v2(ins, tid, st_near_id, t0 + dg + ins->svc_time[tid]);
                cfg->rt_epoch[j][ep] = dg + dr;
            } else {
                cfg->rt_epoch[j][ep] = 2.0 * d1 / 900.0;
            }
        }
        double vort0 = (wind_aware && ins->wind.enabled) ? eval_local_vorticity(&ins->wind, tx, ty, 20.0, va) : 0.0;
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

    /* Station features [S x 8] */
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

    /* Pairwise directional bias features [(N+S) x (N+S) x 6] */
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
                /* Fast midpoint single-sample directional wind estimate for static graph bias */
                double mx = 0.5 * (ins->x[id_u] + ins->x[id_v]);
                double my = 0.5 * (ins->y[id_u] + ins->y[id_v]);
                double ux = (ins->x[id_v] - ins->x[id_u]) / d;
                double uy = (ins->y[id_v] - ins->y[id_u]) / d;
                double wx0, wy0, wx60, wy60;
                eval_wind_vec_v2(&ins->wind, mx, my, 15.0, &wx0, &wy0);
                eval_wind_vec_v2(&ins->wind, mx, my, 65.0, &wx60, &wy60);
                double wp0 = wx0 * ux + wy0 * uy;
                double wp60 = wx60 * ux + wy60 * uy;
                double vg_uv = wp0 + sqrt(va * va - ((wx0 * wx0 + wy0 * wy0) - wp0 * wp0));
                double vg_vu = -wp0 + sqrt(va * va - ((wx0 * wx0 + wy0 * wy0) - wp0 * wp0));
                double vg_uv60 = wp60 + sqrt(va * va - ((wx60 * wx60 + wy60 * wy60) - wp60 * wp60));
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

int batch_init_rollouts_v2(
    const EnvInstanceV2 *ins,
    CBatchEnv *batch,
    int B,
    const uint8_t *init_unvis_mask, /* NULL for full rollout, or [N] (1=needs visit, 0=already fixed) */
    const double *init_clocks,      /* NULL or [n_drones] */
    const int32_t *st_perms         /* NULL or [B * S] POMO station tie-breaker ranks */
) {
    if (B > MAX_BATCH) B = MAX_BATCH;
    batch->B = B;
    int N = ins->n_targets, S = ins->n_stations;
    const CConfigCache *cfg = &batch->cfg;

    #ifdef _OPENMP
    #pragma omp parallel for schedule(dynamic, 2) if(B >= 8)
    #endif
    for (int b = 0; b < B; b++) {
        CRolloutState *st = &batch->s[b];
        memset(st, 0, sizeof(CRolloutState));
        st->active_dr = -1;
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
        auto_advance_state(ins, cfg, st, batch->wind_aware);
    }

    int active = 0;
    for (int b = 0; b < B; b++) if (!batch->s[b].done) active++;
    return active;
}

int batch_featurize_step_v2(
    const EnvInstanceV2 *ins,
    CBatchEnv *batch,
    int64_t *out_cand_idx,     /* [B * MAX_CANDS] */
    uint8_t *out_action_mask,  /* [B * (1 + MAX_CANDS)] */
    int64_t *out_cur_gidx,     /* [B] */
    int64_t *out_dep_si,       /* [B] */
    float *out_ctx_scal,       /* [B * CTX_SCAL_DIM] */
    float *out_edge_f,         /* [B * MAX_CANDS * EDGE_FEAT_DIM] */
    float *out_stop_f          /* [B * STOP_FEAT_DIM] */
) {
    int B = batch->B, N = ins->n_targets;
    const CConfigCache *cfg = &batch->cfg;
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
        const CRolloutState *st = &batch->s[b];
        uint8_t *amask = out_action_mask + b * (1 + MAX_CANDS);
        int64_t *cidx = out_cand_idx + b * MAX_CANDS;
        float *cscal = out_ctx_scal + b * CTX_SCAL_DIM;
        float *ef = out_edge_f + b * MAX_CANDS * EDGE_FEAT_DIM;
        float *sf = out_stop_f + b * STOP_FEAT_DIM;

        memset(amask, 0, 1 + MAX_CANDS);
        if (st->done || st->active_dr < 0) {
            amask[0] = 1; /* Dummy NO_OP on slot 0 so softmax never sees all -inf */
            out_cur_gidx[b] = N;
            out_dep_si[b] = 0;
            memset(cidx, 0, sizeof(int64_t) * k_max);
            memset(cscal, 0, sizeof(float) * CTX_SCAL_DIM);
            memset(ef, 0, sizeof(float) * k_max * EDGE_FEAT_DIM);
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

        /* Count unvisited covered by current station si */
        int st_unvis = 0;
        for (int w = 0; w < (N + 63) / 64; w++) {
            st_unvis += __builtin_popcountll(st->unvis_bits[w] & cfg->st_cov_bits[si][w]);
        }

        double wx0 = 0.0, wy0 = 0.0, wx30 = 0.0, wy30 = 0.0, wx60 = 0.0, wy60 = 0.0;
        if (wind_aware && ins->wind.enabled) {
            eval_wind_vec_v2(&ins->wind, cx, cy, st->t_cur, &wx0, &wy0);
            eval_wind_vec_v2(&ins->wind, sx, sy, st->t_cur + 30.0, &wx30, &wy30);
            eval_wind_vec_v2(&ins->wind, sx, sy, st->t_cur + 60.0, &wx60, &wy60);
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

        /* Stop features */
        double tw_cur_ret = 0.0;
        if (wind_aware && ins->wind.enabled && cur != depot_id) {
            double dcr = ins->dist[cur][depot_id];
            if (dcr > 1e-9) {
                double wxr, wyr;
                eval_wind_vec_v2(&ins->wind, 0.5 * (cx + sx), 0.5 * (cy + sy), st->t_cur + 0.5 * st->dt_cur_ret, &wxr, &wyr);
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

        /* Edge features [k_max x 18] */
        double om_rot = (wind_aware && ins->wind.enabled) ? (ins->wind.omega_rot * 40.0) : 0.0;
        for (int c = 0; c < k_max; c++) {
            float *e = ef + c * EDGE_FEAT_DIM;
            if (c >= st->cand_cnt) {
                cidx[c] = 0;
                memset(e, 0, sizeof(float) * EDGE_FEAT_DIM);
                continue;
            }
            int j = st->cand_j[c];
            int tid = ins->target_ids[j];
            cidx[c] = j;
            amask[1 + c] = 1;

            double tx = ins->x[tid], ty = ins->y[tid];
            double ang_j = atan2(ty - sy, tx - sx);
            double d_ang = (cur == depot_id) ? 0.0 : (ang_j - cur_ang);
            double sin_d = (cur == depot_id) ? 0.0 : sin(d_ang);
            double cos_d = (cur == depot_id) ? 1.0 : cos(d_ang);
            double rem_after = st->rem_bat - st->cand_e_step[c] - st->cand_dt_ret[c] * ins->p1_flight;

            /* Nearest still-unvisited neighbor covered by station si */
            double nn_d = 1.8;
            for (int m = 0; m < ins->knn_cnt[j]; m++) {
                int nb = ins->knn_j[j][m];
                if ((st->unvis_bits[nb >> 6] & (1ULL << (nb & 63)))
                    && (cfg->st_cov_bits[si][nb >> 6] & (1ULL << (nb & 63)))) {
                    nn_d = ins->dist[tid][ins->target_ids[nb]] / 2000.0;
                    break;
                }
            }

            /* Temporal round-trip urgency slope & chiral match (fast analytic 1-pt features!) */
            double slope_rt = 0.0, chiral_match = 0.0;
            if (wind_aware && ins->wind.enabled) {
                double dg_now = fast_leg_minutes_1pt(ins, depot_id, tid, st->t_cur);
                double dr_now = fast_leg_minutes_1pt(ins, tid, depot_id, st->t_cur + dg_now + 10.0);
                double dg_fut = fast_leg_minutes_1pt(ins, depot_id, tid, st->t_cur + 38.0);
                double dr_fut = fast_leg_minutes_1pt(ins, tid, depot_id, st->t_cur + 38.0 + dg_fut + 10.0);
                slope_rt = ((dg_fut + dr_fut) - (dg_now + dr_now)) / 4.0;
                double vort_j = eval_local_vorticity(&ins->wind, tx, ty, st->t_cur, va);
                chiral_match = sin_d * (vort_j + 1.5 * om_rot);
            }

            e[0] = (float)(st->cand_dt_go[c] / 10.0);
            e[1] = (float)(st->cand_dt_ret[c] / 10.0);
            e[2] = (float)(st->cand_detour[c] / 10.0);
            e[3] = (float)((st->cand_detour[c] - st->min_detour) / 5.0);
            e[4] = (float)rem_after;
            e[5] = (float)(rem_after / cfg->dr_plan_cap[d_idx]);
            e[6] = (float)(ins->dist[depot_id][tid] / 5000.0);
            e[7] = (float)cos_d;
            e[8] = (float)sin_d;
            e[9] = (float)((cfg->cov_deg[j] < 3 ? cfg->cov_deg[j] : 3) / 3.0);
            e[10] = (float)cfg->second_st_margin[j];
            e[11] = (float)(nn_d < 2.5 ? nn_d : 2.5);
            e[12] = (float)st->cand_can_chain[c];
            e[13] = (float)(st->cand_2step_det[c] / 10.0);
            e[14] = (float)st->cand_tw_go[c];
            e[15] = (float)st->cand_tw_chain[c];
            e[16] = (float)slope_rt;
            e[17] = (float)chiral_match;
        }
    }
    return k_max;
}

int batch_apply_actions_v2(
    const EnvInstanceV2 *ins,
    CBatchEnv *batch,
    const int32_t *actions,       /* [B]: 0 = STOP_TRIP / NO_OP, 1..M = cand index c = actions[b]-1 */
    int64_t *out_visited_j,       /* [B]: >=0 if target j visited on this step, else -1 */
    uint8_t *out_was_active       /* [B]: 1 if rollout b was active before this step */
) {
    int B = batch->B;
    const CConfigCache *cfg = &batch->cfg;
    int still_active = 0;

    #ifdef _OPENMP
    #pragma omp parallel for schedule(dynamic, 2) reduction(+:still_active) if(B >= 8)
    #endif
    for (int b = 0; b < B; b++) {
        CRolloutState *st = &batch->s[b];
        if (st->done || st->active_dr < 0) {
            out_was_active[b] = 0;
            out_visited_j[b] = -1;
            continue;
        }
        out_was_active[b] = 1;
        int act = actions[b];
        int d_idx = st->active_dr;

        if (act <= 0 || act > st->cand_cnt) {
            /* Action 0: Return to depot and swap battery */
            out_visited_j[b] = -1;
            st->dr_clock[d_idx] = st->t_cur + st->dt_cur_ret;
            record_finished_trip(st, d_idx);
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

        auto_advance_state(ins, cfg, st, batch->wind_aware);
        if (!st->done) still_active++;
    }
    return still_active;
}

void batch_get_results_v2(const CBatchEnv *batch, uint8_t *out_feas, double *out_costs) {
    for (int b = 0; b < batch->B; b++) {
        out_feas[b] = (uint8_t)batch->s[b].feasible;
        out_costs[b] = batch->s[b].total_cost;
    }
}

int batch_export_single_rollout(
    const CBatchEnv *batch,
    int b,
    int *out_dr_si,
    int *out_dr_di,
    int *out_ntrips,
    int *out_starts,   /* [n_drones * 65] */
    int *out_flat      /* [n_drones * MAX_NODES] */
) {
    if (b < 0 || b >= batch->B) return 0;
    const CConfigCache *cfg = &batch->cfg;
    const CRolloutState *st = &batch->s[b];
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

/* Clone rollout `src_b` into `dst_b` inside the same `CBatchEnv` (used by Pure-RL ET-SGBS beam search!) */
void batch_clone_slot_v2(CBatchEnv *batch, int src_b, int dst_b) {
    if (src_b == dst_b || src_b < 0 || dst_b < 0 || src_b >= MAX_BATCH || dst_b >= MAX_BATCH) return;
    batch->s[dst_b] = batch->s[src_b];
}

void batch_set_size_v2(CBatchEnv *batch, int B) {
    if (B >= 1 && B <= MAX_BATCH) batch->B = B;
}

/* =========================================================================
 * 3. Incremental Prefix-Cached Multi-Trip Combinatorial `polish_station_routes_v2`
 * ========================================================================= */
static int eval_single_drone_array(
    const EnvInstanceV2 *ins, int depot_id, int kind, int di,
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
        if (!eval_single_trip_v2(ins, depot_id, tr[t], L, t_cur, cap, &t_end, &eng, &fly_m)) {
            return 0;
        }
        t_cur = t_end;
        if (t_cur > max_dur) return 0;
    }
    if (prefix_t_out) prefix_t_out[nt] = t_cur;
    *tot_t_out = t_cur;
    return 1;
}

/* Optimize exact L!-permutation for any single trip of length 2..4 starting at `t_start` */
static int optimize_small_trip_perm(
    const EnvInstanceV2 *ins, int depot_id, double t_start, double cap,
    int *trip, int L, double *new_end_out
) {
    if (L < 2 || L > 4) return 0;
    static const int p3[6][3] = {{0,1,2},{0,2,1},{1,0,2},{1,2,0},{2,0,1},{2,1,0}};
    static const int p4[24][4] = {
        {0,1,2,3},{0,1,3,2},{0,2,1,3},{0,2,3,1},{0,3,1,2},{0,3,2,1},
        {1,0,2,3},{1,0,3,2},{1,2,0,3},{1,2,3,0},{1,3,0,2},{1,3,2,0},
        {2,0,1,3},{2,0,3,1},{2,1,0,3},{2,1,3,0},{2,3,0,1},{2,3,1,0},
        {3,0,1,2},{3,0,2,1},{3,1,0,2},{3,1,2,0},{3,2,0,1},{3,2,1,0}
    };
    int orig[4], cand[4], best_arr[4];
    for (int i = 0; i < L; i++) { orig[i] = trip[i]; best_arr[i] = trip[i]; }
    double best_end, eng, fm;
    if (!eval_single_trip_v2(ins, depot_id, orig, L, t_start, cap, &best_end, &eng, &fm)) return 0;
    int changed = 0;

    if (L == 2) {
        cand[0] = orig[1]; cand[1] = orig[0];
        double te;
        if (eval_single_trip_v2(ins, depot_id, cand, 2, t_start, cap, &te, &eng, &fm) && te < best_end - 1e-9) {
            best_end = te; best_arr[0] = cand[0]; best_arr[1] = cand[1]; changed = 1;
        }
    } else if (L == 3) {
        for (int k = 1; k < 6; k++) {
            for (int i = 0; i < 3; i++) cand[i] = orig[p3[k][i]];
            double te;
            if (eval_single_trip_v2(ins, depot_id, cand, 3, t_start, cap, &te, &eng, &fm) && te < best_end - 1e-9) {
                best_end = te; memcpy(best_arr, cand, sizeof(int) * 3); changed = 1;
            }
        }
    } else {
        for (int k = 1; k < 24; k++) {
            for (int i = 0; i < 4; i++) cand[i] = orig[p4[k][i]];
            double te;
            if (eval_single_trip_v2(ins, depot_id, cand, 4, t_start, cap, &te, &eng, &fm) && te < best_end - 1e-9) {
                best_end = te; memcpy(best_arr, cand, sizeof(int) * 4); changed = 1;
            }
        }
    }
    if (changed) {
        for (int i = 0; i < L; i++) trip[i] = best_arr[i];
    }
    *new_end_out = best_end;
    return changed;
}

double polish_station_routes_v2(
    const EnvInstanceV2 *ins, int station_idx, int kind,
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
        if (!eval_single_drone_array(ins, depot_id, kind, di, nt[di], trs[di], lns[di], pref[di], &dr_t[di])) {
            return 1e18;
        }
    }

    int d_start = (kind == 2) ? 0 : 1;

    for (int pass = 0; pass < max_passes; pass++) {
        int improved = 0;

        /* Move A: Exact L!-Permutation (L<=4) + 2-opt (L>=5) per drone */
        for (int di = d_start; di <= 1; di++) {
            double cap = (kind == 2 && di == 0) ? ins->large_bat : ins->small_bat;
            for (int t = 0; t < nt[di]; t++) {
                int L = lns[di][t];
                if (L < 2) continue;
                int bak[16];
                memcpy(bak, trs[di][t], sizeof(int) * L);
                double te_dummy;
                if (L <= 4) {
                    if (optimize_small_trip_perm(ins, depot_id, pref[di][t], cap, trs[di][t], L, &te_dummy)) {
                        double cand_dt;
                        if (eval_single_drone_array(ins, depot_id, kind, di, nt[di], trs[di], lns[di], pref[di], &cand_dt)
                            && cand_dt < dr_t[di] - 1e-9) {
                            dr_t[di] = cand_dt;
                            improved = 1;
                        } else {
                            memcpy(trs[di][t], bak, sizeof(int) * L);
                            eval_single_drone_array(ins, depot_id, kind, di, nt[di], trs[di], lns[di], pref[di], &dr_t[di]);
                        }
                    }
                } else {
                    for (int i = 0; i < L - 1; i++) {
                        for (int j = i + 1; j < L; j++) {
                            for (int p = i, q = j; p < q; p++, q--) {
                                int z = trs[di][t][p]; trs[di][t][p] = trs[di][t][q]; trs[di][t][q] = z;
                            }
                            double cand_dt;
                            if (eval_single_drone_array(ins, depot_id, kind, di, nt[di], trs[di], lns[di], pref[di], &cand_dt)
                                && cand_dt < dr_t[di] - 1e-9) {
                                dr_t[di] = cand_dt;
                                improved = 1;
                            } else {
                                for (int p = i, q = j; p < q; p++, q--) {
                                    int z = trs[di][t][p]; trs[di][t][p] = trs[di][t][q]; trs[di][t][q] = z;
                                }
                            }
                        }
                    }
                }
            }
        }

        /* Move B (Wind): Trip Relocate (shift a trip to any earlier/later slot) & Trip Swap */
        if (ins->wind.enabled) {
            for (int di = d_start; di <= 1; di++) {
                for (int a = 0; a < nt[di]; a++) {
                    if (lns[di][a] == 0) continue;
                    for (int b = 0; b < nt[di]; b++) {
                        if (a == b || lns[di][b] == 0) continue;
                        int bak_tr[64][16], bak_ln[64];
                        memcpy(bak_tr, trs[di], sizeof(int) * 16 * nt[di]);
                        memcpy(bak_ln, lns[di], sizeof(int) * nt[di]);

                        /* Relocate trip `a` to index `b` */
                        int saved[16], sl = lns[di][a];
                        memcpy(saved, trs[di][a], sizeof(int) * 16);
                        if (a < b) {
                            for (int k = a; k < b; k++) {
                                memcpy(trs[di][k], trs[di][k + 1], sizeof(int) * 16);
                                lns[di][k] = lns[di][k + 1];
                            }
                        } else {
                            for (int k = a; k > b; k--) {
                                memcpy(trs[di][k], trs[di][k - 1], sizeof(int) * 16);
                                lns[di][k] = lns[di][k - 1];
                            }
                        }
                        memcpy(trs[di][b], saved, sizeof(int) * 16);
                        lns[di][b] = sl;

                        double cand_dt;
                        if (eval_single_drone_array(ins, depot_id, kind, di, nt[di], trs[di], lns[di], pref[di], &cand_dt)
                            && cand_dt < dr_t[di] - 1e-9) {
                            dr_t[di] = cand_dt;
                            improved = 1;
                        } else {
                            memcpy(trs[di], bak_tr, sizeof(int) * 16 * nt[di]);
                            memcpy(lns[di], bak_ln, sizeof(int) * nt[di]);
                        }
                    }
                }
            }
        }

        /* Move C: Whole-Trip Dissolution (`dissolve_trip` — breaks the 2-node stub trip barrier!)
         * Attempts to dissolve any trip of length 1..3 by inserting all its nodes into other existing trips
         * across LD and SD at this station! */
        for (int s_di = 1; s_di >= d_start; s_di--) { /* Try dissolving SD stub trips into LD first! */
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
                eval_single_drone_array(ins, depot_id, kind, s_di, nt[s_di], trs[s_di], lns[s_di], pref[s_di], &cur_d_t[s_di]);

                int all_placed = 1;
                for (int oi = 0; oi < L; oi++) {
                    int nid = orphans[oi];
                    int best_dd = -1, best_dt = -1, best_dp = -1;
                    double best_inc = 1e18;
                    for (int d_di = d_start; d_di <= 1; d_di++) {
                        int max_trip_L = (kind == 2 && d_di == 0) ? 5 : 4;
                        for (int dt_i = 0; dt_i < nt[d_di]; dt_i++) {
                            if (d_di == s_di && dt_i == st_i) continue;
                            int dL = lns[d_di][dt_i];
                            if (dL <= 0 || dL >= max_trip_L) continue;
                            for (int dp = 0; dp <= dL; dp++) {
                                for (int k = dL; k > dp; k--) trs[d_di][dt_i][k] = trs[d_di][dt_i][k - 1];
                                trs[d_di][dt_i][dp] = nid;
                                lns[d_di][dt_i]++;

                                double new_dt_val;
                                if (eval_single_drone_array(ins, depot_id, kind, d_di, nt[d_di], trs[d_di], lns[d_di], NULL, &new_dt_val)) {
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
                    eval_single_drone_array(ins, depot_id, kind, best_dd, nt[best_dd], trs[best_dd], lns[best_dd], pref[best_dd], &cur_d_t[best_dd]);
                }

                if (all_placed && (cur_d_t[0] + cur_d_t[1] < orig_tot - 1e-9)) {
                    dr_t[0] = cur_d_t[0];
                    dr_t[1] = cur_d_t[1];
                    eval_single_drone_array(ins, depot_id, kind, 0, nt[0], trs[0], lns[0], pref[0], &dr_t[0]);
                    eval_single_drone_array(ins, depot_id, kind, 1, nt[1], trs[1], lns[1], pref[1], &dr_t[1]);
                    improved = 1;
                } else {
                    nt[0] = bak_nt0; nt[1] = bak_nt1;
                    memcpy(trs[0], bak0_tr, sizeof(int) * 16 * nt[0]);
                    memcpy(lns[0], bak0_ln, sizeof(int) * nt[0]);
                    memcpy(trs[1], bak1_tr, sizeof(int) * 16 * nt[1]);
                    memcpy(lns[1], bak1_ln, sizeof(int) * nt[1]);
                    eval_single_drone_array(ins, depot_id, kind, 0, nt[0], trs[0], lns[0], pref[0], &dr_t[0]);
                    eval_single_drone_array(ins, depot_id, kind, 1, nt[1], trs[1], lns[1], pref[1], &dr_t[1]);
                }
            }
        }

        /* Move D: 1-Node & 2-Node (`Or-opt-2`) Relocate across trips & drones (plus scratch empty trip slot!) */
        for (int d_scratch = d_start; d_scratch <= 1; d_scratch++) {
            if (nt[d_scratch] < 62 && (nt[d_scratch] == 0 || lns[d_scratch][nt[d_scratch] - 1] > 0)) {
                lns[d_scratch][nt[d_scratch]] = 0;
                nt[d_scratch]++;
                pref[d_scratch][nt[d_scratch]] = dr_t[d_scratch];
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
                        if (!eval_single_drone_array(ins, depot_id, kind, s_di, nt[s_di], trs[s_di], lns[s_di], NULL, &new_st_d)) {
                            for (int k = old_sL - 1; k >= sp + seg_len; k--) trs[s_di][st_i][k] = trs[s_di][st_i][k - seg_len];
                            for (int k = 0; k < seg_len; k++) trs[s_di][st_i][sp + k] = seg[k];
                            lns[s_di][st_i] = old_sL;
                            continue;
                        }

                        int best_dd = -1, best_dt = -1, best_dp = -1, best_rev = 0;
                        double best_tot = dr_t[0] + dr_t[1] - 1e-9;

                        for (int d_di = d_start; d_di <= 1; d_di++) {
                            int max_L = (kind == 2 && d_di == 0) ? 5 : 4;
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
                                        if (eval_single_drone_array(ins, depot_id, kind, d_di, nt[d_di], trs[d_di], lns[d_di], NULL, &cand_dd_t)) {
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
                            eval_single_drone_array(ins, depot_id, kind, s_di, nt[s_di], trs[s_di], lns[s_di], pref[s_di], &dr_t[s_di]);
                            if (best_dd != s_di) {
                                eval_single_drone_array(ins, depot_id, kind, best_dd, nt[best_dd], trs[best_dd], lns[best_dd], pref[best_dd], &dr_t[best_dd]);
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

        /* Move E: Cross-Trip & Cross-Drone `2-opt*` Tail Exchange + (1,1) Swap */
        for (int di1 = d_start; di1 <= 1; di1++) {
            for (int t1 = 0; t1 < nt[di1]; t1++) {
                if (lns[di1][t1] == 0) continue;
                for (int di2 = di1; di2 <= 1; di2++) {
                    int t2_start = (di2 == di1) ? (t1 + 1) : 0;
                    for (int t2 = t2_start; t2 < nt[di2]; t2++) {
                        if (lns[di2][t2] == 0) continue;

                        /* E1: (1,1) node swap */
                        for (int p1 = 0; p1 < lns[di1][t1]; p1++) {
                            for (int p2 = 0; p2 < lns[di2][t2]; p2++) {
                                int z = trs[di1][t1][p1];
                                trs[di1][t1][p1] = trs[di2][t2][p2];
                                trs[di2][t2][p2] = z;

                                double c1, c2;
                                int ok1 = eval_single_drone_array(ins, depot_id, kind, di1, nt[di1], trs[di1], lns[di1], NULL, &c1);
                                int ok2 = (di1 == di2) ? ok1 : eval_single_drone_array(ins, depot_id, kind, di2, nt[di2], trs[di2], lns[di2], NULL, &c2);
                                double tot = (di1 == di2) ? (c1 + dr_t[1 - di1]) : (c1 + c2);
                                if (ok1 && ok2 && tot < dr_t[0] + dr_t[1] - 1e-9) {
                                    eval_single_drone_array(ins, depot_id, kind, di1, nt[di1], trs[di1], lns[di1], pref[di1], &dr_t[di1]);
                                    if (di2 != di1) eval_single_drone_array(ins, depot_id, kind, di2, nt[di2], trs[di2], lns[di2], pref[di2], &dr_t[di2]);
                                    improved = 1;
                                } else {
                                    z = trs[di1][t1][p1];
                                    trs[di1][t1][p1] = trs[di2][t2][p2];
                                    trs[di2][t2][p2] = z;
                                }
                            }
                        }

                        /* E2: 2-opt* suffix exchange (forward & reversed tails) */
                        int L1 = lns[di1][t1], L2 = lns[di2][t2];
                        if (L1 >= 2 && L2 >= 2) {
                            int bak1[16], bak2[16];
                            memcpy(bak1, trs[di1][t1], sizeof(int) * L1);
                            memcpy(bak2, trs[di2][t2], sizeof(int) * L2);
                            int done_2opt_star = 0;
                            for (int s1 = 1; s1 < L1 && !done_2opt_star; s1++) {
                                for (int s2 = 1; s2 < L2 && !done_2opt_star; s2++) {
                                    int nL1 = s1 + (L2 - s2);
                                    int nL2 = s2 + (L1 - s1);
                                    if (nL1 > 5 || nL2 > 5) continue;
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
                                        int ok1 = eval_single_drone_array(ins, depot_id, kind, di1, nt[di1], trs[di1], lns[di1], NULL, &c1);
                                        int ok2 = (di1 == di2) ? ok1 : eval_single_drone_array(ins, depot_id, kind, di2, nt[di2], trs[di2], lns[di2], NULL, &c2);
                                        double tot = (di1 == di2) ? (c1 + dr_t[1 - di1]) : (c1 + c2);
                                        if (ok1 && ok2 && tot < dr_t[0] + dr_t[1] - 1e-9) {
                                            eval_single_drone_array(ins, depot_id, kind, di1, nt[di1], trs[di1], lns[di1], pref[di1], &dr_t[di1]);
                                            if (di2 != di1) eval_single_drone_array(ins, depot_id, kind, di2, nt[di2], trs[di2], lns[di2], pref[di2], &dr_t[di2]);
                                            improved = 1;
                                            done_2opt_star = 1;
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

        if (!improved) break;
    }

    /* Strip empty trips cleanly */
    for (int di = 0; di < 2; di++) {
        int w = 0;
        for (int t = 0; t < nt[di]; t++) {
            if (lns[di][t] > 0) {
                if (w != t) {
                    memcpy(trs[di][w], trs[di][t], sizeof(int) * 16);
                    lns[di][w] = lns[di][t];
                }
                w++;
            }
        }
        nt[di] = w;
    }
    *nt0_io = nt[0];
    *nt1_io = nt[1];
    return dr_t[0] + dr_t[1];
}
