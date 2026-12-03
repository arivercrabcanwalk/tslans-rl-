/*
 * V4.2 H-DRL-ALNS Core Engine, State/Mask Extractor, Semi-MDP Step,
 * Unified Equal-Wall-Clock C Runner & Unit-Test Probes (`native/alns_engine_v4.c`)
 *
 * Strictly C99, zero mutable globals, zero hot-path malloc, zero OpenMP.
 * Compile with: -O3 -ffp-contract=off -fno-fast-math -fPIC -shared
 */

#include "alns_v4_types.h"
#include "alns_physics_v4.h"
#include "alns_ops_dr_v4.h"
#include "alns_ops_loc_v4.h"
#include "alns_actor_c.h"

#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

/* =========================================================================
 * Internal Math & Utility Helpers
 * ========================================================================= */

static inline double v4_clamp_d(double x, double lo, double hi) {
    if (x < lo) return lo;
    if (x > hi) return hi;
    return x;
}

static inline float v4_clamp_f(float x, float lo, float hi) {
    if (x < lo) return lo;
    if (x > hi) return hi;
    return x;
}

static int v4_cmp_dbl(const void *a, const void *b) {
    double da = *(const double *)a;
    double db = *(const double *)b;
    return (da > db) - (da < db);
}

static double v4_sorted_quantile(const double *arr, int n, double q) {
    if (n <= 0) return 0.0;
    if (n == 1) return arr[0];
    double pos = q * (double)(n - 1);
    int lo = (int)floor(pos);
    int hi = (int)ceil(pos);
    if (lo < 0) lo = 0;
    if (hi >= n) hi = n - 1;
    double frac = pos - (double)lo;
    return arr[lo] * (1.0 - frac) + arr[hi] * frac;
}

static int v4_cover_safe_without(const ALNSInstanceV4 *ins, const int *st_types, int rem_s) {
    int S = ins->base.n_stations;
    int nw = ins->n_words;
    uint64_t acc[V4_BITWORDS];
    for (int w = 0; w < nw; w++) acc[w] = 0ULL;
    for (int s = 0; s < S; s++) {
        if (s == rem_s) continue;
        int k = st_types[s];
        if (k <= 0) continue;
        for (int w = 0; w < nw; w++) acc[w] |= ins->cov_mask[s][k][w];
    }
    for (int w = 0; w < nw; w++) {
        if ((acc[w] & ins->all_targets_mask[w]) != ins->all_targets_mask[w]) return 0;
    }
    return 1;
}

static int v4_cover_safe_downgrade(const ALNSInstanceV4 *ins, const int *st_types, int dg_s) {
    if (st_types[dg_s] != 2) return 0;
    int S = ins->base.n_stations;
    int nw = ins->n_words;
    uint64_t acc[V4_BITWORDS];
    for (int w = 0; w < nw; w++) acc[w] = ins->cov_mask[dg_s][1][w];
    for (int s = 0; s < S; s++) {
        if (s == dg_s) continue;
        int k = st_types[s];
        if (k <= 0) continue;
        for (int w = 0; w < nw; w++) acc[w] |= ins->cov_mask[s][k][w];
    }
    for (int w = 0; w < nw; w++) {
        if ((acc[w] & ins->all_targets_mask[w]) != ins->all_targets_mask[w]) return 0;
    }
    return 1;
}

static void v4_sync_summary_fields(ALNSEngineV4 *eng, int finalize_anytime) {
    double auc = (eng->elapsed_ms > 1e-9)
                     ? (eng->best_time_integral / eng->elapsed_ms)
                     : eng->best.total_cost;
    eng->summary.init_cost = eng->init_cost;
    eng->summary.best_cost = eng->best.total_cost;
    eng->summary.best_fixed_cost = eng->best.fixed_cost;
    eng->summary.best_flight_cost = eng->best.flight_time_sum * eng->ins.base.time_cost;
    eng->summary.best_auc_cost = auc;
    eng->summary.elapsed_ms = eng->elapsed_ms;
    eng->summary.infer_total_ms = eng->infer_total_ms;
    if (finalize_anytime) {
        double bud = eng->budget_ms > 1.0 ? eng->budget_ms : 1.0;
        for (int b = 0; b < 10; b++) {
            double thr = 0.1 * (double)(b + 1) * bud;
            if (eng->elapsed_ms < thr) {
                eng->summary.anytime_best[b] = eng->best.total_cost;
            }
        }
    }
}

static void v4_update_anytime_deciles(ALNSEngineV4 *eng, double prev_elapsed, double now_elapsed) {
    double bud = eng->budget_ms > 1.0 ? eng->budget_ms : 1.0;
    for (int b = 0; b < 10; b++) {
        double thr = 0.1 * (double)(b + 1) * bud;
        if (prev_elapsed < thr && now_elapsed >= thr) {
            eng->summary.anytime_best[b] = eng->best.total_cost;
        }
    }
}

/* =========================================================================
 * 1. Engine Lifecycle & Solution Export
 * ========================================================================= */

ALNSEngineV4 *alns_create_v4(const EnvInstanceV4 *raw_ins, uint64_t seed, uint32_t op_mask_flags) {
    if (!raw_ins) return NULL;
    ALNSEngineV4 *eng = (ALNSEngineV4 *)calloc(1, sizeof(ALNSEngineV4));
    if (!eng) return NULL;
    alns_init_instance_v4(&eng->ins, raw_ins);
    alns_reset_v4(eng, seed, 10000.0, 0, op_mask_flags);
    return eng;
}

void alns_destroy_v4(ALNSEngineV4 *eng) {
    free(eng);
}

int alns_reset_v4(ALNSEngineV4 *eng, uint64_t seed, double budget_ms,
                  int max_steps, uint32_t op_mask_flags) {
    if (!eng) return 0;

    alns_rng_seed(eng->rng, seed);
    memset(eng->tabu_hashes, 0, sizeof(eng->tabu_hashes));
    eng->tabu_head = 0;
    eng->tabu_len = 0;
    elite_pool_reset_v4(eng);

    eng->n_removed = 0;
    eng->has_c2_lambda = 0;
    memset(eng->c2_lambda, 0, sizeof(eng->c2_lambda));

    eng->op_mask_flags = op_mask_flags;
    eng->budget_ms = (budget_ms > 1.0) ? budget_ms : 1000.0;
    eng->max_steps = max_steps;
    eng->elapsed_ms = 0.0;
    eng->infer_total_ms = 0.0;
    eng->last_best_ms = 0.0;
    eng->best_time_integral = 0.0;
    eng->step_idx = 0;
    eng->stag_steps = 0;
    eng->steps_since_accept = 0;
    eng->steps_since_loc = 15;
    eng->steps_since_shock = 8;
    eng->steps_since_l1 = 15;
    eng->steps_since_l5 = 15;

    eng->ema_accept = 0.5;
    eng->ema_improve = 0.2;
    eng->ema_newbest = 0.05;
    eng->ema_step_ms = 0.5;
    eng->ema_gain_per_ms = 0.0;
    for (int i = 0; i < 32; i++) eng->ema_op_ms[i] = 0.25;

    memset(eng->hist_ring, 0, sizeof(eng->hist_ring));
    memset(eng->cached_hs, 0, sizeof(eng->cached_hs));
    memset(eng->cached_z_graph, 0, sizeof(eng->cached_z_graph));
    eng->graph_cache_valid = 0;
    memset(eng->beta_res, 0, sizeof(eng->beta_res));
    memset(&eng->summary, 0, sizeof(eng->summary));

    memset(&eng->cur, 0, sizeof(eng->cur));
    double t0 = alns_now_ms();
    if (op_mask_flags & V4_FLAG_INIT_C123) {
        alns_build_constructive_c123_v4(eng, &eng->cur);
        double t1 = alns_now_ms();
        double init_ms = t1 - t0;
        if (init_ms > 0.0) eng->elapsed_ms += init_ms;
    } else {
        alns_build_greedy_v4(eng, &eng->cur);
    }

    eval_full_solution_v4(&eng->ins, &eng->cur);
    int S = eng->ins.base.n_stations;
    for (int s = 0; s < S; s++) {
        eng->cur.dirty_station[s] = (eng->cur.station_types[s] > 0) ? 1 : 0;
    }
    eng->cur.boundary_dirty = 1;

    eng->best = eng->cur;
    eng->cand = eng->cur;

    uint64_t h0 = config_zobrist_hash_v4(&eng->ins, eng->cur.station_types);
    push_config_tabu_v4(eng, h0);
    if (eng->cur.feasible) {
        elite_pool_update_v4(eng, &eng->cur, 1);
    }

    eng->init_cost = eng->cur.total_cost;
    eng->c_scale = eng->init_cost - eng->ins.svc_cost_const;
    if (eng->c_scale < 10.0) eng->c_scale = 10.0;
    eng->prev_phi = 0.0;
    eng->best_time_integral = eng->best.total_cost * eng->elapsed_ms;

    eng->sa_t0 = 0.03 * eng->c_scale;
    eng->sa_temp = eng->sa_t0;
    eng->rrt_slack_tight = 0.015 * eng->c_scale;
    eng->rrt_slack_wide = 0.045 * eng->c_scale;

    for (int b = 0; b < 10; b++) {
        eng->summary.anytime_best[b] = eng->best.total_cost;
    }
    v4_sync_summary_fields(eng, 0);

    return eng->cur.feasible ? 1 : 0;
}

void alns_export_best_v4(const ALNSEngineV4 *eng, int *out_st_types, int *out_ntrips_flat,
                         int *out_tlens_flat, int *out_trips_flat) {
    if (!eng) return;
    int S = eng->ins.base.n_stations;
    const ALNSSolutionV4 *sol = &eng->best;
    for (int s = 0; s < S; s++) {
        if (out_st_types) out_st_types[s] = sol->station_types[s];
        for (int d = 0; d < 2; d++) {
            int sd = s * 2 + d;
            int nt = sol->n_trips[s][d];
            if (nt < 0) nt = 0;
            if (nt > V4_MAX_TRIPS_PER_DRONE) nt = V4_MAX_TRIPS_PER_DRONE;
            if (out_ntrips_flat) out_ntrips_flat[sd] = nt;
            for (int tr = 0; tr < V4_MAX_TRIPS_PER_DRONE; tr++) {
                int len = (tr < nt) ? sol->trip_len[s][d][tr] : 0;
                if (len < 0) len = 0;
                if (len > V4_MAX_TRIP_LEN) len = V4_MAX_TRIP_LEN;
                int t_idx = sd * V4_MAX_TRIPS_PER_DRONE + tr;
                if (out_tlens_flat) out_tlens_flat[t_idx] = len;
                if (out_trips_flat) {
                    int base_off = t_idx * V4_MAX_TRIP_LEN;
                    for (int i = 0; i < len; i++) {
                        out_trips_flat[base_off + i] = sol->trips[s][d][tr][i];
                    }
                    for (int i = len; i < V4_MAX_TRIP_LEN; i++) {
                        out_trips_flat[base_off + i] = -1;
                    }
                }
            }
        }
    }
}

void alns_get_summary_v4(const ALNSEngineV4 *eng, ALNSRunSummaryV4 *out_sum) {
    if (!eng || !out_sum) return;
    *out_sum = eng->summary;
}

/* =========================================================================
 * 2. Strictly Dimensionless State & Mask Extractor (`alns_get_obs_v4`)
 * ========================================================================= */

void alns_get_obs_v4(ALNSEngineV4 *eng, ALNSObsV4 *out_obs) {
    if (!eng || !out_obs) return;
    memset(out_obs, 0, sizeof(*out_obs));

    const ALNSInstanceV4 *ins = &eng->ins;
    const ALNSSolutionV4 *cur = &eng->cur;
    const ALNSSolutionV4 *best = &eng->best;
    int N = ins->base.n_targets;
    int S = ins->base.n_stations;
    if (S > V4_MAX_STATIONS) S = V4_MAX_STATIONS;
    out_obs->n_stations = S;
    out_obs->graph_dirty = eng->graph_cache_valid ? 0 : 1;

    /* Per-target open-station coverage count for overlap diagnostics */
    int open_cov_cnt[V4_MAX_NODES];
    int overlap_target_cnt = 0;
    for (int j = 0; j < N; j++) {
        int w = j >> 6;
        uint64_t bit = 1ULL << (j & 63);
        int cnt = 0;
        for (int s = 0; s < S; s++) {
            int k = cur->station_types[s];
            if (k > 0 && (ins->cov_mask[s][k][w] & bit)) cnt++;
        }
        open_cov_cnt[j] = cnt;
        if (cnt >= 2) overlap_target_cnt++;
    }

    /* Station & drone structural aggregates */
    int open_cnt = 0, dabs_cnt = 0, dirty_cnt = 0;
    int closable_cnt = 0, downgradable_cnt = 0;
    uint8_t st_closable[V4_MAX_STATIONS];
    uint8_t st_downgradable[V4_MAX_STATIONS];

    double dr_utils[2 * V4_MAX_STATIONS];
    int n_active_dr = 0;
    int n_overloaded_dr = 0, n_underutil_dr = 0;

    int tot_trips = 0, stub_trips = 0, short_trips = 0;
    double pack_eff_sum = 0.0;
    double ld_hr[V4_MAX_STATIONS * V4_MAX_TRIPS_PER_DRONE];
    int n_ld_hr = 0;
    double sd_hr[V4_MAX_STATIONS * V4_MAX_TRIPS_PER_DRONE];
    int n_sd_hr = 0;

    /* Generic wind telemetry aggregates (zeroed when !wind.enabled) */
    double tw_dist_sum = 0.0, tot_dist_sum = 0.0;
    int tot_legs = 0, n_strong_hw = 0, n_severe_hw = 0;
    double max_leg_drag = 1.0;
    double trip_drags[V4_MAX_STATIONS * 2 * V4_MAX_TRIPS_PER_DRONE];
    double trip_regrets[V4_MAX_STATIONS * 2 * V4_MAX_TRIPS_PER_DRONE];
    int n_wind_trips = 0;
    double regret_sum = 0.0, trip_fly_sum = 0.0;

    for (int s = 0; s < S; s++) {
        int k = cur->station_types[s];
        st_closable[s] = 0;
        st_downgradable[s] = 0;
        if (k > 0) {
            open_cnt++;
            if (k == 2) dabs_cnt++;
            if (cur->dirty_station[s]) dirty_cnt++;
            if (v4_cover_safe_without(ins, cur->station_types, s)) {
                st_closable[s] = 1;
                closable_cnt++;
            }
            if (k == 2 && v4_cover_safe_downgrade(ins, cur->station_types, s)) {
                st_downgradable[s] = 1;
                downgradable_cnt++;
            }
            for (int d = 0; d < 2; d++) {
                if (k == 1 && d == 0) continue;
                double max_dur = (k == 2) ? ins->base.large_dur : ins->base.small_dur;
                double bat_cap = (k == 2 && d == 0) ? ins->base.large_bat : ins->base.small_bat;
                double u = (max_dur > 1e-9) ? (cur->dr_time[s][d] / max_dur) : 0.0;
                u = v4_clamp_d(u, 0.0, 1.5);
                dr_utils[n_active_dr++] = u;
                if (u > 0.80) n_overloaded_dr++;
                if (u < 0.30) n_underutil_dr++;

                int nt = cur->n_trips[s][d];
                for (int tr = 0; tr < nt; tr++) {
                    int len = cur->trip_len[s][d][tr];
                    if (len <= 0) continue;
                    tot_trips++;
                    if (len == 1) stub_trips++;
                    if (len <= 2) short_trips++;
                    double eng_frac = (bat_cap > 1e-9) ? (cur->trip_energy[s][d][tr] / bat_cap) : 0.0;
                    eng_frac = v4_clamp_d(eng_frac, 0.0, 1.0);
                    pack_eff_sum += eng_frac;
                    double hr = 1.0 - eng_frac;
                    if (k == 2 && d == 0) {
                        ld_hr[n_ld_hr++] = hr;
                    } else {
                        sd_hr[n_sd_hr++] = hr;
                    }
                    if (ins->base.wind.enabled) {
                        tw_dist_sum += cur->trip_tw_dist[s][d][tr];
                        tot_dist_sum += cur->trip_tot_dist[s][d][tr];
                        tot_legs += cur->trip_n_legs[s][d][tr];
                        n_strong_hw += cur->trip_n_strong_hw[s][d][tr];
                        n_severe_hw += cur->trip_n_severe_hw[s][d][tr];
                        double md = cur->trip_max_drag[s][d][tr];
                        if (md > max_leg_drag) max_leg_drag = md;
                        trip_drags[n_wind_trips] = md;
                        double reg = cur->trip_phase_regret[s][d][tr];
                        if (reg < 0.0) reg = 0.0;
                        trip_regrets[n_wind_trips] = reg;
                        regret_sum += reg;
                        trip_fly_sum += cur->trip_wind_fly[s][d][tr];
                        n_wind_trips++;
                    }
                }
            }
        }
    }

    /* Drone utilization stats */
    double u_max = 0.0, u_mean = 0.0, u_std = 0.0, u_gini = 0.0;
    if (n_active_dr > 0) {
        for (int i = 0; i < n_active_dr; i++) {
            if (dr_utils[i] > u_max) u_max = dr_utils[i];
            u_mean += dr_utils[i];
        }
        u_mean /= (double)n_active_dr;
        double vsum = 0.0;
        for (int i = 0; i < n_active_dr; i++) {
            double dv = dr_utils[i] - u_mean;
            vsum += dv * dv;
        }
        u_std = sqrt(vsum / (double)n_active_dr);
        if (u_mean > 1e-9 && n_active_dr > 1) {
            double abs_diff = 0.0;
            for (int i = 0; i < n_active_dr; i++) {
                for (int j = 0; j < n_active_dr; j++) {
                    abs_diff += fabs(dr_utils[i] - dr_utils[j]);
                }
            }
            u_gini = abs_diff / (2.0 * (double)n_active_dr * (double)n_active_dr * u_mean);
        }
    }

    if (n_ld_hr > 1) qsort(ld_hr, (size_t)n_ld_hr, sizeof(double), v4_cmp_dbl);
    if (n_sd_hr > 1) qsort(sd_hr, (size_t)n_sd_hr, sizeof(double), v4_cmp_dbl);

    double bud = (eng->budget_ms > 1.0) ? eng->budget_ms : 1.0;
    double tau = v4_clamp_d(eng->elapsed_ms / bud, 0.0, 1.0);
    double rem_sec = (bud - eng->elapsed_ms) * 0.001;
    if (rem_sec < 0.0) rem_sec = 0.0;
    double csc = (eng->c_scale > 1.0) ? eng->c_scale : 10.0;

    float *g = out_obs->g;

    /* ---- Search Dynamics (18D: g[0..17]) ---- */
    g[0]  = (float)tau;
    g[1]  = (float)v4_clamp_d(log1p(rem_sec) / 4.0, 0.0, 1.5);
    g[2]  = (float)v4_clamp_d((cur->total_cost - best->total_cost) / (0.10 * csc), 0.0, 5.0);
    g[3]  = (float)v4_clamp_d((eng->init_cost - best->total_cost) / csc, -1.0, 2.0);
    g[4]  = eng->hist_ring[V4_HIST_H - 1][5]; /* last rel_delta_cost */
    g[5]  = (float)tanh((double)eng->stag_steps / 40.0);
    g[6]  = (float)v4_clamp_d((eng->elapsed_ms - eng->last_best_ms) / bud, 0.0, 1.0);
    g[7]  = (float)tanh((double)eng->steps_since_accept / 15.0);
    g[8]  = (float)v4_clamp_d(eng->ema_accept, 0.0, 1.0);
    g[9]  = (float)v4_clamp_d(eng->ema_improve, 0.0, 1.0);
    g[10] = (float)v4_clamp_d(eng->ema_newbest, 0.0, 1.0);
    g[11] = (float)tanh(eng->ema_gain_per_ms * (bud / csc));
    g[12] = (float)v4_clamp_d(eng->rrt_slack_tight / (0.02 * csc), 0.0, 2.0);
    g[13] = (float)v4_clamp_d(eng->sa_temp / (0.05 * csc), 0.0, 2.0);
    g[14] = (open_cnt > 0) ? (float)((double)dirty_cnt / (double)open_cnt) : 0.0f;
    {
        int cd_l = eng->steps_since_l1 < eng->steps_since_l5 ? eng->steps_since_l1 : eng->steps_since_l5;
        g[15] = (float)v4_clamp_d(1.0 - (double)cd_l / 15.0, 0.0, 1.0);
    }
    g[16] = (float)v4_clamp_d(1.0 - (double)eng->steps_since_shock / 8.0, 0.0, 1.0);
    g[17] = (float)v4_clamp_d(log1p(eng->ema_step_ms) / 3.0, 0.0, 2.0);

    /* ---- Solution Structure + Archive Maturity (21D: g[18..38]) ---- */
    g[18] = (S > 0) ? (float)((double)open_cnt / (double)S) : 0.0f;
    g[19] = (open_cnt > 0) ? (float)((double)dabs_cnt / (double)open_cnt) : 0.0f;
    g[20] = (float)v4_clamp_d((cur->fixed_cost - ins->min_fixed_cost_lb) /
                              fmax(ins->min_fixed_cost_lb, 1.0), 0.0, 3.0);
    g[21] = (float)v4_clamp_d(cur->fixed_cost / fmax(cur->total_cost - ins->svc_cost_const, 1.0), 0.0, 1.0);
    g[22] = (open_cnt > 0) ? (float)((double)closable_cnt / (double)open_cnt) : 0.0f;
    g[23] = (dabs_cnt > 0) ? (float)((double)downgradable_cnt / (double)dabs_cnt) : 0.0f;
    g[24] = (float)u_max;
    g[25] = (float)u_mean;
    g[26] = (float)u_std;
    g[27] = (float)v4_clamp_d(u_gini, 0.0, 1.0);
    g[28] = (n_active_dr > 0) ? (float)((double)n_overloaded_dr / (double)n_active_dr) : 0.0f;
    g[29] = (n_active_dr > 0) ? (float)((double)n_underutil_dr / (double)n_active_dr) : 0.0f;
    g[30] = (tot_trips > 0) ? (float)((double)stub_trips / (double)tot_trips) : 0.0f;
    g[31] = (tot_trips > 0) ? (float)((double)short_trips / (double)tot_trips) : 0.0f;
    g[32] = (tot_trips > 0) ? (float)(pack_eff_sum / (double)tot_trips) : 0.0f;
    g[33] = (n_ld_hr > 0) ? (float)v4_sorted_quantile(ld_hr, n_ld_hr, 0.25) : 1.0f;
    g[34] = (n_ld_hr > 0) ? (float)v4_sorted_quantile(ld_hr, n_ld_hr, 0.50) : 1.0f;
    g[35] = (n_sd_hr > 0) ? (float)v4_sorted_quantile(sd_hr, n_sd_hr, 0.25) : 1.0f;
    g[36] = (N > 0) ? (float)((double)overlap_target_cnt / (double)N) : 0.0f;
    g[37] = (float)v4_clamp_d((double)eng->pool.elite_updates / 30.0, 0.0, 1.0);
    g[38] = (float)v4_clamp_d((double)eng->pool.count / (double)V4_POOL_CAP, 0.0, 1.0);

    /* ---- Generic Aerodynamic Diagnostics (13D: g[39..51], 0.0f when !wind.enabled) ---- */
    if (ins->base.wind.enabled) {
        double va = ins->base.speed_m_per_min / 60.0;
        if (va < 1e-6) va = 15.0;
        if (n_wind_trips > 1) {
            qsort(trip_drags, (size_t)n_wind_trips, sizeof(double), v4_cmp_dbl);
            qsort(trip_regrets, (size_t)n_wind_trips, sizeof(double), v4_cmp_dbl);
        }
        double p90_drag = (n_wind_trips > 0) ? v4_sorted_quantile(trip_drags, n_wind_trips, 0.90) : 1.0;
        double mean_fly = (n_wind_trips > 0) ? (trip_fly_sum / (double)n_wind_trips) : 1.0;
        if (mean_fly < 1.0) mean_fly = 1.0;
        double mean_reg = (n_wind_trips > 0) ? (regret_sum / (double)n_wind_trips) : 0.0;
        double p95_reg = (n_wind_trips > 0) ? v4_sorted_quantile(trip_regrets, n_wind_trips, 0.95) : 0.0;
        double calm_f = (cur->calm_flight_sum > 1e-6) ? cur->calm_flight_sum : 1.0;

        g[39] = 1.0f;
        g[40] = (float)v4_clamp_d(ins->wind_bar_ratio, 0.0, 1.5);
        g[41] = (float)v4_clamp_d(ins->base.wind.w_cap / va, 0.0, 1.5);
        g[42] = (float)v4_clamp_d((cur->calm_flight_sum - cur->flight_time_sum) / calm_f, -1.0, 1.0);
        g[43] = (tot_dist_sum > 1e-6) ? (float)v4_clamp_d(tw_dist_sum / tot_dist_sum, 0.0, 1.0) : 0.0f;
        g[44] = (tot_legs > 0) ? (float)((double)n_strong_hw / (double)tot_legs) : 0.0f;
        g[45] = (tot_legs > 0) ? (float)((double)n_severe_hw / (double)tot_legs) : 0.0f;
        g[46] = (float)v4_clamp_d((cur->flight_time_sum - cur->calm_flight_sum) / calm_f, -1.0, 2.0);
        g[47] = (float)v4_clamp_d(max_leg_drag - 1.0, -0.5, 3.0);
        g[48] = (float)v4_clamp_d(p90_drag - 1.0, -0.5, 3.0);
        g[49] = (float)v4_clamp_d(mean_reg / mean_fly, 0.0, 2.0);
        g[50] = (float)v4_clamp_d(p95_reg / mean_fly, 0.0, 2.0);
        g[51] = (float)v4_clamp_d(ins->wind_cv, 0.0, 2.0);
    } else {
        for (int k = 39; k < V4_G_DIM; k++) g[k] = 0.0f;
    }

    /* ---- Station-Graph Node Features X_V [S x 12] ---- */
    double fc_sabs = ins->base.small_st_cost + ins->base.small_dr_cost;
    double fc_dabs = ins->base.large_st_cost + ins->base.large_dr_cost + ins->base.small_dr_cost;
    if (fc_sabs < 1.0) fc_sabs = 1.0;
    if (fc_dabs < 1.0) fc_dabs = 1.0;

    for (int s = 0; s < S; s++) {
        float *xv = out_obs->x_v + s * V4_V_DIM;
        int k = cur->station_types[s];
        xv[0] = (k > 0) ? 1.0f : 0.0f;
        xv[1] = (k == 0) ? 0.0f : ((k == 1) ? 0.5f : 1.0f);
        if (k == 1) {
            xv[2] = (float)v4_clamp_d(cur->dr_time[s][1] / fmax(ins->base.small_dur, 1.0), 0.0, 1.5);
        } else if (k == 2) {
            xv[2] = (float)v4_clamp_d((cur->dr_time[s][0] + cur->dr_time[s][1]) /
                                      fmax(ins->base.large_dur + ins->base.small_dur, 1.0), 0.0, 1.5);
        } else {
            xv[2] = 0.0f;
        }
        xv[3] = (k == 0) ? 0.0f : ((k == 1) ? (float)(fc_sabs / fc_dabs) : 1.0f);
        xv[4] = (N > 0) ? (float)((double)cur->st_served_cnt[s] / (double)N) : 0.0f;
        xv[5] = (k > 0 && ins->base.wind.enabled)
                    ? (float)v4_clamp_d(cur->st_drag_ratio[s] - 1.0, -0.5, 2.0)
                    : 0.0f;
        xv[6] = (k > 0) ? (float)v4_clamp_d(cur->st_min_headroom[s], 0.0, 1.0) : 1.0f;
        xv[7] = st_closable[s] ? 1.0f : 0.0f;
        xv[8] = st_downgradable[s] ? 1.0f : 0.0f;

        /* Empirical reduced-cost attractiveness & overlap share */
        double rc_sum = 0.0;
        int ov_num = 0, ov_den = 0;
        if (k > 0) {
            for (int j = 0; j < N; j++) {
                if (cur->t_s[j] == s) {
                    rc_sum += cur->node_rem_saving[j];
                    ov_den++;
                    if (open_cov_cnt[j] >= 2) ov_num++;
                }
            }
            double st_fc = (k == 2) ? fc_dabs : fc_sabs;
            xv[9] = (float)v4_clamp_d((rc_sum - st_fc) / fc_sabs, -2.0, 2.0);
        } else {
            for (int j = 0; j < N; j++) {
                int w = j >> 6;
                uint64_t bit = 1ULL << (j & 63);
                if (ins->cov_mask[s][2][w] & bit) {
                    ov_den++;
                    if (open_cov_cnt[j] >= 2) ov_num++;
                    double est_stem_cost = 0.5 * ins->base.time_cost * ins->st_rt_mean[s][j];
                    double gain = cur->node_rem_saving[j] - est_stem_cost;
                    if (gain > 0.0) rc_sum += gain;
                }
            }
            xv[9] = (float)v4_clamp_d((rc_sum - fc_sabs) / fc_sabs, -2.0, 2.0);
        }
        xv[10] = (ov_den > 0) ? (float)((double)ov_num / (double)ov_den) : 0.0f;
        xv[11] = (best->station_types[s] > 0) ? 1.0f : 0.0f;
    }

    /* ---- Station-Graph Edge Features X_E [24 x 24 x 4] ---- */
    double mean_d = (ins->mean_st_dist > 1.0) ? ins->mean_st_dist : 1.0;
    for (int i = 0; i < S; i++) {
        int sid_i = ins->base.station_ids[i];
        for (int j = 0; j < S; j++) {
            int sid_j = ins->base.station_ids[j];
            float *xe = out_obs->x_e + ((i * V4_MAX_STATIONS + j) * V4_E_DIM);
            xe[0] = (float)v4_clamp_d(ins->st_overlap_frac[i][j], 0.0, 1.0);
            xe[1] = (float)v4_clamp_d(ins->base.dist[sid_i][sid_j] / mean_d, 0.0, 4.0);
            xe[2] = ins->base.wind.enabled
                        ? (float)v4_clamp_d(ins->st_asym_mean[i][j], -1.0, 1.0)
                        : 0.0f;
            xe[3] = (cur->station_types[i] > 0 && cur->station_types[j] > 0) ? 1.0f : 0.0f;
        }
    }

    /* ---- History Ring Buffer [6 x 14] ---- */
    memcpy(out_obs->hist, eng->hist_ring, sizeof(eng->hist_ring));

    /* ---- Strict Invalid Action Masks ---- */
    compute_loc_ptr_masks_v4(eng, out_obs);
    if (eng->op_mask_flags & V4_FLAG_DISABLE_L5) {
        out_obs->mask_loc[4] = 0;
        memset(out_obs->mask_ptr1_loc[4], 0, V4_MAX_STATIONS);
    }
    if (eng->steps_since_l1 < 15) {
        out_obs->mask_loc[0] = 0;
        memset(out_obs->mask_ptr1_loc[0], 0, V4_MAX_STATIONS);
    }
    if (eng->steps_since_l5 < 15) {
        out_obs->mask_loc[4] = 0;
        memset(out_obs->mask_ptr1_loc[4], 0, V4_MAX_STATIONS);
    }

    int any_loc = 0;
    for (int l = 0; l < V4_N_LOC; l++) {
        if (out_obs->mask_loc[l]) any_loc = 1;
    }

    for (int d = 0; d < V4_N_DESTROY; d++) out_obs->mask_destroy[d] = 1;
    if (overlap_target_cnt < 2) out_obs->mask_destroy[7] = 0; /* D8 */
    if (eng->pool.elite_updates < 3) out_obs->mask_destroy[9] = 0; /* D10 */

    for (int r = 0; r < V4_N_REPAIR; r++) out_obs->mask_repair[r] = 1;
    if (eng->op_mask_flags & V4_FLAG_DISABLE_R4) out_obs->mask_repair[3] = 0;
    if ((eng->op_mask_flags & V4_FLAG_DISABLE_R8) || eng->pool.count < 16) {
        out_obs->mask_repair[7] = 0;
    }

    for (int q = 0; q < V4_N_INTENSITY; q++) out_obs->mask_intensity[q] = 1;
    for (int a = 0; a < V4_N_ACCEPT; a++) out_obs->mask_accept[a] = 1;

    int any_dr_st = 0;
    for (int s = 0; s < S; s++) {
        if (cur->station_types[s] > 0 && cur->st_served_cnt[s] > 0) {
            out_obs->mask_ptr1_dr[s] = 1;
            any_dr_st = 1;
        }
    }
    if (!any_dr_st) {
        for (int s = 0; s < S; s++) {
            if (cur->station_types[s] > 0) out_obs->mask_ptr1_dr[s] = 1;
        }
    }

    out_obs->mask_mode[0] = any_loc ? 1 : 0;
    out_obs->mask_mode[1] = 1; /* Micro-DR always legal */
    out_obs->mask_mode[2] = (dirty_cnt > 0 || cur->boundary_dirty) ? 1 : 0;
    out_obs->mask_mode[3] = (eng->steps_since_shock >= 8 && tau >= 0.05 && tau <= 0.92) ? 1 : 0;
}

/* =========================================================================
 * 3. Core Environment Step (`alns_step_v4`)
 * ========================================================================= */

int alns_step_v4(ALNSEngineV4 *eng, const ALNSActionV4 *act, ALNSStepInfoV4 *out_info) {
    if (!eng || !act) return 1;

    double prev_cur_cost = eng->cur.total_cost;
    double prev_best_cost = eng->best.total_cost;
    double prev_elapsed = eng->elapsed_ms;
    int prev_st_types[V4_MAX_STATIONS];
    memcpy(prev_st_types, eng->cur.station_types, sizeof(prev_st_types));

    int mode = act->mode;
    if (mode < 0 || mode >= V4_N_MODES) mode = 1;
    int loc_op = act->loc_op;
    if (loc_op < 0 || loc_op >= V4_N_LOC) loc_op = 1;
    int dest_op = act->destroy_op;
    if (dest_op < 0 || dest_op >= V4_N_DESTROY) dest_op = 0;
    int rep_op = act->repair_op;
    if (rep_op < 0 || rep_op >= V4_N_REPAIR) rep_op = 0;
    int intensity = act->intensity;
    if (intensity < 0 || intensity >= V4_N_INTENSITY) intensity = 1;
    int acc_op = (mode == 2) ? 0 : act->accept_op;
    if (acc_op < 0 || acc_op >= V4_N_ACCEPT) acc_op = 0;

    int N = eng->ins.base.n_targets;
    int S = eng->ins.base.n_stations;
    int op_idx_ema = 17;
    int ok = 0;

    double t_start = alns_now_ms();
    eng->cand = eng->cur;

    if (mode == 0) {
        op_idx_ema = loc_op;
        eng->summary.loc_counts[loc_op]++;
        ok = apply_loc_op_v4(eng, &eng->cand, loc_op, act->ptr_s1, act->ptr_s2);
    } else if (mode == 1) {
        static const double q_frac[V4_N_INTENSITY] = {0.05, 0.10, 0.16, 0.24};
        op_idx_ema = 17 + rep_op;
        eng->summary.destroy_counts[dest_op]++;
        eng->summary.repair_counts[rep_op]++;
        eng->summary.intensity_counts[intensity]++;
        int q = (int)llround(q_frac[intensity] * (double)N);
        int q_lo = (N > 2) ? 2 : 1;
        int q_hi = (N - 1 < 36) ? (N - 1) : 36;
        if (q_hi < 1) q_hi = 1;
        if (q < q_lo) q = q_lo;
        if (q > q_hi) q = q_hi;
        int n_rem = apply_destroy_v4(eng, &eng->cand, dest_op, q, act->ptr_s1, eng->removed_j);
        eng->n_removed = n_rem;
        if (n_rem > 0) {
            ok = apply_repair_v4(eng, &eng->cand, rep_op, eng->removed_j, n_rem);
        }
    } else if (mode == 2) {
        op_idx_ema = 25;
        cross_station_dirty_refine_v4(eng, &eng->cand, 1);
        ok = eng->cand.feasible ? 1 : 0;
    } else {
        /* Mode 3: Shock */
        op_idx_ema = 26;
        eng->summary.destroy_counts[dest_op]++;
        eng->summary.repair_counts[rep_op]++;
        eng->summary.intensity_counts[3]++;
        int q = (int)llround(0.30 * (double)N);
        int q_lo = (N > 6) ? 6 : (N > 1 ? N - 1 : 1);
        int q_hi = (N - 1 < 48) ? (N - 1) : 48;
        if (q_hi < 1) q_hi = 1;
        if (q < q_lo) q = q_lo;
        if (q > q_hi) q = q_hi;
        int n_rem = apply_destroy_v4(eng, &eng->cand, dest_op, q, act->ptr_s1, eng->removed_j);
        eng->n_removed = n_rem;
        if (n_rem > 0) {
            ok = apply_repair_v4(eng, &eng->cand, rep_op, eng->removed_j, n_rem);
        }
    }

    if (ok) {
        for (int s = 0; s < S; s++) {
            if (eng->cand.dirty_station[s]) {
                eval_station_v4(&eng->ins, &eng->cand, s);
            }
        }
        recompute_solution_totals_v4(&eng->ins, &eng->cand);
    }

    double t_end = alns_now_ms();
    double step_c_ms = t_end - t_start;
    if (step_c_ms < 0.0001) step_c_ms = 0.0001;

    eng->elapsed_ms += step_c_ms;
    eng->ema_op_ms[op_idx_ema] = 0.90 * eng->ema_op_ms[op_idx_ema] + 0.10 * step_c_ms;
    eng->ema_step_ms = 0.90 * eng->ema_step_ms + 0.10 * step_c_ms;

    /* Update step & cooldown counters */
    eng->step_idx++;
    eng->summary.total_steps++;
    eng->summary.mode_counts[mode]++;
    eng->summary.accept_counts[acc_op]++;

    eng->steps_since_loc = (mode == 0) ? 0 : (eng->steps_since_loc + 1);
    eng->steps_since_shock = (mode == 3) ? 0 : (eng->steps_since_shock + 1);
    eng->steps_since_l1 = (mode == 0 && loc_op == 0) ? 0 : (eng->steps_since_l1 + 1);
    eng->steps_since_l5 = (mode == 0 && loc_op == 4) ? 0 : (eng->steps_since_l5 + 1);

    /* Anneal RRT slacks & Adaptive SA temperature with stagnation reheating */
    double bud = (eng->budget_ms > 1.0) ? eng->budget_ms : 1.0;
    double tau = v4_clamp_d(eng->elapsed_ms / bud, 0.0, 1.0);
    eng->rrt_slack_tight = (0.015 * (1.0 - tau) + 0.001 * tau) * eng->c_scale;
    eng->rrt_slack_wide = (0.045 * (1.0 - tau) + 0.005 * tau) * eng->c_scale;
    double sa_target = eng->sa_t0 * pow(0.02, tau);
    if (eng->stag_steps > 0 && (eng->stag_steps % 40 == 0)) {
        double reheat = 0.35 * eng->sa_t0;
        if (eng->sa_temp < reheat) eng->sa_temp = reheat;
    } else {
        eng->sa_temp = 0.97 * eng->sa_temp + 0.03 * sa_target;
    }

    int cand_feas = (ok && eng->cand.feasible) ? 1 : 0;
    double delta = cand_feas ? (eng->cand.total_cost - prev_cur_cost) : 1.0e18;
    int st_diff = (cand_feas && memcmp(eng->cand.station_types, prev_st_types,
                                       (size_t)S * sizeof(int)) != 0) ? 1 : 0;
    int is_noop = (!cand_feas) ||
                  (mode == 2 && delta >= -1e-9) ||
                  (mode != 2 && fabs(delta) < 1e-9 && !st_diff);

    int accepted = 0;
    int improved_cur = 0;
    int new_best = 0;
    int loc_changed = 0;

    if (cand_feas) {
        if (eng->cand.total_cost < prev_best_cost - 1e-9) {
            accepted = 1; /* Global aspiration criterion */
        } else if (acc_op == 0) {
            if (delta < -1e-9) accepted = 1;
        } else if (acc_op == 1) {
            if (!is_noop && eng->cand.total_cost <= eng->best.total_cost + eng->rrt_slack_tight) {
                accepted = 1;
            }
        } else if (acc_op == 2) {
            if (!is_noop && eng->cand.total_cost <= eng->best.total_cost + eng->rrt_slack_wide) {
                accepted = 1;
            }
        } else {
            if (delta < -1e-9) {
                accepted = 1;
            } else if (!is_noop && eng->sa_temp > 1e-9) {
                double p_acc = exp(-delta / eng->sa_temp);
                if (alns_rng_dbl(eng) < p_acc) accepted = 1;
            }
        }
    }

    if (accepted) {
        improved_cur = (eng->cand.total_cost < prev_cur_cost - 1e-9) ? 1 : 0;
        new_best = (eng->cand.total_cost < prev_best_cost - 1e-9) ? 1 : 0;
        loc_changed = st_diff;
        if (loc_changed) {
            push_config_tabu_v4(eng, config_zobrist_hash_v4(&eng->ins, eng->cand.station_types));
        }
        eng->cur = eng->cand;
        eng->graph_cache_valid = 0;
        eng->steps_since_accept = 0;

        elite_pool_update_v4(eng, &eng->cur, new_best ? 1 : 0);

        if (new_best) {
            eng->best = eng->cur;
            eng->last_best_ms = eng->elapsed_ms;
            eng->stag_steps = 0;
        } else {
            eng->stag_steps++;
        }
    } else {
        eng->steps_since_accept++;
        eng->stag_steps++;
        if (mode == 2) {
            /* Intensify found no improvement on dirty stations: clear flags to avoid spam */
            for (int s = 0; s < S; s++) eng->cur.dirty_station[s] = 0;
            eng->cur.boundary_dirty = 0;
        }
    }

    /* Anytime integral & decile curve update */
    double dt_int = eng->elapsed_ms - prev_elapsed;
    if (dt_int < 0.0) dt_int = 0.0;
    eng->best_time_integral += prev_best_cost * dt_int;
    v4_update_anytime_deciles(eng, prev_elapsed, eng->elapsed_ms);

    int done = (eng->elapsed_ms >= eng->budget_ms) ||
               (eng->max_steps > 0 && eng->step_idx >= eng->max_steps);
    v4_sync_summary_fields(eng, done);

    double auc_cost = eng->summary.best_auc_cost;

    /* Exact anti-reward-hacking PBRS + Time-Penalized Semi-MDP Reward */
    double dt_smooth = eng->ema_op_ms[op_idx_ema];
    double gamma_t = v4_clamp_d(exp(-dt_smooth / (0.04 * bud)), 0.40, 0.86);
    double gap_next = v4_clamp_d((eng->cur.total_cost - eng->best.total_cost) / eng->c_scale, 0.0, 0.15);
    double phi_next = -15.0 * gap_next;
    double best_gain = (prev_best_cost > eng->best.total_cost) ? (prev_best_cost - eng->best.total_cost) : 0.0;

    double reward = 100.0 * (best_gain / eng->c_scale)
                    + (new_best ? 0.05 : 0.0)
                    + (gamma_t * phi_next - eng->prev_phi)
                    - 6.0 * (dt_smooth / bud)
                    - (is_noop ? 0.02 : 0.0)
                    + (done ? (10.0 * (eng->init_cost - auc_cost) / eng->c_scale) : 0.0);
    eng->prev_phi = phi_next;

    /* Update search EMAs */
    eng->ema_accept = 0.92 * eng->ema_accept + 0.08 * (double)accepted;
    eng->ema_improve = 0.92 * eng->ema_improve + 0.08 * (double)improved_cur;
    eng->ema_newbest = 0.95 * eng->ema_newbest + 0.05 * (double)new_best;
    eng->ema_gain_per_ms = 0.92 * eng->ema_gain_per_ms + 0.08 * (best_gain / fmax(step_c_ms, 0.05));

    /* Push transition into 6 x 14 history ring buffer (0=oldest .. 5=newest) */
    for (int t = 0; t < V4_HIST_H - 1; t++) {
        memcpy(eng->hist_ring[t], eng->hist_ring[t + 1], sizeof(float) * V4_HIST_DIM);
    }
    float *h = eng->hist_ring[V4_HIST_H - 1];
    memset(h, 0, sizeof(float) * V4_HIST_DIM);
    h[mode] = 1.0f;
    if (mode == 0) {
        h[4] = (float)loc_op / 6.0f;
    } else if (mode == 1 || mode == 3) {
        h[4] = (float)(dest_op * V4_N_REPAIR + rep_op) / 79.0f;
    } else {
        h[4] = 0.5f;
    }
    h[5]  = cand_feas
                ? (float)v4_clamp_d((prev_cur_cost - eng->cand.total_cost) / (0.05 * eng->c_scale), -2.0, 2.0)
                : -2.0f;
    h[6]  = accepted ? 1.0f : 0.0f;
    h[7]  = new_best ? 1.0f : 0.0f;
    h[8]  = (!cand_feas || is_noop) ? 1.0f : 0.0f;
    h[9]  = (float)v4_clamp_d(log1p(step_c_ms) / 3.0, 0.0, 2.0);
    h[10] = (mode == 1) ? ((float)intensity / 3.0f) : ((mode == 3) ? 1.0f : 0.0f);
    h[11] = (float)acc_op / 3.0f;
    h[12] = loc_changed ? 1.0f : 0.0f;
    h[13] = (eng->stag_steps >= 15) ? 1.0f : 0.0f;

    if (out_info) {
        out_info->reward = reward;
        out_info->step_c_ms = step_c_ms;
        out_info->elapsed_ms = eng->elapsed_ms;
        out_info->cur_cost = eng->cur.total_cost;
        out_info->best_cost = eng->best.total_cost;
        out_info->best_auc_cost = auc_cost;
        out_info->accepted = accepted;
        out_info->improved_cur = improved_cur;
        out_info->new_best = new_best;
        out_info->feasible = cand_feas;
        out_info->done = done;
    }
    return done;
}

/* =========================================================================
 * 4. Unified Pure-C Equal-Wall-Clock Solver Runner (`alns_run_solver_c`)
 * ========================================================================= */

static ALNSSolverParamsV4 v4_default_params(const ALNSSolverParamsV4 *in) {
    ALNSSolverParamsV4 p;
    if (in) {
        p = *in;
    } else {
        memset(&p, 0, sizeof(p));
        p.rw_sigma1 = 33.0;
        p.rw_sigma2 = 9.0;
        p.rw_sigma3 = 3.0;
        p.rw_decay = 0.20;
        p.rw_segment = 50;
        p.mab_gamma = 0.985;
        p.mab_c_ucb = 0.60;
        p.beta_lr = 0.04;
        p.beta_decay = 0.995;
        p.beta_scale = 1.0;
        p.author_outer_iters = 500;
        p.author_local_iters = 500;
        p.author_alns_iters = 270;
    }
    if (p.rw_segment <= 0) p.rw_segment = 50;
    if (p.rw_decay <= 0.0 || p.rw_decay > 1.0) p.rw_decay = 0.20;
    if (p.mab_gamma <= 0.0 || p.mab_gamma > 1.0) p.mab_gamma = 0.985;
    if (p.mab_c_ucb <= 0.0) p.mab_c_ucb = 0.60;
    if (p.beta_decay <= 0.0 || p.beta_decay > 1.0) p.beta_decay = 0.995;
    return p;
}

static int v4_pick_uniform_masked(ALNSEngineV4 *eng, const uint8_t *mask, int n) {
    int valid[V4_MAX_STATIONS];
    int cnt = 0;
    for (int i = 0; i < n; i++) {
        if (mask[i]) valid[cnt++] = i;
    }
    if (cnt == 0) return 0;
    return valid[alns_rng_int(eng, cnt)];
}

static int v4_pick_roulette_masked(ALNSEngineV4 *eng, const double *w, const uint8_t *mask, int n) {
    double sum = 0.0;
    int first = -1;
    for (int i = 0; i < n; i++) {
        if (mask[i]) {
            if (first < 0) first = i;
            sum += (w[i] > 1e-6) ? w[i] : 1e-6;
        }
    }
    if (first < 0) return 0;
    double u = alns_rng_dbl(eng) * sum;
    double acc = 0.0;
    int last = first;
    for (int i = 0; i < n; i++) {
        if (mask[i]) {
            last = i;
            acc += (w[i] > 1e-6) ? w[i] : 1e-6;
            if (u <= acc) return i;
        }
    }
    return last;
}

static int v4_pick_ducb_masked(ALNSEngineV4 *eng, const double *N_arm, const double *R_arm,
                               const uint8_t *mask, int n, double c_ucb) {
    double tot_n = 0.0;
    for (int i = 0; i < n; i++) {
        if (mask[i]) tot_n += N_arm[i];
    }
    double log_n = log(tot_n + 1.0);
    int best_i = -1;
    double best_val = -1.0e30;
    for (int i = 0; i < n; i++) {
        if (!mask[i]) continue;
        double val;
        if (N_arm[i] < 1.0e-6) {
            val = 1.0e12 + alns_rng_dbl(eng);
        } else {
            val = (R_arm[i] / N_arm[i]) + c_ucb * sqrt(log_n / N_arm[i]) + 1.0e-6 * alns_rng_dbl(eng);
        }
        if (val > best_val) {
            best_val = val;
            best_i = i;
        }
    }
    return (best_i >= 0) ? best_i : 0;
}

static void v4_ducb_update_head(double *N_arm, double *R_arm, int n, int chosen,
                                double reward, double gamma) {
    for (int i = 0; i < n; i++) {
        N_arm[i] *= gamma;
        R_arm[i] *= gamma;
    }
    if (chosen >= 0 && chosen < n) {
        N_arm[chosen] += 1.0;
        R_arm[chosen] += reward;
    }
}

static void v4_rw_segment_update(double *w, double *sc, int *uses, int n, double decay) {
    for (int i = 0; i < n; i++) {
        if (uses[i] > 0) {
            w[i] = (1.0 - decay) * w[i] + decay * (sc[i] / (double)uses[i]);
            if (w[i] < 0.1) w[i] = 0.1;
        }
        sc[i] = 0.0;
        uses[i] = 0;
    }
}

void alns_run_solver_c(ALNSEngineV4 *eng, int solver_mode, const ALNSActorC *actor,
                       const ALNSSolverParamsV4 *params, double budget_ms, int max_steps,
                       ALNSRunSummaryV4 *out_sum) {
    if (!eng) return;
    ALNSSolverParamsV4 p = v4_default_params(params);
    if (budget_ms > 1.0) eng->budget_ms = budget_ms;
    eng->max_steps = max_steps;

    if (solver_mode == 0) {
        /* Mode 0: Author-C (Liu 4+4+4 exact C port) */
        run_author_tsalns_c_v4(eng, &p, eng->budget_ms, eng->max_steps);
        v4_sync_summary_fields(eng, 1);
        if (out_sum) *out_sum = eng->summary;
        return;
    }

    ALNSObsV4 obs;
    ALNSActionV4 act;
    ALNSStepInfoV4 info;

    if (solver_mode == 1) {
        /* Mode 1: V4-Pool URS-ALNS (Uniform Random on exact 25-op pool, strong heuristic stations) */
        while (eng->elapsed_ms < eng->budget_ms &&
               (eng->max_steps <= 0 || eng->step_idx < eng->max_steps)) {
            double t0 = alns_now_ms();
            alns_get_obs_v4(eng, &obs);
            memset(&act, 0, sizeof(act));
            act.ptr_s1 = -1;
            act.ptr_s2 = -1;
            act.mode = v4_pick_uniform_masked(eng, obs.mask_mode, V4_N_MODES);
            if (act.mode == 0) {
                act.loc_op = v4_pick_uniform_masked(eng, obs.mask_loc, V4_N_LOC);
                act.accept_op = v4_pick_uniform_masked(eng, obs.mask_accept, V4_N_ACCEPT);
            } else if (act.mode == 1 || act.mode == 3) {
                act.destroy_op = v4_pick_uniform_masked(eng, obs.mask_destroy, V4_N_DESTROY);
                act.repair_op = v4_pick_uniform_masked(eng, obs.mask_repair, V4_N_REPAIR);
                act.intensity = (act.mode == 1)
                                    ? v4_pick_uniform_masked(eng, obs.mask_intensity, V4_N_INTENSITY)
                                    : 3;
                act.accept_op = v4_pick_uniform_masked(eng, obs.mask_accept, V4_N_ACCEPT);
            } else {
                act.accept_op = 0;
            }
            double inf_ms = alns_now_ms() - t0;
            if (inf_ms < 0.0) inf_ms = 0.0;
            double prev_e = eng->elapsed_ms;
            eng->elapsed_ms += inf_ms;
            eng->infer_total_ms += inf_ms;
            eng->best_time_integral += eng->best.total_cost * inf_ms;
            v4_update_anytime_deciles(eng, prev_e, eng->elapsed_ms);
            if (eng->elapsed_ms >= eng->budget_ms) break;

            if (alns_step_v4(eng, &act, &info)) break;
        }
    } else if (solver_mode == 2) {
        /* Mode 2: V4-Pool Tuned RW-ALNS (Classical Roulette Wheel on exact 25-op pool) */
        double w_mode[V4_N_MODES], sc_mode[V4_N_MODES]; int u_mode[V4_N_MODES];
        double w_loc[V4_N_LOC], sc_loc[V4_N_LOC]; int u_loc[V4_N_LOC];
        double w_dest[V4_N_DESTROY], sc_dest[V4_N_DESTROY]; int u_dest[V4_N_DESTROY];
        double w_rep[V4_N_REPAIR], sc_rep[V4_N_REPAIR]; int u_rep[V4_N_REPAIR];
        double w_int[V4_N_INTENSITY], sc_int[V4_N_INTENSITY]; int u_int[V4_N_INTENSITY];
        double w_acc[V4_N_ACCEPT], sc_acc[V4_N_ACCEPT]; int u_acc[V4_N_ACCEPT];

        for (int i = 0; i < V4_N_MODES; i++) { w_mode[i] = 1.0; sc_mode[i] = 0.0; u_mode[i] = 0; }
        for (int i = 0; i < V4_N_LOC; i++) { w_loc[i] = 1.0; sc_loc[i] = 0.0; u_loc[i] = 0; }
        for (int i = 0; i < V4_N_DESTROY; i++) { w_dest[i] = 1.0; sc_dest[i] = 0.0; u_dest[i] = 0; }
        for (int i = 0; i < V4_N_REPAIR; i++) { w_rep[i] = 1.0; sc_rep[i] = 0.0; u_rep[i] = 0; }
        for (int i = 0; i < V4_N_INTENSITY; i++) { w_int[i] = 1.0; sc_int[i] = 0.0; u_int[i] = 0; }
        for (int i = 0; i < V4_N_ACCEPT; i++) { w_acc[i] = 1.0; sc_acc[i] = 0.0; u_acc[i] = 0; }

        int seg_cnt = 0;
        while (eng->elapsed_ms < eng->budget_ms &&
               (eng->max_steps <= 0 || eng->step_idx < eng->max_steps)) {
            double t0 = alns_now_ms();
            alns_get_obs_v4(eng, &obs);
            memset(&act, 0, sizeof(act));
            act.ptr_s1 = -1;
            act.ptr_s2 = -1;
            act.mode = v4_pick_roulette_masked(eng, w_mode, obs.mask_mode, V4_N_MODES);
            if (act.mode == 0) {
                act.loc_op = v4_pick_roulette_masked(eng, w_loc, obs.mask_loc, V4_N_LOC);
                act.accept_op = v4_pick_roulette_masked(eng, w_acc, obs.mask_accept, V4_N_ACCEPT);
            } else if (act.mode == 1 || act.mode == 3) {
                act.destroy_op = v4_pick_roulette_masked(eng, w_dest, obs.mask_destroy, V4_N_DESTROY);
                act.repair_op = v4_pick_roulette_masked(eng, w_rep, obs.mask_repair, V4_N_REPAIR);
                act.intensity = (act.mode == 1)
                                    ? v4_pick_roulette_masked(eng, w_int, obs.mask_intensity, V4_N_INTENSITY)
                                    : 3;
                act.accept_op = v4_pick_roulette_masked(eng, w_acc, obs.mask_accept, V4_N_ACCEPT);
            } else {
                act.accept_op = 0;
            }
            double inf_ms = alns_now_ms() - t0;
            if (inf_ms < 0.0) inf_ms = 0.0;
            double prev_e = eng->elapsed_ms;
            eng->elapsed_ms += inf_ms;
            eng->infer_total_ms += inf_ms;
            eng->best_time_integral += eng->best.total_cost * inf_ms;
            v4_update_anytime_deciles(eng, prev_e, eng->elapsed_ms);
            if (eng->elapsed_ms >= eng->budget_ms) break;

            int done = alns_step_v4(eng, &act, &info);
            double sig = 0.0;
            if (info.new_best) sig = p.rw_sigma1;
            else if (info.improved_cur) sig = p.rw_sigma2;
            else if (info.accepted) sig = p.rw_sigma3;

            sc_mode[act.mode] += sig; u_mode[act.mode]++;
            if (act.mode == 0) {
                sc_loc[act.loc_op] += sig; u_loc[act.loc_op]++;
                sc_acc[act.accept_op] += sig; u_acc[act.accept_op]++;
            } else if (act.mode == 1 || act.mode == 3) {
                sc_dest[act.destroy_op] += sig; u_dest[act.destroy_op]++;
                sc_rep[act.repair_op] += sig; u_rep[act.repair_op]++;
                if (act.mode == 1) { sc_int[act.intensity] += sig; u_int[act.intensity]++; }
                sc_acc[act.accept_op] += sig; u_acc[act.accept_op]++;
            }
            seg_cnt++;
            if (seg_cnt >= p.rw_segment) {
                v4_rw_segment_update(w_mode, sc_mode, u_mode, V4_N_MODES, p.rw_decay);
                v4_rw_segment_update(w_loc, sc_loc, u_loc, V4_N_LOC, p.rw_decay);
                v4_rw_segment_update(w_dest, sc_dest, u_dest, V4_N_DESTROY, p.rw_decay);
                v4_rw_segment_update(w_rep, sc_rep, u_rep, V4_N_REPAIR, p.rw_decay);
                v4_rw_segment_update(w_int, sc_int, u_int, V4_N_INTENSITY, p.rw_decay);
                v4_rw_segment_update(w_acc, sc_acc, u_acc, V4_N_ACCEPT, p.rw_decay);
                seg_cnt = 0;
            }
            if (done) break;
        }
    } else if (solver_mode == 3) {
        /* Mode 3: V4-Pool Tuned Factored Non-Stationary MAB-ALNS (Discounted UCB) */
        double nm[V4_N_MODES] = {0}, rm[V4_N_MODES] = {0};
        double nl[V4_N_LOC] = {0}, rl[V4_N_LOC] = {0};
        double nd[V4_N_DESTROY] = {0}, rd[V4_N_DESTROY] = {0};
        double nr[V4_N_REPAIR] = {0}, rr[V4_N_REPAIR] = {0};
        double nq[V4_N_INTENSITY] = {0}, rq[V4_N_INTENSITY] = {0};
        double na[V4_N_ACCEPT] = {0}, ra[V4_N_ACCEPT] = {0};

        while (eng->elapsed_ms < eng->budget_ms &&
               (eng->max_steps <= 0 || eng->step_idx < eng->max_steps)) {
            double t0 = alns_now_ms();
            alns_get_obs_v4(eng, &obs);
            memset(&act, 0, sizeof(act));
            act.ptr_s1 = -1;
            act.ptr_s2 = -1;
            act.mode = v4_pick_ducb_masked(eng, nm, rm, obs.mask_mode, V4_N_MODES, p.mab_c_ucb);
            if (act.mode == 0) {
                act.loc_op = v4_pick_ducb_masked(eng, nl, rl, obs.mask_loc, V4_N_LOC, p.mab_c_ucb);
                act.accept_op = v4_pick_ducb_masked(eng, na, ra, obs.mask_accept, V4_N_ACCEPT, p.mab_c_ucb);
            } else if (act.mode == 1 || act.mode == 3) {
                act.destroy_op = v4_pick_ducb_masked(eng, nd, rd, obs.mask_destroy, V4_N_DESTROY, p.mab_c_ucb);
                act.repair_op = v4_pick_ducb_masked(eng, nr, rr, obs.mask_repair, V4_N_REPAIR, p.mab_c_ucb);
                act.intensity = (act.mode == 1)
                                    ? v4_pick_ducb_masked(eng, nq, rq, obs.mask_intensity, V4_N_INTENSITY, p.mab_c_ucb)
                                    : 3;
                act.accept_op = v4_pick_ducb_masked(eng, na, ra, obs.mask_accept, V4_N_ACCEPT, p.mab_c_ucb);
            } else {
                act.accept_op = 0;
            }
            double inf_ms = alns_now_ms() - t0;
            if (inf_ms < 0.0) inf_ms = 0.0;
            double prev_e = eng->elapsed_ms;
            eng->elapsed_ms += inf_ms;
            eng->infer_total_ms += inf_ms;
            eng->best_time_integral += eng->best.total_cost * inf_ms;
            v4_update_anytime_deciles(eng, prev_e, eng->elapsed_ms);
            if (eng->elapsed_ms >= eng->budget_ms) break;

            int done = alns_step_v4(eng, &act, &info);
            double r_mab = v4_clamp_d(info.reward, -1.0, 5.0);
            v4_ducb_update_head(nm, rm, V4_N_MODES, act.mode, r_mab, p.mab_gamma);
            if (act.mode == 0) {
                v4_ducb_update_head(nl, rl, V4_N_LOC, act.loc_op, r_mab, p.mab_gamma);
                v4_ducb_update_head(na, ra, V4_N_ACCEPT, act.accept_op, r_mab, p.mab_gamma);
            } else if (act.mode == 1 || act.mode == 3) {
                v4_ducb_update_head(nd, rd, V4_N_DESTROY, act.destroy_op, r_mab, p.mab_gamma);
                v4_ducb_update_head(nr, rr, V4_N_REPAIR, act.repair_op, r_mab, p.mab_gamma);
                if (act.mode == 1) {
                    v4_ducb_update_head(nq, rq, V4_N_INTENSITY, act.intensity, r_mab, p.mab_gamma);
                }
                v4_ducb_update_head(na, ra, V4_N_ACCEPT, act.accept_op, r_mab, p.mab_gamma);
            }
            if (done) break;
        }
    } else if (solver_mode == 4 && actor != NULL) {
        /* Mode 4: V4 RL-C (Pure Single-Threaded C Actor + Optional Online Clipped Residual) */
        double ema_r = 0.0;
        int adapt_beta = (p.beta_scale > 0.0) && (p.beta_lr > 0.0) &&
                         !(eng->op_mask_flags & V4_FLAG_ZERO_BETA);

        while (eng->elapsed_ms < eng->budget_ms &&
               (eng->max_steps <= 0 || eng->step_idx < eng->max_steps)) {
            double t0 = alns_now_ms();
            alns_get_obs_v4(eng, &obs);
            int chosen_op = 0;
            alns_actor_sample_c(eng, actor, &obs, (float)p.beta_scale, &act, &chosen_op);
            double inf_ms = alns_now_ms() - t0;
            if (inf_ms < 0.0) inf_ms = 0.0;

            double prev_e = eng->elapsed_ms;
            eng->elapsed_ms += inf_ms;
            eng->infer_total_ms += inf_ms;
            eng->best_time_integral += eng->best.total_cost * inf_ms;
            v4_update_anytime_deciles(eng, prev_e, eng->elapsed_ms);
            if (eng->elapsed_ms >= eng->budget_ms) break;

            int done = alns_step_v4(eng, &act, &info);

            if (adapt_beta) {
                double adv = v4_clamp_d(info.reward - ema_r, -2.0, 2.0);
                ema_r = 0.95 * ema_r + 0.05 * info.reward;
                float dec = (float)p.beta_decay;
                for (int k = 0; k < 25; k++) eng->beta_res[k] *= dec;
                float step_b = (float)(p.beta_lr * adv);
                if (act.mode == 0) {
                    eng->beta_res[act.loc_op] =
                        v4_clamp_f(eng->beta_res[act.loc_op] + step_b, -0.5f, 0.5f);
                } else if (act.mode == 1 || act.mode == 3) {
                    eng->beta_res[7 + act.destroy_op] =
                        v4_clamp_f(eng->beta_res[7 + act.destroy_op] + step_b, -0.5f, 0.5f);
                    eng->beta_res[17 + act.repair_op] =
                        v4_clamp_f(eng->beta_res[17 + act.repair_op] + step_b, -0.5f, 0.5f);
                }
            }
            if (done) break;
        }
    }

    v4_sync_summary_fields(eng, 1);
    if (out_sum) *out_sum = eng->summary;
}

/* =========================================================================
 * 5. Unit-Test Probes (`alns_test_single_op_v4`, `alns_test_uniform_wind_loop_v4`)
 * ========================================================================= */

int alns_test_single_op_v4(ALNSEngineV4 *eng, int tier, int op_id, int q_nodes, double *out_ms) {
    if (!eng) return 0;
    int S = eng->ins.base.n_stations;
    int N = eng->ins.base.n_targets;
    if (q_nodes <= 0) q_nodes = (N > 4) ? (N / 10 + 2) : 1;
    if (q_nodes >= N) q_nodes = (N > 1) ? (N - 1) : 1;

    double t0 = alns_now_ms();
    int ok = 0;

    if (tier == 0) {
        /* Constructive: op_id==0 -> greedy, op_id>=1 -> C1-C3 */
        memset(&eng->cand, 0, sizeof(eng->cand));
        if (op_id == 0) alns_build_greedy_v4(eng, &eng->cand);
        else alns_build_constructive_c123_v4(eng, &eng->cand);
        eval_full_solution_v4(&eng->ins, &eng->cand);
        ok = eng->cand.feasible ? 1 : 0;
    } else if (tier == 1) {
        /* Location L1..L7 (op_id 0..6) */
        eng->cand = eng->cur;
        ok = apply_loc_op_v4(eng, &eng->cand, op_id, -1, -1);
    } else if (tier == 2) {
        /* Destroy D1..D10 (op_id 0..9) + R1 */
        eng->cand = eng->cur;
        int n_rem = apply_destroy_v4(eng, &eng->cand, op_id, q_nodes, -1, eng->removed_j);
        eng->n_removed = n_rem;
        if (n_rem > 0) ok = apply_repair_v4(eng, &eng->cand, 0, eng->removed_j, n_rem);
    } else if (tier == 3) {
        /* D4 + Repair R1..R8 (op_id 0..7) */
        eng->cand = eng->cur;
        int n_rem = apply_destroy_v4(eng, &eng->cand, 3, q_nodes, -1, eng->removed_j);
        eng->n_removed = n_rem;
        if (n_rem > 0) ok = apply_repair_v4(eng, &eng->cand, op_id, eng->removed_j, n_rem);
    } else if (tier == 4) {
        /* Intensify */
        eng->cand = eng->cur;
        for (int s = 0; s < S; s++) {
            if (eng->cand.station_types[s] > 0) eng->cand.dirty_station[s] = 1;
        }
        eng->cand.boundary_dirty = 1;
        cross_station_dirty_refine_v4(eng, &eng->cand, 1);
        ok = eng->cand.feasible ? 1 : 0;
    }

    if (ok) {
        for (int s = 0; s < S; s++) {
            if (eng->cand.dirty_station[s]) {
                eval_station_v4(&eng->ins, &eng->cand, s);
            }
        }
        recompute_solution_totals_v4(&eng->ins, &eng->cand);
    }

    double dt = alns_now_ms() - t0;
    if (out_ms) *out_ms = dt;

    if (ok && eng->cand.feasible) {
        eng->cur = eng->cand;
        eng->graph_cache_valid = 0;
        elite_pool_update_v4(eng, &eng->cur, 1);
        if (eng->cur.total_cost < eng->best.total_cost - 1e-9) {
            eng->best = eng->cur;
        }
        return 1;
    }
    return eng->cur.feasible ? 1 : 0;
}

double alns_test_uniform_wind_loop_v4(const EnvInstanceV4 *raw_ins, int st_idx,
                                      const int *trip, int len) {
    if (!raw_ins || !trip || len <= 0 || st_idx < 0 || st_idx >= raw_ins->n_stations) {
        return -1.0;
    }
    int depot = raw_ins->station_ids[st_idx];
    double t = 0.0;
    double fly_min = 0.0;
    double svc_e = 0.0;
    int prev = depot;
    for (int i = 0; i < len; i++) {
        int cur = trip[i];
        double dt = leg_flight_minutes_v4(raw_ins, prev, cur, t);
        if (dt >= 1.0e11) return 1.0e12;
        fly_min += dt;
        t += dt + raw_ins->svc_time[cur];
        svc_e += raw_ins->svc_energy[cur];
        prev = cur;
    }
    double dt_back = leg_flight_minutes_v4(raw_ins, prev, depot, t);
    if (dt_back >= 1.0e11) return 1.0e12;
    fly_min += dt_back;
    return fly_min * raw_ins->p1_flight + svc_e;
}
