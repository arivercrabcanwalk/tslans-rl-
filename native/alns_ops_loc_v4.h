/*
 * V4.2 H-DRL-ALNS Tier-1 Strictly Orthogonal Location Operators (L1..L7),
 * Config Tabu Ring, Exact Cover/Tabu Pointer Mask Builder & Strong Non-Pointer Scorer
 * (`native/alns_ops_loc_v4.h`)
 *
 * Included AFTER `alns_v4_types.h`, `alns_physics_v4.h`, and `alns_ops_dr_v4.h`.
 * Uses `repair_r1_greedy_v4` and `repair_r2_regret_v4` from `alns_ops_dr_v4.h`.
 *
 * Guarantees:
 *   - All functions static / static inline; ZERO mutable globals; ZERO OpenMP.
 *   - Exact zero-tolerance (`tol = 0.0`) evaluation before returning 1.
 *   - Hard caps on L5 BnB: MAX_BB_NODES = 50000 AND <= 3.0 ms wall-clock abort.
 */
#ifndef ALNS_OPS_LOC_V4_H
#define ALNS_OPS_LOC_V4_H

#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include "alns_v4_types.h"
#include "alns_physics_v4.h"

/* =========================================================================
 * 1. Config Tabu Ring Helpers (Tenure = 12 inside V4_TABU_CAP = 64)
 * ========================================================================= */
#define V4_LOC_TABU_TENURE 12

static int is_config_tabu_v4(const ALNSEngineV4 *eng, uint64_t hash) {
    int n = eng->tabu_len;
    if (n <= 0) return 0;
    if (n > V4_LOC_TABU_TENURE) n = V4_LOC_TABU_TENURE;
    for (int i = 0; i < n; i++) {
        int idx = (eng->tabu_head - 1 - i + V4_TABU_CAP) % V4_TABU_CAP;
        if (eng->tabu_hashes[idx] == hash) return 1;
    }
    return 0;
}

static void push_config_tabu_v4(ALNSEngineV4 *eng, uint64_t hash) {
    eng->tabu_hashes[eng->tabu_head] = hash;
    eng->tabu_head = (eng->tabu_head + 1) % V4_TABU_CAP;
    if (eng->tabu_len < V4_TABU_CAP) eng->tabu_len++;
}

/* =========================================================================
 * 2. Exact Cover-Feasibility & Empirical Shadow-Price Helpers
 * ========================================================================= */
static int loc_can_close_v4(const ALNSInstanceV4 *ins, const int *st_types, int s) {
    if (st_types[s] == 0) return 0;
    int tmp[V4_MAX_STATIONS];
    int S = ins->base.n_stations;
    memcpy(tmp, st_types, sizeof(int) * (size_t)S);
    tmp[s] = 0;
    return config_covers_all_v4(ins, tmp);
}

static int loc_can_downgrade_v4(const ALNSInstanceV4 *ins, const int *st_types, int s) {
    if (st_types[s] != 2) return 0;
    int tmp[V4_MAX_STATIONS];
    int S = ins->base.n_stations;
    memcpy(tmp, st_types, sizeof(int) * (size_t)S);
    tmp[s] = 1;
    return config_covers_all_v4(ins, tmp);
}

static int loc_can_swap_v4(const ALNSInstanceV4 *ins, const int *st_types, int s_open, int s_closed) {
    if (s_open == s_closed || st_types[s_open] == 0 || st_types[s_closed] != 0) return 0;
    int tmp[V4_MAX_STATIONS];
    int S = ins->base.n_stations;
    memcpy(tmp, st_types, sizeof(int) * (size_t)S);
    tmp[s_closed] = tmp[s_open];
    tmp[s_open] = 0;
    return config_covers_all_v4(ins, tmp);
}

static int loc_can_consol_v4(const ALNSInstanceV4 *ins, const int *st_types, int s_keep, int s_close) {
    if (s_keep == s_close || st_types[s_keep] != 1 || st_types[s_close] != 1) return 0;
    int tmp[V4_MAX_STATIONS];
    int S = ins->base.n_stations;
    memcpy(tmp, st_types, sizeof(int) * (size_t)S);
    tmp[s_keep] = 2;
    tmp[s_close] = 0;
    return config_covers_all_v4(ins, tmp);
}

static int loc_can_deconsol_v4(const ALNSInstanceV4 *ins, const int *st_types, int s_split, int s_open) {
    if (s_split == s_open || st_types[s_split] != 2 || st_types[s_open] != 0) return 0;
    int tmp[V4_MAX_STATIONS];
    int S = ins->base.n_stations;
    memcpy(tmp, st_types, sizeof(int) * (size_t)S);
    tmp[s_split] = 1;
    tmp[s_open] = 1;
    return config_covers_all_v4(ins, tmp);
}

static int loc_can_eject_v4(const ALNSInstanceV4 *ins, const int *st_types, int s_upg, int s_close) {
    if (s_upg == s_close || st_types[s_upg] != 1 || st_types[s_close] == 0) return 0;
    int tmp[V4_MAX_STATIONS];
    int S = ins->base.n_stations;
    memcpy(tmp, st_types, sizeof(int) * (size_t)S);
    tmp[s_upg] = 2;
    tmp[s_close] = 0;
    return config_covers_all_v4(ins, tmp);
}

/* Empirical target shadow prices pi_j (purely black-box + optional C2 dual warm start) */
static void compute_shadow_prices_v4(const ALNSEngineV4 *eng, const ALNSSolutionV4 *sol, double *pi_out) {
    const ALNSInstanceV4 *ins = &eng->ins;
    const EnvInstanceV4 *base = &ins->base;
    int S = base->n_stations;
    int N = base->n_targets;

    double mu_s[V4_MAX_STATIONS];
    for (int s = 0; s < S; s++) {
        int k = sol->station_types[s];
        if (!k) { mu_s[s] = 0.0; continue; }
        double cap = (k == 2) ? (2.0 * base->large_dur) : base->small_dur;
        double util = (sol->dr_time[s][0] + sol->dr_time[s][1]) / (cap > 1.0 ? cap : 1.0);
        mu_s[s] = (util > 0.70) ? (0.45 * (util - 0.70) / 0.30) : 0.0;
    }

    for (int j = 0; j < N; j++) {
        int tid = base->target_ids[j];
        int s = sol->t_s[j];
        double rem_min = (sol->node_rem_saving[j] > 0.0) ? sol->node_rem_saving[j] : 0.0;
        double delta_cost = base->time_cost * rem_min;
        double congest = (s >= 0 && s < S) ? (mu_s[s] * (base->svc_time[tid] + rem_min)) : 0.0;
        double pi_j = delta_cost + congest;
        if (eng->has_c2_lambda) {
            pi_j = 0.80 * pi_j + 0.20 * eng->c2_lambda[j];
        }
        pi_out[j] = pi_j;
    }
}

/* Reduced cost of opening closed station s as tier k in {1, 2} (more negative = better) */
static double station_open_reduced_cost_v4(const ALNSEngineV4 *eng, const ALNSSolutionV4 *sol,
                                           const double *pi, int s, int k) {
    const ALNSInstanceV4 *ins = &eng->ins;
    const EnvInstanceV4 *base = &ins->base;
    int N = base->n_targets;
    double fk = alns_station_fixed_cost_v4(base, k);
    double lbar = (k == 2) ? 3.55 : 2.75;
    double savings = 0.0;

    for (int j = 0; j < N; j++) {
        if (!(ins->cov_mask[s][k][j >> 6] & (1ULL << (j & 63)))) continue;
        double new_rt = 0.65 * ins->st_rt_min[s][j] + 0.35 * ins->st_rt_mean[s][j];
        double new_c = base->time_cost * (new_rt / lbar);
        double gain = pi[j] - new_c;
        int cur_s = sol->t_s[j];
        if (cur_s >= 0 && cur_s < base->n_stations) {
            double cur_rt = 0.65 * ins->st_rt_min[cur_s][j] + 0.35 * ins->st_rt_mean[cur_s][j];
            double stem_gain = base->time_cost * ((cur_rt - new_rt) / lbar);
            if (stem_gain > gain) gain = stem_gain;
        }
        if (gain > 0.0) savings += gain;
    }
    return fk - savings;
}

/* Estimated net cost change (negative = improvement) of closing open station s */
static double station_close_delta_score_v4(const ALNSEngineV4 *eng, const ALNSSolutionV4 *sol, int s) {
    const ALNSInstanceV4 *ins = &eng->ins;
    const EnvInstanceV4 *base = &ins->base;
    int S = base->n_stations;
    int N = base->n_targets;
    int k_old = sol->station_types[s];
    if (!k_old) return 1e18;

    double fc_save = alns_station_fixed_cost_v4(base, k_old);
    double extra_stem = 0.0;
    double add_load[V4_MAX_STATIONS];
    memset(add_load, 0, sizeof(add_load));

    for (int j = 0; j < N; j++) {
        if (sol->t_s[j] != s) continue;
        int tid = base->target_ids[j];
        double old_rt = 0.65 * ins->st_rt_min[s][j] + 0.35 * ins->st_rt_mean[s][j];
        double best_rt = 1e18;
        int best_nb = -1;
        for (int u = 0; u < S; u++) {
            if (u == s || sol->station_types[u] == 0) continue;
            int ku = sol->station_types[u];
            if (!(ins->cov_mask[u][ku][j >> 6] & (1ULL << (j & 63)))) continue;
            double rt = 0.65 * ins->st_rt_min[u][j] + 0.35 * ins->st_rt_mean[u][j];
            if (rt < best_rt) { best_rt = rt; best_nb = u; }
        }
        if (best_nb < 0) return 1e18;
        extra_stem += base->time_cost * ((best_rt - old_rt) / 3.0);
        add_load[best_nb] += base->svc_time[tid] + best_rt / 3.0;
    }

    double over_pen = 0.0;
    for (int u = 0; u < S; u++) {
        if (add_load[u] <= 0.0) continue;
        int ku = sol->station_types[u];
        double cap = (ku == 2) ? (2.0 * base->large_dur) : base->small_dur;
        double proj = sol->dr_time[u][0] + sol->dr_time[u][1] + add_load[u];
        if (proj > 0.96 * cap) over_pen += (proj - 0.96 * cap) * 1.5;
    }
    return extra_stem + over_pen - fc_save;
}

/* Exact black-box stem + battery-margin cost of relocating open s_open's trips to closed s_closed */
static double station_swap_aero_delta_v4(const ALNSEngineV4 *eng, const ALNSSolutionV4 *sol,
                                         int s_open, int s_closed) {
    const ALNSInstanceV4 *ins = &eng->ins;
    const EnvInstanceV4 *base = &ins->base;
    int kind = sol->station_types[s_open];
    if (!kind || sol->station_types[s_closed] != 0) return 1e18;

    int depot_new = base->station_ids[s_closed];
    double rad = (kind == 2) ? base->large_rad : base->small_rad;
    double delta = 0.0;

    for (int di = 0; di < 2; di++) {
        double cap = (kind == 2 && di == 0) ? base->large_bat : base->small_bat;
        int nt = sol->n_trips[s_open][di];
        for (int tr = 0; tr < nt; tr++) {
            int L = sol->trip_len[s_open][di][tr];
            if (L <= 0) continue;
            const int *nodes = sol->trips[s_open][di][tr];
            double t0 = sol->trip_t_start[s_open][di][tr];
            double old_fly = sol->trip_wind_fly[s_open][di][tr];

            int all_cov = 1;
            for (int i = 0; i < L; i++) {
                if (base->dist[depot_new][nodes[i]] > rad) { all_cov = 0; break; }
            }
            if (!all_cov) {
                /* Out-of-radius trip must migrate to another neighbor -> add modest migration cost */
                delta += 12.0 * (double)L;
                continue;
            }
            double te_f = 1e18, eng_f = 1e18, fly_f = 1e18;
            int ok_f = eval_single_trip_v4(base, depot_new, nodes, L, t0, cap, &te_f, &eng_f, &fly_f);
            int rev[V4_MAX_TRIP_LEN];
            double te_r = 1e18, eng_r = 1e18, fly_r = 1e18;
            int ok_r = 0;
            if (L >= 2) {
                for (int i = 0; i < L; i++) rev[i] = nodes[L - 1 - i];
                ok_r = eval_single_trip_v4(base, depot_new, rev, L, t0, cap, &te_r, &eng_r, &fly_r);
            }
            if (ok_f || ok_r) {
                double best_fly = (ok_r && (!ok_f || fly_r < fly_f)) ? fly_r : fly_f;
                double best_eng = (ok_r && (!ok_f || fly_r < fly_f)) ? eng_r : eng_f;
                double hr_pen = 0.0;
                double hr = (cap - best_eng) / (cap > 1e-6 ? cap : 1.0);
                if (hr < 0.08) hr_pen = (0.08 - hr) * 20.0;
                delta += base->time_cost * (best_fly - old_fly) + hr_pen;
            } else {
                delta += 18.0;
            }
        }
    }
    return delta;
}

/* =========================================================================
 * 3. Exact Cover-Feasible & Non-Tabu Station Pointer Mask Builders
 * ========================================================================= */
static void compute_loc_ptr2_mask_v4(const ALNSEngineV4 *eng, int loc_op, int ptr_s1, uint8_t *mask_ptr2) {
    const ALNSInstanceV4 *ins = &eng->ins;
    int S = ins->base.n_stations;
    const int *st = eng->cur.station_types;
    memset(mask_ptr2, 0, sizeof(uint8_t) * V4_MAX_STATIONS);
    if (ptr_s1 < 0 || ptr_s1 >= S) return;

    int tmp[V4_MAX_STATIONS];
    memcpy(tmp, st, sizeof(int) * (size_t)S);

    if (loc_op == 2) {
        /* L3: Consol-2to1 (ptr_s1: 1->2, s2: 1->0) */
        if (st[ptr_s1] != 1) return;
        for (int s2 = 0; s2 < S; s2++) {
            if (s2 == ptr_s1 || st[s2] != 1) continue;
            tmp[ptr_s1] = 2; tmp[s2] = 0;
            uint64_t h = config_zobrist_hash_v4(ins, tmp);
            if (config_covers_all_v4(ins, tmp) && !is_config_tabu_v4(eng, h)) {
                mask_ptr2[s2] = 1;
            }
            tmp[ptr_s1] = 1; tmp[s2] = 1;
        }
    } else if (loc_op == 5) {
        /* L6: Aero-Anchor-Swap (ptr_s1: open->0, s2: 0->st[ptr_s1]) */
        int k1 = st[ptr_s1];
        if (k1 == 0) return;
        for (int s2 = 0; s2 < S; s2++) {
            if (s2 == ptr_s1 || st[s2] != 0) continue;
            tmp[ptr_s1] = 0; tmp[s2] = k1;
            uint64_t h = config_zobrist_hash_v4(ins, tmp);
            if (config_covers_all_v4(ins, tmp) && !is_config_tabu_v4(eng, h)) {
                mask_ptr2[s2] = 1;
            }
            tmp[ptr_s1] = k1; tmp[s2] = 0;
        }
    }
}

static void compute_loc_ptr_masks_v4(const ALNSEngineV4 *eng, ALNSObsV4 *obs) {
    const ALNSInstanceV4 *ins = &eng->ins;
    int S = ins->base.n_stations;
    const int *st = eng->cur.station_types;
    int tmp[V4_MAX_STATIONS];
    memcpy(tmp, st, sizeof(int) * (size_t)S);

    for (int op = 0; op < V4_N_LOC; op++) {
        obs->mask_loc[op] = 0;
        for (int s = 0; s < V4_MAX_STATIONS; s++) {
            obs->mask_ptr1_loc[op][s] = 0;
        }
    }

    /* L1 (loc_op=0): TBSA-CompExch (cooldown >= 15, no pointer) */
    if (S >= 2 && eng->steps_since_l1 >= 15) {
        obs->mask_loc[0] = 1;
    }

    /* L2 (loc_op=1): RI-OpenClose (pure cardinality +-1) */
    for (int s = 0; s < S; s++) {
        if (st[s] == 0) {
            int ok = 0;
            for (int k = 1; k <= 2; k++) {
                tmp[s] = k;
                if (!is_config_tabu_v4(eng, config_zobrist_hash_v4(ins, tmp))) { ok = 1; break; }
            }
            tmp[s] = 0;
            if (ok) { obs->mask_ptr1_loc[1][s] = 1; obs->mask_loc[1] = 1; }
        } else {
            int old_k = st[s];
            tmp[s] = 0;
            if (config_covers_all_v4(ins, tmp) && !is_config_tabu_v4(eng, config_zobrist_hash_v4(ins, tmp))) {
                obs->mask_ptr1_loc[1][s] = 1;
                obs->mask_loc[1] = 1;
            }
            tmp[s] = old_k;
        }
    }

    /* L3 (loc_op=2): Consol-2to1 (SABS + SABS -> DABS) */
    for (int s1 = 0; s1 < S; s1++) {
        if (st[s1] != 1) continue;
        uint8_t m2[V4_MAX_STATIONS];
        compute_loc_ptr2_mask_v4(eng, 2, s1, m2);
        for (int s2 = 0; s2 < S; s2++) {
            if (m2[s2]) { obs->mask_ptr1_loc[2][s1] = 1; obs->mask_loc[2] = 1; break; }
        }
    }

    /* L4 (loc_op=3): Deconsol-1to2 (DABS -> SABS + SABS) */
    for (int s1 = 0; s1 < S; s1++) {
        if (st[s1] != 2) continue;
        for (int s2 = 0; s2 < S; s2++) {
            if (s2 == s1 || st[s2] != 0) continue;
            tmp[s1] = 1; tmp[s2] = 1;
            if (config_covers_all_v4(ins, tmp) && !is_config_tabu_v4(eng, config_zobrist_hash_v4(ins, tmp))) {
                obs->mask_ptr1_loc[3][s1] = 1;
                obs->mask_loc[3] = 1;
                tmp[s1] = 2; tmp[s2] = 0;
                break;
            }
            tmp[s1] = 2; tmp[s2] = 0;
        }
    }

    /* L5 (loc_op=4): Pool-UFLP-Jump (cooldown >= 15, ablation flag check, no pointer) */
    if (S >= 2 && !(eng->op_mask_flags & V4_FLAG_DISABLE_L5) && eng->steps_since_l5 >= 15) {
        obs->mask_loc[4] = 1;
    }

    /* L6 (loc_op=5): Aero-Anchor-Swap (open s1 <-> closed s2) */
    for (int s1 = 0; s1 < S; s1++) {
        if (st[s1] == 0) continue;
        uint8_t m2[V4_MAX_STATIONS];
        compute_loc_ptr2_mask_v4(eng, 5, s1, m2);
        for (int s2 = 0; s2 < S; s2++) {
            if (m2[s2]) { obs->mask_ptr1_loc[5][s1] = 1; obs->mask_loc[5] = 1; break; }
        }
    }

    /* L7 (loc_op=6): Dual-Tier-RightSize & Eject (SABS <-> DABS + 1-close+1-upgrade) */
    for (int s1 = 0; s1 < S; s1++) {
        if (st[s1] == 2) {
            tmp[s1] = 1;
            if (config_covers_all_v4(ins, tmp) && !is_config_tabu_v4(eng, config_zobrist_hash_v4(ins, tmp))) {
                obs->mask_ptr1_loc[6][s1] = 1;
                obs->mask_loc[6] = 1;
            }
            tmp[s1] = 2;
        } else if (st[s1] == 1) {
            int ok = 0;
            /* Pure upgrade s1: 1 -> 2 */
            tmp[s1] = 2;
            if (!is_config_tabu_v4(eng, config_zobrist_hash_v4(ins, tmp))) ok = 1;
            /* Or ejection purge: s1: 1 -> 2 and some open s2 -> 0 */
            if (!ok) {
                for (int s2 = 0; s2 < S; s2++) {
                    if (s2 == s1 || st[s2] == 0) continue;
                    int old2 = st[s2];
                    tmp[s2] = 0;
                    if (config_covers_all_v4(ins, tmp) && !is_config_tabu_v4(eng, config_zobrist_hash_v4(ins, tmp))) {
                        ok = 1;
                        tmp[s2] = old2;
                        break;
                    }
                    tmp[s2] = old2;
                }
            }
            tmp[s1] = 1;
            if (ok) { obs->mask_ptr1_loc[6][s1] = 1; obs->mask_loc[6] = 1; }
        }
    }
}

/* =========================================================================
 * 4. Shared Zero-Discard Trip Re-Anchoring & Config Transition Engine
 * ========================================================================= */
typedef struct {
    int len;
    int nodes[V4_MAX_TRIP_LEN];
    int orig_di;
    int pref_si;
    double orig_energy;
} DisplacedTripV4;

/* Re-anchor one displaced trip onto best covering open (s, di) with preference order */
static void place_displaced_trip_v4(const ALNSInstanceV4 *ins, ALNSSolutionV4 *sol,
                                    const DisplacedTripV4 *dt,
                                    int *unrouted_tids, int *n_unrouted) {
    const EnvInstanceV4 *base = &ins->base;
    int S = base->n_stations;

    /* Rank all open (s, di) candidates */
    int c_si[V4_MAX_STATIONS * 2], c_di[V4_MAX_STATIONS * 2];
    double c_sc[V4_MAX_STATIONS * 2];
    int nc = 0;

    for (int s = 0; s < S; s++) {
        int kind = sol->station_types[s];
        if (!kind) continue;
        int depot_id = base->station_ids[s];
        double rad = (kind == 2) ? base->large_rad : base->small_rad;

        int n_out = 0;
        double sum_rt = 0.0;
        for (int i = 0; i < dt->len; i++) {
            int nid = dt->nodes[i];
            if (base->dist[depot_id][nid] > rad) n_out++;
            int j = ins->node_to_tidx[nid];
            sum_rt += (j >= 0 && ins->st_rt_min[s][j] < 1e8) ? ins->st_rt_min[s][j] : 50.0;
        }
        if (n_out >= 2 || (n_out == 1 && dt->len == 1)) continue;

        int d_start = (kind == 2) ? 0 : 1;
        for (int di = d_start; di <= 1; di++) {
            double max_dur = (kind == 2) ? base->large_dur : base->small_dur;
            double util = sol->dr_time[s][di] / (max_dur > 1.0 ? max_dur : 1.0);
            double sc = sum_rt + (double)n_out * 18.0 + util * 12.0;
            if (s == dt->pref_si) sc -= 8.0;
            /* Role inheritance: prefer LD for high-energy trips, SD for low-energy trips */
            if (kind == 2) {
                if (dt->orig_energy > base->small_bat * 0.92 && di == 0) sc -= 6.0;
                if (dt->orig_energy <= base->small_bat * 0.85 && di == 1) sc -= 3.0;
            }
            c_si[nc] = s;
            c_di[nc] = di;
            c_sc[nc] = sc;
            nc++;
        }
    }

    for (int a = 0; a < nc - 1; a++) {
        int bm = a;
        for (int b = a + 1; b < nc; b++) {
            if (c_sc[b] < c_sc[bm]) bm = b;
        }
        if (bm != a) {
            double ts = c_sc[a]; c_sc[a] = c_sc[bm]; c_sc[bm] = ts;
            int ti = c_si[a]; c_si[a] = c_si[bm]; c_si[bm] = ti;
            int td = c_di[a]; c_di[a] = c_di[bm]; c_di[bm] = td;
        }
    }

    int max_try = (nc < 6) ? nc : 6;
    for (int ci = 0; ci < max_try; ci++) {
        int peeled_before = *n_unrouted;
        if (reanchor_trip_v4(ins, sol, dt->nodes, dt->len, c_si[ci], c_di[ci], unrouted_tids, n_unrouted)) {
            /* If we anchored without peeling, or this was the best available, keep it */
            (void)peeled_before;
            return;
        }
    }

    /* Fallback: unroute all nodes in this trip */
    for (int i = 0; i < dt->len; i++) {
        unrouted_tids[(*n_unrouted)++] = dt->nodes[i];
    }
}

/* Migrate boundary trips from neighboring stations to a newly opened or upgraded hub s_new */
static void attract_boundary_trips_v4(const ALNSInstanceV4 *ins, ALNSSolutionV4 *sol, int s_new) {
    const EnvInstanceV4 *base = &ins->base;
    int S = base->n_stations;
    int k_new = sol->station_types[s_new];
    if (!k_new) return;
    int depot_new = base->station_ids[s_new];
    double rad_new = (k_new == 2) ? base->large_rad : base->small_rad;

    for (int s = 0; s < S; s++) {
        if (s == s_new || sol->station_types[s] == 0) continue;
        int moved_any = 0;
        for (int di = 0; di < 2; di++) {
            int nt = sol->n_trips[s][di];
            for (int tr = 0; tr < nt; tr++) {
                int L = sol->trip_len[s][di][tr];
                if (L <= 0) continue;
                const int *nodes = sol->trips[s][di][tr];
                int all_cov = 1;
                double sum_old = 0.0, sum_new = 0.0;
                for (int i = 0; i < L; i++) {
                    int nid = nodes[i];
                    if (base->dist[depot_new][nid] > rad_new) { all_cov = 0; break; }
                    int j = ins->node_to_tidx[nid];
                    if (j < 0) { all_cov = 0; break; }
                    sum_old += ins->st_rt_min[s][j];
                    sum_new += ins->st_rt_min[s_new][j];
                }
                if (!all_cov || sum_new >= 0.94 * sum_old) continue;

                int pref_di = (k_new == 2 && (di == 0 || sol->trip_energy[s][di][tr] > base->small_bat * 0.90)) ? 0 : 1;
                int peeled_dummy[4];
                int n_peel = 0;
                int old_nt = sol->n_trips[s_new][pref_di];
                double old_t = sol->dr_time[s_new][pref_di];
                uint8_t old_dirty = sol->dirty_station[s_new];
                if (reanchor_trip_v4(ins, sol, nodes, L, s_new, pref_di, peeled_dummy, &n_peel)) {
                    if (n_peel == 0) {
                        sol->trip_len[s][di][tr] = 0;
                        moved_any = 1;
                    } else {
                        /* Revert peeled attempt on boundary pull */
                        sol->n_trips[s_new][pref_di] = old_nt;
                        sol->dr_time[s_new][pref_di] = old_t;
                        sol->dirty_station[s_new] = old_dirty;
                    }
                }
            }
        }
        if (moved_any) {
            strip_empty_trips_v4(sol, s, 0);
            strip_empty_trips_v4(sol, s, 1);
            sol->dirty_station[s] = 1;
        }
    }
}

/* General zero-discard config transition: preserves all untouched stations, re-anchors displaced trips, repairs orphans */
static int apply_config_transition_v4(ALNSEngineV4 *eng, ALNSSolutionV4 *sol,
                                      const int *new_types, int pref_anchor_s, int use_r2) {
    const ALNSInstanceV4 *ins = &eng->ins;
    const EnvInstanceV4 *base = &ins->base;
    int S = base->n_stations;
    if (!config_covers_all_v4(ins, new_types)) return 0;

    DisplacedTripV4 disp[V4_MAX_NODES];
    int n_disp = 0;
    int newly_opened[V4_MAX_STATIONS];
    int n_opened = 0;

    for (int s = 0; s < S; s++) {
        int old_k = sol->station_types[s];
        int new_k = new_types[s];
        if (old_k == new_k) continue;

        if (old_k > 0 && new_k == 0) {
            /* Closed: displace all trips */
            for (int di = 0; di < 2; di++) {
                int nt = sol->n_trips[s][di];
                for (int tr = 0; tr < nt; tr++) {
                    int L = sol->trip_len[s][di][tr];
                    if (L <= 0 || n_disp >= V4_MAX_NODES) continue;
                    disp[n_disp].len = L;
                    memcpy(disp[n_disp].nodes, sol->trips[s][di][tr], sizeof(int) * (size_t)L);
                    disp[n_disp].orig_di = di;
                    disp[n_disp].pref_si = pref_anchor_s;
                    disp[n_disp].orig_energy = sol->trip_energy[s][di][tr];
                    n_disp++;
                }
                sol->n_trips[s][di] = 0;
                sol->dr_time[s][di] = 0.0;
            }
            sol->station_types[s] = 0;
            sol->dirty_station[s] = 1;
        } else if (old_k == 2 && new_k == 1) {
            /* Downgraded DABS -> SABS: displace all LD trips + out-of-small-rad / over-dur SD trips */
            int depot_id = base->station_ids[s];
            for (int tr = 0; tr < sol->n_trips[s][0]; tr++) {
                int L = sol->trip_len[s][0][tr];
                if (L <= 0 || n_disp >= V4_MAX_NODES) continue;
                disp[n_disp].len = L;
                memcpy(disp[n_disp].nodes, sol->trips[s][0][tr], sizeof(int) * (size_t)L);
                disp[n_disp].orig_di = 0;
                disp[n_disp].pref_si = (pref_anchor_s >= 0) ? pref_anchor_s : s;
                disp[n_disp].orig_energy = sol->trip_energy[s][0][tr];
                n_disp++;
            }
            sol->n_trips[s][0] = 0;
            sol->dr_time[s][0] = 0.0;

            double t_keep = 0.0;
            for (int tr = 0; tr < sol->n_trips[s][1]; tr++) {
                int L = sol->trip_len[s][1][tr];
                if (L <= 0) continue;
                int ok_keep = 1;
                for (int i = 0; i < L; i++) {
                    if (base->dist[depot_id][sol->trips[s][1][tr][i]] > base->small_rad) { ok_keep = 0; break; }
                }
                double te = 0.0, eng_tmp = 0.0, fly_tmp = 0.0;
                if (ok_keep) {
                    ok_keep = eval_single_trip_v4(base, depot_id, sol->trips[s][1][tr], L, t_keep,
                                                  base->small_bat, &te, &eng_tmp, &fly_tmp)
                              && (te <= base->small_dur);
                }
                if (ok_keep) {
                    t_keep = te;
                } else {
                    if (n_disp < V4_MAX_NODES) {
                        disp[n_disp].len = L;
                        memcpy(disp[n_disp].nodes, sol->trips[s][1][tr], sizeof(int) * (size_t)L);
                        disp[n_disp].orig_di = 1;
                        disp[n_disp].pref_si = pref_anchor_s;
                        disp[n_disp].orig_energy = sol->trip_energy[s][1][tr];
                        n_disp++;
                    }
                    sol->trip_len[s][1][tr] = 0;
                }
            }
            strip_empty_trips_v4(sol, s, 1);
            sol->station_types[s] = 1;
            sol->dr_time[s][1] = t_keep;
            sol->dirty_station[s] = 2;
        } else if (old_k == 1 && new_k == 2) {
            /* Upgraded SABS -> DABS: keep existing SD trips intact */
            sol->station_types[s] = 2;
            sol->n_trips[s][0] = 0;
            sol->dr_time[s][0] = 0.0;
            sol->dirty_station[s] = 2;
            newly_opened[n_opened++] = s;
        } else if (old_k == 0 && new_k > 0) {
            /* Newly opened */
            sol->station_types[s] = new_k;
            sol->n_trips[s][0] = 0;
            sol->n_trips[s][1] = 0;
            sol->dr_time[s][0] = 0.0;
            sol->dr_time[s][1] = 0.0;
            sol->dirty_station[s] = 2;
            newly_opened[n_opened++] = s;
        }
    }

    /* Sort displaced trips descending by energy so heavy trips anchor first onto LD */
    for (int a = 0; a < n_disp - 1; a++) {
        int bm = a;
        for (int b = a + 1; b < n_disp; b++) {
            if (disp[b].orig_energy > disp[bm].orig_energy) bm = b;
        }
        if (bm != a) {
            DisplacedTripV4 tmp = disp[a]; disp[a] = disp[bm]; disp[bm] = tmp;
        }
    }

    int unrouted[V4_MAX_NODES];
    int n_unrouted = 0;
    for (int i = 0; i < n_disp; i++) {
        place_displaced_trip_v4(ins, sol, &disp[i], unrouted, &n_unrouted);
    }

    /* Attract boundary trips to newly opened/upgraded hubs when no big displacement occurred */
    if (n_opened > 0 && n_disp == 0) {
        for (int i = 0; i < n_opened; i++) {
            attract_boundary_trips_v4(ins, sol, newly_opened[i]);
        }
    }

    /* Evaluate dirty stations before repair so repair sees clean station telemetry */
    for (int s = 0; s < S; s++) {
        if (sol->dirty_station[s]) {
            strip_empty_trips_v4(sol, s, 0);
            strip_empty_trips_v4(sol, s, 1);
            eval_station_v4(ins, sol, s);
        }
    }

    if (n_unrouted > 0) {
        int rep_ok = use_r2
            ? repair_r2_regret_v4(eng, sol, unrouted, n_unrouted)
            : repair_r1_greedy_v4(eng, sol, unrouted, n_unrouted);
        if (!rep_ok) {
            sol->feasible = 0;
            return 0;
        }
    }

    for (int s = 0; s < S; s++) {
        if (sol->dirty_station[s]) {
            strip_empty_trips_v4(sol, s, 0);
            strip_empty_trips_v4(sol, s, 1);
            eval_station_v4(ins, sol, s);
        }
    }
    recompute_solution_totals_v4(ins, sol);
    if (sol->feasible) {
        push_config_tabu_v4(eng, config_zobrist_hash_v4(ins, sol->station_types));
    }
    return sol->feasible;
}

/* =========================================================================
 * 5. Individual Strictly Orthogonal Location Operators (L1..L7)
 * ========================================================================= */

/* ---- L1 (loc_op = 0): TBSA-CompExch (Depth-2 Tabu Composite Config Tree) ---- */
static int loc_op_l1_tbsa_v4(ALNSEngineV4 *eng, ALNSSolutionV4 *sol) {
    const ALNSInstanceV4 *ins = &eng->ins;
    int S = ins->base.n_stations;
    if (S < 2) return 0;

    int cur_cfg[V4_MAX_STATIONS];
    memcpy(cur_cfg, sol->station_types, sizeof(int) * (size_t)S);
    uint64_t cur_h = config_zobrist_hash_v4(ins, cur_cfg);

    /* Collect top-12 depth-1 single-site neighbors */
    int d1_cfgs[16][V4_MAX_STATIONS];
    double d1_sc[16];
    int n_d1 = 0;

    for (int s = 0; s < S; s++) {
        int old_k = cur_cfg[s];
        for (int nk = 0; nk <= 2; nk++) {
            if (nk == old_k) continue;
            int tmp[V4_MAX_STATIONS];
            memcpy(tmp, cur_cfg, sizeof(int) * (size_t)S);
            tmp[s] = nk;
            double sc = score_config_proxy_v4(ins, tmp);
            /* Allow slightly uncovered depth-1 nodes ONLY when opening/upgrading happens at depth-2?
             * Better: keep depth-1 cover-safe OR single-close that can be healed by depth-2 upgrade/open. */
            if (sc >= 1e17 && nk > old_k) continue;
            if (sc >= 1e17) sc = 1e6 + alns_station_fixed_cost_v4(&ins->base, nk);
            int pos = n_d1;
            if (n_d1 < 12) { n_d1++; }
            else if (sc >= d1_sc[11]) { continue; }
            else { pos = 11; }
            while (pos > 0 && sc < d1_sc[pos - 1]) {
                d1_sc[pos] = d1_sc[pos - 1];
                memcpy(d1_cfgs[pos], d1_cfgs[pos - 1], sizeof(int) * (size_t)S);
                pos--;
            }
            d1_sc[pos] = sc;
            memcpy(d1_cfgs[pos], tmp, sizeof(int) * (size_t)S);
        }
    }

    /* Expand depth-2 composite moves (strictly cover-safe, non-tabu, != cur_cfg) */
    int d2_cfgs[8][V4_MAX_STATIONS];
    uint64_t d2_hash[8];
    double d2_sc[8];
    int n_d2 = 0;

    for (int i = 0; i < n_d1; i++) {
        for (int s2 = 0; s2 < S; s2++) {
            int k2_old = d1_cfgs[i][s2];
            for (int nk2 = 0; nk2 <= 2; nk2++) {
                if (nk2 == k2_old) continue;
                int tmp[V4_MAX_STATIONS];
                memcpy(tmp, d1_cfgs[i], sizeof(int) * (size_t)S);
                tmp[s2] = nk2;
                /* Must differ in >= 2 sites from cur_cfg (composite!) */
                int diffs = 0;
                for (int u = 0; u < S; u++) if (tmp[u] != cur_cfg[u]) diffs++;
                if (diffs < 2) continue;
                uint64_t h = config_zobrist_hash_v4(ins, tmp);
                if (h == cur_h || is_config_tabu_v4(eng, h)) continue;
                if (!config_covers_all_v4(ins, tmp)) continue;
                int dup = 0;
                for (int c = 0; c < n_d2; c++) { if (d2_hash[c] == h) { dup = 1; break; } }
                if (dup) continue;

                double sc = score_config_proxy_v4(ins, tmp);
                if (sc >= 1e17) continue;
                int pos = n_d2;
                if (n_d2 < 8) { n_d2++; }
                else if (sc >= d2_sc[7]) { continue; }
                else { pos = 7; }
                while (pos > 0 && sc < d2_sc[pos - 1]) {
                    d2_sc[pos] = d2_sc[pos - 1];
                    d2_hash[pos] = d2_hash[pos - 1];
                    memcpy(d2_cfgs[pos], d2_cfgs[pos - 1], sizeof(int) * (size_t)S);
                    pos--;
                }
                d2_sc[pos] = sc;
                d2_hash[pos] = h;
                memcpy(d2_cfgs[pos], tmp, sizeof(int) * (size_t)S);
            }
        }
    }

    if (n_d2 == 0) return 0;

    /* Evaluate top-2 distinct depth-2 children cleanly without blowing stack */
    int n_try = (n_d2 < 2) ? n_d2 : 2;
    if (n_try == 1) {
        return apply_config_transition_v4(eng, sol, d2_cfgs[0], -1, 1);
    }

    ALNSSolutionV4 *base_bak = (ALNSSolutionV4 *)malloc(sizeof(ALNSSolutionV4));
    ALNSSolutionV4 *best_child = (ALNSSolutionV4 *)malloc(sizeof(ALNSSolutionV4));
    if (!base_bak || !best_child) {
        free(base_bak);
        free(best_child);
        return apply_config_transition_v4(eng, sol, d2_cfgs[0], -1, 1);
    }
    *base_bak = *sol;
    int has_best = 0;
    double best_c = 1e18;

    for (int t = 0; t < n_try; t++) {
        *sol = *base_bak;
        if (apply_config_transition_v4(eng, sol, d2_cfgs[t], -1, 1) && sol->feasible) {
            if (!has_best || sol->total_cost < best_c) {
                *best_child = *sol;
                best_c = sol->total_cost;
                has_best = 1;
            }
        }
    }

    if (has_best) {
        *sol = *best_child;
    } else {
        *sol = *base_bak;
    }
    free(base_bak);
    free(best_child);
    return has_best ? 1 : 0;
}

/* ---- L2 (loc_op = 1): RI-OpenClose (Pure Cardinality +-1) ---- */
static int loc_op_l2_openclose_v4(ALNSEngineV4 *eng, ALNSSolutionV4 *sol, int ptr_s1) {
    const ALNSInstanceV4 *ins = &eng->ins;
    int S = ins->base.n_stations;
    int new_types[V4_MAX_STATIONS];
    memcpy(new_types, sol->station_types, sizeof(int) * (size_t)S);

    double pi[V4_MAX_NODES];
    compute_shadow_prices_v4(eng, sol, pi);

    int s1 = ptr_s1;
    int chosen_tier = 0;

    if (s1 < 0 || s1 >= S) {
        /* Strong Non-Pointer Heuristic Scorer: rank all legal open/close moves by reduced cost & saving */
        int cand_s[V4_MAX_STATIONS], cand_k[V4_MAX_STATIONS];
        double cand_sc[V4_MAX_STATIONS];
        int nc = 0;

        for (int s = 0; s < S; s++) {
            if (sol->station_types[s] == 0) {
                double rc1 = station_open_reduced_cost_v4(eng, sol, pi, s, 1);
                double rc2 = station_open_reduced_cost_v4(eng, sol, pi, s, 2);
                int bk = (rc2 < rc1 - 1.5) ? 2 : 1;
                double bsc = (bk == 2) ? rc2 : rc1;
                new_types[s] = bk;
                if (is_config_tabu_v4(eng, config_zobrist_hash_v4(ins, new_types))) {
                    bk = 3 - bk;
                    bsc = (bk == 2) ? rc2 : rc1;
                    new_types[s] = bk;
                    if (is_config_tabu_v4(eng, config_zobrist_hash_v4(ins, new_types))) {
                        new_types[s] = 0;
                        continue;
                    }
                }
                new_types[s] = 0;
                cand_s[nc] = s; cand_k[nc] = bk; cand_sc[nc] = bsc;
                nc++;
            } else if (loc_can_close_v4(ins, sol->station_types, s)) {
                int old_k = sol->station_types[s];
                new_types[s] = 0;
                int tab = is_config_tabu_v4(eng, config_zobrist_hash_v4(ins, new_types));
                new_types[s] = old_k;
                if (tab) continue;
                double sc = station_close_delta_score_v4(eng, sol, s);
                cand_s[nc] = s; cand_k[nc] = 0; cand_sc[nc] = sc;
                nc++;
            }
        }
        if (nc == 0) return 0;
        /* Sort ascending (most negative = best), RCL top-2 with 75%/25% bias */
        for (int a = 0; a < nc - 1; a++) {
            int bm = a;
            for (int b = a + 1; b < nc; b++) if (cand_sc[b] < cand_sc[bm]) bm = b;
            if (bm != a) {
                double ts = cand_sc[a]; cand_sc[a] = cand_sc[bm]; cand_sc[bm] = ts;
                int t1 = cand_s[a]; cand_s[a] = cand_s[bm]; cand_s[bm] = t1;
                int t2 = cand_k[a]; cand_k[a] = cand_k[bm]; cand_k[bm] = t2;
            }
        }
        int pick = (nc >= 2 && alns_rng_dbl(eng) < 0.25) ? 1 : 0;
        s1 = cand_s[pick];
        chosen_tier = cand_k[pick];
    } else {
        if (sol->station_types[s1] == 0) {
            double rc1 = station_open_reduced_cost_v4(eng, sol, pi, s1, 1);
            double rc2 = station_open_reduced_cost_v4(eng, sol, pi, s1, 2);
            chosen_tier = (rc2 < rc1 - 1.5) ? 2 : 1;
            new_types[s1] = chosen_tier;
            if (is_config_tabu_v4(eng, config_zobrist_hash_v4(ins, new_types))) {
                chosen_tier = 3 - chosen_tier;
            }
            new_types[s1] = 0;
        } else {
            if (!loc_can_close_v4(ins, sol->station_types, s1)) return 0;
            chosen_tier = 0;
        }
    }

    new_types[s1] = chosen_tier;
    return apply_config_transition_v4(eng, sol, new_types, (chosen_tier > 0) ? s1 : -1, 1);
}

/* ---- L3 (loc_op = 2): Consol-2to1 (SABS + SABS -> DABS, inner-SD / outer-LD inheritance) ---- */
static int loc_op_l3_consol_v4(ALNSEngineV4 *eng, ALNSSolutionV4 *sol, int ptr_s1, int ptr_s2) {
    const ALNSInstanceV4 *ins = &eng->ins;
    const EnvInstanceV4 *base = &ins->base;
    int S = base->n_stations;

    int s_keep = -1, s_close = -1;

    if (ptr_s1 >= 0 && ptr_s1 < S && ptr_s2 >= 0 && ptr_s2 < S && ptr_s1 != ptr_s2) {
        if (loc_can_consol_v4(ins, sol->station_types, ptr_s1, ptr_s2)) {
            s_keep = ptr_s1; s_close = ptr_s2;
        } else if (loc_can_consol_v4(ins, sol->station_types, ptr_s2, ptr_s1)) {
            s_keep = ptr_s2; s_close = ptr_s1;
        } else {
            return 0;
        }
    } else {
        /* Heuristic scorer (either globally or fixing s_keep = ptr_s1) */
        double best_sc = 1e18;
        int start_i = (ptr_s1 >= 0 && ptr_s1 < S) ? ptr_s1 : 0;
        int end_i = (ptr_s1 >= 0 && ptr_s1 < S) ? (ptr_s1 + 1) : S;
        int tmp[V4_MAX_STATIONS];
        memcpy(tmp, sol->station_types, sizeof(int) * (size_t)S);

        for (int a = start_i; a < end_i; a++) {
            if (sol->station_types[a] != 1) continue;
            for (int b = 0; b < S; b++) {
                if (b == a || sol->station_types[b] != 1) continue;
                tmp[a] = 2; tmp[b] = 0;
                uint64_t h = config_zobrist_hash_v4(ins, tmp);
                int ok = config_covers_all_v4(ins, tmp) && !is_config_tabu_v4(eng, h);
                tmp[a] = 1; tmp[b] = 1;
                if (!ok) continue;

                double comb_t = sol->dr_time[a][1] + sol->dr_time[b][1];
                double d_ab = base->dist[base->station_ids[a]][base->station_ids[b]];
                double ov = ins->st_overlap_frac[a][b];
                double load_pen = (comb_t > 1.85 * base->large_dur) ? (comb_t - 1.85 * base->large_dur) * 2.0 : 0.0;
                double sc = d_ab / (ins->mean_st_dist > 1.0 ? ins->mean_st_dist : 1.0)
                          + 0.004 * comb_t + load_pen - 1.5 * ov;
                if (sc < best_sc) {
                    best_sc = sc;
                    s_keep = a;
                    s_close = b;
                }
            }
        }
    }

    if (s_keep < 0 || s_close < 0) return 0;

    /* Atomic role-inheriting consolidation: collect trips from both s_keep & s_close */
    DisplacedTripV4 pool[V4_MAX_TRIPS_PER_DRONE * 2];
    int n_pool = 0;
    int srcs[2] = { s_keep, s_close };
    for (int si_i = 0; si_i < 2; si_i++) {
        int s = srcs[si_i];
        int nt = sol->n_trips[s][1];
        for (int tr = 0; tr < nt; tr++) {
            int L = sol->trip_len[s][1][tr];
            if (L <= 0 || n_pool >= V4_MAX_TRIPS_PER_DRONE * 2) continue;
            pool[n_pool].len = L;
            memcpy(pool[n_pool].nodes, sol->trips[s][1][tr], sizeof(int) * (size_t)L);
            pool[n_pool].orig_di = 1;
            pool[n_pool].pref_si = s_keep;
            /* Score by max distance from s_keep + energy for LD/SD role split */
            double max_d = 0.0;
            for (int i = 0; i < L; i++) {
                double d = base->dist[base->station_ids[s_keep]][pool[n_pool].nodes[i]];
                if (d > max_d) max_d = d;
            }
            pool[n_pool].orig_energy = sol->trip_energy[s][1][tr] + (max_d > base->small_rad ? 1.0 : 0.0);
            n_pool++;
        }
        sol->n_trips[s][0] = 0; sol->n_trips[s][1] = 0;
        sol->dr_time[s][0] = 0.0; sol->dr_time[s][1] = 0.0;
    }

    sol->station_types[s_keep] = 2;
    sol->station_types[s_close] = 0;
    sol->dirty_station[s_keep] = 2;
    sol->dirty_station[s_close] = 1;

    /* Sort descending by energy/outer-reach -> outer/heavy go to LD (di=0), inner/light go to SD (di=1) */
    for (int a = 0; a < n_pool - 1; a++) {
        int bm = a;
        for (int b = a + 1; b < n_pool; b++) {
            if (pool[b].orig_energy > pool[bm].orig_energy) bm = b;
        }
        if (bm != a) { DisplacedTripV4 t = pool[a]; pool[a] = pool[bm]; pool[bm] = t; }
    }

    int unrouted[V4_MAX_NODES];
    int n_unrouted = 0;
    int depot_keep = base->station_ids[s_keep];

    for (int i = 0; i < n_pool; i++) {
        int outer = 0;
        for (int k = 0; k < pool[i].len; k++) {
            if (base->dist[depot_keep][pool[i].nodes[k]] > base->small_rad * 0.85) outer = 1;
        }
        int pref_d = (outer || pool[i].orig_energy > base->small_bat * 0.85
                      || sol->dr_time[s_keep][0] <= sol->dr_time[s_keep][1]) ? 0 : 1;
        int alt_d = 1 - pref_d;
        if (reanchor_trip_v4(ins, sol, pool[i].nodes, pool[i].len, s_keep, pref_d, unrouted, &n_unrouted)) {
            continue;
        }
        if (reanchor_trip_v4(ins, sol, pool[i].nodes, pool[i].len, s_keep, alt_d, unrouted, &n_unrouted)) {
            continue;
        }
        place_displaced_trip_v4(ins, sol, &pool[i], unrouted, &n_unrouted);
    }

    for (int s = 0; s < S; s++) {
        if (sol->dirty_station[s]) {
            strip_empty_trips_v4(sol, s, 0);
            strip_empty_trips_v4(sol, s, 1);
            eval_station_v4(ins, sol, s);
        }
    }
    if (n_unrouted > 0) {
        int rep_ok = (n_unrouted > 6)
            ? repair_r1_greedy_v4(eng, sol, unrouted, n_unrouted)
            : repair_r2_regret_v4(eng, sol, unrouted, n_unrouted);
        if (!rep_ok) {
            sol->feasible = 0;
            return 0;
        }
    }
    for (int s = 0; s < S; s++) {
        if (sol->dirty_station[s]) {
            strip_empty_trips_v4(sol, s, 0);
            strip_empty_trips_v4(sol, s, 1);
            eval_station_v4(ins, sol, s);
        }
    }
    recompute_solution_totals_v4(ins, sol);
    if (sol->feasible) push_config_tabu_v4(eng, config_zobrist_hash_v4(ins, sol->station_types));
    return sol->feasible;
}

/* ---- L4 (loc_op = 3): Deconsol-1to2 (DABS -> SABS + SABS along principal stem axis) ---- */
static int loc_op_l4_deconsol_v4(ALNSEngineV4 *eng, ALNSSolutionV4 *sol, int ptr_s1) {
    const ALNSInstanceV4 *ins = &eng->ins;
    const EnvInstanceV4 *base = &ins->base;
    int S = base->n_stations;

    int s_split = -1, s_open = -1;
    double best_sc = 1e18;
    int start_i = (ptr_s1 >= 0 && ptr_s1 < S) ? ptr_s1 : 0;
    int end_i = (ptr_s1 >= 0 && ptr_s1 < S) ? (ptr_s1 + 1) : S;

    int tmp[V4_MAX_STATIONS];
    memcpy(tmp, sol->station_types, sizeof(int) * (size_t)S);

    for (int a = start_i; a < end_i; a++) {
        if (sol->station_types[a] != 2) continue;
        double util_a = (sol->dr_time[a][0] + sol->dr_time[a][1]) / (2.0 * base->large_dur);
        double drag_a = sol->st_drag_ratio[a];
        for (int b = 0; b < S; b++) {
            if (b == a || sol->station_types[b] != 0) continue;
            tmp[a] = 1; tmp[b] = 1;
            uint64_t h = config_zobrist_hash_v4(ins, tmp);
            int ok = config_covers_all_v4(ins, tmp) && !is_config_tabu_v4(eng, h);
            tmp[a] = 2; tmp[b] = 0;
            if (!ok) continue;

            double d_ab = base->dist[base->station_ids[a]][base->station_ids[b]];
            double ov = ins->st_overlap_frac[a][b];
            double sc = d_ab / (ins->mean_st_dist > 1.0 ? ins->mean_st_dist : 1.0)
                      - 2.0 * util_a - 1.5 * drag_a - 1.2 * ov;
            if (sc < best_sc) {
                best_sc = sc;
                s_split = a;
                s_open = b;
            }
        }
    }
    if (s_split < 0 || s_open < 0) return 0;

    /* Collect all trips from s_split (both LD & SD) */
    DisplacedTripV4 pool[V4_MAX_TRIPS_PER_DRONE * 2];
    int n_pool = 0;
    for (int di = 0; di < 2; di++) {
        int nt = sol->n_trips[s_split][di];
        for (int tr = 0; tr < nt; tr++) {
            int L = sol->trip_len[s_split][di][tr];
            if (L <= 0 || n_pool >= V4_MAX_TRIPS_PER_DRONE * 2) continue;
            pool[n_pool].len = L;
            memcpy(pool[n_pool].nodes, sol->trips[s_split][di][tr], sizeof(int) * (size_t)L);
            pool[n_pool].orig_di = di;
            pool[n_pool].orig_energy = sol->trip_energy[s_split][di][tr];
            n_pool++;
        }
        sol->n_trips[s_split][di] = 0;
        sol->dr_time[s_split][di] = 0.0;
    }

    sol->station_types[s_split] = 1;
    sol->station_types[s_open] = 1;
    sol->n_trips[s_open][0] = 0; sol->n_trips[s_open][1] = 0;
    sol->dr_time[s_open][0] = 0.0; sol->dr_time[s_open][1] = 0.0;
    sol->dirty_station[s_split] = 2;
    sol->dirty_station[s_open] = 2;

    int id_a = base->station_ids[s_split];
    int id_b = base->station_ids[s_open];
    double ax = base->x[id_b] - base->x[id_a];
    double ay = base->y[id_b] - base->y[id_a];
    double midx = 0.5 * (base->x[id_a] + base->x[id_b]);
    double midy = 0.5 * (base->y[id_a] + base->y[id_b]);

    int unrouted[V4_MAX_NODES];
    int n_unrouted = 0;

    for (int i = 0; i < n_pool; i++) {
        int L = pool[i].len;
        const int *nodes = pool[i].nodes;

        /* Determine if high-energy LD trip needs splitting at its highest-energy arc */
        if (pool[i].orig_di == 0 && L >= 3 && pool[i].orig_energy > base->small_bat * 0.96) {
            int best_cut = 1;
            double max_arc = -1.0;
            for (int k = 0; k < L - 1; k++) {
                double arc_d = base->dist[nodes[k]][nodes[k + 1]];
                if (arc_d > max_arc) { max_arc = arc_d; best_cut = k + 1; }
            }
            int sub_starts[2] = { 0, best_cut };
            int sub_lens[2] = { best_cut, L - best_cut };
            for (int h = 0; h < 2; h++) {
                DisplacedTripV4 sub;
                sub.len = sub_lens[h];
                for (int k = 0; k < sub.len; k++) sub.nodes[k] = nodes[sub_starts[h] + k];
                sub.orig_di = 1;
                sub.orig_energy = 0.5 * pool[i].orig_energy;
                double cx = 0.0, cy = 0.0;
                for (int k = 0; k < sub.len; k++) { cx += base->x[sub.nodes[k]]; cy += base->y[sub.nodes[k]]; }
                cx /= (double)sub.len; cy /= (double)sub.len;
                double proj = (cx - midx) * ax + (cy - midy) * ay;
                int first_s = (proj >= 0.0) ? s_open : s_split;
                int second_s = (first_s == s_open) ? s_split : s_open;
                sub.pref_si = first_s;
                if (!reanchor_trip_v4(ins, sol, sub.nodes, sub.len, first_s, 1, unrouted, &n_unrouted)) {
                    if (!reanchor_trip_v4(ins, sol, sub.nodes, sub.len, second_s, 1, unrouted, &n_unrouted)) {
                        place_displaced_trip_v4(ins, sol, &sub, unrouted, &n_unrouted);
                    }
                }
            }
            continue;
        }

        /* Partition along principal stem axis s_split -> s_open */
        double cx = 0.0, cy = 0.0;
        for (int k = 0; k < L; k++) { cx += base->x[nodes[k]]; cy += base->y[nodes[k]]; }
        cx /= (double)L; cy /= (double)L;
        double proj = (cx - midx) * ax + (cy - midy) * ay;
        int first_s = (proj >= 0.0) ? s_open : s_split;
        int second_s = (first_s == s_open) ? s_split : s_open;
        pool[i].pref_si = first_s;

        if (!reanchor_trip_v4(ins, sol, nodes, L, first_s, 1, unrouted, &n_unrouted)) {
            if (!reanchor_trip_v4(ins, sol, nodes, L, second_s, 1, unrouted, &n_unrouted)) {
                place_displaced_trip_v4(ins, sol, &pool[i], unrouted, &n_unrouted);
            }
        }
    }

    for (int s = 0; s < S; s++) {
        if (sol->dirty_station[s]) {
            strip_empty_trips_v4(sol, s, 0);
            strip_empty_trips_v4(sol, s, 1);
            eval_station_v4(ins, sol, s);
        }
    }
    if (n_unrouted > 0) {
        int rep_ok = (n_unrouted > 6)
            ? repair_r1_greedy_v4(eng, sol, unrouted, n_unrouted)
            : repair_r2_regret_v4(eng, sol, unrouted, n_unrouted);
        if (!rep_ok) {
            sol->feasible = 0;
            return 0;
        }
    }
    for (int s = 0; s < S; s++) {
        if (sol->dirty_station[s]) {
            strip_empty_trips_v4(sol, s, 0);
            strip_empty_trips_v4(sol, s, 1);
            eval_station_v4(ins, sol, s);
        }
    }
    recompute_solution_totals_v4(ins, sol);
    if (sol->feasible) push_config_tabu_v4(eng, config_zobrist_hash_v4(ins, sol->station_types));
    return sol->feasible;
}

/* ---- L5 (loc_op = 4): Pool-UFLP-Jump (Pure-C uint64_t Bitmask Exact Trip-Cluster BnB) ---- */
#define V4_L5_MAX_TRIPS 64
#define V4_L5_MAX_BB_NODES 50000
#define V4_L5_MAX_MS 1.8

typedef struct {
    const ALNSInstanceV4 *ins;
    const ALNSEngineV4 *eng;
    int S, M, nw;
    uint64_t cur_hash;
    int enforce_nogood;
    uint64_t full_trip_mask;
    uint64_t can_g[V4_MAX_STATIONS][3];
    uint64_t suffix_trip_union[V4_MAX_STATIONS + 1];
    uint64_t suffix_cov_union[V4_MAX_STATIONS + 1][V4_BITWORDS];
    double cost_g[V4_L5_MAX_TRIPS][V4_MAX_STATIONS][3];
    double dur_g[V4_L5_MAX_TRIPS][V4_MAX_STATIONS][3];
    uint8_t rev_g[V4_L5_MAX_TRIPS][V4_MAX_STATIONS][3];
    uint8_t sd_ok_g[V4_L5_MAX_TRIPS][V4_MAX_STATIONS];
    double trip_min_cost[V4_L5_MAX_TRIPS];
    double fcs[3];
    double caps[3];
    double min_total_dur;

    double t0_ms;
    int nodes_visited;
    int aborted;

    int cur_cfg[V4_MAX_STATIONS];
    int best_found;
    double best_ub;
    int best_cfg[V4_MAX_STATIONS];
    int best_assign[V4_L5_MAX_TRIPS];
} L5UflpBnbCtxV4;

static void dfs_l5_uflp_v4(L5UflpBnbCtxV4 *ctx, int s_idx, uint64_t trip_cov,
                           const uint64_t *tgt_cov, double fc_so_far, double cap_so_far) {
    if (ctx->aborted) return;
    ctx->nodes_visited++;
    if (ctx->nodes_visited >= V4_L5_MAX_BB_NODES) {
        ctx->aborted = 1;
        return;
    }
    if ((ctx->nodes_visited & 255) == 0 && (alns_now_ms() - ctx->t0_ms >= V4_L5_MAX_MS)) {
        ctx->aborted = 1;
        return;
    }

    if ((trip_cov | ctx->suffix_trip_union[s_idx]) != ctx->full_trip_mask) return;
    const ALNSInstanceV4 *ins = ctx->ins;
    for (int w = 0; w < ctx->nw; w++) {
        if (((tgt_cov[w] | ctx->suffix_cov_union[s_idx][w]) & ins->all_targets_mask[w]) != ins->all_targets_mask[w]) {
            return;
        }
    }

    /* Admissible lower bound: fc_so_far + sum_g min_{chosen or future} cost_g */
    double lb = fc_so_far;
    for (int g = 0; g < ctx->M; g++) {
        double best_c = ctx->trip_min_cost[g];
        lb += best_c;
    }
    if (lb >= ctx->best_ub - 1e-6) return;

    if (s_idx == ctx->S) {
        if (cap_so_far < ctx->min_total_dur) return;
        uint64_t h = config_zobrist_hash_v4(ins, ctx->cur_cfg);
        if (ctx->enforce_nogood && h == ctx->cur_hash) return;
        if (h != ctx->cur_hash && is_config_tabu_v4(ctx->eng, h)) return;

        /* Assign each trip g to its cheapest open covering station respecting duration caps */
        double st_used[V4_MAX_STATIONS];
        memset(st_used, 0, sizeof(double) * (size_t)ctx->S);
        int assign[V4_L5_MAX_TRIPS];
        double tot_cost = fc_so_far;

        for (int g = 0; g < ctx->M; g++) {
            int best_s = -1;
            double best_c = 1e18;
            for (int s = 0; s < ctx->S; s++) {
                int k = ctx->cur_cfg[s];
                if (!k) continue;
                if (!(ctx->can_g[s][k] & (1ULL << g))) continue;
                double d_g = ctx->dur_g[g][s][k];
                if (st_used[s] + d_g > ctx->caps[k] + 1e-6) continue;
                double c_g = ctx->cost_g[g][s][k];
                if (c_g < best_c) { best_c = c_g; best_s = s; }
            }
            if (best_s < 0) return;
            assign[g] = best_s;
            st_used[best_s] += ctx->dur_g[g][best_s][ctx->cur_cfg[best_s]];
            tot_cost += best_c;
            if (tot_cost >= ctx->best_ub - 1e-6) return;
        }

        ctx->best_ub = tot_cost;
        ctx->best_found = 1;
        memcpy(ctx->best_cfg, ctx->cur_cfg, sizeof(int) * (size_t)ctx->S);
        memcpy(ctx->best_assign, assign, sizeof(int) * (size_t)ctx->M);
        return;
    }

    /* Try k = 0, 1, 2 (branching closed first encourages lower fixed cost!) */
    for (int k = 0; k < 3; k++) {
        ctx->cur_cfg[s_idx] = k;
        uint64_t next_tc = trip_cov | ctx->can_g[s_idx][k];
        uint64_t next_cov[V4_BITWORDS];
        for (int w = 0; w < ctx->nw; w++) next_cov[w] = tgt_cov[w] | ins->cov_mask[s_idx][k][w];
        dfs_l5_uflp_v4(ctx, s_idx + 1, next_tc, next_cov,
                       fc_so_far + ctx->fcs[k], cap_so_far + ctx->caps[k]);
        if (ctx->aborted) return;
    }
}

static int loc_op_l5_pool_uflp_v4(ALNSEngineV4 *eng, ALNSSolutionV4 *sol) {
    const ALNSInstanceV4 *ins = &eng->ins;
    const EnvInstanceV4 *base = &ins->base;
    int S = base->n_stations;
    if (S < 2) return 0;

    double t0 = alns_now_ms();

    /* Collect current trips (up to 64); overflow targets go to extra unrouted list */
    int tr_nodes[V4_L5_MAX_TRIPS][V4_MAX_TRIP_LEN];
    int tr_len[V4_L5_MAX_TRIPS];
    double tr_tstart[V4_L5_MAX_TRIPS];
    int M = 0;
    int extra_unrouted[V4_MAX_NODES];
    int n_extra = 0;

    for (int s = 0; s < S; s++) {
        if (sol->station_types[s] == 0) continue;
        for (int di = 0; di < 2; di++) {
            int nt = sol->n_trips[s][di];
            for (int tr = 0; tr < nt; tr++) {
                int L = sol->trip_len[s][di][tr];
                if (L <= 0) continue;
                if (M < V4_L5_MAX_TRIPS) {
                    tr_len[M] = L;
                    memcpy(tr_nodes[M], sol->trips[s][di][tr], sizeof(int) * (size_t)L);
                    tr_tstart[M] = sol->trip_t_start[s][di][tr];
                    M++;
                } else {
                    for (int k = 0; k < L; k++) extra_unrouted[n_extra++] = sol->trips[s][di][tr][k];
                }
            }
        }
    }
    if (M == 0) return 0;

    L5UflpBnbCtxV4 *ctx = (L5UflpBnbCtxV4 *)calloc(1, sizeof(L5UflpBnbCtxV4));
    if (!ctx) return 0;
    ctx->ins = ins;
    ctx->eng = eng;
    ctx->S = S;
    ctx->M = M;
    ctx->nw = ins->n_words;
    ctx->cur_hash = config_zobrist_hash_v4(ins, sol->station_types);
    ctx->enforce_nogood = (eng->stag_steps >= 6) ? 1 : 0;
    ctx->full_trip_mask = (M == 64) ? ~0ULL : ((1ULL << M) - 1ULL);
    ctx->fcs[0] = 0.0;
    ctx->fcs[1] = alns_station_fixed_cost_v4(base, 1);
    ctx->fcs[2] = alns_station_fixed_cost_v4(base, 2);
    ctx->caps[0] = 0.0;
    ctx->caps[1] = base->small_dur;
    ctx->caps[2] = 2.0 * base->large_dur;
    ctx->t0_ms = t0;
    ctx->best_ub = ctx->enforce_nogood ? (sol->total_cost * 1.04) : (sol->total_cost - 1e-4);

    /* Precompute exact forward/reverse ReAnchorTrip cost matrix a_{g,s,k} */
    double min_dur_sum = 0.0;
    for (int g = 0; g < M; g++) {
        int L = tr_len[g];
        int rev[V4_MAX_TRIP_LEN];
        for (int i = 0; i < L; i++) rev[i] = tr_nodes[g][L - 1 - i];
        double g_min_c = 1e18;
        double g_min_d = 1e18;

        for (int s = 0; s < S; s++) {
            int depot_id = base->station_ids[s];
            int in_small = 1, in_large = 1;
            for (int i = 0; i < L; i++) {
                double d = base->dist[depot_id][tr_nodes[g][i]];
                if (d > base->small_rad) in_small = 0;
                if (d > base->large_rad) { in_large = 0; break; }
            }
            ctx->cost_g[g][s][1] = 1e18;
            ctx->cost_g[g][s][2] = 1e18;
            if (!in_large) continue;

            double t_ref = tr_tstart[g];
            double te_f = 1e18, eng_f = 1e18, fly_f = 1e18;
            int ok_ld_f = eval_single_trip_v4(base, depot_id, tr_nodes[g], L, t_ref, base->large_bat, &te_f, &eng_f, &fly_f);
            double te_r = 1e18, eng_r = 1e18, fly_r = 1e18;
            int ok_ld_r = (L >= 2)
                ? eval_single_trip_v4(base, depot_id, rev, L, t_ref, base->large_bat, &te_r, &eng_r, &fly_r)
                : 0;

            if (ok_ld_f || ok_ld_r) {
                int use_r = (ok_ld_r && (!ok_ld_f || te_r < te_f)) ? 1 : 0;
                double dur = (use_r ? te_r : te_f) - t_ref;
                double cost = base->time_cost * dur;
                ctx->can_g[s][2] |= (1ULL << g);
                ctx->dur_g[g][s][2] = dur;
                ctx->cost_g[g][s][2] = cost;
                ctx->rev_g[g][s][2] = (uint8_t)use_r;
                if (cost < g_min_c) g_min_c = cost;
                if (dur < g_min_d) g_min_d = dur;

                /* Check if SD also handles it */
                int ok_sd_f = ok_ld_f && (eng_f <= base->small_bat);
                int ok_sd_r = ok_ld_r && (eng_r <= base->small_bat);
                if (ok_sd_f || ok_sd_r) {
                    ctx->sd_ok_g[g][s] = 1;
                    if (in_small) {
                        int sd_r = (ok_sd_r && (!ok_sd_f || te_r < te_f)) ? 1 : 0;
                        double sd_dur = (sd_r ? te_r : te_f) - t_ref;
                        double sd_cost = base->time_cost * sd_dur;
                        ctx->can_g[s][1] |= (1ULL << g);
                        ctx->dur_g[g][s][1] = sd_dur;
                        ctx->cost_g[g][s][1] = sd_cost;
                        ctx->rev_g[g][s][1] = (uint8_t)sd_r;
                        if (sd_cost < g_min_c) g_min_c = sd_cost;
                        if (sd_dur < g_min_d) g_min_d = sd_dur;
                    }
                }
            }
        }
        if (g_min_c >= 1e17) { free(ctx); return 0; }
        ctx->trip_min_cost[g] = g_min_c;
        min_dur_sum += g_min_d;

        if ((g & 3) == 3 && (alns_now_ms() - t0 >= 1.2)) {
            free(ctx);
            return 0;
        }
    }
    ctx->min_total_dur = 0.98 * min_dur_sum;

    for (int s = S - 1; s >= 0; s--) {
        ctx->suffix_trip_union[s] = ctx->suffix_trip_union[s + 1] | ctx->can_g[s][2];
        for (int w = 0; w < ctx->nw; w++) {
            ctx->suffix_cov_union[s][w] = ctx->suffix_cov_union[s + 1][w] | ins->cov_mask[s][2][w];
        }
    }

    uint64_t zero_cov[V4_BITWORDS];
    memset(zero_cov, 0, sizeof(zero_cov));
    dfs_l5_uflp_v4(ctx, 0, 0ULL, zero_cov, 0.0, 0.0);

    if (!ctx->best_found) {
        free(ctx);
        return 0;
    }

    /* Reconstruct solution from exact UFLP BnB optimum */
    clear_solution_routes_v4(sol, ctx->best_cfg, S);
    for (int s = 0; s < S; s++) sol->dirty_station[s] = 2;

    int unrouted[V4_MAX_NODES];
    int n_unrouted = 0;
    for (int i = 0; i < n_extra; i++) unrouted[n_unrouted++] = extra_unrouted[i];

    /* Order trips so non-SD-eligible trips anchor on LD first */
    int g_ord[V4_L5_MAX_TRIPS];
    for (int g = 0; g < M; g++) g_ord[g] = g;
    for (int a = 0; a < M - 1; a++) {
        int bm = a;
        int sa = ctx->best_assign[g_ord[a]];
        int pri_a = ctx->sd_ok_g[g_ord[a]][sa] ? 0 : 1;
        for (int b = a + 1; b < M; b++) {
            int sb = ctx->best_assign[g_ord[b]];
            int pri_b = ctx->sd_ok_g[g_ord[b]][sb] ? 0 : 1;
            if (pri_b > pri_a) { pri_a = pri_b; bm = b; }
        }
        if (bm != a) { int t = g_ord[a]; g_ord[a] = g_ord[bm]; g_ord[bm] = t; }
    }

    for (int idx = 0; idx < M; idx++) {
        int g = g_ord[idx];
        int s = ctx->best_assign[g];
        int k = ctx->best_cfg[s];
        int L = tr_len[g];
        int nodes_use[V4_MAX_TRIP_LEN];
        if (ctx->rev_g[g][s][k]) {
            for (int i = 0; i < L; i++) nodes_use[i] = tr_nodes[g][L - 1 - i];
        } else {
            memcpy(nodes_use, tr_nodes[g], sizeof(int) * (size_t)L);
        }

        int anchored = 0;
        if (k == 1) {
            anchored = reanchor_trip_v4(ins, sol, nodes_use, L, s, 1, unrouted, &n_unrouted);
        } else {
            int pref_d = (!ctx->sd_ok_g[g][s] || sol->dr_time[s][0] <= sol->dr_time[s][1]) ? 0 : 1;
            anchored = reanchor_trip_v4(ins, sol, nodes_use, L, s, pref_d, unrouted, &n_unrouted);
            if (!anchored) anchored = reanchor_trip_v4(ins, sol, nodes_use, L, s, 1 - pref_d, unrouted, &n_unrouted);
        }
        if (!anchored) {
            DisplacedTripV4 dt;
            dt.len = L;
            memcpy(dt.nodes, nodes_use, sizeof(int) * (size_t)L);
            dt.orig_di = 0;
            dt.pref_si = s;
            dt.orig_energy = base->small_bat;
            place_displaced_trip_v4(ins, sol, &dt, unrouted, &n_unrouted);
        }
    }

    free(ctx);

    for (int s = 0; s < S; s++) {
        strip_empty_trips_v4(sol, s, 0);
        strip_empty_trips_v4(sol, s, 1);
        eval_station_v4(ins, sol, s);
    }
    if (n_unrouted > 0) {
        int rep_ok = (n_unrouted > 6)
            ? repair_r1_greedy_v4(eng, sol, unrouted, n_unrouted)
            : repair_r2_regret_v4(eng, sol, unrouted, n_unrouted);
        if (!rep_ok) {
            sol->feasible = 0;
            return 0;
        }
    }
    for (int s = 0; s < S; s++) {
        if (sol->dirty_station[s]) {
            strip_empty_trips_v4(sol, s, 0);
            strip_empty_trips_v4(sol, s, 1);
            eval_station_v4(ins, sol, s);
        }
    }
    recompute_solution_totals_v4(ins, sol);
    if (sol->feasible) push_config_tabu_v4(eng, config_zobrist_hash_v4(ins, sol->station_types));
    return sol->feasible;
}

/* ---- L6 (loc_op = 5): Aero-Anchor-Swap (Sole 1-for-1 Spatial Hub Swap, Delta F = 0) ---- */
static int loc_op_l6_swap_v4(ALNSEngineV4 *eng, ALNSSolutionV4 *sol, int ptr_s1, int ptr_s2) {
    const ALNSInstanceV4 *ins = &eng->ins;
    int S = ins->base.n_stations;

    int s_open = -1, s_closed = -1;
    if (ptr_s1 >= 0 && ptr_s1 < S && ptr_s2 >= 0 && ptr_s2 < S && ptr_s1 != ptr_s2) {
        if (!loc_can_swap_v4(ins, sol->station_types, ptr_s1, ptr_s2)) return 0;
        s_open = ptr_s1;
        s_closed = ptr_s2;
    } else {
        int start_i = (ptr_s1 >= 0 && ptr_s1 < S) ? ptr_s1 : 0;
        int end_i = (ptr_s1 >= 0 && ptr_s1 < S) ? (ptr_s1 + 1) : S;
        double best_sc = 1e18;
        int tmp[V4_MAX_STATIONS];
        memcpy(tmp, sol->station_types, sizeof(int) * (size_t)S);

        for (int a = start_i; a < end_i; a++) {
            int ka = sol->station_types[a];
            if (!ka) continue;
            for (int b = 0; b < S; b++) {
                if (b == a || sol->station_types[b] != 0) continue;
                tmp[a] = 0; tmp[b] = ka;
                uint64_t h = config_zobrist_hash_v4(ins, tmp);
                int ok = config_covers_all_v4(ins, tmp) && !is_config_tabu_v4(eng, h);
                tmp[a] = ka; tmp[b] = 0;
                if (!ok) continue;
                double sc = station_swap_aero_delta_v4(eng, sol, a, b);
                if (sc < best_sc) {
                    best_sc = sc;
                    s_open = a;
                    s_closed = b;
                }
            }
        }
    }

    if (s_open < 0 || s_closed < 0) return 0;

    int new_types[V4_MAX_STATIONS];
    memcpy(new_types, sol->station_types, sizeof(int) * (size_t)S);
    new_types[s_closed] = new_types[s_open];
    new_types[s_open] = 0;
    return apply_config_transition_v4(eng, sol, new_types, s_closed, 1);
}

/* ---- L7 (loc_op = 6): Dual-Tier-RightSize & Eject (SABS <-> DABS + 1-close+1-upgrade) ---- */
static int loc_op_l7_rightsize_v4(ALNSEngineV4 *eng, ALNSSolutionV4 *sol, int ptr_s1) {
    const ALNSInstanceV4 *ins = &eng->ins;
    const EnvInstanceV4 *base = &ins->base;
    int S = base->n_stations;

    double pi[V4_MAX_NODES];
    compute_shadow_prices_v4(eng, sol, pi);

    int new_types[V4_MAX_STATIONS];
    memcpy(new_types, sol->station_types, sizeof(int) * (size_t)S);
    double fc1 = alns_station_fixed_cost_v4(base, 1);
    double fc2 = alns_station_fixed_cost_v4(base, 2);

    int best_s1 = -1, best_s2 = -1, best_k1 = -1;
    double best_sc = 1e18;

    int start_i = (ptr_s1 >= 0 && ptr_s1 < S) ? ptr_s1 : 0;
    int end_i = (ptr_s1 >= 0 && ptr_s1 < S) ? (ptr_s1 + 1) : S;

    for (int s = start_i; s < end_i; s++) {
        int ks = sol->station_types[s];
        if (ks == 2) {
            /* Candidate A: Downgrade DABS -> SABS (-15.6 FC) */
            if (!loc_can_downgrade_v4(ins, sol->station_types, s)) continue;
            new_types[s] = 1;
            int tab = is_config_tabu_v4(eng, config_zobrist_hash_v4(ins, new_types));
            new_types[s] = 2;
            if (tab) continue;

            double tot_t = sol->dr_time[s][0] + sol->dr_time[s][1];
            double over = (tot_t > base->small_dur) ? (tot_t - base->small_dur) * 0.8 : 0.0;
            double sc = -(fc2 - fc1) + over;
            if (sc < best_sc) { best_sc = sc; best_s1 = s; best_s2 = -1; best_k1 = 1; }
        } else if (ks == 1) {
            /* Candidate B: Ejection purge (s: 1->2 + close open s2: 1/2->0, saving -12.2 or -27.8 FC!) */
            for (int s2 = 0; s2 < S; s2++) {
                if (s2 == s || sol->station_types[s2] == 0) continue;
                if (!loc_can_eject_v4(ins, sol->station_types, s, s2)) continue;
                int old2 = sol->station_types[s2];
                new_types[s] = 2; new_types[s2] = 0;
                int tab = is_config_tabu_v4(eng, config_zobrist_hash_v4(ins, new_types));
                new_types[s] = 1; new_types[s2] = old2;
                if (tab) continue;

                double fc_delta = (fc2 - fc1) - alns_station_fixed_cost_v4(base, old2);
                double comb_t = sol->dr_time[s][1] + sol->dr_time[s2][0] + sol->dr_time[s2][1];
                double over = (comb_t > 1.90 * base->large_dur) ? (comb_t - 1.90 * base->large_dur) * 1.5 : 0.0;
                double d_norm = base->dist[base->station_ids[s]][base->station_ids[s2]]
                                / (ins->mean_st_dist > 1.0 ? ins->mean_st_dist : 1.0);
                double sc = fc_delta + over + 4.0 * d_norm;
                if (sc < best_sc) { best_sc = sc; best_s1 = s; best_s2 = s2; best_k1 = 2; }
            }

            /* Candidate C: Pure upgrade SABS -> DABS guided by shadow prices & utilization */
            new_types[s] = 2;
            int tab = is_config_tabu_v4(eng, config_zobrist_hash_v4(ins, new_types));
            new_types[s] = 1;
            if (!tab) {
                double util = sol->dr_time[s][1] / (base->small_dur > 1.0 ? base->small_dur : 1.0);
                double rc_gain = station_open_reduced_cost_v4(eng, sol, pi, s, 1)
                               - station_open_reduced_cost_v4(eng, sol, pi, s, 2);
                /* rc_gain > 0 when DABS shadow-price capture outweighs (fc2 - fc1) */
                double sc = (fc2 - fc1) - 0.6 * rc_gain - (util > 0.75 ? (util - 0.75) * 40.0 : 0.0);
                if (sc < best_sc) { best_sc = sc; best_s1 = s; best_s2 = -1; best_k1 = 2; }
            }
        }
    }

    if (best_s1 < 0) return 0;
    new_types[best_s1] = best_k1;
    if (best_s2 >= 0) new_types[best_s2] = 0;
    return apply_config_transition_v4(eng, sol, new_types, best_s1, 1);
}

/* =========================================================================
 * 6. Unified Location Operator Dispatcher (`apply_loc_op_v4`)
 * ========================================================================= */
static int apply_loc_op_v4(ALNSEngineV4 *eng, ALNSSolutionV4 *sol, int loc_op, int ptr_s1, int ptr_s2) {
    switch (loc_op) {
        case 0: return loc_op_l1_tbsa_v4(eng, sol);
        case 1: return loc_op_l2_openclose_v4(eng, sol, ptr_s1);
        case 2: return loc_op_l3_consol_v4(eng, sol, ptr_s1, ptr_s2);
        case 3: return loc_op_l4_deconsol_v4(eng, sol, ptr_s1);
        case 4: return loc_op_l5_pool_uflp_v4(eng, sol);
        case 5: return loc_op_l6_swap_v4(eng, sol, ptr_s1, ptr_s2);
        case 6: return loc_op_l7_rightsize_v4(eng, sol, ptr_s1);
        default: return 0;
    }
}

#endif /* ALNS_OPS_LOC_V4_H */
