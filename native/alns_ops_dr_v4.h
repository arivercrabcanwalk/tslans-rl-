/*
 * V4.2 H-DRL-ALNS Destroy, Repair, ElitePool, Dirty-Refine & Author-C Header
 * (`native/alns_ops_dr_v4.h`)
 *
 * Included in `alns_engine_v4.c` right after `alns_v4_types.h` and `alns_physics_v4.h`,
 * and before `alns_ops_loc_v4.h`.
 *
 * Strictly:
 *   - All functions `static`
 *   - ZERO mutable static globals (100% reentrant across worker processes/threads)
 *   - ZERO OpenMP, ZERO hot-path `malloc`
 *   - ZERO vortex-specific parameters or bias (pure black-box wind oracle)
 *   - ZERO feasibility tolerance (`tol = 0.0`)
 */
#ifndef ALNS_OPS_DR_V4_H
#define ALNS_OPS_DR_V4_H

#include <math.h>
#include <stdint.h>
#include <string.h>

/* =========================================================================
 * 0. Read-Only Small-Permutation Tables & Generic Helpers
 * ========================================================================= */
static const int8_t DR_P2_TAB[2][2] = {
    {0, 1}, {1, 0}
};

static const int8_t DR_P3_TAB[6][3] = {
    {0, 1, 2}, {0, 2, 1}, {1, 0, 2}, {1, 2, 0}, {2, 0, 1}, {2, 1, 0}
};

static const int8_t DR_P4_TAB[24][4] = {
    {0, 1, 2, 3}, {0, 1, 3, 2}, {0, 2, 1, 3}, {0, 2, 3, 1}, {0, 3, 1, 2}, {0, 3, 2, 1},
    {1, 0, 2, 3}, {1, 0, 3, 2}, {1, 2, 0, 3}, {1, 2, 3, 0}, {1, 3, 0, 2}, {1, 3, 2, 0},
    {2, 0, 1, 3}, {2, 0, 3, 1}, {2, 1, 0, 3}, {2, 1, 3, 0}, {2, 3, 0, 1}, {2, 3, 1, 0},
    {3, 0, 1, 2}, {3, 0, 2, 1}, {3, 1, 0, 2}, {3, 1, 2, 0}, {3, 2, 0, 1}, {3, 2, 1, 0}
};

static inline int dr_clamp_int(int v, int lo, int hi) {
    if (v < lo) return lo;
    if (v > hi) return hi;
    return v;
}

static inline uint64_t dr_splitmix64(uint64_t x) {
    x += 0x9e3779b97f4a7c15ULL;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
}

static inline int dr_covers_tidx(const ALNSInstanceV4 *ins, int si, int kind, int j) {
    if (kind <= 0 || j < 0 || j >= ins->base.n_targets) return 0;
    if (!((ins->cov_mask[si][kind][j >> 6] >> (j & 63)) & 1ULL)) return 0;
    double rad = (kind == 2) ? ins->base.large_rad : ins->base.small_rad;
    return (ins->base.dist[ins->base.station_ids[si]][ins->base.target_ids[j]] <= rad) ? 1 : 0;
}

static inline int dr_covers_nid(const ALNSInstanceV4 *ins, int si, int kind, int nid) {
    if (nid < 0 || nid >= V4_MAX_NODES) return 0;
    int j = ins->node_to_tidx[nid];
    return dr_covers_tidx(ins, si, kind, j);
}

static inline double dr_bat_cap(const EnvInstanceV4 *base, int kind, int di) {
    return (kind == 2 && di == 0) ? base->large_bat : base->small_bat;
}

static inline double dr_max_dur(const EnvInstanceV4 *base, int kind) {
    return (kind == 2) ? base->large_dur : base->small_dur;
}

static inline int dr_drone_allowed(int kind, int di) {
    if (kind == 2) return (di == 0 || di == 1);
    if (kind == 1) return (di == 1);
    return 0;
}

/* Shell sort descending on (val[], idx[]) */
static void dr_sort_desc_idx(double *val, int *idx, int n) {
    for (int gap = n >> 1; gap > 0; gap >>= 1) {
        for (int i = gap; i < n; i++) {
            double v = val[i];
            int k = idx[i];
            int j = i;
            while (j >= gap && val[j - gap] < v) {
                val[j] = val[j - gap];
                idx[j] = idx[j - gap];
                j -= gap;
            }
            val[j] = v;
            idx[j] = k;
        }
    }
}

/* Shell sort ascending on (val[], idx[]) */
static void dr_sort_asc_idx(double *val, int *idx, int n) {
    for (int gap = n >> 1; gap > 0; gap >>= 1) {
        for (int i = gap; i < n; i++) {
            double v = val[i];
            int k = idx[i];
            int j = i;
            while (j >= gap && val[j - gap] > v) {
                val[j] = val[j - gap];
                idx[j] = idx[j - gap];
                j -= gap;
            }
            val[j] = v;
            idx[j] = k;
        }
    }
}

static uint64_t dr_trip_canonical_hash(int si, int di, const int *nodes, int len, int *sorted_out) {
    for (int i = 0; i < len; i++) {
        int x = nodes[i];
        int p = i - 1;
        while (p >= 0 && sorted_out[p] > x) {
            sorted_out[p + 1] = sorted_out[p];
            p--;
        }
        sorted_out[p + 1] = x;
    }
    uint64_t h = dr_splitmix64(((uint64_t)(uint32_t)si << 16) ^
                               ((uint64_t)(uint32_t)di << 8) ^
                               (uint64_t)(uint32_t)len);
    for (int i = 0; i < len; i++) {
        h ^= dr_splitmix64((uint64_t)(uint32_t)sorted_out[i] + 0x9e3779b97f4a7c15ULL * (uint64_t)(i + 1));
        h = (h << 13) | (h >> 51);
    }
    return h;
}

static int dr_same_target_set(const int *sorted_a, const int *nodes_b, int len) {
    int sb[V4_MAX_TRIP_LEN];
    for (int i = 0; i < len; i++) {
        int x = nodes_b[i];
        int p = i - 1;
        while (p >= 0 && sb[p] > x) {
            sb[p + 1] = sb[p];
            p--;
        }
        sb[p + 1] = x;
    }
    for (int i = 0; i < len; i++) {
        if (sorted_a[i] != sb[i]) return 0;
    }
    return 1;
}

/* =========================================================================
 * 1. Instance-Local Bounded ElitePoolV4 Management
 * ========================================================================= */
static void elite_pool_reset_v4(ALNSEngineV4 *eng) {
    ElitePoolV4 *p = &eng->pool;
    p->count = 0;
    p->next_evict = 0;
    p->elite_updates = 0;
    memset(p->by_target_cnt, 0, sizeof(p->by_target_cnt));
    for (int di = 0; di < 2; di++) {
        for (int u = 0; u < V4_MAX_NODES; u++) {
            for (int v = 0; v < V4_MAX_NODES; v++) {
                p->hist_arc[di][u][v] = 1e9f;
            }
        }
    }
}

static void dr_pool_remove_from_inverted(ElitePoolV4 *p, const ALNSInstanceV4 *ins, int slot_idx) {
    const PoolTripV4 *e = &p->entries[slot_idx];
    for (int k = 0; k < e->len; k++) {
        int j = ins->node_to_tidx[e->nodes[k]];
        if (j < 0 || j >= V4_MAX_NODES) continue;
        int cnt = p->by_target_cnt[j];
        for (int i = 0; i < cnt; i++) {
            if (p->by_target[j][i] == slot_idx) {
                p->by_target[j][i] = p->by_target[j][cnt - 1];
                p->by_target_cnt[j] = cnt - 1;
                break;
            }
        }
    }
}

static void dr_pool_add_to_inverted(ElitePoolV4 *p, int j, int slot_idx) {
    if (j < 0 || j >= V4_MAX_NODES) return;
    int cnt = p->by_target_cnt[j];
    for (int i = 0; i < cnt; i++) {
        if (p->by_target[j][i] == slot_idx) return;
    }
    if (cnt < 64) {
        p->by_target[j][cnt] = slot_idx;
        p->by_target_cnt[j] = cnt + 1;
        return;
    }
    /* Evict worst ref_cost / len entry in this target's inverted bucket */
    int worst_i = 0;
    double worst_r = -1.0;
    for (int i = 0; i < 64; i++) {
        int idx = p->by_target[j][i];
        const PoolTripV4 *e = &p->entries[idx];
        double r = e->ref_cost / (double)(e->len > 0 ? e->len : 1);
        if (r > worst_r) {
            worst_r = r;
            worst_i = i;
        }
    }
    const PoolTripV4 *ne = &p->entries[slot_idx];
    double nr = ne->ref_cost / (double)(ne->len > 0 ? ne->len : 1);
    if (nr <= worst_r) {
        p->by_target[j][worst_i] = slot_idx;
    }
}

static void elite_pool_update_v4(ALNSEngineV4 *eng, const ALNSSolutionV4 *sol, int is_elite) {
    if (!sol->feasible) return;
    const ALNSInstanceV4 *ins = &eng->ins;
    ElitePoolV4 *p = &eng->pool;
    int S = ins->base.n_stations;

    for (int si = 0; si < S; si++) {
        int kind = sol->station_types[si];
        if (kind <= 0) continue;
        int d_start = (kind == 2) ? 0 : 1;
        for (int di = d_start; di <= 1; di++) {
            if (!sol->dr_feasible[si][di]) continue;
            int nt = sol->n_trips[si][di];
            for (int t = 0; t < nt; t++) {
                int len = sol->trip_len[si][di][t];
                if (len <= 0 || len > V4_MAX_TRIP_LEN) continue;
                const int *nodes = sol->trips[si][di][t];
                double ref_cost = (sol->trip_t_end[si][di][t] - sol->trip_t_start[si][di][t])
                                  * ins->base.time_cost;
                if (ref_cost <= 0.0 || ref_cost > 1e12) continue;

                int sorted[V4_MAX_TRIP_LEN];
                uint64_t h = dr_trip_canonical_hash(si, di, nodes, len, sorted);

                /* Dedup via inverted list of first target */
                int j0 = ins->node_to_tidx[nodes[0]];
                int found = -1;
                if (j0 >= 0 && j0 < V4_MAX_NODES) {
                    int cnt = p->by_target_cnt[j0];
                    for (int i = 0; i < cnt; i++) {
                        int idx = p->by_target[j0][i];
                        const PoolTripV4 *e = &p->entries[idx];
                        if (e->hash == h && e->station == si && e->drone_type == di && e->len == len) {
                            if (dr_same_target_set(sorted, e->nodes, len)) {
                                found = idx;
                                break;
                            }
                        }
                    }
                }

                if (found >= 0) {
                    if (ref_cost < p->entries[found].ref_cost - 1e-9) {
                        p->entries[found].ref_cost = ref_cost;
                        memcpy(p->entries[found].nodes, nodes, sizeof(int) * (size_t)len);
                    }
                } else {
                    int slot;
                    if (p->count < V4_POOL_CAP) {
                        slot = p->count++;
                    } else {
                        slot = p->next_evict;
                        p->next_evict = (p->next_evict + 1) % V4_POOL_CAP;
                        dr_pool_remove_from_inverted(p, ins, slot);
                    }
                    PoolTripV4 *dst = &p->entries[slot];
                    dst->station = si;
                    dst->drone_type = di;
                    dst->len = len;
                    memcpy(dst->nodes, nodes, sizeof(int) * (size_t)len);
                    dst->ref_cost = ref_cost;
                    dst->hash = h;
                    dst->used_flag = 0;
                    for (int k = 0; k < len; k++) {
                        int jk = ins->node_to_tidx[nodes[k]];
                        dr_pool_add_to_inverted(p, jk, slot);
                    }
                }
            }
        }
    }

    if (is_elite) {
        float fc = (float)sol->total_cost;
        for (int si = 0; si < S; si++) {
            int kind = sol->station_types[si];
            if (kind <= 0) continue;
            int dep = ins->base.station_ids[si];
            int d_start = (kind == 2) ? 0 : 1;
            for (int di = d_start; di <= 1; di++) {
                int nt = sol->n_trips[si][di];
                for (int t = 0; t < nt; t++) {
                    int len = sol->trip_len[si][di][t];
                    if (len <= 0) continue;
                    const int *nodes = sol->trips[si][di][t];
                    int prev = dep;
                    for (int k = 0; k < len; k++) {
                        int cur = nodes[k];
                        if (fc < p->hist_arc[di][prev][cur]) {
                            p->hist_arc[di][prev][cur] = fc;
                        }
                        prev = cur;
                    }
                    if (fc < p->hist_arc[di][prev][dep]) {
                        p->hist_arc[di][prev][dep] = fc;
                    }
                }
            }
        }
        p->elite_updates++;
    }
}

/* =========================================================================
 * 2. Exact Removal Helper
 * ========================================================================= */
static void remove_target_list_v4(const ALNSInstanceV4 *ins, ALNSSolutionV4 *sol,
                                  const int *rem_tids, int n_rem) {
    if (n_rem <= 0) return;
    uint8_t mark[V4_MAX_NODES];
    memset(mark, 0, sizeof(mark));
    for (int i = 0; i < n_rem; i++) {
        int nid = rem_tids[i];
        if (nid >= 0 && nid < V4_MAX_NODES) mark[nid] = 1;
    }

    int S = ins->base.n_stations;
    uint8_t touched[V4_MAX_STATIONS];
    memset(touched, 0, sizeof(touched));

    for (int si = 0; si < S; si++) {
        for (int di = 0; di < 2; di++) {
            int nt = sol->n_trips[si][di];
            int mod = 0;
            for (int t = 0; t < nt; t++) {
                int len = sol->trip_len[si][di][t];
                int w = 0;
                for (int p = 0; p < len; p++) {
                    int nid = sol->trips[si][di][t][p];
                    if (!mark[nid]) {
                        sol->trips[si][di][t][w++] = nid;
                    } else {
                        mod = 1;
                    }
                }
                sol->trip_len[si][di][t] = w;
            }
            if (mod) {
                strip_empty_trips_v4(sol, si, di);
                touched[si] = 1;
            }
        }
    }

    for (int i = 0; i < n_rem; i++) {
        int nid = rem_tids[i];
        if (nid >= 0 && nid < V4_MAX_NODES) {
            int j = ins->node_to_tidx[nid];
            if (j >= 0 && j < V4_MAX_NODES) {
                sol->t_s[j] = -1;
                sol->t_d[j] = -1;
                sol->t_tr[j] = -1;
                sol->t_pos[j] = -1;
            }
        }
    }

    for (int si = 0; si < S; si++) {
        if (touched[si]) {
            sol->dirty_station[si] = 1;
            sol->boundary_dirty = 1;
            eval_station_v4(ins, sol, si);
        }
    }
    recompute_solution_totals_v4(ins, sol);
}

/* =========================================================================
 * 3. All 10 Strictly Orthogonal Destroy Operators (D1..D10)
 * ========================================================================= */
static int dr_select_rank_biased(ALNSEngineV4 *eng, const ALNSInstanceV4 *ins,
                                 double *scores, int *tidx_list, int m,
                                 int q_nodes, int power_p, int *out_rem_tids) {
    if (m <= 0 || q_nodes <= 0) return 0;
    if (q_nodes > m) q_nodes = m;
    dr_sort_desc_idx(scores, tidx_list, m);

    int n_rem = 0;
    int rem_m = m;
    while (n_rem < q_nodes && rem_m > 0) {
        double u = alns_rng_dbl(eng);
        double up = u;
        for (int k = 1; k < power_p; k++) up *= u;
        int pos = (int)(up * (double)rem_m);
        if (pos >= rem_m) pos = rem_m - 1;
        int j = tidx_list[pos];
        out_rem_tids[n_rem++] = ins->base.target_ids[j];
        /* Preserve sorted order */
        for (int i = pos; i < rem_m - 1; i++) {
            tidx_list[i] = tidx_list[i + 1];
            scores[i] = scores[i + 1];
        }
        rem_m--;
    }
    return n_rem;
}

static int apply_destroy_v4(ALNSEngineV4 *eng, ALNSSolutionV4 *sol,
                            int destroy_op, int q_nodes, int ptr_s1,
                            int *out_rem_tids) {
    const ALNSInstanceV4 *ins = &eng->ins;
    const EnvInstanceV4 *base = &ins->base;
    int N = base->n_targets;
    int S = base->n_stations;
    if (N <= 0) return 0;
    if (q_nodes < 1) q_nodes = 1;
    if (q_nodes > N) q_nodes = N;

    int present_j[V4_MAX_NODES];
    double scores[V4_MAX_NODES];
    int m_pres = 0;
    for (int j = 0; j < N; j++) {
        if (sol->t_s[j] >= 0) {
            present_j[m_pres++] = j;
        }
    }
    if (m_pres == 0) return 0;
    if (q_nodes > m_pres) q_nodes = m_pres;

    int n_rem = 0;

    if (destroy_op == 0) {
        /* D1: Randomized Worst Marginal-Time (u^4), allows emptying 1-node stubs */
        for (int i = 0; i < m_pres; i++) {
            int j = present_j[i];
            scores[i] = sol->node_rem_saving[j];
        }
        n_rem = dr_select_rank_biased(eng, ins, scores, present_j, m_pres, q_nodes, 4, out_rem_tids);
    } else if (destroy_op == 1) {
        /* D2: Spatiotemporal Shaw Relatedness (dist + arr_time + station + wind-heading align, u^6) */
        double c_align[V4_MAX_NODES];
        for (int j = 0; j < N; j++) c_align[j] = 0.0;
        if (base->wind.enabled) {
            for (int i = 0; i < m_pres; i++) {
                int j = present_j[i];
                int si = sol->t_s[j], di = sol->t_d[j], tr = sol->t_tr[j], pos = sol->t_pos[j];
                int nid = base->target_ids[j];
                int prev = (pos > 0) ? sol->trips[si][di][tr][pos - 1] : base->station_ids[si];
                double dx = base->x[nid] - base->x[prev];
                double dy = base->y[nid] - base->y[prev];
                double dn = sqrt(dx * dx + dy * dy);
                if (dn > 1e-6) {
                    double wx = 0.0, wy = 0.0;
                    eval_wind_vec_v4(&base->wind, base->x[nid], base->y[nid],
                                     sol->node_arr_time[j], &wx, &wy);
                    double wn = sqrt(wx * wx + wy * wy);
                    if (wn > 1e-6) {
                        c_align[j] = (wx * dx + wy * dy) / (wn * dn);
                    }
                }
            }
        }

        uint8_t sel[V4_MAX_NODES];
        memset(sel, 0, sizeof(sel));
        int sel_j[V4_MAX_NODES];
        int seed_j = present_j[alns_rng_int(eng, m_pres)];
        sel[seed_j] = 1;
        sel_j[0] = seed_j;
        out_rem_tids[n_rem++] = base->target_ids[seed_j];

        double inv_dist = 1.0 / (ins->max_pair_dist + 1e-6);
        double inv_dur = 1.0 / (base->large_dur + 1e-6);

        int cand_j[V4_MAX_NODES];
        double cand_rel[V4_MAX_NODES];
        while (n_rem < q_nodes) {
            int ref_j = sel_j[alns_rng_int(eng, n_rem)];
            int ref_nid = base->target_ids[ref_j];
            int ref_s = sol->t_s[ref_j];
            int ref_d = sol->t_d[ref_j];
            double ref_t = sol->node_arr_time[ref_j];
            double ref_c = c_align[ref_j];

            int nc = 0;
            for (int i = 0; i < m_pres; i++) {
                int j = present_j[i];
                if (sel[j]) continue;
                int nid = base->target_ids[j];
                double d_norm = base->dist[ref_nid][nid] * inv_dist;
                double t_norm = fabs(sol->node_arr_time[j] - ref_t) * inv_dur;
                double s_mis = (sol->t_s[j] != ref_s) ? 1.0 : ((sol->t_d[j] != ref_d) ? 0.25 : 0.0);
                double w_mis = base->wind.enabled ? fabs(c_align[j] - ref_c) : 0.0;
                cand_rel[nc] = d_norm + 0.6 * t_norm + 0.5 * s_mis + 0.5 * w_mis;
                cand_j[nc] = j;
                nc++;
            }
            if (nc == 0) break;
            dr_sort_asc_idx(cand_rel, cand_j, nc);
            double u = alns_rng_dbl(eng);
            double u2 = u * u;
            double u6 = u2 * u2 * u2;
            int pick = (int)(u6 * (double)nc);
            if (pick >= nc) pick = nc - 1;
            int chosen = cand_j[pick];
            sel[chosen] = 1;
            sel_j[n_rem] = chosen;
            out_rem_tids[n_rem++] = base->target_ids[chosen];
        }
    } else if (destroy_op == 2) {
        /* D3: Efficiency-Biased Whole-Trip Ruin */
        typedef struct { int si, di, tr; double sc; uint8_t used; } TripItem;
        TripItem items[V4_MAX_STATIONS * 2 * V4_MAX_TRIPS_PER_DRONE];
        int nt_all = 0;
        double s_min = 1e18, s_max = -1e18;

        for (int si = 0; si < S; si++) {
            int kind = sol->station_types[si];
            if (kind <= 0) continue;
            int d0 = (kind == 2) ? 0 : 1;
            for (int di = d0; di <= 1; di++) {
                for (int t = 0; t < sol->n_trips[si][di]; t++) {
                    int len = sol->trip_len[si][di][t];
                    if (len <= 0) continue;
                    double wf = sol->trip_wind_fly[si][di][t];
                    double sc = wf / (double)len + ((len == 1) ? 1.5 * wf : 0.0);
                    items[nt_all].si = si;
                    items[nt_all].di = di;
                    items[nt_all].tr = t;
                    items[nt_all].sc = sc;
                    items[nt_all].used = 0;
                    if (sc < s_min) s_min = sc;
                    if (sc > s_max) s_max = sc;
                    nt_all++;
                }
            }
        }

        double span = (s_max - s_min > 1e-9) ? (s_max - s_min) : 1.0;
        double weights[V4_MAX_STATIONS * 2 * V4_MAX_TRIPS_PER_DRONE];
        for (int i = 0; i < nt_all; i++) {
            double sn = (items[i].sc - s_min) / span;
            weights[i] = exp(2.5 * sn);
        }

        uint8_t added[V4_MAX_NODES];
        memset(added, 0, sizeof(added));
        int left_trips = nt_all;
        while (n_rem < q_nodes && left_trips > 0) {
            double wsum = 0.0;
            for (int i = 0; i < nt_all; i++) {
                if (!items[i].used) wsum += weights[i];
            }
            if (wsum <= 0.0) break;
            double r = alns_rng_dbl(eng) * wsum;
            double acc = 0.0;
            int pick = -1;
            for (int i = 0; i < nt_all; i++) {
                if (items[i].used) continue;
                acc += weights[i];
                pick = i;
                if (acc >= r) break;
            }
            if (pick < 0) break;
            items[pick].used = 1;
            left_trips--;
            int si = items[pick].si, di = items[pick].di, tr = items[pick].tr;
            int len = sol->trip_len[si][di][tr];
            for (int p = 0; p < len; p++) {
                int nid = sol->trips[si][di][tr][p];
                if (!added[nid]) {
                    added[nid] = 1;
                    out_rem_tids[n_rem++] = nid;
                }
            }
        }
    } else if (destroy_op == 3) {
        /* D4: Uniform Random Diversification */
        for (int k = 0; k < q_nodes; k++) {
            int r = k + alns_rng_int(eng, m_pres - k);
            int tmp = present_j[k];
            present_j[k] = present_j[r];
            present_j[r] = tmp;
            out_rem_tids[n_rem++] = base->target_ids[present_j[k]];
        }
    } else if (destroy_op == 4) {
        /* D5: General Aerodynamic Energy-Inefficiency Drag (zero vortex bias, u^4) */
        for (int i = 0; i < m_pres; i++) {
            int j = present_j[i];
            scores[i] = sol->node_drag_score[j];
        }
        n_rem = dr_select_rank_biased(eng, ins, scores, present_j, m_pres, q_nodes, 4, out_rem_tids);
    } else if (destroy_op == 5) {
        /* D6: Wind-Phase Mismatch Time-Window (w=0: highest-util drones' tail trips) */
        if (base->wind.enabled) {
            double bin_w = base->large_dur / (double)V4_PHASES;
            if (bin_w < 1e-6) bin_w = 1.0;
            for (int i = 0; i < m_pres; i++) {
                int j = present_j[i];
                int si = sol->t_s[j], di = sol->t_d[j], tr = sol->t_tr[j];
                int ph = dr_clamp_int((int)(sol->node_arr_time[j] / bin_w), 0, V4_PHASES - 1);
                double reg = ins->st_rt_phase[si][j][ph] - ins->st_rt_min[si][j];
                scores[i] = sol->trip_phase_regret[si][di][tr] + reg;
            }
        } else {
            for (int i = 0; i < m_pres; i++) {
                int j = present_j[i];
                int si = sol->t_s[j], di = sol->t_d[j], tr = sol->t_tr[j];
                double md = dr_max_dur(base, sol->station_types[si]);
                double util = sol->dr_time[si][di] / (md + 1e-9);
                int nt = sol->n_trips[si][di];
                double tail = (nt > 0) ? ((double)(tr + 1) / (double)nt) : 1.0;
                scores[i] = util * (1.0 + 0.5 * tail) + 0.02 * sol->node_rem_saving[j];
            }
        }
        n_rem = dr_select_rank_biased(eng, ins, scores, present_j, m_pres, q_nodes, 4, out_rem_tids);
    } else if (destroy_op == 6) {
        /* D7: Heterogeneous Battery-Bottleneck LD/SD */
        int target_s = -1;
        if (ptr_s1 >= 0 && ptr_s1 < S && sol->station_types[ptr_s1] > 0 && sol->st_served_cnt[ptr_s1] > 0) {
            target_s = ptr_s1;
        } else {
            double best_mis = -1e18;
            for (int si = 0; si < S; si++) {
                int kind = sol->station_types[si];
                if (kind <= 0 || sol->st_served_cnt[si] <= 0) continue;
                int tight_sd = 0, slack_ld = 0;
                double max_sd_e = 0.0, min_ld_e = 1.0;
                for (int t = 0; t < sol->n_trips[si][1]; t++) {
                    int len = sol->trip_len[si][1][t];
                    if (len <= 0) continue;
                    double er = sol->trip_energy[si][1][t] / (base->small_bat + 1e-9);
                    if (er > max_sd_e) max_sd_e = er;
                    if (er > 0.88 && len <= 2) tight_sd++;
                }
                if (kind == 2) {
                    for (int t = 0; t < sol->n_trips[si][0]; t++) {
                        int len = sol->trip_len[si][0][t];
                        if (len <= 0) continue;
                        double er = sol->trip_energy[si][0][t] / (base->large_bat + 1e-9);
                        if (er < min_ld_e) min_ld_e = er;
                        if (er < 0.62) slack_ld++;
                    }
                }
                double mis = 2.0 * (double)tight_sd + 1.5 * (double)slack_ld
                           + max_sd_e + ((kind == 2) ? (1.0 - min_ld_e) + 0.5 : 0.0);
                if (mis > best_mis) {
                    best_mis = mis;
                    target_s = si;
                }
            }
        }

        uint8_t added[V4_MAX_NODES];
        memset(added, 0, sizeof(added));
        if (target_s >= 0) {
            /* Visit target_s first, then nearest open neighbors if more nodes needed */
            int st_order[V4_MAX_STATIONS];
            int n_st_ord = 0;
            st_order[n_st_ord++] = target_s;
            for (int k = 0; k < S; k++) {
                int nb = ins->st_nbrs[target_s][k];
                if (nb >= 0 && nb < S && nb != target_s && sol->station_types[nb] > 0 && sol->st_served_cnt[nb] > 0) {
                    st_order[n_st_ord++] = nb;
                }
            }

            for (int so = 0; so < n_st_ord && n_rem < q_nodes; so++) {
                int si = st_order[so];
                int kind = sol->station_types[si];
                int sd_trs[V4_MAX_TRIPS_PER_DRONE], ld_trs[V4_MAX_TRIPS_PER_DRONE];
                double sd_sc[V4_MAX_TRIPS_PER_DRONE], ld_sc[V4_MAX_TRIPS_PER_DRONE];
                int n_sd = 0, n_ld = 0;

                for (int t = 0; t < sol->n_trips[si][1]; t++) {
                    int len = sol->trip_len[si][1][t];
                    if (len <= 0) continue;
                    double er = sol->trip_energy[si][1][t] / (base->small_bat + 1e-9);
                    double bonus = (er > 0.88 && len <= 2) ? 2.0 : 0.0;
                    sd_sc[n_sd] = bonus + er;
                    sd_trs[n_sd++] = t;
                }
                if (kind == 2) {
                    for (int t = 0; t < sol->n_trips[si][0]; t++) {
                        int len = sol->trip_len[si][0][t];
                        if (len <= 0) continue;
                        double er = sol->trip_energy[si][0][t] / (base->large_bat + 1e-9);
                        double bonus = (er < 0.62) ? 2.0 : 0.0;
                        ld_sc[n_ld] = bonus + (1.0 - er);
                        ld_trs[n_ld++] = t;
                    }
                }
                if (n_sd > 1) dr_sort_desc_idx(sd_sc, sd_trs, n_sd);
                if (n_ld > 1) dr_sort_desc_idx(ld_sc, ld_trs, n_ld);

                int isd = 0, ild = 0;
                while (n_rem < q_nodes && (isd < n_sd || ild < n_ld)) {
                    if (isd < n_sd && n_rem < q_nodes) {
                        int t = sd_trs[isd++];
                        for (int p = 0; p < sol->trip_len[si][1][t] && n_rem < q_nodes; p++) {
                            int nid = sol->trips[si][1][t][p];
                            if (!added[nid]) { added[nid] = 1; out_rem_tids[n_rem++] = nid; }
                        }
                    }
                    if (ild < n_ld && n_rem < q_nodes) {
                        int t = ld_trs[ild++];
                        for (int p = 0; p < sol->trip_len[si][0][t] && n_rem < q_nodes; p++) {
                            int nid = sol->trips[si][0][t][p];
                            if (!added[nid]) { added[nid] = 1; out_rem_tids[n_rem++] = nid; }
                        }
                    }
                }
            }
        }
        /* Safety fallback if somehow < q_nodes */
        for (int i = 0; i < m_pres && n_rem < q_nodes; i++) {
            int nid = base->target_ids[present_j[i]];
            if (!added[nid]) { added[nid] = 1; out_rem_tids[n_rem++] = nid; }
        }
    } else if (destroy_op == 7) {
        /* D8: Inter-Station Overlap-Boundary */
        int ov_j[V4_MAX_NODES];
        double ov_sc[V4_MAX_NODES];
        int n_ov = 0;
        int use_ptr = (ptr_s1 >= 0 && ptr_s1 < S && sol->station_types[ptr_s1] > 0);

        for (int i = 0; i < m_pres; i++) {
            int j = present_j[i];
            int cur_s = sol->t_s[j];
            int deg = 0;
            double min_other = 1e18;
            for (int s = 0; s < S; s++) {
                int k = sol->station_types[s];
                if (k <= 0) continue;
                if (dr_covers_tidx(ins, s, k, j)) {
                    deg++;
                    if (s != cur_s && ins->st_rt_mean[s][j] < min_other) {
                        min_other = ins->st_rt_mean[s][j];
                    }
                }
            }
            if (deg >= 2 && min_other < 1e17) {
                double reg = ins->st_rt_mean[cur_s][j] - min_other;
                if (use_ptr && (cur_s == ptr_s1 || dr_covers_tidx(ins, ptr_s1, sol->station_types[ptr_s1], j))) {
                    reg += 5.0;
                }
                ov_sc[n_ov] = reg;
                ov_j[n_ov] = j;
                n_ov++;
            }
        }

        uint8_t added[V4_MAX_NODES];
        memset(added, 0, sizeof(added));
        if (n_ov > 0) {
            int take = (n_ov < q_nodes) ? n_ov : q_nodes;
            n_rem = dr_select_rank_biased(eng, ins, ov_sc, ov_j, n_ov, take, 3, out_rem_tids);
            for (int k = 0; k < n_rem; k++) added[out_rem_tids[k]] = 1;
        }
        /* Top up from knn_j if overlap set < q_nodes */
        if (n_rem < q_nodes) {
            int seed_j = (n_rem > 0) ? ins->node_to_tidx[out_rem_tids[0]]
                                     : present_j[alns_rng_int(eng, m_pres)];
            if (seed_j >= 0 && seed_j < N) {
                int kc = base->knn_cnt[seed_j];
                for (int k = 0; k < kc && n_rem < q_nodes; k++) {
                    int nj = base->knn_j[seed_j][k];
                    if (nj >= 0 && nj < N && sol->t_s[nj] >= 0) {
                        int nid = base->target_ids[nj];
                        if (!added[nid]) {
                            added[nid] = 1;
                            out_rem_tids[n_rem++] = nid;
                        }
                    }
                }
            }
            for (int k = 0; k < m_pres && n_rem < q_nodes; k++) {
                int nid = base->target_ids[present_j[k]];
                if (!added[nid]) {
                    added[nid] = 1;
                    out_rem_tids[n_rem++] = nid;
                }
            }
        }
    } else if (destroy_op == 8) {
        /* D9: SISR Adjacent & Split String Removal (Christiaens & Vanden Berghe 2020 TS) */
        int tot_trips = 0, tot_nodes = 0;
        for (int si = 0; si < S; si++) {
            if (sol->station_types[si] <= 0) continue;
            for (int di = 0; di < 2; di++) {
                for (int t = 0; t < sol->n_trips[si][di]; t++) {
                    int len = sol->trip_len[si][di][t];
                    if (len > 0) { tot_trips++; tot_nodes += len; }
                }
            }
        }
        double avg_l = (tot_trips > 0) ? ((double)tot_nodes / (double)tot_trips) : 1.0;
        double l_max = (avg_l < 6.0) ? avg_l : 6.0;
        int ks_max = (int)floor(4.0 * (double)q_nodes / (1.0 + l_max)) + 1;
        ks_max = dr_clamp_int(ks_max, 1, 16);
        int k_s = 1 + alns_rng_int(eng, ks_max);

        int seed_j = present_j[alns_rng_int(eng, m_pres)];
        int nbr_order[V4_MAX_NODES];
        int n_ord = 0;
        uint8_t seen_j[V4_MAX_NODES];
        memset(seen_j, 0, sizeof(seen_j));
        nbr_order[n_ord++] = seed_j;
        seen_j[seed_j] = 1;
        for (int k = 0; k < base->knn_cnt[seed_j]; k++) {
            int nj = base->knn_j[seed_j][k];
            if (nj >= 0 && nj < N && !seen_j[nj] && sol->t_s[nj] >= 0) {
                seen_j[nj] = 1;
                nbr_order[n_ord++] = nj;
            }
        }
        /* Expand 2-hop neighbors if needed */
        int first_hop = n_ord;
        for (int h = 1; h < first_hop && n_ord < N; h++) {
            int hj = nbr_order[h];
            for (int k = 0; k < base->knn_cnt[hj] && n_ord < N; k++) {
                int nj = base->knn_j[hj][k];
                if (nj >= 0 && nj < N && !seen_j[nj] && sol->t_s[nj] >= 0) {
                    seen_j[nj] = 1;
                    nbr_order[n_ord++] = nj;
                }
            }
        }

        uint8_t trip_done[V4_MAX_STATIONS][2][V4_MAX_TRIPS_PER_DRONE];
        memset(trip_done, 0, sizeof(trip_done));
        uint8_t added[V4_MAX_NODES];
        memset(added, 0, sizeof(added));

        int ruined_trips = 0;
        for (int i = 0; i < n_ord && ruined_trips < k_s && n_rem < q_nodes; i++) {
            int j = nbr_order[i];
            int si = sol->t_s[j], di = sol->t_d[j], tr = sol->t_tr[j], pos = sol->t_pos[j];
            if (si < 0 || di < 0 || tr < 0 || trip_done[si][di][tr]) continue;
            trip_done[si][di][tr] = 1;
            ruined_trips++;

            int len = sol->trip_len[si][di][tr];
            if (len <= 0) continue;
            int max_lr = (len < 6) ? len : 6;
            int need = q_nodes - n_rem;
            if (max_lr > need) max_lr = need;
            if (max_lr < 1) max_lr = 1;
            int l_r = 1 + alns_rng_int(eng, max_lr);

            int do_split = (len >= 3 && l_r < len && alns_rng_dbl(eng) < 0.5);
            if (!do_split) {
                /* Contiguous string removal of length l_r containing pos */
                int a_lo = pos - l_r + 1;
                if (a_lo < 0) a_lo = 0;
                int a_hi = pos;
                if (a_hi > len - l_r) a_hi = len - l_r;
                int a = (a_hi > a_lo) ? (a_lo + alns_rng_int(eng, a_hi - a_lo + 1)) : a_lo;
                for (int p = a; p < a + l_r && p < len; p++) {
                    int nid = sol->trips[si][di][tr][p];
                    if (!added[nid]) { added[nid] = 1; out_rem_tids[n_rem++] = nid; }
                }
            } else {
                /* Split-string removal: preserve internal contiguous block P of length m >= 1 */
                int m = 1;
                while (m + l_r < len && alns_rng_dbl(eng) < 0.5) m++;
                int w_len = l_r + m;
                if (w_len > len) {
                    w_len = len;
                    m = w_len - l_r;
                    if (m < 1) m = 1;
                }
                int a_lo = pos - w_len + 1;
                if (a_lo < 0) a_lo = 0;
                int a_hi = pos;
                if (a_hi > len - w_len) a_hi = len - w_len;
                int a = (a_hi > a_lo) ? (a_lo + alns_rng_int(eng, a_hi - a_lo + 1)) : a_lo;

                int p_lo = (w_len >= m + 2) ? (a + 1) : a;
                int p_hi = (w_len >= m + 2) ? (a + w_len - m - 1) : (a + w_len - m);
                int p_start = (p_hi > p_lo) ? (p_lo + alns_rng_int(eng, p_hi - p_lo + 1)) : p_lo;

                for (int p = a; p < a + w_len && p < len; p++) {
                    if (p >= p_start && p < p_start + m) continue; /* preserved block P */
                    int nid = sol->trips[si][di][tr][p];
                    if (!added[nid]) { added[nid] = 1; out_rem_tids[n_rem++] = nid; }
                }
            }
        }
        if (n_rem == 0) {
            out_rem_tids[n_rem++] = base->target_ids[seed_j];
        }
    } else {
        /* D10: Historical Neighbor-Graph Arc-Mismatch Removal (Pisinger & Ropke 2007 COR) */
        if (eng->pool.elite_updates < 3 || eng->best.total_cost <= 1e-9) {
            for (int i = 0; i < m_pres; i++) {
                scores[i] = sol->node_drag_score[present_j[i]];
            }
        } else {
            double best_c = eng->best.total_cost;
            for (int i = 0; i < m_pres; i++) {
                int j = present_j[i];
                int si = sol->t_s[j], di = sol->t_d[j], tr = sol->t_tr[j], pos = sol->t_pos[j];
                int nid = base->target_ids[j];
                int dep = base->station_ids[si];
                int len = sol->trip_len[si][di][tr];
                int prev = (pos > 0) ? sol->trips[si][di][tr][pos - 1] : dep;
                int next = (pos + 1 < len) ? sol->trips[si][di][tr][pos + 1] : dep;
                double a1 = (double)eng->pool.hist_arc[di][prev][nid];
                double a2 = (double)eng->pool.hist_arc[di][nid][next];
                double s1 = (a1 > 1e8) ? 2.05 : (a1 / best_c);
                double s2 = (a2 > 1e8) ? 2.05 : (a2 / best_c);
                if (s1 > 2.05) s1 = 2.05;
                if (s2 > 2.05) s2 = 2.05;
                scores[i] = 0.5 * (s1 + s2);
            }
        }
        n_rem = dr_select_rank_biased(eng, ins, scores, present_j, m_pres, q_nodes, 3, out_rem_tids);
    }

    if (n_rem > 0) {
        remove_target_list_v4(ins, sol, out_rem_tids, n_rem);
    }
    return n_rem;
}

/* =========================================================================
 * 4. Exact Time-Dependent Insertion Primitives & All 8 Repair Ops (R1..R8)
 * ========================================================================= */

/* Evaluates inserting `tid` into `(si, di)` at `(trip_idx, pos)` with strict tol=0.0.
 * If `trip_idx == sol->n_trips[si][di]`, opens a new 1-node trip.
 * Returns 1 if strictly feasible (battery + duration + coverage), 0 otherwise. */
static int dr_eval_insert_slot(const ALNSInstanceV4 *ins, const ALNSSolutionV4 *sol,
                               int si, int di, int tid, int trip_idx, int pos,
                               double *delta_time_out, double *new_eng_out,
                               double *new_fly_out, double *new_calm_out) {
    const EnvInstanceV4 *base = &ins->base;
    int kind = sol->station_types[si];
    if (!dr_drone_allowed(kind, di)) return 0;
    if (!dr_covers_nid(ins, si, kind, tid)) return 0;

    int dep = base->station_ids[si];
    double cap = dr_bat_cap(base, kind, di);
    double max_dur = dr_max_dur(base, kind);
    int nt = sol->n_trips[si][di];

    if (trip_idx == nt) {
        if (nt >= V4_MAX_TRIPS_PER_DRONE) return 0;
        double t0 = sol->dr_time[si][di];
        double te = 0.0, eng = 0.0, fly = 0.0;
        if (!eval_single_trip_v4(base, dep, &tid, 1, t0, cap, &te, &eng, &fly)) return 0;
        if (te > max_dur) return 0;
        *delta_time_out = te - t0;
        if (new_eng_out) *new_eng_out = eng;
        if (new_fly_out) *new_fly_out = fly;
        if (new_calm_out) *new_calm_out = 2.0 * base->dist[dep][tid] / base->speed_m_per_min;
        return 1;
    }

    if (trip_idx < 0 || trip_idx > nt) return 0;
    int len = sol->trip_len[si][di][trip_idx];
    if (len >= V4_MAX_TRIP_LEN || pos < 0 || pos > len) return 0;

    int tmp[V4_MAX_TRIP_LEN];
    for (int i = 0; i < pos; i++) tmp[i] = sol->trips[si][di][trip_idx][i];
    tmp[pos] = tid;
    for (int i = pos; i < len; i++) tmp[i + 1] = sol->trips[si][di][trip_idx][i];
    int nlen = len + 1;

    double t_start = sol->trip_t_start[si][di][trip_idx];
    double te = 0.0, eng = 0.0, fly = 0.0;
    if (!eval_single_trip_v4(base, dep, tmp, nlen, t_start, cap, &te, &eng, &fly)) return 0;
    if (te > max_dur) return 0;

    double new_total_t;
    if (!base->wind.enabled) {
        double old_trip_dur = sol->trip_t_end[si][di][trip_idx] - t_start;
        double new_trip_dur = te - t_start;
        new_total_t = sol->dr_time[si][di] - old_trip_dur + new_trip_dur;
        if (new_total_t > max_dur) return 0;
    } else {
        double t_cur = te;
        for (int t = trip_idx + 1; t < nt; t++) {
            int l2 = sol->trip_len[si][di][t];
            if (l2 <= 0) continue;
            double te2 = 0.0, e2 = 0.0, f2 = 0.0;
            if (!eval_single_trip_v4(base, dep, sol->trips[si][di][t], l2, t_cur, cap, &te2, &e2, &f2)) {
                return 0;
            }
            t_cur = te2;
            if (t_cur > max_dur) return 0;
        }
        new_total_t = t_cur;
    }

    *delta_time_out = new_total_t - sol->dr_time[si][di];
    if (new_eng_out) *new_eng_out = eng;
    if (new_fly_out) *new_fly_out = fly;
    if (new_calm_out) {
        double dsum = 0.0;
        int prev = dep;
        for (int i = 0; i < nlen; i++) {
            dsum += base->dist[prev][tmp[i]];
            prev = tmp[i];
        }
        dsum += base->dist[prev][dep];
        *new_calm_out = dsum / base->speed_m_per_min;
    }
    return 1;
}

static void dr_apply_insert(ALNSSolutionV4 *sol, int si, int di, int tid, int trip_idx, int pos) {
    int nt = sol->n_trips[si][di];
    if (trip_idx >= nt) {
        sol->trips[si][di][nt][0] = tid;
        sol->trip_len[si][di][nt] = 1;
        sol->n_trips[si][di] = nt + 1;
    } else {
        int len = sol->trip_len[si][di][trip_idx];
        for (int i = len; i > pos; i--) {
            sol->trips[si][di][trip_idx][i] = sol->trips[si][di][trip_idx][i - 1];
        }
        sol->trips[si][di][trip_idx][pos] = tid;
        sol->trip_len[si][di][trip_idx] = len + 1;
    }
}

/* Fast 1-pt wind delta proxy + optimistic battery check for pre-screening existing-trip slots */
static int dr_fast_slot_proxy(const ALNSInstanceV4 *ins, const ALNSSolutionV4 *sol,
                              int si, int di, int tid, int t, int pos, double *proxy_out) {
    const EnvInstanceV4 *base = &ins->base;
    int len = sol->trip_len[si][di][t];
    if (len >= V4_MAX_TRIP_LEN) return 0;
    int dep = base->station_ids[si];
    int a = (pos == 0) ? dep : sol->trips[si][di][t][pos - 1];
    int b = (pos == len) ? dep : sol->trips[si][di][t][pos];
    int kind = sol->station_types[si];
    double cap = dr_bat_cap(base, kind, di);

    if (!base->wind.enabled) {
        double dfly = (base->dist[a][tid] + base->dist[tid][b] - base->dist[a][b]) / base->speed_m_per_min;
        double est_e = sol->trip_energy[si][di][t] + dfly * base->p1_flight + base->svc_energy[tid];
        if (est_e > cap + 1e-6) return 0;
        *proxy_out = dfly + base->svc_time[tid];
        return 1;
    }

    double t_est = 0.5 * (sol->trip_t_start[si][di][t] + sol->trip_t_end[si][di][t]);
    double f_at = fast_leg_minutes_1pt_v4(base, a, tid, t_est);
    double f_tb = fast_leg_minutes_1pt_v4(base, tid, b, t_est + f_at + base->svc_time[tid]);
    double f_ab = fast_leg_minutes_1pt_v4(base, a, b, t_est);
    double dfly = f_at + f_tb - f_ab;
    double est_e = sol->trip_energy[si][di][t] + dfly * base->p1_flight + base->svc_energy[tid];
    /* Allow slack on 1-pt wind approximation so feasible slots are never falsely dropped */
    if (est_e > cap * 1.12) return 0;
    *proxy_out = dfly + base->svc_time[tid];
    return 1;
}

/* Evaluates an arbitrary drone schedule array with strict tol=0.0 */
static int dr_eval_drone_array(const EnvInstanceV4 *base, int dep, int kind, int di,
                               int nt, const int tr[V4_MAX_TRIPS_PER_DRONE][V4_MAX_TRIP_LEN],
                               const int ln[V4_MAX_TRIPS_PER_DRONE], double *tot_time_out) {
    if (!dr_drone_allowed(kind, di)) {
        for (int t = 0; t < nt; t++) if (ln[t] > 0) return 0;
        *tot_time_out = 0.0;
        return 1;
    }
    double cap = dr_bat_cap(base, kind, di);
    double max_dur = dr_max_dur(base, kind);
    double rad = (kind == 2) ? base->large_rad : base->small_rad;
    double t_cur = 0.0;
    for (int t = 0; t < nt; t++) {
        int L = ln[t];
        if (L <= 0) continue;
        for (int i = 0; i < L; i++) {
            if (base->dist[dep][tr[t][i]] > rad) return 0;
        }
        double te = 0.0, eng = 0.0, fly = 0.0;
        if (!eval_single_trip_v4(base, dep, tr[t], L, t_cur, cap, &te, &eng, &fly)) return 0;
        t_cur = te;
        if (t_cur > max_dur) return 0;
    }
    *tot_time_out = t_cur;
    return 1;
}

/* Exact L! trip ordering (L <= 4) + 2-opt (L >= 5) */
static int dr_optimize_trip_order(const EnvInstanceV4 *base, int dep, double t_start,
                                  double cap, int *trip, int L, double *t_end_out) {
    double best_te = 1e18, eng = 0.0, fly = 0.0;
    int orig[V4_MAX_TRIP_LEN], best_arr[V4_MAX_TRIP_LEN];
    if (L <= 0) { *t_end_out = t_start; return 1; }
    memcpy(orig, trip, sizeof(int) * (size_t)L);
    int has_feas = 0;
    if (eval_single_trip_v4(base, dep, orig, L, t_start, cap, &best_te, &eng, &fly)) {
        memcpy(best_arr, orig, sizeof(int) * (size_t)L);
        has_feas = 1;
    }
    if (L >= 2 && L <= 4) {
        int n_perm = (L == 2) ? 2 : ((L == 3) ? 6 : 24);
        int cand[4];
        for (int k = 1; k < n_perm; k++) {
            for (int i = 0; i < L; i++) {
                int idx = (L == 2) ? DR_P2_TAB[k][i] : ((L == 3) ? DR_P3_TAB[k][i] : DR_P4_TAB[k][i]);
                cand[i] = orig[idx];
            }
            double te = 0.0;
            if (eval_single_trip_v4(base, dep, cand, L, t_start, cap, &te, &eng, &fly)) {
                if (!has_feas || te < best_te - 1e-9) {
                    best_te = te;
                    memcpy(best_arr, cand, sizeof(int) * (size_t)L);
                    has_feas = 1;
                }
            }
        }
    } else if (L >= 5 && has_feas) {
        int imp = 1;
        while (imp) {
            imp = 0;
            for (int a = 0; a < L - 1; a++) {
                for (int b = a + 1; b < L; b++) {
                    int cand[V4_MAX_TRIP_LEN];
                    memcpy(cand, best_arr, sizeof(int) * (size_t)L);
                    for (int i = 0; i <= (b - a) / 2; i++) {
                        int tmp = cand[a + i];
                        cand[a + i] = cand[b - i];
                        cand[b - i] = tmp;
                    }
                    double te = 0.0;
                    if (eval_single_trip_v4(base, dep, cand, L, t_start, cap, &te, &eng, &fly)
                        && te < best_te - 1e-9) {
                        best_te = te;
                        memcpy(best_arr, cand, sizeof(int) * (size_t)L);
                        imp = 1;
                    }
                }
            }
        }
    }
    if (!has_feas) return 0;
    memcpy(trip, best_arr, sizeof(int) * (size_t)L);
    *t_end_out = best_te;
    return 1;
}

typedef struct {
    int si, di, tr, pos;
    double proxy;
} DrPreSlot;

static int dr_prescreen_top_k(const ALNSInstanceV4 *ins, const ALNSSolutionV4 *sol,
                              int tid, int k_max, int blink_mode, ALNSEngineV4 *eng,
                              DrPreSlot *out_slots) {
    int S = ins->base.n_stations;
    int cnt = 0;
    int j = ins->node_to_tidx[tid];
    for (int si = 0; si < S; si++) {
        int kind = sol->station_types[si];
        if (!dr_covers_tidx(ins, si, kind, j)) continue;
        int d0 = (kind == 2) ? 0 : 1;
        for (int di = d0; di <= 1; di++) {
            int nt = sol->n_trips[si][di];
            for (int t = 0; t < nt; t++) {
                int len = sol->trip_len[si][di][t];
                if (len >= V4_MAX_TRIP_LEN) continue;
                for (int p = 0; p <= len; p++) {
                    if (blink_mode && alns_rng_dbl(eng) < 0.02) continue;
                    double pr = 0.0;
                    if (!dr_fast_slot_proxy(ins, sol, si, di, tid, t, p, &pr)) continue;
                    if (cnt < k_max) {
                        int idx = cnt++;
                        while (idx > 0 && pr < out_slots[idx - 1].proxy) {
                            out_slots[idx] = out_slots[idx - 1];
                            idx--;
                        }
                        out_slots[idx].si = si;
                        out_slots[idx].di = di;
                        out_slots[idx].tr = t;
                        out_slots[idx].pos = p;
                        out_slots[idx].proxy = pr;
                    } else if (pr < out_slots[k_max - 1].proxy) {
                        int idx = k_max - 1;
                        while (idx > 0 && pr < out_slots[idx - 1].proxy) {
                            out_slots[idx] = out_slots[idx - 1];
                            idx--;
                        }
                        out_slots[idx].si = si;
                        out_slots[idx].di = di;
                        out_slots[idx].tr = t;
                        out_slots[idx].pos = p;
                        out_slots[idx].proxy = pr;
                    }
                }
            }
        }
    }
    return cnt;
}

static double dr_min_open_rt(const ALNSInstanceV4 *ins, const ALNSSolutionV4 *sol, int j) {
    int S = ins->base.n_stations;
    double best = 1e18;
    for (int si = 0; si < S; si++) {
        int k = sol->station_types[si];
        if (dr_covers_tidx(ins, si, k, j)) {
            if (ins->st_rt_min[si][j] < best) best = ins->st_rt_min[si][j];
        }
    }
    return (best < 1e17) ? best : 0.0;
}

/* ---------- R1: Exact TD Cascade-Aware Greedy (Exposed) ---------- */
static int repair_r1_greedy_v4(ALNSEngineV4 *eng, ALNSSolutionV4 *sol,
                               const int *rem_tids, int n_rem) {
    if (n_rem <= 0) return 1;
    const ALNSInstanceV4 *ins = &eng->ins;
    int S = ins->base.n_stations;

    int order[V4_MAX_NODES];
    double key[V4_MAX_NODES];
    for (int i = 0; i < n_rem; i++) {
        order[i] = rem_tids[i];
        int j = ins->node_to_tidx[rem_tids[i]];
        key[i] = dr_min_open_rt(ins, sol, j);
    }
    dr_sort_desc_idx(key, order, n_rem);

    for (int i = 0; i < n_rem; i++) {
        int tid = order[i];
        int j = ins->node_to_tidx[tid];
        DrPreSlot pre[12];
        int n_pre = dr_prescreen_top_k(ins, sol, tid, 8, 0, eng, pre);

        double best_dt = 1e18;
        int b_si = -1, b_di = -1, b_tr = -1, b_pos = -1;

        for (int k = 0; k < n_pre; k++) {
            double dt = 0.0;
            if (dr_eval_insert_slot(ins, sol, pre[k].si, pre[k].di, tid, pre[k].tr, pre[k].pos,
                                    &dt, NULL, NULL, NULL)) {
                if (dt < best_dt) {
                    best_dt = dt;
                    b_si = pre[k].si; b_di = pre[k].di; b_tr = pre[k].tr; b_pos = pre[k].pos;
                }
            }
        }
        /* Always check opening a new 1-node trip on every open covering drone */
        for (int si = 0; si < S; si++) {
            int kind = sol->station_types[si];
            if (!dr_covers_tidx(ins, si, kind, j)) continue;
            int d0 = (kind == 2) ? 0 : 1;
            for (int di = d0; di <= 1; di++) {
                double dt = 0.0;
                int nt = sol->n_trips[si][di];
                if (dr_eval_insert_slot(ins, sol, si, di, tid, nt, 0, &dt, NULL, NULL, NULL)) {
                    if (dt < best_dt) {
                        best_dt = dt;
                        b_si = si; b_di = di; b_tr = nt; b_pos = 0;
                    }
                }
            }
        }

        /* If top-8 pre-screen missed a feasible existing slot and new-trip failed, full scan */
        if (b_si < 0) {
            for (int si = 0; si < S; si++) {
                int kind = sol->station_types[si];
                if (!dr_covers_tidx(ins, si, kind, j)) continue;
                int d0 = (kind == 2) ? 0 : 1;
                for (int di = d0; di <= 1; di++) {
                    for (int t = 0; t < sol->n_trips[si][di]; t++) {
                        int len = sol->trip_len[si][di][t];
                        for (int p = 0; p <= len; p++) {
                            double dt = 0.0;
                            if (dr_eval_insert_slot(ins, sol, si, di, tid, t, p, &dt, NULL, NULL, NULL)) {
                                if (dt < best_dt) {
                                    best_dt = dt;
                                    b_si = si; b_di = di; b_tr = t; b_pos = p;
                                }
                            }
                        }
                    }
                }
            }
        }

        if (b_si < 0) return 0;
        dr_apply_insert(sol, b_si, b_di, tid, b_tr, b_pos);
        sol->dirty_station[b_si] = 1;
        sol->boundary_dirty = 1;
        eval_station_v4(ins, sol, b_si);
    }
    recompute_solution_totals_v4(ins, sol);
    return sol->feasible ? 1 : 0;
}

/* ---------- R2: True Incremental TD Regret-2/3 (Exposed) ---------- */
typedef struct {
    double c1, c2;
    int16_t t1, p1;
    int16_t t2, p2;
} DrDroneBest2;

/* Finds best-2 distinct-trip insertion slots for `tid` on single drone `(si, di)` */
static void dr_best2_on_drone(const ALNSInstanceV4 *ins, const ALNSSolutionV4 *sol,
                              int si, int di, int tid, DrDroneBest2 *out) {
    out->c1 = 1e18; out->c2 = 1e18;
    out->t1 = -1; out->p1 = -1;
    out->t2 = -1; out->p2 = -1;

    int kind = sol->station_types[si];
    if (!dr_drone_allowed(kind, di)) return;
    if (!dr_covers_nid(ins, si, kind, tid)) return;

    int nt = sol->n_trips[si][di];
    /* Pre-screen up to 6 best slots on this drone */
    DrPreSlot pre[6];
    int n_pre = 0;
    for (int t = 0; t < nt; t++) {
        int len = sol->trip_len[si][di][t];
        if (len >= V4_MAX_TRIP_LEN) continue;
        double best_p_pr = 1e18;
        int best_p = -1;
        for (int p = 0; p <= len; p++) {
            double pr = 0.0;
            if (dr_fast_slot_proxy(ins, sol, si, di, tid, t, p, &pr) && pr < best_p_pr) {
                best_p_pr = pr;
                best_p = p;
            }
        }
        if (best_p >= 0) {
            if (n_pre < 6) {
                int idx = n_pre++;
                while (idx > 0 && best_p_pr < pre[idx - 1].proxy) {
                    pre[idx] = pre[idx - 1];
                    idx--;
                }
                pre[idx].si = si; pre[idx].di = di; pre[idx].tr = t; pre[idx].pos = best_p;
                pre[idx].proxy = best_p_pr;
            } else if (best_p_pr < pre[5].proxy) {
                int idx = 5;
                while (idx > 0 && best_p_pr < pre[idx - 1].proxy) {
                    pre[idx] = pre[idx - 1];
                    idx--;
                }
                pre[idx].si = si; pre[idx].di = di; pre[idx].tr = t; pre[idx].pos = best_p;
                pre[idx].proxy = best_p_pr;
            }
        }
    }

    for (int k = 0; k < n_pre; k++) {
        double dt = 0.0;
        if (dr_eval_insert_slot(ins, sol, si, di, tid, pre[k].tr, pre[k].pos, &dt, NULL, NULL, NULL)) {
            if (dt < out->c1) {
                out->c2 = out->c1; out->t2 = out->t1; out->p2 = out->p1;
                out->c1 = dt; out->t1 = (int16_t)pre[k].tr; out->p1 = (int16_t)pre[k].pos;
            } else if (dt < out->c2) {
                out->c2 = dt; out->t2 = (int16_t)pre[k].tr; out->p2 = (int16_t)pre[k].pos;
            }
        }
    }

    /* New trip slot */
    double dt_new = 0.0;
    if (dr_eval_insert_slot(ins, sol, si, di, tid, nt, 0, &dt_new, NULL, NULL, NULL)) {
        if (dt_new < out->c1) {
            out->c2 = out->c1; out->t2 = out->t1; out->p2 = out->p1;
            out->c1 = dt_new; out->t1 = (int16_t)nt; out->p1 = 0;
        } else if (dt_new < out->c2) {
            out->c2 = dt_new; out->t2 = (int16_t)nt; out->p2 = 0;
        }
    }
}

static int repair_r2_regret_v4(ALNSEngineV4 *eng, ALNSSolutionV4 *sol,
                               const int *rem_tids, int n_rem) {
    if (n_rem <= 0) return 1;
    const ALNSInstanceV4 *ins = &eng->ins;
    int S = ins->base.n_stations;

    /* Batch if n_rem > 96 to bound stack footprint tightly */
    if (n_rem > 96) {
        if (!repair_r1_greedy_v4(eng, sol, rem_tids, n_rem - 96)) return 0;
        rem_tids += (n_rem - 96);
        n_rem = 96;
    }

    DrDroneBest2 cache[96][V4_MAX_STATIONS * 2];
    uint8_t done[96];
    memset(done, 0, (size_t)n_rem);

    int n_dk = S * 2;
    for (int u = 0; u < n_rem; u++) {
        int tid = rem_tids[u];
        for (int si = 0; si < S; si++) {
            for (int di = 0; di < 2; di++) {
                dr_best2_on_drone(ins, sol, si, di, tid, &cache[u][si * 2 + di]);
            }
        }
    }

    for (int step = 0; step < n_rem; step++) {
        int pick_u = -1;
        double best_reg = -1e30;
        double pick_c1 = 1e18;
        int p_si = -1, p_di = -1, p_tr = -1, p_pos = -1;

        for (int u = 0; u < n_rem; u++) {
            if (done[u]) continue;
            double c1 = 1e18, c2 = 1e18, c3 = 1e18;
            int b_si = -1, b_di = -1, b_tr = -1, b_pos = -1;

            for (int dk = 0; dk < n_dk; dk++) {
                const DrDroneBest2 *db = &cache[u][dk];
                if (db->c1 < 1e17) {
                    int si = dk >> 1, di = dk & 1;
                    double v = db->c1;
                    if (v < c1) {
                        c3 = c2; c2 = c1; c1 = v;
                        b_si = si; b_di = di; b_tr = db->t1; b_pos = db->p1;
                    } else if (v < c2) {
                        c3 = c2; c2 = v;
                    } else if (v < c3) {
                        c3 = v;
                    }
                }
                if (db->c2 < 1e17) {
                    double v = db->c2;
                    if (v < c2) {
                        c3 = c2; c2 = v;
                    } else if (v < c3) {
                        c3 = v;
                    }
                }
            }

            if (b_si < 0 || c1 >= 1e17) return 0;

            double reg;
            if (c2 >= 1e17) {
                reg = 1e12 - c1;
            } else if (c3 >= 1e17) {
                reg = (c2 - c1) + 0.5 * (1e6 - c1);
            } else {
                reg = (c2 - c1) + 0.5 * (c3 - c1);
            }

            if (reg > best_reg + 1e-9 || (fabs(reg - best_reg) <= 1e-9 && c1 < pick_c1)) {
                best_reg = reg;
                pick_c1 = c1;
                pick_u = u;
                p_si = b_si; p_di = b_di; p_tr = b_tr; p_pos = b_pos;
            }
        }

        if (pick_u < 0 || p_si < 0) return 0;
        done[pick_u] = 1;
        dr_apply_insert(sol, p_si, p_di, rem_tids[pick_u], p_tr, p_pos);
        sol->dirty_station[p_si] = 1;
        sol->boundary_dirty = 1;
        eval_station_v4(ins, sol, p_si);

        /* Incrementally recompute ONLY slots on modified drone (p_si, p_di) */
        int mod_dk = p_si * 2 + p_di;
        int mod_kind = sol->station_types[p_si];
        for (int u = 0; u < n_rem; u++) {
            if (done[u]) continue;
            if (dr_covers_nid(ins, p_si, mod_kind, rem_tids[u])) {
                dr_best2_on_drone(ins, sol, p_si, p_di, rem_tids[u], &cache[u][mod_dk]);
            }
        }
    }

    recompute_solution_totals_v4(ins, sol);
    return sol->feasible ? 1 : 0;
}

/* ---------- R3: General Aerodynamic Tailwind-Alignment & Battery-Headroom ---------- */
static int repair_r3_aero_v4(ALNSEngineV4 *eng, ALNSSolutionV4 *sol,
                             const int *rem_tids, int n_rem) {
    if (n_rem <= 0) return 1;
    const ALNSInstanceV4 *ins = &eng->ins;
    const EnvInstanceV4 *base = &ins->base;
    int S = base->n_stations;

    int order[V4_MAX_NODES];
    double key[V4_MAX_NODES];
    for (int i = 0; i < n_rem; i++) {
        order[i] = rem_tids[i];
        int j = ins->node_to_tidx[rem_tids[i]];
        key[i] = dr_min_open_rt(ins, sol, j);
    }
    dr_sort_desc_idx(key, order, n_rem);

    for (int i = 0; i < n_rem; i++) {
        int tid = order[i];
        int j = ins->node_to_tidx[tid];
        DrPreSlot pre[12];
        int n_pre = dr_prescreen_top_k(ins, sol, tid, 10, 0, eng, pre);

        double best_sc = 1e18;
        int b_si = -1, b_di = -1, b_tr = -1, b_pos = -1;

        for (int k = 0; k < n_pre; k++) {
            double dt = 0.0, e_new = 0.0, fly_new = 0.0, calm_new = 0.0;
            if (dr_eval_insert_slot(ins, sol, pre[k].si, pre[k].di, tid, pre[k].tr, pre[k].pos,
                                    &dt, &e_new, &fly_new, &calm_new)) {
                double cap = dr_bat_cap(base, sol->station_types[pre[k].si], pre[k].di);
                double tw_saved = base->wind.enabled ? (calm_new - fly_new) : 0.0;
                double sc = dt - 0.35 * tw_saved + 0.8 * (e_new / (cap - e_new + 0.05));
                if (sc < best_sc) {
                    best_sc = sc;
                    b_si = pre[k].si; b_di = pre[k].di; b_tr = pre[k].tr; b_pos = pre[k].pos;
                }
            }
        }
        for (int si = 0; si < S; si++) {
            int kind = sol->station_types[si];
            if (!dr_covers_tidx(ins, si, kind, j)) continue;
            int d0 = (kind == 2) ? 0 : 1;
            for (int di = d0; di <= 1; di++) {
                double dt = 0.0, e_new = 0.0, fly_new = 0.0, calm_new = 0.0;
                int nt = sol->n_trips[si][di];
                if (dr_eval_insert_slot(ins, sol, si, di, tid, nt, 0, &dt, &e_new, &fly_new, &calm_new)) {
                    double cap = dr_bat_cap(base, kind, di);
                    double tw_saved = base->wind.enabled ? (calm_new - fly_new) : 0.0;
                    double sc = dt - 0.35 * tw_saved + 0.8 * (e_new / (cap - e_new + 0.05));
                    if (sc < best_sc) {
                        best_sc = sc;
                        b_si = si; b_di = di; b_tr = nt; b_pos = 0;
                    }
                }
            }
        }
        if (b_si < 0) return 0;
        dr_apply_insert(sol, b_si, b_di, tid, b_tr, b_pos);
        sol->dirty_station[b_si] = 1;
        sol->boundary_dirty = 1;
        eval_station_v4(ins, sol, b_si);
    }
    recompute_solution_totals_v4(ins, sol);
    return sol->feasible ? 1 : 0;
}

/* Calm-air LD/SD subset-sum balance (M <= 12) + exact L! polish */
static void dr_calm_station_dp_balance(const ALNSInstanceV4 *ins, ALNSSolutionV4 *sol, int si) {
    const EnvInstanceV4 *base = &ins->base;
    int kind = sol->station_types[si];
    if (kind <= 0) return;
    int dep = base->station_ids[si];
    int d0 = (kind == 2) ? 0 : 1;

    /* Exact L! intra-trip polish */
    for (int di = d0; di <= 1; di++) {
        double cap = dr_bat_cap(base, kind, di);
        double t_cur = 0.0;
        for (int t = 0; t < sol->n_trips[si][di]; t++) {
            double te = t_cur;
            if (dr_optimize_trip_order(base, dep, t_cur, cap, sol->trips[si][di][t],
                                       sol->trip_len[si][di][t], &te)) {
                t_cur = te;
            }
        }
    }
    eval_station_v4(ins, sol, si);

    /* For DABS with M <= 12, balance LD/SD workload via exact bitmask subset-sum */
    if (kind != 2) return;
    int M = sol->n_trips[si][0] + sol->n_trips[si][1];
    if (M <= 1 || M > 12) return;

    int pool_tr[12][V4_MAX_TRIP_LEN];
    int pool_ln[12];
    double pool_dur[12];
    uint8_t sd_ok[12];
    int idx = 0;
    for (int di = 0; di < 2; di++) {
        for (int t = 0; t < sol->n_trips[si][di]; t++) {
            int L = sol->trip_len[si][di][t];
            if (L <= 0) continue;
            memcpy(pool_tr[idx], sol->trips[si][di][t], sizeof(int) * (size_t)L);
            pool_ln[idx] = L;
            double te = 0.0, eng = 0.0, fly = 0.0;
            eval_single_trip_v4(base, dep, pool_tr[idx], L, 0.0, base->large_bat, &te, &eng, &fly);
            pool_dur[idx] = te;
            sd_ok[idx] = (eng <= base->small_bat) ? 1 : 0;
            idx++;
        }
    }
    M = idx;
    if (M <= 1) return;

    double best_mk = fmax(sol->dr_time[si][0], sol->dr_time[si][1]);
    int best_mask = -1;
    int lim_m = 1 << M;
    for (int mask = 0; mask < lim_m; mask++) {
        double t0 = 0.0, t1 = 0.0;
        int ok = 1;
        for (int k = 0; k < M; k++) {
            if (mask & (1 << k)) {
                if (!sd_ok[k]) { ok = 0; break; }
                t1 += pool_dur[k];
            } else {
                t0 += pool_dur[k];
            }
        }
        if (!ok || t0 > base->large_dur || t1 > base->large_dur) continue;
        double mk = fmax(t0, t1);
        if (mk < best_mk - 1e-6) {
            best_mk = mk;
            best_mask = mask;
        }
    }

    if (best_mask >= 0) {
        int n0 = 0, n1 = 0;
        for (int k = 0; k < M; k++) {
            if (best_mask & (1 << k)) {
                memcpy(sol->trips[si][1][n1], pool_tr[k], sizeof(int) * (size_t)pool_ln[k]);
                sol->trip_len[si][1][n1++] = pool_ln[k];
            } else {
                memcpy(sol->trips[si][0][n0], pool_tr[k], sizeof(int) * (size_t)pool_ln[k]);
                sol->trip_len[si][0][n0++] = pool_ln[k];
            }
        }
        sol->n_trips[si][0] = n0;
        sol->n_trips[si][1] = n1;
        eval_station_v4(ins, sol, si);
    }
}

/* ---------- R4: Wind-Phase Time-Bucketed + Capped Exact Bitmask-DP Repair ---------- */
static int repair_r4_phase_dp_v4(ALNSEngineV4 *eng, ALNSSolutionV4 *sol,
                                 const int *rem_tids, int n_rem) {
    if (n_rem <= 0) return 1;
    const ALNSInstanceV4 *ins = &eng->ins;
    const EnvInstanceV4 *base = &ins->base;
    int S = base->n_stations;

    int order[V4_MAX_NODES];
    double key[V4_MAX_NODES];
    for (int i = 0; i < n_rem; i++) {
        order[i] = rem_tids[i];
        int j = ins->node_to_tidx[rem_tids[i]];
        if (base->wind.enabled) {
            double best_rng = 0.0;
            for (int si = 0; si < S; si++) {
                if (!dr_covers_tidx(ins, si, sol->station_types[si], j)) continue;
                double pmax = 0.0;
                for (int ph = 0; ph < V4_PHASES; ph++) {
                    if (ins->st_rt_phase[si][j][ph] > pmax) pmax = ins->st_rt_phase[si][j][ph];
                }
                double r = pmax - ins->st_rt_min[si][j];
                if (r > best_rng) best_rng = r;
            }
            key[i] = best_rng;
        } else {
            key[i] = dr_min_open_rt(ins, sol, j);
        }
    }
    dr_sort_desc_idx(key, order, n_rem);

    uint8_t mod_st[V4_MAX_STATIONS];
    memset(mod_st, 0, sizeof(mod_st));
    double bin_w = base->large_dur / (double)V4_PHASES;
    if (bin_w < 1e-6) bin_w = 1.0;

    for (int i = 0; i < n_rem; i++) {
        int tid = order[i];
        int j = ins->node_to_tidx[tid];
        DrPreSlot pre[12];
        int n_pre = dr_prescreen_top_k(ins, sol, tid, 10, 0, eng, pre);

        double best_sc = 1e18;
        int b_si = -1, b_di = -1, b_tr = -1, b_pos = -1;

        for (int k = 0; k < n_pre; k++) {
            double dt = 0.0;
            if (dr_eval_insert_slot(ins, sol, pre[k].si, pre[k].di, tid, pre[k].tr, pre[k].pos,
                                    &dt, NULL, NULL, NULL)) {
                double sc = dt;
                if (base->wind.enabled) {
                    int ph = dr_clamp_int((int)(sol->trip_t_start[pre[k].si][pre[k].di][pre[k].tr] / bin_w),
                                          0, V4_PHASES - 1);
                    sc += 0.4 * (ins->st_rt_phase[pre[k].si][j][ph] - ins->st_rt_min[pre[k].si][j]);
                }
                if (sc < best_sc) {
                    best_sc = sc;
                    b_si = pre[k].si; b_di = pre[k].di; b_tr = pre[k].tr; b_pos = pre[k].pos;
                }
            }
        }
        for (int si = 0; si < S; si++) {
            int kind = sol->station_types[si];
            if (!dr_covers_tidx(ins, si, kind, j)) continue;
            int d0 = (kind == 2) ? 0 : 1;
            for (int di = d0; di <= 1; di++) {
                double dt = 0.0;
                int nt = sol->n_trips[si][di];
                if (dr_eval_insert_slot(ins, sol, si, di, tid, nt, 0, &dt, NULL, NULL, NULL)) {
                    double sc = dt;
                    if (base->wind.enabled) {
                        int ph = dr_clamp_int((int)(sol->dr_time[si][di] / bin_w), 0, V4_PHASES - 1);
                        sc += 0.4 * (ins->st_rt_phase[si][j][ph] - ins->st_rt_min[si][j]);
                    }
                    if (sc < best_sc) {
                        best_sc = sc;
                        b_si = si; b_di = di; b_tr = nt; b_pos = 0;
                    }
                }
            }
        }
        if (b_si < 0) return 0;
        dr_apply_insert(sol, b_si, b_di, tid, b_tr, b_pos);
        sol->dirty_station[b_si] = 1;
        sol->boundary_dirty = 1;
        mod_st[b_si] = 1;
        eval_station_v4(ins, sol, b_si);
    }

    /* Post-insertion Capped Exact Bitmask-DP (HARD CAP M <= 12 trips/station) */
    for (int si = 0; si < S; si++) {
        if (!mod_st[si] || sol->station_types[si] <= 0) continue;
        int M = sol->n_trips[si][0] + sol->n_trips[si][1];
        if (M <= 0 || M > 12) continue;

        if (!base->wind.enabled) {
            dr_calm_station_dp_balance(ins, sol, si);
        } else {
            int kind = sol->station_types[si];
            double cur_tot = sol->dr_time[si][0] + sol->dr_time[si][1];
            int nt0 = sol->n_trips[si][0], nt1 = sol->n_trips[si][1];
            int tr0[V4_MAX_TRIPS_PER_DRONE][V4_MAX_TRIP_LEN], ln0[V4_MAX_TRIPS_PER_DRONE];
            int tr1[V4_MAX_TRIPS_PER_DRONE][V4_MAX_TRIP_LEN], ln1[V4_MAX_TRIPS_PER_DRONE];
            for (int t = 0; t < nt0; t++) {
                ln0[t] = sol->trip_len[si][0][t];
                memcpy(tr0[t], sol->trips[si][0][t], sizeof(int) * (size_t)ln0[t]);
            }
            for (int t = 0; t < nt1; t++) {
                ln1[t] = sol->trip_len[si][1][t];
                memcpy(tr1[t], sol->trips[si][1][t], sizeof(int) * (size_t)ln1[t]);
            }
            double dp_tot = 1e18;
            int ok = 0;
            if (kind == 2) {
                ok = dp_station_two_drone_wind_v4(base, si, kind, &nt0, tr0, ln0, &nt1, tr1, ln1, &dp_tot);
            } else if (kind == 1 && nt1 > 0) {
                ok = dp_schedule_trips_wind_v4(base, si, kind, 1, nt1, tr1, ln1, &dp_tot);
            }
            if (ok && dp_tot < cur_tot - 1e-7) {
                sol->n_trips[si][0] = nt0;
                for (int t = 0; t < nt0; t++) {
                    sol->trip_len[si][0][t] = ln0[t];
                    memcpy(sol->trips[si][0][t], tr0[t], sizeof(int) * (size_t)ln0[t]);
                }
                sol->n_trips[si][1] = nt1;
                for (int t = 0; t < nt1; t++) {
                    sol->trip_len[si][1][t] = ln1[t];
                    memcpy(sol->trips[si][1][t], tr1[t], sizeof(int) * (size_t)ln1[t]);
                }
                eval_station_v4(ins, sol, si);
            }
        }
    }

    recompute_solution_totals_v4(ins, sol);
    return sol->feasible ? 1 : 0;
}

/* ---------- R5: Cross-Station Convex Shadow-Price Load-Balanced ---------- */
static int repair_r5_loadbal_v4(ALNSEngineV4 *eng, ALNSSolutionV4 *sol,
                                const int *rem_tids, int n_rem) {
    if (n_rem <= 0) return 1;
    const ALNSInstanceV4 *ins = &eng->ins;
    const EnvInstanceV4 *base = &ins->base;
    int S = base->n_stations;

    int order[V4_MAX_NODES];
    double key[V4_MAX_NODES];
    for (int i = 0; i < n_rem; i++) {
        order[i] = rem_tids[i];
        int j = ins->node_to_tidx[rem_tids[i]];
        int deg = 0;
        for (int si = 0; si < S; si++) {
            if (dr_covers_tidx(ins, si, sol->station_types[si], j)) deg++;
        }
        /* Multi-covered boundary targets first */
        key[i] = ((deg >= 2) ? 1000.0 * (double)deg : 0.0) + dr_min_open_rt(ins, sol, j);
    }
    dr_sort_desc_idx(key, order, n_rem);

    for (int i = 0; i < n_rem; i++) {
        int tid = order[i];
        int j = ins->node_to_tidx[tid];
        DrPreSlot pre[12];
        int n_pre = dr_prescreen_top_k(ins, sol, tid, 10, 0, eng, pre);

        double best_sc = 1e18;
        int b_si = -1, b_di = -1, b_tr = -1, b_pos = -1;

        for (int k = 0; k < n_pre; k++) {
            double dt = 0.0;
            if (dr_eval_insert_slot(ins, sol, pre[k].si, pre[k].di, tid, pre[k].tr, pre[k].pos,
                                    &dt, NULL, NULL, NULL)) {
                double md = dr_max_dur(base, sol->station_types[pre[k].si]);
                double util = (sol->dr_time[pre[k].si][pre[k].di] + dt) / (md + 1e-9);
                double ex = (util > 0.75) ? (util - 0.75) : 0.0;
                double sc = dt * (1.0 + 3.0 * ex * ex);
                if (sc < best_sc) {
                    best_sc = sc;
                    b_si = pre[k].si; b_di = pre[k].di; b_tr = pre[k].tr; b_pos = pre[k].pos;
                }
            }
        }
        for (int si = 0; si < S; si++) {
            int kind = sol->station_types[si];
            if (!dr_covers_tidx(ins, si, kind, j)) continue;
            int d0 = (kind == 2) ? 0 : 1;
            double md = dr_max_dur(base, kind);
            for (int di = d0; di <= 1; di++) {
                double dt = 0.0;
                int nt = sol->n_trips[si][di];
                if (dr_eval_insert_slot(ins, sol, si, di, tid, nt, 0, &dt, NULL, NULL, NULL)) {
                    double util = (sol->dr_time[si][di] + dt) / (md + 1e-9);
                    double ex = (util > 0.75) ? (util - 0.75) : 0.0;
                    double sc = dt * (1.0 + 3.0 * ex * ex);
                    if (sc < best_sc) {
                        best_sc = sc;
                        b_si = si; b_di = di; b_tr = nt; b_pos = 0;
                    }
                }
            }
        }
        if (b_si < 0) return 0;
        dr_apply_insert(sol, b_si, b_di, tid, b_tr, b_pos);
        sol->dirty_station[b_si] = 1;
        sol->boundary_dirty = 1;
        eval_station_v4(ins, sol, b_si);
    }
    recompute_solution_totals_v4(ins, sol);
    return sol->feasible ? 1 : 0;
}

/* ---------- R6: Split-Merge & 1-Level Ejection-Chain Trip Rebuilder ---------- */
static int repair_r6_split_eject_v4(ALNSEngineV4 *eng, ALNSSolutionV4 *sol,
                                    const int *rem_tids, int n_rem) {
    if (n_rem <= 0) return 1;
    const ALNSInstanceV4 *ins = &eng->ins;
    const EnvInstanceV4 *base = &ins->base;
    int S = base->n_stations;

    int order[V4_MAX_NODES];
    double key[V4_MAX_NODES];
    for (int i = 0; i < n_rem; i++) {
        order[i] = rem_tids[i];
        key[i] = dr_min_open_rt(ins, sol, ins->node_to_tidx[rem_tids[i]]);
    }
    dr_sort_desc_idx(key, order, n_rem);

    for (int i = 0; i < n_rem; i++) {
        int tid = order[i];
        int j = ins->node_to_tidx[tid];

        /* 1. Best direct existing-trip and new-trip insertions */
        DrPreSlot pre[10];
        int n_pre = dr_prescreen_top_k(ins, sol, tid, 8, 0, eng, pre);
        double best_dir = 1e18;
        int d_si = -1, d_di = -1, d_tr = -1, d_pos = -1;
        double best_new = 1e18;
        int n_si = -1, n_di = -1;

        for (int k = 0; k < n_pre; k++) {
            double dt = 0.0;
            if (dr_eval_insert_slot(ins, sol, pre[k].si, pre[k].di, tid, pre[k].tr, pre[k].pos,
                                    &dt, NULL, NULL, NULL)) {
                if (dt < best_dir) {
                    best_dir = dt;
                    d_si = pre[k].si; d_di = pre[k].di; d_tr = pre[k].tr; d_pos = pre[k].pos;
                }
            }
        }
        for (int si = 0; si < S; si++) {
            int kind = sol->station_types[si];
            if (!dr_covers_tidx(ins, si, kind, j)) continue;
            int d0 = (kind == 2) ? 0 : 1;
            for (int di = d0; di <= 1; di++) {
                double dt = 0.0;
                int nt = sol->n_trips[si][di];
                if (dr_eval_insert_slot(ins, sol, si, di, tid, nt, 0, &dt, NULL, NULL, NULL)) {
                    if (dt < best_new) {
                        best_new = dt;
                        n_si = si; n_di = di;
                    }
                }
            }
        }

        double best_total = (best_dir <= best_new) ? best_dir : best_new;
        int mode_win = (best_dir <= best_new && d_si >= 0) ? 0 : ((n_si >= 0) ? 1 : -1);

        /* Best split / ejection candidate storage */
        int ej_si = -1, ej_di = -1, ej_tr = -1, ej_k = -1, ej_pos = -1;
        int ej_r_si = -1, ej_r_di = -1, ej_r_tr = -1, ej_r_pos = -1;
        int sp_si = -1, sp_di = -1, sp_tr = -1;
        int sp_a[V4_MAX_TRIP_LEN], sp_b[V4_MAX_TRIP_LEN], sp_la = 0, sp_lb = 0;

        /* 2. If direct existing insertion failed or is costly, check nearest battery-full trips */
        if (d_si < 0 || best_dir > 0.85 * best_new) {
            typedef struct { int si, di, tr; double dmin; } NearTrip;
            NearTrip near_t[3];
            int n_near = 0;
            for (int si = 0; si < S; si++) {
                int kind = sol->station_types[si];
                if (!dr_covers_tidx(ins, si, kind, j)) continue;
                int d0 = (kind == 2) ? 0 : 1;
                for (int di = d0; di <= 1; di++) {
                    for (int t = 0; t < sol->n_trips[si][di]; t++) {
                        int len = sol->trip_len[si][di][t];
                        if (len <= 0 || len > 4) continue;
                        double dmin = 1e18;
                        for (int p = 0; p < len; p++) {
                            double dd = base->dist[tid][sol->trips[si][di][t][p]];
                            if (dd < dmin) dmin = dd;
                        }
                        if (n_near < 3) {
                            int idx = n_near++;
                            while (idx > 0 && dmin < near_t[idx - 1].dmin) {
                                near_t[idx] = near_t[idx - 1];
                                idx--;
                            }
                            near_t[idx].si = si; near_t[idx].di = di; near_t[idx].tr = t; near_t[idx].dmin = dmin;
                        } else if (dmin < near_t[2].dmin) {
                            int idx = 2;
                            while (idx > 0 && dmin < near_t[idx - 1].dmin) {
                                near_t[idx] = near_t[idx - 1];
                                idx--;
                            }
                            near_t[idx].si = si; near_t[idx].di = di; near_t[idx].tr = t; near_t[idx].dmin = dmin;
                        }
                    }
                }
            }

            for (int nt_i = 0; nt_i < n_near; nt_i++) {
                int si = near_t[nt_i].si, di = near_t[nt_i].di, tr = near_t[nt_i].tr;
                int kind = sol->station_types[si];
                int dep = base->station_ids[si];
                double cap = dr_bat_cap(base, kind, di);
                double max_dur = dr_max_dur(base, kind);
                int len = sol->trip_len[si][di][tr];
                int orig_tr[V4_MAX_TRIP_LEN];
                memcpy(orig_tr, sol->trips[si][di][tr], sizeof(int) * (size_t)len);
                int ntrips = sol->n_trips[si][di];
                double old_dr_t = sol->dr_time[si][di];

                /* (a) 1-Level Ejection-Insert: eject orig_tr[k], insert tid into tr, re-insert v */
                for (int k = 0; k < len; k++) {
                    int ej_v = orig_tr[k];
                    int rem_arr[V4_MAX_TRIP_LEN];
                    int rlen = 0;
                    for (int p = 0; p < len; p++) if (p != k) rem_arr[rlen++] = orig_tr[p];

                    double best_d1 = 1e18;
                    int best_pos = -1;
                    for (int pos = 0; pos <= rlen; pos++) {
                        int cand_tr[V4_MAX_TRIP_LEN];
                        for (int p = 0; p < pos; p++) cand_tr[p] = rem_arr[p];
                        cand_tr[pos] = tid;
                        for (int p = pos; p < rlen; p++) cand_tr[p + 1] = rem_arr[p];

                        double t_cur = sol->trip_t_start[si][di][tr];
                        double te = 0.0, eng = 0.0, fly = 0.0;
                        if (!eval_single_trip_v4(base, dep, cand_tr, len, t_cur, cap, &te, &eng, &fly)) continue;
                        if (te > max_dur) continue;
                        double new_dr_t;
                        if (!base->wind.enabled) {
                            new_dr_t = old_dr_t - (sol->trip_t_end[si][di][tr] - t_cur) + (te - t_cur);
                            if (new_dr_t > max_dur) continue;
                        } else {
                            int ok_c = 1;
                            t_cur = te;
                            for (int t2 = tr + 1; t2 < ntrips; t2++) {
                                double te2 = 0.0, e2 = 0.0, f2 = 0.0;
                                if (!eval_single_trip_v4(base, dep, sol->trips[si][di][t2],
                                                         sol->trip_len[si][di][t2], t_cur, cap, &te2, &e2, &f2)
                                    || te2 > max_dur) {
                                    ok_c = 0; break;
                                }
                                t_cur = te2;
                            }
                            if (!ok_c) continue;
                            new_dr_t = t_cur;
                        }
                        double d1 = new_dr_t - old_dr_t;
                        if (d1 < best_d1) { best_d1 = d1; best_pos = pos; }
                    }
                    if (best_pos < 0 || best_d1 >= best_total) continue;

                    /* Temporarily apply replaced trip on (si, di, tr) to price re-insertion of ej_v */
                    int cand_tr[V4_MAX_TRIP_LEN];
                    for (int p = 0; p < best_pos; p++) cand_tr[p] = rem_arr[p];
                    cand_tr[best_pos] = tid;
                    for (int p = best_pos; p < rlen; p++) cand_tr[p + 1] = rem_arr[p];
                    memcpy(sol->trips[si][di][tr], cand_tr, sizeof(int) * (size_t)len);
                    eval_station_v4(ins, sol, si);

                    double best_d2 = 1e18;
                    int r_si = -1, r_di = -1, r_tr = -1, r_pos = -1;
                    DrPreSlot pre2[6];
                    int n_pre2 = dr_prescreen_top_k(ins, sol, ej_v, 6, 0, eng, pre2);
                    for (int m = 0; m < n_pre2; m++) {
                        if (pre2[m].si == si && pre2[m].di == di && pre2[m].tr == tr) continue;
                        double d2 = 0.0;
                        if (dr_eval_insert_slot(ins, sol, pre2[m].si, pre2[m].di, ej_v,
                                                pre2[m].tr, pre2[m].pos, &d2, NULL, NULL, NULL)) {
                            if (d2 < best_d2) {
                                best_d2 = d2;
                                r_si = pre2[m].si; r_di = pre2[m].di; r_tr = pre2[m].tr; r_pos = pre2[m].pos;
                            }
                        }
                    }
                    int jv = ins->node_to_tidx[ej_v];
                    for (int s2 = 0; s2 < S; s2++) {
                        int k2 = sol->station_types[s2];
                        if (!dr_covers_tidx(ins, s2, k2, jv)) continue;
                        int d20 = (k2 == 2) ? 0 : 1;
                        for (int d2i = d20; d2i <= 1; d2i++) {
                            double d2 = 0.0;
                            int nt2 = sol->n_trips[s2][d2i];
                            if (dr_eval_insert_slot(ins, sol, s2, d2i, ej_v, nt2, 0, &d2, NULL, NULL, NULL)) {
                                if (d2 < best_d2) {
                                    best_d2 = d2;
                                    r_si = s2; r_di = d2i; r_tr = nt2; r_pos = 0;
                                }
                            }
                        }
                    }

                    /* Restore original trip immediately */
                    memcpy(sol->trips[si][di][tr], orig_tr, sizeof(int) * (size_t)len);
                    eval_station_v4(ins, sol, si);

                    if (r_si >= 0 && best_d1 + best_d2 < best_total - 1e-6) {
                        best_total = best_d1 + best_d2;
                        mode_win = 2;
                        ej_si = si; ej_di = di; ej_tr = tr; ej_k = k; ej_pos = best_pos;
                        ej_r_si = r_si; ej_r_di = r_di; ej_r_tr = r_tr; ej_r_pos = r_pos;
                    }
                }

                /* (b) Balanced 2-Way Split of tr U {tid} (len <= 4 => m_set <= 5) */
                if (ntrips + 1 <= V4_MAX_TRIPS_PER_DRONE) {
                    int set_nodes[5];
                    for (int p = 0; p < len; p++) set_nodes[p] = orig_tr[p];
                    set_nodes[len] = tid;
                    int m_set = len + 1;
                    int half_lim = (1 << (m_set - 1));
                    for (int mask = 1; mask < half_lim; mask++) {
                        int grpA[4], grpB[4], la = 0, lb = 0;
                        for (int b = 0; b < m_set; b++) {
                            if (mask & (1 << b)) { if (la < 4) grpA[la++] = set_nodes[b]; else { la = 99; break; } }
                            else { if (lb < 4) grpB[lb++] = set_nodes[b]; else { lb = 99; break; } }
                        }
                        if (la == 0 || lb == 0 || la > 4 || lb > 4) continue;
                        double t_start = sol->trip_t_start[si][di][tr];
                        double te_a = 0.0, te_b = 0.0;
                        if (!dr_optimize_trip_order(base, dep, t_start, cap, grpA, la, &te_a)) continue;
                        if (te_a > max_dur) continue;
                        if (!dr_optimize_trip_order(base, dep, te_a, cap, grpB, lb, &te_b)) continue;
                        if (te_b > max_dur) continue;

                        double new_dr_t;
                        if (!base->wind.enabled) {
                            new_dr_t = old_dr_t - (sol->trip_t_end[si][di][tr] - t_start) + (te_b - t_start);
                            if (new_dr_t > max_dur) continue;
                        } else {
                            int ok_c = 1;
                            double t_cur = te_b;
                            for (int t2 = tr + 1; t2 < ntrips; t2++) {
                                double te2 = 0.0, e2 = 0.0, f2 = 0.0;
                                if (!eval_single_trip_v4(base, dep, sol->trips[si][di][t2],
                                                         sol->trip_len[si][di][t2], t_cur, cap, &te2, &e2, &f2)
                                    || te2 > max_dur) {
                                    ok_c = 0; break;
                                }
                                t_cur = te2;
                            }
                            if (!ok_c) continue;
                            new_dr_t = t_cur;
                        }
                        double d_sp = new_dr_t - old_dr_t;
                        if (d_sp < best_total - 1e-6) {
                            best_total = d_sp;
                            mode_win = 3;
                            sp_si = si; sp_di = di; sp_tr = tr;
                            sp_la = la; sp_lb = lb;
                            memcpy(sp_a, grpA, sizeof(int) * (size_t)la);
                            memcpy(sp_b, grpB, sizeof(int) * (size_t)lb);
                        }
                    }
                }
            }
        }

        if (mode_win < 0) return 0;
        if (mode_win == 0) {
            dr_apply_insert(sol, d_si, d_di, tid, d_tr, d_pos);
            sol->dirty_station[d_si] = 1;
            eval_station_v4(ins, sol, d_si);
        } else if (mode_win == 1) {
            dr_apply_insert(sol, n_si, n_di, tid, sol->n_trips[n_si][n_di], 0);
            sol->dirty_station[n_si] = 1;
            eval_station_v4(ins, sol, n_si);
        } else if (mode_win == 2) {
            int len = sol->trip_len[ej_si][ej_di][ej_tr];
            int ej_v = sol->trips[ej_si][ej_di][ej_tr][ej_k];
            int rem_arr[V4_MAX_TRIP_LEN], rlen = 0;
            for (int p = 0; p < len; p++) if (p != ej_k) rem_arr[rlen++] = sol->trips[ej_si][ej_di][ej_tr][p];
            for (int p = 0; p < ej_pos; p++) sol->trips[ej_si][ej_di][ej_tr][p] = rem_arr[p];
            sol->trips[ej_si][ej_di][ej_tr][ej_pos] = tid;
            for (int p = ej_pos; p < rlen; p++) sol->trips[ej_si][ej_di][ej_tr][p + 1] = rem_arr[p];
            sol->dirty_station[ej_si] = 1;
            eval_station_v4(ins, sol, ej_si);
            dr_apply_insert(sol, ej_r_si, ej_r_di, ej_v, ej_r_tr, ej_r_pos);
            sol->dirty_station[ej_r_si] = 1;
            eval_station_v4(ins, sol, ej_r_si);
        } else {
            int nt = sol->n_trips[sp_si][sp_di];
            for (int t = nt; t > sp_tr + 1; t--) {
                sol->trip_len[sp_si][sp_di][t] = sol->trip_len[sp_si][sp_di][t - 1];
                memcpy(sol->trips[sp_si][sp_di][t], sol->trips[sp_si][sp_di][t - 1],
                       sizeof(int) * (size_t)sol->trip_len[sp_si][sp_di][t]);
            }
            sol->n_trips[sp_si][sp_di] = nt + 1;
            sol->trip_len[sp_si][sp_di][sp_tr] = sp_la;
            memcpy(sol->trips[sp_si][sp_di][sp_tr], sp_a, sizeof(int) * (size_t)sp_la);
            sol->trip_len[sp_si][sp_di][sp_tr + 1] = sp_lb;
            memcpy(sol->trips[sp_si][sp_di][sp_tr + 1], sp_b, sizeof(int) * (size_t)sp_lb);
            sol->dirty_station[sp_si] = 1;
            eval_station_v4(ins, sol, sp_si);
        }
        sol->boundary_dirty = 1;
    }

    recompute_solution_totals_v4(ins, sol);
    return sol->feasible ? 1 : 0;
}

/* ---------- R7: SISR Blink-Stochastic Multi-Order Insertion ---------- */
static int repair_r7_sisr_blink_v4(ALNSEngineV4 *eng, ALNSSolutionV4 *sol,
                                   const int *rem_tids, int n_rem) {
    if (n_rem <= 0) return 1;
    const ALNSInstanceV4 *ins = &eng->ins;
    const EnvInstanceV4 *base = &ins->base;
    int S = base->n_stations;

    int order[V4_MAX_NODES];
    double key[V4_MAX_NODES];
    for (int i = 0; i < n_rem; i++) order[i] = rem_tids[i];

    int r_ord = alns_rng_int(eng, 11);
    if (r_ord < 4) {
        /* 4/11: Random order */
        for (int i = 0; i < n_rem - 1; i++) {
            int j = i + alns_rng_int(eng, n_rem - i);
            int tmp = order[i]; order[i] = order[j]; order[j] = tmp;
        }
    } else if (r_ord < 8) {
        /* 4/11: Far first */
        for (int i = 0; i < n_rem; i++) {
            key[i] = dr_min_open_rt(ins, sol, ins->node_to_tidx[order[i]]);
        }
        dr_sort_desc_idx(key, order, n_rem);
    } else if (r_ord < 10) {
        /* 2/11: Close first */
        for (int i = 0; i < n_rem; i++) {
            key[i] = dr_min_open_rt(ins, sol, ins->node_to_tidx[order[i]]);
        }
        dr_sort_asc_idx(key, order, n_rem);
    } else {
        /* 1/11: High-stem + service demand first */
        for (int i = 0; i < n_rem; i++) {
            int nid = order[i];
            key[i] = base->svc_time[nid] + base->svc_energy[nid]
                   + dr_min_open_rt(ins, sol, ins->node_to_tidx[nid]);
        }
        dr_sort_desc_idx(key, order, n_rem);
    }

    for (int i = 0; i < n_rem; i++) {
        int tid = order[i];
        int j = ins->node_to_tidx[tid];
        /* Blink (beta=0.02) applied BEFORE exact wind quadrature inside prescreen */
        DrPreSlot pre[10];
        int n_pre = dr_prescreen_top_k(ins, sol, tid, 8, 1, eng, pre);

        double best_dt = 1e18;
        int b_si = -1, b_di = -1, b_tr = -1, b_pos = -1;

        for (int k = 0; k < n_pre; k++) {
            double dt = 0.0;
            if (dr_eval_insert_slot(ins, sol, pre[k].si, pre[k].di, tid, pre[k].tr, pre[k].pos,
                                    &dt, NULL, NULL, NULL)) {
                if (dt < best_dt) {
                    best_dt = dt;
                    b_si = pre[k].si; b_di = pre[k].di; b_tr = pre[k].tr; b_pos = pre[k].pos;
                }
            }
        }
        /* NEVER blink on new-trip fallback to guarantee 100% feasibility */
        for (int si = 0; si < S; si++) {
            int kind = sol->station_types[si];
            if (!dr_covers_tidx(ins, si, kind, j)) continue;
            int d0 = (kind == 2) ? 0 : 1;
            for (int di = d0; di <= 1; di++) {
                double dt = 0.0;
                int nt = sol->n_trips[si][di];
                if (dr_eval_insert_slot(ins, sol, si, di, tid, nt, 0, &dt, NULL, NULL, NULL)) {
                    if (dt < best_dt) {
                        best_dt = dt;
                        b_si = si; b_di = di; b_tr = nt; b_pos = 0;
                    }
                }
            }
        }
        if (b_si < 0) return 0;
        dr_apply_insert(sol, b_si, b_di, tid, b_tr, b_pos);
        sol->dirty_station[b_si] = 1;
        sol->boundary_dirty = 1;
        eval_station_v4(ins, sol, b_si);
    }
    recompute_solution_totals_v4(ins, sol);
    return sol->feasible ? 1 : 0;
}

/* ---------- R8: Pure-C uint32_t Bitmask Micro-SP Elite Pool Recombination ---------- */
typedef struct {
    uint32_t mask;
    int si;
    int di;
    int len;
    int nodes[V4_MAX_TRIP_LEN];
    double cost;
    double dur;
    double cpn;
} DrSpCol;

typedef struct {
    const DrSpCol *cols;
    int n_cols;
    int bit_cols[32][340];
    int bit_cnt[32];
    double min_frac[32];
    uint32_t full_mask;
    double rem_dur[V4_MAX_STATIONS][2];
    int rem_slots[V4_MAX_STATIONS][2];
    double best_cost;
    int best_pick[32];
    int best_npick;
    int cur_pick[32];
    int bb_nodes;
    int aborted;
    double t0_ms;
} DrMicroSPCtx;

static void dr_micro_sp_dfs(DrMicroSPCtx *ctx, uint32_t covered, double cur_cost, int depth) {
    if (ctx->aborted) return;
    if (++ctx->bb_nodes > 2500) {
        ctx->aborted = 1;
        return;
    }
    if ((ctx->bb_nodes & 63) == 0 && (alns_now_ms() - ctx->t0_ms >= 1.6)) {
        ctx->aborted = 1;
        return;
    }

    uint32_t uncov = ctx->full_mask ^ covered;
    if (uncov == 0U) {
        if (cur_cost < ctx->best_cost - 1e-9) {
            ctx->best_cost = cur_cost;
            ctx->best_npick = depth;
            for (int i = 0; i < depth; i++) ctx->best_pick[i] = ctx->cur_pick[i];
        }
        return;
    }

    /* Admissible fractional lower bound */
    double lb = cur_cost;
    for (uint32_t m = uncov; m; m &= (m - 1U)) {
        int b = __builtin_ctz(m);
        lb += ctx->min_frac[b];
    }
    if (lb >= ctx->best_cost - 1e-9) return;

    /* Knuth MRV: pick uncovered bit with fewest currently-feasible disjoint columns */
    int mrv_b = -1;
    int mrv_cnt = 1000000;
    for (uint32_t m = uncov; m; m &= (m - 1U)) {
        int b = __builtin_ctz(m);
        int cnt = 0;
        int bc = ctx->bit_cnt[b];
        for (int i = 0; i < bc; i++) {
            const DrSpCol *c = &ctx->cols[ctx->bit_cols[b][i]];
            if ((c->mask & covered) != 0U) continue;
            if (c->dur > ctx->rem_dur[c->si][c->di]) continue;
            if (ctx->rem_slots[c->si][c->di] <= 0) continue;
            cnt++;
            if (cnt >= mrv_cnt) break;
        }
        if (cnt == 0) return; /* Dead end */
        if (cnt < mrv_cnt) {
            mrv_cnt = cnt;
            mrv_b = b;
            if (cnt == 1) break;
        }
    }
    if (mrv_b < 0) return;

    int bc = ctx->bit_cnt[mrv_b];
    for (int i = 0; i < bc; i++) {
        if (ctx->aborted) return;
        int ci = ctx->bit_cols[mrv_b][i];
        const DrSpCol *c = &ctx->cols[ci];
        if ((c->mask & covered) != 0U) continue;
        if (c->dur > ctx->rem_dur[c->si][c->di]) continue;
        if (ctx->rem_slots[c->si][c->di] <= 0) continue;
        if (cur_cost + c->cost >= ctx->best_cost - 1e-9) continue;

        ctx->rem_dur[c->si][c->di] -= c->dur;
        ctx->rem_slots[c->si][c->di]--;
        ctx->cur_pick[depth] = ci;
        dr_micro_sp_dfs(ctx, covered | c->mask, cur_cost + c->cost, depth + 1);
        ctx->rem_dur[c->si][c->di] += c->dur;
        ctx->rem_slots[c->si][c->di]++;
    }
}

static int repair_r8_micro_sp_v4(ALNSEngineV4 *eng, ALNSSolutionV4 *sol,
                                 const int *rem_tids, int n_rem) {
    if (n_rem <= 0) return 1;
    double t0 = alns_now_ms();
    const ALNSInstanceV4 *ins = &eng->ins;
    const EnvInstanceV4 *base = &ins->base;
    int S = base->n_stations;

    /* Snapshot solution in case Micro-SP needs clean R1 fallback */
    ALNSSolutionV4 backup_sol = *sol;

    /* 1. Build C_sub (|C_sub| <= 32) */
    int c_sub[32];
    int K = (n_rem <= 32) ? n_rem : 32;
    int8_t nid_to_bit[V4_MAX_NODES];
    memset(nid_to_bit, -1, sizeof(nid_to_bit));
    for (int i = 0; i < K; i++) {
        c_sub[i] = rem_tids[i];
        nid_to_bit[c_sub[i]] = (int8_t)i;
    }

    /* Optionally dissolve up to 3 short spatially-adjacent trips into C_sub if K < 26 */
    DrSpCol diss_cols[4];
    int n_diss = 0;
    if (K < 26 && K > 0) {
        int seed_nid = c_sub[0];
        for (int pass = 0; pass < 3 && K <= 28; pass++) {
            int best_s = -1, best_d = -1, best_t = -1;
            double best_dd = 1e18;
            for (int si = 0; si < S; si++) {
                int kind = sol->station_types[si];
                if (kind <= 0) continue;
                int d0 = (kind == 2) ? 0 : 1;
                for (int di = d0; di <= 1; di++) {
                    for (int t = 0; t < sol->n_trips[si][di]; t++) {
                        int len = sol->trip_len[si][di][t];
                        if (len <= 0 || K + len > 32) continue;
                        int clash = 0;
                        double dmin = 1e18;
                        for (int p = 0; p < len; p++) {
                            int nid = sol->trips[si][di][t][p];
                            if (nid_to_bit[nid] >= 0) { clash = 1; break; }
                            double dd = base->dist[seed_nid][nid];
                            if (dd < dmin) dmin = dd;
                        }
                        if (!clash && dmin < best_dd) {
                            best_dd = dmin;
                            best_s = si; best_d = di; best_t = t;
                        }
                    }
                }
            }
            if (best_s < 0) break;
            int len = sol->trip_len[best_s][best_d][best_t];
            uint32_t m = 0U;
            diss_cols[n_diss].si = best_s;
            diss_cols[n_diss].di = best_d;
            diss_cols[n_diss].len = len;
            for (int p = 0; p < len; p++) {
                int nid = sol->trips[best_s][best_d][best_t][p];
                diss_cols[n_diss].nodes[p] = nid;
                nid_to_bit[nid] = (int8_t)K;
                m |= (1U << K);
                c_sub[K++] = nid;
            }
            diss_cols[n_diss].mask = m;
            n_diss++;
            /* Remove dissolved trip immediately so dr_time reflects freed slack */
            remove_target_list_v4(ins, sol, diss_cols[n_diss - 1].nodes, len);
        }
    }

    /* 2. Collect pool candidate columns (HARD CAP <= 256 lowest ref_cost/len) */
    const ElitePoolV4 *pool = &eng->pool;
    int pool_ids[V4_POOL_CAP];
    double pool_cpn[V4_POOL_CAP];
    int n_pcan = 0;
    uint8_t seen_pool[V4_POOL_CAP];
    memset(seen_pool, 0, (size_t)pool->count);

    for (int b = 0; b < K; b++) {
        int j = ins->node_to_tidx[c_sub[b]];
        if (j < 0 || j >= V4_MAX_NODES) continue;
        int cnt = pool->by_target_cnt[j];
        for (int i = 0; i < cnt; i++) {
            int pid = pool->by_target[j][i];
            if (pid < 0 || pid >= pool->count || seen_pool[pid]) continue;
            seen_pool[pid] = 1;
            const PoolTripV4 *pt = &pool->entries[pid];
            if (!dr_drone_allowed(sol->station_types[pt->station], pt->drone_type)) continue;
            if (pt->len <= 0 || pt->len > V4_MAX_TRIP_LEN) continue;
            int all_in = 1;
            for (int p = 0; p < pt->len; p++) {
                if (nid_to_bit[pt->nodes[p]] < 0) { all_in = 0; break; }
            }
            if (!all_in) continue;
            pool_ids[n_pcan] = pid;
            pool_cpn[n_pcan] = pt->ref_cost / (double)pt->len;
            n_pcan++;
        }
    }
    if (n_pcan > 1) dr_sort_asc_idx(pool_cpn, pool_ids, n_pcan);
    if (n_pcan > 128) n_pcan = 128;

    /* 3. Re-evaluate every column against EXACT current wind physics (tol = 0.0) */
    DrSpCol cols[340];
    int n_cols = 0;

    /* Helper macro-like inline block for deduplicated column insertion */
    for (int i = 0; i < n_pcan && n_cols < 160; i++) {
        if ((i & 7) == 7 && (alns_now_ms() - t0 >= 0.8)) break;
        const PoolTripV4 *pt = &pool->entries[pool_ids[i]];
        int si = pt->station, di = pt->drone_type;
        int kind = sol->station_types[si];
        if (!dr_drone_allowed(kind, di)) continue;
        int dep = base->station_ids[si];
        double rad = (kind == 2) ? base->large_rad : base->small_rad;
        double cap = dr_bat_cap(base, kind, di);
        double max_dur = dr_max_dur(base, kind);

        uint32_t m = 0U;
        int cov_ok = 1;
        for (int p = 0; p < pt->len; p++) {
            int nid = pt->nodes[p];
            if (base->dist[dep][nid] > rad) { cov_ok = 0; break; }
            m |= (1U << nid_to_bit[nid]);
        }
        if (!cov_ok || m == 0U) continue;
        double t_start = sol->dr_time[si][di];
        double te = 0.0, eng_v = 0.0, fly = 0.0;
        if (!eval_single_trip_v4(base, dep, pt->nodes, pt->len, t_start, cap, &te, &eng_v, &fly)) continue;
        if (te > max_dur) continue;

        double dur = te - t_start;
        double cost = dur * base->time_cost;
        int dup = -1;
        for (int c = 0; c < n_cols; c++) {
            if (cols[c].mask == m && cols[c].si == si && cols[c].di == di) { dup = c; break; }
        }
        if (dup >= 0) {
            if (cost < cols[dup].cost - 1e-9) {
                cols[dup].cost = cost; cols[dup].dur = dur; cols[dup].cpn = cost / (double)pt->len;
                memcpy(cols[dup].nodes, pt->nodes, sizeof(int) * (size_t)pt->len);
            }
        } else {
            cols[n_cols].mask = m; cols[n_cols].si = si; cols[n_cols].di = di;
            cols[n_cols].len = pt->len;
            memcpy(cols[n_cols].nodes, pt->nodes, sizeof(int) * (size_t)pt->len);
            cols[n_cols].dur = dur; cols[n_cols].cost = cost; cols[n_cols].cpn = cost / (double)pt->len;
            n_cols++;
        }
    }

    /* Add dissolved original trips */
    for (int i = 0; i < n_diss && n_cols < 270; i++) {
        int si = diss_cols[i].si, di = diss_cols[i].di;
        int kind = sol->station_types[si];
        int dep = base->station_ids[si];
        double cap = dr_bat_cap(base, kind, di);
        double max_dur = dr_max_dur(base, kind);
        double t_start = sol->dr_time[si][di];
        double te = 0.0, eng_v = 0.0, fly = 0.0;
        if (!eval_single_trip_v4(base, dep, diss_cols[i].nodes, diss_cols[i].len,
                                 t_start, cap, &te, &eng_v, &fly)) continue;
        if (te > max_dur) continue;
        double dur = te - t_start;
        double cost = dur * base->time_cost;
        cols[n_cols] = diss_cols[i];
        cols[n_cols].dur = dur; cols[n_cols].cost = cost;
        cols[n_cols].cpn = cost / (double)diss_cols[i].len;
        n_cols++;
    }

    /* Add optimal 1-node singletons (top-2 feasible covering drones per target) */
    for (int b = 0; b < K && n_cols < 338; b++) {
        int nid = c_sub[b];
        int j = ins->node_to_tidx[nid];
        int b_si[2] = {-1, -1}, b_di[2] = {-1, -1};
        double b_dur[2] = {1e18, 1e18};
        for (int si = 0; si < S; si++) {
            int kind = sol->station_types[si];
            if (!dr_covers_tidx(ins, si, kind, j)) continue;
            int dep = base->station_ids[si];
            double max_dur = dr_max_dur(base, kind);
            int d0 = (kind == 2) ? 0 : 1;
            for (int di = d0; di <= 1; di++) {
                double cap = dr_bat_cap(base, kind, di);
                double t_start = sol->dr_time[si][di];
                double te = 0.0, eng_v = 0.0, fly = 0.0;
                if (!eval_single_trip_v4(base, dep, &nid, 1, t_start, cap, &te, &eng_v, &fly)) continue;
                if (te > max_dur) continue;
                double dur = te - t_start;
                if (dur < b_dur[0]) {
                    b_dur[1] = b_dur[0]; b_si[1] = b_si[0]; b_di[1] = b_di[0];
                    b_dur[0] = dur; b_si[0] = si; b_di[0] = di;
                } else if (dur < b_dur[1]) {
                    b_dur[1] = dur; b_si[1] = si; b_di[1] = di;
                }
            }
        }
        for (int r = 0; r < 2 && n_cols < 340; r++) {
            if (b_si[r] < 0) continue;
            uint32_t m = (1U << b);
            double cost = b_dur[r] * base->time_cost;
            int dup = 0;
            for (int c = 0; c < n_cols; c++) {
                if (cols[c].mask == m && cols[c].si == b_si[r] && cols[c].di == b_di[r]) {
                    dup = 1; break;
                }
            }
            if (dup) continue;
            cols[n_cols].mask = m;
            cols[n_cols].si = b_si[r];
            cols[n_cols].di = b_di[r];
            cols[n_cols].len = 1;
            cols[n_cols].nodes[0] = nid;
            cols[n_cols].dur = b_dur[r];
            cols[n_cols].cost = cost;
            cols[n_cols].cpn = cost;
            n_cols++;
        }
    }

    /* 4. Setup Knuth MRV Branch-and-Bound */
    DrMicroSPCtx ctx;
    ctx.cols = cols;
    ctx.n_cols = n_cols;
    ctx.full_mask = (K == 32) ? 0xFFFFFFFFU : ((1U << K) - 1U);
    ctx.best_cost = 1e18;
    ctx.best_npick = 0;
    ctx.bb_nodes = 0;
    ctx.aborted = 0;
    ctx.t0_ms = t0;

    for (int si = 0; si < S; si++) {
        int kind = sol->station_types[si];
        double md = (kind > 0) ? dr_max_dur(base, kind) : 0.0;
        for (int di = 0; di < 2; di++) {
            ctx.rem_dur[si][di] = (dr_drone_allowed(kind, di)) ? (md - sol->dr_time[si][di]) : 0.0;
            ctx.rem_slots[si][di] = (dr_drone_allowed(kind, di))
                                  ? (V4_MAX_TRIPS_PER_DRONE - sol->n_trips[si][di]) : 0;
        }
    }

    int can_cover_all = 1;
    for (int b = 0; b < K; b++) {
        ctx.bit_cnt[b] = 0;
        ctx.min_frac[b] = 1e18;
        double c_cpn[340];
        int c_id[340];
        int bc = 0;
        for (int c = 0; c < n_cols; c++) {
            if (cols[c].mask & (1U << b)) {
                c_cpn[bc] = cols[c].cpn;
                c_id[bc] = c;
                bc++;
                if (cols[c].cpn < ctx.min_frac[b]) ctx.min_frac[b] = cols[c].cpn;
            }
        }
        if (bc == 0) { can_cover_all = 0; break; }
        if (bc > 1) dr_sort_asc_idx(c_cpn, c_id, bc);
        ctx.bit_cnt[b] = bc;
        for (int i = 0; i < bc; i++) ctx.bit_cols[b][i] = c_id[i];
    }

    if (can_cover_all) {
        dr_micro_sp_dfs(&ctx, 0U, 0.0, 0);
    }

    /* 5. Commit winning partition and verify exact wind multi-trip feasibility */
    int sp_ok = 0;
    if (ctx.best_npick > 0) {
        uint8_t touched[V4_MAX_STATIONS];
        memset(touched, 0, sizeof(touched));
        sp_ok = 1;
        for (int i = 0; i < ctx.best_npick; i++) {
            const DrSpCol *c = &cols[ctx.best_pick[i]];
            int nt = sol->n_trips[c->si][c->di];
            if (nt >= V4_MAX_TRIPS_PER_DRONE) { sp_ok = 0; break; }
            sol->trip_len[c->si][c->di][nt] = c->len;
            memcpy(sol->trips[c->si][c->di][nt], c->nodes, sizeof(int) * (size_t)c->len);
            sol->n_trips[c->si][c->di] = nt + 1;
            touched[c->si] = 1;
        }
        if (sp_ok) {
            for (int si = 0; si < S; si++) {
                if (touched[si]) {
                    sol->dirty_station[si] = 1;
                    eval_station_v4(ins, sol, si);
                    int kind = sol->station_types[si];
                    if ((kind == 2 && (!sol->dr_feasible[si][0] || !sol->dr_feasible[si][1]))
                        || (kind == 1 && !sol->dr_feasible[si][1])) {
                        sp_ok = 0;
                    }
                }
            }
        }
    }

    if (!sp_ok) {
        /* Clean fallback: restore pre-R8 snapshot and repair all rem_tids via R1 */
        *sol = backup_sol;
        return repair_r1_greedy_v4(eng, sol, rem_tids, n_rem);
    }

    sol->boundary_dirty = 1;
    recompute_solution_totals_v4(ins, sol);

    /* Repair overflow (rem_tids[32..n_rem-1]) via R1 */
    if (n_rem > 32) {
        if (!repair_r1_greedy_v4(eng, sol, rem_tids + 32, n_rem - 32)) {
            *sol = backup_sol;
            return repair_r1_greedy_v4(eng, sol, rem_tids, n_rem);
        }
    }
    return sol->feasible ? 1 : 0;
}

/* ---------- Unified Repair Dispatcher ---------- */
static int apply_repair_v4(ALNSEngineV4 *eng, ALNSSolutionV4 *sol,
                           int repair_op, const int *rem_tids, int n_rem) {
    if (n_rem <= 0) {
        recompute_solution_totals_v4(&eng->ins, sol);
        return sol->feasible ? 1 : 0;
    }
    switch (repair_op) {
        case 0: return repair_r1_greedy_v4(eng, sol, rem_tids, n_rem);
        case 1: return repair_r2_regret_v4(eng, sol, rem_tids, n_rem);
        case 2: return repair_r3_aero_v4(eng, sol, rem_tids, n_rem);
        case 3: return repair_r4_phase_dp_v4(eng, sol, rem_tids, n_rem);
        case 4: return repair_r5_loadbal_v4(eng, sol, rem_tids, n_rem);
        case 5: return repair_r6_split_eject_v4(eng, sol, rem_tids, n_rem);
        case 6: return repair_r7_sisr_blink_v4(eng, sol, rem_tids, n_rem);
        case 7: return repair_r8_micro_sp_v4(eng, sol, rem_tids, n_rem);
        default: return repair_r1_greedy_v4(eng, sol, rem_tids, n_rem);
    }
}

/* =========================================================================
 * 5. Fast C Cross-Station Dirty Refinement (Mode 2 Intensify)
 * ========================================================================= */
static int dr_eval_remove_saving(const ALNSInstanceV4 *ins, const ALNSSolutionV4 *sol,
                                 int si, int di, int tr, int pos, double *save_out) {
    const EnvInstanceV4 *base = &ins->base;
    int kind = sol->station_types[si];
    int dep = base->station_ids[si];
    double cap = dr_bat_cap(base, kind, di);
    double max_dur = dr_max_dur(base, kind);
    int nt = sol->n_trips[si][di];
    int len = sol->trip_len[si][di][tr];
    if (len <= 0) return 0;

    int tmp[V4_MAX_TRIP_LEN];
    int nlen = 0;
    for (int p = 0; p < len; p++) if (p != pos) tmp[nlen++] = sol->trips[si][di][tr][p];

    double t_start = sol->trip_t_start[si][di][tr];
    double te = t_start, eng = 0.0, fly = 0.0;
    if (nlen > 0) {
        if (!eval_single_trip_v4(base, dep, tmp, nlen, t_start, cap, &te, &eng, &fly)) return 0;
    }
    double new_dr_t;
    if (!base->wind.enabled) {
        new_dr_t = sol->dr_time[si][di] - (sol->trip_t_end[si][di][tr] - t_start) + (te - t_start);
        if (new_dr_t > max_dur) return 0;
    } else {
        double t_cur = te;
        for (int t2 = tr + 1; t2 < nt; t2++) {
            int l2 = sol->trip_len[si][di][t2];
            if (l2 <= 0) continue;
            double te2 = 0.0, e2 = 0.0, f2 = 0.0;
            if (!eval_single_trip_v4(base, dep, sol->trips[si][di][t2], l2, t_cur, cap, &te2, &e2, &f2)) {
                return 0;
            }
            t_cur = te2;
            if (t_cur > max_dur) return 0;
        }
        new_dr_t = t_cur;
    }
    *save_out = sol->dr_time[si][di] - new_dr_t;
    return 1;
}

static void cross_station_dirty_refine_v4(ALNSEngineV4 *eng, ALNSSolutionV4 *sol, int max_passes) {
    const ALNSInstanceV4 *ins = &eng->ins;
    const EnvInstanceV4 *base = &ins->base;
    int S = base->n_stations;
    if (max_passes < 1) max_passes = 1;

    uint8_t dirty_snap[V4_MAX_STATIONS];
    uint8_t active[V4_MAX_STATIONS];
    memset(dirty_snap, 0, sizeof(dirty_snap));
    memset(active, 0, sizeof(active));

    /* 1. Intra-station polish on every dirty open station */
    for (int si = 0; si < S; si++) {
        if (sol->station_types[si] > 0 && sol->dirty_station[si]) {
            dirty_snap[si] = 1;
            active[si] = 1;
            polish_station_routes_v4(ins, sol, si, max_passes);
            eval_station_v4(ins, sol, si);
        }
    }

    /* Include overlap neighbors of dirty stations */
    for (int si = 0; si < S; si++) {
        if (!dirty_snap[si]) continue;
        for (int sj = 0; sj < S; sj++) {
            if (sol->station_types[sj] > 0 && ins->st_overlap_frac[si][sj] > 0.0) {
                active[sj] = 1;
            }
        }
    }

    /* 2. 1-Pass Cross-Station Stub Dissolution (restricted to active set) */
    for (int si = 0; si < S; si++) {
        if (!active[si] || sol->station_types[si] <= 0) continue;
        int d0 = (sol->station_types[si] == 2) ? 0 : 1;
        for (int di = d0; di <= 1; di++) {
            for (int t = sol->n_trips[si][di] - 1; t >= 0; t--) {
                if (sol->trip_len[si][di][t] != 1) continue;
                int tid = sol->trips[si][di][t][0];
                int j = ins->node_to_tidx[tid];
                double save = 0.0;
                if (!dr_eval_remove_saving(ins, sol, si, di, t, 0, &save)) continue;

                double best_dt = save - 1e-6;
                int b_s2 = -1, b_d2 = -1, b_t2 = -1, b_p2 = -1;
                for (int s2 = 0; s2 < S; s2++) {
                    if (s2 == si || !active[s2]) continue;
                    int k2 = sol->station_types[s2];
                    if (!dr_covers_tidx(ins, s2, k2, j)) continue;
                    int d20 = (k2 == 2) ? 0 : 1;
                    for (int d2 = d20; d2 <= 1; d2++) {
                        for (int t2 = 0; t2 < sol->n_trips[s2][d2]; t2++) {
                            int len2 = sol->trip_len[s2][d2][t2];
                            if (len2 >= V4_MAX_TRIP_LEN) continue;
                            for (int p2 = 0; p2 <= len2; p2++) {
                                double pr = 0.0;
                                if (!dr_fast_slot_proxy(ins, sol, s2, d2, tid, t2, p2, &pr)) continue;
                                if (pr > best_dt * 1.25 + 1.0) continue;
                                double dt = 0.0;
                                if (dr_eval_insert_slot(ins, sol, s2, d2, tid, t2, p2,
                                                        &dt, NULL, NULL, NULL) && dt < best_dt) {
                                    best_dt = dt;
                                    b_s2 = s2; b_d2 = d2; b_t2 = t2; b_p2 = p2;
                                }
                            }
                        }
                    }
                }
                if (b_s2 >= 0) {
                    sol->trip_len[si][di][t] = 0;
                    strip_empty_trips_v4(sol, si, di);
                    dr_apply_insert(sol, b_s2, b_d2, tid, b_t2, b_p2);
                    eval_station_v4(ins, sol, si);
                    eval_station_v4(ins, sol, b_s2);
                }
            }
        }
    }

    /* 3. 1-Pass Boundary 1-Relocate (restricted to active set) */
    for (int si = 0; si < S; si++) {
        if (!active[si] || sol->station_types[si] <= 0) continue;
        int d0 = (sol->station_types[si] == 2) ? 0 : 1;
        for (int di = d0; di <= 1; di++) {
            for (int t = sol->n_trips[si][di] - 1; t >= 0; t--) {
                for (int p = sol->trip_len[si][di][t] - 1; p >= 0; p--) {
                    int tid = sol->trips[si][di][t][p];
                    int j = ins->node_to_tidx[tid];
                    /* Quick check if covered by another active station */
                    int has_other = 0;
                    for (int s2 = 0; s2 < S; s2++) {
                        if (s2 != si && active[s2] && dr_covers_tidx(ins, s2, sol->station_types[s2], j)) {
                            has_other = 1; break;
                        }
                    }
                    if (!has_other) continue;

                    double save = 0.0;
                    if (!dr_eval_remove_saving(ins, sol, si, di, t, p, &save)) continue;

                    double best_dt = save - 1e-6;
                    int b_s2 = -1, b_d2 = -1, b_t2 = -1, b_p2 = -1;
                    for (int s2 = 0; s2 < S; s2++) {
                        if (s2 == si || !active[s2]) continue;
                        int k2 = sol->station_types[s2];
                        if (!dr_covers_tidx(ins, s2, k2, j)) continue;
                        int d20 = (k2 == 2) ? 0 : 1;
                        for (int d2 = d20; d2 <= 1; d2++) {
                            int nt2 = sol->n_trips[s2][d2];
                            for (int t2 = 0; t2 < nt2; t2++) {
                                int len2 = sol->trip_len[s2][d2][t2];
                                if (len2 >= V4_MAX_TRIP_LEN) continue;
                                for (int p2 = 0; p2 <= len2; p2++) {
                                    double pr = 0.0;
                                    if (!dr_fast_slot_proxy(ins, sol, s2, d2, tid, t2, p2, &pr)) continue;
                                    if (pr > best_dt * 1.25 + 1.0) continue;
                                    double dt = 0.0;
                                    if (dr_eval_insert_slot(ins, sol, s2, d2, tid, t2, p2,
                                                            &dt, NULL, NULL, NULL) && dt < best_dt) {
                                        best_dt = dt;
                                        b_s2 = s2; b_d2 = d2; b_t2 = t2; b_p2 = p2;
                                    }
                                }
                            }
                            double dt_new = 0.0;
                            if (dr_eval_insert_slot(ins, sol, s2, d2, tid, nt2, 0,
                                                    &dt_new, NULL, NULL, NULL) && dt_new < best_dt) {
                                best_dt = dt_new;
                                b_s2 = s2; b_d2 = d2; b_t2 = nt2; b_p2 = 0;
                            }
                        }
                    }
                    if (b_s2 >= 0) {
                        int len = sol->trip_len[si][di][t];
                        for (int q = p; q < len - 1; q++) {
                            sol->trips[si][di][t][q] = sol->trips[si][di][t][q + 1];
                        }
                        sol->trip_len[si][di][t] = len - 1;
                        strip_empty_trips_v4(sol, si, di);
                        dr_apply_insert(sol, b_s2, b_d2, tid, b_t2, b_p2);
                        eval_station_v4(ins, sol, si);
                        eval_station_v4(ins, sol, b_s2);
                        if (t >= sol->n_trips[si][di]) break;
                        if (p > sol->trip_len[si][di][t]) p = sol->trip_len[si][di][t];
                    }
                }
            }
        }
    }

    /* 4. 1-Pass Boundary (1,1) Swap between dirty stations & overlap neighbors */
    for (int sa = 0; sa < S; sa++) {
        if (sol->station_types[sa] <= 0) continue;
        for (int sb = sa + 1; sb < S; sb++) {
            if (sol->station_types[sb] <= 0) continue;
            if (!dirty_snap[sa] && !dirty_snap[sb]) continue;
            if (ins->st_overlap_frac[sa][sb] <= 0.0) continue;

            int list_a[16], list_b[16];
            double reg_a[16], reg_b[16];
            int na = 0, nb = 0;
            int ka = sol->station_types[sa], kb = sol->station_types[sb];
            int N = base->n_targets;

            for (int j = 0; j < N; j++) {
                if (sol->t_s[j] == sa && dr_covers_tidx(ins, sb, kb, j)) {
                    double r = ins->st_rt_mean[sa][j] - ins->st_rt_mean[sb][j];
                    if (na < 16) {
                        int idx = na++;
                        while (idx > 0 && r > reg_a[idx - 1]) {
                            reg_a[idx] = reg_a[idx - 1]; list_a[idx] = list_a[idx - 1]; idx--;
                        }
                        reg_a[idx] = r; list_a[idx] = j;
                    } else if (r > reg_a[15]) {
                        int idx = 15;
                        while (idx > 0 && r > reg_a[idx - 1]) {
                            reg_a[idx] = reg_a[idx - 1]; list_a[idx] = list_a[idx - 1]; idx--;
                        }
                        reg_a[idx] = r; list_a[idx] = j;
                    }
                } else if (sol->t_s[j] == sb && dr_covers_tidx(ins, sa, ka, j)) {
                    double r = ins->st_rt_mean[sb][j] - ins->st_rt_mean[sa][j];
                    if (nb < 16) {
                        int idx = nb++;
                        while (idx > 0 && r > reg_b[idx - 1]) {
                            reg_b[idx] = reg_b[idx - 1]; list_b[idx] = list_b[idx - 1]; idx--;
                        }
                        reg_b[idx] = r; list_b[idx] = j;
                    } else if (r > reg_b[15]) {
                        int idx = 15;
                        while (idx > 0 && r > reg_b[idx - 1]) {
                            reg_b[idx] = reg_b[idx - 1]; list_b[idx] = list_b[idx - 1]; idx--;
                        }
                        reg_b[idx] = r; list_b[idx] = j;
                    }
                }
            }

            int dep_a = base->station_ids[sa], dep_b = base->station_ids[sb];
            for (int ia = 0; ia < na; ia++) {
                int ja = list_a[ia];
                if (sol->t_s[ja] != sa) continue;
                int da = sol->t_d[ja], ta = sol->t_tr[ja], pa = sol->t_pos[ja];
                int nida = base->target_ids[ja];
                int lena = sol->trip_len[sa][da][ta];
                int pa_prev = (pa > 0) ? sol->trips[sa][da][ta][pa - 1] : dep_a;
                int pa_next = (pa + 1 < lena) ? sol->trips[sa][da][ta][pa + 1] : dep_a;

                for (int ib = 0; ib < nb; ib++) {
                    int jb = list_b[ib];
                    if (sol->t_s[jb] != sb) continue;
                    int db = sol->t_d[jb], tb = sol->t_tr[jb], pb = sol->t_pos[jb];
                    int nidb = base->target_ids[jb];
                    int lenb = sol->trip_len[sb][db][tb];
                    int pb_prev = (pb > 0) ? sol->trips[sb][db][tb][pb - 1] : dep_b;
                    int pb_next = (pb + 1 < lenb) ? sol->trips[sb][db][tb][pb + 1] : dep_b;

                    /* Fast calm/1-pt proxy screen */
                    double old_d = base->dist[pa_prev][nida] + base->dist[nida][pa_next]
                                 + base->dist[pb_prev][nidb] + base->dist[nidb][pb_next];
                    double new_d = base->dist[pa_prev][nidb] + base->dist[nidb][pa_next]
                                 + base->dist[pb_prev][nida] + base->dist[nida][pb_next];
                    if (!base->wind.enabled && new_d >= old_d - 1e-6) continue;
                    if (base->wind.enabled && new_d > old_d * 1.15) continue;

                    double old_sum = sol->dr_time[sa][da] + sol->dr_time[sb][db];
                    sol->trips[sa][da][ta][pa] = nidb;
                    sol->trips[sb][db][tb][pb] = nida;

                    double nt_a = 0.0, nt_b = 0.0;
                    int ok_a = dr_eval_drone_array(base, dep_a, ka, da, sol->n_trips[sa][da],
                                                   sol->trips[sa][da], sol->trip_len[sa][da], &nt_a);
                    int ok_b = ok_a && dr_eval_drone_array(base, dep_b, kb, db, sol->n_trips[sb][db],
                                                           sol->trips[sb][db], sol->trip_len[sb][db], &nt_b);
                    if (ok_b && nt_a + nt_b < old_sum - 1e-6) {
                        eval_station_v4(ins, sol, sa);
                        eval_station_v4(ins, sol, sb);
                        break; /* Move to next ja */
                    } else {
                        sol->trips[sa][da][ta][pa] = nida;
                        sol->trips[sb][db][tb][pb] = nidb;
                    }
                }
            }
        }
    }

    for (int si = 0; si < S; si++) sol->dirty_station[si] = 0;
    sol->boundary_dirty = 0;
    recompute_solution_totals_v4(ins, sol);
}

/* =========================================================================
 * 6. Exact Fidelity C Port of Author Baseline (Liu et al. EJOR 2026)
 *    Supports both Calm Air (Gate 2 Table 1 fidelity) & Wind (Author-Wind-C)
 * ========================================================================= */
static int author_pack_drone_v4(const EnvInstanceV4 *base, int dep, int kind, int di,
                                const int *group, int n_grp,
                                int out_tr[V4_MAX_TRIPS_PER_DRONE][V4_MAX_TRIP_LEN],
                                int out_ln[V4_MAX_TRIPS_PER_DRONE], int *out_nt) {
    *out_nt = 0;
    if (n_grp <= 0) return 1;
    if (!dr_drone_allowed(kind, di)) return 0;

    double cap = dr_bat_cap(base, kind, di);
    double max_dur = dr_max_dur(base, kind);
    int pending[V4_MAX_NODES];
    memcpy(pending, group, sizeof(int) * (size_t)n_grp);
    int n_pend = n_grp;
    double cum_t = 0.0;

    while (n_pend > 0) {
        if (*out_nt >= V4_MAX_TRIPS_PER_DRONE) return 0;
        int tr[V4_MAX_TRIP_LEN];
        int len = 0;
        int last = dep;
        while (len < V4_MAX_TRIP_LEN) {
            int best_idx = -1;
            double best_d = 1e18;
            for (int i = 0; i < n_pend; i++) {
                int nid = pending[i];
                tr[len] = nid;
                double te = 0.0, eng = 0.0, fly = 0.0;
                if (eval_single_trip_v4(base, dep, tr, len + 1, cum_t, cap, &te, &eng, &fly)
                    && te <= max_dur) {
                    double d = base->dist[last][nid];
                    if (d < best_d - 1e-12 || (fabs(d - best_d) <= 1e-12 && best_idx >= 0 && nid < pending[best_idx])) {
                        best_d = d;
                        best_idx = i;
                    }
                }
            }
            if (best_idx < 0) break;
            int chosen = pending[best_idx];
            tr[len++] = chosen;
            last = chosen;
            for (int i = best_idx; i < n_pend - 1; i++) pending[i] = pending[i + 1];
            n_pend--;
        }
        if (len == 0) return 0;
        double te = 0.0, eng = 0.0, fly = 0.0;
        if (!eval_single_trip_v4(base, dep, tr, len, cum_t, cap, &te, &eng, &fly) || te > max_dur) {
            return 0;
        }
        cum_t = te;
        memcpy(out_tr[*out_nt], tr, sizeof(int) * (size_t)len);
        out_ln[*out_nt] = len;
        (*out_nt)++;
    }
    return 1;
}

static int author_greedy_build_for_types_v4(const ALNSInstanceV4 *ins, const int *types,
                                            ALNSSolutionV4 *sol) {
    const EnvInstanceV4 *base = &ins->base;
    int S = base->n_stations, N = base->n_targets;
    if (!config_covers_all_v4(ins, types)) return 0;

    memset(sol, 0, sizeof(*sol));
    for (int j = 0; j < V4_MAX_NODES; j++) {
        sol->t_s[j] = -1; sol->t_d[j] = -1; sol->t_tr[j] = -1; sol->t_pos[j] = -1;
    }
    for (int si = 0; si < S; si++) sol->station_types[si] = types[si];

    /* Assign each target to nearest covering open station */
    int asgn[V4_MAX_STATIONS][V4_MAX_NODES];
    int asgn_cnt[V4_MAX_STATIONS];
    memset(asgn_cnt, 0, sizeof(asgn_cnt));

    for (int j = 0; j < N; j++) {
        int nid = base->target_ids[j];
        int best_s = -1;
        double best_d = 1e18;
        for (int si = 0; si < S; si++) {
            int k = types[si];
            if (!dr_covers_tidx(ins, si, k, j)) continue;
            double d = base->dist[base->station_ids[si]][nid];
            if (d < best_d - 1e-12) {
                best_d = d;
                best_s = si;
            }
        }
        if (best_s < 0) return 0;
        asgn[best_s][asgn_cnt[best_s]++] = nid;
    }

    for (int si = 0; si < S; si++) {
        int kind = types[si];
        int m = asgn_cnt[si];
        if (kind <= 0 || m <= 0) continue;
        int dep = base->station_ids[si];

        if (kind == 1) {
            if (!author_pack_drone_v4(base, dep, 1, 1, asgn[si], m,
                                       sol->trips[si][1], sol->trip_len[si][1], &sol->n_trips[si][1])) {
                return 0;
            }
            continue;
        }

        /* DABS: try Liu legacy alternating distance split first */
        int ord[V4_MAX_NODES];
        double dk[V4_MAX_NODES];
        for (int i = 0; i < m; i++) {
            ord[i] = asgn[si][i];
            dk[i] = base->dist[dep][ord[i]];
        }
        dr_sort_asc_idx(dk, ord, m);

        int g0[V4_MAX_NODES], g1[V4_MAX_NODES];
        int n0 = 0, n1 = 0;
        for (int i = 0; i < m; i++) {
            if ((i & 1) == 0) g0[n0++] = ord[i];
            else g1[n1++] = ord[i];
        }
        if (n1 == 0 && n0 > 0) { g1[n1++] = g0[0]; for (int i = 0; i < n0 - 1; i++) g0[i] = g0[i + 1]; n0--; }

        int ok_leg = author_pack_drone_v4(base, dep, 2, 0, g0, n0,
                                          sol->trips[si][0], sol->trip_len[si][0], &sol->n_trips[si][0])
                  && author_pack_drone_v4(base, dep, 2, 1, g1, n1,
                                          sol->trips[si][1], sol->trip_len[si][1], &sol->n_trips[si][1]);
        if (ok_leg) continue;

        /* Feasibility-aware LPT fallback (exact single-sortie battery eligibility) */
        for (int i = 0; i < m; i++) {
            ord[i] = asgn[si][i];
            dk[i] = 2.0 * base->dist[dep][ord[i]] / base->speed_m_per_min + base->svc_time[ord[i]];
        }
        dr_sort_desc_idx(dk, ord, m);
        n0 = 0; n1 = 0;
        double load0 = 0.0, load1 = 0.0;
        for (int i = 0; i < m; i++) {
            int nid = ord[i];
            double te_s = 0.0, e_s = 0.0, f_s = 0.0;
            int sd_el = eval_single_trip_v4(base, dep, &nid, 1, 0.0, base->small_bat, &te_s, &e_s, &f_s);
            double te_l = 0.0, e_l = 0.0, f_l = 0.0;
            int ld_el = eval_single_trip_v4(base, dep, &nid, 1, 0.0, base->large_bat, &te_l, &e_l, &f_l);
            if (!sd_el && !ld_el) return 0;
            int di = (sd_el && (!ld_el || load1 < load0)) ? 1 : 0;
            if (di == 0) { g0[n0++] = nid; load0 += dk[i]; }
            else { g1[n1++] = nid; load1 += dk[i]; }
        }
        sol->n_trips[si][0] = 0;
        sol->n_trips[si][1] = 0;
        if (!author_pack_drone_v4(base, dep, 2, 0, g0, n0,
                                  sol->trips[si][0], sol->trip_len[si][0], &sol->n_trips[si][0])
            || !author_pack_drone_v4(base, dep, 2, 1, g1, n1,
                                     sol->trips[si][1], sol->trip_len[si][1], &sol->n_trips[si][1])) {
            return 0;
        }
    }

    eval_full_solution_v4(ins, sol);
    return sol->feasible ? 1 : 0;
}

/* Liu's 5 Local Search Operators (swap1, swap2, swap3, swap4 with EXACT radius check, 2opt) */
static void author_local_step_v4(ALNSEngineV4 *eng, ALNSSolutionV4 *sol, int which) {
    const ALNSInstanceV4 *ins = &eng->ins;
    const EnvInstanceV4 *base = &ins->base;
    int S = base->n_stations;

    if (which == 4) {
        /* 2-opt across all trips (exact feasibility check) */
        for (int si = 0; si < S; si++) {
            int kind = sol->station_types[si];
            if (kind <= 0) continue;
            int dep = base->station_ids[si];
            int d0 = (kind == 2) ? 0 : 1;
            int mod = 0;
            for (int di = d0; di <= 1; di++) {
                double cap = dr_bat_cap(base, kind, di);
                for (int t = 0; t < sol->n_trips[si][di]; t++) {
                    int len = sol->trip_len[si][di][t];
                    if (len < 2) continue;
                    int imp = 1;
                    while (imp) {
                        imp = 0;
                        for (int a = 0; a < len - 1; a++) {
                            for (int b = a + 1; b < len; b++) {
                                if (!base->wind.enabled) {
                                    int bef = (a == 0) ? dep : sol->trips[si][di][t][a - 1];
                                    int aft = (b + 1 == len) ? dep : sol->trips[si][di][t][b + 1];
                                    double cur_d = base->dist[bef][sol->trips[si][di][t][a]]
                                                 + base->dist[sol->trips[si][di][t][b]][aft];
                                    double new_d = base->dist[bef][sol->trips[si][di][t][b]]
                                                 + base->dist[sol->trips[si][di][t][a]][aft];
                                    if (new_d < cur_d - 1e-9) {
                                        for (int k = 0; k <= (b - a) / 2; k++) {
                                            int tmp = sol->trips[si][di][t][a + k];
                                            sol->trips[si][di][t][a + k] = sol->trips[si][di][t][b - k];
                                            sol->trips[si][di][t][b - k] = tmp;
                                        }
                                        imp = 1; mod = 1;
                                    }
                                } else {
                                    int cand[V4_MAX_TRIP_LEN];
                                    memcpy(cand, sol->trips[si][di][t], sizeof(int) * (size_t)len);
                                    for (int k = 0; k <= (b - a) / 2; k++) {
                                        int tmp = cand[a + k];
                                        cand[a + k] = cand[b - k];
                                        cand[b - k] = tmp;
                                    }
                                    double te = 0.0, ev = 0.0, fv = 0.0;
                                    if (eval_single_trip_v4(base, dep, cand, len, sol->trip_t_start[si][di][t],
                                                            cap, &te, &ev, &fv)
                                        && te < sol->trip_t_end[si][di][t] - 1e-7) {
                                        /* Check downstream cascade */
                                        int bak[V4_MAX_TRIP_LEN];
                                        memcpy(bak, sol->trips[si][di][t], sizeof(int) * (size_t)len);
                                        memcpy(sol->trips[si][di][t], cand, sizeof(int) * (size_t)len);
                                        double nt_d = 0.0;
                                        if (dr_eval_drone_array(base, dep, kind, di, sol->n_trips[si][di],
                                                                sol->trips[si][di], sol->trip_len[si][di], &nt_d)
                                            && nt_d < sol->dr_time[si][di] - 1e-7) {
                                            eval_station_v4(ins, sol, si);
                                            imp = 1; mod = 1;
                                        } else {
                                            memcpy(sol->trips[si][di][t], bak, sizeof(int) * (size_t)len);
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
            if (mod) eval_station_v4(ins, sol, si);
        }
        recompute_solution_totals_v4(ins, sol);
        return;
    }

    int open_s[V4_MAX_STATIONS], n_open = 0;
    for (int si = 0; si < S; si++) if (sol->station_types[si] > 0) open_s[n_open++] = si;
    if (n_open == 0) return;

    if (which == 0) {
        /* swap1: intra-trip 2-node swap */
        int si = open_s[alns_rng_int(eng, n_open)];
        int kind = sol->station_types[si];
        int drs[2], nd = 0;
        for (int di = (kind == 2 ? 0 : 1); di <= 1; di++) if (sol->n_trips[si][di] > 0) drs[nd++] = di;
        if (nd == 0) return;
        int di = drs[alns_rng_int(eng, nd)];
        int trs[V4_MAX_TRIPS_PER_DRONE], nt2 = 0;
        for (int t = 0; t < sol->n_trips[si][di]; t++) if (sol->trip_len[si][di][t] > 1) trs[nt2++] = t;
        if (nt2 == 0) return;
        int ti = trs[alns_rng_int(eng, nt2)];
        int len = sol->trip_len[si][di][ti];
        int a = alns_rng_int(eng, len);
        int b = alns_rng_int(eng, len - 1);
        if (b >= a) b++;

        double old_t = sol->dr_time[si][di];
        int tmp = sol->trips[si][di][ti][a];
        sol->trips[si][di][ti][a] = sol->trips[si][di][ti][b];
        sol->trips[si][di][ti][b] = tmp;
        double new_t = 0.0;
        if (dr_eval_drone_array(base, base->station_ids[si], kind, di, sol->n_trips[si][di],
                                sol->trips[si][di], sol->trip_len[si][di], &new_t)
            && new_t < old_t - 1e-7) {
            eval_station_v4(ins, sol, si);
            recompute_solution_totals_v4(ins, sol);
        } else {
            sol->trips[si][di][ti][b] = sol->trips[si][di][ti][a];
            sol->trips[si][di][ti][a] = tmp;
        }
    } else if (which == 1) {
        /* swap2: inter-trip same-drone swap */
        int si = open_s[alns_rng_int(eng, n_open)];
        int kind = sol->station_types[si];
        int di = (kind == 2) ? alns_rng_int(eng, 2) : 1;
        int nt = sol->n_trips[si][di];
        if (nt < 2) return;
        int ta = alns_rng_int(eng, nt);
        int tb = alns_rng_int(eng, nt - 1);
        if (tb >= ta) tb++;
        int la = sol->trip_len[si][di][ta], lb = sol->trip_len[si][di][tb];
        if (la <= 0 || lb <= 0) return;
        int pa = alns_rng_int(eng, la), pb = alns_rng_int(eng, lb);

        double old_t = sol->dr_time[si][di];
        int tmp = sol->trips[si][di][ta][pa];
        sol->trips[si][di][ta][pa] = sol->trips[si][di][tb][pb];
        sol->trips[si][di][tb][pb] = tmp;
        double new_t = 0.0;
        if (dr_eval_drone_array(base, base->station_ids[si], kind, di, nt,
                                sol->trips[si][di], sol->trip_len[si][di], &new_t)
            && new_t < old_t - 1e-7) {
            eval_station_v4(ins, sol, si);
            recompute_solution_totals_v4(ins, sol);
        } else {
            sol->trips[si][di][tb][pb] = sol->trips[si][di][ta][pa];
            sol->trips[si][di][ta][pa] = tmp;
        }
    } else if (which == 2) {
        /* swap3: inter-drone same-DABS swap */
        int dabs[V4_MAX_STATIONS], nd = 0;
        for (int si = 0; si < S; si++) {
            if (sol->station_types[si] == 2 && sol->n_trips[si][0] > 0 && sol->n_trips[si][1] > 0) {
                dabs[nd++] = si;
            }
        }
        if (nd == 0) return;
        int si = dabs[alns_rng_int(eng, nd)];
        int ta = alns_rng_int(eng, sol->n_trips[si][0]);
        int tb = alns_rng_int(eng, sol->n_trips[si][1]);
        int la = sol->trip_len[si][0][ta], lb = sol->trip_len[si][1][tb];
        if (la <= 0 || lb <= 0) return;
        int pa = alns_rng_int(eng, la), pb = alns_rng_int(eng, lb);

        double old_sum = sol->dr_time[si][0] + sol->dr_time[si][1];
        int tmp = sol->trips[si][0][ta][pa];
        sol->trips[si][0][ta][pa] = sol->trips[si][1][tb][pb];
        sol->trips[si][1][tb][pb] = tmp;
        double nt0 = 0.0, nt1 = 0.0;
        int dep = base->station_ids[si];
        if (dr_eval_drone_array(base, dep, 2, 0, sol->n_trips[si][0], sol->trips[si][0], sol->trip_len[si][0], &nt0)
            && dr_eval_drone_array(base, dep, 2, 1, sol->n_trips[si][1], sol->trips[si][1], sol->trip_len[si][1], &nt1)
            && nt0 + nt1 < old_sum - 1e-7) {
            eval_station_v4(ins, sol, si);
            recompute_solution_totals_v4(ins, sol);
        } else {
            sol->trips[si][1][tb][pb] = sol->trips[si][0][ta][pa];
            sol->trips[si][0][ta][pa] = tmp;
        }
    } else {
        /* swap4: inter-station swap WITH EXACT RADIUS COVERAGE CHECK */
        if (n_open < 2) return;
        int ia = alns_rng_int(eng, n_open);
        int ib = alns_rng_int(eng, n_open - 1);
        if (ib >= ia) ib++;
        int sa = open_s[ia], sb = open_s[ib];
        int ka = sol->station_types[sa], kb = sol->station_types[sb];
        int da = (ka == 2) ? alns_rng_int(eng, 2) : 1;
        int db = (kb == 2) ? alns_rng_int(eng, 2) : 1;
        if (sol->n_trips[sa][da] == 0 || sol->n_trips[sb][db] == 0) return;
        int ta = alns_rng_int(eng, sol->n_trips[sa][da]);
        int tb = alns_rng_int(eng, sol->n_trips[sb][db]);
        int la = sol->trip_len[sa][da][ta], lb = sol->trip_len[sb][db][tb];
        if (la <= 0 || lb <= 0) return;
        int pa = alns_rng_int(eng, la), pb = alns_rng_int(eng, lb);
        int nida = sol->trips[sa][da][ta][pa];
        int nidb = sol->trips[sb][db][tb][pb];

        /* Exact coverage radius check (fixes Liu's missing swap4 radius guard) */
        if (!dr_covers_nid(ins, sb, kb, nida) || !dr_covers_nid(ins, sa, ka, nidb)) return;

        double old_sum = sol->dr_time[sa][da] + sol->dr_time[sb][db];
        sol->trips[sa][da][ta][pa] = nidb;
        sol->trips[sb][db][tb][pb] = nida;
        double nta = 0.0, ntb = 0.0;
        if (dr_eval_drone_array(base, base->station_ids[sa], ka, da, sol->n_trips[sa][da],
                                sol->trips[sa][da], sol->trip_len[sa][da], &nta)
            && dr_eval_drone_array(base, base->station_ids[sb], kb, db, sol->n_trips[sb][db],
                                   sol->trips[sb][db], sol->trip_len[sb][db], &ntb)
            && nta + ntb < old_sum - 1e-7) {
            eval_station_v4(ins, sol, sa);
            eval_station_v4(ins, sol, sb);
            recompute_solution_totals_v4(ins, sol);
        } else {
            sol->trips[sa][da][ta][pa] = nida;
            sol->trips[sb][db][tb][pb] = nidb;
        }
    }
}

/* Liu's 4 Destroy Operators (faithful to r6_kernel.c) */
static int author_destroy_v4(ALNSEngineV4 *eng, ALNSSolutionV4 *sol, int op, int *out_rem) {
    const ALNSInstanceV4 *ins = &eng->ins;
    const EnvInstanceV4 *base = &ins->base;
    int S = base->n_stations;

    int e_si[V4_MAX_NODES], e_di[V4_MAX_NODES], e_ti[V4_MAX_NODES], e_pi[V4_MAX_NODES], e_nid[V4_MAX_NODES];
    int dr_tot[V4_MAX_STATIONS][2];
    int nent = 0;

    for (int si = 0; si < S; si++) {
        int kind = sol->station_types[si];
        dr_tot[si][0] = 0; dr_tot[si][1] = 0;
        if (kind <= 0) continue;
        for (int di = (kind == 2 ? 0 : 1); di <= 1; di++) {
            int tot = 0;
            for (int t = 0; t < sol->n_trips[si][di]; t++) tot += sol->trip_len[si][di][t];
            dr_tot[si][di] = tot;
            if (tot <= 1) continue;
            for (int t = 0; t < sol->n_trips[si][di]; t++) {
                for (int p = 0; p < sol->trip_len[si][di][t]; p++) {
                    if (nent < V4_MAX_NODES) {
                        e_si[nent] = si; e_di[nent] = di; e_ti[nent] = t; e_pi[nent] = p;
                        e_nid[nent] = sol->trips[si][di][t][p];
                        nent++;
                    }
                }
            }
        }
    }
    if (nent == 0) return 0;

    int n_rem = 0;
    if (op == 2) {
        /* Random 1-node removal */
        int i = alns_rng_int(eng, nent);
        out_rem[n_rem++] = e_nid[i];
    } else if (op == 0) {
        /* Worst 1-node marginal time removal */
        double best_gain = -1e18;
        int chosen = -1;
        for (int i = 0; i < nent; i++) {
            int si = e_si[i], di = e_di[i], ti = e_ti[i], pi = e_pi[i];
            if (sol->trip_len[si][di][ti] <= 1) continue;
            double save = 0.0;
            if (dr_eval_remove_saving(ins, sol, si, di, ti, pi, &save)) {
                double g = save * base->time_cost;
                if (g > best_gain) { best_gain = g; chosen = i; }
            }
        }
        if (chosen >= 0) out_rem[n_rem++] = e_nid[chosen];
    } else if (op == 1) {
        /* Per-trip worst detour stochastic 0.7 removal */
        for (int si = 0; si < S; si++) {
            int kind = sol->station_types[si];
            if (kind <= 0) continue;
            int dep = base->station_ids[si];
            for (int di = (kind == 2 ? 0 : 1); di <= 1; di++) {
                int remaining = dr_tot[si][di];
                for (int t = 0; t < sol->n_trips[si][di]; t++) {
                    int len = sol->trip_len[si][di][t];
                    double sav[V4_MAX_TRIP_LEN];
                    int pos_idx[V4_MAX_TRIP_LEN];
                    int m = 0;
                    for (int p = 0; p < len; p++) {
                        if (remaining <= 1) continue;
                        int nid = sol->trips[si][di][t][p];
                        int a = (p == 0) ? dep : sol->trips[si][di][t][p - 1];
                        int b = (p + 1 == len) ? dep : sol->trips[si][di][t][p + 1];
                        double sv = base->dist[a][nid] + base->dist[nid][b] - base->dist[a][b];
                        if (sv > 0.0) { sav[m] = sv; pos_idx[m] = p; m++; }
                    }
                    if (m > 1) dr_sort_desc_idx(sav, pos_idx, m);
                    for (int k = 0; k < m; k++) {
                        if (alns_rng_dbl(eng) <= 0.7 && remaining > 1) {
                            out_rem[n_rem++] = sol->trips[si][di][t][pos_idx[k]];
                            remaining--;
                            break;
                        }
                    }
                }
            }
        }
    } else {
        /* op == 3: Relatedness-1 removal */
        double c_sc[V4_MAX_NODES], c_w[V4_MAX_NODES];
        int c_id[V4_MAX_NODES], nc = 0;
        for (int i = 0; i < nent; i++) {
            int si = e_si[i], di = e_di[i], ti = e_ti[i], nid = e_nid[i];
            int len = sol->trip_len[si][di][ti];
            if (len < 2) continue;
            double sc = 0.0;
            for (int p = 0; p < len; p++) {
                int other = sol->trips[si][di][ti][p];
                if (other == nid) continue;
                double dd = base->dist[nid][other];
                if (dd < 1e-6) dd = 1e-6;
                sc += 0.8 / dd;
            }
            if (sc > 0.0) { c_sc[nc] = sc; c_id[nc] = i; nc++; }
        }
        if (nc > 0) {
            double lo = c_sc[0], hi = c_sc[0], wsum = 0.0;
            for (int i = 1; i < nc; i++) {
                if (c_sc[i] < lo) lo = c_sc[i];
                if (c_sc[i] > hi) hi = c_sc[i];
            }
            for (int i = 0; i < nc; i++) {
                c_w[i] = ((fabs(hi - lo) < 1e-9) ? 1.0 : (c_sc[i] - lo) / (hi - lo)) + 1e-6;
                wsum += c_w[i];
            }
            double r = alns_rng_dbl(eng) * wsum, acc = 0.0;
            int pick = nc - 1;
            for (int i = 0; i < nc; i++) {
                acc += c_w[i];
                if (r <= acc) { pick = i; break; }
            }
            out_rem[n_rem++] = e_nid[c_id[pick]];
        }
    }

    if (n_rem > 0) {
        remove_target_list_v4(ins, sol, out_rem, n_rem);
    }
    return n_rem;
}

/* Liu's 4 Repair Operators (exact wind & calm evaluation) */
static int author_repair_v4(const ALNSInstanceV4 *ins, ALNSSolutionV4 *sol,
                            int op, const int *rem, int n_rem) {
    const EnvInstanceV4 *base = &ins->base;
    int S = base->n_stations;

    for (int idx = 0; idx < n_rem; idx++) {
        int nid = rem[idx];
        int j = ins->node_to_tidx[nid];
        int b_si = -1, b_di = -1, b_tr = -1, b_pos = -1;

        if (op == 3) {
            /* Prefer empty covering drone first */
            for (int si = 0; si < S && b_si < 0; si++) {
                int kind = sol->station_types[si];
                if (!dr_covers_tidx(ins, si, kind, j)) continue;
                for (int di = (kind == 2 ? 0 : 1); di <= 1; di++) {
                    if (sol->n_trips[si][di] > 0) continue;
                    double dt = 0.0;
                    if (dr_eval_insert_slot(ins, sol, si, di, nid, 0, 0, &dt, NULL, NULL, NULL)) {
                        b_si = si; b_di = di; b_tr = 0; b_pos = 0; break;
                    }
                }
            }
            if (b_si >= 0) {
                dr_apply_insert(sol, b_si, b_di, nid, b_tr, b_pos);
                eval_station_v4(ins, sol, b_si);
                continue;
            }
        }

        if (op != 2) {
            int req_routes = (op == 0 || op == 1);
            double min_delta = 1e18;
            int np_si = -1, np_di = -1;
            for (int si = 0; si < S; si++) {
                int kind = sol->station_types[si];
                if (!dr_covers_tidx(ins, si, kind, j)) continue;
                int dep = base->station_ids[si];
                int d0 = (kind == 2) ? 0 : 1;
                for (int di = d0; di <= 1; di++) {
                    int nt = sol->n_trips[si][di];
                    if (req_routes && nt == 0) continue;
                    int chosen = 0;
                    for (int t = 0; t < nt; t++) {
                        int len = sol->trip_len[si][di][t];
                        for (int p = 0; p <= len; p++) {
                            int a = (p == 0) ? dep : sol->trips[si][di][t][p - 1];
                            int b = (p == len) ? dep : sol->trips[si][di][t][p];
                            double d_est = base->dist[a][nid] + base->dist[nid][b] - base->dist[a][b];
                            if (!base->wind.enabled && d_est >= min_delta) continue;
                            double dt = 0.0;
                            if (dr_eval_insert_slot(ins, sol, si, di, nid, t, p, &dt, NULL, NULL, NULL)) {
                                double metric = base->wind.enabled ? (dt * base->speed_m_per_min) : d_est;
                                if (metric < min_delta) {
                                    min_delta = metric;
                                    b_si = si; b_di = di; b_tr = t; b_pos = p;
                                    chosen = 1;
                                }
                            }
                        }
                    }
                    if (!chosen && op == 0) {
                        double dt_new = 0.0;
                        if (dr_eval_insert_slot(ins, sol, si, di, nid, nt, 0, &dt_new, NULL, NULL, NULL)) {
                            double metric = base->wind.enabled ? (dt_new * base->speed_m_per_min) : base->dist[dep][nid];
                            if (metric < min_delta) {
                                min_delta = metric;
                                np_si = si; np_di = di;
                            }
                        }
                    }
                }
            }
            if (b_si >= 0) {
                dr_apply_insert(sol, b_si, b_di, nid, b_tr, b_pos);
                eval_station_v4(ins, sol, b_si);
                continue;
            }
            if (np_si >= 0) {
                dr_apply_insert(sol, np_si, np_di, nid, sol->n_trips[np_si][np_di], 0);
                eval_station_v4(ins, sol, np_si);
                continue;
            }
            /* Fallback: cheapest new 1-node trip across any covering open drone */
            double min_cost = 1e18;
            for (int si = 0; si < S; si++) {
                int kind = sol->station_types[si];
                if (!dr_covers_tidx(ins, si, kind, j)) continue;
                for (int di = (kind == 2 ? 0 : 1); di <= 1; di++) {
                    double dt = 0.0;
                    int nt = sol->n_trips[si][di];
                    if (dr_eval_insert_slot(ins, sol, si, di, nid, nt, 0, &dt, NULL, NULL, NULL)) {
                        double c = dt * base->time_cost;
                        if (c < min_cost) {
                            min_cost = c;
                            b_si = si; b_di = di; b_tr = nt; b_pos = 0;
                        }
                    }
                }
            }
            if (b_si < 0) return 0;
            dr_apply_insert(sol, b_si, b_di, nid, b_tr, b_pos);
            eval_station_v4(ins, sol, b_si);
            continue;
        }

        /* op == 2: Time-slack + cost weighted insertion */
        double best_sc = -1e18;
        for (int si = 0; si < S; si++) {
            int kind = sol->station_types[si];
            if (!dr_covers_tidx(ins, si, kind, j)) continue;
            double lim = dr_max_dur(base, kind);
            for (int di = (kind == 2 ? 0 : 1); di <= 1; di++) {
                int nt = sol->n_trips[si][di];
                double cur_t = sol->dr_time[si][di];
                for (int t = 0; t < nt; t++) {
                    int len = sol->trip_len[si][di][t];
                    for (int p = 0; p <= len; p++) {
                        double dt = 0.0;
                        if (dr_eval_insert_slot(ins, sol, si, di, nid, t, p, &dt, NULL, NULL, NULL)) {
                            double after = cur_t + dt;
                            double sc = 0.6 * (lim - after) / lim + 0.4 / (1.0 + fabs(dt * base->time_cost));
                            if (sc > best_sc) {
                                best_sc = sc;
                                b_si = si; b_di = di; b_tr = t; b_pos = p;
                            }
                        }
                    }
                }
                double dt_n = 0.0;
                if (dr_eval_insert_slot(ins, sol, si, di, nid, nt, 0, &dt_n, NULL, NULL, NULL)) {
                    double after = cur_t + dt_n;
                    double sc = (lim - after) / lim;
                    if (sc > best_sc) {
                        best_sc = sc;
                        b_si = si; b_di = di; b_tr = nt; b_pos = 0;
                    }
                }
            }
        }
        if (b_si < 0) return 0;
        dr_apply_insert(sol, b_si, b_di, nid, b_tr, b_pos);
        eval_station_v4(ins, sol, b_si);
    }

    recompute_solution_totals_v4(ins, sol);
    return sol->feasible ? 1 : 0;
}

static int dr_roulette4(ALNSEngineV4 *eng, const double w[4]) {
    double s = w[0] + w[1] + w[2] + w[3];
    double r = alns_rng_dbl(eng) * s;
    double acc = 0.0;
    for (int i = 0; i < 4; i++) {
        acc += w[i];
        if (r <= acc) return i;
    }
    return 3;
}

static void author_update_anytime_v4(ALNSEngineV4 *eng, double init_el_ms, double t_start_ms,
                                     double budget_ms, int *next_chk, double *prev_t_ms) {
    double now_el = init_el_ms + (alns_now_ms() - t_start_ms);
    if (now_el < *prev_t_ms) now_el = *prev_t_ms;
    eng->best_time_integral += eng->best.total_cost * (now_el - *prev_t_ms);
    *prev_t_ms = now_el;
    if (budget_ms > 0.0) {
        while (*next_chk < 10 && now_el >= budget_ms * 0.1 * (double)(*next_chk + 1)) {
            eng->summary.anytime_best[*next_chk] = eng->best.total_cost;
            (*next_chk)++;
        }
    }
}

static void run_author_tsalns_c_v4(ALNSEngineV4 *eng, const ALNSSolverParamsV4 *params,
                                   double budget_ms, int max_steps) {
    const ALNSInstanceV4 *ins = &eng->ins;
    int S = ins->base.n_stations;
    int outer_iters = (params && params->author_outer_iters > 0)
                    ? params->author_outer_iters
                    : ((budget_ms > 0.0) ? 1000000 : 500);
    int local_iters = (params && params->author_local_iters > 0) ? params->author_local_iters : 500;
    int alns_iters  = (params && params->author_alns_iters  > 0) ? params->author_alns_iters  : 270;

    double init_el = eng->elapsed_ms;
    double t_start = alns_now_ms();
    double prev_t = init_el;
    int next_chk = 0;
    if (budget_ms > 0.0) {
        while (next_chk < 10 && init_el >= budget_ms * 0.1 * (double)(next_chk + 1)) {
            eng->summary.anytime_best[next_chk++] = eng->best.total_cost;
        }
    }

    double temp_outer = 1000.0;
    const double cooling = 0.95;
    const double final_temp = 0.001;
    const double w_lo = 0.1, w_hi = 0.5;
    int steps = 0;

    ALNSSolutionV4 cand, inner_cur, inner_best, inner_prop;
    int rem_buf[V4_MAX_NODES];

    for (int outer = 0; outer < outer_iters; outer++) {
        if (budget_ms > 0.0 && (init_el + (alns_now_ms() - t_start)) >= budget_ms) break;
        if (max_steps > 0 && steps >= max_steps) break;

        /* 1. Liu's 4 Location Operators (outer == 0 evaluates starting config directly) */
        int types[V4_MAX_STATIONS];
        for (int si = 0; si < S; si++) types[si] = eng->cur.station_types[si];
        if (outer > 0) {
            int which = alns_rng_int(eng, 4);
            if (which == 0) {
                if (S >= 2) {
                    int a = alns_rng_int(eng, S);
                    int b = alns_rng_int(eng, S - 1);
                    if (b >= a) b++;
                    int tmp = types[a]; types[a] = types[b]; types[b] = tmp;
                }
            } else {
                int ch[V4_MAX_STATIONS], nc = 0;
                for (int si = 0; si < S; si++) {
                    if ((which == 1 && types[si] < 2) || (which >= 2 && types[si] > 0)) {
                        ch[nc++] = si;
                    }
                }
                if (nc > 0) {
                    int idx = ch[alns_rng_int(eng, nc)];
                    if (which == 1) types[idx]++;
                    else if (which == 2) types[idx]--;
                    else types[idx] = 0;
                }
            }
        }

        if (!author_greedy_build_for_types_v4(ins, types, &cand)) {
            steps++;
            author_update_anytime_v4(eng, init_el, t_start, budget_ms, &next_chk, &prev_t);
            continue;
        }

        /* 2. Liu's 5 Local Search Operators */
        for (int j = 0; j < local_iters; j++) {
            if (budget_ms > 0.0 && (j & 15) == 0 && (init_el + (alns_now_ms() - t_start)) >= budget_ms) break;
            int lop = alns_rng_int(eng, 5);
            author_local_step_v4(eng, &cand, lop);
        }

        /* 3. Liu's Inner ALNS (4 destroy + 4 repair + roulette wheel + SA) */
        inner_cur = cand;
        inner_best = cand;
        double temp_in = 1000.0;
        double weights[2][4] = {{1.0, 1.0, 1.0, 1.0}, {1.0, 1.0, 1.0, 1.0}};
        double scores[2][4]  = {{0.0, 0.0, 0.0, 0.0}, {0.0, 0.0, 0.0, 0.0}};
        int counts[2][4]     = {{0, 0, 0, 0}, {0, 0, 0, 0}};

        for (int k = 0; k < alns_iters; k++) {
            if (temp_in <= final_temp) break;
            if (budget_ms > 0.0 && (k & 7) == 0 && (init_el + (alns_now_ms() - t_start)) >= budget_ms) break;

            int dop = dr_roulette4(eng, weights[0]);
            int rop = dr_roulette4(eng, weights[1]);
            inner_prop = inner_cur;
            int n_rem = author_destroy_v4(eng, &inner_prop, dop, rem_buf);
            int rep_ok = (n_rem > 0) ? author_repair_v4(ins, &inner_prop, rop, rem_buf, n_rem) : inner_prop.feasible;
            if (!rep_ok || !inner_prop.feasible) {
                inner_prop = inner_cur;
            }

            double val = inner_prop.total_cost;
            double imp = inner_best.total_cost - val;
            int acc = inner_prop.feasible &&
                      (val < inner_cur.total_cost ||
                       (temp_in > 1e-12 && alns_rng_dbl(eng) < exp((inner_cur.total_cost - val) / temp_in)));
            if (acc) {
                inner_cur = inner_prop;
                if (val < inner_best.total_cost) {
                    inner_best = inner_prop;
                    if (val < eng->best.total_cost) {
                        eng->best = inner_prop;
                    }
                }
            }

            double rew = acc ? (1.0 + (imp > 0.0 ? 2.0 * imp / (imp + 1.0) : 0.0)) : -0.2;
            scores[0][dop] = 0.9 * scores[0][dop] + rew;
            counts[0][dop]++;
            scores[1][rop] = 0.9 * scores[1][rop] + rew;
            counts[1][rop]++;

            if (k % 50 == 0) {
                for (int g = 0; g < 2; g++) {
                    for (int op_i = 0; op_i < 4; op_i++) {
                        if (counts[g][op_i] > 0) {
                            double nw = weights[g][op_i] * 0.8 + (scores[g][op_i] / (double)counts[g][op_i]) * 0.2;
                            if (nw < w_lo) nw = w_lo;
                            if (nw > w_hi) nw = w_hi;
                            weights[g][op_i] = nw;
                        }
                        scores[g][op_i] = 0.0;
                        counts[g][op_i] = 0;
                    }
                }
            }
            temp_in *= cooling;
        }

        cand = inner_best;
        steps++;

        /* 4. Outer SA Acceptance */
        if (cand.feasible) {
            double val = cand.total_cost;
            int acc_out = (val < eng->cur.total_cost)
                       || (temp_outer > 1e-12 && alns_rng_dbl(eng) < exp((eng->cur.total_cost - val) / temp_outer));
            if (acc_out) {
                eng->cur = cand;
                if (val < eng->best.total_cost) {
                    eng->best = cand;
                }
            }
        }
        temp_outer *= cooling;
        if (outer_iters > 500 && temp_outer <= final_temp) temp_outer = 1000.0;
        author_update_anytime_v4(eng, init_el, t_start, budget_ms, &next_chk, &prev_t);
    }

    double total_el = init_el + (alns_now_ms() - t_start);
    if (total_el < prev_t) total_el = prev_t;
    eng->best_time_integral += eng->best.total_cost * (total_el - prev_t);
    while (next_chk < 10) {
        eng->summary.anytime_best[next_chk++] = eng->best.total_cost;
    }

    eng->elapsed_ms = total_el;
    eng->step_idx = steps;
    eng->summary.elapsed_ms = total_el;
    eng->summary.infer_total_ms = 0.0;
    eng->summary.total_steps = steps;
    eng->summary.best_cost = eng->best.total_cost;
    eng->summary.best_fixed_cost = eng->best.fixed_cost;
    eng->summary.best_flight_cost = eng->best.flight_time_sum * ins->base.time_cost;
    eng->summary.best_auc_cost = (total_el > 1e-9) ? (eng->best_time_integral / total_el) : eng->best.total_cost;
}

#endif /* ALNS_OPS_DR_V4_H */
