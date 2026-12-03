/*
 * V4.2 H-DRL-ALNS Unified Contract Header (`native/alns_v4_types.h`)
 * Single Source of Truth for:
 *   - Exact IEEE-754 wind & LRPHSD physics structs (zero mutable globals, zero -fopenmp)
 *   - 3 Constructive (C1-C3) + 25 Strictly Orthogonal Iterative Operators:
 *       7 Location (L1..L7) + 10 Destroy (D1..D10) + 8 Repair (R1..R8)
 *   - 52D Global + Sx12 Node + SxSx4 Edge + 6x14 History State Representation
 *   - Pure-C Exported Actor Binary Contract (`actor_v4_best.bin`, magic 0x56344143)
 *   - Unified Equal-Wall-Clock C Engine API for Author-C, URS, RW, MAB, MLP-GRU, V4-ZeroShot, V4-Full
 */
#ifndef ALNS_V4_TYPES_H
#define ALNS_V4_TYPES_H

#include <stdint.h>
#include <stddef.h>

#define V4_PI 3.14159265358979323846
#define V4_WIND_QUAD_STEPS 6

#define V4_MAX_NODES 512
#define V4_MAX_STATIONS 24
#define V4_MAX_TRIPS_PER_DRONE 64
#define V4_MAX_TRIP_LEN 16
#define V4_BITWORDS 8       /* 8 * 64 = 512 targets */
#define V4_KNN_K 16
#define V4_PHASES 8
#define V4_POOL_CAP 4096
#define V4_TABU_CAP 64

/* Factorized Action Space Dimensions */
#define V4_N_MODES 4        /* 0:Macro-Loc, 1:Micro-DR, 2:Intensify, 3:Shock */
#define V4_N_LOC 7          /* L1..L7 (0..6) */
#define V4_N_DESTROY 10     /* D1..D10 (0..9) */
#define V4_N_REPAIR 8       /* R1..R8 (0..7) */
#define V4_N_INTENSITY 4    /* Q0..Q3: 5%, 10%, 16%, 24% */
#define V4_N_ACCEPT 4       /* A0:Greedy, A1:RRT-Tight, A2:RRT-Wide, A3:SA */

/* State & Neural Network Dimensions (L1-Cache Resident Pure C Actor) */
#define V4_G_DIM 52
#define V4_V_DIM 12
#define V4_E_DIM 4
#define V4_HIST_H 6
#define V4_HIST_DIM 14

#define V4_D_GRAPH 24
#define V4_H_GRAPH 4
#define V4_DK_GRAPH 6       /* 24 / 4 = 6 */
#define V4_FFN_GRAPH 48
#define V4_N_GRAPH_LAYERS 2
#define V4_D_GRU 32
#define V4_D_FUSE 128
#define V4_D_EMB 16

#define V4_ACTOR_MAGIC 0x56344143U  /* "V4AC" */
#define V4_ACTOR_VERSION 1U

/* Ablation / Feature Bitflags (`op_mask_flags`) */
#define V4_FLAG_DISABLE_L5   (1U << 0)
#define V4_FLAG_DISABLE_R4   (1U << 1)
#define V4_FLAG_DISABLE_R8   (1U << 2)
#define V4_FLAG_NO_DR_COND   (1U << 3)
#define V4_FLAG_OP_ONLY      (1U << 4) /* Disables Station-Graph Pointer */
#define V4_FLAG_ZERO_BETA    (1U << 5) /* V4-ZeroShot (beta_t = 0) */
#define V4_FLAG_INIT_C123    (1U << 6) /* A1: C1-C3 constructive init */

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
    /* Backward-compatible non-vortex OOD wind topologies (0.0 for calm/vortex) */
    double shear_amp;
    double shear_angle;
    double shear_wavelength;
    double shear_drift_m_per_min;
    double front_amp;
    double front_angle;
    double front_x0;
    double front_speed_m_per_min;
    double front_width;
} WindConfigV4;

typedef struct {
    int n_targets;
    int n_stations;
    int target_ids[V4_MAX_NODES];
    int station_ids[V4_MAX_STATIONS];
    double x[V4_MAX_NODES];
    double y[V4_MAX_NODES];
    double svc_time[V4_MAX_NODES];
    double svc_energy[V4_MAX_NODES];
    double dist[V4_MAX_NODES][V4_MAX_NODES];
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
    WindConfigV4 wind;
    int knn_j[V4_MAX_NODES][V4_KNN_K]; /* indices j in [0..n_targets-1] */
    int knn_cnt[V4_MAX_NODES];
    double nn3_avg_dist[V4_MAX_NODES];
} EnvInstanceV4;

typedef struct {
    EnvInstanceV4 base;
    int node_to_tidx[V4_MAX_NODES];
    int n_words;
    uint64_t cov_mask[V4_MAX_STATIONS][3][V4_BITWORDS];
    uint64_t all_targets_mask[V4_BITWORDS];
    int cov_sts[V4_MAX_NODES][2][V4_MAX_STATIONS]; /* 0: SABS(4k), 1: DABS(5k) */
    int cov_cnt[V4_MAX_NODES][2];
    int st_nbrs[V4_MAX_STATIONS][V4_MAX_STATIONS];
    double st_rt_phase[V4_MAX_STATIONS][V4_MAX_NODES][V4_PHASES]; /* round-trip min */
    double st_rt_min[V4_MAX_STATIONS][V4_MAX_NODES];
    double st_rt_mean[V4_MAX_STATIONS][V4_MAX_NODES];
    double st_asym_mean[V4_MAX_STATIONS][V4_MAX_STATIONS];
    double st_overlap_frac[V4_MAX_STATIONS][V4_MAX_STATIONS];
    double mean_st_dist;
    double max_pair_dist;
    double svc_cost_const;
    double min_fixed_cost_lb;
    double wind_bar_ratio;  /* mean(|w|)/va sampled on spatiotemporal grid */
    double wind_cv;         /* std(|w|)/mean(|w|) */
    uint64_t zobrist_st[V4_MAX_STATIONS][3];
} ALNSInstanceV4;

typedef struct {
    int station_types[V4_MAX_STATIONS]; /* 0=closed, 1=SABS, 2=DABS */
    int n_trips[V4_MAX_STATIONS][2];    /* di=0: LD (DABS only), di=1: SD */
    int trip_len[V4_MAX_STATIONS][2][V4_MAX_TRIPS_PER_DRONE];
    int trips[V4_MAX_STATIONS][2][V4_MAX_TRIPS_PER_DRONE][V4_MAX_TRIP_LEN];

    /* Incremental cached telemetry per station/drone/trip (updated ONLY in eval_station_v4) */
    double dr_time[V4_MAX_STATIONS][2];
    double dr_flight[V4_MAX_STATIONS][2];
    int dr_feasible[V4_MAX_STATIONS][2];
    double trip_t_start[V4_MAX_STATIONS][2][V4_MAX_TRIPS_PER_DRONE];
    double trip_t_end[V4_MAX_STATIONS][2][V4_MAX_TRIPS_PER_DRONE];
    double trip_energy[V4_MAX_STATIONS][2][V4_MAX_TRIPS_PER_DRONE];
    double trip_calm_fly[V4_MAX_STATIONS][2][V4_MAX_TRIPS_PER_DRONE];
    double trip_wind_fly[V4_MAX_STATIONS][2][V4_MAX_TRIPS_PER_DRONE];
    double trip_tw_dist[V4_MAX_STATIONS][2][V4_MAX_TRIPS_PER_DRONE];
    double trip_tot_dist[V4_MAX_STATIONS][2][V4_MAX_TRIPS_PER_DRONE];
    double trip_max_drag[V4_MAX_STATIONS][2][V4_MAX_TRIPS_PER_DRONE];
    double trip_phase_regret[V4_MAX_STATIONS][2][V4_MAX_TRIPS_PER_DRONE];
    int16_t trip_n_legs[V4_MAX_STATIONS][2][V4_MAX_TRIPS_PER_DRONE];
    int16_t trip_n_strong_hw[V4_MAX_STATIONS][2][V4_MAX_TRIPS_PER_DRONE];
    int16_t trip_n_severe_hw[V4_MAX_STATIONS][2][V4_MAX_TRIPS_PER_DRONE];

    /* Per-target reverse index & cached marginal scores */
    int16_t t_s[V4_MAX_NODES];
    int16_t t_d[V4_MAX_NODES];
    int16_t t_tr[V4_MAX_NODES];
    int16_t t_pos[V4_MAX_NODES];
    double node_drag_score[V4_MAX_NODES];
    double node_rem_saving[V4_MAX_NODES];
    double node_arr_time[V4_MAX_NODES];
    double st_drag_ratio[V4_MAX_STATIONS];
    double st_min_headroom[V4_MAX_STATIONS];
    int st_served_cnt[V4_MAX_STATIONS];

    uint8_t dirty_station[V4_MAX_STATIONS];
    uint8_t boundary_dirty;
    double fixed_cost;
    double op_time_sum;
    double flight_time_sum;
    double calm_flight_sum;
    double total_cost;
    int feasible;
} ALNSSolutionV4;

typedef struct {
    int station;
    int drone_type; /* 0=LD, 1=SD */
    int len;
    int nodes[V4_MAX_TRIP_LEN]; /* target_ids */
    double ref_cost;
    uint64_t hash;
    int used_flag;
} PoolTripV4;

typedef struct {
    PoolTripV4 entries[V4_POOL_CAP];
    int count;
    int next_evict;
    /* Inverted index: for each target idx j, up to 64 recent pool indices */
    int by_target[V4_MAX_NODES][64];
    int by_target_cnt[V4_MAX_NODES];
    /* Historical neighbor-graph best directed arc cost f*_k(u,v) for D10 */
    float hist_arc[2][V4_MAX_NODES][V4_MAX_NODES];
    int elite_updates;
} ElitePoolV4;

/* Action tuple passed between Python/C and executed by alns_step_v4 */
typedef struct {
    int mode;       /* 0..3 */
    int loc_op;     /* 0..6 (L1..L7) */
    int destroy_op; /* 0..9 (D1..D10) */
    int repair_op;  /* 0..7 (R1..R8) */
    int intensity;  /* 0..3 (Q0..Q3) */
    int accept_op;  /* 0..3 (A0..A3) */
    int ptr_s1;     /* -1 if heuristic/unused, else 0..S-1 */
    int ptr_s2;     /* -1 if heuristic/unused, else 0..S-1 */
} ALNSActionV4;

/* Packed observation & masks returned to Python or C actor */
typedef struct {
    float g[V4_G_DIM];
    float x_v[V4_MAX_STATIONS * V4_V_DIM];
    float x_e[V4_MAX_STATIONS * V4_MAX_STATIONS * V4_E_DIM];
    float hist[V4_HIST_H * V4_HIST_DIM];
    uint8_t mask_mode[V4_N_MODES];
    uint8_t mask_loc[V4_N_LOC];
    uint8_t mask_destroy[V4_N_DESTROY];
    uint8_t mask_repair[V4_N_REPAIR];
    uint8_t mask_intensity[V4_N_INTENSITY];
    uint8_t mask_accept[V4_N_ACCEPT];
    /* Precomputed valid station masks per location/station-destroy op */
    uint8_t mask_ptr1_loc[V4_N_LOC][V4_MAX_STATIONS];
    uint8_t mask_ptr1_dr[V4_MAX_STATIONS]; /* valid open stations for D7/D8 */
    int n_stations;
    int graph_dirty; /* 1 if incumbent changed since last graph encode */
} ALNSObsV4;

typedef struct {
    double reward;
    double step_c_ms;
    double elapsed_ms;
    double cur_cost;
    double best_cost;
    double best_auc_cost;
    int accepted;
    int improved_cur;
    int new_best;
    int feasible;
    int done;
} ALNSStepInfoV4;

/* Pure-C Frozen Actor Weights (loaded from flat binary actor_v4.bin) */
typedef struct {
    uint32_t magic;
    uint32_t version;
    uint32_t use_graph_pointer; /* 1 = Station-Graph + GRU, 0 = MLP + GRU Op-Only */
    uint32_t n_floats;
    float *buf; /* Single contiguous heap block */

    /* Station-Graph Transformer (2 layers, d=24, H=4, FFN=48) */
    const float *v_proj_w, *v_proj_b;   /* [24, 12], [24] */
    const float *e_proj_w, *e_proj_b;   /* [4, 4], [4] */
    const float *g_ln1_w[2], *g_ln1_b[2];
    const float *g_qkv_w[2], *g_qkv_b[2]; /* [72, 24], [72] */
    const float *g_out_w[2], *g_out_b[2]; /* [24, 24], [24] */
    const float *g_ln2_w[2], *g_ln2_b[2];
    const float *g_ff1_w[2], *g_ff1_b[2]; /* [48, 24], [48] */
    const float *g_ff2_w[2], *g_ff2_b[2]; /* [24, 48], [24] */
    const float *g_final_ln_w, *g_final_ln_b;

    /* H=6 32D GRU History Encoder */
    const float *gru_ih_w, *gru_ih_b;   /* [96, 14], [96] */
    const float *gru_hh_w, *gru_hh_b;   /* [96, 32], [96] */

    /* Context Fusion (in_dim = 52 + 48 + 32 = 132 -> 128 + 1 ResBlock) */
    const float *fuse_in_w, *fuse_in_b;     /* [128, 132], [128] */
    const float *fuse_ln0_w, *fuse_ln0_b;   /* [128] */
    const float *res_ln_w, *res_ln_b;       /* [128] */
    const float *res_w1, *res_b1;           /* [128, 128], [128] */
    const float *res_w2, *res_b2;           /* [128, 128], [128] */

    /* Action Embeddings (d_emb = 16) */
    const float *emb_mode;      /* [4, 16] */
    const float *emb_loc;       /* [7, 16] */
    const float *emb_destroy;   /* [10, 16] */
    const float *emb_repair;    /* [8, 16] */
    const float *emb_intensity; /* [4, 16] */

    /* Factorized Policy Heads */
    const float *head_mode_w, *head_mode_b;       /* [4, 128], [4] */
    const float *head_loc_w, *head_loc_b;         /* [7, 128], [7] */
    const float *head_loc_acc_w1, *head_loc_acc_b1; /* [32, 144], [32] */
    const float *head_loc_acc_w2, *head_loc_acc_b2; /* [4, 32], [4] */

    const float *head_dest_w, *head_dest_b;       /* [10, 144], [10] */
    const float *head_rep_w1, *head_rep_b1;       /* [64, 160], [64] */
    const float *head_rep_w2, *head_rep_b2;       /* [8, 64], [8] */
    const float *head_int_w1, *head_int_b1;       /* [48, 160], [48] */
    const float *head_int_w2, *head_int_b2;       /* [4, 48], [4] */
    const float *head_dr_acc_w1, *head_dr_acc_b1; /* [48, 192], [48] */
    const float *head_dr_acc_w2, *head_dr_acc_b2; /* [4, 48], [4] */

    /* Station Pointers (Bilinear over H_S [S, 24]) */
    const float *ptr1_loc_q_w, *ptr1_loc_q_b;     /* [24, 144], [24] */
    const float *ptr1_loc_k_w;                    /* [24, 24] */
    const float *ptr2_loc_q_w, *ptr2_loc_q_b;     /* [24, 168], [24] */
    const float *ptr2_loc_k_w;                    /* [24, 28] (H_S[s2] || X_E[s1,s2]) */
    const float *ptr1_dr_q_w, *ptr1_dr_q_b;       /* [24, 144], [24] */
    const float *ptr1_dr_k_w;                     /* [24, 24] */
} ALNSActorC;

/* Per-Run Summary Telemetry (Returned by C batch runner) */
typedef struct {
    double init_cost;
    double best_cost;
    double best_fixed_cost;
    double best_flight_cost;
    double best_auc_cost;
    double elapsed_ms;
    double infer_total_ms;
    int total_steps;
    int mode_counts[V4_N_MODES];
    int loc_counts[V4_N_LOC];
    int destroy_counts[V4_N_DESTROY];
    int repair_counts[V4_N_REPAIR];
    int intensity_counts[V4_N_INTENSITY];
    int accept_counts[V4_N_ACCEPT];
    /* 10-point anytime curve sampled at 10%, 20%, ..., 100% of budget */
    double anytime_best[10];
} ALNSRunSummaryV4;

typedef struct {
    ALNSInstanceV4 ins;
    ALNSSolutionV4 cur;
    ALNSSolutionV4 best;
    ALNSSolutionV4 cand;
    ElitePoolV4 pool;

    /* Reentrant xoshiro256** PRNG */
    uint64_t rng[4];

    /* Config Tabu Ring */
    uint64_t tabu_hashes[V4_TABU_CAP];
    int tabu_head;
    int tabu_len;

    /* Scratch buffers (zero hot-path malloc) */
    int removed_j[V4_MAX_NODES];
    int n_removed;
    double c2_lambda[V4_MAX_NODES];
    int has_c2_lambda;

    /* Budget, EMAs & Reward Trackers */
    uint32_t op_mask_flags;
    double budget_ms;
    double elapsed_ms;
    double infer_total_ms;
    double last_best_ms;
    double init_cost;
    double c_scale;
    double best_time_integral;
    double prev_phi;
    int step_idx;
    int max_steps;
    int stag_steps;
    int steps_since_accept;
    int steps_since_loc;
    int steps_since_shock;
    int steps_since_l1;
    int steps_since_l5;

    double ema_accept;
    double ema_improve;
    double ema_newbest;
    double ema_step_ms;
    double ema_gain_per_ms;
    double ema_op_ms[32]; /* smoothed per-operator duration for jitter-free Semi-MDP GAE */

    double sa_temp;
    double sa_t0;
    double rrt_slack_tight;
    double rrt_slack_wide;

    /* History ring buffer [V4_HIST_H][V4_HIST_DIM] */
    float hist_ring[V4_HIST_H][V4_HIST_DIM];

    /* Cached Station-Graph Embeddings for zero-cost rejected steps */
    float cached_hs[V4_MAX_STATIONS * V4_D_GRAPH];
    float cached_z_graph[2 * V4_D_GRAPH];
    int graph_cache_valid;

    /* Online clipped residual logit bias |beta| <= 0.5 (25 ops: 7 loc + 10 D + 8 R) */
    float beta_res[25];

    /* Anytime curve + telemetry */
    ALNSRunSummaryV4 summary;
} ALNSEngineV4;

/* Exported C API (implemented in native/alns_engine_v4.c) */
ALNSEngineV4 *alns_create_v4(const EnvInstanceV4 *raw_ins, uint64_t seed, uint32_t op_mask_flags);
void alns_destroy_v4(ALNSEngineV4 *eng);
int alns_reset_v4(ALNSEngineV4 *eng, uint64_t seed, double budget_ms, int max_steps, uint32_t op_mask_flags);
void alns_get_obs_v4(ALNSEngineV4 *eng, ALNSObsV4 *out_obs);
int alns_step_v4(ALNSEngineV4 *eng, const ALNSActionV4 *act, ALNSStepInfoV4 *out_info);
void alns_export_best_v4(const ALNSEngineV4 *eng, int *out_st_types, int *out_ntrips_flat,
                         int *out_tlens_flat, int *out_trips_flat);
void alns_get_summary_v4(const ALNSEngineV4 *eng, ALNSRunSummaryV4 *out_sum);

/* Pure-C Frozen Actor Loader & Standalone Equal-Wall-Clock Runners */
ALNSActorC *alns_load_actor_c(const char *bin_path);
void alns_free_actor_c(ALNSActorC *actor);
void alns_actor_debug_logits_c(ALNSEngineV4 *eng, const ALNSActorC *actor, const ALNSObsV4 *obs,
                               const ALNSActionV4 *given_act, float *out_logits_flat);

/* Solver Modes for Pure-C Equal-Wall-Clock Runs:
 *   0 = Author-C (Liu 4+4+4 exact port)
 *   1 = V4-Pool URS-ALNS
 *   2 = V4-Pool Tuned RW-ALNS
 *   3 = V4-Pool Tuned Factored Non-Stationary MAB-ALNS (Discounted UCB / Thompson)
 *   4 = V4 RL-C (uses loaded ALNSActorC: MLP-GRU, V4-ZeroShot, or V4-Full)
 */
typedef struct {
    double rw_sigma1;
    double rw_sigma2;
    double rw_sigma3;
    double rw_decay;
    int rw_segment;
    double mab_gamma;
    double mab_c_ucb;
    double beta_lr;
    double beta_decay;
    double beta_scale; /* 0.0 for V4-ZeroShot, >0 for V4-Full */
    int author_outer_iters;
    int author_local_iters;
    int author_alns_iters;
} ALNSSolverParamsV4;

void alns_run_solver_c(ALNSEngineV4 *eng, int solver_mode, const ALNSActorC *actor,
                       const ALNSSolverParamsV4 *params, double budget_ms, int max_steps,
                       ALNSRunSummaryV4 *out_sum);

/* Unit-test direct operator probe */
int alns_test_single_op_v4(ALNSEngineV4 *eng, int tier, int op_id, int q_nodes, double *out_ms);
double alns_test_uniform_wind_loop_v4(const EnvInstanceV4 *raw_ins, int st_idx, const int *trip, int len);

#endif /* ALNS_V4_TYPES_H */
