/*
 * V4.2 H-DRL-ALNS Pure Single-Threaded C Actor Inference (`native/alns_actor_c.h`)
 *
 * Zero hot-path malloc, zero mutable globals, zero OpenMP, strict C99.
 * Amortized latency ~12-20 us (incumbent-dirty cached Station-Graph Transformer),
 * worst-case < 45 us on S <= 24.
 *
 * =============================================================================
 * BINARY FILE FORMAT (`actor_v4_best.bin`) — EXACT BYTE/FLOAT LAYOUT CONTRACT
 * =============================================================================
 * Header (16 bytes, little-endian uint32_t):
 *   offset  0: uint32_t magic              = 0x56344143U ("V4AC")
 *   offset  4: uint32_t version            = 1U
 *   offset  8: uint32_t use_graph_pointer  = 0 or 1
 *   offset 12: uint32_t n_floats           = V4_ACTOR_EXPECTED_FLOATS (114509)
 *
 * Payload (offset 16, 114509 IEEE-754 float32 values = 458036 bytes, row-major,
 * matching PyTorch nn.Linear .weight [out, in] and .bias [out]):
 *   Index  Tensor            Shape       Count    Float Offset
 *   -----------------------------------------------------------
 *   [1]    v_proj_w          [24, 12]      288           0
 *          v_proj_b          [24]           24         288
 *          e_proj_w          [4, 4]         16         312
 *          e_proj_b          [4]             4         328
 *   [2a]   g_ln1_w[0]        [24]           24         332
 *          g_ln1_b[0]        [24]           24         356
 *          g_qkv_w[0]        [72, 24]     1728         380
 *          g_qkv_b[0]        [72]           72        2108
 *          g_out_w[0]        [24, 24]      576        2180
 *          g_out_b[0]        [24]           24        2756
 *          g_ln2_w[0]        [24]           24        2780
 *          g_ln2_b[0]        [24]           24        2804
 *          g_ff1_w[0]        [48, 24]     1152        2828
 *          g_ff1_b[0]        [48]           48        3980
 *          g_ff2_w[0]        [24, 48]     1152        4028
 *          g_ff2_b[0]        [24]           24        5180
 *   [2b]   g_ln1_w[1]..g_ff2_b[1]         4872        5204
 *   [3]    g_final_ln_w      [24]           24       10076
 *          g_final_ln_b      [24]           24       10100
 *   [4]    gru_ih_w          [96, 14]     1344       10124   (PyTorch r,z,n order)
 *          gru_ih_b          [96]           96       11468
 *          gru_hh_w          [96, 32]     3072       11564
 *          gru_hh_b          [96]           96       14636
 *   [5]    fuse_in_w         [128, 132]  16896       14732
 *          fuse_in_b         [128]         128       31628
 *          fuse_ln0_w        [128]         128       31756
 *          fuse_ln0_b        [128]         128       31884
 *          res_ln_w          [128]         128       32012
 *          res_ln_b          [128]         128       32140
 *          res_w1            [128, 128]  16384       32268
 *          res_b1            [128]         128       48652
 *          res_w2            [128, 128]  16384       48780
 *          res_b2            [128]         128       65164
 *   [6]    emb_mode          [4, 16]        64       65292
 *          emb_loc           [7, 16]       112       65356
 *          emb_destroy       [10, 16]      160       65468
 *          emb_repair        [8, 16]       128       65628
 *          emb_intensity     [4, 16]        64       65756
 *   [7]    head_mode_w       [4, 128]      512       65820
 *          head_mode_b       [4]             4       66332
 *          head_loc_w        [7, 128]      896       66336
 *          head_loc_b        [7]             7       67232
 *          head_loc_acc_w1   [32, 144]    4608       67239
 *          head_loc_acc_b1   [32]           32       71847
 *          head_loc_acc_w2   [4, 32]       128       71879
 *          head_loc_acc_b2   [4]             4       72007
 *   [8]    head_dest_w       [10, 144]    1440       72011
 *          head_dest_b       [10]           10       73451
 *          head_rep_w1       [64, 160]   10240       73461
 *          head_rep_b1       [64]           64       83701
 *          head_rep_w2       [8, 64]       512       83765
 *          head_rep_b2       [8]             8       84277
 *          head_int_w1       [48, 160]    7680       84285
 *          head_int_b1       [48]           48       91965
 *          head_int_w2       [4, 48]       192       92013
 *          head_int_b2       [4]             4       92205
 *          head_dr_acc_w1    [48, 192]    9216       92209
 *          head_dr_acc_b1    [48]           48      101425
 *          head_dr_acc_w2    [4, 48]       192      101473
 *          head_dr_acc_b2    [4]             4      101665
 *   [9]    ptr1_loc_q_w      [24, 144]    3456      101669
 *          ptr1_loc_q_b      [24]           24      105125
 *          ptr1_loc_k_w      [24, 24]      576      105149
 *          ptr2_loc_q_w      [24, 168]    4032      105725
 *          ptr2_loc_q_b      [24]           24      109757
 *          ptr2_loc_k_w      [24, 28]      672      109781
 *          ptr1_dr_q_w       [24, 144]    3456      110453
 *          ptr1_dr_q_b       [24]           24      113909
 *          ptr1_dr_k_w       [24, 24]      576      113933
 *   -----------------------------------------------------------
 *   TOTAL                               114509      114509
 *
 * NOTE: Every tensor is ALWAYS present in the binary file even when
 * use_graph_pointer == 0 so the layout is 100% fixed.
 *
 * =============================================================================
 * OBSERVATION TENSOR STRIDES & DEBUG LOGITS CONTRACT
 * =============================================================================
 * - obs->x_v: [V4_MAX_STATIONS, 12] row-major (valid rows 0..S-1).
 * - obs->x_e: [V4_MAX_STATIONS, V4_MAX_STATIONS, 4] row-major with fixed stride
 *   V4_MAX_STATIONS (24) on both axes: idx = (i * 24 + j) * 4 + k.
 * - obs->hist: [6, 14] oldest (t=0) to newest (t=5).
 * - alns_actor_debug_logits_c writes 113 floats:
 *     [0..3]    mode[4]
 *     [4..10]   loc[7]
 *     [11..14]  loc_acc[4]    (cond on given_act->loc_op)
 *     [15..24]  dest[10]      (cond on given_act->mode)
 *     [25..32]  rep[8]        (cond on given_act->mode, destroy_op; zero destroy emb if V4_FLAG_NO_DR_COND)
 *     [33..36]  int[4]        (cond on given_act->destroy_op, repair_op)
 *     [37..40]  dr_acc[4]     (cond on given_act->mode, destroy_op, repair_op, intensity)
 *     [41..64]  ptr1_loc[24]  (cond on given_act->loc_op)
 *     [65..88]  ptr2_loc[24]  (cond on given_act->loc_op, given_act->ptr_s1)
 *     [89..112] ptr1_dr[24]   (cond on given_act->destroy_op)
 */
#ifndef ALNS_ACTOR_C_H
#define ALNS_ACTOR_C_H

#include "alns_v4_types.h"
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#if defined(__ARM_NEON) || defined(__aarch64__)
#include <arm_neon.h>
#define V4_USE_NEON 1
#elif defined(__AVX__)
#include <immintrin.h>
#define V4_USE_AVX 1
#elif defined(__SSE2__) || defined(__x86_64__)
#include <xmmintrin.h>
#define V4_USE_SSE 1
#endif

#define V4_ACTOR_EXPECTED_FLOATS 114509U
#define V4_DEBUG_LOGITS_DIM 113
#define V4_MASK_NEG_INF (-1.0e9f)

/* =========================================================================
 * 1. Exact PyTorch-Matched Float32 Primitives
 * ========================================================================= */

static inline float v4_sigmoid_f(float x) {
    if (x >= 0.0f) {
        float e = expf(-x);
        return 1.0f / (1.0f + e);
    } else {
        float e = expf(x);
        return e / (1.0f + e);
    }
}

static inline float v4_silu_f(float x) {
    return x * v4_sigmoid_f(x);
}

static inline void v4_layernorm_f(const float *x, const float *w, const float *b,
                                  float *y, int n) {
    float mean = 0.0f;
    for (int i = 0; i < n; i++) mean += x[i];
    mean /= (float)n;
    float var = 0.0f;
    for (int i = 0; i < n; i++) {
        float d = x[i] - mean;
        var += d * d;
    }
    var /= (float)n;
    float inv_std = 1.0f / sqrtf(var + 1.0e-5f);
    for (int i = 0; i < n; i++) {
        y[i] = (x[i] - mean) * inv_std * w[i] + b[i];
    }
}

static inline float v4_dot_f(const float *restrict a, const float *restrict b, int n) {
    int i = 0;
#if defined(V4_USE_NEON)
    float32x4_t v0 = vdupq_n_f32(0.0f);
    float32x4_t v1 = vdupq_n_f32(0.0f);
    int n8 = n & ~7;
    for (; i < n8; i += 8) {
        v0 = vaddq_f32(v0, vmulq_f32(vld1q_f32(a + i),     vld1q_f32(b + i)));
        v1 = vaddq_f32(v1, vmulq_f32(vld1q_f32(a + i + 4), vld1q_f32(b + i + 4)));
    }
    int n4 = n & ~3;
    for (; i < n4; i += 4) {
        v0 = vaddq_f32(v0, vmulq_f32(vld1q_f32(a + i), vld1q_f32(b + i)));
    }
    float32x4_t vs = vaddq_f32(v0, v1);
    float tmp[4];
    vst1q_f32(tmp, vs);
    float acc = (tmp[0] + tmp[1]) + (tmp[2] + tmp[3]);
#elif defined(V4_USE_AVX)
    __m256 v0 = _mm256_setzero_ps();
    __m256 v1 = _mm256_setzero_ps();
    int n16 = n & ~15;
    for (; i < n16; i += 16) {
        v0 = _mm256_add_ps(v0, _mm256_mul_ps(_mm256_loadu_ps(a + i),     _mm256_loadu_ps(b + i)));
        v1 = _mm256_add_ps(v1, _mm256_mul_ps(_mm256_loadu_ps(a + i + 8), _mm256_loadu_ps(b + i + 8)));
    }
    int n8 = n & ~7;
    for (; i < n8; i += 8) {
        v0 = _mm256_add_ps(v0, _mm256_mul_ps(_mm256_loadu_ps(a + i), _mm256_loadu_ps(b + i)));
    }
    __m256 vs = _mm256_add_ps(v0, v1);
    __m128 lo = _mm256_castps256_ps128(vs);
    __m128 hi = _mm256_extractf128_ps(vs, 1);
    __m128 s4 = _mm_add_ps(lo, hi);
    float tmp[4];
    _mm_storeu_ps(tmp, s4);
    float acc = (tmp[0] + tmp[1]) + (tmp[2] + tmp[3]);
#elif defined(V4_USE_SSE)
    __m128 v0 = _mm_setzero_ps();
    __m128 v1 = _mm_setzero_ps();
    int n8 = n & ~7;
    for (; i < n8; i += 8) {
        v0 = _mm_add_ps(v0, _mm_mul_ps(_mm_loadu_ps(a + i),     _mm_loadu_ps(b + i)));
        v1 = _mm_add_ps(v1, _mm_mul_ps(_mm_loadu_ps(a + i + 4), _mm_loadu_ps(b + i + 4)));
    }
    int n4 = n & ~3;
    for (; i < n4; i += 4) {
        v0 = _mm_add_ps(v0, _mm_mul_ps(_mm_loadu_ps(a + i), _mm_loadu_ps(b + i)));
    }
    __m128 vs = _mm_add_ps(v0, v1);
    float tmp[4];
    _mm_storeu_ps(tmp, vs);
    float acc = (tmp[0] + tmp[1]) + (tmp[2] + tmp[3]);
#else
    float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
    int n4 = n & ~3;
    for (; i < n4; i += 4) {
        s0 += a[i]     * b[i];
        s1 += a[i + 1] * b[i + 1];
        s2 += a[i + 2] * b[i + 2];
        s3 += a[i + 3] * b[i + 3];
    }
    float acc = (s0 + s1) + (s2 + s3);
#endif
    for (; i < n; i++) acc += a[i] * b[i];
    return acc;
}

static inline void v4_linear_f(const float *restrict x, const float *restrict w,
                               const float *restrict b, float *restrict y,
                               int in_dim, int out_dim) {
    for (int o = 0; o < out_dim; o++) {
        y[o] = b[o] + v4_dot_f(w + (size_t)o * (size_t)in_dim, x, in_dim);
    }
}

static inline void v4_linear_nobias_f(const float *restrict x, const float *restrict w,
                                      float *restrict y, int in_dim, int out_dim) {
    for (int o = 0; o < out_dim; o++) {
        y[o] = v4_dot_f(w + (size_t)o * (size_t)in_dim, x, in_dim);
    }
}

static inline void v4_gru_step_f(const float *x, const ALNSActorC *actor, float *h) {
    float gi[3 * V4_D_GRU];
    float gh[3 * V4_D_GRU];
    v4_linear_f(x, actor->gru_ih_w, actor->gru_ih_b, gi, V4_HIST_DIM, 3 * V4_D_GRU);
    v4_linear_f(h, actor->gru_hh_w, actor->gru_hh_b, gh, V4_D_GRU, 3 * V4_D_GRU);
    for (int k = 0; k < V4_D_GRU; k++) {
        float r = v4_sigmoid_f(gi[k] + gh[k]);
        float z = v4_sigmoid_f(gi[V4_D_GRU + k] + gh[V4_D_GRU + k]);
        float n = tanhf(gi[2 * V4_D_GRU + k] + r * gh[2 * V4_D_GRU + k]);
        h[k] = (1.0f - z) * n + z * h[k];
    }
}

/* =========================================================================
 * 2. Binary Weight Loader / Destroyer
 * ========================================================================= */

ALNSActorC *alns_load_actor_c(const char *bin_path) {
    if (!bin_path) return NULL;
    FILE *fp = fopen(bin_path, "rb");
    if (!fp) return NULL;

    uint32_t hdr[4];
    if (fread(hdr, sizeof(uint32_t), 4, fp) != 4) {
        fclose(fp);
        return NULL;
    }
    if (hdr[0] != V4_ACTOR_MAGIC || hdr[1] != V4_ACTOR_VERSION ||
        hdr[3] != V4_ACTOR_EXPECTED_FLOATS) {
        fclose(fp);
        return NULL;
    }

    ALNSActorC *actor = (ALNSActorC *)calloc(1, sizeof(ALNSActorC));
    if (!actor) {
        fclose(fp);
        return NULL;
    }
    actor->magic = hdr[0];
    actor->version = hdr[1];
    actor->use_graph_pointer = hdr[2] ? 1U : 0U;
    actor->n_floats = hdr[3];

    actor->buf = (float *)malloc((size_t)actor->n_floats * sizeof(float));
    if (!actor->buf) {
        free(actor);
        fclose(fp);
        return NULL;
    }
    if (fread(actor->buf, sizeof(float), (size_t)actor->n_floats, fp) != (size_t)actor->n_floats) {
        free(actor->buf);
        free(actor);
        fclose(fp);
        return NULL;
    }
    fclose(fp);

    const float *p = actor->buf;
    /* 1. Graph input projections */
    actor->v_proj_w = p; p += 24 * 12;
    actor->v_proj_b = p; p += 24;
    actor->e_proj_w = p; p += 4 * 4;
    actor->e_proj_b = p; p += 4;

    /* 2. 2-Layer Edge-Biased Pre-LN Transformer */
    for (int l = 0; l < V4_N_GRAPH_LAYERS; l++) {
        actor->g_ln1_w[l] = p; p += 24;
        actor->g_ln1_b[l] = p; p += 24;
        actor->g_qkv_w[l] = p; p += 72 * 24;
        actor->g_qkv_b[l] = p; p += 72;
        actor->g_out_w[l] = p; p += 24 * 24;
        actor->g_out_b[l] = p; p += 24;
        actor->g_ln2_w[l] = p; p += 24;
        actor->g_ln2_b[l] = p; p += 24;
        actor->g_ff1_w[l] = p; p += 48 * 24;
        actor->g_ff1_b[l] = p; p += 48;
        actor->g_ff2_w[l] = p; p += 24 * 48;
        actor->g_ff2_b[l] = p; p += 24;
    }

    /* 3. Graph final LayerNorm */
    actor->g_final_ln_w = p; p += 24;
    actor->g_final_ln_b = p; p += 24;

    /* 4. GRU history encoder */
    actor->gru_ih_w = p; p += 96 * 14;
    actor->gru_ih_b = p; p += 96;
    actor->gru_hh_w = p; p += 96 * 32;
    actor->gru_hh_b = p; p += 96;

    /* 5. Context fusion + ResBlock */
    actor->fuse_in_w = p;  p += 128 * 132;
    actor->fuse_in_b = p;  p += 128;
    actor->fuse_ln0_w = p; p += 128;
    actor->fuse_ln0_b = p; p += 128;
    actor->res_ln_w = p;   p += 128;
    actor->res_ln_b = p;   p += 128;
    actor->res_w1 = p;     p += 128 * 128;
    actor->res_b1 = p;     p += 128;
    actor->res_w2 = p;     p += 128 * 128;
    actor->res_b2 = p;     p += 128;

    /* 6. Action embeddings */
    actor->emb_mode = p;      p += 4 * 16;
    actor->emb_loc = p;       p += 7 * 16;
    actor->emb_destroy = p;   p += 10 * 16;
    actor->emb_repair = p;    p += 8 * 16;
    actor->emb_intensity = p; p += 4 * 16;

    /* 7. Mode & Location heads */
    actor->head_mode_w = p;     p += 4 * 128;
    actor->head_mode_b = p;     p += 4;
    actor->head_loc_w = p;      p += 7 * 128;
    actor->head_loc_b = p;      p += 7;
    actor->head_loc_acc_w1 = p; p += 32 * 144;
    actor->head_loc_acc_b1 = p; p += 32;
    actor->head_loc_acc_w2 = p; p += 4 * 32;
    actor->head_loc_acc_b2 = p; p += 4;

    /* 8. Micro-DR / Shock heads */
    actor->head_dest_w = p;    p += 10 * 144;
    actor->head_dest_b = p;    p += 10;
    actor->head_rep_w1 = p;    p += 64 * 160;
    actor->head_rep_b1 = p;    p += 64;
    actor->head_rep_w2 = p;    p += 8 * 64;
    actor->head_rep_b2 = p;    p += 8;
    actor->head_int_w1 = p;    p += 48 * 160;
    actor->head_int_b1 = p;    p += 48;
    actor->head_int_w2 = p;    p += 4 * 48;
    actor->head_int_b2 = p;    p += 4;
    actor->head_dr_acc_w1 = p; p += 48 * 192;
    actor->head_dr_acc_b1 = p; p += 48;
    actor->head_dr_acc_w2 = p; p += 4 * 48;
    actor->head_dr_acc_b2 = p; p += 4;

    /* 9. Station pointers */
    actor->ptr1_loc_q_w = p; p += 24 * 144;
    actor->ptr1_loc_q_b = p; p += 24;
    actor->ptr1_loc_k_w = p; p += 24 * 24;
    actor->ptr2_loc_q_w = p; p += 24 * 168;
    actor->ptr2_loc_q_b = p; p += 24;
    actor->ptr2_loc_k_w = p; p += 24 * 28;
    actor->ptr1_dr_q_w = p;  p += 24 * 144;
    actor->ptr1_dr_q_b = p;  p += 24;
    actor->ptr1_dr_k_w = p;  p += 24 * 24;

    if ((size_t)(p - actor->buf) != (size_t)V4_ACTOR_EXPECTED_FLOATS) {
        free(actor->buf);
        free(actor);
        return NULL;
    }
    return actor;
}

void alns_free_actor_c(ALNSActorC *actor) {
    if (!actor) return;
    free(actor->buf);
    free(actor);
}

/* =========================================================================
 * 3. Station-Graph Transformer, GRU, Context Fusion & Pointer Helpers
 * ========================================================================= */

static void v4_encode_station_graph(const ALNSActorC *actor, const ALNSObsV4 *obs,
                                    float *out_hs, float *out_z_graph) {
    int S = obs->n_stations;
    if (S <= 0) {
        memset(out_z_graph, 0, sizeof(float) * (2 * V4_D_GRAPH));
        return;
    }
    if (S > V4_MAX_STATIONS) S = V4_MAX_STATIONS;

    float H[V4_MAX_STATIONS][V4_D_GRAPH];
    float U[V4_MAX_STATIONS][V4_D_GRAPH];
    float QKV[V4_MAX_STATIONS][3 * V4_D_GRAPH];
    float e_bias[V4_MAX_STATIONS][V4_MAX_STATIONS][V4_H_GRAPH];

    for (int i = 0; i < S; i++) {
        v4_linear_f(obs->x_v + i * V4_V_DIM, actor->v_proj_w, actor->v_proj_b,
                    H[i], V4_V_DIM, V4_D_GRAPH);
    }
    for (int i = 0; i < S; i++) {
        for (int j = 0; j < S; j++) {
            const float *xe = obs->x_e + ((i * V4_MAX_STATIONS + j) * V4_E_DIM);
            v4_linear_f(xe, actor->e_proj_w, actor->e_proj_b,
                        e_bias[i][j], V4_E_DIM, V4_H_GRAPH);
        }
    }

    const float inv_sqrt_dk = 1.0f / sqrtf((float)V4_DK_GRAPH);

    for (int l = 0; l < V4_N_GRAPH_LAYERS; l++) {
        for (int i = 0; i < S; i++) {
            v4_layernorm_f(H[i], actor->g_ln1_w[l], actor->g_ln1_b[l], U[i], V4_D_GRAPH);
            v4_linear_f(U[i], actor->g_qkv_w[l], actor->g_qkv_b[l], QKV[i],
                        V4_D_GRAPH, 3 * V4_D_GRAPH);
        }

        for (int i = 0; i < S; i++) {
            float ctx[V4_D_GRAPH];
            for (int h = 0; h < V4_H_GRAPH; h++) {
                int hoff = h * V4_DK_GRAPH;
                const float *qi = &QKV[i][hoff];
                float scores[V4_MAX_STATIONS];
                float max_s = -1.0e30f;
                for (int j = 0; j < S; j++) {
                    const float *kj = &QKV[j][V4_D_GRAPH + hoff];
                    float dot = 0.0f;
                    for (int k = 0; k < V4_DK_GRAPH; k++) dot += qi[k] * kj[k];
                    float sc = dot * inv_sqrt_dk + e_bias[i][j][h];
                    scores[j] = sc;
                    if (sc > max_s) max_s = sc;
                }
                float sum_e = 0.0f;
                for (int j = 0; j < S; j++) {
                    scores[j] = expf(scores[j] - max_s);
                    sum_e += scores[j];
                }
                float inv_sum = 1.0f / (sum_e + 1.0e-12f);
                for (int k = 0; k < V4_DK_GRAPH; k++) ctx[hoff + k] = 0.0f;
                for (int j = 0; j < S; j++) {
                    float a = scores[j] * inv_sum;
                    const float *vj = &QKV[j][2 * V4_D_GRAPH + hoff];
                    for (int k = 0; k < V4_DK_GRAPH; k++) {
                        ctx[hoff + k] += a * vj[k];
                    }
                }
            }
            float out_proj[V4_D_GRAPH];
            v4_linear_f(ctx, actor->g_out_w[l], actor->g_out_b[l], out_proj,
                        V4_D_GRAPH, V4_D_GRAPH);
            for (int k = 0; k < V4_D_GRAPH; k++) H[i][k] += out_proj[k];
        }

        for (int i = 0; i < S; i++) {
            float ln2[V4_D_GRAPH];
            float ff1[V4_FFN_GRAPH];
            float ff2[V4_D_GRAPH];
            v4_layernorm_f(H[i], actor->g_ln2_w[l], actor->g_ln2_b[l], ln2, V4_D_GRAPH);
            v4_linear_f(ln2, actor->g_ff1_w[l], actor->g_ff1_b[l], ff1,
                        V4_D_GRAPH, V4_FFN_GRAPH);
            for (int k = 0; k < V4_FFN_GRAPH; k++) ff1[k] = v4_silu_f(ff1[k]);
            v4_linear_f(ff1, actor->g_ff2_w[l], actor->g_ff2_b[l], ff2,
                        V4_FFN_GRAPH, V4_D_GRAPH);
            for (int k = 0; k < V4_D_GRAPH; k++) H[i][k] += ff2[k];
        }
    }

    float inv_s = 1.0f / (float)S;
    for (int k = 0; k < V4_D_GRAPH; k++) {
        out_z_graph[k] = 0.0f;
        out_z_graph[V4_D_GRAPH + k] = -1.0e30f;
    }
    for (int i = 0; i < S; i++) {
        float *dst = out_hs + i * V4_D_GRAPH;
        v4_layernorm_f(H[i], actor->g_final_ln_w, actor->g_final_ln_b, dst, V4_D_GRAPH);
        for (int k = 0; k < V4_D_GRAPH; k++) {
            out_z_graph[k] += dst[k] * inv_s;
            if (dst[k] > out_z_graph[V4_D_GRAPH + k]) {
                out_z_graph[V4_D_GRAPH + k] = dst[k];
            }
        }
    }
}

static void v4_encode_context(ALNSEngineV4 *eng, const ALNSActorC *actor,
                              const ALNSObsV4 *obs, int force_recompute_graph,
                              float *out_ht, const float **out_hs_ptr,
                              float *scratch_hs) {
    int use_graph = (actor->use_graph_pointer != 0U) &&
                    !(eng && (eng->op_mask_flags & V4_FLAG_OP_ONLY)) &&
                    (obs->n_stations > 0);

    float z_graph[2 * V4_D_GRAPH];
    if (!use_graph) {
        memset(z_graph, 0, sizeof(z_graph));
        *out_hs_ptr = NULL;
    } else if (force_recompute_graph || !eng) {
        v4_encode_station_graph(actor, obs, scratch_hs, z_graph);
        *out_hs_ptr = scratch_hs;
    } else {
        if (!eng->graph_cache_valid || obs->graph_dirty) {
            v4_encode_station_graph(actor, obs, eng->cached_hs, eng->cached_z_graph);
            eng->graph_cache_valid = 1;
        }
        memcpy(z_graph, eng->cached_z_graph, sizeof(z_graph));
        *out_hs_ptr = eng->cached_hs;
    }

    float z_hist[V4_D_GRU];
    memset(z_hist, 0, sizeof(z_hist));
    for (int t = 0; t < V4_HIST_H; t++) {
        v4_gru_step_f(obs->hist + t * V4_HIST_DIM, actor, z_hist);
    }

    float fuse_in[V4_G_DIM + 2 * V4_D_GRAPH + V4_D_GRU]; /* 52 + 48 + 32 = 132 */
    memcpy(fuse_in, obs->g, sizeof(float) * V4_G_DIM);
    memcpy(fuse_in + V4_G_DIM, z_graph, sizeof(float) * (2 * V4_D_GRAPH));
    memcpy(fuse_in + V4_G_DIM + 2 * V4_D_GRAPH, z_hist, sizeof(float) * V4_D_GRU);

    float h0_lin[V4_D_FUSE];
    float h0[V4_D_FUSE];
    v4_linear_f(fuse_in, actor->fuse_in_w, actor->fuse_in_b, h0_lin, 132, V4_D_FUSE);
    v4_layernorm_f(h0_lin, actor->fuse_ln0_w, actor->fuse_ln0_b, h0, V4_D_FUSE);
    for (int k = 0; k < V4_D_FUSE; k++) h0[k] = v4_silu_f(h0[k]);

    float u[V4_D_FUSE];
    float r1[V4_D_FUSE];
    float r2[V4_D_FUSE];
    v4_layernorm_f(h0, actor->res_ln_w, actor->res_ln_b, u, V4_D_FUSE);
    v4_linear_f(u, actor->res_w1, actor->res_b1, r1, V4_D_FUSE, V4_D_FUSE);
    for (int k = 0; k < V4_D_FUSE; k++) r1[k] = v4_silu_f(r1[k]);
    v4_linear_f(r1, actor->res_w2, actor->res_b2, r2, V4_D_FUSE, V4_D_FUSE);
    for (int k = 0; k < V4_D_FUSE; k++) out_ht[k] = h0[k] + r2[k];
}

/* Deterministic obs-only partner mask for Pointer 2 (exact parity with PyTorch) */
static inline void v4_compute_ptr2_mask_from_obs(const ALNSObsV4 *obs, int loc_op,
                                                 int s1, uint8_t mask_out[V4_MAX_STATIONS]) {
    int S = obs->n_stations;
    if (S > V4_MAX_STATIONS) S = V4_MAX_STATIONS;
    int any = 0;
    for (int s = 0; s < V4_MAX_STATIONS; s++) mask_out[s] = 0;
    for (int s = 0; s < S; s++) {
        if (s == s1) continue;
        const float *xv = obs->x_v + s * V4_V_DIM;
        if (loc_op == 2) {
            /* L3 Consol-2to1: partner must be another open SABS (tier == 0.5) */
            if (xv[0] > 0.5f && xv[1] > 0.25f && xv[1] < 0.75f) {
                mask_out[s] = 1;
                any = 1;
            }
        } else if (loc_op == 5) {
            /* L6 Aero-Anchor-Swap: partner must be a closed station */
            if (xv[0] < 0.5f) {
                mask_out[s] = 1;
                any = 1;
            }
        } else {
            mask_out[s] = 1;
            any = 1;
        }
    }
    if (!any) {
        for (int s = 0; s < S; s++) {
            if (s != s1) mask_out[s] = 1;
        }
    }
}

static inline void v4_compute_ptr1_loc_logits(const ALNSActorC *actor, const ALNSObsV4 *obs,
                                              const float *ht, const float *hs, int loc_op,
                                              float out_logits[V4_MAX_STATIONS]) {
    for (int s = 0; s < V4_MAX_STATIONS; s++) out_logits[s] = V4_MASK_NEG_INF;
    if (!hs || obs->n_stations <= 0 || loc_op < 0 || loc_op >= V4_N_LOC) return;
    int S = obs->n_stations > V4_MAX_STATIONS ? V4_MAX_STATIONS : obs->n_stations;

    float q_in[V4_D_FUSE + V4_D_EMB]; /* 144 */
    memcpy(q_in, ht, sizeof(float) * V4_D_FUSE);
    memcpy(q_in + V4_D_FUSE, actor->emb_loc + loc_op * V4_D_EMB, sizeof(float) * V4_D_EMB);

    float q[V4_D_GRAPH];
    v4_linear_f(q_in, actor->ptr1_loc_q_w, actor->ptr1_loc_q_b, q, 144, V4_D_GRAPH);
    const float inv_sqrt_d = 1.0f / sqrtf((float)V4_D_GRAPH);

    for (int s = 0; s < S; s++) {
        if (!obs->mask_ptr1_loc[loc_op][s]) continue;
        float kvec[V4_D_GRAPH];
        v4_linear_nobias_f(hs + s * V4_D_GRAPH, actor->ptr1_loc_k_w, kvec, V4_D_GRAPH, V4_D_GRAPH);
        float dot = 0.0f;
        for (int d = 0; d < V4_D_GRAPH; d++) dot += q[d] * kvec[d];
        out_logits[s] = dot * inv_sqrt_d;
    }
}

static inline void v4_compute_ptr2_loc_logits(const ALNSActorC *actor, const ALNSObsV4 *obs,
                                              const float *ht, const float *hs,
                                              int loc_op, int s1,
                                              float out_logits[V4_MAX_STATIONS]) {
    for (int s = 0; s < V4_MAX_STATIONS; s++) out_logits[s] = V4_MASK_NEG_INF;
    int S = obs->n_stations > V4_MAX_STATIONS ? V4_MAX_STATIONS : obs->n_stations;
    if (!hs || S <= 1 || loc_op < 0 || loc_op >= V4_N_LOC || s1 < 0 || s1 >= S) return;

    uint8_t mask2[V4_MAX_STATIONS];
    v4_compute_ptr2_mask_from_obs(obs, loc_op, s1, mask2);

    float q_in[V4_D_FUSE + V4_D_EMB + V4_D_GRAPH]; /* 168 */
    memcpy(q_in, ht, sizeof(float) * V4_D_FUSE);
    memcpy(q_in + V4_D_FUSE, actor->emb_loc + loc_op * V4_D_EMB, sizeof(float) * V4_D_EMB);
    memcpy(q_in + V4_D_FUSE + V4_D_EMB, hs + s1 * V4_D_GRAPH, sizeof(float) * V4_D_GRAPH);

    float q[V4_D_GRAPH];
    v4_linear_f(q_in, actor->ptr2_loc_q_w, actor->ptr2_loc_q_b, q, 168, V4_D_GRAPH);
    const float inv_sqrt_d = 1.0f / sqrtf((float)V4_D_GRAPH);

    for (int s2 = 0; s2 < S; s2++) {
        if (!mask2[s2]) continue;
        float k_in[V4_D_GRAPH + V4_E_DIM]; /* 28 */
        memcpy(k_in, hs + s2 * V4_D_GRAPH, sizeof(float) * V4_D_GRAPH);
        memcpy(k_in + V4_D_GRAPH, obs->x_e + ((s1 * V4_MAX_STATIONS + s2) * V4_E_DIM),
               sizeof(float) * V4_E_DIM);
        float kvec[V4_D_GRAPH];
        v4_linear_nobias_f(k_in, actor->ptr2_loc_k_w, kvec, 28, V4_D_GRAPH);
        float dot = 0.0f;
        for (int d = 0; d < V4_D_GRAPH; d++) dot += q[d] * kvec[d];
        out_logits[s2] = dot * inv_sqrt_d;
    }
}

static inline void v4_compute_ptr1_dr_logits(const ALNSActorC *actor, const ALNSObsV4 *obs,
                                             const float *ht, const float *hs, int dest_op,
                                             float out_logits[V4_MAX_STATIONS]) {
    for (int s = 0; s < V4_MAX_STATIONS; s++) out_logits[s] = V4_MASK_NEG_INF;
    if (!hs || obs->n_stations <= 0 || dest_op < 0 || dest_op >= V4_N_DESTROY) return;
    int S = obs->n_stations > V4_MAX_STATIONS ? V4_MAX_STATIONS : obs->n_stations;

    float q_in[V4_D_FUSE + V4_D_EMB]; /* 144 */
    memcpy(q_in, ht, sizeof(float) * V4_D_FUSE);
    memcpy(q_in + V4_D_FUSE, actor->emb_destroy + dest_op * V4_D_EMB, sizeof(float) * V4_D_EMB);

    float q[V4_D_GRAPH];
    v4_linear_f(q_in, actor->ptr1_dr_q_w, actor->ptr1_dr_q_b, q, 144, V4_D_GRAPH);
    const float inv_sqrt_d = 1.0f / sqrtf((float)V4_D_GRAPH);

    for (int s = 0; s < S; s++) {
        if (!obs->mask_ptr1_dr[s]) continue;
        float kvec[V4_D_GRAPH];
        v4_linear_nobias_f(hs + s * V4_D_GRAPH, actor->ptr1_dr_k_w, kvec, V4_D_GRAPH, V4_D_GRAPH);
        float dot = 0.0f;
        for (int d = 0; d < V4_D_GRAPH; d++) dot += q[d] * kvec[d];
        out_logits[s] = dot * inv_sqrt_d;
    }
}

static inline int v4_sample_masked_cat(ALNSEngineV4 *eng, const float *logits, int n) {
    float max_l = -1.0e30f;
    int first_valid = -1;
    for (int i = 0; i < n; i++) {
        if (logits[i] > -1.0e8f) {
            if (first_valid < 0) first_valid = i;
            if (logits[i] > max_l) max_l = logits[i];
        }
    }
    if (first_valid < 0) return -1;

    float probs[V4_MAX_STATIONS];
    float sum = 0.0f;
    for (int i = 0; i < n; i++) {
        if (logits[i] > -1.0e8f) {
            probs[i] = expf(logits[i] - max_l);
            sum += probs[i];
        } else {
            probs[i] = 0.0f;
        }
    }
    if (sum <= 0.0f) return first_valid;

    float u = (float)alns_rng_dbl(eng) * sum;
    float acc = 0.0f;
    int last_valid = first_valid;
    for (int i = 0; i < n; i++) {
        if (probs[i] > 0.0f) {
            last_valid = i;
            acc += probs[i];
            if (u <= acc) return i;
        }
    }
    return last_valid;
}

static inline void v4_apply_mask_f(float *logits, const uint8_t *mask, int n) {
    int any = 0;
    for (int i = 0; i < n; i++) {
        if (mask[i]) any = 1;
        else logits[i] = V4_MASK_NEG_INF;
    }
    (void)any;
}

/* =========================================================================
 * 4. Autoregressive Pure-C Policy Sampling
 * ========================================================================= */

static void alns_actor_sample_c(ALNSEngineV4 *eng, const ALNSActorC *actor,
                                const ALNSObsV4 *obs, float beta_scale,
                                ALNSActionV4 *out_act, int *out_chosen_op_idx) {
    memset(out_act, 0, sizeof(*out_act));
    out_act->ptr_s1 = -1;
    out_act->ptr_s2 = -1;

    float ht[V4_D_FUSE];
    const float *hs = NULL;
    float scratch_hs[V4_MAX_STATIONS * V4_D_GRAPH];
    v4_encode_context(eng, actor, obs, 0, ht, &hs, scratch_hs);

    int use_beta = (beta_scale > 0.0f) && !(eng->op_mask_flags & V4_FLAG_ZERO_BETA);
    int no_dr_cond = (eng->op_mask_flags & V4_FLAG_NO_DR_COND) != 0U;

    /* 1. Mode Head */
    float l_mode[V4_N_MODES];
    v4_linear_f(ht, actor->head_mode_w, actor->head_mode_b, l_mode, V4_D_FUSE, V4_N_MODES);
    v4_apply_mask_f(l_mode, obs->mask_mode, V4_N_MODES);
    int mode = v4_sample_masked_cat(eng, l_mode, V4_N_MODES);
    if (mode < 0) mode = 1;
    out_act->mode = mode;

    if (mode == 0) {
        /* Macro-Location: L1..L7 */
        float l_loc[V4_N_LOC];
        v4_linear_f(ht, actor->head_loc_w, actor->head_loc_b, l_loc, V4_D_FUSE, V4_N_LOC);
        if (use_beta) {
            for (int i = 0; i < V4_N_LOC; i++) {
                if (obs->mask_loc[i]) l_loc[i] += beta_scale * eng->beta_res[i];
            }
        }
        v4_apply_mask_f(l_loc, obs->mask_loc, V4_N_LOC);
        int loc_op = v4_sample_masked_cat(eng, l_loc, V4_N_LOC);
        if (loc_op < 0) loc_op = 1;
        out_act->loc_op = loc_op;

        /* Station Pointers (only for L2, L3, L4, L6, L7 -> indices 1,2,3,5,6) */
        if (hs && (loc_op == 1 || loc_op == 2 || loc_op == 3 || loc_op == 5 || loc_op == 6)) {
            float l_p1[V4_MAX_STATIONS];
            v4_compute_ptr1_loc_logits(actor, obs, ht, hs, loc_op, l_p1);
            int s1 = v4_sample_masked_cat(eng, l_p1, obs->n_stations);
            out_act->ptr_s1 = s1;
            if (s1 >= 0 && (loc_op == 2 || loc_op == 5)) {
                float l_p2[V4_MAX_STATIONS];
                v4_compute_ptr2_loc_logits(actor, obs, ht, hs, loc_op, s1, l_p2);
                out_act->ptr_s2 = v4_sample_masked_cat(eng, l_p2, obs->n_stations);
            }
        }

        /* Loc-Accept Head */
        float acc_in[V4_D_FUSE + V4_D_EMB];
        float acc_h[32];
        float l_acc[V4_N_ACCEPT];
        memcpy(acc_in, ht, sizeof(float) * V4_D_FUSE);
        memcpy(acc_in + V4_D_FUSE, actor->emb_loc + loc_op * V4_D_EMB, sizeof(float) * V4_D_EMB);
        v4_linear_f(acc_in, actor->head_loc_acc_w1, actor->head_loc_acc_b1, acc_h, 144, 32);
        for (int k = 0; k < 32; k++) acc_h[k] = v4_silu_f(acc_h[k]);
        v4_linear_f(acc_h, actor->head_loc_acc_w2, actor->head_loc_acc_b2, l_acc, 32, V4_N_ACCEPT);
        v4_apply_mask_f(l_acc, obs->mask_accept, V4_N_ACCEPT);
        int acc = v4_sample_masked_cat(eng, l_acc, V4_N_ACCEPT);
        out_act->accept_op = (acc >= 0) ? acc : 0;

        if (out_chosen_op_idx) *out_chosen_op_idx = loc_op;
    } else if (mode == 1 || mode == 3) {
        /* Micro-DR (1) or Shock (3) */
        const float *em = actor->emb_mode + mode * V4_D_EMB;

        /* Destroy Head */
        float d_in[V4_D_FUSE + V4_D_EMB];
        float l_dest[V4_N_DESTROY];
        memcpy(d_in, ht, sizeof(float) * V4_D_FUSE);
        memcpy(d_in + V4_D_FUSE, em, sizeof(float) * V4_D_EMB);
        v4_linear_f(d_in, actor->head_dest_w, actor->head_dest_b, l_dest, 144, V4_N_DESTROY);
        if (use_beta) {
            for (int i = 0; i < V4_N_DESTROY; i++) {
                if (obs->mask_destroy[i]) l_dest[i] += beta_scale * eng->beta_res[7 + i];
            }
        }
        v4_apply_mask_f(l_dest, obs->mask_destroy, V4_N_DESTROY);
        int dest_op = v4_sample_masked_cat(eng, l_dest, V4_N_DESTROY);
        if (dest_op < 0) dest_op = 0;
        out_act->destroy_op = dest_op;

        /* Optional Station Pointer for D7 (6) and D8 (7) */
        if (hs && (dest_op == 6 || dest_op == 7)) {
            float l_pdr[V4_MAX_STATIONS];
            v4_compute_ptr1_dr_logits(actor, obs, ht, hs, dest_op, l_pdr);
            out_act->ptr_s1 = v4_sample_masked_cat(eng, l_pdr, obs->n_stations);
        }

        /* Repair Head | Mode, Destroy */
        const float *ed = actor->emb_destroy + dest_op * V4_D_EMB;
        float r_in[V4_D_FUSE + 2 * V4_D_EMB];
        float r_h[64];
        float l_rep[V4_N_REPAIR];
        memcpy(r_in, ht, sizeof(float) * V4_D_FUSE);
        memcpy(r_in + V4_D_FUSE, em, sizeof(float) * V4_D_EMB);
        if (no_dr_cond) {
            memset(r_in + V4_D_FUSE + V4_D_EMB, 0, sizeof(float) * V4_D_EMB);
        } else {
            memcpy(r_in + V4_D_FUSE + V4_D_EMB, ed, sizeof(float) * V4_D_EMB);
        }
        v4_linear_f(r_in, actor->head_rep_w1, actor->head_rep_b1, r_h, 160, 64);
        for (int k = 0; k < 64; k++) r_h[k] = v4_silu_f(r_h[k]);
        v4_linear_f(r_h, actor->head_rep_w2, actor->head_rep_b2, l_rep, 64, V4_N_REPAIR);
        if (use_beta) {
            for (int i = 0; i < V4_N_REPAIR; i++) {
                if (obs->mask_repair[i]) l_rep[i] += beta_scale * eng->beta_res[17 + i];
            }
        }
        v4_apply_mask_f(l_rep, obs->mask_repair, V4_N_REPAIR);
        int rep_op = v4_sample_masked_cat(eng, l_rep, V4_N_REPAIR);
        if (rep_op < 0) rep_op = 0;
        out_act->repair_op = rep_op;

        /* Intensity Head (sampled in Mode 1; fixed Q3=3 in Mode 3 Shock) */
        const float *er = actor->emb_repair + rep_op * V4_D_EMB;
        int intensity = 3;
        if (mode == 1) {
            float q_in[V4_D_FUSE + 2 * V4_D_EMB];
            float q_h[48];
            float l_int[V4_N_INTENSITY];
            memcpy(q_in, ht, sizeof(float) * V4_D_FUSE);
            memcpy(q_in + V4_D_FUSE, ed, sizeof(float) * V4_D_EMB);
            memcpy(q_in + V4_D_FUSE + V4_D_EMB, er, sizeof(float) * V4_D_EMB);
            v4_linear_f(q_in, actor->head_int_w1, actor->head_int_b1, q_h, 160, 48);
            for (int k = 0; k < 48; k++) q_h[k] = v4_silu_f(q_h[k]);
            v4_linear_f(q_h, actor->head_int_w2, actor->head_int_b2, l_int, 48, V4_N_INTENSITY);
            v4_apply_mask_f(l_int, obs->mask_intensity, V4_N_INTENSITY);
            int q_pick = v4_sample_masked_cat(eng, l_int, V4_N_INTENSITY);
            intensity = (q_pick >= 0) ? q_pick : 1;
        }
        out_act->intensity = intensity;

        /* DR-Accept Head | Mode, Destroy, Repair, Intensity */
        const float *eq = actor->emb_intensity + intensity * V4_D_EMB;
        float a_in[V4_D_FUSE + 4 * V4_D_EMB]; /* 192 */
        float a_h[48];
        float l_acc[V4_N_ACCEPT];
        memcpy(a_in, ht, sizeof(float) * V4_D_FUSE);
        memcpy(a_in + V4_D_FUSE, em, sizeof(float) * V4_D_EMB);
        memcpy(a_in + V4_D_FUSE + V4_D_EMB, ed, sizeof(float) * V4_D_EMB);
        memcpy(a_in + V4_D_FUSE + 2 * V4_D_EMB, er, sizeof(float) * V4_D_EMB);
        memcpy(a_in + V4_D_FUSE + 3 * V4_D_EMB, eq, sizeof(float) * V4_D_EMB);
        v4_linear_f(a_in, actor->head_dr_acc_w1, actor->head_dr_acc_b1, a_h, 192, 48);
        for (int k = 0; k < 48; k++) a_h[k] = v4_silu_f(a_h[k]);
        v4_linear_f(a_h, actor->head_dr_acc_w2, actor->head_dr_acc_b2, l_acc, 48, V4_N_ACCEPT);
        v4_apply_mask_f(l_acc, obs->mask_accept, V4_N_ACCEPT);
        int acc = v4_sample_masked_cat(eng, l_acc, V4_N_ACCEPT);
        out_act->accept_op = (acc >= 0) ? acc : 0;

        if (out_chosen_op_idx) {
            *out_chosen_op_idx = (mode == 3) ? 26 : (17 + rep_op);
        }
    } else {
        /* Mode 2: Intensify (terminal leaf, greedy acceptance) */
        out_act->accept_op = 0;
        if (out_chosen_op_idx) *out_chosen_op_idx = 25;
    }
}

/* =========================================================================
 * 5. Deterministic Debug Logits Export (Gate 3: C vs PyTorch < 1e-5 Parity)
 * ========================================================================= */

void alns_actor_debug_logits_c(ALNSEngineV4 *eng, const ALNSActorC *actor,
                               const ALNSObsV4 *obs, const ALNSActionV4 *given_act,
                               float *out_logits_flat) {
    if (!actor || !obs || !given_act || !out_logits_flat) return;

    float ht[V4_D_FUSE];
    const float *hs = NULL;
    float scratch_hs[V4_MAX_STATIONS * V4_D_GRAPH];
    /* Always recompute graph fresh from obs for deterministic parity tests */
    v4_encode_context(eng, actor, obs, 1, ht, &hs, scratch_hs);

    int no_dr_cond = (eng && (eng->op_mask_flags & V4_FLAG_NO_DR_COND));

    int mode = given_act->mode;
    if (mode < 0 || mode >= V4_N_MODES) mode = 0;
    int loc_op = given_act->loc_op;
    if (loc_op < 0 || loc_op >= V4_N_LOC) loc_op = 0;
    int dest_op = given_act->destroy_op;
    if (dest_op < 0 || dest_op >= V4_N_DESTROY) dest_op = 0;
    int rep_op = given_act->repair_op;
    if (rep_op < 0 || rep_op >= V4_N_REPAIR) rep_op = 0;
    int intensity = given_act->intensity;
    if (intensity < 0 || intensity >= V4_N_INTENSITY) intensity = 0;

    float *p = out_logits_flat;

    /* [0..3] mode[4] */
    v4_linear_f(ht, actor->head_mode_w, actor->head_mode_b, p, V4_D_FUSE, V4_N_MODES);
    v4_apply_mask_f(p, obs->mask_mode, V4_N_MODES);
    p += V4_N_MODES;

    /* [4..10] loc[7] */
    v4_linear_f(ht, actor->head_loc_w, actor->head_loc_b, p, V4_D_FUSE, V4_N_LOC);
    v4_apply_mask_f(p, obs->mask_loc, V4_N_LOC);
    p += V4_N_LOC;

    /* [11..14] loc_acc[4] */
    {
        float in[V4_D_FUSE + V4_D_EMB], h[32];
        memcpy(in, ht, sizeof(float) * V4_D_FUSE);
        memcpy(in + V4_D_FUSE, actor->emb_loc + loc_op * V4_D_EMB, sizeof(float) * V4_D_EMB);
        v4_linear_f(in, actor->head_loc_acc_w1, actor->head_loc_acc_b1, h, 144, 32);
        for (int k = 0; k < 32; k++) h[k] = v4_silu_f(h[k]);
        v4_linear_f(h, actor->head_loc_acc_w2, actor->head_loc_acc_b2, p, 32, V4_N_ACCEPT);
        v4_apply_mask_f(p, obs->mask_accept, V4_N_ACCEPT);
        p += V4_N_ACCEPT;
    }

    const float *em = actor->emb_mode + mode * V4_D_EMB;
    const float *ed = actor->emb_destroy + dest_op * V4_D_EMB;
    const float *er = actor->emb_repair + rep_op * V4_D_EMB;
    const float *eq = actor->emb_intensity + intensity * V4_D_EMB;

    /* [15..24] dest[10] */
    {
        float in[V4_D_FUSE + V4_D_EMB];
        memcpy(in, ht, sizeof(float) * V4_D_FUSE);
        memcpy(in + V4_D_FUSE, em, sizeof(float) * V4_D_EMB);
        v4_linear_f(in, actor->head_dest_w, actor->head_dest_b, p, 144, V4_N_DESTROY);
        v4_apply_mask_f(p, obs->mask_destroy, V4_N_DESTROY);
        p += V4_N_DESTROY;
    }

    /* [25..32] rep[8] */
    {
        float in[V4_D_FUSE + 2 * V4_D_EMB], h[64];
        memcpy(in, ht, sizeof(float) * V4_D_FUSE);
        memcpy(in + V4_D_FUSE, em, sizeof(float) * V4_D_EMB);
        if (no_dr_cond) {
            memset(in + V4_D_FUSE + V4_D_EMB, 0, sizeof(float) * V4_D_EMB);
        } else {
            memcpy(in + V4_D_FUSE + V4_D_EMB, ed, sizeof(float) * V4_D_EMB);
        }
        v4_linear_f(in, actor->head_rep_w1, actor->head_rep_b1, h, 160, 64);
        for (int k = 0; k < 64; k++) h[k] = v4_silu_f(h[k]);
        v4_linear_f(h, actor->head_rep_w2, actor->head_rep_b2, p, 64, V4_N_REPAIR);
        v4_apply_mask_f(p, obs->mask_repair, V4_N_REPAIR);
        p += V4_N_REPAIR;
    }

    /* [33..36] int[4] */
    {
        float in[V4_D_FUSE + 2 * V4_D_EMB], h[48];
        memcpy(in, ht, sizeof(float) * V4_D_FUSE);
        memcpy(in + V4_D_FUSE, ed, sizeof(float) * V4_D_EMB);
        memcpy(in + V4_D_FUSE + V4_D_EMB, er, sizeof(float) * V4_D_EMB);
        v4_linear_f(in, actor->head_int_w1, actor->head_int_b1, h, 160, 48);
        for (int k = 0; k < 48; k++) h[k] = v4_silu_f(h[k]);
        v4_linear_f(h, actor->head_int_w2, actor->head_int_b2, p, 48, V4_N_INTENSITY);
        v4_apply_mask_f(p, obs->mask_intensity, V4_N_INTENSITY);
        p += V4_N_INTENSITY;
    }

    /* [37..40] dr_acc[4] */
    {
        float in[V4_D_FUSE + 4 * V4_D_EMB], h[48];
        memcpy(in, ht, sizeof(float) * V4_D_FUSE);
        memcpy(in + V4_D_FUSE, em, sizeof(float) * V4_D_EMB);
        memcpy(in + V4_D_FUSE + V4_D_EMB, ed, sizeof(float) * V4_D_EMB);
        memcpy(in + V4_D_FUSE + 2 * V4_D_EMB, er, sizeof(float) * V4_D_EMB);
        memcpy(in + V4_D_FUSE + 3 * V4_D_EMB, eq, sizeof(float) * V4_D_EMB);
        v4_linear_f(in, actor->head_dr_acc_w1, actor->head_dr_acc_b1, h, 192, 48);
        for (int k = 0; k < 48; k++) h[k] = v4_silu_f(h[k]);
        v4_linear_f(h, actor->head_dr_acc_w2, actor->head_dr_acc_b2, p, 48, V4_N_ACCEPT);
        v4_apply_mask_f(p, obs->mask_accept, V4_N_ACCEPT);
        p += V4_N_ACCEPT;
    }

    /* [41..64] ptr1_loc[24] */
    v4_compute_ptr1_loc_logits(actor, obs, ht, hs, loc_op, p);
    p += V4_MAX_STATIONS;

    /* [65..88] ptr2_loc[24] */
    v4_compute_ptr2_loc_logits(actor, obs, ht, hs, loc_op, given_act->ptr_s1, p);
    p += V4_MAX_STATIONS;

    /* [89..112] ptr1_dr[24] */
    v4_compute_ptr1_dr_logits(actor, obs, ht, hs, dest_op, p);
}

#endif /* ALNS_ACTOR_C_H */
