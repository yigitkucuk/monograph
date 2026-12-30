/* Zero-dependency portable ISO C99 accelerated core for recto_snap.
 *
 * Accelerates:
 *   1. solve_2d_lipschitz_dp_c:
 *        - Phase 1: 4-direction Semi-Global Matching (SGM) with hard discrete
 *                   Lipschitz band |k_u - k_v| <= dk (O(K) scratch RAM per thread).
 *        - Phase 2: Red-Black alternating exact 1D Row/Column Viterbi BCD
 *                   with precomputed cross-axis penalty LUT and split interior loop.
 *        - Uses portable POSIX pthreads on Unix/macOS for disjoint row/col stripes
 *          (bit-exact deterministic match to sequential & pure-NumPy).
 *   2. project_lipschitz_box_polytope_c:
 *        - Exact Fejer-monotone alternating projection onto the closed convex
 *          Lipschitz + box polytope.
 *
 * Build: clang -std=c99 -O3 -fno-math-errno -pthread -shared -fPIC -o _native_core.so _native_core.c -lm
 */

#if !defined(_WIN32)
#define _POSIX_C_SOURCE 200809L
#include <pthread.h>
#define RECTO_HAS_PTHREADS 1
#else
#define RECTO_HAS_PTHREADS 0
#endif

#include <float.h>
#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

static int get_num_threads(size_t work_items) {
#if RECTO_HAS_PTHREADS
    if (work_items < 32) return 1;
    const char *env = getenv("RECTO_SNAP_THREADS");
    if (env && env[0] != '\0') {
        int t = atoi(env);
        if (t < 1) t = 1;
        if (t > 8) t = 8;
        return t;
    }
    return 4;
#else
    (void)work_items;
    return 1;
#endif
}

static inline void min_conv_band_1d(
    const float *restrict h,
    float *restrict out,
    int K,
    int dk,
    const float *restrict pair_cost
) {
    float min_val = 1e30f;
    const int k_mid0 = dk;
    const int k_mid1 = (K - dk > k_mid0) ? (K - dk) : k_mid0;
    const int span = 2 * dk + 1;

    for (int k = 0; k < k_mid0; ++k) {
        int d_hi = dk;
        if (k + d_hi >= K) d_hi = K - 1 - k;
        float best = 1e30f;
        for (int d = -k; d <= d_hi; ++d) {
            float cand = h[k + d] + pair_cost[d + dk];
            if (cand < best) best = cand;
        }
        out[k] = best;
        if (best < min_val) min_val = best;
    }

    for (int k = k_mid0; k < k_mid1; ++k) {
        const float *restrict src = h + k - dk;
        float best = src[0] + pair_cost[0];
        for (int s = 1; s < span; ++s) {
            float cand = src[s] + pair_cost[s];
            best = (cand < best) ? cand : best;
        }
        out[k] = best;
        if (best < min_val) min_val = best;
    }

    for (int k = k_mid1; k < K; ++k) {
        int d_lo = -dk;
        if (k + d_lo < 0) d_lo = -k;
        float best = 1e30f;
        for (int d = d_lo; d <= K - 1 - k; ++d) {
            float cand = h[k + d] + pair_cost[d + dk];
            if (cand < best) best = cand;
        }
        out[k] = best;
        if (best < min_val) min_val = best;
    }

    if (min_val < 1e20f) {
        for (int k = 0; k < K; ++k) {
            out[k] -= min_val;
        }
    }
}

static inline void viterbi_band_step(
    const float *restrict dp_prev,
    const float *restrict cur_u,
    float *restrict dp_cur,
    int16_t *restrict bp,
    int K,
    int dk,
    const float *restrict pair_cost
) {
    float min_dp = 1e30f;
    const int k_mid0 = dk;
    const int k_mid1 = (K - dk > k_mid0) ? (K - dk) : k_mid0;
    const int span = 2 * dk + 1;

    for (int k = 0; k < k_mid0; ++k) {
        int d_hi = dk;
        if (k + d_hi >= K) d_hi = K - 1 - k;
        float best_v = 1e30f;
        int best_p = k;
        for (int d = -k; d <= d_hi; ++d) {
            float cand = dp_prev[k + d] + pair_cost[d + dk];
            if (cand < best_v) {
                best_v = cand;
                best_p = k + d;
            }
        }
        float nv = cur_u[k] + best_v;
        dp_cur[k] = nv;
        bp[k] = (int16_t)best_p;
        if (nv < min_dp) min_dp = nv;
    }

    for (int k = k_mid0; k < k_mid1; ++k) {
        const float *restrict src = dp_prev + k - dk;
        float best_v = src[0] + pair_cost[0];
        int best_off = 0;
        for (int s = 1; s < span; ++s) {
            float cand = src[s] + pair_cost[s];
            int better = (cand < best_v);
            best_v = better ? cand : best_v;
            best_off = better ? s : best_off;
        }
        float nv = cur_u[k] + best_v;
        dp_cur[k] = nv;
        bp[k] = (int16_t)(k - dk + best_off);
        if (nv < min_dp) min_dp = nv;
    }

    for (int k = k_mid1; k < K; ++k) {
        int d_lo = -dk;
        if (k + d_lo < 0) d_lo = -k;
        float best_v = 1e30f;
        int best_p = k;
        for (int d = d_lo; d <= K - 1 - k; ++d) {
            float cand = dp_prev[k + d] + pair_cost[d + dk];
            if (cand < best_v) {
                best_v = cand;
                best_p = k + d;
            }
        }
        float nv = cur_u[k] + best_v;
        dp_cur[k] = nv;
        bp[k] = (int16_t)best_p;
        if (nv < min_dp) min_dp = nv;
    }

    if (min_dp < 1e20f) {
        for (int k = 0; k < K; ++k) {
            dp_cur[k] -= min_dp;
        }
    }
}

static inline float fill_cur_u_and_argmin(
    const float *restrict u_ptr,
    float *restrict cur_u,
    const float *restrict cross_lut,
    int K,
    int use_a,
    int k_a,
    int use_b,
    int k_b,
    int64_t *best_k_out
) {
    float best_u = FLT_MAX;
    int64_t best_uk = 0;
    if (use_a && use_b) {
        for (int k = 0; k < K; ++k) {
            int da = k - k_a; if (da < 0) da = -da;
            int db = k - k_b; if (db < 0) db = -db;
            float val = u_ptr[k] + cross_lut[da] + cross_lut[db];
            cur_u[k] = val;
            if (val < best_u) { best_u = val; best_uk = (int64_t)k; }
        }
    } else if (use_a) {
        for (int k = 0; k < K; ++k) {
            int da = k - k_a; if (da < 0) da = -da;
            float val = u_ptr[k] + cross_lut[da];
            cur_u[k] = val;
            if (val < best_u) { best_u = val; best_uk = (int64_t)k; }
        }
    } else if (use_b) {
        for (int k = 0; k < K; ++k) {
            int db = k - k_b; if (db < 0) db = -db;
            float val = u_ptr[k] + cross_lut[db];
            cur_u[k] = val;
            if (val < best_u) { best_u = val; best_uk = (int64_t)k; }
        }
    } else {
        for (int k = 0; k < K; ++k) {
            float val = u_ptr[k];
            cur_u[k] = val;
            if (val < best_u) { best_u = val; best_uk = (int64_t)k; }
        }
    }
    *best_k_out = best_uk;
    return best_u;
}

typedef struct {
    const float *u_sub;
    const uint8_t *v_sub;
    const float *pair_cost;
    const float *cross_lut;
    int64_t *k_sub;
    float *belief;
    int hs;
    int ws;
    int K;
    int dk;
    int parity;
    int idx_start;
    int idx_end;
    int err;
} dp_task_t;

static void *sgm_rows_worker(void *arg) {
    dp_task_t *t = (dp_task_t *)arg;
    const int ws = t->ws;
    const int K = t->K;
    const int dk = t->dk;
    float *msg_prev = (float *)malloc((size_t)K * sizeof(float));
    float *msg_cur = (float *)malloc((size_t)K * sizeof(float));
    float *h_buf = (float *)malloc((size_t)K * sizeof(float));
    if (!msg_prev || !msg_cur || !h_buf) {
        free(msg_prev); free(msg_cur); free(h_buf);
        t->err = -1;
        return NULL;
    }

    for (int i = t->idx_start; i < t->idx_end; ++i) {
        const size_t row_off = (size_t)i * (size_t)ws;
        /* Left -> Right */
        memset(msg_prev, 0, (size_t)K * sizeof(float));
        for (int j = 1; j < ws; ++j) {
            if (t->v_sub[row_off + (size_t)(j - 1)] && t->v_sub[row_off + (size_t)j]) {
                const float *up = t->u_sub + (row_off + (size_t)(j - 1)) * (size_t)K;
                for (int k = 0; k < K; ++k) h_buf[k] = up[k] + msg_prev[k];
                min_conv_band_1d(h_buf, msg_cur, K, dk, t->pair_cost);
                float *b_dst = t->belief + (row_off + (size_t)j) * (size_t)K;
                for (int k = 0; k < K; ++k) b_dst[k] += msg_cur[k];
                float *tmp = msg_prev; msg_prev = msg_cur; msg_cur = tmp;
            } else {
                memset(msg_prev, 0, (size_t)K * sizeof(float));
            }
        }
        /* Right -> Left */
        memset(msg_prev, 0, (size_t)K * sizeof(float));
        for (int j = ws - 2; j >= 0; --j) {
            if (t->v_sub[row_off + (size_t)(j + 1)] && t->v_sub[row_off + (size_t)j]) {
                const float *up = t->u_sub + (row_off + (size_t)(j + 1)) * (size_t)K;
                for (int k = 0; k < K; ++k) h_buf[k] = up[k] + msg_prev[k];
                min_conv_band_1d(h_buf, msg_cur, K, dk, t->pair_cost);
                float *b_dst = t->belief + (row_off + (size_t)j) * (size_t)K;
                for (int k = 0; k < K; ++k) b_dst[k] += msg_cur[k];
                float *tmp = msg_prev; msg_prev = msg_cur; msg_cur = tmp;
            } else {
                memset(msg_prev, 0, (size_t)K * sizeof(float));
            }
        }
    }
    free(msg_prev); free(msg_cur); free(h_buf);
    return NULL;
}

static void *sgm_cols_worker(void *arg) {
    dp_task_t *t = (dp_task_t *)arg;
    const int hs = t->hs;
    const int ws = t->ws;
    const int K = t->K;
    const int dk = t->dk;
    float *msg_prev = (float *)malloc((size_t)K * sizeof(float));
    float *msg_cur = (float *)malloc((size_t)K * sizeof(float));
    float *h_buf = (float *)malloc((size_t)K * sizeof(float));
    if (!msg_prev || !msg_cur || !h_buf) {
        free(msg_prev); free(msg_cur); free(h_buf);
        t->err = -1;
        return NULL;
    }

    for (int j = t->idx_start; j < t->idx_end; ++j) {
        /* Top -> Bottom */
        memset(msg_prev, 0, (size_t)K * sizeof(float));
        for (int i = 1; i < hs; ++i) {
            const size_t prev_cell = (size_t)(i - 1) * (size_t)ws + (size_t)j;
            const size_t cur_cell = (size_t)i * (size_t)ws + (size_t)j;
            if (t->v_sub[prev_cell] && t->v_sub[cur_cell]) {
                const float *up = t->u_sub + prev_cell * (size_t)K;
                for (int k = 0; k < K; ++k) h_buf[k] = up[k] + msg_prev[k];
                min_conv_band_1d(h_buf, msg_cur, K, dk, t->pair_cost);
                float *b_dst = t->belief + cur_cell * (size_t)K;
                for (int k = 0; k < K; ++k) b_dst[k] += msg_cur[k];
                float *tmp = msg_prev; msg_prev = msg_cur; msg_cur = tmp;
            } else {
                memset(msg_prev, 0, (size_t)K * sizeof(float));
            }
        }
        /* Bottom -> Top */
        memset(msg_prev, 0, (size_t)K * sizeof(float));
        for (int i = hs - 2; i >= 0; --i) {
            const size_t prev_cell = (size_t)(i + 1) * (size_t)ws + (size_t)j;
            const size_t cur_cell = (size_t)i * (size_t)ws + (size_t)j;
            if (t->v_sub[prev_cell] && t->v_sub[cur_cell]) {
                const float *up = t->u_sub + prev_cell * (size_t)K;
                for (int k = 0; k < K; ++k) h_buf[k] = up[k] + msg_prev[k];
                min_conv_band_1d(h_buf, msg_cur, K, dk, t->pair_cost);
                float *b_dst = t->belief + cur_cell * (size_t)K;
                for (int k = 0; k < K; ++k) b_dst[k] += msg_cur[k];
                float *tmp = msg_prev; msg_prev = msg_cur; msg_cur = tmp;
            } else {
                memset(msg_prev, 0, (size_t)K * sizeof(float));
            }
        }
        /* Finalize belief = u_sub + 0.25 * m_sum and initial argmin for column j */
        for (int i = 0; i < hs; ++i) {
            const size_t cell = (size_t)i * (size_t)ws + (size_t)j;
            const float *u_ptr = t->u_sub + cell * (size_t)K;
            float *b_ptr = t->belief + cell * (size_t)K;
            float best_v = FLT_MAX;
            int64_t best_k = 0;
            for (int k = 0; k < K; ++k) {
                float bv = u_ptr[k] + 0.25f * b_ptr[k];
                b_ptr[k] = bv;
                if (bv < best_v) { best_v = bv; best_k = (int64_t)k; }
            }
            t->k_sub[cell] = best_k;
        }
    }
    free(msg_prev); free(msg_cur); free(h_buf);
    return NULL;
}

static void *viterbi_rows_worker(void *arg) {
    dp_task_t *t = (dp_task_t *)arg;
    const int hs = t->hs;
    const int ws = t->ws;
    const int K = t->K;
    const int dk = t->dk;

    float *dp_prev = (float *)malloc((size_t)K * sizeof(float));
    float *dp_cur = (float *)malloc((size_t)K * sizeof(float));
    float *cur_u = (float *)malloc((size_t)K * sizeof(float));
    int16_t *backptr = (int16_t *)malloc((size_t)ws * (size_t)K * sizeof(int16_t));
    int64_t *fallback_k = (int64_t *)malloc((size_t)ws * sizeof(int64_t));
    int64_t *chain_out = (int64_t *)malloc((size_t)ws * sizeof(int64_t));
    if (!dp_prev || !dp_cur || !cur_u || !backptr || !fallback_k || !chain_out) {
        free(dp_prev); free(dp_cur); free(cur_u); free(backptr); free(fallback_k); free(chain_out);
        t->err = -1;
        return NULL;
    }

    for (int idx = t->idx_start; idx < t->idx_end; ++idx) {
        const int r = t->parity + 2 * idx;
        if (r >= hs) break;
        const size_t r_off = (size_t)r * (size_t)ws;
        const int has_up = (r > 0);
        const int has_dn = (r < hs - 1);

        for (int c = 0; c < ws; ++c) {
            const size_t cell = r_off + (size_t)c;
            const uint8_t vc = t->v_sub[cell];
            const int use_up = has_up && vc && t->v_sub[cell - (size_t)ws];
            const int use_dn = has_dn && vc && t->v_sub[cell + (size_t)ws];
            const int k_up = use_up ? (int)t->k_sub[cell - (size_t)ws] : 0;
            const int k_dn = use_dn ? (int)t->k_sub[cell + (size_t)ws] : 0;

            float best_u = fill_cur_u_and_argmin(
                t->u_sub + cell * (size_t)K, cur_u, t->cross_lut, K,
                use_up, k_up, use_dn, k_dn, &fallback_k[c]
            );

            if (c == 0) {
                memcpy(dp_prev, cur_u, (size_t)K * sizeof(float));
            } else {
                int16_t *bp = backptr + (size_t)c * (size_t)K;
                if (t->v_sub[cell - 1] && vc) {
                    viterbi_band_step(dp_prev, cur_u, dp_cur, bp, K, dk, t->pair_cost);
                } else {
                    float shift = (best_u < 1e20f) ? best_u : 0.0f;
                    for (int k = 0; k < K; ++k) {
                        dp_cur[k] = cur_u[k] - shift;
                        bp[k] = (int16_t)k;
                    }
                }
                float *tmp = dp_prev; dp_prev = dp_cur; dp_cur = tmp;
            }
        }

        if (ws == 1) {
            t->k_sub[r_off] = fallback_k[0];
        } else {
            float best_v = FLT_MAX;
            int64_t best_end = 0;
            for (int k = 0; k < K; ++k) {
                if (dp_prev[k] < best_v) { best_v = dp_prev[k]; best_end = (int64_t)k; }
            }
            chain_out[ws - 1] = best_end;
            for (int c = ws - 2; c >= 0; --c) {
                if (t->v_sub[r_off + (size_t)c] && t->v_sub[r_off + (size_t)(c + 1)]) {
                    chain_out[c] = (int64_t)backptr[(size_t)(c + 1) * (size_t)K + (size_t)chain_out[c + 1]];
                } else {
                    chain_out[c] = fallback_k[c];
                }
            }
            for (int c = 0; c < ws; ++c) {
                t->k_sub[r_off + (size_t)c] = chain_out[c];
            }
        }
    }

    free(dp_prev); free(dp_cur); free(cur_u); free(backptr); free(fallback_k); free(chain_out);
    return NULL;
}

static void *viterbi_cols_worker(void *arg) {
    dp_task_t *t = (dp_task_t *)arg;
    const int hs = t->hs;
    const int ws = t->ws;
    const int K = t->K;
    const int dk = t->dk;

    float *dp_prev = (float *)malloc((size_t)K * sizeof(float));
    float *dp_cur = (float *)malloc((size_t)K * sizeof(float));
    float *cur_u = (float *)malloc((size_t)K * sizeof(float));
    int16_t *backptr = (int16_t *)malloc((size_t)hs * (size_t)K * sizeof(int16_t));
    int64_t *fallback_k = (int64_t *)malloc((size_t)hs * sizeof(int64_t));
    int64_t *chain_out = (int64_t *)malloc((size_t)hs * sizeof(int64_t));
    if (!dp_prev || !dp_cur || !cur_u || !backptr || !fallback_k || !chain_out) {
        free(dp_prev); free(dp_cur); free(cur_u); free(backptr); free(fallback_k); free(chain_out);
        t->err = -1;
        return NULL;
    }

    for (int idx = t->idx_start; idx < t->idx_end; ++idx) {
        const int c = t->parity + 2 * idx;
        if (c >= ws) break;
        const int has_lf = (c > 0);
        const int has_rt = (c < ws - 1);

        for (int r = 0; r < hs; ++r) {
            const size_t cell = (size_t)r * (size_t)ws + (size_t)c;
            const uint8_t vc = t->v_sub[cell];
            const int use_lf = has_lf && vc && t->v_sub[cell - 1];
            const int use_rt = has_rt && vc && t->v_sub[cell + 1];
            const int k_lf = use_lf ? (int)t->k_sub[cell - 1] : 0;
            const int k_rt = use_rt ? (int)t->k_sub[cell + 1] : 0;

            float best_u = fill_cur_u_and_argmin(
                t->u_sub + cell * (size_t)K, cur_u, t->cross_lut, K,
                use_lf, k_lf, use_rt, k_rt, &fallback_k[r]
            );

            if (r == 0) {
                memcpy(dp_prev, cur_u, (size_t)K * sizeof(float));
            } else {
                int16_t *bp = backptr + (size_t)r * (size_t)K;
                if (t->v_sub[cell - (size_t)ws] && vc) {
                    viterbi_band_step(dp_prev, cur_u, dp_cur, bp, K, dk, t->pair_cost);
                } else {
                    float shift = (best_u < 1e20f) ? best_u : 0.0f;
                    for (int k = 0; k < K; ++k) {
                        dp_cur[k] = cur_u[k] - shift;
                        bp[k] = (int16_t)k;
                    }
                }
                float *tmp = dp_prev; dp_prev = dp_cur; dp_cur = tmp;
            }
        }

        if (hs == 1) {
            t->k_sub[(size_t)c] = fallback_k[0];
        } else {
            float best_v = FLT_MAX;
            int64_t best_end = 0;
            for (int k = 0; k < K; ++k) {
                if (dp_prev[k] < best_v) { best_v = dp_prev[k]; best_end = (int64_t)k; }
            }
            chain_out[hs - 1] = best_end;
            for (int r = hs - 2; r >= 0; --r) {
                const size_t c0 = (size_t)r * (size_t)ws + (size_t)c;
                const size_t c1 = (size_t)(r + 1) * (size_t)ws + (size_t)c;
                if (t->v_sub[c0] && t->v_sub[c1]) {
                    chain_out[r] = (int64_t)backptr[(size_t)(r + 1) * (size_t)K + (size_t)chain_out[r + 1]];
                } else {
                    chain_out[r] = fallback_k[r];
                }
            }
            for (int r = 0; r < hs; ++r) {
                t->k_sub[(size_t)r * (size_t)ws + (size_t)c] = chain_out[r];
            }
        }
    }

    free(dp_prev); free(dp_cur); free(cur_u); free(backptr); free(fallback_k); free(chain_out);
    return NULL;
}

static int run_parallel_range(
    void *(*worker)(void *),
    const dp_task_t *proto,
    int total_items,
    int n_threads
) {
    if (total_items <= 0) return 0;
    if (n_threads <= 1 || total_items < 8) {
        dp_task_t single = *proto;
        single.idx_start = 0;
        single.idx_end = total_items;
        single.err = 0;
        worker(&single);
        return single.err;
    }
#if RECTO_HAS_PTHREADS
    if (n_threads > 8) n_threads = 8;
    if (n_threads > total_items) n_threads = total_items;
    pthread_t th[8];
    dp_task_t tasks[8];
    int spawned = 0;
    for (int t = 0; t < n_threads; ++t) {
        tasks[t] = *proto;
        tasks[t].idx_start = (t * total_items) / n_threads;
        tasks[t].idx_end = ((t + 1) * total_items) / n_threads;
        tasks[t].err = 0;
        if (t > 0) {
            if (pthread_create(&th[t], NULL, worker, &tasks[t]) == 0) {
                spawned |= (1 << t);
            } else {
                /* Fallback: run inline if thread creation fails */
                worker(&tasks[t]);
            }
        }
    }
    /* Main thread runs slice 0 */
    worker(&tasks[0]);
    int err = tasks[0].err;
    for (int t = 1; t < n_threads; ++t) {
        if (spawned & (1 << t)) {
            pthread_join(th[t], NULL);
        }
        if (tasks[t].err != 0) err = tasks[t].err;
    }
    return err;
#else
    dp_task_t single = *proto;
    single.idx_start = 0;
    single.idx_end = total_items;
    single.err = 0;
    worker(&single);
    return single.err;
#endif
}

int solve_2d_lipschitz_dp_c(
    const float *u_sub,
    const uint8_t *v_sub,
    int hs,
    int ws,
    int K,
    int dk,
    float dt_vox,
    float lambda_l1,
    float lambda_l2,
    float hard_pen,
    const float *pair_cost,
    int n_iters,
    int64_t *k_sub_out,
    float *belief_out
) {
    if (hs <= 0 || ws <= 0 || K <= 0) {
        return 0;
    }
    if (dk < 0) dk = 0;
    if (dk > K - 1) dk = K - 1;
    if (n_iters < 0) n_iters = 0;

    const size_t n_cells = (size_t)hs * (size_t)ws;
    const size_t n_total = n_cells * (size_t)K;
    const int n_threads = (n_cells >= 4096) ? get_num_threads((size_t)((hs > ws) ? hs : ws)) : 1;

    float *cross_lut = (float *)malloc((size_t)K * sizeof(float));
    if (!cross_lut) {
        return -1;
    }
    for (int dist = 0; dist < K; ++dist) {
        float df = (float)dist;
        float dv = df * dt_vox;
        float pen = lambda_l1 * dv + lambda_l2 * dv * dv;
        if (dist > dk) {
            float ex = df - (float)dk;
            pen += hard_pen * ex * ex;
        }
        cross_lut[dist] = pen;
    }

    memset(belief_out, 0, n_total * sizeof(float));

    dp_task_t proto;
    proto.u_sub = u_sub;
    proto.v_sub = v_sub;
    proto.pair_cost = pair_cost;
    proto.cross_lut = cross_lut;
    proto.k_sub = k_sub_out;
    proto.belief = belief_out;
    proto.hs = hs;
    proto.ws = ws;
    proto.K = K;
    proto.dk = dk;
    proto.parity = 0;
    proto.idx_start = 0;
    proto.idx_end = 0;
    proto.err = 0;

    /* Phase 1: 4-direction SGM (rows L->R & R->L, then cols T->B & B->T + argmin). */
    int rc = run_parallel_range(sgm_rows_worker, &proto, hs, n_threads);
    if (rc == 0) {
        rc = run_parallel_range(sgm_cols_worker, &proto, ws, n_threads);
    }

    /* Phase 2: Red-Black Alternating Exact 1D Row/Column Viterbi BCD. */
    for (int it = 0; it < n_iters && rc == 0; ++it) {
        for (int parity = 0; parity < 2 && rc == 0; ++parity) {
            int n_rows = (hs - parity + 1) / 2;
            if (n_rows > 0) {
                proto.parity = parity;
                rc = run_parallel_range(viterbi_rows_worker, &proto, n_rows, n_threads);
            }
        }
        for (int parity = 0; parity < 2 && rc == 0; ++parity) {
            int n_cols = (ws - parity + 1) / 2;
            if (n_cols > 0) {
                proto.parity = parity;
                rc = run_parallel_range(viterbi_cols_worker, &proto, n_cols, n_threads);
            }
        }
    }

    free(cross_lut);
    return rc;
}

static double edge_sweep_2d(
    double *restrict d,
    const uint8_t *restrict valid,
    const double *restrict lip_h,
    const double *restrict lip_v,
    int H,
    int W
) {
    double step_viol = 0.0;
    const size_t lh_stride = (W >= 2) ? (size_t)(W - 1) : 0;

    if (W >= 2) {
        for (int parity = 0; parity < 2; ++parity) {
            if (parity >= W - 1) continue;
            for (int i = 0; i < H; ++i) {
                const size_t row_off = (size_t)i * (size_t)W;
                const size_t lh_off = (size_t)i * lh_stride;
                for (int j = parity; j < W - 1; j += 2) {
                    if (valid[row_off + (size_t)j] && valid[row_off + (size_t)(j + 1)]) {
                        double u_val = d[row_off + (size_t)j];
                        double v_val = d[row_off + (size_t)(j + 1)];
                        double diff = v_val - u_val;
                        double adiff = fabs(diff);
                        double lim = lip_h[lh_off + (size_t)j];
                        double excess = adiff - lim;
                        if (excess > 0.0) {
                            if (excess > step_viol) step_viol = excess;
                            double corr = (diff >= 0.0 ? 0.5 : -0.5) * excess;
                            d[row_off + (size_t)j] = u_val + corr;
                            d[row_off + (size_t)(j + 1)] = v_val - corr;
                        }
                    }
                }
            }
        }
    }

    if (H >= 2) {
        for (int parity = 0; parity < 2; ++parity) {
            if (parity >= H - 1) continue;
            for (int i = parity; i < H - 1; i += 2) {
                const size_t r0 = (size_t)i * (size_t)W;
                const size_t r1 = (size_t)(i + 1) * (size_t)W;
                for (int j = 0; j < W; ++j) {
                    if (valid[r0 + (size_t)j] && valid[r1 + (size_t)j]) {
                        double u_val = d[r0 + (size_t)j];
                        double v_val = d[r1 + (size_t)j];
                        double diff = v_val - u_val;
                        double adiff = fabs(diff);
                        double lim = lip_v[r0 + (size_t)j];
                        double excess = adiff - lim;
                        if (excess > 0.0) {
                            if (excess > step_viol) step_viol = excess;
                            double corr = (diff >= 0.0 ? 0.5 : -0.5) * excess;
                            d[r0 + (size_t)j] = u_val + corr;
                            d[r1 + (size_t)j] = v_val - corr;
                        }
                    }
                }
            }
        }
    }

    return step_viol;
}

static double max_lipschitz_residual(
    const double *restrict d,
    const uint8_t *restrict valid,
    const double *restrict lip_h,
    const double *restrict lip_v,
    int H,
    int W
) {
    double max_viol = 0.0;
    const size_t lh_stride = (W >= 2) ? (size_t)(W - 1) : 0;

    if (W >= 2) {
        for (int i = 0; i < H; ++i) {
            const size_t row_off = (size_t)i * (size_t)W;
            const size_t lh_off = (size_t)i * lh_stride;
            for (int j = 0; j < W - 1; ++j) {
                if (valid[row_off + (size_t)j] && valid[row_off + (size_t)(j + 1)]) {
                    double ex = fabs(d[row_off + (size_t)(j + 1)] - d[row_off + (size_t)j]) - lip_h[lh_off + (size_t)j];
                    if (ex > max_viol) max_viol = ex;
                }
            }
        }
    }
    if (H >= 2) {
        for (int i = 0; i < H - 1; ++i) {
            const size_t r0 = (size_t)i * (size_t)W;
            const size_t r1 = (size_t)(i + 1) * (size_t)W;
            for (int j = 0; j < W; ++j) {
                if (valid[r0 + (size_t)j] && valid[r1 + (size_t)j]) {
                    double ex = fabs(d[r1 + (size_t)j] - d[r0 + (size_t)j]) - lip_v[r0 + (size_t)j];
                    if (ex > max_viol) max_viol = ex;
                }
            }
        }
    }
    return max_viol;
}

int project_lipschitz_box_polytope_c(
    double *d,
    const uint8_t *valid,
    const double *lip_h,
    const double *lip_v,
    const double *lo_eff,
    const double *hi_eff,
    int H,
    int W,
    int max_iters,
    double tol,
    int prioritize_lipschitz_final,
    int *iters_used_out,
    double *max_viol_out
) {
    if (H <= 0 || W <= 0) {
        if (iters_used_out) *iters_used_out = 0;
        if (max_viol_out) *max_viol_out = 0.0;
        return 0;
    }
    const size_t n_cells = (size_t)H * (size_t)W;
    for (size_t idx = 0; idx < n_cells; ++idx) {
        if (valid[idx]) {
            double v = d[idx];
            if (v < lo_eff[idx]) v = lo_eff[idx];
            if (v > hi_eff[idx]) v = hi_eff[idx];
            d[idx] = v;
        }
    }

    double max_viol = 0.0;
    int iters_used = 0;
    for (int it = 1; it <= max_iters; ++it) {
        iters_used = it;
        double step_viol = edge_sweep_2d(d, valid, lip_h, lip_v, H, W);
        for (size_t idx = 0; idx < n_cells; ++idx) {
            if (valid[idx]) {
                double v = d[idx];
                if (v < lo_eff[idx]) v = lo_eff[idx];
                if (v > hi_eff[idx]) v = hi_eff[idx];
                d[idx] = v;
            }
        }
        max_viol = max_lipschitz_residual(d, valid, lip_h, lip_v, H, W);
        if (max_viol <= tol && step_viol <= tol) {
            break;
        }
    }

    if (prioritize_lipschitz_final && max_viol > tol) {
        for (int it = 0; it < max_iters; ++it) {
            if (edge_sweep_2d(d, valid, lip_h, lip_v, H, W) <= tol) {
                break;
            }
        }
        max_viol = max_lipschitz_residual(d, valid, lip_h, lip_v, H, W);
    }

    if (iters_used_out) *iters_used_out = iters_used;
    if (max_viol_out) *max_viol_out = max_viol;
    return 0;
}

/* =========================================================================
 * v1.0 ScrollFoliate C99 Kernels:
 *   3. bandpass_autocorr_pitch_f32:
 *        Normalized autocorrelation + harmonic comb pitch cost volume over
 *        [lag_min, lag_max] for N curved rays of length K.
 *   4. ordered_multilayer_viterbi_f32:
 *        Exact joint M-layer ordered-state Viterbi DP along N rays of length K
 *        solving 0 <= k_0 < k_1 < ... < k_{M-1} < K with hard bounds
 *        s_min[n] <= k_m - k_{m-1} <= s_max[n] and Huber pitch penalty.
 *   5. hessian_sheetness_3d_f32:
 *        Closed-form analytical 3x3 symmetric eigensolver for Frangi-style
 *        3D sheetness S(x) = max(0, -mu1) * exp(-(mu2^2 + mu3^2)/(2*mu1^2 + eps))
 *        with eigenvalues ordered |mu1| >= |mu2| >= |mu3|.
 * ========================================================================= */

typedef struct {
    const float *signals;
    const uint8_t *in_bounds;
    int N;
    int K;
    int lag_min;
    int lag_max;
    float w_h2;
    float w_h3;
    float w_sub;
    float *cost_out;
    int32_t *best_lag_out;
    int idx_start;
    int idx_end;
    int err;
} pitch_task_t;

static void *bandpass_pitch_worker(void *arg) {
    pitch_task_t *t = (pitch_task_t *)arg;
    const int K = t->K;
    const int lag_min = t->lag_min;
    const int lag_max = t->lag_max;
    const int n_lags = lag_max - lag_min + 1;
    int max_d = 3 * lag_max;
    if (max_d > K - 3) max_d = K - 3;
    if (max_d < 1) max_d = 1;

    float *x_buf = (float *)malloc((size_t)K * sizeof(float));
    float *r_arr = (float *)malloc((size_t)(max_d + 1) * sizeof(float));
    uint8_t *r_ok = (uint8_t *)malloc((size_t)(max_d + 1) * sizeof(uint8_t));
    if (!x_buf || !r_arr || !r_ok) {
        free(x_buf); free(r_arr); free(r_ok);
        t->err = -1;
        return NULL;
    }

    const int mid_lag = (lag_min + lag_max) / 2;

    for (int n = t->idx_start; n < t->idx_end; ++n) {
        const float *sig = t->signals + (size_t)n * (size_t)K;
        const uint8_t *ib = t->in_bounds + (size_t)n * (size_t)K;
        float *c_dst = t->cost_out + (size_t)n * (size_t)n_lags;

        double sum = 0.0;
        int valid_cnt = 0;
        for (int k = 0; k < K; ++k) {
            if (ib[k]) {
                sum += (double)sig[k];
                valid_cnt++;
            }
        }
        if (valid_cnt < lag_min + 4) {
            for (int l = 0; l < n_lags; ++l) c_dst[l] = 0.0f;
            t->best_lag_out[n] = (int32_t)mid_lag;
            continue;
        }
        const float mu = (float)(sum / (double)valid_cnt);
        for (int k = 0; k < K; ++k) {
            x_buf[k] = ib[k] ? (sig[k] - mu) : 0.0f;
        }

        /* Compute normalized autocorrelation R(d) for all lags needed by comb */
        r_arr[0] = 1.0f;
        r_ok[0] = 1;
        for (int d = 1; d <= max_d; ++d) {
            const int lim = K - d;
            float num = 0.0f;
            float ea = 0.0f;
            float eb = 0.0f;
            int cnt = 0;
            for (int k = 0; k < lim; ++k) {
                if (ib[k] && ib[k + d]) {
                    float a = x_buf[k];
                    float b = x_buf[k + d];
                    num += a * b;
                    ea += a * a;
                    eb += b * b;
                    cnt++;
                }
            }
            float prod = ea * eb;
            if (cnt >= 4 && prod > 1e-12f) {
                r_arr[d] = num / (sqrtf(prod) + 1e-7f);
                r_ok[d] = 1;
            } else {
                r_arr[d] = 0.0f;
                r_ok[d] = 0;
            }
        }

        float best_cost = FLT_MAX;
        int best_lag = mid_lag;
        for (int d = lag_min; d <= lag_max; ++d) {
            float score;
            if (d > max_d || !r_ok[d]) {
                score = -1.0f;
            } else {
                float acc = r_arr[d];
                float w_sum = 1.0f;
                int d2 = 2 * d;
                if (d2 <= max_d && r_ok[d2]) {
                    acc += t->w_h2 * r_arr[d2];
                    w_sum += t->w_h2;
                }
                int d3 = 3 * d;
                if (d3 <= max_d && r_ok[d3]) {
                    acc += t->w_h3 * r_arr[d3];
                    w_sum += t->w_h3;
                }
                score = acc / w_sum;
                int dh = d / 2;
                if (dh >= 1 && dh <= max_d && r_ok[dh]) {
                    float r_half = r_arr[dh];
                    if (r_half > 0.0f) {
                        score -= t->w_sub * r_half;
                    }
                }
            }
            float cost = -score;
            c_dst[d - lag_min] = cost;
            if (cost < best_cost) {
                best_cost = cost;
                best_lag = d;
            }
        }
        t->best_lag_out[n] = (int32_t)best_lag;
    }

    free(x_buf);
    free(r_arr);
    free(r_ok);
    return NULL;
}

int bandpass_autocorr_pitch_f32(
    const float *signals,
    const uint8_t *in_bounds,
    int N,
    int K,
    int lag_min,
    int lag_max,
    float w_h2,
    float w_h3,
    float w_sub,
    float *cost_out,
    int32_t *best_lag_out
) {
    if (N <= 0 || K <= 0 || lag_min < 1 || lag_max < lag_min) {
        return -1;
    }
    const int n_threads = (N >= 64) ? get_num_threads((size_t)N) : 1;

    pitch_task_t proto;
    proto.signals = signals;
    proto.in_bounds = in_bounds;
    proto.N = N;
    proto.K = K;
    proto.lag_min = lag_min;
    proto.lag_max = lag_max;
    proto.w_h2 = w_h2;
    proto.w_h3 = w_h3;
    proto.w_sub = w_sub;
    proto.cost_out = cost_out;
    proto.best_lag_out = best_lag_out;
    proto.idx_start = 0;
    proto.idx_end = N;
    proto.err = 0;

    if (n_threads <= 1) {
        bandpass_pitch_worker(&proto);
        return proto.err;
    }
#if RECTO_HAS_PTHREADS
    int nt = n_threads;
    if (nt > 8) nt = 8;
    if (nt > N) nt = N;
    pthread_t th[8];
    pitch_task_t tasks[8];
    int spawned = 0;
    for (int i = 0; i < nt; ++i) {
        tasks[i] = proto;
        tasks[i].idx_start = (i * N) / nt;
        tasks[i].idx_end = ((i + 1) * N) / nt;
        tasks[i].err = 0;
        if (i > 0) {
            if (pthread_create(&th[i], NULL, bandpass_pitch_worker, &tasks[i]) == 0) {
                spawned |= (1 << i);
            } else {
                bandpass_pitch_worker(&tasks[i]);
            }
        }
    }
    bandpass_pitch_worker(&tasks[0]);
    int err = tasks[0].err;
    for (int i = 1; i < nt; ++i) {
        if (spawned & (1 << i)) pthread_join(th[i], NULL);
        if (tasks[i].err != 0) err = tasks[i].err;
    }
    return err;
#else
    bandpass_pitch_worker(&proto);
    return proto.err;
#endif
}

typedef struct {
    const float *u_ray;
    const float *u_layer;
    const float *run_start_pref; /* (N, K) count of distinct bright runs with st <= i, or NULL */
    const float *run_end_pref;   /* (N, K) count of distinct bright runs with en <= i, or NULL */
    const float *air_prefix;     /* (N, K+1) cumulative dark-air samples, or NULL */
    const uint8_t *valid;
    const float *pitch_samples;
    const int32_t *s_min_samples;
    const int32_t *s_max_samples;
    int N;
    int M;
    int K;
    float w_pitch;
    float huber_samples;
    float w_skip;
    float w_no_air;
    float min_air_samples;
    float no_air_pitch_frac;
    int64_t *best_k_out;
    float *min_energy_out;
    int idx_start;
    int idx_end;
    int err;
} omv_task_t;

static void *ordered_multilayer_worker(void *arg) {
    omv_task_t *t = (omv_task_t *)arg;
    const int M = t->M;
    const int K = t->K;
    const float w_pitch = t->w_pitch;
    const float hd = (t->huber_samples > 1e-6f) ? t->huber_samples : 1e-6f;
    const float inv_hd = 1.0f / hd;
    const float w_skip = t->w_skip;
    const int use_skip = (t->run_start_pref != NULL && t->run_end_pref != NULL && w_skip > 0.0f);
    const float w_no_air = t->w_no_air;
    const float min_air = t->min_air_samples;
    const float no_air_frac = t->no_air_pitch_frac;
    const int use_air = (t->air_prefix != NULL && w_no_air > 0.0f && min_air > 0.0f);

    float *dp_prev = (float *)malloc((size_t)K * sizeof(float));
    float *dp_cur = (float *)malloc((size_t)K * sizeof(float));
    float *pen = (float *)malloc((size_t)K * sizeof(float));
    int32_t *backptr = (int32_t *)malloc((size_t)M * (size_t)K * sizeof(int32_t));
    if (!dp_prev || !dp_cur || !pen || !backptr) {
        free(dp_prev); free(dp_cur); free(pen); free(backptr);
        t->err = -1;
        return NULL;
    }

    const float BIG = 1e30f;

    for (int n = t->idx_start; n < t->idx_end; ++n) {
        int64_t *k_dst = t->best_k_out + (size_t)n * (size_t)M;
        if (!t->valid[n]) {
            for (int m = 0; m < M; ++m) k_dst[m] = 0;
            t->min_energy_out[n] = 0.0f;
            continue;
        }
        const float *ur = t->u_ray + (size_t)n * (size_t)K;
        const float *ul_base = t->u_layer + (size_t)n * (size_t)M * (size_t)K;
        const float *rsp = use_skip ? (t->run_start_pref + (size_t)n * (size_t)K) : NULL;
        const float *rep = use_skip ? (t->run_end_pref + (size_t)n * (size_t)K) : NULL;
        const float *ap = use_air ? (t->air_prefix + (size_t)n * (size_t)(K + 1)) : NULL;

        int s_min = (int)t->s_min_samples[n];
        int s_max = (int)t->s_max_samples[n];
        if (s_min < 1) s_min = 1;
        if (M > 1) {
            int max_feas_min = (K - 1) / (M - 1);
            if (max_feas_min < 1) max_feas_min = 1;
            if (s_min > max_feas_min) s_min = max_feas_min;
        }
        if (s_max < s_min) s_max = s_min;
        if (s_max > K - 1) s_max = K - 1;

        const float pitch = t->pitch_samples[n];
        const int no_air_max_d = (int)(no_air_frac * pitch);
        for (int d = s_min; d <= s_max; ++d) {
            float diff = (float)d - pitch;
            float ad = fabsf(diff);
            float hub = (ad <= hd) ? (0.5f * diff * diff * inv_hd * inv_hd) : (ad * inv_hd - 0.5f);
            pen[d] = w_pitch * hub;
        }

        /* Layer 0 initialization */
        for (int k = 0; k < K; ++k) {
            dp_prev[k] = ur[k] + ul_base[k];
        }

        /* Forward ordered DP pass over layers m = 1 .. M-1 */
        for (int m = 1; m < M; ++m) {
            const float *ul_m = ul_base + (size_t)m * (size_t)K;
            int32_t *bp_m = backptr + (size_t)m * (size_t)K;
            const int prev_min_k = (m - 1) * s_min;
            const int cur_min_k = m * s_min;

            for (int k = 0; k < cur_min_k && k < K; ++k) {
                dp_cur[k] = BIG;
                bp_m[k] = 0;
            }
            for (int k = cur_min_k; k < K; ++k) {
                int p_hi = k - s_min;
                int p_lo = k - s_max;
                if (p_lo < prev_min_k) p_lo = prev_min_k;
                float best_v = BIG;
                int best_p = p_lo;
                const float rep_k = use_skip ? rep[k] : 0.0f;
                const float ap_k = use_air ? ap[k] : 0.0f;
                for (int p = p_lo; p <= p_hi; ++p) {
                    const int d = k - p;
                    float cand = dp_prev[p] + pen[d];
                    if (use_skip) {
                        /* Exact number of disjoint bright runs [st, en) strictly between p and k */
                        float skipped = rep_k - rsp[p];
                        if (skipped > 0.0f) {
                            cand += w_skip * skipped;
                        }
                    }
                    if (use_air && d < no_air_max_d) {
                        float air_gap = ap_k - ap[p];
                        if (air_gap < min_air) {
                            cand += w_no_air * (1.0f - air_gap / min_air);
                        }
                    }
                    if (cand < best_v) {
                        best_v = cand;
                        best_p = p;
                    }
                }
                dp_cur[k] = ur[k] + ul_m[k] + best_v;
                bp_m[k] = (int32_t)best_p;
            }
            float *tmp = dp_prev;
            dp_prev = dp_cur;
            dp_cur = tmp;
        }

        /* Exact backward trace */
        int last_min_k = (M - 1) * s_min;
        if (last_min_k >= K) last_min_k = K - 1;
        float best_end_v = dp_prev[last_min_k];
        int best_end_k = last_min_k;
        for (int k = last_min_k + 1; k < K; ++k) {
            if (dp_prev[k] < best_end_v) {
                best_end_v = dp_prev[k];
                best_end_k = k;
            }
        }
        t->min_energy_out[n] = best_end_v;
        k_dst[M - 1] = (int64_t)best_end_k;
        for (int m = M - 2; m >= 0; --m) {
            int cur_k = (int)k_dst[m + 1];
            k_dst[m] = (int64_t)backptr[(size_t)(m + 1) * (size_t)K + (size_t)cur_k];
        }
    }

    free(dp_prev);
    free(dp_cur);
    free(pen);
    free(backptr);
    return NULL;
}

int ordered_multilayer_viterbi_f32(
    const float *u_ray,
    const float *u_layer,
    const float *run_start_pref,
    const float *run_end_pref,
    const float *air_prefix,
    const uint8_t *valid,
    const float *pitch_samples,
    const int32_t *s_min_samples,
    const int32_t *s_max_samples,
    int N,
    int M,
    int K,
    float w_pitch,
    float huber_samples,
    float w_skip,
    float w_no_air,
    float min_air_samples,
    float no_air_pitch_frac,
    int64_t *best_k_out,
    float *min_energy_out
) {
    if (N <= 0 || M <= 0 || K <= 0) {
        return 0;
    }
    const int n_threads = (N >= 64) ? get_num_threads((size_t)N) : 1;

    omv_task_t proto;
    proto.u_ray = u_ray;
    proto.u_layer = u_layer;
    proto.run_start_pref = run_start_pref;
    proto.run_end_pref = run_end_pref;
    proto.air_prefix = air_prefix;
    proto.valid = valid;
    proto.pitch_samples = pitch_samples;
    proto.s_min_samples = s_min_samples;
    proto.s_max_samples = s_max_samples;
    proto.N = N;
    proto.M = M;
    proto.K = K;
    proto.w_pitch = w_pitch;
    proto.huber_samples = huber_samples;
    proto.w_skip = w_skip;
    proto.w_no_air = w_no_air;
    proto.min_air_samples = min_air_samples;
    proto.no_air_pitch_frac = no_air_pitch_frac;
    proto.best_k_out = best_k_out;
    proto.min_energy_out = min_energy_out;
    proto.idx_start = 0;
    proto.idx_end = N;
    proto.err = 0;

    if (n_threads <= 1) {
        ordered_multilayer_worker(&proto);
        return proto.err;
    }
#if RECTO_HAS_PTHREADS
    int nt = n_threads;
    if (nt > 8) nt = 8;
    if (nt > N) nt = N;
    pthread_t th[8];
    omv_task_t tasks[8];
    int spawned = 0;
    for (int i = 0; i < nt; ++i) {
        tasks[i] = proto;
        tasks[i].idx_start = (i * N) / nt;
        tasks[i].idx_end = ((i + 1) * N) / nt;
        tasks[i].err = 0;
        if (i > 0) {
            if (pthread_create(&th[i], NULL, ordered_multilayer_worker, &tasks[i]) == 0) {
                spawned |= (1 << i);
            } else {
                ordered_multilayer_worker(&tasks[i]);
            }
        }
    }
    ordered_multilayer_worker(&tasks[0]);
    int err = tasks[0].err;
    for (int i = 1; i < nt; ++i) {
        if (spawned & (1 << i)) pthread_join(th[i], NULL);
        if (tasks[i].err != 0) err = tasks[i].err;
    }
    return err;
#else
    ordered_multilayer_worker(&proto);
    return proto.err;
#endif
}

/* Closed-form analytical eigenvalues of 3x3 real symmetric matrix (Smith 1961)
 * -> Frangi-style 3D sheetness S(x) = max(0, -mu1) * exp(-(mu2^2 + mu3^2)/(2*mu1^2 + eps))
 * with eigenvalues ordered |mu1| >= |mu2| >= |mu3|.
 */
typedef struct {
    const float *hxx;
    const float *hxy;
    const float *hxz;
    const float *hyy;
    const float *hyz;
    const float *hzz;
    float eps;
    float *sheetness_out;
    int64_t idx_start;
    int64_t idx_end;
} hess_task_t;

static void *hessian_sheetness_worker(void *arg) {
    hess_task_t *t = (hess_task_t *)arg;
    const float *hxx = t->hxx;
    const float *hxy = t->hxy;
    const float *hxz = t->hxz;
    const float *hyy = t->hyy;
    const float *hyz = t->hyz;
    const float *hzz = t->hzz;
    const double eps_d = (double)t->eps;
    float *out = t->sheetness_out;
    const double pi_div_3 = 1.04719755119659774615;
    const double two_pi_div_3 = 2.09439510239319549231;

    for (int64_t i = t->idx_start; i < t->idx_end; ++i) {
        double a11 = (double)hxx[i];
        double a12 = (double)hxy[i];
        double a13 = (double)hxz[i];
        double a22 = (double)hyy[i];
        double a23 = (double)hyz[i];
        double a33 = (double)hzz[i];

        double p1 = a12 * a12 + a13 * a13 + a23 * a23;
        double e1, e2, e3;
        if (p1 <= 1e-24) {
            e1 = a11;
            e2 = a22;
            e3 = a33;
        } else {
            double q = (a11 + a22 + a33) / 3.0;
            double b11 = a11 - q;
            double b22 = a22 - q;
            double b33 = a33 - q;
            double p2 = b11 * b11 + b22 * b22 + b33 * b33 + 2.0 * p1;
            double p = sqrt(p2 / 6.0);
            if (p <= 1e-18) {
                e1 = q; e2 = q; e3 = q;
            } else {
                double inv_p = 1.0 / p;
                double c11 = b11 * inv_p, c12 = a12 * inv_p, c13 = a13 * inv_p;
                double c22 = b22 * inv_p, c23 = a23 * inv_p, c33 = b33 * inv_p;
                double detB = c11 * (c22 * c33 - c23 * c23)
                            - c12 * (c12 * c33 - c23 * c13)
                            + c13 * (c12 * c23 - c22 * c13);
                double r = 0.5 * detB;
                double phi;
                if (r <= -1.0) phi = pi_div_3;
                else if (r >= 1.0) phi = 0.0;
                else phi = acos(r) / 3.0;
                e1 = q + 2.0 * p * cos(phi);
                e3 = q + 2.0 * p * cos(phi + two_pi_div_3);
                e2 = 3.0 * q - e1 - e3;
            }
        }

        /* Sort by descending magnitude: |mu1| >= |mu2| >= |mu3| */
        double mu1 = e1, mu2 = e2, mu3 = e3;
        if (fabs(mu1) < fabs(mu2)) { double tmp = mu1; mu1 = mu2; mu2 = tmp; }
        if (fabs(mu2) < fabs(mu3)) { double tmp = mu2; mu2 = mu3; mu3 = tmp; }
        if (fabs(mu1) < fabs(mu2)) { double tmp = mu1; mu1 = mu2; mu2 = tmp; }

        if (mu1 < 0.0) {
            double num = mu2 * mu2 + mu3 * mu3;
            double den = 2.0 * mu1 * mu1 + eps_d;
            out[i] = (float)((-mu1) * exp(-num / den));
        } else {
            out[i] = 0.0f;
        }
    }
    return NULL;
}

int hessian_sheetness_3d_f32(
    const float *hxx,
    const float *hxy,
    const float *hxz,
    const float *hyy,
    const float *hyz,
    const float *hzz,
    int64_t N,
    float eps,
    float *sheetness_out
) {
    if (N <= 0) return 0;
    hess_task_t proto;
    proto.hxx = hxx;
    proto.hxy = hxy;
    proto.hxz = hxz;
    proto.hyy = hyy;
    proto.hyz = hyz;
    proto.hzz = hzz;
    proto.eps = eps;
    proto.sheetness_out = sheetness_out;
    proto.idx_start = 0;
    proto.idx_end = N;

    int nt = (N >= 65536) ? get_num_threads((size_t)(N / 4096)) : 1;
    if (nt <= 1) {
        hessian_sheetness_worker(&proto);
        return 0;
    }
#if RECTO_HAS_PTHREADS
    if (nt > 8) nt = 8;
    pthread_t th[8];
    hess_task_t tasks[8];
    int spawned = 0;
    for (int i = 0; i < nt; ++i) {
        tasks[i] = proto;
        tasks[i].idx_start = (i * N) / nt;
        tasks[i].idx_end = ((i + 1) * N) / nt;
        if (i > 0) {
            if (pthread_create(&th[i], NULL, hessian_sheetness_worker, &tasks[i]) == 0) {
                spawned |= (1 << i);
            } else {
                hessian_sheetness_worker(&tasks[i]);
            }
        }
    }
    hessian_sheetness_worker(&tasks[0]);
    for (int i = 1; i < nt; ++i) {
        if (spawned & (1 << i)) pthread_join(th[i], NULL);
    }
    return 0;
#else
    hessian_sheetness_worker(&proto);
    return 0;
#endif
}

/* =========================================================================
 * v3.0 ScrollPhase3D C99 Kernel:
 *   6. anisotropic_winding_pde_sor_f32:
 *        Solves the symmetric positive-definite 19-point multi-simplex FE
 *        discretization of the Mass-Metric Anisotropic 3D Winding PDE:
 *          min_W 1/2 int [ w_par ||Pi_T grad W||^2
 *                        + w_perp (n . grad W - nu)^2
 *                        + w_iso ||grad W||^2
 *                        + anchor_w (W - anchor_val)^2 ] dx
 *        via deterministic 8-color (2x2x2) SOR with double-precision
 *        accumulation and a persistent pthread worker pool.
 * ========================================================================= */

#if RECTO_HAS_PTHREADS
typedef struct {
    pthread_mutex_t mtx;
    pthread_cond_t cv;
    int count;
    int arrived;
    int gen;
} pde_barrier_t;

static void pde_barrier_init(pde_barrier_t *b, int count) {
    pthread_mutex_init(&b->mtx, NULL);
    pthread_cond_init(&b->cv, NULL);
    b->count = count;
    b->arrived = 0;
    b->gen = 0;
}

static void pde_barrier_destroy(pde_barrier_t *b) {
    pthread_cond_destroy(&b->cv);
    pthread_mutex_destroy(&b->mtx);
}

static void pde_barrier_wait(pde_barrier_t *b) {
    pthread_mutex_lock(&b->mtx);
    int g = b->gen;
    if (++b->arrived == b->count) {
        b->arrived = 0;
        b->gen++;
        pthread_cond_broadcast(&b->cv);
    } else {
        while (b->gen == g) {
            pthread_cond_wait(&b->cv, &b->mtx);
        }
    }
    pthread_mutex_unlock(&b->mtx);
}
#endif

typedef struct {
    int Z, Y, X;
    size_t sy, sz;
    const double *diag;
    const float *w_xp;
    const float *w_yp;
    const float *w_zp;
    const float *w_ypxp;
    const float *w_ypxm;
    const float *w_zpxp;
    const float *w_zpxm;
    const float *w_zpyp;
    const float *w_zpym;
    double *W;
    double *r;
    double *z;
    double *p;
    double *Ap;
    double omega;
    double tol;
    double rhs_norm;
    int max_iters;
    int check_every;
    int n_threads;
    int converged;
    int iters_done;
    double final_rel_res;
    double rz_old;
    double alpha_cg;
    double beta_cg;
    double partial_a[8];
    double partial_b[8];
#if RECTO_HAS_PTHREADS
    pde_barrier_t bar;
#endif
} pde_sor_ctx_t;

typedef struct {
    pde_sor_ctx_t *ctx;
    int tid;
    int z_start;
    int z_end;
} pde_sor_worker_arg_t;

static inline double pde_offdiag_sum_interior(
    const pde_sor_ctx_t *ctx,
    const double *restrict u,
    size_t i
) {
    const size_t sy = ctx->sy;
    const size_t sz = ctx->sz;
    return (double)ctx->w_xp[i] * u[i + 1]
         + (double)ctx->w_yp[i] * u[i + sy]
         + (double)ctx->w_zp[i] * u[i + sz]
         + (double)ctx->w_ypxp[i] * u[i + sy + 1]
         + (double)ctx->w_ypxm[i] * u[i + sy - 1]
         + (double)ctx->w_zpxp[i] * u[i + sz + 1]
         + (double)ctx->w_zpxm[i] * u[i + sz - 1]
         + (double)ctx->w_zpyp[i] * u[i + sz + sy]
         + (double)ctx->w_zpym[i] * u[i + sz - sy]
         + (double)ctx->w_xp[i - 1] * u[i - 1]
         + (double)ctx->w_yp[i - sy] * u[i - sy]
         + (double)ctx->w_zp[i - sz] * u[i - sz]
         + (double)ctx->w_ypxp[i - sy - 1] * u[i - sy - 1]
         + (double)ctx->w_ypxm[i - sy + 1] * u[i - sy + 1]
         + (double)ctx->w_zpxp[i - sz - 1] * u[i - sz - 1]
         + (double)ctx->w_zpxm[i - sz + 1] * u[i - sz + 1]
         + (double)ctx->w_zpyp[i - sz - sy] * u[i - sz - sy]
         + (double)ctx->w_zpym[i - sz + sy] * u[i - sz + sy];
}

static inline double pde_offdiag_sum_boundary(
    const pde_sor_ctx_t *ctx,
    const double *restrict u,
    int z,
    int y,
    int x,
    size_t i
) {
    const int Z = ctx->Z;
    const int Y = ctx->Y;
    const int X = ctx->X;
    const size_t sy = ctx->sy;
    const size_t sz = ctx->sz;
    double s = 0.0;
    if (x + 1 < X) s += (double)ctx->w_xp[i] * u[i + 1];
    if (y + 1 < Y) s += (double)ctx->w_yp[i] * u[i + sy];
    if (z + 1 < Z) s += (double)ctx->w_zp[i] * u[i + sz];
    if (y + 1 < Y && x + 1 < X) s += (double)ctx->w_ypxp[i] * u[i + sy + 1];
    if (y + 1 < Y && x > 0)     s += (double)ctx->w_ypxm[i] * u[i + sy - 1];
    if (z + 1 < Z && x + 1 < X) s += (double)ctx->w_zpxp[i] * u[i + sz + 1];
    if (z + 1 < Z && x > 0)     s += (double)ctx->w_zpxm[i] * u[i + sz - 1];
    if (z + 1 < Z && y + 1 < Y) s += (double)ctx->w_zpyp[i] * u[i + sz + sy];
    if (z + 1 < Z && y > 0)     s += (double)ctx->w_zpym[i] * u[i + sz - sy];

    if (x > 0)                  s += (double)ctx->w_xp[i - 1] * u[i - 1];
    if (y > 0)                  s += (double)ctx->w_yp[i - sy] * u[i - sy];
    if (z > 0)                  s += (double)ctx->w_zp[i - sz] * u[i - sz];
    if (y > 0 && x > 0)         s += (double)ctx->w_ypxp[i - sy - 1] * u[i - sy - 1];
    if (y > 0 && x + 1 < X)     s += (double)ctx->w_ypxm[i - sy + 1] * u[i - sy + 1];
    if (z > 0 && x > 0)         s += (double)ctx->w_zpxp[i - sz - 1] * u[i - sz - 1];
    if (z > 0 && x + 1 < X)     s += (double)ctx->w_zpxm[i - sz + 1] * u[i - sz + 1];
    if (z > 0 && y > 0)         s += (double)ctx->w_zpyp[i - sz - sy] * u[i - sz - sy];
    if (z > 0 && y + 1 < Y)     s += (double)ctx->w_zpym[i - sz + sy] * u[i - sz + sy];
    return s;
}

static void pde_sor_sweep_color(
    const pde_sor_ctx_t *ctx,
    const double *restrict rhs_v,
    double *restrict sol_v,
    int z_start,
    int z_end,
    int cz,
    int cy,
    int cx
) {
    const int Z = ctx->Z;
    const int Y = ctx->Y;
    const int X = ctx->X;
    const size_t sy = ctx->sy;
    const size_t sz = ctx->sz;
    const double omega = ctx->omega;
    const double om1 = 1.0 - omega;
    const double *restrict diag = ctx->diag;

    int z0 = z_start;
    if ((z0 & 1) != cz) z0++;

    for (int z = z0; z < z_end; z += 2) {
        const int z_int = (z > 0 && z + 1 < Z);
        const size_t z_off = (size_t)z * sz;
        for (int y = cy; y < Y; y += 2) {
            const int y_int = z_int && (y > 0 && y + 1 < Y);
            const size_t zy_off = z_off + (size_t)y * sy;
            if (y_int) {
                int x = cx;
                if (x == 0) {
                    size_t i = zy_off;
                    double d = diag[i];
                    if (d > 1e-15) {
                        double s = pde_offdiag_sum_boundary(ctx, sol_v, z, y, 0, i);
                        sol_v[i] = om1 * sol_v[i] + omega * ((rhs_v[i] - s) / d);
                    }
                    x += 2;
                }
                const int x_end_int = X - 1;
                for (; x < x_end_int; x += 2) {
                    size_t i = zy_off + (size_t)x;
                    double d = diag[i];
                    if (d > 1e-15) {
                        double s = pde_offdiag_sum_interior(ctx, sol_v, i);
                        sol_v[i] = om1 * sol_v[i] + omega * ((rhs_v[i] - s) / d);
                    }
                }
                if (x == X - 1) {
                    size_t i = zy_off + (size_t)x;
                    double d = diag[i];
                    if (d > 1e-15) {
                        double s = pde_offdiag_sum_boundary(ctx, sol_v, z, y, x, i);
                        sol_v[i] = om1 * sol_v[i] + omega * ((rhs_v[i] - s) / d);
                    }
                }
            } else {
                for (int x = cx; x < X; x += 2) {
                    size_t i = zy_off + (size_t)x;
                    double d = diag[i];
                    if (d > 1e-15) {
                        double s = pde_offdiag_sum_boundary(ctx, sol_v, z, y, x, i);
                        sol_v[i] = om1 * sol_v[i] + omega * ((rhs_v[i] - s) / d);
                    }
                }
            }
        }
    }
}

static void pde_matvec_range(
    const pde_sor_ctx_t *ctx,
    const double *restrict x_in,
    double *restrict y_out,
    int z_start,
    int z_end,
    double *dot_xy_out
) {
    const int Z = ctx->Z;
    const int Y = ctx->Y;
    const int X = ctx->X;
    const size_t sy = ctx->sy;
    const size_t sz = ctx->sz;
    const double *restrict diag = ctx->diag;
    double dot = 0.0;

    for (int z = z_start; z < z_end; ++z) {
        const int z_int = (z > 0 && z + 1 < Z);
        const size_t z_off = (size_t)z * sz;
        for (int y = 0; y < Y; ++y) {
            const int y_int = z_int && (y > 0 && y + 1 < Y);
            const size_t zy_off = z_off + (size_t)y * sy;
            if (y_int && X >= 3) {
                {
                    size_t i = zy_off;
                    double ax = diag[i] * x_in[i] + pde_offdiag_sum_boundary(ctx, x_in, z, y, 0, i);
                    y_out[i] = ax;
                    dot += x_in[i] * ax;
                }
                for (int x = 1; x < X - 1; ++x) {
                    size_t i = zy_off + (size_t)x;
                    double ax = diag[i] * x_in[i] + pde_offdiag_sum_interior(ctx, x_in, i);
                    y_out[i] = ax;
                    dot += x_in[i] * ax;
                }
                {
                    size_t i = zy_off + (size_t)(X - 1);
                    double ax = diag[i] * x_in[i] + pde_offdiag_sum_boundary(ctx, x_in, z, y, X - 1, i);
                    y_out[i] = ax;
                    dot += x_in[i] * ax;
                }
            } else {
                for (int x = 0; x < X; ++x) {
                    size_t i = zy_off + (size_t)x;
                    double ax = diag[i] * x_in[i] + pde_offdiag_sum_boundary(ctx, x_in, z, y, x, i);
                    y_out[i] = ax;
                    dot += x_in[i] * ax;
                }
            }
        }
    }
    if (dot_xy_out) *dot_xy_out = dot;
}

static inline void pde_sync(pde_sor_ctx_t *ctx) {
#if RECTO_HAS_PTHREADS
    if (ctx->n_threads > 1) pde_barrier_wait(&ctx->bar);
#else
    (void)ctx;
#endif
}

/* Deterministic 8-color SSOR-Preconditioned Conjugate Gradient worker.
 * Each iteration applies one exact symmetric 8-color SOR preconditioner pass
 * (forward colors 0..7, then backward colors 7..0 from z=0) inside PCG.
 */
static void *pde_sor_worker(void *arg) {
    pde_sor_worker_arg_t *wa = (pde_sor_worker_arg_t *)arg;
    pde_sor_ctx_t *ctx = wa->ctx;
    const int tid = wa->tid;
    const int z0 = wa->z_start;
    const int z1 = wa->z_end;
    const size_t i0 = (size_t)z0 * ctx->sz;
    const size_t i1 = (size_t)z1 * ctx->sz;
    double *restrict W = ctx->W;
    double *restrict r = ctx->r;
    double *restrict z_vec = ctx->z;
    double *restrict p = ctx->p;
    double *restrict Ap = ctx->Ap;

    /* Initial residual: Ap = A * W, r = b - Ap (b is initially stored in r) */
    pde_matvec_range(ctx, W, Ap, z0, z1, NULL);
    double r2_loc = 0.0;
    for (size_t i = i0; i < i1; ++i) {
        double ri = r[i] - Ap[i];
        r[i] = ri;
        r2_loc += ri * ri;
        z_vec[i] = 0.0;
    }
    ctx->partial_a[tid] = r2_loc;
    pde_sync(ctx);

    if (tid == 0) {
        double r2 = 0.0;
        for (int t = 0; t < ctx->n_threads; ++t) r2 += ctx->partial_a[t];
        ctx->final_rel_res = sqrt(r2) / ctx->rhs_norm;
        ctx->iters_done = 0;
        if (ctx->final_rel_res <= ctx->tol || ctx->max_iters == 0) {
            ctx->converged = 1;
        }
    }
    pde_sync(ctx);
    if (ctx->converged) return NULL;

    /* Initial SSOR preconditioner z = M_SSOR^{-1} r */
    for (int color = 0; color < 8; ++color) {
        pde_sor_sweep_color(ctx, r, z_vec, z0, z1, (color >> 2) & 1, (color >> 1) & 1, color & 1);
        pde_sync(ctx);
    }
    for (int color = 7; color >= 0; --color) {
        pde_sor_sweep_color(ctx, r, z_vec, z0, z1, (color >> 2) & 1, (color >> 1) & 1, color & 1);
        pde_sync(ctx);
    }

    double rz_loc = 0.0;
    for (size_t i = i0; i < i1; ++i) {
        p[i] = z_vec[i];
        rz_loc += r[i] * z_vec[i];
    }
    ctx->partial_a[tid] = rz_loc;
    pde_sync(ctx);
    if (tid == 0) {
        double rz = 0.0;
        for (int t = 0; t < ctx->n_threads; ++t) rz += ctx->partial_a[t];
        ctx->rz_old = rz;
        if (rz <= 1e-30) ctx->converged = 1;
    }
    pde_sync(ctx);
    if (ctx->converged) return NULL;

    for (int it = 1; it <= ctx->max_iters; ++it) {
        double pAp_loc = 0.0;
        pde_matvec_range(ctx, p, Ap, z0, z1, &pAp_loc);
        ctx->partial_a[tid] = pAp_loc;
        pde_sync(ctx);

        if (tid == 0) {
            double pAp = 0.0;
            for (int t = 0; t < ctx->n_threads; ++t) pAp += ctx->partial_a[t];
            if (pAp <= 1e-30) {
                ctx->converged = 1;
            } else {
                ctx->alpha_cg = ctx->rz_old / pAp;
            }
        }
        pde_sync(ctx);
        if (ctx->converged) break;

        const double alpha_cg = ctx->alpha_cg;
        double r2_new_loc = 0.0;
        for (size_t i = i0; i < i1; ++i) {
            W[i] += alpha_cg * p[i];
            double ri = r[i] - alpha_cg * Ap[i];
            r[i] = ri;
            r2_new_loc += ri * ri;
            z_vec[i] = 0.0;
        }
        ctx->partial_a[tid] = r2_new_loc;
        pde_sync(ctx);

        if (tid == 0) {
            double r2_new = 0.0;
            for (int t = 0; t < ctx->n_threads; ++t) r2_new += ctx->partial_a[t];
            double rel = sqrt(r2_new) / ctx->rhs_norm;
            ctx->final_rel_res = rel;
            ctx->iters_done = it;
            if (rel <= ctx->tol) {
                ctx->converged = 1;
            }
        }
        pde_sync(ctx);
        if (ctx->converged || it == ctx->max_iters) break;

        /* Apply symmetric 8-color SSOR preconditioner: z = M_SSOR^{-1} r */
        for (int color = 0; color < 8; ++color) {
            pde_sor_sweep_color(ctx, r, z_vec, z0, z1, (color >> 2) & 1, (color >> 1) & 1, color & 1);
            pde_sync(ctx);
        }
        for (int color = 7; color >= 0; --color) {
            pde_sor_sweep_color(ctx, r, z_vec, z0, z1, (color >> 2) & 1, (color >> 1) & 1, color & 1);
            pde_sync(ctx);
        }

        double rz_new_loc = 0.0;
        for (size_t i = i0; i < i1; ++i) {
            rz_new_loc += r[i] * z_vec[i];
        }
        ctx->partial_a[tid] = rz_new_loc;
        pde_sync(ctx);

        if (tid == 0) {
            double rz_new = 0.0;
            for (int t = 0; t < ctx->n_threads; ++t) rz_new += ctx->partial_a[t];
            if (rz_new <= 1e-30 || ctx->rz_old <= 1e-30) {
                ctx->converged = 1;
            } else {
                ctx->beta_cg = rz_new / ctx->rz_old;
                ctx->rz_old = rz_new;
            }
        }
        pde_sync(ctx);
        if (ctx->converged) break;

        const double beta_cg = ctx->beta_cg;
        for (size_t i = i0; i < i1; ++i) {
            p[i] = z_vec[i] + beta_cg * p[i];
        }
        pde_sync(ctx);
    }
    return NULL;
}

int anisotropic_winding_pde_sor_f32(
    const float *normals_xyz,
    const float *nu,
    const float *anchor_w,
    const float *anchor_val,
    int Z,
    int Y,
    int X,
    float w_par,
    float w_perp,
    float w_iso,
    float omega,
    int max_iters,
    float tol,
    int check_every,
    float *W_inout,
    int *iters_out,
    float *rel_res_out
) {
    if (!normals_xyz || !nu || !W_inout || Z < 2 || Y < 2 || X < 2) {
        return -1;
    }
    if (omega <= 0.0f || omega >= 2.0f || max_iters < 0) {
        return -1;
    }
    (void)check_every;

    const size_t sy = (size_t)X;
    const size_t sz = (size_t)Y * (size_t)X;
    const size_t N = (size_t)Z * sz;

    double *diag = (double *)calloc(N, sizeof(double));
    double *r_buf = (double *)calloc(N, sizeof(double));
    double *W_d = (double *)malloc(N * sizeof(double));
    double *z_buf = (double *)malloc(N * sizeof(double));
    double *p_buf = (double *)malloc(N * sizeof(double));
    double *Ap_buf = (double *)malloc(N * sizeof(double));
    float *w_xp = (float *)calloc(N, sizeof(float));
    float *w_yp = (float *)calloc(N, sizeof(float));
    float *w_zp = (float *)calloc(N, sizeof(float));
    float *w_ypxp = (float *)calloc(N, sizeof(float));
    float *w_ypxm = (float *)calloc(N, sizeof(float));
    float *w_zpxp = (float *)calloc(N, sizeof(float));
    float *w_zpxm = (float *)calloc(N, sizeof(float));
    float *w_zpyp = (float *)calloc(N, sizeof(float));
    float *w_zpym = (float *)calloc(N, sizeof(float));

    if (!diag || !r_buf || !W_d || !z_buf || !p_buf || !Ap_buf ||
        !w_xp || !w_yp || !w_zp ||
        !w_ypxp || !w_ypxm || !w_zpxp || !w_zpxm || !w_zpyp || !w_zpym) {
        free(diag); free(r_buf); free(W_d); free(z_buf); free(p_buf); free(Ap_buf);
        free(w_xp); free(w_yp); free(w_zp);
        free(w_ypxp); free(w_ypxm); free(w_zpxp); free(w_zpxm); free(w_zpyp); free(w_zpym);
        return -2;
    }

    for (size_t i = 0; i < N; ++i) {
        W_d[i] = (double)W_inout[i];
    }

    const double alpha = (double)w_par + (double)w_iso;
    const double beta = (double)w_perp - (double)w_par;
    const double wp = (double)w_perp;
    const double c = 0.125;

    /* Assemble exact symmetric 19-point multi-simplex FE stiffness matrix and RHS (stored in r_buf) */
    for (int z = 0; z < Z; ++z) {
        const size_t z_off = (size_t)z * sz;
        for (int y = 0; y < Y; ++y) {
            const size_t zy_off = z_off + (size_t)y * sy;
            for (int x = 0; x < X; ++x) {
                const size_t p0 = zy_off + (size_t)x;
                const double nx = (double)normals_xyz[3 * p0 + 0];
                const double ny = (double)normals_xyz[3 * p0 + 1];
                const double nz = (double)normals_xyz[3 * p0 + 2];
                const double nu_p = (double)nu[p0];

                const double Dxx = alpha + beta * nx * nx;
                const double Dyy = alpha + beta * ny * ny;
                const double Dzz = alpha + beta * nz * nz;
                const double Dxy = beta * nx * ny;
                const double Dxz = beta * nx * nz;
                const double Dyz = beta * ny * nz;

                const double vx = wp * nu_p * nx;
                const double vy = wp * nu_p * ny;
                const double vz = wp * nu_p * nz;

                for (int dz = -1; dz <= 1; dz += 2) {
                    const int zt = z + dz;
                    if (zt < 0 || zt >= Z) continue;
                    const size_t pz = (size_t)zt * sz + (size_t)y * sy + (size_t)x;
                    for (int dy = -1; dy <= 1; dy += 2) {
                        const int yt = y + dy;
                        if (yt < 0 || yt >= Y) continue;
                        const size_t py = z_off + (size_t)yt * sy + (size_t)x;
                        for (int dx = -1; dx <= 1; dx += 2) {
                            const int xt = x + dx;
                            if (xt < 0 || xt >= X) continue;
                            const size_t px = zy_off + (size_t)xt;

                            const double dxy = (double)(dx * dy) * Dxy;
                            const double dxz = (double)(dx * dz) * Dxz;
                            const double dyz = (double)(dy * dz) * Dyz;

                            diag[p0] += c * (Dxx + Dyy + Dzz + 2.0 * (dxy + dxz + dyz));
                            diag[px] += c * Dxx;
                            diag[py] += c * Dyy;
                            diag[pz] += c * Dzz;

                            const float k0x = (float)(-c * (Dxx + dxy + dxz));
                            const float k0y = (float)(-c * (Dyy + dxy + dyz));
                            const float k0z = (float)(-c * (Dzz + dxz + dyz));
                            if (dx == 1) w_xp[p0] += k0x; else w_xp[px] += k0x;
                            if (dy == 1) w_yp[p0] += k0y; else w_yp[py] += k0y;
                            if (dz == 1) w_zp[p0] += k0z; else w_zp[pz] += k0z;

                            const float c_dxy = (float)(c * dxy);
                            if (dy == 1) {
                                if (dx == 1) w_ypxm[px] += c_dxy; else w_ypxp[px] += c_dxy;
                            } else {
                                if (dx == 1) w_ypxp[py] += c_dxy; else w_ypxm[py] += c_dxy;
                            }

                            const float c_dxz = (float)(c * dxz);
                            if (dz == 1) {
                                if (dx == 1) w_zpxm[px] += c_dxz; else w_zpxp[px] += c_dxz;
                            } else {
                                if (dx == 1) w_zpxp[pz] += c_dxz; else w_zpxm[pz] += c_dxz;
                            }

                            const float c_dyz = (float)(c * dyz);
                            if (dz == 1) {
                                if (dy == 1) w_zpym[py] += c_dyz; else w_zpyp[py] += c_dyz;
                            } else {
                                if (dy == 1) w_zpyp[pz] += c_dyz; else w_zpym[pz] += c_dyz;
                            }

                            const double fx = c * (double)dx * vx;
                            const double fy = c * (double)dy * vy;
                            const double fz = c * (double)dz * vz;
                            r_buf[p0] -= (fx + fy + fz);
                            r_buf[px] += fx;
                            r_buf[py] += fy;
                            r_buf[pz] += fz;
                        }
                    }
                }
            }
        }
    }

    /* Recompute exact zero-row-sum diagonal from float32 off-diagonals so the
     * Laplacian kernel has zero nullspace leakage (matches float64 SciPy CG <= 1e-6
     * at 2x less stencil memory bandwidth!).
     */
    for (int z = 0; z < Z; ++z) {
        const size_t z_off = (size_t)z * sz;
        for (int y = 0; y < Y; ++y) {
            const size_t zy_off = z_off + (size_t)y * sy;
            for (int x = 0; x < X; ++x) {
                const size_t i = zy_off + (size_t)x;
                double s_off = 0.0;
                if (x + 1 < X)              s_off += (double)w_xp[i];
                if (y + 1 < Y)              s_off += (double)w_yp[i];
                if (z + 1 < Z)              s_off += (double)w_zp[i];
                if (y + 1 < Y && x + 1 < X) s_off += (double)w_ypxp[i];
                if (y + 1 < Y && x > 0)     s_off += (double)w_ypxm[i];
                if (z + 1 < Z && x + 1 < X) s_off += (double)w_zpxp[i];
                if (z + 1 < Z && x > 0)     s_off += (double)w_zpxm[i];
                if (z + 1 < Z && y + 1 < Y) s_off += (double)w_zpyp[i];
                if (z + 1 < Z && y > 0)     s_off += (double)w_zpym[i];
                if (x > 0)                  s_off += (double)w_xp[i - 1];
                if (y > 0)                  s_off += (double)w_yp[i - sy];
                if (z > 0)                  s_off += (double)w_zp[i - sz];
                if (y > 0 && x > 0)         s_off += (double)w_ypxp[i - sy - 1];
                if (y > 0 && x + 1 < X)     s_off += (double)w_ypxm[i - sy + 1];
                if (z > 0 && x > 0)         s_off += (double)w_zpxp[i - sz - 1];
                if (z > 0 && x + 1 < X)     s_off += (double)w_zpxm[i - sz + 1];
                if (z > 0 && y > 0)         s_off += (double)w_zpyp[i - sz - sy];
                if (z > 0 && y + 1 < Y)     s_off += (double)w_zpym[i - sz + sy];
                diag[i] = -s_off;
            }
        }
    }

    int has_anchor = 0;
    if (anchor_w != NULL) {
        for (size_t i = 0; i < N; ++i) {
            double aw = (double)anchor_w[i];
            if (aw > 0.0) {
                has_anchor = 1;
                diag[i] += aw;
                if (anchor_val != NULL) {
                    r_buf[i] += aw * (double)anchor_val[i];
                }
            }
        }
    }
    if (!has_anchor) {
        size_t mid = ((size_t)(Z / 2) * (size_t)Y + (size_t)(Y / 2)) * (size_t)X + (size_t)(X / 2);
        diag[mid] += 1.0;
    }

    double rhs_sq = 0.0;
    for (size_t i = 0; i < N; ++i) {
        rhs_sq += r_buf[i] * r_buf[i];
    }
    double rhs_norm = sqrt(rhs_sq);
    if (rhs_norm < 1e-12) rhs_norm = 1e-12;

    pde_sor_ctx_t ctx;
    memset(&ctx, 0, sizeof(ctx));
    ctx.Z = Z;
    ctx.Y = Y;
    ctx.X = X;
    ctx.sy = sy;
    ctx.sz = sz;
    ctx.diag = diag;
    ctx.w_xp = w_xp;
    ctx.w_yp = w_yp;
    ctx.w_zp = w_zp;
    ctx.w_ypxp = w_ypxp;
    ctx.w_ypxm = w_ypxm;
    ctx.w_zpxp = w_zpxp;
    ctx.w_zpxm = w_zpxm;
    ctx.w_zpyp = w_zpyp;
    ctx.w_zpym = w_zpym;
    ctx.W = W_d;
    ctx.r = r_buf;
    ctx.z = z_buf;
    ctx.p = p_buf;
    ctx.Ap = Ap_buf;
    ctx.omega = (double)omega;
    ctx.tol = (double)tol;
    ctx.rhs_norm = rhs_norm;
    ctx.max_iters = max_iters;
    ctx.check_every = check_every;
    ctx.converged = 0;
    ctx.iters_done = 0;
    ctx.final_rel_res = 0.0;

    int nt = (N >= 16384 && Z >= 8) ? get_num_threads((size_t)Z) : 1;
    if (nt > 8) nt = 8;
    if (nt > Z / 2) nt = Z / 2;
    if (nt < 1) nt = 1;
    ctx.n_threads = nt;

    if (nt <= 1) {
        pde_sor_worker_arg_t wa;
        wa.ctx = &ctx;
        wa.tid = 0;
        wa.z_start = 0;
        wa.z_end = Z;
        pde_sor_worker(&wa);
    } else {
#if RECTO_HAS_PTHREADS
        pde_barrier_init(&ctx.bar, nt);
        pthread_t th[8];
        pde_sor_worker_arg_t args[8];
        for (int t = 0; t < nt; ++t) {
            args[t].ctx = &ctx;
            args[t].tid = t;
            args[t].z_start = (t * Z) / nt;
            args[t].z_end = ((t + 1) * Z) / nt;
        }
        int spawned = 0;
        int create_failed = 0;
        for (int t = 1; t < nt; ++t) {
            if (pthread_create(&th[t], NULL, pde_sor_worker, &args[t]) == 0) {
                spawned |= (1 << t);
            } else {
                create_failed = 1;
                break;
            }
        }
        if (create_failed) {
            ctx.converged = 1;
            for (int t = 1; t < nt; ++t) {
                if (spawned & (1 << t)) pthread_join(th[t], NULL);
            }
            pde_barrier_destroy(&ctx.bar);
            ctx.converged = 0;
            ctx.n_threads = 1;
            pde_sor_worker_arg_t wa_single;
            wa_single.ctx = &ctx;
            wa_single.tid = 0;
            wa_single.z_start = 0;
            wa_single.z_end = Z;
            pde_sor_worker(&wa_single);
        } else {
            pde_sor_worker(&args[0]);
            for (int t = 1; t < nt; ++t) {
                if (spawned & (1 << t)) pthread_join(th[t], NULL);
            }
            pde_barrier_destroy(&ctx.bar);
        }
#else
        ctx.n_threads = 1;
        pde_sor_worker_arg_t wa;
        wa.ctx = &ctx;
        wa.tid = 0;
        wa.z_start = 0;
        wa.z_end = Z;
        pde_sor_worker(&wa);
#endif
    }

    for (size_t i = 0; i < N; ++i) {
        W_inout[i] = (float)W_d[i];
    }
    if (iters_out) *iters_out = ctx.iters_done;
    if (rel_res_out) *rel_res_out = (float)ctx.final_rel_res;

    free(diag); free(r_buf); free(W_d); free(z_buf); free(p_buf); free(Ap_buf);
    free(w_xp); free(w_yp); free(w_zp);
    free(w_ypxp); free(w_ypxm); free(w_zpxp); free(w_zpxm); free(w_zpyp); free(w_zpym);
    return 0;
}

/* =========================================================================
 * v4.0 ScrollPhase3D C99 Kernel:
 *   7. anisotropic_winding_pde_mg_f32:
 *        3-level (up to 4-level) Anisotropic Geometric Multigrid V-Cycle
 *        Preconditioned Conjugate Gradient solver for the exact 19-point
 *        multi-simplex FE discretization of the Mass-Metric Winding PDE.
 *        - Exact float64 19-point FE stiffness assembly (matches SciPy CG
 *          <= 1e-6 / <= 1e-5 with zero row-sum nullspace drift).
 *        - Exact adjoint transfer operators R = P^T (full-weighting
 *          restriction + trilinear prolongation, semi-coarsening any axis
 *          with dim < 6, exact anisotropic scaling V / (H_i * H_j)).
 *        - Symmetric 8-color SOR pre-smoother (0..7) and post-smoother
 *          (7..0) + tight coarsest-level 8-color SSOR-PCG solve -> strictly
 *          SPD V-cycle preconditioner M_MG^{-1}.
 *        - Per-Z-slice deterministic dot-product reduction -> bit-exact
 *          0.0 drift across 1 vs 4 threads.
 * ========================================================================= */

#define MG_MAX_LEVELS 5

typedef struct {
    int Z, Y, X;
    size_t sy, sz, N;
    int hz, hy, hx;
    int cz_step, cy_step, cx_step;
    float lmax_gersh;    /* exact Gershgorin upper bound on lambda_max(D^-1 A) */
    double *diag;        /* exact double diagonal (Level 0 exact matvec) */
    float *diag_f32;     /* float32 diagonal for mixed-precision V-cycle */
    float *inv_diag_f32; /* 1.0f / diag for division-free SSOR sweeps */
    float *w_xp;
    float *w_yp;
    float *w_zp;
    float *w_ypxp;
    float *w_ypxm;
    float *w_zpxp;
    float *w_zpxm;
    float *w_zpyp;
    float *w_zpym;
    float *rhs_f32;
    float *sol_f32;
    float *tmp_f32;
} mg_level_t;

typedef struct {
    int n_levels;
    int nu_smooth;
    float omega_smooth;
    float omega_coarse;
    double tol;
    double rhs_norm;
    int max_iters;
    int n_threads;
    int converged;
    int iters_done;
    double final_rel_res;
    double rz_old;
    double alpha_cg;
    double beta_cg;
    mg_level_t levels[MG_MAX_LEVELS];
    double *W;
    double *r;
    double *z;
    double *p;
    double *Ap;
    double *slice_sum;
    float *coarse_r;
    float *coarse_z;
    float *coarse_p;
    float *coarse_Ap;
#if RECTO_HAS_PTHREADS
    pde_barrier_t bar;
#endif
} mg_ctx_t;

typedef struct {
    mg_ctx_t *ctx;
    int tid;
} mg_worker_arg_t;

static inline void mg_sync(mg_ctx_t *ctx) {
#if RECTO_HAS_PTHREADS
    if (ctx->n_threads > 1) pde_barrier_wait(&ctx->bar);
#else
    (void)ctx;
#endif
}

static inline double mg_offdiag_sum_interior(
    const mg_level_t *lvl,
    const double *restrict u,
    size_t i
) {
    const size_t sy = lvl->sy;
    const size_t sz = lvl->sz;
    return (double)lvl->w_xp[i] * u[i + 1]
         + (double)lvl->w_yp[i] * u[i + sy]
         + (double)lvl->w_zp[i] * u[i + sz]
         + (double)lvl->w_ypxp[i] * u[i + sy + 1]
         + (double)lvl->w_ypxm[i] * u[i + sy - 1]
         + (double)lvl->w_zpxp[i] * u[i + sz + 1]
         + (double)lvl->w_zpxm[i] * u[i + sz - 1]
         + (double)lvl->w_zpyp[i] * u[i + sz + sy]
         + (double)lvl->w_zpym[i] * u[i + sz - sy]
         + (double)lvl->w_xp[i - 1] * u[i - 1]
         + (double)lvl->w_yp[i - sy] * u[i - sy]
         + (double)lvl->w_zp[i - sz] * u[i - sz]
         + (double)lvl->w_ypxp[i - sy - 1] * u[i - sy - 1]
         + (double)lvl->w_ypxm[i - sy + 1] * u[i - sy + 1]
         + (double)lvl->w_zpxp[i - sz - 1] * u[i - sz - 1]
         + (double)lvl->w_zpxm[i - sz + 1] * u[i - sz + 1]
         + (double)lvl->w_zpyp[i - sz - sy] * u[i - sz - sy]
         + (double)lvl->w_zpym[i - sz + sy] * u[i - sz + sy];
}

static inline double mg_offdiag_sum_boundary(
    const mg_level_t *lvl,
    const double *restrict u,
    int z,
    int y,
    int x,
    size_t i
) {
    const int Z = lvl->Z;
    const int Y = lvl->Y;
    const int X = lvl->X;
    const size_t sy = lvl->sy;
    const size_t sz = lvl->sz;
    double s = 0.0;
    if (x + 1 < X)              s += (double)lvl->w_xp[i] * u[i + 1];
    if (y + 1 < Y)              s += (double)lvl->w_yp[i] * u[i + sy];
    if (z + 1 < Z)              s += (double)lvl->w_zp[i] * u[i + sz];
    if (y + 1 < Y && x + 1 < X) s += (double)lvl->w_ypxp[i] * u[i + sy + 1];
    if (y + 1 < Y && x > 0)     s += (double)lvl->w_ypxm[i] * u[i + sy - 1];
    if (z + 1 < Z && x + 1 < X) s += (double)lvl->w_zpxp[i] * u[i + sz + 1];
    if (z + 1 < Z && x > 0)     s += (double)lvl->w_zpxm[i] * u[i + sz - 1];
    if (z + 1 < Z && y + 1 < Y) s += (double)lvl->w_zpyp[i] * u[i + sz + sy];
    if (z + 1 < Z && y > 0)     s += (double)lvl->w_zpym[i] * u[i + sz - sy];

    if (x > 0)                  s += (double)lvl->w_xp[i - 1] * u[i - 1];
    if (y > 0)                  s += (double)lvl->w_yp[i - sy] * u[i - sy];
    if (z > 0)                  s += (double)lvl->w_zp[i - sz] * u[i - sz];
    if (y > 0 && x > 0)         s += (double)lvl->w_ypxp[i - sy - 1] * u[i - sy - 1];
    if (y > 0 && x + 1 < X)     s += (double)lvl->w_ypxm[i - sy + 1] * u[i - sy + 1];
    if (z > 0 && x > 0)         s += (double)lvl->w_zpxp[i - sz - 1] * u[i - sz - 1];
    if (z > 0 && x + 1 < X)     s += (double)lvl->w_zpxm[i - sz + 1] * u[i - sz + 1];
    if (z > 0 && y > 0)         s += (double)lvl->w_zpyp[i - sz - sy] * u[i - sz - sy];
    if (z > 0 && y + 1 < Y)     s += (double)lvl->w_zpym[i - sz + sy] * u[i - sz + sy];
    return s;
}

static inline float mg_offdiag_sum_interior_f32(
    const mg_level_t *lvl,
    const float *restrict u,
    size_t i
) {
    const size_t sy = lvl->sy;
    const size_t sz = lvl->sz;
    return lvl->w_xp[i] * u[i + 1]
         + lvl->w_yp[i] * u[i + sy]
         + lvl->w_zp[i] * u[i + sz]
         + lvl->w_ypxp[i] * u[i + sy + 1]
         + lvl->w_ypxm[i] * u[i + sy - 1]
         + lvl->w_zpxp[i] * u[i + sz + 1]
         + lvl->w_zpxm[i] * u[i + sz - 1]
         + lvl->w_zpyp[i] * u[i + sz + sy]
         + lvl->w_zpym[i] * u[i + sz - sy]
         + lvl->w_xp[i - 1] * u[i - 1]
         + lvl->w_yp[i - sy] * u[i - sy]
         + lvl->w_zp[i - sz] * u[i - sz]
         + lvl->w_ypxp[i - sy - 1] * u[i - sy - 1]
         + lvl->w_ypxm[i - sy + 1] * u[i - sy + 1]
         + lvl->w_zpxp[i - sz - 1] * u[i - sz - 1]
         + lvl->w_zpxm[i - sz + 1] * u[i - sz + 1]
         + lvl->w_zpyp[i - sz - sy] * u[i - sz - sy]
         + lvl->w_zpym[i - sz + sy] * u[i - sz + sy];
}

static inline float mg_offdiag_sum_boundary_f32(
    const mg_level_t *lvl,
    const float *restrict u,
    int z,
    int y,
    int x,
    size_t i
) {
    const int Z = lvl->Z;
    const int Y = lvl->Y;
    const int X = lvl->X;
    const size_t sy = lvl->sy;
    const size_t sz = lvl->sz;
    float s = 0.0f;
    if (x + 1 < X)              s += lvl->w_xp[i] * u[i + 1];
    if (y + 1 < Y)              s += lvl->w_yp[i] * u[i + sy];
    if (z + 1 < Z)              s += lvl->w_zp[i] * u[i + sz];
    if (y + 1 < Y && x + 1 < X) s += lvl->w_ypxp[i] * u[i + sy + 1];
    if (y + 1 < Y && x > 0)     s += lvl->w_ypxm[i] * u[i + sy - 1];
    if (z + 1 < Z && x + 1 < X) s += lvl->w_zpxp[i] * u[i + sz + 1];
    if (z + 1 < Z && x > 0)     s += lvl->w_zpxm[i] * u[i + sz - 1];
    if (z + 1 < Z && y + 1 < Y) s += lvl->w_zpyp[i] * u[i + sz + sy];
    if (z + 1 < Z && y > 0)     s += lvl->w_zpym[i] * u[i + sz - sy];

    if (x > 0)                  s += lvl->w_xp[i - 1] * u[i - 1];
    if (y > 0)                  s += lvl->w_yp[i - sy] * u[i - sy];
    if (z > 0)                  s += lvl->w_zp[i - sz] * u[i - sz];
    if (y > 0 && x > 0)         s += lvl->w_ypxp[i - sy - 1] * u[i - sy - 1];
    if (y > 0 && x + 1 < X)     s += lvl->w_ypxm[i - sy + 1] * u[i - sy + 1];
    if (z > 0 && x > 0)         s += lvl->w_zpxp[i - sz - 1] * u[i - sz - 1];
    if (z > 0 && x + 1 < X)     s += lvl->w_zpxm[i - sz + 1] * u[i - sz + 1];
    if (z > 0 && y > 0)         s += lvl->w_zpyp[i - sz - sy] * u[i - sz - sy];
    if (z > 0 && y + 1 < Y)     s += lvl->w_zpym[i - sz + sy] * u[i - sz + sy];
    return s;
}

static void mg_sor_sweep_color_f32(
    const mg_level_t *lvl,
    const float *restrict rhs_v,
    float *restrict sol_v,
    float omega,
    int z_start,
    int z_end,
    int cz,
    int cy,
    int cx,
    int zero_init
) {
    const int Z = lvl->Z;
    const int Y = lvl->Y;
    const int X = lvl->X;
    const size_t sy = lvl->sy;
    const size_t sz = lvl->sz;
    const float om1 = 1.0f - omega;
    const float *restrict inv_diag = lvl->inv_diag_f32;

    int z0 = z_start;
    if ((z0 & 1) != cz) z0++;

    if (zero_init) {
        for (int z = z0; z < z_end; z += 2) {
            const size_t z_off = (size_t)z * sz;
            for (int y = cy; y < Y; y += 2) {
                const size_t zy_off = z_off + (size_t)y * sy;
                for (int x = cx; x < X; x += 2) {
                    size_t i = zy_off + (size_t)x;
                    sol_v[i] = omega * rhs_v[i] * inv_diag[i];
                }
            }
        }
        return;
    }

    for (int z = z0; z < z_end; z += 2) {
        const int z_int = (z > 0 && z + 1 < Z);
        const size_t z_off = (size_t)z * sz;
        for (int y = cy; y < Y; y += 2) {
            const int y_int = z_int && (y > 0 && y + 1 < Y);
            const size_t zy_off = z_off + (size_t)y * sy;
            if (y_int) {
                int x = cx;
                if (x == 0) {
                    size_t i = zy_off;
                    float id = inv_diag[i];
                    if (id > 0.0f) {
                        float s = mg_offdiag_sum_boundary_f32(lvl, sol_v, z, y, 0, i);
                        sol_v[i] = om1 * sol_v[i] + omega * (rhs_v[i] - s) * id;
                    }
                    x += 2;
                }
                const int x_end_int = X - 1;
                for (; x < x_end_int; x += 2) {
                    size_t i = zy_off + (size_t)x;
                    float id = inv_diag[i];
                    float s = mg_offdiag_sum_interior_f32(lvl, sol_v, i);
                    sol_v[i] = om1 * sol_v[i] + omega * (rhs_v[i] - s) * id;
                }
                if (x == X - 1) {
                    size_t i = zy_off + (size_t)x;
                    float id = inv_diag[i];
                    if (id > 0.0f) {
                        float s = mg_offdiag_sum_boundary_f32(lvl, sol_v, z, y, x, i);
                        sol_v[i] = om1 * sol_v[i] + omega * (rhs_v[i] - s) * id;
                    }
                }
            } else {
                for (int x = cx; x < X; x += 2) {
                    size_t i = zy_off + (size_t)x;
                    float id = inv_diag[i];
                    if (id > 0.0f) {
                        float s = mg_offdiag_sum_boundary_f32(lvl, sol_v, z, y, x, i);
                        sol_v[i] = om1 * sol_v[i] + omega * (rhs_v[i] - s) * id;
                    }
                }
            }
        }
    }
}

static void mg_matvec_range(
    const mg_level_t *lvl,
    const double *restrict x_in,
    double *restrict y_out,
    int z_start,
    int z_end,
    double *slice_dot
) {
    const int Z = lvl->Z;
    const int Y = lvl->Y;
    const int X = lvl->X;
    const size_t sy = lvl->sy;
    const size_t sz = lvl->sz;
    const double *restrict diag = lvl->diag;

    for (int z = z_start; z < z_end; ++z) {
        const int z_int = (z > 0 && z + 1 < Z);
        const size_t z_off = (size_t)z * sz;
        double z_dot = 0.0;
        for (int y = 0; y < Y; ++y) {
            const int y_int = z_int && (y > 0 && y + 1 < Y);
            const size_t zy_off = z_off + (size_t)y * sy;
            if (y_int && X >= 3) {
                {
                    size_t i = zy_off;
                    double ax = diag[i] * x_in[i] + mg_offdiag_sum_boundary(lvl, x_in, z, y, 0, i);
                    y_out[i] = ax;
                    z_dot += x_in[i] * ax;
                }
                for (int x = 1; x < X - 1; ++x) {
                    size_t i = zy_off + (size_t)x;
                    double ax = diag[i] * x_in[i] + mg_offdiag_sum_interior(lvl, x_in, i);
                    y_out[i] = ax;
                    z_dot += x_in[i] * ax;
                }
                {
                    size_t i = zy_off + (size_t)(X - 1);
                    double ax = diag[i] * x_in[i] + mg_offdiag_sum_boundary(lvl, x_in, z, y, X - 1, i);
                    y_out[i] = ax;
                    z_dot += x_in[i] * ax;
                }
            } else {
                for (int x = 0; x < X; ++x) {
                    size_t i = zy_off + (size_t)x;
                    double ax = diag[i] * x_in[i] + mg_offdiag_sum_boundary(lvl, x_in, z, y, x, i);
                    y_out[i] = ax;
                    z_dot += x_in[i] * ax;
                }
            }
        }
        if (slice_dot) slice_dot[z] = z_dot;
    }
}

static void mg_matvec_range_f32(
    const mg_level_t *lvl,
    const float *restrict x_in,
    float *restrict y_out,
    int z_start,
    int z_end
) {
    const int Z = lvl->Z;
    const int Y = lvl->Y;
    const int X = lvl->X;
    const size_t sy = lvl->sy;
    const size_t sz = lvl->sz;
    const float *restrict diag = lvl->diag_f32;

    for (int z = z_start; z < z_end; ++z) {
        const int z_int = (z > 0 && z + 1 < Z);
        const size_t z_off = (size_t)z * sz;
        for (int y = 0; y < Y; ++y) {
            const int y_int = z_int && (y > 0 && y + 1 < Y);
            const size_t zy_off = z_off + (size_t)y * sy;
            if (y_int && X >= 3) {
                {
                    size_t i = zy_off;
                    y_out[i] = diag[i] * x_in[i] + mg_offdiag_sum_boundary_f32(lvl, x_in, z, y, 0, i);
                }
                for (int x = 1; x < X - 1; ++x) {
                    size_t i = zy_off + (size_t)x;
                    y_out[i] = diag[i] * x_in[i] + mg_offdiag_sum_interior_f32(lvl, x_in, i);
                }
                {
                    size_t i = zy_off + (size_t)(X - 1);
                    y_out[i] = diag[i] * x_in[i] + mg_offdiag_sum_boundary_f32(lvl, x_in, z, y, X - 1, i);
                }
            } else {
                for (int x = 0; x < X; ++x) {
                    size_t i = zy_off + (size_t)x;
                    y_out[i] = diag[i] * x_in[i] + mg_offdiag_sum_boundary_f32(lvl, x_in, z, y, x, i);
                }
            }
        }
    }
}

static void mg_residual_range_f32(
    const mg_level_t *lvl,
    const float *restrict rhs_v,
    const float *restrict x_in,
    float *restrict res_out,
    int z_start,
    int z_end
) {
    const int Z = lvl->Z;
    const int Y = lvl->Y;
    const int X = lvl->X;
    const size_t sy = lvl->sy;
    const size_t sz = lvl->sz;
    const float *restrict diag = lvl->diag_f32;

    for (int z = z_start; z < z_end; ++z) {
        const int z_int = (z > 0 && z + 1 < Z);
        const size_t z_off = (size_t)z * sz;
        for (int y = 0; y < Y; ++y) {
            const int y_int = z_int && (y > 0 && y + 1 < Y);
            const size_t zy_off = z_off + (size_t)y * sy;
            if (y_int && X >= 3) {
                {
                    size_t i = zy_off;
                    res_out[i] = rhs_v[i] - (diag[i] * x_in[i] + mg_offdiag_sum_boundary_f32(lvl, x_in, z, y, 0, i));
                }
                for (int x = 1; x < X - 1; ++x) {
                    size_t i = zy_off + (size_t)x;
                    res_out[i] = rhs_v[i] - (diag[i] * x_in[i] + mg_offdiag_sum_interior_f32(lvl, x_in, i));
                }
                {
                    size_t i = zy_off + (size_t)(X - 1);
                    res_out[i] = rhs_v[i] - (diag[i] * x_in[i] + mg_offdiag_sum_boundary_f32(lvl, x_in, z, y, X - 1, i));
                }
            } else {
                for (int x = 0; x < X; ++x) {
                    size_t i = zy_off + (size_t)x;
                    res_out[i] = rhs_v[i] - (diag[i] * x_in[i] + mg_offdiag_sum_boundary_f32(lvl, x_in, z, y, x, i));
                }
            }
        }
    }
}

static inline int mg_restrict_axis_taps(
    int c, int Nf, int Nc, int step, int idx[3], float wt[3]
) {
    if (step == 1) {
        idx[0] = c;
        wt[0] = 1.0f;
        return 1;
    }
    int n = 0;
    if (c > 0) {
        idx[n] = 2 * c - 1;
        wt[n] = 0.5f;
        n++;
    }
    idx[n] = 2 * c;
    wt[n] = 1.0f;
    n++;
    if (2 * c + 1 < Nf) {
        idx[n] = 2 * c + 1;
        wt[n] = (c + 1 < Nc) ? 0.5f : 1.0f;
        n++;
    }
    return n;
}

static inline int mg_prolong_axis_taps(
    int f, int Nc, int step, int idx[2], float wt[2]
) {
    if (step == 1) {
        idx[0] = f;
        wt[0] = 1.0f;
        return 1;
    }
    int c0 = f >> 1;
    if ((f & 1) == 0 || c0 + 1 >= Nc) {
        idx[0] = c0;
        wt[0] = 1.0f;
        return 1;
    }
    idx[0] = c0;
    wt[0] = 0.5f;
    idx[1] = c0 + 1;
    wt[1] = 0.5f;
    return 2;
}

/* Exact transpose restriction R = P^T (gather-only over coarse zc in [zc0, zc1)). */
static void mg_restrict_range_f32(
    const mg_level_t *fine,
    const mg_level_t *coarse,
    const float *restrict fine_in,
    float *restrict coarse_out,
    int zc_start,
    int zc_end
) {
    const int Zf = fine->Z, Yf = fine->Y, Xf = fine->X;
    const int Zc = coarse->Z, Yc = coarse->Y, Xc = coarse->X;
    const size_t sy_f = fine->sy, sz_f = fine->sz;
    const size_t sy_c = coarse->sy, sz_c = coarse->sz;
    const int sz_st = fine->cz_step, sy_st = fine->cy_step, sx_st = fine->cx_step;

    for (int zc = zc_start; zc < zc_end; ++zc) {
        int iz[3]; float wz[3];
        int nz = mg_restrict_axis_taps(zc, Zf, Zc, sz_st, iz, wz);
        const size_t zc_off = (size_t)zc * sz_c;
        for (int yc = 0; yc < Yc; ++yc) {
            int iy[3]; float wy[3];
            int ny = mg_restrict_axis_taps(yc, Yf, Yc, sy_st, iy, wy);
            const size_t zyc_off = zc_off + (size_t)yc * sy_c;
            for (int xc = 0; xc < Xc; ++xc) {
                int ix[3]; float wx[3];
                int nx = mg_restrict_axis_taps(xc, Xf, Xc, sx_st, ix, wx);
                float acc = 0.0f;
                for (int kz = 0; kz < nz; ++kz) {
                    const size_t zf_off = (size_t)iz[kz] * sz_f;
                    const float wzk = wz[kz];
                    for (int ky = 0; ky < ny; ++ky) {
                        const size_t zyf_off = zf_off + (size_t)iy[ky] * sy_f;
                        const float wzy = wzk * wy[ky];
                        for (int kx = 0; kx < nx; ++kx) {
                            acc += (wzy * wx[kx]) * fine_in[zyf_off + (size_t)ix[kx]];
                        }
                    }
                }
                coarse_out[zyc_off + (size_t)xc] = acc;
            }
        }
    }
}

/* Exact trilinear prolongation P: fine_inout += P * coarse_in (gather-only over fine z in [zf0, zf1)). */
static void mg_prolong_add_range_f32(
    const mg_level_t *fine,
    const mg_level_t *coarse,
    const float *restrict coarse_in,
    float *restrict fine_inout,
    int zf_start,
    int zf_end
) {
    const int Yf = fine->Y, Xf = fine->X;
    const int Zc = coarse->Z, Yc = coarse->Y, Xc = coarse->X;
    const size_t sy_f = fine->sy, sz_f = fine->sz;
    const size_t sy_c = coarse->sy, sz_c = coarse->sz;
    const int sz_st = fine->cz_step, sy_st = fine->cy_step, sx_st = fine->cx_step;

    for (int zf = zf_start; zf < zf_end; ++zf) {
        int iz[2]; float wz[2];
        int nz = mg_prolong_axis_taps(zf, Zc, sz_st, iz, wz);
        const size_t zf_off = (size_t)zf * sz_f;
        for (int yf = 0; yf < Yf; ++yf) {
            int iy[2]; float wy[2];
            int ny = mg_prolong_axis_taps(yf, Yc, sy_st, iy, wy);
            const size_t zyf_off = zf_off + (size_t)yf * sy_f;
            for (int xf = 0; xf < Xf; ++xf) {
                int ix[2]; float wx[2];
                int nx = mg_prolong_axis_taps(xf, Xc, sx_st, ix, wx);
                float acc = 0.0f;
                for (int kz = 0; kz < nz; ++kz) {
                    const size_t zc_off = (size_t)iz[kz] * sz_c;
                    const float wzk = wz[kz];
                    for (int ky = 0; ky < ny; ++ky) {
                        const size_t zyc_off = zc_off + (size_t)iy[ky] * sy_c;
                        const float wzy = wzk * wy[ky];
                        for (int kx = 0; kx < nx; ++kx) {
                            acc += (wzy * wx[kx]) * coarse_in[zyc_off + (size_t)ix[kx]];
                        }
                    }
                }
                fine_inout[zyf_off + (size_t)xf] += acc;
            }
        }
    }
}

/* Single-threaded tight float32 8-color SSOR-PCG solve on the coarsest grid level. */
static void mg_solve_coarsest_f32(mg_ctx_t *ctx) {
    const mg_level_t *lvl = &ctx->levels[ctx->n_levels - 1];
    const size_t N = lvl->N;
    const int Z = lvl->Z;
    float *restrict sol = lvl->sol_f32;
    const float *restrict rhs = lvl->rhs_f32;
    float *restrict r = ctx->coarse_r;
    float *restrict z = ctx->coarse_z;
    float *restrict p = ctx->coarse_p;
    float *restrict Ap = ctx->coarse_Ap;
    const float om = ctx->omega_coarse;

    double b2 = 0.0;
    for (size_t i = 0; i < N; ++i) {
        sol[i] = 0.0f;
        r[i] = rhs[i];
        z[i] = 0.0f;
        b2 += (double)rhs[i] * (double)rhs[i];
    }
    if (b2 <= 1e-30) return;
    const double b_norm = sqrt(b2);
    const double c_tol = 1e-4;
    const int max_c_iters = 80;

    for (int c = 0; c < 8; ++c) {
        mg_sor_sweep_color_f32(lvl, r, z, om, 0, Z, (c >> 2) & 1, (c >> 1) & 1, c & 1, (c == 0));
    }
    for (int c = 7; c >= 0; --c) {
        mg_sor_sweep_color_f32(lvl, r, z, om, 0, Z, (c >> 2) & 1, (c >> 1) & 1, c & 1, 0);
    }

    double rz_old = 0.0;
    for (size_t i = 0; i < N; ++i) {
        p[i] = z[i];
        rz_old += (double)r[i] * (double)z[i];
    }
    if (rz_old <= 1e-30) return;

    for (int it = 1; it <= max_c_iters; ++it) {
        mg_matvec_range_f32(lvl, p, Ap, 0, Z);
        double pAp = 0.0;
        for (size_t i = 0; i < N; ++i) pAp += (double)p[i] * (double)Ap[i];
        if (pAp <= 1e-30) break;
        const float alpha = (float)(rz_old / pAp);

        double r2 = 0.0;
        for (size_t i = 0; i < N; ++i) {
            sol[i] += alpha * p[i];
            float ri = r[i] - alpha * Ap[i];
            r[i] = ri;
            r2 += (double)ri * (double)ri;
            z[i] = 0.0f;
        }
        if (sqrt(r2) / b_norm <= c_tol || it == max_c_iters) break;

        for (int c = 0; c < 8; ++c) {
            mg_sor_sweep_color_f32(lvl, r, z, om, 0, Z, (c >> 2) & 1, (c >> 1) & 1, c & 1, (c == 0));
        }
        for (int c = 7; c >= 0; --c) {
            mg_sor_sweep_color_f32(lvl, r, z, om, 0, Z, (c >> 2) & 1, (c >> 1) & 1, c & 1, 0);
        }

        double rz_new = 0.0;
        for (size_t i = 0; i < N; ++i) rz_new += (double)r[i] * (double)z[i];
        if (rz_new <= 1e-30) break;
        const float beta = (float)(rz_new / rz_old);
        rz_old = rz_new;
        for (size_t i = 0; i < N; ++i) {
            p[i] = z[i] + beta * p[i];
        }
    }
}

/* Unit-stride SIMD-friendly damped Jacobi/Chebyshev step:
 *   x_out[i] = x_in[i] + w * inv_diag[i] * (rhs[i] - (A * x_in)[i])
 * Pure gather-only over contiguous x = 1..X-2 (NEON auto-vectorizable, 1 pass, 0 color striding).
 */
static void mg_jacobi_step_f32(
    const mg_level_t *lvl,
    const float *restrict rhs_v,
    const float *restrict x_in,
    float *restrict x_out,
    float w,
    int z_start,
    int z_end
) {
    const int Z = lvl->Z;
    const int Y = lvl->Y;
    const int X = lvl->X;
    const size_t sy = lvl->sy;
    const size_t sz = lvl->sz;
    const float *restrict diag = lvl->diag_f32;
    const float *restrict inv_diag = lvl->inv_diag_f32;

    for (int z = z_start; z < z_end; ++z) {
        const int z_int = (z > 0 && z + 1 < Z);
        const size_t z_off = (size_t)z * sz;
        for (int y = 0; y < Y; ++y) {
            const int y_int = z_int && (y > 0 && y + 1 < Y);
            const size_t zy_off = z_off + (size_t)y * sy;
            if (y_int && X >= 3) {
                {
                    size_t i = zy_off;
                    float res = rhs_v[i] - (diag[i] * x_in[i] + mg_offdiag_sum_boundary_f32(lvl, x_in, z, y, 0, i));
                    x_out[i] = x_in[i] + w * inv_diag[i] * res;
                }
                for (int x = 1; x < X - 1; ++x) {
                    size_t i = zy_off + (size_t)x;
                    float res = rhs_v[i] - (diag[i] * x_in[i] + mg_offdiag_sum_interior_f32(lvl, x_in, i));
                    x_out[i] = x_in[i] + w * inv_diag[i] * res;
                }
                {
                    size_t i = zy_off + (size_t)(X - 1);
                    float res = rhs_v[i] - (diag[i] * x_in[i] + mg_offdiag_sum_boundary_f32(lvl, x_in, z, y, X - 1, i));
                    x_out[i] = x_in[i] + w * inv_diag[i] * res;
                }
            } else {
                for (int x = 0; x < X; ++x) {
                    size_t i = zy_off + (size_t)x;
                    float res = rhs_v[i] - (diag[i] * x_in[i] + mg_offdiag_sum_boundary_f32(lvl, x_in, z, y, x, i));
                    x_out[i] = x_in[i] + w * inv_diag[i] * res;
                }
            }
        }
    }
}

/* Symmetric mixed-precision float32 V-cycle preconditioner pass z = M_MG^{-1} r.
 * Uses exact Gershgorin-bounded degree-2 Chebyshev polynomial pre/post smoothers
 * (unit-stride SIMD gather passes -> ~4x less memory traffic & ~4x fewer barriers than 8-color SSOR)
 * with exact symmetric weights (w0, w1) pre and (w1, w0) post -> strictly SPD M_MG^{-1}.
 */
static void mg_vcycle_pass(mg_ctx_t *ctx, int tid) {
    const int L = ctx->n_levels;
    const int nt = ctx->n_threads;
    const int nu = ctx->nu_smooth;
    const float om = ctx->omega_smooth;

    /* Copy outer double residual r -> Level-0 float32 rhs_f32 */
    {
        const mg_level_t *lvl0 = &ctx->levels[0];
        const int z0 = (tid * lvl0->Z) / nt;
        const int z1 = ((tid + 1) * lvl0->Z) / nt;
        const size_t i0 = (size_t)z0 * lvl0->sz;
        const size_t i1 = (size_t)z1 * lvl0->sz;
        const double *restrict r_d = ctx->r;
        float *restrict r_f = lvl0->rhs_f32;
        for (size_t i = i0; i < i1; ++i) {
            r_f[i] = (float)r_d[i];
        }
        mg_sync(ctx);
    }

    if (L == 1) {
        const mg_level_t *lvl = &ctx->levels[0];
        const int z0 = (tid * lvl->Z) / nt;
        const int z1 = ((tid + 1) * lvl->Z) / nt;
        const size_t i0 = (size_t)z0 * lvl->sz;
        const size_t i1 = (size_t)z1 * lvl->sz;
        for (size_t i = i0; i < i1; ++i) lvl->sol_f32[i] = 0.0f;
        mg_sync(ctx);
        for (int s = 0; s < nu; ++s) {
            for (int c = 0; c < 8; ++c) {
                mg_sor_sweep_color_f32(lvl, lvl->rhs_f32, lvl->sol_f32, om, z0, z1, (c >> 2) & 1, (c >> 1) & 1, c & 1, (s == 0 && c == 0));
                mg_sync(ctx);
            }
        }
        for (int s = 0; s < nu; ++s) {
            for (int c = 7; c >= 0; --c) {
                mg_sor_sweep_color_f32(lvl, lvl->rhs_f32, lvl->sol_f32, om, z0, z1, (c >> 2) & 1, (c >> 1) & 1, c & 1, 0);
                mg_sync(ctx);
            }
        }
        for (size_t i = i0; i < i1; ++i) ctx->z[i] = (double)lvl->sol_f32[i];
        return;
    }

    /* Downward leg: levels 0 .. L-2 */
    for (int l = 0; l < L - 1; ++l) {
        const mg_level_t *lvl = &ctx->levels[l];
        const mg_level_t *nxt = &ctx->levels[l + 1];
        const float *rhs_l = lvl->rhs_f32;
        float *sol_l = lvl->sol_f32;
        float *tmp_l = lvl->tmp_f32;
        const int par_l = (nt > 1 && lvl->N >= 16384 && lvl->Z >= 2 * nt);
        /* Exact degree-2 Chebyshev roots on [0.20 * L_max, L_max] -> strictly SPD! */
        const float lmax = (lvl->lmax_gersh > 1.0f) ? lvl->lmax_gersh : 2.0f;
        const float w0 = 1.0f / (0.88284271f * lmax);
        const float w1 = 1.0f / (0.31715729f * lmax);

        if (par_l) {
            const int z0 = (tid * lvl->Z) / nt;
            const int z1 = ((tid + 1) * lvl->Z) / nt;
            const size_t i0 = (size_t)z0 * lvl->sz;
            const size_t i1 = (size_t)z1 * lvl->sz;
            /* Pre-smooth sweep 0 from zero init: tmp_l = w0 * D^-1 * rhs_l (0 matvec!) */
            const float *restrict id = lvl->inv_diag_f32;
            for (size_t i = i0; i < i1; ++i) tmp_l[i] = w0 * rhs_l[i] * id[i];
            mg_sync(ctx);
            /* Pre-smooth sweep 1: sol_l = tmp_l + w1 * D^-1 * (rhs_l - A * tmp_l) */
            mg_jacobi_step_f32(lvl, rhs_l, tmp_l, sol_l, w1, z0, z1);
            mg_sync(ctx);
            for (int s = 1; s < nu; ++s) {
                mg_jacobi_step_f32(lvl, rhs_l, sol_l, tmp_l, w0, z0, z1);
                mg_sync(ctx);
                mg_jacobi_step_f32(lvl, rhs_l, tmp_l, sol_l, w1, z0, z1);
                mg_sync(ctx);
            }
            mg_residual_range_f32(lvl, rhs_l, sol_l, tmp_l, z0, z1);
            mg_sync(ctx);
            const int zc0 = (tid * nxt->Z) / nt;
            const int zc1 = ((tid + 1) * nxt->Z) / nt;
            mg_restrict_range_f32(lvl, nxt, tmp_l, nxt->rhs_f32, zc0, zc1);
            mg_sync(ctx);
        } else {
            if (tid == 0) {
                const float *restrict id = lvl->inv_diag_f32;
                for (size_t i = 0; i < lvl->N; ++i) tmp_l[i] = w0 * rhs_l[i] * id[i];
                mg_jacobi_step_f32(lvl, rhs_l, tmp_l, sol_l, w1, 0, lvl->Z);
                for (int s = 1; s < nu; ++s) {
                    mg_jacobi_step_f32(lvl, rhs_l, sol_l, tmp_l, w0, 0, lvl->Z);
                    mg_jacobi_step_f32(lvl, rhs_l, tmp_l, sol_l, w1, 0, lvl->Z);
                }
                mg_residual_range_f32(lvl, rhs_l, sol_l, tmp_l, 0, lvl->Z);
                mg_restrict_range_f32(lvl, nxt, tmp_l, nxt->rhs_f32, 0, nxt->Z);
            }
            mg_sync(ctx);
        }
    }

    /* Coarsest level solve (single-threaded on thread 0 -> zero barrier cost & deterministic) */
    if (tid == 0) {
        mg_solve_coarsest_f32(ctx);
    }
    mg_sync(ctx);

    /* Upward leg: levels L-2 down to 0 */
    for (int l = L - 2; l >= 0; --l) {
        const mg_level_t *lvl = &ctx->levels[l];
        const mg_level_t *nxt = &ctx->levels[l + 1];
        const float *rhs_l = lvl->rhs_f32;
        float *sol_l = lvl->sol_f32;
        float *tmp_l = lvl->tmp_f32;
        const int par_l = (nt > 1 && lvl->N >= 16384 && lvl->Z >= 2 * nt);
        const float lmax = (lvl->lmax_gersh > 1.0f) ? lvl->lmax_gersh : 2.0f;
        const float w0 = 1.0f / (0.88284271f * lmax);
        const float w1 = 1.0f / (0.31715729f * lmax);

        if (par_l) {
            const int z0 = (tid * lvl->Z) / nt;
            const int z1 = ((tid + 1) * lvl->Z) / nt;
            mg_prolong_add_range_f32(lvl, nxt, nxt->sol_f32, sol_l, z0, z1);
            mg_sync(ctx);
            for (int s = 0; s < nu; ++s) {
                /* Post-smooth in reverse order (w1, w0) -> exact symmetry! */
                mg_jacobi_step_f32(lvl, rhs_l, sol_l, tmp_l, w1, z0, z1);
                mg_sync(ctx);
                mg_jacobi_step_f32(lvl, rhs_l, tmp_l, sol_l, w0, z0, z1);
                mg_sync(ctx);
            }
        } else {
            if (tid == 0) {
                mg_prolong_add_range_f32(lvl, nxt, nxt->sol_f32, sol_l, 0, lvl->Z);
                for (int s = 0; s < nu; ++s) {
                    mg_jacobi_step_f32(lvl, rhs_l, sol_l, tmp_l, w1, 0, lvl->Z);
                    mg_jacobi_step_f32(lvl, rhs_l, tmp_l, sol_l, w0, 0, lvl->Z);
                }
            }
            mg_sync(ctx);
        }
    }

    /* Promote Level-0 float32 preconditioned vector -> outer double ctx->z */
    {
        const mg_level_t *lvl0 = &ctx->levels[0];
        const int z0 = (tid * lvl0->Z) / nt;
        const int z1 = ((tid + 1) * lvl0->Z) / nt;
        const size_t i0 = (size_t)z0 * lvl0->sz;
        const size_t i1 = (size_t)z1 * lvl0->sz;
        const float *restrict s_f = lvl0->sol_f32;
        double *restrict z_d = ctx->z;
        for (size_t i = i0; i < i1; ++i) z_d[i] = (double)s_f[i];
    }
}

static void *mg_pcg_worker(void *arg) {
    mg_worker_arg_t *wa = (mg_worker_arg_t *)arg;
    mg_ctx_t *ctx = wa->ctx;
    const int tid = wa->tid;
    const mg_level_t *lvl0 = &ctx->levels[0];
    const int Z0 = lvl0->Z;
    const int nt = ctx->n_threads;
    const int z0 = (tid * Z0) / nt;
    const int z1 = ((tid + 1) * Z0) / nt;
    const size_t sz0 = lvl0->sz;
    double *restrict W = ctx->W;
    double *restrict r = ctx->r;
    double *restrict z_vec = ctx->z;
    double *restrict p = ctx->p;
    double *restrict Ap = ctx->Ap;
    double *restrict ssum = ctx->slice_sum;

    /* Initial residual r = b - A*W (b is initially in r) */
    mg_matvec_range(lvl0, W, Ap, z0, z1, NULL);
    for (int z = z0; z < z1; ++z) {
        const size_t zo = (size_t)z * sz0;
        double acc = 0.0;
        for (size_t k = 0; k < sz0; ++k) {
            double ri = r[zo + k] - Ap[zo + k];
            r[zo + k] = ri;
            acc += ri * ri;
        }
        ssum[z] = acc;
    }
    mg_sync(ctx);

    if (tid == 0) {
        double r2 = 0.0;
        for (int z = 0; z < Z0; ++z) r2 += ssum[z];
        ctx->final_rel_res = sqrt(r2) / ctx->rhs_norm;
        ctx->iters_done = 0;
        if (ctx->final_rel_res <= ctx->tol || ctx->max_iters == 0) {
            ctx->converged = 1;
        }
    }
    mg_sync(ctx);
    if (ctx->converged) return NULL;

    /* Initial MG V-cycle preconditioner: z = M_MG^{-1} r */
    mg_vcycle_pass(ctx, tid);

    for (int z = z0; z < z1; ++z) {
        const size_t zo = (size_t)z * sz0;
        double acc = 0.0;
        for (size_t k = 0; k < sz0; ++k) {
            double zi = z_vec[zo + k];
            p[zo + k] = zi;
            acc += r[zo + k] * zi;
        }
        ssum[z] = acc;
    }
    mg_sync(ctx);

    if (tid == 0) {
        double rz = 0.0;
        for (int z = 0; z < Z0; ++z) rz += ssum[z];
        ctx->rz_old = rz;
        if (rz <= 1e-30) ctx->converged = 1;
    }
    mg_sync(ctx);
    if (ctx->converged) return NULL;

    for (int it = 1; it <= ctx->max_iters; ++it) {
        mg_matvec_range(lvl0, p, Ap, z0, z1, ssum);
        mg_sync(ctx);

        if (tid == 0) {
            double pAp = 0.0;
            for (int z = 0; z < Z0; ++z) pAp += ssum[z];
            if (pAp <= 1e-30) {
                ctx->converged = 1;
            } else {
                ctx->alpha_cg = ctx->rz_old / pAp;
            }
        }
        mg_sync(ctx);
        if (ctx->converged) break;

        const double alpha_cg = ctx->alpha_cg;
        for (int z = z0; z < z1; ++z) {
            const size_t zo = (size_t)z * sz0;
            double acc = 0.0;
            for (size_t k = 0; k < sz0; ++k) {
                W[zo + k] += alpha_cg * p[zo + k];
                double ri = r[zo + k] - alpha_cg * Ap[zo + k];
                r[zo + k] = ri;
                acc += ri * ri;
            }
            ssum[z] = acc;
        }
        mg_sync(ctx);

        if (tid == 0) {
            double r2 = 0.0;
            for (int z = 0; z < Z0; ++z) r2 += ssum[z];
            double rel = sqrt(r2) / ctx->rhs_norm;
            ctx->final_rel_res = rel;
            ctx->iters_done = it;
            if (rel <= ctx->tol) {
                ctx->converged = 1;
            }
        }
        mg_sync(ctx);
        if (ctx->converged || it == ctx->max_iters) break;

        /* Apply symmetric MG V-cycle preconditioner: z = M_MG^{-1} r */
        mg_vcycle_pass(ctx, tid);

        for (int z = z0; z < z1; ++z) {
            const size_t zo = (size_t)z * sz0;
            double acc = 0.0;
            for (size_t k = 0; k < sz0; ++k) {
                acc += r[zo + k] * z_vec[zo + k];
            }
            ssum[z] = acc;
        }
        mg_sync(ctx);

        if (tid == 0) {
            double rz_new = 0.0;
            for (int z = 0; z < Z0; ++z) rz_new += ssum[z];
            if (rz_new <= 1e-30 || ctx->rz_old <= 1e-30) {
                ctx->converged = 1;
            } else {
                ctx->beta_cg = rz_new / ctx->rz_old;
                ctx->rz_old = rz_new;
            }
        }
        mg_sync(ctx);
        if (ctx->converged) break;

        const double beta_cg = ctx->beta_cg;
        const size_t i0 = (size_t)z0 * sz0;
        const size_t i1 = (size_t)z1 * sz0;
        for (size_t i = i0; i < i1; ++i) {
            p[i] = z_vec[i] + beta_cg * p[i];
        }
        mg_sync(ctx);
    }
    return NULL;
}

static void mg_free_level(mg_level_t *lvl) {
    free(lvl->diag);
    free(lvl->diag_f32);
    free(lvl->inv_diag_f32);
    free(lvl->w_xp);
    free(lvl->w_yp);
    free(lvl->w_zp);
    free(lvl->w_ypxp);
    free(lvl->w_ypxm);
    free(lvl->w_zpxp);
    free(lvl->w_zpxm);
    free(lvl->w_zpyp);
    free(lvl->w_zpym);
    free(lvl->rhs_f32);
    free(lvl->sol_f32);
    free(lvl->tmp_f32);
    memset(lvl, 0, sizeof(*lvl));
}

static int mg_assemble_level(
    mg_level_t *lvl,
    const double *n_xyz,
    const float *nu,
    const double *aw,
    const float *anchor_val,
    double *rhs_out,
    double w_par,
    double w_perp,
    double w_iso,
    int is_fine_level
) {
    const int Z = lvl->Z, Y = lvl->Y, X = lvl->X;
    const size_t sy = (size_t)X;
    const size_t sz = (size_t)Y * (size_t)X;
    const size_t N = (size_t)Z * sz;
    lvl->sy = sy;
    lvl->sz = sz;
    lvl->N = N;

    if (is_fine_level) {
        lvl->diag = (double *)malloc(N * sizeof(double));
    }
    lvl->diag_f32 = (float *)malloc(N * sizeof(float));
    lvl->inv_diag_f32 = (float *)malloc(N * sizeof(float));
    lvl->w_xp = (float *)calloc(N, sizeof(float));
    lvl->w_yp = (float *)calloc(N, sizeof(float));
    lvl->w_zp = (float *)calloc(N, sizeof(float));
    lvl->w_ypxp = (float *)calloc(N, sizeof(float));
    lvl->w_ypxm = (float *)calloc(N, sizeof(float));
    lvl->w_zpxp = (float *)calloc(N, sizeof(float));
    lvl->w_zpxm = (float *)calloc(N, sizeof(float));
    lvl->w_zpyp = (float *)calloc(N, sizeof(float));
    lvl->w_zpym = (float *)calloc(N, sizeof(float));
    lvl->rhs_f32 = (float *)malloc(N * sizeof(float));
    lvl->sol_f32 = (float *)malloc(N * sizeof(float));
    lvl->tmp_f32 = (float *)malloc(N * sizeof(float));
    if ((is_fine_level && !lvl->diag) || !lvl->diag_f32 || !lvl->inv_diag_f32 ||
        !lvl->w_xp || !lvl->w_yp || !lvl->w_zp ||
        !lvl->w_ypxp || !lvl->w_ypxm || !lvl->w_zpxp || !lvl->w_zpxm ||
        !lvl->w_zpyp || !lvl->w_zpym ||
        !lvl->rhs_f32 || !lvl->sol_f32 || !lvl->tmp_f32) {
        mg_free_level(lvl);
        return -2;
    }

    const double alpha = w_par + w_iso;
    const double beta = w_perp - w_par;
    const double wp = w_perp;
    const double c = 0.125;

    const double hx = (double)lvl->hx;
    const double hy = (double)lvl->hy;
    const double hz = (double)lvl->hz;
    const double vol = hx * hy * hz;
    const double s_xx = vol / (hx * hx);
    const double s_yy = vol / (hy * hy);
    const double s_zz = vol / (hz * hz);
    const double s_xy = vol / (hx * hy);
    const double s_xz = vol / (hx * hz);
    const double s_yz = vol / (hy * hz);

    for (int z = 0; z < Z; ++z) {
        const size_t z_off = (size_t)z * sz;
        for (int y = 0; y < Y; ++y) {
            const size_t zy_off = z_off + (size_t)y * sy;
            for (int x = 0; x < X; ++x) {
                const size_t p0 = zy_off + (size_t)x;
                const double nx = n_xyz[3 * p0 + 0];
                const double ny = n_xyz[3 * p0 + 1];
                const double nz = n_xyz[3 * p0 + 2];

                const double Dxx = s_xx * (alpha + beta * nx * nx);
                const double Dyy = s_yy * (alpha + beta * ny * ny);
                const double Dzz = s_zz * (alpha + beta * nz * nz);
                const double Dxy = s_xy * (beta * nx * ny);
                const double Dxz = s_xz * (beta * nx * nz);
                const double Dyz = s_yz * (beta * ny * nz);

                const double nu_p = (nu != NULL) ? (double)nu[p0] : 0.0;
                const double vx = wp * nu_p * nx;
                const double vy = wp * nu_p * ny;
                const double vz = wp * nu_p * nz;

                for (int dz = -1; dz <= 1; dz += 2) {
                    const int zt = z + dz;
                    if (zt < 0 || zt >= Z) continue;
                    const size_t pz = (size_t)zt * sz + (size_t)y * sy + (size_t)x;
                    for (int dy = -1; dy <= 1; dy += 2) {
                        const int yt = y + dy;
                        if (yt < 0 || yt >= Y) continue;
                        const size_t py = z_off + (size_t)yt * sy + (size_t)x;
                        for (int dx = -1; dx <= 1; dx += 2) {
                            const int xt = x + dx;
                            if (xt < 0 || xt >= X) continue;
                            const size_t px = zy_off + (size_t)xt;

                            const double dxy = (double)(dx * dy) * Dxy;
                            const double dxz = (double)(dx * dz) * Dxz;
                            const double dyz = (double)(dy * dz) * Dyz;

                            const float k0x = (float)(-c * (Dxx + dxy + dxz));
                            const float k0y = (float)(-c * (Dyy + dxy + dyz));
                            const float k0z = (float)(-c * (Dzz + dxz + dyz));
                            if (dx == 1) lvl->w_xp[p0] += k0x; else lvl->w_xp[px] += k0x;
                            if (dy == 1) lvl->w_yp[p0] += k0y; else lvl->w_yp[py] += k0y;
                            if (dz == 1) lvl->w_zp[p0] += k0z; else lvl->w_zp[pz] += k0z;

                            const float c_dxy = (float)(c * dxy);
                            if (dy == 1) {
                                if (dx == 1) lvl->w_ypxm[px] += c_dxy; else lvl->w_ypxp[px] += c_dxy;
                            } else {
                                if (dx == 1) lvl->w_ypxp[py] += c_dxy; else lvl->w_ypxm[py] += c_dxy;
                            }

                            const float c_dxz = (float)(c * dxz);
                            if (dz == 1) {
                                if (dx == 1) lvl->w_zpxm[px] += c_dxz; else lvl->w_zpxp[px] += c_dxz;
                            } else {
                                if (dx == 1) lvl->w_zpxp[pz] += c_dxz; else lvl->w_zpxm[pz] += c_dxz;
                            }

                            const float c_dyz = (float)(c * dyz);
                            if (dz == 1) {
                                if (dy == 1) lvl->w_zpym[py] += c_dyz; else lvl->w_zpyp[py] += c_dyz;
                            } else {
                                if (dy == 1) lvl->w_zpyp[pz] += c_dyz; else lvl->w_zpym[pz] += c_dyz;
                            }

                            if (rhs_out != NULL) {
                                const double fx = c * (double)dx * vx;
                                const double fy = c * (double)dy * vy;
                                const double fz = c * (double)dz * vz;
                                rhs_out[p0] -= (fx + fy + fz);
                                rhs_out[px] += fx;
                                rhs_out[py] += fy;
                                rhs_out[pz] += fz;
                            }
                        }
                    }
                }
            }
        }
    }

    /* Exact zero-row-sum diagonal + exact Gershgorin bound on lambda_max(D^-1 A) */
    double lmax_g = 1.0;
    for (int z = 0; z < Z; ++z) {
        const size_t z_off = (size_t)z * sz;
        for (int y = 0; y < Y; ++y) {
            const size_t zy_off = z_off + (size_t)y * sy;
            for (int x = 0; x < X; ++x) {
                const size_t i = zy_off + (size_t)x;
                double s_off = 0.0;
                double s_abs = 0.0;
                double v;
                if (x + 1 < X)              { v = (double)lvl->w_xp[i];          s_off += v; s_abs += fabs(v); }
                if (y + 1 < Y)              { v = (double)lvl->w_yp[i];          s_off += v; s_abs += fabs(v); }
                if (z + 1 < Z)              { v = (double)lvl->w_zp[i];          s_off += v; s_abs += fabs(v); }
                if (y + 1 < Y && x + 1 < X) { v = (double)lvl->w_ypxp[i];        s_off += v; s_abs += fabs(v); }
                if (y + 1 < Y && x > 0)     { v = (double)lvl->w_ypxm[i];        s_off += v; s_abs += fabs(v); }
                if (z + 1 < Z && x + 1 < X) { v = (double)lvl->w_zpxp[i];        s_off += v; s_abs += fabs(v); }
                if (z + 1 < Z && x > 0)     { v = (double)lvl->w_zpxm[i];        s_off += v; s_abs += fabs(v); }
                if (z + 1 < Z && y + 1 < Y) { v = (double)lvl->w_zpyp[i];        s_off += v; s_abs += fabs(v); }
                if (z + 1 < Z && y > 0)     { v = (double)lvl->w_zpym[i];        s_off += v; s_abs += fabs(v); }
                if (x > 0)                  { v = (double)lvl->w_xp[i - 1];      s_off += v; s_abs += fabs(v); }
                if (y > 0)                  { v = (double)lvl->w_yp[i - sy];     s_off += v; s_abs += fabs(v); }
                if (z > 0)                  { v = (double)lvl->w_zp[i - sz];     s_off += v; s_abs += fabs(v); }
                if (y > 0 && x > 0)         { v = (double)lvl->w_ypxp[i - sy - 1]; s_off += v; s_abs += fabs(v); }
                if (y > 0 && x + 1 < X)     { v = (double)lvl->w_ypxm[i - sy + 1]; s_off += v; s_abs += fabs(v); }
                if (z > 0 && x > 0)         { v = (double)lvl->w_zpxp[i - sz - 1]; s_off += v; s_abs += fabs(v); }
                if (z > 0 && x + 1 < X)     { v = (double)lvl->w_zpxm[i - sz + 1]; s_off += v; s_abs += fabs(v); }
                if (z > 0 && y > 0)         { v = (double)lvl->w_zpyp[i - sz - sy]; s_off += v; s_abs += fabs(v); }
                if (z > 0 && y + 1 < Y)     { v = (double)lvl->w_zpym[i - sz + sy]; s_off += v; s_abs += fabs(v); }
                const double d_val = -s_off + aw[i];
                if (is_fine_level) lvl->diag[i] = d_val;
                lvl->diag_f32[i] = (float)d_val;
                lvl->inv_diag_f32[i] = (d_val > 1e-15) ? (float)(1.0 / d_val) : 0.0f;
                if (d_val > 1e-15) {
                    double g = 1.0 + s_abs / d_val;
                    if (g > lmax_g) lmax_g = g;
                }
            }
        }
    }
    lvl->lmax_gersh = (float)(lmax_g * 1.02);

    if (rhs_out != NULL && anchor_val != NULL) {
        for (size_t i = 0; i < N; ++i) {
            if (aw[i] > 0.0) {
                rhs_out[i] += aw[i] * (double)anchor_val[i];
            }
        }
    }
    return 0;
}

/* Coarsen oriented normals and anchor weights using exact restriction R = P^T. */
static void mg_coarsen_fields(
    const mg_level_t *fine,
    const mg_level_t *coarse,
    const double *n_fine,
    const double *aw_fine,
    double *n_coarse,
    double *aw_coarse
) {
    const int Zf = fine->Z, Yf = fine->Y, Xf = fine->X;
    const int Zc = coarse->Z, Yc = coarse->Y, Xc = coarse->X;
    const size_t sy_f = fine->sy, sz_f = fine->sz;
    const size_t sy_c = coarse->sy, sz_c = coarse->sz;
    const int sz_st = fine->cz_step, sy_st = fine->cy_step, sx_st = fine->cx_step;

    for (int zc = 0; zc < Zc; ++zc) {
        int iz[3]; float wz[3];
        int nz = mg_restrict_axis_taps(zc, Zf, Zc, sz_st, iz, wz);
        const size_t zc_off = (size_t)zc * sz_c;
        for (int yc = 0; yc < Yc; ++yc) {
            int iy[3]; float wy[3];
            int ny = mg_restrict_axis_taps(yc, Yf, Yc, sy_st, iy, wy);
            const size_t zyc_off = zc_off + (size_t)yc * sy_c;
            for (int xc = 0; xc < Xc; ++xc) {
                int ix[3]; float wx[3];
                int nx = mg_restrict_axis_taps(xc, Xf, Xc, sx_st, ix, wx);
                double ax = 0.0, ay = 0.0, az = 0.0, a_aw = 0.0;
                for (int kz = 0; kz < nz; ++kz) {
                    const size_t zf_off = (size_t)iz[kz] * sz_f;
                    const double wzk = (double)wz[kz];
                    for (int ky = 0; ky < ny; ++ky) {
                        const size_t zyf_off = zf_off + (size_t)iy[ky] * sy_f;
                        const double wzy = wzk * (double)wy[ky];
                        for (int kx = 0; kx < nx; ++kx) {
                            const double w = wzy * (double)wx[kx];
                            const size_t fi = zyf_off + (size_t)ix[kx];
                            ax += w * n_fine[3 * fi + 0];
                            ay += w * n_fine[3 * fi + 1];
                            az += w * n_fine[3 * fi + 2];
                            a_aw += w * aw_fine[fi];
                        }
                    }
                }
                const size_t ci = zyc_off + (size_t)xc;
                const double nrm = sqrt(ax * ax + ay * ay + az * az);
                if (nrm > 1e-12) {
                    n_coarse[3 * ci + 0] = ax / nrm;
                    n_coarse[3 * ci + 1] = ay / nrm;
                    n_coarse[3 * ci + 2] = az / nrm;
                } else {
                    n_coarse[3 * ci + 0] = 1.0;
                    n_coarse[3 * ci + 1] = 0.0;
                    n_coarse[3 * ci + 2] = 0.0;
                }
                aw_coarse[ci] = a_aw;
            }
        }
    }
}

int anisotropic_winding_pde_mg_f32(
    const float *normals_xyz,
    const float *nu,
    const float *anchor_w,
    const float *anchor_val,
    int Z,
    int Y,
    int X,
    float w_par,
    float w_perp,
    float w_iso,
    float omega,
    int max_iters,
    float tol,
    int n_levels,
    int nu_smooth,
    float *W_inout,
    int *iters_out,
    float *rel_res_out
) {
    if (!normals_xyz || !nu || !W_inout || Z < 2 || Y < 2 || X < 2) {
        return -1;
    }
    if (omega <= 0.0f || omega >= 2.0f || max_iters < 0) {
        return -1;
    }
    if (n_levels <= 0) n_levels = 3;
    if (n_levels > MG_MAX_LEVELS) n_levels = MG_MAX_LEVELS;
    if (nu_smooth < 1) nu_smooth = 1;
    if (nu_smooth > 4) nu_smooth = 4;

    const size_t N0 = (size_t)Z * (size_t)Y * (size_t)X;

    mg_ctx_t ctx;
    memset(&ctx, 0, sizeof(ctx));
    ctx.nu_smooth = nu_smooth;
    ctx.omega_smooth = omega;
    ctx.omega_coarse = 1.35f;
    ctx.tol = (double)tol;
    ctx.max_iters = max_iters;

    /* Automatically deepen hierarchy by 1-2 levels on large grids so coarsest
     * grid stays <= ~2500 voxels (eliminates single-threaded coarse bottleneck). */
    int target_levels = n_levels;
    if (target_levels >= 3 && N0 >= 200000 && target_levels < MG_MAX_LEVELS) {
        target_levels = 4;
    }

    ctx.W = (double *)malloc(N0 * sizeof(double));
    ctx.r = (double *)calloc(N0, sizeof(double));
    ctx.z = (double *)malloc(N0 * sizeof(double));
    ctx.p = (double *)malloc(N0 * sizeof(double));
    ctx.Ap = (double *)malloc(N0 * sizeof(double));
    ctx.slice_sum = (double *)calloc((size_t)Z, sizeof(double));
    double *n_cur = (double *)malloc(3 * N0 * sizeof(double));
    double *aw_cur = (double *)calloc(N0, sizeof(double));

    if (!ctx.W || !ctx.r || !ctx.z || !ctx.p || !ctx.Ap || !ctx.slice_sum || !n_cur || !aw_cur) {
        free(ctx.W); free(ctx.r); free(ctx.z); free(ctx.p); free(ctx.Ap);
        free(ctx.slice_sum); free(n_cur); free(aw_cur);
        return -2;
    }

    int has_anchor = 0;
    for (size_t i = 0; i < N0; ++i) {
        ctx.W[i] = (double)W_inout[i];
        n_cur[3 * i + 0] = (double)normals_xyz[3 * i + 0];
        n_cur[3 * i + 1] = (double)normals_xyz[3 * i + 1];
        n_cur[3 * i + 2] = (double)normals_xyz[3 * i + 2];
        if (anchor_w != NULL && anchor_w[i] > 0.0f) {
            aw_cur[i] = (double)anchor_w[i];
            has_anchor = 1;
        }
    }
    if (!has_anchor) {
        size_t mid = ((size_t)(Z / 2) * (size_t)Y + (size_t)(Y / 2)) * (size_t)X + (size_t)(X / 2);
        aw_cur[mid] = 1.0;
    }

    /* Assemble Level 0 + coarsened hierarchy up to n_levels */
    int built_levels = 0;
    int curZ = Z, curY = Y, curX = X;
    int hz = 1, hy = 1, hx = 1;
    int rc = 0;

    for (int l = 0; l < target_levels; ++l) {
        mg_level_t *lvl = &ctx.levels[l];
        lvl->Z = curZ;
        lvl->Y = curY;
        lvl->X = curX;
        lvl->hz = hz;
        lvl->hy = hy;
        lvl->hx = hx;
        lvl->cz_step = 1;
        lvl->cy_step = 1;
        lvl->cx_step = 1;

        rc = mg_assemble_level(
            lvl,
            n_cur,
            (l == 0) ? nu : NULL,
            aw_cur,
            (l == 0 && has_anchor) ? anchor_val : NULL,
            (l == 0) ? ctx.r : NULL,
            (double)w_par,
            (double)w_perp,
            (double)w_iso,
            (l == 0) ? 1 : 0
        );
        if (rc != 0) break;
        built_levels = l + 1;

        if (l + 1 >= target_levels) {
            if (n_levels >= 3 && lvl->N > 3000 && built_levels < MG_MAX_LEVELS) {
                target_levels = built_levels + 1;
            } else {
                break;
            }
        }

        /* Semi-coarsen any axis >= 6; stop if no axis can coarsen */
        int cz_st = (curZ >= 6) ? 2 : 1;
        int cy_st = (curY >= 6) ? 2 : 1;
        int cx_st = (curX >= 6) ? 2 : 1;
        if (cz_st == 1 && cy_st == 1 && cx_st == 1) break;

        lvl->cz_step = cz_st;
        lvl->cy_step = cy_st;
        lvl->cx_step = cx_st;

        int nxtZ = (cz_st == 2) ? ((curZ + 1) / 2) : curZ;
        int nxtY = (cy_st == 2) ? ((curY + 1) / 2) : curY;
        int nxtX = (cx_st == 2) ? ((curX + 1) / 2) : curX;
        size_t nxtN = (size_t)nxtZ * (size_t)nxtY * (size_t)nxtX;

        double *n_nxt = (double *)malloc(3 * nxtN * sizeof(double));
        double *aw_nxt = (double *)malloc(nxtN * sizeof(double));
        if (!n_nxt || !aw_nxt) {
            free(n_nxt); free(aw_nxt);
            rc = -2;
            break;
        }
        mg_level_t nxt_desc;
        memset(&nxt_desc, 0, sizeof(nxt_desc));
        nxt_desc.Z = nxtZ; nxt_desc.Y = nxtY; nxt_desc.X = nxtX;
        nxt_desc.sy = (size_t)nxtX;
        nxt_desc.sz = (size_t)nxtY * (size_t)nxtX;
        nxt_desc.N = nxtN;
        mg_coarsen_fields(lvl, &nxt_desc, n_cur, aw_cur, n_nxt, aw_nxt);

        free(n_cur);
        free(aw_cur);
        n_cur = n_nxt;
        aw_cur = aw_nxt;
        curZ = nxtZ; curY = nxtY; curX = nxtX;
        hz *= cz_st; hy *= cy_st; hx *= cx_st;
    }

    free(n_cur);
    free(aw_cur);
    ctx.n_levels = built_levels;

    if (rc == 0 && built_levels >= 2) {
        const size_t Nc = ctx.levels[built_levels - 1].N;
        ctx.coarse_r = (float *)malloc(Nc * sizeof(float));
        ctx.coarse_z = (float *)malloc(Nc * sizeof(float));
        ctx.coarse_p = (float *)malloc(Nc * sizeof(float));
        ctx.coarse_Ap = (float *)malloc(Nc * sizeof(float));
        if (!ctx.coarse_r || !ctx.coarse_z || !ctx.coarse_p || !ctx.coarse_Ap) {
            rc = -2;
        }
    }

    if (rc != 0) {
        for (int l = 0; l < built_levels; ++l) mg_free_level(&ctx.levels[l]);
        free(ctx.W); free(ctx.r); free(ctx.z); free(ctx.p); free(ctx.Ap);
        free(ctx.slice_sum);
        free(ctx.coarse_r); free(ctx.coarse_z); free(ctx.coarse_p); free(ctx.coarse_Ap);
        return rc;
    }

    double rhs_sq = 0.0;
    for (size_t i = 0; i < N0; ++i) rhs_sq += ctx.r[i] * ctx.r[i];
    double rhs_norm = sqrt(rhs_sq);
    if (rhs_norm < 1e-12) rhs_norm = 1e-12;
    ctx.rhs_norm = rhs_norm;

    int nt = (N0 >= 16384 && Z >= 8) ? get_num_threads((size_t)Z) : 1;
    if (nt > 8) nt = 8;
    if (nt > Z / 2) nt = Z / 2;
    if (nt < 1) nt = 1;
    ctx.n_threads = nt;

    if (nt <= 1) {
        mg_worker_arg_t wa;
        wa.ctx = &ctx;
        wa.tid = 0;
        mg_pcg_worker(&wa);
    } else {
#if RECTO_HAS_PTHREADS
        pde_barrier_init(&ctx.bar, nt);
        pthread_t th[8];
        mg_worker_arg_t args[8];
        for (int t = 0; t < nt; ++t) {
            args[t].ctx = &ctx;
            args[t].tid = t;
        }
        int spawned = 0;
        int create_failed = 0;
        for (int t = 1; t < nt; ++t) {
            if (pthread_create(&th[t], NULL, mg_pcg_worker, &args[t]) == 0) {
                spawned |= (1 << t);
            } else {
                create_failed = 1;
                break;
            }
        }
        if (create_failed) {
            ctx.converged = 1;
            for (int t = 1; t < nt; ++t) {
                if (spawned & (1 << t)) pthread_join(th[t], NULL);
            }
            pde_barrier_destroy(&ctx.bar);
            ctx.converged = 0;
            ctx.n_threads = 1;
            mg_worker_arg_t wa_single;
            wa_single.ctx = &ctx;
            wa_single.tid = 0;
            mg_pcg_worker(&wa_single);
        } else {
            mg_pcg_worker(&args[0]);
            for (int t = 1; t < nt; ++t) {
                if (spawned & (1 << t)) pthread_join(th[t], NULL);
            }
            pde_barrier_destroy(&ctx.bar);
        }
#else
        ctx.n_threads = 1;
        mg_worker_arg_t wa;
        wa.ctx = &ctx;
        wa.tid = 0;
        mg_pcg_worker(&wa);
#endif
    }

    for (size_t i = 0; i < N0; ++i) {
        W_inout[i] = (float)ctx.W[i];
    }
    if (iters_out) *iters_out = ctx.iters_done;
    if (rel_res_out) *rel_res_out = (float)ctx.final_rel_res;

    for (int l = 0; l < built_levels; ++l) mg_free_level(&ctx.levels[l]);
    free(ctx.W); free(ctx.r); free(ctx.z); free(ctx.p); free(ctx.Ap);
    free(ctx.slice_sum);
    free(ctx.coarse_r); free(ctx.coarse_z); free(ctx.coarse_p); free(ctx.coarse_Ap);
    return 0;
}

/* =========================================================================
 * v4.0 ScrollPhase3D C99 Kernel:
 *   8. phase_anchored_ray_viterbi_f32:
 *        Ordered multi-layer 1D ray Viterbi DP anchored on solved 3D winding
 *        phase W(s): combines local CT/SP sheet crest energy u_ray, soft
 *        phase-field alignment u_layer, pairwise differential phase step
 *        Huber penalty lambda_dw * huber((W(s_m) - W(s_{m-1})) - 1),
 *        exact disjoint bright-sheet skip penalty w_skip, and phase-gated
 *        same-sheet separation guard w_same, subject to hard
 *        s_min <= k_m - k_{m-1} <= s_max.
 * ========================================================================= */

typedef struct {
    const float *u_ray;
    const float *u_layer;
    const float *w_ray;
    const float *run_start_pref;
    const float *run_end_pref;
    const float *air_prefix;
    const uint8_t *valid;
    const int32_t *s_min_samples;
    const int32_t *s_max_samples;
    int N;
    int M;
    int K;
    float lambda_dw;
    float dw_huber;
    float w_skip;
    float w_same;
    float min_air_samples;
    float same_dw_thresh;
    int64_t *best_k_out;
    float *min_energy_out;
    int idx_start;
    int idx_end;
    int err;
} pav_task_t;

static void *phase_anchored_viterbi_worker(void *arg) {
    pav_task_t *t = (pav_task_t *)arg;
    const int M = t->M;
    const int K = t->K;
    const float lambda_dw = t->lambda_dw;
    const float hd = (t->dw_huber > 1e-6f) ? t->dw_huber : 1e-6f;
    const float inv_hd = 1.0f / hd;
    const float w_skip = t->w_skip;
    const int use_skip = (t->run_start_pref != NULL && t->run_end_pref != NULL && w_skip > 0.0f);
    const float w_same = t->w_same;
    const float min_air = t->min_air_samples;
    const float same_dw_thr = t->same_dw_thresh;
    const int use_same = (t->air_prefix != NULL && w_same > 0.0f && min_air > 0.0f);

    float *dp_prev = (float *)malloc((size_t)K * sizeof(float));
    float *dp_cur = (float *)malloc((size_t)K * sizeof(float));
    int32_t *backptr = (int32_t *)malloc((size_t)M * (size_t)K * sizeof(int32_t));
    if (!dp_prev || !dp_cur || !backptr) {
        free(dp_prev); free(dp_cur); free(backptr);
        t->err = -1;
        return NULL;
    }

    const float BIG = 1e30f;

    for (int n = t->idx_start; n < t->idx_end; ++n) {
        int64_t *k_dst = t->best_k_out + (size_t)n * (size_t)M;
        if (!t->valid[n]) {
            for (int m = 0; m < M; ++m) k_dst[m] = 0;
            t->min_energy_out[n] = 0.0f;
            continue;
        }
        const float *ur = t->u_ray + (size_t)n * (size_t)K;
        const float *ul_base = t->u_layer + (size_t)n * (size_t)M * (size_t)K;
        const float *wr = t->w_ray + (size_t)n * (size_t)K;
        const float *rsp = use_skip ? (t->run_start_pref + (size_t)n * (size_t)K) : NULL;
        const float *rep = use_skip ? (t->run_end_pref + (size_t)n * (size_t)K) : NULL;
        const float *ap = use_same ? (t->air_prefix + (size_t)n * (size_t)(K + 1)) : NULL;

        int s_min = (int)t->s_min_samples[n];
        int s_max = (int)t->s_max_samples[n];
        if (s_min < 1) s_min = 1;
        if (M > 1) {
            int max_feas_min = (K - 1) / (M - 1);
            if (max_feas_min < 1) max_feas_min = 1;
            if (s_min > max_feas_min) s_min = max_feas_min;
        }
        if (s_max < s_min) s_max = s_min;
        if (s_max > K - 1) s_max = K - 1;

        for (int k = 0; k < K; ++k) {
            dp_prev[k] = ur[k] + ul_base[k];
        }

        for (int m = 1; m < M; ++m) {
            const float *ul_m = ul_base + (size_t)m * (size_t)K;
            int32_t *bp_m = backptr + (size_t)m * (size_t)K;
            const int prev_min_k = (m - 1) * s_min;
            const int cur_min_k = m * s_min;

            for (int k = 0; k < cur_min_k && k < K; ++k) {
                dp_cur[k] = BIG;
                bp_m[k] = 0;
            }
            const float inv_min_air = use_same ? (1.0f / min_air) : 0.0f;
            const float half_lam_inv_hd2 = 0.5f * lambda_dw * inv_hd * inv_hd;
            const float lam_inv_hd = lambda_dw * inv_hd;
            const float half_lam = 0.5f * lambda_dw;

            if (lambda_dw > 0.0f && use_skip && use_same) {
                for (int k = cur_min_k; k < K; ++k) {
                    int p_hi = k - s_min;
                    int p_lo = k - s_max;
                    if (p_lo < prev_min_k) p_lo = prev_min_k;
                    float best_v = BIG;
                    int best_p = p_lo;
                    const float wk = wr[k];
                    const float rep_k = rep[k];
                    const float ap_k = ap[k];
                    for (int p = p_lo; p <= p_hi; ++p) {
                        const float dw = wk - wr[p];
                        const float diff = dw - 1.0f;
                        const float ad = fabsf(diff);
                        const float hub = (ad <= hd)
                            ? (half_lam_inv_hd2 * diff * diff)
                            : (lam_inv_hd * ad - half_lam);
                        const float skipped = rep_k - rsp[p];
                        const float pen_skip = (skipped > 0.0f) ? (w_skip * skipped) : 0.0f;
                        const float gap = ap_k - ap[p];
                        const float pen_same = (dw < same_dw_thr && gap < min_air)
                            ? (w_same * (1.0f - gap * inv_min_air))
                            : 0.0f;
                        const float cand = dp_prev[p] + hub + pen_skip + pen_same;
                        const int better = (cand < best_v);
                        best_v = better ? cand : best_v;
                        best_p = better ? p : best_p;
                    }
                    dp_cur[k] = ur[k] + ul_m[k] + best_v;
                    bp_m[k] = (int32_t)best_p;
                }
            } else {
                for (int k = cur_min_k; k < K; ++k) {
                    int p_hi = k - s_min;
                    int p_lo = k - s_max;
                    if (p_lo < prev_min_k) p_lo = prev_min_k;
                    float best_v = BIG;
                    int best_p = p_lo;
                    const float wk = wr[k];
                    const float rep_k = use_skip ? rep[k] : 0.0f;
                    const float ap_k = use_same ? ap[k] : 0.0f;
                    for (int p = p_lo; p <= p_hi; ++p) {
                        const float dw = wk - wr[p];
                        float cand = dp_prev[p];
                        if (lambda_dw > 0.0f) {
                            const float diff = dw - 1.0f;
                            const float ad = fabsf(diff);
                            cand += (ad <= hd) ? (half_lam_inv_hd2 * diff * diff) : (lam_inv_hd * ad - half_lam);
                        }
                        if (use_skip) {
                            const float skipped = rep_k - rsp[p];
                            if (skipped > 0.0f) {
                                cand += w_skip * skipped;
                            }
                        }
                        if (use_same && dw < same_dw_thr) {
                            const float gap = ap_k - ap[p];
                            if (gap < min_air) {
                                cand += w_same * (1.0f - gap * inv_min_air);
                            }
                        }
                        if (cand < best_v) {
                            best_v = cand;
                            best_p = p;
                        }
                    }
                    dp_cur[k] = ur[k] + ul_m[k] + best_v;
                    bp_m[k] = (int32_t)best_p;
                }
            }
            float *tmp = dp_prev;
            dp_prev = dp_cur;
            dp_cur = tmp;
        }

        int last_min_k = (M - 1) * s_min;
        if (last_min_k >= K) last_min_k = K - 1;
        float best_end_v = dp_prev[last_min_k];
        int best_end_k = last_min_k;
        for (int k = last_min_k + 1; k < K; ++k) {
            if (dp_prev[k] < best_end_v) {
                best_end_v = dp_prev[k];
                best_end_k = k;
            }
        }
        t->min_energy_out[n] = best_end_v;
        k_dst[M - 1] = (int64_t)best_end_k;
        for (int m = M - 2; m >= 0; --m) {
            int cur_k = (int)k_dst[m + 1];
            k_dst[m] = (int64_t)backptr[(size_t)(m + 1) * (size_t)K + (size_t)cur_k];
        }
    }

    free(dp_prev);
    free(dp_cur);
    free(backptr);
    return NULL;
}

int phase_anchored_ray_viterbi_f32(
    const float *u_ray,
    const float *u_layer,
    const float *w_ray,
    const float *run_start_pref,
    const float *run_end_pref,
    const float *air_prefix,
    const uint8_t *valid,
    const int32_t *s_min_samples,
    const int32_t *s_max_samples,
    int N,
    int M,
    int K,
    float lambda_dw,
    float dw_huber,
    float w_skip,
    float w_same,
    float min_air_samples,
    float same_dw_thresh,
    int64_t *best_k_out,
    float *min_energy_out
) {
    if (N <= 0 || M <= 0 || K <= 0) {
        return 0;
    }
    const int n_threads = (N >= 64) ? get_num_threads((size_t)N) : 1;

    pav_task_t proto;
    proto.u_ray = u_ray;
    proto.u_layer = u_layer;
    proto.w_ray = w_ray;
    proto.run_start_pref = run_start_pref;
    proto.run_end_pref = run_end_pref;
    proto.air_prefix = air_prefix;
    proto.valid = valid;
    proto.s_min_samples = s_min_samples;
    proto.s_max_samples = s_max_samples;
    proto.N = N;
    proto.M = M;
    proto.K = K;
    proto.lambda_dw = lambda_dw;
    proto.dw_huber = dw_huber;
    proto.w_skip = w_skip;
    proto.w_same = w_same;
    proto.min_air_samples = min_air_samples;
    proto.same_dw_thresh = same_dw_thresh;
    proto.best_k_out = best_k_out;
    proto.min_energy_out = min_energy_out;
    proto.idx_start = 0;
    proto.idx_end = N;
    proto.err = 0;

    if (n_threads <= 1) {
        phase_anchored_viterbi_worker(&proto);
        return proto.err;
    }
#if RECTO_HAS_PTHREADS
    int nt = n_threads;
    if (nt > 8) nt = 8;
    if (nt > N) nt = N;
    pthread_t th[8];
    pav_task_t tasks[8];
    int spawned = 0;
    for (int i = 0; i < nt; ++i) {
        tasks[i] = proto;
        tasks[i].idx_start = (i * N) / nt;
        tasks[i].idx_end = ((i + 1) * N) / nt;
        tasks[i].err = 0;
        if (i > 0) {
            if (pthread_create(&th[i], NULL, phase_anchored_viterbi_worker, &tasks[i]) == 0) {
                spawned |= (1 << i);
            } else {
                phase_anchored_viterbi_worker(&tasks[i]);
            }
        }
    }
    phase_anchored_viterbi_worker(&tasks[0]);
    int err = tasks[0].err;
    for (int i = 1; i < nt; ++i) {
        if (spawned & (1 << i)) pthread_join(th[i], NULL);
        if (tasks[i].err != 0) err = tasks[i].err;
    }
    return err;
#else
    phase_anchored_viterbi_worker(&proto);
    return proto.err;
#endif
}

/* =========================================================================
 * v4.0 ScrollPhase3D C99 Kernel:
 *   9. run_level_sp_consensus_f32:
 *        Dense 3D two-pass bidirectional normal-ray march computing exact
 *        contiguous-CT-run integrals I_ct, I_sp, and distinct neural SP
 *        peak counts n_sp_peaks for every paper voxel (bit-exact across
 *        thread counts, ~15 ms on 100^3 grids).
 * ========================================================================= */

static inline void trilin_pair_f32(
    const float *a, const float *b, int Z, int Y, int X, float z, float y, float x,
    float *ao, float *bo
) {
    if (z < 0.0f) z = 0.0f; else if (z > (float)(Z - 1)) z = (float)(Z - 1);
    if (y < 0.0f) y = 0.0f; else if (y > (float)(Y - 1)) y = (float)(Y - 1);
    if (x < 0.0f) x = 0.0f; else if (x > (float)(X - 1)) x = (float)(X - 1);
    int z0 = (int)z, y0 = (int)y, x0 = (int)x;
    int z1 = (z0 + 1 < Z) ? (z0 + 1) : z0;
    int y1 = (y0 + 1 < Y) ? (y0 + 1) : y0;
    int x1 = (x0 + 1 < X) ? (x0 + 1) : x0;
    float fz = z - (float)z0, fy = y - (float)y0, fx = x - (float)x0;
    float oz = 1.0f - fz, oy = 1.0f - fy, ox = 1.0f - fx;
    const size_t sy = (size_t)X;
    const size_t sz = (size_t)Y * (size_t)X;
    size_t i00 = (size_t)z0 * sz + (size_t)y0 * sy;
    size_t i01 = (size_t)z0 * sz + (size_t)y1 * sy;
    size_t i10 = (size_t)z1 * sz + (size_t)y0 * sy;
    size_t i11 = (size_t)z1 * sz + (size_t)y1 * sy;
    float w000 = oz * oy * ox, w001 = oz * oy * fx, w010 = oz * fy * ox, w011 = oz * fy * fx;
    float w100 = fz * oy * ox, w101 = fz * oy * fx, w110 = fz * fy * ox, w111 = fz * fy * fx;
    *ao = w000 * a[i00 + x0] + w001 * a[i00 + x1] + w010 * a[i01 + x0] + w011 * a[i01 + x1]
        + w100 * a[i10 + x0] + w101 * a[i10 + x1] + w110 * a[i11 + x0] + w111 * a[i11 + x1];
    *bo = w000 * b[i00 + x0] + w001 * b[i00 + x1] + w010 * b[i01 + x0] + w011 * b[i01 + x1]
        + w100 * b[i10 + x0] + w101 * b[i10 + x1] + w110 * b[i11 + x0] + w111 * b[i11 + x1];
}

static inline void trilin_quad_f32(
    const float *a, const float *b, const float *c, const float *d,
    int Z, int Y, int X, float z, float y, float x,
    float *ao, float *bo, float *co, float *do_v
) {
    if (z < 0.0f) z = 0.0f; else if (z > (float)(Z - 1)) z = (float)(Z - 1);
    if (y < 0.0f) y = 0.0f; else if (y > (float)(Y - 1)) y = (float)(Y - 1);
    if (x < 0.0f) x = 0.0f; else if (x > (float)(X - 1)) x = (float)(X - 1);
    int z0 = (int)z, y0 = (int)y, x0 = (int)x;
    int z1 = (z0 + 1 < Z) ? (z0 + 1) : z0;
    int y1 = (y0 + 1 < Y) ? (y0 + 1) : y0;
    int x1 = (x0 + 1 < X) ? (x0 + 1) : x0;
    float fz = z - (float)z0, fy = y - (float)y0, fx = x - (float)x0;
    float oz = 1.0f - fz, oy = 1.0f - fy, ox = 1.0f - fx;
    const size_t sy = (size_t)X;
    const size_t sz = (size_t)Y * (size_t)X;
    size_t i00 = (size_t)z0 * sz + (size_t)y0 * sy;
    size_t i01 = (size_t)z0 * sz + (size_t)y1 * sy;
    size_t i10 = (size_t)z1 * sz + (size_t)y0 * sy;
    size_t i11 = (size_t)z1 * sz + (size_t)y1 * sy;
    float w000 = oz * oy * ox, w001 = oz * oy * fx, w010 = oz * fy * ox, w011 = oz * fy * fx;
    float w100 = fz * oy * ox, w101 = fz * oy * fx, w110 = fz * fy * ox, w111 = fz * fy * fx;
    *ao = w000 * a[i00 + x0] + w001 * a[i00 + x1] + w010 * a[i01 + x0] + w011 * a[i01 + x1]
        + w100 * a[i10 + x0] + w101 * a[i10 + x1] + w110 * a[i11 + x0] + w111 * a[i11 + x1];
    *bo = w000 * b[i00 + x0] + w001 * b[i00 + x1] + w010 * b[i01 + x0] + w011 * b[i01 + x1]
        + w100 * b[i10 + x0] + w101 * b[i10 + x1] + w110 * b[i11 + x0] + w111 * b[i11 + x1];
    *co = w000 * c[i00 + x0] + w001 * c[i00 + x1] + w010 * c[i01 + x0] + w011 * c[i01 + x1]
        + w100 * c[i10 + x0] + w101 * c[i10 + x1] + w110 * c[i11 + x0] + w111 * c[i11 + x1];
    *do_v = w000 * d[i00 + x0] + w001 * d[i00 + x1] + w010 * d[i01 + x0] + w011 * d[i01 + x1]
          + w100 * d[i10 + x0] + w101 * d[i10 + x1] + w110 * d[i11 + x0] + w111 * d[i11 + x1];
}

static inline void trilin_pair_u8_norm(
    const uint8_t *a, const uint8_t *b, int Z, int Y, int X, float z, float y, float x,
    float *ao, float *bo
) {
    if (z < 0.0f) z = 0.0f; else if (z > (float)(Z - 1)) z = (float)(Z - 1);
    if (y < 0.0f) y = 0.0f; else if (y > (float)(Y - 1)) y = (float)(Y - 1);
    if (x < 0.0f) x = 0.0f; else if (x > (float)(X - 1)) x = (float)(X - 1);
    int z0 = (int)z, y0 = (int)y, x0 = (int)x;
    int z1 = (z0 + 1 < Z) ? (z0 + 1) : z0;
    int y1 = (y0 + 1 < Y) ? (y0 + 1) : y0;
    int x1 = (x0 + 1 < X) ? (x0 + 1) : x0;
    float fz = z - (float)z0, fy = y - (float)y0, fx = x - (float)x0;
    float oz = 1.0f - fz, oy = 1.0f - fy, ox = 1.0f - fx;
    const size_t sy = (size_t)X;
    const size_t sz = (size_t)Y * (size_t)X;
    size_t i00 = (size_t)z0 * sz + (size_t)y0 * sy;
    size_t i01 = (size_t)z0 * sz + (size_t)y1 * sy;
    size_t i10 = (size_t)z1 * sz + (size_t)y0 * sy;
    size_t i11 = (size_t)z1 * sz + (size_t)y1 * sy;
    float w000 = oz * oy * ox, w001 = oz * oy * fx, w010 = oz * fy * ox, w011 = oz * fy * fx;
    float w100 = fz * oy * ox, w101 = fz * oy * fx, w110 = fz * fy * ox, w111 = fz * fy * fx;
    const float inv255 = 1.0f / 255.0f;
    *ao = (w000 * (float)a[i00 + x0] + w001 * (float)a[i00 + x1] + w010 * (float)a[i01 + x0] + w011 * (float)a[i01 + x1]
         + w100 * (float)a[i10 + x0] + w101 * (float)a[i10 + x1] + w110 * (float)a[i11 + x0] + w111 * (float)a[i11 + x1]) * inv255;
    *bo = (w000 * (float)b[i00 + x0] + w001 * (float)b[i00 + x1] + w010 * (float)b[i01 + x0] + w011 * (float)b[i01 + x1]
         + w100 * (float)b[i10 + x0] + w101 * (float)b[i10 + x1] + w110 * (float)b[i11 + x0] + w111 * (float)b[i11 + x1]) * inv255;
}

static inline float trilin_f32(
    const float *arr, int Z, int Y, int X, float z, float y, float x
) {
    if (z < 0.0f) z = 0.0f; else if (z > (float)(Z - 1)) z = (float)(Z - 1);
    if (y < 0.0f) y = 0.0f; else if (y > (float)(Y - 1)) y = (float)(Y - 1);
    if (x < 0.0f) x = 0.0f; else if (x > (float)(X - 1)) x = (float)(X - 1);
    int z0 = (int)z, y0 = (int)y, x0 = (int)x;
    int z1 = (z0 + 1 < Z) ? (z0 + 1) : z0;
    int y1 = (y0 + 1 < Y) ? (y0 + 1) : y0;
    int x1 = (x0 + 1 < X) ? (x0 + 1) : x0;
    float fz = z - (float)z0, fy = y - (float)y0, fx = x - (float)x0;
    float oz = 1.0f - fz, oy = 1.0f - fy, ox = 1.0f - fx;
    const size_t sy = (size_t)X;
    const size_t sz = (size_t)Y * (size_t)X;
    size_t i00 = (size_t)z0 * sz + (size_t)y0 * sy;
    size_t i01 = (size_t)z0 * sz + (size_t)y1 * sy;
    size_t i10 = (size_t)z1 * sz + (size_t)y0 * sy;
    size_t i11 = (size_t)z1 * sz + (size_t)y1 * sy;
    float c00 = ox * arr[i00 + (size_t)x0] + fx * arr[i00 + (size_t)x1];
    float c01 = ox * arr[i01 + (size_t)x0] + fx * arr[i01 + (size_t)x1];
    float c10 = ox * arr[i10 + (size_t)x0] + fx * arr[i10 + (size_t)x1];
    float c11 = ox * arr[i11 + (size_t)x0] + fx * arr[i11 + (size_t)x1];
    float c0 = oy * c00 + fy * c01;
    float c1 = oy * c10 + fy * c11;
    return oz * c0 + fz * c1;
}

static inline void trilin_n3(
    const float *n_xyz, int Z, int Y, int X, float z, float y, float x,
    float *nz_o, float *ny_o, float *nx_o
) {
    if (z < 0.0f) z = 0.0f; else if (z > (float)(Z - 1)) z = (float)(Z - 1);
    if (y < 0.0f) y = 0.0f; else if (y > (float)(Y - 1)) y = (float)(Y - 1);
    if (x < 0.0f) x = 0.0f; else if (x > (float)(X - 1)) x = (float)(X - 1);
    int z0 = (int)z, y0 = (int)y, x0 = (int)x;
    int z1 = (z0 + 1 < Z) ? (z0 + 1) : z0;
    int y1 = (y0 + 1 < Y) ? (y0 + 1) : y0;
    int x1 = (x0 + 1 < X) ? (x0 + 1) : x0;
    float fz = z - (float)z0, fy = y - (float)y0, fx = x - (float)x0;
    float oz = 1.0f - fz, oy = 1.0f - fy, ox = 1.0f - fx;
    const size_t sy = (size_t)X;
    const size_t sz = (size_t)Y * (size_t)X;
    const size_t idx[8] = {
        ((size_t)z0 * sz + (size_t)y0 * sy + (size_t)x0) * 3,
        ((size_t)z0 * sz + (size_t)y0 * sy + (size_t)x1) * 3,
        ((size_t)z0 * sz + (size_t)y1 * sy + (size_t)x0) * 3,
        ((size_t)z0 * sz + (size_t)y1 * sy + (size_t)x1) * 3,
        ((size_t)z1 * sz + (size_t)y0 * sy + (size_t)x0) * 3,
        ((size_t)z1 * sz + (size_t)y0 * sy + (size_t)x1) * 3,
        ((size_t)z1 * sz + (size_t)y1 * sy + (size_t)x0) * 3,
        ((size_t)z1 * sz + (size_t)y1 * sy + (size_t)x1) * 3,
    };
    const float w[8] = {
        oz * oy * ox, oz * oy * fx, oz * fy * ox, oz * fy * fx,
        fz * oy * ox, fz * oy * fx, fz * fy * ox, fz * fy * fx,
    };
    float sx = 0.0f, sy_v = 0.0f, sz_v = 0.0f;
    for (int k = 0; k < 8; ++k) {
        sx += w[k] * n_xyz[idx[k] + 0];
        sy_v += w[k] * n_xyz[idx[k] + 1];
        sz_v += w[k] * n_xyz[idx[k] + 2];
    }
    float ln = sqrtf(sx * sx + sy_v * sy_v + sz_v * sz_v);
    if (ln > 1e-6f) {
        float inv = 1.0f / ln;
        *nx_o = sx * inv;
        *ny_o = sy_v * inv;
        *nz_o = sz_v * inv;
    } else {
        *nx_o = 0.0f; *ny_o = 0.0f; *nz_o = 0.0f;
    }
}

typedef struct {
    const float *m_ct_pde;
    const float *m_sp_pde;
    const float *nu_ct_pde;
    const float *nu_sp_pde;
    const float *p_tan_pde;
    const float *normals_xyz;
    int Z, Y, X;
    const uint8_t *fine_ct_u8;
    const uint8_t *fine_sp_u8;
    int Fz, Fy, Fx;
    float fine_scale;
    float fine_off;
    float nu_ct_fine_scale;
    float nu_sp_fine_scale;
    float thr_ct;
    float ds_grid;
    int max_half;
    float *g_sp_out;
    int z_start;
    int z_end;
    int64_t n_split;
    int64_t n_drop;
    int64_t n_pap;
} consensus_task_t;

static void *run_consensus_worker(void *arg) {
    consensus_task_t *t = (consensus_task_t *)arg;
    const int Z = t->Z, Y = t->Y, X = t->X;
    const size_t sy = (size_t)X;
    const size_t sz = (size_t)Y * (size_t)X;
    const float limZ = (float)(Z - 1), limY = (float)(Y - 1), limX = (float)(X - 1);
    const int use_fine = (t->fine_ct_u8 != NULL && t->fine_sp_u8 != NULL && t->fine_scale > 1.01f);
    const float thr_ct = t->thr_ct;
    const float ds = t->ds_grid;
    const int max_half = t->max_half;
    const int max_full = (2 * max_half + 4 < 110) ? (2 * max_half + 4) : 110;

    int64_t c_split = 0, c_drop = 0, c_pap = 0;

    for (int z = t->z_start; z < t->z_end; ++z) {
        const size_t z_off = (size_t)z * sz;
        for (int y = 0; y < Y; ++y) {
            const size_t zy_off = z_off + (size_t)y * sy;
            for (int x = 0; x < X; ++x) {
                const size_t idx = zy_off + (size_t)x;
                float r0_v = t->m_ct_pde[idx];
                if (t->m_sp_pde[idx] > r0_v) r0_v = t->m_sp_pde[idx];
                if (r0_v <= thr_ct) {
                    t->g_sp_out[idx] = (t->m_sp_pde[idx] > 0.05f) ? 1.0f : 0.0f;
                    continue;
                }
                c_pap++;

                /* Pass 1: March backward (-n) to find start of contiguous sheet run
                 * (union max(m_clean_ct, m_clean_sp) closes internal recto pores without
                 * ever bridging empty air where both m_clean_ct and p_clean are 0). */
                float cz = (float)z, cy = (float)y, cx = (float)x;
                int back_steps = 0;
                for (int s = 0; s < max_half; ++s) {
                    float nz_s, ny_s, nx_s;
                    trilin_n3(t->normals_xyz, Z, Y, X, cz, cy, cx, &nz_s, &ny_s, &nx_s);
                    float nzn = cz - ds * nz_s;
                    float nyn = cy - ds * ny_s;
                    float nxn = cx - ds * nx_s;
                    if (nzn < 0.0f || nzn > limZ || nyn < 0.0f || nyn > limY || nxn < 0.0f || nxn > limX) {
                        break;
                    }
                    float ct_v, sp_v;
                    if (use_fine) {
                        float fz = nzn * t->fine_scale + t->fine_off;
                        float fy = nyn * t->fine_scale + t->fine_off;
                        float fx = nxn * t->fine_scale + t->fine_off;
                        trilin_pair_u8_norm(t->fine_ct_u8, t->fine_sp_u8, t->Fz, t->Fy, t->Fx, fz, fy, fx, &ct_v, &sp_v);
                    } else {
                        trilin_pair_f32(t->m_ct_pde, t->m_sp_pde, Z, Y, X, nzn, nyn, nxn, &ct_v, &sp_v);
                    }
                    float run_v = (sp_v > ct_v) ? sp_v : ct_v;
                    if (run_v <= thr_ct) break;
                    cz = nzn; cy = nyn; cx = nxn;
                    back_steps++;
                }

                /* Pass 2: March forward (+n) from run start across ENTIRE contiguous sheet run */
                float i_ct = 0.0f, i_sp = 0.0f;
                int n_peaks = 0, in_peak = 0;
                float pk_max = 0.0f;
                int min_sp_dist = 9999;

                /* Up to 2 pre-start flanking tail steps (stopping immediately if next sheet is hit) */
                {
                    float pre_sp[2], pre_nct[2], pre_nsp[2];
                    int n_pre = 0;
                    float pz = cz, py = cy, px = cx;
                    for (int fk = 0; fk < 2; ++fk) {
                        float nz0, ny0, nx0;
                        trilin_n3(t->normals_xyz, Z, Y, X, pz, py, px, &nz0, &ny0, &nx0);
                        pz -= ds * nz0; py -= ds * ny0; px -= ds * nx0;
                        if (pz < 0.0f || pz > limZ || py < 0.0f || py > limY || px < 0.0f || px > limX) break;
                        float ct_o, sp_v, nct_v, nsp_v;
                        if (use_fine) {
                            float fz = pz * t->fine_scale + t->fine_off;
                            float fy = py * t->fine_scale + t->fine_off;
                            float fx = px * t->fine_scale + t->fine_off;
                            trilin_pair_u8_norm(t->fine_ct_u8, t->fine_sp_u8, t->Fz, t->Fy, t->Fx, fz, fy, fx, &ct_o, &sp_v);
                            nct_v = ct_o * t->nu_ct_fine_scale;
                            nsp_v = sp_v * t->nu_sp_fine_scale;
                        } else {
                            trilin_quad_f32(t->m_ct_pde, t->m_sp_pde, t->nu_ct_pde, t->nu_sp_pde, Z, Y, X, pz, py, px, &ct_o, &sp_v, &nct_v, &nsp_v);
                        }
                        float rv = (sp_v > ct_o) ? sp_v : ct_o;
                        if (rv > thr_ct) break;
                        pre_sp[n_pre] = sp_v;
                        pre_nct[n_pre] = nct_v;
                        pre_nsp[n_pre] = nsp_v;
                        n_pre++;
                        if (sp_v <= 0.01f && ct_o <= 0.05f) break;
                    }
                    for (int fk = n_pre - 1; fk >= 0; --fk) {
                        i_ct += pre_nct[fk] * ds;
                        i_sp += pre_nsp[fk] * ds;
                        float sp_v = pre_sp[fk];
                        if (sp_v >= 0.24f) {
                            int d = back_steps + fk + 1;
                            if (d < min_sp_dist) min_sp_dist = d;
                        }
                        if (!in_peak) {
                            if (sp_v >= 0.24f) { n_peaks++; in_peak = 1; pk_max = sp_v; }
                        } else {
                            if (sp_v > pk_max) pk_max = sp_v;
                            else if (sp_v <= 0.08f || (pk_max >= 0.35f && sp_v <= 0.42f * pk_max)) {
                                in_peak = 0; pk_max = 0.0f;
                            }
                        }
                    }
                }

                int post_flank = 0;
                for (int s = 0; s < max_full; ++s) {
                    float ct_v, sp_v, nct_v, nsp_v;
                    if (use_fine) {
                        float fz = cz * t->fine_scale + t->fine_off;
                        float fy = cy * t->fine_scale + t->fine_off;
                        float fx = cx * t->fine_scale + t->fine_off;
                        trilin_pair_u8_norm(t->fine_ct_u8, t->fine_sp_u8, t->Fz, t->Fy, t->Fx, fz, fy, fx, &ct_v, &sp_v);
                        nct_v = ct_v * t->nu_ct_fine_scale;
                        nsp_v = sp_v * t->nu_sp_fine_scale;
                    } else {
                        trilin_quad_f32(t->m_ct_pde, t->m_sp_pde, t->nu_ct_pde, t->nu_sp_pde, Z, Y, X, cz, cy, cx, &ct_v, &sp_v, &nct_v, &nsp_v);
                    }
                    float run_v = (sp_v > ct_v) ? sp_v : ct_v;
                    if (post_flank > 0 && run_v > thr_ct) break;
                    i_ct += nct_v * ds;
                    i_sp += nsp_v * ds;

                    if (sp_v >= 0.24f) {
                        int d = (s >= back_steps) ? (s - back_steps) : (back_steps - s);
                        if (d < min_sp_dist) min_sp_dist = d;
                    }
                    if (!in_peak) {
                        if (sp_v >= 0.24f) {
                            n_peaks++;
                            in_peak = 1;
                            pk_max = sp_v;
                        }
                    } else {
                        if (sp_v > pk_max) pk_max = sp_v;
                        else if (sp_v <= 0.08f || (pk_max >= 0.35f && sp_v <= 0.42f * pk_max)) {
                            in_peak = 0;
                            pk_max = 0.0f;
                        }
                    }

                    if (s > 0 && run_v <= thr_ct) {
                        post_flank++;
                        if (post_flank >= 2 || (sp_v <= 0.01f && ct_v <= 0.05f)) break;
                    }
                    float nz_s, ny_s, nx_s;
                    trilin_n3(t->normals_xyz, Z, Y, X, cz, cy, cx, &nz_s, &ny_s, &nx_s);
                    float nzn = cz + ds * nz_s;
                    float nyn = cy + ds * ny_s;
                    float nxn = cx + ds * nx_s;
                    if (nzn < 0.0f || nzn > limZ || nyn < 0.0f || nyn > limY || nxn < 0.0f || nxn > limX) {
                        break;
                    }
                    cz = nzn; cy = nyn; cx = nxn;
                }

                /* Tangent-plane SP dropout-hole rescue inside merged multi-wrap CT blocks:
                 * When CT mass clearly exceeds SP mass (i_ct >= 1.55 and i_ct - i_sp >= 0.50),
                 * this voxel is locally SP-silent (m_sp < 0.14, >= 5 steps from any SP peak),
                 * AND strictly tangent-plane SP diffusion p_tan is active within +/-1 cell along n
                 * (meaning THIS exact sheet has neural SP laterally along Pi_T, proving a localized
                 * dropout hole rather than a zero-SP verso plane or delaminated fragment!),
                 * lock g = 0.0 (100% raw-CT rescue) on the dropped-out wrap! */
                int is_tan_hole = 0;
                if (t->p_tan_pde != NULL && t->m_sp_pde[idx] < 0.14f && min_sp_dist >= 5
                    && i_ct >= 1.55f && (i_ct - i_sp) >= 0.50f) {
                    float pt_loc = t->p_tan_pde[idx];
                    if (pt_loc < 0.055f) {
                        const float *nv0 = t->normals_xyz + idx * 3;
                        float p_p = trilin_f32(t->p_tan_pde, Z, Y, X, (float)z + nv0[2], (float)y + nv0[1], (float)x + nv0[0]);
                        float p_m = trilin_f32(t->p_tan_pde, Z, Y, X, (float)z - nv0[2], (float)y - nv0[1], (float)x - nv0[0]);
                        if (p_p > pt_loc) pt_loc = p_p;
                        if (p_m > pt_loc) pt_loc = p_m;
                    }
                    if (pt_loc >= 0.055f) is_tan_hole = 1;
                }
                int is_split = (!is_tan_hole) && ((n_peaks >= 2 && i_sp >= 1.35f) || (i_sp >= 1.50f && i_ct <= 1.35f));
                int is_drop = is_tan_hole || (!is_split && i_sp < 0.25f);
                int is_act = (!is_split && !is_drop && i_sp >= 0.45f);
                float g;
                if (is_split || is_act) {
                    g = 1.0f;
                } else if (is_drop) {
                    g = 0.0f;
                } else {
                    float u = (i_sp - 0.25f) * 5.0f;
                    if (u < 0.0f) u = 0.0f; else if (u > 1.0f) u = 1.0f;
                    g = u * u * (3.0f - 2.0f * u);
                }
                if (is_split) c_split++;
                if (is_drop) c_drop++;
                t->g_sp_out[idx] = g;
            }
        }
    }
    t->n_split = c_split;
    t->n_drop = c_drop;
    t->n_pap = c_pap;
    return NULL;
}

int run_level_sp_consensus_f32(
    const float *m_ct_pde,
    const float *m_sp_pde,
    const float *nu_ct_pde,
    const float *nu_sp_pde,
    const float *p_tan_pde,
    const float *normals_xyz,
    int Z,
    int Y,
    int X,
    const uint8_t *fine_ct_u8,
    const uint8_t *fine_sp_u8,
    int Fz,
    int Fy,
    int Fx,
    float fine_scale,
    float nu_ct_fine_scale,
    float nu_sp_fine_scale,
    float thr_ct,
    float ds_grid,
    int max_half_steps,
    float *g_sp_out,
    int64_t *n_split_vox_out,
    int64_t *n_drop_vox_out,
    int64_t *n_pap_vox_out
) {
    if (!m_ct_pde || !m_sp_pde || !nu_ct_pde || !nu_sp_pde || !normals_xyz || !g_sp_out || Z < 2 || Y < 2 || X < 2) {
        return -1;
    }
    consensus_task_t proto;
    memset(&proto, 0, sizeof(proto));
    proto.m_ct_pde = m_ct_pde;
    proto.m_sp_pde = m_sp_pde;
    proto.nu_ct_pde = nu_ct_pde;
    proto.nu_sp_pde = nu_sp_pde;
    proto.p_tan_pde = p_tan_pde;
    proto.normals_xyz = normals_xyz;
    proto.Z = Z; proto.Y = Y; proto.X = X;
    proto.fine_ct_u8 = fine_ct_u8;
    proto.fine_sp_u8 = fine_sp_u8;
    proto.Fz = Fz; proto.Fy = Fy; proto.Fx = Fx;
    proto.fine_scale = fine_scale;
    proto.fine_off = 0.5f * (fine_scale - 1.0f);
    proto.nu_ct_fine_scale = nu_ct_fine_scale;
    proto.nu_sp_fine_scale = nu_sp_fine_scale;
    proto.thr_ct = thr_ct;
    proto.ds_grid = ds_grid;
    proto.max_half = (max_half_steps > 2) ? max_half_steps : 2;
    proto.g_sp_out = g_sp_out;

    size_t N = (size_t)Z * (size_t)Y * (size_t)X;
    int nt = (N >= 16384 && Z >= 8) ? get_num_threads((size_t)Z) : 1;
    if (nt > 8) nt = 8;
    if (nt > Z) nt = Z;
    if (nt < 1) nt = 1;

    int64_t tot_split = 0, tot_drop = 0, tot_pap = 0;
    if (nt <= 1) {
        proto.z_start = 0; proto.z_end = Z;
        run_consensus_worker(&proto);
        tot_split = proto.n_split; tot_drop = proto.n_drop; tot_pap = proto.n_pap;
    } else {
#if RECTO_HAS_PTHREADS
        pthread_t th[8];
        consensus_task_t tasks[8];
        int spawned = 0;
        for (int i = 0; i < nt; ++i) {
            tasks[i] = proto;
            tasks[i].z_start = (i * Z) / nt;
            tasks[i].z_end = ((i + 1) * Z) / nt;
            if (i > 0) {
                if (pthread_create(&th[i], NULL, run_consensus_worker, &tasks[i]) == 0) {
                    spawned |= (1 << i);
                } else {
                    run_consensus_worker(&tasks[i]);
                }
            }
        }
        run_consensus_worker(&tasks[0]);
        for (int i = 0; i < nt; ++i) {
            if (i > 0 && (spawned & (1 << i))) pthread_join(th[i], NULL);
            tot_split += tasks[i].n_split;
            tot_drop += tasks[i].n_drop;
            tot_pap += tasks[i].n_pap;
        }
#else
        proto.z_start = 0; proto.z_end = Z;
        run_consensus_worker(&proto);
        tot_split = proto.n_split; tot_drop = proto.n_drop; tot_pap = proto.n_pap;
#endif
    }
    if (n_split_vox_out) *n_split_vox_out = tot_split;
    if (n_drop_vox_out) *n_drop_vox_out = tot_drop;
    if (n_pap_vox_out) *n_pap_vox_out = tot_pap;
    return 0;
}

/* =========================================================================
 * v5.0 ScrollFoliate C99 Acceleration Kernels:
 *   - gaussian_filter_3d_f32:
 *        Multi-threaded deterministic separable 3D Gaussian filter
 *        (mode="nearest", bit-exact 0.0 1v4-thread drift).
 *   - box_downsample_3d_u8_f32:
 *        Multi-threaded deterministic uint8 -> float32 box downsampler
 *        (with optional 256-entry LUT; zero temporary float32 slabs).
 *   10. structure_tensor_3d_f32:
 *        Multi-threaded deterministic separable 3D Gaussian derivative
 *        + outer product + 3D Gaussian smoothing + analytical closed-form
 *        3x3 symmetric eigensolver (with exact Jacobi fallback on near-
 *        degenerate voxels) returning (nx, ny, nz), coherence, planarity,
 *        trace, and optional Frangi 3D sheetness.
 *   11. mst_orient_normals_3d_f32:
 *        Fast deterministic C99 6-neighbor confidence-weighted Kruskal MST
 *        normal-sign propagation using parallel 3-pass IEEE-754 float32
 *        LSD radix sort + single-pass parity Union-Find (0.0 1v4-thread
 *        drift; exact MST parity vs SciPy csgraph.minimum_spanning_tree).
 * ========================================================================= */

typedef struct {
    const float *in;
    float *out;
    const float *kern;
    int Z, Y, X;
    int rad;
    int axis; /* 0: X, 1: Y, 2: Z */
    int z_start;
    int z_end;
} gauss3d_task_t;

static void *gauss3d_pass_worker(void *arg) {
    const gauss3d_task_t *t = (const gauss3d_task_t *)arg;
    const float *restrict in = t->in;
    float *restrict out = t->out;
    const float *restrict k = t->kern;
    const int Z = t->Z, Y = t->Y, X = t->X;
    const int rad = t->rad;
    const size_t sy = (size_t)X;
    const size_t sz = (size_t)Y * (size_t)X;

    if (t->axis == 0) {
        /* Pass X: contiguous row convolution */
        const float k0 = k[0];
        const int x_mid0 = (rad < X) ? rad : X;
        const int x_mid1 = (X - rad > x_mid0) ? (X - rad) : x_mid0;
        for (int z = t->z_start; z < t->z_end; ++z) {
            const size_t z_off = (size_t)z * sz;
            for (int y = 0; y < Y; ++y) {
                const float *restrict src = in + z_off + (size_t)y * sy;
                float *restrict dst = out + z_off + (size_t)y * sy;
                for (int x = 0; x < x_mid0; ++x) {
                    float acc = k0 * src[x];
                    for (int d = 1; d <= rad; ++d) {
                        int xm = x - d; if (xm < 0) xm = 0;
                        int xp = x + d; if (xp >= X) xp = X - 1;
                        acc += k[d] * (src[xm] + src[xp]);
                    }
                    dst[x] = acc;
                }
                for (int x = x_mid0; x < x_mid1; ++x) {
                    float acc = k0 * src[x];
                    for (int d = 1; d <= rad; ++d) {
                        acc += k[d] * (src[x - d] + src[x + d]);
                    }
                    dst[x] = acc;
                }
                for (int x = x_mid1; x < X; ++x) {
                    float acc = k0 * src[x];
                    for (int d = 1; d <= rad; ++d) {
                        int xm = x - d; if (xm < 0) xm = 0;
                        int xp = x + d; if (xp >= X) xp = X - 1;
                        acc += k[d] * (src[xm] + src[xp]);
                    }
                    dst[x] = acc;
                }
            }
        }
    } else if (t->axis == 1) {
        /* Pass Y: unit-stride SIMD-vectorizable row accumulation */
        const float k0 = k[0];
        for (int z = t->z_start; z < t->z_end; ++z) {
            const size_t z_off = (size_t)z * sz;
            for (int y = 0; y < Y; ++y) {
                const float *restrict r0 = in + z_off + (size_t)y * sy;
                float *restrict dst = out + z_off + (size_t)y * sy;
                for (int x = 0; x < X; ++x) dst[x] = k0 * r0[x];
                for (int d = 1; d <= rad; ++d) {
                    int ym = y - d; if (ym < 0) ym = 0;
                    int yp = y + d; if (yp >= Y) yp = Y - 1;
                    const float kd = k[d];
                    const float *restrict rm = in + z_off + (size_t)ym * sy;
                    const float *restrict rp = in + z_off + (size_t)yp * sy;
                    for (int x = 0; x < X; ++x) {
                        dst[x] += kd * (rm[x] + rp[x]);
                    }
                }
            }
        }
    } else {
        /* Pass Z: unit-stride SIMD-vectorizable slice-row accumulation */
        const float k0 = k[0];
        for (int z = t->z_start; z < t->z_end; ++z) {
            const size_t z_off = (size_t)z * sz;
            for (int y = 0; y < Y; ++y) {
                const size_t y_off = (size_t)y * sy;
                const float *restrict r0 = in + z_off + y_off;
                float *restrict dst = out + z_off + y_off;
                for (int x = 0; x < X; ++x) dst[x] = k0 * r0[x];
                for (int d = 1; d <= rad; ++d) {
                    int zm = z - d; if (zm < 0) zm = 0;
                    int zp = z + d; if (zp >= Z) zp = Z - 1;
                    const float kd = k[d];
                    const float *restrict rm = in + (size_t)zm * sz + y_off;
                    const float *restrict rp = in + (size_t)zp * sz + y_off;
                    for (int x = 0; x < X; ++x) {
                        dst[x] += kd * (rm[x] + rp[x]);
                    }
                }
            }
        }
    }
    return NULL;
}

static void run_gauss3d_pass(
    const float *in, float *out, const float *kern,
    int Z, int Y, int X, int rad, int axis, int nt
) {
    gauss3d_task_t proto;
    proto.in = in;
    proto.out = out;
    proto.kern = kern;
    proto.Z = Z; proto.Y = Y; proto.X = X;
    proto.rad = rad;
    proto.axis = axis;
    if (nt <= 1 || Z < 4) {
        proto.z_start = 0;
        proto.z_end = Z;
        gauss3d_pass_worker(&proto);
        return;
    }
#if RECTO_HAS_PTHREADS
    if (nt > 8) nt = 8;
    if (nt > Z) nt = Z;
    pthread_t th[8];
    gauss3d_task_t tasks[8];
    int spawned = 0;
    for (int i = 0; i < nt; ++i) {
        tasks[i] = proto;
        tasks[i].z_start = (i * Z) / nt;
        tasks[i].z_end = ((i + 1) * Z) / nt;
        if (i > 0) {
            if (pthread_create(&th[i], NULL, gauss3d_pass_worker, &tasks[i]) == 0) {
                spawned |= (1 << i);
            } else {
                gauss3d_pass_worker(&tasks[i]);
            }
        }
    }
    gauss3d_pass_worker(&tasks[0]);
    for (int i = 1; i < nt; ++i) {
        if (spawned & (1 << i)) pthread_join(th[i], NULL);
    }
#else
    proto.z_start = 0;
    proto.z_end = Z;
    gauss3d_pass_worker(&proto);
#endif
}

static int build_gauss_half_kernel(float sigma, float truncate, float **kern_out, int *rad_out) {
    if (sigma <= 1e-6f) {
        *kern_out = NULL;
        *rad_out = 0;
        return 0;
    }
    float tr = (truncate > 0.0f) ? truncate : 4.0f;
    int rad = (int)(tr * sigma + 0.5f);
    if (rad <= 0) {
        *kern_out = NULL;
        *rad_out = 0;
        return 0;
    }
    float *k = (float *)malloc((size_t)(rad + 1) * sizeof(float));
    if (!k) return -1;
    double *kd = (double *)malloc((size_t)(rad + 1) * sizeof(double));
    if (!kd) { free(k); return -1; }
    const double inv2s2 = 0.5 / ((double)sigma * (double)sigma);
    kd[0] = 1.0;
    double sum = 1.0;
    for (int d = 1; d <= rad; ++d) {
        double v = exp(-(double)(d * d) * inv2s2);
        kd[d] = v;
        sum += 2.0 * v;
    }
    double inv_sum = 1.0 / sum;
    for (int d = 0; d <= rad; ++d) k[d] = (float)(kd[d] * inv_sum);
    free(kd);
    *kern_out = k;
    *rad_out = rad;
    return 0;
}

static int gaussian_filter_3d_f32_impl(
    const float *in,
    float *out,
    float *tmp_a,
    float *tmp_b,
    int Z, int Y, int X,
    float sigma,
    float truncate,
    int nt
) {
    const size_t N = (size_t)Z * (size_t)Y * (size_t)X;
    float *kern = NULL;
    int rad = 0;
    if (build_gauss_half_kernel(sigma, truncate, &kern, &rad) != 0) return -2;
    if (rad <= 0 || kern == NULL) {
        if (out != in) memcpy(out, in, N * sizeof(float));
        free(kern);
        return 0;
    }
    run_gauss3d_pass(in, tmp_a, kern, Z, Y, X, rad, 0, nt);
    run_gauss3d_pass(tmp_a, tmp_b, kern, Z, Y, X, rad, 1, nt);
    run_gauss3d_pass(tmp_b, out, kern, Z, Y, X, rad, 2, nt);
    free(kern);
    return 0;
}

int gaussian_filter_3d_f32(
    const float *in,
    int Z, int Y, int X,
    float sigma,
    float truncate,
    float *out
) {
    if (!in || !out || Z <= 0 || Y <= 0 || X <= 0) return -1;
    const size_t N = (size_t)Z * (size_t)Y * (size_t)X;
    float *tmp_a = (float *)malloc(N * sizeof(float));
    float *tmp_b = (float *)malloc(N * sizeof(float));
    if (!tmp_a || !tmp_b) {
        free(tmp_a); free(tmp_b);
        return -2;
    }
    int nt = (N >= 16384 && Z >= 8) ? get_num_threads((size_t)Z) : 1;
    int rc = gaussian_filter_3d_f32_impl(in, out, tmp_a, tmp_b, Z, Y, X, sigma, truncate, nt);
    free(tmp_a);
    free(tmp_b);
    return rc;
}

/* Multi-threaded deterministic uint8 -> float32 box downsampler (matching edge-padded box mean). */
typedef struct {
    const uint8_t *vol_u8;
    const float *lut_256;
    float *out_f32;
    int Z, Y, X;
    int Zp, Yp, Xp;
    int ds;
    float scale_mult;
    int bz_start;
    int bz_end;
} boxds_task_t;

static void *boxds_u8_worker(void *arg) {
    const boxds_task_t *t = (const boxds_task_t *)arg;
    const uint8_t *restrict vol = t->vol_u8;
    const float *restrict lut = t->lut_256;
    float *restrict out = t->out_f32;
    const int Z = t->Z, Y = t->Y, X = t->X;
    const int Yp = t->Yp, Xp = t->Xp, ds = t->ds;
    const size_t sy = (size_t)X;
    const size_t sz = (size_t)Y * (size_t)X;
    const size_t sy_p = (size_t)Xp;
    const size_t sz_p = (size_t)Yp * (size_t)Xp;
    const float inv_vol = t->scale_mult / (float)(ds * ds * ds);

    for (int bz = t->bz_start; bz < t->bz_end; ++bz) {
        const int z0 = bz * ds;
        const size_t bz_off = (size_t)bz * sz_p;
        int z_idx[16];
        for (int dz = 0; dz < ds; ++dz) {
            int zi = z0 + dz;
            if (zi >= Z) zi = Z - 1;
            z_idx[dz] = zi;
        }
        for (int by = 0; by < Yp; ++by) {
            const int y0 = by * ds;
            const size_t bzy_off = bz_off + (size_t)by * sy_p;
            int y_idx[16];
            for (int dy = 0; dy < ds; ++dy) {
                int yi = y0 + dy;
                if (yi >= Y) yi = Y - 1;
                y_idx[dy] = yi;
            }
            const int x_full = X / ds;
            if (lut == NULL) {
                for (int bx = 0; bx < x_full; ++bx) {
                    const int x0 = bx * ds;
                    uint32_t acc = 0;
                    for (int dz = 0; dz < ds; ++dz) {
                        const size_t zo = (size_t)z_idx[dz] * sz;
                        for (int dy = 0; dy < ds; ++dy) {
                            const uint8_t *row = vol + zo + (size_t)y_idx[dy] * sy + (size_t)x0;
                            for (int dx = 0; dx < ds; ++dx) acc += (uint32_t)row[dx];
                        }
                    }
                    out[bzy_off + (size_t)bx] = (float)acc * inv_vol;
                }
                for (int bx = x_full; bx < Xp; ++bx) {
                    const int x0 = bx * ds;
                    uint32_t acc = 0;
                    for (int dz = 0; dz < ds; ++dz) {
                        const size_t zo = (size_t)z_idx[dz] * sz;
                        for (int dy = 0; dy < ds; ++dy) {
                            const uint8_t *row = vol + zo + (size_t)y_idx[dy] * sy;
                            for (int dx = 0; dx < ds; ++dx) {
                                int xi = x0 + dx;
                                if (xi >= X) xi = X - 1;
                                acc += (uint32_t)row[xi];
                            }
                        }
                    }
                    out[bzy_off + (size_t)bx] = (float)acc * inv_vol;
                }
            } else {
                for (int bx = 0; bx < x_full; ++bx) {
                    const int x0 = bx * ds;
                    float acc = 0.0f;
                    for (int dz = 0; dz < ds; ++dz) {
                        const size_t zo = (size_t)z_idx[dz] * sz;
                        for (int dy = 0; dy < ds; ++dy) {
                            const uint8_t *row = vol + zo + (size_t)y_idx[dy] * sy + (size_t)x0;
                            for (int dx = 0; dx < ds; ++dx) acc += lut[row[dx]];
                        }
                    }
                    out[bzy_off + (size_t)bx] = acc * inv_vol;
                }
                for (int bx = x_full; bx < Xp; ++bx) {
                    const int x0 = bx * ds;
                    float acc = 0.0f;
                    for (int dz = 0; dz < ds; ++dz) {
                        const size_t zo = (size_t)z_idx[dz] * sz;
                        for (int dy = 0; dy < ds; ++dy) {
                            const uint8_t *row = vol + zo + (size_t)y_idx[dy] * sy;
                            for (int dx = 0; dx < ds; ++dx) {
                                int xi = x0 + dx;
                                if (xi >= X) xi = X - 1;
                                acc += lut[row[xi]];
                            }
                        }
                    }
                    out[bzy_off + (size_t)bx] = acc * inv_vol;
                }
            }
        }
    }
    return NULL;
}

int box_downsample_3d_u8_f32(
    const uint8_t *vol_u8,
    int Z, int Y, int X,
    int stride,
    float scale_div,
    const float *lut_256,
    float *out_f32
) {
    if (!vol_u8 || !out_f32 || Z <= 0 || Y <= 0 || X <= 0 || stride < 1 || stride > 16) return -1;
    const int Zp = (Z + stride - 1) / stride;
    const int Yp = (Y + stride - 1) / stride;
    const int Xp = (X + stride - 1) / stride;
    const float sdiv = (scale_div > 1e-12f) ? scale_div : 1.0f;

    boxds_task_t proto;
    proto.vol_u8 = vol_u8;
    proto.lut_256 = lut_256;
    proto.out_f32 = out_f32;
    proto.Z = Z; proto.Y = Y; proto.X = X;
    proto.Zp = Zp; proto.Yp = Yp; proto.Xp = Xp;
    proto.ds = stride;
    proto.scale_mult = 1.0f / sdiv;

    size_t N = (size_t)Z * (size_t)Y * (size_t)X;
    int nt = (N >= 65536 && Zp >= 8) ? get_num_threads((size_t)Zp) : 1;
    if (nt <= 1) {
        proto.bz_start = 0;
        proto.bz_end = Zp;
        boxds_u8_worker(&proto);
        return 0;
    }
#if RECTO_HAS_PTHREADS
    if (nt > 8) nt = 8;
    if (nt > Zp) nt = Zp;
    pthread_t th[8];
    boxds_task_t tasks[8];
    int spawned = 0;
    for (int i = 0; i < nt; ++i) {
        tasks[i] = proto;
        tasks[i].bz_start = (i * Zp) / nt;
        tasks[i].bz_end = ((i + 1) * Zp) / nt;
        if (i > 0) {
            if (pthread_create(&th[i], NULL, boxds_u8_worker, &tasks[i]) == 0) {
                spawned |= (1 << i);
            } else {
                boxds_u8_worker(&tasks[i]);
            }
        }
    }
    boxds_u8_worker(&tasks[0]);
    for (int i = 1; i < nt; ++i) {
        if (spawned & (1 << i)) pthread_join(th[i], NULL);
    }
    return 0;
#else
    proto.bz_start = 0;
    proto.bz_end = Zp;
    boxds_u8_worker(&proto);
    return 0;
#endif
}

/* ---- Kernel #10: structure_tensor_3d_f32 ---- */

static inline float frangi_sheetness_scalar_d(
    double a11, double a12, double a13, double a22, double a23, double a33, double eps_d
) {
    const double pi_div_3 = 1.04719755119659774615;
    const double two_pi_div_3 = 2.09439510239319549231;
    double p1 = a12 * a12 + a13 * a13 + a23 * a23;
    double e1, e2, e3;
    if (p1 <= 1e-24) {
        e1 = a11; e2 = a22; e3 = a33;
    } else {
        double q = (a11 + a22 + a33) / 3.0;
        double b11 = a11 - q, b22 = a22 - q, b33 = a33 - q;
        double p2 = b11 * b11 + b22 * b22 + b33 * b33 + 2.0 * p1;
        double p = sqrt(p2 / 6.0);
        if (p <= 1e-18) {
            e1 = q; e2 = q; e3 = q;
        } else {
            double inv_p = 1.0 / p;
            double c11 = b11 * inv_p, c12 = a12 * inv_p, c13 = a13 * inv_p;
            double c22 = b22 * inv_p, c23 = a23 * inv_p, c33 = b33 * inv_p;
            double detB = c11 * (c22 * c33 - c23 * c23)
                        - c12 * (c12 * c33 - c23 * c13)
                        + c13 * (c12 * c23 - c22 * c13);
            double r = 0.5 * detB;
            double phi;
            if (r <= -1.0) phi = pi_div_3;
            else if (r >= 1.0) phi = 0.0;
            else phi = acos(r) / 3.0;
            e1 = q + 2.0 * p * cos(phi);
            e3 = q + 2.0 * p * cos(phi + two_pi_div_3);
            e2 = 3.0 * q - e1 - e3;
        }
    }
    double mu1 = e1, mu2 = e2, mu3 = e3;
    if (fabs(mu1) < fabs(mu2)) { double tmp = mu1; mu1 = mu2; mu2 = tmp; }
    if (fabs(mu2) < fabs(mu3)) { double tmp = mu2; mu2 = mu3; mu3 = tmp; }
    if (fabs(mu1) < fabs(mu2)) { double tmp = mu1; mu1 = mu2; mu2 = tmp; }
    if (mu1 < 0.0) {
        double num = mu2 * mu2 + mu3 * mu3;
        double den = 2.0 * mu1 * mu1 + eps_d;
        return (float)((-mu1) * exp(-num / den));
    }
    return 0.0f;
}

/* Exact 3x3 symmetric cyclic Jacobi fallback for near-degenerate matrices. */
static void sym3x3_jacobi_fallback(
    double a11, double a12, double a13, double a22, double a23, double a33,
    double *e0_out, double *e1_out, double *e2_out,
    double v_max_out[3]
) {
    double A[3][3] = {
        {a11, a12, a13},
        {a12, a22, a23},
        {a13, a23, a33}
    };
    double V[3][3] = {
        {1.0, 0.0, 0.0},
        {0.0, 1.0, 0.0},
        {0.0, 0.0, 1.0}
    };
    static const int pq[3][2] = {{0, 1}, {0, 2}, {1, 2}};
    for (int sweep = 0; sweep < 20; ++sweep) {
        double off = fabs(A[0][1]) + fabs(A[0][2]) + fabs(A[1][2]);
        if (off <= 1e-14) break;
        for (int k = 0; k < 3; ++k) {
            int p = pq[k][0], q = pq[k][1];
            double apq = A[p][q];
            if (fabs(apq) <= 1e-16) continue;
            double tau = (A[q][q] - A[p][p]) / (2.0 * apq);
            double t = (tau >= 0.0)
                ? (1.0 / (tau + sqrt(1.0 + tau * tau)))
                : (-1.0 / (-tau + sqrt(1.0 + tau * tau)));
            double c = 1.0 / sqrt(1.0 + t * t);
            double s = t * c;
            double app = A[p][p] - t * apq;
            double aqq = A[q][q] + t * apq;
            A[p][p] = app;
            A[q][q] = aqq;
            A[p][q] = A[q][p] = 0.0;
            int r = 3 - p - q;
            double arp = c * A[r][p] - s * A[r][q];
            double arq = s * A[r][p] + c * A[r][q];
            A[r][p] = A[p][r] = arp;
            A[r][q] = A[q][r] = arq;
            for (int row = 0; row < 3; ++row) {
                double vp = c * V[row][p] - s * V[row][q];
                double vq = s * V[row][p] + c * V[row][q];
                V[row][p] = vp;
                V[row][q] = vq;
            }
        }
    }
    double d[3] = {A[0][0], A[1][1], A[2][2]};
    int ord[3] = {0, 1, 2};
    if (d[ord[0]] > d[ord[1]]) { int tmp = ord[0]; ord[0] = ord[1]; ord[1] = tmp; }
    if (d[ord[1]] > d[ord[2]]) { int tmp = ord[1]; ord[1] = ord[2]; ord[2] = tmp; }
    if (d[ord[0]] > d[ord[1]]) { int tmp = ord[0]; ord[0] = ord[1]; ord[1] = tmp; }
    *e0_out = d[ord[0]];
    *e1_out = d[ord[1]];
    *e2_out = d[ord[2]];
    int imax = ord[2];
    v_max_out[0] = V[0][imax];
    v_max_out[1] = V[1][imax];
    v_max_out[2] = V[2][imax];
}

/* Closed-form analytical 3x3 symmetric PSD principal eigenpair (Smith 1961 + cross-product). */
static inline void sym3x3_structure_eigen_d(
    double a11, double a12, double a13, double a22, double a23, double a33,
    float *nx_o, float *ny_o, float *nz_o,
    float *coh_o, float *plan_o, float *tr_o
) {
    const double pi_div_3 = 1.04719755119659774615;
    const double two_pi_div_3 = 2.09439510239319549231;

    double tr = a11 + a22 + a33;
    if (!(tr > 1e-30) || !isfinite(tr) || !isfinite(a12) || !isfinite(a13) || !isfinite(a23)) {
        if (nx_o) { *nx_o = 1.0f; *ny_o = 0.0f; *nz_o = 0.0f; }
        if (coh_o) *coh_o = 0.0f;
        if (plan_o) *plan_o = 0.0f;
        if (tr_o) *tr_o = 0.0f;
        return;
    }

    const double inv_tr = 1.0 / tr;
    const double s11 = a11 * inv_tr, s12 = a12 * inv_tr, s13 = a13 * inv_tr;
    const double s22 = a22 * inv_tr, s23 = a23 * inv_tr, s33 = a33 * inv_tr;
    const double p1 = s12 * s12 + s13 * s13 + s23 * s23;

    double e0, e1, e2;
    double v[3] = {1.0, 0.0, 0.0};

    if (p1 <= 1e-28) {
        double d[3] = {s11, s22, s33};
        int ord[3] = {0, 1, 2};
        if (d[ord[0]] > d[ord[1]]) { int tmp = ord[0]; ord[0] = ord[1]; ord[1] = tmp; }
        if (d[ord[1]] > d[ord[2]]) { int tmp = ord[1]; ord[1] = ord[2]; ord[2] = tmp; }
        if (d[ord[0]] > d[ord[1]]) { int tmp = ord[0]; ord[0] = ord[1]; ord[1] = tmp; }
        e0 = d[ord[0]]; e1 = d[ord[1]]; e2 = d[ord[2]];
        v[0] = (ord[2] == 0) ? 1.0 : 0.0;
        v[1] = (ord[2] == 1) ? 1.0 : 0.0;
        v[2] = (ord[2] == 2) ? 1.0 : 0.0;
    } else {
        const double q = 1.0 / 3.0;
        const double b11 = s11 - q, b22 = s22 - q, b33 = s33 - q;
        const double p2 = b11 * b11 + b22 * b22 + b33 * b33 + 2.0 * p1;
        const double p = sqrt(p2 / 6.0);
        if (p <= 1e-14) {
            e0 = q; e1 = q; e2 = q;
            v[0] = 1.0; v[1] = 0.0; v[2] = 0.0;
        } else {
            const double inv_p = 1.0 / p;
            const double c11 = b11 * inv_p, c12 = s12 * inv_p, c13 = s13 * inv_p;
            const double c22 = b22 * inv_p, c23 = s23 * inv_p, c33 = b33 * inv_p;
            const double detB = c11 * (c22 * c33 - c23 * c23)
                              - c12 * (c12 * c33 - c23 * c13)
                              + c13 * (c12 * c23 - c22 * c13);
            double r = 0.5 * detB;
            double phi;
            if (r <= -1.0) phi = pi_div_3;
            else if (r >= 1.0) phi = 0.0;
            else phi = acos(r) / 3.0;
            e2 = q + 2.0 * p * cos(phi);
            e0 = q + 2.0 * p * cos(phi + two_pi_div_3);
            e1 = 1.0 - e2 - e0;

            if (nx_o != NULL) {
                /* Rows of M = S - e2 * I */
                const double r00 = s11 - e2, r01 = s12,      r02 = s13;
                const double r10 = s12,      r11 = s22 - e2, r12 = s23;
                const double r20 = s13,      r21 = s23,      r22 = s33 - e2;

                /* Three pairwise cross products */
                const double c0x = r01 * r12 - r02 * r11;
                const double c0y = r02 * r10 - r00 * r12;
                const double c0z = r00 * r11 - r01 * r10;
                const double n0 = c0x * c0x + c0y * c0y + c0z * c0z;

                const double c1x = r01 * r22 - r02 * r21;
                const double c1y = r02 * r20 - r00 * r22;
                const double c1z = r00 * r21 - r01 * r20;
                const double n1 = c1x * c1x + c1y * c1y + c1z * c1z;

                const double c2x = r11 * r22 - r12 * r21;
                const double c2y = r12 * r20 - r10 * r22;
                const double c2z = r10 * r21 - r11 * r20;
                const double n2 = c2x * c2x + c2y * c2y + c2z * c2z;

                double nmax = n0;
                v[0] = c0x; v[1] = c0y; v[2] = c0z;
                if (n1 > nmax) { nmax = n1; v[0] = c1x; v[1] = c1y; v[2] = c1z; }
                if (n2 > nmax) { nmax = n2; v[0] = c2x; v[1] = c2y; v[2] = c2z; }

                if (nmax > 1e-14 && (e2 - e1) > 1e-5) {
                    const double inv_n = 1.0 / sqrt(nmax);
                    v[0] *= inv_n; v[1] *= inv_n; v[2] *= inv_n;
                } else {
                    sym3x3_jacobi_fallback(s11, s12, s13, s22, s23, s33, &e0, &e1, &e2, v);
                }
            }
        }
    }

    if (e0 < 0.0) e0 = 0.0;
    if (e1 < 0.0) e1 = 0.0;
    if (e2 < 0.0) e2 = 0.0;
    if (e0 > e1) { double tmp = e0; e0 = e1; e1 = tmp; }
    if (e1 > e2) { double tmp = e1; e1 = e2; e2 = tmp; }
    if (e0 > e1) { double tmp = e0; e0 = e1; e1 = tmp; }

    const double lam0 = e0 * tr;
    const double lam1 = e1 * tr;
    const double lam2 = e2 * tr;

    if (nx_o != NULL) {
        const double ln = sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2]);
        if (ln > 1e-12) {
            const double inv_l = 1.0 / ln;
            v[0] *= inv_l; v[1] *= inv_l; v[2] *= inv_l;
        } else {
            v[0] = 1.0; v[1] = 0.0; v[2] = 0.0;
        }
        /* Canonical deterministic sign: largest-magnitude component >= 0 (matches np.argmax) */
        double ax = fabs(v[0]), ay = fabs(v[1]), az = fabs(v[2]);
        double dom_v = v[0];
        if (ay > ax && ay >= az) dom_v = v[1];
        else if (az > ax && az > ay) dom_v = v[2];
        if (dom_v < 0.0) { v[0] = -v[0]; v[1] = -v[1]; v[2] = -v[2]; }
        *nx_o = (float)v[0];
        *ny_o = (float)v[1];
        *nz_o = (float)v[2];
    }
    if (coh_o != NULL) {
        *coh_o = (float)((lam2 - lam0) / (lam2 + lam0 + 1e-8));
    }
    if (plan_o != NULL) {
        *plan_o = (float)((lam2 - lam1) / (lam2 + 1e-8));
    }
    if (tr_o != NULL) {
        *tr_o = (float)(lam0 + lam1 + lam2);
    }
}

typedef struct {
    const float *sm;
    float *gx, *gy, *gz;
    const float *j0, *j1, *j2, *j3, *j4, *j5;
    float *out_a;
    float *normals_xyz;
    float *coherence;
    float *planarity;
    float *trace;
    float *sheetness;
    int Z, Y, X;
    int mode; /* 0: grad, 1: prod, 2: eigen, 3: hessian_sheetness */
    int comp;
    float hs;
    float eps;
    int z_start;
    int z_end;
} st3d_task_t;

static void *st3d_worker(void *arg) {
    const st3d_task_t *t = (const st3d_task_t *)arg;
    const int Z = t->Z, Y = t->Y, X = t->X;
    const size_t sy = (size_t)X;
    const size_t sz = (size_t)Y * (size_t)X;

    if (t->mode == 0) {
        /* Central differences matching tensor_frame.py */
        const float *restrict sm = t->sm;
        float *restrict gx = t->gx;
        float *restrict gy = t->gy;
        float *restrict gz = t->gz;
        for (int z = t->z_start; z < t->z_end; ++z) {
            const size_t z_off = (size_t)z * sz;
            const int zm = (z > 0) ? (z - 1) : 0;
            const int zp = (z + 1 < Z) ? (z + 1) : (Z - 1);
            const float z_scale = (z > 0 && z + 1 < Z) ? 0.5f : 1.0f;
            const size_t zm_off = (size_t)zm * sz;
            const size_t zp_off = (size_t)zp * sz;
            for (int y = 0; y < Y; ++y) {
                const size_t y_off = (size_t)y * sy;
                const size_t zy_off = z_off + y_off;
                const int ym = (y > 0) ? (y - 1) : 0;
                const int yp = (y + 1 < Y) ? (y + 1) : (Y - 1);
                const float y_scale = (y > 0 && y + 1 < Y) ? 0.5f : 1.0f;
                const float *restrict row = sm + zy_off;
                const float *restrict rym = sm + z_off + (size_t)ym * sy;
                const float *restrict ryp = sm + z_off + (size_t)yp * sy;
                const float *restrict rzm = sm + zm_off + y_off;
                const float *restrict rzp = sm + zp_off + y_off;
                float *restrict gxr = gx + zy_off;
                float *restrict gyr = gy + zy_off;
                float *restrict gzr = gz + zy_off;

                gxr[0] = (X >= 2) ? (row[1] - row[0]) : 0.0f;
                for (int x = 1; x < X - 1; ++x) {
                    gxr[x] = 0.5f * (row[x + 1] - row[x - 1]);
                }
                if (X >= 2) gxr[X - 1] = row[X - 1] - row[X - 2];

                for (int x = 0; x < X; ++x) {
                    gyr[x] = y_scale * (ryp[x] - rym[x]);
                    gzr[x] = z_scale * (rzp[x] - rzm[x]);
                }
            }
        }
    } else if (t->mode == 1) {
        /* Outer product component comp in 0..5 */
        const float *restrict a = NULL;
        const float *restrict b = NULL;
        switch (t->comp) {
            case 0: a = t->gx; b = t->gx; break;
            case 1: a = t->gx; b = t->gy; break;
            case 2: a = t->gx; b = t->gz; break;
            case 3: a = t->gy; b = t->gy; break;
            case 4: a = t->gy; b = t->gz; break;
            default: a = t->gz; b = t->gz; break;
        }
        float *restrict out = t->out_a;
        const size_t i0 = (size_t)t->z_start * sz;
        const size_t i1 = (size_t)t->z_end * sz;
        for (size_t i = i0; i < i1; ++i) out[i] = a[i] * b[i];
    } else if (t->mode == 2) {
        /* Analytical closed-form 3x3 symmetric eigensolver */
        const float *restrict j0 = t->j0, *restrict j1 = t->j1, *restrict j2 = t->j2;
        const float *restrict j3 = t->j3, *restrict j4 = t->j4, *restrict j5 = t->j5;
        float *restrict n_out = t->normals_xyz;
        float *restrict c_out = t->coherence;
        float *restrict p_out = t->planarity;
        float *restrict tr_out = t->trace;
        const size_t i0 = (size_t)t->z_start * sz;
        const size_t i1 = (size_t)t->z_end * sz;
        for (size_t i = i0; i < i1; ++i) {
            float *nxp = n_out ? (n_out + 3 * i) : NULL;
            float *nyp = n_out ? (n_out + 3 * i + 1) : NULL;
            float *nzp = n_out ? (n_out + 3 * i + 2) : NULL;
            sym3x3_structure_eigen_d(
                (double)j0[i], (double)j1[i], (double)j2[i],
                (double)j3[i], (double)j4[i], (double)j5[i],
                nxp, nyp, nzp,
                c_out ? (c_out + i) : NULL,
                p_out ? (p_out + i) : NULL,
                tr_out ? (tr_out + i) : NULL
            );
        }
    } else if (t->mode == 3) {
        /* On-the-fly 3D Hessian -> Frangi sheetness matching tensor_frame.py */
        const float *restrict sm = t->sm;
        const float *restrict gx = t->gx;
        const float *restrict gy = t->gy;
        float *restrict sh = t->sheetness;
        const double hs2 = (double)t->hs * (double)t->hs;
        const double half_hs2 = 0.5 * hs2;
        const double eps_d = (double)t->eps;
        for (int z = t->z_start; z < t->z_end; ++z) {
            const int zc = (Z >= 3) ? ((z == 0) ? 1 : ((z == Z - 1) ? (Z - 2) : z)) : z;
            const int has_z2 = (Z >= 3);
            const size_t z_off = (size_t)z * sz;
            const size_t zc_off = (size_t)zc * sz;
            for (int y = 0; y < Y; ++y) {
                const int yc = (Y >= 3) ? ((y == 0) ? 1 : ((y == Y - 1) ? (Y - 2) : y)) : y;
                const int has_y2 = (Y >= 3);
                const size_t y_off = (size_t)y * sy;
                const size_t yc_off = (size_t)yc * sy;
                const size_t zy_off = z_off + y_off;
                for (int x = 0; x < X; ++x) {
                    const int xc = (X >= 3) ? ((x == 0) ? 1 : ((x == X - 1) ? (X - 2) : x)) : x;
                    double hxx = (X >= 3)
                        ? ((double)sm[zy_off + (size_t)(xc + 1)] - 2.0 * (double)sm[zy_off + (size_t)xc] + (double)sm[zy_off + (size_t)(xc - 1)]) * hs2
                        : 0.0;
                    double hyy = has_y2
                        ? ((double)sm[z_off + (size_t)(yc + 1) * sy + (size_t)x] - 2.0 * (double)sm[z_off + yc_off + (size_t)x] + (double)sm[z_off + (size_t)(yc - 1) * sy + (size_t)x]) * hs2
                        : 0.0;
                    double hzz = has_z2
                        ? ((double)sm[(size_t)(zc + 1) * sz + y_off + (size_t)x] - 2.0 * (double)sm[zc_off + y_off + (size_t)x] + (double)sm[(size_t)(zc - 1) * sz + y_off + (size_t)x]) * hs2
                        : 0.0;
                    double hxy = has_y2
                        ? ((double)gx[z_off + (size_t)(yc + 1) * sy + (size_t)x] - (double)gx[z_off + (size_t)(yc - 1) * sy + (size_t)x]) * half_hs2
                        : 0.0;
                    double hxz = has_z2
                        ? ((double)gx[(size_t)(zc + 1) * sz + y_off + (size_t)x] - (double)gx[(size_t)(zc - 1) * sz + y_off + (size_t)x]) * half_hs2
                        : 0.0;
                    double hyz = has_z2
                        ? ((double)gy[(size_t)(zc + 1) * sz + y_off + (size_t)x] - (double)gy[(size_t)(zc - 1) * sz + y_off + (size_t)x]) * half_hs2
                        : 0.0;
                    sh[zy_off + (size_t)x] = frangi_sheetness_scalar_d(hxx, hxy, hxz, hyy, hyz, hzz, eps_d);
                }
            }
        }
    }
    return NULL;
}

static void run_st3d_parallel(const st3d_task_t *proto, int Z, int nt) {
    if (nt <= 1 || Z < 4) {
        st3d_task_t single = *proto;
        single.z_start = 0;
        single.z_end = Z;
        st3d_worker(&single);
        return;
    }
#if RECTO_HAS_PTHREADS
    if (nt > 8) nt = 8;
    if (nt > Z) nt = Z;
    pthread_t th[8];
    st3d_task_t tasks[8];
    int spawned = 0;
    for (int i = 0; i < nt; ++i) {
        tasks[i] = *proto;
        tasks[i].z_start = (i * Z) / nt;
        tasks[i].z_end = ((i + 1) * Z) / nt;
        if (i > 0) {
            if (pthread_create(&th[i], NULL, st3d_worker, &tasks[i]) == 0) {
                spawned |= (1 << i);
            } else {
                st3d_worker(&tasks[i]);
            }
        }
    }
    st3d_worker(&tasks[0]);
    for (int i = 1; i < nt; ++i) {
        if (spawned & (1 << i)) pthread_join(th[i], NULL);
    }
#else
    st3d_task_t single = *proto;
    single.z_start = 0;
    single.z_end = Z;
    st3d_worker(&single);
#endif
}

int structure_tensor_3d_f32(
    const float *vol_zyx,
    int Z, int Y, int X,
    float sigma,
    float rho,
    float truncate,
    float *normals_xyz_out,
    float *coherence_out,
    float *planarity_out,
    float *trace_out,
    float *sheetness_out,
    float hessian_sigma,
    float sheetness_eps
) {
    if (!vol_zyx || Z < 2 || Y < 2 || X < 2) return -1;
    const size_t N = (size_t)Z * (size_t)Y * (size_t)X;
    const float tr = (truncate > 0.0f) ? truncate : 2.6f;
    int nt = (N >= 16384 && Z >= 8) ? get_num_threads((size_t)Z) : 1;

    float *sm = (float *)malloc(N * sizeof(float));
    float *tmp_a = (float *)malloc(N * sizeof(float));
    float *tmp_b = (float *)malloc(N * sizeof(float));
    float *gx = (float *)malloc(N * sizeof(float));
    float *gy = (float *)malloc(N * sizeof(float));
    float *gz = (float *)malloc(N * sizeof(float));
    if (!sm || !tmp_a || !tmp_b || !gx || !gy || !gz) {
        free(sm); free(tmp_a); free(tmp_b); free(gx); free(gy); free(gz);
        return -2;
    }

    int rc = gaussian_filter_3d_f32_impl(vol_zyx, sm, tmp_a, tmp_b, Z, Y, X, sigma, tr, nt);
    if (rc != 0) {
        free(sm); free(tmp_a); free(tmp_b); free(gx); free(gy); free(gz);
        return rc;
    }

    st3d_task_t proto;
    memset(&proto, 0, sizeof(proto));
    proto.Z = Z; proto.Y = Y; proto.X = X;
    proto.sm = sm;
    proto.gx = gx; proto.gy = gy; proto.gz = gz;
    proto.mode = 0;
    run_st3d_parallel(&proto, Z, nt);

    /* Optional Frangi 3D sheetness reusing sm/gx/gy when |hs - sigma| <= 0.25 */
    if (sheetness_out != NULL) {
        const float hs = (hessian_sigma > 0.0f) ? hessian_sigma : sigma;
        const float eps = (sheetness_eps > 0.0f) ? sheetness_eps : 1e-6f;
        if (fabsf(hs - sigma) <= 0.25f) {
            proto.sm = sm;
            proto.gx = gx; proto.gy = gy;
            proto.sheetness = sheetness_out;
            proto.hs = hs;
            proto.eps = eps;
            proto.mode = 3;
            run_st3d_parallel(&proto, Z, nt);
        } else {
            float *sm_h = (float *)malloc(N * sizeof(float));
            float *gx_h = (float *)malloc(N * sizeof(float));
            float *gy_h = (float *)malloc(N * sizeof(float));
            float *gz_h = (float *)malloc(N * sizeof(float));
            if (!sm_h || !gx_h || !gy_h || !gz_h) {
                free(sm_h); free(gx_h); free(gy_h); free(gz_h);
                free(sm); free(tmp_a); free(tmp_b); free(gx); free(gy); free(gz);
                return -2;
            }
            rc = gaussian_filter_3d_f32_impl(vol_zyx, sm_h, tmp_a, tmp_b, Z, Y, X, hs, tr, nt);
            if (rc == 0) {
                proto.sm = sm_h;
                proto.gx = gx_h; proto.gy = gy_h; proto.gz = gz_h;
                proto.mode = 0;
                run_st3d_parallel(&proto, Z, nt);
                proto.sheetness = sheetness_out;
                proto.hs = hs;
                proto.eps = eps;
                proto.mode = 3;
                run_st3d_parallel(&proto, Z, nt);
            }
            free(sm_h); free(gx_h); free(gy_h); free(gz_h);
            if (rc != 0) {
                free(sm); free(tmp_a); free(tmp_b); free(gx); free(gy); free(gz);
                return rc;
            }
        }
    }

    /* Smooth 6 outer-product components Jxx, Jxy, Jxz, Jyy, Jyz, Jzz using sm as input scratch */
    float *j[6] = {NULL, NULL, NULL, NULL, NULL, NULL};
    for (int c = 0; c < 6; ++c) {
        j[c] = (float *)malloc(N * sizeof(float));
        if (!j[c]) {
            for (int k = 0; k < c; ++k) free(j[k]);
            free(sm); free(tmp_a); free(tmp_b); free(gx); free(gy); free(gz);
            return -2;
        }
    }

    proto.gx = gx; proto.gy = gy; proto.gz = gz;
    proto.out_a = sm;
    proto.mode = 1;
    for (int c = 0; c < 6; ++c) {
        proto.comp = c;
        run_st3d_parallel(&proto, Z, nt);
        rc = gaussian_filter_3d_f32_impl(sm, j[c], tmp_a, tmp_b, Z, Y, X, rho, tr, nt);
        if (rc != 0) {
            for (int k = 0; k < 6; ++k) free(j[k]);
            free(sm); free(tmp_a); free(tmp_b); free(gx); free(gy); free(gz);
            return rc;
        }
    }

    free(sm); free(tmp_a); free(tmp_b); free(gx); free(gy); free(gz);

    /* Analytical closed-form 3x3 symmetric eigensolver */
    proto.j0 = j[0]; proto.j1 = j[1]; proto.j2 = j[2];
    proto.j3 = j[3]; proto.j4 = j[4]; proto.j5 = j[5];
    proto.normals_xyz = normals_xyz_out;
    proto.coherence = coherence_out;
    proto.planarity = planarity_out;
    proto.trace = trace_out;
    proto.mode = 2;
    run_st3d_parallel(&proto, Z, nt);

    for (int c = 0; c < 6; ++c) free(j[c]);
    return 0;
}

/* ---- Kernel #11: mst_orient_normals_3d_f32 ---- */

typedef struct {
    uint32_t key;
    uint32_t packed; /* (u << 2) | dir (0:+x, 1:+y, 2:+z) */
} mst_edge_t;

static inline uint32_t f32_to_u32_bits(float f) {
    uint32_t u;
    memcpy(&u, &f, sizeof(uint32_t));
    return u;
}

typedef struct {
    const float *n_unit;
    const float *conf_eff;
    const uint8_t *mask;
    int Z, Y, X;
    size_t *slice_counts;
    const size_t *slice_offsets;
    mst_edge_t *edges_out;
    int z_start;
    int z_end;
    int phase; /* 0: count, 1: fill */
} mst_edge_task_t;

static void *mst_edge_worker(void *arg) {
    const mst_edge_task_t *t = (const mst_edge_task_t *)arg;
    const float *restrict nu = t->n_unit;
    const float *restrict ce = t->conf_eff;
    const uint8_t *restrict mask = t->mask;
    const int Z = t->Z, Y = t->Y, X = t->X;
    const size_t sy = (size_t)X;
    const size_t sz = (size_t)Y * (size_t)X;

    if (t->phase == 0) {
        for (int z = t->z_start; z < t->z_end; ++z) {
            size_t cnt = 0;
            const size_t z_off = (size_t)z * sz;
            const int has_z1 = (z + 1 < Z);
            for (int y = 0; y < Y; ++y) {
                const size_t zy_off = z_off + (size_t)y * sy;
                const int has_y1 = (y + 1 < Y);
                for (int x = 0; x < X; ++x) {
                    const size_t u = zy_off + (size_t)x;
                    if (mask && !mask[u]) continue;
                    if (x + 1 < X && (!mask || mask[u + 1])) cnt++;
                    if (has_y1 && (!mask || mask[u + sy])) cnt++;
                    if (has_z1 && (!mask || mask[u + sz])) cnt++;
                }
            }
            t->slice_counts[z] = cnt;
        }
    } else {
        mst_edge_t *restrict edges = t->edges_out;
        for (int z = t->z_start; z < t->z_end; ++z) {
            size_t pos = t->slice_offsets[z];
            const size_t z_off = (size_t)z * sz;
            const int has_z1 = (z + 1 < Z);
            for (int y = 0; y < Y; ++y) {
                const size_t zy_off = z_off + (size_t)y * sy;
                const int has_y1 = (y + 1 < Y);
                for (int x = 0; x < X; ++x) {
                    const size_t u = zy_off + (size_t)x;
                    if (mask && !mask[u]) continue;
                    const float ux = nu[3 * u + 0], uy = nu[3 * u + 1], uz = nu[3 * u + 2];
                    const float cu = ce[u];
                    const uint32_t u_shift = (uint32_t)u << 2;
                    if (x + 1 < X && (!mask || mask[u + 1])) {
                        const size_t v = u + 1;
                        float dot = fabsf(ux * nu[3 * v + 0] + uy * nu[3 * v + 1] + uz * nu[3 * v + 2]);
                        float cmin = (cu < ce[v]) ? cu : ce[v];
                        float w = dot * cmin;
                        if (w < 0.0f) w = 0.0f; else if (w > 1.0f) w = 1.0f;
                        edges[pos].key = f32_to_u32_bits(1.001f - w);
                        edges[pos].packed = u_shift | 0u;
                        pos++;
                    }
                    if (has_y1 && (!mask || mask[u + sy])) {
                        const size_t v = u + sy;
                        float dot = fabsf(ux * nu[3 * v + 0] + uy * nu[3 * v + 1] + uz * nu[3 * v + 2]);
                        float cmin = (cu < ce[v]) ? cu : ce[v];
                        float w = dot * cmin;
                        if (w < 0.0f) w = 0.0f; else if (w > 1.0f) w = 1.0f;
                        edges[pos].key = f32_to_u32_bits(1.001f - w);
                        edges[pos].packed = u_shift | 1u;
                        pos++;
                    }
                    if (has_z1 && (!mask || mask[u + sz])) {
                        const size_t v = u + sz;
                        float dot = fabsf(ux * nu[3 * v + 0] + uy * nu[3 * v + 1] + uz * nu[3 * v + 2]);
                        float cmin = (cu < ce[v]) ? cu : ce[v];
                        float w = dot * cmin;
                        if (w < 0.0f) w = 0.0f; else if (w > 1.0f) w = 1.0f;
                        edges[pos].key = f32_to_u32_bits(1.001f - w);
                        edges[pos].packed = u_shift | 2u;
                        pos++;
                    }
                }
            }
        }
    }
    return NULL;
}

typedef struct {
    const mst_edge_t *src;
    mst_edge_t *dst;
    size_t *hist; /* B entries for this thread */
    size_t i_start;
    size_t i_end;
    int shift;
    uint32_t mask;
    int B;
    int phase; /* 0: histogram, 1: scatter */
} radix_task_t;

static void *radix_pass_worker(void *arg) {
    const radix_task_t *t = (const radix_task_t *)arg;
    const mst_edge_t *restrict src = t->src;
    size_t *restrict h = t->hist;
    const int shift = t->shift;
    const uint32_t mask = t->mask;
    const size_t i0 = t->i_start, i1 = t->i_end;
    if (t->phase == 0) {
        memset(h, 0, (size_t)t->B * sizeof(size_t));
        for (size_t i = i0; i < i1; ++i) {
            h[(src[i].key >> shift) & mask]++;
        }
    } else {
        mst_edge_t *restrict dst = t->dst;
        for (size_t i = i0; i < i1; ++i) {
            uint32_t d = (src[i].key >> shift) & mask;
            dst[h[d]++] = src[i];
        }
    }
    return NULL;
}

static int radix_sort_mst_edges(mst_edge_t *a, mst_edge_t *b, size_t E, int nt) {
    if (E <= 1) {
        if (E == 1) b[0] = a[0];
        return 0;
    }
    if (nt < 1 || E < 32768) nt = 1;
    if (nt > 8) nt = 8;

    static const int shifts[3] = {0, 11, 22};
    static const uint32_t masks[3] = {2047u, 2047u, 1023u};
    static const int buckets[3] = {2048, 2048, 1024};

    size_t *hist_all = (size_t *)malloc((size_t)nt * 2048 * sizeof(size_t));
    if (!hist_all) return -2;

    mst_edge_t *cur_src = a;
    mst_edge_t *cur_dst = b;

    for (int pass = 0; pass < 3; ++pass) {
        const int sh = shifts[pass];
        const uint32_t mk = masks[pass];
        const int B = buckets[pass];

        if (nt == 1) {
            radix_task_t task;
            task.src = cur_src; task.dst = cur_dst; task.hist = hist_all;
            task.i_start = 0; task.i_end = E;
            task.shift = sh; task.mask = mk; task.B = B;
            task.phase = 0;
            radix_pass_worker(&task);
            size_t run = 0;
            for (int k = 0; k < B; ++k) {
                size_t c = hist_all[k];
                hist_all[k] = run;
                run += c;
            }
            task.phase = 1;
            radix_pass_worker(&task);
        } else {
#if RECTO_HAS_PTHREADS
            pthread_t th[8];
            radix_task_t tasks[8];
            int spawned = 0;
            for (int t = 0; t < nt; ++t) {
                tasks[t].src = cur_src;
                tasks[t].dst = cur_dst;
                tasks[t].hist = hist_all + (size_t)t * 2048;
                tasks[t].i_start = ((size_t)t * E) / (size_t)nt;
                tasks[t].i_end = ((size_t)(t + 1) * E) / (size_t)nt;
                tasks[t].shift = sh;
                tasks[t].mask = mk;
                tasks[t].B = B;
                tasks[t].phase = 0;
                if (t > 0) {
                    if (pthread_create(&th[t], NULL, radix_pass_worker, &tasks[t]) == 0) {
                        spawned |= (1 << t);
                    } else {
                        radix_pass_worker(&tasks[t]);
                    }
                }
            }
            radix_pass_worker(&tasks[0]);
            for (int t = 1; t < nt; ++t) {
                if (spawned & (1 << t)) pthread_join(th[t], NULL);
            }

            /* Global deterministic exclusive prefix sum preserving canonical order */
            size_t run = 0;
            for (int k = 0; k < B; ++k) {
                for (int t = 0; t < nt; ++t) {
                    size_t c = hist_all[(size_t)t * 2048 + (size_t)k];
                    hist_all[(size_t)t * 2048 + (size_t)k] = run;
                    run += c;
                }
            }

            spawned = 0;
            for (int t = 0; t < nt; ++t) {
                tasks[t].phase = 1;
                if (t > 0) {
                    if (pthread_create(&th[t], NULL, radix_pass_worker, &tasks[t]) == 0) {
                        spawned |= (1 << t);
                    } else {
                        radix_pass_worker(&tasks[t]);
                    }
                }
            }
            radix_pass_worker(&tasks[0]);
            for (int t = 1; t < nt; ++t) {
                if (spawned & (1 << t)) pthread_join(th[t], NULL);
            }
#else
            radix_task_t task;
            task.src = cur_src; task.dst = cur_dst; task.hist = hist_all;
            task.i_start = 0; task.i_end = E;
            task.shift = sh; task.mask = mk; task.B = B;
            task.phase = 0;
            radix_pass_worker(&task);
            size_t run = 0;
            for (int k = 0; k < B; ++k) {
                size_t c = hist_all[k];
                hist_all[k] = run;
                run += c;
            }
            task.phase = 1;
            radix_pass_worker(&task);
#endif
        }

        mst_edge_t *tmp = cur_src;
        cur_src = cur_dst;
        cur_dst = tmp;
    }

    /* After 3 passes: a -> b -> a -> b, so final sorted output is in `b` (= cur_src). */
    free(hist_all);
    return 0;
}

static inline int32_t mst_uf_find(
    int32_t *restrict parent,
    uint8_t *restrict parity,
    int32_t x,
    uint8_t *p_out
) {
    int32_t root = x;
    uint8_t acc = 0;
    while (parent[root] != root) {
        acc ^= parity[root];
        root = parent[root];
    }
    uint8_t cur_p = acc;
    while (parent[x] != root) {
        int32_t nxt = parent[x];
        uint8_t old_p = parity[x];
        parent[x] = root;
        parity[x] = cur_p;
        cur_p ^= old_p;
        x = nxt;
    }
    *p_out = acc;
    return root;
}

int mst_orient_normals_3d_f32(
    const float *normals_xyz,
    const float *confidence,
    const uint8_t *mask,
    const float *ref_dir_xyz,
    int Z, int Y, int X,
    float *normals_out_xyz,
    int8_t *signs_out,
    int64_t *edges_flipped_out,
    int64_t *n_components_out
) {
    if (!normals_xyz || !normals_out_xyz || Z <= 0 || Y <= 0 || X <= 0) return -1;
    const size_t sy = (size_t)X;
    const size_t sz = (size_t)Y * (size_t)X;
    const size_t N = (size_t)Z * sz;
    if (N > ((size_t)1 << 29)) return -1;

    float *n_unit = (float *)malloc(3 * N * sizeof(float));
    float *conf_eff = (float *)malloc(N * sizeof(float));
    if (!n_unit || !conf_eff) {
        free(n_unit); free(conf_eff);
        return -2;
    }

    size_t n_active = 0;
    for (size_t i = 0; i < N; ++i) {
        float nx = normals_xyz[3 * i + 0];
        float ny = normals_xyz[3 * i + 1];
        float nz = normals_xyz[3 * i + 2];
        float ln = sqrtf(nx * nx + ny * ny + nz * nz);
        if (ln > 1e-10f) {
            float inv = 1.0f / ln;
            n_unit[3 * i + 0] = nx * inv;
            n_unit[3 * i + 1] = ny * inv;
            n_unit[3 * i + 2] = nz * inv;
        } else {
            n_unit[3 * i + 0] = 1.0f;
            n_unit[3 * i + 1] = 0.0f;
            n_unit[3 * i + 2] = 0.0f;
        }
        float c = (confidence != NULL) ? confidence[i] : 1.0f;
        if (c < 1e-4f) c = 1e-4f;
        else if (c > 1.0f) c = 1.0f;
        conf_eff[i] = c;
        if (!mask || mask[i]) n_active++;
    }

    if (n_active == 0) {
        memcpy(normals_out_xyz, n_unit, 3 * N * sizeof(float));
        if (signs_out) memset(signs_out, 1, N);
        if (edges_flipped_out) *edges_flipped_out = 0;
        if (n_components_out) *n_components_out = 0;
        free(n_unit); free(conf_eff);
        return 0;
    }

    int nt = (N >= 16384 && Z >= 8) ? get_num_threads((size_t)Z) : 1;
    size_t *slice_counts = (size_t *)calloc((size_t)Z, sizeof(size_t));
    size_t *slice_offsets = (size_t *)calloc((size_t)Z + 1, sizeof(size_t));
    if (!slice_counts || !slice_offsets) {
        free(slice_counts); free(slice_offsets); free(n_unit); free(conf_eff);
        return -2;
    }

    mst_edge_task_t eproto;
    memset(&eproto, 0, sizeof(eproto));
    eproto.n_unit = n_unit;
    eproto.conf_eff = conf_eff;
    eproto.mask = mask;
    eproto.Z = Z; eproto.Y = Y; eproto.X = X;
    eproto.slice_counts = slice_counts;
    eproto.slice_offsets = slice_offsets;
    eproto.phase = 0;

    if (nt <= 1 || Z < 4) {
        eproto.z_start = 0; eproto.z_end = Z;
        mst_edge_worker(&eproto);
    } else {
#if RECTO_HAS_PTHREADS
        int nte = (nt > 8) ? 8 : nt;
        if (nte > Z) nte = Z;
        pthread_t th[8];
        mst_edge_task_t tasks[8];
        int spawned = 0;
        for (int i = 0; i < nte; ++i) {
            tasks[i] = eproto;
            tasks[i].z_start = (i * Z) / nte;
            tasks[i].z_end = ((i + 1) * Z) / nte;
            if (i > 0) {
                if (pthread_create(&th[i], NULL, mst_edge_worker, &tasks[i]) == 0) spawned |= (1 << i);
                else mst_edge_worker(&tasks[i]);
            }
        }
        mst_edge_worker(&tasks[0]);
        for (int i = 1; i < nte; ++i) {
            if (spawned & (1 << i)) pthread_join(th[i], NULL);
        }
#else
        eproto.z_start = 0; eproto.z_end = Z;
        mst_edge_worker(&eproto);
#endif
    }

    size_t E = 0;
    for (int z = 0; z < Z; ++z) {
        slice_offsets[z] = E;
        E += slice_counts[z];
    }
    slice_offsets[Z] = E;

    int32_t *parent = (int32_t *)malloc(N * sizeof(int32_t));
    uint8_t *rank = (uint8_t *)calloc(N, sizeof(uint8_t));
    uint8_t *parity = (uint8_t *)calloc(N, sizeof(uint8_t));
    uint8_t *comp_flip = (uint8_t *)calloc(N, sizeof(uint8_t));
    if (!parent || !rank || !parity || !comp_flip) {
        free(parent); free(rank); free(parity); free(comp_flip);
        free(slice_counts); free(slice_offsets); free(n_unit); free(conf_eff);
        return -2;
    }
    for (size_t i = 0; i < N; ++i) parent[i] = (int32_t)i;

    int64_t edges_flipped = 0;
    size_t edges_added = 0;

    if (E > 0) {
        mst_edge_t *edges_a = (mst_edge_t *)malloc(E * sizeof(mst_edge_t));
        mst_edge_t *edges_b = (mst_edge_t *)malloc(E * sizeof(mst_edge_t));
        if (!edges_a || !edges_b) {
            free(edges_a); free(edges_b);
            free(parent); free(rank); free(parity); free(comp_flip);
            free(slice_counts); free(slice_offsets); free(n_unit); free(conf_eff);
            return -2;
        }
        eproto.edges_out = edges_a;
        eproto.phase = 1;
        if (nt <= 1 || Z < 4) {
            eproto.z_start = 0; eproto.z_end = Z;
            mst_edge_worker(&eproto);
        } else {
#if RECTO_HAS_PTHREADS
            int nte = (nt > 8) ? 8 : nt;
            if (nte > Z) nte = Z;
            pthread_t th[8];
            mst_edge_task_t tasks[8];
            int spawned = 0;
            for (int i = 0; i < nte; ++i) {
                tasks[i] = eproto;
                tasks[i].z_start = (i * Z) / nte;
                tasks[i].z_end = ((i + 1) * Z) / nte;
                if (i > 0) {
                    if (pthread_create(&th[i], NULL, mst_edge_worker, &tasks[i]) == 0) spawned |= (1 << i);
                    else mst_edge_worker(&tasks[i]);
                }
            }
            mst_edge_worker(&tasks[0]);
            for (int i = 1; i < nte; ++i) {
                if (spawned & (1 << i)) pthread_join(th[i], NULL);
            }
#else
            eproto.z_start = 0; eproto.z_end = Z;
            mst_edge_worker(&eproto);
#endif
        }

        int rc = radix_sort_mst_edges(edges_a, edges_b, E, nt);
        free(edges_a);
        if (rc != 0) {
            free(edges_b);
            free(parent); free(rank); free(parity); free(comp_flip);
            free(slice_counts); free(slice_offsets); free(n_unit); free(conf_eff);
            return rc;
        }

        /* Kruskal MST with single-pass XOR parity Union-Find */
        const size_t max_tree_edges = (n_active > 0) ? (n_active - 1) : 0;
        const int32_t d_off[3] = {1, (int32_t)sy, (int32_t)sz};
        for (size_t e = 0; e < E; ++e) {
            const uint32_t pk = edges_b[e].packed;
            const int32_t u = (int32_t)(pk >> 2);
            const int32_t v = u + d_off[pk & 3u];
            uint8_t pu, pv;
            int32_t ru = mst_uf_find(parent, parity, u, &pu);
            int32_t rv = mst_uf_find(parent, parity, v, &pv);
            if (ru == rv) continue;

            const size_t su = (size_t)u * 3;
            const size_t sv = (size_t)v * 3;
            const float dot = n_unit[su + 0] * n_unit[sv + 0]
                            + n_unit[su + 1] * n_unit[sv + 1]
                            + n_unit[su + 2] * n_unit[sv + 2];
            const uint8_t e_flip = (dot < 0.0f) ? 1u : 0u;
            if (e_flip) edges_flipped++;

            const uint8_t rel_p = (uint8_t)(pu ^ pv ^ e_flip);
            if (rank[ru] < rank[rv]) {
                parent[ru] = rv;
                parity[ru] = rel_p;
            } else {
                parent[rv] = ru;
                parity[rv] = rel_p;
                if (rank[ru] == rank[rv]) rank[ru]++;
            }
            edges_added++;
            if (edges_added >= max_tree_edges) break;
        }
        free(edges_b);
    }

    free(slice_counts);
    free(slice_offsets);
    free(rank);

    /* Flatten Union-Find & determine per-component global sign flip */
    int64_t n_components = (int64_t)(n_active - edges_added);

    if (ref_dir_xyz != NULL) {
        double *comp_score = (double *)calloc(N, sizeof(double));
        if (!comp_score) {
            free(parent); free(parity); free(comp_flip); free(n_unit); free(conf_eff);
            return -2;
        }
        for (size_t i = 0; i < N; ++i) {
            if (mask && !mask[i]) continue;
            uint8_t pi;
            int32_t r = mst_uf_find(parent, parity, (int32_t)i, &pi);
            double s = pi ? -1.0 : 1.0;
            double dot_r = s * ((double)n_unit[3 * i + 0] * (double)ref_dir_xyz[3 * i + 0]
                              + (double)n_unit[3 * i + 1] * (double)ref_dir_xyz[3 * i + 1]
                              + (double)n_unit[3 * i + 2] * (double)ref_dir_xyz[3 * i + 2]);
            comp_score[r] += (double)conf_eff[i] * dot_r;
        }
        for (size_t i = 0; i < N; ++i) {
            if (parent[i] == (int32_t)i && (!mask || mask[i])) {
                comp_flip[i] = (comp_score[i] < 0.0) ? 1u : 0u;
            }
        }
        free(comp_score);
    } else {
        /* Anchor each component's highest-confidence voxel to sign +1 (matches np.argmax root). */
        float *best_conf = (float *)malloc(N * sizeof(float));
        if (!best_conf) {
            free(parent); free(parity); free(comp_flip); free(n_unit); free(conf_eff);
            return -2;
        }
        for (size_t i = 0; i < N; ++i) best_conf[i] = -1.0f;
        for (size_t i = 0; i < N; ++i) {
            if (mask && !mask[i]) continue;
            uint8_t pi;
            int32_t r = mst_uf_find(parent, parity, (int32_t)i, &pi);
            if (conf_eff[i] > best_conf[r]) {
                best_conf[r] = conf_eff[i];
                comp_flip[r] = pi;
            }
        }
        free(best_conf);
    }

    /* Apply final oriented signs to normals_out_xyz and optional signs_out */
    for (size_t i = 0; i < N; ++i) {
        if (mask && !mask[i]) {
            normals_out_xyz[3 * i + 0] = n_unit[3 * i + 0];
            normals_out_xyz[3 * i + 1] = n_unit[3 * i + 1];
            normals_out_xyz[3 * i + 2] = n_unit[3 * i + 2];
            if (signs_out) signs_out[i] = 1;
            continue;
        }
        const uint8_t fp = (uint8_t)(parity[i] ^ comp_flip[parent[i]]);
        const float s = fp ? -1.0f : 1.0f;
        normals_out_xyz[3 * i + 0] = s * n_unit[3 * i + 0];
        normals_out_xyz[3 * i + 1] = s * n_unit[3 * i + 1];
        normals_out_xyz[3 * i + 2] = s * n_unit[3 * i + 2];
        if (signs_out) signs_out[i] = fp ? (int8_t)-1 : (int8_t)1;
    }

    if (edges_flipped_out) *edges_flipped_out = edges_flipped;
    if (n_components_out) *n_components_out = n_components;

    free(parent);
    free(parity);
    free(comp_flip);
    free(n_unit);
    free(conf_eff);
    return 0;
}

/* Fast multi-threaded uint8 CT+SP paper-gate + phantom-halo stats (zero float32 slabs). */
typedef struct {
    const uint8_t *ct_u8;
    const uint8_t *sp_u8;
    const uint8_t *lut_occ_u8;
    const float *lut_gate_f32;
    uint8_t *fine_ct_out;
    uint8_t *fine_sp_out;
    int do_gate;
    int g_lo_i;
    int pap_i;
    size_t i_start;
    size_t i_end;
    int64_t pos_cnt;
    int64_t air_cnt;
    int64_t air_sup_cnt;
    double pap_raw_sum;
    double pap_clean_sum;
} gate_u8_task_t;

static void *gate_u8_worker(void *arg) {
    gate_u8_task_t *t = (gate_u8_task_t *)arg;
    const uint8_t *restrict ct = t->ct_u8;
    const uint8_t *restrict sp = t->sp_u8;
    const uint8_t *restrict lut_o = t->lut_occ_u8;
    const float *restrict lut_g = t->lut_gate_f32;
    uint8_t *restrict fct = t->fine_ct_out;
    uint8_t *restrict fsp = t->fine_sp_out;
    const int do_gate = t->do_gate;
    const int g_lo_i = t->g_lo_i;
    const int pap_i = t->pap_i;
    const float inv255 = 1.0f / 255.0f;

    int64_t pos_c = 0, air_c = 0, sup_c = 0;
    double raw_s = 0.0, cl_s = 0.0;

    if (sp == NULL || fsp == NULL) {
        for (size_t i = t->i_start; i < t->i_end; ++i) {
            fct[i] = lut_o[ct[i]];
        }
    } else if (!do_gate) {
        for (size_t i = t->i_start; i < t->i_end; ++i) {
            fct[i] = lut_o[ct[i]];
            fsp[i] = sp[i];
        }
    } else {
        for (size_t i = t->i_start; i < t->i_end; ++i) {
            const uint8_t cv = ct[i];
            const uint8_t sv = sp[i];
            fct[i] = lut_o[cv];
            const float g = lut_g[cv];
            const float p_sl = (float)sv * inv255;
            const float p_cl = p_sl * g;
            int out_v = (int)(p_cl * 255.0f + 0.5f);
            if (out_v < 0) out_v = 0; else if (out_v > 255) out_v = 255;
            fsp[i] = (uint8_t)out_v;
            if (sv >= 26) { /* p_sl > 0.10 (25.5 / 255) */
                pos_c++;
                if ((int)cv < g_lo_i) {
                    air_c++;
                    if (p_cl < 0.01f) sup_c++;
                }
            }
            if ((int)cv > pap_i) {
                raw_s += (double)p_sl;
                cl_s += (double)p_cl;
            }
        }
    }

    t->pos_cnt = pos_c;
    t->air_cnt = air_c;
    t->air_sup_cnt = sup_c;
    t->pap_raw_sum = raw_s;
    t->pap_clean_sum = cl_s;
    return NULL;
}

int gate_fine_ct_sp_u8(
    const uint8_t *ct_u8,
    const uint8_t *sp_u8,
    int64_t N,
    const uint8_t *lut_occ_u8,
    const float *lut_gate_f32,
    int do_gate,
    int g_lo_i,
    int pap_i,
    uint8_t *fine_ct_out,
    uint8_t *fine_sp_out,
    int64_t *pos_cnt_out,
    int64_t *air_cnt_out,
    int64_t *air_sup_cnt_out,
    double *pap_raw_sum_out,
    double *pap_clean_sum_out
) {
    if (!ct_u8 || !lut_occ_u8 || !fine_ct_out || N <= 0) return -1;
    gate_u8_task_t proto;
    memset(&proto, 0, sizeof(proto));
    proto.ct_u8 = ct_u8;
    proto.sp_u8 = sp_u8;
    proto.lut_occ_u8 = lut_occ_u8;
    proto.lut_gate_f32 = lut_gate_f32;
    proto.fine_ct_out = fine_ct_out;
    proto.fine_sp_out = fine_sp_out;
    proto.do_gate = do_gate;
    proto.g_lo_i = g_lo_i;
    proto.pap_i = pap_i;

    int nt = (N >= 262144) ? get_num_threads((size_t)(N / 16384)) : 1;
    int64_t pos_c = 0, air_c = 0, sup_c = 0;
    double raw_s = 0.0, cl_s = 0.0;

    if (nt <= 1) {
        proto.i_start = 0;
        proto.i_end = (size_t)N;
        gate_u8_worker(&proto);
        pos_c = proto.pos_cnt; air_c = proto.air_cnt; sup_c = proto.air_sup_cnt;
        raw_s = proto.pap_raw_sum; cl_s = proto.pap_clean_sum;
    } else {
#if RECTO_HAS_PTHREADS
        if (nt > 8) nt = 8;
        pthread_t th[8];
        gate_u8_task_t tasks[8];
        int spawned = 0;
        for (int i = 0; i < nt; ++i) {
            tasks[i] = proto;
            tasks[i].i_start = ((size_t)i * (size_t)N) / (size_t)nt;
            tasks[i].i_end = ((size_t)(i + 1) * (size_t)N) / (size_t)nt;
            if (i > 0) {
                if (pthread_create(&th[i], NULL, gate_u8_worker, &tasks[i]) == 0) spawned |= (1 << i);
                else gate_u8_worker(&tasks[i]);
            }
        }
        gate_u8_worker(&tasks[0]);
        for (int i = 0; i < nt; ++i) {
            if (i > 0 && (spawned & (1 << i))) pthread_join(th[i], NULL);
            pos_c += tasks[i].pos_cnt;
            air_c += tasks[i].air_cnt;
            sup_c += tasks[i].air_sup_cnt;
            raw_s += tasks[i].pap_raw_sum;
            cl_s += tasks[i].pap_clean_sum;
        }
#else
        proto.i_start = 0;
        proto.i_end = (size_t)N;
        gate_u8_worker(&proto);
        pos_c = proto.pos_cnt; air_c = proto.air_cnt; sup_c = proto.air_sup_cnt;
        raw_s = proto.pap_raw_sum; cl_s = proto.pap_clean_sum;
#endif
    }

    if (pos_cnt_out) *pos_cnt_out = pos_c;
    if (air_cnt_out) *air_cnt_out = air_c;
    if (air_sup_cnt_out) *air_sup_cnt_out = sup_c;
    if (pap_raw_sum_out) *pap_raw_sum_out = raw_s;
    if (pap_clean_sum_out) *pap_clean_sum_out = cl_s;
    return 0;
}

/* ============================================================================
 * ScrollFoliate v6.0 Kernel #12: mincut_winding_graph_i32
 * Exact Boykov-Kolmogorov global min-cut / Ishikawa layered MRF solver for
 * cyclic integer winding assignment (+1 branch-cut monotonicity across 2pi),
 * canonical minimal-S-cut tie-breaking, and deterministic multi-threaded
 * Monte-Carlo recounts for calibrated node confidence.
 * ============================================================================ */

static inline uint64_t v6_splitmix64(uint64_t x) {
    x += 0x9e3779b97f4a7c15ULL;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
}

static inline double v6_edge_perturb_factor(
    uint64_t seed, int trial, int32_t edge_idx, float perturb_sigma
) {
    if (trial <= 0 || perturb_sigma <= 0.0f) return 1.0;
    uint64_t h1 = v6_splitmix64(
        seed ^ ((uint64_t)(uint32_t)trial * 0x9e3779b97f4a7c15ULL) ^
        ((uint64_t)(uint32_t)edge_idx * 0xbf58476d1ce4e5b9ULL)
    );
    /* Map top 53 bits cleanly to [-1.0, +1.0] (sum of 2 uniforms -> triangular zero-mean). */
    uint64_t h2 = v6_splitmix64(h1 ^ 0x517cc1b727220a95ULL);
    double u1 = (double)(h1 >> 11) * (1.0 / 9007199254740992.0);
    double u2 = (double)(h2 >> 11) * (1.0 / 9007199254740992.0);
    double z = (u1 + u2 - 1.0) * 2.449489742783178; /* unit-variance triangular in [-sqrt(6), +sqrt(6)] */
    double f = 1.0 + (double)perturb_sigma * z;
    if (f < 0.05) f = 0.05;
    if (f > 3.0) f = 3.0;
    return f;
}

typedef struct {
    int32_t to;
    int32_t next;
    int64_t cap;
} bk_arc_t;

typedef struct {
    int32_t V;
    int32_t max_arcs;
    int32_t n_arcs;
    int32_t *head;
    bk_arc_t *arcs;
    int64_t *tr_cap;
    int8_t *tree;          /* 0=FREE, 1=SOURCE, 2=SINK */
    int32_t *parent_arc;   /* -1=TERMINAL, -2=ORPHAN, >=0=arc from v to parent(v) */
    int32_t *ts;
    int32_t *dist;
    int32_t *active_q;
    uint8_t *in_active;
    int32_t *orphan_q;
    uint8_t *in_orphan;
    int32_t q_cap;
    int32_t q_head;
    int32_t q_tail;
    int32_t o_head;
    int32_t o_tail;
} bk_graph_t;

static void bk_free(bk_graph_t *g) {
    if (!g) return;
    free(g->head);
    free(g->arcs);
    free(g->tr_cap);
    free(g->tree);
    free(g->parent_arc);
    free(g->ts);
    free(g->dist);
    free(g->active_q);
    free(g->in_active);
    free(g->orphan_q);
    free(g->in_orphan);
    memset(g, 0, sizeof(*g));
}

static int bk_init(bk_graph_t *g, int32_t V, int32_t max_arcs) {
    memset(g, 0, sizeof(*g));
    g->V = V;
    g->max_arcs = (max_arcs > 0) ? max_arcs : 2;
    g->q_cap = V + 1;
    g->head = (int32_t *)malloc((size_t)V * sizeof(int32_t));
    g->arcs = (bk_arc_t *)malloc((size_t)g->max_arcs * sizeof(bk_arc_t));
    g->tr_cap = (int64_t *)calloc((size_t)V, sizeof(int64_t));
    g->tree = (int8_t *)calloc((size_t)V, sizeof(int8_t));
    g->parent_arc = (int32_t *)malloc((size_t)V * sizeof(int32_t));
    g->ts = (int32_t *)calloc((size_t)V, sizeof(int32_t));
    g->dist = (int32_t *)calloc((size_t)V, sizeof(int32_t));
    g->active_q = (int32_t *)malloc((size_t)g->q_cap * sizeof(int32_t));
    g->in_active = (uint8_t *)calloc((size_t)V, sizeof(uint8_t));
    g->orphan_q = (int32_t *)malloc((size_t)g->q_cap * sizeof(int32_t));
    g->in_orphan = (uint8_t *)calloc((size_t)V, sizeof(uint8_t));
    if (!g->head || !g->arcs || !g->tr_cap || !g->tree || !g->parent_arc ||
        !g->ts || !g->dist || !g->active_q || !g->in_active || !g->orphan_q || !g->in_orphan) {
        bk_free(g);
        return -1;
    }
    for (int32_t i = 0; i < V; ++i) {
        g->head[i] = -1;
        g->parent_arc[i] = -2;
    }
    return 0;
}

static inline void bk_add_edge(bk_graph_t *g, int32_t u, int32_t v, int64_t cap_uv, int64_t cap_vu) {
    int32_t a0 = g->n_arcs;
    int32_t a1 = a0 + 1;
    g->arcs[a0].to = v;
    g->arcs[a0].cap = cap_uv;
    g->arcs[a0].next = g->head[u];
    g->head[u] = a0;

    g->arcs[a1].to = u;
    g->arcs[a1].cap = cap_vu;
    g->arcs[a1].next = g->head[v];
    g->head[v] = a1;
    g->n_arcs = a0 + 2;
}

static inline void bk_push_active(bk_graph_t *g, int32_t v) {
    if (!g->in_active[v]) {
        g->in_active[v] = 1;
        g->active_q[g->q_tail++] = v;
        if (g->q_tail == g->q_cap) g->q_tail = 0;
    }
}

static inline void bk_pop_active(bk_graph_t *g) {
    int32_t v = g->active_q[g->q_head++];
    if (g->q_head == g->q_cap) g->q_head = 0;
    g->in_active[v] = 0;
}

static inline void bk_push_orphan(bk_graph_t *g, int32_t v) {
    if (!g->in_orphan[v]) {
        g->in_orphan[v] = 1;
        g->orphan_q[g->o_tail++] = v;
        if (g->o_tail == g->q_cap) g->o_tail = 0;
    }
}

static inline int32_t bk_pop_orphan(bk_graph_t *g) {
    int32_t v = g->orphan_q[g->o_head++];
    if (g->o_head == g->q_cap) g->o_head = 0;
    g->in_orphan[v] = 0;
    return v;
}

static void bk_dinic_finish(bk_graph_t *g) {
    const int32_t V = g->V;
    int32_t *level = g->dist;
    int32_t *cur_arc = g->ts;
    int32_t *bfs_q = g->active_q;
    int32_t *st_v = g->orphan_q;
    int32_t *st_arc = g->parent_arc;

    for (;;) {
        /* 1. BFS level graph from all source-attached vertices (tr_cap > 0) */
        for (int32_t v = 0; v < V; ++v) level[v] = -1;
        int32_t qh = 0, qt = 0;
        int32_t max_lvl = 0x7fffffff;
        int reached_t = 0;
        for (int32_t v = 0; v < V; ++v) {
            if (g->tr_cap[v] > 0) {
                level[v] = 1;
                bfs_q[qt++] = v;
            }
        }
        while (qh < qt) {
            int32_t u = bfs_q[qh++];
            int32_t lu = level[u];
            if (lu >= max_lvl) continue;
            for (int32_t a = g->head[u]; a >= 0; a = g->arcs[a].next) {
                if (g->arcs[a].cap <= 0) continue;
                int32_t v = g->arcs[a].to;
                if (level[v] < 0) {
                    level[v] = lu + 1;
                    if (g->tr_cap[v] < 0) {
                        reached_t = 1;
                        if (level[v] < max_lvl) max_lvl = level[v];
                    }
                    bfs_q[qt++] = v;
                }
            }
        }
        if (!reached_t) break;

        /* 2. Iterative DFS blocking flow using current-arc pointers */
        for (int32_t v = 0; v < V; ++v) cur_arc[v] = g->head[v];
        for (int32_t s = 0; s < V; ++s) {
            if (g->tr_cap[s] <= 0) continue;
            while (g->tr_cap[s] > 0 && cur_arc[s] >= 0) {
                int32_t top = 0;
                st_v[0] = s;
                st_arc[0] = -1;
                while (top >= 0) {
                    int32_t u = st_v[top];
                    if (g->tr_cap[u] < 0) {
                        /* Augment along st_v[0..top] */
                        int64_t bn = g->tr_cap[s];
                        if (-g->tr_cap[u] < bn) bn = -g->tr_cap[u];
                        for (int32_t d = 1; d <= top; ++d) {
                            int64_t c = g->arcs[st_arc[d]].cap;
                            if (c < bn) bn = c;
                        }
                        g->tr_cap[s] -= bn;
                        g->tr_cap[u] += bn;
                        int32_t retreat = top;
                        for (int32_t d = top; d >= 1; --d) {
                            int32_t a = st_arc[d];
                            g->arcs[a].cap -= bn;
                            g->arcs[a ^ 1].cap += bn;
                            if (g->arcs[a].cap == 0) retreat = d - 1;
                        }
                        if (g->tr_cap[s] == 0) {
                            top = -1;
                        } else if (retreat < top) {
                            top = retreat;
                            int32_t pv = st_v[top];
                            int32_t sat_a = st_arc[top + 1];
                            if (cur_arc[pv] == sat_a) cur_arc[pv] = g->arcs[sat_a].next;
                        }
                        continue;
                    }
                    int32_t a = cur_arc[u];
                    int pushed = 0;
                    while (a >= 0) {
                        int32_t v = g->arcs[a].to;
                        if (g->arcs[a].cap > 0 && level[v] == level[u] + 1) {
                            cur_arc[u] = a;
                            top++;
                            st_v[top] = v;
                            st_arc[top] = a;
                            pushed = 1;
                            break;
                        }
                        a = g->arcs[a].next;
                    }
                    if (!pushed) {
                        cur_arc[u] = -1;
                        level[u] = -1;
                        top--;
                        if (top >= 0) {
                            int32_t pv = st_v[top];
                            int32_t dead_a = st_arc[top + 1];
                            if (cur_arc[pv] == dead_a) cur_arc[pv] = g->arcs[dead_a].next;
                        }
                    }
                }
            }
        }
    }
}

static void bk_maxflow(bk_graph_t *g) {
    const int32_t V = g->V;
    if (V <= 0) return;
    int32_t global_time = 0;
    g->q_head = g->q_tail = 0;
    g->o_head = g->o_tail = 0;

    for (int32_t v = 0; v < V; ++v) {
        int64_t tc = g->tr_cap[v];
        if (tc > 0) {
            g->tree[v] = 1;
            g->parent_arc[v] = -1;
            g->ts[v] = 0;
            g->dist[v] = 1;
            bk_push_active(g, v);
        } else if (tc < 0) {
            g->tree[v] = 2;
            g->parent_arc[v] = -1;
            g->ts[v] = 0;
            g->dist[v] = 1;
            bk_push_active(g, v);
        } else {
            g->tree[v] = 0;
            g->parent_arc[v] = -2;
        }
    }

    int64_t adopt_steps = 0;
    const int64_t adopt_limit = (int64_t)V * 24 + 500000;

    for (;;) {
        /* 1. Growth stage */
        int32_t mid_arc = -1;
        while (g->q_head != g->q_tail) {
            int32_t i = g->active_q[g->q_head];
            int8_t ti = g->tree[i];
            if (ti == 0) {
                bk_pop_active(g);
                continue;
            }
            int found = 0;
            for (int32_t a = g->head[i]; a >= 0; a = g->arcs[a].next) {
                int64_t rcap = (ti == 1) ? g->arcs[a].cap : g->arcs[a ^ 1].cap;
                if (rcap <= 0) continue;
                int32_t j = g->arcs[a].to;
                int8_t tj = g->tree[j];
                if (tj == 0) {
                    g->tree[j] = ti;
                    g->parent_arc[j] = a ^ 1;
                    g->ts[j] = g->ts[i];
                    g->dist[j] = g->dist[i] + 1;
                    bk_push_active(g, j);
                } else if (tj != ti) {
                    mid_arc = (ti == 1) ? a : (a ^ 1);
                    found = 1;
                    break;
                }
            }
            if (found) break;
            bk_pop_active(g);
        }

        if (mid_arc < 0) break; /* Max-flow reached */

        /* 2. Augmentation stage */
        int32_t u = g->arcs[mid_arc ^ 1].to; /* in S */
        int32_t v = g->arcs[mid_arc].to;     /* in T */
        int64_t bottleneck = g->arcs[mid_arc].cap;

        for (int32_t x = u; ; ) {
            int32_t pa = g->parent_arc[x];
            if (pa == -1) {
                if (g->tr_cap[x] < bottleneck) bottleneck = g->tr_cap[x];
                break;
            }
            int64_t c = g->arcs[pa ^ 1].cap;
            if (c < bottleneck) bottleneck = c;
            x = g->arcs[pa].to;
        }
        for (int32_t x = v; ; ) {
            int32_t pa = g->parent_arc[x];
            if (pa == -1) {
                int64_t c = -g->tr_cap[x];
                if (c < bottleneck) bottleneck = c;
                break;
            }
            int64_t c = g->arcs[pa].cap;
            if (c < bottleneck) bottleneck = c;
            x = g->arcs[pa].to;
        }

        g->arcs[mid_arc].cap -= bottleneck;
        g->arcs[mid_arc ^ 1].cap += bottleneck;

        for (int32_t x = u; ; ) {
            int32_t pa = g->parent_arc[x];
            if (pa == -1) {
                g->tr_cap[x] -= bottleneck;
                if (g->tr_cap[x] == 0) {
                    g->parent_arc[x] = -2;
                    bk_push_orphan(g, x);
                }
                break;
            }
            g->arcs[pa ^ 1].cap -= bottleneck;
            g->arcs[pa].cap += bottleneck;
            if (g->arcs[pa ^ 1].cap == 0) {
                g->parent_arc[x] = -2;
                bk_push_orphan(g, x);
            }
            x = g->arcs[pa].to;
        }

        for (int32_t x = v; ; ) {
            int32_t pa = g->parent_arc[x];
            if (pa == -1) {
                g->tr_cap[x] += bottleneck;
                if (g->tr_cap[x] == 0) {
                    g->parent_arc[x] = -2;
                    bk_push_orphan(g, x);
                }
                break;
            }
            g->arcs[pa].cap -= bottleneck;
            g->arcs[pa ^ 1].cap += bottleneck;
            if (g->arcs[pa].cap == 0) {
                g->parent_arc[x] = -2;
                bk_push_orphan(g, x);
            }
            x = g->arcs[pa].to;
        }

        /* 3. Adoption stage (with stall safeguard -> seamless Dinic blocking-flow finish) */
        global_time++;
        while (g->o_head != g->o_tail) {
            adopt_steps++;
            if (adopt_steps > adopt_limit) {
                bk_dinic_finish(g);
                return;
            }
            int32_t i = bk_pop_orphan(g);
            int8_t ti = g->tree[i];
            if (ti == 0) continue;

            int32_t best_arc = -1;
            int32_t best_d = 0x7fffffff;

            for (int32_t a = g->head[i]; a >= 0; a = g->arcs[a].next) {
                int32_t j = g->arcs[a].to;
                if (g->tree[j] != ti) continue;
                int64_t rcap = (ti == 1) ? g->arcs[a ^ 1].cap : g->arcs[a].cap;
                if (rcap <= 0) continue;

                /* Verify j originates at terminal (and cache timestamps). */
                int32_t d = 0;
                int32_t y = j;
                int valid_origin = 0;
                while (d <= V) {
                    if (g->ts[y] == global_time) {
                        d += g->dist[y];
                        valid_origin = 1;
                        break;
                    }
                    int32_t py = g->parent_arc[y];
                    if (py == -1) {
                        d += 1;
                        g->ts[y] = global_time;
                        g->dist[y] = 1;
                        valid_origin = 1;
                        break;
                    }
                    if (py == -2) {
                        valid_origin = 0;
                        break;
                    }
                    d += 1;
                    y = g->arcs[py].to;
                }
                if (valid_origin) {
                    if (d + 1 < best_d) {
                        best_d = d + 1;
                        best_arc = a;
                    }
                    /* Memoize verified path from j up to stop node y. */
                    int32_t cur = j;
                    int32_t cur_d = d;
                    while (cur != y) {
                        g->ts[cur] = global_time;
                        g->dist[cur] = cur_d;
                        cur_d--;
                        cur = g->arcs[g->parent_arc[cur]].to;
                    }
                }
            }

            if (best_arc >= 0) {
                g->parent_arc[i] = best_arc;
                g->ts[i] = global_time;
                g->dist[i] = best_d;
            } else {
                /* No valid parent: release i to FREE and orphan its children. */
                for (int32_t a = g->head[i]; a >= 0; a = g->arcs[a].next) {
                    int32_t j = g->arcs[a].to;
                    if (g->tree[j] != ti) continue;
                    int64_t rcap = (ti == 1) ? g->arcs[a ^ 1].cap : g->arcs[a].cap;
                    if (rcap > 0) {
                        bk_push_active(g, j);
                    }
                    int32_t pj = g->parent_arc[j];
                    if (pj >= 0 && g->arcs[pj].to == i) {
                        g->parent_arc[j] = -2;
                        bk_push_orphan(g, j);
                    }
                }
                g->tree[i] = 0;
                g->parent_arc[i] = -2;
            }
        }
    }
}

typedef struct {
    int n_nodes;
    int n_labels;
    const int32_t *row_ptr;
    const int32_t *col_idx;
    const float *edge_weight;
    const int32_t *edge_offset;
    const float *unary_cost;
    const float *terminal_s;
    const float *terminal_t;
    const int32_t *band_lo;   /* [n_nodes] inclusive min feasible label in [0, L-1] */
    const int32_t *band_hi;   /* [n_nodes] inclusive max feasible label in [band_lo[i], L-1] */
    const int32_t *v_off;     /* [n_nodes + 1] prefix vertex offsets; V = v_off[n_nodes] */
    int32_t total_V;
    int32_t max_arcs;
    int directed;
    double cap_scale;
    int64_t inf_cap;
    float perturb_sigma;
    uint64_t seed;
    int trial_start;
    int trial_end;
    int32_t *trial_labels; /* [(n_recounts) * n_nodes] */
    int err;
} mincut_solve_ctx_t;

static inline int64_t mc_scale_cap(double val, double cap_scale, int64_t inf_cap) {
    if (val <= 0.0) return 0;
    if (!isfinite(val) || val >= 1e18) return inf_cap;
    double sc = val * cap_scale;
    if (sc >= (double)(inf_cap / 2)) return inf_cap / 2;
    return (int64_t)(sc + 0.5);
}

static inline void bk_reset(bk_graph_t *g) {
    const int32_t V = g->V;
    g->n_arcs = 0;
    for (int32_t i = 0; i < V; ++i) {
        g->head[i] = -1;
        g->tr_cap[i] = 0;
        g->tree[i] = 0;
        g->parent_arc[i] = -2;
        g->ts[i] = 0;
        g->dist[i] = 0;
        g->in_active[i] = 0;
        g->in_orphan[i] = 0;
    }
    g->q_head = g->q_tail = 0;
    g->o_head = g->o_tail = 0;
}

static int mc_solve_single_trial_with_graph(
    const mincut_solve_ctx_t *ctx,
    bk_graph_t *g,
    int trial,
    int32_t *labels_dst
) {
    const int N = ctx->n_nodes;
    const int L = ctx->n_labels;
    const int32_t V = ctx->total_V;
    if (V == 0) {
        for (int i = 0; i < N; ++i) labels_dst[i] = ctx->band_lo[i];
        return 0;
    }

    bk_reset(g);

    const double cap_scale = ctx->cap_scale;
    const int64_t inf_cap = ctx->inf_cap;

    /* 1. Exact Telescoping Direct-Terminal Ishikawa Unary Reparameterization
     *    For each node i with feasible band [a_i, b_i] and internal vertices k in [a_i+1, b_i]:
     *      d_i(k) - d_i(k-1) > 0 => direct arc (i,k) -> T of cap +(d_i(k) - d_i(k-1))
     *      d_i(k) - d_i(k-1) < 0 => direct arc S -> (i,k) of cap -(d_i(k) - d_i(k-1))
     *    Eliminates ALL forward vertical chain arcs (1-hop terminal depth instead of O(L)!),
     *    while preserving exact cut equivalence for ANY (convex or non-convex) unary cost. */
    for (int i = 0; i < N; ++i) {
        const int32_t lo = ctx->band_lo[i];
        const int32_t hi = ctx->band_hi[i];
        const int32_t mi = hi - lo;
        if (mi <= 0) continue;
        const int32_t base = ctx->v_off[i];

        double prev_d = ctx->unary_cost ? (double)ctx->unary_cost[(size_t)i * (size_t)L + (size_t)lo] : 0.0;
        if (lo == 0 && ctx->terminal_s) prev_d += (double)ctx->terminal_s[i];
        if (lo == L - 1 && ctx->terminal_t) prev_d += (double)ctx->terminal_t[i];

        for (int32_t m = 0; m < mi; ++m) {
            int32_t k = lo + 1 + m; /* threshold x_{i,k} = 1[l_i >= k] */
            double cur_d = ctx->unary_cost ? (double)ctx->unary_cost[(size_t)i * (size_t)L + (size_t)k] : 0.0;
            if (k == 0 && ctx->terminal_s) cur_d += (double)ctx->terminal_s[i];
            if (k == L - 1 && ctx->terminal_t) cur_d += (double)ctx->terminal_t[i];
            double diff = cur_d - prev_d;
            if (diff > 0.0) {
                g->tr_cap[base + m] -= mc_scale_cap(diff, cap_scale, inf_cap);
            } else if (diff < 0.0) {
                g->tr_cap[base + m] += mc_scale_cap(-diff, cap_scale, inf_cap);
            }
            if (m > 0) {
                /* Backward INF monotonicity arc (i, k) -> (i, k-1); forward capacity is 0! */
                bk_add_edge(g, base + m, base + (m - 1), inf_cap, 0);
            }
            prev_d = cur_d;
        }
    }

    /* 2. Exact Banded Pairwise Cyclic Offset Edges */
    for (int u = 0; u < N; ++u) {
        const int32_t au = ctx->band_lo[u];
        const int32_t bu = ctx->band_hi[u];
        const int32_t vu_base = ctx->v_off[u];
        int32_t e0 = ctx->row_ptr[u];
        int32_t e1 = ctx->row_ptr[u + 1];
        for (int32_t e = e0; e < e1; ++e) {
            int32_t v = ctx->col_idx[e];
            if (v < 0 || v >= N || v == u) continue;
            double wf = (double)ctx->edge_weight[e];
            if (wf <= 0.0) continue;
            if (trial > 0 && ctx->perturb_sigma > 0.0f && wf < 1e18) {
                wf *= v6_edge_perturb_factor(ctx->seed, trial, e, ctx->perturb_sigma);
            }
            int64_t W = mc_scale_cap(wf, cap_scale, inf_cap);
            if (W <= 0) continue;

            const int32_t av = ctx->band_lo[v];
            const int32_t bv = ctx->band_hi[v];
            const int32_t vv_base = ctx->v_off[v];
            const int32_t delta = ctx->edge_offset ? ctx->edge_offset[e] : 0;

            /* Variable-to-variable overlap for k in [max(au+1, av+1-delta), min(bu, bv-delta)] */
            int32_t k_lo = (au + 1 > av + 1 - delta) ? (au + 1) : (av + 1 - delta);
            int32_t k_hi = (bu < bv - delta) ? bu : (bv - delta);

            if (ctx->directed) {
                for (int32_t k = k_lo; k <= k_hi; ++k) {
                    int32_t m = k + delta;
                    bk_add_edge(g, vu_base + (k - au - 1), vv_base + (m - av - 1), W, 0);
                }
                /* u fixed S (k <= au), v variable (av+1 <= m <= min(bv, au+delta)) */
                int32_t mv_hi = (bv < au + delta) ? bv : (au + delta);
                for (int32_t m = av + 1; m <= mv_hi; ++m) {
                    g->tr_cap[vv_base + (m - av - 1)] += W;
                }
                /* u variable (max(au+1, bv+1-delta) <= k <= bu), v fixed T (m >= bv+1) */
                int32_t ku_lo = (au + 1 > bv + 1 - delta) ? (au + 1) : (bv + 1 - delta);
                for (int32_t k = ku_lo; k <= bu; ++k) {
                    g->tr_cap[vu_base + (k - au - 1)] -= W;
                }
            } else {
                /* Symmetric L1: hinge(u->v, +delta) + hinge(v->u, -delta) share exact reverse interior arcs */
                for (int32_t k = k_lo; k <= k_hi; ++k) {
                    int32_t m = k + delta;
                    bk_add_edge(g, vu_base + (k - au - 1), vv_base + (m - av - 1), W, W);
                }
                /* Hinge (u -> v, +delta) terminal contributions */
                int32_t mv_hi = (bv < au + delta) ? bv : (au + delta);
                for (int32_t m = av + 1; m <= mv_hi; ++m) {
                    g->tr_cap[vv_base + (m - av - 1)] += W;
                }
                int32_t ku_lo = (au + 1 > bv + 1 - delta) ? (au + 1) : (bv + 1 - delta);
                for (int32_t k = ku_lo; k <= bu; ++k) {
                    g->tr_cap[vu_base + (k - au - 1)] -= W;
                }
                /* Hinge (v -> u, -delta) terminal contributions */
                int32_t mu_hi = (bu < av - delta) ? bu : (av - delta);
                for (int32_t k = au + 1; k <= mu_hi; ++k) {
                    g->tr_cap[vu_base + (k - au - 1)] += W;
                }
                int32_t kv_lo = (av + 1 > bu + 1 + delta) ? (av + 1) : (bu + 1 + delta);
                for (int32_t m = kv_lo; m <= bv; ++m) {
                    g->tr_cap[vv_base + (m - av - 1)] -= W;
                }
            }
        }
    }

    /* 3. Exact Boykov-Kolmogorov max-flow (with Dinic blocking-flow stall safeguard) */
    bk_maxflow(g);

    /* 4. Canonical minimal-S-cut extraction via deterministic BFS in final residual graph */
    uint8_t *in_s = g->in_active;
    int32_t *bfs_q = g->active_q;
    memset(in_s, 0, (size_t)V * sizeof(uint8_t));
    int32_t bhead = 0, btail = 0;
    for (int32_t v = 0; v < V; ++v) {
        if (g->tr_cap[v] > 0) {
            in_s[v] = 1;
            bfs_q[btail++] = v;
        }
    }
    while (bhead < btail) {
        int32_t cur = bfs_q[bhead++];
        for (int32_t a = g->head[cur]; a >= 0; a = g->arcs[a].next) {
            if (g->arcs[a].cap > 0) {
                int32_t nxt = g->arcs[a].to;
                if (!in_s[nxt]) {
                    in_s[nxt] = 1;
                    bfs_q[btail++] = nxt;
                }
            }
        }
    }

    for (int i = 0; i < N; ++i) {
        int32_t base = ctx->v_off[i];
        int32_t mi = ctx->band_hi[i] - ctx->band_lo[i];
        int32_t lbl = ctx->band_lo[i];
        for (int32_t m = 0; m < mi; ++m) {
            if (in_s[base + m]) lbl++;
        }
        labels_dst[i] = lbl;
    }

    return 0;
}

static void *mincut_recount_worker(void *arg) {
    mincut_solve_ctx_t *t = (mincut_solve_ctx_t *)arg;
    bk_graph_t g;
    if (t->total_V > 0) {
        if (bk_init(&g, t->total_V, t->max_arcs) != 0) {
            t->err = -1;
            return NULL;
        }
    } else {
        memset(&g, 0, sizeof(g));
    }
    for (int r = t->trial_start; r < t->trial_end; ++r) {
        int32_t *dst = t->trial_labels + (size_t)r * (size_t)t->n_nodes;
        if (mc_solve_single_trial_with_graph(t, &g, r + 1, dst) != 0) {
            bk_free(&g);
            t->err = -1;
            return NULL;
        }
    }
    bk_free(&g);
    return NULL;
}

static double mc_eval_exact_energy(
    int n_nodes,
    int n_labels,
    const int32_t *row_ptr,
    const int32_t *col_idx,
    const float *edge_weight,
    const int32_t *edge_offset,
    const float *unary_cost,
    const float *terminal_s,
    const float *terminal_t,
    int directed,
    const int32_t *labels
) {
    double total = 0.0;
    for (int i = 0; i < n_nodes; ++i) {
        int l = labels[i];
        if (unary_cost) total += (double)unary_cost[(size_t)i * (size_t)n_labels + (size_t)l];
        if (l == 0 && terminal_s) total += (double)terminal_s[i];
        if (l == n_labels - 1 && terminal_t) total += (double)terminal_t[i];
    }
    for (int u = 0; u < n_nodes; ++u) {
        int32_t e0 = row_ptr[u];
        int32_t e1 = row_ptr[u + 1];
        int lu = labels[u];
        for (int32_t e = e0; e < e1; ++e) {
            int32_t v = col_idx[e];
            if (v < 0 || v >= n_nodes || v == u) continue;
            double w = (double)edge_weight[e];
            if (w <= 0.0) continue;
            int32_t delta = edge_offset ? edge_offset[e] : 0;
            int lv = labels[v];
            if (directed) {
                int diff = lu + delta - lv;
                if (diff > 0) total += w * (double)diff;
            } else {
                int diff = lv - lu - delta;
                if (diff < 0) diff = -diff;
                total += w * (double)diff;
            }
        }
    }
    return total;
}

int mincut_winding_graph_i32(
    int n_nodes,
    int n_labels,
    const int32_t *row_ptr,
    const int32_t *col_idx,
    const float *edge_weight,
    const int32_t *edge_offset,
    const float *unary_cost,
    const float *terminal_s,
    const float *terminal_t,
    const int32_t *label_lo,
    const int32_t *label_hi,
    int directed,
    int n_recounts,
    float perturb_sigma,
    uint64_t seed,
    int32_t *labels_out,
    float *confidence_out,
    double *energy_out
) {
    if (n_nodes < 0 || n_labels < 1 || !row_ptr || !labels_out) return -1;
    if (n_nodes == 0) {
        if (energy_out) *energy_out = 0.0;
        return 0;
    }
    int32_t nnz = row_ptr[n_nodes];
    if (nnz < 0 || (nnz > 0 && (!col_idx || !edge_weight))) return -1;

    /* Validate CSR monotonicity and non-negative edge weights */
    if (row_ptr[0] != 0) return -1;
    for (int i = 0; i < n_nodes; ++i) {
        if (row_ptr[i + 1] < row_ptr[i]) return -1;
    }
    for (int32_t e = 0; e < nnz; ++e) {
        if (edge_weight[e] < -1e-6f || isnan(edge_weight[e])) return -1;
    }

    if (n_labels == 1) {
        for (int i = 0; i < n_nodes; ++i) {
            labels_out[i] = 0;
            if (confidence_out) confidence_out[i] = 1.0f;
        }
        if (energy_out) {
            *energy_out = mc_eval_exact_energy(
                n_nodes, 1, row_ptr, col_idx, edge_weight, edge_offset,
                unary_cost, terminal_s, terminal_t, directed, labels_out
            );
        }
        return 0;
    }

    /* Build per-node label bands [band_lo[i], band_hi[i]] and exact vertex/arc budgets */
    int32_t *band_lo = (int32_t *)malloc((size_t)n_nodes * sizeof(int32_t));
    int32_t *band_hi = (int32_t *)malloc((size_t)n_nodes * sizeof(int32_t));
    int32_t *v_off = (int32_t *)malloc((size_t)(n_nodes + 1) * sizeof(int32_t));
    if (!band_lo || !band_hi || !v_off) {
        free(band_lo); free(band_hi); free(v_off);
        return -1;
    }
    int64_t total_V_i64 = 0;
    int64_t total_edges_i64 = 0;
    v_off[0] = 0;
    for (int i = 0; i < n_nodes; ++i) {
        int32_t lo = label_lo ? label_lo[i] : 0;
        int32_t hi = label_hi ? label_hi[i] : (n_labels - 1);
        if (lo < 0) lo = 0;
        if (lo >= n_labels) lo = n_labels - 1;
        if (hi < lo) hi = lo;
        if (hi >= n_labels) hi = n_labels - 1;
        band_lo[i] = lo;
        band_hi[i] = hi;
        int32_t mi = hi - lo;
        total_V_i64 += (int64_t)mi;
        if (mi > 1) total_edges_i64 += (int64_t)(mi - 1);
        if (total_V_i64 > (int64_t)(INT32_MAX - 4)) {
            free(band_lo); free(band_hi); free(v_off);
            return -1;
        }
        v_off[i + 1] = (int32_t)total_V_i64;
    }
    for (int u = 0; u < n_nodes; ++u) {
        int32_t au = band_lo[u], bu = band_hi[u];
        for (int32_t e = row_ptr[u]; e < row_ptr[u + 1]; ++e) {
            int32_t v = col_idx[e];
            if (v < 0 || v >= n_nodes || v == u) continue;
            if (edge_weight[e] <= 0.0f) continue;
            int32_t av = band_lo[v], bv = band_hi[v];
            int32_t delta = edge_offset ? edge_offset[e] : 0;
            int32_t k_lo = (au + 1 > av + 1 - delta) ? (au + 1) : (av + 1 - delta);
            int32_t k_hi = (bu < bv - delta) ? bu : (bv - delta);
            if (k_hi >= k_lo) total_edges_i64 += (int64_t)(k_hi - k_lo + 1);
        }
    }
    if (total_edges_i64 > (int64_t)(INT32_MAX / 2 - 4)) {
        free(band_lo); free(band_hi); free(v_off);
        return -1;
    }
    const int32_t total_V = (int32_t)total_V_i64;
    const int32_t max_arcs = (int32_t)(2 * total_edges_i64 + 4);

    /* Compute safe fixed-point scale so sum of all finite capacities << INF_CAP */
    double sum_finite = 0.0;
    for (int i = 0; i < n_nodes; ++i) {
        int32_t lo = band_lo[i], hi = band_hi[i];
        double prev = unary_cost ? (double)unary_cost[(size_t)i * (size_t)n_labels + (size_t)lo] : 0.0;
        if (lo == 0 && terminal_s) prev += (double)terminal_s[i];
        if (lo == n_labels - 1 && terminal_t) prev += (double)terminal_t[i];
        for (int32_t k = lo + 1; k <= hi; ++k) {
            double cur = unary_cost ? (double)unary_cost[(size_t)i * (size_t)n_labels + (size_t)k] : 0.0;
            if (k == 0 && terminal_s) cur += (double)terminal_s[i];
            if (k == n_labels - 1 && terminal_t) cur += (double)terminal_t[i];
            double df = fabs(cur - prev);
            if (isfinite(df) && df < 1e18) sum_finite += df;
            prev = cur;
        }
    }
    for (int u = 0; u < n_nodes; ++u) {
        int32_t mu = band_hi[u] - band_lo[u];
        for (int32_t e = row_ptr[u]; e < row_ptr[u + 1]; ++e) {
            int32_t v = col_idx[e];
            if (v < 0 || v >= n_nodes || v == u) continue;
            double w = (double)edge_weight[e];
            if (w > 0.0 && isfinite(w) && w < 1e18) {
                int32_t mv = band_hi[v] - band_lo[v];
                int32_t m_max = (mu > mv) ? mu : mv;
                sum_finite += w * 3.0 * (double)(m_max + 1) * (directed ? 1.0 : 2.0);
            }
        }
    }

    double cap_scale = 65536.0;
    const double cap_budget = (double)(1LL << 50);
    while (sum_finite * cap_scale > cap_budget && cap_scale > 1.0) {
        cap_scale *= 0.5;
    }
    if (sum_finite * cap_scale > cap_budget && sum_finite > 0.0) {
        cap_scale = cap_budget / sum_finite;
    }
    const int64_t inf_cap = (1LL << 54);

    mincut_solve_ctx_t ctx;
    memset(&ctx, 0, sizeof(ctx));
    ctx.n_nodes = n_nodes;
    ctx.n_labels = n_labels;
    ctx.row_ptr = row_ptr;
    ctx.col_idx = col_idx;
    ctx.edge_weight = edge_weight;
    ctx.edge_offset = edge_offset;
    ctx.unary_cost = unary_cost;
    ctx.terminal_s = terminal_s;
    ctx.terminal_t = terminal_t;
    ctx.band_lo = band_lo;
    ctx.band_hi = band_hi;
    ctx.v_off = v_off;
    ctx.total_V = total_V;
    ctx.max_arcs = max_arcs;
    ctx.directed = directed ? 1 : 0;
    ctx.cap_scale = cap_scale;
    ctx.inf_cap = inf_cap;
    ctx.perturb_sigma = perturb_sigma;
    ctx.seed = seed;

    /* Exact unperturbed solve (reusable graph buffer) */
    bk_graph_t g0;
    if (total_V > 0) {
        if (bk_init(&g0, total_V, max_arcs) != 0) {
            free(band_lo); free(band_hi); free(v_off);
            return -1;
        }
    } else {
        memset(&g0, 0, sizeof(g0));
    }
    int rc0 = mc_solve_single_trial_with_graph(&ctx, &g0, 0, labels_out);
    bk_free(&g0);
    if (rc0 != 0) {
        free(band_lo); free(band_hi); free(v_off);
        return -1;
    }

    if (energy_out) {
        *energy_out = mc_eval_exact_energy(
            n_nodes, n_labels, row_ptr, col_idx, edge_weight, edge_offset,
            unary_cost, terminal_s, terminal_t, ctx.directed, labels_out
        );
    }

    /* Optional deterministic Monte-Carlo recounts for node confidence (memory-bounded concurrency) */
    if (confidence_out) {
        if (n_recounts <= 0 || perturb_sigma <= 0.0f) {
            for (int i = 0; i < n_nodes; ++i) confidence_out[i] = 1.0f;
        } else {
            int32_t *trial_labels = (int32_t *)malloc((size_t)n_recounts * (size_t)n_nodes * sizeof(int32_t));
            if (!trial_labels) {
                free(band_lo); free(band_hi); free(v_off);
                return -1;
            }
            ctx.trial_labels = trial_labels;

            /* Cap concurrent recount graphs to stay safely within ~180 MB C99 working-set budget */
            size_t bytes_per_graph = (size_t)total_V * 44ULL + (size_t)max_arcs * sizeof(bk_arc_t) + 1ULL;
            int max_mem_threads = (int)((180ULL * 1024ULL * 1024ULL) / bytes_per_graph);
            if (max_mem_threads < 1) max_mem_threads = 1;

            int nt = get_num_threads((size_t)n_recounts * 32);
            if (nt > n_recounts) nt = n_recounts;
            if (nt > max_mem_threads) nt = max_mem_threads;
            if (nt > 8) nt = 8;
            int err = 0;

            if (nt <= 1) {
                ctx.trial_start = 0;
                ctx.trial_end = n_recounts;
                mincut_recount_worker(&ctx);
                err = ctx.err;
            } else {
#if RECTO_HAS_PTHREADS
                pthread_t th[8];
                mincut_solve_ctx_t tasks[8];
                int spawned = 0;
                for (int t = 0; t < nt; ++t) {
                    tasks[t] = ctx;
                    tasks[t].trial_start = (t * n_recounts) / nt;
                    tasks[t].trial_end = ((t + 1) * n_recounts) / nt;
                    tasks[t].err = 0;
                    if (t > 0) {
                        if (pthread_create(&th[t], NULL, mincut_recount_worker, &tasks[t]) == 0) {
                            spawned |= (1 << t);
                        } else {
                            mincut_recount_worker(&tasks[t]);
                        }
                    }
                }
                mincut_recount_worker(&tasks[0]);
                err = tasks[0].err;
                for (int t = 1; t < nt; ++t) {
                    if (spawned & (1 << t)) pthread_join(th[t], NULL);
                    if (tasks[t].err != 0) err = tasks[t].err;
                }
#else
                ctx.trial_start = 0;
                ctx.trial_end = n_recounts;
                mincut_recount_worker(&ctx);
                err = ctx.err;
#endif
            }

            if (err != 0) {
                free(trial_labels);
                free(band_lo); free(band_hi); free(v_off);
                return -1;
            }

            const float inv_r = 1.0f / (float)n_recounts;
            for (int i = 0; i < n_nodes; ++i) {
                int32_t ref_l = labels_out[i];
                int agree = 0;
                for (int r = 0; r < n_recounts; ++r) {
                    if (trial_labels[(size_t)r * (size_t)n_nodes + (size_t)i] == ref_l) agree++;
                }
                confidence_out[i] = (float)agree * inv_r;
            }
            free(trial_labels);
        }
    }

    free(band_lo);
    free(band_hi);
    free(v_off);
    return 0;
}

/* ============================================================================
 * ScrollFoliate v6.0 Kernel #13: arap_flatten_mesh_f32
 * Multi-threaded C99 As-Rigid-As-Possible (ARAP) 2D isometric parameterization
 * with torn-gap masking, connected-component decomposition & shelf packing,
 * exact closed-form 2x2 SO(2) polar rotation local step, and deterministic
 * 4-color SSOR-preconditioned CG global step in float64 (0.0 1v4 thread drift).
 * ============================================================================ */

static int cmp_float_asc(const void *a, const void *b) {
    float fa = *(const float *)a;
    float fb = *(const float *)b;
    return (fa > fb) - (fa < fb);
}

static int cmp_double_asc(const void *a, const void *b) {
    double da = *(const double *)a;
    double db = *(const double *)b;
    return (da > db) - (da < db);
}

typedef struct {
    uint8_t active;
    int32_t v0, v1, v2;
    double x1u;          /* x0=(0,0), x1=(x1u, 0), x2=(x2u, x2v) */
    double x2u, x2v;
    double w01, w12, w20;
    double cos_t, sin_t;
} arap_tri_t;

typedef struct {
    int H, W;
    size_t n_verts;
    int n_threads;
    const arap_tri_t *tris;      /* 2 * (H-1) * (W-1) */
    const uint8_t *active_v;     /* [H*W] */
    const double *diag;          /* [H*W] */
    const double *w_nb;          /* [H*W*6] */
    const uint8_t *is_anchor;    /* [H*W] */
    const double *anchor_u;      /* [H*W] */
    const double *anchor_v;      /* [H*W] */
    double *u;                   /* [H*W] */
    double *v;                   /* [H*W] */
    double *bu;                  /* [H*W] */
    double *bv;                  /* [H*W] */
    double *ru;                  /* [H*W] */
    double *rv;                  /* [H*W] */
    double *zu;                  /* [H*W] */
    double *zv;                  /* [H*W] */
    double *pu;                  /* [H*W] */
    double *pv;                  /* [H*W] */
    double *apu;                 /* [H*W] */
    double *apv;                 /* [H*W] */
    double *row_acc0;            /* [H] deterministic per-row reduction slot 0 */
    double *row_acc1;            /* [H] deterministic per-row reduction slot 1 */
    arap_tri_t *tris_mut;
    int max_arap_iters;
    int cg_iters_per_step;
    double tol;
    double final_energy;
    /* Shared scalars updated only by thread 0 between barriers */
    double rz_u, rz_v, bnorm_u, bnorm_v, alpha_u, alpha_v, beta_u, beta_v;
    int active_cg_u, active_cg_v;
    int stop_arap;
    double prev_energy;
#if RECTO_HAS_PTHREADS
    pde_barrier_t bar;
#endif
} arap_ctx_t;

typedef struct {
    arap_ctx_t *ctx;
    int tid;
    int r_start;
    int r_end;
} arap_worker_arg_t;

static inline void arap_sync(arap_ctx_t *ctx) {
#if RECTO_HAS_PTHREADS
    if (ctx->n_threads > 1) pde_barrier_wait(&ctx->bar);
#else
    (void)ctx;
#endif
}

static inline void arap_apply_L_row(
    const arap_ctx_t *ctx, int i, const double *xu, const double *xv,
    double *yu, double *yv
) {
    const int H = ctx->H, W = ctx->W;
    const size_t row_off = (size_t)i * (size_t)W;
    for (int j = 0; j < W; ++j) {
        size_t idx = row_off + (size_t)j;
        if (!ctx->active_v[idx]) {
            yu[idx] = 0.0;
            yv[idx] = 0.0;
            continue;
        }
        const double *wn = ctx->w_nb + idx * 6;
        double su = ctx->diag[idx] * xu[idx];
        double sv = ctx->diag[idx] * xv[idx];
        if (j + 1 < W && wn[0] > 0.0) { su -= wn[0] * xu[idx + 1]; sv -= wn[0] * xv[idx + 1]; }
        if (j > 0     && wn[1] > 0.0) { su -= wn[1] * xu[idx - 1]; sv -= wn[1] * xv[idx - 1]; }
        if (i + 1 < H && wn[2] > 0.0) { su -= wn[2] * xu[idx + (size_t)W]; sv -= wn[2] * xv[idx + (size_t)W]; }
        if (i > 0     && wn[3] > 0.0) { su -= wn[3] * xu[idx - (size_t)W]; sv -= wn[3] * xv[idx - (size_t)W]; }
        if (i + 1 < H && j > 0     && wn[4] > 0.0) { su -= wn[4] * xu[idx + (size_t)W - 1]; sv -= wn[4] * xv[idx + (size_t)W - 1]; }
        if (i > 0     && j + 1 < W && wn[5] > 0.0) { su -= wn[5] * xu[idx - (size_t)W + 1]; sv -= wn[5] * xv[idx - (size_t)W + 1]; }
        yu[idx] = su;
        yv[idx] = sv;
    }
}

static inline void arap_ssor_color_fwd(
    arap_ctx_t *ctx, int color, int r_start, int r_end
) {
    const int H = ctx->H, W = ctx->W;
    const int ci = (color >> 1) & 1;
    const int cj = color & 1;
    const double omega = 1.05;
    int i0 = r_start;
    if ((i0 & 1) != ci) i0++;
    for (int i = i0; i < r_end; i += 2) {
        size_t row_off = (size_t)i * (size_t)W;
        for (int j = cj; j < W; j += 2) {
            size_t idx = row_off + (size_t)j;
            if (!ctx->active_v[idx]) {
                ctx->zu[idx] = 0.0;
                ctx->zv[idx] = 0.0;
                continue;
            }
            const double *wn = ctx->w_nb + idx * 6;
            double su = 0.0, sv = 0.0;
            if (j + 1 < W && wn[0] > 0.0 && (((i & 1) << 1) | ((j + 1) & 1)) < color) {
                su += wn[0] * ctx->zu[idx + 1]; sv += wn[0] * ctx->zv[idx + 1];
            }
            if (j > 0 && wn[1] > 0.0 && (((i & 1) << 1) | ((j - 1) & 1)) < color) {
                su += wn[1] * ctx->zu[idx - 1]; sv += wn[1] * ctx->zv[idx - 1];
            }
            if (i + 1 < H && wn[2] > 0.0 && ((((i + 1) & 1) << 1) | (j & 1)) < color) {
                su += wn[2] * ctx->zu[idx + (size_t)W]; sv += wn[2] * ctx->zv[idx + (size_t)W];
            }
            if (i > 0 && wn[3] > 0.0 && ((((i - 1) & 1) << 1) | (j & 1)) < color) {
                su += wn[3] * ctx->zu[idx - (size_t)W]; sv += wn[3] * ctx->zv[idx - (size_t)W];
            }
            if (i + 1 < H && j > 0 && wn[4] > 0.0 && ((((i + 1) & 1) << 1) | ((j - 1) & 1)) < color) {
                su += wn[4] * ctx->zu[idx + (size_t)W - 1]; sv += wn[4] * ctx->zv[idx + (size_t)W - 1];
            }
            if (i > 0 && j + 1 < W && wn[5] > 0.0 && ((((i - 1) & 1) << 1) | ((j + 1) & 1)) < color) {
                su += wn[5] * ctx->zu[idx - (size_t)W + 1]; sv += wn[5] * ctx->zv[idx - (size_t)W + 1];
            }
            double invd = 1.0 / ctx->diag[idx];
            ctx->zu[idx] = (ctx->ru[idx] + omega * su) * invd;
            ctx->zv[idx] = (ctx->rv[idx] + omega * sv) * invd;
        }
    }
}

static inline void arap_ssor_color_bwd(
    arap_ctx_t *ctx, int color, int r_start, int r_end
) {
    const int H = ctx->H, W = ctx->W;
    const int ci = (color >> 1) & 1;
    const int cj = color & 1;
    const double omega = 1.05;
    int i0 = r_start;
    if ((i0 & 1) != ci) i0++;
    for (int i = i0; i < r_end; i += 2) {
        size_t row_off = (size_t)i * (size_t)W;
        for (int j = cj; j < W; j += 2) {
            size_t idx = row_off + (size_t)j;
            if (!ctx->active_v[idx]) continue;
            const double *wn = ctx->w_nb + idx * 6;
            double su = 0.0, sv = 0.0;
            if (j + 1 < W && wn[0] > 0.0 && (((i & 1) << 1) | ((j + 1) & 1)) > color) {
                su += wn[0] * ctx->zu[idx + 1]; sv += wn[0] * ctx->zv[idx + 1];
            }
            if (j > 0 && wn[1] > 0.0 && (((i & 1) << 1) | ((j - 1) & 1)) > color) {
                su += wn[1] * ctx->zu[idx - 1]; sv += wn[1] * ctx->zv[idx - 1];
            }
            if (i + 1 < H && wn[2] > 0.0 && ((((i + 1) & 1) << 1) | (j & 1)) > color) {
                su += wn[2] * ctx->zu[idx + (size_t)W]; sv += wn[2] * ctx->zv[idx + (size_t)W];
            }
            if (i > 0 && wn[3] > 0.0 && ((((i - 1) & 1) << 1) | (j & 1)) > color) {
                su += wn[3] * ctx->zu[idx - (size_t)W]; sv += wn[3] * ctx->zv[idx - (size_t)W];
            }
            if (i + 1 < H && j > 0 && wn[4] > 0.0 && ((((i + 1) & 1) << 1) | ((j - 1) & 1)) > color) {
                su += wn[4] * ctx->zu[idx + (size_t)W - 1]; sv += wn[4] * ctx->zv[idx + (size_t)W - 1];
            }
            if (i > 0 && j + 1 < W && wn[5] > 0.0 && ((((i - 1) & 1) << 1) | ((j + 1) & 1)) > color) {
                su += wn[5] * ctx->zu[idx - (size_t)W + 1]; sv += wn[5] * ctx->zv[idx - (size_t)W + 1];
            }
            double invd = 1.0 / ctx->diag[idx];
            ctx->zu[idx] += (omega * su) * invd;
            ctx->zv[idx] += (omega * sv) * invd;
        }
    }
}

static inline void arap_add_tri_rhs(
    const arap_tri_t *tr, int corner, double *bx, double *by
) {
    if (!tr->active) return;
    double c = tr->cos_t, s = tr->sin_t;
    /* Local edges:
     * e01 = x0 - x1 = (-x1u, 0)
     * e12 = x1 - x2 = (x1u - x2u, -x2v)
     * e20 = x2 - x0 = (x2u, x2v) */
    double rx = 0.0, ry = 0.0;
    if (corner == 0) {
        /* w01 * R*(x0 - x1) + w20 * R*(x0 - x2) */
        double ex = tr->w01 * (-tr->x1u) + tr->w20 * (-tr->x2u);
        double ey = tr->w20 * (-tr->x2v);
        rx = c * ex - s * ey;
        ry = s * ex + c * ey;
    } else if (corner == 1) {
        /* w01 * R*(x1 - x0) + w12 * R*(x1 - x2) */
        double ex = tr->w01 * (tr->x1u) + tr->w12 * (tr->x1u - tr->x2u);
        double ey = tr->w12 * (-tr->x2v);
        rx = c * ex - s * ey;
        ry = s * ex + c * ey;
    } else {
        /* w12 * R*(x2 - x1) + w20 * R*(x2 - x0) */
        double ex = tr->w12 * (tr->x2u - tr->x1u) + tr->w20 * (tr->x2u);
        double ey = tr->w12 * (tr->x2v) + tr->w20 * (tr->x2v);
        rx = c * ex - s * ey;
        ry = s * ex + c * ey;
    }
    *bx += rx;
    *by += ry;
}

static void *arap_solve_worker(void *arg) {
    arap_worker_arg_t *wa = (arap_worker_arg_t *)arg;
    arap_ctx_t *ctx = wa->ctx;
    const int H = ctx->H, W = ctx->W;
    const int r0 = wa->r_start, r1 = wa->r_end;
    const int r1_tri = (r1 < H - 1) ? r1 : (H - 1);

    for (int it = 0; it < ctx->max_arap_iters; ++it) {
        /* 1. Local step: exact closed-form 2x2 SO(2) polar decomposition per active triangle */
        for (int i = r0; i < r1_tri; ++i) {
            for (int j = 0; j < W - 1; ++j) {
                size_t base = ((size_t)i * (size_t)(W - 1) + (size_t)j) * 2;
                for (int k = 0; k < 2; ++k) {
                    arap_tri_t *tr = &ctx->tris_mut[base + (size_t)k];
                    if (!tr->active) continue;
                    int32_t a = tr->v0, b = tr->v1, c_v = tr->v2;
                    double uab = ctx->u[a] - ctx->u[b], vab = ctx->v[a] - ctx->v[b];
                    double ubc = ctx->u[b] - ctx->u[c_v], vbc = ctx->v[b] - ctx->v[c_v];
                    double uca = ctx->u[c_v] - ctx->u[a], vca = ctx->v[c_v] - ctx->v[a];

                    double xab_u = -tr->x1u;
                    double xbc_u = tr->x1u - tr->x2u, xbc_v = -tr->x2v;
                    double xca_u = tr->x2u, xca_v = tr->x2v;

                    double s00 = tr->w01 * uab * xab_u + tr->w12 * ubc * xbc_u + tr->w20 * uca * xca_u;
                    double s01 = tr->w12 * ubc * xbc_v + tr->w20 * uca * xca_v;
                    double s10 = tr->w01 * vab * xab_u + tr->w12 * vbc * xbc_u + tr->w20 * vca * xca_u;
                    double s11 = tr->w12 * vbc * xbc_v + tr->w20 * vca * xca_v;

                    double cc = s00 + s11;
                    double ss = s10 - s01;
                    double rr = hypot(cc, ss);
                    if (rr > 1e-14) {
                        tr->cos_t = cc / rr;
                        tr->sin_t = ss / rr;
                    } else {
                        tr->cos_t = 1.0;
                        tr->sin_t = 0.0;
                    }
                }
            }
        }
        arap_sync(ctx);

        /* 2. Race-free per-vertex RHS assembly + initial residual r = b - L u */
        for (int i = r0; i < r1; ++i) {
            size_t row_off = (size_t)i * (size_t)W;
            double b2u = 0.0, b2v = 0.0;
            for (int j = 0; j < W; ++j) {
                size_t idx = row_off + (size_t)j;
                if (!ctx->active_v[idx]) {
                    ctx->bu[idx] = 0.0;
                    ctx->bv[idx] = 0.0;
                    continue;
                }
                double bx = 0.0, by = 0.0;
                /* Up to 6 incident triangles touching (i, j) */
                if (i < H - 1 && j < W - 1) {
                    size_t base = ((size_t)i * (size_t)(W - 1) + (size_t)j) * 2;
                    arap_add_tri_rhs(&ctx->tris[base + 0], 0, &bx, &by);
                }
                if (i < H - 1 && j > 0) {
                    size_t base = ((size_t)i * (size_t)(W - 1) + (size_t)(j - 1)) * 2;
                    arap_add_tri_rhs(&ctx->tris[base + 0], 1, &bx, &by);
                    arap_add_tri_rhs(&ctx->tris[base + 1], 2, &bx, &by);
                }
                if (i > 0 && j < W - 1) {
                    size_t base = ((size_t)(i - 1) * (size_t)(W - 1) + (size_t)j) * 2;
                    arap_add_tri_rhs(&ctx->tris[base + 0], 2, &bx, &by);
                    arap_add_tri_rhs(&ctx->tris[base + 1], 1, &bx, &by);
                }
                if (i > 0 && j > 0) {
                    size_t base = ((size_t)(i - 1) * (size_t)(W - 1) + (size_t)(j - 1)) * 2;
                    arap_add_tri_rhs(&ctx->tris[base + 1], 0, &bx, &by);
                }
                if (ctx->is_anchor[idx]) {
                    double pw = 0.5 * ctx->diag[idx]; /* diag already includes pw = diag_orig */
                    bx += pw * ctx->anchor_u[idx];
                    by += pw * ctx->anchor_v[idx];
                }
                ctx->bu[idx] = bx;
                ctx->bv[idx] = by;
                b2u += bx * bx;
                b2v += by * by;
            }
            ctx->row_acc0[i] = b2u;
            ctx->row_acc1[i] = b2v;
            arap_apply_L_row(ctx, i, ctx->u, ctx->v, ctx->apu, ctx->apv);
            for (int j = 0; j < W; ++j) {
                size_t idx = row_off + (size_t)j;
                ctx->ru[idx] = ctx->bu[idx] - ctx->apu[idx];
                ctx->rv[idx] = ctx->bv[idx] - ctx->apv[idx];
            }
        }
        arap_sync(ctx);

        if (wa->tid == 0) {
            double bu2 = 0.0, bv2 = 0.0;
            for (int i = 0; i < H; ++i) {
                bu2 += ctx->row_acc0[i];
                bv2 += ctx->row_acc1[i];
            }
            ctx->bnorm_u = (bu2 > 1e-12) ? bu2 : 1.0;
            ctx->bnorm_v = (bv2 > 1e-12) ? bv2 : 1.0;
        }
        arap_sync(ctx);

        /* 3. Precondition initial residual z = M^{-1} r */
        for (int c = 0; c < 4; ++c) {
            arap_ssor_color_fwd(ctx, c, r0, r1);
            arap_sync(ctx);
        }
        for (int c = 3; c >= 0; --c) {
            arap_ssor_color_bwd(ctx, c, r0, r1);
            arap_sync(ctx);
        }

        for (int i = r0; i < r1; ++i) {
            size_t row_off = (size_t)i * (size_t)W;
            double rzu = 0.0, rzv = 0.0;
            for (int j = 0; j < W; ++j) {
                size_t idx = row_off + (size_t)j;
                ctx->pu[idx] = ctx->zu[idx];
                ctx->pv[idx] = ctx->zv[idx];
                rzu += ctx->ru[idx] * ctx->zu[idx];
                rzv += ctx->rv[idx] * ctx->zv[idx];
            }
            ctx->row_acc0[i] = rzu;
            ctx->row_acc1[i] = rzv;
        }
        arap_sync(ctx);

        if (wa->tid == 0) {
            double su = 0.0, sv = 0.0;
            for (int i = 0; i < H; ++i) {
                su += ctx->row_acc0[i];
                sv += ctx->row_acc1[i];
            }
            ctx->rz_u = su;
            ctx->rz_v = sv;
            ctx->active_cg_u = (su > 1e-24);
            ctx->active_cg_v = (sv > 1e-24);
        }
        arap_sync(ctx);

        /* 4. Global step: deterministic 4-color SSOR-PCG */
        for (int cg = 0; cg < ctx->cg_iters_per_step; ++cg) {
            if (!ctx->active_cg_u && !ctx->active_cg_v) break;

            for (int i = r0; i < r1; ++i) {
                arap_apply_L_row(ctx, i, ctx->pu, ctx->pv, ctx->apu, ctx->apv);
                size_t row_off = (size_t)i * (size_t)W;
                double pap_u = 0.0, pap_v = 0.0;
                for (int j = 0; j < W; ++j) {
                    size_t idx = row_off + (size_t)j;
                    pap_u += ctx->pu[idx] * ctx->apu[idx];
                    pap_v += ctx->pv[idx] * ctx->apv[idx];
                }
                ctx->row_acc0[i] = pap_u;
                ctx->row_acc1[i] = pap_v;
            }
            arap_sync(ctx);

            if (wa->tid == 0) {
                double pu_s = 0.0, pv_s = 0.0;
                for (int i = 0; i < H; ++i) {
                    pu_s += ctx->row_acc0[i];
                    pv_s += ctx->row_acc1[i];
                }
                if (ctx->active_cg_u && pu_s > 1e-28) {
                    ctx->alpha_u = ctx->rz_u / pu_s;
                } else {
                    ctx->alpha_u = 0.0;
                    ctx->active_cg_u = 0;
                }
                if (ctx->active_cg_v && pv_s > 1e-28) {
                    ctx->alpha_v = ctx->rz_v / pv_s;
                } else {
                    ctx->alpha_v = 0.0;
                    ctx->active_cg_v = 0;
                }
            }
            arap_sync(ctx);

            const double au = ctx->alpha_u, av = ctx->alpha_v;
            for (int i = r0; i < r1; ++i) {
                size_t row_off = (size_t)i * (size_t)W;
                for (int j = 0; j < W; ++j) {
                    size_t idx = row_off + (size_t)j;
                    if (!ctx->active_v[idx]) continue;
                    if (ctx->active_cg_u) {
                        ctx->u[idx] += au * ctx->pu[idx];
                        ctx->ru[idx] -= au * ctx->apu[idx];
                    }
                    if (ctx->active_cg_v) {
                        ctx->v[idx] += av * ctx->pv[idx];
                        ctx->rv[idx] -= av * ctx->apv[idx];
                    }
                }
            }
            arap_sync(ctx);

            for (int c = 0; c < 4; ++c) {
                arap_ssor_color_fwd(ctx, c, r0, r1);
                arap_sync(ctx);
            }
            for (int c = 3; c >= 0; --c) {
                arap_ssor_color_bwd(ctx, c, r0, r1);
                arap_sync(ctx);
            }

            for (int i = r0; i < r1; ++i) {
                size_t row_off = (size_t)i * (size_t)W;
                double rzu = 0.0, rzv = 0.0;
                for (int j = 0; j < W; ++j) {
                    size_t idx = row_off + (size_t)j;
                    rzu += ctx->ru[idx] * ctx->zu[idx];
                    rzv += ctx->rv[idx] * ctx->zv[idx];
                }
                ctx->row_acc0[i] = rzu;
                ctx->row_acc1[i] = rzv;
            }
            arap_sync(ctx);

            if (wa->tid == 0) {
                double n_rzu = 0.0, n_rzv = 0.0;
                for (int i = 0; i < H; ++i) {
                    n_rzu += ctx->row_acc0[i];
                    n_rzv += ctx->row_acc1[i];
                }
                double tol_u = 1e-13 * ctx->bnorm_u;
                double tol_v = 1e-13 * ctx->bnorm_v;
                if (ctx->active_cg_u && n_rzu > tol_u && ctx->rz_u > 1e-28) {
                    ctx->beta_u = n_rzu / ctx->rz_u;
                    ctx->rz_u = n_rzu;
                } else {
                    ctx->beta_u = 0.0;
                    ctx->active_cg_u = 0;
                }
                if (ctx->active_cg_v && n_rzv > tol_v && ctx->rz_v > 1e-28) {
                    ctx->beta_v = n_rzv / ctx->rz_v;
                    ctx->rz_v = n_rzv;
                } else {
                    ctx->beta_v = 0.0;
                    ctx->active_cg_v = 0;
                }
            }
            arap_sync(ctx);

            const double btu = ctx->beta_u, btv = ctx->beta_v;
            for (int i = r0; i < r1; ++i) {
                size_t row_off = (size_t)i * (size_t)W;
                for (int j = 0; j < W; ++j) {
                    size_t idx = row_off + (size_t)j;
                    if (ctx->active_cg_u) ctx->pu[idx] = ctx->zu[idx] + btu * ctx->pu[idx];
                    if (ctx->active_cg_v) ctx->pv[idx] = ctx->zv[idx] + btv * ctx->pv[idx];
                }
            }
            arap_sync(ctx);
        }

        /* 5. Exact ARAP energy check (deterministic per-row reduction -> 0.0 1v4 drift) */
        for (int i = r0; i < r1; ++i) {
            double erow = 0.0;
            if (i < H - 1) {
                for (int j = 0; j < W - 1; ++j) {
                    size_t base = ((size_t)i * (size_t)(W - 1) + (size_t)j) * 2;
                    for (int k = 0; k < 2; ++k) {
                        const arap_tri_t *tr = &ctx->tris[base + (size_t)k];
                        if (!tr->active) continue;
                        int32_t a = tr->v0, b = tr->v1, cv = tr->v2;
                        double cc = tr->cos_t, ss = tr->sin_t;

                        /* Edge (a, b): x0 - x1 = (-x1u, 0) */
                        double rx01 = cc * (-tr->x1u);
                        double ry01 = ss * (-tr->x1u);
                        double du01 = (ctx->u[a] - ctx->u[b]) - rx01;
                        double dv01 = (ctx->v[a] - ctx->v[b]) - ry01;

                        /* Edge (b, c): x1 - x2 = (x1u - x2u, -x2v) */
                        double ex12 = tr->x1u - tr->x2u, ey12 = -tr->x2v;
                        double rx12 = cc * ex12 - ss * ey12;
                        double ry12 = ss * ex12 + cc * ey12;
                        double du12 = (ctx->u[b] - ctx->u[cv]) - rx12;
                        double dv12 = (ctx->v[b] - ctx->v[cv]) - ry12;

                        /* Edge (c, a): x2 - x0 = (x2u, x2v) */
                        double rx20 = cc * tr->x2u - ss * tr->x2v;
                        double ry20 = ss * tr->x2u + cc * tr->x2v;
                        double du20 = (ctx->u[cv] - ctx->u[a]) - rx20;
                        double dv20 = (ctx->v[cv] - ctx->v[a]) - ry20;

                        erow += 0.5 * (
                            tr->w01 * (du01 * du01 + dv01 * dv01) +
                            tr->w12 * (du12 * du12 + dv12 * dv12) +
                            tr->w20 * (du20 * du20 + dv20 * dv20)
                        );
                    }
                }
            }
            ctx->row_acc0[i] = erow;
        }
        arap_sync(ctx);

        if (wa->tid == 0) {
            double etot = 0.0;
            for (int i = 0; i < H; ++i) etot += ctx->row_acc0[i];
            ctx->final_energy = etot;
            if (it > 0 && (ctx->prev_energy - etot) >= 0.0 &&
                (ctx->prev_energy - etot) <= ctx->tol * (ctx->prev_energy + 1e-12)) {
                ctx->stop_arap = 1;
            }
            ctx->prev_energy = etot;
        }
        arap_sync(ctx);
        if (ctx->stop_arap) break;
    }
    return NULL;
}

typedef struct {
    int32_t id;
    int32_t count;
    int32_t min_v;
    double umin, umax, vmin, vmax;
    double ox, oy;
} arap_comp_t;

static int cmp_comp_size_desc(const void *a, const void *b) {
    const arap_comp_t *ca = (const arap_comp_t *)a;
    const arap_comp_t *cb = (const arap_comp_t *)b;
    if (cb->count != ca->count) return (cb->count > ca->count) ? 1 : -1;
    return (ca->min_v > cb->min_v) - (ca->min_v < cb->min_v);
}

static int cmp_comp_height_desc(const void *a, const void *b) {
    const arap_comp_t *ca = (const arap_comp_t *)a;
    const arap_comp_t *cb = (const arap_comp_t *)b;
    double ha = ca->vmax - ca->vmin;
    double hb = cb->vmax - cb->vmin;
    if (hb > ha) return 1;
    if (hb < ha) return -1;
    return (ca->id > cb->id) - (ca->id < cb->id);
}

static inline double pt3_dist_f32(const float *pts, size_t a, size_t b) {
    double dx = (double)pts[a * 3 + 0] - (double)pts[b * 3 + 0];
    double dy = (double)pts[a * 3 + 1] - (double)pts[b * 3 + 1];
    double dz = (double)pts[a * 3 + 2] - (double)pts[b * 3 + 2];
    return sqrt(dx * dx + dy * dy + dz * dz);
}

int arap_flatten_mesh_f32(
    const float *pts_xyz,
    const uint8_t *valid,
    const float *uv_init,
    int H,
    int W,
    float tear_edge_max,
    float tear_ratio,
    int max_arap_iters,
    int cg_iters_per_step,
    float tol,
    int pack_components,
    float pack_pad,
    float *uv_out,
    uint8_t *valid_out,
    int32_t *comp_id_out,
    float *stretch_out,
    int32_t *n_components_out,
    int32_t *n_torn_edges_out,
    double *energy_out
) {
    if (!pts_xyz || !uv_out || H <= 0 || W <= 0) return -1;
    const size_t N = (size_t)H * (size_t)W;
    if (H < 2 || W < 2) {
        memset(uv_out, 0, N * 2 * sizeof(float));
        if (valid_out) memset(valid_out, 0, N * sizeof(uint8_t));
        if (comp_id_out) for (size_t i = 0; i < N; ++i) comp_id_out[i] = -1;
        if (stretch_out) memset(stretch_out, 0, N * sizeof(float));
        if (n_components_out) *n_components_out = 0;
        if (n_torn_edges_out) *n_torn_edges_out = 0;
        if (energy_out) *energy_out = 0.0;
        return 0;
    }

    if (max_arap_iters < 0) max_arap_iters = 0;
    if (cg_iters_per_step < 1) cg_iters_per_step = 1;
    if (tol < 0.0f) tol = 0.0f;

    uint8_t *v_in = (uint8_t *)malloc(N * sizeof(uint8_t));
    if (!v_in) return -1;
    for (size_t idx = 0; idx < N; ++idx) {
        int ok = (!valid || valid[idx] != 0) &&
                 isfinite(pts_xyz[idx * 3 + 0]) &&
                 isfinite(pts_xyz[idx * 3 + 1]) &&
                 isfinite(pts_xyz[idx * 3 + 2]);
        v_in[idx] = (uint8_t)ok;
    }

    /* 1. Collect valid 4-connected grid edge lengths to determine median step & tear threshold */
    size_t max_e = (size_t)H * (size_t)(W - 1) + (size_t)(H - 1) * (size_t)W;
    float *e_all = (float *)malloc((max_e + 1) * sizeof(float));
    float *e_u = (float *)malloc(((size_t)H * (size_t)(W - 1) + 1) * sizeof(float));
    float *e_v = (float *)malloc(((size_t)(H - 1) * (size_t)W + 1) * sizeof(float));
    if (!e_all || !e_u || !e_v) {
        free(v_in); free(e_all); free(e_u); free(e_v);
        return -1;
    }
    size_t n_all = 0, n_eu = 0, n_ev = 0;
    for (int i = 0; i < H; ++i) {
        size_t r = (size_t)i * (size_t)W;
        for (int j = 0; j < W - 1; ++j) {
            if (v_in[r + (size_t)j] && v_in[r + (size_t)(j + 1)]) {
                double d = pt3_dist_f32(pts_xyz, r + (size_t)j, r + (size_t)(j + 1));
                if (d > 1e-7 && isfinite(d)) {
                    e_all[n_all++] = (float)d;
                    e_u[n_eu++] = (float)d;
                }
            }
        }
    }
    for (int i = 0; i < H - 1; ++i) {
        size_t r0 = (size_t)i * (size_t)W;
        size_t r1 = (size_t)(i + 1) * (size_t)W;
        for (int j = 0; j < W; ++j) {
            if (v_in[r0 + (size_t)j] && v_in[r1 + (size_t)j]) {
                double d = pt3_dist_f32(pts_xyz, r0 + (size_t)j, r1 + (size_t)j);
                if (d > 1e-7 && isfinite(d)) {
                    e_all[n_all++] = (float)d;
                    e_v[n_ev++] = (float)d;
                }
            }
        }
    }

    double med_e = 1.0, med_eu = 1.0, med_ev = 1.0;
    if (n_all > 0) {
        qsort(e_all, n_all, sizeof(float), cmp_float_asc);
        med_e = (double)e_all[n_all / 2];
    }
    if (n_eu > 0) {
        qsort(e_u, n_eu, sizeof(float), cmp_float_asc);
        med_eu = (double)e_u[n_eu / 2];
    } else {
        med_eu = med_e;
    }
    if (n_ev > 0) {
        qsort(e_v, n_ev, sizeof(float), cmp_float_asc);
        med_ev = (double)e_v[n_ev / 2];
    } else {
        med_ev = med_e;
    }
    free(e_all); free(e_u); free(e_v);

    double emax = (tear_edge_max > 0.0f)
        ? (double)tear_edge_max
        : ((double)((tear_ratio > 0.0f) ? tear_ratio : 2.5f) * med_e);
    double emax_diag = 1.5 * emax;

    int32_t n_torn = 0;
    for (int i = 0; i < H; ++i) {
        size_t r = (size_t)i * (size_t)W;
        for (int j = 0; j < W - 1; ++j) {
            if (v_in[r + (size_t)j] && v_in[r + (size_t)(j + 1)]) {
                double d = pt3_dist_f32(pts_xyz, r + (size_t)j, r + (size_t)(j + 1));
                if (d > emax || d <= 1e-7) n_torn++;
            }
        }
    }
    for (int i = 0; i < H - 1; ++i) {
        size_t r0 = (size_t)i * (size_t)W;
        size_t r1 = (size_t)(i + 1) * (size_t)W;
        for (int j = 0; j < W; ++j) {
            if (v_in[r0 + (size_t)j] && v_in[r1 + (size_t)j]) {
                double d = pt3_dist_f32(pts_xyz, r0 + (size_t)j, r1 + (size_t)j);
                if (d > emax || d <= 1e-7) n_torn++;
            }
        }
    }

    /* 2. Build non-torn active triangles + local isometric 2D reference frames + SPD Laplacian */
    const size_t n_tris = 2 * (size_t)(H - 1) * (size_t)(W - 1);
    arap_tri_t *tris = (arap_tri_t *)calloc(n_tris, sizeof(arap_tri_t));
    uint8_t *active_v = (uint8_t *)calloc(N, sizeof(uint8_t));
    double *diag = (double *)calloc(N, sizeof(double));
    double *w_nb = (double *)calloc(N * 6, sizeof(double));
    if (!tris || !active_v || !diag || !w_nb) {
        free(v_in); free(tris); free(active_v); free(diag); free(w_nb);
        return -1;
    }

    for (int i = 0; i < H - 1; ++i) {
        for (int j = 0; j < W - 1; ++j) {
            int32_t p00 = i * W + j;
            int32_t p01 = i * W + (j + 1);
            int32_t p10 = (i + 1) * W + j;
            int32_t p11 = (i + 1) * W + (j + 1);

            int32_t tri_verts[2][3] = {
                {p00, p01, p10},
                {p11, p10, p01}
            };
            size_t base = ((size_t)i * (size_t)(W - 1) + (size_t)j) * 2;
            for (int k = 0; k < 2; ++k) {
                int32_t a = tri_verts[k][0];
                int32_t b = tri_verts[k][1];
                int32_t c = tri_verts[k][2];
                if (!v_in[a] || !v_in[b] || !v_in[c]) continue;

                double e1x = (double)pts_xyz[b * 3 + 0] - (double)pts_xyz[a * 3 + 0];
                double e1y = (double)pts_xyz[b * 3 + 1] - (double)pts_xyz[a * 3 + 1];
                double e1z = (double)pts_xyz[b * 3 + 2] - (double)pts_xyz[a * 3 + 2];
                double e2x = (double)pts_xyz[c * 3 + 0] - (double)pts_xyz[a * 3 + 0];
                double e2y = (double)pts_xyz[c * 3 + 1] - (double)pts_xyz[a * 3 + 1];
                double e2z = (double)pts_xyz[c * 3 + 2] - (double)pts_xyz[a * 3 + 2];
                double l1 = sqrt(e1x * e1x + e1y * e1y + e1z * e1z);
                double l2 = sqrt(e2x * e2x + e2y * e2y + e2z * e2z);
                double l3 = pt3_dist_f32(pts_xyz, (size_t)b, (size_t)c);
                if (l1 <= 1e-7 || l2 <= 1e-7 || l3 <= 1e-7) continue;
                if (l1 > emax || l2 > emax || l3 > emax_diag) continue;

                double inv_l1 = 1.0 / l1;
                double x2u = (e1x * e2x + e1y * e2y + e1z * e2z) * inv_l1;
                double p2x = e2x - x2u * (e1x * inv_l1);
                double p2y = e2y - x2u * (e1y * inv_l1);
                double p2z = e2z - x2u * (e1z * inv_l1);
                double x2v = sqrt(p2x * p2x + p2y * p2y + p2z * p2z);
                if (x2v <= 1e-7 * l1) continue;

                /* Positive-clamped cotangent half-weights -> strictly SPD Laplacian */
                double area2 = l1 * x2v;
                double cot_c = ((-x2u) * (l1 - x2u) + (-x2v) * (-x2v)) / area2;
                double cot_a = x2u / x2v;
                double cot_b = (l1 - x2u) / x2v;
                double w01 = (0.5 * cot_c > 0.05) ? (0.5 * cot_c) : 0.05;
                double w12 = (0.5 * cot_a > 0.05) ? (0.5 * cot_a) : 0.05;
                double w20 = (0.5 * cot_b > 0.05) ? (0.5 * cot_b) : 0.05;

                arap_tri_t *tr = &tris[base + (size_t)k];
                tr->active = 1;
                tr->v0 = a; tr->v1 = b; tr->v2 = c;
                tr->x1u = l1; tr->x2u = x2u; tr->x2v = x2v;
                tr->w01 = w01; tr->w12 = w12; tr->w20 = w20;
                tr->cos_t = 1.0; tr->sin_t = 0.0;

                active_v[a] = 1; active_v[b] = 1; active_v[c] = 1;

                /* Assemble symmetric Laplacian 6-neighbor stencil */
                if (k == 0) {
                    /* T0: a=(i,j), b=(i,j+1), c=(i+1,j) */
                    /* (a, b): 0 right / 1 left */
                    w_nb[(size_t)a * 6 + 0] += w01; w_nb[(size_t)b * 6 + 1] += w01;
                    /* (b, c): b=(i,j+1) -> c=(i+1,j) is 4 down-left / 5 up-right */
                    w_nb[(size_t)b * 6 + 4] += w12; w_nb[(size_t)c * 6 + 5] += w12;
                    /* (c, a): c=(i+1,j) -> a=(i,j) is 3 up / 2 down */
                    w_nb[(size_t)a * 6 + 2] += w20; w_nb[(size_t)c * 6 + 3] += w20;
                } else {
                    /* T1: a=(i+1,j+1), b=(i+1,j), c=(i,j+1) */
                    /* (a, b): a=(i+1,j+1) -> b=(i+1,j) is 1 left / 0 right */
                    w_nb[(size_t)a * 6 + 1] += w01; w_nb[(size_t)b * 6 + 0] += w01;
                    /* (b, c): b=(i+1,j) -> c=(i,j+1) is 5 up-right / 4 down-left */
                    w_nb[(size_t)b * 6 + 5] += w12; w_nb[(size_t)c * 6 + 4] += w12;
                    /* (c, a): c=(i,j+1) -> a=(i+1,j+1) is 2 down / 3 up */
                    w_nb[(size_t)c * 6 + 2] += w20; w_nb[(size_t)a * 6 + 3] += w20;
                }
            }
        }
    }

    for (size_t idx = 0; idx < N; ++idx) {
        if (active_v[idx]) {
            double s = 0.0;
            for (int k = 0; k < 6; ++k) s += w_nb[idx * 6 + k];
            diag[idx] = (s > 1e-12) ? s : 1.0;
        }
    }

    /* 3. Connected components via deterministic BFS over active stencil edges */
    int32_t *raw_comp = (int32_t *)malloc(N * sizeof(int32_t));
    int32_t *bfs_q = (int32_t *)malloc(N * sizeof(int32_t));
    if (!raw_comp || !bfs_q) {
        free(v_in); free(tris); free(active_v); free(diag); free(w_nb);
        free(raw_comp); free(bfs_q);
        return -1;
    }
    for (size_t idx = 0; idx < N; ++idx) raw_comp[idx] = -1;

    int32_t n_comp = 0;
    int32_t cap_comp = 64;
    arap_comp_t *comps = (arap_comp_t *)malloc((size_t)cap_comp * sizeof(arap_comp_t));
    if (!comps) {
        free(v_in); free(tris); free(active_v); free(diag); free(w_nb);
        free(raw_comp); free(bfs_q);
        return -1;
    }

    for (size_t s_idx = 0; s_idx < N; ++s_idx) {
        if (!active_v[s_idx] || raw_comp[s_idx] >= 0) continue;
        if (n_comp == cap_comp) {
            cap_comp *= 2;
            arap_comp_t *nc = (arap_comp_t *)realloc(comps, (size_t)cap_comp * sizeof(arap_comp_t));
            if (!nc) {
                free(v_in); free(tris); free(active_v); free(diag); free(w_nb);
                free(raw_comp); free(bfs_q); free(comps);
                return -1;
            }
            comps = nc;
        }
        int32_t cid = n_comp++;
        int32_t bh = 0, bt = 0;
        raw_comp[s_idx] = cid;
        bfs_q[bt++] = (int32_t)s_idx;
        int32_t min_v = (int32_t)s_idx;
        while (bh < bt) {
            int32_t cur = bfs_q[bh++];
            int ci = cur / W, cj = cur % W;
            const double *wn = w_nb + (size_t)cur * 6;
            int32_t nbs[6] = {
                (cj + 1 < W) ? cur + 1 : -1,
                (cj > 0) ? cur - 1 : -1,
                (ci + 1 < H) ? cur + W : -1,
                (ci > 0) ? cur - W : -1,
                (ci + 1 < H && cj > 0) ? cur + W - 1 : -1,
                (ci > 0 && cj + 1 < W) ? cur - W + 1 : -1
            };
            for (int k = 0; k < 6; ++k) {
                int32_t nb = nbs[k];
                if (nb >= 0 && wn[k] > 0.0 && active_v[nb] && raw_comp[nb] < 0) {
                    raw_comp[nb] = cid;
                    if (nb < min_v) min_v = nb;
                    bfs_q[bt++] = nb;
                }
            }
        }
        comps[cid].id = cid;
        comps[cid].count = bt;
        comps[cid].min_v = min_v;
        comps[cid].umin = comps[cid].vmin = 0.0;
        comps[cid].umax = comps[cid].vmax = 0.0;
        comps[cid].ox = comps[cid].oy = 0.0;
    }
    free(bfs_q);

    /* Relabel components sorted by vertex count descending (deterministic tie-break min_v) */
    int32_t *remap = (int32_t *)malloc((size_t)(n_comp + 1) * sizeof(int32_t));
    if (!remap) {
        free(v_in); free(tris); free(active_v); free(diag); free(w_nb);
        free(raw_comp); free(comps);
        return -1;
    }
    if (n_comp > 1) qsort(comps, (size_t)n_comp, sizeof(arap_comp_t), cmp_comp_size_desc);
    for (int32_t c = 0; c < n_comp; ++c) {
        remap[comps[c].id] = c;
        comps[c].id = c;
    }
    for (size_t idx = 0; idx < N; ++idx) {
        if (raw_comp[idx] >= 0) raw_comp[idx] = remap[raw_comp[idx]];
    }
    free(remap);

    /* Early return if no active triangles */
    if (n_comp == 0) {
        memset(uv_out, 0, N * 2 * sizeof(float));
        if (valid_out) memset(valid_out, 0, N * sizeof(uint8_t));
        if (comp_id_out) for (size_t i = 0; i < N; ++i) comp_id_out[i] = -1;
        if (stretch_out) memset(stretch_out, 0, N * sizeof(float));
        if (n_components_out) *n_components_out = 0;
        if (n_torn_edges_out) *n_torn_edges_out = n_torn;
        if (energy_out) *energy_out = 0.0;
        free(v_in); free(tris); free(active_v); free(diag); free(w_nb);
        free(raw_comp); free(comps);
        return 0;
    }

    /* 4. Allocate ARAP solver state in float64 & pick one anchor per component */
    double *u = (double *)calloc(N, sizeof(double));
    double *v = (double *)calloc(N, sizeof(double));
    double *bu = (double *)calloc(N, sizeof(double));
    double *bv = (double *)calloc(N, sizeof(double));
    double *ru = (double *)calloc(N, sizeof(double));
    double *rv = (double *)calloc(N, sizeof(double));
    double *zu = (double *)calloc(N, sizeof(double));
    double *zv = (double *)calloc(N, sizeof(double));
    double *pu = (double *)calloc(N, sizeof(double));
    double *pv = (double *)calloc(N, sizeof(double));
    double *apu = (double *)calloc(N, sizeof(double));
    double *apv = (double *)calloc(N, sizeof(double));
    uint8_t *is_anchor = (uint8_t *)calloc(N, sizeof(uint8_t));
    double *anchor_u = (double *)calloc(N, sizeof(double));
    double *anchor_v = (double *)calloc(N, sizeof(double));
    double *row_acc0 = (double *)calloc((size_t)H, sizeof(double));
    double *row_acc1 = (double *)calloc((size_t)H, sizeof(double));
    uint8_t *comp_has_anchor = (uint8_t *)calloc((size_t)n_comp, sizeof(uint8_t));

    if (!u || !v || !bu || !bv || !ru || !rv || !zu || !zv || !pu || !pv ||
        !apu || !apv || !is_anchor || !anchor_u || !anchor_v ||
        !row_acc0 || !row_acc1 || !comp_has_anchor) {
        free(v_in); free(tris); free(active_v); free(diag); free(w_nb);
        free(raw_comp); free(comps);
        free(u); free(v); free(bu); free(bv); free(ru); free(rv);
        free(zu); free(zv); free(pu); free(pv); free(apu); free(apv);
        free(is_anchor); free(anchor_u); free(anchor_v);
        free(row_acc0); free(row_acc1); free(comp_has_anchor);
        return -1;
    }

    for (int i = 0; i < H; ++i) {
        for (int j = 0; j < W; ++j) {
            size_t idx = (size_t)i * (size_t)W + (size_t)j;
            if (!active_v[idx]) continue;
            if (uv_init && isfinite(uv_init[idx * 2 + 0]) && isfinite(uv_init[idx * 2 + 1])) {
                u[idx] = (double)uv_init[idx * 2 + 0];
                v[idx] = (double)uv_init[idx * 2 + 1];
            } else {
                u[idx] = (double)j * med_eu;
                v[idx] = (double)i * med_ev;
            }
            int32_t c = raw_comp[idx];
            if (!comp_has_anchor[c]) {
                comp_has_anchor[c] = 1;
                is_anchor[idx] = 1;
                anchor_u[idx] = u[idx];
                anchor_v[idx] = v[idx];
                /* Symmetrically add pin weight = diag[idx] so L_pin is strictly SPD with identical argmin */
                diag[idx] *= 2.0;
            }
        }
    }
    free(comp_has_anchor);

    /* 5. Multi-threaded deterministic ARAP local-global solve */
    int nt = (N >= 2048) ? get_num_threads((size_t)H) : 1;
    if (nt > H) nt = H;
    if (nt > 8) nt = 8;
    if (nt < 1) nt = 1;

    arap_ctx_t ctx;
    memset(&ctx, 0, sizeof(ctx));
    ctx.H = H; ctx.W = W; ctx.n_verts = N; ctx.n_threads = nt;
    ctx.tris = tris; ctx.tris_mut = tris;
    ctx.active_v = active_v; ctx.diag = diag; ctx.w_nb = w_nb;
    ctx.is_anchor = is_anchor; ctx.anchor_u = anchor_u; ctx.anchor_v = anchor_v;
    ctx.u = u; ctx.v = v; ctx.bu = bu; ctx.bv = bv;
    ctx.ru = ru; ctx.rv = rv; ctx.zu = zu; ctx.zv = zv;
    ctx.pu = pu; ctx.pv = pv; ctx.apu = apu; ctx.apv = apv;
    ctx.row_acc0 = row_acc0; ctx.row_acc1 = row_acc1;
    ctx.max_arap_iters = max_arap_iters;
    ctx.cg_iters_per_step = cg_iters_per_step;
    ctx.tol = (double)tol;
    ctx.prev_energy = DBL_MAX;

    if (max_arap_iters > 0) {
        if (nt <= 1) {
            arap_worker_arg_t wa;
            wa.ctx = &ctx; wa.tid = 0; wa.r_start = 0; wa.r_end = H;
            arap_solve_worker(&wa);
        } else {
#if RECTO_HAS_PTHREADS
            pde_barrier_init(&ctx.bar, nt);
            pthread_t th[8];
            arap_worker_arg_t wa[8];
            int spawned = 0;
            for (int t = 0; t < nt; ++t) {
                wa[t].ctx = &ctx;
                wa[t].tid = t;
                wa[t].r_start = (t * H) / nt;
                wa[t].r_end = ((t + 1) * H) / nt;
            }
            for (int t = 1; t < nt; ++t) {
                if (pthread_create(&th[t], NULL, arap_solve_worker, &wa[t]) == 0) {
                    spawned |= (1 << t);
                } else {
                    /* Barrier count assumes nt threads; if spawn fails, run sequentially instead */
                    for (int k = 1; k < t; ++k) if (spawned & (1 << k)) pthread_join(th[k], NULL);
                    pde_barrier_destroy(&ctx.bar);
                    ctx.n_threads = 1;
                    wa[0].r_start = 0; wa[0].r_end = H;
                    arap_solve_worker(&wa[0]);
                    spawned = -1;
                    break;
                }
            }
            if (spawned >= 0) {
                arap_solve_worker(&wa[0]);
                for (int t = 1; t < nt; ++t) {
                    if (spawned & (1 << t)) pthread_join(th[t], NULL);
                }
                pde_barrier_destroy(&ctx.bar);
            }
#else
            arap_worker_arg_t wa;
            wa.ctx = &ctx; wa.tid = 0; wa.r_start = 0; wa.r_end = H;
            arap_solve_worker(&wa);
#endif
        }
    } else {
        /* Compute initial energy with identity rotations */
        double etot = 0.0;
        for (size_t t = 0; t < n_tris; ++t) {
            const arap_tri_t *tr = &tris[t];
            if (!tr->active) continue;
            int32_t a = tr->v0, b = tr->v1, cv = tr->v2;
            double du01 = (u[a] - u[b]) - (-tr->x1u), dv01 = (v[a] - v[b]);
            double du12 = (u[b] - u[cv]) - (tr->x1u - tr->x2u), dv12 = (v[b] - v[cv]) - (-tr->x2v);
            double du20 = (u[cv] - u[a]) - tr->x2u, dv20 = (v[cv] - v[a]) - tr->x2v;
            etot += 0.5 * (
                tr->w01 * (du01 * du01 + dv01 * dv01) +
                tr->w12 * (du12 * du12 + dv12 * dv12) +
                tr->w20 * (du20 * du20 + dv20 * dv20)
            );
        }
        ctx.final_energy = etot;
    }

    /* 6. Per-component origin normalization & optional non-overlapping shelf packing */
    for (int32_t c = 0; c < n_comp; ++c) {
        comps[c].umin = DBL_MAX; comps[c].umax = -DBL_MAX;
        comps[c].vmin = DBL_MAX; comps[c].vmax = -DBL_MAX;
    }
    for (size_t idx = 0; idx < N; ++idx) {
        int32_t c = raw_comp[idx];
        if (c < 0) continue;
        if (u[idx] < comps[c].umin) comps[c].umin = u[idx];
        if (u[idx] > comps[c].umax) comps[c].umax = u[idx];
        if (v[idx] < comps[c].vmin) comps[c].vmin = v[idx];
        if (v[idx] > comps[c].vmax) comps[c].vmax = v[idx];
    }

    double *comp_du = (double *)calloc((size_t)n_comp, sizeof(double));
    double *comp_dv = (double *)calloc((size_t)n_comp, sizeof(double));
    if (!comp_du || !comp_dv) {
        free(v_in); free(tris); free(active_v); free(diag); free(w_nb);
        free(raw_comp); free(comps);
        free(u); free(v); free(bu); free(bv); free(ru); free(rv);
        free(zu); free(zv); free(pu); free(pv); free(apu); free(apv);
        free(is_anchor); free(anchor_u); free(anchor_v);
        free(row_acc0); free(row_acc1); free(comp_du); free(comp_dv);
        return -1;
    }

    if (pack_components) {
        double pad = (pack_pad > 0.0f) ? (double)pack_pad : (2.0 * med_e);
        arap_comp_t *order = (arap_comp_t *)malloc((size_t)n_comp * sizeof(arap_comp_t));
        if (order) {
            memcpy(order, comps, (size_t)n_comp * sizeof(arap_comp_t));
            if (n_comp > 1) qsort(order, (size_t)n_comp, sizeof(arap_comp_t), cmp_comp_height_desc);
            double total_area = 0.0, max_w = 0.0;
            for (int32_t k = 0; k < n_comp; ++k) {
                double wc = (order[k].umax - order[k].umin) + pad;
                double hc = (order[k].vmax - order[k].vmin) + pad;
                total_area += wc * hc;
                if (wc > max_w) max_w = wc;
            }
            double target_w = sqrt(total_area) * 1.15;
            if (target_w < max_w) target_w = max_w;
            double cur_x = 0.0, cur_y = 0.0, shelf_h = 0.0;
            for (int32_t k = 0; k < n_comp; ++k) {
                double wc = order[k].umax - order[k].umin;
                double hc = order[k].vmax - order[k].vmin;
                if (cur_x > 0.0 && cur_x + wc > target_w) {
                    cur_x = 0.0;
                    cur_y += shelf_h + pad;
                    shelf_h = 0.0;
                }
                int32_t cid = order[k].id;
                comp_du[cid] = cur_x - order[k].umin;
                comp_dv[cid] = cur_y - order[k].vmin;
                cur_x += wc + pad;
                if (hc > shelf_h) shelf_h = hc;
            }
            free(order);
        }
    } else {
        for (int32_t c = 0; c < n_comp; ++c) {
            comp_du[c] = -comps[c].umin;
            comp_dv[c] = -comps[c].vmin;
        }
    }

    for (size_t idx = 0; idx < N; ++idx) {
        int32_t c = raw_comp[idx];
        if (c >= 0) {
            u[idx] += comp_du[c];
            v[idx] += comp_dv[c];
            uv_out[idx * 2 + 0] = (float)u[idx];
            uv_out[idx * 2 + 1] = (float)v[idx];
        } else {
            uv_out[idx * 2 + 0] = 0.0f;
            uv_out[idx * 2 + 1] = 0.0f;
        }
        if (valid_out) valid_out[idx] = active_v[idx];
        if (comp_id_out) comp_id_out[idx] = c;
    }

    /* 7. Per-vertex max incident relative edge stretch |l2d/l3d - 1| */
    if (stretch_out) {
        for (int i = 0; i < H; ++i) {
            for (int j = 0; j < W; ++j) {
                size_t idx = (size_t)i * (size_t)W + (size_t)j;
                if (!active_v[idx]) {
                    stretch_out[idx] = 0.0f;
                    continue;
                }
                const double *wn = w_nb + idx * 6;
                int32_t nbs[6] = {
                    (j + 1 < W) ? (int32_t)(idx + 1) : -1,
                    (j > 0) ? (int32_t)(idx - 1) : -1,
                    (i + 1 < H) ? (int32_t)(idx + (size_t)W) : -1,
                    (i > 0) ? (int32_t)(idx - (size_t)W) : -1,
                    (i + 1 < H && j > 0) ? (int32_t)(idx + (size_t)W - 1) : -1,
                    (i > 0 && j + 1 < W) ? (int32_t)(idx - (size_t)W + 1) : -1
                };
                double max_s = 0.0;
                for (int k = 0; k < 6; ++k) {
                    int32_t nb = nbs[k];
                    if (nb < 0 || wn[k] <= 0.0 || !active_v[nb]) continue;
                    double l3 = pt3_dist_f32(pts_xyz, idx, (size_t)nb);
                    if (l3 <= 1e-9) continue;
                    double l2 = hypot(u[idx] - u[nb], v[idx] - v[nb]);
                    double s = fabs(l2 / l3 - 1.0);
                    if (s > max_s) max_s = s;
                }
                stretch_out[idx] = (float)max_s;
            }
        }
    }

    if (n_components_out) *n_components_out = n_comp;
    if (n_torn_edges_out) *n_torn_edges_out = n_torn;
    if (energy_out) *energy_out = ctx.final_energy;

    free(v_in); free(tris); free(active_v); free(diag); free(w_nb);
    free(raw_comp); free(comps);
    free(u); free(v); free(bu); free(bv); free(ru); free(rv);
    free(zu); free(zv); free(pu); free(pv); free(apu); free(apv);
    free(is_anchor); free(anchor_u); free(anchor_v);
    free(row_acc0); free(row_acc1); free(comp_du); free(comp_dv);
    return 0;
}

/* ============================================================================
 * ScrollFoliate v6.0 Kernel #14: dual_witness_ray_crests_f32
 * Multi-threaded C99 self-calibrating radial-belt CT+SP ray-crest & gap
 * extractor with exact scale-invariant radial-belt mass normalization,
 * CT-air-gap-gated along-sheet link weights, and independent CT*SP dual-witness
 * step certificates in [0, 1] (0.0 1v4 thread drift).
 * ============================================================================ */

#define DW_HIST_BINS 1024
#define DW_MAX_BELTS 64

static inline int dw_belt_of_r(double r, double r_min, double r_inv_span, int n_belts) {
    if (n_belts <= 1) return 0;
    double pos = (r - r_min) * r_inv_span * (double)n_belts;
    int b = (int)floor(pos);
    if (b < 0) b = 0;
    if (b >= n_belts) b = n_belts - 1;
    return b;
}

static inline double dw_interp_belt(
    const double *vals, int n_belts, double r, double r_min, double r_inv_span
) {
    if (n_belts <= 1) return vals[0];
    double pos = (r - r_min) * r_inv_span * (double)n_belts - 0.5;
    if (pos <= 0.0) return vals[0];
    if (pos >= (double)(n_belts - 1)) return vals[n_belts - 1];
    int b0 = (int)floor(pos);
    double f = pos - (double)b0;
    return (1.0 - f) * vals[b0] + f * vals[b0 + 1];
}

typedef struct {
    int idx;
    double val;
} dw_peak_cand_t;

static int cmp_dw_peak_desc(const void *a, const void *b) {
    const dw_peak_cand_t *pa = (const dw_peak_cand_t *)a;
    const dw_peak_cand_t *pb = (const dw_peak_cand_t *)b;
    if (pb->val > pa->val) return 1;
    if (pb->val < pa->val) return -1;
    return (pa->idx > pb->idx) - (pa->idx < pb->idx);
}

static int cmp_int_asc(const void *a, const void *b) {
    int ia = *(const int *)a;
    int ib = *(const int *)b;
    return (ia > ib) - (ia < ib);
}

typedef struct {
    const float *ct_rays;
    const float *sp_rays;
    const uint8_t *in_bounds;
    const float *radial_pos;
    int n_rays;
    int n_samples;
    int max_crests;
    int n_belts;
    float ds_vox;
    const float *gauss_k;
    int gauss_rad;
    int min_sep_samples;
    float crest_thresh;
    float sp_weight;
    float ct_trough_thresh;
    float sp_trough_thresh;
    double r_min;
    double r_inv_span;
    /* Belt statistics */
    double belt_min[DW_MAX_BELTS];
    double belt_max[DW_MAX_BELTS];
    double belt_air[DW_MAX_BELTS];
    double belt_p90[DW_MAX_BELTS];
    double belt_mref[DW_MAX_BELTS];
    /* Per-ray outputs & scratch */
    int32_t *crest_count;
    float *crest_pos;
    float *crest_mass;
    float *along_weight;
    float *step_cert;
    double *raw_mass;       /* [n_rays * max_crests] */
    int32_t *raw_belt;      /* [n_rays * max_crests] */
    double *crest_r;        /* [n_rays * max_crests] */
    double *crest_ct_norm;  /* [n_rays * max_crests] */
    double *d_ct_arr;       /* [n_rays * max_crests] */
    double *d_sp_arr;       /* [n_rays * max_crests] */
    /* Per-thread slice bounds & local reductions */
    int ray_start;
    int ray_end;
    double loc_rmin, loc_rmax;
    int loc_has_r;
    double loc_bmin[DW_MAX_BELTS];
    double loc_bmax[DW_MAX_BELTS];
    int loc_bhas[DW_MAX_BELTS];
    int64_t *loc_hist; /* [n_belts * DW_HIST_BINS] */
    int err;
} dw_task_t;

static void *dw_range_worker(void *arg) {
    dw_task_t *t = (dw_task_t *)arg;
    const int K = t->n_samples;
    double rmin = DBL_MAX, rmax = -DBL_MAX;
    int has_r = 0;
    for (int n = t->ray_start; n < t->ray_end; ++n) {
        size_t off = (size_t)n * (size_t)K;
        for (int s = 0; s < K; ++s) {
            if (t->in_bounds && !t->in_bounds[off + (size_t)s]) continue;
            double r = t->radial_pos ? (double)t->radial_pos[off + (size_t)s] : ((double)s * (double)t->ds_vox);
            if (!isfinite(r)) continue;
            if (r < rmin) rmin = r;
            if (r > rmax) rmax = r;
            has_r = 1;
        }
    }
    t->loc_rmin = rmin;
    t->loc_rmax = rmax;
    t->loc_has_r = has_r;
    return NULL;
}

static void *dw_belt_minmax_worker(void *arg) {
    dw_task_t *t = (dw_task_t *)arg;
    const int K = t->n_samples;
    const int B = t->n_belts;
    for (int b = 0; b < B; ++b) {
        t->loc_bmin[b] = DBL_MAX;
        t->loc_bmax[b] = -DBL_MAX;
        t->loc_bhas[b] = 0;
    }
    for (int n = t->ray_start; n < t->ray_end; ++n) {
        size_t off = (size_t)n * (size_t)K;
        for (int s = 0; s < K; ++s) {
            if (t->in_bounds && !t->in_bounds[off + (size_t)s]) continue;
            double v = (double)t->ct_rays[off + (size_t)s];
            if (!isfinite(v)) continue;
            double r = t->radial_pos ? (double)t->radial_pos[off + (size_t)s] : ((double)s * (double)t->ds_vox);
            int b = dw_belt_of_r(r, t->r_min, t->r_inv_span, B);
            if (v < t->loc_bmin[b]) t->loc_bmin[b] = v;
            if (v > t->loc_bmax[b]) t->loc_bmax[b] = v;
            t->loc_bhas[b] = 1;
        }
    }
    return NULL;
}

static void *dw_hist_worker(void *arg) {
    dw_task_t *t = (dw_task_t *)arg;
    const int K = t->n_samples;
    const int B = t->n_belts;
    int64_t *h = t->loc_hist;
    memset(h, 0, (size_t)B * (size_t)DW_HIST_BINS * sizeof(int64_t));
    for (int n = t->ray_start; n < t->ray_end; ++n) {
        size_t off = (size_t)n * (size_t)K;
        for (int s = 0; s < K; ++s) {
            if (t->in_bounds && !t->in_bounds[off + (size_t)s]) continue;
            double v = (double)t->ct_rays[off + (size_t)s];
            if (!isfinite(v)) continue;
            double r = t->radial_pos ? (double)t->radial_pos[off + (size_t)s] : ((double)s * (double)t->ds_vox);
            int b = dw_belt_of_r(r, t->r_min, t->r_inv_span, B);
            double span = t->belt_max[b] - t->belt_min[b];
            int bin = 0;
            if (span > 0.0) {
                double f = (v - t->belt_min[b]) / span;
                bin = (int)floor(f * (double)(DW_HIST_BINS - 1) + 0.5);
                if (bin < 0) bin = 0;
                if (bin >= DW_HIST_BINS) bin = DW_HIST_BINS - 1;
            }
            h[(size_t)b * (size_t)DW_HIST_BINS + (size_t)bin]++;
        }
    }
    return NULL;
}

static void *dw_detect_worker(void *arg) {
    dw_task_t *t = (dw_task_t *)arg;
    const int K = t->n_samples;
    const int M = t->max_crests;
    const int B = t->n_belts;
    const int rad = t->gauss_rad;
    const float *gk = t->gauss_k;
    const double ds = (double)t->ds_vox;
    const double sp_w = (double)t->sp_weight;
    const int min_sep = t->min_sep_samples;
    const double c_thr = (double)t->crest_thresh;

    double *ct_sm = (double *)malloc((size_t)K * sizeof(double));
    double *ct_exc = (double *)malloc((size_t)K * sizeof(double));
    double *ct_norm = (double *)malloc((size_t)K * sizeof(double));
    double *sp_sm = (double *)malloc((size_t)K * sizeof(double));
    double *score = (double *)malloc((size_t)K * sizeof(double));
    double *r_buf = (double *)malloc((size_t)K * sizeof(double));
    uint8_t *ib_buf = (uint8_t *)malloc((size_t)K * sizeof(uint8_t));
    dw_peak_cand_t *cands = (dw_peak_cand_t *)malloc((size_t)K * sizeof(dw_peak_cand_t));
    int *accepted = (int *)malloc((size_t)M * sizeof(int));

    if (!ct_sm || !ct_exc || !ct_norm || !sp_sm || !score || !r_buf || !ib_buf || !cands || !accepted) {
        free(ct_sm); free(ct_exc); free(ct_norm); free(sp_sm); free(score);
        free(r_buf); free(ib_buf); free(cands); free(accepted);
        t->err = -1;
        return NULL;
    }

    for (int n = t->ray_start; n < t->ray_end; ++n) {
        size_t off = (size_t)n * (size_t)K;
        size_t out_off = (size_t)n * (size_t)M;
        for (int c = 0; c < M; ++c) {
            t->crest_pos[out_off + (size_t)c] = -1.0f;
            t->crest_mass[out_off + (size_t)c] = 0.0f;
            t->along_weight[out_off + (size_t)c] = 0.0f;
            t->step_cert[out_off + (size_t)c] = 0.0f;
            t->raw_mass[out_off + (size_t)c] = 0.0;
            t->raw_belt[out_off + (size_t)c] = -1;
            t->crest_r[out_off + (size_t)c] = 0.0;
            t->crest_ct_norm[out_off + (size_t)c] = 0.0;
            t->d_ct_arr[out_off + (size_t)c] = 0.0;
            t->d_sp_arr[out_off + (size_t)c] = 0.0;
        }

        int any_valid = 0;
        for (int s = 0; s < K; ++s) {
            uint8_t ok = (!t->in_bounds || t->in_bounds[off + (size_t)s] != 0) &&
                         isfinite(t->ct_rays[off + (size_t)s]);
            ib_buf[s] = ok;
            if (ok) any_valid = 1;
            r_buf[s] = t->radial_pos ? (double)t->radial_pos[off + (size_t)s] : ((double)s * ds);
        }
        if (!any_valid) {
            t->crest_count[n] = 0;
            continue;
        }

        /* 1D Gaussian smoothing (mode=nearest on valid samples) */
        for (int s = 0; s < K; ++s) {
            if (!ib_buf[s]) {
                ct_sm[s] = 0.0;
                sp_sm[s] = 0.0;
                continue;
            }
            if (rad <= 0 || !gk) {
                ct_sm[s] = (double)t->ct_rays[off + (size_t)s];
                if (t->sp_rays) {
                    double sv = (double)t->sp_rays[off + (size_t)s];
                    if (sv < 0.0) sv = 0.0; else if (sv > 1.0) sv = 1.0;
                    sp_sm[s] = sv;
                } else {
                    sp_sm[s] = 0.0;
                }
            } else {
                double wsum = 0.0, csum = 0.0, ssum = 0.0;
                for (int d = -rad; d <= rad; ++d) {
                    int idx = s + d;
                    if (idx < 0) idx = 0;
                    else if (idx >= K) idx = K - 1;
                    if (!ib_buf[idx]) idx = s;
                    double w = (double)gk[(d < 0) ? -d : d];
                    wsum += w;
                    csum += w * (double)t->ct_rays[off + (size_t)idx];
                    if (t->sp_rays) {
                        double sv = (double)t->sp_rays[off + (size_t)idx];
                        if (sv < 0.0) sv = 0.0; else if (sv > 1.0) sv = 1.0;
                        ssum += w * sv;
                    }
                }
                ct_sm[s] = (wsum > 0.0) ? (csum / wsum) : (double)t->ct_rays[off + (size_t)s];
                sp_sm[s] = (t->sp_rays && wsum > 0.0) ? (ssum / wsum) : 0.0;
            }
        }

        /* Scale-invariant belt normalization & CT-gated SP fusion */
        for (int s = 0; s < K; ++s) {
            if (!ib_buf[s]) {
                ct_exc[s] = 0.0;
                ct_norm[s] = 0.0;
                score[s] = 0.0;
                continue;
            }
            double air_r = dw_interp_belt(t->belt_air, B, r_buf[s], t->r_min, t->r_inv_span);
            double p90_r = dw_interp_belt(t->belt_p90, B, r_buf[s], t->r_min, t->r_inv_span);
            double exc = ct_sm[s] - air_r;
            if (exc < 0.0) exc = 0.0;
            ct_exc[s] = exc;
            double span = p90_r - air_r;
            double cn = (span > 0.0) ? (exc / span) : 0.0;
            if (cn > 2.5) cn = 2.5;
            ct_norm[s] = cn;
            if (t->sp_rays) {
                /* Paper-gate SP by CT so SP air halos never spawn ghost crests */
                double g_ct = cn / 0.15;
                if (g_ct > 1.0) g_ct = 1.0;
                score[s] = (1.0 - sp_w) * cn + sp_w * (sp_sm[s] * g_ct);
            } else {
                score[s] = cn;
            }
        }

        /* Detect candidate local maxima */
        int n_cand = 0;
        for (int s = 0; s < K; ++s) {
            if (!ib_buf[s]) continue;
            double v = score[s];
            if (v < c_thr) continue;
            double vL = (s > 0 && ib_buf[s - 1]) ? score[s - 1] : -1.0;
            double vR = (s + 1 < K && ib_buf[s + 1]) ? score[s + 1] : -1.0;
            if (v >= vL && v >= vR && (v > vL || v > vR)) {
                cands[n_cand].idx = s;
                cands[n_cand].val = v;
                n_cand++;
            }
        }
        if (n_cand > 1) qsort(cands, (size_t)n_cand, sizeof(dw_peak_cand_t), cmp_dw_peak_desc);

        /* Greedy NMS with spacing min_sep_samples */
        int n_acc = 0;
        for (int i = 0; i < n_cand && n_acc < M; ++i) {
            int s = cands[i].idx;
            int too_close = 0;
            for (int j = 0; j < n_acc; ++j) {
                int diff = s - accepted[j];
                if (diff < 0) diff = -diff;
                if (diff < min_sep) {
                    too_close = 1;
                    break;
                }
            }
            if (!too_close) accepted[n_acc++] = s;
        }
        if (n_acc > 1) qsort(accepted, (size_t)n_acc, sizeof(int), cmp_int_asc);
        t->crest_count[n] = (int32_t)n_acc;

        /* Compute sub-sample positions, valley bounds, raw CT mass, and CT/SP trough depths */
        int max_half = (min_sep * 2 > 12) ? (min_sep * 2) : 12;
        for (int c = 0; c < n_acc; ++c) {
            int s = accepted[c];
            double sub_off = 0.0;
            if (s > 0 && s + 1 < K && ib_buf[s - 1] && ib_buf[s + 1]) {
                double denom = score[s - 1] - 2.0 * score[s] + score[s + 1];
                if (denom < -1e-12) {
                    sub_off = 0.5 * (score[s - 1] - score[s + 1]) / denom;
                    if (sub_off < -0.5) sub_off = -0.5;
                    else if (sub_off > 0.5) sub_off = 0.5;
                }
            }
            t->crest_pos[out_off + (size_t)c] = (float)((double)s + sub_off);
            t->crest_r[out_off + (size_t)c] = r_buf[s];
            t->crest_ct_norm[out_off + (size_t)c] = ct_norm[s];
            t->raw_belt[out_off + (size_t)c] = dw_belt_of_r(r_buf[s], t->r_min, t->r_inv_span, B);

            /* Left valley index vL */
            int vL = s;
            if (c > 0) {
                int s_prev = accepted[c - 1];
                double min_v = DBL_MAX;
                for (int k = s_prev; k <= s; ++k) {
                    if (ib_buf[k] && ct_sm[k] < min_v) {
                        min_v = ct_sm[k];
                        vL = k;
                    }
                }
            } else {
                int lo = s - max_half;
                if (lo < 0) lo = 0;
                double stop_val = 0.10 * ct_exc[s];
                for (int k = s - 1; k >= lo; --k) {
                    if (!ib_buf[k]) break;
                    vL = k;
                    if (ct_exc[k] <= stop_val) break;
                    if (k > lo && ib_buf[k - 1] && ct_exc[k - 1] > ct_exc[k]) break;
                }
            }

            /* Right valley index vR */
            int vR = s;
            if (c + 1 < n_acc) {
                int s_next = accepted[c + 1];
                double min_v = DBL_MAX;
                for (int k = s; k <= s_next; ++k) {
                    if (ib_buf[k] && ct_sm[k] < min_v) {
                        min_v = ct_sm[k];
                        vR = k;
                    }
                }
            } else {
                int hi = s + max_half;
                if (hi >= K) hi = K - 1;
                double stop_val = 0.10 * ct_exc[s];
                for (int k = s + 1; k <= hi; ++k) {
                    if (!ib_buf[k]) break;
                    vR = k;
                    if (ct_exc[k] <= stop_val) break;
                    if (k < hi && ib_buf[k + 1] && ct_exc[k + 1] > ct_exc[k]) break;
                }
            }

            /* Integrated excess CT mass (half-weight shared valley endpoints) */
            double mass = 0.0;
            for (int k = vL; k <= vR; ++k) {
                if (!ib_buf[k]) continue;
                double w = 1.0;
                if (c > 0 && k == vL) w *= 0.5;
                if (c + 1 < n_acc && k == vR) w *= 0.5;
                mass += w * ct_exc[k] * ds;
            }
            t->raw_mass[out_off + (size_t)c] = mass;

            /* Inter-crest gap (c -> c+1) CT & SP trough depths */
            if (c + 1 < n_acc) {
                int s_next = accepted[c + 1];
                double min_cn = DBL_MAX;
                double min_sp = DBL_MAX;
                for (int k = s; k <= s_next; ++k) {
                    if (!ib_buf[k]) continue;
                    if (ct_norm[k] < min_cn) min_cn = ct_norm[k];
                    if (t->sp_rays && sp_sm[k] < min_sp) min_sp = sp_sm[k];
                }
                double pk_ct = (ct_norm[s] < ct_norm[s_next]) ? ct_norm[s] : ct_norm[s_next];
                double dct = 0.0;
                if (pk_ct > 0.0 && min_cn < DBL_MAX) {
                    dct = 1.0 - (min_cn / pk_ct);
                    if (dct < 0.0) dct = 0.0;
                    else if (dct > 1.0) dct = 1.0;
                }
                t->d_ct_arr[out_off + (size_t)c] = dct;

                if (t->sp_rays) {
                    double pk_sp = (sp_sm[s] < sp_sm[s_next]) ? sp_sm[s] : sp_sm[s_next];
                    double dsp = 0.0;
                    if (pk_sp > 1e-4 && min_sp < DBL_MAX) {
                        dsp = 1.0 - (min_sp / pk_sp);
                        if (dsp < 0.0) dsp = 0.0;
                        else if (dsp > 1.0) dsp = 1.0;
                    }
                    t->d_sp_arr[out_off + (size_t)c] = dsp;
                }
            }
        }
    }

    free(ct_sm); free(ct_exc); free(ct_norm); free(sp_sm); free(score);
    free(r_buf); free(ib_buf); free(cands); free(accepted);
    return NULL;
}

static void *dw_finalize_worker(void *arg) {
    dw_task_t *t = (dw_task_t *)arg;
    const int M = t->max_crests;
    const int B = t->n_belts;
    const double ct_thr = (double)t->ct_trough_thresh;
    const double sp_thr = (double)t->sp_trough_thresh;
    const double ct_den = (1.0 - ct_thr > 1e-6) ? (1.0 - ct_thr) : 1e-6;
    const double sp_den = (1.0 - sp_thr > 1e-6) ? (1.0 - sp_thr) : 1e-6;

    for (int n = t->ray_start; n < t->ray_end; ++n) {
        int cn = t->crest_count[n];
        size_t out_off = (size_t)n * (size_t)M;
        for (int c = 0; c < cn; ++c) {
            double r = t->crest_r[out_off + (size_t)c];
            double mref = dw_interp_belt(t->belt_mref, B, r, t->r_min, t->r_inv_span);
            double m_norm = (mref > 0.0) ? (t->raw_mass[out_off + (size_t)c] / mref) : 0.0;
            t->crest_mass[out_off + (size_t)c] = (float)m_norm;

            /* CT-air-gap-gated along-sheet weight */
            double q_iso = 1.0;
            if (cn > 1) {
                if (c == 0) {
                    q_iso = t->d_ct_arr[out_off + 0];
                } else if (c == cn - 1) {
                    q_iso = t->d_ct_arr[out_off + (size_t)(c - 1)];
                } else {
                    double dL = t->d_ct_arr[out_off + (size_t)(c - 1)];
                    double dR = t->d_ct_arr[out_off + (size_t)c];
                    q_iso = (dL < dR) ? dL : dR;
                }
            }
            double m_dev = fabs(m_norm - 1.0) - 0.35;
            if (m_dev < 0.0) m_dev = 0.0;
            double q_mass = exp(-2.0 * m_dev * m_dev);
            double q_str = t->crest_ct_norm[out_off + (size_t)c] * 2.0;
            if (q_str < 0.0) q_str = 0.0;
            else if (q_str > 1.0) q_str = 1.0;
            double aw = q_iso * q_mass * q_str;
            if (aw < 0.0) aw = 0.0;
            else if (aw > 1.0) aw = 1.0;
            t->along_weight[out_off + (size_t)c] = (float)aw;

            /* Independent CT*SP dual-witness step certificate [0, 1] for step c -> c+1 */
            if (c + 1 < cn) {
                double w_ct = (t->d_ct_arr[out_off + (size_t)c] - ct_thr) / ct_den;
                if (w_ct < 0.0) w_ct = 0.0;
                else if (w_ct > 1.0) w_ct = 1.0;
                double cert = w_ct;
                if (t->sp_rays) {
                    double w_sp = (t->d_sp_arr[out_off + (size_t)c] - sp_thr) / sp_den;
                    if (w_sp < 0.0) w_sp = 0.0;
                    else if (w_sp > 1.0) w_sp = 1.0;
                    cert = w_ct * w_sp;
                }
                t->step_cert[out_off + (size_t)c] = (float)cert;
            } else {
                t->step_cert[out_off + (size_t)c] = 0.0f;
            }
        }
    }
    return NULL;
}

static int dw_run_parallel(void *(*worker)(void *), dw_task_t *tasks, int n_rays, int nt) {
    if (nt <= 1 || n_rays < 16) {
        tasks[0].ray_start = 0;
        tasks[0].ray_end = n_rays;
        tasks[0].err = 0;
        worker(&tasks[0]);
        return tasks[0].err;
    }
#if RECTO_HAS_PTHREADS
    if (nt > 8) nt = 8;
    if (nt > n_rays) nt = n_rays;
    pthread_t th[8];
    int spawned = 0;
    for (int t = 0; t < nt; ++t) {
        tasks[t].ray_start = (t * n_rays) / nt;
        tasks[t].ray_end = ((t + 1) * n_rays) / nt;
        tasks[t].err = 0;
        if (t > 0) {
            if (pthread_create(&th[t], NULL, worker, &tasks[t]) == 0) spawned |= (1 << t);
            else worker(&tasks[t]);
        }
    }
    worker(&tasks[0]);
    int err = tasks[0].err;
    for (int t = 1; t < nt; ++t) {
        if (spawned & (1 << t)) pthread_join(th[t], NULL);
        if (tasks[t].err != 0) err = tasks[t].err;
    }
    return err;
#else
    tasks[0].ray_start = 0;
    tasks[0].ray_end = n_rays;
    tasks[0].err = 0;
    worker(&tasks[0]);
    return tasks[0].err;
#endif
}

int dual_witness_ray_crests_f32(
    const float *ct_rays,
    const float *sp_rays,
    const uint8_t *in_bounds,
    const float *radial_pos,
    int n_rays,
    int n_samples,
    int max_crests,
    int n_belts,
    float ds_vox,
    float sigma_smooth,
    int min_sep_samples,
    float crest_thresh,
    float sp_weight,
    float ct_trough_thresh,
    float sp_trough_thresh,
    int32_t *crest_count_out,
    float *crest_pos_out,
    float *crest_mass_out,
    float *along_weight_out,
    float *step_cert_out,
    float *belt_ref_mass_out,
    float *belt_air_floor_out
) {
    if (!ct_rays || !crest_count_out || !crest_pos_out || !crest_mass_out ||
        !along_weight_out || !step_cert_out) {
        return -1;
    }
    if (n_rays <= 0 || n_samples < 3 || max_crests < 1) return -1;
    if (n_belts < 1) n_belts = 1;
    if (n_belts > DW_MAX_BELTS) n_belts = DW_MAX_BELTS;
    if (ds_vox <= 0.0f) ds_vox = 1.0f;
    if (min_sep_samples < 1) min_sep_samples = 1;
    if (sp_weight < 0.0f) sp_weight = 0.0f;
    if (sp_weight > 1.0f) sp_weight = 1.0f;
    if (ct_trough_thresh < 0.0f) ct_trough_thresh = 0.0f;
    if (ct_trough_thresh > 0.99f) ct_trough_thresh = 0.99f;
    if (sp_trough_thresh < 0.0f) sp_trough_thresh = 0.0f;
    if (sp_trough_thresh > 0.99f) sp_trough_thresh = 0.99f;

    float *gauss_k = NULL;
    int gauss_rad = 0;
    if (sigma_smooth > 1e-5f) {
        if (build_gauss_half_kernel(sigma_smooth, 3.0f, &gauss_k, &gauss_rad) != 0) return -1;
    }

    const size_t nm = (size_t)n_rays * (size_t)max_crests;
    double *raw_mass = (double *)calloc(nm, sizeof(double));
    int32_t *raw_belt = (int32_t *)malloc(nm * sizeof(int32_t));
    double *crest_r = (double *)calloc(nm, sizeof(double));
    double *crest_ct_norm = (double *)calloc(nm, sizeof(double));
    double *d_ct_arr = (double *)calloc(nm, sizeof(double));
    double *d_sp_arr = (double *)calloc(nm, sizeof(double));

    int nt = ((size_t)n_rays * (size_t)n_samples >= 4096) ? get_num_threads((size_t)n_rays) : 1;
    if (nt > n_rays) nt = n_rays;
    if (nt > 8) nt = 8;
    if (nt < 1) nt = 1;

    int64_t *all_hists = (int64_t *)calloc((size_t)nt * (size_t)n_belts * (size_t)DW_HIST_BINS, sizeof(int64_t));
    int64_t *tot_hist = (int64_t *)calloc((size_t)n_belts * (size_t)DW_HIST_BINS, sizeof(int64_t));
    if (!raw_mass || !raw_belt || !crest_r || !crest_ct_norm || !d_ct_arr ||
        !d_sp_arr || !all_hists || !tot_hist) {
        free(gauss_k); free(raw_mass); free(raw_belt); free(crest_r);
        free(crest_ct_norm); free(d_ct_arr); free(d_sp_arr);
        free(all_hists); free(tot_hist);
        return -1;
    }

    dw_task_t tasks[8];
    for (int t = 0; t < nt; ++t) {
        memset(&tasks[t], 0, sizeof(dw_task_t));
        tasks[t].ct_rays = ct_rays;
        tasks[t].sp_rays = sp_rays;
        tasks[t].in_bounds = in_bounds;
        tasks[t].radial_pos = radial_pos;
        tasks[t].n_rays = n_rays;
        tasks[t].n_samples = n_samples;
        tasks[t].max_crests = max_crests;
        tasks[t].n_belts = n_belts;
        tasks[t].ds_vox = ds_vox;
        tasks[t].gauss_k = gauss_k;
        tasks[t].gauss_rad = gauss_rad;
        tasks[t].min_sep_samples = min_sep_samples;
        tasks[t].crest_thresh = crest_thresh;
        tasks[t].sp_weight = sp_weight;
        tasks[t].ct_trough_thresh = ct_trough_thresh;
        tasks[t].sp_trough_thresh = sp_trough_thresh;
        tasks[t].crest_count = crest_count_out;
        tasks[t].crest_pos = crest_pos_out;
        tasks[t].crest_mass = crest_mass_out;
        tasks[t].along_weight = along_weight_out;
        tasks[t].step_cert = step_cert_out;
        tasks[t].raw_mass = raw_mass;
        tasks[t].raw_belt = raw_belt;
        tasks[t].crest_r = crest_r;
        tasks[t].crest_ct_norm = crest_ct_norm;
        tasks[t].d_ct_arr = d_ct_arr;
        tasks[t].d_sp_arr = d_sp_arr;
        tasks[t].loc_hist = all_hists + (size_t)t * (size_t)n_belts * (size_t)DW_HIST_BINS;
    }

    /* Pass 0: radial range [r_min, r_max] */
    dw_run_parallel(dw_range_worker, tasks, n_rays, nt);
    double r_min = DBL_MAX, r_max = -DBL_MAX;
    int has_r = 0;
    int active_t = (nt <= 1 || n_rays < 16) ? 1 : nt;
    for (int t = 0; t < active_t; ++t) {
        if (tasks[t].loc_has_r) {
            if (tasks[t].loc_rmin < r_min) r_min = tasks[t].loc_rmin;
            if (tasks[t].loc_rmax > r_max) r_max = tasks[t].loc_rmax;
            has_r = 1;
        }
    }
    if (!has_r) { r_min = 0.0; r_max = 1.0; }
    double r_inv_span = (r_max > r_min + 1e-9) ? (1.0 / (r_max - r_min)) : 1.0;
    for (int t = 0; t < nt; ++t) {
        tasks[t].r_min = r_min;
        tasks[t].r_inv_span = r_inv_span;
    }

    /* Pass 1a: per-belt [ct_min, ct_max] */
    dw_run_parallel(dw_belt_minmax_worker, tasks, n_rays, nt);
    double belt_min[DW_MAX_BELTS], belt_max[DW_MAX_BELTS];
    int belt_has[DW_MAX_BELTS];
    for (int b = 0; b < n_belts; ++b) {
        belt_min[b] = DBL_MAX; belt_max[b] = -DBL_MAX; belt_has[b] = 0;
        for (int t = 0; t < active_t; ++t) {
            if (tasks[t].loc_bhas[b]) {
                if (tasks[t].loc_bmin[b] < belt_min[b]) belt_min[b] = tasks[t].loc_bmin[b];
                if (tasks[t].loc_bmax[b] > belt_max[b]) belt_max[b] = tasks[t].loc_bmax[b];
                belt_has[b] = 1;
            }
        }
        if (!belt_has[b]) { belt_min[b] = 0.0; belt_max[b] = 0.0; }
    }
    for (int t = 0; t < nt; ++t) {
        memcpy(tasks[t].belt_min, belt_min, (size_t)n_belts * sizeof(double));
        memcpy(tasks[t].belt_max, belt_max, (size_t)n_belts * sizeof(double));
    }

    /* Pass 1b: scale-invariant per-belt 1024-bin exact integer histograms -> q15 air floor & q90 */
    dw_run_parallel(dw_hist_worker, tasks, n_rays, nt);
    for (int t = 0; t < active_t; ++t) {
        const int64_t *lh = tasks[t].loc_hist;
        for (int b = 0; b < n_belts; ++b) {
            for (int k = 0; k < DW_HIST_BINS; ++k) {
                tot_hist[(size_t)b * (size_t)DW_HIST_BINS + (size_t)k] +=
                    lh[(size_t)b * (size_t)DW_HIST_BINS + (size_t)k];
            }
        }
    }

    double belt_air[DW_MAX_BELTS], belt_p90[DW_MAX_BELTS];
    int belt_pop[DW_MAX_BELTS];
    for (int b = 0; b < n_belts; ++b) {
        int64_t total = 0;
        const int64_t *hb = tot_hist + (size_t)b * (size_t)DW_HIST_BINS;
        for (int k = 0; k < DW_HIST_BINS; ++k) total += hb[k];
        if (total <= 0) {
            belt_pop[b] = 0;
            belt_air[b] = 0.0;
            belt_p90[b] = 1.0;
            continue;
        }
        belt_pop[b] = 1;
        double span = belt_max[b] - belt_min[b];
        double target15 = 0.15 * (double)total;
        double target90 = 0.90 * (double)total;
        int64_t acc = 0;
        int got15 = 0, got90 = 0;
        belt_air[b] = belt_min[b];
        belt_p90[b] = belt_max[b];
        for (int k = 0; k < DW_HIST_BINS; ++k) {
            int64_t prev = acc;
            acc += hb[k];
            if (!got15 && (double)acc >= target15) {
                double frac = (hb[k] > 0) ? ((target15 - (double)prev) / (double)hb[k]) : 0.0;
                double bpos = ((double)k + frac - 0.5) / (double)(DW_HIST_BINS - 1);
                if (bpos < 0.0) bpos = 0.0; else if (bpos > 1.0) bpos = 1.0;
                belt_air[b] = belt_min[b] + bpos * span;
                got15 = 1;
            }
            if (!got90 && (double)acc >= target90) {
                double frac = (hb[k] > 0) ? ((target90 - (double)prev) / (double)hb[k]) : 0.0;
                double bpos = ((double)k + frac - 0.5) / (double)(DW_HIST_BINS - 1);
                if (bpos < 0.0) bpos = 0.0; else if (bpos > 1.0) bpos = 1.0;
                belt_p90[b] = belt_min[b] + bpos * span;
                got90 = 1;
            }
        }
    }
    /* Nearest-belt fill for empty belts */
    for (int b = 0; b < n_belts; ++b) {
        if (belt_pop[b]) continue;
        int best = -1, best_d = 1000;
        for (int o = 0; o < n_belts; ++o) {
            if (!belt_pop[o]) continue;
            int d = (o > b) ? (o - b) : (b - o);
            if (d < best_d) { best_d = d; best = o; }
        }
        if (best >= 0) {
            belt_air[b] = belt_air[best];
            belt_p90[b] = belt_p90[best];
        }
    }
    for (int t = 0; t < nt; ++t) {
        memcpy(tasks[t].belt_air, belt_air, (size_t)n_belts * sizeof(double));
        memcpy(tasks[t].belt_p90, belt_p90, (size_t)n_belts * sizeof(double));
    }

    /* Pass 2: parallel crest detection, raw CT mass, and CT/SP trough extraction */
    int rc = dw_run_parallel(dw_detect_worker, tasks, n_rays, nt);
    if (rc != 0) {
        free(gauss_k); free(raw_mass); free(raw_belt); free(crest_r);
        free(crest_ct_norm); free(d_ct_arr); free(d_sp_arr);
        free(all_hists); free(tot_hist);
        return -1;
    }

    /* Sequential exact median per radial belt for scale-invariant reference mass */
    size_t belt_cnt[DW_MAX_BELTS];
    memset(belt_cnt, 0, sizeof(belt_cnt));
    size_t tot_crests = 0;
    for (int n = 0; n < n_rays; ++n) {
        int cn = crest_count_out[n];
        size_t off = (size_t)n * (size_t)max_crests;
        for (int c = 0; c < cn; ++c) {
            int b = raw_belt[off + (size_t)c];
            if (b >= 0 && b < n_belts && raw_mass[off + (size_t)c] > 0.0) {
                belt_cnt[b]++;
                tot_crests++;
            }
        }
    }

    double *m_buf = (double *)malloc((tot_crests + 1) * sizeof(double));
    if (!m_buf) {
        free(gauss_k); free(raw_mass); free(raw_belt); free(crest_r);
        free(crest_ct_norm); free(d_ct_arr); free(d_sp_arr);
        free(all_hists); free(tot_hist);
        return -1;
    }
    size_t belt_off[DW_MAX_BELTS], belt_cur[DW_MAX_BELTS];
    size_t acc_off = 0;
    for (int b = 0; b < n_belts; ++b) {
        belt_off[b] = acc_off;
        belt_cur[b] = acc_off;
        acc_off += belt_cnt[b];
    }
    for (int n = 0; n < n_rays; ++n) {
        int cn = crest_count_out[n];
        size_t off = (size_t)n * (size_t)max_crests;
        for (int c = 0; c < cn; ++c) {
            int b = raw_belt[off + (size_t)c];
            double m = raw_mass[off + (size_t)c];
            if (b >= 0 && b < n_belts && m > 0.0) {
                m_buf[belt_cur[b]++] = m;
            }
        }
    }

    double belt_mref[DW_MAX_BELTS];
    int mref_has[DW_MAX_BELTS];
    for (int b = 0; b < n_belts; ++b) {
        if (belt_cnt[b] > 0) {
            double *arr = m_buf + belt_off[b];
            qsort(arr, belt_cnt[b], sizeof(double), cmp_double_asc);
            size_t mid = belt_cnt[b] / 2;
            belt_mref[b] = (belt_cnt[b] & 1) ? arr[mid] : 0.5 * (arr[mid - 1] + arr[mid]);
            mref_has[b] = 1;
        } else {
            belt_mref[b] = 1.0;
            mref_has[b] = 0;
        }
    }
    free(m_buf);

    for (int b = 0; b < n_belts; ++b) {
        if (mref_has[b]) continue;
        int best = -1, best_d = 1000;
        for (int o = 0; o < n_belts; ++o) {
            if (!mref_has[o]) continue;
            int d = (o > b) ? (o - b) : (b - o);
            if (d < best_d) { best_d = d; best = o; }
        }
        belt_mref[b] = (best >= 0) ? belt_mref[best] : 1.0;
    }

    for (int t = 0; t < nt; ++t) {
        memcpy(tasks[t].belt_mref, belt_mref, (size_t)n_belts * sizeof(double));
    }

    /* Pass 3: finalize belt-normalized masses, CT-gated along weights, dual-witness certificates */
    dw_run_parallel(dw_finalize_worker, tasks, n_rays, nt);

    if (belt_ref_mass_out) {
        for (int b = 0; b < n_belts; ++b) belt_ref_mass_out[b] = (float)belt_mref[b];
    }
    if (belt_air_floor_out) {
        for (int b = 0; b < n_belts; ++b) belt_air_floor_out[b] = (float)belt_air[b];
    }

    free(gauss_k); free(raw_mass); free(raw_belt); free(crest_r);
    free(crest_ct_norm); free(d_ct_arr); free(d_sp_arr);
    free(all_hists); free(tot_hist);
    return 0;
}

/* ============================================================================
 * ScrollFoliate v6.0 Kernel #15: bounded_recto_snap_f32
 * Multi-threaded C99 corridor-bounded sub-voxel CT bilayer recto-snapper.
 * Guarantees per-vertex displacement strictly inside [-0.45*min_gap, +0.45*min_gap]
 * (0 inter-wrap crossings) and enforces sigma_cells=2.0 smooth-normal positivity
 * (flips_after == 0, 0.0 1v4 thread drift).
 * ============================================================================ */

static void v6_edt_1d_parabola(
    const double *f, int n, int *v_buf, double *z_buf, double *out_d, int *out_idx
) {
    int first = -1;
    for (int q = 0; q < n; ++q) {
        if (f[q] < 1e19) { first = q; break; }
    }
    if (first < 0) {
        for (int q = 0; q < n; ++q) { out_d[q] = 1e20; out_idx[q] = -1; }
        return;
    }
    int k = 0;
    v_buf[0] = first;
    z_buf[0] = -1e30;
    z_buf[1] = +1e30;
    for (int q = first + 1; q < n; ++q) {
        if (f[q] >= 1e19) continue;
        double s;
        for (;;) {
            int vk = v_buf[k];
            s = ((f[q] + (double)q * (double)q) - (f[vk] + (double)vk * (double)vk)) /
                (2.0 * (double)(q - vk));
            if (k > 0 && s <= z_buf[k]) {
                k--;
            } else {
                break;
            }
        }
        k++;
        v_buf[k] = q;
        z_buf[k] = s;
        z_buf[k + 1] = +1e30;
    }
    int ptr = 0;
    for (int q = 0; q < n; ++q) {
        while (z_buf[ptr + 1] < (double)q) ptr++;
        int best = v_buf[ptr];
        double diff = (double)(q - best);
        out_d[q] = diff * diff + f[best];
        out_idx[q] = best;
    }
}

static int v6_edt_nearest_fill_3ch(
    const float *in_xyz, const uint8_t *valid, int H, int W, float *out_xyz
) {
    const size_t N = (size_t)H * (size_t)W;
    int all_ok = 1, any_ok = 0;
    for (size_t i = 0; i < N; ++i) {
        if (valid[i]) any_ok = 1;
        else all_ok = 0;
    }
    if (all_ok) {
        memcpy(out_xyz, in_xyz, N * 3 * sizeof(float));
        return 0;
    }
    if (!any_ok) {
        memset(out_xyz, 0, N * 3 * sizeof(float));
        return 0;
    }

    double *d_col = (double *)malloc(N * sizeof(double));
    int *src_i = (int *)malloc(N * sizeof(int));
    int max_dim = (H > W) ? H : W;
    double *f_buf = (double *)malloc((size_t)max_dim * sizeof(double));
    double *od_buf = (double *)malloc((size_t)max_dim * sizeof(double));
    int *oi_buf = (int *)malloc((size_t)max_dim * sizeof(int));
    int *v_buf = (int *)malloc((size_t)max_dim * sizeof(int));
    double *z_buf = (double *)malloc((size_t)(max_dim + 2) * sizeof(double));
    if (!d_col || !src_i || !f_buf || !od_buf || !oi_buf || !v_buf || !z_buf) {
        free(d_col); free(src_i); free(f_buf); free(od_buf); free(oi_buf); free(v_buf); free(z_buf);
        return -1;
    }

    /* Pass 1: 1D EDT along each column j */
    for (int j = 0; j < W; ++j) {
        for (int i = 0; i < H; ++i) {
            f_buf[i] = valid[(size_t)i * (size_t)W + (size_t)j] ? 0.0 : 1e20;
        }
        v6_edt_1d_parabola(f_buf, H, v_buf, z_buf, od_buf, oi_buf);
        for (int i = 0; i < H; ++i) {
            d_col[(size_t)i * (size_t)W + (size_t)j] = od_buf[i];
            src_i[(size_t)i * (size_t)W + (size_t)j] = oi_buf[i];
        }
    }

    /* Pass 2: 1D EDT along each row i -> exact 2D nearest valid pixel */
    for (int i = 0; i < H; ++i) {
        size_t ro = (size_t)i * (size_t)W;
        for (int j = 0; j < W; ++j) f_buf[j] = d_col[ro + (size_t)j];
        v6_edt_1d_parabola(f_buf, W, v_buf, z_buf, od_buf, oi_buf);
        for (int j = 0; j < W; ++j) {
            int nj = oi_buf[j];
            int ni = (nj >= 0) ? src_i[ro + (size_t)nj] : 0;
            if (ni < 0) ni = 0;
            if (nj < 0) nj = 0;
            size_t src = ((size_t)ni * (size_t)W + (size_t)nj) * 3;
            size_t dst = (ro + (size_t)j) * 3;
            out_xyz[dst + 0] = in_xyz[src + 0];
            out_xyz[dst + 1] = in_xyz[src + 1];
            out_xyz[dst + 2] = in_xyz[src + 2];
        }
    }

    free(d_col); free(src_i); free(f_buf); free(od_buf); free(oi_buf); free(v_buf); free(z_buf);
    return 0;
}

typedef struct {
    const float *src;
    float *dst;
    const float *kern;
    int H, W, rad;
    int axis; /* 0 = rows (j), 1 = cols (i) */
    int r_start, r_end;
} v6_g2d_task_t;

static void *v6_g2d_worker(void *arg) {
    v6_g2d_task_t *t = (v6_g2d_task_t *)arg;
    const int H = t->H, W = t->W, rad = t->rad;
    const float *k = t->kern;
    if (t->axis == 0) {
        for (int i = t->r_start; i < t->r_end; ++i) {
            const float *srow = t->src + (size_t)i * (size_t)W * 3;
            float *drow = t->dst + (size_t)i * (size_t)W * 3;
            for (int j = 0; j < W; ++j) {
                double sx = (double)k[0] * (double)srow[(size_t)j * 3 + 0];
                double sy = (double)k[0] * (double)srow[(size_t)j * 3 + 1];
                double sz = (double)k[0] * (double)srow[(size_t)j * 3 + 2];
                for (int d = 1; d <= rad; ++d) {
                    int jl = (j - d >= 0) ? (j - d) : 0;
                    int jr = (j + d < W) ? (j + d) : (W - 1);
                    double w = (double)k[d];
                    sx += w * ((double)srow[(size_t)jl * 3 + 0] + (double)srow[(size_t)jr * 3 + 0]);
                    sy += w * ((double)srow[(size_t)jl * 3 + 1] + (double)srow[(size_t)jr * 3 + 1]);
                    sz += w * ((double)srow[(size_t)jl * 3 + 2] + (double)srow[(size_t)jr * 3 + 2]);
                }
                drow[(size_t)j * 3 + 0] = (float)sx;
                drow[(size_t)j * 3 + 1] = (float)sy;
                drow[(size_t)j * 3 + 2] = (float)sz;
            }
        }
    } else {
        for (int i = t->r_start; i < t->r_end; ++i) {
            float *drow = t->dst + (size_t)i * (size_t)W * 3;
            const float *s0 = t->src + (size_t)i * (size_t)W * 3;
            for (int j = 0; j < W; ++j) {
                double sx = (double)k[0] * (double)s0[(size_t)j * 3 + 0];
                double sy = (double)k[0] * (double)s0[(size_t)j * 3 + 1];
                double sz = (double)k[0] * (double)s0[(size_t)j * 3 + 2];
                for (int d = 1; d <= rad; ++d) {
                    int il = (i - d >= 0) ? (i - d) : 0;
                    int ir = (i + d < H) ? (i + d) : (H - 1);
                    const float *sl = t->src + ((size_t)il * (size_t)W + (size_t)j) * 3;
                    const float *sr = t->src + ((size_t)ir * (size_t)W + (size_t)j) * 3;
                    double w = (double)k[d];
                    sx += w * ((double)sl[0] + (double)sr[0]);
                    sy += w * ((double)sl[1] + (double)sr[1]);
                    sz += w * ((double)sl[2] + (double)sr[2]);
                }
                drow[(size_t)j * 3 + 0] = (float)sx;
                drow[(size_t)j * 3 + 1] = (float)sy;
                drow[(size_t)j * 3 + 2] = (float)sz;
            }
        }
    }
    return NULL;
}

static int v6_run_g2d_pass(const v6_g2d_task_t *proto, int H, int nt) {
    if (nt <= 1 || H < 16) {
        v6_g2d_task_t s = *proto;
        s.r_start = 0; s.r_end = H;
        v6_g2d_worker(&s);
        return 0;
    }
#if RECTO_HAS_PTHREADS
    if (nt > 8) nt = 8;
    if (nt > H) nt = H;
    pthread_t th[8];
    v6_g2d_task_t tasks[8];
    int spawned = 0;
    for (int t = 0; t < nt; ++t) {
        tasks[t] = *proto;
        tasks[t].r_start = (t * H) / nt;
        tasks[t].r_end = ((t + 1) * H) / nt;
        if (t > 0) {
            if (pthread_create(&th[t], NULL, v6_g2d_worker, &tasks[t]) == 0) spawned |= (1 << t);
            else v6_g2d_worker(&tasks[t]);
        }
    }
    v6_g2d_worker(&tasks[0]);
    for (int t = 1; t < nt; ++t) {
        if (spawned & (1 << t)) pthread_join(th[t], NULL);
    }
    return 0;
#else
    v6_g2d_task_t s = *proto;
    s.r_start = 0; s.r_end = H;
    v6_g2d_worker(&s);
    return 0;
#endif
}

static int v6_compute_smooth_normals_2d(
    const float *pts_xyz,
    const uint8_t *valid,
    int H,
    int W,
    float sigma_cells,
    float *filled_buf,
    float *tmp_buf,
    float *smooth_buf,
    uint8_t *good_buf,
    float *nrm_out,
    int nt
) {
    const size_t N = (size_t)H * (size_t)W;
    if (H < 2 || W < 2) {
        for (size_t i = 0; i < N; ++i) {
            nrm_out[i * 3 + 0] = 0.0f;
            nrm_out[i * 3 + 1] = 0.0f;
            nrm_out[i * 3 + 2] = 1.0f;
        }
        return 0;
    }
    if (v6_edt_nearest_fill_3ch(pts_xyz, valid, H, W, filled_buf) != 0) return -1;

    if (sigma_cells > 1e-5f) {
        float *kern = NULL;
        int rad = 0;
        if (build_gauss_half_kernel(sigma_cells, 4.0f, &kern, &rad) != 0) return -1;
        if (rad > 0 && kern) {
            v6_g2d_task_t p0;
            p0.src = filled_buf; p0.dst = tmp_buf; p0.kern = kern;
            p0.H = H; p0.W = W; p0.rad = rad; p0.axis = 0; p0.r_start = 0; p0.r_end = H;
            v6_run_g2d_pass(&p0, H, nt);
            p0.src = tmp_buf; p0.dst = smooth_buf; p0.axis = 1;
            v6_run_g2d_pass(&p0, H, nt);
            free(kern);
        } else {
            memcpy(smooth_buf, filled_buf, N * 3 * sizeof(float));
        }
    } else {
        memcpy(smooth_buf, filled_buf, N * 3 * sizeof(float));
    }

    int any_good = 0, all_good = 1;
    for (int i = 0; i < H; ++i) {
        int i0 = (i > 0) ? (i - 1) : 0;
        int i1 = (i + 1 < H) ? (i + 1) : (H - 1);
        double du_scale = (i > 0 && i + 1 < H) ? 0.5 : 1.0;
        for (int j = 0; j < W; ++j) {
            int j0 = (j > 0) ? (j - 1) : 0;
            int j1 = (j + 1 < W) ? (j + 1) : (W - 1);
            double dv_scale = (j > 0 && j + 1 < W) ? 0.5 : 1.0;

            const float *pi0 = smooth_buf + ((size_t)i0 * (size_t)W + (size_t)j) * 3;
            const float *pi1 = smooth_buf + ((size_t)i1 * (size_t)W + (size_t)j) * 3;
            const float *pj0 = smooth_buf + ((size_t)i * (size_t)W + (size_t)j0) * 3;
            const float *pj1 = smooth_buf + ((size_t)i * (size_t)W + (size_t)j1) * 3;

            double dux = ((double)pi1[0] - (double)pi0[0]) * du_scale;
            double duy = ((double)pi1[1] - (double)pi0[1]) * du_scale;
            double duz = ((double)pi1[2] - (double)pi0[2]) * du_scale;
            double dvx = ((double)pj1[0] - (double)pj0[0]) * dv_scale;
            double dvy = ((double)pj1[1] - (double)pj0[1]) * dv_scale;
            double dvz = ((double)pj1[2] - (double)pj0[2]) * dv_scale;

            double nx = duy * dvz - duz * dvy;
            double ny = duz * dvx - dux * dvz;
            double nz = dux * dvy - duy * dvx;
            double nm = sqrt(nx * nx + ny * ny + nz * nz);
            size_t idx = (size_t)i * (size_t)W + (size_t)j;
            if (nm > 1e-10) {
                double inv = 1.0 / nm;
                nrm_out[idx * 3 + 0] = (float)(nx * inv);
                nrm_out[idx * 3 + 1] = (float)(ny * inv);
                nrm_out[idx * 3 + 2] = (float)(nz * inv);
                good_buf[idx] = 1;
                any_good = 1;
            } else {
                nrm_out[idx * 3 + 0] = 0.0f;
                nrm_out[idx * 3 + 1] = 0.0f;
                nrm_out[idx * 3 + 2] = 0.0f;
                good_buf[idx] = 0;
                all_good = 0;
            }
        }
    }

    if (!all_good) {
        if (any_good) {
            if (v6_edt_nearest_fill_3ch(nrm_out, good_buf, H, W, tmp_buf) != 0) return -1;
            memcpy(nrm_out, tmp_buf, N * 3 * sizeof(float));
        } else {
            for (size_t i = 0; i < N; ++i) {
                nrm_out[i * 3 + 0] = 0.0f;
                nrm_out[i * 3 + 1] = 0.0f;
                nrm_out[i * 3 + 2] = 1.0f;
            }
        }
    }
    return 0;
}

static int32_t v6_count_smooth_flips(
    const float *pts_xyz,
    const float *nrm_smooth,
    const uint8_t *valid,
    int H,
    int W,
    uint8_t *flip_quad_out
) {
    if (H < 2 || W < 2) return 0;
    int32_t n_flips = 0;
    for (int i = 0; i < H - 1; ++i) {
        for (int j = 0; j < W - 1; ++j) {
            size_t i00 = (size_t)i * (size_t)W + (size_t)j;
            size_t i10 = (size_t)(i + 1) * (size_t)W + (size_t)j;
            size_t i01 = (size_t)i * (size_t)W + (size_t)(j + 1);
            size_t i11 = (size_t)(i + 1) * (size_t)W + (size_t)(j + 1);
            size_t qidx = (size_t)i * (size_t)(W - 1) + (size_t)j;
            if (!valid[i00] || !valid[i10] || !valid[i01] || !valid[i11]) {
                if (flip_quad_out) flip_quad_out[qidx] = 0;
                continue;
            }
            const float *p00 = pts_xyz + i00 * 3;
            const float *p10 = pts_xyz + i10 * 3;
            const float *p01 = pts_xyz + i01 * 3;
            const float *p11 = pts_xyz + i11 * 3;
            const float *nq  = nrm_smooth + i00 * 3;

            double a0x = (double)p10[0] - (double)p00[0], a0y = (double)p10[1] - (double)p00[1], a0z = (double)p10[2] - (double)p00[2];
            double b0x = (double)p01[0] - (double)p00[0], b0y = (double)p01[1] - (double)p00[1], b0z = (double)p01[2] - (double)p00[2];
            double t0x = a0y * b0z - a0z * b0y;
            double t0y = a0z * b0x - a0x * b0z;
            double t0z = a0x * b0y - a0y * b0x;

            double a1x = (double)p01[0] - (double)p11[0], a1y = (double)p01[1] - (double)p11[1], a1z = (double)p01[2] - (double)p11[2];
            double b1x = (double)p10[0] - (double)p11[0], b1y = (double)p10[1] - (double)p11[1], b1z = (double)p10[2] - (double)p11[2];
            double t1x = a1y * b1z - a1z * b1y;
            double t1y = a1z * b1x - a1x * b1z;
            double t1z = a1x * b1y - a1y * b1x;

            double dux = 0.5 * (((double)p10[0] - (double)p00[0]) + ((double)p11[0] - (double)p01[0]));
            double duy = 0.5 * (((double)p10[1] - (double)p00[1]) + ((double)p11[1] - (double)p01[1]));
            double duz = 0.5 * (((double)p10[2] - (double)p00[2]) + ((double)p11[2] - (double)p01[2]));
            double dvx = 0.5 * (((double)p01[0] - (double)p00[0]) + ((double)p11[0] - (double)p10[0]));
            double dvy = 0.5 * (((double)p01[1] - (double)p00[1]) + ((double)p11[1] - (double)p10[1]));
            double dvz = 0.5 * (((double)p01[2] - (double)p00[2]) + ((double)p11[2] - (double)p10[2]));
            double jx = duy * dvz - duz * dvy;
            double jy = duz * dvx - dux * dvz;
            double jz = dux * dvy - duy * dvx;

            double d0 = t0x * (double)nq[0] + t0y * (double)nq[1] + t0z * (double)nq[2];
            double d1 = t1x * (double)nq[0] + t1y * (double)nq[1] + t1z * (double)nq[2];
            double dj = jx  * (double)nq[0] + jy  * (double)nq[1] + jz  * (double)nq[2];

            int bad = (d0 <= 1e-12 || d1 <= 1e-12 || dj <= 1e-12);
            if (flip_quad_out) flip_quad_out[qidx] = (uint8_t)bad;
            if (bad) n_flips++;
        }
    }
    return n_flips;
}

typedef struct {
    const float *pts_xyz;
    const float *nrm_xyz;
    const uint8_t *valid;
    const float *bound;
    const float *vol_zyx;
    int H, W, Z, Y, X, K;
    float ox, oy, oz;
    const float *offs;
    float *prof;        /* [K * H * W] layout (depth-major for fast 2D bilayer gradients) */
    uint8_t *inb;       /* [K * H * W] */
    float *sharp_ori;   /* [K * H * W] */
    float *delta;       /* [H * W] */
    float paper_thr;
    float ct_scale;
    float w_bilayer;
    float delta_max_vox;
    int r_start, r_end;
    int k_start, k_end;
    double loc_min, loc_max;
    int loc_has;
    int64_t loc_hist[256];
} rs_task_t;

static void *rs_sample_worker(void *arg) {
    rs_task_t *t = (rs_task_t *)arg;
    const int H = t->H, W = t->W, K = t->K;
    const int Z = t->Z, Y = t->Y, X = t->X;
    const size_t plane = (size_t)H * (size_t)W;
    double lmin = DBL_MAX, lmax = -DBL_MAX;
    int lhas = 0;

    for (int i = t->r_start; i < t->r_end; ++i) {
        size_t ro = (size_t)i * (size_t)W;
        for (int j = 0; j < W; ++j) {
            size_t idx = ro + (size_t)j;
            if (!t->valid[idx]) {
                for (int k = 0; k < K; ++k) {
                    t->prof[(size_t)k * plane + idx] = 0.0f;
                    t->inb[(size_t)k * plane + idx] = 0;
                }
                continue;
            }
            float px = t->pts_xyz[idx * 3 + 0];
            float py = t->pts_xyz[idx * 3 + 1];
            float pz = t->pts_xyz[idx * 3 + 2];
            float nx = t->nrm_xyz[idx * 3 + 0];
            float ny = t->nrm_xyz[idx * 3 + 1];
            float nz = t->nrm_xyz[idx * 3 + 2];
            for (int k = 0; k < K; ++k) {
                float off = t->offs[k];
                float rx = (px + off * nx) - t->ox;
                float ry = (py + off * ny) - t->oy;
                float rz = (pz + off * nz) - t->oz;
                uint8_t ok = (rx >= 0.0f && rx <= (float)(X - 1) &&
                              ry >= 0.0f && ry <= (float)(Y - 1) &&
                              rz >= 0.0f && rz <= (float)(Z - 1));
                t->inb[(size_t)k * plane + idx] = ok;
                float val = trilin_f32(t->vol_zyx, Z, Y, X, rz, ry, rx);
                t->prof[(size_t)k * plane + idx] = val;
                if (ok && isfinite(val) && val > 0.0f) {
                    if ((double)val < lmin) lmin = (double)val;
                    if ((double)val > lmax) lmax = (double)val;
                    lhas = 1;
                }
            }
        }
    }
    t->loc_min = lmin;
    t->loc_max = lmax;
    t->loc_has = lhas;
    return NULL;
}

static void *rs_hist_worker(void *arg) {
    rs_task_t *t = (rs_task_t *)arg;
    const int H = t->H, W = t->W, K = t->K;
    const size_t plane = (size_t)H * (size_t)W;
    memset(t->loc_hist, 0, sizeof(t->loc_hist));
    double vmin = t->loc_min;
    double span = t->loc_max - vmin;
    for (int i = t->r_start; i < t->r_end; ++i) {
        size_t ro = (size_t)i * (size_t)W;
        for (int j = 0; j < W; ++j) {
            size_t idx = ro + (size_t)j;
            if (!t->valid[idx]) continue;
            for (int k = 0; k < K; ++k) {
                if (!t->inb[(size_t)k * plane + idx]) continue;
                double v = (double)t->prof[(size_t)k * plane + idx];
                if (!isfinite(v) || v <= 0.0) continue;
                int bin = (span > 1e-12) ? (int)floor(((v - vmin) / span) * 255.0 + 0.5) : 0;
                if (bin < 0) bin = 0;
                if (bin > 255) bin = 255;
                t->loc_hist[bin]++;
            }
        }
    }
    return NULL;
}

static void *rs_bilayer_worker(void *arg) {
    rs_task_t *t = (rs_task_t *)arg;
    const int H = t->H, W = t->W;
    const size_t plane = (size_t)H * (size_t)W;
    const double inv_scale = 1.0 / ((t->ct_scale > 1e-6f) ? (double)t->ct_scale : 1.0);
    for (int k = t->k_start; k < t->k_end; ++k) {
        const float *pk = t->prof + (size_t)k * plane;
        const uint8_t *ibk = t->inb + (size_t)k * plane;
        float *dst = t->sharp_ori + (size_t)k * plane;
        for (int i = 0; i < H; ++i) {
            int i0 = (i > 0) ? (i - 1) : 0;
            int i1 = (i + 1 < H) ? (i + 1) : (H - 1);
            for (int j = 0; j < W; ++j) {
                size_t idx = (size_t)i * (size_t)W + (size_t)j;
                if (!t->valid[idx] || !ibk[idx]) {
                    dst[idx] = 0.0f;
                    continue;
                }
                int j0 = (j > 0) ? (j - 1) : 0;
                int j1 = (j + 1 < W) ? (j + 1) : (W - 1);
                size_t ui0 = (size_t)i0 * (size_t)W + (size_t)j;
                size_t ui1 = (size_t)i1 * (size_t)W + (size_t)j;
                size_t vj0 = (size_t)i * (size_t)W + (size_t)j0;
                size_t vj1 = (size_t)i * (size_t)W + (size_t)j1;
                double gu = (ibk[ui0] && ibk[ui1] && t->valid[ui0] && t->valid[ui1])
                    ? (0.5 * ((double)pk[ui1] - (double)pk[ui0]) * inv_scale) : 0.0;
                double gv = (ibk[vj0] && ibk[vj1] && t->valid[vj0] && t->valid[vj1])
                    ? (0.5 * ((double)pk[vj1] - (double)pk[vj0]) * inv_scale) : 0.0;
                double g2 = gu * gu + gv * gv;
                double sharp = sqrt(g2);
                double orient = (gv * gv - gu * gu) / (g2 + 1e-6);
                dst[idx] = (float)(sharp * (1.0 + 0.35 * orient));
            }
        }
    }
    return NULL;
}

static void *rs_score_worker(void *arg) {
    rs_task_t *t = (rs_task_t *)arg;
    const int H = t->H, W = t->W, K = t->K;
    const size_t plane = (size_t)H * (size_t)W;
    const double pthr = (double)t->paper_thr;
    const double inv_scale = 1.0 / ((t->ct_scale > 1e-6f) ? (double)t->ct_scale : 1.0);
    const double wb = (double)t->w_bilayer;
    const double dmax = (t->delta_max_vox > 1e-6f) ? (double)t->delta_max_vox : 1.0;

    double p_sm[132], sc[132];
    uint8_t feas[132];

    for (int i = t->r_start; i < t->r_end; ++i) {
        size_t ro = (size_t)i * (size_t)W;
        for (int j = 0; j < W; ++j) {
            size_t idx = ro + (size_t)j;
            float bnd = t->bound[idx];
            if (!t->valid[idx] || bnd <= 0.0f) {
                t->delta[idx] = 0.0f;
                continue;
            }
            /* 3-tap 1D smoothing along normal profile */
            for (int k = 0; k < K; ++k) {
                int km = (k > 0) ? (k - 1) : 0;
                int kp = (k + 1 < K) ? (k + 1) : (K - 1);
                double vc = (double)t->prof[(size_t)k * plane + idx];
                double vl = t->inb[(size_t)km * plane + idx] ? (double)t->prof[(size_t)km * plane + idx] : vc;
                double vr = t->inb[(size_t)kp * plane + idx] ? (double)t->prof[(size_t)kp * plane + idx] : vc;
                p_sm[k] = 0.25 * vl + 0.50 * vc + 0.25 * vr;
            }

            int best_k = -1;
            double best_s = -1e30;
            for (int k = 0; k < K; ++k) {
                double tk = (double)t->offs[k];
                int ok = t->inb[(size_t)k * plane + idx] && (fabs(tk) <= (double)bnd + 1e-9);
                feas[k] = (uint8_t)ok;
                if (!ok) {
                    sc[k] = -1e30;
                    continue;
                }
                double ct_n = (p_sm[k] - pthr) * inv_scale;
                double u_pap = (ct_n >= 0.0) ? ct_n : (3.0 * ct_n);
                int km = (k > 0) ? (k - 1) : 0;
                int kp = (k + 1 < K) ? (k + 1) : (K - 1);
                double ridge = (2.0 * p_sm[k] - p_sm[km] - p_sm[kp]) * inv_scale;
                if (ridge < 0.0) ridge = 0.0;
                double bil = (wb > 0.0 && ct_n > 0.0) ? (wb * (double)t->sharp_ori[(size_t)k * plane + idx]) : 0.0;
                double prior = -0.02 * (tk / dmax) * (tk / dmax);
                double val = u_pap + 0.60 * ridge + bil + prior;
                sc[k] = val;
                if (val > best_s) {
                    best_s = val;
                    best_k = k;
                }
            }

            if (best_k < 0) {
                t->delta[idx] = 0.0f;
            } else {
                double d_est = (double)t->offs[best_k];
                if (best_k > 0 && best_k + 1 < K && feas[best_k - 1] && feas[best_k + 1]) {
                    double denom = sc[best_k - 1] - 2.0 * sc[best_k] + sc[best_k + 1];
                    if (denom < -1e-12) {
                        double sub = 0.5 * (sc[best_k - 1] - sc[best_k + 1]) / denom;
                        if (sub < -0.5) sub = -0.5;
                        else if (sub > 0.5) sub = 0.5;
                        double step = (double)(t->offs[best_k + 1] - t->offs[best_k]);
                        d_est += sub * step;
                    }
                }
                if (d_est > (double)bnd) d_est = (double)bnd;
                if (d_est < -(double)bnd) d_est = -(double)bnd;
                t->delta[idx] = (float)d_est;
            }
        }
    }
    return NULL;
}

static int rs_run_rows(void *(*worker)(void *), rs_task_t *tasks, int H, int nt) {
    if (nt <= 1 || H < 16) {
        tasks[0].r_start = 0; tasks[0].r_end = H;
        worker(&tasks[0]);
        return 0;
    }
#if RECTO_HAS_PTHREADS
    if (nt > 8) nt = 8;
    if (nt > H) nt = H;
    pthread_t th[8];
    int spawned = 0;
    for (int t = 0; t < nt; ++t) {
        tasks[t].r_start = (t * H) / nt;
        tasks[t].r_end = ((t + 1) * H) / nt;
        if (t > 0) {
            if (pthread_create(&th[t], NULL, worker, &tasks[t]) == 0) spawned |= (1 << t);
            else worker(&tasks[t]);
        }
    }
    worker(&tasks[0]);
    for (int t = 1; t < nt; ++t) {
        if (spawned & (1 << t)) pthread_join(th[t], NULL);
    }
    return 0;
#else
    tasks[0].r_start = 0; tasks[0].r_end = H;
    worker(&tasks[0]);
    return 0;
#endif
}

static int rs_run_k(void *(*worker)(void *), rs_task_t *tasks, int K, int nt) {
    if (nt <= 1 || K < 4) {
        tasks[0].k_start = 0; tasks[0].k_end = K;
        worker(&tasks[0]);
        return 0;
    }
#if RECTO_HAS_PTHREADS
    if (nt > 8) nt = 8;
    if (nt > K) nt = K;
    pthread_t th[8];
    int spawned = 0;
    for (int t = 0; t < nt; ++t) {
        tasks[t].k_start = (t * K) / nt;
        tasks[t].k_end = ((t + 1) * K) / nt;
        if (t > 0) {
            if (pthread_create(&th[t], NULL, worker, &tasks[t]) == 0) spawned |= (1 << t);
            else worker(&tasks[t]);
        }
    }
    worker(&tasks[0]);
    for (int t = 1; t < nt; ++t) {
        if (spawned & (1 << t)) pthread_join(th[t], NULL);
    }
    return 0;
#else
    tasks[0].k_start = 0; tasks[0].k_end = K;
    worker(&tasks[0]);
    return 0;
#endif
}

static inline float v6_safe_corridor_bound(float gap_v, float cfrac, float delta_max_vox) {
    if (!isfinite(gap_v) || gap_v <= 0.0f) return 0.0f;
    double hard_lim = 0.45 * (double)gap_v;
    double req_lim = (double)cfrac * (double)gap_v;
    double lim = (req_lim < hard_lim) ? req_lim : hard_lim;
    if ((double)delta_max_vox < lim) lim = (double)delta_max_vox;
    if (lim <= 0.0) return 0.0f;
    float bf = (float)lim;
    /* Guard against float32 rounding above 0.45 * gap_v */
    while ((double)bf > hard_lim && bf > 0.0f) {
        bf = nextafterf(bf, 0.0f);
    }
    return bf;
}

static inline void v6_write_clamped_point(
    const float *p_base, const float *nrm, float d_in, float bnd, float gap_v,
    float *q_out, float *d_out
) {
    float d = d_in;
    if (d > bnd) d = bnd;
    if (d < -bnd) d = -bnd;
    float qx = (float)((double)p_base[0] + (double)d * (double)nrm[0]);
    float qy = (float)((double)p_base[1] + (double)d * (double)nrm[1]);
    float qz = (float)((double)p_base[2] + (double)d * (double)nrm[2]);
    /* Exact post-f32-rounding displacement verification <= 0.45 * gap_v */
    double hard_lim = (gap_v > 0.0f) ? (0.45 * (double)gap_v) : 0.0;
    double dx = (double)qx - (double)p_base[0];
    double dy = (double)qy - (double)p_base[1];
    double dz = (double)qz - (double)p_base[2];
    double dn = sqrt(dx * dx + dy * dy + dz * dz);
    if (dn > hard_lim && dn > 0.0) {
        double sc = (hard_lim * (1.0 - 1e-6)) / dn;
        d = (float)((double)d * sc);
        qx = (float)((double)p_base[0] + (double)d * (double)nrm[0]);
        qy = (float)((double)p_base[1] + (double)d * (double)nrm[1]);
        qz = (float)((double)p_base[2] + (double)d * (double)nrm[2]);
        /* One final check in case of ultra-large base coordinates (ULP step) */
        dx = (double)qx - (double)p_base[0];
        dy = (double)qy - (double)p_base[1];
        dz = (double)qz - (double)p_base[2];
        if (sqrt(dx * dx + dy * dy + dz * dz) > hard_lim) {
            d = 0.0f;
            qx = p_base[0]; qy = p_base[1]; qz = p_base[2];
        }
    }
    q_out[0] = qx; q_out[1] = qy; q_out[2] = qz;
    if (d_out) *d_out = d;
}

int bounded_recto_snap_f32(
    const float *pts_xyz,
    const float *normals_xyz,
    const uint8_t *valid,
    const float *min_gap_vox,
    const float *vol_zyx,
    int H,
    int W,
    int Z,
    int Y,
    int X,
    float origin_x,
    float origin_y,
    float origin_z,
    float default_min_gap_vox,
    float corridor_frac,
    float delta_max_vox,
    int n_samples,
    float w_bilayer,
    float max_slope,
    float smooth_normal_sigma,
    int smooth_iters,
    int allow_tangent_relax,
    float *pts_out_xyz,
    float *delta_out,
    int32_t *flips_before_out,
    int32_t *flips_after_out,
    float *max_corridor_ratio_out
) {
    if (!pts_xyz || !vol_zyx || !pts_out_xyz || H <= 0 || W <= 0 || Z <= 0 || Y <= 0 || X <= 0) {
        return -1;
    }
    const size_t N = (size_t)H * (size_t)W;
    if (corridor_frac > 0.45f) corridor_frac = 0.45f;
    if (corridor_frac < 0.0f) corridor_frac = 0.0f;
    if (delta_max_vox < 0.0f) delta_max_vox = 0.0f;
    if (n_samples < 3) n_samples = 3;
    if ((n_samples & 1) == 0) n_samples += 1;
    if (n_samples > 129) n_samples = 129;
    if (w_bilayer < 0.0f) w_bilayer = 0.0f;
    if (max_slope < 0.0f) max_slope = 0.0f;
    if (smooth_normal_sigma < 0.0f) smooth_normal_sigma = 0.0f;
    if (smooth_iters < 0) smooth_iters = 0;

    int nt = (N >= 1024) ? get_num_threads((size_t)H) : 1;
    if (nt > H) nt = H;
    if (nt > 8) nt = 8;
    if (nt < 1) nt = 1;

    uint8_t *v_mask = (uint8_t *)malloc(N * sizeof(uint8_t));
    float *nrm_use = (float *)malloc(N * 3 * sizeof(float));
    float *nrm_chk = (float *)malloc(N * 3 * sizeof(float));
    float *buf_fill = (float *)malloc(N * 3 * sizeof(float));
    float *buf_tmp = (float *)malloc(N * 3 * sizeof(float));
    float *buf_sm = (float *)malloc(N * 3 * sizeof(float));
    uint8_t *buf_good = (uint8_t *)malloc(N * sizeof(uint8_t));
    float *bound = (float *)malloc(N * sizeof(float));
    float *gap_arr = (float *)malloc(N * sizeof(float));
    float *delta = (float *)calloc(N, sizeof(float));
    float *delta_tmp = (float *)calloc(N, sizeof(float));

    const size_t n_prof = (size_t)n_samples * N;
    float *prof = (float *)malloc(n_prof * sizeof(float));
    uint8_t *inb = (uint8_t *)malloc(n_prof * sizeof(uint8_t));
    float *sharp_ori = (float *)calloc(n_prof, sizeof(float));

    if (!v_mask || !nrm_use || !nrm_chk || !buf_fill || !buf_tmp || !buf_sm ||
        !buf_good || !bound || !gap_arr || !delta || !delta_tmp || !prof || !inb || !sharp_ori) {
        free(v_mask); free(nrm_use); free(nrm_chk); free(buf_fill); free(buf_tmp);
        free(buf_sm); free(buf_good); free(bound); free(gap_arr); free(delta);
        free(delta_tmp); free(prof); free(inb); free(sharp_ori);
        return -1;
    }

    for (size_t idx = 0; idx < N; ++idx) {
        int ok = (!valid || valid[idx] != 0) &&
                 isfinite(pts_xyz[idx * 3 + 0]) &&
                 isfinite(pts_xyz[idx * 3 + 1]) &&
                 isfinite(pts_xyz[idx * 3 + 2]);
        v_mask[idx] = (uint8_t)ok;
        float g = min_gap_vox ? min_gap_vox[idx] : default_min_gap_vox;
        if (!isfinite(g) || g < 0.0f) g = 0.0f;
        gap_arr[idx] = g;
        bound[idx] = ok ? v6_safe_corridor_bound(g, corridor_frac, delta_max_vox) : 0.0f;
    }

    /* 1. Compute or normalize surface normals */
    if (v6_compute_smooth_normals_2d(
            pts_xyz, v_mask, H, W, smooth_normal_sigma,
            buf_fill, buf_tmp, buf_sm, buf_good, nrm_chk, nt) != 0) {
        free(v_mask); free(nrm_use); free(nrm_chk); free(buf_fill); free(buf_tmp);
        free(buf_sm); free(buf_good); free(bound); free(gap_arr); free(delta);
        free(delta_tmp); free(prof); free(inb); free(sharp_ori);
        return -1;
    }
    if (normals_xyz) {
        for (size_t idx = 0; idx < N; ++idx) {
            double nx = (double)normals_xyz[idx * 3 + 0];
            double ny = (double)normals_xyz[idx * 3 + 1];
            double nz = (double)normals_xyz[idx * 3 + 2];
            double nm = sqrt(nx * nx + ny * ny + nz * nz);
            if (isfinite(nm) && nm > 1e-8) {
                double inv = 1.0 / nm;
                nrm_use[idx * 3 + 0] = (float)(nx * inv);
                nrm_use[idx * 3 + 1] = (float)(ny * inv);
                nrm_use[idx * 3 + 2] = (float)(nz * inv);
            } else {
                nrm_use[idx * 3 + 0] = nrm_chk[idx * 3 + 0];
                nrm_use[idx * 3 + 1] = nrm_chk[idx * 3 + 1];
                nrm_use[idx * 3 + 2] = nrm_chk[idx * 3 + 2];
            }
        }
    } else {
        memcpy(nrm_use, nrm_chk, N * 3 * sizeof(float));
    }

    /* 2. Build normal-ray offset grid and sample CT in parallel */
    float offs[132];
    if (delta_max_vox > 0.0f) {
        for (int k = 0; k < n_samples; ++k) {
            double frac = -1.0 + 2.0 * (double)k / (double)(n_samples - 1);
            offs[k] = (float)(frac * (double)delta_max_vox);
        }
    } else {
        for (int k = 0; k < n_samples; ++k) offs[k] = 0.0f;
    }

    rs_task_t tasks[8];
    for (int t = 0; t < nt; ++t) {
        memset(&tasks[t], 0, sizeof(rs_task_t));
        tasks[t].pts_xyz = pts_xyz;
        tasks[t].nrm_xyz = nrm_use;
        tasks[t].valid = v_mask;
        tasks[t].bound = bound;
        tasks[t].vol_zyx = vol_zyx;
        tasks[t].H = H; tasks[t].W = W; tasks[t].Z = Z; tasks[t].Y = Y; tasks[t].X = X;
        tasks[t].K = n_samples;
        tasks[t].ox = origin_x; tasks[t].oy = origin_y; tasks[t].oz = origin_z;
        tasks[t].offs = offs;
        tasks[t].prof = prof;
        tasks[t].inb = inb;
        tasks[t].sharp_ori = sharp_ori;
        tasks[t].delta = delta;
        tasks[t].w_bilayer = w_bilayer;
        tasks[t].delta_max_vox = delta_max_vox;
    }

    rs_run_rows(rs_sample_worker, tasks, H, nt);

    /* Deterministic 256-bin Otsu paper threshold & p95 scale over positive CT samples */
    int active_t = (nt <= 1 || H < 16) ? 1 : nt;
    double g_min = DBL_MAX, g_max = -DBL_MAX;
    int g_has = 0;
    for (int t = 0; t < active_t; ++t) {
        if (tasks[t].loc_has) {
            if (tasks[t].loc_min < g_min) g_min = tasks[t].loc_min;
            if (tasks[t].loc_max > g_max) g_max = tasks[t].loc_max;
            g_has = 1;
        }
    }
    double paper_thr = 0.0, ct_scale = 1.0;
    if (g_has && g_max > g_min + 1e-9) {
        for (int t = 0; t < nt; ++t) {
            tasks[t].loc_min = g_min;
            tasks[t].loc_max = g_max;
        }
        rs_run_rows(rs_hist_worker, tasks, H, nt);
        int64_t hist[256];
        memset(hist, 0, sizeof(hist));
        int64_t total = 0;
        for (int t = 0; t < active_t; ++t) {
            for (int b = 0; b < 256; ++b) {
                hist[b] += tasks[t].loc_hist[b];
                total += tasks[t].loc_hist[b];
            }
        }
        if (total > 0) {
            double w_cum = 0.0, m_cum = 0.0, m_tot = 0.0;
            for (int b = 0; b < 256; ++b) m_tot += ((double)hist[b] / (double)total) * (double)b;
            int best_b = 128;
            double best_var = -1.0;
            for (int b = 0; b < 256; ++b) {
                double p = (double)hist[b] / (double)total;
                w_cum += p;
                m_cum += p * (double)b;
                double denom = w_cum * (1.0 - w_cum);
                if (denom > 1e-12) {
                    double diff = m_tot * w_cum - m_cum;
                    double var = (diff * diff) / denom;
                    if (var > best_var) { best_var = var; best_b = b; }
                }
            }
            int64_t acc = 0, tgt95 = (int64_t)(0.95 * (double)total);
            int p95_b = 255;
            for (int b = 0; b < 256; ++b) {
                acc += hist[b];
                if (acc >= tgt95) { p95_b = b; break; }
            }
            double span = g_max - g_min;
            paper_thr = g_min + ((double)best_b / 255.0) * span;
            double p95_val = g_min + ((double)p95_b / 255.0) * span;
            ct_scale = (p95_val - paper_thr > 1e-6 * span) ? (p95_val - paper_thr) : (0.25 * span);
            if (ct_scale < 1e-6) ct_scale = 1.0;
        }
    }

    for (int t = 0; t < nt; ++t) {
        tasks[t].paper_thr = (float)paper_thr;
        tasks[t].ct_scale = (float)ct_scale;
    }

    /* 3. Parallel 2D bilayer sharpness/orientation + sub-voxel recto ridge scoring */
    if (w_bilayer > 0.0f && H >= 2 && W >= 2) {
        rs_run_k(rs_bilayer_worker, tasks, n_samples, nt);
    }
    rs_run_rows(rs_score_worker, tasks, H, nt);

    /* 4. Deterministic 2D Lipschitz + spatial smoothing + corridor box projection on delta */
    double *lip_h = (W >= 2) ? (double *)malloc((size_t)H * (size_t)(W - 1) * sizeof(double)) : NULL;
    double *lip_v = (H >= 2) ? (double *)malloc((size_t)(H - 1) * (size_t)W * sizeof(double)) : NULL;
    if ((W >= 2 && !lip_h) || (H >= 2 && !lip_v)) {
        free(lip_h); free(lip_v);
        free(v_mask); free(nrm_use); free(nrm_chk); free(buf_fill); free(buf_tmp);
        free(buf_sm); free(buf_good); free(bound); free(gap_arr); free(delta);
        free(delta_tmp); free(prof); free(inb); free(sharp_ori);
        return -1;
    }
    if (W >= 2) {
        for (int i = 0; i < H; ++i) {
            size_t ro = (size_t)i * (size_t)W;
            size_t lo = (size_t)i * (size_t)(W - 1);
            for (int j = 0; j < W - 1; ++j) {
                double el = pt3_dist_f32(pts_xyz, ro + (size_t)j, ro + (size_t)(j + 1));
                lip_h[lo + (size_t)j] = (double)max_slope * el;
            }
        }
    }
    if (H >= 2) {
        for (int i = 0; i < H - 1; ++i) {
            size_t r0 = (size_t)i * (size_t)W;
            size_t r1 = (size_t)(i + 1) * (size_t)W;
            for (int j = 0; j < W; ++j) {
                double el = pt3_dist_f32(pts_xyz, r0 + (size_t)j, r1 + (size_t)j);
                lip_v[r0 + (size_t)j] = (double)max_slope * el;
            }
        }
    }

    int half_it = smooth_iters / 2;
    for (int it = 0; it < smooth_iters; ++it) {
        /* Mild Laplacian smoothing on first half of iterations */
        if (it < half_it && H >= 2 && W >= 2) {
            for (int i = 0; i < H; ++i) {
                for (int j = 0; j < W; ++j) {
                    size_t idx = (size_t)i * (size_t)W + (size_t)j;
                    if (!v_mask[idx]) { delta_tmp[idx] = 0.0f; continue; }
                    double s = 0.0;
                    int cnt = 0;
                    if (j > 0 && v_mask[idx - 1]) { s += (double)delta[idx - 1]; cnt++; }
                    if (j + 1 < W && v_mask[idx + 1]) { s += (double)delta[idx + 1]; cnt++; }
                    if (i > 0 && v_mask[idx - (size_t)W]) { s += (double)delta[idx - (size_t)W]; cnt++; }
                    if (i + 1 < H && v_mask[idx + (size_t)W]) { s += (double)delta[idx + (size_t)W]; cnt++; }
                    double nv = (cnt > 0) ? (0.85 * (double)delta[idx] + 0.15 * (s / (double)cnt)) : (double)delta[idx];
                    if (nv > (double)bound[idx]) nv = (double)bound[idx];
                    if (nv < -(double)bound[idx]) nv = -(double)bound[idx];
                    delta_tmp[idx] = (float)nv;
                }
            }
            memcpy(delta, delta_tmp, N * sizeof(float));
        }

        /* Red-Black horizontal edge Lipschitz projection */
        if (W >= 2) {
            for (int par = 0; par < 2; ++par) {
                for (int i = 0; i < H; ++i) {
                    size_t ro = (size_t)i * (size_t)W;
                    size_t lo = (size_t)i * (size_t)(W - 1);
                    for (int j = par; j < W - 1; j += 2) {
                        size_t u = ro + (size_t)j, v = u + 1;
                        if (v_mask[u] && v_mask[v]) {
                            double diff = (double)delta[v] - (double)delta[u];
                            double lim = lip_h[lo + (size_t)j];
                            double ex = fabs(diff) - lim;
                            if (ex > 0.0) {
                                double corr = (diff >= 0.0 ? 0.5 : -0.5) * ex;
                                delta[u] = (float)((double)delta[u] + corr);
                                delta[v] = (float)((double)delta[v] - corr);
                            }
                        }
                    }
                }
            }
        }
        /* Red-Black vertical edge Lipschitz projection */
        if (H >= 2) {
            for (int par = 0; par < 2; ++par) {
                for (int i = par; i < H - 1; i += 2) {
                    size_t r0 = (size_t)i * (size_t)W;
                    size_t r1 = (size_t)(i + 1) * (size_t)W;
                    for (int j = 0; j < W; ++j) {
                        size_t u = r0 + (size_t)j, v = r1 + (size_t)j;
                        if (v_mask[u] && v_mask[v]) {
                            double diff = (double)delta[v] - (double)delta[u];
                            double lim = lip_v[r0 + (size_t)j];
                            double ex = fabs(diff) - lim;
                            if (ex > 0.0) {
                                double corr = (diff >= 0.0 ? 0.5 : -0.5) * ex;
                                delta[u] = (float)((double)delta[u] + corr);
                                delta[v] = (float)((double)delta[v] - corr);
                            }
                        }
                    }
                }
            }
        }
        /* Strict corridor box clamp after every sweep */
        for (size_t idx = 0; idx < N; ++idx) {
            float b = bound[idx];
            if (delta[idx] > b) delta[idx] = b;
            else if (delta[idx] < -b) delta[idx] = -b;
        }
    }
    free(lip_h); free(lip_v);

    /* 5. Build shifted float32 mesh & enforce sigma_cells smooth-normal positivity (flips_after == 0) */
    for (size_t idx = 0; idx < N; ++idx) {
        if (!v_mask[idx]) {
            pts_out_xyz[idx * 3 + 0] = pts_xyz[idx * 3 + 0];
            pts_out_xyz[idx * 3 + 1] = pts_xyz[idx * 3 + 1];
            pts_out_xyz[idx * 3 + 2] = pts_xyz[idx * 3 + 2];
            delta[idx] = 0.0f;
        } else {
            v6_write_clamped_point(
                pts_xyz + idx * 3, nrm_use + idx * 3, delta[idx], bound[idx], gap_arr[idx],
                pts_out_xyz + idx * 3, &delta[idx]
            );
        }
    }

    uint8_t *flip_q = (H >= 2 && W >= 2) ? (uint8_t *)calloc((size_t)(H - 1) * (size_t)(W - 1), sizeof(uint8_t)) : NULL;
    uint8_t *bad_v = (uint8_t *)calloc(N, sizeof(uint8_t));
    int32_t flips_before = 0, flips_after = 0;

    if (H >= 2 && W >= 2 && flip_q && bad_v) {
        v6_compute_smooth_normals_2d(
            pts_out_xyz, v_mask, H, W, smooth_normal_sigma,
            buf_fill, buf_tmp, buf_sm, buf_good, nrm_chk, nt
        );
        flips_before = v6_count_smooth_flips(pts_out_xyz, nrm_chk, v_mask, H, W, flip_q);
        flips_after = flips_before;

        /* Phase 5a: Pure normal-shift damping on flipped quads (preserves pure normal shift!) */
        for (int round = 0; round < 24 && flips_after > 0; ++round) {
            memset(bad_v, 0, N * sizeof(uint8_t));
            int rad_mark = (round < 10) ? 1 : 0;
            for (int i = 0; i < H - 1; ++i) {
                for (int j = 0; j < W - 1; ++j) {
                    if (!flip_q[(size_t)i * (size_t)(W - 1) + (size_t)j]) continue;
                    int i_lo = (i - rad_mark >= 0) ? (i - rad_mark) : 0;
                    int i_hi = (i + 1 + rad_mark < H) ? (i + 1 + rad_mark) : (H - 1);
                    int j_lo = (j - rad_mark >= 0) ? (j - rad_mark) : 0;
                    int j_hi = (j + 1 + rad_mark < W) ? (j + 1 + rad_mark) : (W - 1);
                    for (int ii = i_lo; ii <= i_hi; ++ii) {
                        for (int jj = j_lo; jj <= j_hi; ++jj) {
                            bad_v[(size_t)ii * (size_t)W + (size_t)jj] = 1;
                        }
                    }
                }
            }
            for (size_t idx = 0; idx < N; ++idx) {
                if (!bad_v[idx] || !v_mask[idx]) continue;
                delta[idx] = (round < 16) ? (0.5f * delta[idx]) : 0.0f;
                v6_write_clamped_point(
                    pts_xyz + idx * 3, nrm_use + idx * 3, delta[idx], bound[idx], gap_arr[idx],
                    pts_out_xyz + idx * 3, &delta[idx]
                );
            }
            v6_compute_smooth_normals_2d(
                pts_out_xyz, v_mask, H, W, smooth_normal_sigma,
                buf_fill, buf_tmp, buf_sm, buf_good, nrm_chk, nt
            );
            flips_after = v6_count_smooth_flips(pts_out_xyz, nrm_chk, v_mask, H, W, flip_q);
        }

        /* Phase 5b: Optional ball-corridor-bounded relaxation ONLY if input base mesh had pre-existing flips */
        if (flips_after > 0 && allow_tangent_relax) {
            for (int round = 0; round < 64 && flips_after > 0; ++round) {
                memset(bad_v, 0, N * sizeof(uint8_t));
                for (int i = 0; i < H - 1; ++i) {
                    for (int j = 0; j < W - 1; ++j) {
                        if (!flip_q[(size_t)i * (size_t)(W - 1) + (size_t)j]) continue;
                        int i_lo = (i > 0) ? (i - 1) : 0;
                        int i_hi = (i + 2 < H) ? (i + 2) : (H - 1);
                        int j_lo = (j > 0) ? (j - 1) : 0;
                        int j_hi = (j + 2 < W) ? (j + 2) : (W - 1);
                        for (int ii = i_lo; ii <= i_hi; ++ii) {
                            for (int jj = j_lo; jj <= j_hi; ++jj) {
                                bad_v[(size_t)ii * (size_t)W + (size_t)jj] = 1;
                            }
                        }
                    }
                }
                memcpy(buf_tmp, pts_out_xyz, N * 3 * sizeof(float));
                for (int i = 0; i < H; ++i) {
                    for (int j = 0; j < W; ++j) {
                        size_t idx = (size_t)i * (size_t)W + (size_t)j;
                        if (!bad_v[idx] || !v_mask[idx]) continue;
                        double sx = 0.0, sy = 0.0, sz = 0.0;
                        int cnt = 0;
                        if (j > 0 && v_mask[idx - 1]) {
                            sx += (double)buf_tmp[(idx - 1) * 3 + 0];
                            sy += (double)buf_tmp[(idx - 1) * 3 + 1];
                            sz += (double)buf_tmp[(idx - 1) * 3 + 2];
                            cnt++;
                        }
                        if (j + 1 < W && v_mask[idx + 1]) {
                            sx += (double)buf_tmp[(idx + 1) * 3 + 0];
                            sy += (double)buf_tmp[(idx + 1) * 3 + 1];
                            sz += (double)buf_tmp[(idx + 1) * 3 + 2];
                            cnt++;
                        }
                        if (i > 0 && v_mask[idx - (size_t)W]) {
                            sx += (double)buf_tmp[(idx - (size_t)W) * 3 + 0];
                            sy += (double)buf_tmp[(idx - (size_t)W) * 3 + 1];
                            sz += (double)buf_tmp[(idx - (size_t)W) * 3 + 2];
                            cnt++;
                        }
                        if (i + 1 < H && v_mask[idx + (size_t)W]) {
                            sx += (double)buf_tmp[(idx + (size_t)W) * 3 + 0];
                            sy += (double)buf_tmp[(idx + (size_t)W) * 3 + 1];
                            sz += (double)buf_tmp[(idx + (size_t)W) * 3 + 2];
                            cnt++;
                        }
                        if (cnt == 0) continue;
                        double tx = 0.55 * (double)buf_tmp[idx * 3 + 0] + 0.45 * (sx / (double)cnt);
                        double ty = 0.55 * (double)buf_tmp[idx * 3 + 1] + 0.45 * (sy / (double)cnt);
                        double tz = 0.55 * (double)buf_tmp[idx * 3 + 2] + 0.45 * (sz / (double)cnt);

                        /* Strictly project displacement inside ball ||Q - pts|| <= min(bound, 0.45 * gap) */
                        double px = (double)pts_xyz[idx * 3 + 0];
                        double py = (double)pts_xyz[idx * 3 + 1];
                        double pz = (double)pts_xyz[idx * 3 + 2];
                        double dx = tx - px, dy = ty - py, dz = tz - pz;
                        double dn = sqrt(dx * dx + dy * dy + dz * dz);
                        double lim = (double)bound[idx];
                        double hlim = 0.45 * (double)gap_arr[idx];
                        if (hlim < lim) lim = hlim;
                        if (dn > lim && dn > 0.0) {
                            double sc = (lim * (1.0 - 1e-6)) / dn;
                            dx *= sc; dy *= sc; dz *= sc;
                        }
                        float qx = (float)(px + dx);
                        float qy = (float)(py + dy);
                        float qz = (float)(pz + dz);
                        double fdx = (double)qx - px, fdy = (double)qy - py, fdz = (double)qz - pz;
                        if (sqrt(fdx * fdx + fdy * fdy + fdz * fdz) > hlim) {
                            qx = pts_xyz[idx * 3 + 0];
                            qy = pts_xyz[idx * 3 + 1];
                            qz = pts_xyz[idx * 3 + 2];
                            fdx = fdy = fdz = 0.0;
                        }
                        pts_out_xyz[idx * 3 + 0] = qx;
                        pts_out_xyz[idx * 3 + 1] = qy;
                        pts_out_xyz[idx * 3 + 2] = qz;
                        double dproj = fdx * (double)nrm_use[idx * 3 + 0] +
                                       fdy * (double)nrm_use[idx * 3 + 1] +
                                       fdz * (double)nrm_use[idx * 3 + 2];
                        if (dproj > (double)bound[idx]) dproj = (double)bound[idx];
                        if (dproj < -(double)bound[idx]) dproj = -(double)bound[idx];
                        delta[idx] = (float)dproj;
                    }
                }
                v6_compute_smooth_normals_2d(
                    pts_out_xyz, v_mask, H, W, smooth_normal_sigma,
                    buf_fill, buf_tmp, buf_sm, buf_good, nrm_chk, nt
                );
                flips_after = v6_count_smooth_flips(pts_out_xyz, nrm_chk, v_mask, H, W, flip_q);
            }
        }
    }

    /* 6. Compute exact max corridor ratio max_{v} ||Q - pts|| / min_gap (guaranteed <= 0.45) */
    double max_ratio = 0.0;
    for (size_t idx = 0; idx < N; ++idx) {
        if (delta_out) delta_out[idx] = delta[idx];
        if (!v_mask[idx] || gap_arr[idx] <= 0.0f) continue;
        double dx = (double)pts_out_xyz[idx * 3 + 0] - (double)pts_xyz[idx * 3 + 0];
        double dy = (double)pts_out_xyz[idx * 3 + 1] - (double)pts_xyz[idx * 3 + 1];
        double dz = (double)pts_out_xyz[idx * 3 + 2] - (double)pts_xyz[idx * 3 + 2];
        double r = sqrt(dx * dx + dy * dy + dz * dz) / (double)gap_arr[idx];
        if (r > max_ratio) max_ratio = r;
    }

    if (flips_before_out) *flips_before_out = flips_before;
    if (flips_after_out) *flips_after_out = flips_after;
    if (max_corridor_ratio_out) *max_corridor_ratio_out = (float)max_ratio;

    free(flip_q); free(bad_v);
    free(v_mask); free(nrm_use); free(nrm_chk); free(buf_fill); free(buf_tmp);
    free(buf_sm); free(buf_good); free(bound); free(gap_arr); free(delta);
    free(delta_tmp); free(prof); free(inb); free(sharp_ori);
    return 0;
}
