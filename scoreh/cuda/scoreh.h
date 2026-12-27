/* ScoreH native kernel library -- C ABI.
 *
 * M1 surface: block dequantization, bit-exact with scoreh/dequant_ref.py
 * (gguf-py semantics). All pointers are HOST pointers; the library manages
 * the GPU transfer internally (synchronous). Later milestones add device-
 * pointer GEMV/GEMM/attention entry points with the same error contract.
 *
 * Error contract: every function returns 0 on success, non-zero on failure;
 * scoreh_last_error() then returns a thread-local static message valid until
 * the next call on that thread. No function ever fails silently.
 */
#ifndef SCOREH_H
#define SCOREH_H

#ifdef __cplusplus
extern "C" {
#endif

/* Visibility: Windows DLLs export nothing without dllexport. */
#if defined(_WIN32)
#define SCOREH_API __declspec(dllexport)
#else
#define SCOREH_API __attribute__((visibility("default")))
#endif

/* GGML quantization type ids (subset ScoreH supports). */
#define SCOREH_F32     0
#define SCOREH_F16     1
#define SCOREH_Q8_0    8
#define SCOREH_Q4_K    12
#define SCOREH_Q5_K    13
#define SCOREH_Q6_K    14
#define SCOREH_IQ4_NL  20
#define SCOREH_IQ4_XS  23
#define SCOREH_BF16    30

/* Dequantize n_blocks quantized blocks (src: n_blocks * type_size bytes,
 * contiguous, host memory) into dst (n_blocks * block_size float32).
 * Returns 0 on success. qtype must be one of the SCOREH_* ids above. */
SCOREH_API int scoreh_dequant(const void *src, float *dst, long long n_blocks, int qtype);

/* M3b fused dequant GEMV: y[N] = x[K] @ W[K,N], DEVICE pointers, synchronous.
 * W is packed GGUF-flat (k fastest): column n at packed bytes n*(K/256)*BB.
 * K must be > 0 and a multiple of 256; K*4 bytes must fit default shared memory.
 * qtype: SCOREH_IQ4_XS / SCOREH_Q4_K / SCOREH_Q5_K. Accumulation order differs
 * from numpy by fp32 rounding 鈥?verified by tolerance, dequant muls stay
 * bit-exact (-fmad=false). Returns 0 on success. */
SCOREH_API int scoreh_gemv_q(const void *dW, const float *dx, float *dy,
                             long long K, long long N, int qtype);

/* f32-weight GEMV (non-expert projections dequantized to f32 at load time).
 * W is dense float32 [K,N] row-major-by-column (column n contiguous), DEVICE
 * pointers, synchronous. Returns 0 on success. */
SCOREH_API int scoreh_gemv_f32(const float *dW, const float *dx, float *dy,
                               long long K, long long N);

/* Host-pointer convenience wrappers (transfers managed internally, same error
 * contract as scoreh_dequant). The device-pointer versions above are the
 * engine path (weights stay VRAM-resident). */
SCOREH_API int scoreh_gemv_q_host(const void *W, const float *x, float *y,
                                  long long K, long long N, int qtype);
SCOREH_API int scoreh_gemv_f32_host(const float *W, const float *x, float *y,
                                    long long K, long long N);

/* M3c.1 hc / norm / activation operators (host pointers, synchronous).
 * hc_norm: per-stream RMSNorm x gamma (gr.cu gr_norm).
 * hc_mix:  gated stream-mean mix (gr.cu gr_gate+gr_mean).
 * hc_write: in-place streams[c] += w[c]*y (gr.cu gr_write).
 * act:     elementwise silu (0) / sigmoid (1).
 * gdn_out_norm: per-head rmsnorm(o)*norm_w*sigmoid(z) (gdn.cu gdn_out_norm). */
SCOREH_API int scoreh_hc_norm(const float *streams, const float *gamma, float *xn,
                              int hc, int hidden, float eps);
SCOREH_API int scoreh_hc_mix(const float *xn, const float *gate, float *x,
                             int hc, int hidden);
SCOREH_API int scoreh_hc_write(float *streams, const float *y, const float *w,
                               int hc, int hidden);
SCOREH_API int scoreh_act(const float *x, float *y, int n, int act);
SCOREH_API int scoreh_gdn_out_norm(const float *o, const float *z, const float *norm_w,
                                   float *y, int heads, int hd, float eps);

/* M3c.2 GDN kernels (host pointers, synchronous).
 * gdn_conv: causal 4-tap conv + SiLU; hist_new = shifted history. w [C,taps].
 * l2norm:   per-row L2 norm x scale (q/k prep).
 * gdn_step: recurrent gated delta step, TILED pairing (kh = h % NK), S <= 128;
 *           state [NV,S,S] updated in place; q pre-L2-normed+scaled, k L2-normed;
 *           gexp = exp(gate) per v-head; readout on the updated state. */
SCOREH_API int scoreh_gdn_conv(const float *hist, const float *qkv_new, const float *w,
                               float *out, float *hist_new, int C, int taps);
SCOREH_API int scoreh_l2norm(const float *x, float *out, int rows, int cols,
                             float eps, float scale);
SCOREH_API int scoreh_gdn_step(float *state, const float *q, const float *k, const float *v,
                               const float *gexp, const float *beta, float *o_out,
                               int NV, int NK, int S);

/* M3c.3 attention kernels (host pointers, synchronous).
 * norm_rope: per-row RMSNorm x (1+w)[plus_one] + partial split-half RoPE on the
 *   first `rot` elements; x rows strided (x_stride), y contiguous [rows, cols].
 * attention: softmax(q路K^T*scale)路V, GQA grouped (kv = h/(n_head/n_kv));
 *   K/V [T, n_kv, hd]; T <= 12288 (flash tiling for longer = M5).
 * gate_mul: y = attn * sigmoid(gate), gate read strided from the [q|gate]
 *   plane (row stride qkv_stride, gate at offset hd). */
SCOREH_API int scoreh_norm_rope(const float *x, const float *w, const float *cos_t,
                                const float *sin_t, float *y, int rows, int cols,
                                int x_stride, int rot, float eps, int plus_one);
SCOREH_API int scoreh_attention(const float *q, const float *K, const float *V, float *out,
                                int T, int n_head, int n_kv, int hd, float scale);
SCOREH_API int scoreh_gate_mul(const float *attn, const float *qkv, float *y,
                               int n_head, int hd, int qkv_stride);

/* M3c.4a MoE routing + combine (host pointers, synchronous).
 * router_topk: softmax over ALL experts -> stable descending top-k (ties by
 *   lowest index) -> renormalize; idx_out[k], wts_out[k]; E arbitrary, k <= 64.
 * weighted_sum: y = extra + sum_i wts[i]*outs[i,:]; extra = shared expert
 *   output (has_extra=0 -> skip). outs [n_exp, n] stacked. */
SCOREH_API int scoreh_router_topk(const float *logits, int *idx_out, float *wts_out,
                                  int E, int k);
SCOREH_API int scoreh_weighted_sum(const float *outs, const float *wts, const float *extra,
                                   float *y, int n_exp, int n, int has_extra);

/* M5a: VRAM budget manager + device-resident weight GEMV.
 * The dev box shares ONE GPU with the the reference engine engine; query free VRAM before
 * large allocations and pick resident (dedicated) vs streaming (host-pointer)
 * accordingly. vram_alloc returns an opaque device pointer (0 on failure);
 * vram_write/read copy H2D/D2H; vram_free releases.
 * gemv_*_devw: W already device-resident; x/y HOST pointers (activations are
 * small 鈥?the win is skipping the dominant W transfer). Same error contract. */
SCOREH_API int scoreh_vram_info(long long *free_bytes, long long *total_bytes);
SCOREH_API long long scoreh_vram_alloc(long long bytes);
SCOREH_API int scoreh_vram_write(long long dev_ptr, const void *host, long long bytes);
SCOREH_API int scoreh_vram_read(void *host, long long dev_ptr, long long bytes);
SCOREH_API void scoreh_vram_free(long long dev_ptr);
/* Trim the stream-ordered pool (return unused blocks to the OS) 鈥?call after
 * close() on a shared GPU so the other engine sees the memory as free. */
SCOREH_API int scoreh_vram_trim();
/* Mapped host memory for the KV overflow tier. scoreh_host_alloc returns the host
 * pointer (0 on failure); scoreh_host_devptr is the UVA device pointer kernels use;
 * scoreh_host_free releases it. Matching scoreh_host_alloc/free calls is mandatory. */
SCOREH_API long long scoreh_host_alloc(long long bytes);
SCOREH_API long long scoreh_host_devptr(long long host_ptr);
SCOREH_API int scoreh_host_free(long long host_ptr);
SCOREH_API int scoreh_gemv_q_devw(long long dW, const float *x, float *y,
                                  long long K, long long N, int qtype);
SCOREH_API int scoreh_gemv_f32_devw(long long dW, const float *x, float *y,
                                    long long K, long long N);

/* M5a device-pointer async wrappers: ALL pointers device-side, launch only
 * (async, no sync, no malloc, no copies). The caller orders work on the
 * default stream and calls scoreh_sync() where it needs values. Speed path:
 * device-resident state + weights, zero per-call host traffic. */
SCOREH_API int scoreh_hc_norm_dev(const float *streams, const float *gamma, float *xn,
                                  int hc, int hidden, float eps);
/* Batched HC RMSNorm (P1): n_tokens*hc contiguous streams in one launch. */
SCOREH_API int scoreh_hc_norm_batch_dev(const float *streams, const float *gamma, float *xn,
                                        int hc, int hidden, float eps, int n_tokens);
SCOREH_API int scoreh_hc_mix_dev(const float *xn, const float *gate, float *x,
                                 int hc, int hidden);
/* Fused mix+inject (one block per site): x bit-identical to scoreh_hc_mix_dev;
 * inj = w_inj (hc x hidden) dotted with xn, deterministic reduction. */
SCOREH_API int scoreh_hc_mix_inj_dev(const float *xn, const float *gate, const float *w_inj,
                                     float *x, float *inj, int hc, int hidden, int do_inject);
/* Batched fused mix+inject (P1): n_tokens contiguous tokens in one launch. */
SCOREH_API int scoreh_hc_mix_inj_batch_dev(const float *xn, const float *gate, const float *w_inj,
                                           float *x, float *inj, int hc, int hidden,
                                           int do_inject, int n_tokens);
SCOREH_API int scoreh_hc_write_inj_nc_dev(float *streams, int ld_s, const float *y,
                                            int ld_y, const float *inject, int ld_i,
                                            int C, int hc, int hidden);
SCOREH_API int scoreh_hc_write_inj_dev(float *streams, const float *y, const float *inject,
                                       int hc, int hidden);
SCOREH_API int scoreh_act_dev(const float *x, float *y, int n, int act, float scale);
SCOREH_API int scoreh_gdn_conv_dev(const float *hist, const float *qkv_new, const float *w,
                                   float *out, float *hist_new, int C, int taps);
SCOREH_API int scoreh_l2norm_dev(const float *x, float *out, int rows, int cols,
                                 float eps, float scale);
SCOREH_API int scoreh_gdn_gates_dev(const float *alpha, const float *beta_raw,
                                    const float *dt_bias, const float *ssm_a,
                                    float *gexp, float *beta, int NV);
SCOREH_API int scoreh_gdn_step_dev(float *state, const float *q, const float *k, const float *v,
                                   const float *gexp, const float *beta, float *o_out,
                                   int NV, int NK, int S);
/* Same math, split for occupancy: requires S == 128; NV*4 blocks, 128 threads,
 * per-thread 32-row state slice kept in registers (one state read+write). */
SCOREH_API int scoreh_gdn_step_split_dev(float *state, const float *q, const float *k,
                                         const float *v, const float *gexp,
                                         const float *beta, float *o_out,
                                         int NV, int NK, int S);
/* Persistent chunk form of the split step (S == 128): one launch for C tokens,
 * each CTA's 32-row state slice kept in registers across the chunk; per-token
 * math and 4-partial mred/ored order identical to scoreh_gdn_step_split_dev.
 * q/k: [C][NK][128], v rows at offset 2*NK*128 (stride 2*NK*128+NV*128),
 * gexp/beta: [C][NV], o: [C][NV][128], state [NV][128][128] updated in place. */
SCOREH_API int scoreh_gdn_scan_split_dev(float *state, const float *q, const float *k,
                                         const float *v, const float *gexp,
                                         const float *beta, float *o_out,
                                         int C, int NV, int NK);
SCOREH_API int scoreh_gdn_out_norm_dev(const float *o, const float *z, const float *norm_w,
                                       float *y, int heads, int hd, float eps);
SCOREH_API int scoreh_norm_rope_dev(const float *x, const float *w, const float *cos_t,
                                    const float *sin_t, float *y, int rows, int cols,
                                    int x_stride, int rot, float eps, int plus_one);
/* Batched prompt attention: one warp per query, 8 per block, causal, f16 KV. */
SCOREH_API int scoreh_attention_batch_h_dev(const float *q2d, const void *K, const void *V,
                                            float *out2d, int t0, int H, int n_head,
                                            int n_kv, int hd, float scale);
SCOREH_API int scoreh_attention_dev(const float *q, const float *K, const float *V, float *out,
                                    int T, int n_head, int n_kv, int hd, float scale);
/* Dense attention over an f16 KV cache (raw __half rows, host T). */
SCOREH_API int scoreh_attention_h_dev(const float *q, const void *K, const void *V, float *out,
                                      int T, int n_head, int n_kv, int hd, float scale);
/* Masked attention over a padded [T] buffer; only t < valid is scored. T is the
 * constant padded cap (capturable). */
SCOREH_API int scoreh_attention_masked_dev(const float *q, const float *K, const float *V, float *out,
                                           int T, int valid, int n_head, int n_kv, int hd,
                                           float scale, const int *qp);
/* Chunk form: one launch for C tokens' output gate. */
SCOREH_API int scoreh_gate_mul_nc_dev(const float *attn, const float *qkv, float *y, int C,
                                      int n_head, int hd, int qkv_stride);
SCOREH_API int scoreh_gate_mul_dev(const float *attn, const float *qkv, float *y,
                                   int n_head, int hd, int qkv_stride);
/* M4: QSA block-sparse attention (indexer pool/score/top-k + KV gather).
 * Every kernel takes a trailing `const int *qp` = {n_complete, n_sel, tail_start, G, T}
 * recomputed on the device each step by scoreh_qsa_prep_dev. qp == NULL keeps the
 * host-argument behaviour bit-identical (the eager path); non-NULL is what makes the
 * sparse chain replayable from a captured graph. */
SCOREH_API int scoreh_qsa_prep_dev(const long long *pos_dev, int *qp, int cr, int top_k);
SCOREH_API int scoreh_idxwin_store_dev(void *win, const int *qp, const float *src,
                                       int idx_dim, int cr);
SCOREH_API int scoreh_qsa_pool_dev(const float *raw, const float *knorm, const float *cos_t,
                                   const float *sin_t, float *block_k, int b, int idx_dim,
                                   int cr, int rot, float eps, const int *qp);
SCOREH_API int scoreh_qsa_score_dev(const float *block_k, const float *idx_q, float *scores,
                                    int n_complete, int idx_heads, int idx_dim, float iscale,
                                    const int *qp);
/* Chunked indexer (full-sparse chunks): one launch each for every block that
 * completes in the chunk, every query's block scores, and the rolling-window
 * save. Raw layout: [0, t0 % cr) retained window slots, then the C chunk rows.
 * score_* computes the same bits as the per-token calls; query q sees
 * min(n_max, (n_base + q) / cr) blocks and entries >= that are untouched. */
SCOREH_API int scoreh_qsa_pool_batch_dev(const float *raw, const float *knorm,
                                         const float *cos_t, const float *sin_t,
                                         float *block_k, int first_block, int nblocks,
                                         int idx_dim, int cr, int rot, float eps);
SCOREH_API int scoreh_qsa_score_batch_dev(const float *block_k, const float *idx_q,
                                          float *scores, int n_base, int nq, int n_max,
                                          int cr, int idx_heads, int idx_dim, float iscale);
SCOREH_API int scoreh_qsa_idxwin_save_dev(float *raw, const float *src, int C,
                                          int idx_dim, int cr, int p1);
SCOREH_API int scoreh_qsa_topk_dev(const float *scores, int *sel, int n, int k,
                                   const int *qp);
/* Chunked top-k: one block per query; query q selects from the first
 * min(max_blocks, (n_base + q) / cr) scores of row q (same sort/order as the
 * per-token call). k = min(kmax, n); max n must be <= 8192. */
SCOREH_API int scoreh_qsa_topk_batch_dev(const float *scores, int *sel, int nq,
                                         int score_stride, int sel_stride,
                                         int n_base, int cr, int kmax, int max_blocks);
/* Long-context chunked top-k: same contract and result as the per-token
 * `scoreh_qsa_topk_dev` for any n, including n > 8192.  Each query's
 * candidates are sorted in 8192-block chunks, their top-k union gathered and
 * sorted again (repeated for kmax values whose union exceeds one sort).
 * Scratch is internal, allocated once and grown on demand. */
SCOREH_API int scoreh_qsa_topk_batch_long_dev(const float *scores, int *sel, int nq,
                                              int score_stride, int sel_stride,
                                              int n_base, int cr, int kmax,
                                              int max_blocks);
/* rc253: force the current token's own block into each aligned query's
 * selection (T % cr == 0): own = T/cr - 1 replaces the lowest-ranked selected
 * entry unless already present.  Misaligned queries are left unchanged. */
SCOREH_API int scoreh_qsa_topk_force_own_dev(int *sel, int nq, int sel_stride,
                                             int n_base, int cr, int kmax,
                                             int max_blocks);
SCOREH_API int scoreh_qsa_gather_dev(const float *K, const float *V, float *Kg, float *Vg,
                                     const int *sel, int n_sel, int cr, int tail_start,
                                     int G, int nkv_hd);
/* Padded gather: grid covers cap_tok rows (constant -> capturable). */
SCOREH_API int scoreh_qsa_gather_padded_dev(const float *K, const float *V, float *Kg, float *Vg,
                                            const int *sel, int n_sel, int cr, int tail_start,
                                            int G, int cap_tok, int nkv_hd);
SCOREH_API int scoreh_router_topk_dev(const float *logits, int *idx_out, float *wts_out,
                                      int E, int k);
SCOREH_API int scoreh_weighted_sum_dev(const float *outs, const float *wts, const float *extra,
                                       float *y, int n_exp, int n, int has_extra);
SCOREH_API int scoreh_gemv_f32_dev(const float *dW, const float *dx, float *dy,
                                   long long K, long long N);
/* NC (multi-column) f32 block gemv: one weight read serves `ncols` activation
 * columns; each column bit-identical to a single-column call. x/y are [ncols][K]
 * / [ncols][N] with column strides x_stride / y_stride. */
SCOREH_API int scoreh_gemv_f32_block_nc_dev(const float *dW, const float *dx, float *dy,
                                            long long K, long long N, int ncols,
                                            long long x_stride, long long y_stride);
/* Wide-N NC: warp-per-row, bit-identical to scoreh_gemv_f32_dev's N>1024 path. */
SCOREH_API int scoreh_gemv_f32_warp_nc_dev(const float *dW, const float *dx, float *dy,
                                           long long K, long long N, int ncols,
                                           long long x_stride, long long y_stride);
SCOREH_API int scoreh_gemv_q_dev(const void *dW, const float *dx, float *dy,
                                 long long K, long long N, int qtype);
/* NC (multi-column) gemv: one weight read serves `ncols` activation columns;
 * each column bit-identical to a single-column call. */
SCOREH_API int scoreh_gemv_q_nc_dev(const void *dW, const float *dx, float *dy,
                                    long long K, long long N, int qtype, int ncols,
                                    long long x_stride, long long y_stride);
SCOREH_API int scoreh_broadcast_dev(const float *emb, float *streams, int hc, int hidden);
/* Chunk embedding init: streams[c][hc][hidden] = emb[c][hidden] in one launch;
 * plain float copies, bit-identical to C broadcasts. */
SCOREH_API int scoreh_broadcast_nc_dev(const float *emb, float *streams, int C, int hc, int hidden);
SCOREH_API int scoreh_kv_append_dev(float *k_cache, const float *k_src, int t, int n_elem);
/* Chunk KV store: C consecutive rows from one [C][n_elem] source. fmt 0 = f32,
 * 1 = f16. Replaces C per-token cudaMemcpyAsync calls, each measured at 54 us. */
SCOREH_API int scoreh_kv_store_nc_dev(void *dst_row0, const float *src, int n_elem,
                                      int row_bytes, int C, int fmt);
SCOREH_API int scoreh_l2norm_nc_dev(const float *x, float *out, int rows, int cols, int ld,
                                     int groups, float eps, float scale);
SCOREH_API int scoreh_gdn_gates_nc_dev(const float *alpha, const float *beta_raw,
                                       const float *dt_bias, const float *ssm_a,
                                       float *gexp, float *beta, int C, int NV);
SCOREH_API int scoreh_gdn_out_norm_nc_dev(const float *o, const float *z, const float *norm_w,
                                          float *y, int rows, int hd, float eps);
SCOREH_API int scoreh_gdn_conv_nc_dev(const float *ext, const float *w, float *out,
                                        int C, int conv_dim, int taps);
SCOREH_API int scoreh_router_topk_nc_dev(const float *logits, int *idx_out, float *wts_out,
                                         int E, int k, int C, int ld_l, int ld_i, int ld_w);
SCOREH_API int scoreh_norm_rope_nc_dev(const float *x, const float *w, const float *cos_b,
                                        const float *sin_b, float *y, int rows, int cols,
                                        int x_row_stride, int x_tok_stride, int cos_stride,
                                        int rows_per_tok, int rot, float eps, int plus_one);
SCOREH_API int scoreh_sync();
SCOREH_API int scoreh_silu_mul_dev(const float *a, const float *b, float *y, int n);
SCOREH_API int scoreh_moe_epilogue_nc_dev(const float *sh_out, const float *sh_raw,
                                           const float *outs, const float *wts,
                                           float *y, int C, int n_exp, int n);
SCOREH_API int scoreh_gate_scale_dev(const float *a, const float *raw, float *y, int n);
SCOREH_API int scoreh_argmax_dev(const float *x, int *idx_out, int n);  /* greedy argmax (spec draft/verify) */
SCOREH_API int scoreh_argmax_penalized_dev(const float *x, unsigned char *seen,
                                           double rp, int *idx_out, int n); /* greedy + repetition penalty, marks seen */
SCOREH_API int scoreh_ple_post_dev(const float *key, const float *value, float *streams,
                                   const float *w_key, const float *w_query, const float *w_conv,
                                   const float *conv_w, float *ring, int *head, float *scratch,
                                   float eps, int hidden, int hc, int taps, int dil);  /* PLE post-op (graph-capturable) */
/* Chunk PLE post-op (one launch, grid=hc blocks walking the chunk in order):
 * same arithmetic/order per (token, group) as scoreh_ple_post_dev; t0 is the
 * first token's position and the wrapper advances *head by C. */
SCOREH_API int scoreh_ple_post_nc_dev(const float *key, const float *value, float *streams,
                                      const float *w_key, const float *w_query, const float *w_conv,
                                      const float *conv_w, float *ring, int *head, float *scratch,
                                      float eps, int hidden, int hc, int taps, int dil,
                                      int C, long long t0);

/* M5b: BF16-weight GEMV (bf16->f32 exact via <<16) + batched expert dequant
 * GEMV (device pointer table + on-device router idx; no host sync 鈥?the
 * CUDA-graph prerequisite). table entries are opaque device pointers. */
SCOREH_API int scoreh_gemv_bf16_dev(const uint16_t *dW, const float *dx, float *dy,
                                    long long K, long long N);
/* bf16 gemv (block-per-output, N <= 1024) with a fused silu epilogue. */
SCOREH_API int scoreh_gemv_bf16_silu_dev(const uint16_t *dW, const float *dx, float *dy,
                                         long long K, long long N, float scale);
/* Two rows per block variant (N even, N <= 2048, 512 threads): one activation
 * staging serves two rows, bit-identical per-row arithmetic (HC down). */
SCOREH_API int scoreh_gemv_bf16_silu2_dev(const uint16_t *dW, const float *dx, float *dy,
                                          long long K, long long N, float scale);
/* NC (multi-column) bf16 silu gemv: one weight read serves `ncols` activation
 * columns; each (row, column) bit-identical to a single-column call. */
SCOREH_API int scoreh_gemv_bf16_silu2_nc_dev(const uint16_t *dW, const float *dx, float *dy,
                                             long long K, long long N, float scale, int ncols,
                                             long long x_stride, long long y_stride);
/* Activation quantization f32 -> Q8_0 blocks (34B) + parallel fp32 scales
 * (the reference engine CPU-reference rule). n must be a multiple of 32. */
SCOREH_API int scoreh_act_quant_q8_0_dev(const float *dx, uint8_t *dblocks,
                                         float *dscales, long long n);
/* Activation quantization f32 -> block_q8_K (292B: fp32 d + int8[256] +
 * int16 bsums[16]), the reference engine block_q8_K rule. n must be a multiple of 256. */
SCOREH_API int scoreh_act_quant_q8_K_dev(const float *dx, uint8_t *dblocks, long long n);
/* Activation quantization f32 -> block_q8_1 (36B: half d + half raw-sum +
 * int8[32]), the reference engine decode-GEMV activation format. n must be a multiple of 32. */
SCOREH_API int scoreh_act_quant_q8_1_dev(const float *dx, uint8_t *dblocks, long long n);
/* mmvq Q8_0 decode GEMV: Q8_0 weights (34B blocks) x Q8_1 activations (36B
 * blocks); w [n_out, row_bytes], x [ncols, n_in/32, 36], y [ncols, n_out]. */
/* Q8_0 multi-column: shared weight words per block (bit-identical). */
SCOREH_API int scoreh_mmvq_q8_0_nc_dev(const uint8_t *w, long long row_bytes,
                                       const uint8_t *x, float *y, int n_in, int n_out,
                                       int ncols);
SCOREH_API int scoreh_mmvq_q8_0_dev(const uint8_t *w, long long row_bytes, const uint8_t *x,
                                    float *y, int n_in, int n_out, int ncols);
/* PAIR: gate+up+silu in one launch (Q8_0, shared Q8_1 image). */
SCOREH_API int scoreh_mmvq_q8_0_pair_silu_dev(const uint8_t *wg, const uint8_t *wu,
                                              long long row_bytes, const uint8_t *x,
                                              float *h, int n_in, int n_out);
/* mmvq Q5_K decode GEMV: Q5_K weights (176B blocks) x Q8_1 activations (36B
 * blocks); n_in must be a multiple of 256. Same layout convention as Q8_0. */
/* Q5_K multi-column: one unpack per weight block for all columns (bit-identical). */
SCOREH_API int scoreh_mmvq_q5_K_nc_dev(const uint8_t *w, long long row_bytes,
                                       const uint8_t *x, float *y, int n_in, int n_out,
                                       int ncols);
SCOREH_API int scoreh_mmvq_q5_K_dev(const uint8_t *w, long long row_bytes, const uint8_t *x,
                                    float *y, int n_in, int n_out, int ncols);
/* mmvq Q4_K decode GEMV: Q4_K weights (144B blocks) x Q8_1 activations (36B
 * blocks); n_in must be a multiple of 256. Same layout convention as Q8_0. */
SCOREH_API int scoreh_mmvq_q4_K_dev(const uint8_t *w, long long row_bytes, const uint8_t *x,
                                    float *y, int n_in, int n_out, int ncols);
/* mmvq Q6_K decode GEMV: Q6_K weights (210B blocks) x Q8_1 activations (36B
 * blocks); n_in must be a multiple of 256. Same layout convention as Q8_0. */
SCOREH_API int scoreh_mmvq_q6_K_dev(const uint8_t *w, long long row_bytes, const uint8_t *x,
                                    float *y, int n_in, int n_out, int ncols);
/* mmvq IQ4_XS decode GEMV: IQ4_XS weights (136B blocks) x Q8_1 activations (36B
 * blocks); n_in must be a multiple of 256. Same layout convention as Q8_0. */
SCOREH_API int scoreh_mmvq_iq4_XS_dev(const uint8_t *w, long long row_bytes, const uint8_t *x,
                                      float *y, int n_in, int n_out, int ncols);
/* int8 (dp4a) gemv: dW int8 [N,K] with per-32-group f32 scales (dws). */
SCOREH_API int scoreh_gemv_int8_dev(const int8_t *dW, const float *dws, const float *dx,
                                    float *dy, long long K, long long N);
SCOREH_API int scoreh_expert_gemv_iq4xs_nc_dev(const long long *table, const int *idx,
                                                   const float *x, float *y, int K, int N,
                                                   int n_exp, int toff, int per_expert,
                                                   int C, int ld_x, int ld_idx, int ld_y);
SCOREH_API int scoreh_expert_gemv_nc_dev(const long long *table, const int *idx, const float *x,
                                         float *y, int K, int N, int n_exp, int toff,
                                         int per_expert, int C, int ld_x, int ld_idx, int ld_y,
                                         int qtype);
SCOREH_API int scoreh_expert_gate_up_silu_nc_dev(const long long *table, const int *idx,
                                                 const float *x, float *h, int K, int N,
                                                 int n_exp, int up_off, int C, int ld_x,
                                                 int ld_idx, int ld_h, int qtype);
SCOREH_API int scoreh_expert_gemv_dev(const long long *table, const int *idx, const float *x,
                                      float *y, int K, int N, int n_exp, int toff, int qtype,
                                      int per_expert);
/* Fused gate+up+SwiGLU: h[e,n] = silu(dot(Wg[n],x)) * dot(Wu[n],x); the table
 * is [gates(n_experts)|ups(n_experts)|downs(n_experts)] — up at
 * table[up_off + idx[e]] with up_off = n_experts (not the top-k count);
 * bit-identical to the split expert_gemv + silu_mul path. */
SCOREH_API int scoreh_expert_gemv_gate_up_silu_dev(const long long *table, const int *idx,
                                                   const float *x, float *h,
                                                   int K, int N, int n_exp, int up_off,
                                                   int qtype);
/* Expert gemv for Q4_K weights with block-level dp4a (Q8 activation). */
SCOREH_API int scoreh_expert_gemv_q4k_dev(const long long *table, const int *idx, const float *x,
                               float *y, int K, int N, int n_exp, int toff, int per_expert);
/* Expert gemv for IQ4_XS weights (block-level dot, Q8_1 activation, reference-faithful). */
SCOREH_API int scoreh_expert_gemv_iq4xs_dev(const long long *table, const int *idx, const float *x,
                               float *y, int K, int N, int n_exp, int toff, int per_expert);

/* CUDA graph capture/replay (M5c) 鈥?collapse a decode step's launches into one replay. */
/* Two capture slots: 0 = dense decode, 1 = sparse (QSA) decode. */
SCOREH_API int scoreh_graph_begin_slot(int slot);
SCOREH_API int scoreh_graph_begin_capture(void);
SCOREH_API int scoreh_graph_end_capture(void);
SCOREH_API int scoreh_graph_launch(void);
SCOREH_API int scoreh_graph_free(void);
SCOREH_API int scoreh_pos_bump_dev(long long *pos_dev, long long delta);
SCOREH_API int scoreh_kv_append_pos_dev(float *dst_base, const long long *pos_dev,
                                        const float *src, long long n);
SCOREH_API int scoreh_attention_pos_dev(const float *q, const float *K, const float *V,
                                        float *out, const long long *pos_dev, int n_head,
                                        int n_kv, int hd, float scale, int max_t);

/* f16 KV storage (plan C): same arithmetic, half the KV footprint. the reference engine's
 * default is F16 (kv_cache.cpp: kv_cache_format_default). K/V are __half here;
 * the outputs stay float32, so only the store loses precision. */
SCOREH_API int scoreh_kv_append_h_dev(void *dst_base, const float *src, int t, int n_elem);
SCOREH_API int scoreh_copy_bytes_dev(void *dst, const void *src, long long nbytes);

/* Q8_0 KV storage (plan C+): ggml Q8_0 blocks (34 bytes / 32 values), the reference engine's
 * 8-bit KV above 4K. n_elem must be a multiple of 32. */
/* Tensor-core GEMM: Q8_0 weights (raw blocks, row_bytes each) x f32
 * activations, f32 result, layout Y[tok * N + row]. */
/* Tensor-core GEMM over a repacked (SoA) Q8_0 matrix: int8[rows][nblk][32]
 * quants + half[rows][nblk] scales, 16-byte aligned blocks. */
SCOREH_API int scoreh_gemm_q8t_tc_dev(const void *qs, const void *ds, const float *x,
                                      float *y, int K, int N, int ncols);
SCOREH_API int scoreh_gemm_q8_tc_dev(const void *w_raw, int row_bytes, const float *x,
                                     float *y, int K, int N, int ncols);
/* rc273: bf16 tensor-core GEMM with fused scale+SiLU (HC down). W is row-major
 * bf16 [N][K]; x f32 [ncols][K]; y f32 [ncols][N] = silu(scale * W @ x). */
SCOREH_API int scoreh_gemm_bf16_silu_tc_dev(const uint16_t *dW, const float *dx,
                                            float *dy, int K, int N, int ncols,
                                            float scale);
/* rc274: tf32 tensor-core GEMM over f32 weights: W [N][K], X [ncols][K],
 * Y [ncols][N]; K multiple of 32.  Shared-expert gate/up/down fast path. */
SCOREH_API int scoreh_gemm_tf32_dev(const float *dW, const float *dx, float *dy,
                                    int K, int N, int ncols);
SCOREH_API int scoreh_kv_append_q8_dev(void *dst_base, const float *src, int t, int n_elem);
SCOREH_API int scoreh_kv_append_pos_q8_dev(void *dst_base, const long long *pos_dev,
                                           const float *src, int n_elem);
SCOREH_API int scoreh_attention_pos_q8_dev(const float *q, const void *K, const void *V,
                                           float *out, const long long *pos_dev, int n_head,
                                           int n_kv, int hd, float scale, int max_t,
                                           int row_bytes);
SCOREH_API int scoreh_qsa_gather_padded_q8_dev(const void *K, const void *V, float *Kg,
                                               float *Vg, const int *sel, int n_sel, int cr,
                                               int tail_start, int G, int cap_tok, int nkv_hd,
                                               int row_bytes);
SCOREH_API int scoreh_kv_append_pos_h_dev(void *dst_base, const long long *pos_dev,
                                          const float *src, long long n);
SCOREH_API int scoreh_attention_pos_h_dev(const float *q, const void *K, const void *V,
                                          float *out, const long long *pos_dev, int n_head,
                                          int n_kv, int hd, float scale, int max_t);
/* Sparse chain in f16: gather copies rows verbatim, masked attention reads half. */
SCOREH_API int scoreh_qsa_gather_padded_h16_dev(const void *K, const void *V, void *Kg, void *Vg,
                                                const int *sel, int n_sel, int cr,
                                                int tail_start, int G, int cap_tok, int nkv_hd,
                                                const int *qp);
/* Split-KV masked attention: per-segment P*V/max/sum, then a combine pass. */
SCOREH_API int scoreh_attention_masked_split_h_dev(const float *q, const void *K, const void *V,
                                                   float *pv, float *lout, float *mout,
                                                   float *out, int T, int valid, int n_head,
                                                   int n_kv, int hd, float scale, int S,
                                                   const int *qp);
/* QSA prompt attention (P1): sparse selected-block + partial-tail attention for
 * a chunk directly from the f16 KV cache (no Kg/Vg gather). One block per
 * (query, KV head); the eight GQA query heads of that KV head share each K/V
 * row. `sel` is [C][kmax]; query q (absolute position t0+q) uses
 * min(kmax, (t0+q+1)/cr) selected blocks plus its tail. Every row below t0+C
 * must still be in the GPU ring at its absolute index (no host tier, T <= W). */
SCOREH_API int scoreh_qsa_prompt_attn_h_dev(const float *q2d, const void *K,
                                            const void *V, const int *sel,
                                            float *out2d, int t0, int C,
                                            int n_head, int n_kv, int hd, float scale,
                                            int cr, int kmax);
/* Tiered QSA prompt attention (P1 for long chunks): same kernel on the f16
 * KV ring plus its mapped host mirror. The batch store leaves the ring holding
 * rows [t0+C-resident, t0+C); selected rows below that boundary are read from
 * the host mirror at their absolute index, newer ones from the ring at
 * orig % resident. C <= resident is required; the host rows must already be
 * mirrored by the caller. */
SCOREH_API int scoreh_qsa_prompt_attn_tiered_h_dev(
    const float *q2d, const void *Kgpu, const void *Vgpu, const void *Khost,
    const void *Vhost, const int *sel, float *out2d, int t0, int C, int n_head,
    int n_kv, int hd, float scale, int cr, int kmax, int resident);
/* rc272: same tiered P1, but old rows [0, gpu_start) are staged in a contiguous
 * GPU buffer (Kstage/Vstage, absolute row index) rather than read from the
 * mapped host mirror.  Allows the caller to pay one linear H2D copy per chunk
 * instead of the kernel's random host reads (T3 64K profile: 28.9s of 88s). */
SCOREH_API int scoreh_qsa_prompt_attn_staged_h_dev(
    const float *q2d, const void *Kgpu, const void *Vgpu, const void *Kstage,
    const void *Vstage, const int *sel, float *out2d, int t0, int C, int n_head,
    int n_kv, int hd, float scale, int cr, int kmax, int resident);
SCOREH_API int scoreh_attention_masked_h_dev(const float *q, const void *K, const void *V,
                                             float *out, int T, int valid, int n_head,
                                             int n_kv, int hd, float scale);
SCOREH_API int scoreh_qsa_gather_padded_h_dev(const void *K, const void *V, float *Kg,
                                              float *Vg, const int *sel, int n_sel, int cr,
                                              int tail_start, int G, int cap_tok, int nkv_hd,
                                              const int *qp);
/* Tiered QSA gather (P1b): the most recent `resident` rows live in a GPU ring
 * (row % resident); older rows live in the mapped host mirror at their absolute
 * row index. `gpu_start` is max(0, T - resident). */
SCOREH_API int scoreh_qsa_gather_tiered_h16_dev(
    const void *Kgpu, const void *Vgpu, const void *Khost, const void *Vhost,
    void *Kg, void *Vg, const int *sel, int n_sel, int cr, int tail_start, int G,
    int cap_tok, int nkv_hd, int gpu_start, int resident);
SCOREH_API int scoreh_qsa_gather_tiered_q8_dev(
    const void *Kgpu, const void *Vgpu, const void *Khost, const void *Vhost,
    float *Kg, float *Vg, const int *sel, int n_sel, int cr, int tail_start, int G,
    int cap_tok, int nkv_hd, int gpu_start, int resident, int row_bytes);

/* Spec-verify batched causal attention: k queries at positions t0..t0+k-1,
 * query i attends keys 0..t0+i (causal mask). q (k,n_head,hd), K/V (T,n_kv,hd),
 * out (k,n_head,hd). Grid = n_head*k blocks. */
/* f16 KV form of the batched verify attention (the KV cache default). */
SCOREH_API int scoreh_attention_verify_h_dev(const float *q, const void *K, const void *V,
                                             float *out, int k, int T, int t0, int n_head,
                                             int n_kv, int hd, float scale);
SCOREH_API int scoreh_attention_batch_dev(const float *q, const float *K, const float *V,
                                          float *out, int k, int T, int t0, int n_head,
                                          int n_kv, int hd, float scale);

/* Bytes per quantized block for a type id; 0 if unsupported. */
SCOREH_API int scoreh_block_bytes(int qtype);

/* Elements per quantized block for a type id; 0 if unsupported. */
SCOREH_API int scoreh_block_elems(int qtype);

/* Last error message on this thread (never NULL). */
SCOREH_API const char *scoreh_last_error(void);

/* Library build info: "ScoreH <version> cuda<runtime version>" static string. */
SCOREH_API const char *scoreh_build_info(void);

#ifdef __cplusplus
}
#endif

#endif /* SCOREH_H */
