// Elementwise / small ops: FlashInfer norms, RoPE, KV append, SiLU, sampling,
// plus a few tiny kernels of our own (embedding, argmax, i32 gather/scatter).
#include <algorithm>
#include <string>
#include <flashinfer/activation.cuh>
#include <flashinfer/norm.cuh>
#include <flashinfer/page.cuh>
#include <flashinfer/pos_enc.cuh>
#include <flashinfer/sampling.cuh>

#include "common.cuh"

using namespace flashinfer;

static thread_local std::string g_last_error;
void rg_set_error(const char* msg) { g_last_error = msg; }

__device__ __forceinline__ float rg_silu(const float& x) { return x / (1.f + __expf(-x)); }

extern "C" {

const char* rg_last_error() { return g_last_error.c_str(); }

// ---- norms (FlashInfer) ------------------------------------------------------

// out[r] = rmsnorm(x[r]) * w for `rows` rows of `d`; strides in elements.
int rg_rmsnorm(DT* x, DT* w, DT* out, uint32_t rows, uint32_t d, uint32_t x_stride,
               uint32_t out_stride, float eps, cudaStream_t st) {
    RG_TRY(norm::RMSNorm<DT>(x, w, out, rows, d, x_stride, out_stride, eps, false, st))
}

// Per-head norm, in place: x is [tokens, heads, d] with strides (stride_n, stride_h).
// Qwen3 q/k norm: d = head_dim. OLMoE full-projection norm: heads = 1, d = n*head_dim.
int rg_qk_rmsnorm(DT* x, DT* w, uint32_t tokens, uint32_t heads, uint32_t d, uint32_t stride_n,
                  uint32_t stride_h, float eps, cudaStream_t st) {
    RG_TRY(norm::QKRMSNorm<DT>(x, w, x, tokens, heads, d, stride_n, stride_h, stride_n, stride_h,
                               eps, false, st))
}

// residual += x; x = rmsnorm(residual) * w
int rg_fused_add_rmsnorm(DT* x, DT* residual, DT* w, uint32_t rows, uint32_t d, float eps,
                         cudaStream_t st) {
    RG_TRY(norm::FusedAddRMSNorm<DT>(x, residual, w, rows, d, d, d, eps, false, st))
}

// ---- RoPE (FlashInfer, NeoX / rotate-half, in place) -------------------------

int rg_rope(DT* q, DT* k, IdT* pos, uint32_t tokens, uint32_t nq, uint32_t nk,
            uint32_t rotary_dim, uint32_t head_dim, uint32_t q_stride_n, uint32_t k_stride_n,
            float theta, cudaStream_t st) {
    RG_TRY(BatchQKApplyRotaryPosIds<DT, IdT>(
        q, k, q, k, pos, tokens, nq, nk, rotary_dim, head_dim, q_stride_n, head_dim, k_stride_n,
        head_dim, q_stride_n, head_dim, k_stride_n, head_dim, /*interleave=*/false,
        /*rope_scale=*/1.f, theta, st))
}

// ---- KV append (FlashInfer) --------------------------------------------------

// Write `tokens` new K/V rows into the paged pool. batch_indices[t] = request
// index, positions[t] = position inside that request. kv_indptr / kv_indices
// must already cover the new positions (indices are page ids).
int rg_append_kv(DT* k_cache, DT* v_cache, uint32_t num_kv_heads, uint32_t head_dim,
                 uint32_t page_size, IdT* kv_indptr, IdT* kv_indices, IdT* last_page_len, uint32_t batch, DT* k,
                 DT* v, uint32_t kv_stride_n, IdT* batch_indices, IdT* positions,
                 uint32_t tokens, cudaStream_t st) {
    paged_kv_t<DT, IdT> kv(num_kv_heads, page_size, head_dim, batch, QKVLayout::kNHD, k_cache, v_cache,
                           kv_indices, kv_indptr, last_page_len);
    RG_TRY(AppendPagedKVCache<DT, IdT>(kv, k, v, batch_indices, positions, tokens, kv_stride_n,
                                       head_dim, kv_stride_n, head_dim, st))
}

// ---- SiLU * mul (FlashInfer kernel, launched here) ---------------------------

int rg_silu_and_mul(DT* out, DT* gate_up, uint32_t tokens, uint32_t d, cudaStream_t st) {
    if (tokens == 0) return 0;
    try {
        dim3 grid(tokens), block(std::min<uint32_t>(256, std::max<uint32_t>(32, d / 8)));
        if (d % 8 == 0) {
            activation::act_and_mul_kernel<DT, rg_silu, 8><<<grid, block, 0, st>>>(out, gate_up, d);
        } else if (d % 2 == 0) {
            activation::act_and_mul_kernel<DT, rg_silu, 2><<<grid, block, 0, st>>>(out, gate_up, d);
        } else {
            activation::act_and_mul_kernel<DT, rg_silu, 1><<<grid, block, 0, st>>>(out, gate_up, d);
        }
    } catch (const std::exception& ex) {
        rg_set_error(ex.what());
        return -1;
    }
    RG_TRY(cudaGetLastError())
}

}  // extern "C"

// ---- our own: embedding gather + greedy argmax -------------------------------

__global__ void embedding_kernel(DT* out, const DT* table, const IdT* ids, uint32_t hidden) {
    size_t t = blockIdx.x;
    const DT* row = table + (size_t)ids[t] * hidden;
    for (uint32_t i = threadIdx.x; i < hidden; i += blockDim.x) out[t * hidden + i] = row[i];
}

__global__ void argmax_kernel(IdT* out, const DT* logits, uint32_t vocab) {
    const DT* row = logits + (size_t)blockIdx.x * vocab;
    float best = -INFINITY;
    int bi = 0x7fffffff;
    for (uint32_t i = threadIdx.x; i < vocab; i += blockDim.x) {
        float v = __bfloat162float(row[i]);
        if (v > best) { best = v; bi = (int)i; }
    }
    __shared__ float sv[32];
    __shared__ int si[32];
    int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    for (int o = 16; o > 0; o >>= 1) {
        float ov = __shfl_xor_sync(0xffffffff, best, o);
        int oi = __shfl_xor_sync(0xffffffff, bi, o);
        if (ov > best || (ov == best && oi < bi)) { best = ov; bi = oi; }
    }
    if (lane == 0) { sv[warp] = best; si[warp] = bi; }
    __syncthreads();
    if (warp == 0) {
        int nwarps = (blockDim.x + 31) >> 5;
        best = lane < nwarps ? sv[lane] : -INFINITY;
        bi = lane < nwarps ? si[lane] : 0x7fffffff;
        for (int o = 16; o > 0; o >>= 1) {
            float ov = __shfl_xor_sync(0xffffffff, best, o);
            int oi = __shfl_xor_sync(0xffffffff, bi, o);
            if (ov > best || (ov == best && oi < bi)) { best = ov; bi = oi; }
        }
        if (lane == 0) out[blockIdx.x] = bi;
    }
}

// log softmax(logits / T)[ids[row]], one block per row: the sampled token's
// log-probability under the distribution it was drawn from (T = the request's
// temperature, 1 for greedy). What RL's importance ratio calls the behavior
// policy. (Top-k / top-p truncation is not renormalized: the trainer scores
// tokens against the same full distribution.)
__global__ void token_logprob_kernel(float* out, const DT* logits, const IdT* ids, const float* temperature,
                                     uint32_t vocab) {
    const DT* row = logits + (size_t)blockIdx.x * vocab;
    const float inv_t = 1.f / fmaxf(temperature[blockIdx.x], 1e-6f);
    __shared__ float red[32];
    __shared__ float bcast;
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, nwarps = (blockDim.x + 31) >> 5;

    float m = -INFINITY;
    for (uint32_t i = threadIdx.x; i < vocab; i += blockDim.x) m = fmaxf(m, __bfloat162float(row[i]) * inv_t);
    for (int o = 16; o > 0; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffff, m, o));
    if (lane == 0) red[warp] = m;
    __syncthreads();
    if (warp == 0) {
        m = lane < nwarps ? red[lane] : -INFINITY;
        for (int o = 16; o > 0; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffff, m, o));
        if (lane == 0) bcast = m;
    }
    __syncthreads();
    m = bcast;

    float sum = 0.f;
    for (uint32_t i = threadIdx.x; i < vocab; i += blockDim.x) sum += __expf(__bfloat162float(row[i]) * inv_t - m);
    for (int o = 16; o > 0; o >>= 1) sum += __shfl_xor_sync(0xffffffff, sum, o);
    __syncthreads();  // everyone is done reading red[] from the max pass
    if (lane == 0) red[warp] = sum;
    __syncthreads();
    if (threadIdx.x == 0) {
        float total = 0.f;
        for (int w = 0; w < nwarps; ++w) total += red[w];
        out[blockIdx.x] = __bfloat162float(row[ids[blockIdx.x]]) * inv_t - m - logf(total);
    }
}

extern "C" {

int rg_token_logprob(float* out, DT* logits, IdT* ids, float* temperature, uint32_t batch, uint32_t vocab,
                     cudaStream_t st) {
    if (batch == 0) return 0;
    token_logprob_kernel<<<batch, 1024, 0, st>>>(out, logits, ids, temperature, vocab);
    RG_TRY(cudaGetLastError())
}

int rg_embedding(DT* out, DT* table, IdT* ids, uint32_t tokens, uint32_t hidden,
                 cudaStream_t st) {
    if (tokens == 0) return 0;
    embedding_kernel<<<tokens, 256, 0, st>>>(out, table, ids, hidden);
    RG_TRY(cudaGetLastError())
}

int rg_argmax(IdT* out, DT* logits, uint32_t batch, uint32_t vocab, cudaStream_t st) {
    if (batch == 0) return 0;
    argmax_kernel<<<batch, 1024, 0, st>>>(out, logits, vocab);
    RG_TRY(cudaGetLastError())
}

}  // extern "C"

// ---- our own: i32 token-table gather/scatter, bf16 -> f32 ---------------------

__global__ void gather_i32_kernel(IdT* out, const IdT* table, const IdT* idx, uint32_t n) {
    uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = table[idx[i]];
}

// idx < 0 = skip (chunked-prefill requests produce no token)
__global__ void scatter_i32_kernel(IdT* table, const IdT* idx, const IdT* src, uint32_t n) {
    uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n && idx[i] >= 0) table[idx[i]] = src[i];
}

__global__ void bf16_to_f32_kernel(float* out, const DT* in, size_t n) {
    for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < n;
         i += (size_t)gridDim.x * blockDim.x)
        out[i] = __bfloat162float(in[i]);
}

extern "C" {

int rg_gather_i32(IdT* out, IdT* table, IdT* idx, uint32_t n, cudaStream_t st) {
    if (n == 0) return 0;
    gather_i32_kernel<<<(n + 255) / 256, 256, 0, st>>>(out, table, idx, n);
    RG_TRY(cudaGetLastError())
}

int rg_scatter_i32(IdT* table, IdT* idx, IdT* src, uint32_t n, cudaStream_t st) {
    if (n == 0) return 0;
    scatter_i32_kernel<<<(n + 255) / 256, 256, 0, st>>>(table, idx, src, n);
    RG_TRY(cudaGetLastError())
}

// ---- sampling (FlashInfer) ---------------------------------------------------
// logits(bf16) -> f32 -> softmax(logits / T) -> top-k/top-p sample, one row per request.
// Greedy rows come in as T=1, k=1. logits_f / probs: [batch, vocab] scratch.
// valid: [batch] bool scratch - FlashInfer writes valid[row] unconditionally.
int rg_sample(IdT* out, bool* valid, DT* logits, float* logits_f, float* probs, float* temperature,
              IdT* top_k, float* top_p, uint32_t batch, uint32_t vocab, uint64_t seed,
              uint64_t offset, cudaStream_t st) {
    if (batch == 0) return 0;
    size_t n = (size_t)batch * vocab;
    uint32_t blocks = (uint32_t)std::min<size_t>((n + 255) / 256, 4096);
    bf16_to_f32_kernel<<<blocks, 256, 0, st>>>(logits_f, logits, n);
    RG_TRY([&]() -> cudaError_t {
        cudaError_t e = cudaGetLastError();
        if (e != cudaSuccess) return e;
        e = sampling::OnlineSoftmax<float>(logits_f, probs, batch, vocab, temperature, 1.f,
                                           nullptr, 0, /*enable_pdl=*/false, st);
        if (e != cudaSuccess) return e;
        return sampling::TopKTopPSamplingFromProb<float, IdT>(
            probs, top_k, top_p, out, valid, /*indices=*/nullptr, batch,
            /*top_k_val=*/0, /*top_p_val=*/1.f, vocab, /*deterministic=*/false,
            /*seed_arr=*/nullptr, seed, /*offset_arr=*/nullptr, offset, st);
    }())
}

}  // extern "C"
