// Paged attention through FlashInfer: workspace, plan (host-side scheduling,
// once per batch) and run (once per layer), for head_dim 128 and 256.
// kv_indices are page ids (page_size tokens per page). KV pool layout is paged
// NHD: [pages][page_size][kv_heads][head_dim].
#include <cmath>
#include <flashinfer/allocator.h>
#include <flashinfer/attention/decode.cuh>
#include <flashinfer/attention/default_decode_params.cuh>
#include <flashinfer/attention/default_prefill_params.cuh>
#include <flashinfer/attention/prefill.cuh>
#include <flashinfer/attention/scheduler.cuh>
#include <flashinfer/attention/variants.cuh>
#include <flashinfer/page.cuh>
#include <flashinfer/utils.cuh>
#include <type_traits>

#include "common.cuh"

using namespace flashinfer;

// Named namespace on purpose: nvcc's generated host stubs can't tell an
// anonymous namespace here apart from the ones inside FlashInfer's headers.
namespace rg_attn {

using Variant = DefaultAttention</*custom_mask=*/false, /*sliding_window=*/false,
                                 /*soft_cap=*/false, /*alibi=*/false>;
using PrefillParams = BatchPrefillPagedParams<DT, DT, DT, IdT>;
using DecodeParams = BatchDecodeParams<DT, DT, DT, IdT>;

struct State {
    uint32_t nq, nk, hd, page_size;
    void* float_ws;
    size_t float_bytes;
    void* int_ws;
    size_t int_bytes;
    void* int_ws_host;  // pinned
    PrefillPlanInfo prefill;
    DecodePlanInfo decode;
};

// Call f with head_dim as a compile-time constant.
template <class F>
cudaError_t by_head_dim(uint32_t hd, F&& f) {
    switch (hd) {
        case 128: return f(std::integral_constant<uint32_t, 128>{});
        case 256: return f(std::integral_constant<uint32_t, 256>{});
        default: return cudaErrorInvalidValue;
    }
}

inline paged_kv_t<DT, IdT> make_kv(const State* s, DT* k, DT* v, IdT* indices, IdT* indptr,
                                   IdT* last_page_len, uint32_t batch) {
    return paged_kv_t<DT, IdT>(s->nk, s->page_size, s->hd, batch, QKVLayout::kNHD, k, v,
                               indices, indptr, last_page_len);
}

template <uint32_t HD, MaskMode MASK, uint32_t TILE>
cudaError_t prefill_launch(PrefillParams& p, DT* tmp_v, float* tmp_s, cudaStream_t st) {
    return BatchPrefillWithPagedKVCacheDispatched<
        /*SAME_KV_STRIDES=*/true, TILE, HD, HD, PosEncodingMode::kNone,
        /*USE_FP16_QK_REDUCTION=*/false, MASK, /*USE_TOKEN_HEAD_SF=*/false, Variant,
        PrefillParams>(p, tmp_v, tmp_s, /*enable_pdl=*/false, st);
}

// Only the CTA tile sizes FlashInfer's planner picks for head_dim < 512.
template <uint32_t HD, MaskMode MASK>
cudaError_t prefill_tile(PrefillParams& p, int64_t tile, DT* tmp_v, float* tmp_s, cudaStream_t st) {
    switch (tile) {
        case 128: return prefill_launch<HD, MASK, 128>(p, tmp_v, tmp_s, st);
        case 64: return prefill_launch<HD, MASK, 64>(p, tmp_v, tmp_s, st);
        case 16: return prefill_launch<HD, MASK, 16>(p, tmp_v, tmp_s, st);
        default: return cudaErrorInvalidValue;
    }
}

template <class T>
T* ws(void* base, int64_t offset) {
    return GetPtrFromBaseOffset<T>(base, offset);
}

}  // namespace rg_attn

using rg_attn::State;

extern "C" {

State* rg_attn_create(uint32_t nq, uint32_t nk, uint32_t hd, uint32_t page_size, size_t float_bytes,
                      size_t int_bytes) {
    auto* s = new State{};
    s->nq = nq;
    s->nk = nk;
    s->hd = hd;
    s->page_size = page_size;
    s->float_bytes = float_bytes;
    s->int_bytes = int_bytes;
    if (cudaMalloc(&s->float_ws, float_bytes) != cudaSuccess ||
        cudaMalloc(&s->int_ws, int_bytes) != cudaSuccess ||
        cudaMallocHost(&s->int_ws_host, int_bytes) != cudaSuccess) {
        rg_set_error("rg_attn_create: out of memory");
        cudaFree(s->float_ws);
        cudaFree(s->int_ws);
        cudaFreeHost(s->int_ws_host);
        delete s;
        return nullptr;
    }
    return s;
}

void rg_attn_destroy(State* s) {
    if (!s) return;
    cudaFree(s->float_ws);
    cudaFree(s->int_ws);
    cudaFreeHost(s->int_ws_host);
    delete s;
}

// qo_indptr_h / kv_indptr_h: HOST arrays of length batch+1.
int rg_prefill_plan(State* s, IdT* qo_indptr_h, IdT* kv_indptr_h, uint32_t batch, uint32_t total_q,
                    bool cuda_graph, cudaStream_t st) {
    RG_TRY(PrefillPlan<IdT>(s->float_ws, s->float_bytes, s->int_ws, s->int_ws_host, s->int_bytes,
                            s->prefill, qo_indptr_h, kv_indptr_h, total_q, batch, s->nq, s->nk,
                            s->hd, s->hd, s->page_size, cuda_graph, /*sizeof_dtype_o=*/sizeof(DT),
                            /*window_left=*/-1, /*fixed_split_size=*/-1, /*disable_split_kv=*/false,
                            /*num_colocated_ctas=*/0, /*uniform_q_len=*/0,
                            /*fixed_uniform_q_len=*/false, st, /*kv_dtype_bytes=*/sizeof(DT)))
}

// q is read in place from the fused qkv buffer (row stride q_stride_n);
// o is [total_q, nq * hd]. All index arrays are DEVICE pointers.
int rg_prefill_run(State* s, DT* q, uint32_t q_stride_n, DT* k_cache, DT* v_cache, IdT* qo_indptr,
                   IdT* kv_indptr, IdT* kv_indices, IdT* last_page_len, DT* o, uint32_t batch,
                   bool causal, cudaStream_t st) {
    RG_TRY(rg_attn::by_head_dim(s->hd, [&](auto hd_c) {
        constexpr uint32_t HD = decltype(hd_c)::value;
        using namespace rg_attn;
        const PrefillPlanInfo& pi = s->prefill;
        PrefillParams p;
        p.q = q;
        p.paged_kv = make_kv(s, k_cache, v_cache, kv_indices, kv_indptr, last_page_len, batch);
        p.q_indptr = qo_indptr;
        p.o = o;
        p.lse = nullptr;
        p.num_qo_heads = s->nq;
        p.group_size = uint_fastdiv(s->nq / s->nk);
        p.q_stride_n = q_stride_n;
        p.q_stride_h = HD;
        p.window_left = -1;
        p.logits_soft_cap = 0.f;
        p.sm_scale = 1.f / sqrtf((float)HD);
        p.rope_rcp_scale = 1.f;
        p.rope_rcp_theta = 1.f;
        p.request_indices = ws<IdT>(s->int_ws, pi.request_indices_offset);
        p.qo_tile_indices = ws<IdT>(s->int_ws, pi.qo_tile_indices_offset);
        p.kv_tile_indices = ws<IdT>(s->int_ws, pi.kv_tile_indices_offset);
        p.o_indptr = ws<IdT>(s->int_ws, pi.o_indptr_offset);
        p.kv_chunk_size_ptr = ws<IdT>(s->int_ws, pi.kv_chunk_size_ptr_offset);
        DT* tmp_v = nullptr;
        float* tmp_s = nullptr;
        if (pi.split_kv) {
            p.merge_indptr = ws<IdT>(s->int_ws, pi.merge_indptr_offset);
            tmp_v = ws<DT>(s->float_ws, pi.v_offset);
            tmp_s = ws<float>(s->float_ws, pi.s_offset);
        }
        p.padded_batch_size = pi.padded_batch_size;
        p.max_total_num_rows = pi.total_num_rows;
        if (pi.enable_cuda_graph) {
            p.block_valid_mask = ws<bool>(s->int_ws, pi.block_valid_mask_offset);
            p.total_num_rows = ws<uint32_t>(s->int_ws, pi.total_num_rows_offset);
        }
        return causal ? prefill_tile<HD, MaskMode::kCausal>(p, pi.cta_tile_q, tmp_v, tmp_s, st)
                      : prefill_tile<HD, MaskMode::kNone>(p, pi.cta_tile_q, tmp_v, tmp_s, st);
    }))
}

// One query token per request. kv_indptr_h: HOST array of length batch+1.
int rg_decode_plan(State* s, IdT* kv_indptr_h, uint32_t batch, bool cuda_graph, cudaStream_t st) {
    RG_TRY(rg_attn::by_head_dim(s->hd, [&](auto hd_c) {
        constexpr uint32_t HD = decltype(hd_c)::value;
        using namespace rg_attn;
        cudaError_t status = cudaSuccess;
        DISPATCH_GQA_GROUP_SIZE(s->nq / s->nk, GROUP_SIZE, {
            auto est = BatchDecodeWithPagedKVCacheWorkEstimationDispatched<
                GROUP_SIZE, HD, PosEncodingMode::kNone, Variant, DecodeParams>;
            status = DecodePlan<HD, PosEncodingMode::kNone, Variant, DecodeParams>(
                s->float_ws, s->float_bytes, s->int_ws, s->int_ws_host, s->int_bytes, s->decode,
                kv_indptr_h, batch, s->nq, s->page_size, cuda_graph, st, est);
        });
        return status;
    }))
}

int rg_decode_run(State* s, DT* q, uint32_t q_stride_n, DT* k_cache, DT* v_cache, IdT* kv_indptr,
                  IdT* kv_indices, IdT* last_page_len, DT* o, uint32_t batch, cudaStream_t st) {
    RG_TRY(rg_attn::by_head_dim(s->hd, [&](auto hd_c) {
        constexpr uint32_t HD = decltype(hd_c)::value;
        using namespace rg_attn;
        const DecodePlanInfo& pi = s->decode;
        DecodeParams p;
        p.q = q;
        p.paged_kv = make_kv(s, k_cache, v_cache, kv_indices, kv_indptr, last_page_len, batch);
        p.o = o;
        p.lse = nullptr;
        p.num_qo_heads = s->nq;
        p.q_stride_n = q_stride_n;
        p.q_stride_h = HD;
        p.window_left = -1;
        p.logits_soft_cap = 0.f;
        p.sm_scale = 1.f / sqrtf((float)HD);
        p.rope_rcp_scale = 1.f;
        p.rope_rcp_theta = 1.f;
        p.request_indices = ws<IdT>(s->int_ws, pi.request_indices_offset);
        p.kv_tile_indices = ws<IdT>(s->int_ws, pi.kv_tile_indices_offset);
        p.o_indptr = ws<IdT>(s->int_ws, pi.o_indptr_offset);
        p.kv_chunk_size_ptr = ws<IdT>(s->int_ws, pi.kv_chunk_size_ptr_offset);
        DT* tmp_v = nullptr;
        float* tmp_s = nullptr;
        if (pi.split_kv) {
            tmp_v = ws<DT>(s->float_ws, pi.v_offset);
            tmp_s = ws<float>(s->float_ws, pi.s_offset);
            if (pi.enable_cuda_graph) p.block_valid_mask = ws<bool>(s->int_ws, pi.block_valid_mask_offset);
        }
        p.padded_batch_size = pi.padded_batch_size;
        return BatchDecodeWithPagedKVCacheDispatched<HD, PosEncodingMode::kNone, Variant>(
            p, tmp_v, tmp_s, /*enable_pdl=*/false, st);
    }))
}

}  // extern "C"
