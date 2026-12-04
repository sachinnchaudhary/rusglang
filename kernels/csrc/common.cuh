#pragma once
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <cstdint>
#include <exception>

using DT = __nv_bfloat16;  // activations, weights, KV
using IdT = int32_t;       // token ids / indices

// The one error path: C++ exceptions must not cross into Rust, so every
// extern "C" entry point returns 0 on success, or an error code with the
// message kept for rg_last_error().
void rg_set_error(const char* msg);

#define RG_TRY(...)                                \
    try {                                          \
        cudaError_t _e = (__VA_ARGS__);            \
        if (_e != cudaSuccess) {                   \
            rg_set_error(cudaGetErrorString(_e));  \
            return (int)_e;                        \
        }                                          \
        return 0;                                  \
    } catch (const std::exception& ex) {           \
        rg_set_error(ex.what());                   \
        return -1;                                 \
    }
