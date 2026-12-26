// Standalone native CUDA C decode GEMV kernels for Track 4E (zero PyTorch C++ headers).
// Supports:
//   1. packed_2bit_ternary_gemv_{f32,bf16}: 4 ternary weights {-1,0,+1} per uint8 byte (2.00 b/w)
//   2. base3_ternary_gemv_{f32,bf16}:       5 ternary weights {-1,0,+1} per uint8 byte (1.60 b/w)
//      using zero-LUT pure-register exact div3: ((v * 171u) >> 9) == v / 3 for all v in [0..255].
//   3. int4_group_gemv_{f32,bf16}:          2 signed INT4 weights [-7,+7] per uint8 byte + per-group BF16/F32 scales
//      for quantized tied lm_head decoding without HBM BF16 weight materialization.

#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <stdint.h>

#ifdef _WIN32
#define R4E_EXPORT extern "C" __declspec(dllexport)
#else
#define R4E_EXPORT extern "C" __attribute__((visibility("default")))
#endif

static constexpr int R4E_WARP_SIZE = 32;
static constexpr int R4E_WARPS_PER_BLOCK = 4;
static constexpr int R4E_THREADS = R4E_WARP_SIZE * R4E_WARPS_PER_BLOCK;
static constexpr int R4E_MAX_SMEM_K = 10240;  // 40 KB FP32 shared X cache (fits all SM >= 7.0)

__device__ __forceinline__ float r4e_warp_sum(float val) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        val += __shfl_down_sync(0xffffffffu, val, offset);
    }
    return val;
}

template <typename T>
__device__ __forceinline__ float r4e_to_f32(T v);

template <>
__device__ __forceinline__ float r4e_to_f32<float>(float v) {
    return v;
}

template <>
__device__ __forceinline__ float r4e_to_f32<__nv_bfloat16>(__nv_bfloat16 v) {
    return __bfloat162float(v);
}

template <typename T>
__device__ __forceinline__ T r4e_from_f32(float v);

template <>
__device__ __forceinline__ float r4e_from_f32<float>(float v) {
    return v;
}

template <>
__device__ __forceinline__ __nv_bfloat16 r4e_from_f32<__nv_bfloat16>(float v) {
    return __float2bfloat16(v);
}

// ============================================================================
// Kernel 1: Fused Register-Unpacked 2-Bit Ternary GEMV (4 trits/byte, 2.00 b/w)
// Encoding: code in {0, 1, 2} -> ternary weight (code - 1) in {-1, 0, +1}.
// ============================================================================
template <typename ScalarT, bool USE_SMEM>
__global__ void packed_2bit_ternary_gemv_kernel(
    const ScalarT* __restrict__ x_in,
    const uint8_t* __restrict__ w_packed,
    const ScalarT* __restrict__ bias,
    ScalarT* __restrict__ y_out,
    int M,
    int N,
    int K,
    int packed_cols
) {
    extern __shared__ float smem_x[];

    const int m = (int)blockIdx.y;
    const int warp_id = (int)threadIdx.x >> 5;
    const int lane = (int)threadIdx.x & 31;
    const int n = (int)blockIdx.x * R4E_WARPS_PER_BLOCK + warp_id;

    const ScalarT* x_row = x_in + (size_t)m * (size_t)K;
    if constexpr (USE_SMEM) {
        for (int k = (int)threadIdx.x; k < K; k += R4E_THREADS) {
            smem_x[k] = r4e_to_f32(x_row[k]);
        }
        __syncthreads();
    }

    if (n >= N) return;

    const uint8_t* w_row = w_packed + (size_t)n * (size_t)packed_cols;
    float acc = 0.0f;

    // Fast 4-byte vectorized path (16 ternary weights per uint32 load) when row pointer is aligned
    const bool aligned4 = ((((uintptr_t)w_row) & 3u) == 0u);
    const int full_words = aligned4 ? (K >> 4) : 0;  // K / 16 complete 16-trit words
    if (full_words > 0) {
        const uint32_t* w_row_u32 = reinterpret_cast<const uint32_t*>(w_row);
        for (int wi = lane; wi < full_words; wi += R4E_WARP_SIZE) {
            const uint32_t word = __ldg(w_row_u32 + wi);
            const int base_k = wi << 4;
            #pragma unroll
            for (int t = 0; t < 16; ++t) {
                const int q = (int)((word >> (t * 2)) & 3u) - 1;
                const float xv = USE_SMEM ? smem_x[base_k + t] : r4e_to_f32(__ldg(x_row + base_k + t));
                acc = fmaf((float)q, xv, acc);
            }
        }
    }

    // Remaining packed bytes (including all bytes if row wasn't 4-byte aligned, plus tail)
    const int start_byte = full_words << 2;
    for (int bi = start_byte + lane; bi < packed_cols; bi += R4E_WARP_SIZE) {
        const uint32_t b = (uint32_t)__ldg(w_row + bi);
        const int base_k = bi << 2;
        if (base_k + 3 < K) {
            const float x0 = USE_SMEM ? smem_x[base_k + 0] : r4e_to_f32(__ldg(x_row + base_k + 0));
            const float x1 = USE_SMEM ? smem_x[base_k + 1] : r4e_to_f32(__ldg(x_row + base_k + 1));
            const float x2 = USE_SMEM ? smem_x[base_k + 2] : r4e_to_f32(__ldg(x_row + base_k + 2));
            const float x3 = USE_SMEM ? smem_x[base_k + 3] : r4e_to_f32(__ldg(x_row + base_k + 3));
            acc = fmaf((float)((int)(b & 3u) - 1), x0, acc);
            acc = fmaf((float)((int)((b >> 2) & 3u) - 1), x1, acc);
            acc = fmaf((float)((int)((b >> 4) & 3u) - 1), x2, acc);
            acc = fmaf((float)((int)((b >> 6) & 3u) - 1), x3, acc);
        } else {
            #pragma unroll
            for (int t = 0; t < 4; ++t) {
                const int k = base_k + t;
                if (k < K) {
                    const int q = (int)((b >> (t * 2)) & 3u) - 1;
                    const float xv = USE_SMEM ? smem_x[k] : r4e_to_f32(__ldg(x_row + k));
                    acc = fmaf((float)q, xv, acc);
                }
            }
        }
    }

    acc = r4e_warp_sum(acc);
    if (lane == 0) {
        if (bias != nullptr) {
            acc += r4e_to_f32(__ldg(bias + n));
        }
        y_out[(size_t)m * (size_t)N + (size_t)n] = r4e_from_f32<ScalarT>(acc);
    }
}

// ============================================================================
// Kernel 2: Fused Register-Unpacked Base-3 Ternary GEMV (5 trits/byte, 1.60 b/w)
// Exact magic-constant integer division: ((v * 171u) >> 9) == v / 3 for all v in [0..255].
// ============================================================================
template <typename ScalarT, bool USE_SMEM>
__global__ void base3_ternary_gemv_kernel(
    const ScalarT* __restrict__ x_in,
    const uint8_t* __restrict__ w_base3,
    const ScalarT* __restrict__ bias,
    ScalarT* __restrict__ y_out,
    int M,
    int N,
    int K,
    int packed_cols
) {
    extern __shared__ float smem_x[];

    const int m = (int)blockIdx.y;
    const int warp_id = (int)threadIdx.x >> 5;
    const int lane = (int)threadIdx.x & 31;
    const int n = (int)blockIdx.x * R4E_WARPS_PER_BLOCK + warp_id;

    const ScalarT* x_row = x_in + (size_t)m * (size_t)K;
    if constexpr (USE_SMEM) {
        for (int k = (int)threadIdx.x; k < K; k += R4E_THREADS) {
            smem_x[k] = r4e_to_f32(x_row[k]);
        }
        __syncthreads();
    }

    if (n >= N) return;

    const uint8_t* w_row = w_base3 + (size_t)n * (size_t)packed_cols;
    float acc = 0.0f;

    const int full_bytes = K / 5;
    for (int bi = lane; bi < full_bytes; bi += R4E_WARP_SIZE) {
        const unsigned int v = (unsigned int)__ldg(w_row + bi);
        const unsigned int q0 = (v * 171u) >> 9;
        const int d0 = (int)(v - 3u * q0) - 1;
        const unsigned int q1 = (q0 * 171u) >> 9;
        const int d1 = (int)(q0 - 3u * q1) - 1;
        const unsigned int q2 = (q1 * 171u) >> 9;
        const int d2 = (int)(q1 - 3u * q2) - 1;
        const unsigned int q3 = (q2 * 171u) >> 9;
        const int d3 = (int)(q2 - 3u * q3) - 1;
        const int d4 = (int)q3 - 1;

        const int base_k = bi * 5;
        const float x0 = USE_SMEM ? smem_x[base_k + 0] : r4e_to_f32(__ldg(x_row + base_k + 0));
        const float x1 = USE_SMEM ? smem_x[base_k + 1] : r4e_to_f32(__ldg(x_row + base_k + 1));
        const float x2 = USE_SMEM ? smem_x[base_k + 2] : r4e_to_f32(__ldg(x_row + base_k + 2));
        const float x3 = USE_SMEM ? smem_x[base_k + 3] : r4e_to_f32(__ldg(x_row + base_k + 3));
        const float x4 = USE_SMEM ? smem_x[base_k + 4] : r4e_to_f32(__ldg(x_row + base_k + 4));

        acc = fmaf((float)d0, x0, acc);
        acc = fmaf((float)d1, x1, acc);
        acc = fmaf((float)d2, x2, acc);
        acc = fmaf((float)d3, x3, acc);
        acc = fmaf((float)d4, x4, acc);
    }

    // Tail byte when K % 5 != 0 (handled cleanly by lane 0)
    if (full_bytes < packed_cols && lane == 0) {
        const unsigned int v = (unsigned int)__ldg(w_row + full_bytes);
        const unsigned int q0 = (v * 171u) >> 9;
        const int d0 = (int)(v - 3u * q0) - 1;
        const unsigned int q1 = (q0 * 171u) >> 9;
        const int d1 = (int)(q0 - 3u * q1) - 1;
        const unsigned int q2 = (q1 * 171u) >> 9;
        const int d2 = (int)(q1 - 3u * q2) - 1;
        const unsigned int q3 = (q2 * 171u) >> 9;
        const int d3 = (int)(q2 - 3u * q3) - 1;
        const int d4 = (int)q3 - 1;
        const int ds[5] = {d0, d1, d2, d3, d4};
        const int base_k = full_bytes * 5;
        #pragma unroll
        for (int t = 0; t < 5; ++t) {
            const int k = base_k + t;
            if (k < K) {
                const float xv = USE_SMEM ? smem_x[k] : r4e_to_f32(__ldg(x_row + k));
                acc = fmaf((float)ds[t], xv, acc);
            }
        }
    }

    acc = r4e_warp_sum(acc);
    if (lane == 0) {
        if (bias != nullptr) {
            acc += r4e_to_f32(__ldg(bias + n));
        }
        y_out[(size_t)m * (size_t)N + (size_t)n] = r4e_from_f32<ScalarT>(acc);
    }
}

// ============================================================================
// Kernel 3: Fused Register-Unpacked Group-Wise Symmetric INT4 GEMV (for lm_head)
// Encoding: 2 nibbles/uint8: lo = (q0 + 8) in [1..15], hi = (q1 + 8) in [1..15],
//           q in [-7, +7], w_approx = q * scales[n, k / group_size].
// ============================================================================
template <typename ScalarT, bool USE_SMEM>
__global__ void int4_group_gemv_kernel(
    const ScalarT* __restrict__ x_in,
    const uint8_t* __restrict__ w_int4,
    const ScalarT* __restrict__ scales,
    const ScalarT* __restrict__ bias,
    ScalarT* __restrict__ y_out,
    int M,
    int N,
    int K,
    int packed_cols,
    int group_size,
    int num_groups
) {
    extern __shared__ float smem_x[];

    const int m = (int)blockIdx.y;
    const int warp_id = (int)threadIdx.x >> 5;
    const int lane = (int)threadIdx.x & 31;
    const int n = (int)blockIdx.x * R4E_WARPS_PER_BLOCK + warp_id;

    const ScalarT* x_row = x_in + (size_t)m * (size_t)K;
    if constexpr (USE_SMEM) {
        for (int k = (int)threadIdx.x; k < K; k += R4E_THREADS) {
            smem_x[k] = r4e_to_f32(x_row[k]);
        }
        __syncthreads();
    }

    if (n >= N) return;

    const uint8_t* w_row = w_int4 + (size_t)n * (size_t)packed_cols;
    const ScalarT* s_row = scales + (size_t)n * (size_t)num_groups;
    float acc = 0.0f;

    for (int bi = lane; bi < packed_cols; bi += R4E_WARP_SIZE) {
        const uint32_t b = (uint32_t)__ldg(w_row + bi);
        const int k0 = bi << 1;
        const int k1 = k0 + 1;
        const int q0 = (int)(b & 0x0Fu) - 8;
        const float s0 = r4e_to_f32(__ldg(s_row + (k0 / group_size)));
        const float x0 = USE_SMEM ? smem_x[k0] : r4e_to_f32(__ldg(x_row + k0));
        acc = fmaf((float)q0 * s0, x0, acc);
        if (k1 < K) {
            const int q1 = (int)((b >> 4) & 0x0Fu) - 8;
            const float s1 = (k1 / group_size == k0 / group_size)
                ? s0
                : r4e_to_f32(__ldg(s_row + (k1 / group_size)));
            const float x1 = USE_SMEM ? smem_x[k1] : r4e_to_f32(__ldg(x_row + k1));
            acc = fmaf((float)q1 * s1, x1, acc);
        }
    }

    acc = r4e_warp_sum(acc);
    if (lane == 0) {
        if (bias != nullptr) {
            acc += r4e_to_f32(__ldg(bias + n));
        }
        y_out[(size_t)m * (size_t)N + (size_t)n] = r4e_from_f32<ScalarT>(acc);
    }
}

// ============================================================================
// C Export Launchers
// ============================================================================
template <typename ScalarT>
static int launch_packed_2bit(
    const void* x_in,
    const uint8_t* w_packed,
    const void* bias,
    void* y_out,
    int M,
    int N,
    int K,
    cudaStream_t stream
) {
    if (M <= 0 || N <= 0 || K <= 0) return 0;
    const int packed_cols = (K + 3) / 4;
    const dim3 grid((unsigned int)((N + R4E_WARPS_PER_BLOCK - 1) / R4E_WARPS_PER_BLOCK), (unsigned int)M);
    const dim3 block(R4E_THREADS);
    if (K <= R4E_MAX_SMEM_K) {
        const size_t smem_bytes = (size_t)K * sizeof(float);
        packed_2bit_ternary_gemv_kernel<ScalarT, true><<<grid, block, smem_bytes, stream>>>(
            static_cast<const ScalarT*>(x_in),
            w_packed,
            static_cast<const ScalarT*>(bias),
            static_cast<ScalarT*>(y_out),
            M, N, K, packed_cols
        );
    } else {
        packed_2bit_ternary_gemv_kernel<ScalarT, false><<<grid, block, 0, stream>>>(
            static_cast<const ScalarT*>(x_in),
            w_packed,
            static_cast<const ScalarT*>(bias),
            static_cast<ScalarT*>(y_out),
            M, N, K, packed_cols
        );
    }
    return (cudaGetLastError() == cudaSuccess) ? 0 : -1;
}

template <typename ScalarT>
static int launch_base3(
    const void* x_in,
    const uint8_t* w_base3,
    const void* bias,
    void* y_out,
    int M,
    int N,
    int K,
    cudaStream_t stream
) {
    if (M <= 0 || N <= 0 || K <= 0) return 0;
    const int packed_cols = (K + 4) / 5;
    const dim3 grid((unsigned int)((N + R4E_WARPS_PER_BLOCK - 1) / R4E_WARPS_PER_BLOCK), (unsigned int)M);
    const dim3 block(R4E_THREADS);
    if (K <= R4E_MAX_SMEM_K) {
        const size_t smem_bytes = (size_t)K * sizeof(float);
        base3_ternary_gemv_kernel<ScalarT, true><<<grid, block, smem_bytes, stream>>>(
            static_cast<const ScalarT*>(x_in),
            w_base3,
            static_cast<const ScalarT*>(bias),
            static_cast<ScalarT*>(y_out),
            M, N, K, packed_cols
        );
    } else {
        base3_ternary_gemv_kernel<ScalarT, false><<<grid, block, 0, stream>>>(
            static_cast<const ScalarT*>(x_in),
            w_base3,
            static_cast<const ScalarT*>(bias),
            static_cast<ScalarT*>(y_out),
            M, N, K, packed_cols
        );
    }
    return (cudaGetLastError() == cudaSuccess) ? 0 : -1;
}

template <typename ScalarT>
static int launch_int4_group(
    const void* x_in,
    const uint8_t* w_int4,
    const void* scales,
    const void* bias,
    void* y_out,
    int M,
    int N,
    int K,
    int group_size,
    cudaStream_t stream
) {
    if (M <= 0 || N <= 0 || K <= 0 || group_size <= 0) return 0;
    const int packed_cols = (K + 1) / 2;
    const int num_groups = (K + group_size - 1) / group_size;
    const dim3 grid((unsigned int)((N + R4E_WARPS_PER_BLOCK - 1) / R4E_WARPS_PER_BLOCK), (unsigned int)M);
    const dim3 block(R4E_THREADS);
    if (K <= R4E_MAX_SMEM_K) {
        const size_t smem_bytes = (size_t)K * sizeof(float);
        int4_group_gemv_kernel<ScalarT, true><<<grid, block, smem_bytes, stream>>>(
            static_cast<const ScalarT*>(x_in),
            w_int4,
            static_cast<const ScalarT*>(scales),
            static_cast<const ScalarT*>(bias),
            static_cast<ScalarT*>(y_out),
            M, N, K, packed_cols, group_size, num_groups
        );
    } else {
        int4_group_gemv_kernel<ScalarT, false><<<grid, block, 0, stream>>>(
            static_cast<const ScalarT*>(x_in),
            w_int4,
            static_cast<const ScalarT*>(scales),
            static_cast<const ScalarT*>(bias),
            static_cast<ScalarT*>(y_out),
            M, N, K, packed_cols, group_size, num_groups
        );
    }
    return (cudaGetLastError() == cudaSuccess) ? 0 : -1;
}

R4E_EXPORT int r4e_packed_2bit_ternary_gemv_f32(
    const void* x_in, const uint8_t* w_packed, const void* bias, void* y_out,
    int M, int N, int K, void* stream
) {
    return launch_packed_2bit<float>(x_in, w_packed, bias, y_out, M, N, K, static_cast<cudaStream_t>(stream));
}

R4E_EXPORT int r4e_packed_2bit_ternary_gemv_bf16(
    const void* x_in, const uint8_t* w_packed, const void* bias, void* y_out,
    int M, int N, int K, void* stream
) {
    return launch_packed_2bit<__nv_bfloat16>(x_in, w_packed, bias, y_out, M, N, K, static_cast<cudaStream_t>(stream));
}

R4E_EXPORT int r4e_base3_ternary_gemv_f32(
    const void* x_in, const uint8_t* w_base3, const void* bias, void* y_out,
    int M, int N, int K, void* stream
) {
    return launch_base3<float>(x_in, w_base3, bias, y_out, M, N, K, static_cast<cudaStream_t>(stream));
}

R4E_EXPORT int r4e_base3_ternary_gemv_bf16(
    const void* x_in, const uint8_t* w_base3, const void* bias, void* y_out,
    int M, int N, int K, void* stream
) {
    return launch_base3<__nv_bfloat16>(x_in, w_base3, bias, y_out, M, N, K, static_cast<cudaStream_t>(stream));
}

// ============================================================================
// Kernel 4: Multiplication-Free T-MAC 4-Trit Tiled SMEM Sum-LUT Ternary GEMV
// Encoding: 4 ternary weights (q0,q1,q2,q3 in {-1,0,+1}) stored as base-3 index
//           idx = (q0+1) + 3*(q1+1) + 9*(q2+1) + 27*(q3+1) in [0..80] (1 byte/4 trits).
// Inner loop executes ZERO multiplications and ZERO bit-unpacking: acc += s_lut[g][idx].
// ============================================================================
static constexpr int TMAC_WARPS_PER_BLOCK = 8;
static constexpr int TMAC_THREADS = R4E_WARP_SIZE * TMAC_WARPS_PER_BLOCK;  // 256
static constexpr int TMAC_GROUPS_PER_TILE = 64;                            // 256 activations/tile
static constexpr int TMAC_LUT_STRIDE = 81;                                 // 3^4 = 81 sums/group

template <typename ScalarT>
__global__ void tmac_lut_ternary_gemv_kernel(
    const ScalarT* __restrict__ x_in,
    const uint8_t* __restrict__ w_tmac,
    const ScalarT* __restrict__ bias,
    ScalarT* __restrict__ y_out,
    int M,
    int N,
    int K,
    int num_groups
) {
    // 64 * 81 * 4 bytes = 20,736 bytes shared memory (amortized across 8 output rows/block)
    __shared__ float s_lut[TMAC_GROUPS_PER_TILE * TMAC_LUT_STRIDE];

    const int m = (int)blockIdx.y;
    const int tid = (int)threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int n = (int)blockIdx.x * TMAC_WARPS_PER_BLOCK + warp_id;

    const ScalarT* x_row = x_in + (size_t)m * (size_t)K;
    const uint8_t* w_row = (n < N) ? (w_tmac + (size_t)n * (size_t)num_groups) : nullptr;
    float acc = 0.0f;

    for (int g_tile = 0; g_tile < num_groups; g_tile += TMAC_GROUPS_PER_TILE) {
        const int tile_groups = min(TMAC_GROUPS_PER_TILE, num_groups - g_tile);

        // Cooperatively build multiplication-free 81-entry sum tables for this tile's groups.
        // 256 threads / 64 groups = 4 threads per group (each thread builds ~20 entries via pure +/-).
        const int total_entries = tile_groups * TMAC_LUT_STRIDE;
        for (int flat = tid; flat < total_entries; flat += TMAC_THREADS) {
            const int g_loc = flat / TMAC_LUT_STRIDE;
            const int idx = flat - g_loc * TMAC_LUT_STRIDE;
            const int base_k = (g_tile + g_loc) << 2;

            const float x0 = (base_k + 0 < K) ? r4e_to_f32(__ldg(x_row + base_k + 0)) : 0.0f;
            const float x1 = (base_k + 1 < K) ? r4e_to_f32(__ldg(x_row + base_k + 1)) : 0.0f;
            const float x2 = (base_k + 2 < K) ? r4e_to_f32(__ldg(x_row + base_k + 2)) : 0.0f;
            const float x3 = (base_k + 3 < K) ? r4e_to_f32(__ldg(x_row + base_k + 3)) : 0.0f;

            // Exact magic div3 for idx in [0..80] -> 4 trits in {0, 1, 2} mapped via +/-/0 (ZERO mul!)
            const unsigned int u0 = (unsigned int)idx;
            const unsigned int q0 = (u0 * 171u) >> 9;
            const int r0 = (int)(u0 - 3u * q0);
            const unsigned int q1 = (q0 * 171u) >> 9;
            const int r1 = (int)(q0 - 3u * q1);
            const unsigned int q2 = (q1 * 171u) >> 9;
            const int r2 = (int)(q1 - 3u * q2);
            const int r3 = (int)q2;

            float sum = 0.0f;
            sum += (r0 == 2) ? x0 : ((r0 == 0) ? -x0 : 0.0f);
            sum += (r1 == 2) ? x1 : ((r1 == 0) ? -x1 : 0.0f);
            sum += (r2 == 2) ? x2 : ((r2 == 0) ? -x2 : 0.0f);
            sum += (r3 == 2) ? x3 : ((r3 == 0) ? -x3 : 0.0f);
            s_lut[flat] = sum;
        }
        __syncthreads();

        if (n < N) {
            // Pure table-lookup accumulation: ZERO multiplies, ZERO bit-unpacking!
            for (int g_loc = lane; g_loc < tile_groups; g_loc += R4E_WARP_SIZE) {
                const int code = (int)__ldg(w_row + (g_tile + g_loc));
                acc += s_lut[g_loc * TMAC_LUT_STRIDE + code];
            }
        }
        __syncthreads();
    }

    if (n < N) {
        acc = r4e_warp_sum(acc);
        if (lane == 0) {
            if (bias != nullptr) {
                acc += r4e_to_f32(__ldg(bias + n));
            }
            y_out[(size_t)m * (size_t)N + (size_t)n] = r4e_from_f32<ScalarT>(acc);
        }
    }
}

template <typename ScalarT>
static int launch_tmac_lut(
    const void* x_in,
    const uint8_t* w_tmac,
    const void* bias,
    void* y_out,
    int M,
    int N,
    int K,
    cudaStream_t stream
) {
    if (M <= 0 || N <= 0 || K <= 0) return 0;
    const int num_groups = (K + 3) / 4;
    const dim3 grid((unsigned int)((N + TMAC_WARPS_PER_BLOCK - 1) / TMAC_WARPS_PER_BLOCK), (unsigned int)M);
    const dim3 block(TMAC_THREADS);
    tmac_lut_ternary_gemv_kernel<ScalarT><<<grid, block, 0, stream>>>(
        static_cast<const ScalarT*>(x_in),
        w_tmac,
        static_cast<const ScalarT*>(bias),
        static_cast<ScalarT*>(y_out),
        M, N, K, num_groups
    );
    return (cudaGetLastError() == cudaSuccess) ? 0 : -1;
}

R4E_EXPORT int r4e_int4_group_gemv_f32(
    const void* x_in, const uint8_t* w_int4, const void* scales, const void* bias, void* y_out,
    int M, int N, int K, int group_size, void* stream
) {
    return launch_int4_group<float>(x_in, w_int4, scales, bias, y_out, M, N, K, group_size, static_cast<cudaStream_t>(stream));
}

R4E_EXPORT int r4e_int4_group_gemv_bf16(
    const void* x_in, const uint8_t* w_int4, const void* scales, const void* bias, void* y_out,
    int M, int N, int K, int group_size, void* stream
) {
    return launch_int4_group<__nv_bfloat16>(x_in, w_int4, scales, bias, y_out, M, N, K, group_size, static_cast<cudaStream_t>(stream));
}

R4E_EXPORT int r4e_tmac_lut_ternary_gemv_f32(
    const void* x_in, const uint8_t* w_tmac, const void* bias, void* y_out,
    int M, int N, int K, void* stream
) {
    return launch_tmac_lut<float>(x_in, w_tmac, bias, y_out, M, N, K, static_cast<cudaStream_t>(stream));
}

R4E_EXPORT int r4e_tmac_lut_ternary_gemv_bf16(
    const void* x_in, const uint8_t* w_tmac, const void* bias, void* y_out,
    int M, int N, int K, void* stream
) {
    return launch_tmac_lut<__nv_bfloat16>(x_in, w_tmac, bias, y_out, M, N, K, static_cast<cudaStream_t>(stream));
}
