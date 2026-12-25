/*
 * 1-Pass Fused Native CUDA Kernels for Sub-1-Bit + Low-Precision Training (Paket C & D).
 *
 * Pure CUDA C (zero PyTorch/Python header dependencies -> zero ABI mismatch across
 * Windows MSVC / Linux GCC and CUDA 12.x / 13.x). Loaded via ctypes and launched directly
 * on PyTorch's active CUDA stream.
 *
 * Kernels:
 *   1. fused_bf16_sr_int8_adamw_k  : 1-pass block-wise 8-bit AdamW + IEEE-754 BF16 SR + mSR.
 *   2. fused_bf16_sr_int4_adamw_k  : 1-pass block-wise 4-bit AdamW (signed int4 m_t + 4th-root
 *                                    uint4 v_t) + IEEE-754 BF16 SR + mSR (5.03 B/param static).
 *   3. fused_quant_act_int8_bf16_k : 1-pass per-token absmax + symmetric int8 activation quant.
 *   4. fused_quant_ternary_bf16_k  : 1-pass ternary {-1,0,+1} / binary {-1,+1} weight quant.
 */

#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <math.h>
#include <stdint.h>

#ifdef _WIN32
#define EXPORT_API extern "C" __declspec(dllexport)
#else
#define EXPORT_API extern "C" __attribute__((visibility("default")))
#endif

// Fast stateless 32-bit counter-based PRNG (Murmur3 / SplitMix32 finalizer: passes BigCrush)
__device__ __forceinline__ uint32_t hash_rng32(uint32_t seed, uint64_t idx) {
    uint32_t x = seed ^ static_cast<uint32_t>(idx) ^ static_cast<uint32_t>((idx >> 32) * 0x9E3779B9u);
    x ^= x >> 16;
    x *= 0x85EBCA6Bu;
    x ^= x >> 13;
    x *= 0xC2B2AE35u;
    x ^= x >> 16;
    return x;
}

__device__ __forceinline__ __nv_bfloat16 fp32_to_bf16_sr(float val, uint32_t rand16) {
    // Exact IEEE-754 bit-level stochastic rounding FP32 -> BF16 (preserves exact grid points & +/-Inf)
    uint32_t bits = __float_as_uint(val);
    uint32_t exp_bits = bits & 0x7F800000u;
    if (exp_bits == 0x7F800000u) {
        return __float2bfloat16(val);
    }
    uint32_t rounded = (bits + (rand16 & 0xFFFFu)) & 0xFFFF0000u;
    return __float2bfloat16(__uint_as_float(rounded));
}

__device__ __forceinline__ float warp_max(float v) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        v = fmaxf(v, __shfl_down_sync(0xFFFFFFFFu, v, offset));
    }
    return v;
}

__device__ __forceinline__ float block_max(float val, float* smem) {
    int lane = threadIdx.x & 31;
    int warp = threadIdx.x >> 5;
    int num_warps = (blockDim.x + 31) >> 5;
    val = warp_max(val);
    if (lane == 0) smem[warp] = val;
    __syncthreads();
    if (warp == 0) {
        float wv = (lane < num_warps) ? smem[lane] : 0.0f;
        wv = warp_max(wv);
        if (lane == 0) smem[0] = wv;
    }
    __syncthreads();
    return smem[0];
}

// ---------------------------------------------------------------------------
// 1. 1-Pass Block-wise 8-Bit AdamW + BF16 SR + mSR (supports block_size <= 512)
// ---------------------------------------------------------------------------
__global__ void fused_bf16_sr_int8_adamw_k(
    __nv_bfloat16* __restrict__ w,
    const __nv_bfloat16* __restrict__ g,
    int8_t* __restrict__ m_q,
    float* __restrict__ m_sc,
    uint8_t* __restrict__ v_q,
    float* __restrict__ v_sc,
    int64_t n_elems,
    int block_size,
    float beta1,
    float beta2,
    float eps,
    float decay_factor,
    float step_size,
    float inv_sqrt_bc2,
    uint32_t rng_seed,
    int use_sr,
    int use_state_sr
) {
    __shared__ float sm_m[32];
    __shared__ float sm_v[32];

    const int64_t blk = blockIdx.x;
    const int tid = threadIdx.x;
    const int64_t idx = blk * block_size + tid;
    const bool valid = idx < n_elems;

    float m_fp = 0.0f;
    float s_new = 0.0f;
    float w_fp = 0.0f;

    if (valid) {
        w_fp = __bfloat162float(w[idx]);
        float g_fp = __bfloat162float(g[idx]);
        float m_old = static_cast<float>(m_q[idx]) * m_sc[blk];
        float s_old = static_cast<float>(v_q[idx]) * v_sc[blk];
        float v_old = s_old * s_old;

        m_fp = m_old * beta1 + g_fp * (1.0f - beta1);
        float v_fp = v_old * beta2 + (g_fp * g_fp) * (1.0f - beta2);
        s_new = sqrtf(fmaxf(v_fp, 0.0f));
    }

    float max_m = block_max(fabsf(m_fp), sm_m);
    float max_s = block_max(s_new, sm_v);

    float new_m_sc = fmaxf(max_m, 1e-12f) * (1.0f / 127.0f);
    float new_v_sc = fmaxf(max_s, 1e-12f) * (1.0f / 255.0f);

    if (tid == 0) {
        m_sc[blk] = new_m_sc;
        v_sc[blk] = new_v_sc;
    }

    if (valid) {
        uint32_t r32 = (use_sr || use_state_sr) ? hash_rng32(rng_seed, static_cast<uint64_t>(idx)) : 0u;

        // Requantize m_t -> symmetric int8 [-127, 127]
        float m_scaled = m_fp / new_m_sc;
        float q_m_f;
        if (use_state_sr) {
            float u = static_cast<float>(r32 >> 16) * (1.0f / 65536.0f);
            q_m_f = floorf(m_scaled + u);
        } else {
            q_m_f = rintf(m_scaled);
        }
        q_m_f = fminf(fmaxf(q_m_f, -127.0f), 127.0f);
        m_q[idx] = static_cast<int8_t>(q_m_f);

        // Requantize sqrt(v_t) -> uint8 [0, 255] with 1-LSB positive floor
        float q_v_f = fminf(fmaxf(rintf(s_new / new_v_sc), 0.0f), 255.0f);
        if (s_new > 0.0f && q_v_f < 1.0f) q_v_f = 1.0f;
        v_q[idx] = static_cast<uint8_t>(q_v_f);

        // Decoupled AdamW weight update in FP32 registers -> BF16 (SR or RNE)
        float denom = s_new * inv_sqrt_bc2 + eps;
        w_fp = w_fp * decay_factor - step_size * (m_fp / denom);
        w[idx] = use_sr ? fp32_to_bf16_sr(w_fp, r32) : __float2bfloat16(w_fp);
    } else {
        m_q[idx] = 0;
        v_q[idx] = 0;
    }
}

// ---------------------------------------------------------------------------
// 2. 1-Pass Block-wise 4-Bit AdamW (signed int4 m_t + 4th-root uint4 v_t) + BF16 SR
//    2 elements packed per uint8 byte -> 5.03 B/param static at block_size=256!
// ---------------------------------------------------------------------------
__global__ void fused_bf16_sr_int4_adamw_k(
    __nv_bfloat16* __restrict__ w,
    const __nv_bfloat16* __restrict__ g,
    uint8_t* __restrict__ m_q_packed,
    float* __restrict__ m_sc,
    uint8_t* __restrict__ v_q_packed,
    float* __restrict__ v_sc,
    int64_t n_elems,
    int block_size,
    float beta1,
    float beta2,
    float eps,
    float decay_factor,
    float step_size,
    float inv_sqrt_bc2,
    uint32_t rng_seed,
    int use_sr,
    int use_state_sr
) {
    __shared__ float sm_m[32];
    __shared__ float sm_v[32];

    const int64_t blk = blockIdx.x;
    const int tid = threadIdx.x;  // 0 .. (block_size/2 - 1)
    const int half_bs = block_size >> 1;
    const int64_t byte_idx = blk * half_bs + tid;
    const int64_t i0 = byte_idx << 1;
    const int64_t i1 = i0 + 1;
    const bool v0_ok = i0 < n_elems;
    const bool v1_ok = i1 < n_elems;

    float m_sc_old = m_sc[blk];
    float v_sc_old = v_sc[blk];
    uint8_t m_byte = m_q_packed[byte_idx];
    uint8_t v_byte = v_q_packed[byte_idx];

    float w0 = 0.0f, m0 = 0.0f, s0 = 0.0f, r0 = 0.0f;
    float w1 = 0.0f, m1 = 0.0f, s1 = 0.0f, r1 = 0.0f;

    if (v0_ok) {
        w0 = __bfloat162float(w[i0]);
        float g0 = __bfloat162float(g[i0]);
        float m0_old = static_cast<float>(static_cast<int>(m_byte & 0x0Fu) - 8) * m_sc_old;
        float r0_old = static_cast<float>(v_byte & 0x0Fu) * v_sc_old;
        float s0_old = r0_old * r0_old;
        float v0_old = s0_old * s0_old;
        m0 = m0_old * beta1 + g0 * (1.0f - beta1);
        float v0_new = v0_old * beta2 + (g0 * g0) * (1.0f - beta2);
        s0 = sqrtf(fmaxf(v0_new, 0.0f));
        r0 = sqrtf(s0);
    }
    if (v1_ok) {
        w1 = __bfloat162float(w[i1]);
        float g1 = __bfloat162float(g[i1]);
        float m1_old = static_cast<float>(static_cast<int>((m_byte >> 4) & 0x0Fu) - 8) * m_sc_old;
        float r1_old = static_cast<float>((v_byte >> 4) & 0x0Fu) * v_sc_old;
        float s1_old = r1_old * r1_old;
        float v1_old = s1_old * s1_old;
        m1 = m1_old * beta1 + g1 * (1.0f - beta1);
        float v1_new = v1_old * beta2 + (g1 * g1) * (1.0f - beta2);
        s1 = sqrtf(fmaxf(v1_new, 0.0f));
        r1 = sqrtf(s1);
    }

    float max_m = block_max(fmaxf(fabsf(m0), fabsf(m1)), sm_m);
    float max_r = block_max(fmaxf(r0, r1), sm_v);

    float new_m_sc = fmaxf(max_m, 1e-12f) * (1.0f / 7.0f);
    float new_v_sc = fmaxf(max_r, 1e-12f) * (1.0f / 15.0f);

    if (tid == 0) {
        m_sc[blk] = new_m_sc;
        v_sc[blk] = new_v_sc;
    }

    uint8_t qm0 = 8u, qm1 = 8u;  // 8 encodes 0
    uint8_t qv0 = 0u, qv1 = 0u;

    if (v0_ok) {
        uint32_t rng0 = (use_sr || use_state_sr) ? hash_rng32(rng_seed, static_cast<uint64_t>(i0)) : 0u;
        float ms0 = m0 / new_m_sc;
        float qm0_f = use_state_sr ? floorf(ms0 + static_cast<float>(rng0 >> 16) * (1.0f / 65536.0f)) : rintf(ms0);
        qm0 = static_cast<uint8_t>(static_cast<int>(fminf(fmaxf(qm0_f, -7.0f), 7.0f)) + 8);

        float qv0_f = fminf(fmaxf(rintf(r0 / new_v_sc), 0.0f), 15.0f);
        if (r0 > 0.0f && qv0_f < 1.0f) qv0_f = 1.0f;
        qv0 = static_cast<uint8_t>(qv0_f);

        float denom0 = s0 * inv_sqrt_bc2 + eps;
        w0 = w0 * decay_factor - step_size * (m0 / denom0);
        w[i0] = use_sr ? fp32_to_bf16_sr(w0, rng0) : __float2bfloat16(w0);
    }
    if (v1_ok) {
        uint32_t rng1 = (use_sr || use_state_sr) ? hash_rng32(rng_seed, static_cast<uint64_t>(i1)) : 0u;
        float ms1 = m1 / new_m_sc;
        float qm1_f = use_state_sr ? floorf(ms1 + static_cast<float>(rng1 >> 16) * (1.0f / 65536.0f)) : rintf(ms1);
        qm1 = static_cast<uint8_t>(static_cast<int>(fminf(fmaxf(qm1_f, -7.0f), 7.0f)) + 8);

        float qv1_f = fminf(fmaxf(rintf(r1 / new_v_sc), 0.0f), 15.0f);
        if (r1 > 0.0f && qv1_f < 1.0f) qv1_f = 1.0f;
        qv1 = static_cast<uint8_t>(qv1_f);

        float denom1 = s1 * inv_sqrt_bc2 + eps;
        w1 = w1 * decay_factor - step_size * (m1 / denom1);
        w[i1] = use_sr ? fp32_to_bf16_sr(w1, rng1) : __float2bfloat16(w1);
    }

    m_q_packed[byte_idx] = (qm0 & 0x0Fu) | ((qm1 & 0x0Fu) << 4);
    v_q_packed[byte_idx] = (qv0 & 0x0Fu) | ((qv1 & 0x0Fu) << 4);
}

// ---------------------------------------------------------------------------
// 3. 1-Pass Per-Token Symmetric INT8 Activation Quantization (BF16 -> INT8 + FP32 scale)
// ---------------------------------------------------------------------------
__global__ void fused_quant_act_int8_bf16_k(
    const __nv_bfloat16* __restrict__ x,
    int8_t* __restrict__ y_i8,
    float* __restrict__ scales,
    int K,
    float eps
) {
    __shared__ float sm[32];
    const int row = blockIdx.x;
    const __nv_bfloat16* x_row = x + static_cast<int64_t>(row) * K;
    int8_t* y_row = y_i8 + static_cast<int64_t>(row) * K;

    float local_max = 0.0f;
    for (int j = threadIdx.x; j < K; j += blockDim.x) {
        float v = fabsf(__bfloat162float(x_row[j]));
        local_max = fmaxf(local_max, v);
    }
    float amax = block_max(local_max, sm);
    float sx = fmaxf(amax, eps);
    if (threadIdx.x == 0) {
        scales[row] = sx;
    }
    float inv_sx = 127.0f / sx;
    for (int j = threadIdx.x; j < K; j += blockDim.x) {
        float q = rintf(__bfloat162float(x_row[j]) * inv_sx);
        q = fminf(fmaxf(q, -128.0f), 127.0f);
        y_row[j] = static_cast<int8_t>(q);
    }
}

// ---------------------------------------------------------------------------
// 4. 1-Pass Ternary / Binary Weight Quantization (BF16 + precomputed scale -> INT8)
// ---------------------------------------------------------------------------
__global__ void fused_quant_ternary_bf16_k(
    const __nv_bfloat16* __restrict__ w,
    int8_t* __restrict__ out,
    const float* __restrict__ scale_ptr,
    int64_t n_elems,
    int is_binary
) {
    float inv_s = is_binary ? 1.0f : (1.0f / (*scale_ptr));
    int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
    for (; idx < n_elems; idx += stride) {
        float v = __bfloat162float(w[idx]);
        if (is_binary) {
            out[idx] = (v >= 0.0f) ? static_cast<int8_t>(1) : static_cast<int8_t>(-1);
        } else {
            float q = fminf(fmaxf(rintf(v * inv_s), -1.0f), 1.0f);
            out[idx] = static_cast<int8_t>(q);
        }
    }
}

// ---------------------------------------------------------------------------
// Exported C Launch Wrappers
// ---------------------------------------------------------------------------
EXPORT_API int launch_bf16_sr_int8_adamw(
    void* w_ptr,
    const void* g_ptr,
    void* mq_ptr,
    void* msc_ptr,
    void* vq_ptr,
    void* vsc_ptr,
    int64_t n_elems,
    int block_size,
    float beta1,
    float beta2,
    float eps,
    float decay_factor,
    float step_size,
    float inv_sqrt_bc2,
    uint32_t rng_seed,
    int use_sr,
    int use_state_sr,
    void* stream_ptr
) {
    if (n_elems <= 0) return 0;
    int64_t num_blocks = (n_elems + block_size - 1) / block_size;
    cudaStream_t st = reinterpret_cast<cudaStream_t>(stream_ptr);
    fused_bf16_sr_int8_adamw_k<<<static_cast<unsigned int>(num_blocks), block_size, 0, st>>>(
        reinterpret_cast<__nv_bfloat16*>(w_ptr),
        reinterpret_cast<const __nv_bfloat16*>(g_ptr),
        reinterpret_cast<int8_t*>(mq_ptr),
        reinterpret_cast<float*>(msc_ptr),
        reinterpret_cast<uint8_t*>(vq_ptr),
        reinterpret_cast<float*>(vsc_ptr),
        n_elems, block_size, beta1, beta2, eps, decay_factor, step_size, inv_sqrt_bc2,
        rng_seed, use_sr, use_state_sr
    );
    return static_cast<int>(cudaGetLastError());
}

EXPORT_API int launch_bf16_sr_int4_adamw(
    void* w_ptr,
    const void* g_ptr,
    void* mq_ptr,
    void* msc_ptr,
    void* vq_ptr,
    void* vsc_ptr,
    int64_t n_elems,
    int block_size,
    float beta1,
    float beta2,
    float eps,
    float decay_factor,
    float step_size,
    float inv_sqrt_bc2,
    uint32_t rng_seed,
    int use_sr,
    int use_state_sr,
    void* stream_ptr
) {
    if (n_elems <= 0) return 0;
    int64_t num_blocks = (n_elems + block_size - 1) / block_size;
    int threads = block_size >> 1;
    cudaStream_t st = reinterpret_cast<cudaStream_t>(stream_ptr);
    fused_bf16_sr_int4_adamw_k<<<static_cast<unsigned int>(num_blocks), threads, 0, st>>>(
        reinterpret_cast<__nv_bfloat16*>(w_ptr),
        reinterpret_cast<const __nv_bfloat16*>(g_ptr),
        reinterpret_cast<uint8_t*>(mq_ptr),
        reinterpret_cast<float*>(msc_ptr),
        reinterpret_cast<uint8_t*>(vq_ptr),
        reinterpret_cast<float*>(vsc_ptr),
        n_elems, block_size, beta1, beta2, eps, decay_factor, step_size, inv_sqrt_bc2,
        rng_seed, use_sr, use_state_sr
    );
    return static_cast<int>(cudaGetLastError());
}

EXPORT_API int launch_quant_act_int8_bf16(
    const void* x_ptr,
    void* y_ptr,
    void* scales_ptr,
    int M,
    int K,
    float eps,
    void* stream_ptr
) {
    if (M <= 0 || K <= 0) return 0;
    int threads = (K <= 256) ? 128 : ((K <= 1024) ? 256 : 512);
    cudaStream_t st = reinterpret_cast<cudaStream_t>(stream_ptr);
    fused_quant_act_int8_bf16_k<<<static_cast<unsigned int>(M), threads, 0, st>>>(
        reinterpret_cast<const __nv_bfloat16*>(x_ptr),
        reinterpret_cast<int8_t*>(y_ptr),
        reinterpret_cast<float*>(scales_ptr),
        K, eps
    );
    return static_cast<int>(cudaGetLastError());
}

EXPORT_API int launch_quant_ternary_bf16(
    const void* w_ptr,
    void* out_ptr,
    const void* scale_ptr,
    int64_t n_elems,
    int is_binary,
    void* stream_ptr
) {
    if (n_elems <= 0) return 0;
    int threads = 256;
    int64_t blocks = (n_elems + threads - 1) / threads;
    if (blocks > 65535) blocks = 65535;
    cudaStream_t st = reinterpret_cast<cudaStream_t>(stream_ptr);
    fused_quant_ternary_bf16_k<<<static_cast<unsigned int>(blocks), threads, 0, st>>>(
        reinterpret_cast<const __nv_bfloat16*>(w_ptr),
        reinterpret_cast<int8_t*>(out_ptr),
        reinterpret_cast<const float*>(scale_ptr),
        n_elems, is_binary
    );
    return static_cast<int>(cudaGetLastError());
}

// ---------------------------------------------------------------------------
// 5. 1-Pass 2-Bit Ternary Pack & Unpack Kernels (Exp 1 & Exp 2: 0.25 B/Param VRAM)
//    Encoding matches src/model/packed.py: -1 -> 0, 0 -> 1, +1 -> 2 (4 weights/uint8).
// ---------------------------------------------------------------------------
__global__ void pack_ternary_2bit_bf16_k(
    const __nv_bfloat16* __restrict__ w,
    uint8_t* __restrict__ packed,
    const float* __restrict__ scale_ptr,
    int rows,
    int cols,
    int is_binary
) {
    const int packed_cols = (cols + 3) >> 2;
    const int64_t total_bytes = static_cast<int64_t>(rows) * packed_cols;
    const float inv_s = is_binary ? 1.0f : (1.0f / (*scale_ptr));

    int64_t tid = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
    for (; tid < total_bytes; tid += stride) {
        int r = static_cast<int>(tid / packed_cols);
        int cb = static_cast<int>(tid - static_cast<int64_t>(r) * packed_cols);
        int c0 = cb << 2;
        const __nv_bfloat16* row_ptr = w + static_cast<int64_t>(r) * cols;

        uint8_t out_b = 0u;
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            int c = c0 + k;
            uint8_t code = 1u;  // default pad = ternary 0
            if (c < cols) {
                float v = __bfloat162float(row_ptr[c]);
                if (is_binary) {
                    code = (v >= 0.0f) ? 2u : 0u;
                } else {
                    float q = fminf(fmaxf(rintf(v * inv_s), -1.0f), 1.0f);
                    code = static_cast<uint8_t>(static_cast<int>(q) + 1);
                }
            }
            out_b |= static_cast<uint8_t>(code << (k << 1));
        }
        packed[tid] = out_b;
    }
}

__global__ void unpack_ternary_2bit_to_int8_k(
    const uint8_t* __restrict__ packed,
    int8_t* __restrict__ out,
    int rows,
    int cols
) {
    const int packed_cols = (cols + 3) >> 2;
    const int64_t total_bytes = static_cast<int64_t>(rows) * packed_cols;
    int64_t tid = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
    for (; tid < total_bytes; tid += stride) {
        int r = static_cast<int>(tid / packed_cols);
        int cb = static_cast<int>(tid - static_cast<int64_t>(r) * packed_cols);
        int c0 = cb << 2;
        uint8_t b = packed[tid];
        int8_t* out_row = out + static_cast<int64_t>(r) * cols;
        if (c0 + 3 < cols) {
            out_row[c0 + 0] = static_cast<int8_t>(static_cast<int>((b >> 0) & 3u) - 1);
            out_row[c0 + 1] = static_cast<int8_t>(static_cast<int>((b >> 2) & 3u) - 1);
            out_row[c0 + 2] = static_cast<int8_t>(static_cast<int>((b >> 4) & 3u) - 1);
            out_row[c0 + 3] = static_cast<int8_t>(static_cast<int>((b >> 6) & 3u) - 1);
        } else {
            for (int k = 0; k < 4 && (c0 + k) < cols; ++k) {
                out_row[c0 + k] = static_cast<int8_t>(static_cast<int>((b >> (k << 1)) & 3u) - 1);
            }
        }
    }
}

__global__ void unpack_ternary_2bit_to_bf16_k(
    const uint8_t* __restrict__ packed,
    __nv_bfloat16* __restrict__ out,
    int rows,
    int cols
) {
    const int packed_cols = (cols + 3) >> 2;
    const int64_t total_bytes = static_cast<int64_t>(rows) * packed_cols;
    int64_t tid = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
    for (; tid < total_bytes; tid += stride) {
        int r = static_cast<int>(tid / packed_cols);
        int cb = static_cast<int>(tid - static_cast<int64_t>(r) * packed_cols);
        int c0 = cb << 2;
        uint8_t b = packed[tid];
        __nv_bfloat16* out_row = out + static_cast<int64_t>(r) * cols;
        if (c0 + 3 < cols) {
            out_row[c0 + 0] = __float2bfloat16(static_cast<float>(static_cast<int>((b >> 0) & 3u) - 1));
            out_row[c0 + 1] = __float2bfloat16(static_cast<float>(static_cast<int>((b >> 2) & 3u) - 1));
            out_row[c0 + 2] = __float2bfloat16(static_cast<float>(static_cast<int>((b >> 4) & 3u) - 1));
            out_row[c0 + 3] = __float2bfloat16(static_cast<float>(static_cast<int>((b >> 6) & 3u) - 1));
        } else {
            for (int k = 0; k < 4 && (c0 + k) < cols; ++k) {
                out_row[c0 + k] = __float2bfloat16(static_cast<float>(static_cast<int>((b >> (k << 1)) & 3u) - 1));
            }
        }
    }
}

// ---------------------------------------------------------------------------
// 6. Experiment 3A/3B: Pure-GPU FP8 E4M3FN Master Weights + Exact IEEE-754 SR + INT4 States
//    Total static VRAM: 1.00 B (FP8 w) + 1.03 B (INT4 m_t/v_t) = 2.03 B/Param!
// ---------------------------------------------------------------------------
__device__ __forceinline__ float fp8_e4m3_to_fp32(uint8_t b) {
    uint32_t sign = (static_cast<uint32_t>(b) & 0x80u) << 24;
    uint32_t exp  = (b >> 3) & 0x0Fu;
    uint32_t mant = b & 0x07u;
    if (exp == 0u) {
        float v = static_cast<float>(mant) * (1.0f / 512.0f);
        return sign ? -v : v;
    }
    if (exp == 15u && mant == 7u) {
        return __uint_as_float(sign | 0x7FC00000u);
    }
    uint32_t f32_bits = sign | ((exp + 120u) << 23) | (mant << 20);
    return __uint_as_float(f32_bits);
}

__device__ __forceinline__ uint8_t fp32_to_fp8_e4m3_sr(float val, uint32_t r32, int use_sr) {
    uint32_t bits = __float_as_uint(val);
    uint8_t sign = static_cast<uint8_t>((bits >> 24) & 0x80u);
    float a = fabsf(val);
    if (a >= 448.0f) return sign | 0x7Eu;
    if (a == 0.0f) return sign;
    // Subnormal range [0, 2^-6 = 0.015625), step = 2^-9 = 1/512
    if (a < 0.015625f) {
        float scaled = a * 512.0f;
        float qf;
        if (use_sr) {
            float u = static_cast<float>(r32 & 0xFFFFFu) * (1.0f / 1048576.0f);
            qf = floorf(scaled + u);
        } else {
            qf = rintf(scaled);
        }
        uint32_t qi = static_cast<uint32_t>(qf);
        if (qi >= 8u) return sign | 0x08u;
        return sign | static_cast<uint8_t>(qi);
    }
    // Normal range [2^-6, 448): lower 20 mantissa bits are exact fractional position
    uint32_t abits = bits & 0x7FFFFFFFu;
    uint32_t rounded;
    if (use_sr) {
        rounded = (abits + (r32 & 0xFFFFFu)) & 0xFFF00000u;
    } else {
        uint32_t lsb = (abits >> 20) & 1u;
        rounded = (abits + (0x7FFFFu + lsb)) & 0xFFF00000u;
    }
    uint32_t exp_f32 = (rounded >> 23) & 0xFFu;
    uint32_t mant3 = (rounded >> 20) & 0x07u;
    int exp_e4 = static_cast<int>(exp_f32) - 120;
    if (exp_e4 > 15 || (exp_e4 == 15 && mant3 >= 7u)) return sign | 0x7Eu;
    if (exp_e4 <= 0) return sign | 0x08u;
    return sign | static_cast<uint8_t>((exp_e4 << 3) | mant3);
}

__global__ void fused_fp8_e4m3_sr_int4_adamw_k(
    uint8_t* __restrict__ w_fp8,
    const __nv_bfloat16* __restrict__ g,
    uint8_t* __restrict__ m_q_packed,
    float* __restrict__ m_sc,
    uint8_t* __restrict__ v_q_packed,
    float* __restrict__ v_sc,
    int64_t n_elems,
    int block_size,
    float beta1,
    float beta2,
    float eps,
    float decay_factor,
    float step_size,
    float inv_sqrt_bc2,
    float w_scale,
    uint32_t rng_seed,
    int use_sr,
    int use_state_sr
) {
    __shared__ float sm_m[32];
    __shared__ float sm_v[32];

    const int64_t blk = blockIdx.x;
    const int tid = threadIdx.x;
    const int half_bs = block_size >> 1;
    const int64_t byte_idx = blk * half_bs + tid;
    const int64_t i0 = byte_idx << 1;
    const int64_t i1 = i0 + 1;
    const bool v0_ok = i0 < n_elems;
    const bool v1_ok = i1 < n_elems;

    const float inv_w_scale = 1.0f / w_scale;
    float m_sc_old = m_sc[blk];
    float v_sc_old = v_sc[blk];
    uint8_t m_byte = m_q_packed[byte_idx];
    uint8_t v_byte = v_q_packed[byte_idx];

    float w0 = 0.0f, m0 = 0.0f, s0 = 0.0f, r0 = 0.0f;
    float w1 = 0.0f, m1 = 0.0f, s1 = 0.0f, r1 = 0.0f;

    if (v0_ok) {
        w0 = fp8_e4m3_to_fp32(w_fp8[i0]) * w_scale;
        float g0 = __bfloat162float(g[i0]);
        float m0_old = static_cast<float>(static_cast<int>(m_byte & 0x0Fu) - 8) * m_sc_old;
        float r0_old = static_cast<float>(v_byte & 0x0Fu) * v_sc_old;
        float s0_old = r0_old * r0_old;
        float v0_old = s0_old * s0_old;
        m0 = m0_old * beta1 + g0 * (1.0f - beta1);
        float v0_new = v0_old * beta2 + (g0 * g0) * (1.0f - beta2);
        s0 = sqrtf(fmaxf(v0_new, 0.0f));
        r0 = sqrtf(s0);
    }
    if (v1_ok) {
        w1 = fp8_e4m3_to_fp32(w_fp8[i1]) * w_scale;
        float g1 = __bfloat162float(g[i1]);
        float m1_old = static_cast<float>(static_cast<int>((m_byte >> 4) & 0x0Fu) - 8) * m_sc_old;
        float r1_old = static_cast<float>((v_byte >> 4) & 0x0Fu) * v_sc_old;
        float s1_old = r1_old * r1_old;
        float v1_old = s1_old * s1_old;
        m1 = m1_old * beta1 + g1 * (1.0f - beta1);
        float v1_new = v1_old * beta2 + (g1 * g1) * (1.0f - beta2);
        s1 = sqrtf(fmaxf(v1_new, 0.0f));
        r1 = sqrtf(s1);
    }

    float max_m = block_max(fmaxf(fabsf(m0), fabsf(m1)), sm_m);
    float max_r = block_max(fmaxf(r0, r1), sm_v);

    float new_m_sc = fmaxf(max_m, 1e-12f) * (1.0f / 7.0f);
    float new_v_sc = fmaxf(max_r, 1e-12f) * (1.0f / 15.0f);

    if (tid == 0) {
        m_sc[blk] = new_m_sc;
        v_sc[blk] = new_v_sc;
    }

    uint8_t qm0 = 8u, qm1 = 8u;
    uint8_t qv0 = 0u, qv1 = 0u;

    if (v0_ok) {
        uint32_t rng0 = (use_sr || use_state_sr) ? hash_rng32(rng_seed, static_cast<uint64_t>(i0)) : 0u;
        uint32_t rng0_w = use_sr ? hash_rng32(rng_seed ^ 0xA5A5A5A5u, static_cast<uint64_t>(i0)) : 0u;
        float ms0 = m0 / new_m_sc;
        float qm0_f = use_state_sr ? floorf(ms0 + static_cast<float>(rng0 >> 16) * (1.0f / 65536.0f)) : rintf(ms0);
        qm0 = static_cast<uint8_t>(static_cast<int>(fminf(fmaxf(qm0_f, -7.0f), 7.0f)) + 8);

        float qv0_f = fminf(fmaxf(rintf(r0 / new_v_sc), 0.0f), 15.0f);
        if (r0 > 0.0f && qv0_f < 1.0f) qv0_f = 1.0f;
        qv0 = static_cast<uint8_t>(qv0_f);

        float denom0 = s0 * inv_sqrt_bc2 + eps;
        w0 = w0 * decay_factor - step_size * (m0 / denom0);
        w_fp8[i0] = fp32_to_fp8_e4m3_sr(w0 * inv_w_scale, rng0_w, use_sr);
    }
    if (v1_ok) {
        uint32_t rng1 = (use_sr || use_state_sr) ? hash_rng32(rng_seed, static_cast<uint64_t>(i1)) : 0u;
        uint32_t rng1_w = use_sr ? hash_rng32(rng_seed ^ 0xA5A5A5A5u, static_cast<uint64_t>(i1)) : 0u;
        float ms1 = m1 / new_m_sc;
        float qm1_f = use_state_sr ? floorf(ms1 + static_cast<float>(rng1 >> 16) * (1.0f / 65536.0f)) : rintf(ms1);
        qm1 = static_cast<uint8_t>(static_cast<int>(fminf(fmaxf(qm1_f, -7.0f), 7.0f)) + 8);

        float qv1_f = fminf(fmaxf(rintf(r1 / new_v_sc), 0.0f), 15.0f);
        if (r1 > 0.0f && qv1_f < 1.0f) qv1_f = 1.0f;
        qv1 = static_cast<uint8_t>(qv1_f);

        float denom1 = s1 * inv_sqrt_bc2 + eps;
        w1 = w1 * decay_factor - step_size * (m1 / denom1);
        w_fp8[i1] = fp32_to_fp8_e4m3_sr(w1 * inv_w_scale, rng1_w, use_sr);
    }

    m_q_packed[byte_idx] = (qm0 & 0x0Fu) | ((qm1 & 0x0Fu) << 4);
    v_q_packed[byte_idx] = (qv0 & 0x0Fu) | ((qv1 & 0x0Fu) << 4);
}

// ---------------------------------------------------------------------------
// 7. Experiment 3C: Pure-GPU Block-Scaled INT8 Master Weights (7-bit mantissa) + SR + INT4 States
//    Total static VRAM: 1.016 B (int8 w + fp32 block scale) + 1.031 B (INT4 m/v) = 2.047 B/Param!
// ---------------------------------------------------------------------------
__global__ void fused_int8_master_sr_int4_adamw_k(
    int8_t* __restrict__ w_q,
    float* __restrict__ w_sc,
    const __nv_bfloat16* __restrict__ g,
    uint8_t* __restrict__ m_q_packed,
    float* __restrict__ m_sc,
    uint8_t* __restrict__ v_q_packed,
    float* __restrict__ v_sc,
    int64_t n_elems,
    int block_size,
    float beta1,
    float beta2,
    float eps,
    float decay_factor,
    float step_size,
    float inv_sqrt_bc2,
    uint32_t rng_seed,
    int use_sr,
    int use_state_sr
) {
    __shared__ float sm_m[32];
    __shared__ float sm_v[32];
    __shared__ float sm_w[32];

    const int64_t blk = blockIdx.x;
    const int tid = threadIdx.x;
    const int half_bs = block_size >> 1;
    const int64_t byte_idx = blk * half_bs + tid;
    const int64_t i0 = byte_idx << 1;
    const int64_t i1 = i0 + 1;
    const bool v0_ok = i0 < n_elems;
    const bool v1_ok = i1 < n_elems;

    float w_sc_old = w_sc[blk];
    float m_sc_old = m_sc[blk];
    float v_sc_old = v_sc[blk];
    uint8_t m_byte = m_q_packed[byte_idx];
    uint8_t v_byte = v_q_packed[byte_idx];

    float w0 = 0.0f, m0 = 0.0f, s0 = 0.0f, r0 = 0.0f;
    float w1 = 0.0f, m1 = 0.0f, s1 = 0.0f, r1 = 0.0f;

    if (v0_ok) {
        w0 = static_cast<float>(w_q[i0]) * w_sc_old;
        float g0 = __bfloat162float(g[i0]);
        float m0_old = static_cast<float>(static_cast<int>(m_byte & 0x0Fu) - 8) * m_sc_old;
        float r0_old = static_cast<float>(v_byte & 0x0Fu) * v_sc_old;
        float s0_old = r0_old * r0_old;
        float v0_old = s0_old * s0_old;
        m0 = m0_old * beta1 + g0 * (1.0f - beta1);
        float v0_new = v0_old * beta2 + (g0 * g0) * (1.0f - beta2);
        s0 = sqrtf(fmaxf(v0_new, 0.0f));
        r0 = sqrtf(s0);
        float denom0 = s0 * inv_sqrt_bc2 + eps;
        w0 = w0 * decay_factor - step_size * (m0 / denom0);
    }
    if (v1_ok) {
        w1 = static_cast<float>(w_q[i1]) * w_sc_old;
        float g1 = __bfloat162float(g[i1]);
        float m1_old = static_cast<float>(static_cast<int>((m_byte >> 4) & 0x0Fu) - 8) * m_sc_old;
        float r1_old = static_cast<float>((v_byte >> 4) & 0x0Fu) * v_sc_old;
        float s1_old = r1_old * r1_old;
        float v1_old = s1_old * s1_old;
        m1 = m1_old * beta1 + g1 * (1.0f - beta1);
        float v1_new = v1_old * beta2 + (g1 * g1) * (1.0f - beta2);
        s1 = sqrtf(fmaxf(v1_new, 0.0f));
        r1 = sqrtf(s1);
        float denom1 = s1 * inv_sqrt_bc2 + eps;
        w1 = w1 * decay_factor - step_size * (m1 / denom1);
    }

    float max_m = block_max(fmaxf(fabsf(m0), fabsf(m1)), sm_m);
    float max_r = block_max(fmaxf(r0, r1), sm_v);
    float max_w = block_max(fmaxf(fabsf(w0), fabsf(w1)), sm_w);

    float new_m_sc = fmaxf(max_m, 1e-12f) * (1.0f / 7.0f);
    float new_v_sc = fmaxf(max_r, 1e-12f) * (1.0f / 15.0f);
    float new_w_sc = fmaxf(max_w, 1e-12f) * (1.0f / 127.0f);

    if (tid == 0) {
        m_sc[blk] = new_m_sc;
        v_sc[blk] = new_v_sc;
        w_sc[blk] = new_w_sc;
    }

    uint8_t qm0 = 8u, qm1 = 8u;
    uint8_t qv0 = 0u, qv1 = 0u;

    if (v0_ok) {
        uint32_t rng0 = (use_sr || use_state_sr) ? hash_rng32(rng_seed, static_cast<uint64_t>(i0)) : 0u;
        float ms0 = m0 / new_m_sc;
        float qm0_f = use_state_sr ? floorf(ms0 + static_cast<float>(rng0 >> 16) * (1.0f / 65536.0f)) : rintf(ms0);
        qm0 = static_cast<uint8_t>(static_cast<int>(fminf(fmaxf(qm0_f, -7.0f), 7.0f)) + 8);

        float qv0_f = fminf(fmaxf(rintf(r0 / new_v_sc), 0.0f), 15.0f);
        if (r0 > 0.0f && qv0_f < 1.0f) qv0_f = 1.0f;
        qv0 = static_cast<uint8_t>(qv0_f);

        float ws0 = w0 / new_w_sc;
        float qw0_f = use_sr ? floorf(ws0 + static_cast<float>(rng0 & 0xFFFFu) * (1.0f / 65536.0f)) : rintf(ws0);
        w_q[i0] = static_cast<int8_t>(fminf(fmaxf(qw0_f, -127.0f), 127.0f));
    }
    if (v1_ok) {
        uint32_t rng1 = (use_sr || use_state_sr) ? hash_rng32(rng_seed, static_cast<uint64_t>(i1)) : 0u;
        float ms1 = m1 / new_m_sc;
        float qm1_f = use_state_sr ? floorf(ms1 + static_cast<float>(rng1 >> 16) * (1.0f / 65536.0f)) : rintf(ms1);
        qm1 = static_cast<uint8_t>(static_cast<int>(fminf(fmaxf(qm1_f, -7.0f), 7.0f)) + 8);

        float qv1_f = fminf(fmaxf(rintf(r1 / new_v_sc), 0.0f), 15.0f);
        if (r1 > 0.0f && qv1_f < 1.0f) qv1_f = 1.0f;
        qv1 = static_cast<uint8_t>(qv1_f);

        float ws1 = w1 / new_w_sc;
        float qw1_f = use_sr ? floorf(ws1 + static_cast<float>(rng1 & 0xFFFFu) * (1.0f / 65536.0f)) : rintf(ws1);
        w_q[i1] = static_cast<int8_t>(fminf(fmaxf(qw1_f, -127.0f), 127.0f));
    }

    m_q_packed[byte_idx] = (qm0 & 0x0Fu) | ((qm1 & 0x0Fu) << 4);
    v_q_packed[byte_idx] = (qv0 & 0x0Fu) | ((qv1 & 0x0Fu) << 4);
}

__global__ void dequant_fp8_e4m3_to_bf16_k(
    const uint8_t* __restrict__ w_fp8,
    __nv_bfloat16* __restrict__ out,
    int64_t n_elems,
    float w_scale
) {
    int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
    for (; idx < n_elems; idx += stride) {
        out[idx] = __float2bfloat16(fp8_e4m3_to_fp32(w_fp8[idx]) * w_scale);
    }
}

__global__ void dequant_int8_block_to_bf16_k(
    const int8_t* __restrict__ w_q,
    const float* __restrict__ w_sc,
    __nv_bfloat16* __restrict__ out,
    int64_t n_elems,
    int block_size
) {
    int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
    for (; idx < n_elems; idx += stride) {
        int64_t blk = idx / block_size;
        out[idx] = __float2bfloat16(static_cast<float>(w_q[idx]) * w_sc[blk]);
    }
}

EXPORT_API int launch_pack_ternary_2bit_bf16(
    const void* w_ptr,
    void* packed_ptr,
    const void* scale_ptr,
    int rows,
    int cols,
    int is_binary,
    void* stream_ptr
) {
    if (rows <= 0 || cols <= 0) return 0;
    int64_t total_bytes = static_cast<int64_t>(rows) * ((cols + 3) >> 2);
    int threads = 256;
    int64_t blocks = (total_bytes + threads - 1) / threads;
    if (blocks > 65535) blocks = 65535;
    cudaStream_t st = reinterpret_cast<cudaStream_t>(stream_ptr);
    pack_ternary_2bit_bf16_k<<<static_cast<unsigned int>(blocks), threads, 0, st>>>(
        reinterpret_cast<const __nv_bfloat16*>(w_ptr),
        reinterpret_cast<uint8_t*>(packed_ptr),
        reinterpret_cast<const float*>(scale_ptr),
        rows, cols, is_binary
    );
    return static_cast<int>(cudaGetLastError());
}

EXPORT_API int launch_unpack_ternary_2bit_to_int8(
    const void* packed_ptr,
    void* out_ptr,
    int rows,
    int cols,
    void* stream_ptr
) {
    if (rows <= 0 || cols <= 0) return 0;
    int64_t total_bytes = static_cast<int64_t>(rows) * ((cols + 3) >> 2);
    int threads = 256;
    int64_t blocks = (total_bytes + threads - 1) / threads;
    if (blocks > 65535) blocks = 65535;
    cudaStream_t st = reinterpret_cast<cudaStream_t>(stream_ptr);
    unpack_ternary_2bit_to_int8_k<<<static_cast<unsigned int>(blocks), threads, 0, st>>>(
        reinterpret_cast<const uint8_t*>(packed_ptr),
        reinterpret_cast<int8_t*>(out_ptr),
        rows, cols
    );
    return static_cast<int>(cudaGetLastError());
}

EXPORT_API int launch_unpack_ternary_2bit_to_bf16(
    const void* packed_ptr,
    void* out_ptr,
    int rows,
    int cols,
    void* stream_ptr
) {
    if (rows <= 0 || cols <= 0) return 0;
    int64_t total_bytes = static_cast<int64_t>(rows) * ((cols + 3) >> 2);
    int threads = 256;
    int64_t blocks = (total_bytes + threads - 1) / threads;
    if (blocks > 65535) blocks = 65535;
    cudaStream_t st = reinterpret_cast<cudaStream_t>(stream_ptr);
    unpack_ternary_2bit_to_bf16_k<<<static_cast<unsigned int>(blocks), threads, 0, st>>>(
        reinterpret_cast<const uint8_t*>(packed_ptr),
        reinterpret_cast<__nv_bfloat16*>(out_ptr),
        rows, cols
    );
    return static_cast<int>(cudaGetLastError());
}

EXPORT_API int launch_fp8_e4m3_sr_int4_adamw(
    void* w_fp8_ptr,
    const void* g_ptr,
    void* mq_ptr,
    void* msc_ptr,
    void* vq_ptr,
    void* vsc_ptr,
    int64_t n_elems,
    int block_size,
    float beta1,
    float beta2,
    float eps,
    float decay_factor,
    float step_size,
    float inv_sqrt_bc2,
    float w_scale,
    uint32_t rng_seed,
    int use_sr,
    int use_state_sr,
    void* stream_ptr
) {
    if (n_elems <= 0) return 0;
    int64_t num_blocks = (n_elems + block_size - 1) / block_size;
    int threads = block_size >> 1;
    cudaStream_t st = reinterpret_cast<cudaStream_t>(stream_ptr);
    fused_fp8_e4m3_sr_int4_adamw_k<<<static_cast<unsigned int>(num_blocks), threads, 0, st>>>(
        reinterpret_cast<uint8_t*>(w_fp8_ptr),
        reinterpret_cast<const __nv_bfloat16*>(g_ptr),
        reinterpret_cast<uint8_t*>(mq_ptr),
        reinterpret_cast<float*>(msc_ptr),
        reinterpret_cast<uint8_t*>(vq_ptr),
        reinterpret_cast<float*>(vsc_ptr),
        n_elems, block_size, beta1, beta2, eps, decay_factor, step_size, inv_sqrt_bc2,
        w_scale, rng_seed, use_sr, use_state_sr
    );
    return static_cast<int>(cudaGetLastError());
}

EXPORT_API int launch_int8_master_sr_int4_adamw(
    void* wq_ptr,
    void* wsc_ptr,
    const void* g_ptr,
    void* mq_ptr,
    void* msc_ptr,
    void* vq_ptr,
    void* vsc_ptr,
    int64_t n_elems,
    int block_size,
    float beta1,
    float beta2,
    float eps,
    float decay_factor,
    float step_size,
    float inv_sqrt_bc2,
    uint32_t rng_seed,
    int use_sr,
    int use_state_sr,
    void* stream_ptr
) {
    if (n_elems <= 0) return 0;
    int64_t num_blocks = (n_elems + block_size - 1) / block_size;
    int threads = block_size >> 1;
    cudaStream_t st = reinterpret_cast<cudaStream_t>(stream_ptr);
    fused_int8_master_sr_int4_adamw_k<<<static_cast<unsigned int>(num_blocks), threads, 0, st>>>(
        reinterpret_cast<int8_t*>(wq_ptr),
        reinterpret_cast<float*>(wsc_ptr),
        reinterpret_cast<const __nv_bfloat16*>(g_ptr),
        reinterpret_cast<uint8_t*>(mq_ptr),
        reinterpret_cast<float*>(msc_ptr),
        reinterpret_cast<uint8_t*>(vq_ptr),
        reinterpret_cast<float*>(vsc_ptr),
        n_elems, block_size, beta1, beta2, eps, decay_factor, step_size, inv_sqrt_bc2,
        rng_seed, use_sr, use_state_sr
    );
    return static_cast<int>(cudaGetLastError());
}

EXPORT_API int launch_dequant_fp8_e4m3_to_bf16(
    const void* w_fp8_ptr,
    void* out_ptr,
    int64_t n_elems,
    float w_scale,
    void* stream_ptr
) {
    if (n_elems <= 0) return 0;
    int threads = 256;
    int64_t blocks = (n_elems + threads - 1) / threads;
    if (blocks > 65535) blocks = 65535;
    cudaStream_t st = reinterpret_cast<cudaStream_t>(stream_ptr);
    dequant_fp8_e4m3_to_bf16_k<<<static_cast<unsigned int>(blocks), threads, 0, st>>>(
        reinterpret_cast<const uint8_t*>(w_fp8_ptr),
        reinterpret_cast<__nv_bfloat16*>(out_ptr),
        n_elems, w_scale
    );
    return static_cast<int>(cudaGetLastError());
}

EXPORT_API int launch_dequant_int8_block_to_bf16(
    const void* wq_ptr,
    const void* wsc_ptr,
    void* out_ptr,
    int64_t n_elems,
    int block_size,
    void* stream_ptr
) {
    if (n_elems <= 0) return 0;
    int threads = 256;
    int64_t blocks = (n_elems + threads - 1) / threads;
    if (blocks > 65535) blocks = 65535;
    cudaStream_t st = reinterpret_cast<cudaStream_t>(stream_ptr);
    dequant_int8_block_to_bf16_k<<<static_cast<unsigned int>(blocks), threads, 0, st>>>(
        reinterpret_cast<const int8_t*>(wq_ptr),
        reinterpret_cast<const float*>(wsc_ptr),
        reinterpret_cast<__nv_bfloat16*>(out_ptr),
        n_elems, block_size
    );
    return static_cast<int>(cudaGetLastError());
}
