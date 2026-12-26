/*
 * 1-Pass Fused Native CUDA Kernels for Sub-1-Bit + Low-Precision Training (Paket C & D).
 *
 * Pure CUDA C (zero PyTorch/Python header dependencies -> zero ABI mismatch across
 * Windows MSVC / Linux GCC and CUDA 12.x / 13.x). Loaded via ctypes and launched directly
 * on PyTorch's active CUDA stream.
 *
 * Kernels:
 *   1. fused_bf16_sr_int8_adamw_k     : 1-pass block-wise 8-bit AdamW + IEEE-754 BF16 SR + mSR.
 *   2. fused_bf16_sr_int4_adamw_k     : 1-pass block-wise 4-bit AdamW (signed int4 m_t + 4th-root
 *                                       uint4 v_t) + IEEE-754 BF16 SR + mSR (5.03 B/param static).
 *   3. fused_quant_act_int8_bf16_k    : 1-pass per-token absmax + symmetric int8 activation quant.
 *   4. fused_quant_ternary_bf16_k     : 1-pass ternary {-1,0,+1} / binary {-1,+1} weight quant.
 *   5. fused_fp8_e4m3_sr_int4_adamw_k : 1-pass FP8 E4M3FN master weight + exact IEEE-754 SR +
 *                                       block-wise 4-bit AdamW + mSR (2.03 B/param static).
 *   6. dequant_fp8_e4m3_to_bf16_k     : 1-pass FP8 E4M3FN uint8 -> BF16 dequantization (sm_86+).
 */

#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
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

__device__ __forceinline__ float warp_max_all(float v) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFu, v, offset));
    }
    return v;
}

__device__ __forceinline__ float half_warp_max_all(float v) {
    #pragma unroll
    for (int offset = 8; offset > 0; offset >>= 1) {
        v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFu, v, offset));
    }
    return v;
}

__device__ __forceinline__ float warp_sum_all(float v) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        v += __shfl_xor_sync(0xFFFFFFFFu, v, offset);
    }
    return v;
}

__device__ __forceinline__ float half_warp_sum_all(float v) {
    #pragma unroll
    for (int offset = 8; offset > 0; offset >>= 1) {
        v += __shfl_xor_sync(0xFFFFFFFFu, v, offset);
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

__device__ __forceinline__ float block_sum(float val, float* smem) {
    int lane = threadIdx.x & 31;
    int warp = threadIdx.x >> 5;
    int num_warps = (blockDim.x + 31) >> 5;
    val = warp_sum_all(val);
    if (lane == 0) smem[warp] = val;
    __syncthreads();
    if (warp == 0) {
        float wv = (lane < num_warps) ? smem[lane] : 0.0f;
        wv = warp_sum_all(wv);
        if (lane == 0) smem[0] = wv;
    }
    __syncthreads();
    return smem[0];
}

__device__ __forceinline__ float2 unpack_bf16x2(uint32_t p) {
    __nv_bfloat162 b2;
    memcpy(&b2, &p, sizeof(b2));
    return __bfloat1622float2(b2);
}

__device__ __forceinline__ uint32_t pack_bf16x2(float a, float b) {
    __nv_bfloat162 b2 = __floats2bfloat162_rn(a, b);
    uint32_t out;
    memcpy(&out, &b2, sizeof(out));
    return out;
}

__device__ __forceinline__ uint32_t quant4_f32_to_u32(
    float f0, float f1, float f2, float f3, float inv_sx
) {
    int q0 = __float2int_rn(fminf(fmaxf(f0 * inv_sx, -128.0f), 127.0f));
    int q1 = __float2int_rn(fminf(fmaxf(f1 * inv_sx, -128.0f), 127.0f));
    int q2 = __float2int_rn(fminf(fmaxf(f2 * inv_sx, -128.0f), 127.0f));
    int q3 = __float2int_rn(fminf(fmaxf(f3 * inv_sx, -128.0f), 127.0f));
    return (static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(q0))))
         | (static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(q1))) << 8)
         | (static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(q2))) << 16)
         | (static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(q3))) << 24);
}

__device__ __forceinline__ float uint4_bf16_absmax(uint4 v) {
    float2 f0 = unpack_bf16x2(v.x);
    float2 f1 = unpack_bf16x2(v.y);
    float2 f2 = unpack_bf16x2(v.z);
    float2 f3 = unpack_bf16x2(v.w);
    float m0 = fmaxf(fmaxf(fabsf(f0.x), fabsf(f0.y)), fmaxf(fabsf(f1.x), fabsf(f1.y)));
    float m1 = fmaxf(fmaxf(fabsf(f2.x), fabsf(f2.y)), fmaxf(fabsf(f3.x), fabsf(f3.y)));
    return fmaxf(m0, m1);
}

__device__ __forceinline__ uint2 quant_uint4_bf16_to_uint2_i8(uint4 v, float inv_sx) {
    float2 f0 = unpack_bf16x2(v.x);
    float2 f1 = unpack_bf16x2(v.y);
    float2 f2 = unpack_bf16x2(v.z);
    float2 f3 = unpack_bf16x2(v.w);
    uint2 out;
    out.x = quant4_f32_to_u32(f0.x, f0.y, f1.x, f1.y, inv_sx);
    out.y = quant4_f32_to_u32(f2.x, f2.y, f3.x, f3.y, inv_sx);
    return out;
}


__device__ __forceinline__ float fast_sqrtf(float x) {
    // Hardware MUFU.RSQ (~22.5-bit accuracy, ~10x fewer instructions than software sqrt.rn.f32)
    // with exact IEEE fallback for tiny subnormal-adjacent inputs < 1e-36.
    if (x > 1e-36f) return x * rsqrtf(x);
    return (x > 0.0f) ? sqrtf(x) : 0.0f;
}

__device__ __forceinline__ void block_scales_and_inv(
    float val1,
    float val2,
    float m_qmax,
    float v_qmax,
    float* m_sc_out,
    float* v_sc_out,
    float* smem1,
    float* smem2,
    float& inv_m_sc,
    float& inv_v_sc
) {
    int lane = threadIdx.x & 31;
    int warp = threadIdx.x >> 5;
    int num_warps = (blockDim.x + 31) >> 5;
    val1 = warp_max(val1);
    val2 = warp_max(val2);
    if (lane == 0) {
        smem1[warp] = val1;
        smem2[warp] = val2;
    }
    __syncthreads();
    if (warp == 0) {
        float wv1 = (lane < num_warps) ? smem1[lane] : 0.0f;
        float wv2 = (lane < num_warps) ? smem2[lane] : 0.0f;
        wv1 = warp_max(wv1);
        wv2 = warp_max(wv2);
        if (lane == 0) {
            float new_m_sc = fmaxf(wv1, 1e-12f) * (1.0f / m_qmax);
            float new_v_sc = fmaxf(wv2, 1e-12f) * (1.0f / v_qmax);
            *m_sc_out = new_m_sc;
            *v_sc_out = new_v_sc;
            smem1[0] = 1.0f / new_m_sc;
            smem2[0] = 1.0f / new_v_sc;
        }
    }
    __syncthreads();
    inv_m_sc = smem1[0];
    inv_v_sc = smem2[0];
}

struct SharedTensorDesc {
    uint64_t w_ptr;
    uint64_t g_ptr;
    uint64_t mq_ptr;
    uint64_t msc_ptr;
    uint64_t vq_ptr;
    uint64_t vsc_ptr;
    int64_t  n_elems;
    int64_t  t_blk_off;
    int64_t  t_blk_end;
    uint32_t rng_seed;
    int      t_idx;
    int      align_flags;  // bit 0: wg 4B-aligned, bit 1: mv 2B-aligned
};

__device__ __forceinline__ int find_tensor_idx(
    const int64_t* __restrict__ block_offsets,
    int num_tensors,
    int64_t gblk
) {
    int lo = 0;
    int hi = num_tensors - 1;
    while (lo < hi) {
        int mid = (lo + hi + 1) >> 1;
        if (__ldg(&block_offsets[mid]) <= gblk) {
            lo = mid;
        } else {
            hi = mid - 1;
        }
    }
    return lo;
}

__device__ __forceinline__ void load_shared_tensor_desc(
    SharedTensorDesc& desc,
    int t,
    const int64_t* __restrict__ block_offsets,
    const uint64_t* __restrict__ w_ptrs,
    const uint64_t* __restrict__ g_ptrs,
    const uint64_t* __restrict__ mq_ptrs,
    const uint64_t* __restrict__ msc_ptrs,
    const uint64_t* __restrict__ vq_ptrs,
    const uint64_t* __restrict__ vsc_ptrs,
    const int64_t* __restrict__ n_elems_arr,
    const uint32_t* __restrict__ rng_seeds
) {
    uint64_t wp = __ldg(&w_ptrs[t]);
    uint64_t gp = __ldg(&g_ptrs[t]);
    uint64_t mqp = __ldg(&mq_ptrs[t]);
    uint64_t vqp = __ldg(&vq_ptrs[t]);
    desc.w_ptr = wp;
    desc.g_ptr = gp;
    desc.mq_ptr = mqp;
    desc.msc_ptr = __ldg(&msc_ptrs[t]);
    desc.vq_ptr = vqp;
    desc.vsc_ptr = __ldg(&vsc_ptrs[t]);
    desc.n_elems = __ldg(&n_elems_arr[t]);
    desc.t_blk_off = __ldg(&block_offsets[t]);
    desc.t_blk_end = __ldg(&block_offsets[t + 1]);
    desc.rng_seed = __ldg(&rng_seeds[t]);
    desc.t_idx = t;
    int flags = 0;
    if (((wp | gp) & 3ULL) == 0ULL) flags |= 1;
    if (((mqp | vqp) & 1ULL) == 0ULL) flags |= 2;
    desc.align_flags = flags;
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
// 1b. 1-Launch Batched Multi-Tensor Block-wise 8-Bit AdamW + BF16 SR + mSR
//     Vectorized 2-elem/thread path (block_size in [64, 1024], 32-bit bfloat162
//     & 16-bit int8/uint8 coalesced loads/stores, shared descriptor, 2 barriers).
// ---------------------------------------------------------------------------
__global__ void fused_bf16_sr_int8_adamw_multi_vec2_k(
    const int64_t* __restrict__ block_offsets,
    const uint64_t* __restrict__ w_ptrs,
    const uint64_t* __restrict__ g_ptrs,
    const uint64_t* __restrict__ mq_ptrs,
    const uint64_t* __restrict__ msc_ptrs,
    const uint64_t* __restrict__ vq_ptrs,
    const uint64_t* __restrict__ vsc_ptrs,
    const int64_t* __restrict__ n_elems_arr,
    const uint32_t* __restrict__ rng_seeds,
    int num_tensors,
    int64_t total_blocks,
    int block_size,
    float beta1,
    float beta2,
    float eps,
    float decay_factor,
    float step_size,
    float inv_sqrt_bc2,
    int use_sr,
    int use_state_sr
) {
    __shared__ float sm_m[2][32];
    __shared__ float sm_v[2][32];
    __shared__ SharedTensorDesc s_desc;

    const int64_t base_b = total_blocks / static_cast<int64_t>(gridDim.x);
    const int64_t rem_b = total_blocks - base_b * static_cast<int64_t>(gridDim.x);
    const int64_t cta = static_cast<int64_t>(blockIdx.x);
    const int64_t blk_start = cta * base_b + (cta < rem_b ? cta : rem_b);
    const int64_t blk_end = blk_start + base_b + (cta < rem_b ? 1 : 0);
    if (blk_start >= blk_end) return;

    const int tid = threadIdx.x;  // 0 .. (block_size/2 - 1)
    const int half_bs = block_size >> 1;
    const float one_minus_b1 = 1.0f - beta1;
    const float one_minus_b2 = 1.0f - beta2;

    if (tid == 0) {
        int t0 = find_tensor_idx(block_offsets, num_tensors, blk_start);
        load_shared_tensor_desc(
            s_desc, t0, block_offsets, w_ptrs, g_ptrs, mq_ptrs, msc_ptrs,
            vq_ptrs, vsc_ptrs, n_elems_arr, rng_seeds
        );
    }
    __syncthreads();
    int64_t t_blk_end = s_desc.t_blk_end;

    int buf = 0;
    for (int64_t gblk = blk_start; gblk < blk_end; ++gblk, buf ^= 1) {
        if (gblk >= t_blk_end) {
            __syncthreads();
            if (tid == 0) {
                int t = s_desc.t_idx;
                int64_t next_end;
                do {
                    ++t;
                    next_end = __ldg(&block_offsets[t + 1]);
                } while (gblk >= next_end);
                load_shared_tensor_desc(
                    s_desc, t, block_offsets, w_ptrs, g_ptrs, mq_ptrs, msc_ptrs,
                    vq_ptrs, vsc_ptrs, n_elems_arr, rng_seeds
                );
            }
            __syncthreads();
            t_blk_end = s_desc.t_blk_end;
        }

        const int64_t blk = gblk - s_desc.t_blk_off;
        const int64_t pair_idx = blk * half_bs + tid;

        float w0 = 0.0f, m0 = 0.0f, s0 = 0.0f;
        float w1 = 0.0f, m1 = 0.0f, s1 = 0.0f;

        {
            const int64_t n_elems = s_desc.n_elems;
            const int flags = s_desc.align_flags;
            const int64_t i0 = pair_idx << 1;
            const int64_t i1 = i0 + 1;
            const __nv_bfloat16* w_in = reinterpret_cast<const __nv_bfloat16*>(s_desc.w_ptr);
            const __nv_bfloat16* g_in = reinterpret_cast<const __nv_bfloat16*>(s_desc.g_ptr);
            const int8_t* mq_in = reinterpret_cast<const int8_t*>(s_desc.mq_ptr);
            const uint8_t* vq_in = reinterpret_cast<const uint8_t*>(s_desc.vq_ptr);
            float m_sc_old = reinterpret_cast<const float*>(s_desc.msc_ptr)[blk];
            float v_sc_old = reinterpret_cast<const float*>(s_desc.vsc_ptr)[blk];

            if ((i1 < n_elems) && (flags == 3)) {
                __nv_bfloat162 w2 = reinterpret_cast<const __nv_bfloat162*>(w_in)[pair_idx];
                __nv_bfloat162 g2 = reinterpret_cast<const __nv_bfloat162*>(g_in)[pair_idx];
                uint16_t mq2 = reinterpret_cast<const uint16_t*>(mq_in)[pair_idx];
                uint16_t vq2 = reinterpret_cast<const uint16_t*>(vq_in)[pair_idx];

                w0 = __bfloat162float(w2.x);
                float g0 = __bfloat162float(g2.x);
                float m0_old = static_cast<float>(static_cast<int8_t>(mq2 & 0xFFu)) * m_sc_old;
                float s0_old = static_cast<float>(static_cast<uint8_t>(vq2 & 0xFFu)) * v_sc_old;
                m0 = m0_old * beta1 + g0 * one_minus_b1;
                float v0_fp = (s0_old * s0_old) * beta2 + (g0 * g0) * one_minus_b2;
                s0 = fast_sqrtf(v0_fp);

                w1 = __bfloat162float(w2.y);
                float g1 = __bfloat162float(g2.y);
                float m1_old = static_cast<float>(static_cast<int8_t>(mq2 >> 8)) * m_sc_old;
                float s1_old = static_cast<float>(static_cast<uint8_t>(vq2 >> 8)) * v_sc_old;
                m1 = m1_old * beta1 + g1 * one_minus_b1;
                float v1_fp = (s1_old * s1_old) * beta2 + (g1 * g1) * one_minus_b2;
                s1 = fast_sqrtf(v1_fp);
            } else {
                if (i0 < n_elems) {
                    w0 = __bfloat162float(w_in[i0]);
                    float g0 = __bfloat162float(g_in[i0]);
                    float m0_old = static_cast<float>(mq_in[i0]) * m_sc_old;
                    float s0_old = static_cast<float>(vq_in[i0]) * v_sc_old;
                    m0 = m0_old * beta1 + g0 * one_minus_b1;
                    float v0_fp = (s0_old * s0_old) * beta2 + (g0 * g0) * one_minus_b2;
                    s0 = fast_sqrtf(v0_fp);
                }
                if (i1 < n_elems) {
                    w1 = __bfloat162float(w_in[i1]);
                    float g1 = __bfloat162float(g_in[i1]);
                    float m1_old = static_cast<float>(mq_in[i1]) * m_sc_old;
                    float s1_old = static_cast<float>(vq_in[i1]) * v_sc_old;
                    m1 = m1_old * beta1 + g1 * one_minus_b1;
                    float v1_fp = (s1_old * s1_old) * beta2 + (g1 * g1) * one_minus_b2;
                    s1 = fast_sqrtf(v1_fp);
                }
            }
        }

        float inv_m_sc, inv_v_sc;
        block_scales_and_inv(
            fmaxf(fabsf(m0), fabsf(m1)),
            fmaxf(s0, s1),
            127.0f,
            255.0f,
            reinterpret_cast<float*>(s_desc.msc_ptr) + blk,
            reinterpret_cast<float*>(s_desc.vsc_ptr) + blk,
            sm_m[buf],
            sm_v[buf],
            inv_m_sc,
            inv_v_sc
        );

        const int64_t n_elems = s_desc.n_elems;
        const int flags = s_desc.align_flags;
        const int64_t i0 = pair_idx << 1;
        const int64_t i1 = i0 + 1;
        const bool v0_ok = i0 < n_elems;
        const bool v1_ok = i1 < n_elems;
        const uint32_t rng_seed = s_desc.rng_seed;
        int8_t qm0 = 0, qm1 = 0;
        uint8_t qv0 = 0, qv1 = 0;
        __nv_bfloat16 w0_out, w1_out;

        if (v0_ok) {
            uint32_t r0 = (use_sr || use_state_sr) ? hash_rng32(rng_seed, static_cast<uint64_t>(i0)) : 0u;
            float ms0 = m0 * inv_m_sc;
            float qm0_f = use_state_sr
                ? floorf(ms0 + static_cast<float>(r0 >> 16) * (1.0f / 65536.0f))
                : rintf(ms0);
            qm0 = static_cast<int8_t>(fminf(fmaxf(qm0_f, -127.0f), 127.0f));

            float qv0_f = fminf(fmaxf(rintf(s0 * inv_v_sc), 0.0f), 255.0f);
            if (s0 > 0.0f && qv0_f < 1.0f) qv0_f = 1.0f;
            qv0 = static_cast<uint8_t>(qv0_f);

            float denom0 = s0 * inv_sqrt_bc2 + eps;
            w0 = w0 * decay_factor - step_size * __fdividef(m0, denom0);
            w0_out = use_sr ? fp32_to_bf16_sr(w0, r0) : __float2bfloat16(w0);
        }
        if (v1_ok) {
            uint32_t r1 = (use_sr || use_state_sr) ? hash_rng32(rng_seed, static_cast<uint64_t>(i1)) : 0u;
            float ms1 = m1 * inv_m_sc;
            float qm1_f = use_state_sr
                ? floorf(ms1 + static_cast<float>(r1 >> 16) * (1.0f / 65536.0f))
                : rintf(ms1);
            qm1 = static_cast<int8_t>(fminf(fmaxf(qm1_f, -127.0f), 127.0f));

            float qv1_f = fminf(fmaxf(rintf(s1 * inv_v_sc), 0.0f), 255.0f);
            if (s1 > 0.0f && qv1_f < 1.0f) qv1_f = 1.0f;
            qv1 = static_cast<uint8_t>(qv1_f);

            float denom1 = s1 * inv_sqrt_bc2 + eps;
            w1 = w1 * decay_factor - step_size * __fdividef(m1, denom1);
            w1_out = use_sr ? fp32_to_bf16_sr(w1, r1) : __float2bfloat16(w1);
        }

        __nv_bfloat16* w_out = reinterpret_cast<__nv_bfloat16*>(s_desc.w_ptr);
        int8_t* mq_out = reinterpret_cast<int8_t*>(s_desc.mq_ptr);
        uint8_t* vq_out = reinterpret_cast<uint8_t*>(s_desc.vq_ptr);
        if (v1_ok && (flags & 1)) {
            __nv_bfloat162 w_pack;
            w_pack.x = w0_out;
            w_pack.y = w1_out;
            reinterpret_cast<__nv_bfloat162*>(w_out)[pair_idx] = w_pack;
        } else {
            if (v0_ok) w_out[i0] = w0_out;
            if (v1_ok) w_out[i1] = w1_out;
        }

        if (flags & 2) {
            reinterpret_cast<uint16_t*>(mq_out)[pair_idx] =
                static_cast<uint16_t>(static_cast<uint8_t>(qm0)) |
                (static_cast<uint16_t>(static_cast<uint8_t>(qm1)) << 8);
            reinterpret_cast<uint16_t*>(vq_out)[pair_idx] =
                static_cast<uint16_t>(qv0) | (static_cast<uint16_t>(qv1) << 8);
        } else {
            mq_out[i0] = qm0;
            mq_out[i1] = qm1;
            vq_out[i0] = qv0;
            vq_out[i1] = qv1;
        }
    }
}

// Scalar 1-elem/thread fallback for block_size == 32 (keeps 1 full warp per block)
__global__ void fused_bf16_sr_int8_adamw_multi_scalar_k(
    const int64_t* __restrict__ block_offsets,
    const uint64_t* __restrict__ w_ptrs,
    const uint64_t* __restrict__ g_ptrs,
    const uint64_t* __restrict__ mq_ptrs,
    const uint64_t* __restrict__ msc_ptrs,
    const uint64_t* __restrict__ vq_ptrs,
    const uint64_t* __restrict__ vsc_ptrs,
    const int64_t* __restrict__ n_elems_arr,
    const uint32_t* __restrict__ rng_seeds,
    int num_tensors,
    int64_t total_blocks,
    int block_size,
    float beta1,
    float beta2,
    float eps,
    float decay_factor,
    float step_size,
    float inv_sqrt_bc2,
    int use_sr,
    int use_state_sr
) {
    __shared__ float sm_m[2][32];
    __shared__ float sm_v[2][32];
    __shared__ SharedTensorDesc s_desc;

    const int64_t base_b = total_blocks / static_cast<int64_t>(gridDim.x);
    const int64_t rem_b = total_blocks - base_b * static_cast<int64_t>(gridDim.x);
    const int64_t cta = static_cast<int64_t>(blockIdx.x);
    const int64_t blk_start = cta * base_b + (cta < rem_b ? cta : rem_b);
    const int64_t blk_end = blk_start + base_b + (cta < rem_b ? 1 : 0);
    if (blk_start >= blk_end) return;

    const int tid = threadIdx.x;
    const float one_minus_b1 = 1.0f - beta1;
    const float one_minus_b2 = 1.0f - beta2;

    if (tid == 0) {
        int t0 = find_tensor_idx(block_offsets, num_tensors, blk_start);
        load_shared_tensor_desc(
            s_desc, t0, block_offsets, w_ptrs, g_ptrs, mq_ptrs, msc_ptrs,
            vq_ptrs, vsc_ptrs, n_elems_arr, rng_seeds
        );
    }
    __syncthreads();
    int64_t t_blk_end = s_desc.t_blk_end;

    int buf = 0;
    for (int64_t gblk = blk_start; gblk < blk_end; ++gblk, buf ^= 1) {
        if (gblk >= t_blk_end) {
            __syncthreads();
            if (tid == 0) {
                int t = s_desc.t_idx;
                int64_t next_end;
                do {
                    ++t;
                    next_end = __ldg(&block_offsets[t + 1]);
                } while (gblk >= next_end);
                load_shared_tensor_desc(
                    s_desc, t, block_offsets, w_ptrs, g_ptrs, mq_ptrs, msc_ptrs,
                    vq_ptrs, vsc_ptrs, n_elems_arr, rng_seeds
                );
            }
            __syncthreads();
            t_blk_end = s_desc.t_blk_end;
        }

        __nv_bfloat16* w = reinterpret_cast<__nv_bfloat16*>(s_desc.w_ptr);
        const __nv_bfloat16* g = reinterpret_cast<const __nv_bfloat16*>(s_desc.g_ptr);
        int8_t* m_q = reinterpret_cast<int8_t*>(s_desc.mq_ptr);
        float* m_sc = reinterpret_cast<float*>(s_desc.msc_ptr);
        uint8_t* v_q = reinterpret_cast<uint8_t*>(s_desc.vq_ptr);
        float* v_sc = reinterpret_cast<float*>(s_desc.vsc_ptr);
        const int64_t n_elems = s_desc.n_elems;
        const int64_t blk = gblk - s_desc.t_blk_off;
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
            m_fp = m_old * beta1 + g_fp * one_minus_b1;
            float v_fp = (s_old * s_old) * beta2 + (g_fp * g_fp) * one_minus_b2;
            s_new = fast_sqrtf(v_fp);
        }

        float inv_m_sc, inv_v_sc;
        block_scales_and_inv(
            fabsf(m_fp), s_new, 127.0f, 255.0f,
            &m_sc[blk], &v_sc[blk], sm_m[buf], sm_v[buf], inv_m_sc, inv_v_sc
        );

        if (valid) {
            uint32_t r32 = (use_sr || use_state_sr)
                ? hash_rng32(s_desc.rng_seed, static_cast<uint64_t>(idx))
                : 0u;
            float m_scaled = m_fp * inv_m_sc;
            float q_m_f = use_state_sr
                ? floorf(m_scaled + static_cast<float>(r32 >> 16) * (1.0f / 65536.0f))
                : rintf(m_scaled);
            m_q[idx] = static_cast<int8_t>(fminf(fmaxf(q_m_f, -127.0f), 127.0f));

            float q_v_f = fminf(fmaxf(rintf(s_new * inv_v_sc), 0.0f), 255.0f);
            if (s_new > 0.0f && q_v_f < 1.0f) q_v_f = 1.0f;
            v_q[idx] = static_cast<uint8_t>(q_v_f);

            float denom = s_new * inv_sqrt_bc2 + eps;
            w_fp = w_fp * decay_factor - step_size * __fdividef(m_fp, denom);
            w[idx] = use_sr ? fp32_to_bf16_sr(w_fp, r32) : __float2bfloat16(w_fp);
        } else {
            m_q[idx] = 0;
            v_q[idx] = 0;
        }
    }
}

// ---------------------------------------------------------------------------
// 2b. 1-Launch Batched Multi-Tensor Block-wise 4-Bit AdamW + BF16 SR + mSR
//     Vectorized 32-bit bfloat162 loads/stores, shared descriptor, 2 barriers.
// ---------------------------------------------------------------------------
__global__ void fused_bf16_sr_int4_adamw_multi_k(
    const int64_t* __restrict__ block_offsets,
    const uint64_t* __restrict__ w_ptrs,
    const uint64_t* __restrict__ g_ptrs,
    const uint64_t* __restrict__ mq_ptrs,
    const uint64_t* __restrict__ msc_ptrs,
    const uint64_t* __restrict__ vq_ptrs,
    const uint64_t* __restrict__ vsc_ptrs,
    const int64_t* __restrict__ n_elems_arr,
    const uint32_t* __restrict__ rng_seeds,
    int num_tensors,
    int64_t total_blocks,
    int block_size,
    float beta1,
    float beta2,
    float eps,
    float decay_factor,
    float step_size,
    float inv_sqrt_bc2,
    int use_sr,
    int use_state_sr
) {
    __shared__ float sm_m[2][32];
    __shared__ float sm_v[2][32];
    __shared__ SharedTensorDesc s_desc;

    const int64_t base_b = total_blocks / static_cast<int64_t>(gridDim.x);
    const int64_t rem_b = total_blocks - base_b * static_cast<int64_t>(gridDim.x);
    const int64_t cta = static_cast<int64_t>(blockIdx.x);
    const int64_t blk_start = cta * base_b + (cta < rem_b ? cta : rem_b);
    const int64_t blk_end = blk_start + base_b + (cta < rem_b ? 1 : 0);
    if (blk_start >= blk_end) return;

    const int tid = threadIdx.x;  // 0 .. (block_size/2 - 1)
    const int half_bs = block_size >> 1;
    const float one_minus_b1 = 1.0f - beta1;
    const float one_minus_b2 = 1.0f - beta2;

    if (tid == 0) {
        int t0 = find_tensor_idx(block_offsets, num_tensors, blk_start);
        load_shared_tensor_desc(
            s_desc, t0, block_offsets, w_ptrs, g_ptrs, mq_ptrs, msc_ptrs,
            vq_ptrs, vsc_ptrs, n_elems_arr, rng_seeds
        );
    }
    __syncthreads();
    int64_t t_blk_end = s_desc.t_blk_end;

    int buf = 0;
    for (int64_t gblk = blk_start; gblk < blk_end; ++gblk, buf ^= 1) {
        if (gblk >= t_blk_end) {
            __syncthreads();
            if (tid == 0) {
                int t = s_desc.t_idx;
                int64_t next_end;
                do {
                    ++t;
                    next_end = __ldg(&block_offsets[t + 1]);
                } while (gblk >= next_end);
                load_shared_tensor_desc(
                    s_desc, t, block_offsets, w_ptrs, g_ptrs, mq_ptrs, msc_ptrs,
                    vq_ptrs, vsc_ptrs, n_elems_arr, rng_seeds
                );
            }
            __syncthreads();
            t_blk_end = s_desc.t_blk_end;
        }

        const int64_t n_elems = s_desc.n_elems;
        const int64_t blk = gblk - s_desc.t_blk_off;
        const int flags = s_desc.align_flags;
        const int64_t byte_idx = blk * half_bs + tid;
        const int64_t i0 = byte_idx << 1;
        const int64_t i1 = i0 + 1;
        const bool v0_ok = i0 < n_elems;
        const bool v1_ok = i1 < n_elems;

        float w0 = 0.0f, m0 = 0.0f, s0 = 0.0f, r0 = 0.0f;
        float w1 = 0.0f, m1 = 0.0f, s1 = 0.0f, r1 = 0.0f;

        {
            const __nv_bfloat16* w_in = reinterpret_cast<const __nv_bfloat16*>(s_desc.w_ptr);
            const __nv_bfloat16* g_in = reinterpret_cast<const __nv_bfloat16*>(s_desc.g_ptr);
            float m_sc_old = reinterpret_cast<const float*>(s_desc.msc_ptr)[blk];
            float v_sc_old = reinterpret_cast<const float*>(s_desc.vsc_ptr)[blk];
            uint8_t m_byte = reinterpret_cast<const uint8_t*>(s_desc.mq_ptr)[byte_idx];
            uint8_t v_byte = reinterpret_cast<const uint8_t*>(s_desc.vq_ptr)[byte_idx];

            if (v1_ok && (flags & 1)) {
                __nv_bfloat162 w2 = reinterpret_cast<const __nv_bfloat162*>(w_in)[byte_idx];
                __nv_bfloat162 g2 = reinterpret_cast<const __nv_bfloat162*>(g_in)[byte_idx];

                w0 = __bfloat162float(w2.x);
                float g0 = __bfloat162float(g2.x);
                float m0_old = static_cast<float>(static_cast<int>(m_byte & 0x0Fu) - 8) * m_sc_old;
                float r0_old = static_cast<float>(v_byte & 0x0Fu) * v_sc_old;
                float s0_old = r0_old * r0_old;
                m0 = m0_old * beta1 + g0 * one_minus_b1;
                float v0_new = (s0_old * s0_old) * beta2 + (g0 * g0) * one_minus_b2;
                s0 = fast_sqrtf(v0_new);
                r0 = fast_sqrtf(s0);

                w1 = __bfloat162float(w2.y);
                float g1 = __bfloat162float(g2.y);
                float m1_old = static_cast<float>(static_cast<int>((m_byte >> 4) & 0x0Fu) - 8) * m_sc_old;
                float r1_old = static_cast<float>((v_byte >> 4) & 0x0Fu) * v_sc_old;
                float s1_old = r1_old * r1_old;
                m1 = m1_old * beta1 + g1 * one_minus_b1;
                float v1_new = (s1_old * s1_old) * beta2 + (g1 * g1) * one_minus_b2;
                s1 = fast_sqrtf(v1_new);
                r1 = fast_sqrtf(s1);
            } else {
                if (v0_ok) {
                    w0 = __bfloat162float(w_in[i0]);
                    float g0 = __bfloat162float(g_in[i0]);
                    float m0_old = static_cast<float>(static_cast<int>(m_byte & 0x0Fu) - 8) * m_sc_old;
                    float r0_old = static_cast<float>(v_byte & 0x0Fu) * v_sc_old;
                    float s0_old = r0_old * r0_old;
                    m0 = m0_old * beta1 + g0 * one_minus_b1;
                    float v0_new = (s0_old * s0_old) * beta2 + (g0 * g0) * one_minus_b2;
                    s0 = fast_sqrtf(v0_new);
                    r0 = fast_sqrtf(s0);
                }
                if (v1_ok) {
                    w1 = __bfloat162float(w_in[i1]);
                    float g1 = __bfloat162float(g_in[i1]);
                    float m1_old = static_cast<float>(static_cast<int>((m_byte >> 4) & 0x0Fu) - 8) * m_sc_old;
                    float r1_old = static_cast<float>((v_byte >> 4) & 0x0Fu) * v_sc_old;
                    float s1_old = r1_old * r1_old;
                    m1 = m1_old * beta1 + g1 * one_minus_b1;
                    float v1_new = (s1_old * s1_old) * beta2 + (g1 * g1) * one_minus_b2;
                    s1 = fast_sqrtf(v1_new);
                    r1 = fast_sqrtf(s1);
                }
            }
        }

        float inv_m_sc, inv_v_sc;
        block_scales_and_inv(
            fmaxf(fabsf(m0), fabsf(m1)),
            fmaxf(r0, r1),
            7.0f,
            15.0f,
            reinterpret_cast<float*>(s_desc.msc_ptr) + blk,
            reinterpret_cast<float*>(s_desc.vsc_ptr) + blk,
            sm_m[buf],
            sm_v[buf],
            inv_m_sc,
            inv_v_sc
        );

        const uint32_t rng_seed = s_desc.rng_seed;
        uint8_t qm0 = 8u, qm1 = 8u;  // 8 encodes 0
        uint8_t qv0 = 0u, qv1 = 0u;
        __nv_bfloat16 w0_out, w1_out;

        if (v0_ok) {
            uint32_t rng0 = (use_sr || use_state_sr) ? hash_rng32(rng_seed, static_cast<uint64_t>(i0)) : 0u;
            float ms0 = m0 * inv_m_sc;
            float qm0_f = use_state_sr
                ? floorf(ms0 + static_cast<float>(rng0 >> 16) * (1.0f / 65536.0f))
                : rintf(ms0);
            qm0 = static_cast<uint8_t>(static_cast<int>(fminf(fmaxf(qm0_f, -7.0f), 7.0f)) + 8);

            float qv0_f = fminf(fmaxf(rintf(r0 * inv_v_sc), 0.0f), 15.0f);
            if (r0 > 0.0f && qv0_f < 1.0f) qv0_f = 1.0f;
            qv0 = static_cast<uint8_t>(qv0_f);

            float denom0 = s0 * inv_sqrt_bc2 + eps;
            w0 = w0 * decay_factor - step_size * __fdividef(m0, denom0);
            w0_out = use_sr ? fp32_to_bf16_sr(w0, rng0) : __float2bfloat16(w0);
        }
        if (v1_ok) {
            uint32_t rng1 = (use_sr || use_state_sr) ? hash_rng32(rng_seed, static_cast<uint64_t>(i1)) : 0u;
            float ms1 = m1 * inv_m_sc;
            float qm1_f = use_state_sr
                ? floorf(ms1 + static_cast<float>(rng1 >> 16) * (1.0f / 65536.0f))
                : rintf(ms1);
            qm1 = static_cast<uint8_t>(static_cast<int>(fminf(fmaxf(qm1_f, -7.0f), 7.0f)) + 8);

            float qv1_f = fminf(fmaxf(rintf(r1 * inv_v_sc), 0.0f), 15.0f);
            if (r1 > 0.0f && qv1_f < 1.0f) qv1_f = 1.0f;
            qv1 = static_cast<uint8_t>(qv1_f);

            float denom1 = s1 * inv_sqrt_bc2 + eps;
            w1 = w1 * decay_factor - step_size * __fdividef(m1, denom1);
            w1_out = use_sr ? fp32_to_bf16_sr(w1, rng1) : __float2bfloat16(w1);
        }

        __nv_bfloat16* w_out = reinterpret_cast<__nv_bfloat16*>(s_desc.w_ptr);
        if (v1_ok && (flags & 1)) {
            __nv_bfloat162 w_pack;
            w_pack.x = w0_out;
            w_pack.y = w1_out;
            reinterpret_cast<__nv_bfloat162*>(w_out)[byte_idx] = w_pack;
        } else {
            if (v0_ok) w_out[i0] = w0_out;
            if (v1_ok) w_out[i1] = w1_out;
        }

        reinterpret_cast<uint8_t*>(s_desc.mq_ptr)[byte_idx] = (qm0 & 0x0Fu) | ((qm1 & 0x0Fu) << 4);
        reinterpret_cast<uint8_t*>(s_desc.vq_ptr)[byte_idx] = (qv0 & 0x0Fu) | ((qv1 & 0x0Fu) << 4);
    }
}

// ---------------------------------------------------------------------------
// 3. 1-Pass Vectorized Per-Token Symmetric INT8 Activation Quantization (BF16 -> INT8 + FP32 scale)
//    - 128-bit uint4 loads (8 x BF16) + 64-bit uint2 stores (8 x INT8) when K % 8 == 0 & aligned.
//    - Register-cached single global read for K <= 8192; half-warp / warp multi-row for K <= 1024.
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

// Half-warp (16 threads) per row, 8 rows per 128-thread block, K_vec <= 16 (K <= 128)
__global__ void fused_quant_act_int8_bf16_hw_k(
    const uint4* __restrict__ x_v,
    uint2* __restrict__ y_v,
    float* __restrict__ scales,
    int M,
    int K_vec,
    float eps
) {
    const int hw_id = threadIdx.x >> 4;   // 0..7
    const int lane = threadIdx.x & 15;    // 0..15
    const int row = blockIdx.x * 8 + hw_id;
    if (row >= M) return;

    const uint4* x_row = x_v + static_cast<int64_t>(row) * K_vec;
    uint2* y_row = y_v + static_cast<int64_t>(row) * K_vec;

    uint4 v = make_uint4(0u, 0u, 0u, 0u);
    float local_max = 0.0f;
    if (lane < K_vec) {
        v = x_row[lane];
        local_max = uint4_bf16_absmax(v);
    }
    float amax = half_warp_max_all(local_max);
    float sx = fmaxf(amax, eps);
    if (lane == 0) {
        scales[row] = sx;
    }
    if (lane < K_vec) {
        y_row[lane] = quant_uint4_bf16_to_uint2_i8(v, 127.0f / sx);
    }
}

// Warp (32 threads) per row, 4 rows per 128-thread block, K_vec <= 32 * MAX_VECS (K <= 1024)
template <int MAX_VECS>
__global__ void fused_quant_act_int8_bf16_warp_k(
    const uint4* __restrict__ x_v,
    uint2* __restrict__ y_v,
    float* __restrict__ scales,
    int M,
    int K_vec,
    float eps
) {
    const int warp_id = threadIdx.x >> 5;  // 0..3
    const int lane = threadIdx.x & 31;     // 0..31
    const int row = blockIdx.x * 4 + warp_id;
    if (row >= M) return;

    const uint4* x_row = x_v + static_cast<int64_t>(row) * K_vec;
    uint2* y_row = y_v + static_cast<int64_t>(row) * K_vec;

    uint4 regs[MAX_VECS];
    float local_max = 0.0f;
    #pragma unroll
    for (int i = 0; i < MAX_VECS; ++i) {
        int j = lane + i * 32;
        if (j < K_vec) {
            regs[i] = x_row[j];
            local_max = fmaxf(local_max, uint4_bf16_absmax(regs[i]));
        }
    }
    float amax = warp_max_all(local_max);
    float sx = fmaxf(amax, eps);
    if (lane == 0) {
        scales[row] = sx;
    }
    float inv_sx = 127.0f / sx;
    #pragma unroll
    for (int i = 0; i < MAX_VECS; ++i) {
        int j = lane + i * 32;
        if (j < K_vec) {
            y_row[j] = quant_uint4_bf16_to_uint2_i8(regs[i], inv_sx);
        }
    }
}

// Block per row, 1-pass register-cached vectorized (K <= 8192)
template <int THREADS, int MAX_VECS>
__global__ void fused_quant_act_int8_bf16_blk_cached_k(
    const uint4* __restrict__ x_v,
    uint2* __restrict__ y_v,
    float* __restrict__ scales,
    int K_vec,
    float eps
) {
    __shared__ float sm[32];
    const int row = blockIdx.x;
    const int tid = threadIdx.x;
    const uint4* x_row = x_v + static_cast<int64_t>(row) * K_vec;
    uint2* y_row = y_v + static_cast<int64_t>(row) * K_vec;

    uint4 regs[MAX_VECS];
    float local_max = 0.0f;
    #pragma unroll
    for (int i = 0; i < MAX_VECS; ++i) {
        int j = tid + i * THREADS;
        if (j < K_vec) {
            regs[i] = x_row[j];
            local_max = fmaxf(local_max, uint4_bf16_absmax(regs[i]));
        }
    }
    float amax = block_max(local_max, sm);
    float sx = fmaxf(amax, eps);
    if (tid == 0) {
        scales[row] = sx;
    }
    float inv_sx = 127.0f / sx;
    #pragma unroll
    for (int i = 0; i < MAX_VECS; ++i) {
        int j = tid + i * THREADS;
        if (j < K_vec) {
            y_row[j] = quant_uint4_bf16_to_uint2_i8(regs[i], inv_sx);
        }
    }
}

// Block per row, 2-pass vectorized for arbitrarily large K > 8192
__global__ void fused_quant_act_int8_bf16_blk_vec_k(
    const uint4* __restrict__ x_v,
    uint2* __restrict__ y_v,
    float* __restrict__ scales,
    int K_vec,
    float eps
) {
    __shared__ float sm[32];
    const int row = blockIdx.x;
    const int tid = threadIdx.x;
    const uint4* x_row = x_v + static_cast<int64_t>(row) * K_vec;
    uint2* y_row = y_v + static_cast<int64_t>(row) * K_vec;

    float local_max = 0.0f;
    for (int j = tid; j < K_vec; j += blockDim.x) {
        local_max = fmaxf(local_max, uint4_bf16_absmax(x_row[j]));
    }
    float amax = block_max(local_max, sm);
    float sx = fmaxf(amax, eps);
    if (tid == 0) {
        scales[row] = sx;
    }
    float inv_sx = 127.0f / sx;
    for (int j = tid; j < K_vec; j += blockDim.x) {
        y_row[j] = quant_uint4_bf16_to_uint2_i8(x_row[j], inv_sx);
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

EXPORT_API int launch_bf16_sr_int8_adamw_multi(
    void* static_dev_ptr,
    const void* static_host_ptr,
    void* dyn_dev_ptr,
    const void* dyn_host_ptr,
    int num_tensors,
    int64_t total_blocks,
    int block_size,
    float beta1,
    float beta2,
    float eps,
    float decay_factor,
    float step_size,
    float inv_sqrt_bc2,
    int use_sr,
    int use_state_sr,
    void* stream_ptr
) {
    if (num_tensors <= 0 || total_blocks <= 0) return 0;
    cudaStream_t st = reinterpret_cast<cudaStream_t>(stream_ptr);
    if (static_host_ptr != nullptr) {
        const size_t static_bytes = static_cast<size_t>(7LL * num_tensors + 1LL) * sizeof(uint64_t);
        cudaError_t cpy_err = cudaMemcpyAsync(
            static_dev_ptr, static_host_ptr, static_bytes, cudaMemcpyHostToDevice, st
        );
        if (cpy_err != cudaSuccess) return static_cast<int>(cpy_err);
    }
    if (dyn_host_ptr != nullptr) {
        const size_t dyn_bytes = static_cast<size_t>(num_tensors) * (sizeof(uint64_t) + sizeof(uint32_t));
        cudaError_t cpy_err = cudaMemcpyAsync(
            dyn_dev_ptr, dyn_host_ptr, dyn_bytes, cudaMemcpyHostToDevice, st
        );
        if (cpy_err != cudaSuccess) return static_cast<int>(cpy_err);
    }

    const int64_t* block_offsets = reinterpret_cast<const int64_t*>(static_dev_ptr);
    const uint64_t* w_ptrs = reinterpret_cast<const uint64_t*>(block_offsets + (num_tensors + 1));
    const uint64_t* mq_ptrs = w_ptrs + num_tensors;
    const uint64_t* msc_ptrs = mq_ptrs + num_tensors;
    const uint64_t* vq_ptrs = msc_ptrs + num_tensors;
    const uint64_t* vsc_ptrs = vq_ptrs + num_tensors;
    const int64_t* n_elems_arr = reinterpret_cast<const int64_t*>(vsc_ptrs + num_tensors);

    const uint64_t* g_ptrs = reinterpret_cast<const uint64_t*>(dyn_dev_ptr);
    const uint32_t* rng_seeds = reinterpret_cast<const uint32_t*>(g_ptrs + num_tensors);

    constexpr int64_t kMaxMultiGrid = 8192;
    const unsigned int grid_x = static_cast<unsigned int>(
        total_blocks < kMaxMultiGrid ? total_blocks : kMaxMultiGrid
    );

    if (block_size >= 64) {
        const int threads = block_size >> 1;
        fused_bf16_sr_int8_adamw_multi_vec2_k<<<grid_x, threads, 0, st>>>(
            block_offsets, w_ptrs, g_ptrs, mq_ptrs, msc_ptrs, vq_ptrs, vsc_ptrs,
            n_elems_arr, rng_seeds, num_tensors, total_blocks, block_size,
            beta1, beta2, eps, decay_factor, step_size, inv_sqrt_bc2, use_sr, use_state_sr
        );
    } else {
        fused_bf16_sr_int8_adamw_multi_scalar_k<<<grid_x, block_size, 0, st>>>(
            block_offsets, w_ptrs, g_ptrs, mq_ptrs, msc_ptrs, vq_ptrs, vsc_ptrs,
            n_elems_arr, rng_seeds, num_tensors, total_blocks, block_size,
            beta1, beta2, eps, decay_factor, step_size, inv_sqrt_bc2, use_sr, use_state_sr
        );
    }
    return static_cast<int>(cudaGetLastError());
}

EXPORT_API int launch_bf16_sr_int4_adamw_multi(
    void* static_dev_ptr,
    const void* static_host_ptr,
    void* dyn_dev_ptr,
    const void* dyn_host_ptr,
    int num_tensors,
    int64_t total_blocks,
    int block_size,
    float beta1,
    float beta2,
    float eps,
    float decay_factor,
    float step_size,
    float inv_sqrt_bc2,
    int use_sr,
    int use_state_sr,
    void* stream_ptr
) {
    if (num_tensors <= 0 || total_blocks <= 0) return 0;
    cudaStream_t st = reinterpret_cast<cudaStream_t>(stream_ptr);
    if (static_host_ptr != nullptr) {
        const size_t static_bytes = static_cast<size_t>(7LL * num_tensors + 1LL) * sizeof(uint64_t);
        cudaError_t cpy_err = cudaMemcpyAsync(
            static_dev_ptr, static_host_ptr, static_bytes, cudaMemcpyHostToDevice, st
        );
        if (cpy_err != cudaSuccess) return static_cast<int>(cpy_err);
    }
    if (dyn_host_ptr != nullptr) {
        const size_t dyn_bytes = static_cast<size_t>(num_tensors) * (sizeof(uint64_t) + sizeof(uint32_t));
        cudaError_t cpy_err = cudaMemcpyAsync(
            dyn_dev_ptr, dyn_host_ptr, dyn_bytes, cudaMemcpyHostToDevice, st
        );
        if (cpy_err != cudaSuccess) return static_cast<int>(cpy_err);
    }

    const int64_t* block_offsets = reinterpret_cast<const int64_t*>(static_dev_ptr);
    const uint64_t* w_ptrs = reinterpret_cast<const uint64_t*>(block_offsets + (num_tensors + 1));
    const uint64_t* mq_ptrs = w_ptrs + num_tensors;
    const uint64_t* msc_ptrs = mq_ptrs + num_tensors;
    const uint64_t* vq_ptrs = msc_ptrs + num_tensors;
    const uint64_t* vsc_ptrs = vq_ptrs + num_tensors;
    const int64_t* n_elems_arr = reinterpret_cast<const int64_t*>(vsc_ptrs + num_tensors);

    const uint64_t* g_ptrs = reinterpret_cast<const uint64_t*>(dyn_dev_ptr);
    const uint32_t* rng_seeds = reinterpret_cast<const uint32_t*>(g_ptrs + num_tensors);

    constexpr int64_t kMaxMultiGrid = 8192;
    const unsigned int grid_x = static_cast<unsigned int>(
        total_blocks < kMaxMultiGrid ? total_blocks : kMaxMultiGrid
    );
    const int threads = block_size >> 1;
    fused_bf16_sr_int4_adamw_multi_k<<<grid_x, threads, 0, st>>>(
        block_offsets, w_ptrs, g_ptrs, mq_ptrs, msc_ptrs, vq_ptrs, vsc_ptrs,
        n_elems_arr, rng_seeds, num_tensors, total_blocks, block_size,
        beta1, beta2, eps, decay_factor, step_size, inv_sqrt_bc2, use_sr, use_state_sr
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
    cudaStream_t st = reinterpret_cast<cudaStream_t>(stream_ptr);
    const bool aligned = ((K & 7) == 0)
        && ((reinterpret_cast<uintptr_t>(x_ptr) & 15u) == 0u)
        && ((reinterpret_cast<uintptr_t>(y_ptr) & 7u) == 0u);

    if (aligned) {
        const int K_vec = K >> 3;
        const uint4* xv = reinterpret_cast<const uint4*>(x_ptr);
        uint2* yv = reinterpret_cast<uint2*>(y_ptr);
        float* sc = reinterpret_cast<float*>(scales_ptr);

        if (K_vec <= 16) {
            unsigned int blocks = static_cast<unsigned int>((M + 7) >> 3);
            fused_quant_act_int8_bf16_hw_k<<<blocks, 128, 0, st>>>(xv, yv, sc, M, K_vec, eps);
        } else if (K_vec <= 32) {
            unsigned int blocks = static_cast<unsigned int>((M + 3) >> 2);
            fused_quant_act_int8_bf16_warp_k<1><<<blocks, 128, 0, st>>>(xv, yv, sc, M, K_vec, eps);
        } else if (K_vec <= 64) {
            unsigned int blocks = static_cast<unsigned int>((M + 3) >> 2);
            fused_quant_act_int8_bf16_warp_k<2><<<blocks, 128, 0, st>>>(xv, yv, sc, M, K_vec, eps);
        } else if (K_vec <= 128) {
            unsigned int blocks = static_cast<unsigned int>((M + 3) >> 2);
            fused_quant_act_int8_bf16_warp_k<4><<<blocks, 128, 0, st>>>(xv, yv, sc, M, K_vec, eps);
        } else if (K_vec <= 256) {
            fused_quant_act_int8_bf16_blk_cached_k<256, 1><<<static_cast<unsigned int>(M), 256, 0, st>>>(
                xv, yv, sc, K_vec, eps
            );
        } else if (K_vec <= 512) {
            fused_quant_act_int8_bf16_blk_cached_k<256, 2><<<static_cast<unsigned int>(M), 256, 0, st>>>(
                xv, yv, sc, K_vec, eps
            );
        } else if (K_vec <= 1024) {
            fused_quant_act_int8_bf16_blk_cached_k<512, 2><<<static_cast<unsigned int>(M), 512, 0, st>>>(
                xv, yv, sc, K_vec, eps
            );
        } else {
            fused_quant_act_int8_bf16_blk_vec_k<<<static_cast<unsigned int>(M), 512, 0, st>>>(
                xv, yv, sc, K_vec, eps
            );
        }
        return static_cast<int>(cudaGetLastError());
    }

    int threads = (K <= 256) ? 128 : ((K <= 1024) ? 256 : 512);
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
// 5. Pure-GPU FP8 E4M3FN Master Weights + Exact IEEE-754 SR + INT4 States
//    Total static linear VRAM: 1.00 B (FP8 w) + 1.031 B (INT4 m_t/v_t) = 2.031 B/Param!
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

// ---------------------------------------------------------------------------
// 7 & 8. 128-bit Vectorized Native CUDA C SwiGLU Forward & Backward (BF16)
//        y = silu(gate) * up = (gate / (1 + exp(-gate))) * up
// ---------------------------------------------------------------------------
__device__ __forceinline__ float swiglu_silu_f32(float g) {
    return g / (1.0f + expf(-g));
}

__device__ __forceinline__ float swiglu_silu_fast_f32(float g) {
    return g * __frcp_rn(1.0f + __expf(-g));
}

__global__ void fused_swiglu_fwd_bf16_vec_k(
    const __nv_bfloat16* __restrict__ gate,
    const __nv_bfloat16* __restrict__ up,
    __nv_bfloat16* __restrict__ out,
    int64_t n_elems
) {
    const int64_t n_vec = n_elems >> 3;
    const uint4* g_v = reinterpret_cast<const uint4*>(gate);
    const uint4* u_v = reinterpret_cast<const uint4*>(up);
    uint4* o_v = reinterpret_cast<uint4*>(out);

    int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
    for (; idx < n_vec; idx += stride) {
        uint4 gv = g_v[idx];
        uint4 uv = u_v[idx];

        float2 g0 = unpack_bf16x2(gv.x), u0 = unpack_bf16x2(uv.x);
        float2 g1 = unpack_bf16x2(gv.y), u1 = unpack_bf16x2(uv.y);
        float2 g2 = unpack_bf16x2(gv.z), u2 = unpack_bf16x2(uv.z);
        float2 g3 = unpack_bf16x2(gv.w), u3 = unpack_bf16x2(uv.w);

        uint4 ov;
        ov.x = pack_bf16x2(swiglu_silu_f32(g0.x) * u0.x, swiglu_silu_f32(g0.y) * u0.y);
        ov.y = pack_bf16x2(swiglu_silu_f32(g1.x) * u1.x, swiglu_silu_f32(g1.y) * u1.y);
        ov.z = pack_bf16x2(swiglu_silu_f32(g2.x) * u2.x, swiglu_silu_f32(g2.y) * u2.y);
        ov.w = pack_bf16x2(swiglu_silu_f32(g3.x) * u3.x, swiglu_silu_f32(g3.y) * u3.y);
        o_v[idx] = ov;
    }

    const int64_t tail_start = n_vec << 3;
    if (blockIdx.x == 0 && (tail_start + threadIdx.x) < n_elems) {
        int64_t t = tail_start + threadIdx.x;
        float g = __bfloat162float(gate[t]);
        float u = __bfloat162float(up[t]);
        out[t] = __float2bfloat16(swiglu_silu_f32(g) * u);
    }
}

__global__ void fused_swiglu_fwd_bf16_scalar_k(
    const __nv_bfloat16* __restrict__ gate,
    const __nv_bfloat16* __restrict__ up,
    __nv_bfloat16* __restrict__ out,
    int64_t n_elems
) {
    int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
    for (; idx < n_elems; idx += stride) {
        float g = __bfloat162float(gate[idx]);
        float u = __bfloat162float(up[idx]);
        out[idx] = __float2bfloat16(swiglu_silu_f32(g) * u);
    }
}

__device__ __forceinline__ void swiglu_bwd_elem(
    float dy, float g, float u, float& dg, float& du
) {
    float sig = 1.0f / (1.0f + expf(-g));
    float silu_g = g * sig;
    du = dy * silu_g;
    dg = dy * u * (sig * (1.0f + g * (1.0f - sig)));
}

__global__ void fused_swiglu_bwd_bf16_vec_k(
    const __nv_bfloat16* __restrict__ dy,
    const __nv_bfloat16* __restrict__ gate,
    const __nv_bfloat16* __restrict__ up,
    __nv_bfloat16* __restrict__ dgate,
    __nv_bfloat16* __restrict__ dup,
    int64_t n_elems
) {
    const int64_t n_vec = n_elems >> 3;
    const uint4* d_v = reinterpret_cast<const uint4*>(dy);
    const uint4* g_v = reinterpret_cast<const uint4*>(gate);
    const uint4* u_v = reinterpret_cast<const uint4*>(up);
    uint4* dg_v = reinterpret_cast<uint4*>(dgate);
    uint4* du_v = reinterpret_cast<uint4*>(dup);

    int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
    for (; idx < n_vec; idx += stride) {
        uint4 dv = d_v[idx];
        uint4 gv = g_v[idx];
        uint4 uv = u_v[idx];

        float2 d0 = unpack_bf16x2(dv.x), g0 = unpack_bf16x2(gv.x), u0 = unpack_bf16x2(uv.x);
        float2 d1 = unpack_bf16x2(dv.y), g1 = unpack_bf16x2(gv.y), u1 = unpack_bf16x2(uv.y);
        float2 d2 = unpack_bf16x2(dv.z), g2 = unpack_bf16x2(gv.z), u2 = unpack_bf16x2(uv.z);
        float2 d3 = unpack_bf16x2(dv.w), g3 = unpack_bf16x2(gv.w), u3 = unpack_bf16x2(uv.w);

        float dg0x, du0x, dg0y, du0y, dg1x, du1x, dg1y, du1y;
        float dg2x, du2x, dg2y, du2y, dg3x, du3x, dg3y, du3y;
        swiglu_bwd_elem(d0.x, g0.x, u0.x, dg0x, du0x);
        swiglu_bwd_elem(d0.y, g0.y, u0.y, dg0y, du0y);
        swiglu_bwd_elem(d1.x, g1.x, u1.x, dg1x, du1x);
        swiglu_bwd_elem(d1.y, g1.y, u1.y, dg1y, du1y);
        swiglu_bwd_elem(d2.x, g2.x, u2.x, dg2x, du2x);
        swiglu_bwd_elem(d2.y, g2.y, u2.y, dg2y, du2y);
        swiglu_bwd_elem(d3.x, g3.x, u3.x, dg3x, du3x);
        swiglu_bwd_elem(d3.y, g3.y, u3.y, dg3y, du3y);

        uint4 og, ou;
        og.x = pack_bf16x2(dg0x, dg0y);
        og.y = pack_bf16x2(dg1x, dg1y);
        og.z = pack_bf16x2(dg2x, dg2y);
        og.w = pack_bf16x2(dg3x, dg3y);
        ou.x = pack_bf16x2(du0x, du0y);
        ou.y = pack_bf16x2(du1x, du1y);
        ou.z = pack_bf16x2(du2x, du2y);
        ou.w = pack_bf16x2(du3x, du3y);
        dg_v[idx] = og;
        du_v[idx] = ou;
    }

    const int64_t tail_start = n_vec << 3;
    if (blockIdx.x == 0 && (tail_start + threadIdx.x) < n_elems) {
        int64_t t = tail_start + threadIdx.x;
        float dg, du;
        swiglu_bwd_elem(
            __bfloat162float(dy[t]),
            __bfloat162float(gate[t]),
            __bfloat162float(up[t]),
            dg, du
        );
        dgate[t] = __float2bfloat16(dg);
        dup[t] = __float2bfloat16(du);
    }
}

__global__ void fused_swiglu_bwd_bf16_scalar_k(
    const __nv_bfloat16* __restrict__ dy,
    const __nv_bfloat16* __restrict__ gate,
    const __nv_bfloat16* __restrict__ up,
    __nv_bfloat16* __restrict__ dgate,
    __nv_bfloat16* __restrict__ dup,
    int64_t n_elems
) {
    int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
    for (; idx < n_elems; idx += stride) {
        float dg, du;
        swiglu_bwd_elem(
            __bfloat162float(dy[idx]),
            __bfloat162float(gate[idx]),
            __bfloat162float(up[idx]),
            dg, du
        );
        dgate[idx] = __float2bfloat16(dg);
        dup[idx] = __float2bfloat16(du);
    }
}

EXPORT_API int launch_swiglu_fwd_bf16(
    const void* gate_ptr,
    const void* up_ptr,
    void* out_ptr,
    int64_t n_elems,
    void* stream_ptr
) {
    if (n_elems <= 0) return 0;
    cudaStream_t st = reinterpret_cast<cudaStream_t>(stream_ptr);
    const bool aligned = ((reinterpret_cast<uintptr_t>(gate_ptr) & 15u) == 0u)
        && ((reinterpret_cast<uintptr_t>(up_ptr) & 15u) == 0u)
        && ((reinterpret_cast<uintptr_t>(out_ptr) & 15u) == 0u);
    int threads = 256;
    if (aligned && n_elems >= 8) {
        int64_t n_vec = n_elems >> 3;
        int64_t blocks = (n_vec + threads - 1) / threads;
        if (blocks > 65535) blocks = 65535;
        if (blocks < 1) blocks = 1;
        fused_swiglu_fwd_bf16_vec_k<<<static_cast<unsigned int>(blocks), threads, 0, st>>>(
            reinterpret_cast<const __nv_bfloat16*>(gate_ptr),
            reinterpret_cast<const __nv_bfloat16*>(up_ptr),
            reinterpret_cast<__nv_bfloat16*>(out_ptr),
            n_elems
        );
    } else {
        int64_t blocks = (n_elems + threads - 1) / threads;
        if (blocks > 65535) blocks = 65535;
        fused_swiglu_fwd_bf16_scalar_k<<<static_cast<unsigned int>(blocks), threads, 0, st>>>(
            reinterpret_cast<const __nv_bfloat16*>(gate_ptr),
            reinterpret_cast<const __nv_bfloat16*>(up_ptr),
            reinterpret_cast<__nv_bfloat16*>(out_ptr),
            n_elems
        );
    }
    return static_cast<int>(cudaGetLastError());
}

EXPORT_API int launch_swiglu_bwd_bf16(
    const void* dy_ptr,
    const void* gate_ptr,
    const void* up_ptr,
    void* dgate_ptr,
    void* dup_ptr,
    int64_t n_elems,
    void* stream_ptr
) {
    if (n_elems <= 0) return 0;
    cudaStream_t st = reinterpret_cast<cudaStream_t>(stream_ptr);
    const bool aligned = ((reinterpret_cast<uintptr_t>(dy_ptr) & 15u) == 0u)
        && ((reinterpret_cast<uintptr_t>(gate_ptr) & 15u) == 0u)
        && ((reinterpret_cast<uintptr_t>(up_ptr) & 15u) == 0u)
        && ((reinterpret_cast<uintptr_t>(dgate_ptr) & 15u) == 0u)
        && ((reinterpret_cast<uintptr_t>(dup_ptr) & 15u) == 0u);
    int threads = 256;
    if (aligned && n_elems >= 8) {
        int64_t n_vec = n_elems >> 3;
        int64_t blocks = (n_vec + threads - 1) / threads;
        if (blocks > 65535) blocks = 65535;
        if (blocks < 1) blocks = 1;
        fused_swiglu_bwd_bf16_vec_k<<<static_cast<unsigned int>(blocks), threads, 0, st>>>(
            reinterpret_cast<const __nv_bfloat16*>(dy_ptr),
            reinterpret_cast<const __nv_bfloat16*>(gate_ptr),
            reinterpret_cast<const __nv_bfloat16*>(up_ptr),
            reinterpret_cast<__nv_bfloat16*>(dgate_ptr),
            reinterpret_cast<__nv_bfloat16*>(dup_ptr),
            n_elems
        );
    } else {
        int64_t blocks = (n_elems + threads - 1) / threads;
        if (blocks > 65535) blocks = 65535;
        fused_swiglu_bwd_bf16_scalar_k<<<static_cast<unsigned int>(blocks), threads, 0, st>>>(
            reinterpret_cast<const __nv_bfloat16*>(dy_ptr),
            reinterpret_cast<const __nv_bfloat16*>(gate_ptr),
            reinterpret_cast<const __nv_bfloat16*>(up_ptr),
            reinterpret_cast<__nv_bfloat16*>(dgate_ptr),
            reinterpret_cast<__nv_bfloat16*>(dup_ptr),
            n_elems
        );
    }
    return static_cast<int>(cudaGetLastError());
}

// ---------------------------------------------------------------------------
// 9. 1-Pass Fused RMSNorm + Per-Token INT8 Activation Quant (+ optional RSTD)
//    Eliminates intermediate [M, K] BF16 HBM round-trip (7 B/el -> 3 B/el).
// ---------------------------------------------------------------------------
__device__ __forceinline__ float uint4_bf16_sum_sq(uint4 v) {
    float2 f0 = unpack_bf16x2(v.x);
    float2 f1 = unpack_bf16x2(v.y);
    float2 f2 = unpack_bf16x2(v.z);
    float2 f3 = unpack_bf16x2(v.w);
    return f0.x * f0.x + f0.y * f0.y + f1.x * f1.x + f1.y * f1.y
         + f2.x * f2.x + f2.y * f2.y + f3.x * f3.x + f3.y * f3.y;
}

__device__ __forceinline__ float uint4_rmsnorm_apply(
    uint4 xv, uint4 wv, float rstd, float* xn
) {
    float2 x0 = unpack_bf16x2(xv.x), w0 = unpack_bf16x2(wv.x);
    float2 x1 = unpack_bf16x2(xv.y), w1 = unpack_bf16x2(wv.y);
    float2 x2 = unpack_bf16x2(xv.z), w2 = unpack_bf16x2(wv.z);
    float2 x3 = unpack_bf16x2(xv.w), w3 = unpack_bf16x2(wv.w);
    xn[0] = x0.x * rstd * w0.x;
    xn[1] = x0.y * rstd * w0.y;
    xn[2] = x1.x * rstd * w1.x;
    xn[3] = x1.y * rstd * w1.y;
    xn[4] = x2.x * rstd * w2.x;
    xn[5] = x2.y * rstd * w2.y;
    xn[6] = x3.x * rstd * w3.x;
    xn[7] = x3.y * rstd * w3.y;
    float m0 = fmaxf(fmaxf(fabsf(xn[0]), fabsf(xn[1])), fmaxf(fabsf(xn[2]), fabsf(xn[3])));
    float m1 = fmaxf(fmaxf(fabsf(xn[4]), fabsf(xn[5])), fmaxf(fabsf(xn[6]), fabsf(xn[7])));
    return fmaxf(m0, m1);
}

__device__ __forceinline__ uint2 quant_f32x8_to_uint2_i8(const float* xn, float inv_sx) {
    uint2 out;
    out.x = quant4_f32_to_u32(xn[0], xn[1], xn[2], xn[3], inv_sx);
    out.y = quant4_f32_to_u32(xn[4], xn[5], xn[6], xn[7], inv_sx);
    return out;
}

// Half-warp (16 threads) per row, 8 rows per 128-thread block, K_vec <= 16 (K <= 128)
__global__ void fused_rmsnorm_quant_int8_bf16_hw_k(
    const uint4* __restrict__ x_v,
    const uint4* __restrict__ w_v,
    uint2* __restrict__ y_v,
    float* __restrict__ scales,
    float* __restrict__ rstd_out,
    int M,
    int K_vec,
    float norm_eps,
    float quant_eps
) {
    const int hw_id = threadIdx.x >> 4;
    const int lane = threadIdx.x & 15;
    const int row = blockIdx.x * 8 + hw_id;
    if (row >= M) return;

    const uint4* x_row = x_v + static_cast<int64_t>(row) * K_vec;
    uint2* y_row = y_v + static_cast<int64_t>(row) * K_vec;

    uint4 xv = make_uint4(0u, 0u, 0u, 0u);
    float local_sq = 0.0f;
    if (lane < K_vec) {
        xv = x_row[lane];
        local_sq = uint4_bf16_sum_sq(xv);
    }
    float total_sq = half_warp_sum_all(local_sq);
    float rstd = rsqrtf(total_sq / static_cast<float>(K_vec << 3) + norm_eps);
    if (lane == 0 && rstd_out != nullptr) {
        rstd_out[row] = rstd;
    }

    float xn[8];
    float local_max = 0.0f;
    if (lane < K_vec) {
        local_max = uint4_rmsnorm_apply(xv, w_v[lane], rstd, xn);
    }
    float amax = half_warp_max_all(local_max);
    float sx = fmaxf(amax, quant_eps);
    if (lane == 0) {
        scales[row] = sx;
    }
    if (lane < K_vec) {
        y_row[lane] = quant_f32x8_to_uint2_i8(xn, 127.0f / sx);
    }
}

// Warp (32 threads) per row, 4 rows per 128-thread block, K_vec <= 32 * MAX_VECS
template <int MAX_VECS>
__global__ void fused_rmsnorm_quant_int8_bf16_warp_k(
    const uint4* __restrict__ x_v,
    const uint4* __restrict__ w_v,
    uint2* __restrict__ y_v,
    float* __restrict__ scales,
    float* __restrict__ rstd_out,
    int M,
    int K_vec,
    float norm_eps,
    float quant_eps
) {
    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * 4 + warp_id;
    if (row >= M) return;

    const uint4* x_row = x_v + static_cast<int64_t>(row) * K_vec;
    uint2* y_row = y_v + static_cast<int64_t>(row) * K_vec;

    uint4 xv[MAX_VECS];
    float local_sq = 0.0f;
    #pragma unroll
    for (int i = 0; i < MAX_VECS; ++i) {
        int j = lane + i * 32;
        if (j < K_vec) {
            xv[i] = x_row[j];
            local_sq += uint4_bf16_sum_sq(xv[i]);
        }
    }
    float total_sq = warp_sum_all(local_sq);
    float rstd = rsqrtf(total_sq / static_cast<float>(K_vec << 3) + norm_eps);
    if (lane == 0 && rstd_out != nullptr) {
        rstd_out[row] = rstd;
    }

    float xn[MAX_VECS][8];
    float local_max = 0.0f;
    #pragma unroll
    for (int i = 0; i < MAX_VECS; ++i) {
        int j = lane + i * 32;
        if (j < K_vec) {
            local_max = fmaxf(local_max, uint4_rmsnorm_apply(xv[i], w_v[j], rstd, xn[i]));
        }
    }
    float amax = warp_max_all(local_max);
    float sx = fmaxf(amax, quant_eps);
    if (lane == 0) {
        scales[row] = sx;
    }
    float inv_sx = 127.0f / sx;
    #pragma unroll
    for (int i = 0; i < MAX_VECS; ++i) {
        int j = lane + i * 32;
        if (j < K_vec) {
            y_row[j] = quant_f32x8_to_uint2_i8(xn[i], inv_sx);
        }
    }
}

// Block per row, 1-pass register-cached vectorized (K <= 8192)
template <int THREADS, int MAX_VECS>
__global__ void fused_rmsnorm_quant_int8_bf16_blk_cached_k(
    const uint4* __restrict__ x_v,
    const uint4* __restrict__ w_v,
    uint2* __restrict__ y_v,
    float* __restrict__ scales,
    float* __restrict__ rstd_out,
    int K_vec,
    float norm_eps,
    float quant_eps
) {
    __shared__ float sm[32];
    const int row = blockIdx.x;
    const int tid = threadIdx.x;
    const uint4* x_row = x_v + static_cast<int64_t>(row) * K_vec;
    uint2* y_row = y_v + static_cast<int64_t>(row) * K_vec;

    uint4 xv[MAX_VECS];
    float local_sq = 0.0f;
    #pragma unroll
    for (int i = 0; i < MAX_VECS; ++i) {
        int j = tid + i * THREADS;
        if (j < K_vec) {
            xv[i] = x_row[j];
            local_sq += uint4_bf16_sum_sq(xv[i]);
        }
    }
    float total_sq = block_sum(local_sq, sm);
    float rstd = rsqrtf(total_sq / static_cast<float>(K_vec << 3) + norm_eps);
    if (tid == 0 && rstd_out != nullptr) {
        rstd_out[row] = rstd;
    }

    float xn[MAX_VECS][8];
    float local_max = 0.0f;
    #pragma unroll
    for (int i = 0; i < MAX_VECS; ++i) {
        int j = tid + i * THREADS;
        if (j < K_vec) {
            local_max = fmaxf(local_max, uint4_rmsnorm_apply(xv[i], w_v[j], rstd, xn[i]));
        }
    }
    float amax = block_max(local_max, sm);
    float sx = fmaxf(amax, quant_eps);
    if (tid == 0) {
        scales[row] = sx;
    }
    float inv_sx = 127.0f / sx;
    #pragma unroll
    for (int i = 0; i < MAX_VECS; ++i) {
        int j = tid + i * THREADS;
        if (j < K_vec) {
            y_row[j] = quant_f32x8_to_uint2_i8(xn[i], inv_sx);
        }
    }
}

// Scalar fallback for unaligned or K % 8 != 0 or K > 8192
__global__ void fused_rmsnorm_quant_int8_bf16_scalar_k(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ w,
    int8_t* __restrict__ y_i8,
    float* __restrict__ scales,
    float* __restrict__ rstd_out,
    int K,
    float norm_eps,
    float quant_eps
) {
    __shared__ float sm[32];
    const int row = blockIdx.x;
    const __nv_bfloat16* x_row = x + static_cast<int64_t>(row) * K;
    int8_t* y_row = y_i8 + static_cast<int64_t>(row) * K;

    float local_sq = 0.0f;
    for (int j = threadIdx.x; j < K; j += blockDim.x) {
        float v = __bfloat162float(x_row[j]);
        local_sq += v * v;
    }
    float total_sq = block_sum(local_sq, sm);
    float rstd = rsqrtf(total_sq / static_cast<float>(K) + norm_eps);
    if (threadIdx.x == 0 && rstd_out != nullptr) {
        rstd_out[row] = rstd;
    }

    float local_max = 0.0f;
    for (int j = threadIdx.x; j < K; j += blockDim.x) {
        float xn = __bfloat162float(x_row[j]) * rstd * __bfloat162float(w[j]);
        local_max = fmaxf(local_max, fabsf(xn));
    }
    float amax = block_max(local_max, sm);
    float sx = fmaxf(amax, quant_eps);
    if (threadIdx.x == 0) {
        scales[row] = sx;
    }
    float inv_sx = 127.0f / sx;
    for (int j = threadIdx.x; j < K; j += blockDim.x) {
        float xn = __bfloat162float(x_row[j]) * rstd * __bfloat162float(w[j]);
        float q = fminf(fmaxf(rintf(xn * inv_sx), -128.0f), 127.0f);
        y_row[j] = static_cast<int8_t>(q);
    }
}

EXPORT_API int launch_rmsnorm_quant_int8_rstd_bf16(
    const void* x_ptr,
    const void* w_ptr,
    void* y_ptr,
    void* scales_ptr,
    void* rstd_ptr,
    int M,
    int K,
    float norm_eps,
    float quant_eps,
    void* stream_ptr
) {
    if (M <= 0 || K <= 0) return 0;
    cudaStream_t st = reinterpret_cast<cudaStream_t>(stream_ptr);
    const bool aligned = ((K & 7) == 0)
        && ((reinterpret_cast<uintptr_t>(x_ptr) & 15u) == 0u)
        && ((reinterpret_cast<uintptr_t>(w_ptr) & 15u) == 0u)
        && ((reinterpret_cast<uintptr_t>(y_ptr) & 7u) == 0u);

    if (aligned) {
        const int K_vec = K >> 3;
        const uint4* xv = reinterpret_cast<const uint4*>(x_ptr);
        const uint4* wv = reinterpret_cast<const uint4*>(w_ptr);
        uint2* yv = reinterpret_cast<uint2*>(y_ptr);
        float* sc = reinterpret_cast<float*>(scales_ptr);
        float* rs = reinterpret_cast<float*>(rstd_ptr);

        if (K_vec <= 16) {
            unsigned int blocks = static_cast<unsigned int>((M + 7) >> 3);
            fused_rmsnorm_quant_int8_bf16_hw_k<<<blocks, 128, 0, st>>>(
                xv, wv, yv, sc, rs, M, K_vec, norm_eps, quant_eps
            );
            return static_cast<int>(cudaGetLastError());
        } else if (K_vec <= 32) {
            unsigned int blocks = static_cast<unsigned int>((M + 3) >> 2);
            fused_rmsnorm_quant_int8_bf16_warp_k<1><<<blocks, 128, 0, st>>>(
                xv, wv, yv, sc, rs, M, K_vec, norm_eps, quant_eps
            );
            return static_cast<int>(cudaGetLastError());
        } else if (K_vec <= 64) {
            unsigned int blocks = static_cast<unsigned int>((M + 3) >> 2);
            fused_rmsnorm_quant_int8_bf16_warp_k<2><<<blocks, 128, 0, st>>>(
                xv, wv, yv, sc, rs, M, K_vec, norm_eps, quant_eps
            );
            return static_cast<int>(cudaGetLastError());
        } else if (K_vec <= 96) {
            unsigned int blocks = static_cast<unsigned int>((M + 3) >> 2);
            fused_rmsnorm_quant_int8_bf16_warp_k<3><<<blocks, 128, 0, st>>>(
                xv, wv, yv, sc, rs, M, K_vec, norm_eps, quant_eps
            );
            return static_cast<int>(cudaGetLastError());
        } else if (K_vec <= 128) {
            fused_rmsnorm_quant_int8_bf16_blk_cached_k<128, 1><<<static_cast<unsigned int>(M), 128, 0, st>>>(
                xv, wv, yv, sc, rs, K_vec, norm_eps, quant_eps
            );
            return static_cast<int>(cudaGetLastError());
        } else if (K_vec <= 256) {
            fused_rmsnorm_quant_int8_bf16_blk_cached_k<256, 1><<<static_cast<unsigned int>(M), 256, 0, st>>>(
                xv, wv, yv, sc, rs, K_vec, norm_eps, quant_eps
            );
            return static_cast<int>(cudaGetLastError());
        } else if (K_vec <= 512) {
            fused_rmsnorm_quant_int8_bf16_blk_cached_k<256, 2><<<static_cast<unsigned int>(M), 256, 0, st>>>(
                xv, wv, yv, sc, rs, K_vec, norm_eps, quant_eps
            );
            return static_cast<int>(cudaGetLastError());
        } else if (K_vec <= 1024) {
            fused_rmsnorm_quant_int8_bf16_blk_cached_k<512, 2><<<static_cast<unsigned int>(M), 512, 0, st>>>(
                xv, wv, yv, sc, rs, K_vec, norm_eps, quant_eps
            );
            return static_cast<int>(cudaGetLastError());
        }
    }

    int threads = (K <= 256) ? 128 : ((K <= 1024) ? 256 : 512);
    fused_rmsnorm_quant_int8_bf16_scalar_k<<<static_cast<unsigned int>(M), threads, 0, st>>>(
        reinterpret_cast<const __nv_bfloat16*>(x_ptr),
        reinterpret_cast<const __nv_bfloat16*>(w_ptr),
        reinterpret_cast<int8_t*>(y_ptr),
        reinterpret_cast<float*>(scales_ptr),
        reinterpret_cast<float*>(rstd_ptr),
        K, norm_eps, quant_eps
    );
    return static_cast<int>(cudaGetLastError());
}

// ---------------------------------------------------------------------------
// 10. 1-Pass Persistent-CTA Vectorized Scaled RMSNorm Backward (BF16)
//     Fuses upstream scalar `* (*sw_ptr)` directly into RMSNorm backward:
//     g = dx_raw * sw; dx = rstd * (g * w - (rstd^2 / K) * sum(g * w * x) * x);
//     dw = sum_row(g * x * rstd).
// ---------------------------------------------------------------------------
template <int THREADS, int MAX_VECS>
__global__ void fused_rmsnorm_bwd_scaled_bf16_k(
    const uint4* __restrict__ dx_raw_v,
    const float* __restrict__ sw_ptr,
    const uint4* __restrict__ x_v,
    const uint4* __restrict__ w_v,
    const float* __restrict__ rstd,
    uint4* __restrict__ dx_out_v,
    float* __restrict__ partial_dw,
    int M,
    int K_vec,
    int need_dx,
    int need_dw
) {
    __shared__ float sm[32];
    const int tid = threadIdx.x;
    const float sw = (sw_ptr != nullptr) ? (*sw_ptr) : 1.0f;
    const float inv_K = 1.0f / static_cast<float>(K_vec << 3);

    float wf[MAX_VECS][8];
    float dw_acc[MAX_VECS][8];
    #pragma unroll
    for (int i = 0; i < MAX_VECS; ++i) {
        int j = tid + i * THREADS;
        if (j < K_vec) {
            uint4 wv = w_v[j];
            float2 f0 = unpack_bf16x2(wv.x);
            float2 f1 = unpack_bf16x2(wv.y);
            float2 f2 = unpack_bf16x2(wv.z);
            float2 f3 = unpack_bf16x2(wv.w);
            wf[i][0] = f0.x; wf[i][1] = f0.y;
            wf[i][2] = f1.x; wf[i][3] = f1.y;
            wf[i][4] = f2.x; wf[i][5] = f2.y;
            wf[i][6] = f3.x; wf[i][7] = f3.y;
        }
        #pragma unroll
        for (int c = 0; c < 8; ++c) dw_acc[i][c] = 0.0f;
    }

    for (int row = blockIdx.x; row < M; row += gridDim.x) {
        const float r = rstd[row];
        const uint4* g_row = dx_raw_v + static_cast<int64_t>(row) * K_vec;
        const uint4* x_row = x_v + static_cast<int64_t>(row) * K_vec;

        uint4 gv[MAX_VECS];
        uint4 xv[MAX_VECS];
        float local_dot = 0.0f;
        #pragma unroll
        for (int i = 0; i < MAX_VECS; ++i) {
            int j = tid + i * THREADS;
            if (j < K_vec) {
                gv[i] = g_row[j];
                xv[i] = x_row[j];
                if (need_dx) {
                    float2 g0 = unpack_bf16x2(gv[i].x), x0 = unpack_bf16x2(xv[i].x);
                    float2 g1 = unpack_bf16x2(gv[i].y), x1 = unpack_bf16x2(xv[i].y);
                    float2 g2 = unpack_bf16x2(gv[i].z), x2 = unpack_bf16x2(xv[i].z);
                    float2 g3 = unpack_bf16x2(gv[i].w), x3 = unpack_bf16x2(xv[i].w);
                    local_dot += g0.x * wf[i][0] * x0.x + g0.y * wf[i][1] * x0.y
                               + g1.x * wf[i][2] * x1.x + g1.y * wf[i][3] * x1.y
                               + g2.x * wf[i][4] * x2.x + g2.y * wf[i][5] * x2.y
                               + g3.x * wf[i][6] * x3.x + g3.y * wf[i][7] * x3.y;
                }
            }
        }

        float scale_x = 0.0f;
        if (need_dx) {
            float dot;
            if (THREADS == 32) {
                dot = warp_sum_all(local_dot);
            } else {
                dot = block_sum(local_dot, sm);
            }
            scale_x = r * r * inv_K * dot;
        }
        const float r_sw = r * sw;
        uint4* dx_row = need_dx ? (dx_out_v + static_cast<int64_t>(row) * K_vec) : nullptr;

        #pragma unroll
        for (int i = 0; i < MAX_VECS; ++i) {
            int j = tid + i * THREADS;
            if (j < K_vec) {
                float2 g0 = unpack_bf16x2(gv[i].x), x0 = unpack_bf16x2(xv[i].x);
                float2 g1 = unpack_bf16x2(gv[i].y), x1 = unpack_bf16x2(xv[i].y);
                float2 g2 = unpack_bf16x2(gv[i].z), x2 = unpack_bf16x2(xv[i].z);
                float2 g3 = unpack_bf16x2(gv[i].w), x3 = unpack_bf16x2(xv[i].w);

                if (need_dw) {
                    dw_acc[i][0] += g0.x * x0.x * r;
                    dw_acc[i][1] += g0.y * x0.y * r;
                    dw_acc[i][2] += g1.x * x1.x * r;
                    dw_acc[i][3] += g1.y * x1.y * r;
                    dw_acc[i][4] += g2.x * x2.x * r;
                    dw_acc[i][5] += g2.y * x2.y * r;
                    dw_acc[i][6] += g3.x * x3.x * r;
                    dw_acc[i][7] += g3.y * x3.y * r;
                }
                if (need_dx) {
                    uint4 dxv;
                    dxv.x = pack_bf16x2(
                        r_sw * (g0.x * wf[i][0] - scale_x * x0.x),
                        r_sw * (g0.y * wf[i][1] - scale_x * x0.y)
                    );
                    dxv.y = pack_bf16x2(
                        r_sw * (g1.x * wf[i][2] - scale_x * x1.x),
                        r_sw * (g1.y * wf[i][3] - scale_x * x1.y)
                    );
                    dxv.z = pack_bf16x2(
                        r_sw * (g2.x * wf[i][4] - scale_x * x2.x),
                        r_sw * (g2.y * wf[i][5] - scale_x * x2.y)
                    );
                    dxv.w = pack_bf16x2(
                        r_sw * (g3.x * wf[i][6] - scale_x * x3.x),
                        r_sw * (g3.y * wf[i][7] - scale_x * x3.y)
                    );
                    dx_row[j] = dxv;
                }
            }
        }
    }

    if (need_dw) {
        const int K = K_vec << 3;
        float* p_row = partial_dw + static_cast<int64_t>(blockIdx.x) * K;
        #pragma unroll
        for (int i = 0; i < MAX_VECS; ++i) {
            int j = tid + i * THREADS;
            if (j < K_vec) {
                int base = j << 3;
                float4 p0 = make_float4(
                    dw_acc[i][0] * sw, dw_acc[i][1] * sw, dw_acc[i][2] * sw, dw_acc[i][3] * sw
                );
                float4 p1 = make_float4(
                    dw_acc[i][4] * sw, dw_acc[i][5] * sw, dw_acc[i][6] * sw, dw_acc[i][7] * sw
                );
                reinterpret_cast<float4*>(p_row + base)[0] = p0;
                reinterpret_cast<float4*>(p_row + base)[1] = p1;
            }
        }
    }
}

__global__ void reduce_partial_dw_k(
    const float* __restrict__ partial_dw,
    void* __restrict__ dw_out,
    int num_groups,
    int K,
    int dw_is_fp32
) {
    int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= K) return;
    float acc = 0.0f;
    for (int g = 0; g < num_groups; ++g) {
        acc += partial_dw[static_cast<int64_t>(g) * K + j];
    }
    if (dw_is_fp32) {
        reinterpret_cast<float*>(dw_out)[j] = acc;
    } else {
        reinterpret_cast<__nv_bfloat16*>(dw_out)[j] = __float2bfloat16(acc);
    }
}

EXPORT_API int launch_rmsnorm_bwd_scaled_bf16(
    const void* dx_raw_ptr,
    const void* sw_ptr,
    const void* x_ptr,
    const void* w_ptr,
    const void* rstd_ptr,
    void* dx_out_ptr,
    void* partial_dw_ptr,
    void* dw_out_ptr,
    int M,
    int K,
    int num_groups,
    int need_dx,
    int need_dw,
    int dw_is_fp32,
    void* stream_ptr
) {
    if (M <= 0 || K <= 0 || (!need_dx && !need_dw)) return 0;
    if ((K & 7) != 0 || K > 8192) return -1;
    const bool aligned = ((reinterpret_cast<uintptr_t>(dx_raw_ptr) & 15u) == 0u)
        && ((reinterpret_cast<uintptr_t>(x_ptr) & 15u) == 0u)
        && ((reinterpret_cast<uintptr_t>(w_ptr) & 15u) == 0u)
        && (!need_dx || ((reinterpret_cast<uintptr_t>(dx_out_ptr) & 15u) == 0u))
        && (!need_dw || ((reinterpret_cast<uintptr_t>(partial_dw_ptr) & 15u) == 0u));
    if (!aligned) return -1;

    cudaStream_t st = reinterpret_cast<cudaStream_t>(stream_ptr);
    const int K_vec = K >> 3;
    const uint4* gv = reinterpret_cast<const uint4*>(dx_raw_ptr);
    const float* sw = reinterpret_cast<const float*>(sw_ptr);
    const uint4* xv = reinterpret_cast<const uint4*>(x_ptr);
    const uint4* wv = reinterpret_cast<const uint4*>(w_ptr);
    const float* rs = reinterpret_cast<const float*>(rstd_ptr);
    uint4* dxv = reinterpret_cast<uint4*>(dx_out_ptr);
    float* pdw = reinterpret_cast<float*>(partial_dw_ptr);

    int groups = (num_groups > M) ? M : num_groups;
    if (groups < 1) groups = 1;
    unsigned int grid = static_cast<unsigned int>(groups);

    if (K_vec <= 32) {
        fused_rmsnorm_bwd_scaled_bf16_k<32, 1><<<grid, 32, 0, st>>>(
            gv, sw, xv, wv, rs, dxv, pdw, M, K_vec, need_dx, need_dw
        );
    } else if (K_vec <= 64) {
        fused_rmsnorm_bwd_scaled_bf16_k<64, 1><<<grid, 64, 0, st>>>(
            gv, sw, xv, wv, rs, dxv, pdw, M, K_vec, need_dx, need_dw
        );
    } else if (K_vec <= 128) {
        fused_rmsnorm_bwd_scaled_bf16_k<128, 1><<<grid, 128, 0, st>>>(
            gv, sw, xv, wv, rs, dxv, pdw, M, K_vec, need_dx, need_dw
        );
    } else if (K_vec <= 256) {
        fused_rmsnorm_bwd_scaled_bf16_k<256, 1><<<grid, 256, 0, st>>>(
            gv, sw, xv, wv, rs, dxv, pdw, M, K_vec, need_dx, need_dw
        );
    } else if (K_vec <= 512) {
        fused_rmsnorm_bwd_scaled_bf16_k<512, 1><<<grid, 512, 0, st>>>(
            gv, sw, xv, wv, rs, dxv, pdw, M, K_vec, need_dx, need_dw
        );
    } else {
        fused_rmsnorm_bwd_scaled_bf16_k<1024, 1><<<grid, 1024, 0, st>>>(
            gv, sw, xv, wv, rs, dxv, pdw, M, K_vec, need_dx, need_dw
        );
    }
    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) return static_cast<int>(err);

    if (need_dw) {
        int r_threads = 256;
        unsigned int r_blocks = static_cast<unsigned int>((K + r_threads - 1) / r_threads);
        reduce_partial_dw_k<<<r_blocks, r_threads, 0, st>>>(
            pdw, dw_out_ptr, groups, K, dw_is_fp32
        );
        err = cudaGetLastError();
    }
    return static_cast<int>(err);
}

// ---------------------------------------------------------------------------
// 11. 1-Pass Fused SwiGLU + RMSNorm + INT8 Activation Quant + RSTD (BF16)
//     Reads (gate, up) ONCE, never materializes intermediate [M, K] BF16 SwiGLU output!
// ---------------------------------------------------------------------------
__device__ __forceinline__ float uint4_swiglu_sq(uint4 gv, uint4 uv, float* h_out) {
    float2 g0 = unpack_bf16x2(gv.x), u0 = unpack_bf16x2(uv.x);
    float2 g1 = unpack_bf16x2(gv.y), u1 = unpack_bf16x2(uv.y);
    float2 g2 = unpack_bf16x2(gv.z), u2 = unpack_bf16x2(uv.z);
    float2 g3 = unpack_bf16x2(gv.w), u3 = unpack_bf16x2(uv.w);
    h_out[0] = swiglu_silu_fast_f32(g0.x) * u0.x;
    h_out[1] = swiglu_silu_fast_f32(g0.y) * u0.y;
    h_out[2] = swiglu_silu_fast_f32(g1.x) * u1.x;
    h_out[3] = swiglu_silu_fast_f32(g1.y) * u1.y;
    h_out[4] = swiglu_silu_fast_f32(g2.x) * u2.x;
    h_out[5] = swiglu_silu_fast_f32(g2.y) * u2.y;
    h_out[6] = swiglu_silu_fast_f32(g3.x) * u3.x;
    h_out[7] = swiglu_silu_fast_f32(g3.y) * u3.y;
    return h_out[0] * h_out[0] + h_out[1] * h_out[1] + h_out[2] * h_out[2] + h_out[3] * h_out[3]
         + h_out[4] * h_out[4] + h_out[5] * h_out[5] + h_out[6] * h_out[6] + h_out[7] * h_out[7];
}

__device__ __forceinline__ float apply_rstd_w_inplace(float* h, uint4 wv, float rstd) {
    float2 w0 = unpack_bf16x2(wv.x);
    float2 w1 = unpack_bf16x2(wv.y);
    float2 w2 = unpack_bf16x2(wv.z);
    float2 w3 = unpack_bf16x2(wv.w);
    h[0] *= rstd * w0.x;
    h[1] *= rstd * w0.y;
    h[2] *= rstd * w1.x;
    h[3] *= rstd * w1.y;
    h[4] *= rstd * w2.x;
    h[5] *= rstd * w2.y;
    h[6] *= rstd * w3.x;
    h[7] *= rstd * w3.y;
    float m0 = fmaxf(fmaxf(fabsf(h[0]), fabsf(h[1])), fmaxf(fabsf(h[2]), fabsf(h[3])));
    float m1 = fmaxf(fmaxf(fabsf(h[4]), fabsf(h[5])), fmaxf(fabsf(h[6]), fabsf(h[7])));
    return fmaxf(m0, m1);
}

template <int THREADS, int MAX_VECS>
__global__ void fused_swiglu_rmsnorm_quant_int8_rstd_bf16_k(
    const uint4* __restrict__ gate_v,
    const uint4* __restrict__ up_v,
    const uint4* __restrict__ w_v,
    uint2* __restrict__ y_v,
    float* __restrict__ scales,
    float* __restrict__ rstd_out,
    int K_vec,
    float norm_eps,
    float quant_eps
) {
    __shared__ float sm[32];
    const int row = blockIdx.x;
    const int tid = threadIdx.x;
    const uint4* g_row = gate_v + static_cast<int64_t>(row) * K_vec;
    const uint4* u_row = up_v + static_cast<int64_t>(row) * K_vec;
    uint2* y_row = y_v + static_cast<int64_t>(row) * K_vec;

    float h[MAX_VECS][8];
    float local_sq = 0.0f;
    #pragma unroll
    for (int i = 0; i < MAX_VECS; ++i) {
        int j = tid + i * THREADS;
        if (j < K_vec) {
            local_sq += uint4_swiglu_sq(g_row[j], u_row[j], h[i]);
        }
    }
    float total_sq = (THREADS == 32) ? warp_sum_all(local_sq) : block_sum(local_sq, sm);
    float rstd = rsqrtf(total_sq / static_cast<float>(K_vec << 3) + norm_eps);
    if (tid == 0) {
        rstd_out[row] = rstd;
    }

    float local_max = 0.0f;
    #pragma unroll
    for (int i = 0; i < MAX_VECS; ++i) {
        int j = tid + i * THREADS;
        if (j < K_vec) {
            local_max = fmaxf(local_max, apply_rstd_w_inplace(h[i], w_v[j], rstd));
        }
    }
    float amax = (THREADS == 32) ? warp_max_all(local_max) : block_max(local_max, sm);
    float sx = fmaxf(amax, quant_eps);
    if (tid == 0) {
        scales[row] = sx;
    }
    float inv_sx = 127.0f / sx;
    #pragma unroll
    for (int i = 0; i < MAX_VECS; ++i) {
        int j = tid + i * THREADS;
        if (j < K_vec) {
            y_row[j] = quant_f32x8_to_uint2_i8(h[i], inv_sx);
        }
    }
}

EXPORT_API int launch_swiglu_rmsnorm_quant_int8_rstd_bf16(
    const void* gate_ptr,
    const void* up_ptr,
    const void* w_ptr,
    void* y_ptr,
    void* scales_ptr,
    void* rstd_ptr,
    int M,
    int K,
    float norm_eps,
    float quant_eps,
    void* stream_ptr
) {
    if (M <= 0 || K <= 0) return 0;
    if ((K & 7) != 0 || K > 8192) return -1;
    const bool aligned = ((reinterpret_cast<uintptr_t>(gate_ptr) & 15u) == 0u)
        && ((reinterpret_cast<uintptr_t>(up_ptr) & 15u) == 0u)
        && ((reinterpret_cast<uintptr_t>(w_ptr) & 15u) == 0u)
        && ((reinterpret_cast<uintptr_t>(y_ptr) & 7u) == 0u);
    if (!aligned) return -1;

    cudaStream_t st = reinterpret_cast<cudaStream_t>(stream_ptr);
    const int K_vec = K >> 3;
    const uint4* gv = reinterpret_cast<const uint4*>(gate_ptr);
    const uint4* uv = reinterpret_cast<const uint4*>(up_ptr);
    const uint4* wv = reinterpret_cast<const uint4*>(w_ptr);
    uint2* yv = reinterpret_cast<uint2*>(y_ptr);
    float* sc = reinterpret_cast<float*>(scales_ptr);
    float* rs = reinterpret_cast<float*>(rstd_ptr);
    unsigned int grid = static_cast<unsigned int>(M);

    if (K_vec <= 32) {
        fused_swiglu_rmsnorm_quant_int8_rstd_bf16_k<32, 1><<<grid, 32, 0, st>>>(
            gv, uv, wv, yv, sc, rs, K_vec, norm_eps, quant_eps
        );
    } else if (K_vec <= 64) {
        fused_swiglu_rmsnorm_quant_int8_rstd_bf16_k<64, 1><<<grid, 64, 0, st>>>(
            gv, uv, wv, yv, sc, rs, K_vec, norm_eps, quant_eps
        );
    } else if (K_vec <= 128) {
        fused_swiglu_rmsnorm_quant_int8_rstd_bf16_k<128, 1><<<grid, 128, 0, st>>>(
            gv, uv, wv, yv, sc, rs, K_vec, norm_eps, quant_eps
        );
    } else if (K_vec <= 256) {
        fused_swiglu_rmsnorm_quant_int8_rstd_bf16_k<256, 1><<<grid, 256, 0, st>>>(
            gv, uv, wv, yv, sc, rs, K_vec, norm_eps, quant_eps
        );
    } else if (K_vec <= 512) {
        fused_swiglu_rmsnorm_quant_int8_rstd_bf16_k<256, 2><<<grid, 256, 0, st>>>(
            gv, uv, wv, yv, sc, rs, K_vec, norm_eps, quant_eps
        );
    } else {
        fused_swiglu_rmsnorm_quant_int8_rstd_bf16_k<512, 2><<<grid, 512, 0, st>>>(
            gv, uv, wv, yv, sc, rs, K_vec, norm_eps, quant_eps
        );
    }
    return static_cast<int>(cudaGetLastError());
}

// ---------------------------------------------------------------------------
// 12. 1-Pass Persistent-CTA Vectorized Fused Scaled-RMSNorm + SwiGLU Backward (BF16)
//     Fuses `* sw` + RMSNorm backward + SwiGLU backward in ONE pass over (dx_raw, gate, up).
//     Eliminates intermediate `h` read AND `dh` write+read (1,309 MB -> 818 MB per [12288, 6656] call!).
// ---------------------------------------------------------------------------
__device__ __forceinline__ void swiglu_rmsnorm_bwd_elem(
    float g_raw, float w, float gate, float up,
    float r, float r_sw, float scale_h,
    float& dg_out, float& du_out, float& dw_acc, int need_dw
) {
    float sig = __frcp_rn(1.0f + __expf(-gate));
    float silu_g = gate * sig;
    float h = silu_g * up;
    if (need_dw) {
        dw_acc += g_raw * h * r;
    }
    float dh = r_sw * (g_raw * w - scale_h * h);
    du_out = dh * silu_g;
    dg_out = dh * up * (sig * (1.0f + gate * (1.0f - sig)));
}

template <int THREADS, int MAX_VECS>
__global__ void __launch_bounds__(THREADS, 1) fused_swiglu_rmsnorm_bwd_scaled_bf16_k(
    const uint4* __restrict__ dx_raw_v,
    const float* __restrict__ sw_ptr,
    const uint4* __restrict__ gate_v,
    const uint4* __restrict__ up_v,
    const uint4* __restrict__ w_v,
    const float* __restrict__ rstd,
    uint4* __restrict__ dgate_out_v,
    uint4* __restrict__ dup_out_v,
    float* __restrict__ partial_dw,
    int M,
    int K_vec,
    int need_dg,
    int need_du,
    int need_dw
) {
    __shared__ float sm[32];
    const int tid = threadIdx.x;
    const float sw = (sw_ptr != nullptr) ? (*sw_ptr) : 1.0f;
    const float inv_K = 1.0f / static_cast<float>(K_vec << 3);
    const int need_dh = need_dg || need_du;

    uint4 w_reg[MAX_VECS];
    float dw_acc[MAX_VECS][8];
    #pragma unroll
    for (int i = 0; i < MAX_VECS; ++i) {
        int j = tid + i * THREADS;
        if (j < K_vec) {
            w_reg[i] = w_v[j];
        }
        #pragma unroll
        for (int c = 0; c < 8; ++c) dw_acc[i][c] = 0.0f;
    }

    for (int row = blockIdx.x; row < M; row += gridDim.x) {
        const float r = rstd[row];
        const int64_t row_off = static_cast<int64_t>(row) * K_vec;
        const uint4* gr_row = dx_raw_v + row_off;
        const uint4* gate_row = gate_v + row_off;
        const uint4* up_row = up_v + row_off;

        uint4 grv[MAX_VECS];
        uint4 gtv[MAX_VECS];
        uint4 upv[MAX_VECS];
        float local_dot = 0.0f;
        #pragma unroll
        for (int i = 0; i < MAX_VECS; ++i) {
            int j = tid + i * THREADS;
            if (j < K_vec) {
                grv[i] = gr_row[j];
                gtv[i] = gate_row[j];
                upv[i] = up_row[j];
                if (need_dh) {
                    {
                        float2 d = unpack_bf16x2(grv[i].x), w = unpack_bf16x2(w_reg[i].x);
                        float2 g = unpack_bf16x2(gtv[i].x), u = unpack_bf16x2(upv[i].x);
                        local_dot += d.x * w.x * (swiglu_silu_fast_f32(g.x) * u.x)
                                   + d.y * w.y * (swiglu_silu_fast_f32(g.y) * u.y);
                    }
                    {
                        float2 d = unpack_bf16x2(grv[i].y), w = unpack_bf16x2(w_reg[i].y);
                        float2 g = unpack_bf16x2(gtv[i].y), u = unpack_bf16x2(upv[i].y);
                        local_dot += d.x * w.x * (swiglu_silu_fast_f32(g.x) * u.x)
                                   + d.y * w.y * (swiglu_silu_fast_f32(g.y) * u.y);
                    }
                    {
                        float2 d = unpack_bf16x2(grv[i].z), w = unpack_bf16x2(w_reg[i].z);
                        float2 g = unpack_bf16x2(gtv[i].z), u = unpack_bf16x2(upv[i].z);
                        local_dot += d.x * w.x * (swiglu_silu_fast_f32(g.x) * u.x)
                                   + d.y * w.y * (swiglu_silu_fast_f32(g.y) * u.y);
                    }
                    {
                        float2 d = unpack_bf16x2(grv[i].w), w = unpack_bf16x2(w_reg[i].w);
                        float2 g = unpack_bf16x2(gtv[i].w), u = unpack_bf16x2(upv[i].w);
                        local_dot += d.x * w.x * (swiglu_silu_fast_f32(g.x) * u.x)
                                   + d.y * w.y * (swiglu_silu_fast_f32(g.y) * u.y);
                    }
                }
            }
        }

        float scale_h = 0.0f;
        if (need_dh) {
            float dot = (THREADS == 32) ? warp_sum_all(local_dot) : block_sum(local_dot, sm);
            scale_h = r * r * inv_K * dot;
        }
        const float r_sw = r * sw;
        uint4* dg_row = need_dg ? (dgate_out_v + row_off) : nullptr;
        uint4* du_row = need_du ? (dup_out_v + row_off) : nullptr;

        #pragma unroll
        for (int i = 0; i < MAX_VECS; ++i) {
            int j = tid + i * THREADS;
            if (j < K_vec) {
                uint4 og, ou;
                {
                    float2 d = unpack_bf16x2(grv[i].x), w = unpack_bf16x2(w_reg[i].x);
                    float2 g = unpack_bf16x2(gtv[i].x), u = unpack_bf16x2(upv[i].x);
                    float dgx, dux, dgy, duy;
                    swiglu_rmsnorm_bwd_elem(d.x, w.x, g.x, u.x, r, r_sw, scale_h, dgx, dux, dw_acc[i][0], need_dw);
                    swiglu_rmsnorm_bwd_elem(d.y, w.y, g.y, u.y, r, r_sw, scale_h, dgy, duy, dw_acc[i][1], need_dw);
                    og.x = pack_bf16x2(dgx, dgy);
                    ou.x = pack_bf16x2(dux, duy);
                }
                {
                    float2 d = unpack_bf16x2(grv[i].y), w = unpack_bf16x2(w_reg[i].y);
                    float2 g = unpack_bf16x2(gtv[i].y), u = unpack_bf16x2(upv[i].y);
                    float dgx, dux, dgy, duy;
                    swiglu_rmsnorm_bwd_elem(d.x, w.x, g.x, u.x, r, r_sw, scale_h, dgx, dux, dw_acc[i][2], need_dw);
                    swiglu_rmsnorm_bwd_elem(d.y, w.y, g.y, u.y, r, r_sw, scale_h, dgy, duy, dw_acc[i][3], need_dw);
                    og.y = pack_bf16x2(dgx, dgy);
                    ou.y = pack_bf16x2(dux, duy);
                }
                {
                    float2 d = unpack_bf16x2(grv[i].z), w = unpack_bf16x2(w_reg[i].z);
                    float2 g = unpack_bf16x2(gtv[i].z), u = unpack_bf16x2(upv[i].z);
                    float dgx, dux, dgy, duy;
                    swiglu_rmsnorm_bwd_elem(d.x, w.x, g.x, u.x, r, r_sw, scale_h, dgx, dux, dw_acc[i][4], need_dw);
                    swiglu_rmsnorm_bwd_elem(d.y, w.y, g.y, u.y, r, r_sw, scale_h, dgy, duy, dw_acc[i][5], need_dw);
                    og.z = pack_bf16x2(dgx, dgy);
                    ou.z = pack_bf16x2(dux, duy);
                }
                {
                    float2 d = unpack_bf16x2(grv[i].w), w = unpack_bf16x2(w_reg[i].w);
                    float2 g = unpack_bf16x2(gtv[i].w), u = unpack_bf16x2(upv[i].w);
                    float dgx, dux, dgy, duy;
                    swiglu_rmsnorm_bwd_elem(d.x, w.x, g.x, u.x, r, r_sw, scale_h, dgx, dux, dw_acc[i][6], need_dw);
                    swiglu_rmsnorm_bwd_elem(d.y, w.y, g.y, u.y, r, r_sw, scale_h, dgy, duy, dw_acc[i][7], need_dw);
                    og.w = pack_bf16x2(dgx, dgy);
                    ou.w = pack_bf16x2(dux, duy);
                }
                if (need_dg) dg_row[j] = og;
                if (need_du) du_row[j] = ou;
            }
        }
    }

    if (need_dw) {
        const int K = K_vec << 3;
        float* p_row = partial_dw + static_cast<int64_t>(blockIdx.x) * K;
        #pragma unroll
        for (int i = 0; i < MAX_VECS; ++i) {
            int j = tid + i * THREADS;
            if (j < K_vec) {
                int base = j << 3;
                float4 p0 = make_float4(
                    dw_acc[i][0] * sw, dw_acc[i][1] * sw, dw_acc[i][2] * sw, dw_acc[i][3] * sw
                );
                float4 p1 = make_float4(
                    dw_acc[i][4] * sw, dw_acc[i][5] * sw, dw_acc[i][6] * sw, dw_acc[i][7] * sw
                );
                reinterpret_cast<float4*>(p_row + base)[0] = p0;
                reinterpret_cast<float4*>(p_row + base)[1] = p1;
            }
        }
    }
}

EXPORT_API int launch_swiglu_rmsnorm_bwd_scaled_bf16(
    const void* dx_raw_ptr,
    const void* sw_ptr,
    const void* gate_ptr,
    const void* up_ptr,
    const void* w_ptr,
    const void* rstd_ptr,
    void* dgate_out_ptr,
    void* dup_out_ptr,
    void* partial_dw_ptr,
    void* dw_out_ptr,
    int M,
    int K,
    int num_groups,
    int need_dg,
    int need_du,
    int need_dw,
    int dw_is_fp32,
    void* stream_ptr
) {
    if (M <= 0 || K <= 0 || (!need_dg && !need_du && !need_dw)) return 0;
    if ((K & 7) != 0 || K > 8192) return -1;
    const bool aligned = ((reinterpret_cast<uintptr_t>(dx_raw_ptr) & 15u) == 0u)
        && ((reinterpret_cast<uintptr_t>(gate_ptr) & 15u) == 0u)
        && ((reinterpret_cast<uintptr_t>(up_ptr) & 15u) == 0u)
        && ((reinterpret_cast<uintptr_t>(w_ptr) & 15u) == 0u)
        && (!need_dg || ((reinterpret_cast<uintptr_t>(dgate_out_ptr) & 15u) == 0u))
        && (!need_du || ((reinterpret_cast<uintptr_t>(dup_out_ptr) & 15u) == 0u))
        && (!need_dw || ((reinterpret_cast<uintptr_t>(partial_dw_ptr) & 15u) == 0u));
    if (!aligned) return -1;

    cudaStream_t st = reinterpret_cast<cudaStream_t>(stream_ptr);
    const int K_vec = K >> 3;
    const uint4* grv = reinterpret_cast<const uint4*>(dx_raw_ptr);
    const float* sw = reinterpret_cast<const float*>(sw_ptr);
    const uint4* gtv = reinterpret_cast<const uint4*>(gate_ptr);
    const uint4* upv = reinterpret_cast<const uint4*>(up_ptr);
    const uint4* wv = reinterpret_cast<const uint4*>(w_ptr);
    const float* rs = reinterpret_cast<const float*>(rstd_ptr);
    uint4* dgv = reinterpret_cast<uint4*>(dgate_out_ptr);
    uint4* duv = reinterpret_cast<uint4*>(dup_out_ptr);
    float* pdw = reinterpret_cast<float*>(partial_dw_ptr);

    int groups = (num_groups > M) ? M : num_groups;
    if (groups < 1) groups = 1;
    unsigned int grid = static_cast<unsigned int>(groups);

    if (K_vec <= 32) {
        fused_swiglu_rmsnorm_bwd_scaled_bf16_k<32, 1><<<grid, 32, 0, st>>>(
            grv, sw, gtv, upv, wv, rs, dgv, duv, pdw, M, K_vec, need_dg, need_du, need_dw
        );
    } else if (K_vec <= 64) {
        fused_swiglu_rmsnorm_bwd_scaled_bf16_k<64, 1><<<grid, 64, 0, st>>>(
            grv, sw, gtv, upv, wv, rs, dgv, duv, pdw, M, K_vec, need_dg, need_du, need_dw
        );
    } else if (K_vec <= 128) {
        fused_swiglu_rmsnorm_bwd_scaled_bf16_k<128, 1><<<grid, 128, 0, st>>>(
            grv, sw, gtv, upv, wv, rs, dgv, duv, pdw, M, K_vec, need_dg, need_du, need_dw
        );
    } else if (K_vec <= 256) {
        fused_swiglu_rmsnorm_bwd_scaled_bf16_k<256, 1><<<grid, 256, 0, st>>>(
            grv, sw, gtv, upv, wv, rs, dgv, duv, pdw, M, K_vec, need_dg, need_du, need_dw
        );
    } else if (K_vec <= 512) {
        fused_swiglu_rmsnorm_bwd_scaled_bf16_k<512, 1><<<grid, 512, 0, st>>>(
            grv, sw, gtv, upv, wv, rs, dgv, duv, pdw, M, K_vec, need_dg, need_du, need_dw
        );
    } else {
        fused_swiglu_rmsnorm_bwd_scaled_bf16_k<1024, 1><<<grid, 1024, 0, st>>>(
            grv, sw, gtv, upv, wv, rs, dgv, duv, pdw, M, K_vec, need_dg, need_du, need_dw
        );
    }
    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) return static_cast<int>(err);

    if (need_dw) {
        int r_threads = 256;
        unsigned int r_blocks = static_cast<unsigned int>((K + r_threads - 1) / r_threads);
        reduce_partial_dw_k<<<r_blocks, r_threads, 0, st>>>(
            pdw, dw_out_ptr, groups, K, dw_is_fp32
        );
        err = cudaGetLastError();
    }
    return static_cast<int>(err);
}

// ---------------------------------------------------------------------------
// 7. 1-Pass Ternary/Binary Quantization -> Scaled BF16 (+ optional INT8 & FP8 E4M3) in-place
//    Eliminates redundant w_i8 -> bf16 -> fp8 copies & * sw multiplies in Fwd & Bwd!
// ---------------------------------------------------------------------------
__global__ void fused_quant_ternary_scaled_bf16_k(
    const __nv_bfloat16* __restrict__ w,
    int8_t* __restrict__ out_i8,
    __nv_bfloat16* __restrict__ out_w_scaled,
    uint8_t* __restrict__ out_fp8,
    const float* __restrict__ scale_ptr,
    int64_t n_elems,
    int is_binary
) {
    const float s = *scale_ptr;
    const float inv_s = is_binary ? 1.0f : (1.0f / s);
    const __nv_bfloat16 pos_s = __float2bfloat16(s);
    const __nv_bfloat16 neg_s = __float2bfloat16(-s);
    const __nv_bfloat16 zero_s = __float2bfloat16(0.0f);
    // Exact IEEE FP8 E4M3FN encodings: +1.0 = 0x38, 0.0 = 0x00, -1.0 = 0xB8
    const uint8_t fp8_pos = 0x38u;
    const uint8_t fp8_neg = 0xB8u;
    const uint8_t fp8_zero = 0x00u;

    int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
    for (; idx < n_elems; idx += stride) {
        float v = __bfloat162float(w[idx]);
        if (is_binary) {
            bool pos = (v >= 0.0f);
            if (out_i8 != nullptr) {
                out_i8[idx] = pos ? static_cast<int8_t>(1) : static_cast<int8_t>(-1);
            }
            if (out_fp8 != nullptr) {
                out_fp8[idx] = pos ? fp8_pos : fp8_neg;
            }
            out_w_scaled[idx] = pos ? pos_s : neg_s;
        } else {
            float q = fminf(fmaxf(rintf(v * inv_s), -1.0f), 1.0f);
            int qi = static_cast<int>(q);
            if (out_i8 != nullptr) {
                out_i8[idx] = static_cast<int8_t>(qi);
            }
            if (out_fp8 != nullptr) {
                out_fp8[idx] = (qi > 0) ? fp8_pos : ((qi < 0) ? fp8_neg : fp8_zero);
            }
            out_w_scaled[idx] = (qi > 0) ? pos_s : ((qi < 0) ? neg_s : zero_s);
        }
    }
}

// ---------------------------------------------------------------------------
// 8. 1-Pass Per-Token Activation Quant (BF16 -> INT8 + FP32 scale + Dequant BF16)
//    Fuses quant_act + int8->bf16 cast + in-place scale mul into ONE kernel!
// ---------------------------------------------------------------------------
__global__ void fused_quant_act_int8_dequant_bf16_k(
    const __nv_bfloat16* __restrict__ x,
    int8_t* __restrict__ y_i8,
    float* __restrict__ scales,
    __nv_bfloat16* __restrict__ x_q_bf16,
    int K,
    float eps
) {
    __shared__ float sm[32];
    const int row = blockIdx.x;
    const __nv_bfloat16* x_row = x + static_cast<int64_t>(row) * K;
    int8_t* y_row = y_i8 + static_cast<int64_t>(row) * K;
    __nv_bfloat16* xq_row = x_q_bf16 + static_cast<int64_t>(row) * K;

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
    float deq_sx = sx * (1.0f / 127.0f);
    for (int j = threadIdx.x; j < K; j += blockDim.x) {
        float q = rintf(__bfloat162float(x_row[j]) * inv_sx);
        q = fminf(fmaxf(q, -128.0f), 127.0f);
        y_row[j] = static_cast<int8_t>(q);
        xq_row[j] = __float2bfloat16(q * deq_sx);
    }
}

// ---------------------------------------------------------------------------
// 9. 1-Pass Per-Token INT8 Activation Dequantization (INT8 + FP32 scale -> BF16)
//    Eliminates int8->bf16 copy + mul_ in FastTernaryLinearFn.backward!
// ---------------------------------------------------------------------------
__global__ void fused_dequant_act_int8_bf16_k(
    const int8_t* __restrict__ x_i8,
    const float* __restrict__ scales,
    __nv_bfloat16* __restrict__ out_bf16,
    int K
) {
    const int row = blockIdx.x;
    const float s = scales[row] * (1.0f / 127.0f);
    const int8_t* x_row = x_i8 + static_cast<int64_t>(row) * K;
    __nv_bfloat16* o_row = out_bf16 + static_cast<int64_t>(row) * K;

    if ((K & 3) == 0) {
        const int K4 = K >> 2;
        const char4* x4 = reinterpret_cast<const char4*>(x_row);
        __nv_bfloat162* o2 = reinterpret_cast<__nv_bfloat162*>(o_row);
        for (int j = threadIdx.x; j < K4; j += blockDim.x) {
            char4 q = x4[j];
            o2[j * 2]     = __floats2bfloat162_rn(static_cast<float>(q.x) * s, static_cast<float>(q.y) * s);
            o2[j * 2 + 1] = __floats2bfloat162_rn(static_cast<float>(q.z) * s, static_cast<float>(q.w) * s);
        }
    } else {
        for (int j = threadIdx.x; j < K; j += blockDim.x) {
            o_row[j] = __float2bfloat16(static_cast<float>(x_row[j]) * s);
        }
    }
}

// ---------------------------------------------------------------------------
// 10. 1-Pass INT32 GEMM Epilogue: (y_i32 * sx * sw / 127.0 + opt_bias) -> BF16
//     Eliminates i32->fp32 copy, 3 muls, fp32->bf16 copy in INT8 forward path!
// ---------------------------------------------------------------------------
__global__ void fused_int32_dequant_bf16_k(
    const int32_t* __restrict__ y_i32,
    const float* __restrict__ sx,
    const float* __restrict__ sw_ptr,
    const __nv_bfloat16* __restrict__ bias,
    __nv_bfloat16* __restrict__ out_bf16,
    int N
) {
    const int row = blockIdx.x;
    const float scale = sx[row] * ((*sw_ptr) * (1.0f / 127.0f));
    const int32_t* y_row = y_i32 + static_cast<int64_t>(row) * N;
    __nv_bfloat16* o_row = out_bf16 + static_cast<int64_t>(row) * N;

    if (bias == nullptr) {
        if ((N & 3) == 0) {
            const int N4 = N >> 2;
            const int4* y4 = reinterpret_cast<const int4*>(y_row);
            __nv_bfloat162* o2 = reinterpret_cast<__nv_bfloat162*>(o_row);
            for (int j = threadIdx.x; j < N4; j += blockDim.x) {
                int4 v = y4[j];
                o2[j * 2]     = __floats2bfloat162_rn(static_cast<float>(v.x) * scale, static_cast<float>(v.y) * scale);
                o2[j * 2 + 1] = __floats2bfloat162_rn(static_cast<float>(v.z) * scale, static_cast<float>(v.w) * scale);
            }
        } else {
            for (int j = threadIdx.x; j < N; j += blockDim.x) {
                o_row[j] = __float2bfloat16(static_cast<float>(y_row[j]) * scale);
            }
        }
    } else {
        for (int j = threadIdx.x; j < N; j += blockDim.x) {
            float v = static_cast<float>(y_row[j]) * scale + __bfloat162float(bias[j]);
            o_row[j] = __float2bfloat16(v);
        }
    }
}

// ---------------------------------------------------------------------------
// 11. 1-Pass Fused RoPE Single Tensor (Forward & Exact Backward, Strided 4D BF16)
// ---------------------------------------------------------------------------
__global__ void fused_rope_single_bf16_k(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ cos_t,
    const __nv_bfloat16* __restrict__ sin_t,
    __nv_bfloat16* __restrict__ out,
    int B,
    int H,
    int T,
    int D,
    int64_t sx0,
    int64_t sx1,
    int64_t sx2,
    int is_backward
) {
    const int half_d = D >> 1;
    const int64_t row = static_cast<int64_t>(blockIdx.x);
    const int t = static_cast<int>(row % T);
    const int64_t bh = row / T;
    const int h = static_cast<int>(bh % H);
    const int b = static_cast<int>(bh / H);

    const __nv_bfloat16* x_ptr = x + b * sx0 + h * sx1 + t * sx2;
    const __nv_bfloat16* c_ptr = cos_t + static_cast<int64_t>(t) * D;
    const __nv_bfloat16* s_ptr = sin_t + static_cast<int64_t>(t) * D;
    __nv_bfloat16* o_ptr = out + row * D;

    for (int j = threadIdx.x; j < half_d; j += blockDim.x) {
        float x1 = __bfloat162float(x_ptr[j]);
        float x2 = __bfloat162float(x_ptr[j + half_d]);
        float c1 = __bfloat162float(c_ptr[j]);
        float c2 = __bfloat162float(c_ptr[j + half_d]);
        float s1 = __bfloat162float(s_ptr[j]);
        float s2 = __bfloat162float(s_ptr[j + half_d]);
        float y1, y2;
        if (!is_backward) {
            y1 = x1 * c1 - x2 * s1;
            y2 = x2 * c2 + x1 * s2;
        } else {
            y1 = x1 * c1 + x2 * s2;
            y2 = x2 * c2 - x1 * s1;
        }
        o_ptr[j] = __float2bfloat16(y1);
        o_ptr[j + half_d] = __float2bfloat16(y2);
    }
}

// ---------------------------------------------------------------------------
// 12. 1-Pass MLA Q RoPE + Transpose (B, T, H, d_nope+d_rope) <-> (B, H, T, d_nope+d_rope)
// ---------------------------------------------------------------------------
__global__ void fused_mla_q_rope_transpose_fwd_bf16_k(
    const __nv_bfloat16* __restrict__ q_raw,
    const __nv_bfloat16* __restrict__ cos_t,
    const __nv_bfloat16* __restrict__ sin_t,
    __nv_bfloat16* __restrict__ q_out,
    int B,
    int H,
    int T,
    int d_nope,
    int d_rope
) {
    const int D = d_nope + d_rope;
    const int half_r = d_rope >> 1;
    const int64_t row = static_cast<int64_t>(blockIdx.x); // index into (B, H, T)
    const int t = static_cast<int>(row % T);
    const int64_t bh = row / T;
    const int h = static_cast<int>(bh % H);
    const int b = static_cast<int>(bh / H);

    const __nv_bfloat16* src = q_raw + ((static_cast<int64_t>(b) * T + t) * H + h) * D;
    __nv_bfloat16* dst = q_out + row * D;
    const __nv_bfloat16* c_ptr = cos_t + static_cast<int64_t>(t) * d_rope;
    const __nv_bfloat16* s_ptr = sin_t + static_cast<int64_t>(t) * d_rope;

    for (int j = threadIdx.x; j < d_nope; j += blockDim.x) {
        dst[j] = src[j];
    }
    for (int j = threadIdx.x; j < half_r; j += blockDim.x) {
        float x1 = __bfloat162float(src[d_nope + j]);
        float x2 = __bfloat162float(src[d_nope + half_r + j]);
        float c1 = __bfloat162float(c_ptr[j]);
        float c2 = __bfloat162float(c_ptr[half_r + j]);
        float s1 = __bfloat162float(s_ptr[j]);
        float s2 = __bfloat162float(s_ptr[half_r + j]);
        dst[d_nope + j] = __float2bfloat16(x1 * c1 - x2 * s1);
        dst[d_nope + half_r + j] = __float2bfloat16(x2 * c2 + x1 * s2);
    }
}

__global__ void fused_mla_q_rope_transpose_bwd_bf16_k(
    const __nv_bfloat16* __restrict__ dq,
    const __nv_bfloat16* __restrict__ cos_t,
    const __nv_bfloat16* __restrict__ sin_t,
    __nv_bfloat16* __restrict__ dq_raw,
    int B,
    int H,
    int T,
    int d_nope,
    int d_rope,
    int64_t s0,
    int64_t s1,
    int64_t s2
) {
    const int D = d_nope + d_rope;
    const int half_r = d_rope >> 1;
    const int64_t row = static_cast<int64_t>(blockIdx.x); // index into (B, T, H)
    const int h = static_cast<int>(row % H);
    const int64_t bt = row / H;
    const int t = static_cast<int>(bt % T);
    const int b = static_cast<int>(bt / T);

    const __nv_bfloat16* src = dq + b * s0 + h * s1 + t * s2;
    __nv_bfloat16* dst = dq_raw + row * D;
    const __nv_bfloat16* c_ptr = cos_t + static_cast<int64_t>(t) * d_rope;
    const __nv_bfloat16* s_ptr = sin_t + static_cast<int64_t>(t) * d_rope;

    for (int j = threadIdx.x; j < d_nope; j += blockDim.x) {
        dst[j] = src[j];
    }
    for (int j = threadIdx.x; j < half_r; j += blockDim.x) {
        float y1 = __bfloat162float(src[d_nope + j]);
        float y2 = __bfloat162float(src[d_nope + half_r + j]);
        float c1 = __bfloat162float(c_ptr[j]);
        float c2 = __bfloat162float(c_ptr[half_r + j]);
        float s1 = __bfloat162float(s_ptr[j]);
        float s2 = __bfloat162float(s_ptr[half_r + j]);
        dst[d_nope + j] = __float2bfloat16(y1 * c1 + y2 * s2);
        dst[d_nope + half_r + j] = __float2bfloat16(y2 * c2 - y1 * s1);
    }
}

// ---------------------------------------------------------------------------
// 13. 1-Pass MLA KV Assemble Forward & Backward
//     Fwd: kv_raw (B, L, H, d_nope+d_v) + k_rope (B, 1, L, d_rope)
//          -> k (B, H, L, d_nope+d_rope) + v (B, H, L, d_v)
//     Bwd: dk (B, H, L, d_nope+d_rope) + dv (B, H, L, d_v) [arbitrary s0,s1,s2, s3==1]
//          -> dkv_raw (B, L, H, d_nope+d_v) contiguous!
// ---------------------------------------------------------------------------
__global__ void fused_mla_kv_assemble_fwd_bf16_k(
    const __nv_bfloat16* __restrict__ kv_raw,
    const __nv_bfloat16* __restrict__ k_rope,
    __nv_bfloat16* __restrict__ k_out,
    __nv_bfloat16* __restrict__ v_out,
    int B,
    int H,
    int L,
    int d_nope,
    int d_rope,
    int d_v,
    int64_t kr_s0,
    int64_t kr_s2
) {
    const int d_kv = d_nope + d_v;
    const int d_qk = d_nope + d_rope;
    const int64_t row = static_cast<int64_t>(blockIdx.x); // index into (B, H, L)
    const int l = static_cast<int>(row % L);
    const int64_t bh = row / L;
    const int h = static_cast<int>(bh % H);
    const int b = static_cast<int>(bh / H);

    const __nv_bfloat16* src_kv = kv_raw + ((static_cast<int64_t>(b) * L + l) * H + h) * d_kv;
    const __nv_bfloat16* src_kr = k_rope + b * kr_s0 + l * kr_s2;
    __nv_bfloat16* dst_k = k_out + row * d_qk;
    __nv_bfloat16* dst_v = v_out + row * d_v;

    for (int j = threadIdx.x; j < d_qk; j += blockDim.x) {
        dst_k[j] = (j < d_nope) ? src_kv[j] : src_kr[j - d_nope];
    }
    for (int j = threadIdx.x; j < d_v; j += blockDim.x) {
        dst_v[j] = src_kv[d_nope + j];
    }
}

__global__ void fused_mla_kv_assemble_bwd_bf16_k(
    const __nv_bfloat16* __restrict__ dk,
    const __nv_bfloat16* __restrict__ dv,
    __nv_bfloat16* __restrict__ dkv_raw,
    int B,
    int H,
    int L,
    int d_nope,
    int d_v,
    int64_t dk_s0,
    int64_t dk_s1,
    int64_t dk_s2,
    int64_t dv_s0,
    int64_t dv_s1,
    int64_t dv_s2
) {
    const int d_kv = d_nope + d_v;
    const int64_t row = static_cast<int64_t>(blockIdx.x); // index into (B, L, H)
    const int h = static_cast<int>(row % H);
    const int64_t bl = row / H;
    const int l = static_cast<int>(bl % L);
    const int b = static_cast<int>(bl / L);

    const __nv_bfloat16* src_dk = dk + b * dk_s0 + h * dk_s1 + l * dk_s2;
    const __nv_bfloat16* src_dv = dv + b * dv_s0 + h * dv_s1 + l * dv_s2;
    __nv_bfloat16* dst = dkv_raw + row * d_kv;

    for (int j = threadIdx.x; j < d_kv; j += blockDim.x) {
        dst[j] = (j < d_nope) ? src_dk[j] : src_dv[j - d_nope];
    }
}

// ---------------------------------------------------------------------------
// Exported C Launch Wrappers for Kernels 7..13
// ---------------------------------------------------------------------------
EXPORT_API int launch_quant_ternary_scaled_bf16(
    const void* w_ptr,
    void* out_i8_ptr,
    void* out_w_scaled_ptr,
    void* out_fp8_ptr,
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
    fused_quant_ternary_scaled_bf16_k<<<static_cast<unsigned int>(blocks), threads, 0, st>>>(
        reinterpret_cast<const __nv_bfloat16*>(w_ptr),
        reinterpret_cast<int8_t*>(out_i8_ptr),
        reinterpret_cast<__nv_bfloat16*>(out_w_scaled_ptr),
        reinterpret_cast<uint8_t*>(out_fp8_ptr),
        reinterpret_cast<const float*>(scale_ptr),
        n_elems, is_binary
    );
    return static_cast<int>(cudaGetLastError());
}

EXPORT_API int launch_quant_act_int8_dequant_bf16(
    const void* x_ptr,
    void* y_i8_ptr,
    void* scales_ptr,
    void* x_q_ptr,
    int M,
    int K,
    float eps,
    void* stream_ptr
) {
    if (M <= 0 || K <= 0) return 0;
    int threads = (K <= 256) ? 128 : ((K <= 1024) ? 256 : 512);
    cudaStream_t st = reinterpret_cast<cudaStream_t>(stream_ptr);
    fused_quant_act_int8_dequant_bf16_k<<<static_cast<unsigned int>(M), threads, 0, st>>>(
        reinterpret_cast<const __nv_bfloat16*>(x_ptr),
        reinterpret_cast<int8_t*>(y_i8_ptr),
        reinterpret_cast<float*>(scales_ptr),
        reinterpret_cast<__nv_bfloat16*>(x_q_ptr),
        K, eps
    );
    return static_cast<int>(cudaGetLastError());
}

EXPORT_API int launch_dequant_act_int8_bf16(
    const void* x_i8_ptr,
    const void* scales_ptr,
    void* out_bf16_ptr,
    int M,
    int K,
    void* stream_ptr
) {
    if (M <= 0 || K <= 0) return 0;
    int work = ((K & 3) == 0) ? (K >> 2) : K;
    int threads = (work <= 128) ? 128 : ((work <= 256) ? 256 : 512);
    cudaStream_t st = reinterpret_cast<cudaStream_t>(stream_ptr);
    fused_dequant_act_int8_bf16_k<<<static_cast<unsigned int>(M), threads, 0, st>>>(
        reinterpret_cast<const int8_t*>(x_i8_ptr),
        reinterpret_cast<const float*>(scales_ptr),
        reinterpret_cast<__nv_bfloat16*>(out_bf16_ptr),
        K
    );
    return static_cast<int>(cudaGetLastError());
}

EXPORT_API int launch_int32_dequant_bf16(
    const void* y_i32_ptr,
    const void* sx_ptr,
    const void* sw_ptr,
    const void* bias_ptr,
    void* out_bf16_ptr,
    int M,
    int N,
    void* stream_ptr
) {
    if (M <= 0 || N <= 0) return 0;
    int work = (bias_ptr == nullptr && (N & 3) == 0) ? (N >> 2) : N;
    int threads = (work <= 128) ? 128 : ((work <= 256) ? 256 : 512);
    cudaStream_t st = reinterpret_cast<cudaStream_t>(stream_ptr);
    fused_int32_dequant_bf16_k<<<static_cast<unsigned int>(M), threads, 0, st>>>(
        reinterpret_cast<const int32_t*>(y_i32_ptr),
        reinterpret_cast<const float*>(sx_ptr),
        reinterpret_cast<const float*>(sw_ptr),
        reinterpret_cast<const __nv_bfloat16*>(bias_ptr),
        reinterpret_cast<__nv_bfloat16*>(out_bf16_ptr),
        N
    );
    return static_cast<int>(cudaGetLastError());
}

EXPORT_API int launch_rope_single_bf16(
    const void* x_ptr,
    const void* cos_ptr,
    const void* sin_ptr,
    void* out_ptr,
    int B,
    int H,
    int T,
    int D,
    int64_t sx0,
    int64_t sx1,
    int64_t sx2,
    int is_backward,
    void* stream_ptr
) {
    int64_t rows = static_cast<int64_t>(B) * H * T;
    if (rows <= 0 || D <= 0) return 0;
    int half_d = D >> 1;
    int threads = (half_d <= 32) ? 32 : ((half_d <= 64) ? 64 : ((half_d <= 128) ? 128 : 256));
    cudaStream_t st = reinterpret_cast<cudaStream_t>(stream_ptr);
    fused_rope_single_bf16_k<<<static_cast<unsigned int>(rows), threads, 0, st>>>(
        reinterpret_cast<const __nv_bfloat16*>(x_ptr),
        reinterpret_cast<const __nv_bfloat16*>(cos_ptr),
        reinterpret_cast<const __nv_bfloat16*>(sin_ptr),
        reinterpret_cast<__nv_bfloat16*>(out_ptr),
        B, H, T, D, sx0, sx1, sx2, is_backward
    );
    return static_cast<int>(cudaGetLastError());
}

EXPORT_API int launch_mla_q_rope_transpose_fwd_bf16(
    const void* q_raw_ptr,
    const void* cos_ptr,
    const void* sin_ptr,
    void* q_out_ptr,
    int B,
    int H,
    int T,
    int d_nope,
    int d_rope,
    void* stream_ptr
) {
    int64_t rows = static_cast<int64_t>(B) * H * T;
    if (rows <= 0) return 0;
    int work = (d_nope > (d_rope >> 1)) ? d_nope : (d_rope >> 1);
    int threads = (work <= 64) ? 64 : ((work <= 128) ? 128 : 256);
    cudaStream_t st = reinterpret_cast<cudaStream_t>(stream_ptr);
    fused_mla_q_rope_transpose_fwd_bf16_k<<<static_cast<unsigned int>(rows), threads, 0, st>>>(
        reinterpret_cast<const __nv_bfloat16*>(q_raw_ptr),
        reinterpret_cast<const __nv_bfloat16*>(cos_ptr),
        reinterpret_cast<const __nv_bfloat16*>(sin_ptr),
        reinterpret_cast<__nv_bfloat16*>(q_out_ptr),
        B, H, T, d_nope, d_rope
    );
    return static_cast<int>(cudaGetLastError());
}

EXPORT_API int launch_mla_q_rope_transpose_bwd_bf16(
    const void* dq_ptr,
    const void* cos_ptr,
    const void* sin_ptr,
    void* dq_raw_ptr,
    int B,
    int H,
    int T,
    int d_nope,
    int d_rope,
    int64_t s0,
    int64_t s1,
    int64_t s2,
    void* stream_ptr
) {
    int64_t rows = static_cast<int64_t>(B) * T * H;
    if (rows <= 0) return 0;
    int work = (d_nope > (d_rope >> 1)) ? d_nope : (d_rope >> 1);
    int threads = (work <= 64) ? 64 : ((work <= 128) ? 128 : 256);
    cudaStream_t st = reinterpret_cast<cudaStream_t>(stream_ptr);
    fused_mla_q_rope_transpose_bwd_bf16_k<<<static_cast<unsigned int>(rows), threads, 0, st>>>(
        reinterpret_cast<const __nv_bfloat16*>(dq_ptr),
        reinterpret_cast<const __nv_bfloat16*>(cos_ptr),
        reinterpret_cast<const __nv_bfloat16*>(sin_ptr),
        reinterpret_cast<__nv_bfloat16*>(dq_raw_ptr),
        B, H, T, d_nope, d_rope, s0, s1, s2
    );
    return static_cast<int>(cudaGetLastError());
}

EXPORT_API int launch_mla_kv_assemble_fwd_bf16(
    const void* kv_raw_ptr,
    const void* k_rope_ptr,
    void* k_out_ptr,
    void* v_out_ptr,
    int B,
    int H,
    int L,
    int d_nope,
    int d_rope,
    int d_v,
    int64_t kr_s0,
    int64_t kr_s2,
    void* stream_ptr
) {
    int64_t rows = static_cast<int64_t>(B) * H * L;
    if (rows <= 0) return 0;
    int work = ((d_nope + d_rope) > d_v) ? (d_nope + d_rope) : d_v;
    int threads = (work <= 64) ? 64 : ((work <= 128) ? 128 : 256);
    cudaStream_t st = reinterpret_cast<cudaStream_t>(stream_ptr);
    fused_mla_kv_assemble_fwd_bf16_k<<<static_cast<unsigned int>(rows), threads, 0, st>>>(
        reinterpret_cast<const __nv_bfloat16*>(kv_raw_ptr),
        reinterpret_cast<const __nv_bfloat16*>(k_rope_ptr),
        reinterpret_cast<__nv_bfloat16*>(k_out_ptr),
        reinterpret_cast<__nv_bfloat16*>(v_out_ptr),
        B, H, L, d_nope, d_rope, d_v, kr_s0, kr_s2
    );
    return static_cast<int>(cudaGetLastError());
}

EXPORT_API int launch_mla_kv_assemble_bwd_bf16(
    const void* dk_ptr,
    const void* dv_ptr,
    void* dkv_raw_ptr,
    int B,
    int H,
    int L,
    int d_nope,
    int d_v,
    int64_t dk_s0,
    int64_t dk_s1,
    int64_t dk_s2,
    int64_t dv_s0,
    int64_t dv_s1,
    int64_t dv_s2,
    void* stream_ptr
) {
    int64_t rows = static_cast<int64_t>(B) * L * H;
    if (rows <= 0) return 0;
    int work = d_nope + d_v;
    int threads = (work <= 128) ? 128 : 256;
    cudaStream_t st = reinterpret_cast<cudaStream_t>(stream_ptr);
    fused_mla_kv_assemble_bwd_bf16_k<<<static_cast<unsigned int>(rows), threads, 0, st>>>(
        reinterpret_cast<const __nv_bfloat16*>(dk_ptr),
        reinterpret_cast<const __nv_bfloat16*>(dv_ptr),
        reinterpret_cast<__nv_bfloat16*>(dkv_raw_ptr),
        B, H, L, d_nope, d_v, dk_s0, dk_s1, dk_s2, dv_s0, dv_s1, dv_s2
    );
    return static_cast<int>(cudaGetLastError());
}

// ---------------------------------------------------------------------------
// 7. 1-Pass Fused Online-LSE Cross-Entropy Forward + In-Place BF16 Backward
//    Operates directly on BF16 logits [C, V] (zero [C, V] FP32 allocation!).
//    Uses 128-bit uint4 vectorized loads/stores (8 x BF16), exact FP32 warp +
//    block online-LSE reduction, exact FP32 per-row NLL, and in-place BF16
//    dlogits = (expf(x - lse) - is_target) * (*inv_valid_ptr).
// ---------------------------------------------------------------------------
union bf16x8_u {
    uint4 raw;
    __nv_bfloat162 v2[4];
};

__device__ __forceinline__ void online_softmax_merge(
    float& m_a, float& d_a, float m_b, float d_b
) {
    if (d_b == 0.0f) return;
    if (d_a == 0.0f) {
        m_a = m_b;
        d_a = d_b;
        return;
    }
    if (m_b > m_a) {
        d_a = d_a * __expf(m_a - m_b) + d_b;
        m_a = m_b;
    } else {
        d_a = d_a + d_b * __expf(m_b - m_a);
    }
}

__global__ void fused_ce_logits_bwd_bf16_k(
    __nv_bfloat16* __restrict__ logits,
    const int64_t* __restrict__ labels,
    float* __restrict__ row_losses,
    const float* __restrict__ inv_valid_ptr,
    int V,
    int64_t ignore_index,
    int need_grad
) {
    const int row = blockIdx.x;
    const int tid = threadIdx.x;
    const int bdim = blockDim.x;

    __nv_bfloat16* __restrict__ row_ptr = logits + static_cast<int64_t>(row) * V;
    const int64_t y = labels[row];

    const bool vec8_ok = ((reinterpret_cast<uintptr_t>(row_ptr) & 15u) == 0u);
    const int vec_V = vec8_ok ? (V >> 3) : 0;
    const int tail_start = vec_V << 3;

    // Fast path for ignored tokens: zero loss & zero dlogits without reading logits
    if (y == ignore_index) {
        if (tid == 0) {
            row_losses[row] = 0.0f;
        }
        if (need_grad) {
            if (vec_V > 0) {
                uint4* __restrict__ row_vec = reinterpret_cast<uint4*>(row_ptr);
                const uint4 zero4 = make_uint4(0u, 0u, 0u, 0u);
                for (int jv = tid; jv < vec_V; jv += bdim) {
                    row_vec[jv] = zero4;
                }
            }
            const __nv_bfloat16 zero_bf16 = __float2bfloat16_rn(0.0f);
            for (int j = tail_start + tid; j < V; j += bdim) {
                row_ptr[j] = zero_bf16;
            }
        }
        return;
    }

    const bool valid_y = (y >= 0 && y < static_cast<int64_t>(V));

    // Sweep 1: Online max + sumexp in FP32 via 128-bit vectorized BF16 loads
    float m = -INFINITY;
    float d = 0.0f;

    if (vec_V > 0) {
        const uint4* __restrict__ row_vec = reinterpret_cast<const uint4*>(row_ptr);
        for (int jv = tid; jv < vec_V; jv += bdim) {
            bf16x8_u pack;
            pack.raw = row_vec[jv];
            float2 f0 = __bfloat1622float2(pack.v2[0]);
            float2 f1 = __bfloat1622float2(pack.v2[1]);
            float2 f2 = __bfloat1622float2(pack.v2[2]);
            float2 f3 = __bfloat1622float2(pack.v2[3]);

            float vmax = fmaxf(
                fmaxf(fmaxf(f0.x, f0.y), fmaxf(f1.x, f1.y)),
                fmaxf(fmaxf(f2.x, f2.y), fmaxf(f3.x, f3.y))
            );
            if (vmax != -INFINITY) {
                if (vmax > m) {
                    if (d > 0.0f) {
                        d *= __expf(m - vmax);
                    }
                    m = vmax;
                }
                d += (__expf(f0.x - m) + __expf(f0.y - m))
                   + (__expf(f1.x - m) + __expf(f1.y - m))
                   + (__expf(f2.x - m) + __expf(f2.y - m))
                   + (__expf(f3.x - m) + __expf(f3.y - m));
            }
        }
    }
    for (int j = tail_start + tid; j < V; j += bdim) {
        float v = __bfloat162float(row_ptr[j]);
        if (v != -INFINITY) {
            if (v > m) {
                if (d > 0.0f) {
                    d *= __expf(m - v);
                }
                m = v;
            }
            d += __expf(v - m);
        }
    }

    // Warp + Block reduction of online (m, d) pairs in FP32
    __shared__ float sm_m[32];
    __shared__ float sm_d[32];
    __shared__ float sm_lse;

    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        float om = __shfl_down_sync(0xFFFFFFFFu, m, offset);
        float od = __shfl_down_sync(0xFFFFFFFFu, d, offset);
        online_softmax_merge(m, d, om, od);
    }

    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int num_warps = (bdim + 31) >> 5;
    if (lane == 0) {
        sm_m[warp] = m;
        sm_d[warp] = d;
    }
    __syncthreads();

    if (warp == 0) {
        float wm = (lane < num_warps) ? sm_m[lane] : -INFINITY;
        float wd = (lane < num_warps) ? sm_d[lane] : 0.0f;
        #pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1) {
            float om = __shfl_down_sync(0xFFFFFFFFu, wm, offset);
            float od = __shfl_down_sync(0xFFFFFFFFu, wd, offset);
            online_softmax_merge(wm, wd, om, od);
        }
        if (lane == 0) {
            float lse = wm + logf(wd);
            sm_lse = lse;
            float target_logit = valid_y ? __bfloat162float(row_ptr[y]) : 0.0f;
            row_losses[row] = valid_y ? (lse - target_logit) : 0.0f;
        }
    }
    if (!need_grad) {
        return;
    }
    __syncthreads();

    // Sweep 2: Write (softmax - one_hot) * scale into BF16 logits IN-PLACE
    const float lse = sm_lse;
    const float scale = *inv_valid_ptr;

    if (vec_V > 0) {
        uint4* __restrict__ row_vec = reinterpret_cast<uint4*>(row_ptr);
        const int target_jv = valid_y ? static_cast<int>(y >> 3) : -1;
        const int target_lane = valid_y ? static_cast<int>(y & 7) : -1;
        for (int jv = tid; jv < vec_V; jv += bdim) {
            bf16x8_u pack;
            pack.raw = row_vec[jv];
            float2 f0 = __bfloat1622float2(pack.v2[0]);
            float2 f1 = __bfloat1622float2(pack.v2[1]);
            float2 f2 = __bfloat1622float2(pack.v2[2]);
            float2 f3 = __bfloat1622float2(pack.v2[3]);

            float p0 = __expf(f0.x - lse);
            float p1 = __expf(f0.y - lse);
            float p2 = __expf(f1.x - lse);
            float p3 = __expf(f1.y - lse);
            float p4 = __expf(f2.x - lse);
            float p5 = __expf(f2.y - lse);
            float p6 = __expf(f3.x - lse);
            float p7 = __expf(f3.y - lse);

            if (jv == target_jv) {
                if (target_lane == 0) p0 -= 1.0f;
                else if (target_lane == 1) p1 -= 1.0f;
                else if (target_lane == 2) p2 -= 1.0f;
                else if (target_lane == 3) p3 -= 1.0f;
                else if (target_lane == 4) p4 -= 1.0f;
                else if (target_lane == 5) p5 -= 1.0f;
                else if (target_lane == 6) p6 -= 1.0f;
                else p7 -= 1.0f;
            }

            pack.v2[0] = __float22bfloat162_rn(make_float2(p0 * scale, p1 * scale));
            pack.v2[1] = __float22bfloat162_rn(make_float2(p2 * scale, p3 * scale));
            pack.v2[2] = __float22bfloat162_rn(make_float2(p4 * scale, p5 * scale));
            pack.v2[3] = __float22bfloat162_rn(make_float2(p6 * scale, p7 * scale));
            row_vec[jv] = pack.raw;
        }
    }
    for (int j = tail_start + tid; j < V; j += bdim) {
        float p = __expf(__bfloat162float(row_ptr[j]) - lse);
        if (valid_y && static_cast<int64_t>(j) == y) {
            p -= 1.0f;
        }
        row_ptr[j] = __float2bfloat16_rn(p * scale);
    }
}

EXPORT_API int launch_fused_ce_logits_bwd_bf16(
    void* logits_ptr,
    const void* labels_ptr,
    void* row_losses_ptr,
    const void* inv_valid_ptr,
    int C,
    int V,
    int64_t ignore_index,
    int need_grad,
    void* stream_ptr
) {
    if (C <= 0 || V <= 0) return 0;
    int threads;
    if (V <= 256) {
        threads = 64;
    } else if (V <= 2048) {
        threads = 256;
    } else if (V <= 16384) {
        threads = 512;
    } else {
        threads = 1024;
    }
    cudaStream_t st = reinterpret_cast<cudaStream_t>(stream_ptr);
    fused_ce_logits_bwd_bf16_k<<<static_cast<unsigned int>(C), threads, 0, st>>>(
        reinterpret_cast<__nv_bfloat16*>(logits_ptr),
        reinterpret_cast<const int64_t*>(labels_ptr),
        reinterpret_cast<float*>(row_losses_ptr),
        reinterpret_cast<const float*>(inv_valid_ptr),
        V,
        ignore_index,
        need_grad
    );
    return static_cast<int>(cudaGetLastError());
}


// ============================================================================
// 11. sm_80+ Ampere/Ada/Hopper/Blackwell 3-Stage cp.async.cg + Swizzled
//     ldmatrix.x4 + mma.sync.aligned.m16n8k32 INT8 Tensor Core GEMM with
//     Fused BF16 Register Epilogue (zero INT32 HBM round-trip!) + Fast
//     32x32 Bank-Conflict-Free INT8 2D Transpose (for once-per-step W_i8^T).
//
// Computes:
//   C_bf16[m, n] = bf16((sum_k A_i8[m, k] * B_i8[n, k]) * sx[m] * (sw / 127.0f) + opt_bias[n])
//
// Zero external CUTLASS header dependency; 0 register spills on sm_80..sm_100;
// single __syncthreads() per K-tile; 48 KB SMEM (2 CTAs/SM on sm_86, 3 on sm_80).
// ============================================================================

__device__ __forceinline__ void _lmm_cp_async_cg_16(
    uint32_t smem_addr, const void* gmem_ptr, bool pred
) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    int src_in_bytes = pred ? 16 : 0;
    asm volatile(
        "cp.async.cg.shared.global [%0], [%1], 16, %2;\n"
        :: "r"(smem_addr), "l"(gmem_ptr), "r"(src_in_bytes)
    );
#endif
}

__device__ __forceinline__ void _lmm_cp_async_commit() {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    asm volatile("cp.async.commit_group;\n" ::);
#endif
}

template <int N_WAIT>
__device__ __forceinline__ void _lmm_cp_async_wait() {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    asm volatile("cp.async.wait_group %0;\n" :: "n"(N_WAIT));
#endif
}

__device__ __forceinline__ void _lmm_ldmatrix_x4(
    uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, uint32_t smem_addr
) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
        : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
        : "r"(smem_addr)
    );
#endif
}

__device__ __forceinline__ void _lmm_mma_m16n8k32_s8(
    int32_t& d0, int32_t& d1, int32_t& d2, int32_t& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1
) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
        : "+r"(d0), "+r"(d1), "+r"(d2), "+r"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1)
    );
#endif
}

__device__ __forceinline__ int _lmm_swizzle_chunk_64(int row, int chunk) {
    return chunk ^ ((row >> 1) & 3);
}

template <bool HAS_BIAS>
__global__ void __launch_bounds__(256, 2) sm80_int8_gemm_128x128_epilogue_bf16_k(
    const int8_t* __restrict__ A,
    const int8_t* __restrict__ B,
    const float* __restrict__ sx,
    const float* __restrict__ sw_ptr,
    const __nv_bfloat16* __restrict__ bias,
    __nv_bfloat16* __restrict__ C,
    int M,
    int N,
    int K,
    float inv_qmax
) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    constexpr int BM = 128, BN = 128, BK = 64, STAGES = 3;
    constexpr int GROUP_M = 8;
    int grid_m = (M + BM - 1) >> 7;
    int grid_n = (N + BN - 1) >> 7;
    int pid = blockIdx.x;
    int num_pid_in_group = GROUP_M * grid_n;
    int group_id = pid / num_pid_in_group;
    int first_pid_m = group_id * GROUP_M;
    int group_size_m = min(grid_m - first_pid_m, GROUP_M);
    int pid_m = first_pid_m + (pid % group_size_m);
    int pid_n = (pid % num_pid_in_group) / group_size_m;

    int block_m = pid_m * BM;
    int block_n = pid_n * BN;

    extern __shared__ uint8_t smem_raw[];
    constexpr int STAGE_A_BYTES = BM * BK;
    constexpr int STAGE_B_BYTES = BN * BK;
    constexpr int STAGE_BYTES = STAGE_A_BYTES + STAGE_B_BYTES;

    int tid = threadIdx.x;
    int warp_id = tid >> 5;
    int lane_id = tid & 31;
    int warp_m = warp_id >> 1;
    int warp_n = warp_id & 1;

    int32_t acc[2][8][4];
    #pragma unroll
    for (int mi = 0; mi < 2; ++mi)
        #pragma unroll
        for (int ni = 0; ni < 8; ++ni)
            acc[mi][ni][0] = acc[mi][ni][1] = acc[mi][ni][2] = acc[mi][ni][3] = 0;

    int ld_row0 = tid >> 2;
    int ld_chunk = tid & 3;
    int swiz_c0 = _lmm_swizzle_chunk_64(ld_row0, ld_chunk);
    int swiz_c1 = _lmm_swizzle_chunk_64(ld_row0 + 64, ld_chunk);
    int gm0 = block_m + ld_row0;
    int gm1 = gm0 + 64;
    int gn0 = block_n + ld_row0;
    int gn1 = gn0 + 64;
    bool a_ok0 = (gm0 < M), a_ok1 = (gm1 < M);
    bool b_ok0 = (gn0 < N), b_ok1 = (gn1 < N);

    const int8_t* A_row0 = A + static_cast<int64_t>(a_ok0 ? gm0 : 0) * K + ld_chunk * 16;
    const int8_t* A_row1 = A + static_cast<int64_t>(a_ok1 ? gm1 : 0) * K + ld_chunk * 16;
    const int8_t* B_row0 = B + static_cast<int64_t>(b_ok0 ? gn0 : 0) * K + ld_chunk * 16;
    const int8_t* B_row1 = B + static_cast<int64_t>(b_ok1 ? gn1 : 0) * K + ld_chunk * 16;

    uint32_t smem_base_u32 = static_cast<uint32_t>(__cvta_generic_to_shared(smem_raw));
    uint32_t ld_sa0_off = ld_row0 * BK + swiz_c0 * 16;
    uint32_t ld_sa1_off = (ld_row0 + 64) * BK + swiz_c1 * 16;
    uint32_t ld_sb0_off = STAGE_A_BYTES + ld_sa0_off;
    uint32_t ld_sb1_off = STAGE_A_BYTES + ld_sa1_off;

    int num_k_tiles = (K + BK - 1) >> 6;

    auto issue_stage = [&](int stage, int kt) {
        uint32_t st_base = smem_base_u32 + stage * STAGE_BYTES;
        int k_off = kt * BK;
        bool k_ok = (k_off + ld_chunk * 16 < K);
        _lmm_cp_async_cg_16(st_base + ld_sa0_off, A_row0 + k_off, k_ok && a_ok0);
        _lmm_cp_async_cg_16(st_base + ld_sa1_off, A_row1 + k_off, k_ok && a_ok1);
        _lmm_cp_async_cg_16(st_base + ld_sb0_off, B_row0 + k_off, k_ok && b_ok0);
        _lmm_cp_async_cg_16(st_base + ld_sb1_off, B_row1 + k_off, k_ok && b_ok1);
        _lmm_cp_async_commit();
    };

    #pragma unroll
    for (int s = 0; s < STAGES - 1; ++s) {
        if (s < num_k_tiles) issue_stage(s, s);
        else _lmm_cp_async_commit();
    }

    int a_row_off = lane_id & 15;
    int a_chunk = (lane_id >> 4) & 1;
    int b_row_off = (lane_id & 7) + ((lane_id >> 4) * 8);
    int b_chunk = (lane_id >> 3) & 1;

    int warp_m_base = warp_m * 32;
    int warp_n_base = warp_n * 64;

    uint32_t a_off0[2], a_off1[2];
    #pragma unroll
    for (int mi = 0; mi < 2; ++mi) {
        int r = warp_m_base + mi * 16 + a_row_off;
        a_off0[mi] = static_cast<uint32_t>(r * BK + _lmm_swizzle_chunk_64(r, a_chunk) * 16);
        a_off1[mi] = static_cast<uint32_t>(r * BK + _lmm_swizzle_chunk_64(r, 2 + a_chunk) * 16);
    }
    uint32_t b_off0[4], b_off1[4];
    #pragma unroll
    for (int np = 0; np < 4; ++np) {
        int r = warp_n_base + np * 16 + b_row_off;
        b_off0[np] = static_cast<uint32_t>(STAGE_A_BYTES + r * BK + _lmm_swizzle_chunk_64(r, b_chunk) * 16);
        b_off1[np] = static_cast<uint32_t>(STAGE_A_BYTES + r * BK + _lmm_swizzle_chunk_64(r, 2 + b_chunk) * 16);
    }

    _lmm_cp_async_wait<STAGES - 2>();
    __syncthreads();

    int cur_stage = 0;
    for (int kt = 0; kt < num_k_tiles; ++kt) {
        int next_issue_kt = kt + (STAGES - 1);
        if (next_issue_kt < num_k_tiles) {
            int free_stage = cur_stage + (STAGES - 1);
            if (free_stage >= STAGES) free_stage -= STAGES;
            issue_stage(free_stage, next_issue_kt);
        } else {
            _lmm_cp_async_commit();
        }

        uint32_t st_base = smem_base_u32 + cur_stage * STAGE_BYTES;

        // k_sub = 0 (k 0..31)
        {
            uint32_t fa[2][4];
            _lmm_ldmatrix_x4(fa[0][0], fa[0][1], fa[0][2], fa[0][3], st_base + a_off0[0]);
            _lmm_ldmatrix_x4(fa[1][0], fa[1][1], fa[1][2], fa[1][3], st_base + a_off0[1]);

            #pragma unroll
            for (int np = 0; np < 4; ++np) {
                uint32_t b0, b1, b2, b3;
                _lmm_ldmatrix_x4(b0, b1, b2, b3, st_base + b_off0[np]);
                int ni0 = np * 2;
                int ni1 = ni0 + 1;
                _lmm_mma_m16n8k32_s8(acc[0][ni0][0], acc[0][ni0][1], acc[0][ni0][2], acc[0][ni0][3],
                                     fa[0][0], fa[0][1], fa[0][2], fa[0][3], b0, b1);
                _lmm_mma_m16n8k32_s8(acc[1][ni0][0], acc[1][ni0][1], acc[1][ni0][2], acc[1][ni0][3],
                                     fa[1][0], fa[1][1], fa[1][2], fa[1][3], b0, b1);
                _lmm_mma_m16n8k32_s8(acc[0][ni1][0], acc[0][ni1][1], acc[0][ni1][2], acc[0][ni1][3],
                                     fa[0][0], fa[0][1], fa[0][2], fa[0][3], b2, b3);
                _lmm_mma_m16n8k32_s8(acc[1][ni1][0], acc[1][ni1][1], acc[1][ni1][2], acc[1][ni1][3],
                                     fa[1][0], fa[1][1], fa[1][2], fa[1][3], b2, b3);
            }
        }

        // k_sub = 1 (k 32..63)
        {
            uint32_t fa[2][4];
            _lmm_ldmatrix_x4(fa[0][0], fa[0][1], fa[0][2], fa[0][3], st_base + a_off1[0]);
            _lmm_ldmatrix_x4(fa[1][0], fa[1][1], fa[1][2], fa[1][3], st_base + a_off1[1]);

            #pragma unroll
            for (int np = 0; np < 4; ++np) {
                uint32_t b0, b1, b2, b3;
                _lmm_ldmatrix_x4(b0, b1, b2, b3, st_base + b_off1[np]);
                int ni0 = np * 2;
                int ni1 = ni0 + 1;
                _lmm_mma_m16n8k32_s8(acc[0][ni0][0], acc[0][ni0][1], acc[0][ni0][2], acc[0][ni0][3],
                                     fa[0][0], fa[0][1], fa[0][2], fa[0][3], b0, b1);
                _lmm_mma_m16n8k32_s8(acc[1][ni0][0], acc[1][ni0][1], acc[1][ni0][2], acc[1][ni0][3],
                                     fa[1][0], fa[1][1], fa[1][2], fa[1][3], b0, b1);
                _lmm_mma_m16n8k32_s8(acc[0][ni1][0], acc[0][ni1][1], acc[0][ni1][2], acc[0][ni1][3],
                                     fa[0][0], fa[0][1], fa[0][2], fa[0][3], b2, b3);
                _lmm_mma_m16n8k32_s8(acc[1][ni1][0], acc[1][ni1][1], acc[1][ni1][2], acc[1][ni1][3],
                                     fa[1][0], fa[1][1], fa[1][2], fa[1][3], b2, b3);
            }
        }

        cur_stage = cur_stage + 1;
        if (cur_stage == STAGES) cur_stage = 0;

        if (kt + 1 < num_k_tiles) {
            _lmm_cp_async_wait<STAGES - 2>();
            __syncthreads();
        }
    }

    float base_scale = (*sw_ptr) * inv_qmax;
    int group = lane_id >> 2;
    int col_pair = (lane_id & 3) * 2;

    #pragma unroll
    for (int mi = 0; mi < 2; ++mi) {
        int r0 = block_m + warp_m_base + mi * 16 + group;
        int r1 = r0 + 8;
        float s0 = (r0 < M) ? (sx != nullptr ? sx[r0] * base_scale : base_scale) : 0.0f;
        float s1 = (r1 < M) ? (sx != nullptr ? sx[r1] * base_scale : base_scale) : 0.0f;

        #pragma unroll
        for (int ni = 0; ni < 8; ++ni) {
            int c0 = block_n + warp_n_base + ni * 8 + col_pair;
            if (c0 + 1 < N) {
                float b0 = 0.0f, b1 = 0.0f;
                if constexpr (HAS_BIAS) {
                    __nv_bfloat162 bv = *reinterpret_cast<const __nv_bfloat162*>(bias + c0);
                    b0 = __bfloat162float(bv.x);
                    b1 = __bfloat162float(bv.y);
                }
                if (r0 < M) {
                    float v0 = static_cast<float>(acc[mi][ni][0]) * s0 + b0;
                    float v1 = static_cast<float>(acc[mi][ni][1]) * s0 + b1;
                    *reinterpret_cast<__nv_bfloat162*>(C + static_cast<int64_t>(r0) * N + c0) =
                        __floats2bfloat162_rn(v0, v1);
                }
                if (r1 < M) {
                    float v2 = static_cast<float>(acc[mi][ni][2]) * s1 + b0;
                    float v3 = static_cast<float>(acc[mi][ni][3]) * s1 + b1;
                    *reinterpret_cast<__nv_bfloat162*>(C + static_cast<int64_t>(r1) * N + c0) =
                        __floats2bfloat162_rn(v2, v3);
                }
            }
        }
    }
#endif
}

EXPORT_API int launch_sm80_int8_gemm_epilogue_bf16(
    const void* A,
    const void* B,
    const void* sx,
    const void* sw_ptr,
    const void* bias,
    void* C,
    int M,
    int N,
    int K,
    float inv_qmax,
    void* stream_ptr
) {
    if (M <= 0 || N <= 0 || K <= 0 || (K & 31) != 0 || (N & 7) != 0) return -1;
    cudaStream_t st = reinterpret_cast<cudaStream_t>(stream_ptr);
    constexpr int BM = 128, BN = 128, BK = 64, STAGES = 3;
    constexpr int SMEM_BYTES = STAGES * (BM * BK + BN * BK);
    int num_blocks = ((M + BM - 1) / BM) * ((N + BN - 1) / BN);
    if (bias != nullptr) {
        sm80_int8_gemm_128x128_epilogue_bf16_k<true><<<num_blocks, 256, SMEM_BYTES, st>>>(
            reinterpret_cast<const int8_t*>(A),
            reinterpret_cast<const int8_t*>(B),
            reinterpret_cast<const float*>(sx),
            reinterpret_cast<const float*>(sw_ptr),
            reinterpret_cast<const __nv_bfloat16*>(bias),
            reinterpret_cast<__nv_bfloat16*>(C),
            M,
            N,
            K,
            inv_qmax
        );
    } else {
        sm80_int8_gemm_128x128_epilogue_bf16_k<false><<<num_blocks, 256, SMEM_BYTES, st>>>(
            reinterpret_cast<const int8_t*>(A),
            reinterpret_cast<const int8_t*>(B),
            reinterpret_cast<const float*>(sx),
            reinterpret_cast<const float*>(sw_ptr),
            nullptr,
            reinterpret_cast<__nv_bfloat16*>(C),
            M,
            N,
            K,
            inv_qmax
        );
    }
    return static_cast<int>(cudaGetLastError());
}

// Fast 32x32 bank-conflict-free int8 2D transpose: src [R, C] -> dst [C, R]
__global__ void transpose_i8_2d_k(
    const int8_t* __restrict__ src,
    int8_t* __restrict__ dst,
    int R,
    int C
) {
    __shared__ int8_t tile[32][33];
    int x = blockIdx.x * 32 + threadIdx.x;
    int y = blockIdx.y * 32 + threadIdx.y;
    #pragma unroll
    for (int j = 0; j < 32; j += 8) {
        if (x < C && (y + j) < R) {
            tile[threadIdx.y + j][threadIdx.x] = src[static_cast<int64_t>(y + j) * C + x];
        }
    }
    __syncthreads();
    int dx = blockIdx.y * 32 + threadIdx.x;
    int dy = blockIdx.x * 32 + threadIdx.y;
    #pragma unroll
    for (int j = 0; j < 32; j += 8) {
        if (dx < R && (dy + j) < C) {
            dst[static_cast<int64_t>(dy + j) * R + dx] = tile[threadIdx.x][threadIdx.y + j];
        }
    }
}

// Fast 64x64 vectorized 4-byte coalesced 1-byte 2D transpose: src [R, C] -> dst [C, R]
// Requires R % 4 == 0, C % 4 == 0, and 4-byte aligned pointers (~3x faster than scalar 1-byte copy).
__global__ void transpose_1byte_2d_vec4_k(
    const uint32_t* __restrict__ src_u32,
    uint32_t* __restrict__ dst_u32,
    int R,
    int C
) {
    __shared__ uint8_t tile[64][65];
    const int tx = threadIdx.x;  // 0..15 (16 x 4 = 64 cols)
    const int ty = threadIdx.y;  // 0..15 (4 iters -> 64 rows)
    const int c_vec = C >> 2;
    const int r_vec = R >> 2;
    const int col4 = blockIdx.x * 16 + tx;
    const int row_base = blockIdx.y * 64 + ty;

    if (col4 < c_vec) {
        #pragma unroll
        for (int j = 0; j < 64; j += 16) {
            int row = row_base + j;
            if (row < R) {
                uint32_t v = src_u32[static_cast<int64_t>(row) * c_vec + col4];
                int tc = tx << 2;
                tile[ty + j][tc + 0] = static_cast<uint8_t>(v & 0xFFu);
                tile[ty + j][tc + 1] = static_cast<uint8_t>((v >> 8) & 0xFFu);
                tile[ty + j][tc + 2] = static_cast<uint8_t>((v >> 16) & 0xFFu);
                tile[ty + j][tc + 3] = static_cast<uint8_t>((v >> 24) & 0xFFu);
            }
        }
    }
    __syncthreads();

    const int d_col4 = blockIdx.y * 16 + tx;
    const int d_row_base = blockIdx.x * 64 + ty;
    if (d_col4 < r_vec) {
        #pragma unroll
        for (int j = 0; j < 64; j += 16) {
            int d_row = d_row_base + j;
            if (d_row < C) {
                int tr = tx << 2;
                int tc = ty + j;
                uint32_t b0 = static_cast<uint32_t>(tile[tr + 0][tc]);
                uint32_t b1 = static_cast<uint32_t>(tile[tr + 1][tc]);
                uint32_t b2 = static_cast<uint32_t>(tile[tr + 2][tc]);
                uint32_t b3 = static_cast<uint32_t>(tile[tr + 3][tc]);
                dst_u32[static_cast<int64_t>(d_row) * r_vec + d_col4] =
                    b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
            }
        }
    }
}

EXPORT_API int launch_transpose_i8_2d(
    const void* src,
    void* dst,
    int R,
    int C,
    void* stream_ptr
) {
    if (R <= 0 || C <= 0) return 0;
    cudaStream_t st = reinterpret_cast<cudaStream_t>(stream_ptr);
    if (
        (R & 3) == 0
        && (C & 3) == 0
        && (reinterpret_cast<uintptr_t>(src) & 3u) == 0u
        && (reinterpret_cast<uintptr_t>(dst) & 3u) == 0u
    ) {
        dim3 block(16, 16);
        dim3 grid((C + 63) / 64, (R + 63) / 64);
        transpose_1byte_2d_vec4_k<<<grid, block, 0, st>>>(
            reinterpret_cast<const uint32_t*>(src),
            reinterpret_cast<uint32_t*>(dst),
            R,
            C
        );
        return static_cast<int>(cudaGetLastError());
    }
    dim3 block(32, 8);
    dim3 grid((C + 31) / 32, (R + 31) / 32);
    transpose_i8_2d_k<<<grid, block, 0, st>>>(
        reinterpret_cast<const int8_t*>(src),
        reinterpret_cast<int8_t*>(dst),
        R,
        C
    );
    return static_cast<int>(cudaGetLastError());
}

// ---------------------------------------------------------------------------
// 15. Fused Vectorized FP8 Dynamic Per-Tensor Quantization, Dual-Output
//     Quant+Transpose, Persistent RMSNorm+FP8, and Persistent SwiGLU+RMSNorm+FP8
//     100% exact dynamic per-tensor scaling (zero delayed-scaling state,
//     zero cudaMemsetAsync, zero atomicMax contention, compile-time IS_E5M2!).
// ---------------------------------------------------------------------------
template <bool IS_E5M2>
__device__ __forceinline__ uint16_t pack_f32x2_to_fp8x2_t(float a, float b) {
    return static_cast<uint16_t>(__nv_cvt_float2_to_fp8x2(
        make_float2(a, b),
        __NV_SATFINITE,
        IS_E5M2 ? __NV_E5M2 : __NV_E4M3
    ));
}

template <bool IS_E5M2>
__device__ __forceinline__ uint8_t pack_f32_to_fp8_t(float a) {
    return static_cast<uint8_t>(__nv_cvt_float_to_fp8(
        a,
        __NV_SATFINITE,
        IS_E5M2 ? __NV_E5M2 : __NV_E4M3
    ));
}

__device__ __forceinline__ uint4 pack_f32x8_to_uint4_bf16(const float* v) {
    uint4 out;
    out.x = pack_bf16x2(v[0], v[1]);
    out.y = pack_bf16x2(v[2], v[3]);
    out.z = pack_bf16x2(v[4], v[5]);
    out.w = pack_bf16x2(v[6], v[7]);
    return out;
}

// Fast block-level reduction of a tiny [num_partial] partial-amax array in L1/L2 (~50 ns).
// Eliminates BOTH cudaMemsetAsync AND 24,576-block global atomicMax contention!
__device__ __forceinline__ float reduce_partial_amax(
    const float* __restrict__ partial_amax,
    int num_partial,
    float* smem
) {
    const int tid = static_cast<int>(threadIdx.x + threadIdx.y * blockDim.x);
    const int nthreads = static_cast<int>(blockDim.x * blockDim.y);
    float v = 0.0f;
    for (int i = tid; i < num_partial; i += nthreads) {
        v = fmaxf(v, partial_amax[i]);
    }
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int nwarps = (nthreads + 31) >> 5;
    v = warp_max(v);
    if (lane == 0) smem[warp] = v;
    __syncthreads();
    if (warp == 0) {
        float wv = (lane < nwarps) ? smem[lane] : 0.0f;
        wv = warp_max(wv);
        if (lane == 0) smem[0] = wv;
    }
    __syncthreads();
    return smem[0];
}

// Grid-stride 128-bit vectorized BF16 absmax -> uncontended per-block partial_amax[blockIdx.x]
__global__ void absmax_bf16_vec8_k(
    const __nv_bfloat16* __restrict__ src,
    float* __restrict__ partial_amax,
    int64_t n_elems,
    bool vec8_ok
) {
    __shared__ float sm[32];
    const int64_t tid = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
    float local_max = 0.0f;

    if (vec8_ok) {
        const uint4* src_v = reinterpret_cast<const uint4*>(src);
        const int64_t n_vec = n_elems >> 3;
        for (int64_t i = tid; i < n_vec; i += stride) {
            local_max = fmaxf(local_max, uint4_bf16_absmax(src_v[i]));
        }
        const int64_t tail_base = n_vec << 3;
        for (int64_t i = tail_base + tid; i < n_elems; i += stride) {
            local_max = fmaxf(local_max, fabsf(__bfloat162float(src[i])));
        }
    } else {
        for (int64_t i = tid; i < n_elems; i += stride) {
            local_max = fmaxf(local_max, fabsf(__bfloat162float(src[i])));
        }
    }

    float bmax = block_max(local_max, sm);
    if (threadIdx.x == 0) {
        partial_amax[blockIdx.x] = bmax;
    }
}

// 128-bit vectorized BF16 -> FP8 single-output row-major kernel (compile-time IS_E5M2)
template <bool IS_E5M2>
__global__ void bf16_to_fp8_vec8_k(
    const __nv_bfloat16* __restrict__ src,
    const float* __restrict__ partial_amax,
    int num_partial,
    uint8_t* __restrict__ out_row,
    float* __restrict__ scale_out,
    int64_t n_elems,
    float eps,
    bool vec8_ok
) {
    __shared__ float sm[32];
    const float fp8_max = IS_E5M2 ? 57344.0f : 448.0f;
    const float amax = fmaxf(reduce_partial_amax(partial_amax, num_partial, sm), eps);
    const float scale = amax / fp8_max;
    const float inv_scale = fp8_max / amax;

    const int64_t tid = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (tid == 0) {
        scale_out[0] = scale;
    }
    const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;

    if (vec8_ok) {
        const uint4* src_v = reinterpret_cast<const uint4*>(src);
        uint2* out_v = reinterpret_cast<uint2*>(out_row);
        const int64_t n_vec = n_elems >> 3;
        for (int64_t i = tid; i < n_vec; i += stride) {
            uint4 xv = src_v[i];
            float2 f0 = unpack_bf16x2(xv.x);
            float2 f1 = unpack_bf16x2(xv.y);
            float2 f2 = unpack_bf16x2(xv.z);
            float2 f3 = unpack_bf16x2(xv.w);
            uint32_t q0 = static_cast<uint32_t>(pack_f32x2_to_fp8x2_t<IS_E5M2>(f0.x * inv_scale, f0.y * inv_scale))
                        | (static_cast<uint32_t>(pack_f32x2_to_fp8x2_t<IS_E5M2>(f1.x * inv_scale, f1.y * inv_scale)) << 16);
            uint32_t q1 = static_cast<uint32_t>(pack_f32x2_to_fp8x2_t<IS_E5M2>(f2.x * inv_scale, f2.y * inv_scale))
                        | (static_cast<uint32_t>(pack_f32x2_to_fp8x2_t<IS_E5M2>(f3.x * inv_scale, f3.y * inv_scale)) << 16);
            out_v[i] = make_uint2(q0, q1);
        }
        const int64_t tail_base = n_vec << 3;
        for (int64_t i = tail_base + tid; i < n_elems; i += stride) {
            out_row[i] = pack_f32_to_fp8_t<IS_E5M2>(__bfloat162float(src[i]) * inv_scale);
        }
    } else {
        for (int64_t i = tid; i < n_elems; i += stride) {
            out_row[i] = pack_f32_to_fp8_t<IS_E5M2>(__bfloat162float(src[i]) * inv_scale);
        }
    }
}

// 1-Pass Fused 64x64 Vectorized BF16 -> (out_row [R, C] + out_t [C, R]) FP8 Dual-Output Kernel!
template <bool IS_E5M2>
__global__ void bf16_to_fp8_dual_vec4_k(
    const uint2* __restrict__ src_u2,
    const float* __restrict__ partial_amax,
    int num_partial,
    uint32_t* __restrict__ out_row_u32,
    uint32_t* __restrict__ out_t_u32,
    float* __restrict__ scale_out,
    int R,
    int C,
    float eps
) {
    __shared__ float sm_amax[32];
    __shared__ uint8_t tile[64][65];
    const float fp8_max = IS_E5M2 ? 57344.0f : 448.0f;
    const float amax = fmaxf(reduce_partial_amax(partial_amax, num_partial, sm_amax), eps);
    const float scale = amax / fp8_max;
    const float inv_scale = fp8_max / amax;

    const int tx = threadIdx.x;  // 0..15 -> 4 cols each = 64 cols
    const int ty = threadIdx.y;  // 0..15 -> 4 iters = 64 rows
    if (blockIdx.x == 0 && blockIdx.y == 0 && tx == 0 && ty == 0) {
        scale_out[0] = scale;
    }

    const int c_vec = C >> 2;
    const int r_vec = R >> 2;
    const int col4 = blockIdx.x * 16 + tx;
    const int row_base = blockIdx.y * 64 + ty;

    if (col4 < c_vec) {
        #pragma unroll
        for (int j = 0; j < 64; j += 16) {
            int row = row_base + j;
            if (row < R) {
                uint2 xv = src_u2[static_cast<int64_t>(row) * c_vec + col4];
                float2 f0 = unpack_bf16x2(xv.x);
                float2 f1 = unpack_bf16x2(xv.y);
                uint32_t q = static_cast<uint32_t>(pack_f32x2_to_fp8x2_t<IS_E5M2>(f0.x * inv_scale, f0.y * inv_scale))
                           | (static_cast<uint32_t>(pack_f32x2_to_fp8x2_t<IS_E5M2>(f1.x * inv_scale, f1.y * inv_scale)) << 16);
                out_row_u32[static_cast<int64_t>(row) * c_vec + col4] = q;
                int tc = tx << 2;
                tile[ty + j][tc + 0] = static_cast<uint8_t>(q & 0xFFu);
                tile[ty + j][tc + 1] = static_cast<uint8_t>((q >> 8) & 0xFFu);
                tile[ty + j][tc + 2] = static_cast<uint8_t>((q >> 16) & 0xFFu);
                tile[ty + j][tc + 3] = static_cast<uint8_t>((q >> 24) & 0xFFu);
            }
        }
    }
    __syncthreads();

    const int d_col4 = blockIdx.y * 16 + tx;
    const int d_row_base = blockIdx.x * 64 + ty;
    if (d_col4 < r_vec) {
        #pragma unroll
        for (int j = 0; j < 64; j += 16) {
            int d_row = d_row_base + j;
            if (d_row < C) {
                int tr = tx << 2;
                int tc = ty + j;
                uint32_t b0 = static_cast<uint32_t>(tile[tr + 0][tc]);
                uint32_t b1 = static_cast<uint32_t>(tile[tr + 1][tc]);
                uint32_t b2 = static_cast<uint32_t>(tile[tr + 2][tc]);
                uint32_t b3 = static_cast<uint32_t>(tile[tr + 3][tc]);
                out_t_u32[static_cast<int64_t>(d_row) * r_vec + d_col4] =
                    b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
            }
        }
    }
}

// Scalar 32x32 dual-output fallback for non-mult-4 shapes
template <bool IS_E5M2>
__global__ void bf16_to_fp8_dual_scalar_k(
    const __nv_bfloat16* __restrict__ src,
    const float* __restrict__ partial_amax,
    int num_partial,
    uint8_t* __restrict__ out_row,
    uint8_t* __restrict__ out_t,
    float* __restrict__ scale_out,
    int R,
    int C,
    float eps
) {
    __shared__ float sm_amax[32];
    __shared__ uint8_t tile[32][33];
    const float fp8_max = IS_E5M2 ? 57344.0f : 448.0f;
    const float amax = fmaxf(reduce_partial_amax(partial_amax, num_partial, sm_amax), eps);
    const float scale = amax / fp8_max;
    const float inv_scale = fp8_max / amax;

    if (blockIdx.x == 0 && blockIdx.y == 0 && threadIdx.x == 0 && threadIdx.y == 0) {
        scale_out[0] = scale;
    }

    int x = blockIdx.x * 32 + threadIdx.x;
    int y = blockIdx.y * 32 + threadIdx.y;
    #pragma unroll
    for (int j = 0; j < 32; j += 8) {
        if (x < C && (y + j) < R) {
            int64_t idx = static_cast<int64_t>(y + j) * C + x;
            uint8_t q = pack_f32_to_fp8_t<IS_E5M2>(__bfloat162float(src[idx]) * inv_scale);
            out_row[idx] = q;
            tile[threadIdx.y + j][threadIdx.x] = q;
        }
    }
    __syncthreads();
    int dx = blockIdx.y * 32 + threadIdx.x;
    int dy = blockIdx.x * 32 + threadIdx.y;
    #pragma unroll
    for (int j = 0; j < 32; j += 8) {
        if (dx < R && (dy + j) < C) {
            out_t[static_cast<int64_t>(dy + j) * R + dx] = tile[threadIdx.x][threadIdx.y + j];
        }
    }
}

static inline int _launch_bf16_to_fp8_pass(
    const void* src_ptr,
    const float* partial_amax_ptr,
    int num_partial,
    void* out_row_ptr,
    void* out_t_ptr,
    void* scale_out_ptr,
    int R,
    int C,
    float eps,
    bool is_e5m2,
    int sm_count,
    cudaStream_t st
) {
    if (out_t_ptr != nullptr) {
        if (
            (R & 3) == 0
            && (C & 3) == 0
            && (reinterpret_cast<uintptr_t>(src_ptr) & 7u) == 0u
            && (reinterpret_cast<uintptr_t>(out_row_ptr) & 3u) == 0u
            && (reinterpret_cast<uintptr_t>(out_t_ptr) & 3u) == 0u
        ) {
            dim3 block(16, 16);
            dim3 grid((C + 63) / 64, (R + 63) / 64);
            if (is_e5m2) {
                bf16_to_fp8_dual_vec4_k<true><<<grid, block, 0, st>>>(
                    reinterpret_cast<const uint2*>(src_ptr),
                    partial_amax_ptr,
                    num_partial,
                    reinterpret_cast<uint32_t*>(out_row_ptr),
                    reinterpret_cast<uint32_t*>(out_t_ptr),
                    reinterpret_cast<float*>(scale_out_ptr),
                    R,
                    C,
                    eps
                );
            } else {
                bf16_to_fp8_dual_vec4_k<false><<<grid, block, 0, st>>>(
                    reinterpret_cast<const uint2*>(src_ptr),
                    partial_amax_ptr,
                    num_partial,
                    reinterpret_cast<uint32_t*>(out_row_ptr),
                    reinterpret_cast<uint32_t*>(out_t_ptr),
                    reinterpret_cast<float*>(scale_out_ptr),
                    R,
                    C,
                    eps
                );
            }
        } else {
            dim3 block(32, 8);
            dim3 grid((C + 31) / 32, (R + 31) / 32);
            if (is_e5m2) {
                bf16_to_fp8_dual_scalar_k<true><<<grid, block, 0, st>>>(
                    reinterpret_cast<const __nv_bfloat16*>(src_ptr),
                    partial_amax_ptr,
                    num_partial,
                    reinterpret_cast<uint8_t*>(out_row_ptr),
                    reinterpret_cast<uint8_t*>(out_t_ptr),
                    reinterpret_cast<float*>(scale_out_ptr),
                    R,
                    C,
                    eps
                );
            } else {
                bf16_to_fp8_dual_scalar_k<false><<<grid, block, 0, st>>>(
                    reinterpret_cast<const __nv_bfloat16*>(src_ptr),
                    partial_amax_ptr,
                    num_partial,
                    reinterpret_cast<uint8_t*>(out_row_ptr),
                    reinterpret_cast<uint8_t*>(out_t_ptr),
                    reinterpret_cast<float*>(scale_out_ptr),
                    R,
                    C,
                    eps
                );
            }
        }
        return static_cast<int>(cudaGetLastError());
    }

    const int64_t n_elems = static_cast<int64_t>(R) * static_cast<int64_t>(C);
    const bool vec8_ok = ((reinterpret_cast<uintptr_t>(src_ptr) & 15u) == 0u)
                      && ((reinterpret_cast<uintptr_t>(out_row_ptr) & 7u) == 0u);
    const int threads = 256;
    const int64_t work = vec8_ok ? ((n_elems + 7) >> 3) : n_elems;
    int max_blocks = (sm_count > 0) ? (sm_count * 8) : 2048;
    if (max_blocks < 256) max_blocks = 256;
    int64_t blocks = (work + threads - 1) / threads;
    if (blocks < 1) blocks = 1;
    if (blocks > max_blocks) blocks = max_blocks;
    if (is_e5m2) {
        bf16_to_fp8_vec8_k<true><<<static_cast<unsigned int>(blocks), threads, 0, st>>>(
            reinterpret_cast<const __nv_bfloat16*>(src_ptr),
            partial_amax_ptr,
            num_partial,
            reinterpret_cast<uint8_t*>(out_row_ptr),
            reinterpret_cast<float*>(scale_out_ptr),
            n_elems,
            eps,
            vec8_ok
        );
    } else {
        bf16_to_fp8_vec8_k<false><<<static_cast<unsigned int>(blocks), threads, 0, st>>>(
            reinterpret_cast<const __nv_bfloat16*>(src_ptr),
            partial_amax_ptr,
            num_partial,
            reinterpret_cast<uint8_t*>(out_row_ptr),
            reinterpret_cast<float*>(scale_out_ptr),
            n_elems,
            eps,
            vec8_ok
        );
    }
    return static_cast<int>(cudaGetLastError());
}

EXPORT_API int launch_fp8_quant_bf16(
    const void* src_ptr,
    void* out_row_ptr,
    void* out_t_ptr,
    void* scale_out_ptr,
    void* partial_amax_ptr,
    int max_partial,
    int R,
    int C,
    float eps,
    int is_e5m2,
    int sm_count,
    void* stream_ptr
) {
    if (R <= 0 || C <= 0) return 0;
    if (max_partial < 1) return -1;
    cudaStream_t st = reinterpret_cast<cudaStream_t>(stream_ptr);

    const int64_t n_elems = static_cast<int64_t>(R) * static_cast<int64_t>(C);
    const bool vec8_ok = ((reinterpret_cast<uintptr_t>(src_ptr) & 15u) == 0u);
    const int threads = 256;
    const int64_t work = vec8_ok ? ((n_elems + 7) >> 3) : n_elems;
    int64_t blocks = (work + threads - 1) / threads;
    if (blocks < 1) blocks = 1;
    if (blocks > max_partial) blocks = max_partial;
    const int num_partial = static_cast<int>(blocks);

    absmax_bf16_vec8_k<<<static_cast<unsigned int>(num_partial), threads, 0, st>>>(
        reinterpret_cast<const __nv_bfloat16*>(src_ptr),
        reinterpret_cast<float*>(partial_amax_ptr),
        n_elems,
        vec8_ok
    );
    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) return static_cast<int>(err);

    return _launch_bf16_to_fp8_pass(
        src_ptr,
        reinterpret_cast<const float*>(partial_amax_ptr),
        num_partial,
        out_row_ptr,
        out_t_ptr,
        scale_out_ptr,
        R,
        C,
        eps,
        is_e5m2 != 0,
        sm_count,
        st
    );
}

// ---------------------------------------------------------------------------
// 16. Persistent-Grid 1-Pass RMSNorm + RSTD + Partial-Amax -> FP8
//     Caches norm_weight in registers across rows; ZERO cudaMemsetAsync; ZERO atomicMax!
// ---------------------------------------------------------------------------
__global__ void rmsnorm_rstd_amax_bf16_hw_k(
    const uint4* __restrict__ x_v,
    const uint4* __restrict__ w_v,
    uint4* __restrict__ xn_v,
    float* __restrict__ rstd_out,
    float* __restrict__ partial_amax,
    int M,
    int K_vec,
    float norm_eps
) {
    __shared__ float sm[32];
    const int hw_id = threadIdx.x >> 4;
    const int lane = threadIdx.x & 15;
    uint4 w_reg = (lane < K_vec) ? w_v[lane] : make_uint4(0, 0, 0, 0);
    float local_max = 0.0f;
    const int row_stride = static_cast<int>(gridDim.x) * 8;

    for (int row = static_cast<int>(blockIdx.x) * 8 + hw_id; row < M; row += row_stride) {
        const uint4* x_row = x_v + static_cast<int64_t>(row) * K_vec;
        uint4* xn_row = xn_v + static_cast<int64_t>(row) * K_vec;
        uint4 xv = make_uint4(0, 0, 0, 0);
        float local_sq = 0.0f;
        if (lane < K_vec) {
            xv = x_row[lane];
            local_sq = uint4_bf16_sum_sq(xv);
        }
        float total_sq = half_warp_sum_all(local_sq);
        float rstd = rsqrtf(total_sq / static_cast<float>(K_vec << 3) + norm_eps);
        if (lane == 0) {
            rstd_out[row] = rstd;
        }
        if (lane < K_vec) {
            float xn[8];
            local_max = fmaxf(local_max, uint4_rmsnorm_apply(xv, w_reg, rstd, xn));
            xn_row[lane] = pack_f32x8_to_uint4_bf16(xn);
        }
    }
    float bmax = block_max(local_max, sm);
    if (threadIdx.x == 0) {
        partial_amax[blockIdx.x] = bmax;
    }
}

template <int MAX_VECS>
__global__ void rmsnorm_rstd_amax_bf16_warp_k(
    const uint4* __restrict__ x_v,
    const uint4* __restrict__ w_v,
    uint4* __restrict__ xn_v,
    float* __restrict__ rstd_out,
    float* __restrict__ partial_amax,
    int M,
    int K_vec,
    float norm_eps
) {
    __shared__ float sm[32];
    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    uint4 w_reg[MAX_VECS];
    #pragma unroll
    for (int i = 0; i < MAX_VECS; ++i) {
        int j = lane + i * 32;
        if (j < K_vec) w_reg[i] = w_v[j];
    }
    float local_max = 0.0f;
    const int row_stride = static_cast<int>(gridDim.x) * 4;

    for (int row = static_cast<int>(blockIdx.x) * 4 + warp_id; row < M; row += row_stride) {
        const uint4* x_row = x_v + static_cast<int64_t>(row) * K_vec;
        uint4* xn_row = xn_v + static_cast<int64_t>(row) * K_vec;
        uint4 xv[MAX_VECS];
        float local_sq = 0.0f;
        #pragma unroll
        for (int i = 0; i < MAX_VECS; ++i) {
            int j = lane + i * 32;
            if (j < K_vec) {
                xv[i] = x_row[j];
                local_sq += uint4_bf16_sum_sq(xv[i]);
            }
        }
        float total_sq = warp_sum_all(local_sq);
        float rstd = rsqrtf(total_sq / static_cast<float>(K_vec << 3) + norm_eps);
        if (lane == 0) {
            rstd_out[row] = rstd;
        }
        #pragma unroll
        for (int i = 0; i < MAX_VECS; ++i) {
            int j = lane + i * 32;
            if (j < K_vec) {
                float xn[8];
                local_max = fmaxf(local_max, uint4_rmsnorm_apply(xv[i], w_reg[i], rstd, xn));
                xn_row[j] = pack_f32x8_to_uint4_bf16(xn);
            }
        }
    }
    float bmax = block_max(local_max, sm);
    if (threadIdx.x == 0) {
        partial_amax[blockIdx.x] = bmax;
    }
}

template <int THREADS, int MAX_VECS>
__global__ void rmsnorm_rstd_amax_bf16_blk_k(
    const uint4* __restrict__ x_v,
    const uint4* __restrict__ w_v,
    uint4* __restrict__ xn_v,
    float* __restrict__ rstd_out,
    float* __restrict__ partial_amax,
    int M,
    int K_vec,
    float norm_eps
) {
    __shared__ float sm[32];
    const int tid = threadIdx.x;
    uint4 w_reg[MAX_VECS];
    #pragma unroll
    for (int i = 0; i < MAX_VECS; ++i) {
        int j = tid + i * THREADS;
        if (j < K_vec) w_reg[i] = w_v[j];
    }
    float local_max = 0.0f;
    const float inv_K = 1.0f / static_cast<float>(K_vec << 3);

    for (int row = static_cast<int>(blockIdx.x); row < M; row += static_cast<int>(gridDim.x)) {
        const uint4* x_row = x_v + static_cast<int64_t>(row) * K_vec;
        uint4* xn_row = xn_v + static_cast<int64_t>(row) * K_vec;
        uint4 xv[MAX_VECS];
        float local_sq = 0.0f;
        #pragma unroll
        for (int i = 0; i < MAX_VECS; ++i) {
            int j = tid + i * THREADS;
            if (j < K_vec) {
                xv[i] = x_row[j];
                local_sq += uint4_bf16_sum_sq(xv[i]);
            }
        }
        float total_sq = block_sum(local_sq, sm);
        float rstd = rsqrtf(total_sq * inv_K + norm_eps);
        if (tid == 0) {
            rstd_out[row] = rstd;
        }
        #pragma unroll
        for (int i = 0; i < MAX_VECS; ++i) {
            int j = tid + i * THREADS;
            if (j < K_vec) {
                float xn[8];
                local_max = fmaxf(local_max, uint4_rmsnorm_apply(xv[i], w_reg[i], rstd, xn));
                xn_row[j] = pack_f32x8_to_uint4_bf16(xn);
            }
        }
    }
    float bmax = block_max(local_max, sm);
    if (tid == 0) {
        partial_amax[blockIdx.x] = bmax;
    }
}

EXPORT_API int launch_rmsnorm_fp8_rstd_bf16(
    const void* x_ptr,
    const void* w_ptr,
    void* xn_tmp_ptr,
    void* out_fp8_ptr,
    void* scale_out_ptr,
    void* rstd_ptr,
    void* partial_amax_ptr,
    int max_partial,
    int M,
    int K,
    float norm_eps,
    float quant_eps,
    int sm_count,
    void* stream_ptr
) {
    if (M <= 0 || K <= 0) return 0;
    if ((K & 7) != 0 || K > 8192 || max_partial < 1) return -1;
    const bool aligned = ((reinterpret_cast<uintptr_t>(x_ptr) & 15u) == 0u)
        && ((reinterpret_cast<uintptr_t>(w_ptr) & 15u) == 0u)
        && ((reinterpret_cast<uintptr_t>(xn_tmp_ptr) & 15u) == 0u);
    if (!aligned) return -1;

    cudaStream_t st = reinterpret_cast<cudaStream_t>(stream_ptr);
    const int K_vec = K >> 3;
    const uint4* xv = reinterpret_cast<const uint4*>(x_ptr);
    const uint4* wv = reinterpret_cast<const uint4*>(w_ptr);
    uint4* xnv = reinterpret_cast<uint4*>(xn_tmp_ptr);
    float* rs = reinterpret_cast<float*>(rstd_ptr);
    float* pm = reinterpret_cast<float*>(partial_amax_ptr);
    int num_partial = 1;

    if (K_vec <= 16) {
        int units = (M + 7) >> 3;
        num_partial = (units < max_partial) ? units : max_partial;
        if (num_partial < 1) num_partial = 1;
        rmsnorm_rstd_amax_bf16_hw_k<<<static_cast<unsigned int>(num_partial), 128, 0, st>>>(
            xv, wv, xnv, rs, pm, M, K_vec, norm_eps
        );
    } else if (K_vec <= 32) {
        int units = (M + 3) >> 2;
        num_partial = (units < max_partial) ? units : max_partial;
        if (num_partial < 1) num_partial = 1;
        rmsnorm_rstd_amax_bf16_warp_k<1><<<static_cast<unsigned int>(num_partial), 128, 0, st>>>(
            xv, wv, xnv, rs, pm, M, K_vec, norm_eps
        );
    } else if (K_vec <= 64) {
        int units = (M + 3) >> 2;
        num_partial = (units < max_partial) ? units : max_partial;
        if (num_partial < 1) num_partial = 1;
        rmsnorm_rstd_amax_bf16_warp_k<2><<<static_cast<unsigned int>(num_partial), 128, 0, st>>>(
            xv, wv, xnv, rs, pm, M, K_vec, norm_eps
        );
    } else if (K_vec <= 96) {
        int units = (M + 3) >> 2;
        num_partial = (units < max_partial) ? units : max_partial;
        if (num_partial < 1) num_partial = 1;
        rmsnorm_rstd_amax_bf16_warp_k<3><<<static_cast<unsigned int>(num_partial), 128, 0, st>>>(
            xv, wv, xnv, rs, pm, M, K_vec, norm_eps
        );
    } else if (K_vec <= 256) {
        num_partial = (M < max_partial) ? M : max_partial;
        rmsnorm_rstd_amax_bf16_blk_k<128, 2><<<static_cast<unsigned int>(num_partial), 128, 0, st>>>(
            xv, wv, xnv, rs, pm, M, K_vec, norm_eps
        );
    } else if (K_vec <= 512) {
        num_partial = (M < max_partial) ? M : max_partial;
        rmsnorm_rstd_amax_bf16_blk_k<256, 2><<<static_cast<unsigned int>(num_partial), 256, 0, st>>>(
            xv, wv, xnv, rs, pm, M, K_vec, norm_eps
        );
    } else {
        num_partial = (M < max_partial) ? M : max_partial;
        rmsnorm_rstd_amax_bf16_blk_k<512, 2><<<static_cast<unsigned int>(num_partial), 512, 0, st>>>(
            xv, wv, xnv, rs, pm, M, K_vec, norm_eps
        );
    }
    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) return static_cast<int>(err);

    return _launch_bf16_to_fp8_pass(
        xn_tmp_ptr,
        pm,
        num_partial,
        out_fp8_ptr,
        nullptr,
        scale_out_ptr,
        M,
        K,
        quant_eps,
        false,
        sm_count,
        st
    );
}

// ---------------------------------------------------------------------------
// 17. Persistent-Grid 1-Pass SwiGLU + RMSNorm + RSTD + Partial-Amax -> FP8
//     Caches norm_weight in registers; ZERO cudaMemsetAsync; ZERO atomicMax; ZERO `h` saved!
// ---------------------------------------------------------------------------
template <int THREADS, int MAX_VECS>
__global__ void swiglu_rmsnorm_rstd_amax_bf16_k(
    const uint4* __restrict__ gate_v,
    const uint4* __restrict__ up_v,
    const uint4* __restrict__ w_v,
    uint4* __restrict__ hn_v,
    float* __restrict__ rstd_out,
    float* __restrict__ partial_amax,
    int M,
    int K_vec,
    float norm_eps
) {
    __shared__ float sm[32];
    const int tid = threadIdx.x;
    uint4 w_reg[MAX_VECS];
    #pragma unroll
    for (int i = 0; i < MAX_VECS; ++i) {
        int j = tid + i * THREADS;
        if (j < K_vec) w_reg[i] = w_v[j];
    }
    const float inv_K = 1.0f / static_cast<float>(K_vec << 3);
    float local_max = 0.0f;

    for (int row = static_cast<int>(blockIdx.x); row < M; row += static_cast<int>(gridDim.x)) {
        const uint4* g_row = gate_v + static_cast<int64_t>(row) * K_vec;
        const uint4* u_row = up_v + static_cast<int64_t>(row) * K_vec;
        uint4* hn_row = hn_v + static_cast<int64_t>(row) * K_vec;

        float h[MAX_VECS][8];
        float local_sq = 0.0f;
        #pragma unroll
        for (int i = 0; i < MAX_VECS; ++i) {
            int j = tid + i * THREADS;
            if (j < K_vec) {
                local_sq += uint4_swiglu_sq(g_row[j], u_row[j], h[i]);
            }
        }
        float total_sq = (THREADS == 32) ? warp_sum_all(local_sq) : block_sum(local_sq, sm);
        float rstd = rsqrtf(total_sq * inv_K + norm_eps);
        if (tid == 0) {
            rstd_out[row] = rstd;
        }
        #pragma unroll
        for (int i = 0; i < MAX_VECS; ++i) {
            int j = tid + i * THREADS;
            if (j < K_vec) {
                local_max = fmaxf(local_max, apply_rstd_w_inplace(h[i], w_reg[i], rstd));
                hn_row[j] = pack_f32x8_to_uint4_bf16(h[i]);
            }
        }
    }
    float bmax = (THREADS == 32) ? warp_max_all(local_max) : block_max(local_max, sm);
    if (tid == 0) {
        partial_amax[blockIdx.x] = bmax;
    }
}

EXPORT_API int launch_swiglu_rmsnorm_fp8_rstd_bf16(
    const void* gate_ptr,
    const void* up_ptr,
    const void* w_ptr,
    void* hn_tmp_ptr,
    void* out_fp8_ptr,
    void* scale_out_ptr,
    void* rstd_ptr,
    void* partial_amax_ptr,
    int max_partial,
    int M,
    int K,
    float norm_eps,
    float quant_eps,
    int sm_count,
    void* stream_ptr
) {
    if (M <= 0 || K <= 0) return 0;
    if ((K & 7) != 0 || K > 8192 || max_partial < 1) return -1;
    const bool aligned = ((reinterpret_cast<uintptr_t>(gate_ptr) & 15u) == 0u)
        && ((reinterpret_cast<uintptr_t>(up_ptr) & 15u) == 0u)
        && ((reinterpret_cast<uintptr_t>(w_ptr) & 15u) == 0u)
        && ((reinterpret_cast<uintptr_t>(hn_tmp_ptr) & 15u) == 0u);
    if (!aligned) return -1;

    cudaStream_t st = reinterpret_cast<cudaStream_t>(stream_ptr);
    const int K_vec = K >> 3;
    const uint4* gv = reinterpret_cast<const uint4*>(gate_ptr);
    const uint4* uv = reinterpret_cast<const uint4*>(up_ptr);
    const uint4* wv = reinterpret_cast<const uint4*>(w_ptr);
    uint4* hnv = reinterpret_cast<uint4*>(hn_tmp_ptr);
    float* rs = reinterpret_cast<float*>(rstd_ptr);
    float* pm = reinterpret_cast<float*>(partial_amax_ptr);
    const int num_partial = (M < max_partial) ? M : max_partial;
    const unsigned int grid = static_cast<unsigned int>(num_partial);

    if (K_vec <= 32) {
        swiglu_rmsnorm_rstd_amax_bf16_k<32, 1><<<grid, 32, 0, st>>>(gv, uv, wv, hnv, rs, pm, M, K_vec, norm_eps);
    } else if (K_vec <= 64) {
        swiglu_rmsnorm_rstd_amax_bf16_k<64, 1><<<grid, 64, 0, st>>>(gv, uv, wv, hnv, rs, pm, M, K_vec, norm_eps);
    } else if (K_vec <= 128) {
        swiglu_rmsnorm_rstd_amax_bf16_k<128, 1><<<grid, 128, 0, st>>>(gv, uv, wv, hnv, rs, pm, M, K_vec, norm_eps);
    } else if (K_vec <= 256) {
        swiglu_rmsnorm_rstd_amax_bf16_k<256, 1><<<grid, 256, 0, st>>>(gv, uv, wv, hnv, rs, pm, M, K_vec, norm_eps);
    } else if (K_vec <= 512) {
        swiglu_rmsnorm_rstd_amax_bf16_k<256, 2><<<grid, 256, 0, st>>>(gv, uv, wv, hnv, rs, pm, M, K_vec, norm_eps);
    } else {
        swiglu_rmsnorm_rstd_amax_bf16_k<512, 2><<<grid, 512, 0, st>>>(gv, uv, wv, hnv, rs, pm, M, K_vec, norm_eps);
    }
    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) return static_cast<int>(err);

    return _launch_bf16_to_fp8_pass(
        hn_tmp_ptr,
        pm,
        num_partial,
        out_fp8_ptr,
        nullptr,
        scale_out_ptr,
        M,
        K,
        quant_eps,
        false,
        sm_count,
        st
    );
}
