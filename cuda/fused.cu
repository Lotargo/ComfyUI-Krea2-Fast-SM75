// SM75 register-resident CUDA kernels for the Krea 2 W4A4 and INT8 ConvRot pipelines.
// Exact Regular Hadamard H4^4 (256-point), zero dynamic shared memory, 100% SM75 occupancy.
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <stdint.h>
#include <math.h>

#ifdef _WIN32
#define KREA2_FAST_EXPORT __declspec(dllexport)
#else
#define KREA2_FAST_EXPORT __attribute__((visibility("default")))
#endif

struct alignas(16) Half8 {
    __half2 v[4];
};

__device__ __forceinline__ __half silu_half(__half x) {
    float a = __half2float(x);
    return __float2half_rn(a / (1.0f + expf(-a)));
}

__device__ __forceinline__ float silu_exact(float a) {
    return a / (1.0f + expf(-a));
}

__device__ __forceinline__ float radix4(float x, float a, float b, float c) {
    return ((x + a) + b) - c;
}

// Exact Regular Hadamard H4^4 (256-point) on contiguous lane*8 + [0..7] layout.
// Bits (0,1) = local i&3; bits (2,3) = local bit2 (i^4) + lane bit0 (shfl xor 1);
// Bits (4,5) = lane bits (1,2) (xor 2, 4, 6); bits (6,7) = lane bits (3,4) (xor 8, 16, 24).
__device__ __forceinline__ void h256_warp(float v[8]) {
    {
        float x0 = v[0], x1 = v[1], x2 = v[2], x3 = v[3];
        v[0] = radix4(x0, x1, x2, x3);
        v[1] = radix4(x1, x0, x3, x2);
        v[2] = radix4(x2, x3, x0, x1);
        v[3] = radix4(x3, x2, x1, x0);
        float x4 = v[4], x5 = v[5], x6 = v[6], x7 = v[7];
        v[4] = radix4(x4, x5, x6, x7);
        v[5] = radix4(x5, x4, x7, x6);
        v[6] = radix4(x6, x7, x4, x5);
        v[7] = radix4(x7, x6, x5, x4);
    }
    {
        float s[8];
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            float x = v[i];
            float a = v[i ^ 4];
            s[i] = radix4(
                x, a,
                __shfl_xor_sync(0xffffffff, x, 1),
                __shfl_xor_sync(0xffffffff, a, 1)
            );
        }
        #pragma unroll
        for (int i = 0; i < 8; ++i) v[i] = s[i];
    }
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        float x = v[i];
        v[i] = radix4(
            x,
            __shfl_xor_sync(0xffffffff, x, 2),
            __shfl_xor_sync(0xffffffff, x, 4),
            __shfl_xor_sync(0xffffffff, x, 6)
        );
    }
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        float x = v[i];
        v[i] = radix4(
            x,
            __shfl_xor_sync(0xffffffff, x, 8),
            __shfl_xor_sync(0xffffffff, x, 16),
            __shfl_xor_sync(0xffffffff, x, 24)
        );
    }
}

__global__ void silu_mul_vec_kernel(
    const Half8* __restrict__ gate,
    const Half8* __restrict__ up,
    Half8* __restrict__ out,
    int64_t vec_count
) {
    int64_t idx = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= vec_count) return;
    Half8 g = gate[idx];
    Half8 u = up[idx];
    Half8 y;
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        float2 gf = __half22float2(g.v[j]);
        float2 uf = __half22float2(u.v[j]);
        __half h0 = __hmul(__float2half_rn(silu_exact(gf.x)), __float2half_rn(uf.x));
        __half h1 = __hmul(__float2half_rn(silu_exact(gf.y)), __float2half_rn(uf.y));
        y.v[j] = __halves2half2(h0, h1);
    }
    out[idx] = y;
}

__global__ void silu_mul_scalar_kernel(
    const __half* __restrict__ gate,
    const __half* __restrict__ up,
    __half* __restrict__ out,
    int64_t count
) {
    int64_t index = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (index < count) out[index] = __hmul(silu_half(gate[index]), up[index]);
}

// Register-resident K=16384 H256 + rowwise quant (INT4 or INT8), optional fused SwiGLU.
// 512 threads (16 warps), 4 groups/warp -> 16 __half2 registers/thread, 0 dynamic SMEM.
template <bool SWIGLU, bool OUT_INT8>
__global__ void __launch_bounds__(512, 2)
reg_rotate_quant_k16384_kernel(
    const Half8* __restrict__ input,
    const Half8* __restrict__ up,
    void* __restrict__ output,
    float* __restrict__ scale_out
) {
    constexpr int K = 16384;
    constexpr int GROUPS_PER_WARP = 4;
    __shared__ float warp_max[16];
    __shared__ float inv_scale_s;

    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int64_t row_vec = int64_t(blockIdx.x) * (K / 8);

    Half8 reg_rot[GROUPS_PER_WARP];
    float local_max = 0.0f;

    #pragma unroll
    for (int g = 0; g < GROUPS_PER_WARP; ++g) {
        const int group = warp + g * 16;
        const int64_t idx = row_vec + group * 32 + lane;
        Half8 x = input[idx];
        float v[8];
        if constexpr (SWIGLU) {
            Half8 u = up[idx];
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                float2 xf = __half22float2(x.v[j]);
                float2 uf = __half22float2(u.v[j]);
                __half h0 = __hmul(__float2half_rn(silu_exact(xf.x)), __float2half_rn(uf.x));
                __half h1 = __hmul(__float2half_rn(silu_exact(xf.y)), __float2half_rn(uf.y));
                v[2 * j]     = __half2float(h0);
                v[2 * j + 1] = __half2float(h1);
            }
        } else {
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                float2 xf = __half22float2(x.v[j]);
                v[2 * j]     = xf.x;
                v[2 * j + 1] = xf.y;
            }
        }
        h256_warp(v);
        Half8 r;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            __half ha = __float2half_rn(v[2 * j] * 0.0625f);
            __half hb = __float2half_rn(v[2 * j + 1] * 0.0625f);
            r.v[j] = __halves2half2(ha, hb);
            local_max = fmaxf(local_max, fabsf(__half2float(ha)));
            local_max = fmaxf(local_max, fabsf(__half2float(hb)));
        }
        reg_rot[g] = r;
    }

    #pragma unroll
    for (int d = 16; d > 0; d >>= 1)
        local_max = fmaxf(local_max, __shfl_down_sync(0xffffffff, local_max, d));
    if (lane == 0) warp_max[warp] = local_max;
    __syncthreads();

    if (warp == 0) {
        float m = (lane < 16) ? warp_max[lane] : 0.0f;
        #pragma unroll
        for (int d = 8; d > 0; d >>= 1)
            m = fmaxf(m, __shfl_down_sync(0xffffffff, m, d));
        if (lane == 0) {
            float sc = OUT_INT8
                ? fmaxf(fminf(m, 65504.0f) * (1.0f / 127.0f), 1.0e-10f)
                : fmaxf(fminf(m, 65504.0f) * (1.0f / 7.0f), 1.0e-10f);
            scale_out[blockIdx.x] = sc;
            inv_scale_s = 1.0f / sc;
        }
    }
    __syncthreads();

    const float inv = inv_scale_s;
    if constexpr (OUT_INT8) {
        uint2* out_ptr = reinterpret_cast<uint2*>(output) + row_vec;
        #pragma unroll
        for (int g = 0; g < GROUPS_PER_WARP; ++g) {
            const int group = warp + g * 16;
            const Half8 r = reg_rot[g];
            uint32_t w0 = 0, w1 = 0;
            #pragma unroll
            for (int j = 0; j < 2; ++j) {
                float2 f = __half22float2(r.v[j]);
                int q0 = max(-127, min(127, __float2int_rn(f.x * inv)));
                int q1 = max(-127, min(127, __float2int_rn(f.y * inv)));
                w0 |= (uint32_t(q0) & 0xffu) << (16 * j);
                w0 |= (uint32_t(q1) & 0xffu) << (16 * j + 8);
            }
            #pragma unroll
            for (int j = 0; j < 2; ++j) {
                float2 f = __half22float2(r.v[j + 2]);
                int q0 = max(-127, min(127, __float2int_rn(f.x * inv)));
                int q1 = max(-127, min(127, __float2int_rn(f.y * inv)));
                w1 |= (uint32_t(q0) & 0xffu) << (16 * j);
                w1 |= (uint32_t(q1) & 0xffu) << (16 * j + 8);
            }
            out_ptr[group * 32 + lane] = make_uint2(w0, w1);
        }
    } else {
        uint32_t* out_ptr = reinterpret_cast<uint32_t*>(output) + row_vec;
        #pragma unroll
        for (int g = 0; g < GROUPS_PER_WARP; ++g) {
            const int group = warp + g * 16;
            const Half8 r = reg_rot[g];
            uint32_t packed = 0;
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                float2 f = __half22float2(r.v[j]);
                int q0 = max(-7, min(7, __float2int_rn(f.x * inv)));
                int q1 = max(-7, min(7, __float2int_rn(f.y * inv)));
                packed |= (uint32_t(q0) & 15u) << (8 * j);
                packed |= (uint32_t(q1) & 15u) << (8 * j + 4);
            }
            out_ptr[group * 32 + lane] = packed;
        }
    }
}

// Register-resident K=6144 H256 + rowwise INT8 quant.
// 256 threads (8 warps), 3 groups/warp -> 12 __half2 registers/thread, 0 dynamic SMEM.
__global__ void __launch_bounds__(256, 4)
reg_rotate_quant_k6144_int8_kernel(
    const Half8* __restrict__ input,
    uint2* __restrict__ output,
    float* __restrict__ scale_out
) {
    constexpr int K = 6144;
    constexpr int GROUPS_PER_WARP = 3;
    __shared__ float warp_max[8];
    __shared__ float inv_scale_s;

    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int64_t row_vec = int64_t(blockIdx.x) * (K / 8);

    Half8 reg_rot[GROUPS_PER_WARP];
    float local_max = 0.0f;

    #pragma unroll
    for (int g = 0; g < GROUPS_PER_WARP; ++g) {
        const int group = warp + g * 8;
        Half8 x = input[row_vec + group * 32 + lane];
        float v[8];
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            float2 f = __half22float2(x.v[j]);
            v[2 * j] = f.x;
            v[2 * j + 1] = f.y;
        }
        h256_warp(v);
        Half8 r;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            __half ha = __float2half_rn(v[2 * j] * 0.0625f);
            __half hb = __float2half_rn(v[2 * j + 1] * 0.0625f);
            r.v[j] = __halves2half2(ha, hb);
            local_max = fmaxf(local_max, fabsf(__half2float(ha)));
            local_max = fmaxf(local_max, fabsf(__half2float(hb)));
        }
        reg_rot[g] = r;
    }

    #pragma unroll
    for (int d = 16; d > 0; d >>= 1)
        local_max = fmaxf(local_max, __shfl_down_sync(0xffffffff, local_max, d));
    if (lane == 0) warp_max[warp] = local_max;
    __syncthreads();

    if (warp == 0) {
        float m = (lane < 8) ? warp_max[lane] : 0.0f;
        #pragma unroll
        for (int d = 4; d > 0; d >>= 1)
            m = fmaxf(m, __shfl_down_sync(0xffffffff, m, d));
        if (lane == 0) {
            float sc = fmaxf(fminf(m, 65504.0f) * (1.0f / 127.0f), 1.0e-10f);
            scale_out[blockIdx.x] = sc;
            inv_scale_s = 1.0f / sc;
        }
    }
    __syncthreads();

    const float inv = inv_scale_s;
    uint2* out_ptr = output + row_vec;
    #pragma unroll
    for (int g = 0; g < GROUPS_PER_WARP; ++g) {
        const int group = warp + g * 8;
        const Half8 r = reg_rot[g];
        uint32_t w0 = 0, w1 = 0;
        #pragma unroll
        for (int j = 0; j < 2; ++j) {
            float2 f = __half22float2(r.v[j]);
            int q0 = max(-127, min(127, __float2int_rn(f.x * inv)));
            int q1 = max(-127, min(127, __float2int_rn(f.y * inv)));
            w0 |= (uint32_t(q0) & 0xffu) << (16 * j);
            w0 |= (uint32_t(q1) & 0xffu) << (16 * j + 8);
        }
        #pragma unroll
        for (int j = 0; j < 2; ++j) {
            float2 f = __half22float2(r.v[j + 2]);
            int q0 = max(-127, min(127, __float2int_rn(f.x * inv)));
            int q1 = max(-127, min(127, __float2int_rn(f.y * inv)));
            w1 |= (uint32_t(q0) & 0xffu) << (16 * j);
            w1 |= (uint32_t(q1) & 0xffu) << (16 * j + 8);
        }
        out_ptr[group * 32 + lane] = make_uint2(w0, w1);
    }
}

extern "C" {

KREA2_FAST_EXPORT int fused_silu_mul(
    const void* gate, const void* up, void* out, int64_t count, void* stream) {
    if (count <= 0) return 0;
    cudaStream_t s = static_cast<cudaStream_t>(stream);
    bool aligned16 = (reinterpret_cast<uintptr_t>(gate) % 16 == 0)
                  && (reinterpret_cast<uintptr_t>(up) % 16 == 0)
                  && (reinterpret_cast<uintptr_t>(out) % 16 == 0);
    if ((count & 7) == 0 && aligned16) {
        int64_t vecs = count >> 3;
        silu_mul_vec_kernel<<<(vecs + 255) / 256, 256, 0, s>>>(
            static_cast<const Half8*>(gate), static_cast<const Half8*>(up),
            static_cast<Half8*>(out), vecs);
    } else {
        silu_mul_scalar_kernel<<<(count + 255) / 256, 256, 0, s>>>(
            static_cast<const __half*>(gate), static_cast<const __half*>(up),
            static_cast<__half*>(out), count);
    }
    return int(cudaPeekAtLastError());
}

KREA2_FAST_EXPORT int fused_rotate_quant(
    const void* x, const void* up, void* q, void* scale, int M, int K, void* stream) {
    if (M <= 0 || K != 16384) return int(cudaErrorInvalidValue);
    cudaStream_t s = static_cast<cudaStream_t>(stream);
    if (up) {
        reg_rotate_quant_k16384_kernel<true, false><<<M, 512, 0, s>>>(
            static_cast<const Half8*>(x), static_cast<const Half8*>(up),
            q, static_cast<float*>(scale));
    } else {
        reg_rotate_quant_k16384_kernel<false, false><<<M, 512, 0, s>>>(
            static_cast<const Half8*>(x), nullptr,
            q, static_cast<float*>(scale));
    }
    return int(cudaPeekAtLastError());
}

KREA2_FAST_EXPORT int fused_rotate_quant_int8(
    const void* x, const void* up, void* q, void* scale, int M, int K, void* stream) {
    if (M <= 0) return int(cudaErrorInvalidValue);
    cudaStream_t s = static_cast<cudaStream_t>(stream);
    if (K == 16384) {
        if (up) {
            reg_rotate_quant_k16384_kernel<true, true><<<M, 512, 0, s>>>(
                static_cast<const Half8*>(x), static_cast<const Half8*>(up),
                q, static_cast<float*>(scale));
        } else {
            reg_rotate_quant_k16384_kernel<false, true><<<M, 512, 0, s>>>(
                static_cast<const Half8*>(x), nullptr,
                q, static_cast<float*>(scale));
        }
        return int(cudaPeekAtLastError());
    }
    if (K == 6144 && up == nullptr) {
        reg_rotate_quant_k6144_int8_kernel<<<M, 256, 0, s>>>(
            static_cast<const Half8*>(x), static_cast<uint2*>(q),
            static_cast<float*>(scale));
        return int(cudaPeekAtLastError());
    }
    return int(cudaErrorInvalidValue);
}

}
