// SM75 CUDA kernels for the Krea 2 W4A4 pipeline.
// Regular Hadamard H4^4, FP32 butterfly and FP16 output rounding.
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <stdint.h>
#include <math.h>

#ifdef _WIN32
#define KREA2_FAST_EXPORT __declspec(dllexport)
#else
#define KREA2_FAST_EXPORT __attribute__((visibility("default")))
#endif

__device__ __forceinline__ __half silu_half(__half x) {
    float a = __half2float(x);
    return __float2half_rn(a / (1.0f + expf(-a)));
}

__global__ void silu_mul_kernel(const __half* gate, const __half* up, __half* out, int64_t count) {
    int64_t index = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (index < count) out[index] = __hmul(silu_half(gate[index]), up[index]);
}

__device__ __forceinline__ float radix4(float x, float a, float b, float c) {
    return ((x + a) + b) - c;
}

template <bool SWIGLU, int THREADS>
__global__ void rotate_quant_kernel(const __half* input, const __half* up,
                                   uint8_t* output, float* scale, int K) {
    extern __shared__ __half rotated[];
    __shared__ float warp_max[THREADS / 32];
    __shared__ float row_scale;
    int lane = threadIdx.x & 31;
    int warp = threadIdx.x >> 5;
    int64_t offset = int64_t(blockIdx.x) * K;
    float maximum = 0.0f;
    // Each warp computes a 256-element block, with eight values per lane.
    for (int group = warp; group < K / 256; group += THREADS / 32) {
        float values[8];
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            int64_t idx = offset + group * 256 + i * 32 + lane;
            __half value = input[idx];
            if constexpr (SWIGLU) value = __hmul(silu_half(value), up[idx]);
            values[i] = __half2float(value);
        }
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const float v = values[i];
            values[i] = radix4(v, __shfl_xor_sync(0xffffffff, v, 1),
                __shfl_xor_sync(0xffffffff, v, 2), __shfl_xor_sync(0xffffffff, v, 3));
        }
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const float v = values[i];
            values[i] = radix4(v, __shfl_xor_sync(0xffffffff, v, 4),
                __shfl_xor_sync(0xffffffff, v, 8), __shfl_xor_sync(0xffffffff, v, 12));
        }
        float stage[8];
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const float v = values[i];
            const float other = values[i ^ 1];
            stage[i] = radix4(v, __shfl_xor_sync(0xffffffff, v, 16),
                other, __shfl_xor_sync(0xffffffff, other, 16));
        }
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            __half result = __float2half_rn(radix4(stage[i], stage[i ^ 2],
                stage[i ^ 4], stage[i ^ 6]) * 0.0625f);
            rotated[group * 256 + i * 32 + lane] = result;
            maximum = fmaxf(maximum, fabsf(__half2float(result)));
        }
    }
    #pragma unroll
    for (int delta = 16; delta > 0; delta >>= 1)
        maximum = fmaxf(maximum, __shfl_down_sync(0xffffffff, maximum, delta));
    if (lane == 0) warp_max[warp] = maximum;
    __syncthreads();
    if (threadIdx.x == 0) {
        maximum = 0.f;
        for (int i = 0; i < THREADS / 32; ++i) maximum = fmaxf(maximum, warp_max[i]);
        row_scale = fmaxf(fminf(maximum, 65504.f) * (1.0f / 7.0f), 1.0e-10f);
        scale[blockIdx.x] = row_scale;
    }
    __syncthreads();
    float inverse = 1.0f / row_scale;
    auto* out = reinterpret_cast<uint32_t*>(output + offset / 2);
    for (int word = threadIdx.x; word < K / 8; word += THREADS) {
        uint32_t packed = 0;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int v = max(-7, min(7, __float2int_rn(__half2float(rotated[word * 8 + i]) * inverse)));
            packed |= (uint32_t(v) & 15u) << (4 * i);
        }
        out[word] = packed;
    }
}

extern "C" KREA2_FAST_EXPORT int fused_silu_mul(
    const void* gate, const void* up, void* out, int64_t count, void* stream) {
    if (count <= 0) return 0;
    silu_mul_kernel<<<(count + 255) / 256, 256, 0, static_cast<cudaStream_t>(stream)>>>(
        static_cast<const __half*>(gate), static_cast<const __half*>(up), static_cast<__half*>(out), count);
    return int(cudaPeekAtLastError());
}

extern "C" KREA2_FAST_EXPORT int fused_rotate_quant(
    const void* x, const void* up, void* q, void* scale, int M, int K, void* stream) {
    if (M <= 0 || K != 16384) return int(cudaErrorInvalidValue);
    constexpr int threads = 256;
    size_t smem = K * sizeof(__half);
    if (up) rotate_quant_kernel<true, threads><<<M, threads, smem, static_cast<cudaStream_t>(stream)>>>(
        static_cast<const __half*>(x), static_cast<const __half*>(up),
        static_cast<uint8_t*>(q), static_cast<float*>(scale), K);
    else rotate_quant_kernel<false, threads><<<M, threads, smem, static_cast<cudaStream_t>(stream)>>>(
        static_cast<const __half*>(x), nullptr,
        static_cast<uint8_t*>(q), static_cast<float*>(scale), K);
    return int(cudaPeekAtLastError());
}
