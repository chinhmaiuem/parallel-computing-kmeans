#include "dot.hpp"

#include <algorithm>
#include <cstddef>
#include <stdexcept>
#include <vector>

#include <cuda_runtime.h>

namespace {

/**
 * @brief CUDA kernel tính tích vô hướng theo thiết kế PCAM:
 *   1. Grid-Stride Loop tích lũy bằng double trên thanh ghi (Coalesced Memory Access).
 *   2. Shared Memory Tree Reduction nội khối (độ sâu O(log2(blockDim.x))).
 *   3. Mỗi block ghi đúng 1 tổng cục bộ ra partial_sums[blockIdx.x] (không race condition).
 */
__global__ void dot_product_kernel(const float* __restrict__ a,
                                   const float* __restrict__ b,
                                   double* __restrict__ partial_sums,
                                   std::size_t n) {
    extern __shared__ double sdata[];

    const unsigned int tid = threadIdx.x;
    std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + tid;
    const std::size_t stride = static_cast<std::size_t>(blockDim.x) * gridDim.x;

    // Gộp cấp Thread (Grid-Stride Loop) vào thanh ghi double
    double local_sum = 0.0;
    for (; idx < n; idx += stride) {
        local_sum += static_cast<double>(a[idx]) * static_cast<double>(b[idx]);
    }

    sdata[tid] = local_sum;
    __syncthreads();

    // Gộp cấp Block bằng cây nhị phân trên Shared Memory (yêu cầu blockDim.x là lũy thừa của 2)
    for (unsigned int s = blockDim.x >> 1; s > 0; s >>= 1) {
        if (tid < s) {
            sdata[tid] += sdata[tid + s];
        }
        __syncthreads();
    }

    // Chỉ thread 0 của mỗi block ghi kết quả block ra Global Memory
    if (tid == 0) {
        partial_sums[blockIdx.x] = sdata[0];
    }
}

bool is_power_of_two(int x) {
    return x > 0 && (x & (x - 1)) == 0;
}

}  // namespace

DotResult dot_product_cuda(const std::vector<float>& a,
                           const std::vector<float>& b,
                           int block_size) {
    if (a.size() != b.size()) {
        throw std::invalid_argument("dot_product_cuda: kich thuoc 2 vector khong khop");
    }
    if (!is_power_of_two(block_size) || block_size < 32 || block_size > 1024) {
        throw std::invalid_argument(
            "dot_product_cuda: block_size phai la luy thua cua 2 trong [32, 1024]");
    }

    DotResult res;
    const std::size_t n = a.size();
    if (n == 0) {
        return res;
    }

    // Xác định số SM thực tế của GPU (ví dụ Tesla T4 có 40 SM) để chọn grid_size tối ưu
    int device_id = 0;
    int sm_count = 40;
    CUDA_CHECK(cudaGetDevice(&device_id));
    CUDA_CHECK(cudaDeviceGetAttribute(&sm_count, cudaDevAttrMultiProcessorCount, device_id));

    const std::size_t needed_blocks = (n + static_cast<std::size_t>(block_size) - 1) /
                                      static_cast<std::size_t>(block_size);
    const std::size_t max_blocks = static_cast<std::size_t>(sm_count) * 8;
    const int grid_size = static_cast<int>(std::max<std::size_t>(
        1, std::min(needed_blocks, max_blocks)));

    const std::size_t vec_bytes = n * sizeof(float);
    const std::size_t partial_bytes = static_cast<std::size_t>(grid_size) * sizeof(double);
    const std::size_t shmem_bytes = static_cast<std::size_t>(block_size) * sizeof(double);

    float* d_a = nullptr;
    float* d_b = nullptr;
    double* d_partial = nullptr;

    CUDA_CHECK(cudaMalloc(&d_a, vec_bytes));
    CUDA_CHECK(cudaMalloc(&d_b, vec_bytes));
    CUDA_CHECK(cudaMalloc(&d_partial, partial_bytes));

    GpuTimer h2d_timer;
    GpuTimer compute_timer;
    GpuTimer d2h_timer;

    // 1. Truyền dữ liệu Host -> Device (H2D)
    h2d_timer.start();
    CUDA_CHECK(cudaMemcpy(d_a, a.data(), vec_bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_b, b.data(), vec_bytes, cudaMemcpyHostToDevice));
    h2d_timer.stop();
    res.timing.h2d_ms = h2d_timer.elapsed_ms();

    // 2. Thực thi Kernel tính toán thuần (Kernel Compute)
    compute_timer.start();
    dot_product_kernel<<<grid_size, block_size, shmem_bytes>>>(d_a, d_b, d_partial, n);
    CUDA_CHECK(cudaGetLastError());
    compute_timer.stop();
    res.timing.compute_ms = compute_timer.elapsed_ms();

    // 3. Truyền kết quả cục bộ các block Device -> Host (D2H)
    std::vector<double> h_partial(static_cast<std::size_t>(grid_size), 0.0);
    d2h_timer.start();
    CUDA_CHECK(cudaMemcpy(h_partial.data(), d_partial, partial_bytes, cudaMemcpyDeviceToHost));
    d2h_timer.stop();
    res.timing.d2h_ms = d2h_timer.elapsed_ms();

    // Cộng gộp cuối cùng trên Host (chỉ ~320 phần tử double)
    double total = 0.0;
    for (double v : h_partial) {
        total += v;
    }
    res.value = total;

    // Giải phóng toàn bộ tài nguyên GPU
    CUDA_CHECK(cudaFree(d_partial));
    CUDA_CHECK(cudaFree(d_b));
    CUDA_CHECK(cudaFree(d_a));

    return res;
}
