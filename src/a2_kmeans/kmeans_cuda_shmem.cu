#include "kmeans_cuda_common.cuh"

namespace {

// Mỗi block giữ riêng tổng tọa độ và số điểm của từng cụm.
__global__ void assign_and_accumulate_shared(const float* points, const float* centroids,
                                             int point_count, int dimensions, int clusters,
                                             double* sums, int* counts) {
    const std::size_t coordinate_count = static_cast<std::size_t>(clusters) * dimensions;
    // Đặt mảng double ở đầu vùng nhớ để cả hai mảng đều đúng căn chỉnh.
    extern __shared__ double block_sums[];
    int* block_counts = reinterpret_cast<int*>(block_sums + coordinate_count);

    // Chia việc đặt 0 cho toàn block, kể cả các luồng không có điểm đầu vào.
    const std::size_t thread = threadIdx.x;
    for (std::size_t i = thread; i < coordinate_count; i += blockDim.x) {
        block_sums[i] = 0.0;
    }
    for (std::size_t i = thread; i < static_cast<std::size_t>(clusters); i += blockDim.x) {
        block_counts[i] = 0;
    }
    __syncthreads();  // Bảo đảm tổng và bộ đếm đã được đặt 0 trước khi cộng dồn.

    const std::size_t first_point = static_cast<std::size_t>(blockIdx.x) * blockDim.x + thread;
    const std::size_t stride = static_cast<std::size_t>(gridDim.x) * blockDim.x;
    for (std::size_t i = first_point; i < static_cast<std::size_t>(point_count); i += stride) {
        const float* point = points + i * dimensions;
        const int cluster = kmeans_cuda::nearest_cluster(point, centroids, dimensions, clusters);
        atomicAdd(block_counts + cluster, 1);
        double* cluster_sums = block_sums + static_cast<std::size_t>(cluster) * dimensions;
        for (int dim = 0; dim < dimensions; ++dim) {
            atomicAdd(cluster_sums + dim, static_cast<double>(point[dim]));
        }
    }
    __syncthreads();  // Block cuối cũng phải đợi mọi luồng kết thúc pha cộng dồn.

    // Mỗi tổng cục bộ chỉ được một luồng gộp lên Global Memory. Bỏ qua cụm rỗng trong block.
    for (std::size_t i = thread; i < coordinate_count; i += blockDim.x) {
        if (block_counts[i / dimensions] > 0) {
            atomicAdd(sums + i, block_sums[i]);
        }
    }
    for (std::size_t i = thread; i < static_cast<std::size_t>(clusters); i += blockDim.x) {
        if (block_counts[i] > 0) {
            atomicAdd(counts + i, block_counts[i]);
        }
    }
}

void launch_shared_assignment(kmeans_cuda::AssignmentLaunch launch, const Dataset& ds, int K,
                              const float* points, const float* centroids, double* sums, int* counts) {
    assign_and_accumulate_shared<<<launch.blocks, launch.threads, launch.shared_bytes>>>(
        points, centroids, ds.N, ds.D, K, sums, counts);
}

}  // namespace

KMeansResult run_kmeans_cuda_shmem(const Dataset& ds, const KMeansConfig& cfg) {
    return kmeans_cuda::run_lloyd(ds, cfg, true, launch_shared_assignment);
}
