#include "kmeans.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <stdexcept>

#include <math_constants.h>

namespace {

// Bộ đệm giữ quyền sở hữu vùng nhớ GPU trong suốt một lần chạy K-means.
template <typename T>
class DeviceBuffer {
public:
    explicit DeviceBuffer(std::size_t count) : bytes_(count * sizeof(T)) {
        CUDA_CHECK(cudaMalloc(&data_, bytes_));
    }

    ~DeviceBuffer() { cudaFree(data_); }

    DeviceBuffer(const DeviceBuffer&) = delete;
    DeviceBuffer& operator=(const DeviceBuffer&) = delete;

    T* data() const { return data_; }
    std::size_t bytes() const { return bytes_; }

private:
    T* data_ = nullptr;
    std::size_t bytes_;
};

int grid_size_for(std::size_t items, int block_size, int max_grid_size) {
    const auto threads = static_cast<std::size_t>(block_size);
    const std::size_t blocks = 1 + (items - 1) / threads;  // Làm tròn lên và tránh tràn số.
    return static_cast<int>(std::min(blocks, static_cast<std::size_t>(max_grid_size)));
}

// Mỗi luồng duyệt các điểm theo bước nhảy của grid và đọc chung bộ tâm hiện tại.
// Trong vòng lặp Lloyd, cộng dồn theo cụm. Sau vòng cuối, chỉ ghi nhãn cho từng điểm.
template <bool accumulate>
__global__ void assign_points(const float* points, const float* centroids,
                              int point_count, int dimensions, int clusters,
                              double* sums, int* counts, int* labels) {
    const std::size_t first_point = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const std::size_t stride = static_cast<std::size_t>(gridDim.x) * blockDim.x;
    for (std::size_t index = first_point; index < static_cast<std::size_t>(point_count);
         index += stride) {
        const float* point = points + index * dimensions;
        double best_distance_sq = CUDART_INF;
        int best_cluster = 0;
        for (int cluster = 0; cluster < clusters; ++cluster) {
            const float* center = centroids + static_cast<std::size_t>(cluster) * dimensions;
            double distance_sq = 0.0;
            for (int dim = 0; dim < dimensions; ++dim) {
                const double diff = static_cast<double>(point[dim]) - center[dim];
                distance_sq += diff * diff;
            }
            // Duyệt theo chỉ số tăng dần và chỉ thay nhãn khi tìm được khoảng cách nhỏ hơn.
            if (distance_sq < best_distance_sq) {
                best_distance_sq = distance_sq;
                best_cluster = cluster;
            }
        }

        if constexpr (accumulate) {
            // Nhiều luồng có thể chọn cùng cụm, nên cả bộ đếm và tổng đều cần atomicAdd.
            atomicAdd(counts + best_cluster, 1);
            double* cluster_sums = sums + static_cast<std::size_t>(best_cluster) * dimensions;
            for (int dim = 0; dim < dimensions; ++dim) {
                atomicAdd(cluster_sums + dim, static_cast<double>(point[dim]));
            }
        } else {
            labels[index] = best_cluster;  // Mỗi phần tử nhãn do đúng một luồng ghi.
        }
    }
}

// Mỗi luồng cập nhật các tọa độ riêng của tâm. Độ dịch chuyển được cộng vào một tổng chung.
__global__ void update_centroids(float* centroids, const double* sums, const int* counts,
                                 int dimensions, std::size_t coordinates, double* shift_sq) {
    const std::size_t first_coord = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const std::size_t stride = static_cast<std::size_t>(gridDim.x) * blockDim.x;
    for (std::size_t index = first_coord; index < coordinates; index += stride) {
        const int count = counts[index / dimensions];  // Các tọa độ cùng cụm dùng chung bộ đếm.
        if (count == 0) {
            continue;  // Cụm rỗng giữ nguyên tâm, nên độ dịch chuyển bằng 0.
        }

        const double inv_count = 1.0 / static_cast<double>(count);
        const float new_value = static_cast<float>(sums[index] * inv_count);
        const double diff = static_cast<double>(new_value) - centroids[index];
        centroids[index] = new_value;
        atomicAdd(shift_sq, diff * diff);
    }
}

}  // namespace

KMeansResult run_kmeans_cuda_atomic(const Dataset& ds, const KMeansConfig& cfg) {
    if (cfg.max_iters < 1 || !std::isfinite(cfg.tol) || cfg.tol < 0.0f || cfg.block_size < 1) {
        throw std::invalid_argument("CUDA atomic can max_iters >= 1, tol huu han >= 0 va block_size >= 1");
    }

    KMeansResult result;
    CpuTimer init_timer;
    init_timer.start();
    // Hai hàm khởi tạo kiểm tra N, D, K và kích thước dữ liệu như ở bản CPU.
    if (cfg.init_method == InitMethod::RANDOM) {
        init_centroids_random(ds, cfg.K, cfg.seed, result.centroids);
    } else {
        init_centroids_kmeans_pp(ds, cfg.K, cfg.seed, result.centroids);
    }
    init_timer.stop();
    result.timing.init_ms = init_timer.elapsed_ms();

    int device_index = 0;
    cudaDeviceProp device{};
    CUDA_CHECK(cudaGetDevice(&device_index));
    CUDA_CHECK(cudaGetDeviceProperties(&device, device_index));
    if (cfg.block_size > device.maxThreadsPerBlock || cfg.block_size > device.maxThreadsDim[0]) {
        throw std::invalid_argument("block_size vuot gioi han so luong luong cua GPU");
    }

    const std::size_t coordinate_count = result.centroids.size();
    const int assignment_blocks = grid_size_for(ds.N, cfg.block_size, device.maxGridSize[0]);
    const int update_blocks = grid_size_for(coordinate_count, cfg.block_size, device.maxGridSize[0]);
    DeviceBuffer<float> points(ds.data.size());
    DeviceBuffer<float> centroids(coordinate_count);
    DeviceBuffer<double> sums(coordinate_count);
    DeviceBuffer<int> counts(cfg.K);
    DeviceBuffer<int> labels(ds.N);
    DeviceBuffer<double> shift(1);
    GpuTimer timer;

    // Dữ liệu và tâm ban đầu được đưa lên GPU một lần trước vòng lặp Lloyd.
    timer.start();
    CUDA_CHECK(cudaMemcpy(points.data(), ds.data.data(), points.bytes(), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(centroids.data(), result.centroids.data(), centroids.bytes(),
                          cudaMemcpyHostToDevice));
    timer.stop();
    result.timing.h2d_ms = timer.elapsed_ms();

    const double tol_sq = static_cast<double>(cfg.tol) * cfg.tol;
    for (int iter = 0; iter < cfg.max_iters; ++iter) {
        timer.start();
        // Các thao tác trong cùng stream chạy theo thứ tự reset → gán cụm → cập nhật tâm.
        CUDA_CHECK(cudaMemset(sums.data(), 0, sums.bytes()));
        CUDA_CHECK(cudaMemset(counts.data(), 0, counts.bytes()));
        CUDA_CHECK(cudaMemset(shift.data(), 0, shift.bytes()));
        assign_points<true><<<assignment_blocks, cfg.block_size>>>(
            points.data(), centroids.data(), ds.N, ds.D, cfg.K, sums.data(), counts.data(), nullptr);
        CUDA_CHECK(cudaGetLastError());
        update_centroids<<<update_blocks, cfg.block_size>>>(
            centroids.data(), sums.data(), counts.data(), ds.D, coordinate_count, shift.data());
        CUDA_CHECK(cudaGetLastError());
        timer.stop();
        result.timing.compute_ms += timer.elapsed_ms();

        // Đọc một giá trị độ dịch chuyển để quyết định dừng. Tính lượt đọc vào D2H.
        double shift_sq = 0.0;
        timer.start();
        CUDA_CHECK(cudaMemcpy(&shift_sq, shift.data(), shift.bytes(), cudaMemcpyDeviceToHost));
        timer.stop();
        result.timing.d2h_ms += timer.elapsed_ms();
        ++result.iters;
        if (shift_sq <= tol_sq) {
            break;
        }
    }

    // Gán nhãn theo tâm cuối, kể cả khi đã dừng vì hết số vòng lặp.
    timer.start();
    assign_points<false><<<assignment_blocks, cfg.block_size>>>(
        points.data(), centroids.data(), ds.N, ds.D, cfg.K, nullptr, nullptr, labels.data());
    CUDA_CHECK(cudaGetLastError());
    timer.stop();
    result.timing.compute_ms += timer.elapsed_ms();

    result.labels.resize(ds.N);
    timer.start();
    CUDA_CHECK(cudaMemcpy(result.labels.data(), labels.data(), labels.bytes(), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(result.centroids.data(), centroids.data(), centroids.bytes(),
                          cudaMemcpyDeviceToHost));
    timer.stop();
    result.timing.d2h_ms += timer.elapsed_ms();

    // SSE dùng chung phép tính trên host, bên ngoài thời gian chạy kernel.
    result.sse = compute_sse_cpu(ds.data, result.centroids, result.labels, ds.N, ds.D, cfg.K);
    return result;
}
