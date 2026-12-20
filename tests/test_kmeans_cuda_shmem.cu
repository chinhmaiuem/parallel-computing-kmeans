#include "kmeans.hpp"

#include <cmath>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

void require(bool condition, const char* message) {
    if (!condition) {
        throw std::runtime_error(message);
    }
}

KMeansResult compare_with_atomic(const Dataset& ds, const KMeansConfig& cfg) {
    const KMeansResult atomic = run_kmeans_cuda_atomic(ds, cfg);
    const KMeansResult shared = run_kmeans_cuda_shmem(ds, cfg);
    require(atomic.iters == shared.iters, "So vong lap Shared Memory lech atomicAdd");
    require(atomic.labels == shared.labels, "Nhan Shared Memory lech atomicAdd");
    require(atomic.centroids.size() == shared.centroids.size(), "Sai so toa do tam Shared Memory");
    for (std::size_t i = 0; i < atomic.centroids.size(); ++i) {
        require(std::abs(atomic.centroids[i] - shared.centroids[i]) <= 1e-5f,
                "Tam Shared Memory lech atomicAdd");
    }
    require(std::abs(atomic.sse - shared.sse) <= 1e-8 * (1.0 + atomic.sse),
            "SSE Shared Memory lech atomicAdd");
    return shared;
}

void test_multiple_blocks_and_partial_block() {
    // Ba cụm xen kẽ qua các block. N=513 để block cuối chỉ có một điểm với cả ba block size.
    Dataset ds{513, 3, {}};
    for (int point = 0; point < ds.N; ++point) {
        const float group = static_cast<float>(100 * (point % 3));
        ds.data.insert(ds.data.end(), {group + point % 4, group - point % 5, group});
    }

    KMeansConfig cfg;
    cfg.K = 3;
    for (int block_size : {128, 256, 512}) {
        cfg.block_size = block_size;
        for (InitMethod init : {InitMethod::RANDOM, InitMethod::KMEANS_PP}) {
            cfg.init_method = init;
            compare_with_atomic(ds, cfg);
        }
    }
}

void test_canceling_sums_and_empty_clusters() {
    const Dataset canceling{5, 2, {-4, 4, 2, -2, -1, 1, 3, -3, 0, 0}};
    KMeansConfig cfg;
    cfg.K = 1;
    const auto centered = compare_with_atomic(canceling, cfg);
    require(centered.centroids == std::vector<float>{0, 0}, "Tong bang 0 van phai cap nhat tam");

    const Dataset identical{4, 2, {7, 3, 7, 3, 7, 3, 7, 3}};
    cfg.K = 3;
    cfg.tol = 0;
    const auto tied = compare_with_atomic(identical, cfg);
    require(tied.labels == std::vector<int>(4, 0), "Hoa khoang cach phai chon cum 0");
    require(tied.centroids == std::vector<float>{7, 3, 7, 3, 7, 3}, "Tam cum rong bi thay doi");
    require(tied.iters == 1 && tied.sse == 0.0, "Phai dung ngay khi shift_sq = tol^2 = 0");
}

void test_grid_block_cap() {
    // Với ít block, mỗi block cộng dồn nhiều điểm thuộc nhiều lượt grid-stride
    // trước khi gộp; kết quả phải khớp bản atomic cùng trần và bản không đặt trần.
    Dataset ds{513, 3, {}};
    for (int point = 0; point < ds.N; ++point) {
        const float group = static_cast<float>(100 * (point % 3));
        ds.data.insert(ds.data.end(), {group + point % 4, group - point % 5, group});
    }

    KMeansConfig cfg;
    cfg.K = 3;
    cfg.block_size = 32;
    cfg.init_method = InitMethod::KMEANS_PP;
    const KMeansResult uncapped = compare_with_atomic(ds, cfg);
    for (int grid_blocks : {1, 2, 5, 40}) {
        cfg.grid_blocks = grid_blocks;
        const KMeansResult capped = compare_with_atomic(ds, cfg);
        require(capped.iters == uncapped.iters, "Tran grid lam doi so vong lap");
        require(capped.labels == uncapped.labels, "Tran grid lam doi nhan");
        require(std::abs(capped.sse - uncapped.sse) <= 1e-8 * (1.0 + uncapped.sse),
                "Tran grid lam doi SSE");
    }
}

Dataset make_boundary_data(int rows, int dimensions) {
    Dataset ds{rows, dimensions, {}};
    for (int row = 0; row < rows; ++row) {
        for (int dim = 0; dim < dimensions; ++dim) {
            ds.data.push_back(static_cast<float>(row + dim % 3));
        }
    }
    return ds;
}

void test_shared_memory_limit() {
    int index = 0;
    cudaDeviceProp device{};
    CUDA_CHECK(cudaGetDevice(&index));
    CUDA_CHECK(cudaGetDeviceProperties(&device, index));
    KMeansConfig cfg;
    cfg.K = 64;
    cfg.block_size = 128;
    // Tính D lớn nhất vừa mức Shared Memory mặc định cho số cụm đang thử.
    const int last_supported_dim =
        static_cast<int>((device.sharedMemPerBlock / cfg.K - sizeof(int)) / sizeof(double));
    require(last_supported_dim > 0, "GPU khong du Shared Memory cho ca kiem thu");
    const auto fitting = make_boundary_data(cfg.K, last_supported_dim);
    require(compare_with_atomic(fitting, cfg).sse == 0.0, "Cau hinh sat gioi han phai chay dung");

    const auto too_large = make_boundary_data(cfg.K, last_supported_dim + 1);
    bool rejected = false;
    try {
        run_kmeans_cuda_shmem(too_large, cfg);
    } catch (const std::invalid_argument& error) {
        rejected = std::string(error.what()).find("Shared Memory") != std::string::npos;
    }
    require(rejected, "Cau hinh vuot Shared Memory phai bao loi ro rang");
}

}  // namespace

int main() {
    CUDA_CHECK(cudaFree(0));
    try {
        test_multiple_blocks_and_partial_block();
        test_canceling_sums_and_empty_clusters();
        test_shared_memory_limit();
        test_grid_block_cap();
        std::cout << "Kiem thu CUDA Shared Memory: dat.\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
