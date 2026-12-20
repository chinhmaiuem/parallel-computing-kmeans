#include "kmeans.hpp"

#include <cmath>
#include <iostream>
#include <stdexcept>
#include <vector>

namespace {

void require(bool condition, const char* message) {
    if (!condition) {
        throw std::runtime_error(message);
    }
}

void compare_with_cpu(const Dataset& ds, const KMeansConfig& cfg) {
    const KMeansResult cpu = run_kmeans_cpu(ds, cfg);
    const KMeansResult gpu = run_kmeans_cuda_atomic(ds, cfg);
    require(cpu.iters == gpu.iters, "So vong lap CUDA lech CPU");
    require(cpu.labels == gpu.labels, "Nhan CUDA lech CPU");
    require(cpu.centroids.size() == gpu.centroids.size(), "So toa do tam CUDA lech CPU");
    for (std::size_t i = 0; i < cpu.centroids.size(); ++i) {
        require(std::abs(cpu.centroids[i] - gpu.centroids[i]) <= 1e-5f, "Tam CUDA lech CPU");
    }
    require(std::abs(cpu.sse - gpu.sse) <= 1e-8 * (1.0 + cpu.sse), "SSE CUDA lech CPU");
}

void test_separated_clusters() {
    // Ba cụm cách xa nhau, đủ để kiểm tra cả hai phương pháp khởi tạo.
    const Dataset ds{9, 2, {-20, -19, -20, -20, -20, -21,
                           10, 9, 10, 10, 10, 11, 30, 29, 30, 30, 30, 31}};
    KMeansConfig cfg;
    cfg.K = 3;
    cfg.block_size = 128;
    compare_with_cpu(ds, cfg);
    cfg.init_method = InitMethod::KMEANS_PP;
    compare_with_cpu(ds, cfg);
}

void test_points_from_multiple_blocks_in_one_cluster() {
    Dataset ds{257, 2, {}};  // Block cuối có đúng một điểm khi block_size = 128.
    for (int i = 0; i < ds.N; ++i) {
        ds.data.push_back(static_cast<float>(i));
        ds.data.push_back(static_cast<float>(2 * i));
    }

    KMeansConfig cfg;
    cfg.K = 1;
    cfg.block_size = 128;
    compare_with_cpu(ds, cfg);
    const KMeansResult gpu = run_kmeans_cuda_atomic(ds, cfg);
    require(gpu.centroids == std::vector<float>{128, 256}, "Sai tam tinh tay cho K=1");
}

void test_empty_clusters_keep_old_centroids() {
    // Tất cả khoảng cách đều bằng 0 nên cụm 0 nhận đủ điểm và hai cụm còn lại rỗng.
    const Dataset ds{4, 2, {7, 3, 7, 3, 7, 3, 7, 3}};
    KMeansConfig cfg;
    cfg.K = 3;
    cfg.tol = 0;
    compare_with_cpu(ds, cfg);

    const KMeansResult gpu = run_kmeans_cuda_atomic(ds, cfg);
    require(gpu.labels == std::vector<int>(ds.N, 0), "Hoa khoang cach phai chon cum 0");
    require(gpu.centroids == std::vector<float>{7, 3, 7, 3, 7, 3}, "Tam cum rong bi thay doi");
    require(gpu.iters == 1 && gpu.sse == 0.0, "Phai dung ngay khi shift_sq = tol^2 = 0");
}

void test_final_labels_after_iteration_limit() {
    const Dataset ds{7, 1, {0, 5, 6, 6, 6, 6, 10}};
    KMeansConfig cfg;
    cfg.K = 2;
    cfg.max_iters = 1;

    const std::vector<float> expected_initial{0, 10};
    std::vector<float> initial;
    // Tìm seed theo bộ khởi tạo đang dùng để mẫu tái lập trên các thư viện C++ khác nhau.
    for (cfg.seed = 0; cfg.seed < 1024; ++cfg.seed) {
        init_centroids_random(ds, cfg.K, cfg.seed, initial);
        if (initial == expected_initial) {
            break;
        }
    }
    require(initial == expected_initial, "Chua tim thay seed cho cap tam 0, 10");

    const KMeansResult gpu = run_kmeans_cuda_atomic(ds, cfg);
    require(gpu.iters == 1, "Vuot max_iters");
    require(gpu.centroids == std::vector<float>{2.5f, 6.8f}, "Sai tam sau mot vong Lloyd");
    // Điểm 5 hòa ở lần gán đầu và chuyển sang cụm 1 sau khi cập nhật tâm.
    require(gpu.labels == std::vector<int>{0, 1, 1, 1, 1, 1, 1}, "Nhan chua theo tam cuoi");
    require(std::abs(gpu.sse - 22.29) < 1e-5, "SSE chua tinh theo nhan cuoi");
}

void test_grid_block_cap_keeps_cpu_result() {
    // K * D = 64 tọa độ tâm vượt G * B = 32 khi G = 1, nên cả kernel gán lẫn kernel
    // cập nhật đều phải đi qua grid-stride loop nhiều lượt.
    Dataset ds{1000, 8, {}};
    for (int point = 0; point < ds.N; ++point) {
        const float group = static_cast<float>(50 * (point % 8));
        for (int dim = 0; dim < ds.D; ++dim) {
            ds.data.push_back(group + static_cast<float>((point * 7 + dim) % 5));
        }
    }

    KMeansConfig cfg;
    cfg.K = 8;
    cfg.block_size = 32;
    cfg.init_method = InitMethod::KMEANS_PP;
    for (int grid_blocks : {1, 2, 3, 7, 40}) {
        cfg.grid_blocks = grid_blocks;
        compare_with_cpu(ds, cfg);
    }

    cfg.grid_blocks = -1;
    bool rejected = false;
    try {
        run_kmeans_cuda_atomic(ds, cfg);
    } catch (const std::invalid_argument&) {
        rejected = true;
    }
    require(rejected, "grid_blocks am phai bi tu choi");
}

}  // namespace

int main() {
    CUDA_CHECK(cudaFree(0));  // Khởi tạo ngữ cảnh trước khi backend ghi thời gian.
    try {
        test_separated_clusters();
        test_points_from_multiple_blocks_in_one_cluster();
        test_empty_clusters_keep_old_centroids();
        test_final_labels_after_iteration_limit();
        test_grid_block_cap_keeps_cpu_result();
        std::cout << "Kiem thu CUDA atomicAdd: dat.\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
