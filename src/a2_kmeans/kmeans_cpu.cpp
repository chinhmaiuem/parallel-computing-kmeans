#include "kmeans.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <limits>
#include <stdexcept>
#include <vector>

namespace {

// Tìm cụm gần nhất theo bình phương khoảng cách Euclid; hòa ưu tiên chỉ số k nhỏ hơn (<).
int nearest_cluster_cpu(const float* x, const float* centroids, int D, int K) {
    int best_k = 0;
    double best_dist_sq = std::numeric_limits<double>::infinity();
    for (int k = 0; k < K; ++k) {
        const float* mu = centroids + static_cast<std::size_t>(k) * D;
        double dist_sq = 0.0;
        for (int d = 0; d < D; ++d) {
            const double diff = static_cast<double>(x[d]) - static_cast<double>(mu[d]);
            dist_sq += diff * diff;
        }
        if (dist_sq < best_dist_sq) {
            best_dist_sq = dist_sq;
            best_k = k;
        }
    }
    return best_k;
}

}  // namespace

KMeansResult run_kmeans_cpu(const Dataset& ds, const KMeansConfig& cfg) {
    if (ds.N <= 0 || ds.D <= 0 || cfg.K <= 0 || cfg.K > ds.N) {
        throw std::invalid_argument(
            "run_kmeans_cpu: can N > 0, D > 0 va 1 <= K <= N");
    }
    if (cfg.max_iters < 1 || !std::isfinite(cfg.tol) || cfg.tol < 0.0f) {
        throw std::invalid_argument(
            "run_kmeans_cpu: max_iters >= 1 va tol >= 0 huu han");
    }

    const int N = ds.N;
    const int D = ds.D;
    const int K = cfg.K;
    const std::size_t expected_size = static_cast<std::size_t>(N) * static_cast<std::size_t>(D);
    if (ds.data.size() != expected_size) {
        throw std::invalid_argument(
            "run_kmeans_cpu: kich thuoc ds.data khong khop N * D");
    }

    KMeansResult res;

    // 1. Pha Khởi tạo tâm cụm (dùng chung hàm với các backend CUDA để công bằng)
    CpuTimer init_timer;
    init_timer.start();
    if (cfg.init_method == InitMethod::RANDOM) {
        init_centroids_random(ds, K, cfg.seed, res.centroids);
    } else {
        init_centroids_kmeans_pp(ds, K, cfg.seed, res.centroids);
    }
    init_timer.stop();
    res.timing.init_ms = init_timer.elapsed_ms();

    const std::size_t kd = static_cast<std::size_t>(K) * static_cast<std::size_t>(D);
    if (res.centroids.size() != kd) {
        throw std::runtime_error(
            "run_kmeans_cpu: ham khoi tao tra ve kich thuoc centroids khac K * D");
    }

    // 2. Pha Tính toán thuần (Vòng lặp Lloyd tuần tự trên CPU)
    CpuTimer compute_timer;
    compute_timer.start();

    res.labels.assign(static_cast<std::size_t>(N), 0);
    std::vector<double> sums(kd, 0.0);
    std::vector<int> counts(static_cast<std::size_t>(K), 0);

    const double tol_sq = static_cast<double>(cfg.tol) * static_cast<double>(cfg.tol);

    for (int iter = 1; iter <= cfg.max_iters; ++iter) {
        std::fill(sums.begin(), sums.end(), 0.0);
        std::fill(counts.begin(), counts.end(), 0);

        // Bước 2a: Gán cụm (Assignment) & Cộng dồn tọa độ bằng double
        for (int i = 0; i < N; ++i) {
            const float* x = ds.point(i);
            const int best_k = nearest_cluster_cpu(x, res.centroids.data(), D, K);

            counts[static_cast<std::size_t>(best_k)] += 1;
            double* sum_k = &sums[static_cast<std::size_t>(best_k) * D];
            for (int d = 0; d < D; ++d) {
                sum_k[d] += static_cast<double>(x[d]);
            }
        }

        // Bước 2b: Cập nhật tâm mới & tính tổng bình phương độ dịch chuyển
        double shift_sq = 0.0;
        for (int k = 0; k < K; ++k) {
            const int cnt = counts[static_cast<std::size_t>(k)];
            if (cnt == 0) {
                // Cụm rỗng: giữ nguyên tọa độ tâm cũ, không chia cho 0
                continue;
            }
            const double inv_cnt = 1.0 / static_cast<double>(cnt);
            const double* sum_k = &sums[static_cast<std::size_t>(k) * D];
            float* mu_k = &res.centroids[static_cast<std::size_t>(k) * D];

            for (int d = 0; d < D; ++d) {
                const float old_val = mu_k[d];
                const float new_val = static_cast<float>(sum_k[d] * inv_cnt);
                const double diff = static_cast<double>(new_val) - static_cast<double>(old_val);
                shift_sq += diff * diff;
                mu_k[d] = new_val;
            }
        }

        res.iters = iter;
        if (shift_sq <= tol_sq) {
            break;
        }
    }

    // Bước 2c: Gán lại nhãn theo bộ tâm cuối cùng (khớp quy tắc với 2 backend CUDA kể cả khi dừng tại max_iters)
    for (int i = 0; i < N; ++i) {
        res.labels[static_cast<std::size_t>(i)] =
            nearest_cluster_cpu(ds.point(i), res.centroids.data(), D, K);
    }

    compute_timer.stop();
    res.timing.compute_ms = compute_timer.elapsed_ms();

    // 3. Tính SSE cuối cùng bằng hàm chuẩn trong common.hpp (nhất quán CPU & GPU)
    res.sse = compute_sse_cpu(ds.data, res.centroids, res.labels, N, D, K);
    return res;
}
