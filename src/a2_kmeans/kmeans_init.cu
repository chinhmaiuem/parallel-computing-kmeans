#include "kmeans.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <limits>
#include <numeric>
#include <random>
#include <stdexcept>
#include <utility>
#include <vector>

namespace {

// Kiểm tra bố cục N × D trước khi đọc điểm qua Dataset::point().
std::size_t validated_dimension_count(const Dataset& ds, int K) {
    if (ds.N <= 0 || ds.D <= 0 || K <= 0 || K > ds.N) {
        throw std::invalid_argument("Khoi tao K-means can N > 0, D > 0 va 1 <= K <= N");
    }

    const auto point_count = static_cast<std::size_t>(ds.N);
    const auto dimension_count = static_cast<std::size_t>(ds.D);
    // Kiểm tra giới hạn trước khi nhân hai kích thước.
    if (point_count > ds.data.max_size() / dimension_count ||
        ds.data.size() != point_count * dimension_count) {
        throw std::invalid_argument("Kich thuoc du lieu K-means khong khop voi N * D");
    }
    return dimension_count;
}

// Cập nhật khoảng cách nhỏ nhất của từng điểm rồi tính tổng trọng số D(x)^2.
double update_nearest_distances(const Dataset& ds, const float* newest_centroid,
                                std::size_t dimension_count,
                                std::vector<double>& nearest_distance_sq) {
    double total_weight = 0.0;
    for (int point_index = 0; point_index < ds.N; ++point_index) {
        const float* point = ds.point(point_index);
        double distance_sq = 0.0;
        for (std::size_t dimension = 0; dimension < dimension_count; ++dimension) {
            // Đổi sang double trước phép trừ và bình phương để tránh tràn float.
            const double difference = static_cast<double>(point[dimension]) -
                                      static_cast<double>(newest_centroid[dimension]);
            distance_sq += difference * difference;
        }
        double& nearest = nearest_distance_sq[point_index];
        nearest = std::min(nearest, distance_sq);
        total_weight += nearest;
    }
    return total_weight;
}

int pick_next_centroid(const std::vector<double>& nearest_distance_sq,
                       const std::vector<bool>& selected, double total_weight,
                       std::mt19937& random_engine) {
    if (!std::isfinite(total_weight)) {
        throw std::invalid_argument("Khoi tao K-means++ can toa do huu han");
    }
    if (total_weight == 0.0) {
        // Tất cả điểm đã cách tâm gần nhất một khoảng bằng 0. Lấy dòng chưa chọn đầu tiên.
        const auto first_unselected = std::find(selected.begin(), selected.end(), false);
        return static_cast<int>(first_unselected - selected.begin());
    }

    // Mỗi điểm chiếm một đoạn có độ dài bằng trọng số của nó trên [0, total_weight).
    std::uniform_real_distribution<double> pick_weight(0.0, total_weight);
    const double target_weight = pick_weight(random_engine);
    double cumulative_weight = 0.0;
    int last_positive_index = 0;
    const auto point_count = static_cast<int>(nearest_distance_sq.size());
    for (int point_index = 0; point_index < point_count; ++point_index) {
        const double weight = nearest_distance_sq[point_index];
        if (weight == 0.0) {
            continue;  // Dòng đã chọn hoặc trùng tọa độ với một tâm có trọng số bằng 0.
        }
        last_positive_index = point_index;
        cumulative_weight += weight;
        if (target_weight < cumulative_weight) {
            return point_index;
        }
    }
    // Nếu làm tròn chạm tổng trọng số, lấy điểm cuối có trọng số dương.
    return last_positive_index;
}

}  // namespace

void init_centroids_random(const Dataset& ds, int K, unsigned int seed,
                           std::vector<float>& centroids) {
    const std::size_t dimension_count = validated_dimension_count(ds, K);
    std::mt19937 random_engine(seed);  // Dùng một bộ sinh số riêng cho mỗi lần gọi.

    std::vector<int> point_indices(static_cast<std::size_t>(ds.N));
    std::iota(point_indices.begin(), point_indices.end(), 0);  // Mỗi dòng có một chỉ số riêng.

    std::vector<float> initial_centroids;
    initial_centroids.reserve(static_cast<std::size_t>(K) * dimension_count);

    // Fisher–Yates một phần: tiền tố đã chọn, phần còn lại chưa chọn.
    for (int centroid_index = 0; centroid_index < K; ++centroid_index) {
        std::uniform_int_distribution<int> pick_position(centroid_index, ds.N - 1);
        const int selected_position = pick_position(random_engine);
        std::swap(point_indices[centroid_index], point_indices[selected_position]);

        const float* point = ds.point(point_indices[centroid_index]);
        initial_centroids.insert(initial_centroids.end(), point, point + dimension_count);
    }

    // Chỉ thay kết quả sau khi sao chép đủ K tâm.
    centroids.swap(initial_centroids);
}

void init_centroids_kmeans_pp(const Dataset& ds, int K, unsigned int seed,
                             std::vector<float>& centroids) {
    const std::size_t dimension_count = validated_dimension_count(ds, K);
    const auto point_count = static_cast<std::size_t>(ds.N);
    std::mt19937 random_engine(seed);
    std::uniform_int_distribution<int> pick_first_point(0, ds.N - 1);
    int selected_index = pick_first_point(random_engine);  // Tâm đầu được lấy đều từ N dòng.

    std::vector<float> initial_centroids;
    initial_centroids.reserve(static_cast<std::size_t>(K) * dimension_count);

    std::vector<double> nearest_distance_sq;
    std::vector<bool> selected;
    if (K > 1) {
        nearest_distance_sq.assign(point_count, std::numeric_limits<double>::infinity());
        selected.resize(point_count, false);
    }

    for (int centroid_index = 0; centroid_index < K; ++centroid_index) {
        const float* point = ds.point(selected_index);
        initial_centroids.insert(initial_centroids.end(), point, point + dimension_count);
        if (centroid_index + 1 == K) {
            break;  // Đã đủ K tâm.
        }

        selected[selected_index] = true;
        const double total_weight = update_nearest_distances(
            ds, point, dimension_count, nearest_distance_sq);
        selected_index = pick_next_centroid(
            nearest_distance_sq, selected, total_weight, random_engine);
    }

    centroids.swap(initial_centroids);
}
