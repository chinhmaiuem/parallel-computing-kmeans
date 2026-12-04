#include "kmeans.hpp"

#include <cstddef>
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
