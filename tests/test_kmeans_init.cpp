#include "kmeans.hpp"

#include <algorithm>
#include <array>
#include <cassert>
#include <iostream>
#include <limits>
#include <numeric>
#include <random>
#include <set>
#include <stdexcept>
#include <vector>

namespace {

using InitFunction = decltype(init_centroids_random)*;

void test_random_reproduces_seed_and_chooses_distinct_rows() {
    const Dataset ds{6, 2, {1, 2, 2, 4, 3, 6, 4, 8, 5, 10, 6, 12}};
    const std::set<std::vector<float>> input_rows{
        {1, 2}, {2, 4}, {3, 6}, {4, 8}, {5, 10}, {6, 12}};

    for (unsigned int seed : {0U, 42U, 100U}) {
        for (int K : {1, 3, ds.N}) {
            std::vector<float> first;
            std::vector<float> repeated{99.0f};  // Bộ khởi tạo phải thay kết quả cũ.
            init_centroids_random(ds, K, seed, first);
            init_centroids_random(ds, K, seed, repeated);

            assert(first == repeated);
            assert(first.size() == static_cast<std::size_t>(K * ds.D));

            std::set<std::vector<float>> selected_rows;
            for (auto start = first.begin(); start != first.end(); start += ds.D) {
                const std::vector<float> row(start, start + ds.D);
                assert(input_rows.count(row) == 1);
                assert(selected_rows.insert(row).second);
            }
        }
    }
}

void test_random_accepts_distinct_rows_with_identical_coordinates() {
    const Dataset ds{3, 1, {2, 2, 9}};
    std::vector<float> centroids;
    init_centroids_random(ds, ds.N, 42, centroids);

    // Lấy toàn bộ dòng vẫn phải giữ đủ hai điểm cùng tọa độ.
    assert(std::multiset<float>(centroids.begin(), centroids.end()) ==
           std::multiset<float>({2, 2, 9}));
}

void test_kmeans_pp_samples_by_squared_distance_to_nearest_centroid() {
    const Dataset ds{4, 2, {0, 0, 3, 4, 0, 12, -8, 6}};
    // Khoảng cách bình phương tính tay giữa các cặp điểm trong mẫu.
    const std::array<std::array<double, 4>, 4> distance_sq{{
        {{0, 25, 144, 100}},
        {{25, 0, 73, 125}},
        {{144, 73, 0, 100}},
        {{100, 125, 100, 0}},
    }};

    for (unsigned int seed = 0; seed < 64; ++seed) {
        std::vector<float> centroids;
        init_centroids_kmeans_pp(ds, 3, seed, centroids);
        assert(centroids.size() == 6);

        std::mt19937 random_engine(seed);
        std::uniform_int_distribution<int> pick_first(0, ds.N - 1);
        int expected_index = pick_first(random_engine);
        auto weights = distance_sq[expected_index];

        for (int centroid_index = 0; centroid_index < 3; ++centroid_index) {
            const auto start = centroids.begin() + centroid_index * ds.D;
            const float* expected_point = ds.point(expected_index);
            assert(std::equal(start, start + ds.D, expected_point));

            if (centroid_index < 2) {
                // Tâm thứ ba dùng khoảng cách tới tâm gần hơn trong hai tâm đã chọn.
                std::array<double, 4> cumulative_weights;
                std::partial_sum(weights.begin(), weights.end(), cumulative_weights.begin());
                std::uniform_real_distribution<double> draw(0.0, cumulative_weights.back());
                const double target = draw(random_engine);
                const auto next = std::upper_bound(
                    cumulative_weights.begin(), cumulative_weights.end(), target);
                expected_index = static_cast<int>(next - cumulative_weights.begin());
                assert(expected_index < ds.N);

                for (int point_index = 0; point_index < ds.N; ++point_index) {
                    weights[point_index] = std::min(
                        weights[point_index], distance_sq[expected_index][point_index]);
                }
            }
        }

        std::vector<float> repeated{99.0f};
        init_centroids_kmeans_pp(ds, 3, seed, repeated);
        assert(centroids == repeated);
    }
}

void test_kmeans_pp_handles_zero_weights_and_large_coordinates() {
    const Dataset identical{4, 2, {7, 3, 7, 3, 7, 3, 7, 3}};
    std::vector<float> centroids;
    init_centroids_kmeans_pp(identical, 1, 42, centroids);
    assert((centroids == std::vector<float>{7, 3}));
    init_centroids_kmeans_pp(identical, identical.N, 42, centroids);
    assert(centroids == identical.data);

    // Bình phương khoảng cách giữa các điểm này vượt miền của float.
    const float max_value = std::numeric_limits<float>::max();
    const Dataset repeated{5, 1, {max_value, 0, -max_value, 0, max_value}};
    init_centroids_kmeans_pp(repeated, repeated.N, 42, centroids);
    assert(std::multiset<float>(centroids.begin(), centroids.end()) ==
           std::multiset<float>(repeated.data.begin(), repeated.data.end()));
}

void expect_invalid_input(InitFunction init, const Dataset& ds, int K) {
    std::vector<float> centroids{99.0f};
    bool threw = false;
    try {
        init(ds, K, 42, centroids);
    } catch (const std::invalid_argument&) {
        threw = true;
    }
    assert(threw);
    assert(centroids == std::vector<float>{99.0f});
}

void test_invalid_input_keeps_output(InitFunction init) {
    expect_invalid_input(init, Dataset{}, 1);
    expect_invalid_input(init, Dataset{2, 0, {}}, 1);
    expect_invalid_input(init, Dataset{2, 1, {0, 1}}, 0);
    expect_invalid_input(init, Dataset{2, 1, {0, 1}}, 3);
    expect_invalid_input(init, Dataset{2, 2, {0, 1, 2}}, 1);
    expect_invalid_input(init, Dataset{2, 1, {0, 1, 2}}, 1);
}

}  // namespace

int main() {
    test_random_reproduces_seed_and_chooses_distinct_rows();
    test_random_accepts_distinct_rows_with_identical_coordinates();
    test_invalid_input_keeps_output(init_centroids_random);
    test_kmeans_pp_samples_by_squared_distance_to_nearest_centroid();
    test_kmeans_pp_handles_zero_weights_and_large_coordinates();
    test_invalid_input_keeps_output(init_centroids_kmeans_pp);
    std::cout << "Kiem thu khoi tao K-means: dat.\n";
}
