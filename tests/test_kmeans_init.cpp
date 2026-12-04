#include "kmeans.hpp"

#include <cassert>
#include <iostream>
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
    std::cout << "Kiem thu khoi tao K-means: dat.\n";
}
