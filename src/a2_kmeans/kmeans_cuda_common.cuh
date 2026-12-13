#pragma once

#include "kmeans.hpp"

#include <cstddef>
#include <math_constants.h>

namespace kmeans_cuda {

struct AssignmentLaunch {
    int blocks;
    int threads;
    std::size_t shared_bytes;
};

using AssignmentLauncher = void (*)(AssignmentLaunch, const Dataset&, int,
                                    const float*, const float*, double*, int*);

// Hai backend chỉ thay cách cộng dồn. Các pha còn lại và phạm vi đo thời gian dùng chung.
KMeansResult run_lloyd(const Dataset& ds, const KMeansConfig& cfg, bool use_shared_memory,
                      AssignmentLauncher launch_assignment);

// Duyệt theo chỉ số tăng dần và giữ cụm có chỉ số nhỏ hơn khi bằng khoảng cách.
inline __device__ int nearest_cluster(const float* point, const float* centroids,
                                      int dimensions, int clusters) {
    double best_distance_sq = CUDART_INF;
    int best_cluster = 0;
    for (int cluster = 0; cluster < clusters; ++cluster) {
        const float* center = centroids + static_cast<std::size_t>(cluster) * dimensions;
        double distance_sq = 0.0;
        for (int dim = 0; dim < dimensions; ++dim) {
            const double diff = static_cast<double>(point[dim]) - center[dim];
            distance_sq += diff * diff;
        }
        if (distance_sq < best_distance_sq) {
            best_distance_sq = distance_sq;
            best_cluster = cluster;
        }
    }
    return best_cluster;
}

}  // namespace kmeans_cuda
