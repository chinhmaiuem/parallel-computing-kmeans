#pragma once

#include <cmath>
#include <iomanip>
#include <iostream>
#include <string>
#include <vector>

#include "common.hpp"
#include "timer.hpp"

/**
 * @brief Kết quả chạy Bài A1 (Tích vô hướng 2 vector).
 */
struct DotResult {
    double value = 0.0;      // Giá trị tích vô hướng (tích lũy bằng double giảm sai số)
    TimingBreakdown timing;  // Thời gian tách bạch từng pha (ms)
};

/**
 * @brief Tính tích vô hướng tuần tự trên CPU (dot_cpu.cpp).
 */
DotResult dot_product_cpu(const std::vector<float>& a,
                          const std::vector<float>& b);

/**
 * @brief Tính tích vô hướng song song trên GPU CUDA dùng Shared Memory Tree Reduction
 *        (dot_cuda.cu).
 */
DotResult dot_product_cuda(const std::vector<float>& a,
                           const std::vector<float>& b,
                           int block_size = 256);

/**
 * @brief Giao ước dòng CSV chuẩn cho Bài A1 (để scripts/run_benchmark.py thu thập):
 * Header:
 *   algo,N,block_size,io_ms,init_ms,h2d_ms,compute_ms,d2h_ms,total_ms,result,abs_error
 */
inline void print_dot_csv_header() {
    std::cout << "algo,N,block_size,io_ms,init_ms,h2d_ms,compute_ms,d2h_ms,total_ms,result,abs_error\n";
}

inline void print_dot_csv_row(const std::string& algo,
                              std::size_t n,
                              int block_size,
                              const DotResult& res,
                              double abs_error) {
    std::cout << algo << ","
              << n << ","
              << block_size << ","
              << std::fixed << std::setprecision(4)
              << res.timing.io_ms << ","
              << res.timing.init_ms << ","
              << res.timing.h2d_ms << ","
              << res.timing.compute_ms << ","
              << res.timing.d2h_ms << ","
              << res.timing.total_ms() << ","
              << std::setprecision(6) << res.value << ","
              << std::scientific << std::setprecision(3) << abs_error
              << std::defaultfloat << "\n";
}
