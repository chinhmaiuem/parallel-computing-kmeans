#include "dot.hpp"

#include <stdexcept>

DotResult dot_product_cpu(const std::vector<float>& a,
                          const std::vector<float>& b) {
    if (a.size() != b.size()) {
        throw std::invalid_argument("dot_product_cpu: kich thuoc 2 vector khong khop");
    }

    const std::size_t n = a.size();
    DotResult res;

    CpuTimer timer;
    timer.start();

    // Tích lũy bằng double để hạn chế sai số dấu phẩy động khi N lớn (10^6 - 10^8)
    double sum = 0.0;
    const float* pa = a.data();
    const float* pb = b.data();
    for (std::size_t i = 0; i < n; ++i) {
        sum += static_cast<double>(pa[i]) * static_cast<double>(pb[i]);
    }

    timer.stop();
    res.value = sum;
    res.timing.compute_ms = timer.elapsed_ms();
    return res;
}
