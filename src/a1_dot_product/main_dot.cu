#include "dot.hpp"

#include <cmath>
#include <cstddef>
#include <cstdlib>
#include <iostream>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

#include <cuda_runtime.h>

namespace {

void print_usage(const char* prog) {
    std::cerr
        << "Su dung: " << prog << " [tuy chon]\n"
        << "  --n <so_phan_tu>      So phan tu moi vector (mac dinh: 1000000)\n"
        << "  --input <tep.bin>     Doc du lieu tu tep .bin (chia doi thanh 2 vector a, b)\n"
        << "  --algo <cpu|cuda|both> Phuong an chay (mac dinh: both)\n"
        << "  --block-size <B>      Kich thuoc CUDA block (luy thua cua 2, mac dinh: 256)\n"
        << "  --seed <S>            Seed ngau nhien (mac dinh: 42)\n"
        << "  --header              In dong tieu de CSV\n"
        << "  --verify              Khi --algo cuda, tinh them CPU de ghi abs_error\n"
        << "  --no-warmup           Tat khoi dong ngu canh CUDA (cudaFree(0)) truoc khi do\n"
        << "  -h, --help            Hien huong dan nay\n";
}

}  // namespace

int main(int argc, char** argv) {
    std::size_t n = 1000000;
    std::string input_path;
    std::string algo = "both";
    int block_size = 256;
    unsigned int seed = 42;
    bool print_header = false;
    bool verify_cuda = false;
    bool warmup = true;

    try {
        for (int i = 1; i < argc; ++i) {
            const std::string arg = argv[i];
            if (arg == "-h" || arg == "--help") {
                print_usage(argv[0]);
                return 0;
            } else if (arg == "--n" && i + 1 < argc) {
                n = static_cast<std::size_t>(std::stoull(argv[++i]));
            } else if (arg == "--input" && i + 1 < argc) {
                input_path = argv[++i];
            } else if (arg == "--algo" && i + 1 < argc) {
                algo = argv[++i];
            } else if (arg == "--block-size" && i + 1 < argc) {
                block_size = std::stoi(argv[++i]);
            } else if (arg == "--seed" && i + 1 < argc) {
                seed = static_cast<unsigned int>(std::stoul(argv[++i]));
            } else if (arg == "--header") {
                print_header = true;
            } else if (arg == "--verify") {
                verify_cuda = true;
            } else if (arg == "--no-warmup") {
                warmup = false;
            } else {
                std::cerr << "Tham so khong hop le: " << arg << "\n";
                print_usage(argv[0]);
                return 1;
            }
        }

        if (algo != "cpu" && algo != "cuda" && algo != "both") {
            throw std::invalid_argument("--algo phai la 'cpu', 'cuda' hoac 'both'");
        }

        std::vector<float> a;
        std::vector<float> b;
        double io_ms = 0.0;
        double init_ms = 0.0;

        if (!input_path.empty()) {
            // Pha I/O: đọc từ tệp nhị phân .bin theo giao ước common.hpp
            CpuTimer io_timer;
            io_timer.start();
            Dataset ds = load_dataset_bin(input_path);
            io_timer.stop();
            io_ms = io_timer.elapsed_ms();

            const std::size_t half = ds.data.size() / 2;
            if (half == 0) {
                throw std::runtime_error("Tep .bin qua nho de tach thanh 2 vector");
            }
            n = half;
            CpuTimer init_timer;
            init_timer.start();
            a.assign(ds.data.begin(), ds.data.begin() + static_cast<std::ptrdiff_t>(half));
            b.assign(ds.data.begin() + static_cast<std::ptrdiff_t>(half),
                     ds.data.begin() + static_cast<std::ptrdiff_t>(2 * half));
            init_timer.stop();
            init_ms = init_timer.elapsed_ms();
        } else {
            // Pha Init: sinh 2 vector float32 trong [-1.0, 1.0] với seed cố định
            CpuTimer init_timer;
            init_timer.start();
            a.resize(n);
            b.resize(n);
            std::mt19937 rng(seed);
            std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
            for (std::size_t i = 0; i < n; ++i) {
                a[i] = dist(rng);
                b[i] = dist(rng);
            }
            init_timer.stop();
            init_ms = init_timer.elapsed_ms();
        }

        if (print_header) {
            print_dot_csv_header();
        }

        // Khởi tạo ngữ cảnh CUDA trước khi đo để tránh nhiễu cold-start ở lần đầu
        if ((algo == "cuda" || algo == "both") && warmup) {
            CUDA_CHECK(cudaFree(0));
        }

        DotResult cpu_res;
        bool has_cpu_ref = false;

        if (algo == "cpu" || algo == "both" || (algo == "cuda" && verify_cuda)) {
            cpu_res = dot_product_cpu(a, b);
            cpu_res.timing.io_ms = io_ms;
            cpu_res.timing.init_ms = init_ms;
            has_cpu_ref = true;

            if (algo == "cpu" || algo == "both") {
                print_dot_csv_row("cpu", n, 1, cpu_res, 0.0);
            }
        }

        if (algo == "cuda" || algo == "both") {
            DotResult cuda_res = dot_product_cuda(a, b, block_size);
            cuda_res.timing.io_ms = io_ms;
            cuda_res.timing.init_ms = init_ms;
            const double abs_err = has_cpu_ref ? std::fabs(cuda_res.value - cpu_res.value) : 0.0;
            print_dot_csv_row("cuda", n, block_size, cuda_res, abs_err);
        }

        return 0;
    } catch (const std::exception& ex) {
        std::cerr << "Loi: " << ex.what() << "\n";
        return 1;
    }
}
