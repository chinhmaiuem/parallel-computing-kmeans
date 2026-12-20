#include "kmeans.hpp"

#include <charconv>
#include <cmath>
#include <iostream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <system_error>

namespace {

struct CliOptions {
    KMeansConfig config;
    std::string input_path;
    bool print_header = false;
    bool show_help = false;
};

void print_usage(const char* program) {
    std::cerr << "Su dung: " << program << " --input <tep.bin> [tuy chon]\n"
              << "  --algo <cpu|cuda_atomic|cuda_shmem>  Mac dinh: cpu\n"
              << "  --k <K>                             Mac dinh: 8\n"
              << "  --init <random|kmeans++>             Mac dinh: random\n"
              << "  --block-size <B>                    Mac dinh: 256\n"
              << "  --grid-blocks <G>                   So block toi da cua grid CUDA.\n"
              << "                                      Mac dinh: tu dong ceil(N/B)\n"
              << "  --seed <S>                          Mac dinh: 42\n"
              << "  --max-iters <M>                     Mac dinh: 100\n"
              << "  --tol <T>                           Mac dinh: 1e-4\n"
              << "  --header                            In tieu de CSV\n"
              << "  -h, --help                          In huong dan\n";
}

template <typename Integer>
Integer parse_integer(std::string_view value, std::string_view flag, Integer minimum) {
    Integer parsed = 0;
    const char* end = value.data() + value.size();
    // from_chars kiểm tra miền của đúng kiểu đích và không bỏ qua ký tự dư.
    const auto result = std::from_chars(value.data(), end, parsed);
    if (result.ec != std::errc{} || result.ptr != end || parsed < minimum) {
        throw std::invalid_argument(std::string(flag) + " can so nguyen >= " + std::to_string(minimum));
    }
    return parsed;
}

float parse_tolerance(std::string_view value) {
    const std::string text(value);
    std::size_t consumed = 0;
    float parsed = 0.0f;
    try {
        parsed = std::stof(text, &consumed);
    } catch (const std::logic_error&) {
        throw std::invalid_argument("--tol can so huu han >= 0");
    }
    if (consumed != text.size() || !std::isfinite(parsed) || parsed < 0.0f) {
        throw std::invalid_argument("--tol can so huu han >= 0");
    }
    return parsed;
}

KMeansBackend parse_backend(std::string_view value) {
    if (value == "cpu") return KMeansBackend::CPU;
    if (value == "cuda_atomic") return KMeansBackend::CUDA_ATOMIC;
    if (value == "cuda_shmem") return KMeansBackend::CUDA_SHMEM;
    throw std::invalid_argument("--algo phai la cpu, cuda_atomic hoac cuda_shmem");
}

InitMethod parse_init_method(std::string_view value) {
    if (value == "random") return InitMethod::RANDOM;
    if (value == "kmeans++") return InitMethod::KMEANS_PP;
    throw std::invalid_argument("--init phai la random hoac kmeans++");
}

CliOptions parse_cli(int argc, char** argv) {
    CliOptions options;
    for (int i = 1; i < argc; ++i) {
        const std::string_view flag(argv[i]);
        if (flag == "-h" || flag == "--help") {
            options.show_help = true;
            return options;
        }
        if (flag == "--header") {
            options.print_header = true;
            continue;
        }

        // Mỗi cờ có giá trị lấy rời một đối số. Cờ theo sau báo giá trị bị thiếu.
        const auto read_value = [&]() -> std::string_view {
            if (i + 1 >= argc || std::string_view(argv[i + 1]).substr(0, 2) == "--") {
                throw std::invalid_argument("Thieu gia tri cho " + std::string(flag));
            }
            return argv[++i];
        };
        if (flag == "--input") {
            options.input_path = read_value();
        } else if (flag == "--algo") {
            options.config.backend = parse_backend(read_value());
        } else if (flag == "--k") {
            options.config.K = parse_integer(read_value(), flag, 1);
        } else if (flag == "--init") {
            options.config.init_method = parse_init_method(read_value());
        } else if (flag == "--block-size") {
            options.config.block_size = parse_integer(read_value(), flag, 1);
        } else if (flag == "--grid-blocks") {
            options.config.grid_blocks = parse_integer(read_value(), flag, 1);
        } else if (flag == "--seed") {
            options.config.seed = parse_integer(read_value(), flag, 0U);
        } else if (flag == "--max-iters") {
            options.config.max_iters = parse_integer(read_value(), flag, 1);
        } else if (flag == "--tol") {
            options.config.tol = parse_tolerance(read_value());
        } else {
            throw std::invalid_argument("Tham so khong hop le: " + std::string(flag));
        }
    }

    if (options.input_path.empty()) {
        throw std::invalid_argument("Can chon tep du lieu bang --input <tep.bin>");
    }
    return options;
}

KMeansResult run_backend(const Dataset& ds, const KMeansConfig& cfg) {
    switch (cfg.backend) {
        case KMeansBackend::CPU:         return run_kmeans_cpu(ds, cfg);
        case KMeansBackend::CUDA_ATOMIC: return run_kmeans_cuda_atomic(ds, cfg);
        case KMeansBackend::CUDA_SHMEM:  return run_kmeans_cuda_shmem(ds, cfg);
    }
    throw std::invalid_argument("Backend K-means khong hop le");
}

}  // namespace

int main(int argc, char** argv) {
    try {
        const CliOptions options = parse_cli(argc, argv);
        if (options.show_help) {
            print_usage(argv[0]);
            return 0;
        }

        const KMeansConfig& cfg = options.config;
        if (cfg.backend != KMeansBackend::CPU) {
            CUDA_CHECK(cudaFree(0));  // Khởi tạo ngữ cảnh CUDA trước khi đo các pha.
        }

        CpuTimer io_timer;
        io_timer.start();
        const Dataset ds = load_dataset_bin(options.input_path);
        io_timer.stop();

        KMeansResult result = run_backend(ds, cfg);
        result.timing.io_ms = io_timer.elapsed_ms();  // Backend đã đo các pha còn lại.

        // Chỉ ghi CSV sau khi chạy thành công. Giữ block_size trong cấu hình để runner đối chiếu.
        if (options.print_header) {
            print_kmeans_csv_header();
        }
        print_kmeans_csv_row(ds, cfg, result);
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "Loi: " << error.what() << '\n';
        return 1;
    }
}
