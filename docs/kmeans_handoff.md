# Kiểm thử cuối và bàn giao K-means A2

Nhánh `feat/a2-cuda-kernels` bàn giao hai bộ khởi tạo, hai backend CUDA và CLI A2. Cả ba backend dùng giao diện `kmeans.hpp`. Cách gọi, định dạng CSV và phạm vi từng cột thời gian nằm trong [hướng dẫn CLI](kmeans_cli.md).

## Chạy lại kiểm thử

Chạy từ thư mục gốc trên Colab. Dùng `ARCH=sm_75` với Tesla T4. Các lệnh bên dưới kiểm tra bản tích hợp và hai kernel CUDA riêng.

```bash
set -e
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
make -j2 a2 ARCH=sm_75
make test ARCH=sm_75
python3 tests/test_kmeans_cli.py

g++ -std=c++17 -O2 -Wall -Wextra -Werror -Iinclude -Isrc/a2_kmeans \
    -x c++ src/a2_kmeans/kmeans_init.cu tests/test_kmeans_init.cpp \
    -o build/bin/test_kmeans_init
./build/bin/test_kmeans_init

common=(src/a2_kmeans/kmeans_init.cu src/a2_kmeans/kmeans_cpu.cpp \
        src/a2_kmeans/kmeans_cuda_atomic.cu)
flags=(-std=c++17 -O3 --use_fast_math -arch=sm_75 -lineinfo -Iinclude -Isrc/a2_kmeans)
nvcc "${flags[@]}" "${common[@]}" tests/test_kmeans_cuda_atomic.cu \
    -o build/bin/test_kmeans_cuda_atomic
nvcc "${flags[@]}" "${common[@]}" src/a2_kmeans/kmeans_cuda_shmem.cu \
    tests/test_kmeans_cuda_shmem.cu -o build/bin/test_kmeans_cuda_shmem

for backend in atomic shmem; do
    compute-sanitizer --tool memcheck --leak-check full --error-exitcode 86 \
        "./build/bin/test_kmeans_cuda_$backend"
done
for tool in racecheck synccheck; do
    compute-sanitizer --tool "$tool" --error-exitcode 86 ./build/bin/test_kmeans_cuda_shmem
done
```

## Chạy lại lượt kiểm tra với runner

Dùng trình sinh dữ liệu và runner từ `feat/data-benchmark` tại commit `07d2b1c`. Chạy mỗi cấu hình 5 lần sau một lần warm-up. Khi chạy lại, đổi đường dẫn `--out` để giữ các lượt trước.

```bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python3 scripts/generate_data.py --output-dir build/data_final \
    --sizes 257 4097 100000 --dims 8 --clusters 4 --seed 42
python3 scripts/run_benchmark.py --task a2 --data-dir build/data_final \
    --clusters 4 --blocks 128 256 --runs 5 --seed 42 --out build/a2_final_check.csv
```

Lượt này kiểm tra việc thu CSV và đối chiếu SSE trên ba kích thước. Huy có thể dùng CSV, manifest và thông tin môi trường để kiểm tra runner trước khi chạy ma trận thí nghiệm cho báo cáo của nhóm.

Runner gọi cả ba backend cho mỗi tổ hợp. Khi chạy ma trận chung trên T4, chọn các cặp `K, D` có `K * (8 * D + 4) <= 49152`. Ví dụ, `K=128, D=64` cần 66 048 byte nên `cuda_shmem` sẽ từ chối cấu hình này. Nếu cần khảo sát cặp đó, chạy riêng CPU và `cuda_atomic` qua CLI.

## Kết quả ngày 2026-12-07

| Hạng mục | Kết quả |
|---|---|
| Môi trường | Colab, Tesla T4 (`sm_75`), driver `580.82.07`, `nvcc` 13.0.88, GCC 13.3.0, Linux 6.6.159+, Intel Xeon 2.00 GHz, RAM 12 GiB |
| Build và kiểm thử | `make a2` đạt, bộ kiểm thử A1/A2 đạt 6/6, bộ CLI đạt 4/4, bộ khởi tạo và hai bộ kiểm thử CUDA riêng đều đạt |
| Compute Sanitizer | `memcheck` cả hai backend báo 0 lỗi và 0 byte rò rỉ. Shared Memory đạt `racecheck` với 0 tranh chấp và `synccheck` với 0 lỗi |
| Runner | `status=complete`, 150 dòng cho 30 cấu hình. Sai lệch tương đối lớn nhất của SSE trung vị giữa CPU và GPU bằng 0 trong lượt chạy này |

- Mã nguồn kiểm thử `2c147cfab3558901f426296e41bf343185edb0ec`. Runner `07d2b1c0ad04b706fd6e667ae8b056cc141d04db`. SHA-256 của gói nguồn `9984bbc3f1c1487d5db927d3805fe65d133a7230f5d1564ecb7a4fd8c3d4e114`.
- CSV đầy đủ `build/a2_final_check.csv` trong phiên Colab. SHA-256 `a034eb7c59cb27d814f9c2fc6faae675011fd63551c9036404c6b11607a57069`. Gói `a2_final_evidence.zip` của notebook gồm CSV, manifest, thông tin môi trường và mã commit.
- [CSV mẫu trong repo](../results/validation/a2_cli_sample_t4.csv) gồm 15 lần chạy thật từ cùng lượt nghiệm thu, với 100 000 điểm, `D=8`, `K=4`, `kmeans++` và block size `128`. SHA-256 `7c639190cb3dd23b8be84faf775572e87353a48506fd895b8a43f93194c9ae15`.

## Điểm cần Chính kiểm tra ở bản CPU

Khi dừng ở `max_iters`, bản CPU hiện có thể trả nhãn từ trước lần cập nhật tâm cuối. Mẫu một chiều khởi tạo với hai tâm `0` và `10` có SSE `25,30` theo các nhãn đó và SSE `22,29` sau khi gán lại theo tâm cuối. Hai backend CUDA dùng nhãn theo tâm cuối. Khi so sánh SSE ở cấu hình giới hạn số vòng, cần thống nhất quy tắc nhãn giữa CPU và CUDA. [Ca kiểm thử](../tests/test_kmeans_cuda_atomic.cu)
