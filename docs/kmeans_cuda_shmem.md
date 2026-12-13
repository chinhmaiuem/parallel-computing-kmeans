# K-means CUDA với Shared Memory

Hai backend CUDA dùng chung khởi tạo, tìm tâm gần nhất, cập nhật tâm, điều kiện dừng, gán nhãn cuối và cách tính thời gian. Bản `cuda_shmem` thay kernel cộng dồn trực tiếp bằng cộng dồn theo block.

1. Mỗi block đặt tổng `double` và bộ đếm `int` trong Shared Memory về 0. Lần `__syncthreads()` đầu bảo đảm các vùng nhớ đã sẵn sàng.
2. Các luồng gán điểm vào cụm và dùng `atomicAdd` trên hai mảng cục bộ. Luồng nằm ngoài phạm vi dữ liệu sẽ bỏ qua vòng xử lý điểm và vẫn đi tới lần `__syncthreads()` thứ hai.
3. Các luồng gộp tổng và bộ đếm của từng cụm có điểm lên Global Memory. Mỗi block phát tối đa `D + 1` lệnh cộng toàn cục cho mỗi cụm có điểm. Kernel cập nhật tâm chạy sau đó trên cùng stream.

Dung lượng mỗi block là `K * (D * sizeof(double) + sizeof(int))`. Nếu vượt giới hạn mặc định của GPU, backend báo lỗi trước khi launch. Việc giảm số lần cộng toàn cục đi kèm chi phí đặt 0, đồng bộ và dùng Shared Memory. Cần đo trên cùng dữ liệu mới kết luận được hiệu năng.

## Kiểm thử riêng trên Colab

Chạy các lệnh từ thư mục gốc trên runtime GPU. Ví dụ dưới đây dùng `sm_75` cho T4.

```bash
set -e
nvidia-smi --query-gpu=name,driver_version,compute_cap --format=csv
nvcc --version
mkdir -p build/bin
nvcc -std=c++17 -O3 --use_fast_math -arch=sm_75 -Iinclude -Isrc/a2_kmeans \
    src/a2_kmeans/kmeans_init.cu src/a2_kmeans/kmeans_cpu.cpp \
    src/a2_kmeans/kmeans_cuda_atomic.cu src/a2_kmeans/kmeans_cuda_shmem.cu \
    tests/test_kmeans_cuda_shmem.cu -o build/bin/test_kmeans_cuda_shmem
./build/bin/test_kmeans_cuda_shmem
compute-sanitizer --tool memcheck --leak-check full --error-exitcode 86 ./build/bin/test_kmeans_cuda_shmem
compute-sanitizer --tool racecheck --error-exitcode 86 ./build/bin/test_kmeans_cuda_shmem
compute-sanitizer --tool synccheck --error-exitcode 86 ./build/bin/test_kmeans_cuda_shmem
```

Kiểm thử dùng hai phương pháp khởi tạo, ba block size, block cuối chỉ có một điểm, tổng tọa độ bằng 0, cụm rỗng và kích thước sát hoặc vượt giới hạn bộ nhớ theo GPU. Chạy lại bộ kiểm thử `test_kmeans_cuda_atomic.cu` theo hướng dẫn bước 3 để kiểm tra phần mã dùng chung.

## Kết quả ngày 2026-12-07

- Colab cấp Tesla T4 (compute capability 7.5), driver 580.82.07, `nvcc` 13.0.88. Chạy đạt cả bộ kiểm thử `atomicAdd` và bộ kiểm thử Shared Memory.
- `memcheck` báo 0 lỗi và 0 byte rò rỉ. `racecheck` báo 0 tranh chấp, 0 cảnh báo. `synccheck` báo 0 lỗi.
- T4 có giới hạn mặc định 49 152 byte mỗi block. Với `K=64`, chương trình chạy đạt ở `D=95` (48 896 byte) và báo lỗi đúng ở `D=96` (49 408 byte).
- SHA-256 của gói nguồn đã chạy: `afac0f53a70b028ad39c8ec4c61e61434b60cf0148f439f59965025dab4e0685`.
