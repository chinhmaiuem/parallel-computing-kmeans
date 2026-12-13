# K-means CUDA với atomicAdd

Backend `cuda_atomic` dùng chung hàm khởi tạo với bản CPU. Dữ liệu và tâm ban đầu được chép lên GPU một lần. Mỗi vòng Lloyd đặt tổng, bộ đếm và độ dịch chuyển về 0, rồi chạy hai kernel theo thứ tự trên cùng stream.

1. **Gán cụm.** Mỗi luồng tính khoảng cách Euclid bình phương từ điểm đến các tâm. Duyệt cụm theo chỉ số tăng dần và chỉ đổi nhãn khi khoảng cách nhỏ hơn. Các luồng cùng cụm dùng `atomicAdd` để cộng tổng tọa độ bằng `double` và tăng bộ đếm bằng `int`. [Tài liệu CUDA về `atomicAdd`](https://docs.nvidia.com/cuda/cuda-programming-guide/05-appendices/cpp-language-extensions.html)
2. **Cập nhật tâm.** Mỗi luồng ghi các tọa độ riêng. Với cụm có điểm, lấy tổng chia cho số điểm. Cụm rỗng giữ tâm cũ. Cộng bình phương độ dịch chuyển vào một biến `double`, rồi đọc giá trị này về host để so sánh với `tol * tol`.
3. **Trả kết quả.** Khi hội tụ hoặc đạt `max_iters`, gán lại nhãn theo tâm cuối. Chép tâm và nhãn về host, rồi tính SSE qua `compute_sse_cpu`.

`compute_ms` gồm reset, hai kernel trong vòng lặp và lần gán nhãn cuối. `d2h_ms` gồm cả các lần đọc độ dịch chuyển để dừng và lần đọc tâm, nhãn cuối. SSE tính trên host nằm ngoài thời gian kernel. Thứ tự cộng `double` trên GPU có thể thay đổi theo lịch thực thi, nên đối chiếu tâm và SSE với dung sai phù hợp.

## Kiểm thử riêng trên Colab

Chọn GPU cho phiên Colab rồi chạy từ thư mục gốc của repo. `sm_75` là cờ cho T4. Đổi `-arch` theo GPU thực tế nếu phiên cấp loại khác. Trong notebook có thể đặt `%%bash` ở đầu ô chứa các lệnh sau.

```bash
set -e
nvidia-smi --query-gpu=name,driver_version,compute_cap --format=csv
nvcc --version
mkdir -p build/bin
nvcc -std=c++17 -O3 --use_fast_math -arch=sm_75 -Iinclude -Isrc/a2_kmeans \
    src/a2_kmeans/kmeans_init.cu src/a2_kmeans/kmeans_cpu.cpp \
    src/a2_kmeans/kmeans_cuda_atomic.cu tests/test_kmeans_cuda_atomic.cu \
    -o build/bin/test_kmeans_cuda_atomic
./build/bin/test_kmeans_cuda_atomic
```

Bộ kiểm thử so sánh với CPU cho cả hai phương pháp khởi tạo, thử \(K=1\) với 257 điểm và block size 128, kiểm tra cụm rỗng và ca dừng ở vòng đầu. Ở ca dừng sớm do `max_iters`, đáp án nhãn và SSE được tính tay theo tâm cuối. Bản CPU hiện trả nhãn của lần gán trước cập nhật tâm, nên cần thống nhất điểm này với Chính trước khi so sánh nhãn ở cấu hình giới hạn số vòng.

## Kết quả kiểm thử ngày 2026-12-07

- Google Colab, Tesla T4 (compute capability 7.5), driver 580.82.07, `nvcc` 13.0.88. Cờ build `-std=c++17 -O3 --use_fast_math -arch=sm_75`.
- `test_kmeans_cuda_atomic` chạy đạt. `compute-sanitizer --tool memcheck --leak-check full --error-exitcode 86` báo 0 lỗi và 0 byte rò rỉ.
- SHA-256 của gói nguồn đã chạy trên Colab: `dfa4964f790248434602803033d12ec0de75973e5e560cdab83d565a8161c811`.
