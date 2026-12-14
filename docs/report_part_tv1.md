# Nội dung Kỹ thuật & Kiểm chứng — Phần Thành viên 1 (Gửi ghép Báo cáo & Slide)

**Phụ trách:** Nguyễn Đình Chính (`chinhmaiuem`, MSSV: `20237306`) — Nhóm trưởng, Kiến trúc PCAM, Bài A1, K-means CPU Baseline & Kiểm thử độ chính xác.

Tài liệu này tổng hợp các nội dung kỹ thuật và kết quả kiểm chứng thực tế của Thành viên 1 để Thành viên 3 tích hợp trực tiếp vào `docs/report.tex` và Slide thuyết trình.

---

## 1. Đặt vấn đề & Thiết kế PCAM (Chương 1 & Chương 2)
- **Bài toán ứng dụng:** Phân khúc hành vi khách hàng Thương mại điện tử (*Customer Segmentation*) quy mô $N \in \{10^4, 10^5, 10^6\}$ khách hàng ($D$ đặc trưng hành vi đã chuẩn hóa Z-score, $K$ phân khúc) kết hợp bài toán cơ sở **Tích vô hướng 2 vector đặc trưng** (Bài A1).
- **Thiết kế 4 bước PCAM đầy đủ:** Xem chi tiết tại `docs/pcam_design.md` cùng 2 sơ đồ độ phân giải cao sẵn sàng chèn vào LaTeX/Slide:
  - `docs/diagrams/pcam_a1.png` (nguồn sửa: `pcam_a1.drawio`)
  - `docs/diagrams/pcam_a2.png` (nguồn sửa: `pcam_a2.drawio`)
- **Giao ước chung cho cả nhóm:**
  - Tệp nhị phân `.bin` (`include/common.hpp`): 8 byte header (`int32_t N`, `int32_t D`, little-endian) + `N * D` giá trị `float32` (row-major).
  - Bộ đo thời gian tách bạch 4 pha (`include/timer.hpp`): `CpuTimer` (`std::chrono::steady_clock`) cho CPU và `GpuTimer` (`cudaEvent_t`, tự hủy bằng RAII tránh rò rỉ tài nguyên) cho GPU.
  - Hợp đồng giao diện A2 (`src/a2_kmeans/kmeans.hpp`): Thống nhất dùng chung hàm khởi tạo `kmeans_init.cu`, tiêu chuẩn dừng `shift_sq <= tol^2` (tổng bình phương độ dịch chuyển $K$ tâm), giữ nguyên tâm cũ khi gặp cụm rỗng (`count == 0`), tính SSE qua `compute_sse_cpu` và xuất đúng 14 cột CSV.

---

## 2. Cài đặt & Tối ưu hóa Bài A1 — Tích vô hướng 2 Vector (`src/a1_dot_product/`)

### 2.1. Phiên bản tuần tự CPU (`dot_cpu.cpp`)
- Duyệt tuyến tính $O(N)$ trên 2 mảng liên tiếp `float*`, tích lũy bằng biến `double sum` nhằm hạn chế sai số cộng dồn dấu phẩy động khi $N \in [10^5, 10^7]$.

### 2.2. Phiên bản song song CUDA (`dot_cuda.cu` & `main_dot.cu`)
Cài đặt bám sát các nguyên lý tối ưu từ *Kirk & Hwu (2010)* (`cudabook.pdf`):
1. **Grid-Stride Loop & Coalesced Access (Ch. 6.2):** Các thread liên tiếp trong cùng một Warp (`tid`, `tid+1`) truy cập phần tử liên tiếp `a[idx]`, `a[idx+1]` và cộng dồn vào thanh ghi `double local_sum`. Số block giới hạn tối đa `sm_count * 8` (truy vấn động qua `cudaDevAttrMultiProcessorCount`; trên Tesla T4 là $40 \times 8 = 320$ blocks) giúp bão hòa 40 SM mà giữ mảng trung gian `partial_sums` cực nhỏ (~2.5 KB).
2. **Shared Memory Tree Reduction tránh Thread Divergence (Ch. 6.1, Fig. 6.4–6.5):** Thu gọn nội khối trên `extern __shared__ double sdata[]` với bước nhảy giảm dần `s = blockDim.x >> 1` về `1` (`if (tid < s) sdata[tid] += sdata[tid + s];`). Toàn bộ các vòng có `s >= 32` không có *Warp Divergence*; lệnh `__syncthreads()` đặt ngoài nhánh `if` để tránh **deadlock**; mọi thread đều ghi `sdata[tid]` trước đồng bộ để tránh rác bộ nhớ.
3. **Không Race Condition & Không rò rỉ VRAM:** Chỉ duy nhất `tid == 0` của mỗi block ghi tổng block ra `partial_sums[blockIdx.x]`, sau đó cộng gộp ~320 phần tử `double` trên Host. Mọi bộ nhớ `d_a`, `d_b`, `d_partial` đều được giải phóng bằng `CUDA_CHECK(cudaFree(...))`.

### 2.3. Kết quả kiểm chứng sơ bộ Bài A1 trên Google Colab (Tesla T4, `nvcc -O3 -arch=sm_75`)
*(Ghi chú: Đây là kết quả chạy kiểm thử đơn lẻ ngày 04/12/2026 để xác nhận tính đúng đắn; số liệu đánh giá hiệu năng chính thức trong Chương Thực nghiệm sẽ dùng bảng thống kê $\ge 5$ lần chạy — Median, Min–Max, IQR — do Thành viên 3 chạy qua `scripts/run_benchmark.py`.)*

| Quy mô $N$ | Block | CPU `compute_ms` | CUDA `h2d_ms` | CUDA `compute_ms` | CUDA `d2h_ms` | Kernel Speedup | Sai số tuyệt đối (`abs_error`) |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| $10^5$ | 256 | 0.2306 | 0.9567 | 0.1556 | 0.0211 | 1.48× | `1.776e-12` |
| $10^6$ | 256 | 2.0055 | 2.0504 | 0.1945 | 0.0227 | 10.31× | `5.599e-12` |
| $10^7$ | 256 | 20.6411 | 20.3001 | 0.6367 | 0.0289 | **32.42×** | `7.947e-11` |
| $10^7$ | 512 | 18.6775 | 20.8583 | 0.6611 | 0.0298 | 28.25× | `7.913e-11` |

- **Nhận xét gắn lý thuyết (`cudabook.pdf`):**
  1. *Độ chính xác (Ch. 7.5):* Sai số cực nhỏ cỡ $10^{-12} - 10^{-11}$ phát sinh do tính không kết hợp (*non-associativity*) của phép cộng dấu phẩy động giữa thứ tự cộng tuyến tính CPU và cây nhị phân GPU.
  2. *Định luật Amdahl & Chi phí PCIe (Ch. 10.2):* Dù tính toán thuần trên GPU nhanh gấp **32.4×** ở $N = 10^7$ (đạt băng thông thực tế ~126 GB/s), thời gian truyền `h2d_ms` (20.30 ms) chiếm ~97% tổng thời gian GPU do Bài A1 là bài toán *Memory-Bound* chỉ duyệt dữ liệu 1 lần. Kết quả này minh họa trực quan lý do ở **Bài A2 (K-means)** cần giữ dữ liệu `d_data` trên VRAM xuyên suốt các vòng lặp Lloyd để khấu hao chi phí PCIe.

---

## 3. Cài đặt K-means Tuần tự CPU Baseline (`src/a2_kmeans/kmeans_cpu.cpp`)
- Cài đặt thuật toán Lloyd tuần tự (độ phức tạp $O(t \cdot K \cdot N \cdot D)$) làm mốc đối chiếu $T_{\text{seq}}$ và mốc kiểm chứng SSE cho 2 bản CUDA của Thành viên 2.
- Gọi chung `init_centroids_random` / `init_centroids_kmeans_pp` (tách riêng `init_ms`), tính khoảng cách bình phương và cộng dồn tọa độ bằng `double`, tie-break ưu tiên chỉ số cụm `k` nhỏ hơn (`<`), giữ nguyên tâm cũ nếu cụm rỗng (`count == 0`), dừng khi `shift_sq <= tol^2` hoặc đạt `max_iters`, và tính SSE cuối bằng `compute_sse_cpu`.
- **Kiểm chứng cục bộ (liên kết trực tiếp với `kmeans_init.cu` của TV2, `g++ -std=c++17 -O3 -Wall -Wextra`, 0 lỗi/0 warning):**
  - Ca biên $K = 1$: tâm hội tụ đúng trung bình toàn cục `(1.0, 2.0)`, `SSE = 20.0`.
  - Ca biên cụm rỗng (10 điểm trùng nhau, $K = 3$): `SSE = 0.0`, không `NaN`.
  - Đối chiếu bộ 300 điểm 3 cụm với **`scikit-learn 1.5.2`** (`KMeans`): `kmeans_cpu.cpp` đạt `sse = 6.733249` (2 vòng lặp), khớp chính xác **6 chữ số thập phân** với `sklearn` (`inertia_ = 6.733249`).

---

## 4. Bộ Kiểm thử Độ chính xác Tự động (`tests/test_correctness.py`)
Chạy tự động qua `make test` trên Google Colab sau khi tích hợp đủ mã của cả 3 thành viên:
1. `TestBinaryAndCsvContract`: Kiểm tra round-trip tệp `.bin` little-endian và kiểm tra `total_ms` khớp tổng 5 pha thời gian.
2. `TestA1DotProductCorrectness`: Đối chiếu `a1_dot` (`cpu` & `cuda` với $B \in \{128, 256, 512\}$, $N = 10007$ không chia hết cho $B$) với `numpy.dot` (`float64`), yêu cầu `abs_error <= 1e-5`, kiểm tra báo lỗi khi `block_size` không phải lũy thừa của 2.
3. `TestA2KMeansCorrectness`: Đối chiếu `a2_kmeans` (`cpu`, `cuda_atomic`, `cuda_shmem` với `random` & `kmeans++`, $N = 1007$ lẻ) về **SSE** so với `scikit-learn` (`rel_err <= 1e-3`) và giữa CUDA với CPU (phát hiện race condition); kiểm tra ca biên $K = 1$ và cụm rỗng không `NaN`.

---

## 5. Tài liệu Tham khảo chuẩn (Đã kiểm chứng)
1. Ian Foster, *Designing and Building Parallel Programs: Concepts and Tools for Parallel Software Engineering*, Addison-Wesley, 1995 (Ch. 2 — Quy trình PCAM).
2. David B. Kirk and Wen-mei W. Hwu, *Programming Massively Parallel Processors: A Hands-on Approach* (1st Edition), Morgan Kaufmann / Elsevier, 2010 (Ch. 5.4, 6.1, 6.2, 6.3, 7.5, 10.2).
3. Stuart P. Lloyd, *"Least squares quantization in PCM"*, *IEEE Transactions on Information Theory*, Vol. 28, No. 2, pp. 129–137, March 1982.
4. David Arthur and Sergei Vassilvitskii, *"k-means++: The Advantages of Careful Seeding"*, *Proc. 18th Annual ACM-SIAM Symposium on Discrete Algorithms (SODA '07)*, pp. 1027–1035, 2007.
5. Pang-Ning Tan, Michael Steinbach, Anuj Karpatne, and Vipin Kumar, *Introduction to Data Mining* (2nd Edition), Pearson (Ch. 7, Sec. 7.2 — K-means & SSE).
6. Reza Farivar, Daniel Rebolledo, Eric Chan, and Roy Campbell, *"A Parallel Implementation of K-Means Clustering on GPUs"*, *Proc. PDPTA 2008*, 2008.
7. NVIDIA Corporation, *CUDA C++ Programming Guide*, `docs.nvidia.com/cuda/`.
