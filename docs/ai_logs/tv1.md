# Nhật ký Sử dụng AI — Thành viên 1 (Nhóm trưởng / PCAM, Bài A1, K-means CPU & Kiểm thử)

> Ghi lại trung thực từng đợt sử dụng AI trên nhánh `feat/a1-and-baseline` và `dev` của Thành viên 1 theo đúng 10 mục bắt buộc trong đề bài. Cuối kỳ Thành viên 3 tổng hợp từ `tv1.md`, `tv2.md`, `tv3.md` sang `AI_USAGE.md`.

## Lịch sử

### 1 — Khởi tạo kế hoạch, khung dự án & 3 tệp header giao ước
- **Thời gian:** 2026-11-15 – 2026-11-23
- **Người sử dụng:** Nguyễn Đình Chính (`chinhmaiuem`, MSSV: `20237306`) — Thành viên 1
- **Công cụ/mô hình:** Antigravity (Google DeepMind) / Gemini
- **Mục đích:** Lập kế hoạch triển khai, đề xuất cấu trúc thư mục tránh xung đột Git cho 3 thành viên, khởi tạo các tệp khung nền tảng (`Makefile`, `README.md`, `CONTRIBUTIONS.md`, `AI_USAGE.md`, `.gitignore`), tách log AI (`docs/ai_logs/`) và tạo 3 tệp header giao ước (`include/common.hpp`, `include/timer.hpp`, `src/a2_kmeans/kmeans.hpp`).
- **Prompt hoặc tóm tắt prompt:** Lập Implementation Plan chi tiết cho Bài A1 (Tích vô hướng) và Bài A2 (K-means CUDA `atomicAdd` vs `Shared Memory`, chủ đề Phân khúc khách hàng), thiết kế giao ước đọc/ghi `.bin`, đo thời gian 4 pha và chữ ký hàm K-means.
- **Kết quả:** Hoàn thiện bộ khung repo, `Makefile` hỗ trợ `nvcc -O3 -arch=sm_75`, và 3 tệp header giao ước dùng chung.
- **Phần đã sử dụng:** Cấu trúc thư mục, `Makefile`, `README.md`, `CONTRIBUTIONS.md`, `AI_USAGE.md`, `.gitignore`, `docs/ai_logs/tv1..3.md`, `include/common.hpp`, `include/timer.hpp`, `src/a2_kmeans/kmeans.hpp`.
- **Chỉnh sửa của nhóm:** Chốt chủ đề Phân khúc hành vi khách hàng; tự điền thông tin cá nhân vào `CONTRIBUTIONS.md`; bỏ cột tỷ lệ đóng góp; dọn sạch mẫu lặp trong `AI_USAGE.md`; bổ sung hướng dẫn quy trình nhánh GitHub Desktop vào `README.md`.
- **Kiểm chứng:** Kiểm tra cú pháp Tab trong `Makefile`; kiểm tra cú pháp C++17 của 3 tệp header bằng `g++ -std=c++17 -Wall -Wextra -fsyntax-only` (0 lỗi); đối chiếu đủ các mục bắt buộc trong `Chu de NHOM 2026-1 v1s (1).docx`.
- **Commit/issue liên quan:** `26dc8f0`, `ab6f7cd`, `081cedb`, `4a5fa91`, `085870e`, `6770a96`, `69456d9` (nhánh `dev`).

### 2 — Thiết kế PCAM & Cài đặt trọn bộ Bài A1 (Tích vô hướng CPU & CUDA)
- **Thời gian:** 2026-12-04
- **Người sử dụng:** Nguyễn Đình Chính (`chinhmaiuem`) — Thành viên 1
- **Công cụ/mô hình:** Antigravity (Google DeepMind) / Gemini
- **Mục đích:** Xây dựng tài liệu phân tích 4 bước PCAM, sơ đồ Draw.io cho A1 & A2, và triển khai Bài A1 (`dot.hpp`, `dot_cpu.cpp`, `dot_cuda.cu`, `main_dot.cu`); sau đó đối chiếu trực tiếp với sách giáo khoa `cudabook.pdf` (*Kirk & Hwu, 1st Ed., 2010*).
- **Prompt hoặc tóm tắt prompt:** Chia nhỏ commit để làm PCAM, Bài A1 bản tuần tự CPU, bản CUDA dùng Shared Memory Tree Reduction, driver đo 4 pha & xuất CSV; đối chiếu lại toàn bộ thiết kế với file sách `cudabook.pdf` đã tải về.
- **Kết quả:** Tạo được `docs/pcam_design.md`, `docs/diagrams/pcam_a1.drawio`, `pcam_a2.drawio` và 4 tệp mã nguồn Bài A1.
- **Phần đã sử dụng:** Tài liệu PCAM, 2 sơ đồ `.drawio`, mã nguồn Bài A1 (Grid-Stride Loop, Shared Memory Tree Reduction giảm `stride` từ `blockDim.x >> 1` về `1`, `GpuTimer` đo tách bạch H2D/Compute/D2H).
- **Chỉnh sửa của nhóm:** Đối chiếu sách `cudabook.pdf` (*Kirk & Hwu, 2010*) để hiệu chỉnh chính xác ấn bản trích dẫn (1st Ed. 2010, không nhầm bản 2022) và bổ sung phân tích *Thread Divergence* (Ch. 6.1), *Occupancy/SMEM* (Ch. 5.4, 6.3), *FP Non-Associativity* (Ch. 7.5) và *Định luật Amdahl* (Ch. 10.2).
- **Kiểm chứng:**
  - Xác thực cú pháp XML của 2 tệp `.drawio` bằng Python `xml.etree.ElementTree`.
  - Biên dịch `dot_cpu.cpp` bằng `g++ -std=c++17 -O3 -Wall -Wextra` (0 warning) và chạy test cục bộ với $N = 10^6$ (`abs_error = 0`).
  - Tự biên dịch `make a1 ARCH=sm_75` (0 lỗi/0 warning) và chạy thực nghiệm thật trên **Google Colab Tesla T4** với $N \in \{10^5, 10^6, 10^7\}$, `block_size` $\in \{256, 512\}$: đạt `abs_error` $\le 7.95 \times 10^{-11}$, `Kernel Speedup` đạt `32.4x` ở $N = 10^7$ (`B=256`).
  - Rà soát an toàn song song: kiểm tra `block_size` là lũy thừa của 2 trong `[32, 1024]`, `__syncthreads()` nằm ngoài nhánh `if` (không deadlock), chỉ `tid == 0` ghi `partial_sums[blockIdx.x]` (không race condition), giải phóng đầy đủ `cudaFree` (không rò rỉ VRAM).
- **Commit/issue liên quan:** `82088b6`, `4a957c9`, `179ce0b`, `f1ec041`, `b8fd6df` (nhánh `feat/a1-and-baseline`, đã merge vào `dev` qua PR #2, #3).

### 3 — Cài đặt K-means CPU Baseline, Bộ kiểm thử tự động & Tài liệu tổng hợp TV1
- **Thời gian:** 2026-12-07
- **Người sử dụng:** Nguyễn Đình Chính (`chinhmaiuem`) — Thành viên 1
- **Công cụ/mô hình:** Antigravity (Google DeepMind) / Gemini
- **Mục đích:** Cài đặt `src/a2_kmeans/kmeans_cpu.cpp` khớp hợp đồng đã chốt với TV2 & TV3, viết bộ kiểm thử độ chính xác `tests/test_correctness.py` (đối chiếu `numpy` và `scikit-learn`), xuất ảnh `.png` cho 2 sơ đồ PCAM và tổng hợp tài liệu kỹ thuật phần TV1 (`docs/report_part_tv1.md`).
- **Prompt hoặc tóm tắt prompt:** Cài đặt Commit 5 (`kmeans_cpu.cpp`), chia nhỏ commit các phần còn lại của TV1 gồm `tests/test_correctness.py` (A1 & A2), ảnh sơ đồ PCAM `.png` và tài liệu hỗ trợ viết báo cáo.
- **Kết quả:** Hoàn thiện `kmeans_cpu.cpp`, `tests/test_correctness.py`, `docs/diagrams/pcam_a1.png`, `pcam_a2.png`, và `docs/report_part_tv1.md`.
- **Phần đã sử dụng:** Mã nguồn K-means tuần tự CPU, bộ unit test A1/A2, hình ảnh sơ đồ PCAM xuất 240 DPI và bản tổng hợp kỹ thuật TV1.
- **Chỉnh sửa của nhóm:** Đối chiếu chữ ký hàm thực tế trong `kmeans_init.cu` của TV2 (`origin/feat/a2-cuda-kernels`) và CLI trong `run_benchmark.py` của TV3 (`--k` chữ thường, 14 cột CSV); tự kiểm tra thị giác 2 ảnh `pcam_a1.png` và `pcam_a2.png` không bị tràn/chồng chữ; tự kiểm tra các ca biên cụm rỗng và $K=1$.
- **Kiểm chứng:**
  - Biên dịch sạch `kmeans_cpu.cpp` ghép trực tiếp với `kmeans_init.cu` của TV2 bằng `g++ -std=c++17 -O3 -Wall -Wextra` (0 lỗi, 0 warning).
  - Kiểm thử ca biên: $K = 1$ khớp chính xác `SSE = 20.0`; 10 điểm trùng nhau có cụm rỗng trả về `SSE = 0.0` và không `NaN`; đối chiếu bộ 300 điểm 3 cụm với `scikit-learn 1.5.2` khớp chính xác 6 chữ số thập phân (`6.733249 == 6.733249`).
  - Chạy `python tests/test_correctness.py` cục bộ: pass các test giao ước `.bin`/CSV và hàm sinh cụm `make_separated_blobs`; các ca test gọi binary CUDA (`a1_dot`, `a2_kmeans`) sẽ được chạy đầy đủ qua `make all && make test` trên Google Colab T4 ngay sau khi TV2 hoàn thiện và merge `main_kmeans.cu` cùng 2 kernel CUDA vào `dev`.
- **Commit/issue liên quan:** `fb421fc`, `484660e`, `d5ddc5b`, `a426daf`, `48262dd` (nhánh `feat/a1-and-baseline`).

### 4 — Rà soát chéo toàn nhóm & Sửa lỗi đồng bộ phần Thành viên 1
- **Thời gian:** 2026-12-14
- **Người sử dụng:** Nguyễn Đình Chính (`chinhmaiuem`) — Thành viên 1
- **Công cụ/mô hình:** Antigravity (Google DeepMind) / Gemini
- **Mục đích:** Rà soát lỗi tích hợp giữa 3 nhánh (`feat/a1-and-baseline`, `feat/a2-cuda-kernels`, `feat/data-benchmark`), xử lý ghi chú của TV2 về sai khác nhãn CPU khi dừng ở `max_iters`, sửa ngoại lệ `.gitignore` cho `tests/sample_data/*.bin`, và đồng bộ công thức bộ nhớ Shared Memory trên sơ đồ PCAM A2.
- **Prompt hoặc tóm tắt prompt:** Yêu cầu kiểm tra lỗi của cả 3 thành viên và sửa các lỗi thuộc nhánh `feat/a1-and-baseline` mà không gây xung đột khi gộp PR của TV2/TV3 vào `dev`.
- **Kết quả:** Cập nhật `src/a2_kmeans/kmeans_cpu.cpp` (bổ sung bước gán lại nhãn cuối cùng sau vòng lặp Lloyd), bổ sung `!tests/sample_data/*.bin` vào `.gitignore`, và đồng bộ `docs/diagrams/pcam_a2.drawio` + `pcam_a2.png` sang công thức `K*(8*D + 4) <= 48 KB` khớp `double` accumulator của TV2.
- **Phần đã sử dụng:** Hàm phụ trợ `nearest_cluster_cpu` và vòng gán lại nhãn cuối trong `kmeans_cpu.cpp`, quy tắc `.gitignore`, và bản vẽ `pcam_a2` cập nhật.
- **Chỉnh sửa của nhóm:** Giữ nguyên `Makefile` ở nhánh TV1 để tránh xung đột với thay đổi `A2_HEADERS` của TV2 khi Merge vào `dev`.
- **Kiểm chứng:**
  - Biên dịch `kmeans_cpu.cpp` + `kmeans_init.cu` của TV2 bằng `g++ -std=c++17 -O3 -Wall -Wextra -Werror` (0 lỗi, 0 warning).
  - Chạy lại đúng ca kiểm thử `max_iters = 1` do TV2 chỉ ra (`{0, 5, 6, 6, 6, 6, 10}`, $K=2$, tâm đầu `{0, 10}`): bản CPU giờ trả về đúng `centroids = {2.5, 6.8}`, `labels = {0, 1, 1, 1, 1, 1, 1}`, và **`SSE = 22.29`** — khớp 100% với 2 bản CUDA của TV2.
  - Xác nhận `.gitignore` bằng `git check-ignore -v` (chặn `data/customers_1m.bin`, cho phép `tests/sample_data/customers_small.bin`); xác thực XML của `pcam_a2.drawio` và kiểm tra thị giác ảnh `pcam_a2.png`.
- **Commit/issue liên quan:** `5840d73`, `b784e05`, `1e5880b` (nhánh `feat/a1-and-baseline`).
