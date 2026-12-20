# Bảng Phân công Nhiệm vụ Thành viên (CONTRIBUTIONS)

## 1. Thông tin Nhóm & Đề tài
- **Môn học:** Lập trình tính toán song song
- **Chủ đề ứng dụng:** **Phân khúc hành vi khách hàng Thương mại điện tử (Customer Segmentation)** trên GPU CUDA
  - **Bài A1 (Chung):** Tính tích vô hướng của 2 vector đặc trưng kích thước lớn (CPU tuần tự vs CUDA Shared Memory Reduction).
  - **Bài A2 (Riêng - Chủ đề 6):** Phân cụm K-means song song cho dữ liệu hành vi khách hàng ($N = 10^4, 10^5, 10^6$ khách hàng, đa chiều đặc trưng $D$, số phân khúc $K$) với 2 cách khởi tạo (**Random**, **K-means++**) và 2 phương án xử lý race condition (**Global Memory `atomicAdd`** vs **Shared Memory + Reduction**).

## 2. Phân công Vai trò & Nhiệm vụ

| STT | Họ và Tên | MSSV | Tài khoản GitHub | Vai trò chính | Nhánh Git phụ trách | Nhiệm vụ & Sản phẩm phụ trách |
| :---: | :--- | :--- | :--- | :--- | :--- | :--- |
| 1 | Nguyễn Đình Chính | 20237306 | `chinhmaiuem` | **Nhóm trưởng, Kiến trúc PCAM & Bài A1** | `feat/a1-and-baseline`, `docs/pcam` | - Quản lý Repo GitHub, duyệt Pull Request vào `dev`/`main`, theo dõi tiến độ trên GitHub Projects.<br>- Viết khung header giao ước (`include/common.hpp`, `include/timer.hpp`, `src/a2_kmeans/kmeans.hpp`) và `Makefile`.<br>- Thiết kế sơ đồ 4 bước **PCAM** (Draw.io) cho Bài A1 và Bài A2.<br>- Cài đặt trọn vẹn **Bài A1** (CPU `C++17` + CUDA) và **K-means tuần tự CPU** (`kmeans_cpu.cpp`).<br>- Viết bộ Unit Test (`tests/test_correctness.py`) đối chiếu tâm cụm & SSE giữa CPU, CUDA và `scikit-learn`. |
| 2 | *[Đinh Công Khang]* | *[20237351]* | `@[DinhCongKhang2005]` | **Phụ trách CUDA & Tối ưu hóa (Bài A2)** | `feat/a2-cuda-kernels` | - Cài đặt 2 phương pháp khởi tạo tâm: **Random** và **K-means++** (`kmeans_init.cu`).<br>- Cài đặt K-means song song CUDA biến thể **Global Memory `atomicAdd`** (`kmeans_cuda_atomic.cu`).<br>- Cài đặt K-means song song CUDA biến thể **Shared Memory cục bộ + Reduction** (`kmeans_cuda_shmem.cu`).<br>- Tích hợp đo thời gian tách bạch 4 pha (`I/O`, `Init`, `H2D/D2H`, `Kernel Compute`) bằng `cudaEvent` & `std::chrono` trong `main_kmeans.cu`. |
| 3 | Nguyễn Văn Thành Huy | 20237347 | `huyng5555` | **Phụ trách Dữ liệu, Benchmark & Tài liệu** | `feat/data-benchmark`, `docs/report` | - Viết script sinh dữ liệu tổng hợp mô phỏng **hành vi khách hàng** (RFM / đa chiều) ở 3 quy mô $10^4, 10^5, 10^6$ khách hàng xuất ra `.bin` (`scripts/generate_data.py`).<br>- Viết script chạy thực nghiệm tự động $\ge 5$ lần/cấu hình trên Google Colab T4, xuất `.csv` (`scripts/run_benchmark.py`).<br>- Viết script tính thống kê (**Median, Min-Max, IQR**) và vẽ biểu đồ Speedup, Efficiency, phân rã thời gian, SSE (`scripts/plot_results.py`).<br>- Hoàn thiện Notebook Colab, `README.md`, `AI_USAGE.md`, Báo cáo LaTeX & Slide thuyết trình. |

> **Ghi chú:** Các thành viên cập nhật đầy đủ Họ tên, MSSV, tài khoản GitHub và ghi nhận lịch sử commit có ý nghĩa trên nhánh riêng trước khi tạo Pull Request vào `dev`.

## Tiến độ thành viên 3 — 2026-12-17

- Đã đồng bộ cách gán nhãn cuối của CPU, bổ sung [dữ liệu mẫu](tests/sample_data/), thêm lựa chọn nhánh và SHA cho Colab, tách quy mô A1/A2 và tự động xuất PDF cùng biểu đồ theo phiên.
- Đã [đo lại trên T4](results/tv3/2026-12-17/) với mã `22fbca6` sau bản sửa CPU. Phiên gồm 80 lượt A1 (tới 10 triệu phần tử) và 1.890 lượt A2, giới hạn 300 vòng. Đã cập nhật [báo cáo](output/pdf/report.pdf) và README.

## Lịch sử tiến độ thành viên 3 — 2026-12-13

- Hoàn thành hai phiên đo trên Tesla T4 với giới hạn 100 và 300 vòng. Dùng [kết quả 300 vòng](results/tv3/300/) để đối chiếu giới hạn 100 vòng trên cùng mã cũ.
- Phân tích tốc độ, SSE, hội tụ và tốc độ chuẩn hóa theo 40 SM. Đã có [báo cáo thực nghiệm TV3](output/pdf/report.pdf), mã LaTeX và [dàn ý thuyết trình](docs/slides_outline.md).
- Nhóm còn cần tổng hợp báo cáo chung và slide. Thành viên 3 tự bổ sung họ tên và MSSV.

## Lịch sử tiến độ thành viên 3 — 2026-12-04

- Tài khoản: `huyng5555`; họ tên và MSSV do thành viên tự bổ sung.
- Công cụ được triển khai với hỗ trợ Codex: sinh dữ liệu `.bin` và manifest,
  runner A1/A2, lưu log/môi trường, thống kê median/min-max/IQR, speedup,
  biểu đồ thời gian/SSE và efficiency có định nghĩa tài nguyên tường minh.
- Bổ sung kiểm thử công cụ, notebook Colab, hướng dẫn tái lập, bản thảo LaTeX
  và dàn ý thuyết trình. Đây chưa phải báo cáo/slide kết quả hoàn chỉnh.
- Tại mốc 04/12, nhóm đang chuẩn bị tích hợp CLI A2 và đo CUDA. Kết quả thực nghiệm được ghi ở mốc 13/12 phía trên.
- Thành viên cần tự rà soát, hiểu mã và chạy lại trước khi xác nhận đóng góp cuối cùng.
