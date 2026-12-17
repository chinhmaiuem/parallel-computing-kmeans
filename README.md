# Đồ án Lập trình Tính toán Song song

> **Công cụ thành viên 3:** xem [quy trình benchmark](docs/benchmark.md) và
> [notebook Colab](notebooks/benchmark_colab.ipynb). Có script sinh dữ liệu,
> runner, thống kê/biểu đồ và kiểm thử Python. Nhánh `feat/data-benchmark`
> đã tích hợp A2 CPU và cả hai bản CUDA. Xem [kiểm thử và CSV mẫu của TV2](docs/kmeans_handoff.md).
> [Báo cáo thực nghiệm TV3](output/pdf/report.pdf) · [Bảng và biểu đồ](results/tv3/analysis).
> Bản 300 vòng ngày 13/12 dùng seed 42 và ngưỡng 0,0001. Cả 54 nhóm A2 đã hội tụ trên commit `80d2f05`.
> CPU được sửa ngày 14/12. Dùng notebook mới để đo lại A2 và bổ sung A1 ở 10 triệu phần tử. [Mẫu đầu vào nhỏ](tests/sample_data/README.md).
> Chỉ số `efficiency` chuẩn hóa speedup tính toán theo 40 SM trên Tesla T4.
> Tái tạo kết quả từ CSV bằng `python scripts/report_tv3.py` sau khi cài thư viện Python.

Dự án cài đặt, phân tích thiết kế theo mô hình **PCAM** và đánh giá hiệu năng song song trên **CPU (C++17)** và **GPU (NVIDIA CUDA)** cho 2 bài toán gắn với bài toán ứng dụng **Phân khúc hành vi khách hàng Thương mại điện tử (Customer Segmentation)**:
1. **Bài A1 (Chung):** Tính tích vô hướng của 2 vector đặc trưng kích thước lớn (CPU tuần tự vs CUDA Shared Memory Reduction).
2. **Bài A2 (Riêng - Chủ đề 6):** Thuật toán phân cụm K-means song song cho dữ liệu hành vi khách hàng ($10^4, 10^5, 10^6$ khách hàng):
   - Hỗ trợ 2 phương pháp khởi tạo tâm: **Random** và **K-means++**.
   - Cài đặt và so sánh 2 chiến lược xử lý tranh chấp (race condition) khi cập nhật tâm cụm:
     - `atomicAdd` trực tiếp trên **Global Memory**.
     - Tích lũy cục bộ trên **Shared Memory** rồi **Reduction**.
   - Đo thời gian tách bạch từng giai đoạn: `I/O`, `Init`, `Host-Device Transfer (H2D/D2H)`, và `Kernel Compute`.
   - Đánh giá cả hiệu năng (**Speedup**, **Efficiency**) lẫn chất lượng hội tụ (**SSE/Inertia**, **số vòng lặp**).

---

## 1. Cấu trúc Thư mục

```text
.
├── Makefile                    # Biên dịch C++17 & CUDA (-O3)
├── README.md                   # Hướng dẫn cài đặt & tái lập thí nghiệm
├── CONTRIBUTIONS.md            # Phân công nhiệm vụ 3 thành viên
├── AI_USAGE.md                 # Nhật ký công khai sử dụng AI (tổng hợp)
├── include/                    # Header dùng chung (timer, CUDA_CHECK, I/O .bin)
├── src/
│   ├── a1_dot_product/         # Mã nguồn Bài A1
│   └── a2_kmeans/              # Mã nguồn Bài A2
├── scripts/                    # Script Python sinh dữ liệu, benchmark & vẽ biểu đồ
├── tests/                      # Bộ kiểm thử đối chiếu với scikit-learn
├── notebooks/                  # Notebook chạy trên Google Colab + Drive
├── results/                    # Dữ liệu CSV và biểu đồ kết quả
└── docs/                       # Sơ đồ PCAM (Draw.io), log AI (ai_logs/), Báo cáo & Slide
```

---

## 2. Môi trường đo trên Colab ngày 13/12/2026

| Thành phần | Thông số cấu hình |
| :--- | :--- |
| **Nền tảng chạy** | Google Colab (kết nối Google Drive lưu dữ liệu lớn) |
| **GPU** | NVIDIA Tesla T4 (16 GB GDDR6, Compute Capability `7.5` / `sm_75`) |
| **CPU** | Intel Xeon @ 2.00 GHz (1 lõi, 2 CPU logic theo máy ảo) |
| **RAM** | 12 GiB theo `free -h` |
| **Hệ điều hành** | Linux 6.6.159+ (Colab VM) |
| **Compiler & Cờ tối ưu** | nvcc 13.0.88, g++ 13.3.0, `-std=c++17 -O3 -arch=sm_75 --use_fast_math` |
| **Thư viện Python** | Python 3.13.18, NumPy 2.4.6, scikit-learn 1.6.1, pandas 2.2.3, Matplotlib 3.10.0 |

---

## 3. Hướng dẫn Cài đặt & Tái lập Thí nghiệm trên Google Colab

**Cách chạy đầy đủ.** Mở [notebook](notebooks/benchmark_colab.ipynb) trong Colab, chọn T4, `MODE="day_du"` và chạy tất cả các ô. `BRANCH="auto"` chọn nhánh đầu tiên có đủ công cụ theo thứ tự main, dev, feat/data-benchmark. Để cố định bản nộp, chọn nhánh cụ thể hoặc nhập SHA 40 ký tự của bản tương thích vào `REVISION`. SHA được ưu tiên hơn nhánh. Kiểm tra commit in ở ô chuẩn bị.

A1 gồm 4 quy mô, A2 gồm 3 quy mô. Phiên đầy đủ dự kiến 80 + 1.890 lượt đo, 394 lượt khởi động và xuất `analysis/report.pdf`, bảng CSV cùng biểu đồ tổng hợp trong ZIP. Các bước thủ công bên dưới dành cho chạy từng phần.

### Bước 1. Chọn nguồn và tải repo
Trong notebook Google Colab (chọn Runtime -> Change runtime type -> **T4 GPU**):

```bash
# Kiểm tra GPU và phiên bản CUDA
!nvidia-smi
!nvcc --version

# Nhập nhánh đã tích hợp công cụ đo, ví dụ feat/data-benchmark khi phát triển.
import subprocess
branch = input("Nhánh Git cần chạy (main, dev hoặc feat/data-benchmark) ").strip()
if branch not in {"main", "dev", "feat/data-benchmark"}:
    raise ValueError("Kiểm tra lại tên nhánh")
subprocess.run(["git", "clone", "--branch", branch, "https://github.com/chinhmaiuem/parallel-computing-kmeans.git"], check=True)
%cd parallel-computing-kmeans
!git rev-parse HEAD
```

### Bước 2: Cài đặt thư viện Python cần thiết
```bash
!pip install -q -r scripts/requirements.txt scikit-learn
```

### Bước 3: Biên dịch mã nguồn C++ / CUDA
```bash
!make clean && make all ARCH=sm_75
```

### Bước 4: Sinh dữ liệu tổng hợp (3 quy mô: $10^4, 10^5, 10^6$ điểm)
```bash
from google.colab import drive
drive.mount("/content/drive")
!python3 scripts/generate_data.py --output-dir /content/drive/MyDrive/parallel_project/data
```

### Bước 5: Kiểm thử độ chính xác (Unit Test)
```bash
!make test
```

### Bước 6: Chạy Benchmark tự động ($\ge 5$ lần/cấu hình) và Vẽ biểu đồ
```bash
!python3 scripts/run_benchmark.py --task a1 --sizes 10000 100000 1000000 10000000 --runs 5 --out results/raw/a1.csv
!python3 scripts/run_benchmark.py --task a2 --data-dir /content/drive/MyDrive/parallel_project/data --max-iters 300 --runs 5 --out results/raw/a2.csv
# Chỉ dùng 40 SM khi thiết bị đo là Tesla T4.
for task in ["a1", "a2"]:
    !python3 scripts/plot_results.py --input results/raw/{task}.csv --out-dir results/figures/{task} --resources 40 --resource-definition "Tesla T4 SM count, CPU/GPU compute speedup per SM"
```

---

## 4. Quy trình Git & Hướng dẫn Tạo nhánh cho Thành viên (GitHub Desktop)

Để đảm bảo mỗi thành viên có lịch sử commit riêng minh bạch và không gây xung đột code (Merge Conflict), cả nhóm thực hiện đúng 4 bước sau:

1. **Clone repo & kiểm tra tài khoản commit (làm 1 lần đầu):**
   - Mở **GitHub Desktop** $\rightarrow$ **File $\rightarrow$ Clone repository...** $\rightarrow$ chọn `chinhmaiuem/parallel-computing-kmeans`.
   - Vào **File $\rightarrow$ Options $\rightarrow$ Git** kiểm tra **Name** và **Email** khớp đúng tài khoản GitHub cá nhân của mình.
2. **Tạo nhánh riêng từ `dev` (không code trực tiếp lên `main` hay `dev`):**
   - Bấm **Current Branch** $\rightarrow$ chọn **`dev`** $\rightarrow$ bấm **Fetch origin / Pull origin** để lấy bản mới nhất.
   - Bấm **Current Branch $\rightarrow$ New Branch** và đặt đúng tên nhánh được phân công trong `CONTRIBUTIONS.md`:
     - Thành viên 1: `feat/a1-and-baseline`
     - Thành viên 2: `feat/a2-cuda-kernels`
     - Thành viên 3: `feat/data-benchmark`
   - Bấm **Publish branch** để đẩy nhánh lên GitHub.
3. **Code, ghi log AI & Commit thường xuyên:**
   - Chỉ chỉnh sửa các file thuộc phạm vi phụ trách của mình (và điền thông tin cá nhân vào dòng tương ứng trong `CONTRIBUTIONS.md`).
   - Mỗi lần dùng AI hỗ trợ, ghi ngay 1 mục (đủ 10 trường) vào file riêng của mình trong `docs/ai_logs/` (`tv1.md`, `tv2.md`, `tv3.md`).
   - Hoàn thành mỗi phần nhỏ $\rightarrow$ gõ **Summary** rõ nghĩa (VD: `feat: implement kmeans atomicAdd kernel`) $\rightarrow$ **Commit** $\rightarrow$ **Push origin**.
4. **Gửi bài vào `dev` (Pull Request):**
   - Khi xong một đầu việc, bấm **Create Pull Request** trên GitHub Desktop.
   - Trên GitHub Web, đổi nhánh đích (**`base:`**) thành **`dev`** (`base: dev <- compare: feat/...`) $\rightarrow$ bấm **Create pull request** để Nhóm trưởng kiểm tra và **Merge** (giữ chế độ mặc định *Create a merge commit*).
   - Khi cần lấy code mới nhất từ đồng đội về nhánh mình: đứng ở nhánh riêng $\rightarrow$ **Fetch origin** $\rightarrow$ **Branch $\rightarrow$ Merge into current branch...** $\rightarrow$ chọn **`dev`**.
