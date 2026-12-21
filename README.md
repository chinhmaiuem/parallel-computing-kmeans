# Tích vô hướng và K-means song song trên Tesla T4

Đồ án Lập trình tính toán song song, chủ đề 6. A1 tính tích vô hướng trên CPU và CUDA. A2 phân cụm đặc trưng khách hàng tổng hợp bằng K-means tuần tự và hai phương án CUDA. Atomic cộng trực tiếp vào bộ nhớ toàn cục. Shared cộng theo block trước khi gộp kết quả toàn cục.

**[Báo cáo chính thức của phiên 17/12, 15 trang](output/pdf/report.pdf)** · [Mã LaTeX](docs/report.tex) · [Dữ liệu và nhật ký](results/tv3/2026-12-17/) · [Notebook Colab](notebooks/benchmark_colab.ipynb) · [Quy trình đo](docs/benchmark.md) · [Mẫu đầu vào](tests/sample_data/README.md)

## Kết quả mới nhất ngày 21/12/2026

[Phiên đo đầy đủ](results/tv3/2026-12-21/) · [CSV K lớn](results/tv3/2026-12-21/a2_k_lon/a2_k_lon.csv) · [Tải CSV và toàn bộ log K lớn](results/tv3/2026-12-21/a2_k_lon/a2_k_lon.zip) · [So sánh theo cặp](results/tv3/2026-12-21/a2_k_lon/pairs_n100000_d8.csv)

Phiên T4 tại commit `effb781` có 2.180 lượt đo. Trên cùng 100.000 điểm, 8 chiều, Atomic có thời gian tính toán thấp hơn Shared ở **17/18 cặp** với K = 32, 64, 128. Nếu tính tổng năm pha, Atomic nhanh hơn ở **16/18 cặp**. Báo cáo 15 trang và các số liệu dưới đây thuộc phiên 17/12.

## Kết quả ngày 17/12/2026

Phiên đầy đủ trên Tesla T4 dùng mã nguồn `22fbca6`, seed 42, ngưỡng `1e-4`, tối đa 300 vòng. Mỗi cấu hình chạy một lượt khởi động và 5 lượt đo. Có 16 cấu hình A1 và 378 cấu hình A2, tổng cộng **1.970 lượt đo**. Bản CPU trong phiên này đã gán lại nhãn theo tâm cuối.

- **A1** đạt tăng tốc tính toán tối đa 32,26× ở 10 triệu phần tử và 128 luồng/block. Cùng cấu hình đạt 0,995× khi tính tổng năm pha. Thời gian toàn tiến trình GPU bao gồm cả lệnh kiểm chứng bằng CPU.
- **A2** có 54/54 nhóm dừng theo ngưỡng sau 6–269 vòng, trung vị 26. CPU và hai bản CUDA trùng SSE ở độ chính xác lưu trong CSV. Trên một triệu điểm, cả 108 cấu hình GPU nhanh hơn CPU khi tính toàn tiến trình. Trên 10 nghìn điểm, CPU nhanh hơn cả 108 cấu hình GPU.

| A2, trung vị 162 cấu hình mỗi phương án | Compute | Tổng 5 pha | Cả tiến trình | Efficiency theo SM |
|---|---:|---:|---:|---:|
| Atomic | 13,30× | 8,79× | 0,892× | 0,3325 |
| Shared | 16,78× | 10,52× | 0,898× | 0,4195 |

Với từng phạm vi đo, lấy trung vị thời gian CPU chia trung vị thời gian GPU trên cùng bài toán. Mỗi ô tăng tốc trong bảng là trung vị của các tỷ số đã ghép. Tổng năm pha gồm I/O, khởi tạo, truyền sang GPU, tính toán và truyền về CPU. Wall tính cả các bước ngoài năm pha như khởi động tiến trình và đánh giá SSE.

**Efficiency** được định nghĩa là `E_SM = S_compute / 40` với 40 SM trên Tesla T4. Đây là mức tăng tốc so với CPU chuẩn hóa theo số SM, có thể vượt 1. Giá trị 0,4195 không cho biết GPU bận bao nhiêu phần trăm thời gian. Thay đổi số luồng/block vẫn giữ nguyên 40 SM. Để đánh giá khả năng mở rộng theo SM, cần các phép đo kiểm soát số SM tham gia và mốc một SM.

### Ảnh hưởng của D, K và block size

Shared có tổng năm pha thấp hơn Atomic ở **99/162 cặp**. Mỗi cặp dùng cùng dữ liệu, seed, N, D, K, cách khởi tạo và block. Mỗi mức dưới đây có 54 cặp. Ba hàng là ba cách phân nhóm cùng 162 cặp.

| Yếu tố | Các mức theo thứ tự | Số cặp Shared nhanh hơn theo từng mức |
|---|---|---|
| Số chiều D | 3 / 8 / 16 | 39 / 37 / 23 |
| Số cụm K | 4 / 8 / 16 | 44 / 36 / 19 |
| Luồng mỗi block | 128 / 256 / 512 | 39 / 39 / 21 |

![Tăng tốc tổng năm pha theo số chiều, số cụm và kích thước block](results/tv3/2026-12-17/report/factors.png)

Khi D và K cùng bằng 16, Shared nhanh hơn ở 3/18 cặp. Với mục tiêu giảm tổng năm pha, có thể thử Shared 128 luồng trước và đối chiếu Atomic khi D hoặc K lớn. Khảo sát dùng một seed nên chưa đánh giá độ ổn định của nghiệm qua nhiều lần chọn tâm khác nhau.

[Bảng theo tham số](results/tv3/2026-12-17/report/factors.csv) · [162 cặp](results/tv3/2026-12-17/report/pairs.csv) · [Hội tụ](results/tv3/2026-12-17/report/convergence.csv) · [Kiểm thử](results/tv3/2026-12-17/checks/)

## Tái tạo phân tích từ CSV có sẵn

Chạy tại thư mục gốc của phiên bản có báo cáo. Các bước sau không cần GPU. Tectonic chỉ cần cho bước biên dịch PDF từ LaTeX. Dùng Arial hoặc DejaVu Sans.

```bash
python -m pip install -r scripts/requirements.txt
python scripts/report_final.py
python -m unittest discover -s tests -p "test_*report*.py" -v
tectonic --outdir output/pdf docs/report.tex
```

Script kiểm tra SHA-256, tính lại thống kê và tạo các bảng, hình trong [report/](results/tv3/2026-12-17/report/). Nội dung và bảng trong LaTeX được biên soạn cho phiên 17/12. Nếu thay dữ liệu cần rà soát lại phần diễn giải. Mã benchmark `22fbca6` được dùng để **đo lại trên Colab**. Các tệp phục vụ báo cáo được bổ sung sau phiên đo.

Hai phiên ngày 13/12 cùng mã `80d2f05` chỉ dùng để đối chiếu 100 với 300 vòng. Lệnh `python scripts/report_tv3.py` tái tạo [phân tích lịch sử](results/tv3/README.md) riêng.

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

## 2. Môi trường đo trên Colab ngày 17/12/2026

| Thành phần | Thông số cấu hình |
| :--- | :--- |
| **Nền tảng chạy** | Google Colab, có tùy chọn sao lưu vào Drive |
| **GPU** | NVIDIA Tesla T4 (16 GB GDDR6, Compute Capability `7.5` / `sm_75`) |
| **CPU** | Intel Xeon @ 2.00 GHz (1 lõi, 2 CPU logic theo máy ảo) |
| **RAM** | 12 GiB theo `free -h` |
| **Hệ điều hành** | Linux 6.6.159+ (Colab VM) |
| **Compiler & Cờ tối ưu** | nvcc 13.0.88, g++ 13.3.0, `-std=c++17 -O3 -arch=sm_75 --use_fast_math` |
| **Thư viện Python** | Python 3.13.18, NumPy 2.4.6, scikit-learn 1.6.1, pandas 2.2.3, Matplotlib 3.10.0 |

---

## 3. Hướng dẫn Cài đặt & Tái lập Thí nghiệm trên Google Colab

**Cách chạy đầy đủ.** Mở [notebook](notebooks/benchmark_colab.ipynb) trong Colab, chọn T4, `MODE="day_du"`, `BRANCH="feat/data-benchmark"`, `REVISION=""` và chạy tất cả các ô. `BRANCH="auto"` chọn nhánh đầu tiên có đủ công cụ theo thứ tự main, dev, feat/data-benchmark. Để chạy đúng mã đã đo ngày 17/12, đặt `REVISION="22fbca6bf09d41316407ab456911054d126ec365"`. SHA được ưu tiên hơn nhánh. Kiểm tra commit in ở ô chuẩn bị.

A1 gồm 4 quy mô (10⁴ đến 10⁷), A2 gồm 3 quy mô (10⁴ đến 10⁶) với Random và K-means++. Bộ chính gồm 80 + 1.890 lượt đo. Ô 3b chạy thêm 210 lượt với K = 32, 64, 128 trên cùng tệp N = 100.000, D = 8. Tổng cộng 2.180 lượt đo và 436 lượt khởi động. Phần này bổ sung sau phiên 17/12 và không thay đổi số liệu báo cáo cũ.

ZIP cuối chứa bộ chính và thư mục riêng `a2_k_lon/` gồm `a2_k_lon.csv`, `a2_k_lon.logs/` cùng bảng so sánh sáu mức K. Nếu bật Drive, notebook còn sao lưu riêng `a2_k_lon.zip`. Xem [chi tiết ô 3b](docs/benchmark.md#k-lon). Các bước thủ công bên dưới dành cho chạy từng phần của bộ chính.

### Bước 1. Chọn nguồn và tải repo
Trong Colab, chọn Runtime → Change runtime type → **T4 GPU**. Các đoạn sau dùng ô Python, dành cho chạy thủ công.

```python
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
# Cố định mã nguồn trong bản clone mới của Colab.
subprocess.run(["git", "checkout", "--detach", "22fbca6bf09d41316407ab456911054d126ec365"], check=True)
!git rev-parse HEAD
```

### Bước 2: Cài đặt thư viện Python cần thiết
```python
!pip install -q -r scripts/requirements.txt scikit-learn
```

### Bước 3: Biên dịch mã nguồn C++ / CUDA
```python
!make clean && make all ARCH=sm_75
```

### Bước 4: Sinh dữ liệu tổng hợp (3 quy mô: $10^4, 10^5, 10^6$ điểm)
```python
from google.colab import drive
drive.mount("/content/drive")
!python3 scripts/generate_data.py --output-dir /content/drive/MyDrive/parallel_project/data
```

### Bước 5: Kiểm thử độ chính xác (Unit Test)
```python
!make test
```

### Bước 6: Chạy Benchmark tự động ($\ge 5$ lần/cấu hình) và Vẽ biểu đồ
```python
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
