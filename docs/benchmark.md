# Quy trình dữ liệu và thực nghiệm — thành viên 3

## Trạng thái tích hợp (2026-12-13)

Nhánh `feat/data-benchmark` đã có A1 và ba phiên bản A2 (CPU, CUDA Atomic,
CUDA Shared Memory). [Bàn giao của TV2](kmeans_handoff.md) ghi lại lượt kiểm thử
trên T4. CSV mẫu 15 dòng chỉ dùng ở chế độ `mau`. Xem [báo cáo TV3](../output/pdf/report.pdf)
và [kết quả đo](../results/tv3/README.md) để phân tích phiên đầy đủ.

**Bản chính** dùng `max_iters=300`, `tol=1e-4` và seed 42. Đây là mặc định
của notebook và runner TV3. Nếu gọi trực tiếp chương trình C++ phải truyền
`--max-iters 300` vì mặc định CLI gốc là 100. Hai nhóm từng chạm giới hạn cũ
đều có N=1.000.000, D=3, K=16. Random cần 175 vòng và K-means++ cần 269 vòng.
Khi số vòng lặp chạm `max_iters`, cần kiểm tra lại cách gán nhãn theo tâm cuối
trước khi so sánh SSE của CPU và GPU.

## Cài đặt và kiểm tra độc lập GPU

```bash
python -m pip install -r scripts/requirements.txt scikit-learn
python -m unittest discover -s tests -p test_data_pipeline.py -v
python scripts/generate_data.py --output-dir data --sizes 10000 100000 1000000 --dims 3 8 16
```

Mẫu nhỏ tái lập: dùng `--output-dir data/small --sizes 32 --dims 3 --clusters 4`.
Không cần tải dữ liệu khách hàng thật. Các đặc trưng dương có độ lệch được sinh
từ hỗn hợp lognormal, mô phỏng RFM khi D=3 và đặc trưng hành vi tổng hợp khi D>3.
Đây không phải dữ liệu kinh doanh đã xác thực. Chuẩn hóa z-score theo từng cột
để tránh một đặc trưng chi phối khoảng cách Euclid. Manifest lưu seed, trung bình,
độ lệch chuẩn và SHA-256. Cùng phiên bản NumPy, cấu hình và seed cho dữ liệu tái lập.
Số cụm sinh dữ liệu mặc định 8; K khảo sát không bắt buộc bằng số cụm sinh.

Binary khớp `include/common.hpp`: 2 int32 little-endian N,D; tiếp theo N*D
float32 little-endian theo row-major. Không thêm header văn bản hoặc nhãn.

## A1: giao diện đã có trong mã nguồn

```bash
make a1 ARCH=sm_75
python scripts/run_benchmark.py --task a1 --runs 5 --out results/raw/a1.csv
python scripts/plot_results.py --input results/raw/a1.csv --out-dir results/figures/a1 --resources 40 --resource-definition "Tesla T4 SM count, CPU/GPU compute speedup per SM"
```

A1 sinh hai vector qua `--n`, cùng seed giữa CPU và GPU. GPU dùng `--verify` để
ghi abs_error. Script chưa đặt ngưỡng sai số chấp nhận: kiểm tra abs_error cùng
độ lớn kết quả và phối hợp bộ test đúng đắn của thành viên 1 trước khi báo cáo.

## Chạy A2 trên GPU Tesla T4

Các tham số của runner khớp với [giao diện A2](kmeans_cli.md) trong
`src/a2_kmeans/main_kmeans.cu`. Đổi `ARCH` nếu dùng GPU khác.

```bash
make a2 ARCH=sm_75
build/bin/a2_kmeans --input data/customers_n10000_d3.bin --algo cpu --k 8 --init random --block-size 128 --seed 42 --max-iters 300 --tol 0.0001 --header
```

`--algo`: cpu/cuda_atomic/cuda_shmem; `--init`: random/kmeans++.
Stdout phải có header và đúng một dòng CSV, stderr dành cho chẩn đoán.
Kết quả gồm algo,init,N,D,K,block_size,io_ms,init_ms,h2d_ms,compute_ms,d2h_ms,total_ms,iters,sse.
Mỗi backend phải dùng cùng quy tắc khởi tạo, seed, tol, max-iters; kiểm tra tâm khởi
tạo thực sự giống nhau trước khi kết luận so sánh chất lượng.

```bash
# Kiểm tra ma trận lệnh mà chưa cần executable; không tạo CSV kết quả.
python scripts/run_benchmark.py --data-dir data --out results/raw/a2-plan.csv --plan-only
# Kiểm tra cả hai bài và giao diện A2 trước khi đo.
make test ARCH=sm_75
python tests/test_kmeans_cli.py
python scripts/run_benchmark.py --data-dir data --max-iters 300 --runs 5 --out results/raw/a2.csv
python scripts/plot_results.py --input results/raw/a2.csv --out-dir results/figures/a2 --resources 40 --resource-definition "Tesla T4 SM count, CPU/GPU compute speedup per SM"
```

Mặc định khảo sát N=10^4,10^5,10^6; D=3,8,16 từ dữ liệu; K=4,8,16;
hai khởi tạo; GPU block=128,256,512. CPU chỉ đo một cấu hình mỗi tổ hợp.
Có một lần warm-up riêng bị loại khỏi thống kê, rồi ít nhất 5 tiến trình đo.
Mỗi tiến trình GPU A1 vẫn tự khởi tạo ngữ cảnh CUDA ngoài vùng đo. `wall_ms`
đo toàn bộ tiến trình kể cả khởi động/verification, không thay thế `total_ms`.
Không đặt các lần chạy đồng thời vì gây tranh chấp tài nguyên.

Mỗi lần chạy dùng tên đầu ra mới. Runner từ chối ghi đè, dừng khi exit khác 0,
timeout hoặc CSV sai; giữ log và dữ liệu đã thu. Thư mục `.logs` lưu môi trường,
lệnh, SHA executable/dataset, phiên bản thư viện và stdout/stderr. Kiểm tra
`environment.json: status=complete` trước khi sử dụng kết quả. Bổ sung lệnh build,
cờ tối ưu và thông tin RAM/CPU nếu công cụ tự thu không khả dụng trên hệ điều hành.
Đối chiếu với `Makefile` thực tế; không mặc định máy đo luôn là T4.

## Thống kê và diễn giải

- Mỗi nhóm cấu hình: median, min, max, Q1, Q3, IQR=Q3-Q1. Không trộn seed,
  dataset, N,D,K, init. Từ chối run trùng hoặc nhóm dưới 5 lần đo.
- Speedup compute = median CPU compute / median GPU compute; tương tự total.
  Chỉ ghép baseline có cùng cấu hình; thời gian bằng 0 sau làm tròn cho giá trị
  thiếu thay vì vô cực. Nên đo dữ liệu lớn hơn nếu gặp giới hạn độ phân giải.
- `total_ms` trong header là tổng 5 pha, không phải thời gian toàn tiến trình.
  Biểu đồ phân rã là tổng median từng pha, có thể khác median tổng thời gian.
- SSE và số vòng lặp được báo cáo cùng tốc độ; chưa tự xác nhận thuật toán đúng.
- Với Tesla T4, dùng `p = 40` theo [NVIDIA Turing GPU Architecture, phụ lục A](https://www.nvidia.com/content/dam/en-zz/Solutions/design-visualization/technologies/turing-architecture/NVIDIA-Turing-Architecture-Whitepaper.pdf#page=66).
  Cột `efficiency` của các dòng GPU bằng `speedup_compute_ms / 40`. Để trống dòng CPU.
  Đây là speedup chuẩn hóa theo SM, có thể vượt 1 do so sánh CPU với GPU.
  Đo hiệu suất mở rộng GPU cần thêm mốc một SM. Thay đổi block size không đổi số SM.
  Notebook chỉ áp dụng quy ước này với một GPU T4. Trên GPU khác, bỏ hai tùy chọn
  `--resources` và `--resource-definition` trong lệnh vẽ ở trên.
- Nhật ký phiên gốc vẫn ghi `resources: null` vì p được chọn sau khi đo.
  Chạy `python scripts/report_tv3.py` để tính lại các bảng và hình từ CSV lưu trong repo.
  Để biên dịch lại PDF, tạo thư mục `output/pdf` nếu cần rồi chạy
  `tectonic --outdir output/pdf docs/report.tex` từ thư mục gốc của repo.

Không đưa kết quả kiểm thử giả lập thành số liệu thực nghiệm. Chỉ commit CSV,
biểu đồ, môi trường và log thật đã rà soát; dữ liệu lớn sinh lại bằng script/Drive.
