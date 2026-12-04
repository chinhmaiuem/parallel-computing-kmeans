# Quy trình dữ liệu và thực nghiệm — thành viên 3

## Trạng thái bàn giao (2026-12-04)

Đã triển khai công cụ Python, notebook Colab và kiểm thử công cụ. Chưa có
benchmark CUDA thực tế. Nhánh gốc `2031bc1` có A1 và header K-means nhưng chưa có
`main_kmeans.cu`, các kernel K-means và CPU K-means. Không dùng dữ liệu kiểm thử
để viết kết luận hiệu năng. Thành viên 3 cần đọc, hiểu, chạy lại và bảo vệ mã.

## Cài đặt và kiểm tra độc lập GPU

```bash
python -m pip install -r scripts/requirements.txt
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
python scripts/plot_results.py --input results/raw/a1.csv --out-dir results/figures/a1
```

A1 sinh hai vector qua `--n`, cùng seed giữa CPU và GPU. GPU dùng `--verify` để
ghi abs_error. Script chưa đặt ngưỡng sai số chấp nhận: kiểm tra abs_error cùng
độ lớn kết quả và phối hợp bộ test đúng đắn của thành viên 1 trước khi báo cáo.

## A2: giao diện dòng lệnh ĐỀ XUẤT, cần tích hợp với thành viên 2

Header CSV đã được quy định trong `src/a2_kmeans/kmeans.hpp`, nhưng CLI chưa có.
Runner hiện đề xuất giao diện sau; nếu chương trình cuối dùng tên cờ khác, sửa
`configurations()` trước khi chạy. Không khẳng định đã kiểm chứng tích hợp A2.

```bash
build/bin/a2_kmeans --input data/customers_n10000_d3.bin --algo cpu --k 8 --init random --block-size 128 --seed 42 --max-iters 100 --tol 0.0001 --header
```

`--algo`: cpu/cuda_atomic/cuda_shmem; `--init`: random/kmeans++.
Stdout phải có header và đúng một dòng CSV, stderr dành cho chẩn đoán.
Kết quả gồm algo,init,N,D,K,block_size,io_ms,init_ms,h2d_ms,compute_ms,d2h_ms,total_ms,iters,sse.
Mỗi backend phải dùng cùng quy tắc khởi tạo, seed, tol, max-iters; kiểm tra tâm khởi
tạo thực sự giống nhau trước khi kết luận so sánh chất lượng.

```bash
# Kiểm tra ma trận lệnh mà chưa cần executable; không tạo CSV kết quả.
python scripts/run_benchmark.py --data-dir data --out results/raw/a2-plan.csv --plan-only
# Chỉ chạy sau khi nhóm tích hợp đủ mã K-means:
make all ARCH=sm_75
python scripts/run_benchmark.py --data-dir data --runs 5 --out results/raw/a2.csv
python scripts/plot_results.py --input results/raw/a2.csv --out-dir results/figures/a2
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
- Efficiency E=S/p cần định nghĩa p có ý nghĩa. CUDA block size KHÔNG phải số
  core GPU. Mặc định không xuất efficiency. Nếu nhóm/giảng viên thống nhất p,
  dùng `--resources P --resource-definition "mô tả tài nguyên và giới hạn"`.
  So sánh CPU–GPU khác kiến trúc cần giải thích giới hạn của chuẩn hóa này.

Không đưa kết quả kiểm thử giả lập thành số liệu thực nghiệm. Chỉ commit CSV,
biểu đồ, môi trường và log thật đã rà soát; dữ liệu lớn sinh lại bằng script/Drive.
