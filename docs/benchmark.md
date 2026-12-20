# Quy trình dữ liệu và thực nghiệm — thành viên 3

## Trạng thái tích hợp (2026-12-17)

Nhánh `feat/data-benchmark` đã có A1 và ba phiên bản A2 (CPU, CUDA Atomic,
CUDA Shared Memory). [Bàn giao của TV2](kmeans_handoff.md) ghi lại lượt kiểm thử
trên T4. CSV mẫu 15 dòng chỉ dùng ở chế độ `mau`. Xem [báo cáo TV3](../output/pdf/report.pdf)
và [kết quả đo](../results/tv3/README.md) để phân tích phiên đầy đủ.

**Bản chính** dùng `max_iters=300`, `tol=1e-4` và seed 42. Đây là mặc định
của notebook và runner TV3. Nếu gọi trực tiếp chương trình C++ phải truyền
`--max-iters 300` vì mặc định CLI gốc là 100. Hai nhóm từng chạm giới hạn cũ
đều có N=1.000.000, D=3, K=16. Random cần 175 vòng và K-means++ cần 269 vòng.

Phiên ngày 17/12 dùng `22fbca6` với CPU gán lại nhãn theo tâm cuối trong `compute_ms`. Cả 54 nhóm dừng trước giới hạn, số vòng từ 6 đến 269 và SSE khớp theo độ chính xác lưu trong CSV. Hai phiên 13/12 dùng `80d2f05` chỉ để đối chiếu hai giới hạn trên cùng phiên bản CPU cũ.

## Chạy Colab và đọc kết quả

Trong [notebook](../notebooks/benchmark_colab.ipynb), giữ mặc định `BRANCH="feat/data-benchmark"` và `REVISION=""` cho đợt K lớn. Có thể chọn `auto` để ưu tiên main, dev rồi feat/data-benchmark có đầy đủ công cụ. Nếu nhập `REVISION`, notebook dùng SHA 40 ký tự đó và dừng khi thiếu công cụ, không chuyển sang nhánh khác. Kiểm tra commit ở ô chuẩn bị. Các commit trước khi có `session_figures.py` cần dùng notebook cùng thời điểm.

| Chế độ | A1 | A2 | Lượt khởi động |
|---|---:|---:|---:|
| day_du | 16 cấu hình × 5 = 80 | 378 × 5 = 1.890 chính và 42 × 5 = 210 K lớn | 436 |
| nhanh | 10 lượt | 30 lượt | 8 |
| mau | Bỏ qua | Đọc CSV 15 dòng của TV2 | 0 |

Mỗi đợt thành công được sao lưu vào Drive nếu bật `SAVE_DRIVE`. Khi phiên còn hoạt động có thể chạy lại ô thu thập. Không ghép đợt đo từ máy ảo khác. Phiên 17/12 mất khoảng 30 phút 32 giây từ lúc tạo phiên đến khi ghi index. Thời gian phụ thuộc máy ảo. Để chạy đúng mã gốc, đặt `REVISION="22fbca6bf09d41316407ab456911054d126ec365"`.

Trong ZIP mới của `day_du`, xem `analysis/report.pdf`, `a1_scaling.png`, `a2_scaling.png`, `initialization.png` và các bảng cùng thư mục. Khi cần, giải nén ZIP ở một thư mục mới và chạy `python scripts/session_figures.py DUONG_DAN_THU_MUC_PHIEN` để tạo lại từ một phiên đầy đủ. Kiểm tra `a2_review.csv` trước khi kết luận. Giữ nguyên thư mục phiên trong Git, kể cả các file thuộc `analysis_sha256`.

<a id="k-lon"></a>
## Đo bổ sung K lớn trong cùng phiên

Ô 3b của `day_du` dùng bản sao duy nhất của `customers_n100000_d8.bin` trong thư mục `data_k_lon`. Notebook kiểm tra SHA-256 của dữ liệu và chương trình A2 với đợt chính. Giữ seed 42, Random và K-means++, block 128/256/512, ngưỡng 0,0001 và giới hạn 300 vòng. Ba giá trị K = 32, 64, 128 tạo 42 cấu hình, 42 lượt khởi động và 210 lượt đo. Phiên 17/12 chưa có các lượt bổ sung này.

- ZIP cuối chứa `a2_k_lon/a2_k_lon.csv` và toàn bộ `a2_k_lon/a2_k_lon.logs/`. Nếu bật Drive, mở `a2_k_lon.zip` để lấy riêng phần này. Khi gặp lỗi và phiên còn hoạt động, chạy lại ô 3b trước khi xuất ZIP.
- Bảng `summary_n100000_d8.csv` và `pairs_n100000_d8.csv` ghép sáu mức K trên đúng ma trận này. Với từng K, so trung vị 5 lượt của Atomic và Shared theo từng cách khởi tạo và block, tổng cộng 6 cặp. Đọc riêng `atomic_wins_compute_ms` và `atomic_wins_total_ms`. Cột `review` đánh dấu trường hợp chạm giới hạn hoặc lệch SSE trên 0,1%. Kiểm tra các dòng đó trước khi kết luận.
- `a2.csv`, `a2_quality.csv`, `analysis/report.pdf` và thống kê chính vẫn dành cho K = 4, 8, 16. Kiểm tra `index.json` mục `a2_k_lon` khi nhận ZIP.

## Cài đặt và kiểm tra độc lập GPU

```bash
python -m pip install -r scripts/requirements.txt scikit-learn
python -m unittest discover -s tests -p test_data_pipeline.py -v
python scripts/generate_data.py --output-dir data --sizes 10000 100000 1000000 --dims 3 8 16
```

Mẫu 100 điểm, 3 chiều đã có trong [tests/sample_data](../tests/sample_data/README.md), kèm CSV, SHA-256 và lệnh tạo lại.
Không cần tải dữ liệu khách hàng thật. Các đặc trưng dương có độ lệch được sinh
từ hỗn hợp lognormal. Các cột là đặc trưng tổng hợp, chưa gắn đơn vị nghiệp vụ RFM.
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

Mặc định A1 đo 10 nghìn, 100 nghìn, 1 triệu và 10 triệu phần tử. Đổi bằng `--sizes` trong runner A1. A1 sinh hai vector qua `--n`, cùng seed giữa CPU và GPU. GPU dùng `--verify` để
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

Với A2, chọn `--sizes` ở bước sinh dữ liệu. Runner đọc N,D từ các file .bin trong thư mục đầu vào. Mặc định khảo sát N=10^4,10^5,10^6; D=3,8,16 từ dữ liệu; K=4,8,16;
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
- Phiên 17/12 ghi `resources: 40`. Chỉ hai phiên ngày 13/12 ghi `resources: null` vì lúc đó nhóm chọn p sau khi đo.

## Đọc kết quả báo cáo

Chạy `python scripts/report_final.py` từ gốc repo để kiểm tra bảng và dựng hình ngày 17/12. Biên dịch bằng `tectonic --outdir output/pdf docs/report.tex`. Lệnh `python scripts/report_tv3.py` dành riêng cho hai phiên 13/12.

- [Bảng tham số](../results/tv3/2026-12-17/report/factors.csv) lấy trung vị của 54 tỷ số CPU/GPU ở mỗi mức N, D, K hoặc block cho từng phương án. Chỉ số `speedup_wall_ms` tính cả khởi động tiến trình, đánh giá SSE ở A2 và kiểm chứng CPU ở A1. Bước cộng các tổng block A1 trên host nằm ngoài Compute và Total.
- [Bảng so cặp](../results/tv3/2026-12-17/report/pairs.csv) ghép Atomic và Shared theo cùng dữ liệu, seed, N, D, K, cách khởi tạo và block. `atomic_over_shared` là tỷ số trung vị Total của Atomic chia trung vị Total của Shared. Lớn hơn 1 nghĩa là Shared nhanh hơn. Tỷ số này khác phép chia hai trung vị speedup đã tổng hợp.
- Không suy ra mức sử dụng GPU từ Efficiency hoặc một ảnh chụp `nvidia-smi`. Phiên ngày 17/12 không lưu chuỗi đo mức sử dụng liên tục. Khi p cố định, thứ tự theo Efficiency giống thứ tự theo Compute speedup.

Không đưa kết quả kiểm thử giả lập thành số liệu thực nghiệm. Chỉ commit CSV,
biểu đồ, môi trường và log thật đã rà soát; dữ liệu lớn sinh lại bằng script/Drive.
