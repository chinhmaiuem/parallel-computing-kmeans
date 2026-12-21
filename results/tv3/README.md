# Thực nghiệm K-means và tích vô hướng trên Tesla T4

## Phiên mới nhất ngày 21/12/2026

[Phiên T4 trên mã `effb781`](2026-12-21/) gồm 80 lượt A1, 1.890 lượt A2 chính và 210 lượt K lớn. [Tải CSV và log K lớn](2026-12-21/a2_k_lon/a2_k_lon.zip) hoặc [xem 36 cặp trên cùng ma trận](2026-12-21/a2_k_lon/pairs_n100000_d8.csv). Giữ riêng kết quả của từng phiên.

## Phiên dùng trong báo cáo ngày 17/12/2026

[Báo cáo đầy đủ](../../output/pdf/report.pdf) sử dụng [phiên 300 vòng ngày 17/12](2026-12-17/) đo trên mã nguồn `22fbca6bf09d41316407ab456911054d126ec365`. Phiên gồm 80 lượt A1 và 1.890 lượt A2, sau 394 lượt khởi động. Hai phiên cũ vẫn ở `100/` và `300/` để đối chiếu giới hạn dừng trên cùng mã cũ.

| Dữ liệu | Mục đích |
|---|---|
| [Phiên](2026-12-17/session.json), [chỉ mục](2026-12-17/index.json), [môi trường](2026-12-17/environment.json) | Tham số, mã băm, phần trích môi trường từ đợt A1 và phiên bản thư viện |
| [A1](2026-12-17/a1.csv), [A2](2026-12-17/a2.csv), [SSE](2026-12-17/a2_quality.csv), [rà soát](2026-12-17/a2_review.csv) | Bốn CSV nguyên gốc. Bảng rà soát chỉ có tiêu đề vì không có nhóm bị đánh dấu |
| [A1 theo cấu hình](2026-12-17/a1_figures/summary.csv), [A2 theo cấu hình](2026-12-17/a2_figures/summary.csv) | Trung vị, min, max, Q1, Q3, IQR, speedup và Efficiency |
| [Kiểm thử và lệnh biên dịch](2026-12-17/checks/), [manifest dữ liệu](2026-12-17/batches/) | Log Colab và thông số của chín ma trận đầu vào |
| [Phân tích Colab gốc](2026-12-17/analysis/) | Tám tệp giữ nguyên từ ZIP, gồm bản tóm tắt tự động ba trang |
| [Phân tích bổ sung](2026-12-17/report/) | Biểu đồ, 54 nhóm hội tụ, 162 cặp GPU và 12 hàng tổng hợp theo N, D, K, block |

Tại thư mục gốc, chạy `python -m pip install -r scripts/requirements.txt` rồi `python scripts/report_final.py`. Script kiểm tra 12 mã băm của các tệp được ghi trong index, tính lại thống kê và chỉ ghi vào `2026-12-17/report/`. Để giữ mã băm, chỉ chạy `session_figures.py` trên **bản sao** của phiên. Các tệp stdout/stderr từng lượt và ZIP đầy đủ được giữ ngoài Git.

Trong [factors.csv](2026-12-17/report/factors.csv), mỗi hàng có 54 cặp ghép cùng dữ liệu, seed, N, D, K, cách khởi tạo và block. Cột `shared_wins` đếm cặp Shared có trung vị Total nhỏ hơn Atomic. `median_atomic_over_shared` là trung vị tỷ số trực tiếp giữa hai thời gian. Các cột speedup dùng CPU làm mốc. `efficiency` bằng speedup Compute chia 40, chỉ áp dụng cho GPU T4. Xem [cách diễn giải](../../docs/benchmark.md).

## Đối chứng ngày 13/12/2026

Hai phiên dưới đây dùng `80d2f05` trước khi CPU gán lại nhãn theo tâm cuối. Chỉ so sánh giới hạn 100 và 300 vòng trong hai phiên này. Không trộn với ngày 17/12 hoặc gộp thành 10 lượt.

| Thư mục | Phiên Colab gốc (UTC) | Mục đích |
|---|---|---|
| [300](300/) | `tv3_day_du_20261213T083720Z_lueb91on.zip` | Phiên đối chứng, 54/54 nhóm A2 dừng trước giới hạn |
| [100](100/) | `tv3_day_du_20261213T080459Z_1uyqxnzq.zip` | Khảo sát ban đầu, 2/54 nhóm chạm giới hạn |
| [analysis](analysis/) | Tính lại từ các CSV | Bảng thống kê, so sánh và biểu đồ |

Mỗi thư mục phiên giữ nguyên bốn CSV, `session.json` và `index.json` từ ZIP. Lệnh biên dịch của phiên 300 ngày 13/12 nằm trong [300/build.txt](300/build.txt). Hai phiên cùng dùng commit `80d2f05`, seed 42, cùng 9 manifest dữ liệu và ngưỡng 0,0001. SHA-256 từng CSV nằm trong index của phiên đó. Các tệp ZIP đầy đủ và log theo lượt nằm ngoài repo.

### Tái tạo bảng và biểu đồ ngày 13/12

```bash
python -m pip install -r scripts/requirements.txt
python scripts/report_tv3.py
```

- [A1](analysis/a1_summary.csv) và [A2](analysis/a2_summary.csv) có median, min, max, Q1, Q3, IQR và hai loại speedup theo cấu hình. Mỗi cấu hình gồm 5 lượt đo sau khi loại lượt khởi động.
- [So sánh giới hạn](analysis/limits.csv) ghép cùng dữ liệu, seed, N, D, K, cách khởi tạo, bản cài đặt, block và số thứ tự lượt. Bảng ghi trung vị của mỗi cấu hình. Lọc `iters_100 = 100` để thấy 14 cấu hình thuộc 2 nhóm cần chạy thêm.
- [Tốc độ và S/40](analysis/scaling.png) cùng [số vòng](analysis/convergence.png) minh họa bản 300.
- [Đồ thị thời gian](analysis/runtime.png) và [bảng theo quy mô](analysis/wall_by_size.csv) đối chiếu tốc độ tính theo toàn bộ tiến trình A2. Cột `gpu_wins` đếm cấu hình có trung vị Wall của GPU thấp hơn CPU tương ứng.
- [Biểu đồ khởi tạo](analysis/initialization.png) và [27 cặp CPU](analysis/initialization.csv) so sánh Random với K-means++ trên từng tổ hợp N, D, K, cùng seed và dữ liệu.
- Trong hai ZIP ngày 13/12, `resources` còn trống vì nhóm chọn p sau khi đo. Bảng phân tích dùng `efficiency = speedup_compute_ms / 40` cho GPU theo [quy ước T4](../../docs/benchmark.md). Giá trị trống trên CPU là có chủ đích. 6/324 cấu hình GPU A2 vượt 1 vì mốc so sánh là CPU. Không diễn giải tỷ số này như tỷ lệ sử dụng phần cứng.

## SHA-256 của ZIP gốc

```text
298eff428ec1f50651a035836afc1fe4c8e17bdfa13e8eaa318eb228b7a75a9d  tv3_day_du_20261217T142404Z_n4avftei.zip
f0bb7302b6937157785beb7e677834b3b3c20610a4b7a562005c9cc2dd9a9fcb  tv3_day_du_20261213T083720Z_lueb91on.zip
747b1b185661bb5dd74fb25bf07c5fa6e3cd93d003fa6c4c92e767f57fe92df5  tv3_day_du_20261213T080459Z_1uyqxnzq.zip
```
