# Thực nghiệm trên Tesla T4 ngày 13/12/2026

**Bản chính là phiên 300 vòng.** [Báo cáo](../../output/pdf/report.pdf) dùng 60 lượt A1 và 1.890 lượt A2 của phiên này. Phiên 100 vòng chỉ dùng để đối chiếu giới hạn dừng. Không gộp hai phiên làm 10 lần đo.

Các phép đo thuộc commit `80d2f05`, trước khi TV1 bổ sung gán nhãn cuối cho CPU ngày 14/12 ở `5840d73`. Cần đo lại A2 để đánh giá bản sửa. Script từ chối ghép kết quả 100 và 300 vòng từ hai commit khác nhau.

| Thư mục | Phiên Colab gốc (UTC) | Mục đích |
|---|---|---|
| [300](300/) | `tv3_day_du_20261213T083720Z_lueb91on.zip` | Phiên chính, 54/54 nhóm A2 dừng trước giới hạn |
| [100](100/) | `tv3_day_du_20261213T080459Z_1uyqxnzq.zip` | Khảo sát ban đầu, 2/54 nhóm chạm giới hạn |
| [analysis](analysis/) | Tính lại từ các CSV | Bảng thống kê, so sánh và biểu đồ |

Mỗi thư mục phiên giữ nguyên bốn CSV, `session.json` và `index.json` từ ZIP. Lệnh biên dịch của bản chính nằm trong [300/build.txt](300/build.txt). Hai phiên cùng dùng commit `80d2f05`, seed 42, cùng 9 manifest dữ liệu và ngưỡng 0,0001. SHA-256 từng CSV nằm trong index của phiên đó. Các tệp ZIP đầy đủ và log theo lượt nằm ngoài repo.

## Tái tạo bảng và biểu đồ từ thư mục gốc

```bash
python -m pip install -r scripts/requirements.txt
python scripts/report_tv3.py
```

- [A1](analysis/a1_summary.csv) và [A2](analysis/a2_summary.csv) có median, min, max, Q1, Q3, IQR và hai loại speedup theo cấu hình. Mỗi cấu hình gồm 5 lượt đo sau khi loại lượt khởi động.
- [So sánh giới hạn](analysis/limits.csv) ghép cùng dữ liệu, seed, N, D, K, cách khởi tạo, bản cài đặt, block và số thứ tự lượt. Bảng ghi trung vị của mỗi cấu hình. Lọc `iters_100 = 100` để thấy 14 cấu hình thuộc 2 nhóm cần chạy thêm.
- [Tốc độ và S/40](analysis/scaling.png) cùng [số vòng](analysis/convergence.png) minh họa bản 300.
- [Đồ thị thời gian](analysis/runtime.png) và [bảng theo quy mô](analysis/wall_by_size.csv) đối chiếu tốc độ tính theo toàn bộ tiến trình A2. Cột `gpu_wins` đếm cấu hình có trung vị Wall của GPU thấp hơn CPU tương ứng.
- [Biểu đồ khởi tạo](analysis/initialization.png) và [27 cặp CPU](analysis/initialization.csv) so sánh Random với K-means++ trên từng tổ hợp N, D, K, cùng seed và dữ liệu.
- Trong ZIP, `resources` còn trống vì nhóm chọn p sau khi đo. Bảng phân tích dùng `efficiency = speedup_compute_ms / 40` cho GPU theo [quy ước T4](../../docs/benchmark.md). Giá trị trống trên CPU là có chủ đích. 6/324 cấu hình GPU A2 vượt 1 vì mốc so sánh là CPU. Không diễn giải tỷ số này như tỷ lệ sử dụng phần cứng.

## SHA-256 của ZIP gốc

```text
f0bb7302b6937157785beb7e677834b3b3c20610a4b7a562005c9cc2dd9a9fcb  tv3_day_du_20261213T083720Z_lueb91on.zip
747b1b185661bb5dd74fb25bf07c5fa6e3cd93d003fa6c4c92e767f57fe92df5  tv3_day_du_20261213T080459Z_1uyqxnzq.zip
```
