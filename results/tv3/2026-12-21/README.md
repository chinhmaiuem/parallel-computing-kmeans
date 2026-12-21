# Kết quả Tesla T4 ngày 21/12/2026

Phiên bắt đầu lúc 06:40:46 giờ Việt Nam ngày 21/12 (23:40:46 UTC ngày 20/12). Notebook chạy chế độ `day_du` trên nhánh `feat/data-benchmark`, commit `effb781dbb4a8ffb5fe56b6edda994420bf4dde3`. Thời gian đến lúc ghi chỉ mục là 36 phút 40 giây. Mỗi cấu hình có một lượt khởi động riêng và năm lượt đo.

| Bộ đo | Cấu hình | Lượt đo | Thống kê |
|---|---:|---:|---|
| [A1](a1.csv) | 16 | 80 | [Theo cấu hình](a1_figures/summary.csv) |
| [A2 với K = 4, 8, 16](a2.csv) | 378 | 1.890 | [Theo cấu hình](a2_figures/summary.csv) |
| [A2 với K = 32, 64, 128](a2_k_lon/a2_k_lon.csv) | 42 | 210 | [Sáu mức K tại N = 100.000, D = 8](a2_k_lon/summary_n100000_d8.csv) |
| **Tổng** | **436** | **2.180** | **436 lượt khởi động bị loại khỏi thống kê** |

## So sánh Atomic với Shared trên một ma trận

[Tải gói K lớn](a2_k_lon/a2_k_lon.zip) để lấy `a2_k_lon.csv` và thư mục `a2_k_lon.logs/` với 252 tệp stdout, 252 tệp stderr và `environment.json`. Các tệp stderr đều rỗng. Gói cũng chứa hai bảng so sánh, manifest, thông tin phiên và log của runner.

Mỗi mức K có 6 cặp gồm 2 cách khởi tạo (Random, K-means++) nhân 3 kích thước block (128, 256, 512). Mỗi cặp so sánh trung vị 5 lượt cùng cấu hình. Bảng ghép K nhỏ từ [A2 chính](a2.csv) và K lớn từ [đợt bổ sung](a2_k_lon/a2_k_lon.csv) trong cùng phiên, chỉ dùng `customers_n100000_d8.bin`.

| K | Atomic nhanh hơn theo Compute | Atomic nhanh hơn theo Total |
|---:|---:|---:|
| 4 | 0/6 | 0/6 |
| 8 | 0/6 | 0/6 |
| 16 | 4/6 | 4/6 |
| 32 | 5/6 | 4/6 |
| 64 | 6/6 | 6/6 |
| 128 | 6/6 | 6/6 |

Theo [36 cặp đã ghép](a2_k_lon/pairs_n100000_d8.csv), Atomic nhanh hơn trong 17/18 cặp K lớn theo Compute và 16/18 cặp theo Total. Ngoại lệ về Compute là K = 32, Random, block 128. Hai bản lần lượt mất 56,9647 ms và 55,5298 ms. Không có cặp bằng nhau. Kết luận này chỉ áp dụng cho ma trận và seed 42 đã thử.

## Kiểm chứng và nguồn dữ liệu

- [Cấu hình](session.json), [chỉ mục SHA-256](index.json), [kiểm thử và lệnh biên dịch](checks/), [manifest đầu vào](batches/).
- [Môi trường A2 chính tại N = 100.000, D = 8](environment.json) và [môi trường K lớn](a2_k_lon/environment.json) có cùng `datasets_sha256` và `executable_sha256`. Tệp môi trường đầu lấy từ `batches/a2_n100000_d8/raw.logs/environment.json` của ZIP gốc.
- [Kiểm tra chất lượng A2 chính](a2_quality.csv) và các nhóm K lớn đều dừng trước 300 vòng, tối đa lần lượt 269 và 190 vòng. SSE giữa CPU và hai bản CUDA khớp ở độ chính xác lưu trong CSV.
- [Bản tóm tắt Colab](analysis/report.pdf) chỉ gồm A1 và A2 chính của phiên này. [Báo cáo 15 trang](../../../output/pdf/report.pdf) dùng số liệu ngày 17/12. Các log từng lượt của bộ chính được giữ trong ZIP gốc ngoài Git.

| Tệp | SHA-256 |
|---|---|
| `tv3_day_du_20261220T234046Z_mwal5bry.zip` | `747f0d35afdee7d023a63ce5a411935b1dd2ac83de04c99aff950edbb7f2cb7c` |
| `a2_k_lon.zip` | `dd9dae694c800e294c12850fbae91ec9ff9166ae2467a9320c20fbc2c8d25316` |
