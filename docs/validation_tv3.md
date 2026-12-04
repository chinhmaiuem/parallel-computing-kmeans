# Kiểm chứng công cụ thành viên 3 — 2026-12-04

Thực hiện cục bộ bằng Python 3.13.12 trên Windows, không phải benchmark CUDA.

- `python -m unittest discover -s tests -p test_data_pipeline.py -v`: **8/8 đạt**.
  Kiểm tra binary, seed, CSV lỗi/NaN, tổng pha, khớp cấu hình, median/IQR,
  baseline, run thiếu/trùng, thời gian 0, warm-up, trạng thái lỗi và ma trận CLI A2.
- `python -m compileall -q scripts`: đạt.
- Sinh thật 3 bộ dữ liệu nhỏ N=100,200,300; D=3; 4 cụm tổng hợp: đạt.
- Lập kế hoạch A2 từ các bộ nhỏ: 126 cấu hình, không tạo CSV đo thời gian.
- Chạy script biểu đồ với fixture kiểm thử: tạo summary.csv, biểu đồ so sánh
  và phân rã pha; fixture nằm trong thư mục data bị Git bỏ qua, không nộp như kết quả.
- Notebook: đọc JSON và biên dịch cú pháp tất cả code cell thành công;
  chưa thực thi trên Google Colab/Drive.
- `git diff --check`: đạt sau triển khai.

Chưa chạy executable CPU/CUDA: máy có driver NVIDIA nhưng không tìm thấy `nvcc`;
nhánh nền còn thiếu chương trình K-means. Chưa kiểm chứng toàn bộ CLI A2 với
executable thật, đúng đắn thuật toán, race condition hoặc hiệu năng GPU.
Bản thảo report.tex chưa biên dịch PDF; slides_outline.md là dàn ý, chưa phải deck.
Chỉ hoàn thiện kết luận, báo cáo và slide cuối sau khi có dữ liệu thật và rà soát nhóm.
