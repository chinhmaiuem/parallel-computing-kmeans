# Kiểm chứng công cụ thành viên 3

## Ngày 17/12/2026

- Đồng bộ mã CPU và sơ đồ A2 theo dev `fb45cd8`. Kiểm thử cục bộ trên Windows bằng MSVC C++17 với hàm khởi tạo của TV2. Với dữ liệu 0, 5, 6, 6, 6, 6, 10 và tâm ban đầu 0, 10, giới hạn một vòng cho hai tâm 2,5 và 6,8, nhãn 0, 1, 1, 1, 1, 1, 1 và SSE 22,29.
- CPU đọc được mẫu 100 × 3 ở cả hai cách khởi tạo. Kiểm thử Python đạt 12/12, gồm kiểm tra SHA-256 và CSV của mẫu, ma trận A1 có 16 cấu hình và A2 sử dụng file đầu vào riêng.
- Đã chạy thử bước xuất PDF và biểu đồ phiên độc lập trên bản sao dữ liệu thật ngày 13/12. Chưa chạy lại CUDA trên T4 với mã sửa ngày 14/12. Các kiểm tra trên không thay thế phép đo mới.

## Ngày 13/12/2026

- Hai phiên Colab ở commit `80d2f05` dùng cùng 9 bộ dữ liệu và seed 42. Bản chính 300 vòng có 60 lượt A1 và 1.890 lượt A2. Đối chiếu SHA-256 của các CSV với index trong từng ZIP.
- Trong ZIP chính, bộ kiểm thử pipeline đạt 8/8, correctness 6/6, CLI 4/4. Kiểm thử khởi tạo, Atomic và Shared đều đạt. Đây là kết quả tại thời điểm đo.
- Sau khi đồng bộ giới hạn 300 và p = 40, bộ kiểm thử pipeline cục bộ đạt 10/10. Đã biên dịch cú pháp 9 ô code, chạy lại phần kiểm tra cấu hình và chất lượng trên các CSV gốc. Bảng chất lượng khớp phiên Colab.
- Đã biên dịch [báo cáo thực nghiệm TV3](../output/pdf/report.pdf). Kết quả mới tính lại từ CSV, không chạy lại kernel CUDA cho bước chuẩn hóa theo SM.

## Nhật ký kiểm thử cục bộ ngày 04/12/2026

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
