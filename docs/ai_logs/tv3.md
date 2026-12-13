# Nhật ký Sử dụng AI — Thành viên 3 (Dữ liệu, Benchmark & Tài liệu)

> Ghi lại mỗi lần sử dụng AI khi làm việc trên nhánh của Thành viên 3. Cuối kỳ tổng hợp cả `tv1.md`, `tv2.md`, `tv3.md` sang `AI_USAGE.md`.

## Lịch sử

### 1 — Triển khai công cụ dữ liệu và benchmark
- **Thời gian:** 2026-12-04 (Asia/Bangkok).
- **Người sử dụng:** Thành viên 3, GitHub `huyng5555`; tự bổ sung họ tên/MSSV.
- **Công cụ/mô hình:** OpenAI Codex, GPT-6, kết nối GitHub và Python cục bộ.
- **Mục đích:** Hỗ trợ triển khai công cụ sinh dữ liệu, thực nghiệm, thống kê và tài liệu.

- **Kết quả:** Script Python, kiểm thử công cụ, notebook Colab, hướng dẫn, bản thảo báo cáo LaTeX và dàn ý slide; chưa có số liệu CUDA thực tế.
- **Phần đã sử dụng:** Mã và tài liệu do Codex tạo trên nhánh feat/data-benchmark theo giao ước binary/CSV trong repo.
- **Chỉnh sửa của nhóm:** Chưa xác nhận rà soát thủ công; cần kiểm tra CLI A2 với thành viên 2 và hiểu từng phần mã trước khi bảo vệ.
- **Kiểm chứng:** Kiểm thử binary little-endian, seed tái lập, CSV lỗi/NaN, thống kê và baseline bằng fixture riêng; chạy sinh 3 bộ dữ liệu nhỏ và lập kế hoạch lệnh. Chưa kiểm thử kernel/race condition/deadlock/sai số CUDA hoặc thực thi notebook Colab; không tuyên bố đã làm.
- **Commit/issue liên quan:** Các commit triển khai trên feat/data-benchmark ngày 2026-12-04; xem git log và docs/validation_tv3.md.

### 2 — Đồng bộ mã TV1 và TV2 vào nhánh TV3
- **Thời gian:** 2026-12-13 (Asia/Bangkok).
- **Người sử dụng:** Thành viên 3 (`huyng5555`).
- **Công cụ/mô hình:** OpenAI Codex, GPT-6.
- **Mục đích:** Tích hợp mã CPU và CUDA với bộ công cụ benchmark.
- **Prompt hoặc tóm tắt prompt:** Kiểm tra và đồng bộ mã TV1, TV2, chỉ cập nhật nhánh TV3.
- **Kết quả:** Nhánh TV2 chứa mã TV1 qua dev. Đã gộp vào feat/data-benchmark.
- **Phần đã sử dụng:** Đối chiếu lịch sử Git, xử lý xung đột bảng phân công và cập nhật hướng dẫn A2.
- **Chỉnh sửa của nhóm:** Giữ dòng TV2 từ nhánh nguồn và dòng TV3 từ nhánh đích. Thành viên tự điền họ tên và MSSV.
- **Kiểm chứng:** 8/8 kiểm thử Python đạt. Kiểm tra lệnh build bằng make -n và đọc 15 dòng CSV mẫu của TV2. Chưa biên dịch hay chạy lại CUDA trên máy này.
- **Commit/issue liên quan:** `0ea6b51` trên `feat/data-benchmark`.

<!--
### 1 (Copy mẫu này cho mỗi lần sử dụng AI)
- **Thời gian:** YYYY-MM-DD
- **Người sử dụng:** [Họ tên Thành viên 3]
- **Công cụ/mô hình:** [Tên công cụ/mô hình]
- **Mục đích:** [Sinh dữ liệu khách hàng / Script benchmark CSV / Vẽ biểu đồ IQR / Hỗ trợ viết báo cáo...]
- **Prompt hoặc tóm tắt prompt:** [Nội dung tóm tắt]
- **Kết quả:** [Mô tả ngắn kết quả AI trả về]
- **Phần đã sử dụng:** [Đoạn script / cấu trúc biểu đồ được giữ lại]
- **Chỉnh sửa của nhóm:** [Những chỗ tự chỉnh sửa, kiểm tra lại công thức]
- **Kiểm chứng:** [Kiểm tra file .bin đầu ra, log CSV đủ 5 lần/cấu hình, số liệu thống kê thực]
- **Commit/issue liên quan:** [Mã commit hoặc #issue]
-->
