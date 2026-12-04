# Nhật ký Sử dụng AI — Thành viên 2 (Kỹ sư CUDA & Tối ưu hóa — Bài A2)

> Ghi lại mỗi lần sử dụng AI khi làm việc trên nhánh của Thành viên 2. Cuối kỳ Thành viên 3 sẽ tổng hợp từ đây sang `AI_USAGE.md`.

## Lịch sử

### 1. Lập kế hoạch và triển khai Random

- **Thời gian:** 2026-12-04 đến 2026-12-05
- **Người sử dụng:** Đinh Công Khang
- **Công cụ/mô hình:** OpenAI Codex
- **Mục đích:** Đối chiếu đề bài, lập thứ tự bàn giao và triển khai khởi tạo Random.
- **Prompt hoặc tóm tắt prompt:** Lập kế hoạch theo từng commit, sau đó bắt đầu ngày 1 theo giao ước Khang đã chốt với Chính và Huy.
- **Kết quả:** Codex soạn mã Random, bộ kiểm thử C++ và hướng dẫn chạy riêng trên host.
- **Phần đã sử dụng:** Fisher–Yates một phần, kiểm tra kích thước `Dataset`, sao chép tâm theo hàng và các ca test Random.
- **Chỉnh sửa của nhóm:** Nhóm xác định dùng `std::mt19937(seed)` và chọn các dòng khác nhau. Khang cần tự rà soát và ghi thêm các chỉnh sửa sau khi xem mã.
- **Kiểm chứng:** Chạy đạt với GCC 14.2.0 ở chế độ C++17, bật `-Wall -Wextra -Wpedantic -Werror`. Test kiểm tra cùng seed, `K=1`, `K=N`, dòng trùng tọa độ và dữ liệu sai kích thước.
- **Commit/issue liên quan:** `Thêm khởi tạo tâm ngẫu nhiên theo seed`.

<!--
### 1 (Copy mẫu này cho mỗi lần sử dụng AI)
- **Thời gian:** YYYY-MM-DD
- **Người sử dụng:** [Họ tên Thành viên 2]
- **Công cụ/mô hình:** [Tên công cụ/mô hình]
- **Mục đích:** [Tra cứu CUDA API / Giải thích lỗi kernel / Tối ưu Shared Memory / Gợi ý test...]
- **Prompt hoặc tóm tắt prompt:** [Nội dung tóm tắt]
- **Kết quả:** [Mô tả ngắn kết quả AI trả về]
- **Phần đã sử dụng:** [Đoạn mã / ý tưởng được giữ lại]
- **Chỉnh sửa của nhóm:** [Những chỗ tự sửa, tối ưu hoặc viết lại]
- **Kiểm chứng:** [Cách kiểm tra race condition, sai số SSE với CPU/sklearn, đo cudaEvent]
- **Commit/issue liên quan:** [Mã commit hoặc #issue]
-->
