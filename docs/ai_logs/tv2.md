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

### 2. Khởi tạo K-means++

- **Thời gian:** 2026-12-05
- **Người sử dụng:** Đinh Công Khang
- **Công cụ/mô hình:** Xem mục 1.
- **Mục đích:** Hoàn thiện bộ khởi tạo chung cho A2.
- **Prompt hoặc tóm tắt prompt:** Tiếp tục riêng bước K-means++, kiểm thử và dừng để duyệt trước khi làm CUDA `atomicAdd`.
- **Kết quả:** AI hỗ trợ viết hàm khởi tạo, kiểm thử trên host và tài liệu giải thích cách chọn tâm.
- **Phần đã sử dụng:** Lấy mẫu theo `D(x)^2`, tích lũy bằng `double`, lấy dòng chưa chọn có chỉ số nhỏ nhất nếu tổng trọng số bằng 0 và kiểm tra bằng bảng khoảng cách tính tay.
- **Chỉnh sửa của nhóm:** Nhóm đã chốt dùng chung giao diện `kmeans.hpp`, `std::mt19937(seed)` và tích lũy bằng `double` cho cả ba backend.
- **Kiểm chứng:** Cả hai bộ khởi tạo chạy đạt trên GCC 14.2.0 với `-O2` và với `-D_GLIBCXX_DEBUG`. K-means++ được kiểm tra trên 64 seed, dữ liệu trùng, tọa độ lớn và dữ liệu sai kích thước.
- **Commit/issue liên quan:** `Thêm khởi tạo tâm K-means++ với trọng số tích lũy bằng double`.

### 3. Gán cụm và cập nhật tâm với CUDA atomicAdd

- **Thời gian:** 2026-12-07
- **Người sử dụng:** Đinh Công Khang
- **Công cụ/mô hình:** Xem mục 1.
- **Mục đích:** Cài đặt và kiểm chứng backend `cuda_atomic` cho A2.
- **Prompt hoặc tóm tắt prompt:** Triển khai riêng bước 3 theo giao ước CPU/CUDA và dừng để duyệt trước khi làm Shared Memory.
- **Kết quả:** AI hỗ trợ viết hai kernel, chương trình kiểm thử riêng và hướng dẫn chạy trên Colab.
- **Phần đã sử dụng:** `atomicAdd` cho tổng tọa độ, bộ đếm và độ dịch chuyển. Gán lại nhãn theo tâm cuối rồi tính SSE bằng hàm chung.
- **Chỉnh sửa của nhóm:** Dùng quy tắc nhóm đã chốt về khởi tạo, hòa khoảng cách, cụm rỗng và điều kiện dừng.
- **Kiểm chứng:** Bộ kiểm thử khởi tạo chạy đạt với GCC 14.2.0. Bản atomic biên dịch bằng `nvcc` 13.0.88 và chạy đạt trên Tesla T4 của Colab. Compute Sanitizer `memcheck` báo 0 lỗi và 0 byte rò rỉ. Ca `max_iters=1` đối chiếu nhãn và SSE với đáp án tính tay.
- **Commit/issue liên quan:** `Cài đặt K-means CUDA với atomicAdd trên bộ nhớ toàn cục`.

### 4. Cộng dồn theo block bằng Shared Memory

- **Thời gian:** 2026-12-07
- **Người sử dụng:** Đinh Công Khang
- **Công cụ/mô hình:** Xem mục 1.
- **Mục đích:** Hoàn thiện backend `cuda_shmem` và đối chiếu với `cuda_atomic`.
- **Prompt hoặc tóm tắt prompt:** Triển khai cộng dồn theo block, kiểm tra đồng bộ và giới hạn bộ nhớ, rồi dừng để duyệt trước bước CLI.
- **Kết quả:** AI hỗ trợ viết kernel cộng dồn, đưa quy trình Lloyd về phần dùng chung và bổ sung bộ kiểm thử GPU.
- **Phần đã sử dụng:** Hai mảng cục bộ cho tổng và bộ đếm, hai điểm đồng bộ trong block và `atomicAdd` khi gộp liên block.
- **Chỉnh sửa của nhóm:** Dùng giao ước đã chốt về khởi tạo, điều kiện dừng và SSE. Cấu hình vượt bộ nhớ được báo lỗi trước khi launch.
- **Kiểm chứng:** Trên Tesla T4, hai bộ kiểm thử CUDA chạy đạt. `memcheck`, `racecheck` và `synccheck` đều báo 0 lỗi. Kiểm thử Shared Memory xác nhận cấu hình sát giới hạn chạy được và cấu hình vượt giới hạn bị từ chối.
- **Commit/issue liên quan:** `Cài đặt cộng dồn theo block bằng Shared Memory`.

### 5. Tích hợp CLI, thời gian và CSV

- **Thời gian:** 2026-12-07
- **Người sử dụng:** Đinh Công Khang
- **Công cụ/mô hình:** Xem mục 1.
- **Mục đích:** Nối ba backend A2 với CLI và kiểm tra tương thích với runner của Huy.
- **Prompt hoặc tóm tắt prompt:** Triển khai riêng bước 5 theo giao ước về CLI, đo thời gian và xuất CSV.
- **Kết quả:** AI hỗ trợ viết CLI, bộ kiểm thử giao ước và hướng dẫn chạy lại.
- **Phần đã sử dụng:** Kiểm tra tham số, đo I/O, warm-up CUDA ngoài vùng đo, hàm xuất CSV có sẵn và gọi các backend qua một điểm vào.
- **Chỉnh sửa của nhóm:** Giữ các cờ và định dạng đã chốt. Dùng nguyên giá trị `--block-size` trong CSV CPU để runner đối chiếu.
- **Kiểm chứng:** Build và kiểm thử trên Tesla T4. Bộ chung đạt 6/6, bộ CLI đạt 4/4 và ca CPU chạy đạt khi ẩn GPU. Runner của Huy nhận 30 dòng cho sáu cấu hình và ghi `status=complete`.
- **Commit/issue liên quan:** `Tích hợp CLI, đo thời gian từng pha và xuất CSV`.

### 6. Kiểm thử cuối và bàn giao CUDA

- **Thời gian:** 2026-12-07
- **Người sử dụng:** Đinh Công Khang
- **Công cụ/mô hình:** Xem mục 1.
- **Mục đích:** Kiểm thử lại A2 trên GPU và bàn giao cho nhóm tích hợp.
- **Prompt hoặc tóm tắt prompt:** Bước 5 đã duyệt, chạy kiểm thử cuối và bàn giao.
- **Kết quả:** AI hỗ trợ chạy các bộ kiểm thử trên Colab, đối chiếu đầu ra của runner và soạn hướng dẫn tái lập.
- **Phần đã sử dụng:** Kết quả kiểm thử thật, CSV mẫu trích từ runner và mô tả PCAM cập nhật theo mã CUDA đã chạy.
- **Chỉnh sửa của nhóm:** Dùng runner của Huy và quy trình review về `dev`. Ghi rõ khác biệt nhãn khi bản CPU đạt `max_iters` để Chính xem xét.
- **Kiểm chứng:** Tesla T4 chạy đạt bộ chung 6/6, bộ CLI 4/4 và bộ kiểm thử khởi tạo. Hai backend đạt `memcheck`. Bản Shared Memory đạt `racecheck` và `synccheck`. Runner thu đúng 150 dòng cho 30 cấu hình.
- **Commit/issue liên quan:** `Ghi kết quả kiểm thử cuối và bàn giao K-means CUDA`.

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
