# Dàn ý thuyết trình — chưa phải slide kết quả hoàn chỉnh

1. **Đề tài và nhóm:** A1 tích vô hướng; A2 K-means cho phân khúc khách hàng tổng hợp.
2. **Mục tiêu:** tăng tốc CPU/GPU, giữ độ chính xác và đánh giá hội tụ.
3. **Dữ liệu:** N, D, K; hỗn hợp lognormal; z-score; seed và định dạng binary.
4. **PCAM:** dùng sơ đồ nhóm đã rà soát trong docs/diagrams/; giải thích phân chia và đồng bộ.
5. **Các phiên bản:** CPU, A1 reduction, A2 atomic/shmem; phối hợp thành viên 1/2 để trình bày code thực tế.
6. **Thiết kế thí nghiệm:** ma trận cấu hình, warm-up, >=5 lần, median/IQR và môi trường đo thật.
7. **Kết quả tốc độ:** CHỜ CSV THẬT; chèn speedup compute/total và phân rã pha.
8. **Chất lượng:** CHỜ TEST VÀ CSV THẬT; SSE, số vòng lặp, sai số A1; giải thích tiêu chuẩn dừng.
9. **Thảo luận:** CHỜ KẾT QUẢ; ảnh hưởng kích thước, tranh chấp, truyền dữ liệu; định nghĩa p nếu dùng efficiency.
10. **Tái lập, đóng góp, AI:** notebook, commit, hash dữ liệu, log môi trường; hạn chế và việc còn lại.

Không thay các phần chờ bằng số liệu minh họa. Chỉ kết luận từ thí nghiệm đã chạy.
