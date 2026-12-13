# Dàn ý thuyết trình dựa trên phiên 300 vòng

1. **Câu hỏi.** Khi nào chi phí truyền dữ liệu lấn át lợi ích tính toán song song? So sánh tích vô hướng (A1) và K-means (A2).
2. **Dữ liệu.** Sinh 9 ma trận tổng hợp, N từ 10 nghìn đến 1 triệu, D bằng 3, 8, 16. Dùng seed 42, chuẩn hóa z-score, thử K bằng 4, 8, 16.
3. **PCAM.** Dùng [sơ đồ và giải thích](pcam_design.md). A1 nhân từng cặp và cộng theo cây. A2 chia điểm theo luồng, sau đó cập nhật tâm.
4. **Hai cách cộng dồn.** Atomic cộng trực tiếp vào bộ nhớ toàn cục. Shared gom theo block rồi hợp nhất, có thêm chi phí đồng bộ.
5. **Thiết kế đo.** Colab T4, CPU tuần tự, 3 kích thước block. Mỗi cấu hình có 1 lượt khởi động, 5 lượt đo. Phân biệt compute, total, wall và báo cáo IQR.
6. **Giới hạn vòng lặp.** Dùng [hình hội tụ](../results/tv3/analysis/convergence.png). Với N = 1 triệu, D = 3 và K = 16, Random cần 175 vòng, K-means++ cần 269. Bản 300 có 54/54 nhóm hội tụ.
7. **A1.** Ở 1 triệu phần tử và 128 luồng/block, tốc độ tính toán tăng 11,18 lần nhưng tốc độ tổng chỉ bằng 0,90 lần CPU. Giải thích bằng chi phí truyền dữ liệu.
8. **A2.** [Biểu đồ tốc độ](../results/tv3/analysis/scaling.png). Trung vị speedup tính toán của Atomic và Shared lần lượt là 12,31 và 17,68. Shared có total thấp hơn trong 94/162 cặp.
9. **Chuẩn hóa theo SM.** Dùng p = 40 cho Tesla T4. S/40 trung vị bằng 0,3078 và 0,4420. Có 6 tỷ số vượt 1 do so với CPU. Chưa có thí nghiệm mở rộng từ một SM.
10. **Kết luận và giới hạn.** Chọn 300 cho dữ liệu đã thử. Chỉ có một seed và một thiết bị. Dẫn [báo cáo](../output/pdf/report.pdf), [CSV](../results/tv3/), nguồn bài giảng, đóng góp và khai báo AI của nhóm.
