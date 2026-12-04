# Khởi tạo tâm K-means

Hai hàm khai báo trong `src/a2_kmeans/kmeans.hpp` chạy trên host để bản CPU và các bản CUDA dùng chung. Mỗi lần gọi nhận `Dataset`, `K` và `seed`, rồi ghi `K * D` tọa độ `float` theo thứ tự hàng. Các backend dùng cùng tệp dữ liệu, phương pháp và seed để nhận cùng bộ tâm ban đầu trong cùng bản build. Thời gian gọi hàm được tính vào `init_ms` khi tích hợp backend.

## Random

Fisher–Yates một phần chọn đều một chỉ số trong phần chưa chọn của mảng. Sau mỗi lần chọn, chỉ số được đưa vào đầu phần đó để loại khỏi lượt sau. Độ phức tạp là \(O(N + KD)\) về thời gian và \(O(N)\) bộ nhớ phụ ngoài đầu ra. Mỗi tâm lấy từ một dòng riêng, kể cả khi dữ liệu có các dòng cùng tọa độ.

## Kiểm thử riêng trên host

Chạy tại thư mục gốc bằng trình biên dịch C++17. Tùy chọn `-x c++` cho phép biên dịch tệp `.cu` chứa mã host trước khi các kernel sẵn sàng.

```sh
mkdir -p build
c++ -std=c++17 -O2 -Wall -Wextra -Wpedantic -Werror -Iinclude -Isrc/a2_kmeans \
    -x c++ src/a2_kmeans/kmeans_init.cu tests/test_kmeans_init.cpp \
    -o build/test_kmeans_init
./build/test_kmeans_init
```

Kiểm thử ngày 2026-12-05 dùng GCC 14.2.0 (MSYS2 UCRT64), Windows NT 10.0.26300, CPU Intel Core i5-11400H và cờ trong lệnh trên. Máy có GeForce RTX 2050, driver 592.00 và compute capability 8.6. Môi trường chạy kiểm thử chưa có `nvcc` trong các đường dẫn đã kiểm tra. Cần ghi lại cấu hình và cờ build của phiên Colab khi thực hiện thí nghiệm GPU.
