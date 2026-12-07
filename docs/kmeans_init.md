# Khởi tạo tâm K-means

Hai hàm khai báo trong `src/a2_kmeans/kmeans.hpp` chạy trên host để bản CPU và các bản CUDA dùng chung. Mỗi lần gọi nhận `Dataset`, `K` và `seed`, rồi ghi `K * D` tọa độ `float` theo thứ tự hàng. Các backend dùng cùng tệp dữ liệu, phương pháp và seed để nhận cùng bộ tâm ban đầu trong cùng bản build. Thời gian gọi hàm được tính vào `init_ms` khi tích hợp backend.

## Random

Fisher–Yates một phần chọn đều một chỉ số trong phần chưa chọn của mảng. Sau mỗi lần chọn, chỉ số được đưa vào đầu phần đó để loại khỏi lượt sau. Độ phức tạp là \(O(N + KD)\) về thời gian và \(O(N)\) bộ nhớ phụ ngoài đầu ra. Mỗi tâm lấy từ một dòng riêng, kể cả khi dữ liệu có các dòng cùng tọa độ.

## K-means++

Tâm đầu được chọn đều từ \(N\) dòng bằng `std::mt19937(seed)`. Với mỗi điểm, lưu bình phương khoảng cách nhỏ nhất đến các tâm đã chọn. Khi có tâm mới, chỉ cần tính khoảng cách tới tâm đó rồi cập nhật giá trị nhỏ nhất. Bước lấy mẫu dùng trọng số \(D(x)^2\). Khoảng cách, tổng và trọng số tích lũy đều dùng `double`. [Arthur và Vassilvitskii, SODA 2007, mục 2.2](https://theory.stanford.edu/~sergei/papers/kMeansPP-soda.pdf)

Khi tổng trọng số bằng 0, lấy dòng chưa chọn có chỉ số nhỏ nhất. Quy tắc này bảo đảm đủ \(K\) dòng và cho kết quả tái lập với dữ liệu trùng tọa độ. Mỗi lần chọn tâm tiếp theo quét qua \(N\) điểm, với \(D\) tọa độ mỗi điểm. Tổng chi phí thời gian là \(O(NKD)\), bộ nhớ phụ là \(O(N)\) ngoài đầu ra.

## Kiểm thử riêng trên host

Chạy tại thư mục gốc bằng trình biên dịch C++17. Tùy chọn `-x c++` cho phép biên dịch tệp `.cu` chứa mã host trước khi các kernel sẵn sàng.

```sh
mkdir -p build
c++ -std=c++17 -O2 -Wall -Wextra -Wpedantic -Werror -Iinclude -Isrc/a2_kmeans \
    -x c++ src/a2_kmeans/kmeans_init.cu tests/test_kmeans_init.cpp \
    -o build/test_kmeans_init
./build/test_kmeans_init
```

Ca kiểm thử K-means++ dùng bảng khoảng cách tính tay để đối chiếu tâm thứ hai và thứ ba trên 64 seed. Bộ kiểm thử còn bao phủ cùng seed, \(K=1\), \(K=N\), tổng trọng số bằng 0 và tọa độ có bình phương khoảng cách vượt miền `float`.

Kiểm thử ngày 2026-12-05 dùng GCC 14.2.0 (MSYS2 UCRT64), Windows NT 10.0.26300, CPU Intel Core i5-11400H và cờ trong lệnh trên. Máy có GeForce RTX 2050, driver 592.00 và compute capability 8.6. Môi trường chạy kiểm thử chưa có `nvcc` trong các đường dẫn đã kiểm tra. Cần ghi lại cấu hình và cờ build của phiên Colab khi thực hiện thí nghiệm GPU.
