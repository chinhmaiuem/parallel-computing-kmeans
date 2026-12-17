# Dữ liệu mẫu A2

Hai file `customers_n100_d3.bin` và `customers_n100_d3.csv` có cùng 100 hàng, 3 cột float32 đã chuẩn hóa và seed 42. Bộ sinh dùng 8 cụm. Các cột x1, x2, x3 là đặc trưng tổng hợp, không chứa thông tin nhận dạng hoặc nhãn khách hàng. CSV dùng để đọc, CLI dùng bản nhị phân. SHA-256 trong `manifest.json` áp dụng cho file nhị phân.

Tạo lại mẫu ngoài thư mục kiểm thử từ gốc repo

```bash
python scripts/generate_data.py --output-dir build/sample --sizes 100 --dims 3 --clusters 8 --seed 42 --csv
```

Chạy thử ba phiên bản trên Tesla T4

```bash
make a2 ARCH=sm_75
for algo in cpu cuda_atomic cuda_shmem; do
  build/bin/a2_kmeans --input tests/sample_data/customers_n100_d3.bin --algo "$algo" --k 4 --init kmeans++ --block-size 128 --seed 42 --max-iters 300 --tol 0.0001 --header
done
```

So sánh số vòng và SSE. Mẫu chỉ phục vụ kiểm thử, không thêm vào các lượt đo chính thức.
