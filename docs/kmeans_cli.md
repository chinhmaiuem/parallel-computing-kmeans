# CLI và CSV của bài A2

Từ thư mục gốc, dùng `make a2 ARCH=sm_75` nếu Colab cấp Tesla T4. Chọn `ARCH` theo GPU của phiên chạy. Ví dụ với cùng một bộ dữ liệu và seed cho ba backend:

```bash
for algo in cpu cuda_atomic cuda_shmem; do
    ./build/bin/a2_kmeans --input data/customers_n257_d3.bin --algo "$algo" \
        --k 2 --init kmeans++ --block-size 128 --seed 42 --max-iters 100 --tol 1e-4 --header
done
```

Mỗi lượt chạy thành công in một dòng CSV 14 cột. `--header` thêm dòng tiêu đề. Trợ giúp và chẩn đoán ghi vào stderr. `--input` bắt buộc. Các giá trị mặc định là `cpu`, `K=8`, `random`, block size `256`, seed `42`, tối đa `100` vòng và `tol=1e-4`. CLI giữ giá trị block size của bản CPU trong CSV để runner đối chiếu cấu hình.

`io_ms` đo thời gian đọc `.bin`. Backend ghi `init_ms`, `h2d_ms`, `compute_ms` và `d2h_ms`. Hai bản GPU khởi tạo ngữ cảnh CUDA trước vùng đo. `total_ms` là tổng năm cột thời gian, còn `wall_ms` trong runner đo cả tiến trình. SSE cuối được tính chung trên host và nằm ngoài `compute_ms`.

## Kiểm tra giao ước trước khi bàn giao

```bash
make test ARCH=sm_75
python3 tests/test_kmeans_cli.py
```

Nếu đã có hai script từ nhánh `feat/data-benchmark`, tạo một mẫu nhỏ và chạy thử runner qua đủ ba backend với hai cách khởi tạo:

```bash
python3 scripts/generate_data.py --output-dir build/data_cli --sizes 257 --dims 3 --clusters 2 --seed 42
python3 scripts/run_benchmark.py --task a2 --data-dir build/data_cli --clusters 2 \
    --blocks 128 --runs 5 --seed 42 --out build/cli_smoke.csv
```

Mẫu này dùng để xác nhận kết nối giữa CLI và runner. Runner phải thu được 30 dòng cho sáu cấu hình và ghi `status=complete` trong `build/cli_smoke.logs/environment.json`.

## Kết quả ngày 2026-12-07

- Colab cấp Tesla T4 (compute capability 7.5), driver 580.82.07, `nvcc` 13.0.88. `make -j2 a2 ARCH=sm_75` chạy đạt. Kiểm tra `make -n` xác nhận A2 được build lại khi header CUDA dùng chung thay đổi.
- Bộ kiểm thử chung A1/A2 đạt 6/6. Bộ kiểm thử CLI đạt 4/4, bao phủ CSV của cả ba backend, trợ giúp, chế độ không tiêu đề và 14 ca lỗi. Ca CLI CPU chạy lại thành công khi ẩn GPU bằng `CUDA_VISIBLE_DEVICES=-1`.
- Runner và trình sinh dữ liệu lấy từ commit `b5bfdf3` trên nhánh của Huy. Runner nhận đủ 30 dòng kết quả từ sáu cấu hình và ghi `status=complete` trên một tệp 257 điểm, 3 chiều và `K=2`.
- SHA-256 của gói nguồn chạy trên Colab: `35327dc60d6529fe7b0e14ca80dec695e9aa3ed56b5bae914ee447e96c87fed6`.
