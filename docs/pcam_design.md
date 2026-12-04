# Thiết kế Thuật toán Song song theo Mô hình PCAM (Bài A1 & Bài A2)

Tài liệu này trình bày chi tiết quy trình thiết kế song song 4 bước **PCAM** (*Partitioning – Communication – Agglomeration – Mapping*) của Ian Foster cho cả hai bài toán trong đồ án trên kiến trúc mục tiêu **NVIDIA Tesla T4** (`sm_75`, Turing: 40 SM, 2.560 CUDA cores, 16 GB GDDR6, băng thông ~320 GB/s, 48 KB Shared Memory mặc định/block).

---

## Phần 1: Bài A1 (Chung) — Tính Tích vô hướng của 2 Vector (`Dot Product`)

### 1.1. Bài toán & Độ phức tạp
Cho hai vector đặc trưng $\mathbf{a}, \mathbf{b} \in \mathbb{R}^N$. Cần tính:
$$S = \sum_{i=0}^{N-1} a_i \cdot b_i$$
- **Độ phức tạp tính toán tuần tự:** $O(N)$ (gồm $N$ phép nhân và $N-1$ phép cộng).
- **Đặc trưng hiệu năng (Arithmetic Intensity):** Rất thấp (~2 FLOPs trên 8 byte đọc `float` $\rightarrow 0.25$ FLOP/byte), tức bài toán thuộc nhóm **Memory-Bound**. Vì vậy tối ưu hóa **Coalesced Global Memory Access** và giảm thiểu ghi toàn cục bằng **Shared Memory Tree Reduction** là yếu tố quyết định.

### 1.2. Thiết kế 4 bước PCAM cho Bài A1

```mermaid
flowchart LR
    P["1. Partitioning<br/>Phân rã mịn: N tác vụ t_i<br/>tính p_i = a[i] * b[i]"]
    C["2. Communication<br/>Thu gọn cây nhị phân<br/>(Tree Reduction O(log N))"]
    A["3. Agglomeration<br/>Gộp vào Block (128/256/512 threads)<br/>Grid-Stride Loop + Shared Mem"]
    M["4. Mapping<br/>Ánh xạ Blocks -> 40 SM (Tesla T4)<br/>Coalesced Access + Warp Reduction"]
    P --> C --> A --> M
```

#### Bước 1: Partitioning (Phân hoạch)
- **Phân hoạch theo dữ liệu (Domain Decomposition):** Chia không gian chỉ số $[0, N-1]$ thành $N$ tác vụ mịn $T_i$, trong đó mỗi tác vụ $T_i$ độc lập đọc cặp phần tử $(a_i, b_i)$ và tính tích riêng phần $p_i = a_i \cdot b_i$.
- Các phép nhân ở pha đầu **hoàn toàn độc lập dữ liệu** (embarrassingly parallel), không phụ thuộc thứ tự.

#### Bước 2: Communication (Truyền thông)
- **Pha Map (tính $p_i$):** Không cần truyền thông giữa các tác vụ.
- **Pha Reduce (cộng dồn $\sum p_i$):** Cần truyền thông tập thể kiểu **Global Reduction** (nhiều-về-một).
  - Thay vì cộng tuần tự $O(N)$ hoặc để toàn bộ $N$ tác vụ gọi `atomicAdd` vào 1 biến toàn cục (gây tắc nghẽn nghiêm trọng), ta tổ chức truyền thông theo **cây nhị phân (Tree Reduction)** với độ sâu $\lceil \log_2 N \rceil$ bước.

#### Bước 3: Agglomeration (Gộp cụm)
- Để hạn chế chi phí tạo quá nhiều tác vụ nhỏ và giảm áp lực truyền thông toàn cục:
  1. **Gộp theo Thread (Grid-Stride Loop):** Mỗi CUDA thread cộng dồn nhiều phần tử cách nhau một bước `stride = blockDim.x * gridDim.x` trực tiếp vào **thanh ghi cục bộ (`double local_sum`)**. Việc dùng `double` cho thanh ghi giúp hạn chế sai số cộng dồn dấu phẩy động khi $N$ lớn.
  2. **Gộp theo Block (`B` = 128, 256 hoặc 512 threads):** Các thread trong cùng 1 block ghi `local_sum` vào mảng `sdata[B]` trên **Shared Memory** (độ trễ cực thấp), thực hiện **Tree Reduction nội khối** trong $\log_2 B$ bước với đồng bộ `__syncthreads()`.
     - **Giảm Warp/Thread Divergence (Kirk & Hwu, 2010, Ch. 6.1, Fig. 6.4–6.5):** Thay vì cộng cặp kề nhau (gây phân nhánh trong mọi Warp ở mọi vòng lặp), thuật toán khởi tạo `stride = blockDim.x >> 1` và dịch phải 1 bit (`s >>= 1`) sau mỗi vòng. Nhờ vậy, các thread hoạt động (`tid < s`) luôn nằm liên tiếp ở các Warp đầu tiên, **triệt tiêu hoàn toàn Thread Divergence** cho đến khi `s < 32` (5 vòng cuối trong 1 Warp).
  3. **Gộp kết quả liên khối:** Chỉ có đúng **1 thread (`tid == 0`) của mỗi block** ghi tổng cục bộ của block ra mảng `partial_sums[blockIdx.x]` (hoặc cộng bằng `atomicAdd` lên kết quả cuối cùng với số lần tranh chấp giảm đi hàng nghìn lần).

#### Bước 4: Mapping (Ánh xạ)
- **Kiến trúc đích:** NVIDIA Tesla T4 (`40 SM`, mỗi SM tối đa 1.024 threads hoạt động).
- **Ánh xạ Grid/Block:** Chọn kích thước block $B \in \{128, 256, 512\}$ (bội số của kích thước Warp = 32), số block `gridDim.x` đủ lớn để bão hòa 40 SM (ví dụ `min((N + B - 1) / B, 40 * 8)` với Grid-Stride Loop).
- **Tối ưu truy cập bộ nhớ (Kirk & Hwu, 2010, Ch. 6.2):** Thread `t` và `t+1` trong cùng một Warp truy cập `a[idx]` và `a[idx+1]` liên tiếp nhau $\rightarrow$ đạt **100% Coalesced Global Memory Access**.
- **Lưu ý sai số số học & Định luật Amdahl (Kirk & Hwu, 2010, Ch. 7.5 & Ch. 10.2):**
  - Phép cộng dấu phẩy động **không có tính kết hợp** (*non-associative*): thứ tự cộng cây nhị phân trên GPU sẽ có sai khác rất nhỏ ($\approx 10^{-11}$ khi tích lũy `double`) so với cộng tuyến tính trên CPU — đây là hiện tượng chuẩn xác về mặt số học, không phải lỗi thuật toán.
  - Theo **Định luật Amdahl**, với bài toán *Memory-Bound* chỉ duyệt dữ liệu 1 lần như A1, chi phí khởi tạo (`init_ms`) và truyền PCIe (`h2d_ms`) chiếm tỷ trọng lớn so với tính toán thuần (`compute_ms`), do đó bắt buộc tách bạch 4 pha khi đo đạc.

---

## Phần 2: Bài A2 (Chủ đề 6) — Phân cụm K-means Song song (Phân khúc Khách hàng)

### 2.1. Bài toán & Cấu trúc Vòng lặp Lloyd
Cho tập dữ liệu hành vi khách hàng $X = \{\mathbf{x}_0, \dots, \mathbf{x}_{N-1}\} \subset \mathbb{R}^D$ ($N \in \{10^4, 10^5, 10^6\}$ khách hàng, $D$ đặc trưng hành vi) và số phân khúc $K$. Mục tiêu là tối thiểu hóa tổng bình phương sai số nội cụm (**SSE / Inertia**):
$$\text{SSE} = \sum_{i=0}^{N-1} \|\mathbf{x}_i - \boldsymbol{\mu}_{c_i}\|^2$$

Mỗi vòng lặp thuật toán Lloyd gồm 2 pha chính có đặc tính song song hóa khác nhau:
1. **Pha 1 — Gán cụm (Assignment):** Độ phức tạp $O(N \cdot K \cdot D)$. Hoàn toàn độc lập theo từng điểm $\mathbf{x}_i$.
2. **Pha 2 — Cập nhật tâm (Update):** Độ phức tạp $O(N \cdot D + K \cdot D)$. Xuất hiện **tranh chấp ghi (Race Condition)** khi nhiều điểm đồng thời cộng dồn vào chung $K$ tâm cụm.

### 2.2. Thiết kế 4 bước PCAM cho Bài A2

```mermaid
flowchart TB
    P["1. Partitioning<br/>Pha gán cụm: N tác vụ (1 điểm x_i / tác vụ)<br/>Pha cập nhật: K * D biến tổng tọa độ + K biến đếm"]
    C["2. Communication<br/>- Broadcast K tâm cụm (K*D float) tới mọi tác vụ<br/>- Reduction/Cộng dồn về K cụm (xử lý Race Condition)"]
    A1["3a. Agglomeration — Phương án 1 (Global atomicAdd)<br/>Mỗi thread gán cụm xong gọi atomicAdd trực tiếp<br/>lên d_new_centroids[K*D] và d_counts[K] ở Global Mem"]
    A2["3b. Agglomeration — Phương án 2 (Shared Mem + Reduction)<br/>Mỗi Block duy trì mảng cục bộ s_sums[K*D] & s_counts[K]<br/>trên Shared Memory -> cộng cục bộ -> gộp 1 lần ra Global Mem"]
    M["4. Mapping (Tesla T4 - sm_75)<br/>- Grid 1D: ceil(N / B) blocks, B in {128, 256, 512}<br/>- Kernel chia tâm (Divide): K*D threads cập nhật tâm mới & kiểm tra hội tụ tol"]

    P --> C
    C --> A1 --> M
    C --> A2 --> M
```

#### Bước 1: Partitioning (Phân hoạch)
- **Phân hoạch pha Khởi tạo (Initialization):**
  - *Random:* Chọn ngẫu nhiên không hoàn lại $K$ chỉ số trong $[0, N-1]$.
  - *K-means++:* Chọn tuần tự $K$ tâm; tại mỗi bước chọn tâm mới, khoảng cách nhỏ nhất từ mọi điểm $\mathbf{x}_i$ tới tập tâm hiện tại $D(\mathbf{x}_i)^2$ được tính độc lập cho từng điểm $i \in [0, N-1]$.
- **Phân hoạch pha Gán cụm (Assignment):** Chia theo miền dữ liệu khách hàng thành $N$ tác vụ mịn $T_i$: mỗi tác vụ nhận 1 điểm $\mathbf{x}_i \in \mathbb{R}^D$, tính khoảng cách Euclidean bình phương tới toàn bộ $K$ tâm cụm hiện tại $\boldsymbol{\mu}_0, \dots, \boldsymbol{\mu}_{K-1}$ và tìm nhãn $c_i = \arg\min_k \|\mathbf{x}_i - \boldsymbol{\mu}_k\|^2$.
- **Phân hoạch pha Cập nhật tâm (Update):** Chia theo $K$ cụm (tích lũy tổng vector $\mathbf{S}_k = \sum_{c_i = k} \mathbf{x}_i$ và bộ đếm $n_k = |\{i : c_i = k\}|$), sau đó chia theo $K \cdot D$ phần tử để tính tâm mới $\boldsymbol{\mu}_k^{\text{new}} = \mathbf{S}_k / n_k$ (giữ nguyên tâm cũ nếu cụm rỗng $n_k = 0$).

#### Bước 2: Communication (Truyền thông & Xử lý Race Condition)
- **Truyền thông đọc (One-to-All Broadcast):** Mọi tác vụ $T_i$ đều cần đọc chung mảng tâm cụm hiện tại `centroids[K * D]`. Vì kích thước $K \cdot D$ nhỏ hơn rất nhiều so với $N \cdot D$, dữ liệu tâm cụm được hưởng lợi mạnh từ **L1/L2 Cache** hoặc nạp vào **Shared Memory / Constant Cache** để tái sử dụng cho cả block.
- **Truyền thông ghi (Many-to-Few Reduction — Nguồn gốc Race Condition):** Nhiều tác vụ $T_i$ có chung nhãn cụm $c_i = k$ phải cùng cộng vào `new_centroids[k * D + d]` và `counts[k]`. Nếu ghi không đồng bộ sẽ mất dữ liệu (lost update). Cần cơ chế đồng bộ hóa nguyên tử hoặc tích lũy phân cấp (privatization).
- **Kiểm tra hội tụ (All-Reduce nhỏ):** Tính tổng bình phương độ dịch chuyển $\Delta = \sum_{k=0}^{K-1} \|\boldsymbol{\mu}_k^{\text{new}} - \boldsymbol{\mu}_k^{\text{old}}\|^2$ để so sánh với ngưỡng `tol` (dừng sớm nếu $\Delta < \text{tol}^2$).

#### Bước 3: Agglomeration (Gộp cụm — So sánh 2 Phương án Kỹ thuật)

Nhóm cài đặt và đối chiếu trực tiếp **2 chiến lược gộp cụm** cho bước cập nhật tâm để đánh giá chi phí tranh chấp:

| Tiêu chí | Phương án 1: Global Memory `atomicAdd` (`kmeans_cuda_atomic.cu`) | Phương án 2: Shared Memory cục bộ + Reduction (`kmeans_cuda_shmem.cu`) |
| :--- | :--- | :--- |
| **Cơ chế gộp** | Không gộp trung gian theo block. Sau khi tìm ra cụm gần nhất $c_i$, từng thread gọi thẳng `atomicAdd(&d_sums[c_i * D + d], x_i[d])` và `atomicAdd(&d_counts[c_i], 1)` trên Global Memory. | **Privatization theo Block:** Mỗi block cấp phát mảng cục bộ `s_sums[K * D]` và `s_counts[K]` trên **Shared Memory** (khởi tạo 0, `__syncthreads()`). Các thread trong block cộng vào Shared Memory của block mình trước. Cuối kernel, các thread hợp tác đẩy tổng của block ra Global Memory **đúng 1 lần/block**. |
| **Số lệnh `atomicAdd` lên Global Mem** | $O(N \cdot (D + 1))$ — rất lớn khi $N = 10^6$, tranh chấp cực cao khi $K$ nhỏ (nhiều thread cùng đâm vào 1 cụm). | $O(\text{num\_blocks} \cdot K \cdot (D + 1))$ — giảm tranh chấp Global Memory đi gấp **$B$ lần** (ví dụ 256 lần) khi số điểm mỗi cụm lớn. |
| **Giới hạn phần cứng** | Không bị giới hạn bởi dung lượng Shared Memory; chạy được với mọi $K, D$ rất lớn. | Yêu cầu $(K \cdot D + K) \times 4\text{ bytes} \le 48\text{ KB}$ (giới hạn tĩnh Shared Memory trên Tesla T4). Ví dụ với $D=32, K=128 \Rightarrow 16.5\text{ KB}$ (vừa đủ trong 48 KB); nếu vượt ngưỡng cần fallback sang `atomicAdd` hoặc chia lát (tiling theo chiều $D$). |

#### Bước 4: Mapping (Ánh xạ lên GPU NVIDIA Tesla T4)
- **Cấu hình thực thi Kernel Gán cụm & Tích lũy:**
  - Tổ chức Grid 1 chiều: `block_size` $B \in \{128, 256, 512\}$ (khảo sát thực nghiệm để tìm độ chiếm dụng SM — *Occupancy* — tối ưu), số block `grid_size = (N + B - 1) / B`.
  - Mỗi thread phụ trách 1 điểm khách hàng $i = \text{blockIdx.x} \cdot \text{blockDim.x} + \text{threadIdx.x}$ (kiểm tra biên `if (i < N)`).
  - Trong biến thể `Shared Memory`: cấp phát bộ nhớ động `extern __shared__ float smem[]` khi launch kernel `<<<grid, block, shmem_bytes>>>` để linh hoạt theo $K$ và $D$ tại runtime.
- **Phân hoạch động tài nguyên SM & Độ chiếm dụng — Occupancy (Kirk & Hwu, 2010, Ch. 5.4 & Ch. 6.3):**
  - Tài nguyên **Shared Memory** và **Registers** trên mỗi SM là hữu hạn và được chia sẻ giữa tất cả các block đang đồng trú trên SM đó.
  - Ở biến thể `Shared Memory`, ngay cả khi $(K \cdot D + K) \times 4\text{ bytes} \le 48\text{ KB}$ (hợp lệ để chạy), việc tiêu thụ Shared Memory quá lớn trên mỗi block sẽ làm **giảm số block đồng thời trên mỗi SM** (giảm số Warp sẵn sàng để che giấu độ trễ truy cập bộ nhớ — *latency hiding*). Do đó cần khảo sát thực nghiệm đồng thời cả $K$, $D$ và `block_size` để xác định ngưỡng mà `Shared Memory` vượt trội `atomicAdd`.
- **Phân tích tổ chức bộ nhớ dữ liệu (Row-Major / AoS vs Coalescing — Kirk & Hwu, 2010, Ch. 6.2):**
  - Tệp nhị phân `.bin` lưu dữ liệu khách hàng theo dạng **Row-Major (`data[i * D + d]`)** để giữ sự đơn giản, tương thích trực tiếp với `numpy` / `scikit-learn` và bản CPU.
  - Trên GPU, khi các thread liên tiếp `i` và `i+1` trong cùng một Warp cùng đọc chiều `d`, khoảng cách địa chỉ là `stride = D` (không liên tiếp tuyệt đối khi $D > 1$; tuy nhiên trên kiến trúc Turing `sm_75` có L1/L2 Cache lớn giúp giảm đáng kể chi phí strided access). Bố cục cột (*Structure of Arrays — SoA*, `data[d * N + i]`) là hướng tối ưu hóa mở rộng được ghi nhận trong đánh giá hiệu năng.
- **Cấu hình thực thi Kernel Cập nhật tâm mới (Divide & Check Convergence):**
  - Launch `K` hoặc `K * D` threads nhẹ để chia `d_sums[k*D + d] / d_counts[k]`, cập nhật `d_centroids`, tính độ dịch chuyển và reset mảng tổng cho vòng lặp kế tiếp ngay trên GPU — tránh truyền dữ liệu qua lại PCIe ở từng vòng lặp!
- **Quản lý truyền thông Host–Device (Khấu hao chi phí PCIe theo Định luật Amdahl):**
  - Mảng dữ liệu khách hàng `d_data` ($N \cdot D$ float) chỉ được copy **đúng 1 lần duy nhất (`h2d_ms`)** trước vòng lặp Lloyd.
  - Trong suốt `max_iters` vòng lặp, toàn bộ tính toán diễn ra khép kín trên VRAM của GPU (`compute_ms`), chỉ kéo kết quả `centroids` và `labels` về CPU **1 lần duy nhất (`d2h_ms`)** sau khi hội tụ.

---

## Phần 3: Đối chiếu Mục tiêu Kiểm chứng & Khảo sát Thực nghiệm

1. **Khảo sát tham số theo thiết kế PCAM:**
   - Quy mô khách hàng: $N \in \{10^4, 10^5, 10^6\}$.
   - Số chiều & số phân khúc: $D \in \{8, 16, 32, 64\}$, $K \in \{8, 32, 128\}$ (làm rõ mức độ tranh chấp của `atomicAdd` khi $K$ nhỏ vs khi $K$ lớn, và tác động của Shared Memory / Occupancy).
   - Tài nguyên GPU: `block_size` $\in \{128, 256, 512\}$.
   - Khởi tạo: **Random** vs **K-means++** (so sánh `init_ms`, số vòng lặp `iters` và chất lượng hội tụ `SSE`).
2. **Độ đo hiệu năng & thống kê:**
   - Tách bạch 4 pha (`io_ms`, `init_ms`, `h2d_ms + d2h_ms`, `compute_ms`).
   - Mỗi cấu hình chạy tối thiểu **5 lần**, báo cáo **Median**, **Min–Max** và **IQR**, tính $\text{Speedup} = T_{\text{CPU}} / T_{\text{GPU}}$ (cả tổng thời gian lẫn thời gian tính toán thuần).

---

## Phần 4: Tài liệu Tham khảo Kỹ thuật (Đã đối chiếu trực tiếp)
1. **David B. Kirk and Wen-mei W. Hwu**, *Programming Massively Parallel Processors: A Hands-on Approach* (1st Edition), Morgan Kaufmann / Elsevier, 2010 — đối chiếu Ch. 5.4 (*Memory as a Limiting Factor*), Ch. 6.1 (*Thread Divergence in Reduction*, Fig. 6.4–6.5), Ch. 6.2 (*Global Memory Coalescing*), Ch. 6.3 (*Dynamic Partitioning of SM Resources*), Ch. 7.5 (*Floating-Point Non-Associativity*), và Ch. 10.2 (*Amdahl's Law & Problem Decomposition*).
2. **Ian Foster**, *Designing and Building Parallel Programs*, Addison-Wesley, 1995 — Ch. 2 (Quy trình 4 bước PCAM).
3. **David Arthur and Sergei Vassilvitskii**, *"k-means++: The Advantages of Careful Seeding"*, *Proc. SODA '07*, pp. 1027–1035, 2007.
4. **Stuart P. Lloyd**, *"Least squares quantization in PCM"*, *IEEE Trans. Information Theory*, Vol. 28, No. 2, pp. 129–137, 1982.
5. **NVIDIA Corporation**, *CUDA C++ Programming Guide* (tham số kiến trúc Turing `sm_75` / Tesla T4).
