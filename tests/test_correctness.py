"""Bo kiem thu do chinh xac cho Bai A1 (Dot Product) va Bai A2 (K-means).

Chay truc tiep:
    python3 tests/test_correctness.py
hoac qua Makefile sau khi bien dich tren GPU:
    make test
"""

import csv
import io
import math
import os
from pathlib import Path
import struct
import subprocess
import tempfile
import unittest

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
BIN_DIR = REPO_ROOT / "build" / "bin"
A1_BIN = BIN_DIR / ("a1_dot.exe" if os.name == "nt" else "a1_dot")
A2_BIN = BIN_DIR / ("a2_kmeans.exe" if os.name == "nt" else "a2_kmeans")

TIME_PHASES = ("io_ms", "init_ms", "h2d_ms", "compute_ms", "d2h_ms")
A1_REQUIRED_COLS = (
    "algo",
    "N",
    "block_size",
    *TIME_PHASES,
    "total_ms",
    "result",
    "abs_error",
)
A2_REQUIRED_COLS = (
    "algo",
    "init",
    "N",
    "D",
    "K",
    "block_size",
    *TIME_PHASES,
    "total_ms",
    "iters",
    "sse",
)


def write_dataset_bin(path: Path, data: np.ndarray) -> None:
    """Ghi ma tran N x D theo dung giao uoc include/common.hpp (<ii + <f4 row-major)."""
    arr = np.ascontiguousarray(data, dtype="<f4")
    if arr.ndim != 2 or arr.shape[0] <= 0 or arr.shape[1] <= 0:
        raise ValueError("Du lieu phai la ma tran 2D khac rong (N > 0, D > 0)")
    if not np.isfinite(arr).all():
        raise ValueError("Du lieu chua gia tri NaN hoac Inf")
    with Path(path).open("wb") as f:
        f.write(struct.pack("<ii", arr.shape[0], arr.shape[1]))
        f.write(arr.tobytes(order="C"))


def read_dataset_bin(path: Path) -> np.ndarray:
    """Doc ma tran N x D theo dung giao uoc include/common.hpp."""
    raw = Path(path).read_bytes()
    if len(raw) < 8:
        raise ValueError("Tep .bin qua ngan, thieu header 8 byte")
    n, d = struct.unpack("<ii", raw[:8])
    expected_bytes = 8 + n * d * 4
    if n <= 0 or d <= 0 or len(raw) != expected_bytes:
        raise ValueError(f"Header ({n}, {d}) khong khop kich thuoc tep {len(raw)} byte")
    return np.frombuffer(raw[8:], dtype="<f4").reshape(n, d).copy()


def parse_csv_rows(stdout: str, required_cols) -> list[dict[str, str]]:
    """Phan tich va kiem chung dinh dang CSV chuan tu stdout cua binary."""
    text = stdout.strip()
    if not text:
        raise ValueError("stdout rong, khong co du lieu CSV")
    reader = csv.DictReader(io.StringIO(text))
    if not reader.fieldnames or not set(required_cols).issubset(reader.fieldnames):
        raise ValueError(
            f"Thieu cot CSV bat buoc. Co: {reader.fieldnames}, can: {required_cols}"
        )
    rows = list(reader)
    if not rows:
        raise ValueError("Khong co dong ket qua nao trong stdout")
    for row in rows:
        for phase in (*TIME_PHASES, "total_ms"):
            val = float(row[phase])
            if not math.isfinite(val) or val < 0.0:
                raise ValueError(f"Gia tri thoi gian khong hop le {phase}={row[phase]}")
        phase_sum = sum(float(row[p]) for p in TIME_PHASES)
        if abs(float(row["total_ms"]) - phase_sum) > 0.002:
            raise ValueError(
                f"total_ms ({row['total_ms']}) khong khop tong 5 pha ({phase_sum:.4f})"
            )
    return rows


def run_executable(cmd: list[str], timeout: float = 120.0) -> subprocess.CompletedProcess:
    """Chay tep thuc thi va tra ve ket qua stdout/stderr."""
    return subprocess.run(
        cmd,
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        timeout=timeout,
    )


class TestBinaryAndCsvContract(unittest.TestCase):
    """Kiem tra giao uoc tep .bin va ham parse CSV (chay doc lap khong can GPU)."""

    def test_binary_roundtrip_little_endian(self):
        rng = np.random.default_rng(42)
        expected = rng.normal(0.0, 1.0, size=(37, 5)).astype("<f4")
        with tempfile.TemporaryDirectory() as tmp:
            bin_path = Path(tmp) / "sample.bin"
            write_dataset_bin(bin_path, expected)
            self.assertEqual(bin_path.stat().st_size, 8 + 37 * 5 * 4)
            loaded = read_dataset_bin(bin_path)
            np.testing.assert_array_equal(loaded, expected)

    def test_csv_parser_detects_bad_total(self):
        good_csv = (
            "algo,N,block_size,io_ms,init_ms,h2d_ms,compute_ms,d2h_ms,total_ms,result,abs_error\n"
            "cuda,1000,256,0.1000,0.2000,0.3000,0.4000,0.0500,1.0500,12.345678,1.000e-11\n"
        )
        rows = parse_csv_rows(good_csv, A1_REQUIRED_COLS)
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["algo"], "cuda")

        bad_csv = (
            "algo,N,block_size,io_ms,init_ms,h2d_ms,compute_ms,d2h_ms,total_ms,result,abs_error\n"
            "cuda,1000,256,0.1000,0.2000,0.3000,0.4000,0.0500,9.9999,12.345678,1.000e-11\n"
        )
        with self.assertRaises(ValueError):
            parse_csv_rows(bad_csv, A1_REQUIRED_COLS)


@unittest.skipUnless(A1_BIN.is_file(), f"Chua bien dich {A1_BIN} (chay 'make a1' tren GPU)")
class TestA1DotProductCorrectness(unittest.TestCase):
    """Kiem chung do chinh xac Bai A1: CPU vs CUDA vs numpy.dot."""

    def test_matches_numpy_dot_via_binary_input(self):
        rng = np.random.default_rng(2026)
        n = 10007  # Co tinh chon so le khong chia het cho 128/256/512
        vec_a = rng.uniform(-1.0, 1.0, size=n).astype("<f4")
        vec_b = rng.uniform(-1.0, 1.0, size=n).astype("<f4")
        expected_dot = float(np.dot(vec_a.astype(np.float64), vec_b.astype(np.float64)))

        stacked = np.concatenate([vec_a, vec_b]).reshape(2, n)
        with tempfile.TemporaryDirectory() as tmp:
            bin_path = Path(tmp) / "dot_input.bin"
            write_dataset_bin(bin_path, stacked)

            for block_size in (128, 256, 512):
                proc = run_executable([
                    str(A1_BIN),
                    "--input", str(bin_path),
                    "--algo", "both",
                    "--block-size", str(block_size),
                    "--header",
                ])
                self.assertEqual(proc.returncode, 0, msg=proc.stderr)
                rows = parse_csv_rows(proc.stdout, A1_REQUIRED_COLS)
                self.assertEqual(len(rows), 2)

                cpu_row, cuda_row = rows[0], rows[1]
                self.assertEqual(cpu_row["algo"], "cpu")
                self.assertEqual(cuda_row["algo"], "cuda")
                self.assertEqual(int(cpu_row["N"]), n)
                self.assertEqual(int(cuda_row["N"]), n)

                cpu_val = float(cpu_row["result"])
                cuda_val = float(cuda_row["result"])
                abs_err = float(cuda_row["abs_error"])

                self.assertLessEqual(abs(cpu_val - expected_dot), 1e-4)
                self.assertLessEqual(abs(cuda_val - expected_dot), 1e-4)
                self.assertLessEqual(abs_err, 1e-5)

    def test_seeded_generation_and_invalid_block_size(self):
        proc = run_executable([
            str(A1_BIN),
            "--n", "100000",
            "--algo", "cuda",
            "--block-size", "256",
            "--seed", "42",
            "--verify",
            "--header",
        ])
        self.assertEqual(proc.returncode, 0, msg=proc.stderr)
        rows = parse_csv_rows(proc.stdout, A1_REQUIRED_COLS)
        self.assertEqual(len(rows), 1)
        self.assertLessEqual(float(rows[0]["abs_error"]), 1e-5)

        bad_proc = run_executable([
            str(A1_BIN),
            "--n", "1024",
            "--algo", "cuda",
            "--block-size", "100",  # Khong phai luy thua cua 2
        ])
        self.assertNotEqual(bad_proc.returncode, 0)


def make_separated_blobs(n: int, d: int, k: int, seed: int = 42) -> np.ndarray:
    """Tao tap du lieu K cum tach biet ro de doi chieu chat luong hoi tu SSE."""
    rng = np.random.default_rng(seed)
    # Dat tam cum cach xa nhau (khoang cach >= 15) de K-means++ va sklearn hoi tu ve cung cuc tieu
    centers = np.zeros((k, d), dtype=np.float64)
    for c in range(k):
        centers[c, c % d] = 20.0 * (c // d + 1)
        centers[c, (c + 1) % d] = -15.0 * (c % 2)
    labels = np.arange(n) % k
    rng.shuffle(labels)
    points = centers[labels] + rng.normal(0.0, 0.25, size=(n, d))
    return points.astype("<f4")


@unittest.skipUnless(A2_BIN.is_file(), f"Chua bien dich {A2_BIN} (chay 'make a2' tren GPU)")
class TestA2KMeansCorrectness(unittest.TestCase):
    """Kiem chung Bai A2: CPU vs CUDA atomicAdd vs CUDA Shared Memory vs scikit-learn."""

    def _run_a2(
        self,
        bin_path: Path,
        algo: str,
        k: int,
        init: str = "kmeans++",
        block_size: int = 256,
        seed: int = 42,
        max_iters: int = 100,
        tol: float = 1e-4,
    ) -> dict[str, str]:
        proc = run_executable([
            str(A2_BIN),
            "--input", str(bin_path),
            "--algo", algo,
            "--k", str(k),
            "--init", init,
            "--block-size", str(block_size),
            "--seed", str(seed),
            "--max-iters", str(max_iters),
            "--tol", str(tol),
            "--header",
        ])
        self.assertEqual(
            proc.returncode, 0, msg=f"Loi khi chay {algo}/{init}: {proc.stderr}"
        )
        rows = parse_csv_rows(proc.stdout, A2_REQUIRED_COLS)
        self.assertEqual(len(rows), 1)
        row = rows[0]
        self.assertEqual(row["algo"], algo)
        self.assertEqual(row["init"], init)
        self.assertEqual(int(row["K"]), k)
        sse = float(row["sse"])
        iters = int(row["iters"])
        self.assertTrue(math.isfinite(sse) and sse >= 0.0)
        self.assertGreaterEqual(iters, 1)
        self.assertLessEqual(iters, max_iters)
        return row

    def test_cpu_and_cuda_variants_match_sklearn_sse(self):
        from sklearn.cluster import KMeans

        n, d, k = 1007, 4, 4  # N khong chia het cho block_size
        data = make_separated_blobs(n, d, k, seed=42)

        sk = KMeans(n_clusters=k, init="k-means++", n_init=10, random_state=42, tol=1e-4)
        sk.fit(data.astype(np.float64))
        sklearn_sse = float(sk.inertia_)

        with tempfile.TemporaryDirectory() as tmp:
            bin_path = Path(tmp) / "blobs_1007.bin"
            write_dataset_bin(bin_path, data)

            for init_method in ("random", "kmeans++"):
                cpu_row = self._run_a2(bin_path, "cpu", k, init=init_method, seed=42)
                cpu_sse = float(cpu_row["sse"])

                # Doi chieu chat luong hoi tu K-means++ voi scikit-learn
                if init_method == "kmeans++":
                    rel_to_sklearn = abs(cpu_sse - sklearn_sse) / max(sklearn_sse, 1e-9)
                    self.assertLessEqual(
                        rel_to_sklearn,
                        1e-3,
                        msg=f"CPU SSE ({cpu_sse}) lech sklearn ({sklearn_sse})",
                    )

                # Ca 2 bien the CUDA phai khop sat CPU (cung seed -> khong race condition)
                for backend in ("cuda_atomic", "cuda_shmem"):
                    for block_size in (128, 256):
                        gpu_row = self._run_a2(
                            bin_path,
                            backend,
                            k,
                            init=init_method,
                            block_size=block_size,
                            seed=42,
                        )
                        gpu_sse = float(gpu_row["sse"])
                        rel_diff = abs(gpu_sse - cpu_sse) / max(cpu_sse, 1e-9)
                        self.assertLessEqual(
                            rel_diff,
                            1e-3,
                            msg=(
                                f"{backend} (B={block_size}, {init_method}) SSE={gpu_sse} "
                                f"lech CPU SSE={cpu_sse} (nghi ngo race condition)"
                            ),
                        )

    def test_edge_cases_k1_and_empty_clusters_no_nan(self):
        # Ca bien 1: K = 1 -> SSE phai khop chinh xac tong binh phuong khoang cach toi trung binh
        rng = np.random.default_rng(7)
        data_k1 = rng.normal(2.0, 1.5, size=(120, 3)).astype("<f4")
        mean_pt = data_k1.astype(np.float64).mean(axis=0)
        exact_sse_k1 = float(np.sum((data_k1.astype(np.float64) - mean_pt) ** 2))

        # Ca bien 2: Tat ca diem trung nhau (K=4 -> 3 cum rong, tuyet doi khong chia cho 0 / NaN)
        data_dup = np.full((64, 4), 3.5, dtype="<f4")

        with tempfile.TemporaryDirectory() as tmp:
            p_k1 = Path(tmp) / "k1.bin"
            p_dup = Path(tmp) / "dup.bin"
            write_dataset_bin(p_k1, data_k1)
            write_dataset_bin(p_dup, data_dup)

            for backend in ("cpu", "cuda_atomic", "cuda_shmem"):
                row_k1 = self._run_a2(p_k1, backend, k=1, init="random", seed=42)
                rel_err = abs(float(row_k1["sse"]) - exact_sse_k1) / max(exact_sse_k1, 1e-9)
                self.assertLessEqual(rel_err, 1e-4)

                row_dup = self._run_a2(p_dup, backend, k=4, init="kmeans++", seed=42)
                self.assertLessEqual(float(row_dup["sse"]), 1e-6)


if __name__ == "__main__":
    unittest.main(verbosity=2)
