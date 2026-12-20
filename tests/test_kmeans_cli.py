"""Kiểm tra giao ước CLI/CSV A2 trên executable đã build bằng make a2."""

import csv
import math
import os
from pathlib import Path
import struct
import subprocess
import tempfile
import unittest


ROOT = Path(__file__).resolve().parents[1]
A2_BIN = ROOT / "build" / "bin" / ("a2_kmeans.exe" if os.name == "nt" else "a2_kmeans")
TIMES = ("io_ms", "init_ms", "h2d_ms", "compute_ms", "d2h_ms")
CSV_FIELDS = ("algo", "init", "N", "D", "K", "block_size", *TIMES, "total_ms", "iters", "sse")


class TestKMeansCli(unittest.TestCase):
    def setUp(self):
        temp_dir = tempfile.TemporaryDirectory()
        self.addCleanup(temp_dir.cleanup)
        self.data_path = Path(temp_dir.name) / "two clusters.bin"
        # Tâm tính tay là (1, 0) và (10, 3). Tổng SSE của hai cụm bằng 4.
        self.data = struct.pack("<ii12f", 6, 2, 0, 0, 1, 0, 2, 0, 10, 2, 10, 3, 10, 4)
        self.data_path.write_bytes(self.data)

    def run_cli(self, *args):
        return subprocess.run([str(A2_BIN), *map(str, args)], capture_output=True, text=True, timeout=60)

    def test_three_backends_print_one_csv_record_with_all_phases(self):
        for backend in ("cpu", "cuda_atomic", "cuda_shmem"):
            with self.subTest(backend=backend):
                proc = self.run_cli("--input", self.data_path, "--algo", backend, "--k", 2,
                                    "--init", "kmeans++", "--block-size", 128, "--seed", 42,
                                    "--max-iters", 100, "--tol", "1e-4", "--header")
                self.assertEqual(proc.returncode, 0, proc.stderr)
                self.assertEqual(proc.stderr, "")
                header, record = list(csv.reader(proc.stdout.splitlines()))
                self.assertEqual(tuple(header), CSV_FIELDS)
                self.assertEqual(len(record), len(CSV_FIELDS))
                row = dict(zip(header, record))
                self.assertEqual(record[:6], [backend, "kmeans++", "6", "2", "2", "128"])
                times = [float(row[field]) for field in TIMES]
                self.assertTrue(all(math.isfinite(ms) and ms >= 0 for ms in times))
                self.assertAlmostEqual(float(row["total_ms"]), sum(times), delta=0.001)
                self.assertAlmostEqual(float(row["sse"]), 4.0, delta=1e-6)
                if backend == "cpu":
                    self.assertEqual(float(row["h2d_ms"]), 0.0)
                    self.assertEqual(float(row["d2h_ms"]), 0.0)

    def test_grid_blocks_cap_keeps_result_and_csv_schema(self):
        for backend in ("cuda_atomic", "cuda_shmem"):
            for grid_blocks in (1, 2):
                with self.subTest(backend=backend, grid_blocks=grid_blocks):
                    proc = self.run_cli("--input", self.data_path, "--algo", backend, "--k", 2,
                                        "--init", "kmeans++", "--block-size", 32,
                                        "--grid-blocks", grid_blocks, "--header")
                    self.assertEqual(proc.returncode, 0, proc.stderr)
                    header, record = list(csv.reader(proc.stdout.splitlines()))
                    self.assertEqual(tuple(header), CSV_FIELDS)
                    row = dict(zip(header, record))
                    self.assertAlmostEqual(float(row["sse"]), 4.0, delta=1e-6)

    def test_default_cpu_writes_only_data_without_header(self):
        proc = self.run_cli("--input", self.data_path, "--k", 2)
        self.assertEqual(proc.returncode, 0, proc.stderr)
        record, = list(csv.reader(proc.stdout.splitlines()))
        self.assertEqual(len(record), 14)
        self.assertEqual(record[:6], ["cpu", "random", "6", "2", "2", "256"])

    def test_help_does_not_emit_csv(self):
        proc = self.run_cli("--help")
        self.assertEqual(proc.returncode, 0)
        self.assertEqual(proc.stdout, "")
        self.assertIn("--input", proc.stderr)
        self.assertIn("--grid-blocks", proc.stderr)

    def test_invalid_input_and_flags_keep_stdout_empty(self):
        truncated = self.data_path.with_name("truncated.bin")
        truncated.write_bytes(self.data[:-4])
        cases = (
            ((), "--input"),
            (("--input", self.data_path, "--K", 2), "--K"),
            (("--input", self.data_path, "--k"), "--k"),
            (("--input", self.data_path, "--k", "2x"), "--k"),
            (("--input", self.data_path, "--k", 7), "K <= N"),
            (("--input", self.data_path, "--algo", "gpu"), "--algo"),
            (("--input", self.data_path, "--init", "uniform"), "--init"),
            (("--input", self.data_path, "--block-size", 0), "--block-size"),
            (("--input", self.data_path, "--algo", "cuda_atomic", "--grid-blocks", 0), "--grid-blocks"),
            (("--input", self.data_path, "--grid-blocks", "2x"), "--grid-blocks"),
            (("--input", self.data_path, "--max-iters", 0), "--max-iters"),
            (("--input", self.data_path, "--seed", -1), "--seed"),
            (("--input", self.data_path, "--seed", 4294967296), "--seed"),
            (("--input", self.data_path, "--tol", "nan"), "--tol"),
            (("--input", truncated), "bi thieu"),
            (("--input", self.data_path.with_name("missing.bin")), "Khong the mo"),
        )
        for args, diagnostic in cases:
            with self.subTest(args=args):
                proc = self.run_cli("--header", *args)
                self.assertNotEqual(proc.returncode, 0)
                self.assertEqual(proc.stdout, "")
                self.assertIn(diagnostic, proc.stderr)


if __name__ == "__main__":
    unittest.main(verbosity=2)
