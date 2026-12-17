"""Regression checks for the published 17 December session. No GPU needed."""
import shutil
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from report_final import SESSION, factors, load_session, paired_totals


class FinalReportTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = load_session(SESSION)
        cls.gpu = cls.data['a2']
        cls.pairs = paired_totals(cls.gpu)

    def test_report_values(self):
        self.assertEqual(len(self.data['a1']), 12)
        self.assertAlmostEqual(self.data['a1'].speedup_compute_ms.max(), 32.2554, places=4)
        self.assertEqual(len(self.gpu), 324)
        self.assertEqual((self.gpu.speedup_total_ms > 1).sum(), 324)
        wall = self.gpu.speedup_wall_ms.gt(1).groupby(self.gpu.N).sum()
        self.assertEqual(wall.to_dict(), {10000: 0, 100000: 54, 1000000: 108})
        np.testing.assert_allclose(self.gpu.efficiency, self.gpu.speedup_compute_ms / 40)
        self.assertEqual(self.data['groups'].iters.agg(['min', 'median', 'max']).tolist(), [6, 26, 269])

    def test_paired_comparisons_and_saved_tables(self):
        table = factors(self.gpu, self.pairs)
        self.assertEqual(len(self.pairs), 162)
        self.assertTrue(table.pairs.eq(54).all())
        self.assertEqual(self.pairs.shared_wins.sum(), 99)
        self.assertEqual(self.pairs.tie.sum(), 0)
        for key, wins in [('D', [39, 37, 23]), ('K', [44, 36, 19]), ('block_size', [39, 39, 21])]:
            self.assertEqual(table.loc[table.factor == key, 'shared_wins'].tolist(), wins)
        for name, frame in [('factors', table), ('pairs', self.pairs), ('convergence', self.data['groups'])]:
            saved = pd.read_csv(SESSION / 'report' / (name + '.csv'))
            pd.testing.assert_frame_equal(frame, saved, check_dtype=False, check_names=False,
                                          check_exact=False, rtol=1e-10, atol=1e-10)

    def test_pairing_requires_matching_blocks(self):
        missing = self.gpu.iloc[1:]
        with self.assertRaises(ValueError):
            paired_totals(missing)
        with self.assertRaises(ValueError):
            paired_totals(pd.concat([self.gpu, self.gpu.iloc[:1]]))

    def test_reject_changed_csv(self):
        with tempfile.TemporaryDirectory() as tmp:
            copy = Path(tmp) / 'session'
            shutil.copytree(SESSION, copy)
            with (copy / 'a1.csv').open('ab') as out:
                out.write(b'\n')
            with self.assertRaisesRegex(ValueError, 'Checksum mismatch'):
                load_session(copy)


if __name__ == '__main__':
    unittest.main()
