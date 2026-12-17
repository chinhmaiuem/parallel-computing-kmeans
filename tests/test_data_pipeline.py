"""Synthetic fixtures test tooling only; never experiment results."""
import importlib.util
import hashlib
from pathlib import Path
import struct
import tempfile
import unittest
from unittest.mock import patch
import subprocess
import json

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]


def module(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / 'scripts' / (name + '.py'))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


gen, bench, plot = [module(n) for n in ['generate_data', 'run_benchmark', 'plot_results']]


class PipelineTests(unittest.TestCase):
    def test_sample_matches_manifest_and_csv(self):
        folder = ROOT / 'tests' / 'sample_data'
        item, = json.loads((folder/'manifest.json').read_bytes())['datasets']
        path = folder/item['file']
        raw = path.read_bytes()
        self.assertEqual(hashlib.sha256(raw).hexdigest(), item['sha256'])
        self.assertEqual(struct.unpack('<ii', raw[:8]), (100, 3))
        values = np.frombuffer(raw[8:], dtype='<f4').reshape(100, 3)
        csv = np.loadtxt(path.with_suffix('.csv'), delimiter=',', skiprows=1, dtype='<f4')
        np.testing.assert_array_equal(values, csv)
        np.testing.assert_allclose(values.mean(axis=0), 0, atol=1e-6)

    @patch.object(bench, 'probe', return_value={'fixture': True})
    def test_a1_sizes_and_a2_plan_do_not_share_inputs(self, _probe):
        with tempfile.TemporaryDirectory() as tmp:
            for task, count in [('a1', 16), ('a2', 42)]:
                out = Path(tmp)/f'{task}.csv'
                args = ['runner', '--task', task, '--data-dir', str(ROOT/'tests/sample_data'),
                        '--out', str(out), '--plan-only']
                with patch('sys.argv', args):
                    bench.main()
                meta = json.loads((out.with_suffix('.logs')/'environment.json').read_bytes())
                cmds = meta['commands']
                self.assertEqual(len(cmds), count)
                if task == 'a1':
                    self.assertEqual({int(c[c.index('--n')+1]) for c in cmds},
                                     {10_000, 100_000, 1_000_000, 10_000_000})
                else:
                    self.assertTrue(all(c[c.index('--input')+1].endswith('customers_n100_d3.bin')
                                        for c in cmds))

    def test_binary_contract_and_reproducibility(self):
        x, _, _ = gen.generate(101, 3, 4, 42)
        np.testing.assert_array_equal(x, gen.generate(101, 3, 4, 42)[0])
        np.testing.assert_allclose(x.mean(axis=0), 0, atol=1e-6)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'small.bin'
            gen.write_bin(path, x)
            raw = path.read_bytes()
            self.assertEqual(struct.unpack('<ii', raw[:8]), (101, 3))
            self.assertEqual(len(raw), 8+101*3*4)
            np.testing.assert_array_equal(np.frombuffer(raw[8:], dtype='<f4').reshape(101, 3), x)

    def test_bad_data(self):
        with self.assertRaises(ValueError):
            gen.generate(2, 3, 4, 42)

    def test_csv_contract(self):
        header = 'algo,N,block_size,io_ms,init_ms,h2d_ms,compute_ms,d2h_ms,total_ms,result,abs_error\n'
        row = 'cpu,10,1,0,1,0,2,0,3,-5,0\n'
        bench.parse_output(header+row, 'a1', dict(algo='cpu', N=10, block_size=1))
        for text in [row, header+row+row, header+row.replace(',2,', ',nan,'), header+row.replace(',3,-5', ',8,-5')]:
            with self.assertRaises(ValueError):
                bench.parse_output(text, 'a1', dict(algo='cpu', N=10, block_size=1))
        with self.assertRaises(ValueError):
            bench.parse_output(header+row, 'a1', dict(N=20))

    def fixture(self):
        rows = []
        for algo, times in [('cpu', [8,9,10,11,12]), ('cuda', [2,3,4,5,6])]:
            for run, t in enumerate(times):
                row = dict(task='a1', dataset='fixture-only', seed=42, N=100, D='', K='', init='',
                           algo=algo, block_size=1 if algo=='cpu' else 128, run=run)
                row.update({m: 0 for m in plot.METRICS})
                row.update(compute_ms=t, total_ms=t+2)
                rows.append(row)
        return pd.DataFrame(rows)

    def test_statistics_and_speedup(self):
        s = plot.summarize(self.fixture())
        cpu, gpu = s[s.algo=='cpu'].iloc[0], s[s.algo=='cuda'].iloc[0]
        self.assertEqual(cpu.compute_ms_median, 10)
        self.assertEqual(cpu.compute_ms_iqr, 2)
        self.assertEqual(gpu.speedup_compute_ms, 2.5)
        self.assertEqual(gpu.speedup_total_ms, 2)

    def test_speedup_per_sm_preserves_values_above_one(self):
        summary = pd.DataFrame({'algo': ['cpu', 'cuda_atomic', 'cuda_shmem'],
                                'speedup_compute_ms': [1, 20, 48]})
        result = plot.add_efficiency(summary, 40, 'Tesla T4 SM count')
        self.assertTrue(pd.isna(result.efficiency.iloc[0]))
        np.testing.assert_allclose(result.efficiency.iloc[1:], [0.5, 1.2])
        for p, label in [(0, 'SM'), (float('inf'), 'SM'), (40, ' ')]:
            with self.assertRaises(ValueError):
                plot.add_efficiency(summary, p, label)

    def test_missing_runs_duplicates_and_baseline(self):
        f = self.fixture()
        for bad in [f.iloc[:-1], pd.concat([f, f.iloc[:1]]), f[f.algo=='cuda']]:
            with self.assertRaises(ValueError):
                plot.summarize(bad)

    def test_zero_time_not_infinite(self):
        f = self.fixture()
        f.loc[f.algo=='cuda', 'compute_ms'] = 0
        s = plot.summarize(f)
        self.assertTrue(s[s.algo=='cuda'].speedup_compute_ms.isna().all())

    # Keep the real subprocess module available to platform.platform() (uname -p on Linux).
    @patch.object(bench, 'probe', return_value={'fixture': True})
    @patch.object(bench, 'subprocess', spec=subprocess)
    def test_runner_warmup_and_failure_provenance(self, runner_process, _probe):
        # Fake process outputs ONLY test orchestration; never saved as benchmark evidence.
        header = 'algo,N,block_size,io_ms,init_ms,h2d_ms,compute_ms,d2h_ms,total_ms,result,abs_error\n'
        def process(cmd, **kwargs):
            algo = cmd[cmd.index('--algo')+1]
            block = 1 if algo == 'cpu' else 128
            return subprocess.CompletedProcess(cmd, 0, header+f'{algo},10,{block},0,1,0,2,0,3,-5,0\n', '')
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)/'fixture.csv'
            args = ['runner', '--task','a1','--sizes','10','--blocks','128','--executable',__file__,'--out',str(out)]
            runner_process.run.side_effect = process
            with patch('sys.argv', args):
                bench.main()
            self.assertEqual(runner_process.run.call_count, 12)  # 2 configs * (1 warmup + 5 measured)
            self.assertEqual(len(pd.read_csv(out)), 10)
            env = out.with_suffix('.logs')/'environment.json'
            self.assertEqual(json.loads(env.read_text())['status'], 'complete')
            bad = Path(tmp)/'failure.csv'
            args[-1] = str(bad)
            runner_process.run.side_effect = None
            runner_process.run.return_value = subprocess.CompletedProcess([], 2, '', 'intentional fixture failure')
            with patch('sys.argv', args):
                with self.assertRaises(RuntimeError):
                    bench.main()
            meta = json.loads((bad.with_suffix('.logs')/'environment.json').read_text())
            self.assertEqual(meta['status'], 'failed')

    @patch.object(bench, 'probe', return_value={'fixture': True})
    def test_a2_iteration_cap_in_planned_commands(self, _probe):
        with tempfile.TemporaryDirectory() as tmp:
            gen.write_bin(Path(tmp)/'small.bin', gen.generate(32, 3, 4, 42)[0])
            for cap, args in [(300, []), (100, ['--max-iters', '100'])]:
                out = Path(tmp)/f'plan-{cap}.csv'
                with patch('sys.argv', ['runner', '--data-dir', tmp, '--out', str(out),
                                        '--plan-only', *args]):
                    bench.main()
                meta = json.loads((out.with_suffix('.logs')/'environment.json').read_text())
                self.assertEqual(meta['settings']['max_iters'], cap)
                self.assertEqual(len(meta['commands']), 42)
                for cmd in meta['commands']:
                    self.assertEqual(cmd[cmd.index('--max-iters')+1], str(cap))

    def test_a2_matrix_and_cli(self):
        import argparse
        with tempfile.TemporaryDirectory() as tmp:
            gen.write_bin(Path(tmp)/'small.bin', gen.generate(32,3,4,42)[0])
            a = argparse.Namespace(task='a2', executable=Path('a2'), data_dir=Path(tmp),
                clusters=[4], inits=['random','kmeans++'], blocks=[128,256], seed=42,max_iters=100,tol=1e-4)
            configs = list(bench.configurations(a))
            self.assertEqual(len(configs),10)
            self.assertEqual(sum(e['algo']=='cpu' for _,e,_ in configs),2)


if __name__ == '__main__':
    unittest.main()
