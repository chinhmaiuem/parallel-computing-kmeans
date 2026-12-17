"""Run real executables, preserve raw output, validate CSV, and capture provenance."""
import argparse
import csv
from datetime import datetime, timezone
import hashlib
import io
import itertools
import json
import math
import os
from pathlib import Path
import platform
import struct
import subprocess
import time

TIMES = ['io_ms', 'init_ms', 'h2d_ms', 'compute_ms', 'd2h_ms', 'total_ms']
FIELDS = ['task', 'dataset', 'seed', 'run', 'algo', 'init', 'N', 'D', 'K', 'block_size',
          *TIMES, 'iters', 'sse', 'result', 'abs_error', 'wall_ms']


def parse_output(stdout, task, expected):
    required = ['algo', 'N', 'block_size', *TIMES]
    required += ['init', 'D', 'K', 'iters', 'sse'] if task == 'a2' else ['result', 'abs_error']
    reader = csv.DictReader(io.StringIO(stdout.strip()))
    if not reader.fieldnames or not set(required).issubset(reader.fieldnames):
        raise ValueError('Missing CSV header/columns; diagnostics must go to stderr')
    rows = list(reader)
    if len(rows) != 1 or None in rows[0]:
        raise ValueError('Expected exactly one result row per invocation')
    row = rows[0]
    for key in required:
        if key in ('algo', 'init'):
            continue
        value = float(row[key])
        if not math.isfinite(value) or (key != 'result' and value < 0):
            raise ValueError(f'Invalid {key}: {row[key]}')
    for key, value in expected.items():
        if key in ('N', 'D', 'K', 'block_size'):
            matches = float(row[key]) == value
        else:
            matches = row[key] == value
        if not matches:
            raise ValueError(f'Unexpected {key}: {row[key]} (expected {value})')
    if abs(float(row['total_ms']) - sum(float(row[k]) for k in TIMES[:-1])) > 0.001:
        raise ValueError('total_ms does not equal the sum of timed phases')
    return row


def probe(cmd):
    try:
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=15)
        return {'returncode': r.returncode, 'stdout': r.stdout, 'stderr': r.stderr}
    except (OSError, subprocess.TimeoutExpired) as e:
        return {'unavailable': str(e)}


def configurations(a):
    exe = str(a.executable.resolve())
    if a.task == 'a1':
        for n in a.sizes:
            for algo in ('cpu', 'cuda'):
                for block in ([1] if algo == 'cpu' else a.blocks):
                    expected = dict(algo=algo, N=n, block_size=block)
                    cmd = [exe, '--n', str(n), '--algo', algo, '--seed', str(a.seed), '--header']
                    if algo == 'cuda':
                        cmd += ['--block-size', str(block), '--verify']
                    yield 'generated-vectors', expected, cmd
    else:
        files = sorted(a.data_dir.glob('*.bin'))
        if not files:
            raise ValueError('No .bin datasets found')
        for path in files:
            with path.open('rb') as f:
                n, d = struct.unpack('<ii', f.read(8))
            if min(n, d) <= 0 or path.stat().st_size != 8 + n * d * 4:
                raise ValueError(f'Invalid dataset: {path}')
            for k, init, algo in itertools.product(a.clusters, a.inits, ['cpu', 'cuda_atomic', 'cuda_shmem']):
                if k > n:
                    raise ValueError(f'K={k} exceeds N={n}')
                for block in ([a.blocks[0]] if algo == 'cpu' else a.blocks):
                    expected = dict(algo=algo, N=n, D=d, K=k, init=init, block_size=block)
                    # Keep these flags in sync with src/a2_kmeans/main_kmeans.cu.
                    cmd = [exe, '--input', str(path.resolve()), '--algo', algo, '--k', str(k),
                           '--init', init, '--block-size', str(block), '--seed', str(a.seed),
                           '--max-iters', str(a.max_iters), '--tol', str(a.tol), '--header']
                    yield path.name, expected, cmd


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--task', choices=['a1', 'a2'], default='a2')
    p.add_argument('--executable', type=Path)
    p.add_argument('--data-dir', type=Path, default=Path('data'))
    p.add_argument('--sizes', type=int, nargs='+', help='A1 vector lengths. A2 uses .bin headers.')
    p.add_argument('--clusters', type=int, nargs='+', default=[4, 8, 16])
    p.add_argument('--inits', nargs='+', choices=['random', 'kmeans++'], default=['random', 'kmeans++'])
    p.add_argument('--blocks', type=int, nargs='+', default=[128, 256, 512])
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--runs', type=int, default=5)
    p.add_argument('--warmups', type=int, default=1)
    p.add_argument('--timeout', type=float, default=600)
    p.add_argument('--max-iters', type=int, default=300, help='A2 iteration cap (default: 300)')
    p.add_argument('--tol', type=float, default=1e-4)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--plan-only', action='store_true', help='Write commands only; no result CSV')
    a = p.parse_args()
    if a.task == 'a2' and a.sizes is not None:
        p.error('For A2, set --sizes in generate_data.py and select --data-dir here')
    if a.sizes is None:
        a.sizes = [10000, 100000, 1000000, 10000000] if a.task == 'a1' else []
    if a.runs < 5 or a.warmups < 0 or not 0 < a.timeout < float('inf') or a.max_iters < 1 or not 0 < a.tol < float('inf'):
        p.error('Require runs >= 5, warmups >= 0, positive timeout/max-iters/tol')
    if any(n <= 0 for n in a.sizes + a.clusters) or any(b < 32 or b > 1024 or b & (b - 1) for b in a.blocks):
        p.error('Sizes/K must be positive; CUDA blocks must be powers of two from 32 to 1024')
    a.executable = a.executable or Path('build/bin/a1_dot' if a.task == 'a1' else 'build/bin/a2_kmeans')
    configs = list(configurations(a))
    if not a.plan_only and not a.executable.is_file():
        p.error(f'Missing executable {a.executable}; build first, or use --plan-only')
    # Exclusive creation prevents accidentally replacing an earlier experiment.
    a.out.parent.mkdir(parents=True, exist_ok=True)
    logdir = a.out.with_suffix('.logs')
    logdir.mkdir(exist_ok=False)
    metadata = {'created_utc': datetime.now(timezone.utc).isoformat(), 'platform': platform.platform(),
                'processor': platform.processor(), 'logical_cpus': os.cpu_count(),
                'python': platform.python_version(), 'settings': {k: str(v) if isinstance(v, Path) else v for k,v in vars(a).items()},
                'git': probe(['git', 'rev-parse', 'HEAD']), 'git_status': probe(['git', 'status', '--short']),
                'gpu': probe(['nvidia-smi']), 'nvcc': probe(['nvcc', '--version']),
                'cpu': probe(['lscpu']), 'memory': probe(['free', '-h']),
                'compiler': probe(['g++', '--version']), 'packages': probe(['python', '-m', 'pip', 'freeze']),
                'commands': [cmd for _, _, cmd in configs], 'status': 'planned'}
    if a.executable.is_file():
        metadata['executable_sha256'] = hashlib.sha256(a.executable.read_bytes()).hexdigest()
    if a.task == 'a2':
        metadata['datasets_sha256'] = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(a.data_dir.glob('*.bin'))}
    def save():
        (logdir / 'environment.json').write_text(json.dumps(metadata, indent=2), encoding='utf-8')
    save()
    if a.plan_only:
        print(f'Planned {len(configs)} configurations; no measurements produced. See {logdir}')
        return
    try:
        with a.out.open('x', newline='', encoding='utf-8') as f:
            writer = csv.DictWriter(f, fieldnames=FIELDS)
            writer.writeheader()
            for idx, (dataset, expected, cmd) in enumerate(configs):
                for run in range(-a.warmups, a.runs):
                    start = time.perf_counter()
                    result = subprocess.run(cmd, capture_output=True, text=True, timeout=a.timeout)
                    wall = (time.perf_counter() - start) * 1000
                    stem = logdir / f'{idx:04d}_{run}'
                    stem.with_suffix('.stdout').write_text(result.stdout, encoding='utf-8')
                    stem.with_suffix('.stderr').write_text(result.stderr, encoding='utf-8')
                    if result.returncode:
                        raise RuntimeError(f'Exit {result.returncode}: {cmd}; see {stem}.stderr')
                    row = parse_output(result.stdout, a.task, expected)
                    if run >= 0:
                        row.update(task=a.task, dataset=dataset, seed=a.seed, run=run + 1, wall_ms=wall)
                        writer.writerow({k: row.get(k, '') for k in FIELDS})
                        f.flush()
                print(f'{idx+1}/{len(configs)}: {expected}', flush=True)
        metadata['status'] = 'complete'
    except Exception as exc:
        metadata.update(status='failed', error=str(exc))
        raise
    finally:
        save()


if __name__ == '__main__':
    main()
