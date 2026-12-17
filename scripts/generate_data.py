"""Synthetic customer features, standardized for Euclidean K-means; no real PII."""
import argparse
import hashlib
import json
from pathlib import Path
import struct

import numpy as np


def generate(n, d, clusters, seed):
    if min(n, d, clusters) <= 0 or clusters > n:
        raise ValueError('Require N >= clusters > 0 and D > 0')
    rng = np.random.default_rng(seed)
    centers = rng.uniform(-2, 2, (clusters, d))
    labels = rng.integers(clusters, size=n)
    # Positive, skewed synthetic recency/frequency/monetary-like features.
    raw = np.exp(centers[labels] + rng.normal(0, 0.35, (n, d)))
    mean, scale = raw.mean(axis=0), raw.std(axis=0)
    scale[scale == 0] = 1
    return ((raw - mean) / scale).astype('<f4'), mean, scale


def write_bin(path, data):
    data = np.asarray(data, dtype='<f4', order='C')
    if data.ndim != 2 or min(data.shape) < 1 or max(data.shape) > 2147483647:
        raise ValueError('Expected nonempty N x D matrix with int32 dimensions')
    if not np.isfinite(data).all():
        raise ValueError('Nonfinite data')
    with Path(path).open('wb') as f:
        f.write(struct.pack('<ii', *data.shape))
        f.write(data.tobytes(order='C'))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output-dir', type=Path, required=True)
    p.add_argument('--sizes', type=int, nargs='+', default=[10000, 100000, 1000000])
    p.add_argument('--dims', type=int, nargs='+', default=[3, 8, 16])
    p.add_argument('--clusters', type=int, default=8)
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--csv', action='store_true', help='Also write readable CSV for small examples')
    a = p.parse_args()
    a.output_dir.mkdir(parents=True, exist_ok=True)
    manifest = {'seed': a.seed, 'distribution': 'synthetic lognormal mixture, z-score', 'datasets': []}
    for n in sorted(set(a.sizes)):
        for d in sorted(set(a.dims)):
            data, mean, scale = generate(n, d, a.clusters, a.seed)
            path = a.output_dir / f'customers_n{n}_d{d}.bin'
            write_bin(path, data)
            if a.csv:
                header = ','.join(f'x{i+1}' for i in range(d))
                np.savetxt(path.with_suffix('.csv'), data, fmt='%.9g', delimiter=',',
                           header=header, comments='', encoding='utf-8')
            manifest['datasets'].append(dict(file=path.name, N=n, D=d, clusters=a.clusters,
                sha256=hashlib.sha256(path.read_bytes()).hexdigest(), mean=mean.tolist(), scale=scale.tolist()))
    (a.output_dir / 'manifest.json').write_text(json.dumps(manifest, indent=2), encoding='utf-8')
    print(f'Generated {len(manifest["datasets"])} datasets in {a.output_dir}')


if __name__ == '__main__':
    main()
