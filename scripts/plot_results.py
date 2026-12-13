"""Summarize measured CSV; compare only matching CPU/GPU configurations."""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

KEYS = ['task', 'dataset', 'seed', 'N', 'D', 'K', 'init', 'algo', 'block_size']
METRICS = ['io_ms', 'init_ms', 'h2d_ms', 'compute_ms', 'd2h_ms', 'total_ms', 'wall_ms', 'sse', 'iters', 'abs_error']


def summarize(df):
    df = df.copy()
    for key in KEYS:
        df[key] = df[key].fillna('')
    if df.duplicated(KEYS + ['run']).any():
        raise ValueError('Duplicate run IDs within a configuration')
    for metric in METRICS:
        numeric = pd.to_numeric(df[metric], errors='raise')
        if np.isinf(numeric).any() or (numeric.dropna() < 0).any():
            raise ValueError(f'Invalid metric {metric}')
        df[metric] = numeric
    if df[['compute_ms', 'total_ms']].isna().any().any():
        raise ValueError('Missing compute_ms or total_ms')
    rows = []
    for key, group in df.groupby(KEYS, dropna=False):
        if len(group) < 5:
            raise ValueError(f'Fewer than five runs: {key}')
        row = dict(zip(KEYS, key))
        row['runs'] = len(group)
        for metric in METRICS:
            values = group[metric].dropna()
            if len(values):
                row.update({f'{metric}_{name}': value for name, value in {
                    'median': values.median(), 'min': values.min(), 'max': values.max(),
                    'q1': values.quantile(.25), 'q3': values.quantile(.75),
                    'iqr': values.quantile(.75)-values.quantile(.25)}.items()})
        rows.append(row)
    out = pd.DataFrame(rows)
    match = [k for k in KEYS if k not in ('algo', 'block_size')]
    baseline = out[out.algo == 'cpu']
    if baseline.duplicated(match).any():
        raise ValueError('Ambiguous CPU baseline; use one CPU configuration per dataset/K/init/seed')
    for metric in ['compute_ms', 'total_ms']:
        ref = baseline[match + [metric + '_median']].rename(columns={metric + '_median': 'baseline'})
        joined = out.merge(ref, on=match, how='left', validate='many_to_one', sort=False)
        if joined.baseline.isna().any():
            raise ValueError('Missing matching CPU baseline')
        # A rounded zero is not a usable denominator; never emit infinite speedups.
        denominator = joined[metric + '_median'].where(joined[metric + '_median'] > 0)
        out['speedup_' + metric] = joined.baseline.where(joined.baseline > 0) / denominator
    return out


def add_efficiency(summary, resources, definition):
    """Normalize GPU compute speedup. CPU is the reference, not a GPU measurement."""
    if not np.isfinite(resources) or resources <= 0 or not (definition or '').strip():
        raise ValueError('Require positive finite resources and a definition')
    result = summary.copy()
    gpu = result.algo != 'cpu'
    result['resources_p'] = np.where(gpu, resources, np.nan)
    result['efficiency'] = result.speedup_compute_ms / result.resources_p
    result['resource_definition'] = np.where(gpu, definition, '')
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--input', type=Path, required=True)
    p.add_argument('--out-dir', type=Path, required=True)
    p.add_argument('--resources', type=float, help='Explicit p for E=S/p; NOT CUDA block_size')
    p.add_argument('--resource-definition', help='Explain resource p and its limitations')
    a = p.parse_args()
    if a.resources is not None and (not np.isfinite(a.resources) or a.resources <= 0 or not a.resource_definition):
        p.error('--resources requires positive finite p and --resource-definition')
    df = summarize(pd.read_csv(a.input))
    if a.resources is not None:
        df = add_efficiency(df, a.resources, a.resource_definition)
    a.out_dir.mkdir(parents=True, exist_ok=True)
    df.to_csv(a.out_dir / 'summary.csv', index=False)
    groups = ['task', 'dataset', 'seed', 'N', 'D', 'K', 'init']
    for idx, (key, group) in enumerate(df.groupby(groups, dropna=False)):
        labels = [f'{r.algo}\nB={r.block_size}' for r in group.itertuples()]
        metrics = ['compute_ms', 'total_ms', 'speedup_compute_ms', 'speedup_total_ms']
        metrics += [m for m in ['sse', 'iters'] if m + '_median' in group and group[m + '_median'].notna().any()]
        if 'efficiency' in group:
            metrics.append('efficiency')
        fig, axes = plt.subplots(1, len(metrics), figsize=(5*len(metrics), 4.5), squeeze=False)
        for ax, metric in zip(axes[0], metrics):
            col = metric if metric.startswith('speedup') or metric == 'efficiency' else metric + '_median'
            ax.bar(labels, group[col])
            if col.endswith('_median'):
                ax.errorbar(range(len(group)), group[col], yerr=np.array([
                    group[col]-group[metric+'_q1'], group[metric+'_q3']-group[col]]), fmt='none', color='black', capsize=3)
            title = f'GPU compute speedup / {a.resources:g}' if metric == 'efficiency' else metric
            ax.set_title(title + (' (median, IQR)' if col.endswith('_median') else ''))
            ax.tick_params(axis='x', labelrotation=35)
        fig.suptitle(str(dict(zip(groups, key))), fontsize=9)
        fig.tight_layout()
        fig.savefig(a.out_dir / f'comparison_{idx:03d}.png', dpi=160)
        plt.close(fig)
        fig, ax = plt.subplots(figsize=(8, 5))
        bottom = np.zeros(len(group))
        for phase in ['io_ms', 'init_ms', 'h2d_ms', 'compute_ms', 'd2h_ms']:
            values = group[phase + '_median'].to_numpy()
            ax.bar(labels, values, bottom=bottom, label=phase)
            bottom += values
        ax.set_ylabel('ms (sum of phase medians; may differ from median total)')
        ax.legend()
        fig.tight_layout()
        fig.savefig(a.out_dir / f'phases_{idx:03d}.png', dpi=160)
        plt.close(fig)


if __name__ == '__main__':
    main()
