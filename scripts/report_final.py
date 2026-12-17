"""Verify the 17 December T4 archive and rebuild the figures in docs/report.tex."""
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from plot_results import KEYS, add_efficiency, summarize
from report_tv3 import BACKENDS, COLORS, GROUP, ROOT
from session_figures import speedups
import matplotlib.pyplot as plt

SESSION = ROOT / '2026-12-17'
COMMIT = '22fbca6bf09d41316407ab456911054d126ec365'
METRICS = ['speedup_compute_ms', 'speedup_total_ms', 'speedup_wall_ms', 'efficiency']
FACTORS = {'N': 'Số điểm', 'D': 'Số chiều', 'K': 'Số cụm', 'block_size': 'Luồng / block'}
INK = '#17324D'


def load_session(folder):
    info = json.loads((folder / 'session.json').read_text(encoding='utf8'))
    index = json.loads((folder / 'index.json').read_text(encoding='utf8'))
    if (info['commit'] != COMMIT or index['commit'] != COMMIT or index['sample_only']
            or info['mode'] != 'day_du' or info['gpu'].split(',')[0] != 'Tesla T4'
            or info['resources'] != 40 or info['runs'] != 5 or info['warmups'] != 1
            or info['max_iters'] != 300 or info['tol'] != 1e-4 or info['seed'] != 42):
        raise ValueError('Unexpected experiment or device')
    for directory, key in [(folder, 'files_sha256'), (folder / 'analysis', 'analysis_sha256')]:
        for name, digest in index[key].items():
            if hashlib.sha256((directory / name).read_bytes()).hexdigest() != digest:
                raise ValueError(f'Checksum mismatch: {name}')

    result = {}
    for task, count in [('a1', 16), ('a2', 378)]:
        raw = pd.read_csv(folder / (task + '.csv'))
        if (len(raw) != count * 5 or not raw.seed.eq(42).all()
                or not raw.task.eq(task).all() or not raw.run.isin(range(1, 6)).all()):
            raise ValueError('Invalid measurements: ' + task)
        summary = add_efficiency(summarize(raw), info['resources'], info['resource_definition'])
        if len(summary) != count or not summary.runs.eq(5).all():
            raise ValueError('Invalid configuration count')
        # Match the notebook summaries by configuration, even if CSV row order changes.
        saved = pd.read_csv(folder / (task + '_figures') / 'summary.csv')
        for frame in (summary, saved):
            for col in KEYS + ['resource_definition']:
                frame[col] = frame[col].fillna('')
        pd.testing.assert_frame_equal(summary.sort_values(KEYS).reset_index(drop=True),
                                      saved.sort_values(KEYS).reset_index(drop=True),
                                      check_dtype=False, check_exact=False, rtol=1e-10, atol=1e-10)
        gpu = speedups(summary, GROUP if task == 'a2' else ['dataset', 'seed', 'N'])
        if not np.isfinite(gpu[METRICS]).all().all():
            raise ValueError('Missing time or speedup')
        result[task] = gpu
        if task == 'a2':
            same = raw.groupby(GROUP)[['iters', 'sse']].nunique()
            if len(same) != 54 or (same != 1).any().any() or raw.iters.max() >= info['max_iters']:
                raise ValueError('Review convergence and SSE before publishing')
            result['groups'] = raw.groupby(GROUP, as_index=False)[['iters', 'sse']].median()
    return result


def paired_totals(gpu):
    pairs = gpu.pivot(index=GROUP + ['block_size'], columns='algo', values='total_ms_median')
    if set(pairs.columns) != set(BACKENDS) or pairs.isna().any().any() or (pairs <= 0).any().any():
        raise ValueError('Every group and block must have two positive GPU times')
    pairs = pairs.reset_index()
    pairs['shared_wins'] = pairs.cuda_shmem < pairs.cuda_atomic
    pairs['tie'] = pairs.cuda_shmem == pairs.cuda_atomic
    pairs['atomic_over_shared'] = pairs.cuda_atomic / pairs.cuda_shmem
    return pairs


def factors(gpu, pairs):
    rows = []
    for key in FACTORS:
        med = gpu.groupby([key, 'algo'])[METRICS].median()
        for level, group in pairs.groupby(key):
            row = dict(factor=key, value=level, pairs=len(group),
                       shared_wins=group.shared_wins.sum(), ties=group.tie.sum(),
                       median_atomic_over_shared=group.atomic_over_shared.median())
            for algo, label in BACKENDS.items():
                for metric in METRICS:
                    row[label.lower() + '_' + metric] = med.loc[(level, algo), metric]
            rows.append(row)
    return pd.DataFrame(rows)


def save(fig, dest, name):
    fig.savefig(dest / (name + '.png'), dpi=220, bbox_inches='tight', pad_inches=.09)
    plt.close(fig)


def curves(data, key, variants, dest, name):
    fig, axes = plt.subplots(1, 3, figsize=(10.3, 3.04), layout='constrained')
    labels = ['10 nghìn', '100 nghìn', '1 triệu', '10 triệu'][:data.N.nunique()]
    for ax, metric, title in zip(axes, METRICS, ['Tính toán', 'Tổng 5 pha', 'Cả tiến trình']):
        table = data.groupby(['N', key])[metric].median().unstack()
        ax.axhline(1, color='#7B8893', lw=1, ls=':')
        for i, (variant, label) in enumerate(variants.items()):
            ax.plot(range(len(table)), table[variant], ['o-', 's--', '^-.'][i],
                    color=(COLORS + ['#B65C21'])[i], label=label, lw=2, ms=5)
        ax.set_xticks(range(len(labels)), labels, fontsize=8.5)
        ax.set_title(title + ' (×)', loc='left', fontweight='bold')
        ax.set_ylim(bottom=0)
        ax.margins(x=.15, y=.22)
        if ax is axes[0]:
            ax.legend(loc='upper left', frameon=False, fontsize=9)
    save(fig, dest, name)


def plot_factors(table, pairs, dest):
    fig, axes = plt.subplots(1, 3, figsize=(10.8, 3.3), layout='constrained', sharey=True)
    for ax, key in zip(axes, ('D', 'K', 'block_size')):
        frame = table[table.factor == key]
        for j, label in enumerate(BACKENDS.values()):
            bars = ax.bar(np.arange(3) + (j-.5)*.39, frame[label.lower() + '_speedup_total_ms'],
                          width=.37, color=COLORS[j], label=label)
            ax.bar_label(bars, labels=[f'{v:.1f}'.replace('.', ',') for v in bars.datavalues],
                         padding=3, fontsize=9)
        ax.set_xticks(range(3), frame.value)
        ax.set_title(FACTORS[key], loc='left', fontweight='bold')
        ax.set_ylim(0, 21)
        ax.set_yticks(range(0, 21, 5))
    axes[0].set_ylabel('Tăng tốc tổng 5 pha (×)')
    axes[0].legend(ncol=2, frameon=False, fontsize=9, loc='upper left')
    save(fig, dest, 'factors')

    fig, axes = plt.subplots(1, 2, figsize=(10, 3.35), layout='constrained',
                             gridspec_kw={'width_ratios': [1, 1.55]})
    grid = pairs.groupby(['D', 'K']).shared_wins.sum().unstack()
    ax = axes[0]
    ax.imshow(grid, cmap='GnBu', vmin=0, vmax=18, aspect='auto')
    ax.set_xticks(range(3), [f'K = {i}' for i in grid.columns])
    ax.set_yticks(range(3), [f'D = {i}' for i in grid.index])
    ax.grid(False)
    for (i, j), n in np.ndenumerate(grid.values):
        ax.text(j, i, f'{n}/18', ha='center', va='center', weight='bold',
                color='white' if n >= 12 else INK, fontsize=13)
    ax.set_title('Số cặp Shared nhanh hơn', loc='left', pad=10, weight='bold')
    ax = axes[1]
    ax.axhline(1, color='#6C7D8C', lw=1, ls='--')
    for i, (k, frame) in enumerate(pairs.groupby('K')):
        y = frame.atomic_over_shared.sort_values().to_numpy()
        ax.scatter(i + np.linspace(-.29, .29, len(y)), y, s=13,
                   color=np.where(y > 1, COLORS[1], COLORS[0]), alpha=.85)
    ax.set_xticks(range(3), ['K = 4', 'K = 8', 'K = 16'])
    ax.set_ylabel('Thời gian Atomic / Shared')
    ax.set_title('Từng cặp theo tổng 5 pha', loc='left', pad=10, weight='bold')
    save(fig, dest, 'pairs')


def main():
    session = load_session(SESSION)
    pairs = paired_totals(session['a2'])
    if len(pairs) != 162:
        raise ValueError('Expected 162 matched pairs')
    table = factors(session['a2'], pairs)
    dest = SESSION / 'report'
    dest.mkdir(exist_ok=True)
    for name, frame in [('pairs', pairs), ('factors', table), ('convergence', session['groups'])]:
        frame.to_csv(dest / (name + '.csv'), index=False, lineterminator='\n')
    plt.rcParams.update({'axes.spines.top': False, 'axes.spines.right': False,
                         'axes.edgecolor': '#B2C2CE', 'text.color': INK, 'axes.grid': True,
                         'axes.axisbelow': True, 'axes.grid.axis': 'y', 'grid.color': '#E0E9EF',
                         'xtick.color': INK, 'ytick.color': INK, 'axes.labelcolor': INK})
    curves(session['a1'], 'block_size', {b: f'B = {b}' for b in (128, 256, 512)}, dest, 'a1')
    curves(session['a2'], 'algo', BACKENDS, dest, 'a2')
    plot_factors(table, pairs, dest)
    print(table[['factor', 'value', 'pairs', 'shared_wins', 'median_atomic_over_shared']])
    print(session['a2'].groupby('algo')[METRICS].median().to_string())


if __name__ == '__main__':
    main()
