"""Rebuild the T4 report from the two archived Colab sessions, without a GPU."""
import hashlib
import json
from pathlib import Path

from plot_results import add_efficiency, summarize
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1] / 'results' / 'tv3'
GROUP = ['dataset', 'seed', 'N', 'D', 'K', 'init']
BACKENDS = {'cuda_atomic': 'Atomic', 'cuda_shmem': 'Shared'}
COLORS = ['#23558B', '#008274']
DEFINITION = 'Tesla T4 SM count; CPU/GPU compute speedup per SM, not utilization'


def load_raw(limit, task):
    folder = ROOT / str(limit)
    info = json.loads((folder / 'session.json').read_text(encoding='utf8'))
    index = json.loads((folder / 'index.json').read_text(encoding='utf8'))
    path = folder / (task + '.csv')
    if hashlib.sha256(path.read_bytes()).hexdigest() != index['files_sha256'][path.name]:
        raise ValueError(f'Checksum mismatch for {path}')
    if (info['max_iters'] != limit or info['gpu'].split(',')[0] != 'Tesla T4'
            or info['mode'] != 'day_du' or info['seed'] != 42 or info['tol'] != 1e-4
            or info['commit'] != index['commit'] or info['runs'] != 5):
        raise ValueError(f'Unexpected experiment settings for {path}')
    df = pd.read_csv(path)
    if len(df) != info['expected_rows'][task] or not df.task.eq(task).all():
        raise ValueError(f'Unexpected measurements for {path}')
    return df


def compare_limits(before, after):
    keys = GROUP + ['algo', 'block_size', 'run']
    pair = before.merge(after, on=keys, how='outer', validate='one_to_one',
                        suffixes=('_100', '_300'), indicator=True)
    if not pair._merge.eq('both').all():
        raise ValueError('The runs are not paired across iteration caps')
    stable = pair[pair.iters_100 < 100]
    if not (stable.iters_100.eq(stable.iters_300) & stable.sse_100.eq(stable.sse_300)).all():
        raise ValueError('Unexpected change in a previously converged run')
    metrics = ['iters', 'sse', 'compute_ms', 'total_ms']
    cols = [f'{m}_{cap}' for m in metrics for cap in (100, 300)]
    out = pair.groupby(keys[:-1], as_index=False)[cols].median()
    out['sse_drop_pct'] = 100 * (1 - out.sse_300 / out.sse_100)
    return out


def decorate(ax):
    ax.spines[:].set_visible(False)
    ax.set_axisbelow(True)
    ax.grid(axis='y', color='#DCE5ED', linewidth=0.8)
    ax.tick_params(length=0, pad=6)


def scaling(gpu, folder):
    fig, axes = plt.subplots(1, 3, figsize=(11.2, 3.6), layout='constrained')
    for ax, col, title in zip(axes, ['speedup_compute_ms', 'speedup_total_ms', 'efficiency'],
                              ['Tính toán (×)', 'Tổng 5 pha (×)', 'Tính toán / 40 SM']):
        decorate(ax)
        for i, (algo, label) in enumerate(BACKENDS.items()):
            values = gpu[gpu.algo == algo].groupby('N')[col].median()
            bars = ax.bar(np.arange(3)+(i-.5)*.4, values, width=.365, color=COLORS[i], label=label)
            ax.bar_label(bars, fmt='%.2f' if col == 'efficiency' else '%.1f', fontsize=9, padding=3)
        ax.set_ylim(0, ax.get_ylim()[1]*1.22)
        ax.set_xticks(range(3), ['10 nghìn', '100 nghìn', '1 triệu'])
        ax.set_title(title, loc='left', weight='bold', pad=8)
        ax.legend(frameon=False, ncol=2, fontsize=9, loc='upper left')
    fig.savefig(folder/'scaling.png', dpi=190)
    plt.close(fig)


def convergence(paired, folder):
    cpu = paired[paired.algo == 'cpu'].sort_values('iters_300')
    fig, ax = plt.subplots(figsize=(9.5, 3.3), layout='constrained')
    decorate(ax)
    x = np.arange(1, len(cpu)+1)
    ax.bar(x, cpu.iters_300, width=.84, color=np.where(cpu.iters_300 > 100, COLORS[1], COLORS[0]))
    ax.axhline(100, color='#B04A25', ls='--')
    ax.text(1, 110, 'Giới hạn cũ · 100 vòng', color='#993917')
    for i, row in enumerate(cpu.itertuples(), 1):
        if row.iters_300 > 100:
            ax.text(i-.8, row.iters_300, f'{row.init} · {row.iters_300:.0f}', ha='right', va='center')
    ax.set(xlim=(0,len(cpu)+1), ylim=(0,300), ylabel='Số vòng', xlabel='54 nhóm, xếp theo số vòng tăng dần')
    fig.savefig(folder/'convergence.png', dpi=190)
    plt.close(fig)


def runtime_curves(a1, a2, folder):
    """Compare identical inputs before aggregating speedup across configurations."""
    cpu = a2.loc[a2.algo == 'cpu', GROUP + ['wall_ms_median']]
    gpu = a2[a2.algo != 'cpu'].merge(cpu, on=GROUP, validate='many_to_one',
                                     suffixes=('', '_cpu'))
    gpu['speedup_wall_ms'] = gpu.wall_ms_median_cpu / gpu.wall_ms_median
    gpu['faster'] = gpu.speedup_wall_ms > 1
    wall = gpu.groupby(['N', 'algo'], as_index=False).agg(
        pairs=('faster', 'size'), gpu_wins=('faster', 'sum'),
        speedup_wall_median=('speedup_wall_ms', 'median'))
    wall.to_csv(folder/'wall_by_size.csv', index=False, lineterminator='\n')
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6), layout='constrained')
    for ax, title in zip(axes, ['A1 · 128 luồng/block', 'A2 · Toàn bộ tiến trình']):
        decorate(ax)
        ax.set_title(title, loc='left', weight='bold', pad=10)
        ax.set_yscale('log')
        ax.set_ylim(.06, 22)
        ax.set_yticks([.1, .5, 1, 2, 5, 10, 20], ['0,1', '0,5', '1', '2', '5', '10', '20'])
        ax.set_xticks(range(3), ['10 nghìn', '100 nghìn', '1 triệu'])
        ax.set_xlim(-.12, 2.12)
        ax.axhline(1, color='#B04A25', ls='--', lw=1)
        ax.set_ylabel('Tăng tốc (×)')
    fixed = a1[(a1.algo == 'cuda') & (a1.block_size == 128)].sort_values('N')
    for i, (algo, label) in enumerate(BACKENDS.items()):
        metric = ['speedup_compute_ms', 'speedup_total_ms'][i]
        style = dict(color=COLORS[i], marker=['o', 's'][i], ls=['-', '--'][i], lw=2)
        axes[0].plot(range(3), fixed[metric], label=['Tính toán', 'Tổng 5 pha'][i], **style)
        values = wall[wall.algo == algo].sort_values('N').speedup_wall_median
        axes[1].plot(range(3), values, label=label, **style)
    for ax in axes:
        ax.legend(frameon=False, fontsize=9, loc='upper left')
    fig.savefig(folder/'runtime.png', dpi=190)
    plt.close(fig)


def initialization(a2, folder):
    cpu = a2[a2.algo == 'cpu']
    keys = [k for k in GROUP if k != 'init']
    metrics = ['sse_median', 'iters_median', 'init_ms_median', 'total_ms_median']
    rows = cpu.pivot(index=keys, columns='init', values=metrics)
    if rows.isna().any().any() or len(rows) != 27:
        raise ValueError('Expected 27 complete Random / K-means++ pairs')
    rows.columns = [f'{m}_{init}' for m, init in rows.columns]
    rows.to_csv(folder/'initialization.csv', lineterminator='\n')
    diff = np.array([rows[m+'_random'] - rows[m+'_kmeans++'] for m in metrics])
    fig, ax = plt.subplots(figsize=(9.5, 2.75), layout='constrained')
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0, pad=6)
    ax.set_yticks(range(4), ['SSE', 'Số vòng', 'Thời gian khởi tạo', 'Tổng 5 pha'])
    ax.invert_yaxis()
    ax.set_xticks([])
    left = np.zeros(len(metrics))
    for name, mask, color in zip(['K-means++ thấp hơn', 'Bằng nhau', 'Random thấp hơn'],
                                 [diff > 0, diff == 0, diff < 0], [COLORS[0], '#657282', COLORS[1]]):
        n = mask.sum(axis=1)
        bars = ax.barh(range(4), n, left=left, height=.68, label=name, color=color)
        ax.bar_label(bars, labels=[str(v) if v else '' for v in n], label_type='center',
                     color='white', weight='bold')
        left += n
    ax.set_xlim(0, len(rows))
    ax.legend(ncol=3, loc='lower center', bbox_to_anchor=(.5, 1), frameon=False)
    fig.savefig(folder/'initialization.png', dpi=190)
    plt.close(fig)


def main():
    folder = ROOT / 'analysis'
    folder.mkdir(exist_ok=True)
    a1, a2 = (load_raw(300, task) for task in ('a1', 'a2'))
    commits = {json.loads((ROOT / cap / 'session.json').read_bytes())['commit']
               for cap in ['100', '300']}
    if len(commits) != 1:
        raise ValueError('Compare iteration caps only on the same source commit')
    paired = compare_limits(load_raw(100, 'a2'), a2)
    if a2.groupby(GROUP).iters.nunique().ne(1).any() or a2.iters.max() >= 300:
        raise ValueError('Review convergence before using CPU counts for all backends')
    paired.to_csv(folder/'limits.csv', index=False, lineterminator='\n')
    summaries = {}
    for task, raw in [('a1', a1), ('a2', a2)]:
        summary = add_efficiency(summarize(raw), 40, DEFINITION)
        summaries[task] = summary
        if not summary.runs.eq(5).all():
            raise ValueError('Expected five runs per configuration')
        summary.to_csv(folder/f'{task}_summary.csv', index=False, lineterminator='\n')
        if task == 'a2':
            gpu = summary[summary.algo != 'cpu']
            print(gpu.groupby('algo')[['speedup_compute_ms', 'speedup_total_ms', 'efficiency']].median())
            print('GPU S/40 > 1:', int((gpu.efficiency > 1).sum()))
            scaling(gpu, folder)
    convergence(paired, folder)
    runtime_curves(summaries['a1'], summaries['a2'], folder)
    initialization(summaries['a2'], folder)


if __name__ == '__main__':
    main()
