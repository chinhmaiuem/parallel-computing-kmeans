"""Build a report from ONE measured session. Archived 100/300 comparisons stay separate."""
import argparse
import json
from pathlib import Path

from plot_results import add_efficiency, summarize
from report_tv3 import BACKENDS, COLORS, GROUP, decorate, initialization
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
import numpy as np
import pandas as pd


def speedups(summary, keys):
    cpu = summary.loc[summary.algo == 'cpu', keys + ['wall_ms_median']]
    gpu = summary[summary.algo != 'cpu'].merge(cpu, on=keys, validate='many_to_one',
                                              suffixes=('', '_cpu'), how='left')
    if (gpu[['wall_ms_median_cpu', 'wall_ms_median']].fillna(0) <= 0).any().any():
        raise ValueError('Missing or zero wall time')
    gpu['speedup_wall_ms'] = gpu.wall_ms_median_cpu / gpu.wall_ms_median
    return gpu


def lines(ax, data, key, group, metric, title):
    decorate(ax)
    table = data.pivot_table(index=key, columns=group, values=metric, aggfunc='median')
    labels = [f'{n:,}'.replace(',', '.') for n in table.index]
    for i, name in enumerate(table):
        label = BACKENDS[name] if group == 'algo' else f'B = {name}'
        ax.plot(range(len(labels)), table[name], marker=['o', 's', '^'][i],
                linestyle=['-', '--', ':'][i], color=[*COLORS, '#B45D20'][i],
                linewidth=2, label=label)
    if table.max().max() >= .5:
        ax.axhline(1, color='#808C9A', lw=.9, ls='--', zorder=0)
    ax.set_xticks(range(len(labels)), labels, fontsize=9)
    ax.set_title(title, loc='left', fontsize=12, weight='bold', pad=24)
    ax.set_ylabel('Tăng tốc (×)')
    ax.set_ylim(bottom=0)
    ax.margins(x=.12, y=.17)
    ax.legend(frameon=False, fontsize=8, loc='lower left', ncol=len(table.columns),
              bbox_to_anchor=(0, 1), borderaxespad=0)


def render(folder):
    info = json.loads((folder / 'session.json').read_text(encoding='utf8'))
    if info['mode'] != 'day_du':
        raise ValueError('Session figures require a full measured run')
    dest = folder / 'analysis'
    dest.mkdir(exist_ok=True)
    tables = {}
    for task in ('a1', 'a2'):
        raw = pd.read_csv(folder / f'{task}.csv')
        if (len(raw) != info['expected_rows'][task] or not raw.task.eq(task).all()
                or not raw.seed.eq(info['seed']).all()):
            raise ValueError(f'Unexpected session data for {task}')
        summary = summarize(raw)
        if not summary.runs.eq(info['runs']).all():
            raise ValueError('Incomplete measurements')
        if info.get('resources') is not None:
            summary = add_efficiency(summary, info['resources'], info['resource_definition'])
        tables[task] = summary

    a1 = speedups(tables['a1'], ['dataset', 'seed', 'N'])
    a2 = speedups(tables['a2'], GROUP)
    cpu = tables['a2'].query("algo == 'cpu'")
    wall = a2.assign(win=a2.speedup_wall_ms > 1).groupby(['N', 'algo'], as_index=False).agg(
        pairs=('win', 'size'), gpu_wins=('win', 'sum'), speedup_wall_median=('speedup_wall_ms', 'median'))
    wall.to_csv(dest/'wall_by_size.csv', index=False)
    metrics = ['speedup_compute_ms', 'speedup_total_ms', 'speedup_wall_ms']
    for task, data in [('a1', a1), ('a2', a2)]:
        data.to_csv(dest/f'{task}_gpu.csv', index=False)
    initialization(tables['a2'], dest)
    quality = pd.read_csv(folder / 'a2_quality.csv')
    review = quality[quality.review_group].drop_duplicates(GROUP)
    gpu_name = info['gpu'].split(',')[0]
    meta = f"{gpu_name}   /   {info['created_utc']}   /   {info['commit'][:12]}   /   seed {info['seed']}"
    with PdfPages(dest/'report.pdf') as pdf:
        for task, data, group in [('a1', a1, 'block_size'), ('a2', a2, 'algo')]:
            fig = plt.figure(figsize=(11.7, 8.3))
            fig.text(.07, .93, meta, color='#006F64', fontsize=11)
            title = 'A1 · Tích vô hướng' if task == 'a1' else 'A2 · K-means'
            fig.text(.07, .85, title, size=21, weight='bold', color='#17324D')
            fig.text(.07, .8, f"{len(tables[task])} cấu hình   /   {info['runs']} lần đo mỗi cấu hình"
                     "   /   Tăng tốc = trung vị CPU chia trung vị GPU")
            axes = fig.subplots(2, 2)
            fig.subplots_adjust(top=.685, left=.09, right=.96, bottom=.15, hspace=.65, wspace=.27)
            for ax, metric, text in zip(axes.flat, metrics,
                    ['Tính toán theo N', 'Tổng 5 pha theo N', 'Toàn bộ tiến trình theo N']):
                lines(ax, data, 'N', group, metric, text)
            if task == 'a2':
                lines(axes[1, 1], data, 'K', group, metrics[0], 'Tính toán theo K')
                note = (f"{len(cpu)} nhóm · tối đa {int(quality.iters_max.max())}/{info['max_iters']} vòng"
                        f" · {len(review)} nhóm cần rà soát · tol = {info['tol']}")
            else:
                ax = axes[1, 1]
                ax.axis('off')
                ax.text(.02, .75, 'Sai số tuyệt đối lớn nhất', size=13, weight='bold')
                ax.text(.02, .47, f"{data.abs_error_max.max():.3e}", color=COLORS[1], size=22)
                ax.text(.02, .13, 'Wall bao gồm khởi động và chạy CPU kiểm chứng.\nB là số luồng trong một block CUDA.')
                note = 'Mỗi điểm ứng với kích thước N và block B. Các giá trị trên 1 biểu thị GPU nhanh hơn.'
            fig.text(.07, .045, note, size=10, color='#415870')
            fig.savefig(dest/f'{task}_scaling.png', dpi=150)
            pdf.savefig(fig)
            plt.close(fig)

        fig = plt.figure(figsize=(11.7, 8.3))
        fig.text(.07, .93, meta, color='#006F64', fontsize=11)
        fig.text(.07, .85, 'A2 · So sánh khởi tạo và hiệu năng', size=21, weight='bold', color='#17324D')
        fig.text(.07, .79, 'Số cặp CPU theo chỉ tiêu, ghép cùng dữ liệu, N, D và K. Mỗi cặp dùng cùng seed.')
        ax = fig.add_axes([.06, .43, .88, .32])
        ax.imshow(plt.imread(dest/'initialization.png'))
        ax.axis('off')
        cols = metrics + (['efficiency'] if 'efficiency' in a2 else [])
        med = a2.groupby('algo')[cols].median()
        ax = fig.add_axes([.07, .18, .86, .18])
        ax.axis('off')
        ax.table(cellText=[[BACKENDS[k]] + [f'{x:.4f}' for x in vals] for k, vals in med.iterrows()],
                 colLabels=['GPU', 'Compute (×)', 'Total (×)', 'Wall (×)'] +
                 ([f"S / {info['resources']}"] if 'efficiency' in cols else []),
                 cellLoc='center', colColours=['#DCE5ED']*(len(cols)+1), bbox=[0, 0, 1, 1])
        fig.text(.07, .11, 'Các đường A2 và bảng dùng trung vị của các tỷ số CPU/GPU theo nhóm hiển thị.')
        if 'efficiency' in cols:
            fig.text(.07, .065, 'S/40 dùng tốc độ tính toán chuẩn hóa theo 40 SM trên T4. Giá trị có thể vượt 1.')
        pdf.savefig(fig)
        plt.close(fig)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('session', type=Path)
    render(parser.parse_args().session)
