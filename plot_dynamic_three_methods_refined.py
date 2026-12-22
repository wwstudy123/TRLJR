"""Plot the measured SF1 window replay. Requires matplotlib."""
import argparse
import json
from pathlib import Path
from statistics import median

from matplotlib.figure import Figure
from matplotlib.backends.backend_agg import FigureCanvasAgg

FAMILIES = ('orders_date', 'orders_price', 'q6')
WEIGHTS = (1, 1, 15)
STYLES = {'Joint-Greedy': ('#4C9BC2', 's'),
          'BALANCE-compatible': ('#E8B83E', '^'), 'JRTRL': ('#F06B61', 'o')}


def read_costs(directory):
    timings = {}
    for row in json.loads((directory / 'window_timing_all_methods.json').read_text())['rows']:
        samples = row['samples_ms']
        if len(samples) != 9:
            raise ValueError('Expected three samples per query family')
        timings[row['method'], row['window']] = [median(samples[k:k+3]) for k in (0, 3, 6)]
    balance = {}
    for row in json.loads((directory / 'balance_window_timing.json').read_text())['rows']:
        balance.setdefault(row['window'], {})[row['family']] = median(row['samples_ms'])
    for i, families in balance.items():
        timings['BALANCE-compatible', i] = [families[f] for f in FAMILIES]
    return {key: sum(w * ms for w, ms in zip(WEIGHTS, values))
            for key, values in timings.items()}


def main():
    runs = Path(__file__).resolve().parent / 'TRLJR-runs'
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-dir', type=Path, default=runs / 'ch3-dynamic-window-all-methods')
    parser.add_argument('--output', type=Path, default=runs / 'dynamic_three_methods_polished.png')
    args = parser.parse_args()
    costs = read_costs(args.data_dir)
    x = list(range(30))
    fig = Figure(figsize=(8.6, 3.65), layout='constrained')
    FigureCanvasAgg(fig)
    ax = fig.subplots()
    ax.axvspan(9.5, 19.5, color='#F2F4F5', zorder=0)
    for boundary in (9.5, 19.5):
        ax.axvline(boundary, color='#8B9297', linestyle=':', linewidth=0.9)
    for method, (color, marker) in STYLES.items():
        ax.plot(x, [100 * costs[method, i] / costs['Default', i] for i in x],
                color=color, marker=marker, markersize=3, markeredgewidth=0,
                linewidth=2.05 if method == 'JRTRL' else 1.55, label=method)
    ax.set(xlim=(-0.5, 29.5), ylim=(0, 30), xlabel='Workload phase',
           ylabel='Relative weighted cost (%)')
    ax.set_xticks([4.5, 14.5, 24.5], ['A₁', 'B', 'A₂'])
    ax.set_yticks(range(0, 31, 5))
    ax.tick_params(direction='in', length=3.5, pad=4, labelsize=10)
    ax.set_axisbelow(True)
    ax.grid(axis='y', color='#E1E4E6', linewidth=0.65)
    ax.legend(loc='lower center', bbox_to_anchor=(0.5, 1.015), ncol=3,
              frameon=False, fontsize=10, columnspacing=1.8)
    fig.suptitle('TPC-H SF1 · Dynamic workload replay', fontsize=13)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.output, dpi=300)
    if args.output.suffix.lower() != '.pdf':
        fig.savefig(args.output.with_suffix('.pdf'))


if __name__ == '__main__':
    main()
