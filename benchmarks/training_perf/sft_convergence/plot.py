"""Scientific SFT comparison from actual closed loss/data/hardware records."""
import argparse
import json
from pathlib import Path


def plot(report, output):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    figure, axes = plt.subplots(3, 3, figsize=(15, 11), constrained_layout=True)
    axes = axes.ravel()
    for prefix, label, color in [('baseline', 'Unsloth SFT', '#3369a8'), ('candidate', 'Optimized SFT', '#d46d31')]:
        metrics = report[prefix+'_metrics']
        training = metrics['training_loss']
        smooth = [sum(row['cross_entropy'] for row in training[max(0, i-19):i+1])/min(i+1, 20)
                  for i in range(len(training))]
        axes[0].plot([row['training_seconds']/60 for row in training], smooth, color=color, label=label)
        monitor = report[prefix+'_curve']
        axes[1].plot([row['training_seconds']/60 for row in monitor],
            [row['response_nll'] for row in monitor], 'o-', color=color, label=label)
        axes[2].plot([row['step'] for row in monitor], [row['response_nll'] for row in monitor], 'o-', color=color, label=label)
        data = metrics['data']
        axes[3].plot([row['training_seconds']/60 for row in data], [row['examples'] for row in data], color=color, label=label)
        axes[4].plot([row['training_seconds']/60 for row in data], [row['target_tokens']/1e6 for row in data], color=color, label=label+' supervised')
        axes[4].plot([row['training_seconds']/60 for row in data], [row['input_tokens']/1e6 for row in data], '--', color=color, label=label+' input')
        windows = [row for row in metrics['windows'] if row['seconds'] >= 30]
        x = [row['training_seconds']/60 for row in windows]
        for axis, lower, upper in [(axes[5], 'mfu_estimate_lower_pct', 'mfu_estimate_upper_pct'),
                                   (axes[8], 'board_power_watts_lower', 'board_power_watts_upper')]:
            lo = [row[lower] for row in windows]; hi = [row[upper] for row in windows]
            axis.fill_between(x, lo, hi, color=color, alpha=.15)
            axis.plot(x, [(a+b)/2 for a,b in zip(lo,hi)], color=color, label=label)
        for axis, indices in [(axes[6], (0,)), (axes[7], (1, 2))]:
            valid = [row for row in windows if row['all_six_counter_windows_covered']]
            lo = [sum(row['dram_pcie_read_write_GB_s_lower'][k] for k in indices) for row in valid]
            hi = [sum(row['dram_pcie_read_write_GB_s_upper'][k] for k in indices) for row in valid]
            time = [row['training_seconds']/60 for row in valid]
            axis.fill_between(time, lo, hi, color=color, alpha=.15)
            axis.plot(time, [(a+b)/2 for a,b in zip(lo,hi)], color=color, label=label)
    titles = ['Training cross-entropy (20-update mean)', 'Held-out cross-entropy vs time', 'Held-out cross-entropy vs updates',
              'Training examples processed', 'Training tokens processed', 'Estimated useful MFU — all six cards',
              'Measured DRAM read + write', 'Measured PCIe read + write', 'Six-board mean power']
    labels = ['Nats / response token', 'Nats / response token', 'Nats / response token', 'Examples', 'Million tokens',
              '% of1124.1 dense BF16 TFLOP/s', 'GB/s, summed device counters', 'GB/s, summed device counters', 'Watts']
    for index, (axis, title, ylabel) in enumerate(zip(axes, titles, labels)):
        axis.set_title(title, fontsize=11); axis.set_ylabel(ylabel, fontsize=9)
        axis.set_xlabel('Optimizer updates' if index == 2 else 'Active training minutes', fontsize=9)
        axis.grid(alpha=.18); axis.legend(fontsize=8)
    quality = report['quality']
    minutes = report['study_training_seconds']/60
    figure.suptitle(f'Gemma4 31B — {minutes:g}-minute matched SFT screen\n'
        f'Update-rate ratio {report["complete_update_rate_ratio"]:.3f}×; '
        f'final256-conversation CE delta {quality["candidate_minus_control_nll"]:+.4f} '
        f'(one-sided95% upper {quality["one_sided95_upper"]:+.4f})', fontsize=15)
    figure.supxlabel('Same NF4 weights, r8/alpha8, batch4, FineTome first3000, seed3407 and shared10000-step schedule.\n'
        'Training excludes evaluation/export and counter setup; whole-worker board energy includes them. '
        'Shading shows boundary bounds; MFU is an algorithmic matrix-work estimate.\n'
        'Baseline uses stock balanced placement; candidate uses three5090s for text and saves graphs for sequences≤1024 tokens. '
        'One short paired seed; the32K QAT20% result is a separate cohort.', fontsize=8)
    figure.savefig(output, dpi=170, bbox_inches='tight')
    plt.close(figure)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('report', type=Path)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    plot(json.loads(args.report.read_text()), args.output)
