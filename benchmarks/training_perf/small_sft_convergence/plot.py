"""Standalone scientific figures and CSVs from the closed15-minute study."""
import csv
from pathlib import Path


def cumulative(rows, key):
    total = 0
    result = []
    for row in rows:
        total += row[key]
        result.append(total)
    return result


def export(report, directory):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    directory = Path(directory); directory.mkdir(exist_ok=True)
    fig, axes = plt.subplots(3,3,figsize=(16,12),constrained_layout=True)
    axes = axes.flatten()
    energy_fig, energy_axes = plt.subplots(1,2,figsize=(11,4),constrained_layout=True)
    for key,label,color in (('baseline','Unsloth','#2c659f'),('candidate','Optimized attention/cache port','#ce6b29')):
        arm = report[key]
        steps, inputs, windows = arm['steps'], arm['training_inputs'], arm['windows']
        progress = {}
        targets = tokens = examples = 0
        for step in steps:
            batch = [r for r in inputs if r['step']+1 == step['step']]
            targets += sum(r['target_tokens'] for r in batch)
            tokens += sum(r['input_tokens'] for r in batch)
            examples += sum(r['examples'] for r in batch)
            progress[step['step']] = dict(**step, cumulative_input_tokens=tokens,
                cumulative_supervised_tokens=targets, cumulative_examples=examples)
        monitor = [r for r in arm['evaluations'] if r['kind']=='monitor']
        logs = [r for r in arm['logs'] if 'loss' in r]
        axes[0].plot([r['training_seconds']/60 for r in logs],[r['loss'] for r in logs],
                     color=color,alpha=.6,lw=.8,label=label)
        axes[1].plot([r['training_seconds']/60 for r in monitor],[r['response_nll'] for r in monitor],
                     'o-',color=color,label=label)
        axes[2].plot([progress.get(r['step'],{}).get('cumulative_supervised_tokens',0)/1e6 for r in monitor],
                     [r['response_nll'] for r in monitor],'o-',color=color,label=label)
        axes[3].plot([r['training_seconds']/60 for r in progress.values()],
                     [r['cumulative_supervised_tokens']/1e6 for r in progress.values()],color=color,label=label)
        x = [r['training_seconds']/60 for r in windows]
        for ax,low,high in ((axes[4], [r['active_mfu']['lower_pct'] for r in windows],[r['active_mfu']['upper_pct'] for r in windows]),
                            (axes[5], [r['bandwidth']['dram_lower_gb_s'] for r in windows],[r['bandwidth']['dram_upper_gb_s'] for r in windows]),
                            (axes[6], [r['bandwidth']['pcie_lower_gb_s'] for r in windows],[r['bandwidth']['pcie_upper_gb_s'] for r in windows])):
            ax.fill_between(x,low,high,color=color,alpha=.22)
            ax.plot(x,low,color=color,lw=1,label=label)
            ax.plot(x,high,color=color,lw=.7)
        axes[7].plot(x,[r['sampled_active_power_watts'] for r in windows],color=color,label=label)
        axes[8].plot([r['training_seconds']/60 for r in progress.values()],
                     [r['cumulative_input_tokens']/1e6 for r in progress.values()],color=color,label=label)
        uuid = arm['gpu_uuids'][0].lower().removeprefix('gpu-')
        for ax,active_only in zip(energy_axes,(True,False)):
            limits = []
            for bound in ('lower_joules','upper_joules'):
                values = [r['board_energy'][uuid][bound] if active_only else
                          sum(v[bound] for v in r['board_energy'].values()) for r in windows]
                limits.append(cumulative([dict(j=v) for v in values],'j'))
            ax.fill_between(x,*limits,color=color,alpha=.22)
            ax.plot(x,limits[0],color=color,label=label)
        for name, rows in (('updates',list(progress.values())),('monitor',monitor),('logs',logs)):
            flat = [{k:v for k,v in r.items() if not isinstance(v,(dict,list))} for r in rows]
            with (directory/(key+'-'+name+'.csv')).open('w',newline='') as stream:
                writer = csv.DictWriter(stream,fieldnames=list(dict.fromkeys(k for r in flat for k in r)))
                writer.writeheader(); writer.writerows(flat)
        flat_windows = []
        for row in windows:
            flat_windows.append(dict(training_seconds=row['training_seconds'],seconds=row['seconds'],
                mfu_active_lower_pct=row['active_mfu']['lower_pct'],mfu_active_upper_pct=row['active_mfu']['upper_pct'],
                mfu_reserved_lower_pct=row['reserved_mfu']['lower_pct'],mfu_reserved_upper_pct=row['reserved_mfu']['upper_pct'],
                **row['bandwidth'],sampled_active_power_watts=row['sampled_active_power_watts']))
        with (directory/(key+'-windows.csv')).open('w',newline='') as stream:
            writer=csv.DictWriter(stream,fieldnames=flat_windows[0].keys());writer.writeheader();writer.writerows(flat_windows)
    titles = ('Training CE objective','Held-out response CE (32 monitor conversations)',
              'Held-out CE versus supervised tokens','Supervised data processed',
              'Useful MFU: active GPU,209.5TF/s reference','Actual DRAM read+write bandwidth',
              'Actual PCIe read+write byte counters','Sampled active-board power','Input data processed')
    ylabels=('Trainer CE objective (nats)','Response CE (nats/token)','Response CE (nats/token)',
             'Supervised tokens (millions)','Useful MFU (%)','DRAM bandwidth (GB/s)',
             'PCIe counter rate (GB/s)','Board power (W)','Input tokens (millions)')
    for i,ax in enumerate(axes):
        ax.set_title(titles[i],fontsize=10);ax.set_ylabel(ylabels[i]);ax.grid(alpha=.2)
        ax.set_xlabel('Supervised tokens (millions)' if i==2 else 'Training time (minutes)')
        ax.legend(fontsize=7)
    for i,ax in enumerate(energy_axes):
        ax.set_title('Active board' if i==0 else 'All six reserved boards')
        ax.set_xlabel('Training time (minutes)');ax.set_ylabel('Cumulative training energy bounds (J)')
        ax.grid(alpha=.2);ax.legend(fontsize=8)
    fig.suptitle('Gemma4 E2B —15-minute default FineTome SFT comparison\n'
                 'Same BF16 weights, rank8/alpha8, batch4, masks, initial adapter and Adam8bit',fontsize=13)
    fig.text(.5,-.02,'Evaluation/export excluded from training time; first compilation included. '
             'MFU and bandwidth lines enclose boundary uncertainty. Device-wide byte counters include background display activity.\n'
             'This single-GPU notebook cohort is separate from six-GPU32K SFT. One seed; pilot quality only.',ha='center',fontsize=8)
    for extension in ('png','svg','pdf'):
        fig.savefig(directory/('comparison.'+extension),dpi=170,bbox_inches='tight')
        energy_fig.savefig(directory/('energy.'+extension),dpi=170,bbox_inches='tight')
    plt.close(fig);plt.close(energy_fig)
