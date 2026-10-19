"""Export matched 15-minute SFT curves, averages and per-device CSV data."""
import argparse
import csv
import json
from pathlib import Path

try:
    from .common import write
except ImportError:
    from common import write


def plot(reports, output):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    colors = {'unsloth':'#3165a9','optimized':'#ce6838'}
    labels = {'unsloth':'Unsloth packed QAT','optimized':'Optimized QAT'}
    fig, axes = plt.subplots(4,2,figsize=(14,14), constrained_layout=True)
    fields = [('mfu_pct','Useful MFU estimate (%)'),('dram_gb_s','DRAM read + write (GB/s)'),
              ('mean_power_watts','Six-board mean power (W)'),
              ('useful_input_tokens_per_second_estimate','Useful input tokens/s (estimate)')]
    for r in reports:
        arm=r['arm']; windows=r['windows']; x=[(w['offset_start_seconds']+30)/60 for w in windows]
        for ax,(key,title) in zip(axes.flat,fields):
            ax.plot(x,[w[key] for w in windows],marker='o',ms=3,color=colors[arm],label=labels[arm])
            ax.set_title(title); ax.set_xlabel('Post-warmup minutes'); ax.set_xlim(0,15); ax.grid(alpha=.2)
        axes[0,0].fill_between(x,[w['mfu_lower_pct'] for w in windows],[w['mfu_upper_pct'] for w in windows],
                             color=colors[arm],alpha=.12)
        completed=[s for s in r['steps'] if s['end']<=r['measurement_end']]
        axes[2,0].plot([(s['end']-r['measurement_start'])/60 for s in completed],
            [s['loss'] for s in completed],marker='o',color=colors[arm],label=labels[arm])
        axes[2,1].plot([s['update'] for s in completed],[s['loss'] for s in completed],
            marker='o',color=colors[arm],label=labels[arm])
        axes[3,0].plot(x,[w['pcie_gb_s'] for w in windows],marker='o',ms=3,color=colors[arm],label=labels[arm])
        axes[3,1].step([0]+[(s['end']-r['measurement_start'])/60 for s in completed]+[15],
            [0]+list(range(1,len(completed)+1))+[len(completed)],where='post',
            color=colors[arm],label=labels[arm])
    for ax,title,xlabel in [(axes[2,0],'Training loss at completed updates','Post-warmup minutes'),
        (axes[2,1],'Training loss versus completed updates','Optimizer update'),
        (axes[3,0],'PCIe read + write (GB/s)','Post-warmup minutes'),
        (axes[3,1],'Completed optimizer updates','Post-warmup minutes')]:
        ax.set_title(title); ax.set_xlabel(xlabel); ax.grid(alpha=.2)
    for ax in axes.flat:
        ax.legend(fontsize=8)
    fig.suptitle('Gemma 4 31B QAT SFT — same real 32K documents, r32/alpha64 q/v LoRA, GPUs 0–5\n'
                 '900 continuous seconds per arm; MFU is an algorithmic estimate with bounds, DRAM/PCIe are hardware counters',fontsize=12)
    fig.savefig(output/'comparison-curves.png',dpi=160); plt.close(fig)
    for r in reports:
        fig,axes=plt.subplots(2,2,figsize=(13,9),constrained_layout=True)
        fields=[('mfu_pct','Useful MFU estimate (%)'),('dram_gb_s','DRAM read + write (GB/s)'),
                ('mean_power_watts','Mean board power (W)'),('pcie_gb_s','PCIe read + write (GB/s)')]
        for gpu in range(6):
            devices=[w['per_gpu'][gpu] for w in r['windows']]
            x=[(w['offset_start_seconds']+30)/60 for w in r['windows']]
            for ax,(key,title) in zip(axes.flat,fields):
                values=[d['pcie_read_gb_s']+d['pcie_write_gb_s'] if key=='pcie_gb_s' else d[key] for d in devices]
                ax.plot(x,values,label=f'GPU{gpu} ({"5090" if gpu in (0,1,5) else "4090"})')
                ax.set_title(title); ax.set_xlabel('Post-warmup minutes'); ax.set_xlim(0,15); ax.grid(alpha=.2)
        for ax in axes.flat:
            ax.legend(fontsize=8)
        fig.suptitle(labels[r['arm']]+' — per-device 15-minute SFT baseline',fontsize=13)
        fig.savefig(output/(r['arm']+'-per-gpu.png'),dpi=160); plt.close(fig)


def export(reports, output):
    output.mkdir(exist_ok=False)
    if len({r['initial_adapter_sha256'] for r in reports})!=1:
        raise ValueError('Comparison has different initial adapters')
    if len({r['dataset_sha256'] for r in reports})!=1 or len({json.dumps(r['checkpoint_identity'],sort_keys=True) for r in reports})!=1:
        raise ValueError('Comparison must retain the same checkpoint and SFT fixture')
    shared_fields=['mfu_pct','mfu_lower_pct','mfu_upper_pct','dram_gb_s','pcie_gb_s',
                   'mean_power_watts','gpu_energy_joules','useful_input_tokens_per_second_estimate']
    averages=[dict(arm=r['arm'],fully_contained_optimizer_updates=r['fully_contained_optimizer_updates'],
                   complete_update_900_qualified=r['fully_contained_optimizer_updates']>0,
                   **{k:r['averages'][k] for k in shared_fields}) for r in reports]
    write(output/'averages.json',dict(schema='gemma4_31b_qat_sft_hardware_baseline_v1',
        dataset_sha256=reports[0]['dataset_sha256'],initial_adapter_sha256=reports[0]['initial_adapter_sha256'],
        checkpoint_identity=reports[0]['checkpoint_identity'],
        shared_recipe='Gemma4 31B packed QAT W4A16; same six natural near32K '
        'Open-SWE documents, response-only token-mean CE, global batch6, original initialized BF16 '
        'q/v r32 alpha64, AdamW1e-5/default .01 weight decay, clip1; reset warmup then900 continuous seconds',
        runtime_difference='Unsloth equal ten-layer-per-card model sharding versus optimized six-rank FSDP/grouped code. '
        'Unsloth requires aligned masks, standard GQA expansion and FP32 efficient attention in eight-head groups '
        'after the stock32K allocation and BF16-gradient failures. Library versions and forward/backward kernels '
        'differ; this is a hardware baseline comparison.',
        training_quality_qualified=False,
        optimized_quality_limit='Existing five-update gradient-norm trajectory screen failed; bounded operation and held-out evidence remain separate.',
        averages=averages, reports=[r['job'] for r in reports]))
    with (output/'averages.csv').open('w') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(averages[0]));writer.writeheader();writer.writerows(averages)
    rows=[]
    for r in reports:
        for minute,w in enumerate(r['windows'],1):
            rows.extend(dict(arm=r['arm'],minute=minute,**d) for d in w['per_gpu'])
    fields=list(dict.fromkeys(k for row in rows for k in row))
    with (output/'per-minute-per-gpu.csv').open('w') as stream:
        writer=csv.DictWriter(stream,fieldnames=fields);writer.writeheader();writer.writerows(rows)
    rows=[dict(arm=r['arm'],**d) for r in reports for d in r['averages']['per_gpu']]
    fields=list(dict.fromkeys(k for row in rows for k in row))
    with (output/'per-gpu-averages.csv').open('w') as stream:
        writer=csv.DictWriter(stream,fieldnames=fields);writer.writeheader();writer.writerows(rows)
    for r in reports:
        write(output/(r['arm']+'-measurement.json'),r)
    plot(reports,output)


if __name__ == '__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('reports',nargs='+',type=Path)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    export([json.loads(p.read_text()) for p in args.reports],args.output)
