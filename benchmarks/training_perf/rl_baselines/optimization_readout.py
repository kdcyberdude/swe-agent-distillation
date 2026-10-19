"""Read closed GPT/E2B optimization runs without replacing retained controls."""
import argparse
import csv
import json
from pathlib import Path

from common import sha,write
from readout import analyze,plot,plot_devices

ROOT=Path('/alex/gemma_swe_artifacts/rl_baselines_20261013')
JOBS=Path(__file__).resolve().parents[2]/'results/training_perf/gpu_queue/jobs'


def read(label,display):
    job=JOBS/label
    report=analyze(job)
    ranks=[json.loads((job/f'worker/consumer/run/rank{i}/result.json').read_text()) for i in range(6)]
    if report['model']=='gpt-oss-20b':
        for r in ranks:
            if not all(r[k]['passed'] for k in ('gpt_expert_training_gate','gpt_output_projection_gate')):
                raise ValueError('GPT numerical gates are missing')
            if 'pristine PyTorch nonreentrant' not in r['gpt_inner_checkpoint']:
                raise ValueError('GPT inner checkpoint policy is missing')
    else:
        if not all(r['e2b_local_attention_gate']['passed'] and
                   r['e2b_local_attention_gate']['near32k_forward_screen']['passed'] for r in ranks):
            raise ValueError('E2B numerical/long-shape gates are missing')
    report['model']=display
    report['rank_results_sha256']=[sha(job/f'worker/consumer/run/rank{i}/result.json') for i in range(6)]
    write(ROOT/(label+'-curve.json'),report)
    plot_devices(report,ROOT/(label+'-per-gpu.png'))
    return report


def run(gpt_label,e2b_labels):
    reports=[json.loads((ROOT/f'{name}-curve.json').read_text()) for name in ('llama3-2-3b','our-e2b')]
    reports[0]['model']='Llama3.2 3B baseline';reports[1]['model']='Our E2B baseline'
    reports.append(read(gpt_label,'GPT-OSS20B qualified'))
    for label in e2b_labels:
        reports.append(read(label,'Our E2B local window'+(' + batch2' if 'batch2' in label else '')))
    summaries=[]
    for r in reports:
        summaries.append(dict(model=r['model'],job=r['job'],window_seconds=r['window_seconds'],
            mfu_estimate_percent=r['approximate_mfu_percent'],
            mean_dram_gb_s=sum(w['dram_gb_s'] for w in r['windows'])/15,
            mean_board_watts=r['board_energy_joules']/900,
            mean_pcie_read_write_gb_s=sum(g['pcie_read_gb_s']+g['pcie_write_gb_s']
                for w in r['windows'] for g in w['per_gpu'])/15,
            completed_optimizer_updates=r['completed_global_optimizer_updates'],
            nonzero_new_gradient_updates=r['useful_global_updates'],
            zero_advantage_learner_parts=r['zero_advantage_learner_parts']))
    write(ROOT/'optimization-comparison-v1.json',dict(complete=True,models=summaries,
        scope='GRPO performance/numerical qualification; same900s/all6/context32768/r32/dataset/objective. Held-out quality not qualified.',
        MFU='architecture/phase estimate; no padding/frozen weight-grad/recompute credit'))
    with (ROOT/'optimization-comparison-v1.csv').open('w') as f:
        writer=csv.DictWriter(f,fieldnames=list(summaries[0]));writer.writeheader();writer.writerows(summaries)
    plot(reports,ROOT/'optimization-comparison-v1.png')
    print(json.dumps(summaries,indent=2))


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--gpt',required=True)
    parser.add_argument('--e2b',required=True,nargs='+')
    args=parser.parse_args();run(args.gpt,args.e2b)
