"""Estimated useful LoRA matrix work; never credit padding or recomputation.

Frozen projections count forward and input-gradient GEMMs, not weight gradients.
Attention counts forward and two backward matrix passes. The output head earns
work only on supervised positions; LoRA counts forward and both gradients.
This architecture estimate excludes scalar ops, embedding lookups, dequantization,
optimizer operations and checkpoint recomputation. It is not a tensor counter.
"""
import argparse
import csv
import json
from pathlib import Path

try:
    from .inference_adk_flops import coefficients,key_pairs
except ImportError:
    from inference_adk_flops import coefficients,key_pairs

PEAK=209.5e12  # Fixed RTX5090 dense BF16 reference, without sparsity credit.


def training_work(config,tokens,targets,trainable_parameters):
    if not 0<targets<=tokens or trainable_parameters<0:
        raise ValueError('Require actual sequence/target counts and adapter parameters')
    ledger=coefficients(config)
    values=dict(frozen_projections=2*tokens*ledger['projections_per_query'],
        attention=3*sum(a['flops_per_pair']*key_pairs(0,tokens,a['window']) for a in ledger['attention']),
        supervised_head=2*targets*ledger['head_per_sample'],
        lora=6*tokens*trainable_parameters)
    return values|dict(total=sum(values.values()))


def interval_work(events,begin,end,peak=PEAK):
    if end<=begin:
        raise ValueError('Require a positive wall interval')
    rows=[r for r in events if r.get('event')=='optimizer_step' and
          r['host_begin']>=begin and r['host_end']<=end]
    work=sum(r['useful_matrix_flops'] for r in rows)
    dense=sum(r.get('dense_reference_matrix_flops',r['useful_matrix_flops']) for r in rows)
    return dict(begin=begin,end=end,seconds=end-begin,complete_updates=len(rows),
        useful_matrix_flops=work,mfu_percent=100*work/(end-begin)/peak,
        dense_reference_matrix_flops=dense,dense_reference_equivalent_mfu_percent=100*dense/(end-begin)/peak,
        processed_tokens_per_second=sum(r['input_tokens'] for r in rows)/(end-begin),
        supervised_tokens_per_second=sum(r['target_tokens'] for r in rows)/(end-begin))


def telemetry(rows,begin,end):
    samples=sorted(rows,key=lambda r:float(r['monotonic_seconds']))
    if not samples or float(samples[0]['monotonic_seconds'])>begin or float(samples[-1]['monotonic_seconds'])<end:
        return dict(coverage=False)
    result=dict(coverage=True)
    fields=['board_power_watts','gpu_busy_pct','memory_busy_pct','pcie_rx_nvml_kb_s','pcie_tx_nvml_kb_s']
    for key in fields:
        area=covered=0.
        for left,right in zip(samples,samples[1:]):
            a,b=float(left['monotonic_seconds']),float(right['monotonic_seconds'])
            low,high=max(a,begin),min(b,end)
            if high<=low or not left.get(key) or not right.get(key):continue
            x,y=float(left[key]),float(right[key])
            v=x+(y-x)*(low-a)/(b-a)
            w=x+(y-x)*(high-a)/(b-a)
            area+=(v+w)*.5*(high-low)
            covered+=high-low
        result[key+'_mean']=area/covered if covered>=end-begin-.01 else None
    result['board_energy_j']=result['board_power_watts_mean']*(end-begin) if result['board_power_watts_mean'] is not None else None
    result['dram_bandwidth_gb_s']=None
    result['memory_scope']='NVML memory_busy_pct is controller activity, not measured DRAM byte bandwidth; PCIe rates are NVML samples.'
    return result


def readout(output,telemetry_path,seconds=600):
    events=[json.loads(line) for line in (output/'events.jsonl').read_text().splitlines()]
    updates=[r for r in events if r['event']=='optimizer_step']
    if len(updates)<=5:
        raise ValueError('Need updates after the first five warm-up updates')
    begin=updates[5]['host_begin']
    end=begin+seconds
    if updates[-1]['host_end']<end:
        return dict(status='waiting',available_seconds=updates[-1]['host_end']-begin,required_seconds=seconds)
    samples=list(csv.DictReader(telemetry_path.open()))
    full=interval_work(events,begin,end)
    minutes=[interval_work(events,begin+i*60,begin+(i+1)*60) for i in range(int(seconds//60))]
    observed=telemetry(samples,begin,end)
    return dict(status='complete',interval=full,minutes=minutes,telemetry=observed,
        sustained_seconds=seconds,warmup_updates_excluded=5,
        scope=__doc__,peak_dense_bf16_tflops=PEAK/1e12,
        reference_scope='Dense-reference equivalent MFU is a speed comparison against the original workload; omitted zero-gradient or prefix-query work does not count as executed useful MFU.',
        boundary_accounting='Only whole updates contained in each interval receive work credit; boundary-straddling work is excluded, giving conservative interval estimates.',
        target_45_percent_met=seconds>=600 and len(minutes)>=10 and observed['coverage']
            and observed['board_energy_j'] is not None and full['mfu_percent']>=45
            and all(r['mfu_percent']>=45 for r in minutes))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--telemetry',type=Path,required=True)
    parser.add_argument('--seconds',type=float,default=600)
    args=parser.parse_args()
    print(json.dumps(readout(args.output,args.telemetry,args.seconds),indent=2))


if __name__=='__main__':main()
