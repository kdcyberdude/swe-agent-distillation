"""CPU cost admission before the unchanged joined full-length oracle worker."""
import argparse
import json
import math
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE));sys.path.insert(0,str(HERE.parents[1]))
from benchmarks.training_perf import large_sft_variant_long_oracle_probe as oracle
from benchmarks.training_perf import large_sft_attention_probe as numeric

JOBS = numeric.JOBS
CONTROL_MEDIAN_SECONDS = 223.857
USEFUL_FLOPS = 29661715347275776
NOMINAL_FLOPS_PER_SECOND = 1124100000000000


def validate_long(result, closure, identities, gpu):
    label=f'sft15-joined-long-gpu{gpu}-v2'
    if closure.get('label')!=label or closure.get('exit_code')!=0 or closure.get('reason')!='completed' or closure.get('timed_out') or not closure.get('finished_utc'):
        raise ValueError('Both joined long-v2 jobs must close successfully')
    if result.get('mode')!='long' or result.get('error') or result.get('source_identities')!=identities:
        raise ValueError('Same-source joined long-v2 receipt required')
    cases=result.get('cases',[])
    if len(cases)!=2 or {c.get('kind') for c in cases}!={'local','global'}:
        raise ValueError('Both local/global performance cases required')
    for case in cases:
        if case.get('length')!=32212:raise ValueError('Full T32212 required')
        for arm in ('native','candidate'):
            for phase in ('forward','vjp'):
                value=case['medians'][arm][phase]
                if not math.isfinite(value) or value<=0:raise ValueError('Finite positive performance required')
                for suffix,count in (('warmup',1),('timed',2)):
                    rows=[p for p in case['phases'] if p['label']==arm+'_'+phase+'_'+suffix]
                    if len(rows)!=count or any(not math.isfinite(p['cuda_seconds']) or p['cuda_seconds']<=0 or p['peak_reserved_bytes']>12*2**30 for p in rows):
                        raise ValueError('Finite bounded complete warm/timed operations required')
    # The pinned worker checks every operation output for finiteness and raises.
    return {c['kind']:c for c in cases}


def projection(gpu2, gpu5):
    def work(case,arm):return 2*case['medians'][arm]['forward']+case['medians'][arm]['vjp']
    saving=sum(count*(work(gpu2[kind],'native')-work(gpu2[kind],'candidate')) for kind,count in [('local',50),('global',10)])
    seconds=CONTROL_MEDIAN_SECONDS-saving
    if not math.isfinite(seconds) or seconds<=0:raise ValueError('Invalid whole-step projection')
    mfu=100*USEFUL_FLOPS/(seconds*NOMINAL_FLOPS_PER_SECOND)
    speedups={kind:work(gpu5[kind],'native')/work(gpu5[kind],'candidate') for kind in ('local','global')}
    return dict(admitted=mfu>15 and all(value>1 for value in speedups.values()),control_median_step_seconds=CONTROL_MEDIAN_SECONDS,useful_FLOPs_per_update=USEFUL_FLOPS,
        nominal_FLOPs_per_second=NOMINAL_FLOPS_PER_SECOND,GPU2_attention_saving_seconds=saving,
        projected_step_seconds=seconds,projected_whole_step_MFU_pct=mfu,GPU5_replay_inclusive_speedups=speedups,
        scope='Provisional cost-admission projection; not measured MFU, sustained qualification or training admission')


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--run',action='store_true')
    parser.add_argument('--kind',choices=['local','global'],required=True);parser.add_argument('--short-receipt',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True);parser.add_argument('--timeout-seconds',type=int,default=180)
    args=parser.parse_args();admission=args.output.with_name('admission.json')
    if admission.exists() or args.output.exists():parser.error('Retain previous receipts')
    if not 1<=args.timeout_seconds<=180:parser.error('180-second maximum')
    report=dict(schema='joined_oracle_cost_admission_v1',admitted=False,GPU_calls=0,evidence_sha256={})
    try:
        identities=oracle.variant_identities('joined');cases={};shorts=[]
        for gpu in (2,5):
            folder=JOBS/f'sft15-joined-long-gpu{gpu}-v2'
            paths=[folder/'worker/result.json',folder/'receipt.json',JOBS/f'sft15-joined-short-gpu{gpu}-v1/worker/result.json']
            result,closure,short=(json.loads(path.read_text()) for path in paths)
            report['evidence_sha256'].update({str(path):numeric.sha(path) for path in paths})
            oracle.validate_short(short,identities);cases[gpu]=validate_long(result,closure,identities,gpu);shorts.append(paths[2].resolve())
        own=shorts[1 if args.kind=='global' else 0]
        if args.short_receipt.resolve()!=own:raise ValueError('Exact own-card joined short receipt required')
        report.update(projection(cases[2],cases[5]),source_identities=identities)
        for path in (HERE/'research/large_sft_mfu_20261013/bottleneck_and_memory_analysis.json',Path(__file__)):
            report['evidence_sha256'][str(path)]=numeric.sha(path)
        if not report['admitted']:raise ValueError('Cost-admission projection/speedup gate failed')
    except Exception as error:
        report['error']=dict(type=type(error).__name__,message=str(error));raise
    finally:
        admission.parent.mkdir(parents=True,exist_ok=True);admission.write_text(json.dumps(report,indent=2)+'\n')
    if args.run:
        previous=sys.argv
        try:
            sys.argv=[oracle.__file__,'--run','--variant','joined','--kind',args.kind,'--group','first',
                '--short-receipt',str(args.short_receipt),'--output',str(args.output),'--timeout-seconds',str(args.timeout_seconds)]
            oracle.main()
        finally:sys.argv=previous


if __name__=='__main__':main()
