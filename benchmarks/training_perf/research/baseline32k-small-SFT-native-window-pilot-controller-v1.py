"""Original six-rank controller; compare paid native Adam1/gradients after stop."""
import hashlib
import math
from pathlib import Path
import time

worker=__import__('baseline32k-small-SFT-native-window-pilot-worker-v1')
old=__import__('grpo-fullcycle-root-default-20261011-baseline32k-small-sft-controller-profile-v6')
metrics_source=__import__('baseline32k-large-SFT-fusedKV-pilot-controller-v1')
POLICY=dict(relative_L2_max=dict(parameter=.01,exp_avg=.02,exp_avg_sq=.04,raw_gradient=.02),
    normalized_maximum_absolute_max=dict(parameter=.04,exp_avg=.04,exp_avg_sq=.08,raw_gradient=.04),
    loss_absolute_max=1e-6,loss_relative_max=1e-4,gradient_norm_relative_max=.02,
    whole_zero_reference_requires_whole_zero=True,finite_required=True,Adam_step=1,
    compare_CPU_seconds_max=45,quality_qualified=False,
    policy_basis='Predeclared provisional native first-step comparison: raw gradients/moments2% L2 and4% peak; squared moments twice that allowance; parameter1% L2/4% peak. Finite/whole-zero structure exact. Near-zero Adam sign changes remain explicit diagnostics. BF16 represented native reference, not a full-model FP32 oracle or convergence tolerance.')
scope=dict(vars(metrics_source),POLICY=POLICY)
from types import FunctionType
accept=FunctionType(metrics_source.accept.__code__,scope,'accept')
scope['accept']=accept
metrics=FunctionType(metrics_source.metrics.__code__,scope,'metrics')
summarize=metrics_source.summarize
stat=metrics_source.stat

def compare(output,results,plan):
    baseline=plan['baseline'];reference_path=Path(baseline['directory'])
    for name in ('state','gradient'):
        worker.require(stat(baseline[name+'_path'])==baseline[name+'_stat'],'Stable earned native '+name+' before read')
    metadata=worker.read(reference_path/'rank2.training-state.json')
    control=worker.read(reference_path/'result.json')
    candidate=worker.read(output/'result.json')
    ledgers=[worker.read(output/f'rank{rank}.window-binding.json') for rank in range(6)]
    worker.require(all(row['passed'] for row in ledgers),'All native layer/capture ledgers')
    worker.require(candidate['inputs_sha256']==control['inputs_sha256']==plan['inputs_sha256']
        and candidate['model_config_sha256']==control['model_config_sha256']
        and candidate['assignment']==control['assignment']=='original'
        and candidate['example_order']==control['example_order']==list(range(6)),
        'Same original actual32K inputs/model/assignment')
    worker.require(all(row['initial_adapter_sha256']==baseline['initial_adapter_sha256'][rank]
        and row['arithmetic']['useful_model_training_flops_estimate']==control['per_rank'][rank]['arithmetic']['useful_model_training_flops_estimate']
        for rank,row in enumerate(candidate['per_rank'])),'Same represented initial adapters/useful objective geometry')
    import torch
    from safetensors import safe_open
    torch.set_num_threads(1);began=time.monotonic();reports=[]
    with safe_open(baseline['state_path'],framework='pt',device='cpu') as state, safe_open(baseline['gradient_path'],framework='pt',device='cpu') as gradient:
        worker.require(set(state.keys())==set(metadata['tensors']) and len(state.keys())==400
            and set(gradient.keys())=={f'parameter_{i}' for i in range(100)},'All100 original adapters, raw gradients and Adam1 tensors')
        digest=hashlib.sha256()
        for i in range(100):digest.update(gradient.get_tensor(f'parameter_{i}').contiguous().view(torch.uint8).numpy().tobytes())
        worker.require(digest.hexdigest()==control['per_rank'][2]['rows'][1]['gradient_sha256'],
            'Actual paid reduced preclip raw-gradient payload digest')
        for rank in range(6):
            actual_metadata=worker.read(output/f'rank{rank}.training-state.json')
            worker.require(actual_metadata==dict(metadata,rank=rank),'Same original replicated CPU state geometry')
            groups={name:[] for name in ('parameter','exp_avg','exp_avg_sq','raw_gradient')};steps=True
            with safe_open(output/f'rank{rank}.training-state.safetensors',framework='pt',device='cpu') as actual, safe_open(output/f'rank{rank}.gradients.safetensors',framework='pt',device='cpu') as actual_gradient:
                worker.require(set(actual.keys())==set(state.keys()) and set(actual_gradient.keys())==set(gradient.keys()),'Same actual state/gradient keys')
                for key in state.keys():
                    worker.require(time.monotonic()-began<POLICY['compare_CPU_seconds_max'],'Bounded poststop CPU comparison')
                    a,b=actual.get_tensor(key),state.get_tensor(key)
                    worker.require(a.shape==b.shape and a.dtype==b.dtype and a.device.type==b.device.type=='cpu','Identical represented CPU tensor geometry')
                    if key.endswith('_step'):
                        steps &= bool(torch.isfinite(a).all() and torch.isfinite(b).all()) and float(a)==float(b)==1
                        continue
                    label='parameter' if key.startswith('parameter_') else metadata['tensors'][key]['optimizer_key']
                    row=metrics(torch,a,b,label);row.update(key=key,parameter_name=metadata['tensors'][key]['parameter_name']);groups[label].append(row)
                for key in gradient.keys():
                    worker.require(time.monotonic()-began<POLICY['compare_CPU_seconds_max'],'Bounded poststop raw-gradient comparison')
                    a,b=actual_gradient.get_tensor(key),gradient.get_tensor(key)
                    worker.require(a.shape==b.shape and a.dtype==b.dtype and a.device.type==b.device.type=='cpu','Identical represented raw-gradient geometry')
                    row=metrics(torch,a,b,'raw_gradient');row.update(key=key,parameter_name=metadata['tensors'][key]['parameter_name']);groups['raw_gradient'].append(row)
            row,original=results[rank]['rows'][1],control['per_rank'][rank]['rows'][1]
            loss=abs(row['global_loss_contribution']-original['global_loss_contribution'])
            norm=abs(row['adapter_grad_norm']/original['adapter_grad_norm']-1)
            value=dict(rank=rank,Adam_steps_match=steps,components={name:summarize(rows) for name,rows in groups.items()},
                loss_absolute_delta=loss,gradient_norm_relative_delta=norm,
                candidate_forward_seconds=row['forward_seconds'],candidate_backward_seconds=row['backward_seconds'],
                candidate_step_seconds=row['step_seconds'],profiled_native_step_seconds=original['step_seconds'],
                speedup_vs_profiled_control_unknown=True)
            value['passed']=bool(steps and all(item['passed'] for rows in groups.values() for item in rows)
                and math.isfinite(loss) and loss<=POLICY['loss_absolute_max']+POLICY['loss_relative_max']*abs(original['global_loss_contribution'])
                and math.isfinite(norm) and norm<=POLICY['gradient_norm_relative_max'])
            reports.append(value)
    for name in ('state','gradient'):worker.require(stat(baseline[name+'_path'])==baseline[name+'_stat'],'Stable native payload after CPU comparison')
    report=dict(passed=all(row['passed'] for row in reports),policy=POLICY,per_rank=reports,CPU_seconds=time.monotonic()-began,
        actual100_adapter_raw_gradient_reference=True,native_control_rerun=False,all6_native_update_completed=True,
        numerical_qualified=False,training_quality_qualified=False,sustained_MFU_qualified=False,
        absolute_attention_FP32_policy_held=True,
        scope='One original reset warmup and one Adam1 using unchanged objective/flags, local-window candidate only. Native paid raw gradients/Adam1 reused; native rank2 measured timing was profiled, so timing ratio is not a matched speed qualification. Warmup operand capture is separate diagnostic overhead.')
    worker.write(output/'window-pilot.json',report)
    return report

EDITS=[('    worker.require(passed, \'Native group operation did not complete on all six ranks\')\n',
    "    if passed:\n        pilot=compare(output,results,plan)\n        worker.require(pilot['passed'],'Declared original raw-gradient/Adam1 provisional bounds')\n    worker.require(passed, 'Native group operation did not complete on all six ranks')\n",1)]
main=worker.observer.private(old.main,None,EDITS,globals_override=dict(WORKER=worker.ENTRY,compare=compare))
if __name__=='__main__':main()
