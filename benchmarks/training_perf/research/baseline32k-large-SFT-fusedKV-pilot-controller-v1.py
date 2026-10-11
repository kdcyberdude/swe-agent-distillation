"""Original capacity controller, then bounded CPU comparison of genuine Adam state."""
import hashlib
import math
from pathlib import Path
import statistics
import time

worker = __import__('baseline32k-large-SFT-fusedKV-pilot-worker-v1')
old = __import__('baseline32k-large-SFT600-observer-controller-v1')
WORKER = worker.ENTRY
POLICY = dict(relative_L2_max={'parameter':.01,'exp_avg':.02,'exp_avg_sq':.04},
    normalized_maximum_absolute_max={'parameter':.04,'exp_avg':.04,'exp_avg_sq':.08},
    loss_absolute_max=1e-6,loss_relative_max=1e-4,gradient_norm_relative_max=.02,
    whole_zero_reference_requires_whole_zero=True,finite_required=True,Adam_step=1,
    policy_basis='Provisional first-step screen: 1-4% tensor norm and 4-8% peak-normalized bounds allow BF16 rounding while rejecting scale/sign/structural-zero failures. Squared moments get twice first-moment allowance. Forward is unchanged and starts from identical represented adapters; use tighter loss guard. No full-model FP32 oracle or quality tolerance is certified.',
    absolute_raw_gradient_oracle=False,exp_avg_scope='Actual first Adam exp_avg=BF16-rounded0.1*reduced/clipped gradient; exp_avg_sq retains its own BF16 rounding.',
    compare_CPU_seconds_max=45,native_control_rerun=False,quality_qualified=False)


def stat(path):
    value = Path(path).stat()
    return [value.st_dev,value.st_ino,value.st_size,value.st_mtime_ns,value.st_ctime_ns]


def accept(label, finite, norm_squared, error_squared, maximum_reference, maximum_error):
    finite = finite and all(math.isfinite(x) and x >= 0 for x in
        (norm_squared,error_squared,maximum_reference,maximum_error))
    if not finite:
        return dict(finite=False,whole_reference_zero=None,relative_L2=None,
            maximum_absolute_delta=None,peak_normalized_absolute_delta=None,passed=False)
    zero = norm_squared == 0
    relative = 0. if zero and error_squared == 0 else None if zero else math.sqrt(error_squared/norm_squared)
    maximum = 0. if maximum_reference == 0 and maximum_error == 0 else None if maximum_reference == 0 else maximum_error/maximum_reference
    passed = bool(finite and relative is not None and maximum is not None
        and relative <= POLICY['relative_L2_max'][label]
        and maximum <= POLICY['normalized_maximum_absolute_max'][label])
    return dict(finite=bool(finite),whole_reference_zero=zero,relative_L2=relative,
        maximum_absolute_delta=maximum_error,peak_normalized_absolute_delta=maximum,passed=passed)


def metrics(torch, actual, reference, label):
    # CPU only, one tensor at a time; comparisons are outside original timings.
    x,y = actual.reshape(-1).double(),reference.reshape(-1).double();delta=x-y
    return accept(label,bool(torch.isfinite(x).all() and torch.isfinite(y).all()),
        float(y.square().sum()),float(delta.square().sum()),float(y.abs().max()),float(delta.abs().max()))


def summarize(rows):
    norms = sorted(row['relative_L2'] for row in rows if row['relative_L2'] is not None)
    return dict(tensors=len(rows),passed=sum(row['passed'] for row in rows),
        whole_zero_reference_tensors=sum(row['whole_reference_zero'] is True for row in rows),
        relative_L2_median=statistics.median(norms) if norms else None,
        relative_L2_p95=norms[min(len(norms)-1,math.ceil(.95*len(norms))-1)] if norms else None,
        relative_L2_max=max(norms,default=None),
        peak_normalized_absolute_delta_max=max((row['peak_normalized_absolute_delta'] for row in rows
            if row['peak_normalized_absolute_delta'] is not None),default=None),
        worst8=sorted(rows,key=lambda row:(not row['passed'],row['relative_L2'] or 0),reverse=True)[:8])


def validate_pilot(output, results, plan):
    require,read = worker.require,worker.read
    baseline = plan['baseline'];directory = Path(baseline['directory'])
    require(plan['comparison_policy'] == POLICY and stat(baseline['state_path']) == baseline['state_stat'],
        'Declared policy and retained native state identity before read')
    require(worker.sha(directory/'rank0.training-state.json') == baseline['metadata_sha256'], 'Earned native state metadata')
    reference_metadata = read(directory/'rank0.training-state.json')
    control_rows = [read(directory/f'rank{rank}.json')['rows'] for rank in range(6)]
    native_rows = [read(output/f'rank{rank}.result.json') for rank in range(6)]
    ledgers = [read(output/f'rank{rank}.fusedKV-ledger.json') for rank in range(6)]
    require(all(row['original_adapter_sha256'] == baseline['initial_adapter_sha256']
        and row['arithmetic'] == read(directory/f'rank{rank}.result.json')['arithmetic']
        for rank,row in enumerate(native_rows)), 'Same represented initial adapters and original useful arithmetic')
    require(all(value['passed'] and value['kv_fusion_ledger'] == worker.expected(plan['operation']['actual_tokens'][rank])
        for rank,value in enumerate(ledgers)), 'All6 expected global fusion counts after two actual passes')
    import torch
    from safetensors import safe_open
    torch.set_num_threads(1)
    began = time.monotonic();reports=[]
    with safe_open(baseline['state_path'],framework='pt',device='cpu') as reference:
        require(set(reference.keys()) == set(reference_metadata['tensors']) and len(reference.keys()) == 880,
            'Native all220 adapters/first-step Adam tensors')
        digest=hashlib.sha256()
        for index in range(220):digest.update(reference.get_tensor(f'parameter_{index}').contiguous().view(torch.uint8).numpy().tobytes())
        require(digest.hexdigest() == baseline['postupdate_adapter_sha256'], 'Native represented adapter payload belongs to earned control')
        for rank in range(6):
            require(time.monotonic()-began < POLICY['compare_CPU_seconds_max'], 'Bounded CPU-only state comparison')
            metadata=read(output/f'rank{rank}.training-state.json')
            require(metadata == dict(reference_metadata,rank=rank), 'Exact original replicated state geometry/names/dtypes')
            groups={label:[] for label in ('parameter','exp_avg','exp_avg_sq')};steps=True
            with safe_open(output/f'rank{rank}.training-state.safetensors',framework='pt',device='cpu') as actual:
                require(set(actual.keys()) == set(reference.keys()), 'Same genuine Adam/state tensor keys')
                for key in reference.keys():
                    require(time.monotonic()-began < POLICY['compare_CPU_seconds_max'], 'Bounded CPU-only state comparison')
                    a,b=actual.get_tensor(key),reference.get_tensor(key)
                    require(a.device.type == b.device.type == 'cpu' and a.shape == b.shape and a.dtype == b.dtype,
                        'Same represented CPU state geometry')
                    if key.endswith('_step'):
                        steps &= bool(torch.isfinite(a).all() and torch.isfinite(b).all()) and float(a) == float(b) == 1
                        continue
                    label='parameter' if key.startswith('parameter_') else reference_metadata['tensors'][key]['optimizer_key']
                    row=metrics(torch,a,b,label);row.update(key=key,parameter_name=metadata['tensors'][key]['parameter_name'])
                    groups[label].append(row)
            require(all(len(rows) == 220 for rows in groups.values()), 'All220 actual parameters/moments compared')
            row,control=results[rank]['rows'][1],control_rows[rank][1]
            loss_delta=abs(row['global_loss_contribution']-control['global_loss_contribution'])
            norm_delta=abs(row['adapter_grad_norm']/control['adapter_grad_norm']-1)
            local=dict(rank=rank,Adam_steps_match=steps,components={label:summarize(rows) for label,rows in groups.items()},
                loss_absolute_delta=loss_delta,gradient_norm_relative_delta=norm_delta,
                native_forward_seconds=control['forward_seconds'],candidate_forward_seconds=row['forward_seconds'],
                native_backward_seconds=control['backward_seconds'],candidate_backward_seconds=row['backward_seconds'],
                native_step_seconds=control['step_seconds'],candidate_step_seconds=row['step_seconds'],
                backward_speedup_provisional=control['backward_seconds']/row['backward_seconds'],
                step_speedup_provisional=control['step_seconds']/row['step_seconds'])
            local['passed']=steps and all(item['passed'] for rows in groups.values() for item in rows)
            local['passed'] &= math.isfinite(loss_delta) and loss_delta <= POLICY['loss_absolute_max']+POLICY['loss_relative_max']*abs(control['global_loss_contribution'])
            local['passed'] &= math.isfinite(norm_delta) and norm_delta <= POLICY['gradient_norm_relative_max']
            reports.append(local)
    require(stat(baseline['state_path']) == baseline['state_stat'], 'Retained reference stable through CPU comparison')
    report=dict(schema='baseline32k_large_SFT_fusedKV_pilot_result_v1',passed=all(row['passed'] for row in reports),
        policy=POLICY,per_rank=reports,ledgers=ledgers,CPU_compare_seconds=time.monotonic()-began,
        native_reference_stat_only_for_Adam=True, native_represented_adapter_digest_checked=True,
        native_raw_gradient_or_FP32_oracle=False,all6_native_runtime_completed=True,
        numerical_qualified=False,training_quality_qualified=False,performance_gain_qualified=False,
        scope='One same-input reset native/fused SFT update; genuine BF16 adapter/Adam-state and scalar gradient diagnostics. Native control reused, no raw-gradient reconstruction or exact native/candidate hash gate. Timings provisional, JIT in warmup and observer overhead unqualified.')
    worker.write(output/'fusedKV-pilot.json',report)
    require(report['passed'],'Declared first-step native/fused state diagnostic bounds')
    return report


edits = old.edits+[("        record['observer'] = validate_observer_outputs(output, results, plan)\n",
    "        record['observer'] = validate_observer_outputs(output, results, plan)\n        record['pilot'] = validate_pilot(output, results, plan)\n",1)]
main = worker.old.observer.private(old.native.main,None,edits,globals_override={
    'WORKER':WORKER,'validate_observer_outputs':old.validate_observer_outputs,'validate_pilot':validate_pilot})
if __name__ == '__main__':main()
