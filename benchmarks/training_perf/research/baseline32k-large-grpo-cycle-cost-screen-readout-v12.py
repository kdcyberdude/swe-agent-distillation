"""Join closed original learner witnesses to calibrated native cache operands."""
import argparse
import hashlib
import math
from pathlib import Path
import struct
worker=__import__('baseline32k-large-grpo-cycle-cost-screen-worker-v12')
JOB=worker.ROOT/'benchmarks/results/training_perf/gpu_queue/jobs/baseline32k-large-grpo-original-first-wave-passive-learner-KV-q-diagnostic-v12'
OUTPUT=worker.HERE/'baseline32k-large-grpo-cycle-cost-screen-readout-v12.json'
def ref(path):return dict(path=str(path),sha256=worker.sha(path))
def represented(path):
    value=worker.read(path);raw=bytes.fromhex(value['BF16_KV_hex'])
    worker.require(len(raw)==16384 and value['selected_shape']==[16,512]
        and hashlib.sha256(raw).hexdigest()==value['BF16_KV_sha256'],'Exact actual one-token BF16 K/V witness bytes')
    values=[struct.unpack('<f',struct.pack('<I',word<<16))[0] for word in struct.unpack('<8192H',raw)]
    worker.require(all(math.isfinite(x) for x in values),'Actual native/learner operands finite')
    return value,values
def compare(actual,reference):
    errors=[a-b for a,b in zip(actual,reference)];ordered=sorted(abs(x) for x in errors)
    denominator=sum(x*x for x in reference)
    return dict(elements=len(errors),relative_L2=math.sqrt(sum(x*x for x in errors)/denominator) if denominator else None,
        mean_abs=sum(ordered)/len(ordered),max_abs=ordered[-1],median_abs=ordered[len(ordered)//2],
        P90_abs=ordered[min(len(ordered)-1,int(.9*len(ordered)))],exact_equal_elements=sum(a==b for a,b in zip(actual,reference)),
        top_outliers=[dict(head=i//256,head_dimension=i%256,native=reference[i],learner=actual[i],difference=errors[i])
            for i in sorted(range(len(errors)),key=lambda i:abs(errors[i]),reverse=True)[:8]])
def closed_readout():
    receipt=worker.read(JOB/'receipt.json');job=worker.read(JOB/'job.json');summary=worker.read(JOB/'worker/summary.json')
    worker.require(type(receipt['exit_code']) is int and job['source_sha256'][str(worker.PREP)]==worker.sha(worker.PREP),
        'Actual closed queue receipt binds frozen original learner PREP12')
    sources=[JOB/'receipt.json',JOB/'job.json',JOB/'worker/summary.json',worker.PREP,Path(__file__).resolve()]
    missing=[f'rank{rank}.{suffix}.json' for rank in range(6) for suffix in
        ('parity','learner-first-layer-calibration') if not (JOB/'worker'/f'rank{rank}.{suffix}.json').exists()]
    if missing:
        failures=[]
        for rank in range(6):
            path=JOB/f'worker/rank{rank}.failure.json';failure=worker.read(path)
            passes=failure['passive_temporal_ledger']['host_resident_passes']
            failures.append(dict(rank=rank,error=failure['error'],actual_rank_seconds=failure['seconds'],
                host_resident_passes=len(passes),update_start=failure['passive_temporal_ledger']['update_start'],
                failure_end=failure['passive_temporal_ledger']['failure_end']))
            sources.append(path)
        return dict(checked_at_UTC=worker.prior.parity_receipt.__globals__['datetime'].now(worker.prior.parity_receipt.__globals__['timezone'].utc).isoformat(),
            actual_exit_code=receipt['exit_code'],finished_UTC=receipt['finished_utc'],actual_queue_wall_seconds=receipt['wall_seconds'],
            actual_parent_summary_passed=summary['passed'],first_local_failures=failures,missing_actual_measurements=missing,
            original_q_measured=False,learner_KV_measured=False,native_vs_learner_KV_comparison_admitted=False,K_and_V_diagnostics=None,
            interpretation='Actual startup rejected the hardcoded v4 backend name before any resident forward/q/KV witness. Original registered name is v8; observation must acquire the resident binding after execution entry.',
            original_q_gates_unchanged=True,backward_steps=0,gradient_AVG_executed=False,optimizer_steps=0,new_rollouts=0,complete_cycles=0,
            MFU=None,numerical_qualified=False,training_quality_qualified=False,evidence=[ref(path) for path in sources])
    ranks=[]
    for rank in range(6):
        parity_path=JOB/f'worker/rank{rank}.parity.json';calibration_path=JOB/f'worker/rank{rank}.learner-first-layer-calibration.json'
        parity=worker.read(parity_path);calibration=worker.read(calibration_path)
        control=worker.read(worker.CONTROL/f'worker/rank{rank}.parity.json')
        worker.require(parity['positions']==control['positions'] and parity['behavior_logprobs']==control['behavior_logprobs']
            and parity['mean_limit']==.02 and parity['max_limit']==.10,'Original actual action correspondence and q gate unchanged')
        ranks.append(dict(rank=rank,original_q_pass=parity['local_selected_call_parity_passed'],
            mean_abs_q_error=parity['mean_abs_error'],max_abs_q_error=parity['max_abs_error'],
            control6_q_max_abs_error=calibration['original_control6_q_max_abs_error'],
            control6_q_reproduced=calibration['original_control6_q_reproduced'],
            original_HEAD10_hidden_reproduced=calibration['final_hidden_matches_original'],
            learner_observer_calibrated=calibration['learner_observer_calibrated']))
        sources += [parity_path,calibration_path,worker.CONTROL/f'worker/rank{rank}.parity.json']
    native_path=worker.NATIVE_KV/'worker/native-layer0-KV-witness.json'
    learner_path=JOB/'worker/rank1.learner-layer0-KV-witness.json'
    native,native_values=represented(native_path);learner,learner_values=represented(learner_path)
    native_calibration_path=worker.NATIVE_KV/'worker/native-KV-calibration.json';native_calibration=worker.read(native_calibration_path)
    native_receipt=worker.read(worker.NATIVE_KV/'receipt.json')
    worker.require(native_receipt['exit_code']==0 and native_calibration['layer_attribution_admitted']
        and learner['original_backend_binding_restored'] and learner['actual_original_backend_calls']==1,
        'Calibrated native original q/sampler/hidden/cache and restored original learner backend')
    calibrated=ranks[1]['learner_observer_calibrated']
    comparisons={}
    for kind,start in (('K',0),('V',256)):
        actual=[learner_values[h*512+d] for h in range(16) for d in range(start,start+256)]
        reference=[native_values[h*512+d] for h in range(16) for d in range(start,start+256)]
        comparisons[kind]=compare(actual,reference)
    boundaries_path=JOB/'worker/rank1.learner-first-layer-witness.json';boundaries=worker.read(boundaries_path)
    embedding=worker.read(worker.HERE/'baseline32k-large-grpo-embedding-row-CPUreference-v1.json')
    boundary0=next(row for row in boundaries['boundaries'] if row['boundary']==0)
    sources += [native_path,learner_path,native_calibration_path,worker.NATIVE_KV/'receipt.json',boundaries_path,
        worker.HERE/'baseline32k-large-grpo-embedding-row-CPUreference-v1.json']
    return dict(checked_at_UTC=worker.prior.parity_receipt.__globals__['datetime'].now(worker.prior.parity_receipt.__globals__['timezone'].utc).isoformat(),
        actual_exit_code=receipt['exit_code'],finished_UTC=receipt['finished_utc'],actual_queue_wall_seconds=receipt['wall_seconds'],
        actual_parent_summary_passed=summary['passed'],all_original_first_wave_actions_retained=True,ranks=ranks,
        native_observer_calibrated=True,learner_rank1_observer_calibrated=calibrated,
        native_vs_learner_KV_comparison_admitted=calibrated,native_KV_sha256=native['BF16_KV_sha256'],
        learner_KV_sha256=learner['BF16_KV_sha256'],K_and_V_diagnostics=comparisons,
        original_full_learner_row_tokens=1646,native_target_prefix_tokens=1610,native_cached_tokens=1216,native_scheduled_tokens=394,
        actual_same_prediction_position=1609,K_scope='Post k_norm and RoPE,16×256 BF16 at one original token.',
        V_scope='Post weightless v_norm,16×256 BF16 at one original token.',
        original_layer0_backend_restored=True,learner_embedding_matches_separate_CPU_row_reference=boundary0['sha256']==embedding['BF16_scaled_embedding_reference_sha256'],
        actual_BODY5_embedding_witness_available=False,
        interpretation='Operand differences locate a pre-attention difference only when both observer controls reproduce. Equality at one K/V row does not prove Q, other rows or attention outputs match. Numeric errors are diagnostics, not a new tolerance or quality qualification.',
        original_q_gates_unchanged=True,backward_steps=0,gradient_AVG_executed=False,optimizer_steps=0,new_rollouts=0,complete_cycles=0,
        MFU=None,numerical_qualified=False,training_quality_qualified=False,evidence=[ref(path) for path in sources])
if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--closed-readout',action='store_true')
    if parser.parse_args().closed_readout:
        value=closed_readout();worker.write(OUTPUT,value)
        print(worker.prior.prior.prior.json.dumps(dict(output=ref(OUTPUT),actual_exit_code=value['actual_exit_code'],
            correspondence_admitted=value['native_vs_learner_KV_comparison_admitted'],K_and_V=value['K_and_V_diagnostics'])))
    else:print('{"default_off":true,"GPU_framework_calls":0}')
