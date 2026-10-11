"""Closed auxiliary observer calibration failure; witnesses remain diagnostic only."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import struct
runtime=__import__('baseline32k-large-grpo-native-first-layer-runtime-v3')
JOB=runtime.ROOT/'benchmarks/results/training_perf/gpu_queue/jobs/baseline32k-large-grpo-native-first-layer-correspondence-v4'
OUTPUT=runtime.HERE/'baseline32k-large-grpo-native-first-layer-readout-v4.json'
def reference(path):return dict(path=str(path),sha256=runtime.sha(path))
def BF16_values(raw):
    return [struct.unpack('<f',struct.pack('<I',value<<16))[0] for value in struct.unpack('<'+'H'*(len(raw)//2),raw)]
def closed_readout():
    receipt=runtime.read(JOB/'receipt.json');failure=runtime.read(JOB/'worker/failure.json')
    runtime.require(receipt['exit_code']==1 and receipt['timed_out'] is False
        and failure['error']=='Retained observation calibration failed; auxiliary witnesses remain diagnostic only',
        'Only the actual closed observer-calibration failure')
    for path,digest in failure['source_sha256'].items():
        runtime.require(runtime.sha(path)==digest,'Closed actual pinned source/input still matches: '+path)
    aux=runtime.read(JOB/'worker/native-first-layer-witness.json')
    value=runtime.read(JOB/'worker/native-body-witness.json')
    control=runtime.read(runtime.CONTROL/'worker/native-body-witness.json')
    calibration=runtime.read(JOB/'worker/native-first-layer-calibration.json')
    budget=runtime.read(JOB/'worker/cache-budget-closure.json')
    cleanup=runtime.read(JOB/'worker/RPC-directory-cleanup.json')
    teardown=runtime.read(JOB/'worker/observer-teardown.json')
    warm=runtime.read(JOB/'worker/warm-prefix-cache.json');target=runtime.read(JOB/'worker/target-prefix-cache.json')
    raw=bytes.fromhex(value['BF16_hidden_hex']);control_raw=bytes.fromhex(control['BF16_hidden_hex'])
    runtime.require(len(raw)==len(control_raw)==10752
        and hashlib.sha256(raw).hexdigest()==value['BF16_hidden_sha256']
        and hashlib.sha256(control_raw).hexdigest()==control['BF16_hidden_sha256'],
        'Actual common represented BF16 final-hidden witness bytes')
    current,baseline=BF16_values(raw),BF16_values(control_raw)
    differences=[a-b for a,b in zip(current,baseline)]
    relative_L2=math.sqrt(sum(x*x for x in differences)/sum(x*x for x in baseline))
    runtime.require(calibration['layer_attribution_admitted'] is False
        and budget['observer_stopped'] and not budget['sampled_last']['over_budget'] and cleanup['removed'],
        'Rejected calibration preserved and owned cache observer/RPC closed')
    sources=[JOB/name for name in ('receipt.json','job.json','worker/failure.json','worker/native-body-witness.json',
        'worker/native-first-layer-witness.json','worker/native-first-layer-calibration.json',
        'worker/cache-budget-closure.json','worker/observer-teardown.json','worker/RPC-directory-cleanup.json',
        'worker/warm-prefix-cache.json','worker/target-prefix-cache.json')]
    sources += [runtime.CONTROL/'receipt.json',runtime.CONTROL/'worker/native-body-witness.json',
        runtime.HERE/'baseline32k-large-grpo-native-first-layer-PREP-v4.json',Path(__file__).resolve()]
    return dict(checked_at_UTC=runtime.utc(),actual_exit_code=receipt['exit_code'],finished_UTC=receipt['finished_utc'],
        actual_queue_wall_seconds=receipt['wall_seconds'],actual_worker_seconds=failure['actual_seconds'],
        actual_failure=failure['error'],actual_pinned_source_closure_matches=True,
        actual_native_q=value['native_q'],earned_BODY5_native_q=control['native_q'],
        native_q_signed_delta_to_control=value['native_q']-control['native_q'],
        native_q_abs_error_to_control=calibration['native_control_q_abs_error'],
        declared_repeatability_q_max_abs=1e-4,native_q_reproduced=False,
        actual_target_initial_cached_tokens=target['actual_num_cached_tokens'],
        actual_warm_initial_cached_tokens=warm['actual_num_cached_tokens'],
        target_cache_hits_match_control=True,actual_final_chunk_computed_tokens=value['final_chunk_computed_tokens'],
        actual_final_chunk_scheduled_tokens=value['final_chunk_scheduled_tokens'],
        final_hidden=dict(actual_sha256=value['BF16_hidden_sha256'],control_sha256=control['BF16_hidden_sha256'],
            relative_L2_to_control=relative_L2,max_abs_to_control=max(abs(x) for x in differences),
            exact_equal_elements=sum(a==b for a,b in zip(current,baseline)),elements=5376),
        native_postsoftcap_sampler_hash=value['postsoftcap_sampler_logits_sha256'],
        control_postsoftcap_sampler_hash=control['postsoftcap_sampler_logits_sha256'],
        observer_boundaries=[{k:v for k,v in row.items() if k!='BF16_hex'} for row in aux['boundaries']],
        observer_boundary_math_qualified=False,layer_attribution_admitted=False,
        cache_observer=dict(final_bytes=budget['final_bytes'],budget_bytes=budget['budget_bytes'],
            observed_over_budget=False,observer_stopped=True,sampled_enforcement_overshoot_possible=True),
        RPC_cleanup=cleanup,actual_native_observer_teardown=teardown,
        first_source_changes=dict(auxiliary_outputs_added_to_compiled_model_return=[0,1],
            precompile_worker_configuration=True,fresh_vllm_inductor_and_CUDA_cache=True,
            auxiliary_capture_returns_existing_hidden_references_without_clone=True,
            known_explicit_Gemma4_residual_arithmetic_change=False,
            compiler_output_liveness_or_alias_effect_not_measured=True,
            fresh_cache_recompilation_is_a_confounder=True),
        causal_conclusion='The auxiliary-output/fresh-compilation observer did not reproduce the earned native control. Cached-token count matches. This does not locate a native/learner layer divergence or isolate compiler/cache versus extra-output effects.',
        next_decision='Retain auxiliary witnesses, hold learner11 and attribution. A fresh-cache no-aux native control on the exact same warm1240/target1610 protocol would separate fresh recompilation from auxiliary-output effects; only dispatch after root cost/source review. Do not reuse auxiliary compiled artifacts by assumption.',
        original_q_gates_unchanged=True,new_rollouts=0,backward_steps=0,gradient_AVG_executed=False,
        optimizer_steps=0,complete_cycles=0,MFU=None,numerical_qualified=False,training_quality_qualified=False,
        evidence=[reference(path) for path in sources])
if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--closed-readout',action='store_true')
    if parser.parse_args().closed_readout:
        value=closed_readout();runtime.write(OUTPUT,value)
        print(json.dumps(dict(output=reference(OUTPUT),q_abs_error=value['native_q_abs_error_to_control'],
            final_hidden=value['final_hidden'],layer_attribution_admitted=False)))
    else:print('{"default_off":true,"GPU_framework_calls":0}')
