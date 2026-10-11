"""Closed passive cache witness; calibration precedes native/learner attribution."""
import argparse
import hashlib
import math
from pathlib import Path
import struct
runtime=__import__('baseline32k-large-grpo-native-KV-runtime-v1')
JOB=runtime.ROOT/'benchmarks/results/training_perf/gpu_queue/jobs/baseline32k-large-grpo-native-layer0-KV-correspondence-v1'
OUTPUT=runtime.HERE/'baseline32k-large-grpo-native-KV-readout-v1.json'
def ref(path):return dict(path=str(path),sha256=runtime.sha(path))
def closed_readout():
    receipt=runtime.read(JOB/'receipt.json')
    runtime.require(type(receipt['exit_code']) is int,'Only actual closed queue receipt')
    failure_path=JOB/'worker/failure.json';result_path=JOB/'worker/result.json'
    result=runtime.read(failure_path if failure_path.exists() else result_path)
    for path,digest in result['source_sha256'].items():
        runtime.require(runtime.sha(path)==digest,'Exact closed source/input/authority bytes: '+path)
    sources=[JOB/'receipt.json',JOB/'job.json',failure_path if failure_path.exists() else result_path,
        runtime.PREP,Path(__file__).resolve()]
    value=dict(checked_at_UTC=runtime.utc(),actual_exit_code=receipt['exit_code'],finished_UTC=receipt['finished_utc'],
        actual_queue_wall_seconds=receipt['wall_seconds'],actual_worker_seconds=result['actual_seconds'],
        actual_failure=result.get('error'),timed_out=receipt['timed_out'],actual_pinned_source_closure_matches=True,
        original_compiled_model_return_and_attention_unchanged=True,native_KV=None,native_control=None,
        layer_attribution_admitted=False,actual_learner_KV_comparison_available=False,
        original_learner_input_tokens=1646,native_input_prefix_tokens=1610,
        original_q_gates_unchanged=True,new_rollouts=0,backward_steps=0,gradient_AVG_executed=False,
        optimizer_steps=0,complete_cycles=0,MFU=None,numerical_qualified=False,training_quality_qualified=False)
    KV_path=JOB/'worker/native-layer0-KV-witness.json'
    if KV_path.exists():
        KV=runtime.read(KV_path);raw=bytes.fromhex(KV.pop('BF16_KV_hex'))
        runtime.require(len(raw)==16384 and hashlib.sha256(raw).hexdigest()==KV['BF16_KV_sha256']
            and KV['selected_shape']==[16,512] and KV['prediction_position']==1609,
            'Actual one-token represented BF16 cache witness bytes')
        words=struct.unpack('<8192H',raw)
        vals=[struct.unpack('<f',struct.pack('<I',word<<16))[0] for word in words]
        runtime.require(all(math.isfinite(x) for x in vals),'Actual cache witness finite')
        KV['K_BF16_sha256']=hashlib.sha256(b''.join(raw[h*1024:h*1024+512] for h in range(16))).hexdigest()
        KV['V_BF16_sha256']=hashlib.sha256(b''.join(raw[h*1024+512:(h+1)*1024] for h in range(16))).hexdigest()
        KV['source_evidence']=ref(KV_path);KV['raw_values_finite']=True
        value['native_KV']=KV;sources.append(KV_path)
    calibration_path=JOB/'worker/native-KV-calibration.json'
    if calibration_path.exists():
        calibration=runtime.read(calibration_path)
        native=runtime.read(JOB/'worker/native-body-witness.json')
        target=runtime.read(JOB/'worker/target-prefix-cache.json')
        control=runtime.read(runtime.CONTROL/'worker/native-body-witness.json')
        runtime.require(calibration['native_control_q_abs_error']==abs(native['native_q']-control['native_q'])
            and calibration['actual_initial_cache_hits']==target['actual_num_cached_tokens'],
            'Calibration joined to actual earned q and native API cached-token receipts')
        value['native_control']=dict(calibration,actual_native_q=native['native_q'],earned_BODY5_q=control['native_q'],
            actual_final_hidden_sha256=native['BF16_hidden_sha256'],earned_BODY5_hidden_sha256=control['BF16_hidden_sha256'],
            actual_final_chunk_computed_tokens=native['final_chunk_computed_tokens'],
            actual_final_chunk_scheduled_tokens=native['final_chunk_scheduled_tokens'])
        value['layer_attribution_admitted']=calibration['layer_attribution_admitted']
        sources += [calibration_path,JOB/'worker/native-body-witness.json',JOB/'worker/target-prefix-cache.json',
            runtime.CONTROL/'receipt.json',runtime.CONTROL/'worker/native-body-witness.json']
    if receipt['exit_code']==0:
        runtime.require(value['native_KV'] is not None and value['layer_attribution_admitted'],
            'Successful diagnostic requires actual cache witness and unchanged q/sampler/hidden/cache controls')
    value['interpretation']='Native cache evidence is usable for correspondence only after original control calibration. No learner K/V comparison, first divergence, gradient accuracy or training quality is inferred.'
    value['evidence']=[ref(path) for path in sources]
    return value
if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--closed-readout',action='store_true')
    if parser.parse_args().closed_readout:
        value=closed_readout();runtime.write(OUTPUT,value)
        print(runtime.json.dumps(dict(output=ref(OUTPUT),actual_exit_code=value['actual_exit_code'],
            layer_attribution_admitted=value['layer_attribution_admitted'])))
    else:print('{"default_off":true,"GPU_framework_calls":0}')
