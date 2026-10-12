"""Actual closed warm diagnostic only; final chunk offset is not a cache-hit count."""
from pathlib import Path
from types import FunctionType
prior = __import__('baseline32k-large-grpo-native-body-replay-readout-v3')
globals().update({name:value for name,value in vars(prior).items() if not name.startswith('__')})
runtime = __import__('baseline32k-large-grpo-native-body-replay-runtime-v4')
JOB = runtime.ROOT/'benchmarks/results/training_perf/gpu_queue/jobs/baseline32k-large-grpo-retained-first-token-native-body-replay-v4'
OUTPUT = runtime.HERE/'baseline32k-large-grpo-native-body-replay-readout-v4.json'
original_readout = FunctionType(prior.closed_readout.__code__,globals(),'original_readout')

def closed_readout():
    value = original_readout()
    path = JOB/'worker/native-body-witness.json'
    if path.exists():
        witness = runtime.read(path)
        value.update(controlled_cache_scope='Warm exact1240 prefix then target1610; historical actual cache hits unknown.',
            actual_final_chunk_computed_tokens=witness['final_chunk_computed_tokens'],
            actual_final_chunk_scheduled_tokens=witness['final_chunk_scheduled_tokens'],
            actual_initial_prefix_cache_hit_tokens=None,
            final_chunk_computed_offset_is_not_initial_cache_hits=True,
            actual_warm_minus_cold_q=witness['native_q']-runtime.operation()['cold_control_q'],
            cold_native_control_q=runtime.operation()['cold_control_q'])
    return value

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__);parser.add_argument('--closed-readout',action='store_true')
    if parser.parse_args().closed_readout:
        value = closed_readout();runtime.write(OUTPUT,value)
        print(runtime.json.dumps(dict(output=str(OUTPUT),sha256=runtime.sha(OUTPUT),native_q=value['native_q'],
            historical_q_reproduced=value['historical_q_reproduced'],actual_exit_code=value['actual_exit_code'])))
    else:print('{"default_off":true,"GPU_framework_calls":0}')
