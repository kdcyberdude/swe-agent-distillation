"""Closed warm native witness plus actual API prefix-cache hits; no dispatch."""
from pathlib import Path
from types import FunctionType
prior = __import__('baseline32k-large-grpo-native-body-replay-readout-v3')
globals().update({name:value for name,value in vars(prior).items() if not name.startswith('__')})
runtime = __import__('baseline32k-large-grpo-native-body-replay-runtime-v5')
JOB = runtime.ROOT/'benchmarks/results/training_perf/gpu_queue/jobs/baseline32k-large-grpo-retained-first-token-native-body-replay-v5'
OUTPUT = runtime.HERE/'baseline32k-large-grpo-native-body-replay-readout-v5.json'
original_readout = FunctionType(prior.closed_readout.__code__,globals(),'original_readout')

def closed_readout():
    value = original_readout()
    value.update(controlled_cache_scope='Reset then warm exact1240 prefix, target1610; historical actual hit count unknown.',
        actual_warm_initial_cache_hit_tokens=None,actual_target_initial_cache_hit_tokens=None,
        final_chunk_computed_offset_is_not_initial_cache_hits=True,
        cold_native_control_q=runtime.operation()['cold_control_q'])
    for kind in ('warm','target'):
        path = JOB/'worker'/(kind+'-prefix-cache.json')
        if path.exists():
            metric = runtime.read(path)
            value['actual_'+kind+'_initial_cache_hit_tokens'] = metric['actual_num_cached_tokens']
            value[kind+'_cache_metric_evidence'] = dict(path=str(path),sha256=runtime.sha(path))
    path = JOB/'worker/native-body-witness.json'
    if path.exists():
        witness = runtime.read(path)
        value.update(actual_final_chunk_computed_tokens=witness['final_chunk_computed_tokens'],
            actual_final_chunk_scheduled_tokens=witness['final_chunk_scheduled_tokens'],
            actual_warm_minus_cold_q=witness['native_q']-runtime.operation()['cold_control_q'])
    if value['actual_exit_code'] == 0:
        runtime.require(type(value['actual_warm_initial_cache_hit_tokens']) is int
            and type(value['actual_target_initial_cache_hit_tokens']) is int,
            'Successful actual cache-metric operation must retain both native API hit counts')
    return value

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__);parser.add_argument('--closed-readout',action='store_true')
    if parser.parse_args().closed_readout:
        value = closed_readout();runtime.write(OUTPUT,value)
        print(runtime.json.dumps(dict(output=str(OUTPUT),sha256=runtime.sha(OUTPUT),native_q=value['native_q'],
            historical_q_reproduced=value['historical_q_reproduced'],actual_exit_code=value['actual_exit_code'])))
    else:print('{"default_off":true,"GPU_framework_calls":0}')
