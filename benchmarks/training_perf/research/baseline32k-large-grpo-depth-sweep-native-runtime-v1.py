"""Same calibrated native BODY5 arithmetic; passive all60 attention rows only."""
from pathlib import Path
from types import FunctionType
origin=__import__('baseline32k-large-grpo-native-KV-runtime-v1')
globals().update({name:value for name,value in vars(origin).items() if not name.startswith('__')})
prior=__import__('baseline32k-large-grpo-native-KV-runtime-v1')
observer=__import__('baseline32k-large-grpo-depth-sweep-observer-v1')
FIXTURE=HERE/'baseline32k-large-grpo-depth-sweep-native-input-v1.json'
PREP=HERE/'baseline32k-large-grpo-depth-sweep-native-PREP-v1.json'
AP=HERE/'baseline32k-large-grpo-depth-sweep-native-admitted-v1.json'
ROW_CONTROL=ROOT/'benchmarks/results/training_perf/gpu_queue/jobs/baseline32k-large-grpo-native-layer0-attention-seam-v1'
def operation():
    return dict(prior.operation(),kind='large_QAT_passive_all60_attention_current_row_depth_sweep',
        depth_rows=list(range(60)),current_prediction_position=1609,
        local_D=256,local_KV_heads=16,global_D=512,global_KV_heads=4,
        global_full_KV_layer=5,global_full_KV_positions=[0,1610],Q_heads=32,
        compiled_model_returns_changed=False,original_math_changed=False,
        no_gradient_or_new_rollout=True,output_reserve_bytes=128*2**20)
check_fixture=FunctionType(prior.check_fixture.__code__,globals(),'check_fixture',prior.check_fixture.__defaults__)
body_install=FunctionType(prior.body_install.__code__,globals(),'body_install',prior.body_install.__defaults__)
body_uninstall=FunctionType(prior.body_uninstall.__code__,globals(),'body_uninstall',prior.body_uninstall.__defaults__)
original_run=FunctionType(prior.original_run.__code__,globals(),'original_run',prior.original_run.__defaults__)
host_run=FunctionType(prior.host_run.__code__,globals(),'host_run',prior.host_run.__defaults__)
KV_install=FunctionType(prior.install.__code__,globals(),'KV_install',prior.install.__defaults__)
KV_uninstall=FunctionType(prior.uninstall.__code__,globals(),'KV_uninstall',prior.uninstall.__defaults__)
KV_run=FunctionType(prior.run_native.__code__,globals(),'KV_run',prior.run_native.__defaults__)
def install(worker,config):
    import torch
    result=KV_install(worker,config)
    try:
        result.update(observer.install_native(torch,worker.model_runner,config))
        worker.model_runner._depth_sweep_output=config['output']
    except BaseException:
        KV_uninstall(worker)
        raise
    return result
def uninstall(worker):
    runner=worker.model_runner
    try:
        closure=observer.uninstall_native(runner,runner._depth_sweep_output)
        del runner._depth_sweep_output
    finally:restored=KV_uninstall(worker)
    return dict(restored,native_depth_methods_restored=closure['original_methods_restored'])
def run_native(output,fixture,factory=None,sampling_factory=None):
    result=KV_run(output,fixture,factory,sampling_factory)
    closure=read(Path(output)/'native-depth-sweep.json')
    require(closure['original_methods_restored'] and not closure['unknown']
        and [row['index'] for row in closure['rows']]==list(range(60)),
        'Exactly all60 complete defined attention rows and original native methods restored')
    for row in closure['rows']:
        require(set(row['fields'])==({'Q','KV_current','O','KV_attended'} if row['index']==5 else {'Q','KV_current','O'}),
            'Complete original mathematical row fields, plus first-global all keys only')
    reference=read(ROW_CONTROL/'worker/native-layer0-attention-seam.json')['observations'][0]['fields']
    repeated=all(closure['rows'][0]['fields'][field]['sha256']==reference[field]['sha256'] for field in ('Q','O'))
    require(repeated,'Original already-earned layer0 Q/O repeatability before depth attribution')
    write(Path(output)/'native-depth-sweep-calibration.json',dict(checked_at_UTC=utc(),complete_depth_sweep=True,
        native_BODY5_q_sampler_hidden_cache_calibration=read(Path(output)/'native-KV-calibration.json'),
        layer0_Q_O_matches_original=True,depth_closure_sha256=sha(Path(output)/'native-depth-sweep.json'),
        global_full_KV_layer=5,global_full_KV_positions=[0,1610],global_math_D=512,global_KV_heads=4,
        backward_steps=0,optimizer_steps=0,MFU=None,numerical_qualified=False,training_quality_qualified=False))
    return dict(result,complete_passive_native_depth_sweep=True)
