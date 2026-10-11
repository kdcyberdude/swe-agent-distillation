"""Passive live attention seam on the earned native BODY5 compile/cache route."""
from pathlib import Path
from types import FunctionType
origin=__import__('baseline32k-large-grpo-native-KV-runtime-v1')
globals().update({name:value for name,value in vars(origin).items() if not name.startswith('__')})
prior=__import__('baseline32k-large-grpo-native-KV-runtime-v1')
observer=__import__('baseline32k-large-grpo-layer0-attention-seam-observer-v1')
FIXTURE=HERE/'baseline32k-large-grpo-layer0-attention-seam-native-input-v1.json'
PREP=HERE/'baseline32k-large-grpo-layer0-attention-seam-native-PREP-v1.json'
AP=HERE/'baseline32k-large-grpo-layer0-attention-seam-native-admitted-v1.json'
def operation():
    return dict(prior.operation(),kind='large_QAT_native_passive_layer0_Q_KV_O_seam_v1',
        actual_native_impl_instance_wrapper=True,compiled_model_returns_changed=False,
        mathematical_head_dim=256,physical_cache_last_dim=512,physical_cache_halves=['K256','V256'],
        attended_key_positions=[586,1610],query_position=1609,original_native_cached_rows=394,
        copied_padding_or_masked_future_values=0,eager_no_grad_only=True,
        direct_parent_oracle_or_new_rollout=False,original_math_changed=False)
check_fixture=FunctionType(prior.check_fixture.__code__,globals(),'check_fixture',prior.check_fixture.__defaults__)
# BODY5 callable globals must route the private new install/uninstall, rather
# than importing or mutating any running/frozen implementation.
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
        worker.model_runner._attention_seam_output=config['output']
    except BaseException:
        KV_uninstall(worker)
        raise
    return result
def uninstall(worker):
    runner=worker.model_runner
    try:
        seam=observer.uninstall_native(runner,runner._attention_seam_output)
        del runner._attention_seam_output
    finally:
        restored=KV_uninstall(worker)
    return dict(restored,native_attention_seam_restored=seam['original_impl_method_restored'])
def run_native(output,fixture,factory=None,sampling_factory=None):
    result=KV_run(output,fixture,factory,sampling_factory)
    captured=read(Path(output)/'native-layer0-attention-seam.json')
    require(captured['target_calls']==1 and len(captured['observations'])==1
        and not captured['unknown'] and captured['original_impl_method_restored'],
        'Exactly one complete live eager native Q/KV/O capture and original method restored')
    row=captured['observations'][0];require(set(row['fields'])=={'Q','KV','O'},'All three defined attention seam fields')
    require(row['layout']['logical_pages']==list(range(36,101))
        and len(row['layout']['actual_blocks'])==65 and row['layout']['attended_positions']==1024,
        'All actual65 physical pages for exactly1024 attended keys, no inferred contiguity')
    KV=read(Path(output)/'native-layer0-KV-witness.json')
    data=Path(row['fields']['KV']['path']).read_bytes()
    current=b''.join(data[(head*1024+1023)*1024:(head*1024+1024)*1024] for head in range(16))
    require(hashlib.sha256(current).hexdigest()==KV['BF16_KV_sha256'],
        'Current retained KV row equals the already-calibrated sampler-boundary cache witness')
    write(Path(output)/'native-attention-seam-calibration.json',dict(checked_at_UTC=utc(),
        native_BODY5_q_sampler_hidden_cache_calibration=read(Path(output)/'native-KV-calibration.json'),
        complete_passive_seam=True,all65_actual_pages_recorded=True,current_KV_matches_original_witness=True,
        attention_seam_sha256=sha(Path(output)/'native-layer0-attention-seam.json'),
        original_math_changed=False,learner_correspondence_checked=False,
        numerical_qualified=False,training_quality_qualified=False,backward_steps=0,optimizer_steps=0,MFU=None))
    return dict(result,passive_native_attention_seam_complete=True)
