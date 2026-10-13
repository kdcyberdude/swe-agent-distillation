"""Default-off exact native learner replay with only inactive PAD0 tail views."""
import argparse
import hashlib
import importlib.util
from pathlib import Path
import sys
import types

HERE=Path(__file__).resolve().parent
OLD=HERE/'rl32k_baseline_audit_20261012/large_learner_memory_diagnostic_PREP_v2/support.py'
OLD_SHA='9f5a50f9df7db13f144df3950e5dce3e62ce6f1bc44d55967d19913a94073d53'
RENDER_SHA='a8e7ef938108407f922fa06e992e23c1bcf04172fbd70db2dc07888060e51275'
TRIM_SHA='497f03a8c728db8cc897be70d990a737b83e600412f64511d982ab4fef337cd7'


def original():
    path=Path('/input/original-learner-memory-support-v2.py')
    if not path.exists():path=OLD
    assert hashlib.sha256(path.read_bytes()).hexdigest()==OLD_SHA
    support=Path('/input') if Path('/input/large_calibration_reserve_support_v8.py').exists() else OLD.parent.parent
    if str(support) not in sys.path:sys.path.insert(0,str(support))
    spec=importlib.util.spec_from_file_location('_original_B1_learner_memory_v2',path)
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    return module


def transform(source):
    assert hashlib.sha256(source.encode()).hexdigest()==RENDER_SHA
    marker="        assert inputs['advantages'].dtype==torch.float32 and inputs['advantages'].shape==(1,)"
    insertion="""
        trim_path=Path('/input/native_completion_tail_trim.py')
        assert hashlib.sha256(trim_path.read_bytes()).hexdigest()=='497f03a8c728db8cc897be70d990a737b83e600412f64511d982ab4fef337cd7'
        from native_completion_tail_trim import trim_completion_tail
        original_inputs=inputs
        inputs=trim_completion_tail(original_inputs)
        assert inputs is not original_inputs and inputs['completion_ids'].shape==(1,156) and inputs['completion_mask'].shape==(1,156)
        assert all(inputs[key] is original_inputs[key] for key in ('prompt_ids','prompt_mask','advantages','num_items_in_batch'))
        assert inputs['completion_ids'].untyped_storage().data_ptr()==original_inputs['completion_ids'].untyped_storage().data_ptr()
        assert inputs['completion_mask'].untyped_storage().data_ptr()==original_inputs['completion_mask'].untyped_storage().data_ptr()
        result['native_completion_tail_trim']=dict(source_sha256='497f03a8c728db8cc897be70d990a737b83e600412f64511d982ab4fef337cd7',
            original_completion_width=165,active_completion_width=156,removed_inactive_PAD0=9,
            prompt_width=31488,combined_width=31644,original_endpoint_token=106,original_num_items_in_batch=1221,
            original_prompt_advantage_scalar_objects_preserved=True,completion_views_share_original_storage=True,
            scope='Conditional B1 prefix views only; original objective/advantages/num_items_in_batch and represented active tokens preserved. Reconstructed packet, not original actor/q correspondence.')
"""
    pairs=[(marker,marker+insertion),('rl32k_large_learner_replay_actual_v1','baseline32k_large_B1_tail_trim_learner_actual_v1')]
    changed=source
    for before,after in pairs:
        assert changed.count(before)==1
        changed=changed.replace(before,after,1)
    inverse=changed
    for before,after in reversed(pairs):inverse=inverse.replace(after,before,1)
    assert inverse==source
    compile(changed,'<nativeB1 loss/backward tail-view diagnostic>','exec',dont_inherit=True)
    return changed,[dict(before=a,after=b) for a,b in pairs]


def render_worker(size,control=None):
    assert size=='large'
    source,path,changes=original().render_worker(size,control)
    changed,delta=transform(source)
    return changed,path,changes+delta


def worker():
    native=original().worker
    assert native.__code__.co_freevars==()
    namespace=dict(native.__globals__,render_worker=render_worker)
    private=types.FunctionType(native.__code__,namespace,native.__name__,native.__defaults__,native.__closure__)
    assert private.__code__ is native.__code__
    return private()


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--inside',action='store_true')
    if parser.parse_args().inside:raise SystemExit(worker())
    print('{"default_off":true,"framework_GPU_Docker_calls":0}')
