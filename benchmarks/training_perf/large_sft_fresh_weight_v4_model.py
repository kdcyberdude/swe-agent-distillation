"""Same cache47/native-VJP model trial with the word-qualified v4 weight decoder."""
from contextlib import contextmanager
from pathlib import Path
from types import FunctionType,SimpleNamespace

try:
    from . import large_sft_fresh_global47_model as parent
    from . import large_sft_fresh_global47_readout as control_audit
    from . import large_sft_marlin_weight_decode_v4 as decoder
except ImportError:
    import large_sft_fresh_global47_model as parent
    import large_sft_fresh_global47_readout as control_audit
    import large_sft_marlin_weight_decode_v4 as decoder

base=parent.base
GPU_MLP=parent.GPU_MLP
schedule=parent.schedule
expected_cases=parent.expected_cases
resident=parent.parent.resident


def with_decoder(function):
    return FunctionType(function.__code__,{**function.__globals__,'decoder':decoder},
        function.__name__,function.__defaults__,function.__closure__)


initialize=with_decoder(resident.Cache.__init__)


class Cache(parent.Cache):
    def __init__(self,*args,**kwargs):
        initialize(self,*args,**kwargs);self.capture_open=True;self.captured={}

    decode=with_decoder(resident.Cache.decode)


original=resident.core_binding.__wrapped__
native_binding=contextmanager(FunctionType(original.__code__,{**original.__globals__,'decoder':decoder,'Cache':Cache},
    original.__name__,original.__defaults__,original.__closure__))


def check_operation(record):
    proof=parent.parent.reference(record);tested=proof['tested_decoder_source']
    assert Path(tested['path']).resolve()==Path(decoder.__file__).resolve()
    assert base.sha(tested['path'])==tested['sha256']
    assert proof['complete'] and proof['passed'] and proof['native_CUDA_repack_and_BF16_word_semantics_passed']
    assert proof['all_decode_cost_gates_passed'] and proof['maximum_decode_to_current_cost_ratio']==.95
    assert len(proof['costs'])==4 and all(row['passed'] and row['ratio']<=.95 for row in proof['costs'])
    job=parent.parent.reference(proof['job'])
    assert job['source_sha256'][str(Path(decoder.__file__).resolve())]==tested['sha256']
    return proof


@contextmanager
def weights(*args,operation,**kwargs):
    check_operation(operation)
    with native_binding(*args,operation=operation,**kwargs) as cache:yield cache


BEFORE="operation=plan['marlin_native_decode_operation']"
AFTER="operation=plan['fresh_v4_decode_operation']"


def source():
    original=parent.parent.source();assert original.count(BEFORE)==1
    changed=original.replace(BEFORE,AFTER,1);assert changed.replace(AFTER,BEFORE,1)==original
    return changed


namespace={**parent.worker.__globals__,'_resident':SimpleNamespace(binding=weights)}
exec(compile(source(),__file__+':unchanged_updates_actual_v4_operation','exec'),namespace)
worker=namespace['rank_main']
owned_rank=FunctionType(parent.owned_rank.__code__,{**parent.owned_rank.__globals__,'_worker':worker},'rank_main')
bound_rank=FunctionType(parent.bound_rank.__code__,{**parent.bound_rank.__globals__,'owned_rank':owned_rank},'rank_main')
rank_main=FunctionType(parent.rank_main.__code__,{**parent.rank_main.__globals__,'bound_rank':bound_rank},'rank_main')
_current_validate=parent.validate_actual
METADATA=parent.METADATA|{'fresh_v4_decode_operation','fresh_cache47_control_plan','fresh_cache47_control_readout'}


def validate_plan(plan):
    previous=parent.parent.reference(plan['fresh_cache47_control_plan']);control_audit.closed_validate(previous)
    assert set(plan)-set(previous)<=METADATA
    assert all(plan.get(k)==v for k,v in previous.items() if k not in METADATA),'Unapproved v4 recipe change'
    assert plan['token_GPU_MLP']==previous['token_GPU_MLP']==list(GPU_MLP)
    proof=parent.parent.reference(plan['fresh_cache47_control_readout'])
    assert proof['passed'] and proof['all18_owned_gradient_payloads_exact'] and proof['canonical_endpoint_tensors_exact']==880
    check_operation(plan['fresh_v4_decode_operation'])
    return _current_validate(plan)


cleanup_ranks=FunctionType(parent.cleanup_ranks.__code__,{**parent.cleanup_ranks.__globals__,'__file__':__file__},'cleanup_ranks')
main=FunctionType(parent.main.__code__,{**parent.main.__globals__,'rank_main':rank_main,'validate_plan':validate_plan,
    'cleanup_ranks':cleanup_ranks,'__file__':__file__},'main')


if __name__=='__main__':main()
