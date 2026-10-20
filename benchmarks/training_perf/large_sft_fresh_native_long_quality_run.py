"""Original native training at the candidate's exact12/13-update endpoint."""
import inspect
from pathlib import Path
from types import FunctionType

try:
    from . import large_sft_fresh_native_quality_run as parent
except ImportError:
    import large_sft_fresh_native_quality_run as parent

base=parent.base
worker=parent.worker
SEAMS=[
    ("plan['updates']==2","plan['updates'] in (12,13)"),
    ('worker_seconds=1200,controller_seconds=1260,host_max_ram_gib=192',
     'worker_seconds=3300,controller_seconds=3360,host_max_ram_gib=64'),
    ("'large_sft_fresh_native_quality_cost_review_v1'","'large_sft_fresh_native_long_quality_cost_review_v1'"),
    ("review['measured_updates']==2","review['measured_updates']==plan['updates']"),
    ("review['worker_seconds']==1200 and review['controller_seconds']==1260 and review['queue_seconds']==1290",
     "review['worker_seconds']==3300 and review['controller_seconds']==3360 and review['queue_seconds']==3390"),
    ("review['host_GiB']==192","review['host_GiB']==64"),
    ("proof['passed'] and proof['full_model_memory_admitted_for_this_short_run']",
     "proof['passed'] and proof['actual_GPU_execution_source_and_all_update_diagnostics_verified']\n    assert proof['seed']==plan['seed'] and proof['updates']==plan['updates']"),
]


def validator_source():
    original=inspect.getsource(parent.validate_plan);changed=original
    for before,after in SEAMS:
        assert changed.count(before)==1,before
        changed=changed.replace(before,after,1)
    inverse=changed
    for before,after in reversed(SEAMS):inverse=inverse.replace(after,before,1)
    assert inverse==original
    return changed


namespace=dict(parent.validate_plan.__globals__)
exec(compile(validator_source(),__file__+':same_native_contract_exact_long_endpoint_and_reviewed_cost','exec'),namespace)
validate_plan=namespace['validate_plan']
cleanup_ranks=FunctionType(parent.cleanup_ranks.__code__,{**parent.cleanup_ranks.__globals__,'__file__':__file__},'cleanup_ranks')
controller=FunctionType(parent.controller.__code__,{**parent.controller.__globals__,'validate_plan':validate_plan,'ENTRY':Path(__file__).absolute()},'controller')
main=FunctionType(parent.main.__code__,{**parent.main.__globals__,'validate_plan':validate_plan,'controller':controller,'cleanup_ranks':cleanup_ranks,'__doc__':__doc__},'main')


if __name__=='__main__':main()
