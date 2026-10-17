"""Profile immutable source setup reuse in the unchanged native-pack worker.

Keep the existing timing observer and every objective/resource/finite-update
gate. Cache generated source only; all execution namespaces and states are
fresh. Model byte/state and complete-loop timing still require a closed job.
"""
import argparse
import os
from pathlib import Path
import sys
from types import FunctionType

try:
    from . import large_sft_token_stage_service_profile as parent
    from . import large_sft_global_setup_cache as cache
except ImportError:
    import large_sft_token_stage_service_profile as parent
    import large_sft_global_setup_cache as cache

base=parent.base


def rank_main(plan,output):
    with cache.binding() as proof:parent.rank_main(plan,output)
    path=output/f"rank{int(os.environ['LOCAL_RANK'])}.result.json"
    report=base.read(path);report['immutable_setup_cache']=proof;base.write(path,report)


def validate_plan(plan):
    checked=parent.validate_plan(plan)
    reference=plan['immutable_setup_cache_CPU_admission'];assert base.sha(reference['path'])==reference['sha256']
    admission=base.read(reference['path'])
    assert admission['admitted'] and admission['both_architecture_setups_checked']
    assert admission['all_source_and_generated_operation_code_bytes_exact']
    assert admission['fresh_namespaces_states_and_all6_natural_length_frames']
    for name,digest in admission['source_sha256'].items():assert plan['source_sha256'][name]==digest
    return checked


_main=FunctionType(parent._main.__code__,{**parent._main.__globals__,'rank_main':rank_main,
    'validate_plan':validate_plan,'__file__':__file__},'main')
main=parent.parent.parent.parent.launch.normalized_main(_main,__file__)


def readout(directory):
    report=parent.readout(directory);job=base.read(directory/'job.json')
    plan=base.read(job['command'][job['command'].index('--plan')+1]);validate_plan(plan)
    proofs=[]
    for rank in range(6):
        proof=base.read(directory/f'worker/rank{rank}.result.json')['immutable_setup_cache']
        assert proof['closed'] and proof['immutable_source_and_code_only'] and proof['fresh_binding_namespaces']
        assert [row['module'].split('.')[-1] for row in proof['modules']]==list(cache.MODULES)
        assert all(row['misses']==row['entries']==row['max_entries']==1 for row in proof['modules'])
        assert sum(row['hits'] for row in proof['modules'])>50
        upstream=proof['upstream_sources']
        assert upstream['misses']==upstream['entries']==upstream['max_entries']==1 and upstream['hits']>=6
        proofs.append(dict(rank=rank,**proof))
    return {**report,'schema':'large_sft_cached_setup_pipeline_pilot_readout_v1',
        'immutable_setup_cache_rank_proofs':proofs,'scope':__doc__}


if __name__=='__main__':
    if '--job-directory' in sys.argv:
        parser=argparse.ArgumentParser(description=__doc__)
        parser.add_argument('--job-directory',type=Path,required=True);parser.add_argument('--output',type=Path,required=True)
        args=parser.parse_args();base.write(args.output,readout(args.job_directory.absolute()))
    else:main()
