"""Fixed K/V aliases in the retained global59 decoder rolling-state proof.

Two passes, three logical documents and fresh independent full controls retain
all output/input/LoRA byte and finite gates. This proves an operation lifetime,
not distributed overlap, full-model memory fit or a useful MFU improvement.
"""
import argparse
import json
from pathlib import Path
from types import FunctionType,SimpleNamespace

try:
    from . import large_sft_shared_global_stage_probe as parent
    from . import large_sft_static_KV_stage as shared
except ImportError:
    import large_sft_shared_global_stage_probe as parent
    import large_sft_static_KV_stage as shared


BOOTSTRAP_SEAMS=[
    ('torch.cuda.set_per_process_memory_fraction(cap/props.total_memory)',
     "external_KV=plan['static_alias_physical_bytes'];torch.cuda.set_per_process_memory_fraction((cap-external_KV)/props.total_memory)",1),
    ('peak_GPU_reserved_bytes=torch.cuda.max_memory_reserved(),allocator_cap_bytes=cap)',
     'peak_GPU_reserved_bytes=torch.cuda.max_memory_reserved(),allocator_cap_bytes=cap,\n'
     '            peak_Torch_reserved_plus_external_bytes=torch.cuda.max_memory_reserved()+external_KV,external_KV_physical_bytes=external_KV)',1),
    ('assert torch.cuda.max_memory_allocated()<=cap and torch.cuda.max_memory_reserved()<=cap',
     'assert torch.cuda.max_memory_allocated()+external_KV<=cap and torch.cuda.max_memory_reserved()+external_KV<=cap',1),
]


def source():return shared.local.replace(parent.source(),BOOTSTRAP_SEAMS)


CHECKS='''            alias_rows={str(index):site.report() for index,site in KV_pools.items()}
            assert len(alias_rows)==1
            for row in alias_rows.values():
                assert row['cycle']==attempt and row['acquires']==row['releases']==48*(attempt+1)
                assert row['stream_ordered_reuses']==48*(attempt+1)-21
                assert row['peak_live_page_bundles']==21 and row['live_page_bundles']==0
                assert row['physical_bytes']==_shared.attention.alias.PHYSICAL and row['rolling_mapping_API_calls']==0
'''
CLEANUP='''    for stage in stages:
        for layer in stage.layers:layer.frame.release_alias_views()
    torch.cuda.synchronize()
    for site in KV_pools.values():site.close()
    assert all(site.pages.physical_bytes==0 for site in KV_pools.values())
    report['all_static_KV_mappings_handles_and_reservations_released']=True
'''
OPERATION_SEAMS=[
    ("schema='large_sft_shared_global59_rolling_bytes_v1'","schema='large_sft_static_KV_global59_rolling_bytes_v1'",1),
    ('    pools={}\n','    pools={};KV_pools={}\n',1),
    ('pools=pools,document=document,GPU_MLP=()',
     "pools=pools,KV_pools=KV_pools,mapping=scope['plan']['static_alias_mapping'],document=document,GPU_MLP=()",1),
    ('            execution=_Documents(stages)',
     '            for site in KV_pools.values():site.begin()\n            execution=_Documents(stages)',1),
    ('            pool_rows=',CHECKS+'            pool_rows=',1),
    ('shared_pool_ownership=pool_rows,','shared_pool_ownership=pool_rows,static_KV_ownership=alias_rows,',1),
    ("    report['two_document_stage_bindings_restored']=True",CLEANUP+"    report['two_document_stage_bindings_restored']=True",1),
]


def operation_source():return shared.local.replace(parent.operation_source(),OPERATION_SEAMS)


_operation={**parent.two_documents.__globals__,'_shared':shared,'__doc__':__doc__}
exec(compile(operation_source(),__file__+':static_KV_rolling_controls','exec'),_operation)
two_documents=_operation['two_documents']


def probe_run(plan,output):
    namespace={**vars(parent),'_two_documents':two_documents,'__doc__':__doc__}
    exec(compile(source(),__file__+':canonical_static_KV_bootstrap','exec'),namespace)
    return namespace['run'](plan,output)


_stage=SimpleNamespace(**{**vars(parent._stage),'source':source,'two_documents':two_documents,
    'run':probe_run,'__file__':__file__,'__doc__':__doc__})
_run=FunctionType(parent._run.__code__,{**parent._run.__globals__,'stage':_stage},'run')


def validate_plan(plan):
    alias=shared.attention.alias
    assert plan['physical_gpu'] in (2,5) and plan['static_alias_physical_bytes']==alias.PHYSICAL
    alias.validate_mapping(plan['static_alias_mapping'])
    prerequisite=plan['static_alias_operation_admission']
    assert alias.base.sha(prerequisite['path'])==prerequisite['sha256']
    evidence=json.loads(Path(prerequisite['path']).read_text())
    assert evidence['admitted'] and evidence['both_architectures_all_causal_prefixes_exact']
    assert evidence['page_mapping']==plan['static_alias_mapping']
    return plan


def run(plan,output):return _run(validate_plan(plan),output,'stage')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--plan',type=Path,required=True);parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args();run(json.loads(args.plan.read_text()),args.output)
