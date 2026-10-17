"""Shared40-slot and rolling global59 state against full single-product math.

Fresh same-math decoder controls on represented embedding-row proxy inputs;
not actual layer59 full-model hidden states. K/V/statistics stay independent,
and every finished FP32 derivative buffer must be retired before state reuse.
"""
import argparse
from pathlib import Path
from types import FunctionType,SimpleNamespace

try:
    from . import large_sft_shared_local_stage_probe as parent
    from . import large_sft_shared_global_stage as shared
except ImportError:
    import large_sft_shared_local_stage_probe as parent
    import large_sft_shared_global_stage as shared

BOOTSTRAP_SEAMS=[
    ("selected=[(f'layer{index}.'+name,p) for index in (0,1,2) for name,p in policy.text_model.layers[index].named_parameters() if p.requires_grad]",
     'selected=[(name,p) for name,p in policy.text_model.layers[59].named_parameters() if p.requires_grad]',1),
    ('assert len(selected)==12','assert len(selected)==2',1),
    ("'sliding_attention')","'full_attention')",1),
]


def source():
    return shared.local.replace(parent.source(),BOOTSTRAP_SEAMS)


def operation_parts():
    original=parent.operation_source()
    start=original.index('            for row in closed:\n')
    end=original.index('            pool_rows=',start)
    return original,original[start:end]


GLOBAL_CHECKS='''            for row in closed:
                assert len(row['execution']['layers'])==1
                layer=row['execution']['layers'][0];cache=layer['value_cache']
                assert layer['index']==59 and cache['closed'] and cache['shared_host_slots']
                assert cache['puts']==cache['takes']==32 and cache['lookahead_root_reads']==0
                assert cache['retained_host_leases']==0 and not cache['lossless_GPU_MLP']
                assert cache['GPU_MLP_encoded_remaining_bytes']==cache['GPU_MLP_encoded_remaining_blocks']==0
                assert layer['actual_high_only_PDS_backend']=='sft_single_BF16_high_PDS'
                assert layer['finished_FP32_pending_is_None']
                assert layer['finished_FP32_pending_bytes_released']==totals[row['document']%2]*4*512*4*2
                statistics=layer['global_statistics']
                assert statistics[0]['stored']==statistics[0]['consumed']==0
                planes=_shared.packing.global_layer.current.ownership.planes(totals[row['document']%2])
                assert statistics[1]['stored']==statistics[1]['consumed']==planes*4
                assert statistics[1]['warm_duplicates']==0
'''
OPERATION_SEAMS=[
    ("schema='large_sft_shared_local_stage_rolling_bytes_v1'",
     "schema='large_sft_shared_global59_rolling_bytes_v1'",1),
    ('_shared.Stage(torch,policy,(0,1,2),native,total,',
     '_shared.Stage(torch,policy,(59,),native,total,',1),
    ('GPU_MLP=(1,)','GPU_MLP=()',1),
    ('{False:position}','{True:position}',2),
    ('{False:positions[0]}','{True:positions[0]}',1),
    ("'sliding_attention')","'full_attention')",1),
    ("scope['weights'].binding(owner,[0,1,2],4*2**30,enabled=True)",
     "scope['weights'].binding(owner,[59],4*2**30,enabled=True)",1),
    ('len(checks)==36','len(checks)==6',1),
    ('logical_document_fixture_indices=[2,1,2]',
     "logical_document_fixture_indices=[2,1,2],control_attention='screened_single_BF16_global_products'",1),
]


def operation_source():
    original,removed=operation_parts()
    source=shared.local.replace(original,OPERATION_SEAMS)
    assert source.count(removed)==1
    source=source.replace(removed,GLOBAL_CHECKS,1)
    assert source.replace(GLOBAL_CHECKS,removed,1)==shared.local.replace(original,OPERATION_SEAMS)
    return source


_operation={**parent.two_documents.__globals__,'_shared':shared,'__doc__':__doc__}
exec(compile(operation_source(),__file__+':shared_global_rolling_controls','exec'),_operation)
two_documents=_operation['two_documents']


def probe_run(plan,output):
    namespace={**vars(parent),'_two_documents':two_documents,'__doc__':__doc__}
    exec(compile(source(),__file__+':canonical_global59_bootstrap','exec'),namespace)
    return namespace['run'](plan,output)


_stage=SimpleNamespace(**{**vars(parent._stage),'source':source,'two_documents':two_documents,
    'run':probe_run,'__file__':__file__,'__doc__':__doc__})
_run=FunctionType(parent._run.__code__,{**parent._run.__globals__,'stage':_stage},'run')


def run(plan,output):return _run(plan,output,'stage')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--plan',type=Path,required=True);parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args();run(parent.parent.canonical.pipeline.parent.local.base.read(args.plan),args.output)
