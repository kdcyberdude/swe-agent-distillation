"""Bounded cached31 SFT pilot with screened single-BF16 global products.

Keep the native local kernels, six-document objective, query256 accumulation,
clip1 and BF16 AdamW. Changed arithmetic needs fresh matched held-out quality;
original norm/loss trajectory failures remain diagnostics under user policy.
"""
import argparse
import os
from pathlib import Path
import sys
from types import FunctionType,SimpleNamespace

try:
    from . import large_sft_cached31_service_profile as parent
    from . import large_sft_single_bf16_token_frame as attention
except ImportError:
    import large_sft_cached31_service_profile as parent
    import large_sft_single_bf16_token_frame as attention

base=parent.base


class Stage(parent.Stage):
    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs);self.replace_global_frames()

    def replace_global_frames(self):
        for layer in self.layers:
            if layer.index%6!=5:continue
            # The original Stream closures dereference layer.frame/core, as
            # reset already does. Keep parameters, caches and local layers.
            layer.core,layer.frame=attention.provider(layer,self.torch,layer.total,layer.values.device)
            layer.frame.single_BF16_global_products=True

    def reset(self,*args):
        result=super().reset(*args);self.replace_global_frames();return result

    def finish(self):
        result=super().finish();indices=[]
        for layer in self.layers:
            if layer.index%6!=5:continue
            assert layer.frame.single_BF16_global_products is True
            indices.append(layer.index)
        return {**result,'single_BF16_global_product_layers':indices}


_layers=SimpleNamespace(**{**vars(parent._layers),'Stage':Stage})
_worker=FunctionType(parent._worker.__code__,{**parent._worker.__globals__,'layers':_layers},'rank_main')


def rank_main(plan,output):
    with parent.setup_worker.cache.binding() as proof:_worker(plan,output)
    path=output/f"rank{int(os.environ['LOCAL_RANK'])}.result.json"
    result=base.read(path);result['immutable_setup_cache']=proof;base.write(path,result)


def validate_plan(plan):
    checked=parent.validate_plan(plan)
    for key in ('single_product_standalone_admission','single_product_token_frame_admission'):
        record=plan[key];assert base.sha(record['path'])==record['sha256']
        admission=base.read(record['path']);assert admission['admitted']
        assert admission['original_FP64_semantic_outlier_policy_unchanged']
        if key=='single_product_token_frame_admission':
            assert admission['both_architectures_full_bytes_FP64_groups0_and3_zero_tail_passed']
            for name,digest in admission['source_sha256'].items():assert plan['source_sha256'][name]==digest
    assert plan['single_BF16_global_products'] is True
    return checked


_main=FunctionType(parent._main.__code__,{**parent._main.__globals__,'rank_main':rank_main,
    'validate_plan':validate_plan,'__file__':__file__},'main')
main=parent.observer.parent.parent.parent.launch.normalized_main(_main,__file__)


def readout(directory):
    job=base.read(directory/'job.json');plan=base.read(job['command'][job['command'].index('--plan')+1])
    validate_plan(plan);report=parent.readout(directory);count=0
    for rank in range(6):
        result=base.read(directory/f'worker/rank{rank}.result.json')
        _,first,last=next(row for row in plan['token_stages'] if row[0]==rank)
        expected=[index for index in range(first,last) if index%6==5]
        for row in result['rows']:
            for document in row['documents']:
                assert document['execution']['single_BF16_global_product_layers']==expected
                count+=len(expected)
    assert count==180
    return {**report,'schema':'large_sft_single_BF16_global_pipeline_pilot_readout_v1',
        'single_BF16_global_product_scopes_checked':count,'scope':__doc__,
        'numerical_qualified':False,'training_quality_qualified':False,'MFU_qualified':False}


if __name__=='__main__':
    if '--job-directory' in sys.argv:
        parser=argparse.ArgumentParser(description=__doc__)
        parser.add_argument('--job-directory',type=Path,required=True);parser.add_argument('--output',type=Path,required=True)
        args=parser.parse_args();base.write(args.output,readout(args.job_directory.absolute()))
    else:main()
