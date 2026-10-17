"""Bounded cached31 pilot removing unused persistent low-plane storage.

Keep the screened single-BF16 global arithmetic and every objective/update
and resource check. Require both corrected operation proofs and the base
candidate's fresh native held-out endpoint before model admission.
"""
import argparse
import inspect
from pathlib import Path
import sys
from types import FunctionType,SimpleNamespace

try:
    from . import large_sft_single_bf16_pipeline as parent
    from . import large_sft_single_bf16_high_frame as attention
except ImportError:
    import large_sft_single_bf16_pipeline as parent
    import large_sft_single_bf16_high_frame as attention

base=parent.base
_replace=FunctionType(parent.Stage.replace_global_frames.__code__,
    {**parent.Stage.replace_global_frames.__globals__,'attention':attention},'replace_global_frames')


class Stage(parent.Stage):
    def replace_global_frames(self):
        _replace(self)
        for layer in self.layers:
            if layer.index%6!=5:continue
            backend=inspect.getclosurevars(layer.frame.backward_operation.__globals__['_joint']).nonlocals['backend']
            assert backend.__name__=='sft_single_BF16_high_PDS','Actual high-only CUDA backend required'
            layer.frame.high_only_PDS_backend=backend.__name__

    def finish(self):
        result=super().finish()
        witnesses={str(layer.index):layer.frame.high_only_PDS_backend
            for layer in self.layers if layer.index%6==5}
        return {**result,'high_only_PDS_backends':witnesses}


_layers=SimpleNamespace(**{**vars(parent._layers),'Stage':Stage})
_worker=FunctionType(parent._worker.__code__,{**parent._worker.__globals__,'layers':_layers},'rank_main')
rank_main=FunctionType(parent.rank_main.__code__,{**parent.rank_main.__globals__,'_worker':_worker},'rank_main')


def validate_plan(plan):
    checked=parent.validate_plan(plan)
    record=plan['high_only_PDS_operation_admission'];assert base.sha(record['path'])==record['sha256']
    admission=base.read(record['path'])
    assert admission['admitted'] and admission['both_architectures_full_bytes_FP64_groups0_and3_zero_tail_passed']
    assert admission['original_FP64_semantic_outlier_policy_unchanged']
    for name,digest in admission['source_sha256'].items():assert plan['source_sha256'][name]==digest
    record=plan['base_single_product_heldout_screen'];assert base.sha(record['path'])==record['sha256']
    quality=base.read(record['path']);assert quality['early_endpoint_passed'] and quality['heldout']['passed']
    return checked


_main=FunctionType(parent._main.__code__,{**parent._main.__globals__,'rank_main':rank_main,
    'validate_plan':validate_plan,'__file__':__file__},'main')
main=parent.parent.observer.parent.parent.parent.launch.normalized_main(_main,__file__)


def readout(directory):
    job=base.read(directory/'job.json');plan=base.read(job['command'][job['command'].index('--plan')+1])
    validate_plan(plan);report=parent.readout(directory);count=0
    for rank in range(6):
        result=base.read(directory/f'worker/rank{rank}.result.json')
        _,first,last=next(row for row in plan['token_stages'] if row[0]==rank)
        expected={str(index):'sft_single_BF16_high_PDS' for index in range(first,last) if index%6==5}
        for row in result['rows']:
            for document in row['documents']:
                assert document['execution']['high_only_PDS_backends']==expected;count+=len(expected)
    assert count==180
    return {**report,'schema':'large_sft_single_BF16_high_PDS_pipeline_pilot_readout_v1',
        'actual_high_only_PDS_backend_scopes_checked':count,'scope':__doc__,
        'numerical_qualified':False,'training_quality_qualified':False,'MFU_qualified':False}


if __name__=='__main__':
    if '--job-directory' in sys.argv:
        parser=argparse.ArgumentParser(description=__doc__)
        parser.add_argument('--job-directory',type=Path,required=True);parser.add_argument('--output',type=Path,required=True)
        args=parser.parse_args();base.write(args.output,readout(args.job_directory.absolute()))
    else:main()
