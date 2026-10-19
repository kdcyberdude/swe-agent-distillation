"""Repeat bounded six-document decoder gates with shape-only warm packing."""
import argparse
import json
from pathlib import Path
from types import FunctionType,SimpleNamespace

try:
    from . import large_sft_bounded_mixed_probe as parent
    from . import large_sft_dynamic_capacity_stage as candidate
except ImportError:
    import large_sft_bounded_mixed_probe as parent
    import large_sft_dynamic_capacity_stage as candidate

sha=parent.sha
mixed=SimpleNamespace(**{**vars(parent.mixed),'Stage':candidate.Stage})
source=parent.source
_memory=parent._memory
mixed_documents=FunctionType(parent.mixed_documents.__code__,{**parent.mixed_documents.__globals__,'mixed':mixed},'mixed_documents')
probe_run=FunctionType(parent.probe_run.__code__,{**parent.probe_run.__globals__,'two_documents':mixed_documents},'probe_run')
_stage=SimpleNamespace(**{**vars(parent._stage),'two_documents':mixed_documents,'run':probe_run,'__file__':__file__,'__doc__':__doc__})
_run=FunctionType(parent._run.__code__,{**parent._run.__globals__,'stage':_stage},'run')


def validate_plan(plan):
    parent.validate_plan(plan)
    assert plan['runtime_capacity_codec'] is True
    reference=plan['bounded_codec_admission'];proof=json.loads(Path(reference['path']).read_text())
    assert proof['all6_runtime_capacity_shape_only_compilation_verified'] and proof['compile_only_warmup_preserves_native_records']
    path=str(Path(candidate.cache.bounded.__file__).resolve())
    assert plan['source_sha256'][path]==proof['source_sha256'][path]==sha(path)
    return plan


def check_result(report):
    proof=parent.check_result(report);counts={}
    for attempt in report['attempts']:
        number=attempt['attempt'];values=[]
        for document in attempt['documents']:
            layer=next(v for v in document['execution']['layers'] if v['index']==6)
            count=layer['value_cache']['dynamic_capacity_pack_variants']
            assert type(count) is int and 1<=count<=7
            assert layer['value_cache']['dynamic_capacity_loaded_pack_variants']==count
            if number:assert count==7,'Measured decoder compiled an un-warmed geometry'
            values.append(count)
        assert len(values)==6 and values[-1]==7
        counts[str(number)]=values
    return {**proof,'warm_and_measured_pack_variant_counts':counts,'exactly7_shapes_warm_and_stable_measured':True}


def run(plan,output):
    _run(validate_plan(plan),output,'stage')
    path=output/'result.json';report=json.loads(path.read_text())
    report.update(schema='large_sft_dynamic_capacity_mixed_six_document_v1',fullmodel_performance_qualified=False,scope=__doc__)
    try:report['bounded_codec_proof']=check_result(report)
    except BaseException as error:
        report.update(passed=False,bounded_codec_error=dict(type=type(error).__name__,message=str(error)))
        path.write_text(json.dumps(report,indent=2,allow_nan=False)+'\n');raise
    path.write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--plan',type=Path,required=True);parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args();run(json.loads(args.plan.read_text()),args.output)
