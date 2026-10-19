"""Two-pass six-document decoder proof for deferred lossless MLP checks.

Reuse original independent controls and every packet/LoRA/lifetime gate. The
first pass learns native capacities; the second must check one bounded group
per document before decode and release every flag. Codec GPU admission first.
"""
import argparse
import json
from pathlib import Path
from types import FunctionType,SimpleNamespace

try:
    from . import large_sft_mixed_six_document_probe as parent
    from . import large_sft_bounded_mixed_stage as candidate
except ImportError:
    import large_sft_mixed_six_document_probe as parent
    import large_sft_bounded_mixed_stage as candidate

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
    reference=plan['bounded_codec_admission'];assert sha(reference['path'])==reference['sha256']
    proof=json.loads(Path(reference['path']).read_text())
    assert proof['admitted'] and proof['all6_actual_records_and_all_bits_exact'] and proof['all6_overflows_rejected_and_canaries_intact']
    for module in (candidate.cache.bounded,candidate.cache.bounded.native):
        path=str(Path(module.__file__).resolve())
        assert plan['source_sha256'][path]==proof['source_sha256'][path]==sha(path)
    return plan


def check_result(report):
    assert len(report['attempts'])==2
    controls={}
    for attempt in report['attempts']:
        number=attempt['attempt'];assert number in (0,1)
        for document in attempt['documents']:
            doc=document['document'];layers=document['execution']['layers'];assert [v['index'] for v in layers]==[4,5,6]
            for layer in layers:
                cache=layer['value_cache']
                if layer['index']!=6:
                    assert 'bounded_lossless_codec' not in cache
                    continue
                proof=cache['bounded_lossless_codec']
                assert proof==dict(native_warm_learning=number==0,record_encodes=32,record_decodes=32,
                    overflow_checks=number,passed_before_first_decode=number==1,all_groups_and_flags_released=True)
                capacity=cache['warm_record_capacities'];assert set(capacity)=={str(s) for s in range(0,32212,1024)}
                if number==0:controls[doc]=capacity
                else:assert capacity==controls[doc]
    assert set(controls)==set(range(6))
    return dict(native_warm_capacity_documents=6,bounded_checked_groups=6,bounded_records_exact=192,
        all_flags_released=True,original_packet_and_LoRA_gates_unchanged=True)


def run(plan,output):
    _run(validate_plan(plan),output,'stage')
    path=output/'result.json';report=json.loads(path.read_text())
    report.update(schema='large_sft_bounded_lossless_mixed_six_document_v1',fullmodel_performance_qualified=False,scope=__doc__)
    try:report['bounded_codec_proof']=check_result(report)
    except BaseException as error:
        report.update(passed=False,bounded_codec_error=dict(type=type(error).__name__,message=str(error)))
        path.write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
        raise
    path.write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--plan',type=Path,required=True);parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args();run(json.loads(args.plan.read_text()),args.output)
