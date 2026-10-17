"""Standalone native VJP on actual rejected pipeline layer21/27 operands.

Keep the exact candidate correspondence and token replay byte checks. This
diagnostic does not alter or admit the failed full-model numerical gates.
"""
import argparse
import builtins
from pathlib import Path
from types import FunctionType,SimpleNamespace

try:
    from . import large_sft_actual_local_layer_diagnostic as diagnostic
except ImportError:
    import large_sft_actual_local_layer_diagnostic as diagnostic

actual=diagnostic.parent
base=actual.base


def verify_case(plan):
    reference=plan['actual_native_case'];assert base.sha(reference['path'])==reference['sha256']
    data=actual.case(plan)
    assert data['schema']=='large_sft_actual_pipeline_local_case_v1'
    assert data['layer']==plan['layer_index'] and data['layer'] in (21,27)
    assert data['document']==2 and data['total_tokens']==32212 and plan['physical_gpu']==3
    assert data['checkpoint_identity']==plan['checkpoint_identity']
    assert data['initial_adapter_sha256']=='048a222b1920eb22a0d468baff7555a61acd1a46b67aba97bf82df6ef4dad5f8'
    assert 'native_control_result' not in plan
    for record in [*data['tensors'].values(),data['native_parameter_gradients'],data['pipeline_capture_readout']]:
        assert base.sha(record['path'])==record['sha256']
    readout=base.read(data['pipeline_capture_readout']['path'])
    assert readout['all6_capture_scopes_complete_and_restored']
    assert readout['all6_raw_gradients_and_failed_gate_exact_old_v7']


def compile_probe(source,filename,mode):
    def final(source,filename,mode):
        source=actual.canonical.parent.layers.stage.fast.local.attention.replace(source,[
            ('assert card in (2,5)','assert card==3',1),
        ])
        return builtins.compile(source,filename,mode)
    compiler=FunctionType(diagnostic.compile_diagnostic.__code__,{**vars(diagnostic),
        'builtins':SimpleNamespace(compile=final)},'compile_diagnostic')
    return compiler(source,filename,mode)


def run(plan,output):
    import os
    assert os.environ.get('CUBLAS_WORKSPACE_CONFIG')==':4096:8'
    namespace=SimpleNamespace(**{**vars(actual),'verify_case':verify_case})
    selected=FunctionType(diagnostic.run.__code__,{**vars(diagnostic),'parent':namespace,
        'compile_diagnostic':compile_probe,'__doc__':__doc__},'run')
    try:return selected(plan,output)
    finally:
        path=output/'result.json'
        if path.exists():
            report=base.read(path)
            report.update(schema='large_sft_actual_pipeline_local_probe_v1',
                actual_pipeline_case=plan['actual_native_case'],diagnostic_only=True,admitted=False,
                scope='Standalone native full decoder versus actual pipeline gX/LoRA on the SAME candidate root/incoming and physical GPU3. All original correspondence/token byte gates retained; no full-model gate or performance admission changes.')
            base.write(path,report)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--plan',type=Path,required=True);parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args();run(base.read(args.plan),args.output)
