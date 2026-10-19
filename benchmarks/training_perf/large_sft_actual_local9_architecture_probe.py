"""Actual native layer9 decoder diagnostics on the4090 and5090.

Keep the original native bridge rejection and every token byte assertion.
"""
import argparse
import builtins
import inspect
from pathlib import Path
from types import FunctionType,SimpleNamespace

try:
    from . import large_sft_actual_local_layer_diagnostic as parent
except ImportError:
    import large_sft_actual_local_layer_diagnostic as parent

actual=parent.parent
replace=actual.canonical.parent.layers.stage.fast.local.attention.replace
_scope=dict(vars(actual))
exec(builtins.compile(replace(inspect.getsource(actual.verify_case),[
    ("data['layer'] in (21,27)","data['layer']==9",1),
    ("plan['physical_gpu']==2","plan['physical_gpu'] in (0,2)",1),
]),__file__+':actual_layer9_case','exec'),_scope)
verify_case=_scope['verify_case']


def compile_architecture(source,filename,mode):
    def final(source,filename,mode):
        source=replace(source,[
            ('assert card in (2,5)','assert card in (0,2)',1),
            ('cap=(28 if card==5 else 23)','cap=(28 if card==0 else 23)',1),
        ])
        return builtins.compile(source,filename,mode)
    compiler=FunctionType(parent.compile_diagnostic.__code__,{**vars(parent),
        'builtins':SimpleNamespace(compile=final)},'compile_diagnostic')
    return compiler(source,filename,mode)


def run(plan,output):
    import os
    assert os.environ.get('CUBLAS_WORKSPACE_CONFIG')==':4096:8'
    namespace=SimpleNamespace(**{**vars(actual),'verify_case':verify_case})
    selected=FunctionType(parent.run.__code__,{**vars(parent),'parent':namespace,
        'compile_diagnostic':compile_architecture,'__doc__':__doc__},'run')
    try:return selected(plan,output)
    finally:
        path=output/'result.json'
        if path.exists():
            report=actual.base.read(path)
            report.update(schema='large_sft_actual_local9_architecture_probe_v1',
                actual_native_case=plan['actual_native_case'],executed_layer=9,
                native_capture_physical_GPU=2,BLAS_workspace=':4096:8')
            actual.base.write(path,report)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--plan',type=Path,required=True);parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args();run(actual.base.read(args.plan),args.output)
