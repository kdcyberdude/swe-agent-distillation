"""Held append-only pad32 shape ablation; original sources/inputs preserved."""
import argparse
import ast
import copy
from pathlib import Path
worker=__import__('baseline32k-small-sft-fa4-pad32-worker-v1')
controller=__import__('baseline32k-small-sft-fa4-pad32-controller-v1')
HERE=worker.HERE
PROOF=HERE/(worker.PREFIX+'CPUproof-v1.json')
def sources():
    pending=[worker.ENTRY,Path(controller.__file__).resolve(),Path(__file__).resolve(),HERE/(worker.PREFIX+'CPUproof-v1.py')];seen=set()
    while pending:
        path=pending.pop()
        if path in seen:continue
        seen.add(path)
        for n in ast.walk(ast.parse(path.read_text())):
            if isinstance(n,ast.Call) and isinstance(n.func,ast.Name) and n.func.id=='__import__' and n.args:
                name=n.args[0]
                if isinstance(name,ast.Constant) and isinstance(name.value,str):
                    target=HERE/(name.value+'.py')
                    if target.is_file():pending.append(target.resolve())
    return {str(p):worker.sha(p) for p in seen}
def build():
    plan=copy.deepcopy(worker.read(worker.base.PREP))
    audit=HERE/'baseline32k-fa4-sm120-backward-failure-independent-review-v1.json'
    plan.update(schema='current32K_local_FA4_future_pad32_PREP_v1',job_label='baseline32k-small-SFT-FA4-future-pad32-SM120-v1',
        policy=worker.operation.POLICY,decision='Does12future zero padding remove gross private32tile backward errors on unchanged earned inputs? Originalprefix FW/VJP and all12new gradient rows checked; no tolerance/performance/training promotion.',
        padding=dict(original_tokens=32212,physical_tokens=32224,new_future_zero_rows=12,causal_alignment_offset=0,
            original_native_and_FP32_unpadded=True,new_dQ_dK_dV_rows_exact_zero_required=True,padding_useful_FLOPs=0),
        control_failure=dict(audit_path=str(audit),audit_sha256=worker.sha(audit)))
    plan['source_sha256'].update(sources());plan['source_sha256'][str(audit)]=worker.sha(audit)
    return plan
if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--prepare',action='store_true')
    if parser.parse_args().prepare:worker.write(worker.PREP,build())
    else:print('{"default_off":true,"framework_imports":0,"GPU_calls":0}')
