"""Bounded fresh memory and host-relay packet proofs; no model execution.

Reuse the original two-pass checks and limits. A memory-only canary does not
qualify global decoder arithmetic or full-model fit. Stop on the first failure.
"""
import argparse
import inspect
import json
from pathlib import Path
import signal
import subprocess
import sys
from types import FunctionType

try:
    from . import large_sft_six_document_KV_probe as memory
    from . import large_sft_host_relay_wire_probe as wire
except ImportError:
    import large_sft_six_document_KV_probe as memory
    import large_sft_host_relay_wire_probe as wire

BEFORE="    decoder=read_reference(plan['decoder_admission'])\n    assert decoder['admitted'] and decoder['both_architectures_global59_Y_gX_LoRA_alias_lifetimes_passed']\n"
AFTER="    assert plan['fresh_memory_only'] is True\n    decoder=read_reference(plan['fresh_local_decoder_proof'])\n    assert decoder['complete'] and decoder['passed'] and decoder['decoder_only'] and not decoder['actual_wire_qualified']\n"


def source():
    original=inspect.getsource(memory.validate_plan);assert original.count(BEFORE)==1
    changed=original.replace(BEFORE,AFTER,1);assert changed.replace(AFTER,BEFORE,1)==original
    return changed


scope=dict(vars(memory));exec(compile(source(),__file__+':fresh_memory_only_provenance','exec'),scope)
validate_memory=scope['validate_plan']
run_memory=FunctionType(memory.run.__code__,{**vars(memory),'validate_plan':validate_memory,'__doc__':__doc__},'run')


def read(path):return json.loads(Path(path).read_text())
def write(path,value):Path(path).write_text(json.dumps(value,indent=2,allow_nan=False)+'\n')


def controller(plan,output):
    for path,digest in plan['source_sha256'].items():assert memory.sha(path)==digest,path
    assert plan['worker_seconds']==360
    signal.alarm(360);output.mkdir(parents=True,exist_ok=False)
    report=dict(schema='large_sft_fresh_transport_proof_v1',complete=False,passed=False,children=[],
        source_sha256=plan['source_sha256'],model_admitted=False,MFU_qualified=False,scope=__doc__)
    try:
        for mode,seconds in [('memory',195),('wire',135)]:
            reference=plan[mode+'_plan'];assert memory.sha(reference['path'])==reference['sha256']
            target=output/mode
            completed=subprocess.run([str(Path(sys.executable).parent/'torchrun'),'--standalone','--nnodes=1','--nproc-per-node=6','--max-restarts=0',
                str(Path(__file__).resolve()),'--mode',mode,'--plan',reference['path'],'--output',str(target)],timeout=seconds)
            report['children'].append(dict(mode=mode,exit_code=completed.returncode,path=str(target)));write(output/'result.json',report)
            assert completed.returncode==0,mode+' proof failed; later work not started'
        report.update(complete=True,passed=True)
    except BaseException as error:report['error']=f'{type(error).__name__}: {error}';raise
    finally:signal.alarm(0);write(output/'result.json',report)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--mode',choices=('controller','memory','wire'),default='controller')
    parser.add_argument('--plan',type=Path,required=True);parser.add_argument('--output',type=Path,required=True);args=parser.parse_args()
    plan=read(args.plan)
    (controller if args.mode=='controller' else run_memory if args.mode=='memory' else wire.run)(plan,args.output)
