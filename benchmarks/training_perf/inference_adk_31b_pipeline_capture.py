"""Extend first-sample capture with unchanged output tensors from all six stages."""
import argparse
import json
from pathlib import Path

import inference_adk_31b_first_sample_capture as base
from inference_adk_request_screen import sha

EXTENSION='inference_31b_pipeline_capture.PipelineCaptureWitness'
CONFIGURE,SCREEN=base.configure,base.screen


def configure(benchmark,spec,cache):
    CONFIGURE(benchmark,spec,cache);normalize=benchmark.normalize
    def configured(config,prepared=None):
        value=normalize(config,prepared);args=value['vllm_extra_args'];index=args.index('--worker-extension-cls')+1
        assert args[index]==base.EXTENSION;args[index]=EXTENSION
        return value
    benchmark.normalize=configured


def screen(selected,config,directory,worker,*,clock,spec):
    result=SCREEN(selected,config,directory,worker,clock=clock,spec=spec)
    rows=json.loads((directory/'first_sample_capture_after.json').read_text())['results']
    assert {r['rank'] for r in rows}==set(range(6))
    assert all(r['pipeline_stage']['counts']==dict(serial_before=6,isolated6=6)
        and r['pipeline_stage']['native_execute_restored'] for r in rows)
    result['scope']+=' Native execute_model outputs are observed on all six PP stages, outside compiled model bodies; first-sample row/position and last-stage pre-head identity require independent CPU comparison.'
    (directory/'summary.json').write_text(json.dumps(result,indent=2)+'\n')
    return result


def run(args,spec):
    module=Path(spec['pipeline_worker_module'])
    if module.parent!=Path(spec['scheduler_module']).parent or sha(module)!=spec['pipeline_worker_module_sha256']:
        raise ValueError('Prepared stage capture module changed')
    before=base.configure,base.screen;base.configure,base.screen=configure,screen
    try:return base.run(args,spec)
    finally:base.configure,base.screen=before


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--spec',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True);args=parser.parse_args()
    run(args,json.loads(args.spec.read_text()))
