"""Local queue entry for one frozen original-QAT operation screen."""
import argparse
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[2]
ART=Path('/alex/gemma_swe_artifacts/adk_inference_20m_20261016')
GPU_UUID='GPU-5e863c21-e0f3-44d3-5f6e-806a9e1efb67'


def main():
    p=argparse.ArgumentParser();p.add_argument('--spec',type=Path,required=True)
    p.add_argument('--spec-sha256',required=True);p.add_argument('--check',action='store_true')
    args=p.parse_args();path=args.spec.resolve()
    if not path.is_relative_to(ART) or hashlib.sha256(path.read_bytes()).hexdigest()!=args.spec_sha256:
        raise ValueError('frozen QAT artifact spec required')
    spec=json.loads(path.read_text());controller=path.parent/'outer.py'
    if hashlib.sha256(controller.read_bytes()).hexdigest()!=spec['source_sha256'][str(controller)]:
        raise ValueError('private QAT controller changed')
    sys.path.insert(0,str(path.parent))
    source=importlib.util.spec_from_file_location('admitted_qat_screen',controller)
    module=importlib.util.module_from_spec(source);source.loader.exec_module(module)
    checked=module.validate(path,args.spec_sha256)
    if args.check:
        assert all(n not in sys.modules for n in ('torch','mirage','vllm'))
        print(json.dumps({'passed':True,'source_pins':len(checked['source_sha256']),
                          'GPU_calls':0,'model_imports':0,'queue_admission':False}))
        return
    jobdir=ROOT/'benchmarks/results/training_perf/gpu_queue/jobs'/checked['queue_label']
    job=json.loads((jobdir/'job.json').read_text())
    if job['label']!=checked['queue_label'] or job['gpus']!=[1] or os.environ.get('CUDA_VISIBLE_DEVICES')!=GPU_UUID or Path(os.environ.get('TMPDIR','')).resolve()!=(jobdir/'tmp').resolve():
        raise PermissionError('primary GPU1 queue dispatch required')
    os.environ['ADK_MPK_ADMITTED']=checked['queue_label']
    module.run(path,args.spec_sha256)


if __name__=='__main__':main()
