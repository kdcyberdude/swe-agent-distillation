"""Maintained queue entry for a frozen, bounded native API state controller."""
import argparse
import hashlib
import importlib.util
import json
from pathlib import Path

ROOT=Path(__file__).resolve().parents[2]
ART=Path('/alex/gemma_swe_artifacts/adk_inference_20m_20261016')
REC=ROOT/'benchmarks/inference_records/performance/adk_inference_20m_20261016'


def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--spec',type=Path,required=True);parser.add_argument('--spec-sha256',required=True);parser.add_argument('--output',type=Path,required=True);parser.add_argument('--check',action='store_true')
    args=parser.parse_args();path=args.spec.resolve()
    if not path.is_relative_to(ART) or sha(path)!=args.spec_sha256:raise ValueError('Exact frozen private API state spec required')
    spec=json.loads(path.read_text());label=spec['label']
    if not label.startswith('adk-e2b-native-api-state-20261017-v'):raise ValueError('Only the bounded native API state attempt')
    version=label.rsplit('-v',1)[1]
    if not version.isdecimal() or path.parent!=ART/('e2b_API_state_candidate_v'+version):raise ValueError('Actual attempt bundle differs')
    snapshots=REC/('preparation/mpk_cpu/e2b/api_state_v'+version)/'sources'
    pins=None
    if not args.check:
        job=json.loads((ROOT/'benchmarks/results/training_perf/gpu_queue/jobs'/label/'job.json').read_text())
        pins=job['source_sha256']
    for name in ('run.py','controller.py'):
        frozen=snapshots/name;digest=sha(frozen)
        if sha(path.parent/name)!=digest or pins is not None and pins.get(str(frozen))!=digest:
            raise ValueError('Actual API controller differs from repository-pinned snapshot')
    if args.check:
        print(json.dumps(dict(passed=True,CUDA_calls=0,source_bindings=2,label=label)));return
    loader=importlib.util.spec_from_file_location('bounded_native_api_state',path.parent/'run.py')
    module=importlib.util.module_from_spec(loader);loader.loader.exec_module(module);module.main()


if __name__=='__main__':main()
