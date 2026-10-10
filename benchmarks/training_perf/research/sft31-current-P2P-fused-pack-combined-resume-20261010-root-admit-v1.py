"""Admit one reviewed combined Adam1; no queue dispatch or GPU action."""
from datetime import datetime, timezone
import hashlib
import importlib.util
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
PREFIX = 'sft31-current-P2P-fused-pack-combined-resume-20261010-'


def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def pin(path):
    path = Path(path).resolve()
    raw = path.read_bytes()
    return dict(path=str(path), bytes=len(raw), sha256=hashlib.sha256(raw).hexdigest())


def main():
    worker = load(HERE / (PREFIX + 'worker-v1.py'), 'root_combined_Adam1_admission')
    independent_path = HERE / (PREFIX + 'independent-review-v1.json')
    independent = worker.read(independent_path)
    worker.require(independent['source_review_passed'] and not independent['blockers'],
                   'Independent exact-source review required')
    reviewed = independent['reviewed_source_sha256']
    for name, digest in reviewed.items():
        worker.require(worker.sha(name) == digest, 'Changed reviewed combined source')
    review_path = HERE / (PREFIX + 'root-source-review-v1.json')
    review = dict(schema='root_combined_P2P_fused_pack_Adam1_source_review_v1',
                  utc=datetime.now(timezone.utc).isoformat(), source_review_passed=True,
                  all_qualification_held=True, reviewed_source_sha256=reviewed,
                  independent_review=pin(independent_path), admission_helper=pin(Path(__file__)),
                  decision='One original warm/reset/batch0/genuineAdam1 combined integration: all-rank storage/ordering/fill/count/finite closure before any sustained or quality promotion.',
                  checks=independent['checks'], framework_imports=0, GPU_calls=0)
    worker.write(review_path, review)
    prep = worker.read(worker.PREP)
    root_ref = {**pin(review_path), 'source_review_passed': True, 'all_qualification_held': True,
                'reviewed_source_sha256': reviewed}
    admitted = {**prep, 'default_off': False, 'dispatch_allowed': True,
                'hold_reason': 'Reviewed bounded combined integration only; every qualification remains held.',
                'fused_attention': {**prep['fused_attention'], 'root_admitted': True, 'source_review_passed': True},
                'two_buffer_prefetch': {**prep['two_buffer_prefetch'], 'root_admitted': True, 'source_review_passed': True},
                'root_source_admission': root_ref,
                'source_sha256': {**prep['source_sha256'], str(worker.PREP): worker.sha(worker.PREP),
                                  str(review_path): worker.sha(review_path)}}
    worker.write(worker.AP, admitted)
    checked = worker.admission(worker.AP)
    manifest = {**prep['future_queue_schema'],
                'source_sha256': {**checked['source_sha256'], str(worker.AP): worker.sha(worker.AP)}}
    queue = load(worker.ROOT / 'benchmarks/training_perf/gpu_queue.py', 'root_combined_queue_validate')
    queue.validate(manifest)
    manifest_path = HERE / (PREFIX + 'queue-manifest-v1.json')
    worker.write(manifest_path, manifest)
    receipt = dict(schema='root_combined_P2P_fused_pack_actual_CPU_admission_v1',
                   utc=datetime.now(timezone.utc).isoformat(), passed=True, PREP=pin(worker.PREP),
                   AP=pin(worker.AP), MF=pin(manifest_path), review=pin(review_path),
                   source_files=len(checked['source_sha256']), GPU_calls=0, framework_imports=0,
                   qualification='ALL_HELD')
    worker.write(HERE / (PREFIX + 'root-actual-admission-v1.json'), receipt)
    print(json.dumps(receipt))


if __name__ == '__main__':
    main()
