"""Build default-off metadata mapping; cannot mint admission or verify source archives."""
import argparse
import hashlib
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
PREFIX = 'e2b-astra-gpu-gradient-validation-resume-20261011'
JOB = ROOT / 'benchmarks/results/training_perf/gpu_queue/jobs/e2b_astra_gradient_validation_48_resume_20261011_v1'


class Reads:
    def __init__(self):
        self.bytes = 0
        self.inventory = []

    def json(self, path):
        path = Path(path)
        assert path.suffix == '.json'
        before = path.stat()
        self.bytes += before.st_size
        assert self.bytes <= 64*2**20
        raw = path.read_bytes()
        after = path.stat()
        assert (before.st_dev,before.st_ino,before.st_size,before.st_mtime_ns,before.st_ctime_ns) == (after.st_dev,after.st_ino,after.st_size,after.st_mtime_ns,after.st_ctime_ns)
        self.inventory.append(dict(path=str(path),bytes=len(raw),sha256=hashlib.sha256(raw).hexdigest()))
        return json.loads(raw)


def collect(reads):
    operation_path = HERE / (PREFIX + '-admitted-v1.json')
    operation = reads.json(operation_path)
    worker = JOB / 'worker'
    paths = dict(receipt=JOB/'receipt.json', result=worker/'result.json',controller=worker/'gradient-controller.json',
                 operation_plan=operation_path, fixture=Path(operation['sft_arguments'][operation['sft_arguments'].index('--inputs')+1]),
                 reference_result=Path(operation['gradient_validation']['reference_result']['path']))
    templates = dict(cache='attention-av-cache-runtime-rank{}.json', state='rank{}.training-state.json',
                     gradient='gradient-validation-runtime-rank{}.json',softmax='softmax-forward-runtime-rank{}.json',
                     norm='fused-norm-runtime-rank{}.json',composition='compact-pointer-runtime-rank{}.json')
    paths.update({f'{kind}{rank}':worker/template.format(rank) for kind,template in templates.items() for rank in range(6)})
    values = {name: operation if name == 'operation_plan' else reads.json(path) for name,path in paths.items()}
    pins = {item['path']:item['sha256'] for item in reads.inventory}
    return paths, pins, values


def create_templates(reads, paths, pins):
    gate_path = HERE / (PREFIX+'-root-source-runtime-gate-PENDING-v1.json')
    pending = dict(schema='gradient48_root_source_runtime_gate_PENDING_v1',status='PENDING_ROOT_ACTUAL_ARCHIVE_HASH_AND_RUNTIME_REVIEW',
                   actual_closed_source_archive_verified=False, original_all_six_lease_runtime_verified=False,
                   source_changes_only_declared_gradient_scheduling_and_witnesses=False,
                   root_only_required_work='Hash actual closed archived contents and bind six-rank lease/runtime and exact declared rendered source changes; only root may issue a separate affirmative gate.',
                   job=str(JOB),automatic_promotion=False)
    with gate_path.open('x') as stream:
        json.dump(pending,stream,indent=2,allow_nan=False)
        stream.write('\n')
    gate_raw = gate_path.read_bytes()
    template = reads.json(HERE/(PREFIX+'-reader-PREP-v1.json'))
    template.update(metadata_paths={name:str(path) for name,path in paths.items()},
                    metadata_sha256={str(path):pins[str(path)] for path in paths.values()},
                    root_source_runtime_gate=dict(path=str(gate_path),sha256=hashlib.sha256(gate_raw).hexdigest()))
    assert template['default_off'] is True and template['dispatch_allowed'] is False
    result = dict(status='DEFAULT_OFF_MAPPING_ONLY_ROOT_GATE_PENDING',actual_source_archive_hashed=False,
                  reader_admission_template=template,metadata_bytes_read=reads.bytes,
                  required_root_action='Create separate affirmative source/runtime gate after actual archive review, then bind its path/SHA and explicitly admit the frozen reader; this file is not an AP.',
                  automatic_promotion=False)
    with (HERE/(PREFIX+'-root-reader-prep-v1.json')).open('x') as stream:
        json.dump(result,stream,indent=2,allow_nan=False)
        stream.write('\n')
    return result


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--prepare',action='store_true')
    args=parser.parse_args()
    if not args.prepare:
        print('{"status":"DEFAULT_OFF","AP_minting":false,"archive_access":false}')
        return
    reads=Reads()
    paths,pins,_=collect(reads)
    result=create_templates(reads,paths,pins)
    print(json.dumps(dict(status=result['status'],metadata_bytes_read=reads.bytes)))


if __name__ == '__main__':
    main()
