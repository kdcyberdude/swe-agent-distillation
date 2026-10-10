"""Issue fresh full-six capture authority and run the frozen source admission."""
import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import subprocess

ROOT = Path('/home/kd/Desktop/proj/gemma_swe')
H = ROOT/'benchmarks/training_perf/research'
P = 'sft31-placement-replay-numerical-root-resume-20261011-'
Q = 'sft31-placement-replay-numerical-root-dispatch-prep-resume-20261011-'


def main():
    parser = argparse.ArgumentParser(); parser.add_argument('--arm', required=True, choices=('control', 'candidate'))
    arm = parser.parse_args().arm
    assert os.sched_getaffinity(0) == {47} and os.environ['CUDA_VISIBLE_DEVICES'] == ''
    def ref(path):
        raw = path.read_bytes()
        return dict(path=str(path), bytes=len(raw), sha256=hashlib.sha256(raw).hexdigest())
    def write(path, value):
        with path.open('x') as f: json.dump(value, f, indent=2); f.write('\n')
        path.chmod(0o444)
        return ref(path)
    prep_path = H/(Q+'preparation-v1.json')
    assert ref(prep_path)['sha256'] == '329115005a877108b4076c266892bd859d0abc8a6894654c41329ca47f2b359c'
    prep = json.loads(prep_path.read_bytes())
    checked = json.loads((H/(P+'source-verification-v3.json')).read_bytes())
    assert checked['root_complete_source_rehash_passed'] and checked['source_preparation_SHA256'] == ref(prep_path)['sha256']
    status = json.loads(subprocess.check_output(['/usr/bin/python3', str(ROOT/'benchmarks/training_perf/gpu_queue.py'), 'status']))
    assert status['sensing_error'] is None and not status['running'] and not status['pending'] and not status['orphaned_jobs']
    assert all(status['availability'][str(i)][0] == 'free' for i in range(6))
    ap = prep['arms'][arm]['AP']; assert ref(Path(ap['path'])) == ap
    earned = json.loads(Path(ap['path']).read_bytes())
    authority = dict(schema='sft31_root_numerical_capture_current_authority_v1', passed=True,
        GPU_UUIDs=earned['GPU_UUIDs'], GPUs=list(range(6)), exclusive_six_GPU=True,
        no_competing_GPU_work=True, unresolved_ownership=False, CPU_threads=24, worker_threads=4,
        checkpoint_identity=earned['checkpoint_identity'], boot_id=Path('/proc/sys/kernel/random/boot_id').read_text().strip(),
        created_utc=datetime.now(timezone.utc).isoformat(), actual_owner_and_lease_snapshot=status,
        scope='Fresh availability; native controller must acquire original exclusive leases before child work')
    authority_ref = write(H/(P+'authority-'+arm+'-v1.json'), authority)
    inputs = dict(schema='sft31_root_numerical_dispatch_inputs_v1', arm=arm, refs=dict(
        root_source_review=ref(H/'sft31-placement-replay-numerical-root-independent-resume-20261011-review-v1.json'),
        root_cost=ref(H/(P+'cost-v1.json')), current_authority=authority_ref))
    input_path = H/(Q+'root-inputs-'+arm+'-v1.json'); write(input_path, inputs)
    argv = prep['future_assembly_commands'][arm]
    assert argv[-1] == str(input_path)
    subprocess.run(argv, check=True, timeout=45)
    print(json.dumps(dict(arm=arm, source_admission_complete=True, queue_dispatch=False,
        manifest=str(H/(Q+'queue-manifest-'+arm+'-v1.json')))))


if __name__ == '__main__': main()
