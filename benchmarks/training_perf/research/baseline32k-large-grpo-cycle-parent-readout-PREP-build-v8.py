"""Held CPU CURRENT readout for actual earned seed5 and failed GPU2 observer."""
import argparse
import hashlib
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
PARENT = ROOT / 'benchmarks/results/training_perf/gpu_queue/jobs/baseline32k-large-grpo-TRAIN8-collection-v8'


def sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', action='store_true'); args = parser.parse_args()
    if not args.run:
        print('{"default_off":true,"earned_seed5_required":true,"failed_GPU2_bandwidth":null,"GPU_framework_calls":0}')
    else:
        job_path = PARENT / 'job.json'; job = json.loads(job_path.read_text())
        assert job['gpus'] == list(range(6)) and job['cpu_threads'] == 26 and job['max_ram_gib'] == 152
        assert job['timeout_seconds'] == 3600 and job['diagnostic_timing'] is True
        for path, digest in job['source_sha256'].items(): assert sha(path) == digest
        reader = HERE / 'baseline32k-large-grpo-cycle-parent-readout-v8.py'
        failure = HERE / 'baseline32k-large-grpo-cycle-collection-v8-failure-audit-v1.json'
        proof = json.loads(failure.read_text())
        assert sha(failure) == 'e0e0e4354435fc0f2612e2288a1d65a47186455805cbde6a7bd58d5f615c4301'
        assert proof['actual_parent'] == str(PARENT) and proof['queue']['exit_code'] == 1
        outputs = {}
        for mode in ('audit', 'chunk', 'join'):
            old = HERE / ('baseline32k-large-grpo-cycle-parent-readout-' + mode + '-PREP-v7.json')
            value = json.loads(old.read_text())
            assert value['epoch_index'] == 2 and value['actual_parent_JOB'] == str(PARENT)
            sources = {**value['source_sha256'], str(old): sha(old), str(reader): sha(reader),
                str(failure): sha(failure), str(Path(__file__).resolve()): sha(__file__)}
            value.update(reader=dict(path=str(reader), sha256=sha(reader)),
                default_off=True, dispatch_admitted=False,
                command=['/usr/bin/python3', str(reader), '--run', '--mode', mode, '--epoch', '2',
                    '--plan', '{root_actual_earned_CPU_AP}', '--output', '{root_actual_append_only_CPU_output}'],
                failed_counter_exception=dict(parent_exit_code=1, GPU2_bandwidth=None,
                    all6_bandwidth=None, failure_audit=dict(path=str(failure), sha256=sha(failure)),
                    original_rollout_and_CURRENT_source_owner_q_gates_unchanged=True,
                    outer_success_or_fullcycle_promotion=False), source_sha256=dict(sorted(sources.items())))
            output = HERE / ('baseline32k-large-grpo-cycle-parent-readout-' + mode + '-PREP-v8.json')
            with output.open('x') as stream: json.dump(value, stream, indent=2, allow_nan=False); stream.write('\n')
            outputs[mode] = dict(path=str(output), sha256=sha(output))
        print(json.dumps(dict(default_off=True, held_CPU_preparations=outputs,
            actual_original_seed5_required=True, actual_GPU2_counter_failure_retained=True,
            GPU_framework_calls=0, complete_cycle_qualification=False)))
