"""Held original CPU audit/chunk/join plans for the actual TRAIN8 parent job.

No actual unfinished phase outcome or future CURRENT object is read or admitted.
"""
import hashlib
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
PARENT = ROOT / 'benchmarks/results/training_perf/gpu_queue/jobs/baseline32k-large-grpo-TRAIN8-collection-v4'


def sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def main():
    reader = HERE / 'baseline32k-large-grpo-cycle-parent-readout-v2.py'
    root_job = json.loads((PARENT / 'job.json').read_text())
    outputs = {}
    for mode in ('audit', 'chunk', 'join'):
        prior = HERE / ('baseline32k-large-grpo-cycle-task8-epoch0-resume-20261008-readout-' + mode + '-preparation-v3.json')
        value = json.loads(prior.read_text())
        sources = {**value['source_sha256'], **root_job['source_sha256'],
            str(reader): sha(reader), str(Path(__file__).resolve()): sha(__file__),
            str(prior): sha(prior), str(PARENT / 'job.json'): sha(PARENT / 'job.json')}
        value.update(reader=dict(path=str(reader), sha256=sha(reader)),
            original_prospective_CPU_preparation=dict(path=str(prior), sha256=sha(prior)),
            actual_parent_JOB=str(PARENT), default_off=True, dispatch_admitted=False,
            command=['/usr/bin/python3', str(reader), '--run', '--mode', mode, '--epoch', '0',
                     '--plan', '{root_actual_earned_CPU_AP}', '--output', '{root_actual_append_only_CPU_output}'],
            source_sha256=dict(sorted(sources.items())),
            CPU_scope='Original110s/2GiB,1–2CPU, noGPU/HTTP/framework. Actual six-card parent receipt and labeled four-card projection verified without manufacturing a queue receipt. Complete original owner, episode, grader, native CURRENT and finite numeric gates preserved.',
            complete_cycle_qualification=False)
        path = HERE / ('baseline32k-large-grpo-cycle-parent-readout-' + mode + '-PREP-v2.json')
        with path.open('x') as stream:
            json.dump(value, stream, indent=2, allow_nan=False); stream.write('\n')
        outputs[mode] = dict(path=str(path), sha256=sha(path))
    print(json.dumps(dict(default_off=True, held_CPU_preparations=outputs, GPU_framework_calls=0)))


if __name__ == '__main__': main()
