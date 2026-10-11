"""Held epoch2 seed5 CPU readout plans require an actual root queued parent job."""
import argparse
import hashlib
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
PARENT = ROOT / 'benchmarks/results/training_perf/gpu_queue/jobs/baseline32k-large-grpo-TRAIN8-collection-v8'


def sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream,'sha256').hexdigest()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', action='store_true'); args = parser.parse_args()
    if not args.run:
        print('{"default_off":true,"actual_queued_epoch2_parent_required":true,"GPU_framework_calls":0}')
    else:
        job_path = PARENT/'job.json'; job = json.loads(job_path.read_text())
        outer_path = Path(job['command'][job['command'].index('--plan')+1])
        outer = json.loads(outer_path.read_text())
        actor_path = Path(outer['original_collector_admitted_plan']['path'])
        actor = json.loads(actor_path.read_text())
        assert outer['epoch_index'] == actor['epoch_index'] == 2
        assert actor['bounded_attempt_index'] == actor['initial_completed_attempts'] == 5
        assert actor['pending_attempt_indices'] == [5]
        assert actor['default_off'] is False and actor['dispatch_admitted'] is True
        assert job['gpus'] == list(range(6)) and job['cpu_threads'] == 26 and job['max_ram_gib'] == 152
        assert job['timeout_seconds'] == 3600 and job['diagnostic_timing'] is True
        assert job['source_sha256'] == {**outer['source_sha256'],str(outer_path):sha(outer_path)}
        assert outer['original_collector_admitted_plan']['sha256'] == sha(actor_path)
        for path,digest in job['source_sha256'].items(): assert sha(path) == digest
        reader = HERE/'baseline32k-large-grpo-cycle-parent-readout-v7.py'; outputs = {}
        for mode in ('audit','chunk','join'):
            old = HERE/('baseline32k-large-grpo-cycle-parent-readout-'+mode+'-PREP-v4.json')
            value = json.loads(old.read_text())
            sources = {**value['source_sha256'], **job['source_sha256'], str(job_path):sha(job_path),
                str(old):sha(old), str(reader):sha(reader), str(Path(__file__).resolve()):sha(__file__)}
            value.update(epoch_index=2,reader=dict(path=str(reader),sha256=sha(reader)),
                actual_parent_JOB=str(PARENT), GPU_exact_manifest_path=str(job_path),
                GPU_exact_admitted_plan_path=str(actor_path), default_off=True,dispatch_admitted=False,
                original_prospective_CPU_preparation=dict(path=str(old),sha256=sha(old)),
                command=['/usr/bin/python3',str(reader),'--run','--mode',mode,'--epoch','2',
                    '--plan','{root_actual_earned_CPU_AP}','--output','{root_actual_append_only_CPU_output}'],
                source_sha256=dict(sorted(sources.items())))
            output = HERE/('baseline32k-large-grpo-cycle-parent-readout-'+mode+'-PREP-v7.json')
            with output.open('x') as stream: json.dump(value,stream,indent=2,allow_nan=False);stream.write('\n')
            outputs[mode] = dict(path=str(output),sha256=sha(output))
        print(json.dumps(dict(default_off=True,held_CPU_preparations=outputs,GPU_framework_calls=0,
            actual_queued_parent_used=True,actual_closed_payload_reads=0,complete_cycle_qualification=False)))
