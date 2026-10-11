"""Held actual six-card parent for original epoch2 only pending seed5."""
import argparse
import hashlib
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]


def sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream,'sha256').hexdigest()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--collector-plan',type=Path); args = parser.parse_args()
    if args.collector_plan:
        plan = args.collector_plan.resolve(); original = json.loads(plan.read_text())
        assert original['task'] == dict(task_number=8,instance_id='requests_7505',partition='train')
        assert original['epoch_index'] == 2 and original['bounded_attempt_index'] == original['initial_completed_attempts'] == 5
        assert original['pending_attempt_indices'] == [5] and original['default_off'] is False and original['dispatch_admitted'] is True
        old = HERE/'baseline32k-large-grpo-cycle-collection-PREP-v5.json'
        held = json.loads(old.read_text())
        parent = HERE/'baseline32k-large-grpo-cycle-collection-parent-v8.py'
        sources = {**held['source_sha256'], **original['source_sha256'], str(plan):sha(plan),
            str(old):sha(old), str(parent):sha(parent), str(Path(__file__).resolve()):sha(__file__)}
        held.update(epoch_index=2,job_label='baseline32k_large_grpo_original_collection_epoch2_v8',
            original_collector_admitted_plan=dict(path=str(plan),sha256=sha(plan)),
            command=['/usr/bin/python3',str(parent),'--run','--plan',str(HERE/'baseline32k-large-grpo-cycle-collection-admitted-v8.json'),'--output','{output}'],
            decision='Continue only original TRAIN8 pending seed5 from the independently audited paid0–4 prefix. Preserve original K6 tasks/seeds/rewards/32K/objective and all-six collection counters/board timeline; this phase alone never qualifies a full cycle.',
            source_sha256=dict(sorted(sources.items())))
        output = HERE/'baseline32k-large-grpo-cycle-collection-PREP-v8.json'
        with output.open('x') as stream: json.dump(held,stream,indent=2);stream.write('\n')
        print(json.dumps(dict(default_off=True,prepared=dict(path=str(output),sha256=sha(output)),GPU_Docker_counter_processes=0)))
    else: print('{"default_off":true,"actual_original_phase_AP_required":true,"GPU_Docker_counter_processes":0}')
