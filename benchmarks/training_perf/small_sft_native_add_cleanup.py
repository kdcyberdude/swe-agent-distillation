"""Reuse the six cleanup guards for the completed rejected allocator candidate."""
import json
from pathlib import Path


source = Path(__file__).with_name('small_sft_checkpoint_cleanup.py').read_text()
edits = [
    ("RUNS = ('uniform15360-candidate6-v1','uniform15360-verify1-v1',\n        'layer-rows-candidate6-v1','layer-rows-verify1-v1',\n        'peer-pipeline-candidate6-v1','peer-pipeline-verify1-v1',\n        'async-peer-forward-candidate6-v1','async-peer-forward-verify1-v1')",
     "RUNS = ('native-add-candidate6-v1',)"),
    ("CLOSED = ('uniform_rows_pair_closed_v1.json','layer_rows_pilot6_closed_v1.json',\n          'peer_pipeline_pair_closed_v1.json','async_peer_forward_pair_closed_v1.json')",
     "CLOSED = ('native_add_pair_closed_v1.json',)"),
    ('Plan or remove exact generated checkpoints from four rejected SFT routes.',
     'Plan or remove exact generated checkpoints from the rejected allocator candidate.'),
    ('benchmarks/training_perf/small_sft_checkpoint_cleanup.py',
     'benchmarks/training_perf/small_sft_native_add_cleanup.py'),
]
changed = source
for before,after in edits:
    assert changed.count(before)==1
    changed = changed.replace(before,after,1)
inverse = changed
for before,after in reversed(edits):inverse = inverse.replace(after,before,1)
assert inverse==source

if __name__=='__main__':
    output = Path(__file__).resolve().parents[1]/'results/training_perf/small_sft70_20261016'
    queue = output.parent/'gpu_queue/jobs'
    paired = json.loads((output/'native_add_pair_closed_v1.json').read_text())
    assert paired['passed'] and paired['cost_gate_vs_before_passed'] is False
    assert paired['time_reduction_fraction']<0
    for label in ('small-sft70-native-add-candidate6-20261018-v1',
                  'small-sft70-native-add-pair-readout-CPU-20261018-v1'):
        receipt = json.loads((queue/label/'receipt.json').read_text())
        assert receipt['exit_code']==0 and receipt['reason']=='completed' and not receipt['timed_out']

exec(compile(changed,__file__+':guarded-cleanup','exec'),globals())
