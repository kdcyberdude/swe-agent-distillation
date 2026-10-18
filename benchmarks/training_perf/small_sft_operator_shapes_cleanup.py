"""Guarded removal of only the completed operator-profile model exports."""
import hashlib
import json
from pathlib import Path
import subprocess


source = Path(__file__).with_name('small_sft_checkpoint_cleanup.py').read_text()
edits = [
    ("RUNS = ('uniform15360-candidate6-v1','uniform15360-verify1-v1',\n        'layer-rows-candidate6-v1','layer-rows-verify1-v1',\n        'peer-pipeline-candidate6-v1','peer-pipeline-verify1-v1',\n        'async-peer-forward-candidate6-v1','async-peer-forward-verify1-v1')",
     "RUNS = ('operator-shapes-nsys-v1',)"),
    ("CLOSED = ('uniform_rows_pair_closed_v1.json','layer_rows_pilot6_closed_v1.json',\n          'peer_pipeline_pair_closed_v1.json','async_peer_forward_pair_closed_v1.json')",
     "CLOSED = ('operator_shapes_model_integrity_closed_v1.json',)"),
    ("assert row['passed'] and row['time_reduction_fraction']<0","assert row['passed']"),
    ('Plan or remove exact generated checkpoints from four rejected SFT routes.',
     'Plan or remove only the six validated diagnostic model exports.'),
    ('benchmarks/training_perf/small_sft_checkpoint_cleanup.py',
     'benchmarks/training_perf/small_sft_operator_shapes_cleanup.py'),
    ('Generated adapter/Adam checkpoint binaries from completed rejected candidates.',
     'Generated adapter/Adam checkpoint binaries from the completed validated operator profile.'),
]
changed = source
for before,after in edits:
    assert changed.count(before)==1,before
    changed = changed.replace(before,after,1)
inverse = changed
for before,after in reversed(edits):inverse = inverse.replace(after,before,1)
assert inverse==source

if __name__=='__main__':
    root = Path(__file__).resolve().parents[2]
    output = root/'benchmarks/results/training_perf/small_sft70_20261016'
    queue = root/'benchmarks/results/training_perf/gpu_queue/jobs'
    assert subprocess.check_output(['findmnt','-n','-o','UUID','-T',str(output)],text=True).strip()=='df7b8b7d-81be-4b9d-a427-465d75eab33c'
    assert Path('/proc/sys/kernel/random/boot_id').read_text().strip()=='bf464ac2-1344-40fb-8392-aea4624fd880'
    for label in ('small-sft70-operator-shapes-nsys-20261018-v1','small-sft70-operator-shapes-readout-CPU-20261018-v1'):
        receipt = json.loads((queue/label/'receipt.json').read_text())
        assert receipt['exit_code']==0 and receipt['reason']=='completed' and not receipt['timed_out']
    proof = json.loads((output/'operator_shapes_model_integrity_closed_v1.json').read_text())
    assert proof['passed'] and len(proof['rows'])==1
    assert len(proof['rows'][0]['ranks'])==6
    assert all(r['tensors']==400 and r['finite'] and r['replica_bytes_equal'] for r in proof['rows'][0]['ranks'])
    assert json.loads((output/'operator-shapes-nsys-stats-v1/result.json').read_text())['passed']
    inputs = json.loads((output/'operator_shapes_nsys_inputs_v1.json').read_text())['files']
    for rank in range(6):
        path = output/'operator-shapes-nsys-v1'/f'rank{rank}.training-state.safetensors'
        assert hashlib.sha256(path.read_bytes()).hexdigest()==inputs[str(path)]

exec(compile(changed,__file__+':guarded-cleanup','exec'),globals())
