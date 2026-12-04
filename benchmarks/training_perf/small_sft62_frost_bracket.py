"""Current native/FROST/native seven-update complete-model bracket."""
import json
from pathlib import Path

import small_sft62_R14_bracket as original
from small_sft62_sustained_worker import replace_exact


def source():
    return replace_exact(original.source(), [
        ('small_sft62_R14_model.py', 'small_sft62_frost_model.py'),
        ("assert peer['rows']==(14336 if fused else 12288)", "assert peer['rows']==12288")])


if __name__ == '__main__':
    scope = dict(globals())
    exec(compile(source(), __file__+':bracket', 'exec'), scope)
    path = scope['output']/'result.json'; result = json.loads(path.read_text())
    for rank in range(6):
        proof = json.loads((scope['output']/f'candidate/rank{rank}.compressed-attention.json').read_text())
        state = proof['provider']['FROST_primal']
        if state['enabled'] != (rank in (0, 1, 5)) or state['calls'] != (56 if state['enabled'] else 0):
            raise ValueError('Exactly seven warm/real primal calls on each SM120 rank required')
    times = {r['name']:r['mean_update_seconds'] for r in result['cohorts']}
    drift = abs(times['before']-times['after']) if 'after' in times else None
    saving = result['conservative_saving_seconds']
    result.update(performance_gate_passed=drift is not None and saving>max(.037289, drift)
        and times['candidate']<3.7165886084630055, control_drift_seconds=drift,
        model_arithmetic='SM120 global primal uses vendor BF16/F32 full D512 forward and natural-log FP32 LSE. Source GPUs and every original full VJP product, masks, weighted objective, quotas, caches and Adam unchanged.',
        scope='One current all-six RMS native/FROST/native seven-update bracket, including communication/checks. Original state/resource guards retained,5% norm trajectory diagnostic per criteria_v2. No sustained600/quality claim.')
    path.write_text(json.dumps(result, indent=2)+'\n')
