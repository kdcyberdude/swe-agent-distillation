"""Native/heterogeneous-primal/native complete seven-update comparison."""
import json
from pathlib import Path

import small_sft62_frost_bracket as original
from small_sft62_sustained_worker import replace_exact


def source():
    return replace_exact(original.source(), [
        ('small_sft62_frost_model.py', 'small_sft62_headsplit_model.py')])


if __name__ == '__main__':
    scope = dict(globals())
    exec(compile(source(), __file__+':bracket', 'exec'), scope)
    path = scope['output']/'result.json'; result = json.loads(path.read_text())
    for rank in range(6):
        proof = json.loads((scope['output']/f'candidate/rank{rank}.compressed-attention.json').read_text())['provider']
        for key, enabled in [('FROST_primal',rank in (0,1,5)), ('headsplit_primal',rank in (2,3,4))]:
            state = proof[key]
            if state['enabled'] != enabled or state['calls'] != (56 if enabled else 0):
                raise ValueError('Every real/warm global primal must use the declared architecture provider')
    times = {r['name']:r['mean_update_seconds'] for r in result['cohorts']}
    drift = abs(times['before']-times['after']) if 'after' in times else None
    result.update(performance_gate_passed=drift is not None
        and result['conservative_saving_seconds']>max(.037289,drift)
        and times['candidate']<3.7165886084630055, control_drift_seconds=drift,
        model_arithmetic='SM120 FROST and SM89 G2/16warp full D512 BF16/F32 primals; every original full VJP, masks, weighted objective, R12288 quotas, compressed caches and Adam unchanged.',
        scope='Seven complete updates per native/candidate/native cohort. Original state/resource guards and communication retained. Gradient-norm trajectory diagnostic per criteria_v2. No sustained600/quality claim.')
    path.write_text(json.dumps(result,indent=2)+'\n')
