"""Original all-RMS control versus joint faster-primal/larger-peer service."""
import json
from pathlib import Path

import small_sft62_R14_bracket as original
from small_sft62_frost_proofs import providers
from small_sft62_sustained_worker import replace_exact


def source():
    return replace_exact(original.source(), [
        ('small_sft62_R14_model.py', 'small_sft62_frost_R14_model.py')])


if __name__ == '__main__':
    scope = dict(globals())
    exec(compile(source(), __file__+':bracket', 'exec'), scope)
    path = scope['output']/'result.json'; result = json.loads(path.read_text())
    proof = providers(scope['output']/'candidate', 7)
    times = {r['name']:r['mean_update_seconds'] for r in result['cohorts']}
    drift = abs(times['before']-times['after']) if 'after' in times else None
    saving = result['conservative_saving_seconds']
    result.update(performance_gate_passed=drift is not None and saving>max(.037289, drift)
        and times['candidate']<3.7165886084630055, control_drift_seconds=drift,
        FROST_provider_proofs=proof,
        model_arithmetic='Current weighted full global objective and useful FLOPs, rank32/Adam/masks preserved. SM120-only BF16/F32 full global primal plus R14336 peer MLP service, original full attention/three MLP gradient products and physical memory caps.',
        scope='One joint candidate current-native/R14336+FROST/current-native seven-update comparison. No inference of additive gains from separate failed candidates. Norm spread diagnostic; no600 or new actual-MLP/quality qualification.')
    path.write_text(json.dumps(result, indent=2)+'\n')
