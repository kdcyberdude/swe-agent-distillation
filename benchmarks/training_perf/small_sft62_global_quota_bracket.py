"""Native/global-layer-quota/native complete seven-update performance screen."""
import json

import small_sft62_frost_bracket as parent
from small_sft62_sustained_worker import replace_exact


def source():
    return replace_exact(parent.source(), [
        ('small_sft62_frost_model.py','small_sft62_global_quota_model.py'),
        ("assert peer['rows']==12288",
         "assert peer['rows']==12288\n"
         "        if fused:\n"
         "            assert peer['layer_rows']=={str(i):(16384 if i%5==4 else 12288) for i in range(35)}\n"
         "            assert peer['quota_calls']=={phase:{str(i):n for i in range(35)} for phase in ('forward','backward')}\n"
         "            assert peer['send_workspace_total_bytes']==(12288+16384)*1536*2\n"
         "            assert peer['receive_workspace_total_bytes']==(12288+16384)*1536*2")])


if __name__ == '__main__':
    scope = dict(globals())
    exec(compile(source(),__file__+':bracket','exec'),scope)
    path = scope['output']/'result.json';result = json.loads(path.read_text())
    for rank in range(6):
        proof = json.loads((scope['output']/f'candidate/rank{rank}.compressed-attention.json').read_text())['provider']['FROST_primal']
        if proof['enabled']!=(rank in (0,1,5)) or proof['calls']!=(56 if proof['enabled'] else 0):
            raise ValueError('Original SM120 primal must serve all global layers')
    times = {r['name']:r['mean_update_seconds'] for r in result['cohorts']}
    drift = abs(times['before']-times['after']) if 'after' in times else None
    result.update(performance_gate_passed=drift is not None
        and result['conservative_saving_seconds']>max(.037289,drift)
        and times['candidate']<3.7165886084630055,control_drift_seconds=drift,
        model_arithmetic='SM120 FROST primal plus R16384 MLP offload at7global-attention layers/R12288 at28local layers. Every document retains full outputs, original weighted objective and full gradient products; both phases have identical per-layer ownership. All-six RMS/compressed/selective cache/Adam/caps preserved.',
        scope='One complete7update native/candidate/native bracket including communication and400finite-state guards. No actual-input MLP FP32/600/new quality claim. Gradient-norm trajectory remains diagnostic per criteria_v2.')
    path.write_text(json.dumps(result,indent=2)+'\n')
