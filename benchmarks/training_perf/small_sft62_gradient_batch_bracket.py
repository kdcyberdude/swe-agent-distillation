"""Fifteen-update controls for a validation-transfer change preserving exact arithmetic."""
import json

import small_sft62_R14_bracket as parent
from small_sft62_sustained_worker import replace_exact


def source():
    return replace_exact(parent.source(),[
        ('small_sft62_R14_model.py','small_sft62_gradient_batch_model.py'),
        ("assert peer['rows']==(14336 if fused else 12288)","assert peer['rows']==12288"),
        ('UPDATES = 7','UPDATES = 15'),
        ('FLOOR_SECONDS = .037289','FLOOR_SECONDS = .005')])


if __name__ == '__main__':
    scope = dict(globals())
    exec(compile(source(),__file__+':bracket','exec'),scope)
    path = scope['output']/'result.json';result = json.loads(path.read_text())
    for rank in range(6):
        proof = json.loads((scope['output']/f'candidate/rank{rank}.gradient-batch.json').read_text())
        if not proof['passed'] or proof['calls']!=16 or proof['audited_gradients']!=100:
            raise ValueError('Exact same actual100gradient warmup reference and16validation calls required')
    times = {r['name']:r['mean_update_seconds'] for r in result['cohorts']}
    drift = abs(times['before']-times['after']) if 'after' in times else None
    result.update(performance_gate_passed=drift is not None
        and result['conservative_saving_seconds']>max(.005,drift)
        and times['candidate']<3.7165886084630055,control_drift_seconds=drift,
        model_arithmetic='Original all-six RMS/R12288 recipe, all gradient bytes/hash order/FP64 per-tensor reductions and sequential adds/nonzero-A counts/snapshots/clip/Adam unchanged; host transfers grouped. Same actual warmup gradients compared bit-for-bit against original validation on every rank.',
        scope='15complete-update native/candidate/native comparison; all original400state/work/memory/comm checks retained. For this arithmetic-preserving change, measured validation budget is17ms, so require>5ms saving andgreaterthancontrol drift; the former37.289ms math-candidate floor exceeds this operation entirecost. User goal is600saveragewithfullcounters>62%, all minute figures reported; no600 claim here.')
    path.write_text(json.dumps(result,indent=2)+'\n')
