"""Fifteen complete updates per control for the exact native validation graph."""
import json

import small_sft62_gradient_batch_bracket as original
from small_sft62_sustained_worker import replace_exact


def source():
    return replace_exact(original.source(),[
        ('small_sft62_gradient_batch_model.py','small_sft62_gradient_graph_model.py')])


if __name__=='__main__':
    scope=dict(globals());exec(compile(source(),__file__+':bracket','exec'),scope)
    path=scope['output']/'result.json';result=json.loads(path.read_text())
    for rank in range(6):
        proof=json.loads((scope['output']/f'candidate/rank{rank}.gradient-graph.json').read_text())
        if not proof['passed'] or proof['calls']!=16 or proof['audits']!=2 or proof['audited_gradients']!=100:
            raise ValueError('Actual warmup/update2 exact100gradient audits and16validation calls required')
    times={r['name']:r['mean_update_seconds'] for r in result['cohorts']}
    drift=abs(times['before']-times['after']) if 'after' in times else None
    result.update(performance_gate_passed=drift is not None
        and result['conservative_saving_seconds']>max(.005,drift)
        and times['candidate']<3.7165886084630055,control_drift_seconds=drift,
        model_arithmetic='Original all-six RMS/R12288 attention/MLP/loss/optimizer arithmetic. Exact native finite/active/per-tensor FP64 reduction kernels and sequential FP64 adds captured once on fixed copies of current gradient bytes. Warmup and actual update2 hash/norm/count/snapshot identity required; original clipping and Adam verbatim.',
        scope='15complete-update native/candidate/native, saving>5ms and control drift. Both live-model audits are included in measured time when they occur. Original400states/work/comm/23-30GiB caps remain. Only full-counter600 conservative average>62 completes the explicit goal; all minutes reported.')
    path.write_text(json.dumps(result,indent=2)+'\n')
