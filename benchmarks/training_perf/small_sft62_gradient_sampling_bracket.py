"""Fifteen complete updates per control for native checks with sampled diagnostic SHA256."""
import json

import small_sft62_gradient_batch_bracket as original
from small_sft62_gradient_sampling import sampled
from small_sft62_sustained_worker import replace_exact


def source():
    return replace_exact(original.source(),[
        ('small_sft62_gradient_batch_model.py','small_sft62_gradient_sampling_model.py')])


if __name__=='__main__':
    scope=dict(globals());exec(compile(source(),__file__+':bracket','exec'),scope)
    path=scope['output']/'result.json';result=json.loads(path.read_text())
    expected=[i for i in range(16) if sampled(i)]
    for rank in range(6):
        proof=json.loads((scope['output']/f'candidate/rank{rank}.gradient-sampling.json').read_text())
        if not proof['passed'] or proof['calls']!=16 or proof['audited_gradients']!=100 or proof['logged_repetitions']!=expected or proof['unhashed_calls']!=16-len(expected):
            raise ValueError('Actual100gradient identity/every check/correct diagnostic sampling required')
        rows=json.loads((scope['output']/f'candidate/rank{rank}.json').read_text())['rows']
        for i,row in enumerate(rows):
            value=row['gradient_sha256']
            if not (isinstance(value,str) and len(value)==64 if sampled(i) else value is None):
                raise ValueError('Exact original hash at audit points, null elsewhere required')
    times={r['name']:r['mean_update_seconds'] for r in result['cohorts']}
    drift=abs(times['before']-times['after']) if 'after' in times else None
    result.update(performance_gate_passed=drift is not None
        and result['conservative_saving_seconds']>max(.005,drift)
        and times['candidate']<3.7165886084630055,control_drift_seconds=drift,
        model_arithmetic='Original all-six RMS/R12288 attention/MLP/weighted loss/native per-gradient finite/activeA/FP64 norm/order/clip/Adam. Only diagnostic raw-gradient CPU SHA256 is sampled at0/1/2/every64, null recorded elsewhere; all400finite final replica hashes remain. No graph/new GPU buffers/reduction changes.',
        scope='15complete-update native/candidate/native, >5ms saving and control drift. Every native training operation/check retained. Original400states/work/comm/23-30GiB limits retained. Full-counter600conservative average>62 required; all minutes reported.')
    path.write_text(json.dumps(result,indent=2)+'\n')
