"""One all-RMS R12288/R14336/R12288 seven-update complete-model bracket."""
import json
from pathlib import Path

import small_sft_residual_rms_model_probe as original


def source():
    text = Path(original.__file__).read_text()
    edits = [
        ("str(Path(__file__).with_name('small_sft_residual_rms_model_run.py'))", "str(Path(__file__).with_name('small_sft62_R14_model.py' if fused else 'small_sft62_all_rms_model.py'))"),
        ("        if fused:command.append('--residual-rms')", "        command.append('--residual-rms')"),
        ("assert peer['rows']==12288", "assert peer['rows']==(14336 if fused else 12288)"),
        ("operation['enabled']==(fused and source)", "operation['enabled'] is True"),
        ('        if fused and source:', '        if True:'),
    ]
    for before,after in edits:
        if text.count(before) != 1: raise ValueError('Original model bracket seam changed: '+before)
        text = text.replace(before,after,1)
    return text


if __name__ == '__main__':
    scope = dict(globals())
    exec(compile(source(),__file__+':bracket','exec'),scope)
    path = scope['output']/'result.json';result = json.loads(path.read_text())
    times = {r['name']:r['mean_update_seconds'] for r in result['cohorts']}
    drift = abs(times['before']-times['after']) if 'after' in times else None
    saving = result['conservative_saving_seconds']
    result.update(performance_gate_passed=drift is not None and saving>max(.037289,drift)
        and times['candidate']<3.7165886084630055,control_drift_seconds=drift,
        model_arithmetic='Identical frozen MLP formula and weighted objective. Partitioned row shapes change; fresh actual-input higher precision and heldout quality required before qualification.',
        scope='One current all-six RMS R12288/R14336/R12288 seven-update bracket. Original full-state, loss/gradient, memory and communication checks retained;5% norm trajectory is diagnostic per criteria_v2. No600 or new numerical/quality qualification.')
    path.write_text(json.dumps(result,indent=2)+'\n')
