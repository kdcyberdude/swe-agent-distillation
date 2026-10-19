"""One all-RMS dynamic/static/dynamic replay support seven-update complete-model bracket."""
import json
from pathlib import Path

import small_sft_residual_rms_model_probe as original


def source():
    text = Path(original.__file__).read_text()
    edits = [
        ("str(Path(__file__).with_name('small_sft_residual_rms_model_run.py'))", "str(Path(__file__).with_name('small_sft62_static_replay_model.py' if fused else 'small_sft62_all_rms_model.py'))"),
        ("        if fused:command.append('--residual-rms')", "        command.append('--residual-rms')"),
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
    for rank in range(6):
        proof = json.loads((scope['output']/f'candidate/rank{rank}.static-replay.json').read_text())
        if not proof['passed'] or proof['layers'] != list(range(15,35)):
            raise ValueError('All actual outside-support gradient checks required')
    times = {r['name']:r['mean_update_seconds'] for r in result['cohorts']}
    drift = abs(times['before']-times['after']) if 'after' in times else None
    saving = result['conservative_saving_seconds']
    result.update(performance_gate_passed=drift is not None and saving>max(.037289,drift)
        and times['candidate']<3.7165886084630055,control_drift_seconds=drift,
        model_arithmetic='Identical useful full forward/VJP products and weighted objective. Only gate/up replay row selection derives from actual loss support. Every outside-support incoming gradient coordinate checked exactly for zero; fresh actual-input FP32 and quality proof required.',
        scope='One current all-six RMS dynamic/static/dynamic replay support seven-update bracket. Original full-state, loss/gradient, memory and communication checks retained;5% norm trajectory is diagnostic per criteria_v2. No600 or new numerical/quality qualification.')
    path.write_text(json.dumps(result,indent=2)+'\n')
