"""Fifteen complete updates per control for reduced optional phase-energy queries."""
import json

import small_sft62_gradient_batch_bracket as original
from small_sft62_sustained_worker import replace_exact


def source():
    return replace_exact(original.source(),[
        ('small_sft62_gradient_batch_model.py','small_sft62_phase_energy_model.py')])


def inspect_energy(folder,updates):
    for rank in range(6):
        proof=json.loads((folder/f'rank{rank}.phase-energy.json').read_text())
        if (proof['phase_records']!=2*(updates+1) or proof['omitted_phase_snapshot_calls']!=4*(updates+1)
                or not proof['whole_update_snapshots_unchanged'] or not proof['gradient_checks_and_hashes_unchanged']):
            raise ValueError('Only optional phase queries omitted; all update energy/training checks retained')
        rows=json.loads((folder/f'rank{rank}.json').read_text())['rows']
        if len(rows)!=updates+1:raise ValueError('All native update rows required')
        for row in rows:
            if not isinstance(row['gradient_sha256'],str) or len(row['gradient_sha256'])!=64:
                raise ValueError('Every original native gradient SHA256 required')
            if row['energy']['method']!='NVML cumulative GPU board energy':raise ValueError('Native whole-update NVML source required')
            for phase in ('forward','backward'):
                if len(row['phase_energy'][phase])!=1:raise ValueError('One actual natural document per rank required')
                value=row['phase_energy'][phase][0]
                if (value['method']!='Per-phase energy not collected' or value['joules'] is not None
                        or value['mean_gpu_board_watts'] is not None or any(v is not None for v in value['per_gpu_joules'].values())):
                    raise ValueError('Unmeasured phase energy must be explicit, never fabricated')


if __name__=='__main__':
    scope=dict(globals());exec(compile(source(),__file__+':bracket','exec'),scope)
    inspect_energy(scope['output']/'candidate',15)
    path=scope['output']/'result.json';result=json.loads(path.read_text())
    times={r['name']:r['mean_update_seconds'] for r in result['cohorts']}
    drift=abs(times['before']-times['after']) if 'after' in times else None
    result.update(performance_gate_passed=drift is not None
        and result['conservative_saving_seconds']>max(.005,drift)
        and times['candidate']<3.7165886084630055,control_drift_seconds=drift,
        model_arithmetic='Original all-six RMS/R12288/native gradient validation inline/hash every update/FP64 norm/order/clip/Adam/GPU operations/fences/communication. Only four optional within-phase NVML queries removed; original whole-update queries genuine and independent fullcounter/energy unchanged.',
        scope='15complete-update before/candidate/after, saving>5ms+control drift. Profiling found up to31ms outside GPU phases on source cards;4optionalphasequeries are within that budget. Original400states/work/23-30GiB/cache/8maps guards retained. Per-phase energy explicitly null; only a complete common600fullcounter lower average>62 completes goal.')
    path.write_text(json.dumps(result,indent=2)+'\n')
