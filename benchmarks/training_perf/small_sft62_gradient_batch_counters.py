"""Original full counters; qualify the user-selected common600 average above62%."""
import argparse
import hashlib
import json
from pathlib import Path
from types import FunctionType

import small_sft62_all_rms_counters as original
from small_sft62_static_replay_counters import controller_source

HERE = Path(__file__).resolve().parent


def validation_proofs(output,updates):
    proofs = []
    for rank in range(6):
        proof = json.loads((Path(output)/f'rank{rank}.gradient-batch.json').read_text())
        if not proof['passed'] or proof['calls']!=updates+1 or proof['audited_gradients']!=100:
            raise ValueError('Actual original100gradient reference identity and every validation call required')
        proofs.append(proof)
    return proofs


def qualify_average(result,*,screen):
    # Preserve the old per-minute pass/fail field and all minute values.
    result['goal_average_qualified'] = (False if screen else
        result['complete_measurement'] and result['useful_FLOPs']['whole']['full_six_hardware']['MFU_lower_pct']>62)
    result['goal_scope'] = 'Explicit user criterion: common600second useful MFU average with full counters >62%; all ten minute values reported, each minute need not exceed62%.'
    return result


def configure(*,build,extension):
    factory = FunctionType(original.configure.__code__,
        {**original.configure.__globals__,'controller_source':controller_source})
    controller = factory(build=build,extension=extension)
    scope = controller.__globals__
    scope['_WORKER'] = HERE/'small_sft62_gradient_batch_observed_worker.py'
    for name in ('analyze','screen_analyze'):
        reader = scope[name]
        def checked(output,uuids,reader=reader,screen=name=='screen_analyze'):
            result = reader(output,uuids)
            updates = json.loads((output/'result.json').read_text())['measured_loop']['updates']
            result['gradient_validation_proofs'] = validation_proofs(output,updates)
            return qualify_average(result,screen=screen)
        scope[name] = checked
    return controller


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--extension',type=Path,required=True)
    p.add_argument('--build',type=Path,required=True)
    p.add_argument('--screen-updates',type=int,choices=(2,))
    a = p.parse_args()
    permission = original.capability();original.validate_extension(a.extension)
    proof = json.loads((a.build/'result.json').read_text());binary=a.build/'small_sft50_pm_collector'
    if not proof['passed'] or hashlib.sha256(binary.read_bytes()).hexdigest()!=proof['binary_sha256']:
        raise ValueError('Original unchanged10ms collector CPU proof required')
    configure(build=a.build,extension=a.extension)(a.output,'optimized',attention_cache=True,
        fine_observer=True,snapshot_update17=a.screen_updates is None,screen_updates=a.screen_updates)
    (a.output/'capability.json').write_text(json.dumps(permission,indent=2)+'\n')
