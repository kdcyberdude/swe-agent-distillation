"""Original full counters/continuous energy; optional phase energy explicitly unmeasured."""
import argparse
import hashlib
import json
from pathlib import Path
from types import FunctionType

import small_sft62_all_rms_counters as original
from small_sft62_phase_energy_bracket import inspect_energy
from small_sft62_static_replay_counters import controller_source

HERE=Path(__file__).resolve().parent


def validation_proofs(output,updates):
    inspect_energy(Path(output),updates)
    return [json.loads((Path(output)/f'rank{rank}.phase-energy.json').read_text()) for rank in range(6)]


def configure(*,build,extension):
    factory=FunctionType(original.configure.__code__,
        {**original.configure.__globals__,'controller_source':controller_source})
    controller=factory(build=build,extension=extension);scope=controller.__globals__
    scope['_WORKER']=HERE/'small_sft62_phase_energy_observed_worker.py'
    for name in ('analyze','screen_analyze'):
        reader=scope[name]
        def checked(output,uuids,reader=reader,screen=name=='screen_analyze'):
            result=reader(output,uuids)
            updates=json.loads((output/'result.json').read_text())['measured_loop']['updates']
            result['phase_energy_policy']=validation_proofs(output,updates)
            result['goal_average_qualified']=False if screen else result['complete_measurement'] and result['useful_FLOPs']['whole']['full_six_hardware']['MFU_lower_pct']>62
            result['goal_scope']='Explicit user criterion: full-counter common600conservative average>62%; all10minute values reported, not each required>62. Original independent full5metric byte andcontinuous energy cadence/coverage retained. Only optional per-phase energy is unmeasured; native whole-update queries and all native training checks/hashes retained.'
            return result
        scope[name]=checked
    return controller


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output',type=Path,required=True);p.add_argument('--extension',type=Path,required=True)
    p.add_argument('--build',type=Path,required=True);p.add_argument('--screen-updates',type=int,choices=(2,))
    a=p.parse_args();permission=original.capability();original.validate_extension(a.extension)
    proof=json.loads((a.build/'result.json').read_text());binary=a.build/'small_sft50_pm_collector'
    if not proof['passed'] or hashlib.sha256(binary.read_bytes()).hexdigest()!=proof['binary_sha256']:
        raise ValueError('Original unchanged10ms collector CPU proof required')
    configure(build=a.build,extension=a.extension)(a.output,'optimized',attention_cache=True,
        fine_observer=True,snapshot_update17=a.screen_updates is None,screen_updates=a.screen_updates)
    (a.output/'capability.json').write_text(json.dumps(permission,indent=2)+'\n')
