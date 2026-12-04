"""Original10ms five-metric qualification of the statically selected replay."""
import argparse
import hashlib
import json
from pathlib import Path
from types import FunctionType

import small_sft62_all_rms_counters as original

HERE = Path(__file__).parent


def controller_source():
    source = original.controller_source()
    before = '                snapshot = base.sample(base.LAB)\n'
    after = before+'                pids.update(read(path)["pid"] for path in output.glob("rank*.runner.json"))\n'
    if source.count(before) != 1: raise ValueError('Original own-PID refresh seam required')
    return source.replace(before,after,1)


def configure(*,build,extension):
    factory = FunctionType(original.configure.__code__,
        {**original.configure.__globals__,'controller_source':controller_source})
    controller = factory(build=build,extension=extension)
    scope = controller.__globals__
    scope['_WORKER'] = HERE/'small_sft62_static_replay_observed_worker.py'
    for name in ('analyze','screen_analyze'):
        reader = scope[name]
        def checked(output,uuids,reader=reader):
            result = reader(output,uuids)
            proofs = [json.loads((output/f'rank{rank}.static-replay.json').read_text()) for rank in range(6)]
            updates = json.loads((output/'result.json').read_text())['measured_loop']['updates']
            if any(not r['passed'] or r['layers'] != list(range(15,35)) or r['calls'] != 60*(updates+1)
                   or r['hot_host_reads'] != 0 or not r['full_three_gradient_GEMMs_retained'] for r in proofs):
                raise ValueError('Every original wide chunk and exact outside-support gradient checks required')
            result['static_replay_support'] = proofs
            return result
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
    proof = json.loads((a.build/'result.json').read_text());binary = a.build/'small_sft50_pm_collector'
    if not proof['passed'] or hashlib.sha256(binary.read_bytes()).hexdigest() != proof['binary_sha256']:
        raise ValueError('Original unchanged10ms collector CPU proof required')
    configure(build=a.build,extension=a.extension)(a.output,'optimized',attention_cache=True,
        fine_observer=True,snapshot_update17=a.screen_updates is None,screen_updates=a.screen_updates)
    (a.output/'capability.json').write_text(json.dumps(permission,indent=2)+'\n')
