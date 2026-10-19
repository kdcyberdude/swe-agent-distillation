"""Original all-RMS recipe and10ms counters, lower NVML owner polling frequency."""
import argparse
import hashlib
import json
from pathlib import Path
from types import FunctionType

import small_sft62_all_rms_counters as original


def controller_source():
    source = original.controller_source()
    before = '                snapshot = base.sample(base.LAB)\n'
    after = before+'                pids.update(read(path)["pid"] for path in output.glob("rank*.runner.json"))\n'
    if source.count(before) != 1:raise ValueError('Original own-PID refresh seam required')
    return source.replace(before,after,1)


def configure(*,build,extension):
    factory = FunctionType(original.configure.__code__,
        {**original.configure.__globals__,'controller_source':controller_source})
    controller = factory(build=build,extension=extension)
    for name in ('analyze','screen_analyze'):
        reader = controller.__globals__[name]
        def checked(output,uuids,reader=reader):
            result = reader(output,uuids)
            proofs = []
            for rank in range(6):
                with (output/f'pm/gpu{rank}/capture.jsonl').open() as file:
                    records = [json.loads(line) for line in file if '"owner_monitor"' in line]
                if len(records) != 1:raise ValueError('One actual ownership timing ledger required')
                proof = records[0]
                if (proof['period_ns'] != 1000000000 or proof['max_start_gap_ns']>1500000000
                        or proof['polls']<2 or not proof['forced_stop_check']
                        or not proof['setup_owner_check_unchanged']):
                    raise ValueError('Actual one-second owner query constraints failed')
                proofs.append(dict(rank=rank,**proof))
            result['owner_monitor'] = proofs
            return result
        controller.__globals__[name] = checked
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
    if (not proof['passed'] or proof.get('owner_period_ns') != 1000000000
            or proof.get('sampling_period_ns') != 10000000
            or hashlib.sha256(binary.read_bytes()).hexdigest() != proof['binary_sha256']):
        raise ValueError('Original10ms sampling and bounded1Hz-owner CPU build required')
    configure(build=a.build,extension=a.extension)(a.output,'optimized',attention_cache=True,
        fine_observer=True,snapshot_update17=a.screen_updates is None,screen_updates=a.screen_updates)
    (a.output/'capability.json').write_text(json.dumps(permission,indent=2)+'\n')
