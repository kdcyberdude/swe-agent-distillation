"""Same full counter/model qualification; defer host evaluation until capture stops."""
import argparse
import hashlib
import json
from pathlib import Path
from types import FunctionType

import small_sft62_all_rms_counters as original


def controller_source():
    source = original.controller_source()
    before,after = 'process.wait(timeout=45)', 'process.wait(timeout=120)'
    if source.count(before) != 1:
        raise ValueError('One original collector postprocessing wait required')
    source = source.replace(before,after,1)
    # Once all six original collectors are ready, each still checks GPU owners
    # every100ms and the parent still checks their exit status every200ms.
    # Avoid a second, device-wide nvidia-smi query every second in the ROI.
    before = ('                snapshot = base.sample(base.LAB)\n'
              '                for rank in range(6):\n'
              '                    base.owner_gate(snapshot, rank, graphics[rank], pids)\n')
    after = ('                if not released:\n'
             '                    snapshot = base.sample(base.LAB)\n'
             '                    for rank in range(6):\n'
             '                        base.owner_gate(snapshot, rank, graphics[rank], pids)\n')
    if source.count(before) != 1:
        raise ValueError('Original redundant parent owner monitor seam changed')
    return source.replace(before,after,1)


def configure(*,build,extension):
    scope = dict(original.configure.__globals__,controller_source=controller_source)
    factory = FunctionType(original.configure.__code__,scope,'configure_deferred')
    return factory(build=build,extension=extension)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--extension',type=Path,required=True)
    p.add_argument('--build',type=Path,required=True)
    p.add_argument('--screen-updates',type=int,choices=(2,))
    a = p.parse_args()
    permission = original.capability();original.validate_extension(a.extension)
    proof = json.loads((a.build/'result.json').read_text())
    binary = a.build/'small_sft50_pm_collector'
    if (not proof['passed'] or proof.get('sampling_period_ns') != 10000000
            or proof.get('decode_poll_ms') != 100
            or hashlib.sha256(binary.read_bytes()).hexdigest() != proof['binary_sha256']):
        raise ValueError('Successful unchanged-cadence deferred collector CPU proof required')
    configure(build=a.build,extension=a.extension)(a.output,'optimized',attention_cache=True,
        fine_observer=True,snapshot_update17=a.screen_updates is None,screen_updates=a.screen_updates)
    (a.output/'capability.json').write_text(json.dumps(permission,indent=2)+'\n')
