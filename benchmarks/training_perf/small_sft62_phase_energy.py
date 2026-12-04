"""Keep whole-update NVML energy; leave optional per-phase energy explicitly unmeasured."""
import inspect
import json
import linecache
from pathlib import Path

from small_sft62_sustained_worker import replace_exact

EDITS=[
    ('                arithmetic.phase = "forward"\n                phase_start = energy.snapshot()\n',
     '                arithmetic.phase = "forward"\n                phase_start = time.perf_counter()\n'),
    ('                phase_energy["forward"].append(energy.interval(phase_start, energy.snapshot()))\n',
     '                phase_energy["forward"].append(_phase_energy_record(energy, phase_start, time.perf_counter()))\n'),
    ('                arithmetic.phase = "backward"\n                phase_start = energy.snapshot()\n',
     '                arithmetic.phase = "backward"\n                phase_start = time.perf_counter()\n'),
    ('                phase_energy["backward"].append(energy.interval(phase_start, energy.snapshot()))\n',
     '                phase_energy["backward"].append(_phase_energy_record(energy, phase_start, time.perf_counter()))\n'),
    ('    if world > 1:\n        dist.destroy_process_group()\n',
     '    _phase_energy_record.write(args.output,rank)\n    if world > 1:\n        dist.destroy_process_group()\n')]


class Recorder:
    def __init__(self):self.calls=0

    def __call__(self,energy,start,end):
        self.calls+=1
        return dict(method='Per-phase energy not collected',seconds=end-start,
            per_gpu_joules={uuid:None for uuid in energy.handles},joules=None,mean_gpu_board_watts=None,
            scope='No per-phase energy query. Genuine native whole-update NVML counters and original independent continuous board-energy collection remain.')

    def write(self,output,rank):
        (output/f'rank{rank}.phase-energy.json').write_text(json.dumps(dict(
            phase_records=self.calls,omitted_phase_snapshot_calls=2*self.calls,
            whole_update_snapshots_unchanged=True,gradient_checks_and_hashes_unchanged=True,
            scope='Only four optional per-phase NVML snapshots per natural-document update replaced by host elapsed-time/unmeasured-energy records. No synthetic energy values. All original update-boundary/setup snapshots, gradient checks/hashes, GPU kernels/fences/communication/Adam retained; independent full-counter/energy cadence unchanged.'),indent=2)+'\n')


def transform(source):return replace_exact(source,EDITS)


def runner_source(source):
    return replace_exact(source,[('    runner.load = selected\n',
        '    runner.load = selected\n    _configure_phase_energy(runner)\n')])


def install_runner(runner):
    original_load=runner.load
    def load(path,name):
        module=original_load(path,name)
        if path.name in ('sft.py','baseline32k-native-sft-loop-v1.py'):
            source=transform(inspect.getsource(module.main));filename=str(path)+':whole-update-energy'
            linecache.cache[filename]=(len(source),None,source.splitlines(True),filename)
            scope={**module.main.__globals__,'_phase_energy_record':Recorder()}
            exec(compile(source,filename,'exec'),scope);module.main=scope['main']
        return module
    runner.load=load
