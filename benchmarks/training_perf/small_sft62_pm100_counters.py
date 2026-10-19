"""Same full model and byte guards;100ms PM intervals, original online decoding."""
import argparse
import hashlib
import json
from pathlib import Path
from types import FunctionType, SimpleNamespace

import small_sft62_all_rms_counters as original

HERE = Path(__file__).parent


def controller_source():
    source = original.controller_source()
    before = ('                snapshot = base.sample(base.LAB)\n'
              '                for rank in range(6):\n')
    after = ('                snapshot = base.sample(base.LAB)\n'
             '                pids.update(read(path)["pid"] for path in output.glob("rank*.runner.json"))\n'
             '                for rank in range(6):\n')
    if source.count(before) != 1: raise ValueError('Original owner monitor seam changed')
    # Runner IDs are written before importing torch or creating CUDA contexts.
    # Refresh after the slow snapshot so newly started OWN ranks are recognized.
    # All graphics/UUID/lease/type/foreign-owner gates remain unchanged.
    return source.replace(before,after,1)


def reader_source(*,screen):
    source = original.reader_source(screen=screen)
    if screen:
        if source.count('10_000_000') != 1: raise ValueError('Original screen cadence changed')
        source = source.replace('10_000_000','100_000_000',1)
    return source


def configure(*,build,extension,baseline=False):
    def load(path,name):
        if not baseline and path.name == 'small_sft50_counter_windows.py':
            path = HERE/'small_sft62_pm100_readout.py'
        return original.observer.load(path,name)
    legacy = SimpleNamespace(**{**vars(original.ORIGINAL),'load':load})
    scope = dict(original.configure.__globals__,controller_source=controller_source,
        reader_source=original.reader_source if baseline else reader_source,
        observer=SimpleNamespace(**{**vars(original.observer),'load':load}),ORIGINAL=legacy)
    return FunctionType(original.configure.__code__,scope,'configure_pm100')(build=build,extension=extension)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--extension',type=Path,required=True)
    p.add_argument('--build',type=Path,required=True)
    p.add_argument('--screen-updates',type=int,choices=(2,))
    p.add_argument('--baseline',action='store_true')
    a = p.parse_args()
    permission = original.capability();original.validate_extension(a.extension)
    proof = json.loads((a.build/'result.json').read_text())
    binary = a.build/'small_sft50_pm_collector'
    expected = 10000000 if a.baseline else 100000000
    if (not proof['passed'] or proof.get('sampling_period_ns',10000000) != expected
            or hashlib.sha256(binary.read_bytes()).hexdigest() != proof['binary_sha256']
            or not a.baseline and proof.get('trailing_guard_ns') != 10000000000):
        raise ValueError('Successful matching-cadence original CPU build required')
    configure(build=a.build,extension=a.extension,baseline=a.baseline)(a.output,'optimized',
        attention_cache=True,fine_observer=True,snapshot_update17=a.screen_updates is None,
        screen_updates=a.screen_updates)
    (a.output/'capability.json').write_text(json.dumps(permission,indent=2)+'\n')
