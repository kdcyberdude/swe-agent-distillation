"""Original bounded five-metric controller with the qualified all-six RMS recipe."""
import argparse
import hashlib
import inspect
import json
import os
from pathlib import Path
import stat

import small_sft62_sustained as observer
from small_sft62_attention_run import validate_extension
from small_sft62_sustained_worker import replace_exact

HERE = Path(__file__).resolve().parent
ORIGINAL = observer.load(HERE/'research/small_sft20_sustained_controller_v4.py','sft62_counter_original')


def capability():
    fields = dict(line.split(':',1) for line in Path('/proc/driver/nvidia/capabilities/profiler-device').read_text().splitlines() if ':' in line)
    minor = int(fields['DeviceFileMinor'])
    node = Path('/dev/nvidia-caps')/f'nvidia-cap{minor}'
    if not node.exists() or not stat.S_ISCHR(node.stat().st_mode) or not os.access(node,os.R_OK):
        raise PermissionError('Existing profiler-device permission required; do not retry a denied profiler')
    return dict(uid=os.getuid(),node=str(node),readable=True,
                device_file_modify=int(fields['DeviceFileModify']))


def controller_source():
    return replace_exact(inspect.getsource(ORIGINAL.controller), [
        ('candidate == "hybrid"','candidate == "optimized"'),
        ('        command = [str(ROOT / "benchmarks/.venv/bin/torchrun"), "--standalone", "--nproc-per-node=6", "--",\n'
         '                   str(HERE.parent / "small_sft20_sustained_worker_v4.py"), "--output", str(output), "--candidate", candidate, "--seconds", "600", "--observed"]\n'
         '        if attention_cache:\n            command.append("--attention-cache")\n'
         '        if snapshot_update17:\n            command.append("--snapshot-update17")\n'
         '        if fine_observer:\n            command.append("--fine-observer")\n',
         '        command = [str(ROOT / "benchmarks/.venv/bin/torchrun"), "--standalone", "--nproc-per-node=6", "--",\n'
         '                   str(_WORKER), "--output", str(output), "--candidate", candidate,\n'
         '                   "--attention-cache", "--resident-cache", "--compressible-extension", str(_EXTENSION)]\n'),
        ('small_sft20_pm_collector','small_sft50_pm_collector'),
        ('        require(trainer.returncode == 0 and released, "Sustained trainer did not complete")\n',
         '        require(trainer.returncode == 0 and released, "Sustained trainer did not complete")\n'
         '        time.sleep(15)  # Original prospective stopped-counter trailing guard, outside ROI.\n'),
        ('all_windows_over_20_pct=report["all_windows_over_20_pct"]',
         'all_windows_over_62_pct=report["all_windows_over_62_pct"]'),
    ])


def reader_source(*,screen):
    function = ORIGINAL.screen_analyze if screen else ORIGINAL.analyze
    edits = [('value.get("fine_observer_version") == 3','value.get("fine_observer_version") == 4'),
             ('value.get("grouped_scope_size") == 3','value.get("grouped_scope_size") == 1')]
    if screen:
        edits += [
            ('value["retained_event_count"] == 152 and len(events) == 76',
             'value["retained_event_count"] == 568 and len(events) == 284'),
            ('len(current) == 38','len(current) == 142'),
            ('fine_observer_version=3, grouped_scope_size=3, records_per_update=38',
             'fine_observer_version=4, grouped_scope_size=1, records_per_update=142'),
            ('        samples = five.validate_raw_five(records)',
             '        records = _prefix_records(records)\n        samples = five.validate_raw_five(records)'),
            ('all_windows_over_20_pct=False','all_windows_over_62_pct=False')]
    else:
        edits += [('records_per_update = 38','records_per_update = 142'),
                  ('threshold_pct=20','threshold_pct=62'),
                  ('all_windows_over_20_pct=complete and all(row["MFU_lower_pct"] > 20',
                   'all_windows_over_62_pct=complete and all(row["MFU_lower_pct"] > 62')]
    return replace_exact(inspect.getsource(function),edits)


def configure(*,build,extension):
    prefix = observer.load(HERE/'research/small_sft50_counter_windows.py','sft62_counter_prefix')
    original_load = ORIGINAL.load
    def selected(path,name):
        if path.name == 'small_sft20_counter_windows.py':
            path = HERE/'research/small_sft50_counter_windows.py'
        return original_load(path,name)
    scope = dict(vars(ORIGINAL),BUILD=build,_WORKER=HERE/'small_sft62_all_rms_observed_worker.py',
                 _EXTENSION=extension,load=selected,_prefix_records=prefix.prefix_records)
    for screen in (False,True):
        name = 'screen_analyze' if screen else 'analyze'
        exec(compile(reader_source(screen=screen),__file__+':'+name,'exec'),scope)
        original_reader = scope[name]
        def checked(output,uuids,reader=original_reader):
            result = reader(output,uuids)
            states = [json.loads((output/f'rank{rank}.training-state.json').read_text()) for rank in range(6)]
            if len(states[0]['tensors']) != 400 or any(row['tensors'] != states[0]['tensors'] for row in states[1:]):
                raise ValueError('All400 finite final state replicas required')
            if observer.model_binary_paths(output):
                raise ValueError('No model/adapter/Adam binary exports allowed')
            result.update(finite_replica_state_tensors=400,model_binaries_written=0)
            return result
        scope[name] = checked
    exec(compile(controller_source(),__file__+':controller','exec'),scope)
    return scope['controller']


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--extension',type=Path,required=True)
    p.add_argument('--build',type=Path,required=True)
    p.add_argument('--screen-updates',type=int,choices=(2,))
    a = p.parse_args()
    permission = capability()
    validate_extension(a.extension)
    proof = json.loads((a.build/'result.json').read_text())
    binary = a.build/'small_sft50_pm_collector'
    if not proof['passed'] or hashlib.sha256(binary.read_bytes()).hexdigest() != proof['binary_sha256']:
        raise ValueError('Actual unchanged successful collector CPU build required')
    configure(build=a.build,extension=a.extension)(a.output,'optimized',attention_cache=True,
        fine_observer=True,snapshot_update17=a.screen_updates is None,screen_updates=a.screen_updates)
    (a.output/'capability.json').write_text(json.dumps(permission,indent=2)+'\n')
