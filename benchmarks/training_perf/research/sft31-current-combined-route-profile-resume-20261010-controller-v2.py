"""Original-six profiler controller; diagnostic artifacts remain separately bounded."""
import hashlib
import importlib.util
import json
from pathlib import Path

HERE=Path(__file__).resolve().parent
PREFIX='sft31-current-combined-route-profile-resume-20261010-'
OLD='sft31-current-P2P-fused-pack-sustained-resume-20261010-integration-ready-fix-'
_path=HERE/(OLD+'controller-v4.py')
if hashlib.sha256(_path.read_bytes()).hexdigest()!='4d509ec3f8b1fcd005bffd4e21e99b96abddc27260a0f6d46680790056c66a05':raise ValueError('Frozen original controller')
_spec=importlib.util.spec_from_file_location('profile_Ready_V4_controller',_path)
_ready=importlib.util.module_from_spec(_spec);_spec.loader.exec_module(_ready)


def verify_profile(active,plan,result):
    require(result['measured_loop']['profiling_diagnostic'] and result['measured_loop']['comparable_with_unprofiled'] is False,'Instrumented metrics explicitly diagnostic')
    for rank,report in enumerate(result['per_rank']):
        require([row['profiled'] for row in report['rows']]==plan['expected_profile_counts']['profiled_rows_by_rank'],
            'Full original warm/reset/Adam1..6 with only Adam1 profiled')
        directory=active/'combined-route-profile'/f'rank{rank}'
        require(sum(path.stat().st_size for path in directory.rglob('*') if path.is_file())<=worker.ARTIFACT_CAP,'Per-rank128MiB profiler artifacts')
        ledger=worker.read(directory/'ledger.json');trace=directory/'Adam1.trace.json'
        require(ledger['rank']==rank and ledger['GPU_UUID']==plan['GPU_UUIDs'][rank] and ledger['completed']
            and ledger['methods_restored'] and ledger['failures']==[] and ledger['diagnostic_only']
            and ledger['comparable_with_unprofiled'] is False and 0<ledger['trace_bytes']==trace.stat().st_size<=worker.TRACE_CAP
            and ledger['trace_sha256']==worker.sha(trace) and len(ledger['calls'])<=worker.CALL_CAP,
            'Actual all-rank source scopes, quota/hash and observer cleanup')
        calibration=worker.read(active/f'rank{rank}.sparse-calibration-ledger.json')
        require(calibration['passed'] and calibration['rank']==rank and calibration['trace_bytes']<=256*1024,'Actual tiny sparse annotation/kernel correlation calibration before training')
    # Trace parsing/accounting is a separate bounded CPU readout, never summed nested profiler tables.


_source=_ready.worker.seams.change(_ready._ready_source,(
    ("PREFIX = '"+OLD+"'","PREFIX = '"+PREFIX+"'"),
    ("worker = load(HERE / (PREFIX + 'worker-v4.py'),","worker = load(HERE / (PREFIX + 'worker-v2.py'),"),
    ("(worker.CB + 'worker-v1.py', PREFIX + 'worker-v4.py')","(worker.CB + 'worker-v1.py', PREFIX + 'worker-v2.py')"),
    ("    loop = result['measured_loop']","    verify_profile(active,plan,result)\n    loop = result['measured_loop']")))
exec(compile(_source,__file__+':whole_original_controller_profile_inverse','exec'),globals())
