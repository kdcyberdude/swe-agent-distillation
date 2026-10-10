"""Default-off existing original6 controller with bounded update6 traces."""
import argparse
import importlib.util
from pathlib import Path
import signal

HERE = Path(__file__).resolve().parent
PREFIX = "sft31-current-replica32-backward-profile-resume-20261010-"
def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec); spec.loader.exec_module(module)
    return module
worker = load(HERE / (PREFIX + "worker-v2.py"), "current_replica_update6_observer")
current = load(HERE / "sft31-current-replica-original6-training-resume-20261010-controller-v2.py", "frozen_replica_original6_controller")
ROOT, PREP, AP, require = worker.ROOT, worker.PREP, worker.AP, worker.require
SEAMS = (
    ("sft31-current-replica-original6-training-resume-20261010-entry-v2.py", PREFIX + "worker-v2.py"),
    ("<=2*2**30,'Bounded2GiB retained pair artifacts'", "<=4*2**30,'Bounded4GiB complete-update profile artifacts'"),
    ("REPLICA_ORIGINAL6_SINGLE_COMPLETED_PENDING_CPU_STATE_AND_NATIVE_TERMINAL_PILOT", "REPLICA32_UPDATE6_PROFILE_DIAGNOSTIC_COMPLETE_NO_PERFORMANCE_PROMOTION"),
    ("'limits':'One raw replica32 candidate", "'diagnostic_timing':True,'profile_update':6,'wire_bandwidth_known':False,'limits':'One raw replica32 candidate"),
    ("No observer, early coststop hooks or native training rerun.", "Passive complete update6 observation; no early coststop hooks or native training rerun."),
    ("        write(output/'result.json',", "        require(sum(p.stat().st_size for p in output.rglob('*') if p.is_file())<=4*2**30,'Post-child4GiB artifact guard')\n        for rank in range(6):\n            companion=read(active/f'rank{rank}.critical-modules.json')\n            require(companion['original_methods_restored'] and companion['profile_update']==6\n                and companion['record_shapes'] is companion['profile_memory'] is False\n                and companion['tensor_values_captured']==companion['tensor_references_retained']==0\n                and companion['trace_bytes']==(active/f'rank{rank}.trace.json').stat().st_size\n                and companion['trace_bytes']<=512*2**20,'All6 complete update6 trace/companion lifecycle')\n        write(output/'result.json',"),
)
def controller_source():
    return worker.routed(current.controller_source(), SEAMS)
def run(output):
    scope={**vars(current.prior.grouped.original),'__file__':str(Path(__file__).resolve()),'PREP':PREP,'AP':AP,'admission':worker.admission}
    exec(compile(controller_source(),__file__+':same_lifetime_controller','exec'),scope)
    scope['controller'](output)
def main():
    parser=argparse.ArgumentParser();parser.add_argument('--run',action='store_true');parser.add_argument('--plan',type=Path);parser.add_argument('--output',type=Path)
    args=parser.parse_args()
    if not args.run:
        print('{"default_off":true,"framework_imports":0,"GPU_calls":0}');return
    require(args.plan==AP and args.output,'Exact held allsix update6 diagnostic controller')
    signal.signal(signal.SIGALRM,lambda *_:(_ for _ in ()).throw(TimeoutError('Whole690s update6 observer controller')));signal.alarm(690)
    try:run(args.output)
    finally:signal.alarm(0)
if __name__=='__main__':main()
