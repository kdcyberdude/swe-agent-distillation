"""CPU43/source-only root guard proof; never enters admission/resource gates."""
import ast
import contextlib
import copy
import hashlib
import importlib.util
import io
import json
from pathlib import Path
import resource
import subprocess
import sys
import time

resource.setrlimit(resource.RLIMIT_AS, (512 * 2**20, 512 * 2**20))
HERE = Path(__file__).resolve().parent
PREFIX = 'baseline32k-large-SFT600-observer-'
OUT = HERE / (PREFIX + 'root-CPUproof-v1.json')
BEGAN = time.monotonic(); CHECKS = []
spec = importlib.util.spec_from_file_location('CPU_root_SFT_capacity_guards', HERE / (PREFIX + 'root-v1.py'))
root = importlib.util.module_from_spec(spec); spec.loader.exec_module(root)


def check(value, message):
    assert value, message
    CHECKS.append(message)


def rejects(function, message):
    try:
        function()
    except ValueError:
        CHECKS.append(message)
    else:
        raise AssertionError(message)


fixed = root.pinned_sources()
check(all(root.sha(name) == digest for name, digest in fixed.items()),
      'Six frozen integration pins and exact retained native/full-content metadata pins match')
plan = root.read(root.worker.PREP)
retained_review = root.read(root.NATIVE_REVIEW)
full = root.read(root.FULL_PROOF)
check(retained_review['passed'] is True and len(retained_review['additional_source_sha256']) == 207,
      'Exact existing native installed-endpoint review reused; endpoint payloads not read by proof')
owners = dict(active_lab_jobs=[], gpus={rank:dict(uuid=value, owners=[dict(type='G',pid=1)])
    for rank,value in enumerate(plan['GPU_UUIDs'])})
queue = dict(running=[], pending=[], orphaned_jobs=[])
stat, boot = full['after_stat'], full['boot_id']
free = root.PASSIVE_RESERVE + root.DIAGNOSTIC_RESERVE + root.HEADROOM
def guard(plan=plan, owners=owners, queue=queue, full=full, stat=stat, boot=boot, free=free):
    root.validate_current(plan, owners, queue, full, stat, boot, free)
guard()
check(True, 'Actual scalar root resource/owner/queue/model-stat/boot/storage guard accepts exact metadata fixture')
mutations = 0
for field in ('worker_seconds', 'controller_seconds', 'cpu_threads', 'host_max_ram_gib', 'allocator_bytes'):
    bad = copy.deepcopy(plan); bad['cost'][field] = '__MUTATED__'
    rejects(lambda bad=bad:guard(plan=bad), 'Actual resource guard rejects cost.' + field); mutations += 1
for field in ('timeout_seconds', 'GPU_UUIDs'):
    bad = copy.deepcopy(plan); bad[field] = '__MUTATED__'
    rejects(lambda bad=bad:guard(plan=bad), 'Actual resource guard rejects ' + field); mutations += 1
for rank in range(6):
    bad = copy.deepcopy(owners); bad['gpus'][rank]['owners'][0]['type'] = 'C'
    rejects(lambda bad=bad:guard(owners=bad), 'Actual guard rejects compute owner on GPU' + str(rank)); mutations += 1
bad = copy.deepcopy(owners); bad['active_lab_jobs'] = ['owned']
rejects(lambda:guard(owners=bad), 'Actual guard rejects registered active lab work'); mutations += 1
bad = copy.deepcopy(owners); bad['gpus'][5]['uuid'] = 'wrong'
rejects(lambda:guard(owners=bad), 'Actual guard rejects physical UUID mismatch'); mutations += 1
for field in queue:
    bad = copy.deepcopy(queue); bad[field] = ['owned']
    rejects(lambda bad=bad:guard(queue=bad), 'Actual guard rejects queue.' + field); mutations += 1
for field in ('model_path', 'status', 'stable_identity', 'original_full_hash_matches', 'sha256', 'boot_id'):
    bad = copy.deepcopy(full); bad[field] = '__MUTATED__'
    rejects(lambda bad=bad:guard(full=bad), 'Actual model proof guard rejects ' + field); mutations += 1
for field in stat:
    bad = dict(stat); bad[field] += 1
    rejects(lambda bad=bad:guard(stat=bad), 'Actual model proof guard rejects stat.' + field); mutations += 1
rejects(lambda:guard(free=free-1), 'Actual guard rejects reserve/headroom short by one byte'); mutations += 1
job = root.manifest(plan)
check(job['gpus'] == list(range(6)) and job['timeout_seconds'] == 600
      and job['cpu_threads'] == 26 and job['worker_threads'] == 4 and job['max_ram_gib'] == 128
      and job['kind'] == 'diagnostic' and job['command'][1] == str(HERE/(PREFIX+'controller-v1.py'))
      and job['max_gpu_memory_mib'] == {str(rank):31744 if rank in (0,1,5) else 24064 for rank in range(6)},
      'Exact current native queue protocol/all6 resource caps and new controller route')
native_write, native_sha, written = root.worker.write, root.sha, []
try:
    root.worker.write = lambda path,value:written.append((path,value))
    root.sha = lambda path:'b'*64
    path = HERE/'CPU_metadata_descriptor_not_written.json'
    check(root.write(path,{'CPU_fixture':True}) == dict(path=str(path.resolve()),sha256='b'*64)
          and written == [(path,{'CPU_fixture':True})],
          'Actual root exclusive-write adapter returns review descriptor; memory sink writes no file')
finally:
    root.worker.write, root.sha = native_write, native_sha
tree = ast.parse(Path(root.__file__).read_text())
admit = next(node for node in tree.body if isinstance(node,ast.FunctionDef) and node.name == 'admit')
lease = next(node for node in admit.body if isinstance(node,ast.With))
check(isinstance(lease.items[0].context_expr, ast.Call)
      and lease.items[0].context_expr.func.id == 'reservation'
      and any(isinstance(node,ast.Call) and isinstance(node.func,ast.Name) and node.func.id == 'validate_current'
              for node in ast.walk(lease)), 'Actual existing reservation scope encloses current-state guard and admission writes')
check(not any(isinstance(node,(ast.Import,ast.ImportFrom)) and
              any(alias.name.split('.')[0] in ('torch','transformers','numpy','pynvml') for alias in node.names)
              for node in ast.walk(tree)), 'Root helper source imports no tensor/framework/NVML library')
argv = sys.argv
try:
    sys.argv = ['CPU_default_off']
    with contextlib.redirect_stdout(io.StringIO()) as output:
        root.main()
    check(json.loads(output.getvalue()) == dict(default_off=True,authority_calls=0,GPU_framework_calls=0),
          'Actual root default-off exits before current-state/admission calls')
    sys.argv = ['CPU_wrong_admission_affinity', '--admit']
    rejects(root.main, 'Actual --admit ingress rejects proof CPU43 before authority/resource calls')
finally:
    sys.argv = argv
result = subprocess.run([sys.executable,'-B',root.__file__,'--help'],capture_output=True,text=True,timeout=10)
check(result.returncode == 0, 'Actual root help exits without current-state/admission calls')
check(not any(name.split('.')[0] in ('torch','transformers','numpy','pynvml') for name in sys.modules),
      'Entire proof imports no framework/NVML')
check(all(root.sha(name) == digest for name,digest in fixed.items()), 'Six frozen files/prerequisites unchanged after guard proof')
pins = dict(fixed)
pins.update({str(Path(root.__file__).resolve()):root.sha(root.__file__), str(Path(__file__).resolve()):root.sha(__file__)})
elapsed = time.monotonic()-BEGAN
check(elapsed < 120, 'CPU-only source proof120s bound')
receipt = dict(schema='baseline32k_large_SFT600_observer_root_CPUproof_v1', passed=True, checks=CHECKS,
    protected_mutations=mutations, source_sha256=pins, cpu=43, elapsed_seconds=elapsed,
    peak_RSS_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss, framework_imports=0, GPU_calls=0,
    AP_or_dispatch=False, actual_scalar_guard_functions_exercised=True,
    actual_owner_lease_queue_gates_exercised=False, model_or_input_payload_reads=False,
    diagnostic_stage=root.worker.STAGE, numerical_qualified=False, performance_overhead_qualified=False,
    ten_minute_qualified=False, unknowns=['Fresh actual owner/lease/queue/storage state awaits root admission',
        'Actual PrefixStore/CUDA event and native F/B capture/overhead awaits bounded runtime screen'])
OUT.write_text(json.dumps(receipt,separators=(',',':'),allow_nan=False)+'\n')
print(json.dumps(dict(passed=True,checks=len(CHECKS),protected_mutations=mutations,elapsed_seconds=elapsed,
    proof_sha256=root.sha(OUT), proof_bytes=OUT.stat().st_size)))
