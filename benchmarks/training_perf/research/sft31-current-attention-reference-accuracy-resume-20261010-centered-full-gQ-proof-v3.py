"""Focused stdlib V3 repeat-helper and real generated-loop proof; zero framework/payload."""
import ast
import contextlib
import copy
import hashlib
import inspect
import io
import json
from pathlib import Path
import resource
import runpy
import signal
import sys
import time
import types

H = Path(__file__).resolve().parent; P = 'sft31-current-attention-reference-accuracy-resume-20261010-centered-full-gQ-'
WORKER = H/(P+'worker-v3.py'); PREP = H/(P+'preparation-v3.json'); OUTPUT = H/(P+'proof-v3.json')
began = time.monotonic(); logical = 0; checks = []
resource.setrlimit(resource.RLIMIT_AS,(512*2**20,512*2**20)); signal.alarm(60)


def read(path):
    global logical
    data = path.read_bytes(); logical += len(data); assert len(data) <= 4*2**20 and logical <= 32*2**20
    return data


def module(path,data):
    m = types.ModuleType('frozen_V3_source_proof'); m.__file__ = str(path)
    exec(compile(data,str(path),'exec'),m.__dict__); return m


def ok(name,value):
    assert value,name
    checks.append(name)


def reject(name,function):
    try: function()
    except ValueError: checks.append(name); return
    raise AssertionError(name)


class NoFramework:
    def find_spec(self,name,*_):
        if name.split('.')[0] in ('torch','triton','numpy','pynvml','transformers'): raise AssertionError('Framework forbidden in V3 proof')


sys.meta_path.insert(0,NoFramework())
source = read(WORKER); prep_data = read(PREP); plan = json.loads(prep_data); W = module(WORKER,source)
for ref in plan['sources']:
    data = read(Path(ref['path'])); ok('pin:'+Path(ref['path']).name,len(data) == ref['bytes'] and hashlib.sha256(data).hexdigest() == ref['sha256'])
ok('registry_exact',plan['source_sha256'] == {r['path']:r['sha256'] for r in plan['sources']})
ok('all_default_off_and_held',plan['default_off'] and not plan['dispatch_allowed'] and not plan['dispatch_eligible'] and not any(plan['qualification'].values()))
argv = sys.argv; capture = io.StringIO(); sys.argv = [str(WORKER)]
try:
    with contextlib.redirect_stdout(capture): runpy.run_path(str(WORKER),run_name='__main__')
finally: sys.argv = argv
ok('actual_defaultoff_no_framework_payload',json.loads(capture.getvalue()) == {'default_off':True,'framework_GPU_calls':0,'payload_bytes_read':0})
logical += len(prep_data)+plan['V2_worker']['bytes']; assert logical <= 32*2**20
scope = W.infrastructure(0.0)
ok('private_V2_function_forks_and_inverses_compile',scope['ENTRY'] == WORKER and scope['PREP'] == PREP and scope['JOB'] == W.JOB)
D_source = read(Path(plan['D_worker']['path'])); D = module(Path(plan['D_worker']['path']),D_source)
private = scope['inherited_admission'](D,D_source.decode())
ok('private_D_second_tile_binding',private.__globals__['TILES'] == W.TILES and D.TILES != W.TILES)
private.__globals__['sha'] = lambda path:'pinned:'+path.name
job = dict(label=W.JOB,source_sha256={**plan['source_sha256'],str(W.PREP):'pinned:'+W.PREP.name,str(W.AP):'pinned:'+W.AP.name},
    command=plan['held_command'],kind='diagnostic',gpus=[1],cpu_threads=1,worker_threads=1,max_ram_gib=4,timeout_seconds=90,
    max_gpu_memory_mib={'1':5120},environment={},max_artifact_bytes=64*2**20)
output = W.ROOT/'benchmarks/results/training_perf/gpu_queue/jobs'/W.JOB/'worker'
queue = private.__globals__['queue_contract']; queue(plan,output,job,actual_runtime=False); ok('actual_private_V3_queue_namespace_resources',True)
for key,value in [('max_artifact_bytes',16*2**20),('gpus',[0]),('timeout_seconds',120),('cpu_threads',2)]:
    bad = copy.deepcopy(job); bad[key] = value
    reject('actual_queue_reject_'+key,lambda bad=bad:queue(plan,output,bad,actual_runtime=False))
ok('second_tile_only_four_calls',plan['tiles'] == W.TILES and plan['repeats'] == 2 and plan['cost']['full_native_calls_max'] == plan['cost']['full_centered_gQ_calls_max'] == 2)
one_group = 2*4*900*512*2 + 2*1924*512*4 + 4*900*512*4 + 4*900*512*2
ok('retained_tensor_byte_bound52625408',2*one_group == plan['cost']['retained_repeat_tensor_bytes_max'] == 52625408)
ok('unchanged_fixture_reference_onepass',plan['fixture']['bytes']+plan['reference']['bytes'] == plan['cost']['fresh_payload_bytes'] == 567411672)

# Exercise the ACTUAL new helper, with the actual pinned metric signature.
base = module(Path(plan['original_operation_source']['path']),read(Path(plan['original_operation_source']['path'])))
signature = inspect.signature(base.errors); torch_token = object(); calls = []; bad_component = None


class Tensor:
    def __init__(self,name,value,digest): self.name=name; self.value=value; self.digest=digest
    def float(self): return self
    def square(self): return self
    def mean(self): return self
    def sqrt(self): return self
    def item(self): return self.value
    def __getitem__(self,index): return self


def metric_spy(torch,current,first,*,paired):
    signature.bind(torch,current,first,paired=paired)
    assert torch is torch_token and paired is True
    calls.append(current.name)
    bad = current.name == bad_component
    return dict(finite=True,passed=not bad,relative_L2=2e-6 if bad else 0.0,coordinate_failures=int(bad),
        row_failures=0,exact_zero_rows=0,exact_zero_row_failures=0,first32_coordinate_outliers=[[0]] if bad else [])


spy = types.SimpleNamespace(errors=metric_spy,represented_digest=lambda value,torch:value.digest)
first = {n:Tensor(n,1.0,'same:'+n) for n in W.COMPONENTS}; current = {n:Tensor(n,1.0,'same:'+n) for n in W.COMPONENTS}
current['native_gK'].digest = 'diagnostic_hash_change'
result = W.repeat_metrics(torch_token,spy,first,current)
ok('actual_repeat_helper_all_six_real_signature_bound',calls == list(W.COMPONENTS))
ok('actual_hash_difference_not_numerical_error',result['floating_repeat_screen_pass'] and result['first_hash_differing_component'] == 'native_gK' and result['first_significant_floating_failure_component'] is None)
bad_component = 'native_gV'; current[bad_component].value = 1.01; calls.clear()
result = W.repeat_metrics(torch_token,spy,first,current)
ok('actual_floating_failure_recorded_without_exception',not result['floating_repeat_screen_pass'] and result['first_significant_floating_failure_component'] == 'native_gV')
outlier = result['metrics']['native_gV']['significant_coordinate_outliers'][0]
ok('actual_significant_outlier_values_original_allowance',outlier['index'] == [0] and outlier['first'] == 1.0 and outlier['current'] == 1.01 and outlier['unchanged_coordinate_limit'] == 2e-6)
ok('actual_causal_stage_unknown',result['internal_causal_stage'] == 'UNKNOWN')
reject('actual_missing_component_structural_reject',lambda:W.repeat_metrics(torch_token,spy,first,{k:v for k,v in current.items() if k != 'native_Y'}))

# Execute the real private loop AST with scalar tile spies: both records exist
# before any repeat decision. This does not execute a training/attention operation.
node = ast.parse(scope['_private_run_source']).body[0]
run_try = next(n for n in node.body if isinstance(n,ast.Try))
loop = next(n for n in run_try.body if isinstance(n,ast.For) and 'plan[\'tiles\']' in ast.unparse(n.iter))
observed_indices = []; report = {'cases':[]}; repeat_calls = []
def tile_spy(*args):
    observed_indices.append(args[-3]); return {'row_id':[0,21,1298]}, {'retained':object()}
def loop_repeat_spy(*args):
    assert len(report['cases']) == 2 and [x['repeat'] for x in report['cases']] == [0,1]
    repeat_calls.append(True); return {'floating_repeat_screen_pass':False}
local = dict(plan=plan,higher={'rows':[{'row_id':[0,21,1298]}]},retained={'cases':[{'row_id':[0,21,1298],'FP32_incoming_sha256':'same'}]*2},
    first=None,tensors=None,require=W.require,report=report,run_tile=tile_spy,repeat_metrics=loop_repeat_spy,
    buffers={'1.gQ':'second_original_captured_row'},torch=None,native=None,candidate=None,base=None,base_source=None,D=None,selected=None,
    full=None,full_reference=None,whole_rms=None)
exec(compile(ast.fix_missing_locations(ast.Module(body=[loop],type_ignores=[])),'actual_private_repeat_loop','exec'),local)
ok('actual_second_tile_loop_both_records_before_repeat',len(report['cases']) == 2 and repeat_calls == [True] and report['repeat_localization']['floating_repeat_screen_pass'] is False)
ok('actual_loop_does_not_use_first_tile_capture',observed_indices == ['second_original_captured_row']*2)
ok('actual_loop_releases_both_tensor_groups',local['first'] is None and local['tensors'] is None)
tile_node = ast.parse(scope['_private_tile_source']).body[0]
increments = [n for n in ast.walk(tile_node) if isinstance(n,ast.AugAssign) and isinstance(n.target,ast.Subscript) and ast.unparse(n.target.value) == '_operation_counts']
ok('actual_four_operation_progress_counter_seams',len(increments) == 4 and {n.target.slice.value for n in increments} == {'native_started','native_returned','centered_started','centered_returned'})
progress = dict(native_started=0,native_returned=0,centered_started=0,centered_returned=0); retained_report = {'actual_operation_counts':progress}
native_start = next(n for n in increments if n.target.slice.value == 'native_started')
exec(compile(ast.fix_missing_locations(ast.Module(body=[native_start],type_ignores=[])),'actual_native_counter','exec'),{'_operation_counts':progress})
ok('actual_started_progress_shared_with_failure_report',retained_report['actual_operation_counts'] == dict(native_started=1,native_returned=0,centered_started=0,centered_returned=0))
ok('actual_counter_reference_in_report_and_call_caps',"report['actual_operation_counts'] = _operation_counts" in scope['_private_run_source'] and "['native_started'] <= 2" in scope['_private_tile_source'] and "['centered_started'] <= 2" in scope['_private_tile_source'])
ok('actual_no_exact_repeat_rejection_in_generated_run','Exact native and full centered two-repeat identity' not in scope['_private_run_source'])
ok('actual_finally_releases_retained_repeat_tensors','cpu = first = tensors = None' in scope['_private_run_source'])
ok('whole_V3_guard_covers_factory','done.wait(60)' in source.decode() and 'began = _whole_start' in scope['_private_run_source'])

result = dict(status='SECOND_TILE_REPEAT_LOCALIZATION_STDLIB_SOURCE_PROOF_PASS_RUNTIME_AND_NUMERICS_HELD',
    checks=checks,check_count=len(checks),logical_small_source_metadata_bytes=logical,CPU_seconds=time.monotonic()-began,
    worker=plan['worker'],preparation={'path':str(PREP),'bytes':len(prep_data),'sha256':hashlib.sha256(prep_data).hexdigest()},
    framework_GPU_calls=0,retained_tensor_payload_bytes_read=0,AP_MF_dispatches=0,qualification=plan['qualification'],
    proof_scope='Actual private function inverses, private D queue/tile binding, real repeat helper with signature-bound scalar spies and actual generated append-before-check loop. No CUDA, numeric output comparison or runtime eligibility proof.')
body = json.dumps(result,indent=2,allow_nan=False)+'\n'; assert len(body.encode()) <= 2**20
OUTPUT.write_text(body); signal.alarm(0)
print(json.dumps({'status':result['status'],'checks':len(checks),'bytes':logical,'seconds':result['CPU_seconds'],'proof_sha256':hashlib.sha256(body.encode()).hexdigest()}))
