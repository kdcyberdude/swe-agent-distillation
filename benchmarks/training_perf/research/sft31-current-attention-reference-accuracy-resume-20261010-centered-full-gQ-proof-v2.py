"""Bounded actual source guards and exact-rational helper proof; no GPU/framework/payload."""
import ast
import contextlib
import copy
from decimal import Decimal
from fractions import Fraction
import hashlib
import io
import inspect
import json
from pathlib import Path
import runpy
import sys
import tempfile
import time
import types

HERE = Path(__file__).resolve().parent
PREFIX = 'sft31-current-attention-reference-accuracy-resume-20261010-centered-full-gQ-'
WORKER = HERE/(PREFIX+'worker-v2.py'); PREP = HERE/(PREFIX+'preparation-v2.json')
OUTPUT = HERE/(PREFIX+'proof-v2.json'); began = time.monotonic(); logical = 0; checks = []


def read(path):
    global logical
    data = path.read_bytes(); logical += len(data)
    assert len(data) <= 4*2**20 and logical <= 32*2**20
    return data


def module(path, data):
    m = types.ModuleType('frozen_full_gQ_source_proof'); m.__file__ = str(path)
    exec(compile(data, str(path), 'exec'), m.__dict__); return m


def ok(name, condition):
    assert condition, name
    checks.append(name)


def reject(name, function):
    try: function()
    except ValueError: checks.append(name); return
    raise AssertionError(name)


class NoFramework:
    def find_spec(self, fullname, *_):
        if fullname.split('.')[0] in ('torch', 'triton', 'numpy', 'pynvml', 'transformers'):
            raise AssertionError('Framework import in CPU source proof: '+fullname)


blocker = NoFramework(); sys.meta_path.insert(0, blocker)
source = read(WORKER); plan = json.loads(read(PREP)); W = module(WORKER, source)
for ref in plan['sources']:
    data = read(Path(ref['path']))
    ok('pin:'+Path(ref['path']).name, len(data) == ref['bytes'] and hashlib.sha256(data).hexdigest() == ref['sha256'])
ok('registry_exact', {r['path']: r['sha256'] for r in plan['sources']} == plan['source_sha256'])
ok('held_default_off', plan['default_off'] and not plan['dispatch_allowed'] and not plan['dispatch_eligible'] and not any(plan['qualification'].values()))
argv = sys.argv; sys.argv = [str(WORKER)]; capture = io.StringIO()
try:
    with contextlib.redirect_stdout(capture): runpy.run_path(str(WORKER), run_name='__main__')
finally: sys.argv = argv
ok('actual_default_off_framework_payload_zero', json.loads(capture.getvalue()) == {'default_off': True, 'framework_GPU_calls': 0, 'payload_bytes_read': 0})

D_source = read(Path(plan['D_worker']['path'])); D = module(Path(plan['D_worker']['path']), D_source)
private = W.inherited_admission(D, D_source.decode())
ok('actual_private_bindings_no_original_mutation', private.__globals__ is not D.__dict__ and private.__globals__['ENTRY'] == WORKER and D.ENTRY != WORKER)
queue = private.__globals__['queue_contract']; private.__globals__['sha'] = lambda p: 'pinned:'+p.name
output = W.ROOT/'benchmarks/results/training_perf/gpu_queue/jobs'/W.JOB/'worker'
job = dict(label=plan['job_label'], source_sha256={**plan['source_sha256'], str(W.PREP): 'pinned:'+W.PREP.name, str(W.AP): 'pinned:'+W.AP.name},
    command=plan['held_command'], kind='diagnostic', gpus=[1], cpu_threads=1, worker_threads=1, max_ram_gib=4,
    timeout_seconds=90, max_gpu_memory_mib={'1': 5120}, max_artifact_bytes=64*2**20, environment={})
queue(plan, output, job, actual_runtime=False); ok('actual_queue_exact_namespace_resources90s', True)
for key, value in [('label', 'wrong'), ('gpus', [0]), ('cpu_threads', 2), ('timeout_seconds', 60), ('max_ram_gib', 5), ('max_gpu_memory_mib', {'1': 6144}), ('environment', {'CUBLAS_WORKSPACE_CONFIG': ':4096:8'}), ('max_artifact_bytes', 16*2**20)]:
    bad = copy.deepcopy(job); bad[key] = value
    reject('queue_reject_'+key, lambda bad=bad: queue(plan, output, bad, actual_runtime=False))
bad = copy.deepcopy(job); bad['source_sha256']['extra'] = 'not_allowed'
reject('queue_reject_extra_source', lambda: queue(plan, output, bad, actual_runtime=False))
bad = copy.deepcopy(job); bad['command'][-1] = '{output}/worker'
reject('queue_reject_double_worker_output', lambda: queue(plan, output, bad, actual_runtime=False))

meta = {'tensors': {name: {'shape': shape} for name, shape in [('Q', [1,32,1924,512]), ('gQ', [1,32,1924,512]), ('K', [1,4,1924,512]), ('V', [1,4,1924,512]), ('gO', [1,1924,32,512])]}}
ranges = W.selections(meta)
ok('actual_141854720B_six_fixture_ranges', len(ranges) == 6 and sum(x[2] for x in ranges.values()) == 141854720)
ok('full_reference126091264B_total267945984B', 1*32*1924*512*4 == 126091264 and 141854720+126091264 == plan['cost']['extracted_numeric_bytes'])
ok('fresh_two_payload_pass567411672B', plan['fixture']['bytes']+plan['reference']['bytes'] == plan['cost']['fresh_payload_bytes'] == 567411672)
ok('eight_calls_only', len(plan['tiles'])*plan['repeats'] == plan['cost']['full_native_calls_max'] == plan['cost']['full_centered_gQ_calls_max'] == 4)
ok('original_tile_mapping', plan['tiles'] == D.TILES)
for tile in plan['tiles']:
    hs, he = tile['heads']; start, stop = tile['queries']; row = tile['row_id']
    ok('full_original_tile_'+str(hs), he-hs == 4 and row[1] in range(hs,he) and row[2] in range(start,stop) and tile['KV_head'] == hs//8 and tile['KV_stop'] == stop)
ok('source_live_virtual_tiles_no_physical_fit_claim', plan['kernel_footprint']['virtual_FP32_matrix_bytes_conservative'] == 7*32*512*4 == 458752 and plan['kernel_footprint']['compiled_registers'] is None and plan['kernel_footprint']['compiled_shared_bytes'] is None)

candidate = read(Path(plan['candidate']['path'])); nodes = {n.name: n for n in ast.parse(candidate).body if isinstance(n,ast.FunctionDef)}
helper = copy.deepcopy(nodes['_components']); helper.decorator_list = []


class Array:
    def __init__(self, data): self.data = data; self.matrix = bool(data and isinstance(data[0], list))
    def __getitem__(self, key):
        assert key in ((None, slice(None)), (slice(None), None))
        return Broadcast(self.data, row=key[0] is None)
    def operation(self, other, f):
        if self.matrix:
            return Array([[f(Fraction(x), Fraction(other.data[j] if other.row else other.data[i])) for j,x in enumerate(row)] for i,row in enumerate(self.data)])
        return Array([f(Fraction(x), Fraction(other.data[i])) for i,x in enumerate(self.data)])
    def __sub__(self, other): return self.operation(other, lambda a,b:a-b)
    def __mul__(self, other): return self.operation(other, lambda a,b:a*b)


class Broadcast:
    def __init__(self, data, row): self.data = data; self.row = row
    def __mul__(self, other): return other.operation(self, lambda a,b:a*b)


class TL:
    def sum(self, value, axis):
        if not value.matrix: return sum(value.data)
        if axis == 1: return Array([sum(row) for row in value.data])
        return Array([sum(row[j] for row in value.data) for j in range(len(value.data[0]))])


scope = {'tl': TL()}; exec(compile(ast.fix_missing_locations(ast.Module(body=[helper], type_ignores=[])), 'actual_components', 'exec'), scope)
k = [[3,4],[-1,7],[9,-2]]; v = [[2,8],[4,-3],[-6,1]]; incoming = [2,-1]
def components(probability):
    return scope['_components'](Array(k),Array(v),Array(k[0]),Array(v[0]),Array(incoming),Array(probability))
p = [Fraction(2,5),Fraction(2,5),Fraction(1,5)]; t, a_k, p_k = components(p)
centered = [a-t*b for a,b in zip(a_k.data,p_k.data)]
dp = [sum(x*y for x,y in zip(row,incoming)) for row in v]; u = sum(x*y for x,y in zip(p,dp))
ordinary = [sum(pi*(di-u)*row[j] for pi,di,row in zip(p,dp,k)) for j in range(2)]
ok('actual_helper_exact_normalized_centering_identity', centered == ordinary and any(centered))
p = [Fraction(1,2),Fraction(1,2),Fraction(1,10)]; t, a_k, p_k = components(p)
centered = [a-t*b for a,b in zip(a_k.data,p_k.data)]; u = sum(x*y for x,y in zip(p,dp))
ordinary = [sum(pi*(di-u)*row[j] for pi,di,row in zip(p,dp,k)) for j in range(2)]
ok('actual_helper_nonunit_P_limitation', centered != ordinary)
kernel = ast.get_source_segment(candidate.decode(), nodes['_centered'])
ok('actual_singleton_zero_only_gQ_source', 'if START + query == 0:' in kernel and 'tl.full((D,), 0, tl.float32)' in kernel and 'gK' not in kernel.split('if START + query == 0:')[1])
wrapper = ast.get_source_segment(candidate.decode(), nodes['centered_gQ'])
ok('actual_first_pivot_and_no_candidate_normalization', 'probability.argmax(-1)' in wrapper and 'probability /' not in wrapper and '.softmax(-1)' in wrapper)
ok('actual_runtime_spills_rejected_and_fusion_disabled', 'kernel.n_spills == 0 and kernel.n_regs <= 255' in wrapper and 'enable_fp_fusion=False' in wrapper and 'num_warps=8' in wrapper)
ok('no_full_difference_materialization', '32, num_warps=8' in wrapper and 'torch.unsqueeze' not in wrapper and 'explicit_global_difference_bytes=0' in wrapper)
base_source = read(Path(plan['original_operation_source']['path'])).decode()
base_metric = next(n for n in ast.parse(base_source).body if isinstance(n,ast.FunctionDef) and n.name == 'errors')
metric = ast.get_source_segment(base_source,base_metric); old = 'rms = r.square().mean().sqrt()'; replacement = 'rms = _whole_reference_gQ_rms'
ok('actual_absolute_metric_one_seam_inverse', metric.count(old) == 1 and metric.replace(old,replacement).replace(replacement,old) == metric)
ok('original_coordinate_row_zero_L2_policies_retained', all(text in metric for text in ('2 * ulp + 32 * torch.finfo(torch.float32).eps * rms', 'else 0.01', 'else 0.005', 'not bool(zero_fail.any())')))

# Invoke the REAL helper with a spy bound to the REAL pinned metric signature.
# The spy raises before tensor arithmetic. This detects the missing Torch defect.
base = module(Path(plan['original_operation_source']['path']), base_source.encode())
metric_signature = inspect.signature(base.errors)
class ReachedMetric(RuntimeError): pass
sentinels = [object() for _ in range(4)]
def intercepted_exec(code, globals):
    exec(code, globals)
    actual_signature = inspect.signature(globals['errors'])
    ok('actual_private_metric_signature_equals_pinned', actual_signature == metric_signature)
    def signature_spy(*args, **kwargs):
        actual_signature.bind(*args, **kwargs)
        assert len(args) == 3 and args[0] is sentinels[0] and args[1] is sentinels[1] and args[2] is sentinels[2] and kwargs == {'paired': False}
        raise ReachedMetric('before_any_tensor_operation')
    globals['errors'] = signature_spy
W.__dict__['exec'] = intercepted_exec
try:
    try: W.absolute_metric(sentinels[0], base, base_source, sentinels[1], sentinels[2], sentinels[3])
    except ReachedMetric: ok('actual_V2_helper_explicit_Torch_signature_bound', True)
    else: raise AssertionError('Metric spy was not reached')
finally: W.__dict__.pop('exec')
V1_path = HERE/(PREFIX+'worker-v1.py'); V1 = module(V1_path, read(V1_path))
V1.__dict__['exec'] = intercepted_exec
try:
    try: V1.absolute_metric(base, base_source, sentinels[1], sentinels[2], sentinels[3])
    except TypeError: ok('actual_V1_helper_missing_Torch_reproduced_without_framework', True)
    else: raise AssertionError('V1 missing argument defect not detected')
finally: V1.__dict__.pop('exec')
selected = module(Path(plan['selected_worker']['path']), read(Path(plan['selected_worker']['path'])))
ok('actual_selected_1percent_boundary_pass', selected.compare([Decimal('1.01')], [Decimal(1)], 120)['unchanged_0_01_row_failure_diagnostic'] is False)
ok('actual_selected_above1percent_fail', selected.compare([Decimal('1.010001')], [Decimal(1)], 120)['unchanged_0_01_row_failure_diagnostic'] is True)
ok('selected_zero_reference_unknown_gate', selected.compare([Decimal(0)], [Decimal(0)], 120)['unchanged_0_01_row_failure_diagnostic'] is None)

# Execute real final cleanup/exit with scalar APIs; retain original failures.
run_node = next(n for n in ast.parse(source).body if isinstance(n,ast.FunctionDef) and n.name == 'run')
run_try = next(n for n in run_node.body if isinstance(n,ast.Try))
final = compile(ast.fix_missing_locations(ast.Module(body=run_try.finalbody+run_node.body[-2:],type_ignores=[])), 'actual_finally', 'exec')
cuda = types.SimpleNamespace(is_initialized=lambda:True, synchronize=lambda:None, empty_cache=lambda:None, memory_allocated=lambda:0)
fake = types.SimpleNamespace(cuda=cuda,_C=types.SimpleNamespace(_cuda_clearCublasWorkspaces=lambda:None))
def fail_restore(*_): raise OSError('secondary_restore_failure')
with tempfile.TemporaryDirectory(prefix='centered-full-gQ-source-proof-') as temporary:
    def cleanup_scope(name, primary, restore):
        return dict(torch=fake,D=types.SimpleNamespace(restore_flags=restore),flags=(False,)*5,initial=0,primary=primary,
            report={'primary_error':str(primary) if primary else None,'secondary_cleanup_errors':[]},output=Path(temporary)/name,
            began=began,done=types.SimpleNamespace(set=lambda:None),gc=types.SimpleNamespace(collect=lambda:0),time=time,json=json,
            signal=types.SimpleNamespace(alarm=lambda _:None),require=W.require,sys=sys)
    primary = RuntimeError('original_primary'); s = cleanup_scope('primary',primary,fail_restore)
    try: exec(final,s)
    except RuntimeError as error: ok('actual_primary_survives_secondary_cleanup', error is primary and not s['report']['flags_restored'] and len(s['report']['secondary_cleanup_errors']) == 1)
    else: raise AssertionError('Primary failure accepted')
    s = cleanup_scope('cleanup_only',None,fail_restore); reject('actual_cleanup_only_rejects',lambda:exec(final,s))
    s = cleanup_scope('clean',None,lambda *_:None); exec(final,s)
    ok('actual_clean_flags_allocator_exit',s['report']['flags_restored'] and s['report']['owned_allocator_cleanup_pass'])

sys.meta_path.remove(blocker)
result = dict(status='CENTERED_FULL_gQ_STDLIB_SOURCE_PROOF_PASS_CUDA_AND_NUMERICS_HELD', checks=checks, check_count=len(checks),
    source=plan['worker'], candidate=plan['candidate'], preparation={'path':str(PREP),'bytes':PREP.stat().st_size,'sha256':hashlib.sha256(PREP.read_bytes()).hexdigest()},
    logical_small_source_metadata_bytes=logical, CPU_seconds=time.monotonic()-began, framework_GPU_calls=0,
    retained_tensor_payload_bytes_read=0, AP_MF_dispatches=0, qualification=plan['qualification'],
    proof_scope='Actual private queue, symbolic actual centered helper, source geometry and metric inverse, actual cleanup/exit. No CUDA compilation, physical register/shared proof, FP32 roundoff, retained input evaluation or runtime eligibility.')
body = json.dumps(result,indent=2,allow_nan=False)+'\n'; assert len(body.encode()) <= 2**20
OUTPUT.write_text(body)
print(json.dumps(dict(status=result['status'], checks=len(checks), source_bytes=logical, seconds=result['CPU_seconds'], proof_sha256=hashlib.sha256(body.encode()).hexdigest())))
