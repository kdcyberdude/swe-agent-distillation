"""CPU source/liveness/boundary proof of exact long-shape allocation packet; no framework import."""
import ast
from datetime import datetime,timezone
import hashlib
import importlib.util
import json
from pathlib import Path
import subprocess
import sys
import types

H=Path(__file__).parent
WORKER=H/'baseline32k-large-banded-prefill-long-shape-worker-v1.py'
CONTROLLER=H/'baseline32k-large-banded-prefill-long-shape-controller-v1.py'
OLD=H/'baseline32k-large-banded-prefill-operation-controller-v2.py'
OUT=H/'baseline32k-large-banded-prefill-long-shape-CPUproof-v1.json'
checks=[]
def check(name,value):
    assert value,name;checks.append(name)
def pin(path):
    raw=path.read_bytes();return dict(path=str(path.resolve()),bytes=len(raw),sha256=hashlib.sha256(raw).hexdigest())
def load(path):
    spec=importlib.util.spec_from_file_location('long_shape_'+path.stem.replace('-','_'),path)
    m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);return m
w=WORKER.read_text();c=CONTROLLER.read_text();tree=ast.parse(w);compile(w,str(WORKER),'exec');compile(c,str(CONTROLLER),'exec')
m=load(WORKER);check('imports_no_torch_or_triton_at_CPU_load','torch' not in sys.modules and 'triton' not in sys.modules)
check('exact_B2_T31488_H32_HKV16_D256_w1024',(m.B,m.S,m.H,m.HK,m.D,m.W)==(2,31488,32,16,256,1024))
check('120s_19GiB_Torch_32MiB_output',(m.LIMIT_SECONDS,m.MAX_GPU_BYTES,m.MAX_OUTPUT_BYTES)==(120,19*2**30,32*2**20))
check('source_pins_unchanged_qualified_primitive',m.CANDIDATE_SHA=='6c3a49540cd6faba90ad0bf61a9c885f17d91a1520591506984142807ee33ba4' and m.NATIVE_SHA=='43666b3dfdab4f0c12b0c2ac2054c3f61cc39f89112f363635eace4941c30beb')
check('once_GPU_BF16_fixture_no_CPU_payload',w.count('torch.randn(')==3 and "torch.Generator(device='cuda')" in w and '.cpu(' not in w and '.backward(' not in w)
check('actual_no_grad_body',sum(isinstance(n,ast.With) and any(ast.unparse(i.context_expr)=='torch.no_grad()' for i in n.items) for n in ast.walk(tree))==1)
check('token_major_strides_asserted','query.stride()==(S*H*D,D,H*D,1)' in w and 'key.stride()==value.stride()==(S*HK*D,D,HK*D,1)' in w)
check('all_SDP_backend_policy_flags_read_not_forced','sdp_kernel' not in w and 'sdpa_kernel' not in w and 'enable_flash_sdp' not in w)
check('same_control_retained_both_routes',w.count('native_reference=')==1 and 'del native_reference' not in w and "for name,function in [('native',native._banded_sdpa_core),('candidate',candidate)]" in w and 'baseline==common_allocated' in w)
check('delete_current_output_before_next_route','del output,start,end' in w)
check('peak_measured_before_verification',w.index("row=dict(iteration=")<w.index("row['agreement']=comparison(output,native_reference)") and "row['added_peak_allocated_bytes']=row['peak_allocated_bytes']-baseline" in w)
check('bounded_GPU_FP32_comparison_no_quantile',m.CHUNK_ROWS==128 and 'for start in range(0,S,CHUNK_ROWS)' in w and '.float()' in w and 'torch.quantile' not in w and 'float64' not in w)
check('max_RMS_and_relative_limits_predeclared',m.TOLERANCES==dict(relative_L2=.01,max_error_over_reference_RMS=.25))
check('exact_all_element_max_and_finite', 'delta.abs().amax().item()' in w and 'torch.isfinite(a).all().item()' in w and 'math.fsum(squares)' in w)
check('setup_warmup_separate_three_route_calls','setup_seconds' in w and 'for iteration in range(3)' in w)
check('OOM_and_native_errors_retained_no_fallback','except BaseException as error:' in w and 'traceback.format_exc()' in w and 'smaller' not in w and "if report['early_stop']:break" in w)
check('slower_candidate_stops_provisionally',">2*statistics.median" in w and 'Candidate >2x native' in w)
# Only pure source-bounds of mask/block correspondence. No enormous mask tensor.
primitive=load(H/'baseline32k-large-banded-prefill-candidate-v1.py')
blocks=primitive.block_contract(m.S,m.W);check('31_blocks_last_768_rows',len(blocks)==31 and blocks[-1]==(30720,31488,29696,31488))
for q0,q1,k0,k1 in blocks:
    for q in {q0,q1-1}:
        low=max(0,q-m.W+1);high=q
        check('valid_band_inside_streamed_block_'+str(q),k0<=low<=high<k1)
        for k in {max(0,k0-1),k0,low,max(low,high),min(m.S-1,k1-1),min(m.S-1,k1)}:
            source_allowed=(k<=q and k>q-m.W)
            qi=q-q0;ki=k-(q0-m.W)
            native_allowed=(ki>qi and ki<=qi+m.W and (q0!=0 or ki>=m.W))
            check('native_absolute_band_'+str(q)+'_'+str(k),source_allowed==native_allowed)
check('native_future_padding_disallowed',all(not(k<=q and k>q-m.W) for q in (30720,31487) for k in (31488,31743)))
good=dict(finite=True,relative_L2=.002,max_error_over_reference_RMS=.02)
row=dict(agreement=good,peak_allocated_bytes=18*2**30)
r=dict(closed=True,early_stop=None,common_baseline_verified=True,no_grad=True,shape=[2,31488,32,256],routes=dict(native=[row]*3,candidate=[row]*3),setup_peak_allocated_bytes=18*2**30)
check('actual_pure_qualified_result',m.qualify_result(r))
for key,value in [('common_baseline_verified',False),('no_grad',False),('shape',[1,31488,32,256]),('early_stop','slow'),('setup_peak_allocated_bytes',20*2**30),('closed',False),('error','OutOfMemoryError')]:
    check('reject_result_'+key,not m.qualify_result(dict(r,**{key:value})))
check('reject_missing_calls',not m.qualify_result(dict(r,routes=dict(native=[row]*3,candidate=[row]))))
check('reject_numeric_or_nonfinite',not m.agreement_ok(dict(good,relative_L2=.02)) and not m.agreement_ok(dict(good,finite=False)))
pairs=json.loads((H/'baseline32k-large-banded-prefill-long-shape-controller-PREP-v1.json').read_text())['source_pairs'];inverse=c
for before,after in reversed(pairs):check('controller_unique_delta_'+str(pairs.index([before,after])),inverse.count(after)==1);inverse=inverse.replace(after,before,1)
check('whole_controller_inverse_five_deltas',inverse==OLD.read_text() and len(pairs)==5)
oldtree=ast.parse(OLD.read_text());newtree=ast.parse(c)
a=next(n for n in oldtree.body if isinstance(n,ast.FunctionDef) and n.name=='queue_and_lease_gate');b=next(n for n in newtree.body if isinstance(n,ast.FunctionDef) and n.name=='queue_and_lease_gate')
a=ast.parse(ast.unparse(a).replace("{'4': 6144}","{'4': 20480}")).body[0]
check('OFD_and_all_ingress_guards_same_except_exact_boardcap',ast.dump(a,include_attributes=False)==ast.dump(b,include_attributes=False))
controller=load(CONTROLLER);run=next(n for n in newtree.body if isinstance(n,ast.FunctionDef) and n.name=='run')
assignment=next(n for n in ast.walk(run) if isinstance(n,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='command' for t in n.targets))
values=dict(owner='CPU_ONLY',uuid='GPU-FIXTURE',runtime=types.SimpleNamespace(SNAPSHOT=Path('/READ_ONLY')),durable=Path('/OWNED'),WORKER=controller.WORKER,CANDIDATE=controller.CANDIDATE,IMAGE=controller.IMAGE,admission={'expected_sm':'8.9'},os=types.SimpleNamespace(sched_getaffinity=lambda _: {4,5},getgid=lambda:1000))
argv=eval(compile(ast.Expression(assignment.value),'<actual command>','eval'),values)
check('exact_worker_argv',argv[argv.index('/input/probe.py')+1:]==['--run','--output','/output/probe','--expected-uuid','GPU-FIXTURE','--expected-sm','8.9'])
check('parent_bounds_host_memory_CPU_output','120s' in argv and argv[argv.index('--memory')+1]=='8g' and argv[argv.index('--cpus')+1]=='2' and 'time.monotonic()-began < 160' in c and 'runtime.footprint(durable) <= 32*2**20' in c)
check('runtime_before_create_start_and_owned_cleanup',c.count('runtime.verify_copy_runtime(admission)')==2 and "actual['Id'] == cid and actual['Config']['Labels']['gemma-swe.unsloth-owner'] == owner" in c)
for path in (WORKER,CONTROLLER):
    result=subprocess.run([sys.executable,'-B',str(path)],text=True,capture_output=True,check=True)
    check('default_off_'+path.name,json.loads(result.stdout)['default_off'] is True)
oldproof=H/'baseline32k-large-banded-prefill-operation-controller-CPUproof-v1.json'
check('earned_actual_temp_OFD_proof_unchanged',pin(oldproof)['sha256']=='b02b28833de730816925579d885a843785af3fe056a762a4eb098f6f2bd0f38a')
result=dict(schema='baseline32k_large_banded_prefill_long_shape_CPUproof_v1',passed=True,CPU_only=True,created_UTC=datetime.now(timezone.utc).isoformat(),checks=checks,check_count=len(checks),source_pins=[pin(x) for x in [WORKER,CONTROLLER,OLD,Path(__file__),oldproof]],GPU_qualification=None,scope='Source/CPU boundaries, liveness assertions and parent inverse only; actual memory/numerics/closure held')
OUT.write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(dict(passed=True,checks=len(checks),receipt=str(OUT))))
