"""Bound CPU trace analysis and reuse the exact retained state comparator."""
import ast,hashlib,json,os,resource,subprocess,sys,time
from pathlib import Path
R=Path('/home/kd/Desktop/proj/gemma_swe');H=R/'benchmarks/training_perf';A=R/'benchmarks/results/training_perf/large_sft_mfu40_20261015';Q=A.parent/'gpu_queue/jobs'
def read(p):return json.loads(Path(p).read_text())
def ref(p):
    with Path(p).open('rb') as file:digest=hashlib.file_digest(file,'sha256').hexdigest()
    return dict(path=str(p),sha256=digest)
def write(p,value):
    with p.open('x') as file:file.write(json.dumps(value,indent=2,allow_nan=False)+'\n')
assert os.environ['CUDA_VISIBLE_DEVICES']=='' and len(os.sched_getaffinity(0))==1
assert resource.getrlimit(resource.RLIMIT_AS)[0]==16*2**30 and resource.getrlimit(resource.RLIMIT_CPU)[0]==180
candidate=Q/'large-sft50-GPU2-current-kernel-profile-20261020-v1';control=Q/'large-sft50-async-diagnostics-model-20261020-v1'
model=A/'GPU2_kernel_profile_readout_v1.json';proof=read(model)
assert proof['passed'] and proof['instrumented_kernel_trace_closed'] and proof['profile_excluded_from_performance_promotion']
assert proof['all_original_per_update_finite_Adam_SHA_change_replica_and_gradient_file_checks_retained']
for directory in (candidate,control):
    receipt=read(directory/'receipt.json');assert receipt['exit_code']==0 and receipt['reason']=='completed' and not receipt['timed_out']
available=int(next(line.split()[1] for line in Path('/proc/meminfo').read_text().splitlines() if line.startswith('MemAvailable:')))*1024
assert available>=48*2**30,'Retain the trace; wait for CPU analysis headroom without repeating GPU work'
archive=A/'research_sources'/Path(__file__).name
with archive.open('xb') as file:file.write(Path(__file__).read_bytes())
parser=H/'large_sft_fresh_GPU2_kernel_trace_analysis.py';comparison=H/'restart_20261019_retained/large_sft50_read_async_preservation_v1.py'
assert ref(comparison)==read(A/'async_model_exact_control_pair_v1.json')['source']
cost=A/'GPU2_kernel_trace_CPU_cost_review_v1.json'
write(cost,dict(source=ref(archive),decision='Actualtraceisabout1GiBandkernel/copyversusCPUenqueuecostisunknown. Closedmodelkeepsalloriginaldiagnostics. OneCPU/16GiBaddressspace/180CPU-srunnerand120CPU-sparser,180wall-sparser,48GiBMemAvailableguard;sequentialparsethenwordcomparisonavoidcombinedtrace/Torchpeaks. Parserunion/cross-autograd-threadtests2passed.21s;reusetheexactexistingflatten-before-viewcomparatorwithoutGPUreruns. Originalprofilerhas8doc2backwardpackets,includingthe468rowtailatstart31744;oldercosttextcallingall8full1024wasimprecise. NoMFUcreditforprofile/busytimeorqualitypromotion.',
    parser=ref(parser),exact_comparator_source=ref(comparison),model_readout=ref(model),trace=proof['GPU2_kernel_profile']['trace'],
    MemAvailable_bytes=available,host_address_space_GiB=16,CPU_threads=1,runner_CPU_seconds=180,parser_CPU_seconds=120,
    primary_autograd_source='https://raw.githubusercontent.com/pytorch/pytorch/cf30153c4c131c8164ee7798e5022d810682e2cb/torch/csrc/autograd/engine.cpp',
    actual_native_trace_tail_rows=468,MFU_qualified=False))
began=time.monotonic();analysis=A/'GPU2_kernel_trace_analysis_v1.json'
with (A/'GPU2_kernel_trace_analysis_v1.log').open('x') as log:
    result=subprocess.run(['prlimit','--as=17179869184','--cpu=120','uv','run','--no-project','--python','/home/kd/anaconda3/bin/python','python',str(parser),
        '--readout',str(model),'--output',str(analysis)],cwd=R,stdout=log,stderr=subprocess.STDOUT,timeout=180)
assert result.returncode==0,'Retain parser failure and GPU bytes; no unchanged GPU rerun'
import torch
from safetensors import safe_open
torch.set_num_threads(1)
tree=ast.parse(comparison.read_text());nodes=[node for node in tree.body if isinstance(node,ast.FunctionDef) and node.name=='compare'];assert len(nodes)==1
namespace=dict(torch=torch,safe_open=safe_open,ref=ref)
exec(compile(ast.Module(body=nodes,type_ignores=[]),str(comparison),'exec'),namespace);compare=namespace['compare']
gradients=[dict(rank=rank,repetition=repetition,**compare(control/'worker'/f'rank{rank}.rep{repetition}.owned_document_gradients.safetensors',
    candidate/'worker'/f'rank{rank}.rep{repetition}.owned_document_gradients.safetensors')) for rank in range(6) for repetition in range(3)]
endpoint=compare(control/'worker/rank0.training-state.safetensors',candidate/'worker/rank0.training-state.safetensors');assert len(endpoint['tensors'])==880
report=dict(schema='large_sft_GPU2_kernel_profile_CPU_closure_v1',source=ref(archive),cost_review=ref(cost),model_readout=ref(model),trace_analysis=ref(analysis),
    exact_comparator_source=ref(comparison),all18_owned_gradient_tensor_words_equal=all(row['all_tensor_words_equal'] for row in gradients),
    all880_endpoint_tensor_words_equal=endpoint['all_tensor_words_equal'],gradient_diagnostics=gradients,endpoint=endpoint,
    seconds=time.monotonic()-began,peak_parent_RSS_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,
    MFU_qualified=False,training_quality_qualified=False,profile_excluded_from_performance_promotion=True)
path=A/'GPU2_kernel_profile_CPU_closure_v1.json';write(path,report)
trace=read(analysis)
print(json.dumps(dict(closure=ref(path),all18_gradients_equal=report['all18_owned_gradient_tensor_words_equal'],all880_state_words_equal=report['all880_endpoint_tensor_words_equal'],
    activity={key:value for key,value in trace['activity_budget'].items() if key!='top_non_NCCL_launch_strata'},
    top_launches=[{**row,'kernel':row['kernel'][:180]} for row in trace['activity_budget']['top_non_NCCL_launch_strata'][:12]],
    no_traced_device_activity_seconds=trace['no_traced_device_activity_within_envelope_seconds'],
    CPU_runtime_in_eight_packets=trace['eight_packet_CPU_runtime_calls'][:15],autograd_threads=trace['CPU_runtime_threads_in_packet_windows']),indent=2))
