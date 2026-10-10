"""Focused actual small-metadata and negative guard proof; no payload."""
import ast,copy,hashlib,importlib.util,json,os,resource,signal,sys,time
from pathlib import Path
H=Path(__file__).resolve().parent
P='sft31-current-attention-keysplit-resume-20261010-'
assert sorted(os.sched_getaffinity(0))==[46] and os.environ['CUDA_VISIBLE_DEVICES']==''
resource.setrlimit(resource.RLIMIT_AS,(512*2**20,512*2**20));signal.alarm(90)
began=time.monotonic();opened=0

def audit(event,args):
 global opened
 if event=='import': assert args[0].split('.')[0] not in {'torch','numpy','transformers','safetensors'}
 if event=='open' and isinstance(args[0],str) and Path(args[0]).exists() and (args[1] is None or 'r' in args[1]):
  assert not args[0].endswith(('.safetensors','-trace.json','.trace.json'))
  opened+=Path(args[0]).stat().st_size;assert opened<=32*2**20
sys.addaudithook(audit)
path=H/(P+'readout-v2.py');spec=importlib.util.spec_from_file_location('actual_keysplit_scalar_reader',path)
m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
checks={}
for card in (3,0):
 scalar=H.parents[2]/'benchmarks/results/training_perf/gpu_queue/jobs'/f'sft31_current_attention_keysplit_global512_resume_20261010_gpu{card}_v2/worker/keysplit-screen.json'
 body=json.loads(scalar.read_text())
 for row in body['cases'][0]['variants']:m.check_variant(row,card)
 checks['actual_card'+str(card)+'_all_four_arm_schema_and_runtime_counts']=True
row=body['cases'][0]['variants'][1]
for field in ('common_forward_calls','backward_calls','deterministic_flags_restored'):
 negative=copy.deepcopy(row);negative['keysplit_ledger'][field]=0
 try:m.check_variant(negative,0)
 except ValueError:pass
 else:raise AssertionError('Missed custom binding accepted')
checks['missing_candidate_binding_rejected']=True
negative=copy.deepcopy(row);negative['strict_scope']['flags_final'][0]=True
try:m.check_variant(negative,0)
except ValueError:pass
else:raise AssertionError('Escaped strict flags accepted')
checks['escaped_global_flags_rejected']=True
negative=copy.deepcopy(row)
for metric in negative['metrics'].values():
 for policy in ('repeat','retained_FP32_reference','strict_split1_pair_diagnostic'):metric[policy]['passed']=False
assert not any(v for metrics in m.check_variant(negative,0).values() for v in metrics.values())
checks['failed_floating_policies_visible_without_false_runtime_failure_or_promotion']=True
assert not any(m.QUALIFICATION.values())
checks['all_qualification_held']=True
assert not any(name.split('.')[0] in {'torch','numpy','transformers','safetensors'} for name in sys.modules)
result=dict(schema='keysplit_scalar_readout_guard_proof_v2',passed=all(checks.values()),checks=checks,CPU_seconds=time.monotonic()-began,source_metadata_open_bytes=opened,archive_reads=0,reference_tensor_trace_reads=0,GPU_calls=0,qualification=m.QUALIFICATION)
with (H/(P+'readout-proof-v2.json')).open('x') as stream:json.dump(result,stream,indent=2);stream.write('\n')
print(json.dumps(dict(passed=result['passed'],checks=len(checks),CPU_seconds=result['CPU_seconds'])))
