"""CPU admission/reference gates; never construct a model or initialize CUDA."""
from pathlib import Path
import hashlib,json,os,time

UUID='GPU-5e863c21-e0f3-44d3-5f6e-806a9e1efb67'
IMAGE='sha256:bfbd20c53bba1d3430fb1a1d554a254813d1b26d446b1ce53be1f8c175609399'
ART=Path('/alex/gemma_swe_artifacts')
INDICES=[73,79,85,91,97,103]
EXPECTED=dict(dtype='bfloat16',kv_cache_dtype='auto',max_model_len=32768,max_num_seqs=6,max_num_batched_tokens=2048,gpu_memory_utilization=.8,language_model_only=True,enable_prefix_caching=False,seed=42,disable_log_stats=False,tensor_parallel_size=1,pipeline_parallel_size=1,kv_sharing_fast_prefill=False)

def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def write(path,row):Path(path).write_text(json.dumps(row,indent=2)+'\n')

def validate_public_input(data):
 c=dict(data['config']);model=c.pop('model')
 if c!=EXPECTED or Path(model).name!='gemma-4-E2B-it' or data['gpu_uuid']!=UUID or [r['index'] for r in data['requests']]!=INDICES:
  raise ValueError('original offline case85 config/companions/GPU required')
 for r in data['requests']:
  if r['dataset']!='gsm8k' or not r['prompt_token_ids'] or len(r['prompt_token_ids'])+512>32768 or any(type(t)is not int or not 0<=t<262144 for t in r['prompt_token_ids']):raise ValueError('original public prompt/remaining context required')
 return data

def read_spec(path,expected_sha):
 if sha(path)!=expected_sha:raise ValueError('screen spec changed')
 spec=json.loads(Path(path).read_text())
 if spec['schema']!='e2b-onepass-admission/v1' or spec['GPU_uuid']!=UUID or spec['image_id']!=IMAGE or spec['native_responses_max']!=9 or spec['candidate_max_tokens']!=512:
  raise ValueError('bounded original E2B GPU1 screen required')
 if spec['early_speed']!={'steps_without_trace_export':8,'max_slowdown':4.0}:raise ValueError('preserve declared conservative short speed screen')
 if spec['docker_cpu_limit']!=8 or spec['docker_memory_gib']!=32 or not 1<=spec['timeout_seconds']<=900:
  raise ValueError('bounded GPU screen resources required')
 for p,d in spec['source_sha256'].items():
  if sha(p)!=d:raise ValueError('pinned screen source changed: '+p)
 for self_source in (str(Path(__file__).resolve()),str((Path(__file__).parent/'screen.py').resolve())):
  if self_source not in spec['source_sha256']:raise ValueError('screen controller/gates must be source pinned')
 for key in ('input_path','reference_path','raw_state_path','factory_spec_path','numerical_factory_spec_path','cache_manifest_path','resource_audit_path','image_import_audit_path'):
  if spec[key] not in spec['source_sha256']:raise ValueError('missing immutable input/source pin: '+key)
 bundle=Path(spec['bundle']).resolve()
 if not bundle.is_relative_to(ART) or any(not Path(p).resolve().is_relative_to(ART) for p in spec['python_paths']):raise ValueError('import only private artifact snapshots')
 data=validate_public_input(json.loads(Path(spec['input_path']).read_text()))
 reference=json.loads(Path(spec['reference_path']).read_text())
 if (reference['dataset'],reference['index'],reference['phase'],len(reference['token_ids']),reference['finish_reason'])!=('gsm8k',85,'serial_first',335,'stop'):
  raise ValueError('original closed335-token B1 control required')
 if not Path(spec['output_dir']).resolve().is_relative_to(ART):raise ValueError('outputs must stay on artifact disk')
 cache=json.loads(Path(spec['cache_manifest_path']).read_text())
 if cache['image_id']!=IMAGE or len(cache['files'])!=1174:raise ValueError('reuse only validated1174-file native compiler cache')
 factory=json.loads(Path(spec['factory_spec_path']).read_text())
 if factory['queue_label']!=spec['queue_label'] or factory['GPU_uuid']!=UUID or factory['role']!='e2b-fullgraph' or factory['context_length']!=32768 or factory['compaction_tokens']!=24576:
  raise ValueError('candidate factory/admission mismatch')
 numerical=json.loads(Path(spec['numerical_factory_spec_path']).read_text())
 for key in ('queue_label','GPU_uuid','role','context_length','compaction_tokens','source_sha256'):
  if numerical[key]!=factory[key]:raise ValueError('numerical factory must share exact admitted sources/geometry contract')
 if numerical['output_dir']==factory['output_dir']:raise ValueError('numerical runtime must be separate from full model')
 resource=json.loads(Path(spec['resource_audit_path']).read_text())
 if not resource.get('completed') or not resource.get('GPU_admission_allowed'):raise ValueError('actual full-model resource audit prohibits GPU admission')
 stage=Path(factory['mirage_python_path']).parent
 if resource.get('stage_root')!=str(stage) or resource.get('image')!=IMAGE:raise ValueError('resource proof must use exact admitted stage/image')
 required=[stage/'src/kernel/runtime.cc',stage/'include/mirage/persistent_kernel/runtime_header.h',stage/'include/mirage/persistent_kernel/persistent_kernel.cuh',stage/'include/mirage/persistent_kernel/tasks/gemma4/gemma4_attention.cuh',stage/'python/mirage/mpk/persistent_kernel.py']
 generated=resource.get('generated_source_path')
 if not generated or not Path(generated).resolve().is_relative_to(ART):raise ValueError('resource proof missing actual generated source')
 required.append(Path(generated))
 for p in required:
  key=str(p)
  if key not in resource.get('source_sha256',{}) or spec['source_sha256'].get(key)!=resource['source_sha256'][key] or sha(p)!=resource['source_sha256'][key]:raise ValueError('resource proof source mismatch: '+key)
  if p!=Path(generated) and factory['source_sha256'].get(key)!=resource['source_sha256'][key]:raise ValueError('resource proof did not compile admitted runtime')
 rows=[r for r in resource['results'] if r['arch']==120]
 if len(rows)!=1 or not rows[0]['current_resource_gate_passed'] or rows[0]['current_per_block_total']!=rows[0]['worker_static_shared_bytes']+rows[0]['current_dynamic_bytes'] or rows[0]['current_per_block_total']>min(rows[0]['actual_arch_per_block_limit'],99*1024):raise ValueError('actual SM120 whole-kernel shared-memory budget failed')
 image=json.loads(Path(spec['image_import_audit_path']).read_text())
 if image['returncode']!=0 or image.get('GPU_jobs')!=0 or image.get('model_startups')!=0:raise ValueError('actual CPU image-import gate required')
 imported=json.loads(image['stdout'].strip().splitlines()[-1])
 if imported['extension_sha256']!=factory['source_sha256'][factory['stage_extension_path']] or imported['CUDA_calls']!=0:raise ValueError('CPU image import did not test exact admitted extension')
 return spec,data,reference


def compare_native_target(actual,reference):
 for key in ('token_ids','text','finish_reason','stop_reason'):
  if key not in reference:continue
  if actual.get(key)!=reference.get(key):raise ValueError('fresh native case85 differs from335-token reference: '+key)
 return True


def validate_allocation(row, phase):
 if phase not in ('none', 'allocation_only') or row['mode'] != phase:
  raise ValueError('Original native allocation phase required')
 expected = (0, 0, []) if phase == 'none' else (25, 116888, [0] * 6)
 if (row['buffer_count'], row['allocation_bytes'], row['copy_counts']) != expected:
  raise ValueError('Original observer allocation footprint or zero-copy counts differ')
 if not row['loader_unchanged'] or row['native_hooked_modules'] or row['host_callbacks'] or row['graph_capture_seen']:
  raise ValueError('Allocation-only control installed or executed observation hooks')
 return True


class PrefixCheckedStep:
 """Wrap only a real model step; stop at the first sampled-token divergence."""
 def __init__(self,actual_step,reference,output,native_seconds_per_token):
  if native_seconds_per_token<=0:raise ValueError('fresh native decode metrics required')
  self.actual=actual_step;self.reference=reference;self.next_index=1;self.output=Path(output);self.native_seconds_per_token=native_seconds_per_token;self.step_seconds=[]
 def __call__(self,token,position):
  before=time.monotonic();value=self.actual(token,position);seconds=time.monotonic()-before
  write(self.output/'last_actual_step.json',{'index':self.next_index,'actual_token':int(value),'position':position,'qualified':False})
  if self.next_index>=len(self.reference) or value!=self.reference[self.next_index]:
   write(self.output/'first_token_mismatch.json',{'index':self.next_index,'actual_token':int(value),'expected_token':self.reference[self.next_index] if self.next_index<len(self.reference) else None,'position':position,'qualified':False})
   raise ValueError('candidate token prefix differs; stop before further model steps')
  if self.next_index>1:self.step_seconds.append(seconds) # first trace/export excluded
  if len(self.step_seconds)==8:
   ratio=sum(self.step_seconds)/8/self.native_seconds_per_token
   write(self.output/'early_speed_screen.json',{'matched_prefix_steps_without_trace_export':8,'native_seconds_per_token':self.native_seconds_per_token,'candidate_step_seconds':self.step_seconds,'slowdown_heuristic':ratio,'max_slowdown':4.0,'passed':ratio<=4.0,'GPU_profiling_still_compiled':True,'scope':'conservative rejection heuristic; no speedup/final-workload claim'})
   if ratio>4.0:raise ValueError('candidate clearly slower than fresh native decode; stop expensive continuation')
  self.next_index+=1;return value
 def close(self):self.actual.close()
