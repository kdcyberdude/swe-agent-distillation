"""Original native input/335 gates, without model or device imports."""
from pathlib import Path

UUID='GPU-5e863c21-e0f3-44d3-5f6e-806a9e1efb67'

INDICES=[73,79,85,91,97,103]

EXPECTED=dict(dtype='bfloat16',kv_cache_dtype='auto',max_model_len=32768,max_num_seqs=6,max_num_batched_tokens=2048,gpu_memory_utilization=.8,language_model_only=True,enable_prefix_caching=False,seed=42,disable_log_stats=False,tensor_parallel_size=1,pipeline_parallel_size=1,kv_sharing_fast_prefill=False)

def validate_public_input(data):
 c=dict(data['config']);model=c.pop('model')
 if c!=EXPECTED or Path(model).name!='gemma-4-E2B-it' or data['gpu_uuid']!=UUID or [r['index'] for r in data['requests']]!=INDICES:
  raise ValueError('original offline case85 config/companions/GPU required')
 for r in data['requests']:
  if r['dataset']!='gsm8k' or not r['prompt_token_ids'] or len(r['prompt_token_ids'])+512>32768 or any(type(t)is not int or not 0<=t<262144 for t in r['prompt_token_ids']):raise ValueError('original public prompt/remaining context required')
 return data

def compare_native_target(actual,reference):
 for key in ('token_ids','text','finish_reason','stop_reason'):
  if key not in reference:continue
  if actual.get(key)!=reference.get(key):raise ValueError('fresh native case85 differs from335-token reference: '+key)
 return True
