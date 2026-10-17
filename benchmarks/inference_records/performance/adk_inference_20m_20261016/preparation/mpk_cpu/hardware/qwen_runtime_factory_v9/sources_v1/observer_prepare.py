"""Prepare exact corrected native observer; no model import/start on CPU."""
from pathlib import Path
import hashlib,json,os,shutil
from capture_contract import POLICY
ROOT=Path('/home/kd/Desktop/proj/gemma_swe')
SOURCE=ROOT/'benchmarks/training_perf/mpk_staging/qwen/device_v8_gdn_registration'
PINS={'worker_v8.py':'72772a10a17fd01fa2766c8aa80c9b52855c4a494418178c7cd96e84b6eb95a6','qwen_mtp_gdn_schema_v8.py':'c86af935c4ce4c2d56c52734a494c63fdfe43741c4ad1752f22e9eeabfe96bc3'}
EXCLUDED='GPU-de4ab831-1ea8-9d1b-1077-336952bb134c'
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def prepare(directory):
 directory=Path(directory);directory.mkdir(parents=True,exist_ok=False)
 for name,digest in PINS.items():
  if sha(SOURCE/name)!=digest:raise ValueError('Corrected native observer source changed')
  shutil.copy2(SOURCE/name,directory/name)
 return {'worker_extension_cls':'worker_v8.NativeMTPGDNObserver','source_sha256':{str(directory/name):digest for name,digest in PINS.items()},'GPU_executed':False,'native_capture_exists':False,'required_original_policy':POLICY}
def _admitted(admission):
 uuids=admission['GPU_uuids']
 if admission['policy']!=POLICY or len(uuids)!=6 or len(set(uuids))!=6 or EXCLUDED in uuids:raise ValueError('Original native TP1/PP6 capture requires explicit GPUs0-5 only')
 if os.environ.get('ADK_MPK_ADMITTED')!=admission['queue_label'] or os.environ.get('CUDA_VISIBLE_DEVICES','').split(',')!=uuids:raise PermissionError('Only primary may admit actual existing native observer RPC')
 for name,digest in PINS.items():
  if not any(Path(p).name==name and d==digest for p,d in admission['source_sha256'].items()):raise ValueError('Exact corrected observer/schema pins required')
 for p,d in admission['source_sha256'].items():
  if sha(p)!=d:raise ValueError('Admitted native observer source changed')
def arm_existing_native(llm,admission):
 """Caller preserves original generation/control42/43; this starts no model."""
 _admitted(admission)
 return llm.collective_rpc('native_gdn_mtp_arm')
def take_existing_native(llm,admission,directory):
 _admitted(admission)
 return llm.collective_rpc('native_gdn_mtp_take',args=(str(directory),))
