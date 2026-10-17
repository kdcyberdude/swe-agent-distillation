"""Actual CyKNGraph metadata generation only; requires coordinator CPU admission.

Symbolic inputs are UNINITIALIZED: emitted CUDA must NEVER run as a model.
"""
from pathlib import Path
import argparse,hashlib,json,os,sys
from metadata import prepare,imported,HERE

def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def generate(stage,output,expected_extension_sha,target_cc,sms):
 if os.environ.get('CUDA_VISIBLE_DEVICES')!='':raise ValueError('Explicit CPU-only environment required')
 if output.exists():raise ValueError('Preserve previous output/failures')
 contract=json.loads((HERE/'patch_contract.json').read_text())
 for name,digest in contract['new_source_sha256'].items():
  if sha(stage/name)!=digest:raise ValueError('Exact isolated patched stage differs: '+name)
 # Validate actual checkpoint/config/native128 selection BEFORE heavy imports.
 plans=[prepare(layer,sms) for layer in (0,5)]
 deps_path=Path('/alex/gemma_swe_artifacts/adk_inference_20m_20261016/runtime_dependencies_v2/manifest.json');deps=json.loads(deps_path.read_text())
 for name,digest in deps['files'].items():
  if sha(Path(deps['private_copy'])/name)!=digest:raise ValueError('Pinned CPU dependency changed')
 sys.path[:0]=[str(stage/'python'),deps['private_copy']]
 import torch
 if torch.cuda._initialized:raise ValueError('Unexpected CUDA initialization during CPU import')
 def guard(name):
  def stop(*args,**kwargs):raise RuntimeError('CPU-only K-width codegen CUDA tripwire: '+name)
  return stop
 for name in ('_lazy_init','init','is_available','device_count','current_device','get_device_capability','get_device_properties','set_device'):setattr(torch.cuda,name,guard(name))
 torch._C._cuda_init=guard('_C._cuda_init');torch.set_num_threads(1);torch.set_num_interop_threads(1)
 import mirage
 from mirage.mpk.persistent_kernel import PersistentKernel
 if not Path(mirage.__file__).resolve().is_relative_to(stage) or not Path(mirage.core.__file__).resolve().is_relative_to(stage) or sha(mirage.core.__file__)!=expected_extension_sha:raise ValueError('Exact patched real host registrar/extension required')
 r=PersistentKernel.__new__(PersistentKernel);r.__finalized__=True;r._is_compiled=False;r.target_cc=target_cc;r._qat_symbolic_codegen_only=True;r.kn_graph=mirage.KNGraph(mirage.CyKNGraph(disable_fingerprint=True))
 v11=imported(HERE.parent/'full_projection_integration_v11/plan.py','original_fullK_lower_v32');expected={};emitted=[]
 for d,p in plans:
  k=d['K'];rows,cap=p['partials']['shape'];n=d['N'];tn=p['config']['thread_N'];tag=f'oproj_layer{d["layer"]}'
  def new(name,shape,dtype):return r.new_tensor(tuple(shape),dtype=dtype,name=tag+'_'+name)
  a=new('A',(1,k),mirage.bfloat16);b=new('original_repackedB',(k//16,n*2),mirage.int32);s=new('original_permutedScales',(k//32,n),mirage.bfloat16);y=new('output',(1,n),mirage.bfloat16);partial=new('partials',(rows,cap),mirage.float32);reduced=new('reduced',(n//tn,cap),mirage.float32)
  counts=v11.lower(r,p,a,b,s,y,partial,reduced)
  for key,value in counts.items():
   if key.startswith('Task'):expected[key]=expected.get(key,0)+value
  emitted.append({'metadata':d,'symbolic_plan':p,'task_counts':counts})
 code=r.kn_graph.generate_task_graph(num_gpus=1,my_gpu_id=0);output.mkdir(parents=True)
 (output/'oproj_widths.cu').write_text(code['cuda_code']);(output/'oproj_widths_task_graph.json').write_text(code['json_file']);(output/'plans.json').write_text(json.dumps(emitted,indent=2)+'\n')
 graph=json.loads(code['json_file']);(output/'receipt.json').write_text(json.dumps({'CPU_only':True,'CUDA_tripwire':True,'CUDA_initialized':torch.cuda._initialized,'actual_host_registrar':True,'checkpoint_payload_bytes_loaded':0,'original_native_dispatch_observed':False,'actual_weights_bound':False,'SYMBOLIC_BINDINGS_NEVER_GPU_EXECUTE':True,'target_cc':target_cc,'sms':sms,'expected_task_counts':expected,'stage':str(stage),'stage_extension_sha256':sha(mirage.core.__file__),'source_sha256':{str(Path(__file__)):sha(__file__),str(HERE/'metadata.py'):sha(HERE/'metadata.py'),str(HERE/'patch_contract.json'):sha(HERE/'patch_contract.json')},'generated_sha256':{p.name:sha(p) for p in output.iterdir() if p.is_file()}},indent=2)+'\n')
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--stage',type=Path,required=True);p.add_argument('--output',type=Path,required=True);p.add_argument('--expected-extension-sha256',required=True);p.add_argument('--target-cc',type=int,choices=[89,120],required=True);p.add_argument('--sms',type=int,choices=[128,170],required=True);a=p.parse_args();generate(a.stage.resolve(),a.output,a.expected_extension_sha256,a.target_cc,a.sms)
