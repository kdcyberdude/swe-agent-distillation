"""Approved-only CPU symbolic two-operation codegen; NEVER execute these bindings."""
import argparse,hashlib,json,os,sys
from pathlib import Path
ART=Path('/alex/gemma_swe_artifacts/adk_inference_20m_20261016')
STAGE=ART/'mpk_staging_v5/source';MANIFEST=STAGE.parent/'source_manifest_sealed_v5.json'
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def run(output):
 if os.environ.get('CUDA_VISIBLE_DEVICES')!='':raise ValueError('CPU visibility must be empty')
 if output.exists():raise ValueError('Never replace symbolic codegen evidence')
 if sha(MANIFEST)!='abc364c69fe33f30e2f09b6a9ce5eb1688be9ab0cfa3e8a4a90526990fbba107':raise ValueError('Sealed stage5 manifest changed')
 for name,entry in json.loads(MANIFEST.read_text())['source_files'].items():
  if sha(STAGE/name)!=entry['sha256']:raise ValueError('Stage5 bytes changed: '+name)
 deps_path=ART/'runtime_dependencies_v2/manifest.json';deps=json.loads(deps_path.read_text())
 for name,digest in deps['files'].items():
  if sha(Path(deps['private_copy'])/name)!=digest:raise ValueError('Pinned dependency changed')
 sys.path[:0]=[str(STAGE/'python'),deps['private_copy']]
 import torch
 if torch.cuda._initialized:raise ValueError('CPU import initialized CUDA')
 def forbid(name):
  def stop(*args,**kwargs):raise RuntimeError('CPU codegen CUDA tripwire: '+name)
  return stop
 for name in ('_lazy_init','init','current_device','get_device_capability','get_device_properties','set_device'):setattr(torch.cuda,name,forbid(name))
 torch._C._cuda_init=forbid('_C._cuda_init');torch.cuda.is_available=lambda:False;torch.cuda.device_count=lambda:0
 torch.set_num_threads(1);torch.set_num_interop_threads(1)
 import mirage
 from mirage.mpk.persistent_kernel import PersistentKernel
 if not Path(mirage.__file__).resolve().is_relative_to(STAGE):raise ValueError('Wrong Mirage import')
 runtime=PersistentKernel.__new__(PersistentKernel);runtime.__finalized__=True;runtime._is_compiled=False;runtime.target_cc=120
 runtime.kn_graph=mirage.KNGraph(mirage.CyKNGraph(disable_fingerprint=True))
 def new(name,shape,dtype):return runtime.new_tensor(shape,dtype=dtype,name=name)
 fp8_shapes=[(5,17408),(64,17408),(5,136),(1,136),(5,64)]
 fp8_types=[mirage.uint8,mirage.uint8,mirage.float32,mirage.float32,mirage.bfloat16]
 fp8=[new('capture_fp8_'+str(i),shape,dtype) for i,(shape,dtype) in enumerate(zip(fp8_shapes,fp8_types))]
 runtime.qwen_original_fp8_n64_layer(*fp8)
 gdn_shapes=[(5,10240),(5,6240),(1,48),(1,48),(1,128),(1,8),(6,786432),(5,6144)]
 gdn_types=[mirage.bfloat16,mirage.bfloat16,mirage.float32,mirage.bfloat16,mirage.bfloat16,mirage.int32,mirage.float32,mirage.bfloat16]
 gdn=[new('capture_gdn_'+str(i),shape,dtype) for i,(shape,dtype) in enumerate(zip(gdn_shapes,gdn_types))]
 runtime.qwen_original_gdn_mtp5_layer(*gdn)
 result=runtime.kn_graph.generate_task_graph(num_gpus=1,my_gpu_id=0);graph=json.loads(result['json_file'])
 counts={t:sum(row['task_type']==t for row in graph['all_tasks']) for t in (128,129)}
 if counts!={128:1,129:1}:raise ValueError('Exact two-operation registered graph missing')
 output.mkdir(parents=True,exist_ok=False);(output/'two_tasks.cu').write_text(result['cuda_code']);(output/'two_tasks.json').write_text(result['json_file'])
 receipt={'CPU_only':True,'CUDA_initialized':torch.cuda._initialized,'Tensor_payload_bytes_loaded':0,'Torch_tensor_allocations':0,'symbolic_bindings_UNINITIALIZED':True,'NEVER_EXECUTE_SYMBOLIC_BINDINGS':True,'Task_counts':counts,'graph_outputs_only':True,'geometry_for_future_compile':{'W':4,'S':4,'remote':0,'CUTLASS':False,'mode':'onepass','context':32768,'profiling':True},'source_sha256':{str(p):sha(p) for p in [Path(__file__),MANIFEST,STAGE/'python/mirage/mpk/persistent_kernel.py',Path(mirage.core.__file__),deps_path]},'generated_sha256':{str(p):sha(p) for p in output.iterdir() if p.is_file()},'scope':'Actual CPU graph codegen only; real native inputs/closed audits/resource compilation/GPU numerical controls remain mandatory'}
 (output/'receipt.json').write_text(json.dumps(receipt,indent=2)+'\n')
if __name__=='__main__':
 parser=argparse.ArgumentParser();parser.add_argument('--output',type=Path,required=True);args=parser.parse_args();run(args.output)
