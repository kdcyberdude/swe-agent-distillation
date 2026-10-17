"""CPU admission/schema/actual-constructor ABI checks, never create GPU runtime."""
from pathlib import Path
import ast,hashlib,importlib.util,json,os,sys,tempfile,unittest
HERE=Path(__file__).parent
spec=importlib.util.spec_from_file_location('factory',HERE/'factory.py');m=importlib.util.module_from_spec(spec);sys.modules[spec.name]=m;spec.loader.exec_module(m)
ART=Path('/alex/gemma_swe_artifacts/adk_inference_20m_20261016')
STAGE=ART/'mpk_staging_v3/source'
DEP=Path('benchmarks/inference_records/performance/adk_inference_20m_20261016/preparation/mpk_cpu/runtime_factory_v1/python_dependencies_v1.json').resolve()
class FactoryTests(unittest.TestCase):
 def config(self):
  profiler=HERE.parent/'hardware/profiler_v5/profiler.h';runtime=HERE.parent/'hardware/profiler_v5/persistent_kernel.cuh';extension=STAGE/'python/mirage/core.cpython-312-x86_64-linux-gnu.so';registry=STAGE/'include/mirage/persistent_kernel/runtime_header.h'
  sources=[HERE/'factory.py',extension,DEP,profiler,runtime,registry]+[STAGE/'python/mirage'/name for name in ('__init__.py','mpk/persistent_kernel.py','mpk/profiler_persistent.py','mpk/kv_planner.py')]
  return dict(schema='mirage-b1-onepass/v1',mode='onepass',role='e2b-fullgraph',GPU_uuid='GPU-5e863c21-e0f3-44d3-5f6e-806a9e1efb67',queue_label='CPU-SCHEMA-ONLY-NOT-ADMITTED',image_id=m.IMAGE_ID,context_length=32768,compaction_tokens=24576,num_workers=4,num_local_schedulers=4,num_remote_schedulers=0,output_dir=str(ART/'runtime_factory_v1/test_screen'),trace_name=str(ART/'runtime_factory_v1/test_screen/trace'),source_sha256={str(p.resolve()):m.sha(p) for p in sources},stage_extension_path=str(extension),dependency_manifest_path=str(DEP),mirage_python_path=str(STAGE/'python'),profiler_header_path=str(profiler.resolve()),persistent_header_path=str(runtime.resolve()),task_registry_header_path=str(registry),profiler_layout='global-split-blocks/v1',profiler_events_per_block=8191,use_cutlass_kernel=True,outputs={'logits_softcap':{'shape':[1,262144],'dtype':'bfloat16'}})
 def check(self,data,env=None):
  with tempfile.TemporaryDirectory() as tmp:
   p=Path(tmp)/'CPU-spec.json';p.write_text(json.dumps(data));return m.validate_spec(p,m.sha(p),env or {'ADK_MPK_ADMITTED':data['queue_label'],'CUDA_VISIBLE_DEVICES':data['GPU_uuid']})
 def test_valid_CPU_schema_no_device_import(self):
  self.assertEqual(self.check(self.config())['num_workers'],4);self.assertNotIn('torch',sys.modules);self.assertNotIn('mirage',sys.modules)
 def test_marker_and_gpu6_rejected_before_import(self):
  c=self.config()
  with self.assertRaises(PermissionError):self.check(c,{'CUDA_VISIBLE_DEVICES':c['GPU_uuid']})
  c['GPU_uuid']=m.EXCLUDED_UUID
  with self.assertRaises(ValueError):self.check(c)
 def test_bad_geometry_outputs_sources(self):
  for key,value in [('num_local_schedulers',1),('num_remote_schedulers',1),('context_length',65536),('compaction_tokens',24000),('outputs',{'logits_softcap':{'shape':[1,262144],'dtype':'float32'}}),('profiler_events_per_block',8192)]:
   c=self.config();c[key]=value
   with self.assertRaises(ValueError):self.check(c)
  c=self.config();c['source_sha256'][str((HERE/'factory.py').resolve())]='0'*64
  with self.assertRaises(ValueError):self.check(c)
 def test_actual_stage_constructor_kwargs_match(self):
  tree=ast.parse((STAGE/'python/mirage/mpk/persistent_kernel.py').read_text());ctor=next(f for c in tree.body if isinstance(c,ast.ClassDef) and c.name=='PersistentKernel' for f in c.body if isinstance(f,ast.FunctionDef) and f.name=='__init__');actual={a.arg for a in ctor.args.args}
  own=ast.parse((HERE/'factory.py').read_text());call=next(n for n in ast.walk(own) if isinstance(n,ast.Call) and isinstance(n.func,ast.Name) and n.func.id=='PersistentKernel');self.assertTrue({k.arg for k in call.keywords}<=actual)
  self.assertEqual(next(k.value.value for k in call.keywords if k.arg=='mode'),'onepass');self.assertFalse(next(k.value.value for k in call.keywords if k.arg=='test_mode'))
 def test_common11_metadata_and_qo_original_B1(self):
  t=ast.parse((HERE/'factory.py').read_text());meta=next(n.value for n in ast.walk(t) if isinstance(n,ast.Assign) and any(isinstance(x,ast.Name) and x.id=='meta' for x in n.targets));self.assertEqual({k.value for k in meta.keys},set(m.COMMON_KEYS));qo=meta.values[[k.value for k in meta.keys].index('qo_indptr_buffer')];self.assertEqual(ast.literal_eval(qo.args[0]),[0,1])
 def test_gpu_factory_missing_admission_never_imports_torch(self):
  with tempfile.TemporaryDirectory() as tmp:
   p=Path(tmp)/'notadmitted.json';p.write_text(json.dumps(self.config()))
   with self.assertRaises(PermissionError):m.make_runtime(p,m.sha(p),None,(7,),8)
  self.assertNotIn('torch',sys.modules)
if __name__=='__main__':unittest.main()
