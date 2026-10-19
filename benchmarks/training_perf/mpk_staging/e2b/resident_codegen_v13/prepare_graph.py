"""Real MPK35-layer CPU graph/code generation using actual loaded tensor metadata.

No weight bytes, CUDA allocations, device queries or inference. Generated weights
are symbolic shapes; GPU runtime MUST rebind original native tensor references.
"""
import argparse
import hashlib
import importlib.util
import json
from pathlib import Path
import sys

p=argparse.ArgumentParser()
p.add_argument('--stage',type=Path,required=True)
p.add_argument('--root',type=Path,required=True)
p.add_argument('--state',type=Path,required=True)
p.add_argument('--output',type=Path,required=True)
p.add_argument('--target',type=int,choices=(89,120),required=True)
p.add_argument('--pins',type=Path,required=True)
a=p.parse_args()
pins=json.loads(a.pins.read_text())
for name,expected in pins.items():
    if hashlib.sha256(Path(name).read_bytes()).hexdigest()!=expected:raise ValueError('source pin mismatch: '+name)
if str(Path(__file__).resolve()) not in pins:raise ValueError('helper itself must be pinned')
raw=a.state.read_bytes()
if hashlib.sha256(raw).hexdigest()!='aa583fd4b4f969b9daeaff4172a393fe5d44026e5f4a0eebc41c2086d931c944':
    raise ValueError('actual raw native tensor metadata changed')
state=json.loads(raw)
config_path=a.root/'models/gemma-4-E2B-it/config.json'
if hashlib.sha256(config_path.read_bytes()).hexdigest()!=state['public_model_file_sha256']['config.json']:
    raise ValueError('original checkpoint configuration changed')
config=json.loads(config_path.read_text())
mandatory=[a.state,config_path,Path(__file__),Path(__file__).with_name('audit_graph.py'),a.stage/'python/mirage/mpk/persistent_kernel.py',a.stage/'python/mirage/core.cpython-312-x86_64-linux-gnu.so',a.stage/'src/kernel/runtime.cc',a.stage/'src/kernel/task_register.cc']
mandatory += [a.root/'benchmarks/training_perf/mpk_staging/e2b/device_v3'/n for n in ('decode_graph_v3.py','lowerer.py')]
for path in mandatory:
    if str(path.resolve()) not in pins:raise ValueError('required source input not pinned: '+str(path))
if state['model_class']!='vllm.model_executor.models.gemma4_mm.Gemma4ForConditionalGeneration':
    raise ValueError('original loaded model type required')
base=a.root/'benchmarks/training_perf/mpk_staging/e2b/device_v3'
def load(name,path):
    spec=importlib.util.spec_from_file_location(name,path)
    mod=importlib.util.module_from_spec(spec);sys.modules[name]=mod;spec.loader.exec_module(mod);return mod
m=load('bound_e2b_graph_v3',base/'decode_graph_v3.py')
l=load('bound_e2b_lowerer_v3',base/'lowerer.py')
g=m.graph(config)
sys.path.insert(0,str(a.stage/'python'))
import torch

def prohibited(*args,**kwargs):raise RuntimeError('CPU graph generation attempted CUDA access')
for name in ('_lazy_init','init','is_available','device_count','current_device',
             'get_device_capability','get_device_properties','set_device'):
    setattr(torch.cuda,name,prohibited)
import mirage
from mirage.mpk.persistent_kernel import PersistentKernel
if not Path(mirage.__file__).resolve().is_relative_to(a.stage.resolve()):
    raise RuntimeError('Mirage import escaped isolated source stage')
r=PersistentKernel.__new__(PersistentKernel)
r.__finalized__=True  # exact trailing-double-underscore attribute; NO name mangling.
r._is_compiled=False;r.target_cc=a.target
r.kn_graph=mirage.KNGraph(mirage.CyKNGraph(disable_fingerprint=True))
def tensor(name,shape,dtype):return r.new_tensor(tuple(shape),dtype=dtype,name=name)
symbols={}
produced=set();required=set()
for task in g.tasks:
    required.update(name for name in task.inputs if name not in produced)
    produced.add(task.output)
required.update(('layers.0.self_attn.rotary_emb.cos_sin_cache','layers.4.self_attn.rotary_emb.cos_sin_cache'))
rows={row['name']:row for row in state['tensors']}
for name,row in rows.items():
    prefix='language_model.model.'
    if not name.startswith(prefix):continue
    symbol=name.removeprefix(prefix)
    if symbol not in required:continue
    if row['dtype']!='torch.bfloat16':raise ValueError('original BF16 parameter/buffer required')
    shape=row['shape'] or [1]
    symbols[symbol]=tensor(symbol,shape,mirage.bfloat16)
for kind,i in [('sliding_attention',0),('full_attention',4)]:
    source=rows[f'language_model.model.layers.{i}.self_attn.rotary_emb.cos_sin_cache']
    d=source['shape'][-1]
    # Exact original first32K RoPE rows, symbolic view only.
    symbols['rope.'+kind]=r.narrow(symbols[f'layers.{i}.self_attn.rotary_emb.cos_sin_cache'],0,0,32768)
for i in range(15):
    d=512 if i%5==4 else 256
    symbols[f'cache.{i}']={'k':tensor(f'cache_{i}_k',(32768,d),mirage.bfloat16),
                           'v':tensor(f'cache_{i}_v',(32768,d),mirage.bfloat16)}
symbols['token']=tensor('token',(1,),mirage.int64)
symbols['position']=tensor('position',(1,),mirage.int64)
lower=l.E2BLowerer(r,symbols,mirage.bfloat16,mirage.float32,r.gemma4_kv_store_layer,r.gemma4_attention_layer)
result=lower.build(g)
# All control tensors are symbolic CPU graph metadata, never GPU payloads.
controls={name:tensor(name,shape,mirage.int64) for name,shape in
    [('resident_next_token',(1,)),('resident_state',(8,)),
     ('resident_output_tokens',(512,)),('resident_iteration_trace',(512,4))]}
maxima=tensor('resident_partial_maxima',(1,256),mirage.float32)
indices=tensor('resident_partial_indices',(1,256),mirage.int64)
r.gemma4_greedy_layer(result['logits'],maxima,indices,controls['resident_next_token'])
code=r.kn_graph.generate_task_graph(num_gpus=1,my_gpu_id=0)
from audit_graph import audit
structural=audit(json.loads(code['json_file']))
a.output.mkdir(parents=True,exist_ok=False)
(a.output/'resident_e2b.cu').write_text(code['cuda_code'])
(a.output/'resident_e2b_task_graph.json').write_text(code['json_file'])
(a.output/'structural_audit.json').write_text(json.dumps(structural,indent=2)+'\n')
receipt={'scope':'genuine35-layer CPU symbolic graph/codegen; no weight bytes/GPU execution/quality result',
    'target':a.target,'resident_control_metadata_only':True,'source_input_pins':pins,'native_raw_metadata_sha256':hashlib.sha256(raw).hexdigest(),
    'raw_native_control_quality_qualified':False,'raw_native_control_exact_reproduction':'8/9; case79 differs',
    'task_nodes':len(g.tasks),'emitted_task_nodes':len(result['emitted_tasks']),
    'weight_shapes_from_actual_native_metadata':True,'native_weights_bound_for_runtime':False,
    'symbolic_owner_caches':15,'shared_KV_readers':20,
    'source_sha256':{str(path):hashlib.sha256(path.read_bytes()).hexdigest() for path in
                     (Path(__file__),base/'decode_graph_v3.py',base/'lowerer.py',config_path)},
    'generated_sha256':{path.name:hashlib.sha256(path.read_bytes()).hexdigest() for path in a.output.iterdir() if path.is_file()}}
(a.output/'receipt.json').write_text(json.dumps(receipt,indent=2)+'\n')
print(json.dumps(receipt,indent=2))
