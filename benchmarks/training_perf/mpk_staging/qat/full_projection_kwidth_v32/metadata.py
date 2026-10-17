"""Checkpoint-header-bound original31B output projections, no payload imports."""
from pathlib import Path
import hashlib,importlib.util,json,struct,sys
HERE=Path(__file__).parent;ROOT=Path('/home/kd/Desktop/proj/gemma_swe');CONFIG=ROOT/'models/gemma-4-31b-it-qat-w4a16-ct/config.json';MODEL=CONFIG.parent/'model.safetensors'
def imported(path,name):
 spec=importlib.util.spec_from_file_location(name,path);m=importlib.util.module_from_spec(spec);sys.modules[name]=m;spec.loader.exec_module(m);return m
def headers():
 if hashlib.sha256(CONFIG.read_bytes()).hexdigest()!='b100d85e571c25b688e82919d819253063a1defb0e6cee3b9b1c1fbad99bd0c2':raise ValueError('Original31B config changed')
 with MODEL.open('rb') as f:
  n=struct.unpack('<Q',f.read(8))[0]
  if not 0<n<=32*1024**2:raise ValueError('Header bound')
  raw=f.read(n)
 expected=json.loads((ROOT/'benchmarks/inference_records/performance/adk_inference_20m_20261016/preparation/mpk_cpu/qat/model_graph_v6/semantic_DAG.json').read_text())['header_sha256']
 if hashlib.sha256(raw).hexdigest()!=expected:raise ValueError('Original sealed checkpointheader differs')
 return json.loads(CONFIG.read_text())['text_config'],json.loads(raw),expected

def dimensions(layer):
 if type(layer)is not int or not 0<=layer<60:raise ValueError('Actual original layer index')
 c,h,sha=headers();full=c['layer_types'][layer]=='full_attention';n=5376;k=32*(512 if full else 256);prefix=f'model.language_model.layers.{layer}.self_attn.o_proj'
 for suffix,dtype,shape in [('weight_packed','I32',[n,k//8]),('weight_scale','BF16',[n,k//32]),('weight_shape','I64',[2])]:
  r=h[prefix+'.'+suffix]
  if r['dtype']!=dtype or r['shape']!=shape:raise ValueError('Actual original output-projection checkpoint metadata')
 return {'layer':layer,'N':n,'K':k,'prefix':prefix,'checkpoint_header_sha256':sha,'original_packed':h[prefix+'.weight_packed'],'original_scale':h[prefix+'.weight_scale'],'native_B_shape':[k//16,n*2],'native_scale_shape':[k//32,n],'native_B_dtype':'I32','native_scale_dtype':'BF16'}

def prepare(layer,sms,symbolic=True,observation=None):
 d=dimensions(layer);v11=imported(HERE.parent/'full_projection_integration_v11/plan.py','original_oproj_v11_v32')
 p=v11.prepare(d['N'],d['K'],sms,101376,observation=observation,symbolic=symbolic)
 return d,p
if __name__=='__main__':
 native=imported(HERE.parent/'full_projection_v8/native_plan.py','original_native_v32');result=[]
 for layer in range(60):
  d=dimensions(layer)
  for sms in (128,170):
   p=native.plan(d['N'],d['K'],sms,101376);result.append({'layer':layer,'N':d['N'],'K':d['K'],'sms':sms,'config':p['config'],'accepted_native128':p['config']['threads']==128,'checkpoint_prefix':d['prefix']})
 print(json.dumps(result,indent=2))
