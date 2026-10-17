"""Original31B text decode binding/semantic/task/memory plan; stdlib metadata only.

No tensor payload, Torch/Mirage import, device query, or inference capability.
"""
from pathlib import Path
from dataclasses import asdict
import collections,hashlib,importlib.util,json,math,struct,sys
ROOT=Path('/home/kd/Desktop/proj/gemma_swe');HERE=Path(__file__).parent
CONFIG=ROOT/'models/gemma-4-31b-it-qat-w4a16-ct/config.json';CHECKPOINT=CONFIG.parent/'model.safetensors'
PREP=ROOT/'benchmarks/inference_records/performance/adk_inference_20m_20261016/preparation'
WIDTH={'BF16':2,'I32':4,'I64':8};PREFIX='model.language_model.'
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def module(path,name):
 spec=importlib.util.spec_from_file_location(name,path);m=importlib.util.module_from_spec(spec);sys.modules[name]=m;spec.loader.exec_module(m);return m
SEMANTIC=HERE.parent/'model_graph_v6/graph.py';NATIVE=HERE.parent/'full_projection_v8/native_plan.py'
def header():
 with CHECKPOINT.open('rb') as f:
  n=struct.unpack('<Q',f.read(8))[0]
  if n>32*1024**2:raise ValueError('Header size outside original contract')
  raw=f.read(n)
 result=json.loads(raw);result.pop('__metadata__',None)
 for name,r in result.items():
  a,b=r['data_offsets'];size=math.prod(r['shape'])*WIDTH[r['dtype']]
  if not 0<=a<=b or b-a!=size:raise ValueError('Header original dtype/offset/shape mismatch: '+name)
 return result,hashlib.sha256(raw).hexdigest(),n

def interval(layer,position,c):
 if type(layer)is not int or not 0<=layer<60 or type(position)is not int or not 0<=position<32768:raise ValueError('Original B1 layer/absolute position')
 full=c['layer_types'][layer]=='full_attention';slots=32768 if full else 1024
 return {'start':0 if full else max(0,position-1023),'stop_exclusive':position+1,'store_slot':position%slots,'slots':slots,'owner':layer}

def build():
 if sha(CONFIG)!='b100d85e571c25b688e82919d819253063a1defb0e6cee3b9b1c1fbad99bd0c2':raise ValueError('Original31B config changed')
 handoff=PREP/'mpk_cpu/qat/model_graph_v6/handoff.json';retained=json.loads(handoff.read_text())
 for path,digest in retained['sha256'].items():
  if sha(path)!=digest:raise ValueError('Sealed240 shape/source audit changed')
 h,hh,hn=header()
 if hh!=json.loads((PREP/'mpk_cpu/qat/model_graph_v6/semantic_DAG.json').read_text())['header_sha256']:raise ValueError('Sealed original checkpoint header differs')
 config=json.loads(CONFIG.read_text());c=config['text_config'];g=module(SEMANTIC,'semantic31_v29').graph(config,h);native=module(NATIVE,'native31_v29')
 nodes=[{**asdict(n),'inputs':list(n.inputs)} for n in g.nodes];bindings={};runtime_fused=[];scratch=[];scratch128=[];configs=collections.Counter();gaps=collections.Counter();allphysical=set();caches=[]
 def bind(name):
  key=name if name.startswith(PREFIX) else PREFIX+name
  r=h[key]
  if key not in bindings:bindings[key]={'checkpoint_name':key,**r,'bytes':r['data_offsets'][1]-r['data_offsets'][0],'payload_loaded':False}
  return key
 for node in nodes:
  op=node['op'];a=node['attrs']
  if op=='original_qat_projection':
   components=[]
   for r in a['components']:
    prefix=r['checkpoint_prefix'];pk=bind(prefix+'.weight_packed');sc=bind(prefix+'.weight_scale');sh=bind(prefix+'.weight_shape');allphysical.add(prefix)
    components.append({'original_prefix':prefix,'rows':r['output_rows'],'packed_binding':pk,'scale_binding':sc,'shape_binding':sh})
   # This describes required native loader outputs; it does not create/repack
   # tensors or claim their observed layout/hash/dispatch.
   n,k=a['N'],a['K'];fused={'name':node['name'],'N':n,'K':k,'components_in_native_order':components,'original_fused_B':{'dtype':'I32','shape':[k//16,n*2],'bytes':n*k//2},'original_permuted_scales':{'dtype':'BF16','shape':[k//32,n],'bytes':n*k//16},'runtime_binding_observed':False,'native_dispatch':{}}
   for sms in (128,170):
    p=native.plan(n,k,sms,101376);cfg=p['config'];counts=collections.Counter(x['native_CTA'] for x in p['chunks']);maxrows=max(counts.values());partial=len(p['chunks'])*16*cfg['thread_N']*4;reduced=n*64
    fused['native_dispatch'][str(sms)]={'config':cfg,'active_CTAs':len(counts),'max_exports_per_CTA':maxrows,'partials_bytes':partial,'reduced_bytes':reduced,'largest_partial_plus_reduced':partial+reduced,'source_planner_only':True}
    configs[f'sms{sms}/threads{cfg["threads"]}/K{k}/N{n}']+=1
    if cfg['threads']==256:gaps[f'sms{sms}_native256_projections']+=1
    if maxrows>3:gaps[f'sms{sms}_wholeCTA_exports_exceed_TaskDesc3']+=1
    if k not in (5376,21504):gaps['Task133_current_K_guard_rejects']+=int(sms==128)
    if sms==170:scratch.append(partial+reduced)
    else:scratch128.append(partial+reduced)
   node['inputs']=[node['inputs'][0],f'native.{node["name"]}.B',f'native.{node["name"]}.scales'];runtime_fused.append(fused);a.update(TaskTypes=[133,132,134],original_native_fusion_order=True,lowering='native wholeCTA partials -> original orderedFP32 -> nativeBF16 epilogue; gaps enumerated separately')
  elif op=='rmsnorm_bf16':
   if len(node['inputs'])>1:node['inputs'][1]=bind(node['inputs'][1])
   width=a['normalized_width']
   if len(node['inputs'])>1 and (h[node['inputs'][1]]['dtype']!='BF16' or h[node['inputs'][1]]['shape']!=[width]):raise ValueError('Original learned norm shape/dtype')
   a.update(TaskType=122,device_rows=node['shape'][-1]//width,headwise=True,weight_offset=0,original_BF16_boundary=True,numerically_qualified=False)
  elif op in ('original_scalar_mul',):
   node['inputs'][1]=bind(node['inputs'][1])
   if h[node['inputs'][1]]['dtype']!='BF16' or h[node['inputs'][1]]['shape']!=[1]:raise ValueError('Original learned layer scalar shape/dtype')
   a.update(scalar_dtype=h[node['inputs'][1]]['dtype'],scalar_shape=h[node['inputs'][1]]['shape'])
  elif op=='lookup':node['inputs'][1]=bind(node['inputs'][1])
  elif op=='original_bf16_dense_head':node['inputs'][1]=bind(node['inputs'][1]);a.update(tied_original_storage=True,TaskType=120,numerically_qualified=False)
  elif op=='original_bf16_scalar_mul':a.update(scalar_dtype='BF16',scalar_shape=[],source='Gemma4TextModel normalizer=torch.tensor(sqrt5376,dtype=model_config.dtype)',needs_actual_runtime_binding=True)
  elif op=='native_multihead_kv_store':
   layer=a['owner'];full=c['layer_types'][layer]=='full_attention';nk,d,slots=(4,512,32768) if full else (16,256,1024);entry={'layer':layer,'kind':c['layer_types'][layer],'NK':nk,'D':d,'slots':slots,'K':{'dtype':'BF16','shape':[slots,nk,d]},'V':{'dtype':'BF16','shape':[slots,nk,d]},'bytes':2*slots*nk*d*2,'shared_with_other_layers':False};caches.append(entry)
   node['inputs']=[*node['inputs'][:3],f'cache.{layer}.K',f'cache.{layer}.V'];a.update(TaskType=135,store='position%1024 if sliding else position',slots=slots,owner_only=True,status='V12CPUcompiled ring callback; actual native metadata/export and numerical gate pending')
  elif op=='native_multihead_attention':
   layer=int(node['name'].split('.')[1]);node['inputs'] += [f'cache.{layer}.K',f'cache.{layer}.V'];a.update(TaskType=136,slots=32768 if a['window']==0 else 1024,native_unnormalized_P_cast='BF16 beforePV',softmax_denominator='FP32',attention_softcap=None,head_mapping='q_head//(NQ/NK)',status='V12 originalgeometry callback bringup; scalar/Triton reduction equivalence unqualified')
  elif op=='original_gemma_rope':a.update(TaskType=123,is_neox_style=True,source_cache_dtype='BF16',cache_required_shape=[32768,a['head_dim']],active_rotary_pairs=64 if a['head_dim']==512 else 128,native_cache_required=True,numerically_qualified=False)
 # Every physical original text projection appears once in the checkpoint,
 # while full-attention V reuses K checkpoint bytes into a distinct native slot.
 text={k:r for k,r in h.items() if k.startswith(PREFIX)};classes=collections.Counter()
 for k,r in text.items():
  category='packed' if k.endswith('.weight_packed') else 'scales' if k.endswith('.weight_scale') else 'shape_metadata' if k.endswith('.weight_shape') else 'tied_BF16_embedding_head' if k.endswith('embed_tokens.weight') else 'other_BF16_parameters'
  classes[category]+=r['data_offsets'][1]-r['data_offsets'][0]
 duplicate_packed=sum(r['original_fused_B']['bytes'] for r in runtime_fused)-classes['packed'];duplicate_scales=sum(r['original_permuted_scales']['bytes'] for r in runtime_fused)-classes['scales'];kv=sum(r['bytes'] for r in caches);runtime_weights=sum(classes.values())-classes['shape_metadata']+duplicate_packed+duplicate_scales
 extra={'normalizer_BF16':2,'RoPE_32K_minimum_BF16':32768*(256+512)*2,'logits_BF16':262144*2,'token_position_I64':16,'QAT_reusable_scratch_max_sms170':max(scratch),'QAT_all_disjoint_scratch_sum_sms170':sum(scratch),'QAT_reusable_scratch_max_sms128':max(scratch128),'QAT_all_disjoint_scratch_sum_sms128':sum(scratch128)}
 activation_bytes=sum(math.prod(n['shape'])*2 for n in nodes if n['shape']);capacity_path=PREP/'mpk_cpu/hardware_gpu1_memory_v1.json';capacity=json.loads(capacity_path.read_text());capline=capacity['stdout'].strip().split(', ');capacity_bytes=int(capline[-1])*1024**2
 if capacity['returncode']!=0 or capline[:2]!=['GPU-5e863c21-e0f3-44d3-5f6e-806a9e1efb67','NVIDIA GeForce RTX 5090']:raise ValueError('Cached actual5090 capacity identity')
 ops=collections.Counter(n['op'] for n in nodes)
 return {'scope':'Executable CPU metadata planner only; not executable GPU graph/inference. Original31B60layer B1 32K text decode.','context':32768,'compaction':24576,'checkpoint_payload_bytes_loaded':0,'checkpoint_header_sha256':hh,'checkpoint_header_bytes':hn,'checkpoint_tensor_count':len(h),'text_tensor_count':len(text),'original_physical_QAT_matrices':len(allphysical),'logical_fused_QAT_projections':len(runtime_fused),'nodes':nodes,'bindings':bindings,'native_fused_bindings':runtime_fused,'caches':caches,'operation_counts':dict(ops),'native_configs':dict(configs),'specific_runtime_gaps':dict(gaps),'memory':{'checkpoint_text_classes':dict(classes),'native_full_K_equals_V_extra_packed':duplicate_packed,'native_full_K_equals_V_extra_scales':duplicate_scales,'runtime_text_weight_bytes_no_original_staging_copy':runtime_weights,'BF16_ring_KV_bytes':kv,'scratch_and_small_buffers':extra,'native_weights_plus_ring_GiB':(runtime_weights+kv)/2**30,'known_model_KV_reusable_QAT_scratch_minimum_bytes':runtime_weights+kv+sum(v for k,v in extra.items() if k not in ('QAT_all_disjoint_scratch_sum_sms170','QAT_all_disjoint_scratch_sum_sms128','QAT_reusable_scratch_max_sms128')),'all_disjoint_semantic_activation_BF16_bytes':activation_bytes,'cached_hardware_capacity_receipt':str(capacity_path),'cached_hardware_capacity_receipt_sha256':sha(capacity_path),'cached_GPU1_capacity_bytes':capacity_bytes,'known_weights_KV_QATdisjoint_activations_RoPE_bytes':runtime_weights+kv+sum(scratch)+activation_bytes+50331648+2+16,'unaccounted':['native prefill KV pool coexistence','CUDA context/cuBLAS/Marlin workspaces/allocator reserves','fullmodel generated activation scratch and scheduler/event queues','native full-length RoPE cache beyond32K views','temporary checkpoint unpack/repack/staging copies','sampling/logits/upcast and runtime request buffers'],'TP1_32GiB_fit':'Necessary weight+KV lower-bound only; not capacity qualification or live memory availability'},'position_policy':{'B1':True,'absolute_position':[0,32767],'sliding_interval':'[max(0,p-1023),p] inclusive; storep%1024','full_interval':'[0,p] inclusive','native_prefill_firsttoken_in_cap':True,'remaining_generation_limit':'min(existing cap,32768-prompt_length)','reuse_resumption_cancellation':'Not implemented/qualified'},'binding_failures_unchanged':['native256 worker pools/routing not implemented','Task133 original o_projK8192/16384 unsupported','wholeCTA output capacity must be checked for every native shape','native loaded fused/repacked/scales/source scalar/cache metadata and pointer ownership unobserved','31B attention/norm/RoPE/GELU/head numerical/fullmodel gates pending','nearestBF16 floor0.11549938962888617>.1 rejects current numerical qualification'],'source_sha256':{str(p):sha(p) for p in [CONFIG,SEMANTIC,NATIVE,handoff,Path(__file__),ROOT/'benchmarks/.venv/lib/python3.12/site-packages/vllm/model_executor/models/gemma4.py',HERE.parent/'attention_ring_v12/cache_export.py',HERE.parent/'full_projection_runtime_cta_v23/runtime_CTA.patch',ROOT/'benchmarks/.venv/lib/python3.12/site-packages/vllm/model_executor/layers/logits_processor.py',capacity_path]}}
if __name__=='__main__':
 import argparse
 p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True);a=p.parse_args()
 if a.output.exists():raise ValueError('Never overwrite retained plan')
 r=build();a.output.parent.mkdir(parents=True,exist_ok=True);a.output.write_text(json.dumps(r,indent=2)+'\n');print(json.dumps({k:r[k] for k in ['original_physical_QAT_matrices','logical_fused_QAT_projections','specific_runtime_gaps','memory']},indent=2))
