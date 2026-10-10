"""Focused graph source review; reuses the frozen operation arithmetic review."""
import argparse,ast,builtins,contextlib,hashlib,importlib.util,io,json,os,pkgutil,random,resource,runpy,signal,sys,time,types
from datetime import datetime,timezone
from pathlib import Path
H=Path(__file__).resolve().parent
P='e2b-grpo-inference-graph-independent-resume-20261011-'
A='e2b-grpo-inference-graph-screen-resume-20261011-'
OLD='e2b-grpo-inference-megakernel-resume-20261011-'
OUT=H/(P+'source-review-v1.json');MD=H/(P+'source-review-v1.md')
EXPECTED={'worker-v1.py':(5399,'e9ce6a32e792ed1486c50aa3e3dcd12327fd88b7538137110fdd35a1cf815f34'),
 'source-proof-v1.py':(11275,'3115fb1637b0ef36ec6a5a6ac3b52129caf7eaa0b47fbdef3706057f7bc565f8'),
 'source-proof-v1.json':(4046,'dddf5a3d2a4b36ae31052d6d9f703c30c998f325f9a86e13a2ccc354f51d3add'),
 'preparation-v1.json':(6164,'9e88720f0d50a0dd01f1fa760010c14966c726bfee8cda3c911b8a56d30fecb5'),
 'guide-v1.md':(1410,'d97bb1489139836f584770b7d5b016c5fcb8161f5ab1b9f1b0ada3e02629c9e6')}
def require(value,message):
 if not value:raise ValueError(message)
def pin(path):
 data=path.read_bytes();return dict(path=str(path),bytes=len(data),sha256=hashlib.sha256(data).hexdigest())
def main():
 began=time.monotonic();require(os.sched_getaffinity(0)=={44} and os.environ.get('CUDA_VISIBLE_DEVICES')=='','CPU44 only')
 require(all(os.environ.get(k)=='1' for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS')),'Math threads1')
 resource.setrlimit(resource.RLIMIT_AS,(1<<30,)*2);signal.alarm(120);sys.dont_write_bytecode=True;sys.pycache_prefix='/tmp/graph_independent_no_cache_'+str(os.getpid())
 argparse.ArgumentParser();source_bytes=[0]
 def audit(event,args):
  if event=='import':require(str(args[0]).split('.')[0] not in ('torch','triton','vllm','numpy','transformers','safetensors'),'No framework imports')
  if event!='open' or not isinstance(args[0],(str,bytes,os.PathLike)):return
  path=Path(os.fsdecode(args[0])).resolve();mode,flags=args[1:3]
  write=(isinstance(mode,str) and any(c in mode for c in 'wax+')) or bool(flags&(os.O_WRONLY|os.O_RDWR|os.O_CREAT|os.O_TRUNC|os.O_APPEND))
  if write:require(path in (OUT,MD),'Only owned review outputs');return
  require(path.parent==H or '/site-packages/vllm/lora/' in str(path),'Source-only read')
  require(path.suffix in ('.py','.md','.json') and path.stat().st_size<=1<<20,'Single source cap')
  source_bytes[0]+=path.stat().st_size;require(source_bytes[0]<=32<<20,'Source aggregate cap')
 sys.addaudithook(audit)
 packet={}
 for name,(size,digest) in EXPECTED.items():
  path=H/(A+name);ref=pin(path);require((ref['bytes'],ref['sha256'])==(size,digest) and not path.stat().st_mode&0o222,'Frozen packet pin');packet[name]=ref
 prep=json.loads((H/(A+'preparation-v1.json')).read_bytes());producer=json.loads((H/(A+'source-proof-v1.json')).read_bytes())
 require(producer['passed'] and all(producer['gates'].values()) and prep['default_off'] and not prep['dispatch_allowed'],'Held source-only packet')
 previous=pin(H/'e2b-grpo-inference-independent-resume-20261011-source-review-v1.json')
 require(previous['sha256']=='5bd8c06da28ac36a3c8b892426a2e7f8ab6fef3fa782c1165bb86747db4e9e53','Prior unchanged arithmetic review')
 old=(H/(OLD+'operation-worker-v1.py')).read_text();worker=H/(A+'worker-v1.py')
 namespace={'__name__':'independent_graph_worker','__file__':str(worker)}
 exec(compile(worker.read_bytes(),str(worker),'exec'),namespace);expanded=namespace['source']()
 restored=expanded.replace(namespace['NEW_TIMING'],namespace['OLD_TIMING'])
 restored=restored.replace("P='"+A+"'","P='"+OLD+"'").replace("HERE/(OLD+'candidate-v1.py')","HERE/(P+'candidate-v1.py')")
 restored=restored.replace('root_admitted_e2b_lora_expand_SM120_graph_operation_v1','root_admitted_e2b_lora_expand_SM120_operation_v1').replace('e2b_lora_expand_SM120_graph_operation_screen_v1','e2b_lora_expand_SM120_operation_screen_v1')
 restored=restored.replace("energy_scope='One graph replay of 100 reset+expand pairs per CUDA event window; energy unmeasured',timing_scope='GPU reset+native add per captured pair; one host graph submission per 100 operations; not actor latency',graph_original_adds_per_replay=REPLAYS,complete_graph_output_checks=True,stable_pointer_checks=True","energy_scope='Single short CUDA event intervals; no trustworthy isolated energy comparison claimed'")
 require(restored==old,'Whole operation source inverse')
 oldprep=json.loads((H/(OLD+'preparation-v1.json')).read_bytes())
 require(prep['source_sha256']=={**oldprep['source_sha256'],str(worker):packet['worker-v1.py']['sha256']},'Only graph worker added to exact source map')
 for path,digest in prep['source_sha256'].items():require(pin(Path(path))['sha256']==digest,'Fresh installed/source pin')
 # Reuse only frozen helper descriptors, not the author's writer or audit/main.
 proof_tree=ast.parse((H/(A+'source-proof-v1.py')).read_text())
 body=next(n for n in proof_tree.body if isinstance(n,ast.FunctionDef) and n.name=='main').body
 first=next(i for i,n in enumerate(body) if isinstance(n,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='pending' for t in n.targets))
 last=next(i for i,n in enumerate(body) if isinstance(n,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='source_map' for t in n.targets))
 fixture=ast.FunctionDef(name='fixture',args=ast.arguments(posonlyargs=[],args=[],kwonlyargs=[],kw_defaults=[],defaults=[]),body=body[first:last]+[ast.Return(ast.Call(func=ast.Name(id='locals',ctx=ast.Load()),args=[],keywords=[]))],decorator_list=[])
 tree=ast.fix_missing_locations(ast.Module(body=[fixture],type_ignores=[]));scope={**globals(),'namespace':namespace,'expanded':expanded,'worker':worker}
 exec(compile(tree,'<frozen_graph_descriptor_fixture>','exec'),scope)
 with contextlib.redirect_stdout(io.StringIO()):values=scope['fixture']()
 negatives=list(values['negatives']);outputs=values['outputs'];pointers=values['pointers'];x=values['x'];weights=values['weights'];initial=values['initial'];args=values['args'];torch=values['torch'];Tensor=values['Tensor']
 for name,tensor in (('Changed weight pointer',weights[0]),('Changed initial/base pointer',initial),('Changed native output pointer',outputs['native'])):
  tensor.pointer+=1
  try:namespace['check_replays'](torch,outputs,Tensor(10),pointers,x,weights,initial,args)
  except ValueError:negatives.append(name)
  else:raise AssertionError('Pointer guard accepted '+name)
  finally:tensor.pointer-=1
 # Check the exact rendered timing block: one graph submission, no reset outside graph.
 block=ast.parse('def timing():\n'+namespace['NEW_TIMING']).body[0]
 event_loop=next(n for n in ast.walk(block) if isinstance(n,ast.For) and isinstance(n.target,ast.Name) and n.target.id=='arm' and isinstance(n.iter,ast.Name) and n.iter.id=='order')
 replay=[n for n in ast.walk(event_loop) if isinstance(n,ast.Call) and isinstance(n.func,ast.Attribute) and n.func.attr=='replay']
 require(len(replay)==1 and not any(isinstance(n,ast.Call) and isinstance(n.func,ast.Attribute) and n.func.attr=='copy_' for n in ast.walk(event_loop)),'One captured graph per event window')
 require('start.record();graphs[arm].replay();end.record();end.synchronize()' in namespace['NEW_TIMING'],'Event bracket excludes validation')
 require('milliseconds/REPLAYS' in namespace['NEW_TIMING'] and "[('native','candidate'),('candidate','native')]*6" in namespace['NEW_TIMING'],'100-pair timing and balanced12 trials')
 require('initial.clone()' in expanded and 'for widths in CASES:' in expanded and 'for input_dtype in (torch.float32,torch.bfloat16):' in expanded,'Distinct outputs and inputs live within entire case')
 require(prep['timing']['original_adds_per_graph_replay']==namespace['REPLAYS']==100 and prep['budget']==oldprep['budget'],'Exact graph count/resource envelope')
 gates=dict(frozen_packet_and_exact_source_map=True,whole_original_worker_inverse=True,prior_arithmetic_reference_sampler_evidence_reused=True,actual_capture_helpers_record100_reset_expand_pairs=True,repeated_replay_preserves_one_shot_add=True,all_input_weight_base_output_metadata_pointer_guards=True,distinct_output_storage_and_case_lifetimes_preserved=True,reference_pair_validation_after_warm_and_every_trial=True,one_graph_event_per100_pairs_includes_identical_reset=True,balanced12_pairs_and8warm_replays=True,physical_defaultoff_framework_free=True,actual_capture_resources_launcher_outputparent_and_fullcycle_held=True)
 result=dict(schema='independent_e2b_graph_operation_source_review_v1',source_review_passed=True,blockers=[],gates=gates,packet=packet,reviewed_source_sha256=prep['source_sha256'],prior_operation_review=previous,proof_source=pin(Path(__file__)),negative_controls=negatives,scope='Source-only whole inverse and actual helper descriptor controls; no CUDA graph capture or numerical/performance result. Frozen descriptor fixture is reused without author main/output/audit code.',pointer_scope='Tensor storage pointers for x, all weights, initial, both outputs and tensor metadata; original case-local references stay alive through final event synchronization and validation.',timing_scope='100 original expand operations each preceded by captured GPU output reset; single host graph replay per event window, batch and per-add including reset; no actor/request/fullcycle latency or energy claim.',root_holds=['Exact graph schema/admitted source plan and interpreter/backend/device closure','Pinned graph launcher NUMEXPR=1 and existing absolute output parent','Fresh exclusive UUID lease/3CPU/math1/4GiB RSS/180s/1GiB CUDA reserved/2MiB output','Actual CUDA capture/pointer/finite/reference/paired timing and fit','Actor/sampler/learner/fullcycle/quality/comparable gain'],framework_imports=0,actual_GPU_calls=0,actual_payload_bytes=0,quality_qualified=False,performance_qualified=False,created_utc=datetime.now(timezone.utc).isoformat(),resources=dict(CPU=44,math_threads=1,CUDA_VISIBLE_DEVICES='',RAM_hard_bytes=1<<30,wall_hard_seconds=120,source_metadata_bytes=source_bytes[0],wall_seconds=time.monotonic()-began,peak_RSS_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss))
 require(not OUT.exists() and not MD.exists(),'Append-only owned outputs')
 raw=(json.dumps(result,indent=2,allow_nan=False)+'\n').encode();text=('Graph operation source review PASS: 12 gates, 7 focused negatives; no source blockers.\n\nThe whole worker inverse preserves the frozen operation, arithmetic, reference, sampler and admission contracts. Actual capture-helper descriptors record 100 reset/expand pairs for each arm; repeated replays retain a one-shot add. Guards cover input, weight, base, both output and metadata pointers. Case-local tensor references and distinct output clones survive all timed replays. Reference and pair checks run after warmup and each trial.\n\nEach CUDA event window contains one graph submission with 100 GPU resets and original expands; per-add timing includes the identical reset cost. Twelve balanced shuffled pairs and eight graph warm replays are preserved. Energy, actor latency, fit, numerical results and full-cycle quality remain held.\n\nPhysical default-off is framework-free. Root must supply a pinned NUMEXPR launcher, existing absolute output parent, exact graph plan, package/device/lease/resource closure and actual CUDA validation. No GPU, framework or actual artifacts were read.\n').encode()
 OUT.write_bytes(raw);MD.write_bytes(text)
 exported=[dict(path=str(OUT),bytes=len(raw),sha256=hashlib.sha256(raw).hexdigest()),dict(path=str(MD),bytes=len(text),sha256=hashlib.sha256(text).hexdigest()),result['proof_source']]
 for path in (OUT,MD,Path(__file__)):path.chmod(0o444)
 signal.alarm(0);print(json.dumps(dict(source_review_passed=True,gates=len(gates),negatives=len(negatives),pins=exported,resources=result['resources'])))
if __name__=='__main__':main()
