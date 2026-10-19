"""Closed-only QAT operation audit. Stdlib only; no GPU/model execution."""
from pathlib import Path
import argparse,ast,collections,hashlib,importlib.util,json,math,struct
PARSER=Path('/home/kd/Desktop/proj/gemma_swe/benchmarks/inference_records/performance/adk_inference_20m_20261016/preparation/mpk_cpu/e2b/closed_audit_v9/sources_v1/audit.py')
PARSER_SHA='eb129dd148b79a7284875f1e41e69c0eecace371a6d9c225e256168fa20cb6af'
EXPECTED=Path('/alex/gemma_swe_artifacts/adk_inference_20m_20261016/mpk_qat_task126_codegen_v5/qat_two_tiles_task_graph.json')
EXPECTED_SHA='d393ddf40323c3c9a2733d1544e0c1c59b3d8e2a6887ddd3ab9924ea7d7fcc49'
LABEL='adk-qat-original-task126-stage4-sm120-20261017-v7'
REFERENCE_SHA='dc755a58fe5e1c45402112cd35122b3c6402c88a7e8354d120f23405559b8729'
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def load(p):return json.loads(Path(p).read_text())
def need(ok,message):
 if not ok:raise ValueError(message)
def parser():
 need(sha(PARSER)==PARSER_SHA,'Pinned V9 parser changed')
 spec=importlib.util.spec_from_file_location('_qat_operation_v9_parser',PARSER);module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
 # Select operation task expectations for the same exact raw/CSV/Perfetto
 # decoder. This changes no pinned parser source or GPU/runtime behavior.
 module.MODEL_TYPES={126:2,10:1}
 return module

def decode_bf16(path):
 raw=Path(path).read_bytes();need(len(raw)==128,'Original output must contain64 BF16 values')
 return [struct.unpack('<f',struct.pack('<I',v<<16))[0] for v in struct.unpack('<64H',raw)]
def metrics(values,reference):
 need(len(values)==len(reference)==64 and all(math.isfinite(v) for v in values+reference),'Complete finite actual/reference tile required')
 norm=math.fsum(x*x for x in reference);need(norm>0,'Nonzero fixed original reference required')
 delta=[x-y for x,y in zip(values,reference,strict=True)]
 relative=math.sqrt(math.fsum(x*x for x in delta)/norm);maximum=max(abs(x) for x in delta)/math.sqrt(norm/64)
 return {'relative_l2':relative,'max_error_over_reference_rms':maximum,'passed':relative<=.01 and maximum<=.1}

def closed_audit(root,spec_path,spec_sha,receipt_path):
 # Read only the exact parent receipt until its terminal state is established.
 receipt=load(receipt_path);need(receipt.get('finished_utc') and type(receipt.get('exit_code')) is int,'Parent not closed; no worker artifacts read')
 need(receipt['label']==LABEL,'Wrong QAT parent receipt')
 need(sha(spec_path)==spec_sha,'Admitted QAT spec changed');spec=load(spec_path);need(spec['queue_label']==LABEL,'Wrong QAT candidate label')
 root=Path(root);need(str(root)==spec['output_dir'],'Closed worker result directory differs from admitted candidate')
 result={'scope':'Two original QAT partial-projection operation tiles only; not full model/persistent decoding/quality/performance','operation_screen_passed':False,'full_model':False,'full_quality_qualified':False,'speedup_claim':False,'receipt':receipt,'checks':{},'evidence_sha256':{str(spec_path):spec_sha,str(receipt_path):sha(receipt_path)},'partial_artifacts_retained':True}
 def check(name,fn):
  try:result['checks'][name]={'passed':True,'detail':fn()}
  except Exception as e:result['checks'][name]={'passed':False,'error_type':type(e).__name__,'error':str(e)}
 def read(p):
  p=Path(p);result['evidence_sha256'][str(p)]=sha(p);return load(p)
 check('terminal_success',lambda:need(receipt['exit_code']==0 and not receipt.get('timed_out',False),'Closed parent failed/timed out; partial evidence retained'))
 def source_gate():
  for p,d in spec['source_sha256'].items():need(sha(p)==d,'Admitted source/input changed: '+p)
  return {'source_pins':len(spec['source_sha256'])}
 check('admitted_sources',source_gate)
 factory=read(spec['runtime_spec_path']);need(sha(spec['runtime_spec_path'])==spec['runtime_spec_sha256'],'Factory spec SHA differs')
 reference_path=Path(spec['FP64_audit']);need(sha(reference_path)==REFERENCE_SHA and spec['source_sha256'][str(reference_path)]==REFERENCE_SHA,'Fixed original FP64 reference differs')
 reference=read(reference_path);need(reference['completed'] and len(reference['tiles'])==2 and all(t['BF16_representation_floor_passed'] for t in reference['tiles']),'Incomplete fixed reference/floor audit')
 partial=read(root/'partial.json') if (root/'partial.json').is_file() else None
 def output_gate():
  phases={};hashes={}
  for phase in ('native_before','persistent_candidate','native_after'):
   phases[phase]=[]
   for tile in range(2):
    path=root/f'{phase}_tile{tile}.bf16';digest=sha(path);result['evidence_sha256'][str(path)]=digest
    m=metrics(decode_bf16(path),reference['tiles'][tile]['exact_original_represented_weight_FP64'])
    need(m['passed'],phase+' failed unchanged FP64 gate for tile'+str(tile))
    row=partial['phases'][phase][tile] if partial else None
    need(row and row['tile']==tile and row['sha256']==digest,'Worker partial output hash/identity differs')
    for key in ('relative_l2','max_error_over_reference_rms'):need(math.isclose(row['numerical'][key],m[key],rel_tol=1e-13,abs_tol=1e-15),'Worker metric differs from independent recomputation')
    need(row['numerical']['passed'] is True,'Worker numerical gate failed')
    phases[phase].append({'tile':tile,'sha256':digest,'recomputed_FP64':m});hashes.setdefault(tile,set()).add(digest)
  need(all(len(v)==1 for v in hashes.values()),'Native before/candidate/after BF16 bits differ')
  return phases
 check('original_BF16_and_recomputed_FP64',output_gate)
 module=parser();result['evidence_sha256'][str(PARSER)]=PARSER_SHA
 def graph_gate():
  need(sha(EXPECTED)==EXPECTED_SHA,'Retained QAT codegen graph changed');expected=read(EXPECTED);actual=read(root/'mpk_generated/task_graph_rank0.json');counts=module.validate_graph(actual)
  need(counts==collections.Counter({0:1,10:1,126:2}),'Not exactly two original Task126 graph tasks')
  need(module.canonical_graph(actual)==module.canonical_graph(expected),'QAT graph dependencies/aliases differ from retained actual codegen')
  return {'task_counts':dict(counts),'same_canonical_graph':True}
 check('two_tile_graph',graph_gate)
 def trace_gate():
  profiler=Path(factory['mirage_python_path'])/'mirage/mpk/profiler_persistent.py';need(sha(profiler)==factory['source_sha256'][str(profiler)],'Actual profiler source changed')
  tree=ast.parse(profiler.read_text());names=ast.literal_eval(next(n.value for n in tree.body if isinstance(n,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='event_name_list' for t in n.targets)))
  stem=root/'task126_trace';meta=read(str(stem)+'.profiler.json')
  need(meta['source_sha256']==factory['source_sha256'],'Raw trace admitted source map mismatch')
  need(meta['factory_sha256']==factory['source_sha256'][spec['runtime_factory_source']],'Raw trace observer factory differs')
  trace=module.audit_trace(stem,factory,{0:1,10:1,126:2},names)
  for p,d in trace['artifacts_sha256'].items():result['evidence_sha256'][p]=d
  return trace
 check('raw_header_capacity_CSV_Perfetto_wrap',trace_gate)
 def completion_gate():
  completion=read(root/'completion.json');need(completion['completed'] and completion['operation_screen_passed'],'Missing successful operation completion')
  need(not completion['full_model'] and not completion['persistent_model_decoding'] and not completion['promoted'],'Operation result was incorrectly promoted')
  need(partial and 'failure' not in partial,'Retained failure prohibits success')
  return {'operation_only':True}
 check('unpromoted_completion',completion_gate)
 result['operation_screen_passed']=all(c['passed'] for c in result['checks'].values());return result
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--input-dir',type=Path,required=True);p.add_argument('--spec',type=Path,required=True);p.add_argument('--spec-sha256',required=True);p.add_argument('--queue-receipt',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
 try:report=closed_audit(a.input_dir,a.spec,a.spec_sha256,a.queue_receipt)
 except Exception as e:report={'operation_screen_passed':False,'error_type':type(e).__name__,'error':str(e),'partial_artifacts_retained':True,'GPU_execution':False}
 need(not a.output.exists(),'Never overwrite audit evidence');a.output.write_text(json.dumps(report,indent=2)+'\n');raise SystemExit(0 if report['operation_screen_passed'] else 1)
