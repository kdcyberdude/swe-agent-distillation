"""Closed V18 native token/functional/compiler-source audit. CPU stdlib only.

Public answers are loaded only after terminal receipt and never used for prompts.
"""
from pathlib import Path
import ast,collections,hashlib,json,re
from decimal import Decimal,InvalidOperation
ROOT=Path('/home/kd/Desktop/proj/gemma_swe');ART=Path('/alex/gemma_swe_artifacts/adk_inference_20m_20261016')
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def load(p):return json.loads(Path(p).read_text())
def rows(p):return [json.loads(l) for l in Path(p).read_text().splitlines()]
def numeric_grader():
 p=ROOT/'benchmarks/training_perf/inference_quality.py'
 if sha(p)!='5c44ade86b6f397034e14f8232621fc85292ffae77cea482fa09774718364cf3':raise ValueError('Original numeric grader source changed')
 tree=ast.parse(p.read_text());f=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='numeric_answer');env={'re':re,'Decimal':Decimal,'InvalidOperation':InvalidOperation};exec(compile(ast.Module(body=[f],type_ignores=[]),str(p),'exec'),env);return env['numeric_answer'],p
def graph_ops(p):
 text=Path(p).read_text();tree=ast.parse(text)
 counts=collections.Counter(n.func.attr for n in ast.walk(tree) if isinstance(n,ast.Call) and isinstance(n.func,ast.Attribute))
 return {'bytes':len(text.encode()),'sha256':sha(p),'calls':dict(counts),'copy_calls':counts['copy_'],'fill_calls':counts['fill_'],'add_mutations':counts['add_']}
def audit():
 job=ROOT/'benchmarks/results/training_perf/gpu_queue/jobs/adk-e2b-32k-mpk-native-observer-20261017-v18';receipt=load(job/'receipt.json')
 if not receipt.get('finished_utc') or receipt.get('label')!='adk-e2b-32k-mpk-native-observer-20261017-v18':raise ValueError('Exact closed parent required before worker/reference reads')
 root=ART/'e2b_mpk_screen_v18/generation';specpath=ART/'e2b_mpk_screen_candidate_v18/screen_spec.json';spec=load(specpath)
 if sha(specpath)!='11498ff4b566d899e5a9762008287556bd197d44dc677c94707db8189292e76e':raise ValueError('Pinned V18 candidate changed')
 current=rows(root/'native_controls.jsonl');originalpath=ROOT/'benchmarks/results/training_perf/gpu_queue/jobs/adk-e2b-32k-offline-batch85-control-native030-20261016-v1/worker/generation/outputs.jsonl'
 if sha(originalpath)!='854b31d82007bbf42f2c82b0213852a3ae101ed5d4126bc1e00711b378dd20bf':raise ValueError('Original native24 outputs changed')
 original=rows(originalpath);refmap={(r['phase'],r['index']):r for r in original};inputpath=Path(spec['input_path']);inputs=load(inputpath);prompts={r['index']:r['prompt_token_ids'] for r in inputs['requests']}
 contractpath=ROOT/'benchmarks/training_perf/research/inference_adk_e2b_api_functional_20261016_v1.json';contract=load(contractpath);record=next(r for r in contract['datasets'] if r['name']=='gsm8k');datapath=Path(record['path'])
 if sha(datapath)!=record['sha256']:raise ValueError('Pinned public dataset changed')
 data=rows(datapath)
 if len(data)!=record['count']:raise ValueError('Public corpus count differs')
 grade,graderpath=numeric_grader();out=[]
 for r in current:
  phase='batch_before' if r['call']==1 else 'serial_first';ref=refmap[phase,r['index']];a=r['token_ids'];b=ref['token_ids'];first=next((i for i,(x,y) in enumerate(zip(a,b)) if x!=y),None)
  if r['actual_prompt_token_ids']!=prompts[r['index']]:raise ValueError('Original actual prompt mismatch')
  answer=grade(r['text']);truth=grade(data[r['index']]['answer']);original_answer=grade(ref['text'])
  out.append({'call':r['call'],'phase':phase,'index':r['index'],'tokens':len(a),'reference_tokens':len(b),'tokens_exact':a==b,'text_exact':r['text']==ref['text'],'first_different_token_zero_based':first,'finish_reason':r['finish_reason'],'stop_reason':r['stop_reason'],'functional_numeric_passed':answer is not None and answer==truth,'reference_functional_numeric_passed':original_answer is not None and original_answer==truth,'same_numeric_answer':answer==original_answer,'prompt_exact':True,'preemptions':r['metrics']['num_preemptions']})
 old=ART/'e2b_closed_native_compile_cache_v1/cache/VLLM_CACHE_ROOT/torch_compile_cache/d71f4843c4/rank_0_0/backbone';new=root/'observer_graph_cache_v15/torch_compile_cache/f1bd40edea/rank_0_0/backbone';of=load(old/'cache_key_factors.json');nf=load(new/'cache_key_factors.json');differ=[k for k in sorted(set(of)|set(nf)) if of.get(k)!=nf.get(k)]
 worker=load(root/'worker_config.json');nativeconfig=inputs['config'];actual=worker['config'];configdiff={k:{'original':nativeconfig.get(k),'observed':actual.get(k)} for k in sorted(set(nativeconfig)|set(actual)) if nativeconfig.get(k)!=actual.get(k)}
 absent=[name for name in ('native_target_gate.json','native_observer_provenance.json','completion.json') if not (root/name).exists()]
 paths=[job/'receipt.json',specpath,root/'failure.json',root/'native_controls.jsonl',root/'worker_config.json',originalpath,inputpath,contractpath,datapath,graderpath,old/'computation_graph.py',new/'computation_graph.py',old/'cache_key_factors.json',new/'cache_key_factors.json',Path(__file__)]
 return {'closed_parent':receipt,'failure':load(root/'failure.json'),'responses':len(out),'functional_numeric_passed':sum(r['functional_numeric_passed'] for r in out),'token_exact_matches':sum(r['tokens_exact'] for r in out),'rows':out,'configuration_differences':configdiff,'native_policy':worker['policy'],'compiler_key_fields_different':differ,'original_graph':graph_ops(old/'computation_graph.py'),'observed_graph':graph_ops(new/'computation_graph.py'),'expected_later_artifacts_absent':absent,'observer_graph_is_same_compilation':False,'causal_attribution':'Instrumented graph and fresh compiler path differ from retained native compiled IR. Same compiler/config/env keys but different code_hash and mutable capture nodes establish altered IR, not the exact numerical root cause. No runtime logits or per-operation values were captured before failure.','scope':'Independent closed nine-response public numeric grading and token/compiler-source audit; no gate waiver, no full-corpus qualification, no MPK execution, no numerical/performance promotion.','promotion':False,'source_sha256':{str(p):sha(p) for p in paths}}
if __name__=='__main__':
 import argparse
 p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True);a=p.parse_args()
 if a.output.exists():raise ValueError('Preserve previous receipts')
 result=audit();a.output.write_text(json.dumps(result,indent=2)+'\n');print(json.dumps({k:result[k] for k in ('responses','functional_numeric_passed','token_exact_matches','configuration_differences','compiler_key_fields_different','expected_later_artifacts_absent','promotion')},indent=2))
