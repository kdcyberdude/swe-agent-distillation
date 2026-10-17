import argparse,hashlib,json,pathlib,sys
import torch
from safetensors import safe_open
root=pathlib.Path('/home/kd/Desktop/proj/gemma_swe');sys.path.insert(0,str(root/'benchmarks/training_perf'))
from inference_adk_qwen_native_snapshot import boundary_comparison
from inference_adk_qwen_native_snapshot_v2 import identify_api_row
from inference_adk_request_screen import matched
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest();load=lambda p:json.loads(p.read_text())


def audit(job,specpath):
 receipt=load(job/'receipt.json');assert receipt['exit_code']==0 and not receipt['timed_out'];spec=load(specpath)
 for name,digest in load(job/'job.json')['source_sha256'].items():assert sha(pathlib.Path(name))==digest,name
 old=load(root/'benchmarks/inference_records/performance/adk_inference_20m_20261016/preparation/qwen_native_head_checkpoint_audit_v1.json');assert old['passed']
 phases={};tensors={};summaries={};sources=[job/'receipt.json',specpath,job/'worker/comparison.json'];inputs={};replies={}
 for label in ('native_before','native_after'):
  run=pathlib.Path(load(job/'worker'/label/'campaign_location.json')['directory']);directory=run/'native_snapshot';summary=load(directory/'result.json')
  requests=[json.loads(line) for line in (directory/'requests.jsonl').read_text().splitlines()];responses=[json.loads(line) for line in (directory/'responses.jsonl').read_text().splitlines()]
  assert len(requests)==len(responses)==3 and [r['label'] for r in responses]==['warmup','unarmed','captured']
  assert requests[1]['payload']==requests[2]['payload'] and matched([responses[1]],[responses[2]]) and summary['passive_capture_output_screen_passed']
  assert summary['mtp']['positions']==list(range(4)) and summary['mtp']['spec_decode_num_draft_tokens']>0
  inputs[label]=requests[2]['payload'];replies[label]=responses[2]
  for name in ('before_warmup','after_warmup','after_probe'):
   path=directory/(name+'.metrics.json');values=load(path)['metrics'];assert any(k.startswith('vllm:num_preemptions_total{') for k in values)
   assert sum(v for k,v in values.items() if k.startswith('vllm:num_preemptions_total{'))==0;sources.append(path)
  rows=[load(p) for p in (directory/'workers').glob('gpu-*/report.json')];assert len(rows)==6
  actual={r['uuid']:r for r in rows};assert set(actual)=={u.removeprefix('GPU-') for u in spec['serving_gpu_uuids']}
  for rank,uuid in enumerate(spec['serving_gpu_uuids']):assert actual[uuid.removeprefix('GPU-')]['rank']==rank
  qualified=load(directory/'qualified_workers.json');output=[r for r in rows if r['heads']];assert len(output)==1 and output[0]['rank']==5
  worker=output[0];folder=directory/'workers'/('gpu-'+worker['uuid']);captures=[]
  for head in worker['heads']:
   path=folder/head['file'];values=torch.load(path,map_location='cpu',weights_only=True)
   for name in ('hidden','logits'):
    assert hashlib.sha256(values[name].contiguous().view(torch.uint8).numpy().tobytes()).hexdigest()==head[name+'_sha256']
   captures.append(values);sources.append(path)
  selected=identify_api_row(captures,responses[2]['reply']['choices'][0]);assert (selected['call'],selected['row'])==(summary['verified_API_head_identity']['call'],summary['verified_API_head_identity']['row'])
  head=qualified[worker['uuid']]['head'];assert selected['API_logprob_max_error']<=.0005 and head['API_response_id']==responses[2]['reply']['id']
  call,row=selected['call'],selected['row'];values={k:(v[row:row+1] if k!='columns' else v) for k,v in captures[call].items()}
  for name in ('hidden','logits'):
   assert hashlib.sha256(values[name].contiguous().view(torch.uint8).numpy().tobytes()).hexdigest()==head[name+'_sha256']
  assert worker['parameters']['target:language_model.lm_head.weight']['sha256']==old['whole_original_head_tensor_sha256']
  with safe_open(old['source'],framework='pt',device='cpu') as source:
   view=source.get_slice('lm_head.weight');weights=torch.cat([view[int(i):int(i)+1] for i in values['columns']])
  expected=values['hidden'].double()@weights.double().t();reference_error=(expected-values['reference']).abs().max().item();assert reference_error<1e-8
  delta=values['logits'][:,values['columns']].double()-expected;rel=(delta.norm()/expected.norm().clamp_min(1e-30)).item();rms=(delta.abs().max()/expected.square().mean().sqrt().clamp_min(1e-30)).item()
  assert torch.isfinite(values['logits']).all() and rel<=.01 and rms<=.1
  phases[label]=qualified;tensors[label]=values;summaries[label]=dict(passive_capture_output_screen_passed=True,verified_API_head_identity=selected,head_call_count=len(captures),
   all_head_call_shapes=[list(v['logits'].shape) for v in captures],actual_runner=worker['runner_class'],parameter_count=sum(len(r['parameters']) for r in rows),
   native_head_F64_relative_l2=rel,native_head_F64_max_error_over_reference_rms=rms,original_checkpoint_F64_max_abs_error=reference_error,raw_metrics_saved=True,mtp=summary['mtp'])
  sources += [directory/'requests.jsonl',directory/'responses.jsonl',directory/'result.json',directory/'qualified_workers.json',*list((directory/'workers').glob('gpu-*/report.json'))]
 assert inputs['native_before']==inputs['native_after']
 result=boundary_comparison(phases['native_before'],phases['native_after']);declared=load(job/'worker/comparison.json');assert all(declared[k]==v for k,v in result.items())
 differences={}
 for name in ('hidden','logits'):
  a,b=tensors['native_before'][name],tensors['native_after'][name];assert a.shape==b.shape;delta=a.double()-b.double()
  differences[name]=dict(elements=a.numel(),different=int((a!=b).sum()),relative_l2=(delta.norm()/a.double().norm().clamp_min(1e-30)).item(),max_abs=delta.abs().max().item())
 result.update(completed=True,activation_comparison_qualified=True,full_quality_qualified=False,phases=summaries,tensor_differences=differences,
  fresh_engine_API_first_token_frozen_match=matched([replies['native_before']],[replies['native_after']]),passive_capture_both_engines_passed=True,
  queue_wall_seconds=receipt['wall_seconds'],source_sha256={str(p):sha(p) for p in sources})
 return result


if __name__=='__main__':
 parser=argparse.ArgumentParser();parser.add_argument('job',type=pathlib.Path);parser.add_argument('spec',type=pathlib.Path);parser.add_argument('output',type=pathlib.Path);args=parser.parse_args()
 result=audit(args.job,args.spec);args.output.write_text(json.dumps(result,indent=2)+'\n');print(json.dumps({k:v for k,v in result.items() if k!='source_sha256'},indent=2))
