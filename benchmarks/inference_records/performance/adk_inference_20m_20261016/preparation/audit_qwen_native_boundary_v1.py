import argparse,hashlib,json,pathlib,sys
import torch
root=pathlib.Path('/home/kd/Desktop/proj/gemma_swe');sys.path.insert(0,str(root/'benchmarks/training_perf'))
from inference_adk_qwen_native_snapshot import boundary_comparison
from inference_adk_request_screen import matched
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest();load=lambda p:json.loads(p.read_text())


def audit(job,specpath):
 receipt=load(job/'receipt.json');assert receipt['exit_code']==0 and not receipt['timed_out'];spec=load(specpath)
 for name,digest in load(job/'job.json')['source_sha256'].items():assert sha(pathlib.Path(name))==digest,name
 phases={};tensors={};summaries={};sources=[job/'receipt.json',specpath,job/'worker/comparison.json']
 for label in ('native_before','native_after'):
  run=pathlib.Path(load(job/'worker'/label/'campaign_location.json')['directory']);directory=run/'native_snapshot';summary=load(directory/'result.json')
  requests=[json.loads(line) for line in (directory/'requests.jsonl').read_text().splitlines()];responses=[json.loads(line) for line in (directory/'responses.jsonl').read_text().splitlines()]
  assert len(requests)==len(responses)==3 and [r['label'] for r in responses]==['warmup','unarmed','captured']
  assert requests[1]['payload']==requests[2]['payload'] and matched([responses[1]],[responses[2]])==summary['passive_capture_output_screen_passed']
  assert len(responses[0]['reply']['choices'][0]['token_ids'])==128 and summary['mtp']['positions']==list(range(4)) and summary['mtp']['spec_decode_num_draft_tokens']>0
  metrics={name:load(directory/(name+'.metrics.json'))['metrics'] for name in ('before_warmup','after_warmup','after_probe')}
  def preemptions(values):return sum(v for k,v in values.items() if k.startswith('vllm:num_preemptions_total{'))
  assert all(any(k.startswith('vllm:num_preemptions_total{') for k in m) and preemptions(m)==0 for m in metrics.values())
  rows=[load(p) for p in (directory/'workers').glob('gpu-*/report.json')];assert len(rows)==6
  actual={r['uuid']:r for r in rows};assert set(actual)=={u.removeprefix('GPU-') for u in spec['serving_gpu_uuids']}
  for rank,uuid in enumerate(spec['serving_gpu_uuids']):assert actual[uuid.removeprefix('GPU-')]['rank']==rank
  output=next(r for r in rows if r['head'] is not None);assert output['rank']==5 and output['head']['finite']
  path=directory/'workers'/('gpu-'+output['uuid'])/'head.pt';values=torch.load(path,map_location='cpu',weights_only=True)
  for name in ('hidden','logits'):
   digest=hashlib.sha256(values[name].contiguous().view(torch.uint8).numpy().tobytes()).hexdigest();assert digest==output['head'][name+'_sha256']
  delta=values['logits'][:,values['columns']].double()-values['reference'];expected=values['reference'];rel=(delta.norm()/expected.norm().clamp_min(1e-30)).item();rms=(delta.abs().max()/expected.square().mean().sqrt().clamp_min(1e-30)).item()
  assert abs(rel-output['head']['reference_relative_l2'])<1e-10 and abs(rms-output['head']['reference_max_error_over_rms'])<1e-10
  choice=responses[2]['reply']['choices'][0];logs=choice['logprobs']['top_logprobs'][0];cpu_logprobs=torch.log_softmax(values['logits'].float(),dim=-1)
  logprob_error=max(abs(cpu_logprobs[0,int(key.removeprefix('token_id:'))].item()-value) for key,value in logs.items())
  phases[label]=actual;tensors[label]=values;summaries[label]=dict(passive_capture_output_screen_passed=summary['passive_capture_output_screen_passed'],mtp=summary['mtp'],
   parameter_count=sum(len(r['parameters']) for r in rows),parameter_bytes=sum(p['bytes'] for r in rows for p in r['parameters'].values()),native_head_F64_relative_l2=rel,native_head_F64_max_error_over_reference_rms=rms,
   API_top5_vs_CPU_logsoftmax_max_error=logprob_error,greedy_matches_raw_argmax=choice['token_ids']==[int(values['logits'].argmax())],raw_metrics_saved=True)
  sources += [directory/'requests.jsonl',directory/'responses.jsonl',directory/'result.json',path,*list((directory/'workers').glob('gpu-*/report.json'))]
 result=boundary_comparison(phases['native_before'],phases['native_after']);declared=load(job/'worker/comparison.json')
 assert all(declared[k]==v for k,v in result.items())
 differences={}
 for name in ('hidden','logits'):
  a,b=tensors['native_before'][name],tensors['native_after'][name];assert a.shape==b.shape;delta=a.double()-b.double()
  differences[name]=dict(elements=a.numel(),different=int((a!=b).sum()),relative_l2=(delta.norm()/a.double().norm().clamp_min(1e-30)).item(),max_abs=delta.abs().max().item())
 result.update(completed=True,phases=summaries,tensor_differences=differences,passive_capture_both_engines_passed=all(s['passive_capture_output_screen_passed'] for s in summaries.values()),
  queue_wall_seconds=receipt['wall_seconds'],source_sha256={str(p):sha(p) for p in sources})
 return result


if __name__=='__main__':
 parser=argparse.ArgumentParser();parser.add_argument('job',type=pathlib.Path);parser.add_argument('spec',type=pathlib.Path);parser.add_argument('output',type=pathlib.Path);args=parser.parse_args()
 result=audit(args.job,args.spec);args.output.write_text(json.dumps(result,indent=2)+'\n');print(json.dumps({k:v for k,v in result.items() if k!='source_sha256'},indent=2))
