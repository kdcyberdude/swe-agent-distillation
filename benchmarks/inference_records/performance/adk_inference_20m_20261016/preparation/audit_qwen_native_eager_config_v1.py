import hashlib,json,pathlib,sys
sys.path.insert(0,'/tmp');from audit_qwen_native_boundary_v3 import audit
root=pathlib.Path('/home/kd/Desktop/proj/gemma_swe');d=root/'benchmarks/inference_records/performance/adk_inference_20m_20261016/preparation';job=root/'benchmarks/results/training_perf/gpu_queue/jobs/adk-qwen-32k-native-eager-config-20261016-v1';spec=root/'benchmarks/training_perf/research/inference_adk_qwen_native_eager_config_20261016_v1.json'
result=audit(job,spec);inventories={};sources={}
for phase in ('native_before','native_after'):
 run=pathlib.Path(json.loads((job/'worker'/phase/'campaign_location.json').read_text())['directory']);config=json.loads((run/'server_config.json').read_text());assert '--enforce-eager' in config['vllm_extra_args']
 states={}
 for path in (run/'native_snapshot/workers').glob('gpu-*/report.json'):
  worker=json.loads(path.read_text());modules=worker['native_GDN_autotuner_inventory'];assert len(modules)==5
  kernels={module['module']+':'+k['name']:k for module in modules for k in module['kernels']}
  h=[v for k,v in kernels.items() if k.endswith(':chunk_gated_delta_rule_fwd_kernel_h_blockdim64')];assert len(h)==1 and h[0]['selected']
  states[str(worker['rank'])]=dict(uuid=worker['uuid'],arch=worker['arch'],kernels=kernels)
  sources[str(path)]=hashlib.sha256(path.read_bytes()).hexdigest()
 inventories[phase]=states
differences=[]
for rank,a in inventories['native_before'].items():
 b=inventories['native_after'][rank];assert (a['uuid'],a['arch'])==(b['uuid'],b['arch'])
 for name,entry in a['kernels'].items():
  other=b['kernels'][name];assert entry['configs']==other['configs']
  if entry['selected']!=other['selected']:differences.append(dict(rank=int(rank),kernel=name,before=entry['selected'],after=other['selected']))
assert result['hidden_identical'] and result['logits_identical'] and result['fresh_engine_API_first_token_frozen_match']
result.update(eager_fresh_engine_first_token_passed=True,read_only_autotuner_inventory= inventories,selected_native_config_differences=differences,
 full_128token_history_quality_qualified=False,full_functional_quality_qualified=False,
 scope='Two fresh native API engines with explicit enforce-eager (disables compilation and CUDAgraphs), originalFP8/MTP4/xhigh/FP32SSM/BF16KV/APCon/32K/UUIDorder. Actual API-head input/logits bit-identical, passive gate/headFP64/originalcheckpoint/920parameters/zero-preemption/positiveMTP4 pass. This differs from prior compiled pairs, but does not yet separate compilation from graph capture or prove broader128-token/fullcorpus equivalence. Native autotuner configspaces/cache only read, not changed; no warpguard/Mirage/speed claim.',
 inventory_report_sha256=sources)
out=d/'qwen_native_eager_config_closed_audit_v1.json';out.write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(dict(eager_fresh_engine_first_token_passed=True,hidden_identical=result['hidden_identical'],logits_identical=result['logits_identical'],selected_native_config_differences=differences,tensor_differences=result['tensor_differences']),indent=2))
