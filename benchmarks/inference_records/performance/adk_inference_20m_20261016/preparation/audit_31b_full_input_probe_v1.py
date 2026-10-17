"""CPU-only independent original-int4 audit of the bounded native partition probe."""
import hashlib,json,math,pathlib,statistics,sys
import torch
from safetensors import safe_open
root=pathlib.Path('/home/kd/Desktop/proj/gemma_swe');d=root/'benchmarks/inference_records/performance/adk_inference_20m_20261016/preparation';perf=root/'benchmarks/training_perf';load=lambda p:json.loads(p.read_text());sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()

def represented_reference(x,packed,scales):
 outputs=[]
 for begin in range(0,packed.shape[0],257):
  words=packed[begin:begin+257].to(torch.int64)
  values=torch.stack([((words>>(4*i))&15)-8 for i in range(8)],dim=-1).reshape(words.shape[0],-1)
  assert values.shape[1]==x.shape[1] and scales.shape[1]*32==x.shape[1]
  w=values.double()*scales[begin:begin+257].double().repeat_interleave(32,dim=1)
  outputs.append(x.double()@w.T)
 return torch.cat(outputs,dim=-1)

def error(y,ref):
 delta=y.double()-ref;rms=ref.square().mean().sqrt();assert rms>0
 return dict(relative_l2=float(delta.norm()/ref.norm()),max_error_over_reference_rms=float(delta.abs().max()/rms))

def audit():
 sys.path.insert(0,str(perf));from gpu_queue import UUIDS
 job=root/'benchmarks/results/training_perf/gpu_queue/jobs/adk-31b-32k-full-input-projection-probe-20261016-v1';specpath=perf/'research/inference_qat_full_input_probe_20261016_v1.json';spec=load(specpath);receipt=load(job/'receipt.json');assert receipt['exit_code']==0 and not receipt['timed_out'];worker=job/'worker';completion=load(worker/'completion.json');assert completion['completed'] and not completion['promoted'] and not completion['full_quality_qualified']
 for path,digest in load(job/'job.json')['source_sha256'].items():assert sha(pathlib.Path(path))==digest
 configpath=root/'models/gemma-4-31b-it-qat-w4a16-ct/config.json';assert sha(configpath)==spec['model_config_sha256'];model=configpath.parent;assert [dict(name=p.name,bytes=p.stat().st_size,mtime_ns=p.stat().st_mtime_ns) for p in sorted(model.glob('*.safetensors'))]==spec['weights']
 cpuprojection={r['projection']:r for r in load(d/'31b_full_input_probe_CPU_v1.json')['actual_original_checkpoint_projections']};matrices=[];sources=[specpath,job/'receipt.json',worker/'completion.json',d/'31b_full_input_probe_CPU_v1.json',pathlib.Path(__file__)];tensor_files=[]
 with safe_open(model/'model.safetensors',framework='pt',device='cpu') as file:
  for index in (15,35,55):
   for kind in ('mlp.down_proj','self_attn.o_proj'):
    key=str(index)+('-o' if kind.startswith('self_attn') else '');prefix=f'model.language_model.layers.{index}.{kind}';packed=file.get_tensor(prefix+'.weight_packed');scales=file.get_tensor(prefix+'.weight_scale');shape=tuple(map(int,file.get_tensor(prefix+'.weight_shape').tolist()));assert shape==(5376,packed.shape[1]*8)
    cpuref=cpuprojection[prefix];assert hashlib.sha256(packed.numpy().tobytes()).hexdigest()==cpuref['full_packed_sha256'] and hashlib.sha256(scales.view(torch.uint8).numpy().tobytes()).hexdigest()==cpuref['full_scale_sha256']
    path=worker/'capture/common'/f'layer{key}.pt';common=torch.load(path,weights_only=True);x,y=common['x'],common['native'];assert x.shape==(1,shape[1]) and y.shape==(1,5376) and x.dtype==y.dtype==torch.bfloat16 and torch.isfinite(x).all() and torch.isfinite(y).all();ref=represented_reference(x,packed,scales);native_error=error(y,ref);assert native_error['relative_l2']<=.01 and native_error['max_error_over_reference_rms']<=.1;tensor_files.append(path);modes={}
    for mode in ('native_tp2','full_input'):
     folder=worker/mode;peers=sorted(folder.glob(f'layer{key}-rank*.pt'));assert len(peers)==2;out=[torch.load(p,weights_only=True)['output'] for p in peers];assert all(v.shape==y.shape and v.dtype==torch.bfloat16 and torch.isfinite(v).all() for v in out) and torch.equal(out[0].view(torch.int16),out[1].view(torch.int16))
     result=error(out[0],ref);assert result['relative_l2']<=.01 and result['max_error_over_reference_rms']<=.1;saved_path=folder/f'layer{key}-reference.pt';saved=torch.load(saved_path,weights_only=True);assert torch.equal(saved['x'],x) and torch.equal(saved['native'].view(torch.int16),y.view(torch.int16)) and torch.equal(saved['candidate'].view(torch.int16),out[0].view(torch.int16));delta=(saved['reference']-ref).abs();assert delta.max()<=1e-11*max(1.,float(ref.abs().max()))
     declared_path=folder/('attention_results.json' if key.endswith('-o') else 'results.json');declared=next(r for r in load(declared_path) if r['layer']==index);assert declared['packed_weight_sha256']==cpuref['full_packed_sha256'] and declared['weight_scale_sha256']==cpuref['full_scale_sha256']
     for name,expected in [('native_error',native_error),('candidate_error',result)]:
      for field,value in expected.items():assert math.isclose(value,declared[name][field],rel_tol=1e-9,abs_tol=1e-12)
     modes[mode]=dict(**result,BF16_bit_mismatches_to_native_TP1=int((out[0].view(torch.int16)!=y.view(torch.int16)).sum()),maximum_absolute_reference_disagreement=float(delta.max()))
     tensor_files += peers+[saved_path];sources.append(declared_path)
    matrices.append(dict(key=key,projection=prefix,input_shape=list(x.shape),native_TP1_error=native_error,modes=modes))
 timings={};phase_configs={}
 for phase in ('capture','native_tp2','full_input'):
  folder=worker/phase;cfg=load(folder/'configuration.json');c=cfg['config'];assert c['dtype']=='bfloat16' and c['kv_cache_dtype']=='auto' and c['seed']==42 and c['gpu_memory_utilization']==.8 and c['max_model_len']==32768 and c['enforce_eager'] and c['compilation_config']=={'mode':0} and not c['enable_prefix_caching'];assert (c['tensor_parallel_size'],c['pipeline_parallel_size'])==((1,6) if phase=='capture' else (2,3));assert cfg['CUDA_VISIBLE_DEVICES'].split(',')==UUIDS
  phase_configs[phase]=c;files=sorted(folder.glob('operation-timings-rank*.json'));assert len(files)==6;reports=[load(p) for p in files];assert {r['rank'] for r in reports}==set(range(6)) and {r['uuid'].removeprefix('GPU-') for r in reports}=={u.removeprefix('GPU-') for u in UUIDS}
  grouped={}
  for row in reports:
   rank=row['rank'];assert row['uuid'].removeprefix('GPU-')==UUIDS[rank].removeprefix('GPU-') and row['cache_flush_bytes']==256*1024*1024 and row['TP_rank']==(0 if phase=='capture' else rank%2)
   layer=(15 if rank in (0,1) else 35 if rank in (2,3) else 55);expected={str(layer),f'{layer}-o'} if phase!='capture' or rank%2 else set();assert {r['key'] for r in row['operations']}==expected
   for operation in row['operations']:
    assert operation['layer_class']==('FullInputParallelLinear' if phase=='full_input' else 'RowParallelLinear');assert operation['input_shape']==[1,operation['full_input_size']//(1 if phase=='capture' else 2)]
    for mode in ('warm','cold'):
     samples=operation['samples'][mode];assert len(samples)==10 and all(all(math.isfinite(v) and v>0 for v in sample.values()) and set(sample)=={'GPU_ms','wall_ms'} for sample in samples)
    grouped.setdefault(operation['key'],[]).append(operation)
  assert len(grouped)==6 and all(len(v)==(1 if phase=='capture' else 2) for v in grouped.values());timings[phase]=grouped;sources += files+[folder/'configuration.json',folder/'full_input_probe.json']
 ratios={}
 for key in timings['capture']:
  result={}
  for mode in ('warm','cold'):
   summary={}
   for phase in timings:
    # Peer iteration numbers correspond to the same collective call; include
    # the slower peer rather than adding overlapping GPU intervals.
    peers=timings[phase][key];summary[phase]={metric:statistics.median(max(peer['samples'][mode][i][metric] for peer in peers) for i in range(10)) for metric in ('GPU_ms','wall_ms')}
   result[mode]=dict(median_peer_max_ms=summary,full_input_speedup_vs_TP1={m:summary['capture'][m]/summary['full_input'][m] for m in ('GPU_ms','wall_ms')},full_input_speedup_vs_native_TP2={m:summary['native_tp2'][m]/summary['full_input'][m] for m in ('GPU_ms','wall_ms')})
  ratios[key]=result
 output=dict(completed=True,operation_numerical_gate_passed=True,promoted=False,full_quality_qualified=False,model_speed_qualified=False,Mirage_kernel_introduced=False,actual_common_matrices=matrices,operation_timings=ratios,actual_six_UUID_order_verified=True,queue_wall_seconds=receipt['wall_seconds'],source_sha256={str(p):sha(p) for p in set(sources)},tensor_files=[dict(path=str(p),bytes=p.stat().st_size,sha256=sha(p)) for p in set(tensor_files)],scope='M1 actual represented-input operation evidence only. Independent nibble extraction/offset/group32 reconstruction and odd-row CPU FP64 reference; every whole output checked and all peer/timing/config/UUID records bound. Native TP2 and experimental full-input partition remain separate from native TP1. Timings include native collectives and host wall; no whole-model/transport-only/MFU/600s gain. Prefill/batch arithmetic, original known failures, full1501functional and final600s matched comparisons remain required. Actual loaded Marlin-repacked tensors were not independently inverted; original checkpoint full matrix hashes and CPU nativeColumn loader proof bind references, not a claim of bitwise runtime repack identity.')
 (d/'31b_full_input_projection_closed_audit_v1.json').write_text(json.dumps(output,indent=2)+'\n');print(json.dumps(dict(completed=True,matrices=6,numerical_gate=True,full_quality_qualified=False,queue_wall_seconds=receipt['wall_seconds'],cold_wall_ratios_vs_TP1={k:v['cold']['full_input_speedup_vs_TP1']['wall_ms'] for k,v in ratios.items()})))
if __name__=='__main__':audit()
