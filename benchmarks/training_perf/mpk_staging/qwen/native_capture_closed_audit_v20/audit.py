"""Independent closed-only native capture audit, stdlib only; no acting prompts."""
import argparse,hashlib,json,math,struct
from pathlib import Path
from torch_zip import read as read_tensors

def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def load(p):return json.loads(Path(p).read_text())
def need(value,message):
 if not value:raise ValueError(message)
def mtp_scrape(rows):
 names=('vllm:spec_decode_num_drafts','vllm:spec_decode_num_draft_tokens','vllm:spec_decode_num_accepted_tokens','vllm:spec_decode_num_accepted_tokens_per_pos');result={}
 for r in rows:
  if r['name'] not in names:continue
  labels=tuple(sorted(r.get('labels',{}).items()));key=(r['name'],labels)
  need(key not in result,'Duplicate native metric labels')
  values=r['values'] if r['name']==names[3] else [r['value']]
  need(len(values)==(4 if r['name']==names[3] else 1),'Missing four native MTP positions')
  need(all(not isinstance(v,bool) and math.isfinite(v) and v>=0 and float(v).is_integer() for v in values),'Invalid cumulative integer MTP value')
  result[key]=values
 return result

def mtp(before,after):
 a,b=mtp_scrape(before),mtp_scrape(after);need(set(a)<=set(b),'Native MTP counter disappeared')
 totals={}
 for (name,labels),values in b.items():
  previous=a.get((name,labels),[0]*len(values));need(all(v>=p for p,v in zip(previous,values)),'Native MTP counter reset')
  delta=[int(v-p) for p,v in zip(previous,values)]
  totals[name]=[x+y for x,y in zip(totals.get(name,[0]*len(delta)),delta)]
 names=('vllm:spec_decode_num_drafts','vllm:spec_decode_num_draft_tokens','vllm:spec_decode_num_accepted_tokens','vllm:spec_decode_num_accepted_tokens_per_pos')
 need(all(n in totals for n in names),'Missing actual MTP counters')
 drafts,tokens,accepted=[totals[n][0] for n in names[:3]];positions=totals[names[3]]
 need(0<drafts<=tokens<=4*drafts and 0<=accepted<=tokens and sum(positions)==accepted and positions[0]<=drafts and all(a>=b for a,b in zip(positions,positions[1:])),'Incoherent native four-position work')
 return {'draft_iterations':drafts,'draft_tokens':tokens,'accepted_tokens':accepted,'accepted_per_position':positions,'accepted_fraction':accepted/tokens}

def plan_check(plan,control=None):
 slots=plan['original_state_slots'];count=plan['native_accepted_count']
 need(plan['query_tokens']==5 and plan['last']-plan['first']==5 and type(count)is int and 1<=count<=5,'Not native postconv M5')
 need(len(slots)==5 and len(set(slots))==5 and all(type(s)is int and s>0 for s in slots),'Missing actual distinct S6 variant; duplicates require another compiled variant')
 need(plan['selected_unique_state_slots']==slots and plan['compact_slot_count']==6 and plan['reserved_null_slot']==0 and plan['compact_state_slots']==[1,2,3,4,5],'Native compact state mapping changed')
 need(plan['original_source_slot']==slots[count-1] and plan['compact_source_slot']==count,'Native accepted-state source changed')
 if control is not None:
  starts=control['query_start_loc'];request=plan['request'];native=control['state_indices'];accepted=control['num_accepted_tokens']
  need(len(starts)==control['num_spec_decodes']+1 and starts[0]==0 and starts[-1]<=control['num_actual_tokens'] and all(a<=b for a,b in zip(starts,starts[1:])),'Original native token metadata invalid')
  need(starts[request:request+2]==[plan['first'],plan['last']] and native[request]==slots and accepted[request]==count,'Selected capture not bound to actual native control')
 return True

def payload_report(path,expected):
 report=load(path);binary=Path(path).parent/report['file'];need(sha(binary)==report['file_sha256'],'Native serialized file bytes changed')
 tensors=read_tensors(binary);need(set(tensors)==set(expected),'Unexpected native snapshot tensor keys')
 for name,(shape,dtype) in expected.items():
  t=tensors[name];m=report['metadata'][name];stride=m.get('retained_stride',m.get('stride'))
  need(t['shape']==list(shape) and t['dtype']==dtype and m['shape']==t['shape'] and m['dtype']==t['dtype'] and stride==t['stride'],'Actual tensor shape/dtype/stride differs: '+name)
  need(hashlib.sha256(t['payload']).hexdigest()==report['tensor_sha256'][name],'Actual tensor payload SHA differs: '+name)
  if dtype in ('torch.float32','torch.float64','torch.float16'):
   fmt={'torch.float32':'f','torch.float64':'d','torch.float16':'e'}[dtype]
   need(all(math.isfinite(v[0]) for v in struct.iter_unpack('<'+fmt,t['payload'])),'Nonfinite native tensor: '+name)
  elif dtype=='torch.bfloat16':need(all(v[0]&0x7f80!=0x7f80 for v in struct.iter_unpack('<H',t['payload'])),'Nonfinite BF16 native tensor')
  elif dtype=='torch.float8_e4m3fn':need(all(v&0x7f!=0x7f for v in t['payload']),'Nonfinite original FP8 tensor')
 return report,tensors

def fp8_reference(payload,claimed):
 def e4m3(byte):
  sign=-1. if byte&128 else 1.;bits=byte&127;exponent=bits>>3;mantissa=bits&7
  return sign*((mantissa/8.)*2.**-6 if exponent==0 else (1.+mantissa/8.)*2.**(exponent-7))
 table=[e4m3(i) for i in range(256)]
 a=payload['a']['payload'];w=payload['weight']['payload'];scales=[v[0] for v in struct.iter_unpack('<f',payload['a_scale']['payload'])];ws=[v[0] for v in struct.iter_unpack('<f',payload['weight_scale']['payload'])]
 represented=[[table[a[row*17408+k]]*scales[row*136+k//128] for k in range(17408)] for row in range(5)]
 actual=[struct.unpack('<f',struct.pack('<I',v[0]<<16))[0] for v in struct.iter_unpack('<H',payload['native_output']['payload'])]
 reference=[0.]*320
 for column in range(64):
  weight=[table[w[column*17408+k]]*ws[k//128] for k in range(17408)]
  for row in range(5):reference[row*64+column]=math.fsum(x*y for x,y in zip(represented[row],weight))
 denom=math.sqrt(math.fsum(v*v for v in reference));rms=denom/math.sqrt(320);errors=[x-y for x,y in zip(actual,reference)]
 relative=math.sqrt(math.fsum(v*v for v in errors))/max(denom,1e-30);maximum=max(abs(v) for v in errors)/max(rms,1e-30)
 need(relative<=.01 and maximum<=.1,'Independent represented original FP8 FP64 gate failed')
 for key,value in [('relative_l2',relative),('max_error_over_reference_rms',maximum)]:need(abs(claimed[key]-value)<=1e-8*max(1.,abs(value)),'Claimed native FP64 metrics differ from represented operands')
 return {'relative_l2':relative,'max_error_over_reference_rms':maximum,'represented_reference':reference}

def audit(spec_path,spec_sha,receipt_path):
 receipt=load(receipt_path)
 need(receipt.get('finished_utc') and type(receipt.get('exit_code')) is int,'Parent not terminal; worker artifacts not read')
 need(receipt['exit_code']==0 and receipt.get('timed_out') is False,'Failed/timed-out parent; retain partial capture without promotion')
 need(sha(spec_path)==spec_sha,'Capture spec bytes changed');spec=load(spec_path)
 need(receipt['label']==spec['queue_label'],'Wrong capture parent')
 command=receipt.get('command',[])
 for flag,value in [('--spec',str(spec_path)),('--spec-sha256',spec_sha)]:need(command.count(flag)==1 and command[command.index(flag)+1]==value,'Parent command/spec differs')
 for path,digest in spec['source_sha256'].items():need(sha(path)==digest,'Capture source/input changed: '+path)
 root=Path(spec['run_root'])/'generation';need(not (root/'failure.json').exists(),'Partial native capture failed')
 completion=load(root/'completion.json');need(completion.get('completed') is True and completion.get('native_controls_exact') is True and completion.get('unarmed_armed_after_equal') is True and completion.get('candidate_operations_executed') is False and completion.get('qualified') is False,'Native-only closure flags differ')
 need(completion.get('raw_mtp_schema')=='native-mtp-snapshot/v1','Missing raw native before/after/four-position evidence; V14 cannot pass')
 data=load(spec['input_path']);references=load(spec['reference_path']);need(data['seeds']==[42,43] and data['chat_template_kwargs']=={'enable_thinking':True,'reasoning_effort':'xhigh','preserve_thinking':True},'Original reasoning/seeds changed')
 expected_config=dict(spec['original_engine_config']);expected_config['worker_cls']='worker.NativeMTPGDNObserver';need(data['config']==expected_config,'Original engine config changed')
 rows=[json.loads(line) for line in (root/'outputs.jsonl').read_text().splitlines()];need(len(rows)==36,'Require all36 actual native responses');seen={};work={}
 for row in rows:
  phase,seed,index=row['phase'],row['seed'],row['index'];key=(phase,seed,index);need(key not in seen and phase in ('unarmed','armed','after') and seed in (42,43),'Duplicate/invalid response identity')
  request=next((r for r in data['requests'][str(seed)] if r['index']==index),None);need(request is not None and row['dataset']==request['dataset']=='gsm8k','Wrong native public request')
  policy=dict(temperature=1.,top_p=.95,top_k=20,min_p=0.,presence_penalty=0.,repetition_penalty=1.,seed=seed,max_tokens=min(8192,32768-len(request['prompt_token_ids'])))
  need(request['sampling']==policy and 1<=len(row['token_ids'])<=policy['max_tokens'],'Native policy/caps changed')
  ref=references[str(seed)+':'+str(index)]
  need(row['token_ids']==ref['token_ids'] and row['text']==ref['raw_text'] and row['finish_reason']==ref['finish_reason'],'Native original trajectory differs')
  metrics=row['metrics'];need(metrics and not metrics['is_corrupted'] and metrics['num_preemptions']==0 and row['num_cached_tokens'] in (None,0),'Native work/cache/corruption differs')
  seen[key]=row
 for seed in (42,43):
  indices=[r['index'] for r in data['requests'][str(seed)]];need(indices==[11,43,75,107,139,171],'Original six requests changed')
  for index in indices:
   original=seen[('unarmed',seed,index)]
   for phase in ('armed','after'):
    row=seen[(phase,seed,index)];need(all(row[k]==original[k] for k in ('token_ids','text','finish_reason','stop_reason')),'Armed/after native output or natural stop differs')
  for phase in ('unarmed','armed','after'):
   claimed=completion['phases'][phase][str(seed)];need(claimed['raw_metrics_file']=='mtp_raw_'+phase+'_'+str(seed)+'.json','Raw MTP file is not actual expected phase/seed artifact');raw=load(root/claimed['raw_metrics_file'])
   need(raw['phase']==phase and raw['seed']==seed and raw['schema']=='native-mtp-snapshot/v1','Wrong raw phase/seed evidence')
   computed=mtp(raw['before'],raw['after']);need(computed==claimed['mtp'] and claimed['responses']==6,'Claimed native MTP work differs from raw counters');work[phase+':'+str(seed)]=computed
 identity=load(root/'native_identity.json');need(len(identity)==6 and [r['rank'] for r in identity]==list(range(6)) and [r['uuid'] for r in identity]==spec['serving_gpu_uuids'],'Native six-rank UUID identity differs')
 for row in identity:need(row['native_source_sha256']==spec['native_source_sha256'] and row['arch'] in (89,120) and row['hidden']==5120 and row['model_dtype']=='torch.bfloat16' and row['quantization']=='fp8' and row['ssm_dtype']=='float32' and row['kv_dtype']=='auto','Native precision/source identity differs')
 reports=load(root/'capture_reports.json');need(len(reports)==6,'Missing capture rank reports')
 need([r['uuid'] for r in reports]==spec['serving_gpu_uuids'] and all(r['native_source_sha256']==spec['native_source_sha256'] for r in reports),'Capture report rank/source identity differs')
 need(not reports[0]['gdn'].get('skipped') and not reports[0]['fp8'].get('skipped'),'Original layer0 capture must belong to PP rank0')
 gdns=[r['gdn'] for r in reports if not r['gdn'].get('skipped')];fp8s=[r['fp8'] for r in reports if not r['fp8'].get('skipped')];need(len(gdns)==len(fp8s)==1,'Missing/duplicate actual M5/S6 GDN or original FP8 capture')
 gpath=Path(gdns[0]['report']);need(gpath.resolve().is_relative_to((root/'snapshots').resolve()),'GDN capture escapes actual run');g=load(gpath);need('GPU-'+g['uuid'].removeprefix('GPU-')==spec['serving_gpu_uuids'][0],'GDN native UUID differs');plan_check(g['plan'],g['native_control_metadata'])
 need(g['native_operation_completed'] is True and g['validated_tensor_metadata'] is True and g['capture_seed'] in (42,43) and g['layer']=='language_model.model.layers.0.linear_attn' and g['gate_activation']=='silu' and g['scale']==128**-.5 and g['norm_eps']==1e-6,'Wrong native postconv completion/provenance')
 expected={'mixed_qkv':((5,10240),'torch.bfloat16'),'a':((5,48),'torch.bfloat16'),'b':((5,48),'torch.bfloat16'),'output_gate':((5,48,128),'torch.bfloat16'),'native_output':((5,48,128),'torch.bfloat16'),'A_log':((48,),'torch.float32'),'dt_bias':((48,),'torch.bfloat16'),'norm_weight':((128,),'torch.bfloat16'),'before_state':((5,48,128,128),'torch.float32'),'after_state':((5,48,128,128),'torch.float32')}
 g,tensors=payload_report(gpath,expected)
 need(set(g['original_strides'])=={'mixed_qkv','a','b','output_gate','state'} and all(all(type(x)is int and x>0 for x in stride) for stride in g['original_strides'].values()),'Missing original pre-clone native strides')
 fpath=Path(fp8s[0]['report']);need(fpath.resolve().is_relative_to((root/'snapshots').resolve()),'FP8 capture escapes actual run');f=load(fpath);need(f['uuid']==spec['serving_gpu_uuids'][0],'FP8 native UUID differs');plan_check(f['plan'])
 need(f['layer']=='language_model.model.layers.0.mlp.down_proj' and f['capture_seed'] in (42,43) and f['original_block_size']==[128,128] and f['native_full_shape']==[5,5120],'Wrong original FP8 projection provenance')
 f,fpayload=payload_report(fpath,{'a':((5,17408),'torch.float8_e4m3fn'),'a_scale':((5,136),'torch.float32'),'weight':((64,17408),'torch.float8_e4m3fn'),'weight_scale':((1,136),'torch.float32'),'native_output':((5,64),'torch.bfloat16')})
 for name in ('a_scale','weight_scale'):need(all(v[0]>0 for v in struct.iter_unpack('<f',fpayload[name]['payload'])),'Original FP8 scale nonpositive')
 independent=fp8_reference(fpayload,f['native_FP64'])
 saved_reference=read_tensors(fpath.parent/'native_FP64_reference.pt')['reference']
 need(saved_reference['shape']==[5,64] and saved_reference['dtype']=='torch.float64','Saved native FP64 reference layout differs')
 saved=[v[0] for v in struct.iter_unpack('<d',saved_reference['payload'])]
 need(all(abs(a-b)<=1e-8*max(1.,abs(a),abs(b)) for a,b in zip(saved,independent['represented_reference'])),'Saved FP64 reference differs from actual represented FP8 operands')
 need(f['native_FP64']['passed'] is True and f['native_FP64']['relative_l2']<=.01 and f['native_FP64']['max_error_over_reference_rms']<=.1,'Native FP8 frozen FP64 gate failed')
 return {'passed':True,'qualified':False,'candidate_operations_executed':False,'native_responses':36,'mtp_raw_recomputed':work,'capture_tensor_files_verified':2,'independent_native_FP64':{k:v for k,v in independent.items() if k!='represented_reference'},'evidence_sha256':{str(p):sha(p) for p in [spec_path,receipt_path,root/'completion.json',root/'outputs.jsonl',gpath,fpath]},'GDN_FP8_same_invocation_claimed':False,'current_verification_acceptance_or_conv_rollback_proven':False,'scope':'Independent native postconv/FP8 operation captures, potentially different request/step/seed; not Mirage operation/model/MTP/full-quality/performance delivery'}
if __name__=='__main__':
 parser=argparse.ArgumentParser();parser.add_argument('--spec',required=True);parser.add_argument('--spec-sha256',required=True);parser.add_argument('--receipt',required=True);parser.add_argument('--output',required=True);args=parser.parse_args()
 try:result=audit(args.spec,args.spec_sha256,args.receipt)
 except Exception as error:result={'passed':False,'qualified':False,'error_type':type(error).__name__,'error':str(error)}
 output=Path(args.output);need(not output.exists(),'Never overwrite closed audit');output.parent.mkdir(parents=True,exist_ok=True);output.write_text(json.dumps(result,indent=2)+'\n');raise SystemExit(0 if result['passed'] else 1)
