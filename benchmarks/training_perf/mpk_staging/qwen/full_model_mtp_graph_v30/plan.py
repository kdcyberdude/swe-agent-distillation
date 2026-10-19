"""Executable CPU header/semantic-IR planner. No model executor or device imports."""
import argparse,ast,hashlib,importlib.util,json,math,re,struct,sys
from collections import Counter
from pathlib import Path
ROOT=Path('/home/kd/Desktop/proj/gemma_swe');MODEL=Path('/alex/gemma_swe_artifacts/mirage_inference_20261015/models/Qwen3.8-27B-FP8')
BASE=ROOT/'benchmarks/training_perf/mpk_staging/qwen/model_graph_v9/graph.py'
BASE_SHA='9b8e2e7d6efaf45358bc0fedf932e9232bcdec49ce9e8103c1d9ad7c2c1c6783'
NATIVE=ROOT/'benchmarks/.venv/lib/python3.12/site-packages/vllm'
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def legacy():
 if sha(BASE)!=BASE_SHA:raise ValueError('Pinned original header/DAG audit changed')
 spec=importlib.util.spec_from_file_location('original_qwen_v9_semantics',BASE);module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module);return module

def mtp_graph_rows(base,c,h,rows):
 g=base.DAG(rows,h);e=g.op('mtp.embedding','original_BF16_lookup',['draft_input_ids','shared_or_original_main_embedding'])
 e=g.norm('mtp.embedding_norm',e,'mtp.pre_fc_norm_embedding.weight');hidden=g.norm('mtp.hidden_norm','original_target_or_previous_draft_hidden','mtp.pre_fc_norm_hidden.weight')
 x=g.op('mtp.concat','concat_embedding_THEN_hidden',[e,hidden],10240);x=g.projection('mtp.fc',x,['mtp.fc']);x,residual=g.layer('mtp.layers.0',x,None,'full_attention');x,_=g.norm('mtp.final_norm',x,'mtp.norm.weight',residual);g.projection('mtp.logits',x,['lm_head']);return g

def projection_gaps(nodes):
 rows=[]
 for node in nodes:
  if node['op'] not in ('original_FP8_projection','original_BF16_projection'):continue
  m,n=node['shapes'][0];k=node['attrs']['K'];fp8=node['op']=='original_FP8_projection';tile=fp8 and m==5 and k==17408 and n%64==0
  rows.append({'output':node['outputs'][0],'M':m,'N':n,'K':k,'weight_dtype':'original_E4M3' if fp8 else 'original_BF16','native_components':[(r['prefix'],r['weight']['shape'],r['weight']['dtype']) for r in node['attrs']['components']],'registered_Task128_whole_projection_supported':False,'Task128_partial_tiles_possible_after_quantizer_and_fullN_assembly':tile,'N64_tiles':math.ceil(n/64),'missing':(['original dynamic block128 quantizer','M1 specialization'] if fp8 and m==1 else ['original dynamic block128 quantizer'])+(['K'+str(k)+' implementation'] if fp8 and k not in (128,17408) else [])+(['fullN stride/offset output or exact scatter assembly'] if fp8 else ['original BF16 M'+str(m)+' N'+str(n)+' K'+str(k)+' projection; no FP8/dense substitute']), 'scale_contract':'checkpoint_BF16 -> exact native_FP32, no requantization' if fp8 else 'no quantization'})
 return rows

def memory(c,headers,entries):
 t=c['text_config'];language={k:v for k,v in entries.items() if k.startswith(('model.language_model.','mtp.','lm_head.'))}
 bytecount=lambda mapping:sum(v['data_offsets'][1]-v['data_offsets'][0] for v in mapping.values())
 promoted=sum(v['data_offsets'][1]-v['data_offsets'][0] for k,v in language.items() if k.endswith('weight_scale_inv'))
 alog_extra=sum((v['data_offsets'][1]-v['data_offsets'][0]) for k,v in language.items() if k.endswith('.A_log'))
 embedding=bytecount({k:v for k,v in language.items() if k=='model.language_model.embed_tokens.weight'});head=bytecount({k:v for k,v in language.items() if k=='lm_head.weight'})
 layers=[]
 for i,kind in enumerate(t['layer_types']):
  prefix=f'model.language_model.layers.{i}.';subset={k:v for k,v in language.items() if k.startswith(prefix)}
  extra=sum(v['data_offsets'][1]-v['data_offsets'][0] for k,v in subset.items() if k.endswith(('weight_scale_inv','.A_log')))
  layers.append({'index':i,'kind':kind,'original_bytes':bytecount(subset),'native_promoted_bytes_estimate':bytecount(subset)+extra})
 mtp={k:v for k,v in language.items() if k.startswith('mtp.')};mtp_bytes=bytecount(mtp)+sum(v['data_offsets'][1]-v['data_offsets'][0] for k,v in mtp.items() if k.endswith('weight_scale_inv'))
 full=16;gdn=48;slot=48*128*128*4;conv=10240*7*2;kv_layer=32768*4*256*2*2
 budget={}
 for requests in (1,6):
  pool_slots=requests*5+1
  budget[str(requests)]={'combined_context_ceiling':32768,'KV_main_16layers_BF16':requests*full*kv_layer,'KV_trained_MTP_1layer_BF16_conservative_full32K':requests*kv_layer,'FP32_recurrent_state_active5plus_shared_null_per_layer':pool_slots*gdn*slot,'BF16_conv_state_if_same_pool_slot_allocation':pool_slots*gdn*conv,'BF16_conv_min_live_oneblock_per_request':requests*gdn*conv,'state_pool_assumption':'5 temporal states per active request + shared reservednull; native pool/page allocator may reserve more; this is not measured allocation'}
 # Exact default native get_pp_indices for64/6: first/last10, middle11.
 partition=[10,11,11,11,11,10];physical=[2,3,4,0,1,5];start=0;ranks=[]
 for rank,count in enumerate(partition):
  selected=layers[start:start+count];original=sum(r['original_bytes'] for r in selected);native=sum(r['native_promoted_bytes_estimate'] for r in selected)
  ranks.append({'PP_rank':rank,'physical_GPU':physical[rank],'layers':[start,start+count],'full_layers':sum(r['kind']=='full_attention' for r in selected),'GDN_layers':sum(r['kind']=='linear_attention' for r in selected),'decoder_original_bytes':original,'source_visible_native_weight_bytes_estimate':native+embedding+(head+mtp_bytes+embedding if rank==5 else 0),'allocation_assumption':'Main embed_tokens unconditional native source eachPP rank; MTP embedding separately loaded PPworld>1; main/MTP LMhead shared onlast. Actual tensor storage alias/residency audit still required.'});start+=count
 for row in ranks:
  row['32K_B1_state_KV_estimate_bytes']=row['full_layers']*kv_layer+row['GDN_layers']*6*(slot+conv)+(kv_layer if row['PP_rank']==5 else 0)
  row['32K_B6_state_KV_estimate_bytes']=row['full_layers']*6*kv_layer+row['GDN_layers']*31*(slot+conv)+(6*kv_layer if row['PP_rank']==5 else 0)
  row['32K_B1_source_weight_plus_state_KV_bytes']=row['source_visible_native_weight_bytes_estimate']+row['32K_B1_state_KV_estimate_bytes']
  row['32K_B6_source_weight_plus_state_KV_bytes']=row['source_visible_native_weight_bytes_estimate']+row['32K_B6_state_KV_estimate_bytes']
 return {'checkpoint_all_tensor_payload_bytes':bytecount(entries),'language_MTP_unique_checkpoint_bytes':bytecount(language),'language_dtype_bytes':{dtype:bytecount({k:v for k,v in language.items() if v['dtype']==dtype}) for dtype in sorted({v['dtype'] for v in language.values()})},'native_scale_BF16_to_FP32_extra_bytes':promoted,'native_Alog_BF16_to_FP32_extra_bytes':alog_extra,'native_unique_language_weight_estimate_bytes':bytecount(language)+promoted+alog_extra,'embedding_each_bytes':embedding,'LMhead_bytes':head,'trained_MTP_checkpoint_plus_scale_bytes':mtp_bytes,'per_layer':layers,'32K_state_KV':budget,'scratch':{'max_M5_BF16_gate_up_activation':5*34816*2,'M5_BF16_logits':5*248320*2,'one_FP32_logits_or_probs':5*248320*4,'FP8_quantized_M5K17408':5*17408,'FP32_As_M5K17408':5*136*4,'registered129_shared_scratch':28736,'stage5_actual_old3operation_worker_total_shared_bytes_context_only':99520,'runtime_allocator_cuda_graphs_communication_workspace':'additional unmeasured; not included in lower bound'},'prior_native_TP1_PP6_layout':ranks,'PP_communication_lower_bound':{'per_boundary_BF16_hidden_plus_residual_bytes_per_token':20480,'five_boundaries_targetM5_bytes':512000,'five_boundaries_chunk2048_bytes':209715200,'scope':'Main decoder tensor payload only; excludes protocol, synchronization, transfers of metadata/logits and native topology effects; no measured bandwidth/time claim'},'prior_layout_reuse':'Reuse original PP6 order/weights/compiler caches and valid original controls; MPK singleGPU operation proofs do not implement PP transport. Heterogeneous weighted redistribution requires fresh measured compute/communication/quality and exact perGPU budgets.'}

def build():
 base=legacy();config=json.loads((MODEL/'config.json').read_text());h=base.Headers()
 graphs={'main_M1':base.main_graph(config,h,1),'target_verify_M5':base.main_graph(config,h,5),'trained_MTP_later_draft_M1':mtp_graph_rows(base,config,h,1),'trained_MTP_firstpass_catchup_M5':mtp_graph_rows(base,config,h,5),'trained_MTP_prefill_dynamic_M':mtp_graph_rows(base,config,h,'M')}
 for graph in graphs.values():
  for node in graph.nodes:
   if node['op']=='original_FP32_GDN_gated_RMS_SiLU':
    node['attrs'].update(native_BA_projection_order=['b','a'],Task129_ABgate_pack_order=['a','b','z'],state_axes=['slots','value_heads','value_dim','key_dim'],QK_normalization='native FP32 L2, no mean scaling; original epsilon/rounding',gate='original SiLU; RMS weight offset0; native BF16 core output before gated norm')
 # Every actual shard header is read, never any tensor payload.
 entries={key:h.get(key) for key in h.index}
 gaps={name:projection_gaps(g.nodes) for name,g in graphs.items()}
 return config,h,entries,graphs,gaps

def run(output):
 if output.exists():raise ValueError('Never replace planner evidence')
 config,h,entries,graphs,gaps=build();output.mkdir(parents=True,exist_ok=False)
 for name,g in graphs.items():(output/(name+'.json')).write_text(json.dumps({'schema':'qwen-original-semantic-IR/v30','rows':g.rows,'nodes':g.nodes,'model_executor_implemented':False,'GPU_execution':False},indent=2)+'\n')
 result={'CPU_only':True,'GPU_execution':False,'Torch_imported':'torch' in sys.modules,'Tensor_payload_bytes_read':0,'context':32768,'compaction':24576,'reasoning':'xhigh','trained_MTP_k':4,'config_sha256':sha(MODEL/'config.json'),'index_sha256':sha(MODEL/'model.safetensors.index.json'),'checkpoint_header_SHA':h.hashes,'layer_counts':dict(Counter(config['text_config']['layer_types'])),'projection_gaps':gaps,'memory':memory(config,h,entries),'scope':'Executable CPU semantic graph/header/state planner only; no model task lowering/generation/verified MTP runtime'}
 source_files=[NATIVE/p for p in ('model_executor/models/qwen3_5.py','model_executor/models/qwen3_5_mtp.py','model_executor/models/qwen3_next.py','model_executor/layers/mamba/gdn/qwen_gdn_linear_attn.py','model_executor/layers/mamba/mamba_utils.py','model_executor/layers/mamba/ops/causal_conv1d.py','model_executor/layers/quantization/utils/fp8_utils.py','v1/spec_decode/llm_base_proposer.py','v1/sample/rejection_sampler.py','v1/worker/gpu_model_runner.py','distributed/utils.py','config/speculative.py')]
 stage=Path('/alex/gemma_swe_artifacts/adk_inference_20m_20261016/mpk_staging_v5/source')
 source_files += [stage/p for p in ('python/mirage/mpk/persistent_kernel.py','src/kernel/task_register.cc','include/mirage/persistent_kernel/tasks/ampere/qwen_original_fp8.cuh','include/mirage/persistent_kernel/tasks/ampere/qwen_original_gdn.cuh')]
 result['native_and_MPK_source_sha256']={str(p):sha(p) for p in source_files};result['planner_source_sha256']={str(Path(__file__).resolve()):sha(__file__),str(BASE):BASE_SHA}
 result['useful_projection_matrix_FLOPs']={name:(sum(2*r['M']*r['N']*r['K'] for r in rows) if all(type(r['M'])is int for r in rows) else {'dynamic_rows':'M','coefficient_per_row':sum(2*r['N']*r['K'] for r in rows)}) for name,rows in gaps.items()}
 result['FLOP_scope']='Useful dense projection matrices only, original represented FP8/BF16 operands. Attention/GDN/state/quantizer/norm/sampling excluded; no MFU or hardware denominator claimed.'
 result['missing_operations']=[
 {'operation':'original_FP8_dynamic_quantizer','native_source':'fp8_utils.py native block128 activation quantizer path','gap':'Task128 consumes already quantized original E4M3+FP32scales; quantizer, original rounding/amax semantics missing'},
 {'operation':'general_FP8_projection','MPK_source':'persistent_kernel.py:qwen_original_fp8_n64_layer','gap':'M1 absent; K5120/K6144 absent; fullN stride/offset/scatter absent. ExistingM5N64K17408 is original down projection partial tile only'},
 {'operation':'original_BF16_exempt_projections','gap':'BF16 embedding/lm_head/mtp.fc and GDN in_proj_b/a must remain originalBF16; require native M1/M5 BF16 projection rounding/layout and N48/96tails, noFP8substitution'},
 {'operation':'GemmaRMS_weight_plus1/SiLUAndMul','gap':'Qwen norm offset1/head256/hidden5120 and originalSiLU fusion; E2B ordinaryRMS/GELU kernels cannot silently substitute'},
 {'operation':'Qwen_full_attention_RoPE_KV','gap':'GQA24:4/head256/scale1/16, partialRotary64 mRoPEsections11,11,10 interleaved, pagedBF16KV/main+trainedMTPcache; Gemma8:1/scale1 attention is not equivalent'},
 {'operation':'GDN_conv_and_single_decode','MPK_source':'persistent_kernel.py:qwen_original_gdn_mtp5_layer','gap':'Task129 source API allows postconvM5/H16/HV48 compact2..6 slots; retained exact CPU codegen/resource proof is S6 only, and input controls were independently prepared, not full native cache binding. Native conv4 with7history/SDorDS/incomingoffset, M1 recurrent decode and M2-M4 shortened verify are missing'},
 {'operation':'trained_MTP_runtime','native_source':'qwen3_5_mtp.py147-190; llm_base_proposer.py firstpass+three subsequent drafts','gap':'Original firstpass prompt/target-row catchup, embeddingTHENhidden BF16fc, one trained fullattention layer reused, original sampler/probabilities and KVposition reconciliation missing'},
 {'operation':'actual_verifier/state_acceptance/rollback','native_source':'gpu_model_runner.py1587; mamba_utils.py get_conv_copy_spec/get_temporal_copy_spec','gap':'Task129 incoming count belongs previous verification. Current original rejection output-valid count must drive nextquery source, FP32state/convhistory/fullKV/draftKV restoration. Genericlookahead is insufficient'},
 {'operation':'persistent_model_runtime_and_PP_transport','gap':'No wholeQwen MPK model decode executor, sampledRNG/stopping/cancellation, nativepagedKV/state adapter or heterogeneousPP persistent synchronization exists. Current Task128/129 controls are independent operations'}]
 result['MTP_execution_contract']={'configured_k':4,'trained_layer_indices':[0,0,0,0],'firstpass':'Original proposer set_inputs_first_pass shifts actual target tokens/hidden/positions and may catch up prompt or targetM5 rows; initial native MTPprefill may be retained as explicitly native stage','subsequent_drafts':'Three M1 forwards advance position via native metadata; one trained layer reused, not genericEAGLEcompatibility','draft_default_source':'speculative.py draft_sample_method=greedy/rejection_sample_method=standard; actual effective config and target RNG still required','verification':'Original64layer target evaluates anchor+up to4 proposed tokens; exactoriginal rejection sampler produces contiguous valid output tokens and correction/bonus','incoming_vs_current_acceptance':'Incoming GDN source is slots[previous_accepted_count-1]; current verifier count is computed only after actual sampling and controls NEXT iteration','near_32K':'If fullM5 plus unconsumed correction/bonus cannot fit, preserve original native shortened verification/EOS/caps; do not pad state/tokens or alter MTPk4 config','compaction24576':'New compacted token history requires fresh native prefill/epoch unless exact prefix/KV/SSM copy contract proven; do not relabel old recurrent state as truncated history'}
 (output/'plan.json').write_text(json.dumps(result,indent=2)+'\n');return result
if __name__=='__main__':
 parser=argparse.ArgumentParser();parser.add_argument('--output',type=Path,required=True);args=parser.parse_args();run(args.output)
