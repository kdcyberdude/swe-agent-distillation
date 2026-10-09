"""Default-off CPU fit readout; bounded JSON/headers and5280B Adam-step scalars only."""
import argparse, ast, datetime, hashlib, json, math, os
from pathlib import Path
import resource, signal, struct, sys, time

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
PREFIX = "sft31-current-raw-resident-GPU-activation-fit-resume-20261009-"
PREP, AP, RESULT = (HERE / (PREFIX + name) for name in ("readout-preparation-v1.json", "readout-admitted-plan-v1.json", "readout-result-v1.json"))
GPU_AP, GPU_MF = (HERE / (PREFIX + name) for name in ("admitted-plan-v1.json", "manifest-admitted-v1.json"))
JOB = ROOT / "benchmarks/results/training_perf/gpu_queue/jobs/sft31_current_raw_resident_GPU_activation_fit_resume_20261009_v1"
HEADER_BYTES = STEP_BYTES = 0
HEADERS = {}

def require(value, reason):
    if not value: raise ValueError(reason)

def read(path):
    path = Path(path); require(path.stat().st_size <= 4 * 2**20, "Small JSON cap: " + str(path))
    return json.loads(path.read_text())

def sha(path):
    path = Path(path); require(path.stat().st_size <= 4 * 2**20, "No payload hashing: " + str(path))
    return hashlib.sha256(path.read_bytes()).hexdigest()

def safetensors_header(path):
    global HEADER_BYTES
    path = Path(path)
    if path in HEADERS: return HEADERS[path]
    with path.open("rb") as stream:
        prefix = stream.read(8); require(len(prefix) == 8, "Complete safetensors prefix")
        size = int.from_bytes(prefix, "little"); require(0 < size <= 4 * 2**20, "Bounded header")
        raw = stream.read(size); require(len(raw) == size, "Complete safetensors header")
    HEADER_BYTES += 8 + size; require(HEADER_BYTES <= 16 * 2**20, "Total header16MiB cap")
    doc = json.loads(raw); header = {k:v for k,v in doc.items() if k != "__metadata__"}
    extents = []
    for value in header.values():
        require(value['dtype'] in ('BF16','F32') and all(type(n) is int and n >= 0 for n in value['shape']), "Original BF16/F32 shape/dtype")
        start,end = value['data_offsets']; require(type(start) is type(end) is int and 0 <= start <= end, "Header offsets")
        require(end-start == math.prod(value['shape']) * {'BF16':2,'F32':4}[value['dtype']], "Exact tensor extent")
        extents.append((start,end))
    cursor = 0
    for start,end in sorted(extents): require(start == cursor, "Contiguous nonoverlapping complete header extents"); cursor = end
    require(8+size+cursor == path.stat().st_size, "Header complete file extent")
    HEADERS[path] = (header,8+size)
    return HEADERS[path]

def read_step(stream, position):
    global STEP_BYTES
    require(STEP_BYTES + 4 <= 5280, "Only220x6 F32 Adam-step bytes")
    stream.seek(position); raw = stream.read(4); require(len(raw) == 4, "Complete Adam-step scalar")
    STEP_BYTES += 4
    return struct.unpack('<f',raw)[0]

def adapt(source, seams, bindings):
    changed = source
    for before,after in seams:
        require(changed.count(before) == 1 and after not in changed, "Exact inherited contract seam")
        changed = changed.replace(before,after,1)
    inverse = changed
    for before,after in reversed(seams): inverse = inverse.replace(after,before,1)
    require(inverse == source, "Entire inherited contract source inverse")
    scope = dict(bindings); exec(compile(changed, __file__ + ':private_contract', 'exec'),scope)
    return scope[ast.parse(changed).body[0].name]

def contracts(prep):
    provider = HERE / 'analyze_sft_quality_pair_v2.py'
    source = provider.read_text(); function = next(ast.get_source_segment(source,n) for n in ast.parse(source).body if isinstance(n,ast.FunctionDef) and n.name=='verify_export')
    export = adapt(function, prep['export_seams'], {'safetensors_header':safetensors_header,'read':read,'sha':sha,'struct':struct,'read_step':read_step})
    provider = HERE / 'sft31-current-grouped-training-binding-resume-20261009-readout-reader-v2.py'
    source = provider.read_text(); function = next(ast.get_source_segment(source,n) for n in ast.parse(source).body if isinstance(n,ast.FunctionDef) and n.name=='validate_grouped')
    grouped = adapt(function, prep['grouped_seams'], {'require':require,'NATIVE_SHA':prep['native_SHA256']})
    provider = HERE / 'sft31-current-raw-resident-original6-training-readout-resume-20261009-reader-v1.py'
    source = provider.read_text(); function = next(ast.get_source_segment(source,n) for n in ast.parse(source).body if isinstance(n,ast.FunctionDef) and n.name=='validate_witness')
    witness = adapt(function, [], {'require':require,'ROOT':ROOT,'JOB':JOB,'MF_SHA':prep['GPU_MF_SHA256'],'pathlib':__import__('pathlib')})
    return export,grouped,witness

def analyze(root, prep, meta):
    pins = root['actual_metadata']; get = lambda path: meta[str(path)]
    closed = get(JOB/'receipt.json')
    available = {str(rank):meta.get(str(JOB/'worker/candidate'/f'packed-retention-rank{rank}.json')) for rank in range(6)}
    if closed.get('exit_code') != 0 or closed.get('reason') != 'completed' or closed.get('timed_out') or closed.get('resource_violation'):
        failures = {path:value for path,value in meta.items() if path.startswith(str(JOB)) and 'failure' in path}
        return {'status':'FIRSTUPDATEFIT_FAILED_OR_INCOMPLETE_NO_RETRY','first_update_fit_passed':False,'outer_receipt':closed,'available_failure_receipts':failures,
            'available_rank_peaks':{rank:None if value is None else {k:value.get(k) for k in ('completed','peak_allocated_bytes','peak_reserved_bytes','allocator_cap_bytes')} for rank,value in available.items()},
            'missing_exports_step_values_cleanup_and_first_causal_rank':'unknown','failure_scope':'Actual runtime/resource/guard failure; no numerical cause or current GPU availability inferred','header_bytes_read':0,'Adam_step_scalar_bytes_read':0}
    plan,mf,job,outer = (get(p) for p in (GPU_AP,GPU_MF,JOB/'job.json',JOB/'launch.json'))
    require(pins[str(GPU_AP)] == prep['GPU_AP_SHA256'] and pins[str(GPU_MF)] == pins[str(JOB/'job.json')] == prep['GPU_MF_SHA256'] and job == mf and outer['job_sha256'] == prep['GPU_MF_SHA256'], 'Actual GPU AP/MF/job closure')
    require(plan['job_label'] == job['label'] == closed['label'] == JOB.name and job['gpus'] == closed['gpus'] == outer['gpus'] == list(range(6)) and outer['uuids'] == plan['GPU_UUIDs'], 'Actual exclusive physical allocation')
    require(job['source_sha256'] == outer['source_sha256'] == {**plan['source_sha256'],str(GPU_AP):prep['GPU_AP_SHA256']} and job['diagnostic_timing'] is True and job['timeout_seconds'] == 210, 'Actual pinned diagnostic fit source/limits')
    expected = [str(ROOT/'benchmarks/.venv/bin/python'),str(HERE/(PREFIX+'controller-v1.py')),'--run','--plan',str(GPU_AP),'--output',str(JOB/'worker')]
    require(outer['command'] == closed['command'] == expected and job['command'] == expected[:-1]+['{output}'] and 0 < closed['wall_seconds'] <= 210, 'Actual bounded controller command')
    path = JOB/'worker/candidate'; inner,receipt,result,config,summary = (get(p) for p in (path/'launch.json',path/'receipt.json',path/'result.json',path/'config.json',JOB/'worker/result.json'))
    command = [str(ROOT/'benchmarks/.venv/bin/torchrun'),'--standalone','--nproc-per-node=6','--',str(HERE/(PREFIX+'entry-v1.py')),'--run','--plan',str(GPU_AP),'--mode','candidate','--output',str(path)]
    require(inner['command'] == receipt['command'] == command and receipt['exit_code'] == 0 and inner['controller_pid'] == outer['pid'] and inner['uuids'] == result['uuids'] == plan['GPU_UUIDs'], 'Actual successful child owner/command')
    require(inner['outer_plan_sha256'] == receipt['plan_SHA256'] == config['outer_plan_sha256'] == prep['GPU_AP_SHA256'] and receipt['mode'] == config['mode'] == 'candidate' and config['outer_job'] == str(JOB) and inner['started_utc'] == receipt['started_utc'] and 0 < receipt['whole_child_wall_seconds'] <= 150, 'Actual child source/clock/deadline')
    require(datetime.datetime.fromisoformat(receipt['started_utc']) <= datetime.datetime.fromisoformat(receipt['finished_utc']) <= datetime.datetime.fromisoformat(closed['finished_utc']), 'Actual closed interval')
    conditioning = get(path/'checkpoint-conditioning.json'); require(receipt['checkpoint_conditioning'] == conditioning and conditioning['after']['all_pages_resident'], 'Original immutable warm checkpoint')
    baseline = get(Path(prep['baseline_result']['path'])); original = get(Path(prep['baseline_readout']['path'])); anchor = get(Path(plan['current_qualified_control']['path']))
    for evidence in (prep['baseline_result'],prep['baseline_readout'],*prep['baseline_state_metadata'],plan['current_qualified_control'],plan['original6_AP']): require(pins[evidence['path']]==evidence['sha256'], 'Exact inherited closed metadata reference pin')
    original_plan = get(Path(plan['original6_AP']['path'])); args = list(original_plan['worker_arguments_by_arm']['candidate'])
    args[args.index('--activation-storage')+1]='gpu'; args[args.index('--repeats')+1]='1'
    require(plan['worker_arguments_by_arm'] == {'candidate':args} and plan['endpoint_updates'] == {'candidate':1} and plan['fit_only'] is True, 'Exact original objective and one storage delta')
    scope = dict(original['original_protocol']['scope'],measured_batch_indices=[0])
    input_path = args[args.index('--inputs')+1]
    require(result['inputs_sha256'] == plan['source_sha256'][input_path] == original['original_protocol']['training_inputs_sha256'] and result['measurement_scope'] == scope and result['input_helper_sha256'] == prep['schedule_SHA256'], 'Reused exact archived original mask/batch derivation; first batch only')
    require(result['model']=='31b' and result['world_size']==6 and result['activation_storage']=='gpu' and result['trajectory'] and result['full_adapter_export'] and result['profiled_repetition'] is None and result['diagnostic_timing'] is False and 'heldout_quality' not in result and not (path/'quality.json').exists(), 'Real unprofiled first update and no quality forwards')
    require(len(result['per_rank']) == 6 and len(result['aggregate']) == 1 and result['measured_loop']['updates'] == 1, 'Exact warmup/update1 scope')
    export,grouped,witness = contracts(prep); peaks=[]
    geometry_keys = ('parameter_name','local_shape','global_shape','dtype','distributed','mesh_ranks','mesh_coordinate','placements')
    for rank in range(6):
        observed=result['per_rank'][rank]; previous=baseline['per_rank'][rank]
        runtime,startup,boot,ready,group,route,state = (get(path/f'{stem}{rank}{suffix}') for stem,suffix in (('packed-retention-rank','.json'),('lease-startup-rank','.json'),('rank','.boot.json'),('raw-original6-ready-rank','.json'),('raw-original6-grouped-binding-rank','.json'),('raw-resident-route-rank','.json'),('rank','.training-state.json')))
        require(observed['rank']==rank and len(observed['parameter_names'])==220 and observed['parameter_names']==previous['parameter_names']==state['parameter_names'] and observed['initial_adapter_sha256']==previous['initial_adapter_sha256'], 'Same actual initial220 local adapter digest/name order')
        require(len(observed['rows'])==2 and get(path/f'rank{rank}.json')['rows']==observed['rows'], 'Actual warmup plus first row')
        for repetition,row in enumerate(observed['rows']):
            old=previous['rows'][repetition]
            fields=('repetition','warmup','batch_index','batch_sha256','global_input_tokens','global_target_tokens','input_tokens','target_tokens','optimizer_step')
            require(all(row[k]==old[k] for k in fields) and row['optimizer_step']==1 and not row['profiled'] and row['nonzero_lora_a_gradient_count']==0 and math.isfinite(row['global_loss_contribution']) and 0<row['adapter_grad_norm']<float('inf'), 'Original masks/first Adam/finite runtime checks')
        require(runtime['rank']==startup['rank']==boot['rank']==ready['rank']==group['rank']==route['rank']==rank and runtime['mode']==startup['mode']==ready['mode']==group['mode']==route['mode']=='candidate' and runtime['completed'] is True and runtime['endpoint_updates']==startup['endpoint_updates']==1, 'All six actual complete rank identities')
        require(runtime['plan_sha256']==startup['plan_sha256']==prep['GPU_AP_SHA256'] and runtime['entry_sha256']==startup['entry_sha256']==prep['entry_SHA256'] and runtime['executed_SFT_source_sha256']==prep['executed_SFT_source_SHA256'] and runtime['source_sha256']==plan['source_sha256'], 'Actual runtime source and endpoint pins')
        require(runtime['original_native_methods_restored'] and runtime['final_flags']==[False]*5 and not runtime['fresh_initial_and_final_NLL'] and runtime['Torch_threads']==4 and runtime['actual_UUID'].removeprefix('GPU-')==plan['GPU_UUIDs'][rank].removeprefix('GPU-'), 'Original precision/native methods/source cleanup')
        cap=(plan['budget']['GPU_memory_MiB'][str(rank)]-1024)*2**20
        require(runtime['allocator_cap_bytes']==cap and 0<runtime['peak_allocated_bytes']<=runtime['peak_reserved_bytes']<=cap and runtime['peak_RSS_bytes']<=208*2**30, 'Actual rank allocator/RAM caps')
        require(runtime['queue_ancestor_lease_witness']==startup['queue_ancestor_lease_witness'] and boot['token']==config['token'], 'Actual boot/ancestor lease')
        witness(runtime['queue_ancestor_lease_witness'],boot,inner,outer,plan,pins)
        s=route['stats'];cache=runtime['original_native_final_cache']
        require(ready['phase']==group['phase']==route['phase']=='training' and ready['grouped_MLP_bindings']==60 and ready['raw_owner_bytes']==16473784320 and ready['warmup_and_measured_training_not_yet_executed'] and route['completed'], 'Actual raw preload before warmup')
        require(s['native_removed']==s['raw_misses']==410 and s['FSDP_native_weights']==0 and s['trainable_parameter_objects']==220 and s['head_alias'] and s['full_raw_preload_completed'] and s['raw_cap_bytes']==s['raw_peak_bytes']==s['final_raw_bytes_before_close']==16473784320 and s['owned_raw_released'] and s['methods_restored'] and s['init_state_names_preserved'] and s['raw_identity_guard_calls']>0 and s['remaining_sentinel_calls']>0, 'Actual raw410/version/remaining guards/release')
        require(cache['GPU_current_layer_bytes']==cache['CPU_input_layout_bytes']==cache['GPU_projection_entries']==0 and cache['GPU_peak_layer_bytes']<=306561024 and not cache['CPU_prepared_mirror_enabled'] and not cache['CPU_input_layout_cache_enabled'], 'Original prepared cap and empty GPU/CPU caches')
        previous_group=anchor['grouped_receipts']['candidate'][rank]['stats']
        grouped(group,'candidate',rank,plan_sha=prep['GPU_AP_SHA256'],binding_sha=plan['grouped_forward_reuse']['binding']['sha256'],model_fork_sha=previous_group['model_fork_sha256'],native_fork_sha=previous_group['reuse']['executed_native_fork_sha256'])
        previous_state=get(Path(prep['baseline_state_metadata'][rank]['path']))
        require(state['format']=='sft_local_adapter_adam_state_v1' and state['rank']==rank and state['world_size']==6 and len(state['tensors'])==880 and all(state['tensors'][f'parameter_{i}'].get(k)==previous_state['tensors'][f'parameter_{i}'].get(k) for i in range(220) for k in geometry_keys), 'All220 source-matched shard/dtype geometry and880 records')
        expected={f'parameter_{i}' for i in range(220)}|{f'optimizer_{i}_{key}' for i in range(220) for key in ('step','exp_avg','exp_avg_sq')}
        header,_=safetensors_header(path/f'rank{rank}.training-state.safetensors');grad,_=safetensors_header(path/f'rank{rank}.gradients.safetensors')
        require(set(state['tensors'])==set(header)==expected and set(grad)=={f'parameter_{i}' for i in range(220)}, 'Exact complete named local state/gradient coverage')
        for key,record in state['tensors'].items(): require(header[key]['shape']==record['local_shape'] and {'BF16':'torch.bfloat16','F32':'torch.float32'}[header[key]['dtype']]==record['dtype'], 'Exact all880 local shape/dtype')
        for i in range(220): require(grad[f'parameter_{i}']['shape']==state['tensors'][f'parameter_{i}']['local_shape'] and grad[f'parameter_{i}']['dtype']==header[f'parameter_{i}']['dtype'], 'Exact220 reduced-gradient header geometry')
        peaks.append({'rank':rank,'UUID':runtime['actual_UUID'],'allocated_bytes':runtime['peak_allocated_bytes'],'reserved_bytes':runtime['peak_reserved_bytes'],'allocator_cap_bytes':cap,'raw_bytes_before_close':s['final_raw_bytes_before_close'],'raw_released':True,'grouped_counters':{k:group['stats']['reuse'][k] for k in ('logical_slice_calls','full_group_GEMMs','sibling_hits','lifecycles','interrupted_lifecycles','maximum_retained_sibling_bytes')}})
    proofs=export({'result':result,'worker_path':path})
    require(STEP_BYTES==5280 and all(p['adapter_count']==220 and p['all_exported_Adam_steps']==1 for p in proofs), 'Exactly5280B proves all1320 first Adam steps')
    first=result['aggregate'][0];oldfirst=baseline['aggregate'][0]
    require(all(first[k]==oldfirst[k] for k in ('repetition','batch_index','batch_sha256','input_tokens','target_tokens')) and result['measured_loop']['input_tokens']==first['input_tokens'] and result['measured_loop']['target_tokens']==first['target_tokens'], 'Actual first-update numerator/tokens only')
    require(summary['arm_receipts']==[receipt] and summary['order']==['candidate'] and summary['original_warmup_and_update1'] and summary['GPU_activation_storage'] and summary['FSDP_native_weight_removed']==410 and summary['CPU_layout_reuse'] is False and summary['grouped_forward_reuse_candidate'] and summary['controller_seconds']<=180 and summary['peak_tree_RSS_bytes']<=208*2**30 and all(summary['peak_board_increment_MiB'][str(i)]<=plan['budget']['GPU_memory_MiB'][str(i)] for i in range(6)), 'Actual complete bounded single-candidate controller')
    return {'status':'FIRSTUPDATEFIT_ONLY','first_update_fit_passed':True,'actual_productive_updates':1,'warmup_reset_first_batch_source_contract_verified':True,'actual_first_input_tokens':first['input_tokens'],'actual_first_target_tokens':first['target_tokens'],'all_six_rank_memory_source_lease_raw410_grouped_initial220_export_880_step1_contracts':True,'rank_peaks':peaks,'export_proofs':proofs,'Adam_step_scalar_bytes_read':STEP_BYTES,'header_bytes_read':HEADER_BYTES,
        'finite_state_scope':'Pinned original exporter finite checks and runtime gradient checks; no independent non-step array reads','whole_child_seconds_diagnostic':receipt['whole_child_wall_seconds'],'first_update_loop_diagnostic':result['measured_loop'],'metrics_scope':'Unprofiled one-update fit diagnostic, no control or performance promotion; usefulMFU original first-update FLOPs/nominal denseBF16, not instruction utilization','child_started_utc':receipt['started_utc'],'child_finished_utc':receipt['finished_utc'],'fullsix_fit_numerical_quality_sustained_performance_hardware_limit':'unknown','first_unreduced_local_divergence':'unknown','current_GPU_availability':'unknown; historical leases only'}

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--run',action='store_true');parser.add_argument('--plan',type=Path);args=parser.parse_args()
    if not args.run: print('{"default_off":true,"framework_imports":0,"GPU_calls":0}'); return
    resource.setrlimit(resource.RLIMIT_AS,(512*2**20,512*2**20));resource.setrlimit(resource.RLIMIT_FSIZE,(4*2**20,4*2**20));signal.alarm(90);began=time.monotonic()
    require(args.plan==AP and os.sched_getaffinity(0)=={44} and os.environ.get('OMP_NUM_THREADS')=='1' and not os.environ.get('CUDA_VISIBLE_DEVICES'), 'Exact CPU44/math1 framework-free readout')
    prep,root=read(PREP),read(AP)
    require(root['root_admitted'] is True and root['preparation']=={'path':str(PREP),'sha256':sha(PREP)} and root['reader_sha256']==sha(__file__) and root['header_and_Adam_step_scalar_read_admitted'] is True and root['step_scalar_limit_bytes']==5280, 'Explicit closed CPU header/scalar admission')
    for path,digest in prep['source_sha256'].items(): require(sha(path)==digest,'Frozen small reader/input/source: '+path)
    meta={};total=0
    for path,digest in root['actual_metadata'].items(): require(sha(path)==digest,'Actual metadata pin: '+path);total+=Path(path).stat().st_size;require(total<=16*2**20,'Total small metadata16MiB');meta[path]=read(path)
    try: out=analyze(root,prep,meta)
    except (ValueError,KeyError,FileNotFoundError,TimeoutError) as error: out={'status':'FIT_READOUT_UNKNOWN_VERIFICATION_FAILED','first_update_fit_passed':False,'error':repr(error),'header_bytes_read':HEADER_BYTES,'Adam_step_scalar_bytes_read':STEP_BYTES,'GPU_failure_cause':'Not inferred from a CPU verifier failure'}
    out.update(schema='raw_GPU_activation_fit_CPU_readout_v1',refresh_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),CPU_seconds=time.monotonic()-began,evidence_SHA256=root['actual_metadata'],preparation={'path':str(PREP),'sha256':sha(PREP)},framework_imports=0,GPU_calls=0,nonstep_payload_bytes_read=0,payload_hashing=False,numerical_qualified=False,fresh_pilot_training_quality_qualified=False,broader_quality_qualified=False,performance_qualified=False,automatic_promotion=False,fullsix_fit_qualified=False,sustained_utilization_qualified=False,hardware_limit=False)
    require(not any(name in sys.modules for name in ('torch','transformers','vllm')), 'No imported framework')
    require(not RESULT.exists(),'Append-only readout result');RESULT.write_text(json.dumps(out,indent=2,allow_nan=False)+'\n');print(json.dumps({'result':str(RESULT),'status':out['status'],'sha256':sha(RESULT)}))

if __name__=='__main__': main()
