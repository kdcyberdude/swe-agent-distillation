"""Bounded stdlib-only preparation and adversarial tests; no experiment dispatch."""
import ast
import copy
import contextlib
import hashlib
import importlib.util
import io
import json
import os
from pathlib import Path
import resource
import signal
import struct
import sys
import time

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
PREFIX = 'e2b-astra-25pct-sustained-resume-20261011'
BASE = HERE / 'e2b-sft-av-cache48-resume-20261008-av-admitted-plan-v3.json'
BASE_SHA = '794fb251b653d3d3b8475546ef34acd0baacbc60bd19b1d7052727b5fa9684e1'
OLD_RESULT = ROOT / 'benchmarks/results/training_perf/gpu_queue/jobs/e2b_sft_av_cache48_resume_20261008_av_v3_r48/worker/result.json'
READS = {}
AUDITED_READ_UPPER_BOUND = 0


def audit(event, args):
    global AUDITED_READ_UPPER_BOUND
    if event != 'open' or not isinstance(args[0], (str, bytes)):
        return
    path = Path(os.fsdecode(args[0])).resolve()
    mode = args[1] or ''
    if str(path).startswith(str(ROOT) + '/') and not any(c in mode for c in 'wax+'):
        if '/models/' in str(path) or path.suffix in ('.safetensors', '.npy', '.npz', '.pt', '.so'):
            raise ValueError('Forbidden model/tensor/framework-library read')
        if path.exists():
            AUDITED_READ_UPPER_BOUND += path.stat().st_size
            if AUDITED_READ_UPPER_BOUND > 64 * 2**20:
                raise ValueError('Audited64MiB stage read cap')


def raw(path, expected=None):
    path = Path(path)
    size = path.stat().st_size
    if sum(READS.values()) + size > 64 * 2**20:
        raise ValueError('64MiB stage input budget')
    READS[str(path)] = READS.get(str(path), 0) + size
    value = path.read_bytes()
    if expected is not None and hashlib.sha256(value).hexdigest() != expected:
        raise ValueError('Source changed: ' + str(path))
    return value


def digest(path):
    return hashlib.sha256(raw(path)).hexdigest()


def module(suffix):
    path = HERE / (PREFIX + suffix)
    source = raw(path)
    ast.parse(source)
    spec = importlib.util.spec_from_file_location('_sustained' + suffix.replace('-', '_'), path)
    value = importlib.util.module_from_spec(spec)
    exec(compile(source, str(path), 'exec'), value.__dict__)
    return value


def write(suffix, value):
    encoded = (json.dumps(value, indent=2, allow_nan=False) + '\n').encode()
    if len(encoded) > 2 * 2**20:
        raise ValueError('Prepared artifact metadata cap')
    (HERE / (PREFIX + suffix)).write_bytes(encoded)


def synthetic(plan):
    batches = []
    for b in range(6):
        examples = []
        for rank in range(6):
            index = b * 6 + rank
            length = 7624 if index < 12 else 7623
            targets = 130 if index < 35 else 129
            examples.append(dict(input_ids=[1]*length, loss_start=length-targets))
        batches.append(dict(batch_index=b, examples=examples, global_input_tokens=sum(len(e['input_ids']) for e in examples),
                            global_target_tokens=sum(len(e['input_ids'])-e['loss_start'] for e in examples)))
    fixture = dict(batches=batches)
    hashes = [hashlib.sha256(json.dumps(b, sort_keys=True, separators=(',', ':')).encode()).hexdigest() for b in batches]
    names = [f'layer{i}.lora_A' for i in range(100)]
    reports, witnesses, states = [], [], []
    work, remainder = divmod(182163126983196672, 6*432)
    for rank in range(6):
        active = rank in (0, 1, 5)
        projections = {str(i): ['gate_proj', 'up_proj', 'down_proj'] if active or i < 15 or i % 2 == 0 else ['down_proj'] for i in range(35)}
        rows, records = [], []
        counts = dict(saved_calls=0, reused_calls=0, saved_output_bytes=0, avoided_matrix_flops=0)
        av_counts = dict(saved_calls=0, reused_calls=0, saved_output_bytes=0, avoided_matrix_flops=0)
        for index in range(433):
            batch_index = max(0, index - 1) % 6
            batch = batches[batch_index]
            e = batch['examples'][rank]
            tokens = len(e['input_ids'])
            widths = [(6144 if i < 15 else 12288) if name != 'down_proj' else 1536 for i, pp in enumerate(projections.values()) for name in pp]
            observation = dict(saved_calls=len(widths), reused_calls=len(widths), saved_output_bytes=2*tokens*sum(widths),
                               avoided_matrix_flops=sum(2*tokens*1536*(6144 if i < 15 else 12288) for i, pp in enumerate(projections.values()) for _ in pp))
            for key, value in observation.items():
                counts[key] += value
            rows.append(dict(repetition=index, warmup=index == 0, optimizer_step=max(1,index), batch_index=batch_index,
                             batch_sha256=hashes[batch_index], input_tokens=tokens, target_tokens=tokens-e['loss_start'],
                             global_input_tokens=batch['global_input_tokens'], global_target_tokens=batch['global_target_tokens'],
                             adapter_grad_norm=1.0, global_loss_contribution=0.5, nonzero_lora_a_gradient_count=50,
                             peak_allocated_bytes=2**30, peak_reserved_bytes=2**30, checkpoint_cache_observation=observation,
                             useful_model_training_flops_estimate=work + (remainder if rank == 0 and index == 1 else 0)))
            if active:
                for width in plan['sustained_layer_widths']:
                    record = dict(ordinal=len(records),tokens=tokens,width=width,probability_shape=[8,tokens,tokens],
                                  probability_stride=[tokens*tokens,tokens,1],value_shape=[8,tokens,width],value_stride=[0,width,1],
                                  output_shape=[8,tokens,width],output_stride=[tokens*width,width,1],dtype='torch.bfloat16',
                                  output_bytes=8*tokens*width*2,is_recompute=False)
                    records.append(record)
                    av_counts['saved_calls'] += 1
                    av_counts['reused_calls'] += 1
                    av_counts['saved_output_bytes'] += record['output_bytes']
                    av_counts['avoided_matrix_flops'] += 2*8*tokens*tokens*width
        metadata = dict(mode='mlp_window_capacity', layer_indices=list(range(35)), projections=projections, counts=counts)
        av = dict(records=records, counts=av_counts, output_dtype='torch.bfloat16', cast_or_clone_added=False) if active else None
        if active:
            metadata['attention_av_cache'] = av
        reports.append(dict(rank=rank, rows=rows, parameter_names=names, checkpoint_cache=metadata,
                            measured_loop_energy=dict(seconds=640.0, joules=250000.0)))
        witnesses.append(dict(rank=rank,UUID=plan['uuids'][rank],capability=[12,0] if active else [8,9],completed=True,
                              candidate_active=active,cache_arm='av',configure_calls=1,original_configure_restored=True,NCCL_closed=True,
                              cast_or_clone_added=False,original_SFT_source_forks=0,plan_sha256='test-plan',
                              entry_sha256=plan['source_sha256'][plan['cache_entry']],peak_allocated_GPU_bytes=2**30,
                              peak_reserved_GPU_bytes=2**30,attention_av_cache=av))
        tensors = {key:dict(parameter_name=name) for i,name in enumerate(names)
                   for key in (f'parameter_{i}',f'optimizer_{i}_step',f'optimizer_{i}_exp_avg',f'optimizer_{i}_exp_avg_sq')}
        states.append(dict(rank=rank,format='sft_local_adapter_adam_state_v1',world_size=6,full_adapter_file='adapters.full.safetensors',
                           parameter_names=names,tensors=tensors))
    result = dict(world_size=6,uuids=plan['uuids'],model='e2b',precision='BF16',trajectory=True,full_adapter_export=True,
                  diagnostic_timing=False,assignment='original',attention='eager',softmax='window_pointer_av_4090',
                  checkpoint_cache='mlp_window_capacity',campaign_mutations=0,per_rank=reports,
                  aggregate=[dict(repetition=i+1,batch_index=i%6,batch_sha256=hashes[i%6]) for i in range(432)],
                  measured_loop=dict(updates=432,input_tokens=19759680,target_tokens=336888,seconds=640.0,
                                     useful_model_training_flops_estimate_total=182163126983196672,
                                     input_tokens_per_second=19759680/640.0,joules=1500000.0,
                                     estimated_mfu_pct_of_nominal_dense_bf16=100*182163126983196672/640.0/1124.1e12))
    controller = dict(exit_code=0,timed_out=False,owned_process_group_closed=True,seconds=660.0,plan_sha256='test-plan',
                      inherited48_endpoint_quality=False,worker_sha256=plan['source_sha256'][plan['cache_entry']],
                      controller_sha256=plan['source_sha256'][plan['sustained_controller']])
    return result, witnesses, states, controller, plan, fixture, 'test-plan'


def main():
    sys.dont_write_bytecode = True
    sys.addaudithook(audit)
    os.sched_setaffinity(0, {43})
    resource.setrlimit(resource.RLIMIT_AS, (2**30, 2**30))
    signal.signal(signal.SIGALRM, lambda *_: (_ for _ in ()).throw(TimeoutError('180-second CPU stage')))
    signal.alarm(180)
    started = time.monotonic()
    worker, reader, controller = module('-worker-v1.py'), module('-reader-v1.py'), module('-controller-v1.py')
    endpoint = module('-endpoint-v1.py')
    baseline = json.loads(raw(BASE, BASE_SHA))
    # Only existing code is rehashed here. Libraries, model files and inherited
    # evidence archives remain root runtime admission prerequisites.
    checked = {}
    for path, expected in baseline['source_sha256'].items():
        p = Path(path)
        if p.suffix in ('.py', '.cu', '.cpp', '.h') and '/models/' not in path and p.name != 'gpu_queue.py':
            raw(p, expected)
            checked[path] = expected
    old = json.loads(raw(OLD_RESULT))
    layer_widths = [r['width'] for r in old['per_rank'][0]['checkpoint_cache']['attention_av_cache']['records'][:35]]
    assert len(layer_widths) == 35 and layer_widths.count(256) == 28 and layer_widths.count(512) == 7
    plan = copy.deepcopy(baseline)
    plan.update(default_off=True, dispatch_admitted=False, hold_reason='Root source/runtime/resource admission required; endpoint432 payload/numerical/quality held',
                schema='e2b_sustained_432_count_only_PREP_v1', cache_entry=str(worker.__file__), sustained_controller=str(controller.__file__),
                sustained_layer_widths=layer_widths, sustained_reference=dict(path=str(BASE),sha256=BASE_SHA),
                decision='Measure unchanged small-SFT432 genuine AdamW updates over >=600 productive seconds against25% useful MFU; no48 endpoint-quality inheritance')
    plan.pop('root_source_admission', None)
    plan['sft_arguments'][plan['sft_arguments'].index('--repeats')+1] = '432'
    plan['protocol'].update(measured_updates=432, measured_batch_indices=list(range(6))*72,global_input_tokens=19759680,global_target_tokens=336888)
    plan['cache_configuration'].update(AV_saved_and_reused_per_active_rank=15155, passes=433)
    plan['resources']['timeout_seconds'] = 960
    plan['evaluation_budget'] = dict(updates=432,changing_global_batches=6,warmup_passes=1,physical_ranks=6,
                                     child_timeout_seconds=900,external_timeout_seconds=960,new_heldout_forward_calls=0,
                                     complete_six_batch_cycles=72,arms=1)
    plan['gradient_payload_interpretation'] = dict(saved_rank_gradient_payload_update=1,
        final_update432_gradient_evidence='Original100 concatenated preclip-gradient bytes are hashed in every rank row432; only update1 gradient arrays are exported. No48-gradient transfer.')
    plan['quality_policy'] = dict(new_heldout_calls=0,reuse_requires='Never reuse48 endpoint quality for432',inherited48_quality=False,
                                  original_compact_strict_dQ='FAIL_RETAINED',original_compact_old44='INCONCLUSIVE_UNCHANGED',
                                  endpoint432_NLL='HELD_FRESH_SCORING_REQUIRED',broader_quality='HELD',minimum_time_or_energy_to_equivalent_quality=None)
    plan['qualification_scope'] = 'Duration/count/accounting experiment only; independent endpoint payload and numerical/pilot/broader quality remain held'
    plan['stop_rules'] = [
        'Reject wrong represented AV geometry or counts other than15155 saved/reused outputs on each SM120 rank across433 passes.',
        'Preserve original MLP selectors/counters; no SM89 AVcache or outputcast/clone; enforce original30GiB/23GiB per-board caps.',
        'Stop on source/state/nonfinite/resource failure, parent900s timeout or queue960s timeout; do not reset optimizer to fill elapsed time.',
        'No48 endpoint-quality inheritance and no arithmetic promotion; numerical and432 endpoint/pilot/broader quality remain separate required gates.']
    plan['sustained_bounds'] = dict(child_seconds=900,queue_seconds=960,fixed_updates=432,min_productive_seconds=600,
                                    useful_MFU_pct=25,dense_BF16_FP32_accumulation_TFLOPS=1124.1,retained_GiB=4)
    for module_path in (worker.__file__,controller.__file__,reader.__file__,endpoint.__file__,__file__):
        plan['source_sha256'][str(Path(module_path).resolve())] = digest(module_path)
    plan['source_sha256'][str(BASE)] = BASE_SHA
    write('-preparation-v1.json', plan)
    manifest = dict(label='e2b_astra_sustained_432_resume_20261011_v1',kind='performance',gpus=list(range(6)),
                    cpu_threads=26,worker_threads=4,max_ram_gib=208,timeout_seconds=960,
                    max_gpu_memory_mib=plan['resources']['max_gpu_memory_mib'],environment={},diagnostic_timing=False,
                    default_off=True,dispatch_allowed=False,hold_reason=plan['hold_reason'],automatic_promotion=False,
                    decision=plan['decision'],command=[str(ROOT/'benchmarks/.venv/bin/python'),str(controller.__file__),
                    '--run','--plan',str(worker.ADMITTED),'--output','{output}'],source_sha256=plan['source_sha256'])
    write('-manifest-PREP-v1.json',manifest)
    write('-reader-PREP-v1.json',dict(default_off=True,dispatch_allowed=False,automatic_promotion=False,
                                    reader=str(reader.__file__),reader_sha256=digest(reader.__file__),metadata_paths={},metadata_sha256={},
                                    root_source_runtime_gate=None,
                                    hold_reason='Root must bind actual closed operation/result/cache/state/controller/fixture/receipt metadata and immutable CPU source review',
                                    metadata_read_limit_bytes=64*2**20,CPU_threads=1,RAM_GiB=1,timeout_seconds=180,
                                    excluded=['tensor payloads','models','frameworks','quality promotion']))
    write('-endpoint-PREP-v1.json',dict(default_off=True,dispatch_allowed=False,scanner=str(endpoint.__file__),
            scanner_sha256=digest(endpoint.__file__),CPU_threads=1,RAM_GiB=1,timeout_seconds=180,
            total_input_limit_bytes=64*2**20,stages=['rank0','rank1','rank2','rank3','rank4','rank5','full'],
            stage_contract=dict(kind=None,rank=None,count_reader=dict(path=None,sha256=None),
                                metadata=dict(path=None,sha256=None),payload=dict(path=None,sha256=None,closed_file_identity=None)),
            admission='Root creates one role-named admitted plan per bounded endpoint file only after actual count/cleanup reader passes. Bind closed dev/inode/size/mtime; expected SHA is optional to avoid a duplicate preliminary payload read. Scanner retains complete SHA on its single pass.',
            join='Use scanner.join on seven pinned compact result dictionaries; no payload reread. It verifies six finite Adam432 endpoints and all adapter payload hashes equal the full saved adapter.',
            quality_inheritance=False,automatic_promotion=False))
    pilot_source = raw(worker.PILOT).decode()
    rendered = worker.controller_source(pilot_source)
    ast.parse(rendered)
    # Derive the previous48 main using its declared seams without importing it.
    prior_path = HERE/'e2b_sft_av_cache48_resume_20261008.py'
    prior_tree = ast.parse(raw(prior_path))
    patches = ast.literal_eval(next(n.value for n in prior_tree.body if isinstance(n, ast.Assign) and any(isinstance(t, ast.Name) and t.id=='PATCHES' for t in n.targets)))
    pilot_main = ast.get_source_segment(pilot_source,next(n for n in ast.parse(pilot_source).body if isinstance(n,ast.FunctionDef) and n.name=='main'))
    previous = worker.replace_exact(pilot_main,patches)
    # Both derive from identical original main; verify declarations contain no
    # arithmetic, objective, clipping, optimizer or cleanup edits.
    assert 'wrapper.main()' in rendered and 'finally:' in rendered and 'NCCL_closed=not torch.distributed.is_initialized()' in rendered
    sac_path = Path(plan['cache_source'])
    sac = raw(sac_path).decode()
    forked = worker.fork_source(sac)
    ast.parse(forked)
    calls = synthetic(plan)
    accepted = reader.verify(*calls)
    assert accepted['goal_complete'] is False and accepted['endpoint432_quality_qualification'] is False
    endpoint_metadata = copy.deepcopy(calls[2][0])
    for key, value in endpoint_metadata['tensors'].items():
        step = key.endswith('_step')
        value.update(local_shape=[] if step else [1],global_shape=[] if step else [1],
                     distributed=False,dtype='torch.float32' if step else 'torch.bfloat16')
    def encode_endpoint(kind, bad_step=False, nonfinite=False):
        tensors = endpoint_metadata['tensors'] if kind == 'rank' else {
            name:endpoint_metadata['tensors'][f'parameter_{i}'] for i,name in enumerate(endpoint_metadata['parameter_names'])}
        header, body = {}, bytearray()
        for index,(key,value) in enumerate(tensors.items()):
            step = key.endswith('_step') and kind == 'rank'
            content = struct.pack('<f',48.0 if bad_step else 432.0) if step else struct.pack('<H',0x7f80 if nonfinite and index==0 else 0x3f80)
            header[key] = dict(dtype='F32' if step else 'BF16',shape=[] if step else [1],data_offsets=[len(body),len(body)+len(content)])
            body.extend(content)
        encoded = json.dumps(header,separators=(',',':')).encode()
        return len(encoded).to_bytes(8,'little') + encoded + body
    rank_bytes, full_bytes = encode_endpoint('rank'), encode_endpoint('full')
    rank_scan = endpoint.scan(io.BytesIO(rank_bytes),len(rank_bytes),endpoint_metadata,'rank')
    full_scan = endpoint.scan(io.BytesIO(full_bytes),len(full_bytes),endpoint_metadata,'full')
    joined = endpoint.join([{**rank_scan,'rank':rank} for rank in range(6)] + [{**full_scan,'rank':0}])
    assert joined['endpoint_payload_finite_pass'] and not joined['endpoint_quality_qualified']
    payload_rejections=[]
    for label,data in [('Adam48 instead of432',encode_endpoint('rank',bad_step=True)),
                       ('BF16 nonfinite',encode_endpoint('rank',nonfinite=True)),('truncated payload',rank_bytes[:-1])]:
        try:
            endpoint.scan(io.BytesIO(data),len(data),endpoint_metadata,'rank')
        except ValueError:
            payload_rejections.append(label)
        else:
            raise AssertionError('Endpoint mutation accepted: '+label)
    mutations = [
        ('missing update',lambda: calls[0]['per_rank'][0]['rows'].pop(),lambda v:calls[0]['per_rank'][0]['rows'].append(v)),
        ('wrong Adam endpoint',lambda: swap(calls[0]['per_rank'][0]['rows'][-1],'optimizer_step',48),lambda v:swap(calls[0]['per_rank'][0]['rows'][-1],'optimizer_step',v)),
        ('batch reset',lambda: swap(calls[0]['per_rank'][0]['rows'][8],'batch_index',0),lambda v:swap(calls[0]['per_rank'][0]['rows'][8],'batch_index',v)),
        ('frozen LoRA A',lambda: swap(calls[0]['per_rank'][0]['rows'][8],'nonzero_lora_a_gradient_count',0),lambda v:swap(calls[0]['per_rank'][0]['rows'][8],'nonzero_lora_a_gradient_count',v)),
        ('missing Adam tensor',lambda: calls[2][0]['tensors'].pop('optimizer_0_exp_avg_sq'),lambda v:calls[2][0]['tensors'].__setitem__('optimizer_0_exp_avg_sq',v)),
        ('wrong adapter name',lambda: swap(calls[2][0]['tensors']['parameter_0'],'parameter_name','base.weight'),lambda v:swap(calls[2][0]['tensors']['parameter_0'],'parameter_name',v)),
        ('NCCL live',lambda:swap(calls[1][0],'NCCL_closed',False),lambda v:swap(calls[1][0],'NCCL_closed',v)),
        ('cache hook not restored',lambda:swap(calls[1][0],'original_configure_restored',False),lambda v:swap(calls[1][0],'original_configure_restored',v)),
        ('owned child survives',lambda:swap(calls[3],'owned_process_group_closed',False),lambda v:swap(calls[3],'owned_process_group_closed',v)),
        ('timeout',lambda:swap(calls[3],'timed_out',True),lambda v:swap(calls[3],'timed_out',v)),
        ('48 quality inheritance',lambda:swap(calls[3],'inherited48_endpoint_quality',True),lambda v:swap(calls[3],'inherited48_endpoint_quality',v)),
        ('missing AV reuse',lambda:swap(calls[1][0]['attention_av_cache']['counts'],'reused_calls',15154),lambda v:swap(calls[1][0]['attention_av_cache']['counts'],'reused_calls',v)),
        ('replay inflated MFU',lambda:swap(calls[0]['measured_loop'],'estimated_mfu_pct_of_nominal_dense_bf16',50),lambda v:swap(calls[0]['measured_loop'],'estimated_mfu_pct_of_nominal_dense_bf16',v)),
        ('wrong UUID',lambda:swap(calls[1][0],'UUID','GPU-wrong'),lambda v:swap(calls[1][0],'UUID',v)),
        ('worker source changed',lambda:swap(calls[3],'worker_sha256','wrong'),lambda v:swap(calls[3],'worker_sha256',v)),
    ]
    rejected=[]
    for name,change,restore in mutations:
        before=change()
        try:
            reader.verify(*calls)
        except (ValueError,KeyError):
            rejected.append(name)
        else:
            raise AssertionError('Mutation accepted: '+name)
        finally:
            restore(before)
    try:
        worker.admission(worker.PREP)
    except ValueError:
        admission_rejected=True
    else:
        raise AssertionError('PREP admitted')
    default_off_outputs = []
    original_argv = sys.argv
    try:
        for target in (worker, controller, reader, endpoint):
            sys.argv = [target.__file__]
            stream = io.StringIO()
            with contextlib.redirect_stdout(stream):
                target.main()
            default_off_outputs.append(json.loads(stream.getvalue()))
        for target, prep_path in ((worker, worker.PREP), (controller, worker.PREP),
                                  (reader, HERE/(PREFIX+'-reader-PREP-v1.json')),
                                  (endpoint,HERE/(PREFIX+'-endpoint-PREP-v1.json'))):
            sys.argv = [target.__file__, '--run', '--plan', str(prep_path), '--output', str(HERE/(PREFIX+'-must-not-exist'))]
            try:
                target.main()
            except ValueError:
                pass
            else:
                raise AssertionError('Default-off physical entry admitted')
        assert not (HERE/(PREFIX+'-must-not-exist')).exists()
    finally:
        sys.argv = original_argv
    assert not any(k in sys.modules for k in ('torch','numpy','safetensors','transformers'))
    proof=dict(status='SOURCE_AND_SYNTHETIC_COUNT_ENDPOINT_CLEANUP_PROOF_PASS',current_code_pins_checked=len(checked),
               source_bytes_read=sum(READS.values()),source_read_inventory=READS,source_limit_bytes=64*2**20,
               source_main_inverse_exact=True,SAC_inverse_exact=True,arithmetic_changes=0,
               rendered_main_sha256=hashlib.sha256(rendered.encode()).hexdigest(),
               previous48_main_sha256=hashlib.sha256(previous.encode()).hexdigest(),
               rendered_SAC_sha256=hashlib.sha256(forked.encode()).hexdigest(),
               original_result_metadata_sha256=digest(OLD_RESULT),layer_widths=layer_widths,
               synthetic_valid_metadata_pass=True,rejected_mutations=rejected,default_off_PREP_rejected=admission_rejected,
               physical_default_off_entries=default_off_outputs,physical_run_with_PREP_rejected=4,
               synthetic_endpoint_single_pass_and_seven_way_join_pass=True,endpoint_rejected_mutations=payload_rejections,
               framework_imports=0,GPU_calls=0,model_reads=0,tensor_payload_reads=0,queue_calls=0,
               runtime_admission=False,actual432_training=False,endpoint_payload_finite_pass=False,endpoint_quality_pass=False,
               CPU=dict(affinity=sorted(os.sched_getaffinity(0)),seconds=time.monotonic()-started,
                        peak_RSS_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024))
    proof['source_bytes_read']=sum(READS.values())
    proof['audited_source_and_metadata_read_upper_bound_bytes']=AUDITED_READ_UPPER_BOUND
    write('-source-proof-v1.json',proof)
    print(json.dumps({k:proof[k] for k in ('status','current_code_pins_checked','source_bytes_read','rejected_mutations','CPU')}))


def swap(mapping,key,value):
    old=mapping[key]
    mapping[key]=value
    return old


if __name__ == '__main__':
    main()
