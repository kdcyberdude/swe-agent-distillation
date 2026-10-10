"""Frozen V1 controls plus exact V4 metadata success-path/cleanup regression."""
import ast
import hashlib
from pathlib import Path

_h2 = Path(__file__).resolve().parent
_p2 = 'sft31-current-combined-route-profile-resume-20261010-'
_path2 = _h2 / (_p2 + 'diagnostic-runtime-support-proof-v1.py')
_raw2 = _path2.read_bytes()
if hashlib.sha256(_raw2).hexdigest() != '01199e60e7015bffd868385ea32badd42c2a9ef85e0cfd06df80bf3ba938cc11':
    raise ValueError('Frozen retained V1 source controls')
_original2 = _raw2.decode()
_changes2 = [
    ('diagnostic-runtime-support-v1.py', 'diagnostic-runtime-support-v2.py'),
    ('diagnostic-runtime-support-proof-v1.json', 'diagnostic-runtime-support-proof-v2.json'),
    ('diagnostic-runtime-support-preparation-v1.json', 'diagnostic-runtime-support-preparation-v2.json'),
    ('diagnostic-runtime-support-guide-v1.md', 'diagnostic-runtime-support-guide-v2.md'),
    ('len(AP[\'source_sha256\']) == 624', 'len(AP[\'source_sha256\']) == 640'),
    ("H / (PREFIX + 'controller-v3.py')", "H / (PREFIX + 'controller-v4.py')"),
    ('actual_GPU_V3_status=', 'actual_GPU_V4_status='),
    ('combined_profile_diagnostic_runtime_support_source_proof_v1', 'combined_profile_diagnostic_runtime_support_source_proof_v2'),
    ('combined_profile_diagnostic_runtime_support_preparation_v1', 'combined_profile_diagnostic_runtime_support_preparation_v2'),
    ('Failed sparse calibration before warmup/training; no actual success support is eligible',
     'Failed native trace export cap; no actual successful original-six C0/support is eligible'),
    ('    # Actual physical entry with an explicit sanitized argv;',
     '    success_path_controls(support, reader, runtime, helpers, source_close, controller, worker, meta, review, AP, gates)\n    # Actual physical entry with an explicit sanitized argv;')]
_source2 = _original2
for _before2, _after2 in _changes2:
    if _source2.count(_before2) != 1: raise ValueError('One exact V2 proof routing seam')
    _source2 = _source2.replace(_before2, _after2, 1)
_inverse2 = _source2
for _before2, _after2 in reversed(_changes2): _inverse2 = _inverse2.replace(_after2, _before2, 1)
if _inverse2 != _original2: raise ValueError('Whole frozen V1 proof routing inverse')
_entry2 = "if __name__ == '__main__': main()"
if _source2.count(_entry2) != 1: raise ValueError('One physical proof entry')
exec(compile(_source2.replace(_entry2, '# Entry is deferred until success-path controls are defined.', 1),
    __file__ + ':whole_frozen_V1_proof_routing_inverse', 'exec'), globals())


def success_path_controls(support, reader, runtime, helpers, source_close, controller, worker, meta, review, AP, gates):
    from types import SimpleNamespace as NS
    counts = reader.training_counts(6)
    records, sizes = {}, {}
    result = dict(measured_loop=dict(updates=6, seconds=1.0, profiling_diagnostic=True,
        comparable_with_unprofiled=False, board_energy=dict(seconds=1.0)), per_rank=[])
    for rank in range(6):
        rows = []
        for step in range(7):
            batch = AP['original_corpus']['batches'][0 if step == 0 else step-1]
            local = batch['per_rank'][rank]
            rows.append(dict(repetition=step, optimizer_step=max(1, step), profiled=step == 1,
                batch_index=0 if step == 0 else step-1, batch_sha256=batch['sha256'],
                input_tokens=local['input_tokens'], target_tokens=local['target_tokens'], useful_model_training_flops_estimate=1.0))
        result['per_rank'].append(dict(rank=rank, rows=rows, sustained=dict(updates=6, controls=7,
            combined_counts=counts, profiling_diagnostic=True)))
        record = dict(issue_ledger=[dict(ordinal=i) for i in range(827)], completed=True, cleanup_errors=[],
            slots_released=True, retention_required=False, async_started=413, async_returned=413,
            Work_wait_started=413, Work_wait_returned=413, represented_byte_checks_started=827,
            represented_byte_checks_returned=827, slot_errors=0, shared_FSDP_streams_verified=True,
            forward_only=True, cap_bytes_per_rank=worker.CAP)
        protocol = dict(private_VJP_calls=4900, layer_forward_recompute_calls=840,
            phases=[[step, phase] for step in range(7) for phase in ('forward', 'backward')],
            new_device_synchronizations_started=1654, new_device_synchronizations_returned=1654,
            FSDP_Work_waits_started=0, FSDP_Work_waits_returned=0, cleanup_errors=[],
            methods_and_private_class_restored=True, prepared_alias_subclass_guard_bound_at_install=True)
        records[str(reader.ACTIVE / f'raw-resident-route-rank{rank}.json')] = dict(rank=rank,
            completed=True, primary_failure_retained=False, actual_training_updates=6,
            stats=dict(two_buffer_prefetch=record, owned_raw_released=True, raw_peak_bytes=worker.CAP,
                raw_gathers_started=827, raw_gathers_returned=827, owner_layer_visits=840, layer_protocol=protocol))
        lengths = [AP['original_corpus']['batches'][0]['per_rank'][rank]['input_tokens']] + [batch['per_rank'][rank]['input_tokens'] for batch in AP['original_corpus']['batches']]
        volume = sum(controller['packed_volume'](length) for length in lengths)
        scope = dict(completed=True, manual_calls={str(step): {'forward': {'local': 100, 'global': 20},
            'backward': {'local': 50, 'global': 10}} for step in range(7)}, regions_restored=counts['manual_regions'],
            registry_restored=True, native_class_unchanged=True, no_P_retention=True, cleanup_errors=[], secondary_errors=[],
            manual_mm_ledger={key: counts[key] for key in ('forward_mm','backward_mm','FP32_output_mm','BF16_input_mm','analytic_one_key_rows','KV_group_adds','outer_KV_adds')},
            packing_ledger=dict(forward_pack_calls=counts['forward_pack_calls'], backward_pack_calls=counts['backward_pack_calls'],
                forward_packed_elements=volume, backward_packed_elements=volume),
            fused_ledger=dict(launches=counts['fused_launches'], elements=volume//2), incoming_fill=False, final_fill=False,
            fill_ledger=dict(entries=counts['manual_regions'], completed=counts['manual_regions'], restored=counts['manual_regions'],
                incoming=[False]*counts['manual_regions'], secondary_errors=[]))
        records[str(reader.ACTIVE / f'centered-attention-update1-backward-rank{rank}.json')] = dict(rank=rank,
            training_updates_expected=6, completed_update1_export=True, all_owned_class_and_flags_restored=True,
            primary_failure_retained=False, cleanup_errors=[], manual_attention_scopes=[scope])
        uuid = AP['GPU_UUIDs'][rank]
        records[str(reader.ACTIVE / f'packed-retention-rank{rank}.json')] = dict(executed_SFT_source_sha256=support.TENSOR_SHA,
            source_sha256=AP['source_sha256'], actual_UUID=uuid, allocator_cap_bytes=8<<30)
        records[str(reader.ACTIVE / f'inner-MLP-checkpoint-bypass-rank{rank}.json')] = {}
        records[str(reader.ACTIVE / f'rank{rank}.training-state.json')] = dict(rank=rank, world_size=6,
            tensors={'parameter_0': dict(mesh_coordinate=[rank])})
        directory = reader.ACTIVE / 'combined-route-profile' / f'rank{rank}'
        records[str(directory / 'ledger.json')] = dict(schema='fresh_combined_profile_rank_v2', rank=rank, GPU_UUID=uuid,
            device=dict(rank=rank,name='source-only descriptor',UUID=uuid,total_memory_bytes=24<<30,
                torch_version='source-only',CUDA_build_version='source-only'),
            boot_id=Path('/proc/sys/kernel/random/boot_id').read_text().strip(), completed=True, methods_restored=True,
            failures=[],diagnostic_only=True,comparable_with_unprofiled=False,trace_bytes=100,trace_sha256='a'*64,
            raw_PG_identity=1234,default_FSDP_PG_identity='synthetic default mesh',
            host_clocks_before=dict(monotonic_ns=1,realtime_ns=2),host_clocks_after=dict(monotonic_ns=3,realtime_ns=4),
            calls=[dict(label=f'combined/rank{rank}/Adam1/native_frozen_forward/0',
                source=dict(path=str(reader.profile_worker.ENTRY),line=1,code_sha256='b'*64),properties={},inputs=[])])
        records[str(reader.ACTIVE / f'rank{rank}.sparse-calibration-ledger.json')] = dict(passed=True,rank=rank,trace_bytes=80,
            scope='Tiny fixture outside warm/reset and productive accounting; correlation support only, no performance/quality qualification')
        sizes[str(directory / 'Adam1.trace.json')] = 100
        sizes[str(reader.ACTIVE / f'rank{rank}.sparse-calibration.json')] = 80
    result['measured_loop'].update(useful_model_training_flops_estimate_total=36.0,
        estimated_mfu_pct_of_nominal_dense_bf16=100*36/1124100000000000)
    records[str(reader.ACTIVE / 'result.json')] = result
    records[str(reader.JOB / 'receipt.json')] = dict(exit_code=0,reason='completed',timed_out=False,resource_violation=None)
    class SyntheticPath:
        def __init__(self,path): self.path=str(path)
        def __str__(self): return self.path
        def __truediv__(self,value): return SyntheticPath(self.path+'/'+str(value))
        def resolve(self): return self
        def stat(self): return NS(st_size=sizes.get(self.path,10))
        def rglob(self,pattern): return [SyntheticPath(name) for name in sizes if name.startswith(self.path+'/')]
        def is_file(self): return True
        def open(self,*_): raise AssertionError('Synthetic trace open forbidden even in hypothetical success path')
    class Metadata:
        def __init__(self): self.bytes=meta.bytes; self.pins=dict(meta.pins); self.source_pass=NS(bytes=0)
        def pinned(self,ref): return meta.pinned(ref)
        def read(self,path,expected=None):
            key=str(path)
            if key in records:
                body=json.dumps(records[key],sort_keys=True,separators=(',',':')).encode()
                self.pins[key]=dict(path=key,bytes=len(body),sha256=hashlib.sha256(body).hexdigest())
                return records[key]
            return meta.read(path,expected)
    ledger_captures=[]; worker.read=lambda path: records[str(path)]; worker.write=lambda path,value: ledger_captures.append(value)
    # Actual full verifier exercises all original count/fill/profile/stat predicates with no raw open or SHA capability.
    original_profile_verifier=controller['verify_profile']
    try:
        controller['verify_profile']=reader._metadata_profile_verifier
        controller['verify_combined'](SyntheticPath(reader.ACTIVE),AP)
    finally: controller['verify_profile']=original_profile_verifier
    assert len(ledger_captures)==1 and ledger_captures[0]['passed'] and not hasattr(worker,'sha')
    records[str(reader.ACTIVE / 'all-rank-combined-closure.json')]=ledger_captures[0]
    del worker.read; del worker.write
    gates['actual_full_verify_combined_success_metadata_only_no_raw_hash_capability']=True
    # Execute actual composed outer close and its real full verifier. Only source/runtime phase boundaries are strict RAM collaborators.
    plain=next(node for node in ast.parse(reader._composed_source).body if isinstance(node,ast.FunctionDef) and node.name=='close')
    namespace={**vars(reader)};exec(compile(ast.Module(body=[plain],type_ignores=[]),'<actual_outer_close_source_only_success>', 'exec'),namespace)
    exports=[]
    def compact(path,value,cap=None):
        assert path==reader.SOURCE
        body=json.dumps(value,sort_keys=True,separators=(',',':')).encode();exports.append(value)
        return dict(path=str(path),bytes=len(body),sha256=hashlib.sha256(body).hexdigest())
    namespace['compact']=compact
    synthetic_meta=Metadata()
    def archive(root,metadata,plan,manifest,job,receipt):
        assert root==review and plan==AP and manifest==meta.pinned(review['GPU_MF']) and str(job)==str(reader.JOB)
        assert receipt['exit_code']==0
        return dict(passed=True,current_and_archived_sources_closed=True)
    def runtime_phase(bound,metadata):
        assert bound['postrun_source_archive_closure']['path']==str(reader.SOURCE) and len(exports)>=1
        return dict(per_rank=[dict(actual_updates=6,layer=dict(slot_epochs_at_close=[617,210])) for _ in range(6)],
            runtime_metadata_closure_passed=True,source_runtime_counts_and_cleanup_passed=True,actual_productive_updates=6,
            GPU_AP=review['GPU_AP'],GPU_MF=review['GPU_MF'],measured_loop=result['measured_loop'])
    original_active, original_job=reader.ACTIVE,reader.JOB
    original_verify=controller['verify_combined'];original_reader_close=reader.close
    reader.ACTIVE,reader.JOB=SyntheticPath(reader.ACTIVE),SyntheticPath(reader.JOB)
    namespace['ACTIVE'],namespace['JOB']=reader.ACTIVE,reader.JOB
    # Install the exact outer-close body underneath the source adapter's finally wrapper.
    wrapper_cells=dict(zip(original_reader_close.__code__.co_freevars,original_reader_close.__closure__))
    old_body=wrapper_cells['original'].cell_contents
    wrapper_cells['original'].cell_contents=namespace['close']
    try:
        closed=reader.close(NS(close=runtime_phase),helpers,archive,controller,worker,synthetic_meta,review)
        assert closed['combined_source_and_runtime_closure_passed'] and not hasattr(worker,'read') and not hasattr(worker,'write')
        assert controller['verify_profile'] is original_profile_verifier
        # Success-path error after binding must still restore absent callbacks.
        original_size=sizes[str(original_active/'combined-route-profile'/'rank3'/'Adam1.trace.json')]
        sizes[str(original_active/'combined-route-profile'/'rank3'/'Adam1.trace.json')]=64*2**20+1
        try:
            reader.close(NS(close=runtime_phase),helpers,archive,controller,worker,Metadata(),review)
        except ValueError as error:
            assert 'profile metadata/stat/source/cleanup' in str(error)
        else: raise AssertionError('Late actual trace stat-cap failure accepted')
        sizes[str(original_active/'combined-route-profile'/'rank3'/'Adam1.trace.json')]=original_size
        assert not hasattr(worker,'read') and not hasattr(worker,'write')
        assert controller['verify_profile'] is original_profile_verifier
        previous_read, previous_write = object(), object()
        worker.read, worker.write = previous_read, previous_write
        reader.close(NS(close=runtime_phase),helpers,archive,controller,worker,Metadata(),review)
        assert worker.read is previous_read and worker.write is previous_write
        assert controller['verify_profile'] is original_profile_verifier
        del worker.read; del worker.write
    finally:
        wrapper_cells['original'].cell_contents=old_body
        reader.ACTIVE,reader.JOB=original_active,original_job
        assert controller['verify_combined'] is original_verify and reader.close is original_reader_close
    gates['actual_composed_outer_close_full_controller_success_and_late_failure_callbacks_restored']=True
    assert 'worker.sha(trace)' in reader._original_profile_verifier_source
    assert 'worker.sha(trace)' not in reader._metadata_profile_verifier_source
    assert 'raw_trace_independent_hash=False' in support._source2 and 'metadata_stage=True' in support._source2
    gates['exact_profile_verifier_phase_inverse_and_explicit_independent_raw_hash_hold']=True


if __name__ == '__main__': main()
