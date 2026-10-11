"""Default-off metadata alignment and independently permitted one-read diagnostics."""
import argparse
import ast
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import resource
import signal
import struct
import time

ENTRY = Path(__file__).resolve()
HERE = ENTRY.parent
PREFIX = 'sft31-first-local-array-readout-prep-resume-20261011-'
PREP = HERE/(PREFIX+'preparation-v1.json')
ARRAY_SOURCE = HERE/'sft31-placement-replay-gradient-array-root-resume-20261011-reader-v1.py'
ARRAY_SHA = 'f13b21f70e7a72bd95a29466e8170b36165654d99abdd54a333ad32c7ceed7d5'
raw = ARRAY_SOURCE.read_bytes()
if hashlib.sha256(raw).hexdigest() != ARRAY_SHA:
    raise ValueError('Exact already reviewed physical BF16/distribution source')
# No numerical code is rewritten and no NumPy/framework is imported at load.
FUNCTIONS = ('require', 'identity', 'pinned', 'decode', 'represented', 'quantiles', 'summarize')
tree = ast.parse(raw)
nodes = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name in FUNCTIONS]
if tuple(n.name for n in nodes) != FUNCTIONS:
    raise ValueError('Exact inherited physical decoder function set')
exec(compile(ast.Module(body=nodes, type_ignores=[]), str(ARRAY_SOURCE), 'exec'), globals())
TARGETS = {f'text_model.layers.{layer}.self_attn.{role}': (8192 if role == 'q_proj' else 4096)
           for layer in (0, 1) for role in ('q_proj', 'v_proj')}
LIMITS = dict(CPU=46, threads=1, RAM_bytes=2**30, metadata_wall_seconds=120,
    array_wall_seconds=300, metadata_bytes=4*2**20, metadata_single_bytes=2*2**20,
    payload_bytes_max=768*2**20, payload_single_bytes=384*2**20, output_bytes=4*2**20)
HOLDS = dict(numerical_qualified=False, pilot_quality_qualified=False,
    training_quality_qualified=False, performance_qualified=False, fit_qualified=False,
    gain_qualified=False, complete_cycle_qualified=False)

def unique(pairs):
    value = {}
    for key, item in pairs:
        require(key not in value, 'No duplicate metadata keys')
        value[key] = item
    return value

def hexsha(value):
    return isinstance(value, str) and len(value) == 64 and all(c in '0123456789abcdef' for c in value)

class Metadata:
    def __init__(self):
        self.bytes, self.cache, self.physical = 0, {}, {}
    def read(self, ref):
        path = Path(ref['path']); st = path.stat(); ident = identity(st)
        require(0 < st.st_size == ref['bytes'] <= LIMITS['metadata_single_bytes'], 'Metadata size before read')
        if str(path) in self.cache:
            prior, digest, value = self.cache[str(path)]
            require(ident == prior and ref['sha256'] == digest, 'Exact stable cached metadata identity')
            return value
        require(ident[:2] not in self.physical and self.bytes+st.st_size <= LIMITS['metadata_bytes'],
                'Metadata physical aliases and aggregate budget before read')
        raw = pinned(ref, '.json', LIMITS['metadata_single_bytes'])
        self.bytes += len(raw); value = json.loads(raw, object_pairs_hook=unique)
        self.cache[str(path)] = (ident, ref['sha256'], value); self.physical[ident[:2]] = str(path)
        return value

def component_shape(module, ordinal, kind):
    width = TARGETS[module]
    if kind == 'A': return [32, 5376]
    if kind == 'B': return [width, 32]
    require(ordinal in (0, 1) and kind in ('X', 'Z', 'base_output', 'G_B'), 'Exact source component kind/chunk')
    return [1, (1024, 603)[ordinal], 5376 if kind == 'X' else 32 if kind == 'Z' else width]

def key(module, ordinal, kind):
    return module+'.'+('weight' if ordinal is None else 'chunk'+str(ordinal))+'.'+kind

def selected(policy, rank):
    batch = policy['batches'][0]; index = batch['order_by_rank'][rank]; row = batch['examples'][index]
    return dict(policy_sha256='c7313797267eca517798b518ad26474f53320757a3d7c935484d152a5fb01b31',
        numerical_cohort='large_SFT_fixed_hardware_aware_rank_placement_v1', batch_index=0, rank=rank,
        original_example_index=index, unchanged_global_batch_sha256=batch['unchanged_global_batch_sha256'],
        **{k:row[k] for k in ('instance_id', 'input_tokens', 'target_tokens', 'loss_start',
                            'input_ids_sha256', 'supervised_positions_sha256', 'unchanged_example_sha256')})

def record_gate(row, arm, rank, prep, active):
    contract = prep['capture_contract']; batch = prep['original_corpus']['batches'][0]
    expected = batch['per_rank'][rank] if arm == 'control' else selected(prep['policy'], rank)
    selected_rank = {'control':4, 'candidate':5}[arm]
    require(row['schema'] == 'sft31_first_local_divergence_capture_v1' and row['arm'] == arm
        and row['rank'] == rank and row['selected'] == (rank == selected_rank)
        and row['original_example'] == expected and row['original_corpus_batch'] == batch
        and row['target_original_example_index'] == 4 and row['marker'][:3] == [1, 0, batch['sha256']]
        and hexsha(row['marker'][3]) and row['marker'][4] == batch['global_target_tokens']
        and row['original_phase_order'] == contract['original_phase_order']
        and row['actual_productive_updates'] == 1 and row['trainable_parameter_count'] == 220
        and len(row['parameter_names']) == len(set(row['parameter_names'])) == 220,
        'Exact original example/objective/normalization/reset Adam1 marker')
    require(row['GPU_clones_retained_through_quiescence_and_successful_export'] is True
        and row['productive_CPU_staging'] is False and row['export_after_original_Adam_and_final_sync'] is True
        and row['first_forward_chunk_context_inverse'] is True and row['checkpoint_replay_captured'] is False
        and row['qv_source_sha256'] == contract['qv_source_sha256']
        and row['native_BF16_LoRA_source_sha256'] == contract['native_BF16_LoRA_source_sha256']
        and all(row[k] is False for k in ('numerical_qualified', 'finite_qualified', 'performance_qualified',
            'fit_qualified', 'pilot_quality_qualified', 'training_quality_qualified'))
        and row['operation_acceptance_threshold'] is None and row['whole_gradient_threshold'] is None,
        'Native source/lifetime and no qualification/tolerance promotion')
    if rank != selected_rank:
        require(row['payload'] is None and row['tensors'] == [] and row['captured_tensor_bytes'] == 0,
                'Other five ranks have no operand payload')
        return
    expected_keys = {key(m, o, k) for m in TARGETS for o in (0, 1) for k in ('X','Z','base_output','G_B')}
    expected_keys |= {key(m, None, k) for m in TARGETS for k in ('A','B')}
    rows = row['tensors']
    require(len(rows) == len(expected_keys) == 40 and {v['name'] for v in rows} == expected_keys
        and [v['capture_ordinal'] for v in rows] == list(range(40)), 'Forty exact named chronological components')
    total = 0
    for value in rows:
        module, ordinal, kind = value['module'], value['chunk_ordinal'], value['component']
        shape = component_shape(module, ordinal, kind)
        require(value['name'] == key(module, ordinal, kind) and value['shape'] == shape
            and all(type(n) is int and n > 0 for n in value['shape'])
            and (ordinal is None if kind in ('A','B') else type(ordinal) is int)
            and value['dtype'] == 'torch.bfloat16' and value['bytes'] == 2*math.prod(shape)
            and value['device'] == 'cuda:'+str(rank) and value['source_data_ptr'] != value['clone_data_ptr']
            and len(value['stride']) == len(value['clone_stride']) == len(shape)
            and all(k in value for k in ('source_storage_offset','source_version'))
            and value['original_arithmetic_unchanged'] is True
            and value['source_phase'] == ('immediate_native_expand_output_VJP' if kind == 'G_B' else 'original_forward')
            and value['input_gradient_returned_unchanged'] == (kind == 'G_B'),
            'Exact represented component/source/storage/lifetime joins')
        total += value['bytes']
    payload = row['payload']
    require(total == row['captured_tensor_bytes'] <= contract['clone_bytes_per_arm_max']
        and set(payload) == {'path','bytes','sha256'} and hexsha(payload['sha256'])
        and payload['path'] == str(Path(active)/f'rank{rank}.first-local.safetensors')
        and type(payload['bytes']) is int and total+8 < payload['bytes'] <= total+65544
        and payload['bytes'] <= LIMITS['payload_single_bytes'], 'Exact bounded producer ref; no payload access')
    require(all(v['source_phase'] == 'original_forward' for v in rows[:32])
        and all(v['component'] == 'G_B' for v in rows[32:]), 'Source forward operands precede immediate incoming VJPs')

def align(records, prep, actives):
    require(set(records) == set(actives) == {'control','candidate'}
        and all(len(records[a]) == 6 for a in records), 'Both complete six-rank capture metadata sets')
    require(prep['policy']['batches'][0]['order_by_rank'][5] == 4
        and prep['policy']['batches'][0]['unchanged_global_batch_sha256'] == prep['original_corpus']['batches'][0]['sha256'],
        'Original example4 control4 to candidate5 fixed policy join')
    for arm in records:
        for rank, row in enumerate(records[arm]): record_gate(row, arm, rank, prep, actives[arm])
    require(all(records['control'][r]['marker'][3] == records['candidate'][r]['marker'][3] for r in range(6)),
        'Common initialization shards compared at identical physical ranks')
    names = records['control'][4]['parameter_names']
    require(all(row['parameter_names'] == names for values in records.values() for row in values), 'All220 native names/order')
    selected_records = {'control':records['control'][4], 'candidate':records['candidate'][5]}
    control, candidate = selected_records.values()
    require(control['original_example']['instance_id'] == candidate['original_example']['instance_id']
        and all(control['original_example'][k] == candidate['original_example'][k]
            for k in ('input_tokens','target_tokens')), 'Example-aligned operands; hardware crossing is descriptive')
    ordered = [v['name'] for v in control['tensors']]
    require(set(ordered) == {v['name'] for v in candidate['tensors']}, 'One-to-one component mapping')
    return dict(schema='sft31_first_local_pair_metadata_alignment_v1', passed=True,
        metadata_alignment_passed=True, arrays_inspected=False, payload_bytes_read=0,
        independent_payload_SHA=False, example_join=dict(original_example_index=4, control_rank=4,
            candidate_rank=5, instance_id=control['original_example']['instance_id']),
        paired_component_count=40, ordered_components=ordered, selected_records=selected_records,
        producer_payload_refs={a:r['payload'] for a,r in selected_records.items()},
        per_physical_rank_initial_shards=[r['marker'][3] for r in records['control']],
        thresholds=dict(operation_acceptance=None, whole_gradient=None, significant_outlier=None),
        qualification=HOLDS, same_input_reference_available=False)

def metadata_admission(permit, prep, meta):
    capture = meta.read(prep['capture_preparation']); policy = meta.read(prep['policy_ref'])
    require(capture['capture_contract'] == prep['capture_contract'] and policy == prep['policy'], 'Pinned capture/policy contract')
    released = meta.read(permit['released_leases'])
    require(released['schema'] == 'sft31_numerical_capture_pair_released_leases_v1' and released['passed'] is True
        and released['GPUs'] == list(range(6)) and released['GPU_UUIDs'] == prep['GPU_UUIDs']
        and released['leases_released'] is True and released['no_running_or_pending_GPU_jobs'] is True,
        'Root retained owner/release closure; no live sensing')
    records, actives, evidence = {}, {}, {}
    for arm in ('control','candidate'):
        refs = permit['arms'][arm]
        ap, mf, receipt, admission, closure = [meta.read(refs[k]) for k in ('AP','MF','C0','actual_source_admission','capture_closure')]
        base = meta.read(capture['arms'][arm]['AP'])
        require(ap['schema'] == 'sft31_root_admitted_numerical_capture_v1' and ap['job_label'] == prep['jobs'][arm]
            and ap['numerical_capture']['contract'] == prep['capture_contract']
            and all(ap[k] == v for k,v in base.items() if k not in ('schema','job_label','source_sha256')),
            'Original checkpoint/corpus/objective/initializer/Adam and source-specific capture AP')
        require(admission['schema'] == 'sft31_root_numerical_capture_actual_admission_v1' and admission['passed'] is True
            and admission['arm'] == arm and admission['AP'] == refs['AP'] and admission['MF'] == refs['MF']
            and admission['qualification'] == dict(numerical=False,finite=False,pilot_quality=False,
                training_quality=False,performance=False,fit=False,gain=False),
            'Actual source admission pins both arm products')
        job = Path(refs['C0']['path']).parent; active = job/'worker/candidate'; actives[arm] = str(active)
        require(str(job) == prep['jobs_root']+'/'+ap['job_label'] and mf['label'] == ap['job_label']
            and mf['gpus'] == list(range(6)) and mf['diagnostic_timing'] is True
            and refs['capture_closure']['path'] == str(active/'all-rank-first-local-capture-closure.json'),
            'Exact canonical successful job/manifest/capture locations')
        command = [v.replace('{output}',str(job/'worker')) for v in mf['command']]
        require(receipt['label'] == ap['job_label'] and receipt['exit_code'] == 0 and receipt['reason'] == 'completed'
            and receipt['gpus'] == list(range(6)) and receipt['command'] == command and 'resource_violation' not in receipt,
            'Actual exact command C0 success; no failed-job exemption')
        require(closure['passed'] is True and closure['arm'] == arm and closure['actual_productive_updates'] == 1
            and closure['target_original_example_index'] == 4 and closure['selected_rank'] == (4 if arm=='control' else 5)
            and closure['operand_components'] == 40 and closure['native_producer_payload_SHA_retained'] is True
            and closure['independent_payload_SHA'] is False
            and all(closure[k] is False for k in ('numerical_qualified','finite_qualified','fit_qualified',
                'performance_qualified','pilot_quality_qualified','complete_cycle_qualified'))
            and closure['operation_acceptance_threshold'] is None, 'Producer closure scope only')
        require(len(refs['capture_metadata']) == 6 and all(ref['path'] == str(active/f'rank{r}.first-local.json')
            for r,ref in enumerate(refs['capture_metadata'])), 'Six exact rank records before payload phase')
        records[arm] = [meta.read(ref) for ref in refs['capture_metadata']]
        require(records[arm][4 if arm=='control' else 5]['payload']['bytes'] == closure['payload_bytes'], 'Producer byte accounting')
        evidence[arm] = {k:refs[k] for k in ('AP','MF','C0','actual_source_admission','capture_closure','capture_metadata')}
    result = align(records, prep, actives); result['actual_evidence'] = evidence
    result['released_leases'] = permit['released_leases']
    return result

def payload_preflight(aligned):
    refs = aligned['producer_payload_refs']; files = []; identities = {}
    require(set(refs) == {'control','candidate'} and aligned['paired_component_count'] == 40
        and aligned['thresholds'] == dict(operation_acceptance=None, whole_gradient=None, significant_outlier=None)
        and aligned['qualification'] == HOLDS and aligned['same_input_reference_available'] is False,
        'Previously admitted forty-component metadata; no invented tolerance/reference')
    for arm in ('control','candidate'):
        ref = refs[arm]; path = Path(ref['path'])
        require(path.is_absolute() and path.resolve() == path and not path.is_symlink()
            and path.suffix == '.safetensors' and ref == aligned['selected_records'][arm]['payload'],
            'Exact canonical admitted operand payload path')
        st = path.stat(); require(0 < st.st_size == ref['bytes'] <= LIMITS['payload_single_bytes'], 'Payload stat cap before read')
        identities[arm] = identity(st); files.append((str(path), identity(st)[:2]))
    require(len({p for p,_ in files}) == len({i for _,i in files}) == 2
        and sum(r['bytes'] for r in refs.values()) <= LIMITS['payload_bytes_max'], 'Two physical files; bounded one-pass aggregate')
    return refs, identities

def arrays(aligned):
    refs, identities = payload_preflight(aligned)
    import numpy as np  # root-approved CPU payload phase only; no Torch/CUDA
    raws, headers, starts = {}, {}, {}; read_bytes = 0
    seen = set()
    for arm in ('control','candidate'):
        before = identity(Path(refs[arm]['path']).stat())
        require(before == identities[arm] and before[:2] not in seen, 'Preflight physical identity before each single read')
        raws[arm] = pinned(refs[arm], '.safetensors', LIMITS['payload_single_bytes']); read_bytes += len(raws[arm])
        require(identity(Path(refs[arm]['path']).stat()) == identities[arm], 'Physical identity remains after each read')
        seen.add(before[:2])
        headers[arm], starts[arm] = decode(raws[arm], aligned['selected_records'][arm])
    candidate_rows = {v['name']:v for v in aligned['selected_records']['candidate']['tensors']}
    rows = []
    for record in aligned['selected_records']['control']['tensors']:
        name = record['name']; other = candidate_rows[name]
        require(record['shape'] == other['shape'] and record['dtype'] == other['dtype'], 'Same named represented component')
        a = represented(np, raws['control'], headers['control'], starts['control'], name)
        b = represented(np, raws['candidate'], headers['candidate'], starts['candidate'], name)
        rows.append(dict(name=name, module=record['module'], component=record['component'],
            chunk_ordinal=record['chunk_ordinal'], source_phase=record['source_phase'], shape=record['shape'],
            control_capture_ordinal=record['capture_ordinal'], candidate_capture_ordinal=other['capture_ordinal'],
            **summarize(np,a,b)))
        del a,b
    finite = all(r[a][k] == 0 for r in rows for a in ('control','candidate')
                 for k in ('nan','positive_inf','negative_inf'))
    return dict(schema='sft31_first_local_array_diagnostic_v1', passed=True, arrays_inspected=True,
        payload_read_count=2, payload_bytes_read=read_bytes, independent_payload_SHA=True,
        physical_headers_verified=True, finite_captured_components=finite, paired_component_count=40,
        example_join=aligned['example_join'], qualification=HOLDS, thresholds=aligned['thresholds'],
        same_input_reference_available=False,
        scope='Original example4 reset/Adam1 first forward and immediate native G_B; cross-architecture differences are diagnostics, not a correctness verdict.',
        chronological_scope='Capture ordinals are source-local ordering witnesses, not GPU clock timestamps; base_output/Z native ordering and backward hook ordinals retained.',
        first_changed_control_capture_ordinal=next((r['control_capture_ordinal'] for r in rows
            if r['exact_equal_coordinates'] != math.prod(r['shape'])), None), rows=rows)

def main():
    parser = argparse.ArgumentParser(); parser.add_argument('--run',action='store_true')
    parser.add_argument('--permit',type=Path); parser.add_argument('--permit-sha256'); parser.add_argument('--output',type=Path)
    args = parser.parse_args()
    if not args.run:
        print('{"default_off":true,"payload_reads":0,"framework_imports":0}'); return
    require(os.sched_getaffinity(0) == {46} and os.environ.get('CUDA_VISIBLE_DEVICES') == ''
        and all(os.environ.get(k) == '1' for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS')),
        'CPU46/math1/empty CUDA before any actual metadata/payload access')
    resource.setrlimit(resource.RLIMIT_AS,(LIMITS['RAM_bytes'],)*2); signal.alarm(LIMITS['metadata_wall_seconds'])
    require(args.permit and args.permit.is_absolute() and hexsha(args.permit_sha256)
        and args.output and args.output.is_absolute() and args.output.resolve() == args.output
        and not args.output.exists() and not args.output.is_symlink(), 'Pinned root permit/create-only canonical output')
    began = time.monotonic(); meta = Metadata()
    permit = meta.read(dict(path=str(args.permit),bytes=args.permit.stat().st_size,sha256=args.permit_sha256))
    require(permit['schema'] == 'sft31_first_local_array_root_permit_v1' and permit['approved'] is True
        and permit['limits'] == LIMITS and permit['reader_sha256'] == hashlib.sha256(ENTRY.read_bytes()).hexdigest()
        and type(permit['payload_read_authorized']) is bool and permit['numerical_qualification_authorized'] is False,
        'Exact separate root cost/scope/reader permission before captures')
    review = meta.read(permit['independent_source_review']); prep = meta.read(permit['preparation']); cost = meta.read(permit['cost'])
    require(review['passed'] is True and review['reader_sha256'] == permit['reader_sha256'] and review['payload_bytes_read'] == 0
        and permit['preparation']['path'] == str(PREP) and prep['reader_sha256'] == permit['reader_sha256']
        and cost['approved'] is True and cost['limits'] == LIMITS
        and cost['payload_read_authorized'] == permit['payload_read_authorized'], 'Reviewed reader and exact phase cost before providers')
    if permit['payload_read_authorized']:
        aligned = meta.read(permit['metadata_alignment'])
        require(aligned['schema'] == 'sft31_first_local_pair_metadata_alignment_v1' and aligned['passed'] is True
            and aligned['metadata_alignment_passed'] is True and aligned['arrays_inspected'] is False
            and aligned['payload_bytes_read'] == 0 and aligned['independent_payload_SHA'] is False
            and aligned['reader_sha256'] == permit['reader_sha256'] and aligned['preparation'] == permit['preparation'],
            'Reuse already closed pinned metadata; no capture metadata reread')
        signal.alarm(LIMITS['array_wall_seconds']); result = arrays(aligned)
        result['metadata_alignment'] = permit['metadata_alignment']
    else:
        result = metadata_admission(permit,prep,meta)
    result.update(created_utc=datetime.now(timezone.utc).isoformat(), reader_sha256=permit['reader_sha256'],
        preparation=permit['preparation'], permit=dict(path=str(args.permit),bytes=args.permit.stat().st_size,sha256=args.permit_sha256),
        metadata_bytes_read=meta.bytes, elapsed_seconds=time.monotonic()-began,
        peak_RSS_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    encoded = (json.dumps(result,indent=2,allow_nan=False,default=lambda value:int(value))+'\n').encode()
    require(len(encoded) <= LIMITS['output_bytes'], 'Bounded compact diagnostic output')
    with args.output.open('xb') as handle: handle.write(encoded)
    signal.alarm(0); print(json.dumps({k:result[k] for k in ('passed','payload_bytes_read','qualification')}))

if __name__ == '__main__': main()
