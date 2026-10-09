"""Default-off stdlib source attribution of the sealed pointer-path profile.

Kernel timing is diagnostic. Missing and ambiguous correlations remain visible;
module inputs do not establish an internal operator's dtype or PCIe traffic.
"""
import argparse
import ast
from collections import defaultdict
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import re
import resource
import threading
import time

HERE = Path(__file__).resolve().parent
TARGETS = {'aten::mul', 'aten::pow', 'aten::copy_', 'aten::_to_copy',
           'aten::clone', 'aten::contiguous'}
COVERAGE = .95


def require(value, message):
    if not value:
        raise ValueError(message)


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1 << 20), b''):
            digest.update(block)
    return digest.hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def argument(command, name):
    flag = '--' + name
    found = [(i, value) for i, value in enumerate(command)
             if value == flag or value.startswith(flag + '=')]
    require(len(found) == 1, 'Missing or duplicate argument: ' + flag)
    index, value = found[0]
    return value[len(flag) + 1:] if value.startswith(flag + '=') else command[index + 1]


def trace_events(path):
    """Stream the Chrome traceEvents array, with a bounded incomplete record."""
    decoder = json.JSONDecoder()
    with Path(path).open() as stream:
        buffer = ''
        while True:
            block = stream.read(1 << 20)
            require(block, 'Missing Chrome traceEvents array')
            buffer += block
            match = re.search(r'"traceEvents"\s*:\s*\[', buffer)
            if match:
                buffer = buffer[match.end():]
                break
            require(len(buffer) <= 8 << 20, 'Chrome trace header exceeds bound')
        while True:
            buffer = buffer.lstrip()
            if buffer.startswith(']'):
                return
            if buffer.startswith(','):
                buffer = buffer[1:].lstrip()
            try:
                event, end = decoder.raw_decode(buffer)
            except json.JSONDecodeError:
                block = stream.read(1 << 20)
                require(block, 'Incomplete Chrome trace event')
                buffer += block
                require(len(buffer) <= 16 << 20, 'Chrome trace event exceeds bound')
                continue
            require(isinstance(event, dict), 'Chrome event is not an object')
            yield event
            buffer = buffer[end:]


def intervals_union(intervals):
    result, begin, end = 0., None, None
    for left, right in sorted(intervals):
        if begin is None:
            begin, end = left, right
        elif left > end:
            result += end - begin
            begin, end = left, right
        else:
            end = max(end, right)
    return result + (end - begin if begin is not None else 0.)


def python_frame_bindings(source_paths):
    """Map exact profiler namespaces/definition lines to unique pinned files."""
    candidates = defaultdict(list)
    for path in source_paths:
        path = Path(path)
        text = path.read_text()
        require(len(text) <= 2 << 20, 'Pinned Python source exceeds bound')
        tree = ast.parse(text)
        definitions = set()
        for node in ast.walk(tree):
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                line = min([node.lineno] + [item.lineno for item in node.decorator_list])
                definitions.add((line, node.name))
            elif isinstance(node, ast.Lambda):
                definitions.add((node.lineno, '<lambda>'))
        aliases = {str(path)}
        if '/site-packages/' in str(path):
            aliases.add(str(path).split('/site-packages/', 1)[1])
        else:
            aliases.add(path.name)
        for alias in aliases:
            for line, function in definitions:
                name = f'{alias}({line}): {function}'
                binding = {'path': str(path), 'definition_line': line, 'function': function}
                if binding not in candidates[name]:
                    candidates[name].append(binding)
    return {name: values[0] for name, values in candidates.items() if len(values) == 1}


def compact_trace(events, source_paths=()):
    cpu, gpu = [], []
    bindings = python_frame_bindings(source_paths)
    for row in events:
        if row.get('ph') != 'X':
            continue
        category = set(row.get('cat', '').split(','))
        pinned_python = ('python_function' in category and row.get('name') in bindings)
        if not pinned_python and not category.intersection({'cpu_op', 'user_annotation', 'kernel', 'gpu_memcpy', 'gpu_memset'}):
            continue
        start, duration = row['ts'], row['dur']
        require(math.isfinite(start) and math.isfinite(duration) and duration >= 0, 'Invalid trace interval')
        args = row.get('args', {})
        small = {'name': row['name'], 'cat': row.get('cat', ''), 'pid': row['pid'],
            'thread': row['tid'], 'start_us': start, 'end_us': start + duration,
            'duration_us': duration, 'external_id': args.get('External id'),
            'sequence_nr': args.get('Sequence number'), 'fwd_thread': args.get('Fwd thread id'),
            'input_shapes': args.get('Input Dims'), 'input_types': args.get('Input type'),
            'input_strides': args.get('Input Strides')}
        if category.intersection({'kernel', 'gpu_memcpy', 'gpu_memset'}):
            small.update(device=args.get('device'), stream=args.get('stream'),
                         reported_bytes=args.get('bytes', args.get('Bytes')))
            gpu.append(small)
        else:
            if pinned_python:
                small['pinned_python_source'] = bindings[row['name']]
            cpu.append(small)
    return cpu, gpu


def attribution(cpu, gpu, companion, source_paths):
    require(companion['tensor_values_captured'] == companion['tensor_references_retained_by_observer'] == 0,
            'Observer retained values or tensors')
    calls = companion['module_calls']
    require(len(calls) <= 4096 and [row['ordinal'] for row in calls] == list(range(len(calls))),
            'Invalid bounded module registry')
    module_metadata = defaultdict(list)
    for call in calls:
        require(call['label'].startswith('E2B/module/') and type(call['grad_enabled']) is bool,
                'Invalid module label/grad metadata')
        for value in call['input_metadata']:
            require(all(type(n) is int for n in value['shape'] + value['stride'])
                    and isinstance(value['dtype'], str) and isinstance(value['device'], str),
                    'Module metadata is not scalar shape/stride/dtype/device')
        metadata = {'input_metadata': call['input_metadata'], 'grad_enabled': call['grad_enabled']}
        if metadata not in module_metadata[call['label']]:
            module_metadata[call['label']].append(metadata)
    cpu_by_id, event_by_id, forward = defaultdict(list), defaultdict(list), defaultdict(list)
    python_by_name_thread = defaultdict(list)
    for row in cpu:
        if row['external_id'] is not None:
            cpu_by_id[row['external_id']].append(row)
        if 'pinned_python_source' in row:
            python_by_name_thread[(row['name'], row['pid'], row['thread'])].append(row)
    events = companion['target_events']
    require(len(events) <= 100000, 'Target-event registry exceeds bound')
    for event in events:
        event_by_id[event['id']].append(event)
        if event['name'] in TARGETS and event['sequence_nr'] >= 0:
            forward[(event['name'], event['sequence_nr'], event['thread'])].append(event)
    # FunctionEvent may use logical threads while Chrome uses OS thread IDs.
    # Event-local External ID/name/sequence/shapes identify the exact OS record.
    # Logical thread IDs can be reused; the global map is diagnostic only.
    thread_pairs, fwd_pairs = defaultdict(set), defaultdict(set)
    for event in events:
        candidates = cpu_by_id[event['id']]
        if (len(candidates) == 1 and candidates[0]['name'] == event['name']
                and (candidates[0]['sequence_nr'] is None or candidates[0]['sequence_nr'] == event['sequence_nr'])):
            thread_pairs[event['thread']].add((candidates[0]['pid'], candidates[0]['thread']))
            if candidates[0]['fwd_thread'] is not None:
                fwd_pairs[event['fwd_thread']].add(candidates[0]['fwd_thread'])

    def matched(event):
        candidates = cpu_by_id[event['id']]
        return (len(candidates) == 1 and candidates[0]['name'] == event['name']
                and (candidates[0]['sequence_nr'] is None or candidates[0]['sequence_nr'] == event['sequence_nr'])
                and (candidates[0]['fwd_thread'] is None or fwd_pairs[event['fwd_thread']] == {candidates[0]['fwd_thread']})
                and (candidates[0]['input_shapes'] is None or candidates[0]['input_shapes'] == event['input_shapes']))

    def scopes_valid(event):
        child = cpu_by_id[event['id']][0]
        for ancestor in event['CPU_ancestors']:
            if not ancestor['name'].startswith(('E2B/module/', 'SFT/', 'MulBackward', 'PowBackward')):
                continue
            parents = cpu_by_id[ancestor['id']]
            if (len(parents) != 1 or parents[0]['name'] != ancestor['name']
                    or parents[0]['thread'] != child['thread'] or parents[0]['pid'] != child['pid']
                    or parents[0]['start_us'] > child['start_us'] or parents[0]['end_us'] < child['end_us']):
                return False
        return True

    def source(event):
        modules = [row['name'] for row in event['CPU_ancestors'] if row['name'].startswith('E2B/module/')]
        label = modules[0] if modules else None
        child = cpu_by_id[event['id']][0]
        stack, bindings = [], []
        frames = [row['name'] for row in event['CPU_ancestors']]
        for frame in frames + event['stack']:
            if not isinstance(frame, str):
                continue
            candidates = [row for row in python_by_name_thread[(frame, child['pid'], child['thread'])]
                          if row['start_us'] <= child['start_us'] and row['end_us'] >= child['end_us']]
            if len(candidates) != 1:
                continue
            binding = candidates[0]['pinned_python_source']
            canonical = f"{binding['path']}({binding['definition_line']}): {binding['function']}"
            if canonical not in stack:
                stack.append(canonical)
                bindings.append({'recorded_frame': frame, **binding,
                    'same_OS_process_thread_containment': True})
        ancestors = [row['name'] for row in event['CPU_ancestors']]
        phase = ('checkpoint_replay_forward' if label and any(name.startswith(('MulBackward', 'PowBackward')) for name in ancestors) else
                 'forward' if label or 'SFT/forward' in ancestors else 'backward' if 'SFT/backward' in ancestors else 'outside_named_phase')
        return {'module_label': label, 'module_class': label.rsplit('/', 1)[-1] if label else None,
                'pinned_source_stack': stack, 'pinned_source_frame_bindings': bindings, 'source_phase': phase,
                'module_input_metadata_variants': module_metadata.get(label, [])}

    def provenance(event):
        ancestors = event['CPU_ancestors']
        backward = next((row for row in ancestors if row['name'].startswith(('MulBackward', 'PowBackward'))), None)
        origin, route = event, 'direct_CPU_ancestry_or_pinned_stack'
        # Module scopes wrap actual forward invocations. A nearer module inside
        # an enclosing backward node is checkpoint replay, not that node's VJP.
        nearest_module = next((i for i, row in enumerate(ancestors)
                               if row['name'].startswith('E2B/module/')), None)
        backward_index = ancestors.index(backward) if backward else None
        direct_module = nearest_module is not None and (backward_index is None or nearest_module < backward_index)
        if direct_module:
            route = 'direct_verified_forward_module_scope'
        elif backward:
            parents = event_by_id[backward['id']]
            if len(parents) != 1 or not matched(parents[0]):
                return None, 'ambiguous_or_missing_backward_FunctionEvent'
            parent = parents[0]
            expected = 'aten::mul' if backward['name'].startswith('MulBackward') else 'aten::pow'
            candidates = forward[(expected, parent['sequence_nr'], parent['fwd_thread'])]
            if len(candidates) != 1 or not matched(candidates[0]):
                return None, 'ambiguous_or_missing_forward_sequence_thread'
            origin = candidates[0]
            route = 'backward_sequence_and_forward_thread'
        if not scopes_valid(event) or not scopes_valid(origin):
            return None, 'recorded_source_scope_not_unique_same_thread_containment'
        result = source(origin)
        result['origin_source_phase'] = result['source_phase']
        if route == 'backward_sequence_and_forward_thread':
            result['source_phase'] = 'backward'
        if not result['module_label'] and not result['pinned_source_stack']:
            return None, 'no_recorded_module_or_pinned_source'
        if result['module_label'] and not result['module_input_metadata_variants']:
            return None, 'module_scope_missing_registry_metadata'
        if not isinstance(event['input_shapes'], list) or not event['input_shapes']:
            return None, 'operator_input_shapes_missing'
        result.update(route=route, origin_FunctionEvent_id=origin['id'],
            target_FunctionEvent_id=event['id'], operator_input_shapes=event['input_shapes'],
            operator_input_types=cpu_by_id[event['id']][0]['input_types'],
            operator_input_strides=cpu_by_id[event['id']][0]['input_strides'],
            operator_dtype='Raw Chrome Input type strings; module inputs remain separate',
            target_CPU_ancestors=event['CPU_ancestors'],
            backward_node=backward['name'] if backward else None)
        return result, None

    groups, unresolved, unknown, copies = {}, [], [], defaultdict(list)
    target_us = proven_us = unknown_us = 0.
    external_ambiguous = []
    for kernel in gpu:
        if kernel['cat'] != 'kernel':
            copies[kernel['cat'] + '/' + kernel['name']].append(kernel)
            continue
        candidates = cpu_by_id[kernel['external_id']]
        if len(candidates) != 1:
            target_possible = any(row['name'] in TARGETS for row in candidates)
            if target_possible:
                target_us += kernel['duration_us']
                unresolved.append({'kernel': kernel, 'reason': 'ambiguous_CPU_External_id',
                                   'candidate_CPU_names': [row['name'] for row in candidates]})
            else:
                unknown_us += kernel['duration_us']
                unknown.append(kernel)
            if candidates:
                external_ambiguous.append({'external_id': kernel['external_id'],
                    'candidate_CPU_names': [row['name'] for row in candidates], 'target_possible': target_possible})
            continue
        operation = candidates[0]
        if operation['name'] not in TARGETS:
            continue
        target_us += kernel['duration_us']
        matches = event_by_id[operation['external_id']]
        if len(matches) != 1 or not matched(matches[0]):
            proof, reason = None, 'ambiguous_or_missing_companion_FunctionEvent'
        else:
            proof, reason = provenance(matches[0])
        if proof is None:
            unresolved.append({'kernel': kernel, 'CPU_operation': operation, 'reason': reason})
            continue
        proven_us += kernel['duration_us']
        key = json.dumps({key: proof[key] for key in ('module_label', 'module_class', 'source_phase',
            'operator_input_shapes', 'operator_input_types', 'operator_input_strides', 'operator_dtype',
            'module_input_metadata_variants', 'pinned_source_stack', 'backward_node', 'route')}, sort_keys=True)
        key = operation['name'] + '/' + key
        if key not in groups:
            groups[key] = {'CPU_operation': operation['name'], **proof,
                'kernel_count': 0, 'kernel_sum_us': 0., 'kernels': [], 'CPU_operation_ids': []}
        group = groups[key]
        group['kernel_count'] += 1; group['kernel_sum_us'] += kernel['duration_us']
        group['kernels'].append(kernel)
        if operation['external_id'] not in group['CPU_operation_ids']:
            group['CPU_operation_ids'].append(operation['external_id'])
    known_coverage = proven_us / target_us if target_us else 0.
    conservative = proven_us / (target_us + unknown_us) if target_us + unknown_us else 0.
    kernel_intervals = [(row['start_us'], row['end_us']) for row in gpu if row['cat'] == 'kernel']
    all_intervals = [(row['start_us'], row['end_us']) for row in gpu]
    frame = max((right for _, right in all_intervals), default=0) - min((left for left, _ in all_intervals), default=0)
    for group in groups.values():
        group['kernel_union_us'] = intervals_union([(row['start_us'], row['end_us']) for row in group['kernels']])
        group['CPU_operation_count'] = len(group['CPU_operation_ids'])
    return {'coverage': {'threshold': COVERAGE, 'known_target_kernel_sum_us': target_us,
        'proven_target_kernel_sum_us': proven_us, 'known_target_provenance_fraction': known_coverage,
        'unmapped_or_ambiguous_unknown_kernel_sum_us': unknown_us,
        'conservative_fraction_with_all_unknown_kernel_time': conservative,
        'gate_passed': target_us > 0 and known_coverage >= COVERAGE and conservative >= COVERAGE,
        'rule': 'At least95% by unique target kernel duration; all unclassified external-ID kernel time is conservatively added to the denominator'},
        'groups': sorted(groups.values(), key=lambda row: row['kernel_sum_us'], reverse=True),
        'unresolved_target_kernels': unresolved, 'unknown_external_ID_kernels': unknown,
        'ambiguous_external_IDs': external_ambiguous,
        'thread_identity': {'FunctionEvent_logical_to_Chrome_pid_tid': {str(key): sorted(values) for key, values in thread_pairs.items()},
            'FunctionEvent_forward_to_Chrome_forward_threads': {str(key): sorted(values) for key, values in fwd_pairs.items()},
            'ambiguous_logical_threads': [key for key, values in thread_pairs.items() if len(values) != 1],
            'ambiguous_forward_threads': [key for key, values in fwd_pairs.items() if len(values) != 1],
            'rule': 'Event-local unique CPU External ID/name/sequence/shapes bind OS records; logical-to-OS reuse is reported and does not override exact event identity. Forward sequence/thread matches and same-OS ancestor containment remain required.'},
        'device_time': {'kernel_union_us': intervals_union(kernel_intervals),
            'all_device_activity_union_us': intervals_union(all_intervals), 'device_frame_us': frame,
            'raw_kernel_sum_us': math.fsum(row['duration_us'] for row in gpu if row['cat'] == 'kernel'),
            'GPU_kernel_count': len(kernel_intervals), 'diagnostic_only': True},
        'memory_copy_and_memset': {name: {'events': len(rows),
            'duration_sum_us': math.fsum(row['duration_us'] for row in rows),
            'duration_union_us': intervals_union([(row['start_us'], row['end_us']) for row in rows]),
            'reported_bytes': [row['reported_bytes'] for row in rows],
            'scope': 'CUDA activity category/direction only; no PCIe wire bandwidth inference'} for name, rows in copies.items()},
        'module_registry': {'calls': len(calls), 'labels': len(module_metadata),
            'labels_with_multiple_metadata_variants': {name: rows for name, rows in module_metadata.items() if len(rows) > 1}},
        'limits': ['Input dtype belongs to the recorded module call, not necessarily the internal mul/pow/copy operator.',
            'A nearer recorded forward module inside an outer backward node establishes checkpoint replay; actual VJP children use unique sequence/thread links.',
            'A PowBackward name alone establishes no module or normalization ownership.',
            'Kernel sums and overlapping module scopes are not whole-step time. Profiled timing is diagnostic only.']}


def admission(path, preparation, exploratory):
    path = Path(path)
    job, launch, receipt = [read(path / name) for name in ('job.json', 'launch.json', 'receipt.json')]
    require(sha(path / 'job.json') == launch['job_sha256'], 'Job changed after dispatch')
    require(job['source_sha256'] == launch['source_sha256'], 'Launched source closure differs')
    for name, digest in job['source_sha256'].items():
        require(sha(path / 'sources' / digest) == digest, 'Archived source differs: ' + name)
    command = job['command']
    entry = str(HERE / 'e2b_pointer_profile_resume_20261008.py')
    require(command.count(entry) == 1 and argument(command, 'output') == '{output}',
            'Wrong profiling entry or output placeholder')
    actual = [value.replace('{output}', str(path / 'worker')) for value in command]
    require(actual == launch['command'] == receipt['command'], 'Actual profile argv differs')
    require(job['gpus'] == launch['gpus'] == receipt['gpus'] == list(range(6)), 'Exclusive six-board dispatch required')
    require(receipt['exit_code'] == 0 and receipt['reason'] == 'completed'
            and receipt['timed_out'] is False and not receipt.get('resource_violation'),
            'Only a completed source/semantic diagnostic can be inspected for attribution')
    within_budget = 0 < receipt['wall_seconds'] <= job['timeout_seconds']
    require(within_budget or exploratory, 'STRICT_BUDGET_REJECTED: completed receipt exceeds the frozen wall bound')
    plan_path = argument(command, 'plan')
    digest = job['source_sha256'][plan_path]
    plan = read(path / 'sources' / digest)
    require(plan['dispatch_admitted'] is True, 'Profile was preparation-only')
    for key, value in preparation.items():
        if key not in ('dispatch_admitted', 'source_sha256'):
            require(plan[key] == value, 'Frozen profiling contract differs: ' + key)
    require(all(plan['source_sha256'].get(name) == value for name, value in preparation['source_sha256'].items()),
            'Original profiling source pins differ')
    require(job['source_sha256'] == dict(plan['source_sha256'], **{plan_path: digest}), 'Job/admitted source closure differs')
    require(job['diagnostic_timing'] is True and launch['uuids'] == plan['uuids']
            and argument(command, 'nproc-per-node') == '6' and command.count('--run') == 1,
            'Wrong device ordering or non-diagnostic/default-off scope')
    for key in ('cpu_threads', 'worker_threads', 'max_ram_gib', 'timeout_seconds', 'max_gpu_memory_mib'):
        require(job[key] == preparation['resources'][key], 'Declared profile resources differ: ' + key)
    source = (path / 'sources' / job['source_sha256'][plan['sft_worker']]).read_text()
    fork = source
    for patch in plan['instrumentation_patches']:
        require(fork.count(patch['old']) == 1, 'Profile source seam is not unique')
        fork = fork.replace(patch['old'], patch['new'], 1)
    require(hashlib.sha256(fork.encode()).hexdigest() == plan['executed_source_fork_sha256'],
            'Actual instrumentation source-fork hash differs')
    result = read(path / 'worker/result.json')
    reference_path = Path(plan['repeatability']['reference_job'])
    anchor = plan['admission_anchor']
    require(job['source_sha256'][anchor['path']] == anchor['sha256'], 'Qualified reference anchor differs')
    anchor_result = read(path / 'sources' / anchor['sha256'])
    require(anchor_result['status'] == anchor['status_required']
            and anchor_result['candidate'] == str(reference_path)
            and sha(reference_path / 'worker/result.json') == anchor_result['evidence_sha256'][str(reference_path / 'worker/result.json')],
            'Retained same-implementation reference result differs from qualified anchor')
    reference = read(reference_path / 'worker/result.json')
    reference_receipt = read(reference_path / 'receipt.json')
    require(reference_receipt['exit_code'] == 0 and reference_receipt['reason'] == 'completed'
            and not reference_receipt.get('timed_out') and not reference_receipt.get('resource_violation'),
            'Reference trajectory is incomplete')
    identity = ('model', 'precision', 'world_size', 'lora_rank', 'lora_alpha',
        'model_config_sha256', 'checkpoint_header_sha256', 'checkpoint_bytes', 'huggingface_revision',
        'torch', 'transformers', 'uuids', 'inputs_sha256', 'input_helper_sha256', 'assignment',
        'attention', 'softmax', 'checkpoint_cache', 'activation_storage', 'source_sha256')
    require(all(result[key] == reference[key] for key in identity)
            and result['world_size'] == 6 and result['diagnostic_timing'] is True
            and result['campaign_mutations'] == 0, 'Model/math/input/runtime identity differs from selected pointer path')
    require([row['rank'] for row in result['per_rank']] == list(range(6)), 'Original result rank coverage differs')
    original_argv = [str(path / 'worker') if value == '{output}' else value for value in plan['sft_arguments']]
    expected = {'model': 'e2b', 'attention': 'eager', 'softmax': 'window_pointer_av_4090',
                'assignment': 'original', 'activation-storage': 'gpu',
                'checkpoint-cache': 'mlp_window_capacity', 'repeats': '1',
                'profile-rank': '2', 'profile-repetition': '1'}
    require(all(argument(original_argv, key) == value for key, value in expected.items())
            and '--profile' in original_argv and '--profile-shapes' in original_argv
            and '--quality-inputs' not in original_argv, 'Original workload/profiler scope differs')
    witnesses, repeated = [], []
    row_keys = ('repetition', 'warmup', 'global_loss_contribution', 'gradient_sha256', 'adapter_grad_norm',
        'optimizer_step', 'nonzero_lora_a_gradient_count', 'input_tokens', 'target_tokens', 'batch_index',
        'batch_sha256', 'global_input_tokens', 'global_target_tokens')
    for rank, observed in enumerate(result['per_rank']):
        original = reference['per_rank'][rank]
        require(observed['initial_adapter_sha256'] == original['initial_adapter_sha256']
                and observed['parameter_names'] == original['parameter_names'] and len(observed['rows']) == 2,
                'Original same-rank initial adapter/parameter/schedule differs')
        for repetition, (row, control) in enumerate(zip(observed['rows'], original['rows'][:2])):
            require(all(row[key] == control[key] for key in row_keys)
                    and row['repetition'] == repetition and row['profiled'] == (rank == 2 and repetition == 1)
                    and math.isfinite(row['adapter_grad_norm']) and row['adapter_grad_norm'] > 0,
                    'Warmup/update1 loss, exact gradients, finite guards or batch identity differ')
        fork_witness = read(path / f'worker/profile-source-runtime-rank{rank}.json')
        pointer_witness = read(path / f'worker/pointer-product-runtime-rank{rank}.json')
        require(fork_witness['schema'] == 'e2b_pointer_source_profile_runtime_v1'
                and fork_witness['rank'] == rank and fork_witness['completed'] is True
                and fork_witness['plan_sha256'] == digest
                and fork_witness['entry_source_sha256'] == job['source_sha256'][entry]
                and fork_witness['original_SFT_source_sha256'] == job['source_sha256'][plan['sft_worker']]
                and fork_witness['executed_source_fork_sha256'] == plan['executed_source_fork_sha256']
                and fork_witness['arm'] == 'pointer' and fork_witness['profile_rank'] == 2
                and fork_witness['profile_repetition'] == 1 and fork_witness['record_shapes'] is True
                and fork_witness['with_stack'] is True
                and fork_witness['backward_hooks'] == fork_witness['observer_tensor_clones'] == 0,
                'Missing exact instrumentation/runtime completion witness')
        require(pointer_witness['rank'] == rank and pointer_witness['arm'] == 'pointer'
                and pointer_witness['completed'] is True and pointer_witness['plan_sha256'] == digest
                and pointer_witness['actual_original_SFT_argv'] == original_argv
                and pointer_witness['backward'] == 'Original dense pointer-AV backward'
                and (pointer_witness['QK_calls'] > 0 and pointer_witness['dP_calls'] > 0 if rank in (2, 3, 4)
                     else pointer_witness['QK_calls'] == pointer_witness['dP_calls'] == 0),
                'Actual selected pointer-product coverage/argv/backward differs')
        witnesses.append({'profile': fork_witness, 'pointer': pointer_witness})
        repeated.append({'rank': rank, 'warmup_and_update1_loss_gradients_exact': True,
                         'profiled_rows': [row['profiled'] for row in observed['rows']],
                         'profiled_peak_allocated_bytes': observed['rows'][1]['peak_allocated_bytes'],
                         'profiled_peak_reserved_bytes': observed['rows'][1]['peak_reserved_bytes']})
    return {'path': path, 'job': job, 'launch': launch, 'receipt': receipt, 'plan': plan,
        'within_declared_budget': within_budget, 'runtime_witnesses': witnesses,
        'same_implementation_repeatability': repeated, 'reference': reference_path}


def failed_metadata(path):
    path = Path(path)
    job, launch, receipt = [read(path / name) for name in ('job.json', 'launch.json', 'receipt.json')]
    require(sha(path / 'job.json') == launch['job_sha256'], 'Retained failed job changed')
    return {'schema': 'e2b_pointer_profile_failed_metadata_v1', 'status': 'FAILED_DIAGNOSTIC_METADATA_ONLY',
        'receipt': receipt, 'declared_timeout_seconds': job['timeout_seconds'],
        'within_declared_budget': 0 < receipt['wall_seconds'] <= job['timeout_seconds'],
        'files': {str(row): row.stat().st_size for row in (path / 'worker').glob('*') if row.is_file()},
        'source_attribution_performed': False, 'automatic_promotion': False,
        'limits': ['No retained failed or incomplete trace is admitted as performance, quality, bandwidth or hardware-limit evidence.']}


def analyze(path, reader_plan, exploratory):
    require(reader_plan['reader_sha256'] == sha(Path(__file__)), 'Reader source differs from prespecification')
    require(reader_plan['coverage_threshold'] == COVERAGE, 'Prospective95% coverage gate changed')
    preparation_path = Path(reader_plan['profile_preparation_plan'])
    require(sha(preparation_path) == reader_plan['profile_preparation_plan_sha256'], 'Profile preparation differs')
    if exploratory:
        require(str(Path(path).resolve()) == reader_plan['exploratory_overrun_job']
                and sha(Path(path) / 'receipt.json') == reader_plan['exploratory_overrun_receipt_sha256'],
                'Exploratory overrun mode is limited to the explicitly retained job/receipt')
    item = admission(path, read(preparation_path), exploratory)
    trace = item['path'] / 'worker/rank2.trace.json'
    companion = item['path'] / 'worker/rank2.source-attribution.json'
    source_paths = [name for name in item['plan']['source_sha256'] if name.endswith('.py')
                    and '/torch/' not in name and name != str(HERE / 'e2b_pointer_profile_resume_20261008.py')]
    for source_path in source_paths:
        require(sha(source_path) == item['plan']['source_sha256'][source_path], 'Pinned source for Python namespace binding differs')
    cpu, gpu = compact_trace(trace_events(trace), source_paths)
    require(cpu and gpu and all(row['device'] == 2 for row in gpu), 'Only captured GPU2 device activities are expected')
    result = attribution(cpu, gpu, read(companion), source_paths)
    result.update(schema='e2b_pointer_profile_readout_resume_20261008_v2',
        created_utc=datetime.now(timezone.utc).isoformat(),
        status=('EXPLORATORY_SOURCE_ATTRIBUTION_DECLARED_PROFILE_BUDGET_FAILED' if not item['within_declared_budget'] else
                'DIAGNOSTIC_SOURCE_ATTRIBUTION_COMPLETE' if result['coverage']['gate_passed'] else 'DIAGNOSTIC_SOURCE_ATTRIBUTION_INCOMPLETE'),
        declared_profile_budget={'timeout_seconds': item['job']['timeout_seconds'],
            'receipt_wall_seconds': item['receipt']['wall_seconds'], 'gate_passed': item['within_declared_budget'],
            'overrun_seconds': max(0., item['receipt']['wall_seconds'] - item['job']['timeout_seconds']),
            'original_gate_overridden': False},
        exploratory_mode=exploratory, automatic_promotion=False, admitted_performance_evidence=False,
        admitted_quality_evidence=False, runtime_witnesses=item['runtime_witnesses'],
        same_implementation_repeatability=item['same_implementation_repeatability'],
        source_snapshot_count=len(item['job']['source_sha256']),
        trace_events_retained={'CPU': len(cpu), 'GPU': len(gpu), 'pinned_python_function_events_retained': sum('pinned_python_source' in row for row in cpu)},
        original_state_export_scope='Original --trajectory may export per-rank adapter/Adam state. No assumption of absent export is used.',
        evidence_sha256={str(row): sha(row) for row in [Path(__file__), preparation_path,
            item['path'] / 'job.json', item['path'] / 'launch.json', item['path'] / 'receipt.json',
            item['path'] / 'worker/result.json', trace, companion, item['reference'] / 'worker/result.json']})
    result['limits'] += ['Only source/shape/cost hypotheses for the next bounded operation screen are supported.',
        'Strict profile wall-budget rejection remains failed even though the queue receipt says completed.',
        'Input-shape tracing can affect tensor lifetimes and copies; no whole-training throughput, energy or hardware-limit inference.']
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--plan', type=Path)
    parser.add_argument('--job', type=Path)
    parser.add_argument('--output', type=Path)
    parser.add_argument('--run', action='store_true')
    parser.add_argument('--exploratory-overrun', action='store_true')
    parser.add_argument('--failed-metadata-only', action='store_true')
    args = parser.parse_args()
    if not args.run:
        print(json.dumps({'status': 'prepared_only', 'Torch_imports': 0, 'GPU_calls': 0,
                          'models_loaded': 0, 'automatic_promotion': False}))
        return
    require(args.plan and args.job and args.output, 'Declare sealed reader plan, profile job and exclusive output')
    require(not (args.exploratory_overrun and args.failed_metadata_only), 'Choose one explicit diagnostic mode')
    os.environ['CUDA_VISIBLE_DEVICES'] = ''
    os.sched_setaffinity(0, {42, 43})
    began, stop = time.monotonic(), threading.Event()
    def guard():
        while not stop.wait(.1):
            if time.monotonic() - began > 110 or resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024 > 2 * 1024**3:
                os._exit(86)
    watcher = threading.Thread(target=guard, daemon=True); watcher.start()
    result = failed_metadata(args.job) if args.failed_metadata_only else analyze(args.job, read(args.plan), args.exploratory_overrun)
    stop.set(); watcher.join(timeout=1)
    result['reader_plan_sha256'] = sha(args.plan)
    result['CPU_resources'] = {'affinity': sorted(os.sched_getaffinity(0)),
        'wall_seconds': time.monotonic() - began, 'peak_RSS_bytes': resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024,
        'RAM_cap_GiB': 2, 'worker_timeout_seconds': 110, 'Torch_imports': 0, 'GPU_calls': 0, 'models_loaded': 0}
    with args.output.open('x') as stream:
        json.dump(result, stream, indent=2, allow_nan=False); stream.write('\n')
    print(json.dumps({'status': result['status'], 'output': str(args.output), 'CPU_resources': result['CPU_resources']}))


if __name__ == '__main__':
    main()
