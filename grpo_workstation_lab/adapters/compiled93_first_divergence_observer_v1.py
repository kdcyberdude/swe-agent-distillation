"""Opt-in row observation after unchanged generated Inductor kernel calls.

CUDA graph capture adds row-copy nodes; original kernels, inputs, fusion and
physical M are preserved. Actual replay rows are read only for one armed target.
"""
import ast
import json
import os
from pathlib import Path
import re
import sys

import actor93_eager_head_observer_v1 as ownership

ROOT, LAB = ownership.ROOT, ownership.LAB
_CONTEXT = None
_CAPTURE_SCOPE = False
_WEIGHTS = {}
_PLANS = {}
_PENDING = {}
_COPIES = {}
_CAPTURE_BYTES = 0
_CONFIG = None
_CONFIG_SHA = None
_TORCH = None


def generated_plan(path):
    """Parse generated source; no cache code execution or graph reconstruction."""
    path = Path(path)
    source = path.read_text()
    tree = ast.parse(source)
    pointer_roles = {}
    for node in ast.walk(tree):
        if not (isinstance(node, ast.Assign) and isinstance(node.value, ast.Call)
                and isinstance(node.value.func, ast.Attribute) and node.value.func.attr == 'triton'
                and len(node.value.args) > 1 and isinstance(node.value.args[1], ast.Constant)
                and isinstance(node.value.args[1].value, str)):
            continue
        kernel_tree = ast.parse(node.value.args[1].value)
        functions = [n for n in ast.walk(kernel_tree) if isinstance(n, ast.FunctionDef)]
        for function in functions:
            names = [argument.arg for argument in function.args.args]
            writes = set()
            for call in ast.walk(function):
                if isinstance(call, ast.Call) and isinstance(call.func, ast.Attribute) and call.func.attr == 'store':
                    writes.update(n.id for n in ast.walk(call.args[0]) if isinstance(n, ast.Name) and n.id in names)
            pointer_roles[function.name] = [(name, name in writes) for name in names]
    operations = {}
    for function in ast.walk(tree):
        if not isinstance(function, ast.FunctionDef) or function.name != 'call':
            continue
        for statement in ast.walk(function):
            call = statement.value if isinstance(statement, (ast.Assign, ast.Expr)) else None
            if not isinstance(call, ast.Call):
                continue
            name = ast.unparse(call.func)
            if '_C.marlin_gemm.' in name:
                ownership.require(isinstance(statement, ast.Assign) and isinstance(statement.targets[0], ast.Name),
                    'Native Marlin generated assignment changed')
                operations[statement.lineno] = {'family': 'marlin',
                    'input': ast.unparse(call.args[0]), 'packed': ast.unparse(call.args[2]),
                    'output': statement.targets[0].id, 'expression': ast.unparse(call)}
            elif name.endswith('.run') and name[:-4] in pointer_roles:
                roles = pointer_roles[name[:-4]]
                operations[statement.lineno] = {'family': 'triton', 'kernel': name[:-4],
                    'pointers': [{'variable': argument.id, 'pointer_role': role, 'written': written}
                        for argument, (role, written) in zip(call.args, roles) if isinstance(argument, ast.Name)],
                    'expression': ast.unparse(call)}
    return {'source_sha256': ownership.sha(path), 'operations': operations}


def weight_names(frame, operation):
    candidates = [operation['packed']] if operation['family'] == 'marlin' else [p['variable'] for p in operation['pointers']]
    names = []
    for name in candidates:
        value = frame.f_locals.get(name)
        if isinstance(value, _TORCH.Tensor):
            names.extend(_WEIGHTS.get(value.data_ptr(), ()))
    return sorted(set(names))


def make_copy(frame, operation, variable, side, names):
    global _CAPTURE_BYTES
    value = frame.f_locals.get(variable)
    if not isinstance(value, _TORCH.Tensor) or value.ndim < 2 or not value.is_floating_point():
        return
    capturing = _CAPTURE_SCOPE and _TORCH.cuda.is_current_stream_capturing()
    if capturing:
        if value.shape[0] != 8:
            return
        M, row = 8, 0
    else:
        if _CONTEXT is None or value.shape[0] != _CONTEXT['physical_M']:
            return
        M, row = _CONTEXT['physical_M'], _CONTEXT['selected_batch_row']
    if operation['family'] == 'triton' and value.shape[-1] not in (1, 5376):
        return
    key = (frame.f_code.co_filename, operation['line'], variable, side, M, tuple(names))
    size = value[row].numel() * value.element_size()
    ownership.require(size <= 128 * 1024, 'A selected operator row exceeds the bounded scope')
    prior = _COPIES.get(key)
    if prior is not None:
        _CAPTURE_BYTES -= prior['bytes']
    ownership.require(_CAPTURE_BYTES + size <= _CONFIG['maximum_row_copy_bytes_per_rank'], 'Bounded observer row copies exhausted')
    # During graph capture this records a copy after the original operation;
    # during ordinary execution it copies the same already computed row.
    copied = value[row:row + 1].detach().clone()
    metadata = {'family': operation['family'], 'kernel': operation.get('kernel'),
        'compiled_file': frame.f_code.co_filename, 'compiled_source_sha256': operation['source_sha256'],
        'compiled_line': operation['line'], 'variable': variable, 'side': side,
        'weight_names': names, 'layer_indices': sorted({int(n) for name in names for n in re.findall(r'\.layers\.(\d+)\.', name)}),
        'shape': list(value.shape), 'dtype': str(value.dtype), 'physical_M': M,
        'selected_batch_row': row, 'copy_inserted_during_graph_capture': capturing,
        'original_expression': operation['expression'], 'policy_outputs_replaced': False}
    _COPIES[key] = {'tensor': copied, 'metadata': metadata, 'bytes': size}
    _CAPTURE_BYTES += size


def trace(frame, event, argument):
    path = frame.f_code.co_filename
    if frame.f_code.co_name != 'call' or not path.endswith('.py') or not Path(path).is_relative_to(Path(_CONFIG['cache_root'])):
        return None
    if not _CAPTURE_SCOPE and _CONTEXT is None:
        return None
    if path not in _PLANS:
        _PLANS[path] = generated_plan(path)
    plan = _PLANS[path]
    pending = _PENDING.pop(id(frame), None)
    if pending is not None:
        operation, names = pending
        outputs = [operation['output']] if operation['family'] == 'marlin' else [
            p['variable'] for p in operation['pointers'] if p['written']]
        for variable in outputs:
            make_copy(frame, operation, variable, 'output', names)
    if event == 'line' and frame.f_lineno in plan['operations']:
        operation = {**plan['operations'][frame.f_lineno], 'line': frame.f_lineno,
            'source_sha256': plan['source_sha256']}
        names = weight_names(frame, operation)
        inputs = [operation['input']] if operation['family'] == 'marlin' else [
            p['variable'] for p in operation['pointers'] if not p['written'] or p['pointer_role'].startswith('in_out')]
        for variable in inputs:
            make_copy(frame, operation, variable, 'input', names)
        _PENDING[id(frame)] = (operation, names)
    return trace


def tracing_call(original, runner, *args, **kwargs):
    prior = sys.gettrace()
    ownership.require(prior in (None, trace), 'Another Python trace is already active')
    if prior is None:
        sys.settrace(trace)
    try:
        return original(runner, *args, **kwargs)
    finally:
        if prior is None:
            sys.settrace(None)


def install(config_path):
    global _CONFIG, _CONFIG_SHA, _TORCH
    config_path = Path(config_path).resolve()
    _CONFIG_SHA = os.environ['GRPO_LAB_COMPILED_FIRST_DIVERGENCE_CONFIG_SHA256']
    ownership.require(ownership.sha(config_path) == _CONFIG_SHA, 'Exact first-divergence config SHA required')
    _CONFIG = ownership.private_json(config_path)
    ownership.require(_CONFIG['kind'] == 'compiled93_first_divergence_observer_config_v1'
        and _CONFIG['optimizer_admission'] is False and _CONFIG['query_position'] == 12115
        and _CONFIG['target_action_index'] == 7 and _CONFIG['request_prompt_tokens'] == 12109
        and _CONFIG['maximum_row_copy_bytes_per_rank'] == 32 * 1024**2
        and config_path.parent == Path(_CONFIG['output_directory']), 'Exact one-prompt bounded observer required')
    for relative, expected in _CONFIG['source_sha256'].items():
        ownership.require(ownership.sha(ROOT / relative) == expected, 'Observer source changed: ' + relative)
    import torch
    from vllm.v1.worker.gpu.model_runner import GPUModelRunner
    _TORCH = torch
    ownership.require(not getattr(GPUModelRunner, '_grpo_first_divergence_installed', False), 'Observer already installed')
    load, prepare = GPUModelRunner.load_model, GPUModelRunner.prepare_inputs
    execute, capture = GPUModelRunner.execute_model, GPUModelRunner.capture_model

    def observed_load(runner, *args, **kwargs):
        result = load(runner, *args, **kwargs)
        ownership.require(runner.vllm_config.model_config.enforce_eager is False
            and runner.vllm_config.compilation_config.inductor_compile_config.get('emulate_precision_casts') is True,
            'Compiled93 precision-cast actor required')
        for name, value in (*runner.model.named_parameters(), *runner.model.named_buffers()):
            if isinstance(value, torch.Tensor) and value.device.type == 'cuda':
                _WEIGHTS.setdefault(value.data_ptr(), []).append(name)
        return result

    def observed_prepare(runner, scheduler_output, *args, **kwargs):
        global _CONTEXT
        batch = prepare(runner, scheduler_output, *args, **kwargs)
        _CONTEXT = None
        if ownership.armed(_CONFIG, _CONFIG_SHA) is None or len(batch.req_ids) != 1:
            return batch
        native = batch.req_ids[0]
        witness = getattr(runner, '_grpo_v2_requests', {}).get(native)
        if witness is None or witness['prompt_sha256'] != _CONFIG['request_prompt_sha256']:
            return batch
        ownership.require(witness['prompt_token_count'] == _CONFIG['request_prompt_tokens']
            and witness['trace_token_ids'] == _CONFIG['trace_token_ids'], 'Exact forced trace prompt/action sequence differs')
        positions = batch.positions[:batch.num_tokens].tolist()
        if _CONFIG['query_position'] not in positions:
            return batch
        ownership.require(positions.count(_CONFIG['query_position']) == 1, 'Target prediction position is ambiguous')
        from vllm.distributed.parallel_state import get_pp_group
        rank = get_pp_group().rank_in_group
        _CONTEXT = {'native_request_id': native, 'query_position': _CONFIG['query_position'],
            'selected_batch_row': positions.index(_CONFIG['query_position']),
            'physical_M': int(batch.num_tokens_after_padding), 'actual_positions': positions,
            'pp_rank': rank, 'worker_pid': os.getpid(), 'invocation_id': os.environ['INVOCATION_ID'],
            'request_prompt_sha256': witness['prompt_sha256'], 'request_prompt_tokens': witness['prompt_token_count'],
            'density_basis': witness['density_basis'], 'policy_outputs_replaced': False}
        return batch

    def observed_capture(runner, *args, **kwargs):
        global _CAPTURE_SCOPE
        _CAPTURE_SCOPE = True
        try:
            return tracing_call(capture, runner, *args, **kwargs)
        finally:
            _CAPTURE_SCOPE = False
            _PENDING.clear()

    def observed_execute(runner, *args, **kwargs):
        result = tracing_call(execute, runner, *args, **kwargs)
        if _CONTEXT is None:
            return result
        records = [item for item in _COPIES.values() if item['metadata']['physical_M'] == _CONTEXT['physical_M']]
        ownership.require(records and any(item['metadata']['family'] == 'marlin' for item in records),
            'No actual generated native rows were captured for the target geometry')
        output = Path(_CONFIG['output_directory'])
        tensor_path = output / f'pp{_CONTEXT["pp_rank"]}_actor_outlier_rows.pt'
        rows = {str(index): item['tensor'].detach().cpu() for index, item in enumerate(records)}
        with tensor_path.open('xb') as stream:
            torch.save({'rows': rows}, stream)
        receipt = {**_CONTEXT, 'kind': 'compiled93_first_divergence_actor_rows_v1',
            'observer_config_sha256': _CONFIG_SHA, 'status': 'actual_target_rows_captured',
            'records': [{**item['metadata'], 'tensor_key': str(index)} for index, item in enumerate(records)],
            'tensor_artifact': str(tensor_path), 'tensor_sha256': ownership.sha(tensor_path),
            'retained_GPU_row_copy_bytes': _CAPTURE_BYTES, 'optimizer_admission': False,
            'scope': 'Original generated kernels plus pass-through row copies; capture-node addition is disclosed. No policy gate inferred.'}
        with (output / f'pp{_CONTEXT["pp_rank"]}_actor_outlier_rows.json').open('x') as stream:
            json.dump(receipt, stream, indent=2, sort_keys=True)
        return result

    GPUModelRunner.load_model = observed_load
    GPUModelRunner.prepare_inputs = observed_prepare
    GPUModelRunner.capture_model = observed_capture
    GPUModelRunner.execute_model = observed_execute
    GPUModelRunner._grpo_first_divergence_installed = True
