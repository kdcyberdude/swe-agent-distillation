"""Default-off PRIVATE diagnostic core; original-request/assembly bindings HELD."""
import ast
import copy
import hashlib
import json
import os
from pathlib import Path
from types import MethodType, ModuleType

ROOT = Path('/home/kd/Desktop/proj/gemma_swe')
HERE = Path(__file__).parent
KERNEL = HERE / 'grpo31-original-M1-capture-next-resume-20261011-copy-kernel-v1.py'
NAMESPACE = 'grpo31_original_m1_snapshot_v1'
M1_BYTES = 150528
CAP = 1048576
SHAPES = ((5376, 43008), (21504, 5376))


def require(ok, message):
    if not ok:
        raise ValueError(message)


def source(path, digest):
    require(path.is_absolute() and path == path.resolve() and not path.is_symlink()
            and path.stat().st_size <= 2097152, 'Bounded canonical source input')
    raw = path.read_bytes()
    require(hashlib.sha256(raw).hexdigest() == digest, 'Exact frozen capture source')
    return raw


def mlp_tree(raw):
    original = next(n for n in ast.parse(raw).body if isinstance(n, ast.ClassDef)
                    and n.name == 'Gemma4MLP')
    original = next(n for n in original.body if isinstance(n, ast.FunctionDef)
                    and n.name == 'forward')
    tree = copy.deepcopy(original)
    inserted = []
    for index, statement in reversed(list(enumerate(tree.body))):
        text = ast.unparse(statement)
        additions = []
        if text == 'gate_up, _ = self.gate_up_proj(x)':
            additions = ['_m1_snapshot(0, x, gate_up)']
        elif text == 'x = self.act_fn(gate_up)':
            additions = ['_m1_down_input = x']
        elif text == 'x, _ = self.down_proj(x)':
            additions = ['_m1_snapshot(1, _m1_down_input, x)']
        for addition in additions:
            tree.body.insert(index + 1, ast.parse(addition).body[0])
            inserted.append(addition)
    require(len(inserted) == 3, 'Exactly three selected MLP instrumentation statements')
    inverse = copy.deepcopy(tree)
    inverse.body = [n for n in inverse.body if ast.unparse(n) not in inserted]
    require(ast.dump(inverse) == ast.dump(original), 'Whole original MLP forward inverse')
    return ast.fix_missing_locations(ast.Module(body=[tree], type_ignores=[]))


def runner_tree(private_startup_tree):
    """No assembly replacement: root must bind these three private collaborators."""
    tree = copy.deepcopy(private_startup_tree)
    counts = [0, 0, 0]
    for node in ast.walk(tree):
        for _, items in ast.iter_fields(node):
            if not isinstance(items, list):
                continue
            for index, item in reversed(list(enumerate(items))):
                text = ast.unparse(item) if isinstance(item, ast.stmt) else ''
                if text == 'self._grpo31_resident_decode_startup_metadata = _resident_decode_startup_witness(self)':
                    items.insert(index + 1, ast.parse('_m1_install_capture(self)').body[0]); counts[0] += 1
                elif text == 'self.step_timing.forward_start()':
                    items.insert(index + 1, ast.parse('_m1_prepare_capture(self, input_batch, batch_desc, dummy_run)').body[0]); counts[1] += 1
                elif text == 'self.kv_connector.finish_forward()':
                    items.insert(index + 1, ast.parse('_m1_finish_capture(self, input_batch, batch_desc, dummy_run)').body[0]); counts[2] += 1
    require(counts == [1, 1, 1], 'One actual startup, post-prepare and post-forward seam')
    inverse = copy.deepcopy(tree)
    for node in ast.walk(inverse):
        for name, items in ast.iter_fields(node):
            if isinstance(items, list):
                setattr(node, name, [n for n in items if not (isinstance(n, ast.Expr)
                    and isinstance(n.value, ast.Call) and isinstance(n.value.func, ast.Name)
                    and n.value.func.id in ('_m1_install_capture', '_m1_prepare_capture', '_m1_finish_capture'))])
    require(ast.dump(inverse) == ast.dump(private_startup_tree), 'Whole private startup runner inverse')
    return ast.fix_missing_locations(tree)


def install(runner=None, torch=None, *, enabled=False, preparation=None,
            authorize_request=None, export_once=None):
    require(type(enabled) is bool, 'Explicit Boolean opt-in')
    if not enabled:
        return None
    require(callable(authorize_request) and callable(export_once), 'Reviewed root request/export collaborators required')
    require(not hasattr(runner, '_grpo31_M1_capture'), 'One immutable capture installation per actor')
    require(isinstance(preparation, dict) and preparation['default_off'] is True, 'Exact frozen preparation required')
    require(preparation['schema'] == 'grpo31_original_M1_capture_source_preparation_v1', 'Capture preparation schema')
    for path, digest in preparation['source_sha256'].items():
        source(Path(path), digest)
    identity = runner._grpo31_resident_decode_startup_metadata
    require(isinstance(identity, dict) and identity['pid'] == os.getpid()
            and identity['policy_version'] == 'base' and identity['selected_layer'] == 5,
            'Actual selected BASE startup identity before compile/capture')
    cfg = runner.vllm_config
    require((cfg.parallel_config.tensor_parallel_size, cfg.parallel_config.pipeline_parallel_size,
             cfg.model_config.max_model_len, cfg.scheduler_config.max_num_seqs) == (1, 1, 32768, 1)
            and not runner.lora_manager.list_adapters(), 'Original serving geometry/no adapter')
    text = runner.model.language_model.model
    require((text.start_layer, text.end_layer, len(text.layers)) == (0, 60, 60), 'Resident original 60-layer partition')
    mlp = text.layers[5].mlp
    original = mlp.forward
    require(original.__func__.__qualname__ == 'Gemma4MLP.forward', 'Selected actual native MLP forward')
    require(original.__func__.__code__.co_filename == preparation['native_model_source'], 'Exact installed native MLP code origin')
    for name, (K, N) in zip(('gate_up_proj', 'down_proj'), SHAPES):
        wrapped = getattr(mlp, name); layer = getattr(wrapped, 'base_layer', wrapped)
        scheme = layer.scheme; kernel = scheme.kernel
        require(type(kernel).__module__ + '.' + type(kernel).__name__ == preparation['native_kernel_class']
                and (scheme.num_bits, scheme.group_size, scheme.symmetric) == (4, 32, True)
                and tuple(kernel.config.partition_weight_shape) == (K, N)
                and kernel.config.act_type == torch.bfloat16,
                'Actual native W4/group32/BF16 Marlin contract')
        q = getattr(layer, kernel.w_q_name); scales = getattr(layer, kernel.w_s_name)
        require(tuple(q.shape) == (K // 16, N * 2) and q.dtype == torch.int32
                and tuple(scales.shape) == (K // 32, N) and scales.dtype == torch.bfloat16
                and q.device == scales.device == kernel.workspace.device == runner.device
                and runner.device.type == 'cuda' and runner.device.index == 0,
                'No native K/N padding or activation quantization in represented operands')
    tensors = [torch.empty((1, width), dtype=torch.bfloat16, device=runner.device)
               for width in (5376, 43008, 21504, 5376)]
    flags = [torch.ones((1,), dtype=torch.int32, device=runner.device) for _ in SHAPES]
    require(sum(t.numel() * t.element_size() for t in tensors) == M1_BYTES, 'Exact represented operand budget')
    kernel_module = ModuleType('_grpo31_M1_copy'); kernel_module.__file__ = str(KERNEL)
    exec(compile(source(KERNEL, preparation['source_sha256'][str(KERNEL)]), str(KERNEL), 'exec'), vars(kernel_module))
    library = torch.library.Library(NAMESPACE, 'DEF')
    state = dict(status='installing', library=library, buffers=tensors, flags=flags,
                 torch=torch, device=runner.device, identity=identity, mlp=mlp, original=original,
                 authorize_request=authorize_request, export_once=export_once, pending=None,
                 preparation=preparation, copy_kernel=kernel_module.copy_once)
    # Keep partial registration/allocation/bindings alive on any failure; no uninstall.
    runner._grpo31_M1_capture = state
    library.define('snapshot(Tensor x, Tensor y, Tensor(a!) saved_x, Tensor(b!) saved_y, Tensor(c!) valid) -> ()')
    def implementation(x, y, saved_x, saved_y, valid):
        sizes = (x.shape[-1], y.shape[-1])
        if tuple(x.shape) != (1, sizes[0]) or tuple(y.shape) != (1, sizes[1]):
            return
        require(sizes in SHAPES and all(t.dtype == torch.bfloat16 and t.is_contiguous()
                and t.device == runner.device for t in (x, y, saved_x, saved_y)), 'Exact native M1 copy operands')
        require(tuple(saved_x.shape) == tuple(x.shape) and tuple(saved_y.shape) == tuple(y.shape), 'Exact capture buffers')
        state['copy_kernel'][(1,)](x, y, saved_x, saved_y, valid, sizes[0], sizes[1], num_warps=4)
    library.impl('snapshot', implementation, dispatch_key='CUDA')
    torch.library.register_fake(NAMESPACE + '::snapshot')(lambda x, y, saved_x, saved_y, valid: None)
    op = getattr(getattr(torch.ops, NAMESPACE), 'snapshot')
    def snapshot(index, x, y):
        return op(x, y, *tensors[index * 2:index * 2 + 2], flags[index])
    model_path = Path(preparation['native_model_source'])
    namespace = dict(original.__func__.__globals__, _m1_snapshot=snapshot)
    tree = mlp_tree(source(model_path, preparation['source_sha256'][str(model_path)]))
    exec(compile(tree, str(model_path) + ':private_M1_capture', 'exec'), namespace)
    mlp.forward = MethodType(namespace['forward'], mlp)
    state.update(status='installed_disarmed', operator=op)
    return state


def prepare(runner, input_batch, descriptor, dummy_run):
    state = getattr(runner, '_grpo31_M1_capture', None)
    if state is None or state['status'] != 'installed_disarmed' or dummy_run:
        return None
    if (descriptor.cg_mode.name != 'FULL' or descriptor.num_tokens != 1
            or descriptor.num_reqs != 1 or descriptor.num_active_loras != 0
            or descriptor.num_ubatches != 1 or input_batch.num_tokens != 1
            or input_batch.num_tokens_after_padding != 1):
        return None  # Observe unsupported shapes/modes without changing scheduling.
    require(len(input_batch.req_ids) == 1 and input_batch.req_ids[0] == runner._grpo_request_id_v5
            and state['identity']['pid'] == os.getpid()
            and not runner.lora_manager.list_adapters(), 'Real prepared single BASE request identity')
    request = state['authorize_request'](runner, input_batch, descriptor)
    require(isinstance(request, dict) and request['phase'] == 'ACTING' and request['episode'] == 'K6'
            and request['native_request_id'] == input_batch.req_ids[0]
            and request['policy_version'] == 'base' and request['root_runtime_authority']
            and request['resident_identity'] == {key: state['identity'][key] for key in
                ('pid', 'start_ticks', 'boot_id', 'invocation_id', 'cgroup')}
            and all(isinstance(request[key], str) and len(request[key]) == 64
                and all(c in '0123456789abcdef' for c in request[key])
                for key in ('rendered_prompt_ids_sha256', 'body_sha256')), 'Root original q/K6 request join')
    token = request['prepared_token_witness']
    require(isinstance(token, dict) and token['native_request_id'] == input_batch.req_ids[0]
            and all(type(token[key]) is int and token[key] >= 0 for key in
                ('token_id', 'position', 'model_step')) and token['source_join'],
            'Root exact post-prepare token/position/model-step join')
    graph = runner.cudagraph_manager.graphs[descriptor]
    pointers = tuple(t.data_ptr() for t in state['buffers'] + state['flags'])
    require(len(set(pointers)) == 6, 'Six distinct stable capture pointers')
    stream = state['torch'].cuda.current_stream(state['device']).cuda_stream
    state.update(status='armed_real_M1', pending=dict(request=request, descriptor=descriptor,
                 graph=graph, batch=input_batch, pointers=pointers, stream=stream))
    for flag in state['flags']:
        flag.zero_()  # Exactly one actual arm, after input preparation, before replay.


def finish(runner, input_batch, descriptor, dummy_run):
    state = getattr(runner, '_grpo31_M1_capture', None)
    if state is None or state['status'] != 'armed_real_M1':
        return None
    pending = state['pending']; torch = state['torch']
    require(not dummy_run and input_batch is pending['batch'] and descriptor == pending['descriptor']
            and state['identity']['pid'] == os.getpid()
            and runner.cudagraph_manager.graphs[descriptor] is pending['graph']
            and tuple(t.data_ptr() for t in state['buffers'] + state['flags']) == pending['pointers']
            and torch.cuda.current_stream(state['device']).cuda_stream == pending['stream'],
            'Real replay batch/graph generation/storage/stream unchanged')
    state['status'] = 'checking_once'
    torch.cuda.synchronize(state['device'])  # Device-wide completed copy/fan-in before content access.
    require([flag.item() for flag in state['flags']] == [1, 1], 'Both native M1 copy nodes completed')
    arrays = [t.detach().view(torch.uint8).cpu().numpy().tobytes() for t in state['buffers']]
    require([len(raw) for raw in arrays] == [10752, 86016, 43008, 10752], 'Four exact represented BF16 arrays')
    metadata = dict(schema='grpo31_original_native_M1_once_capture_v1', request=pending['request'],
        selected_layer=5, startup_identity=state['identity'], shapes=[[1,5376],[1,43008],[1,21504],[1,5376]],
        dtype='bfloat16', represented_tensor_bytes=M1_BYTES, source_sha256=state['preparation']['source_sha256'],
        graph_mode='FULL', dummy_run=False, graph_object_id=id(pending['graph']), stream=pending['stream'],
        capture_pointers=list(pending['pointers']), device_flags_after_join=[1,1],
        scope='diagnostic copies; native request math unchanged; no calibration/quality/gain claim')
    header = json.dumps(metadata, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()
    require(len(header) <= 65536, 'Capture metadata64KiB cap')
    raw = len(header).to_bytes(8, 'little') + header + b''.join(arrays)
    require(len(raw) <= CAP, 'Once-only complete export1MiB cap')
    state['status'] = 'exporting_once'
    result = state['export_once'](raw, metadata)
    state.update(status='exported_once', export=result)
    return metadata


if __name__ == '__main__':
    print('DEFAULT_OFF_SOURCE_ONLY: root request/export/assembly and actual graph-copy coverage HELD')
