"""Observe materialized native MLP buffers after compilation, before capture.

Import and wrapper preparation are CPU-only. Runtime installation is reserved
for a separately pinned native-only GPU1 diagnostic. Fused norm/RoPE inputs
are deliberately absent: this is not the full eight-operation numerical gate.
"""
import ast
import copy
import hashlib
from pathlib import Path
from types import MethodType


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


def prepare(source, expected_sha, points):
    if digest(source.encode()) != expected_sha:
        raise ValueError('Original generated native wrapper changed')
    tree = ast.parse(source)
    runner = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == 'Runner')
    original = next(n for n in runner.body if isinstance(n, ast.FunctionDef) and n.name == 'call')
    if [a.arg for a in original.args.args] != ['self', 'args']:
        raise ValueError('Original bound Runner.call signature required')
    if [p['buffer'] for p in points] != ['buf3', 'buf4', 'buf5']:
        raise ValueError('Only the three original materialized MLP boundaries')
    get_args = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == 'get_args')
    position_names = [n.targets[0].id for n in ast.walk(get_args) if isinstance(n, ast.Assign) and isinstance(n.value, ast.Call) and any(k.arg == 'dtype' and ast.unparse(k.value) == 'torch.int64' for k in n.value.keywords)]
    if len(position_names) > 1:
        raise ValueError('Ambiguous original compiled position input')
    position = ast.Name(id=position_names[0], ctx=ast.Load()) if position_names else ast.Constant(None)
    selected = {p['line']: (kind, p) for kind, p in zip(('norm_output', 'gate_output', 'gelu_output'), points, strict=True)}
    if len(selected) != 3:
        raise ValueError('Distinct original launches required')
    seen = set()

    class Insert(ast.NodeTransformer):
        def visit_Expr(self, node):
            if node.lineno not in selected:
                return node
            kind, point = selected[node.lineno]
            if not isinstance(node.value, ast.Call) or ast.unparse(node.value) != point['launch']:
                raise ValueError('Original native launch/argument binding changed')
            seen.add(kind)
            # Gate weights are alive at the first two sites; down weights are
            # alive at the third. Do not retain a Tensor after its native del.
            weight = 'arg7_1' if kind == 'gelu_output' else 'arg6_1'
            callback = ast.Expr(value=ast.Call(func=ast.Name(id='__native_boundary_copy__', ctx=ast.Load()), args=[
                ast.Constant(kind), ast.Name(id=point['buffer'], ctx=ast.Load()),
                ast.Name(id=weight, ctx=ast.Load()), ast.Name(id='raw_stream0', ctx=ast.Load()),
                ast.Name(id='s72', ctx=ast.Load()), copy.deepcopy(position), ast.Constant(ast.unparse(node.value.func)),
            ], keywords=[]))
            return [node, ast.copy_location(callback, node)]

    method = Insert().visit(copy.deepcopy(original))
    if len(seen) != 3:
        raise ValueError('All three existing materialized launches required')

    class Strip(ast.NodeTransformer):
        def visit_Expr(self, node):
            if isinstance(node.value, ast.Call) and ast.unparse(node.value.func) == '__native_boundary_copy__':
                return None
            return node

    canonical = lambda n: ast.dump(n, include_attributes=False)
    if canonical(Strip().visit(copy.deepcopy(method))) != canonical(original):
        raise ValueError('Native arithmetic/control statements changed')
    return ast.fix_missing_locations(ast.Module(body=[method], type_ignores=[]))


def bind(module, original, callback, filename):
    private = dict(original.__func__.__globals__)
    private['__native_boundary_copy__'] = callback
    exec(compile(module, filename, 'exec'), private)
    return MethodType(private['call'], original.__self__)


class Capture:
    def __init__(self, worker, inventory):
        import torch
        from torch._inductor.codecache import PyCodeCache
        from vllm.compilation.cuda_graph import CUDAGraphWrapper

        if any(e.cudagraph is not None for w in CUDAGraphWrapper._all_instances for e in w.concrete_cudagraph_entries.values()):
            raise ValueError('Install only before original CUDA graph capture')
        self.inventory = {r['sha256']: r for r in inventory}
        if len(self.inventory) != 8:
            raise ValueError('Exactly eight frozen original wrapper variants required')
        if any(digest(Path(m.__file__).read_bytes()) in self.inventory for m in PyCodeCache.modules if getattr(m, '__file__', None)):
            raise ValueError('Native wrappers already loaded; holder binding unproven')
        modules = dict(worker.get_model().named_modules())
        self.rows = {}
        self.weights = {}
        self.bindings = {}
        self.armed = False
        device = next(worker.get_model().parameters()).device
        self._observation_pool = torch.cuda.MemPool()
        with torch.cuda.use_mem_pool(self._observation_pool, device=device):
            self.epoch = torch.zeros(1, dtype=torch.int64, device=device)
            for layer, width in ((0, 12288), (15, 24576)):
                prefix = f'language_model.model.layers.{layer}.mlp'
                gate = modules[prefix + '.gate_up_proj']
                down = modules[prefix + '.down_proj']
                if type(gate.quant_method).__name__ != 'UnquantizedLinearMethod':
                    raise ValueError('Original unquantized BF16 E2B weights required')
                for role, weight in (('gate', gate.weight), ('down', down.weight)):
                    self.weights[(role, weight.data_ptr())] = layer
                for kind, columns in (('norm_output', 1536), ('gate_output', width), ('gelu_output', width // 2)):
                    self.rows[(layer, kind)] = dict(value=torch.empty((1, columns), dtype=torch.bfloat16, device=device),
                        count=torch.zeros(1, dtype=torch.int64, device=device), epoch=torch.zeros(1, dtype=torch.int64, device=device),
                        position=torch.full((1,), -1, dtype=torch.int64, device=device), captured=False, armed_host_calls=0,
                    previous=dict(value=torch.empty((1, columns), dtype=torch.bfloat16, device=device),
                        count=torch.zeros(1, dtype=torch.int64, device=device), epoch=torch.zeros(1, dtype=torch.int64, device=device),
                        position=torch.full((1,), -1, dtype=torch.int64, device=device)))
        self.original_load = PyCodeCache.load_by_key_path
        owner = self

        def load(cls, key, path, *args, **kwargs):
            result = owner.original_load(key, path, *args, **kwargs)
            source = Path(path).read_text()
            sha = digest(source.encode())
            if sha not in owner.inventory:
                return result
            if getattr(result, '_native_boundary_installed', False):
                return result
            original = result.call
            if original.__self__ is not result.runner:
                raise ValueError('Actual native Runner binding differs')
            globals_before = original.__func__.__globals__
            def callback(*values):
                owner.copy(sha, globals_before, *values)
            replacement = bind(prepare(source, sha, owner.inventory[sha]['points']), original, callback, path + ':passive-observation')
            # PyCodeCache returns this exact module to CompiledFxGraph.load,
            # which subsequently assigns current_callable = code_cache.call.
            result.call = replacement
            result._native_boundary_installed = True
            owner.bindings[sha] = dict(wrapper_sha256=sha, actual_runner_binding=True,
                original_kernel_globals_reused=True, math_IR_or_source_modified=False)
            return result
        PyCodeCache.load_by_key_path = classmethod(load)

    def copy(self, sha, native_globals, kind, source, weight, stream, rows, positions, launch):
        import torch
        if rows != 1:
            return
        layer = self.weights.get(('down' if kind == 'gelu_output' else 'gate', weight.data_ptr()))
        if layer is None:
            return
        expected_launch = {'norm_output': 'triton_red_fused_add_rms_norm_0.run',
            'gate_output': 'extern_kernels.mm', 'gelu_output': 'triton_poi_fused_gelu_mul_slice_1.run'}[kind]
        if launch != expected_launch:
            raise ValueError('Original boundary producer differs')
        row = self.rows[(layer, kind)]
        if positions is None or positions.dtype != torch.int64 or tuple(positions.shape) != (1,) or positions.device != source.device:
            raise ValueError('Actual original compiled int64 B1 position input required')
        if source.dtype != torch.bfloat16 or source.shape != row['value'].shape or not source.is_contiguous():
            raise ValueError('Actual native materialized BF16 shape differs')
        if torch.cuda.current_stream().cuda_stream != stream:
            raise ValueError('Copy must enqueue on the original native stream')
        row['captured'] |= torch.cuda.is_current_stream_capturing()
        row['armed_host_calls'] += int(self.armed)
        # No source/weight Tensor is retained. All captured destinations are
        # owned here; positions is the actual borrowed compiled-wrapper input.
        for field in ('value', 'count', 'epoch', 'position'):
            row['previous'][field].copy_(row[field])
        row['value'].copy_(source)
        row['position'].copy_(positions)
        row['epoch'].copy_(self.epoch)
        row['count'].add_(1)
        key = (layer, kind, sha)
        if key not in self.bindings:
            self.bindings[key] = dict(layer=layer, kind=kind, wrapper_sha256=sha,
                original_weight_pointer=weight.data_ptr(), native_buffer_pointer=source.data_ptr(),
                native_stream=stream, position_buffer_pointer=positions.data_ptr(), positions_from_native_wrapper_argument=True)
        if kind != 'gate_output' and 'native_cubin_sha256' not in self.bindings[key]:
            from identity import loaded_launcher_identity
            name = 'triton_poi_fused_gelu_mul_slice_1' if kind == 'gelu_output' else 'triton_red_fused_add_rms_norm_0'
            self.bindings[key].update(loaded_launcher_identity(native_globals[name]))

    def arm(self):
        import torch
        if self.armed:
            raise ValueError('One target request only')
        torch.cuda.current_stream().synchronize()
        self.epoch.fill_(1)
        for row in self.rows.values():
            row['count'].zero_(); row['epoch'].zero_(); row['position'].fill_(-1)
            row['previous']['count'].zero_(); row['previous']['epoch'].zero_(); row['previous']['position'].fill_(-1)
            row['armed_host_calls'] = 0
        self.armed = True

    def take(self, expected_position, expected_count):
        import torch
        if not self.armed or not 0 <= expected_position < 32768 or expected_count < 1:
            raise ValueError('Completed original B1 target required')
        torch.cuda.current_stream().synchronize()
        result = {}
        for (layer, kind), row in self.rows.items():
            observed = dict(count=int(row['count'].item()), epoch=int(row['epoch'].item()), position=int(row['position'].item()))
            if observed != dict(count=expected_count + 1, epoch=1, position=expected_position + 1):
                raise ValueError('Require the separately observed single extra step: ' + str(observed))
            previous = row['previous']
            actual = dict(count=int(previous['count'].item()), epoch=int(previous['epoch'].item()),
                position=int(previous['position'].item()), captured=row['captured'], armed_host_calls=row['armed_host_calls'])
            if actual['count'] != expected_count or actual['epoch'] != 1 or actual['position'] != expected_position:
                raise ValueError('Actual original request position/count/epoch differs: ' + str(actual))
            if not actual['captured'] or actual['count'] <= actual['armed_host_calls']:
                raise ValueError('No actual captured-copy replay demonstrated')
            if not torch.isfinite(previous['value']).all().item():
                raise ValueError('Nonfinite native materialized output')
            result[f'layer{layer}.{kind}'] = dict(value=previous['value'].cpu(), observed_count=observed['count'], observed_position=observed['position'], **actual)
        self.armed = False
        return result, list(self.bindings.values())
