"""Prepared-only, two actual layers: observe packed acquisition versus FSDP prefetch.

Only the new controller's --run admits CUDA work. Existing model/operator
functions are reused; trace timings remain diagnostics, never performance points.
"""
import argparse
import ast
from contextlib import contextmanager
import copy
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import sys
import time

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
PREVIOUS = HERE / 'sft31_layer_owner_checkpoint_probe_v1.py'
TRANSPORT = HERE / 'sft31-packed-layer-owner-v1.draft.py'
PLAN = HERE / 'sft31-packed-overlap-trace-v2-plan.json'
PROFILE_RANK = 2
PERMUTATION = (0, 1, 3, 2, 4, 5)


def require(value, message):
    if not value:
        raise RuntimeError(message)


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def scope(statement, name):
    return ast.fix_missing_locations(ast.With(items=[ast.withitem(context_expr=ast.Call(
        func=ast.Name(id='_record_scope', ctx=ast.Load()), args=[ast.parse(name, mode='eval').body], keywords=[]))],
        body=[statement]))


def transport_tree():
    """Diagnostic scopes plus an explicit, audited warmup-only digest guard."""
    tree = ast.parse(TRANSPORT.read_text())
    count = {'digest_guard': 0, 'scopes': 0}
    for node in ast.walk(tree):
        if not isinstance(node, ast.FunctionDef) or node.name != 'acquire':
            continue
        original = copy.deepcopy(node.body)
        result = []
        for statement in node.body:
            if isinstance(statement, ast.For):
                body = []
                for item in statement.body:
                    text = ast.unparse(item)
                    if text.startswith(('actual = digest(value)', 'assert actual ==', "checks[row['stem']] = actual")):
                        body.append(ast.If(test=ast.Name(id='_validate_weights', ctx=ast.Load()), body=[item], orelse=[]))
                        count['digest_guard'] += 1
                    elif text.startswith('q, scales = unpack_projection_packed'):
                        body.append(scope(item, "f'packed_owner::unpack::{row[\"stem\"]}'")); count['scopes'] += 1
                    elif text.startswith('value = decode_weight'):
                        body.append(scope(item, "f'packed_owner::decode::{row[\"stem\"]}'")); count['scopes'] += 1
                    else:
                        body.append(item)
                statement.body = body
            if ast.unparse(statement).startswith('dist.all_gather_into_tensor'):
                statement = scope(statement, "f'packed_owner::gather_layer_{layer}'"); count['scopes'] += 1
            result.append(statement)
        node.body = result
        # Stripping only these diagnostics must reconstruct the original acquire.
        def strip(statements):
            clean = []
            for statement in statements:
                if isinstance(statement, ast.With) and isinstance(statement.items[0].context_expr, ast.Call) \
                        and isinstance(statement.items[0].context_expr.func, ast.Name) \
                        and statement.items[0].context_expr.func.id == '_record_scope':
                    clean.extend(strip(statement.body))
                elif isinstance(statement, ast.If) and isinstance(statement.test, ast.Name) \
                        and statement.test.id == '_validate_weights':
                    clean.extend(strip(statement.body))
                else:
                    statement = copy.deepcopy(statement)
                    if isinstance(statement, ast.For):
                        statement.body = strip(statement.body)
                    clean.append(statement)
            return clean
        require(ast.dump(ast.Module(body=strip(node.body), type_ignores=[])) ==
                ast.dump(ast.Module(body=original, type_ignores=[])), 'Transport arithmetic/lifetime AST changed')
    require(count == {'digest_guard': 3, 'scopes': 3}, 'Unexpected transport seam')
    return ast.fix_missing_locations(tree), count


@contextmanager
def trace_case(rank, case, output):
    import torch
    state = _STATE
    state['phase'] = 'warmup' if case == 0 else 'profile_ROI'
    if state.get('draft') is not None:
        state['draft']._validate_weights = case == 0
    before = state['hash_calls']
    if case == 0 or rank != PROFILE_RANK:
        yield
    else:
        with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU,
                torch.profiler.ProfilerActivity.CUDA], record_shapes=False,
                with_stack=False, profile_memory=False) as profiler:
            with torch.profiler.record_function(f'overlap_ROI::case{case}::T{state["tokens"]}'):
                yield
        profiler.export_chrome_trace(str(output / f'rank{rank}.case{case}.trace.json'))
    delta = state['hash_calls'] - before
    if case > 0:
        require(delta == 0, 'Full weight D2H hash occurred inside targeted ROI')
    elif state.get('owner') is not None:
        require(delta == 13, 'Warmup must verify exactly13 represented weights once')
    state['ROI_records'].append({'case': case, 'tokens': state['tokens'],
        'profiled': case > 0 and rank == PROFILE_RANK,
        'full_weight_D2H_hashes': delta,
        'scope': 'Actual two-layer forward/checkpoint replay/backward; export and array copies follow ROI'})
    state['phase'] = 'outside_ROI'


def case_geometry(case, rank):
    if case == 0:
        return rank, 0
    return rank if case == 1 else PERMUTATION[rank], 1


def install_primitive_scopes(cls, kind):
    import torch
    forward, backward = cls.forward, cls.backward
    def observed_forward(ctx, inputs, weight, spec, *rest):
        ctx._overlap_stem = spec['stem']
        if _STATE['phase'] != 'profile_ROI':
            key = (spec['stem'], tuple(inputs.shape), tuple(inputs.stride()))
            _STATE['layouts'][str(key)] = {'stem': spec['stem'], 'input_shape': list(inputs.shape),
                'input_stride': list(inputs.stride()), 'weight_shape': list(weight.shape),
                'weight_stride': list(weight.stride()), 'dtype': str(inputs.dtype)}
        with torch.profiler.record_function(f'{kind}::native_forward::{spec["stem"]}'):
            return forward(ctx, inputs, weight, spec, *rest)
    def observed_backward(ctx, incoming):
        with torch.profiler.record_function(f'{kind}::BF16_input_VJP::{ctx._overlap_stem}'):
            return backward(ctx, incoming)
    cls.forward, cls.backward = staticmethod(observed_forward), staticmethod(observed_backward)


def prepared():
    base = load('overlap_original_two_layer', PREVIOUS)
    base.PLAN = PLAN
    base.__file__ = str(Path(__file__).resolve())
    base.LENGTHS = (base.LENGTHS[0], base.LENGTHS[1], tuple(base.LENGTHS[1][i] for i in PERMUTATION))
    # Modify only the original rank/controller functions at explicit seams.
    tree = ast.parse(PREVIOUS.read_text())
    functions = {n.name: n for n in tree.body if isinstance(n, ast.FunctionDef)}
    rank = copy.deepcopy(functions['rank_run'])
    for node in ast.walk(rank):
        if isinstance(node, ast.Call) and ast.unparse(node.func) == 'torch.set_num_threads':
            node.args = [ast.Constant(2)]
        if isinstance(node, ast.Constant) and node.value == 'Declared5GiB Torch setup peak exceeded':
            node.value = 'Declared6GiB Torch setup peak exceeded'
        if isinstance(node, ast.Constant) and node.value == 'Declared5GiB Torch peak exceeded':
            node.value = 'Declared6GiB Torch peak exceeded'
        if isinstance(node, ast.Compare) and ast.unparse(node.left) in ('setup_peak', 'torch.cuda.max_memory_allocated()'):
            node.comparators = [ast.parse('6 * 1024**3', mode='eval').body]
        if isinstance(node, ast.Assign) and ast.unparse(node.targets[0]) == 'generator' \
                and '103 + rank + 100 * case' in ast.unparse(node):
            node.value = ast.parse('torch.Generator(device="cpu").manual_seed(103 + _origin_rank + 100 * _origin_case)', mode='eval').body
        if isinstance(node, ast.Expr) and ast.unparse(node).startswith('inputs.requires_grad_'):
            node.value.args = [ast.Constant(True)]
    case_loops = 0
    for node in ast.walk(rank):
        if isinstance(node, ast.For) and isinstance(node.target, ast.Tuple) \
                and [n.id if isinstance(n, ast.Name) else None for n in node.target.elts] == ['case', 'lengths']:
            case_loops += 1
            prefix = ast.parse('_origin_rank, _origin_case = _case_geometry(case, rank)').body
            node.body = prefix + node.body
            begin = next(i for i,n in enumerate(node.body) if isinstance(n, ast.With)
                         and 'save_on_cpu' in ast.unparse(n.items[0].context_expr))
            end = next(i for i in range(begin + 1, len(node.body)) if ast.unparse(node.body[i]) == 'torch.cuda.synchronize()')
            original_ROI = node.body[begin:end+1]
            node.body[begin:end+1] = ast.parse('_STATE["tokens"] = tokens').body + [
                ast.With(items=[ast.withitem(context_expr=ast.Call(func=ast.Name(id='_trace_case', ctx=ast.Load()),
                    args=[ast.Name(id=k, ctx=ast.Load()) for k in ('rank','case','output')], keywords=[]))], body=original_ROI)]
            binding = ast.parse('_origin_rank, _origin_case = _case_geometry(case, rank)').body[0]
            require(ast.dump(node.body[0]) == ast.dump(binding), 'Fixture binding must dominate generated case body')
    require(case_loops == 1, 'Expected exactly one generated case loop')
    require(sum(isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and n.func.id == '_trace_case'
                for n in ast.walk(rank)) == 1, 'Expected exactly one generated ROI context')
    # Before framework imports each rank is hard-affined to two of admitted16 cores.
    index = next(i for i,n in enumerate(rank.body) if isinstance(n, ast.Import) and any(a.name=='torch' for a in n.names))
    rank.body[index:index] = ast.parse('_cores = sorted(os.sched_getaffinity(0))\nrequire(len(_cores) == 16, "Reserve16 CPUs")\nos.sched_setaffinity(0, _cores[rank*2:rank*2+2])').body
    controller = copy.deepcopy(functions['controller'])
    for node in ast.walk(controller):
        if isinstance(node, ast.Constant) and type(node.value) is int:
            if node.value == 18: node.value = 16
            elif node.value == 280: node.value = 110
            elif node.value == 48: node.value = 32
            elif node.value == 8192: node.value = 6400
        if isinstance(node, ast.Call) and ast.unparse(node.func) == 'range' and len(node.args)==1 \
                and isinstance(node.args[0], ast.Constant) and node.args[0].value == 2:
            node.args[0] = ast.Constant(3)
        if isinstance(node, ast.Constant) and isinstance(node.value, str):
            node.value = node.value.replace('at most18 cores','at most16 cores').replace('280-second','110-second') \
                .replace('48GiB','32GiB').replace('8GiB','6400MiB')
    # Required separator prevents torchrun interpreting child flags as options.
    for node in ast.walk(controller):
        if isinstance(node, ast.Assign) and ast.unparse(node.targets[0]) == 'command':
            node.value.elts.insert(6, ast.Constant('--'))
    base.__dict__.update(_trace_case=trace_case, _case_geometry=case_geometry, _STATE=_STATE)
    base.generated_rank_AST = copy.deepcopy(rank)
    exec(compile(ast.fix_missing_locations(ast.Module(body=[rank, controller], type_ignores=[])),
                 str(Path(__file__).resolve()) + ':original-function-clones', 'exec'), base.__dict__)
    return base


_STATE = {'phase': 'outside_ROI', 'hash_calls': 0, 'layouts': {}, 'ROI_records': []}


def rank_run(mode, output):
    base = prepared()
    original_load = base.load_module
    def loaded(name, path, logical_file=None):
        module = original_load(name, path, logical_file)
        if name == 'qat_actor_native_marlin_linear_v4':
            install_primitive_scopes(module.NativeMarlinFixedBase, 'ordinary')
        elif name == 'sft31_owner_subset_source':
            install_primitive_scopes(module._ManagedBase, 'managed')
        return module
    base.load_module = loaded
    original_subset = base.subset_owner
    def subset(helper, policy, events):
        import torch
        owner = original_subset(helper, policy, events)
        draft = type(sys)('overlap_packed_transport')
        draft.__file__ = str(TRANSPORT)
        draft.__dict__.update(_record_scope=torch.profiler.record_function, _validate_weights=True)
        tree, _ = transport_tree()
        exec(compile(tree, str(TRANSPORT)+':diagnostic-clone', 'exec'), draft.__dict__)
        original_digest = draft.digest
        def digest(value):
            require(_STATE['phase'] == 'warmup', 'Weight hash outside admitted warmup')
            _STATE['hash_calls'] += 1
            return original_digest(value)
        draft.digest = digest
        import sft31_w4_input_vjp_v1 as decode
        expected = base.read(PLAN)['represented_weight_sha256']
        close = draft.install_transport(owner, events, base.BASE/'model.safetensors', expected, decode.decode_weight)
        acquire = owner.acquire
        def observed_acquire(layer):
            with torch.profiler.record_function(f'packed_owner::acquire_layer_{layer}'):
                return acquire(layer)
        owner.acquire = observed_acquire
        _STATE.update(owner=owner, draft=draft, close=close)
        return owner
    base.subset_owner = subset
    try:
        base.rank_run(mode, output)
    finally:
        if 'owner' in _STATE:
            _STATE['close']()
        base.write(output/f'rank{os.environ["LOCAL_RANK"]}.overlap.json', {
            'mode':mode, 'profile_rank':PROFILE_RANK, 'ROI_records':_STATE['ROI_records'],
            'full_weight_D2H_hashes':_STATE['hash_calls'], 'warmup_layouts':list(_STATE['layouts'].values()),
            'transport':_STATE['owner'].packed_transport if 'owner' in _STATE else None,
            'profiler_options':{'record_shapes':False,'with_stack':False,'profile_memory':False},
            'source_sha256':{str(Path(__file__).resolve()):sha(__file__),str(PREVIOUS):sha(PREVIOUS),str(TRANSPORT):sha(TRANSPORT)},
            'diagnostic_timing':True,'training_quality':'unmeasured','whole_training_dram_gb_s':None})


def cpu_check(output):
    tree, counts = transport_tree()
    compile(tree, str(TRANSPORT)+':CPU-proof', 'exec')
    base = prepared()
    require(base.LENGTHS[1][2]==1024 and base.LENGTHS[2][2]==2047, 'Target geometry changed')
    require(case_geometry(1,2)==(2,1) and case_geometry(2,2)==(3,1), 'Retained fixture seed mapping changed')
    generated_case = next(n for n in ast.walk(base.generated_rank_AST) if isinstance(n, ast.For)
                         and isinstance(n.target, ast.Tuple) and [getattr(v,'id',None) for v in n.target.elts] == ['case','lengths'])
    fixture_statements = [generated_case.body[0]] + [n for n in generated_case.body
        if isinstance(n, ast.Assign) and isinstance(n.targets[0],ast.Name) and n.targets[0].id in ('tokens','generator')]
    require(len(fixture_statements)==3, 'Missing generated fixture/binding statements')
    from types import SimpleNamespace
    class Generator:
        def __init__(self,device):require(device=='cpu','Generated fixture must use CPU generator')
        def manual_seed(self,seed):self.seed=seed;return self
    generated_fixtures=[]
    for case,lengths in enumerate(base.LENGTHS):
        for rank in range(6):
            namespace={'torch':SimpleNamespace(Generator=Generator),'case':case,'lengths':lengths,
                'rank':rank,'_case_geometry':case_geometry}
            exec(compile(ast.fix_missing_locations(ast.Module(body=copy.deepcopy(fixture_statements),type_ignores=[])),
                '<actual-generated-fixture-statements>','exec'),namespace)
            origin_rank,origin_case=case_geometry(case,rank)
            require(namespace['generator'].seed==103+origin_rank+100*origin_case and namespace['tokens']==lengths[rank],
                    'Generated fixture seed/tokens differ from declared cohort')
            generated_fixtures.append({'case':case,'rank':rank,'tokens':namespace['tokens'],'seed':namespace['generator'].seed})
    import inspect
    src = inspect.getsource(trace_case)
    require('record_shapes=False' in src and 'with_stack=False' in src and 'profile_memory=False' in src, 'Tensor retention requested')
    guards=[n for n in ast.walk(tree) if isinstance(n,ast.If) and isinstance(n.test,ast.Name)
            and n.test.id=='_validate_weights']
    calls=[]
    for enabled in (True,False):
        namespace={'_validate_weights':enabled,'value':object(),'row':{'stem':'actual'},
            'checks':{},'expected_weight_sha256':{'actual':'represented'},
            'digest':lambda value:(calls.append(value) or 'represented')}
        exec(compile(ast.fix_missing_locations(ast.Module(body=guards,type_ignores=[])),
                     '<warmup-digest-CPU-test>','exec'),namespace)
        require(namespace['checks']==({'actual':'represented'} if enabled else {}),
                'Warmup-only hash reporting changed')
    require(len(calls)==1,'Digest guard performed a hidden ROI hash')
    # Mock the annotation seam: exact original arguments/results, one call each.
    original_torch=sys.modules.get('torch')
    marks=[]
    @contextmanager
    def mock_scope(name):
        marks.append(name);yield
    sys.modules['torch']=SimpleNamespace(profiler=SimpleNamespace(record_function=mock_scope))
    sentinels=[object() for _ in range(4)]
    forward_calls=[]; backward_calls=[]
    class Primitive:
        @staticmethod
        def forward(*args): forward_calls.append(args);return sentinels[2]
        @staticmethod
        def backward(*args): backward_calls.append(args);return sentinels[3]
    phase=_STATE['phase'];_STATE['phase']='profile_ROI'
    try:
        install_primitive_scopes(Primitive,'mock')
        ctx=SimpleNamespace();spec={'stem':'actual'}
        require(Primitive.forward(ctx,sentinels[0],sentinels[1],spec) is sentinels[2],
                'Annotation changed forward return')
        require(Primitive.backward(ctx,sentinels[0]) is sentinels[3],
                'Annotation changed VJP return')
        require(len(forward_calls)==len(backward_calls)==1 and forward_calls[0]==
                (ctx,sentinels[0],sentinels[1],spec) and backward_calls[0]==(ctx,sentinels[0]),
                'Annotation changed original invocation')
    finally:
        _STATE['phase']=phase
        if original_torch is None:sys.modules.pop('torch',None)
        else:sys.modules['torch']=original_torch
    report={'status':'CPU_PREPARATION_PASS_GPU_UNMEASURED','GPU_calls':0,'transport_AST_restored_exactly':True,
        'transport_changes':counts,'target_tokens':[base.LENGTHS[1][2],base.LENGTHS[2][2]],
        'target_CPU_generator_seeds':[205,206],'selected_rank':2,'case_input_requires_grad':True,
        'generated_case_loop_count':1,'generated_ROI_context_count':1,'generated_fixture_binding_dominates_generator':True,
        'executed_actual_generated_fixture_statements_all18':generated_fixtures,
        'digest_guard_true_once_false_zero':True,'primitive_annotations_preserve_one_original_call':True,
        'proof_scope':'Known original function seams compile; exact acquire AST restores after removing annotations and warmup digest guard. No model/framework/CUDA load.','source_sha256':{str(Path(__file__).resolve()):sha(__file__),str(PREVIOUS):sha(PREVIOUS),str(TRANSPORT):sha(TRANSPORT)}}
    base.write(output,report)


if __name__ == '__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run',action='store_true')
    parser.add_argument('--_rank',choices=('control','candidate'))
    parser.add_argument('--cpu-check',type=Path)
    parser.add_argument('--output',type=Path)
    args=parser.parse_args()
    sys.path.insert(0,str(HERE))
    if args.cpu_check: cpu_check(args.cpu_check)
    elif args._rank: rank_run(args._rank,args.output)
    elif args.run: prepared().controller(args.output)
    else: print(json.dumps({'status':'prepared_only','GPU_calls':0,'plan':str(PLAN)}))
