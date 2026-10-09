"""Prepared-only ABBA screen: current packed owner versus one-ahead packed packet.

No profiler, full model, optimizer, quality evaluation or automatic GPU admission.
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
import statistics
import sys
import threading
import time
from types import MethodType

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
TRACE = HERE / 'sft31_packed_overlap_trace_v2.py'
PROTOTYPE = HERE / 'sft31_packed_one_ahead_v1.py'
PLAN = HERE / 'sft31-packed-one-ahead-screen-v1-plan.json'
ABBA = ('control', 'candidate', 'candidate', 'control')
STATE = {'phase': 'outside_ROI', 'hash_calls': 0, 'ROI_records': [], 'stop': False,
         'collective_issue_ledger': [], 'collective_originals': {}}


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


def geometry(case, rank):
    if case == 0:
        return rank, 0
    block = (case - 1) // 4
    return (rank if block % 2 == 0 else (0, 1, 3, 2, 4, 5)[rank]), 1


def begin_case(case):
    STATE['case'] = case
    STATE['phase'] = 'warmup' if case == 0 else 'timed_ROI'
    STATE['draft']._validate_weights = case == 0
    STATE['arm'] = 'warmup' if case == 0 else ABBA[(case - 1) % 4]
    STATE['owner'].packed_prefetch.begin_case(case == 0 or STATE['arm'] == 'candidate')


def install_collective_observers(dist):
    """Metadata only, no tensor references, stream changes or additional collectives."""
    depth = threading.local()
    for name in ('all_gather_into_tensor', 'all_gather_single', 'reduce_scatter_single'):
        original = getattr(dist, name)
        STATE['collective_originals'][name] = original
        def observed(*args, _name=name, _original=original, **kwargs):
            active = STATE['phase'] in ('warmup', 'timed_ROI') and not getattr(depth, 'active', False)
            if active:
                group = kwargs.get('group') or dist.group.WORLD
                output = args[0] if args else kwargs.get('output_tensor', kwargs.get('output'))
                inputs = args[1] if len(args) > 1 else kwargs.get('input_tensor', kwargs.get('input'))
                require(output is not None and inputs is not None, 'Collective metadata seam changed')
                STATE['collective_issue_ledger'].append({'case': STATE['case'], 'arm': STATE['arm'],
                    'operation': 'reduce_scatter' if 'reduce_scatter' in _name else 'all_gather',
                    'group': group.group_name, 'async_op': kwargs.get('async_op', False),
                    'input_bytes': inputs.numel() * inputs.element_size(),
                    'output_bytes': output.numel() * output.element_size(),
                    'thread': threading.get_ident()})
            previous = getattr(depth, 'active', False)
            depth.active = True
            try:
                return _original(*args, **kwargs)
            finally:
                depth.active = previous
        setattr(dist, name, observed)


def after_pre_backward(state, layer_ids, result):
    layers = [layer_ids[id(module)] for module in state._modules if id(module) in layer_ids]
    require(len(layers) <= 1, 'FSDP callback combined the admitted layer boundaries')
    if layers:
        STATE['owner'].packed_prefetch.after_fsdp_pre_backward(layers[0])
    return result


@contextmanager
def screen_case(rank, case, output):
    import torch
    import torch.distributed as dist
    before = STATE['hash_calls']
    start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    start.record()
    wall = time.perf_counter()
    yield
    elapsed = time.perf_counter() - wall  # Original ROI already ends with current-device synchronize.
    end.record(); end.synchronize()
    delta = STATE['hash_calls'] - before
    require(delta == (13 if case == 0 else 0), 'Warmup-only represented-weight observer violated')
    # All ranks issue this fixed reduction AFTER ROI and before any next case.
    maximum = torch.tensor([elapsed], device='cuda', dtype=torch.float64)
    dist.all_reduce(maximum, op=dist.ReduceOp.MAX)
    max_rank_wall = maximum.item()
    record = {'case': case, 'arm': STATE['arm'], 'tokens': STATE['tokens'],
        'block': None if case == 0 else (case - 1) // 4,
        'local_wall_seconds': elapsed, 'common_max_rank_wall_seconds': max_rank_wall,
        'current_compute_stream_elapsed_seconds': start.elapsed_time(end) / 1000,
        'full_weight_D2H_hashes': delta, 'profiled': False,
        'scope': 'Two real layers forward + checkpoint replay + backward + owner end + device synchronize; no exports/reductions'}
    STATE['ROI_records'].append(record)
    STATE['phase'] = 'outside_ROI'
    if case and case % 4 == 0:
        rows = STATE['ROI_records'][-4:]
        control = statistics.median(r['common_max_rank_wall_seconds'] for r in rows if r['arm'] == 'control')
        candidate = statistics.median(r['common_max_rank_wall_seconds'] for r in rows if r['arm'] == 'candidate')
        record['block_decision'] = {'control_median_seconds': control, 'candidate_median_seconds': candidate,
            'candidate_time_ratio': candidate / control,
            'early_stop_not_faster': candidate >= control}
        if candidate >= control:
            STATE['stop'] = True


def transport_tree(source):
    """Clone exact original acquisition math; replace only packet availability."""
    tree = ast.parse(source.read_text())
    guards, replaces, inserts = 0, 0, 0
    for node in ast.walk(tree):
        if not isinstance(node, ast.FunctionDef) or node.name != 'install_transport':
            continue
        index = next(i for i, n in enumerate(node.body) if isinstance(n, ast.Assign)
                     and ast.unparse(n.targets[0]) == 'transport')
        node.body[index+1:index+1] = ast.parse(
            '_prefetch = _OneAhead(owner, resident, descriptors, events, torch, dist)\nowner.packed_prefetch = _prefetch').body
        inserts += 1
        acquire = next(n for n in node.body if isinstance(n, ast.FunctionDef) and n.name == 'acquire')
        result = []
        for statement in acquire.body:
            text = ast.unparse(statement)
            if text == 'gathered = local.new_empty(WORLD * local_bytes)':
                result.extend(ast.parse('gathered = _prefetch.acquire_packet(layer, local, WORLD)').body)
                replaces += 1
            elif text.startswith('dist.all_gather_into_tensor(gathered, local)'):
                replaces += 1
                continue
            else:
                if isinstance(statement, ast.For):
                    body = []
                    for item in statement.body:
                        if ast.unparse(item).startswith(('actual = digest(value)', 'assert actual ==', "checks[row['stem']] = actual")):
                            body.append(ast.If(test=ast.Name(id='_validate_weights',ctx=ast.Load()), body=[item],orelse=[]))
                            guards += 1
                        else:
                            body.append(item)
                    statement.body = body
                result.append(statement)
        acquire.body = result
        close = next(n for n in node.body if isinstance(n, ast.FunctionDef) and n.name == 'close')
        close.body.insert(0, ast.parse("transport['prefetch'] = _prefetch.close()").body[0])
    require((guards,replaces,inserts) == (3,2,1), 'Original transport seam changed')
    return ast.fix_missing_locations(tree)


def prepared():
    trace = load('one_ahead_existing_trace', TRACE)
    trace.PLAN = PLAN
    base = trace.prepared()
    base.PLAN, base.__file__ = PLAN, str(Path(__file__).resolve())
    first, second, third = base.LENGTHS
    base.LENGTHS = (first,) + tuple(second if block % 2 == 0 else third for block in range(4) for _ in ABBA)
    rank = copy.deepcopy(base.generated_rank_AST)
    index = next(i for i,n in enumerate(rank.body) if ast.unparse(n)=='torch.cuda.set_device(rank)')
    rank.body[index+1:index+1] = ast.parse(
        'require(torch.version.cuda is not None and tuple(map(int,torch.version.cuda.split(".")[:2])) >= (12,3), "CUDA12.3+ launch ordering required")\n'
        'require(torch.cuda.nccl.version() >= (2,26,0), "NCCL2.26+ implicit launch ordering required")').body
    index = next(i for i,n in enumerate(rank.body) if isinstance(n,ast.Assign)
                 and ast.unparse(n.targets[0]) == 'events')
    rank.body[index:index] = ast.parse('_install_collective_observers(dist)').body
    pre = next(n for n in ast.walk(rank) if isinstance(n,ast.FunctionDef) and n.name == 'pre_backward')
    old = pre.body[-1]
    require(isinstance(old,ast.Return) and ast.unparse(old.value)=='old_pre(state, *args, **kwargs)', 'Post-FSDP seam changed')
    pre.body[-1:] = ast.parse('_result = old_pre(state, *args, **kwargs)\nreturn _after_pre_backward(state, layer_ids, _result)').body
    loop = next(n for n in ast.walk(rank) if isinstance(n,ast.For) and isinstance(n.target,ast.Tuple)
                and [getattr(v,'id',None) for v in n.target.elts] == ['case','lengths'])
    begin = next(i for i,n in enumerate(loop.body) if isinstance(n,ast.If) and ast.unparse(n.test)=='owner'
                 and 'owner.begin_backward_step' in ast.unparse(n))
    loop.body[begin:begin] = ast.parse('_begin_case(case)').body
    loop.body.extend(ast.parse('if _STATE["stop"]:\n    break').body)
    base.generated_rank_AST = copy.deepcopy(rank)
    base.__dict__.update(_STATE=STATE,_trace_case=screen_case,_case_geometry=geometry,
        _begin_case=begin_case,_after_pre_backward=after_pre_backward,
        _install_collective_observers=install_collective_observers)
    exec(compile(ast.fix_missing_locations(ast.Module(body=[rank],type_ignores=[])),
        str(Path(__file__).resolve())+':original-rank-clone','exec'),base.__dict__)
    # Reuse the tested guardian/lease/cleanup; one fresh group hosts BOTH arms.
    original_tree=ast.parse(base.PREVIOUS.read_text()) if hasattr(base,'PREVIOUS') else ast.parse(trace.PREVIOUS.read_text())
    controller=copy.deepcopy(next(n for n in original_tree.body if isinstance(n,ast.FunctionDef) and n.name=='controller'))
    for node in ast.walk(controller):
        if isinstance(node,ast.Constant) and type(node.value) is int:
            node.value={18:16,280:110,48:32,8192:6400}.get(node.value,node.value)
        if isinstance(node,ast.Constant) and isinstance(node.value,str):
            node.value=node.value.replace('at most18 cores','at most16 cores').replace('280-second','110-second').replace('48GiB','32GiB').replace('8GiB','6400MiB')
        if isinstance(node,ast.For) and isinstance(node.target,ast.Name) and node.target.id=='mode':
            node.iter=ast.Tuple(elts=[ast.Constant('screen')],ctx=ast.Load())
        if isinstance(node,ast.Assign) and ast.unparse(node.targets[0])=='command':
            node.value.elts.insert(6,ast.Constant('--'))
    try_block=next(n for n in controller.body if isinstance(n,ast.Try))
    comparison_start=next(i for i,n in enumerate(try_block.body) if isinstance(n,ast.ImportFrom)
                          and n.module=='safetensors.torch')
    try_block.body[comparison_start:] = ast.parse('_finalize_screen(output, peak_rss, peak_board_delta, time.monotonic()-started)').body
    base.__dict__['_finalize_screen']=finalize_screen
    exec(compile(ast.fix_missing_locations(ast.Module(body=[controller],type_ignores=[])),
        str(Path(__file__).resolve())+':guardian-clone','exec'),base.__dict__)
    base.generated_controller_AST=controller
    return base


def rank_run(output):
    prototype=load('packed_one_ahead',PROTOTYPE)
    prototype.validate_environment()
    base=prepared()
    subset=base.subset_owner
    def installed(helper,policy,events):
        import torch
        owner=subset(helper,policy,events)
        draft=type(sys)('packed_one_ahead_transport')
        draft.__file__=str(base.HERE/'sft31-packed-layer-owner-v1.draft.py')
        draft.__dict__.update(_OneAhead=prototype.OneAhead,_validate_weights=True)
        exec(compile(transport_tree(Path(draft.__file__)),draft.__file__+':prefetch-clone','exec'),draft.__dict__)
        original_digest=draft.digest
        def digest(value):
            require(STATE['phase']=='warmup','Full weight hash outside warmup')
            STATE['hash_calls']+=1
            return original_digest(value)
        draft.digest=digest
        import sft31_w4_input_vjp_v1 as decode
        close=draft.install_transport(owner,events,base.BASE/'model.safetensors',base.read(PLAN)['represented_weight_sha256'],decode.decode_weight)
        STATE.update(owner=owner,draft=draft,close=close)
        return owner
    base.subset_owner=installed
    try:
        base.rank_run('candidate',output)
    finally:
        if STATE['collective_originals']:
            import torch.distributed as dist
            for name,original in STATE['collective_originals'].items():
                setattr(dist,name,original)
        if 'owner' in STATE:
            STATE['close']()
        base.write(output/f'rank{os.environ["LOCAL_RANK"]}.screen.json',{
            'ROI_records':STATE['ROI_records'],'full_weight_D2H_hashes':STATE['hash_calls'],
            'collective_issue_ledger':STATE['collective_issue_ledger'],
            'transport':STATE['owner'].packed_transport if 'owner' in STATE else None,
            'early_stopped_not_faster':STATE['stop'],'profiled':False,'training_quality':'unmeasured',
            'common_environment':{name:os.environ.get(name) for name in
                ('NCCL_LAUNCH_ORDER_IMPLICIT','NCCL_LAUNCH_RACE_FATAL','TORCH_NCCL_BLOCKING_WAIT')},
            'source_sha256':{str(p):sha(p) for p in (Path(__file__).resolve(),PROTOTYPE,TRACE)}})


def finalize_screen(output,peak_rss,peak_board_delta,elapsed):
    base=load('one_ahead_comparison_original',HERE/'sft31_layer_owner_checkpoint_probe_v1.py')
    from safetensors.torch import load_file
    screens=[base.read(output/'screen'/f'rank{rank}.screen.json') for rank in range(6)]
    signatures=[[(r['case'],r['arm'],r['common_max_rank_wall_seconds']) for r in s['ROI_records']] for s in screens]
    require(all(signature==signatures[0] for signature in signatures),'All-rank screen schedule/timing diverged')
    orders=[[{k:v for k,v in row.items() if k!='thread'} for row in s['collective_issue_ledger']] for s in screens]
    require(all(order==orders[0] for order in orders),'Actual all-rank collective issue order/metadata diverged')
    comparisons=[]
    for a,b in ((1,2),(5,6)):
        if b>signatures[0][-1][0]:continue
        for rank in range(6):
            result=base.read(output/'screen'/f'rank{rank}.result.json')
            require(result['cases'][a]['initial_adapter_sha256']==result['cases'][b]['initial_adapter_sha256'],'Common adapter state changed')
            x,y=[load_file(str(output/'screen'/f'rank{rank}.case{case}.safetensors')) for case in (a,b)]
            require(x.keys()==y.keys(),'Missing numerical diagnostic tensor')
            metrics={name:base.tensor_summary(y[name],x[name],'output' if name=='output' else 'gradient') for name in x}
            comparisons.append({'rank':rank,'control_case':a,'candidate_case':b,'metrics':metrics,
                'old_numerical_diagnostic_pass':all(m['numerically_qualified'] for m in metrics.values())})
    blocks=[r['block_decision']|{'block':r['block'],'tokens_on_GPU2':r['tokens']} for r in screens[2]['ROI_records'] if 'block_decision' in r]
    base.write(output/'comparison.json',{'schema':'sft31_packed_one_ahead_screen_v1','blocks':blocks,
        'comparisons':comparisons,'tolerances_predeclared_diagnostic_only':base.TOLERANCE,
        'early_stopped_not_faster':screens[0]['early_stopped_not_faster'],
        'actual_all_rank_collective_issue_order_matches':True,
        'peak_summed_native_rss_bytes':peak_rss,'peak_board_increment_mib':peak_board_delta,
        'elapsed_parent_seconds':elapsed,'scope':'Unprofiled two-layer ABBA synthetic-VJP screen only; no full60/SFT speed/quality promotion',
        'training_quality':'unmeasured','whole_training_dram_gb_s':None,'PCIe_wire_GB_s':None})


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run',action='store_true')
    parser.add_argument('--_rank',choices=('screen',))
    parser.add_argument('--output',type=Path)
    args=parser.parse_args()
    sys.path.insert(0,str(HERE))
    if args._rank:rank_run(args.output)
    elif args.run:
        os.environ['NCCL_LAUNCH_ORDER_IMPLICIT']='1'
        os.environ['NCCL_LAUNCH_RACE_FATAL']='1'
        load('prefetch_env_check',PROTOTYPE).validate_environment()
        prepared().controller(args.output)
    else:print(json.dumps({'status':'prepared_only','GPU_calls':0,'plan':str(PLAN)}))
