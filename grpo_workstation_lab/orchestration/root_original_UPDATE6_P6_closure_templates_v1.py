"""CPU source-only UPDATE6 closure and pending P6 fresh restore; no core imports."""
import ast
from dataclasses import dataclass
import hashlib
import json
import math
from pathlib import Path
from types import SimpleNamespace

LAB = Path(__file__).resolve().parents[1]
GROUP = LAB / 'experiments/FRESHHEADPP1THREEFASTAPI5ITER6'
PREPARED_SHA = 'b0e6800f3ae49139c5347b29fe0d5345d09b3332a447570b86a2d5f107200aa8'
OLD_UPDATE_SHA = '6f7794661c80d4898c47112a452651c55ce0556780685de73dffe7d643b42bb5'
OLD_RESTORE_SHA = 'ff22e0c4a7a97fa5cfcef34252002ece914a81a3f310a6ba0f20d6341f18fd5c'
UPDATE6_EPOCH = (735191, 8698210, '5382613862ce4140be4e19584ffefbc8')


def checked_tree(name, expected):
    path = LAB / 'orchestration' / name
    if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
        raise RuntimeError('Exact original closure source required')
    return ast.parse(path.read_text())


def original_function(path, name, namespace):
    node = next(node for node in ast.parse(path.read_text()).body if isinstance(node, ast.FunctionDef) and node.name == name)
    tree = ast.Module([ast.ImportFrom('__future__', [ast.alias('annotations')], 0), node], [])
    exec(compile(ast.fix_missing_locations(tree), '<ORIGINAL_CPU_METADATA_ONLY>', 'exec'), namespace)
    return namespace[name]


def geometry():
    path = GROUP / 'prepared_rollouts.json'
    if hashlib.sha256(path.read_bytes()).hexdigest() != PREPARED_SHA:
        raise RuntimeError('Exact original sixth prepared group required')
    paper = LAB.parent / 'benchmarks/resum_training.py'
    segment_node = next(node for node in ast.parse(paper.read_text()).body
        if isinstance(node, ast.ClassDef) and node.name == 'Segment')
    namespace = {'__name__': __name__, 'dataclass': dataclass, 'math': math}
    segment_tree = ast.Module([ast.ImportFrom('__future__', [ast.alias('annotations')], 0), segment_node], [])
    exec(compile(ast.fix_missing_locations(segment_tree), '<ORIGINAL_CPU_SEGMENT_METADATA_ONLY>', 'exec'), namespace)
    Segment = namespace['Segment']; records = json.loads(path.read_text())
    rollouts = [SimpleNamespace(task_id=r['task_id'], rollout_id=r['rollout_id'],
        segments=[Segment.from_dict(s) for s in r['segments']]) for r in records]
    schedule = original_function(paper, 'segment_schedule', {'math': math})
    parallel = original_function(LAB / 'adapters/qat_recomputed_serial_update_v11.py', 'parallel_segment_schedule',
        {'old': SimpleNamespace(resum=SimpleNamespace(segment_schedule=schedule, Segment=Segment))})
    denominators = original_function(paper, 'compaction_denominators', {})
    counts, intervals = denominators(rollouts)
    advantages = {(r.task_id, r.rollout_id): 1. for r in rollouts}
    schedules = [parallel(rollouts, advantages, rank=rank, world_size=6) for rank in range(6)]
    flat = [s for r in rollouts for s in r.segments]
    return {'calls': len(flat), 'actions': sum(counts.values()), 'nonempty_intervals': intervals,
        'per_rollout_calls': [len(r.segments) for r in rollouts],
        'rounds': [len(s) for s in schedules], 'real_calls': [sum(row[3] for row in s) for s in schedules],
        'dummy_calls': [sum(not row[3] for row in s) for s in schedules],
        'maximum_real_segment_tokens': max(len(s.input_ids) for s in flat),
        'per_rank_maximum_segment_tokens': [max(len(row[1].input_ids) for row in s if row[3]) for s in schedules],
        'first_full_call_tokens': len(flat[0].input_ids), 'first_full_call_actions': sum(flat[0].action_mask)}


def update6_tree(g):
    tree = checked_tree('root_close_actual_native_update5_v1.py', OLD_UPDATE_SHA)
    history = guard = 0
    mappings = {661005: UPDATE6_EPOCH[0], 7937652: UPDATE6_EPOCH[1],
        '067cda4052e34fbe9b588210db2d121e': UPDATE6_EPOCH[2], 5: 6, 8534: g['maximum_real_segment_tokens'],
        140: g['calls'], 48238: g['actions'], 'native-p4': 'native-p5', 'native-p5': 'native-p6'}
    for node in ast.walk(tree):
        if isinstance(node, ast.List) and len(node.elts) == 5 and all(isinstance(v, ast.Constant) for v in node.elts):
            if node.elts[-1].value == '7915dc29b6a4bfff31aa2e4d42e7782861f341aa9f423fda02819a19d099f992':
                node.elts.append(ast.Constant(PREPARED_SHA)); history += 1
        if isinstance(node, ast.BoolOp) and ast.unparse(node) == "row['rounds'] == 24 and row['real_segments'] == len(row['losses']) == (24, 24, 23, 23, 23, 23)[int(rank)]":
            node.values = ast.parse("row['rounds'] == 24 and row['real_segments'] == len(row['losses']) == (24,24,24,24,24,24)[int(rank)]", mode='eval').body.values
            guard += 1
        if isinstance(node, ast.Constant) and type(node.value) in (str, int):
            if node.value in mappings: node.value = mappings[node.value]
            elif type(node.value) is str:
                node.value = node.value.replace('UPDATE5', 'UPDATE6').replace('update5', 'update6').replace('RESTOREV6P5', 'RESTOREV6P6').replace('fifth', 'sixth').replace('five fresh', 'six fresh')
    if (history, guard) != (1, 1): raise RuntimeError('Exact history and rank-report boundaries required')
    return ast.fix_missing_locations(tree)


def P6_restore_tree(g):
    tree = checked_tree('root_close_actual_P5_fresh_restore_v1.py', OLD_RESTORE_SHA)
    mappings = {695481: ast.Name('PENDING_ACTUAL_P6_PID', ast.Load()), 8435714: ast.Name('PENDING_ACTUAL_P6_START', ast.Load()),
        '32680d9d89d9433b97c24ade46a45d2b': ast.Name('PENDING_ACTUAL_P6_INVOCATION', ast.Load()),
        '0afde901cc9ac80a487298d2ba77b5ab3f568f5fb9546b54f060bdaf895aa1ed': ast.Name('PENDING_ACTUAL_P6_ADAPTER_SHA', ast.Load()),
        '7915dc29b6a4bfff31aa2e4d42e7782861f341aa9f423fda02819a19d099f992': PREPARED_SHA,
        1597: g['first_full_call_tokens'], 295: g['first_full_call_actions'], 5: 6}
    remaining = 0
    for node in ast.walk(tree):
        if isinstance(node, ast.Dict):
            for key, value in zip(node.keys, node.values):
                if isinstance(key, ast.Constant) and key.value == 'remaining_training_iterations':
                    if value.value != 1: raise RuntimeError('Original remaining iteration boundary differs')
                    value.value = 0; remaining += 1
        if isinstance(node, ast.Constant) and type(node.value) in (str, int, float):
            if node.value in mappings:
                changed = mappings[node.value]
                if isinstance(changed, ast.Name):
                    node.__class__ = ast.Name; node.id = changed.id; node.ctx = ast.Load(); del node.value
                else: node.value = float(changed) if type(node.value) is float else int(changed) if type(node.value) is int else changed
            elif type(node.value) is str:
                node.value = node.value.replace('P5', 'P6').replace('UPDATE5', 'UPDATE6').replace('p5', 'p6').replace('fifth', 'sixth')
    if remaining != 1: raise RuntimeError('Exact final remaining-iteration field required')
    return ast.fix_missing_locations(tree)
