"""Root-only fresh original authority for paid task46 prefix0-4 plus suffix5."""
import argparse
import ast
import copy
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import resource
import signal

HERE = Path(__file__).resolve().parent
PREFIX = 'baseline32k-small-grpo-cycle-'
SOURCE = HERE/(PREFIX+'admit-v8.py')


def write(name, value):
    path = HERE/(PREFIX+name+'-v11.json')
    with path.open('x') as stream:
        json.dump(value, stream, indent=2, allow_nan=False); stream.write('\n')
    return dict(path=str(path), bytes=path.stat().st_size,
                sha256=hashlib.sha256(path.read_bytes()).hexdigest())


def prepared():
    spec = importlib.util.spec_from_file_location('_original_root_task46_prefix_authority', SOURCE)
    prior = importlib.util.module_from_spec(spec); spec.loader.exec_module(prior)
    tree = ast.parse(SOURCE.read_text())
    node = copy.deepcopy(next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == 'admit'))
    before = ast.parse("assert 'resume_epoch' not in prep['baseline_binding']").body[0]
    after = ast.parse("assert prep['baseline_binding']['resume_epoch']['retained_indices'] == [0,1,2,3,4] and prep['baseline_binding']['resume_epoch']['new_indices'] == [5]").body[0]
    count = 0
    for i, statement in enumerate(node.body):
        if ast.dump(statement) == ast.dump(before):
            node.body[i] = after; count += 1
    assert count == 1

    class Routes(ast.NodeTransformer):
        def visit_Constant(self, item):
            if isinstance(item.value, str):
                value = (item.value.replace('-v8', '-v11').replace('-v7.py', '-v11.py')
                    .replace('task43', 'task46').replace('TRAIN43', 'TRAIN46').replace('rich_3675', 'requests_7309')
                    .replace('7cb07e8147469a56f4233136be8e10df024e102d32e4e351d14882b851b72f70',
                             'cf8f38184e2a3d4d4f89ef7028c27fe80b09e5ffe912f19f37585899d368c089')
                    .replace('no actor rows reused', 'paid0-4 retained with original acting identities; only5 new')
                    .replace('collect all six original seeds', 'retain paid0-4 and collect only original index5/seed731736'))
                return ast.copy_location(ast.Constant(value), item)
            return item

    node = ast.fix_missing_locations(Routes().visit(node))
    namespace = dict(vars(prior), write=write)
    exec(compile(ast.Module(body=[node], type_ignores=[]), str(SOURCE)+':task46-prefix04-authority-metadata', 'exec'), namespace)
    return namespace['admit']


def admit():
    return prepared()()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__); parser.add_argument('--admit', action='store_true')
    if not parser.parse_args().admit:
        print('{"default_off":true,"authority_issued":false,"GPU_calls":0}')
    else:
        assert os.sched_getaffinity(0) == {46} and os.environ.get('CUDA_VISIBLE_DEVICES') == ''
        resource.setrlimit(resource.RLIMIT_AS, (512*2**20,512*2**20)); signal.alarm(60)
        # Root mints only when immediate exclusive dispatch is ready (<60s).
        admit()
