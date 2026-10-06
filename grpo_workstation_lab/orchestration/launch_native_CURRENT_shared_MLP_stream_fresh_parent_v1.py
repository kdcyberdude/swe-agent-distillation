"""ROOT-only fresh CURRENT checkpoint restore with original storage and zero Step."""
import argparse
import ast
import copy
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys
from types import FunctionType, SimpleNamespace

import launch_resum_native_K6_restore_parent_v3 as original
import launch_resum_native_K6_update_parent_v4 as original_update

globals().update({name: value for name, value in vars(original).items() if not name.startswith('__')})
for _name, _value in vars(original).items():
    if isinstance(_value, FunctionType) and _value.__globals__ is vars(original):
        _function = FunctionType(_value.__code__, globals(), _value.__name__, _value.__defaults__, _value.__closure__)
        _function.__kwdefaults__ = _value.__kwdefaults__
        globals()[_name] = _function
sys.path[:0] = [str(G / 'adapters'), str(G / 'orchestration')]
import native_CURRENT_shared_MLP_stream_fresh_restore_worker_v1 as worker
import native_CURRENT_shared_MLP_stream_runtime_v1 as current
WORKER = Path(worker.__file__)
PARENT_PACKET = worker.RESTORE_PACKET
PORT = 29839
update = None


def source_pins():
    pins = dict(c.load(current.PACKET)['source_sha256'])
    for path in (Path(__file__), WORKER, Path(original.__file__),
                 G / 'tests/test_native_CURRENT_shared_MLP_stream_fresh_v1.py'):
        pins[str(path.resolve().relative_to(R))] = p.sha(path)
    pins[str(current.PACKET.relative_to(R))] = p.sha(current.PACKET)
    return dict(sorted(pins.items()))


def validate_manifest_without_writing(manifest):
    code = """import json,sys
from pathlib import Path
sys.path[:0]=[sys.argv[1],sys.argv[2]]
import native_CURRENT_shared_MLP_stream_fresh_restore_worker_v1 as restore
manifest=json.load(sys.stdin);expected=Path(sys.argv[3]);original=restore.controls.read_json
restore.controls.read_json=lambda path:manifest if Path(path).resolve()==expected else original(path)
restore.preflight(expected)
import torch
assert not torch.cuda.is_initialized()
print(json.dumps({'status':'actual_CURRENT_export_original_factory_fresh_CPU_preflight_pass','CUDA_initialized':False,'optimizer_steps':0}))
"""
    result = subprocess.run(['/usr/bin/python3', '-c', code, str(G / 'adapters'), str(G / 'orchestration'),
        str(Path(manifest['resource_request']['artifact_root']) / 'manifest.json')], input=json.dumps(manifest),
        capture_output=True, text=True, timeout=180,
        env={**os.environ, 'CUDA_VISIBLE_DEVICES': '', 'PYTHONDONTWRITEBYTECODE': '1',
            'PYTHONPATH': str(R / 'benchmarks/.venv/lib/python3.12/site-packages'),
            'OMP_NUM_THREADS': '2', 'MKL_NUM_THREADS': '2'})
    c.require(result.returncode == 0, 'Actual CURRENT CPU restore preflight failed: ' + result.stderr)
    return json.loads(result.stdout)


_build_tree = ast.parse(__import__('inspect').getsource(original.build))
_build_tree.body[0].name = '_original_build'
_counts = {'packet': 0, 'review': 0, 'runtime': 0, 'port_int': 0, 'port_arg': 0, 'manifest': 0}
class Bind(ast.NodeTransformer):
    def visit_Constant(self, node):
        changes = {'resum_native_K6_V6_restore_v1_CPU_candidate': ('packet', 'native_CURRENT_shared_MLP_stream_fresh_v1_CPU_candidate'),
            'resum_native_K6_V6_restore_v1_independent_source_review': ('review', 'native_CURRENT_shared_MLP_stream_fresh_v1_independent_source_review'),
            'resum_grpo_training_native_value_v6': ('runtime', current.DELTA['kind'])}
        if isinstance(node.value, str) and node.value in changes:
            key, node.value = changes[node.value]; _counts[key] += 1
        elif type(node.value) is int and node.value == 29803:
            _counts['port_int'] += 1; return ast.Name('PORT', ast.Load())
        elif node.value == '--master-port=29803':
            _counts['port_arg'] += 1
            return ast.BinOp(ast.Constant('--master-port='), ast.Add(), ast.Call(ast.Name('str', ast.Load()), [ast.Name('PORT', ast.Load())], []))
        return node
_build_tree = Bind().visit(_build_tree)
for _index, _node in enumerate(_build_tree.body[0].body):
    if isinstance(_node, ast.Assign) and ast.unparse(_node.targets[0]) == 'manifest':
        _build_tree.body[0].body[_index + 1:_index + 1] = ast.parse("manifest.update(CURRENT_update_manifest=current.checked(update_manifest_link) and update_manifest_link, fresh_execution_profile='original_factory25_original_V8_strict_COMMON_no_shared_readers', shared_backing_readers=0)\nmanifest['command'].insert(manifest['command'].index(str(R / 'benchmarks/.venv/bin/torchrun')), 'CUBLAS_WORKSPACE_CONFIG=:4096:8')").body
        _counts['manifest'] += 1; break
c.require(_counts == {'packet':1,'review':1,'runtime':1,'port_int':2,'port_arg':1,'manifest':1}, 'Exact original fresh parent seams required: ' + str(_counts))
exec(compile(ast.fix_missing_locations(_build_tree), __file__, 'exec'), globals())


def build(args):
    global update, update_manifest_link, PORT
    if args.update is None:
        c.require(not args.execute, 'Actual CURRENT export required')
        return None, {'status':'CPU_dry_actual_CURRENT_export_required', 'CUDA_initialized':False,
            'optimizer_steps':0,'launch_admitted':False}
    export = args.update.resolve(strict=True)
    update_manifest_path = export.parent / 'manifest.json'
    update_manifest_link = {'path':str(update_manifest_path), 'sha256':p.sha(update_manifest_path)}
    manifest = current.checked(update_manifest_link)
    arm = manifest['controlled_arm']
    c.require(manifest['kind'] == 'native_CURRENT_shared_MLP_stream_controlled_cycle_v1'
        and manifest['production_admission'] is False and manifest['campaign_counter_mutations'] == manifest['new_rollouts'] == 0
        and arm in ('baseline','candidate') and export == Path(manifest['resource_request']['artifact_root']) / 'updated',
        'Exact actual controlled CURRENT export required')
    expected = {'baseline':'RESUMNATIVEK6RESTOREV6CURRENTBASE1','candidate':'RESUMNATIVEK6RESTOREV6CURRENTFAST1'}
    c.require(args.id == expected[arm], 'Exact fresh namespace required')
    PORT = 29839 if arm == 'baseline' else 29840
    update = SimpleNamespace(REGISTRY=Path(manifest['admission_registry']), PACKET=current.PACKET)
    result, ready = _original_build(args)
    result['source_sha256'][str(update_manifest_path.relative_to(R))] = update_manifest_link['sha256']
    return result, ready


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--execute', action='store_true'); parser.add_argument('--parent-packet-sha')
    parser.add_argument('--id', required=True); parser.add_argument('--update', type=Path)
    for name in ('restore-review','V6-review','first-cycle'):
        parser.add_argument('--' + name, type=Path); parser.add_argument('--' + name + '-sha')
    args = parser.parse_args()
    for name in ('restore_review','V6_review','first_cycle'):
        path, digest = getattr(args,name), getattr(args,name + '_sha')
        c.require((path is None) == (digest is None), 'Explicit proof path and SHA pair required')
        setattr(args,name,None if path is None else {'path':str(path.resolve()),'sha256':digest})
    manifest, ready = build(args)
    print(json.dumps(execute(manifest,ready) if args.execute else {'manifest':manifest,**ready}),flush=True)


if __name__ == '__main__': main()
