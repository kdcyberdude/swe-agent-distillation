"""Use the qualified host RPC executable in the fresh fork-run namespace."""
import ast
from contextlib import contextmanager
from copy import deepcopy
import hashlib
import json
import os
from pathlib import Path
import runpy


def sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def validate(spec):
    binding = spec['native_rpc_transport']
    reports = []
    for name in ('prototype_report', 'scale_report'):
        path = Path(binding[name])
        if sha(path) != binding[name + '_sha256']:
            raise ValueError('Native RPC evidence changed')
        reports.append(json.loads(path.read_text()))
    prototype, scale = reports
    report = prototype['CPU_report']
    if not (prototype['passed'] is True and report['passed'] is True
            and len(report['transport_cases']) == 22 and scale['passed'] is True
            and scale['actual_blocked_clients'] == 768 and scale['all_owned_waiters_reaped'] is True
            and scale['measured_totals_GiB']['Pss'] < 1):
        raise ValueError('Require accepted transport and actual768-client evidence')
    binary = Path(report['binary'])
    native = Path(__file__).with_name('inference_adk_qat_rpc_client.c')
    helper = Path(spec['prepared']) / 'fork_worker.py'
    if (sha(binary) != report['binary_sha256'] or not os.access(binary, os.X_OK)
            or sha(native) != report['native_source_sha256']
            or scale['binary_sha256'] != report['binary_sha256']
            or scale['native_source_sha256'] != report['native_source_sha256']
            or sha(helper) != report['original_source_sha256']
            or spec['prepared_sources_sha256']['fork_worker.py'] != report['original_source_sha256']):
        raise ValueError('Native RPC executable, source or original fork helper changed')
    return binary


def fork_tree(binary, expected):
    path = Path(__file__).with_name('inference_adk_qat_fork_run.py')
    if sha(path) != expected:
        raise ValueError('Original fork-run source changed')
    tree = ast.parse(path.read_text())
    original = deepcopy(tree)
    function = next(node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == 'episode_command')
    if len(function.body) != 1 or not isinstance(function.body[0], ast.Return):
        raise ValueError('Original task command body changed')
    value = function.body[0].value
    prefix = ast.parse('[sys.executable, str(helper)]', mode='eval').body.elts
    if not isinstance(value, ast.List) or ast.dump(ast.List(elts=value.elts[:2], ctx=ast.Load())) != ast.dump(ast.List(elts=prefix, ctx=ast.Load())):
        raise ValueError('Original Python RPC command prefix changed')
    before = value.elts[:2]
    value.elts[:2] = [ast.Constant(str(binary))]
    derived = deepcopy(ast.fix_missing_locations(tree))
    value.elts[:1] = before
    if ast.dump(tree, include_attributes=False) != ast.dump(original, include_attributes=False):
        raise ValueError('Undeclared fork-run source change')
    return derived, path


@contextmanager
def transport(spec):
    binary = validate(spec)
    tree, path = fork_tree(binary, spec['native_rpc_transport']['fork_source_sha256'])
    original = runpy.run_module

    def run_module(mod_name, init_globals=None, run_name=None, alter_sys=False):
        if mod_name != 'inference_adk_qat_fork_run':
            return original(mod_name, init_globals=init_globals, run_name=run_name, alter_sys=alter_sys)
        if init_globals is not None or run_name != '__main__' or alter_sys:
            raise ValueError('Unexpected fork-run namespace contract')
        namespace = dict(__name__='__main__', __file__=str(path))
        exec(compile(tree, '<pinned-fork-run-native-RPC>', 'exec'), namespace)
        return namespace

    runpy.run_module = run_module
    try:
        yield dict(binary=str(binary), binary_sha256=sha(binary),
                   exact_original_fork_AST_inverse=True, model_policy_changed=False)
    finally:
        runpy.run_module = original
