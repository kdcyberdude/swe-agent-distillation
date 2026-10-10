"""Default-off source preparation for one original ACTING request; no actor launch."""
import argparse
import ast
import copy
import hashlib
import json
from pathlib import Path

ROOT = Path('/home/kd/Desktop/proj/gemma_swe')
H = ROOT / 'benchmarks/training_perf/research'
SELECTION = H / 'grpo31_v5_native_trace_runtime_admission_selection_resume_20261009_v1.py'
SELECTION_SHA = '10cc231518bdebebde191b33b3c95923fcd52da485282892e9fbade3a07b3827'
INPUTS = {
    'grounded': (ROOT / 'grpo_workstation_lab/adapters/fresh_grounded_K6_capture_runner_v1.py', '2c768996f01d89b348b9970f898e6c2407b5c26fbb35a91d9e1e6cc408486e74'),
    'serving': (ROOT / 'benchmarks/.venv/lib/python3.12/site-packages/vllm/entrypoints/openai/chat_completion/serving.py', 'ea1f76074a9587c8054f54d30a6ba748b6a5fc4d90dd82c801504505c1da1f92'),
    'overlay': (H / 'grpo31_v5_native_trace_overlay_resume_20261009_v2.py', '0c4e06e6ba752e925fade0930d85962e8c06834b0be7ca6ac1bd3078515841c1'),
}
CAPS = dict(max_actions=64, max_seconds=30, max_trace_bytes=256 * 2**20,
            fixed_host_buffer_bytes=64 * 2**10, host_event_entries=1536)


def require(ok, message):
    if not ok:
        raise ValueError(message)


def pinned(path, digest):
    before = path.stat()
    require(path.is_file() and not path.is_symlink() and before.st_size <= 2**20,
            'Bounded regular source input')
    raw = path.read_bytes()
    after = path.stat()
    require((after.st_dev, after.st_ino, after.st_size, after.st_mtime_ns, after.st_ctime_ns)
            == (before.st_dev, before.st_ino, before.st_size, before.st_mtime_ns, before.st_ctime_ns)
            and hashlib.sha256(raw).hexdigest() == digest,
            'Exact stable source pin')
    return raw


def selection_tools():
    namespace = {'__name__': 'private_original_ACTING_selection', '__file__': str(SELECTION)}
    exec(compile(pinned(SELECTION, SELECTION_SHA), str(SELECTION), 'exec'), namespace)
    return namespace


def grounded_tree(original):
    """Hook the already guarded HTTP AST, preserving the original ModelGuard."""
    tree = copy.deepcopy(original)
    matches = 0
    marker = '_trace_http_tree(tree)'
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef) and node.name == 'install_capture':
            for index, item in enumerate(node.body):
                if ast.unparse(item) == 'tree = ModelGuard().visit(tree)':
                    node.body.insert(index + 1, ast.parse('tree = ' + marker).body[0])
                    matches += 1
                    break
    require(matches == 1, 'One post-ModelGuard diagnostic HTTP AST seam')
    inverse = copy.deepcopy(tree)
    for node in ast.walk(inverse):
        if isinstance(node, ast.FunctionDef) and node.name == 'install_capture':
            node.body = [item for item in node.body if ast.unparse(item) != 'tree = ' + marker]
    require(ast.dump(inverse, include_attributes=False) == ast.dump(original, include_attributes=False),
            'Whole grounded HTTP producer inverse')
    return ast.fix_missing_locations(tree)


def compose_sources():
    """Return private AST snapshots only; callbacks/site/supervisor remain root-held."""
    tools = selection_tools()
    original = {name: ast.parse(pinned(path, digest), filename=str(path))
                for name, (path, digest) in INPUTS.items()}
    return {
        'grounded': grounded_tree(original['grounded']),
        'serving': tools['serving_tree'](original['serving']),
        'overlay': tools['registered_overlay_tree'](original['overlay']),
    }


def request_selection(row, body, prompt_ids, external_id, authority, engine_inputs=1):
    """Pure exact-body/phase/rendered-ID join, without tokenizer, file or GPU work."""
    tools = selection_tools()
    marker = tools['phase_marker'](row, body, authority)
    if marker is None:
        return None
    return tools['rendered_selection'](marker, body, prompt_ids, external_id,
                                       authority, engine_inputs)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.parse_args()
    print(json.dumps(dict(status='DEFAULT_OFF_SOURCE_PREPARATION', dispatch_ready=False,
                          actor_launches=0, GPU_calls=0, source_reads=0)))


if __name__ == '__main__':
    main()
