"""Default-off count-only successor of the qualified AV48 training route."""
import ast
import hashlib
import importlib.util
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
PREFIX = 'e2b-astra-25pct-sustained-resume-20261011'
PREP = HERE / (PREFIX + '-preparation-v1.json')
ADMITTED = HERE / (PREFIX + '-admitted-plan-v1.json')
PILOT = HERE / 'e2b_sft_critical_path_av_cache_resume_20261008.py'
CACHE = HERE / 'e2b_sft_critical_path_av_cache_config_resume_20261008.py'
UPDATES, PASSES, AV_CALLS = 432, 433, 15155


def require(value, message):
    if not value:
        raise ValueError(message)


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()


def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def replace_exact(source, changes):
    changed = source
    for before, after, count in changes:
        require(changed.count(before) == count and after not in changed, 'Counted seam: ' + before)
        changed = changed.replace(before, after)
    restored = changed
    for before, after, count in reversed(changes):
        require(restored.count(after) == count, 'Inverse seam: ' + after)
        restored = restored.replace(after, before)
    require(restored == source, 'Source inverse differs')
    return changed


def controller_source(source):
    node = next(n for n in ast.parse(source).body if isinstance(n, ast.FunctionDef) and n.name == 'main')
    original = ast.get_source_segment(source, node)
    changes = [
        ("HERE/f'e2b-sft-critical-path-av-cache-resume-20261008-{args.cache_arm}-preparation-v1.json'", 'PREP', 1),
        ("HERE/f'e2b-sft-critical-path-av-cache-resume-20261008-{args.cache_arm}-admitted-plan-v2.json'", 'ADMITTED', 1),
        ("index('--repeats')+1]=='6'", "index('--repeats')+1]=='432'", 1),
        ('from e2b_sft_critical_path_av_cache_config_resume_20261008 import configure as cached_configure', 'cached_configure = sustained_configure', 1),
        ("counts['saved_calls']==counts['reused_calls']==245", "counts['saved_calls']==counts['reused_calls']==15155", 1),
    ]
    return replace_exact(original, changes)


def fork_source(source):
    cache = load(CACHE, '_sustained_original_cache')
    changed = cache.fork_source(source)
    changed = replace_exact(changed, [('len(av_records) >= 245', 'len(av_records) >= 15155', 1)])
    restored = changed.replace('len(av_records) >= 15155', 'len(av_records) >= 245', 1)
    require(cache.inverse_source(restored) == source, 'Only cache count bound changed')
    return changed


def configure(text, mode, source_path, source_sha256):
    source = Path(source_path).read_text()
    require(hashlib.sha256(source.encode()).hexdigest() == source_sha256 and mode == 'mlp_window_capacity', 'Original SAC source/selector')
    cache = load(CACHE, '_sustained_original_selector')
    namespace = dict(selected_av=cache.selected_av)
    exec(compile(fork_source(source), str(source_path) + ':433_pass_AV_cache', 'exec'), namespace)
    contexts, metadata = namespace['configure'](text, mode)
    require(metadata['device_capacity_bytes'] > 28 * 2**30, 'Original SM120-only cache route')
    return contexts, metadata


def admission(plan_path):
    require(Path(plan_path).resolve() == ADMITTED, 'Exact root admitted plan required')
    prepared, plan = json.loads(PREP.read_text()), json.loads(ADMITTED.read_text())
    mutable = {'default_off', 'dispatch_admitted', 'hold_reason', 'source_sha256'}
    require(prepared['default_off'] and not prepared['dispatch_admitted'], 'Frozen default-off PREP')
    require(plan['default_off'] is False and plan['dispatch_admitted'] is True and plan['hold_reason'] is None, 'Explicit root admission required')
    require(set(plan) - set(prepared) == {'root_source_admission'}, 'Only root admission field may be added')
    for key, value in prepared.items():
        if key not in mutable:
            require(plan[key] == value, 'Protected preparation: ' + key)
    require(all(plan['source_sha256'].get(k) == v for k, v in prepared['source_sha256'].items()), 'Inherited sources cannot be removed/replaced')
    review = plan['root_source_admission']
    require(set(review) == {'path', 'sha256'} and plan['source_sha256'].get(review['path']) == review['sha256'], 'Root review must be pinned')
    return plan


def main():
    if '--run' not in sys.argv:
        print(json.dumps(dict(status='DEFAULT_OFF', framework_imports=0, GPU_calls=0)))
        return
    require('--plan' in sys.argv, 'Explicit plan required')
    plan = admission(sys.argv[sys.argv.index('--plan') + 1])
    for path, digest in plan['source_sha256'].items():
        require(sha(path) == digest, 'Frozen source changed: ' + path)
    sys.path[:0] = [str(HERE), str(HERE.parent)]
    pilot = load(PILOT, '_sustained_original_pilot')
    namespace = {**vars(pilot), '__file__': str(Path(__file__).resolve()), 'PREP': PREP,
                 'ADMITTED': ADMITTED, 'fork_source': fork_source, 'sustained_configure': configure}
    exec(compile(controller_source(PILOT.read_text()), str(__file__) + ':count_only_main', 'exec'), namespace)
    namespace['main']()


if __name__ == '__main__':
    main()
