"""Default-off432-update AV-cache route with exact gradient scheduling V2."""
import ast
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import sys
import time

HERE = Path(__file__).resolve().parent
PREFIX = 'e2b-astra-gpu-gradient-validation-resume-20261011'
PREP = HERE / (PREFIX + '-sustained432-PREP-v1.json')
ADMITTED = HERE / (PREFIX + '-sustained432-admitted-v1.json')
PILOT = HERE / 'e2b_sft_critical_path_av_cache_resume_20261008.py'
CACHE = HERE / 'e2b_sft_critical_path_av_cache_config_resume_20261008.py'


def require(value, message):
    if not value:
        raise ValueError(message)


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1 << 20), b''):
            digest.update(block)
    return digest.hexdigest()


def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def integration():
    return load(HERE / (PREFIX + '-integration-v1.py'), '_gradient_route_integration')


def pilot_main(source):
    node = next(n for n in ast.parse(source).body if isinstance(n, ast.FunctionDef) and n.name == 'main')
    original = ast.get_source_segment(source, node)
    route = integration()
    changed = route.replace_exact(original, [
        ("HERE/f'e2b-sft-critical-path-av-cache-resume-20261008-{args.cache_arm}-preparation-v1.json'", 'PREP'),
        ("HERE/f'e2b-sft-critical-path-av-cache-resume-20261008-{args.cache_arm}-admitted-plan-v2.json'", 'ADMITTED'),
        ("index('--repeats')+1]=='6'", "index('--repeats')+1]=='432'"),
        ('from e2b_sft_critical_path_av_cache_config_resume_20261008 import configure as cached_configure', 'cached_configure = scheduled_configure'),
        ("counts['saved_calls']==counts['reused_calls']==245", "counts['saved_calls']==counts['reused_calls']==15155"),
    ])
    return route.witness_source(changed)


def fork_source(source):
    cache = load(CACHE, '_gradient_original_cache')
    changed = cache.fork_source(source)
    require(changed.count('len(av_records) >= 245') == 1, 'Original AV call bound')
    changed = changed.replace('len(av_records) >= 245', 'len(av_records) >= 15155')
    require(cache.inverse_source(changed.replace('len(av_records) >= 15155', 'len(av_records) >= 245')) == source,
            'Only original433-pass cache bound change')
    return changed


def configure(text, mode, source_path, source_sha256):
    source = Path(source_path).read_text()
    require(hashlib.sha256(source.encode()).hexdigest() == source_sha256 and mode == 'mlp_window_capacity', 'Original SAC source/selector')
    cache = load(CACHE, '_gradient_original_selector')
    namespace = dict(selected_av=cache.selected_av)
    exec(compile(fork_source(source), str(source_path) + ':433_pass_AV_cache', 'exec'), namespace)
    contexts, metadata = namespace['configure'](text, mode)
    require(metadata['device_capacity_bytes'] > 28 * 2**30, 'Original SM120 cache route')
    return contexts, metadata


def admission(path):
    require(path is not None and Path(path).resolve() == ADMITTED, 'Exact root gradient screen admission required')
    prepared, plan = json.loads(PREP.read_text()), json.loads(ADMITTED.read_text())
    require(prepared['default_off'] is True and prepared['dispatch_admitted'] is False, 'Default-off preparation')
    require(plan['default_off'] is False and plan['dispatch_admitted'] is True and plan['hold_reason'] is None, 'Explicit root admission')
    require(set(plan) - set(prepared) == {'root_source_admission'}, 'Only root admission field')
    for key, value in prepared.items():
        if key not in ('default_off', 'dispatch_admitted', 'hold_reason', 'source_sha256'):
            require(plan[key] == value, 'Protected screen field: ' + key)
    require(all(plan['source_sha256'].get(k) == v for k, v in prepared['source_sha256'].items()), 'Inherited source pins')
    review = plan['root_source_admission']
    require(set(review) == {'path', 'sha256'} and plan['source_sha256'].get(review['path']) == review['sha256'], 'Pinned root review')
    return plan


def main():
    if '--run' not in sys.argv:
        print('{"status":"DEFAULT_OFF","framework_imports":0,"GPU_calls":0}')
        return
    require('--plan' in sys.argv and '--output' in sys.argv, 'Explicit root plan/output')
    path = Path(sys.argv[sys.argv.index('--plan') + 1])
    output = Path(sys.argv[sys.argv.index('--output') + 1])
    plan = admission(path)
    for filename, digest in plan['source_sha256'].items():
        require(sha(filename) == digest, 'Frozen source changed: ' + filename)
    sys.path[:0] = [str(HERE), str(HERE.parent)]
    pilot = load(PILOT, '_gradient_cache_pilot')
    route_module = integration()
    route = route_module.Route(plan, load)
    rendered = pilot_main(PILOT.read_text())
    require(hashlib.sha256(rendered.encode()).hexdigest() == plan['gradient_validation']['rendered_pilot_main_sha256'], 'Pilot route+metadata source pin')
    namespace = {**vars(pilot), '__file__': str(Path(__file__).resolve()), 'PREP': PREP, 'ADMITTED': ADMITTED,
                 'fork_source': fork_source, 'scheduled_configure': configure, 'load': route.load,
                 'gradient_fork_count': route.count, 'gradient_fork_summary': route.summary}
    exec(compile(rendered, str(__file__) + ':gradient432_cache_main', 'exec'), namespace)
    completed = False
    began = time.monotonic()
    try:
        namespace['main']()
        require(route.calls == 1, 'Actual final pointer SFT interception occurred exactly once')
        completed = True
    finally:
        route.restore()
        output.mkdir(parents=True, exist_ok=True)
        rank = int(os.environ['LOCAL_RANK'])
        witness = dict(schema='e2b_gradient_scheduling_route_runtime_v1', rank=rank, completed=completed,
                       plan_sha256=sha(path), entry_sha256=sha(__file__), loader_hooks_restored=route.restored,
                       gradient_validation_scheduling_fork=route.summary(), loaded=route.loaded,
                       rendered_pilot_main_sha256=hashlib.sha256(rendered.encode()).hexdigest(),
                       seconds=time.monotonic()-began, automatic_promotion=False)
        with (output / f'gradient-validation-runtime-rank{rank}.json').open('x') as stream:
            json.dump(witness, stream, indent=2, allow_nan=False)


if __name__ == '__main__':
    main()
