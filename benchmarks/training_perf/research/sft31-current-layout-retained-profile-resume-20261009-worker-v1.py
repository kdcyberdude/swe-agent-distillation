"""Default-off passive update6 observer of the qualified immutable-layout candidate."""
import argparse
import ast
from contextlib import contextmanager
import hashlib
import importlib.util
import inspect
import json
import os
from pathlib import Path
import resource
import time

import sft31_current_cached6_profile_resume_20261009_v2 as observer

HERE, ROOT = observer.HERE, observer.ROOT
require, read, sha, write = observer.require, observer.read, observer.sha, observer.write
PREFIX = 'sft31-current-layout-retained-profile-resume-20261009-'
PREP, AP = (HERE/(PREFIX+x+'-v1.json') for x in ('preparation', 'admitted-plan'))
ENTRY = Path(__file__).resolve()
LABEL = 'sft31_current_layout_retained_update6_profile_resume_20261009_v1'
LAYOUT_PREFIX = 'sft31-current-cached6-layout-reuse-resume-20261009-'
HELPER = HERE/(LAYOUT_PREFIX+'helper-v1.py')
spec = importlib.util.spec_from_file_location('original_current_layout_worker', HERE/(LAYOUT_PREFIX+'worker-v1.py'))
layout = importlib.util.module_from_spec(spec); spec.loader.exec_module(layout)
_HELPERS = None


def helpers():
    global _HELPERS
    if _HELPERS is None:
        scope = dict(require=require, hashlib=hashlib, Path=Path, time=time, os=os, json=json,
            contextmanager=contextmanager, prior=observer.basis, ADMITTED=AP,
            MLP_NAMES=tuple(f'text_model.layers.{i}.mlp' for i in range(60)),
            ANNOTATION_SELECTOR='Original module/native/FSDP scalar observers; current immutable CPU layout helper stays active; no scheduler/stream changes')
        sources = observer.observation_sources()
        for name, source in sources.items(): exec(compile(source, str(ENTRY)+':'+name, 'exec'), scope)
        _HELPERS = {name: scope[name] for name in sources}
        scope['fork_source'] = instrument_source
    return _HELPERS


def instrument_source(source):
    current = observer.basis.initializer_only_source(source)
    changed = helpers()['fork_source'](current)
    require(helpers()['inverse_source'](changed) == current, 'Entire current row-only observation inverse')
    return changed


def install(policy, torch, arithmetic, repetition, rank):
    registry = helpers()['install'](policy, torch, arithmetic, repetition, rank)
    registry['clock_anchors'] = {'before_profile': observer.clock_anchor()}
    return registry


@contextmanager
def observer_context(registry):
    try: yield
    finally:
        if registry is not None: registry['clock_anchors']['after_profile'] = observer.clock_anchor()
        helpers()['restore'](registry)


def export(prof, registry, output, rank): helpers()['export'](prof, registry, output, rank)
def restore(registry): helpers()['restore'](registry)


def layout_context(native, output, rank, mode):
    # The frozen helper and exact lifecycle body are reused; receipt pins name this AP.
    scope = {**vars(layout), **globals()}
    exec(compile(inspect.getsource(layout.layout_context), str(ENTRY)+':original_layout_lifecycle', 'exec'), scope)
    return scope['layout_context'](native, output, rank, mode)


def route_main_source(source):
    current = observer.route_main_source(source)
    before = "        # Control executes the exact original source with no numerical/cache fork.\n        executed=source if args.mode=='control' else instrument_source(source)\n        exec(compile(executed,namespace['__file__'],'exec'),namespace)\n"
    after = "        # Same current immutable-layout candidate; passive observation only.\n        with _layout_reuse_context(native,args.output,rank,args.mode):\n            executed=instrument_source(source)\n            exec(compile(executed,namespace['__file__'],'exec'),namespace)\n"
    binding = "    namespace['_row_only_init_policy']=_row_only_init_policy"
    return observer.routed(current, ((before, after),
        (binding, binding+"\n    namespace['_layout_reuse_context']=_layout_reuse_context"),
        ("TimeoutError('Declared900s current cached6 profile child')", "TimeoutError('Declared600s current retained-layout profile rank')"),
        ('    signal.alarm(900)\n', '    signal.alarm(600)\n')))


def admission(path):
    require(Path(path).resolve() == AP, 'Exact held current retained-layout profile AP')
    prep, plan = read(PREP), read(path)
    require(set(plan) == set(prep)|{'root_source_admission'} and prep['default_off'] is True
            and prep['dispatch_allowed'] is False and plan['default_off'] is False and plan['dispatch_allowed'] is True,
            'Explicit root admission of held diagnostic')
    require(all(plan[k] == v for k, v in prep.items() if k not in
        ('default_off', 'dispatch_allowed', 'source_sha256', 'hold_reason')), 'Protected current candidate/workload/profile/resources')
    root = plan['root_source_admission']; require(sha(root['path']) == root['sha256'], 'Root profile source review pin')
    review = read(root['path']); evidence = review['current_layout_qualification']
    require(sha(evidence['path']) == evidence['sha256'], 'Actual current candidate qualification pin')
    qualified = read(evidence['path'])
    require(qualified['schema'] == 'sft31_current_cached6_immutable_layout_performance_readout_v2'
            and qualified['operation'] == prep['current_candidate_binding']['operation']
            and qualified['performance_qualified'] is qualified['training_quality_qualified'] is True
            and qualified['fresh_training_quality_qualified'] is False
            and qualified['pilot_quality_reuse']['cache_immutable_source_and_actual_versions_verified'] is True,
            'Actual candidate source/cache/performance/scoped pilot qualification before diagnostic')
    require(plan['source_sha256'] == {**prep['source_sha256'], str(PREP): sha(PREP),
        root['path']: root['sha256'], evidence['path']: evidence['sha256']}, 'Exact held plus qualification/root source closure')
    for name, digest in plan['source_sha256'].items(): require(sha(name) == digest, 'Pinned candidate observer source: '+name)
    original = read(prep['current_candidate_binding']['operation']['admitted_plan'])
    require(plan['worker_arguments_by_arm']['candidate'] == original['worker_arguments_by_arm']['candidate']+
        ['--profile', '--profile-repetition', '6'] and plan['endpoint_updates'] == {'candidate': 6, 'control': 6},
        'Only update6 profiler flags; original fixed six-update workload retained')
    return plan


def queued_leases(output, plan, plan_path, mode):
    scope = {**vars(observer.basis), **globals()}
    exec(compile(inspect.getsource(observer.basis.queued_leases), str(ENTRY)+':original_ancestor_leases', 'exec'), scope)
    return scope['queued_leases'](output, plan, plan_path, mode)


def run(output):
    source = inspect.getsource(observer.basis.run)
    before = '    source=route_main_source(inspect.getsource(prior.main));tree=ast.parse(source)'
    after = '    globals_.update(_profile_install=install,_profile_export=export,_profile_restore=restore,_profile_observer_context=observer_context,_layout_reuse_context=layout_context)\n'+before
    changed = observer.routed(source, ((before, after),))
    scope = {**vars(observer.basis), **globals(), 'initializer_only_source': instrument_source}
    exec(compile(changed, str(ENTRY)+':original_rank_current_layout_observer', 'exec'), scope)
    resource.setrlimit(resource.RLIMIT_FSIZE, (512*2**20, 512*2**20))
    scope['run']('candidate', output)


def main():
    cli = argparse.ArgumentParser(); cli.add_argument('--run', action='store_true'); cli.add_argument('--plan', type=Path); cli.add_argument('--mode'); cli.add_argument('--output', type=Path)
    args = cli.parse_args()
    if not args.run: print('{"default_off":true,"framework_imports":0,"GPU_calls":0}'); return
    require(args.plan == AP and args.mode == 'candidate' and args.output, 'Exact current candidate passive-profile route')
    run(args.output)


if __name__ == '__main__': main()
