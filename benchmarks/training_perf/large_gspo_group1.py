"""Retained-group GSPO trial with single-layer native checkpoint groups.

Keep the original MLP checkpoints and all120 raw gathers per response. Store
more CPU boundaries so every backward group retains one decoder graph instead
of checkpointing that decoder again. No generation or arithmetic changes.
"""
import argparse
from contextlib import contextmanager
import inspect
import json
import linecache
import os
from pathlib import Path
import shutil
from types import FunctionType, MethodType, ModuleType, SimpleNamespace

import large_gspo_resident as resident
import large_gspo_run as parent

ROOT = Path(os.environ.get('RL_BASELINE_REPO_ROOT', Path(__file__).resolve().parents[2]))


def rewrite(source, replacements):
    for before, after, count in replacements:
        if source.count(before) != count:
            raise ValueError('Pinned native group seam changed: '+before)
        source = source.replace(before, after)
    return source


def compile_source(source, namespace, label):
    filename = __file__+':'+label
    linecache.cache[filename] = (len(source), None, source.splitlines(True), filename)
    exec(compile(source, filename, 'exec'), namespace)


def load(name):
    module = resident.load(name)
    if name not in ('cursor', 'scheduler'):
        return module
    if name == 'cursor':
        replacements = [('range(0, 60, 4)', 'range(0, 60, 1)', 3),
            ('start + 4', 'start + 1', 3), ('start + 3', 'start + 0', 1),
            ('len(self.layers) < 4', 'len(self.layers) < 1', 1),
            ('len(self.layers) == 4', 'len(self.layers) == 1', 2)]
    else:
        replacements = [('range(0, 60, 4)', 'range(0, 60, 1)', 1), ('s + 4', 's + 1', 1)]
    source = rewrite(inspect.getsource(module), replacements)
    if name == 'cursor':
        # Preserve the original four transport slots and their capacity/layout.
        source = rewrite(source, [('for slot, layer in enumerate(range(start, start + 1)):',
                                  'for slot, layer in ((start % 4, start),):', 1)])
    fork = ModuleType(module.__name__+'_single_layer')
    fork.__dict__.update(vars(module))
    compile_source(source, fork.__dict__, name)
    return fork


def grouped_forward(function):
    source = rewrite(inspect.getsource(function), [
        ('range(start, start + 4)', 'range(start, start + 1)', 1),
        ('range(0, self.config.num_hidden_layers, 4)', 'range(0, self.config.num_hidden_layers, 1)', 1),
        ('not all(layer.gradient_checkpointing for layer in self.layers)',
         'not (all(layer.gradient_checkpointing for layer in self.layers) or '
         'all(not layer.gradient_checkpointing for layer in self.layers))', 1)])
    namespace = dict(function.__globals__)
    compile_source(source, namespace, 'grouped_forward')
    return namespace[function.__name__]


@contextmanager
def decoder_binding(policy, weights):
    layers = policy.text_model.layers
    if len(layers) != 60 or not all(layer.gradient_checkpointing for layer in layers):
        raise ValueError('Original60 checkpointed decoder layers required')
    original = weights.recompute
    stats = dict(group_size=1, saved_decoder_entries=0, arithmetic_changed=False, restored=False)

    @contextmanager
    def recompute(_weights):
        with original():
            yield
        if _weights.cursor.stage != 'inner_backward' or _weights.cursor.layers:
            raise ValueError('Completed single-layer outer replay required')
        _weights.enter_layer(_weights.cursor.window[1])
        stats['saved_decoder_entries'] += 1

    replacement = MethodType(recompute, weights)
    for layer in layers:
        layer.gradient_checkpointing = False
    weights.recompute = replacement
    try:
        yield stats
    finally:
        if not weights.failed:
            if weights.recompute is not replacement:
                raise ValueError('Owned single-layer replay binding changed')
            weights.recompute = original
            for layer in layers:
                if layer.gradient_checkpointing:
                    raise ValueError('Owned decoder checkpoint flag changed')
                layer.gradient_checkpointing = True
            stats['restored'] = True


def initialize(torch, factory, policy, base, plan, audit):
    function = FunctionType(resident.initialize.__code__, {**vars(resident), 'load': load}, 'initialize')
    policy, mesh = function(torch, factory, policy, base, plan, audit)
    binding = policy._gspo_resident
    binding.grouped_forward = grouped_forward(binding.grouped_forward)
    scheduler = binding.modules['scheduler']
    original = scheduler.scope

    @contextmanager
    def scope(policy, torch, forward, function, transport, weights, *, enabled=False):
        with decoder_binding(policy, weights) as stats:
            audit.setdefault('gspo_group1', []).append(stats)
            with original(policy, torch, forward, function, transport, weights, enabled=enabled) as checkpoint:
                yield checkpoint
        if not stats['restored'] or stats['saved_decoder_entries'] != 60:
            raise ValueError('Every response must consume and restore60 single-layer graphs')
    scheduler.scope = scope
    return policy, mesh


def run(plan, output):
    if (plan.get('checkpoint_group_size') != 1 or not plan.get('resident_learner')
            or not plan.get('replay_groups') or plan['mode'] != 'pilot'
            or plan['pilot_updates'] != 1 or plan.get('qat_actor_inference')):
        raise ValueError('Single-layer trial requires one retained resident update without generation')
    selected = SimpleNamespace(**{**vars(resident), 'initialize': initialize})
    worker = FunctionType(parent.run.__code__, {**vars(parent), 'large_gspo_resident': selected}, 'run')
    return worker(plan, output)


def prepare(label):
    import gpu_queue
    import large_gspo_prepare
    directory = large_gspo_prepare.prepare(label, attention='native_pack', reuse_mlp=True,
        resident_learner=True, replay='large-gspo31b-native-pack-matched-control-20261015-v2')
    source = directory/'source'
    shutil.copy2(__file__, source/Path(__file__).name)
    plan_path = directory/'plan.json'
    plan = json.loads(plan_path.read_text())
    plan.update(checkpoint_group_size=1, worker=Path(__file__).name,
        sources={str(path): gpu_queue.sha(path) for path in source.glob('*.py')})
    gpu_queue.write(plan_path, plan)
    manifest = json.loads((directory/'queue.json').read_text())
    visible = ROOT/'benchmarks/results/training_perf/large_gspo_20261015'/label
    files = [*map(Path, manifest['source_sha256']), visible/'source'/Path(__file__).name]
    manifest.update(kind='performance', source_sha256={str(p): gpu_queue.sha(p) for p in files},
        max_gpu_memory_mib={str(i):30000 if i in (0,1,5) else 24100 for i in range(6)})
    manifest['decision'] += (' Single-layer checkpoint trial after exact5280 adapter/Adam tensors and only4.6% '
        'saved-tail gain. Remove all60 inner decoder replays per response, retaining original1024-token MLP '
        'checkpoints, represented math,120 raw gathers, complete G2 groups and AVG-before-BF16 accumulation. '
        'Reuse original four transport slots with layer%4 mapping. CPU protocol checks all120 windows, native '
        'layer ordering and restoration before model load. More pinned CPU roots may hit the unchanged208GiB '
        'host guard; preserve failures rather than enlarge it. Original28/22GiB allocator and physical limits; '
        'one update/1200s worker/1260s queue/24CPU; no generation or prepared snapshots; output under4GiB. '
        'Compare all6600 gradient/adapter/Adam tensors to the fresh unchanged resident control. '
        'No full-cycle MFU or training-quality claim.')
    gpu_queue.validate(manifest)
    gpu_queue.write(directory/'queue.json', manifest)
    return visible/'queue.json'


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--prepare')
    parser.add_argument('--plan', type=Path)
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    if args.prepare:
        print(prepare(args.prepare))
    else:
        raise SystemExit(run(json.loads(args.plan.read_text()), args.output/('rank'+os.environ['RANK'])))
