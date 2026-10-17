"""Matched GSPO replay with exact native Q/V projection sibling reuse only."""
import argparse
from contextlib import contextmanager
import importlib.util
import json
import os
from pathlib import Path
import shutil
from types import FunctionType

import large_gspo_run as parent

ROOT = Path(os.environ.get('RL_BASELINE_REPO_ROOT', Path(__file__).resolve().parents[2]))
HERE = ROOT/'benchmarks/training_perf'


@contextmanager
def reuse_scope(plan, policy, native, audit):
    path = HERE/'large_sft_qv_reuse.py'
    spec = importlib.util.spec_from_file_location('large_gspo_qv_binding', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    with parent.reuse_scope(plan, policy, native, audit), module.binding(policy, native, enabled=True) as stats:
        audit.setdefault('gspo_qv_reuse', []).append(stats)
        yield
    if (not stats['restored'] or not stats['hits'] or stats['hits'] != stats['captured_tiles']
            or stats['missed_tiles'] or stats['maximum_bytes'] > 256*2**20):
        raise ValueError('Every captured native Q/V sibling must be consumed within its bounded lifetime')


def run(plan, output):
    if (not plan.get('qv_reuse') or not plan.get('resident_learner') or not plan.get('reuse_mlp')
            or not plan.get('replay_groups') or plan['mode'] != 'pilot'
            or plan['pilot_updates'] != 1 or plan.get('qat_actor_inference')):
        raise ValueError('Q/V trial requires one retained-group resident update; no generation')
    worker = FunctionType(parent.run.__code__, {**vars(parent), 'reuse_scope': reuse_scope}, 'run')
    return worker(plan, output)


def prepare(label):
    import gpu_queue
    import large_gspo_prepare
    directory = large_gspo_prepare.prepare(label, attention='native_pack', reuse_mlp=True,
        resident_learner=True, replay='large-gspo31b-native-pack-matched-control-20261015-v2')
    source = directory/'source'
    shutil.copy2(Path(__file__), source/Path(__file__).name)
    plan_path = directory/'plan.json'
    plan = json.loads(plan_path.read_text())
    plan.update(qv_reuse=True, worker=Path(__file__).name,
        sources={str(path): gpu_queue.sha(path) for path in source.glob('*.py')})
    gpu_queue.write(plan_path, plan)
    visible = ROOT/'benchmarks/results/training_perf/large_gspo_20261015'/label
    manifest = json.loads((directory/'queue.json').read_text())
    paths = [*map(Path, manifest['source_sha256']), visible/'source'/Path(__file__).name,
             HERE/'large_sft_qv_reuse.py']
    manifest.update(kind='performance', source_sha256={str(p): gpu_queue.sha(p) for p in paths},
        max_gpu_memory_mib={str(i): 30000 if i in (0, 1, 5) else 24100 for i in range(6)})
    manifest['decision'] += (' Q/V-only execution trial after retained50.38s Marlin backward-profile time. '
        'Existing native Q GEMM computes fusedQKV but returns Q; retain its exact V sibling and consume '
        'it at the original V call. K geometry/order, all input VJPs, MLP reuse, checkpoint schedule and '
        'all120 raw gathers remain. Existing SFT input-version/lifetime tests and GSPO composition tests '
        'precede model load. Cache at most256MiB per attention lifetime; require every capture consumed '
        'and no misses. Same complete retained G2 groups, AVG-before-BF16-response accumulation,220 '
        'LoRA tensors and AdamW. Compare all-six raw gradients/weights/Adam against unchanged resident '
        'control.1200s worker/1260s queue/24CPU/208GiB, original22/28GiB allocator caps, expected outputs '
        'under4GiB, GPU6 excluded. No generation/saved-tail combination/whole-cycle MFU/quality claim.')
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
