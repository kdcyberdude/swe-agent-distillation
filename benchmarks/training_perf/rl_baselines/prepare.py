"""Freeze copied code, one dataset and bounded six-GPU queue manifests."""
import argparse
import json
from pathlib import Path
import shutil
import subprocess
import sys

from common import sha, write

ROOT = Path(__file__).resolve().parents[3]
HERE = Path(__file__).resolve().parent
ARTIFACTS = Path('/alex/gemma_swe_artifacts/rl_baselines_20261013')
RUNTIME = Path('/alex/gemma-swe-training-perf/rl32k-20261012/runtime103-copy-v1')
LIVE = Path('/alex/gemma_swe_artifacts/gspo_mfu10_live_20261013')
DATA = LIVE / 'small_gspo_sustained900_v1/fresh_prep_v4/dataset.jsonl'
BYTE_SAMPLER = HERE / 'byte_sampler_v3.py'
BYTE_BUILD = 'byte_collector_v3'
ORIGINAL_BYTE_HOST = HERE.parent / 'research/gspo_mfu10_20261013_root_v1/live_measurement_v1/measurement_host.py'
ATTENTION = HERE.parent / 'research/gspo_mfu10_20261013_root_v1/six_gpu_attention_v1.py'
PROOFS = [LIVE / 'six_gpu_v1/SM120-proof.json', LIVE / 'six_gpu_v1/SM89-proof.json']
MODELS = {
    'llama3-2-3b': ('llama', ARTIFACTS / 'models/Llama-3.2-3B-Instruct', False, 32),
    'unsloth-e2b': ('gemma4', ARTIFACTS / 'models/gemma-4-E2B-it', False, 64),
    'gpt-oss-20b': ('gpt_oss', ARTIFACTS / 'models/gpt-oss-20b', True, 64),
    'our-e2b': ('gemma4', ROOT / 'models/gemma-4-E2B-it', False, 64),
    'our-31b-qat': ('qat', ROOT / 'models/gemma-4-31b-it-qat-w4a16-ct', False, 64),
}


def prepare(name, version, e2b_local_window=False, e2b_batched_generation=False, qat_actor_inference=False,
            qat_replay_job=None, qat_fused_decode=False, qat_attention_probe=False, qat_gpu_kv=False,
            qat_async_weights=False,qat_bf16_attention=False,qat_cpu_shards=False):
    from importlib.util import module_from_spec, spec_from_file_location
    spec = spec_from_file_location('queue_contract', HERE.parent / 'gpu_queue.py')
    queue = module_from_spec(spec); spec.loader.exec_module(queue)
    family, model, four_bit, alpha = MODELS[name]
    if e2b_local_window and name!='our-e2b':
        raise ValueError('The optimized local-window experiment is for our E2B')
    if e2b_batched_generation and not e2b_local_window:
        raise ValueError('Batch-two generation requires the E2B local-window memory screen')
    if qat_actor_inference and name != 'our-31b-qat':
        raise ValueError('Native packed inference replica requires the existing31B QAT model')
    if qat_replay_job and (name != 'our-31b-qat' or qat_actor_inference):
        raise ValueError('Initial learner replay uses the31B learner without an inference replica')
    if qat_fused_decode and not qat_actor_inference:
        raise ValueError('Fused decode reuse requires the native inference replica')
    if qat_attention_probe and (name != 'our-31b-qat' or qat_actor_inference or qat_replay_job):
        raise ValueError('Attention-only diagnostic requires the31B runtime without model loading')
    if qat_gpu_kv and name != 'our-31b-qat':
        raise ValueError('Native GPU KV accumulation is for the31B learner')
    if qat_async_weights and not (qat_actor_inference and qat_fused_decode):
        raise ValueError('Async weights require the inference replica and cached-decode equality gate')
    if qat_bf16_attention and not qat_gpu_kv:
        raise ValueError('BF16 learner SDPA requires the qualified GPU KV route')
    if qat_cpu_shards and name != 'our-31b-qat':
        raise ValueError('CPU sharded learner placement is for the existing31B model')
    if not (model / 'config.json').is_file() or not list(model.glob('*.safetensors')):
        raise ValueError('Model download is not complete: ' + str(model))
    index = model / 'model.safetensors.index.json'
    if index.exists():
        for weight in set(json.loads(index.read_text())['weight_map'].values()):
            if not (model / weight).is_file():
                raise ValueError('Missing weight shard: ' + weight)
    label = 'rl-baseline-' + name + '-32k-r32-900s-' + version
    worker_seconds = 7140 if qat_actor_inference else 3600
    replay_groups = []
    if qat_attention_probe:
        label = 'rl-qat-attention-offload-probe-' + version
        worker_seconds = 90
    if qat_replay_job:
        label = 'rl-qat-initial-learner-replay-' + version
        worker_seconds = 1800
        replay_groups = [ROOT / 'benchmarks/results/training_perf/gpu_queue/jobs' / qat_replay_job /
            f'worker/consumer/run/rank{i}/retained-group-0.json' for i in range(6)]
        for path in replay_groups:
            if json.loads(path.read_text())['initial_or_current_step'] != 0:
                raise ValueError('Replay must use initial-model groups')
    directory = ARTIFACTS / label
    directory.mkdir(parents=True, exist_ok=False)
    result_link = ROOT / 'benchmarks/results/training_perf/rl_baselines_20261013'
    if not result_link.exists():
        result_link.symlink_to(ARTIFACTS, target_is_directory=True)
    if result_link.resolve() != ARTIFACTS:
        raise ValueError('Artifact link points at another campaign')
    source_dir = directory / 'source'; source_dir.mkdir()
    for path in HERE.glob('*.py'):
        shutil.copy2(path, source_dir / path.name)
    dataset = directory / 'dataset.jsonl'
    shutil.copy2(DATA, dataset)
    plan_path = directory / 'plan.json'
    plan = dict(name=name, label=label, family=family, model_path=str(model), four_bit=four_bit,
        gpu_uuids=queue.UUIDS,
        alpha=alpha, worker='native_qat.py' if family == 'qat' else 'worker.py',
        e2b_local_window=e2b_local_window,
        e2b_batched_generation=e2b_batched_generation,
        qat_actor_inference=qat_actor_inference,
        qat_fused_decode=qat_fused_decode,
        attention_probe_only=qat_attention_probe,
        qat_gpu_kv=qat_gpu_kv,
        qat_async_weights=qat_async_weights,
        qat_bf16_attention=qat_bf16_attention,
        qat_cpu_shards=qat_cpu_shards,
        host_ram_gib=15 if qat_attention_probe else (207 if qat_cpu_shards else 180),
        replay_groups=list(map(str,replay_groups)),
        dataset_path=str(dataset), dataset_sha256=sha(dataset), runtime=str(RUNTIME),
        image='sha256:e28aab52093414d43498c6b86d0d327752447b431e78ac9b53acba2f7712661c',
        source_dir=str(source_dir), artifact_root='/alex/gemma_swe_artifacts', plan_path=str(plan_path),
        byte_sampler=str(BYTE_SAMPLER), attention_binding=str(ATTENTION),
        attention_proofs=list(map(str, PROOFS)), worker_seconds=worker_seconds,
        context_cap=32768, lora_rank=32, group_size=2, post_warmup_seconds=900,
        dataset_scope='Same ordered LongBench-v2 source records; tokenizer-specific real-document middle crop, no padding',
        upstream_manifest_sha256=sha(ARTIFACTS / 'upstream/manifest.json'),
        sources={str(p): sha(p) for p in [BYTE_SAMPLER, ATTENTION, *PROOFS]})
    write(plan_path, plan)
    controller = HERE / ('native_controller.py' if family == 'qat' else 'controller.py')
    sources = [controller, HERE / 'common.py', HERE.parent / 'telemetry.py',
               HERE.parent / 'references.json',
               HERE.parent / 'gpu_queue.py', ROOT / 'benchmarks/gpu_setup/run.py', BYTE_SAMPLER, ATTENTION,
               ORIGINAL_BYTE_HOST, HERE.parent / 'research/baseline32k-pm20-collector-v1.cpp',
               result_link / BYTE_BUILD / 'build.json', result_link / BYTE_BUILD / 'collector.cpp',
               result_link / label / 'plan.json', result_link / label / 'dataset.jsonl',
               result_link / 'upstream/manifest.json']
    sources += [result_link / label / 'source' / p.name for p in source_dir.glob('*.py')]
    sources += replay_groups
    sources += [ROOT / 'benchmarks/results/training_perf/rl_baselines_20261013' / 'proofs' / p.name for p in PROOFS]
    (ARTIFACTS / 'proofs').mkdir(exist_ok=True)
    for path in PROOFS:
        target = ARTIFACTS / 'proofs' / path.name
        if not target.exists():
            shutil.copy2(path, target)
    # Pin the factory import closure when the QAT entry is selected. Inventory
    # comes from tracked source, excluding historical generated experiments.
    if family == 'qat':
        tracked = subprocess.check_output(['git', 'ls-files', 'grpo_workstation_lab/adapters', 'benchmarks/resum_training.py'],
                                          cwd=ROOT, text=True).splitlines()
        sources += [ROOT / p for p in tracked if p.endswith('.py')]
    manifest = dict(label=label, kind='diagnostic' if qat_replay_job or qat_attention_probe else 'performance', gpus=list(range(6)), cpu_threads=24,
        worker_threads=4, max_ram_gib=208 if qat_cpu_shards else 192, timeout_seconds=worker_seconds+60,
        command=[str(ROOT / 'benchmarks/.venv/bin/python'), str(controller), '--plan', str(plan_path), '--output', '{output}'],
        source_sha256={str(p): sha(p) for p in sources},
        decision='User-authorized copied Unsloth adaptation/native QAT: actual GPUs0–5,32K cap/r32/G2, same LongBench documents. '
                 f'Bound{worker_seconds}s worker/24CPU/{208 if qat_cpu_shards else 192}GiB RAM. One complete warmup update, then900s whole-cycle bytes/power/energy. '
                 'Cheaper CPU contracts passed; model load and genuine GPU update require this bounded qualification. '
                 'Zero-variance groups retained. Approximate architecture MFU explicitly separated from hardware byte counters.')
    if qat_replay_job:
        manifest['decision'] = ('Bounded initial-state learner replay after retained mask-alignment backward failure. '
            'Exact six retained groups/rewards/behavior probabilities, adapter seed7, original factory25/r32/32K/AdamW. '
            'CPU mask contracts precede GPU FP64 gates; a complete finite optimizer call is required. '
            f'1800s/24CPU/{208 if qat_cpu_shards else 192}GiB maximum; no15-minute baseline or learning-quality claim.')
    if qat_attention_probe:
        manifest['max_ram_gib'] = 16
        manifest['decision'] = ('Bounded90s six-GPU represented BF16/FP64 attention/offload forward+QKV VJP gates '
            'after a retained activation-offload mask-stride failure. CPU mask/offload checks passed. '
            'No model load, training update, baseline or quality claim;24CPU/16GiB RAM maximum.')
    if family == 'qat':
        # Avoid fragmented native32K projection/norm allocations without
        # changing tensor arithmetic, cache semantics or the training recipe.
        manifest['environment'] = {'PYTORCH_ALLOC_CONF':
            'expandable_segments:False' if qat_actor_inference else 'expandable_segments:True'}
    write(directory / 'queue.json', manifest)
    queue.validate(manifest)
    return directory


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('model', choices=MODELS)
    parser.add_argument('--version', default='v1')
    parser.add_argument('--e2b-local-window', action='store_true')
    parser.add_argument('--e2b-batched-generation', action='store_true')
    parser.add_argument('--qat-actor-inference', action='store_true')
    parser.add_argument('--qat-replay-job')
    parser.add_argument('--qat-fused-decode', action='store_true')
    parser.add_argument('--qat-attention-probe', action='store_true')
    parser.add_argument('--qat-gpu-kv', action='store_true')
    parser.add_argument('--qat-async-weights', action='store_true')
    parser.add_argument('--qat-bf16-attention', action='store_true')
    parser.add_argument('--qat-cpu-shards', action='store_true')
    args = parser.parse_args()
    print(prepare(args.model, args.version, args.e2b_local_window, args.e2b_batched_generation, args.qat_actor_inference,
                  args.qat_replay_job, args.qat_fused_decode, args.qat_attention_probe,args.qat_gpu_kv,
                  args.qat_async_weights,args.qat_bf16_attention,args.qat_cpu_shards))
