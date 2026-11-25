"""The external evaluation driver (`official_adk/inkling_rollouts.py`) with Gemma 4 E4B as the agent.

Same tasks, actor image, library cloaking, harness and grading as the Inkling evaluations; only the model
server differs: a vLLM container on the rollout network, started here. Sampling is Google's single
recommended Gemma 4 setting, temperature 1.0, top-p 0.95 (`--temperature`, `--top-p`), with the
checkpoint's top-k 64 added by the server; thinking is off unless `--thinking`. An overlay's agent.yaml must name the E4B model
and carry the same temperature and top-p, since it replaces the generated one. `--adapter DIR` serves a LoRA adapter (for example a
distillation checkpoint) instead of the base model.

    eval_e4b.py --gpu-uuid GPU-... --output /alex/gemma_swe_artifacts/external_eval_runs/external_e4b_NAME \\
        [--adapter DIR] [any inkling_rollouts.py option, e.g. --overlay-dir DIR --task-ids FILE]

Records go to benchmarks/inference_records/<output name>, as for every evaluation.
"""
import argparse
import contextlib
import importlib.util
import os
from pathlib import Path
import subprocess
import sys
import time

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
# Loaded under another name: training_perf/run.py, imported below for the GPU leases, imports its own `run`.
_spec = importlib.util.spec_from_file_location('opd_run', HERE / 'run.py')
opd = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(opd)
NETWORK, STUDENT, STUDENT_DIR, VLLM_IMAGE, EXCLUDED_GPU = opd.NETWORK, opd.STUDENT, opd.STUDENT_DIR, opd.VLLM_IMAGE, opd.EXCLUDED_GPU
address, call, wait_http = opd.address, opd.call, opd.wait_http
sys.path.insert(0, str(ROOT / 'benchmarks/official_adk'))
import inkling_rollouts  # noqa: E402

EXTERNAL = Path('/alex/gemma_swe_artifacts/external_eval_20261123')


def server_command(name, gpu, adapter, seqs, cache):
    lora = ['--enable-lora', '--max-loras', '1', '--max-lora-rank', '32', '--lora-modules', f'{STUDENT}=/adapter'] \
        if adapter else []
    return ['docker', 'run', '-d', '--name', name, '--gpus', 'device=' + gpu, '--ipc=host', '--network', NETWORK,
            '-v', f'{STUDENT_DIR}:/model:ro', *(['-v', f'{adapter}:/adapter:ro'] if adapter else []),
            '-v', f'{cache}:/root/.cache', '-e', 'HF_HUB_OFFLINE=1', '-e', 'VLLM_NO_USAGE_STATS=1',
            '-e', 'CUDA_VISIBLE_DEVICES=0', '--entrypoint', '/usr/bin/python3', VLLM_IMAGE,
            '-m', 'vllm.entrypoints.cli.main', 'serve', '/model',
            '--served-model-name', 'gemma-4-e4b-base' if adapter else STUDENT, '--host', '0.0.0.0', '--port', '8000',
            '--dtype', 'bfloat16', '--max-model-len', '32768', '--gpu-memory-utilization', '0.9',
            '--language-model-only', '--max-num-seqs', str(seqs), '--enable-prefix-caching',
            '--enable-auto-tool-choice', '--tool-call-parser', 'gemma4', '--reasoning-parser', 'gemma4', *lora]


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--gpu-uuid', required=True)
    parser.add_argument('--adapter', type=Path)
    parser.add_argument('--leased', action='store_true', help='The caller holds the GPU lease (run.py evaluations)')
    parser.add_argument('--concurrency', type=int, default=24)
    parser.add_argument('--thinking', action='store_true', help='Thinking on (default off, as in distillation)')
    parser.add_argument('--temperature', type=float, default=1.0)
    parser.add_argument('--top-p', type=float, default=0.95)
    parser.add_argument('--task-set', choices=('external', 'train'), default='external',
                        help='external: the external evaluation set and image; train: data/tasks.jsonl in the training image')
    known, rest = parser.parse_known_args()
    if known.gpu_uuid == EXCLUDED_GPU:
        parser.error('That GPU is excluded')
    if known.gpu_uuid in call(['nvidia-smi', '--query-compute-apps=gpu_uuid', '--format=csv,noheader']):
        raise SystemExit('The selected GPU has a live compute owner')
    name = f'e4b-eval-{os.getpid()}'
    original = inkling_rollouts.config_for

    def config_for(o, cpus):
        return original(o, cpus) | dict(
            model=STUDENT, model_dir=str(STUDENT_DIR), tool_call_parser='gemma4', reasoning_parser='gemma4',
            external_server=dict(host=name, port=8000), thinking_budget=None if known.thinking else 0,
            temperature=known.temperature, top_p=known.top_p,
            extra_body=dict(logprobs=True, top_logprobs=0, return_token_ids=True,
                            chat_template_kwargs=dict(enable_thinking=known.thinking)))
    inkling_rollouts.config_for = config_for
    inkling_rollouts.MODEL = STUDENT
    cache = Path('/alex/gemma_swe_artifacts/external_eval_runs/vllm-cache')
    cache.mkdir(exist_ok=True)
    spec = importlib.util.spec_from_file_location('uuid_lease_launcher', ROOT / 'benchmarks/training_perf/run.py')
    launcher = importlib.util.module_from_spec(spec)
    sys.path.insert(0, str(ROOT / 'benchmarks/training_perf'))
    spec.loader.exec_module(launcher)
    with contextlib.suppress(subprocess.CalledProcessError):
        call(['docker', 'network', 'create', '--internal', NETWORK])
    with contextlib.nullcontext() if known.leased else \
            launcher.gpu_leases(ROOT / 'grpo_workstation_lab/orchestration', [known.gpu_uuid]):
        try:
            call(server_command(name, known.gpu_uuid, known.adapter and known.adapter.resolve(),
                                known.concurrency, cache))
            wait_http(address(name, 8000) + '/v1/models', name, 1800)
            tasks = ['--task-source', str(EXTERNAL), '--actor-image', 'gemma-swe-external-eval:20261123'] \
                if known.task_set == 'external' else ['--actor-image', 'gemma-swe-train-env:20261123-v3']
            sys.argv = [sys.argv[0], '--server-name', name, *tasks, '--first-rollout', '1', '--rollouts', '1',
                        '--cloak-task-libraries', '--extra-network', 'train-blackhole',
                        '--concurrency', str(known.concurrency), '--max-output-tokens', '8192', *rest]
            inkling_rollouts.main()
        finally:
            output = next((Path(rest[i + 1]) for i, a in enumerate(rest[:-1]) if a == '--output'), None)
            if output:
                with (output.parent / (output.name + '.vllm.log')).open('a') as stream:
                    subprocess.run(['docker', 'logs', '--tail', '3000', name], stdout=stream,
                                   stderr=subprocess.STDOUT, timeout=60)
            subprocess.run(['docker', 'rm', '-f', name], capture_output=True, timeout=120)
            time.sleep(1)


if __name__ == '__main__':
    main()
